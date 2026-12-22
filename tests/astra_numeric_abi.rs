//! Run in its own test executable. Tier-1 counters are process-wide.
#![cfg(all(target_arch = "x86_64", target_os = "linux"))]
use jx_ir::{
    backend::baseline::CompiledUnit,
    frontend::parse_script_only,
    lower::semantic_to_bytecode::BytecodeLowerer,
    runtime::value::Value,
    vm::{
        bytecode::{Block, BytecodeModule},
        interpreter::Interpreter,
        opcodes::Instr,
        verify::verify_module,
    },
};

fn lower(src: &str) -> BytecodeModule {
    let m = BytecodeLowerer::lower_program(&parse_script_only(src).unwrap())
        .unwrap()
        .module;
    verify_module(&m).unwrap();
    m
}

#[test]
fn scalar_conversion_abi() {
    check_scalar_consumers();
    check_nullish_guards();
    check_computed_reads();
    let mut m = lower("function f(x){return +x;}");
    let fid = m.functions.iter().position(|f| f.param_count == 1).unwrap();
    for dst in [0, 1] {
        let f = &mut m.functions[fid];
        f.register_count = 2;
        f.blocks = vec![Block {
            instrs: vec![Instr::ToNumber { dst, src: 0 }, Instr::Ret { val: dst }],
        }];
        f.markers.clear();
        f.src_map.clear();
        verify_module(&m).unwrap();
        let mut unit = CompiledUnit::compile(&m).unwrap();
        assert!(unit.entry_of(fid).is_some());
        for v in [
            Value::Int(i32::MIN),
            Value::Int(97),
            Value::Float(-0.0),
            Value::Float(f64::INFINITY),
            Value::Number(f64::from_bits(0x7ff8000000001234)),
            Value::Number(-0.0),
            Value::Number(3.5),
            Value::Null,
            Value::Undefined,
            Value::Bool(false),
            Value::Bool(true),
        ] {
            let expected = match v {
                Value::Int(i) => Value::Int(i),
                _ => Value::Float(jx_ir::vm::helpers::as_f64(&v).unwrap()),
            };
            let before = unit.stats();
            let result = unit
                .run_function(&mut Interpreter::new(), fid as u32, vec![v.clone()])
                .unwrap();
            let after = unit.stats();
            assert_eq!(before.bailouts, after.bailouts);
            assert_eq!(before.vm_op_calls, after.vm_op_calls);
            match (result, expected) {
                (Value::Float(a), Value::Float(b)) => assert_eq!(a.to_bits(), b.to_bits(), "{v:?}"),
                (a, b) => assert_eq!(a, b),
            }
        }
    }
}

#[test]
#[ignore = "standalone measurement, use --ignored --test-threads=1"]
fn measure() {
    let src = std::fs::read_to_string(std::env::var("ASTRA_INPUT").unwrap()).unwrap();
    let m = lower(&src);
    if std::env::var_os("ASTRA_DUMP").is_some() {
        for (i, f) in m.functions.iter().enumerate() {
            for (b, block) in f.blocks.iter().enumerate() {
                for (j, ins) in block.instrs.iter().enumerate() {
                    eprintln!("{i} {b} {j} {:?} {}", ins.opcode(), f.name);
                }
            }
        }
        return;
    }
    let mut vm = Interpreter::new();
    let t = std::time::Instant::now();
    if std::env::var_os("ASTRA_VM").is_some() {
        vm.run(&m).unwrap();
        eprintln!("vm_ns={}", t.elapsed().as_nanos());
    } else {
        let mut u = CompiledUnit::compile(&m).unwrap();
        u.run_program(&mut vm).unwrap();
        eprintln!("native_ns={} {:?}", t.elapsed().as_nanos(), u.stats());
    }
    eprintln!("out={:?}", read_out(&vm));
}

// Use a single test for counter-sensitive checks, even with parallel libtest.
fn check_scalar_consumers() {
    for (src, expected, requires_vm) in [
        ("var a=[3,7];var hits=0;Object.defineProperty(a,\"1\",{get:function(){hits++;return 8;}});var k=1;var v=a[k];var out=hits*10+v;", 18, true),
        ("var hits=0;var p=new Proxy([3,7],{get:function(t,k){hits++;return 9;}});var i=1;var v=p[i];var out=hits*10+v;", 19, true),
        ("var a=[3,7];delete a[1];var p={1:9};Object.setPrototypeOf(a,p);var k=1;var out=a[k];", 9, true),
        (
            "function f(a,b){return (a<b?1:0)+(a<=b?2:0)+(a>b?4:0)+(a>=b?8:0);}var out=f(-1,1);",
            3,
            false,
        ),
        (
            "function f(a,b){return (a<b?1:0)+(a<=b?2:0)+(a>b?4:0)+(a>=b?8:0);}var out=f(1,-1);",
            12,
            false,
        ),
        (
            "var a=0/0,b=1.5;var out=(a<b?1:0)+(a>=b?2:0)+(a!==a?4:0);",
            4,
            false,
        ),
        (
            "var a={},b={};var x=a===b;var out=(x?10:1)+(x===false?2:0)+(+x);",
            3,
            true,
        ),
        (
            "var out=0;var o={valueOf:function(){out=out+1;return 7;}};var x=+o;out=out*10+x;",
            17,
            true,
        ),
        ("var out=+('42');", 42, true),
    ] {
        let m = lower(src);
        let mut u = CompiledUnit::compile(&m).unwrap();
        let before = u.stats();
        for native in [false, true] {
            let mut vm = Interpreter::new();
            if native {
                u.run_program(&mut vm).unwrap();
            } else {
                vm.run(&m).unwrap();
            }
            assert_eq!(
                jx_ir::vm::helpers::as_f64(&read_out(&vm)).unwrap(),
                expected as f64,
                "native={native} {src}"
            );
        }
        let after = u.stats();
        assert_eq!(before.bailouts, after.bailouts);
        if requires_vm {
            assert!(after.vm_op_calls > before.vm_op_calls, "{src}");
        }
    }
}

fn check_nullish_guards() {
    for base in ["null", "undefined"] {
        let src = format!("function f(o,k){{return o[k];}}var out=f({base},'x');");
        let m = lower(&src);
        let mut u = CompiledUnit::compile(&m).unwrap();
        let expected = Interpreter::new().run(&m).unwrap_err();
        assert!(expected.contains("TypeError"));
        assert_eq!(
            u.run_program(&mut Interpreter::new()).unwrap_err(),
            expected
        );
    }
    let m=lower("function f(a,b){return (a===b?1:0)+(b!==a?0:2);}var out=f(null,null)+10*f(undefined,null)+100*f(undefined,undefined)+1000*f({},null);");
    let mut u = CompiledUnit::compile(&m).unwrap();
    let mut vm = Interpreter::new();
    let before = u.stats();
    u.run_program(&mut vm).unwrap();
    let after = u.stats();
    assert_eq!(after.vm_op_calls, before.vm_op_calls);
    assert_eq!(after.bailouts, before.bailouts);
    assert_eq!(after.native_calls - before.native_calls, 4);
    assert_eq!(read_out(&vm), Value::Int(303));
}

fn read_out(vm: &Interpreter) -> Value {
    let Value::Object(g) = vm.global_env.clone().unwrap() else {
        panic!()
    };
    let h = jx_ir::vm::helpers::heap_get(&vm.heap, g).unwrap();
    let slot = vm
        .heap
        .get_shape(h.shape_id)
        .unwrap()
        .field_names
        .iter()
        .position(|n| n == "out")
        .unwrap();
    h.fields[slot].clone()
}

fn check_computed_reads() {
    // Count VM transfers on the same function at two depths. Setup may use
    // the VM, a present own integer-indexed load must not park per iteration.
    let mut counts = vec![];
    for n in [1, 100] {
        let m = lower(&format!("var a=[3,7];function get(a,n){{var s=0;for(var i=0;i<n;i++){{s=s+a[i&1];}}return s;}}var out=get(a,{n});"));
        let mut u = CompiledUnit::compile(&m).unwrap();
        let mut vm = Interpreter::new();
        let before = u.stats();
        u.run_program(&mut vm).unwrap();
        let after = u.stats();
        assert_eq!(after.bailouts, before.bailouts);
        assert_eq!(after.native_calls - before.native_calls, 1);
        assert_eq!(read_out(&vm), Value::Int(if n == 1 { 3 } else { 500 }));
        counts.push(after.vm_op_calls - before.vm_op_calls);
    }
    assert_eq!(counts[0], counts[1]);
}
