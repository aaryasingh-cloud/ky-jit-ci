//! Run in its own test executable. Tier-1 counters are process-wide.
#![cfg(all(target_arch = "x86_64", target_os = "linux"))]
use jx_ir::{
    backend::baseline::CompiledUnit,
    frontend::parse_script_only,
    lower::semantic_to_bytecode::BytecodeLowerer,
    runtime::value::Value,
    vm::{bytecode::BytecodeModule, interpreter::Interpreter, verify::verify_module},
};

fn lower(src: &str) -> BytecodeModule {
    let m = BytecodeLowerer::lower_program(&parse_script_only(src).unwrap())
        .unwrap()
        .module;
    verify_module(&m).unwrap();
    m
}

#[test]
fn strict_lexical_reads() {
    for (label, src, expected) in [
        ("live", "var g=1;function f(){return g;}var out=0;for(var i=0;i<100;i++){g=i;out+=f();}",4950),
        ("global_getter", r#"var n=0;Object.defineProperty(globalThis,"x",{configurable:true,get:function(){return ++n;}});function f(){return x;}var a=[];var out=f()*10+f();"#,12),
        ("after_transfer", "var g=1;function f(){return g;}var out=0;var a=[];for(var i=0;i<100;i++){g=i;out+=f();}",4950),
        ("shadow","var g=1;function f(g){return function(){return g;};}var a=f(4),b=f(7);var out=a()*10+b();",47),
        ("tdz","var out=0;try{let x=x;}catch(e){out=e instanceof ReferenceError?1:2;}",1),
        ("const","var out=0;const x=7;try{x=2;}catch(e){out=e instanceof TypeError?x:9;}",7),
        ("with","var x=1;function f(o){with(o){return x;}}var out=f({x:4})*10+f({});",41),
        ("eval","var x=2;function f(){function read(){return x;}var a=read();eval('var x=9');return a*10+read();}var out=f();",29),
    ] {
        let m=lower(src);
        let mut vm=Interpreter::new();
        vm.run(&m).unwrap();
        assert_eq!(read_out(&vm), Value::Int(expected), "{label} VM");
        let mut native=Interpreter::new();
        let mut u=CompiledUnit::compile(&m).unwrap();
        let before=jx_ir::backend::baseline::lexical_counts();
        u.run_program(&mut native).unwrap();
        let after=jx_ir::backend::baseline::lexical_counts();
        eprintln!("{label}: {before:?} -> {after:?}");
        assert_eq!(read_out(&native), Value::Int(expected), "{label} native");
        if matches!(label, "live" | "after_transfer") && std::env::var("JX_VM_ENV_SLOT").as_deref()!=Ok("0") {
            assert!(after.1 > before.1);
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
        eprintln!("lex={:?}", jx_ir::backend::baseline::lexical_counts());
        eprintln!("native_ns={} {:?}", t.elapsed().as_nanos(), u.stats());
    }
    eprintln!("out={:?}", read_out(&vm));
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
