//! Property ABI regression gate: independent semantic results and native-route
//! witnesses. Keep counter-sensitive checks in one process-serial test.
#![cfg(all(target_arch = "x86_64", target_os = "linux"))]
use jx_ir::{
    backend::baseline::CompiledUnit,
    frontend::parse_script_only,
    lower::semantic_to_bytecode::BytecodeLowerer,
    runtime::value::Value,
    vm::{interpreter::Interpreter, verify::verify_module},
};

const CASES: &[(&str, &str, i32, bool)] = &[
    (
        "own_data_warm",
        r#"function f(o){o.x=o.x+1;return o.x;}var a={x:0};var out=0;for(var i=0;i<30;i++){out+=f(a);}"#,
        465,
        true,
    ),
    (
        "readonly_same_shape",
        r#"function f(o,v){o.x=v;return o.x;}var a={x:1};var b={x:1};var out=0;for(var i=0;i<10;i++){out+=f(a,2);}Object.defineProperty(b,'x',{writable:false});out=out*10+f(b,7);"#,
        201,
        true,
    ),
    (
        "setter_and_getter",
        r#"function f(o,v){o.x=v;return o.x;}var a={x:1};var count=0;for(var i=0;i<10;i++){f(a,i);}Object.defineProperty(a,'x',{set:function(v){count+=v;},get:function(){count+=10;return 9;}});var out=f(a,3)*100+count;"#,
        913,
        false,
    ),
    (
        "delete_inherits",
        r#"function f(o){return o.x;}var p={x:7};var a={x:2};Object.setPrototypeOf(a,p);var out=0;for(var i=0;i<10;i++){out+=f(a);}delete a.x;out=out*10+f(a);"#,
        207,
        false,
    ),
    (
        "strict_frozen_write",
        r#"function f(o,v){'use strict';o.x=v;return o.x;}var a={x:1};var out=0;for(var i=0;i<10;i++){out+=f(a,2);}Object.freeze(a);try{f(a,4);}catch(e){out=out*10+(e instanceof TypeError?1:9);}out=out*10+a.x;"#,
        2012,
        false,
    ),
    (
        "method_lookup_before_argument",
        r#"var a={m:function(x){return x+1;}};function f(o){return o.m(change());}function change(){a.m=function(x){return x+9;};return 2;}var out=f(a)*10+f(a);"#,
        41,
        false,
    ),
];

fn read_out(vm: &Interpreter) -> i32 {
    let Value::Object(g) = vm.global_env.as_ref().unwrap() else {
        panic!("missing global")
    };
    let h = jx_ir::vm::helpers::heap_get(&vm.heap, *g).unwrap();
    let shape = vm.heap.get_shape(h.shape_id).unwrap();
    let slot = shape.field_names.iter().position(|n| n == "out").unwrap();
    match &h.fields[slot] {
        Value::Int(x) => *x,
        Value::Float(x) | Value::Number(x) if x.is_finite() && *x == (*x as i32) as f64 => {
            *x as i32
        }
        v => panic!("expected integral checksum, got {v:?}"),
    }
}

#[test]
fn property_abi_semantics() {
    let mut failures = Vec::new();
    for &(label, src, expected, require_ic) in CASES {
        let module = BytecodeLowerer::lower_program(&parse_script_only(src).unwrap())
            .unwrap()
            .module;
        verify_module(&module).unwrap();
        let mut vm = Interpreter::new();
        vm.run(&module).unwrap();
        let vm_out = read_out(&vm);
        let mut native = Interpreter::new();
        let mut unit = CompiledUnit::compile(&module).unwrap();
        let before = unit.stats();
        let result = unit.run_program(&mut native);
        let after = unit.stats();
        let calls = after.native_calls - before.native_calls;
        let hits = after.ic_hits - before.ic_hits;
        // The top-level exception handler may force full VM routing;
        // semantic parity alone is required for that explicitly named case.
        let got = result.as_ref().map(|_| read_out(&native));
        eprintln!("{label}: VM={vm_out} Tier1={got:?} oracle={expected} native_calls={calls} ic_hits={hits}");
        if vm_out != expected
            || !matches!(got, Ok(v) if v == expected)
            || (label != "strict_frozen_write" && calls == 0)
            || (require_ic && hits == 0)
        {
            failures.push(label);
        }
    }
    assert!(
        failures.is_empty(),
        "unexplained cross-tier or route differences: {failures:?}"
    );
}

// Independent Node oracle results; semantic tests permit a declared fallback
// in complex exception/accessor cases. The original regression above requires
// actual native calls and remains a separate gate.
const METHOD_ORDER_CASES: &[(&str, &str, i32)] = &[
    (
        "arg_throw",
        r#"var log=0;var a={get m(){log=1;return function(x){log=9;};}};function arg(){log=log*10+2;throw 7;}try{a.m(arg());}catch(e){log=log*10+e;}var out=log;"#,
        127,
    ),
    (
        "computed_receiver",
        r#"function f(){var a={v:3,m:function(){return this.v;}};var b={v:9,m:function(){return this.v;}};return a[(a=b,"m")]();}var out=f();"#,
        3,
    ),
    (
        "getter_before_arg",
        r#"var log=0;var a={get m(){log=log*10+1;return function(x){log=log*10+3;return x;};}};function arg(){log=log*10+2;return 4;}var out=a.m(arg())*1000+log;"#,
        4123,
    ),
    (
        "getter_mutates_binding",
        r#"var arg=1;var a={get m(){arg=7;return function(x){return x;};}};var out=a.m(arg);"#,
        7,
    ),
    (
        "getter_throw",
        r#"var log=0;var a={get m(){log=1;throw 7;}};function arg(){log=2;return 4;}try{a.m(arg());}catch(e){log=log*10+e;}var out=log;"#,
        17,
    ),
    (
        "method_replaced",
        r#"var a={m:function(x){return x+1;}};function f(o){return o.m(change());}function change(){a.m=function(x){return x+9;};return 2;}var out=f(a)*10+f(a);"#,
        41,
    ),
    (
        "noncallable_after_arg",
        r#"var log=0;var a={get m(){log=1;return 12;}};function arg(){log=log*10+2;return 0;}try{a.m(arg());}catch(e){log=log*10+(e instanceof TypeError?3:9);}var out=log;"#,
        123,
    ),
    (
        "null_before_arg",
        r#"var log=0;function arg(){log=1;return 0;}try{null.m(arg());}catch(e){log=log*10+(e instanceof TypeError?2:9);}var out=log;"#,
        2,
    ),
    (
        "optional_call",
        r#"var log=0;var a=null;function arg(){log=1;return 0;}a?.m(arg());var out=log;"#,
        0,
    ),
    (
        "proxy_before_arg",
        r#"var log=0;var a=new Proxy({m:function(x){log=log*10+3;return x;}},{get:function(t,k){log=log*10+1;return t[k];}});function arg(){log=log*10+2;return 4;}var out=a.m(arg())*1000+log;"#,
        4123,
    ),
    (
        "receiver_rebound",
        r#"function f(){var a={v:3,m:function(x){return this.v+x;}};var b={v:9,m:function(x){return this.v+x;}};return a.m((a=b,2));}var out=f();"#,
        5,
    ),
    (
        "spread",
        r#"var log=0;var a={get m(){log=log*10+1;return function(x){log=log*10+3;return x;};}};function arg(){log=log*10+2;return [4];}var out=a.m(...arg())*1000+log;"#,
        4123,
    ),
];
#[test]
fn method_evaluation_order_semantics() {
    let mut failures = Vec::new();
    for &(label, src, expected) in METHOD_ORDER_CASES {
        let module = BytecodeLowerer::lower_program(&parse_script_only(src).unwrap())
            .unwrap()
            .module;
        verify_module(&module).unwrap();
        let mut vm = Interpreter::new();
        let vm_result = vm.run(&module).map(|_| read_out(&vm));
        let mut native = Interpreter::new();
        let mut unit = CompiledUnit::compile(&module).unwrap();
        let before = unit.stats();
        let result = unit.run_program(&mut native).map(|_| read_out(&native));
        let calls = unit.stats().native_calls - before.native_calls;
        eprintln!(
            "{label}: VM={vm_result:?} Tier1={result:?} oracle={expected} native_calls={calls}"
        );
        if !matches!(vm_result, Ok(v) if v == expected) || !matches!(result, Ok(v) if v == expected)
        {
            failures.push(label);
        }
    }
    assert!(
        failures.is_empty(),
        "method evaluation order differences: {failures:?}"
    );
}

#[test]
fn inherited_method_capture_has_bounded_transfers() {
    let transfers = |n: i32| {
        let src = format!("function A(){{this.v=7;}} A.prototype.m=function(x){{return this.v+x;}};function arg(){{return 3;}}function f(o){{return o.m(arg());}}var a=new A();var out=0;for(var i=0;i<{n};i++){{out+=f(a);}}");
        let module = BytecodeLowerer::lower_program(&parse_script_only(&src).unwrap()).unwrap().module;
        verify_module(&module).unwrap();
        let mut vm = Interpreter::new();
        vm.run(&module).unwrap();
        assert_eq!(read_out(&vm), 10 * n);
        let mut native = Interpreter::new();
        let mut unit = CompiledUnit::compile(&module).unwrap();
        let before = unit.stats();
        unit.run_program(&mut native).unwrap();
        let after = unit.stats();
        assert_eq!(read_out(&native), 10 * n);
        assert!(after.native_calls - before.native_calls >= n as u64);
        after.vm_op_calls - before.vm_op_calls
    };
    let single = transfers(1);
    let many = transfers(40);
    eprintln!("inherited transfers {single} -> {many}");
    assert!(many <= single + 2, "per-call VM transfer: {single} -> {many}");
}
