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
fn guest_calls_match_node_and_vm() {
    let enabled = std::env::var("JX_BL_REGISTER_CALLS").as_deref() != Ok("0");
    for (case, source, expected) in [
        (
            "protected",
            r#"var caught;class C extends null{method(){try{super.x;}catch(e){caught=e;}}}C.prototype.method();var out=caught instanceof TypeError?1:0;"#,
            1,
        ),
        (
            "own",
            r#"var o={x:3,f:function(a){return this.x+a;}};var out=0;for(var i=0;i<50;i++){out+=o.f(2);}"#,
            250,
        ),
        (
            "inherited",
            r#"function A(){this.x=3;} A.prototype.f=function(a){return this.x+a;};var o=new A();var out=0;for(var i=0;i<50;i++){out+=o.f(2);}"#,
            250,
        ),
        (
            "replace",
            r#"var o={f:function(){return 1;}};var out=o.f();o.f=function(){return 2;};out=10*out+o.f();"#,
            12,
        ),
        (
            "getter",
            r#"var n=0;var o={get f(){n++;return function(){return this.x;};},x:4};var out=o.f()*10+n;"#,
            41,
        ),
        (
            "proxy",
            r#"var count=0;var o=new Proxy({}, {get:function(t,k,r){count++;return function(){return this===o?3:7;};}});var out=o.f()*10+count;"#,
            31,
        ),
        (
            "rest",
            r#"function f(a,...r){return a+r.length*10+r[1];}var out=f(1,2,3);"#,
            24,
        ),
        (
            "args",
            r#"function f(a){return arguments.length+arguments[2]+a;}var out=f(3,4,5);"#,
            11,
        ),
        (
            "default_arg",
            r#"function f(a=4,b=2){return a+b;}var out=f(undefined,5);"#,
            9,
        ),
        (
            "recurse",
            r#"function f(n){return n<2?1:n*f(n-1);}var out=f(8);"#,
            40320,
        ),
        (
            "captured",
            r#"function make(x){return function(y){return x+y;};}var f=make(6);var out=f(4);"#,
            10,
        ),
        (
            "strict_this",
            r#"function f(){"use strict";return this===undefined?1:0;}var out=f();"#,
            1,
        ),
        (
            "bound",
            r#"function f(x){return this.y+x;}var a=f.bind({y:4});var out=a(2)+f.call({y:3},1)+f.apply({y:5},[6]);"#,
            21,
        ),
        ("ctor", r#"function A(x){this.x=x;}var out=new A(9).x;"#, 9),
        (
            "throws",
            r#"var n=0;var o={f:function(){n++;throw 3;}};var out=0;try{o.f();}catch(e){out=n*10+e;}"#,
            13,
        ),
        (
            "strings",
            r#"function f(a,b){return a.length+b.length;}var out=0;for(var i=0;i<50;i++){out+=f("abc","defg");}"#,
            350,
        ),
    ] {
        let m = lower(source);
        let mut vm = Interpreter::new();
        vm.run(&m).unwrap();
        assert_eq!(read_out(&vm), Value::Int(expected), "{case} VM");
        let mut native = Interpreter::new();
        let mut unit = CompiledUnit::compile(&m).unwrap();
        let before = jx_ir::backend::baseline::register_call_counts();
        unit.run_program(&mut native).unwrap();
        let after = jx_ir::backend::baseline::register_call_counts();
        let (calls, methods) = (after.0 - before.0, after.1 - before.1);
        eprintln!("{case} calls={calls} methods={methods}");
        assert_eq!(read_out(&native), Value::Int(expected), "{case} Tier1");
        if !enabled {
            assert_eq!(calls, 0);
        }
        if enabled && matches!(case, "own" | "inherited") {
            assert_eq!(methods, 50);
        }
        if matches!(case, "proxy" | "getter" | "protected") {
            assert_eq!(methods, 0);
        }
    }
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
