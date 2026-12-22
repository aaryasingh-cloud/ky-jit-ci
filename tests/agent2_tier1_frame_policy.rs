//! Regression coverage for cached Tier-1 argument retention.
use jx_ir::{backend::baseline::CompiledUnit, frontend, lower::semantic_to_bytecode::BytecodeLowerer,
    runtime::value::Value, vm::interpreter::Interpreter};

fn result(src: &str, native: bool) -> Value {
    let ast = frontend::parse(src).expect("parse");
    let module = BytecodeLowerer::lower_program(&ast).expect("lower").module;
    let mut vm = Interpreter::new();
    if native {
        let mut unit = CompiledUnit::compile(&module).expect("compile");
        unit.run_program(&mut vm).expect("native execution");
    } else {
        vm.run(&module).expect("VM execution");
    }
    let global = vm.global_env.clone().expect("global");
    vm.vm_get_prop(global, Value::String("out".into())).expect("out")
}

#[test]
fn native_argument_retention_matches_vm() {
    let cases = [
        "function f(a,b){return a+b;} var out=f(4,5);",
        "function f(a){return arguments.length*100+arguments[0]*10+arguments[2];} var out=f(4,5,6);",
        "function f(a,...r){return a*100+r.length*10+r[1];} var out=f(3,4,5);",
        "function f(a,b){return (a===undefined?10:a)+(b===undefined?20:b);} var out=f(2);",
        "var o={x:7,m:function(a){return this.x+arguments.length+a;}}; var out=o.m(3,4);",
        "function f(n){if(n===0)return arguments.length;return f(n-1,9);} var out=f(4);",
    ];
    for src in cases {
        let vm = result(src, false);
        let native = result(src, true);
        assert_eq!(format!("{vm:?}"), format!("{native:?}"), "{src}");
    }
}
