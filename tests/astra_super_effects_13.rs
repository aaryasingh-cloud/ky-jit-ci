//! Checks that superclass method lookup precedes argument side effects.
#![cfg(all(target_arch = "x86_64", target_os = "linux"))]
use jx_ir::{backend::baseline::CompiledUnit, frontend::parse_script_only,
    lower::semantic_to_bytecode::BytecodeLowerer, runtime::value::Value,
    vm::{interpreter::Interpreter, verify::verify_module}};

fn check(source: &str, expected: i32) {
    let module = BytecodeLowerer::lower_program(&parse_script_only(source).unwrap()).unwrap().module;
    verify_module(&module).unwrap();
    let read_out = |vm: &Interpreter| {
        let Value::Object(global) = vm.global_env.clone().unwrap() else { panic!("missing global") };
        let object = jx_ir::vm::helpers::heap_get(&vm.heap, global).unwrap();
        let shape = vm.heap.get_shape(object.shape_id).unwrap();
        let slot = shape.field_names.iter().position(|name| name == "out").unwrap();
        object.fields[slot].clone()
    };
    let mut vm = Interpreter::new();
    vm.run(&module).unwrap();
    let vm_result = read_out(&vm);
    let mut native = Interpreter::new();
    CompiledUnit::compile(&module).unwrap().run_program(&mut native).unwrap();
    let native_result = read_out(&native);
    assert_eq!((vm_result, native_result), (Value::Int(expected), Value::Int(expected)));
}

#[test]
fn getter_spread() {
    check(r#"
var n=0;
class A { get m(){ n=n*10+1; return function(x,y){return n*10+this.v+x+y}; } }
class B extends A { f(){ this.v=1; return super.m(...args()); } }
function args(){n=n*10+2; n=n*10+3; return [1,2];}
var out=new B().f();
"#, 1234);
}

#[test]
fn computed_base() {
    check(r#"
class A { m(){return 1;} }
class B extends A { f(){return super[key()](arg());} }
var n=0;
function key(){Object.setPrototypeOf(B.prototype,{m(x){return 20+x;}}); n++; return "m";}
function arg(){return n+2;}
var out=new B().f();
"#, 23);
}

#[test]
fn static_receiver() {
    check(r#"
class A { static m(x){return this.v+x;} }
class B extends A { static f(){return super.m(change());} }
B.v=40;
function change(){ A.m=function(){return 0;}; return 2; }
var out=B.f();
"#, 42);
}

#[test]
fn getter_abrupt() {
    check(r#"
var out=0;
class A { get m(){throw 7;} }
class B extends A { f(){return super.m(out=100);} }
try { new B().f(); } catch(e){out+=e;}
"#, 7);
}

#[test]
fn proxy_receiver() {
    check(r#"
var out=0;
class A {}
class B extends A { f(){return super.m(out=out*10+2);} }
var b=new B();
Object.setPrototypeOf(B.prototype,new Proxy({}, {get(t,k,r){
    out=r===b ? 1 : 9;
    return function(x){return x*10+(this===b?3:0);};
}}));
out=b.f();
"#, 123);
}

#[test]
fn noncallable() {
    check(r#"
var out=0;
class A { get m(){out=1; return null;} }
class B extends A { f(){return super.m(out=out*10+2);} }
try {new B().f();} catch(e){if(!(e instanceof TypeError)) out=-1;}
"#, 12);
}

#[test]
fn nested_inherited() {
    check(r#"
var out=0;
class A { m(x,y){return x*100+y*10+this.z;} }
class B extends A {}
class C extends B { f(){this.z=3;return super.m(++out, ++out);} }
out=new C().f();
"#, 123);
}
