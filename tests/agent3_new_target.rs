//! Verified VM-only lexical new.target regression tests.
use jx_ir::runtime::value::Value;
use jx_ir::vm::source::run_source;

fn check(src: &str) {
    assert_eq!(run_source(src).expect("VM-only execution"), Value::Bool(true));
}

#[test]
fn lexical_target_survives_constructor_return() {
    check("function F(){this.read=()=>()=>new.target;} var a=new F(); return a.read()()===F;");
}

#[test]
fn ordinary_call_and_constructor_have_distinct_targets() {
    check("function F(){return new.target;} var a=F(); var b=new F(); return a===undefined && b===F;");
}

#[test]
fn parameter_default_captures_constructor_target() {
    check("function F(f=()=>new.target){this.read=f;} var a=new F(); return a.read()===F;");
}

#[test]
fn inherited_constructor_uses_most_derived_target() {
    check("class A {constructor(){this.read=()=>new.target;}} class B extends A {} var b=new B(); return b.read()===B;");
}

#[test]
fn ordinary_inner_function_does_not_inherit_target() {
    check("function F(){this.read=function(){return ()=>new.target;};} var f=new F(); return f.read()()===undefined;");
}

#[test]
fn class_constructor_is_not_replaced_by_nested_function() {
    check("class A {constructor(){function hidden(){return 99;} this.x=hidden();}} var a=new A(); return a.x===99 && A.prototype.constructor===A;");
}

#[test]
fn computed_constructor_method_does_not_replace_real_constructor_body() {
    check("class A {constructor(){this.x=1;} ['constructor'](){return 2;}} var a=new A(); return a.x===1 && a.constructor()===2;");
}
