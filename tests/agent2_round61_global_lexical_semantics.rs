use jx_ir::reference::interpreter::Value;
use jx_ir::vm::source::run_source;
fn yes(src:&str){
    assert_eq!(run_source(src).unwrap_or_else(|e|panic!("{e}: {src}")),Value::Bool(true),"{src}");
}
#[test] fn global_const_assignment_across_scripts_is_typeerror() {
    yes(r#"const r=$262.createRealm();r.evalScript("const x=42");let e;try{r.evalScript("x=9")}catch(x){e=x}return e && e.constructor===r.global.TypeError && r.evalScript("x")===42;"#);
}
#[test] fn class_global_lexical_is_immutable_across_scripts() {
    yes(r#"const r=$262.createRealm();r.evalScript("class C {}");let e;try{r.evalScript("C=12")}catch(x){e=x}return e && e.constructor===r.global.TypeError && typeof r.evalScript("C")==="function";"#);
}
#[test] fn global_script_let_is_mutable_and_does_not_become_property() {
    yes(r#"const r=$262.createRealm();r.evalScript("let x=3");r.evalScript("x=42");return r.evalScript("x")===42 && !Object.prototype.hasOwnProperty.call(r.global,"x");"#);
}
#[test] fn foreign_indirect_eval_let_does_not_persist() {
    yes(r#"const r=$262.createRealm();r.global.eval("let isolated=5");return r.global.eval("typeof isolated")==="undefined";"#);
}
#[test] fn foreign_indirect_eval_can_read_global_script_let() {
    yes(r#"const r=$262.createRealm();r.evalScript("let x=42");return r.global.eval("x")===42;"#);
}
#[test] fn foreign_indirect_eval_can_update_global_script_let() {
    yes(r#"const r=$262.createRealm();r.evalScript("let x=21");r.global.eval("x=x*2");return r.evalScript("x")===42;"#);
}
#[test] fn foreign_indirect_eval_does_not_leak_its_const() {
    yes(r#"const r=$262.createRealm();return r.global.eval("const local=42;local")===42 && r.global.eval("typeof local")==="undefined";"#);
}
#[test] fn foreign_nested_const_write_throws_home_error() {
    yes(r#"const r=$262.createRealm();r.evalScript("const x=3;function f(){x=4}");let e;try{r.global.f()}catch(x){e=x}return e && e.constructor===r.global.TypeError && r.evalScript("x")===3;"#);
}
#[test] fn repeated_scripts_const_redeclaration_rejected_without_mutation() {
    yes(r#"const r=$262.createRealm();r.evalScript("const x=42");let e;try{r.evalScript("let x=4")}catch(x){e=x}return e && e.constructor===r.global.SyntaxError && r.evalScript("x")===42;"#);
}
#[test] fn indirect_eval_can_shadow_persistent_lexical_temporarily() {
    yes(r#"const r=$262.createRealm();r.evalScript("let x=42");return r.global.eval("let x=3;x")===3 && r.evalScript("x")===42;"#);
}
