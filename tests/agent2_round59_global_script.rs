use jx_ir::reference::interpreter::Value;
use jx_ir::vm::source::{run_source,run_source_vm};

fn yes(js:&str) {
    let actual=run_source(js).unwrap_or_else(|e|panic!("VM {e}\n{js}"));
    assert_eq!(actual,Value::Bool(true),"{js}");
}
#[test] fn global_script_let_survives_independent_evaluations() {
    yes(r#"const r=$262.createRealm();r.evalScript("let x=17");return r.evalScript("x+25")===42;"#);
}
#[test] fn global_script_const_survives_independent_evaluations() {
    yes(r#"const r=$262.createRealm();r.evalScript("const x=21");return r.evalScript("x*2")===42;"#);
}
#[test] fn global_script_lexical_not_global_object_property() {
    yes(r#"const r=$262.createRealm();r.evalScript("let x=42");return r.evalScript("x")===42 && r.global.x===undefined && !Object.prototype.hasOwnProperty.call(r.global,"x");"#);
}
#[test] fn global_script_closure_observes_later_lexical_update() {
    yes(r#"const r=$262.createRealm();const f=r.evalScript("let x=20; function f(){return x};f");r.evalScript("x=42");return f()===42;"#);
}
#[test] fn global_script_function_and_lexical_share_live_env() {
    yes(r#"const r=$262.createRealm();r.evalScript("let x=41;function plus(){return x+1}");return r.global.plus()===42 && r.evalScript("plus()")===42;"#);
}
#[test] fn global_script_redeclaration_throws_home_syntax_error() {
    yes(r#"const r=$262.createRealm();r.evalScript("let x=1");let caught;try{r.evalScript("let x=2")}catch(e){caught=e}return caught && caught.constructor===r.global.SyntaxError && r.evalScript("x")===1;"#);
}
#[test] fn foreign_realms_have_distinct_global_lexical_bindings() {
    yes(r#"const a=$262.createRealm(),b=$262.createRealm();a.evalScript("let x=41");b.evalScript("let x=21");return a.evalScript("x+1")===42 && b.evalScript("x*2")===42 && typeof x==="undefined";"#);
}
#[test] fn global_script_var_still_exposes_global_property() {
    yes(r#"const r=$262.createRealm();r.evalScript("var answer=42");return r.global.answer===42 && r.evalScript("answer")===42;"#);
}
#[test] fn direct_eval_local_lexical_does_not_escape() {
    yes(r#"const r=$262.createRealm();r.evalScript("function f(){eval('let local=2');return typeof local}");return r.global.f()==="undefined";"#);
}
#[test] fn closure_captures_global_lexical_across_native_gc() {
    let (v,mut vm)=run_source_vm(r#"const r=$262.createRealm();const f=r.evalScript("let x=42;function f(){return x};f");return f()===42;"#).unwrap();
    assert_eq!(v,Value::Bool(true));
    assert_eq!(vm.realms.len(),2);
    assert!(vm.realms[1].global_lexical.is_some());
    let shape=vm.object_shape();
    for _ in 0..4096 {vm.heap.allocate(shape,0);}
    let stats=vm.collect_garbage(&[]);
    assert!(stats.compacted);
    assert!(vm.realms[1].global_lexical.is_some());
}
#[test] fn typeof_global_binding_survives_second_script() {
    yes(r#"const r=$262.createRealm();r.evalScript("const ready=true");return r.evalScript("typeof ready")==="boolean";"#);
}
#[test] fn global_script_lexical_assignment_visible_later() {
    yes(r#"const r=$262.createRealm();r.evalScript("let x=3");r.evalScript("x*=14");return r.evalScript("x")===42;"#);
}
