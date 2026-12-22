//! Foreign Script parse failures and home-Realm native direct-result contracts.
//! No AST/reference fallback: run_source drives the production verified JX-VM.
use jx_ir::reference::interpreter::Value;
use jx_ir::vm::source::run_source;

fn yes(js:&str) {
    let got=run_source(js).unwrap_or_else(|e|panic!("JX-VM failed: {e}\n{js}"));
    assert_eq!(got,Value::Bool(true),"{js}");
}

#[test]
fn foreign_eval_early_error_is_foreign_syntax_error() {
    yes(r#"
        const r=$262.createRealm(); let e;
        try { r.evalScript("let = ;") } catch(ex) { e=ex }
        return e && e.constructor===r.global.SyntaxError &&
          e instanceof r.global.SyntaxError && !(e instanceof SyntaxError);
    "#);
}
#[test]
fn foreign_eval_invalid_new_target_is_foreign_syntax_error() {
    yes(r#"
        const r=$262.createRealm(); let e;
        try { r.evalScript("new.target") } catch(ex) {e=ex}
        return e && e.constructor===r.global.SyntaxError &&
          !(e instanceof SyntaxError);
    "#);
}
#[test]
fn foreign_object_keys_direct_result_uses_callee_array_realm() {
    yes(r#"
        const r=$262.createRealm(),a=r.global.Object.keys({x:1});
        return a[0]==="x" && Object.getPrototypeOf(a)===r.global.Array.prototype &&
          Object.getPrototypeOf(a)!==Array.prototype;
    "#);
}
#[test]
fn foreign_object_values_direct_result_uses_callee_array_realm() {
    yes(r#"
        const r=$262.createRealm(),a=r.global.Object.values({x:42});
        return a[0]===42 && Object.getPrototypeOf(a)===r.global.Array.prototype;
    "#);
}
#[test]
fn foreign_object_entries_nested_arrays_use_callee_realm() {
    yes(r#"
        const r=$262.createRealm(),a=r.global.Object.entries({x:42});
        return a[0][0]==="x" && a[0][1]===42 &&
          Object.getPrototypeOf(a)===r.global.Array.prototype &&
          Object.getPrototypeOf(a[0])===r.global.Array.prototype;
    "#);
}
#[test]
fn foreign_own_property_names_and_reflect_own_keys_realm() {
    yes(r#"
        const r=$262.createRealm();
        const a=r.global.Object.getOwnPropertyNames({x:1});
        const b=r.global.Reflect.ownKeys({x:1});
        return a[0]==="x" && b[0]==="x" &&
          Object.getPrototypeOf(a)===r.global.Array.prototype &&
          Object.getPrototypeOf(b)===r.global.Array.prototype;
    "#);
}
