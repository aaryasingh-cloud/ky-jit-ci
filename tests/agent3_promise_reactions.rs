//! VM-only settled Promise reaction completion tests.
use jx_ir::runtime::value::Value;
use jx_ir::vm::{helpers::heap_get, source::run_source_vm};

fn check(src: &str) {
    let (value, vm) = run_source_vm(src).expect("verified VM execution");
    let Value::Object(promise) = value else { panic!("expected Promise"); };
    let f = &heap_get(&vm.heap,promise).unwrap().fields;
    assert_eq!(f.first(),Some(&Value::String("fulfilled".into())));
    assert_eq!(f.get(1),Some(&Value::Bool(true)));
}

#[test]
fn thrown_reaction_rejects() {
    check("var e={}; return Promise.resolve(1).then(function(){throw e;}).catch(function(x){return x===e;});");
}
#[test]
fn fulfilled_reaction_adopts_promise() {
    check("return Promise.resolve(1).then(function(){return Promise.resolve(7);}).then(function(x){return x===7;});");
}
#[test]
fn async_return_adopts_rejection() {
    check("var e={}; async function f(){return Promise.reject(e);} return f().catch(function(x){return x===e;});");
}
#[test]
fn finally_runs_on_rejection_without_arguments() {
    check("var e={}, n=0; return Promise.reject(e).finally(function(){n=arguments.length+1;}).catch(function(x){return x===e && n===1;});");
}
#[test]
fn finally_rejected_return_overrides_original() {
    check("var e={}; return Promise.resolve(1).finally(function(){return Promise.reject(e);}).catch(function(x){return x===e;});");
}
#[test]
fn async_finally_throw_overrides_original() {
    check("var e={}; return Promise.resolve(1).finally(async function(){throw e;}).catch(function(x){return x===e;});");
}
#[test]
fn passthrough_creates_distinct_promise() {
    check("var p=Promise.resolve(1), q=p.then(); return q.then(function(x){return p!==q && x===1;});");
}
