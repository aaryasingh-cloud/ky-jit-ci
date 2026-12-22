//! VM-only regression tests for settled await and async abrupt completion.
use jx_ir::reference::interpreter::Value;
use jx_ir::vm::{helpers::heap_get, source::run_source_vm};

fn assert_fulfilled_true(src: &str) {
    let (value, vm) = run_source_vm(src).expect("verified VM execution");
    let Value::Object(promise) = value else { panic!("expected Promise"); };
    let fields = &heap_get(&vm.heap, promise).unwrap().fields;
    assert_eq!(fields.first(), Some(&Value::String("fulfilled".into())));
    assert_eq!(fields.get(1), Some(&Value::Bool(true)));
}

#[test]
fn await_rejection_preserves_identity_in_catch() {
    assert_fulfilled_true("var marker={}; async function f(){try{await Promise.reject(marker); return false;}catch(e){return e===marker;}} return f();");
}

#[test]
fn async_throw_rejects_instead_of_escaping_to_caller() {
    assert_fulfilled_true("var marker={}; async function f(){throw marker;} return f().catch(function(e){return e===marker;});");
}

#[test]
fn await_rejection_runs_finally_and_rejects() {
    let (value, vm) = run_source_vm("var marker={}; async function f(){try{await Promise.reject(marker);}finally{marker.closed=true;}} return f().catch(function(e){return e===marker && e.closed===true;});").expect("verified VM execution");
    let Value::Object(promise) = value else { panic!("expected Promise"); };
    let fields = &heap_get(&vm.heap, promise).unwrap().fields;
    assert_eq!(fields.first(), Some(&Value::String("fulfilled".into())));
    assert_eq!(fields.get(1), Some(&Value::Bool(true)));
}
