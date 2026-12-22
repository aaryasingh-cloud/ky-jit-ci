//! FIFO Promise reaction jobs, independent of the AST interpreter.
use jx_ir::runtime::value::Value;
use jx_ir::vm::{helpers::heap_get, source::run_source_vm};

fn check(src: &str) {
    let (value, vm) = run_source_vm(src).expect("VM-only execution");
    let Value::Object(o) = value else { panic!("expected object"); };
    let fields = &heap_get(&vm.heap,o).unwrap().fields;
    assert_eq!(fields.first(),Some(&Value::String("fulfilled".into())));
    assert_eq!(fields.get(1),Some(&Value::Bool(true)));
}
#[test]
fn reaction_runs_after_script() {
    check("var x=0; var p=Promise.resolve(1).then(function(){return x===2;}); x=2; return p;");
}
#[test]
fn fifo_and_chained_jobs() {
    check("var x=''; var p=Promise.resolve(1); var q=p.then(function(){x+='a';}).then(function(){return x==='ab';}); p.then(function(){x+='b';}); return q;");
}
#[test]
fn nested_reaction_goes_to_queue_tail() {
    check("var x=''; var p=Promise.resolve(1); var q=p.then(function(){x+='a'; p.then(function(){x+='c';});}); p.then(function(){x+='b';}); return q.then(function(){return x==='abc';});");
}
#[test]
fn returned_pending_chain_is_adopted() {
    check("var p=Promise.resolve(1); return p.then(function(){return p.then(function(){return 7;});}).then(function(x){return x===7;});");
}
#[test]
fn self_resolution_rejects() {
    check("var p=Promise.resolve(1).then(function(){return p;}); return p.catch(function(e){return e instanceof TypeError;});");
}
#[test]
fn finally_waits_for_returned_chain() {
    check("var x=0; var p=Promise.resolve(1); return p.finally(function(){return p.then(function(){x=2;});}).then(function(v){return v===1 && x===2;});");
}
#[test]
fn strict_reaction_receiver_is_undefined() {
    check("return Promise.resolve(1).then(function(){'use strict';return this===undefined;});");
}
