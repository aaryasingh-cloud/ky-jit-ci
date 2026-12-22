use jx_ir::runtime::value::Value;
use jx_ir::vm::{helpers::heap_get,source::run_source_vm};
fn check(src:&str){
    let (v,vm)=run_source_vm(src).expect("verified VM execution");
    let Value::Object(o)=v else {panic!("expected Promise")};
    let f=&heap_get(&vm.heap,o).unwrap().fields;
    assert_eq!(f.first(),Some(&Value::String("fulfilled".into())));
    assert_eq!(f.get(1),Some(&Value::Bool(true)));
}
#[test]
fn all_preserves_order_for_pending_inputs(){
    check("var r;var p=new Promise(function(a){r=a;});var q=Promise.all([p,Promise.resolve(2),3]);r(1);return q.then(function(a){return a.length===3 && a[0]===1 && a[1]===2 && a[2]===3;});");
}
#[test]
fn all_rejection_identity(){
    check("var e={};return Promise.all([1,Promise.reject(e)]).catch(function(v){return v===e;});");
}
#[test]
fn empty_all_and_all_settled(){
    check("return Promise.all([Promise.all([]),Promise.allSettled([])]).then(function(v){return v[0].length===0 && v[1].length===0;});");
}
#[test]
fn all_settled_status_and_order(){
    check("var e={};return Promise.allSettled([Promise.resolve(1),Promise.reject(e),3]).then(function(v){return v.length===3 && v[0].status==='fulfilled' && v[0].value===1 && v[1].status==='rejected' && v[1].reason===e && v[2].value===3;});");
}
#[test]
fn race_first_settlement(){
    check("var r;var p=new Promise(function(a){r=a;});var q=Promise.race([p,Promise.resolve(2)]);r(1);return q.then(function(v){return v===2;});");
}
#[test]
fn race_empty_stays_pending(){
    let (v,vm)=run_source_vm("return Promise.race([]);").unwrap();
    let Value::Object(o)=v else {panic!("expected Promise")};
    assert_eq!(heap_get(&vm.heap,o).unwrap().fields.first(),Some(&Value::String("pending".into())));
}
#[test]
fn any_fulfills_first_success(){
    check("return Promise.any([Promise.reject(1),Promise.resolve(2)]).then(function(v){return v===2;});");
}
#[test]
fn any_aggregate_error_order(){
    check("var r;var p=new Promise(function(a,b){r=b;});var q=Promise.any([p,Promise.reject(2)]);r(1);return q.catch(function(e){return e.name==='AggregateError' && e.errors.length===2 && e.errors[0]===1 && e.errors[1]===2;});");
}
#[test]
fn any_empty_aggregate_error(){
    check("return Promise.any([]).catch(function(e){return e.name==='AggregateError' && e.errors.length===0;});");
}
#[test]
fn ordinary_thenable_is_assimilated(){
    check("return Promise.all([{then:function(r,j){r(7);j(9);}}]).then(function(v){return v[0]===7;});");
}
#[test]
fn noniterable_rejects(){
    check("return Promise.all(42).catch(function(e){return e.name==='TypeError';});");
}
#[test]
fn string_iteration(){
    check("return Promise.all('abc').then(function(v){return v.length===3 && v[0]==='a' && v[2]==='c';});");
}
#[test]
fn custom_iterator_getter_and_next_once(){
    check("var n=0,gets=0,seen=0;var i={get next(){gets++;return function(){seen++;return n<2?{done:false,value:++n}:{done:true};};}};var o={get [Symbol.iterator](){return function(){return i;};}};var p=Promise.all(o);var ok=seen===3 && gets===1;return p.then(function(v){return ok && v.length===2 && v[0]===1 && v[1]===2;});");
}
#[test]
fn iterator_result_done_throw_no_close(){
    check("var e={},closed=0;var it={next:function(){return {get done(){throw e;},get value(){throw 9;}};},return:function(){closed++;return {};}};var o={};o[Symbol.iterator]=function(){return it;};return Promise.all(o).catch(function(v){return v===e && closed===0;});");
}
#[test]
fn iterator_result_value_throw_no_close(){
    check("var e={},closed=0;var it={next:function(){return {done:false,get value(){throw e;}};},return:function(){closed++;return {};}};var o={};o[Symbol.iterator]=function(){return it;};return Promise.race(o).catch(function(v){return v===e && closed===0;});");
}
#[test]
fn iterator_method_throw_rejects(){
    check("var e={},o={};o[Symbol.iterator]=function(){throw e;};return Promise.any(o).catch(function(v){return v===e;});");
}
#[test]
fn iterator_next_throw_rejects(){
    check("var e={},o={};o[Symbol.iterator]=function(){return {next:function(){throw e;}};};return Promise.allSettled(o).catch(function(v){return v===e;});");
}
#[test]
fn foreign_then_getter_throw_is_element_rejection(){
    check("var e={};return Promise.allSettled([{get then(){throw e;}},7]).then(function(v){return v[0].status==='rejected' && v[0].reason===e && v[1].value===7;});");
}
#[test]
fn generator_iterable(){
    check("function* g(){yield 2;yield 3;}return Promise.all(g()).then(function(v){return v.length===2 && v[0]===2 && v[1]===3;});");
}
#[test]
fn nested_combinator_in_iterator(){
    check("var p,n=0,o={};o[Symbol.iterator]=function(){return {next:function(){if(n++)return {done:true};p=Promise.all([3]);return {done:false,value:p};}};};return Promise.all(o).then(function(v){return v[0][0]===3;});");
}
