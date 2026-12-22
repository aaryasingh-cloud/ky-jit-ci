//! Native Promise executor and once-only resolution tests.
use jx_ir::runtime::value::Value;
use jx_ir::vm::{helpers::heap_get,source::run_source_vm};

fn check(src:&str){
    let (v,vm)=run_source_vm(src).expect("verified VM execution");
    let Value::Object(o)=v else {panic!("expected Promise");};
    let f=&heap_get(&vm.heap,o).unwrap().fields;
    assert_eq!(f.first(),Some(&Value::String("fulfilled".into())));
    assert_eq!(f.get(1),Some(&Value::Bool(true)));
}
#[test]
fn synchronous_executor_and_deferred_reaction(){
    check("var x=0; var p=new Promise(function(resolve){x=1;resolve(7);}); var sync=x===1; x=2; return p.then(function(v){return sync && x===2 && v===7;});");
}
#[test]
fn resolve_and_reject_share_once_cell(){
    check("return new Promise(function(resolve,reject){resolve(7); reject(8); resolve(9);}).then(function(v){return v===7;});");
}
#[test]
fn executor_throw_rejects_with_identity(){
    check("var e={}; return new Promise(function(){throw e;}).catch(function(v){return v===e;});");
}
#[test]
fn throw_after_resolve_is_ignored(){
    check("return new Promise(function(resolve){resolve(3);throw 9;}).then(function(v){return v===3;});");
}
#[test]
fn escaped_resolver_settles_registered_reactions(){
    check("var resolve; var p=new Promise(function(r){resolve=r;}); var q=p.then(function(v){return v===5;}); resolve(5); return q;");
}
#[test]
fn adoption_locks_out_later_reject(){
    check("var r; var p=new Promise(function(resolve){r=resolve;}); var q=new Promise(function(resolve,reject){resolve(p);reject(2);}); r(7); return q.then(function(v){return v===7;});");
}
#[test]
fn constructor_alias_and_spread(){
    check("var P=Promise; var args=[function(r){r(6);}]; return new P(...args).then(function(v){return v===6;});");
}
#[test]
fn rejects_noncallable_executor(){
    check("try{new Promise(1);}catch(e){return Promise.resolve(e instanceof TypeError);}return Promise.resolve(false);");
}
