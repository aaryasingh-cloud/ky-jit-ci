//! Foreign thenable jobs and synchronous then getter continuations.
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
fn synchronous_lookup_deferred_call_and_receiver(){
    check("var x=0; var t={get then(){x=1;return function(r){r(this===t && x===2);};}}; var p=Promise.resolve(t); var sync=x===1; x=2; return p.then(function(v){return sync && v;});");
}
#[test]
fn getter_throw_rejects_without_escaping(){
    check("var e={}; var p=Promise.resolve({get then(){throw e;}}); return p.catch(function(v){return v===e;});");
}
#[test]
fn resolving_function_getter_throw_preserves_return(){
    check("var e={}, result; var p=new Promise(function(r){result=r({get then(){throw e;}});}); return p.catch(function(v){return v===e && result===undefined;});");
}
#[test]
fn thenable_resolves_only_once(){
    check("return Promise.resolve({then:function(r,j){r(7);j(8);throw 9;}}).then(function(v){return v===7;});");
}
#[test]
fn thenable_throw_rejects(){
    check("var e={}; return Promise.resolve({then:function(){throw e;}}).catch(function(v){return v===e;});");
}
#[test]
fn returned_thenable_is_assimilated(){
    check("return Promise.resolve(1).then(function(){return {get then(){return function(r){r(7);};}};}).then(function(v){return v===7;});");
}
#[test]
fn finally_waits_for_foreign_thenable(){
    check("var x=0; return Promise.resolve(3).finally(function(){return {then:function(r){x=1;r(9);}};}).then(function(v){return v===3 && x===1;});");
}
#[test]
fn noncallable_then_keeps_object(){
    check("var t={then:42}; return Promise.resolve(t).then(function(v){return v===t;});");
}

#[test]
fn resolving_function_metadata_and_nonconstructor(){
    check("return new Promise(function(r,j){var ok=r.name==='' && j.name==='' && r.length===1 && j.length===1;try{new r();ok=false;}catch(e){ok=ok && e instanceof TypeError;}r(ok);});");
}
#[test]
fn overridden_native_then_is_observable(){
    check("var orig=Promise.prototype.then, called=0; var p=Promise.resolve(7).then(function(){return Promise.resolve(8);}); Promise.prototype.then=function(r,j){called++;return orig.call(this,r,j);}; return orig.call(p,function(v){return v===8 && called===1;});");
}
