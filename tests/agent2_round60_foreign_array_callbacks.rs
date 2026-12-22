//! Real guest-frame array builtin continuations with native [[Realm]] intact.
use jx_ir::reference::interpreter::Value;
use jx_ir::vm::source::{run_source,run_source_vm};
fn yes(src:&str){
    assert_eq!(run_source(src).unwrap_or_else(|e|panic!("{e}: {src}")),Value::Bool(true),"{src}");
}
#[test] fn foreign_borrowed_map_runs_primary_guest_callback_once() {
    yes(r#"const r=$262.createRealm();let calls=0;const a=r.global.Array.prototype.map.call([20,21],x=>{calls++;return x*2});return calls===2 && a[0]===40 && a[1]===42 && Object.getPrototypeOf(a)===Array.prototype;"#);
}
#[test] fn foreign_array_from_runs_mapper_and_preserves_home_array() {
    yes(r#"const r=$262.createRealm();let calls=0;const a=r.global.Array.from([20,21],x=>{calls++;return x*2});return calls===2 && a[1]===42 && Object.getPrototypeOf(a)===r.global.Array.prototype;"#);
}
#[test] fn foreign_array_from_without_mapper_uses_home_array() {
    yes(r#"const r=$262.createRealm();const a=r.global.Array.from([40,42]);return a[1]===42 && Object.getPrototypeOf(a)===r.global.Array.prototype;"#);
}
#[test] fn foreign_map_preserves_receiver_species_from_primary() {
    yes(r#"const r=$262.createRealm();const a=[1,2].map; const out=r.global.Array.prototype.map.call([20,21],x=>x*2);return out[1]===42 && Object.getPrototypeOf(out)===Array.prototype;"#);
}
#[test] fn foreign_filter_guest_callback_order_and_result() {
    yes(r#"const r=$262.createRealm();let seen="";const a=r.global.Array.prototype.filter.call([1,21,2],x=>{seen+=x;return x>2});return seen==="1212" && a.length===1 && a[0]===21 && Object.getPrototypeOf(a)===Array.prototype;"#);
}
#[test] fn foreign_some_short_circuits_exactly_once() {
    yes(r#"const r=$262.createRealm();let n=0;const yes=r.global.Array.prototype.some.call([42,4,7],x=>{n++;return x===42});return yes===true && n===1;"#);
}
#[test] fn foreign_reduce_reenters_real_guest_functions() {
    yes(r#"const r=$262.createRealm();const cb=r.evalScript("(function(a,x){return a+x})");const sum=r.global.Array.prototype.reduce.call([20,22],cb,0);return sum===42;"#);
}
#[test] fn foreign_map_with_cross_realm_guest_callback() {
    yes(r#"const a=$262.createRealm(),b=$262.createRealm();const cb=a.evalScript("(x=>x*2)");const out=b.global.Array.prototype.map.call([20,21],cb);return out[1]===42;"#);
}
#[test] fn foreign_map_callback_exception_retains_guest_identity() {
    yes(r#"const r=$262.createRealm();let error;try{r.global.Array.prototype.map.call([1],()=>{throw new TypeError("primary")})}catch(e){error=e}return error && error.constructor===TypeError && !(error instanceof r.global.TypeError);"#);
}
#[test] fn foreign_map_native_error_uses_native_home_realm() {
    yes(r#"const r=$262.createRealm();let error;try{r.global.Array.prototype.map.call([1],42)}catch(e){error=e}return error && error.constructor===r.global.TypeError && !(error instanceof TypeError);"#);
}
#[test] fn nested_foreign_builtin_callbacks_have_separate_realm_state() {
    yes(r#"const a=$262.createRealm(),b=$262.createRealm();let count=0;const out=a.global.Array.prototype.map.call([20,21],x=>{count++;return b.global.Array.prototype.map.call([x],y=>y*2)[0]});return count===2 && out[1]===42;"#);
}
#[test] fn foreign_native_callback_survives_moving_heap() {
    let (v,mut vm)=run_source_vm(r#"const r=$262.createRealm();let n=0;const out=r.global.Array.prototype.map.call([20,21],x=>{n++;return x*2});return n===2 && out[1]===42;"#).unwrap();
    assert_eq!(v,Value::Bool(true));
    let shape=vm.object_shape();for _ in 0..4096{vm.heap.allocate(shape,0);}
    let stats=vm.collect_garbage(&[]);
    assert!(stats.compacted);
}
