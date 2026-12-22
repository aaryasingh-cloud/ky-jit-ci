//! Strict guest-bytecode tests for foreign Script and guest closure home realms.
use jx_ir::reference::interpreter::Value;
use jx_ir::vm::source::{run_source,run_source_vm};

fn vm(src:&str)->Value {
    run_source(src).unwrap_or_else(|e|panic!("VM failed: {e}\n{src}"))
}
fn yes(src:&str){assert_eq!(vm(src),Value::Bool(true));}

#[test]
fn foreign_evalscript_returns_completion_and_keeps_global_distinct(){
    yes(r#"
        const a=$262.createRealm(), b=$262.createRealm();
        const x=a.evalScript("globalThis.answer=40; answer+2");
        const y=b.evalScript("globalThis.answer=7; answer+3");
        return x===42 && y===10 && a.global.answer===40 &&
          b.global.answer===7 && globalThis.answer===undefined &&
          a.global!==b.global;
    "#);
}
#[test]
fn guest_function_retains_foreign_global_when_called_from_primary(){
    yes(r#"
        const r=$262.createRealm();
        const f=r.evalScript("globalThis.factor=6; globalThis.f=function (x){return this===globalThis ? x*factor : -1}; f");
        return f(7)===42 && r.global.f===f && globalThis.factor===undefined;
    "#);
}
#[test]
fn foreign_guest_function_receives_primary_callback_and_return_value(){
    yes(r#"
        const r=$262.createRealm();
        const f=r.evalScript("globalThis.invoke=function(cb,n){return cb(n)+this.shift}; this.shift=11; invoke");
        const callback=(x)=>x*3;
        return f(callback,9)===38;
    "#);
}
#[test]
fn foreign_realm_guest_calls_foreign_realm_guest(){
    yes(r#"
        const a=$262.createRealm(),b=$262.createRealm();
        const fa=a.evalScript("globalThis.v=3; globalThis.f=function(x){return x+v}; f");
        const fb=b.evalScript("globalThis.v=5; globalThis.g=function(cb,x){return cb(x)+v}; g");
        return fb(fa,10)===18 && fa(1)===4 && a.global.v===3 && b.global.v===5;
    "#);
}
#[test]
fn foreign_evalscript_raises_real_home_realm_exception(){
    yes(r#"
        const r=$262.createRealm();
        let a,b;
        try {r.evalScript("throw new TypeError('foreign')")}catch(e){a=e}
        try {r.evalScript("null.noSuchProperty")}catch(e){b=e}
        return a && a.constructor===r.global.TypeError &&
          a instanceof r.global.TypeError && !(a instanceof TypeError) &&
          b && b.constructor===r.global.TypeError &&
          b instanceof r.global.TypeError && !(b instanceof TypeError);
    "#);
}
#[test]
fn foreign_indirect_eval_resolves_home_global(){
    yes(r#"
        const r=$262.createRealm();
        const f=r.evalScript("globalThis.x=35; globalThis.f=function(){return (0,eval)('x+7')}; f");
        return f()===42;
    "#);
}
#[test]
fn physically_migrated_foreign_guest_functions_survive_moving_gc(){
    let (result,mut interp)=run_source_vm(r#"
        const r=$262.createRealm();
        const f=r.evalScript("globalThis.base=21; globalThis.timesTwo=function(){return base*2}; timesTwo");
        return f()===42;
    "#).expect("foreign function activation");
    assert_eq!(result,Value::Bool(true));
    assert_eq!(interp.realms.len(),2);
    assert!(!interp.realms[1].guest_functions.is_empty());
    let shape=interp.object_shape();
    for _ in 0..4096{interp.heap.allocate(shape,0);}
    let s=interp.collect_garbage(&[]);
    assert!(s.compacted);
    assert!(interp.heap.physically_owned_ordinary_count()>0);
}

#[test]
fn foreign_guest_allocations_have_own_realm_prototypes(){
    yes(r#"
        const r=$262.createRealm();
        const values=r.evalScript("({o:{k:1},a:[1,2],f:function(){return 5}})");
        return Object.getPrototypeOf(values.o)===r.global.Object.prototype &&
          Object.getPrototypeOf(values.a)===r.global.Array.prototype &&
          Object.getPrototypeOf(values.f)===r.global.Function.prototype &&
          Object.getPrototypeOf(values.f.prototype)===r.global.Object.prototype &&
          Object.getPrototypeOf(values)===r.global.Object.prototype;
    "#);
}
#[test]
fn foreign_function_constructor_is_realm_tagged_from_primary_caller(){
    yes(r#"
        const r=$262.createRealm();
        const fun=r.global.Function("return this===globalThis");
        return typeof fun==="function" && fun()===true &&
          Object.getPrototypeOf(fun)===r.global.Function.prototype &&
          Object.getPrototypeOf(fun.prototype)===r.global.Object.prototype;
    "#);
}
#[test]
fn detached_returned_foreign_closure_uses_home_global_and_intrinsics(){
    yes(r#"
        const r=$262.createRealm();
        const f=r.evalScript("globalThis.x=21; function outer(){return function(){return [x*2,{a:1}]}}; outer()");
        const v=f();
        return v[0]===42 && Object.getPrototypeOf(v)===r.global.Array.prototype &&
           Object.getPrototypeOf(v[1])===r.global.Object.prototype &&
           Object.getPrototypeOf(f)===r.global.Function.prototype;
    "#);
}
