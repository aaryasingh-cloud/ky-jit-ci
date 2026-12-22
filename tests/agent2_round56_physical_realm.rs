//! Round 56 integration: realm-tagged callable native accessors on Agent1's
//! physically owned ordinary JX-VM objects, with observable Proxy/GC behavior.
//! Uses the real bytecode source loader and one canonical VM heap.
use jx_ir::reference::interpreter::Value;
use jx_ir::vm::source::{run_source, run_source_vm};

fn run(src:&str)->Value {
    run_source(src).unwrap_or_else(|e|panic!("JX-VM failed: {e}\n{src}"))
}

#[test]
fn foreign_regexp_accessor_is_callable_with_correct_native_metadata() {
    let src=r#"
        const f=$262.createRealm().global;
        const getter=Object.getOwnPropertyDescriptor(f.RegExp.prototype,"source").get;
        return f.RegExp.prototype.source==="(?:)" &&
          Reflect.get(f.RegExp.prototype,"source",f.RegExp.prototype)==="(?:)" &&
          typeof getter==="function" &&
          getter.name==="get source" && getter.length===0 &&
          getter.call(f.RegExp.prototype)==="(?:)";
    "#;
    assert_eq!(run(src),Value::Bool(true));
}

#[test]
fn cross_realm_proxy_get_and_descriptor_traps_preserve_order() {
    let src=r#"
        const f=$262.createRealm().global;
        const t=f.RegExp.prototype;
        const calls=[];
        const p=new Proxy(t,{
          get(target,key,receiver) {
            calls.push("get:"+key);
            return Reflect.get(target,key,target);
          },
          getOwnPropertyDescriptor(target,key) {
            calls.push("desc:"+key);
            return Reflect.getOwnPropertyDescriptor(target,key);
          }
        });
        const s=p.source;
        const d=Object.getOwnPropertyDescriptor(p,"source");
        return s==="(?:)" && typeof d.get==="function" &&
          d.get.call(t)==="(?:)" &&
          calls.length===2 && calls[0]==="get:source" &&
          calls[1]==="desc:source";
    "#;
    assert_eq!(run(src),Value::Bool(true));
}

#[test]
fn cross_realm_proxy_wrong_receiver_throws_home_typeerror() {
    let src=r#"
        const f=$262.createRealm().global;
        const p=new Proxy(f.RegExp.prototype,{
          get(target,key,receiver) {return Reflect.get(target,key,receiver);}
        });
        let error;
        try {const ignored=p.source;} catch(e){error=e;}
        return error && error.constructor===f.TypeError &&
          error instanceof f.TypeError && !(error instanceof TypeError);
    "#;
    assert_eq!(run(src),Value::Bool(true));
}

#[test]
fn native_physical_object_handles_survive_cross_realm_gc_compaction() {
    let (value,mut vm)=run_source_vm(
        "var other=$262.createRealm().global; other.marker=37; return other.marker;"
    ).expect("crossrealm source");
    assert_eq!(value,Value::Int(37));
    assert_eq!(vm.realms.len(),2);
    assert!(vm.heap.physically_owned_ordinary_count()>=2,
        "foreign global and guest record should have authoritative native GcHeap storage");
    let shape=vm.object_shape();
    for _ in 0..4096 {vm.heap.allocate(shape,0);}
    let stats=vm.collect_garbage(&[]);
    assert!(stats.compacted);
    let Value::Object(foreign_global)=vm.realms[1].global else {
        panic!("foreign global lost after compaction")
    };
    assert!(foreign_global.0<vm.heap.object_count());
    assert!(vm.heap.pin_physical_root(foreign_global).is_some(),
        "foreign intrinsic global must rebind to current native owner");
    assert!(vm.heap.physically_owned_ordinary_count()>0);
}
