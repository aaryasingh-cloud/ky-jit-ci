use jx_ir::reference::interpreter::Value;
use jx_ir::vm::source::{run_source,run_source_vm};

fn js(source:&str)->Value{run_source(source).unwrap_or_else(|e|panic!("VM JX-VM source failed: {e}\n{source}"))}

#[test]
fn realms_are_distinct_actual_heap_objects_and_intrinsics(){
 let script=r#"
  const one=$262.createRealm().global;
  const two=$262.createRealm().global;
  return one!==globalThis && one!==two &&
    one.globalThis===one && two.globalThis===two &&
    one.Object!==Object && two.Object!==one.Object &&
    one.Object.prototype!==Object.prototype &&
    two.Object.prototype!==one.Object.prototype &&
    one.RegExp!==RegExp && one.RegExp!==two.RegExp &&
    one.RegExp.prototype!==RegExp.prototype &&
    one.RegExp.prototype!==two.RegExp.prototype &&
    one.TypeError!==TypeError && one.TypeError!==two.TypeError &&
    one.TypeError.prototype!==TypeError.prototype &&
    one.TypeError.prototype!==two.TypeError.prototype;
 "#;
 assert_eq!(js(script),Value::Bool(true));
}
#[test]
fn realm_specific_native_getter_raises_in_home_realm_and_preserves_identity(){
 let script=r#"
   const outer=RegExp.prototype;
   const other=$262.createRealm().global;
   const foreign=other.RegExp.prototype;
   const own=Object.getOwnPropertyDescriptor(outer,"global").get;
   const detached=Object.getOwnPropertyDescriptor(foreign,"global").get;
   let first, second;
   try{own.call(foreign)}catch(e){first=e}
   try{detached.call(outer)}catch(e){second=e}
   return first instanceof TypeError &&
     first.constructor===TypeError &&
     !(first instanceof other.TypeError) &&
     second instanceof other.TypeError &&
     second.constructor===other.TypeError &&
     !(second instanceof TypeError);
 "#;
 assert_eq!(js(script),Value::Bool(true));
}
#[test]
fn per_realm_regexp_getters_have_separate_native_function_identifiers(){
 let script=r#"
  const a=$262.createRealm().global, b=$262.createRealm().global;
  const k="source";
  let first=Object.getOwnPropertyDescriptor(a.RegExp.prototype,k).get;
  let second=Object.getOwnPropertyDescriptor(b.RegExp.prototype,k).get;
  let current=Object.getOwnPropertyDescriptor(RegExp.prototype,k).get;
  let e1,e2;
  try{first.call(b.RegExp.prototype)}catch(e){e1=e}
  try{second.call(a.RegExp.prototype)}catch(e){e2=e}
  return first!==second && first!==current && second!==current &&
     e1.constructor===a.TypeError && e2.constructor===b.TypeError &&
     first.call(a.RegExp.prototype)==="(?:)" &&
     second.call(b.RegExp.prototype)==="(?:)";
 "#;
 assert_eq!(js(script),Value::Bool(true));
}
#[test]
fn global_own_writes_are_independent_between_realms(){
 let script=r#"
   const a=$262.createRealm().global,b=$262.createRealm().global;
   a.x=123;
   a.RegExp="overridden";
   b.name="name";
   return a.x===123 && b.x===undefined && globalThis.x===undefined &&
       a.RegExp==="overridden" && b.RegExp!==RegExp &&
       RegExp.prototype!==b.RegExp.prototype && globalThis.name===undefined;
 "#;
 assert_eq!(js(script),Value::Bool(true));
}
#[test]
fn moving_gc_keeps_realm_global_and_intrinsic_roots_valid(){
 let source="var a=$262.createRealm().global; var b=$262.createRealm().global; return a!==b;";
 let (v,mut vm)=run_source_vm(source).expect("guest realm create");
 assert_eq!(v,Value::Bool(true));
 assert_eq!(vm.realms.len(),3);
 let before=vm.realms.iter().map(|r|r.intrinsic_prototypes["RegExp"]).collect::<Vec<_>>();
 // Generate enough unreachable objects for forced major compaction.
 let shape=vm.object_shape();
 for _ in 0..4096{vm.heap.allocate(shape,0);}
 let stats=vm.collect_garbage(&[]);
 assert!(stats.compacted);
 let after=vm.realms.iter().map(|r|r.intrinsic_prototypes["RegExp"]).collect::<Vec<_>>();
 for (i,r) in vm.realms.iter().enumerate(){
   let Value::Object(g)=r.global else{panic!("realm global not heap object")};
   assert!(g.0<vm.heap.object_count());
   assert!(after[i].0<vm.heap.object_count());
   assert!(vm.heap.get(after[i]).shape_id<vm.heap.shape_count() as u32);
 }
 // A compacting collection can preserve existing live indexes when all
 // dead allocations follow the realm objects. Verify every realm-owned
 // pointer remains valid and distinct; no numerical relocation is required.
 assert_eq!(before.len(),after.len());
 assert_ne!(after[0],after[1]);
 assert_ne!(after[1],after[2]);
}

#[test]
fn cross_realm_construct_uses_real_home_proto_and_error_constructor(){
 let src=r#"
   const other=$262.createRealm().global;
   let re=new other.RegExp("a","g");
   let ex=new other.TypeError("mine");
   let ar=new other.Array(1,2,3);
   return Object.getPrototypeOf(re)===other.RegExp.prototype
      && re instanceof other.RegExp
      && !(re instanceof RegExp)
      && Object.getPrototypeOf(ex)===other.TypeError.prototype
      && ex.constructor===other.TypeError
      && ex instanceof other.TypeError
      && !(ex instanceof TypeError)
      && Object.getPrototypeOf(ar)===other.Array.prototype;
 "#;
 assert_eq!(js(src),Value::Bool(true));
}

#[test]
fn foreign_builtin_function_prototype_and_error_constructor_inheritance(){
 let src=r#"
   const other=$262.createRealm().global;
   const second=$262.createRealm().global;
   return Object.getPrototypeOf(other.RegExp)===other.Function.prototype &&
     Object.getPrototypeOf(other.RegExp)!==Function.prototype &&
     Object.getPrototypeOf(other.RegExp)!==Object.getPrototypeOf(second.RegExp) &&
     Object.getPrototypeOf(other.TypeError)===other.Error &&
     Object.getPrototypeOf(other.TypeError.prototype)===other.Error.prototype &&
     Object.getPrototypeOf(other.Error)===other.Function.prototype &&
     Object.getPrototypeOf(other.RegExp.prototype)===other.Object.prototype;
 "#;
 assert_eq!(js(src),Value::Bool(true));
}

#[test]
fn foreign_regexp_function_call_uses_its_home_realm_prototype(){
 let js_code=r#"
   const r1=$262.createRealm().global;
   const r2=$262.createRealm().global;
   const re=r1.RegExp("x","gi");
   const arr=r2.Array(1,2,3);
   return Object.getPrototypeOf(re)===r1.RegExp.prototype &&
      re instanceof r1.RegExp && !(re instanceof RegExp) &&
      Object.getPrototypeOf(arr)===r2.Array.prototype &&
      arr instanceof r2.Array && !(arr instanceof Array) &&
      Array.isArray(arr);
 "#;
 assert_eq!(js(js_code),Value::Bool(true));
}

#[test]
fn foreign_global_intrinsic_own_property_descriptors_are_standard(){
 let src=r#"
  const g=$262.createRealm().global;
  const c=Object.getOwnPropertyDescriptor(g,"RegExp");
  const u=Object.getOwnPropertyDescriptor(g,"undefined");
  const n=Object.getOwnPropertyDescriptor(g,"NaN");
  const t=Object.getOwnPropertyDescriptor(g,"globalThis");
  return c.value===g.RegExp && c.writable && !c.enumerable && c.configurable &&
    u.value===undefined && !u.writable && !u.enumerable && !u.configurable &&
    n.value!==n.value && !n.writable && !n.enumerable && !n.configurable &&
    t.value===g && t.writable && !t.enumerable && t.configurable;
 "#;
 assert_eq!(js(src),Value::Bool(true));
}

#[test]
fn foreign_native_function_instanceof_observes_home_realm(){
 let src=r#"
  const a=$262.createRealm().global,b=$262.createRealm().global;
  return a.RegExp instanceof a.Function &&
     a.RegExp instanceof a.Object &&
     !(a.RegExp instanceof Function) &&
     !(a.RegExp instanceof Object) &&
     !(a.RegExp instanceof b.Function) &&
     !(RegExp instanceof a.Function) &&
     RegExp instanceof Function &&
     RegExp instanceof Object;
 "#;
 assert_eq!(js(src),Value::Bool(true));
}

#[test]
fn real_error_prototype_tostring_inheritance_is_observable(){
 let src=r#"
   const f=$262.createRealm().global;
   const local=new Error("test");
   const foreign=new f.TypeError("foreign");
   return local.toString()==="Error: test" &&
      String.prototype.trim.call(local)==="Error: test" &&
      foreign.toString()==="TypeError: foreign" &&
      Object.getPrototypeOf(f.TypeError.prototype)===f.Error.prototype &&
      Object.getOwnPropertyDescriptor(f.Error.prototype,"toString").enumerable===false &&
      f.Error.prototype.hasOwnProperty("toString") &&
      !f.TypeError.prototype.hasOwnProperty("toString");
 "#;
 assert_eq!(js(src),Value::Bool(true));
}

#[test]
fn cross_realm_ordinary_accessors_preserve_receiver_effect_order_and_throw_home(){
 let src=r#"
   const f=$262.createRealm().global;
   const target=f.RegExp.prototype;
   let calls=0,seenThis,seenValue,caught;
   Object.defineProperty(target,'cross',{
     get:function(){calls++;seenThis=this;return 41;},
     set:function(v){calls++;seenThis=this;seenValue=v;},
     configurable:true
   });
   const value=target.cross;
   target.cross=13;
   Object.defineProperty(target,'fail',{
     get:function(){throw new TypeError('guest getter');},
     configurable:true
   });
   try{target.fail;}catch(e){caught=e;}
   return value===41 && calls===2 && seenThis===target && seenValue===13 &&
     caught instanceof TypeError && !(caught instanceof f.TypeError) &&
     caught.constructor===TypeError;
 "#;
 assert_eq!(js(src),Value::Bool(true));
}
