// Compile the CURRENT in-tree GcHeap, canonical runtime, layout and allocator.
// IR type stubs are the only substitute for building the 2000+ unit full crate.
// No copies or reimplementations of GC/allocator/layout algorithms.
#![allow(dead_code, unused_imports)]
mod ir {
    pub mod types {
        #[derive(Debug, Clone, PartialEq, Eq, Hash)]
        pub enum Type { JxValue, Bool, I32 }
        impl Type {
            pub fn is_object(&self)->bool { matches!(self, Self::JxValue) }
        }
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        #[repr(u16)]
        pub enum ElemKind { PackedSmi = 0, PackedFloat64 = 1, PackedDouble = 2, PackedObject = 3,
          HoleySmi = 4, HoleyFloat64 = 5, HoleyDouble = 6, HoleyObject = 7, Dictionary = 8 }
    }
    pub use types::ElemKind;
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct ShapeId(pub u16);
    #[derive(Debug, Clone, Copy)]
    pub struct VReg(pub u32);
    #[derive(Debug, Clone, Default)]
    pub struct GcMap { pub roots: Vec<VReg> }
    pub struct Shape { pub id: ShapeId, pub field_types: Vec<types::Type> }
    pub struct Module { pub shapes: Vec<Shape> }
    pub mod shapes {
        use super::{ElemKind, ShapeId, types::Type};
        pub const FIELD_SLOT_SIZE:usize=8;
        pub fn align_up8(n:usize)->usize{(n+7)&!7}
        pub fn is_array_shape_id(id:ShapeId)->bool{id.0==0}
        pub fn is_reference(t:&Type)->bool{t.is_object()}
        pub fn elem_kind_from_flags(flags:u16)->ElemKind{
            match flags & 0xff{
                1=>ElemKind::PackedFloat64,2=>ElemKind::PackedDouble,
                3=>ElemKind::PackedObject,4=>ElemKind::HoleySmi,
                5=>ElemKind::HoleyFloat64,6=>ElemKind::HoleyDouble,
                7=>ElemKind::HoleyObject,8=>ElemKind::Dictionary,
                _=>ElemKind::PackedSmi
            }
        }
        pub fn elem_kind_holds_references(kind:ElemKind)->bool{
            matches!(kind,ElemKind::PackedObject|ElemKind::HoleyObject|ElemKind::Dictionary)
        }
    }
}
mod ssa {
    pub mod braun {
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub struct ShapeId(pub u16);
    }
}
mod gc {
    #[path="/mnt/sharedata/worktrack/agent1-round56-20261129/source-v2/src/gc/generational.rs"]
    pub mod generational;
}
mod runtime {
    #[path="/mnt/sharedata/worktrack/agent1-round56-20261129/source-v2/src/runtime/symbol.rs"] pub mod symbol;
    #[path="/mnt/sharedata/worktrack/agent1-round56-20261129/source-v2/src/runtime/layout.rs"]
    pub mod layout;
    #[path="/mnt/sharedata/worktrack/agent1-round56-20261129/source-v2/src/runtime/measurements.rs"]
    pub mod measurements;
    #[path="/mnt/sharedata/worktrack/agent1-round56-20261129/experimental-vm-gc-threshold/value.rs"]
    pub mod value;
    #[path="/mnt/sharedata/worktrack/agent1-round56-20261129/source-v2/src/runtime/object.rs"]
    pub mod object;
    #[path="/mnt/sharedata/worktrack/agent1-round56-20261129/source-v2/src/runtime/property_key.rs"]
    pub mod property_key;
    #[path="/mnt/sharedata/worktrack/agent1-round56-20261129/source-v2/src/runtime/coercion.rs"]
    pub mod coercion;
    #[path="/mnt/sharedata/worktrack/agent1-round56-20261129/source-v2/src/runtime/number.rs"]
    pub mod number;
    pub mod regexp {
        pub(crate) fn is_js_whitespace(c:char)->bool{c.is_whitespace()}
    }
    #[path="/mnt/sharedata/worktrack/agent1-round56-20261129/source-v2/src/runtime/heap.rs"]
    pub mod heap;
}
mod reference {
    pub mod interpreter { pub use crate::runtime::value::Value; }
}

use runtime::value::{Heap,HeapObject,Value,ObjectRef,CanonicalRoot};
use runtime::object::set_proto_link;
use ir::types::{Type,ElemKind};
use std::time::Instant;
fn shape(h:&mut Heap)->u32 {h.create_shape("Object".into(), vec!["child".into()],vec![Type::JxValue],0,ElemKind::PackedObject)}
fn force_native(h:&mut Heap){
    let native=h.native_physical_heap_mut().expect("physical owner");
    native.collect_nursery();
    native.gc_mut().collect_old_gen();
}
fn graph(){
    let mut h=Heap::new();let s=shape(&mut h);
    for _ in 0..300 {h.allocate(s,0);}
    let parent=h.allocate(s,1);
    let child=h.allocate(s,1);
    let proto=h.allocate(s,1);
    let legacy_s=h.create_shape("Legacy".into(),vec![],vec![],0,ElemKind::PackedObject);
    let legacy=h.allocate(legacy_s,1);
    h.get_mut(parent).fields[0]=Value::Object(child);
    h.get_mut(child).fields[0]=Value::Object(legacy);
    h.get_mut(legacy).fields[0]=Value::BuiltinMethod {receiver:Box::new(Value::Object(parent)),method:"cycle".into()};
    h.get_mut(proto).fields[0]=Value::Int(42);
    set_proto_link(h.get_mut(parent),Some(proto));
    let native_alias=h.pin_physical_root(parent).unwrap();
    #[cfg(round56)]
    let root=h.pin_canonical_from_physical_root(native_alias).unwrap();
    #[cfg(not(round56))]
    let root=h.pin_root(parent).unwrap();
    assert!(h.native_physical_heap_mut().unwrap().release_native_handle(native_alias));
    #[cfg(round56)] assert!(h.pin_canonical_from_physical_root(native_alias).is_none());
    let live=h.mark_reachable(&[]);
    for r in [parent,child,legacy,proto]{assert!(live[r.0]);}
    assert_eq!(live.iter().filter(|&&b| b).count(),4);
    force_native(&mut h);
    // Mutate a real dynamic field, collect during a scoped callback, then
    // return abruptly. CanonicalRoot remains the sole durable root receipt.
    fn callback(h:&mut Heap,root:CanonicalRoot,s:u32)->Result<(), &'static str>{
        let parent=h.resolve_root(root).unwrap();
        let replacement=h.allocate(s,1);
        let original=h.get(parent).fields[0].clone();
        h.get_mut(replacement).fields[0]=original;
        h.get_mut(parent).fields[0]=Value::Object(replacement);
        force_native(h);Err("callback abrupt")
    }
    assert_eq!(callback(&mut h,root,s),Err("callback abrupt"));
    let live=h.mark_reachable(&[]);assert_eq!(live.iter().filter(|&&b| b).count(),5);
    let (mut fresh,remap)=h.compact_live(&live,&[]).unwrap();
    drop(h);
    let current=fresh.resolve_root(root).unwrap();
    assert_eq!(current,ObjectRef(remap[parent.0]));
    let replacement=fresh.get(current).fields[0].as_object().unwrap();
    let current_child=fresh.get(replacement).fields[0].as_object().unwrap();
    let current_legacy=fresh.get(current_child).fields[0].as_object().unwrap();
    assert_eq!(fresh.get(current_legacy).fields[0],Value::BuiltinMethod{receiver:Box::new(Value::Object(current)),method:"cycle".into()});
    let alias=fresh.pin_physical_from_canonical_root(root).unwrap();
    #[cfg(round56)] {let restored=fresh.pin_canonical_from_physical_root(alias).unwrap();assert_eq!(fresh.same_root_object(root,restored),Some(true));assert!(fresh.release_root(restored));}
    assert!(fresh.native_physical_heap_mut().unwrap().release_native_handle(alias));
    assert!(fresh.release_root(root));
    println!("DYNAMIC_GRAPH_SEMANTIC_TRACE_NATIVE_RELOCATION_AND_ABRUPT_CALLBACK_PASS");
}
fn bench(){
    let mut h=Heap::new();let s=shape(&mut h);
    let anchor=h.allocate(s,1);
    h.get_mut(anchor).fields[0]=Value::Int(42);
    let root=h.pin_root(anchor).unwrap();
    let start=Instant::now();let mut checksum=0usize;let mut compact=0;
    for i in 0..500000 {
        let obj=h.allocate_fields(s,vec![Value::Int(i)]);
        assert_eq!(h.get(obj).fields[0],Value::Int(i));
        checksum+=((i&1) as usize);
        if h.collection_due(){
            let live=h.mark_reachable(&[]);
            let (fresh,_)=h.compact_live(&live,&[]).unwrap();
            h=fresh;h.reset_collection_budget();compact+=1;
            assert_eq!(h.get(h.resolve_root(root).unwrap()).fields[0],Value::Int(42));
        }
    }
    assert_eq!(checksum,250000);
    let elapsed=start.elapsed().as_secs_f64()*1000.0;
    let n=h.native_physical_heap().unwrap();let stats=n.gc().stats();
    let field_bytes:usize=(0..h.object_count()).map(|i|h.get(ObjectRef(i)).fields.capacity()*std::mem::size_of::<Value>()).sum();
    println!("ALLOCATION_WORKLOAD_PASS allocations=500000 checksum={} compact={} ms={:.3} current_objects={} physical_objects={} field_capacity_bytes={} native_used_bytes={} native_allocated_bytes={} native_collections={} physical_root_count={} record_bytes={} value_bytes={}",checksum,compact,elapsed,h.object_count(),h.physically_owned_ordinary_count(),field_bytes,stats.nursery_used+stats.old_gen_used,stats.bytes_allocated,stats.collections,n.gc().gather_roots().len(),std::mem::size_of::<HeapObject>(),std::mem::size_of::<Value>());
}
fn main(){if std::env::args().nth(1).as_deref()==Some("bench"){bench()}else{graph()}}
