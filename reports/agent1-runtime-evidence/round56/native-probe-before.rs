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

#[path="/root/extraction/dataset/data/ky-jit/ir/reports/agent1-runtime-evidence/round56/generational-before.rs"] mod generational;

use generational::{GcConfig,GcHeap,GC_HEADER_SIZE,GcHandle};
use std::time::Instant;
fn make_heap() -> Box<GcHeap> {
    Box::new(GcHeap::new(GcConfig { nursery_size:1<<20, old_gen_size:4<<20,
        allocation_threshold:0, major_threshold:0, ..Default::default() }))
}
fn alias(gc:&mut GcHeap, root:GcHandle)->GcHandle{
    #[cfg(checked_alias)] {gc.alias_handle(root).expect("valid handle")}
    #[cfg(not(checked_alias))] {let p=gc.resolve_handle(root).unwrap();gc.pin_handle(p)}
}
fn correctness(){
    let mut gc=make_heap();
    let a=gc.allocate(8,1,0);
    let root=gc.pin_handle(a);
    gc.collect_nursery();
    assert_ne!(a,gc.resolve_handle(root).unwrap());
    let second=alias(&mut gc,root);
    assert_eq!(gc.resolve_handle(root),gc.resolve_handle(second));
    gc.collect_nursery();
    gc.start_major_cycle();
    let third=alias(&mut gc,root);
    assert!(gc.release_handle(root));
    gc.finish_major_cycle();
    assert_eq!(gc.resolve_handle(second),gc.resolve_handle(third));
    assert!(gc.resolve_handle(second).is_some());
    #[cfg(checked_alias)] {
        assert!(gc.alias_handle(root).is_none());
        let mut foreign=make_heap();
        let p=foreign.allocate(8,1,0);
        let r=foreign.pin_handle(p);
        assert!(gc.alias_handle(r).is_none());
    }
    assert!(gc.release_handle(second)); assert!(gc.release_handle(third));
    println!("NATIVE_ALIAS_RELOCATION_OK");
}
fn drop_bench(){
    let start=Instant::now();
    for _ in 0..32 {
        let mut gc=make_heap();
        gc.register_native_shape(71,&[false;64]);
        // Touch old-generation storage plus both nursery semispaces.
        for _ in 0..2048 {assert!(!gc.allocate_old(512,71,0).is_null());}
        let mut handles=Vec::with_capacity(512);
        for _ in 0..512 { let p=gc.allocate(512,71,0); handles.push(gc.pin_handle(p)); }
        gc.collect_nursery();
        gc.collect_nursery();
        gc.start_major_cycle_background();
        assert!(handles.iter().all(|&h| gc.resolve_handle(h).is_some()));
        // Actual collector Drop: stop/join marker and release spaces.
    }
    println!("DROP_ROUNDS=32 ELAPSED_MS={:.3}",start.elapsed().as_secs_f64()*1000.0);
}
fn alias_bench(){
    let mut gc=make_heap();gc.register_native_shape(72,&[false;1]);
    for _ in 0..8000 { assert!(!gc.allocate_old(8,72,0).is_null()); }
    let p=gc.allocate_old(8,72,0);
    let root=gc.pin_handle(p);
    let _=gc.allocate_old(8,72,0); // invalidate recent-allocation fast path
    let start=Instant::now();
    for _ in 0..4000 {
        let h=alias(&mut gc,root);
        assert_eq!(gc.resolve_handle(h),Some(p));assert!(gc.release_handle(h));
    }
    println!("ALIASES=4000 ELAPSED_MS={:.3} HEADER_BYTES={} HANDLE_BYTES={}",start.elapsed().as_secs_f64()*1000.0,GC_HEADER_SIZE,std::mem::size_of::<GcHandle>());
}
fn main(){
    match std::env::args().nth(1).as_deref(){
        Some("drop")=>drop_bench(),Some("alias")=>alias_bench(),_=>correctness()
    }
}
