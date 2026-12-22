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
    #[path="/root/extraction/dataset/data/ky-jit/ir/src/gc/generational.rs"]
    pub mod generational;
}
mod runtime {
    #[path="/root/extraction/dataset/data/ky-jit/ir/src/runtime/layout.rs"]
    pub mod layout;
    #[path="/root/extraction/dataset/data/ky-jit/ir/src/runtime/measurements.rs"]
    pub mod measurements;
    #[path="/root/extraction/dataset/data/ky-jit/ir/src/runtime/value.rs"]
    pub mod value;
    #[path="/root/extraction/dataset/data/ky-jit/ir/src/runtime/object.rs"]
    pub mod object;
    #[path="/root/extraction/dataset/data/ky-jit/ir/src/runtime/property_key.rs"]
    pub mod property_key;
    #[path="/root/extraction/dataset/data/ky-jit/ir/src/runtime/coercion.rs"]
    pub mod coercion;
    #[path="/root/extraction/dataset/data/ky-jit/ir/src/runtime/number.rs"]
    pub mod number;
    pub mod regexp {
        pub(crate) fn is_js_whitespace(c:char)->bool{c.is_whitespace()}
    }
    #[path="/root/extraction/dataset/data/ky-jit/ir/src/runtime/heap.rs"]
    pub mod heap;
}
mod reference {
    pub mod interpreter { pub use crate::runtime::value::Value; }
}
use runtime::heap::{Heap, ArrayKind, NativeField};
use runtime::layout::OBJECT_HEADER_SIZE;
use gc::generational::{SlotLayout,FREE_SHAPE_ID,INTERNAL_WEAKMAP_SHAPE_ID};
fn main(){
    let mut heap=Heap::new();
    let shape=heap.define_shape("Pair",&[("a",true),("b",false)]);
    let o=heap.allocate_object(shape,&[]);
    assert_eq!(heap.gc().object_size(o.as_ptr()),OBJECT_HEADER_SIZE+16);
    assert_eq!(unsafe{(*o.as_ptr()).aux},2);
    assert!(matches!(heap.gc().slot_layout(o.as_ptr()),SlotLayout::Fields{count:2}));
    let a=heap.allocate_array(ArrayKind::PackedSmi,5);
    assert_eq!(heap.gc().object_size(a.as_ptr()),OBJECT_HEADER_SIZE+40);
    assert!(matches!(heap.gc().slot_layout(a.as_ptr()),SlotLayout::Elements{len:5,..}));
    let obj_arr=heap.allocate_array(ArrayKind::PackedObject,3);
    assert_eq!(heap.gc().object_size(obj_arr.as_ptr()),OBJECT_HEADER_SIZE+24);
    let latin=heap.allocate_string(13,true);
    assert_eq!(heap.gc().object_size(latin.as_ptr()),OBJECT_HEADER_SIZE+16);
    let utf16=heap.allocate_string(13,false);
    assert_eq!(heap.gc().object_size(utf16.as_ptr()),OBJECT_HEADER_SIZE+32);
    // Exercise the actual copying collector through the patched allocator.
    // A moving root and its child must both be forwarded, without tracing
    // padded bytes beyond the logical payload.
    {
        let mut moving=Heap::with_config(gc::generational::GcConfig {
            nursery_size: 1<<16, old_gen_size: 1<<20,
            allocation_threshold: 0, major_threshold: 0, ..Default::default()
        });
        let node=moving.define_shape("Node", &[("next",true)]);
        let parent=moving.allocate_object(node,&[]);
        let child=moving.allocate_object(node,&[]);
        moving.gc_mut().store_field(parent.as_ptr(),0,child.as_ptr());
        moving.gc_mut().add_root(parent.as_ptr());
        moving.gc_mut().collect_nursery();
        let new_parent=moving.gc().roots()[0];
        let new_child=moving.gc().load_field(new_parent,0);
        assert!(!new_parent.is_null()&&!new_child.is_null());
        assert!(moving.gc().is_heap_object(new_parent));
        assert!(moving.gc().is_heap_object(new_child));
        assert_eq!(moving.gc().object_size(new_parent),OBJECT_HEADER_SIZE+8);
        assert_eq!(moving.gc().object_size(new_child),OBJECT_HEADER_SIZE+8);
        assert_eq!(moving.gc().pause_stats().samples,1);
        assert_eq!(moving.pause_stats().samples,1);
        println!("NATIVE_MOVING_GC_ROOT_AND_CHILD_PASS");
    }
    // An old object storing a nursery pointer needs the old-to-young
    // remembered-set barrier. Verify it through a real nursery collection.
    {
        let mut generational=gc::generational::GcHeap::new(gc::generational::GcConfig {
            nursery_size:1<<16,old_gen_size:1<<20,
            allocation_threshold:0,major_threshold:0,..Default::default()
        });
        let parent=generational.allocate_old(8,7,0);
        let child=generational.allocate(0,7,0);
        assert!(!parent.is_null()&&!child.is_null());
        generational.add_root(parent);
        generational.store_field(parent,0,child);
        assert!(!generational.remembered_set.is_empty());
        generational.collect_nursery();
        let after=generational.load_field(parent,0);
        assert!(!after.is_null());
        assert!(generational.is_heap_object(after));
        assert_eq!(generational.object_size(after),OBJECT_HEADER_SIZE);
        println!("NATIVE_REMEMBERED_SET_PASS");
    }
    // Latin-1 and UTF-16 strings use a non-pointer element kind. Verify
    // actual minor copying preserves every byte/unit and exact padded size.
    {
        let mut moving=Heap::with_config(gc::generational::GcConfig {
            nursery_size:1<<16,old_gen_size:1<<20,
            allocation_threshold:0,major_threshold:0,..Default::default()
        });
        let latin=moving.allocate_string(13,true);
        let utf=moving.allocate_string(13,false);
        let bytes:Vec<u8>=(0..13).map(|i|0x60+i as u8).collect();
        let units:Vec<u16>=(0..13).map(|i|0x4E00+i as u16).collect();
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),(latin.as_ptr() as *mut u8).add(OBJECT_HEADER_SIZE),bytes.len()
            );
            std::ptr::copy_nonoverlapping(
                units.as_ptr() as *const u8,
                (utf.as_ptr() as *mut u8).add(OBJECT_HEADER_SIZE),
                units.len()*2
            );
        }
        moving.gc_mut().add_root(latin.as_ptr());
        moving.gc_mut().add_root(utf.as_ptr());
        moving.collect_nursery();
        let latin_now=moving.gc().roots()[0];
        let utf_now=moving.gc().roots()[1];
        assert_eq!(moving.gc().object_size(latin_now),OBJECT_HEADER_SIZE+16);
        assert_eq!(moving.gc().object_size(utf_now),OBJECT_HEADER_SIZE+32);
        unsafe {
            let actual=std::slice::from_raw_parts(
                (latin_now as *const u8).add(OBJECT_HEADER_SIZE),bytes.len());
            assert_eq!(actual,bytes.as_slice());
            let actual=std::slice::from_raw_parts(
                (utf_now as *const u8).add(OBJECT_HEADER_SIZE),units.len()*2);
            assert_eq!(actual,
                std::slice::from_raw_parts(units.as_ptr() as *const u8,units.len()*2));
        }
        println!("LATIN1_UTF16_MOVING_GC_BYTES_PRESERVED");
    }
    // Compiled module shape #7 used to collide with the GC's WeakMap
    // allocation. Its one-slot scalar layout must not redefine the internal
    // two-pointer map layout or change marking.
    {
        let mut heap=gc::generational::GcHeap::new(gc::generational::GcConfig {
            nursery_size:1<<16,old_gen_size:1<<20,
            allocation_threshold:0,major_threshold:0,..Default::default()
        });
        let module=ir::Module { shapes:vec![ir::Shape {
            id:ir::ShapeId(7), field_types:vec![ir::types::Type::I32]
        }] };
        heap.set_module(&module as *const ir::Module);
        let map=heap.create_weakmap();
        assert_eq!(unsafe {(*map).shape_id},INTERNAL_WEAKMAP_SHAPE_ID);
        assert_eq!(heap.object_size(map),OBJECT_HEADER_SIZE+16);
        assert!(matches!(heap.slot_layout(map),SlotLayout::Fields{count:2}));
        let entry=heap.allocate(0,8,0);
        heap.add_root(map);
        heap.store_field(map,0,entry);
        heap.collect_nursery();
        let moved=heap.roots()[0];
        assert_eq!(heap.object_size(moved),OBJECT_HEADER_SIZE+16);
        assert!(heap.is_heap_object(heap.load_field(moved,0)));
        println!("WEAKMAP_SHAPE7_MODULE_COLLISION_PREVENTED");
    }
    // The reserved internal map ID must preserve weak ephemeron semantics,
    // not simply allocate the right number of bytes.
    for rooted_key in [false,true] {
        let mut heap=gc::generational::GcHeap::new(gc::generational::GcConfig {
            nursery_size:1<<16,old_gen_size:1<<20,
            allocation_threshold:0,major_threshold:0,..Default::default()
        });
        let map=heap.create_weakmap();
        let key=heap.allocate(8,7,0);
        let value=heap.allocate(8,7,0);
        heap.weakmap_set(map,key,value);
        heap.add_root(map);
        if rooted_key { heap.add_root(key); }
        heap.collect_nursery();
        let new_map=heap.roots()[0];
        let entry=heap.load_field(new_map,0);
        assert!(heap.is_heap_object(entry));
        let new_key=heap.load_field(entry,0);
        let new_value=heap.load_field(entry,1);
        if rooted_key {
            assert!(heap.is_heap_object(new_key));
            assert!(heap.is_heap_object(new_value));
        } else {
            assert!(new_key.is_null() && new_value.is_null());
            assert_eq!(heap.stats().nursery_used,2*(OBJECT_HEADER_SIZE+16));
        }
    }
    println!("WEAKMAP_WEAK_EPHEMERON_LIVENESS_PASS");
    // Real collector stress: promote a 256-node linked graph, repeatedly
    // evacuate its nursery, then run a full old-generation collection.
    {
        let mut gc=gc::generational::GcHeap::new(gc::generational::GcConfig {
            nursery_size:1<<18,old_gen_size:1<<22,promotion_threshold:2,
            allocation_threshold:0,major_threshold:0,..Default::default()
        });
        let mut head=std::ptr::null_mut();
        for _ in 0..256 {
            let node=gc.allocate(8,7,0);
            assert!(!node.is_null());
            gc.store_field(node,0,head);
            head=node;
        }
        gc.add_root(head);
        let verify_chain=|gc:&gc::generational::GcHeap| {
            let mut cur=gc.roots()[0];
            for _ in 0..256 {
                assert!(gc.is_heap_object(cur));
                assert_eq!(gc.object_size(cur),OBJECT_HEADER_SIZE+8);
                cur=gc.load_field(cur,0);
            }
            assert!(cur.is_null(),"chain must be exact and acyclic");
        };
        verify_chain(&gc);
        for _ in 0..12 {
            gc.collect_nursery();
            verify_chain(&gc);
            for _ in 0..100 {
                let unused=gc.allocate(8,7,0);
                assert!(!unused.is_null());
            }
        }
        gc.collect_old_gen();
        verify_chain(&gc);
        assert!(gc.pause_stats().samples>=12);
        println!("NATIVE_GC_TWELVE_MINOR_ONE_MAJOR_GRAPH_STRESS_PASS");
    }
    {
        let mut heap=gc::generational::GcHeap::new(gc::generational::GcConfig {
            nursery_size:1<<16, old_gen_size:1<<20,
            allocation_threshold:0,major_threshold:0,
            compaction_threshold:0.0,..Default::default()
        });
        let dead=heap.allocate_old(8,7,0);
        assert!(!dead.is_null());
        let child=heap.allocate(8,7,0);
        let handle=heap.pin_handle(child);
        assert_eq!(heap.resolve_handle(handle), Some(child));
        heap.collect_nursery();
        let moved=heap.resolve_handle(handle).unwrap();
        assert!(heap.is_heap_object(moved));
        assert_eq!(heap.object_size(moved),OBJECT_HEADER_SIZE+8);
        heap.clear_roots(); // Legacy stack roots must not erase handle roots.
        heap.collect_old_gen();
        let after=heap.resolve_handle(handle).unwrap();
        assert!(heap.is_heap_object(after));
        assert_eq!(heap.object_size(after),OBJECT_HEADER_SIZE+8);
        assert!(heap.release_handle(handle));
        assert!(!heap.release_handle(handle));
        assert!(heap.resolve_handle(handle).is_none());
        let replacement=heap.allocate(8,7,0);
        let reused=heap.pin_handle(replacement);
        assert_ne!(handle,reused);
        assert!(heap.resolve_handle(handle).is_none());
        assert_eq!(heap.resolve_handle(reused),Some(replacement));
        assert!(heap.release_handle(reused));
        println!("STABLE_GENERATIONAL_HANDLES_AND_LEGACY_ROOT_ISOLATION_PASS");
    }
    // Typed native fields and scalar ABI must survive an evacuation that
    // occurs INSIDE allocate_object_fields (not only after it returns).
    {
        let mut heap=Heap::with_config(gc::generational::GcConfig {
            nursery_size:1<<16,old_gen_size:1<<20,
            allocation_threshold:1,major_threshold:0,
            promotion_threshold:2,compaction_threshold:0.0,
            ..Default::default()
        });
        let leaf=heap.define_shape("Leaf",&[("value",false)]);
        let node=heap.define_shape("Node",&[("child",true),("bits",false),("empty",true)]);
        let child=heap.allocate_object(leaf,&[crate::reference::interpreter::Value::Int(-19)]);
        let pinned=heap.pin_native_object(child);
        let before=heap.resolve_native_handle(pinned).unwrap();
        let parent=heap.allocate_object_fields(node,&[
            NativeField::Reference(pinned),
            NativeField::Bits((-0.0f64).to_bits()),
            NativeField::NullReference
        ]);
        let moved_child=heap.resolve_native_handle(pinned).unwrap();
        assert!(heap.gc().is_heap_object(moved_child.as_ptr()));
        assert_eq!(heap.gc().load_field(parent.as_ptr(),0),moved_child.as_ptr());
        assert_ne!(before.as_ptr(),moved_child.as_ptr(),
            "allocator's threshold must move the protected input reference");
        assert_eq!(unsafe {*(heap.gc().slot_at(parent.as_ptr(),1) as *const u64)},
            (-0.0f64).to_bits());
        assert_eq!(heap.gc().load_field(parent.as_ptr(),2),std::ptr::null_mut());
        let parent_handle=heap.pin_native_object(parent);
        heap.collect_nursery();
        let now=heap.resolve_native_handle(parent_handle).unwrap();
        let child_now=heap.resolve_native_handle(pinned).unwrap();
        assert_eq!(heap.gc().load_field(now.as_ptr(),0),child_now.as_ptr());
        assert_eq!(unsafe {*(heap.gc().slot_at(now.as_ptr(),1) as *const u64)},
            (-0.0f64).to_bits());
        heap.gc_mut().collect_old_gen();
        assert_eq!(heap.gc().load_field(
            heap.resolve_native_handle(parent_handle).unwrap().as_ptr(),0),
            heap.resolve_native_handle(pinned).unwrap().as_ptr());

        let invalid=std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            heap.allocate_object(node,&[
                crate::reference::interpreter::Value::Object(
                    crate::runtime::value::ObjectRef(0))
            ]);
        }));
        assert!(invalid.is_err(),"index-based semantic ObjectRef must be rejected");
        let mismatched=std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            heap.allocate_object_fields(node,&[NativeField::Bits(0)]);
        }));
        assert!(mismatched.is_err(),"raw scalar bits must not be accepted as a pointer");
        assert!(heap.release_native_handle(pinned));
        assert!(heap.release_native_handle(parent_handle));
        let released=std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            heap.allocate_object_fields(node,&[NativeField::Reference(pinned)]);
        }));
        assert!(released.is_err(),"released handles must be rejected before GC allocation");
        println!("TYPED_NATIVE_SLOTS_AND_MOVING_ALLOCATION_BARRIER_PASS");
    }

    // Stale pointers cannot be retroactively pinned after the nursery
    // they inhabited has been evacuated.
    {
        let mut heap=gc::generational::GcHeap::new(gc::generational::GcConfig {
            nursery_size:1<<16,old_gen_size:1<<20,
            allocation_threshold:0,major_threshold:0,..Default::default()
        });
        let object=heap.allocate(8,7,0);
        let rooted=heap.pin_handle(object);
        heap.collect_nursery();
        assert_ne!(heap.resolve_handle(rooted),Some(object));
        let blocked=std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            heap.pin_handle(object);
        }));
        assert!(blocked.is_err());
        println!("STALE_SEMISPACE_ADDRESS_REJECTED");
    }

    // Handles are isolate-local: even identical slot/generation numbers
    // must not resolve against a different GcHeap.
    {
        let config=gc::generational::GcConfig {
            nursery_size:1<<16, old_gen_size:1<<20,
            allocation_threshold:0, major_threshold:0, ..Default::default()
        };
        let mut a=gc::generational::GcHeap::new(config.clone());
        let mut b=gc::generational::GcHeap::new(config);
        let pa=a.allocate(8,7,0);
        let pb=b.allocate(8,7,0);
        let ha=a.pin_handle(pa);
        let hb=b.pin_handle(pb);
        assert_ne!(ha,hb);
        assert_eq!(a.resolve_handle(hb),None);
        assert_eq!(b.resolve_handle(ha),None);
        assert!(!a.release_handle(hb));
        assert!(!b.release_handle(ha));
        assert_eq!(a.resolve_handle(ha),Some(pa));
        assert_eq!(b.resolve_handle(hb),Some(pb));
        println!("HANDLE_HEAP_IDENTITY_ISOLATION_PASS");
    }
    // Force old-gen compaction across a dead block preceding a rooted
    // object. The handle must follow the slide, unlike the raw old pointer.
    {
        let mut heap=gc::generational::GcHeap::new(gc::generational::GcConfig {
            nursery_size:1<<16,old_gen_size:1<<20,
            allocation_threshold:0,major_threshold:0,
            compaction_threshold:0.0,..Default::default()
        });
        let dead=heap.allocate_old(8,7,0);
        let live=heap.allocate_old(8,7,0);
        assert!(!dead.is_null() && !live.is_null());
        let handle=heap.pin_handle(live);
        heap.collect_old_gen();
        let moved=heap.resolve_handle(handle).expect("live old object root");
        assert_eq!(moved,dead,"live object must slide into dead block");
        assert!(heap.is_heap_object(moved));
        assert_eq!(heap.object_size(moved),OBJECT_HEADER_SIZE+8);
        assert!(heap.release_handle(handle));
        println!("HANDLE_OLD_GEN_COMPACTION_RELOCATION_PASS");
    }
    // A chain spanning new nursery objects and promoted old objects must
    // stay structurally correct while all stable handles are subsequently
    // released except the head. The only remaining reachability is via GC
    // reference fields, not the handle table.
    {
        let mut heap=Heap::with_config(gc::generational::GcConfig {
            nursery_size:1<<17,old_gen_size:1<<21,
            allocation_threshold:1,major_threshold:0,promotion_threshold:1,
            compaction_threshold:0.0,..Default::default()
        });
        let shape=heap.define_shape("Chain",&[("next",true),("tag",false)]);
        let mut handles=Vec::new();
        let mut prev=None;
        for i in 0..96u64 {
            let mut fields=Vec::with_capacity(2);
            match prev {
                Some(h) => fields.push(NativeField::Reference(h)),
                None => fields.push(NativeField::NullReference),
            }
            fields.push(NativeField::Bits(i));
            let native=heap.allocate_object_fields(shape,&fields);
            let h=heap.pin_native_object(native);
            handles.push(h);
            prev=Some(h);
            if i%7==0 {heap.collect_nursery();}
            if i%19==0 {heap.gc_mut().collect_old_gen();}
        }
        let head=prev.unwrap();
        let verify=|heap:&Heap| {
            let mut cur=heap.resolve_native_handle(head).unwrap().as_ptr();
            for tag in (0..96u64).rev() {
                assert!(heap.gc().is_heap_object(cur));
                let bits=unsafe {*(heap.gc().slot_at(cur,1) as *const u64)};
                assert_eq!(bits,tag,"tag reordered or corrupted after relocation");
                cur=heap.gc().load_field(cur,0);
            }
            assert!(cur.is_null(),"unexpected tail or cycle");
        };
        verify(&heap);
        for &h in &handles[..handles.len()-1] {
            assert!(heap.release_native_handle(h));
        }
        heap.gc_mut().collect_all();
        verify(&heap);
        heap.gc_mut().collect_all();
        verify(&heap);
        assert!(heap.release_native_handle(head));
        assert!(heap.resolve_native_handle(head).is_none());
        println!("NATIVE_TYPED_96_NODE_MULTI_GENERATION_CHAIN_PASS");
    }
    // A scalar slot whose bits equal an object address must NOT accidentally
    // keep that object alive when the shape mask marks it non-reference.
    {
        let mut heap=Heap::with_config(gc::generational::GcConfig {
            nursery_size:1<<16,old_gen_size:1<<20,
            allocation_threshold:0,major_threshold:0,compaction_threshold:0.0,
            ..Default::default()
        });
        let garbage=heap.define_shape("Garbage",&[]);
        let scalar=heap.define_shape("Scalar",&[("raw_bits",false)]);
        assert_eq!(heap.gc().native_shape_mask(scalar.0 as u16),Some([false].as_slice()));
        let lost=heap.allocate_object(garbage,&[]);
        let bit_pattern=lost.as_ptr() as usize as u64;
        let holder=heap.allocate_object_fields(scalar,&[NativeField::Bits(bit_pattern)]);
        let h=heap.pin_native_object(holder);
        heap.collect_nursery();
        let holder_now=heap.resolve_native_handle(h).unwrap();
        assert_eq!(unsafe{*(heap.gc().slot_at(holder_now.as_ptr(),0) as *const u64)},bit_pattern);
        assert_eq!(heap.gc().stats().nursery_used,OBJECT_HEADER_SIZE+8,
            "scalar bits must not keep unrooted object alive");
        let transitioned=heap.transition_shape(
            scalar,runtime::layout::PropertyKey::String("next".into()),"next",true
        );
        assert_eq!(heap.gc().native_shape_mask(transitioned.0 as u16),
            Some([false,true].as_slice()));
        let swapped=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||{
            let module=ir::Module { shapes:vec![ir::Shape{
                id:ir::ShapeId(scalar.0 as u16),
                field_types:vec![ir::types::Type::JxValue]
            }] };
            heap.set_module(&module as *const ir::Module);
        }));
        assert!(swapped.is_err(),"compiled shape must not change runtime pointer mask");
        assert_eq!(heap.gc().native_shape_mask(scalar.0 as u16),Some([false].as_slice()));
        println!("PRECISE_NATIVE_SCALAR_REFERENCE_MASK_PASS");
    }
    // Old-generation pointer remapping must not rewrite a scalar just because
    // its 64-bit payload happens to equal a moved object address.
    {
        let mut heap=Heap::with_config(gc::generational::GcConfig {
            nursery_size:1<<16,old_gen_size:1<<20,
            allocation_threshold:0,major_threshold:0,compaction_threshold:0.0,
            ..Default::default()
        });
        let scalar=heap.define_shape("Raw",&[("bits",false)]);
        let dead=heap.gc_mut().allocate_old(8,scalar.0 as u16,0);
        let live=heap.gc_mut().allocate_old(8,scalar.0 as u16,0);
        let before=live as usize as u64;
        unsafe {*(heap.gc().slot_at(live,0) as *mut u64)=before;}
        let h=heap.gc_mut().pin_handle(live);
        heap.gc_mut().collect_old_gen();
        let live_now=heap.gc().resolve_handle(h).unwrap();
        assert_eq!(live_now,dead);
        let after=unsafe {*(heap.gc().slot_at(live_now,0) as *const u64)};
        assert_eq!(after,before,"compaction changed nonreference scalar payload");
        println!("PRECISE_SCALAR_BITS_UNCHANGED_DURING_OLD_COMPACTION_PASS");
    }

    // Exercise the concurrent marker's SATB barriers while creating and
    // releasing a chain of native handles; keep only the newest handle rooted.
    {
        let mut heap=Heap::with_config(gc::generational::GcConfig {
            nursery_size:1<<17,old_gen_size:1<<22,
            allocation_threshold:256,major_threshold:512,
            min_increment:256,max_increment:4096,
            compaction_threshold:0.1,..Default::default()
        });
        let node=heap.define_shape("IncrementalNode",&[("next",true),("tag",false)]);
        let mut prev=None;
        for tag in 0..160u64 {
            let edge=prev.map(NativeField::Reference)
                .unwrap_or(NativeField::NullReference);
            let object=heap.allocate_object_fields(node,&[edge,NativeField::Bits(tag)]);
            let rooted=heap.pin_native_object(object);
            if let Some(last)=prev {assert!(heap.release_native_handle(last));}
            prev=Some(rooted);
            if tag%17==0 {heap.collect_nursery();}
        }
        heap.gc_mut().collect_all();
        let mut cur=heap.resolve_native_handle(prev.unwrap()).unwrap().as_ptr();
        for tag in (0..160u64).rev() {
            assert!(heap.gc().is_heap_object(cur));
            assert_eq!(unsafe{*(heap.gc().slot_at(cur,1) as *const u64)},tag);
            cur=heap.gc().load_field(cur,0);
        }
        assert!(cur.is_null());
        println!("CONCURRENT_MARKER_HANDLE_SATB_CHAIN_PASS");
    }

    let mut module=ir::Module{shapes:vec![ir::Shape{
        id:ir::ShapeId(2), field_types:vec![ir::types::Type::I32]
    }]};
    heap.set_module(&module as *const ir::Module);
    let another=heap.define_shape("Scalar",&[("a",false)]);
    assert_eq!(another.0,2);
    let with_module=heap.allocate_object(another,&[]);
    assert_eq!(heap.gc().object_size(with_module.as_ptr()),OBJECT_HEADER_SIZE+8);
    // The module's field reference contract must not silently disagree with the runtime.
    let old_hook=std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let fail=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||{
        let wrong=heap.define_shape("Other",&[("a",true)]);
        // Registered shape #2 is already checked; this object uses #3 and is unregistered.
        // The mismatch test below invokes ID #2 with a mismatched field descriptor
        // after keeping #2's module metadata unchanged.
        let _=wrong;
        let mut mismatch=Heap::new();
        mismatch.set_module(&module as *const ir::Module);
        mismatch.define_shape("X",&[("a",false)]);
        mismatch.define_shape("Y",&[("a",true)]);
        mismatch.allocate_object(runtime::layout::LayoutShapeId(2),&[]);
    }));
    assert!(fail.is_err());
    let reserved_module=ir::Module { shapes:vec![ir::Shape {
        id:ir::ShapeId(INTERNAL_WEAKMAP_SHAPE_ID),
        field_types:vec![ir::types::Type::I32]
    }] };
    let bad=std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut heap=gc::generational::GcHeap::new(gc::generational::GcConfig::default());
        heap.set_module(&reserved_module as *const ir::Module);
    }));
    assert!(bad.is_err());
    // A duplicate module shape ID or array-reserved zero must be rejected
    // *without* replacing the previously installed shape index.
    let good=ir::Module { shapes:vec![ir::Shape {
        id:ir::ShapeId(7), field_types:vec![ir::types::Type::I32]
    }]};
    let mut gc=gc::generational::GcHeap::new(gc::generational::GcConfig {
        nursery_size:1<<16,old_gen_size:1<<20,major_threshold:0,..Default::default()
    });
    gc.set_module(&good as *const ir::Module);
    let duplicate=ir::Module { shapes:vec![
        ir::Shape { id:ir::ShapeId(7), field_types:vec![] },
        ir::Shape { id:ir::ShapeId(7), field_types:vec![ir::types::Type::I32] }
    ]};
    let duplicated=std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        gc.set_module(&duplicate as *const ir::Module);
    }));
    assert!(duplicated.is_err());
    assert_eq!(gc.shape(7).unwrap().field_types.len(),1);
    let zero=ir::Module { shapes:vec![ir::Shape {
        id:ir::ShapeId(0), field_types:vec![]
    }]};
    let bad_zero=std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        gc.set_module(&zero as *const ir::Module);
    }));
    assert!(bad_zero.is_err());
    assert_eq!(gc.shape(7).unwrap().field_types.len(),1);
    println!("MODULE_DUPLICATE_RESERVED_SHAPES_REJECTED_ATOMICALLY");

    for bad_id in [FREE_SHAPE_ID, INTERNAL_WEAKMAP_SHAPE_ID] {
        let reject=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||{
            let mut heap=Heap::new();
            heap.layout_table_mut().next_shape_id=bad_id as u32;
            heap.define_shape("Reserved", &[]);
        }));
        assert!(reject.is_err(),"runtime shape must reject reserved id {bad_id}");
    }
    let unknown=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||{
        let mut heap=Heap::new();
        heap.allocate_object(runtime::layout::LayoutShapeId(19),&[]);
    }));
    assert!(unknown.is_err());
    let huge=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||{
        let mut heap=Heap::new();
        heap.allocate_array(ArrayKind::PackedObject,usize::MAX);
    }));
    assert!(huge.is_err());
    println!("RUNTIME_SHAPE_ARRAY_INVALID_INPUTS_REJECTED");

    std::panic::set_hook(old_hook);
    assert_ne!(FREE_SHAPE_ID,0);
    println!("NATIVE_GC_PAYLOAD_BRIDGE_PASS");
}
