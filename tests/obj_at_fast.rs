//! `Heap::object_at` fast path — flat slot -> payload resolution.
//!
//! The semantic slot table carries the generation-checked GC handle *inline*,
//! so a GC-backed ordinary object resolves `slot -> handle_roots[slot] ->
//! payload` with no second index table (`physical_handles`) between them, and
//! a legacy-family object resolves `slot -> legacy_arena -> payload`. These
//! tests pin the observable contract that the flattening must not disturb:
//!
//! * object identity and field contents are exact for both families,
//! * a moving collection relocates the payload and the resolution still
//!   answers with the object's live contents (never a stale address),
//! * the legacy family is untouched by a physical collection,
//! * sidecars keyed on the semantic index (array length override, named array
//!   properties, mapped arguments) keep working across a collection.

use jx_ir::ir::types::{ElemKind, Type};
use jx_ir::runtime::value::{Heap, ObjectRef, Value};
use jx_ir::vm::helpers::{heap_get, heap_get_mut};

/// A shape named `"Object"` is the family the collector physically owns, so
/// every object built from it resolves through the GC handle fast path.
fn ordinary_shape(heap: &mut Heap, fields: &[&str]) -> u32 {
    heap.create_shape(
        "Object".to_string(),
        fields.iter().map(|s| s.to_string()).collect(),
        vec![Type::JxValue; fields.len()],
        0,
        ElemKind::PackedObject,
    )
}

/// Any other shape name stays in the legacy family arena.
fn legacy_shape(heap: &mut Heap, name: &str, fields: &[&str]) -> u32 {
    heap.create_shape(
        name.to_string(),
        fields.iter().map(|s| s.to_string()).collect(),
        vec![Type::JxValue; fields.len()],
        0,
        ElemKind::PackedObject,
    )
}

fn force_minor(heap: &mut Heap) {
    if let Some(native) = heap.native_physical_heap_mut() {
        native.gc_mut().collect_nursery();
    }
}

fn force_major(heap: &mut Heap) {
    if let Some(native) = heap.native_physical_heap_mut() {
        native.gc_mut().collect_old_gen();
    }
}

#[test]
fn ordinary_object_field_access_is_exact() {
    let mut heap = Heap::new();
    let shape = ordinary_shape(&mut heap, &["a", "b", "c", "d"]);
    let o = heap.allocate(shape, 4);
    for (i, v) in [11, 22, 33, 44].into_iter().enumerate() {
        heap_get_mut(&mut heap, o).unwrap().fields[i] = Value::Int(v);
    }
    let got = heap_get(&heap, o).unwrap();
    assert_eq!(got.shape_id, shape);
    assert_eq!(got.fields[0], Value::Int(11));
    assert_eq!(got.fields[3], Value::Int(44));
}

#[test]
fn two_ordinary_objects_stay_distinct() {
    let mut heap = Heap::new();
    let shape = ordinary_shape(&mut heap, &["x"]);
    let a = heap.allocate(shape, 1);
    let b = heap.allocate(shape, 1);
    assert_ne!(a, b);
    heap_get_mut(&mut heap, a).unwrap().fields[0] = Value::Int(1);
    heap_get_mut(&mut heap, b).unwrap().fields[0] = Value::Int(2);
    assert_eq!(heap_get(&heap, a).unwrap().fields[0], Value::Int(1));
    assert_eq!(heap_get(&heap, b).unwrap().fields[0], Value::Int(2));
}

#[test]
fn legacy_family_is_untouched() {
    let mut heap = Heap::new();
    let shape = legacy_shape(&mut heap, "Arguments", &["0", "1"]);
    let o = heap.allocate(shape, 2);
    heap_get_mut(&mut heap, o).unwrap().fields[0] = Value::Int(7);
    heap_get_mut(&mut heap, o).unwrap().fields[1] = Value::Int(8);
    // A physical collection must not disturb a legacy-family payload.
    force_minor(&mut heap);
    force_major(&mut heap);
    assert_eq!(heap_get(&heap, o).unwrap().fields[0], Value::Int(7));
    assert_eq!(heap_get(&heap, o).unwrap().fields[1], Value::Int(8));
}

#[test]
fn moving_collection_preserves_identity_and_contents() {
    let mut heap = Heap::new();
    let shape = ordinary_shape(&mut heap, &["a", "b", "c", "d"]);
    // Enough objects to make the nursery actually evacuate them, plus enough
    // survivors that the collection copies rather than short-circuits.
    let n = 512usize;
    let mut refs = Vec::with_capacity(n);
    for i in 0..n {
        let o = heap.allocate(shape, 4);
        {
            let h = heap_get_mut(&mut heap, o).unwrap();
            h.fields[0] = Value::Int(i as i32);
            h.fields[1] = Value::Int((i * 2) as i32);
            h.fields[2] = Value::Int((i * 3) as i32);
            h.fields[3] = Value::Int((i * 4) as i32);
        }
        refs.push(o);
    }
    force_minor(&mut heap);
    // Every semantic index must still resolve to the SAME object: the handle
    // indirection absorbs the physical move, and the flattened slot keeps the
    // generation check that proves it.
    for (i, &o) in refs.iter().enumerate() {
        let h = heap_get(&heap, o).unwrap();
        assert_eq!(h.fields[0], Value::Int(i as i32), "identity lost at {i}");
        assert_eq!(h.fields[1], Value::Int((i * 2) as i32));
        assert_eq!(h.fields[2], Value::Int((i * 3) as i32));
        assert_eq!(h.fields[3], Value::Int((i * 4) as i32));
    }
    force_major(&mut heap);
    for (i, &o) in refs.iter().enumerate() {
        let h = heap_get(&heap, o).unwrap();
        assert_eq!(h.fields[0], Value::Int(i as i32), "identity lost at {i}");
        assert_eq!(h.fields[3], Value::Int((i * 4) as i32));
    }
}

#[test]
fn interleaved_families_resolve_independently() {
    let mut heap = Heap::new();
    let obj = ordinary_shape(&mut heap, &["v"]);
    let arg = legacy_shape(&mut heap, "Arguments", &["v"]);
    let mut refs = Vec::new();
    for i in 0..64 {
        let a = heap.allocate(obj, 1);
        heap_get_mut(&mut heap, a).unwrap().fields[0] = Value::Int(i as i32);
        let b = heap.allocate(arg, 1);
        heap_get_mut(&mut heap, b).unwrap().fields[0] = Value::Int(1000 + i as i32);
        refs.push((a, b, i));
    }
    force_minor(&mut heap);
    for (a, b, i) in refs {
        assert_eq!(heap_get(&heap, a).unwrap().fields[0], Value::Int(i as i32));
        assert_eq!(heap_get(&heap, b).unwrap().fields[0], Value::Int(1000 + i as i32));
    }
}

#[test]
fn out_of_range_reference_fails_closed() {
    let mut heap = Heap::new();
    let shape = ordinary_shape(&mut heap, &["v"]);
    let live = heap.allocate(shape, 1);
    let invalid = ObjectRef(live.0 + 1024);
    assert!(heap_get(&heap, invalid).is_err());
    assert!(heap_get_mut(&mut heap, invalid).is_err());
    assert!(heap_get(&heap, ObjectRef(usize::MAX)).is_err());
}

#[test]
fn sidecars_survive_the_flattened_slot() {
    let mut heap = Heap::new();
    let shape = ordinary_shape(&mut heap, &["v"]);
    let o = heap.allocate(shape, 1);
    heap.set_array_logical_length(o, 9);
    assert_eq!(heap.array_length(o), 9);
    assert_eq!(heap.array_length_override(o), Some(9));
    force_minor(&mut heap);
    assert_eq!(heap.array_length(o), 9);
    heap.clear_array_logical_length(o);
    assert_eq!(heap.array_length_override(o), None);
    assert_eq!(heap.array_length(o), 1);
}

#[test]
fn physical_handle_count_tracks_gc_objects() {
    let mut heap = Heap::new();
    let obj = ordinary_shape(&mut heap, &["v"]);
    let arg = legacy_shape(&mut heap, "Arguments", &["v"]);
    assert_eq!(heap.physically_owned_ordinary_count(), 0);
    assert_eq!(heap.handle_count(), 0);
    let _a = heap.allocate(obj, 1);
    assert_eq!(heap.physically_owned_ordinary_count(), 1);
    assert_eq!(heap.handle_count(), 1);
    let _b = heap.allocate(arg, 1);
    // A legacy-family object owns no physical handle.
    assert_eq!(heap.physically_owned_ordinary_count(), 1);
    assert_eq!(heap.handle_count(), 1);
    let _c = heap.allocate(obj, 1);
    assert_eq!(heap.physically_owned_ordinary_count(), 2);
    assert_eq!(heap.handle_count(), 2);
}

#[test]
fn repeated_resolution_is_stable_across_collections() {
    let mut heap = Heap::new();
    let shape = ordinary_shape(&mut heap, &["v"]);
    let o = heap.allocate(shape, 1);
    heap_get_mut(&mut heap, o).unwrap().fields[0] = Value::Int(5);
    // Hammer the same slot across collections: the resolved payload must never
    // be a stale address from the previous epoch.
    for round in 0..8 {
        assert_eq!(heap_get(&heap, o).unwrap().fields[0], Value::Int(5));
        // Churn the nursery so a collection has something to move.
        for _ in 0..64 {
            let _ = heap.allocate(shape, 1);
        }
        if round % 2 == 0 {
            force_minor(&mut heap);
        } else {
            force_major(&mut heap);
        }
        assert_eq!(heap_get(&heap, o).unwrap().fields[0], Value::Int(5));
    }
}
