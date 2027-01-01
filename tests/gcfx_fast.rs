//! GC shape-table fast path — dense direct indexing by shape id.
//!
//! The collector used to answer every shape question through a
//! `HashMap<u16, …>` (SipHash), which showed up as a measurable share of the
//! allocation fast path. Shape ids are dense `u16`s, so the table is now a
//! `Vec<Option<…>>` indexed by `id as usize` and grown on demand — one
//! bounds-checked load, no hashing.
//!
//! What is pinned here, from outside the crate:
//!
//! * **Exactness per id** — a lookup answers for exactly that id, never a
//!   neighbouring one, and an absent, reserved or not-yet-grown id answers
//!   `None` / the conservative fallback, as a missing map entry did.
//! * **Growth is order-independent** — registering a small id after a large
//!   one, or re-registering an identical mask, changes nothing for any other
//!   id.
//! * **Survival across collection** — after a moving nursery collection, a
//!   promotion and a compacting old-gen cycle, every surviving object still
//!   reports its own shape's field count and size (a shifted table would
//!   report a neighbour's).
//! * **Retirement** — `set_module(null)` retires every compiled entry while
//!   leaving the native masks intact, and allocation keeps deriving payloads
//!   from those masks afterwards.

use jx_ir::gc::generational::{
    GcConfig, GcHeap, SlotLayout, FREE_SHAPE_ID, GC_HEADER_SIZE, INTERNAL_WEAKMAP_SHAPE_ID,
};
use jx_ir::ir::shapes::{align_up8, FIELD_SLOT_SIZE};

fn heap(nursery: usize, old_gen: usize) -> GcHeap {
    GcHeap::new(GcConfig {
        nursery_size: nursery,
        old_gen_size: old_gen,
        allocation_threshold: 0,
        major_threshold: 0,
        compaction_threshold: f64::INFINITY,
        ..Default::default()
    })
}

fn mask_for(id: u16) -> Vec<bool> {
    (0..id as usize).map(|i| i % 2 == 0).collect()
}

fn expected_size(count: usize) -> usize {
    align_up8(GC_HEADER_SIZE + count * FIELD_SLOT_SIZE)
}

fn field_count(gc: &GcHeap, obj: *mut jx_ir::gc::generational::ObjectHeader) -> usize {
    match gc.slot_layout(obj) {
        SlotLayout::Fields { count } => count,
        SlotLayout::Elements { .. } => panic!("a shaped object must not report elements"),
    }
}

/// A sparse set of native shape ids answers only for its own ids: the gaps,
/// the reserved ids and the zero id are all "not registered".
#[test]
fn sparse_native_shape_masks_answer_only_their_own_id() {
    let mut gc = heap(1 << 16, 1 << 20);
    gc.register_native_shape(3, &[true]);
    gc.register_native_shape(7, &[false, true, false]);
    gc.register_native_shape(400, &[false, true]);

    assert_eq!(gc.native_shape_mask(3), Some(&[true][..]));
    assert_eq!(gc.native_shape_mask(7), Some(&[false, true, false][..]));
    assert_eq!(gc.native_shape_mask(400), Some(&[false, true][..]));

    for absent in [0u16, 1, 2, 4, 6, 8, 399, 401, FREE_SHAPE_ID,
                   INTERNAL_WEAKMAP_SHAPE_ID, INTERNAL_WEAKMAP_SHAPE_ID - 1] {
        assert!(gc.native_shape_mask(absent).is_none(),
            "id {absent} must not resolve to a registered mask");
    }

    // Objects allocated with a registered shape carry that shape's payload.
    let small = gc.allocate(0, 3, 0);
    let wide = gc.allocate(0, 7, 0);
    assert_eq!(field_count(&gc, small), 1);
    assert_eq!(field_count(&gc, wide), 3);
    assert_eq!(gc.object_size(small), expected_size(1));
    assert_eq!(gc.object_size(wide), expected_size(3));

    // A later registration for a small id leaves the large one untouched.
    gc.register_native_shape(4, &[true, true]);
    assert_eq!(gc.native_shape_mask(4), Some(&[true, true][..]));
    assert!(gc.native_shape_mask(5).is_none());
    assert_eq!(gc.native_shape_mask(400), Some(&[false, true][..]));
    // An identical re-registration is a no-op.
    gc.register_native_shape(400, &[false, true]);
    assert_eq!(gc.native_shape_mask(400), Some(&[false, true][..]));
}

/// The table grows to whatever id is registered: a large, sparse id resolves
/// exactly and does not shift or shadow any smaller one.
#[test]
fn dense_index_grows_to_large_ids_without_shifting() {
    let mut gc = heap(1 << 16, 1 << 20);
    gc.register_native_shape(2, &[true, true]);
    gc.register_native_shape(60_000, &[false, true, false, true]);
    gc.register_native_shape(5, &[true]);

    assert_eq!(gc.native_shape_mask(2), Some(&[true, true][..]));
    assert_eq!(gc.native_shape_mask(5), Some(&[true][..]));
    assert_eq!(gc.native_shape_mask(60_000), Some(&[false, true, false, true][..]));
    for absent in [1u16, 3, 4, 6, 59_999, 60_001, FREE_SHAPE_ID] {
        assert!(gc.native_shape_mask(absent).is_none(),
            "id {absent} must not resolve to a registered mask");
    }

    let far = gc.allocate(0, 60_000, 0);
    assert_eq!(field_count(&gc, far), 4);
    assert_eq!(gc.object_size(far), expected_size(4));
}

/// Many shapes, a moving nursery collection, promotions and a compacting
/// old-gen cycle: every survivor must still answer with its OWN field count.
/// With ids `1..=64` and mask length `== id`, any shift in the dense table
/// would report a neighbour's count immediately.
#[test]
fn many_shapes_survive_a_moving_collection_and_compaction() {
    const SHAPES: u16 = 64;
    let mut gc = GcHeap::new(GcConfig {
        nursery_size: 1 << 20,
        old_gen_size: 8 << 20,
        promotion_threshold: 1,
        allocation_threshold: 0,
        major_threshold: 0,
        // Any freed byte in the old gen triggers the sliding compaction.
        compaction_threshold: 0.0,
        ..Default::default()
    });
    for id in 1..=SHAPES {
        gc.register_native_shape(id, &mask_for(id));
    }

    // Even ids are rooted and must survive; odd ids are garbage.
    let mut kept = Vec::new();
    for id in 1..=SHAPES {
        let obj = gc.allocate(0, id, 0);
        if id % 2 == 0 {
            kept.push((id, gc.pin_handle(obj)));
        }
    }
    assert_eq!(kept.len(), (SHAPES / 2) as usize);

    // Two moving collections: the first promotes the survivors, the second
    // traces them where they live now.
    gc.collect_nursery();
    gc.collect_nursery();
    for &(id, handle) in &kept {
        let obj = gc.resolve_handle(handle).expect("rooted object survived");
        assert!(gc.is_heap_object(obj));
        assert_eq!(field_count(&gc, obj), id as usize,
            "shape {id} must report its own field count after promotion");
        assert_eq!(gc.object_size(obj), expected_size(id as usize));
    }

    // Churn the old gen: dead odd-shaped objects were swept above, so this
    // cycle compacts and slides the survivors.
    for id in 1..=SHAPES {
        let _garbage = gc.allocate_old(0, id, 0);
    }
    gc.collect_old_gen();
    for &(id, handle) in &kept {
        let obj = gc.resolve_handle(handle).expect("rooted object survived compaction");
        assert!(gc.is_heap_object(obj));
        assert_eq!(field_count(&gc, obj), id as usize,
            "shape {id} must report its own field count after compaction");
        assert_eq!(gc.object_size(obj), expected_size(id as usize));
    }

    // The mask table is untouched by collection: every id still exact.
    for id in 1..=SHAPES {
        assert_eq!(gc.native_shape_mask(id), Some(mask_for(id).as_slice()),
            "mask for shape {id} changed across collection");
    }
    assert!(gc.native_shape_mask(SHAPES + 1).is_none());
}

/// `set_module(null)` retires the compiled shape entries only. Native masks
/// remain authoritative, so allocation and tracing keep answering.
#[test]
fn retiring_the_module_clears_compiled_entries_but_not_native_masks() {
    let mut gc = heap(1 << 16, 1 << 20);
    gc.register_native_shape(6, &[true, false, true]);
    // Allocating before retirement derives the payload from the native mask.
    let before = gc.allocate(0, 6, 0);
    assert_eq!(field_count(&gc, before), 3);

    gc.set_module(std::ptr::null());
    assert!(gc.shape(6).is_none(), "retired module must not answer shapes");
    assert_eq!(gc.native_shape_mask(6), Some(&[true, false, true][..]));

    // A fresh object still gets the right payload from the native mask.
    let after = gc.allocate(0, 6, 0);
    assert_eq!(field_count(&gc, after), 3);
    assert_eq!(gc.object_size(after), expected_size(3));

    // Both objects survive a moving collection with their shape intact.
    let first = gc.pin_handle(before);
    let second = gc.pin_handle(after);
    gc.collect_nursery();
    for handle in [first, second] {
        let obj = gc.resolve_handle(handle).expect("rooted object survived");
        assert_eq!(field_count(&gc, obj), 3);
        assert_eq!(gc.object_size(obj), expected_size(3));
    }
}
