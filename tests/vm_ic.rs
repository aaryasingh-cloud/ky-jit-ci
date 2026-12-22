// Phase 2 IC/PIC foundation tests (AGENTS.md §2.2) for the JX-VM path:
// bounded monomorphic/polymorphic/megamorphic inline caches with feedback
// vectors, shape-guarded via `ssa::braun::ShapeId` semantics.
//
//   - monomorphic hit
//   - polymorphic transition at the bound
//   - megamorphic fallback (generic helper)
//   - feedback vector bound + reclaim
//   - invariant 5: feedback never erases a shape guard
//   - determinism

use jx_ir::ic::feedback::{FeedbackSlot, FeedbackVector, TypeFeedback, DEFAULT_CAPACITY};
use jx_ir::ic::vm_ic::{
    IcHandlerKind, IcSite, IcSiteTable, IcState, IcStateKind, SiteId, POLY_MAX_ENTRIES,
};
use jx_ir::ir::pcssa::ops::{GuardRecipe, TerminalAction};
use jx_ir::ir::pcssa::ids::ValueId;
use jx_ir::ssa::braun::{FId, ShapeId};

fn test_recipe() -> GuardRecipe {
    GuardRecipe {
        guards: vec![],
        terminal: TerminalAction::LoadOffset {
            base: ValueId(0),
            offset: 0,
        },
        deopt_continuation: 0,
    }
}

fn load(offset: usize) -> IcHandlerKind {
    IcHandlerKind::LoadOffset {
        offset,
        recipe: test_recipe(),
    }
}

#[test]
fn monomorphic_hit_and_miss() {
    let mut site = IcSite::new();
    assert_eq!(site.state_kind(), IcStateKind::Uninitialized);
    // Uninitialized: lookup misses (generic helper runs).
    assert_eq!(site.lookup(ShapeId(1)), None);

    // Miss handler records shape 1 → direct offset 16.
    site.record(ShapeId(1), load(16));
    assert_eq!(site.state_kind(), IcStateKind::Monomorphic);
    assert_eq!(
        site.state(),
        &IcState::Monomorphic {
            shape: ShapeId(1),
            handler: load(16),
            recipe: test_recipe()
        }
    );

    // Hit: same shape returns the cached handler.
    assert_eq!(site.lookup(ShapeId(1)), Some(load(16)));
    assert_eq!(site.lookup(ShapeId(1)), Some(load(16)));
    // Miss: a different shape does NOT hit — the guard still compares.
    assert_eq!(site.lookup(ShapeId(2)), None);

    assert_eq!(site.hits(), 2);
    assert_eq!(site.misses(), 2);
    assert!((site.hit_rate() - 0.5).abs() < f64::EPSILON);
    // The guard is still emitted and still keyed on the recorded shape.
    assert!(site.requires_guard());
    assert_eq!(site.guard_shapes(), vec![ShapeId(1)]);
}

#[test]
fn polymorphic_transition_at_bound_then_megamorphic() {
    let mut site = IcSite::new();

    // First distinct shape: monomorphic.
    site.record(ShapeId(1), load(8));
    assert_eq!(site.state_kind(), IcStateKind::Monomorphic);

    // Second distinct shape: polymorphic (mono bound = 1).
    site.record(ShapeId(2), load(16));
    assert_eq!(site.state_kind(), IcStateKind::Polymorphic);

    // Both shapes hit with their own handlers; a third shape misses.
    assert_eq!(site.lookup(ShapeId(1)), Some(load(8)));
    assert_eq!(site.lookup(ShapeId(2)), Some(load(16)));
    assert_eq!(site.lookup(ShapeId(3)), None);

    // Fill the polymorphic bound: POLY_MAX_ENTRIES distinct shapes total.
    for i in 3..(POLY_MAX_ENTRIES as u16 + 1) {
        site.record(ShapeId(i), load(8 * i as usize));
    }
    assert_eq!(site.state_kind(), IcStateKind::Polymorphic);
    match site.state() {
        IcState::Polymorphic { entries } => {
            assert_eq!(entries.len(), POLY_MAX_ENTRIES);
        }
        other => panic!("expected polymorphic, got {:?}", other),
    }
    // Every cached shape still hits.
    for i in 1..(POLY_MAX_ENTRIES as u16 + 1) {
        assert_eq!(site.lookup(ShapeId(i)), Some(load(8 * i as usize)));
    }

    // One more distinct shape exceeds the bound → megamorphic.
    site.record(ShapeId(99), load(800));
    assert_eq!(site.state_kind(), IcStateKind::Megamorphic);
    assert_eq!(site.state(), &IcState::Megamorphic);

    // Transition log recorded the ladder.
    assert!(site.transition_count() >= 3);
}

#[test]
fn megamorphic_fallback_is_generic_helper() {
    let mut site = IcSite::new();
    // Drive to megamorphic with POLY_MAX_ENTRIES + 1 distinct shapes.
    for i in 0..(POLY_MAX_ENTRIES as u16 + 1) {
        site.record(ShapeId(i + 1), load(8 * (i + 1) as usize));
    }
    assert_eq!(site.state_kind(), IcStateKind::Megamorphic);

    // In megamorphic state EVERY lookup misses: the fallback is the
    // generic semantic helper call, not a cached per-shape handler.
    for i in 0..(POLY_MAX_ENTRIES as u16 + 1) {
        assert_eq!(site.lookup(ShapeId(i + 1)), None);
    }
    assert_eq!(site.lookup(ShapeId(1234)), None);

    // Recording more shapes keeps the site megamorphic (no unbounded
    // per-shape table is built).
    for i in 0..50u16 {
        site.record(
            ShapeId(100 + i),
            IcHandlerKind::CallTarget {
                target: FId(i as u32),
                recipe: test_recipe(),
            },
        );
    }
    assert_eq!(site.state_kind(), IcStateKind::Megamorphic);
    assert_eq!(site.lookup(ShapeId(100)), None);

    // The guard is still required — megamorphic is not "no check".
    assert!(site.requires_guard());
    // Misses were counted; hits stayed at zero since entering mega.
    assert!(site.misses() > 0);
}

#[test]
fn re_record_same_shape_refreshes_handler_without_transition() {
    let mut site = IcSite::new();
    site.record(ShapeId(7), load(8));
    let transitions = site.transition_count();
    // Same shape, new resolution (e.g. after a prototype invalidation the
    // site re-learns): handler refreshes, state stays monomorphic.
    site.record(ShapeId(7), load(24));
    assert_eq!(site.state_kind(), IcStateKind::Monomorphic);
    assert_eq!(site.transition_count(), transitions);
    assert_eq!(site.lookup(ShapeId(7)), Some(load(24)));
}

#[test]
fn invalidation_degrades_state_but_keeps_guard() {
    let mut site = IcSite::new();
    site.record(ShapeId(1), load(8));
    site.record(ShapeId(2), load(16));
    assert_eq!(site.state_kind(), IcStateKind::Polymorphic);

    // Invalidate shape 2: poly degrades to mono on shape 1, handler intact.
    site.invalidate_shape(ShapeId(2));
    assert_eq!(site.state_kind(), IcStateKind::Monomorphic);
    assert_eq!(site.lookup(ShapeId(1)), Some(load(8)));
    assert_eq!(site.lookup(ShapeId(2)), None);

    // Invalidate shape 1: back to uninitialized.
    site.invalidate_shape(ShapeId(1));
    assert_eq!(site.state_kind(), IcStateKind::Uninitialized);

    // Global invalidation from megamorphic.
    let mut mega = IcSite::new();
    for i in 0..(POLY_MAX_ENTRIES as u16 + 1) {
        mega.record(ShapeId(i + 1), load(8));
    }
    mega.invalidate_all();
    assert_eq!(mega.state_kind(), IcStateKind::Uninitialized);
    assert!(mega.requires_guard());
}

#[test]
fn site_table_addresses_sites_by_id() {
    let mut table = IcSiteTable::new();
    assert!(table.is_empty());
    table.site(SiteId(0)).record(ShapeId(1), load(8));
    table.site(SiteId(5)).record(
        ShapeId(2),
        IcHandlerKind::CallTarget {
            target: FId(9),
            recipe: test_recipe(),
        },
    );
    assert_eq!(table.len(), 6); // sparse: ids 0..=5 allocated
    assert_eq!(
        table.get(SiteId(0)).unwrap().state_kind(),
        IcStateKind::Monomorphic
    );
    assert_eq!(
        table.site(SiteId(5)).lookup(ShapeId(2)),
        Some(IcHandlerKind::CallTarget {
            target: FId(9),
            recipe: test_recipe()
        })
    );
    table.invalidate_shape(ShapeId(1));
    assert_eq!(
        table.get(SiteId(0)).unwrap().state_kind(),
        IcStateKind::Uninitialized
    );
    assert_eq!(
        table.get(SiteId(5)).unwrap().state_kind(),
        IcStateKind::Monomorphic
    );
}

#[test]
fn site_table_overflow_id_aliases_shared_megamorphic_site() {
    // A SiteId at/beyond capacity must not grow the table: it aliases the
    // shared pinned-megamorphic overflow site, whose every lookup misses.
    let mut table = IcSiteTable::new_with_capacity(4);
    table.site(SiteId(0)).record(ShapeId(1), load(8));
    assert_eq!(table.len(), 1);
    // SiteId(100) >= capacity 4 → overflow site, no allocation.
    assert!(table.get(SiteId(100)).is_none());
    assert_eq!(table.len(), 1);
    assert_eq!(table.site(SiteId(100)).lookup(ShapeId(1)), None);
    assert!(table.site(SiteId(100)).is_megamorphic());
    assert_eq!(table.len(), 1, "overflow id must not grow the table");
    assert!(table.overflow_site().is_megamorphic());
    // Recording through the overflow site keeps it megamorphic (never caches).
    table.site(SiteId(100)).record(ShapeId(1), load(8));
    assert!(table.site(SiteId(100)).is_megamorphic());
    assert_eq!(table.site(SiteId(100)).lookup(ShapeId(1)), None);
}

// ---------------------------------------------------------------------------
// Feedback vectors: bounded, reclaimable, NON-SEMANTIC (invariant 5).
// Real API: slot-indexed record_* / get_dominant_* / reclaim_if_cold.
// ---------------------------------------------------------------------------

#[test]
fn feedback_vector_bound_and_reclaim() {
    let cap = 4;
    let mut fv = FeedbackVector::new(cap);
    assert_eq!(fv.capacity(), cap);
    assert_eq!(fv.len(), 0);
    assert!(fv.is_empty());
    assert!(!fv.is_semantic());

    // Fill to capacity: 4 distinct slots occupied.
    for i in 0..cap {
        fv.record_type(i, TypeFeedback::Int32);
    }
    assert_eq!(fv.len(), cap);
    assert!(fv.is_full());
    assert_eq!(fv.reclaim_count(), 0);
    assert_eq!(fv.total_hits(), 4);

    // Hits on existing slots never evict and keep counting.
    fv.record_type(0, TypeFeedback::Int32);
    fv.record_shape(0, ShapeId(7)); // overwrites slot 0's kind, still one slot
    assert_eq!(fv.len(), cap);
    assert_eq!(fv.reclaim_count(), 0);
    assert_eq!(fv.total_hits(), 6);
    assert_eq!(fv.get_dominant_shape(0), Some(ShapeId(7)));

    // Make slot 0 hot, leave slots 1..3 cold (count 1).
    for _ in 0..10 {
        fv.record_type(0, TypeFeedback::Float64);
    }
    // Reclaim cold slots below threshold 5: slots 1..3 evicted, slot 0 kept.
    fv.reclaim_if_cold(5);
    assert!(matches!(fv.slots[0], FeedbackSlot::TypeFeedback { .. }));
    assert!(matches!(fv.slots[1], FeedbackSlot::Empty));
    assert!(matches!(fv.slots[2], FeedbackSlot::Empty));
    assert!(matches!(fv.slots[3], FeedbackSlot::Empty));
    assert_eq!(fv.reclaim_count(), 3);
    assert_eq!(fv.len(), 1);

    // clear() empties but keeps capacity.
    fv.clear();
    assert_eq!(fv.len(), 0);
    assert_eq!(fv.capacity(), cap);
}

#[test]
fn feedback_vector_default_capacity_and_zero_capacity() {
    let fv = FeedbackVector::with_default_capacity();
    assert_eq!(fv.capacity(), DEFAULT_CAPACITY);
    assert_eq!(DEFAULT_CAPACITY, 64);
    assert!(!fv.is_semantic());

    // Capacity 0: records are no-ops, nothing panics, no hits counted.
    let mut fv0 = FeedbackVector::new(0);
    fv0.record_type(0, TypeFeedback::Int32);
    fv0.record_shape(0, ShapeId(1));
    fv0.record_call_target(0, FId(1));
    fv0.record_binary_op(0, TypeFeedback::Int32, TypeFeedback::Int32);
    assert_eq!(fv0.len(), 0);
    assert_eq!(fv0.total_hits(), 0);
    assert_eq!(fv0.reclaim_count(), 0);
    assert_eq!(fv0.get_dominant_type(0), None);
}

#[test]
fn feedback_vector_records_all_kinds() {
    let mut fv = FeedbackVector::new(8);
    fv.record_type(0, TypeFeedback::Int32);
    fv.record_type(0, TypeFeedback::Int32);
    fv.record_shape(1, ShapeId(3));
    fv.record_call_target(2, FId(9));
    fv.record_binary_op(3, TypeFeedback::Int32, TypeFeedback::Float64);

    assert_eq!(fv.get_dominant_type(0), Some(TypeFeedback::Int32));
    assert_eq!(fv.get_dominant_shape(1), Some(ShapeId(3)));
    assert_eq!(fv.get_dominant_call_target(2), Some(FId(9)));
    // Wrong-kind query on an occupied slot returns None.
    assert_eq!(fv.get_dominant_shape(0), None);
    match &fv.slots[3] {
        FeedbackSlot::BinaryOpFeedback { lhs_type, rhs_type, count } => {
            assert_eq!(*lhs_type, TypeFeedback::Int32);
            assert_eq!(*rhs_type, TypeFeedback::Float64);
            assert_eq!(*count, 1);
        }
        other => panic!("expected BinaryOpFeedback, got {:?}", other),
    }
    assert_eq!(fv.total_hits(), 5);
    assert_eq!(fv.len(), 4);
}

#[test]
fn invariant_5_feedback_never_erases_a_shape_guard() {
    // A site that has learned a shape, plus a feedback vector recording a
    // long run of hits at that site.
    let mut site = IcSite::new();
    site.record(ShapeId(42), load(32));
    let mut fv = FeedbackVector::with_default_capacity();
    for _ in 0..1000 {
        let hit = site.lookup(ShapeId(42));
        assert_eq!(hit, Some(load(32)));
        fv.record_shape(0, ShapeId(42));
    }

    // After 1000 recorded hits, the guard is still there: the site still
    // requires a guard, still keys on shape 42, and a WRONG shape still
    // misses (falls back to the generic helper) — feedback did not turn
    // the cached handler into an unchecked access.
    assert!(site.requires_guard());
    assert_eq!(site.guard_shapes(), vec![ShapeId(42)]);
    assert_eq!(site.lookup(ShapeId(43)), None);
    assert_eq!(site.lookup(ShapeId(42)), Some(load(32)));

    // And the feedback vector itself declares it is not semantic.
    assert!(!fv.is_semantic());
    assert_eq!(fv.get_dominant_shape(0), Some(ShapeId(42)));
    assert_eq!(fv.total_hits(), 1000);
    match &fv.slots[0] {
        FeedbackSlot::ShapeFeedback { shape_id, count } => {
            assert_eq!(*shape_id, ShapeId(42));
            assert_eq!(*count, 1000);
        }
        other => panic!("expected ShapeFeedback, got {:?}", other),
    }
}

#[test]
fn determinism_same_sequence_same_state() {
    fn run() -> (IcSite, FeedbackVector) {
        let mut site = IcSite::new();
        let mut fv = FeedbackVector::new(8);
        for i in 0..20u16 {
            let shape = ShapeId(i % 6 + 1);
            if site.lookup(shape).is_some() {
                fv.record_shape(0, shape);
            } else {
                site.record(shape, load(8 * i as usize));
                fv.record_shape(0, shape);
            }
        }
        (site, fv)
    }
    let (a_site, a_fv) = run();
    let (b_site, b_fv) = run();
    assert_eq!(a_site.state(), b_site.state());
    assert_eq!(a_site.hits(), b_site.hits());
    assert_eq!(a_site.misses(), b_site.misses());
    assert_eq!(a_site.transition_count(), b_site.transition_count());
    assert_eq!(a_fv.slots, b_fv.slots);
    assert_eq!(a_fv.reclaim_count(), b_fv.reclaim_count());
    assert_eq!(a_fv.total_hits(), b_fv.total_hits());
}
