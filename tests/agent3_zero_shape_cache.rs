//! Agent3 adversarial checks for reserved shape-id zero and empty IC ways.
//! These regressions are separate from the ordinary nonzero-shape VM smoke suite.
use jx_ir::ic::vm_ic::{IcStateKind, InlineCacheSlot, OwnDataSiteEntry};

#[test]
fn monomorphic_empty_way_cannot_be_a_hit() {
    let mut site = InlineCacheSlot::new();
    // Shape ID zero is reserved — `Heap::next_shape_id` starts at 1 and
    // `get_shape(0)` is None — so it doubles as the FREE-way sentinel
    // (`OwnDataSiteEntry::is_used()` is `shape_id != 0`). The invariant is
    // therefore two-sided, and both sides fail closed:
    //
    //  * a low-level caller that tries to learn shape zero is REFUSED (no way
    //    is consumed, the site stays uninitialized), and
    //  * no lookup may ever return a free way, whose zeroed `slot` field would
    //    be read by the direct-offset terminal as a real field index.
    assert!(!site.learn(OwnDataSiteEntry::new(0, 0, 0, "")));
    assert_eq!(site.state(), IcStateKind::Uninitialized);
    assert!(!site.can_learn(0, 0));
    assert_eq!(site.lookup(0, 0, ""), None);
    assert_eq!(site.lookup(7, 0, ""), None);

    // A real shape is learnable, becomes monomorphic, and answers — while the
    // sentinel still cannot be materialized as a hit for any key, in
    // monomorphic or polymorphic state.
    assert!(site.learn(OwnDataSiteEntry::new(0, 7, 5, "")));
    assert_eq!(site.state(), IcStateKind::Monomorphic);
    assert_eq!(site.lookup(0, 0, ""), None);
    assert_eq!(site.lookup(0, 0, "id"), None);
    assert_eq!(site.lookup(0, 7, "").map(|e| e.slot), Some(5));
    assert!(site.learn(OwnDataSiteEntry::new(0, 8, 6, "")));
    assert_eq!(site.state(), IcStateKind::Polymorphic);
    assert_eq!(site.lookup(0, 0, ""), None);
    assert_eq!(site.lookup(0, 7, "").map(|e| e.slot), Some(5));
    assert_eq!(site.lookup(0, 8, "").map(|e| e.slot), Some(6));
}

#[test]
fn polymorphic_empty_way_cannot_be_a_hit() {
    let mut site = InlineCacheSlot::new();
    assert!(site.learn(OwnDataSiteEntry::new(10, 21, 1, "link")));
    assert!(site.learn(OwnDataSiteEntry::new(10, 22, 2, "id")));
    assert_eq!(site.state(), IcStateKind::Polymorphic);
    for key in ["", "\0", "id", "link"] {
        assert_eq!(site.lookup(0, 0, key), None);
        assert_eq!(site.lookup(10, 0, key), None);
    }
    assert_eq!(site.lookup(10, 22, "id").map(|x| x.slot), Some(2));
}

#[test]
fn free_way_remains_unreadable_after_invalidation() {
    let mut site = InlineCacheSlot::new();
    assert!(site.learn(OwnDataSiteEntry::new(12, 100, 7, "taskTable")));
    site.invalidate_all();
    assert_eq!(site.state(), IcStateKind::Uninitialized);
    assert_eq!(site.lookup(0, 0, ""), None);
    assert_eq!(site.lookup(12, 100, "taskTable"), None);
}
