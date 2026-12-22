//! Agent3 adversarial checks for reserved shape-id zero and empty IC ways.
//! These regressions are separate from the ordinary nonzero-shape VM smoke suite.
use jx_ir::ic::vm_ic::{IcStateKind, InlineCacheSlot, OwnDataSiteEntry};

#[test]
fn monomorphic_empty_way_cannot_be_a_hit() {
    let mut site = InlineCacheSlot::new();
    // Shape ID zero is reserved, so even if a low-level caller tries to
    // learn it, no lookup may return the unused way as a valid cached field.
    assert!(site.learn(OwnDataSiteEntry::new(0, 0, 0, "")));
    assert_eq!(site.state(), IcStateKind::Monomorphic);
    assert_eq!(site.lookup(0, 0, ""), None);
    assert_eq!(site.lookup(7, 0, ""), None);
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
