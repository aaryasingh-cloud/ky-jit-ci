// Agent 3: differential guards for the real VM property-site IC.
// The 24-byte layout is a cold sidecar; no raw GC pointers are stored.
use jx_ir::ic::vm_ic::{IcStateKind, InlineCacheSlot, OwnDataSiteEntry, IC_WAYS};

#[test]
fn exact_short_key_guard_and_long_key_fallback() {
    let keys = [
        "",
        "a",
        "ab",
        "abc",
        "abcd",
        "abcde",
        "a\0",
        "a\0\0",
        "ab\0",
        "\0\0\0\0",
        "é",
        "éx",
        "😀",
        "😀x",
        "αβγ",
        "long-property-name",
    ];
    assert_eq!(std::mem::size_of::<OwnDataSiteEntry>(), 24);
    for &key in &keys {
        let e = OwnDataSiteEntry::new(77, 11, 5, key);
        assert!(e.key_matches(77, key), "own key {key:?}");
        assert!(!e.key_matches(78, key), "cross heap owner {key:?}");
        let mut slot = InlineCacheSlot::new();
        assert!(slot.learn(e));
        assert_eq!(slot.state(), IcStateKind::Monomorphic);
        assert_eq!(slot.lookup(77, 11, key), Some(e));
        assert_eq!(slot.lookup(78, 11, key), None);
        assert_eq!(slot.lookup(77, 12, key), None);
        for &other in &keys {
            if other.len() == key.len() && other != key {
                assert_eq!(
                    slot.lookup(77, 11, other),
                    None,
                    "mismatched key {key:?} vs {other:?}"
                );
            }
        }
    }
}

#[test]
fn polymorphic_ways_and_invalidation_still_sound() {
    let keys = ["id", "link", "state", "taskTable"];
    let mut site = InlineCacheSlot::new();
    for (i, &key) in keys.iter().enumerate() {
        let e = OwnDataSiteEntry::new(100 + i as u64, 10 + i as u32, i, key);
        assert!(site.learn(e));
    }
    assert_eq!(site.state(), IcStateKind::Polymorphic);
    assert_eq!(IC_WAYS, 4);
    for (i, &key) in keys.iter().enumerate() {
        let owner = 100 + i as u64;
        let shape = 10 + i as u32;
        assert_eq!(
            site.lookup(owner, shape, key).map(|e| e.slot),
            Some(i as u32)
        );
        assert_eq!(site.lookup(owner + 1, shape, key), None);
        assert_eq!(site.lookup(owner, shape + 1, key), None);
    }
    // The fifth unrelated shape must not make the cache unsound.
    assert!(!site.learn(OwnDataSiteEntry::new(1000, 50, 7, "x")));
    assert_eq!(site.state(), IcStateKind::Megamorphic);
    for (i, &key) in keys.iter().enumerate() {
        assert_eq!(site.lookup(100 + i as u64, 10 + i as u32, key), None);
    }
}

#[test]
fn mono_refresh_changes_only_matching_entry() {
    let mut site = InlineCacheSlot::new();
    let first = OwnDataSiteEntry::new(1, 7, 2, "kind");
    assert!(site.learn(first));
    assert_eq!(site.lookup(1, 7, "kind"), Some(first));
    let next = OwnDataSiteEntry::new(1, 7, 3, "kind");
    assert!(site.learn(next));
    assert_eq!(site.lookup(1, 7, "kind"), Some(next));
    assert_eq!(site.lookup(1, 7, "task"), None);
}

#[test]
fn empty_way_never_matches_reserved_zero_shape() {
    // Shape ID 0 is the unoccupied-way sentinel. A polymorphic scan must not
    // materialize that sentinel as a live own-DATA cache hit for empty keys.
    let mut site = InlineCacheSlot::new();
    assert!(site.learn(OwnDataSiteEntry::new(7, 11, 0, "id")));
    assert!(site.learn(OwnDataSiteEntry::new(7, 12, 1, "link")));
    assert_eq!(site.state(), IcStateKind::Polymorphic);
    assert!(site.lookup(0, 0, "").is_none());
    assert!(site.lookup(7, 0, "").is_none());
    assert!(site.lookup(0, 0, "\0").is_none());
    assert_eq!(site.lookup(7, 12, "link").map(|x| x.slot), Some(1));
}

#[test]
fn cache_layout_fits_fixed_sidecar_budget() {
    assert_eq!(std::mem::size_of::<OwnDataSiteEntry>(), 24);
    // 4 ways x 24 B + the exact-long-key box (16 B, one per SITE) + 3 state
    // bytes padded to 8 = 120 B. The +16 over the old 104 B bound buys the
    // long-key exactness proof in `src/ic/vm_ic.rs` (`exact_long_key`): a
    // 32-bit fingerprint must never be allowed to pick another key's slot.
    assert_eq!(std::mem::size_of::<InlineCacheSlot>(), 120);
}
