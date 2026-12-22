//! GC precise root enumeration — Phase B1.
//!
//! Complements `generational.rs`: where `GcHeap::roots` is a flat
//! `Vec<*mut ObjectHeader>` (linear `remove_root`, per-collection copy in
//! `gather_roots`) and `SafepointManager` linear-scans its safepoint `Vec`
//! on every hit, this module keeps every root category in an ordered map
//! keyed by `ptr as usize`, so lookup is O(log n) and enumeration is
//! deterministic (sorted by address).
//!
//! Raw pointers are never hashed or compared as pointers in sets; they are
//! stored as `usize` keys internally and only cast back to
//! `*mut ObjectHeader` when a `RootSlot` is materialised. Nothing in this
//! module dereferences a pointer.
use crate::gc::generational::ObjectHeader;
use crate::gc::safepoints::{PollLocation, PollSite};
#[allow(unused_imports)]
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RootKind {
    StackSlot,
    NativeReg,
    NativeSlot,
    Global,
    MicrotaskQueue,
    ModuleRegistry,
    SymbolRegistry,
    Pinned,
    Continuation,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RootSlot {
    pub ptr: *mut ObjectHeader,
    pub kind: RootKind,
}
// NOTE: raw pointers are not Eq/Hash — store as usize internally for sets.

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SafepointId(pub u64);

/// Stack map at a safepoint: live heap refs with their locations (B1.1, B1.2).
#[derive(Debug, Clone, Default)]
pub struct StackMap {
    pub safepoint: SafepointId,
    pub live: BTreeMap<usize, RootSlot>, // key = ptr as usize
}

/// Derived/interior pointer + relocation rule (B1.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DerivedPointer {
    pub base: *mut ObjectHeader,
    pub offset: u32,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RelocRule {
    MoveWithBase,
    PinBase,
    Reject, // Reject = verifier must have banned it across MayGC
}
impl DerivedPointer {
    pub fn relocate(&self, delta: isize, rule: RelocRule) -> Option<*mut ObjectHeader> {
        match rule {
            RelocRule::MoveWithBase => Some((self.base as isize + delta) as *mut ObjectHeader),
            RelocRule::PinBase => Some(self.base),
            RelocRule::Reject => None,
        }
    }
}

/// Pinned references (B1.4) — external backing stores.
#[derive(Debug, Default)]
pub struct PinSet {
    pins: HashSet<usize>,
}

/// Virtual objects requiring materialization at observable boundaries (B1.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VirtualObjId(pub u32);
#[derive(Debug, Default)]
pub struct MaterializationSet {
    pub objs: BTreeSet<VirtualObjId>,
}

/// Active frame + continuation metadata (B1.6).
#[derive(Debug, Clone, Default)]
pub struct FrameRoots {
    pub frame_id: u64,
    pub continuation: bool,
    pub stack_map: Option<SafepointId>,
}

/// The precise root set (B1.7): compiled frames, microtask queue, module
/// registry, global symbol registry, globals, pins.
#[derive(Debug, Default)]
pub struct RootSet {
    pub stack_maps: BTreeMap<SafepointId, StackMap>,
    pub frames: BTreeMap<u64, FrameRoots>,
    pub microtask_queue: Vec<usize>,
    pub module_registry: Vec<usize>,
    pub symbol_registry: Vec<usize>,
    pub globals: BTreeSet<usize>,
    pub pins: PinSet,
    pub derived: Vec<DerivedPointer>,
    pub virtual_objs: MaterializationSet,
    /// Generic root slots added via `add_root`, keyed by `ptr as usize`.
    slots: BTreeMap<usize, RootSlot>,
}

fn insert_root(by_ptr: &mut BTreeMap<usize, RootSlot>, ptr: usize, kind: RootKind) {
    by_ptr
        .entry(ptr)
        .or_insert(RootSlot { ptr: ptr as *mut ObjectHeader, kind });
}

fn shift_vec(pins: &HashSet<usize>, v: &mut Vec<usize>, delta: isize) {
    for p in v.iter_mut() {
        if !pins.contains(p) {
            *p = (*p as isize + delta) as usize;
        }
    }
}

impl RootSet {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_root(&mut self, slot: RootSlot) {
        self.slots.insert(slot.ptr as usize, slot);
    }

    pub fn remove_root(&mut self, ptr: *mut ObjectHeader) {
        self.slots.remove(&(ptr as usize));
    }

    pub fn add_stack_map(&mut self, sm: StackMap) {
        self.stack_maps.insert(sm.safepoint, sm);
    }

    pub fn add_frame(&mut self, f: FrameRoots) {
        self.frames.insert(f.frame_id, f);
    }

    pub fn pin(&mut self, ptr: *mut ObjectHeader) {
        self.pins.pins.insert(ptr as usize);
    }

    pub fn unpin(&mut self, ptr: *mut ObjectHeader) {
        self.pins.pins.remove(&(ptr as usize));
    }

    pub fn is_pinned(&self, ptr: *mut ObjectHeader) -> bool {
        self.pins.pins.contains(&(ptr as usize))
    }

    pub fn register_derived(&mut self, d: DerivedPointer) {
        self.derived.push(d);
    }

    /// Enumerate all roots in deterministic order (BTreeSet/BTreeMap
    /// iteration). O(n log n) lookup per safepoint, NOT linear scan.
    pub fn enumerate(&self) -> Vec<RootSlot> {
        let mut by_ptr: BTreeMap<usize, RootSlot> = BTreeMap::new();
        for (&k, &slot) in &self.slots {
            by_ptr.insert(k, slot);
        }
        for sm in self.stack_maps.values() {
            for (&k, &slot) in &sm.live {
                by_ptr.entry(k).or_insert(slot);
            }
        }
        for &p in &self.microtask_queue {
            insert_root(&mut by_ptr, p, RootKind::MicrotaskQueue);
        }
        for &p in &self.module_registry {
            insert_root(&mut by_ptr, p, RootKind::ModuleRegistry);
        }
        for &p in &self.symbol_registry {
            insert_root(&mut by_ptr, p, RootKind::SymbolRegistry);
        }
        for &p in &self.globals {
            insert_root(&mut by_ptr, p, RootKind::Global);
        }
        for &p in &self.pins.pins {
            insert_root(&mut by_ptr, p, RootKind::Pinned);
        }
        by_ptr.into_values().collect()
    }

    pub fn root_count(&self) -> usize {
        self.enumerate().len()
    }

    /// Relocate every root + derived pointer after compaction moved objects
    /// by delta. Pinned bases do not move.
    pub fn relocate_all(&mut self, delta: isize) {
        let old_slots = std::mem::take(&mut self.slots);
        for (key, mut slot) in old_slots {
            if !self.pins.pins.contains(&key) {
                slot.ptr = (slot.ptr as isize + delta) as *mut ObjectHeader;
            }
            self.slots.insert(slot.ptr as usize, slot);
        }
        for sm in self.stack_maps.values_mut() {
            let old_live = std::mem::take(&mut sm.live);
            for (key, mut slot) in old_live {
                if !self.pins.pins.contains(&key) {
                    slot.ptr = (slot.ptr as isize + delta) as *mut ObjectHeader;
                }
                sm.live.insert(slot.ptr as usize, slot);
            }
        }
        shift_vec(&self.pins.pins, &mut self.microtask_queue, delta);
        shift_vec(&self.pins.pins, &mut self.module_registry, delta);
        shift_vec(&self.pins.pins, &mut self.symbol_registry, delta);
        let old_globals = std::mem::take(&mut self.globals);
        for p in old_globals {
            let np = if self.pins.pins.contains(&p) {
                p
            } else {
                (p as isize + delta) as usize
            };
            self.globals.insert(np);
        }
        for d in self.derived.iter_mut() {
            if !self.pins.pins.contains(&(d.base as usize)) {
                d.base = (d.base as isize + delta) as *mut ObjectHeader;
            }
        }
    }

    /// Scan every root visible when the mutator parks at `site` (see
    /// `scan_roots_at_poll_site`).
    pub fn scan_at_poll_site(&self, site: &PollSite) -> PollRootScan {
        scan_roots_at_poll_site(self, site)
    }

    /// Scan the roots at the poll site whose handshake reported
    /// `stack_map_id` (see `scan_roots_at_poll`).
    pub fn scan_at_poll(&self, stack_map_id: SafepointId) -> Vec<RootSlot> {
        scan_roots_at_poll(self, stack_map_id)
    }
}

/// Result of scanning roots at a poll site: the roots to trace, in
/// deterministic (address-sorted) order, plus the site's location for the
/// handshake record.
#[derive(Debug, Clone)]
pub struct PollRootScan {
    pub location: PollLocation,
    pub roots: Vec<RootSlot>,
}

/// Scan every root visible when the mutator parks at `site`. All root
/// categories are live at every safepoint, so the scan is the full precise
/// root set; the site's location is carried in the result for the handshake.
pub fn scan_roots_at_poll_site(rs: &RootSet, site: &PollSite) -> PollRootScan {
    PollRootScan {
        location: site.location,
        roots: rs.enumerate(),
    }
}

/// Scan the roots at the poll site whose handshake reported `stack_map_id`:
/// that stack map's live frame slots plus every non-frame root category
/// (generic slots, microtask queue, module/symbol registries, globals,
/// pins). Deterministic order: sorted ascending by address.
pub fn scan_roots_at_poll(rs: &RootSet, stack_map_id: SafepointId) -> Vec<RootSlot> {
    let mut by_ptr: BTreeMap<usize, RootSlot> = BTreeMap::new();
    if let Some(sm) = rs.stack_maps.get(&stack_map_id) {
        for (&k, &slot) in &sm.live {
            by_ptr.entry(k).or_insert(slot);
        }
    }
    for (&k, &slot) in &rs.slots {
        by_ptr.entry(k).or_insert(slot);
    }
    for &p in &rs.microtask_queue {
        insert_root(&mut by_ptr, p, RootKind::MicrotaskQueue);
    }
    for &p in &rs.module_registry {
        insert_root(&mut by_ptr, p, RootKind::ModuleRegistry);
    }
    for &p in &rs.symbol_registry {
        insert_root(&mut by_ptr, p, RootKind::SymbolRegistry);
    }
    for &p in &rs.globals {
        insert_root(&mut by_ptr, p, RootKind::Global);
    }
    for &p in &rs.pins.pins {
        insert_root(&mut by_ptr, p, RootKind::Pinned);
    }
    by_ptr.into_values().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    /// Fake, aligned, non-null object pointers. Never dereferenced.
    fn fake(n: usize) -> *mut ObjectHeader {
        (0x1_0000 + n * 16) as *mut ObjectHeader
    }

    #[test]
    fn add_remove_roots_enumerate_sorted_and_count() {
        let mut rs = RootSet::new();
        let p1 = fake(3);
        let p2 = fake(1);
        let p3 = fake(2);
        rs.add_root(RootSlot { ptr: p1, kind: RootKind::StackSlot });
        rs.add_root(RootSlot { ptr: p2, kind: RootKind::Global });
        rs.add_root(RootSlot { ptr: p3, kind: RootKind::StackSlot });
        assert_eq!(rs.root_count(), 3);
        let e = rs.enumerate();
        assert_eq!(e.len(), 3);
        // Deterministic sorted order by address: p2 < p3 < p1.
        assert_eq!(e[0].ptr, p2);
        assert_eq!(e[1].ptr, p3);
        assert_eq!(e[2].ptr, p1);
        assert_eq!(e[0].kind, RootKind::Global);
        rs.remove_root(p3);
        assert_eq!(rs.root_count(), 2);
        let e2 = rs.enumerate();
        assert_eq!(e2.len(), 2);
        assert!(e2.iter().all(|s| s.ptr != p3));
    }

    #[test]
    fn stack_map_lookup_by_safepoint_id() {
        let mut rs = RootSet::new();
        for i in 0..1000u64 {
            let p = fake(i as usize);
            let mut live = BTreeMap::new();
            live.insert(p as usize, RootSlot { ptr: p, kind: RootKind::StackSlot });
            rs.add_stack_map(StackMap { safepoint: SafepointId(i), live });
        }
        assert_eq!(rs.stack_maps.len(), 1000);
        // Keyed lookup (O(log n)), not a scan: every id retrievable directly.
        for i in 0..1000u64 {
            let sm = &rs.stack_maps[&SafepointId(i)];
            assert_eq!(sm.safepoint, SafepointId(i));
            assert!(sm.live.contains_key(&(fake(i as usize) as usize)));
        }
        let sm = &rs.stack_maps[&SafepointId(500)];
        assert_eq!(sm.live.len(), 1);
        assert_eq!(sm.live[&(fake(500) as usize)].ptr, fake(500));
    }

    #[test]
    fn derived_pointer_relocation_rules() {
        let base = fake(10);
        let d = DerivedPointer { base, offset: 8 };
        assert_eq!(
            d.relocate(0x100, RelocRule::MoveWithBase),
            Some((base as isize + 0x100) as *mut ObjectHeader)
        );
        assert_eq!(d.relocate(0x100, RelocRule::PinBase), Some(base));
        assert_eq!(d.relocate(0x100, RelocRule::Reject), None);
    }

    #[test]
    fn pin_prevents_relocation_of_that_root() {
        let mut rs = RootSet::new();
        let pinned = fake(1);
        let moving = fake(2);
        rs.add_root(RootSlot { ptr: pinned, kind: RootKind::Pinned });
        rs.add_root(RootSlot { ptr: moving, kind: RootKind::StackSlot });
        rs.pin(pinned);
        assert!(rs.is_pinned(pinned));
        assert!(!rs.is_pinned(moving));
        rs.relocate_all(0x40);
        let e = rs.enumerate();
        let pinned_slot = e.iter().find(|s| s.kind == RootKind::Pinned).unwrap();
        assert_eq!(pinned_slot.ptr, pinned, "pinned root must not move");
        let moving_slot = e.iter().find(|s| s.kind == RootKind::StackSlot).unwrap();
        assert_eq!(moving_slot.ptr, (moving as isize + 0x40) as *mut ObjectHeader);
        rs.unpin(pinned);
        assert!(!rs.is_pinned(pinned));
    }

    #[test]
    fn enumerate_includes_microtask_module_and_symbol_registries() {
        let mut rs = RootSet::new();
        rs.microtask_queue.push(fake(100) as usize);
        rs.module_registry.push(fake(101) as usize);
        rs.symbol_registry.push(fake(102) as usize);
        rs.globals.insert(fake(103) as usize);
        let e = rs.enumerate();
        assert_eq!(e.len(), 4);
        let by_ptr: BTreeMap<usize, RootKind> =
            e.iter().map(|s| (s.ptr as usize, s.kind)).collect();
        assert_eq!(by_ptr[&(fake(100) as usize)], RootKind::MicrotaskQueue);
        assert_eq!(by_ptr[&(fake(101) as usize)], RootKind::ModuleRegistry);
        assert_eq!(by_ptr[&(fake(102) as usize)], RootKind::SymbolRegistry);
        assert_eq!(by_ptr[&(fake(103) as usize)], RootKind::Global);
    }

    #[test]
    fn ten_k_roots_enumerate_deterministic_and_fast() {
        let mut rs = RootSet::new();
        for i in 0..10_000usize {
            rs.add_root(RootSlot { ptr: fake(i), kind: RootKind::StackSlot });
        }
        assert_eq!(rs.root_count(), 10_000);
        let t = Instant::now();
        let e1 = rs.enumerate();
        let dt = t.elapsed();
        let e2 = rs.enumerate();
        assert_eq!(e1, e2, "two enumerations must be identical");
        assert!(
            dt < Duration::from_millis(50),
            "enumerate of 10k roots took {:?} (bound: 50ms)",
            dt
        );
        // Sorted ascending by address.
        assert!(e1.windows(2).all(|w| (w[0].ptr as usize) < (w[1].ptr as usize)));
    }

    #[test]
    fn relocate_all_moves_every_non_pinned_root() {
        let mut rs = RootSet::new();
        let ps: Vec<*mut ObjectHeader> = (0..100).map(fake).collect();
        for &p in &ps {
            rs.add_root(RootSlot { ptr: p, kind: RootKind::StackSlot });
        }
        rs.microtask_queue.push(fake(1000) as usize);
        rs.globals.insert(fake(1001) as usize);
        rs.pin(ps[0]);
        let delta: isize = 0x1000;
        rs.relocate_all(delta);
        let e = rs.enumerate();
        for &p in &ps {
            let expected = if p == ps[0] {
                p
            } else {
                (p as isize + delta) as *mut ObjectHeader
            };
            assert!(
                e.iter().any(|s| s.ptr == expected),
                "root {:?} should have relocated to {:?}",
                p,
                expected
            );
        }
        assert!(e.iter().any(|s| s.ptr == (fake(1000) as isize + delta) as *mut ObjectHeader));
        assert!(e.iter().any(|s| s.ptr == (fake(1001) as isize + delta) as *mut ObjectHeader));
        // Derived pointers follow their base; a pinned base stays put.
        rs.register_derived(DerivedPointer { base: ps[1], offset: 4 });
        rs.register_derived(DerivedPointer { base: ps[0], offset: 8 });
        rs.relocate_all(delta);
        assert_eq!(rs.derived[0].base, (ps[1] as isize + delta) as *mut ObjectHeader);
        assert_eq!(rs.derived[1].base, ps[0], "derived on a pinned base must not move");
    }
}

#[cfg(test)]
mod poll_scan_tests {
    use super::*;
    use crate::gc::safepoints::{PollLocation, SafepointKind, SafepointPoller};

    /// Fake, aligned, non-null object pointers. Never dereferenced.
    fn fake(n: usize) -> *mut ObjectHeader {
        (0x1_0000 + n * 16) as *mut ObjectHeader
    }

    #[test]
    fn scan_at_poll_site_returns_full_root_set_deterministic() {
        let mut rs = RootSet::new();
        rs.add_root(RootSlot { ptr: fake(3), kind: RootKind::StackSlot });
        rs.add_root(RootSlot { ptr: fake(1), kind: RootKind::Global });
        rs.globals.insert(fake(2) as usize);
        let site = PollSite {
            location: PollLocation::Call,
            kind: SafepointKind::Call,
            emitted: true,
        };
        let scan = rs.scan_at_poll_site(&site);
        assert_eq!(scan.location, PollLocation::Call);
        assert_eq!(scan.roots.len(), 3);
        // Deterministic: sorted ascending by address.
        assert!(scan
            .roots
            .windows(2)
            .all(|w| (w[0].ptr as usize) < (w[1].ptr as usize)));
        // Repeatable.
        let again = scan_roots_at_poll_site(&rs, &site);
        assert_eq!(scan.roots, again.roots, "poll-site scans must be repeatable");
    }

    #[test]
    fn scan_at_poll_includes_stack_map_live_and_non_frame_categories() {
        let mut rs = RootSet::new();
        let mut live = BTreeMap::new();
        live.insert(
            fake(10) as usize,
            RootSlot { ptr: fake(10), kind: RootKind::StackSlot },
        );
        rs.add_stack_map(StackMap { safepoint: SafepointId(7), live });
        rs.microtask_queue.push(fake(20) as usize);
        rs.module_registry.push(fake(21) as usize);
        rs.symbol_registry.push(fake(22) as usize);
        rs.globals.insert(fake(23) as usize);
        rs.add_root(RootSlot { ptr: fake(30), kind: RootKind::StackSlot });
        rs.pin(fake(31));
        let roots = rs.scan_at_poll(SafepointId(7));
        let ptrs: Vec<usize> = roots.iter().map(|s| s.ptr as usize).collect();
        for n in [10usize, 20, 21, 22, 23, 30, 31] {
            assert!(
                ptrs.contains(&(fake(n) as usize)),
                "root fake({n}) must be scanned at the poll site"
            );
        }
        assert_eq!(roots.len(), 7);
        // Sorted ascending by address.
        assert!(roots
            .windows(2)
            .all(|w| (w[0].ptr as usize) < (w[1].ptr as usize)));
        // Unknown stack-map id: frame slots absent, non-frame categories still scanned.
        let roots2 = scan_roots_at_poll(&rs, SafepointId(999));
        assert!(!roots2.iter().any(|s| s.ptr == fake(10)));
        assert_eq!(roots2.len(), 6);
    }

    #[test]
    fn emitted_poll_sites_feed_root_scans() {
        // Wire the 4 documented sites, then scan roots at each emitted site.
        let mut poller = SafepointPoller::new();
        poller.emit_poll(PollLocation::Allocation, SafepointKind::Allocation);
        poller.emit_poll(PollLocation::LoopBackedge, SafepointKind::LoopPoll);
        poller.emit_poll(PollLocation::Call, SafepointKind::Call);
        poller.emit_poll(PollLocation::Deopt, SafepointKind::Deopt);
        assert!(poller.all_sites_emitted());
        let mut rs = RootSet::new();
        rs.add_root(RootSlot { ptr: fake(1), kind: RootKind::StackSlot });
        for site in &poller.poll_sites {
            let scan = scan_roots_at_poll_site(&rs, site);
            assert_eq!(scan.roots.len(), 1);
            assert_eq!(scan.roots[0].ptr, fake(1));
        }
    }
}
