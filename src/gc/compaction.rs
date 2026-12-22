//! GC compaction & relocation — Phase B4.
//!
//! This module is the *planning* side of compaction: it works entirely in
//! `usize` addresses and never dereferences a pointer, so it is safe to run
//! against a root set / stack map without stopping the world. The legacy
//! moving half lives in `generational.rs::compact_old_gen` (sliding compaction
//! over the real heap, forwarding via the header's `forward` word); this module
//! computes the same forwarding table up front, from a list of live objects,
//! and applies it to a `RootSet` (B4.1–B4.4).
//!
//! Design note — the legacy `object_size` +64 hole: sizes here come from the
//! `Region`'s live list, never from an object header, so a header size hole
//! cannot desynchronise the plan.
use crate::gc::generational::ObjectHeader;
use crate::gc::roots::{DerivedPointer, RelocRule, RootSet};
use std::collections::{BTreeMap, BTreeSet};

/// Forwarding: old address -> new address after compaction.
#[derive(Debug, Default)]
pub struct ForwardingTable {
    pub map: BTreeMap<usize, usize>,
}
impl ForwardingTable {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn set_forward(&mut self, old: usize, new: usize) {
        self.map.insert(old, new);
    }
    pub fn forward(&self, old: usize) -> Option<usize> {
        self.map.get(&old).copied()
    }
    pub fn is_forwarded(&self, old: usize) -> bool {
        self.map.contains_key(&old)
    }
}

/// A movable region (nursery/old-gen page) with live objects.
#[derive(Debug, Clone)]
pub struct Region {
    pub base: usize,
    pub size: usize,
    pub live: Vec<(usize, usize)>, // (addr, size) pairs, sorted by addr
}

/// Compaction plan: sliding compaction within a region — compute new addresses.
#[derive(Debug, Default)]
pub struct CompactionPlan {
    pub regions: Vec<Region>,
    pub table: ForwardingTable,
}
impl CompactionPlan {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn add_region(&mut self, mut r: Region) {
        r.live.sort_by_key(|&(addr, _)| addr);
        self.regions.push(r);
    }
    /// Sliding compaction: live objects packed to region base, preserving
    /// order. Returns the forwarding table (old addr -> new addr; objects that
    /// do not move are absent).
    pub fn plan(&mut self) -> &ForwardingTable {
        self.table = ForwardingTable::new();
        for r in &self.regions {
            let mut cursor = r.base;
            for &(addr, size) in &r.live {
                if addr != cursor {
                    self.table.set_forward(addr, cursor);
                }
                cursor += size;
            }
        }
        &self.table
    }
    /// Bytes freed by the plan: everything in each region that is not live.
    pub fn total_freed(&self) -> usize {
        self.regions
            .iter()
            .map(|r| {
                let live: usize = r.live.iter().map(|&(_, s)| s).sum();
                r.size.saturating_sub(live)
            })
            .sum()
    }
}

/// Relocation rules per pointer kind (B4.1, B4.2): GPR, XMM, stack slots,
/// globals, IC entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PointerKind {
    Gpr,
    Xmm,
    StackSlot,
    Global,
    IcEntry,
    Derived,
}
impl PointerKind {
    /// Whether a pointer of this kind is fixed up by a forwarding-table lookup
    /// alone. Derived (interior) pointers are not: they need their base's delta
    /// plus a `RelocRule`.
    pub fn table_relocatable(self) -> bool {
        !matches!(self, PointerKind::Derived)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RelocError {
    DerivedPointerLive,
    UnforwardedPointer(usize),
    PinnedMoved,
}

/// Relocate one derived pointer under its rule (B4.2). `Reject` across a MayGC
/// op is the verifier's job to have banned; here a forwarded base under
/// `Reject` is an error, `MoveWithBase` applies the table, `PinBase` keeps the
/// base put.
pub fn relocate_derived(
    d: &DerivedPointer,
    rule: RelocRule,
    table: &ForwardingTable,
) -> Result<usize, RelocError> {
    let base = d.base as usize;
    match rule {
        RelocRule::Reject => {
            if table.is_forwarded(base) {
                Err(RelocError::DerivedPointerLive)
            } else {
                Ok(base)
            }
        }
        RelocRule::PinBase => Ok(base),
        RelocRule::MoveWithBase => Ok(table.forward(base).unwrap_or(base)),
    }
}

/// Apply forwarding to a root set + derived pointers (B4.1–B4.4). Pinned
/// objects must NOT be in the forwarding table.
///
/// Checks, in order: no pinned address is forwarded (`PinnedMoved`); no
/// derived pointer has a forwarded base (`DerivedPointerLive` — `RootSet`
/// does not carry per-pointer rules, so all derived pointers are treated
/// under `RelocRule::Reject` here, the conservative reading; rule-aware
/// callers should use [`relocate_derived`]); every root address is either a
/// forwarding key or lies outside the moved spans (`UnforwardedPointer`).
/// Then the table is applied to every root container.
pub fn relocate_roots(
    roots: &mut RootSet,
    table: &ForwardingTable,
    pinned: &BTreeSet<usize>,
) -> Result<(), RelocError> {
    // B4.3: a pinned object must never be moved.
    for &old in table.map.keys() {
        if pinned.contains(&old) {
            return Err(RelocError::PinnedMoved);
        }
    }
    // B4.5: a live derived pointer across a move cannot be fixed up by a table
    // lookup alone.
    for d in &roots.derived {
        if table.is_forwarded(d.base as usize) {
            return Err(RelocError::DerivedPointerLive);
        }
    }
    // B4.4: audit every root address. In sliding compaction every live object
    // at or after the first gap moves (it is a key), and every live object
    // before the first gap keeps its address (it is below the lowest key), so
    // a root strictly between two consecutive keys points into a hole or a
    // moved-away object.
    let keys: Vec<usize> = table.map.keys().copied().collect();
    let snapshot = roots.enumerate();
    if keys.len() >= 2 {
        for slot in &snapshot {
            let a = slot.ptr as usize;
            if pinned.contains(&a) || roots.is_pinned(slot.ptr) {
                continue;
            }
            if table.is_forwarded(a) {
                continue;
            }
            for w in keys.windows(2) {
                if a > w[0] && a < w[1] {
                    return Err(RelocError::UnforwardedPointer(a));
                }
            }
        }
    }
    // Apply. Generic slots are re-keyed through the public add/remove API.
    for slot in &snapshot {
        let a = slot.ptr as usize;
        if pinned.contains(&a) || roots.is_pinned(slot.ptr) {
            continue;
        }
        if let Some(n) = table.forward(a) {
            roots.remove_root(slot.ptr);
            roots.add_root(crate::gc::roots::RootSlot {
                ptr: n as *mut ObjectHeader,
                kind: slot.kind,
            });
        }
    }
    // Stack maps: re-key each live set.
    for sm in roots.stack_maps.values_mut() {
        let old = std::mem::take(&mut sm.live);
        for (k, mut slot) in old {
            let np = if pinned.contains(&k) {
                k
            } else {
                table.forward(k).unwrap_or(k)
            };
            slot.ptr = np as *mut ObjectHeader;
            sm.live.insert(np, slot);
        }
    }
    // Registry vectors.
    for v in [
        &mut roots.microtask_queue,
        &mut roots.module_registry,
        &mut roots.symbol_registry,
    ] {
        for p in v.iter_mut() {
            if !pinned.contains(p) {
                if let Some(n) = table.forward(*p) {
                    *p = n;
                }
            }
        }
    }
    // Globals.
    let old_globals = std::mem::take(&mut roots.globals);
    for p in old_globals {
        let np = if pinned.contains(&p) {
            p
        } else {
            table.forward(p).unwrap_or(p)
        };
        roots.globals.insert(np);
    }
    // Derived pointers with unforwarded bases are unchanged; forwarded bases
    // were rejected above. Pins never move.
    Ok(())
}

/// Segregated old-gen free list (B4.9).
#[derive(Debug, Default)]
pub struct FreeList {
    pub free: BTreeMap<usize, usize>, // addr -> size, sorted
}
const ALIGN: usize = 8;
fn align_up(n: usize, align: usize) -> usize {
    (n + align - 1) & !(align - 1)
}
impl FreeList {
    pub fn new() -> Self {
        Self::default()
    }
    /// Insert a free fragment, coalescing with adjacent blocks.
    pub fn insert(&mut self, addr: usize, size: usize) {
        if size == 0 {
            return;
        }
        let mut addr = addr;
        let mut size = size;
        if let Some((&pa, &ps)) = self.free.range(..addr).next_back() {
            if pa + ps == addr {
                self.free.remove(&pa);
                addr = pa;
                size += ps;
            }
        }
        if let Some((&na, &ns)) = self.free.range(addr + size..).next() {
            if na == addr + size {
                self.free.remove(&na);
                size += ns;
            }
        }
        self.free.insert(addr, size);
    }
    /// Best-fit allocation: returns the smallest block that fits (ties go to
    /// the lowest address) and reinserts the remainder.
    pub fn allocate(&mut self, size: usize) -> Option<usize> {
        let need = align_up(size, ALIGN);
        if need == 0 {
            return None;
        }
        let mut best: Option<(usize, usize)> = None; // (addr, size)
        for (&a, &s) in &self.free {
            if s >= need {
                match best {
                    Some((_, bs)) if bs <= s => {}
                    _ => best = Some((a, s)),
                }
            }
        }
        let (a, s) = best?;
        self.free.remove(&a);
        if s > need {
            self.free.insert(a + need, s - need);
        }
        Some(a)
    }
    pub fn total_free(&self) -> usize {
        self.free.values().sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gc::roots::{DerivedPointer, RelocRule, RootKind, RootSlot, SafepointId, StackMap};
    use std::time::{Duration, Instant};

    fn fake(n: usize) -> usize {
        0x1_0000 + n * 16
    }
    fn ptr(n: usize) -> *mut ObjectHeader {
        fake(n) as *mut ObjectHeader
    }

    #[test]
    fn sliding_compaction_packs_live_objects_at_base() {
        let base = 0x1_0000;
        // Live objects with gaps: [base, +0x20), gap 0x40, [+0x60, +0x20),
        // gap 0x10, [+0x90, +0x10). Region spans exactly base..base+0xA0.
        let live = vec![(base, 0x20), (base + 0x60, 0x20), (base + 0x90, 0x10)];
        let mut plan = CompactionPlan::new();
        plan.add_region(Region { base, size: 0xA0, live });
        let t = plan.plan();
        // First object already at base: not forwarded.
        assert!(!t.is_forwarded(base));
        assert_eq!(t.forward(base), None);
        // Second packs to base+0x20, third to base+0x40.
        assert_eq!(t.forward(base + 0x60), Some(base + 0x20));
        assert_eq!(t.forward(base + 0x90), Some(base + 0x40));
        assert_eq!(t.map.len(), 2);
        // total_freed = gaps = 0x40 + 0x10 = 0x50 (= size 0xA0 - live 0x50).
        assert_eq!(plan.total_freed(), 0x50);
    }

    #[test]
    fn multiple_regions_compact_independently() {
        let b1 = 0x1_0000;
        let b2 = 0x2_0000;
        let mut plan = CompactionPlan::new();
        plan.add_region(Region {
            base: b1,
            size: 0x80,
            live: vec![(b1, 0x20), (b1 + 0x40, 0x20)],
        });
        plan.add_region(Region {
            base: b2,
            size: 0x60,
            live: vec![(b2, 0x10), (b2 + 0x30, 0x20)],
        });
        let t = plan.plan();
        // Region 1: second object slides over the 0x20 gap.
        assert_eq!(t.forward(b1 + 0x40), Some(b1 + 0x20));
        // Region 2: independent cursor, second object slides to b2+0x10.
        assert_eq!(t.forward(b2 + 0x30), Some(b2 + 0x10));
        // First objects of both regions do not move.
        assert!(!t.is_forwarded(b1));
        assert!(!t.is_forwarded(b2));
        assert_eq!(plan.total_freed(), (0x80 - 0x40) + (0x60 - 0x30));
    }

    #[test]
    fn relocate_roots_forwards_roots_and_rejects_bad_tables() {
        // Success path: every root kind is forwarded per the table.
        let mut roots = RootSet::new();
        roots.add_root(RootSlot { ptr: ptr(1), kind: RootKind::StackSlot });
        roots.add_root(RootSlot { ptr: ptr(2), kind: RootKind::Global });
        let mut live = BTreeMap::new();
        live.insert(fake(3), RootSlot { ptr: ptr(3), kind: RootKind::StackSlot });
        roots.add_stack_map(StackMap { safepoint: SafepointId(7), live });
        roots.microtask_queue.push(fake(4));
        roots.module_registry.push(fake(5));
        roots.symbol_registry.push(fake(6));
        roots.globals.insert(fake(7));
        let mut table = ForwardingTable::new();
        for n in 2..=7 {
            table.set_forward(fake(n), fake(n) + 0x400);
        }
        let pinned = BTreeSet::new();
        relocate_roots(&mut roots, &table, &pinned).expect("relocation must succeed");
        let addrs: BTreeSet<usize> = roots.enumerate().iter().map(|s| s.ptr as usize).collect();
        assert!(addrs.contains(&fake(1)), "unforwarded root unchanged");
        for n in 2..=7 {
            assert!(addrs.contains(&(fake(n) + 0x400)), "root {} forwarded", n);
            assert!(!addrs.contains(&fake(n)), "old addr {} gone", n);
        }
        assert_eq!(roots.root_count(), 7);

        // Pinned address in the table -> PinnedMoved.
        let mut roots2 = RootSet::new();
        roots2.add_root(RootSlot { ptr: ptr(2), kind: RootKind::Pinned });
        let mut pinned2 = BTreeSet::new();
        pinned2.insert(fake(2));
        let mut table2 = ForwardingTable::new();
        table2.set_forward(fake(2), fake(2) + 0x400);
        assert_eq!(
            relocate_roots(&mut roots2, &table2, &pinned2),
            Err(RelocError::PinnedMoved)
        );

        // Derived pointer on a forwarded base (Reject rule) -> DerivedPointerLive.
        let mut roots3 = RootSet::new();
        roots3.add_root(RootSlot { ptr: ptr(2), kind: RootKind::StackSlot });
        roots3.register_derived(DerivedPointer { base: ptr(2), offset: 8 });
        assert_eq!(
            relocate_roots(&mut roots3, &table2, &BTreeSet::new()),
            Err(RelocError::DerivedPointerLive)
        );
        // Same derived pointer under MoveWithBase relocates via the rule API.
        let d = DerivedPointer { base: ptr(2), offset: 8 };
        assert_eq!(
            relocate_derived(&d, RelocRule::MoveWithBase, &table2),
            Ok(fake(2) + 0x400)
        );
        assert_eq!(
            relocate_derived(&d, RelocRule::Reject, &table2),
            Err(RelocError::DerivedPointerLive)
        );
        assert_eq!(
            relocate_derived(&d, RelocRule::PinBase, &table2),
            Ok(fake(2))
        );
    }

    #[test]
    fn free_list_best_fit_allocate_and_remainder() {
        let mut fl = FreeList::new();
        fl.insert(0x1000, 0x40);
        fl.insert(0x1040, 0x80);
        fl.insert(0x2000, 0x100);
        assert_eq!(fl.total_free(), 0x40 + 0x80 + 0x100);
        // Best fit: 0x40 request takes the exact 0x40 block, no remainder.
        assert_eq!(fl.allocate(0x40), Some(0x1000));
        assert_eq!(fl.total_free(), 0x80 + 0x100);
        // 0x60 request: smallest fitting is the 0x80 block; 0x20 remainder.
        assert_eq!(fl.allocate(0x60), Some(0x1040));
        assert_eq!(fl.total_free(), 0x20 + 0x100);
        assert!(fl.free.contains_key(&(0x1040 + 0x60)));
        assert_eq!(fl.free[&(0x1040 + 0x60)], 0x20);
        // Too big: nothing fits.
        assert_eq!(fl.allocate(0x200), None);
        // Coalescing: adjacent fragments merge.
        let mut fl2 = FreeList::new();
        fl2.insert(0x3000, 0x40);
        fl2.insert(0x3040, 0x40);
        assert_eq!(fl2.free.len(), 1);
        assert_eq!(fl2.free[&0x3000], 0x80);
        assert_eq!(fl2.total_free(), 0x80);
    }

    #[test]
    fn compaction_with_live_derived_pointers_is_rejected() {
        // B4.5: plan a region, register a derived pointer on a moved object,
        // then relocate -> rejected.
        let base = 0x5_0000;
        let mut plan = CompactionPlan::new();
        plan.add_region(Region {
            base,
            size: 0x80,
            live: vec![(base, 0x20), (base + 0x40, 0x20)],
        });
        let table = plan.plan().map.clone();
        assert!(table.contains_key(&(base + 0x40)));
        let mut roots = RootSet::new();
        roots.add_root(RootSlot { ptr: base as *mut ObjectHeader, kind: RootKind::StackSlot });
        roots.register_derived(DerivedPointer {
            base: (base + 0x40) as *mut ObjectHeader,
            offset: 4,
        });
        assert_eq!(
            relocate_roots(&mut roots, &ForwardingTable { map: table }, &BTreeSet::new()),
            Err(RelocError::DerivedPointerLive)
        );
    }

    #[test]
    fn ten_k_live_objects_plan_under_50ms() {
        let base = 0x10_0000;
        let n = 10_000;
        // Every object has a 0x20 gap before it: half the region is holes.
        let live: Vec<(usize, usize)> = (0..n).map(|i| (base + i * 0x40, 0x20)).collect();
        let mut plan = CompactionPlan::new();
        plan.add_region(Region { base, size: n * 0x40, live });
        let t = Instant::now();
        let table = plan.plan();
        let dt = t.elapsed();
        assert_eq!(table.map.len(), n - 1, "all but the first object move");
        assert_eq!(plan.total_freed(), n * 0x20);
        assert!(
            dt < Duration::from_millis(50),
            "planning 10k objects took {:?} (bound: 50ms)",
            dt
        );
    }

    #[test]
    fn no_use_after_move_after_relocate() {
        // B4.7: after relocate, every root addr is either a forwarded target
        // or an address that was never forwarded (unchanged).
        let base = 0x8_0000;
        let mut plan = CompactionPlan::new();
        plan.add_region(Region {
            base,
            size: 0xC0,
            live: vec![(base, 0x20), (base + 0x50, 0x30), (base + 0x90, 0x10)],
        });
        let table = ForwardingTable { map: plan.plan().map.clone() };
        let mut roots = RootSet::new();
        for (a, _) in &plan.regions[0].live {
            roots.add_root(RootSlot { ptr: *a as *mut ObjectHeader, kind: RootKind::StackSlot });
        }
        roots.globals.insert(base + 0x200); // outside the region: unchanged
        relocate_roots(&mut roots, &table, &BTreeSet::new()).expect("ok");
        let targets: BTreeSet<usize> = table.map.values().copied().collect();
        for slot in roots.enumerate() {
            let a = slot.ptr as usize;
            assert!(
                targets.contains(&a) || !table.is_forwarded(a),
                "root at {:#x} is neither a forwarded target nor an unforwarded address",
                a
            );
        }
        // The three live objects now sit packed at base, base+0x20, base+0x50.
        let addrs: BTreeSet<usize> = roots.enumerate().iter().map(|s| s.ptr as usize).collect();
        for expected in [base, base + 0x20, base + 0x50, base + 0x200] {
            assert!(addrs.contains(&expected), "missing packed addr {:#x}", expected);
        }
    }
}
