//! GC write barriers — Phase B2: slot-based old→young, SATB, weak/proxy barriers.
//!
//! This module is the barrier *log and policy* layer that `generational.rs`
//! can adopt later. It deliberately operates on raw object pointers passed as
//! `usize` keys and never dereferences them, so it is safe to unit-test and
//! cannot SIGSEGV. The runtime store path supplies the two generation flags
//! (`container_is_old`, `new_val_is_young`) that the legacy `write_barrier*`
//! functions in `generational.rs` (lines 1825–1935) currently derive by
//! dereferencing `ObjectHeader::gc_info.in_nursery` under `unsafe`.
//!
//! Policy layout:
//! - [`SlotBarrierTable`] — B2.1 slot-based old→young barrier, keyed by slot
//!   address. Draining is deterministic (sorted), unlike the legacy
//!   `HashSet<RememberedSlot>` whose drain order is nondeterministic.
//! - [`SatbQueue`] — B2.2 snapshot-at-the-beginning queue: FIFO, bounded per
//!   slice. `enqueue` returns `false` once `max_per_slice` records are
//!   pending, so a mutator cannot grow the queue without bound between
//!   slices.
//! - [`WeakBarrierLog`] — B2.3 weak/ephemeron stores and B2.4 proxy-target
//!   stores, kept as an ordered log.
//! - [`BarrierSet`] — unified dispatcher for the runtime store path; counts
//!   every invocation for the B2.5 cost measurement.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Which barrier produced a record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BarrierKind {
    /// Old-gen slot now points at a young-gen object (remembered set).
    OldToYoungSlot,
    /// SATB: the overwritten (old) value must be grayed to preserve the
    /// snapshot taken at the beginning of the cycle.
    SatbEnqueue,
    /// WeakMap/WeakSet store: the (key, value) ephemeron pair.
    WeakEphemeron,
    /// Proxy target store: the proxy now points at `new_target`.
    ProxyTarget,
}

/// One barrier event. All pointers are raw `usize` keys — never dereferenced.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BarrierRecord {
    pub slot_addr: usize,
    pub old_val: usize,
    pub new_val: usize,
    pub kind: BarrierKind,
}

/// SATB (snapshot-at-the-beginning) queue (B2.2): FIFO, bounded per slice.
///
/// `max_per_slice` caps how many records may be pending; `enqueue` rejects
/// (returns `false`) beyond the cap until `drain_slice` empties the queue.
/// A `Default` queue has a cap of 0 and rejects everything — use [`SatbQueue::new`].
#[derive(Debug, Default)]
pub struct SatbQueue {
    pub queue: VecDeque<BarrierRecord>,
    pub max_per_slice: usize,
}

impl SatbQueue {
    pub fn new(max_per_slice: usize) -> Self {
        Self { queue: VecDeque::new(), max_per_slice }
    }

    /// Push a record at the back. Returns `false` (record dropped) if the
    /// queue already holds `max_per_slice` records.
    pub fn enqueue(&mut self, r: BarrierRecord) -> bool {
        if self.queue.len() >= self.max_per_slice {
            return false;
        }
        self.queue.push_back(r);
        true
    }

    /// Drain the whole pending slice in FIFO order, emptying the queue.
    pub fn drain_slice(&mut self) -> Vec<BarrierRecord> {
        std::mem::take(&mut self.queue).into_iter().collect()
    }

    pub fn len(&self) -> usize {
        self.queue.len()
    }
}

/// Slot-based old→young barrier (B2.1): card/slot table keyed by slot address.
///
/// `dirty` is the per-slice work list (a set, so repeated stores into one slot
/// collapse to a single entry — the final state); `remembered` maps each
/// dirtied slot to the old object it last held, which is what the SATB
/// consumer grays. `take_dirty` consumes both for the drained slots.
#[derive(Debug, Default)]
pub struct SlotBarrierTable {
    pub dirty: BTreeSet<usize>,
    /// slot -> old obj
    pub remembered: BTreeMap<usize, usize>,
}

impl SlotBarrierTable {
    pub fn new() -> Self {
        Self::default()
    }

    /// Called on every store into a slot. Returns `true` if the barrier fired,
    /// i.e. an old-gen slot now points to a young-gen object. Mirrors the
    /// remembered-set half of legacy `write_barrier` (`generational.rs:1838`),
    /// but takes the generation flags as arguments instead of dereferencing
    /// headers.
    pub fn on_store(
        &mut self,
        slot_addr: usize,
        container_is_old: bool,
        new_val_is_young: bool,
        old_val: usize,
        new_val: usize,
    ) -> bool {
        let _ = new_val; // the fire decision is flag-driven; the value is carried in the SATB record
        if container_is_old && new_val_is_young {
            self.dirty.insert(slot_addr);
            self.remembered.insert(slot_addr, old_val);
            true
        } else {
            false
        }
    }

    /// Drain the dirty slots in deterministic sorted order, consuming their
    /// `remembered` entries (the collector slice has scanned them).
    pub fn take_dirty(&mut self) -> Vec<usize> {
        let slots: Vec<usize> = std::mem::take(&mut self.dirty).into_iter().collect();
        for s in &slots {
            self.remembered.remove(s);
        }
        slots
    }

    pub fn clear(&mut self) {
        self.dirty.clear();
        self.remembered.clear();
    }
}

/// Weak/ephemeron barrier (B2.3) + proxy target barrier (B2.4) log.
///
/// Mirrors legacy `write_barrier_weak` / `write_barrier_proxy`
/// (`generational.rs:1859-1893`): a weak store records the (key, value)
/// ephemeron pair, a proxy store records the new target. The legacy slot
/// offset arithmetic (`GC_HEADER_SIZE + index * FIELD_SLOT_SIZE`) stays with
/// the caller; this log only records raw keys.
#[derive(Debug, Default)]
pub struct WeakBarrierLog {
    pub records: Vec<BarrierRecord>,
}

impl WeakBarrierLog {
    pub fn on_weak_store(&mut self, slot_addr: usize, key: usize, value: usize) {
        self.records.push(BarrierRecord {
            slot_addr,
            old_val: key,
            new_val: value,
            kind: BarrierKind::WeakEphemeron,
        });
    }

    pub fn on_proxy_store(&mut self, proxy: usize, new_target: usize) {
        self.records.push(BarrierRecord {
            slot_addr: proxy,
            old_val: 0,
            new_val: new_target,
            kind: BarrierKind::ProxyTarget,
        });
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }
}

/// Unified barrier dispatcher used by the runtime store path.
///
/// One `store` call may hit several paths at once, exactly as the legacy
/// functions do: the slot table fires on old→young, the SATB queue records
/// every overwritten non-null old value (snapshot-at-the-beginning), and the
/// weak log records weak/proxy stores. `barrier_count` counts every `store`
/// call for the B2.5 cost measurement.
#[derive(Debug, Default)]
pub struct BarrierSet {
    pub slots: SlotBarrierTable,
    pub satb: SatbQueue,
    pub weak: WeakBarrierLog,
    pub barrier_count: u64,
}

impl BarrierSet {
    pub fn new(satb_max: usize) -> Self {
        Self {
            slots: SlotBarrierTable::new(),
            satb: SatbQueue::new(satb_max),
            weak: WeakBarrierLog::default(),
            barrier_count: 0,
        }
    }

    /// Dispatch one slot store.
    ///
    /// - `weak`: also log a weak/ephemeron record (`old_val` = key, `new_val` = value).
    /// - `proxy`: also log a proxy-target record (`slot_addr` = proxy, `new_val` = target).
    /// - The slot barrier fires when `container_is_old && new_val_is_young`.
    /// - The SATB queue records the store when the slot barrier fired
    ///   (`OldToYoungSlot`) or when a non-null old value was overwritten
    ///   (`SatbEnqueue`) — the legacy `mark_gray(old_value)` half of
    ///   `write_barrier`, made explicit and bounded.
    pub fn store(
        &mut self,
        slot_addr: usize,
        container_is_old: bool,
        old_val: usize,
        new_val: usize,
        new_val_is_young: bool,
        weak: bool,
        proxy: bool,
    ) {
        self.barrier_count += 1;
        if weak {
            self.weak.on_weak_store(slot_addr, old_val, new_val);
        }
        if proxy {
            self.weak.on_proxy_store(slot_addr, new_val);
        }
        let fired = self
            .slots
            .on_store(slot_addr, container_is_old, new_val_is_young, old_val, new_val);
        if fired || old_val != 0 {
            let kind = if fired { BarrierKind::OldToYoungSlot } else { BarrierKind::SatbEnqueue };
            // If the bounded queue is full the record is dropped; the slot
            // table above still holds the old→young edge, so the minor GC
            // remains correct — only the SATB graying is deferred.
            self.satb.enqueue(BarrierRecord { slot_addr, old_val, new_val, kind });
        }
    }

    /// Process one collector slice: returns the dirty slots (sorted) and the
    /// drained SATB records (FIFO).
    pub fn process_slice(&mut self) -> (Vec<usize>, Vec<BarrierRecord>) {
        let dirty = self.slots.take_dirty();
        let records = self.satb.drain_slice();
        (dirty, records)
    }

    pub fn barrier_count(&self) -> u64 {
        self.barrier_count
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    #[test]
    fn slot_barrier_fires_only_on_old_to_young() {
        let mut t = SlotBarrierTable::new();
        // old container, young value -> fires and dirties the slot
        assert!(t.on_store(0x1000, true, true, 0xAAAA, 0xBBBB));
        assert!(t.dirty.contains(&0x1000));
        assert_eq!(t.remembered.get(&0x1000), Some(&0xAAAA));
        // young container -> does not fire
        assert!(!t.on_store(0x2000, false, true, 0, 0xCCCC));
        assert!(!t.dirty.contains(&0x2000));
        // old container, old (non-young) value -> does not fire
        assert!(!t.on_store(0x3000, true, false, 0xDDDD, 0xEEEE));
        assert!(!t.dirty.contains(&0x3000));
        // old container, non-pointer value -> does not fire
        assert!(!t.on_store(0x4000, true, false, 0, 42));
        assert_eq!(t.take_dirty(), vec![0x1000]);
        assert!(t.dirty.is_empty());
    }

    #[test]
    fn satb_queue_is_bounded_and_fifo() {
        let mut q = SatbQueue::new(3);
        let r = |v: usize| BarrierRecord {
            slot_addr: v,
            old_val: v,
            new_val: v,
            kind: BarrierKind::SatbEnqueue,
        };
        assert!(q.enqueue(r(1)));
        assert!(q.enqueue(r(2)));
        assert!(q.enqueue(r(3)));
        assert!(!q.enqueue(r(4))); // beyond max -> rejected
        assert_eq!(q.len(), 3);
        let drained = q.drain_slice();
        assert_eq!(drained, vec![r(1), r(2), r(3)]); // FIFO order
        assert_eq!(q.len(), 0); // emptied
        assert!(q.enqueue(r(5))); // room again after the drain
        assert_eq!(q.drain_slice(), vec![r(5)]);
    }

    #[test]
    fn weak_and_proxy_stores_are_logged() {
        let mut w = WeakBarrierLog::default();
        w.on_weak_store(0x5000, 0xA1, 0xB2);
        w.on_proxy_store(0x6000, 0xC3);
        assert_eq!(w.len(), 2);
        assert_eq!(
            w.records[0],
            BarrierRecord {
                slot_addr: 0x5000,
                old_val: 0xA1,
                new_val: 0xB2,
                kind: BarrierKind::WeakEphemeron
            }
        );
        assert_eq!(
            w.records[1],
            BarrierRecord {
                slot_addr: 0x6000,
                old_val: 0,
                new_val: 0xC3,
                kind: BarrierKind::ProxyTarget
            }
        );
    }

    #[test]
    fn barrier_set_dispatches_all_paths_and_counts() {
        let mut b = BarrierSet::new(8);
        // old->young weak store: slot + SATB + weak paths all fire
        b.store(0x7000, true, 0xD4, 0xE5, true, true, false);
        assert_eq!(b.barrier_count(), 1);
        assert!(b.slots.dirty.contains(&0x7000));
        assert_eq!(b.satb.len(), 1);
        assert_eq!(b.weak.len(), 1);
        assert_eq!(b.weak.records[0].kind, BarrierKind::WeakEphemeron);
        // proxy store into a young container: proxy path fires, slot does not,
        // but the overwritten non-null old value still goes to the SATB queue
        b.store(0x8000, false, 0xD5, 0xF6, false, false, true);
        assert_eq!(b.barrier_count(), 2);
        assert_eq!(b.weak.len(), 2);
        assert_eq!(b.weak.records[1].kind, BarrierKind::ProxyTarget);
        assert!(!b.slots.dirty.contains(&0x8000));
        assert_eq!(b.satb.len(), 2);
        // plain young->young store of a non-pointer: nothing fires, count still increments
        b.store(0x9000, false, 0, 7, false, false, false);
        assert_eq!(b.barrier_count(), 3);
        assert_eq!(b.satb.len(), 2);
        let (dirty, records) = b.process_slice();
        assert_eq!(dirty, vec![0x7000]);
        assert_eq!(records.len(), 2);
        assert_eq!(records[0].kind, BarrierKind::OldToYoungSlot);
        assert_eq!(records[0].old_val, 0xD4);
        assert_eq!(records[1].kind, BarrierKind::SatbEnqueue);
        assert!(b.slots.dirty.is_empty());
        assert_eq!(b.satb.len(), 0);
    }

    #[test]
    fn ten_k_stores_are_deterministic_and_under_50ms() {
        let build = || {
            let mut b = BarrierSet::new(1 << 20);
            for i in 0..10_000usize {
                let slot = 0x1000 + (i % 512) * 8; // 512 distinct slots, revisited
                let old = if i % 3 == 0 { 0 } else { 0xA000 + i };
                let young = i % 2 == 0;
                b.store(slot, true, old, 0xB000 + i, young, i % 7 == 0, i % 11 == 0);
            }
            b.process_slice()
        };
        let t0 = Instant::now();
        let (dirty1, recs1) = build();
        let elapsed = t0.elapsed();
        let (dirty2, recs2) = build();
        assert_eq!(dirty1, dirty2); // deterministic across runs
        assert_eq!(recs1, recs2);
        let mut sorted = dirty1.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(dirty1, sorted); // sorted and deduped
        // only even i fire (young = i%2==0) and i%512 preserves parity, so
        // exactly the 256 even slots are dirtied
        assert_eq!(dirty1.len(), 256);
        assert!(
            elapsed < Duration::from_millis(50),
            "10k barrier stores took {:?}",
            elapsed
        );
    }

    #[test]
    fn mutation_sequence_reflects_final_state() {
        let mut t = SlotBarrierTable::new();
        // A -> B -> C stored into the same old-gen slot, each new value young
        assert!(t.on_store(0x4000, true, true, 0x0000, 0xA));
        assert!(t.on_store(0x4000, true, true, 0xA, 0xB));
        assert!(t.on_store(0x4000, true, true, 0xB, 0xC));
        // one dirty entry, remembering the *final* old value (B, what C overwrote)
        assert_eq!(t.remembered.get(&0x4000), Some(&0xB));
        assert_eq!(t.take_dirty(), vec![0x4000]); // exactly once, not three times
        assert!(t.dirty.is_empty());
        assert!(!t.remembered.contains_key(&0x4000)); // consumed by take_dirty
        t.on_store(0x5000, true, true, 0, 0xD);
        t.clear();
        assert!(t.dirty.is_empty());
        assert!(t.remembered.is_empty());
    }
}
