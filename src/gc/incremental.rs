//! GC incremental/concurrent marking & nursery policy — Phase B6/B8/B9.
//!
//! This module is the *policy/scheduler* layer over the collector in
//! `generational.rs`. It works only on raw object keys (`usize`) and budget
//! counters — it never dereferences a pointer, so it cannot SIGSEGV and is
//! safe to unit-test. `generational.rs` owns the heap, the mark bits and the
//! write barriers; this module decides *how much* marking one slice does,
//! *when* the SATB queue is drained, *when* the nursery collects, and how a
//! background marker thread coordinates with a running mutator.
//!
//! Relationship to the legacy incremental marker in `generational.rs`
//! (`Marker`/`mark_slice`/`major_step`, lines ~225–293 and ~1216–1328):
//! the legacy marker budgets a slice in **bytes of object data scanned**,
//! sized from a measured scan rate (`Pause = increment / scan_rate`,
//! `Marker::increment`), and it is driven from the allocation path
//! (`pump_marker`). This module budgets in **objects per slice**
//! (`slice_budget`), which is the bound a pause target is actually expressed
//! against at this layer, and it adds the two things the legacy path does
//! not have: a deterministic dedup set (`scanned`, a `BTreeSet` — the legacy
//! mark stack can push the same object twice and relies on the header's
//! gray/marked bits to collapse it), and an explicit SATB drain point plus
//! a background-marker coordination state machine (B9). The legacy
//! `finish_major_cycle` is one stop-the-world drain; `ConcurrentMarker::
//! finish_cycle` is the incremental analogue that *rejects* the cycle end
//! while work remains, so a background marker can never be declared done
//! with unscanned mutation outstanding.
//!
//! B6: [`NurseryPolicy`] — nursery sizing and the minor-collection trigger.
//! B8: [`IncrementalMarker`] — sliced marking with a per-slice object budget
//!     (the pause bound) and deterministic dedup.
//! B9: [`ConcurrentMarker`] — background marker design: the marker thread
//!     runs `background_slice` while mutators run; coordination is via the
//!     `coord` flag plus the SATB queue, and `finish_cycle` is the acceptance
//!     hook that fails if any mutation was left unscanned.

use crate::gc::barriers::{BarrierRecord, SatbQueue};
use std::collections::{BTreeSet, VecDeque};

/// Mark work unit (B8): a batch of objects to scan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MarkWork {
    pub obj: usize,
    pub budget: usize,
}

/// Incremental marker state machine (B8): slices with a work budget per slice
/// (B8 pause bound).
///
/// All keys are raw `usize` object ids — never dereferenced. `scanned` is a
/// `BTreeSet`, so both the dedup and the iteration order are deterministic:
/// two runs over the same graph produce the same scanned set.
#[derive(Debug)]
pub struct IncrementalMarker {
    pub worklist: VecDeque<usize>,
    pub satb: SatbQueue,
    pub slice_budget: usize, // objects per slice
    pub slices_done: u64,
    pub marking: bool,
    /// Deterministic dedup: every object scanned so far.
    pub scanned: BTreeSet<usize>,
    /// Objects currently on the worklist (gray), so a neighbor reached twice
    /// is enqueued once.
    grayed: BTreeSet<usize>,
}

impl IncrementalMarker {
    pub fn new(slice_budget: usize, satb_max: usize) -> Self {
        Self {
            worklist: VecDeque::new(),
            satb: SatbQueue::new(satb_max),
            slice_budget,
            slices_done: 0,
            marking: false,
            scanned: BTreeSet::new(),
            grayed: BTreeSet::new(),
        }
    }

    /// Begin a cycle: snapshot the roots onto the worklist. Any SATB records
    /// already queued belong to the snapshot-at-the-beginning, so they are
    /// grayed now rather than dropped.
    pub fn start_cycle(&mut self, roots: &[usize]) {
        self.marking = true;
        self.worklist.clear();
        self.grayed.clear();
        self.scanned.clear();
        self.slices_done = 0;
        for r in self.satb.drain_slice() {
            self.push_gray(r.old_val);
        }
        for &r in roots {
            self.push_gray(r);
        }
    }

    /// Enqueue `obj` unless it is null, already scanned, or already gray.
    fn push_gray(&mut self, obj: usize) {
        if obj == 0 || self.scanned.contains(&obj) {
            return;
        }
        if self.grayed.insert(obj) {
            self.worklist.push_back(obj);
        }
    }

    /// One slice: scan up to `slice_budget` objects. Returns the number of
    /// objects actually scanned this slice (≤ `slice_budget`). (B8)
    ///
    /// The SATB queue is drained first: a mutator store that landed during
    /// marking named an overwritten old value, and snapshot-at-the-beginning
    /// requires that value to be grayed before the cycle can end.
    pub fn mark_slice(&mut self, neighbors: &dyn Fn(usize) -> Vec<usize>) -> usize {
        if !self.marking {
            return 0;
        }
        for r in self.satb.drain_slice() {
            self.push_gray(r.old_val);
        }
        let mut scanned_now = 0usize;
        while scanned_now < self.slice_budget {
            let work = match self.worklist.pop_front() {
                Some(obj) => MarkWork { obj, budget: self.slice_budget - scanned_now },
                None => break,
            };
            if !self.scanned.insert(work.obj) {
                continue; // dedup: already scanned in an earlier slice
            }
            for n in neighbors(work.obj) {
                self.push_gray(n);
            }
            scanned_now += 1;
        }
        self.slices_done += 1;
        scanned_now
    }

    /// True when the cycle needs no more slices: not marking, or the
    /// worklist is empty and the SATB queue has been drained.
    pub fn is_done(&self) -> bool {
        !self.marking || (self.worklist.is_empty() && self.satb.len() == 0)
    }

    /// End the cycle: stop marking, drop pending work, drain the SATB queue.
    /// `scanned` is kept so the caller can inspect what the cycle covered.
    pub fn finish(&mut self) {
        self.marking = false;
        self.worklist.clear();
        self.grayed.clear();
        let _ = self.satb.drain_slice();
    }
}

/// Concurrent/background marker coordination state (B9): the marker thread
/// runs `mark_slice` while mutators run; coordination is via this flag plus
/// the SATB queue.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MarkerCoord {
    /// No background marking; the mutator owns the collector.
    MutatorStopped,
    /// The background thread is inside a slice.
    BackgroundRunning,
    /// Cycle end: the SATB queue is being drained and verified.
    SatbDrain,
}

/// Concurrent/background marker design (B9).
#[derive(Debug)]
pub struct ConcurrentMarker {
    pub inner: IncrementalMarker,
    pub coord: MarkerCoord,
    /// Bytes allocated by mutators while background marking was running.
    pub background_allocated: u64,
}

impl ConcurrentMarker {
    pub fn new(slice_budget: usize, satb_max: usize) -> Self {
        Self {
            inner: IncrementalMarker::new(slice_budget, satb_max),
            coord: MarkerCoord::MutatorStopped,
            background_allocated: 0,
        }
    }

    /// Called from the background thread each slice.
    pub fn background_slice(&mut self, neighbors: &dyn Fn(usize) -> Vec<usize>) -> usize {
        self.coord = MarkerCoord::BackgroundRunning;
        self.inner.mark_slice(neighbors)
    }

    /// Mutator allocation accounting during background marking.
    pub fn account_alloc(&mut self, bytes: u64) {
        self.background_allocated = self.background_allocated.saturating_add(bytes);
    }

    /// At cycle end: drain the SATB queue and verify no unscanned mutation
    /// remains (B9 acceptance hook). Returns `Err` while any mark work or
    /// any SATB record naming an unscanned object is outstanding.
    pub fn finish_cycle(&mut self) -> Result<(), &'static str> {
        self.coord = MarkerCoord::SatbDrain;
        let pending: Vec<BarrierRecord> = self.inner.satb.drain_slice();
        for r in &pending {
            if r.old_val != 0 && !self.inner.scanned.contains(&r.old_val) {
                return Err("satb record names an unscanned object");
            }
        }
        if !self.inner.worklist.is_empty() {
            return Err("mark worklist not drained");
        }
        self.inner.finish();
        self.coord = MarkerCoord::MutatorStopped;
        Ok(())
    }
}

/// Nursery policy (B6): sizing + when to trigger a minor collection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NurseryPolicy {
    pub size: usize,
    /// Minor collection triggers once `used` reaches this many bytes.
    pub trigger_used: usize,
    /// Pause bound for one minor collection, in microseconds.
    pub max_pause_us: u64,
}

impl NurseryPolicy {
    /// Trigger at 80% used. The default nursery is 16 MB
    /// (`GcConfig::nursery_size`), so the default trigger is 12.8 MB.
    pub fn new(size: usize) -> Self {
        let trigger = ((size as u128 * 4) / 5) as usize;
        Self { size, trigger_used: trigger, max_pause_us: 250 }
    }

    /// True when the nursery is full enough to collect.
    pub fn should_collect(&self, used: usize) -> bool {
        used >= self.trigger_used
    }

    /// True when an object of `obj_size` bytes still fits in the nursery at
    /// the current `used` level (boundary inclusive: exactly full fits).
    pub fn fits(&self, obj_size: usize, used: usize) -> bool {
        match self.size.checked_sub(used) {
            Some(free) => obj_size <= free,
            None => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    /// Chain graph over ids 1..=n: node i points at i+1. Deterministic, no
    /// branching. (Id 0 is the null/non-pointer sentinel, so graphs are 1-based.)
    fn chain(n: usize) -> impl Fn(usize) -> Vec<usize> {
        move |i| if i < n { vec![i + 1] } else { vec![] }
    }

    #[test]
    fn incremental_slices_are_bounded_and_complete() {
        const N: usize = 1000;
        let mut m = IncrementalMarker::new(10, 1 << 20);
        m.start_cycle(&[1]);
        assert!(m.marking);
        let mut total = 0usize;
        let mut slices = 0usize;
        while !m.is_done() {
            let scanned = m.mark_slice(&chain(N));
            assert!(scanned <= 10, "slice scanned {scanned} > budget 10");
            total += scanned;
            slices += 1;
            assert!(slices < 10_000, "marking did not terminate");
        }
        assert_eq!(total, N, "every reachable object scanned exactly once");
        assert_eq!(m.scanned.len(), N);
        assert_eq!(m.slices_done, slices as u64);
        assert!(m.worklist.is_empty());
        m.finish();
        assert!(!m.marking);
    }

    #[test]
    fn satb_store_during_marking_is_drained() {
        const N: usize = 100;
        let mut m = IncrementalMarker::new(10, 1 << 20);
        m.start_cycle(&[1]);
        // Mutator store during marking: the overwritten old value goes to SATB.
        let rec = BarrierRecord {
            slot_addr: 0x9000,
            old_val: 500, // an object outside the root chain
            new_val: 1,
            kind: crate::gc::barriers::BarrierKind::SatbEnqueue,
        };
        assert!(m.satb.enqueue(rec));
        assert_eq!(m.satb.len(), 1);
        // The next slice drains the SATB queue first and grays the old value.
        let _ = m.mark_slice(&chain(N));
        assert_eq!(m.satb.len(), 0, "slice drains the SATB queue");
        assert!(m.scanned.contains(&500), "SATB old value was scanned");
        // Run to completion, then finish drains anything left.
        while !m.is_done() {
            m.mark_slice(&chain(N));
        }
        m.finish();
        assert_eq!(m.satb.len(), 0);
    }

    #[test]
    fn concurrent_marker_accounts_and_verifies() {
        const N: usize = 500;
        let mut c = ConcurrentMarker::new(25, 1 << 20);
        c.inner.start_cycle(&[1]);
        assert_eq!(c.coord, MarkerCoord::MutatorStopped);
        // Background slices progress while the mutator allocates.
        let mut scanned_total = 0usize;
        while !c.inner.is_done() {
            scanned_total += c.background_slice(&chain(N));
            c.account_alloc(64);
            assert_eq!(c.coord, MarkerCoord::BackgroundRunning);
        }
        assert_eq!(scanned_total, N);
        assert_eq!(c.background_allocated, 64 * (N / 25) as u64);
        // Cycle end with everything drained: accepted.
        assert!(c.finish_cycle().is_ok());
        assert_eq!(c.coord, MarkerCoord::MutatorStopped);
        // Cycle end with work still pending: rejected (B9 acceptance hook).
        let mut c2 = ConcurrentMarker::new(25, 1 << 20);
        c2.inner.start_cycle(&[1, 2, 3]);
        assert_eq!(c2.finish_cycle(), Err("mark worklist not drained"));
        // A SATB record naming an unscanned object is also rejected.
        let mut c3 = ConcurrentMarker::new(25, 1 << 20);
        c3.inner.start_cycle(&[1]);
        while !c3.inner.is_done() {
            c3.background_slice(&chain(N));
        }
        let rec = BarrierRecord {
            slot_addr: 0xA000,
            old_val: 424242,
            new_val: 0,
            kind: crate::gc::barriers::BarrierKind::SatbEnqueue,
        };
        assert!(c3.inner.satb.enqueue(rec));
        assert_eq!(c3.finish_cycle(), Err("satb record names an unscanned object"));
    }

    #[test]
    fn nursery_policy_trigger_and_fits() {
        // 80% trigger, boundary inclusive on both sides.
        let p = NurseryPolicy::new(1000);
        assert_eq!(p.trigger_used, 800);
        assert!(!p.should_collect(799));
        assert!(p.should_collect(800));
        assert!(p.should_collect(1000));
        // fits(): exactly full fits, one byte over does not.
        assert!(p.fits(200, 800));
        assert!(p.fits(201, 799));
        assert!(!p.fits(201, 800));
        assert!(!p.fits(1, 1000));
        assert!(p.fits(0, 1000));
        // Default 16 MB nursery (GcConfig::default().nursery_size) → 12.8 MB trigger.
        let d = NurseryPolicy::new(16 * 1024 * 1024);
        assert_eq!(d.trigger_used, 16 * 1024 * 1024 * 4 / 5);
        assert_eq!(d.trigger_used, 13_421_772); // 12.8 MB
        assert!(d.should_collect(13_421_772));
        assert!(!d.should_collect(13_421_771));
    }

    #[test]
    fn pause_bound_smoke_100_slices_under_100ms() {
        const N: usize = 10_000;
        let mut m = IncrementalMarker::new(100, 1 << 20);
        m.start_cycle(&[1]);
        let t0 = Instant::now();
        let mut slices = 0usize;
        while !m.is_done() {
            let s = m.mark_slice(&chain(N));
            assert!(s <= 100);
            slices += 1;
            assert!(slices <= 100, "10k objects at budget 100 need exactly 100 slices");
        }
        let elapsed = t0.elapsed();
        assert_eq!(slices, 100);
        assert_eq!(m.scanned.len(), N);
        assert!(
            elapsed < Duration::from_millis(100),
            "100 slices of budget 100 took {elapsed:?}"
        );
    }

    #[test]
    fn marking_is_deterministic_across_runs() {
        const N: usize = 1000;
        let run = || {
            let mut m = IncrementalMarker::new(10, 1 << 20);
            m.start_cycle(&[1]);
            let mut per_slice = Vec::new();
            while !m.is_done() {
                per_slice.push(m.mark_slice(&chain(N)));
            }
            (m.scanned.clone(), per_slice, m.slices_done)
        };
        let (s1, p1, d1) = run();
        let (s2, p2, d2) = run();
        assert_eq!(s1, s2, "same scanned set on both runs");
        assert_eq!(p1, p2, "same per-slice counts on both runs");
        assert_eq!(d1, d2);
        assert_eq!(s1.len(), N);
    }
}
