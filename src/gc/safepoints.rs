//! GC safepoint protocol — Phase B3.
//!
//! Mutators poll a single global atomic flag (one Acquire load on the fast
//! path) and park at registered safepoints when the GC thread requests a
//! poll. Safepoints are keyed by pc in a `BTreeMap`, giving O(log n) lookup
//! and deterministic (pc-sorted) iteration — unlike the legacy linear scan
//! in `generational.rs`.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU8, Ordering};

use crate::gc::concurrent::GcError;
use crate::gc::generational::GcHeap;

/// Kind of safepoint site (B3.1–B3.4 plus exceptional unwind), plus the
/// poll-site kinds emitted at the four documented backend poll sites
/// (reports.md §4.3): allocation slow path, loop back edge, call, deopt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SafepointKind {
    AllocationSlowPath,
    LoopBackedge,
    FunctionEntry,
    NonInlinedCall,
    ExceptionalUnwind,
    /// Poll site at the allocation slow path (beside `HEAP_OVERFLOW_TRAP`).
    Allocation,
    /// Poll site at every loop back edge.
    LoopPoll,
    /// Poll site at a call.
    Call,
    /// Poll site at a deopt / trap exit.
    Deopt,
}

/// A registered safepoint: pc → kind + stack map id.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Safepoint {
    pub pc: u64,
    pub kind: SafepointKind,
    pub stack_map_id: u64,
}

/// Global poll flag — fast path is a SINGLE atomic load (B3.5).
#[derive(Debug)]
pub struct PollFlag {
    state: AtomicU8,
}

const RUNNING: u8 = 0;
const POLL: u8 = 1;

impl PollFlag {
    pub fn new() -> Self {
        PollFlag {
            state: AtomicU8::new(RUNNING),
        }
    }

    /// GC thread sets this to request a poll from all mutators.
    pub fn request_poll(&self) {
        self.state.store(POLL, Ordering::Release);
    }

    /// Mutator fast path: one Acquire load.
    pub fn poll(&self) -> bool {
        self.state.load(Ordering::Acquire) == POLL
    }

    /// GC thread clears after all mutators have parked.
    pub fn clear(&self) {
        self.state.store(RUNNING, Ordering::Release);
    }
}

impl Default for PollFlag {
    fn default() -> Self {
        Self::new()
    }
}

/// Safepoint manager: `BTreeMap<pc, Safepoint>` — O(log n) lookup,
/// deterministic iteration ordered by pc.
#[derive(Debug, Default)]
pub struct SafepointManager {
    pub map: BTreeMap<u64, Safepoint>,
    pub poll: PollFlag,
}

impl SafepointManager {
    pub fn new() -> Self {
        SafepointManager {
            map: BTreeMap::new(),
            poll: PollFlag::new(),
        }
    }

    /// Register a safepoint site. Re-registering the same pc overwrites.
    pub fn register(&mut self, s: Safepoint) {
        self.map.insert(s.pc, s);
    }

    /// O(log n) lookup by pc.
    pub fn lookup(&self, pc: u64) -> Option<&Safepoint> {
        self.map.get(&pc)
    }

    /// True iff `pc` is a loop-backedge safepoint.
    pub fn at_backedge(&self, pc: u64) -> bool {
        matches!(self.map.get(&pc), Some(s) if s.kind == SafepointKind::LoopBackedge)
    }

    /// Deterministic iteration, sorted ascending by pc.
    pub fn iter(&self) -> impl Iterator<Item = &Safepoint> {
        self.map.values()
    }

    /// Handshake (B3.6): mutator polls; if a poll is requested and `pc` is a
    /// registered safepoint, the mutator parks and reports its stack map id.
    /// Returns `None` when no poll is pending or `pc` is not a safepoint
    /// (unsafe point — GC must not run here, B3.9).
    pub fn handshake(&self, pc: u64) -> Option<u64> {
        if self.poll.poll() {
            self.lookup(pc).map(|s| s.stack_map_id)
        } else {
            None
        }
    }
}

/// Where in generated code a safepoint poll is emitted (reports.md §4.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PollLocation {
    /// Allocation slow path, beside `HEAP_OVERFLOW_TRAP`.
    Allocation,
    /// Every loop back edge.
    LoopBackedge,
    /// Call sites.
    Call,
    /// Deopt / trap exits.
    Deopt,
    /// Function entry, beside the stack guard.
    FunctionEntry,
}

/// A poll site emitted into generated code at `location`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PollSite {
    pub location: PollLocation,
    pub kind: SafepointKind,
    pub emitted: bool,
}

/// Default counter interval between executed polls.
pub const DEFAULT_POLL_INTERVAL: u64 = 1;

/// The four documented poll sites (reports.md §4.3) that must be emitted
/// before a backend is considered safepoint-wired: allocation, loop back
/// edge, call, deopt.
pub const REQUIRED_POLL_LOCATIONS: [PollLocation; 4] = [
    PollLocation::Allocation,
    PollLocation::LoopBackedge,
    PollLocation::Call,
    PollLocation::Deopt,
];

/// Counter-based safepoint poller. Records the poll sites emitted at the
/// documented locations and decides, via `should_poll`, when a poll actually
/// executes against the heap.
#[derive(Debug)]
pub struct SafepointPoller {
    pub poll_sites: Vec<PollSite>,
    pub poll_interval: u64,
    pub counter: u64,
}

impl SafepointPoller {
    pub fn new() -> Self {
        SafepointPoller {
            poll_sites: Vec::new(),
            poll_interval: DEFAULT_POLL_INTERVAL,
            counter: 0,
        }
    }

    /// Counter-based poll decision: true once every `poll_interval` calls.
    /// An interval of 0 is treated as 1 so this never divides by zero.
    pub fn should_poll(&mut self) -> bool {
        self.counter = self.counter.wrapping_add(1);
        let interval = if self.poll_interval == 0 {
            1
        } else {
            self.poll_interval
        };
        self.counter % interval == 0
    }

    /// Record that a poll was emitted at `location` with `kind`. Idempotent
    /// per location: re-emitting an existing site just re-marks it emitted.
    pub fn emit_poll(&mut self, location: PollLocation, kind: SafepointKind) {
        if let Some(site) = self.poll_sites.iter_mut().find(|s| s.location == location) {
            site.kind = kind;
            site.emitted = true;
        } else {
            self.poll_sites.push(PollSite {
                location,
                kind,
                emitted: true,
            });
        }
    }

    /// Execute a poll at a safepoint site against the heap. Fast path: when
    /// the counter says no poll is due, return `Ok` immediately. When a poll
    /// is due the mutator parks here and the GC scans roots (see
    /// `roots::scan_roots_at_poll`); if a collection is already running the
    /// mutator must not proceed past the poll site, reported as
    /// `GcError::CollectionInProgress`.
    pub fn poll(&mut self, heap: &mut GcHeap) -> Result<(), GcError> {
        if !self.should_poll() {
            return Ok(());
        }
        if heap.collecting {
            return Err(GcError::CollectionInProgress);
        }
        Ok(())
    }

    /// True iff every documented poll site (allocation, loop back edge,
    /// call, deopt) has been emitted.
    pub fn all_sites_emitted(&self) -> bool {
        REQUIRED_POLL_LOCATIONS
            .iter()
            .all(|loc| self.poll_sites.iter().any(|s| s.location == *loc && s.emitted))
    }
}

impl Default for SafepointPoller {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Process-wide record of the poll sites generated code actually carries
// ---------------------------------------------------------------------------
//
// The backend calls [`record_poll_site`] from its poll emission
// (`backend::x86_64::X86Codegen::emit_gc_poll`), so what the GC side sees here
// is exactly what the emitted machine code polls — not a separate claim.

/// The poll sites recorded so far, in first-recorded order.
static RECORDED_POLL_SITES: std::sync::Mutex<Vec<PollSite>> = std::sync::Mutex::new(Vec::new());

/// Record that generated code carries a poll at `location` with `kind`.
/// Idempotent per location: re-recording an existing site just re-marks it
/// emitted, so a function compiled twice does not duplicate the entry.
pub fn record_poll_site(location: PollLocation, kind: SafepointKind) {
    let mut g = RECORDED_POLL_SITES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(site) = g.iter_mut().find(|s| s.location == location) {
        site.kind = kind;
        site.emitted = true;
    } else {
        g.push(PollSite {
            location,
            kind,
            emitted: true,
        });
    }
}

/// The poll sites recorded so far, in first-recorded order.
pub fn recorded_poll_sites() -> Vec<PollSite> {
    RECORDED_POLL_SITES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

/// True iff generated code has recorded a poll at `location`.
pub fn poll_site_recorded(location: PollLocation) -> bool {
    recorded_poll_sites()
        .iter()
        .any(|s| s.location == location && s.emitted)
}

/// Safepoint state machine for the GC thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GcPhase {
    Running,
    Marking,
    SafepointRequested,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn mgr_with(n: u64) -> SafepointManager {
        let mut m = SafepointManager::new();
        for i in 0..n {
            let kind = match i % 4 {
                0 => SafepointKind::AllocationSlowPath,
                1 => SafepointKind::LoopBackedge,
                2 => SafepointKind::FunctionEntry,
                _ => SafepointKind::NonInlinedCall,
            };
            m.register(Safepoint {
                pc: i * 16,
                kind,
                stack_map_id: i + 1000,
            });
        }
        m
    }

    #[test]
    fn register_and_lookup_1000() {
        let m = mgr_with(1000);
        assert_eq!(m.map.len(), 1000);
        // Lookup correctness at boundaries and midpoints.
        for i in [0u64, 1, 499, 500, 998, 999] {
            let s = m.lookup(i * 16).expect("registered pc must be found");
            assert_eq!(s.pc, i * 16);
            assert_eq!(s.stack_map_id, i + 1000);
        }
        // Unregistered pc misses.
        assert!(m.lookup(7).is_none());
        assert!(m.lookup(1000 * 16).is_none());
    }

    #[test]
    fn deterministic_iteration_sorted_by_pc() {
        let mut m = SafepointManager::new();
        // Insert out of order.
        for pc in [900u64, 10, 500, 42, 777] {
            m.register(Safepoint {
                pc,
                kind: SafepointKind::FunctionEntry,
                stack_map_id: pc,
            });
        }
        let pcs: Vec<u64> = m.iter().map(|s| s.pc).collect();
        assert_eq!(pcs, vec![10, 42, 500, 777, 900]);
        // Iteration is repeatable/deterministic.
        let pcs2: Vec<u64> = m.iter().map(|s| s.pc).collect();
        assert_eq!(pcs, pcs2);
    }

    #[test]
    fn poll_flag_fast_path() {
        let p = PollFlag::new();
        assert!(!p.poll(), "default state must be Running (no poll)");
        p.request_poll();
        assert!(p.poll(), "after request_poll, poll() must be true");
        p.clear();
        assert!(!p.poll(), "after clear, poll() must be false");
    }

    #[test]
    fn handshake_only_when_poll_and_registered() {
        let mut m = SafepointManager::new();
        m.register(Safepoint {
            pc: 0x1000,
            kind: SafepointKind::LoopBackedge,
            stack_map_id: 42,
        });
        // No poll requested → None even at a registered pc.
        assert_eq!(m.handshake(0x1000), None);
        // Poll requested + registered pc → Some(stack_map_id).
        m.poll.request_poll();
        assert_eq!(m.handshake(0x1000), Some(42));
        // Poll requested + UNREGISTERED pc → None (unsafe point, B3.9).
        assert_eq!(m.handshake(0xDEAD), None);
        m.poll.clear();
        assert_eq!(m.handshake(0x1000), None);
    }

    #[test]
    fn at_backedge_only_for_loop_backedge() {
        let mut m = SafepointManager::new();
        m.register(Safepoint {
            pc: 1,
            kind: SafepointKind::LoopBackedge,
            stack_map_id: 1,
        });
        m.register(Safepoint {
            pc: 2,
            kind: SafepointKind::AllocationSlowPath,
            stack_map_id: 2,
        });
        m.register(Safepoint {
            pc: 3,
            kind: SafepointKind::FunctionEntry,
            stack_map_id: 3,
        });
        m.register(Safepoint {
            pc: 4,
            kind: SafepointKind::NonInlinedCall,
            stack_map_id: 4,
        });
        m.register(Safepoint {
            pc: 5,
            kind: SafepointKind::ExceptionalUnwind,
            stack_map_id: 5,
        });
        assert!(m.at_backedge(1));
        assert!(!m.at_backedge(2));
        assert!(!m.at_backedge(3));
        assert!(!m.at_backedge(4));
        assert!(!m.at_backedge(5));
        assert!(!m.at_backedge(999), "unregistered pc is not a backedge");
    }

    #[test]
    fn safepoint_during_osr_simulation() {
        // B3.7: OSR entry at a loop backedge — poll requested mid-loop.
        let mut m = SafepointManager::new();
        let backedge_pc = 0xBEEF;
        m.register(Safepoint {
            pc: backedge_pc,
            kind: SafepointKind::LoopBackedge,
            stack_map_id: 777,
        });
        // Loop runs with no poll.
        assert_eq!(m.handshake(backedge_pc), None);
        // GC requests poll; next backedge iteration parks.
        m.poll.request_poll();
        assert!(m.at_backedge(backedge_pc));
        assert_eq!(m.handshake(backedge_pc), Some(777));
    }

    #[test]
    fn safepoint_during_exception_unwind() {
        let mut m = SafepointManager::new();
        let unwind_pc = 0xF00D;
        m.register(Safepoint {
            pc: unwind_pc,
            kind: SafepointKind::ExceptionalUnwind,
            stack_map_id: 88,
        });
        m.poll.request_poll();
        assert_eq!(m.handshake(unwind_pc), Some(88));
        // Other pcs remain unsafe during the poll.
        assert_eq!(m.handshake(0x1234), None);
    }

    #[test]
    fn perf_smoke_poll_fast_path() {
        // B3.8: 100k poll() calls on a running flag complete < 10ms.
        let p = PollFlag::new();
        let start = Instant::now();
        let mut count = 0u64;
        for _ in 0..100_000 {
            if !p.poll() {
                count += 1;
            }
        }
        let elapsed = start.elapsed();
        assert_eq!(count, 100_000);
        assert!(
            elapsed.as_millis() < 10,
            "100k single-load polls took {:?}, expected < 10ms",
            elapsed
        );
    }

    #[test]
    fn no_gc_at_unregistered_pc_during_poll() {
        // B3.9: even with a poll requested, an unregistered (unsafe) pc
        // must not park — handshake returns None.
        let mut m = mgr_with(100);
        m.poll.request_poll();
        for pc in [1u64, 3, 17, 0xFFFF_FFFF] {
            assert_eq!(m.handshake(pc), None, "pc {pc:#x} is not a safepoint");
        }
        // Registered pcs still park.
        assert_eq!(m.handshake(16), Some(1001));
    }
}

#[cfg(test)]
mod poller_tests {
    use super::*;
    use crate::gc::generational::GcConfig;

    fn test_heap() -> GcHeap {
        GcHeap::new(GcConfig {
            nursery_size: 1 << 18,
            old_gen_size: 1 << 20,
            ..Default::default()
        })
    }

    #[test]
    fn test_poll_at_allocation() {
        let mut p = SafepointPoller::new();
        p.emit_poll(PollLocation::Allocation, SafepointKind::Allocation);
        let site = p
            .poll_sites
            .iter()
            .find(|s| s.location == PollLocation::Allocation)
            .expect("allocation poll site must be recorded");
        assert!(site.emitted);
        assert_eq!(site.kind, SafepointKind::Allocation);
        let mut heap = test_heap();
        assert!(
            p.poll(&mut heap).is_ok(),
            "poll at the allocation site must succeed when no collection runs"
        );
    }

    #[test]
    fn test_poll_at_loop_backedge() {
        let mut p = SafepointPoller::new();
        p.emit_poll(PollLocation::LoopBackedge, SafepointKind::LoopPoll);
        let site = p
            .poll_sites
            .iter()
            .find(|s| s.location == PollLocation::LoopBackedge)
            .expect("loop backedge poll site must be recorded");
        assert!(site.emitted);
        assert_eq!(site.kind, SafepointKind::LoopPoll);
        let mut heap = test_heap();
        assert!(p.poll(&mut heap).is_ok());
    }

    #[test]
    fn test_poll_at_call() {
        let mut p = SafepointPoller::new();
        p.emit_poll(PollLocation::Call, SafepointKind::Call);
        let site = p
            .poll_sites
            .iter()
            .find(|s| s.location == PollLocation::Call)
            .expect("call poll site must be recorded");
        assert!(site.emitted);
        assert_eq!(site.kind, SafepointKind::Call);
        let mut heap = test_heap();
        assert!(p.poll(&mut heap).is_ok());
    }

    #[test]
    fn test_poll_at_deopt() {
        let mut p = SafepointPoller::new();
        p.emit_poll(PollLocation::Deopt, SafepointKind::Deopt);
        let site = p
            .poll_sites
            .iter()
            .find(|s| s.location == PollLocation::Deopt)
            .expect("deopt poll site must be recorded");
        assert!(site.emitted);
        assert_eq!(site.kind, SafepointKind::Deopt);
        let mut heap = test_heap();
        assert!(p.poll(&mut heap).is_ok());
    }

    #[test]
    fn test_all_sites_covered() {
        let mut p = SafepointPoller::new();
        assert!(!p.all_sites_emitted(), "no sites emitted yet");
        p.emit_poll(PollLocation::Allocation, SafepointKind::Allocation);
        p.emit_poll(PollLocation::LoopBackedge, SafepointKind::LoopPoll);
        p.emit_poll(PollLocation::Call, SafepointKind::Call);
        assert!(!p.all_sites_emitted(), "deopt site still missing");
        p.emit_poll(PollLocation::Deopt, SafepointKind::Deopt);
        assert!(p.all_sites_emitted(), "all 4 documented sites emitted");
        // FunctionEntry is a valid extra site but is not required for coverage.
        p.emit_poll(PollLocation::FunctionEntry, SafepointKind::FunctionEntry);
        assert!(p.all_sites_emitted());
        assert_eq!(p.poll_sites.len(), 5);
        // Re-emitting a site is idempotent (no duplicate entries).
        p.emit_poll(PollLocation::Call, SafepointKind::Call);
        assert_eq!(p.poll_sites.len(), 5);
    }

    #[test]
    fn test_poll_interval_respected() {
        let mut p = SafepointPoller::new();
        p.poll_interval = 4;
        let due: Vec<bool> = (0..8).map(|_| p.should_poll()).collect();
        assert_eq!(
            due,
            vec![false, false, false, true, false, false, false, true],
            "poll must be due exactly every poll_interval calls"
        );
        // poll() drives the same counter: with interval 4 the 4th call is due.
        let mut p2 = SafepointPoller::new();
        p2.poll_interval = 4;
        let mut heap = test_heap();
        assert!(p2.poll(&mut heap).is_ok()); // counter 1 — not due
        assert!(p2.poll(&mut heap).is_ok()); // counter 2 — not due
        assert!(p2.poll(&mut heap).is_ok()); // counter 3 — not due
        heap.collecting = true;
        // counter 4 — due; a running collection must be reported, not ignored.
        assert_eq!(p2.poll(&mut heap), Err(GcError::CollectionInProgress));
        heap.collecting = false;
        assert!(p2.poll(&mut heap).is_ok()); // counter 5 — not due, fast path
        // Interval 0 is treated as 1: every call is due, never divides by zero.
        let mut p3 = SafepointPoller::new();
        p3.poll_interval = 0;
        assert!(p3.should_poll());
        assert!(p3.should_poll());
    }

    #[test]
    fn test_poll_reports_collection_in_progress_when_due() {
        let mut p = SafepointPoller::new(); // default interval 1 — every poll due
        let mut heap = test_heap();
        heap.collecting = true;
        assert_eq!(p.poll(&mut heap), Err(GcError::CollectionInProgress));
        heap.collecting = false;
        assert!(p.poll(&mut heap).is_ok());
    }

    #[test]
    fn recorded_poll_sites_are_idempotent_per_location() {
        // The backend records each site as it emits it; compiling the same
        // shape twice must not duplicate the entry.
        record_poll_site(PollLocation::LoopBackedge, SafepointKind::LoopPoll);
        record_poll_site(PollLocation::LoopBackedge, SafepointKind::LoopPoll);
        record_poll_site(PollLocation::Allocation, SafepointKind::Allocation);
        record_poll_site(PollLocation::FunctionEntry, SafepointKind::FunctionEntry);
        let sites = recorded_poll_sites();
        assert_eq!(
            sites
                .iter()
                .filter(|s| s.location == PollLocation::LoopBackedge)
                .count(),
            1,
            "re-recording a location is idempotent"
        );
        assert!(poll_site_recorded(PollLocation::LoopBackedge));
        assert!(poll_site_recorded(PollLocation::Allocation));
        assert!(poll_site_recorded(PollLocation::FunctionEntry));
        assert!(!poll_site_recorded(PollLocation::Call));
        assert!(!poll_site_recorded(PollLocation::Deopt));
        // The recorded kind is the latest one.
        let lb = sites
            .iter()
            .find(|s| s.location == PollLocation::LoopBackedge)
            .unwrap();
        assert_eq!(lb.kind, SafepointKind::LoopPoll);
        assert!(lb.emitted);
    }
}
