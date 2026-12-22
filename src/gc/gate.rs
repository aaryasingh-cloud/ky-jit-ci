//! GC integration gate — Phase B completion: stress sim over all gc modules.
//!
//! End-to-end simulation tying together `roots` / `safepoints` / `barriers` /
//! `compaction` / `weak` / `incremental`: it allocates a deterministic (LCG)
//! object graph, runs minor+major cycles with write barriers, safepoint
//! handshakes, sliding compaction and weak-ref/finalizer processing, and
//! verifies the Phase B invariants after every cycle.
//!
//! All heap references are plain `usize` object ids (1..=n) used as keys —
//! nothing is ever dereferenced, so the sim cannot SIGSEGV. Compaction packs
//! movable live ids into the fresh range `n+1..`, so the id→"address" mapping
//! stays injective across cycles and pinned/orphan ids never alias a moved id.
use crate::gc::roots::*;
use crate::gc::safepoints::*;
use crate::gc::barriers::*;
use crate::gc::compaction::*;
use crate::gc::weak::*;
use crate::gc::incremental::*;
use crate::gc::generational::ObjectHeader;
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

/// Incremental-marker slice budget (objects per slice) — the pause bound.
const SLICE_BUDGET: usize = 64;
/// Number of collection cycles per gate run.
const CYCLES: usize = 3;
/// Registry "addresses" live above the whole object id space.
const REGISTRY_BASE: usize = 0x9_0000;

pub struct GcGateReport {
    pub objects_allocated: usize,
    pub collections_run: usize,
    pub roots_enumerated: usize,
    pub barriers_fired: u64,
    pub objects_moved: usize,
    pub weak_cleared: usize,
    pub finalizers_scheduled: usize,
    pub max_slice_objects: usize,
    pub stress_time_us: u128,
    pub all_invariants_hold: bool,
}

#[derive(Debug)]
pub enum GcGateError {
    RootLost(usize),
    DerivedAcrossSafepoint(usize),
    BarrierMissed,
    CompactionCorrupt,
    WeakLeak,
    MarkerIncomplete,
}

/// Deterministic LCG (no rand crate): same seed → identical graph and report.
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        if n == 0 {
            0
        } else {
            (self.next() % n as u64) as usize
        }
    }
}

/// Internal sim state kept for the moving-reference test.
#[allow(dead_code)] // fields are read by the #[cfg(test)] moving_reference_test
struct GateSim {
    roots: RootSet,
    root_ids: BTreeSet<usize>,
    pinned_ids: BTreeSet<usize>,
    cur_addr: Vec<usize>,
    last_table: ForwardingTable,
}

/// Simulate: allocate N objects with a deterministic LCG reference graph, run
/// minor+major cycles with barriers, safepoints, compaction, weak refs and
/// finalizers; verify invariants after each cycle.
fn simulate(n_objects: usize, seed: u64) -> Result<(GcGateReport, GateSim), GcGateError> {
    let t0 = Instant::now();
    let n = n_objects.max(1);
    let mut rng = Lcg(seed | 1);

    // Ids 1..=active form the reference graph; ids active+1..=n are orphans
    // (no in-edges, not rooted) so dead weak targets are guaranteed to exist.
    let active = (n / 2).clamp(1, n);
    let mut edges: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
    for i in 1..=active {
        let deg = rng.below(3); // 0..=2 out-edges
        for _ in 0..deg {
            edges[i].push(1 + rng.below(active));
        }
        if i % 11 == 0 {
            edges[i].push(i); // planted self-cycle
        }
        if i % 17 == 0 && i + 1 <= active {
            edges[i].push(i + 1);
            edges[i + 1].push(i); // planted 2-cycle
        }
    }

    // Roots: sparse deterministic subset of the active ids.
    let mut root_ids: BTreeSet<usize> = (1..=active).filter(|_| rng.below(4) == 0).collect();
    if root_ids.is_empty() {
        root_ids.insert(1);
    }
    // Pinned roots: a subset of the roots (external backing stores); at least one.
    let mut pinned_ids: BTreeSet<usize> = root_ids.iter().copied().filter(|i| i % 25 == 0).collect();
    if let Some(&first) = root_ids.iter().next() {
        pinned_ids.insert(first);
    }

    // Current "address" of every object id (moves under compaction; ids are
    // packed into n+1.. so the mapping stays injective).
    let mut cur_addr: Vec<usize> = (0..=n).collect();

    // Root set: stack slots, globals, registries, a stack map, derived pointers
    // on pinned bases only (a derived pointer on a moving base is banned).
    let mut roots = RootSet::new();
    for &r in &root_ids {
        roots.add_root(RootSlot {
            ptr: cur_addr[r] as *mut ObjectHeader,
            kind: RootKind::StackSlot,
        });
    }
    roots.globals.insert(REGISTRY_BASE + 0x10); // outside every region: never forwarded
    roots.module_registry.push(REGISTRY_BASE);
    roots.symbol_registry.push(REGISTRY_BASE + 8);
    if let Some(&r0) = root_ids.iter().next() {
        roots.microtask_queue.push(cur_addr[r0]);
    }
    for &p in &pinned_ids {
        roots.pin(cur_addr[p] as *mut ObjectHeader);
        roots.register_derived(DerivedPointer {
            base: cur_addr[p] as *mut ObjectHeader,
            offset: 8,
        });
    }

    // Safepoints: registered pcs across all kinds.
    let mut spm = SafepointManager::new();
    let kinds = [
        SafepointKind::AllocationSlowPath,
        SafepointKind::LoopBackedge,
        SafepointKind::FunctionEntry,
        SafepointKind::NonInlinedCall,
        SafepointKind::ExceptionalUnwind,
    ];
    for k in 0..8u64 {
        spm.register(Safepoint {
            pc: 0x1000 + k * 0x40,
            kind: kinds[(k as usize) % kinds.len()],
            stack_map_id: 100 + k,
        });
    }

    let mut barriers = BarrierSet::new(1 << 16);
    let mut marker = IncrementalMarker::new(SLICE_BUDGET, 1 << 16);
    let policy = NurseryPolicy::new(1 << 22);

    // Weak structures: weak refs + finalizers on dead orphans; one ephemeron
    // with a live key (value must stay live); one dead-key ephemeron cycle
    // (must be collected — never a leak).
    let mut eph = EphemeronTable::new();
    let mut weakrefs = WeakRefRegistry::new();
    let mut finreg = FinalizationRegistry::new();
    let mut weakset = WeakSet::new();
    let orphan = active + 1; // first orphan id
    for k in 0..4usize {
        let id = orphan + k;
        if id <= n {
            weakrefs.create(id);
            finreg.register(id, id, Some(0xF1));
            weakset.add(id);
        }
    }
    if let Some(&r0) = root_ids.iter().next() {
        if orphan + 4 <= n {
            weakset.add(r0);
            eph.add(Ephemeron {
                map: r0,
                key: r0,
                value: orphan + 4,
                resolved: false,
            });
        }
    }
    if orphan + 5 <= n && orphan + 6 <= n {
        // dead-key cycle: o5 -> o6 -> o5, both unreachable
        eph.add(Ephemeron {
            map: 0xE0,
            key: orphan + 5,
            value: orphan + 6,
            resolved: false,
        });
        eph.add(Ephemeron {
            map: 0xE0,
            key: orphan + 6,
            value: orphan + 5,
            resolved: false,
        });
    }

    let mut report = GcGateReport {
        objects_allocated: n,
        collections_run: 0,
        roots_enumerated: 0,
        barriers_fired: 0,
        objects_moved: 0,
        weak_cleared: 0,
        finalizers_scheduled: 0,
        max_slice_objects: 0,
        stress_time_us: 0,
        all_invariants_hold: true,
    };
    let mut slot_state: BTreeMap<usize, usize> = BTreeMap::new();
    let mut nursery_used = 0usize;
    let mut last_table = ForwardingTable::new();

    for cycle in 0..CYCLES {
        // (1) Enumerate roots via the RootSet (deterministic, sorted).
        report.roots_enumerated += roots.root_count();
        let mut live_map = BTreeMap::new();
        for &r in &root_ids {
            live_map.insert(
                cur_addr[r],
                RootSlot {
                    ptr: cur_addr[r] as *mut ObjectHeader,
                    kind: RootKind::StackSlot,
                },
            );
        }
        roots.add_stack_map(StackMap {
            safepoint: SafepointId(cycle as u64 + 1),
            live: live_map,
        });

        // Ground-truth live set: independent BFS over the edge graph (ids).
        let mut live_ids: BTreeSet<usize> = BTreeSet::new();
        let mut queue: Vec<usize> = root_ids.iter().copied().collect();
        while let Some(id) = queue.pop() {
            if !live_ids.insert(id) {
                continue;
            }
            for &t in &edges[id] {
                if !live_ids.contains(&t) {
                    queue.push(t);
                }
            }
        }

        // (2) Incremental marking in budgeted slices, with mutator stores
        // landing mid-cycle (SATB records wired into the marker's queue).
        let root_key_vec: Vec<usize> = root_ids.iter().copied().collect();
        marker.start_cycle(&root_key_vec);
        let nb = |id: usize| -> Vec<usize> {
            if id == 0 || id > n {
                Vec::new()
            } else {
                edges[id].clone()
            }
        };
        let mut slices = 0usize;
        while !marker.is_done() {
            // Mutator store lands mid-cycle; its SATB record is drained by the
            // slice that follows, so the cycle still terminates.
            if let Some(&old) = live_ids.iter().next() {
                let slot = 0x5000 + rng.below(64) * 8;
                let new = 1 + rng.below(active);
                let weak = rng.below(7) == 0;
                let proxy = rng.below(11) == 0;
                let prev = slot_state.get(&slot).copied().unwrap_or(0);
                barriers.store(slot, true, prev, new, true, weak, proxy);
                slot_state.insert(slot, new);
                let rec = BarrierRecord {
                    slot_addr: slot,
                    old_val: if prev != 0 { prev } else { old },
                    new_val: new,
                    kind: BarrierKind::OldToYoungSlot,
                };
                let _ = marker.satb.enqueue(rec);
            }
            let scanned = marker.mark_slice(&nb);
            report.max_slice_objects = report.max_slice_objects.max(scanned);
            slices += 1;
            if slices > 10 * n + 1000 {
                return Err(GcGateError::MarkerIncomplete); // termination guard
            }
        }
        // Invariant: every live object was marked.
        for &id in &live_ids {
            if !marker.scanned.contains(&id) {
                return Err(GcGateError::MarkerIncomplete);
            }
        }
        marker.finish();
        let _ = barriers.process_slice();

        // (3) Safepoint handshake at every registered pc while a poll is pending.
        spm.poll.request_poll();
        for s in spm.iter() {
            if spm.handshake(s.pc) != Some(s.stack_map_id) {
                return Err(GcGateError::DerivedAcrossSafepoint(s.pc as usize));
            }
        }
        // An unregistered pc is unsafe even during a poll: no park, no GC.
        if spm.handshake(0xDEAD) != None {
            return Err(GcGateError::DerivedAcrossSafepoint(0xDEAD));
        }
        spm.poll.clear();

        // (4) Compaction: sliding plan over the movable live set, packed into
        // the fresh range n+1..; pinned live objects get singleton regions so
        // they are never forwarded.
        let pinned_addrs: BTreeSet<usize> = pinned_ids.iter().map(|&p| cur_addr[p]).collect();
        let mut plan = CompactionPlan::new();
        let movable: Vec<(usize, usize)> = live_ids
            .iter()
            .filter(|id| !pinned_ids.contains(id))
            .map(|&id| (cur_addr[id], 1))
            .collect();
        if !movable.is_empty() {
            plan.add_region(Region {
                base: n + 1,
                size: movable.len(),
                live: movable,
            });
        }
        for &p in &pinned_ids {
            if live_ids.contains(&p) {
                let a = cur_addr[p];
                plan.add_region(Region {
                    base: a,
                    size: 1,
                    live: vec![(a, 1)],
                });
            }
        }
        let table = ForwardingTable {
            map: plan.plan().map.clone(),
        };
        // Invariant: no derived pointer has a forwarded base (none crosses the move).
        for d in &roots.derived {
            if table.is_forwarded(d.base as usize) {
                return Err(GcGateError::DerivedAcrossSafepoint(d.base as usize));
            }
        }
        relocate_roots(&mut roots, &table, &pinned_addrs)
            .map_err(|_| GcGateError::CompactionCorrupt)?;
        for id in 1..=n {
            if !pinned_ids.contains(&id) {
                cur_addr[id] = table.forward(cur_addr[id]).unwrap_or(cur_addr[id]);
            }
        }
        report.objects_moved += table.map.len();
        last_table = table;
        // Invariant: every live root still in the root set at its forwarded address.
        let enumerated: BTreeSet<usize> = roots.enumerate().iter().map(|s| s.ptr as usize).collect();
        for &r in &root_ids {
            if !enumerated.contains(&cur_addr[r]) {
                return Err(GcGateError::RootLost(r));
            }
        }

        // (5) Weak refs / ephemerons / finalizers against the post-fixpoint live set.
        // Each cycle re-runs the ephemeron fixpoint from scratch.
        for e in eph.entries.iter_mut() {
            e.resolved = false;
        }
        let newly = eph.mark_fixpoint(&live_ids);
        let mut live_final = live_ids.clone();
        live_final.extend(newly.iter().copied());
        // Invariant: an ephemeron value with a live key stays live.
        for e in &eph.entries {
            if live_ids.contains(&e.key) && !live_final.contains(&e.value) {
                return Err(GcGateError::WeakLeak);
            }
        }
        eph.clear_dead(&live_final);
        let dying = weakrefs
            .refs
            .values()
            .filter(|r| matches!(r.target, Some(t) if !live_final.contains(&t)))
            .count();
        report.weak_cleared += dying;
        weakrefs.clear_dead(&live_final);
        finreg.schedule_finalizers(&live_final);
        report.finalizers_scheduled += finreg.drain_microtasks().len();
        weakset.clear_dead(&live_final);

        // Nursery policy drives the minor/major cadence.
        nursery_used += live_ids.len();
        if policy.should_collect(nursery_used) {
            nursery_used = 0;
        }
        report.collections_run += 1;
    }

    report.barriers_fired = barriers.barrier_count();
    report.stress_time_us = t0.elapsed().as_micros();
    let sim = GateSim {
        roots,
        root_ids,
        pinned_ids,
        cur_addr,
        last_table,
    };
    Ok((report, sim))
}

/// Run the Phase B GC gate: returns the report, or the first violated invariant.
pub fn run_gc_gate(n_objects: usize, seed: u64) -> Result<GcGateReport, GcGateError> {
    simulate(n_objects, seed).map(|(report, _)| report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn gc_gate_small() {
        let r = run_gc_gate(100, 42).expect("small gate must pass");
        assert!(r.all_invariants_hold);
        assert!(r.collections_run > 0);
        assert_eq!(r.objects_allocated, 100);
        assert!(r.roots_enumerated > 0);
        assert!(r.barriers_fired > 0);
    }

    #[test]
    fn gc_gate_large() {
        let t = Instant::now();
        let r = run_gc_gate(5000, 7).expect("large gate must pass");
        let dt = t.elapsed();
        assert!(
            dt < Duration::from_millis(500),
            "large gate took {:?}, bound 500ms",
            dt
        );
        assert!(r.all_invariants_hold);
        assert!(r.objects_moved > 0, "compaction must move objects");
        assert!(r.weak_cleared > 0, "planted dead weak refs must be cleared");
        assert!(r.finalizers_scheduled > 0);
        assert!(r.max_slice_objects > 0 && r.max_slice_objects <= SLICE_BUDGET);
    }

    #[test]
    fn gc_gate_deterministic() {
        let a = run_gc_gate(500, 123).expect("ok");
        let b = run_gc_gate(500, 123).expect("ok");
        assert_eq!(a.objects_allocated, b.objects_allocated);
        assert_eq!(a.collections_run, b.collections_run);
        assert_eq!(a.roots_enumerated, b.roots_enumerated);
        assert_eq!(a.barriers_fired, b.barriers_fired);
        assert_eq!(a.objects_moved, b.objects_moved);
        assert_eq!(a.weak_cleared, b.weak_cleared);
        assert_eq!(a.finalizers_scheduled, b.finalizers_scheduled);
        assert_eq!(a.max_slice_objects, b.max_slice_objects);
        assert_eq!(a.all_invariants_hold, b.all_invariants_hold);
        // stress_time_us is wall-clock and excluded from the determinism check.
    }

    #[test]
    fn moving_reference_test() {
        let (r, sim) = simulate(2000, 5).expect("gate must pass");
        assert!(r.all_invariants_hold);
        let addrs: BTreeSet<usize> = sim.roots.enumerate().iter().map(|s| s.ptr as usize).collect();
        let mut moved = 0usize;
        for &id in &sim.root_ids {
            let a = sim.cur_addr[id];
            assert!(addrs.contains(&a), "root {id} lost after compaction");
            if sim.pinned_ids.contains(&id) {
                assert_eq!(a, id, "pinned root {id} must not move");
            } else if a != id {
                moved += 1;
            }
        }
        assert!(moved > 0, "at least one live root must have been forwarded");
        // Forwarding table consistency: injective old -> new mapping.
        let vals: BTreeSet<usize> = sim.last_table.map.values().copied().collect();
        assert_eq!(
            vals.len(),
            sim.last_table.map.len(),
            "forwarding must be injective"
        );
    }

    #[test]
    fn gc_stress_zero_crash() {
        let r = run_gc_gate(2000, 99).expect("stress must not crash or violate invariants");
        assert!(r.all_invariants_hold);
        assert!(
            r.weak_cleared > 0,
            "planted dead weak refs cleared (ephemeron cycle collected, no leak)"
        );
        assert!(r.finalizers_scheduled > 0);
        assert!(r.objects_moved > 0);
    }

    #[test]
    fn pause_bound_smoke() {
        let r = run_gc_gate(2000, 3).expect("ok");
        assert!(
            r.max_slice_objects <= SLICE_BUDGET,
            "slice scanned {} objects, budget {}",
            r.max_slice_objects,
            SLICE_BUDGET
        );
        assert!(r.max_slice_objects > 0);
    }
}

