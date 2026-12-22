//! GC weak references & ephemerons — Phase B5: WeakMap/WeakSet/WeakRef/FinalizationRegistry semantics.
//!
//! Marking-side semantics modeled as pure data-structure logic over `usize` object ids.
//! No pointers are ever dereferenced here; the collector supplies the live set after tracing.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

pub type ObjId = usize;

/// Ephemeron (B5.1): key -> value; value is kept alive ONLY if key is alive (and value reachable from key's map).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ephemeron {
    pub map: ObjId,
    pub key: ObjId,
    pub value: ObjId,
    pub resolved: bool,
}

/// Ephemeron marking algorithm (B5.4): fixpoint — an ephemeron's value is marked if its key is marked; repeat until no change.
#[derive(Debug, Default)]
pub struct EphemeronTable {
    pub entries: Vec<Ephemeron>,
}

impl EphemeronTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, e: Ephemeron) {
        self.entries.push(e);
    }

    /// Run fixpoint given the current live set. Returns ids of ephemeron values that became live. Deterministic.
    ///
    /// B5.8: iteration is capped at `entries.len() + 1` rounds. Each round that changes anything resolves
    /// at least one previously-unresolved entry, so the fixpoint always terminates within the cap.
    pub fn mark_fixpoint(&mut self, live: &BTreeSet<ObjId>) -> BTreeSet<ObjId> {
        let mut working: BTreeSet<ObjId> = live.clone();
        let mut newly_live: BTreeSet<ObjId> = BTreeSet::new();
        let max_rounds = self.entries.len() + 1;
        for _ in 0..max_rounds {
            let mut changed = false;
            for e in self.entries.iter_mut() {
                if !e.resolved && working.contains(&e.key) {
                    e.resolved = true;
                    working.insert(e.value);
                    newly_live.insert(e.value);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        newly_live
    }

    /// Indices of unresolved entries.
    pub fn unresolved(&self) -> Vec<usize> {
        self.entries
            .iter()
            .enumerate()
            .filter(|(_, e)| !e.resolved)
            .map(|(i, _)| i)
            .collect()
    }

    /// Drop entries whose key is dead (B5.6). An ephemeron with a dead key can never resolve,
    /// so it must not keep its value alive.
    pub fn clear_dead(&mut self, live: &BTreeSet<ObjId>) {
        self.entries.retain(|e| live.contains(&e.key));
    }
}

/// WeakRef (B5.2): target cleared when target collected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeakRef {
    pub id: u64,
    pub target: Option<ObjId>,
}

#[derive(Debug, Default)]
pub struct WeakRefRegistry {
    pub refs: BTreeMap<u64, WeakRef>,
    next: u64,
}

impl WeakRefRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn create(&mut self, target: ObjId) -> u64 {
        let id = self.next;
        self.next += 1;
        self.refs.insert(id, WeakRef { id, target: Some(target) });
        id
    }

    /// Clear the target of every weak ref whose target is not in the live set.
    pub fn clear_dead(&mut self, live: &BTreeSet<ObjId>) {
        for r in self.refs.values_mut() {
            if let Some(t) = r.target {
                if !live.contains(&t) {
                    r.target = None;
                }
            }
        }
    }

    /// `None` = unknown id; `Some(None)` = cleared weak ref; `Some(Some(t))` = live target.
    pub fn get(&self, id: u64) -> Option<Option<ObjId>> {
        self.refs.get(&id).map(|r| r.target)
    }
}

/// FinalizationRegistry (B5.3): finalizer callbacks scheduled on the microtask queue (B5.7).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Finalizer {
    pub target: ObjId,
    pub held: ObjId,
    pub unregister_token: Option<ObjId>,
}

#[derive(Debug, Default)]
pub struct FinalizationRegistry {
    pub entries: BTreeMap<u64, Finalizer>,
    pub microtask_queue: VecDeque<(u64, ObjId)>,
    next: u64,
}

impl FinalizationRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, target: ObjId, held: ObjId, token: Option<ObjId>) -> u64 {
        let id = self.next;
        self.next += 1;
        self.entries.insert(
            id,
            Finalizer {
                target,
                held,
                unregister_token: token,
            },
        );
        id
    }

    /// Remove every entry carrying `token` (ECMAScript `unregister`).
    pub fn unregister(&mut self, token: ObjId) {
        self.entries.retain(|_, f| f.unregister_token != Some(token));
    }

    /// Called when targets are found dead: schedule callbacks on the microtask queue.
    /// Deterministic: entries are visited in ascending id order (BTreeMap), queue is FIFO.
    pub fn schedule_finalizers(&mut self, live: &BTreeSet<ObjId>) {
        let dead: Vec<u64> = self
            .entries
            .iter()
            .filter(|(_, f)| !live.contains(&f.target))
            .map(|(id, _)| *id)
            .collect();
        for id in dead {
            if let Some(f) = self.entries.remove(&id) {
                self.microtask_queue.push_back((id, f.held));
            }
        }
    }

    /// Drain the microtask queue in FIFO order.
    pub fn drain_microtasks(&mut self) -> Vec<(u64, ObjId)> {
        self.microtask_queue.drain(..).collect()
    }
}

/// WeakSet: membership dies with the object.
#[derive(Debug, Default)]
pub struct WeakSet {
    pub members: BTreeSet<ObjId>,
}

impl WeakSet {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, o: ObjId) {
        self.members.insert(o);
    }

    pub fn has(&self, o: ObjId) -> bool {
        self.members.contains(&o)
    }

    pub fn clear_dead(&mut self, live: &BTreeSet<ObjId>) {
        self.members.retain(|m| live.contains(m));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn live(ids: &[ObjId]) -> BTreeSet<ObjId> {
        ids.iter().copied().collect()
    }

    #[test]
    fn ephemeron_key_liveness() {
        // Key alive -> value marked in fixpoint.
        let mut t = EphemeronTable::new();
        t.add(Ephemeron { map: 1, key: 10, value: 20, resolved: false });
        let newly = t.mark_fixpoint(&live(&[10]));
        assert_eq!(newly, live(&[20]));
        assert!(t.unresolved().is_empty());

        // Key dead -> value not marked, entry cleared (B5.6: weak key collected while
        // value alive only via the key).
        let mut t2 = EphemeronTable::new();
        t2.add(Ephemeron { map: 1, key: 10, value: 20, resolved: false });
        let newly2 = t2.mark_fixpoint(&live(&[99]));
        assert!(newly2.is_empty());
        assert_eq!(t2.unresolved(), vec![0]);
        t2.clear_dead(&live(&[99]));
        assert!(t2.entries.is_empty());
    }

    #[test]
    fn ephemeron_chain_transitive() {
        // A -> B -> C: liveness flows transitively through ephemerons.
        let mut t = EphemeronTable::new();
        // Deliberately added in reverse dependency order to exercise the fixpoint.
        t.add(Ephemeron { map: 1, key: 30, value: 40, resolved: false }); // B -> C
        t.add(Ephemeron { map: 1, key: 10, value: 30, resolved: false }); // A -> B
        let newly = t.mark_fixpoint(&live(&[10]));
        assert_eq!(newly, live(&[30, 40]));
        assert!(t.unresolved().is_empty());
    }

    #[test]
    fn ephemeron_fixpoint_deterministic_bounded() {
        // Two identical tables -> identical results (deterministic).
        let build = || {
            let mut t = EphemeronTable::new();
            for i in 0..50usize {
                t.add(Ephemeron {
                    map: 1,
                    key: i as ObjId,
                    value: (i + 1) as ObjId,
                    resolved: false,
                });
            }
            t
        };
        let mut a = build();
        let mut b = build();
        let ra = a.mark_fixpoint(&live(&[0]));
        let rb = b.mark_fixpoint(&live(&[0]));
        assert_eq!(ra, rb);
        assert_eq!(ra.len(), 50);
        // B5.8: a chain of N entries resolves within N+1 rounds — a single call suffices.
        assert!(a.unresolved().is_empty());
        // A second run on an already-resolved table yields no new marks and terminates.
        assert!(a.mark_fixpoint(&live(&[0])).is_empty());
    }

    #[test]
    fn weakref_clear_dead() {
        let mut reg = WeakRefRegistry::new();
        let id = reg.create(42);
        assert_eq!(reg.get(id), Some(Some(42)));
        // Alive: not cleared.
        reg.clear_dead(&live(&[42]));
        assert_eq!(reg.get(id), Some(Some(42)));
        // Dead: cleared.
        reg.clear_dead(&live(&[]));
        assert_eq!(reg.get(id), Some(None));
        // Unknown id -> None.
        assert_eq!(reg.get(999), None);
    }

    #[test]
    fn finalization_registry_lifecycle() {
        let mut fr = FinalizationRegistry::new();
        let t1 = fr.register(100, 7, Some(500));
        let t2 = fr.register(200, 8, Some(500));
        let t3 = fr.register(300, 9, None);
        // Targets 100 and 200 die; 300 lives.
        fr.schedule_finalizers(&live(&[300]));
        // FIFO drain, ordered by ascending entry id.
        let drained = fr.drain_microtasks();
        assert_eq!(drained, vec![(t1, 7), (t2, 8)]);
        assert!(fr.entries.contains_key(&t3));
        assert!(fr.microtask_queue.is_empty());
        // Unregister by token removes entries carrying that token; tokenless entries stay.
        let t4 = fr.register(400, 10, Some(500));
        fr.unregister(500);
        assert!(!fr.entries.contains_key(&t4));
        assert!(fr.entries.contains_key(&t3));
        // Nothing new scheduled afterwards.
        assert!(fr.drain_microtasks().is_empty());
    }

    #[test]
    fn weakset_clear_dead() {
        let mut ws = WeakSet::new();
        ws.add(1);
        ws.add(2);
        ws.add(3);
        assert!(ws.has(2));
        ws.clear_dead(&live(&[1, 3]));
        assert!(ws.has(1));
        assert!(!ws.has(2));
        assert!(ws.has(3));
    }

    #[test]
    fn ephemeron_cycle_no_leak() {
        // B5.10: A key of B, B key of A, both otherwise unreachable -> both collected.
        let mut t = EphemeronTable::new();
        t.add(Ephemeron { map: 1, key: 10, value: 20, resolved: false });
        t.add(Ephemeron { map: 1, key: 20, value: 10, resolved: false });
        let newly = t.mark_fixpoint(&live(&[]));
        assert!(newly.is_empty());
        t.clear_dead(&live(&[]));
        assert!(t.entries.is_empty());
    }
}
