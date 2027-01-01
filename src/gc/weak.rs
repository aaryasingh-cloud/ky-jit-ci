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
///
/// Entries are also indexed by key (`key -> entry positions`), so a fixpoint
/// pass never re-scans the whole list: it is a worklist over keys, visiting only
/// the entries a newly-live key owns. Without the index the fixpoint re-reads
/// every entry on every round (O(rounds × entries) — quadratic on a chain);
/// with it each entry is resolved at most once (O(entries)).
#[derive(Debug, Default)]
pub struct EphemeronTable {
    pub entries: Vec<Ephemeron>,
    /// `key -> ascending positions in `entries``. Maintained by [`Self::add`];
    /// rebuilt by [`Self::clear_dead`], the only operation that moves a
    /// position (it compacts with `retain`).
    by_key: BTreeMap<ObjId, Vec<usize>>,
}

impl EphemeronTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, e: Ephemeron) {
        let pos = self.entries.len();
        self.by_key.entry(e.key).or_default().push(pos);
        self.entries.push(e);
    }

    /// Entry positions keyed by `key`, ascending. Empty when `key` owns no
    /// ephemeron. This is the key->slot index a lookup starts from, so it never
    /// needs to walk `entries`.
    pub fn slots_for_key(&self, key: ObjId) -> &[usize] {
        self.by_key.get(&key).map(Vec::as_slice).unwrap_or(&[])
    }

    /// Run fixpoint given the current live set. Returns ids of ephemeron values that became live. Deterministic.
    ///
    /// The fixpoint is a worklist over KEYS instead of a re-scan of `entries`:
    /// expanding a live key resolves each unresolved entry it owns and makes the
    /// entry's value live, which may itself be a key, so the value is enqueued
    /// in turn. Each entry resolves at most once, so the pass is O(entries) and
    /// needs no round cap; B5.8's bound (≤ `entries.len()+1` resolutions) holds
    /// trivially. The returned set is a `BTreeSet`, so the order the worklist
    /// happens to visit keys in cannot change the answer.
    pub fn mark_fixpoint(&mut self, live: &BTreeSet<ObjId>) -> BTreeSet<ObjId> {
        let mut newly_live: BTreeSet<ObjId> = BTreeSet::new();
        // A key is expanded once; a value only becomes a new key the first time
        // it is marked, which is exactly the ephemeron closure.
        let mut expanded: BTreeSet<ObjId> = BTreeSet::new();
        let mut work: VecDeque<ObjId> = VecDeque::new();
        for &k in live {
            if self.by_key.contains_key(&k) && expanded.insert(k) {
                work.push_back(k);
            }
        }
        while let Some(key) = work.pop_front() {
            // Copy the position list so `entries` can be mutated while walking it.
            let Some(positions) = self.by_key.get(&key).cloned() else { continue };
            for pos in positions {
                let e = &mut self.entries[pos];
                if e.resolved {
                    continue;
                }
                e.resolved = true;
                let value = e.value;
                newly_live.insert(value);
                if self.by_key.contains_key(&value) && expanded.insert(value) {
                    work.push_back(value);
                }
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
    ///
    /// `retain` compacts the list, so the key->position index is rebuilt: a
    /// position that no longer names its old entry must never answer a lookup.
    pub fn clear_dead(&mut self, live: &BTreeSet<ObjId>) {
        self.entries.retain(|e| live.contains(&e.key));
        self.by_key.clear();
        for (pos, e) in self.entries.iter().enumerate() {
            self.by_key.entry(e.key).or_default().push(pos);
        }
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
    /// `unregister_token -> the entry ids that carry it`. `unregister` used to
    /// `retain` over *every* registered finalizer, so unregistering N tokens
    /// against N registrations was O(N^2); this index makes it O(k log n) in
    /// the k entries that actually carry the token (normally one). Kept exact:
    /// every path that removes an entry also removes its id here.
    by_token: BTreeMap<ObjId, BTreeSet<u64>>,
}

impl FinalizationRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, target: ObjId, held: ObjId, token: Option<ObjId>) -> u64 {
        let id = self.next;
        self.next += 1;
        if let Some(t) = token {
            self.by_token.entry(t).or_default().insert(id);
        }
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
        if let Some(ids) = self.by_token.remove(&token) {
            for id in ids {
                self.entries.remove(&id);
            }
        }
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
                if let Some(t) = f.unregister_token {
                    let now_empty = match self.by_token.get_mut(&t) {
                        Some(set) => {
                            set.remove(&id);
                            set.is_empty()
                        }
                        None => false,
                    };
                    if now_empty {
                        self.by_token.remove(&t);
                    }
                }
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

// ---------------------------------------------------------------------------
// B5.11 — weak-collection STORAGE sweep: tombstone, never compact
// ---------------------------------------------------------------------------
//
// The tables above model ephemeron *liveness*. They deliberately say nothing
// about how a live weak collection's entry array is edited when one of its keys
// dies, and that detail is load-bearing, because the obvious implementation is
// the wrong one:
//
//   `EphemeronTable::clear_dead` / `WeakSet::clear_dead` use `retain`, which
//   COMPACTS. It closes the hole and every surviving entry above it moves down.
//   Applied to a real `WeakMap`'s `«entries»` array that would invalidate any
//   index holding entry positions — and an index whose bucket MISS is treated
//   as proof of absence (`vm::ops_classes::map_find`) would then silently lose
//   a LIVE key. "Valid fact, invalid rewrite" in the small.
//
// The rule for a live collection's storage is therefore TOMBSTONE, NEVER
// COMPACT: overwrite the dead entry's slot with the same sentinel
// `WeakMap.prototype.delete` already writes, leave the array LENGTH unchanged,
// and leave every surviving entry at its exact position. Then
//
//   * an index of `(hash, position)` entries needs no invalidation at all — the
//     positions it holds still name the same entries, and a probe already
//     skips a tombstoned slot (it is not an array pair any more);
//   * no iterator or cursor can be invalidated, because nothing moved;
//   * `size` is the only counter that has to be adjusted.
//
// Measured on the engine as it stands: the VM collector has no weak-collection
// pass at all (`runtime::value::Heap::visit_object_edges` traces every field, so
// a `WeakMap` entry is a STRONG edge and a dropped key is an immortal root —
// live-object census with 2 000 immediately-dropped keys over 23 collections:
// `WeakMap` 4 111 flat, identical to a strong `Map`, control 111). When that
// pass is added, this module is the policy it must use.

/// Whether one weak-collection entry's key has died, given the collector's
/// live set.
///
/// `key` is `None` when the key has no heap slot to check — a `Symbol`,
/// a closure or a bound builtin method, whose identity is immortal in this
/// engine — and such a key is never dead.
///
/// **Fail-closed**: an id outside `live` is treated as LIVE. A slot from
/// another heap, a stale index and a released handle all reach this as an
/// out-of-range or unproven id, and the safe answer is "do not tombstone what
/// you cannot prove dead": a stale entry costs one scan, whereas tombstoning a
/// live key is a wrong answer (`has()` false for a key the program can reach).
#[inline]
pub fn weak_key_is_dead(key: Option<ObjId>, live: &[bool]) -> bool {
    match key {
        None => false,
        Some(id) => !live.get(id).copied().unwrap_or(true),
    }
}

/// The positions of `keys` whose entry must be tombstoned.
///
/// Returned in ascending order; `keys` is the entry array's key column, with
/// `None` for a key that has no heap slot (see [`weak_key_is_dead`]).
pub fn weak_entry_tombstones(keys: &[Option<ObjId>], live: &[bool]) -> Vec<usize> {
    keys.iter()
        .enumerate()
        .filter(|(_, key)| weak_key_is_dead(**key, live))
        .map(|(pos, _)| pos)
        .collect()
}

/// Tombstone every dead entry of one weak collection in place, without
/// allocating: `tombstone(pos)` is called once per dead position, in ascending
/// order, and must write the collection's dead-slot sentinel **at that same
/// position** (never remove it, never shift a neighbour).
///
/// Returns the number of entries tombstoned, which is exactly the amount
/// `«size»` has to shrink by. Iteration is position-by-position, so a caller
/// that holds the array mutably needs the keys up front: build `keys` first
/// (that is one pass over the same array), then call this. Splitting it this
/// way keeps the decision pure and testable, and keeps the mutation the
/// caller's — the collector owns the heap, this module owns the rule.
pub fn sweep_weak_keys(
    keys: &[Option<ObjId>],
    live: &[bool],
    tombstone: &mut impl FnMut(usize),
) -> usize {
    let mut dead = 0usize;
    for (pos, key) in keys.iter().enumerate() {
        if weak_key_is_dead(*key, live) {
            tombstone(pos);
            dead += 1;
        }
    }
    dead
}

// ---------------------------------------------------------------------------
// B5.12 — the weak-collection registry: which heap objects own weak storage
// ---------------------------------------------------------------------------
//
// The collector cannot find a weak collection by looking at the heap: a weak
// collection and a strong one are the same 4-field shape with a different
// `«collectionKind»` string, and only the object's own field says which it is.
// Scanning the arena for them costs one `heap.get` per allocated object per
// cycle — the collector would pay the whole allocation rate again, on the pause
// path, in every program, including the ones that never build a `WeakMap`.
//
// So the constructor registers the object once (`vm::ops_classes::
// vm_construct_map_set`), keyed by the HEAP's `owner_id`, and the collector
// takes the list for its heap, uses it, and puts back the survivors. Properties
// that make this safe:
//
//   * `owner_id` is a process-unique counter that survives compaction
//     (`Heap::compact_live` copies it), so an entry can never be read against
//     the wrong arena — an id from another (dead) heap simply stays in the
//     registry and is never consulted again;
//   * the collector TAKES the list, so no borrow of this registry is held while
//     the heap is mutated, and a nested/aborted collection cannot leave a
//     half-applied list behind;
//   * a registration is one `BTreeSet` insert keyed by `heap_id` at
//     construction time — O(log n) in the number of this heap's live weak
//     collections, instead of the old flat-`Vec` linear dedup scan that made
//     building K collections O(K²) — and costs nothing per collection for a
//     program with no weak collection beyond an absent map entry;
//   * compaction remaps the remembered ids through the collector's own remap
//     (`remap_weak_collections`), so a remembered collection's id keeps naming
//     the same object across moves; a collected one is dropped.
//
// Losing a registration can only cost the *sweep* (one collection's leak — the
// pre-registry behaviour); it can never collect a reachable key.

use std::cell::RefCell;

thread_local! {
    /// `heap owner id -> the collection objects of that heap that own weak
    /// storage`. A per-heap `BTreeSet` makes registration and membership
    /// O(log n) instead of the old flat-`Vec` linear scan, so building K weak
    /// collections is O(K log K) rather than O(K²); the set also yields a
    /// deterministic (sorted) view, so a GC's processing order cannot depend on
    /// the order the collections were built in.
    static WEAK_COLLECTIONS: RefCell<BTreeMap<u64, BTreeSet<ObjId>>> =
        RefCell::new(BTreeMap::new());
}

/// Ceiling on remembered registrations before every entry belonging to another
/// heap is dropped. A single-threaded run with several isolates (host tests,
/// nested evaluators) would otherwise accumulate one line per weak collection
/// ever built by a heap that is already gone; ids are never reused, so the
/// stale lines are harmless, only untidy.
const WEAK_REGISTRY_MAX: usize = 4096;

/// Remember `o` as a weak collection of `heap_id`. Idempotent, O(log n).
pub fn note_weak_collection(heap_id: u64, o: ObjId) {
    WEAK_COLLECTIONS.with(|cell| {
        let mut reg = cell.borrow_mut();
        let total: usize = reg.values().map(|s| s.len()).sum();
        if total >= WEAK_REGISTRY_MAX {
            // Bound growth from heaps that are already gone: keep only this
            // heap's collections (ids are never reused, so a dropped line is
            // harmless, only untidy).
            reg.retain(|h, _| *h == heap_id);
        }
        reg.entry(heap_id).or_default().insert(o);
    })
}

/// Take `heap_id`'s weak collections out of the registry. The caller owns them
/// for the duration of one collection and must hand back the survivors with
/// [`restore_weak_collections`] (or let compaction remap them first).
pub fn take_weak_collections(heap_id: u64) -> Vec<ObjId> {
    WEAK_COLLECTIONS.with(|cell| {
        cell.borrow_mut()
            .remove(&heap_id)
            .map(|set| set.into_iter().collect())
            .unwrap_or_default()
    })
}

/// Put surviving collections back. `alive` is the collector's live set: an id
/// it cannot prove live is not remembered again (an object that is unreachable
/// now can never be reached again, so its storage is dead with it).
pub fn restore_weak_collections(heap_id: u64, alive: &[ObjId]) {
    if alive.is_empty() {
        return;
    }
    WEAK_COLLECTIONS.with(|cell| {
        let mut reg = cell.borrow_mut();
        let set = reg.entry(heap_id).or_default();
        for &o in alive {
            set.insert(o);
        }
    });
}

/// Relocate `heap_id`'s remembered collections through a compaction's
/// old→new object-index map (`usize::MAX` = the object did not survive).
pub fn remap_weak_collections(heap_id: u64, remap: &[usize]) {
    WEAK_COLLECTIONS.with(|cell| {
        let mut reg = cell.borrow_mut();
        // Build the remapped set under a shared borrow, then mutate: an
        // immutable borrow of `reg` cannot coexist with `remove`/`insert`.
        let remapped: Option<BTreeSet<ObjId>> = reg.get(&heap_id).map(|set| {
            set.iter()
                .filter_map(|&old| match remap.get(old).copied() {
                    Some(new) if new != usize::MAX => Some(new),
                    _ => None,
                })
                .collect()
        });
        match remapped {
            None => {}
            Some(set) if set.is_empty() => {
                reg.remove(&heap_id);
            }
            Some(set) => {
                reg.insert(heap_id, set);
            }
        }
    });
}

/// How many collections this thread remembers for `heap_id` (test hook;
/// `#[cfg(test)]` callers only).
#[cfg(test)]
pub fn weak_collection_count(heap_id: u64) -> usize {
    WEAK_COLLECTIONS.with(|cell| cell.borrow().get(&heap_id).map_or(0, |s| s.len()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn live(ids: &[ObjId]) -> BTreeSet<ObjId> {
        ids.iter().copied().collect()
    }

    #[test]
    fn weak_registry_is_per_heap_and_idempotent() {
        let a = 9_000_001u64;
        let b = 9_000_002u64;
        note_weak_collection(a, 7);
        note_weak_collection(a, 7);
        note_weak_collection(a, 8);
        note_weak_collection(b, 7);
        assert_eq!(weak_collection_count(a), 2, "a repeated note must not duplicate");
        assert_eq!(weak_collection_count(b), 1, "another heap's ids are separate");
        // Taking one heap leaves the other's registrations in place.
        let mut mine = take_weak_collections(a);
        mine.sort_unstable();
        assert_eq!(mine, vec![7, 8]);
        assert_eq!(weak_collection_count(a), 0);
        assert_eq!(weak_collection_count(b), 1);
        // Restoring brings back only what the caller hands over.
        restore_weak_collections(a, &[8]);
        assert_eq!(weak_collection_count(a), 1);
        assert_eq!(weak_collection_count(b), 1);
        let _ = take_weak_collections(a);
        let _ = take_weak_collections(b);
    }

    #[test]
    fn weak_registry_remap_moves_survivors_and_drops_the_dead() {
        let heap = 9_000_003u64;
        note_weak_collection(heap, 1);
        note_weak_collection(heap, 2);
        note_weak_collection(heap, 3);
        // The remap is indexed by OLD object id: 1 -> 0, 2 -> dead, 3 -> 5.
        let remap = vec![usize::MAX, 0, usize::MAX, 5];
        remap_weak_collections(heap, &remap);
        let mut left = take_weak_collections(heap);
        left.sort_unstable();
        assert_eq!(left, vec![0, 5]);
        assert_eq!(weak_collection_count(heap), 0);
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

    #[test]
    fn ephemeron_index_tracks_slots_and_survives_clear_dead() {
        let mut t = EphemeronTable::new();
        t.add(Ephemeron { map: 1, key: 10, value: 20, resolved: false });
        t.add(Ephemeron { map: 1, key: 30, value: 40, resolved: false });
        t.add(Ephemeron { map: 1, key: 10, value: 50, resolved: false }); // duplicate key
        assert_eq!(t.slots_for_key(10), &[0usize, 2]);
        assert_eq!(t.slots_for_key(30), &[1usize]);
        assert!(t.slots_for_key(99).is_empty());

        // Compaction (drop the dead 10-keyed entries) moves positions down;
        // the index must be rebuilt to the survivors' NEW positions.
        t.clear_dead(&live(&[30]));
        assert_eq!(t.entries.len(), 1);
        assert!(t.slots_for_key(10).is_empty(), "a dropped key must not leave a stale slot");
        assert_eq!(t.slots_for_key(30), &[0usize], "the survivor's slot moved to position 0");

        // The rebound index still drives the fixpoint correctly.
        let newly = t.mark_fixpoint(&live(&[30]));
        assert_eq!(newly, live(&[40]));
        assert!(t.unresolved().is_empty());

        // Appending after a compaction indexes the new tail position.
        t.add(Ephemeron { map: 1, key: 30, value: 60, resolved: false });
        assert_eq!(t.slots_for_key(30), &[0usize, 1]);
    }

    #[test]
    fn ephemeron_long_chain_resolves_linearly_and_is_idempotent() {
        // A 10 000-link chain keyed i -> i+1, deliberately added in REVERSE
        // order so a naive scan needs ~N rounds: the key index makes it one
        // worklist pass. Every link must resolve and each value become live.
        const N: usize = 10_000;
        let mut t = EphemeronTable::new();
        for i in (0..N).rev() {
            t.add(Ephemeron { map: 1, key: i, value: i + 1, resolved: false });
        }
        let newly = t.mark_fixpoint(&live(&[0]));
        assert_eq!(newly.len(), N);
        assert_eq!(newly.iter().next().copied(), Some(1));
        assert_eq!(newly.iter().next_back().copied(), Some(N));
        assert!(t.unresolved().is_empty());
        // Idempotent: a second pass yields nothing and resolves nothing new.
        assert!(t.mark_fixpoint(&live(&[0])).is_empty());
        assert!(t.unresolved().is_empty());
    }

    /// One entry array as the collector would see it: `None` is a key with no
    /// heap slot (symbol/closure/builtin method), `Some(id)` an object whose
    /// liveness the live set answers for.
    fn entry_keys() -> Vec<Option<ObjId>> {
        vec![Some(0), Some(1), Some(2), None, Some(3)]
    }
    #[test]
    fn weak_sweep_tombstones_without_moving_a_surviving_entry() {
        // Slot 1 died; 0, 2, 3 are live; the None-key entry (slot 3) is immortal.
        let keys = entry_keys();
        let live_set = vec![true, false, true, true];
        assert_eq!(weak_entry_tombstones(&keys, &live_set), vec![1]);

        // Apply the sweep the way a collection does — overwrite the dead slot,
        // never remove it — and check the invariant that makes an index over
        // positions sound: same length, every survivor at its exact position.
        let mut stored: Vec<&str> = vec!["e0", "e1", "e2", "e3", "e4"];
        let dead = sweep_weak_keys(&keys, &live_set, &mut |pos| stored[pos] = "tombstone");
        assert_eq!(dead, 1);
        assert_eq!(stored.len(), keys.len(), "a sweep must never change the array length");
        assert_eq!(stored, vec!["e0", "tombstone", "e2", "e3", "e4"]);
    }

    #[test]
    fn weak_sweep_is_fail_closed_about_unknown_ids() {
        // Nothing is proven dead when the live set cannot answer: an empty live
        // set, an id past its end, and a key with no heap slot at all.
        let keys = entry_keys();
        assert!(weak_entry_tombstones(&keys, &[]).is_empty());
        // Only id 0 is answerable here and it is live; the ids past the end of
        // the live set are unproven, so nothing may be tombstoned.
        assert!(weak_entry_tombstones(&keys, &[true]).is_empty());
        // The one id that IS answerable decides alone.
        let live_set = vec![true, true, false, true, true];
        assert_eq!(weak_entry_tombstones(&keys, &live_set), vec![2]);
        // A key with no heap identity is never dead, whatever the live set says.
        assert!(!weak_key_is_dead(None, &[]));
        assert!(!weak_key_is_dead(None, &[false, false, false]));
        assert!(weak_key_is_dead(Some(0), &[false]));
        assert!(!weak_key_is_dead(Some(99), &[false]), "an out-of-range id is not proven dead");
    }

    #[test]
    fn weak_sweep_visits_dead_positions_in_ascending_order() {
        let keys = vec![Some(0), Some(1), Some(2), Some(3)];
        let live_set = vec![false, true, false, false];
        let mut visits = Vec::new();
        let dead = sweep_weak_keys(&keys, &live_set, &mut |pos| visits.push(pos));
        assert_eq!(dead, 3);
        assert_eq!(visits, vec![0, 2, 3]);
    }
}
