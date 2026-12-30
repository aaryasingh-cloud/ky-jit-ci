// JX-IR Full Inline Cache Architecture — Phase 7 (Dynamic Extension)
// V8-style ICs: monomorphic → polymorphic → megamorphic with prototype chain guards
//
// The ICs are wired to REAL object shapes (Phase 2.3): an entry records the
// guard word a real object header carries — `[u16 shape_id | u16 flags]`, the
// same word `GuardShape` compares in the backend — and the fast path is one
// compare of that word per entry (Readme Part 5.2 / 11.1). Nothing here
// derives a shape from a VReg number any more: the shape an entry holds was
// read off a heap object by the dispatch that called the miss handler.

use crate::ir::{FId, ShapeId};
use crate::ir::types::GuardWord;
use crate::region::{Region, ArenaVec};
use std::sync::atomic::{AtomicU32, AtomicPtr, Ordering};
use std::collections::VecDeque;

/// Full IC State Machine (V8-style)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IcState {
    Uninitialized,
    Monomorphic,
    Polymorphic,
    Megamorphic,
}

/// A recorded IC state transition, for debugging and PGO feedback.
#[derive(Debug, Clone)]
pub struct IcTransition {
    pub from: IcState,
    pub to: IcState,
    pub timestamp: u64,
}

/// IC Entry with prototype chain guards
#[derive(Debug, Clone)]
pub struct IcEntry {
    /// The shape half of `guard_word`, kept as the state machine's key: the
    /// mega table hashes on it and bulk invalidation walks it.
    pub shape: ShapeId,
    /// The real guard word observed on the object that missed here: the low
    /// 32 bits of its header, `[u16 shape_id | u16 flags]` (Readme Part 5.1).
    /// This is what the fast path compares — one word, shape and element kind
    /// together, exactly as `GuardShape` reads it.
    pub guard_word: GuardWord,
    pub target: FId,
    pub epoch: u32,
    /// Prototype chain at time of caching: [(shape, epoch), ...]
    pub proto_chain: Vec<(ShapeId, u32)>,
    /// Transition: if shape changes to this, follow this entry
    pub transition: Option<ShapeId>,
}

/// Full Inline Cache (unbounded, but practically limited)
#[derive(Debug)]
pub struct FullIc {
    pub entries: Vec<IcEntry>,
    pub state: IcState,
    pub miss_count: AtomicU32,
    pub hit_count: AtomicU32,
    /// Current epoch for this IC (incremented on invalidation)
    pub epoch: AtomicU32,
    /// For megamorphic: secondary hash table
    pub mega_table: Option<MegaIcTable>,
    /// Transition log for debugging
    pub transition_log: VecDeque<IcTransition>,
    pub transition_count: AtomicU32,
    pub eviction_count: AtomicU32,
    /// Max number of transitions to keep in the log
    max_transition_log: usize,
}

/// The megamorphic hub: one hashed bucket array both probe directions share.
///
/// A bucket is keyed on `(shape, epoch)` (see `hash`), so the shape-keyed
/// `lookup` and the guard-word `lookup_guard` for one shape walk the same
/// chain. Inserts memoise: a `(guard, epoch)` already present is rewritten in
/// place rather than duplicated, so a chain stays bounded by the number of
/// distinct words that hash to its bucket, never by the miss count.
#[derive(Debug)]
pub struct MegaIcTable {
    /// Hash table: (shape, epoch) → target
    pub buckets: Vec<AtomicPtr<MegaBucket>>,
    pub size: usize,
    /// Global aging counter, incremented on every insert
    pub global_age: AtomicU32,
    /// Number of live entries in the table
    pub len: AtomicU32,
    /// Read-through memo for the guard-word probe (`lookup_guard`): a small
    /// direct-mapped cache of `(guard, epoch) → target` for entries the table
    /// already holds. Written only from `&mut` methods (insert / remove / evict)
    /// and read from `lookup_guard`, so it needs no interior mutability. A slot
    /// is served only on an exact `guard`+`epoch` match, and every mutation that
    /// could change an entry's answer (a re-insert, a shape removal, an
    /// eviction) updates or invalidates the slots it could affect, so a hit is
    /// always a currently-present entry carrying its current target.
    memo: Vec<MegaMemo>,
}

/// One direct-mapped read-through memo slot for [`MegaIcTable::lookup_guard`].
#[derive(Debug, Clone, Copy)]
struct MegaMemo {
    guard: GuardWord,
    epoch: u32,
    target: FId,
    shape: ShapeId,
    valid: bool,
}

#[derive(Debug)]
pub struct MegaBucket {
    pub key_shape: ShapeId,
    /// The real guard word the entry was recorded from, parallel to
    /// `key_shape`: the megamorphic probe compares this, one word per bucket.
    pub key_guard: GuardWord,
    pub key_epoch: u32,
    pub target: FId,
    pub next: AtomicPtr<MegaBucket>,
    /// Insertion age (snapshot of global_age at insert time)
    pub age: u32,
}

const MAX_TRANSITION_LOG: usize = 256;
const MEGA_TABLE_INITIAL_SIZE: usize = 1024;
const MONOMORPHIC_MAX_ENTRIES: usize = 4;
const POLYMORPHIC_MAX_ENTRIES: usize = 16;
/// Number of direct-mapped read-through memo slots in a megamorphic hub.
const MEGA_MEMO_SIZE: usize = 128;

impl FullIc {
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            state: IcState::Uninitialized,
            miss_count: AtomicU32::new(0),
            hit_count: AtomicU32::new(0),
            epoch: AtomicU32::new(0),
            mega_table: None,
            transition_log: VecDeque::with_capacity(MAX_TRANSITION_LOG),
            transition_count: AtomicU32::new(0),
            eviction_count: AtomicU32::new(0),
            max_transition_log: MAX_TRANSITION_LOG,
        }
    }

    /// Lookup with prototype chain verification
    pub fn lookup(&self, shape: ShapeId, epoch: u32, proto_chain: &[(ShapeId, u32)]) -> Option<FId> {
        match self.state {
            IcState::Uninitialized => None,
            IcState::Monomorphic | IcState::Polymorphic => {
                for entry in &self.entries {
                    if entry.shape == shape && entry.epoch == epoch {
                        // Verify prototype chain matches
                        if self.verify_proto_chain(&entry.proto_chain, proto_chain) {
                            self.hit_count.fetch_add(1, Ordering::Relaxed);
                            return Some(entry.target);
                        }
                    }
                }
                self.miss_count.fetch_add(1, Ordering::Relaxed);
                None
            }
            IcState::Megamorphic => {
                if let Some(table) = &self.mega_table {
                    match table.lookup(shape, epoch) {
                        Some(target) => {
                            self.hit_count.fetch_add(1, Ordering::Relaxed);
                            Some(target)
                        }
                        None => {
                            self.miss_count.fetch_add(1, Ordering::Relaxed);
                            None
                        }
                    }
                } else {
                    self.miss_count.fetch_add(1, Ordering::Relaxed);
                    None
                }
            }
        }
    }

    /// The IC fast path (Readme Part 5.2): the dispatch has loaded the
    /// receiver's guard word off its object header — the same load
    /// `GuardShape`'s compare needs — and this compares it against the
    /// recorded entries. One word compare per entry, no prototype-chain walk
    /// on the hot path; the chain each entry recorded at miss time is only
    /// verified once the guard word has already matched.
    ///
    /// A hit returns the entry's target (the direct call target, or the
    /// accessor/offset the miss resolved for this shape).
    pub fn lookup_guard_word(
        &self,
        guard: GuardWord,
        epoch: u32,
        proto_chain: &[(ShapeId, u32)],
    ) -> Option<FId> {
        match self.state {
            IcState::Uninitialized => None,
            IcState::Monomorphic | IcState::Polymorphic => {
                for entry in &self.entries {
                    if entry.guard_word == guard && entry.epoch == epoch {
                        if self.verify_proto_chain(&entry.proto_chain, proto_chain) {
                            self.hit_count.fetch_add(1, Ordering::Relaxed);
                            return Some(entry.target);
                        }
                    }
                }
                self.miss_count.fetch_add(1, Ordering::Relaxed);
                None
            }
            IcState::Megamorphic => {
                if let Some(table) = &self.mega_table {
                    match table.lookup_guard(guard, epoch) {
                        Some(target) => {
                            self.hit_count.fetch_add(1, Ordering::Relaxed);
                            Some(target)
                        }
                        None => {
                            self.miss_count.fetch_add(1, Ordering::Relaxed);
                            None
                        }
                    }
                } else {
                    self.miss_count.fetch_add(1, Ordering::Relaxed);
                    None
                }
            }
        }
    }

    fn verify_proto_chain(&self, cached: &[(ShapeId, u32)], current: &[(ShapeId, u32)]) -> bool {
        if cached.len() != current.len() { return false; }
        for (c, cur) in cached.iter().zip(current.iter()) {
            if c.0 != cur.0 || c.1 != cur.1 { return false; }
        }
        true
    }

    /// Record a state transition in the transition log.
    fn record_transition(&mut self, from: IcState, to: IcState) {
        let timestamp = self.transition_count.load(Ordering::Relaxed) as u64;
        self.transition_count.fetch_add(1, Ordering::Relaxed);
        if self.transition_log.len() >= self.max_transition_log {
            self.transition_log.pop_front();
        }
        self.transition_log.push_back(IcTransition { from, to, timestamp });
    }

    /// Add entry on miss (called from runtime)
    ///
    /// Kept for callers that know only the shape (the T2 PIC miss handler
    /// records the shape half of the guard word it probed with). The flags
    /// half-word is not known at this call site, so it records as zero — which
    /// is exactly the word a real *object* header carries, since only arrays
    /// put anything in flags. The guard-word path (`record`) is the one that
    /// carries the whole observed word.
    pub fn add_entry(&mut self, shape: ShapeId, target: FId, epoch: u32, proto_chain: Vec<(ShapeId, u32)>) {
        self.record(GuardWord::new(shape.0, 0), target, epoch, proto_chain);
    }

    /// Record a miss against the REAL guard word the dispatch loaded off the
    /// receiver's object header (Phase 2.3). The entry stores that word, so
    /// the next execution of this site hits on one compare; the shape half
    /// remains the state machine's key.
    pub fn record(
        &mut self,
        guard: GuardWord,
        target: FId,
        epoch: u32,
        proto_chain: Vec<(ShapeId, u32)>,
    ) {
        let shape = ShapeId(guard.shape_id());
        let old_state = self.state;
        match self.state {
            IcState::Uninitialized => {
                self.entries.push(IcEntry { shape, guard_word: guard, target, epoch, proto_chain, transition: None });
                self.state = IcState::Monomorphic;
                self.record_transition(old_state, self.state);
            }
            IcState::Monomorphic => {
                if self.entries.len() < MONOMORPHIC_MAX_ENTRIES {
                    self.entries.push(IcEntry { shape, guard_word: guard, target, epoch, proto_chain, transition: None });
                    if self.entries.len() > 1 {
                        self.state = IcState::Polymorphic;
                        self.record_transition(old_state, self.state);
                    }
                } else {
                    self.transition_to_megamorphic();
                    self.add_to_mega(guard, target, epoch);
                }
            }
            IcState::Polymorphic => {
                if self.entries.len() < POLYMORPHIC_MAX_ENTRIES {
                    self.entries.push(IcEntry { shape, guard_word: guard, target, epoch, proto_chain, transition: None });
                } else {
                    self.transition_to_megamorphic();
                    self.add_to_mega(guard, target, epoch);
                }
            }
            IcState::Megamorphic => {
                self.add_to_mega(guard, target, epoch);
            }
        }
    }

    fn transition_to_megamorphic(&mut self) {
        let old_state = self.state;
        self.state = IcState::Megamorphic;
        self.mega_table = Some(MegaIcTable::new(MEGA_TABLE_INITIAL_SIZE));
        // Move existing entries to mega table
        if let Some(table) = &mut self.mega_table {
            for entry in &self.entries {
                table.insert(entry.guard_word, entry.target, entry.epoch);
            }
        }
        self.entries.clear();
        self.record_transition(old_state, self.state);
    }

    fn add_to_mega(&mut self, guard: GuardWord, target: FId, epoch: u32) {
        if let Some(table) = &mut self.mega_table {
            table.insert(guard, target, epoch);
        }
    }

    /// Invalidate for prototype mutation (epoch change)
    pub fn invalidate_epoch(&mut self, shape: ShapeId, new_epoch: u32) {
        let old_state = self.state;
        match self.state {
            IcState::Monomorphic | IcState::Polymorphic => {
                self.entries.retain(|e| !(e.shape == shape && e.epoch != new_epoch));
                if self.entries.is_empty() {
                    self.state = IcState::Uninitialized;
                } else if self.entries.len() == 1 {
                    self.state = IcState::Monomorphic;
                }
            }
            IcState::Megamorphic => {
                if let Some(table) = &mut self.mega_table {
                    table.remove(shape);
                }
            }
            _ => {}
        }
        if old_state != self.state {
            self.record_transition(old_state, self.state);
        }
    }

    /// Invalidate all entries (global invalidation)
    pub fn invalidate_all(&mut self) {
        let old_state = self.state;
        self.entries.clear();
        self.state = IcState::Uninitialized;
        self.mega_table = None;
        self.epoch.fetch_add(1, Ordering::Relaxed);
        self.miss_count.store(0, Ordering::Relaxed);
        self.hit_count.store(0, Ordering::Relaxed);
        self.transition_log.clear();
        self.transition_count.store(0, Ordering::Relaxed);
        self.eviction_count.store(0, Ordering::Relaxed);
        // Note: we do not record a transition here since the log is cleared;
        // the state change to Uninitialized is part of the reset, not a real transition.
    }

    /// Evict stale entries from the mega table based on age threshold.
    /// Returns the number of entries evicted.
    pub fn evict_stale(&mut self, age_threshold: u32) -> usize {
        let mut evicted = 0;
        if let Some(table) = &mut self.mega_table {
            evicted += table.evict_stale(age_threshold);
        }
        self.eviction_count.fetch_add(evicted as u32, Ordering::Relaxed);
        evicted
    }

    /// Evict the N oldest entries from the mega table (LRU eviction).
    /// Returns the number of entries evicted.
    pub fn evict_lru(&mut self, count: usize) -> usize {
        let mut evicted = 0;
        if let Some(table) = &mut self.mega_table {
            evicted += table.evict_lru(count);
        }
        self.eviction_count.fetch_add(evicted as u32, Ordering::Relaxed);
        evicted
    }

    /// Get hit rate for PGO feedback
    pub fn hit_rate(&self) -> f64 {
        let hits = self.hit_count.load(Ordering::Relaxed) as f64;
        let misses = self.miss_count.load(Ordering::Relaxed) as f64;
        let total = hits + misses;
        if total == 0.0 { 0.0 } else { hits / total }
    }

    /// Get the number of recorded transitions
    pub fn transition_count(&self) -> u32 {
        self.transition_count.load(Ordering::Relaxed)
    }

    /// Get the number of evictions
    pub fn eviction_count(&self) -> u32 {
        self.eviction_count.load(Ordering::Relaxed)
    }

    /// Get total entry count (entries + mega table entries)
    pub fn entry_count(&self) -> usize {
        self.entries.len()
            + self.mega_table.as_ref().map(|t| t.len() as usize).unwrap_or(0)
    }
}

impl MegaIcTable {
    fn new(size: usize) -> Self {
        let buckets = (0..size).map(|_| AtomicPtr::new(std::ptr::null_mut())).collect();
        let empty = MegaMemo {
            guard: GuardWord::new(0, 0),
            epoch: 0,
            target: FId(0),
            shape: ShapeId(0),
            valid: false,
        };
        Self {
            buckets,
            size,
            global_age: AtomicU32::new(0),
            len: AtomicU32::new(0),
            memo: vec![empty; MEGA_MEMO_SIZE],
        }
    }

    /// The hub's bucket index. Keyed on the *shape half* and the epoch, never
    /// the flags half, so the shape-keyed probe ([`lookup`]) and the guard-word
    /// probe ([`lookup_guard`]) for one shape land in the same bucket. That
    /// sharing is what makes a shape-keyed probe a single-bucket walk instead
    /// of a scan of every bucket in the hub.
    #[inline]
    fn hash(&self, shape: ShapeId, epoch: u32) -> usize {
        ((shape.0 as usize).wrapping_mul(31).wrapping_add(epoch as usize)) % self.size
    }

    fn lookup(&self, shape: ShapeId, epoch: u32) -> Option<FId> {
        // Every entry for a shape lands in the one bucket its shape hashes to
        // (`hash` is shape-keyed), so walking that bucket sees them all without
        // scanning the rest of the hub.
        let idx = self.hash(shape, epoch);
        let mut ptr = self.buckets[idx].load(Ordering::Acquire);
        while !ptr.is_null() {
            let bucket = unsafe { &*ptr };
            if bucket.key_shape == shape && bucket.key_epoch == epoch {
                unsafe { (*ptr).age = self.global_age.load(Ordering::Relaxed); }
                return Some(bucket.target);
            }
            ptr = bucket.next.load(Ordering::Acquire);
        }
        None
    }

    /// The read-through memo's slot index: shape and epoch only, masked to the
    /// memo's fixed power-of-two size (independent of the bucket array's size).
    #[inline]
    fn memo_idx(&self, shape: ShapeId, epoch: u32) -> usize {
        ((shape.0 as usize).wrapping_mul(31).wrapping_add(epoch as usize)) & (MEGA_MEMO_SIZE - 1)
    }

    /// The megamorphic fast path: hash the real guard word and compare it,
    /// one word per bucket — the same compare the inline probe makes.
    fn lookup_guard(&self, guard: GuardWord, epoch: u32) -> Option<FId> {
        let shape = ShapeId(guard.shape_id());
        // Read-through memo: a repeated probe of a word the hub already holds is
        // answered from the small direct-mapped cache — no bucket-array load, no
        // chain walk, no age write. Only an exact `guard`+`epoch` match is served;
        // every mutation that could change the answer updates or clears the slot.
        let memo = &self.memo[self.memo_idx(shape, epoch)];
        if memo.valid && memo.guard == guard && memo.epoch == epoch {
            return Some(memo.target);
        }
        let idx = self.hash(shape, epoch);
        let mut ptr = self.buckets[idx].load(Ordering::Acquire);
        while !ptr.is_null() {
            let bucket = unsafe { &*ptr };
            if bucket.key_guard == guard && bucket.key_epoch == epoch {
                // Refresh age on hit (LRU behavior)
                unsafe { (*ptr).age = self.global_age.load(Ordering::Relaxed); }
                return Some(bucket.target);
            }
            ptr = bucket.next.load(Ordering::Acquire);
        }
        None
    }

    fn len(&self) -> u32 {
        self.len.load(Ordering::Relaxed)
    }

    fn insert(&mut self, guard: GuardWord, target: FId, epoch: u32) {
        let shape = ShapeId(guard.shape_id());
        let idx = self.hash(shape, epoch);
        let mi = self.memo_idx(shape, epoch);
        let age = self.global_age.load(Ordering::Relaxed);
        // The memo: if this exact (guard, epoch) is already recorded, rewrite
        // its target and refresh its age in place instead of appending a second
        // node for it. A site that keeps missing on a word it has already
        // learned then holds one node per distinct word, not one per miss, so a
        // bucket chain stays bounded by the number of distinct words that hash
        // to it. It also makes a re-recorded target win, rather than the stale
        // first-inserted one a duplicate chain would have returned.
        let mut probe = self.buckets[idx].load(Ordering::Acquire);
        while !probe.is_null() {
            if unsafe { (*probe).key_guard == guard && (*probe).key_epoch == epoch } {
                unsafe {
                    (*probe).target = target;
                    (*probe).age = age;
                }
                self.global_age.fetch_add(1, Ordering::Relaxed);
                // Keep the read-through memo consistent with the rewritten target.
                self.memo[mi] = MegaMemo { guard, epoch, target, shape, valid: true };
                return;
            }
            probe = unsafe { (*probe).next.load(Ordering::Acquire) };
        }
        let bucket = Box::new(MegaBucket {
            key_shape: shape,
            key_guard: guard,
            key_epoch: epoch,
            target,
            next: AtomicPtr::new(std::ptr::null_mut()),
            age,
        });
        let bucket_ptr = Box::into_raw(bucket);

        // Lock-free insert at head
        loop {
            let old_head = self.buckets[idx].load(Ordering::Acquire);
            unsafe { (*bucket_ptr).next.store(old_head, Ordering::Relaxed); }
            if self.buckets[idx].compare_exchange_weak(old_head, bucket_ptr, Ordering::Release, Ordering::Relaxed).is_ok() {
                self.global_age.fetch_add(1, Ordering::Relaxed);
                self.len.fetch_add(1, Ordering::Relaxed);
                // Populate the read-through memo for the freshly inserted word.
                self.memo[mi] = MegaMemo { guard, epoch, target, shape, valid: true };
                break;
            }
        }
    }

    /// Drop every node whose shape half is `shape` — all of them, not just the
    /// first one in a chain. The hub is shape-keyed, so one shape may hold
    /// several guard words in the same bucket (the element-kind variants of one
    /// array shape, or the same shape recorded at more than one epoch); a
    /// prototype mutation must clear all of them or a stale target survives the
    /// invalidation and the site keeps answering from it.
    fn remove(&mut self, shape: ShapeId) {
        let mut removed = 0;
        for idx in 0..self.size {
            let mut prev_ptr = &self.buckets[idx] as *const AtomicPtr<MegaBucket> as *mut AtomicPtr<MegaBucket>;
            let mut curr = unsafe { (*prev_ptr).load(Ordering::Acquire) };
            while !curr.is_null() {
                let bucket = unsafe { &*curr };
                let next = bucket.next.load(Ordering::Acquire);
                if bucket.key_shape == shape {
                    unsafe { (*prev_ptr).store(next, Ordering::Release); }
                    removed += 1;
                    // Note: not deallocating bucket (memory leak in this simplified version)
                    // `prev_ptr` stays on the predecessor so the next node, if any,
                    // is re-linked into it.
                } else {
                    prev_ptr = &bucket.next as *const AtomicPtr<MegaBucket> as *mut AtomicPtr<MegaBucket>;
                }
                curr = next;
            }
        }
        // Invalidate every memo slot this shape could have cached. A shape may
        // own several guard words, so match on the slot's shape half.
        for slot in self.memo.iter_mut() {
            if slot.valid && slot.shape == shape {
                slot.valid = false;
            }
        }
        if removed > 0 {
            self.len.fetch_sub(removed, Ordering::Relaxed);
        }
    }

    /// Evict entries older than the age threshold.
    /// Returns the number of entries evicted.
    fn evict_stale(&mut self, age_threshold: u32) -> usize {
        let current_age = self.global_age.load(Ordering::Relaxed);
        let mut evicted = 0;
        for idx in 0..self.size {
            let mut prev_ptr = &self.buckets[idx] as *const AtomicPtr<MegaBucket> as *mut AtomicPtr<MegaBucket>;
            let mut curr = unsafe { (*prev_ptr).load(Ordering::Acquire) };
            while !curr.is_null() {
                let bucket = unsafe { &*curr };
                let bucket_age = bucket.age;
                let next = bucket.next.load(Ordering::Acquire);
                if current_age.saturating_sub(bucket_age) > age_threshold {
                    unsafe { (*prev_ptr).store(next, Ordering::Release); }
                    evicted += 1;
                    // Note: not deallocating bucket
                } else {
                    prev_ptr = &bucket.next as *const AtomicPtr<MegaBucket> as *mut AtomicPtr<MegaBucket>;
                }
                curr = next;
            }
        }
        if evicted > 0 {
            self.len.fetch_sub(evicted as u32, Ordering::Relaxed);
            // Eviction drops arbitrary entries; clear the read-through memo so it
            // never serves a word that is no longer present.
            for slot in self.memo.iter_mut() { slot.valid = false; }
        }
        evicted
    }

    /// Evict the N oldest entries (LRU eviction).
    /// Returns the number of entries evicted.
    fn evict_lru(&mut self, count: usize) -> usize {
        if count == 0 {
            return 0;
        }
        // Collect all buckets with their ages
        let mut all_buckets: Vec<(usize, *mut MegaBucket, u32)> = Vec::new();
        for idx in 0..self.size {
            let mut ptr = self.buckets[idx].load(Ordering::Acquire);
            while !ptr.is_null() {
                let age = unsafe { (*ptr).age };
                all_buckets.push((idx, ptr, age));
                ptr = unsafe { (*ptr).next.load(Ordering::Acquire) };
            }
        }
        // Sort by age ascending (oldest first)
        all_buckets.sort_by_key(|&(_, _, age)| age);
        let to_evict = all_buckets.len().min(count);
        let mut evicted = 0;
        for i in 0..to_evict {
            let (idx, ptr, _) = all_buckets[i];
            // Remove this bucket from its chain
            let mut prev_ptr = &self.buckets[idx] as *const AtomicPtr<MegaBucket> as *mut AtomicPtr<MegaBucket>;
            let mut curr = unsafe { (*prev_ptr).load(Ordering::Acquire) };
            while !curr.is_null() {
                if curr == ptr {
                    let next = unsafe { (*curr).next.load(Ordering::Acquire) };
                    unsafe { (*prev_ptr).store(next, Ordering::Release); }
                    evicted += 1;
                    break;
                }
                prev_ptr = &unsafe { &*curr }.next as *const AtomicPtr<MegaBucket> as *mut AtomicPtr<MegaBucket>;
                curr = unsafe { (*curr).next.load(Ordering::Acquire) };
            }
        }
        if evicted > 0 {
            self.len.fetch_sub(evicted as u32, Ordering::Relaxed);
            // Eviction drops arbitrary entries; clear the read-through memo.
            for slot in self.memo.iter_mut() { slot.valid = false; }
        }
        evicted
    }
}

/// IC Kinds for different operations
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IcKind {
    Load,
    Store,
    Call,
    KeyedLoad,
    KeyedStore,
    Has,
    Delete,
}

/// IC Manager: manages all ICs for a function
#[derive(Debug)]
pub struct IcManager {
    pub ics: Vec<FullIc>,
    pub kinds: Vec<IcKind>,
    pub call_site_to_ic: Vec<usize>, // Maps call site index → IC index
}

impl IcManager {
    pub fn new() -> Self {
        Self { ics: Vec::new(), kinds: Vec::new(), call_site_to_ic: Vec::new() }
    }

    pub fn get_or_create(&mut self, kind: IcKind, call_site: usize) -> &mut FullIc {
        if call_site < self.call_site_to_ic.len() {
            let ic_idx = self.call_site_to_ic[call_site];
            if ic_idx != usize::MAX {
                return &mut self.ics[ic_idx];
            }
        }

        // Create new IC
        let ic_idx = self.ics.len();
        self.ics.push(FullIc::new());
        self.kinds.push(kind);

        // Ensure call_site_to_ic is large enough
        if call_site >= self.call_site_to_ic.len() {
            self.call_site_to_ic.resize(call_site + 1, usize::MAX);
        }
        self.call_site_to_ic[call_site] = ic_idx;

        &mut self.ics[ic_idx]
    }

    pub fn get_ic(&self, call_site: usize) -> Option<&FullIc> {
        if call_site < self.call_site_to_ic.len() {
            let ic_idx = self.call_site_to_ic[call_site];
            if ic_idx != usize::MAX {
                return Some(&self.ics[ic_idx]);
            }
        }
        None
    }

    /// Invalidate all ICs for a shape (prototype mutation)
    pub fn invalidate_shape(&mut self, shape: ShapeId, new_epoch: u32) {
        for ic in &mut self.ics {
            ic.invalidate_epoch(shape, new_epoch);
        }
    }

    /// Invalidate all ICs globally (e.g., on global prototype mutation)
    pub fn invalidate_all(&mut self) {
        for ic in &mut self.ics {
            ic.invalidate_all();
        }
    }

    /// Collect IC stats for PGO
    pub fn collect_stats(&self) -> Vec<IcStats> {
        self.ics.iter().enumerate().map(|(i, ic)| IcStats {
            call_site: i,
            kind: self.kinds[i],
            state: ic.state,
            hits: ic.hit_count.load(Ordering::Relaxed),
            misses: ic.miss_count.load(Ordering::Relaxed),
            hit_rate: ic.hit_rate(),
            entry_count: ic.entry_count(),
            transitions: ic.transition_count(),
            evictions: ic.eviction_count(),
            last_transition: ic.transition_log.back().cloned().map(|t| (t.from, t.to)),
        }).collect()
    }

    /// Get stats for a specific call site
    pub fn get_stats(&self, call_site: usize) -> Option<IcStats> {
        if let Some(&ic_idx) = self.call_site_to_ic.get(call_site) {
            if ic_idx != usize::MAX && ic_idx < self.ics.len() {
                let ic = &self.ics[ic_idx];
                let kind = self.kinds.get(ic_idx).copied().unwrap_or(IcKind::Load);
                return Some(IcStats {
                    call_site,
                    kind,
                    state: ic.state,
                    hits: ic.hit_count.load(Ordering::Relaxed),
                    misses: ic.miss_count.load(Ordering::Relaxed),
                    hit_rate: ic.hit_rate(),
                    entry_count: ic.entry_count(),
                    transitions: ic.transition_count(),
                    evictions: ic.eviction_count(),
                    last_transition: ic.transition_log.back().cloned().map(|t| (t.from, t.to)),
                });
            }
        }
        None
    }
}

#[derive(Debug, Clone)]
pub struct IcStats {
    pub call_site: usize,
    pub kind: IcKind,
    pub state: IcState,
    pub hits: u32,
    pub misses: u32,
    pub hit_rate: f64,
    pub entry_count: usize,
    pub transitions: u32,
    pub evictions: u32,
    pub last_transition: Option<(IcState, IcState)>,
}

/// Runtime IC repatching (called from compiled code on miss)
///
/// Every handler takes the REAL guard word the dispatch loaded off the
/// receiver's object header — the low 32 bits `[u16 shape_id | u16 flags]`,
/// the same word `GuardShape` compares (`src/backend/x86_64.rs`) and the same
/// one `backend::x86_64::object_guard_word` reads off a live object — plus
/// the target the runtime resolved for this shape. What it records is
/// therefore the shape a real object actually carries, never a number
/// derived from a VReg: the next execution of the site hits on one compare
/// (`FullIc::lookup_guard_word`).
pub mod runtime {
    use super::*;

    /// Called when a Load IC misses in compiled code.
    /// `guard` is the receiver's real object-header guard word; `target` is
    /// the accessor the runtime resolved for that shape (the field's offset,
    /// in the real system). Records the observed word and returns the target.
    pub fn ic_miss_load(ic: &mut FullIc, guard: GuardWord, target: FId) -> FId {
        let epoch = ic.epoch.load(Ordering::Relaxed);
        // In a real implementation, the proto chain would be read from the
        // object; the recorded chain is what `lookup_guard_word` verifies
        // after the guard word has already matched.
        let proto_chain: Vec<(ShapeId, u32)> = vec![];
        ic.record(guard, target, epoch, proto_chain);
        target
    }

    /// Called when a Store IC misses in compiled code.
    /// Looks up the property slot, patches the IC.
    pub fn ic_miss_store(ic: &mut FullIc, guard: GuardWord, target: FId) {
        let epoch = ic.epoch.load(Ordering::Relaxed);
        let proto_chain: Vec<(ShapeId, u32)> = vec![];
        ic.record(guard, target, epoch, proto_chain);
    }

    /// Called when a Call IC misses in compiled code.
    /// Resolves the call target, patches the IC, returns the resolved target.
    /// (The call's *result* is whatever that target returns; the generated
    /// code stores it in the site's real destination, so there is no result
    /// VReg to fabricate here.)
    pub fn ic_miss_call(ic: &mut FullIc, guard: GuardWord, target: FId) -> FId {
        let epoch = ic.epoch.load(Ordering::Relaxed);
        let proto_chain: Vec<(ShapeId, u32)> = vec![];
        ic.record(guard, target, epoch, proto_chain);
        target
    }

    /// Called when a KeyedLoad IC misses in compiled code.
    /// Looks up the keyed property, patches the IC, returns the resolved
    /// accessor for the observed shape.
    pub fn ic_miss_keyed_load(ic: &mut FullIc, guard: GuardWord, target: FId) -> FId {
        let epoch = ic.epoch.load(Ordering::Relaxed);
        let proto_chain: Vec<(ShapeId, u32)> = vec![];
        ic.record(guard, target, epoch, proto_chain);
        target
    }

    /// Called when a KeyedStore IC misses in compiled code.
    /// Looks up the keyed property slot, patches the IC.
    pub fn ic_miss_keyed_store(ic: &mut FullIc, guard: GuardWord, target: FId) {
        let epoch = ic.epoch.load(Ordering::Relaxed);
        let proto_chain: Vec<(ShapeId, u32)> = vec![];
        ic.record(guard, target, epoch, proto_chain);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::x86_64::object_guard_word;
    use crate::gc::generational::{GcConfig, GcHeap};
    use crate::ir::types::ElemKind;

    /// A heap to allocate real objects with real shapes in.
    fn gc_heap() -> GcHeap {
        GcHeap::new(GcConfig { nursery_size: 1 << 20, ..Default::default() })
    }

    /// Allocate a real object carrying `shape_id` and `flags` through the GC
    /// heap's existing allocation path, and read the guard word its header
    /// actually carries — the same word `GuardShape` compares and the IC
    /// hashes on. This is what makes the IC tests below tests of *real*
    /// object headers rather than of synthetic ids.
    fn real_guard_word(heap: &mut GcHeap, shape_id: u16, flags: u16) -> GuardWord {
        let obj = heap.allocate(16, shape_id, flags);
        assert!(!obj.is_null(), "the heap must hand out a real object");
        object_guard_word(obj as *const u8).expect("a real heap object is 8-aligned")
    }

    #[test]
    fn test_ic_state_machine() {
        let mut ic = FullIc::new();
        assert_eq!(ic.state, IcState::Uninitialized);

        ic.add_entry(ShapeId(1), FId(1), 0, vec![]);
        assert_eq!(ic.state, IcState::Monomorphic);
        assert_eq!(ic.lookup(ShapeId(1), 0, &[]), Some(FId(1)));

        ic.add_entry(ShapeId(2), FId(2), 0, vec![]);
        assert_eq!(ic.state, IcState::Polymorphic);
        assert_eq!(ic.lookup(ShapeId(2), 0, &[]), Some(FId(2)));
    }

    #[test]
    fn test_ic_megamorphic_transition() {
        let mut ic = FullIc::new();
        for i in 0..17 {
            ic.add_entry(ShapeId(i as u16), FId(i as u32), 0, vec![]);
        }
        assert_eq!(ic.state, IcState::Megamorphic);
        assert!(ic.mega_table.is_some());
    }

    #[test]
    fn test_ic_proto_chain_verification() {
        let mut ic = FullIc::new();
        let proto_chain = vec![(ShapeId(10), 5)];
        ic.add_entry(ShapeId(1), FId(1), 0, proto_chain.clone());

        // Matching chain → hit
        assert_eq!(ic.lookup(ShapeId(1), 0, &proto_chain), Some(FId(1)));

        // Different epoch → miss
        assert_eq!(ic.lookup(ShapeId(1), 1, &proto_chain), None);

        // Different chain → miss
        assert_eq!(ic.lookup(ShapeId(1), 0, &[(ShapeId(11), 5)]), None);
    }

    #[test]
    fn test_ic_invalidate_epoch() {
        let mut ic = FullIc::new();
        ic.add_entry(ShapeId(1), FId(1), 0, vec![]);
        ic.add_entry(ShapeId(2), FId(2), 0, vec![]);

        ic.invalidate_epoch(ShapeId(1), 1);
        assert_eq!(ic.entries.len(), 1);
        assert_eq!(ic.state, IcState::Monomorphic);
    }

    // --- New tests for Phase 7 ---

    #[test]
    fn test_ic_transition_logging() {
        let mut ic = FullIc::new();
        assert_eq!(ic.transition_count(), 0);

        // Uninitialized -> Monomorphic
        ic.add_entry(ShapeId(1), FId(1), 0, vec![]);
        assert_eq!(ic.transition_count(), 1);

        // Monomorphic -> Polymorphic
        ic.add_entry(ShapeId(2), FId(2), 0, vec![]);
        assert_eq!(ic.transition_count(), 2);

        // Check transition log contents
        let log = &ic.transition_log;
        assert_eq!(log.len(), 2);
        assert_eq!(log[0].from, IcState::Uninitialized);
        assert_eq!(log[0].to, IcState::Monomorphic);
        assert_eq!(log[1].from, IcState::Monomorphic);
        assert_eq!(log[1].to, IcState::Polymorphic);
    }

    #[test]
    fn test_ic_megamorphic_transition_logging() {
        let mut ic = FullIc::new();
        for i in 0..17 {
            ic.add_entry(ShapeId(i as u16), FId(i as u32), 0, vec![]);
        }
        assert_eq!(ic.state, IcState::Megamorphic);
        assert!(ic.transition_count() >= 2);
        // Last transition should be to Megamorphic
        let last = ic.transition_log.back().unwrap();
        assert_eq!(last.to, IcState::Megamorphic);
    }

    #[test]
    fn test_ic_invalidation_transition_logging() {
        let mut ic = FullIc::new();
        ic.add_entry(ShapeId(1), FId(1), 0, vec![]);
        let count_before = ic.transition_count();

        ic.invalidate_epoch(ShapeId(1), 1);
        // State changed from Monomorphic to Uninitialized
        assert_eq!(ic.transition_count(), count_before + 1);
        let last = ic.transition_log.back().unwrap();
        assert_eq!(last.from, IcState::Monomorphic);
        assert_eq!(last.to, IcState::Uninitialized);
    }

    #[test]
    fn test_ic_invalidate_all() {
        let mut manager = IcManager::new();
        let ic1 = manager.get_or_create(IcKind::Load, 0);
        ic1.add_entry(ShapeId(1), FId(1), 0, vec![]);
        assert_eq!(ic1.state, IcState::Monomorphic);

        let ic2 = manager.get_or_create(IcKind::Store, 1);
        ic2.add_entry(ShapeId(2), FId(2), 0, vec![]);
        assert_eq!(ic2.state, IcState::Monomorphic);

        manager.invalidate_all();

        assert_eq!(manager.get_ic(0).unwrap().state, IcState::Uninitialized);
        assert_eq!(manager.get_ic(1).unwrap().state, IcState::Uninitialized);
        assert!(manager.get_ic(0).unwrap().mega_table.is_none());
        assert!(manager.get_ic(1).unwrap().mega_table.is_none());
    }

    #[test]
    fn test_ic_stats_collection() {
        let mut manager = IcManager::new();
        let ic = manager.get_or_create(IcKind::Load, 0);
        ic.add_entry(ShapeId(1), FId(1), 0, vec![]);
        // Simulate some hits and misses
        ic.lookup(ShapeId(1), 0, &[]); // hit
        ic.lookup(ShapeId(2), 0, &[]); // miss

        let stats = manager.collect_stats();
        assert_eq!(stats.len(), 1);
        assert_eq!(stats[0].call_site, 0);
        assert_eq!(stats[0].kind, IcKind::Load);
        assert_eq!(stats[0].hits, 1);
        assert_eq!(stats[0].misses, 1);
        assert_eq!(stats[0].hit_rate, 0.5);
        assert_eq!(stats[0].state, IcState::Monomorphic);
    }

    #[test]
    fn test_ic_stats_keyed_kinds() {
        let mut manager = IcManager::new();
        let _ic_load = manager.get_or_create(IcKind::KeyedLoad, 0);
        let _ic_store = manager.get_or_create(IcKind::KeyedStore, 1);

        let stats = manager.collect_stats();
        assert_eq!(stats.len(), 2);
        assert_eq!(stats[0].kind, IcKind::KeyedLoad);
        assert_eq!(stats[1].kind, IcKind::KeyedStore);
    }

    #[test]
    fn test_ic_get_stats() {
        let mut manager = IcManager::new();
        manager.get_or_create(IcKind::Call, 5);
        let stats = manager.get_stats(5);
        assert!(stats.is_some());
        assert_eq!(stats.unwrap().call_site, 5);

        let none = manager.get_stats(999);
        assert!(none.is_none());
    }

    // --- Runtime handler tests ---
    // Every handler below is driven by the guard word a REAL heap object's
    // header carries, allocated through the GC heap's existing path.

    #[test]
    fn test_runtime_ic_miss_load() {
        let mut heap = gc_heap();
        let mut ic = FullIc::new();
        // A real object of shape 11: the guard word its header carries.
        let guard = real_guard_word(&mut heap, 11, 0);
        let target = runtime::ic_miss_load(&mut ic, guard, FId(23));
        assert_ne!(target, FId(0));
        assert_eq!(ic.state, IcState::Monomorphic);
        // The entry records the real observed word, so the fast path hits on
        // it and misses on any other shape's word.
        assert_eq!(ic.entries[0].guard_word, guard);
        assert_eq!(ic.entries[0].shape, ShapeId(11));
        assert_eq!(ic.lookup_guard_word(guard, 0, &[]), Some(target));
    }

    #[test]
    fn test_runtime_ic_miss_store() {
        let mut heap = gc_heap();
        let mut ic = FullIc::new();
        let guard = real_guard_word(&mut heap, 5, 0);
        runtime::ic_miss_store(&mut ic, guard, FId(12));
        assert_eq!(ic.state, IcState::Monomorphic);
        assert!(ic.lookup_guard_word(guard, 0, &[]).is_some());
    }

    #[test]
    fn test_runtime_ic_miss_call() {
        let mut heap = gc_heap();
        let mut ic = FullIc::new();
        // The callee is a real function object: its header's guard word is
        // what the site records, and the handler returns the resolved call
        // target — there is no result VReg to fabricate.
        let guard = real_guard_word(&mut heap, 8, 0);
        let target = runtime::ic_miss_call(&mut ic, guard, FId(31));
        assert_eq!(target, FId(31));
        assert_eq!(ic.state, IcState::Monomorphic);
        assert_eq!(ic.lookup_guard_word(guard, 0, &[]), Some(FId(31)));
    }

    #[test]
    fn test_runtime_ic_miss_keyed_load() {
        let mut heap = gc_heap();
        let mut ic = FullIc::new();
        let guard = real_guard_word(&mut heap, 6, 0);
        let target = runtime::ic_miss_keyed_load(&mut ic, guard, FId(14));
        assert_eq!(target, FId(14));
        assert_eq!(ic.state, IcState::Monomorphic);
    }

    #[test]
    fn test_runtime_ic_miss_keyed_store() {
        let mut heap = gc_heap();
        let mut ic = FullIc::new();
        let guard = real_guard_word(&mut heap, 7, 0);
        runtime::ic_miss_keyed_store(&mut ic, guard, FId(15));
        assert_eq!(ic.state, IcState::Monomorphic);
        assert!(ic.lookup_guard_word(guard, 0, &[]).is_some());
    }

    #[test]
    fn test_runtime_ic_miss_load_transitions_to_megamorphic() {
        let mut heap = gc_heap();
        let mut ic = FullIc::new();
        // Seventeen real shapes: enough to trigger the megamorphic
        // transition, each recorded from a real object header.
        for i in 0..17u16 {
            let guard = real_guard_word(&mut heap, i + 1, 0);
            ic.record(guard, FId(i as u32 + 1), 0, vec![]);
        }
        assert_eq!(ic.state, IcState::Megamorphic);

        // Now a runtime miss on a new real shape goes to the mega table.
        let extra = real_guard_word(&mut heap, 100, 0);
        let target = runtime::ic_miss_load(&mut ic, extra, FId(500));
        assert_ne!(target, FId(0));
        assert_eq!(ic.state, IcState::Megamorphic);
        // The megamorphic probe finds it by the real guard word.
        assert_eq!(ic.lookup_guard_word(extra, 0, &[]), Some(FId(500)));
    }

    #[test]
    fn test_runtime_ic_miss_load_hit_rate() {
        let mut heap = gc_heap();
        let mut ic = FullIc::new();
        let guard = real_guard_word(&mut heap, 11, 0);
        let target = runtime::ic_miss_load(&mut ic, guard, FId(23));

        // Hit: the same real object's guard word.
        assert_eq!(ic.lookup_guard_word(guard, 0, &[]), Some(target));
        // Miss: a different real shape's guard word.
        let other = real_guard_word(&mut heap, 12, 0);
        assert_eq!(ic.lookup_guard_word(other, 0, &[]), None);

        assert_eq!(ic.hit_count.load(Ordering::Relaxed), 1);
        assert_eq!(ic.miss_count.load(Ordering::Relaxed), 1);
        assert!((ic.hit_rate() - 0.5).abs() < f64::EPSILON);
    }

    // --- Real-object IC tests (Phase 2.3) ---
    // These allocate objects with real shapes through the existing
    // allocation path and prove the IC reads the real header word: the right
    // shape hits, a wrong shape misses, and nothing is derived from a VReg.

    #[test]
    fn test_ic_matches_the_real_shape_and_misses_a_wrong_one() {
        let mut heap = gc_heap();
        // Two real objects, two different real shapes.
        let point = real_guard_word(&mut heap, 3, 0);
        let line = real_guard_word(&mut heap, 4, 0);
        assert_eq!(point.shape_id(), 3);
        assert_eq!(line.shape_id(), 4);
        assert_ne!(point, line, "different shapes are different guard words");

        let mut ic = FullIc::new();
        let target = runtime::ic_miss_load(&mut ic, point, FId(70));

        // The right shape hits on the guard word alone.
        assert_eq!(ic.lookup_guard_word(point, 0, &[]), Some(target));
        // The wrong shape misses — the IC read the real headers, so it can
        // tell shape 3 from shape 4.
        assert_eq!(ic.lookup_guard_word(line, 0, &[]), None);
        // A shape no object in this test carries misses too.
        assert_eq!(ic.lookup_guard_word(GuardWord::new(99, 0), 0, &[]), None);
    }

    #[test]
    fn test_ic_is_polymorphic_over_real_shapes() {
        let mut heap = gc_heap();
        let a = real_guard_word(&mut heap, 21, 0);
        let b = real_guard_word(&mut heap, 22, 0);

        let mut ic = FullIc::new();
        runtime::ic_miss_load(&mut ic, a, FId(1));
        runtime::ic_miss_load(&mut ic, b, FId(2));
        assert_eq!(ic.state, IcState::Polymorphic);

        // Both real shapes hit, each with its own target.
        assert_eq!(ic.lookup_guard_word(a, 0, &[]), Some(FId(1)));
        assert_eq!(ic.lookup_guard_word(b, 0, &[]), Some(FId(2)));
        // A third real shape misses.
        let c = real_guard_word(&mut heap, 23, 0);
        assert_eq!(ic.lookup_guard_word(c, 0, &[]), None);
    }

    #[test]
    fn test_ic_distinguishes_element_kinds_in_one_guard_word() {
        let mut heap = gc_heap();
        // An array's shape half is zero and its element kind rides in the
        // flags half-word, so two arrays of different kinds carry different
        // guard words even though their shape halves agree (INVARIANT 8: one
        // compare checks both).
        let smis = real_guard_word(&mut heap, 0, ElemKind::PackedSmi as u16);
        let objs = real_guard_word(&mut heap, 0, ElemKind::PackedObject as u16);
        assert_eq!(smis.shape_id(), 0);
        assert_eq!(objs.shape_id(), 0);
        assert_eq!(smis.elem_kind(), ElemKind::PackedSmi);
        assert_eq!(objs.elem_kind(), ElemKind::PackedObject);
        assert_ne!(smis, objs);

        let mut ic = FullIc::new();
        runtime::ic_miss_load(&mut ic, smis, FId(1));
        assert_eq!(ic.lookup_guard_word(smis, 0, &[]), Some(FId(1)));
        // The object-kind array is a different guard word, so it misses even
        // though the shape halves are equal.
        assert_eq!(ic.lookup_guard_word(objs, 0, &[]), None);
    }

    #[test]
    fn test_ic_megamorphic_lookup_by_real_guard_word() {
        let mut heap = gc_heap();
        let mut ic = FullIc::new();
        let mut words = Vec::new();
        for i in 0..17u16 {
            let w = real_guard_word(&mut heap, i + 1, 0);
            words.push(w);
            runtime::ic_miss_load(&mut ic, w, FId(i as u32 + 1));
        }
        assert_eq!(ic.state, IcState::Megamorphic);
        // Every real shape is still found by its real guard word.
        for (i, w) in words.iter().enumerate() {
            assert_eq!(ic.lookup_guard_word(*w, 0, &[]), Some(FId(i as u32 + 1)));
        }
        // An unrecorded real shape misses.
        let unrecorded = real_guard_word(&mut heap, 200, 0);
        assert_eq!(ic.lookup_guard_word(unrecorded, 0, &[]), None);
    }

    #[test]
    fn test_ic_real_shape_epoch_invalidation() {
        let mut heap = gc_heap();
        let guard = real_guard_word(&mut heap, 9, 0);
        let mut ic = FullIc::new();
        runtime::ic_miss_load(&mut ic, guard, FId(3));

        // The entry is keyed on the epoch it was recorded at: the same real
        // object hits at that epoch, and a lookup at a later one (a prototype
        // mutation advanced the table) misses.
        assert_eq!(ic.lookup_guard_word(guard, 0, &[]), Some(FId(3)));
        assert_eq!(ic.lookup_guard_word(guard, 1, &[]), None);

        // Invalidating the shape drops the entry; the site re-learns on its
        // next miss and the same real object hits again.
        ic.invalidate_epoch(ShapeId(9), 1);
        assert_eq!(ic.entry_count(), 0);
        runtime::ic_miss_load(&mut ic, guard, FId(4));
        assert_eq!(ic.lookup_guard_word(guard, 0, &[]), Some(FId(4)));
    }

    // --- Mega table eviction tests ---

    #[test]
    fn test_mega_table_evict_stale() {
        let mut ic = FullIc::new();
        // Force megamorphic
        for i in 0..17 {
            ic.add_entry(ShapeId(i as u16), FId(i as u32), 0, vec![]);
        }
        assert_eq!(ic.state, IcState::Megamorphic);

        let table = ic.mega_table.as_ref().unwrap();
        let initial_len = table.len();
        assert!(initial_len > 0);

        // Evict with threshold 0 (evict everything older than current age)
        let evicted = ic.evict_stale(0);
        assert!(evicted > 0);

        let table = ic.mega_table.as_ref().unwrap();
        assert!(table.len() < initial_len);
        assert_eq!(ic.eviction_count(), evicted as u32);
    }

    #[test]
    fn test_mega_table_evict_lru() {
        let mut ic = FullIc::new();
        // Force megamorphic
        for i in 0..17 {
            ic.add_entry(ShapeId(i as u16), FId(i as u32), 0, vec![]);
        }
        assert_eq!(ic.state, IcState::Megamorphic);

        let table = ic.mega_table.as_ref().unwrap();
        let initial_len = table.len();

        // Evict 5 oldest entries
        let evicted = ic.evict_lru(5);
        assert_eq!(evicted, 5);

        let table = ic.mega_table.as_ref().unwrap();
        assert_eq!(table.len(), initial_len - 5);
        assert_eq!(ic.eviction_count(), 5);
    }

    #[test]
    fn test_mega_table_evict_lru_more_than_available() {
        let mut ic = FullIc::new();
        for i in 0..17 {
            ic.add_entry(ShapeId(i as u16), FId(i as u32), 0, vec![]);
        }

        let initial_len = {
            let table = ic.mega_table.as_ref().unwrap();
            table.len()
        };

        // Try to evict more than available
        let evicted = ic.evict_lru(initial_len as usize + 100);
        assert_eq!(evicted, initial_len as usize);

        let table = ic.mega_table.as_ref().unwrap();
        assert_eq!(table.len(), 0);
    }

    #[test]
    fn test_mega_table_evict_stale_no_eviction() {
        let mut ic = FullIc::new();
        for i in 0..17 {
            ic.add_entry(ShapeId(i as u16), FId(i as u32), 0, vec![]);
        }

        // Very high threshold - nothing should be evicted
        let evicted = ic.evict_stale(u32::MAX);
        assert_eq!(evicted, 0);
    }

    #[test]
    fn test_mega_table_lookup_refreshes_age() {
        let mut ic = FullIc::new();
        for i in 0..17 {
            ic.add_entry(ShapeId(i as u16), FId(i as u32), 0, vec![]);
        }

        // Look up an entry to refresh its age
        let table = ic.mega_table.as_ref().unwrap();
        let _ = table.lookup(ShapeId(0), 0);

        // The entry should still be there (not evicted by a low threshold)
        let evicted = ic.evict_stale(0);
        // Entry at ShapeId(0) was just accessed, so its age is fresh
        // Other entries may be evicted (16 others have older age)
        assert_eq!(evicted, 16); // All but the accessed one are evicted
    }

    #[test]
    fn test_ic_entry_count_with_mega_table() {
        let mut ic = FullIc::new();
        for i in 0..17 {
            ic.add_entry(ShapeId(i as u16), FId(i as u32), 0, vec![]);
        }
        assert_eq!(ic.state, IcState::Megamorphic);
        // Entry count should reflect mega table entries
        assert!(ic.entry_count() > 0);
    }

    #[test]
    fn test_ic_invalidate_all_resets_counters() {
        let mut ic = FullIc::new();
        ic.add_entry(ShapeId(1), FId(1), 0, vec![]);
        ic.lookup(ShapeId(1), 0, &[]); // hit
        ic.lookup(ShapeId(2), 0, &[]); // miss

        assert!(ic.hit_count.load(Ordering::Relaxed) > 0);
        assert!(ic.miss_count.load(Ordering::Relaxed) > 0);
        assert_eq!(ic.state, IcState::Monomorphic);

        ic.invalidate_all();

        assert_eq!(ic.state, IcState::Uninitialized);
        assert_eq!(ic.hit_count.load(Ordering::Relaxed), 0);
        assert_eq!(ic.miss_count.load(Ordering::Relaxed), 0);
        assert_eq!(ic.entry_count(), 0);
        assert_eq!(ic.transition_count(), 0);
    }

    #[test]
    fn test_ic_transition_log_bounded() {
        let mut ic = FullIc::new();
        // Force many transitions by repeatedly invalidating and re-adding
        for _ in 0..300 {
            ic.add_entry(ShapeId(1), FId(1), 0, vec![]);
            ic.invalidate_all();
        }
        // Log should be bounded at MAX_TRANSITION_LOG
        assert!(ic.transition_log.len() <= MAX_TRANSITION_LOG);
    }

    #[test]
    fn test_ic_all_kinds_stats() {
        let mut manager = IcManager::new();
        manager.get_or_create(IcKind::Load, 0);
        manager.get_or_create(IcKind::Store, 1);
        manager.get_or_create(IcKind::Call, 2);
        manager.get_or_create(IcKind::KeyedLoad, 3);
        manager.get_or_create(IcKind::KeyedStore, 4);
        manager.get_or_create(IcKind::Has, 5);
        manager.get_or_create(IcKind::Delete, 6);

        let stats = manager.collect_stats();
        assert_eq!(stats.len(), 7);
        assert_eq!(stats[0].kind, IcKind::Load);
        assert_eq!(stats[1].kind, IcKind::Store);
        assert_eq!(stats[2].kind, IcKind::Call);
        assert_eq!(stats[3].kind, IcKind::KeyedLoad);
        assert_eq!(stats[4].kind, IcKind::KeyedStore);
        assert_eq!(stats[5].kind, IcKind::Has);
        assert_eq!(stats[6].kind, IcKind::Delete);
    }

    #[test]
    fn test_ic_deterministic() {
        // Same sequence of operations should produce same results
        let mut ic1 = FullIc::new();
        let mut ic2 = FullIc::new();

        for i in 0..10 {
            ic1.add_entry(ShapeId(i as u16), FId((i * 2) as u32), 0, vec![]);
            ic2.add_entry(ShapeId(i as u16), FId((i * 2) as u32), 0, vec![]);
        }

        assert_eq!(ic1.state, ic2.state);
        assert_eq!(ic1.hit_count.load(Ordering::Relaxed), ic2.hit_count.load(Ordering::Relaxed));
        assert_eq!(ic1.miss_count.load(Ordering::Relaxed), ic2.miss_count.load(Ordering::Relaxed));
        assert_eq!(ic1.entry_count(), ic2.entry_count());
    }

    // --- Megamorphic hub: shared bucket + insert memo ---

    #[test]
    fn test_mega_shape_probe_finds_a_recorded_shape() {
        // The shape-keyed probe hashes on the shape half and walks one bucket,
        // not the whole hub. Every shape recorded through the guard-word path
        // must still be found by its shape alone.
        let mut heap = gc_heap();
        let mut ic = FullIc::new();
        for i in 0..17u16 {
            let w = real_guard_word(&mut heap, i + 1, 0);
            runtime::ic_miss_load(&mut ic, w, FId(i as u32 + 1));
        }
        assert_eq!(ic.state, IcState::Megamorphic);
        for i in 0..17u16 {
            assert_eq!(ic.lookup(ShapeId(i + 1), 0, &[]), Some(FId(i as u32 + 1)));
        }
    }

    #[test]
    fn test_mega_insert_memoises_duplicate_records() {
        // Re-recording a word the hub already holds rewrites that node in
        // place: the live count does not grow and the newest target wins.
        let mut ic = FullIc::new();
        for i in 0..17 {
            ic.add_entry(ShapeId(i as u16), FId(i as u32), 0, vec![]);
        }
        assert_eq!(ic.state, IcState::Megamorphic);
        let len_before = ic.mega_table.as_ref().unwrap().len();
        for t in 100..110u32 {
            ic.add_entry(ShapeId(0), FId(t), 0, vec![]);
        }
        let len_after = ic.mega_table.as_ref().unwrap().len();
        assert_eq!(len_after, len_before, "a duplicate record must not grow the hub");
        assert_eq!(ic.lookup(ShapeId(0), 0, &[]), Some(FId(109)));
    }

    #[test]
    fn test_mega_remove_drops_every_word_of_a_shape() {
        // A megamorphic site that saw two element kinds of ONE array shape holds
        // two nodes for that shape (same shape half, different guard words) in
        // the same bucket. A prototype mutation invalidates the shape, and EVERY
        // node of it must go — otherwise a stale target survives the
        // invalidation and the site answers from it (a wrong answer).
        let mut heap = gc_heap();
        let mut ic = FullIc::new();
        for i in 0..17u16 {
            let w = real_guard_word(&mut heap, i + 1, 0);
            runtime::ic_miss_load(&mut ic, w, FId(i as u32 + 1));
        }
        assert_eq!(ic.state, IcState::Megamorphic);

        // Two arrays of shape 0 whose element kinds differ: different guard
        // words, same shape half, so the hub keeps both under shape 0.
        let smi = real_guard_word(&mut heap, 0, ElemKind::PackedSmi as u16);
        let obj = real_guard_word(&mut heap, 0, ElemKind::PackedObject as u16);
        assert_eq!(smi.shape_id(), 0);
        assert_eq!(obj.shape_id(), 0);
        assert_ne!(smi, obj);
        runtime::ic_miss_load(&mut ic, smi, FId(900));
        runtime::ic_miss_load(&mut ic, obj, FId(901));
        assert_eq!(ic.lookup_guard_word(smi, 0, &[]), Some(FId(900)));
        assert_eq!(ic.lookup_guard_word(obj, 0, &[]), Some(FId(901)));

        ic.invalidate_epoch(ShapeId(0), 1);

        // Both words of shape 0 are gone — not just the first one in the chain.
        assert_eq!(ic.lookup_guard_word(smi, 0, &[]), None);
        assert_eq!(ic.lookup_guard_word(obj, 0, &[]), None);
        // The other shapes are untouched by the invalidation.
        assert!(ic.lookup_guard_word(GuardWord::new(3, 0), 0, &[]).is_some());
    }

    #[test]
    fn test_mega_memo_read_through_updates_and_invalidates() {
        // The guard-word probe memoises: a repeat probe answers from the memo, a
        // re-insert of the same word updates the memo's target, and a shape
        // invalidation clears the memo entry so the removed word misses.
        let mut heap = gc_heap();
        let mut ic = FullIc::new();
        for i in 0..17u16 {
            let w = real_guard_word(&mut heap, i + 1, 0);
            runtime::ic_miss_load(&mut ic, w, FId(i as u32 + 1));
        }
        assert_eq!(ic.state, IcState::Megamorphic);
        let w = GuardWord::new(5, 0);
        // First probe (memo already populated at insert) and a repeat: both hit.
        assert_eq!(ic.lookup_guard_word(w, 0, &[]), Some(FId(5)));
        assert_eq!(ic.lookup_guard_word(w, 0, &[]), Some(FId(5)));
        // Re-insert the same word with a new target: the memo must follow it.
        runtime::ic_miss_load(&mut ic, w, FId(555));
        assert_eq!(ic.lookup_guard_word(w, 0, &[]), Some(FId(555)));
        // Invalidate shape 5: its memo slot must be cleared, so the word misses.
        ic.invalidate_epoch(ShapeId(5), 1);
        assert_eq!(ic.lookup_guard_word(w, 0, &[]), None);
        // A different shape is untouched.
        assert!(ic.lookup_guard_word(GuardWord::new(6, 0), 0, &[]).is_some());
    }

}
