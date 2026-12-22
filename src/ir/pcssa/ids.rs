//! PC-SSA stable identifiers — Phase A1.1 (pc_ssa.md Document 1 §1, §2.1).
//!
//! Every value, instruction, block, edge, φ-node, parameter, constant, and
//! definition in PC-SSA carries a unique, stable ID. IDs are allocated
//! monotonically from an [`IdArena`] and are **never reused**: when an edge
//! is removed its [`EdgeId`] is retired permanently (pc_ssa.md §2.2:
//! "When an edge is removed, its `EdgeId` is retired permanently").
//!
//! These IDs are distinct from the existing `VReg`/`BId`/`FId` newtypes in
//! `crate::ssa::braun` (which stay untouched — migration-matrix row:
//! `ssa/braun.rs` → Reuse/Evolve → `pcssa/builder.rs`).
//!
//! All ID types derive `serde::Serialize`/`serde::Deserialize`: bincode
//! serialization of the artifact format (Phase 9) goes through them.

use std::marker::PhantomData;

/// Construction/extraction trait for the PC-SSA newtype IDs, so [`IdArena`]
/// can stay generic over the ID type it allocates.
pub trait IdNew: Copy {
    /// Wrap a raw `u32` into the newtype.
    fn from_raw(raw: u32) -> Self;
    /// Unwrap the newtype back to its raw `u32`.
    fn raw(self) -> u32;
}

/// SSA value ID — every value is defined exactly once (pc_ssa.md §1.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub struct ValueId(pub u32);

/// Instruction ID — unique and stable for the lifetime of the module (pc_ssa.md §1.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub struct InstId(pub u32);

/// Basic-block ID (pc_ssa.md §1.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub struct BlockId(pub u32);

/// CFG edge ID — **never reused after retirement** (pc_ssa.md §2.1/§2.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub struct EdgeId(pub u32);

/// φ-node ID (pc_ssa.md §1.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub struct PhiId(pub u32);

/// Function-parameter ID (an entry definition, pc_ssa.md errata C).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct ParamId(pub u32);

/// Constant-pool ID.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub struct ConstantId(pub u32);

/// Entry-definition ID — the initial definition of a source variable at
/// function entry (`undefined` for `var`, `TDZSentinel` for `let`/`const`,
/// the parameter value for parameters; pc_ssa.md §3.1, errata C).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct EntryDefId(pub u32);

/// Internal-definition ID — IR-only definitions that are not ordinary
/// instructions (e.g. `InternalUnreachableValue`, pc_ssa.md §3.2, errata C).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct InternalDefId(pub u32);

macro_rules! impl_id_new {
    ($($name:ident),* $(,)?) => {
        $(
            impl IdNew for $name {
                #[inline]
                fn from_raw(raw: u32) -> Self { $name(raw) }
                #[inline]
                fn raw(self) -> u32 { self.0 }
            }
        )*
    };
}

impl_id_new!(
    ValueId, InstId, BlockId, EdgeId, PhiId, ParamId, ConstantId, EntryDefId, InternalDefId,
);

/// Monotonic ID allocator with retirement tracking.
///
/// `alloc` hands out IDs in strictly increasing order and never reuses one,
/// even after it is retired. Retirement only *records* that the ID's object
/// (typically an edge) has been removed, so the structural verifier can
/// reject dangling references to it (pc_ssa.md §2.2). Instantiated with
/// [`EdgeId`] this is the edge arena whose retired IDs are never reused.
pub struct IdArena<T: IdNew> {
    /// Raw value of the next ID `alloc` will hand out; also the count of IDs
    /// ever allocated.
    next: u32,
    /// `retired[raw]` is true once that ID has been retired. Indexed by raw
    /// ID, so it grows in lockstep with `next` and lookups are O(1).
    retired: Vec<bool>,
    _marker: PhantomData<T>,
}

impl<T: IdNew> IdArena<T> {
    pub fn new() -> Self {
        Self { next: 0, retired: Vec::new(), _marker: PhantomData }
    }

    /// Allocate the next ID. Monotonic; never reused, even after retirement.
    pub fn alloc(&mut self) -> T {
        let id = T::from_raw(self.next);
        self.next += 1;
        self.retired.push(false);
        id
    }

    /// Raw value of the next ID `alloc` will hand out.
    pub fn next_raw(&self) -> u32 {
        self.next
    }

    /// Number of IDs ever allocated.
    pub fn len(&self) -> u32 {
        self.next
    }

    pub fn is_empty(&self) -> bool {
        self.next == 0
    }

    /// Has this ID ever been allocated?
    pub fn is_allocated(&self, id: T) -> bool {
        id.raw() < self.next
    }

    /// Retire an allocated ID. Returns `false` (changing nothing) if the ID
    /// was never allocated or is already retired.
    pub fn retire(&mut self, id: T) -> bool {
        let raw = id.raw();
        if raw >= self.next || self.retired[raw as usize] {
            return false;
        }
        self.retired[raw as usize] = true;
        true
    }

    /// Is this ID allocated and retired?
    pub fn is_retired(&self, id: T) -> bool {
        let raw = id.raw();
        raw < self.next && self.retired[raw as usize]
    }

    /// Number of retired IDs.
    pub fn retired_count(&self) -> usize {
        self.retired.iter().filter(|&&r| r).count()
    }

    /// Allocated but not retired.
    pub fn live_count(&self) -> usize {
        self.retired.len() - self.retired_count()
    }
}

impl<T: IdNew> Default for IdArena<T> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn arena_allocates_monotonically() {
        let mut arena: IdArena<ValueId> = IdArena::new();
        assert!(arena.is_empty());
        let a = arena.alloc();
        let b = arena.alloc();
        let c = arena.alloc();
        assert_eq!(a, ValueId(0));
        assert!(a < b && b < c, "IDs must be totally ordered and increasing");
        assert_eq!(arena.len(), 3);
        assert_eq!(arena.next_raw(), 3);
        assert!(arena.is_allocated(c));
        assert!(!arena.is_allocated(ValueId(3)));
    }

    #[test]
    fn edge_id_retirement_is_tracked() {
        let mut arena: IdArena<EdgeId> = IdArena::new();
        let e0 = arena.alloc();
        let e1 = arena.alloc();
        let e2 = arena.alloc();
        assert!(!arena.is_retired(e0));
        assert!(arena.retire(e1), "first retire of an allocated ID succeeds");
        assert!(arena.is_retired(e1));
        assert!(!arena.is_retired(e0));
        assert!(!arena.is_retired(e2));
        assert_eq!(arena.retired_count(), 1);
        assert_eq!(arena.live_count(), 2);
        // Retiring twice is a no-op that reports false.
        assert!(!arena.retire(e1));
        assert_eq!(arena.retired_count(), 1);
        // Retiring a never-allocated ID fails and changes nothing.
        assert!(!arena.retire(EdgeId(99)));
        assert!(!arena.is_retired(EdgeId(99)));
        // Allocation continues monotonically after a retirement — no reuse.
        let e3 = arena.alloc();
        assert_eq!(e3, EdgeId(3));
        assert!(!arena.is_retired(e3));
        assert_eq!(arena.live_count(), 3);
    }

    #[test]
    fn ten_k_edges_added_and_removed_never_reuse_an_id() {
        let mut arena: IdArena<EdgeId> = IdArena::new();
        let mut seen: HashSet<EdgeId> = HashSet::new();
        for _ in 0..10_000 {
            let e = arena.alloc();
            assert!(seen.insert(e), "EdgeId reused after retirement: {:?}", e);
            assert!(arena.retire(e));
            assert!(arena.is_retired(e));
        }
        assert_eq!(seen.len(), 10_000);
        assert_eq!(arena.len(), 10_000);
        assert_eq!(arena.retired_count(), 10_000);
        assert_eq!(arena.live_count(), 0);
        // A fresh allocation after 10k add/removes is still a fresh ID.
        let e = arena.alloc();
        assert_eq!(e, EdgeId(10_000));
        assert!(!seen.contains(&e));
        assert!(!arena.is_retired(e));
    }

    #[test]
    fn ids_round_trip_through_bincode() {
        let v = ValueId(1);
        let bytes = bincode::serialize(&v).expect("serialize");
        let back: ValueId = bincode::deserialize(&bytes).expect("deserialize");
        assert_eq!(back, v);

        let e = EdgeId(4);
        let bytes = bincode::serialize(&e).expect("serialize");
        let back: EdgeId = bincode::deserialize(&bytes).expect("deserialize");
        assert_eq!(back, e);

        let d = InternalDefId(9);
        let bytes = bincode::serialize(&d).expect("serialize");
        let back: InternalDefId = bincode::deserialize(&bytes).expect("deserialize");
        assert_eq!(back, d);
    }
}
