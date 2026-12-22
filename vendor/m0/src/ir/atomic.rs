//! Item 6 (stubs.md §3): the memory-model declaration the IR carries
//! *explicitly*.
//!
//! A loop that performs atomic operations has a memory model, and the ordering
//! relations that model implies are facts about the program — not ambient
//! assumptions an analyzer may make. This module is where those facts live:
//! [`Loop::atomics`](crate::ir::Loop::atomics) is a list of [`AtomicFact`]s,
//! each naming one atomic operation, the location it touches, and the
//! [`MemoryOrder`] the source declared for it.
//!
//! ## Why the declaration is in the IR and not in the analyzer
//!
//! `Claim::Ordering` certifies an ordering *relation* between two declared
//! operations. For the checker to re-derive that relation (Invariant A) it must
//! be able to read the declaration from the same IR snapshot the certificate is
//! bound to — the loop file, whose hash the certificate carries. An ambient
//! assumption ("this target is x86, so loads are acquire") would be exactly the
//! trust-me field Corollary A1 forbids: it would let a certificate assert an
//! ordering the carried program never declared.
//!
//! ## What an `AtomicFact` does and does not say
//!
//! A fact says: *this operation, at this location, was declared with this
//! ordering*. It does **not** say the program is correctly synchronized —
//! proving that needs value-flow analysis (which store's value a load reads),
//! which this IR does not model. `Claim::Ordering` therefore certifies the
//! ordering *requirement* the declared pair induces, nothing more. See
//! [`verify_ordering_claim`].

use serde::{Deserialize, Serialize};

/// The memory ordering declared for an atomic operation.
///
/// The vocabulary is the C/C++11 one minus `consume` (which the standard itself
/// deprecates in favour of `Dependency`-style dependency ordering) — the six
/// relations a source program can actually declare.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MemoryOrder {
    /// No ordering constraint: the operation is atomic but unordered.
    Relaxed,
    /// Acquire: synchronizes with a release operation.
    Acquire,
    /// Release: synchronizes with an acquire operation.
    Release,
    /// Both acquire and release.
    AcqRel,
    /// Sequential consistency: a single total order over all SC operations.
    SeqCst,
    /// Data-dependency ordering (dependency-ordered before).
    Dependency,
}

impl MemoryOrder {
    /// Is this ordering at least as strong as `Acquire`?
    ///
    /// `Relaxed` and `Dependency` are not: neither establishes the
    /// synchronizes-with edge an acquire load needs.
    pub fn acquires(self) -> bool {
        matches!(self, MemoryOrder::Acquire | MemoryOrder::AcqRel | MemoryOrder::SeqCst)
    }

    /// Is this ordering at least as strong as `Release`?
    pub fn releases(self) -> bool {
        matches!(self, MemoryOrder::Release | MemoryOrder::AcqRel | MemoryOrder::SeqCst)
    }
}

/// The kind of atomic operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AtomicOp {
    /// An atomic load.
    Load,
    /// An atomic store.
    Store,
    /// An atomic read-modify-write (fetch_add, compare_exchange, …).
    Rmw,
}

/// One declared atomic operation.
///
/// The location is the same affine form an [`Access`](crate::ir::Access) uses —
/// `index · iv + offset` over the loop's IVs — so a fact names a location the
/// checker can evaluate without a new addressing vocabulary. `index` therefore
/// has one coefficient per IV, exactly as `Access::index` does.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AtomicFact {
    /// The base the operation touches (an array or object name).
    pub base: String,
    /// Affine coefficients over the loop's IVs; arity matches `Loop::depth`.
    pub index: Vec<i64>,
    /// Constant term of the location.
    pub offset: i64,
    /// Load, store, or read-modify-write.
    pub op: AtomicOp,
    /// The ordering the source declared for this operation.
    pub ordering: MemoryOrder,
}

impl AtomicFact {
    /// A load at `index · iv + offset` on `base` with `ordering`.
    pub fn load(base: impl Into<String>, index: Vec<i64>, offset: i64, ordering: MemoryOrder) -> Self {
        AtomicFact { base: base.into(), index, offset, op: AtomicOp::Load, ordering }
    }

    /// A store at `index · iv + offset` on `base` with `ordering`.
    pub fn store(base: impl Into<String>, index: Vec<i64>, offset: i64, ordering: MemoryOrder) -> Self {
        AtomicFact { base: base.into(), index, offset, op: AtomicOp::Store, ordering }
    }

    /// Do two facts name the same location?
    ///
    /// Equality of the affine form, not of the operations: a release store and
    /// an acquire load on `flag[0]` are the same location even though one
    /// writes and one reads. No arithmetic is performed, so there is nothing to
    /// overflow; the comparison is structural.
    pub fn same_location(&self, other: &AtomicFact) -> bool {
        self.base == other.base && self.index == other.index && self.offset == other.offset
    }
}

/// Re-derive the ordering relation a claimed pair of atomic facts induces.
///
/// This is the checker-side predicate for [`Claim::Ordering`](crate::certificate::Claim::Ordering).
/// Everything it checks is read from the *declared* facts; nothing in the claim
/// beyond the pair indices and the claimed kind is believed.
///
/// The relation it re-derives is the release-store/acquire-load pair:
///
/// 1. `pair = (s, l)` names two *distinct* facts, with the store **before** the
///    load in the declared order. A load that precedes the store cannot read
///    the value that store publishes, so the reverse order is refused rather
///    than assumed.
/// 2. `atomics[s]` is a `Store` whose declared ordering is exactly `kind`, and
///    `kind` is a releasing ordering (`Release`/`AcqRel`/`SeqCst`).
/// 3. `atomics[l]` is a `Load` whose declared ordering is at least acquire.
/// 4. The two facts name the same location.
///
/// When all four hold, the declared pair induces the release/acquire
/// synchronizes-with relation the claim names. When any fails, the claim is
/// refused: a mismatched or absent declaration is a rejection, never a
/// fall-back to an ambient memory model.
///
/// # Soundness boundary
///
/// The predicate certifies the ordering *requirement* the declarations induce.
/// It does not prove the program is data-race-free, nor that the load actually
/// reads the store's value — that is value-flow analysis this IR does not
/// model, and claiming it would be a guess.
pub fn verify_ordering_claim(
    kind: MemoryOrder,
    pair: (usize, usize),
    atomics: &[AtomicFact],
) -> Result<(), String> {
    let (s, l) = pair;
    if s == l {
        return Err("ordering pair names the same fact twice".into());
    }
    // The store must precede the load in the declared statement order.
    if s > l {
        return Err(format!(
            "ordering pair ({s}, {l}) has the load before the store"
        ));
    }
    let store = atomics
        .get(s)
        .ok_or_else(|| format!("ordering pair store index {s} is outside the declared atomics"))?;
    let load = atomics
        .get(l)
        .ok_or_else(|| format!("ordering pair load index {l} is outside the declared atomics"))?;
    if store.op != AtomicOp::Store {
        return Err(format!("atomic fact {s} is a {:?}, not a store", store.op));
    }
    if load.op != AtomicOp::Load {
        return Err(format!("atomic fact {l} is a {:?}, not a load", load.op));
    }
    if !kind.releases() {
        return Err(format!("claimed ordering {kind:?} is not a releasing ordering"));
    }
    if store.ordering != kind {
        return Err(format!(
            "claimed ordering {kind:?} but the store declares {:?}",
            store.ordering
        ));
    }
    if !load.ordering.acquires() {
        return Err(format!(
            "the load declares {:?}, which is not at least acquire",
            load.ordering
        ));
    }
    if !store.same_location(load) {
        return Err(format!(
            "store {} and load {} do not name the same location",
            s, l
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orderings_serialize_lowercase() {
        // The wire form is part of the artifact contract: `Claim::Ordering`
        // carries these values, and SPP reads them.
        for (o, s) in [
            (MemoryOrder::Relaxed, "\"relaxed\""),
            (MemoryOrder::Acquire, "\"acquire\""),
            (MemoryOrder::Release, "\"release\""),
            (MemoryOrder::AcqRel, "\"acqrel\""),
            (MemoryOrder::SeqCst, "\"seqcst\""),
            (MemoryOrder::Dependency, "\"dependency\""),
        ] {
            assert_eq!(serde_json::to_string(&o).unwrap(), s);
            assert_eq!(serde_json::from_str::<MemoryOrder>(s).unwrap(), o);
        }
    }

    #[test]
    fn atomic_fact_round_trips() {
        let f = AtomicFact::store("flag", vec![0], 0, MemoryOrder::Release);
        let json = serde_json::to_string(&f).unwrap();
        let back: AtomicFact = serde_json::from_str(&json).unwrap();
        assert_eq!(back, f);
        let rmw = AtomicFact {
            base: "counter".into(),
            index: vec![1],
            offset: 8,
            op: AtomicOp::Rmw,
            ordering: MemoryOrder::AcqRel,
        };
        let back: AtomicFact = serde_json::from_str(&serde_json::to_string(&rmw).unwrap()).unwrap();
        assert_eq!(back, rmw);
    }

    #[test]
    fn same_location_ignores_the_operation() {
        let s = AtomicFact::store("flag", vec![0], 0, MemoryOrder::Release);
        let l = AtomicFact::load("flag", vec![0], 0, MemoryOrder::Acquire);
        assert!(s.same_location(&l), "a store and a load of flag[0] share a location");
        assert!(!s.same_location(&AtomicFact::load("flag", vec![1], 0, MemoryOrder::Acquire)));
        assert!(!s.same_location(&AtomicFact::load("flag", vec![0], 1, MemoryOrder::Acquire)));
        assert!(!s.same_location(&AtomicFact::load("other", vec![0], 0, MemoryOrder::Acquire)));
    }

    #[test]
    fn strength_is_monotone_in_the_lattice() {
        assert!(!MemoryOrder::Relaxed.acquires());
        assert!(!MemoryOrder::Relaxed.releases());
        assert!(!MemoryOrder::Dependency.acquires());
        assert!(!MemoryOrder::Dependency.releases());
        for o in [MemoryOrder::Acquire, MemoryOrder::AcqRel, MemoryOrder::SeqCst] {
            assert!(o.acquires(), "{o:?}");
        }
        for o in [MemoryOrder::Release, MemoryOrder::AcqRel, MemoryOrder::SeqCst] {
            assert!(o.releases(), "{o:?}");
        }
    }

    fn pair_loop() -> Vec<AtomicFact> {
        vec![
            AtomicFact::store("flag", vec![0], 0, MemoryOrder::Release),
            AtomicFact::load("flag", vec![0], 0, MemoryOrder::Acquire),
        ]
    }

    #[test]
    fn the_canonical_pair_is_accepted() {
        assert!(verify_ordering_claim(MemoryOrder::Release, (0, 1), &pair_loop()).is_ok());
    }

    #[test]
    fn a_seqcst_pair_is_accepted() {
        let a = vec![
            AtomicFact::store("flag", vec![0], 0, MemoryOrder::SeqCst),
            AtomicFact::load("flag", vec![0], 0, MemoryOrder::SeqCst),
        ];
        assert!(verify_ordering_claim(MemoryOrder::SeqCst, (0, 1), &a).is_ok());
    }

    #[test]
    fn a_reversed_pair_is_refused() {
        // The load precedes the store: it cannot read what the store publishes.
        let e = verify_ordering_claim(MemoryOrder::Release, (1, 0), &pair_loop()).unwrap_err();
        assert!(e.contains("load before the store"), "{e}");
    }

    #[test]
    fn a_claim_that_disagrees_with_the_declaration_is_refused() {
        // The store declares Release; claim Relaxed.
        let e = verify_ordering_claim(MemoryOrder::Relaxed, (0, 1), &pair_loop()).unwrap_err();
        assert!(e.contains("not a releasing ordering"), "{e}");
        // The store declares Release; claim SeqCst.
        let e = verify_ordering_claim(MemoryOrder::SeqCst, (0, 1), &pair_loop()).unwrap_err();
        assert!(e.contains("but the store declares"), "{e}");
    }

    #[test]
    fn a_load_that_is_not_acquire_is_refused() {
        let a = vec![
            AtomicFact::store("flag", vec![0], 0, MemoryOrder::Release),
            AtomicFact::load("flag", vec![0], 0, MemoryOrder::Relaxed),
        ];
        let e = verify_ordering_claim(MemoryOrder::Release, (0, 1), &a).unwrap_err();
        assert!(e.contains("not at least acquire"), "{e}");
    }

    #[test]
    fn different_locations_are_refused() {
        let a = vec![
            AtomicFact::store("flag", vec![0], 0, MemoryOrder::Release),
            AtomicFact::load("data", vec![0], 0, MemoryOrder::Acquire),
        ];
        let e = verify_ordering_claim(MemoryOrder::Release, (0, 1), &a).unwrap_err();
        assert!(e.contains("same location"), "{e}");
    }

    #[test]
    fn absent_facts_are_refused() {
        let e = verify_ordering_claim(MemoryOrder::Release, (0, 5), &pair_loop()).unwrap_err();
        assert!(e.contains("outside the declared atomics"), "{e}");
        // An empty declaration cannot witness any relation.
        let e = verify_ordering_claim(MemoryOrder::Release, (0, 1), &[]).unwrap_err();
        assert!(e.contains("outside the declared atomics"), "{e}");
    }

    #[test]
    fn a_load_load_or_store_store_pair_is_refused() {
        let a = vec![
            AtomicFact::load("flag", vec![0], 0, MemoryOrder::Acquire),
            AtomicFact::load("flag", vec![0], 0, MemoryOrder::Acquire),
        ];
        let e = verify_ordering_claim(MemoryOrder::Release, (0, 1), &a).unwrap_err();
        assert!(e.contains("not a store"), "{e}");
        let b = vec![
            AtomicFact::store("flag", vec![0], 0, MemoryOrder::Release),
            AtomicFact::store("flag", vec![0], 0, MemoryOrder::Release),
        ];
        let e = verify_ordering_claim(MemoryOrder::Release, (0, 1), &b).unwrap_err();
        assert!(e.contains("not a load"), "{e}");
    }

    #[test]
    fn a_pair_indexing_the_same_fact_twice_is_refused() {
        let e = verify_ordering_claim(MemoryOrder::Release, (1, 1), &pair_loop()).unwrap_err();
        assert!(e.contains("same fact twice"), "{e}");
    }
}
