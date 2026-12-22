//! Transitive dependency hashes — BASELINE Phase 9.1 (FINAL.md §11, F6).
//!
//! A package's world hash has to cover the whole call graph, not just the
//! function being loaded: a callee's summary can change without the caller's
//! source changing, so the caller's cached native code is stale even though
//! its own bytes are identical.
//!
//! [`SummaryPackage::transitive_hash`] is that hash for one function: blake3
//! over the function's own record hash plus the record hash of every function
//! reachable from it through the call graph, walked in a deterministic order
//! and made cycle-safe by a visited set (recursion is legal; a cycle must
//! terminate and produce the same bytes every time).
//!
//! Two properties are deliberate:
//!
//! * **It covers the closure, not the package.** An unrelated function's
//!   summary moving does not change this function's transitive hash, so a
//!   whole-program rebuild is not forced by an edit that cannot affect it
//!   (F6: a transitive world match must not discard unrelated functions).
//!   [`SummaryPackage::world_hash`] is the whole-program identity for callers
//!   that want one.
//! * **It is content, never identity.** Nodes are keyed by [`FuncId`] and
//!   hashed by their canonical record bytes; no pointer, address or
//!   process-local id enters the hash, so two processes that agree on content
//!   agree on the hash.
//!
//! A closure that names a callee with no summary in the package is an error,
//! not a hole: the hash cannot cover what it cannot see, so the caller must
//! decline rather than assume.

use super::canonical::{record_hash, SummaryRecord};
use super::world_match::{LoadingWorld, WorldVerdict};
use crate::ir::facts::grammar::FuncId;
use std::collections::{BTreeMap, BTreeSet};

/// Domain separator of the per-function transitive hash.
pub const TRANSITIVE_HASH_DOMAIN: &[u8] = b"jx-transitive-summary-v1";

/// Domain separator of the whole-package world hash.
pub const PACKAGE_WORLD_HASH_DOMAIN: &[u8] = b"jx-package-world-v1";

/// Why a transitive hash could not be computed or did not verify.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TransitiveHashError {
    /// A callee named by the closure has no summary in the package.
    MissingSummary(FuncId),
    /// The recorded hash is not the hash of the closure (a stale artifact).
    Stale {
        func: FuncId,
        expected: [u8; 32],
        found: [u8; 32],
    },
}

impl std::fmt::Display for TransitiveHashError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TransitiveHashError::MissingSummary(id) => {
                write!(f, "callee {:?} has no summary in the package", id)
            }
            TransitiveHashError::Stale { func, .. } => {
                write!(f, "stale transitive hash for {:?}", func)
            }
        }
    }
}

impl std::error::Error for TransitiveHashError {}

/// A whole-program summary package: one record per function plus the call-graph
/// edges between them.
///
/// Every collection is a `BTreeMap`/`BTreeSet`, so iteration order — and
/// therefore every hash derived from this package — is the same in any process.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SummaryPackage {
    pub records: BTreeMap<FuncId, SummaryRecord>,
    pub edges: BTreeMap<FuncId, BTreeSet<FuncId>>,
}

impl SummaryPackage {
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert a record. Its `callees` become the outgoing edges, so the package
    /// cannot disagree with the summaries it carries.
    pub fn insert(&mut self, rec: SummaryRecord) {
        let id = rec.func_id;
        let callees: BTreeSet<FuncId> = rec.callees.iter().copied().collect();
        self.edges.insert(id, callees);
        self.records.insert(id, rec);
    }

    /// Record one extra call edge (a callee with no summary of its own).
    pub fn add_edge(&mut self, from: FuncId, to: FuncId) {
        self.edges.entry(from).or_default().insert(to);
    }

    pub fn record(&self, f: FuncId) -> Option<&SummaryRecord> {
        self.records.get(&f)
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// The direct callees of `f`, in deterministic id order.
    pub fn callees(&self, f: FuncId) -> impl Iterator<Item = FuncId> + '_ {
        self.edges.get(&f).into_iter().flatten().copied()
    }

    /// Every function reachable from `root` (inclusive), cycle-safe.
    pub fn reachable(&self, root: FuncId) -> BTreeSet<FuncId> {
        let mut seen: BTreeSet<FuncId> = BTreeSet::new();
        let mut stack = vec![root];
        while let Some(f) = stack.pop() {
            if !seen.insert(f) {
                continue;
            }
            for c in self.callees(f) {
                if !seen.contains(&c) {
                    stack.push(c);
                }
            }
        }
        seen
    }

    /// Does the call graph contain a cycle? (Diagnostic: recursion is legal, so
    /// this is reported, never treated as an error by the hash.)
    pub fn has_cycle(&self) -> bool {
        #[derive(Clone, Copy, PartialEq)]
        enum Mark {
            White,
            Grey,
            Black,
        }
        let mut mark: BTreeMap<FuncId, Mark> = BTreeMap::new();
        for f in self.records.keys() {
            mark.insert(*f, Mark::White);
        }
        for f in self.edges.keys() {
            mark.entry(*f).or_insert(Mark::White);
        }
        // Iterative DFS with an explicit stack so a deep graph cannot overflow.
        for start in mark.keys().copied().collect::<Vec<_>>() {
            if mark.get(&start) != Some(&Mark::White) {
                continue;
            }
            let mut stack: Vec<(FuncId, Vec<FuncId>)> = vec![(start, self.sorted_callees(start))];
            mark.insert(start, Mark::Grey);
            while let Some((node, mut kids)) = stack.pop() {
                if let Some(k) = kids.pop() {
                    stack.push((node, kids));
                    match mark.get(&k).copied().unwrap_or(Mark::White) {
                        Mark::White => {
                            mark.insert(k, Mark::Grey);
                            stack.push((k, self.sorted_callees(k)));
                        }
                        Mark::Grey => return true,
                        Mark::Black => {}
                    }
                } else {
                    mark.insert(node, Mark::Black);
                }
            }
        }
        false
    }

    fn sorted_callees(&self, f: FuncId) -> Vec<FuncId> {
        let mut v: Vec<FuncId> = self.callees(f).collect();
        v.sort_by_key(|c| c.0);
        v
    }

    /// blake3 over this function's record hash and every reachable callee's, in
    /// sorted id order, plus the edges among them.
    ///
    /// Cycle-safe (each node is hashed once) and deterministic (sorted order,
    /// canonical record bytes).
    pub fn transitive_hash(&self, root: FuncId) -> Result<[u8; 32], TransitiveHashError> {
        let closure = self.reachable(root);
        for f in &closure {
            if self.records.get(f).is_none() {
                return Err(TransitiveHashError::MissingSummary(*f));
            }
        }
        Ok(self.hash_closure(root, &closure))
    }

    fn hash_closure(&self, root: FuncId, closure: &BTreeSet<FuncId>) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(TRANSITIVE_HASH_DOMAIN);
        h.update(&(root.0 as u64).to_le_bytes());
        h.update(&(closure.len() as u64).to_le_bytes());
        for f in closure {
            let rec = &self.records[f];
            h.update(&(f.0 as u64).to_le_bytes());
            h.update(&record_hash(rec));
        }
        // The edges among the closure, so a changed call graph is a changed
        // hash even when every record is byte-identical.
        let mut edge_count: u64 = 0;
        let mut edge_bytes: Vec<u8> = Vec::new();
        for f in closure {
            for c in self.sorted_callees(*f) {
                if !closure.contains(&c) {
                    continue;
                }
                edge_bytes.extend_from_slice(&(f.0 as u64).to_le_bytes());
                edge_bytes.extend_from_slice(&(c.0 as u64).to_le_bytes());
                edge_count += 1;
            }
        }
        h.update(&edge_count.to_le_bytes());
        h.update(&edge_bytes);
        *h.finalize().as_bytes()
    }

    /// Verify a recorded transitive hash against the package.
    pub fn verify_transitive_hash(
        &self,
        root: FuncId,
        claimed: [u8; 32],
    ) -> Result<(), TransitiveHashError> {
        let actual = self.transitive_hash(root)?;
        if actual != claimed {
            return Err(TransitiveHashError::Stale {
                func: root,
                expected: claimed,
                found: actual,
            });
        }
        Ok(())
    }

    /// The whole-package world hash: every record in the package plus every
    /// edge between them. This is the program identity; use
    /// [`SummaryPackage::transitive_hash`] when only one function's closure
    /// matters.
    pub fn world_hash(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(PACKAGE_WORLD_HASH_DOMAIN);
        h.update(&(self.records.len() as u64).to_le_bytes());
        for (f, rec) in &self.records {
            h.update(&(f.0 as u64).to_le_bytes());
            h.update(&record_hash(rec));
        }
        let mut edge_count: u64 = 0;
        let mut edge_bytes: Vec<u8> = Vec::new();
        for (f, callees) in &self.edges {
            for c in callees {
                edge_bytes.extend_from_slice(&(f.0 as u64).to_le_bytes());
                edge_bytes.extend_from_slice(&(c.0 as u64).to_le_bytes());
                edge_count += 1;
            }
        }
        h.update(&edge_count.to_le_bytes());
        h.update(&edge_bytes);
        *h.finalize().as_bytes()
    }

    /// The sorted, deduplicated set of record hashes reachable from `root`
    /// (inclusive) — the transitive dependency manifest an artifact records
    /// (FINAL.md §11).
    pub fn transitive_dep_hashes(&self, root: FuncId) -> Vec<[u8; 32]> {
        let mut hs: Vec<[u8; 32]> = self
            .reachable(root)
            .into_iter()
            .filter_map(|f| self.records.get(&f))
            .map(record_hash)
            .collect();
        hs.sort_unstable();
        hs.dedup();
        hs
    }

    /// Per-function world verdicts for the whole package (F6: nothing dropped).
    pub fn world_verdicts(&self, world: &LoadingWorld) -> BTreeMap<FuncId, WorldVerdict> {
        self.records
            .iter()
            .map(|(f, r)| (*f, super::world_match::match_summary_world(&r.world, world)))
            .collect()
    }
}

/// Convenience free function: the transitive hash of `root` in `pkg`.
pub fn compute_transitive_hash_of(
    pkg: &SummaryPackage,
    root: FuncId,
) -> Result<[u8; 32], TransitiveHashError> {
    pkg.transitive_hash(root)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::pcssa::effects::EffectSummary;
    use crate::ir::summary::canonical::{SummaryExtras, SummaryRecord};
    use crate::ir::summary::serialize::FunctionSummary;
    use crate::ir::summary::world_match::WorldDeps;
    use crate::ir::types::Type;

    fn summary(id: u32, name: &str, callees: Vec<FuncId>) -> SummaryRecord {
        let plain = FunctionSummary {
            func_id: FuncId(id),
            name: name.to_string(),
            param_types: vec![Type::F64],
            return_type: Type::F64,
            effects: EffectSummary::pure(),
            facts: Vec::new(),
            bytecode_hash: [id as u8; 32],
            summary_hash: [0u8; 32],
        };
        let mut rec = SummaryRecord::from_summary(
            &plain,
            &SummaryExtras {
                callees,
                code_size_estimate: 128 * id as u64,
                world: WorldDeps::current(),
            },
        );
        rec.seal();
        rec
    }

    fn chain() -> SummaryPackage {
        let mut p = SummaryPackage::new();
        p.insert(summary(1, "a", vec![FuncId(2)]));
        p.insert(summary(2, "b", vec![FuncId(3)]));
        p.insert(summary(3, "c", vec![]));
        p
    }

    #[test]
    fn the_hash_covers_the_whole_closure() {
        let p = chain();
        let h1 = p.transitive_hash(FuncId(1)).unwrap();
        let h3 = p.transitive_hash(FuncId(3)).unwrap();
        assert_ne!(h1, h3);
        // A leaf's closure is just itself.
        assert_eq!(p.transitive_dep_hashes(FuncId(3)).len(), 1);
        assert_eq!(p.transitive_dep_hashes(FuncId(1)).len(), 3);
    }

    #[test]
    fn a_callee_summary_change_moves_the_callers_hash() {
        let mut p = chain();
        let before = p.transitive_hash(FuncId(1)).unwrap();
        let mut c = p.record(FuncId(3)).unwrap().clone();
        c.code_size_estimate += 1;
        c.seal();
        p.insert(c);
        assert_ne!(before, p.transitive_hash(FuncId(1)).unwrap());
        // ...and the leaf's own hash moved too.
        assert_ne!(before, p.transitive_hash(FuncId(3)).unwrap());
    }

    #[test]
    fn an_unrelated_function_does_not_move_the_hash() {
        let mut p = chain();
        let before = p.transitive_hash(FuncId(1)).unwrap();
        p.insert(summary(99, "unrelated", vec![]));
        assert_eq!(before, p.transitive_hash(FuncId(1)).unwrap());
        // The package identity does move: it is the whole program.
        assert_ne!(p.world_hash(), SummaryPackage::new().world_hash());
    }

    #[test]
    fn a_cycle_terminates_and_is_stable() {
        let mut p = SummaryPackage::new();
        p.insert(summary(1, "a", vec![FuncId(2)]));
        p.insert(summary(2, "b", vec![FuncId(1)])); // mutual recursion
        assert!(p.has_cycle());
        let h1 = p.transitive_hash(FuncId(1)).unwrap();
        let h2 = p.transitive_hash(FuncId(1)).unwrap();
        assert_eq!(h1, h2);
        assert_eq!(p.transitive_dep_hashes(FuncId(1)).len(), 2);
        // A self-recursive function is its own closure.
        let mut q = SummaryPackage::new();
        q.insert(summary(5, "self", vec![FuncId(5)]));
        assert!(q.has_cycle());
        assert_eq!(q.transitive_dep_hashes(FuncId(5)).len(), 1);
    }

    #[test]
    fn a_missing_callee_is_an_error_not_a_hole() {
        let mut p = SummaryPackage::new();
        p.insert(summary(1, "a", vec![FuncId(2)]));
        assert_eq!(
            p.transitive_hash(FuncId(1)),
            Err(TransitiveHashError::MissingSummary(FuncId(2)))
        );
        assert!(p
            .verify_transitive_hash(FuncId(1), [0u8; 32])
            .is_err());
    }

    #[test]
    fn a_stale_transitive_hash_is_rejected() {
        let p = chain();
        let good = p.transitive_hash(FuncId(1)).unwrap();
        assert_eq!(p.verify_transitive_hash(FuncId(1), good), Ok(()));
        let mut stale = good;
        stale[0] ^= 0xff;
        assert_eq!(
            p.verify_transitive_hash(FuncId(1), stale),
            Err(TransitiveHashError::Stale {
                func: FuncId(1),
                expected: stale,
                found: good,
            })
        );
    }

    #[test]
    fn the_hash_is_independent_of_insertion_order() {
        let mut a = SummaryPackage::new();
        a.insert(summary(1, "a", vec![FuncId(2), FuncId(3)]));
        a.insert(summary(2, "b", vec![FuncId(3)]));
        a.insert(summary(3, "c", vec![]));

        let mut b = SummaryPackage::new();
        b.insert(summary(3, "c", vec![]));
        b.insert(summary(1, "a", vec![FuncId(3), FuncId(2)]));
        b.insert(summary(2, "b", vec![FuncId(3)]));

        assert_eq!(
            a.transitive_hash(FuncId(1)).unwrap(),
            b.transitive_hash(FuncId(1)).unwrap()
        );
        assert_eq!(a.world_hash(), b.world_hash());
    }

    #[test]
    fn a_changed_edge_moves_the_hash() {
        let mut p = chain();
        let before = p.transitive_hash(FuncId(1)).unwrap();
        let mut a = p.record(FuncId(1)).unwrap().clone();
        a.callees = vec![FuncId(3)];
        a.seal();
        p.insert(a);
        assert_ne!(before, p.transitive_hash(FuncId(1)).unwrap());
    }

    #[test]
    fn package_world_verdicts_keep_every_function() {
        let mut p = chain();
        let mut c = p.record(FuncId(3)).unwrap().clone();
        c.world = WorldDeps::default(); // never recorded
        p.insert(c);
        let world = LoadingWorld::current();
        let v = p.world_verdicts(&world);
        assert_eq!(v.len(), 3);
        assert!(v[&FuncId(1)].is_admissible());
        assert!(v[&FuncId(2)].is_admissible());
        assert_eq!(v[&FuncId(3)], WorldVerdict::Unknown);
    }
}