//! PC-SSA φ simplification — pc_ssa.md Phase 3 + errata D (safe mutation) + G (coverage).
//!
//! This module is the standalone φ-simplification pass. It deliberately does
//! NOT duplicate the builder's inline `try_remove_trivial_phi`
//! (`builder.rs`): the builder owns the `current_def`-style conditional
//! removal during construction, while this pass owns use-list /
//! def-user bookkeeping and the worklist driver for a completed φ set.
//!
//! Errata D (safe mutation): only `Completed` φ-nodes are ever simplified;
//! simplification is SERIALIZED ONLY (no concurrent mutation of the φ map
//! while the worklist runs). Errata G (coverage): per-φ operand coverage is
//! checked against the live predecessor edges of the φ's block
//! ([`check_phi_coverage`]); a multi-pred block without a φ is NOT an error.

use super::block::{Phi, PhiState};
use super::cfg::Cfg;
use super::ids::{BlockId, EdgeId, InstId, PhiId, ValueId};
use std::collections::{BTreeMap, HashMap, VecDeque};

/// A use site of a value: an instruction, a φ operand on a specific edge, or
/// a terminator of a block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Use {
    Instruction(InstId),
    PhiOperand(PhiId, EdgeId),
    Terminator(BlockId),
}

/// Standalone φ simplifier: replacement map (union-find over `ValueId`),
/// use lists and def→user lists for φ-nodes.
///
/// `replacements` maps a replaced φ result to its canonical replacement.
/// Chains are never stored: every insertion resolves the target to its
/// canonical root first, and a self-mapping is never inserted, so the map is
/// always acyclic and [`PhiSimplifier::resolve_canonical`] can path-compress.
pub struct PhiSimplifier {
    pub replacements: HashMap<ValueId, ValueId>,
    pub use_lists: HashMap<ValueId, Vec<Use>>,
    pub def_users: HashMap<ValueId, Vec<PhiId>>,
}

impl PhiSimplifier {
    pub fn new() -> Self {
        Self {
            replacements: HashMap::new(),
            use_lists: HashMap::new(),
            def_users: HashMap::new(),
        }
    }

    /// Follow the replacement chain to the canonical root, path-compressing
    /// every node on the path so later lookups are O(1) amortized.
    pub fn resolve_canonical(&mut self, v: ValueId) -> ValueId {
        let mut root = v;
        // Defensive hop cap: the map is acyclic by construction (self-mappings
        // are never inserted and targets are resolved before insertion), so
        // this bound is never reached; it exists so a future bug can never
        // spin forever (no panics, no hangs — §4 rules 6/7).
        let cap = self.replacements.len() as u64 + 1;
        let mut hops = 0u64;
        while let Some(&next) = self.replacements.get(&root) {
            root = next;
            hops += 1;
            if hops >= cap {
                break;
            }
        }
        // Path compression: rewrite every node on the path to the root.
        let mut cur = v;
        while cur != root {
            let next = match self.replacements.get(&cur) {
                Some(&n) => n,
                None => break,
            };
            self.replacements.insert(cur, root);
            cur = next;
        }
        root
    }

    /// Record that value `v` is used at site `u`.
    pub fn register_use(&mut self, v: ValueId, u: Use) {
        self.use_lists.entry(v).or_default().push(u);
        if let Use::PhiOperand(p, _) = u {
            self.def_users.entry(v).or_default().push(p);
        }
    }

    /// `tryRemoveTrivialPhi` (Braun Alg. 5) for a completed φ set — errata D.
    ///
    /// CORRECTION D: returns `false` without touching anything unless the φ's
    /// state is exactly `Completed`. All operands are resolved to canonical
    /// values; if they collapse to a single distinct non-self value the φ is
    /// trivial: every recorded use is rewritten to the replacement, the use
    /// lists and def→user lists are updated, the φ is marked `Replaced`
    /// (the conditional `current_def`-style removal is the builder's job, not
    /// this pass's), and every affected still-`Completed` φ user is pushed
    /// back onto `worklist`. A φ whose only distinct operand is itself (an
    /// unreachable cycle) is trivial with itself as the replacement and is
    /// marked `Replaced` so the driver terminates. Anything else is marked
    /// `NonTrivial`.
    pub fn try_remove_trivial_phi(
        &mut self,
        phi_id: PhiId,
        phis: &mut HashMap<PhiId, Phi>,
        worklist: &mut VecDeque<PhiId>,
    ) -> bool {
        // CORRECTION D: skip unless state == Completed.
        let Some(phi) = phis.get(&phi_id) else {
            return false;
        };
        if phi.state != PhiState::Completed {
            return false;
        }
        let result = phi.result;
        let operand_vals: Vec<(EdgeId, ValueId)> =
            phi.operands.iter().map(|(&e, &v)| (e, v)).collect();

        // Resolve all operands to canonical; collect distinct non-self values.
        let mut distinct: Vec<ValueId> = Vec::new();
        for (_, v) in &operand_vals {
            let c = self.resolve_canonical(*v);
            if c == result {
                continue; // self-reference: only in unreachable cycles
            }
            if !distinct.contains(&c) {
                distinct.push(c);
            }
        }

        let replacement: Option<ValueId> = if distinct.len() == 1 {
            Some(distinct[0])
        } else if distinct.is_empty() {
            // Unreachable control flow: self-referential φ (pc_ssa.md §3.2
            // reserves InternalUnreachableValue for the builder; here the
            // φ is simply retired in place).
            Some(result)
        } else {
            None
        };

        let replacement = match replacement {
            Some(v) => v,
            None => {
                if let Some(p) = phis.get_mut(&phi_id) {
                    p.state = PhiState::NonTrivial;
                }
                return false;
            }
        };

        // No chains: resolve the replacement to its canonical root, and never
        // insert a self-mapping (keeps the map acyclic).
        let root = self.resolve_canonical(replacement);
        if root != result {
            self.replacements.insert(result, root);
        }

        // Replace all recorded uses of `result` with `root`.
        let uses = self.use_lists.remove(&result).unwrap_or_default();
        for u in uses {
            match u {
                Use::PhiOperand(p, edge) => {
                    if let Some(p_phi) = phis.get_mut(&p) {
                        if let Some(slot) = p_phi.operands.get_mut(&edge) {
                            *slot = root;
                        }
                    }
                    self.use_lists
                        .entry(root)
                        .or_default()
                        .push(Use::PhiOperand(p, edge));
                    if let Some(v) = self.def_users.get_mut(&result) {
                        v.retain(|&x| x != p);
                    }
                    self.def_users.entry(root).or_default().push(p);
                    // Push affected still-completed φ users back on the worklist.
                    if let Some(p_phi) = phis.get(&p) {
                        if p_phi.state == PhiState::Completed {
                            worklist.push_back(p);
                        }
                    }
                }
                Use::Instruction(i) => {
                    self.use_lists
                        .entry(root)
                        .or_default()
                        .push(Use::Instruction(i));
                }
                Use::Terminator(b) => {
                    self.use_lists
                        .entry(root)
                        .or_default()
                        .push(Use::Terminator(b));
                }
            }
        }
        // Any remaining def→user entries for `result` move to `root`.
        if let Some(list) = self.def_users.remove(&result) {
            for p in list {
                self.def_users.entry(root).or_default().push(p);
            }
        }

        // Mark the φ Replaced. The conditional current_def-style removal is
        // the builder's job; this pass only retires the φ.
        if let Some(p) = phis.get_mut(&phi_id) {
            p.state = PhiState::Replaced;
        }
        true
    }

    /// Worklist driver over all `Completed` φ-nodes until the worklist is
    /// empty. SERIALIZED ONLY (errata D: no concurrency). Returns the number
    /// of φ-nodes replaced.
    pub fn simplify_all(&mut self, phis: &mut HashMap<PhiId, Phi>) -> usize {
        let mut worklist: VecDeque<PhiId> = phis
            .iter()
            .filter(|(_, p)| p.state == PhiState::Completed)
            .map(|(&id, _)| id)
            .collect();
        let mut removed = 0;
        while let Some(id) = worklist.pop_front() {
            if self.try_remove_trivial_phi(id, phis, &mut worklist) {
                removed += 1;
            }
        }
        removed
    }
}

impl Default for PhiSimplifier {
    fn default() -> Self {
        Self::new()
    }
}

/// CORRECTION G: per-φ coverage check. The φ's operand keys must equal the
/// set of live predecessor edges of `phi.block`. A multi-pred block without a
/// φ is NOT an error — this function only inspects the given φ.
pub fn check_phi_coverage(phi: &Phi, cfg: &Cfg) -> Result<(), CoverageError> {
    let preds: std::collections::BTreeSet<EdgeId> = cfg.predecessors(phi.block).collect();
    let ops: std::collections::BTreeSet<EdgeId> = phi.operands.keys().copied().collect();
    // A retired EdgeId referenced by the φ is a hard error, checked first.
    for &e in &ops {
        if cfg.is_edge_retired(e) {
            return Err(CoverageError::RetiredEdge(e));
        }
    }
    for &e in &preds {
        if !ops.contains(&e) {
            return Err(CoverageError::MissingOperand(e));
        }
    }
    for &e in &ops {
        if !preds.contains(&e) {
            return Err(CoverageError::ExtraOperand(e));
        }
    }
    Ok(())
}

/// Coverage failure of a single φ (errata G).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoverageError {
    /// A live predecessor edge has no operand in the φ.
    MissingOperand(EdgeId),
    /// The φ has an operand on an edge that is not a live predecessor.
    ExtraOperand(EdgeId),
    /// The φ references a retired EdgeId (never reused, pc_ssa.md §2.2).
    RetiredEdge(EdgeId),
}

// Keep BTreeMap import used even if future refactors drop the alias above.
#[allow(unused_imports)]
use BTreeMap as _BTreeMapAlias;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::pcssa::edge::{EdgeKind, EdgeOrigin};

    /// Deterministic PRNG (xorshift64) — no external crates, byte-identical
    /// across runs (§4 rule 7).
    struct XorShift(u64);

    impl XorShift {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: u32) -> u32 {
            (self.next() % n as u64) as u32
        }
    }

    fn completed_phi(id: PhiId, result: ValueId, block: BlockId, ops: &[(EdgeId, ValueId)]) -> Phi {
        let mut phi = Phi::new(id, result, block);
        for &(e, v) in ops {
            phi.add_operand(e, v);
        }
        phi.state = PhiState::Completed;
        phi
    }

    /// A chain of 100 φ-nodes, each with both operands equal to the previous
    /// φ's result: the whole chain collapses to the root value.
    #[test]
    fn chain_of_100_phis_cascades_to_root() {
        let mut phis: HashMap<PhiId, Phi> = HashMap::new();
        let mut simp = PhiSimplifier::new();
        let root_v = ValueId(0);
        let mut prev = root_v;
        for i in 1..=100u32 {
            let pid = PhiId(i);
            let res = ValueId(1000 + i);
            let e0 = EdgeId(i * 2);
            let e1 = EdgeId(i * 2 + 1);
            simp.register_use(prev, Use::PhiOperand(pid, e0));
            simp.register_use(prev, Use::PhiOperand(pid, e1));
            phis.insert(pid, completed_phi(pid, res, BlockId(1), &[(e0, prev), (e1, prev)]));
            prev = res;
        }
        let removed = simp.simplify_all(&mut phis);
        assert_eq!(removed, 100, "every φ in the chain is trivial");
        for i in 1..=100u32 {
            assert_eq!(phis[&PhiId(i)].state, PhiState::Replaced);
        }
        // The whole chain resolves to the root in one hop after compression.
        assert_eq!(simp.resolve_canonical(ValueId(1001)), root_v);
        assert_eq!(simp.resolve_canonical(ValueId(1100)), root_v);
        // Use lists moved to the root.
        assert!(simp.use_lists.get(&root_v).is_some());
        assert!(simp.use_lists.get(&ValueId(1050)).is_none());
    }

    /// A self-referential φ in an unreachable block is retired in place and
    /// the driver terminates.
    #[test]
    fn self_ref_phi_in_unreachable_block_terminates() {
        let mut phis: HashMap<PhiId, Phi> = HashMap::new();
        let mut simp = PhiSimplifier::new();
        let res = ValueId(10);
        simp.register_use(res, Use::PhiOperand(PhiId(1), EdgeId(0)));
        phis.insert(
            PhiId(1),
            completed_phi(PhiId(1), res, BlockId(1), &[(EdgeId(0), res)]),
        );
        let removed = simp.simplify_all(&mut phis);
        assert_eq!(removed, 1);
        assert_eq!(phis[&PhiId(1)].state, PhiState::Replaced);
        // No self-mapping was inserted (keeps the map acyclic).
        assert!(!simp.replacements.contains_key(&res));
    }

    /// A φ with two distinct canonical operands is NonTrivial and untouched.
    #[test]
    fn mixed_operands_are_non_trivial() {
        let mut phis: HashMap<PhiId, Phi> = HashMap::new();
        let mut simp = PhiSimplifier::new();
        simp.register_use(ValueId(1), Use::PhiOperand(PhiId(1), EdgeId(0)));
        simp.register_use(ValueId(2), Use::PhiOperand(PhiId(1), EdgeId(1)));
        phis.insert(
            PhiId(1),
            completed_phi(
                PhiId(1),
                ValueId(100),
                BlockId(1),
                &[(EdgeId(0), ValueId(1)), (EdgeId(1), ValueId(2))],
            ),
        );
        let removed = simp.simplify_all(&mut phis);
        assert_eq!(removed, 0);
        assert_eq!(phis[&PhiId(1)].state, PhiState::NonTrivial);
        assert!(simp.replacements.is_empty());
    }

    /// A replacement chain of depth 50 path-compresses to O(1) amortized.
    #[test]
    fn replacement_chain_depth_50_is_amortized_o1() {
        let mut simp = PhiSimplifier::new();
        for i in 0..50u32 {
            simp.replacements.insert(ValueId(i), ValueId(i + 1));
        }
        let root = simp.resolve_canonical(ValueId(0));
        assert_eq!(root, ValueId(50));
        // After compression every node on the path points directly at the root.
        for i in 0..50u32 {
            assert_eq!(simp.replacements[&ValueId(i)], ValueId(50));
        }
        // A second lookup is a single direct hit.
        assert_eq!(simp.resolve_canonical(ValueId(0)), ValueId(50));
        assert_eq!(simp.resolve_canonical(ValueId(49)), ValueId(50));
    }

    /// Parallel edges (same source block, distinct EdgeIds) carry distinct
    /// operands: different values → NonTrivial, same value → trivial.
    #[test]
    fn parallel_edges_give_distinct_operands() {
        let mut phis: HashMap<PhiId, Phi> = HashMap::new();
        let mut simp = PhiSimplifier::new();
        let e0 = EdgeId(10);
        let e1 = EdgeId(11); // parallel edge from the same source block
        // Distinct values on the two parallel edges → NonTrivial.
        phis.insert(
            PhiId(1),
            completed_phi(
                PhiId(1),
                ValueId(100),
                BlockId(2),
                &[(e0, ValueId(1)), (e1, ValueId(2))],
            ),
        );
        assert_eq!(simp.simplify_all(&mut phis), 0);
        assert_eq!(phis[&PhiId(1)].state, PhiState::NonTrivial);
        // Same value on both parallel edges → trivial.
        phis.insert(
            PhiId(2),
            completed_phi(
                PhiId(2),
                ValueId(101),
                BlockId(2),
                &[(e0, ValueId(7)), (e1, ValueId(7))],
            ),
        );
        assert_eq!(simp.simplify_all(&mut phis), 1);
        assert_eq!(phis[&PhiId(2)].state, PhiState::Replaced);
        assert_eq!(simp.replacements[&ValueId(101)], ValueId(7));
    }

    /// 1000 random φ graphs: deterministic (same seed → same result) and the
    /// driver always terminates.
    #[test]
    fn thousand_random_phi_graphs_deterministic_no_infinite_loop() {
        fn run(seed: u64) -> (usize, usize) {
            let mut rng = XorShift(seed);
            let n = 1000u32;
            let mut phis: HashMap<PhiId, Phi> = HashMap::new();
            let mut simp = PhiSimplifier::new();
            for i in 0..n {
                let pid = PhiId(i);
                let res = ValueId(i);
                let nops = 1 + rng.below(4);
                let mut ops: Vec<(EdgeId, ValueId)> = Vec::new();
                for _ in 0..nops {
                    let e = EdgeId(rng.below(8));
                    let v = ValueId(rng.below(n + 8));
                    ops.push((e, v));
                    simp.register_use(v, Use::PhiOperand(pid, e));
                }
                phis.insert(pid, completed_phi(pid, res, BlockId(1), &ops));
            }
            let removed = simp.simplify_all(&mut phis);
            // Every φ ends in a terminal state; none left Completed.
            let still_completed = phis.values().filter(|p| p.state == PhiState::Completed).count();
            (removed, still_completed)
        }
        let (r1, c1) = run(0x9E37_79B9_7F4A_7C15);
        let (r2, c2) = run(0x9E37_79B9_7F4A_7C15);
        assert_eq!((r1, c1), (r2, c2), "same seed must give the same result");
        assert!(r1 <= 1000);
        assert_eq!(c1, 0, "worklist must drain: no φ left Completed");
        // A different seed is allowed to differ but must also terminate.
        let (r3, c3) = run(0xDEAD_BEEF_CAFE_F00D);
        assert_eq!(c3, 0);
        assert!(r3 <= 1000);
    }

    /// Coverage check on a valid φ and on each faulty variant.
    #[test]
    fn coverage_check_valid_and_faulty() {
        let mut cfg = Cfg::new();
        let a = cfg.add_block();
        let b = cfg.add_block();
        let e0 = cfg
            .add_edge(a, b, EdgeKind::Normal, EdgeOrigin::BlockExit)
            .unwrap();
        let e1 = cfg
            .add_edge(a, b, EdgeKind::Normal, EdgeOrigin::BlockExit)
            .unwrap();

        // Valid: operands exactly match the live predecessor edges.
        let phi = completed_phi(
            PhiId(1),
            ValueId(1),
            b,
            &[(e0, ValueId(10)), (e1, ValueId(11))],
        );
        assert_eq!(check_phi_coverage(&phi, &cfg), Ok(()));

        // Missing operand: a live predecessor edge with no φ operand.
        let mut phi_missing = phi.clone();
        phi_missing.operands.remove(&e1);
        assert_eq!(
            check_phi_coverage(&phi_missing, &cfg),
            Err(CoverageError::MissingOperand(e1))
        );

        // Extra operand: an edge that is not a live predecessor.
        let mut phi_extra = phi.clone();
        phi_extra.add_operand(EdgeId(99), ValueId(12));
        assert_eq!(
            check_phi_coverage(&phi_extra, &cfg),
            Err(CoverageError::ExtraOperand(EdgeId(99)))
        );

        // Retired edge referenced by the φ.
        cfg.remove_edge(e0).unwrap();
        assert_eq!(
            check_phi_coverage(&phi, &cfg),
            Err(CoverageError::RetiredEdge(e0))
        );

        // CORRECTION G: a multi-pred block without a φ is NOT an error —
        // coverage is checked per φ, not per join point. A φ on a
        // single-pred block with exactly that one operand is valid.
        let c = cfg.add_block();
        let e2 = cfg
            .add_edge(b, c, EdgeKind::Normal, EdgeOrigin::BlockExit)
            .unwrap();
        let phi_single = completed_phi(PhiId(2), ValueId(2), c, &[(e2, ValueId(20))]);
        assert_eq!(check_phi_coverage(&phi_single, &cfg), Ok(()));
    }

    /// Non-Completed φ-nodes are never simplified (CORRECTION D).
    #[test]
    fn incomplete_and_created_phis_are_skipped() {
        let mut phis: HashMap<PhiId, Phi> = HashMap::new();
        let mut simp = PhiSimplifier::new();
        for (pid, state) in [
            (PhiId(1), PhiState::Created),
            (PhiId(2), PhiState::Incomplete),
            (PhiId(3), PhiState::Trivial),
            (PhiId(4), PhiState::NonTrivial),
            (PhiId(5), PhiState::Replaced),
        ] {
            let mut phi = completed_phi(pid, ValueId(pid.0 as u32 + 100), BlockId(1), &[(EdgeId(0), ValueId(1))]);
            phi.state = state;
            phis.insert(pid, phi);
        }
        assert_eq!(simp.simplify_all(&mut phis), 0, "no Completed φ → nothing removed");
        assert_eq!(phis[&PhiId(1)].state, PhiState::Created);
        assert_eq!(phis[&PhiId(2)].state, PhiState::Incomplete);
    }
}
