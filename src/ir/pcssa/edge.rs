//! PC-SSA CFG edges — Phase A1.2/A1.3 (pc_ssa.md Document 1 §2.1 + erratum A).
//!
//! Every directed edge in the CFG has a unique, never-reused [`EdgeId`].
//! Erratum/CORRECTION A (pc_ssa.md §1.A) adds the explicit `origin` field to
//! `Edge`: the prose requires that operand availability on an exceptional
//! edge be checked at the *throwing instruction's program point* (§4.3), so
//! the edge must record which instruction and transfer phase it leaves from.
//!
//! All edge types derive `serde::Serialize`/`serde::Deserialize` (bincode
//! artifact serialization, Phase 9).

use super::ids::{BlockId, EdgeId, InstId};

/// Edge classification (pc_ssa.md §2.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum EdgeKind {
    /// Ordinary control transfer (jump, branch arm, fall-through).
    Normal,
    /// Abrupt completion: the origin instruction may throw.
    ///
    /// **Invariant (CORRECTION A):** an `Exceptional` edge must have
    /// `origin: EdgeOrigin::Instruction { phase: TransferPhase::ExceptionalCompletion, .. }`
    /// — see [`Edge::satisfies_origin_invariant`]. This is what lets the
    /// dominance verifier check φ-operand availability at the throwing
    /// instruction's program point rather than at the block exit
    /// (pc_ssa.md §4.3, Review Feedback §1).
    Exceptional,
    /// Unwind out of a catch handler toward an enclosing `finally`.
    Unwind,
    /// Transfer into or out of a `finally` block.
    Finally,
}

/// When, relative to the origin instruction, the transfer occurs
/// (CORRECTION A).
///
/// Which state is visible to the handler depends on the phase; in particular
/// a definition made *after* a throwing instruction must not be available on
/// that instruction's exceptional edge (pc_ssa.md §1.A).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum TransferPhase {
    BeforeInstruction,
    AfterInstruction,
    ExceptionalCompletion,
}

/// Exact origin point of a control transfer (CORRECTION A).
///
/// A definition made *after* a throwing instruction must not be available on
/// that instruction's exceptional edge — only `origin` can enforce that.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum EdgeOrigin {
    /// Normal transfer at the source block's exit.
    BlockExit,
    /// Transfer at a specific instruction (e.g. a may-throw op's exceptional
    /// edge) and phase.
    Instruction {
        inst: InstId,
        phase: TransferPhase,
    },
}

/// A directed CFG edge. `id` is unique and never reused after retirement
/// (pc_ssa.md §2.1/§2.2).
///
/// Parallel edges from the same source to the same target are allowed but
/// must have distinct [`EdgeId`]s (pc_ssa.md §2.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct Edge {
    pub id: EdgeId,
    pub source: BlockId,
    pub target: BlockId,
    pub kind: EdgeKind,
    /// CORRECTION A: explicit origin of the transfer — which instruction (if
    /// any) and at which phase the edge leaves the source block.
    pub origin: EdgeOrigin,
}

impl Edge {
    pub fn new(
        id: EdgeId,
        source: BlockId,
        target: BlockId,
        kind: EdgeKind,
        origin: EdgeOrigin,
    ) -> Self {
        Edge { id, source, target, kind, origin }
    }

    /// CORRECTION A invariant: an [`EdgeKind::Exceptional`] edge must have
    /// `origin: EdgeOrigin::Instruction { .. }` with
    /// `phase: TransferPhase::ExceptionalCompletion`. Other kinds are not
    /// constrained by this rule.
    pub fn satisfies_origin_invariant(&self) -> bool {
        match self.kind {
            EdgeKind::Exceptional => matches!(
                self.origin,
                EdgeOrigin::Instruction {
                    phase: TransferPhase::ExceptionalCompletion,
                    ..
                }
            ),
            _ => true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::pcssa::ids::IdArena;

    #[test]
    fn parallel_edges_have_distinct_edge_ids() {
        let mut arena: IdArena<EdgeId> = IdArena::new();
        let b0 = BlockId(0);
        let b1 = BlockId(1);
        // Same source and target — parallel edges — must still get distinct IDs.
        let e1 = Edge::new(arena.alloc(), b0, b1, EdgeKind::Normal, EdgeOrigin::BlockExit);
        let e2 = Edge::new(arena.alloc(), b0, b1, EdgeKind::Normal, EdgeOrigin::BlockExit);
        assert_eq!(e1.source, e2.source);
        assert_eq!(e1.target, e2.target);
        assert_ne!(e1.id, e2.id);
        assert!(e1.id < e2.id);
    }

    #[test]
    fn exceptional_edge_requires_instruction_origin_with_exceptional_phase() {
        let inst = InstId(7);
        let good = Edge::new(
            EdgeId(0),
            BlockId(0),
            BlockId(1),
            EdgeKind::Exceptional,
            EdgeOrigin::Instruction { inst, phase: TransferPhase::ExceptionalCompletion },
        );
        assert!(good.satisfies_origin_invariant());

        // Exceptional edge from an instruction but at the wrong phase: invalid.
        let wrong_phase = Edge::new(
            EdgeId(1),
            BlockId(0),
            BlockId(1),
            EdgeKind::Exceptional,
            EdgeOrigin::Instruction { inst, phase: TransferPhase::AfterInstruction },
        );
        assert!(!wrong_phase.satisfies_origin_invariant());

        // Exceptional edge with a block-exit origin: invalid.
        let block_exit = Edge::new(
            EdgeId(2),
            BlockId(0),
            BlockId(1),
            EdgeKind::Exceptional,
            EdgeOrigin::BlockExit,
        );
        assert!(!block_exit.satisfies_origin_invariant());

        // Non-exceptional kinds are unconstrained by this invariant.
        let normal = Edge::new(EdgeId(3), BlockId(0), BlockId(1), EdgeKind::Normal, EdgeOrigin::BlockExit);
        assert!(normal.satisfies_origin_invariant());
        let unwind = Edge::new(
            EdgeId(4),
            BlockId(0),
            BlockId(1),
            EdgeKind::Unwind,
            EdgeOrigin::Instruction { inst, phase: TransferPhase::BeforeInstruction },
        );
        assert!(unwind.satisfies_origin_invariant());
    }

    #[test]
    fn edge_with_instruction_origin_round_trips_through_bincode() {
        let edge = Edge::new(
            EdgeId(42),
            BlockId(3),
            BlockId(9),
            EdgeKind::Exceptional,
            EdgeOrigin::Instruction { inst: InstId(17), phase: TransferPhase::ExceptionalCompletion },
        );
        let bytes = bincode::serialize(&edge).expect("serialize edge");
        let back: Edge = bincode::deserialize(&bytes).expect("deserialize edge");
        assert_eq!(back, edge);
        assert_eq!(
            back.origin,
            EdgeOrigin::Instruction { inst: InstId(17), phase: TransferPhase::ExceptionalCompletion }
        );
        assert_eq!(back.kind, EdgeKind::Exceptional);
        assert!(back.satisfies_origin_invariant());
    }

    #[test]
    fn ten_k_edges_added_and_removed_keep_distinct_ids() {
        let mut arena: IdArena<EdgeId> = IdArena::new();
        let b0 = BlockId(0);
        let mut live: Vec<Edge> = Vec::new();
        // Add 10k edges (half normal, half exceptional with proper origins).
        for i in 0..10_000u32 {
            let target = BlockId(i % 64 + 1);
            let (kind, origin) = if i % 2 == 0 {
                (EdgeKind::Normal, EdgeOrigin::BlockExit)
            } else {
                (
                    EdgeKind::Exceptional,
                    EdgeOrigin::Instruction { inst: InstId(i), phase: TransferPhase::ExceptionalCompletion },
                )
            };
            live.push(Edge::new(arena.alloc(), b0, target, kind, origin));
        }
        // Remove (retire) them all; no ID may be reused afterwards.
        for e in &live {
            assert!(arena.retire(e.id));
        }
        let mut fresh = Vec::new();
        for _ in 0..10_000 {
            fresh.push(arena.alloc());
        }
        for e in &live {
            assert!(!fresh.contains(&e.id), "retired EdgeId {:?} was reused", e.id);
        }
        assert_eq!(arena.len(), 20_000);
        assert_eq!(arena.retired_count(), 10_000);
        // Every exceptional edge we built satisfies the CORRECTION A invariant.
        assert!(live.iter().all(|e| e.satisfies_origin_invariant()));
    }
}
