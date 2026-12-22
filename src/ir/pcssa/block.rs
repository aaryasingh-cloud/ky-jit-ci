//! PC-SSA blocks, terminators and φ-nodes — pc_ssa.md §1.3, §1.4, §2.
//!
//! Differences from the legacy `ssa::braun::Block` (REPORTED, not silently
//! deviated from): the PC-SSA block keys its predecessor/successor lists by
//! `EdgeId`, not `BlockId`, so parallel edges between the same pair of blocks
//! remain distinct (pc_ssa.md §2.2); merge values are carried by φ-nodes
//! whose operands are keyed by `EdgeId` (pc_ssa.md §1.3); and the block
//! tracks the sealed/filled lifecycle of Braun sealed-block construction
//! (§3.3). Note the crate-level AGENTS.md §4 rule 1 ("no φ-nodes; block
//! parameters carry merge values") describes the LEGACY `ssa::braun` IR;
//! pc_ssa.md Phase 1 (the Phase-4 target this module implements) mandates
//! EdgeId-keyed φ-nodes, so this module follows pc_ssa.md.
//!
//! NOTE (coordination): serde derives here require the ID newtypes in
//! `ids.rs` to derive `Serialize`/`Deserialize` (see mod.rs note).

use super::ids::{BlockId, EdgeId, InstId, PhiId, ValueId};
use std::collections::BTreeMap;

/// A basic block (pc_ssa.md §1.4).
///
/// Lifecycle (pc_ssa.md §3.3): a block starts unsealed and unfilled; it is
/// `filled` once its terminator is set (it can then receive successors);
/// it is `sealed` once its predecessor set is final. Adding a predecessor to
/// a sealed block is rejected unless a complete SSA reconstruction or an
/// explicitly implemented repair operation is invoked (errata B).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Block {
    pub id: BlockId,
    pub instructions: Vec<InstId>,
    pub phi_list: Vec<PhiId>,
    pub terminator: Option<Terminator>,
    pub sealed: bool,
    pub filled: bool,
    pub predecessors: Vec<EdgeId>,
    pub successors: Vec<EdgeId>,
}

impl Block {
    /// A fresh, unsealed and unfilled block with no terminator.
    pub fn new(id: BlockId) -> Self {
        Self {
            id,
            instructions: Vec::new(),
            phi_list: Vec::new(),
            terminator: None,
            sealed: false,
            filled: false,
            predecessors: Vec::new(),
            successors: Vec::new(),
        }
    }

    /// Mark the block filled: its terminator is set and it may receive
    /// successors (invariant 1, pc_ssa.md §3.3).
    pub fn fill(&mut self) {
        self.filled = true;
    }

    /// Seal the block: its predecessor set is final (invariant 2).
    pub fn seal(&mut self) {
        self.sealed = true;
    }

    /// Set the block's single terminator; setting it also fills the block.
    pub fn set_terminator(&mut self, terminator: Terminator) {
        self.terminator = Some(terminator);
        self.filled = true;
    }
}

/// The single terminator of a block (pc_ssa.md §1.4).
///
/// `r#else` is the raw-identifier spelling of the spec's `else` field
/// (`else` is a Rust keyword); it serializes under the name `"else"`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Terminator {
    Jump { target: BlockId },
    CondBranch { cond: ValueId, then: BlockId, r#else: BlockId },
    Switch { disc: ValueId, cases: Vec<(i64, BlockId)>, default: BlockId },
    Return { value: Option<ValueId> },
    /// Produces an abrupt completion.
    Throw { value: ValueId },
    TryEnter { body: BlockId, catch: BlockId, finally: Option<BlockId> },
    Unreachable,
}

/// φ-node lifecycle state (pc_ssa.md §1.3, Revision 3 Correction 3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum PhiState {
    Created,
    Incomplete,
    Completed,
    Trivial,
    NonTrivial,
    Replaced,
}

/// A φ-node. Operands are keyed by the stable `EdgeId` of the incoming edge,
/// NOT by position, so parallel edges from the same source block carry
/// distinct operands (pc_ssa.md §1.3, §2.2).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Phi {
    pub id: PhiId,
    pub result: ValueId,
    pub operands: BTreeMap<EdgeId, ValueId>,
    pub state: PhiState,
    pub block: BlockId,
}

impl Phi {
    /// A freshly created φ: `Created` state, no operands yet.
    pub fn new(id: PhiId, result: ValueId, block: BlockId) -> Self {
        Self {
            id,
            result,
            operands: BTreeMap::new(),
            state: PhiState::Created,
            block,
        }
    }

    /// Register the operand arriving along `edge`. One operand per incoming
    /// `EdgeId` (errata G: per-φ coverage, not per-join φ placement).
    pub fn add_operand(&mut self, edge: EdgeId, value: ValueId) {
        self.operands.insert(edge, value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_sealed_filled_lifecycle() {
        let mut b = Block::new(BlockId(1));
        assert_eq!(b.id, BlockId(1));
        assert!(!b.sealed && !b.filled, "fresh block is unsealed and unfilled");
        assert!(b.terminator.is_none());
        assert!(b.instructions.is_empty() && b.phi_list.is_empty());
        assert!(b.predecessors.is_empty() && b.successors.is_empty());

        b.fill();
        assert!(b.filled && !b.sealed, "filled but not yet sealed");

        b.seal();
        assert!(b.sealed && b.filled, "sealed implies predecessor set final");

        b.set_terminator(Terminator::Jump { target: BlockId(2) });
        assert_eq!(b.terminator, Some(Terminator::Jump { target: BlockId(2) }));
        assert!(b.filled, "setting a terminator fills the block");

        // serde round-trip of the whole block.
        let json = serde_json::to_string(&b).unwrap();
        let back: Block = serde_json::from_str(&json).unwrap();
        assert_eq!(back.id, b.id);
        assert_eq!(back.terminator, b.terminator);
        assert_eq!(back.sealed, b.sealed);
        assert_eq!(back.filled, b.filled);
    }

    #[test]
    fn terminator_variants_constructible() {
        let v = ValueId(7);
        let b1 = BlockId(1);
        let b2 = BlockId(2);
        let b3 = BlockId(3);
        let terms = [
            Terminator::Jump { target: b1 },
            Terminator::CondBranch { cond: v, then: b1, r#else: b2 },
            Terminator::Switch { disc: v, cases: vec![(0, b1), (-1, b2)], default: b3 },
            Terminator::Return { value: Some(v) },
            Terminator::Return { value: None },
            Terminator::Throw { value: v },
            Terminator::TryEnter { body: b1, catch: b2, finally: Some(b3) },
            Terminator::TryEnter { body: b1, catch: b2, finally: None },
            Terminator::Unreachable,
        ];
        assert_eq!(terms.len(), 9);
        assert_eq!(terms[0], Terminator::Jump { target: b1 });
        assert_ne!(terms[0], terms[1]);
        assert_ne!(terms[3], terms[4], "Return(Some) != Return(None)");
        assert_ne!(terms[6], terms[7], "finally Some != None");
        // serde round-trip for every variant.
        for t in &terms {
            let json = serde_json::to_string(t).unwrap();
            let back: Terminator = serde_json::from_str(&json).unwrap();
            assert_eq!(&back, t);
        }
    }

    #[test]
    fn phi_parallel_edges_give_distinct_operands() {
        // Two parallel edges from block 1 to block 2: distinct EdgeIds must
        // carry distinct operands in the same φ (pc_ssa.md §2.2, Phase 1
        // acceptance criterion).
        let e1 = EdgeId(10);
        let e2 = EdgeId(11);
        assert_ne!(e1, e2, "parallel edges have distinct EdgeIds");

        let mut phi = Phi::new(PhiId(1), ValueId(100), BlockId(2));
        assert_eq!(phi.state, PhiState::Created);
        phi.add_operand(e1, ValueId(1));
        phi.add_operand(e2, ValueId(2));

        assert_eq!(phi.operands.len(), 2);
        assert_eq!(phi.operands[&e1], ValueId(1));
        assert_eq!(phi.operands[&e2], ValueId(2));
        assert_ne!(phi.operands[&e1], phi.operands[&e2]);

        // BTreeMap keeps operands ordered by EdgeId.
        let keys: Vec<EdgeId> = phi.operands.keys().copied().collect();
        assert_eq!(keys, vec![e1, e2]);

        // Re-adding the same edge replaces, not duplicates.
        phi.add_operand(e1, ValueId(9));
        assert_eq!(phi.operands.len(), 2);
        assert_eq!(phi.operands[&e1], ValueId(9));

        // serde round-trip preserves the EdgeId-keyed map.
        let json = serde_json::to_string(&phi).unwrap();
        let back: Phi = serde_json::from_str(&json).unwrap();
        assert_eq!(back.operands, phi.operands);
        assert_eq!(back.result, phi.result);
        assert_eq!(back.block, phi.block);
    }

    #[test]
    fn phi_state_lifecycle_transitions() {
        // Created -> Incomplete -> Completed -> Trivial|NonTrivial -> Replaced
        let mut s = PhiState::Created;
        assert_eq!(s, PhiState::Created);
        s = PhiState::Incomplete;
        assert_eq!(s, PhiState::Incomplete);
        s = PhiState::Completed;
        assert_eq!(s, PhiState::Completed);

        let trivial = PhiState::Trivial;
        let non_trivial = PhiState::NonTrivial;
        let replaced = PhiState::Replaced;
        assert_ne!(trivial, non_trivial);
        assert_ne!(non_trivial, replaced);
        assert_ne!(trivial, replaced);

        // Copy semantics: state is a plain value.
        let c = trivial;
        assert_eq!(c, PhiState::Trivial);

        // All six states are pairwise distinct and serde-round-trippable.
        let all = [
            PhiState::Created,
            PhiState::Incomplete,
            PhiState::Completed,
            PhiState::Trivial,
            PhiState::NonTrivial,
            PhiState::Replaced,
        ];
        for i in 0..all.len() {
            for j in 0..all.len() {
                assert_eq!(i == j, all[i] == all[j]);
            }
            let json = serde_json::to_string(&all[i]).unwrap();
            assert_eq!(serde_json::from_str::<PhiState>(&json).unwrap(), all[i]);
        }
    }
}
