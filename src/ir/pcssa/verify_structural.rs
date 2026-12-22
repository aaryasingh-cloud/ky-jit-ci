//! PC-SSA **structural verifier** — Phase A4 (pc_ssa.md Document 2 §1,
//! CORRECTIONS C and G).
//!
//! This module checks the *shape* of a PC-SSA module only. It does NOT check
//! semantics, TDZ, dominance, or effects — that is the dominance verifier's job
//! (separate agent, later round). The six checks, each returning
//! `Result<(), StructuralError>`:
//!
//! 1. **Unique definitions** (CORRECTION C): every `ValueId` has exactly one
//!    registered [`ValueDefinition`] — `Instruction | Parameter | Constant |
//!    EntryDefinition | InternalDefinition`. The verifier builds a
//!    `HashMap<ValueId, ValueDefinition>` from the builder-supplied definition
//!    list and rejects any duplicate key (`DuplicateDef`). It also rejects two
//!    distinct `ValueId`s claiming the same `Instruction(InstId)` result
//!    (one instruction, one result).
//! 2. **φ operands match predecessors** (CORRECTION G): for each φ in block
//!    `B`, `phi.operands.keys() == set of cfg.predecessors(B)` *exactly* — no
//!    missing (`MissingPhiOperand`), no extra (`ExtraPhiOperand`). Per CORRECTION
//!    G, φ *placement* is reaching-def driven, not join driven: a block with
//!    multiple predecessors does **not** require a φ, and the verifier must NOT
//!    flag a multi-pred block without a φ as an error.
//! 3. **Join-point placement**: φs live only in blocks with ≥1 predecessor
//!    (the entry block included only if it has preds), and each φ's `block`
//!    field must match the block whose `phi_list` contains it.
//! 4. **Operand liveness**: every `ValueId` used as a terminator operand or a φ
//!    operand is defined in the value-definition map (`DanglingOperand`).
//!    Phase A1 blocks carry bare `InstId`s (no per-instruction operand lists
//!    yet), so instruction operands are checked through the definition
//!    registry: every `InstId` listed in a block must have a registered
//!    `ValueDefinition::Instruction` (`UnregisteredInstruction`), and every φ
//!    result must be registered (`UnregisteredPhiResult`).
//! 5. **CFG consistency**: for every live edge `e`, `e.source`'s
//!    `successors` list contains `e.id` and `e.target`'s `predecessors` list
//!    contains `e.id` — symmetric, both directions. The block-level
//!    predecessor/successor lists are redundant mirrors of the edge table
//!    (`Cfg::add_edge` does not maintain them; the builder must, via
//!    `block_mut`), and the verifier requires them to mirror the live edges
//!    exactly. No retired `EdgeId` may be referenced by any block list or φ
//!    operand (`RetiredEdgeReferenced`).
//! 6. **Termination**: every filled block has exactly one terminator
//!    (`block.terminator.is_some()`; `MissingTerminator`).
//!
//! Relationship to the existing `src/verify.rs` (REPORTED, not duplicated):
//! that file is the *derived-pointer / GC-safety* verifier over the legacy
//! `ssa::braun::Function` — it proves no derived pointer is live across a
//! MayGC op, using exact per-op use sets and a backward liveness fixpoint. It
//! performs none of the six structural checks above and operates on a
//! different IR, so this module neither duplicates nor deviates from it. Its
//! `op_uses` + liveness fixpoint is the model the later dominance/liveness
//! verifier should follow once PC-SSA instructions carry operands.
//!
//! Note on φ-nodes: crate AGENTS.md §4 rule 1 ("no φ-nodes") describes the
//! LEGACY `ssa::braun` IR; pc_ssa.md Phase 1 mandates EdgeId-keyed φ-nodes
//! (already REPORTED in `block.rs`), and this verifier follows pc_ssa.md.
//!
//! Fault-injection framework (A4.7): [`Fault`] enumerates the injectable
//! structural faults and [`apply_fault`] applies one to a (mutable) module
//! under test; the adversarial tests (A4.8) require 100% rejection of injected
//! faults and 100% acceptance of valid SSA.

use super::block::{Phi, Terminator};
use super::cfg::Cfg;
use super::ids::{BlockId, EdgeId, InstId, PhiId, ValueId};
use super::value::ValueDefinition;
use std::collections::{BTreeSet, HashMap};
use std::fmt;

/// A structural violation found by the PC-SSA structural verifier.
///
/// Variants `MissingPhiOperand`/`ExtraPhiOperand`/`DanglingOperand`/
/// `AsymmetricCfg`/`MissingTerminator`/`RetiredEdgeReferenced`/`DuplicateDef`
/// mirror the injectable [`Fault`] kinds one-to-one; the remaining variants
/// cover registry/placement inconsistencies the fault enum does not name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StructuralError {
    /// Two definitions registered for the same `ValueId` (CORRECTION C), or
    /// two `ValueId`s claiming the same instruction result.
    DuplicateDef(ValueId),
    /// A block's `phi_list` references a `PhiId` absent from the φ map.
    UnknownPhi(PhiId),
    /// The φ is listed in `listed_in` but its `block` field claims `claims`.
    PhiBlockMismatch { phi: PhiId, listed_in: BlockId, claims: BlockId },
    /// A φ sits in a block with zero predecessors (check 3).
    PhiWithoutPredecessors { phi: PhiId, block: BlockId },
    /// φ is missing the operand for incoming edge `edge` (CORRECTION G).
    MissingPhiOperand { phi: PhiId, edge: EdgeId },
    /// φ has an operand for `edge`, which is not an incoming edge of its block.
    ExtraPhiOperand { phi: PhiId, edge: EdgeId },
    /// A used `ValueId` has no registered definition (check 4).
    DanglingOperand(ValueId),
    /// An `InstId` listed in a block has no registered `Instruction` definition.
    UnregisteredInstruction(InstId),
    /// A φ's `result` `ValueId` has no registered definition.
    UnregisteredPhiResult(PhiId),
    /// A live edge is missing from (or a block list references an edge absent
    /// from) the mirrored predecessor/successor lists (check 5).
    AsymmetricCfg(EdgeId),
    /// A filled block has no terminator (check 6).
    MissingTerminator(BlockId),
    /// A retired `EdgeId` is still referenced by a block list or φ operand.
    RetiredEdgeReferenced(EdgeId),
}

impl fmt::Display for StructuralError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StructuralError::DuplicateDef(v) => write!(f, "duplicate definition for {v:?}"),
            StructuralError::UnknownPhi(p) => write!(f, "unknown phi {p:?} in a block phi_list"),
            StructuralError::PhiBlockMismatch { phi, listed_in, claims } => {
                write!(f, "phi {phi:?} listed in {listed_in:?} but claims block {claims:?}")
            }
            StructuralError::PhiWithoutPredecessors { phi, block } => {
                write!(f, "phi {phi:?} in block {block:?} which has no predecessors")
            }
            StructuralError::MissingPhiOperand { phi, edge } => {
                write!(f, "phi {phi:?} missing operand for incoming edge {edge:?}")
            }
            StructuralError::ExtraPhiOperand { phi, edge } => {
                write!(f, "phi {phi:?} has operand for {edge:?}, not an incoming edge")
            }
            StructuralError::DanglingOperand(v) => write!(f, "dangling operand {v:?}: no definition"),
            StructuralError::UnregisteredInstruction(i) => {
                write!(f, "instruction {i:?} listed in a block has no registered definition")
            }
            StructuralError::UnregisteredPhiResult(p) => {
                write!(f, "phi {p:?} result has no registered definition")
            }
            StructuralError::AsymmetricCfg(e) => write!(f, "CFG edge {e:?} not symmetric with block lists"),
            StructuralError::MissingTerminator(b) => write!(f, "filled block {b:?} has no terminator"),
            StructuralError::RetiredEdgeReferenced(e) => {
                write!(f, "retired edge {e:?} still referenced")
            }
        }
    }
}

impl std::error::Error for StructuralError {}

/// An injectable structural fault (A4.7 fault-injection framework).
///
/// Applied to a module under test with [`apply_fault`]; the verifier must
/// reject every one of them (A4.8: 100% fault rejection).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Fault {
    /// Register a second definition for `ValueId`.
    DuplicateDef(ValueId),
    /// Remove φ `phi`'s operand for incoming edge `edge`.
    MissingPhiOperand { phi: PhiId, edge: EdgeId },
    /// Add a φ `phi` operand for `edge`, which is not an incoming edge of the φ's block.
    ExtraPhiOperand { phi: PhiId, edge: EdgeId },
    /// Use `ValueId` as an operand although it has no registered definition.
    DanglingOperand(ValueId),
    /// Drop live edge `EdgeId` from its source block's `successors` list.
    AsymmetricCfg(EdgeId),
    /// Clear the terminator of filled block `BlockId`.
    MissingTerminator(BlockId),
    /// Reference retired `EdgeId` from a block predecessor list.
    RetiredEdgeReferenced(EdgeId),
}

/// Build the value-definition registry and enforce CORRECTION C: every
/// `ValueId` has exactly one registered definition, and every instruction has
/// exactly one result `ValueId`. Returns the map on success (later checks
/// need it); `DuplicateDef` on any duplicate.
pub fn build_value_defs(
    defs: &[(ValueId, ValueDefinition)],
) -> Result<HashMap<ValueId, ValueDefinition>, StructuralError> {
    let mut map: HashMap<ValueId, ValueDefinition> = HashMap::with_capacity(defs.len());
    let mut inst_result: HashMap<InstId, ValueId> = HashMap::new();
    for &(v, d) in defs {
        if map.insert(v, d).is_some() {
            return Err(StructuralError::DuplicateDef(v));
        }
        if let ValueDefinition::Instruction(inst) = d {
            if inst_result.insert(inst, v).is_some() {
                // Two values claim the same instruction result: one
                // instruction, one result (SSA).
                return Err(StructuralError::DuplicateDef(v));
            }
        }
    }
    Ok(map)
}

/// Check 1 — unique definitions (CORRECTION C). See [`build_value_defs`].
pub fn check_unique_definitions(defs: &[(ValueId, ValueDefinition)]) -> Result<(), StructuralError> {
    build_value_defs(defs).map(|_| ())
}

/// Check 2 — φ operands match predecessors exactly (CORRECTION G).
///
/// For each φ in block `B`: `phi.operands.keys() == cfg.predecessors(B)` as
/// sets. A retired edge used as a φ operand key is `RetiredEdgeReferenced`.
/// A multi-pred block *without* a φ is fine — placement is reaching-def
/// driven, not join driven.
pub fn check_phi_operands_match_preds(
    cfg: &Cfg,
    phis: &HashMap<PhiId, Phi>,
) -> Result<(), StructuralError> {
    for raw in 0..cfg.block_count() {
        let b = cfg.block(BlockId(raw));
        // BTreeSet: deterministic iteration order for deterministic errors.
        let preds: BTreeSet<EdgeId> = cfg.predecessors(b.id).collect();
        for &phi_id in &b.phi_list {
            let phi = phis.get(&phi_id).ok_or(StructuralError::UnknownPhi(phi_id))?;
            for &edge in phi.operands.keys() {
                if cfg.is_edge_retired(edge) {
                    return Err(StructuralError::RetiredEdgeReferenced(edge));
                }
            }
            for &edge in &preds {
                if !phi.operands.contains_key(&edge) {
                    return Err(StructuralError::MissingPhiOperand { phi: phi_id, edge });
                }
            }
            for &edge in phi.operands.keys() {
                if !preds.contains(&edge) {
                    return Err(StructuralError::ExtraPhiOperand { phi: phi_id, edge });
                }
            }
        }
    }
    Ok(())
}

/// Check 3 — join-point placement: φs only in blocks with ≥1 predecessor,
/// and the φ's `block` field matches the listing block.
pub fn check_join_point_placement(
    cfg: &Cfg,
    phis: &HashMap<PhiId, Phi>,
) -> Result<(), StructuralError> {
    for raw in 0..cfg.block_count() {
        let b = cfg.block(BlockId(raw));
        let pred_count = cfg.predecessors(b.id).count();
        for &phi_id in &b.phi_list {
            let phi = phis.get(&phi_id).ok_or(StructuralError::UnknownPhi(phi_id))?;
            if phi.block != b.id {
                return Err(StructuralError::PhiBlockMismatch {
                    phi: phi_id,
                    listed_in: b.id,
                    claims: phi.block,
                });
            }
            if pred_count == 0 {
                return Err(StructuralError::PhiWithoutPredecessors { phi: phi_id, block: b.id });
            }
        }
    }
    Ok(())
}

/// Every `ValueId` read by a terminator.
fn terminator_value_uses(t: &Option<Terminator>) -> Vec<ValueId> {
    match t {
        Some(Terminator::CondBranch { cond, .. }) => vec![*cond],
        Some(Terminator::Switch { disc, .. }) => vec![*disc],
        Some(Terminator::Return { value: Some(v) }) => vec![*v],
        Some(Terminator::Throw { value }) => vec![*value],
        _ => Vec::new(),
    }
}

/// Check 4 — operand liveness: every `ValueId` used as a terminator operand
/// or φ operand is defined in `value_defs`; every `InstId` listed in a block
/// has a registered `Instruction` definition; every φ result is registered.
pub fn check_operand_liveness(
    cfg: &Cfg,
    phis: &HashMap<PhiId, Phi>,
    value_defs: &HashMap<ValueId, ValueDefinition>,
) -> Result<(), StructuralError> {
    // Reverse map: instruction -> its result value, for instruction registration.
    let mut inst_result: HashMap<InstId, ValueId> = HashMap::new();
    for (&v, &d) in value_defs {
        if let ValueDefinition::Instruction(inst) = d {
            inst_result.insert(inst, v);
        }
    }
    for raw in 0..cfg.block_count() {
        let b = cfg.block(BlockId(raw));
        for &inst in &b.instructions {
            if !inst_result.contains_key(&inst) {
                return Err(StructuralError::UnregisteredInstruction(inst));
            }
        }
        for v in terminator_value_uses(&b.terminator) {
            if !value_defs.contains_key(&v) {
                return Err(StructuralError::DanglingOperand(v));
            }
        }
        for &phi_id in &b.phi_list {
            let phi = phis.get(&phi_id).ok_or(StructuralError::UnknownPhi(phi_id))?;
            if !value_defs.contains_key(&phi.result) {
                return Err(StructuralError::UnregisteredPhiResult(phi_id));
            }
            for &v in phi.operands.values() {
                if !value_defs.contains_key(&v) {
                    return Err(StructuralError::DanglingOperand(v));
                }
            }
        }
    }
    Ok(())
}

/// Check 5 — CFG consistency: every live edge `e` appears in
/// `block(e.source).successors` and in `block(e.target).predecessors`, and
/// every block-list entry is a live edge of the matching direction. No retired
/// `EdgeId` may be referenced by any block list.
pub fn check_cfg_consistency(cfg: &Cfg) -> Result<(), StructuralError> {
    let nblocks = cfg.block_count();
    // Live-edge direction: edge table -> block lists.
    for (eid, e) in cfg.live_edges() {
        if e.source.0 >= nblocks || e.target.0 >= nblocks {
            return Err(StructuralError::AsymmetricCfg(eid));
        }
        if !cfg.block(e.source).successors.contains(&eid) {
            return Err(StructuralError::AsymmetricCfg(eid));
        }
        if !cfg.block(e.target).predecessors.contains(&eid) {
            return Err(StructuralError::AsymmetricCfg(eid));
        }
    }
    // Block-list direction: block lists -> live edge table (and retired scan).
    for raw in 0..nblocks {
        let b = cfg.block(BlockId(raw));
        let expected_succ: BTreeSet<EdgeId> = cfg.successors(b.id).collect();
        let expected_pred: BTreeSet<EdgeId> = cfg.predecessors(b.id).collect();
        for &eid in &b.successors {
            if cfg.is_edge_retired(eid) {
                return Err(StructuralError::RetiredEdgeReferenced(eid));
            }
            if !expected_succ.contains(&eid) {
                return Err(StructuralError::AsymmetricCfg(eid));
            }
        }
        for &eid in &b.predecessors {
            if cfg.is_edge_retired(eid) {
                return Err(StructuralError::RetiredEdgeReferenced(eid));
            }
            if !expected_pred.contains(&eid) {
                return Err(StructuralError::AsymmetricCfg(eid));
            }
        }
        for &eid in &expected_succ {
            if !b.successors.contains(&eid) {
                return Err(StructuralError::AsymmetricCfg(eid));
            }
        }
        for &eid in &expected_pred {
            if !b.predecessors.contains(&eid) {
                return Err(StructuralError::AsymmetricCfg(eid));
            }
        }
    }
    Ok(())
}

/// Check 6 — termination: every filled block has exactly one terminator.
pub fn check_termination(cfg: &Cfg) -> Result<(), StructuralError> {
    for raw in 0..cfg.block_count() {
        let b = cfg.block(BlockId(raw));
        if b.filled && b.terminator.is_none() {
            return Err(StructuralError::MissingTerminator(b.id));
        }
    }
    Ok(())
}

/// Run all six structural checks in order. `defs` is the builder-supplied
/// definition list (checked for uniqueness, CORRECTION C); `phis` is the φ
/// map keyed by `PhiId`. Returns `Ok(())` iff the module is structurally
/// well-formed.
pub fn verify_structural(
    cfg: &Cfg,
    defs: &[(ValueId, ValueDefinition)],
    phis: &HashMap<PhiId, Phi>,
) -> Result<(), StructuralError> {
    let value_defs = build_value_defs(defs)?; // check 1
    check_phi_operands_match_preds(cfg, phis)?; // check 2 (CORRECTION G)
    check_join_point_placement(cfg, phis)?; // check 3
    check_operand_liveness(cfg, phis, &value_defs)?; // check 4
    check_cfg_consistency(cfg)?; // check 5
    check_termination(cfg)?; // check 6
    Ok(())
}

/// Apply one injectable [`Fault`] to a module under test (A4.7).
///
/// Conventions: the entry block is `BlockId(0)`; `DanglingOperand` rewrites
/// the first φ operand value (in sorted φ order) to the dangling value, or —
/// if no φ has operands — sets the entry block's terminator to
/// `Throw { value }`. `AsymmetricCfg` drops the edge from its source block's
/// `successors` list. `RetiredEdgeReferenced` pushes the (already retired)
/// edge into the entry block's `predecessors` list. Never panics; a fault
/// whose target does not exist is a no-op (the caller picks existing IDs).
pub fn apply_fault(
    cfg: &mut Cfg,
    defs: &mut Vec<(ValueId, ValueDefinition)>,
    phis: &mut HashMap<PhiId, Phi>,
    fault: Fault,
) {
    match fault {
        Fault::DuplicateDef(v) => {
            match defs.iter().find(|(x, _)| *x == v) {
                Some(&(_, d)) => defs.push((v, d)),
                None => {
                    let d = ValueDefinition::InternalDefinition(super::ids::InternalDefId(u32::MAX));
                    defs.push((v, d));
                    defs.push((v, d));
                }
            }
        }
        Fault::MissingPhiOperand { phi, edge } => {
            if let Some(p) = phis.get_mut(&phi) {
                p.operands.remove(&edge);
            }
        }
        Fault::ExtraPhiOperand { phi, edge } => {
            if let Some(p) = phis.get_mut(&phi) {
                // Operand value: a registered value, so the fault is purely
                // the extra edge key (not a dangling value).
                let v = defs.first().map(|(v, _)| *v).unwrap_or(ValueId(0));
                p.operands.insert(edge, v);
            }
        }
        Fault::DanglingOperand(v) => {
            let mut keys: Vec<PhiId> = phis.keys().copied().collect();
            keys.sort();
            let mut applied = false;
            for k in keys {
                if let Some(p) = phis.get_mut(&k) {
                    if let Some(first) = p.operands.values_mut().next() {
                        *first = v;
                        applied = true;
                        break;
                    }
                }
            }
            if !applied && cfg.block_count() > 0 {
                cfg.block_mut(BlockId(0)).terminator = Some(Terminator::Throw { value: v });
            }
        }
        Fault::AsymmetricCfg(e) => {
            if let Some(edge) = cfg.edge(e) {
                let src = edge.source;
                if src.0 < cfg.block_count() {
                    cfg.block_mut(src).successors.retain(|&x| x != e);
                }
            }
        }
        Fault::MissingTerminator(b) => {
            if b.0 < cfg.block_count() {
                cfg.block_mut(b).terminator = None;
            }
        }
        Fault::RetiredEdgeReferenced(e) => {
            if cfg.block_count() > 0 {
                cfg.block_mut(BlockId(0)).predecessors.push(e);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::pcssa::block::PhiState;
    use crate::ir::pcssa::edge::{EdgeKind, EdgeOrigin};
    use crate::ir::pcssa::ids::{ConstantId, EntryDefId, InternalDefId, ParamId};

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

    /// A small valid SSA module, built by hand:
    ///
    /// ```text
    /// B0 (entry): inst I0; CondBranch(v3) -> B1 / B2     (edges e0, e1)
    /// B1:          inst I1; Jump -> B3                   (edge e2)
    /// B2:          inst I2; Jump -> B3                   (edge e3)
    /// B3 (join):   φ0(e2: v4, e3: v5) = v6; inst I3; Return(v7)
    /// ```
    struct ValidSsa {
        cfg: Cfg,
        defs: Vec<(ValueId, ValueDefinition)>,
        phis: HashMap<PhiId, Phi>,
    }

    /// Add a live edge AND mirror it into the block predecessor/successor
    /// lists (the verifier's check 5 requires the mirror; `Cfg::add_edge`
    /// does not maintain it).
    fn add_mirrored(cfg: &mut Cfg, s: BlockId, t: BlockId) -> EdgeId {
        let e = cfg
            .add_edge(s, t, EdgeKind::Normal, EdgeOrigin::BlockExit)
            .expect("add_edge");
        cfg.block_mut(s).successors.push(e);
        cfg.block_mut(t).predecessors.push(e);
        e
    }

    fn build_valid_ssa() -> ValidSsa {
        let mut cfg = Cfg::new();
        let b0 = cfg.add_block();
        let b1 = cfg.add_block();
        let b2 = cfg.add_block();
        let b3 = cfg.add_block();

        let v_param = ValueId(0);
        let v_entry = ValueId(1);
        let v_const = ValueId(2);
        let v_cond = ValueId(3);
        let v_a = ValueId(4);
        let v_b = ValueId(5);
        let v_phi = ValueId(6);
        let v_ret = ValueId(7);

        let e0 = add_mirrored(&mut cfg, b0, b1);
        let e1 = add_mirrored(&mut cfg, b0, b2);
        let e2 = add_mirrored(&mut cfg, b1, b3);
        let e3 = add_mirrored(&mut cfg, b2, b3);
        let _ = (e0, e1, e2, e3);

        cfg.block_mut(b0).instructions.push(InstId(0));
        cfg.block_mut(b0).set_terminator(Terminator::CondBranch {
            cond: v_cond,
            then: b1,
            r#else: b2,
        });
        cfg.block_mut(b1).instructions.push(InstId(1));
        cfg.block_mut(b1).set_terminator(Terminator::Jump { target: b3 });
        cfg.block_mut(b2).instructions.push(InstId(2));
        cfg.block_mut(b2).set_terminator(Terminator::Jump { target: b3 });

        let mut phi = Phi::new(PhiId(0), v_phi, b3);
        phi.add_operand(e2, v_a);
        phi.add_operand(e3, v_b);
        phi.state = PhiState::Completed;
        cfg.block_mut(b3).phi_list.push(PhiId(0));
        cfg.block_mut(b3).instructions.push(InstId(3));
        cfg.block_mut(b3).set_terminator(Terminator::Return { value: Some(v_ret) });

        let defs = vec![
            (v_param, ValueDefinition::Parameter(ParamId(0))),
            (v_entry, ValueDefinition::EntryDefinition(EntryDefId(0))),
            (v_const, ValueDefinition::Constant(ConstantId(0))),
            (v_cond, ValueDefinition::Instruction(InstId(0))),
            (v_a, ValueDefinition::Instruction(InstId(1))),
            (v_b, ValueDefinition::Instruction(InstId(2))),
            // A φ result is not an ordinary instruction: it registers as an
            // internal definition (CORRECTION C's fifth kind).
            (v_phi, ValueDefinition::InternalDefinition(InternalDefId(0))),
            (v_ret, ValueDefinition::Instruction(InstId(3))),
        ];
        let mut phis = HashMap::new();
        phis.insert(PhiId(0), phi);
        ValidSsa { cfg, defs, phis }
    }

    fn verify(s: &ValidSsa) -> Result<(), StructuralError> {
        verify_structural(&s.cfg, &s.defs, &s.phis)
    }

    #[test]
    fn valid_ssa_is_accepted_by_all_six_checks() {
        let s = build_valid_ssa();
        assert!(verify(&s).is_ok(), "valid SSA rejected: {:?}", verify(&s).err());
        // Each check individually.
        let defs_map = build_value_defs(&s.defs).expect("check 1");
        assert!(check_unique_definitions(&s.defs).is_ok());
        assert!(check_phi_operands_match_preds(&s.cfg, &s.phis).is_ok());
        assert!(check_join_point_placement(&s.cfg, &s.phis).is_ok());
        assert!(check_operand_liveness(&s.cfg, &s.phis, &defs_map).is_ok());
        assert!(check_cfg_consistency(&s.cfg).is_ok());
        assert!(check_termination(&s.cfg).is_ok());
    }

    #[test]
    fn fault_duplicate_def_is_rejected() {
        let mut s = build_valid_ssa();
        apply_fault(&mut s.cfg, &mut s.defs, &mut s.phis, Fault::DuplicateDef(ValueId(3)));
        assert_eq!(verify(&s), Err(StructuralError::DuplicateDef(ValueId(3))));
    }

    #[test]
    fn fault_two_values_claiming_one_instruction_is_rejected() {
        let mut s = build_valid_ssa();
        s.defs.push((ValueId(42), ValueDefinition::Instruction(InstId(0))));
        assert_eq!(verify(&s), Err(StructuralError::DuplicateDef(ValueId(42))));
    }

    #[test]
    fn fault_missing_phi_operand_is_rejected() {
        let mut s = build_valid_ssa();
        let e2 = s.cfg.live_edges().map(|(e, _)| e).find(|&e| {
            s.cfg.edge(e).map_or(false, |ed| ed.target == BlockId(3) && ed.source == BlockId(1))
        }).expect("e2");
        apply_fault(
            &mut s.cfg,
            &mut s.defs,
            &mut s.phis,
            Fault::MissingPhiOperand { phi: PhiId(0), edge: e2 },
        );
        assert_eq!(
            verify(&s),
            Err(StructuralError::MissingPhiOperand { phi: PhiId(0), edge: e2 })
        );
    }

    #[test]
    fn fault_extra_phi_operand_is_rejected() {
        let mut s = build_valid_ssa();
        // e0: B0 -> B1, live but not an incoming edge of B3.
        let e0 = s.cfg.live_edges().map(|(e, _)| e).find(|&e| {
            s.cfg.edge(e).map_or(false, |ed| ed.source == BlockId(0) && ed.target == BlockId(1))
        }).expect("e0");
        apply_fault(
            &mut s.cfg,
            &mut s.defs,
            &mut s.phis,
            Fault::ExtraPhiOperand { phi: PhiId(0), edge: e0 },
        );
        assert_eq!(
            verify(&s),
            Err(StructuralError::ExtraPhiOperand { phi: PhiId(0), edge: e0 })
        );
    }

    #[test]
    fn fault_dangling_operand_is_rejected() {
        let mut s = build_valid_ssa();
        apply_fault(&mut s.cfg, &mut s.defs, &mut s.phis, Fault::DanglingOperand(ValueId(999)));
        assert_eq!(verify(&s), Err(StructuralError::DanglingOperand(ValueId(999))));
    }

    #[test]
    fn fault_asymmetric_cfg_is_rejected() {
        let mut s = build_valid_ssa();
        let e0 = s.cfg.live_edges().map(|(e, _)| e).find(|&e| {
            s.cfg.edge(e).map_or(false, |ed| ed.source == BlockId(0) && ed.target == BlockId(1))
        }).expect("e0");
        apply_fault(&mut s.cfg, &mut s.defs, &mut s.phis, Fault::AsymmetricCfg(e0));
        assert_eq!(verify(&s), Err(StructuralError::AsymmetricCfg(e0)));
    }

    #[test]
    fn fault_missing_terminator_is_rejected() {
        let mut s = build_valid_ssa();
        apply_fault(&mut s.cfg, &mut s.defs, &mut s.phis, Fault::MissingTerminator(BlockId(3)));
        assert_eq!(verify(&s), Err(StructuralError::MissingTerminator(BlockId(3))));
    }

    #[test]
    fn fault_retired_edge_referenced_is_rejected() {
        let mut s = build_valid_ssa();
        let e0 = s.cfg.live_edges().map(|(e, _)| e).find(|&e| {
            s.cfg.edge(e).map_or(false, |ed| ed.source == BlockId(0) && ed.target == BlockId(1))
        }).expect("e0");
        s.cfg.remove_edge(e0).expect("remove_edge");
        apply_fault(&mut s.cfg, &mut s.defs, &mut s.phis, Fault::RetiredEdgeReferenced(e0));
        assert_eq!(verify(&s), Err(StructuralError::RetiredEdgeReferenced(e0)));
    }

    /// CORRECTION G: a block with multiple predecessors does NOT require a φ.
    /// The verifier must accept a multi-pred join block with no φ at all.
    #[test]
    fn multi_pred_block_without_phi_is_accepted() {
        let mut s = build_valid_ssa();
        let b4 = s.cfg.add_block();
        add_mirrored(&mut s.cfg, BlockId(1), b4);
        add_mirrored(&mut s.cfg, BlockId(2), b4);
        s.cfg.block_mut(b4).set_terminator(Terminator::Return { value: None });
        assert_eq!(s.cfg.predecessors(b4).count(), 2);
        assert!(s.cfg.block(b4).phi_list.is_empty());
        assert!(verify(&s).is_ok(), "multi-pred block without φ must be accepted: {:?}", verify(&s).err());
    }

    /// φ with parallel edges (same source→target pair, distinct EdgeIds):
    /// each EdgeId carries its own operand — accepted, distinct per edge.
    #[test]
    fn phi_with_parallel_edges_has_distinct_operands_per_edge() {
        let mut s = build_valid_ssa();
        let b3 = BlockId(3);
        // Second parallel edge B1 -> B3.
        let e4 = add_mirrored(&mut s.cfg, BlockId(1), b3);
        let phi = s.phis.get_mut(&PhiId(0)).expect("phi");
        phi.add_operand(e4, ValueId(2)); // v_const, registered
        assert_eq!(phi.operands.len(), 3, "parallel edges give distinct operands");
        assert_eq!(s.cfg.predecessors(b3).count(), 3);
        assert!(verify(&s).is_ok(), "parallel-edge φ must be accepted: {:?}", verify(&s).err());
        let phi = &s.phis[&PhiId(0)];
        let vals: Vec<ValueId> = phi.operands.values().copied().collect();
        assert_eq!(vals.len(), 3);
        // Distinct EdgeId keys, one operand each.
        assert_eq!(phi.operands.keys().copied().collect::<Vec<_>>().len(), 3);
    }

    #[test]
    fn phi_in_predicessorless_block_is_rejected() {
        let mut s = build_valid_ssa();
        // Entry block B0 has zero predecessors; a φ there violates check 3.
        let phi = Phi::new(PhiId(1), ValueId(8), BlockId(0));
        s.phis.insert(PhiId(1), phi);
        s.defs.push((ValueId(8), ValueDefinition::InternalDefinition(InternalDefId(1))));
        s.cfg.block_mut(BlockId(0)).phi_list.push(PhiId(1));
        assert_eq!(
            verify(&s),
            Err(StructuralError::PhiWithoutPredecessors { phi: PhiId(1), block: BlockId(0) })
        );
    }

    #[test]
    fn unknown_phi_in_phi_list_is_rejected() {
        let mut s = build_valid_ssa();
        s.cfg.block_mut(BlockId(3)).phi_list.push(PhiId(99));
        assert_eq!(verify(&s), Err(StructuralError::UnknownPhi(PhiId(99))));
    }

    #[test]
    fn phi_block_mismatch_is_rejected() {
        let mut s = build_valid_ssa();
        // φ claims block B2 but is listed in B3. Give it operands for all of
        // B3's predecessors so check 2 passes and check 3 is what fires.
        let b3 = BlockId(3);
        let preds: Vec<EdgeId> = s.cfg.predecessors(b3).collect();
        let mut phi = Phi::new(PhiId(1), ValueId(8), BlockId(2));
        for (i, &e) in preds.iter().enumerate() {
            phi.add_operand(e, ValueId(4 + i as u32)); // registered values
        }
        s.phis.insert(PhiId(1), phi);
        s.defs.push((ValueId(8), ValueDefinition::InternalDefinition(InternalDefId(1))));
        s.cfg.block_mut(b3).phi_list.push(PhiId(1));
        assert_eq!(
            verify(&s),
            Err(StructuralError::PhiBlockMismatch {
                phi: PhiId(1),
                listed_in: b3,
                claims: BlockId(2),
            })
        );
    }

    #[test]
    fn unregistered_instruction_is_rejected() {
        let mut s = build_valid_ssa();
        s.cfg.block_mut(BlockId(1)).instructions.push(InstId(77));
        assert_eq!(verify(&s), Err(StructuralError::UnregisteredInstruction(InstId(77))));
    }

    #[test]
    fn unregistered_phi_result_is_rejected() {
        let mut s = build_valid_ssa();
        let phi = s.phis.get_mut(&PhiId(0)).expect("phi");
        phi.result = ValueId(555); // not in defs
        assert_eq!(verify(&s), Err(StructuralError::UnregisteredPhiResult(PhiId(0))));
    }

    /// Pick a random fault against the current module shape (deterministic
    /// PRNG). Pools can be empty mid-sequence (edges retired by earlier
    /// faults), so each arm guards its pool and falls back to `DuplicateDef`,
    /// which is always effective.
    fn random_fault(rng: &mut XorShift, s: &ValidSsa) -> Fault {
        let b3 = BlockId(3);
        let preds: Vec<EdgeId> = s.cfg.predecessors(b3).collect();
        let live: Vec<EdgeId> = s.cfg.live_edges().map(|(e, _)| e).collect();
        let non_preds: Vec<EdgeId> = live.iter().copied().filter(|e| !preds.contains(e)).collect();
        fn dup_fault(rng: &mut XorShift, s: &ValidSsa) -> Fault {
            Fault::DuplicateDef(s.defs[rng.below(s.defs.len() as u32) as usize].0)
        }
        match rng.below(7) {
            0 => dup_fault(rng, s),
            1 if !preds.is_empty() => Fault::MissingPhiOperand {
                phi: PhiId(0),
                edge: preds[rng.below(preds.len() as u32) as usize],
            },
            2 if !non_preds.is_empty() => Fault::ExtraPhiOperand {
                phi: PhiId(0),
                edge: non_preds[rng.below(non_preds.len() as u32) as usize],
            },
            3 => Fault::DanglingOperand(ValueId(1000 + rng.below(1000))),
            4 if !live.is_empty() => Fault::AsymmetricCfg(live[rng.below(live.len() as u32) as usize]),
            5 => Fault::MissingTerminator(b3),
            6 if !live.is_empty() => {
                // The test retires this edge before applying, so the
                // reference is to a retired ID.
                Fault::RetiredEdgeReferenced(live[rng.below(live.len() as u32) as usize])
            }
            _ => dup_fault(rng, s),
        }
    }

    /// A4.8 fuzz: 1000 random fault injections — every one must be rejected,
    /// and all 7 fault variants must be exercised.
    #[test]
    fn fuzz_1000_random_fault_injections_all_rejected() {
        let mut rng = XorShift(0xA4F0_1234_5678_9ABC);
        let mut exercised = [false; 7];
        for _ in 0..1000 {
            let mut s = build_valid_ssa();
            let fault = random_fault(&mut rng, &s);
            let variant = match fault {
                Fault::DuplicateDef(_) => 0,
                Fault::MissingPhiOperand { .. } => 1,
                Fault::ExtraPhiOperand { .. } => 2,
                Fault::DanglingOperand(_) => 3,
                Fault::AsymmetricCfg(_) => 4,
                Fault::MissingTerminator(_) => 5,
                Fault::RetiredEdgeReferenced(_) => 6,
            };
            if let Fault::RetiredEdgeReferenced(e) = fault {
                s.cfg.remove_edge(e).expect("retire edge for fault");
            }
            exercised[variant] = true;
            apply_fault(&mut s.cfg, &mut s.defs, &mut s.phis, fault);
            let r = verify(&s);
            assert!(r.is_err(), "fault {fault:?} was NOT rejected (verifier said {r:?})");
        }
        assert!(
            exercised.iter().all(|&b| b),
            "all 7 fault variants must be exercised across 1000 injections: {exercised:?}"
        );
    }

    /// A4.8 fuzz: 1000 random *sequences* of 1–4 faults — a valid SSA plus at
    /// least one effective fault must always be rejected (no panic, no Ok).
    #[test]
    fn fuzz_1000_random_fault_sequences_all_rejected() {
        let mut rng = XorShift(0xDEAD_BEEF_CAFE_0001);
        for _ in 0..1000 {
            let mut s = build_valid_ssa();
            let n = 1 + rng.below(4);
            for _ in 0..n {
                let fault = random_fault(&mut rng, &s);
                if let Fault::RetiredEdgeReferenced(e) = fault {
                    let _ = s.cfg.remove_edge(e);
                }
                apply_fault(&mut s.cfg, &mut s.defs, &mut s.phis, fault);
            }
            let r = verify(&s);
            assert!(r.is_err(), "fault sequence was NOT rejected (verifier said {r:?})");
        }
    }

    /// A4.8: the valid SSA must be accepted — repeated 1000 times with fresh
    /// builds (100% valid acceptance, deterministic).
    #[test]
    fn fuzz_1000_valid_modules_all_accepted() {
        for _ in 0..1000 {
            let s = build_valid_ssa();
            assert!(verify(&s).is_ok());
        }
    }

    #[test]
    fn structural_error_display_is_informative() {
        let e = StructuralError::MissingPhiOperand { phi: PhiId(1), edge: EdgeId(2) };
        let msg = format!("{e}");
        assert!(msg.contains("phi"), "{msg}");
        assert!(msg.contains("edge"), "{msg}");
        // std::error::Error is implemented.
        let _: &dyn std::error::Error = &e;
    }
}
