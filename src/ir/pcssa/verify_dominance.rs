//! PC-SSA **edge-aware dominance verifier** — Phase A5 (pc_ssa.md Document 2
//! §2 "Dominance Verifier (Edge-Aware)", Document 1 §4.3, Review Feedback §1).
//!
//! Proves strict SSA — every use dominated by its definition — and makes the
//! check **edge-aware**: a φ operand on an edge is checked for availability at
//! the *source program point* of that edge, not merely at the target block.
//!
//! Rules (pc_ssa.md Document 2 §2):
//! 1. Dominator tree via iterative Cooper–Harvey–Kennedy ([`compute_dominators`]);
//!    entry = `BlockId(0)`, entry dominates itself. The fixpoint iterates
//!    blocks in reverse post-order, index-ordered, so results and the first
//!    reported error are deterministic — the same index-ordered fixpoint
//!    discipline as the legacy `src/verify.rs` liveness pass (which runs on
//!    the *legacy* `ssa::braun` IR and a different property, derived pointers
//!    across MayGC ops; it has no dominance code, so nothing is duplicated).
//! 2. Intra-block ordering: def at index `d` available to use at index `u` iff `d < u`.
//! 3. Ordinary use: instruction `i` in block `B` using `v` defined by `d` —
//!    `d`'s block dominates `B`, or `d` is in `B` textually earlier than `i`.
//! 4. φ operand on a NORMAL edge `e` (`P → B`): available at `P`'s exit — def
//!    block dominates `P`, or def is anywhere in `P` (pc_ssa.md §4.3).
//! 5. φ operand on an EXCEPTIONAL edge (Review Feedback §1 — CRITICAL): def
//!    must dominate the *specific throwing instruction*
//!    (`e.origin = Instruction { inst, phase: ExceptionalCompletion }`), not
//!    just the source block. A def made after the throwing instruction is NOT
//!    available. REPORTED precision decision: the check is at the *program
//!    point* of the throwing instruction (pc_ssa.md §4.3), so the thrower's
//!    own result (def index == throwing index) is also NOT available — a
//!    throwing instruction produces no result. Same block: def idx < throw
//!    idx; other block: def block dominates the thrower's block.
//! 6. Non-instruction definitions (CORRECTION C): params/constants/entry/internal
//!    defs are available at function entry and dominate everything. φ results
//!    (registered as `InternalDefinition` by the builder) are located precisely
//!    via the φ map instead: available from the entry of the φ's own block.
//!
//! REPORTED scoping notes (not silent deviations):
//! - `Unwind`/`Finally` edges use the block-exit rule of rule 4; instruction-
//!   point checking is specified only for `Exceptional` edges.
//! - A normal edge with an `Instruction` origin still uses block-exit
//!   availability (pc_ssa.md §4.3: "for a normal edge from instruction `i` …
//!   available at the end of `i`'s basic block").
//! - An `Exceptional` edge with a `BlockExit` origin violates the CORRECTION A
//!   invariant (`Edge::satisfies_origin_invariant`); it is checked with the
//!   block-exit rule and, on failure, reported with `throwing_inst:
//!   InstId(u32::MAX)` (no instruction origin exists).
//! - Terminator operands have no `InstId`, so they are outside this API's
//!   `inst_uses`; their definedness is the structural verifier's check 4.
//! - A use whose value has no registered definition is reported as not
//!   dominated (the structural verifier owns the dangling-operand error).

use super::block::Phi;
use super::cfg::Cfg;
use super::edge::{EdgeKind, EdgeOrigin, TransferPhase};
use super::ids::{BlockId, EdgeId, InstId, PhiId, ValueId};
use super::value::ValueDefinition;
use std::collections::HashMap;
use std::fmt;

/// A dominance violation found by the edge-aware dominance verifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DominanceError {
    /// An ordinary instruction use whose definition does not dominate it.
    UseBeforeDef { value: ValueId, use_inst: InstId },
    /// A φ operand on a normal (block-exit) edge is not available at the
    /// source block's exit.
    PhiOperandNotAvailableAtNormalEdge { phi: PhiId, edge: EdgeId, value: ValueId },
    /// A φ operand on an exceptional edge is not available at the throwing
    /// instruction's program point (Review Feedback §1).
    PhiOperandNotAvailableAtExceptionalEdge {
        phi: PhiId,
        edge: EdgeId,
        value: ValueId,
        throwing_inst: InstId,
    },
    /// Same-block use whose definition is textually at or after the use.
    IntraBlockUseBeforeDef { value: ValueId, def_idx: usize, use_idx: usize },
}

impl fmt::Display for DominanceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DominanceError::UseBeforeDef { value, use_inst } => {
                write!(f, "use of {value:?} in {use_inst:?} is not dominated by its definition")
            }
            DominanceError::PhiOperandNotAvailableAtNormalEdge { phi, edge, value } => {
                write!(f, "phi {phi:?} operand {value:?} on normal edge {edge:?} not available at source exit")
            }
            DominanceError::PhiOperandNotAvailableAtExceptionalEdge { phi, edge, value, throwing_inst } => {
                write!(f, "phi {phi:?} operand {value:?} on exceptional edge {edge:?} not available at throwing instruction {throwing_inst:?}")
            }
            DominanceError::IntraBlockUseBeforeDef { value, def_idx, use_idx } => {
                write!(f, "intra-block use of {value:?} at index {use_idx} before its def at index {def_idx}")
            }
        }
    }
}

impl std::error::Error for DominanceError {}

/// Compute the immediate-dominator map with the iterative
/// Cooper–Harvey–Kennedy algorithm. Entry is `BlockId(0)` and dominates
/// itself. Only blocks reachable from the entry appear in the map;
/// unreachable blocks are dominated only by themselves (see [`dominates`]).
///
/// Iteration is index-ordered (RPO) with a `changed` flag — the same
/// deterministic fixpoint discipline as `src/verify.rs` — so the result is
/// byte-identical across runs.
pub fn compute_dominators(cfg: &Cfg) -> HashMap<BlockId, BlockId> {
    let n = cfg.block_count() as usize;
    let mut out = HashMap::new();
    if n == 0 {
        return out;
    }
    let entry = BlockId(0);
    // Successor/predecessor lists in edge-index order (deterministic).
    let succs: Vec<Vec<BlockId>> = (0..n as u32)
        .map(|i| cfg.successors(BlockId(i)).filter_map(|e| cfg.edge(e)).map(|e| e.target).collect())
        .collect();
    let preds: Vec<Vec<BlockId>> = (0..n as u32)
        .map(|i| cfg.predecessors(BlockId(i)).filter_map(|e| cfg.edge(e)).map(|e| e.source).collect())
        .collect();
    // Iterative DFS from entry → postorder; RPO = reverse postorder.
    let mut visited = vec![false; n];
    let mut post: Vec<BlockId> = Vec::new();
    let mut stack: Vec<(BlockId, usize)> = vec![(entry, 0)];
    visited[entry.0 as usize] = true;
    while let Some((b, ci)) = stack.pop() {
        let bs = b.0 as usize;
        if ci < succs[bs].len() {
            stack.push((b, ci + 1));
            let t = succs[bs][ci];
            if !visited[t.0 as usize] {
                visited[t.0 as usize] = true;
                stack.push((t, 0));
            }
        } else {
            post.push(b);
        }
    }
    let rpo: Vec<BlockId> = post.iter().rev().copied().collect();
    let mut rpo_index = vec![u32::MAX; n];
    for (i, &b) in rpo.iter().enumerate() {
        rpo_index[b.0 as usize] = i as u32;
    }
    // CHK fixpoint. idom[b] is only ever assigned a node with a smaller RPO
    // index whose own idom is already assigned, so the intersect walk below
    // never leaves the assigned region (and never panics).
    let mut idom: Vec<Option<BlockId>> = vec![None; n];
    idom[entry.0 as usize] = Some(entry);
    fn intersect(
        mut a: BlockId,
        mut b: BlockId,
        idom: &[Option<BlockId>],
        rpo_index: &[u32],
    ) -> BlockId {
        loop {
            if a == b {
                return a;
            }
            let ra = rpo_index[a.0 as usize];
            let rb = rpo_index[b.0 as usize];
            if ra > rb {
                match idom[a.0 as usize] {
                    Some(x) => a = x,
                    None => return a,
                }
            } else if rb > ra {
                match idom[b.0 as usize] {
                    Some(x) => b = x,
                    None => return b,
                }
            } else {
                return a; // equal RPO index, different blocks: unreachable in practice
            }
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for &b in rpo.iter().skip(1) {
            let mut new_idom: Option<BlockId> = None;
            for &p in &preds[b.0 as usize] {
                if idom[p.0 as usize].is_some() {
                    new_idom = Some(match new_idom {
                        None => p,
                        Some(cur) => intersect(cur, p, &idom, &rpo_index),
                    });
                }
            }
            if new_idom.is_some() && new_idom != idom[b.0 as usize] {
                idom[b.0 as usize] = new_idom;
                changed = true;
            }
        }
    }
    for (i, d) in idom.iter().enumerate() {
        if let Some(d) = d {
            out.insert(BlockId(i as u32), *d);
        }
    }
    out
}

/// Does `dom` dominate `b`? Walks the idom chain from `b` upward. The entry
/// block dominates every reachable block; an unreachable block (absent from
/// `idom`) is dominated only by itself.
pub fn dominates(idom: &HashMap<BlockId, BlockId>, dom: BlockId, b: BlockId) -> bool {
    if dom == b {
        return true;
    }
    let mut cur = b;
    loop {
        match idom.get(&cur) {
            None => return false,
            Some(&p) => {
                if p == dom {
                    return true;
                }
                if p == cur {
                    return false; // reached entry without finding dom
                }
                cur = p;
            }
        }
    }
}

/// Where a value's definition becomes available.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DefLoc {
    /// Available at function entry (params, constants, entry/internal defs).
    Universal,
    /// A φ result: available from the entry of its block (before instruction 0).
    BlockEntry(BlockId),
    /// An ordinary instruction result at (block, index).
    Inst(BlockId, usize),
}

/// Run the edge-aware dominance verifier (rules 2–6 above). Returns `Ok(())`
/// iff every use is dominated by its definition, with φ operands checked at
/// their edge's source program point. Iteration is index-ordered (blocks,
/// instructions, sorted φ ids, `BTreeMap` operand order), so the first error
/// reported is deterministic.
pub fn verify_dominance(
    cfg: &Cfg,
    defs: &HashMap<ValueId, ValueDefinition>,
    phis: &HashMap<PhiId, Phi>,
    inst_uses: &HashMap<InstId, Vec<ValueId>>,
) -> Result<(), DominanceError> {
    let idom = compute_dominators(cfg);

    // Instruction placement: InstId -> (block, index within block).
    let mut inst_loc: HashMap<InstId, (BlockId, usize)> = HashMap::new();
    for raw in 0..cfg.block_count() {
        let b = cfg.block(BlockId(raw));
        for (idx, &inst) in b.instructions.iter().enumerate() {
            inst_loc.insert(inst, (b.id, idx));
        }
    }

    // φ result -> φ id. The builder registers φ results as InternalDefinition,
    // so the φ map must be consulted FIRST to locate them precisely.
    let mut phi_of_result: HashMap<ValueId, PhiId> = HashMap::with_capacity(phis.len());
    for (&pid, phi) in phis {
        phi_of_result.insert(phi.result, pid);
    }

    let def_loc = |v: ValueId| -> Option<DefLoc> {
        if let Some(&pid) = phi_of_result.get(&v) {
            return Some(DefLoc::BlockEntry(phis[&pid].block));
        }
        match defs.get(&v)? {
            ValueDefinition::Instruction(inst) => {
                inst_loc.get(inst).map(|&(b, i)| DefLoc::Inst(b, i))
            }
            // CORRECTION C: non-instruction definitions dominate everything.
            _ => Some(DefLoc::Universal),
        }
    };

    // Available at the exit of block `p` (rules 4): def in `p`, or def block
    // dominates `p`, or universal.
    let available_at_exit = |v: ValueId, p: BlockId| -> bool {
        match def_loc(v) {
            None => false,
            Some(DefLoc::Universal) => true,
            Some(DefLoc::BlockEntry(db)) => db == p || dominates(&idom, db, p),
            Some(DefLoc::Inst(db, _)) => db == p || dominates(&idom, db, p),
        }
    };

    // Rules 2+3: ordinary instruction uses + intra-block ordering.
    for raw in 0..cfg.block_count() {
        let b = cfg.block(BlockId(raw));
        for (use_idx, &inst) in b.instructions.iter().enumerate() {
            let uses = match inst_uses.get(&inst) {
                Some(u) => u,
                None => continue,
            };
            for &v in uses {
                match def_loc(v) {
                    None => {
                        return Err(DominanceError::UseBeforeDef { value: v, use_inst: inst });
                    }
                    Some(DefLoc::Universal) => {}
                    Some(DefLoc::BlockEntry(db)) => {
                        if db != b.id && !dominates(&idom, db, b.id) {
                            return Err(DominanceError::UseBeforeDef { value: v, use_inst: inst });
                        }
                    }
                    Some(DefLoc::Inst(db, di)) => {
                        if db == b.id {
                            if di >= use_idx {
                                return Err(DominanceError::IntraBlockUseBeforeDef {
                                    value: v,
                                    def_idx: di,
                                    use_idx,
                                });
                            }
                        } else if !dominates(&idom, db, b.id) {
                            return Err(DominanceError::UseBeforeDef { value: v, use_inst: inst });
                        }
                    }
                }
            }
        }
    }

    // Rules 4+5: φ operands, edge-aware. Sorted φ ids + BTreeMap operand order
    // keep the first error deterministic.
    let mut phi_ids: Vec<PhiId> = phis.keys().copied().collect();
    phi_ids.sort();
    for pid in phi_ids {
        let phi = &phis[&pid];
        for (&edge_id, &v) in &phi.operands {
            let edge = match cfg.edge(edge_id) {
                Some(e) => e,
                None => {
                    // Retired/unknown edge (structural verifier's RetiredEdge-
                    // Referenced); here the operand cannot be shown available.
                    return Err(DominanceError::PhiOperandNotAvailableAtNormalEdge {
                        phi: pid,
                        edge: edge_id,
                        value: v,
                    });
                }
            };
            if edge.kind == EdgeKind::Exceptional {
                // Review Feedback §1: availability at the throwing
                // instruction's program point, not the source block's exit.
                match edge.origin {
                    EdgeOrigin::Instruction { inst, phase } => {
                        let available = match inst_loc.get(&inst) {
                            None => false,
                            Some(&(ib, ii)) => match def_loc(v) {
                                None => false,
                                Some(DefLoc::Universal) => true,
                                Some(DefLoc::BlockEntry(db)) => {
                                    db == ib || dominates(&idom, db, ib)
                                }
                                Some(DefLoc::Inst(db, di)) => {
                                    if db == ib {
                                        match phase {
                                            // After the instruction completed:
                                            // its own def is available.
                                            TransferPhase::AfterInstruction => di <= ii,
                                            // ExceptionalCompletion /
                                            // BeforeInstruction: the program
                                            // point of `inst` is before it
                                            // executes; a def at or after
                                            // `inst` is NOT available when it
                                            // throws (a thrower produces no
                                            // result).
                                            _ => di < ii,
                                        }
                                    } else {
                                        dominates(&idom, db, ib)
                                    }
                                }
                            },
                        };
                        if !available {
                            return Err(DominanceError::PhiOperandNotAvailableAtExceptionalEdge {
                                phi: pid,
                                edge: edge_id,
                                value: v,
                                throwing_inst: inst,
                            });
                        }
                    }
                    EdgeOrigin::BlockExit => {
                        // CORRECTION A invariant violation (exceptional edges
                        // must have an Instruction origin); fall back to the
                        // source block's exit.
                        if !available_at_exit(v, edge.source) {
                            return Err(DominanceError::PhiOperandNotAvailableAtExceptionalEdge {
                                phi: pid,
                                edge: edge_id,
                                value: v,
                                throwing_inst: InstId(u32::MAX),
                            });
                        }
                    }
                }
            } else {
                // Normal/Unwind/Finally: available at the source block's exit.
                if !available_at_exit(v, edge.source) {
                    return Err(DominanceError::PhiOperandNotAvailableAtNormalEdge {
                        phi: pid,
                        edge: edge_id,
                        value: v,
                    });
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::pcssa::block::{Phi, Terminator};
    use crate::ir::pcssa::ids::{EntryDefId, InternalDefId, ParamId};

    /// Add a live edge and mirror it into the block lists (the structural
    /// verifier's check 5 requires the mirror; the dominance verifier itself
    /// reads only the edge table).
    fn mirrored(cfg: &mut Cfg, s: BlockId, t: BlockId, kind: EdgeKind, origin: EdgeOrigin) -> EdgeId {
        let e = cfg.add_edge(s, t, kind, origin).expect("add_edge");
        cfg.block_mut(s).successors.push(e);
        cfg.block_mut(t).predecessors.push(e);
        e
    }

    fn exc_origin(inst: InstId) -> EdgeOrigin {
        EdgeOrigin::Instruction { inst, phase: TransferPhase::ExceptionalCompletion }
    }

    #[test]
    fn same_block_use_before_def_is_rejected() {
        let mut cfg = Cfg::new();
        let b0 = cfg.add_block();
        cfg.block_mut(b0).instructions.push(InstId(0));
        cfg.block_mut(b0).instructions.push(InstId(1));
        cfg.block_mut(b0).set_terminator(Terminator::Return { value: None });
        let mut defs = HashMap::new();
        defs.insert(ValueId(0), ValueDefinition::Instruction(InstId(1))); // later def
        defs.insert(ValueId(1), ValueDefinition::Instruction(InstId(0)));
        let mut inst_uses = HashMap::new();
        inst_uses.insert(InstId(0), vec![ValueId(0)]); // inst 0 uses the def of inst 1
        let phis = HashMap::new();
        assert_eq!(
            verify_dominance(&cfg, &defs, &phis, &inst_uses),
            Err(DominanceError::IntraBlockUseBeforeDef { value: ValueId(0), def_idx: 1, use_idx: 0 })
        );
    }

    #[test]
    fn same_block_def_before_use_is_accepted() {
        let mut cfg = Cfg::new();
        let b0 = cfg.add_block();
        cfg.block_mut(b0).instructions.push(InstId(0));
        cfg.block_mut(b0).instructions.push(InstId(1));
        cfg.block_mut(b0).set_terminator(Terminator::Return { value: None });
        let mut defs = HashMap::new();
        defs.insert(ValueId(0), ValueDefinition::Instruction(InstId(0)));
        let mut inst_uses = HashMap::new();
        inst_uses.insert(InstId(1), vec![ValueId(0)]); // def idx 0 < use idx 1
        let phis = HashMap::new();
        assert!(verify_dominance(&cfg, &defs, &phis, &inst_uses).is_ok());
    }

    /// CRITICAL (Review Feedback §1): B0 = [inst0 defines v_before, inst1
    /// THROWS, inst2 defines v_after]. Exceptional edge from inst1 → handler
    /// B1. A φ operand on that edge defined by inst2 (AFTER the thrower) must
    /// be rejected even though it is available at B0's exit.
    #[test]
    fn exceptional_edge_operand_defined_after_throwing_inst_is_rejected() {
        let mut cfg = Cfg::new();
        let b0 = cfg.add_block();
        let b1 = cfg.add_block(); // handler
        let b2 = cfg.add_block();
        cfg.block_mut(b0).instructions.push(InstId(0)); // defines v_before
        cfg.block_mut(b0).instructions.push(InstId(1)); // THROWER
        cfg.block_mut(b0).instructions.push(InstId(2)); // defines v_after
        cfg.block_mut(b0).set_terminator(Terminator::Jump { target: b2 });
        let e_exc = mirrored(&mut cfg, b0, b1, EdgeKind::Exceptional, exc_origin(InstId(1)));
        let _e_norm = mirrored(&mut cfg, b0, b2, EdgeKind::Normal, EdgeOrigin::BlockExit);
        cfg.block_mut(b1).set_terminator(Terminator::Return { value: None });
        cfg.block_mut(b2).set_terminator(Terminator::Return { value: None });

        let mut defs = HashMap::new();
        defs.insert(ValueId(0), ValueDefinition::Instruction(InstId(0))); // v_before
        defs.insert(ValueId(1), ValueDefinition::Instruction(InstId(1))); // thrower's own result
        defs.insert(ValueId(2), ValueDefinition::Instruction(InstId(2))); // v_after
        defs.insert(ValueId(3), ValueDefinition::Parameter(ParamId(0))); // universal
        defs.insert(ValueId(9), ValueDefinition::InternalDefinition(InternalDefId(0))); // φ result
        let inst_uses = HashMap::new();

        let check = |operand: ValueId| {
            let mut phis = HashMap::new();
            let mut phi = Phi::new(PhiId(0), ValueId(9), b1);
            phi.add_operand(e_exc, operand);
            phis.insert(PhiId(0), phi);
            verify_dominance(&cfg, &defs, &phis, &inst_uses)
        };

        // Def AFTER the throwing instruction → rejected (the critical case:
        // available at B0's exit, NOT at inst1's program point).
        assert_eq!(
            check(ValueId(2)),
            Err(DominanceError::PhiOperandNotAvailableAtExceptionalEdge {
                phi: PhiId(0),
                edge: e_exc,
                value: ValueId(2),
                throwing_inst: InstId(1),
            })
        );
        // Def BY the throwing instruction itself (def idx == throw idx) →
        // rejected: the program point of inst1 is before it executes, and a
        // thrower produces no result (REPORTED strict reading of §4.3).
        assert_eq!(
            check(ValueId(1)),
            Err(DominanceError::PhiOperandNotAvailableAtExceptionalEdge {
                phi: PhiId(0),
                edge: e_exc,
                value: ValueId(1),
                throwing_inst: InstId(1),
            })
        );
        // Def BEFORE the throwing instruction in the same block → accepted.
        assert!(check(ValueId(0)).is_ok());
        // Universal def (param) → accepted.
        assert!(check(ValueId(3)).is_ok());
    }

    /// Exceptional edge whose operand is defined in a block that dominates
    /// the thrower's block → accepted.
    #[test]
    fn exceptional_edge_operand_dominating_thrower_block_is_accepted() {
        let mut cfg = Cfg::new();
        let b0 = cfg.add_block();
        let b1 = cfg.add_block();
        let b2 = cfg.add_block(); // handler
        cfg.block_mut(b0).instructions.push(InstId(0)); // defines v0 in B0
        cfg.block_mut(b0).set_terminator(Terminator::Jump { target: b1 });
        cfg.block_mut(b1).instructions.push(InstId(1)); // THROWER in B1
        cfg.block_mut(b1).set_terminator(Terminator::Unreachable);
        let _e01 = mirrored(&mut cfg, b0, b1, EdgeKind::Normal, EdgeOrigin::BlockExit);
        let e_exc = mirrored(&mut cfg, b1, b2, EdgeKind::Exceptional, exc_origin(InstId(1)));
        cfg.block_mut(b2).set_terminator(Terminator::Return { value: None });

        let mut defs = HashMap::new();
        defs.insert(ValueId(0), ValueDefinition::Instruction(InstId(0)));
        defs.insert(ValueId(9), ValueDefinition::InternalDefinition(InternalDefId(0)));
        let mut phis = HashMap::new();
        let mut phi = Phi::new(PhiId(0), ValueId(9), b2);
        phi.add_operand(e_exc, ValueId(0)); // B0 dominates B1 → available at inst1
        phis.insert(PhiId(0), phi);
        let inst_uses = HashMap::new();
        assert!(verify_dominance(&cfg, &defs, &phis, &inst_uses).is_ok());
    }

    /// Normal edge: operand defined at the LAST instruction of the source
    /// block is available at the source exit → accepted.
    #[test]
    fn normal_edge_operand_available_at_source_exit_is_accepted() {
        let mut cfg = Cfg::new();
        let b0 = cfg.add_block();
        let b1 = cfg.add_block();
        cfg.block_mut(b0).instructions.push(InstId(0)); // defines v0 (last inst of B0)
        cfg.block_mut(b0).set_terminator(Terminator::Jump { target: b1 });
        let e01 = mirrored(&mut cfg, b0, b1, EdgeKind::Normal, EdgeOrigin::BlockExit);
        cfg.block_mut(b1).set_terminator(Terminator::Return { value: None });
        let mut defs = HashMap::new();
        defs.insert(ValueId(0), ValueDefinition::Instruction(InstId(0)));
        defs.insert(ValueId(9), ValueDefinition::InternalDefinition(InternalDefId(0)));
        let mut phis = HashMap::new();
        let mut phi = Phi::new(PhiId(0), ValueId(9), b1);
        phi.add_operand(e01, ValueId(0));
        phis.insert(PhiId(0), phi);
        let inst_uses = HashMap::new();
        assert!(verify_dominance(&cfg, &defs, &phis, &inst_uses).is_ok());
    }

    /// Normal edge: operand defined in a block that neither is the source nor
    /// dominates it → rejected.
    #[test]
    fn normal_edge_operand_not_available_at_source_is_rejected() {
        // B0→B1, B0→B2, B1→B2. idom(B2)=B0; B1 does not dominate B0.
        let mut cfg = Cfg::new();
        let b0 = cfg.add_block();
        let b1 = cfg.add_block();
        let b2 = cfg.add_block();
        cfg.block_mut(b0).instructions.push(InstId(0)); // defines v0 in B0
        cfg.block_mut(b1).instructions.push(InstId(1)); // defines v1 in B1
        cfg.block_mut(b0).set_terminator(Terminator::CondBranch {
            cond: ValueId(0),
            then: b1,
            r#else: b2,
        });
        cfg.block_mut(b1).set_terminator(Terminator::Jump { target: b2 });
        let e01 = mirrored(&mut cfg, b0, b1, EdgeKind::Normal, EdgeOrigin::BlockExit);
        let e02 = mirrored(&mut cfg, b0, b2, EdgeKind::Normal, EdgeOrigin::BlockExit);
        let e12 = mirrored(&mut cfg, b1, b2, EdgeKind::Normal, EdgeOrigin::BlockExit);
        cfg.block_mut(b2).set_terminator(Terminator::Return { value: None });
        let mut defs = HashMap::new();
        defs.insert(ValueId(0), ValueDefinition::Instruction(InstId(0)));
        defs.insert(ValueId(1), ValueDefinition::Instruction(InstId(1)));
        defs.insert(ValueId(9), ValueDefinition::InternalDefinition(InternalDefId(0)));
        let inst_uses = HashMap::new();

        let check = |op_e02: ValueId| {
            let mut phis = HashMap::new();
            let mut phi = Phi::new(PhiId(0), ValueId(9), b2);
            phi.add_operand(e02, op_e02);
            phi.add_operand(e12, ValueId(1)); // def in source B1 → fine
            phi.add_operand(e01, ValueId(0)); // not a pred of B2, but dominance only reads the edge table
            phis.insert(PhiId(0), phi);
            verify_dominance(&cfg, &defs, &phis, &inst_uses)
        };
        // Operand on e02 (source B0) defined in B1: B1 != B0 and B1 does not
        // dominate B0 → rejected. (e02 is the smallest EdgeId, so it is
        // reported first.)
        assert_eq!(
            check(ValueId(1)),
            Err(DominanceError::PhiOperandNotAvailableAtNormalEdge {
                phi: PhiId(0),
                edge: e02,
                value: ValueId(1),
            })
        );
        // Operand on e02 defined in B0 (the source) → accepted.
        assert!(check(ValueId(0)).is_ok());
    }

    /// Loop: φ in the header fed by the entry edge and the backedge; the φ
    /// result used in the body and exit is dominated by the header → accepted.
    /// Negative: using the φ result in the entry block, or the loop-carried
    /// def in the header, is rejected.
    #[test]
    fn loop_phi_backedge_operand_dominates_header_uses() {
        // B0 → B1 (header); B1 → B2 (body); B2 → B1 (backedge); B1 → B3 (exit).
        let mut cfg = Cfg::new();
        let b0 = cfg.add_block();
        let b1 = cfg.add_block();
        let b2 = cfg.add_block();
        let b3 = cfg.add_block();
        cfg.block_mut(b0).instructions.push(InstId(0));
        cfg.block_mut(b0).set_terminator(Terminator::Jump { target: b1 });
        cfg.block_mut(b1).set_terminator(Terminator::CondBranch {
            cond: ValueId(5),
            then: b2,
            r#else: b3,
        });
        cfg.block_mut(b2).instructions.push(InstId(1)); // defines v_loop, uses v_phi
        cfg.block_mut(b2).set_terminator(Terminator::Jump { target: b1 });
        cfg.block_mut(b3).instructions.push(InstId(2)); // uses v_phi
        cfg.block_mut(b3).set_terminator(Terminator::Return { value: None });
        let e01 = mirrored(&mut cfg, b0, b1, EdgeKind::Normal, EdgeOrigin::BlockExit);
        let e12 = mirrored(&mut cfg, b1, b2, EdgeKind::Normal, EdgeOrigin::BlockExit);
        let e21 = mirrored(&mut cfg, b2, b1, EdgeKind::Normal, EdgeOrigin::BlockExit);
        let _e13 = mirrored(&mut cfg, b1, b3, EdgeKind::Normal, EdgeOrigin::BlockExit);

        let mut defs = HashMap::new();
        defs.insert(ValueId(0), ValueDefinition::EntryDefinition(EntryDefId(0))); // v_entry
        defs.insert(ValueId(1), ValueDefinition::Instruction(InstId(1))); // v_loop (in B2)
        defs.insert(ValueId(5), ValueDefinition::Parameter(ParamId(0))); // cond
        defs.insert(ValueId(9), ValueDefinition::InternalDefinition(InternalDefId(0))); // v_phi
        let mut phis = HashMap::new();
        let mut phi = Phi::new(PhiId(0), ValueId(9), b1);
        phi.add_operand(e01, ValueId(0)); // entry edge: universal def
        phi.add_operand(e21, ValueId(1)); // backedge: def in source B2 → available at exit
        phis.insert(PhiId(0), phi);
        let mut inst_uses = HashMap::new();
        inst_uses.insert(InstId(1), vec![ValueId(9)]); // v_phi in B2: B1 dominates B2 → ok
        inst_uses.insert(InstId(2), vec![ValueId(9)]); // v_phi in B3: B1 dominates B3 → ok
        assert!(verify_dominance(&cfg, &defs, &phis, &inst_uses).is_ok());

        // Negative: v_phi used in B0 (header B1 does not dominate B0).
        inst_uses.insert(InstId(0), vec![ValueId(9)]);
        assert_eq!(
            verify_dominance(&cfg, &defs, &phis, &inst_uses),
            Err(DominanceError::UseBeforeDef { value: ValueId(9), use_inst: InstId(0) })
        );
        // Negative: v_loop (defined in B2) used in the header B1.
        let mut inst_uses2 = HashMap::new();
        inst_uses2.insert(InstId(0), vec![ValueId(1)]);
        assert_eq!(
            verify_dominance(&cfg, &defs, &phis, &inst_uses2),
            Err(DominanceError::UseBeforeDef { value: ValueId(1), use_inst: InstId(0) })
        );
    }

    #[test]
    fn dominators_on_diamond() {
        let mut cfg = Cfg::new();
        let b0 = cfg.add_block();
        let b1 = cfg.add_block();
        let b2 = cfg.add_block();
        let b3 = cfg.add_block();
        mirrored(&mut cfg, b0, b1, EdgeKind::Normal, EdgeOrigin::BlockExit);
        mirrored(&mut cfg, b0, b2, EdgeKind::Normal, EdgeOrigin::BlockExit);
        mirrored(&mut cfg, b1, b3, EdgeKind::Normal, EdgeOrigin::BlockExit);
        mirrored(&mut cfg, b2, b3, EdgeKind::Normal, EdgeOrigin::BlockExit);
        let idom = compute_dominators(&cfg);
        assert_eq!(idom[&b0], b0);
        assert_eq!(idom[&b1], b0);
        assert_eq!(idom[&b2], b0);
        assert_eq!(idom[&b3], b0, "join of a diamond is dominated by the entry");
        assert!(dominates(&idom, b0, b3));
        assert!(!dominates(&idom, b1, b2));
        assert!(!dominates(&idom, b3, b0));
    }

    #[test]
    fn dominators_on_loop_with_backedge() {
        let mut cfg = Cfg::new();
        let b0 = cfg.add_block();
        let b1 = cfg.add_block();
        let b2 = cfg.add_block();
        let b3 = cfg.add_block();
        mirrored(&mut cfg, b0, b1, EdgeKind::Normal, EdgeOrigin::BlockExit);
        mirrored(&mut cfg, b1, b2, EdgeKind::Normal, EdgeOrigin::BlockExit);
        mirrored(&mut cfg, b2, b1, EdgeKind::Normal, EdgeOrigin::BlockExit); // backedge
        mirrored(&mut cfg, b1, b3, EdgeKind::Normal, EdgeOrigin::BlockExit);
        let idom = compute_dominators(&cfg);
        assert_eq!(idom[&b1], b0, "header idom is the entry, not the backedge source");
        assert_eq!(idom[&b2], b1);
        assert_eq!(idom[&b3], b1);
    }

    /// Deep CFG: 1000-block chain — dominator tree correct (O(N) CHK) and a
    /// valid chain module passes the verifier. An unreachable block is
    /// dominated only by itself.
    #[test]
    fn deep_chain_1000_blocks_dominator_tree_and_verify() {
        let mut cfg = Cfg::new();
        let n = 1000u32;
        let blocks: Vec<BlockId> = (0..n).map(|_| cfg.add_block()).collect();
        for i in 1..n {
            mirrored(&mut cfg, blocks[(i - 1) as usize], blocks[i as usize], EdgeKind::Normal, EdgeOrigin::BlockExit);
        }
        let unreach = cfg.add_block();
        let mut defs = HashMap::new();
        let mut inst_uses = HashMap::new();
        defs.insert(ValueId(0), ValueDefinition::Parameter(ParamId(0)));
        for i in 0..n {
            cfg.block_mut(blocks[i as usize]).instructions.push(InstId(i));
            if i == 0 {
                inst_uses.insert(InstId(0), vec![ValueId(0)]);
            } else {
                defs.insert(ValueId(i), ValueDefinition::Instruction(InstId(i)));
                inst_uses.insert(InstId(i), vec![ValueId(i - 1)]); // def in dominating block i-1
            }
        }
        cfg.block_mut(blocks[(n - 1) as usize]).set_terminator(Terminator::Return { value: None });
        let phis = HashMap::new();

        let idom = compute_dominators(&cfg);
        assert_eq!(idom.len(), n as usize);
        assert_eq!(idom[&BlockId(0)], BlockId(0), "entry dominates itself");
        for i in 1..n {
            assert_eq!(idom[&BlockId(i)], BlockId(i - 1), "chain idom at block {i}");
        }
        assert!(!idom.contains_key(&unreach), "unreachable block has no idom");
        assert!(dominates(&idom, BlockId(0), BlockId(n - 1)));
        assert!(!dominates(&idom, BlockId(n - 1), BlockId(0)));
        assert!(!dominates(&idom, BlockId(5), unreach));
        assert!(dominates(&idom, unreach, unreach));
        assert!(verify_dominance(&cfg, &defs, &phis, &inst_uses).is_ok());
    }

    #[test]
    fn dominance_error_display_is_informative() {
        let e = DominanceError::PhiOperandNotAvailableAtExceptionalEdge {
            phi: PhiId(1),
            edge: EdgeId(2),
            value: ValueId(3),
            throwing_inst: InstId(4),
        };
        let msg = format!("{e}");
        assert!(msg.contains("phi"), "{msg}");
        assert!(msg.contains("exceptional"), "{msg}");
        assert!(msg.contains("throwing"), "{msg}");
        let _: &dyn std::error::Error = &e;
        let e2 = DominanceError::IntraBlockUseBeforeDef { value: ValueId(1), def_idx: 3, use_idx: 1 };
        assert!(format!("{e2}").contains("intra-block"), "{}", format!("{e2}"));
    }
}
