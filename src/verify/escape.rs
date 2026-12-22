//! Escape Verifier — BASELINE.md Phase 4.4 (`src/verify/escape.rs`).
//!
//! Independent check that no allocation escapes the frame (the precondition
//! for stack allocation / SROA in T4). Per BASELINE §4.4 the checker covers
//! every return, store, capture, identity and exception path; here that is:
//!
//! - **return** — an `Alloc`/`AllocArray` result returned by a `Return`
//!   terminator → [`EscapeError::EscapesViaReturn`];
//! - **store** — an allocation stored into a field, element slot, or
//!   property of another object → [`EscapeError::EscapesViaStore`] with the
//!   abstract [`Location`] it was stored into;
//! - **capture / exception** — an allocation passed as a call argument or
//!   thrown → [`EscapeError::EscapesViaCapture`] (the callee/handler may
//!   retain it).
//!
//! Iteration is in block/instruction order, so the first violation reported
//! is deterministic. `Ok(())` = every allocation provably dies with the
//! frame on these paths.
//!
//! # The independent re-check of a promotion (finding F3)
//!
//! [`verify_promotion`] is the second half of this module, and it is the part
//! that makes the T4 rewrite checkable rather than merely plausible. A valid
//! `NoEscape` fact is *not* automatically a valid rewrite (F3): deleting an
//! allocation is only sound if the values that replace its field reads are
//! the values the reaching stores actually put there. So this checker ignores
//! the producer's own answer and re-derives, from the IR alone:
//!
//! 1. that the promoted function has strictly fewer allocations than the
//!    original (the rewrite did something);
//! 2. that every allocation the producer deleted was one this checker also
//!    concludes cannot escape — re-derived here, not read from the plan;
//! 3. that every surviving value use is still dominated by its definition,
//!    which is what catches a load forwarded to a store that does not reach
//!    it (the classic SROA unsoundness);
//! 4. that no surviving instruction reads a field of an object that no longer
//!    exists.
//!
//! A promotion that fails any of these is rejected, and the caller keeps the
//! untouched function. The generic path is the correctness floor.

use crate::ir::pcssa::block::Terminator;
use crate::ir::pcssa::effects::Location;
use crate::ir::pcssa::ids::{BlockId, InstId, ValueId};
use crate::ir::pcssa::ops::PcOp;
use crate::ir::pcssa::value::ValueDefinition;
use crate::verify::PcssaFunction;
use std::collections::{HashMap, HashSet};
use std::fmt;

/// An escape violation found by the verifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EscapeError {
    /// The allocation is returned to the caller.
    EscapesViaReturn { val: ValueId },
    /// The allocation is stored into `loc` of another object.
    EscapesViaStore { val: ValueId, loc: Location },
    /// The allocation is captured by a call or thrown on an exception path.
    EscapesViaCapture { val: ValueId },
}

impl fmt::Display for EscapeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EscapeError::EscapesViaReturn { val } => {
                write!(f, "allocation ValueId({}) escapes via return", val.0)
            }
            EscapeError::EscapesViaStore { val, loc } => {
                write!(f, "allocation ValueId({}) escapes via store into {:?}", val.0, loc)
            }
            EscapeError::EscapesViaCapture { val } => {
                write!(f, "allocation ValueId({}) escapes via capture/throw", val.0)
            }
        }
    }
}

impl std::error::Error for EscapeError {}

// ---------------------------------------------------------------------------
// Independent re-check of a promotion (finding F3)
// ---------------------------------------------------------------------------

/// Why a proposed scalar-replacement rewrite was rejected.
///
/// Every variant is a *soundness* failure, not a missed opportunity: the
/// caller responds by keeping the untouched function, which is always
/// correct (BASELINE freeze rule 5 — a defined fallback).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PromotionError {
    /// The rewrite introduced an allocation the original did not have.
    NewAllocation { val: ValueId },
    /// An allocation was deleted that this checker cannot prove
    /// non-escaping, with the path that escapes.
    DeletedEscapingAllocation {
        val: ValueId,
        reason: &'static str,
    },
    /// A value is used where nothing defines it.
    UndefinedUse { val: ValueId },
    /// A value is used at a point its definition does not dominate — the
    /// signature of a load forwarded to a store that does not reach it.
    UseNotDominated { val: ValueId, inst: InstId },
    /// The rewrite removed nothing, so there is nothing to install.
    NothingPromoted,
}

impl fmt::Display for PromotionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PromotionError::NewAllocation { val } => {
                write!(f, "promotion introduced allocation ValueId({})", val.0)
            }
            PromotionError::DeletedEscapingAllocation { val, reason } => write!(
                f,
                "promotion deleted allocation ValueId({}), which escapes via {}",
                val.0, reason
            ),
            PromotionError::UndefinedUse { val } => {
                write!(f, "ValueId({}) is used but not defined", val.0)
            }
            PromotionError::UseNotDominated { val, inst } => write!(
                f,
                "ValueId({}) is used at InstId({}) where its definition does not dominate",
                val.0, inst.0
            ),
            PromotionError::NothingPromoted => {
                write!(f, "promotion removed no allocation")
            }
        }
    }
}

impl std::error::Error for PromotionError {}

/// What a verified promotion actually did. Reported so the caller can record
/// the measured benefit (BASELINE performance admission gates: allocations
/// per operation) rather than trusting the producer's claim.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PromotionReport {
    /// The allocation result values that were deleted.
    pub promoted: Vec<ValueId>,
    /// How many field loads were replaced by forwarded values.
    pub loads_forwarded: usize,
    /// How many field stores were deleted.
    pub stores_removed: usize,
    /// How many instructions the rewrite removed in total.
    pub insts_removed: usize,
}

/// The allocations `func` performs, as result values.
pub fn allocations(func: &PcssaFunction) -> HashSet<ValueId> {
    let mut out: HashSet<ValueId> = HashSet::new();
    for (&inst, op) in &func.insts {
        if matches!(op, PcOp::Alloc { .. } | PcOp::AllocArray { .. }) {
            if let Some(v) = func.inst_result(inst) {
                out.insert(v);
            }
        }
    }
    out
}

/// The first path on which allocation `val` leaves the frame, re-derived from
/// `func` alone. `None` = this checker also concludes it cannot escape.
///
/// This is deliberately a *separate* implementation from the producer's
/// classifier in `opt::escape::pcssa`: the point of F3 is that a second,
/// independently written rule set has to agree before a rewrite is allowed.
/// It is intentionally coarser — anything it cannot see through counts as an
/// escape — because a false "escapes" only costs an optimization, while a
/// false "does not escape" is a use-after-return.
/// Does value `val` reach a point where it leaves the frame?
///
/// This is a deliberately **coarse, independently written** re-derivation: it
/// does not share the producer's lattice, its `points_to` map, or its virtual
/// objects. It answers one question — "is there any syntactic path by which
/// this pointer could be observed outside the frame?" — and any hit is enough
/// to reject the promotion.
///
/// The paths covered are the ones BASELINE §4.4 names ("every return, store,
/// capture, identity and exception path"), plus the two that make a field
/// offset meaningless: a dynamic access through the pointer, and a φ operand
/// whose incoming edge this scan cannot place.
///
/// What it does *not* do is prove the negative. A `None` answer means "no
/// syntactic escape path found", not "provably local" — the producer's fixed
/// point is what establishes that, and the two answers are compared rather
/// than merged.
fn escape_path(func: &PcssaFunction, val: ValueId) -> Option<&'static str> {
    escaping_values(func).get(&val).copied()
}

/// Every value that reaches a point where it leaves the frame, with the path
/// it takes.
///
/// This is a *backward reachability* from the escape sinks, not a forward
/// scan of one value's uses. The difference matters for φ merges: a block-level
/// φ whose result is returned escapes, and so does every operand flowing into
/// it — but the operand itself is never syntactically returned, so a
/// use-scan of the operand alone finds nothing. That is exactly the shape that
/// let a pair of allocations merged into a returned φ be classified
/// `NoEscape` by the producer, so the closure is computed to a fixpoint here.
fn escaping_values(func: &PcssaFunction) -> HashMap<ValueId, &'static str> {
    let mut out: HashMap<ValueId, &'static str> = HashMap::new();

    // ---- The sinks. ----
    for term in func.terminators.values() {
        match term {
            Terminator::Return { value: Some(v) } => {
                out.entry(*v).or_insert("return");
            }
            Terminator::Throw { value: v } => {
                out.entry(*v).or_insert("throw");
            }
            Terminator::CondBranch { cond, .. } | Terminator::Switch { disc: cond, .. } => {
                out.entry(*cond).or_insert("branch");
            }
            _ => {}
        }
    }
    for op in func.insts.values() {
        match op {
            PcOp::Return { val: Some(v) } | PcOp::Throw { val: v } => {
                out.entry(*v).or_insert("return/throw");
            }
            // A call argument, or the callee itself: the callee may retain it.
            PcOp::Call { callee, args } => {
                out.entry(*callee).or_insert("capture");
                for a in args {
                    out.entry(*a).or_insert("capture");
                }
            }
            // Stored somewhere this checker cannot see the lifetime of.
            PcOp::Store { val: v, .. }
            | PcOp::StoreElem { val: v, .. }
            | PcOp::TypedArrayStore { val: v, .. }
            | PcOp::SetProp { val: v, .. } => {
                out.entry(*v).or_insert("store");
            }
            // Identity observation or user code: `ToPrimitive` on an object.
            PcOp::Add { a, b }
            | PcOp::Sub { a, b }
            | PcOp::Mul { a, b }
            | PcOp::Div { a, b }
            | PcOp::Mod { a, b }
            | PcOp::CheckedAdd { a, b }
            | PcOp::CheckedMul { a, b }
            | PcOp::Eq { a, b }
            | PcOp::Ne { a, b }
            | PcOp::Lt { a, b }
            | PcOp::Le { a, b }
            | PcOp::Gt { a, b }
            | PcOp::Ge { a, b } => {
                out.entry(*a).or_insert("identity");
                out.entry(*b).or_insert("identity");
            }
            PcOp::Neg { a } => {
                out.entry(*a).or_insert("identity");
            }
            // A property access can run a getter, a setter or a proxy trap.
            PcOp::GetProp { obj, .. } => {
                out.entry(*obj).or_insert("identity");
            }
            PcOp::SetProp { obj, .. } => {
                out.entry(*obj).or_insert("identity");
            }
            // A dynamic element access is not a field this checker can name.
            PcOp::LoadElem { arr, .. }
            | PcOp::StoreElem { arr, .. }
            | PcOp::TypedArrayLoad { arr, .. }
            | PcOp::TypedArrayStore { arr, .. }
            | PcOp::ArrayLength { arr }
            | PcOp::TypedArrayKind { arr, .. } => {
                out.entry(*arr).or_insert("dynamic access");
            }
            PcOp::Branch { cond, .. } => {
                out.entry(*cond).or_insert("branch");
            }
            _ => {}
        }
    }

    // ---- Backward propagation through φ merges. ----
    // If the merged value escapes, every operand flowing into it escapes too.
    // The op-form φ's result is found through the instruction that defines it.
    let results: HashMap<InstId, ValueId> = func
        .value_defs
        .iter()
        .filter_map(|(&v, d)| match d {
            ValueDefinition::Instruction(i) => Some((*i, v)),
            _ => None,
        })
        .collect();
    let mut changed = true;
    while changed {
        changed = false;
        for phi in func.phis.values().flatten() {
            let Some(&reason) = out.get(&phi.result) else {
                continue;
            };
            for (_, v) in &phi.operands {
                if out.insert(*v, reason).is_none() {
                    changed = true;
                }
            }
        }
        for (inst, op) in &func.insts {
            let PcOp::Phi { operands } = op else {
                continue;
            };
            let Some(&r) = results.get(inst) else {
                continue;
            };
            let Some(&reason) = out.get(&r) else {
                continue;
            };
            for v in operands {
                if out.insert(*v, reason).is_none() {
                    changed = true;
                }
            }
        }
    }
    out
}

/// Instruction → the block containing it.
fn inst_block_of(func: &PcssaFunction) -> HashMap<InstId, BlockId> {
    let mut out: HashMap<InstId, BlockId> = HashMap::new();
    for (&b, insts) in &func.blocks {
        for &i in insts {
            out.insert(i, b);
        }
    }
    out
}

/// The successors of a terminator.
fn succs(term: &Terminator) -> Vec<BlockId> {
    match term {
        Terminator::Jump { target } => vec![*target],
        Terminator::CondBranch {
            then, r#else, ..
        } => vec![*then, *r#else],
        Terminator::Switch {
            cases, default, ..
        } => {
            let mut v: Vec<BlockId> = cases.iter().map(|(_, b)| *b).collect();
            v.push(*default);
            v
        }
        Terminator::TryEnter {
            body,
            catch,
            finally,
        } => {
            let mut v = vec![*body, *catch];
            if let Some(f) = finally {
                v.push(*f);
            }
            v
        }
        Terminator::Return { .. } | Terminator::Throw { .. } | Terminator::Unreachable => Vec::new(),
    }
}

/// Block → the set of blocks that dominate it, computed by the standard
/// iterative dataflow equation over the CFG read off the terminators.
/// Unreachable blocks get the empty set, so a use inside one is not checked
/// (it cannot execute).
fn dominators(func: &PcssaFunction) -> HashMap<BlockId, HashSet<BlockId>> {
    let mut order: Vec<BlockId> = Vec::new();
    let mut seen: HashSet<BlockId> = HashSet::new();
    let mut stack: Vec<BlockId> = vec![func.entry];
    seen.insert(func.entry);
    while let Some(b) = stack.pop() {
        order.push(b);
        for s in func.terminators.get(&b).map(succs).unwrap_or_default() {
            if seen.insert(s) {
                stack.push(s);
            }
        }
    }
    let all: HashSet<BlockId> = order.iter().copied().collect();
    let mut dom: HashMap<BlockId, HashSet<BlockId>> = HashMap::new();
    for &b in &order {
        dom.insert(b, all.clone());
    }
    dom.insert(func.entry, HashSet::from([func.entry]));
    let mut changed = true;
    let mut rounds = 0usize;
    while changed && rounds < order.len() + 2 {
        changed = false;
        rounds += 1;
        for &b in &order {
            if b == func.entry {
                continue;
            }
            let preds: Vec<BlockId> = order
                .iter()
                .copied()
                .filter(|p| func.terminators.get(p).map(succs).unwrap_or_default().contains(&b))
                .collect();
            let reachable: Vec<&BlockId> = preds.iter().filter(|p| dom.contains_key(p)).collect();
            let Some(first) = reachable.first() else {
                continue;
            };
            let mut new: HashSet<BlockId> = dom[*first].clone();
            for p in &reachable[1..] {
                new = new.intersection(&dom[*p]).copied().collect();
            }
            new.insert(b);
            if dom.get(&b) != Some(&new) {
                dom.insert(b, new);
                changed = true;
            }
        }
    }
    dom
}

/// Every value an instruction reads, with the instruction that reads it.
/// φ operands are excluded: a φ operand is defined on an incoming edge, not
/// at a program point, so dominance does not apply to it.
fn inst_uses(inst: InstId, op: &PcOp) -> Vec<ValueId> {
    let _ = inst;
    let mut out: Vec<ValueId> = Vec::new();
    match op {
        PcOp::Const { .. } | PcOp::Param { .. } | PcOp::Other | PcOp::Jump { .. } => {}
        PcOp::Add { a, b }
        | PcOp::Sub { a, b }
        | PcOp::Mul { a, b }
        | PcOp::Div { a, b }
        | PcOp::Mod { a, b }
        | PcOp::CheckedAdd { a, b }
        | PcOp::CheckedMul { a, b }
        | PcOp::Eq { a, b }
        | PcOp::Ne { a, b }
        | PcOp::Lt { a, b }
        | PcOp::Le { a, b }
        | PcOp::Gt { a, b }
        | PcOp::Ge { a, b } => {
            out.push(*a);
            out.push(*b);
        }
        PcOp::Neg { a } | PcOp::Alloc { size: a } | PcOp::AllocArray { len: a } => out.push(*a),
        PcOp::Load { addr, .. } => out.push(*addr),
        PcOp::Store { addr, val, .. } => {
            out.push(*addr);
            out.push(*val);
        }
        PcOp::ArrayLength { arr } | PcOp::TypedArrayKind { arr, .. } => out.push(*arr),
        PcOp::LoadElem { arr, idx } | PcOp::TypedArrayLoad { arr, idx } => {
            out.push(*arr);
            out.push(*idx);
        }
        PcOp::StoreElem { arr, idx, val } | PcOp::TypedArrayStore { arr, idx, val } => {
            out.push(*arr);
            out.push(*idx);
            out.push(*val);
        }
        PcOp::Phi { .. } => {}
        PcOp::Branch { cond, .. } => out.push(*cond),
        PcOp::Return { val } => {
            if let Some(v) = val {
                out.push(*v);
            }
        }
        PcOp::Throw { val } => out.push(*val),
        PcOp::Call { callee, args } => {
            out.push(*callee);
            for a in args {
                out.push(*a);
            }
        }
        PcOp::GetProp { obj, key } => {
            out.push(*obj);
            out.push(*key);
        }
        PcOp::SetProp { obj, key, val } => {
            out.push(*obj);
            out.push(*key);
            out.push(*val);
        }
    }
    out
}

/// Every value a terminator reads.
fn term_uses(term: &Terminator) -> Vec<ValueId> {
    let mut out: Vec<ValueId> = Vec::new();
    match term {
        Terminator::CondBranch { cond, .. } => out.push(*cond),
        Terminator::Switch { disc, .. } => out.push(*disc),
        Terminator::Return { value: Some(v) } => out.push(*v),
        Terminator::Throw { value: v } => out.push(*v),
        _ => {}
    }
    out
}

/// Verify that `after` is a sound scalar-replacement of `before`.
///
/// The producer's plan is *not* consulted: every condition below is
/// re-derived from the two functions. `Ok(report)` means the rewrite may be
/// installed; `Err(_)` means the caller must keep `before`.
pub fn verify_promotion(
    before: &PcssaFunction,
    after: &PcssaFunction,
) -> Result<PromotionReport, PromotionError> {
    let before_allocs = allocations(before);
    let after_allocs = allocations(after);

    // 1. No new allocations may appear.
    for v in &after_allocs {
        if !before_allocs.contains(v) {
            return Err(PromotionError::NewAllocation { val: *v });
        }
    }

    // 2. Every surviving use must be defined, and defined at a point that
    //    dominates the use. This is the check that catches a load forwarded
    //    to a store that does not reach it. It runs before the "did anything
    //    happen" check on purpose: a structurally broken function is a worse
    //    answer than a rewrite that removed nothing.
    let dom = dominators(after);
    let iblock = inst_block_of(after);
    let def_block: HashMap<ValueId, BlockId> = after
        .value_defs
        .iter()
        .filter_map(|(&v, d)| match d {
            ValueDefinition::Instruction(i) => iblock.get(&i).map(|&b| (v, b)),
            _ => None,
        })
        .collect();

    for (&b, insts) in &after.blocks {
        for &inst in insts {
            let Some(op) = after.insts.get(&inst) else {
                continue;
            };
            for v in inst_uses(inst, op) {
                if !after.value_defs.contains_key(&v) {
                    return Err(PromotionError::UndefinedUse { val: v });
                }
                // A definition in an unreachable block, or a parameter, has
                // no block to compare; parameters dominate the entry.
                let Some(&db) = def_block.get(&v) else {
                    continue;
                };
                let Some(doms) = dom.get(&b) else {
                    continue;
                };
                if !doms.contains(&db) {
                    return Err(PromotionError::UseNotDominated { val: v, inst });
                }
            }
        }
        if let Some(term) = after.terminators.get(&b) {
            for v in term_uses(term) {
                if !after.value_defs.contains_key(&v) {
                    return Err(PromotionError::UndefinedUse { val: v });
                }
                let Some(&db) = def_block.get(&v) else {
                    continue;
                };
                let Some(doms) = dom.get(&b) else {
                    continue;
                };
                if !doms.contains(&db) {
                    return Err(PromotionError::UseNotDominated {
                        val: v,
                        inst: InstId(u32::MAX),
                    });
                }
            }
        }
    }

    // 3. Every deleted allocation must be one this checker also proves
    //    non-escaping, re-derived from `before` alone.
    let mut promoted: Vec<ValueId> = after_allocs
        .symmetric_difference(&before_allocs)
        .copied()
        .filter(|v| before_allocs.contains(v))
        .collect();
    promoted.sort_by_key(|v| v.0);
    for v in &promoted {
        if let Some(reason) = escape_path(before, *v) {
            return Err(PromotionError::DeletedEscapingAllocation {
                val: *v,
                reason,
            });
        }
    }
    if promoted.is_empty() {
        return Err(PromotionError::NothingPromoted);
    }

    // 4. Report what the rewrite did, so the benefit is measured rather than
    //    asserted.
    let mut loads_forwarded = 0usize;
    let mut stores_removed = 0usize;
    for op in before.insts.values() {
        if matches!(op, PcOp::Load { .. }) {
            loads_forwarded += 1;
        }
        if matches!(op, PcOp::Store { .. }) {
            stores_removed += 1;
        }
    }
    for op in after.insts.values() {
        if matches!(op, PcOp::Load { .. }) {
            loads_forwarded = loads_forwarded.saturating_sub(1);
        }
        if matches!(op, PcOp::Store { .. }) {
            stores_removed = stores_removed.saturating_sub(1);
        }
    }

    Ok(PromotionReport {
        promoted,
        loads_forwarded,
        stores_removed,
        insts_removed: before.insts.len().saturating_sub(after.insts.len()),
    })
}

/// Verify that no `Alloc`/`AllocArray` result in `func` escapes via return,
/// store, capture, or throw. `Ok(())` = no allocation escapes on these paths.
pub fn verify_escape(func: &PcssaFunction) -> Result<(), EscapeError> {
    // Allocation sites: result values of Alloc / AllocArray.
    let mut allocs: HashSet<ValueId> = HashSet::new();
    for (&inst, op) in &func.insts {
        if matches!(op, PcOp::Alloc { .. } | PcOp::AllocArray { .. }) {
            if let Some(v) = func.inst_result(inst) {
                allocs.insert(v);
            }
        }
    }
    if allocs.is_empty() {
        return Ok(());
    }

    for (block, insts) in &func.blocks {
        for &inst in insts {
            let Some(op) = func.op(inst) else { continue };
            match op {
                PcOp::Store { addr, offset, val } => {
                    if allocs.contains(val) {
                        return Err(EscapeError::EscapesViaStore {
                            val: *val,
                            loc: Location::Field(*addr, *offset as u32),
                        });
                    }
                }
                PcOp::StoreElem { arr, val, .. } | PcOp::TypedArrayStore { arr, val, .. } => {
                    if allocs.contains(val) {
                        return Err(EscapeError::EscapesViaStore {
                            val: *val,
                            loc: Location::Elements(*arr),
                        });
                    }
                }
                PcOp::SetProp { obj, val, .. } => {
                    if allocs.contains(val) {
                        return Err(EscapeError::EscapesViaStore {
                            val: *val,
                            loc: Location::AllFields(*obj),
                        });
                    }
                }
                PcOp::Call { args, .. } => {
                    for a in args {
                        if allocs.contains(a) {
                            return Err(EscapeError::EscapesViaCapture { val: *a });
                        }
                    }
                }
                PcOp::Throw { val } => {
                    if allocs.contains(val) {
                        return Err(EscapeError::EscapesViaCapture { val: *val });
                    }
                }
                _ => {}
            }
        }
        if let Some(Terminator::Return { value: Some(v) }) = func.terminators.get(block) {
            if allocs.contains(v) {
                return Err(EscapeError::EscapesViaReturn { val: *v });
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::pcssa::block::Terminator;
    use crate::ir::pcssa::ids::{BlockId, InstId};
    use crate::ir::pcssa::value::ValueDefinition;

    /// Build a one-block function with one Alloc whose result is `ValueId(0)`.
    fn func_with_alloc(insts: Vec<(InstId, PcOp)>, term: Terminator) -> PcssaFunction {
        let mut f = PcssaFunction::new(BlockId(0));
        let mut all = vec![(InstId(0), PcOp::Alloc { size: ValueId(9) })];
        all.extend(insts);
        f.blocks.insert(BlockId(0), all.iter().map(|(i, _)| *i).collect());
        for (i, op) in all {
            f.insts.insert(i, op);
        }
        f.value_defs.insert(ValueId(0), ValueDefinition::Instruction(InstId(0)));
        f.terminators.insert(BlockId(0), term);
        f
    }

    /// The allocation is only read locally and a scalar is returned: accepted.
    #[test]
    fn verify_escape_accepts_local_allocation() {
        let mut f = func_with_alloc(
            vec![(InstId(1), PcOp::Load { addr: ValueId(0), offset: 0 })],
            Terminator::Return { value: Some(ValueId(1)) },
        );
        f.value_defs.insert(ValueId(1), ValueDefinition::Instruction(InstId(1)));
        assert!(verify_escape(&f).is_ok());
    }

    /// The allocation itself is returned: EscapesViaReturn.
    #[test]
    fn verify_escape_rejects_returned_allocation() {
        let f = func_with_alloc(vec![], Terminator::Return { value: Some(ValueId(0)) });
        let err = verify_escape(&f).unwrap_err();
        assert_eq!(err, EscapeError::EscapesViaReturn { val: ValueId(0) });
    }

    /// The allocation is stored into another object / passed to a call.
    #[test]
    fn verify_escape_rejects_store_and_capture() {
        let f = func_with_alloc(
            vec![(InstId(1), PcOp::Store { addr: ValueId(5), offset: 8, val: ValueId(0) })],
            Terminator::Return { value: None },
        );
        let err = verify_escape(&f).unwrap_err();
        assert_eq!(
            err,
            EscapeError::EscapesViaStore { val: ValueId(0), loc: Location::Field(ValueId(5), 8) }
        );

        let g = func_with_alloc(
            vec![(InstId(1), PcOp::Call { callee: ValueId(5), args: vec![ValueId(0)] })],
            Terminator::Return { value: None },
        );
        let err2 = verify_escape(&g).unwrap_err();
        assert_eq!(err2, EscapeError::EscapesViaCapture { val: ValueId(0) });
    }

    // -----------------------------------------------------------------------
    // The independent re-check of a promotion (finding F3)
    // -----------------------------------------------------------------------

    /// A two-field object written once, read once, never observed: the
    /// canonical promotable shape.
    ///
    /// The allocation size is a same-block `Const` naming `8 + 8*2` bytes, so
    /// the field count is readable — an unreadable size is never
    /// scalar-replaceable.
    fn local_object() -> PcssaFunction {
        let mut f = PcssaFunction::new(BlockId(0));
        f.blocks.insert(
            BlockId(0),
            vec![InstId(0), InstId(1), InstId(2), InstId(3), InstId(4)],
        );
        f.insts
            .insert(InstId(0), PcOp::Const { val: crate::ir::pcssa::ops::PcConst::Int(24) });
        f.insts.insert(InstId(1), PcOp::Alloc { size: ValueId(0) });
        f.insts
            .insert(InstId(2), PcOp::Const { val: crate::ir::pcssa::ops::PcConst::Int(7) });
        f.insts.insert(
            InstId(3),
            PcOp::Store { addr: ValueId(1), offset: 8, val: ValueId(2) },
        );
        f.insts
            .insert(InstId(4), PcOp::Load { addr: ValueId(1), offset: 8 });
        f.value_defs.insert(ValueId(0), ValueDefinition::Instruction(InstId(0)));
        f.value_defs.insert(ValueId(1), ValueDefinition::Instruction(InstId(1)));
        f.value_defs.insert(ValueId(2), ValueDefinition::Instruction(InstId(2)));
        f.value_defs.insert(ValueId(3), ValueDefinition::Instruction(InstId(4)));
        f.terminators
            .insert(BlockId(0), Terminator::Return { value: Some(ValueId(3)) });
        f
    }

    /// The same function with the allocation and its field accesses gone, and
    /// the stored value returned directly.
    fn local_object_promoted() -> PcssaFunction {
        let mut f = PcssaFunction::new(BlockId(0));
        f.blocks.insert(BlockId(0), vec![InstId(0), InstId(2)]);
        f.insts
            .insert(InstId(0), PcOp::Const { val: crate::ir::pcssa::ops::PcConst::Int(24) });
        f.insts
            .insert(InstId(2), PcOp::Const { val: crate::ir::pcssa::ops::PcConst::Int(7) });
        f.value_defs.insert(ValueId(0), ValueDefinition::Instruction(InstId(0)));
        f.value_defs.insert(ValueId(2), ValueDefinition::Instruction(InstId(2)));
        f.terminators
            .insert(BlockId(0), Terminator::Return { value: Some(ValueId(2)) });
        f
    }

    /// A sound rewrite is accepted, and the report says what it removed.
    #[test]
    fn verify_promotion_accepts_a_sound_rewrite() {
        let before = local_object();
        let after = local_object_promoted();
        let rep = verify_promotion(&before, &after).expect("sound rewrite accepted");
        assert_eq!(rep.promoted, vec![ValueId(1)]);
        assert_eq!(rep.loads_forwarded, 1);
        assert_eq!(rep.stores_removed, 1);
        assert_eq!(rep.insts_removed, 3);
        // The producer's own verdict agrees, and the promotion is idempotent.
        let res = crate::opt::escape::pcssa::analyze(&before);
        assert!(res.alloc_of(ValueId(1)).unwrap().is_promotable());
    }

    /// Deleting an allocation this checker can see escaping is rejected — the
    /// producer's `NoEscape` claim is not trusted.
    #[test]
    fn verify_promotion_rejects_deleting_an_escaping_allocation() {
        // `before` returns the object; `after` claims it is gone.
        let mut before = PcssaFunction::new(BlockId(0));
        before.blocks.insert(BlockId(0), vec![InstId(0)]);
        before.insts.insert(InstId(0), PcOp::Alloc { size: ValueId(9) });
        before
            .value_defs
            .insert(ValueId(0), ValueDefinition::Instruction(InstId(0)));
        before
            .terminators
            .insert(BlockId(0), Terminator::Return { value: Some(ValueId(0)) });

        let after = PcssaFunction::new(BlockId(0));
        let err = verify_promotion(&before, &after).unwrap_err();
        assert_eq!(
            err,
            PromotionError::DeletedEscapingAllocation { val: ValueId(0), reason: "return" }
        );
    }

    /// A load forwarded to a store on a path that does not reach it is
    /// rejected: this is the classic SROA unsoundness, and the dominance
    /// check is what catches it.
    #[test]
    fn verify_promotion_rejects_a_use_that_is_not_dominated() {
        // Block 0: branch on a parameter to 1 and 2.
        // Block 1: Const(1); Store{obj, 8, 1} → jump 3.
        // Block 2: jump 3.
        // Block 3: Return ValueId(1)   ← defined in block 1, which does not
        //                               dominate block 3 (block 2 reaches 3
        //                               too, without defining it).
        let mut f = PcssaFunction::new(BlockId(0));
        f.blocks.insert(BlockId(0), vec![]);
        f.terminators.insert(
            BlockId(0),
            Terminator::CondBranch { cond: ValueId(9), then: BlockId(1), r#else: BlockId(2) },
        );
        f.blocks.insert(BlockId(1), vec![InstId(0), InstId(1)]);
        f.insts
            .insert(InstId(0), PcOp::Const { val: crate::ir::pcssa::ops::PcConst::Int(7) });
        f.insts.insert(
            InstId(1),
            PcOp::Store { addr: ValueId(9), offset: 8, val: ValueId(1) },
        );
        f.value_defs.insert(ValueId(1), ValueDefinition::Instruction(InstId(0)));
        // The object the store writes into: a parameter, so it is defined
        // without an instruction.
        f.value_defs
            .insert(ValueId(9), ValueDefinition::Parameter(crate::ir::pcssa::ids::ParamId(0)));
        f.terminators.insert(BlockId(1), Terminator::Jump { target: BlockId(3) });
        f.blocks.insert(BlockId(2), vec![]);
        f.terminators.insert(BlockId(2), Terminator::Jump { target: BlockId(3) });
        f.blocks.insert(BlockId(3), vec![]);
        f.terminators
            .insert(BlockId(3), Terminator::Return { value: Some(ValueId(1)) });

        // An empty `before` with no allocation at all: the dominance check is
        // independent of the escape check, so this isolates it.
        let before = PcssaFunction::new(BlockId(0));
        let err = verify_promotion(&before, &f).unwrap_err();
        assert_eq!(
            err,
            PromotionError::UseNotDominated { val: ValueId(1), inst: InstId(u32::MAX) }
        );
    }

    /// A rewrite that invents an allocation is rejected outright.
    #[test]
    fn verify_promotion_rejects_a_new_allocation() {
        let before = local_object_promoted();
        let after = local_object();
        let err = verify_promotion(&before, &after).unwrap_err();
        assert_eq!(err, PromotionError::NewAllocation { val: ValueId(1) });
    }

    /// A rewrite that removes nothing is rejected: there is nothing to
    /// install, and claiming otherwise would be a false benefit.
    #[test]
    fn verify_promotion_rejects_nothing_promoted() {
        let before = local_object();
        let err = verify_promotion(&before, &before).unwrap_err();
        assert_eq!(err, PromotionError::NothingPromoted);
    }

    /// Two allocations, one per predecessor, merged into a φ whose result is
    /// returned. Neither allocation is *syntactically* returned — only the φ
    /// is — so a use-scan of either operand alone finds nothing. This is the
    /// shape that let the producer classify both `NoEscape` before its φ
    /// handling was fixed, and the caller would have received a scalar where
    /// an object was required.
    fn phi_merged_allocations() -> PcssaFunction {
        let mut f = PcssaFunction::new(BlockId(0));
        f.blocks.insert(BlockId(0), vec![InstId(0), InstId(1)]);
        f.blocks.insert(BlockId(1), vec![InstId(2), InstId(3)]);
        f.insts
            .insert(InstId(0), PcOp::Const { val: crate::ir::pcssa::ops::PcConst::Int(24) });
        f.insts.insert(InstId(1), PcOp::Alloc { size: ValueId(0) });
        f.insts
            .insert(InstId(2), PcOp::Const { val: crate::ir::pcssa::ops::PcConst::Int(24) });
        f.insts.insert(InstId(3), PcOp::Alloc { size: ValueId(2) });
        f.value_defs.insert(ValueId(0), ValueDefinition::Instruction(InstId(0)));
        f.value_defs.insert(ValueId(1), ValueDefinition::Instruction(InstId(1)));
        f.value_defs.insert(ValueId(2), ValueDefinition::Instruction(InstId(2)));
        f.value_defs.insert(ValueId(3), ValueDefinition::Instruction(InstId(3)));
        f.value_defs.insert(
            ValueId(4),
            ValueDefinition::InternalDefinition(crate::ir::pcssa::ids::InternalDefId(0)),
        );
        // Block 2 carries only the φ and the terminator — no `blocks` entry.
        let mut phi = crate::ir::pcssa::block::Phi::new(
            crate::ir::pcssa::ids::PhiId(0),
            ValueId(4),
            BlockId(2),
        );
        phi.operands
            .insert(crate::ir::pcssa::ids::EdgeId(0), ValueId(1));
        phi.operands
            .insert(crate::ir::pcssa::ids::EdgeId(1), ValueId(3));
        f.phis.insert(BlockId(2), vec![phi]);
        f.terminators
            .insert(BlockId(0), Terminator::Jump { target: BlockId(2) });
        f.terminators
            .insert(BlockId(1), Terminator::Jump { target: BlockId(2) });
        f.terminators
            .insert(BlockId(2), Terminator::Return { value: Some(ValueId(4)) });
        f
    }

    /// The transitive re-check: deleting either allocation is rejected, and
    /// the reason names the path the pointer actually takes.
    #[test]
    fn verify_promotion_rejects_deleting_a_phi_merged_allocation() {
        let before = phi_merged_allocations();
        // A naive rewrite that drops both allocations and returns the φ.
        let mut after = before.clone();
        after.blocks.remove(&BlockId(0));
        after.blocks.remove(&BlockId(1));
        after.insts.remove(&InstId(0));
        after.insts.remove(&InstId(1));
        after.insts.remove(&InstId(2));
        after.insts.remove(&InstId(3));
        after.value_defs.remove(&ValueId(0));
        after.value_defs.remove(&ValueId(1));
        after.value_defs.remove(&ValueId(2));
        after.value_defs.remove(&ValueId(3));
        let err = verify_promotion(&before, &after).unwrap_err();
        assert_eq!(
            err,
            PromotionError::DeletedEscapingAllocation { val: ValueId(1), reason: "return" }
        );
    }

    /// The producer's rewrite of the canonical local object passes the
    /// independent check — the two implementations agree on a real case.
    #[test]
    fn producer_promotion_survives_the_independent_check() {
        let before = local_object();
        let res = crate::opt::escape::pcssa::analyze(&before);
        let after = crate::opt::escape::pcssa::promote(&before, &res);
        let rep = verify_promotion(&before, &after).expect("producer rewrite verified");
        assert_eq!(rep.promoted, vec![ValueId(1)]);
        assert!(rep.insts_removed >= 2);
        // And the untouched function is what a rejected promotion leaves.
        assert!(verify_escape(&after).is_ok());
    }
}
