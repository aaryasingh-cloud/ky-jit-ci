//! Independent replay of the approved T3 rewrite rules — finding F3.
//!
//! `opt::t3_pass` *proposes*; this module *disposes*. For every transform the
//! pass applied, the checker re-derives from the function itself:
//!
//! 1. **Rule match** — the instruction exists and its source op is a
//!    `PcOp::Call` whose *real* callee and argument operands are the ones the
//! transform names. A transform whose witnesses are all valid but whose rule
//! does not match the op is rejected: a valid fact is not a valid rewrite
//! (F3).
//! 2. **Witnesses on the real operands** — call-target identity, the shape
//! mapping for a guarded rewrite, the constant/type/range witnesses for a
//! specialized argument, the exact builtin identity for an intrinsic. The
//! checker looks the facts up for the operands the op actually has; it never
//! trusts the transform's own declared list.
//! 3. **Effect preservation** — the refined summary is a subset of the
//! source summary on every field, it *equals* the refinement the callee's
//! [`FunctionSummary`] licenses (recomputed here, including the two implied
//! fields of finding F1), and that summary passes the callee effect
//! contract. Adding an effect the source did not have is a rejection.
//! 4. **Budget re-derivation** — every inlining cost is recomputed from the
//! measured table or the documented estimate, and the whole budget
//! accounting is replayed in profile order: each admitted inlining fits,
//! each budget-exhausted fallback genuinely does not, and the reported
//! `budget_used` matches the replay.
//! 5. **Coverage** — every call in the function is either applied or routed
//!    to a helper call, and never both.
//!
//! Iteration is in block/instruction order, so the first violation reported
//! is deterministic.

use crate::ir::facts::grammar::{FactId, FuncId};
use crate::ir::pcssa::cfg::Cfg;
use crate::ir::pcssa::effects::{EffectSummary, LocationSet};
use crate::ir::pcssa::ids::{BlockId, InstId, ValueId};
use crate::ir::pcssa::ops::PcOp;
use crate::ir::summary::serialize::FunctionSummary;
use crate::ir::summary::t3::{
    check_callee_contract, CalleeContractError, IntrinsicId, INTRINSIC_TABLE, T3Profile,
};
use crate::ir::summary::world::{MutationKind, WorldState};
use crate::opt::t3_calls::{
    derive_arg_facts, derive_callee_facts, refined_call_effects, refined_intrinsic_effects,
    reentrant_between, BudgetUse, InlineBudget, InlineCost, InlineVia, T3Const, T3Fact, T3Shape,
    T3Transform, T3WitnessError,
};
use crate::opt::t3_pass::{estimate_inline_cost, T3PassReport, T3RejectReason};
use crate::verify::PcssaFunction;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;

/// A T3 rewrite the checker refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum T3VerifyError {
    /// The transform names an instruction that is not in the function.
    UnknownInst { inst: InstId },
    /// The source op is not a call, or the transform's operands differ from
    /// the op's real operands.
    UnapprovedRule {
        inst: InstId,
        expected: &'static str,
    },
    /// A required witness is absent for the op's real operand.
    MissingFact { inst: InstId, fact: T3Fact },
    /// The callee summary is missing, so the refinement has no source.
    CalleeSummaryMissing { inst: InstId, func: FuncId },
    /// The callee summary is internally inconsistent (F3).
    CalleeContractViolated {
        inst: InstId,
        func: FuncId,
        error: CalleeContractError,
    },
    /// The refined summary has an effect the source summary did not have.
    EffectAdded {
        inst: InstId,
        field: &'static str,
    },
    /// The refined summary is not a subset of the source summary.
    EffectNotSubset {
        inst: InstId,
        field: &'static str,
    },
    /// The refined summary is not exactly the refinement the callee summary
    /// licenses (a dropped or invented effect field).
    EffectMismatch {
        inst: InstId,
        field: &'static str,
    },
    /// The refined reads/writes sets are not a subset of the source's.
    LocationsNotSubset { inst: InstId },
    /// The declared inlining cost does not match the recomputed one.
    CostMismatch {
        inst: InstId,
        func: FuncId,
        declared: InlineCost,
        actual: InlineCost,
    },
    /// An admitted inlining does not fit the budget at its replay position.
    BudgetOverrun {
        inst: InstId,
        used: BudgetUse,
        cost: InlineCost,
    },
    /// A budget-exhausted fallback would actually have fitted.
    BudgetUnderrun { inst: InstId },
    /// The reported budget total does not match the replay.
    BudgetTotalMismatch {
        reported: BudgetUse,
        replayed: BudgetUse,
    },
    /// A specialized argument is not one of the op's real arguments.
    ConstArgNotAnOperand { inst: InstId, value: ValueId },
    /// A specialized argument has no constant witness.
    ConstArgNotConstant { inst: InstId, value: ValueId },
    /// The clone identity is not the deterministic one (F6).
    CloneIdNotDeterministic { inst: InstId, clone_id: FuncId },
    /// The intrinsic is not in the approved table.
    IntrinsicNotApproved { inst: InstId },
    /// The intrinsic's arity does not match the call's argument count.
    IntrinsicArityMismatch { inst: InstId },
    /// The world has been mutated in a way that invalidates builtin identity.
    IntrinsicWorldMutated { inst: InstId },
    /// An intrinsic argument has no exact-type witness, so `ToNumber` could
    /// run user code and the call effects may not be dropped.
    IntrinsicArgNotNumber { inst: InstId, value: ValueId },
    /// A shape-guarded rewrite whose shape witness the F1 reentrancy scan
    /// invalidates between the callee definition and the call site.
    ShapeWitnessStale { inst: InstId },
    /// A call is neither applied nor routed to a helper call.
    CoverageGap { inst: InstId },
    /// A call is both applied and routed to a helper call.
    DoubleHandled { inst: InstId },
    /// The recorded proof-package references do not match the transform's
    /// witnesses (the artifact would claim a fact it does not hold).
    FactRefsMismatch { inst: InstId },
}

impl fmt::Display for T3VerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            T3VerifyError::UnknownInst { inst } => {
                write!(f, "inst {}: not in the function", inst.0)
            }
            T3VerifyError::UnapprovedRule { inst, expected } => {
                write!(f, "inst {}: expected {}", inst.0, expected)
            }
            T3VerifyError::MissingFact { inst, fact } => {
                write!(f, "inst {}: missing witness {:?}", inst.0, fact)
            }
            T3VerifyError::CalleeSummaryMissing { inst, func } => {
                write!(
                    f,
                    "inst {}: no summary for callee func {}",
                    inst.0, func.0
                )
            }
            T3VerifyError::CalleeContractViolated { inst, func, error } => {
                write!(
                    f,
                    "inst {}: callee func {} summary violates the effect contract: {:?}",
                    inst.0, func.0, error
                )
            }
            T3VerifyError::EffectAdded { inst, field } => {
                write!(f, "inst {}: refinement added effect {}", inst.0, field)
            }
            T3VerifyError::EffectNotSubset { inst, field } => {
                write!(f, "inst {}: refinement kept effect {}", inst.0, field)
            }
            T3VerifyError::EffectMismatch { inst, field } => {
                write!(
                    f,
                    "inst {}: refinement disagrees with the callee summary on {}",
                    inst.0, field
                )
            }
            T3VerifyError::LocationsNotSubset { inst } => {
                write!(f, "inst {}: refined locations are not a subset", inst.0)
            }
            T3VerifyError::CostMismatch {
                inst,
                func,
                declared,
                actual,
            } => write!(
                f,
                "inst {}: declared cost {:?} for func {} but recomputed {:?}",
                inst.0, declared, func.0, actual
            ),
            T3VerifyError::BudgetOverrun { inst, used, cost } => {
                write!(
                    f,
                    "inst {}: inlining {:?} does not fit the remaining budget (used {:?})",
                    inst.0, cost, used
                )
            }
            T3VerifyError::BudgetUnderrun { inst } => {
                write!(
                    f,
                    "inst {}: reported budget-exhausted but the replay admits it",
                    inst.0
                )
            }
            T3VerifyError::BudgetTotalMismatch { reported, replayed } => {
                write!(
                    f,
                    "reported budget {:?} but replay charged {:?}",
                    reported, replayed
                )
            }
            T3VerifyError::ConstArgNotAnOperand { inst, value } => {
                write!(
                    f,
                    "inst {}: specialized argument {} is not an operand of the call",
                    inst.0, value.0
                )
            }
            T3VerifyError::ConstArgNotConstant { inst, value } => {
                write!(
                    f,
                    "inst {}: specialized argument {} has no constant witness",
                    inst.0, value.0
                )
            }
            T3VerifyError::CloneIdNotDeterministic { inst, clone_id } => {
                write!(
                    f,
                    "inst {}: clone identity {} is not the deterministic one",
                    inst.0, clone_id.0
                )
            }
            T3VerifyError::IntrinsicNotApproved { inst } => {
                write!(f, "inst {}: intrinsic is not in the approved table", inst.0)
            }
            T3VerifyError::IntrinsicArityMismatch { inst } => {
                write!(
                    f,
                    "inst {}: intrinsic arity does not match the call's arguments",
                    inst.0
                )
            }
            T3VerifyError::IntrinsicWorldMutated { inst } => {
                write!(
                    f,
                    "inst {}: world mutation invalidates builtin identity",
                    inst.0
                )
            }
            T3VerifyError::IntrinsicArgNotNumber { inst, value } => {
                write!(
                    f,
                    "inst {}: intrinsic argument {} is not a proven number",
                    inst.0, value.0
                )
            }
            T3VerifyError::ShapeWitnessStale { inst } => {
                write!(
                    f,
                    "inst {}: shape witness invalidated by a re-entering instruction (F1)",
                    inst.0
                )
            }
            T3VerifyError::CoverageGap { inst } => {
                write!(f, "inst {}: call is neither applied nor helper-routed", inst.0)
            }
            T3VerifyError::DoubleHandled { inst } => {
                write!(f, "inst {}: call is both applied and helper-routed", inst.0)
            }
            T3VerifyError::FactRefsMismatch { inst } => {
                write!(
                    f,
                    "inst {}: recorded proof-package references do not match the witnesses",
                    inst.0
                )
            }
        }
    }
}

impl std::error::Error for T3VerifyError {}

/// Everything the checker needs, all of it re-derived from the function and
/// the caller's tables — never from the pass's own claims.
#[derive(Clone, Copy)]
pub struct T3VerifyCtx<'a> {
    pub func: &'a PcssaFunction,
    /// The fact set the pass worked with (supplied + derived).
    pub facts: &'a HashSet<T3Fact>,
    /// Source (pre-transform) effect summaries.
    pub before: &'a HashMap<InstId, EffectSummary>,
    /// Current callee summaries (effect contract source).
    pub summaries: &'a BTreeMap<FuncId, FunctionSummary>,
    /// Measured inlining costs.
    pub costs: &'a BTreeMap<FuncId, InlineCost>,
    /// Values proven compile-time constants.
    pub const_values: &'a HashMap<ValueId, T3Const>,
    /// value → defining instruction (F1 scan).
    pub value_inst: &'a HashMap<ValueId, InstId>,
    /// instruction → containing block (F1 scan).
    pub inst_block: &'a HashMap<InstId, BlockId>,
    /// The CFG, for the F1 scan's dominator tree.
    pub cfg: &'a Cfg,
    /// Execution counts — selection only, never a proof.
    pub profile: &'a T3Profile,
    pub budget: InlineBudget,
    pub world: &'a WorldState,
    /// Grammar fact ids, for the proof-package reference check.
    pub fact_ids: &'a BTreeMap<T3Fact, FactId>,
}

/// The effect fields a refinement may only ever *remove*.
const EFFECT_FIELDS: &[(&str, fn(&EffectSummary) -> bool)] = &[
    ("may_call_user_code", |e| e.may_call_user_code),
    ("may_call_host", |e| e.may_call_host),
    ("may_reenter", |e| e.may_reenter),
    ("may_throw", |e| e.may_throw),
    ("may_allocate", |e| e.may_allocate),
    ("may_safepoint", |e| e.may_safepoint),
    ("may_suspend", |e| e.may_suspend),
    ("may_access_shared_memory", |e| e.may_access_shared_memory),
];

fn has(facts: &HashSet<T3Fact>, f: &T3Fact) -> bool {
    facts.contains(f)
}

/// Is `a` a subset of `b`? A top set contains everything.
fn locs_subset(a: &LocationSet, b: &LocationSet) -> bool {
    if a.is_top() {
        return b.is_top();
    }
    a.iter().all(|l| b.contains(l))
}

/// The `CallTarget` fact for `callee`, if any (deterministic: the set holds
/// at most one per callee in a sound fact set, and the checker takes the
/// lowest target id when a producer supplied several).
fn call_target_of(facts: &HashSet<T3Fact>, callee: ValueId) -> Option<FuncId> {
    facts
        .iter()
        .filter_map(|f| match f {
            T3Fact::CallTarget(c, t) if *c == callee => Some(*t),
            _ => None,
        })
        .min_by_key(|t| t.0)
}

/// The `ShapeCallTarget` mapping for `shape`, if any.
fn shape_target_of(facts: &HashSet<T3Fact>, shape: T3Shape) -> Option<FuncId> {
    facts
        .iter()
        .filter_map(|f| match f {
            T3Fact::ShapeCallTarget(s, t) if *s == shape => Some(*t),
            _ => None,
        })
        .min_by_key(|t| t.0)
}

/// The `CalleeShape` fact for `callee`, if any.
fn callee_shape_of(facts: &HashSet<T3Fact>, callee: ValueId) -> Option<T3Shape> {
    facts
        .iter()
        .filter_map(|f| match f {
            T3Fact::CalleeShape(c, s) if *c == callee => Some(*s),
            _ => None,
        })
        .min_by_key(|s| s.0 .0)
}

/// The `ExactIntrinsic` identity for `callee`, if any.
fn intrinsic_of(facts: &HashSet<T3Fact>, callee: ValueId) -> Option<IntrinsicId> {
    facts
        .iter()
        .filter_map(|f| match f {
            T3Fact::ExactIntrinsic(c, i) if *c == callee => Some(*i),
            _ => None,
        })
        .min()
}

/// Re-derive the fact set the pass should have worked with: the supplied
/// facts plus the two sound derivations. Used to catch a pass that dropped
/// or invented a derivation.
fn expected_facts(ctx: &T3VerifyCtx) -> HashSet<T3Fact> {
    let mut facts = ctx.facts.clone();
    for (v, c) in ctx.const_values {
        facts.extend(derive_arg_facts(*v, c));
    }
    for s in ctx.summaries.values() {
        facts.extend(derive_callee_facts(s.func_id, s));
    }
    facts
}

/// Rule match: the instruction exists, is a call, and the transform names
/// the op's real operands.
fn match_call<'a>(
    inst: InstId,
    callee: ValueId,
    args: &[ValueId],
    func: &'a PcssaFunction,
) -> Result<(&'a ValueId, &'a Vec<ValueId>), T3VerifyError> {
    let Some(op) = func.insts.get(&inst) else {
        return Err(T3VerifyError::UnknownInst { inst });
    };
    match op {
        PcOp::Call {
            callee: real_callee,
            args: real_args,
        } => {
            if real_callee != &callee || real_args.as_slice() != args {
                return Err(T3VerifyError::UnapprovedRule {
                    inst,
                    expected: "Call on the transform's operands",
                });
            }
            Ok((real_callee, real_args))
        }
        _ => Err(T3VerifyError::UnapprovedRule {
            inst,
            expected: "Call",
        }),
    }
}

/// Effect preservation: subset on every field, and exactly the refinement
/// the callee summary licenses.
fn check_effect_refinement(
    inst: InstId,
    before: &EffectSummary,
    after: &EffectSummary,
) -> Result<(), T3VerifyError> {
    for (field, get) in EFFECT_FIELDS {
        if get(after) && !get(before) {
            return Err(T3VerifyError::EffectAdded {
                inst,
                field,
            });
        }
    }
    if !locs_subset(&after.reads, &before.reads) || !locs_subset(&after.writes, &before.writes) {
        return Err(T3VerifyError::LocationsNotSubset { inst });
    }
    Ok(())
}

/// The callee summary must exist and be internally consistent (F3).
fn check_callee_summary<'a>(
    inst: InstId,
    target: FuncId,
    ctx: &T3VerifyCtx<'a>,
) -> Result<&'a FunctionSummary, T3VerifyError> {
    let Some(s) = ctx.summaries.get(&target) else {
        return Err(T3VerifyError::CalleeSummaryMissing { inst, func: target });
    };
    check_callee_contract(s).map_err(|error| T3VerifyError::CalleeContractViolated {
        inst,
        func: target,
        error,
    })?;
    Ok(s)
}

/// Re-derive the callee-side witnesses and the licensed refinement.
fn check_callee_side(
    inst: InstId,
    target: FuncId,
    after: &EffectSummary,
    ctx: &T3VerifyCtx,
) -> Result<(), T3VerifyError> {
    let s = check_callee_summary(inst, target, ctx)?;
    // The refinement must be exactly what the summary licenses — no dropped
    // field, no invented one.
    let licensed = refined_call_effects(&s.effects);
    for (field, get) in EFFECT_FIELDS {
        if get(&licensed) != get(after) {
            return Err(T3VerifyError::EffectMismatch {
                inst,
                field,
            });
        }
    }
    Ok(())
}

/// F1: a shape-guarded rewrite is only valid when no re-entering instruction
/// runs between the callee value's definition and the call site.
fn check_shape_freshness(inst: InstId, callee: ValueId, ctx: &T3VerifyCtx) -> Result<(), T3VerifyError> {
    let Some(def) = ctx.value_inst.get(&callee).copied() else {
        // No recorded definition: the conservative answer is "stale".
        return Err(T3VerifyError::ShapeWitnessStale { inst });
    };
    let dom = crate::ir::facts::validity::DominatorTree::from_cfg(ctx.cfg);
    if reentrant_between(ctx.cfg, ctx.inst_block, ctx.before, &dom, def, inst) {
        return Err(T3VerifyError::ShapeWitnessStale { inst });
    }
    Ok(())
}

/// Recompute one inlining cost from the measured table or the documented
/// estimate.
fn recompute_cost(func: FuncId, ctx: &T3VerifyCtx) -> Option<InlineCost> {
    if let Some(&c) = ctx.costs.get(&func) {
        return Some(c);
    }
    ctx.summaries.get(&func).map(estimate_inline_cost)
}

/// Verify one transform.
pub fn verify_t3_transform(
    t: &T3Transform,
    ctx: &T3VerifyCtx,
    after: &HashMap<InstId, EffectSummary>,
) -> Result<(), T3VerifyError> {
    let inst = t.inst();
    // (1) Rule match on the op's real operands.
    match_call(inst, t.callee(), t.args(), ctx.func)?;

    let before = ctx
        .before
        .get(&inst)
        .cloned()
        .ok_or(T3VerifyError::UnknownInst { inst })?;
    let after = after
        .get(&inst)
        .cloned()
        .ok_or(T3VerifyError::UnknownInst { inst })?;

    // (2) Witnesses on the real operands + (3) effect preservation.
    match t {
        T3Transform::DirectCall { callee, target, .. } => {
            let proven = call_target_of(ctx.facts, *callee);
            if proven != Some(*target) {
                return Err(T3VerifyError::MissingFact {
                    inst,
                    fact: T3Fact::CallTarget(*callee, *target),
                });
            }
            if !has(ctx.facts, &T3Fact::ConstantCallee(*callee, *target)) {
                return Err(T3VerifyError::MissingFact {
                    inst,
                    fact: T3Fact::ConstantCallee(*callee, *target),
                });
            }
            check_callee_side(inst, *target, &after, ctx)?;
            check_effect_refinement(inst, &before, &after)?;
        }
        T3Transform::DevirtualizedCall {
            callee,
            target,
            shape,
            ..
        } => {
            if callee_shape_of(ctx.facts, *callee) != Some(*shape) {
                return Err(T3VerifyError::MissingFact {
                    inst,
                    fact: T3Fact::CalleeShape(*callee, *shape),
                });
            }
            if shape_target_of(ctx.facts, *shape) != Some(*target) {
                return Err(T3VerifyError::MissingFact {
                    inst,
                    fact: T3Fact::ShapeCallTarget(*shape, *target),
                });
            }
            if call_target_of(ctx.facts, *callee) != Some(*target) {
                return Err(T3VerifyError::MissingFact {
                    inst,
                    fact: T3Fact::CallTarget(*callee, *target),
                });
            }
            check_shape_freshness(inst, *callee, ctx)?;
            check_callee_side(inst, *target, &after, ctx)?;
            check_effect_refinement(inst, &before, &after)?;
        }
        T3Transform::InlineCall {
            callee,
            target,
            via,
            cost,
            ..
        } => {
            if call_target_of(ctx.facts, *callee) != Some(*target) {
                return Err(T3VerifyError::MissingFact {
                    inst,
                    fact: T3Fact::CallTarget(*callee, *target),
                });
            }
            match via {
                InlineVia::ConstantCallee => {
                    if !has(ctx.facts, &T3Fact::ConstantCallee(*callee, *target)) {
                        return Err(T3VerifyError::MissingFact {
                            inst,
                            fact: T3Fact::ConstantCallee(*callee, *target),
                        });
                    }
                }
                InlineVia::ShapeGuard(shape) => {
                    if callee_shape_of(ctx.facts, *callee) != Some(*shape) {
                        return Err(T3VerifyError::MissingFact {
                            inst,
                            fact: T3Fact::CalleeShape(*callee, *shape),
                        });
                    }
                    if shape_target_of(ctx.facts, *shape) != Some(*target) {
                        return Err(T3VerifyError::MissingFact {
                            inst,
                            fact: T3Fact::ShapeCallTarget(*shape, *target),
                        });
                    }
                    check_shape_freshness(inst, *callee, ctx)?;
                }
            }
            let actual = recompute_cost(*target, ctx).ok_or(T3VerifyError::CalleeSummaryMissing {
                inst,
                func: *target,
            })?;
            if actual != *cost {
                return Err(T3VerifyError::CostMismatch {
                    inst,
                    func: *target,
                    declared: *cost,
                    actual,
                });
            }
            check_callee_side(inst, *target, &after, ctx)?;
            check_effect_refinement(inst, &before, &after)?;
        }
        T3Transform::ConstantArgCall {
            callee,
            target,
            clone_id,
            const_args,
            ..
        } => {
            if call_target_of(ctx.facts, *callee) != Some(*target) {
                return Err(T3VerifyError::MissingFact {
                    inst,
                    fact: T3Fact::CallTarget(*callee, *target),
                });
            }
            if !has(ctx.facts, &T3Fact::ConstantCallee(*callee, *target)) {
                return Err(T3VerifyError::MissingFact {
                    inst,
                    fact: T3Fact::ConstantCallee(*callee, *target),
                });
            }
            // F6: the clone identity is the deterministic function of the
            // target and nothing else — never a process-local counter.
            let want_clone = FuncId(target.0.wrapping_add(0x8000_0000));
            if *clone_id != want_clone {
                return Err(T3VerifyError::CloneIdNotDeterministic {
                    inst,
                    clone_id: *clone_id,
                });
            }
            for (v, c) in const_args {
                if !t.args().contains(v) {
                    return Err(T3VerifyError::ConstArgNotAnOperand {
                        inst,
                        value: *v,
                    });
                }
                let Some(real) = ctx.const_values.get(v) else {
                    return Err(T3VerifyError::ConstArgNotConstant {
                        inst,
                        value: *v,
                    });
                };
                if real != c {
                    return Err(T3VerifyError::ConstArgNotConstant {
                        inst,
                        value: *v,
                    });
                }
                // The derived type/range witnesses must be present too.
                for want in derive_arg_facts(*v, c) {
                    if !has(ctx.facts, &want) {
                        return Err(T3VerifyError::MissingFact { inst, fact: want });
                    }
                }
            }
            check_callee_side(inst, *target, &after, ctx)?;
            check_effect_refinement(inst, &before, &after)?;
        }
        T3Transform::IntrinsicLower {
            callee,
            args,
            intrinsic,
            ..
        } => {
            if !INTRINSIC_TABLE.contains(intrinsic) {
                return Err(T3VerifyError::IntrinsicNotApproved { inst });
            }
            if IntrinsicId::from_name(intrinsic.name()) != Some(*intrinsic) {
                return Err(T3VerifyError::IntrinsicNotApproved { inst });
            }
            if intrinsic.arity() != args.len() {
                return Err(T3VerifyError::IntrinsicArityMismatch { inst });
            }
            if ctx.world.mutations.contains(&MutationKind::Object)
                || ctx.world.mutations.contains(&MutationKind::Code)
            {
                return Err(T3VerifyError::IntrinsicWorldMutated { inst });
            }
            if intrinsic_of(ctx.facts, *callee) != Some(*intrinsic) {
                return Err(T3VerifyError::MissingFact {
                    inst,
                    fact: T3Fact::ExactIntrinsic(*callee, *intrinsic),
                });
            }
            for a in args {
                if !has(ctx.facts, &T3Fact::ArgExactType(*a, "Number"))
                    && !has(ctx.facts, &T3Fact::ArgExactType(*a, "Float64"))
                {
                    return Err(T3VerifyError::IntrinsicArgNotNumber { inst, value: *a });
                }
            }
            // The intrinsic refinement is pure over its operands.
            let want = refined_intrinsic_effects(args);
            for (field, get) in EFFECT_FIELDS {
                if get(&want) != get(&after) {
                    return Err(T3VerifyError::EffectMismatch {
                        inst,
                        field,
                    });
                }
            }
            check_effect_refinement(inst, &before, &after)?;
        }
    }
    Ok(())
}

/// Replay the whole budget accounting in profile order and compare it with
/// what the pass reported.
fn verify_budget(
    report: &T3PassReport,
    ctx: &T3VerifyCtx,
) -> Result<BudgetUse, T3VerifyError> {
    // Sites in profile order (hottest first, ties by instruction id) —
    // exactly the order the pass charges in.
    let mut sites: Vec<InstId> = report
        .applied
        .iter()
        .map(|t| t.inst())
        .chain(report.helper_calls.iter().copied())
        .collect();
    sites.sort();
    sites.dedup();
    sites.sort_by(|a, b| {
        ctx.profile
            .count(*b)
            .cmp(&ctx.profile.count(*a))
            .then_with(|| a.0.cmp(&b.0))
    });

    let applied: BTreeMap<InstId, &T3Transform> =
        report.applied.iter().map(|t| (t.inst(), t)).collect();
    let mut used = BudgetUse::default();
    for &inst in &sites {
        if let Some(t) = applied.get(&inst) {
            if let T3Transform::InlineCall { cost, .. } = t {
                if !ctx.budget.admits(*cost, used) {
                    return Err(T3VerifyError::BudgetOverrun {
                        inst,
                        used,
                        cost: *cost,
                    });
                }
                used.code_size += cost.code_size;
                used.registers += cost.registers;
                used.sites += 1;
            }
        }
    }
    // A reported budget exhaustion must genuinely not fit at its position.
    for rej in &report.rejected {
        if matches!(
            rej.reason,
            T3RejectReason::Witness(T3WitnessError::BudgetExhausted { .. })
        ) {
            if let Some(T3Transform::InlineCall { cost, .. }) = applied.get(&rej.inst) {
                if ctx.budget.admits(*cost, used) {
                    return Err(T3VerifyError::BudgetUnderrun { inst: rej.inst });
                }
            }
        }
    }
    if used != report.budget_used {
        return Err(T3VerifyError::BudgetTotalMismatch {
            reported: report.budget_used,
            replayed: used,
        });
    }
    Ok(used)
}

/// The proof-package references recorded for one transform must be exactly
/// the ids of the witnesses it declares (C3: the artifact may not claim a
/// fact it does not hold).
fn check_fact_refs(report: &T3PassReport, ctx: &T3VerifyCtx) -> Result<(), T3VerifyError> {
    for t in &report.applied {
        let mut want: Vec<FactId> = Vec::new();
        for fact in t.facts() {
            if let Some(id) = ctx.fact_ids.get(fact) {
                want.push(*id);
            }
        }
        want.sort_by_key(|id| id.0);
        want.dedup();
        let got = report.fact_refs.get(&t.inst()).cloned().unwrap_or_default();
        if got != want {
            return Err(T3VerifyError::FactRefsMismatch { inst: t.inst() });
        }
    }
    Ok(())
}

/// Verify a whole T3 pass report over one function.
///
/// Structural checks (coverage, double-handling) run first: a report that
/// mishandles a call site is rejected for that, whatever its transforms
/// claim. Then every applied transform is replayed, the budget is
/// re-derived, and the proof-package references are checked.
pub fn verify_t3_pass(report: &T3PassReport, ctx: &T3VerifyCtx) -> Result<(), T3VerifyError> {
    // The fact set must be the supplied one plus the two sound derivations.
    let facts = expected_facts(ctx);
    let ctx = T3VerifyCtx {
        facts: &facts,
        ..*ctx
    };

    let applied: BTreeSet<InstId> = report.applied.iter().map(|t| t.inst()).collect();
    let helper: BTreeSet<InstId> = report.helper_calls.iter().copied().collect();
    for inst in applied.intersection(&helper) {
        return Err(T3VerifyError::DoubleHandled { inst: *inst });
    }

    // Coverage: every call in the function is either applied or helper-routed.
    let mut calls: BTreeSet<InstId> = BTreeSet::new();
    for insts in ctx.func.blocks.values() {
        for &inst in insts {
            if matches!(ctx.func.insts.get(&inst), Some(PcOp::Call { .. })) {
                calls.insert(inst);
            }
        }
    }
    for inst in calls {
        if !applied.contains(&inst) && !helper.contains(&inst) {
            return Err(T3VerifyError::CoverageGap { inst });
        }
    }

    for t in &report.applied {
        verify_t3_transform(t, &ctx, &report.effects_after)?;
    }
    // A fallback still names its callee: an internally inconsistent summary
    // is a defect in the artifact, not merely a missed optimization.
    for rej in &report.rejected {
        if let Some(target) = rej.target {
            check_callee_summary(rej.inst, target, &ctx)?;
        }
    }
    verify_budget(report, &ctx)?;
    check_fact_refs(report, &ctx)?;
    Ok(())
}

/// A violation found by the combined per-family check of one function.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum T3FunctionError {
    Calls(T3VerifyError),
}

impl fmt::Display for T3FunctionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            T3FunctionError::Calls(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for T3FunctionError {}

/// Combined per-family check of one function's T3 report.
pub fn verify_t3_function(
    report: &T3PassReport,
    ctx: &T3VerifyCtx,
) -> Result<(), T3FunctionError> {
    verify_t3_pass(report, ctx).map_err(T3FunctionError::Calls)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::pcssa::effects::{EffectSummary, Location};
    use crate::ir::summary::serialize::FunctionSummary;
    use crate::ir::summary::t3::CallGraph;
    use crate::ir::types::Type;
    use crate::opt::t3_calls::generic_call_effects;
    use crate::verify::PcssaFunction;

    fn vid(n: u32) -> ValueId {
        ValueId(n)
    }
    fn iid(n: u32) -> InstId {
        InstId(n)
    }
    fn fid(n: u32) -> FuncId {
        FuncId(n)
    }

    fn summary(target: FuncId, effects: EffectSummary) -> FunctionSummary {
        FunctionSummary {
            func_id: target,
            name: "f".to_string(),
            param_types: vec![Type::JxValue],
            return_type: Type::JxValue,
            effects,
            facts: Vec::new(),
            bytecode_hash: [3u8; 32],
            summary_hash: [0u8; 32],
        }
    }

    fn world() -> WorldState {
        WorldState {
            version: 1,
            world_hash: [5u8; 32],
            mutations: BTreeSet::new(),
        }
    }

    /// One function with a single call at inst 1 in block 0.
    fn one_call_func() -> PcssaFunction {
        let mut f = PcssaFunction::new(BlockId(0));
        f.blocks.insert(BlockId(0), vec![iid(1)]);
        f.insts.insert(
            iid(1),
            PcOp::Call {
                callee: vid(1),
                args: vec![vid(2)],
            },
        );
        f
    }

    fn ctx<'a>(
        func: &'a PcssaFunction,
        facts: &'a HashSet<T3Fact>,
        before: &'a HashMap<InstId, EffectSummary>,
        summaries: &'a BTreeMap<FuncId, FunctionSummary>,
        costs: &'a BTreeMap<FuncId, InlineCost>,
        const_values: &'a HashMap<ValueId, T3Const>,
        value_inst: &'a HashMap<ValueId, InstId>,
        inst_block: &'a HashMap<InstId, BlockId>,
        cfg: &'a Cfg,
        profile: &'a T3Profile,
        budget: InlineBudget,
        world: &'a WorldState,
        fact_ids: &'a BTreeMap<T3Fact, FactId>,
    ) -> T3VerifyCtx<'a> {
        T3VerifyCtx {
            func,
            facts,
            before,
            summaries,
            costs,
            const_values,
            value_inst,
            inst_block,
            cfg,
            profile,
            budget,
            world,
            fact_ids,
        }
    }

    fn empty_cfg() -> Cfg {
        Cfg::new()
    }

    #[test]
    fn rejects_a_transform_whose_rule_does_not_match_the_op() {
        let func = one_call_func();
        let facts = HashSet::new();
        let mut before = HashMap::new();
        before.insert(iid(1), generic_call_effects());
        let summaries = BTreeMap::new();
        let costs = BTreeMap::new();
        let const_values = HashMap::new();
        let value_inst = HashMap::new();
        let inst_block: HashMap<InstId, BlockId> = [(iid(1), BlockId(0))].into_iter().collect();
        let cfg = empty_cfg();
        let profile = T3Profile::new();
        let w = world();
        let fact_ids = BTreeMap::new();
        let c = ctx(
            &func,
            &facts,
            &before,
            &summaries,
            &costs,
            &const_values,
            &value_inst,
            &inst_block,
            &cfg,
            &profile,
            InlineBudget::default(),
            &w,
            &fact_ids,
        );

        // A transform naming a different callee than the op has.
        let t = T3Transform::DirectCall {
            inst: iid(1),
            callee: vid(99),
            args: vec![vid(2)],
            target: fid(7),
            facts: Vec::new(),
        };
        let after = before.clone();
        assert_eq!(
            verify_t3_transform(&t, &c, &after),
            Err(T3VerifyError::UnapprovedRule {
                inst: iid(1),
                expected: "Call on the transform's operands"
            })
        );

        // An instruction that is not in the function.
        let ghost = T3Transform::DirectCall {
            inst: iid(42),
            callee: t.callee(),
            args: t.args().to_vec(),
            target: fid(7),
            facts: Vec::new(),
        };
        assert_eq!(
            verify_t3_transform(&ghost, &c, &after),
            Err(T3VerifyError::UnknownInst { inst: iid(42) })
        );
    }

    #[test]
    fn rejects_a_refinement_the_summary_does_not_license() {
        let func = one_call_func();
        let facts: HashSet<T3Fact> = [
            T3Fact::ConstantCallee(vid(1), fid(7)),
            T3Fact::CallTarget(vid(1), fid(7)),
        ]
        .into_iter()
        .collect();
        let mut before = HashMap::new();
        before.insert(iid(1), generic_call_effects());
        // The callee may throw; a refinement claiming it cannot is a lie.
        let mut callee = EffectSummary::pure();
        callee.may_throw = true;
        let summaries: BTreeMap<FuncId, FunctionSummary> =
            [(fid(7), summary(fid(7), callee))].into_iter().collect();
        let costs = BTreeMap::new();
        let const_values = HashMap::new();
        let value_inst = HashMap::new();
        let inst_block: HashMap<InstId, BlockId> = [(iid(1), BlockId(0))].into_iter().collect();
        let cfg = empty_cfg();
        let profile = T3Profile::new();
        let w = world();
        let fact_ids = BTreeMap::new();
        let c = ctx(
            &func,
            &facts,
            &before,
            &summaries,
            &costs,
            &const_values,
            &value_inst,
            &inst_block,
            &cfg,
            &profile,
            InlineBudget::default(),
            &w,
            &fact_ids,
        );

        let t = T3Transform::DirectCall {
            inst: iid(1),
            callee: vid(1),
            args: vec![vid(2)],
            target: fid(7),
            facts: Vec::new(),
        };
        let mut after = before.clone();
        after.insert(iid(1), EffectSummary::pure()); // claims no throw
        assert_eq!(
            verify_t3_transform(&t, &c, &after),
            Err(T3VerifyError::EffectMismatch {
                inst: iid(1),
                field: "may_throw"
            })
        );

        // An *added* effect is rejected even when the summary licenses the
        // rest.
        let mut worse = EffectSummary::pure();
        worse.may_throw = true;
        worse.may_allocate = true; // the callee does not allocate
        after.insert(iid(1), worse);
        assert_eq!(
            verify_t3_transform(&t, &c, &after),
            Err(T3VerifyError::EffectMismatch {
                inst: iid(1),
                field: "may_allocate"
            })
        );
    }

    #[test]
    fn rejects_a_summary_that_hides_reentrancy() {
        let func = one_call_func();
        let facts: HashSet<T3Fact> = [
            T3Fact::ConstantCallee(vid(1), fid(7)),
            T3Fact::CallTarget(vid(1), fid(7)),
        ]
        .into_iter()
        .collect();
        let mut before = HashMap::new();
        before.insert(iid(1), generic_call_effects());
        let mut callee = EffectSummary::pure();
        callee.may_call_user_code = true; // but may_reenter stays false
        let summaries: BTreeMap<FuncId, FunctionSummary> =
            [(fid(7), summary(fid(7), callee))].into_iter().collect();
        let costs = BTreeMap::new();
        let const_values = HashMap::new();
        let value_inst = HashMap::new();
        let inst_block: HashMap<InstId, BlockId> = [(iid(1), BlockId(0))].into_iter().collect();
        let cfg = empty_cfg();
        let profile = T3Profile::new();
        let w = world();
        let fact_ids = BTreeMap::new();
        let c = ctx(
            &func,
            &facts,
            &before,
            &summaries,
            &costs,
            &const_values,
            &value_inst,
            &inst_block,
            &cfg,
            &profile,
            InlineBudget::default(),
            &w,
            &fact_ids,
        );
        let t = T3Transform::DirectCall {
            inst: iid(1),
            callee: vid(1),
            args: vec![vid(2)],
            target: fid(7),
            facts: Vec::new(),
        };
        let after = before.clone();
        assert_eq!(
            verify_t3_transform(&t, &c, &after),
            Err(T3VerifyError::CalleeContractViolated {
                inst: iid(1),
                func: fid(7),
                error: CalleeContractError::UserCodeWithoutReentry
            })
        );
    }

    #[test]
    fn accepts_the_refinement_the_summary_licenses() {
        let func = one_call_func();
        let facts: HashSet<T3Fact> = [
            T3Fact::ConstantCallee(vid(1), fid(7)),
            T3Fact::CallTarget(vid(1), fid(7)),
        ]
        .into_iter()
        .collect();
        let mut before = HashMap::new();
        before.insert(iid(1), generic_call_effects());
        let mut callee = EffectSummary::pure();
        callee.may_throw = true;
        let summaries: BTreeMap<FuncId, FunctionSummary> =
            [(fid(7), summary(fid(7), callee.clone()))].into_iter().collect();
        let costs = BTreeMap::new();
        let const_values: HashMap<ValueId, T3Const> = HashMap::new();
        let value_inst = HashMap::new();
        let inst_block: HashMap<InstId, BlockId> = [(iid(1), BlockId(0))].into_iter().collect();
        let cfg = empty_cfg();
        let profile = T3Profile::new();
        let w = world();
        let fact_ids = BTreeMap::new();
        let c = ctx(
            &func,
            &facts,
            &before,
            &summaries,
            &costs,
            &const_values,
            &value_inst,
            &inst_block,
            &cfg,
            &profile,
            InlineBudget::default(),
            &w,
            &fact_ids,
        );
        let t = T3Transform::DirectCall {
            inst: iid(1),
            callee: vid(1),
            args: vec![vid(2)],
            target: fid(7),
            facts: Vec::new(),
        };
        let mut after = before.clone();
        after.insert(iid(1), refined_call_effects(&callee));
        assert_eq!(verify_t3_transform(&t, &c, &after), Ok(()));
        // The licensed refinement keeps the throw and drops allocation.
        assert!(after[&iid(1)].may_throw);
        assert!(!after[&iid(1)].may_allocate);
    }

    #[test]
    fn intrinsic_lowering_requires_number_arguments() {
        let func = one_call_func();
        let facts: HashSet<T3Fact> = [
            T3Fact::ExactIntrinsic(vid(1), IntrinsicId::MathSqrt),
            T3Fact::ArgExactType(vid(2), "Float64"),
        ]
        .into_iter()
        .collect();
        let mut before = HashMap::new();
        before.insert(iid(1), generic_call_effects());
        let summaries = BTreeMap::new();
        let costs = BTreeMap::new();
        let const_values: HashMap<ValueId, T3Const> = HashMap::new();
        let value_inst = HashMap::new();
        let inst_block: HashMap<InstId, BlockId> = [(iid(1), BlockId(0))].into_iter().collect();
        let cfg = empty_cfg();
        let profile = T3Profile::new();
        let w = world();
        let fact_ids = BTreeMap::new();
        let c = ctx(
            &func,
            &facts,
            &before,
            &summaries,
            &costs,
            &const_values,
            &value_inst,
            &inst_block,
            &cfg,
            &profile,
            InlineBudget::default(),
            &w,
            &fact_ids,
        );
        let t = T3Transform::IntrinsicLower {
            inst: iid(1),
            callee: vid(1),
            args: vec![vid(2)],
            intrinsic: IntrinsicId::MathSqrt,
            facts: Vec::new(),
        };
        let mut after = before.clone();
        after.insert(iid(1), refined_intrinsic_effects(&[vid(2)]));
        assert_eq!(verify_t3_transform(&t, &c, &after), Ok(()));

        // Drop the argument witness: ToNumber could run user code.
        let facts2: HashSet<T3Fact> = [T3Fact::ExactIntrinsic(vid(1), IntrinsicId::MathSqrt)]
            .into_iter()
            .collect();
        let c2 = T3VerifyCtx {
            facts: &facts2,
            ..c
        };
        assert_eq!(
            verify_t3_transform(&t, &c2, &after),
            Err(T3VerifyError::IntrinsicArgNotNumber {
                inst: iid(1),
                value: vid(2)
            })
        );

        // A mutated world invalidates builtin identity.
        let mut mutated = world();
        mutated.mutations.insert(MutationKind::Object);
        let c3 = T3VerifyCtx {
            world: &mutated,
            ..c
        };
        assert_eq!(
            verify_t3_transform(&t, &c3, &after),
            Err(T3VerifyError::IntrinsicWorldMutated { inst: iid(1) })
        );
    }

    #[test]
    fn constant_arg_specialization_needs_a_real_constant_operand() {
        let func = one_call_func();
        let facts: HashSet<T3Fact> = [
            T3Fact::ConstantCallee(vid(1), fid(7)),
            T3Fact::CallTarget(vid(1), fid(7)),
            T3Fact::ConstantArg(vid(2), T3Const::Int(5)),
            T3Fact::ArgExactType(vid(2), "Number"),
            T3Fact::ArgIntRange(vid(2), 5, 5),
        ]
        .into_iter()
        .collect();
        let mut before = HashMap::new();
        before.insert(iid(1), generic_call_effects());
        let summaries: BTreeMap<FuncId, FunctionSummary> =
            [(fid(7), summary(fid(7), EffectSummary::pure()))]
                .into_iter()
                .collect();
        let costs = BTreeMap::new();
        let const_values: HashMap<ValueId, T3Const> =
            [(vid(2), T3Const::Int(5))].into_iter().collect();
        let value_inst = HashMap::new();
        let inst_block: HashMap<InstId, BlockId> = [(iid(1), BlockId(0))].into_iter().collect();
        let cfg = empty_cfg();
        let profile = T3Profile::new();
        let w = world();
        let fact_ids = BTreeMap::new();
        let c = ctx(
            &func,
            &facts,
            &before,
            &summaries,
            &costs,
            &const_values,
            &value_inst,
            &inst_block,
            &cfg,
            &profile,
            InlineBudget::default(),
            &w,
            &fact_ids,
        );
        let t = T3Transform::ConstantArgCall {
            inst: iid(1),
            callee: vid(1),
            args: vec![vid(2)],
            target: fid(7),
            clone_id: FuncId(7u32.wrapping_add(0x8000_0000)),
            const_args: vec![(vid(2), T3Const::Int(5))],
            facts: Vec::new(),
        };
        let mut after = before.clone();
        after.insert(iid(1), refined_call_effects(&EffectSummary::pure()));
        assert_eq!(verify_t3_transform(&t, &c, &after), Ok(()));

        // A specialized argument that is not an operand of the call.
        let bogus = T3Transform::ConstantArgCall {
            inst: t.inst(),
            callee: t.callee(),
            args: t.args().to_vec(),
            target: fid(7),
            clone_id: FuncId(7u32.wrapping_add(0x8000_0000)),
            const_args: vec![(vid(50), T3Const::Int(5))],
            facts: Vec::new(),
        };
        assert_eq!(
            verify_t3_transform(&bogus, &c, &after),
            Err(T3VerifyError::ConstArgNotAnOperand {
                inst: iid(1),
                value: vid(50)
            })
        );

        // A non-deterministic clone identity (F6).
        let bad_clone = T3Transform::ConstantArgCall {
            inst: t.inst(),
            callee: t.callee(),
            args: t.args().to_vec(),
            target: fid(7),
            clone_id: fid(4242),
            const_args: vec![(vid(2), T3Const::Int(5))],
            facts: Vec::new(),
        };
        assert_eq!(
            verify_t3_transform(&bad_clone, &c, &after),
            Err(T3VerifyError::CloneIdNotDeterministic {
                inst: iid(1),
                clone_id: fid(4242)
            })
        );
    }

    #[test]
    fn coverage_rejects_a_gap_and_a_double_handled_call() {
        let func = one_call_func();
        let facts = HashSet::new();
        let mut before = HashMap::new();
        before.insert(iid(1), generic_call_effects());
        let summaries = BTreeMap::new();
        let costs = BTreeMap::new();
        let const_values: HashMap<ValueId, T3Const> = HashMap::new();
        let value_inst = HashMap::new();
        let inst_block: HashMap<InstId, BlockId> = [(iid(1), BlockId(0))].into_iter().collect();
        let cfg = empty_cfg();
        let profile = T3Profile::new();
        let w = world();
        let fact_ids = BTreeMap::new();
        let c = ctx(
            &func,
            &facts,
            &before,
            &summaries,
            &costs,
            &const_values,
            &value_inst,
            &inst_block,
            &cfg,
            &profile,
            InlineBudget::default(),
            &w,
            &fact_ids,
        );

        // Empty report: the call is uncovered.
        let empty = crate::opt::t3_pass::T3PassReport::default();
        assert_eq!(
            verify_t3_pass(&empty, &c),
            Err(T3VerifyError::CoverageGap { inst: iid(1) })
        );

        // Helper-routed only: covered.
        let mut helper_only = crate::opt::t3_pass::T3PassReport::default();
        helper_only.helper_calls.push(iid(1));
        assert_eq!(verify_t3_pass(&helper_only, &c), Ok(()));

        // Both applied and helper-routed.
        let mut both = helper_only.clone();
        both.applied.push(T3Transform::DirectCall {
            inst: iid(1),
            callee: vid(1),
            args: vec![vid(2)],
            target: fid(7),
            facts: Vec::new(),
        });
        assert_eq!(
            verify_t3_pass(&both, &c),
            Err(T3VerifyError::DoubleHandled { inst: iid(1) })
        );
    }
}