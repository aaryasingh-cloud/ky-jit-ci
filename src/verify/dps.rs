//! Independent verification of a DPS plan — findings F3 and F6.
//!
//! `ir::summary::dps::plan_dps` *proposes* a whole-program specialization
//! plan; this module *disposes*. Nothing in the plan is trusted:
//!
//! 1. **Integrity** — the plan version is one this verifier understands, and
//!    `plan_hash` matches a fresh content hash (a tampered artifact is
//!    rejected before any decision is even read, C3).
//! 2. **Coverage** — the plan covers exactly the functions it was given, and
//!    every instruction of every function has exactly one op entry. An op
//!    that is neither planned nor routed to a helper call is a dropped
//!    observable effect (F7-style obligation), not a missed optimization.
//! 3. **Direct claims** — for every `Direct` op the checker rebuilds the
//!    candidate rewrite *from the function's own op*, re-runs the witness
//!    check against the function's own facts and effects, re-runs `apply_t1`,
//!    and requires the plan's declared fact references and dropped-effect
//!    list to match exactly. A plan that claims an effect removal the
//!    witnesses do not license is rejected (F3: a valid fact is not a valid
//!    rewrite).
//! 4. **Helper fallbacks** — for every `HelperCall` op the checker requires
//!    the fallback to be *justified*: either the op is not covered by an
//!    admitted package, or the witness check genuinely fails and the recorded
//!    reason names a fact that is genuinely absent. A helper call recorded
//!    where a proven direct lowering existed means the planner and the
//!    verifier disagree — rejected, because the plan is the artifact's
//!    contract.
//! 5. **Execution choices** — a `Native` function must be admitted, in a
//!    matching world, allowed by policy, within budget, free of unmodeled
//!    ops, and (under the default policy) calling only native functions. A
//!    `Vm` function's recorded reason must name a precondition that actually
//!    fails.
//! 6. **Dependency hashes** — each function's `dep_hashes` must equal its
//!    transitive dependency hashes (F6: per-variant build deps, never
//!    process-local identities).
//!
//! The checker never calls back into the planner's decision code: it re-derives
//! every claim from `DpsInput` + `DpsPolicy` + the plan.

use crate::ir::pcssa::effects::EffectSummary;
use crate::ir::pcssa::ids::{InstId, ValueId};
use crate::ir::pcssa::ops::PcOp;
use crate::ir::summary::deps::{compute_transitive_deps, DependencyHash};
use crate::ir::summary::dps::{
    describe_fact, dropped_fields, AdmittedPackage, DecisionReason, DpsInput, DpsPlan, DpsPolicy,
    ExecutionChoice, FactRef, FunctionPlan, OpChoice, OpPlan, DPS_PLAN_VERSION,
};
use crate::ir::summary::world::{match_world, WorldMatch};
use crate::opt::t1_numeric::{apply_t1, check_t1_facts, T1Fact, T1Transform};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;

/// A plan the checker refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DpsVerifyError {
    /// The plan format is newer (or older) than this verifier.
    VersionMismatch { found: u32, expected: u32 },
    /// `plan_hash` does not match a fresh content hash: the plan was edited
    /// after it was produced, or produced by different inputs.
    PlanHashMismatch,
    /// The plan's function set differs from the input's.
    FunctionSetMismatch {
        missing: Vec<String>,
        extra: Vec<String>,
    },
    /// An instruction of the function has no op entry.
    OpCoverageGap { func: String, inst: InstId },
    /// An op entry names an instruction the function does not contain.
    OpNotInFunction { func: String, inst: InstId },
    /// Two op entries for the same instruction.
    DuplicateOp { func: String, inst: InstId },
    /// `direct_ops`/`helper_ops` disagree with the op entries.
    CountMismatch {
        func: String,
        field: &'static str,
        found: u32,
        expected: u32,
    },
    /// `dep_hashes` disagree with the transitive dependency hashes.
    DepHashMismatch { func: String },
    /// A `Direct` op whose witness check fails on the function's own facts.
    DirectClaimUnsound {
        func: String,
        inst: InstId,
        missing: Vec<String>,
    },
    /// A `Direct` op whose declared fact references differ from the
    /// candidate's declared facts.
    FactRefsMismatch { func: String, inst: InstId },
    /// A `Direct` op whose dropped-effect list differs from the refinement
    /// the witnesses actually license.
    DroppedFieldsMismatch {
        func: String,
        inst: InstId,
        claimed: Vec<String>,
        actual: Vec<String>,
    },
    /// A fact reference that cannot be resolved back to a witness.
    UnresolvableFactRef { func: String, inst: InstId },
    /// A `Direct` T1 op while the policy does not admit the T1 package.
    PackageNotAdmitted { func: String, inst: InstId },
    /// A `HelperCall` op where a proven direct lowering existed.
    HelperCallUnjustified { func: String, inst: InstId },
    /// A `HelperCall` whose recorded reason does not name an absent witness.
    HelperReasonWrong {
        func: String,
        inst: InstId,
        reason: String,
    },
    /// A `HelperCall` whose reason does not match the op's coverage.
    HelperReasonMismatch {
        func: String,
        inst: InstId,
        expected: String,
    },
    /// A `Native` function that fails a precondition the plan claims it met.
    NativeUnjustified { func: String, detail: String },
    /// A `Vm` function whose recorded reason names no failing precondition.
    VmReasonInconsistent { func: String, reason: String },
    /// A `Native` function calling a `Vm` callee under a policy that forbids
    /// native→VM transfer inside one specialized unit.
    CalleeNotNative { func: String, callee: String },
    /// The native budget was exceeded.
    BudgetViolation { func: String },
}

impl fmt::Display for DpsVerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DpsVerifyError::VersionMismatch { found, expected } => write!(
                f,
                "plan version {found} but this verifier understands {expected}"
            ),
            DpsVerifyError::PlanHashMismatch => {
                write!(f, "plan_hash does not match a fresh content hash")
            }
            DpsVerifyError::FunctionSetMismatch { missing, extra } => write!(
                f,
                "plan covers the wrong functions (missing: {missing:?}, extra: {extra:?})"
            ),
            DpsVerifyError::OpCoverageGap { func, inst } => {
                write!(f, "{func}: InstId({}) has no op entry", inst.0)
            }
            DpsVerifyError::OpNotInFunction { func, inst } => {
                write!(f, "{func}: op entry names unknown InstId({})", inst.0)
            }
            DpsVerifyError::DuplicateOp { func, inst } => {
                write!(f, "{func}: InstId({}) has two op entries", inst.0)
            }
            DpsVerifyError::CountMismatch {
                func,
                field,
                found,
                expected,
            } => write!(
                f,
                "{func}: {field} is {found} but the op entries say {expected}"
            ),
            DpsVerifyError::DepHashMismatch { func } => {
                write!(f, "{func}: dep_hashes differ from the transitive deps")
            }
            DpsVerifyError::DirectClaimUnsound {
                func,
                inst,
                missing,
            } => write!(
                f,
                "{func}: InstId({}) is planned Direct but lacks {missing:?}",
                inst.0
            ),
            DpsVerifyError::FactRefsMismatch { func, inst } => write!(
                f,
                "{func}: InstId({}) declares fact references the candidate does not",
                inst.0
            ),
            DpsVerifyError::DroppedFieldsMismatch {
                func,
                inst,
                claimed,
                actual,
            } => write!(
                f,
                "{func}: InstId({}) claims dropped effects {claimed:?} but the refinement drops {actual:?}",
                inst.0
            ),
            DpsVerifyError::UnresolvableFactRef { func, inst } => write!(
                f,
                "{func}: InstId({}) references a fact outside the closed vocabulary",
                inst.0
            ),
            DpsVerifyError::PackageNotAdmitted { func, inst } => write!(
                f,
                "{func}: InstId({}) is planned Direct but no admitted package covers it",
                inst.0
            ),
            DpsVerifyError::HelperCallUnjustified { func, inst } => write!(
                f,
                "{func}: InstId({}) is a helper call but a proven direct lowering existed",
                inst.0
            ),
            DpsVerifyError::HelperReasonWrong { func, inst, reason } => write!(
                f,
                "{func}: InstId({}) helper reason `{reason}` names no absent witness",
                inst.0
            ),
            DpsVerifyError::HelperReasonMismatch {
                func,
                inst,
                expected,
            } => write!(
                f,
                "{func}: InstId({}) helper reason should be `{expected}`",
                inst.0
            ),
            DpsVerifyError::NativeUnjustified { func, detail } => {
                write!(f, "{func}: planned Native but {detail}")
            }
            DpsVerifyError::VmReasonInconsistent { func, reason } => {
                write!(f, "{func}: planned Vm with reason {reason:?}, which does not fail")
            }
            DpsVerifyError::CalleeNotNative { func, callee } => {
                write!(f, "{func}: planned Native but calls VM function {callee}")
            }
            DpsVerifyError::BudgetViolation { func } => {
                write!(f, "{func}: planned Native past the native-function budget")
            }
        }
    }
}

impl std::error::Error for DpsVerifyError {}

/// Stable name for a function, for diagnostics.
fn fname(fid: crate::ir::facts::grammar::FuncId) -> String {
    format!("FuncId({})", fid.0)
}

/// The working fact set: input facts plus the one legal derivation
/// (`TypedArrayKind` → `ExactType`). Mirrors the planner; the derivation is
/// re-done here from the input facts, not copied from the plan.
fn working_facts(facts: &HashSet<T1Fact>) -> HashSet<T1Fact> {
    let mut out = facts.clone();
    let derived: Vec<T1Fact> = out
        .iter()
        .filter_map(|f| match f {
            T1Fact::TypedArrayKind(arr, kind) => Some(T1Fact::ExactType(*arr, *kind)),
            _ => None,
        })
        .collect();
    out.extend(derived);
    out
}

/// Does fact `f` mention any of `subjects`?
fn mentions(f: &T1Fact, subjects: &[ValueId]) -> bool {
    let hit = |v: ValueId| subjects.contains(&v);
    match f {
        T1Fact::NonNull(v)
        | T1Fact::ExactType(v, _)
        | T1Fact::ExactInteger(v)
        | T1Fact::IntRange(v, ..)
        | T1Fact::InBounds(v, ..)
        | T1Fact::StableBacking(v)
        | T1Fact::GcPin(v)
        | T1Fact::TypedArrayKind(v, _)
        | T1Fact::LoopPollSafepoint(v)
        | T1Fact::ShapeFact(v, _)
        | T1Fact::PrototypeFact(v, _)
        | T1Fact::OwnDataProperty(v, _, _) => hit(*v),
        T1Fact::NoAlias(a, b) => hit(*a) || hit(*b),
        T1Fact::NoByteOffsetOverflow(v, _, _) => hit(*v),
    }
}

/// The witnesses attached to `subjects`, in deterministic order — the same
/// declaration rule the planner uses, re-derived here from the fact set.
fn declared(facts: &HashSet<T1Fact>, subjects: &[ValueId]) -> Vec<T1Fact> {
    let mut v: Vec<T1Fact> = facts
        .iter()
        .filter(|f| mentions(f, subjects))
        .copied()
        .collect();
    v.sort();
    v
}

/// Rebuild the candidate rewrite for `op` from the function itself.
fn candidate(op: &PcOp, inst: InstId, facts: &HashSet<T1Fact>) -> Option<T1Transform> {
    match op {
        PcOp::TypedArrayLoad { arr, idx } => Some(T1Transform::TypedArrayLoadToRaw {
            inst,
            buffer: *arr,
            index: *idx,
            facts: declared(facts, &[*arr, *idx]),
        }),
        PcOp::TypedArrayStore { arr, idx, val } => Some(T1Transform::TypedArrayStoreToRaw {
            inst,
            buffer: *arr,
            index: *idx,
            value: *val,
            facts: declared(facts, &[*arr, *idx, *val]),
        }),
        PcOp::Add { a, b }
        | PcOp::Sub { a, b }
        | PcOp::Mul { a, b }
        | PcOp::CheckedAdd { a, b }
        | PcOp::CheckedMul { a, b } => Some(T1Transform::IntArithUnbox {
            inst,
            facts: declared(facts, &[*a, *b]),
        }),
        _ => None,
    }
}

/// Is `op` covered by the T1 numeric package?
fn t1_eligible(op: &PcOp) -> bool {
    matches!(
        op,
        PcOp::TypedArrayLoad { .. }
            | PcOp::TypedArrayStore { .. }
            | PcOp::Add { .. }
            | PcOp::Sub { .. }
            | PcOp::Mul { .. }
            | PcOp::CheckedAdd { .. }
            | PcOp::CheckedMul { .. }
    )
}

/// The reason a helper call must record for an op no admitted package covers.
fn expected_uncovered_reason(op: &PcOp) -> DecisionReason {
    match op {
        PcOp::Other => DecisionReason::UnmodeledOp("PcOp::Other".to_string()),
        _ => DecisionReason::NoAdmittedPackage(format!("{op:?}")),
    }
}

/// Check one op entry against the function it belongs to.
#[allow(clippy::too_many_arguments)]
fn verify_op(
    func: &str,
    entry: &OpPlan,
    op: &PcOp,
    facts: &HashSet<T1Fact>,
    effects: &HashMap<InstId, EffectSummary>,
    t1_admitted: bool,
) -> Result<(), DpsVerifyError> {
    let inst = entry.inst;
    let Some(t) = candidate(op, inst, facts) else {
        // Not covered by the T1 package: the entry must be a helper call
        // whose reason names the coverage gap.
        let expected = expected_uncovered_reason(op);
        return match entry.choice {
            OpChoice::HelperCall if entry.reason == expected => Ok(()),
            OpChoice::HelperCall => Err(DpsVerifyError::HelperReasonMismatch {
                func: func.to_string(),
                inst,
                expected: format!("{expected:?}"),
            }),
            OpChoice::Direct => Err(DpsVerifyError::PackageNotAdmitted {
                func: func.to_string(),
                inst,
            }),
        };
    };

    // The op IS T1-eligible: the witness check decides.
    match check_t1_facts(&t, facts, effects) {
        Ok(()) => {
            // A proven direct lowering exists. If the policy does not admit
            // the package, the conservative plan is a helper call whose
            // reason names the absent package — not a violation.
            if !t1_admitted {
                return match entry.choice {
                    OpChoice::HelperCall
                        if matches!(
                            entry.reason,
                            DecisionReason::NoAdmittedPackage(_)
                        ) =>
                    {
                        Ok(())
                    }
                    OpChoice::HelperCall => Err(DpsVerifyError::HelperReasonMismatch {
                        func: func.to_string(),
                        inst,
                        expected: "NoAdmittedPackage(..)".to_string(),
                    }),
                    OpChoice::Direct => Err(DpsVerifyError::PackageNotAdmitted {
                        func: func.to_string(),
                        inst,
                    }),
                };
            }
            if entry.choice != OpChoice::Direct {
                return Err(DpsVerifyError::HelperCallUnjustified {
                    func: func.to_string(),
                    inst,
                });
            }
            // The declared fact references must be exactly the candidate's.
            let expected_refs: Vec<FactRef> = t
                .facts()
                .iter()
                .filter_map(FactRef::from_t1_fact)
                .collect();
            if entry.facts != expected_refs {
                return Err(DpsVerifyError::FactRefsMismatch {
                    func: func.to_string(),
                    inst,
                });
            }
            for r in &entry.facts {
                if r.to_t1_fact().is_none() {
                    return Err(DpsVerifyError::UnresolvableFactRef {
                        func: func.to_string(),
                        inst,
                    });
                }
            }
            // The dropped-effect list must be exactly what the refinement
            // the witnesses license actually removes (F3).
            let after = apply_t1(&t, effects).ok_or(DpsVerifyError::DirectClaimUnsound {
                func: func.to_string(),
                inst,
                missing: vec!["apply_t1 refused".to_string()],
            })?;
            let actual = match (
                effects.get(&inst),
                after.get(&inst),
            ) {
                (Some(before), Some(after)) => dropped_fields(before, after),
                _ => Vec::new(),
            };
            if entry.dropped != actual {
                return Err(DpsVerifyError::DroppedFieldsMismatch {
                    func: func.to_string(),
                    inst,
                    claimed: entry.dropped.clone(),
                    actual,
                });
            }
            Ok(())
        }
        Err(missing) => {
            // The fallback must be recorded, and must name a genuinely absent
            // witness (or the coverage gap).
            if entry.choice != OpChoice::HelperCall {
                return Err(DpsVerifyError::DirectClaimUnsound {
                    func: func.to_string(),
                    inst,
                    missing: missing.iter().map(describe_fact).collect(),
                });
            }
            let descriptions: Vec<String> = missing.iter().map(describe_fact).collect();
            match &entry.reason {
                DecisionReason::MissingFact(name) if descriptions.contains(name) => Ok(()),
                DecisionReason::MissingFact(_) => Err(DpsVerifyError::HelperReasonWrong {
                    func: func.to_string(),
                    inst,
                    reason: format!("{:?}", entry.reason),
                }),
                // The op is eligible and unproven, so the reason must be a
                // missing witness — not a coverage claim.
                _ => Err(DpsVerifyError::HelperReasonMismatch {
                    func: func.to_string(),
                    inst,
                    expected: format!("MissingFact(one of {descriptions:?})"),
                }),
            }
        }
    }
}

/// Check one function's op entries: coverage, counts, dependency hashes, and
/// every per-op claim.
fn verify_function_ops(
    plan_func: &FunctionPlan,
    input: &DpsInput,
    policy: &DpsPolicy,
) -> Result<(), DpsVerifyError> {
    let name = fname(plan_func.func_id);
    let Some(func) = input.functions.get(&plan_func.func_id) else {
        return Err(DpsVerifyError::FunctionSetMismatch {
            missing: vec![name],
            extra: Vec::new(),
        });
    };
    let facts = working_facts(&func.facts);
    let t1_admitted = policy
        .admitted_packages
        .contains(&AdmittedPackage::T1Numeric);

    // Coverage: one entry per instruction, no extras, no duplicates.
    let mut seen: BTreeSet<InstId> = BTreeSet::new();
    for entry in &plan_func.ops {
        if !func.ops.contains_key(&entry.inst) {
            return Err(DpsVerifyError::OpNotInFunction {
                func: name.clone(),
                inst: entry.inst,
            });
        }
        if !seen.insert(entry.inst) {
            return Err(DpsVerifyError::DuplicateOp {
                func: name.clone(),
                inst: entry.inst,
            });
        }
    }
    for inst in func.ops.keys() {
        if !seen.contains(inst) {
            return Err(DpsVerifyError::OpCoverageGap {
                func: name.clone(),
                inst: *inst,
            });
        }
    }

    // Counts.
    let direct = plan_func
        .ops
        .iter()
        .filter(|o| o.choice == OpChoice::Direct)
        .count() as u32;
    let helper = plan_func.ops.len() as u32 - direct;
    if plan_func.direct_ops != direct {
        return Err(DpsVerifyError::CountMismatch {
            func: name.clone(),
            field: "direct_ops",
            found: plan_func.direct_ops,
            expected: direct,
        });
    }
    if plan_func.helper_ops != helper {
        return Err(DpsVerifyError::CountMismatch {
            func: name.clone(),
            field: "helper_ops",
            found: plan_func.helper_ops,
            expected: helper,
        });
    }

    // Dependency hashes (F6).
    let expected_deps: Vec<[u8; 32]> = compute_transitive_deps(input.summaries, plan_func.func_id)
        .into_iter()
        .map(|DependencyHash(h)| h)
        .collect();
    if plan_func.dep_hashes != expected_deps {
        return Err(DpsVerifyError::DepHashMismatch { func: name.clone() });
    }

    // Per-op claims.
    for entry in &plan_func.ops {
        let op = &func.ops[&entry.inst];
        verify_op(&name, entry, op, &facts, &func.effects, t1_admitted)?;
    }
    Ok(())
}

/// Check one function's execution choice against every precondition.
fn verify_execution_choice(
    plan_func: &FunctionPlan,
    plan: &DpsPlan,
    input: &DpsInput,
    policy: &DpsPolicy,
    world_match: &WorldMatch,
    natives_before: usize,
) -> Result<(), DpsVerifyError> {
    let name = fname(plan_func.func_id);
    let Some(func) = input.functions.get(&plan_func.func_id) else {
        return Err(DpsVerifyError::FunctionSetMismatch {
            missing: vec![name],
            extra: Vec::new(),
        });
    };

    // Preconditions for native execution, re-derived from the input.
    let mut failures: Vec<String> = Vec::new();
    if !func.admitted {
        failures.push("not admitted by the Phase-A gate".to_string());
    }
    if !policy.allow_native {
        failures.push("policy forbids native execution".to_string());
    }
    if !matches!(world_match, WorldMatch::Match) {
        failures.push("world state does not match the policy".to_string());
    }
    if func
        .ops
        .values()
        .any(|op| matches!(op, PcOp::Other))
    {
        failures.push("an op has no modeled semantics".to_string());
    }
    if let Some(max) = policy.max_native_functions {
        if natives_before >= max {
            failures.push("native-function budget exhausted".to_string());
        }
    }
    if policy.require_native_callees {
        let mut callees: Vec<crate::ir::facts::grammar::FuncId> =
            func.callees.iter().copied().collect();
        callees.sort_by_key(|c| c.0);
        for callee in callees {
            let callee_native = plan
                .function(callee)
                .map(|f| f.choice == ExecutionChoice::Native)
                .unwrap_or(false);
            if !callee_native {
                failures.push(format!("callee {} is not native", fname(callee)));
            }
        }
    }

    match plan_func.choice {
        ExecutionChoice::Native => {
            if !failures.is_empty() {
                return Err(DpsVerifyError::NativeUnjustified {
                    func: name,
                    detail: failures.join("; "),
                });
            }
            // The recorded reason must be the all-clear one.
            if plan_func.reason != DecisionReason::FactsComplete {
                return Err(DpsVerifyError::NativeUnjustified {
                    func: name,
                    detail: format!("recorded reason is {:?}", plan_func.reason),
                });
            }
            Ok(())
        }
        ExecutionChoice::Vm => {
            // Every recorded reason must name a precondition that fails.
            let consistent = match &plan_func.reason {
                DecisionReason::FactsComplete => false,
                DecisionReason::NotAdmitted => !func.admitted,
                DecisionReason::PolicyForbidsNative => !policy.allow_native,
                DecisionReason::WorldMismatch(_) => {
                    !matches!(world_match, WorldMatch::Match)
                }
                DecisionReason::UnmodeledOp(_) => func
                    .ops
                    .values()
                    .any(|op| matches!(op, PcOp::Other)),
                DecisionReason::CalleeNotSpecialized(callee) => {
                    func.callees.contains(callee)
                        && plan
                            .function(*callee)
                            .map(|f| f.choice == ExecutionChoice::Vm)
                            .unwrap_or(false)
                }
                DecisionReason::BudgetExhausted => policy
                    .max_native_functions
                    .map(|max| natives_before >= max)
                    .unwrap_or(false),
                // An op-level fallback reason is not a function-level reason.
                DecisionReason::MissingFact(_) | DecisionReason::NoAdmittedPackage(_) => false,
            };
            if consistent {
                Ok(())
            } else {
                Err(DpsVerifyError::VmReasonInconsistent {
                    func: name,
                    reason: format!("{:?}", plan_func.reason),
                })
            }
        }
    }
}

/// Verify a whole plan against the inputs it was planned from.
///
/// `Ok(())` = the plan is internally consistent, covers the whole program,
/// and every native/direct decision is justified by witnesses the checker
/// re-derived itself.
pub fn verify_dps_plan(
    plan: &DpsPlan,
    input: &DpsInput,
    policy: &DpsPolicy,
) -> Result<(), DpsVerifyError> {
    // (1) Integrity.
    if plan.version != DPS_PLAN_VERSION {
        return Err(DpsVerifyError::VersionMismatch {
            found: plan.version,
            expected: DPS_PLAN_VERSION,
        });
    }
    if plan.plan_hash != crate::ir::summary::dps::compute_dps_hash(plan) {
        return Err(DpsVerifyError::PlanHashMismatch);
    }

    // (2) Coverage of the function set.
    let planned: BTreeSet<_> = plan.functions.keys().copied().collect();
    let given: BTreeSet<_> = input.functions.keys().copied().collect();
    if planned != given {
        return Err(DpsVerifyError::FunctionSetMismatch {
            missing: given
                .difference(&planned)
                .copied()
                .map(fname)
                .collect(),
            extra: planned
                .difference(&given)
                .copied()
                .map(fname)
                .collect(),
        });
    }

    let world_match = match_world(&policy.world, input.world_state);

    // (3)+(4)+(5)+(6) per function, in FuncId order so the native budget is
    // counted the same way the planner fills it.
    let mut order: Vec<_> = plan.functions.keys().copied().collect();
    order.sort_by_key(|f| f.0);
    let mut natives_before = 0usize;
    for fid in order {
        let plan_func = &plan.functions[&fid];
        verify_function_ops(plan_func, input, policy)?;
        verify_execution_choice(plan_func, plan, input, policy, &world_match, natives_before)?;
        if plan_func.choice == ExecutionChoice::Native {
            natives_before += 1;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::facts::grammar::FuncId;
    use crate::ir::pcssa::effects::{Location, LocationSet};
    use crate::ir::pcssa::ops::PcConst;
    use crate::ir::summary::dps::{
        plan_dps, DpsFunctionInput, DpsPlan, DpsPolicy, DPS_MANIFEST_ENTRY_NAME,
    };
    use crate::ir::summary::serialize::FunctionSummary;
    use crate::ir::summary::world::WorldState;
    use crate::ir::summary::DependencyGraph;
    use crate::ir::types::Type;

    fn vid(n: u32) -> ValueId {
        ValueId(n)
    }
    fn iid(n: u32) -> InstId {
        InstId(n)
    }

    fn world_state() -> WorldState {
        WorldState {
            version: 1,
            world_hash: [7u8; 32],
            mutations: BTreeSet::new(),
        }
    }

    fn full_facts() -> HashSet<T1Fact> {
        [
            T1Fact::NonNull(vid(1)),
            T1Fact::TypedArrayKind(vid(1), "Float64Array"),
            T1Fact::StableBacking(vid(1)),
            T1Fact::GcPin(vid(1)),
            T1Fact::ExactInteger(vid(2)),
            T1Fact::IntRange(vid(2), 0, 99),
            T1Fact::InBounds(vid(2), 0, 99),
            T1Fact::NoByteOffsetOverflow(vid(1), vid(2), 8),
        ]
        .into_iter()
        .collect()
    }

    fn effects() -> HashMap<InstId, EffectSummary> {
        let mut e = EffectSummary::pure();
        e.may_throw = true;
        e.may_call_user_code = true;
        e.reads.insert(Location::Elements(vid(1)));
        let mut m = HashMap::new();
        m.insert(iid(0), e);
        m
    }

    fn summary(fid: FuncId, name: &str, hash: u8) -> FunctionSummary {
        FunctionSummary {
            func_id: fid,
            name: name.to_string(),
            param_types: vec![],
            return_type: Type::I32 { range: None },
            effects: EffectSummary::pure(),
            facts: vec![],
            bytecode_hash: [0u8; 32],
            summary_hash: [hash; 32],
        }
    }

    fn input_with(
        facts: HashSet<T1Fact>,
    ) -> (BTreeMap<FuncId, DpsFunctionInput>, DependencyGraph) {
        let mut ops = BTreeMap::new();
        ops.insert(iid(0), PcOp::TypedArrayLoad { arr: vid(1), idx: vid(2) });
        ops.insert(iid(1), PcOp::Return { val: Some(vid(3)) });
        let mut functions = BTreeMap::new();
        functions.insert(
            FuncId(1),
            DpsFunctionInput {
                func_id: FuncId(1),
                admitted: true,
                callees: vec![],
                facts,
                effects: effects(),
                ops,
            },
        );
        let mut summaries = DependencyGraph::default();
        summaries.nodes.insert(FuncId(1), summary(FuncId(1), "f1", 3));
        (functions, summaries)
    }

    fn plan_of(
        functions: &BTreeMap<FuncId, DpsFunctionInput>,
        summaries: &DependencyGraph,
        world: &WorldState,
        policy: &DpsPolicy,
    ) -> DpsPlan {
        let input = DpsInput {
            functions,
            world_state: world,
            summaries,
        };
        plan_dps(&input, policy)
    }

    #[test]
    fn honest_plan_verifies() {
        let (functions, summaries) = input_with(full_facts());
        let world = world_state();
        let policy = DpsPolicy::default();
        let plan = plan_of(&functions, &summaries, &world, &policy);
        let input = DpsInput {
            functions: &functions,
            world_state: &world,
            summaries: &summaries,
        };
        assert_eq!(verify_dps_plan(&plan, &input, &policy), Ok(()));
    }

    #[test]
    fn tampered_plan_hash_is_rejected() {
        let (functions, summaries) = input_with(full_facts());
        let world = world_state();
        let policy = DpsPolicy::default();
        let mut plan = plan_of(&functions, &summaries, &world, &policy);
        plan.functions
            .get_mut(&FuncId(1))
            .expect("f")
            .direct_ops = 42;
        let input = DpsInput {
            functions: &functions,
            world_state: &world,
            summaries: &summaries,
        };
        assert_eq!(
            verify_dps_plan(&plan, &input, &policy),
            Err(DpsVerifyError::PlanHashMismatch)
        );
    }

    #[test]
    fn future_plan_version_is_rejected() {
        let (functions, summaries) = input_with(full_facts());
        let world = world_state();
        let policy = DpsPolicy::default();
        let mut plan = plan_of(&functions, &summaries, &world, &policy);
        plan.version = DPS_PLAN_VERSION + 1;
        // Re-hash so only the version check can fire.
        plan.plan_hash = crate::ir::summary::dps::compute_dps_hash(&plan);
        let input = DpsInput {
            functions: &functions,
            world_state: &world,
            summaries: &summaries,
        };
        assert_eq!(
            verify_dps_plan(&plan, &input, &policy),
            Err(DpsVerifyError::VersionMismatch {
                found: DPS_PLAN_VERSION + 1,
                expected: DPS_PLAN_VERSION,
            })
        );
    }

    #[test]
    fn direct_op_without_its_witness_is_rejected() {
        let (functions, summaries) = input_with(full_facts());
        let world = world_state();
        let policy = DpsPolicy::default();
        let mut plan = plan_of(&functions, &summaries, &world, &policy);
        // Forge a Direct entry for an op whose witnesses are absent: the
        // planner would never emit this, an artifact editor might.
        let f = plan.functions.get_mut(&FuncId(1)).expect("f");
        // ops[1] is the `Return`: no admitted package covers it.
        f.ops[1].choice = OpChoice::Direct;
        f.ops[1].reason = DecisionReason::FactsComplete;
        f.ops[1].dropped = vec!["may_throw".to_string()];
        f.direct_ops = 2;
        f.helper_ops = 0;
        plan.plan_hash = crate::ir::summary::dps::compute_dps_hash(&plan);
        let input = DpsInput {
            functions: &functions,
            world_state: &world,
            summaries: &summaries,
        };
        // InstId(1) is a `Return`: no admitted package covers it.
        assert_eq!(
            verify_dps_plan(&plan, &input, &policy),
            Err(DpsVerifyError::PackageNotAdmitted {
                func: "FuncId(1)".to_string(),
                inst: iid(1),
            })
        );
    }

    #[test]
    fn dropped_effect_not_licensed_by_witnesses_is_rejected() {
        let (functions, summaries) = input_with(full_facts());
        let world = world_state();
        let policy = DpsPolicy::default();
        let mut plan = plan_of(&functions, &summaries, &world, &policy);
        let f = plan.functions.get_mut(&FuncId(1)).expect("f");
        // Claim an effect removal the refinement does not perform.
        f.ops[0].dropped = vec!["may_allocate".to_string()];
        plan.plan_hash = crate::ir::summary::dps::compute_dps_hash(&plan);
        let input = DpsInput {
            functions: &functions,
            world_state: &world,
            summaries: &summaries,
        };
        assert_eq!(
            verify_dps_plan(&plan, &input, &policy),
            Err(DpsVerifyError::DroppedFieldsMismatch {
                func: "FuncId(1)".to_string(),
                inst: iid(0),
                claimed: vec!["may_allocate".to_string()],
                actual: vec!["may_call_user_code".to_string(), "may_throw".to_string()],
            })
        );
    }

    #[test]
    fn helper_call_where_a_proof_existed_is_rejected() {
        let (functions, summaries) = input_with(full_facts());
        let world = world_state();
        let policy = DpsPolicy::default();
        let mut plan = plan_of(&functions, &summaries, &world, &policy);
        let f = plan.functions.get_mut(&FuncId(1)).expect("f");
        // Downgrade the proven load to a helper call.
        f.ops[0].choice = OpChoice::HelperCall;
        f.ops[0].reason = DecisionReason::MissingFact("nothing".to_string());
        f.ops[0].facts = Vec::new();
        f.ops[0].dropped = Vec::new();
        f.direct_ops = 0;
        f.helper_ops = 2;
        plan.plan_hash = crate::ir::summary::dps::compute_dps_hash(&plan);
        let input = DpsInput {
            functions: &functions,
            world_state: &world,
            summaries: &summaries,
        };
        assert_eq!(
            verify_dps_plan(&plan, &input, &policy),
            Err(DpsVerifyError::HelperCallUnjustified {
                func: "FuncId(1)".to_string(),
                inst: iid(0),
            })
        );
    }

    #[test]
    fn helper_reason_naming_a_present_witness_is_rejected() {
        let (functions, summaries) = input_with(full_facts());
        let world = world_state();
        let policy = DpsPolicy::default();
        let mut plan = plan_of(&functions, &summaries, &world, &policy);
        let f = plan.functions.get_mut(&FuncId(1)).expect("f");
        f.ops[0].choice = OpChoice::HelperCall;
        // The witness IS present, so this reason is a lie.
        f.ops[0].reason =
            DecisionReason::MissingFact(describe_fact(&T1Fact::GcPin(vid(1))));
        f.ops[0].facts = Vec::new();
        f.ops[0].dropped = Vec::new();
        f.direct_ops = 0;
        f.helper_ops = 2;
        plan.plan_hash = crate::ir::summary::dps::compute_dps_hash(&plan);
        let input = DpsInput {
            functions: &functions,
            world_state: &world,
            summaries: &summaries,
        };
        assert_eq!(
            verify_dps_plan(&plan, &input, &policy),
            Err(DpsVerifyError::HelperCallUnjustified {
                func: "FuncId(1)".to_string(),
                inst: iid(0),
            })
        );
    }

    #[test]
    fn honest_helper_fallback_verifies() {
        // GcPin absent: the load must be a helper call naming GcPin.
        let mut facts = full_facts();
        facts.remove(&T1Fact::GcPin(vid(1)));
        let (functions, summaries) = input_with(facts);
        let world = world_state();
        let policy = DpsPolicy::default();
        let plan = plan_of(&functions, &summaries, &world, &policy);
        let input = DpsInput {
            functions: &functions,
            world_state: &world,
            summaries: &summaries,
        };
        assert_eq!(verify_dps_plan(&plan, &input, &policy), Ok(()));
        let f = plan.function(FuncId(1)).expect("f");
        match &f.ops[0].reason {
            DecisionReason::MissingFact(name) => {
                assert!(name.contains("GcPin"), "reason: {name}")
            }
            other => panic!("expected MissingFact, got {other:?}"),
        }
    }

    #[test]
    fn dropped_op_entry_is_rejected() {
        let (functions, summaries) = input_with(full_facts());
        let world = world_state();
        let policy = DpsPolicy::default();
        let mut plan = plan_of(&functions, &summaries, &world, &policy);
        let f = plan.functions.get_mut(&FuncId(1)).expect("f");
        f.ops.remove(0); // the load is no longer planned
        f.helper_ops = 0;
        plan.plan_hash = crate::ir::summary::dps::compute_dps_hash(&plan);
        let input = DpsInput {
            functions: &functions,
            world_state: &world,
            summaries: &summaries,
        };
        assert_eq!(
            verify_dps_plan(&plan, &input, &policy),
            Err(DpsVerifyError::OpCoverageGap {
                func: "FuncId(1)".to_string(),
                inst: iid(0),
            })
        );
    }

    #[test]
    fn native_function_calling_a_vm_callee_is_rejected() {
        let (mut functions, mut summaries) = input_with(full_facts());
        functions.get_mut(&FuncId(1)).expect("f").callees = vec![FuncId(2)];
        let mut ops2 = BTreeMap::new();
        ops2.insert(iid(0), PcOp::Const { val: PcConst::Int(1) });
        functions.insert(
            FuncId(2),
            DpsFunctionInput {
                func_id: FuncId(2),
                admitted: false,
                callees: vec![],
                facts: HashSet::new(),
                effects: HashMap::new(),
                ops: ops2,
            },
        );
        summaries.nodes.insert(FuncId(2), summary(FuncId(2), "f2", 4));
        summaries.edges.insert(FuncId(1), vec![FuncId(2)]);
        let world = world_state();
        let policy = DpsPolicy::default();
        let mut plan = plan_of(&functions, &summaries, &world, &policy);
        // Forge f1 as Native even though its callee fell back.
        let f1 = plan.functions.get_mut(&FuncId(1)).expect("f1");
        f1.choice = ExecutionChoice::Native;
        f1.reason = DecisionReason::FactsComplete;
        plan.plan_hash = crate::ir::summary::dps::compute_dps_hash(&plan);
        let input = DpsInput {
            functions: &functions,
            world_state: &world,
            summaries: &summaries,
        };
        assert_eq!(
            verify_dps_plan(&plan, &input, &policy),
            Err(DpsVerifyError::NativeUnjustified {
                func: "FuncId(1)".to_string(),
                detail: "callee FuncId(2) is not native".to_string(),
            })
        );
    }

    #[test]
    fn native_past_the_budget_is_rejected() {
        let (mut functions, summaries) = input_with(full_facts());
        functions.insert(
            FuncId(2),
            DpsFunctionInput {
                func_id: FuncId(2),
                admitted: true,
                callees: vec![],
                facts: full_facts(),
                effects: effects(),
                ops: {
                    let mut m = BTreeMap::new();
                    m.insert(iid(0), PcOp::TypedArrayLoad { arr: vid(1), idx: vid(2) });
                    m
                },
            },
        );
        let world = world_state();
        let policy = DpsPolicy {
            max_native_functions: Some(1),
            ..DpsPolicy::default()
        };
        let mut plan = plan_of(&functions, &summaries, &world, &policy);
        // Forge the second function as Native past the budget.
        let f2 = plan.functions.get_mut(&FuncId(2)).expect("f2");
        f2.choice = ExecutionChoice::Native;
        f2.reason = DecisionReason::FactsComplete;
        plan.plan_hash = crate::ir::summary::dps::compute_dps_hash(&plan);
        let input = DpsInput {
            functions: &functions,
            world_state: &world,
            summaries: &summaries,
        };
        assert_eq!(
            verify_dps_plan(&plan, &input, &policy),
            Err(DpsVerifyError::NativeUnjustified {
                func: "FuncId(2)".to_string(),
                detail: "native-function budget exhausted".to_string(),
            })
        );
    }

    #[test]
    fn vm_reason_that_names_no_failing_precondition_is_rejected() {
        let (functions, summaries) = input_with(full_facts());
        let world = world_state();
        let policy = DpsPolicy::default();
        let mut plan = plan_of(&functions, &summaries, &world, &policy);
        let f = plan.functions.get_mut(&FuncId(1)).expect("f");
        f.choice = ExecutionChoice::Vm;
        // Nothing actually fails, so this fallback is unexplained.
        f.reason = DecisionReason::NotAdmitted;
        plan.plan_hash = crate::ir::summary::dps::compute_dps_hash(&plan);
        let input = DpsInput {
            functions: &functions,
            world_state: &world,
            summaries: &summaries,
        };
        assert_eq!(
            verify_dps_plan(&plan, &input, &policy),
            Err(DpsVerifyError::VmReasonInconsistent {
                func: "FuncId(1)".to_string(),
                reason: "NotAdmitted".to_string(),
            })
        );
    }

    #[test]
    fn wrong_dependency_hashes_are_rejected() {
        let (functions, summaries) = input_with(full_facts());
        let world = world_state();
        let policy = DpsPolicy::default();
        let mut plan = plan_of(&functions, &summaries, &world, &policy);
        plan.functions
            .get_mut(&FuncId(1))
            .expect("f")
            .dep_hashes = vec![[9u8; 32]];
        plan.plan_hash = crate::ir::summary::dps::compute_dps_hash(&plan);
        let input = DpsInput {
            functions: &functions,
            world_state: &world,
            summaries: &summaries,
        };
        assert_eq!(
            verify_dps_plan(&plan, &input, &policy),
            Err(DpsVerifyError::DepHashMismatch {
                func: "FuncId(1)".to_string(),
            })
        );
    }

    #[test]
    fn plan_for_an_unknown_function_is_rejected() {
        let (functions, summaries) = input_with(full_facts());
        let world = world_state();
        let policy = DpsPolicy::default();
        let mut plan = plan_of(&functions, &summaries, &world, &policy);
        // Add a plan entry for a function the input does not contain.
        let ghost = plan
            .functions
            .get(&FuncId(1))
            .expect("f")
            .clone();
        let mut ghost = ghost;
        ghost.func_id = FuncId(77);
        plan.functions.insert(FuncId(77), ghost);
        plan.plan_hash = crate::ir::summary::dps::compute_dps_hash(&plan);
        let input = DpsInput {
            functions: &functions,
            world_state: &world,
            summaries: &summaries,
        };
        assert_eq!(
            verify_dps_plan(&plan, &input, &policy),
            Err(DpsVerifyError::FunctionSetMismatch {
                missing: Vec::new(),
                extra: vec!["FuncId(77)".to_string()],
            })
        );
    }

    #[test]
    fn manifest_entry_name_is_stable() {
        // The artifact manifest addresses the plan by this name (C3).
        assert_eq!(DPS_MANIFEST_ENTRY_NAME, "dps-plan-v1");
    }

    #[test]
    fn location_set_helper_is_usable() {
        let mut ls = LocationSet::pure();
        ls.insert(Location::Elements(vid(1)));
        assert_eq!(ls.len(), 1);
    }
}