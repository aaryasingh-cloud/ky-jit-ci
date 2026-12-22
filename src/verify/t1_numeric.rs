//! Independent replay of the approved T1 rewrite rules — finding F3.
//!
//! `opt::t1_pass` *proposes*; this module *disposes*. For every transform the
//! pass applied, the checker re-derives from the function itself:
//!
//! 1. **Rule match** — the instruction exists and its source op is one the
//!    approved rule covers (a `TypedArrayLoadToRaw` may only rewrite a
//!    `TypedArrayLoad`). A transform whose witnesses are all valid but whose
//!    *rule* does not match the op is rejected: a valid fact is not a valid
//!    rewrite (F3).
//! 2. **Witnesses on the real operands** — `NonNull`/exact-type/
//!    `StableBacking`/`GcPin` on the receiver, `ExactInteger` + a
//!    *non-negative* `IntRange` + a containing `InBounds` on the index, and
//!    `NoByteOffsetOverflow` for the scaled access. The checker looks the
//!    facts up for the operands the op actually has; it never trusts the
//!    transform's own declared list. `InBounds` is **half-open**
//!    (`ir::facts::grammar`: `value ∈ [lo, hi)`), so "containing" means the
//!    inclusive index interval sits *strictly below* the payload's exclusive
//!    end — an interval that reaches it is the `index >= length` trap.
//! 3. **Effect preservation** — the refined summary is a subset of the source
//!    summary on every field, and the raw access reads/writes only the
//!    receiver's elements. Adding an effect the source did not have, or
//!    keeping one the raw form cannot have, is a rejection.
//! 4. **Integer semantics** — an `IntArithUnbox` may only rewrite an
//!    integer-preserving op (`Add`/`Sub`/`Mul`/`CheckedAdd`/`CheckedMul`) and
//!    the *result* interval — recomputed here from the operand intervals,
//!    all four corners for multiplication — must fit in `i32`. Otherwise the
//!    unboxing silently wraps where JS is exact (or traps, for the checked
//!    ops).
//! 5. **Coverage** — every T1-eligible op in the function is either applied
//!    or routed to a helper call, and never both.
//!
//! Iteration is in block/instruction order (or in the pass report's
//! deterministic order), so the first violation reported is deterministic.

use crate::ir::pcssa::effects::{EffectSummary, Location, LocationSet};
use crate::ir::pcssa::ids::{InstId, ValueId};
use crate::ir::pcssa::ops::PcOp;
use crate::opt::t1_numeric::{T1Fact, T1Transform};
use crate::opt::t1_pass::T1PassReport;
use crate::verify::{
    alias, backing, escape, ranges, shapes, PcssaFunction,
};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;

/// A T1 rewrite the checker refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum T1VerifyError {
    /// The transform names an instruction that is not in the function.
    UnknownInst { inst: InstId },
    /// The source op is not the one the approved rule rewrites.
    UnapprovedRule { inst: InstId, expected: &'static str },
    /// A required witness is absent for the op's real operand.
    MissingFact { inst: InstId, fact: T1Fact },
    /// The index interval's low end is negative: the emitter traps on the
    /// *unsigned* `index >= length`, so this is never provably safe.
    NegativeIndex { inst: InstId, idx: ValueId, lo: i64 },
    /// The index interval is not contained in the proven-valid interval.
    /// The payload is half-open, so an interval whose upper end *reaches*
    /// the payload's exclusive end (`hi == bhi`) is the `index >= length`
    /// trap the emitter emits — not a proof.
    IndexNotInBounds { inst: InstId, idx: ValueId, range: (i64, i64), bounds: (u64, u64) },
    /// The scaled byte offset is not proven overflow-free.
    ByteOffsetOverflow { inst: InstId },
    /// The refined summary has an effect the source summary did not have.
    EffectAdded { inst: InstId, field: &'static str },
    /// The refined summary is not a subset of the source summary.
    EffectNotSubset { inst: InstId, field: &'static str },
    /// The source effect summary for the instruction is missing.
    MissingBeforeEffects { inst: InstId },
    /// A raw access does not read exactly the receiver's elements.
    ReadsNotElements { inst: InstId },
    /// A raw store does not write exactly the receiver's elements.
    WritesNotElements { inst: InstId },
    /// The "raw" op still carries an effect a raw op cannot have (throw,
    /// user code, re-entry, suspension, shared memory, host call).
    RawAccessRetainsEffect { inst: InstId, field: &'static str },
    /// The unboxed integer result interval does not fit in `i32`.
    IntResultOverflows { inst: InstId, result: (i64, i64) },
    /// The op is not integer-preserving (`Div`/`Mod`/`Neg`/…).
    NonIntegerPreservingOp { inst: InstId },
    /// A T1-eligible op is neither applied nor routed to a helper call.
    CoverageGap { inst: InstId },
    /// A T1-eligible op is both applied and routed to a helper call.
    DoubleHandled { inst: InstId },
}

impl fmt::Display for T1VerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            T1VerifyError::UnknownInst { inst } => {
                write!(f, "transform names unknown InstId({})", inst.0)
            }
            T1VerifyError::UnapprovedRule { inst, expected } => write!(
                f,
                "InstId({}) is not a {} — the approved rule does not cover it",
                inst.0, expected
            ),
            T1VerifyError::MissingFact { inst, fact } => {
                write!(f, "InstId({}) lacks witness {:?}", inst.0, fact)
            }
            T1VerifyError::NegativeIndex { inst, idx, lo } => write!(
                f,
                "InstId({}) index ValueId({}) has negative low end {}",
                inst.0, idx.0, lo
            ),
            T1VerifyError::IndexNotInBounds { inst, idx, range, bounds } => write!(
                f,
                "InstId({}) index ValueId({}) range [{}, {}] not inside proven [{}, {})",
                inst.0, idx.0, range.0, range.1, bounds.0, bounds.1
            ),
            T1VerifyError::ByteOffsetOverflow { inst } => {
                write!(f, "InstId({}) byte offset not proven overflow-free", inst.0)
            }
            T1VerifyError::EffectAdded { inst, field } => write!(
                f,
                "InstId({}) refinement ADDS effect `{}` the source did not have",
                inst.0, field
            ),
            T1VerifyError::EffectNotSubset { inst, field } => write!(
                f,
                "InstId({}) refined `{}` is not a subset of the source `{}`",
                inst.0, field, field
            ),
            T1VerifyError::MissingBeforeEffects { inst } => {
                write!(f, "InstId({}) has no source effect summary", inst.0)
            }
            T1VerifyError::ReadsNotElements { inst } => write!(
                f,
                "InstId({}) raw access does not read exactly the receiver's elements",
                inst.0
            ),
            T1VerifyError::WritesNotElements { inst } => write!(
                f,
                "InstId({}) raw store does not write exactly the receiver's elements",
                inst.0
            ),
            T1VerifyError::RawAccessRetainsEffect { inst, field } => write!(
                f,
                "InstId({}) is claimed raw but still carries `{}`",
                inst.0, field
            ),
            T1VerifyError::IntResultOverflows { inst, result } => write!(
                f,
                "InstId({}) unboxed integer result [{}, {}] does not fit in i32",
                inst.0, result.0, result.1
            ),
            T1VerifyError::NonIntegerPreservingOp { inst } => write!(
                f,
                "InstId({}) is not integer-preserving and cannot be unboxed to i32",
                inst.0
            ),
            T1VerifyError::CoverageGap { inst } => write!(
                f,
                "T1-eligible InstId({}) is neither applied nor routed to a helper call",
                inst.0
            ),
            T1VerifyError::DoubleHandled { inst } => {
                write!(f, "InstId({}) is both applied and helper-routed", inst.0)
            }
        }
    }
}

impl std::error::Error for T1VerifyError {}

/// Everything the checker needs, and nothing it should trust.
#[derive(Debug, Clone, Copy)]
pub struct T1VerifyCtx<'a> {
    pub func: &'a PcssaFunction,
    /// The fact set the pass worked with (produced + supplied + derived).
    pub facts: &'a HashSet<T1Fact>,
    /// Source (pre-transform) effect summaries.
    pub before: &'a HashMap<InstId, EffectSummary>,
    /// Declared bitwise ToInt32/ToUint32 sites: inst → its operand. The
    /// general `PcOp` vocabulary has no bitwise variant, so the lowering
    /// declares them; the checker still requires the `ExactInteger` witness
    /// on the declared operand.
    pub bitwise_operands: &'a BTreeMap<InstId, ValueId>,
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

/// Is `a` a subset of `b`? A top set contains everything.
fn locs_subset(a: &LocationSet, b: &LocationSet) -> bool {
    if a.is_top() {
        return b.is_top();
    }
    a.iter().all(|l| b.contains(l))
}

/// Does `set` hold exactly the single location `l`?
fn locs_exactly(set: &LocationSet, l: Location) -> bool {
    set.len() == 1 && set.contains(&l)
}

/// The `IntRange` fact for `v`, if any.
fn range_of(facts: &HashSet<T1Fact>, v: &ValueId) -> Option<(i64, i64)> {
    facts.iter().find_map(|f| match f {
        T1Fact::IntRange(x, lo, hi) if x == v => Some((*lo, *hi)),
        _ => None,
    })
}

/// The `InBounds` fact for `v`, if any.
fn bounds_of(facts: &HashSet<T1Fact>, v: &ValueId) -> Option<(u64, u64)> {
    facts.iter().find_map(|f| match f {
        T1Fact::InBounds(x, lo, hi) if x == v => Some((*lo, *hi)),
        _ => None,
    })
}

fn has(facts: &HashSet<T1Fact>, f: &T1Fact) -> bool {
    facts.contains(f)
}

/// The receiver's exact-type witness, in either spelling
/// (`ExactType` or the `TypedArrayKind` fact it is derived from).
fn has_exact_type(facts: &HashSet<T1Fact>, arr: &ValueId) -> bool {
    has(facts, &T1Fact::ExactType(*arr, "Float64Array"))
        || has(facts, &T1Fact::TypedArrayKind(*arr, "Float64Array"))
}

/// Re-derive the typed-memory witnesses for one access.
fn check_typed_memory_witnesses(
    inst: InstId,
    arr: &ValueId,
    idx: &ValueId,
    facts: &HashSet<T1Fact>,
) -> Result<(), T1VerifyError> {
    for f in [
        T1Fact::NonNull(*arr),
        T1Fact::StableBacking(*arr),
        T1Fact::GcPin(*arr),
        T1Fact::ExactInteger(*idx),
    ] {
        if !has(facts, &f) {
            return Err(T1VerifyError::MissingFact { inst, fact: f });
        }
    }
    if !has_exact_type(facts, arr) {
        return Err(T1VerifyError::MissingFact {
            inst,
            fact: T1Fact::ExactType(*arr, "Float64Array"),
        });
    }
    let (lo, hi) = range_of(facts, idx).ok_or(T1VerifyError::MissingFact {
        inst,
        fact: T1Fact::IntRange(*idx, i64::MIN, i64::MAX),
    })?;
    // Unsigned-trap semantics: a negative low end is never provably safe.
    if lo < 0 {
        return Err(T1VerifyError::NegativeIndex { inst, idx: *idx, lo });
    }
    let (blo, bhi) = bounds_of(facts, idx).ok_or(T1VerifyError::MissingFact {
        inst,
        fact: T1Fact::InBounds(*idx, 0, u64::MAX),
    })?;
    // The `InBounds` payload is half-open (`grammar.rs`: `value ∈ [lo, hi)`),
    // so the *inclusive* index interval must sit strictly below the payload's
    // exclusive end. Reading `bhi` as inclusive here would admit a forged
    // `InBounds(v, 0, len)` for an index interval that reaches `len` — the
    // `index >= length` trap the emitter emits. An empty interval on either
    // side proves nothing: `lo > hi` is a self-contradictory range and
    // `blo >= bhi` an empty payload.
    if lo > hi
        || blo >= bhi
        || u64::try_from(lo).map_or(true, |l| l < blo)
        || u64::try_from(hi).map_or(true, |h| h >= bhi)
    {
        return Err(T1VerifyError::IndexNotInBounds {
            inst,
            idx: *idx,
            range: (lo, hi),
            bounds: (blo, bhi),
        });
    }
    // The scaled access must be proven overflow-free (8-byte f64 elements).
    if !has(facts, &T1Fact::NoByteOffsetOverflow(*arr, *idx, 8)) {
        return Err(T1VerifyError::ByteOffsetOverflow { inst });
    }
    Ok(())
}

/// The refined summary must be a subset of the source summary: no field may
/// be gained, and the location sets may only shrink.
fn check_effect_refinement(
    inst: InstId,
    before: &EffectSummary,
    after: &EffectSummary,
) -> Result<(), T1VerifyError> {
    for (name, get) in EFFECT_FIELDS {
        if get(after) && !get(before) {
            return Err(T1VerifyError::EffectAdded { inst, field: name });
        }
    }
    if !locs_subset(&after.reads, &before.reads) {
        return Err(T1VerifyError::EffectNotSubset { inst, field: "reads" });
    }
    if !locs_subset(&after.writes, &before.writes) {
        return Err(T1VerifyError::EffectNotSubset { inst, field: "writes" });
    }
    Ok(())
}

/// A proof-gated T1 lowering produces a *pure* op: a raw memory access or a
/// scalar arithmetic op. If the refined summary still claims it can throw,
/// call user code, re-enter, suspend, touch shared memory or call the host,
/// the rewrite did not actually happen — the claim is rejected (F3: the
/// effect must be preserved, not merely the facts).
fn require_pure(inst: InstId, e: &EffectSummary) -> Result<(), T1VerifyError> {
    for (name, get) in EFFECT_FIELDS {
        if get(e) {
            return Err(T1VerifyError::RawAccessRetainsEffect { inst, field: name });
        }
    }
    Ok(())
}

/// The result interval of an integer-preserving binary op, or `None` when a
/// corner leaves `i64` (the interval is then not provable at all).
fn result_interval(op: &PcOp, a: (i64, i64), b: (i64, i64)) -> Option<(i64, i64)> {
    let (alo, ahi) = a;
    let (blo, bhi) = b;
    match op {
        PcOp::Add { .. } | PcOp::CheckedAdd { .. } => {
            Some((alo.checked_add(blo)?, ahi.checked_add(bhi)?))
        }
        PcOp::Sub { .. } => Some((alo.checked_sub(bhi)?, ahi.checked_sub(blo)?)),
        PcOp::Mul { .. } | PcOp::CheckedMul { .. } => {
            let corners = [
                alo.checked_mul(blo)?,
                alo.checked_mul(bhi)?,
                ahi.checked_mul(blo)?,
                ahi.checked_mul(bhi)?,
            ];
            let lo = *corners.iter().min()?;
            let hi = *corners.iter().max()?;
            Some((lo, hi))
        }
        _ => None,
    }
}

/// Is `op` one of the integer-preserving ops `IntArithUnbox` may rewrite?
fn is_integer_preserving(op: &PcOp) -> bool {
    matches!(
        op,
        PcOp::Add { .. }
            | PcOp::Sub { .. }
            | PcOp::Mul { .. }
            | PcOp::CheckedAdd { .. }
            | PcOp::CheckedMul { .. }
    )
}

/// Verify one applied transform against the function, the fact set, and the
/// before/after effect summaries.
pub fn verify_t1_transform(
    t: &T1Transform,
    ctx: &T1VerifyCtx,
    after: &HashMap<InstId, EffectSummary>,
) -> Result<(), T1VerifyError> {
    let inst = t.inst();
    // (1) Rule match: the instruction exists and carries the source op.
    let op = ctx
        .func
        .op(inst)
        .cloned()
        .ok_or(T1VerifyError::UnknownInst { inst })?;
    let before = ctx
        .before
        .get(&inst)
        .cloned()
        .ok_or(T1VerifyError::MissingBeforeEffects { inst })?;
    let after = after
        .get(&inst)
        .cloned()
        .ok_or(T1VerifyError::MissingBeforeEffects { inst })?;

    match t {
        T1Transform::TypedArrayLoadToRaw { buffer, index, .. } => {
            let (arr, idx) = match &op {
                PcOp::TypedArrayLoad { arr, idx } => (*arr, *idx),
                _ => {
                    return Err(T1VerifyError::UnapprovedRule {
                        inst,
                        expected: "TypedArrayLoad",
                    })
                }
            };
            if arr != *buffer || idx != *index {
                return Err(T1VerifyError::UnapprovedRule {
                    inst,
                    expected: "TypedArrayLoad on the transform's operands",
                });
            }
            check_typed_memory_witnesses(inst, &arr, &idx, ctx.facts)?;
            check_effect_refinement(inst, &before, &after)?;
            require_pure(inst, &after)?;
            if !locs_exactly(&after.reads, Location::Elements(arr)) {
                return Err(T1VerifyError::ReadsNotElements { inst });
            }
            if !after.writes.is_empty() {
                return Err(T1VerifyError::WritesNotElements { inst });
            }
        }
        T1Transform::TypedArrayStoreToRaw { buffer, index, value, .. } => {
            let (arr, idx, val) = match &op {
                PcOp::TypedArrayStore { arr, idx, val } => (*arr, *idx, *val),
                _ => {
                    return Err(T1VerifyError::UnapprovedRule {
                        inst,
                        expected: "TypedArrayStore",
                    })
                }
            };
            if arr != *buffer || idx != *index || val != *value {
                return Err(T1VerifyError::UnapprovedRule {
                    inst,
                    expected: "TypedArrayStore on the transform's operands",
                });
            }
            check_typed_memory_witnesses(inst, &arr, &idx, ctx.facts)?;
            check_effect_refinement(inst, &before, &after)?;
            require_pure(inst, &after)?;
            if !locs_exactly(&after.reads, Location::Elements(arr))
                || !locs_exactly(&after.writes, Location::Elements(arr))
            {
                return Err(T1VerifyError::WritesNotElements { inst });
            }
        }
        T1Transform::IntArithUnbox { .. } => {
            let (a, b) = match &op {
                PcOp::Add { a, b }
                | PcOp::Sub { a, b }
                | PcOp::Mul { a, b }
                | PcOp::CheckedAdd { a, b }
                | PcOp::CheckedMul { a, b } => (*a, *b),
                // Div/Mod/Neg and everything else: 1/2 == 0.5 in JS, so an
                // i32 unboxing is a different program.
                _ => return Err(T1VerifyError::NonIntegerPreservingOp { inst }),
            };
            for v in [a, b] {
                if !has(ctx.facts, &T1Fact::ExactInteger(v)) {
                    return Err(T1VerifyError::MissingFact {
                        inst,
                        fact: T1Fact::ExactInteger(v),
                    });
                }
            }
            let ra = range_of(ctx.facts, &a).ok_or(T1VerifyError::MissingFact {
                inst,
                fact: T1Fact::IntRange(a, i64::MIN, i64::MAX),
            })?;
            let rb = range_of(ctx.facts, &b).ok_or(T1VerifyError::MissingFact {
                inst,
                fact: T1Fact::IntRange(b, i64::MIN, i64::MAX),
            })?;
            let result = result_interval(&op, ra, rb).ok_or(T1VerifyError::MissingFact {
                inst,
                fact: T1Fact::IntRange(a, i64::MIN, i64::MAX),
            })?;
            // The unboxed arithmetic is i32: the *result* must fit, not just
            // the operands, or the unboxing silently wraps where JS is exact.
            if result.0 < i64::from(i32::MIN) || result.1 > i64::from(i32::MAX) {
                return Err(T1VerifyError::IntResultOverflows { inst, result });
            }
            check_effect_refinement(inst, &before, &after)?;
            require_pure(inst, &after)?;
            if !after.reads.is_empty() || !after.writes.is_empty() {
                return Err(T1VerifyError::EffectNotSubset { inst, field: "reads" });
            }
        }
        T1Transform::BitwiseToInt32 { .. } => {
            // No double rewrite: a bitwise site must not also be an op the
            // other approved rules cover.
            if is_integer_preserving(&op) || matches!(op, PcOp::TypedArrayLoad { .. } | PcOp::TypedArrayStore { .. }) {
                return Err(T1VerifyError::UnapprovedRule {
                    inst,
                    expected: "a declared bitwise site",
                });
            }
            let operand = ctx.bitwise_operands.get(&inst).copied().ok_or(
                T1VerifyError::UnapprovedRule {
                    inst,
                    expected: "a declared bitwise site",
                },
            )?;
            if !has(ctx.facts, &T1Fact::ExactInteger(operand)) {
                return Err(T1VerifyError::MissingFact {
                    inst,
                    fact: T1Fact::ExactInteger(operand),
                });
            }
            check_effect_refinement(inst, &before, &after)?;
            require_pure(inst, &after)?;
        }
        T1Transform::Float64ArrayScale { .. } => {
            // The loop-kernel variant is checked by its own rule set
            // (`check_float64array_scale_facts` + the loop-dependence
            // verifier); the pass driver does not emit it, so reaching it
            // here means an unapproved producer.
            return Err(T1VerifyError::UnapprovedRule {
                inst,
                expected: "a scalar T1 rule (the loop-kernel variant is not pass-emitted)",
            });
        }
    }
    Ok(())
}

/// Is `op` eligible for one of the scalar T1 rules? Mirrors
/// `opt::t1_pass::discover_t1_sites` (the checker must not trust the
/// producer's site list).
fn is_t1_eligible(op: &PcOp) -> bool {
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

/// Verify a whole pass report: every applied transform replays its rule, and
/// every eligible op is accounted for exactly once.
pub fn verify_t1_pass(report: &T1PassReport, ctx: &T1VerifyCtx) -> Result<(), T1VerifyError> {
    for t in &report.applied {
        verify_t1_transform(t, ctx, &report.effects_after)?;
    }

    let applied: BTreeSet<InstId> = report.applied.iter().map(|t| t.inst()).collect();
    let helper: BTreeSet<InstId> = report.helper_calls.iter().copied().collect();
    for inst in applied.intersection(&helper) {
        return Err(T1VerifyError::DoubleHandled { inst: *inst });
    }

    // Coverage: every eligible op (plus every declared bitwise site) is
    // either applied or helper-routed.
    let mut eligible: BTreeSet<InstId> = BTreeSet::new();
    for insts in ctx.func.blocks.values() {
        for &inst in insts {
            if let Some(op) = ctx.func.op(inst) {
                if is_t1_eligible(op) {
                    eligible.insert(inst);
                }
            }
        }
    }
    eligible.extend(ctx.bitwise_operands.keys().copied());
    for inst in eligible {
        if !applied.contains(&inst) && !helper.contains(&inst) {
            return Err(T1VerifyError::CoverageGap { inst });
        }
    }
    Ok(())
}

/// A violation found by the combined per-family check of one function.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum T1FunctionError {
    Numeric(T1VerifyError),
    Range(ranges::RangeError),
    Backing(backing::BackingError),
    Shape(shapes::ShapeError),
    Alias(alias::AliasError),
    Escape(escape::EscapeError),
}

impl fmt::Display for T1FunctionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            T1FunctionError::Numeric(e) => write!(f, "{e}"),
            T1FunctionError::Range(e) => write!(f, "{e}"),
            T1FunctionError::Backing(e) => write!(f, "{e}"),
            T1FunctionError::Shape(e) => write!(f, "{e}"),
            T1FunctionError::Alias(e) => write!(f, "{e}"),
            T1FunctionError::Escape(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for T1FunctionError {}

/// Run every per-family verifier over one function: the numeric/range rules,
/// the stable-backing rules, the shape rules, the alias rules and the escape
/// rules. `Ok(())` = the function satisfies all of them.
pub fn verify_t1_function(
    func: &PcssaFunction,
    facts: &HashSet<T1Fact>,
    effects: &HashMap<InstId, EffectSummary>,
) -> Result<(), T1FunctionError> {
    ranges::verify_ranges(func, facts).map_err(T1FunctionError::Range)?;
    backing::verify_stable_backing(func, facts).map_err(T1FunctionError::Backing)?;
    shapes::verify_shapes(func, facts).map_err(T1FunctionError::Shape)?;
    alias::verify_alias(func, effects).map_err(T1FunctionError::Alias)?;
    escape::verify_escape(func).map_err(T1FunctionError::Escape)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::pcssa::effects::LocationSet;
    use crate::verify::PcssaFunction;

    fn vid(n: u32) -> ValueId {
        ValueId(n)
    }
    fn iid(n: u32) -> InstId {
        InstId(n)
    }

    /// One block holding `TypedArrayLoad(arr=1, idx=2)` at InstId(0).
    fn func_with_ta_load() -> PcssaFunction {
        let mut f = PcssaFunction::new(crate::ir::pcssa::ids::BlockId(0));
        f.blocks.insert(crate::ir::pcssa::ids::BlockId(0), vec![iid(0)]);
        f.insts
            .insert(iid(0), PcOp::TypedArrayLoad { arr: vid(1), idx: vid(2) });
        f
    }

    fn full_facts() -> HashSet<T1Fact> {
        [
            T1Fact::NonNull(vid(1)),
            T1Fact::TypedArrayKind(vid(1), "Float64Array"),
            T1Fact::StableBacking(vid(1)),
            T1Fact::GcPin(vid(1)),
            T1Fact::ExactInteger(vid(2)),
            T1Fact::IntRange(vid(2), 0, 99),
            // Half-open payload: the inclusive index interval [0, 99] is
            // licensed by [0, 100). The old inclusive spelling (0, 99) let
            // index 99 through — the `index >= length` trap.
            T1Fact::InBounds(vid(2), 0, 100),
            T1Fact::NoByteOffsetOverflow(vid(1), vid(2), 8),
        ]
        .into_iter()
        .collect()
    }

    fn before_effects() -> HashMap<InstId, EffectSummary> {
        let mut e = EffectSummary::pure();
        e.may_throw = true;
        e.may_call_user_code = true;
        e.reads.insert(Location::Elements(vid(1)));
        let mut m = HashMap::new();
        m.insert(iid(0), e);
        m
    }

    fn after_effects() -> HashMap<InstId, EffectSummary> {
        let mut e = EffectSummary::pure();
        e.reads.insert(Location::Elements(vid(1)));
        let mut m = HashMap::new();
        m.insert(iid(0), e);
        m
    }

    fn ctx<'a>(
        func: &'a PcssaFunction,
        facts: &'a HashSet<T1Fact>,
        before: &'a HashMap<InstId, EffectSummary>,
        bitwise: &'a BTreeMap<InstId, ValueId>,
    ) -> T1VerifyCtx<'a> {
        T1VerifyCtx { func, facts, before, bitwise_operands: bitwise }
    }

    fn load_transform() -> T1Transform {
        T1Transform::TypedArrayLoadToRaw {
            inst: iid(0),
            buffer: vid(1),
            index: vid(2),
            facts: full_facts().into_iter().collect(),
        }
    }

    #[test]
    fn valid_raw_load_accepted() {
        let func = func_with_ta_load();
        let facts = full_facts();
        let before = before_effects();
        let after = after_effects();
        let bitwise = BTreeMap::new();
        let c = ctx(&func, &facts, &before, &bitwise);
        assert!(verify_t1_transform(&load_transform(), &c, &after).is_ok());
    }

    #[test]
    fn rule_mismatch_rejected_even_with_all_facts() {
        // F3: every witness is valid, but the rule does not match the op.
        let mut func = func_with_ta_load();
        func.insts
            .insert(iid(0), PcOp::TypedArrayStore { arr: vid(1), idx: vid(2), val: vid(3) });
        let facts = full_facts();
        let before = before_effects();
        let after = after_effects();
        let bitwise = BTreeMap::new();
        let c = ctx(&func, &facts, &before, &bitwise);
        assert!(matches!(
            verify_t1_transform(&load_transform(), &c, &after),
            Err(T1VerifyError::UnapprovedRule { .. })
        ));
    }

    #[test]
    fn operand_mismatch_rejected() {
        let func = func_with_ta_load();
        let facts = full_facts();
        let before = before_effects();
        let after = after_effects();
        let bitwise = BTreeMap::new();
        let c = ctx(&func, &facts, &before, &bitwise);
        // Claims to rewrite the load of a *different* index.
        let t = T1Transform::TypedArrayLoadToRaw {
            inst: iid(0),
            buffer: vid(1),
            index: vid(7),
            facts: full_facts().into_iter().collect(),
        };
        assert!(matches!(
            verify_t1_transform(&t, &c, &after),
            Err(T1VerifyError::UnapprovedRule { .. })
        ));
    }

    #[test]
    fn missing_gc_pin_rejected() {
        let func = func_with_ta_load();
        let mut facts = full_facts();
        facts.remove(&T1Fact::GcPin(vid(1)));
        let before = before_effects();
        let after = after_effects();
        let bitwise = BTreeMap::new();
        let c = ctx(&func, &facts, &before, &bitwise);
        assert!(matches!(
            verify_t1_transform(&load_transform(), &c, &after),
            Err(T1VerifyError::MissingFact { .. })
        ));
    }

    #[test]
    fn negative_index_low_end_rejected() {
        let func = func_with_ta_load();
        let mut facts = full_facts();
        facts.remove(&T1Fact::IntRange(vid(2), 0, 99));
        facts.insert(T1Fact::IntRange(vid(2), -5, 99));
        let before = before_effects();
        let after = after_effects();
        let bitwise = BTreeMap::new();
        let c = ctx(&func, &facts, &before, &bitwise);
        assert!(matches!(
            verify_t1_transform(&load_transform(), &c, &after),
            Err(T1VerifyError::NegativeIndex { lo: -5, .. })
        ));
    }

    #[test]
    fn index_outside_proven_bounds_rejected() {
        let func = func_with_ta_load();
        let mut facts = full_facts();
        facts.remove(&T1Fact::InBounds(vid(2), 0, 100));
        facts.insert(T1Fact::InBounds(vid(2), 0, 10));
        let before = before_effects();
        let after = after_effects();
        let bitwise = BTreeMap::new();
        let c = ctx(&func, &facts, &before, &bitwise);
        assert!(matches!(
            verify_t1_transform(&load_transform(), &c, &after),
            Err(T1VerifyError::IndexNotInBounds { .. })
        ));
    }

    /// The forged boundary claim: an index interval whose upper end *reaches*
    /// the payload's exclusive end. `InBounds(v, 0, 100)` claims
    /// `v ∈ [0, 100)`, so an interval that can name `100` is the
    /// `index >= length` trap — reading the payload `hi` as inclusive would
    /// let it through (F3: the checker must refuse on its own).
    #[test]
    fn index_reaching_the_exclusive_end_rejected() {
        let func = func_with_ta_load();
        let mut facts = full_facts();
        facts.remove(&T1Fact::IntRange(vid(2), 0, 99));
        facts.insert(T1Fact::IntRange(vid(2), 0, 100));
        let before = before_effects();
        let after = after_effects();
        let bitwise = BTreeMap::new();
        let c = ctx(&func, &facts, &before, &bitwise);
        assert!(matches!(
            verify_t1_transform(&load_transform(), &c, &after),
            Err(T1VerifyError::IndexNotInBounds {
                range: (0, 100),
                bounds: (0, 100),
                ..
            })
        ));
    }

    /// A single-point interval sitting exactly on the payload's exclusive
    /// end — the `v == len` forgery in its narrowest form.
    #[test]
    fn index_equal_to_the_exclusive_end_rejected() {
        let func = func_with_ta_load();
        let mut facts = full_facts();
        facts.remove(&T1Fact::IntRange(vid(2), 0, 99));
        facts.insert(T1Fact::IntRange(vid(2), 100, 100));
        let before = before_effects();
        let after = after_effects();
        let bitwise = BTreeMap::new();
        let c = ctx(&func, &facts, &before, &bitwise);
        assert!(matches!(
            verify_t1_transform(&load_transform(), &c, &after),
            Err(T1VerifyError::IndexNotInBounds { .. })
        ));
    }

    /// An empty payload (`blo == bhi`) proves nothing: the claim is vacuous,
    /// not a licence for the access.
    #[test]
    fn empty_in_bounds_payload_rejected() {
        let func = func_with_ta_load();
        let mut facts = full_facts();
        facts.remove(&T1Fact::InBounds(vid(2), 0, 100));
        facts.insert(T1Fact::InBounds(vid(2), 50, 50));
        let before = before_effects();
        let after = after_effects();
        let bitwise = BTreeMap::new();
        let c = ctx(&func, &facts, &before, &bitwise);
        assert!(matches!(
            verify_t1_transform(&load_transform(), &c, &after),
            Err(T1VerifyError::IndexNotInBounds { .. })
        ));
    }

    /// A self-contradictory index interval (`lo > hi`) proves nothing either.
    #[test]
    fn empty_index_interval_rejected() {
        let func = func_with_ta_load();
        let mut facts = full_facts();
        facts.remove(&T1Fact::IntRange(vid(2), 0, 99));
        facts.insert(T1Fact::IntRange(vid(2), 7, 3));
        let before = before_effects();
        let after = after_effects();
        let bitwise = BTreeMap::new();
        let c = ctx(&func, &facts, &before, &bitwise);
        assert!(matches!(
            verify_t1_transform(&load_transform(), &c, &after),
            Err(T1VerifyError::IndexNotInBounds { .. })
        ));
    }

    #[test]
    fn missing_byte_offset_witness_rejected() {
        let func = func_with_ta_load();
        let mut facts = full_facts();
        facts.remove(&T1Fact::NoByteOffsetOverflow(vid(1), vid(2), 8));
        let before = before_effects();
        let after = after_effects();
        let bitwise = BTreeMap::new();
        let c = ctx(&func, &facts, &before, &bitwise);
        assert!(matches!(
            verify_t1_transform(&load_transform(), &c, &after),
            Err(T1VerifyError::ByteOffsetOverflow { .. })
        ));
    }

    #[test]
    fn refinement_that_adds_an_effect_rejected() {
        let func = func_with_ta_load();
        let facts = full_facts();
        let before = before_effects();
        // The "raw" load claims to allocate: an effect the source did not have.
        let mut e = EffectSummary::pure();
        e.may_allocate = true;
        e.reads.insert(Location::Elements(vid(1)));
        let mut after = HashMap::new();
        after.insert(iid(0), e);
        let bitwise = BTreeMap::new();
        let c = ctx(&func, &facts, &before, &bitwise);
        assert!(matches!(
            verify_t1_transform(&load_transform(), &c, &after),
            Err(T1VerifyError::EffectAdded { field: "may_allocate", .. })
        ));
    }

    #[test]
    fn refinement_that_keeps_a_dropped_effect_rejected() {
        let func = func_with_ta_load();
        let facts = full_facts();
        let before = before_effects();
        // The "raw" load still may throw: the refinement did not happen.
        let mut e = EffectSummary::pure();
        e.may_throw = true;
        e.reads.insert(Location::Elements(vid(1)));
        let mut after = HashMap::new();
        after.insert(iid(0), e);
        let bitwise = BTreeMap::new();
        let c = ctx(&func, &facts, &before, &bitwise);
        // The refinement did not happen: a "raw" load that still may throw.
        assert!(matches!(
            verify_t1_transform(&load_transform(), &c, &after),
            Err(T1VerifyError::RawAccessRetainsEffect { field: "may_throw", .. })
        ));
    }

    #[test]
    fn raw_load_reading_the_wrong_location_rejected() {
        let func = func_with_ta_load();
        let facts = full_facts();
        // The generic load reads unknown locations, so `AllFields` IS a
        // subset — the refinement direction is fine; what is wrong is that a
        // raw access must read exactly the receiver's elements.
        let mut b = EffectSummary::pure();
        b.may_throw = true;
        b.reads = LocationSet::top();
        let mut before = HashMap::new();
        before.insert(iid(0), b);
        let mut e = EffectSummary::pure();
        // Reads the whole object, not just its elements.
        e.reads.insert(Location::AllFields(vid(1)));
        let mut after = HashMap::new();
        after.insert(iid(0), e);
        let bitwise = BTreeMap::new();
        let c = ctx(&func, &facts, &before, &bitwise);
        assert!(matches!(
            verify_t1_transform(&load_transform(), &c, &after),
            Err(T1VerifyError::ReadsNotElements { .. })
        ));
    }

    #[test]
    fn unboxing_division_rejected() {
        let mut func = PcssaFunction::new(crate::ir::pcssa::ids::BlockId(0));
        func.blocks.insert(crate::ir::pcssa::ids::BlockId(0), vec![iid(0)]);
        func.insts.insert(iid(0), PcOp::Div { a: vid(1), b: vid(2) });
        let facts: HashSet<T1Fact> = [
            T1Fact::ExactInteger(vid(1)),
            T1Fact::ExactInteger(vid(2)),
            T1Fact::IntRange(vid(1), 0, 10),
            T1Fact::IntRange(vid(2), 1, 10),
        ]
        .into_iter()
        .collect();
        let mut be = EffectSummary::pure();
        be.may_throw = true;
        let mut before = HashMap::new();
        before.insert(iid(0), be);
        let mut after = HashMap::new();
        after.insert(iid(0), EffectSummary::pure());
        let bitwise = BTreeMap::new();
        let c = ctx(&func, &facts, &before, &bitwise);
        let t = T1Transform::IntArithUnbox { inst: iid(0), facts: vec![] };
        assert!(matches!(
            verify_t1_transform(&t, &c, &after),
            Err(T1VerifyError::NonIntegerPreservingOp { .. })
        ));
    }

    #[test]
    fn unboxing_rejected_when_result_leaves_i32() {
        let mut func = PcssaFunction::new(crate::ir::pcssa::ids::BlockId(0));
        func.blocks.insert(crate::ir::pcssa::ids::BlockId(0), vec![iid(0)]);
        func.insts.insert(iid(0), PcOp::Add { a: vid(1), b: vid(2) });
        // Operands fit i32 individually; the sum does not.
        let facts: HashSet<T1Fact> = [
            T1Fact::ExactInteger(vid(1)),
            T1Fact::ExactInteger(vid(2)),
            T1Fact::IntRange(vid(1), 0, i64::from(i32::MAX)),
            T1Fact::IntRange(vid(2), 0, i64::from(i32::MAX)),
        ]
        .into_iter()
        .collect();
        let mut be = EffectSummary::pure();
        be.may_throw = true;
        let mut before = HashMap::new();
        before.insert(iid(0), be);
        let mut after = HashMap::new();
        after.insert(iid(0), EffectSummary::pure());
        let bitwise = BTreeMap::new();
        let c = ctx(&func, &facts, &before, &bitwise);
        let t = T1Transform::IntArithUnbox { inst: iid(0), facts: vec![] };
        assert!(matches!(
            verify_t1_transform(&t, &c, &after),
            Err(T1VerifyError::IntResultOverflows { .. })
        ));
    }

    #[test]
    fn unboxing_accepted_when_result_fits_i32() {
        let mut func = PcssaFunction::new(crate::ir::pcssa::ids::BlockId(0));
        func.blocks.insert(crate::ir::pcssa::ids::BlockId(0), vec![iid(0)]);
        func.insts.insert(iid(0), PcOp::Mul { a: vid(1), b: vid(2) });
        let facts: HashSet<T1Fact> = [
            T1Fact::ExactInteger(vid(1)),
            T1Fact::ExactInteger(vid(2)),
            T1Fact::IntRange(vid(1), 0, 1000),
            T1Fact::IntRange(vid(2), 0, 1000),
        ]
        .into_iter()
        .collect();
        let mut before_e = EffectSummary::pure();
        before_e.may_throw = true;
        let mut before = HashMap::new();
        before.insert(iid(0), before_e);
        let mut after = HashMap::new();
        after.insert(iid(0), EffectSummary::pure());
        let bitwise = BTreeMap::new();
        let c = ctx(&func, &facts, &before, &bitwise);
        let t = T1Transform::IntArithUnbox { inst: iid(0), facts: vec![] };
        assert!(verify_t1_transform(&t, &c, &after).is_ok());
    }

    #[test]
    fn bitwise_site_without_declaration_rejected() {
        let mut func = PcssaFunction::new(crate::ir::pcssa::ids::BlockId(0));
        func.blocks.insert(crate::ir::pcssa::ids::BlockId(0), vec![iid(4)]);
        func.insts.insert(iid(4), PcOp::Const { val: crate::ir::pcssa::ops::PcConst::Int(1) });
        let facts: HashSet<T1Fact> = [T1Fact::ExactInteger(vid(9))].into_iter().collect();
        let mut before = HashMap::new();
        before.insert(iid(4), EffectSummary::pure());
        let mut after = HashMap::new();
        after.insert(iid(4), EffectSummary::pure());
        let bitwise = BTreeMap::new(); // not declared
        let c = ctx(&func, &facts, &before, &bitwise);
        let t = T1Transform::BitwiseToInt32 { inst: iid(4), facts: vec![] };
        assert!(matches!(
            verify_t1_transform(&t, &c, &after),
            Err(T1VerifyError::UnapprovedRule { .. })
        ));
    }

    #[test]
    fn bitwise_site_needs_exact_integer_on_the_declared_operand() {
        let mut func = PcssaFunction::new(crate::ir::pcssa::ids::BlockId(0));
        func.blocks.insert(crate::ir::pcssa::ids::BlockId(0), vec![iid(4)]);
        func.insts.insert(iid(4), PcOp::Const { val: crate::ir::pcssa::ops::PcConst::Int(1) });
        // ExactInteger exists, but for a *different* value.
        let facts: HashSet<T1Fact> = [T1Fact::ExactInteger(vid(9))].into_iter().collect();
        let mut before = HashMap::new();
        before.insert(iid(4), EffectSummary::pure());
        let mut after = HashMap::new();
        after.insert(iid(4), EffectSummary::pure());
        let bitwise: BTreeMap<InstId, ValueId> = [(iid(4), vid(8))].into_iter().collect();
        let c = ctx(&func, &facts, &before, &bitwise);
        let t = T1Transform::BitwiseToInt32 { inst: iid(4), facts: vec![] };
        assert!(matches!(
            verify_t1_transform(&t, &c, &after),
            Err(T1VerifyError::MissingFact { .. })
        ));
    }

    #[test]
    fn coverage_gap_detected() {
        let func = func_with_ta_load();
        let facts = full_facts();
        let before = before_effects();
        let bitwise = BTreeMap::new();
        let c = ctx(&func, &facts, &before, &bitwise);
        // A report that neither applied nor helper-routed the eligible op.
        let report = T1PassReport::default();
        assert!(matches!(
            verify_t1_pass(&report, &c),
            Err(T1VerifyError::CoverageGap { .. })
        ));
    }

    #[test]
    fn double_handling_detected() {
        let func = func_with_ta_load();
        let facts = full_facts();
        let before = before_effects();
        let bitwise = BTreeMap::new();
        let c = ctx(&func, &facts, &before, &bitwise);
        let mut report = T1PassReport::default();
        report.applied.push(load_transform());
        report.helper_calls.push(iid(0));
        report.effects_after = after_effects();
        assert!(matches!(
            verify_t1_pass(&report, &c),
            Err(T1VerifyError::DoubleHandled { .. })
        ));
    }

    #[test]
    fn location_set_subset_helper_is_sound() {
        let mut a = LocationSet::pure();
        a.insert(Location::Elements(vid(1)));
        let mut b = LocationSet::pure();
        b.insert(Location::Elements(vid(1)));
        b.insert(Location::AllFields(vid(1)));
        assert!(locs_subset(&a, &b));
        assert!(!locs_subset(&b, &a));
        assert!(locs_subset(&LocationSet::top(), &LocationSet::top()));
        assert!(!locs_subset(&LocationSet::top(), &b));
        assert!(locs_subset(&a, &LocationSet::top()));
    }
}