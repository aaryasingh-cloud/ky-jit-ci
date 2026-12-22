//! Witness checkers — per-family independent verification of proof facts
//! (BASELINE Phase 4.2, FINAL.md §6.1 "witness checkers"; finding F3).
//!
//! The validity checker (`super::validity`) validates that a fact is
//! well-formed and correctly positioned; the witness checkers here go one
//! step further and **independently re-derive each fact family from the IR
//! itself** (`PcssaFunction` + effect summaries + dominator tree) instead of
//! trusting the producer. Producer claims are never trusted (A8.4): a fact is
//! accepted only when the checker can witness it, rejected as
//! [`WitnessError::Contradicted`] when the IR disproves it, and rejected as
//! [`WitnessError::Malformed`] when the payload itself is ill-formed (wrong
//! variant for the family, empty range, non-power-of-two alignment,
//! self-alias, empty prototype chain, ...).
//!
//! Every checker fails closed: an unknown definition, a missing effect
//! summary, or an unmodeled op yields `NotWitnessed`, never `Ok`. Iteration
//! is over `BTreeMap`s / block order, so every result is deterministic.

pub mod aligned;
pub mod call_target;
pub mod exact_integer;
pub mod fp_reassoc;
pub mod identity_preserved;
pub mod in_bounds;
pub mod int_range;
pub mod memory_dependence_free;
pub mod no_alias;
pub mod no_capture;
pub mod no_escape;
pub mod non_null;
pub mod own_data_property;
pub mod prototype_fact;
pub mod shape_fact;
pub mod stable_backing;
pub mod value_type;

pub use aligned::check_aligned;
pub use call_target::check_call_target;
pub use exact_integer::check_exact_integer;
pub use fp_reassoc::check_fp_reassoc;
pub use identity_preserved::check_identity_preserved;
pub use in_bounds::check_in_bounds;
pub use int_range::check_int_range;
pub use memory_dependence_free::check_memory_dependence_free;
pub use no_alias::check_no_alias;
pub use no_capture::check_no_capture;
pub use no_escape::check_no_escape;
pub use non_null::check_non_null;
pub use own_data_property::check_own_data_property;
pub use prototype_fact::check_prototype_fact;
pub use shape_fact::check_shape_fact;
pub use stable_backing::check_stable_backing;
pub use value_type::check_value_type;

use crate::ir::facts::grammar::Fact;
use crate::ir::facts::validity::DominatorTree;
use crate::ir::pcssa::effects::{AtomicOrdering, EffectSummary, LocationSet};
use crate::ir::pcssa::ids::{InstId, ValueId};
use crate::ir::pcssa::ops::PcOp;
use crate::verify::PcssaFunction;
use std::collections::HashMap;
use std::fmt;

/// Why a fact failed its witness check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WitnessError {
    /// The IR does not contain enough information to witness the fact
    /// (fail closed: unknown definition, missing effect summary, unmodeled
    /// op, possible null/alias/escape).
    NotWitnessed { fact: Fact },
    /// The IR actively disproves the fact (e.g. a constant outside the
    /// claimed range, an escape edge, a re-entering call before a call site).
    Contradicted { fact: Fact, by: String },
    /// The fact payload itself is ill-formed (wrong variant for the family
    /// checker, empty range, non-power-of-two alignment, self-alias, ...).
    Malformed { fact: Fact, reason: String },
}

impl fmt::Display for WitnessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            WitnessError::NotWitnessed { fact } => {
                write!(f, "fact {:?} is not witnessed by the IR", fact)
            }
            WitnessError::Contradicted { fact, by } => {
                write!(f, "fact {:?} is contradicted by the IR: {}", fact, by)
            }
            WitnessError::Malformed { fact, reason } => {
                write!(f, "malformed fact {:?}: {}", fact, reason)
            }
        }
    }
}

impl std::error::Error for WitnessError {}

/// A per-family independent checker (BASELINE Phase 4.2).
pub trait WitnessChecker {
    fn check(&self, fact: &Fact, ctx: &WitnessContext) -> Result<(), WitnessError>;
}

/// Read-only context the witness checkers re-derive facts from.
pub struct WitnessContext<'a> {
    /// The PC-SSA function under verification.
    pub func: &'a PcssaFunction,
    /// Per-instruction effect summaries (a missing entry is the top effect —
    /// fail closed).
    pub effects: &'a HashMap<InstId, EffectSummary>,
    /// Dominator tree over the function's blocks.
    pub dominators: &'a DominatorTree,
}

impl<'a> WitnessContext<'a> {
    pub fn new(
        func: &'a PcssaFunction,
        effects: &'a HashMap<InstId, EffectSummary>,
        dominators: &'a DominatorTree,
    ) -> Self {
        Self {
            func,
            effects,
            dominators,
        }
    }
}

// ---- shared helpers (all fail closed) ----

/// Is `v` a registered value of the function?
pub(crate) fn subject_defined(ctx: &WitnessContext, v: ValueId) -> bool {
    ctx.func.value_defs.contains_key(&v)
}

/// The defining instruction of `v`, if it is an instruction result.
pub(crate) fn def_inst(ctx: &WitnessContext, v: ValueId) -> Option<InstId> {
    ctx.func.value_defs.get(&v).and_then(|d| d.as_instruction())
}

/// The defining op of `v`, if it is an instruction result with a known op.
pub(crate) fn def_op<'a>(ctx: &'a WitnessContext, v: ValueId) -> Option<&'a PcOp> {
    def_inst(ctx, v).and_then(|i| ctx.func.op(i))
}

/// Conservative "no effect information" summary — fail closed (mirrors
/// `validity::unknown_effect`).
pub(crate) fn unknown_effect() -> EffectSummary {
    let mut e = EffectSummary::pure();
    e.reads = LocationSet::top();
    e.writes = LocationSet::top();
    e.may_call_user_code = true;
    e.may_call_host = true;
    e.may_reenter = true;
    e.may_throw = true;
    e.may_allocate = true;
    e.may_safepoint = true;
    e.may_suspend = true;
    e.may_access_shared_memory = true;
    e.atomic_ordering = Some(AtomicOrdering::SeqCst);
    e
}

/// Effect summary at `inst`; a missing entry is the top effect (fail closed).
pub(crate) fn effect_at(ctx: &WitnessContext, inst: InstId) -> EffectSummary {
    ctx.effects.get(&inst).cloned().unwrap_or_else(unknown_effect)
}

pub(crate) fn malformed(fact: &Fact, reason: impl Into<String>) -> WitnessError {
    WitnessError::Malformed {
        fact: fact.clone(),
        reason: reason.into(),
    }
}

pub(crate) fn not_witnessed(fact: &Fact) -> WitnessError {
    WitnessError::NotWitnessed { fact: fact.clone() }
}

pub(crate) fn contradicted(fact: &Fact, by: impl Into<String>) -> WitnessError {
    WitnessError::Contradicted {
        fact: fact.clone(),
        by: by.into(),
    }
}

/// Dispatch one fact to its family witness checker (one arm per grammar
/// variant — all 17 families covered).
pub fn check_fact(fact: &Fact, ctx: &WitnessContext) -> Result<(), WitnessError> {
    match fact {
        Fact::NonNull(_) => check_non_null(fact, ctx),
        Fact::ValueType(..) => check_value_type(fact, ctx),
        Fact::ExactInteger(_) => check_exact_integer(fact, ctx),
        Fact::IntRange(..) => check_int_range(fact, ctx),
        Fact::ShapeFact(..) => check_shape_fact(fact, ctx),
        Fact::OwnDataProperty(..) => check_own_data_property(fact, ctx),
        Fact::PrototypeFact(..) => check_prototype_fact(fact, ctx),
        Fact::InBounds(..) => check_in_bounds(fact, ctx),
        Fact::StableBacking(_) => check_stable_backing(fact, ctx),
        Fact::NoAlias(..) => check_no_alias(fact, ctx),
        Fact::NoEscape(_) => check_no_escape(fact, ctx),
        Fact::NoCapture(_) => check_no_capture(fact, ctx),
        Fact::IdentityPreserved(_) => check_identity_preserved(fact, ctx),
        Fact::MemoryDependenceFree(_) => check_memory_dependence_free(fact, ctx),
        Fact::CallTarget(..) => check_call_target(fact, ctx),
        Fact::Aligned(..) => check_aligned(fact, ctx),
        Fact::FPReassoc(_) => check_fp_reassoc(fact, ctx),
    }
}

/// The default witness checker: dispatches on the fact's family.
pub struct Witness;

impl WitnessChecker for Witness {
    fn check(&self, fact: &Fact, ctx: &WitnessContext) -> Result<(), WitnessError> {
        check_fact(fact, ctx)
    }
}

/// Shared test fixtures for the per-family checker tests.
#[cfg(test)]
pub(crate) mod fixtures {
    use crate::ir::pcssa::block::Terminator;
    use crate::ir::pcssa::ids::{BlockId, InstId, ValueId};
    use crate::ir::pcssa::ops::PcOp;
    use crate::ir::pcssa::value::ValueDefinition;
    use crate::verify::PcssaFunction;

    /// Build a one-block function from `(inst, op)` pairs; `defs` registers
    /// each result value's defining instruction (CORRECTION-C registry).
    pub fn func(insts: &[(InstId, PcOp)], defs: &[(ValueId, InstId)]) -> PcssaFunction {
        let mut f = PcssaFunction::new(BlockId(0));
        f.blocks
            .insert(BlockId(0), insts.iter().map(|(i, _)| *i).collect());
        for (i, op) in insts {
            f.insts.insert(*i, op.clone());
        }
        f.terminators
            .insert(BlockId(0), Terminator::Return { value: None });
        for (v, i) in defs {
            f.value_defs.insert(*v, ValueDefinition::Instruction(*i));
        }
        f
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::pcssa::effects::PropertyKey;
    use crate::ir::pcssa::ops::PcConst;
    use crate::ir::types::{ElemKind, Type};
    use crate::ssa::braun::ShapeId;

    fn all_facts() -> Vec<Fact> {
        vec![
            Fact::NonNull(ValueId(1)),
            Fact::ValueType(ValueId(2), Type::ArrayObject(ElemKind::PackedDouble)),
            Fact::ExactInteger(ValueId(3)),
            Fact::IntRange(ValueId(4), 0, 100),
            Fact::ShapeFact(ValueId(5), ShapeId(7)),
            Fact::OwnDataProperty(ValueId(6), PropertyKey::Static(0)),
            Fact::PrototypeFact(ValueId(8), vec![ShapeId(1), ShapeId(2)]),
            Fact::InBounds(ValueId(9), 0, 64),
            Fact::StableBacking(ValueId(10)),
            Fact::NoAlias(ValueId(11), ValueId(12)),
            Fact::NoEscape(ValueId(13)),
            Fact::NoCapture(ValueId(14)),
            Fact::IdentityPreserved(ValueId(15)),
            Fact::MemoryDependenceFree(InstId(16)),
            Fact::CallTarget(ValueId(17), crate::ir::facts::grammar::FuncId(3)),
            Fact::Aligned(ValueId(18), 8),
            Fact::FPReassoc(InstId(19)),
        ]
    }

    #[test]
    fn test_dispatch_covers_all_17_families() {
        let f = fixtures::func(
            &[(InstId(0), PcOp::Const { val: PcConst::Int(5) })],
            &[(ValueId(1), InstId(0))],
        );
        let effects: HashMap<InstId, EffectSummary> = HashMap::new();
        let doms = DominatorTree::new();
        let ctx = WitnessContext::new(&f, &effects, &doms);
        // Every grammar variant routes to its family checker without panic.
        for fact in all_facts() {
            let _ = check_fact(&fact, &ctx);
        }
        assert_eq!(all_facts().len(), 17);
        // A malformed payload is rejected through the dispatcher.
        let bad = Fact::IntRange(ValueId(1), 10, 5);
        assert!(matches!(
            check_fact(&bad, &ctx),
            Err(WitnessError::Malformed { .. })
        ));
        // A witnessed fact passes through the dispatcher.
        let good = Fact::ExactInteger(ValueId(1));
        assert!(check_fact(&good, &ctx).is_ok());
        // The WitnessChecker trait dispatches identically.
        let w = Witness;
        assert!(w.check(&good, &ctx).is_ok());
        assert!(matches!(
            w.check(&bad, &ctx),
            Err(WitnessError::Malformed { .. })
        ));
    }

    #[test]
    fn test_witness_error_display() {
        let f = Fact::Aligned(ValueId(1), 3);
        let e = WitnessError::Malformed {
            fact: f.clone(),
            reason: "not a power of two".to_string(),
        };
        assert!(format!("{}", e).contains("malformed"));
        let e2 = WitnessError::NotWitnessed { fact: f.clone() };
        assert!(format!("{}", e2).contains("not witnessed"));
        let e3 = WitnessError::Contradicted {
            fact: f,
            by: "gc may move the object".to_string(),
        };
        assert!(format!("{}", e3).contains("contradicted"));
        // WitnessError is a std Error.
        let _: &dyn std::error::Error = &e3;
    }
}
