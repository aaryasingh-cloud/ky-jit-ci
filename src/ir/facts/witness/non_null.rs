//! Witness checker for [`Fact::NonNull`] — the value is neither `null` nor
//! `undefined` (licenses C2 recipe `GuardNotNull`).
//!
//! Independent re-derivation: the subject's defining op must *provably*
//! produce a non-nullable value (an allocation, a non-null constant, or a
//! numeric/boolean-producing op). A `null`/`undefined` constant is a direct
//! contradiction; loads, calls, params and φ-nodes may yield `null` and are
//! not witnessed (fail closed).

use super::{
    contradicted, def_op, malformed, not_witnessed, subject_defined, WitnessContext, WitnessError,
};
use crate::ir::facts::grammar::Fact;
use crate::ir::pcssa::ops::{PcConst, PcOp};

/// Does `op` provably produce a value that is neither `null` nor `undefined`?
fn provably_non_null(op: &PcOp) -> bool {
    match op {
        PcOp::Alloc { .. }
        | PcOp::AllocArray { .. }
        | PcOp::Add { .. }
        | PcOp::Sub { .. }
        | PcOp::Mul { .. }
        | PcOp::Div { .. }
        | PcOp::Mod { .. }
        | PcOp::Neg { .. }
        | PcOp::CheckedAdd { .. }
        | PcOp::CheckedMul { .. }
        | PcOp::Eq { .. }
        | PcOp::Ne { .. }
        | PcOp::Lt { .. }
        | PcOp::Le { .. }
        | PcOp::Gt { .. }
        | PcOp::Ge { .. }
        | PcOp::ArrayLength { .. } => true,
        PcOp::Const { val } => !matches!(val, PcConst::Null | PcConst::Undefined),
        _ => false,
    }
}

/// Independently witness `Fact::NonNull(v)`.
pub fn check_non_null(fact: &Fact, ctx: &WitnessContext) -> Result<(), WitnessError> {
    let v = match fact {
        Fact::NonNull(v) => *v,
        _ => return Err(malformed(fact, "expected Fact::NonNull")),
    };
    if !subject_defined(ctx, v) {
        return Err(not_witnessed(fact));
    }
    match def_op(ctx, v) {
        Some(PcOp::Const { val: PcConst::Null }) => {
            Err(contradicted(fact, "defining constant is null"))
        }
        Some(PcOp::Const { val: PcConst::Undefined }) => {
            Err(contradicted(fact, "defining constant is undefined"))
        }
        Some(op) if provably_non_null(op) => Ok(()),
        // Loads, calls, params, φ-nodes may yield null/undefined: fail closed.
        _ => Err(not_witnessed(fact)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::facts::validity::DominatorTree;
    use crate::ir::facts::witness::fixtures::func;
    use crate::ir::pcssa::effects::EffectSummary;
    use crate::ir::pcssa::ids::{InstId, ValueId};
    use std::collections::HashMap;

    #[test]
    fn test_non_null_witnessed() {
        let effects: HashMap<InstId, EffectSummary> = HashMap::new();
        let doms = DominatorTree::new();
        // An allocation is provably non-null.
        let f = func(
            &[(InstId(0), PcOp::Alloc { size: ValueId(9) })],
            &[(ValueId(1), InstId(0))],
        );
        let ctx = WitnessContext::new(&f, &effects, &doms);
        assert!(check_non_null(&Fact::NonNull(ValueId(1)), &ctx).is_ok());
        // A non-null constant is witnessed too.
        let f2 = func(
            &[(InstId(0), PcOp::Const { val: PcConst::Int(7) })],
            &[(ValueId(1), InstId(0))],
        );
        let ctx2 = WitnessContext::new(&f2, &effects, &doms);
        assert!(check_non_null(&Fact::NonNull(ValueId(1)), &ctx2).is_ok());
    }

    #[test]
    fn test_non_null_rejected_when_may_be_null() {
        let effects: HashMap<InstId, EffectSummary> = HashMap::new();
        let doms = DominatorTree::new();
        // A load result may be null/undefined -> NotWitnessed.
        let f = func(
            &[(InstId(0), PcOp::Load { addr: ValueId(8), offset: 0 })],
            &[(ValueId(1), InstId(0))],
        );
        let ctx = WitnessContext::new(&f, &effects, &doms);
        assert!(matches!(
            check_non_null(&Fact::NonNull(ValueId(1)), &ctx),
            Err(WitnessError::NotWitnessed { .. })
        ));
        // A null constant is a direct contradiction.
        let f2 = func(
            &[(InstId(0), PcOp::Const { val: PcConst::Null })],
            &[(ValueId(1), InstId(0))],
        );
        let ctx2 = WitnessContext::new(&f2, &effects, &doms);
        assert!(matches!(
            check_non_null(&Fact::NonNull(ValueId(1)), &ctx2),
            Err(WitnessError::Contradicted { .. })
        ));
    }

    #[test]
    fn test_malformed_fact_rejected() {
        let f = func(&[], &[]);
        let effects: HashMap<InstId, EffectSummary> = HashMap::new();
        let doms = DominatorTree::new();
        let ctx = WitnessContext::new(&f, &effects, &doms);
        // Wrong variant for this family checker -> Malformed.
        assert!(matches!(
            check_non_null(&Fact::ExactInteger(ValueId(1)), &ctx),
            Err(WitnessError::Malformed { .. })
        ));
        // Undefined subject -> NotWitnessed (fail closed).
        assert!(matches!(
            check_non_null(&Fact::NonNull(ValueId(99)), &ctx),
            Err(WitnessError::NotWitnessed { .. })
        ));
    }
}
