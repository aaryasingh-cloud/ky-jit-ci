//! Witness checker for [`Fact::ShapeFact`] — the value is an ordinary object
//! with exactly shape `shape` (licenses direct-offset access after a C2
//! `GuardShape`; T2).
//!
//! Independent re-derivation: the subject's defining op must provably produce
//! an ordinary object (an allocation). Scalar-producing ops are a direct
//! contradiction; loads/calls/params/φ are not witnessed (fail closed). The
//! exact shape ID itself comes from the producer's shape table and is
//! confirmed by the C2 guard at runtime — the witness confirms object-ness.

use super::{
    contradicted, def_op, malformed, not_witnessed, subject_defined, WitnessContext, WitnessError,
};
use crate::ir::facts::grammar::Fact;
use crate::ir::pcssa::ops::{PcConst, PcOp};

/// Does `op` provably produce an ordinary object?
fn provably_object(op: &PcOp) -> bool {
    matches!(op, PcOp::Alloc { .. } | PcOp::AllocArray { .. })
}

/// Does `op` provably produce a non-object scalar?
fn provably_scalar(op: &PcOp) -> bool {
    match op {
        PcOp::Const { val } => !matches!(val, PcConst::Null | PcConst::Undefined),
        PcOp::Add { .. }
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
        _ => false,
    }
}

/// Independently witness `Fact::ShapeFact(v, shape)`.
pub fn check_shape_fact(fact: &Fact, ctx: &WitnessContext) -> Result<(), WitnessError> {
    let v = match fact {
        Fact::ShapeFact(v, _) => *v,
        _ => return Err(malformed(fact, "expected Fact::ShapeFact")),
    };
    if !subject_defined(ctx, v) {
        return Err(not_witnessed(fact));
    }
    match def_op(ctx, v) {
        Some(op) if provably_object(op) => Ok(()),
        Some(op) if provably_scalar(op) => {
            Err(contradicted(fact, "defining op produces a scalar, not an object"))
        }
        // Loads/calls/params/φ may or may not be objects: fail closed.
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
    use crate::ssa::braun::ShapeId;
    use std::collections::HashMap;

    #[test]
    fn test_shape_fact_witnessed() {
        let effects: HashMap<InstId, EffectSummary> = HashMap::new();
        let doms = DominatorTree::new();
        let f = func(
            &[(InstId(0), PcOp::Alloc { size: ValueId(9) })],
            &[(ValueId(1), InstId(0))],
        );
        let ctx = WitnessContext::new(&f, &effects, &doms);
        assert!(check_shape_fact(&Fact::ShapeFact(ValueId(1), ShapeId(7)), &ctx).is_ok());
    }

    #[test]
    fn test_shape_fact_rejected() {
        let effects: HashMap<InstId, EffectSummary> = HashMap::new();
        let doms = DominatorTree::new();
        // A load result may not be an object -> NotWitnessed.
        let f = func(
            &[(InstId(0), PcOp::Load { addr: ValueId(8), offset: 0 })],
            &[(ValueId(1), InstId(0))],
        );
        let ctx = WitnessContext::new(&f, &effects, &doms);
        assert!(matches!(
            check_shape_fact(&Fact::ShapeFact(ValueId(1), ShapeId(7)), &ctx),
            Err(WitnessError::NotWitnessed { .. })
        ));
        // An integer constant is provably not an object -> Contradicted.
        let f2 = func(
            &[(InstId(0), PcOp::Const { val: PcConst::Int(1) })],
            &[(ValueId(1), InstId(0))],
        );
        let ctx2 = WitnessContext::new(&f2, &effects, &doms);
        assert!(matches!(
            check_shape_fact(&Fact::ShapeFact(ValueId(1), ShapeId(7)), &ctx2),
            Err(WitnessError::Contradicted { .. })
        ));
    }

    #[test]
    fn test_malformed_fact_rejected() {
        let f = func(&[], &[]);
        let effects: HashMap<InstId, EffectSummary> = HashMap::new();
        let doms = DominatorTree::new();
        let ctx = WitnessContext::new(&f, &effects, &doms);
        assert!(matches!(
            check_shape_fact(&Fact::NonNull(ValueId(1)), &ctx),
            Err(WitnessError::Malformed { .. })
        ));
        assert!(matches!(
            check_shape_fact(&Fact::ShapeFact(ValueId(99), ShapeId(1)), &ctx),
            Err(WitnessError::NotWitnessed { .. })
        ));
    }
}
