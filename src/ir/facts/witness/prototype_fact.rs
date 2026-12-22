//! Witness checker for [`Fact::PrototypeFact`] — the value's prototype chain
//! is exactly `chain` (ordered shape IDs, root last; licenses C2
//! `GuardPrototypeIntact`).
//!
//! Independent re-derivation: the chain must be non-empty (an object always
//! has a prototype-chain root — an empty chain is malformed), and the
//! subject's defining op must provably produce an ordinary object. Scalar
//! constants are a direct contradiction; loads/calls/params/φ are not
//! witnessed (fail closed).

use super::{
    contradicted, def_op, malformed, not_witnessed, subject_defined, WitnessContext, WitnessError,
};
use crate::ir::facts::grammar::Fact;
use crate::ir::pcssa::ops::{PcConst, PcOp};

/// Independently witness `Fact::PrototypeFact(v, chain)`.
pub fn check_prototype_fact(fact: &Fact, ctx: &WitnessContext) -> Result<(), WitnessError> {
    let (v, chain) = match fact {
        Fact::PrototypeFact(v, chain) => (*v, chain),
        _ => return Err(malformed(fact, "expected Fact::PrototypeFact")),
    };
    if chain.is_empty() {
        return Err(malformed(fact, "empty prototype chain: every object has a chain root"));
    }
    if !subject_defined(ctx, v) {
        return Err(not_witnessed(fact));
    }
    match def_op(ctx, v) {
        Some(PcOp::Alloc { .. }) | Some(PcOp::AllocArray { .. }) => Ok(()),
        Some(PcOp::Const { val }) => Err(contradicted(
            fact,
            format!("constant {:?} is not an object", val),
        )),
        Some(op) if is_scalar_op(op) => {
            Err(contradicted(fact, "defining op produces a scalar, not an object"))
        }
        _ => Err(not_witnessed(fact)),
    }
}

fn is_scalar_op(op: &PcOp) -> bool {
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
    fn test_prototype_fact_witnessed() {
        let effects: HashMap<InstId, EffectSummary> = HashMap::new();
        let doms = DominatorTree::new();
        let f = func(
            &[(InstId(0), PcOp::Alloc { size: ValueId(9) })],
            &[(ValueId(1), InstId(0))],
        );
        let ctx = WitnessContext::new(&f, &effects, &doms);
        assert!(check_prototype_fact(
            &Fact::PrototypeFact(ValueId(1), vec![ShapeId(1), ShapeId(2)]),
            &ctx
        )
        .is_ok());
    }

    #[test]
    fn test_prototype_fact_rejected() {
        let effects: HashMap<InstId, EffectSummary> = HashMap::new();
        let doms = DominatorTree::new();
        let f = func(
            &[(InstId(0), PcOp::Alloc { size: ValueId(9) })],
            &[(ValueId(1), InstId(0))],
        );
        let ctx = WitnessContext::new(&f, &effects, &doms);
        // A load result may not be an object -> NotWitnessed.
        let f2 = func(
            &[(InstId(0), PcOp::Load { addr: ValueId(8), offset: 0 })],
            &[(ValueId(1), InstId(0))],
        );
        let ctx2 = WitnessContext::new(&f2, &effects, &doms);
        assert!(matches!(
            check_prototype_fact(&Fact::PrototypeFact(ValueId(1), vec![ShapeId(1)]), &ctx2),
            Err(WitnessError::NotWitnessed { .. })
        ));
        // An integer constant is provably not an object -> Contradicted.
        let f3 = func(
            &[(InstId(0), PcOp::Const { val: PcConst::Int(2) })],
            &[(ValueId(1), InstId(0))],
        );
        let ctx3 = WitnessContext::new(&f3, &effects, &doms);
        assert!(matches!(
            check_prototype_fact(&Fact::PrototypeFact(ValueId(1), vec![ShapeId(1)]), &ctx3),
            Err(WitnessError::Contradicted { .. })
        ));
        let _ = ctx;
    }

    #[test]
    fn test_malformed_fact_rejected() {
        let f = func(
            &[(InstId(0), PcOp::Alloc { size: ValueId(9) })],
            &[(ValueId(1), InstId(0))],
        );
        let effects: HashMap<InstId, EffectSummary> = HashMap::new();
        let doms = DominatorTree::new();
        let ctx = WitnessContext::new(&f, &effects, &doms);
        // Empty chain -> Malformed.
        assert!(matches!(
            check_prototype_fact(&Fact::PrototypeFact(ValueId(1), vec![]), &ctx),
            Err(WitnessError::Malformed { .. })
        ));
        // Wrong variant -> Malformed.
        assert!(matches!(
            check_prototype_fact(&Fact::ShapeFact(ValueId(1), ShapeId(1)), &ctx),
            Err(WitnessError::Malformed { .. })
        ));
    }
}
