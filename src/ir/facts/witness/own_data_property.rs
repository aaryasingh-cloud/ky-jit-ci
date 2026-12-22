//! Witness checker for [`Fact::OwnDataProperty`] — the value has an own data
//! property `key` with a known stable descriptor (licenses direct load/store
//! at the descriptor's offset, T2). Deleting an observable getter is NOT
//! licensed by this fact (finding F3).
//!
//! Independent re-derivation: the key must be a static key (a dynamic key
//! cannot pin a stable descriptor — malformed), and the subject's defining
//! op must provably produce an ordinary object. Scalar-producing ops are a
//! direct contradiction; loads/calls/params/φ are not witnessed (fail closed).

use super::{
    contradicted, def_op, malformed, not_witnessed, subject_defined, WitnessContext, WitnessError,
};
use crate::ir::facts::grammar::Fact;
use crate::ir::pcssa::effects::PropertyKey;
use crate::ir::pcssa::ops::{PcConst, PcOp};

/// Independently witness `Fact::OwnDataProperty(v, key)`.
pub fn check_own_data_property(fact: &Fact, ctx: &WitnessContext) -> Result<(), WitnessError> {
    let (v, key) = match fact {
        Fact::OwnDataProperty(v, key) => (*v, key),
        _ => return Err(malformed(fact, "expected Fact::OwnDataProperty")),
    };
    if matches!(key, PropertyKey::Dynamic) {
        return Err(malformed(
            fact,
            "a dynamic key cannot be witnessed as a stable own-property descriptor",
        ));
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
    use std::collections::HashMap;

    #[test]
    fn test_own_data_property_witnessed() {
        let effects: HashMap<InstId, EffectSummary> = HashMap::new();
        let doms = DominatorTree::new();
        let f = func(
            &[(InstId(0), PcOp::Alloc { size: ValueId(9) })],
            &[(ValueId(1), InstId(0))],
        );
        let ctx = WitnessContext::new(&f, &effects, &doms);
        assert!(check_own_data_property(
            &Fact::OwnDataProperty(ValueId(1), PropertyKey::Static(0)),
            &ctx
        )
        .is_ok());
    }

    #[test]
    fn test_own_data_property_rejected() {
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
            check_own_data_property(&Fact::OwnDataProperty(ValueId(1), PropertyKey::Static(0)), &ctx2),
            Err(WitnessError::NotWitnessed { .. })
        ));
        // A scalar constant is provably not an object -> Contradicted.
        let f3 = func(
            &[(InstId(0), PcOp::Const { val: PcConst::Bool(true) })],
            &[(ValueId(1), InstId(0))],
        );
        let ctx3 = WitnessContext::new(&f3, &effects, &doms);
        assert!(matches!(
            check_own_data_property(&Fact::OwnDataProperty(ValueId(1), PropertyKey::Static(0)), &ctx3),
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
        // A dynamic key cannot pin a stable descriptor -> Malformed.
        assert!(matches!(
            check_own_data_property(&Fact::OwnDataProperty(ValueId(1), PropertyKey::Dynamic), &ctx),
            Err(WitnessError::Malformed { .. })
        ));
        // Wrong variant -> Malformed.
        assert!(matches!(
            check_own_data_property(&Fact::ShapeFact(ValueId(1), crate::ssa::braun::ShapeId(1)), &ctx),
            Err(WitnessError::Malformed { .. })
        ));
    }
}
