//! Witness checker for [`Fact::ExactInteger`] — the value is an exact
//! integer, so ToInt32/ToUint32/bitwise semantics apply verbatim (T1).
//!
//! Independent re-derivation: the defining op must provably produce an exact
//! integer (an integer constant, an integral float constant, or a length).
//! A non-integral float or a non-numeric constant is a direct contradiction;
//! loads/calls/params/φ-nodes are not witnessed (fail closed).

use super::{
    contradicted, def_op, malformed, not_witnessed, subject_defined, WitnessContext, WitnessError,
};
use crate::ir::facts::grammar::Fact;
use crate::ir::pcssa::ops::{PcConst, PcOp};

/// Is this float constant an exact integer value (finite, integral, in i64 range)?
fn integral_float(f: f64) -> bool {
    f.is_finite() && f.fract() == 0.0 && f >= i64::MIN as f64 && f <= i64::MAX as f64
}

/// Independently witness `Fact::ExactInteger(v)`.
pub fn check_exact_integer(fact: &Fact, ctx: &WitnessContext) -> Result<(), WitnessError> {
    let v = match fact {
        Fact::ExactInteger(v) => *v,
        _ => return Err(malformed(fact, "expected Fact::ExactInteger")),
    };
    if !subject_defined(ctx, v) {
        return Err(not_witnessed(fact));
    }
    match def_op(ctx, v) {
        Some(PcOp::Const { val: PcConst::Int(_) }) => Ok(()),
        Some(PcOp::Const { val: PcConst::Float(f) }) if integral_float(*f) => Ok(()),
        Some(PcOp::Const { val: PcConst::Float(_) }) => {
            Err(contradicted(fact, "non-integral float constant is not an exact integer"))
        }
        Some(PcOp::Const { val }) => Err(contradicted(
            fact,
            format!("constant {:?} is not a number", val),
        )),
        // A length is a non-negative exact integer.
        Some(PcOp::ArrayLength { .. }) => Ok(()),
        // Loads/calls/params/φ may be non-integer: fail closed.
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
    fn test_exact_integer_witnessed() {
        let effects: HashMap<InstId, EffectSummary> = HashMap::new();
        let doms = DominatorTree::new();
        let f = func(
            &[(InstId(0), PcOp::Const { val: PcConst::Int(42) })],
            &[(ValueId(1), InstId(0))],
        );
        let ctx = WitnessContext::new(&f, &effects, &doms);
        assert!(check_exact_integer(&Fact::ExactInteger(ValueId(1)), &ctx).is_ok());
        // An integral float constant (3.0) is an exact integer value.
        let f2 = func(
            &[(InstId(0), PcOp::Const { val: PcConst::Float(3.0) })],
            &[(ValueId(1), InstId(0))],
        );
        let ctx2 = WitnessContext::new(&f2, &effects, &doms);
        assert!(check_exact_integer(&Fact::ExactInteger(ValueId(1)), &ctx2).is_ok());
    }

    #[test]
    fn test_exact_integer_rejected() {
        let effects: HashMap<InstId, EffectSummary> = HashMap::new();
        let doms = DominatorTree::new();
        // A load result may be non-integer -> NotWitnessed.
        let f = func(
            &[(InstId(0), PcOp::Load { addr: ValueId(8), offset: 0 })],
            &[(ValueId(1), InstId(0))],
        );
        let ctx = WitnessContext::new(&f, &effects, &doms);
        assert!(matches!(
            check_exact_integer(&Fact::ExactInteger(ValueId(1)), &ctx),
            Err(WitnessError::NotWitnessed { .. })
        ));
        // A non-integral float is a direct contradiction.
        let f2 = func(
            &[(InstId(0), PcOp::Const { val: PcConst::Float(2.5) })],
            &[(ValueId(1), InstId(0))],
        );
        let ctx2 = WitnessContext::new(&f2, &effects, &doms);
        assert!(matches!(
            check_exact_integer(&Fact::ExactInteger(ValueId(1)), &ctx2),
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
            check_exact_integer(&Fact::IntRange(ValueId(1), 0, 1), &ctx),
            Err(WitnessError::Malformed { .. })
        ));
        assert!(matches!(
            check_exact_integer(&Fact::ExactInteger(ValueId(99)), &ctx),
            Err(WitnessError::NotWitnessed { .. })
        ));
    }
}
