//! Witness checker for [`Fact::IntRange`] — `value` ∈ [lo, hi] inclusive
//! (licenses range-based elimination of overflow/bounds checks, T1/C5).
//!
//! Independent re-derivation: the payload must be a non-empty interval, and
//! when the defining op is a constant the constant must lie inside the
//! claimed interval — outside is a direct contradiction. Non-constant
//! definitions (loads/calls/params/φ) are not witnessed (fail closed).

use super::{
    contradicted, def_op, malformed, not_witnessed, subject_defined, WitnessContext, WitnessError,
};
use crate::ir::facts::grammar::Fact;
use crate::ir::pcssa::ops::{PcConst, PcOp};

/// Independently witness `Fact::IntRange(v, lo, hi)`.
pub fn check_int_range(fact: &Fact, ctx: &WitnessContext) -> Result<(), WitnessError> {
    let (v, lo, hi) = match fact {
        Fact::IntRange(v, lo, hi) => (*v, *lo, *hi),
        _ => return Err(malformed(fact, "expected Fact::IntRange")),
    };
    if lo > hi {
        return Err(malformed(fact, "empty range: lo > hi"));
    }
    if !subject_defined(ctx, v) {
        return Err(not_witnessed(fact));
    }
    match def_op(ctx, v) {
        Some(PcOp::Const { val: PcConst::Int(c) }) => {
            if *c < lo || *c > hi {
                Err(contradicted(
                    fact,
                    format!("constant {} lies outside the claimed range [{}, {}]", c, lo, hi),
                ))
            } else {
                Ok(())
            }
        }
        Some(PcOp::Const { val: PcConst::Float(f) }) if f.is_finite() && f.fract() != 0.0 => {
            Err(contradicted(fact, "non-integral float constant cannot lie in an integer range"))
        }
        Some(PcOp::Const { val }) => Err(contradicted(
            fact,
            format!("constant {:?} is not a number", val),
        )),
        // Non-constant defs may leave the range: fail closed.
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
    fn test_int_range_witnessed() {
        let effects: HashMap<InstId, EffectSummary> = HashMap::new();
        let doms = DominatorTree::new();
        let f = func(
            &[(InstId(0), PcOp::Const { val: PcConst::Int(5) })],
            &[(ValueId(1), InstId(0))],
        );
        let ctx = WitnessContext::new(&f, &effects, &doms);
        assert!(check_int_range(&Fact::IntRange(ValueId(1), 0, 10), &ctx).is_ok());
        // Boundary values are inside the inclusive range.
        assert!(check_int_range(&Fact::IntRange(ValueId(1), 5, 5), &ctx).is_ok());
    }

    #[test]
    fn test_int_range_rejected() {
        let effects: HashMap<InstId, EffectSummary> = HashMap::new();
        let doms = DominatorTree::new();
        let f = func(
            &[(InstId(0), PcOp::Const { val: PcConst::Int(50) })],
            &[(ValueId(1), InstId(0))],
        );
        let ctx = WitnessContext::new(&f, &effects, &doms);
        // Constant outside the claimed range -> Contradicted.
        assert!(matches!(
            check_int_range(&Fact::IntRange(ValueId(1), 0, 10), &ctx),
            Err(WitnessError::Contradicted { .. })
        ));
        // A load result may leave any range -> NotWitnessed.
        let f2 = func(
            &[(InstId(0), PcOp::Load { addr: ValueId(8), offset: 0 })],
            &[(ValueId(1), InstId(0))],
        );
        let ctx2 = WitnessContext::new(&f2, &effects, &doms);
        assert!(matches!(
            check_int_range(&Fact::IntRange(ValueId(1), 0, 10), &ctx2),
            Err(WitnessError::NotWitnessed { .. })
        ));
    }

    #[test]
    fn test_malformed_fact_rejected() {
        let f = func(
            &[(InstId(0), PcOp::Const { val: PcConst::Int(5) })],
            &[(ValueId(1), InstId(0))],
        );
        let effects: HashMap<InstId, EffectSummary> = HashMap::new();
        let doms = DominatorTree::new();
        let ctx = WitnessContext::new(&f, &effects, &doms);
        // Empty range -> Malformed.
        assert!(matches!(
            check_int_range(&Fact::IntRange(ValueId(1), 10, 5), &ctx),
            Err(WitnessError::Malformed { .. })
        ));
        // Wrong variant -> Malformed.
        assert!(matches!(
            check_int_range(&Fact::InBounds(ValueId(1), 0, 10), &ctx),
            Err(WitnessError::Malformed { .. })
        ));
    }
}
