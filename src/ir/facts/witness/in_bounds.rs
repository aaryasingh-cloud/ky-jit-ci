//! Witness checker for [`Fact::InBounds`] — `value` ∈ [lo, hi) as an
//! array/typed-array index, provably in bounds (T1). The emitter traps on the
//! unsigned `index >= length`, so the interval must be well-formed.
//!
//! Independent re-derivation: the payload must be a non-empty interval
//! (`lo < hi` — `lo == hi` claims the empty set), and when the defining op is
//! an integer constant the constant must be a non-negative index inside the
//! half-open interval `[lo, hi)` — `c == hi` is the unsigned
//! `index >= length` trap itself, and outside (or negative) is a direct
//! contradiction. Non-constant definitions are not witnessed (fail closed).

use super::{
    contradicted, def_op, malformed, not_witnessed, subject_defined, WitnessContext, WitnessError,
};
use crate::ir::facts::grammar::Fact;
use crate::ir::pcssa::ops::{PcConst, PcOp};

/// Independently witness `Fact::InBounds(v, lo, hi)`.
pub fn check_in_bounds(fact: &Fact, ctx: &WitnessContext) -> Result<(), WitnessError> {
    let (v, lo, hi) = match fact {
        Fact::InBounds(v, lo, hi) => (*v, *lo, *hi),
        _ => return Err(malformed(fact, "expected Fact::InBounds")),
    };
    if lo >= hi {
        return Err(malformed(
            fact,
            "empty bounds interval: the half-open payload [lo, hi) is empty when lo >= hi"
        ));
    }
    if !subject_defined(ctx, v) {
        return Err(not_witnessed(fact));
    }
    match def_op(ctx, v) {
        Some(PcOp::Const { val: PcConst::Int(c) }) => {
            // The emitter traps on the unsigned `index >= length`, so a
            // negative constant is never provably in bounds, and neither is
            // one sitting on the payload's exclusive end (`c == hi`).
            if *c < 0 || (*c as u64) < lo || (*c as u64) >= hi {
                Err(contradicted(
                    fact,
                    format!(
                        "constant index {} is negative or outside the claimed bounds [{}, {})",
                        c, lo, hi
                    ),
                ))
            } else {
                Ok(())
            }
        }
        Some(PcOp::Const { val }) => Err(contradicted(
            fact,
            format!("constant {:?} is not an integer index", val),
        )),
        // Non-constant defs may be out of bounds: fail closed.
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
    fn test_in_bounds_witnessed() {
        let effects: HashMap<InstId, EffectSummary> = HashMap::new();
        let doms = DominatorTree::new();
        let f = func(
            &[(InstId(0), PcOp::Const { val: PcConst::Int(5) })],
            &[(ValueId(1), InstId(0))],
        );
        let ctx = WitnessContext::new(&f, &effects, &doms);
        assert!(check_in_bounds(&Fact::InBounds(ValueId(1), 0, 10), &ctx).is_ok());
        // Boundary: the payload is half-open, so the last index the
        // constant 5 can name inside [0, 6) is 5 itself — [0, 5) excludes it.
        assert!(check_in_bounds(&Fact::InBounds(ValueId(1), 0, 6), &ctx).is_ok());
    }

    /// The forged boundary claim: `InBounds(v, 0, len)` with `v == len`. The
    /// payload is half-open, so its exclusive end is exactly the value the
    /// emitter's unsigned `index >= length` trap fires on — the checker must
    /// refuse it on its own rather than trusting the producer (F3).
    #[test]
    fn test_in_bounds_rejects_a_constant_on_the_exclusive_end() {
        let effects: HashMap<InstId, EffectSummary> = HashMap::new();
        let doms = DominatorTree::new();
        let f = func(
            &[(InstId(0), PcOp::Const { val: PcConst::Int(8) })],
            &[(ValueId(1), InstId(0))],
        );
        let ctx = WitnessContext::new(&f, &effects, &doms);
        assert!(matches!(
            check_in_bounds(&Fact::InBounds(ValueId(1), 0, 8), &ctx),
            Err(WitnessError::Contradicted { .. })
        ));
        // One wider and the same constant is genuinely inside [0, 9).
        assert!(check_in_bounds(&Fact::InBounds(ValueId(1), 0, 9), &ctx).is_ok());
        // The family router refuses the forgery the same way.
        assert!(matches!(
            crate::ir::facts::witness::check_fact(&Fact::InBounds(ValueId(1), 0, 8), &ctx),
            Err(WitnessError::Contradicted { .. })
        ));
    }

    /// An empty payload (`lo == hi`) claims the empty set: it proves nothing,
    /// and a lenient reader would treat it as "every index is fine".
    #[test]
    fn test_in_bounds_rejects_an_empty_interval() {
        let effects: HashMap<InstId, EffectSummary> = HashMap::new();
        let doms = DominatorTree::new();
        let f = func(
            &[(InstId(0), PcOp::Const { val: PcConst::Int(5) })],
            &[(ValueId(1), InstId(0))],
        );
        let ctx = WitnessContext::new(&f, &effects, &doms);
        assert!(matches!(
            check_in_bounds(&Fact::InBounds(ValueId(1), 5, 5), &ctx),
            Err(WitnessError::Malformed { .. })
        ));
        // The inverted interval is malformed for the same reason.
        assert!(matches!(
            check_in_bounds(&Fact::InBounds(ValueId(1), 6, 5), &ctx),
            Err(WitnessError::Malformed { .. })
        ));
    }

    #[test]
    fn test_in_bounds_rejected() {
        let effects: HashMap<InstId, EffectSummary> = HashMap::new();
        let doms = DominatorTree::new();
        let f = func(
            &[(InstId(0), PcOp::Const { val: PcConst::Int(50) })],
            &[(ValueId(1), InstId(0))],
        );
        let ctx = WitnessContext::new(&f, &effects, &doms);
        // Constant outside the claimed bounds -> Contradicted.
        assert!(matches!(
            check_in_bounds(&Fact::InBounds(ValueId(1), 0, 10), &ctx),
            Err(WitnessError::Contradicted { .. })
        ));
        // A load result may be out of bounds -> NotWitnessed.
        let f2 = func(
            &[(InstId(0), PcOp::Load { addr: ValueId(8), offset: 0 })],
            &[(ValueId(1), InstId(0))],
        );
        let ctx2 = WitnessContext::new(&f2, &effects, &doms);
        assert!(matches!(
            check_in_bounds(&Fact::InBounds(ValueId(1), 0, 10), &ctx2),
            Err(WitnessError::NotWitnessed { .. })
        ));
    }

    #[test]
    fn test_malformed_fact_rejected() {
        let f = func(
            &[(InstId(0), PcOp::Const { val: PcConst::Int(-1) })],
            &[(ValueId(1), InstId(0))],
        );
        let effects: HashMap<InstId, EffectSummary> = HashMap::new();
        let doms = DominatorTree::new();
        let ctx = WitnessContext::new(&f, &effects, &doms);
        // Empty interval -> Malformed.
        assert!(matches!(
            check_in_bounds(&Fact::InBounds(ValueId(1), 10, 5), &ctx),
            Err(WitnessError::Malformed { .. })
        ));
        // Negative constant index -> Contradicted (unsigned trap semantics).
        assert!(matches!(
            check_in_bounds(&Fact::InBounds(ValueId(1), 0, 10), &ctx),
            Err(WitnessError::Contradicted { .. })
        ));
        // Wrong variant -> Malformed.
        assert!(matches!(
            check_in_bounds(&Fact::IntRange(ValueId(1), 0, 10), &ctx),
            Err(WitnessError::Malformed { .. })
        ));
    }
}
