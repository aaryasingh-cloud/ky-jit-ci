//! Witness checker for [`Fact::NoCapture`] — the value is not captured by any
//! closure created in the region, so its fields can be kept in registers
//! across calls.
//!
//! Independent re-derivation: scan every instruction in deterministic block
//! order; the value is captured if it appears in any call's argument list
//! (the callee may retain it in a closure) — a direct contradiction.
//! Otherwise the fact is witnessed.

use super::{
    contradicted, malformed, not_witnessed, subject_defined, WitnessContext, WitnessError,
};
use crate::ir::facts::grammar::Fact;
use crate::ir::pcssa::ops::PcOp;

/// Independently witness `Fact::NoCapture(v)`.
pub fn check_no_capture(fact: &Fact, ctx: &WitnessContext) -> Result<(), WitnessError> {
    let v = match fact {
        Fact::NoCapture(v) => *v,
        _ => return Err(malformed(fact, "expected Fact::NoCapture")),
    };
    if !subject_defined(ctx, v) {
        return Err(not_witnessed(fact));
    }
    for (_block, insts) in &ctx.func.blocks {
        for &inst in insts {
            if let Some(PcOp::Call { args, .. }) = ctx.func.op(inst) {
                if args.contains(&v) {
                    return Err(contradicted(
                        fact,
                        format!("InstId({}) passes the value to a call that may capture it", inst.0),
                    ));
                }
            }
        }
    }
    Ok(())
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
    fn test_no_capture_witnessed() {
        let effects: HashMap<InstId, EffectSummary> = HashMap::new();
        let doms = DominatorTree::new();
        // A call that does not take the value does not capture it.
        let f = func(
            &[
                (InstId(0), PcOp::Alloc { size: ValueId(9) }),
                (InstId(1), PcOp::Call { callee: ValueId(8), args: vec![ValueId(7)] }),
            ],
            &[(ValueId(1), InstId(0))],
        );
        let ctx = WitnessContext::new(&f, &effects, &doms);
        assert!(check_no_capture(&Fact::NoCapture(ValueId(1)), &ctx).is_ok());
    }

    #[test]
    fn test_no_capture_rejected() {
        let effects: HashMap<InstId, EffectSummary> = HashMap::new();
        let doms = DominatorTree::new();
        // Passed as a call argument -> captured -> Contradicted.
        let f = func(
            &[
                (InstId(0), PcOp::Alloc { size: ValueId(9) }),
                (InstId(1), PcOp::Call { callee: ValueId(8), args: vec![ValueId(1)] }),
            ],
            &[(ValueId(1), InstId(0))],
        );
        let ctx = WitnessContext::new(&f, &effects, &doms);
        assert!(matches!(
            check_no_capture(&Fact::NoCapture(ValueId(1)), &ctx),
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
            check_no_capture(&Fact::NoEscape(ValueId(1)), &ctx),
            Err(WitnessError::Malformed { .. })
        ));
        assert!(matches!(
            check_no_capture(&Fact::NoCapture(ValueId(99)), &ctx),
            Err(WitnessError::NotWitnessed { .. })
        ));
    }
}
