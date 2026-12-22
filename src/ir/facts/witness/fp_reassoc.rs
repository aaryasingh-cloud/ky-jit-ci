//! Witness checker for [`Fact::FPReassoc`] — the instruction may be
//! FP-reassociated under strict FP semantics (C5: no observable effect
//! changes).
//!
//! Independent re-derivation: the instruction must exist and be a
//! reassociable FP arithmetic op (`Add`/`Sub`/`Mul` — `Div`/`Mod` are not
//! reassociable under strict FP, and non-arithmetic ops are not FP ops at
//! all; both are direct contradictions), and its effect summary must not be
//! observable. A missing instruction or missing effect summary fails closed.

use super::{contradicted, malformed, not_witnessed, WitnessContext, WitnessError};
use crate::ir::facts::grammar::Fact;
use crate::ir::pcssa::ops::PcOp;

/// Independently witness `Fact::FPReassoc(inst)`.
pub fn check_fp_reassoc(fact: &Fact, ctx: &WitnessContext) -> Result<(), WitnessError> {
    let inst = match fact {
        Fact::FPReassoc(inst) => *inst,
        _ => return Err(malformed(fact, "expected Fact::FPReassoc")),
    };
    let Some(op) = ctx.func.op(inst) else {
        return Err(not_witnessed(fact));
    };
    match op {
        PcOp::Add { .. } | PcOp::Sub { .. } | PcOp::Mul { .. } => {}
        PcOp::Div { .. } | PcOp::Mod { .. } => {
            return Err(contradicted(
                fact,
                "div/mod are not reassociable under strict FP semantics (C5)",
            ));
        }
        _ => {
            return Err(contradicted(
                fact,
                format!("InstId({}) is not a floating-point arithmetic op", inst.0),
            ));
        }
    }
    // C5: no observable effect may run at the FP op.
    match ctx.effects.get(&inst) {
        // Missing effect summary fails closed.
        None => Err(not_witnessed(fact)),
        Some(e) if e.is_observable() => Err(contradicted(
            fact,
            format!("observable effect at InstId({}) forbids FP reassociation", inst.0),
        )),
        Some(_) => Ok(()),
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
    fn test_fp_reassoc_witnessed() {
        let f = func(
            &[(InstId(0), PcOp::Add { a: ValueId(1), b: ValueId(2) })],
            &[],
        );
        let mut effects: HashMap<InstId, EffectSummary> = HashMap::new();
        effects.insert(InstId(0), EffectSummary::pure());
        let doms = DominatorTree::new();
        let ctx = WitnessContext::new(&f, &effects, &doms);
        assert!(check_fp_reassoc(&Fact::FPReassoc(InstId(0)), &ctx).is_ok());
    }

    #[test]
    fn test_fp_reassoc_rejected() {
        let doms = DominatorTree::new();
        // Div is not reassociable under strict FP -> Contradicted.
        let f = func(
            &[(InstId(0), PcOp::Div { a: ValueId(1), b: ValueId(2) })],
            &[],
        );
        let mut effects: HashMap<InstId, EffectSummary> = HashMap::new();
        effects.insert(InstId(0), EffectSummary::pure());
        let ctx = WitnessContext::new(&f, &effects, &doms);
        assert!(matches!(
            check_fp_reassoc(&Fact::FPReassoc(InstId(0)), &ctx),
            Err(WitnessError::Contradicted { .. })
        ));
        // An observable effect at the FP op -> Contradicted (C5).
        let f2 = func(
            &[(InstId(0), PcOp::Mul { a: ValueId(1), b: ValueId(2) })],
            &[],
        );
        let mut obs = EffectSummary::pure();
        obs.may_call_user_code = true;
        let mut effects2: HashMap<InstId, EffectSummary> = HashMap::new();
        effects2.insert(InstId(0), obs);
        let ctx2 = WitnessContext::new(&f2, &effects2, &doms);
        assert!(matches!(
            check_fp_reassoc(&Fact::FPReassoc(InstId(0)), &ctx2),
            Err(WitnessError::Contradicted { .. })
        ));
        // Unknown instruction / missing effect -> NotWitnessed.
        let effects3: HashMap<InstId, EffectSummary> = HashMap::new();
        let ctx3 = WitnessContext::new(&f2, &effects3, &doms);
        assert!(matches!(
            check_fp_reassoc(&Fact::FPReassoc(InstId(0)), &ctx3),
            Err(WitnessError::NotWitnessed { .. })
        ));
        assert!(matches!(
            check_fp_reassoc(&Fact::FPReassoc(InstId(42)), &ctx3),
            Err(WitnessError::NotWitnessed { .. })
        ));
    }

    #[test]
    fn test_malformed_fact_rejected() {
        let f = func(&[], &[]);
        let effects: HashMap<InstId, EffectSummary> = HashMap::new();
        let doms = DominatorTree::new();
        let ctx = WitnessContext::new(&f, &effects, &doms);
        assert!(matches!(
            check_fp_reassoc(&Fact::MemoryDependenceFree(InstId(0)), &ctx),
            Err(WitnessError::Malformed { .. })
        ));
    }
}
