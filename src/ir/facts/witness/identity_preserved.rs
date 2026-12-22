//! Witness checker for [`Fact::IdentityPreserved`] — the value's identity
//! (`===`) is preserved across the region (no clone or copy observable
//! through identity comparison).
//!
//! Independent re-derivation: identity can only be broken by code that may
//! run between the definition and the use, so any instruction whose effect
//! summary may call user/host code or re-enter leaves the fact unwitnessed
//! (a missing summary fails closed), and the value appearing in a call's
//! argument list is a direct contradiction (the callee may replace it).

use super::{
    contradicted, malformed, not_witnessed, subject_defined, WitnessContext, WitnessError,
};
use crate::ir::facts::grammar::Fact;
use crate::ir::pcssa::ops::PcOp;

/// Independently witness `Fact::IdentityPreserved(v)`.
pub fn check_identity_preserved(fact: &Fact, ctx: &WitnessContext) -> Result<(), WitnessError> {
    let v = match fact {
        Fact::IdentityPreserved(v) => *v,
        _ => return Err(malformed(fact, "expected Fact::IdentityPreserved")),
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
                        format!("InstId({}) may replace the value's identity", inst.0),
                    ));
                }
            }
            // A missing effect summary fails closed.
            match ctx.effects.get(&inst) {
                None => return Err(not_witnessed(fact)),
                Some(e) if e.may_call_user_code || e.may_call_host || e.may_reenter => {
                    return Err(not_witnessed(fact));
                }
                Some(_) => {}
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
    fn test_identity_preserved_witnessed() {
        let f = func(
            &[(InstId(0), PcOp::Alloc { size: ValueId(9) })],
            &[(ValueId(1), InstId(0))],
        );
        let mut effects: HashMap<InstId, EffectSummary> = HashMap::new();
        effects.insert(InstId(0), EffectSummary::pure());
        let doms = DominatorTree::new();
        let ctx = WitnessContext::new(&f, &effects, &doms);
        assert!(check_identity_preserved(&Fact::IdentityPreserved(ValueId(1)), &ctx).is_ok());
    }

    #[test]
    fn test_identity_preserved_rejected() {
        let doms = DominatorTree::new();
        // A re-entering instruction may observe/replace identity -> NotWitnessed.
        let f = func(
            &[
                (InstId(0), PcOp::Alloc { size: ValueId(9) }),
                (InstId(1), PcOp::Call { callee: ValueId(8), args: vec![] }),
            ],
            &[(ValueId(1), InstId(0))],
        );
        let mut effects: HashMap<InstId, EffectSummary> = HashMap::new();
        effects.insert(InstId(0), EffectSummary::pure());
        let mut reenter = EffectSummary::pure();
        reenter.may_reenter = true;
        effects.insert(InstId(1), reenter);
        let ctx = WitnessContext::new(&f, &effects, &doms);
        assert!(matches!(
            check_identity_preserved(&Fact::IdentityPreserved(ValueId(1)), &ctx),
            Err(WitnessError::NotWitnessed { .. })
        ));
        // Passed to a call -> Contradicted.
        let f2 = func(
            &[
                (InstId(0), PcOp::Alloc { size: ValueId(9) }),
                (InstId(1), PcOp::Call { callee: ValueId(8), args: vec![ValueId(1)] }),
            ],
            &[(ValueId(1), InstId(0))],
        );
        let mut effects2: HashMap<InstId, EffectSummary> = HashMap::new();
        effects2.insert(InstId(0), EffectSummary::pure());
        effects2.insert(InstId(1), EffectSummary::pure());
        let ctx2 = WitnessContext::new(&f2, &effects2, &doms);
        assert!(matches!(
            check_identity_preserved(&Fact::IdentityPreserved(ValueId(1)), &ctx2),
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
            check_identity_preserved(&Fact::NoEscape(ValueId(1)), &ctx),
            Err(WitnessError::Malformed { .. })
        ));
        assert!(matches!(
            check_identity_preserved(&Fact::IdentityPreserved(ValueId(99)), &ctx),
            Err(WitnessError::NotWitnessed { .. })
        ));
    }
}
