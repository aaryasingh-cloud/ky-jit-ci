//! Witness checker for [`Fact::CallTarget`] — calls through the value always
//! target function `func` (licenses a checked direct call, T3).
//!
//! Independent re-derivation (F1/C1 callback-return protocol): any
//! instruction whose effect summary may call user code, re-enter, or suspend
//! before the call site can consume a stale target assumption — a direct
//! contradiction; a missing summary fails closed. The callee value itself
//! must have a statically stable definition (not a call/load/property read).

use super::{
    contradicted, def_op, malformed, not_witnessed, subject_defined, WitnessContext, WitnessError,
};
use crate::ir::facts::grammar::Fact;
use crate::ir::pcssa::ops::PcOp;

/// Independently witness `Fact::CallTarget(v, func)`.
pub fn check_call_target(fact: &Fact, ctx: &WitnessContext) -> Result<(), WitnessError> {
    let (v, _func) = match fact {
        Fact::CallTarget(v, func) => (*v, *func),
        _ => return Err(malformed(fact, "expected Fact::CallTarget")),
    };
    if !subject_defined(ctx, v) {
        return Err(not_witnessed(fact));
    }
    // F1/C1: scan every instruction in deterministic block order; any
    // re-entering / user-calling / suspending effect invalidates the target.
    for (_block, insts) in &ctx.func.blocks {
        for &inst in insts {
            match ctx.effects.get(&inst) {
                // Missing effect summary fails closed.
                None => return Err(not_witnessed(fact)),
                Some(e)
                    if e.may_call_user_code || e.may_reenter || e.may_suspend =>
                {
                    return Err(contradicted(
                        fact,
                        format!(
                            "InstId({}) may re-enter before the call site and consume a stale target",
                            inst.0
                        ),
                    ));
                }
                Some(_) => {}
            }
        }
    }
    // The callee value's own definition must be statically stable.
    match def_op(ctx, v) {
        Some(PcOp::Call { .. }) | Some(PcOp::Load { .. }) | Some(PcOp::GetProp { .. }) => {
            Err(not_witnessed(fact))
        }
        Some(_) => Ok(()),
        None => Err(not_witnessed(fact)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::facts::grammar::FuncId;
    use crate::ir::facts::validity::DominatorTree;
    use crate::ir::facts::witness::fixtures::func;
    use crate::ir::pcssa::effects::EffectSummary;
    use crate::ir::pcssa::ids::{InstId, ValueId};
    use crate::ir::pcssa::ops::PcConst;
    use std::collections::HashMap;

    #[test]
    fn test_call_target_witnessed() {
        let f = func(
            &[(InstId(0), PcOp::Const { val: PcConst::Int(0) })],
            &[(ValueId(1), InstId(0))],
        );
        let mut effects: HashMap<InstId, EffectSummary> = HashMap::new();
        effects.insert(InstId(0), EffectSummary::pure());
        let doms = DominatorTree::new();
        let ctx = WitnessContext::new(&f, &effects, &doms);
        assert!(check_call_target(&Fact::CallTarget(ValueId(1), FuncId(3)), &ctx).is_ok());
    }

    #[test]
    fn test_call_target_rejected() {
        let doms = DominatorTree::new();
        // A re-entering instruction before the call site -> Contradicted (F1/C1).
        let f = func(
            &[
                (InstId(0), PcOp::Const { val: PcConst::Int(0) }),
                (InstId(1), PcOp::Call { callee: ValueId(1), args: vec![] }),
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
            check_call_target(&Fact::CallTarget(ValueId(1), FuncId(3)), &ctx),
            Err(WitnessError::Contradicted { .. })
        ));
        // Missing effect summary -> NotWitnessed (fail closed).
        let effects2: HashMap<InstId, EffectSummary> = HashMap::new();
        let ctx2 = WitnessContext::new(&f, &effects2, &doms);
        assert!(matches!(
            check_call_target(&Fact::CallTarget(ValueId(1), FuncId(3)), &ctx2),
            Err(WitnessError::NotWitnessed { .. })
        ));
        // A callee defined by a call may be anything -> NotWitnessed.
        let f3 = func(
            &[
                (InstId(0), PcOp::Call { callee: ValueId(8), args: vec![] }),
                (InstId(1), PcOp::Const { val: PcConst::Int(0) }),
            ],
            &[(ValueId(1), InstId(0))],
        );
        let mut effects3: HashMap<InstId, EffectSummary> = HashMap::new();
        effects3.insert(InstId(0), EffectSummary::pure());
        effects3.insert(InstId(1), EffectSummary::pure());
        let ctx3 = WitnessContext::new(&f3, &effects3, &doms);
        assert!(matches!(
            check_call_target(&Fact::CallTarget(ValueId(1), FuncId(3)), &ctx3),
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
            check_call_target(&Fact::NonNull(ValueId(1)), &ctx),
            Err(WitnessError::Malformed { .. })
        ));
        assert!(matches!(
            check_call_target(&Fact::CallTarget(ValueId(99), FuncId(1)), &ctx),
            Err(WitnessError::NotWitnessed { .. })
        ));
    }
}
