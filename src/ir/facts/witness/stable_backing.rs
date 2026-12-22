//! Witness checker for [`Fact::StableBacking`] — the value's backing store
//! (typed-array buffer / array elements) cannot detach, resize, or free
//! between the fact's definition and its use.
//!
//! Independent re-derivation: the subject must be an array/typed-array-like
//! value (defined by `AllocArray`/`TypedArrayKind`), and **no instruction in
//! the function** may invalidate the backing: a `Call` (re-entry can detach
//! or resize, F1/C1), a store to the same array's elements/fields, or an
//! effect summary flagging re-entry/suspension/shared memory. A missing
//! effect summary fails closed.

use super::{
    contradicted, def_op, malformed, not_witnessed, subject_defined, WitnessContext, WitnessError,
};
use crate::ir::facts::grammar::Fact;
use crate::ir::pcssa::ops::PcOp;

/// Independently witness `Fact::StableBacking(v)`.
pub fn check_stable_backing(fact: &Fact, ctx: &WitnessContext) -> Result<(), WitnessError> {
    let v = match fact {
        Fact::StableBacking(v) => *v,
        _ => return Err(malformed(fact, "expected Fact::StableBacking")),
    };
    if !subject_defined(ctx, v) {
        return Err(not_witnessed(fact));
    }
    match def_op(ctx, v) {
        Some(PcOp::AllocArray { .. }) | Some(PcOp::TypedArrayKind { .. }) => {}
        // Not an array/typed-array-like value: fail closed.
        _ => return Err(not_witnessed(fact)),
    }
    // Region check: scan every instruction in deterministic block order.
    for (_block, insts) in &ctx.func.blocks {
        for &inst in insts {
            let op = ctx.func.op(inst);
            if let Some(op) = op {
                match op {
                    PcOp::Call { .. } => {
                        return Err(contradicted(
                            fact,
                            format!(
                                "call at InstId({}) may re-enter and detach/resize the backing",
                                inst.0
                            ),
                        ));
                    }
                    PcOp::StoreElem { arr, .. }
                    | PcOp::TypedArrayStore { arr, .. }
                        if *arr == v =>
                    {
                        return Err(contradicted(
                            fact,
                            format!("store at InstId({}) may resize the backing", inst.0),
                        ));
                    }
                    PcOp::SetProp { obj, .. } if *obj == v => {
                        return Err(contradicted(
                            fact,
                            format!("property store at InstId({}) may reconfigure the backing", inst.0),
                        ));
                    }
                    _ => {}
                }
            }
            // Effect-based invalidation; a missing summary fails closed.
            match ctx.effects.get(&inst) {
                None => return Err(not_witnessed(fact)),
                Some(e)
                    if e.may_reenter || e.may_suspend || e.may_access_shared_memory =>
                {
                    return Err(contradicted(
                        fact,
                        format!("effect at InstId({}) may invalidate the backing", inst.0),
                    ));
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
    fn test_stable_backing_witnessed() {
        let f = func(
            &[(InstId(0), PcOp::AllocArray { len: ValueId(9) })],
            &[(ValueId(1), InstId(0))],
        );
        let mut effects: HashMap<InstId, EffectSummary> = HashMap::new();
        effects.insert(InstId(0), EffectSummary::pure());
        let doms = DominatorTree::new();
        let ctx = WitnessContext::new(&f, &effects, &doms);
        assert!(check_stable_backing(&Fact::StableBacking(ValueId(1)), &ctx).is_ok());
    }

    #[test]
    fn test_stable_backing_rejected() {
        let doms = DominatorTree::new();
        // A call anywhere in the function may detach/resize -> Contradicted.
        let f = func(
            &[
                (InstId(0), PcOp::AllocArray { len: ValueId(9) }),
                (InstId(1), PcOp::Call { callee: ValueId(8), args: vec![] }),
            ],
            &[(ValueId(1), InstId(0))],
        );
        let mut effects: HashMap<InstId, EffectSummary> = HashMap::new();
        effects.insert(InstId(0), EffectSummary::pure());
        effects.insert(InstId(1), EffectSummary::pure());
        let ctx = WitnessContext::new(&f, &effects, &doms);
        assert!(matches!(
            check_stable_backing(&Fact::StableBacking(ValueId(1)), &ctx),
            Err(WitnessError::Contradicted { .. })
        ));
        // A missing effect summary fails closed -> NotWitnessed.
        let effects2: HashMap<InstId, EffectSummary> = HashMap::new();
        let ctx2 = WitnessContext::new(&f, &effects2, &doms);
        assert!(matches!(
            check_stable_backing(&Fact::StableBacking(ValueId(1)), &ctx2),
            Err(WitnessError::NotWitnessed { .. })
        ));
        // A non-array subject (load) is not witnessed.
        let f3 = func(
            &[(InstId(0), PcOp::Load { addr: ValueId(8), offset: 0 })],
            &[(ValueId(1), InstId(0))],
        );
        let mut effects3: HashMap<InstId, EffectSummary> = HashMap::new();
        effects3.insert(InstId(0), EffectSummary::pure());
        let ctx3 = WitnessContext::new(&f3, &effects3, &doms);
        assert!(matches!(
            check_stable_backing(&Fact::StableBacking(ValueId(1)), &ctx3),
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
            check_stable_backing(&Fact::NoAlias(ValueId(1), ValueId(2)), &ctx),
            Err(WitnessError::Malformed { .. })
        ));
        assert!(matches!(
            check_stable_backing(&Fact::StableBacking(ValueId(99)), &ctx),
            Err(WitnessError::NotWitnessed { .. })
        ));
    }
}
