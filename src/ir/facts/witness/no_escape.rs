//! Witness checker for [`Fact::NoEscape`] — the value does not escape the
//! current function (T4 scalar-replacement precondition).
//!
//! Independent re-derivation (mirrors `verify::escape`): scan every
//! instruction and terminator in deterministic block order; the value escapes
//! if it is returned, stored into another object, passed as a call argument,
//! or thrown — each is a direct contradiction. Otherwise the fact is
//! witnessed.

use super::{
    contradicted, malformed, not_witnessed, subject_defined, WitnessContext, WitnessError,
};
use crate::ir::facts::grammar::Fact;
use crate::ir::pcssa::block::Terminator;
use crate::ir::pcssa::ops::PcOp;

/// Independently witness `Fact::NoEscape(v)`.
pub fn check_no_escape(fact: &Fact, ctx: &WitnessContext) -> Result<(), WitnessError> {
    let v = match fact {
        Fact::NoEscape(v) => *v,
        _ => return Err(malformed(fact, "expected Fact::NoEscape")),
    };
    if !subject_defined(ctx, v) {
        return Err(not_witnessed(fact));
    }
    for (block, insts) in &ctx.func.blocks {
        for &inst in insts {
            let Some(op) = ctx.func.op(inst) else { continue };
            match op {
                PcOp::Store { val, .. }
                | PcOp::StoreElem { val, .. }
                | PcOp::TypedArrayStore { val, .. }
                | PcOp::SetProp { val, .. }
                | PcOp::Throw { val } if *val == v => {
                    return Err(contradicted(
                        fact,
                        format!("InstId({}) stores/throws the value into an observable location", inst.0),
                    ));
                }
                PcOp::Call { args, .. } if args.contains(&v) => {
                    return Err(contradicted(
                        fact,
                        format!("InstId({}) passes the value to a call (capture edge)", inst.0),
                    ));
                }
                _ => {}
            }
        }
        if let Some(Terminator::Return { value: Some(r) }) = ctx.func.terminators.get(block) {
            if *r == v {
                return Err(contradicted(fact, "the value is returned to the caller"));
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
    use crate::ir::pcssa::block::Terminator;
    use crate::ir::pcssa::effects::EffectSummary;
    use crate::ir::pcssa::ids::{BlockId, InstId, ValueId};
    use std::collections::HashMap;

    #[test]
    fn test_no_escape_witnessed() {
        let effects: HashMap<InstId, EffectSummary> = HashMap::new();
        let doms = DominatorTree::new();
        // An allocation whose result is never used escapes nowhere.
        let f = func(
            &[(InstId(0), PcOp::Alloc { size: ValueId(9) })],
            &[(ValueId(1), InstId(0))],
        );
        let ctx = WitnessContext::new(&f, &effects, &doms);
        assert!(check_no_escape(&Fact::NoEscape(ValueId(1)), &ctx).is_ok());
    }

    #[test]
    fn test_no_escape_rejected() {
        let effects: HashMap<InstId, EffectSummary> = HashMap::new();
        let doms = DominatorTree::new();
        // Returned -> Contradicted.
        let mut f = func(
            &[(InstId(0), PcOp::Alloc { size: ValueId(9) })],
            &[(ValueId(1), InstId(0))],
        );
        f.terminators
            .insert(BlockId(0), Terminator::Return { value: Some(ValueId(1)) });
        let ctx = WitnessContext::new(&f, &effects, &doms);
        assert!(matches!(
            check_no_escape(&Fact::NoEscape(ValueId(1)), &ctx),
            Err(WitnessError::Contradicted { .. })
        ));
        // Passed as a call argument -> Contradicted.
        let f2 = func(
            &[
                (InstId(0), PcOp::Alloc { size: ValueId(9) }),
                (InstId(1), PcOp::Call { callee: ValueId(8), args: vec![ValueId(1)] }),
            ],
            &[(ValueId(1), InstId(0))],
        );
        let ctx2 = WitnessContext::new(&f2, &effects, &doms);
        assert!(matches!(
            check_no_escape(&Fact::NoEscape(ValueId(1)), &ctx2),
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
            check_no_escape(&Fact::NoCapture(ValueId(1)), &ctx),
            Err(WitnessError::Malformed { .. })
        ));
        assert!(matches!(
            check_no_escape(&Fact::NoEscape(ValueId(99)), &ctx),
            Err(WitnessError::NotWitnessed { .. })
        ));
    }
}
