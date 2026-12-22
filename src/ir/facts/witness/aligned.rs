//! Witness checker for [`Fact::Aligned`] — the value's address is aligned to
//! `align` bytes (a power of two), licensing aligned vector loads/stores (T5).
//! Violated by a moving GC unless the value is pinned.
//!
//! Independent re-derivation: `align` must be a non-zero power of two
//! (malformed otherwise); the subject must be a heap allocation (scalars have
//! no address — contradiction), the claimed alignment must not exceed the
//! allocator's base alignment, and no GC may be possible at the defining
//! instruction (a missing effect summary fails closed).

use super::{
    contradicted, def_inst, effect_at, def_op, malformed, not_witnessed, subject_defined,
    WitnessContext, WitnessError,
};
use crate::ir::facts::grammar::Fact;
use crate::ir::pcssa::ops::{PcConst, PcOp};

/// The allocator's guaranteed base alignment in bytes (max_align_t).
const ALLOCATOR_BASE_ALIGN: u32 = 16;

/// Independently witness `Fact::Aligned(v, align)`.
pub fn check_aligned(fact: &Fact, ctx: &WitnessContext) -> Result<(), WitnessError> {
    let (v, align) = match fact {
        Fact::Aligned(v, align) => (*v, *align),
        _ => return Err(malformed(fact, "expected Fact::Aligned")),
    };
    if align == 0 || !align.is_power_of_two() {
        return Err(malformed(
            fact,
            "alignment must be a non-zero power of two",
        ));
    }
    if !subject_defined(ctx, v) {
        return Err(not_witnessed(fact));
    }
    match def_op(ctx, v) {
        Some(PcOp::Alloc { .. }) | Some(PcOp::AllocArray { .. }) => {
            if align > ALLOCATOR_BASE_ALIGN {
                // Beyond the allocator's base alignment: not witnessed.
                return Err(not_witnessed(fact));
            }
            // A moving GC at the defining instruction violates a raw-address
            // fact unless the value is pinned (pinning is a separate fact).
            if let Some(inst) = def_inst(ctx, v) {
                if effect_at(ctx, inst).may_gc() {
                    return Err(not_witnessed(fact));
                }
            }
            Ok(())
        }
        Some(PcOp::Const { val }) => Err(contradicted(
            fact,
            format!("constant {:?} has no address", val),
        )),
        Some(op) if is_scalar_op(op) => {
            Err(contradicted(fact, "scalar value has no address"))
        }
        // Loads/calls/params/φ: address not statically known — fail closed.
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
    fn test_aligned_witnessed() {
        let f = func(
            &[(InstId(0), PcOp::Alloc { size: ValueId(9) })],
            &[(ValueId(1), InstId(0))],
        );
        let mut effects: HashMap<InstId, EffectSummary> = HashMap::new();
        effects.insert(InstId(0), EffectSummary::pure());
        let doms = DominatorTree::new();
        let ctx = WitnessContext::new(&f, &effects, &doms);
        assert!(check_aligned(&Fact::Aligned(ValueId(1), 8), &ctx).is_ok());
        assert!(check_aligned(&Fact::Aligned(ValueId(1), 16), &ctx).is_ok());
    }

    #[test]
    fn test_aligned_rejected() {
        let doms = DominatorTree::new();
        // A scalar constant has no address -> Contradicted.
        let f = func(
            &[(InstId(0), PcOp::Const { val: PcConst::Int(1) })],
            &[(ValueId(1), InstId(0))],
        );
        let mut effects: HashMap<InstId, EffectSummary> = HashMap::new();
        effects.insert(InstId(0), EffectSummary::pure());
        let ctx = WitnessContext::new(&f, &effects, &doms);
        assert!(matches!(
            check_aligned(&Fact::Aligned(ValueId(1), 8), &ctx),
            Err(WitnessError::Contradicted { .. })
        ));
        // Beyond the allocator base alignment -> NotWitnessed.
        let f2 = func(
            &[(InstId(0), PcOp::Alloc { size: ValueId(9) })],
            &[(ValueId(1), InstId(0))],
        );
        let ctx2 = WitnessContext::new(&f2, &effects, &doms);
        assert!(matches!(
            check_aligned(&Fact::Aligned(ValueId(1), 64), &ctx2),
            Err(WitnessError::NotWitnessed { .. })
        ));
        // A possible GC at the def point -> NotWitnessed (moving GC).
        let mut alloc = EffectSummary::pure();
        alloc.may_allocate = true;
        let mut effects3: HashMap<InstId, EffectSummary> = HashMap::new();
        effects3.insert(InstId(0), alloc);
        let ctx3 = WitnessContext::new(&f2, &effects3, &doms);
        assert!(matches!(
            check_aligned(&Fact::Aligned(ValueId(1), 8), &ctx3),
            Err(WitnessError::NotWitnessed { .. })
        ));
    }

    #[test]
    fn test_malformed_fact_rejected() {
        let f = func(
            &[(InstId(0), PcOp::Alloc { size: ValueId(9) })],
            &[(ValueId(1), InstId(0))],
        );
        let mut effects: HashMap<InstId, EffectSummary> = HashMap::new();
        effects.insert(InstId(0), EffectSummary::pure());
        let doms = DominatorTree::new();
        let ctx = WitnessContext::new(&f, &effects, &doms);
        // Non-power-of-two alignment -> Malformed.
        assert!(matches!(
            check_aligned(&Fact::Aligned(ValueId(1), 3), &ctx),
            Err(WitnessError::Malformed { .. })
        ));
        // Zero alignment -> Malformed.
        assert!(matches!(
            check_aligned(&Fact::Aligned(ValueId(1), 0), &ctx),
            Err(WitnessError::Malformed { .. })
        ));
        // Wrong variant -> Malformed.
        assert!(matches!(
            check_aligned(&Fact::NonNull(ValueId(1)), &ctx),
            Err(WitnessError::Malformed { .. })
        ));
    }
}
