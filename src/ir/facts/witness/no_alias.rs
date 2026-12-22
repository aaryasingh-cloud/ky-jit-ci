//! Witness checker for [`Fact::NoAlias`] — the two values do not alias (no
//! common abstract location), so accesses to one cannot be observed through
//! the other.
//!
//! Independent re-derivation: a value aliases itself (malformed), and two
//! values defined by the *same* instruction cannot be distinct (contradiction
//! under the unique-definition invariant). Two distinct allocations (or two
//! distinct non-heap constants) provably do not alias. Anything involving
//! loads, calls, params, φ-nodes or heap constants (string literals may be
//! the same interned object) may alias and is not witnessed (fail closed).

use super::{
    contradicted, def_inst, def_op, malformed, not_witnessed, subject_defined, WitnessContext,
    WitnessError,
};
use crate::ir::facts::grammar::Fact;
use crate::ir::pcssa::ops::{PcConst, PcOp};

/// Does `op` provably produce a fresh, distinct heap location?
fn is_allocation(op: &PcOp) -> bool {
    matches!(op, PcOp::Alloc { .. } | PcOp::AllocArray { .. })
}

/// Is `op` a constant whose result is provably **not** a heap location?
/// `PcConst::Str` is excluded: a string literal is a heap value, and two
/// equal literals may be the *same* interned object — so two string
/// constants are not witnessed as mutually non-aliasing (fail closed).
fn is_scalar_const(op: &PcOp) -> bool {
    matches!(
        op,
        PcOp::Const { val: PcConst::Int(_) }
            | PcOp::Const { val: PcConst::Float(_) }
            | PcOp::Const { val: PcConst::Bool(_) }
            | PcOp::Const { val: PcConst::Null }
            | PcOp::Const { val: PcConst::Undefined }
    )
}

/// Is `op` a value-producing op whose result location is not statically known?
fn is_opaque(op: &PcOp) -> bool {
    matches!(
        op,
        PcOp::Load { .. }
            | PcOp::LoadElem { .. }
            | PcOp::TypedArrayLoad { .. }
            | PcOp::GetProp { .. }
            | PcOp::Call { .. }
            | PcOp::Phi { .. }
            | PcOp::Param { .. }
    )
}

/// Independently witness `Fact::NoAlias(a, b)`.
pub fn check_no_alias(fact: &Fact, ctx: &WitnessContext) -> Result<(), WitnessError> {
    let (a, b) = match fact {
        Fact::NoAlias(a, b) => (*a, *b),
        _ => return Err(malformed(fact, "expected Fact::NoAlias")),
    };
    if a == b {
        return Err(malformed(fact, "a value trivially aliases itself"));
    }
    if !subject_defined(ctx, a) || !subject_defined(ctx, b) {
        return Err(not_witnessed(fact));
    }
    // Unique-definition invariant: two distinct values cannot share a def.
    let da = def_inst(ctx, a);
    let db = def_inst(ctx, b);
    if da.is_some() && da == db {
        return Err(contradicted(
            fact,
            "both values are defined by the same instruction",
        ));
    }
    match (def_op(ctx, a), def_op(ctx, b)) {
        (Some(op_a), Some(op_b)) if is_allocation(op_a) && is_allocation(op_b) => Ok(()),
        (Some(op_a), Some(op_b)) if is_scalar_const(op_a) && is_scalar_const(op_b) => Ok(()),
        (Some(op_a), Some(op_b)) if is_opaque(op_a) || is_opaque(op_b) => {
            Err(not_witnessed(fact))
        }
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
    use crate::ir::pcssa::ops::PcConst;
    use std::collections::HashMap;

    #[test]
    fn test_no_alias_witnessed() {
        let effects: HashMap<InstId, EffectSummary> = HashMap::new();
        let doms = DominatorTree::new();
        // Two distinct allocations never alias.
        let f = func(
            &[
                (InstId(0), PcOp::Alloc { size: ValueId(9) }),
                (InstId(1), PcOp::Alloc { size: ValueId(9) }),
            ],
            &[(ValueId(1), InstId(0)), (ValueId(2), InstId(1))],
        );
        let ctx = WitnessContext::new(&f, &effects, &doms);
        assert!(check_no_alias(&Fact::NoAlias(ValueId(1), ValueId(2)), &ctx).is_ok());
        // Two distinct constants (scalars) never alias.
        let f2 = func(
            &[
                (InstId(0), PcOp::Const { val: PcConst::Int(1) }),
                (InstId(1), PcOp::Const { val: PcConst::Int(2) }),
            ],
            &[(ValueId(1), InstId(0)), (ValueId(2), InstId(1))],
        );
        let ctx2 = WitnessContext::new(&f2, &effects, &doms);
        assert!(check_no_alias(&Fact::NoAlias(ValueId(1), ValueId(2)), &ctx2).is_ok());
    }

    #[test]
    fn test_no_alias_rejected() {
        let effects: HashMap<InstId, EffectSummary> = HashMap::new();
        let doms = DominatorTree::new();
        // A load result may alias anything -> NotWitnessed.
        let f = func(
            &[
                (InstId(0), PcOp::Alloc { size: ValueId(9) }),
                (InstId(1), PcOp::Load { addr: ValueId(8), offset: 0 }),
            ],
            &[(ValueId(1), InstId(0)), (ValueId(2), InstId(1))],
        );
        let ctx = WitnessContext::new(&f, &effects, &doms);
        assert!(matches!(
            check_no_alias(&Fact::NoAlias(ValueId(1), ValueId(2)), &ctx),
            Err(WitnessError::NotWitnessed { .. })
        ));
        // Same defining instruction for two distinct values -> Contradicted.
        let f2 = func(
            &[(InstId(0), PcOp::Alloc { size: ValueId(9) })],
            &[(ValueId(1), InstId(0)), (ValueId(2), InstId(0))],
        );
        let ctx2 = WitnessContext::new(&f2, &effects, &doms);
        assert!(matches!(
            check_no_alias(&Fact::NoAlias(ValueId(1), ValueId(2)), &ctx2),
            Err(WitnessError::Contradicted { .. })
        ));
    }

    #[test]
    fn test_malformed_fact_rejected() {
        let f = func(&[], &[]);
        let effects: HashMap<InstId, EffectSummary> = HashMap::new();
        let doms = DominatorTree::new();
        let ctx = WitnessContext::new(&f, &effects, &doms);
        // Self-alias -> Malformed.
        assert!(matches!(
            check_no_alias(&Fact::NoAlias(ValueId(1), ValueId(1)), &ctx),
            Err(WitnessError::Malformed { .. })
        ));
        // Wrong variant -> Malformed.
        assert!(matches!(
            check_no_alias(&Fact::NonNull(ValueId(1)), &ctx),
            Err(WitnessError::Malformed { .. })
        ));
        // Undefined subject -> NotWitnessed.
        assert!(matches!(
            check_no_alias(&Fact::NoAlias(ValueId(1), ValueId(99)), &ctx),
            Err(WitnessError::NotWitnessed { .. })
        ));
    }

    // ---- fail-closed coverage: every unprovable pair is NotWitnessed ----
    #[test]
    fn test_no_alias_rejects_every_opaque_subject() {
        // Parameters, φ-nodes, call results, property loads and element loads
        // may all denote the same object: none is witnessed.
        let cases: Vec<PcOp> = vec![
            PcOp::Param { idx: 0 },
            PcOp::Phi { operands: vec![ValueId(50)] },
            PcOp::Call { callee: ValueId(50), args: vec![] },
            PcOp::GetProp { obj: ValueId(50), key: ValueId(51) },
            PcOp::LoadElem { arr: ValueId(50), idx: ValueId(51) },
            PcOp::TypedArrayLoad { arr: ValueId(50), idx: ValueId(51) },
            PcOp::Load { addr: ValueId(50), offset: 0 },
        ];
        for op in &cases {
            let f = func(
                &[(InstId(0), op.clone()), (InstId(1), PcOp::Alloc { size: ValueId(9) })],
                &[(ValueId(1), InstId(0)), (ValueId(2), InstId(1))],
            );
            let effects: HashMap<InstId, EffectSummary> = HashMap::new();
            let doms = DominatorTree::new();
            let ctx = WitnessContext::new(&f, &effects, &doms);
            assert!(
                matches!(
                    check_no_alias(&Fact::NoAlias(ValueId(1), ValueId(2)), &ctx),
                    Err(WitnessError::NotWitnessed { .. })
                ),
                "subject defined by {:?} must not be witnessed as non-aliasing",
                op
            );
        }
    }

    #[test]
    fn test_no_alias_rejects_heap_constants() {
        // Two string literals may be the same interned heap object.
        let f = func(
            &[
                (InstId(0), PcOp::Const { val: PcConst::Str("x".into()) }),
                (InstId(1), PcOp::Const { val: PcConst::Str("x".into()) }),
            ],
            &[(ValueId(1), InstId(0)), (ValueId(2), InstId(1))],
        );
        let effects: HashMap<InstId, EffectSummary> = HashMap::new();
        let doms = DominatorTree::new();
        let ctx = WitnessContext::new(&f, &effects, &doms);
        assert!(matches!(
            check_no_alias(&Fact::NoAlias(ValueId(1), ValueId(2)), &ctx),
            Err(WitnessError::NotWitnessed { .. })
        ));
        // A heap constant against an allocation is not witnessed either.
        let f2 = func(
            &[
                (InstId(0), PcOp::Const { val: PcConst::Str("x".into()) }),
                (InstId(1), PcOp::Alloc { size: ValueId(9) }),
            ],
            &[(ValueId(1), InstId(0)), (ValueId(2), InstId(1))],
        );
        let ctx2 = WitnessContext::new(&f2, &effects, &doms);
        assert!(matches!(
            check_no_alias(&Fact::NoAlias(ValueId(1), ValueId(2)), &ctx2),
            Err(WitnessError::NotWitnessed { .. })
        ));
    }

    #[test]
    fn test_no_alias_witnesses_distinct_arrays_and_scalar_consts() {
        // Two distinct array allocations never alias.
        let f = func(
            &[
                (InstId(0), PcOp::AllocArray { len: ValueId(9) }),
                (InstId(1), PcOp::AllocArray { len: ValueId(9) }),
            ],
            &[(ValueId(1), InstId(0)), (ValueId(2), InstId(1))],
        );
        let effects: HashMap<InstId, EffectSummary> = HashMap::new();
        let doms = DominatorTree::new();
        let ctx = WitnessContext::new(&f, &effects, &doms);
        assert!(check_no_alias(&Fact::NoAlias(ValueId(1), ValueId(2)), &ctx).is_ok());
        // Non-heap constants (null/undefined) never alias.
        let f2 = func(
            &[
                (InstId(0), PcOp::Const { val: PcConst::Null }),
                (InstId(1), PcOp::Const { val: PcConst::Undefined }),
            ],
            &[(ValueId(1), InstId(0)), (ValueId(2), InstId(1))],
        );
        let ctx2 = WitnessContext::new(&f2, &effects, &doms);
        assert!(check_no_alias(&Fact::NoAlias(ValueId(1), ValueId(2)), &ctx2).is_ok());
    }
}
