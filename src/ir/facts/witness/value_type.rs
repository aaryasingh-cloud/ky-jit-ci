//! Witness checker for [`Fact::ValueType`] — the value has exactly type `ty`
//! (the type lattice IS the proof, Part 2).
//!
//! Independent re-derivation: the claimed type must be *consistent* with the
//! natural type of the subject's defining op. A claim the defining op
//! disproves (e.g. `Bool` for an integer constant, `ArrayObject` for a null
//! constant) is a contradiction; ops whose result type is not statically
//! known (loads, calls, params, φ-nodes) are not witnessed (fail closed).

use super::{
    contradicted, def_op, malformed, not_witnessed, subject_defined, WitnessContext, WitnessError,
};
use crate::ir::facts::grammar::Fact;
use crate::ir::pcssa::ops::{PcConst, PcOp};
use crate::ir::types::{ElemKind, Type};

/// The natural type produced by `op`, or `None` when not statically known.
fn natural_type(op: &PcOp) -> Option<Type> {
    match op {
        PcOp::Alloc { .. } => Some(Type::GenericObject),
        PcOp::AllocArray { .. } => Some(Type::ArrayObject(ElemKind::PackedObject)),
        PcOp::Const { val } => match val {
            PcConst::Int(_) => Some(Type::I64 { range: None }),
            PcConst::Float(_) => Some(Type::F64),
            PcConst::Str(_) => Some(Type::Latin1String),
            PcConst::Bool(_) => Some(Type::Bool),
            PcConst::Null => Some(Type::Null),
            PcConst::Undefined => Some(Type::Undefined),
        },
        PcOp::Add { .. }
        | PcOp::Sub { .. }
        | PcOp::Mul { .. }
        | PcOp::Div { .. }
        | PcOp::Mod { .. }
        | PcOp::Neg { .. } => Some(Type::F64),
        PcOp::CheckedAdd { .. } | PcOp::CheckedMul { .. } | PcOp::ArrayLength { .. } => {
            Some(Type::I64 { range: None })
        }
        PcOp::Eq { .. }
        | PcOp::Ne { .. }
        | PcOp::Lt { .. }
        | PcOp::Le { .. }
        | PcOp::Gt { .. }
        | PcOp::Ge { .. } => Some(Type::Bool),
        _ => None,
    }
}

/// Is `claimed` consistent with the defining op's natural type `nat`?
/// Top claims are always consistent; refinements (shape over generic object,
/// element kind over array, numeric over numeric) are consistent.
fn compatible(claimed: &Type, nat: &Type) -> bool {
    if claimed == &Type::Top {
        return true;
    }
    if claimed == &Type::JxValue {
        // JxValue is the any-value top in practice.
        return true;
    }
    match (claimed, nat) {
        (Type::ArrayObject(_), Type::ArrayObject(_)) => true,
        (Type::ShapeObject(s), Type::ShapeObject(t)) => s == t,
        (Type::ShapeObject(_) | Type::ShapeUnion(_), Type::GenericObject) => true,
        (Type::GenericObject, Type::ShapeObject(_) | Type::ShapeUnion(_) | Type::GenericObject) => {
            true
        }
        _ if claimed.is_numeric() && nat.is_numeric() => true,
        (Type::Bool, Type::Bool) => true,
        _ if claimed.is_string() && nat.is_string() => true,
        (Type::Null, Type::Null) => true,
        (Type::Undefined, Type::Undefined) => true,
        _ => claimed == nat,
    }
}

/// Independently witness `Fact::ValueType(v, ty)`.
pub fn check_value_type(fact: &Fact, ctx: &WitnessContext) -> Result<(), WitnessError> {
    let (v, ty) = match fact {
        Fact::ValueType(v, ty) => (*v, ty),
        _ => return Err(malformed(fact, "expected Fact::ValueType")),
    };
    if !subject_defined(ctx, v) {
        return Err(not_witnessed(fact));
    }
    let op = match def_op(ctx, v) {
        Some(op) => op,
        None => return Err(not_witnessed(fact)),
    };
    let nat = match natural_type(op) {
        Some(nat) => nat,
        // Load/call/param/φ: result type not statically known — fail closed.
        None => return Err(not_witnessed(fact)),
    };
    if compatible(ty, &nat) {
        Ok(())
    } else {
        Err(contradicted(
            fact,
            format!(
                "claimed type {:?} contradicts the defining op's natural type {:?}",
                ty, nat
            ),
        ))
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
    fn test_value_type_witnessed() {
        let effects: HashMap<InstId, EffectSummary> = HashMap::new();
        let doms = DominatorTree::new();
        // AllocArray naturally produces an array; any element kind refines it.
        let f = func(
            &[(InstId(0), PcOp::AllocArray { len: ValueId(9) })],
            &[(ValueId(1), InstId(0))],
        );
        let ctx = WitnessContext::new(&f, &effects, &doms);
        assert!(check_value_type(
            &Fact::ValueType(ValueId(1), Type::ArrayObject(ElemKind::PackedDouble)),
            &ctx
        )
        .is_ok());
        // An integer constant claimed as I64 is exact.
        let f2 = func(
            &[(InstId(0), PcOp::Const { val: PcConst::Int(3) })],
            &[(ValueId(1), InstId(0))],
        );
        let ctx2 = WitnessContext::new(&f2, &effects, &doms);
        assert!(check_value_type(&Fact::ValueType(ValueId(1), Type::I64 { range: None }), &ctx2).is_ok());
    }

    #[test]
    fn test_value_type_rejected() {
        let effects: HashMap<InstId, EffectSummary> = HashMap::new();
        let doms = DominatorTree::new();
        // Claiming Bool for an integer constant is contradicted.
        let f = func(
            &[(InstId(0), PcOp::Const { val: PcConst::Int(3) })],
            &[(ValueId(1), InstId(0))],
        );
        let ctx = WitnessContext::new(&f, &effects, &doms);
        assert!(matches!(
            check_value_type(&Fact::ValueType(ValueId(1), Type::Bool), &ctx),
            Err(WitnessError::Contradicted { .. })
        ));
        // A load result's type is not statically known -> NotWitnessed.
        let f2 = func(
            &[(InstId(0), PcOp::Load { addr: ValueId(8), offset: 0 })],
            &[(ValueId(1), InstId(0))],
        );
        let ctx2 = WitnessContext::new(&f2, &effects, &doms);
        assert!(matches!(
            check_value_type(&Fact::ValueType(ValueId(1), Type::F64), &ctx2),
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
            check_value_type(&Fact::NonNull(ValueId(1)), &ctx),
            Err(WitnessError::Malformed { .. })
        ));
        assert!(matches!(
            check_value_type(&Fact::ValueType(ValueId(99), Type::F64), &ctx),
            Err(WitnessError::NotWitnessed { .. })
        ));
    }
}
