//! Shape / Property Verifier — BASELINE.md Phase 4.4 (`src/verify/shapes.rs`).
//!
//! Independent re-check of the shape facts behind specialized property ops
//! (F3/F5: a property fast path is only as good as the guard recipe behind
//! it, and the verifier — not the producer — confirms the facts exist).
//! Deterministic: blocks and instructions are iterated in `BTreeMap`/block
//! order.
//!
//! Checks:
//! 1. **ShapeMismatch** — every property/element op needs a `NonNull`
//!    fact on its receiver, and property ops additionally need a shape fact
//!    (`ExactType` or `TypedArrayKind`) to guard on; typed-array element ops
//!    need `NonNull` + `TypedArrayKind` on the receiver.
//! 2. **DescriptorInvalid** — a named-property *store* (`SetProp`) onto a
//!    receiver whose proven type is a typed array has no writable static
//!    descriptor (the element kind is fixed), so the store cannot be
//!    specialized to a direct offset.

use crate::ir::pcssa::ids::InstId;
use crate::ir::pcssa::ops::PcOp;
use crate::opt::t1_numeric::T1Fact;
use crate::verify::PcssaFunction;
use std::collections::HashSet;
use std::fmt;

/// A shape/property violation found by the verifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShapeError {
    /// The receiver lacks the NonNull/shape fact its op requires.
    ShapeMismatch { inst: InstId },
    /// A store whose receiver's descriptor cannot be proven writable.
    DescriptorInvalid { inst: InstId },
}

impl fmt::Display for ShapeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ShapeError::ShapeMismatch { inst } => {
                write!(f, "InstId({}) receiver missing NonNull/shape fact", inst.0)
            }
            ShapeError::DescriptorInvalid { inst } => {
                write!(f, "InstId({}) store has no provably writable descriptor", inst.0)
            }
        }
    }
}

impl std::error::Error for ShapeError {}

/// Typed-array kind names (mirrors `T1Fact::TypedArrayKind` payloads).
fn is_typed_array_kind(k: &str) -> bool {
    matches!(
        k,
        "Float64Array"
            | "Float32Array"
            | "Int32Array"
            | "Uint32Array"
            | "Int16Array"
            | "Uint16Array"
            | "Int8Array"
            | "Uint8Array"
            | "Uint8ClampedArray"
            | "BigInt64Array"
            | "BigUint64Array"
    )
}

/// Whether `facts` carry a shape fact (`ExactType`/`TypedArrayKind`) for `v`.
fn has_shape_fact(facts: &HashSet<T1Fact>, v: &crate::ir::pcssa::ids::ValueId) -> bool {
    facts
        .iter()
        .any(|f| matches!(f, T1Fact::ExactType(x, _) | T1Fact::TypedArrayKind(x, _) if x == v))
}

/// Whether `facts` prove `v` to be a typed array.
fn is_typed_array(facts: &HashSet<T1Fact>, v: &crate::ir::pcssa::ids::ValueId) -> bool {
    facts.iter().any(|f| match f {
        T1Fact::TypedArrayKind(x, _) => x == v,
        T1Fact::ExactType(x, k) => x == v && is_typed_array_kind(k),
        _ => false,
    })
}

/// Verify the shape facts behind every property/element op in `func`.
/// `Ok(())` = every specialized op has its required receiver facts.
pub fn verify_shapes(func: &PcssaFunction, facts: &HashSet<T1Fact>) -> Result<(), ShapeError> {
    for insts in func.blocks.values() {
        for &inst in insts {
            let Some(op) = func.op(inst) else { continue };
            match op {
                PcOp::GetProp { obj, .. } | PcOp::SetProp { obj, .. } => {
                    if !facts.contains(&T1Fact::NonNull(*obj)) || !has_shape_fact(facts, obj) {
                        return Err(ShapeError::ShapeMismatch { inst });
                    }
                    // A named-property store onto a typed-array receiver has no
                    // writable static descriptor.
                    if matches!(op, PcOp::SetProp { .. }) && is_typed_array(facts, obj) {
                        return Err(ShapeError::DescriptorInvalid { inst });
                    }
                }
                PcOp::TypedArrayLoad { arr, .. } | PcOp::TypedArrayStore { arr, .. } => {
                    let ok = facts.contains(&T1Fact::NonNull(*arr))
                        && facts
                            .iter()
                            .any(|f| matches!(f, T1Fact::TypedArrayKind(x, _) if x == arr));
                    if !ok {
                        return Err(ShapeError::ShapeMismatch { inst });
                    }
                }
                PcOp::LoadElem { arr, .. } | PcOp::StoreElem { arr, .. } => {
                    if !facts.contains(&T1Fact::NonNull(*arr)) {
                        return Err(ShapeError::ShapeMismatch { inst });
                    }
                }
                _ => {}
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::pcssa::block::Terminator;
    use crate::ir::pcssa::ids::{BlockId, ValueId};

    fn func(insts: Vec<(InstId, PcOp)>) -> PcssaFunction {
        let mut f = PcssaFunction::new(BlockId(0));
        f.blocks.insert(BlockId(0), insts.iter().map(|(i, _)| *i).collect());
        for (i, op) in insts {
            f.insts.insert(i, op);
        }
        f.terminators.insert(BlockId(0), Terminator::Return { value: None });
        f
    }

    fn facts(fs: &[T1Fact]) -> HashSet<T1Fact> {
        fs.iter().copied().collect()
    }

    /// Property load with NonNull + ExactType facts on the receiver: accepted.
    #[test]
    fn verify_shapes_accepts_guarded_property_load() {
        let f = func(vec![(
            InstId(0),
            PcOp::GetProp { obj: ValueId(0), key: ValueId(1) },
        )]);
        let fs = facts(&[
            T1Fact::NonNull(ValueId(0)),
            T1Fact::ExactType(ValueId(0), "Object"),
        ]);
        assert!(verify_shapes(&f, &fs).is_ok());
    }

    /// Receiver without a NonNull fact: ShapeMismatch.
    #[test]
    fn verify_shapes_rejects_missing_nonnull() {
        let f = func(vec![(
            InstId(0),
            PcOp::TypedArrayLoad { arr: ValueId(0), idx: ValueId(1) },
        )]);
        // Only TypedArrayKind, no NonNull.
        let fs = facts(&[T1Fact::TypedArrayKind(ValueId(0), "Float64Array")]);
        let err = verify_shapes(&f, &fs).unwrap_err();
        assert_eq!(err, ShapeError::ShapeMismatch { inst: InstId(0) });
    }

    /// Named-property store onto a typed-array receiver: DescriptorInvalid.
    #[test]
    fn verify_shapes_rejects_store_on_typed_array() {
        let f = func(vec![(
            InstId(0),
            PcOp::SetProp { obj: ValueId(0), key: ValueId(1), val: ValueId(2) },
        )]);
        let fs = facts(&[
            T1Fact::NonNull(ValueId(0)),
            T1Fact::TypedArrayKind(ValueId(0), "Float64Array"),
        ]);
        let err = verify_shapes(&f, &fs).unwrap_err();
        assert_eq!(err, ShapeError::DescriptorInvalid { inst: InstId(0) });
    }
}
