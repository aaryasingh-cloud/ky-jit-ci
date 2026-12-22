//! Stable Backing Verifier — BASELINE.md Phase 4.4 (`src/verify/backing.rs`).
//!
//! Independent re-check of `StableBacking` claims for typed-array accesses
//! (F3: the fact must survive every detach/resize/reentrancy path). For
//! every `TypedArrayLoad`/`TypedArrayStore` in `func`:
//!
//! 1. **MayDetach** — the receiver must carry `StableBacking(arr)` and
//!    `NonNull(arr)` facts; without them the backing store may be detached
//!    (or the receiver null) at the access.
//! 2. **ReentrantInvalidator** — any `Call` earlier in the same block may
//!    re-enter user code, which can detach or resize the backing
//!    (`facts_invalidated_by_unknown_call`, A8.5).
//! 3. **MayResize** — any earlier `StoreElem`/`TypedArrayStore`/`SetProp`
//!    on the *same* array may grow or reconfigure the backing.
//!
//! Iteration is in block/instruction order, so the first violation reported
//! is deterministic.

use crate::ir::pcssa::ids::InstId;
use crate::ir::pcssa::ops::PcOp;
use crate::opt::t1_numeric::T1Fact;
use crate::verify::PcssaFunction;
use std::collections::HashSet;
use std::fmt;

/// A stable-backing violation found by the verifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackingError {
    /// No `StableBacking`/`NonNull` witness for the receiver.
    MayDetach { inst: InstId },
    /// The backing may be resized/reconfigured before the access.
    MayResize { inst: InstId },
    /// A call before the access may re-enter and invalidate the backing.
    ReentrantInvalidator { inst: InstId },
}

impl fmt::Display for BackingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BackingError::MayDetach { inst } => {
                write!(f, "typed-array access InstId({}) lacks StableBacking/NonNull", inst.0)
            }
            BackingError::MayResize { inst } => {
                write!(f, "backing may be resized before InstId({})", inst.0)
            }
            BackingError::ReentrantInvalidator { inst } => {
                write!(f, "re-entrant call InstId({}) may invalidate the backing", inst.0)
            }
        }
    }
}

impl std::error::Error for BackingError {}

/// Verify that every typed-array access in `func` has a stable backing:
/// the `StableBacking` + `NonNull` facts exist and no earlier instruction in
/// the block can detach, resize, or re-entrantly invalidate the backing.
/// `Ok(())` = all typed-array accesses are backed by a proven-stable store.
pub fn verify_stable_backing(
    func: &PcssaFunction,
    facts: &HashSet<T1Fact>,
) -> Result<(), BackingError> {
    for insts in func.blocks.values() {
        for (pos, &inst) in insts.iter().enumerate() {
            let Some(op) = func.op(inst) else { continue };
            let arr = match op {
                PcOp::TypedArrayLoad { arr, .. } | PcOp::TypedArrayStore { arr, .. } => *arr,
                _ => continue,
            };
            // (1) The backing must be proven stable and the receiver non-null.
            let stable =
                facts.contains(&T1Fact::StableBacking(arr)) && facts.contains(&T1Fact::NonNull(arr));
            if !stable {
                return Err(BackingError::MayDetach { inst });
            }
            // (2) No earlier instruction in the block may re-enter or write
            // the array's elements/fields.
            for &prev in &insts[..pos] {
                let Some(p_op) = func.op(prev) else { continue };
                match p_op {
                    PcOp::Call { .. } => {
                        return Err(BackingError::ReentrantInvalidator { inst: prev });
                    }
                    PcOp::StoreElem { arr: a, .. } | PcOp::TypedArrayStore { arr: a, .. }
                        if *a == arr =>
                    {
                        return Err(BackingError::MayResize { inst: prev });
                    }
                    PcOp::SetProp { obj, .. } if *obj == arr => {
                        return Err(BackingError::MayResize { inst: prev });
                    }
                    _ => {}
                }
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

    fn good_facts() -> HashSet<T1Fact> {
        facts(&[
            T1Fact::NonNull(ValueId(0)),
            T1Fact::StableBacking(ValueId(0)),
            T1Fact::TypedArrayKind(ValueId(0), "Float64Array"),
        ])
    }

    /// Typed-array load with StableBacking + NonNull and no prior insts.
    #[test]
    fn verify_stable_backing_accepts_proven_access() {
        let f = func(vec![(
            InstId(0),
            PcOp::TypedArrayLoad { arr: ValueId(0), idx: ValueId(1) },
        )]);
        assert!(verify_stable_backing(&f, &good_facts()).is_ok());
    }

    /// Missing StableBacking fact: MayDetach.
    #[test]
    fn verify_stable_backing_rejects_missing_fact() {
        let f = func(vec![(
            InstId(0),
            PcOp::TypedArrayStore { arr: ValueId(0), idx: ValueId(1), val: ValueId(2) },
        )]);
        let fs = facts(&[T1Fact::NonNull(ValueId(0))]);
        let err = verify_stable_backing(&f, &fs).unwrap_err();
        assert_eq!(err, BackingError::MayDetach { inst: InstId(0) });
    }

    /// A call before the access (ReentrantInvalidator) and an element store
    /// on the same array before the access (MayResize).
    #[test]
    fn verify_stable_backing_rejects_reentry_and_resize() {
        let f = func(vec![
            (InstId(0), PcOp::Call { callee: ValueId(9), args: vec![] }),
            (InstId(1), PcOp::TypedArrayLoad { arr: ValueId(0), idx: ValueId(1) }),
        ]);
        let err = verify_stable_backing(&f, &good_facts()).unwrap_err();
        assert_eq!(err, BackingError::ReentrantInvalidator { inst: InstId(0) });

        let g = func(vec![
            (InstId(0), PcOp::StoreElem { arr: ValueId(0), idx: ValueId(1), val: ValueId(2) }),
            (InstId(1), PcOp::TypedArrayLoad { arr: ValueId(0), idx: ValueId(3) }),
        ]);
        let err2 = verify_stable_backing(&g, &good_facts()).unwrap_err();
        assert_eq!(err2, BackingError::MayResize { inst: InstId(0) });
    }
}
