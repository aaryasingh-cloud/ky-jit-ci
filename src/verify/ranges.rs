//! Range / Bounds Verifier — BASELINE.md Phase 4.4 (`src/verify/ranges.rs`).
//!
//! Independent re-check of the numeric facts a transform relies on (F3: a
//! valid fact is not automatically a valid rewrite — the checker replays the
//! approved rules). Two checks, both deterministic (blocks and instructions
//! are iterated in `BTreeMap`/block order, so the first violation reported
//! is deterministic):
//!
//! 1. **Overflow** — for `CheckedAdd`/`CheckedMul` whose operands both carry
//!    an `IntRange` fact, the verifier recomputes the result interval from
//!    the operand intervals (all four corners for multiplication) and
//!    rejects the instruction when the interval can leave `i64`
//!    ([`RangeError::Overflow`]). Unboxing such an op without the check would
//!    silently wrap instead of trapping.
//! 2. **Out-of-bounds** — for every element access (`LoadElem`, `StoreElem`,
//!    `TypedArrayLoad`, `TypedArrayStore`) the index must carry an
//!    `IntRange(idx, lo, hi)` fact with `lo >= 0` (the emitter traps on the
//!    *unsigned* `index >= length`, so a negative low end is never provably
//!    safe — the same rule as `opt/bce.rs::guard_is_redundant`) and an
//!    `InBounds(idx, blo, bhi)` fact whose proven-valid access interval
//!    contains `[lo, hi]`. The `InBounds` payload is **half-open**
//!    (`ir::facts::grammar`: `value ∈ [lo, hi)`), so containment is
//!    `blo <= lo && hi < bhi`: an index interval whose upper end *reaches*
//!    the payload's exclusive end is exactly the `index >= length` trap the
//!    emitter emits, not a proof. A missing or inconsistent fact is reported
//!    as [`RangeError::OutOfBounds`].

use crate::ir::pcssa::ids::{InstId, ValueId};
use crate::ir::pcssa::ops::PcOp;
use crate::opt::t1_numeric::T1Fact;
use crate::verify::PcssaFunction;
use std::collections::HashSet;
use std::fmt;

/// A range/bounds violation found by the verifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RangeError {
    /// A checked arithmetic op whose operand ranges can overflow `i64`.
    Overflow { inst: InstId },
    /// An element access whose index range is missing, negative, or not
    /// contained in the proven-valid `InBounds` interval.
    OutOfBounds { inst: InstId, idx: ValueId, range: (i64, i64) },
}

impl fmt::Display for RangeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RangeError::Overflow { inst } => {
                write!(f, "checked op InstId({}) can overflow i64", inst.0)
            }
            RangeError::OutOfBounds { inst, idx, range } => write!(
                f,
                "element access InstId({}) index ValueId({}) range [{}, {}] not proven in bounds",
                inst.0, idx.0, range.0, range.1
            ),
        }
    }
}

impl std::error::Error for RangeError {}

/// The `IntRange` fact for `v`, if any.
fn range_of(facts: &HashSet<T1Fact>, v: &ValueId) -> Option<(i64, i64)> {
    facts.iter().find_map(|f| match f {
        T1Fact::IntRange(x, lo, hi) if x == v => Some((*lo, *hi)),
        _ => None,
    })
}

/// The `InBounds` fact for `v`, if any.
fn bounds_of(facts: &HashSet<T1Fact>, v: &ValueId) -> Option<(u64, u64)> {
    facts.iter().find_map(|f| match f {
        T1Fact::InBounds(x, lo, hi) if x == v => Some((*lo, *hi)),
        _ => None,
    })
}

/// Verify all range/bounds facts used by element accesses and checked
/// arithmetic in `func`. `Ok(())` = every access is provably in bounds and
/// no checked op can overflow.
pub fn verify_ranges(func: &PcssaFunction, facts: &HashSet<T1Fact>) -> Result<(), RangeError> {
    for insts in func.blocks.values() {
        for &inst in insts {
            let Some(op) = func.op(inst) else { continue };
            match op {
                PcOp::CheckedAdd { a, b } => {
                    if let (Some((alo, ahi)), Some((blo, bhi))) =
                        (range_of(facts, a), range_of(facts, b))
                    {
                        if alo.checked_add(blo).is_none() || ahi.checked_add(bhi).is_none() {
                            return Err(RangeError::Overflow { inst });
                        }
                    }
                }
                PcOp::CheckedMul { a, b } => {
                    if let (Some((alo, ahi)), Some((blo, bhi))) =
                        (range_of(facts, a), range_of(facts, b))
                    {
                        let corners = [
                            alo.checked_mul(blo),
                            alo.checked_mul(bhi),
                            ahi.checked_mul(blo),
                            ahi.checked_mul(bhi),
                        ];
                        if corners.iter().any(|c| c.is_none()) {
                            return Err(RangeError::Overflow { inst });
                        }
                    }
                }
                PcOp::LoadElem { idx, .. }
                | PcOp::StoreElem { idx, .. }
                | PcOp::TypedArrayLoad { idx, .. }
                | PcOp::TypedArrayStore { idx, .. } => {
                    verify_index(inst, *idx, facts)?;
                }
                _ => {}
            }
        }
    }
    Ok(())
}

/// Check one element-access index against the fact set.
///
/// The `InBounds` payload is half-open (`grammar.rs`: `value ∈ [lo, hi)`),
/// so the *inclusive* `IntRange` interval must sit strictly below the
/// payload's exclusive end. Reading `hi` as inclusive here would admit
/// `InBounds(v, 0, len)` for an index interval that reaches `len` — the
/// forged boundary claim the producer's strictness alone keeps out today
/// (finding F3: the checker must refuse it on its own).
fn verify_index(inst: InstId, idx: ValueId, facts: &HashSet<T1Fact>) -> Result<(), RangeError> {
    let Some((lo, hi)) = range_of(facts, &idx) else {
        return Err(RangeError::OutOfBounds { inst, idx, range: (i64::MIN, i64::MAX) });
    };
    // Unsigned-trap semantics (opt/bce.rs): a negative or empty low end is
    // never provably safe.
    if lo < 0 || lo > hi {
        return Err(RangeError::OutOfBounds { inst, idx, range: (lo, hi) });
    }
    let Some((blo, bhi)) = bounds_of(facts, &idx) else {
        return Err(RangeError::OutOfBounds { inst, idx, range: (lo, hi) });
    };
    // Half-open payload: `blo <= lo && hi < bhi`. `hi == bhi` is the
    // `index >= length` trap, and an empty payload (`blo >= bhi`) proves
    // nothing. `lo >= 0` and `lo <= hi` hold here, so the u64 casts are
    // lossless.
    if blo >= bhi || (lo as u64) < blo || (hi as u64) >= bhi {
        return Err(RangeError::OutOfBounds { inst, idx, range: (lo, hi) });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::pcssa::block::Terminator;
    use crate::ir::pcssa::ids::BlockId;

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

    /// In-bounds element access + non-overflowing checked add: accepted.
    ///
    /// The `InBounds` payload is half-open, so an index interval `[0, 9]`
    /// is licensed by `InBounds(idx, 0, 10)` — the payload's exclusive end
    /// is one past the last index the interval can name.
    #[test]
    fn verify_ranges_accepts_in_bounds_access() {
        let f = func(vec![
            (InstId(0), PcOp::LoadElem { arr: ValueId(0), idx: ValueId(1) }),
            (InstId(1), PcOp::CheckedAdd { a: ValueId(2), b: ValueId(3) }),
        ]);
        let fs = facts(&[
            T1Fact::IntRange(ValueId(1), 0, 9),
            T1Fact::InBounds(ValueId(1), 0, 10),
            T1Fact::IntRange(ValueId(2), -100, 100),
            T1Fact::IntRange(ValueId(3), -100, 100),
        ]);
        assert!(verify_ranges(&f, &fs).is_ok());
    }

    /// Index range exceeding the proven-valid interval: OutOfBounds.
    #[test]
    fn verify_ranges_rejects_out_of_bounds_index() {
        let f = func(vec![(
            InstId(0),
            PcOp::TypedArrayStore { arr: ValueId(0), idx: ValueId(1), val: ValueId(2) },
        )]);
        let fs = facts(&[
            T1Fact::IntRange(ValueId(1), 0, 10),
            T1Fact::InBounds(ValueId(1), 0, 9),
        ]);
        let err = verify_ranges(&f, &fs).unwrap_err();
        assert_eq!(
            err,
            RangeError::OutOfBounds { inst: InstId(0), idx: ValueId(1), range: (0, 10) }
        );
    }

    /// The forged boundary claim: an index interval whose upper end *reaches*
    /// the payload's exclusive end. `InBounds(v, 0, 10)` claims `v ∈ [0, 10)`,
    /// so an interval that can name `10` is not licensed — reading the
    /// payload `hi` as inclusive would let it through (F3).
    #[test]
    fn verify_ranges_rejects_an_index_that_reaches_the_exclusive_end() {
        let f = func(vec![(
            InstId(0),
            PcOp::TypedArrayLoad { arr: ValueId(0), idx: ValueId(1) },
        )]);
        // Interval [0, 10] against the half-open payload [0, 10): index 10
        // is the `index >= length` trap.
        let fs = facts(&[
            T1Fact::IntRange(ValueId(1), 0, 10),
            T1Fact::InBounds(ValueId(1), 0, 10),
        ]);
        let err = verify_ranges(&f, &fs).unwrap_err();
        assert_eq!(
            err,
            RangeError::OutOfBounds { inst: InstId(0), idx: ValueId(1), range: (0, 10) }
        );
        // A single-point interval sitting exactly on the exclusive end is
        // the same forgery in its narrowest form (`v == len`).
        let fs = facts(&[
            T1Fact::IntRange(ValueId(1), 10, 10),
            T1Fact::InBounds(ValueId(1), 0, 10),
        ]);
        assert!(verify_ranges(&f, &fs).is_err());
        // …and the empty payload proves nothing at all.
        let fs = facts(&[
            T1Fact::IntRange(ValueId(1), 0, 4),
            T1Fact::InBounds(ValueId(1), 5, 5),
        ]);
        assert!(verify_ranges(&f, &fs).is_err());
    }

    /// A negative low end is never provably safe (the emitter traps on the
    /// unsigned compare), whatever the payload says.
    #[test]
    fn verify_ranges_rejects_a_negative_index() {
        let f = func(vec![(
            InstId(0),
            PcOp::TypedArrayLoad { arr: ValueId(0), idx: ValueId(1) },
        )]);
        let fs = facts(&[
            T1Fact::IntRange(ValueId(1), -1, 5),
            T1Fact::InBounds(ValueId(1), 0, 8),
        ]);
        let err = verify_ranges(&f, &fs).unwrap_err();
        assert_eq!(
            err,
            RangeError::OutOfBounds { inst: InstId(0), idx: ValueId(1), range: (-1, 5) }
        );
    }

    /// An index interval wholly above the proven extent (`idx > len`).
    #[test]
    fn verify_ranges_rejects_an_index_above_the_proven_extent() {
        let f = func(vec![(
            InstId(0),
            PcOp::TypedArrayLoad { arr: ValueId(0), idx: ValueId(1) },
        )]);
        let fs = facts(&[
            T1Fact::IntRange(ValueId(1), 12, 20),
            T1Fact::InBounds(ValueId(1), 0, 8),
        ]);
        let err = verify_ranges(&f, &fs).unwrap_err();
        assert_eq!(
            err,
            RangeError::OutOfBounds { inst: InstId(0), idx: ValueId(1), range: (12, 20) }
        );
    }

    /// Missing InBounds fact, and a checked add that can overflow i64.
    #[test]
    fn verify_ranges_rejects_missing_bounds_and_overflow() {
        let f = func(vec![
            (InstId(0), PcOp::StoreElem { arr: ValueId(0), idx: ValueId(1), val: ValueId(2) }),
            (InstId(1), PcOp::CheckedAdd { a: ValueId(3), b: ValueId(4) }),
        ]);
        // No InBounds for the index -> OutOfBounds on InstId(0) (first error).
        let fs = facts(&[T1Fact::IntRange(ValueId(1), 0, 5)]);
        let err = verify_ranges(&f, &fs).unwrap_err();
        assert!(matches!(err, RangeError::OutOfBounds { inst: InstId(0), .. }));
        // With bounds present, the overflowing CheckedAdd is rejected.
        let fs2 = facts(&[
            T1Fact::IntRange(ValueId(1), 0, 5),
            T1Fact::InBounds(ValueId(1), 0, 9),
            T1Fact::IntRange(ValueId(3), i64::MAX, i64::MAX),
            T1Fact::IntRange(ValueId(4), 1, 1),
        ]);
        let err2 = verify_ranges(&f, &fs2).unwrap_err();
        assert_eq!(err2, RangeError::Overflow { inst: InstId(1) });
    }
}
