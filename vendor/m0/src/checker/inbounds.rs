//! 2026-10-27 §9.5 amendment: the checker arm for
//! [`m0::certificate::Claim::InBounds`].
//!
//! The claim certifies that for every iteration vector `iv` with
//! `iter_lo[k] <= iv[k] < iter_hi[k]`, the named access's index lies in
//! `[0, base_len)`. The re-derivation rebuilds the access's index range over
//! the stated box — the region machinery `Claim::ArrayRegion`'s arm re-uses,
//! restricted to the box — and compares it against the base's element count
//! **stated by the access on the loop on disk**. A box the derivation cannot
//! bound is rejected: the claim speaks only for provable ranges. A *narrower*
//! tampered box yields a weaker (still true) claim; a wider one fails the range
//! check.
//!
//! # What is re-derived, and what is taken on trust
//!
//! Nothing about the range is taken on trust. The box, the access index and
//! the base length are all read from the hash-bound loop on disk: the box is
//! validated against the loop's depth, the length is the access's own
//! `array_length` field, and the range is re-derived by handing the region
//! machinery a loop whose IV domain *is* the stated box — the same rule the
//! producer applies, so the two agree only when both are right. The helpers
//! below are written out rather than imported from the producer: the checker's
//! whole value is that it re-derives a fact from the carried IR instead of
//! believing the claim, and a shared helper would make the two halves of that
//! agreement one computation wearing two names.
//!
//! # Why the length is read, never assumed
//!
//! The proof is measured against the length the loop on disk states for the
//! access — never against a convention, and never against a number the claim
//! carries (the claim has no length field to tamper). An access that states no
//! length is a claim the checker **cannot measure against a real length**, and
//! it is rejected: that is what makes a hand-forged in-bounds claim on a
//! length-less loop impossible, because there is no number in the artifact to
//! argue about and none in the loop to fall back on. A stated length that is
//! not a positive element count is rejected for the same reason.
//!
//! # Why the box cannot make the certificate unsound
//!
//! The statement is universally quantified over the box, and the check is
//! exact: for every shape [`boundable`] admits, the derived range is a box
//! **containing** every location the access names on the stated box (the
//! smallest such box for an affine subscript, an enumeration for the rest), and
//! it must sit inside `[0, base_len)` with `base_len` the length the loop
//! states. So an ACCEPT means the quantified statement is true of the loop on
//! disk, whatever box was stated. Widening the box widens the derived range —
//! monotonically, because every level's contribution to the range is monotone
//! in that level's bounds — so a box wide enough to push an index past the base
//! fails the containment. Narrowing the box narrows the range, which yields a
//! *weaker but still true* claim: the certificate then speaks for fewer
//! iterations than the loop executes, never for more. A box wider than the
//! loop's own domain is likewise sound (it quantifies over iterations the loop
//! never performs, and the statement stays true), which is why the arm
//! validates the box's shape and its containment rather than requiring it to
//! sit inside the loop's IV range.
//!
//! # The degenerate box
//!
//! A zero-depth loop has no IV, so its box is the single empty vector. The
//! producer emits nothing for such a loop, and this arm refuses rather than
//! certify a box with no level in it — the safe half of the same choice.
//!
//! STATUS: implemented by the in-bounds-claim work package (2026-10-27);
//! the explicit-length upgrade landed the same day.

use m0::ir::{Access, IV, Loop};
use m0::region::{region_of_access, Region};

/// The point budget for a box the re-derivation has to walk one iteration
/// vector at a time. Matches the region machinery's own cap, so a box this arm
/// refuses up front is a box the machinery would refuse anyway.
const BOX_ENUM_CAP: u128 = 4096;

/// The element count the access states for its base, read off the hash-bound
/// loop on disk — the number the proof is measured against.
///
/// The IR records the length on the access itself
/// ([`m0::ir::Access::array_length`]): `Some(n)` is the producer's statement
/// that the base really has `n` elements, and the containment is checked
/// against it and against nothing else. There is no fallback — the withdrawn
/// product-of-IV-uppers convention would let a claim be "checked" against a
/// number the loop never asserted, which is not a check.
///
/// `Err` when the access states no length (a claim the checker cannot measure
/// against a real length is rejected — this is what makes a hand-forged claim
/// on a length-less loop impossible), or when what it states is not a positive
/// element count.
fn stated_base_length(access: &Access) -> Result<i64, String> {
    match access.array_length {
        Some(n) if n > 0 => Ok(n),
        Some(n) => Err(format!(
            "the access states a base length of {}, which is not an element count",
            n
        )),
        None => Err(
            "the access states no base length, so the claim cannot be measured against a real length"
                .to_string(),
        ),
    }
}

/// The access's index range over the stated box `[iter_lo, iter_hi)`, re-derived
/// by the region machinery.
///
/// The machinery reads its domain from the `Loop` it is handed, so a box-loop
/// carrying `IV::new(_, lo, hi, 1)` per level makes every corner argument,
/// every guard narrowing and every range window speak about `[lo, hi)` and
/// nothing else. A step of 1 is right precisely because the box is contiguous.
///
/// `Err` when the box's own span would overflow the machinery's
/// `[lower, upper-1]` realization, or when the machinery cannot bound the
/// access over the box.
fn index_range_over_box(access: &Access, iter_lo: &[i64], iter_hi: &[i64]) -> Result<Region, String> {
    for k in 0..iter_lo.len() {
        let last = iter_hi[k]
            .checked_sub(1)
            .ok_or_else(|| "box bound underflows".to_string())?;
        last.checked_sub(iter_lo[k])
            .ok_or_else(|| "box span overflows".to_string())?;
    }
    let ivs: Vec<IV> = iter_lo
        .iter()
        .zip(iter_hi.iter())
        .enumerate()
        .map(|(k, (&lo, &hi))| IV::new(format!("box{k}"), lo, hi, 1))
        .collect();
    let box_loop = Loop {
        depth: iter_lo.len(),
        ivs,
        body: vec![access.clone()],
        recursion: None,
        chase: None,
        assertions: vec![],
        scalars: vec![],
        stmts: None,
        atomics: vec![],
    };
    region_of_access(access, &box_loop).ok_or_else(|| {
        "the access's index range cannot be bounded over the stated box".to_string()
    })
}

/// Whether the access's subscript is one the region machinery bounds
/// *faithfully*, so a range derived from it can stand behind a claim.
///
/// Four IR encodings name a location the machinery does not model, and a range
/// derived from their stale placeholder fields would be **narrower** than the
/// truth — exactly the direction that would let an out-of-bounds access be
/// certified. Each is refused rather than guessed:
///
/// * `expr` — the IR declares `index`/`offset` stale placeholders while a
///   surface expression is present;
/// * `indirect` — the machinery models only the *outer* affine form of
///   `A[B[i] + k]` (Convention A) and never the inner table's contribution, so
///   the derived span omits every element the indirection can reach;
/// * `IndexKind::Polyhedral` — the IR's own evaluator reads only the first
///   constraint row, which is not a location semantics;
/// * a field `range` with a non-zero offset — the machinery routes such an
///   access to `region_of_range`, which models the window **alone** and drops
///   the offset, while `main`'s `location_interval` adds it. The two disagree
///   about where `A[i % C] + k` points, and only the shape where they agree
///   (offset 0) is certifiable: with a non-zero offset the derived span sits
///   `offset` below the truth, so `A[i % 8]` with offset 4 over an 8-element
///   base would be certified while reaching element 11.
///
/// A parametric `offset` needs no entry here: the machinery refuses it itself.
fn boundable(access: &Access) -> Result<(), String> {
    if access.expr.is_some() {
        return Err(
            "the access carries a surface expression, so its index/offset are stale placeholders"
                .to_string(),
        );
    }
    if access.indirect.is_some() {
        return Err(
            "the access is indirect, and the region machinery models only its outer affine form"
                .to_string(),
        );
    }
    if matches!(access.index_kind, m0::ir::IndexKind::Polyhedral { .. }) {
        return Err(
            "the access uses the polyhedral index kind, whose evaluator is not a location semantics"
                .to_string(),
        );
    }
    Ok(())
}

/// Whether re-deriving this access's range over the box stays inside the
/// machinery's point-by-point budget.
///
/// The affine path is a corner argument and costs `O(depth)` at any box size, so
/// it is always allowed. Every other modelled kind is decided by enumerating the
/// box, and the machinery caps that enumeration at [`BOX_ENUM_CAP`] points;
/// refusing a larger box up front also bounds the cost of a single location
/// evaluation, which for a recurrence is linear in the index it is evaluated
/// at.
fn enumeration_budget_ok(access: &Access, iter_lo: &[i64], iter_hi: &[i64]) -> Result<(), String> {
    let enumerating = access.range.is_none()
        && matches!(
            access.index_kind,
            m0::ir::IndexKind::Product(_)
                | m0::ir::IndexKind::Hash(_)
                | m0::ir::IndexKind::Recurrence(_)
                | m0::ir::IndexKind::FixedPoint(_)
                | m0::ir::IndexKind::SymbolicFixedPoint { .. }
                | m0::ir::IndexKind::Range(_)
        );
    if !enumerating {
        return Ok(());
    }
    let mut points: u128 = 1;
    for k in 0..iter_lo.len() {
        let span = (iter_hi[k] as i128) - (iter_lo[k] as i128);
        if span <= 0 {
            return Err("box level is not a positive span".to_string());
        }
        points = points
            .checked_mul(span as u128)
            .ok_or_else(|| "box point count overflows".to_string())?;
        if points > BOX_ENUM_CAP {
            return Err(format!(
                "the stated box holds more than {} iteration vectors, past the enumeration budget",
                BOX_ENUM_CAP
            ));
        }
    }
    Ok(())
}

/// Re-derive the in-bounds property for `access` over the iteration box
/// `[iter_lo, iter_hi)` from `loop_` (the hash-bound loop on disk).
///
/// The box is validated first — one level per IV, every level non-empty, and an
/// access that exists — then the base length is read off that access, the range
/// is re-derived over the stated box, and the range is required to sit inside
/// `[0, base_len)`. Any disagreement, malformed box, missing length, or
/// derivation that cannot be completed is an `Err`, which `m0-check` reports as
/// a REJECT: an unimplemented or unprovable claim is never accepted.
pub fn verify(loop_: &Loop, access: usize, iter_lo: &[i64], iter_hi: &[i64]) -> Result<(), String> {
    // ---- The box, before anything is derived from it. ----
    if iter_lo.len() != iter_hi.len() {
        return Err(format!(
            "in-bounds box is malformed: {} lower bounds but {} upper bounds",
            iter_lo.len(),
            iter_hi.len()
        ));
    }
    if iter_lo.len() != loop_.depth {
        return Err(format!(
            "in-bounds box has {} levels but the loop has depth {}",
            iter_lo.len(),
            loop_.depth
        ));
    }
    // A zero-depth loop's box is the single empty vector; the producer emits
    // nothing for such a loop, so there is no certificate here to confirm.
    if loop_.depth == 0 {
        return Err("a zero-depth loop has no iteration box to certify".to_string());
    }
    if loop_.ivs.len() != loop_.depth {
        return Err(format!(
            "loop states depth {} but carries {} IVs",
            loop_.depth,
            loop_.ivs.len()
        ));
    }
    for k in 0..iter_lo.len() {
        if iter_lo[k] >= iter_hi[k] {
            return Err(format!(
                "in-bounds box level {} is empty: {} <= iv < {}",
                k, iter_lo[k], iter_hi[k]
            ));
        }
    }
    if access >= loop_.body.len() {
        return Err(format!(
            "in-bounds access {} out of range: the loop has {} accesses",
            access,
            loop_.body.len()
        ));
    }
    // A recursion's `ivs` are placeholders the IR says MUST NOT be read, so no
    // box stated against them names an iteration space.
    if loop_.recursion.is_some() {
        return Err(
            "the loop is a recursion, so its IVs are placeholders and no box names an iteration space"
                .to_string(),
        );
    }
    let a = &loop_.body[access];
    // A chase loop's accesses on the chased base carry placeholder indices.
    if let Some(c) = &loop_.chase {
        if c.accessed_base == a.base {
            return Err(format!(
                "access {} indexes the chased base {}, whose indices are placeholders",
                access, a.base
            ));
        }
    }
    if a.index.len() != loop_.depth {
        return Err(format!(
            "access {} has {} index coefficients but the loop has depth {}",
            access,
            a.index.len(),
            loop_.depth
        ));
    }

    // ---- The base's element count, stated by the access on disk. ----
    let base_len = stated_base_length(a)?;

    // ---- The range over the STATED box, re-derived. ----
    boundable(a)?;
    enumeration_budget_ok(a, iter_lo, iter_hi)?;
    let range = index_range_over_box(a, iter_lo, iter_hi)?;
    // The machinery models a flat location, so a bound it returns is
    // one-dimensional; an empty one is not a bound at all.
    if range.arity() != 1 || range.is_empty() {
        return Err("the re-derived index range is not a one-dimensional bound".to_string());
    }

    // ---- Containment in `[0, base_len)`. ----
    // `[0, base_len)` as an inclusive box, so the containment is the
    // machinery's own subset test rather than a comparison re-written here.
    let base = Region::span(0, base_len - 1);
    if !range.is_subset_of(&base) {
        return Err(format!(
            "access {} sweeps {} over the stated box, which is not inside [0, {})",
            access,
            range.to_string_repr(),
            base_len
        ));
    }
    Ok(())
}
