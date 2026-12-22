//! 2026-10-27 §9.5 amendment: the producer for
//! [`m0::certificate::Claim::InBounds`].
//!
//! Emits one claim per access whose index is provably inside its base array
//! over the loop's **full iteration space** — the widest box, from which every
//! chunk box follows by subset reasoning (a consumer may hoist a bounds check
//! for any sub-box of a certified box without a further certificate). The
//! index range is derived with the region machinery `Claim::ArrayRegion`'s
//! producer uses, restricted to the iteration box; an access whose range
//! cannot be bounded, or that is not provably inside its base, emits nothing.
//!
//! # The full-space box, and why it is the widest useful one
//!
//! The claim's box is `[iter_lo, iter_hi)` with `iter_lo[k] = ivs[k].lower` and
//! `iter_hi[k] = ivs[k].upper` — the loop's whole iteration space, stated once
//! per level. A consumer that wants to hoist a bounds check out of a *chunk*
//! of that space (a blocked strip, a peeled prologue, a vector body) is looking
//! at a sub-box `B' ⊆ B`, and the certified statement is universally quantified
//! over `B`: restricting a universal quantification to a subset preserves it.
//! So a sub-box needs no further certificate, and this producer deliberately
//! does not emit one per chunk — that would multiply the artifact count without
//! adding a fact. The box is the *contiguous* box, not the lattice the loop's
//! steps walk: with `step > 1` it is a strict superset of the iterations that
//! execute, which is again the safe direction (a range proved over the superset
//! holds for every iteration the loop really performs).
//!
//! # Where `base_len` comes from: the producer states it, explicitly
//!
//! The proof is measured against the element count the access itself carries —
//! [`crate::ir::Access::array_length`]. `Some(n)` is a fact about the program:
//! the base really has `n` elements, and containment is proved against **this**
//! number and no other. That is what makes the certificate usable in
//! production — a consumer that hoists the access's bounds check on the
//! strength of this claim is entitled to rely on `index ∈ [0, n)` absolutely,
//! for every iteration vector in the stated box, with `n` the base's real
//! length.
//!
//! `None` means the producer of the IR could not establish the length (a
//! non-constant allocation, a parameter, an unknown callee's return). Such an
//! access emits **nothing**: a claim measured against a guessed length is not
//! a proof, and the earlier product-of-IV-uppers convention — which certified a
//! weaker-but-true statement for a base larger than the IV product, and would
//! have had to *assume* the base was no larger — is gone. Under it a consumer
//! could not tell "the base has exactly 8 elements" from "the base has 8
//! million and the loop only touches the first 8"; now the number in the
//! certificate is the number the proof was measured against, or there is no
//! certificate.
//!
//! # What emits nothing
//!
//! A zero-depth loop (no IVs, so a degenerate box — there is no
//! iteration-space fact to certify, and the checker refuses the degenerate box
//! rather than bless it); a `recursion` loop (its IVs are placeholders the IR
//! says MUST NOT be read); an access whose base length the IR does not state,
//! or states as a non-positive number; an access whose subscript the region
//! machinery cannot bound faithfully ([`boundable`]); a box too large for the
//! machinery's point-by-point path ([`enumeration_budget_ok`]); a derived range
//! that is not contained in `[0, base_len)`; and any access on a `chase`
//! loop's chased base, whose indices are placeholders for the same reason.
//!
//! STATUS: implemented by the in-bounds-claim work package (2026-10-27);
//! the explicit-length upgrade landed the same day.

use crate::certificate::{emit, Certificate, Claim, Witness};
use crate::ir::{Access, IV, Loop};
use crate::region::{region_of_access, Region};

/// The point budget for a box the derivation has to walk one iteration vector
/// at a time. Matches the region machinery's own cap, so a box this producer
/// refuses up front is a box [`region_of_access`] would refuse anyway.
const BOX_ENUM_CAP: u128 = 4096;

/// The half-open box `[iter_lo, iter_hi)` of `loop_`'s full iteration space:
/// `iter_lo[k] = ivs[k].lower` and `iter_hi[k] = ivs[k].upper` at every level.
///
/// The box is contiguous rather than lattice-shaped — see the module docs for
/// why that is the safe direction. The caller has already established that
/// `loop_.ivs` is non-empty and matches `loop_.depth`.
fn full_space_box(loop_: &Loop) -> (Vec<i64>, Vec<i64>) {
    let iter_lo: Vec<i64> = loop_.ivs.iter().map(|iv| iv.lower).collect();
    let iter_hi: Vec<i64> = loop_.ivs.iter().map(|iv| iv.upper).collect();
    (iter_lo, iter_hi)
}

/// The element count the access's own IR states for its base — the number the
/// proof is measured against.
///
/// `None` when the access states no length (the producer of the IR could not
/// establish one) or when what it states is not an element count (a
/// non-positive length). Either way the access emits nothing: the claim speaks
/// only for a base whose size the IR actually records, and a count that cannot
/// be read off the access is not one.
fn stated_base_length(access: &Access) -> Option<i64> {
    let n = access.array_length?;
    if n <= 0 {
        return None;
    }
    Some(n)
}

/// The access's index range over the stated box `[iter_lo, iter_hi)`, as the
/// region machinery derives it.
///
/// This is the same [`region_of_access`] computation `Claim::ArrayRegion`'s
/// producer runs, on a loop whose IV domain **is** the box: the machinery reads
/// its domain from the `Loop` it is handed, so a box-loop carrying
/// `IV::new(_, lo, hi, 1)` per level makes every corner argument, every guard
/// narrowing and every range window speak about `[lo, hi)` and nothing else. A
/// step of 1 is right precisely because the box is contiguous. Restricting the
/// machinery to a box this way — rather than re-deriving a range by hand — is
/// what keeps the producer and the checker's arm on one derivation rule.
///
/// `None` when the machinery cannot bound the access over the box (a
/// parametric offset, an index arity that disagrees with the box's depth, a
/// non-affine kind whose enumeration exceeds its cap, an access the box's
/// guards make dead), or when the box's own span would overflow the
/// machinery's `[lower, upper-1]` realization.
fn index_range_over_box(access: &Access, iter_lo: &[i64], iter_hi: &[i64]) -> Option<Region> {
    for k in 0..iter_lo.len() {
        // `region_of_access` realizes a level as `[lower, upper - 1]`; a box
        // whose span overflows on the way there is not one it can walk.
        let last = iter_hi[k].checked_sub(1)?;
        last.checked_sub(iter_lo[k])?;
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
    region_of_access(access, &box_loop)
}

/// Whether the access's subscript is one the region machinery bounds
/// *faithfully*, so a range derived from it can stand behind a claim.
///
/// Four IR encodings name a location the machinery does not model, and a range
/// derived from their stale placeholder fields would be **narrower** than the
/// truth — exactly the direction that would let this producer certify an
/// out-of-bounds access. Each is refused rather than guessed:
///
/// * `expr` — the IR declares `index`/`offset` stale placeholders while a
///   surface expression is present (M2g normalizes it before M0 sees the loop;
///   this producer runs on the loop as written);
/// * `indirect` — the machinery models only the *outer* affine form of
///   `A[B[i] + k]` (Convention A) and never the inner table's contribution, so
///   the derived span omits every element the indirection can reach;
/// * `IndexKind::Polyhedral` — the IR's own evaluator reads only the first
///   constraint row, which is not a location semantics;
/// * a field `range` with a non-zero offset — CERTIFIABLE since 2026-10-27:
///   `region_of_range` now shifts the window by the offset (the alignment that
///   also fixed 13,109 soundness violations in the region machinery's
///   differential test), so the derived span is the true location box and
///   `A[i % 8]` with offset 4 over a 12-element base is proved, not guessed.
///
/// A parametric `offset` needs no entry here: the machinery refuses it itself.
fn boundable(access: &Access) -> bool {
    if access.expr.is_some() || access.indirect.is_some() {
        return false;
    }
    !matches!(access.index_kind, crate::ir::IndexKind::Polyhedral { .. })
}

/// Whether deriving this access's range over the box stays inside the
/// machinery's point-by-point budget.
///
/// The affine path is a corner argument and costs `O(depth)` at any box size, so
/// it is always allowed. Every other modelled kind is decided by enumerating the
/// box, and the machinery caps that enumeration at [`BOX_ENUM_CAP`] points;
/// refusing a larger box up front also bounds the cost of a single
/// `eval_location`, which for a recurrence is linear in the index it is
/// evaluated at. A non-positive per-level span cannot occur (the caller's box
/// comes from IVs the IR validates as `lower < upper`), and is refused rather
/// than trusted.
fn enumeration_budget_ok(access: &Access, iter_lo: &[i64], iter_hi: &[i64]) -> bool {
    let enumerating = access.range.is_none()
        && matches!(
            access.index_kind,
            crate::ir::IndexKind::Product(_)
                | crate::ir::IndexKind::Hash(_)
                | crate::ir::IndexKind::Recurrence(_)
                | crate::ir::IndexKind::FixedPoint(_)
                | crate::ir::IndexKind::SymbolicFixedPoint { .. }
                | crate::ir::IndexKind::Range(_)
        );
    if !enumerating {
        return true;
    }
    let mut points: u128 = 1;
    for k in 0..iter_lo.len() {
        let span = (iter_hi[k] as i128) - (iter_lo[k] as i128);
        if span <= 0 {
            return false;
        }
        points = match points.checked_mul(span as u128) {
            Some(p) => p,
            None => return false,
        };
        if points > BOX_ENUM_CAP {
            return false;
        }
    }
    true
}

/// The in-bounds certificates for `loop_` (one per provably-in-bounds access).
///
/// Every certificate carries the loop itself as
/// [`crate::certificate::Witness::Phase5Evidence`], so `m0-check` re-derives the
/// range over the stated box from the loop on disk and requires the same
/// containment — against the base length that loop states — a claim this
/// producer cannot prove is not emitted, and one the checker cannot re-derive
/// is not accepted.
pub fn in_bounds_certificates(loop_: &Loop) -> Vec<Certificate> {
    let mut out = Vec::new();

    // A zero-depth loop has no IV: its box is the single empty vector, and
    // there is no iteration-space fact here to certify. The checker refuses the
    // degenerate box rather than bless it, so emitting nothing is the matching
    // half of that choice.
    if loop_.ivs.is_empty() || loop_.ivs.len() != loop_.depth {
        return out;
    }
    // A recursion's `ivs` are placeholders the IR says MUST NOT be read, so no
    // box can be stated for such a loop.
    if loop_.recursion.is_some() {
        return out;
    }
    let (iter_lo, iter_hi) = full_space_box(loop_);
    let pair = emit::evidence_pair(loop_);

    for (access, a) in loop_.body.iter().enumerate() {
        // A chase loop's accesses on the chased base carry placeholder indices,
        // exactly as a recursion loop's IVs do.
        if let Some(c) = &loop_.chase {
            if c.accessed_base == a.base {
                continue;
            }
        }
        // The base's element count, stated by the access itself. Without it
        // there is nothing to measure the proof against, so the access emits
        // nothing — see the module docs for what the withdrawn convention used
        // to certify instead.
        let Some(base_len) = stated_base_length(a) else {
            continue;
        };
        if !boundable(a) || !enumeration_budget_ok(a, &iter_lo, &iter_hi) {
            continue;
        }
        let Some(range) = index_range_over_box(a, &iter_lo, &iter_hi) else {
            continue;
        };
        // The machinery models a flat location, so a bound it returns is
        // one-dimensional; an empty one is not a bound at all.
        if range.arity() != 1 || range.is_empty() {
            continue;
        }
        // `[0, base_len)` as an inclusive box, so the containment is the
        // machinery's own subset test rather than a comparison re-written here.
        if !range.is_subset_of(&Region::span(0, base_len - 1)) {
            continue;
        }
        out.push(Certificate {
            level: "INBOUNDS".to_string(),
            loop_hash: loop_.hash(),
            pair,
            claim: Claim::InBounds {
                access,
                iter_lo: iter_lo.clone(),
                iter_hi: iter_hi.clone(),
            },
            witness: Witness::Phase5Evidence { loop_: Box::new(loop_.clone()) },
            checker: "m0-check".to_string(),
        });
    }
    out
}
