//! M2b — bounded range.
//!
//! Handles index expressions that are non-affine but whose location set
//! is a bounded interval: `A[i % C]`, `A[min(i, K)]`, `A[max(i, K)]`.
//!
//! Decision: compute each access's location interval. Disjoint -> None.
//! Overlapping -> Exact with a witness that realizes a common location.
//! Otherwise -> Unknown.

use super::Decision;
use crate::certificate::{CConstraint, Certificate, Claim, Witness};
use crate::ir::*;

// ============================================================================
// Interval helpers
// ============================================================================

/// The bounded-range encoding an access carries, from **either** IR field.
///
/// `Access.range` and `IndexKind::Range` are two encodings of one idea
/// (`src/ir/mod.rs`'s `RangeExpr` doc): `A[i % C]` may be written either way,
/// and the moment either is present `index` is a stale placeholder that
/// "MUST NOT be read by M0/M2a/M4" — M2b decides on the range itself. The
/// dispatcher routes every range-carrying pair here, so a pair whose *other*
/// access encodes its range through `index_kind` still lands in this module;
/// reading that access's `index` placeholder decided the pair against a
/// subscript the program never evaluates. Resolving both encodings in one
/// place is what closes that arm.
///
/// `Access.range` wins when both are set: it is the dedicated field, and the
/// generator never sets both on one access.
fn access_range(access: &Access) -> Option<&RangeExpr> {
    if let Some(r) = &access.range {
        return Some(r);
    }
    match &access.index_kind {
        IndexKind::Range(r) => Some(r),
        _ => None,
    }
}

/// Whether M2b can evaluate this access's subscript.
///
/// `Affine` and `Range` are the two kinds this module has an evaluator for.
/// Every other kind — `Product`, `Hash`, `Recurrence`, `FixedPoint`,
/// `SymbolicFixedPoint`, `Polyhedral` — declares `index` a stale placeholder
/// and is evaluated by another level (M6, M7, M8, M10, M11). The dispatcher
/// routes a pair here as soon as *either* access carries `Access.range`, so
/// such an access reaches this module as the *other* side of a range pair;
/// reading its `index` placeholder would decide the pair against a subscript
/// the program never evaluates. Decline instead — `Unknown` is always sound.
///
/// An access carrying **both** `Access.range` and a non-affine `index_kind`
/// is declined too: the two fields disagree about the subscript, and
/// `m0-check`'s `witness_location` resolves `index_kind` first, so guessing
/// would produce a certificate the checker must refuse.
fn evaluable_index_kind(a: &Access) -> bool {
    matches!(a.index_kind, IndexKind::Affine | IndexKind::Range(_))
}

/// Inclusive [lo, hi] interval of locations covered by a range expression,
/// ignoring any access-level offset. Returns None for invalid ranges.
fn range_interval(r: &RangeExpr, ivs: &[IV]) -> Option<(i64, i64)> {
    match r {
        RangeExpr::Mod { iv: _, modulus } => {
            if *modulus > 0 { Some((0, modulus - 1)) } else { None }
        }
        RangeExpr::ModParam { .. } => None,
        RangeExpr::Min { iv, cap } => {
            if *iv >= ivs.len() { return None; }
            let lo = ivs[*iv].lower;
            let hi = ivs[*iv].upper - 1;
            // min(iv, cap) is contiguous: [lo, cap] when the cap is inside
            // the window; the single value `cap` when it is below it.
            Some((lo.min(*cap), hi.min(*cap)))
        }
        RangeExpr::Max { iv, floor } => {
            if *iv >= ivs.len() { return None; }
            let lo = ivs[*iv].lower;
            let hi = ivs[*iv].upper - 1;
            // max(iv, floor) is contiguous: [floor, hi] when the floor is
            // inside the window; the single value `floor` when it is above it.
            Some((lo.max(*floor), hi.max(*floor)))
        }
    }
}

/// Inclusive location interval of an access whose `range` is None,
/// computed over the IV box as index·i + offset.
fn affine_interval(access: &Access, ivs: &[IV]) -> Option<(i64, i64)> {
    let offset = access.offset.as_const()?;
    let mut lo = 0i64;
    let mut hi = 0i64;
    for k in 0..ivs.len() {
        let c = access.index[k];
        let iv_lo = ivs[k].lower;
        let iv_hi = ivs[k].upper - 1;
        let v1 = c.checked_mul(iv_lo)?;
        let v2 = c.checked_mul(iv_hi)?;
        lo = lo.checked_add(v1.min(v2))?;
        hi = hi.checked_add(v1.max(v2))?;
    }
    Some((lo + offset, hi + offset))
}

/// Total location interval for an access, adding offset on the range
/// branch (mirroring the checker's `location_interval`).
fn access_interval(access: &Access, ivs: &[IV]) -> Option<(i64, i64)> {
    match access_range(access) {
        None => affine_interval(access, ivs),
        Some(r) => {
            let (rlo, rhi) = range_interval(r, ivs)?;
            let off = access.offset.as_const()?;
            Some((rlo + off, rhi + off))
        }
    }
}

fn disjoint(a: (i64, i64), b: (i64, i64)) -> bool { a.1 < b.0 || b.1 < a.0 }

/// Inclusive intersection of two intervals (`None` when disjoint).
/// The decision paths now use [`min_common`] on exact realized sets; this
/// helper survives for the disjointness guard and the unit tests.
#[allow(dead_code)]
fn overlap(a: (i64, i64), b: (i64, i64)) -> Option<(i64, i64)> {
    let lo = a.0.max(b.0);
    let hi = a.1.min(b.1);
    if lo <= hi { Some((lo, hi)) } else { None }
}

/// Location an access produces for a specific IV assignment, respecting
/// the range expression and the access-level offset.
/// Returns None if the offset is symbolic (not a concrete constant).
fn access_location(access: &Access, iv_values: &[i64]) -> Option<i64> {
    let off = access.offset.as_const()?;
    if let Some(range) = access_range(access) {
        let base = match range {
            RangeExpr::Mod { iv, modulus } => {
                if *modulus <= 0 { return None; }
                iv_values[*iv].rem_euclid(*modulus)
            }
            RangeExpr::ModParam { .. } => return None,
            RangeExpr::Min { iv, cap } => iv_values[*iv].min(*cap),
            RangeExpr::Max { iv, floor } => iv_values[*iv].max(*floor),
        };
        Some(base + off)
    } else {
        let mut loc = off;
        for k in 0..iv_values.len() {
            loc += access.index[k] * iv_values[k];
        }
        Some(loc)
    }
}

/// For a depth-1 access with unit step, find the *smallest* IV value in the
/// domain that realizes location `l`, or None if no such value exists.
///
/// Exact for every range kind: a `Mod` side realizes `l` iff the residue
/// class `(l - off) mod m` is hit by some IV in `[lower, upper)` (the old
/// search only checked the smallest residue itself, rejecting witnesses
/// below `lower` whose class is still hit inside the window); `Min`/`Max`
/// invert directly; affine sides divide. No scan, no cap.
fn solve_side(access: &Access, l: i64, ivs: &[IV]) -> Option<i64> {
    solve_side_with(access, l, ivs, None)
}

/// The shared body of `solve_side` / `solve_side_env`. `env = Some(_)`
/// resolves `ModParam` moduli; `env = None` makes a `ModParam` side
/// unsolvable (the caller then declines to Unknown).
fn solve_side_with(
    access: &Access,
    l: i64,
    ivs: &[IV],
    env: Option<&[(String, i64)]>,
) -> Option<i64> {
    let iv0 = ivs.first()?;
    if iv0.step != 1 {
        // Non-unit steps need congruence solving on the lattice; decline
        // (conservative: Unknown, never a wrong witness).
        return None;
    }
    let (lo, hi) = (iv0.lower, iv0.upper);
    let off = access.offset.as_const()?;

    // Smallest iv >= lo with iv ≡ delta (mod m).
    let smallest_congruent = |delta: i64, m: i64| -> Option<i64> {
        let d = delta.rem_euclid(m);
        let v = lo + (d - lo).rem_euclid(m);
        if v < hi { Some(v) } else { None }
    };

    match access_range(access) {
        Some(RangeExpr::Mod { modulus, .. }) => {
            if *modulus <= 0 { return None; }
            let delta = l.checked_sub(off)?;
            if delta < 0 || delta >= *modulus { return None; }
            smallest_congruent(delta, *modulus)
        }
        Some(RangeExpr::ModParam { modulus, .. }) => {
            let env = env?;
            let m = modulus.eval(env)?;
            if m <= 0 { return None; }
            let delta = l.checked_sub(off)?;
            if delta < 0 || delta >= m { return None; }
            smallest_congruent(delta, m)
        }
        Some(RangeExpr::Min { cap, .. }) => {
            let target = l.checked_sub(off)?;
            if target < *cap {
                if target >= lo && target < hi { Some(target) } else { None }
            } else if target == *cap {
                let v = lo.max(*cap);
                if v < hi { Some(v) } else { None }
            } else {
                None
            }
        }
        Some(RangeExpr::Max { floor, .. }) => {
            let target = l.checked_sub(off)?;
            if target > *floor {
                if target >= lo && target < hi { Some(target) } else { None }
            } else if target == *floor {
                if lo < hi && lo <= *floor { Some(lo) } else { None }
            } else {
                None
            }
        }
        None => {
            let target = l.checked_sub(off)?;
            let c = access.index.first().copied().unwrap_or(0);
            if c == 0 {
                if target == 0 && lo < hi { Some(lo) } else { None }
            } else if target % c != 0 {
                None
            } else {
                let v = target / c;
                if v >= lo && v < hi { Some(v) } else { None }
            }
        }
    }
}

// ============================================================================
// Decision
// ============================================================================

/// The IV window size within which M2b can enumerate the colliding-pair set.
///
/// F-1: `Claim::Exact(d)` certifies *the* distance, so a witness is not enough
/// -- the whole set has to be seen. This is not a new cap invented here: it is
/// the budget `m0-check` already enforces when it re-proves an absence claim
/// (4096 executing iterations per access, `m0::decide::m0::
/// refutation_fits_checker_budget`), so a pair M2b can enumerate is a pair the
/// checker can also re-derive. Beyond it the level answers `Unknown`, which is
/// always sound, rather than certifying a first witness's distance.
///
/// F-6: this bounds one side of the walk only. The checker's *pair* budget is
/// `1 << 22`, and the walk below is the square of the window, so a window past
/// 2048 is already past it even though every side is inside `ENUM_BUDGET`. The
/// pair check lives in [`gate_over_window`], which asks the shared helper
/// rather than restating either cap.
const ENUM_BUDGET: i64 = 4096;

/// Walk every IV pair of a depth-1 window and report the colliding ones to the
/// F-1 uniqueness gate. Returns `None` when the window is past
/// [`ENUM_BUDGET`], or when the pair walk would not fit the budget
/// `m0-check` re-proves an absence claim inside, meaning uniqueness is
/// unproven.
fn gate_over_window(
    loop_: &Loop,
    p: usize,
    q: usize,
    env: Option<&[(String, i64)]>,
    gate: &mut super::m4::DistanceGate,
) -> Option<()> {
    if loop_.depth != 1 {
        return None;
    }
    let iv0 = loop_.ivs.first()?;
    if iv0.step != 1 {
        return None;
    }
    let (lo, hi) = (iv0.lower, iv0.upper);
    if hi.checked_sub(lo)? > ENUM_BUDGET {
        return None;
    }
    // F-6: an absence claim is re-proved by `m0-check` walking this same pair
    // inside its own budget — 4096 executing iterations per access, `1 << 22`
    // for the pair (`refutation_holds` has no closed-form arm for a range
    // subscript whose bounds overlap, which is exactly the case that reaches
    // here). `ENUM_BUDGET` above bounds one side; the pair is the square of it,
    // so a window past 2048 would produce a certificate the checker must
    // refuse. Decline the walk instead: `Unknown` is always sound, and raising
    // the checker's cap is not an option (AGENTS.md §5.2).
    if !super::m0::refutation_fits_checker_budget(loop_, p, q) {
        return None;
    }
    for i in lo..hi {
        let li = match env {
            Some(e) => access_location_env(&loop_.body[p], &[i], e),
            None => access_location(&loop_.body[p], &[i]),
        };
        let li = match li {
            Some(v) => v,
            None => continue,
        };
        for j in lo..hi {
            let lj = match env {
                Some(e) => access_location_env(&loop_.body[q], &[j], e),
                None => access_location(&loop_.body[q], &[j]),
            };
            if lj == Some(li) && gate.note(&[i], &[j]) {
                return Some(());
            }
        }
    }
    Some(())
}

/// The verdict a filled gate warrants, in M2b's certificate shape.
fn gated_verdict(
    loop_: &Loop,
    p: usize,
    q: usize,
    gate: &super::m4::DistanceGate,
) -> (Decision, Option<Certificate>) {
    match gate.uniqueness() {
        // Two or more distances: the certificate would name one of several.
        // B.2 (the §9.5 amendment): the verdict stays Unknown and the artifact
        // gains the `CarriedDependence` existence claim, witnessed by the
        // gate's first colliding pair.
        super::m4::DistanceUniqueness::NotUnique => (
            Decision::Unknown("M2b: dependence distance is not unique (F-1)".into()),
            super::m0::carried_dependence_from_gate(loop_, (p, q), "M2b", &gate),
        ),
        // Exactly one distance, witnessed by the first pair that realized it.
        super::m4::DistanceUniqueness::Unique => {
            let (wi, wj) = gate.witness().expect("a Unique gate recorded a pair");
            let (i0, j0) = (wi[0], wj[0]);
            let cert = Certificate {
                level: "M2b".into(),
                loop_hash: loop_.hash(),
                pair: (p, q),
                claim: Claim::Exact(vec![j0 - i0]),
                witness: Witness::IntSolution { i: vec![i0], j: vec![j0] },
                checker: "m0-check".into(),
            };
            (Decision::Exact(vec![j0 - i0]), Some(cert))
        }
        // The window was enumerated and nothing collided: absence is proved.
        super::m4::DistanceUniqueness::Unproven => {
            let cert = Certificate {
                level: "M2b".into(),
                loop_hash: loop_.hash(),
                pair: (p, q),
                claim: Claim::None,
                witness: Witness::UnsatProof {
                    constraints: vec![CConstraint {
                        coeffs: vec![0; loop_.depth],
                        constant: -1,
                    }],
                },
                checker: "m0-check".into(),
            };
            (Decision::None, Some(cert))
        }
    }
}

pub fn decide(loop_: &Loop, p: usize, q: usize) -> (Decision, Option<Certificate>) {
    let ap = &loop_.body[p];
    let aq = &loop_.body[q];

    if access_range(ap).is_none() && access_range(aq).is_none() {
        return (Decision::Unknown("M2b: no range on either access".into()), None);
    }

    // A non-affine index kind on either side: this level has no evaluator for
    // it, and the `index` placeholder it would otherwise read is documented as
    // one that MUST NOT be read. Decline rather than decide on a subscript the
    // program never evaluates.
    if !evaluable_index_kind(ap) || !evaluable_index_kind(aq) {
        return (
            Decision::Unknown("M2b: a non-affine index kind this level cannot evaluate".into()),
            None,
        );
    }

    // Compute both location intervals (range + offset, or affine).
    let rp = match access_interval(ap, &loop_.ivs) {
        Some(iv) => iv,
        None => return (Decision::Unknown("M2b: cannot compute interval for p".into()), None),
    };
    let rq = match access_interval(aq, &loop_.ivs) {
        Some(iv) => iv,
        None => return (Decision::Unknown("M2b: cannot compute interval for q".into()), None),
    };

    // Disjoint intervals -> None.
    if disjoint(rp, rq) {
        let cert = Certificate {
            level: "M2b".into(),
            loop_hash: loop_.hash(),
            pair: (p, q),
            claim: Claim::None,
            witness: Witness::UnsatProof {
                constraints: vec![CConstraint {
                    coeffs: vec![0; loop_.depth],
                    constant: -1,
                }],
            },
            checker: "m0-check".into(),
        };
        return (Decision::None, Some(cert));
    }

    // Overlapping: search the overlap for a common location that both
    // sides can realize.
    if loop_.depth != 1 {
        return (Decision::Unknown("M2b: depth>1 unsupported".into()), None);
    }

    // F-1: the closed-form realized sets characterize *where* each access can
    // land, and `solve_side` inverts a location to ONE IV -- so the distance
    // set is out of reach through them (a `Mod` side names a whole arithmetic
    // progression of IVs per location, a saturated `Min`/`Max` side a whole
    // tail). Enumerate the pair set directly instead, inside the budget the
    // checker itself enforces, and let the uniqueness gate decide.
    let mut gate = super::m4::DistanceGate::new();
    match gate_over_window(loop_, p, q, None, &mut gate) {
        Some(()) => gated_verdict(loop_, p, q, &gate),
        // Past the budget (or a stepped / deeper nest): uniqueness unproven.
        None => (
            Decision::Unknown(
                "M2b: pair set beyond the bounded enumeration the checker re-proves it in, \
                 distance not proven unique (F-1/F-6)".into(),
            ),
            None,
        ),
    }
}


// ============================================================================
// M9 — runtime modulus (ModParam)
// ============================================================================

/// Environment-aware interval computation. Handles `ModParam` by
/// resolving the modulus against `env`.
fn range_interval_env(
    r: &RangeExpr,
    ivs: &[IV],
    env: &[(String, i64)],
) -> Option<(i64, i64)> {
    match r {
        RangeExpr::ModParam { iv: _, modulus } => {
            let m = modulus.eval(env)?;
            if m > 0 { Some((0, m - 1)) } else { None }
        }
        _ => range_interval(r, ivs),
    }
}

/// Environment-aware access interval.
fn access_interval_env(
    access: &Access,
    ivs: &[IV],
    env: &[(String, i64)],
) -> Option<(i64, i64)> {
    match access_range(access) {
        None => affine_interval(access, ivs),
        Some(r) => {
            let (rlo, rhi) = range_interval_env(r, ivs, env)?;
            let off = access.offset.as_const()?;
            Some((rlo + off, rhi + off))
        }
    }
}

/// Environment-aware location of an access at a concrete IV vector.
fn access_location_env(
    access: &Access,
    iv_values: &[i64],
    env: &[(String, i64)],
) -> Option<i64> {
    let off = access.offset.as_const()?;
    if let Some(range) = access_range(access) {
        let base = match range {
            RangeExpr::Mod { iv, modulus } => {
                if *modulus <= 0 { return None; }
                iv_values[*iv].rem_euclid(*modulus)
            }
            RangeExpr::ModParam { iv, modulus } => {
                let m = modulus.eval(env)?;
                if m <= 0 { return None; }
                iv_values[*iv].rem_euclid(m)
            }
            RangeExpr::Min { iv, cap } => iv_values[*iv].min(*cap),
            RangeExpr::Max { iv, floor } => iv_values[*iv].max(*floor),
        };
        Some(base + off)
    } else {
        let mut loc = off;
        for k in 0..iv_values.len() {
            loc += access.index[k] * iv_values[k];
        }
        Some(loc)
    }
}

/// Env-aware version of `solve_side` (resolves `ModParam` against `env`).
fn solve_side_env(
    access: &Access,
    l: i64,
    ivs: &[IV],
    env: &[(String, i64)],
) -> Option<i64> {
    solve_side_with(access, l, ivs, Some(env))
}

// ============================================================================
// Exact witness search (replaces the capped linear scan)
// ============================================================================
//
// The old search walked the overlap of the two location intervals value by
// value, capped at 4096 candidates. A common location beyond the 4097th
// candidate was missed entirely. The search below is exact for depth-1
// unit-step loops: each side's realized location set is a union of at most
// two contiguous intervals (`Mod` sides whose IV window wraps the modulus),
// or an arithmetic progression (affine sides). The smallest common element
// of two such sets is found in O(1) per piece pair, so witnesses are found
// with no scan and no cap. Every witness is still re-verified by the
// checker from scratch; decline (Unknown) is the only failure mode.

/// The realized location set of one access on a depth-1 unit-step loop.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Realized {
    /// Every integer location in the inclusive interval.
    Interval(i64, i64),
    /// Two intervals (a `Mod` side whose IV window wraps the modulus).
    TwoIntervals((i64, i64), (i64, i64)),
    /// Locations `start + k·step`, `k ∈ [0, count)`, `step > 0`.
    Progression { start: i64, step: i64, count: i64 },
}

impl Realized {
    fn intervals(&self) -> Vec<(i64, i64)> {
        match self {
            Realized::Interval(a, b) => vec![(*a, *b)],
            Realized::TwoIntervals(a, b) => vec![*a, *b],
            Realized::Progression { .. } => vec![],
        }
    }
}

/// The realized location set of `access`, exactly. `None` on non-unit step
/// or overflow (the caller then declines to Unknown -- never a wrong answer).
fn realized_set(
    access: &Access,
    ivs: &[IV],
    env: Option<&[(String, i64)]>,
) -> Option<Realized> {
    let iv0 = ivs.first()?;
    if iv0.step != 1 || iv0.lower >= iv0.upper {
        return None;
    }
    let (lo, hi) = (iv0.lower, iv0.upper); // iv ∈ [lo, hi)
    let off = access.offset.as_const()?;
    match access_range(access) {
        Some(r @ (RangeExpr::Mod { .. } | RangeExpr::ModParam { .. })) => {
            let m = match r {
                RangeExpr::Mod { modulus, .. } => *modulus,
                RangeExpr::ModParam { modulus, .. } => {
                    let env = env?;
                    modulus.eval(env)?
                }
                _ => unreachable!(),
            };
            if m <= 0 {
                return None;
            }
            let count = hi.checked_sub(lo)?;
            if count >= m {
                // The IV window covers every residue.
                Some(Realized::Interval(off, off.checked_add(m - 1)?))
            } else {
                // Shorter than the modulus: the residues it hits form a
                // contiguous cyclic range [first, last].
                let first = lo.rem_euclid(m);
                let last = hi.checked_sub(1)?.rem_euclid(m);
                if first <= last {
                    Some(Realized::Interval(
                        off.checked_add(first)?,
                        off.checked_add(last)?,
                    ))
                } else {
                    Some(Realized::TwoIntervals(
                        (off.checked_add(first)?, off.checked_add(m - 1)?),
                        (off, off.checked_add(last)?),
                    ))
                }
            }
        }
        Some(RangeExpr::Min { cap, .. }) => {
            // Values are min(iv, cap) + off: always a contiguous interval.
            let top = hi.checked_sub(1)?;
            let v_lo = lo.min(*cap);
            let v_hi = top.min(*cap);
            Some(Realized::Interval(
                v_lo.checked_add(off)?,
                v_hi.checked_add(off)?,
            ))
        }
        Some(RangeExpr::Max { floor, .. }) => {
            let top = hi.checked_sub(1)?;
            let v_lo = lo.max(*floor);
            let v_hi = top.max(*floor);
            Some(Realized::Interval(
                v_lo.checked_add(off)?,
                v_hi.checked_add(off)?,
            ))
        }
        None => {
            let c = access.index.first().copied().unwrap_or(0);
            let count = hi - lo;
            if c == 0 {
                Some(Realized::Interval(off, off))
            } else if c > 0 {
                let start = c.checked_mul(lo)?.checked_add(off)?;
                Some(Realized::Progression { start, step: c, count })
            } else {
                // Decreasing: rewrite with a positive step.
                let start = c.checked_mul(hi - 1)?.checked_add(off)?;
                Some(Realized::Progression { start, step: -c, count })
            }
        }
    }
}

/// Smallest element of the progression `start + k·step` (`k ∈ [0, count)`)
/// that lies in `[lo, hi]`.
fn first_in_interval(start: i64, step: i64, count: i64, lo: i64, hi: i64) -> Option<i64> {
    if count <= 0 || step <= 0 {
        return None;
    }
    let k_lo = if start >= lo {
        0
    } else {
        let d = lo.checked_sub(start)?;
        // ceil(d / step)
        d.checked_add(step - 1)? / step
    };
    if k_lo < 0 || k_lo >= count {
        return None;
    }
    let v = start.checked_add(k_lo.checked_mul(step)?)?;
    if v <= hi { Some(v) } else { None }
}

/// Smallest common location of two realized sets, if any. Exact: each set
/// is closed-form, so absence is a proof (the caller still answers Unknown
/// rather than None, because the checker must be able to re-derive it).
fn min_common(a: &Realized, b: &Realized) -> Option<i64> {
    let mut best: Option<i64> = None;
    let mut consider = |v: i64| {
        best = Some(best.map_or(v, |b| b.min(v)));
    };

    // Interval ∩ interval.
    for &(la, ha) in &a.intervals() {
        for &(lb, hb) in &b.intervals() {
            let lo = la.max(lb);
            let hi = ha.min(hb);
            if lo <= hi {
                consider(lo);
            }
        }
    }

    // Progression ∩ interval (either orientation).
    if let Realized::Progression { start, step, count } = a {
        for &(lb, hb) in &b.intervals() {
            if let Some(v) = first_in_interval(*start, *step, *count, lb, hb) {
                consider(v);
            }
        }
    }
    if let Realized::Progression { start, step, count } = b {
        for &(la, ha) in &a.intervals() {
            if let Some(v) = first_in_interval(*start, *step, *count, la, ha) {
                consider(v);
            }
        }
    }

    // Progression ∩ progression (linear Diophantine via extended gcd).
    // Unreachable through today's entry points (at least one side always
    // carries a range); kept for completeness and exercised by this
    // module's unit tests.
    if let (
        Realized::Progression { start: sa, step: ssa, count: ca },
        Realized::Progression { start: sb, step: ssb, count: cb },
    ) = (a, b)
    {
        if let Some((k0, m0, dk, dm)) =
            crate::solver::gcd::general_solution_2(*ssa, -(*ssb), sb - sa)
        {
            // k = k0 + dk·t must lie in [0, ca); m = m0 + dm·t in [0, cb).
            let tl = match (t_low(k0, dk, *ca), t_low(m0, dm, *cb)) {
                (Some(x), Some(y)) => Some(x.max(y)),
                _ => None,
            };
            let th = match (t_high(k0, dk, *ca), t_high(m0, dm, *cb)) {
                (Some(x), Some(y)) => Some(x.min(y)),
                _ => None,
            };
            if let (Some(tl), Some(th)) = (tl, th) {
                if tl <= th {
                    // v(t) = sa + (k0 + dk·t)·ssa is monotone in t, so the
                    // smallest common value is at one end of the range.
                    for t in [tl, th] {
                        if let Some(k) = dk.checked_mul(t).and_then(|x| k0.checked_add(x)) {
                            if let Some(kv) = k.checked_mul(*ssa) {
                                if let Some(v) = sa.checked_add(kv) {
                                    consider(v);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    best
}

/// Smallest `t` with `x0 + d·t >= 0` (or `None` if impossible).
fn t_low(x0: i64, d: i64, count: i64) -> Option<i64> {
    if count <= 0 {
        return None;
    }
    if d == 0 {
        if x0 >= 0 && x0 < count { Some(i64::MIN / 4) } else { None }
    } else if d > 0 {
        // t >= ceil(-x0 / d)
        let n = x0.checked_neg()?;
        Some(ceil_div_pos(n, d))
    } else {
        // d < 0 with g = -d: t >= ceil((x0 - (count - 1)) / g)
        let g = d.checked_neg()?;
        let n = x0.checked_sub(count - 1)?;
        Some(ceil_div_pos(n, g))
    }
}

/// Largest `t` with `x0 + d·t <= count - 1` (or `None` if impossible).
fn t_high(x0: i64, d: i64, count: i64) -> Option<i64> {
    if count <= 0 {
        return None;
    }
    if d == 0 {
        if x0 >= 0 && x0 < count { Some(i64::MAX / 4) } else { None }
    } else if d > 0 {
        // t <= floor((count - 1 - x0) / d)
        let n = (count - 1).checked_sub(x0)?;
        Some(n.div_euclid(d))
    } else {
        // d < 0 with g = -d: t <= floor(x0 / g)
        let g = d.checked_neg()?;
        Some(x0.div_euclid(g))
    }
}

/// Ceiling division by a positive divisor.
fn ceil_div_pos(n: i64, d: i64) -> i64 {
    n.div_euclid(d) + if n.rem_euclid(d) != 0 { 1 } else { 0 }
}

/// M9 entry point: like `decide`, but resolves `ModParam` against `env`.
/// Returns `(Decision, Option<Certificate>)`. Falls back to `decide` when
/// neither access uses `ModParam`.
pub fn decide_param(
    loop_: &Loop,
    p: usize,
    q: usize,
    env: &[(String, i64)],
) -> (Decision, Option<Certificate>) {
    let ap = &loop_.body[p];
    let aq = &loop_.body[q];

    let uses_modparam =
        |a: &Access| matches!(access_range(a), Some(RangeExpr::ModParam { .. }));
    if !uses_modparam(ap) && !uses_modparam(aq) {
        return decide(loop_, p, q);
    }

    // The same refusal `decide` makes: a non-affine index kind on either side
    // needs an evaluator that lives in another level.
    if !evaluable_index_kind(ap) || !evaluable_index_kind(aq) {
        return (
            Decision::Unknown("M2b: a non-affine index kind this level cannot evaluate".into()),
            None,
        );
    }

    if loop_.depth != 1 {
        return (Decision::Unknown("M9: depth>1 unsupported".into()), None);
    }

    let rp = match access_interval_env(ap, &loop_.ivs, env) {
        Some(x) => x,
        None => {
            return (
                Decision::Unknown("M9: cannot compute interval for p".into()),
                None,
            )
        }
    };
    let rq = match access_interval_env(aq, &loop_.ivs, env) {
        Some(x) => x,
        None => {
            return (
                Decision::Unknown("M9: cannot compute interval for q".into()),
                None,
            )
        }
    };

    if disjoint(rp, rq) {
        let cert = Certificate {
            level: "M9".into(),
            loop_hash: loop_.hash(),
            pair: (p, q),
            claim: Claim::None,
            witness: Witness::WithEnv {
                env: env.to_vec(),
                inner: Box::new(Witness::UnsatProof {
                    constraints: vec![CConstraint {
                        coeffs: vec![0; loop_.depth],
                        constant: -1,
                    }],
                }),
            },
            checker: "m0-check".into(),
        };
        return (Decision::None, Some(cert));
    }

    // F-1: same reasoning as the M2b arm above -- enumerate the pair set
    // inside the checker's own budget and let the uniqueness gate decide.
    let mut gate = super::m4::DistanceGate::new();
    match gate_over_window(loop_, p, q, Some(env), &mut gate) {
        Some(()) => gated_verdict(loop_, p, q, &gate),
        None => (
            Decision::Unknown(
                "M9: pair set beyond the bounded enumeration the checker re-proves it in, \
                 distance not proven unique (F-1/F-6)".into(),
            ),
            None,
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::param_expr::ParamExpr;

    fn iv(name: &str, lo: i64, hi: i64) -> IV {
        IV::new(name, lo, hi, 1)
    }
    fn ivs1(lo: i64, hi: i64) -> Vec<IV> { vec![iv("i", lo, hi)] }

    fn acc_range(kind: AccessKind, r: RangeExpr) -> Access {
        Access {
            array_length: None,
            kind,
            base: "A".into(),
            index: vec![1],
            elem_size: 8,
            offset: OffsetValue::Const(0),
            expr: None,
            indirect: None,
            guard: None,
            range: Some(r),
            index_kind: IndexKind::Affine,
        }
    }

    fn acc_affine(index: Vec<i64>, offset: i64) -> Access {
        Access {
    array_length: None,
            kind: AccessKind::Read,
            base: "A".into(),
            index,
            elem_size: 8,
            offset: OffsetValue::Const(offset),
            expr: None,
            indirect: None,
            guard: None,
            range: None,
            index_kind: IndexKind::Affine,
        }
    }

    fn make_loop_1d(body: Vec<Access>) -> Loop {
        Loop { depth: 1, ivs: vec![iv("i", 0, 64)], body, recursion: None, chase: None, assertions: vec![] , scalars: vec![], stmts: None, atomics: vec![],}
    }

    // ---- range_interval ------------------------------------------------

    #[test]
    fn range_mod_valid() {
        let r = RangeExpr::Mod { iv: 0, modulus: 4 };
        assert_eq!(range_interval(&r, &ivs1(0, 64)), Some((0, 3)));
    }
    #[test]
    fn range_mod_invalid() {
        let r = RangeExpr::Mod { iv: 0, modulus: 0 };
        assert_eq!(range_interval(&r, &ivs1(0, 64)), None);
    }
    #[test]
    fn range_min_valid() {
        let r = RangeExpr::Min { iv: 0, cap: 32 };
        assert_eq!(range_interval(&r, &ivs1(0, 64)), Some((0, 32)));
    }
    #[test]
    #[test]
    fn range_min_saturated() {
        // A cap below the IV window clamps every iteration to the cap: the
        // exact interval is the single value -5, not "unknown".
        let r = RangeExpr::Min { iv: 0, cap: -5 };
        assert_eq!(range_interval(&r, &ivs1(0, 64)), Some((-5, -5)));
    }
    #[test]
    fn range_max_valid() {
        let r = RangeExpr::Max { iv: 0, floor: 16 };
        assert_eq!(range_interval(&r, &ivs1(0, 64)), Some((16, 63)));
    }
    #[test]
    fn range_max_saturated() {
        // A floor above the IV window clamps every iteration to the floor.
        let r = RangeExpr::Max { iv: 0, floor: 999 };
        assert_eq!(range_interval(&r, &ivs1(0, 64)), Some((999, 999)));
    }
    #[test]
    #[test]
    fn range_max_saturated_above() {
        let r = RangeExpr::Max { iv: 0, floor: 9999 };
        assert_eq!(range_interval(&r, &ivs1(0, 64)), Some((9999, 9999)));
    }

    // ---- disjoint / overlap --------------------------------------------

    #[test]
    fn disjoint_yes() { assert!(disjoint((0, 3), (8, 11))); }
    #[test]
    fn disjoint_no()  { assert!(!disjoint((0, 5), (3, 8))); }
    #[test]
    fn overlap_yes()  { assert_eq!(overlap((0, 5), (3, 8)), Some((3, 5))); }
    #[test]
    fn overlap_no()   { assert_eq!(overlap((0, 3), (4, 7)), None); }

    // ---- affine_interval -----------------------------------------------

    #[test]
    fn affine_interval_depth1() {
        let a = acc_affine(vec![2], 3);
        assert_eq!(affine_interval(&a, &ivs1(0, 64)), Some((3, 129)));
    }
    #[test]
    fn affine_interval_depth2() {
        let a = acc_affine(vec![1, 2], 0);
        let ivs = vec![iv("i", 0, 64), iv("j", 0, 64)];
        assert_eq!(affine_interval(&a, &ivs), Some((0, 189)));
    }

    // ---- same-shape -----------------------------------------------------

    #[test]
    fn decide_same_shape_mod() {
        let r = RangeExpr::Mod { iv: 0, modulus: 4 };
        let l = make_loop_1d(vec![
            acc_range(AccessKind::Write, r.clone()),
            acc_range(AccessKind::Read, r),
        ]);
        let (d, cert) = decide(&l, 0, 1);
        // `i mod 4` on both sides over [0,64): every residue class is named by
        // sixteen iterations, so the colliding pairs sit at 31 distinct
        // distances. That is audit finding F-1, and the uniqueness gate
        // refuses to certify one of them.
        assert!(
            matches!(&d, Decision::Unknown(r) if r == "M2b: dependence distance is not unique (F-1)"),
            "got {:?}",
            d
        );
        // B.2 (the §9.5 amendment): the decline keeps the existence fact the
        // gate proved — a colliding, cross-iteration pair — as a
        // `CarriedDependence` claim. No distance is certified.
        assert_carried_dependence(&l, 0, 1, &cert);
    }
    #[test]
    fn decide_same_shape_min() {
        let r = RangeExpr::Min { iv: 0, cap: 32 };
        let l = make_loop_1d(vec![
            acc_range(AccessKind::Write, r.clone()),
            acc_range(AccessKind::Read, r),
        ]);
        let (d, cert) = decide(&l, 0, 1);
        // `min(i, 32)` on both sides over [0,64): the saturated tail names
        // element 32 from thirty-two iterations, so the distance set has 63
        // elements. F-1: the gate refuses to certify one of them.
        assert!(
            matches!(&d, Decision::Unknown(r) if r == "M2b: dependence distance is not unique (F-1)"),
            "got {:?}",
            d
        );
        assert_carried_dependence(&l, 0, 1, &cert);
    }
    #[test]
    fn decide_same_shape_max() {
        let r = RangeExpr::Max { iv: 0, floor: 16 };
        let l = make_loop_1d(vec![
            acc_range(AccessKind::Write, r.clone()),
            acc_range(AccessKind::Read, r),
        ]);
        let (d, _) = decide(&l, 0, 1);
        // `max(i, 16)` on both sides over [0,64): the clamped head names
        // element 16 from seventeen iterations, so the distance set has 33
        // elements. F-1: the gate refuses to certify one of them.
        assert!(
            matches!(&d, Decision::Unknown(r) if r == "M2b: dependence distance is not unique (F-1)"),
            "got {:?}",
            d
        );
    }

    // ---- mixed ----------------------------------------------------------

    #[test]
    fn decide_mixed_disjoint() {
        let p_acc = acc_range(AccessKind::Write, RangeExpr::Mod { iv: 0, modulus: 4 });
        let mut q_acc = acc_affine(vec![1], 8);
        q_acc.kind = AccessKind::Read;
        let l = make_loop_1d(vec![p_acc, q_acc]);
        let (d, cert) = decide(&l, 0, 1);
        assert!(matches!(d, Decision::None));
        assert_eq!(cert.unwrap().level, "M2b");
    }
    #[test]
    fn decide_mixed_overlap() {
        let p_acc = acc_range(AccessKind::Write, RangeExpr::Mod { iv: 0, modulus: 4 });
        let mut q_acc = acc_affine(vec![1], 0);
        q_acc.kind = AccessKind::Read;
        let l = make_loop_1d(vec![p_acc, q_acc]);
        let (d, cert) = decide(&l, 0, 1);
        // `i mod 4` against plain `i` over [0,64): each residue is named by
        // sixteen iterations of the write side, so the distance set has many
        // elements. F-1: the gate refuses to certify one of them.
        assert!(
            matches!(&d, Decision::Unknown(r) if r == "M2b: dependence distance is not unique (F-1)"),
            "got {:?}",
            d
        );
        assert_carried_dependence(&l, 0, 1, &cert);
    }

    // ================================================================
    // F-6: a refutation is only worth emitting where `m0-check` can
    // re-prove it. The checker has no closed-form arm for a range
    // subscript whose location bounds overlap — which is exactly the
    // shape that reaches the pair walk — so it re-proves an absence
    // claim by enumerating the pair inside its own budget: 4096
    // executing iterations per access, `1 << 22` for the pair.
    // `ENUM_BUDGET` bounds one side only, and the walk is the square of
    // the window, so a window past 2048 is already past the pair cap.
    // ================================================================

    /// A window over `[0, hi)` with an even-stride write against a
    /// `mod 3` read offset by one: the write's realized set is the even
    /// numbers, the read's is `{1, 2, 3}`, so no pair collides at any
    /// window size. Their location *intervals* still overlap, which is
    /// what sends the pair to the walk rather than to the disjointness
    /// shortcut.
    fn f6_window(hi: i64) -> Loop {
        Loop {
            depth: 1,
            ivs: vec![iv("i", 0, hi)],
            body: vec![
                {
                    let mut a = acc_affine(vec![4], 0);
                    a.kind = AccessKind::Write;
                    a
                },
                {
                    let mut a = acc_range(AccessKind::Read, RangeExpr::Mod { iv: 0, modulus: 3 });
                    a.offset = OffsetValue::Const(1);
                    a
                },
            ],
            recursion: None,
            chase: None,
            assertions: vec![],
         scalars: vec![], stmts: None, atomics: vec![],}
    }

    #[test]
    fn f6_wide_window_refutation_is_declined() {
        // A 3000-iteration window: inside `ENUM_BUDGET` (4096), but the
        // pair walk is 9M — past the checker's `1 << 22`.
        let l = f6_window(3000);
        let (d, c) = decide(&l, 0, 1);
        assert!(
            matches!(&d, Decision::Unknown(r) if r.contains("distance not proven unique")),
            "got {:?}",
            d
        );
        assert!(c.is_none(), "a declined claim must carry no certificate");
    }

    #[test]
    fn f6_refutation_inside_the_budget_is_kept() {
        // The same shape over a 2000-iteration window: the pair walk is
        // 4M, inside the checker's `1 << 22`, so the absence is still
        // certified. This is the case the guard must not swallow.
        let l = f6_window(2000);
        let (d, c) = decide(&l, 0, 1);
        assert!(matches!(d, Decision::None), "got {:?}", d);
        let cert = c.expect("an in-budget refutation keeps its certificate");
        assert!(matches!(cert.claim, Claim::None));
        assert!(matches!(cert.witness, Witness::UnsatProof { .. }));
    }

    #[test]
    fn f6_budget_matches_the_shared_helper() {
        let wide = f6_window(3000);
        let narrow = f6_window(2000);
        assert!(!super::super::m0::refutation_fits_checker_budget(&wide, 0, 1));
        assert!(super::super::m0::refutation_fits_checker_budget(&narrow, 0, 1));
    }

    #[test]
    fn f6_env_aware_walk_is_bounded_too() {
        // The M9 (ModParam) arm walks the same pair, so it is bounded by
        // the same rule: a wide window declines rather than certify.
        let mut l = f6_window(3000);
        for a in &mut l.body {
            a.range = Some(RangeExpr::ModParam {
                iv: 0,
                modulus: ParamExpr::Param("m".into()),
            });
        }
        let env = vec![("m".to_string(), 3i64)];
        let (d, c) = decide_param(&l, 0, 1, &env);
        assert!(
            matches!(&d, Decision::Unknown(r) if r.contains("distance not proven unique")),
            "got {:?}",
            d
        );
        assert!(c.is_none(), "a declined claim must carry no certificate");
    }
    // ================================================================
    // M9 property fuzz: random ModParam/Mod mixes, env values, offsets.
    // Compares decide_param against brute-force enumeration over the
    // IV range with the modulus resolved against env.
    // ================================================================

    fn xorshift9(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    fn range_loc9(access: &Access, i: i64, env: &[(String, i64)]) -> Option<i64> {
        let off = access.offset.as_const()?;
        if let Some(r) = access_range(access) {
            let base = match r {
                RangeExpr::Mod { modulus, .. } => {
                    if *modulus <= 0 { return None; }
                    i.rem_euclid(*modulus)
                }
                RangeExpr::ModParam { modulus, .. } => {
                    let m = modulus.eval(env)?;
                    if m <= 0 { return None; }
                    i.rem_euclid(m)
                }
                RangeExpr::Min { cap, .. } => i.min(*cap),
                RangeExpr::Max { floor, .. } => i.max(*floor),
            };
            Some(base + off)
        } else {
            let c = access.index.first().copied().unwrap_or(0);
            Some(c * i + off)
        }
    }

    #[derive(Debug)]
    enum Expected9 { Exact(i64), None, Unknown }

    fn brute9(
        ap: &Access, aq: &Access, lo: i64, hi: i64, env: &[(String, i64)],
    ) -> Expected9 {
        let mut writes = Vec::new();
        for i in lo..hi {
            match range_loc9(ap, i, env) {
                Some(v) => writes.push(v),
                None => return Expected9::Unknown,
            }
        }
        for j in lo..hi {
            match range_loc9(aq, j, env) {
                Some(v) => {
                    if writes.contains(&v) {
                        return Expected9::Exact(0);
                    }
                }
                None => return Expected9::Unknown,
            }
        }
        Expected9::None
    }

    #[test]
    fn fuzz_m9_property() {
        let mut state: u64 = 0x9e3779b97f4a7c15;
        let mut tested = 0u64;
        let mut unsound = 0u64;
        let mut conservative = 0u64;
        let mut panics = 0u64;
        let mut examples: Vec<String> = Vec::new();

        for _ in 0..3000 {
            // Random modulus value for env.
            let p_val = (xorshift9(&mut state) % 8) as i64;  // 0..7, includes 0 and 1
            let env = vec![("p".to_string(), p_val)];

            // Write side: random range.
            let wr = match xorshift9(&mut state) % 4 {
                0 => None,
                1 => Some(RangeExpr::Mod { iv: 0, modulus: (xorshift9(&mut state) % 6) as i64 + 1 }),
                2 => Some(RangeExpr::ModParam { iv: 0, modulus: ParamExpr::Param("p".into()) }),
                _ => Some(RangeExpr::Min { iv: 0, cap: (xorshift9(&mut state) % 16) as i64 }),
            };

            // Read side: random range.
            let rr = match xorshift9(&mut state) % 4 {
                0 => None,
                1 => Some(RangeExpr::Mod { iv: 0, modulus: (xorshift9(&mut state) % 6) as i64 + 1 }),
                2 => Some(RangeExpr::ModParam { iv: 0, modulus: ParamExpr::Param("p".into()) }),
                _ => Some(RangeExpr::Max { iv: 0, floor: (xorshift9(&mut state) % 16) as i64 }),
            };

            // Ensure at least one side uses ModParam so decide_param is exercised.
            let uses_p = matches!(wr, Some(RangeExpr::ModParam { .. }))
                      || matches!(rr, Some(RangeExpr::ModParam { .. }));
            if !uses_p { continue; }

            let off_p = (xorshift9(&mut state) % 5) as i64 - 2;
            let off_q = (xorshift9(&mut state) % 5) as i64 - 2;

            let l = Loop {
                depth: 1,
                ivs: vec![IV::new("i", 0, 16, 1)],
                body: vec![
                    Access {
    array_length: None,
                        kind: AccessKind::Write, base: "A".into(),
                        index: vec![0], elem_size: 8,
                        offset: OffsetValue::Const(off_p),
                        expr: None, indirect: None, guard: None,
                        range: wr.clone(),
                        index_kind: IndexKind::Affine,
                    },
                    Access {
    array_length: None,
                        kind: AccessKind::Read, base: "A".into(),
                        index: vec![0], elem_size: 8,
                        offset: OffsetValue::Const(off_q),
                        expr: None, indirect: None, guard: None,
                        range: rr.clone(),
                        index_kind: IndexKind::Affine,
                    },
                ],
                recursion: None, chase: None, assertions: vec![],
             scalars: vec![], stmts: None, atomics: vec![],};

            let expected = brute9(&l.body[0], &l.body[1], 0, 16, &env);

            // Guard against modulus=0 panics.
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                decide_param(&l, 0, 1, &env)
            }));
            let (d, _) = match r {
                Ok(x) => x,
                Err(_) => { panics += 1; continue; }
            };
            tested += 1;

            let ok = match (&expected, &d) {
                (Expected9::Unknown, Decision::Unknown(_)) => true,
                (Expected9::Unknown, _) => false,
                (Expected9::None, Decision::None) => true,
                (Expected9::None, Decision::Unknown(_)) => { conservative += 1; true }
                (Expected9::None, _) => false,
                (Expected9::Exact(_), Decision::Exact(_)) => true,
                (Expected9::Exact(_), Decision::Unknown(_)) => { conservative += 1; true }
                (Expected9::Exact(_), _) => false,
            };
            if !ok {
                unsound += 1;
                if examples.len() < 10 {
                    examples.push(format!(
                        "wr={:?} rr={:?} off_p={} off_q={} p_val={} expected={:?} got={:?}",
                        wr, rr, off_p, off_q, p_val, expected, d
                    ));
                }
            }
        }

        println!("M9 fuzz: tested={} unsound={} conservative={} panics={}",
                 tested, unsound, conservative, panics);
        for ex in &examples { println!("  UNSOUND {}", ex); }
        assert_eq!(panics, 0, "M9 panicked on {} cases", panics);
        assert_eq!(unsound, 0, "M9 fuzz found {} unsound cases", unsound);
    }

    // ---- Exact witness search (replaces the old capped scan) ---------------

    #[test]
    fn exact_witness_beyond_old_scan() {
        // ivs [8000, 100000): write `i mod p` (p = 10000), read `i - 6000`.
        // Overlap of the location intervals is [2000, 9999]. Every common
        // location below 8000 has a residue below `lower` -- the old
        // solve_side rejected those (it only checked the residue itself),
        // and the first location the old code could accept (8000) sits
        // 6000 candidates past the overlap start, beyond its 4096-candidate
        // scan. The exact search must find l = 2000 with i = 12000, j = 8000.
        let wr = RangeExpr::ModParam {
            iv: 0,
            modulus: crate::param_expr::ParamExpr::Param("p".into()),
        };
        let l = Loop {
            depth: 1,
            ivs: vec![iv("i", 8000, 100_000)],
            body: vec![
                acc_range(AccessKind::Write, wr),
                acc_affine(vec![1], -6000),
            ],
            recursion: None,
            chase: None,
            assertions: vec![],
         scalars: vec![], stmts: None, atomics: vec![],};
        let env = vec![("p".to_string(), 10000i64)];
        let (d, cert) = decide_param(&l, 0, 1, &env);
        // The window is [8000, 100000) -- 92000 iterations, far past the
        // budget the checker itself enforces -- so M2b cannot enumerate the
        // pair set and cannot prove the distance unique. It used to certify
        // `Exact([-4000])` from the closed-form witness (i=12000, j=8000), but
        // the write side is `i mod 10000`, so that pair is one of ten distinct
        // distances. F-1: the honest answer is Unknown.
        assert!(
            matches!(&d, Decision::Unknown(r) if r.contains("distance not proven unique")),
            "got {:?}",
            d
        );
        assert!(cert.is_none());
        // The witness the closed-form search used to name is still a real
        // colliding pair -- `12000 mod 10000 == 2000` and `8000 - 6000 == 2000`
        // -- which is why the old claim was existentially sound and only its
        // *uniqueness* was wrong.
        assert_eq!(12000i64 % 10000, 8000i64 - 6000);
    }

    #[test]
    fn realized_sets_cover_every_range_kind() {
        // Mod, non-wrapping window.
        let a = acc_range(AccessKind::Write, RangeExpr::Mod { iv: 0, modulus: 100 });
        let r = realized_set(&a, &ivs1(0, 30), None).unwrap();
        assert_eq!(r, Realized::Interval(0, 29));
        // Mod, wrapping window.
        let r = realized_set(&a, &ivs1(90, 110), None).unwrap();
        assert_eq!(r, Realized::TwoIntervals((90, 99), (0, 9)));
        // Mod, window wider than modulus.
        let r = realized_set(&a, &ivs1(0, 250), None).unwrap();
        assert_eq!(r, Realized::Interval(0, 99));
        // Min / Max are contiguous intervals.
        let a = acc_range(AccessKind::Write, RangeExpr::Min { iv: 0, cap: 10 });
        let r = realized_set(&a, &ivs1(0, 30), None).unwrap();
        assert_eq!(r, Realized::Interval(0, 10));
        let a = acc_range(AccessKind::Write, RangeExpr::Max { iv: 0, floor: 10 });
        let r = realized_set(&a, &ivs1(0, 30), None).unwrap();
        assert_eq!(r, Realized::Interval(10, 29));
        // Affine is a progression (both directions).
        let a = acc_affine(vec![3], 5);
        let r = realized_set(&a, &ivs1(0, 4), None).unwrap();
        assert_eq!(r, Realized::Progression { start: 5, step: 3, count: 4 });
        let a = acc_affine(vec![-2], 5);
        let r = realized_set(&a, &ivs1(0, 3), None).unwrap();
        assert_eq!(r, Realized::Progression { start: 1, step: 2, count: 3 });
    }

    #[test]
    fn min_common_unit_cases() {
        let i = |a, b| Realized::Interval(a, b);
        let p = |s, st, c| Realized::Progression { start: s, step: st, count: c };
        assert_eq!(min_common(&i(0, 10), &i(5, 20)), Some(5));
        assert_eq!(min_common(&i(0, 10), &i(11, 20)), None);
        assert_eq!(min_common(&i(0, 10), &p(7, 5, 10)), Some(7));
        assert_eq!(min_common(&i(0, 10), &p(12, 5, 10)), None);
        assert_eq!(min_common(&i(100, 200), &p(7, 5, 100)), Some(102));
        assert_eq!(min_common(&p(0, 4, 10), &p(2, 6, 10)), Some(8));
        assert_eq!(min_common(&p(0, 4, 10), &p(1, 6, 10)), None);
        assert_eq!(
            min_common(&Realized::TwoIntervals((90, 99), (0, 9)), &i(95, 200)),
            Some(95)
        );
    }

    #[test]
    fn fuzz_exact_search_vs_brute() {
        // Random side shapes over random windows (lower is often nonzero, to
        // exercise the residue-below-lower fix). The decision must be sound
        // against brute enumeration, and for these unit-step shapes the exact
        // search must also be *complete*: whenever brute force finds a
        // colliding pair, `decide`/`decide_param` reports Exact.
        let mut state: u64 = 0xe0ac_75ea_c400_0001;
        let mut rng = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mk = |kind: AccessKind, range: Option<RangeExpr>, off: i64| Access {
            array_length: None,
            kind,
            base: "A".into(),
            index: vec![1],
            elem_size: 8,
            offset: OffsetValue::Const(off),
            expr: None,
            indirect: None,
            guard: None,
            range,
            index_kind: IndexKind::Affine,
        };
        let mut tested = 0u64;
        let mut conservative = 0u64;
        let mut over_conservative = 0u64;
        let mut examples: Vec<String> = Vec::new();
        for _ in 0..4000 {
            let lo = (rng() % 20) as i64;
            let hi = lo + 1 + (rng() % 40) as i64;
            let wr = match rng() % 4 {
                0 => None,
                1 => Some(RangeExpr::Mod { iv: 0, modulus: (rng() % 12) as i64 + 1 }),
                2 => Some(RangeExpr::ModParam {
                    iv: 0,
                    modulus: crate::param_expr::ParamExpr::Param("p".into()),
                }),
                _ => Some(RangeExpr::Max { iv: 0, floor: (rng() % 30) as i64 }),
            };
            let rr = match rng() % 4 {
                0 => None,
                1 => Some(RangeExpr::Mod { iv: 0, modulus: (rng() % 12) as i64 + 1 }),
                2 => Some(RangeExpr::Min { iv: 0, cap: (rng() % 30) as i64 }),
                _ => Some(RangeExpr::Max { iv: 0, floor: (rng() % 30) as i64 }),
            };
            if wr.is_none() && rr.is_none() {
                continue; // M2b/M9 territory requires at least one range
            }
            let uses_modparam = matches!(wr, Some(RangeExpr::ModParam { .. }))
                || matches!(rr, Some(RangeExpr::ModParam { .. }));
            let off_p = (rng() % 9) as i64 - 4;
            let off_q = (rng() % 9) as i64 - 4;
            let env: Vec<(String, i64)> = vec![("p".into(), (rng() % 12) as i64 + 1)];
            let l = Loop {
                depth: 1,
                ivs: vec![iv("i", lo, hi)],
                body: vec![
                    mk(AccessKind::Write, wr.clone(), off_p),
                    mk(AccessKind::Read, rr.clone(), off_q),
                ],
                recursion: None,
                chase: None,
                assertions: vec![],
             scalars: vec![], stmts: None, atomics: vec![],};

            // Brute force over the full window (env-aware on both sides):
            // one colliding pair for the soundness checks, and the whole
            // DISTANCE SET for the F-1 check.
            let mut brute: Option<(i64, i64)> = None;
            let mut distances: Vec<i64> = Vec::new();
            for i in lo..hi {
                let li = match access_location_env(&l.body[0], &[i], &env) {
                    Some(v) => v,
                    None => continue,
                };
                for j in lo..hi {
                    if let Some(lj) = access_location_env(&l.body[1], &[j], &env) {
                        if li == lj {
                            if brute.is_none() {
                                brute = Some((i, j));
                            }
                            let dd = j - i;
                            if !distances.contains(&dd) {
                                distances.push(dd);
                            }
                        }
                    }
                }
            }

            let (d, _) = if uses_modparam {
                decide_param(&l, 0, 1, &env)
            } else {
                decide(&l, 0, 1)
            };
            tested += 1;
            match (&d, brute) {
                (Decision::Exact(_), Some(_)) => {}
                (Decision::Exact(_), None) => {
                    panic!(
                        "false Exact: wr={:?} rr={:?} lo={} hi={} offs=({}, {}) env={:?}",
                        wr, rr, lo, hi, off_p, off_q, env
                    );
                }
                (Decision::None, Some(_)) => {
                    panic!("false None: wr={:?} rr={:?} lo={} hi={}", wr, rr, lo, hi);
                }
                // A pair the analyzer declines. F-1 makes this legitimate, but
                // only when the distance really is not unique: the oracle's
                // distance set must hold more than one vector. A decline on a
                // genuinely unique pair is lost coverage, and this fuzzer is
                // what says so.
                (_, Some(_)) => {
                    if distances.len() <= 1 {
                        over_conservative += 1;
                        if examples.len() < 5 {
                            examples.push(format!(
                                "UNIQUE BUT DECLINED wr={:?} rr={:?} lo={} hi={} offs=({}, {}) env={:?} distances={:?}",
                                wr, rr, lo, hi, off_p, off_q, env, distances
                            ));
                        }
                    }
                    conservative += 1;
                }
                (_, None) => {}
            }
        }
        println!(
            "exact search fuzz: tested={} conservative={} over-conservative={}",
            tested, conservative, over_conservative
        );
        for ex in &examples {
            println!("  {}", ex);
        }
        assert_eq!(
            over_conservative, 0,
            "exact search declined {} pairs whose distance really is unique",
            over_conservative
        );
    }

    // ================================================================
    // `IndexKind::Range` — the OTHER encoding of the same idea.
    //
    // `Access.range` and `IndexKind::Range` are two spellings of one
    // subscript (`src/ir/mod.rs`'s `RangeExpr` doc), and the IR is explicit
    // that when either is present `index` is a stale placeholder that MUST
    // NOT be read. The dispatcher routes a pair to M2b as soon as *either*
    // access carries `Access.range`, so a pair whose other access spells its
    // range through `index_kind` lands here too — and the arms that matched
    // on `access.range` alone fell through to `affine_interval` /
    // `access_location`, which read that placeholder. The pair was then
    // decided against a subscript the program never evaluates.
    //
    // Every test below is judged by a brute-force oracle written in this
    // module (`oracle_location` / `oracle_distances`), transcribed from the
    // IR's documented semantics and sharing no code with the decision path.
    // ================================================================

    /// An access whose subscript is a bounded range carried by
    /// `IndexKind::Range`, with `index` set to the stale placeholder the IR
    /// says it becomes. `range` stays `None` — that is the whole point of the
    /// second encoding.
    fn acc_range_kind(kind: AccessKind, r: RangeExpr, stale: Vec<i64>, off: i64) -> Access {
        Access {
            array_length: None,
            kind,
            base: "A".into(),
            index: stale,
            elem_size: 8,
            offset: OffsetValue::Const(off),
            expr: None,
            indirect: None,
            guard: None,
            range: None,
            index_kind: IndexKind::Range(r),
        }
    }

    /// A depth-1 nest over `[lo, hi)`.
    fn loop_window(lo: i64, hi: i64, body: Vec<Access>) -> Loop {
        Loop {
            depth: 1,
            ivs: vec![iv("i", lo, hi)],
            body,
            recursion: None,
            chase: None,
            assertions: vec![],
            scalars: vec![],
            stmts: None,
            atomics: vec![],
        }
    }

    /// The location a range expression names at iteration `i`, transcribed
    /// from `src/ir/mod.rs`'s `RangeExpr` documentation. `ModParam` is `None`:
    /// no environment is bound here.
    fn oracle_range(r: &RangeExpr, i: i64) -> Option<i64> {
        match r {
            RangeExpr::Mod { modulus, .. } => {
                if *modulus <= 0 {
                    return None;
                }
                Some(i.rem_euclid(*modulus))
            }
            RangeExpr::ModParam { .. } => None,
            RangeExpr::Min { cap, .. } => Some(i.min(*cap)),
            RangeExpr::Max { floor, .. } => Some(i.max(*floor)),
        }
    }

    /// The location one access names at iteration `i`.
    ///
    /// A range encoding — from **either** field — plus the offset, with
    /// `index` ignored as the stale placeholder the IR says it is. Written
    /// independently of `access_location` so the oracle cannot inherit a bug
    /// from the code it judges.
    fn oracle_location(a: &Access, i: i64) -> Option<i64> {
        let off = a.offset.as_const()?;
        match (&a.range, &a.index_kind) {
            (Some(r), _) => oracle_range(r, i)?.checked_add(off),
            (None, IndexKind::Range(r)) => oracle_range(r, i)?.checked_add(off),
            (None, IndexKind::Affine) => {
                let c = *a.index.first()?;
                c.checked_mul(i)?.checked_add(off)
            }
            _ => None,
        }
    }

    /// The true distance set of `(p, q)`: every `j - i` for which the two
    /// accesses name the same location. Computed by enumerating the window
    /// and simulating both accesses — the brute-force ground truth.
    fn oracle_distances(l: &Loop, p: usize, q: usize) -> Vec<i64> {
        // The dispatcher's own stage-1 / stage-2 rejects, for the same reason
        // it gives them: different bases cannot depend, two reads cannot.
        if l.body[p].base != l.body[q].base {
            return Vec::new();
        }
        if l.body[p].kind == AccessKind::Read && l.body[q].kind == AccessKind::Read {
            return Vec::new();
        }
        let iv0 = &l.ivs[0];
        let mut out: Vec<i64> = Vec::new();
        for i in iv0.lower..iv0.upper {
            let li = match oracle_location(&l.body[p], i) {
                Some(v) => v,
                None => continue,
            };
            for j in iv0.lower..iv0.upper {
                if oracle_location(&l.body[q], j) == Some(li) {
                    let d = j - i;
                    if !out.contains(&d) {
                        out.push(d);
                    }
                }
            }
        }
        out
    }

    /// Assert a certificate is the B.2 `CarriedDependence` existence claim (the
    /// §9.5 amendment): the claim kind, an `IntSolution` witness — the shape
    /// `m0-check` re-derives against the loop file — a **cross-iteration**
    /// pair (a same-iteration collision is loop-independent and the checker's
    /// arm refuses it), and a pair that really collides under the oracle's own
    /// location model. The claim certifies no distance and no level, so
    /// nothing about the distance set is asserted here.
    fn assert_carried_dependence(l: &Loop, p: usize, q: usize, cert: &Option<Certificate>) {
        let c = match cert {
            Some(c) => c,
            None => panic!("the F-1 decline carries a CarriedDependence cert, got None"),
        };
        assert!(
            matches!(c.claim, Claim::CarriedDependence),
            "the F-1 decline carries the existence claim, got {:?}",
            c.claim
        );
        let (i, j) = match &c.witness {
            Witness::IntSolution { i, j } => (i.clone(), j.clone()),
            other => panic!("the existence claim is witnessed by a pair, got {:?}", other),
        };
        assert!(
            i.iter().zip(j.iter()).any(|(a, b)| a != b),
            "a carried dependence is cross-iteration: i={:?} j={:?}",
            i,
            j
        );
        let li = oracle_location(&l.body[p], i[0]).expect("the witness names a location");
        let lj = oracle_location(&l.body[q], j[0]).expect("the witness names a location");
        assert_eq!(li, lj, "the witness pair does not collide: {} != {}", li, lj);
    }

    /// Assert a verdict is sound against the oracle.
    ///
    /// One-sided in exactly the direction the output lattice allows: a wrong
    /// `Exact` or a wrong `None` is catastrophic and fails, a conservative
    /// `Unknown` is always safe. An `Exact` is additionally held to the F-1
    /// uniqueness gate — `Claim::Exact(d)` certifies *the* distance, so the
    /// oracle's true set must hold exactly that one element.
    fn assert_oracle_sound(l: &Loop, p: usize, q: usize, d: &Decision) {
        let true_set = oracle_distances(l, p, q);
        match d {
            Decision::Exact(dist) => {
                assert_eq!(dist.len(), 1, "M2b certifies a depth-1 distance");
                assert!(
                    true_set.contains(&dist[0]),
                    "Exact({:?}) is not a distance this loop has — true set {:?}",
                    dist,
                    true_set
                );
                assert_eq!(
                    true_set.len(),
                    1,
                    "Exact({:?}) certified on a non-unique distance set {:?} (F-1)",
                    dist,
                    true_set
                );
            }
            Decision::None => assert!(
                true_set.is_empty(),
                "None claimed but the true distance set is {:?}",
                true_set
            ),
            Decision::Unknown(_) => {}
        }
    }

    /// The minimized repro of the `IndexKind::Range` gap.
    ///
    /// Write `A[i % 2]` spelled through `IndexKind::Range` with the stale
    /// placeholder `index = [-2]`; read `A[min(j, 1) + 1]` spelled through
    /// `Access.range`. Over the window `[0, 2)`:
    ///
    /// | iteration | write names | read names |
    /// |---|---|---|
    /// | 0 | `0 % 2 = 0` | `min(0,1)+1 = 1` |
    /// | 1 | `1 % 2 = 1` | `min(1,1)+1 = 2` |
    ///
    /// so the only colliding pair is `(i=1, j=0)` at distance **-1**. The
    /// stale placeholder instead describes `A[-2i]`, whose locations over
    /// `[0,2)` are `{0, -2}` — disjoint from the read's `{1, 2}` — so the
    /// pre-fix arms took the disjointness shortcut and certified `None` on a
    /// pair that really collides. Measured pre-fix: `Decision::None` with an
    /// `M2b` `Claim::None` certificate, against a true distance set of
    /// `[-1]`.
    #[test]
    fn index_kind_range_repro_unsound_none_becomes_a_certified_exact() {
        let l = loop_window(
            0,
            2,
            vec![
                acc_range_kind(
                    AccessKind::Write,
                    RangeExpr::Mod { iv: 0, modulus: 2 },
                    vec![-2],
                    0,
                ),
                {
                    let mut a = acc_range(AccessKind::Read, RangeExpr::Min { iv: 0, cap: 1 });
                    a.offset = OffsetValue::Const(1);
                    a
                },
            ],
        );
        // The oracle's own account of the nest, so the expectation below is
        // read off ground truth rather than off the implementation.
        assert_eq!(oracle_distances(&l, 0, 1), vec![-1]);

        let (d, cert) = decide(&l, 0, 1);
        assert!(
            matches!(&d, Decision::Exact(v) if v == &[-1]),
            "got {:?}",
            d
        );
        let cert = cert.expect("a unique distance keeps its certificate");
        assert_eq!(cert.level, "M2b");
        assert!(matches!(cert.claim, Claim::Exact(ref v) if v == &[-1]));
        assert!(matches!(cert.witness, Witness::IntSolution { ref i, ref j }
            if i == &[1] && j == &[0]));
        assert_oracle_sound(&l, 0, 1, &d);
    }

    /// A disjoint pair where one side spells its range through
    /// `IndexKind::Range`: the refutation is real, and it is now *proved*
    /// rather than merely guessed.
    ///
    /// Write `A[i % 4]` (via `IndexKind::Range`, stale placeholder
    /// `index = [1]`) against read `A[max(j, 5)]` (via `Access.range`) over
    /// `[0, 8)`. The write names `{0,1,2,3}`, the read names `{5,6,7}` — no
    /// colliding pair at any distance. Pre-fix the write side was read as
    /// plain `A[i]`, whose interval `[0,7]` overlaps the read's `[5,7]`, so
    /// the pair went to the pair walk and came back `Unknown` (F-1: many
    /// distances). Measured pre-fix: `Unknown`. Post-fix the intervals are
    /// `[0,3]` and `[5,7]`, disjoint, so the absence is certified.
    #[test]
    fn index_kind_range_disjoint_refutation_is_certified() {
        let l = loop_window(
            0,
            8,
            vec![
                acc_range_kind(
                    AccessKind::Write,
                    RangeExpr::Mod { iv: 0, modulus: 4 },
                    vec![1],
                    0,
                ),
                acc_range(AccessKind::Read, RangeExpr::Max { iv: 0, floor: 5 }),
            ],
        );
        assert!(oracle_distances(&l, 0, 1).is_empty());

        let (d, cert) = decide(&l, 0, 1);
        assert!(matches!(d, Decision::None), "got {:?}", d);
        let cert = cert.expect("a disjoint pair keeps its refutation");
        assert_eq!(cert.level, "M2b");
        assert!(matches!(cert.claim, Claim::None));
        assert!(matches!(cert.witness, Witness::UnsatProof { .. }));
        assert_oracle_sound(&l, 0, 1, &d);
    }

    /// A colliding pair where one side spells its range through
    /// `IndexKind::Range`: the certified distance is the true one, and only
    /// when it is provably unique.
    ///
    /// Write `A[i % 4]` (via `IndexKind::Range`, stale placeholder
    /// `index = [2]`) against read `A[max(j, 2)]` (via `Access.range`) over
    /// `[2, 6)`. The write names `{2,3,0,1}` and the read names `{2,3,4,5}`,
    /// so the colliding pairs are `(2,2)` and `(3,3)` — both at distance 0,
    /// which is therefore the unique distance and is certifiable.
    ///
    /// The stale placeholder instead describes `A[2i]`, whose locations over
    /// `[2,6)` are `{4,6,8,10}`; against the read's `{2,3,4,5}` that collides
    /// only at `(i=2, j=4)`, distance **2** — a pair the program never
    /// performs (the write at `i=2` names element `2 % 4 = 2`, not `4`).
    /// Measured pre-fix: `Exact([2])` with an `M2b` certificate — a wrong
    /// `Exact`, the catastrophic direction. Post-fix: `Exact([0])`.
    #[test]
    fn index_kind_range_colliding_pair_certifies_the_true_unique_distance() {
        let l = loop_window(
            2,
            6,
            vec![
                acc_range_kind(
                    AccessKind::Write,
                    RangeExpr::Mod { iv: 0, modulus: 4 },
                    vec![2],
                    0,
                ),
                acc_range(AccessKind::Read, RangeExpr::Max { iv: 0, floor: 2 }),
            ],
        );
        assert_eq!(oracle_distances(&l, 0, 1), vec![0]);

        let (d, cert) = decide(&l, 0, 1);
        assert!(
            matches!(&d, Decision::Exact(v) if v == &[0]),
            "got {:?}",
            d
        );
        let cert = cert.expect("a unique distance keeps its certificate");
        assert!(matches!(cert.claim, Claim::Exact(ref v) if v == &[0]));
        assert!(matches!(cert.witness, Witness::IntSolution { ref i, ref j }
            if i == &[2] && j == &[2]));
        assert_oracle_sound(&l, 0, 1, &d);
    }

    /// The same colliding shape over a window where the distance is **not**
    /// unique: F-1 refuses, and the refusal is the sound answer.
    ///
    /// Write `A[i % 4]` (via `IndexKind::Range`, stale placeholder
    /// `index = [2]`) against read `A[max(j, 0)]` (via `Access.range`) over
    /// `[0, 8)`. The write names `{0,1,2,3}` and the read names `{0..7}`, so
    /// the colliding pairs sit at distances `{0, -4}` — two of them, and
    /// `Claim::Exact` may name only one.
    #[test]
    fn index_kind_range_non_unique_distance_is_refused_by_f1() {
        let l = loop_window(
            0,
            8,
            vec![
                acc_range_kind(
                    AccessKind::Write,
                    RangeExpr::Mod { iv: 0, modulus: 4 },
                    vec![2],
                    0,
                ),
                acc_range(AccessKind::Read, RangeExpr::Max { iv: 0, floor: 0 }),
            ],
        );
        let true_set = oracle_distances(&l, 0, 1);
        assert_eq!(true_set, vec![0, -4]);

        let (d, cert) = decide(&l, 0, 1);
        assert!(
            matches!(&d, Decision::Unknown(r) if r == "M2b: dependence distance is not unique (F-1)"),
            "got {:?}",
            d
        );
        assert_carried_dependence(&l, 0, 1, &cert);
        assert_oracle_sound(&l, 0, 1, &d);
    }

    /// The plain-affine control: the arms that already worked are unchanged.
    ///
    /// Three shapes, all with **no** `IndexKind::Range` anywhere, so
    /// `access_range` resolves exactly what `&access.range` resolved before
    /// the fix and every verdict below is the one this module always gave.
    #[test]
    fn plain_affine_control_is_unchanged() {
        // (a) No range on either access: M2b declines, naming itself.
        let plain = loop_window(
            0,
            16,
            vec![
                {
                    let mut a = acc_affine(vec![1], 0);
                    a.kind = AccessKind::Write;
                    a
                },
                acc_affine(vec![1], 0),
            ],
        );
        let (d, cert) = decide(&plain, 0, 1);
        assert!(
            matches!(&d, Decision::Unknown(r) if r == "M2b: no range on either access"),
            "got {:?}",
            d
        );
        assert!(cert.is_none());

        // (b) `Access.range` against a plain affine access, disjoint: the
        // mixed arm's refutation, unchanged.
        let disjoint = loop_window(
            0,
            64,
            vec![
                acc_range(AccessKind::Write, RangeExpr::Mod { iv: 0, modulus: 4 }),
                {
                    let mut a = acc_affine(vec![1], 8);
                    a.kind = AccessKind::Read;
                    a
                },
            ],
        );
        let (d, cert) = decide(&disjoint, 0, 1);
        assert!(matches!(d, Decision::None), "got {:?}", d);
        assert_eq!(cert.expect("the mixed refutation keeps its certificate").level, "M2b");
        assert_oracle_sound(&disjoint, 0, 1, &d);

        // (c) `Access.range` against a plain affine access, overlapping: the
        // F-1 refusal, unchanged.
        let overlap = loop_window(
            0,
            64,
            vec![
                acc_range(AccessKind::Write, RangeExpr::Mod { iv: 0, modulus: 4 }),
                {
                    let mut a = acc_affine(vec![1], 0);
                    a.kind = AccessKind::Read;
                    a
                },
            ],
        );
        let (d, cert) = decide(&overlap, 0, 1);
        assert!(
            matches!(&d, Decision::Unknown(r) if r == "M2b: dependence distance is not unique (F-1)"),
            "got {:?}",
            d
        );
        assert_carried_dependence(&overlap, 0, 1, &cert);
        assert_oracle_sound(&overlap, 0, 1, &d);
    }

    // ================================================================
    // A focused differential over the shapes the `Range` fuzz population
    // draws, judged by the brute-force oracle above.
    //
    // Every nest carries at least one `Access.range` — the field the
    // dispatcher routes on — so calling [`decide`] here is exactly the pair
    // the dispatcher hands this module. The other access is drawn from the
    // same space the population uses: a second `Access.range`, an
    // `IndexKind::Range`, a plain affine subscript, or a non-affine
    // `index_kind` this module has no evaluator for.
    //
    // Two assertions, one per class of other side:
    //
    // * range-carrying or plain affine — the verdict is checked against the
    //   oracle. A wrong `Exact` or a wrong `None` fails; `Unknown` is always
    //   allowed, and an `Exact` is additionally held to F-1 uniqueness.
    // * a non-affine `index_kind` — the pair is **declined**. M2b cannot
    //   evaluate that subscript, and the `index` placeholder it would
    //   otherwise read is documented as one that MUST NOT be read, so
    //   answering anything but `Unknown` would decide the pair against a
    //   subscript the program never evaluates.
    // ================================================================

    /// Which spelling the "other" access uses.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum OtherSide {
        /// A second `Access.range`.
        RangeField,
        /// `IndexKind::Range` — the second encoding of the same idea.
        RangeKind,
        /// A plain affine subscript, where `index` is *not* stale.
        Affine,
        /// A non-affine `index_kind` M2b cannot evaluate.
        NonAffine,
    }

    /// Whether the other side's subscript is one this module can evaluate.
    fn other_is_evaluable(o: OtherSide) -> bool {
        o != OtherSide::NonAffine
    }

    #[test]
    fn fuzz_range_population_shapes_vs_brute_force() {
        let mut state: u64 = 0x5eed_1a4e_0f_2b_8d1;
        let mut rng = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let draw_range = |rng: &mut dyn FnMut() -> u64| match rng() % 3 {
            0 => RangeExpr::Mod { iv: 0, modulus: (rng() % 9) as i64 + 1 },
            1 => RangeExpr::Min { iv: 0, cap: (rng() % 14) as i64 - 4 },
            _ => RangeExpr::Max { iv: 0, floor: (rng() % 14) as i64 - 4 },
        };

        let mut judged = 0u64;
        let mut declined = 0u64;
        let mut unsound: Vec<String> = Vec::new();
        let mut bad_decline: Vec<String> = Vec::new();

        for _ in 0..6000 {
            let lo = (rng() % 12) as i64 - 6;
            let hi = lo + 1 + (rng() % 14) as i64;
            let other = match rng() % 4 {
                0 => OtherSide::RangeField,
                1 => OtherSide::RangeKind,
                2 => OtherSide::Affine,
                _ => OtherSide::NonAffine,
            };
            let off_p = (rng() % 9) as i64 - 4;
            let off_q = (rng() % 9) as i64 - 4;

            // The range-carrying side: `Access.range`, so the dispatcher
            // routes the pair here.
            let p = {
                let mut a = acc_range(AccessKind::Write, draw_range(&mut rng));
                a.offset = OffsetValue::Const(off_p);
                a
            };
            // The other side, in the spelling this round drew.
            let q = match other {
                OtherSide::RangeField => {
                    let mut a = acc_range(AccessKind::Read, draw_range(&mut rng));
                    a.offset = OffsetValue::Const(off_q);
                    a
                }
                OtherSide::RangeKind => acc_range_kind(
                    AccessKind::Read,
                    draw_range(&mut rng),
                    vec![(rng() % 5) as i64 - 2],
                    off_q,
                ),
                OtherSide::Affine => {
                    let c = (rng() % 5) as i64 - 2;
                    let mut a = acc_affine(vec![c], off_q);
                    a.kind = AccessKind::Read;
                    a
                }
                OtherSide::NonAffine => {
                    // `A[i*i]`: a subscript whose `index` is a stale
                    // placeholder, exactly as a `Product` declares.
                    let mut a = Access {
    array_length: None,
                        kind: AccessKind::Read,
                        base: "A".into(),
                        index: vec![(rng() % 5) as i64 - 2],
                        elem_size: 8,
                        offset: OffsetValue::Const(off_q),
                        expr: None,
                        indirect: None,
                        guard: None,
                        range: None,
                        index_kind: IndexKind::Product(IndexExpr::Mul(
                            Box::new(IndexExpr::IV(0)),
                            Box::new(IndexExpr::IV(0)),
                        )),
                    };
                    a.kind = AccessKind::Read;
                    a
                }
            };

            let l = loop_window(lo, hi, vec![p, q]);
            let (d, _cert) = decide(&l, 0, 1);

            if !other_is_evaluable(other) {
                if !matches!(d, Decision::Unknown(_)) {
                    bad_decline.push(format!(
                        "other={:?} lo={} hi={} offs=({}, {}) — got {:?}, must decline",
                        other, lo, hi, off_p, off_q, d
                    ));
                } else {
                    declined += 1;
                }
                continue;
            }

            judged += 1;
            let true_set = oracle_distances(&l, 0, 1);
            let bad = match &d {
                Decision::Exact(dist) => {
                    dist.len() != 1
                        || !true_set.contains(&dist[0])
                        || true_set.len() != 1
                }
                Decision::None => !true_set.is_empty(),
                Decision::Unknown(_) => false,
            };
            if bad {
                unsound.push(format!(
                    "other={:?} lo={} hi={} offs=({}, {}) — got {:?}, true set {:?}",
                    other, lo, hi, off_p, off_q, d, true_set
                ));
            }
        }

        println!(
            "range-shape fuzz: judged={} declined={} unsound={} bad_decline={}",
            judged, declined, unsound.len(), bad_decline.len()
        );
        for s in unsound.iter().take(10) {
            println!("  UNSOUND {}", s);
        }
        for s in bad_decline.iter().take(10) {
            println!("  NOT DECLINED {}", s);
        }
        assert!(judged > 1000, "the differential judged only {} pairs", judged);
        assert!(
            unsound.is_empty(),
            "{} unsound verdict(s) on range-carrying pairs",
            unsound.len()
        );
        assert!(
            bad_decline.is_empty(),
            "{} pair(s) with a non-affine other side were answered instead of declined",
            bad_decline.len()
        );
    }

    /// The other half of the same contract: a range-carrying access against a
    /// subscript this level cannot evaluate is **declined**, not decided from
    /// the stale placeholder.
    ///
    /// `A[i % 4]` (via `Access.range`) against `A[i*i]` (a `Product`, whose
    /// `index` is a stale placeholder). The write names `{0,1,2,3}`; the read
    /// names `{0,1,4,9,16,25,36,49}` over `[0,8)`, so the two really do
    /// collide — but the placeholder `index = [-2]` describes `A[-2i]`, whose
    /// locations are `{0,-2,-4,-6,-8,-10,-12,-14}` and which the pre-fix code
    /// read as the read side's subscript. Measured pre-fix on this exact nest:
    /// `Decision::None` with an `M2b` `Claim::None` certificate — an unsound
    /// refutation of a pair that collides. Post-fix: `Unknown`, no
    /// certificate, which is always sound.
    #[test]
    fn non_affine_other_side_is_declined_not_answered() {
        let l = loop_window(
            0,
            8,
            vec![
                acc_range(AccessKind::Write, RangeExpr::Mod { iv: 0, modulus: 4 }),
                Access {
    array_length: None,
                    kind: AccessKind::Read,
                    base: "A".into(),
                    index: vec![-2],
                    elem_size: 8,
                    offset: OffsetValue::Const(0),
                    expr: None,
                    indirect: None,
                    guard: None,
                    range: None,
                    index_kind: IndexKind::Product(IndexExpr::Mul(
                        Box::new(IndexExpr::IV(0)),
                        Box::new(IndexExpr::IV(0)),
                    )),
                },
            ],
        );
        // The oracle cannot model a `Product` subscript, so it is not asked to
        // judge this nest — the assertion is the refusal itself.
        let (d, cert) = decide(&l, 0, 1);
        assert!(
            matches!(
                &d,
                Decision::Unknown(r) if r == "M2b: a non-affine index kind this level cannot evaluate"
            ),
            "got {:?}",
            d
        );
        assert!(cert.is_none(), "a declined claim must carry no certificate");
    }
}
