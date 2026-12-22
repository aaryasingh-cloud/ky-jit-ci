//! The injectivity pre-filter: the 1µs answer for the family the solver
//! grinds on.
//!
//! # The family
//!
//! A same-base access pair whose two accesses carry the **same affine form**
//! (`index · iv + offset`, coefficient vector and constant offset equal) over
//! a box where that form is **not injective** — some level's coefficient is
//! zero and the level holds more than one value — collides *by construction*:
//! two iterations differing only at that level name the same element. The
//! distance set therefore holds at least two vectors (the zero vector and the
//! level's step), so the F-1 uniqueness gate's verdict is `NotUnique` and the
//! sound answer is `Unknown` plus the `CarriedDependence` existence claim.
//!
//! This is the CBLAS dgemm shape: `C[512·i + j]` written and read under a
//! free `l` of 512 values. The solver reaches the same verdict by
//! constructing a witness with a DFS over the whole 512³ box — measured at
//! 486ms–1.5s per loop, 99.8% of it inside `construct_witness_dfs`. The
//! witness this filter builds is the box's lower corner and the same corner
//! advanced one step at the free level: O(depth) arithmetic, the same claim,
//! the same decision, the same reason string.
//!
//! # The discipline
//!
//! The filter fires **only when it can reproduce the cascade's answer
//! exactly** — decision, reason string, and certificate. Every shape it
//! cannot model defers to the cascade unchanged:
//!
//! - a surface `expr`, an `indirect`, a `range`, a `guard`, or a non-affine
//!   `index_kind` on any access (those route to M2g/M2a/M2a5/M2b before M0,
//!   and their location semantics differ);
//! - a parametric offset (not a number this filter can reason about);
//! - scalar statements, chase or recursion metadata (M3/M5 transform the
//!   loop first);
//! - a witness the emission helper refuses (the F-6 `Le`-boundary doctrine):
//!   a witness the checker must reject is one the cascade would have had to
//!   replace, so deferring keeps the artifact stream identical.
//!
//! A wrong `Unknown` is impossible here — the collision is arithmetic, not a
//! search — and the filter never answers `None` or `Exact`, so it can never
//! license parallelism the loop does not have.

use crate::certificate::{Certificate, Claim, Witness};
use crate::decide::Decision;
use crate::ir::{CmpOp, IndexKind, Loop};

/// The cascade's answer for a same-base identical-form non-injective pair,
/// built without the solver — or `None` when this pair is not that shape (or
/// not one this filter can witness), in which case the caller runs the
/// cascade exactly as before.
pub fn identical_form_carried(
    loop_: &Loop,
    p: usize,
    q: usize,
) -> Option<(Decision, Option<Certificate>)> {
    let ap = &loop_.body[p];
    let aq = &loop_.body[q];

    // Only the plain-affine, metadata-free shapes M0 itself decides. The
    // routings at the top of `decide` send everything else elsewhere first.
    if loop_.chase.is_some() || loop_.recursion.is_some() || loop_.stmts.is_some() {
        return None;
    }
    // A non-positive stride makes the non-injectivity test (`span > step`)
    // true of a loop that executes nothing, and the artifact it would emit is
    // one the checker refuses. Decline instead — the same guard the walk
    // carries.
    if loop_.ivs.iter().any(|iv| iv.step <= 0) {
        return None;
    }
    for a in &loop_.body {
        if a.expr.is_some()
            || a.indirect.is_some()
            || a.range.is_some()
            || a.guard.is_some()
            || !matches!(a.index_kind, IndexKind::Affine)
        {
            return None;
        }
    }
    let (oi, oj) = match (ap.offset.as_const(), aq.offset.as_const()) {
        (Some(x), Some(y)) => (x, y),
        _ => return None,
    };
    // Identical forms: the same coefficient vector and the same constant.
    if ap.index != aq.index || oi != oj || ap.index.len() != loop_.depth {
        return None;
    }

    // Non-injective: some level's coefficient is zero AND the level's box
    // holds more than one value. Checked arithmetic — the crate forbids
    // panics and IV bounds are attacker-supplied JSON.
    let k = loop_.ivs.iter().enumerate().position(|(k, iv)| {
        ap.index[k] == 0
            && iv
                .upper
                .checked_sub(iv.lower)
                .is_some_and(|span| span > iv.step)
    })?;

    // The witness: the box's lower corner, and the same corner advanced one
    // step at the free level. Both are in the box and on the lattice; the
    // level-k coefficient is zero, so both name the same element; they differ
    // at level k, so the collision is cross-iteration — exactly what the
    // `CarriedDependence` arm requires.
    let i: Vec<i64> = loop_.ivs.iter().map(|iv| iv.lower).collect();
    let mut j = i.clone();
    j[k] = j[k].checked_add(loop_.ivs[k].step)?;

    // The shared emission point (the F-6 boundary discipline included). A
    // witness it refuses is one the cascade would have replaced: defer.
    let cert = super::m0::carried_dependence_cert(loop_, (p, q), "M0", &i, &j)?;
    Some((
        Decision::Unknown("M0: dependence distance is not unique (F-1)".into()),
        Some(cert),
    ))
}

/// The depth-N complete difference-walk for the same-coefficient family.
///
/// Generalizes the depth-2 walk in `decide/m0.rs` (its Stage 6) to any depth:
/// enumerate the difference vector's first `depth - 1` components over each
/// level's realizability range `±(span - 1)`, solve the last component by
/// divisibility, check that an in-box placement of the pair exists, and feed
/// every feasible pair to the F-1 gate. Because the walk covers the COMPLETE
/// feasible set, the gate's answer is the true one — `Unique` (→ `Exact` with
/// the realized distance) or `NotUnique` (→ `Unknown` + `CarriedDependence`).
///
/// This is the family the solver's DFS grinds on: the 7-point 3-D Laplacian
/// (`U[16384i + 128j + k]` written and read at ±1/±128/±16384) measured
/// 318ms/loop, 99.7% of it inside `construct_witness_dfs`, because depth ≥ 3
/// falls through to the FM solver's witness search. The walk decides it in
/// ~63k integer operations — microseconds — with the TRUE answer (the
/// stencil's distance set is the singleton `{(0,0,1)}`, which the DFS path
/// reported as non-unique: sound, but imprecise).
///
/// Fires only for depth ≥ 3 plain-affine same-coefficient pairs: depth 1–2
/// already have their own complete walks upstream, and this filter must not
/// shadow them. Everything it cannot model — a non-affine index kind, an
/// indirect, a range, a guard, a parametric offset, a zero last-solvable
/// coefficient, a walk past the enumeration budget, or a witness the F-6/F-8
/// disciplines refuse — defers to the cascade unchanged.
pub fn same_coefficient_walk(
    loop_: &Loop,
    p: usize,
    q: usize,
) -> Option<(Decision, Option<Certificate>)> {
    let ap = &loop_.body[p];
    let aq = &loop_.body[q];
    if loop_.depth < 3 || loop_.chase.is_some() || loop_.recursion.is_some() || loop_.stmts.is_some()
    {
        return None;
    }
    // The lattice arithmetic assumes a positive stride: a non-positive step
    // makes the difference lattice degenerate and the odometer unbounded. The
    // fuzzer's out-of-contract population generates exactly those, so this is
    // a hang-guard, not a purity check — `Loop::validate` refuses them at the
    // binary's door, but `decide` is also called directly.
    if loop_.ivs.iter().any(|iv| iv.step <= 0) {
        return None;
    }
    // The walk models `Lt`/`Le` boxes ONLY, and the box a `Le` level really
    // executes is `[lower, upper]` — one step wider than `upper` suggests
    // (`m0::decide::m0::effective_exclusive_upper`). Reading the raw `upper`
    // undercounts the distance set, and where the shrunken set is a singleton
    // the F-1 gate answers `Unique` and the walk certifies an `Exact` that is
    // NOT the distance — the catastrophic direction, accepted by the checker
    // because the checker re-derives the witness pair, never the uniqueness.
    // A `Gt`/`Ge` IV ascending from below its upper executes nothing; the
    // cascade's answer there is the sound `Unknown`, so deferring keeps the
    // walk's answers exactly the cascade's. (Found by the wave-1 sweep: an
    // ordinary `<=` 3-D stencil certified `Exact([0,0,1])` over a true set of
    // three vectors.)
    if loop_.ivs.iter().any(|iv| !matches!(iv.bound_op, CmpOp::Lt | CmpOp::Le)) {
        return None;
    }
    if loop_.ivs.len() != loop_.depth {
        return None;
    }
    for a in &loop_.body {
        if a.expr.is_some()
            || a.indirect.is_some()
            || a.range.is_some()
            || a.guard.is_some()
            || !matches!(a.index_kind, IndexKind::Affine)
        {
            return None;
        }
    }
    let (op, oq) = match (ap.offset.as_const(), aq.offset.as_const()) {
        (Some(x), Some(y)) => (x, y),
        _ => return None,
    };
    // Same coefficient vector (any offsets — the identical-forms case is
    // `identical_form_carried`'s, which runs first).
    if ap.index != aq.index || ap.index.len() != loop_.depth {
        return None;
    }
    let c = &ap.index;
    // The level the walk solves for: the last one with a non-zero
    // coefficient. An all-zero vector with a non-zero offset never collides
    // (the cascade answers `None` for it, cheaply); with a zero offset it is
    // `identical_form_carried`'s non-injective family.
    let solved = (0..loop_.depth).rev().find(|&k| c[k] != 0)?;
    let delta = oq.checked_sub(op)?;
    // The realizability range per level: an in-box pair placement forces
    // `|d_k| <= span_k - 1`.
    let spans: Vec<i64> = loop_
        .ivs
        .iter()
        .map(|iv| {
            super::m0::effective_exclusive_upper(iv)
                .and_then(|u| u.checked_sub(iv.lower))
                .filter(|&s| s > 0)
        })
        .collect::<Option<Vec<i64>>>()?;
    // Budget: the walk is O(prod of the enumerated levels' ranges). Past the
    // cap, defer — the cascade is slow but sound.
    const WALK_BUDGET: i128 = 1 << 20;
    let mut size: i128 = 1;
    for k in 0..loop_.depth {
        if k == solved {
            continue;
        }
        size = size.checked_mul(2 * (spans[k] as i128) - 1)?;
        if size > WALK_BUDGET {
            return None;
        }
    }

    let mut gate = super::m4::DistanceGate::new();
    // The enumerated levels and each one's realizability range. A correct
    // mixed-radix odometer: every level independently spans
    // `[-range, +range]`, the last level advances first, and the first
    // level's wrap ends the walk. (An earlier version wrapped an inner
    // level straight to its negative corner while carrying the outer one,
    // which visited the inner negatives only paired with an incremented
    // outer value — the stencil's `(0, -1, 0)` was never reached and the
    // walk silently deferred to the slow path.)
    // The enumerated levels, ordered by DECREASING |coefficient| (the
    // stride-dominated level's range is pruned hardest by the feasibility
    // check below), enumerated as a plain mixed-radix odometer over each
    // level's LATTICE values — a realizable difference at level `k` is a
    // multiple of `iv.step`, because both ends of the pair sit on the level's
    // lattice. (The 60k-nest sweep forced this discipline: without it the
    // walk noted pairs like `(4,-1,4) vs (9,22,11)` on a `step=2` level whose
    // lattice is `-1,1,3,…` — `22` is not an iteration, so the "collision"
    // was arithmetic on a pair the program never performs.)
    //
    // The feasibility check is MULTIPLICATIVE (no division per visit): after
    // the fixed levels contribute `partial`, the unprocessed ones plus the
    // solved level can still move the total by at most `reach`, so the visit
    // is abandoned unless `delta - partial` sits inside `±reach`. That is the
    // same necessary condition an interval bound would enforce, at a fraction
    // of the cost — an earlier interval-narrowing version spent an i128
    // division per visit and made the non-prunable shapes two orders of
    // magnitude slower.
    let mut enumerated: Vec<usize> = (0..loop_.depth).filter(|&k| k != solved).collect();
    enumerated.sort_by_key(|&k| std::cmp::Reverse(c[k].unsigned_abs()));
    // Per enumerated level: the step, and the largest realizable difference.
    let estep: Vec<i64> = enumerated.iter().map(|&k| loop_.ivs[k].step).collect();
    let erange: Vec<i64> = enumerated
        .iter()
        .map(|&k| (spans[k] - 1) / loop_.ivs[k].step * loop_.ivs[k].step)
        .collect();
    // `reach_after[i]` = the largest contribution the levels from `i` on (plus
    // the solved level) can still make.
    let mut reach_after: Vec<i128> = vec![0; enumerated.len() + 1];
    for i in (0..enumerated.len()).rev() {
        let k = enumerated[i];
        reach_after[i] = reach_after[i + 1] + (c[k].unsigned_abs() as i128) * (erange[i] as i128);
    }
    let solved_step = loop_.ivs[solved].step;
    let solved_range = (spans[solved] - 1) / solved_step * solved_step;
    let solved_reach = (c[solved].unsigned_abs() as i128) * (solved_range as i128);

    let mut d = vec![0i64; loop_.depth];
    // The witness pair, allocated once and refilled per visit.
    let mut src = vec![0i64; loop_.depth];
    let mut dst = vec![0i64; loop_.depth];
    for (i, &k) in enumerated.iter().enumerate() {
        d[k] = -erange[i];
    }
    'walk: loop {
        // The multiplicative feasibility check, before any division.
        let mut partial: i128 = 0;
        let mut feasible = true;
        for (i, &k) in enumerated.iter().enumerate() {
            partial += (c[k] as i128) * (d[k] as i128);
            let reach = reach_after[i + 1] + solved_reach;
            let rem = delta as i128 - partial;
            if rem < -reach || rem > reach {
                feasible = false;
                break;
            }
        }
        if feasible {
            // Solve the last level by divisibility.
            let cs = c[solved] as i128;
            let rem = delta as i128 - partial;
            if rem % cs == 0 {
                let v = rem / cs;
                // The solved level's value must sit on ITS lattice too, and
                // inside its realizable range.
                if v % (solved_step as i128) == 0 && v.abs() <= solved_range as i128 {
                    d[solved] = v as i64;
                    // Realizability: an in-box, on-lattice placement of the
                    // pair must exist at every level.
                    let mut realizable = true;
                    for kk in 0..loop_.depth {
                        let iv = &loop_.ivs[kk];
                        let dst_lo = iv.lower.max(iv.lower - d[kk]);
                        let placed = align_up_to(dst_lo, iv.lower, iv.step);
                        // The effective upper: a `Le` level's last iteration
                        // IS `upper`, so the placement bound is one past it.
                        let excl = super::m0::effective_exclusive_upper(iv)?;
                        if placed >= excl {
                            realizable = false;
                            break;
                        }
                        dst[kk] = placed;
                        src[kk] = placed + d[kk];
                    }
                    if realizable && gate.note(&src, &dst) {
                        break 'walk;
                    }
                }
            }
        }
        // Advance: last enumerated level first, wrap-and-carry upward.
        let mut i = enumerated.len();
        loop {
            if i == 0 {
                break 'walk;
            }
            i -= 1;
            let level = enumerated[i];
            d[level] += estep[i];
            if d[level] > erange[i] {
                d[level] = -erange[i];
                continue;
            }
            break;
        }
    }

    match gate.uniqueness() {
        super::m4::DistanceUniqueness::NotUnique => Some((
            Decision::Unknown("M0: dependence distance is not unique (F-1)".into()),
            super::m0::carried_dependence_from_gate(loop_, (p, q), "M0", &gate),
        )),
        super::m4::DistanceUniqueness::Unique => {
            let (wi, wj) = gate.witness().expect("a Unique gate recorded a pair");
            // The F-8 boundary discipline and the assertion discipline: a
            // witness the checker must refuse is one the cascade would have
            // had to replace, so defer rather than emit a different artifact.
            if super::m0::witness_on_le_boundary(loop_, wi, wj)
                || !super::m13::witness_respects_assertions(loop_, wi, wj)
            {
                return None;
            }
            let mut dist = Vec::with_capacity(loop_.depth);
            for k in 0..loop_.depth {
                dist.push(wj[k].checked_sub(wi[k])?);
            }
            let cert = Certificate {
                level: "M0".into(),
                loop_hash: loop_.hash(),
                pair: (p, q),
                claim: Claim::Exact(dist.clone()),
                witness: Witness::IntSolution {
                    i: wi.to_vec(),
                    j: wj.to_vec(),
                },
                checker: "m0-check-v1".into(),
            };
            Some((Decision::Exact(dist), Some(cert)))
        }
        // No feasible difference: the pair is independent here, but the
        // cascade's own `None` path is the authority — defer.
        super::m4::DistanceUniqueness::Unproven => None,
    }
}

/// The smallest value `>= v` on the lattice `{lo + m·step}` — the alignment a
/// WITNESS PLACEMENT needs (an iteration, not a difference).
fn align_up_to(v: i64, lo: i64, step: i64) -> i64 {
    if step <= 1 {
        return v;
    }
    v + (lo - v).rem_euclid(step)
}

/// `ceil(a / b)` for `b > 0`, exact over the full i128 range.
fn ceil_div(a: i128, b: i128) -> i128 {
    -((-a).div_euclid(b))
}

/// `floor(a / b)` for `b > 0`, exact over the full i128 range.
fn floor_div(a: i128, b: i128) -> i128 {
    a.div_euclid(b)
}
