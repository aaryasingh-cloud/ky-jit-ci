use crate::certificate::*;
use crate::ir::*;
use crate::solver::{self, Constraint, SolveResult, System};
use super::{Decision, gcd_i64};

/// The decision procedure assumes a unit-step iteration space: every stage
/// reasons over the dense box `[lower, upper)`, which is the set of executions
/// only when `step == 1`.
///
/// That assumption is invisible on a step-1 loop but wrong on a stepped one. A
/// loop `for (i = 0; i < 2; i += 2)` runs only `i = 0`, yet the box `[0, 2)`
/// also contains `i = 1`; a witness drawn from the box can therefore name an
/// iteration the program never performs. The checker re-derives the lattice
/// itself and rejects such a witness (`access_executes_at`), so the failure
/// mode is a rejected certificate rather than a wrong answer -- but the level
/// is still wrong to emit it, and the same reasoning underlies its absence
/// claims.
///
/// So a stepped loop is normalised to an equivalent unit-step loop, decided
/// there, and the answer mapped back. See [`decide_stepped`].
pub fn decide(loop_: &Loop, p: usize, q: usize) -> (Decision, Option<Certificate>) {
    if loop_.recursion.is_none()
        && loop_.ivs.len() == loop_.depth
        && loop_.ivs.iter().any(|iv| iv.step != 1)
    {
        return decide_stepped(loop_, p, q);
    }
    decide_dense(loop_, loop_, p, q)
}

// ============================================================================
// The IV domain, in the IR's own terms (F-8)
// ============================================================================

/// The effective exclusive upper bound of `iv`: the loop runs
/// `lower, lower + step, ...` while strictly below it.
///
/// `Lt` keeps `upper`. `Le` admits `upper` itself, so the bound is
/// `upper + 1` — the IR's own reading of `i <= upper` (audit finding F-8,
/// pinned by `tests/witness_binding.rs`'s
/// `f8_a_le_trip_count_is_the_true_count_and_the_old_one_is_rejected`), the
/// conversion `decide::m3::cfg_ascending_bound` and
/// `certificate::emit::primary_iv_header_and_bound` both apply, and the
/// lattice the brute-force oracle in `tests/loop_fuzz.rs` walks. A walk that
/// reads `upper` regardless of `bound_op` therefore misses the boundary
/// iteration of every `Le` loop and computes its verdicts on a smaller domain
/// than the loop really executes — the systemic undercount the `BoundOp`
/// population of that fuzzer caught (`for (i = 0; i <= 5; ...)` never seeing
/// `i = 5`).
///
/// `Gt`/`Ge` keep `upper` too, and the reason is worth recording: the only
/// IVs in this tree carrying a descending `bound_op` on a positive step are
/// M3's rewrite products (`m3::transform`), whose `upper` is *already* the
/// effective exclusive bound — pinned by `tests/m3_loops/r005.json`, whose
/// transformed IV is `{lower: 1, upper: 65, step: 1, bound_op: Gt}` for a
/// recursion that runs `[1, 65)`. Nothing at this level distinguishes such a
/// product from a hand-written descending IV (which `Loop::validate` admits
/// and the loop-fuzz oracle models as executing nothing), so converting here
/// would walk M3's products one iteration past their end. Refusing a
/// descending IV instead — the checker's trip-count precedent — would
/// regress those fixtures from their pinned verdicts to `Unknown`. The
/// out-of-contract direct shape is the dispatcher's to refuse; this level
/// keeps walking `[lower, upper)`, which is exact for every loop the
/// dispatcher actually forwards.
pub fn effective_exclusive_upper(iv: &IV) -> Option<i64> {
    match iv.bound_op {
        CmpOp::Lt | CmpOp::Gt | CmpOp::Ge => Some(iv.upper),
        CmpOp::Le => iv.upper.checked_add(1),
    }
}

/// Snap `v` up onto the lattice `{origin + k*step : k >= 0}`.
///
/// A guard narrows an IV's domain to an interval, and the interval's lower
/// end need not be a lattice point: with `origin = -2, step = 3` a guard
/// `i >= 0` leaves `lo = 0`, a value the loop never assigns. Walking from
/// there visits phantom iterations *and* misses real ones — the off-lattice
/// walk the `Guard` population of `tests/loop_fuzz.rs` caught on stepped
/// nests. `m0-check`'s own `executing_iterations` snaps the same way before
/// it enumerates; this is that rule, shared so the producer and the checker
/// cannot drift apart on it.
///
/// The origin is passed explicitly because a narrowing walk holds the
/// *original* lower bound while it mutates the narrowed one, and the lattice
/// is the original's. The caller must have established `step > 0`; a
/// non-positive step runs no iteration at all and is handled by the caller's
/// own empty-domain arm.
pub fn snap_up_to_lattice(origin: i64, step: i64, v: i64) -> Option<i64> {
    let offset = v.checked_sub(origin)?;
    let rem = offset.rem_euclid(step);
    if rem == 0 {
        return Some(v);
    }
    let step_minus_rem = step.checked_sub(rem)?;
    v.checked_add(step_minus_rem)
}

/// Whether a witness names a `Le` boundary iteration — `iv == upper` on a
/// level whose `bound_op` is `Le`.
///
/// `m0-check` validates an `IntSolution` witness against the loop on disk
/// with `i[k] < ivs[k].upper` (`access_executes_at` → `iv_lattice_reached`,
/// and the same comparison in the `WithLoop`/`Rewrite` arms), so a witness
/// *at* the boundary is refused as out of bounds even though the iteration
/// really executes. The verdict stays sound — the collision is real — but
/// the artifact is unusable, and the F-6 doctrine this level already follows
/// for over-budget refutations is to answer `Unknown` rather than emit a
/// certificate the checker must reject. This predicate is what tells the two
/// cases apart; it is checked in original-loop coordinates, after any
/// normalisation has been mapped back.
pub fn witness_on_le_boundary(loop_: &Loop, i: &[i64], j: &[i64]) -> bool {
    let on_boundary = |values: &[i64]| -> bool {
        values
            .iter()
            .zip(loop_.ivs.iter())
            .any(|(v, iv)| iv.bound_op == CmpOp::Le && *v == iv.upper)
    };
    on_boundary(i) || on_boundary(j)
}

/// The `Unknown` a level answers when its only witness sits on a `Le`
/// boundary — see [`witness_on_le_boundary`].
pub fn le_boundary_decline(level: &str) -> Decision {
    Decision::Unknown(format!(
        "{}: witness sits on a Le boundary the checker's domain model excludes",
        level
    ))
}

// ============================================================================
// The B.2 carried-dependence claim (the §9.5 amendment, docs/stubs.md)
// ============================================================================

/// Build a [`Claim::CarriedDependence`] certificate for the colliding pair
/// `(i, j)`, or `None` when that pair cannot support the claim.
///
/// The F-1 uniqueness gate withdraws `Claim::Exact` from every pair whose
/// distance set holds two or more vectors, and until the §9.5 amendment the
/// only sound answer left was `Unknown` — which threw away the one fact the
/// pair *does* establish: a carried dependence exists. This helper is the
/// single emission point for the replacement claim, shared by every gated
/// site so the discipline below is stated once.
///
/// `loop_` must be the loop the certificate is hash-bound to — the loop on
/// disk, in the coordinates the witness is verified against (a level that
/// rewrites the loop before analysis passes the loop its own `Unique` arm
/// binds). The helper refuses, returning `None` so the caller keeps its
/// `Unknown`, when:
///
/// - the witness violates the loop's **assertions** — a pair the assertions
///   exclude is not a pair this program performs, so certifying a dependence
///   between two iterations that never run is a false claim. Found by the
///   extended fuzz sweep (60k nests): a nest whose assertions are
///   contradictory (`ge iv0 5` with `lt iv0 -3`) has an empty effective
///   domain, and the gate's first colliding pair — drawn from the
///   un-narrowed box — fired the claim anyway. The same discipline M13's
///   delegation already applies, now at the single shared emission point;
/// - the witness is not **cross-iteration** (`i == j` at every level). A
///   same-iteration collision is a loop-*independent* dependence, and
///   certifying it as *carried* would be a false claim — the checker's arm
///   requires `i != j` for exactly this reason. A gate whose first pair is
///   same-iteration has still proved non-uniqueness (a second, distinct
///   distance exists), but it does not retain that pair, so the level
///   abstains rather than emit a witness that would be rejected;
/// - the witness sits on a `Le` boundary ([`witness_on_le_boundary`]) — the
///   F-6 doctrine this level already follows for over-budget refutations:
///   answer `Unknown` rather than emit a certificate the checker must refuse;
/// - the arity does not match the loop's depth.
///
/// The claim carries no distance and no level: the non-unique set is exactly
/// why the `Exact` facts were withdrawn, and a consumer must not derive a
/// wavefront step or interchange legality from it.
pub fn carried_dependence_cert(
    loop_: &Loop,
    pair: (usize, usize),
    level: &str,
    i: &[i64],
    j: &[i64],
) -> Option<Certificate> {
    if i.len() != loop_.depth || j.len() != loop_.depth {
        return None;
    }
    // Carried means cross-iteration: at least one level's IV differs between
    // the two ends of the pair. The checker re-derives this from the witness
    // it re-verifies against the loop file, so emitting a same-iteration pair
    // would produce a rejected artifact, not a wrong verdict.
    let cross_iteration = i.iter().zip(j.iter()).any(|(a, b)| a != b);
    if !cross_iteration {
        return None;
    }
    // The assertions are part of the loop's semantics: a witness they exclude
    // names iterations the program never performs. The checker's arm replays
    // the pair against the loop file, and an AssertionChain witness is the
    // route by which assertions are re-derived — so a plain `IntSolution`
    // witness that violates them is a claim the artifact cannot honestly
    // carry. Decline it and let the caller keep its `Unknown` (the F-6
    // doctrine: answer `Unknown` rather than emit a certificate that
    // overstates what was proved).
    if !super::m13::witness_respects_assertions(loop_, i, j) {
        return None;
    }
    if witness_on_le_boundary(loop_, i, j) {
        return None;
    }
    Some(Certificate {
        level: level.into(),
        loop_hash: loop_.hash(),
        pair,
        claim: Claim::CarriedDependence,
        witness: Witness::IntSolution {
            i: i.to_vec(),
            j: j.to_vec(),
        },
        checker: "m0-check-v1".into(),
    })
}

/// The same, reading the witness out of a filled F-1 [`DistanceGate`].
///
/// The witness is the gate's first **cross-iteration** pair, not its first
/// pair: a walk that starts at the domain's lower corner routinely records a
/// same-iteration collision first (`i == j` is a collision like any other), and
/// a same-iteration pair is a loop-*independent* dependence that this claim
/// must not certify — the checker's arm rejects it. A `NotUnique` verdict
/// always has a cross-iteration pair on record (two distinct distance vectors
/// cannot both be zero), so the existence claim survives the gate's early exit;
/// a gate that recorded nothing (`Unproven`), or recorded only same-iteration
/// pairs, yields `None` and the caller keeps its abstention.
pub fn carried_dependence_from_gate(
    loop_: &Loop,
    pair: (usize, usize),
    level: &str,
    gate: &super::m4::DistanceGate,
) -> Option<Certificate> {
    let (i, j) = gate.carried_witness()?;
    carried_dependence_cert(loop_, pair, level, i, j)
}

/// A **cross-iteration** colliding pair for the FM path, or `None` when the
/// solver cannot find one.
///
/// The F-1 decline at this stage rests on the solver's witness being *a*
/// colliding pair, and the witness Fourier-Motzkin returns is routinely the
/// same-iteration one — the box's lower corner. The B.2 `CarriedDependence`
/// claim may not be witnessed by such a pair: a collision at `i == j` is
/// loop-*independent*, and the checker's arm refuses it. So the system is
/// re-solved with one extra inequality that forces a difference at some level —
/// `i_k - j_k >= 1`, then `j_k - i_k >= 1`, per level.
///
/// A `NotUnique` verdict guarantees one of them is satisfiable: two distinct
/// distance vectors cannot both be the zero vector, so the solution set holds a
/// pair whose IVs differ, and that pair differs at some level `k` in one
/// direction or the other. The re-solve is the same elimination the caller just
/// ran, over the same system plus one row, so the witness it returns satisfies
/// every constraint the original did — the collision included.
///
/// The cost is paid only on the decline path, and only while the witness the
/// solver handed back is unusable; a witness that is already cross-iteration is
/// returned as it stands.
fn fm_cross_iteration_witness(
    sys: &crate::solver::System,
    d: usize,
    i: &[i64],
    j: &[i64],
) -> Option<(Vec<i64>, Vec<i64>)> {
    if i.iter().zip(j.iter()).any(|(a, b)| a != b) {
        return Some((i.to_vec(), j.to_vec()));
    }
    if sys.nvars != 2 * d {
        return None;
    }
    for k in 0..d {
        // `i_k - j_k >= 1` and its mirror, each as the `coeffs·x <= constant`
        // row this solver takes.
        for (ci, cj) in [(-1i64, 1i64), (1i64, -1i64)] {
            let mut coeffs = vec![0i64; sys.nvars];
            coeffs[k] = ci;
            coeffs[d + k] = cj;
            let mut extended = sys.clone();
            extended
                .constraints
                .push(crate::solver::Constraint { coeffs, constant: -1 });
            if let crate::solver::SolveResult::Sat(w) = crate::solver::solve(&extended) {
                if w.len() == 2 * d {
                    return Some((w[..d].to_vec(), w[d..].to_vec()));
                }
            }
        }
    }
    None
}

/// The dense, unit-step decision procedure. Callers must pass a loop whose IVs
/// step by 1; [`decide`] normalises anything else first.
///
/// `checker_view` is the loop `m0-check` will read off disk when it replays the
/// certificate this procedure emits. It is `loop_` itself on every path except
/// [`decide_stepped`], which decides on a *normalised* unit-step loop while the
/// checker is handed the original stepped one — and the two disagree about
/// exactly the question an absence claim turns on: the checker's closed-form
/// arm refuses a non-unit step, so a stepped pair can only be re-proved by
/// enumeration, inside the checker's budget. A budget measured on the
/// normalised loop would therefore license refutations the checker must
/// refuse.
fn decide_dense(
    loop_: &Loop,
    checker_view: &Loop,
    p: usize,
    q: usize,
) -> (Decision, Option<Certificate>) {
    // The constraint builders index `loop_.ivs[k]` for `k < depth`; a loop
    // whose `ivs` are shorter than its `depth` is malformed, and the sound
    // answer is `Unknown`, never a panic under `overflow-checks = true`.
    if loop_.ivs.len() != loop_.depth {
        return (Decision::Unknown("M0: ivs/depth arity mismatch".into()), None);
    }

    let ap = &loop_.body[p];
    let aq = &loop_.body[q];


    // ---------- Stage 1: same base? ----------
    // Two accesses with different base pointers cannot alias.
    // Return NONE immediately, no analysis needed.
    if ap.base != aq.base {
        return (Decision::None, None);
    }

    // ---------- Stage 2: both reads? ----------
    // Two reads of the same location do not conflict. No dependence.
    if ap.kind == AccessKind::Read && aq.kind == AccessKind::Read {
        return (Decision::None, None);
    }

    // ---------- Stage 2b: the input language ----------
    // M0's dense stages build their equality system from `index`/`offset`,
    // which the IR documents as the subscript **only** for an `Affine`
    // `index_kind` with no `range` encoding. For every other kind (`Product`,
    // `Hash`, `Recurrence`, `FixedPoint`, `SymbolicFixedPoint`, `Range`,
    // `Polyhedral`) those two fields are stale placeholders that MUST NOT be
    // read, and the real subscript is that kind's own expression — which this
    // level does not model. The same is true of an `Affine` access that
    // carries a `range`: `Access::range` documents `index`/`offset` as stale
    // placeholders whenever it is `Some(_)`, whatever `index_kind` says (the
    // kind defaults to `Affine`), and the real subscript is the range
    // expression — M2b's to decide.
    //
    // Reading them anyway answers for a subscript the program never
    // evaluates, and it is unsound in *both* directions: a spurious collision
    // yields a wrong `Exact`, a missed one a wrong `None` (the latter
    // licensing a `Doall` of a loop that really is dependent). The stage-1 and
    // stage-2 rejects above are exempt because they never read the
    // placeholders — a different base cannot alias and two reads cannot
    // conflict whatever the subscript is.
    //
    // This is the guard M4 (`m4.rs`), M13 and M1 already carry on their own
    // entry points; putting it here closes the same hole for every caller that
    // reaches the dense stages through a rewrite — the dispatcher's own M0
    // arm, `decide_stepped`'s normalised loop, and the M2a / M2g / M4
    // delegations, each of which preserves `index_kind` while rewriting
    // `index`/`offset`. The level that owns the shape answers instead: M6 for
    // `Product`, M7 for `Hash`, M8 for `Recurrence`, M10 for `FixedPoint`,
    // M11 for `SymbolicFixedPoint`, M2b for `Range` — and M2b as well for a
    // `range` encoding riding on an otherwise-affine access.
    if !matches!(ap.index_kind, IndexKind::Affine)
        || !matches!(aq.index_kind, IndexKind::Affine)
        || ap.range.is_some()
        || aq.range.is_some()
    {
        return (
            Decision::Unknown(
                "M0: non-affine index kind or range encoding is another level's to decide"
                    .into(),
            ),
            None,
        );
    }

    // ---------- Stage 3: build the equality system ----------
    // Variables: i[0..d] and j[0..d], total n = 2*d.
    // Equality: ap.index·i + ap.offset = aq.index·j + aq.offset
    // Encoded as two inequalities:
    //   ap.index·i - aq.index·j <= aq.offset - ap.offset
    //   -ap.index·i + aq.index·j <= ap.offset - aq.offset
    // Plus bounds for every IV:
    //   lo_k <= i_k < hi_k    and    lo_k <= j_k < hi_k

    // Offsets must be concrete for the constraint system; symbolic offsets
    // make the problem parametric and require a different decision procedure.
    let ap_off = match ap.offset.as_const() {
        Some(v) => v,
        None => return (Decision::Unknown("symbolic offset".into()), None),
    };
    let aq_off = match aq.offset.as_const() {
        Some(v) => v,
        None => return (Decision::Unknown("symbolic offset".into()), None),
    };

    let d = loop_.depth;
    let n = 2 * d;
    let mut constraints = vec![];

    // F-8: the effective exclusive upper bound per level — `Lt` keeps
    // `upper`, `Le` admits `upper` itself. Every bound below is stated
    // against these, so a `Le` loop's boundary iteration is part of the
    // domain the stages reason over instead of being silently dropped.
    let his: Vec<i64> = match loop_
        .ivs
        .iter()
        .map(effective_exclusive_upper)
        .collect::<Option<Vec<_>>>()
    {
        Some(v) => v,
        None => return (Decision::Unknown("M0: IV range overflow".into()), None),
    };
    // The inclusive last value per level, computed once with checked
    // arithmetic: `his[k] > lower`, so the subtraction cannot underflow
    // unless the bound itself is `i64::MIN`, which is a refusal rather than
    // a panic under `overflow-checks = true`.
    let lasts: Vec<i64> = match his
        .iter()
        .map(|hi| hi.checked_sub(1))
        .collect::<Option<Vec<_>>>()
    {
        Some(v) => v,
        None => return (Decision::Unknown("M0: IV range overflow".into()), None),
    };

    // ap.index . i - aq.index . j <= aq.offset - ap.offset
    // Checked throughout: an offset or coefficient at the i64 extremes makes
    // the constraint unrepresentable, and the sound answer is `Unknown`,
    // never a panic under `overflow-checks = true`.
    let mut c1 = vec![0i64; n];
    for k in 0..d {
        c1[k] = ap.index[k];
        match aq.index[k].checked_neg() {
            Some(v) => c1[d + k] = v,
            None => return (Decision::Unknown("M0: index coefficient overflow".into()), None),
        }
    }
    let c1_const = match aq_off.checked_sub(ap_off) {
        Some(v) => v,
        None => return (Decision::Unknown("M0: offset overflow".into()), None),
    };
    constraints.push(Constraint {
        coeffs: c1.clone(),
        constant: c1_const,
    });

    // -(ap.index . i) + aq.index . j <= ap.offset - aq.offset
    let mut c2 = vec![0i64; n];
    for k in 0..d {
        c2[k] = -ap.index[k];
        c2[d + k] = aq.index[k];
    }
    constraints.push(Constraint {
        coeffs: c2.clone(),
        constant: match ap_off.checked_sub(aq_off) {
            Some(v) => v,
            None => return (Decision::Unknown("M0: offset overflow".into()), None),
        },
    });

    // Iteration bounds: lo <= i[k] < hi
    for k in 0..d {
        // i[k] <= hi - 1
        let mut c = vec![0i64; n];
        c[k] = 1;
        constraints.push(Constraint {
            coeffs: c.clone(),
            constant: lasts[k],
        });
        // -i[k] <= -lo
        let mut c = vec![0i64; n];
        c[k] = -1;
        let neg_lo = match loop_.ivs[k].lower.checked_neg() {
            Some(v) => v,
            None => return (Decision::Unknown("M0: IV bound overflow".into()), None),
        };
        constraints.push(Constraint {
            coeffs: c,
            constant: neg_lo,
        });
        // same for j
        let mut c = vec![0i64; n];
        c[d + k] = 1;
        constraints.push(Constraint {
            coeffs: c.clone(),
            constant: lasts[k],
        });
        let mut c = vec![0i64; n];
        c[d + k] = -1;
        let neg_lo_j = match loop_.ivs[k].lower.checked_neg() {
            Some(v) => v,
            None => return (Decision::Unknown("M0: IV bound overflow".into()), None),
        };
        constraints.push(Constraint {
            coeffs: c,
            constant: neg_lo_j,
        });
    }

    // ---------- Stage 4: GCD divisibility test ----------
    // The equality ap.index·i - aq.index·j = aq.offset - ap.offset
    // has an integer solution iff gcd(all coefficients) divides the
    // constant on the right. Pure arithmetic, no FM needed.
    let mut g: i64 = 0;
    for k in 0..d {
        g = gcd_i64(g, ap.index[k]);
        g = gcd_i64(g, aq.index[k]);
    }
    let rhs = aq_off - ap_off;
    if g > 1 && rhs % g != 0 {
        // The divisibility failure is a proof of absence, not a heuristic: no
        // integer point satisfies the equality the collision condition encodes,
        // so no iteration pair collides. It used to be answered with a bare
        // `(Decision::None, None)` — a correct verdict carrying no artifact,
        // which left every consumer of the certificate channel unable to tell
        // it apart from an undecided pair. That is the B3 bucket of
        // `docs/unknown_buckets.md`: 149 corpus loops proved independent here
        // and classified `Unknown` downstream for want of a fact.
        //
        // The claim now crosses the trust boundary as the artifact it always
        // warranted: `Claim::None` witnessed by an `UnsatProof` whose
        // constraints are the very system this stage refuted. The checker
        // ignores that system — a self-declared contradiction proves nothing —
        // and re-derives the absence from the loop, so the emission is gated on
        // what the checker can actually confirm (F-6).
        return gcd_refutation(loop_, checker_view, p, q, &constraints, rhs);
    }

    // ---------- Stage 4b: exact Banerjee-Wolfe bounds test ----------
    // For each candidate dependence level, the ordering constraint on
    // (i, j) carves the box into a triangle whose extremes mu/nu are exact
    // (Wolfe 4.7). Every admissible pair (i, j) belongs to exactly one
    // arm: equal everywhere (level d+1), or differing first at some level
    // L with i_L > j_L (backward) or j_L > i_L (forward). So if the
    // required offset difference rhs = b0 - a0 misses every arm's span,
    // no colliding pair exists -- a *proof*, not a relaxation heuristic.
    //
    // Only applied when both offsets are constant; a symbolic offset has
    // no concrete value to compare against, and guessing one is exactly
    // the unsoundness this stage is meant to remove.
    if let (Some(a0), Some(b0)) = (ap.offset.as_const(), aq.offset.as_const()) {
        let p: Vec<i64> = loop_.ivs.iter().map(|iv| iv.lower).collect();
        let q: Vec<i64> = lasts.clone();
        let mut possible = false;
        for level in 1..=(d + 1) {
            if crate::solver::extreme::bounds_test_holds(
                &ap.index, a0, &aq.index, b0, &p, &q, level,
            ) {
                possible = true;
                break;
            }
        }
        if !possible {
            return (Decision::None, None);
        }
    }

    // ---------- Stage 5: Banerjee bounds (same-stride fast path) ----------
    // For 1D loops where both accesses have the same stride, the
    // distance is directly computable. No FM needed.
    if d == 1 && ap.index[0] == aq.index[0] && ap.index[0] != 0 {
        let c = ap.index[0];
        let diff = match aq_off.checked_sub(ap_off) {
            Some(v) => v,
            None => return (Decision::None, None),
        };

        if diff % c != 0 {
            return (Decision::None, None);
        }
        let shift = diff / c; // i - j = shift
        let dist = match shift.checked_neg() {
            Some(v) => v,
            None => return (Decision::None, None),
        };    // distance = j - i

        let lo = loop_.ivs[0].lower;
        let hi = his[0];

        // Need i, j in [lo, hi) with i - j = shift.
        // i = j + shift, so j must satisfy:
        //   lo <= j < hi    and    lo <= j + shift < hi
        let j_lo = lo.max(match lo.checked_sub(shift) {
            Some(v) => v,
            None => return (Decision::None, None),
        });
        let j_hi = hi.min(match hi.checked_sub(shift) {
            Some(v) => v,
            None => return (Decision::None, None),
        });
        if j_lo >= j_hi {
            return (Decision::None, None);
        }

        let j = j_lo;
        let i = match j.checked_add(shift) {
            Some(v) => v,
            None => return (Decision::None, None),
        };
        // F-8: a witness on the `Le` boundary is one the checker's domain
        // model refuses, so the level answers `Unknown` rather than emit a
        // certificate `m0-check` must reject.
        if witness_on_le_boundary(loop_, &[i], &[j]) {
            return (le_boundary_decline("M0"), None);
        }
        let dist_vec = vec![dist];
        let cert = Certificate {
            level: "M0".into(),
            loop_hash: loop_.hash(),
            pair: (p, q),
            claim: Claim::Exact(dist_vec.clone()),
            witness: Witness::IntSolution {
                i: vec![i],
                j: vec![j],
            },
            checker: "m0-check-v1".into(),
        };
        return (Decision::Exact(dist_vec), Some(cert));
    }

    // ---------- Stage 5b: exhaustive enumeration for depth-1 ----------
    // For depth-1 loops with bounded IV range, enumerate i in [lo, hi),
    // compute the write location, and solve aq_i * j + aq_off = write_loc
    // for j. If j is in range, emit Exact(j - i) with witness (i, j);
    // otherwise return None. This closes the completeness gap on
    // opposite-sign strides (e.g. A[-3*i + op] vs A[2*i + oq]) that
    // Stage 5's same-stride fast path and FM both decline.
    //
    // Sound and complete for depth-1, range <= 4096. Larger ranges fall
    // through to Fourier-Motzkin.
    //
    // F-1: the walk below visits every i in [lo, hi) and, for each, every
    // colliding j — so it sees the whole colliding-pair set. It therefore feeds
    // the uniqueness gate instead of returning on the first hit:
    // `Claim::Exact(d)` documents that `d` is **the** distance, and a level that
    // stopped at the first witness has proven only that *a* collision exists.
    // The gate's early exit keeps the common non-unique shape from walking the
    // rest of the range. No enumeration cap was raised — the 4096 bound is the
    // stage's own, unchanged (AGENTS.md §5.2).
    if d == 1 {
        let lo = loop_.ivs[0].lower;
        let hi = his[0];
        let range = match hi.checked_sub(lo) {
            Some(v) => v.max(0) as usize,
            None => return (Decision::None, None),
        };

        if range > 0 && range <= 4096 {
            let ap_i = ap.index[0];
            let aq_i = aq.index[0];
            // Use the outer ap_off and aq_off constants (already checked for const)

            let mut gate = super::m4::DistanceGate::new();

            if aq_i == 0 {
                // Read hits a single location regardless of j, so a colliding i
                // collides with EVERY j in the box: the distance set is the
                // union over the colliding i of the interval [lo - i, hi - 1 - i].
                // Noting both extremes of each such interval is what makes the
                // gate's answer complete here — one interval of width > 0
                // already holds two distances, and two distinct colliding i
                // give two shifted intervals. `hi > lo` (range > 0), so
                // `hi - 1` cannot underflow.
                let read_loc = aq_off;
                let last = hi - 1;
                for i in lo..hi {
                    let write_loc = match ap_i.checked_mul(i).and_then(|v| v.checked_add(ap_off)) {
                        Some(v) => v,
                        None => continue,
                    };
                    if write_loc == read_loc {
                        if gate.note(&[i], &[lo]) {
                            break;
                        }
                        if gate.note(&[i], &[last]) {
                            break;
                        }
                    }
                }
            } else {
                // aq_i != 0: each i admits at most one j, so noting the pair the
                // walk already computes visits the colliding-pair set exactly
                // once per element.
                for i in lo..hi {
                    let write_loc = match ap_i.checked_mul(i).and_then(|v| v.checked_add(ap_off)) {
                        Some(v) => v,
                        None => continue,
                    };
                    let num = match write_loc.checked_sub(aq_off) {
                        Some(v) => v,
                        None => continue,
                    };
                    if num % aq_i != 0 {
                        continue;
                    }
                    let j = num / aq_i;
                    if j < lo || j >= hi {
                        continue;
                    }
                    if gate.note(&[i], &[j]) {
                        break;
                    }
                }
            }

            return match gate.uniqueness() {
                // Two or more distances: the certificate would name one of
                // several, and both m0 and SPP derive the carried level from
                // the single certified value. Unknown is the sound answer —
                // but the pair's existence is still certifiable, so the
                // decision rides alongside a `CarriedDependence` claim
                // witnessed by the gate's first colliding pair (B.2, the
                // §9.5 amendment). The DECISION is unchanged; only the
                // artifact gains the fact the gate actually proved.
                super::m4::DistanceUniqueness::NotUnique => (
                    Decision::Unknown("M0: dependence distance is not unique (F-1)".into()),
                    carried_dependence_from_gate(loop_, (p, q), "M0", &gate),
                ),
                // Exactly one distance, witnessed by the first pair that
                // realized it — the same witness the pre-gate code returned.
                super::m4::DistanceUniqueness::Unique => {
                    let (wi, wj) = gate.witness().expect("a Unique gate recorded a pair");
                    let (i, j) = (wi[0], wj[0]);
                    // F-8: the boundary witness is sound but uncheckable —
                    // see `witness_on_le_boundary`.
                    if witness_on_le_boundary(loop_, wi, wj) {
                        return (le_boundary_decline("M0"), None);
                    }
                    let cert = Certificate {
                        level: "M0".into(),
                        loop_hash: loop_.hash(),
                        pair: (p, q),
                        claim: Claim::Exact(vec![j - i]),
                        witness: Witness::IntSolution { i: vec![i], j: vec![j] },
                        checker: "m0-check-v1".into(),
                    };
                    (Decision::Exact(vec![j - i]), Some(cert))
                }
                // The walk visited every i and found no collision: absence.
                super::m4::DistanceUniqueness::Unproven => (Decision::None, None),
            };
        }
    }


    // ---------- Stage 6: fast 2D same-stride witness ----------
    // For 2D loops with the same strides in each dimension, find
    // (di, dj) such that c0·di + c1·dj = diff = aq.offset - ap.offset.
    // Then translate to concrete (i, j) coordinates in range.
    if d == 2
        && ap.index[0] == aq.index[0]
        && ap.index[1] == aq.index[1]
        && ap.index[0] != 0
        && ap.index[1] != 0
    {
        let c0 = ap.index[0];
        let c1 = ap.index[1];
        let diff = match aq_off.checked_sub(ap_off) {
            Some(v) => v,
            None => return (Decision::None, None),
        };

        let lo0 = loop_.ivs[0].lower;
        let hi0 = his[0];
        let lo1 = loop_.ivs[1].lower;
        let hi1 = his[1];

        let span0 = match hi0.checked_sub(lo0) {
            Some(v) => v,
            None => return (Decision::None, None),
        };

        // F-1: the walk below enumerates the COMPLETE set of feasible
        // `(d_i, d_j)` — an in-box placement of the pair forces `|d_i| < span0`,
        // and the walk covers every `d_i` in `[-di_max, di_max]` with
        // `di_max = span0.max(1)`, each determining `d_j` uniquely through the
        // divisibility test. Every feasible `(d_i, d_j)` realizes exactly one
        // distance vector `(-d_i, -d_j)`, so feeding each to the uniqueness gate
        // proves — or refutes — that the distance is *the* distance. The gate's
        // early exit keeps the common non-unique shape (the row-major wrap:
        // `(0,-1)` alongside `(-1,99)`) from walking the rest of the span.
        let mut gate = super::m4::DistanceGate::new();
        let mut di: i64 = 0;
        let di_max = span0.max(1);
        'walk: while di <= di_max {
            let candidates: [i64; 2] = if di == 0 { [0, 0] } else { [di, -di] };
            for &d_i in &candidates {
                let c0_di = match c0.checked_mul(d_i) {
                    Some(v) => v,
                    None => continue,
                };
                let rem = match diff.checked_sub(c0_di) {
                    Some(v) => v,
                    None => continue,
                };
                if rem % c1 == 0 {
                    let d_j = rem / c1;
                    let i_dst_lo = lo0.max(match lo0.checked_sub(d_i) {
                        Some(v) => v,
                        None => continue,
                    });
                    let i_dst_hi = hi0.min(match hi0.checked_sub(d_i) {
                        Some(v) => v,
                        None => continue,
                    });
                    let j_dst_lo = lo1.max(match lo1.checked_sub(d_j) {
                        Some(v) => v,
                        None => continue,
                    });
                    let j_dst_hi = hi1.min(match hi1.checked_sub(d_j) {
                        Some(v) => v,
                        None => continue,
                    });
                    if i_dst_lo < i_dst_hi && j_dst_lo < j_dst_hi {
                        let i_dst = i_dst_lo;
                        let j_dst = j_dst_lo;
                        let i_src = match i_dst.checked_add(d_i) {
                            Some(v) => v,
                            None => continue,
                        };
                        let j_src = match j_dst.checked_add(d_j) {
                            Some(v) => v,
                            None => continue,
                        };
                        if gate.note(&[i_src, j_src], &[i_dst, j_dst]) {
                            break 'walk;
                        }
                    }
                }
            }
            di = match di.checked_add(1) {
                Some(v) => v,
                None => break,
            };
        }

        match gate.uniqueness() {
            // Two or more distances: the certificate would name one of several.
            // The verdict stays `Unknown`; the artifact gains the
            // `CarriedDependence` existence claim the gate's first colliding
            // pair witnesses (B.2, the §9.5 amendment — this is the stage the
            // 89 corpus wrap loops reach).
            super::m4::DistanceUniqueness::NotUnique => {
                return (
                    Decision::Unknown("M0: dependence distance is not unique (F-1)".into()),
                    carried_dependence_from_gate(loop_, (p, q), "M0", &gate),
                );
            }
            // Exactly one distance, witnessed by the first pair that realized it.
            super::m4::DistanceUniqueness::Unique => {
                let (wi, wj) = gate.witness().expect("a Unique gate recorded a pair");
                // F-8: the boundary witness is sound but uncheckable — see
                // `witness_on_le_boundary`.
                if witness_on_le_boundary(loop_, wi, wj) {
                    return (le_boundary_decline("M0"), None);
                }
                let dist0 = match wj[0].checked_sub(wi[0]) {
                    Some(v) => v,
                    None => {
                        return (
                            Decision::Unknown("M0: distance overflow".into()),
                            None,
                        )
                    }
                };
                let dist1 = match wj[1].checked_sub(wi[1]) {
                    Some(v) => v,
                    None => {
                        return (
                            Decision::Unknown("M0: distance overflow".into()),
                            None,
                        )
                    }
                };
                let dist = vec![dist0, dist1];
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
                return (Decision::Exact(dist), Some(cert));
            }
            // No feasible (d_i, d_j): fall through to Fourier-Motzkin, exactly
            // as the pre-gate code did when its `found` stayed `None`.
            super::m4::DistanceUniqueness::Unproven => {}
        }
    }

    // ---------- Stage 7: full FM (slow path) ----------
    // Reached only if Stages 5 and 6 did not fire. Handles:
    //   - Different strides per dimension
    //   - 3+ dimensional loops
    //   - Any case where the fast witness construction fails
    // Build the System, call the FM solver, and extract the witness.

    let mut ranges = vec![(0i64, 0i64); n];
    for k in 0..d {
        let lower = loop_.ivs[k].lower;
        let upper = lasts[k];
        ranges[k] = (lower, upper);
        ranges[d + k] = (lower, upper);
    }

    let sys = System {
        nvars: n,
        constraints,
        ranges,
    };
    let res = solver::solve(&sys);
    match res {
        // ---------- Stage 8: reverse-FM witness extraction ----------
        // FM returned a feasible witness. Split it into i[0..d] and j[0..d],
        // compute the distance vector, and build the certificate.

        SolveResult::Sat(w) => {
            // ---------- Stage 9: certificate emission ----------
            // Build and return the certificate for the FM-found witness.
            let i: Vec<i64> = w[..d].to_vec();
            let j: Vec<i64> = w[d..].to_vec();
            let mut dist = vec![0i64; d];
            for k in 0..d {
                dist[k] = match j[k].checked_sub(i[k]) {
                    Some(v) => v,
                    None => return (Decision::Unknown("M0: distance overflow".into()), None),
                };
            }
            // F-1: the solver hands back *a* witness, and `Claim::Exact(d)`
            // documents that `d` is **the** distance. Certifying this witness's
            // distance therefore requires a proof that no other distance occurs.
            //
            // Depth 1 has one in closed form: the colliding pairs are the
            // integer points of a single line, so the distance set is a
            // one-parameter family whose value is constant exactly when the two
            // index coefficients agree. `decide::m4::depth1_unique_distance`
            // proves it in O(1) from the coefficients and the box — no
            // enumeration, so no cap is raised (AGENTS.md §5.2).
            //
            // Depth 2+ has no such proof here: the null space of one equality in
            // `2*d` variables is not a line, and Stages 5/5b/6 above only cover
            // the same-stride shapes. Uniqueness is genuinely unproven, so the
            // level declines rather than certify a value it cannot justify.
            //
            // B.2 (the §9.5 amendment): the decline still carries the fact the
            // FM witness *does* establish — a colliding, cross-iteration pair,
            // i.e. a carried dependence exists. The `CarriedDependence` claim
            // asserts exactly that and nothing more (no distance, no
            // uniqueness), and the checker re-derives the pair against the
            // loop file, so the artifact is as sound as the witness. The
            // DECISION stays `Unknown`: the lattice is unchanged.
            if d == 1 {
                let hi = lasts[0];
                match super::m4::depth1_unique_distance(
                    ap.index[0],
                    ap_off,
                    aq.index[0],
                    aq_off,
                    loop_.ivs[0].lower,
                    hi,
                    loop_.ivs[0].lower,
                    hi,
                ) {
                    // The distance is the only one: certify the witness.
                    Some(true) => {}
                    // Proven: more than one distance occurs. The witness is a
                    // real colliding pair, so existence is certifiable even
                    // though the distance is not — provided the pair is
                    // cross-iteration, which the solver's witness may not be.
                    Some(false) => {
                        let (wi, wj) = fm_cross_iteration_witness(&sys, d, &i, &j)
                            .unwrap_or_else(|| (i.clone(), j.clone()));
                        return (
                            Decision::Unknown(
                                "M0: dependence distance is not unique (F-1)".into(),
                            ),
                            carried_dependence_cert(loop_, (p, q), "M0", &wi, &wj),
                        )
                    }
                    // The closed form found no colliding pair, which disagrees
                    // with the solver's witness. Decline rather than guess which
                    // of the two is right — and emit no claim on a witness this
                    // level itself doubts.
                    None => {
                        return (
                            Decision::Unknown(
                                "M0: distance uniqueness unproven (F-1)".into(),
                            ),
                            None,
                        )
                    }
                }
            } else {
                // Depth 2+ has no closed form here, so the solver's witness is
                // the only pair on hand — and it is routinely the
                // same-iteration one. Walk the system for a cross-iteration
                // pair before certifying existence with it.
                let (wi, wj) = fm_cross_iteration_witness(&sys, d, &i, &j)
                    .unwrap_or_else(|| (i.clone(), j.clone()));
                return (
                    Decision::Unknown("M0: dependence distance is not unique (F-1)".into()),
                    carried_dependence_cert(loop_, (p, q), "M0", &wi, &wj),
                );
            }
            // F-8: the FM witness is sound, but one sitting on a `Le`
            // boundary is refused by the checker's domain model — see
            // `witness_on_le_boundary`.
            if witness_on_le_boundary(loop_, &i, &j) {
                return (le_boundary_decline("M0"), None);
            }
            let cert = Certificate {
                level: "M0".into(),
                loop_hash: loop_.hash(),
                pair: (p, q),
                claim: Claim::Exact(dist.clone()),
                witness: Witness::IntSolution {
                    i: i.clone(),
                    j: j.clone(),
                },
                checker: "m0-check-v1".into(),
            };
            (Decision::Exact(dist), Some(cert))
        }
        SolveResult::Unsat(proof) => {
            // F-6: a refutation certificate is only worth emitting if the
            // checker can confirm it. `m0-check` re-proves an absence claim by
            // enumerating the pair inside its own budget — 4096 executing
            // iterations per access, `1 << 22` for the pair walk — and refuses
            // a refutation it cannot reach. The producer does not get to see
            // that refusal, so it has to know the budget itself: emitting a
            // `Claim::None` the checker must reject produces an unusable
            // artifact for a verdict that is nevertheless correct. Declining
            // instead — answering `Unknown`, which is always sound — is the
            // producer-side fix. Raising the checker's cap is not an option
            // (AGENTS.md §5.2: the enumeration caps are the soundness
            // boundary).
            if !refutation_fits_checker_budget(loop_, p, q) {
                return (
                    Decision::Unknown(
                        "M0: refutation exceeds the checker's enumeration budget".into(),
                    ),
                    None,
                );
            }
            let cert = Certificate {
                level: "M0".into(),
                loop_hash: loop_.hash(),
                pair: (p, q),
                claim: Claim::None,
                witness: Witness::UnsatProof {
                    constraints: proof
                        .into_iter()
                        .map(|c| CConstraint {
                            coeffs: c.coeffs,
                            constant: c.constant,
                        })
                        .collect(),
                },
                checker: "m0-check-v1".into(),
            };
            (Decision::None, Some(cert))
        }
        SolveResult::Unknown(reason) => (Decision::Unknown(reason), None),
    }
}

// ============================================================================
// The checker's enumeration budget (F-6)
// ============================================================================

/// The number of iterations on which `access` executes, or `None` when that
/// number exceeds `cap`.
///
/// This mirrors `m0-check`'s own `executing_iterations` lattice walk — the
/// loop's `lower, lower + step, ...` values per level, narrowed by the access's
/// guard — because the budget a refutation certificate has to fit inside is the
/// *checker's*, and a producer that measures it by any other rule is guessing.
/// The two derive from the same IR fields, so they agree by construction rather
/// than by coincidence, with one deliberate divergence: the count here starts
/// from the **effective** exclusive bound (F-8: `Le` admits `upper` itself),
/// which is the true number of executing iterations and an upper bound on the
/// checker's bound_op-blind enumeration. A producer that under-counts would
/// emit refutations the checker must refuse; over-counting only declines
/// certificates the checker could have confirmed, which is the safe direction.
pub fn executing_iteration_count(access: &Access, loop_: &Loop, cap: i64) -> Option<i64> {
    // A guard on an IV the loop does not have can never hold, so nothing runs.
    if let Some(g) = &access.guard {
        if g.constraints.iter().any(|c| c.iv >= loop_.depth) {
            return Some(0);
        }
    }
    // Under M3 the `ivs` are placeholders the checker refuses to read.
    if loop_.recursion.is_some() || loop_.ivs.len() != loop_.depth {
        return None;
    }
    let mut total: i64 = 1;
    for k in 0..loop_.depth {
        let iv = &loop_.ivs[k];
        if iv.step <= 0 {
            return Some(0);
        }
        // F-8: the count is of the iterations the loop *really* executes, so
        // the level starts from the effective exclusive bound (`Le` admits
        // `upper` itself) rather than the raw `upper`. That is an upper bound
        // on what `m0-check`'s own (bound_op-blind) enumeration walks, which
        // makes the budget check conservative on a `Le` loop — it may decline
        // a refutation the checker would have confirmed, never the reverse.
        let (mut lo, mut hi) = (iv.lower, effective_exclusive_upper(iv)?);
        if let Some(g) = &access.guard {
            for c in &g.constraints {
                if c.iv != k {
                    continue;
                }
                match c.op {
                    CmpOp::Lt => hi = hi.min(c.bound),
                    CmpOp::Le => match c.bound.checked_add(1) {
                        Some(b) => hi = hi.min(b),
                        None => return None,
                    },
                    CmpOp::Gt => match c.bound.checked_add(1) {
                        Some(b) => lo = lo.max(b),
                        None => return None,
                    },
                    CmpOp::Ge => lo = lo.max(c.bound),
                }
            }
        }
        if lo >= hi {
            return Some(0);
        }
        // Snap the lower end up onto the loop's own lattice — the shared rule,
        // so this count and every walk that reads it agree by construction.
        let lo = snap_up_to_lattice(iv.lower, iv.step, lo)?;
        if lo >= hi {
            return Some(0);
        }
        let count = hi
            .checked_sub(1)?
            .checked_sub(lo)?
            .checked_div(iv.step)?
            .checked_add(1)?;
        total = total.checked_mul(count)?;
        if total > cap {
            return None;
        }
    }
    Some(total)
}

/// Whether `m0-check` could confirm a refutation of the pair `(p, q)` inside
/// its own enumeration budget.
///
/// The checker caps each access's executing-iteration domain at 4096 and the
/// pair walk at `1 << 22`; a refutation it cannot reach is refused. A producer
/// that emits one anyway writes an artifact its own checker must reject, so the
/// level declines the claim instead — `Unknown` is always sound, and an
/// unusable certificate for a correct verdict is still a defect.
///
/// Public because the F-6 contract is a *producer-wide* one: every level whose
/// refutation the checker can only re-prove by enumeration has to honour it,
/// and the dispatcher applies it on their behalf at the routing arms it owns.
pub fn refutation_fits_checker_budget(loop_: &Loop, p: usize, q: usize) -> bool {
    /// `m0-check`'s per-access domain cap (`no_dependence_by_enumeration`).
    const DOMAIN_CAP: i64 = 4096;
    /// `m0-check`'s pair-walk cap.
    const PAIR_CAP: i64 = 1 << 22;

    let dom_p = match executing_iteration_count(&loop_.body[p], loop_, DOMAIN_CAP) {
        Some(v) => v,
        None => return false,
    };
    let dom_q = match executing_iteration_count(&loop_.body[q], loop_, DOMAIN_CAP) {
        Some(v) => v,
        None => return false,
    };
    match dom_p.checked_mul(dom_q) {
        Some(n) if n <= PAIR_CAP => true,
        _ => false,
    }
}

// ============================================================================
// The GCD refutation's artifact (B3)
// ============================================================================

/// The answer for a pair the Stage-4 GCD divisibility test refuted, with the
/// `Claim::None` artifact that makes the proof cross the trust boundary.
///
/// `system` is the constraint system Stage 3 built for this pair — the two
/// inequalities that encode the collision equality, plus every IV bound. The
/// GCD test proves it has no integer point, so it *is* the refutation, and it
/// is what the `UnsatProof` witness carries. `m0-check` does not read it (a
/// certificate's own contradiction is not evidence); it re-derives the absence
/// from the loop. The gate below is what keeps the two in agreement.
///
/// `loop_` is the loop the certificate is written against and `checker_view`
/// the one the checker will replay it against — see [`decide_dense`].
fn gcd_refutation(
    loop_: &Loop,
    checker_view: &Loop,
    p: usize,
    q: usize,
    system: &[Constraint],
    _rhs: i64,
) -> (Decision, Option<Certificate>) {
    // F-6, the same rule M4's refutation follows: an absence claim is only
    // worth emitting when the checker can confirm it. It has two arms — a
    // closed-form re-proof that costs four integer comparisons at any domain
    // size, and an enumeration bounded by the checker's own budget — and a pair
    // outside both is a refutation the checker must refuse. Declining to
    // `Unknown` is sound; emitting an artifact `m0-check` rejects is not.
    if !gcd_refutation_is_checkable(checker_view, p, q) {
        return (
            Decision::Unknown(
                "M0: refutation exceeds the checker's enumeration budget".into(),
            ),
            None,
        );
    }
    let cert = Certificate {
        level: "M0".into(),
        loop_hash: loop_.hash(),
        pair: (p, q),
        claim: Claim::None,
        witness: Witness::UnsatProof {
            constraints: system
                .iter()
                .map(|c| CConstraint {
                    coeffs: c.coeffs.clone(),
                    constant: c.constant,
                })
                .collect(),
        },
        checker: "m0-check-v1".into(),
    };
    (Decision::None, Some(cert))
}

/// Whether `m0-check` can confirm a Stage-4 GCD refutation of `(p, q)` on
/// `loop_` — the loop it will read off disk.
///
/// This mirrors `refutation_holds` in the checker, arm by arm, because the
/// budget a refutation has to fit inside is the *checker's* and a producer that
/// measures it by any other rule is guessing:
///
///  * `no_collision_closed_form` settles a depth-1, unit-step, plain-affine
///    pair with one Diophantine equation (`gcd(ip, iq) ∤ rhs`, which is exactly
///    the test that fired) and four integer comparisons. No domain size is
///    involved, so such a pair is checkable at any width.
///  * every other shape — a stepped loop, a deeper nest, a range or an
///    indirection — falls through to `no_dependence_by_enumeration`, which
///    walks the pair inside the 4096-per-access / `1 << 22`-pair budget
///    [`refutation_fits_checker_budget`] measures.
///
/// Stage 1 has already established a shared base by the time the GCD test runs,
/// so the closed-form arm's different-base shortcut is unreachable here.
fn gcd_refutation_is_checkable(loop_: &Loop, p: usize, q: usize) -> bool {
    if gcd_refutable_in_closed_form(loop_, p, q) {
        return true;
    }
    refutation_fits_checker_budget(loop_, p, q)
}

/// Whether the pair is in the fragment `no_collision_closed_form` decides
/// without enumerating: depth 1, one IV stepping by 1, both accesses plain
/// affine with a single coefficient, a concrete offset, no range and no
/// indirection.
///
/// Every refusal here is a shape the checker's closed-form arm hands back to
/// enumeration, which is why the caller still applies the budget to them.
fn gcd_refutable_in_closed_form(loop_: &Loop, p: usize, q: usize) -> bool {
    if loop_.depth != 1 || loop_.ivs.len() != 1 || loop_.ivs[0].step != 1 {
        return false;
    }
    for a in [&loop_.body[p], &loop_.body[q]] {
        if !matches!(a.index_kind, IndexKind::Affine)
            || a.range.is_some()
            || a.indirect.is_some()
            || a.index.len() != 1
            || a.offset.as_const().is_none()
        {
            return false;
        }
        // The checker refuses a coefficient it cannot negate before it reaches
        // the divisibility test, so such a pair is not closed-form refutable.
        if a.index[0] == i64::MIN {
            return false;
        }
    }
    // The right-hand side is computed in checked arithmetic by the checker; an
    // overflow there sends the pair to enumeration as well.
    match loop_.body[q]
        .offset
        .as_const()
        .and_then(|oq| loop_.body[p].offset.as_const().map(|op| (op, oq)))
    {
        Some((op, oq)) => oq.checked_sub(op).is_some(),
        None => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;


    fn mk_acc(kind: AccessKind, base: &str, index: i64, offset: i64) -> Access {
        Access {
            array_length: None,
            kind,
            base: base.into(),
            index: vec![index],
            elem_size: 8,
            offset: OffsetValue::Const(offset),
            expr: None,
            indirect: None,
            guard: None,
            range: None,
            index_kind: IndexKind::Affine,
        }
    }

    fn mk_loop(lo: i64, hi: i64, body: Vec<Access>) -> Loop {
        Loop {
            depth: 1,
            ivs: vec![IV::new("i", lo, hi, 1)],
            body,
            recursion: None,
            chase: None,
            assertions: vec![],
         scalars: vec![], stmts: None, atomics: vec![],}
    }

    /// A depth-1 loop with an explicit step. The IV runs `lo, lo + step, ...`
    /// while below `hi` -- *not* every integer in `[lo, hi)`, which is the
    /// distinction `decide` has to respect.
    fn mk_loop_step(lo: i64, hi: i64, step: i64, body: Vec<Access>) -> Loop {
        Loop {
            ivs: vec![IV::new("i", lo, hi, step)],
            scalars: vec![],
            stmts: None, atomics: vec![],
            ..mk_loop(lo, hi, body)
            }
    }

    fn mk_acc2d(kind: AccessKind, c: [i64; 2], offset: i64) -> Access {
        Access {
            array_length: None,
            kind,
            base: "A".into(),
            index: c.to_vec(),
            elem_size: 8,
            offset: OffsetValue::Const(offset),
            expr: None,
            indirect: None,
            guard: None,
            range: None,
            index_kind: IndexKind::Affine,
        }
    }

    /// The values a depth-1 loop's IV actually takes, walked directly rather
    /// than via any normalisation the implementation performs.
    fn ran_values(lo: i64, hi: i64, step: i64) -> Vec<i64> {
        let mut v = Vec::new();
        if step <= 0 {
            return v;
        }
        let mut p = lo;
        while p < hi {
            v.push(p);
            p += step;
        }
        v
    }

    fn xorshift0(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    #[test]
    fn a_stepped_loop_never_witnesses_an_iteration_it_skips() {
        // `for (i = 0; i < 2; i += 2)` runs only i = 0. The dense box [0, 2)
        // also holds i = 1, and a witness drawn from that box -- as every
        // stage before the normalisation did -- names an execution the program
        // never performs.
        let l = mk_loop_step(0, 2, 2, vec![
            mk_acc(AccessKind::Write, "A", -2, -3),
            mk_acc(AccessKind::Read,  "A", -2, -1),
        ]);
        let (d, cert) = decide(&l, 0, 1);
        // No two *executed* iterations collide, so absence is the answer.
        // (The dense stages routinely refute without emitting a certificate;
        // what matters here is that the *dense box* did not produce a witness.)
        assert!(matches!(d, Decision::None), "got {:?}", d);
        // The Stage-4 GCD divisibility test refutes the pair on the normalised
        // loop (`gcd(4, 4) = 4` does not divide the offset gap 2), and that
        // refutation now carries its `Claim::None` artifact -- the B3 emission
        // of `docs/unknown_buckets.md`. What this test still pins is the
        // property it was written for: no witness names an iteration the
        // program never performs. An `UnsatProof` names none at all, so the
        // phantom-iteration failure mode stays closed; the artifact is bound
        // to the original stepped loop, which is the file the checker reads.
        let c = cert.expect("a proved absence carries its certificate");
        assert!(matches!(c.claim, Claim::None), "claim {:?}", c.claim);
        assert!(
            matches!(c.witness, Witness::UnsatProof { .. }),
            "an absence claim witnesses no iteration, got {:?}",
            c.witness
        );
        assert_eq!(c.loop_hash, l.hash(), "bound to the original stepped loop");

        // And when a collision does exist, the witness lies on the lattice.
        // The write at i = 0 and the read at j = 2 both name location 0; the
        // dense box also holds i = 1, and a witness drawn from it would be
        // distance 1 rather than the true 2.
        let l2 = mk_loop_step(0, 4, 2, vec![
            mk_acc(AccessKind::Write, "A", 1, 0),
            mk_acc(AccessKind::Read,  "A", 1, -2),
        ]);
        let (d2, cert2) = decide(&l2, 0, 1);
        assert!(matches!(d2, Decision::Exact(ref v) if v == &vec![2]), "got {:?}", d2);
        match cert2.unwrap().witness {
            Witness::IntSolution { i, j } => {
                assert_eq!((i[0], j[0]), (0, 2), "witness must be the real pair");
            }
            other => panic!("unexpected witness {:?}", other),
        }
    }

    #[test]
    fn the_distance_is_rescaled_by_the_step() {
        // Same stride on both sides: the location gap is 2 elements, reached by
        // one step of 2. On the normalised unit-step loop the gap is a single
        // iteration, so a distance reported without rescaling is off by the step.
        let l = mk_loop_step(0, 8, 2, vec![
            mk_acc(AccessKind::Write, "A", 1, 0),
            mk_acc(AccessKind::Read,  "A", 1, 2),
        ]);
        let (d, cert) = decide(&l, 0, 1);
        assert!(matches!(d, Decision::Exact(ref v) if v == &vec![-2]), "got {:?}", d);
        let c = cert.unwrap();
        assert!(matches!(c.claim, Claim::Exact(ref v) if v == &vec![-2]), "claim {:?}", c.claim);
        match c.witness {
            Witness::IntSolution { i, j } => {
                assert_eq!(i[0] - j[0], 2);
                assert_eq!(i[0] % 2, 0, "witness i={} not on the lattice", i[0]);
                assert_eq!(j[0] % 2, 0, "witness j={} not on the lattice", j[0]);
            }
            other => panic!("unexpected witness {:?}", other),
        }
    }

    #[test]
    fn a_step_that_skips_the_only_collision_refutes_it() {
        // Table-free analogue of the M2a.5 phantom-iteration bug: the write
        // lands on the read's location at i = 1 and i = 3, but the loop steps
        // by 2 from 0, so it runs neither.
        let body = || vec![
            mk_acc(AccessKind::Write, "A", 2, 0),
            mk_acc(AccessKind::Read,  "A", 1, 1),
        ];
        assert!(matches!(decide(&mk_loop_step(0, 4, 2, body()), 0, 1).0, Decision::None),
                "step=2 skips both colliding iterations");
        // Step 1 reaches both — and that is exactly why the answer is no longer
        // `Exact`. The write at i names `2i`, the read at j names `j + 1`, so
        // the colliding pairs are (i=1, j=1) at distance 0 and (i=2, j=3) at
        // distance 1: two distances, so no single vector is *the* distance and
        // the level declines (F-1). What the assertion still pins is that the
        // collision is *found* — the verdict is not `None`.
        let (d, cert) = decide(&mk_loop_step(0, 4, 1, body()), 0, 1);
        assert!(
            matches!(d, Decision::Unknown(ref r) if r.contains("not unique")),
            "step=1 reaches two colliding pairs at two distances, got {:?}",
            d
        );
        // B.2 (the §9.5 amendment): the decline keeps the fact the walk did
        // prove — a colliding, cross-iteration pair, i.e. a carried dependence
        // exists. The witness is the gate's first cross-iteration pair
        // (i=2, j=3): the first pair it records is the same-iteration
        // collision at (1, 1), which is loop-*independent* and may not be
        // certified as carried.
        match &cert {
            Some(c) => assert!(
                matches!(c.claim, Claim::CarriedDependence),
                "the F-1 decline carries the existence claim, got {:?}",
                c.claim
            ),
            None => panic!("a declined claim carries a CarriedDependence cert, got None"),
        }
    }

    /// B.2: the FM path's decline carries the existence claim, witnessed by a
    /// **cross-iteration** pair.
    ///
    /// `A[i] = A[j]` over a 2-D nest: the write names `iv0`, the read names
    /// `iv1`, so the colliding pairs are `iv0 == iv1` at many distances. The
    /// strides differ, so M0's stage-6 same-stride walk does not apply and the
    /// pair reaches Fourier-Motzkin — whose witness is the box's lower corner,
    /// `(0,0)` against `(0,0)`: a *same-iteration* collision the
    /// `CarriedDependence` claim may not certify. The system is therefore
    /// re-solved with an inequality that forces a difference, and the witness
    /// it returns (`(1,0)` against `(0,1)` — both name element 0) is the one
    /// the artifact carries.
    #[test]
    fn the_fm_decline_carries_a_carried_dependence_cert() {
        let l = Loop {
            depth: 2,
            ivs: vec![IV::new("i", 0, 8, 1), IV::new("j", 0, 8, 1)],
            body: vec![
                mk_acc2d(AccessKind::Write, [1, 0], 0),
                mk_acc2d(AccessKind::Read, [0, 1], 0),
            ],
            recursion: None,
            chase: None,
            assertions: vec![],
         scalars: vec![], stmts: None, atomics: vec![],};
        let (d, cert) = decide(&l, 0, 1);
        assert!(
            matches!(&d, Decision::Unknown(r) if r.contains("not unique")),
            "got {:?}",
            d
        );
        let c = cert.expect("the decline carries the existence claim");
        assert_eq!(c.level, "M0");
        assert!(
            matches!(c.claim, Claim::CarriedDependence),
            "got {:?}",
            c.claim
        );
        match &c.witness {
            Witness::IntSolution { i, j } => {
                assert!(
                    i.iter().zip(j.iter()).any(|(a, b)| a != b),
                    "a carried dependence is cross-iteration: {:?} vs {:?}",
                    i,
                    j
                );
                // The pair still collides: the write names `i[0]`, the read
                // names `j[1]`.
                assert_eq!(i[0], j[1], "the witness pair must collide");
            }
            other => panic!("unexpected witness {:?}", other),
        }
    }

    #[test]
    fn a_non_positive_step_is_not_silently_treated_as_one() {
        let l = mk_loop_step(0, 8, 0, vec![
            mk_acc(AccessKind::Write, "A", 1, 0),
            mk_acc(AccessKind::Read,  "A", 1, 0),
        ]);
        assert!(matches!(decide(&l, 0, 1).0, Decision::Unknown(_)));
    }

    #[test]
    fn a_two_dimensional_stepped_loop_stays_on_its_lattice() {
        // Both levels stepped (2 and 3), so a witness must lie on each level's
        // own lattice — `i` in {0,2,4}, `j` in {0,3} — and not merely inside
        // the dense box [0,6) x [0,6).
        //
        // The read's offset is 3 rather than 1, and that is the F-1 correction
        // at work. With offset 1 the normalised collision condition is
        // `2u + 3v = -1` (u in [-2,2], v in [-1,1]), which has TWO solutions —
        // (u,v) = (-2,1) and (1,-1) — so the distance is not unique and the
        // level must decline (asserted at the end of this test). With offset 3
        // the condition `2u + 3v = 3` has exactly one, (0,1), so the distance
        // IS unique and the witness can be certified. The offset is what
        // selects between the two shapes; the lattice property under test is
        // identical in both.
        let l = Loop {
            depth: 2,
            ivs: vec![
                IV::new("i", 0, 6, 2),
                IV::new("j", 0, 6, 3),
            ],
            body: vec![
                mk_acc2d(AccessKind::Write, [1, 1], 0),
                mk_acc2d(AccessKind::Read,  [1, 1], 3),
            ],
            recursion: None,
            chase: None,
            assertions: vec![],
         scalars: vec![], stmts: None, atomics: vec![],};
        let (d, cert) = decide(&l, 0, 1);
        // On the normalised unit-step loop the distance is (0, -1); mapped back
        // through the steps (2, 3) it is (0, -3).
        assert!(
            matches!(d, Decision::Exact(ref v) if v == &vec![0, -3]),
            "got {:?}",
            d
        );
        match cert.expect("a Unique verdict carries its certificate").witness {
            Witness::IntSolution { i, j } => {
                for v in i.iter().chain(j.iter()).copied() {
                    assert!(v >= 0 && v < 6);
                }
                assert_eq!(i[0] % 2, 0, "i={:?} off the level-0 lattice", i);
                assert_eq!(j[0] % 2, 0, "j={:?} off the level-0 lattice", j);
                assert_eq!(i[1] % 3, 0, "i={:?} off the level-1 lattice", i);
                assert_eq!(j[1] % 3, 0, "j={:?} off the level-1 lattice", j);
            }
            other => panic!("unexpected witness {:?}", other),
        }

        // The offset-1 twin: same shape, two true distances, so Unknown.
        let l2 = Loop {
            depth: 2,
            ivs: vec![IV::new("i", 0, 6, 2), IV::new("j", 0, 6, 3)],
            body: vec![
                mk_acc2d(AccessKind::Write, [1, 1], 0),
                mk_acc2d(AccessKind::Read,  [1, 1], 1),
            ],
            recursion: None,
            chase: None,
            assertions: vec![],
         scalars: vec![], stmts: None, atomics: vec![],};
        let (d2, c2) = decide(&l2, 0, 1);
        assert!(
            matches!(d2, Decision::Unknown(ref r) if r.contains("not unique")),
            "offset 1 gives two true distances, got {:?}",
            d2
        );
        // Per the recorded amendment (stubs.md §2026-10-19), the decline now
        // carries a CarriedDependence existence cert — never a distance cert.
        assert!(
            matches!(&c2, Some(c) if matches!(c.claim, Claim::CarriedDependence)),
            "a declined claim carries a CarriedDependence cert, got {:?}",
            c2
        );
        assert!(!matches!(&c2, Some(c) if matches!(c.claim, Claim::Exact(_) | Claim::Direction(_))));
    }

    #[test]
    fn fuzz_m0_property() {
        let mut state: u64 = 0x0_01234567_89abcdef;
        let mut tested = 0u64;
        let mut unsound = 0u64;
        let mut conservative = 0u64;
        let mut examples: Vec<String> = Vec::new();

        let lo = 0i64;
        let hi = 16i64;

        for _ in 0..5000 {
            let ip = (xorshift0(&mut state) % 5) as i64 - 2;
            let iq = (xorshift0(&mut state) % 5) as i64 - 2;
            let op_ = (xorshift0(&mut state) % 9) as i64 - 4;
            let oq = (xorshift0(&mut state) % 9) as i64 - 4;
            // Steps are sampled, and often bigger than 1. Before this the shape
            // was hardcoded to 1, which is exactly why the dense stages could
            // ignore `iv.step` without any test noticing.
            let step = (xorshift0(&mut state) % 4) as i64 + 1;

            let l = mk_loop_step(lo, hi, step, vec![
                mk_acc(AccessKind::Write, "A", ip, op_),
                mk_acc(AccessKind::Read,  "A", iq, oq),
            ]);

            // Brute-force ground truth over the values the IV really takes.
            let ivs = ran_values(lo, hi, step);
            let mut wp = std::collections::HashSet::new();
            for &i in &ivs { wp.insert(ip * i + op_); }
            let mut expected_exact = false;
            for &j in &ivs {
                if wp.contains(&(iq * j + oq)) { expected_exact = true; break; }
            }

            let (d, cert) = decide(&l, 0, 1);
            tested += 1;
            let ok = match (expected_exact, &d) {
                (true, Decision::Exact(_)) => true,
                (true, Decision::Unknown(_)) => { conservative += 1; true }
                (true, _) => false,
                (false, Decision::None) => true,
                (false, Decision::Unknown(_)) => { conservative += 1; true }
                (false, _) => false,
            };
            if !ok {
                unsound += 1;
                if examples.len() < 10 {
                    examples.push(format!(
                        "ip={} op={} iq={} oq={} step={} expected_exact={} got={:?}",
                        ip, op_, iq, oq, step, expected_exact, d
                    ));
                }
                continue;
            }

            // An Exact verdict must be witnessed by iterations the loop really
            // performs, and the claim must equal `j - i` there.
            if let (true, Decision::Exact(claim)) = (expected_exact, &d) {
                let c = cert.as_ref().expect("Exact must carry a certificate");
                let (wi, wj) = match &c.witness {
                    Witness::IntSolution { i, j } => (i[0], j[0]),
                    other => panic!("M0 Exact used a non-IntSolution witness: {:?}", other),
                };
                let bad = if !ivs.contains(&wi) || !ivs.contains(&wj) {
                    Some("witness on an iteration the loop never runs")
                } else if ip * wi + op_ != iq * wj + oq {
                    Some("witness locations do not collide")
                } else if !matches!(&c.claim, Claim::Exact(v) if v == &vec![wj - wi]) {
                    Some("claim does not match the witness distance")
                } else if claim != &vec![wj - wi] {
                    Some("decision and certificate disagree")
                } else {
                    None
                };
                if let Some(why) = bad {
                    unsound += 1;
                    if examples.len() < 10 {
                        examples.push(format!(
                            "witness i={} j={} {}: ip={} op={} iq={} oq={} step={}",
                            wi, wj, why, ip, op_, iq, oq, step
                        ));
                    }
                }
            }
        }

        println!("M0 fuzz: tested={} unsound={} conservative={}",
                 tested, unsound, conservative);
        for ex in &examples { println!("  UNSOUND {}", ex); }
        assert_eq!(unsound, 0, "M0 fuzz found {} unsound", unsound);
    }

    // ----------------------------------------------------------------
    // F-5 — the dense stages refuse a non-affine `index_kind`
    // ----------------------------------------------------------------

    fn prod_acc(kind: AccessKind, index: Vec<i64>, offset: i64, expr: IndexExpr) -> Access {
        Access {
            array_length: None,
            kind,
            base: "A".into(),
            index,
            elem_size: 8,
            offset: OffsetValue::Const(offset),
            expr: None,
            indirect: None,
            guard: None,
            range: None,
            index_kind: IndexKind::Product(expr),
        }
    }

    /// `A[3i]` read against `A[2i]` written over `i in [4, 12)` really has the
    /// distance set `{2, 3}`; the stale placeholder for the read is `i`, which
    /// collides with `2i` at distance `-4`. Answering either verdict from that
    /// placeholder is unsound, so the level abstains.
    #[test]
    fn f5_a_product_index_is_refused_rather_than_read_from_the_placeholder() {
        let l = Loop {
            depth: 1,
            ivs: vec![IV::new("i", 4, 12, 1)],
            body: vec![
                prod_acc(
                    AccessKind::Read,
                    vec![1],
                    0,
                    IndexExpr::Mul(Box::new(IndexExpr::IV(0)), Box::new(IndexExpr::Const(3))),
                ),
                mk_acc(AccessKind::Write, "A", 2, 0),
            ],
            recursion: None,
            chase: None,
            assertions: vec![],
            scalars: vec![],
            stmts: None,
            atomics: vec![],
        };
        let (d, cert) = decide(&l, 0, 1);
        assert!(
            matches!(d, Decision::Unknown(ref m) if m.contains("non-affine")),
            "the dense stages must abstain on a Product subscript, got {:?}",
            d
        );
        assert!(cert.is_none(), "an abstention carries no certificate");
    }

    /// F-5 through the M2a hand-off: an indirect elsewhere in the loop routes the
    /// nest to M2a, which flattens and calls M0 directly. The guard sits at the
    /// point that reads the stale fields, so it covers that path too — and the
    /// pair M2a really does decide (both indirect, both affine) still is.
    #[test]
    fn f5_the_m2a_hand_off_also_abstains() {
        // The `tests/loop_fuzz.rs` repro shape: a `Product` read, a plain affine
        // write, and an injective affine indirection whose only job is to route
        // the nest to M2a. The decided pair (0, 1) is direct on both sides, so
        // M2a reaches it on the flattened loop.
        let l = Loop {
            depth: 1,
            ivs: vec![IV::new("i", 4, 12, 1)],
            body: vec![
                prod_acc(
                    AccessKind::Read,
                    vec![1],
                    0,
                    IndexExpr::Mul(Box::new(IndexExpr::IV(0)), Box::new(IndexExpr::Const(3))),
                ),
                mk_acc(AccessKind::Write, "A", 2, 0),
                Access {
    array_length: None,
                    kind: AccessKind::Write,
                    base: "A".into(),
                    index: vec![1],
                    elem_size: 8,
                    offset: OffsetValue::Const(0),
                    expr: None,
                    indirect: Some(Indirect {
                        base: "B".into(),
                        index: vec![1],
                        offset: 0,
                        table: None,
                        domain_lo: 0,
                        domain_hi: 12,
                    }),
                    guard: None,
                    range: None,
                    index_kind: IndexKind::Affine,
                },
            ],
            recursion: None,
            chase: None,
            assertions: vec![],
            scalars: vec![],
            stmts: None,
            atomics: vec![],
        };
        let (d, _c) = super::super::decide(&l, 0, 1);
        assert!(
            matches!(d, Decision::Unknown(ref m) if m.contains("non-affine")),
            "the M2a hand-off must abstain too, got {:?}",
            d
        );
        // The pair M2a actually decides — both accesses indirect, both affine —
        // is unaffected, which is what keeps the guard from silencing the level.
        let (d2, _c2) = super::super::decide(&l, 2, 1);
        assert!(
            !matches!(d2, Decision::Unknown(ref m) if m.contains("non-affine")),
            "an affine indirect pair must still be decided, got {:?}",
            d2
        );
    }

    /// F-5, the control: an affine pair is unaffected, so the guard costs the
    /// level nothing on its own input language.
    #[test]
    fn f5_an_affine_pair_is_still_decided() {
        let l = mk_loop(
            0,
            8,
            vec![
                mk_acc(AccessKind::Write, "A", 1, 0),
                mk_acc(AccessKind::Read, "A", 1, 1),
            ],
        );
        let (d, cert) = decide(&l, 0, 1);
        assert!(
            matches!(d, Decision::Exact(ref v) if v == &vec![-1]),
            "got {:?}",
            d
        );
        assert!(cert.is_some(), "an Exact must carry its certificate");
    }

    // ----------------------------------------------------------------
    // F-6 — a refutation the checker cannot confirm is declined
    // ----------------------------------------------------------------

    /// The budget helper agrees with the checker's own enumeration rule: 4096
    /// executing iterations per access and `1 << 22` for the pair walk, so
    /// `sqrt(1 << 22) == 2048` per access is the largest square nest it walks.
    #[test]
    fn f6_the_budget_mirrors_the_checkers_enumeration_cap() {
        let small = mk_loop(
            0,
            2048,
            vec![
                mk_acc(AccessKind::Write, "A", 1, 0),
                mk_acc(AccessKind::Read, "A", 1, 1),
            ],
        );
        assert!(
            refutation_fits_checker_budget(&small, 0, 1),
            "2048 x 2048 is exactly the pair cap"
        );

        let over = mk_loop(
            0,
            2049,
            vec![
                mk_acc(AccessKind::Write, "A", 1, 0),
                mk_acc(AccessKind::Read, "A", 1, 1),
            ],
        );
        assert!(
            !refutation_fits_checker_budget(&over, 0, 1),
            "2049 x 2049 exceeds the pair cap"
        );

        // A stepped loop is counted on its lattice, not on its interval: 8192
        // wide with step 4 runs 2048 times and fits.
        let stepped = mk_loop_step(
            0,
            8192,
            4,
            vec![
                mk_acc(AccessKind::Write, "A", 1, 0),
                mk_acc(AccessKind::Read, "A", 1, 1),
            ],
        );
        assert!(
            refutation_fits_checker_budget(&stepped, 0, 1),
            "a stepped loop is budgeted by the values its IV really takes"
        );

        // A domain past the per-access cap is refused outright.
        let wide = mk_loop(
            0,
            4097,
            vec![
                mk_acc(AccessKind::Write, "A", 1, 0),
                mk_acc(AccessKind::Read, "A", 1, 1),
            ],
        );
        assert!(
            !refutation_fits_checker_budget(&wide, 0, 1),
            "4097 iterations per access is past the checker's domain cap"
        );
    }

    /// F-6, end to end on the shape the fuzz measured: a depth-3 `Product` nest
    /// whose pair walk (16 x 16 x 15 = 3840 per access) is past the checker's
    /// pair cap. M6 refutes it correctly, and the dispatcher now declines the
    /// absence claim rather than emit a certificate the checker must refuse.
    #[test]
    fn f6_an_over_budget_refutation_is_declined() {
        // The measured repro: `tests/loop_fuzz.rs` nest 9494 of the 10,000-nest
        // run — a 3840-iteration depth-3 nest with one `Product` write.
        let json = r#"{"depth":3,"ivs":[
            {"name":"iv0","lower":-1,"upper":63,"step":4},
            {"name":"iv1","lower":1,"upper":33,"step":2},
            {"name":"iv2","lower":-2,"upper":13,"step":1}],
            "body":[
            {"kind":"write","base":"A","index":[0,0,2],"elem_size":8,"offset":-3},
            {"kind":"write","base":"A","index":[0,0,0],"elem_size":8,"offset":3,
             "index_kind":{"Product":{"Mul":[{"IV":1},{"IV":0}]}}}],
            "scalars":[]}"#;
        let l: Loop = serde_json::from_str(json).expect("the repro must parse");
        assert!(
            !refutation_fits_checker_budget(&l, 0, 1),
            "the repro's pair walk must be past the checker's budget"
        );
        let (d, cert) = super::super::decide(&l, 0, 1);
        assert!(
            !matches!(d, Decision::None),
            "F-6 REGRESSION: the producer claims an absence the checker cannot \
             confirm, got {:?}",
            d
        );
        assert!(
            cert.is_none(),
            "a declined claim carries no certificate, got {:?}",
            cert
        );
    }

    // -----------------------------------------------------------------------
    // B3 — the GCD divisibility refutation carries its `Claim::None`
    // -----------------------------------------------------------------------

    /// The brute-force oracle for an affine pair: the true distance set, walked
    /// over the values each IV *really* takes (a stepped level visits only
    /// `lower + k*step`, a `Le` level admits `upper` itself).
    ///
    /// Written from the IR rather than by calling any implementation helper —
    /// the point of a differential test is ground truth that shares no code
    /// with the walk under test (AGENTS.md §9.1).
    fn gcd_true_distance_set(loop_: &Loop, p: usize, q: usize) -> Vec<Vec<i64>> {
        let ap = &loop_.body[p];
        let aq = &loop_.body[q];
        let mut levels: Vec<Vec<i64>> = Vec::with_capacity(loop_.depth);
        for iv in &loop_.ivs {
            let excl = match effective_exclusive_upper(iv) {
                Some(v) => v,
                None => return Vec::new(),
            };
            let mut vals = Vec::new();
            let mut v = iv.lower;
            while v < excl {
                vals.push(v);
                v = match v.checked_add(iv.step) {
                    Some(n) => n,
                    None => break,
                };
            }
            levels.push(vals);
        }
        let d = loop_.depth;
        let mut idx = vec![0usize; d];
        let mut out: Vec<Vec<i64>> = Vec::new();
        loop {
            let i: Vec<i64> = (0..d).map(|k| levels[k][idx[k]]).collect();
            let li = ap
                .index
                .iter()
                .zip(i.iter())
                .try_fold(ap.offset.as_const().unwrap_or(0), |acc, (&c, &v)| {
                    c.checked_mul(v).and_then(|p| acc.checked_add(p))
                });
            if let Some(li) = li {
                let mut jdx = vec![0usize; d];
                loop {
                    let j: Vec<i64> = (0..d).map(|k| levels[k][jdx[k]]).collect();
                    let lj = aq
                        .index
                        .iter()
                        .zip(j.iter())
                        .try_fold(aq.offset.as_const().unwrap_or(0), |acc, (&c, &v)| {
                            c.checked_mul(v).and_then(|p| acc.checked_add(p))
                        });
                    if let Some(lj) = lj {
                        if li == lj {
                            let dist: Vec<i64> = (0..d)
                                .map(|k| j[k].checked_sub(i[k]).unwrap_or(i64::MAX))
                                .collect();
                            if !out.contains(&dist) {
                                out.push(dist);
                            }
                        }
                    }
                    // Odometer increment on `jdx`, least-significant level last.
                    let mut k = d;
                    loop {
                        if k == 0 {
                            break;
                        }
                        k -= 1;
                        jdx[k] += 1;
                        if jdx[k] < levels[k].len() {
                            break;
                        }
                        jdx[k] = 0;
                        if k == 0 {
                            break;
                        }
                    }
                    if jdx.iter().all(|&x| x == 0) {
                        break;
                    }
                }
            }
            // Odometer increment on `idx`.
            let mut k = d;
            loop {
                if k == 0 {
                    return out;
                }
                k -= 1;
                idx[k] += 1;
                if idx[k] < levels[k].len() {
                    break;
                }
                idx[k] = 0;
                if k == 0 {
                    return out;
                }
            }
        }
    }

    /// The corpus shape that motivated the emission: `A[2i] = A[2i+1]` over
    /// `[0, 1000)` — evens against odds, refuted by the Stage-4 divisibility
    /// test (`gcd(2, 2) = 2` does not divide the offset gap 1).
    ///
    /// The verdict was already `None`; what was missing is the artifact. The
    /// certificate now names the pair, carries `Claim::None`, and witnesses it
    /// with the very constraint system the stage refuted — the two
    /// inequalities that encode the collision equality, then the IV bounds.
    #[test]
    fn b3_a_gcd_refutation_carries_its_none_artifact() {
        let l = mk_loop(
            0,
            1000,
            vec![
                mk_acc(AccessKind::Write, "A", 2, 0),
                mk_acc(AccessKind::Read, "A", 2, 1),
            ],
        );
        for (p, q) in [(0usize, 1usize), (1, 0)] {
            let (d, cert) = decide(&l, p, q);
            assert!(matches!(d, Decision::None), "pair ({}, {}): got {:?}", p, q, d);
            let c = cert.expect("a proved absence carries its certificate");
            assert_eq!(c.level, "M0");
            assert_eq!(c.loop_hash, l.hash());
            assert_eq!(c.pair, (p, q));
            assert_eq!(c.checker, "m0-check-v1");
            assert!(
                matches!(c.claim, Claim::None),
                "claim {:?}",
                c.claim
            );
            let constraints = match c.witness {
                Witness::UnsatProof { constraints } => constraints,
                other => panic!("expected an UnsatProof, got {:?}", other),
            };
            // The system the stage refuted: `2i - 2j <= rhs` and its negation,
            // which together are the equality `2i - 2j = rhs` with
            // `rhs = aq.offset - ap.offset` — unsatisfiable over the integers
            // because the left side is even and `rhs` is odd.
            let rhs = if p == 0 { 1 } else { -1 };
            assert_eq!(constraints.len(), 6, "two equalities plus four bounds");
            assert_eq!(constraints[0].coeffs, vec![2, -2]);
            assert_eq!(constraints[0].constant, rhs);
            assert_eq!(constraints[1].coeffs, vec![-2, 2]);
            assert_eq!(constraints[1].constant, -rhs);
            assert_eq!(constraints[2].coeffs, vec![1, 0]);
            assert_eq!(constraints[2].constant, 999);
            assert_eq!(constraints[4].coeffs, vec![0, 1]);
            assert_eq!(constraints[4].constant, 999);
        }
        // The oracle agrees: no ordered pair collides, so the absence is real.
        assert!(
            gcd_true_distance_set(&l, 0, 1).is_empty(),
            "oracle sanity: evens and odds never meet"
        );
    }

    /// The other half of the corpus population: the multiplier is the IV step
    /// rather than an index coefficient. `for (i = 0; i < 1000; i += 2)
    /// A[i] = A[i+1]` is normalised to a unit-step loop whose coefficients are
    /// both 2, refuted there — and the certificate must come back labelled with
    /// the **original** loop, because that is the file the checker is handed.
    #[test]
    fn b3_a_stepped_gcd_refutation_is_emitted_on_the_original_loop() {
        let l = mk_loop_step(
            0,
            1000,
            2,
            vec![
                mk_acc(AccessKind::Write, "A", 1, 0),
                mk_acc(AccessKind::Read, "A", 1, 1),
            ],
        );
        let (d, cert) = decide(&l, 0, 1);
        assert!(matches!(d, Decision::None), "got {:?}", d);
        let c = cert.expect("a proved absence carries its certificate");
        assert_eq!(c.loop_hash, l.hash(), "the checker reads the original file");
        assert_eq!(c.level, "M0");
        assert!(matches!(c.claim, Claim::None), "claim {:?}", c.claim);
        // An `UnsatProof` names no iteration, so the stepped mapping carries it
        // through untouched rather than rescaling it.
        assert!(
            matches!(c.witness, Witness::UnsatProof { .. }),
            "witness {:?}",
            c.witness
        );
        assert!(
            gcd_true_distance_set(&l, 0, 1).is_empty(),
            "oracle sanity: the loop visits only even i, so A[i] != A[i+1]"
        );
    }

    /// F-6 on the new emission: a GCD refutation the checker cannot confirm is
    /// declined rather than shipped as an artifact `m0-check` must reject.
    ///
    /// A stepped loop is outside the checker's closed-form fragment
    /// (`guarded_iv_range` refuses a non-unit step), so the absence can only be
    /// re-proved by enumeration — and 50,000 iterations per access is past its
    /// 4096 domain cap. The verdict degrades to `Unknown`, which is always
    /// sound, and carries no certificate.
    #[test]
    fn b3_a_wide_stepped_gcd_refutation_is_declined() {
        let l = mk_loop_step(
            0,
            100_000,
            2,
            vec![
                mk_acc(AccessKind::Write, "A", 1, 0),
                mk_acc(AccessKind::Read, "A", 1, 1),
            ],
        );
        // The normalised loop is 50,000 wide, so the *original* — the one the
        // checker walks — is far outside its budget.
        assert!(
            !refutation_fits_checker_budget(&l, 0, 1),
            "50,000 iterations per access is past the checker's domain cap"
        );
        let (d, cert) = decide(&l, 0, 1);
        assert!(
            matches!(&d, Decision::Unknown(r) if r.contains("checker's enumeration budget")),
            "F-6 REGRESSION: an absence the checker must refuse was certified, got {:?}",
            d
        );
        assert!(
            cert.is_none(),
            "a declined claim carries no certificate, got {:?}",
            cert
        );
    }

    /// The same discipline at depth 2, where the closed-form arm never applies:
    /// a 100 x 100 nest is 10,000 iterations per access, past the checker's
    /// 4096 domain cap, so the divisibility refutation is declined.
    #[test]
    fn b3_a_wide_nested_gcd_refutation_is_declined() {
        let l = Loop {
            depth: 2,
            ivs: vec![IV::new("i", 0, 100, 1), IV::new("j", 0, 100, 1)],
            body: vec![
                mk_acc2d(AccessKind::Write, [2, 0], 0),
                mk_acc2d(AccessKind::Read, [2, 0], 1),
            ],
            recursion: None,
            chase: None,
            assertions: vec![],
            scalars: vec![],
            stmts: None,
            atomics: vec![],
        };
        assert!(
            !refutation_fits_checker_budget(&l, 0, 1),
            "10,000 iterations per access is past the checker's domain cap"
        );
        let (d, cert) = decide(&l, 0, 1);
        assert!(
            matches!(&d, Decision::Unknown(r) if r.contains("checker's enumeration budget")),
            "got {:?}",
            d
        );
        assert!(cert.is_none(), "a declined claim carries no certificate");
    }

    /// The control: a pair the divisibility test *passes* is untouched. With
    /// `gcd = 2` dividing the offset gap 2, Stage 4 falls through, the
    /// same-stride fast path finds the collision, and the answer stays
    /// `Exact(-1)` with its `IntSolution` witness — the emission must not
    /// swallow a dependence the level can prove.
    #[test]
    fn b3_the_control_a_gcd_test_that_passes_keeps_its_dependence() {
        let l = mk_loop(
            0,
            1000,
            vec![
                mk_acc(AccessKind::Write, "A", 2, 0),
                mk_acc(AccessKind::Read, "A", 2, 2),
            ],
        );
        let (d, cert) = decide(&l, 0, 1);
        assert!(
            matches!(d, Decision::Exact(ref v) if v == &vec![-1]),
            "the divisibility test passes and the collision is real, got {:?}",
            d
        );
        let c = cert.expect("an Exact must carry its certificate");
        assert!(
            matches!(c.claim, Claim::Exact(ref v) if v == &vec![-1]),
            "claim {:?}",
            c.claim
        );
        assert!(
            matches!(c.witness, Witness::IntSolution { .. }),
            "witness {:?}",
            c.witness
        );
        assert_eq!(gcd_true_distance_set(&l, 0, 1), vec![vec![-1]]);
    }

    /// The emission is gated on exactly what the checker can confirm, and the
    /// gate is the shared budget helper rather than a second copy of the caps:
    /// a unit-step plain-affine pair is closed-form refutable at any width, and
    /// everything else is bounded by the checker's own enumeration budget.
    #[test]
    fn b3_the_gate_mirrors_the_checkers_two_arms() {
        // Closed-form: depth 1, unit step, plain affine — checkable at any size.
        let wide_unit = mk_loop(
            0,
            1_000_000,
            vec![
                mk_acc(AccessKind::Write, "A", 2, 0),
                mk_acc(AccessKind::Read, "A", 2, 1),
            ],
        );
        assert!(
            gcd_refutation_is_checkable(&wide_unit, 0, 1),
            "a closed-form refutable pair needs no enumeration budget"
        );
        assert!(refutation_fits_checker_budget(&wide_unit, 0, 1) == false);

        // Stepped: outside the closed-form fragment, so the budget decides.
        let narrow_stepped = mk_loop_step(
            0,
            2000,
            2,
            vec![
                mk_acc(AccessKind::Write, "A", 1, 0),
                mk_acc(AccessKind::Read, "A", 1, 1),
            ],
        );
        assert!(
            gcd_refutation_is_checkable(&narrow_stepped, 0, 1),
            "1000 x 1000 is inside the pair cap"
        );
        let wide_stepped = mk_loop_step(
            0,
            20_000,
            2,
            vec![
                mk_acc(AccessKind::Write, "A", 1, 0),
                mk_acc(AccessKind::Read, "A", 1, 1),
            ],
        );
        assert!(
            !gcd_refutation_is_checkable(&wide_stepped, 0, 1),
            "10,000 iterations per access is past the domain cap"
        );
    }

    /// The differential fuzz gate for the new emission (AGENTS.md §9.1): over
    /// random depth-1 nests — stepped and unit-step, positive and negative
    /// coefficients — every `Claim::None` this level emits must be confirmed by
    /// the brute-force oracle, and no verdict may be unsound.
    ///
    /// Enumeration is ground truth; the implementation under test is never
    /// consulted for it.
    #[test]
    fn b3_fuzz_every_emitted_none_is_confirmed_by_the_oracle() {
        let mut state: u64 = 0x5eed_1234_abcd_ef01;
        let mut tested = 0u64;
        let mut emitted = 0u64;
        let mut unsound = 0u64;
        let mut examples: Vec<String> = Vec::new();

        for _ in 0..4000 {
            let ip = (xorshift0(&mut state) % 7) as i64 - 3;
            let iq = (xorshift0(&mut state) % 7) as i64 - 3;
            let op_ = (xorshift0(&mut state) % 13) as i64 - 6;
            let oq = (xorshift0(&mut state) % 13) as i64 - 6;
            let step = (xorshift0(&mut state) % 4) as i64 + 1;
            let hi = 40 + (xorshift0(&mut state) % 60) as i64;

            let l = mk_loop_step(
                0,
                hi,
                step,
                vec![
                    mk_acc(AccessKind::Write, "A", ip, op_),
                    mk_acc(AccessKind::Read, "A", iq, oq),
                ],
            );
            let (d, cert) = decide(&l, 0, 1);
            tested += 1;
            let truth = gcd_true_distance_set(&l, 0, 1);

            // Soundness first: a wrong `None` licenses a `Doall` of a dependent
            // loop, so it fails however it is witnessed.
            if matches!(d, Decision::None) && !truth.is_empty() {
                unsound += 1;
                if examples.len() < 10 {
                    examples.push(format!(
                        "WRONG NONE ip={} op={} iq={} oq={} step={} truth={:?}",
                        ip, op_, iq, oq, step, truth
                    ));
                }
                continue;
            }
            // An `Exact` must name a distance the pair really has.
            if let Decision::Exact(v) = &d {
                if !v.iter().all(|x| truth.contains(&vec![*x])) {
                    unsound += 1;
                    if examples.len() < 10 {
                        examples.push(format!(
                            "WRONG EXACT ip={} op={} iq={} oq={} step={} got={:?} truth={:?}",
                            ip, op_, iq, oq, step, v, truth
                        ));
                    }
                }
                continue;
            }
            // The emission itself: a `Claim::None` artifact appears exactly
            // when the checker could confirm it, and only for an empty truth.
            match &cert {
                Some(c) if matches!(c.claim, Claim::None) => {
                    emitted += 1;
                    if !truth.is_empty() {
                        unsound += 1;
                        if examples.len() < 10 {
                            examples.push(format!(
                                "UNSOUND CERT ip={} op={} iq={} oq={} step={} truth={:?}",
                                ip, op_, iq, oq, step, truth
                            ));
                        }
                    }
                    if !matches!(c.witness, Witness::UnsatProof { .. }) {
                        unsound += 1;
                        examples.push(format!(
                            "NONE CERT WITH A NON-UNSAT WITNESS ip={} iq={} step={}",
                            ip, iq, step
                        ));
                    }
                    if c.loop_hash != l.hash() {
                        unsound += 1;
                        examples.push("NONE CERT LABELLED WITH THE WRONG LOOP".into());
                    }
                }
                _ => {}
            }
        }

        println!(
            "B3 fuzz: tested={} emitted_none={} unsound={}",
            tested, emitted, unsound
        );
        for ex in &examples {
            println!("  UNSOUND {}", ex);
        }
        assert_eq!(unsound, 0, "B3 fuzz found {} unsound", unsound);
        assert!(
            emitted > 500,
            "the emission must actually fire on this population (got {})",
            emitted
        );
    }

    // -----------------------------------------------------------------------
    // F-7 — the dense stages refuse a `range` placeholder
    // -----------------------------------------------------------------------

    /// A range-carrying access in the shape the IR documents: `index` and
    /// `offset` are stale placeholders (`A[i % C + k]` lowers to
    /// `index = [0]` with `k` in `offset`), and the real subscript is the
    /// `range`. `index_kind` stays `Affine` — its default — which is exactly
    /// what let the placeholders through before this fix.
    fn range_acc(kind: AccessKind, modulus: i64, offset: i64) -> Access {
        Access {
            array_length: None,
            kind,
            base: "A".into(),
            index: vec![0],
            elem_size: 8,
            offset: OffsetValue::Const(offset),
            expr: None,
            indirect: None,
            guard: None,
            range: Some(RangeExpr::Mod { iv: 0, modulus }),
            index_kind: IndexKind::Affine,
        }
    }

    /// The brute-force oracle for a depth-1 `A[i % C + o]` pair: enumerate the
    /// executed iteration pairs and evaluate **both** sides through the range
    /// semantics (`i % modulus + offset`), never through the placeholders.
    /// Enumeration is ground truth; the implementation under test is never
    /// consulted.
    fn range_pair_truth(modulus: i64, off_p: i64, off_q: i64, lo: i64, hi: i64) -> Vec<i64> {
        let mut set: Vec<i64> = Vec::new();
        for i in lo..hi {
            let lp = i % modulus + off_p;
            for j in lo..hi {
                if j % modulus + off_q == lp {
                    let d = j - i;
                    if !set.contains(&d) {
                        set.push(d);
                    }
                }
            }
        }
        set
    }

    /// A verdict is sound against the oracle exactly when an `Exact(d)` names
    /// a distance the pair really has, a `None` is answered only for an empty
    /// true set, and an `Unknown` is always safe (AGENTS.md §3.3).
    fn assert_range_verdict_sound(d: &Decision, truth: &[i64], what: &str) {
        match d {
            Decision::Exact(v) => {
                assert_eq!(v.len(), 1, "{}: depth-1 distance vector, got {:?}", what, v);
                assert!(
                    truth.contains(&v[0]),
                    "{}: Exact({:?}) is not a distance the pair has (true set {:?})",
                    what,
                    v,
                    truth
                );
            }
            Decision::None => assert!(
                truth.is_empty(),
                "{}: None with a non-empty true distance set {:?}",
                what,
                truth
            ),
            Decision::Unknown(_) => {}
        }
    }

    /// The F-6 sweep's measured unsoundness at this level: `A[i%3] = A[i%3+1]`
    /// over [0, 64). The accesses really do collide, yet the stale
    /// placeholders (`index = [0]`, offsets 0 and 1) describe `A[0]` against
    /// `A[1]` — two fixed, disjoint locations — from which the dense stages
    /// proved a `None` the checker then rejected. The level must abstain.
    #[test]
    fn f7_the_measured_repro_is_refused_rather_than_answered_from_the_placeholder() {
        let l = mk_loop(
            0,
            64,
            vec![
                range_acc(AccessKind::Write, 3, 0),
                range_acc(AccessKind::Read, 3, 1),
            ],
        );
        let (d, cert) = decide(&l, 0, 1);
        let truth = range_pair_truth(3, 0, 1, 0, 64);
        assert!(!truth.is_empty(), "oracle sanity: the pair really collides");
        assert_range_verdict_sound(&d, &truth, "A[i%3] = A[i%3+1] through M0");
        assert!(
            matches!(&d, Decision::Unknown(m) if m.contains("range")),
            "the dense stages must abstain on a range subscript, got {:?}",
            d
        );
        assert!(cert.is_none(), "an abstention carries no certificate");
    }

    /// The same pair through the dispatcher: the range owner (M2b) answers,
    /// once — no double decision. Its verdict is `Unknown` because the true
    /// distance set has many elements (F-1), which is sound, and the reason
    /// names M2b rather than M0's abstention: evidence the pair was decided by
    /// the level that models ranges.
    #[test]
    fn f7_the_dispatcher_hands_the_repro_to_the_range_owner() {
        let l = mk_loop(
            0,
            64,
            vec![
                range_acc(AccessKind::Write, 3, 0),
                range_acc(AccessKind::Read, 3, 1),
            ],
        );
        let (d, _c) = super::super::decide(&l, 0, 1);
        let truth = range_pair_truth(3, 0, 1, 0, 64);
        assert_range_verdict_sound(&d, &truth, "dispatcher on A[i%3] = A[i%3+1]");
        assert!(
            matches!(&d, Decision::Unknown(m) if m.starts_with("M2b")),
            "the range owner must answer, got {:?}",
            d
        );
    }

    /// `A[i%3] = A[i%3+10]` over [0, 64): the write lands on {0, 1, 2}, the
    /// read on {10, 11, 12} — the true distance set is empty, so the range
    /// owner's `None` is correct and must survive the fix. This is the
    /// "range-carrying pair the range-aware path decides correctly" case: the
    /// dispatcher still routes it to M2b, and M2b's verdict is unchanged.
    #[test]
    fn f7_a_disjoint_range_pair_keeps_the_owners_none() {
        let l = mk_loop(
            0,
            64,
            vec![
                range_acc(AccessKind::Write, 3, 0),
                range_acc(AccessKind::Read, 3, 10),
            ],
        );
        let (d, c) = super::super::decide(&l, 0, 1);
        let truth = range_pair_truth(3, 0, 10, 0, 64);
        assert!(truth.is_empty(), "oracle sanity: the pair never collides");
        assert_range_verdict_sound(&d, &truth, "A[i%3] = A[i%3+10]");
        assert!(matches!(d, Decision::None), "got {:?}", d);
        assert_eq!(
            c.expect("a proved absence keeps its certificate").level,
            "M2b"
        );
    }

    /// The control: a plain-affine pair is decided exactly as before — the
    /// guard costs the level nothing on its own input language.
    #[test]
    fn f7_an_affine_pair_is_unaffected() {
        let l = mk_loop(
            0,
            64,
            vec![
                mk_acc(AccessKind::Write, "A", 1, 0),
                mk_acc(AccessKind::Read, "A", 1, 1),
            ],
        );
        let (d, cert) = decide(&l, 0, 1);
        assert!(
            matches!(d, Decision::Exact(ref v) if v == &vec![-1]),
            "got {:?}",
            d
        );
        assert!(cert.is_some(), "an Exact must carry its certificate");
    }

    // -----------------------------------------------------------------------
    // F-8: `bound_op = Le` — the boundary iteration is part of the domain
    // -----------------------------------------------------------------------

    /// A depth-1 loop with an explicit `bound_op`. `Le` admits `upper` itself,
    /// so the loop runs one iteration more than the same loop under `Lt` —
    /// audit finding F-8, the reading `tests/witness_binding.rs` pins for
    /// trip counts and `tests/loop_fuzz.rs`'s oracle walks for distances.
    fn mk_loop_op(lo: i64, hi: i64, step: i64, op: CmpOp, body: Vec<Access>) -> Loop {
        Loop {
            ivs: vec![IV::with_bound_op("i", lo, hi, step, op)],
            scalars: vec![],
            stmts: None,
            atomics: vec![],
            ..mk_loop(lo, hi, body)
        }
    }

    /// The brute-force oracle for a depth-1 pair: the true distance set, walked
    /// over the IV values the loop *really* takes (`Le` includes `upper`,
    /// stepped loops visit only `lower + k*step`).
    ///
    /// Written here rather than by calling any implementation helper — the
    /// point of a differential test is ground truth that shares no code with
    /// the walk under test.
    fn true_distance_set(
        lo: i64,
        hi: i64,
        step: i64,
        op: CmpOp,
        ip: i64,
        op_: i64,
        iq: i64,
        oq: i64,
    ) -> Vec<i64> {
        let excl = match op {
            CmpOp::Lt => hi,
            CmpOp::Le => match hi.checked_add(1) {
                Some(v) => v,
                None => return Vec::new(),
            },
            // A descending guard on an ascending IV never terminates, so the
            // body executes nothing.
            CmpOp::Gt | CmpOp::Ge => return Vec::new(),
        };
        let mut vals = Vec::new();
        let mut v = lo;
        while v < excl {
            vals.push(v);
            v = match v.checked_add(step) {
                Some(n) => n,
                None => break,
            };
        }
        let mut dists: Vec<i64> = Vec::new();
        for &i in &vals {
            let lp = match ip.checked_mul(i).and_then(|v| v.checked_add(op_)) {
                Some(v) => v,
                None => continue,
            };
            for &j in &vals {
                let lq = match iq.checked_mul(j).and_then(|v| v.checked_add(oq)) {
                    Some(v) => v,
                    None => continue,
                };
                if lp == lq {
                    let d = j - i;
                    if !dists.contains(&d) {
                        dists.push(d);
                    }
                }
            }
        }
        dists
    }

    /// The one-sided soundness assertion the output lattice allows: a wrong
    /// `Exact` or a wrong `None` fails, `Unknown` is always safe.
    fn assert_verdict_sound(d: &Decision, truth: &[i64], what: &str) {
        match d {
            Decision::Exact(v) => assert!(
                v.iter().all(|x| truth.contains(x)),
                "{}: claimed Exact({:?}) but the true distance set is {:?}",
                what,
                v,
                truth
            ),
            Decision::None => assert!(
                truth.is_empty(),
                "{}: claimed None but the true distance set is {:?}",
                what,
                truth
            ),
            Decision::Unknown(_) => {}
        }
    }

    /// F-8, bug class 1 of the domain-walk audit: a `Le` loop whose ONLY
    /// dependence involves the boundary iteration.
    ///
    /// `for (i = 0; i <= 5; i++) A[i] = A[10 - i];` — the write names `i`, the
    /// read names `10 - i`, and the two coincide exactly when `i + j = 10`,
    /// which inside `{0..=5} x {0..=5}` happens only at `(5, 5)`: the boundary
    /// iteration. Pre-fix every dense stage read `[lower, upper)` and answered
    /// `None` — a wrong `None` that licenses a `Doall` of a loop that really is
    /// dependent. Post-fix the walk reaches `i = 5`, the collision is found,
    /// and the verdict is oracle-sound.
    ///
    /// The certified answer is `Unknown` rather than `Exact([0])` because the
    /// only witness sits on the boundary, and `m0-check`'s domain model
    /// (`iv_lattice_reached`, the `IntSolution` bounds check) reads
    /// `i[k] < ivs[k].upper` — it refuses a boundary witness as out of bounds.
    /// The F-6 doctrine applies: a correct verdict whose artifact the checker
    /// must reject is answered `Unknown` instead.
    #[test]
    fn f8_a_le_loop_whose_only_dependence_is_on_the_boundary_is_not_refuted() {
        let l = mk_loop_op(
            0,
            5,
            1,
            CmpOp::Le,
            vec![
                mk_acc(AccessKind::Write, "A", 1, 0),
                mk_acc(AccessKind::Read, "A", -1, 10),
            ],
        );
        let truth = true_distance_set(0, 5, 1, CmpOp::Le, 1, 0, -1, 10);
        assert_eq!(
            truth,
            vec![0],
            "oracle sanity: the only colliding pair is (5, 5)"
        );
        let (d, _c) = decide(&l, 0, 1);
        assert_verdict_sound(&d, &truth, "A[i] = A[10-i] over i <= 5");
        // The regression this test pins: the pre-fix verdict was `None`.
        assert!(
            !matches!(d, Decision::None),
            "the boundary collision was refuted again: {:?}",
            d
        );
    }

    /// The `Lt` control for the same pair: under `<` the domain is `{0..4}`,
    /// `i + j = 10` has no solution, so `None` is the true answer and must
    /// survive the fix unchanged.
    #[test]
    fn f8_the_lt_control_keeps_its_none() {
        let l = mk_loop_op(
            0,
            5,
            1,
            CmpOp::Lt,
            vec![
                mk_acc(AccessKind::Write, "A", 1, 0),
                mk_acc(AccessKind::Read, "A", -1, 10),
            ],
        );
        let truth = true_distance_set(0, 5, 1, CmpOp::Lt, 1, 0, -1, 10);
        assert!(
            truth.is_empty(),
            "oracle sanity: no colliding pair under `<`"
        );
        let (d, _c) = decide(&l, 0, 1);
        assert!(matches!(d, Decision::None), "got {:?}", d);
    }

    /// A `Le` loop whose dependence sits *inside* the domain: widening the
    /// walk by the boundary iteration changes nothing about the verdict, and
    /// the witness the level certifies is one `m0-check` accepts (`i < upper`
    /// holds for it), so the `Exact` keeps its certificate.
    #[test]
    fn f8_an_interior_dependence_on_a_le_loop_keeps_its_exact() {
        let l = mk_loop_op(
            0,
            5,
            1,
            CmpOp::Le,
            vec![
                mk_acc(AccessKind::Write, "A", 1, 0),
                mk_acc(AccessKind::Read, "A", 1, 1),
            ],
        );
        let truth = true_distance_set(0, 5, 1, CmpOp::Le, 1, 0, 1, 1);
        assert_eq!(truth, vec![-1], "oracle sanity: distance -1 at every i");
        let (d, cert) = decide(&l, 0, 1);
        assert!(
            matches!(d, Decision::Exact(ref v) if v == &vec![-1]),
            "got {:?}",
            d
        );
        assert!(cert.is_some(), "an Exact must carry its certificate");
    }

    /// F-8 on the stepped path: `for (i = 0; i <= 4; i += 2)` runs `{0, 2, 4}`
    /// — the boundary `4` is on the lattice, so the normalised count must
    /// include it. Pre-fix the count was `ceil((upper - lower) / step) = 2`,
    /// the normalised loop covered `{0, 2}` only, and a pair whose sole
    /// collision is at `i = 4` came back `None`.
    #[test]
    fn f8_a_stepped_le_loop_keeps_its_lattice_boundary() {
        let l = mk_loop_op(
            0,
            4,
            2,
            CmpOp::Le,
            vec![
                mk_acc(AccessKind::Write, "A", 1, 0),
                mk_acc(AccessKind::Read, "A", -1, 8),
            ],
        );
        // write A[i], read A[8 - i]: they coincide when i + j = 8, which inside
        // the lattice {0, 2, 4} happens only at (4, 4).
        let truth = true_distance_set(0, 4, 2, CmpOp::Le, 1, 0, -1, 8);
        assert_eq!(
            truth,
            vec![0],
            "oracle sanity: the only colliding pair is (4, 4)"
        );
        let (d, _c) = decide(&l, 0, 1);
        assert_verdict_sound(&d, &truth, "A[i] = A[8-i] over i <= 4 step 2");
        assert!(
            !matches!(d, Decision::None),
            "the lattice boundary was refuted again: {:?}",
            d
        );
    }

    /// The stepped `Lt` control: `for (i = 0; i < 4; i += 2)` runs `{0, 2}`,
    /// `i + j = 8` has no solution, and `None` is correct — the count fix must
    /// not widen an `Lt` loop.
    #[test]
    fn f8_a_stepped_lt_loop_is_unchanged() {
        let l = mk_loop_op(
            0,
            4,
            2,
            CmpOp::Lt,
            vec![
                mk_acc(AccessKind::Write, "A", 1, 0),
                mk_acc(AccessKind::Read, "A", -1, 8),
            ],
        );
        let truth = true_distance_set(0, 4, 2, CmpOp::Lt, 1, 0, -1, 8);
        assert!(
            truth.is_empty(),
            "oracle sanity: no colliding pair under `<`"
        );
        let (d, _c) = decide(&l, 0, 1);
        assert!(matches!(d, Decision::None), "got {:?}", d);
    }

    /// The helpers themselves, pinned against the IR's documented reading:
    /// `Le` widens the exclusive bound by one, a non-lattice value snaps up
    /// onto `lower + k*step`, and only a `Le` level's `upper` counts as a
    /// boundary for the decline.
    #[test]
    fn f8_domain_helpers_match_the_ir_reading() {
        let lt = IV::new("i", 0, 5, 1);
        let le = IV::with_bound_op("i", 0, 5, 1, CmpOp::Le);
        let stepped = IV::with_bound_op("i", -4, 5, 3, CmpOp::Lt);
        assert_eq!(effective_exclusive_upper(&lt), Some(5));
        assert_eq!(effective_exclusive_upper(&le), Some(6));
        // A `Le` bound at `i64::MAX` has no representable exclusive bound.
        let le_max = IV::with_bound_op("i", 0, i64::MAX, 1, CmpOp::Le);
        assert_eq!(effective_exclusive_upper(&le_max), None);
        // Snapping: 1 is inside [-4, 5) but the loop only assigns -4, -1, 2.
        assert_eq!(snap_up_to_lattice(stepped.lower, stepped.step, 1), Some(2));
        assert_eq!(snap_up_to_lattice(stepped.lower, stepped.step, -1), Some(-1));
        assert_eq!(snap_up_to_lattice(stepped.lower, stepped.step, 0), Some(2));
        // The boundary predicate fires only on a `Le` level's `upper`.
        let l = mk_loop_op(0, 5, 1, CmpOp::Le, vec![mk_acc(AccessKind::Write, "A", 1, 0)]);
        assert!(witness_on_le_boundary(&l, &[5], &[0]));
        assert!(!witness_on_le_boundary(&l, &[4], &[0]));
        let lt_l = mk_loop(0, 5, vec![mk_acc(AccessKind::Write, "A", 1, 0)]);
        assert!(!witness_on_le_boundary(&lt_l, &[5], &[0]));
    }
}
// ============================================================================
// Stepped loops
// ============================================================================

/// Decide a loop whose IVs step by more than 1, by normalising it to an
/// equivalent unit-step loop and mapping the answer back.
///
/// The normalisation is M3's: level `k` of the original runs
/// `lower, lower + s, ..., lower + (count - 1) * s` with `count` the number of
/// steps below `upper`, so the substitution `iv[k] = lower[k] + s[k] * k'` over
/// `k' in [0, count)` covers exactly the same executions. Under it each access
/// becomes `sum(index[k] * s[k] * k') + (offset + sum(index[k] * lower[k]))`,
/// so every coefficient is scaled by the step and the loop's own origin is
/// folded into the constant.
///
/// The substitution is affine and injective, so it maps a decision on the
/// normalised loop back to the original with no loss: `g(i, j) = i - j` is
/// unchanged, which is why the distance carries over as-is, and a witness
/// `(i', j')` maps back pointwise. A certificate is emitted on the **original**
/// loop, that being what the checker was handed, with the witness rewritten and
/// wrapped in `WithLoop` for the same reason M2a and M4 wrap theirs.
fn decide_stepped(loop_: &Loop, p: usize, q: usize) -> (Decision, Option<Certificate>) {
    // Every step must be positive. `validate` enforces this for a parsed loop,
    // but a step this level cannot normalise must not be silently treated as 1.
    if loop_.ivs.iter().any(|iv| iv.step <= 0) {
        return (
            Decision::Unknown("M0: IV step must be positive".into()),
            None,
        );
    }

    let mut ivs = Vec::with_capacity(loop_.depth);
    let mut scales = Vec::with_capacity(loop_.depth);
    for iv in &loop_.ivs {
        // F-8: the count is taken over the *effective* exclusive bound, so a
        // `Le` level whose boundary sits on the lattice (`for (i = 0; i <= 4;
        // i += 2)` reaching `i = 4`) keeps that iteration instead of dropping
        // it — the same undercount the dense stages had.
        let hi = match effective_exclusive_upper(iv) {
            Some(v) => v,
            None => return (Decision::Unknown("M0: IV range overflow".into()), None),
        };
        let count = match hi.checked_sub(iv.lower) {
            Some(span) => match span.checked_add(iv.step - 1) {
                Some(v) => v / iv.step,
                None => return (Decision::Unknown("M0: IV range overflow".into()), None),
            },
            None => return (Decision::Unknown("M0: IV range overflow".into()), None),
        };
        ivs.push(IV::new(iv.name.clone(), 0, count.max(0), 1));
        scales.push(iv.step);
    }

    let mut body = loop_.body.clone();
    for a in &mut body {
        let mut base_shift: i64 = 0;
        for (k, c) in a.index.iter_mut().enumerate() {
            base_shift = match base_shift.checked_add(match c.checked_mul(loop_.ivs[k].lower) {
                Some(v) => v,
                None => return (Decision::Unknown("M0: index overflow".into()), None),
            }) {
                Some(v) => v,
                None => return (Decision::Unknown("M0: index overflow".into()), None),
            };
            *c = match c.checked_mul(scales[k]) {
                Some(v) => v,
                None => return (Decision::Unknown("M0: index overflow".into()), None),
            };
        }
        // A parametric offset has no concrete value to shift, so the
        // normalisation cannot be carried out and the level abstains rather
        // than dropping the shift.
        let off = match a.offset.as_const() {
            Some(v) => v,
            None => return (Decision::Unknown("M0: parametric offset".into()), None),
        };
        a.offset = match off.checked_add(base_shift) {
            Some(v) => OffsetValue::Const(v),
            None => return (Decision::Unknown("M0: offset overflow".into()), None),
        };
    }

    let normalized = Loop {
        depth: loop_.depth,
        ivs,
        body,
        recursion: None,
        chase: None,
        assertions: vec![],
     scalars: vec![], stmts: None, atomics: vec![],};

    // A chase loop is M5's to expand; its accesses are pointers into a chain,
    // not affine subscripts, so the normalisation above would be meaningless.
    if loop_.chase.is_some() {
        return (Decision::Unknown("M0: chase metadata".into()), None);
    }

    // The checker is handed the *original* loop, so the F-6 gate inside
    // `decide_dense` has to measure that one — a stepped pair is outside the
    // closed-form fragment and can only be re-proved by enumeration.
    let (d, cert) = decide_dense(&normalized, loop_, p, q);
    let cert = cert.map(|mut c| {
        c.level = "M0".into();
        c.loop_hash = loop_.hash();
        c.witness = map_witness_back(&c.witness, &normalized, loop_);
        c.claim = map_claim_back(&c.claim, &scales);
        c
    });
    // F-8: the normalised loop is `Lt`, so the boundary test has to run in
    // the *original* coordinates the witness was just mapped back into — a
    // `Le` boundary iteration is one the checker's domain model refuses.
    if let Some(ref c) = cert {
        if let Witness::IntSolution { i, j } = &c.witness {
            if witness_on_le_boundary(loop_, i, j) {
                return (le_boundary_decline("M0"), None);
            }
        }
    }
    (map_decision_back(d, &scales), cert)
}

/// Scale a normalised-loop distance vector back to the original loop's step.
///
/// Under `iv = lower + step * iv'` the physical gap between two iterations is
/// the step times the normalised gap, so `j - i` on the original is
/// `step * (j' - i')`. Only `Exact` carries a concrete vector; every other
/// claim is step-independent and is returned untouched.
fn map_claim_back(claim: &Claim, scales: &[i64]) -> Claim {
    match claim {
        Claim::Exact(d) => Claim::Exact(
            d.iter()
                .enumerate()
                .map(|(k, &v)| v.checked_mul(scales[k]).unwrap_or(i64::MAX))
                .collect(),
        ),
        other => other.clone(),
    }
}

/// The same scaling applied to a bare [`Decision`].
fn map_decision_back(d: Decision, scales: &[i64]) -> Decision {
    match d {
        Decision::Exact(v) => Decision::Exact(
            v.iter()
                .enumerate()
                .map(|(k, &x)| x.checked_mul(scales[k]).unwrap_or(i64::MAX))
                .collect(),
        ),
        other => other,
    }
}

/// Translate a witness on the normalised unit-step loop back to the original
/// stepped one, level by level: `iv = lower + step * iv'`.
///
/// `WithLoop` and `UnsatProof` are carried through unchanged, since neither
/// names an iteration of the outer loop: the former is interpreted against the
/// loop it stores, and the latter asserts the absence of a collision rather
/// than exhibiting one.
fn map_witness_back(w: &Witness, normalized: &Loop, original: &Loop) -> Witness {
    let map = |values: &[i64]| -> Vec<i64> {
        values
            .iter()
            .enumerate()
            .map(|(k, &v)| {
                let step_v = original.ivs[k].step.checked_mul(v).unwrap_or(i64::MAX);
                original.ivs[k].lower.checked_add(step_v).unwrap_or(i64::MAX)
            })
            .collect()
    };
    match w {
        Witness::IntSolution { i, j } => Witness::IntSolution {
            i: map(i),
            j: map(j),
        },
        Witness::WithLoop { loop_, inner } => Witness::WithLoop {
            loop_: loop_.clone(),
            inner: Box::new(map_witness_back(inner, normalized, original)),
        },
        other => other.clone(),
    }
}

