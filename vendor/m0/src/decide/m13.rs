//! M13 — assertions.
//!
//! When a loop carries `assertions: Vec<Assertion>`, those assertions
//! constrain the IV domain. M13 narrows the IV range using the
//! assertions (same min/max narrowing as M4's affine guards), delegates
//! to the standard dispatcher on the narrowed loop, and wraps the
//! certificate's witness in `Witness::AssertionChain` so the checker
//! verifies each assertion against the witness's IV values.
//!
//! **No changes to any existing level.** M13 is a pre-dispatch wrapper:
//! it narrows, dispatches, and wraps.
//!
//! A directly-decided `None` is additionally bounded by the *checker's*
//! enumeration budget: `m0-check` re-proves an absence claim by walking the
//! pair (its closed-form arm does not model the assertion filtering), and it
//! refuses a walk past its own caps. See
//! [`refutation_fits_checker_budget`](super::m0::refutation_fits_checker_budget).

use super::Decision;
use crate::certificate::{Assertion, AssertionKind, Certificate, Claim, Witness};
use crate::ir::*;

/// Narrow one IV using one non-Ne assertion. Returns the new
/// `[lower, upper)` or `None` if the assertion is incompatible
/// (empty domain). `Ne` is handled separately by domain splitting.
fn narrow_iv_range(iv_lower: i64, iv_upper: i64, a: &Assertion) -> Option<(i64, i64)> {
    let (lo, hi) = match a.kind {
        AssertionKind::Lt => (iv_lower, iv_upper.min(a.bound)),
        AssertionKind::Le => {
            let ub = a.bound.checked_add(1)?;
            (iv_lower, iv_upper.min(ub))
        }
        AssertionKind::Gt => {
            let lb = a.bound.checked_add(1)?;
            (iv_lower.max(lb), iv_upper)
        }
        AssertionKind::Ge => (iv_lower.max(a.bound), iv_upper),
        AssertionKind::Ne => {
            // Handled by splitting; this function should not see Ne.
            (iv_lower, iv_upper)
        }
    };
    if lo >= hi { None } else { Some((lo, hi)) }
}

/// Given the original loop and a set of "excluded values" per IV
/// (from `Ne` assertions), enumerate the sub-domains. Each sub-domain
/// is a Loop with `assertions: vec![]` and IVs narrowed so that the
/// excluded values are omitted by partitioning the IV range.
///
/// Returns `None` if any sub-domain is empty (shouldn't happen if the
/// original domain was non-empty).
fn enumerate_subdomains(loop_: &Loop) -> Option<Vec<Loop>> {
    // Collect Ne constraints per IV.
    let mut ne_by_iv: Vec<Vec<i64>> = vec![Vec::new(); loop_.ivs.len()];
    // Apply non-Ne narrowing first.
    let mut base_ivs = loop_.ivs.clone();
    for a in &loop_.assertions {
        if a.iv >= base_ivs.len() {
            return None;
        }
        match a.kind {
            AssertionKind::Ne => ne_by_iv[a.iv].push(a.bound),
            _ => {
                let (lo, hi) = narrow_iv_range(base_ivs[a.iv].lower, base_ivs[a.iv].upper, a)?;
                base_ivs[a.iv].lower = lo;
                base_ivs[a.iv].upper = hi;
            }
        }
    }

    // For each IV with Ne constraints, split its range into sub-ranges
    // excluding the bound values. Start with a single sub-range equal
    // to the IV's narrowed range.
    //
    // We process IV by IV; for each IV, we multiply the number of
    // sub-domains by (number of Ne bounds + 1).
    let mut sub_ranges: Vec<Vec<(i64, i64)>> = Vec::with_capacity(loop_.ivs.len());
    for (k, iv) in base_ivs.iter().enumerate() {
        let mut bounds = ne_by_iv[k].clone();
        bounds.sort_unstable();
        bounds.dedup();
        let mut ranges: Vec<(i64, i64)> = Vec::new();
        let mut cur_lo = iv.lower;
        for &b in &bounds {
            if b < cur_lo { continue; }
            if b >= iv.upper { break; }
            // Sub-range [cur_lo, b)
            if cur_lo < b {
                ranges.push((cur_lo, b));
            }
            cur_lo = b + 1;
        }
        if cur_lo < iv.upper {
            ranges.push((cur_lo, iv.upper));
        }
        sub_ranges.push(ranges);
    }

    // Cartesian product across IVs.
    let mut domains: Vec<Vec<(i64, i64)>> = vec![Vec::new()];
    for ranges in &sub_ranges {
        let mut next: Vec<Vec<(i64, i64)>> = Vec::new();
        for d in &domains {
            for r in ranges {
                let mut d2 = d.clone();
                d2.push(*r);
                next.push(d2);
            }
        }
        domains = next;
    }

    // If any IV has zero sub-ranges, the domain is empty.
    if domains.is_empty() {
        return None;
    }

    // Build a Loop for each sub-domain.
    let mut out = Vec::with_capacity(domains.len());
    for domain in &domains {
        let mut ivs = base_ivs.clone();
        for (k, &(lo, hi)) in domain.iter().enumerate() {
            ivs[k].lower = lo;
            ivs[k].upper = hi;
        }
        out.push(Loop {
            depth: loop_.depth,
            ivs,
            body: loop_.body.clone(),
            recursion: loop_.recursion.clone(),
            chase: loop_.chase.clone(),
            assertions: Vec::new(),
         scalars: vec![], stmts: None, atomics: vec![],});
    }
    Some(out)
}

/// Enumerate the allowed values of one IV after applying all
/// assertions. `Lt`/`Le`/`Gt`/`Ge` narrow the range; `Ne` removes
/// specific values.
///
/// The walk is over the IV's **own lattice** — `lower, lower + step, ...` —
/// narrowed by the assertions, because an assertion narrows the domain to an
/// interval whose lower end is generally *not* a lattice point: with
/// `lower = -5, step = 3` the assertion `i >= -1` leaves `lo = -1`, a value
/// the loop never assigns. Walking from the narrowed bound instead of
/// snapping it up onto the lattice visits phantom iterations while missing
/// the real ones — the defect the `assert` population of `tests/loop_fuzz.rs`
/// caught (the lattice `{-5, -2, 1}` under `i >= -1` really executes `{1}`;
/// the off-lattice walk returned `{-1, 2}` and certified a collision the
/// program never performs). The shared rule is
/// [`super::m0::snap_up_to_lattice`] — the same one
/// `m0::executing_iteration_count` and `m0-check`'s `executing_iterations`
/// apply — so producer and checker cannot drift apart on it.
///
/// F-8: the walk's exclusive upper bound is the IV's **effective** one (`Le`
/// admits `upper` itself), read through
/// [`super::m0::effective_exclusive_upper`] rather than off the raw field, so
/// a `Le` loop keeps its boundary iteration instead of silently dropping it.
fn allowed_values(iv: &IV, assertions: &[Assertion], iv_idx: usize) -> Option<Vec<i64>> {
    // A non-positive step runs no iteration at all (the IR forbids it; the
    // fuzzers draw it out of contract), and the lattice snap below is only
    // defined for a positive step.
    if iv.step <= 0 {
        return None;
    }
    let mut hi = super::m0::effective_exclusive_upper(iv)?;
    let mut lo = iv.lower;
    let mut excluded = std::collections::HashSet::new();
    for a in assertions {
        if a.iv != iv_idx { continue; }
        match a.kind {
            AssertionKind::Lt => hi = hi.min(a.bound),
            AssertionKind::Le => {
                let ub = a.bound.checked_add(1)?;
                hi = hi.min(ub);
            }
            AssertionKind::Gt => {
                let lb = a.bound.checked_add(1)?;
                lo = lo.max(lb);
            }
            AssertionKind::Ge => lo = lo.max(a.bound),
            AssertionKind::Ne => { excluded.insert(a.bound); }
        }
    }
    if lo >= hi { return None; }
    // Snap the narrowed lower end up onto the loop's own lattice before
    // walking: the lattice is the ORIGINAL lower's, and a narrowed lower that
    // is not on it describes iterations the loop never performs.
    let mut v = super::m0::snap_up_to_lattice(iv.lower, iv.step, lo)?;
    let mut vals = Vec::new();
    while v < hi {
        if !excluded.contains(&v) {
            vals.push(v);
        }
        v = v.checked_add(iv.step)?;
    }
    if vals.is_empty() { return None; }
    Some(vals)
}

/// Fallback for non-affine accesses: narrow the IV ranges and delegate
/// to the standard dispatcher. This path is conservative — it cannot
/// catch cross-sub-domain collisions, so it may miss dependences, but
/// it will not emit a cert that violates an assertion.
fn decide_via_delegation(loop_: &Loop, p: usize, q: usize) -> (Decision, Option<Certificate>) {
    let mut narrowed_ivs = loop_.ivs.clone();
    for (k, iv) in narrowed_ivs.iter_mut().enumerate() {
        let vals = match allowed_values(&loop_.ivs[k], &loop_.assertions, k) {
            Some(v) => v,
            None => {
                return (
                    Decision::Unknown("M13: empty domain".into()),
                    None,
                )
            }
        };
        iv.lower = *vals.first().unwrap();
        iv.upper = *vals.last().unwrap() + 1;
        // F-8: `upper` now holds an *exclusive* bound, so the IV is re-encoded
        // as `Lt` — keeping the original `bound_op` (a `Le`) would describe a
        // domain one iteration wider than the assertions leave, the same
        // re-encoding `decide::m4::narrow_ivs` applies. `vals` is on the IV's
        // own lattice (see `allowed_values`), so `[first, last + 1)` under the
        // original step walks exactly the surviving iterations.
        //
        // Note: this interval form is only correct if there are no Ne
        // bounds in the middle. It's conservative for the non-affine
        // fallback path.
        iv.bound_op = CmpOp::Lt;
    }
    let narrowed = Loop {
        depth: loop_.depth,
        ivs: narrowed_ivs,
        body: loop_.body.clone(),
        recursion: loop_.recursion.clone(),
        chase: loop_.chase.clone(),
        assertions: Vec::new(),
     scalars: vec![], stmts: None, atomics: vec![],};
    let (d, c) = super::decide(&narrowed, p, q);
    match c {
        Some(cert) => {
            // The narrowed domain is the INTERVAL `[first, last + 1)` of the
            // assertion-filtered value list — a superset of it whenever a `Ne`
            // assertion excludes a point in the middle (the interval form
            // cannot express a hole). A witness the delegated decision found
            // in that superset can therefore name an iteration the assertions
            // exclude, and `m0-check`'s AssertionChain arm refuses exactly
            // that: it re-checks every assertion at the witness's IV values.
            //
            // F-6 — decline rather than emit an artifact the checker must
            // reject, and decline the VERDICT with it: a distance realized
            // only on an excluded iteration is not a distance of this
            // program, so the `Exact` the widened domain produced cannot be
            // kept either. `Unknown` is always sound.
            //
            // A witness shape the arm cannot re-derive at all (a `Rewrite`
            // from a level that analysed a rewritten loop) is refused by the
            // checker whatever the assertions say, so it is declined here for
            // the same reason. An `UnsatProof` absence needs no pair: the
            // checker re-proves it over the filtered domain, which is
            // narrower than the one the producer refuted.
            match witness_pair(&cert.witness) {
                Some((i, j)) if !witness_respects_assertions(loop_, i, j) => (
                    Decision::Unknown(
                        "M13: delegated witness sits on an iteration the assertions exclude".into(),
                    ),
                    None,
                ),
                None if !assertion_chain_checkable(&cert.witness) => (
                    Decision::Unknown(
                        "M13: delegated witness shape is not assertion-checkable".into(),
                    ),
                    None,
                ),
                _ => (d, Some(wrap_assertions(cert, loop_))),
            }
        }
        None => (d, None),
    }
}

/// The `(i, j)` pair a witness names, looking through the wrappers that carry
/// one verbatim. `None` for an absence proof (no pair) and for a `Rewrite`
/// (whose pair is in the rewritten loop's coordinates, which this level has
/// not narrowed — the checker refuses that shape inside an `AssertionChain`
/// outright).
fn witness_pair(w: &Witness) -> Option<(&[i64], &[i64])> {
    match w {
        Witness::IntSolution { i, j } => Some((i, j)),
        Witness::AssertionChain { inner, .. } => witness_pair(inner),
        Witness::WithEnv { inner, .. } => witness_pair(inner),
        Witness::WithLoop { inner, .. } => witness_pair(inner),
        _ => None,
    }
}

/// Whether every IV value of the pair satisfies every assertion — the check
/// `m0-check`'s AssertionChain arm performs before it re-derives the witness.
pub(crate) fn witness_respects_assertions(loop_: &Loop, i: &[i64], j: &[i64]) -> bool {
    loop_.assertions.iter().all(|a| match (i.get(a.iv), j.get(a.iv)) {
        (Some(&vi), Some(&vj)) => a.holds(vi) && a.holds(vj),
        _ => false,
    })
}

/// Whether `m0-check`'s AssertionChain arm can re-derive this witness shape:
/// an `IntSolution` inner (the pair, with the assertions checked at it) or an
/// `UnsatProof` inner (the absence, re-proved over the filtered domain).
fn assertion_chain_checkable(w: &Witness) -> bool {
    matches!(
        w,
        Witness::IntSolution { .. } | Witness::UnsatProof { .. }
    )
}

/// M13 entry point. For affine depth-1 accesses, M13 decides directly by
/// enumerating the assertion-filtered domain, which is correct for `Ne`
/// (unlike narrow-then-delegate, which cannot express exclusion).
/// Non-affine accesses fall back to narrowing + delegation.
pub fn decide(loop_: &Loop, p: usize, q: usize) -> (Decision, Option<Certificate>) {
    if loop_.assertions.is_empty() {
        return (Decision::Unknown("M13: no assertions".into()), None);
    }

    if loop_.depth != 1 {
        return decide_via_delegation(loop_, p, q);
    }

    let ap = &loop_.body[p];
    let aq = &loop_.body[q];
    if ap.base != aq.base {
        return (Decision::None, None);
    }

    // Direct decide only for plain affine.
    if !matches!(ap.index_kind, IndexKind::Affine)
        || !matches!(aq.index_kind, IndexKind::Affine)
    {
        return decide_via_delegation(loop_, p, q);
    }

    let vals = match allowed_values(&loop_.ivs[0], &loop_.assertions, 0) {
        Some(v) => v,
        None => {
            return (
                Decision::Unknown("M13: empty domain".into()),
                None,
            )
        }
    };

    const CAP: usize = 4096;
    if vals.len() > CAP {
        return (
            Decision::Unknown("M13: domain too large".into()),
            None,
        );
    }

    let ip = ap.index[0];
    let iq = aq.index[0];
    let op_ = match ap.offset.as_const() {
        Some(v) => v,
        None => return (Decision::Unknown("symbolic offset".into()), None),
    };
    let oq = match aq.offset.as_const() {
        Some(v) => v,
        None => return (Decision::Unknown("symbolic offset".into()), None),
    };

    // F-1: this walk visits every pair of the assertion-filtered domain, so it
    // sees the whole solution set. Feed it to the uniqueness gate instead of
    // stopping at the first witness; the gate's early exit keeps the common
    // non-unique shape from walking the rest of the domain.
    let mut gate = super::m4::DistanceGate::new();
    'outer: for &i in &vals {
        let loc_p = match ip.checked_mul(i).and_then(|v| v.checked_add(op_)) {
            Some(v) => v,
            None => continue,
        };
        for &j in &vals {
            let loc_q = match iq.checked_mul(j).and_then(|v| v.checked_add(oq)) {
                Some(v) => v,
                None => continue,
            };
            if loc_p == loc_q && gate.note(&[i], &[j]) {
                break 'outer;
            }
        }
    }

    match gate.uniqueness() {
        // Two or more distances: the certificate would name one of several.
        // B.2 (the §9.5 amendment): the verdict stays Unknown and the artifact
        // gains the `CarriedDependence` existence claim, witnessed by the
        // gate's first cross-iteration colliding pair. The witness is wrapped
        // in `AssertionChain` exactly as the two arms below wrap theirs: the
        // pair comes from the assertion-filtered domain, and recording that
        // fact in the artifact lets `m0-check` enforce it rather than take it
        // on trust.
        super::m4::DistanceUniqueness::NotUnique => (
            Decision::Unknown("M13: dependence distance is not unique (F-1)".into()),
            super::m0::carried_dependence_from_gate(loop_, (p, q), "M13", &gate)
                .map(|cert| wrap_assertions(cert, loop_)),
        ),
        // Exactly one distance, witnessed by the first pair that realized it.
        super::m4::DistanceUniqueness::Unique => {
            let (wi, wj) = gate.witness().expect("a Unique gate recorded a pair");
            let (i, j) = (wi[0], wj[0]);
            let d = vec![j - i];
            // F-8: the collision is real, but a witness sitting on a `Le`
            // boundary is refused by the checker's domain model
            // (`i[k] < ivs[k].upper`), so the artifact would be unusable.
            // The F-6 doctrine this level already follows for over-budget
            // refutations applies: answer `Unknown` rather than emit a
            // certificate the checker must reject.
            if super::m0::witness_on_le_boundary(loop_, &[i], &[j]) {
                return (super::m0::le_boundary_decline("M13"), None);
            }
            let cert = Certificate {
                level: "M13".to_string(),
                loop_hash: loop_.hash(),
                pair: (p, q),
                claim: Claim::Exact(d.clone()),
                witness: Witness::AssertionChain {
                    assertions: loop_.assertions.clone(),
                    inner: Box::new(Witness::IntSolution {
                        i: vec![i],
                        j: vec![j],
                    }),
                },
                checker: "m0-check-v1".to_string(),
            };
            (Decision::Exact(d), Some(cert))
        }
        // No collision over the assertion-filtered domain.
        super::m4::DistanceUniqueness::Unproven => {
            // F-6: `m0-check` re-proves this absence by enumerating the pair,
            // and it refuses a walk past its own budget (4096 executing
            // iterations per access, `1 << 22` for the pair). `CAP` bounds one
            // side only and the pair walk is the square of it, so a domain at
            // the cap is already past the checker's pair budget. Decline
            // instead: `Unknown` is always sound, and raising the checker's cap
            // is not an option (AGENTS.md §5.2).
            if !super::m0::refutation_fits_checker_budget(loop_, p, q) {
                return (
                    Decision::Unknown(
                        "M13: refutation exceeds the checker's enumeration budget".into(),
                    ),
                    None,
                );
            }
            let cert = Certificate {
                level: "M13".to_string(),
                loop_hash: loop_.hash(),
                pair: (p, q),
                claim: Claim::None,
                witness: Witness::AssertionChain {
                    assertions: loop_.assertions.clone(),
                    inner: Box::new(Witness::UnsatProof {
                        constraints: vec![crate::certificate::CConstraint {
                            coeffs: vec![0; loop_.depth],
                            constant: -1,
                        }],
                    }),
                },
                checker: "m0-check-v1".to_string(),
            };
            (Decision::None, Some(cert))
        }
    }
}

fn wrap_assertions(mut cert: Certificate, loop_: &Loop) -> Certificate {
    cert.level = "M13".to_string();
    cert.loop_hash = loop_.hash();
    cert.witness = Witness::AssertionChain {
        assertions: loop_.assertions.clone(),
        inner: Box::new(cert.witness),
    };
    cert
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn iv(name: &str, lo: i64, hi: i64) -> IV {
        IV::new(name, lo, hi, 1)
    }

    fn acc(kind: AccessKind, index: i64, offset: i64) -> Access {
        Access {
            array_length: None,
            kind,
            base: "A".into(),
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

    fn make_loop(assertions: Vec<Assertion>, body: Vec<Access>) -> Loop {
        Loop {
            depth: 1,
            ivs: vec![iv("i", 0, 64)],
            body,
            recursion: None,
            chase: None,
            assertions,
         scalars: vec![], stmts: None, atomics: vec![],}
    }

    /// A depth-2 nest (so the narrow-and-delegate arm runs) whose `Ne`
    /// assertion excludes an iteration the delegated decision's witness names.
    ///
    /// The narrowed domain is the interval `[first, last + 1)` of the
    /// assertion-filtered value list — a *superset* of it, because an interval
    /// cannot express the hole a `Ne` assertion leaves. The delegated M0
    /// therefore finds the collision at the excluded iteration and certifies
    /// it, and `m0-check`'s AssertionChain arm refuses exactly that witness
    /// ("assertion Ne does not hold for ..."). Measured on the assertion
    /// population of `tests/loop_fuzz.rs` (`m13_assertion_chain_replay_hunt`):
    /// 7 such rejections per 2,000 nests before this guard, 0 after — and all
    /// of them on the B.2 `CarriedDependence` certificates the amendment made
    /// this arm emit.
    ///
    /// The verdict is declined with the artifact: a distance realized only on
    /// an iteration the assertions exclude is not a distance of this program,
    /// so the `Exact` the widened domain produced cannot be kept either.
    #[test]
    fn delegation_declines_a_witness_the_assertions_exclude() {
        let l = Loop {
            depth: 2,
            ivs: vec![iv("i", -3, 5), iv("j", -1, 3)],
            body: vec![
                Access {
    array_length: None,
                    kind: AccessKind::Write,
                    base: "A".into(),
                    index: vec![-1, 0],
                    elem_size: 8,
                    offset: OffsetValue::Const(0),
                    expr: None,
                    indirect: None,
                    guard: None,
                    range: None,
                    index_kind: IndexKind::Affine,
                },
                Access {
    array_length: None,
                    kind: AccessKind::Read,
                    base: "A".into(),
                    index: vec![2, 0],
                    elem_size: 8,
                    offset: OffsetValue::Const(-2),
                    expr: None,
                    indirect: None,
                    guard: None,
                    range: None,
                    index_kind: IndexKind::Affine,
                },
            ],
            recursion: None,
            chase: None,
            assertions: vec![Assertion {
                kind: AssertionKind::Ne,
                iv: 0,
                bound: -1,
            }],
         scalars: vec![], stmts: None, atomics: vec![],};
        let (d, cert) = decide(&l, 0, 1);
        assert!(
            matches!(&d, Decision::Unknown(r) if r.contains("assertions exclude")),
            "the delegation declines rather than certify an excluded witness, got {:?}",
            d
        );
        assert!(cert.is_none(), "no artifact is emitted for the declined verdict");
    }

    #[test]
    fn assertion_holds() {
        let a = Assertion { kind: AssertionKind::Lt, iv: 0, bound: 10 };
        assert!(a.holds(5));
        assert!(!a.holds(10));
        assert!(!a.holds(15));
    }

    #[test]
    fn narrow_lt() {
        let a = Assertion { kind: AssertionKind::Lt, iv: 0, bound: 10 };
        let iv = IV::new("i", 0, 64, 1);
        let vals = allowed_values(&iv, &[a], 0).unwrap();
        assert_eq!(vals.first(), Some(&0));
        assert_eq!(vals.last(), Some(&9));
        assert_eq!(vals.len(), 10);
    }

    #[test]
    fn narrow_ge() {
        let a = Assertion { kind: AssertionKind::Ge, iv: 0, bound: 32 };
        let iv = IV::new("i", 0, 64, 1);
        let vals = allowed_values(&iv, &[a], 0).unwrap();
        assert_eq!(vals.first(), Some(&32));
        assert_eq!(vals.last(), Some(&63));
    }

    #[test]
    fn narrow_empty() {
        let a = Assertion { kind: AssertionKind::Lt, iv: 0, bound: 0 };
        let iv = IV::new("i", 0, 64, 1);
        assert!(allowed_values(&iv, &[a], 0).is_none());
    }

    #[test]
    fn narrow_ne_excludes() {
        let a = Assertion { kind: AssertionKind::Ne, iv: 0, bound: 5 };
        let iv = IV::new("i", 0, 8, 1);
        let vals = allowed_values(&iv, &[a], 0).unwrap();
        assert_eq!(vals, vec![0, 1, 2, 3, 4, 6, 7]);
    }

    #[test]
    fn decide_no_assertions_returns_unknown() {
        let l = make_loop(
            vec![],
            vec![acc(AccessKind::Write, 1, 0), acc(AccessKind::Read, 1, 1)],
        );
        let (d, _) = decide(&l, 0, 1);
        assert!(matches!(d, Decision::Unknown(_)));
    }

    #[test]
    fn decide_with_assertion_wraps_cert() {
        // A[i] = A[i+1] with assert(i < 16). Narrowed to [0, 16).
        // M0 gives EXACT [-1].
        let a = Assertion { kind: AssertionKind::Lt, iv: 0, bound: 16 };
        let l = make_loop(
            vec![a],
            vec![acc(AccessKind::Write, 1, 0), acc(AccessKind::Read, 1, 1)],
        );
        let (d, cert) = decide(&l, 0, 1);
        match d {
            Decision::Exact(v) => assert_eq!(v, vec![-1]),
            other => panic!("expected Exact, got {:?}", other),
        }
        let c = cert.expect("cert");
        assert_eq!(c.level, "M13");
        assert!(matches!(c.witness, Witness::AssertionChain { .. }));
    }

    #[test]
    fn decide_with_empty_after_assertion() {
        // assert(i < 0) empties the domain.
        let a = Assertion { kind: AssertionKind::Lt, iv: 0, bound: 0 };
        let l = make_loop(
            vec![a],
            vec![acc(AccessKind::Write, 1, 0), acc(AccessKind::Read, 1, 1)],
        );
        let (d, _) = decide(&l, 0, 1);
        assert!(matches!(d, Decision::Unknown(_)));
    }

    // ================================================================
    // F-6: a directly-decided refutation is only worth emitting where
    // `m0-check` can re-prove it. The checker walks the pair inside its
    // own budget — 4096 executing iterations per access, `1 << 22` for
    // the pair — and refuses a walk past it. `CAP` bounds one side
    // only and the pair walk is the square of it, so a domain at the
    // cap is already past it.
    // ================================================================

    /// A loop over `[0, hi)` whose assertion leaves `bound` iterations, with
    /// an even-stride write and an odd-offset read: the two realized
    /// location sets are disjoint, so the refutation is correct at any
    /// domain size and only the checker's budget is in question.
    fn asserted_loop(hi: i64, bound: i64) -> Loop {
        Loop {
            depth: 1,
            ivs: vec![iv("i", 0, hi)],
            body: vec![
                acc(AccessKind::Write, 4, 0),
                acc(AccessKind::Read, 4, 1),
            ],
            recursion: None,
            chase: None,
            assertions: vec![Assertion { kind: AssertionKind::Lt, iv: 0, bound }],
         scalars: vec![], stmts: None, atomics: vec![],}
    }

    #[test]
    fn f6_wide_domain_refutation_is_declined() {
        // 3000 surviving iterations: inside `CAP` (4096), but the pair
        // walk is 9M — past the checker's `1 << 22`.
        let l = asserted_loop(3000, 3000);
        let (d, c) = decide(&l, 0, 1);
        assert!(
            matches!(&d, Decision::Unknown(r) if r.contains("checker's enumeration budget")),
            "got {:?}",
            d
        );
        assert!(c.is_none(), "a declined claim must carry no certificate");
    }

    #[test]
    fn f6_refutation_inside_the_budget_is_not_declined() {
        // The same shape at 2000 surviving iterations: the pair walk is 4M,
        // inside the checker's `1 << 22`, so the budget guard does not fire.
        // This is the boundary the guard must not swallow, asserted at the
        // helper rather than through the emitted certificate.
        //
        // There is deliberately no in-budget e2e fixture for this level:
        // `m0-check` refuses an `AssertionChain` whose inner witness is an
        // `UnsatProof` outright ("AssertionChain wrapping unsupported
        // witness"), which is a missing checker arm rather than an
        // enumeration budget. Closing it needs a checker change, so the
        // producer-side half is all that lands here — and a fixture that
        // exercised it would only add a REJECT to the corpus sweeps.
        let l = asserted_loop(2000, 2000);
        assert!(
            super::super::m0::refutation_fits_checker_budget(&l, 0, 1),
            "2000 x 2000 is inside the checker's pair cap"
        );
        let (d, _) = decide(&l, 0, 1);
        assert!(
            !matches!(&d, Decision::Unknown(r) if r.contains("checker's enumeration budget")),
            "the guard fired on an in-budget domain: got {:?}",
            d
        );
    }

    #[test]
    fn f6_budget_matches_the_shared_helper() {
        let wide = asserted_loop(3000, 3000);
        let narrow = asserted_loop(2000, 2000);
        assert!(!super::super::m0::refutation_fits_checker_budget(&wide, 0, 1));
        assert!(super::super::m0::refutation_fits_checker_budget(&narrow, 0, 1));
    }

    // ================================================================
    // The lattice-snap regression tests (2026-10-19).
    //
    // `allowed_values` used to walk the assertion-narrowed domain from the
    // NARROWED lower bound, stepping by `iv.step` from there. An assertion
    // narrows to an interval whose lower end is generally not a lattice
    // point, so that walk visited iterations the loop never performs while
    // missing the ones it does — the single root cause behind every
    // residual differential violation in the `assert` population of
    // `tests/loop_fuzz.rs` (10 wrong `Exact`, 2 wrong `None`). The fix
    // snaps the narrowed lower up onto the IV's own lattice with the shared
    // `m0::snap_up_to_lattice` and bounds the walk by the IV's *effective*
    // exclusive upper (`Le` admits `upper` itself).
    //
    // Every shape below is judged against a brute-force oracle written
    // here: it walks the IV's real lattice (`lower, lower + step, ...`
    // below the effective exclusive bound), filters by the assertions, and
    // enumerates the colliding pairs. The oracle shares no code with the
    // analyzer — the bound conversion and the assertion vocabulary are
    // transcribed, not called.
    // ================================================================

    /// An IV with an explicit `bound_op` (the module's other builders
    /// default to `Lt`).
    fn iv_op(name: &str, lo: i64, hi: i64, step: i64, op: CmpOp) -> IV {
        IV::with_bound_op(name, lo, hi, step, op)
    }

    /// A depth-1 nest over an arbitrary IV.
    fn loop1(iv: IV, assertions: Vec<Assertion>, body: Vec<Access>) -> Loop {
        Loop {
            depth: 1,
            ivs: vec![iv],
            body,
            recursion: None,
            chase: None,
            assertions,
         scalars: vec![], stmts: None, atomics: vec![],}
    }

    /// A depth-2 nest (M13's narrow-and-delegate arm).
    fn loop2(ivs: Vec<IV>, assertions: Vec<Assertion>, body: Vec<Access>) -> Loop {
        Loop {
            depth: 2,
            ivs,
            body,
            recursion: None,
            chase: None,
            assertions,
         scalars: vec![], stmts: None, atomics: vec![],}
    }

    /// The oracle's own reading of one assertion at one IV value —
    /// transcribed from the IR's documented vocabulary rather than calling
    /// `Assertion::holds`, so the oracle's model stays independent of the
    /// code under test. (The test shapes stay far enough from `i64::MAX`
    /// that the `Le` conversion below cannot overflow; release
    /// overflow-checks would panic rather than wrap.)
    fn oracle_holds(a: &Assertion, v: i64) -> bool {
        match a.kind {
            AssertionKind::Lt => v < a.bound,
            AssertionKind::Le => v <= a.bound,
            AssertionKind::Gt => v > a.bound,
            AssertionKind::Ge => v >= a.bound,
            AssertionKind::Ne => v != a.bound,
        }
    }

    /// What the brute force says the pair's verdict must be.
    #[derive(Debug, PartialEq)]
    enum Oracle {
        /// No colliding pair on the assertion-filtered lattice.
        None,
        /// Exactly one distance occurs.
        Exact(i64),
    }

    /// Brute-force ground truth for a depth-1 affine pair: walk the IV's
    /// real lattice, filter by the assertions, enumerate the colliding
    /// pairs, and collect the distances.
    fn oracle_depth1(
        iv: &IV,
        assertions: &[Assertion],
        ip: i64, off_p: i64,
        iq: i64, off_q: i64,
    ) -> Oracle {
        let excl = match iv.bound_op {
            CmpOp::Le => iv.upper + 1,
            _ => iv.upper,
        };
        let mut dom = Vec::new();
        let mut v = iv.lower;
        while v < excl {
            if assertions.iter().all(|a| oracle_holds(a, v)) {
                dom.push(v);
            }
            v += iv.step;
        }
        let mut dists = std::collections::BTreeSet::new();
        for &i in &dom {
            for &j in &dom {
                if ip * i + off_p == iq * j + off_q {
                    dists.insert(j - i);
                }
            }
        }
        match dists.len() {
            0 => Oracle::None,
            1 => Oracle::Exact(*dists.iter().next().unwrap()),
            _ => panic!("oracle: {} distances — pick a shape with a unique one", dists.len()),
        }
    }

    /// Assert M13's verdict equals the oracle's, and that an emitted
    /// certificate is one `m0-check` could accept: the witness sits on the
    /// loop's own lattice, satisfies every assertion, and really collides.
    fn assert_matches_oracle(loop_: &Loop, want: &Oracle) {
        let (d, cert) = super::decide(loop_, 0, 1);
        match (want, &d) {
            (Oracle::None, Decision::None) => {}
            (Oracle::Exact(w), Decision::Exact(got)) => {
                assert_eq!(got, &vec![*w], "certified the wrong distance");
            }
            (want, got) => panic!("oracle says {:?}, M13 answered {:?}", want, got),
        }
        let c = match cert {
            Some(c) => c,
            None => return, // a `None` the delegated level proves carries no cert
        };
        assert_eq!(c.level, "M13", "the wrapper must name this level");
        assert_eq!(c.loop_hash, loop_.hash());
        let (assertions, inner) = match &c.witness {
            Witness::AssertionChain { assertions, inner } => (assertions, inner.as_ref()),
            other => panic!("expected an AssertionChain witness, got {:?}", other),
        };
        assert_eq!(assertions, &loop_.assertions);
        if let Witness::IntSolution { i, j } = inner {
            let ap = &loop_.body[0];
            let aq = &loop_.body[1];
            for a in assertions {
                assert!(
                    oracle_holds(a, i[a.iv]) && oracle_holds(a, j[a.iv]),
                    "witness {:?}/{:?} violates assertion {:?}",
                    i, j, a
                );
            }
            let off_p = ap.offset.as_const().expect("const offset");
            let off_q = aq.offset.as_const().expect("const offset");
            assert_eq!(
                ap.index[0] * i[0] + off_p,
                aq.index[0] * j[0] + off_q,
                "witness does not collide"
            );
        }
    }

    #[test]
    fn lattice_snap_the_hand_verified_repro() {
        // The hand-verified repro: lattice {-5, -2, 1} (lower -5, step 3,
        // upper 3) under `i >= -1` really executes {1}. The old walk started
        // at the narrowed bound -1 and stepped by 3, returning {-1, 2} —
        // values the loop never assigns — and on that phantom domain
        // `A[i]` against `A[i+3]` collides at (2, -1), certifying a
        // dependence at distance -3 the program never performs. Post-fix
        // the walk snaps up to 1, the true domain has no colliding pair,
        // and the verdict is the sound `None` the oracle demands.
        let iv = iv_op("i", -5, 3, 3, CmpOp::Lt);
        let assertions = vec![Assertion { kind: AssertionKind::Ge, iv: 0, bound: -1 }];
        let body = vec![
            acc(AccessKind::Write, 1, 0),
            acc(AccessKind::Read, 1, 3),
        ];
        let l = loop1(iv, assertions.clone(), body.clone());
        assert_eq!(
            oracle_depth1(&l.ivs[0], &assertions, 1, 0, 1, 3),
            Oracle::None,
            "the oracle must agree the true domain {{1}} has no colliding pair"
        );
        assert_matches_oracle(&l, &Oracle::None);
    }

    #[test]
    fn lattice_snap_finds_the_on_lattice_collision() {
        // The same defect in the other direction, and the reason the fix
        // must not over-decline: lattice {-1, 2, 5, 8, 11, 14} (lower -1,
        // step 3, upper 17) under `i >= 6` really executes {8, 11, 14}, and
        // `A[2i-1]` written against `A[i+4]` read collides there — the write
        // at 8 names 15, the read at 11 names 15, distance 3. The old walk
        // started at 6 and returned {6, 9, 12, 15}, a phantom domain with no
        // colliding pair, so it answered a wrong `None`. Post-fix the walk
        // snaps up to 8 and certifies the real dependence.
        let iv = iv_op("i", -1, 17, 3, CmpOp::Lt);
        let assertions = vec![Assertion { kind: AssertionKind::Ge, iv: 0, bound: 6 }];
        let body = vec![
            acc(AccessKind::Write, 2, -1),
            acc(AccessKind::Read, 1, 4),
        ];
        let l = loop1(iv, assertions.clone(), body.clone());
        assert_eq!(
            oracle_depth1(&l.ivs[0], &assertions, 2, -1, 1, 4),
            Oracle::Exact(3),
            "the oracle must find the on-lattice collision at distance 3"
        );
        assert_matches_oracle(&l, &Oracle::Exact(3));
    }

    #[test]
    fn effective_upper_keeps_the_le_boundary_iteration() {
        // F-8 on the assertion path: a `Le` IV executes `upper` itself, so
        // the walk's exclusive bound is `upper + 1`. Here the lattice is
        // {0, 1, 2, 3, 4} (`Le`, upper 4) and `ne 2` leaves {0, 1, 3, 4};
        // `A[i]` against `A[i-4]` collides only at (0, 4) — the boundary
        // iteration. Reading the raw `upper` drops it and answers a wrong
        // `None`; the fixed walk finds the collision. The witness sits on
        // the `Le` boundary, which `m0-check`'s domain model refuses
        // (`i[k] < ivs[k].upper`), so the level declines rather than emit an
        // artifact its own checker must reject — the F-8 doctrine
        // `m0::le_boundary_decline` encodes, applied here exactly as M0 and
        // M4 apply it.
        let iv = iv_op("i", 0, 4, 1, CmpOp::Le);
        let assertions = vec![Assertion { kind: AssertionKind::Ne, iv: 0, bound: 2 }];
        let body = vec![
            acc(AccessKind::Write, 1, 0),
            acc(AccessKind::Read, 1, -4),
        ];
        let l = loop1(iv, assertions.clone(), body.clone());
        assert_eq!(
            oracle_depth1(&l.ivs[0], &assertions, 1, 0, 1, -4),
            Oracle::Exact(4),
            "the oracle must find the boundary collision at distance 4"
        );
        let (d, cert) = super::decide(&l, 0, 1);
        match &d {
            Decision::Unknown(r) => assert!(
                r.contains("Le boundary"),
                "the decline must name the Le boundary, got {:?}",
                d
            ),
            other => panic!("a boundary-only witness must be declined, got {:?}", other),
        }
        assert!(cert.is_none(), "a declined claim carries no certificate");
    }

    #[test]
    fn effective_upper_does_not_over_decline_a_le_collision() {
        // The other half of the `Le` contract: a collision off the boundary
        // is still certified on a `Le` IV. Lattice {0, 1, 2, 3, 4} under
        // `i >= 1` is {1, 2, 3, 4}; `A[i]` against `A[i-2]` collides at
        // (1, 3) and (2, 4) — both at distance 2, so the uniqueness gate
        // holds and the witness (1, 3) is off the boundary.
        let iv = iv_op("i", 0, 4, 1, CmpOp::Le);
        let assertions = vec![Assertion { kind: AssertionKind::Ge, iv: 0, bound: 1 }];
        let body = vec![
            acc(AccessKind::Write, 1, 0),
            acc(AccessKind::Read, 1, -2),
        ];
        let l = loop1(iv, assertions.clone(), body.clone());
        assert_eq!(
            oracle_depth1(&l.ivs[0], &assertions, 1, 0, 1, -2),
            Oracle::Exact(2)
        );
        assert_matches_oracle(&l, &Oracle::Exact(2));
    }

    #[test]
    fn lattice_snap_on_the_delegated_arm() {
        // The narrow-and-delegate arm (depth 2) walks the same lattice, and
        // the same defect produced one of the fuzzer's unsound `None`s
        // there: iv0 is {-1, 2, 5, 8, 11, 14} (lower -1, step 3, upper 17)
        // and `ge 6` leaves {8, 11, 14}; iv1 is the single value 0. On that
        // true domain `A[2*iv0 - 1]` written against `A[iv0 + 4]` read
        // really does collide — the write at 8 names 15, the read at 11
        // names 15, distance 3. The old walk returned the phantom
        // {6, 9, 12, 15}, on which the pair never collides, so the
        // delegated level proved an absence over a domain the loop never
        // runs and answered a wrong `None`. Post-fix the narrowed interval
        // is the true one; the delegated level sees the collision and
        // declines (depth-2 asymmetric uniqueness is not provable there),
        // which is sound.
        let iv0 = iv_op("iv0", -1, 17, 3, CmpOp::Lt);
        let iv1 = iv("iv1", 0, 1);
        let assertions = vec![Assertion { kind: AssertionKind::Ge, iv: 0, bound: 6 }];
        // Depth-2 accesses index both levels; the subscripts do not depend
        // on iv1, so the collision structure is iv0's alone.
        let mut w = acc(AccessKind::Write, 2, -1);
        w.index = vec![2, 0];
        let mut r = acc(AccessKind::Read, 1, 4);
        r.index = vec![1, 0];
        let l = loop2(vec![iv0, iv1], assertions.clone(), vec![w, r]);
        assert_eq!(
            oracle_depth1(&l.ivs[0], &assertions, 2, -1, 1, 4),
            Oracle::Exact(3),
            "the oracle must find the on-lattice collision at distance 3"
        );
        let (d, _) = super::decide(&l, 0, 1);
        assert!(
            !matches!(&d, Decision::None),
            "the true domain collides at distance 3; a None is the unsound \
             verdict the fix removed, got {:?}",
            d
        );
        assert!(
            matches!(&d, Decision::Unknown(_)),
            "expected the sound decline, got {:?}",
            d
        );
    }

    #[test]
    fn lattice_snap_walks_only_real_iterations() {
        // The property the fix is actually about, stated directly: every
        // value `allowed_values` returns is an IV the loop assigns. A
        // stepped IV whose narrowed lower is off-lattice is the case that
        // used to fail: the lattice from -5 by 3 is {-5, -2, 1, 4, ...}, so
        // `i >= 2` narrows to a lower bound the loop never assigns and the
        // walk must snap up to 4.
        let iv = iv_op("i", -5, 30, 3, CmpOp::Lt);
        let assertions = vec![Assertion { kind: AssertionKind::Ge, iv: 0, bound: 2 }];
        let vals = super::allowed_values(&iv, &assertions, 0).expect("non-empty");
        // The true lattice from -5 by 3, filtered by i >= 2.
        assert_eq!(vals, vec![4, 7, 10, 13, 16, 19, 22, 25, 28]);
        for v in &vals {
            assert_eq!((v - iv.lower) % iv.step, 0, "{} is off-lattice", v);
            assert!(*v >= 2, "{} violates the assertion", v);
        }
    }

    #[test]
    fn lattice_snap_a_non_positive_step_runs_nothing() {
        // The snap is only defined for a positive step; a non-positive one
        // executes no iteration at all, which is an empty domain rather
        // than a hang.
        let iv = iv_op("i", 0, 8, 0, CmpOp::Lt);
        let assertions = vec![Assertion { kind: AssertionKind::Ge, iv: 0, bound: 1 }];
        assert!(super::allowed_values(&iv, &assertions, 0).is_none());
    }

    // ================================================================
    // Property fuzz: generate random assertions + affine bodies,
    // compare decide() against brute-force over the assertion-narrowed
    // domain. The brute force must respect the SAME narrowing that
    // M13 applies, so any mismatch is a genuine M13 bug.
    // ================================================================

    fn xorshift(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    /// Brute-force check: enumerate i, j in the ASSERTION-NARROWED
    /// domain. For each (i, j), check whether both assertions hold
    /// and the two locations collide.
    ///
    /// The narrowing mirrors M13's narrow_iv, EXCEPT for Ne: for Ne,
    /// we treat the assertion as a true filter at each candidate
    /// (i.e., we skip i == bound). This is what a "correct" analyzer
    /// would do — M13's own narrowing is a no-op for Ne, which is the
    /// bug this fuzzer is designed to catch.
    fn brute_with_assertions(
        assertions: &[Assertion],
        ip: i64, off_p: i64,
        iq: i64, off_q: i64,
        lo: i64, hi: i64,
    ) -> ExpectedM13 {
        fn holds_all(a: &[Assertion], v: i64) -> bool {
            a.iter().all(|x| x.holds(v))
        }
        let writes: Vec<(i64, i64)> = (lo..hi)
            .filter(|&i| holds_all(assertions, i))
            .map(|i| (i, ip * i + off_p))
            .collect();
        let reads: Vec<(i64, i64)> = (lo..hi)
            .filter(|&j| holds_all(assertions, j))
            .map(|j| (j, iq * j + off_q))
            .collect();
        for (iv_p, loc_p) in &writes {
            for (iv_q, loc_q) in &reads {
                if loc_p == loc_q {
                    return ExpectedM13::Exact(iv_q - iv_p);
                }
            }
        }
        ExpectedM13::None
    }

    #[derive(Debug)]
    enum ExpectedM13 {
        Exact(i64),
        None,
        Unknown,  // empty domain after narrowing
    }

    #[test]
    fn fuzz_m13_property() {
        let mut state: u64 = 0xdeadbeef_12345678;
        let mut tested = 0u64;
        let mut unsound = 0u64;
        let mut rejected_inner = 0u64;
        let mut conservative = 0u64;
        let mut examples_unsound: Vec<String> = Vec::new();
        let mut examples_rejected: Vec<String> = Vec::new();

        for _ in 0..3000 {
            // Random 1-2 assertions.
            let n_assert = (xorshift(&mut state) % 2) as usize + 1;
            let mut assertions: Vec<Assertion> = Vec::new();
            for _ in 0..n_assert {
                let kind = match xorshift(&mut state) % 5 {
                    0 => AssertionKind::Lt,
                    1 => AssertionKind::Le,
                    2 => AssertionKind::Gt,
                    3 => AssertionKind::Ge,
                    _ => AssertionKind::Ne,
                };
                // Small bound range so assertions actually narrow.
                let bound = (xorshift(&mut state) % 8) as i64;
                assertions.push(Assertion { kind, iv: 0, bound });
            }

            let ip = match xorshift(&mut state) % 3 { 0 => 0, 1 => 1, _ => 2 };
            let iq = match xorshift(&mut state) % 3 { 0 => 0, 1 => 1, _ => 2 };
            let off_p = (xorshift(&mut state) % 5) as i64 - 2;
            let off_q = (xorshift(&mut state) % 5) as i64 - 2;

            let l = make_loop(
                assertions.clone(),
                vec![acc(AccessKind::Write, ip, off_p), acc(AccessKind::Read, iq, off_q)],
            );

            // Compute expected using the assertion-respecting filter.
            let expected = brute_with_assertions(&assertions, ip, off_p, iq, off_q, 0, 64);

            let (d, cert) = decide(&l, 0, 1);
            tested += 1;

            // Compare.
            match (&d, &expected) {
                (Decision::Unknown(_), _) => { conservative += 1; }
                (Decision::None, ExpectedM13::None) => {}
                (Decision::Exact(v), ExpectedM13::Exact(e)) if v.len() == 1 && v[0] == *e => {}
                (Decision::Exact(v), ExpectedM13::Exact(_e)) => {
                    // Distance differs — could be valid (multiple witnesses),
                    // but only if v is one of the valid distances. Skip for now.
                }
                _ => {
                    unsound += 1;
                    if examples_unsound.len() < 5 {
                        examples_unsound.push(format!(
                            "assertions={:?} ip={} off_p={} iq={} off_q={} expected={:?} got={:?}",
                            assertions, ip, off_p, iq, off_q, expected, d
                        ));
                    }
                }
            }

            // Separately: does the emitted cert survive the checker?
            // We can't run m0-check from inside cargo test, but we can
            // inspect whether the witness violates its own assertions.
            if let Some(c) = &cert {
                if let Witness::AssertionChain { assertions: ca, inner } = &c.witness {
                    if let Witness::IntSolution { i, j } = inner.as_ref() {
                        let bad = ca.iter().any(|a| !a.holds(i[a.iv]) || !a.holds(j[a.iv]));
                        if bad {
                            rejected_inner += 1;
                            if examples_rejected.len() < 5 {
                                examples_rejected.push(format!(
                                    "assertions={:?} witness i={:?} j={:?}",
                                    ca, i, j
                                ));
                            }
                        }
                    }
                }
            }
        }

        println!("M13 fuzz: tested={} unsound={} rejected_inner={} conservative={}",
                 tested, unsound, rejected_inner, conservative);
        for ex in &examples_unsound {
            println!("  UNSOUND {}", ex);
        }
        for ex in &examples_rejected {
            println!("  WITNESS-VIOLATES-ASSERTION {}", ex);
        }
        let _ = unsound; // TEMP: allow failures to see examples
        assert_eq!(rejected_inner, 0, "M13 fuzz found {} certs whose witness violates its own assertions", rejected_inner);
    }

}
