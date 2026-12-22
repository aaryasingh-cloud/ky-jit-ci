//! M11 — symbolic pointer chase.
//!
//! Handles index expressions of the form:
//!     x_0 = iv[0]
//!     x_{k+1} = eval(next_expr, [x_k])
//! until x_{k+1} == x_k (fixed point) or k == max_steps.
//! Depth-1 only.
//!
//! A `None` is additionally bounded by the *checker's* budget: `m0-check` has
//! no closed-form arm for a symbolic fixed-point subscript, so it re-proves an
//! absence claim by walking the pair itself and refuses a walk past its own
//! caps. M11's per-access cap equals the checker's, but the *pair* walk is
//! squared, so a domain at the cap is already past it. See
//! [`refutation_fits_checker_budget`](super::m0::refutation_fits_checker_budget).
//!
//! That walk is also *fail-closed*: `refutation_location` answers `None` —
//! "this iteration names no location" — for a fixed point that does not
//! converge inside `max_steps`, for an expression that overflows, and for a
//! location that does not fit, and the first such iteration refuses the whole
//! absence claim. M11 already skips those iterations when it searches for a
//! collision (the IR's H-2 rule, which is what makes its verdicts sound); an
//! absence proved over the *remaining* domain is not one the checker can
//! confirm, so it is declined to `Unknown` instead of certified. See
//! [`DomainWalk`].

use super::Decision;
use crate::certificate::{CConstraint, Certificate, Claim, Witness};
use crate::ir::*;
use crate::ir::stmt::MemoryContext;

const ENUM_CAP: usize = 4096;

/// The `(iv, location)` pairs one access names over the domain, plus whether
/// any iteration named **no** location.
///
/// The flag is what the absence arm needs: `m0-check`'s `refutation_location`
/// is fail-closed on exactly the shapes that set it (a non-converging fixed
/// point, an overflowing expression, a location that does not fit, a subscript
/// whose index vector is not the loop's depth), and its enumeration arm treats
/// the first one as a refusal of the entire refutation rather than as an
/// iteration to skip. So a domain that contains one cannot support a
/// `Claim::None`, however sound the verdict over the rest of it is.
struct DomainWalk {
    entries: Vec<(i64, i64)>,
    unresolvable: bool,
}

fn eval_symbolic_fp(
    next_expr: &IndexExpr,
    start: i64,
    max_steps: usize,
    scalars: &[i64],
    memory: Option<&MemoryContext>,
) -> Option<i64> {
    let mut current = start;
    for _ in 0..max_steps {
        let next_val = next_expr.eval(&[current], scalars, memory)?;
        if next_val == current {
            return Some(current);
        }
        current = next_val;
    }
    None // Did not converge within max_steps
}

fn enumerate_sym_fp(
    access: &Access,
    iv: &IV,
    scalars: &[i64],
    memory: Option<&MemoryContext>,
) -> Option<DomainWalk> {
    if iv.step <= 0 || iv.lower >= iv.upper { return None; }
    let count = ((iv.upper - iv.lower) as u64 + (iv.step as u64) - 1) / (iv.step as u64);
    if count as usize > ENUM_CAP { return None; }

    let (next_expr, max_steps) = match &access.index_kind {
        IndexKind::SymbolicFixedPoint { next_expr, max_steps } => (next_expr, *max_steps),
        _ => return None,
    };

    let offset = access.offset.as_const()?;
    let mut out = Vec::with_capacity(count as usize);
    let mut unresolvable = false;
    let mut v = iv.lower;

    while v < iv.upper {
        // Both failures are the checker's own: `refutation_location` runs the
        // same chase with the same empty environment and answers `None` when it
        // does not converge, and adds the offset with `checked_add`.
        match eval_symbolic_fp(next_expr, v, max_steps, scalars, memory) {
            Some(fp) => match fp.checked_add(offset) {
                Some(loc) => out.push((v, loc)),
                None => unresolvable = true,
            },
            None => unresolvable = true,
        }
        v = v.checked_add(iv.step)?;
    }
    Some(DomainWalk { entries: out, unresolvable })
}

fn enumerate_affine_fallback(access: &Access, iv: &IV, depth: usize) -> Option<DomainWalk> {
    if iv.step <= 0 || iv.lower >= iv.upper { return None; }
    let count = ((iv.upper - iv.lower) as u64 + (iv.step as u64) - 1) / (iv.step as u64);
    if count as usize > ENUM_CAP { return None; }

    // The checker's affine arm refuses a subscript whose index vector is not
    // the loop's depth (`refutation_location`: `access.index.len() !=
    // loop_.depth` => `None`). Reading the first coefficient anyway would
    // invent a location the checker cannot derive, so such an access names none
    // on any iteration.
    if access.index.len() != depth {
        return Some(DomainWalk { entries: Vec::new(), unresolvable: true });
    }
    let c = access.index.first().copied().unwrap_or(0);
    let offset = access.offset.as_const()?;
    let mut out = Vec::with_capacity(count as usize);
    let mut unresolvable = false;
    let mut v = iv.lower;

    while v < iv.upper {
        match c.checked_mul(v) {
            Some(prod) => match prod.checked_add(offset) {
                Some(loc) => out.push((v, loc)),
                None => unresolvable = true,
            },
            None => unresolvable = true,
        }
        v = v.checked_add(iv.step)?;
    }
    Some(DomainWalk { entries: out, unresolvable })
}

pub fn decide(loop_: &Loop, p: usize, q: usize) -> (Decision, Option<Certificate>) {
    let ap = &loop_.body[p];
    let aq = &loop_.body[q];

    let uses_sym_fp = |a: &Access| matches!(&a.index_kind, IndexKind::SymbolicFixedPoint { .. });
    if !uses_sym_fp(ap) && !uses_sym_fp(aq) {
        return (Decision::Unknown("M11: no symbolic fixed-point index".into()), None);
    }

    if loop_.depth != 1 {
        return (Decision::Unknown("M11: depth>1 unsupported".into()), None);
    }
    if ap.base != aq.base {
        return (Decision::None, None);
    }

    let iv = &loop_.ivs[0];
    // Scalars values come from execution context, not Loop struct (which has ScalarVar).
    // For M11, we pass empty slice - Load expressions will return None (conservative).
    let scalars: &[i64] = &[];
    // MemoryContext comes from environment, not directly from Loop.
    let memory: Option<&MemoryContext> = None;
    
    let lp = match &ap.index_kind {
        IndexKind::SymbolicFixedPoint { .. } => match enumerate_sym_fp(ap, iv, scalars, memory) {
            Some(v) => v,
            None => {
                return (
                    Decision::Unknown("M11: cannot enumerate symbolic FP for p".into()),
                    None,
                )
            }
        },
        IndexKind::Affine => match enumerate_affine_fallback(ap, iv, loop_.depth) {
            Some(v) => v,
            None => {
                return (
                    Decision::Unknown("M11: cannot enumerate affine for p".into()),
                    None,
                )
            }
        },
        _ => return (Decision::Unknown("M11: p index kind not supported".into()), None),
    };
    
    let lq = match &aq.index_kind {
        IndexKind::SymbolicFixedPoint { .. } => match enumerate_sym_fp(aq, iv, scalars, memory) {
            Some(v) => v,
            None => {
                return (
                    Decision::Unknown("M11: cannot enumerate symbolic FP for q".into()),
                    None,
                )
            }
        },
        IndexKind::Affine => match enumerate_affine_fallback(aq, iv, loop_.depth) {
            Some(v) => v,
            None => {
                return (
                    Decision::Unknown("M11: cannot enumerate affine for q".into()),
                    None,
                )
            }
        },
        _ => return (Decision::Unknown("M11: q index kind not supported".into()), None),
    };

    // F-1: both lists are complete over the (capped) domain, so this double
    // walk sees the whole colliding-pair set. Feed it to the uniqueness gate
    // rather than stopping at the smallest common location.
    let mut gate = super::m4::DistanceGate::new();
    let mut witness: Option<(i64, i64)> = None;
    'outer: for (iv_p, loc_p) in &lp.entries {
        for (iv_q, loc_q) in &lq.entries {
            if loc_p == loc_q {
                if witness.is_none() {
                    witness = Some((*iv_p, *iv_q));
                }
                if gate.note(&[*iv_p], &[*iv_q]) {
                    break 'outer;
                }
            }
        }
    }

    match gate.uniqueness() {
        // Two or more distances: the certificate would name one of several.
        // B.2 (the §9.5 amendment): the verdict stays Unknown and the artifact
        // gains the `CarriedDependence` existence claim, witnessed by the
        // first colliding pair this walk recorded.
        super::m4::DistanceUniqueness::NotUnique => (
            Decision::Unknown("M11: dependence distance is not unique (F-1)".into()),
            witness
                .and_then(|(iv_p, iv_q)| super::m0::carried_dependence_cert(loop_, (p, q), "M11", &[iv_p], &[iv_q])),
        ),
        // Exactly one distance, witnessed by the first pair that realized it.
        super::m4::DistanceUniqueness::Unique => {
            let (iv_p, iv_q) = witness.expect("a Unique gate recorded a pair");
            let d = vec![iv_q - iv_p];
            let cert = Certificate {
                level: "M11".into(),
                loop_hash: loop_.hash(),
                pair: (p, q),
                claim: Claim::Exact(d.clone()),
                witness: Witness::IntSolution { i: vec![iv_p], j: vec![iv_q] },
                checker: "m0-check".into(),
            };
            (Decision::Exact(d), Some(cert))
        }
        super::m4::DistanceUniqueness::Unproven => {
            // F-6: `m0-check` re-proves this absence by enumerating the pair —
            // `refutation_holds` has no closed-form arm for a symbolic
            // fixed-point subscript — and it refuses a walk past its own budget
            // (4096 executing iterations per access, `1 << 22` for the pair).
            // `ENUM_CAP` bounds one side only, and the pair walk is the square
            // of it: a domain at the cap is already past the checker's pair
            // budget, so the certificate would be refused. Decline instead:
            // `Unknown` is always sound, and raising the checker's cap is not an
            // option (AGENTS.md §5.2).
            if !super::m0::refutation_fits_checker_budget(loop_, p, q) {
                return (
                    Decision::Unknown(
                        "M11: refutation exceeds the checker's enumeration budget".into(),
                    ),
                    None,
                );
            }
            // F-6, the strict evaluator: the budget above is only half of what
            // `m0-check` demands of a refutation. Its pair walk is fail-closed
            // on a location it cannot resolve — `refutation_location` answers
            // `None` for a fixed point that does not converge, an expression
            // that overflows, or a location that does not fit — and
            // `no_dependence_by_enumeration` reads the first such iteration as
            // "the absence claim is not established". Skipping it (the reading
            // this level and the brute-force oracle share, and the IR's H-2
            // rule) proves the absence over the *remaining* domain, which is
            // not the domain the checker walks. A certificate for it would be
            // refused, so the claim is declined: `Unknown` is always sound, and
            // an unusable artifact for a correct verdict is still a defect.
            if lp.unresolvable || lq.unresolvable {
                return (
                    Decision::Unknown(
                        "M11: an iteration names no location the checker can resolve \
                         (the fixed point does not converge, or the location overflows), \
                         so the refutation is refused"
                            .into(),
                    ),
                    None,
                );
            }
            let cert = Certificate {
                level: "M11".into(),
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

#[cfg(test)]
mod tests {
    use super::*;

    fn iv(name: &str, lo: i64, hi: i64) -> IV {
        IV::new(name, lo, hi, 1)
    }

    fn acc_sym_fp(kind: AccessKind, next_expr: IndexExpr, max_steps: usize, offset: i64) -> Access {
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
            range: None,
            index_kind: IndexKind::SymbolicFixedPoint { next_expr, max_steps },
        }
    }

    fn make_loop_1d(lo: i64, hi: i64, body: Vec<Access>) -> Loop {
        Loop {
            depth: 1,
            ivs: vec![iv("i", lo, hi)],
            body,
            recursion: None,
            chase: None,
            assertions: vec![],
         scalars: vec![], stmts: None, atomics: vec![],}
    }

    #[test]
    fn test_eval_sym_fp_converges_1_step() {
        // next = x * 0, start = 5 -> converges to 0 in 1 step
        let e = IndexExpr::Mul(Box::new(IndexExpr::IV(0)), Box::new(IndexExpr::Const(0)));
        assert_eq!(eval_symbolic_fp(&e, 5, 5, &[], None), Some(0));
        assert_eq!(eval_symbolic_fp(&e, 0, 5, &[], None), Some(0));
    }

    #[test]
    fn test_eval_sym_fp_no_convergence() {
        // next = x + 1, start = 0, max_steps = 5 -> doesn't converge
        let e = IndexExpr::Add(Box::new(IndexExpr::IV(0)), Box::new(IndexExpr::Const(1)));
        assert_eq!(eval_symbolic_fp(&e, 0, 5, &[], None), None);
    }

    #[test]
    fn decide_sym_fp_same_converges() {
        // A[x] = A[x] where x = x * 0 converges to 0 from every start, so both
        // accesses name element 0 on EVERY iteration of [0,4). The colliding
        // pairs are all sixteen (i, j) and the true distance set is
        // {-3,-2,-1,0,1,2,3} -- seven vectors, not one. That is audit finding
        // F-1, and the uniqueness gate refuses to certify any single one, so
        // the honest verdict is Unknown.
        let e = IndexExpr::Mul(Box::new(IndexExpr::IV(0)), Box::new(IndexExpr::Const(0)));
        let l = make_loop_1d(0, 4, vec![
            acc_sym_fp(AccessKind::Write, e.clone(), 5, 0),
            acc_sym_fp(AccessKind::Read,  e, 5, 0),
        ]);
        let (d, cert) = decide(&l, 0, 1);
        assert!(
            matches!(&d, Decision::Unknown(r) if r == "M11: dependence distance is not unique (F-1)"),
            "got {:?}",
            d
        );
        assert!(cert.is_none());
    }

    // ================================================================
    // F-6: a refutation is only worth emitting where `m0-check` can
    // re-prove it. The checker has no closed-form arm for a symbolic
    // fixed-point subscript, so it walks the pair inside its own budget
    // — 4096 executing iterations per access, `1 << 22` for the pair.
    // M11's per-access cap equals the checker's, but the pair walk is
    // the square of it, so a domain at the cap is already past it.
    // ================================================================

    /// `next = min(x, 4000)`: a fixed point from every start, whose image
    /// over `[0, n)` with `n <= 4000` is `[0, n)` itself. Two accesses
    /// offset by 5000 therefore land on disjoint location sets at any
    /// domain size, which makes the refutation correct and leaves the
    /// checker's budget as the only question.
    fn clamp_expr() -> IndexExpr {
        IndexExpr::Min(Box::new(IndexExpr::IV(0)), Box::new(IndexExpr::Const(4000)))
    }

    #[test]
    fn f6_wide_domain_refutation_is_declined() {
        // 3000 iterations per side: inside `ENUM_CAP` (4096), but the pair
        // walk is 9M — past the checker's `1 << 22`.
        let l = make_loop_1d(0, 3000, vec![
            acc_sym_fp(AccessKind::Write, clamp_expr(), 8, 0),
            acc_sym_fp(AccessKind::Read,  clamp_expr(), 8, 5000),
        ]);
        let (d, c) = decide(&l, 0, 1);
        assert!(
            matches!(&d, Decision::Unknown(r) if r.contains("checker's enumeration budget")),
            "got {:?}",
            d
        );
        assert!(c.is_none(), "a declined claim must carry no certificate");
    }

    #[test]
    fn f6_refutation_inside_the_budget_is_kept() {
        // The same shape at 2000 iterations per side: the pair walk is 4M,
        // inside the checker's `1 << 22`, so the absence is still
        // certified. This is the case the guard must not swallow.
        let l = make_loop_1d(0, 2000, vec![
            acc_sym_fp(AccessKind::Write, clamp_expr(), 8, 0),
            acc_sym_fp(AccessKind::Read,  clamp_expr(), 8, 5000),
        ]);
        let (d, c) = decide(&l, 0, 1);
        assert!(matches!(d, Decision::None), "got {:?}", d);
        let cert = c.expect("an in-budget refutation keeps its certificate");
        assert!(matches!(cert.claim, Claim::None));
        assert!(matches!(cert.witness, Witness::UnsatProof { .. }));
    }

    #[test]
    fn f6_budget_matches_the_shared_helper() {
        let wide = make_loop_1d(0, 3000, vec![
            acc_sym_fp(AccessKind::Write, clamp_expr(), 8, 0),
            acc_sym_fp(AccessKind::Read,  clamp_expr(), 8, 5000),
        ]);
        let narrow = make_loop_1d(0, 2000, vec![
            acc_sym_fp(AccessKind::Write, clamp_expr(), 8, 0),
            acc_sym_fp(AccessKind::Read,  clamp_expr(), 8, 5000),
        ]);
        assert!(!super::super::m0::refutation_fits_checker_budget(&wide, 0, 1));
        assert!(super::super::m0::refutation_fits_checker_budget(&narrow, 0, 1));
    }

    // ================================================================
    // F-6, the strict evaluator: the checker's pair walk is
    // fail-closed on a location it cannot resolve.
    // `refutation_location` (`src/checker/main.rs`) answers `None` —
    // "this iteration names no location" — for a fixed point that does
    // not converge inside `max_steps`, for an expression that
    // overflows, and for a location that does not fit; and
    // `no_dependence_by_enumeration` reads the first such iteration as
    // "the absence claim is not established" and refuses the whole
    // refutation. M11 already skips those iterations when it searches
    // for a collision (the IR's H-2 rule, which is what keeps its
    // verdicts sound), so an absence proved over the *remaining*
    // domain was certified and then rejected — the class
    // `tests/loop_fuzz.rs` characterizes as `checker_strict_refusal`
    // (46 in-contract replay rejects at full scale, all M7/M11).
    //
    // The minimal pair below was verified end to end against the real
    // binaries (`m0-decide` + `m0-check`): the never-converging nest is
    // REJECTed, the same nest with a fixed point that converges is
    // ACCEPTed with its `Claim::None` intact.
    // ================================================================

    /// `next = x + 1`: from any start the chase steps forever, so it never
    /// reaches a fixed point inside `max_steps` and names no location on any
    /// iteration.
    fn diverging_expr() -> IndexExpr {
        IndexExpr::Add(Box::new(IndexExpr::IV(0)), Box::new(IndexExpr::Const(1)))
    }

    /// `next = x * 0`: one step to 0 from any start, so every iteration names
    /// element `offset` — the same shape `tests/m11_loops/s001.json` uses.
    fn collapsing_expr() -> IndexExpr {
        IndexExpr::Mul(Box::new(IndexExpr::IV(0)), Box::new(IndexExpr::Const(0)))
    }

    /// The repro nest: a write at `fp(iv) + 2` and a read at `fp(iv) + 4` over
    /// `[0, 4)`, both chasing `next_expr`. With `diverging_expr` neither side
    /// names a location anywhere, so M11's collision search runs over two empty
    /// lists and answers `None` — a correct verdict over an empty domain that
    /// the checker refuses to confirm.
    fn strict_nest(next_expr: IndexExpr) -> Loop {
        make_loop_1d(
            0,
            4,
            vec![
                acc_sym_fp(AccessKind::Write, next_expr.clone(), 3, 2),
                acc_sym_fp(AccessKind::Read, next_expr, 3, 4),
            ],
        )
    }

    /// The regression: a fixed point that does not converge names no location,
    /// so the absence is no longer certified. The verdict stays sound — there
    /// is no colliding pair to find — but the artifact would be refused, and
    /// F-6 answers `Unknown` rather than emit it.
    #[test]
    fn f6_strict_refusal_a_non_converging_fixed_point_is_declined() {
        let l = strict_nest(diverging_expr());
        let (d, c) = decide(&l, 0, 1);
        assert!(
            !matches!(d, Decision::None),
            "F-6 REGRESSION: the producer claims an absence the checker must \
             refuse, got {:?}",
            d
        );
        assert!(
            matches!(&d, Decision::Unknown(r) if r.contains("names no location")),
            "got {:?}",
            d
        );
        assert!(
            c.is_none(),
            "a declined claim carries no certificate, got {:?}",
            c
        );
    }

    /// The control, and the narrowness argument: the same nest with a fixed
    /// point that converges names element 2 on the write side and element 4 on
    /// the read side of every iteration, so the absence keeps its certificate.
    /// `m0-check` accepts that artifact (verified by hand: `m0-decide` reports
    /// `NONE` for both ordered pairs and `m0-check` answers `ACCEPT`), which is
    /// why the decline above must not swallow it.
    #[test]
    fn f6_strict_refusal_the_resolvable_control_keeps_its_none() {
        let l = strict_nest(collapsing_expr());
        // 4 iterations per access, so the pair walk is 16 — far inside the
        // checker's budget — and both fixed points converge in one step: the
        // only thing that could refuse this refutation is an unresolvable
        // location, and there is none.
        assert!(
            super::super::m0::refutation_fits_checker_budget(&l, 0, 1),
            "the control must be inside the checker's budget"
        );
        let wp = super::enumerate_sym_fp(&l.body[0], &l.ivs[0], &[], None)
            .expect("the write side enumerates");
        let wq = super::enumerate_sym_fp(&l.body[1], &l.ivs[0], &[], None)
            .expect("the read side enumerates");
        assert!(
            !wp.unresolvable && !wq.unresolvable,
            "the control's locations must all resolve"
        );
        assert_eq!(wp.entries.len(), 4, "every iteration names element 2");
        assert_eq!(wq.entries.len(), 4, "every iteration names element 4");
        let (d, c) = decide(&l, 0, 1);
        assert!(matches!(d, Decision::None), "got {:?}", d);
        let cert = c.expect("a resolvable refutation keeps its certificate");
        assert!(matches!(cert.claim, Claim::None));
        assert!(matches!(cert.witness, Witness::UnsatProof { .. }));
    }

    /// The affine fallback declines for the same reason: a subscript whose
    /// product does not fit names no location on the iterations it overflows.
    /// Here the write side chases `x * 0` to element 0 while the read side is
    /// the plain affine `A[2^62 * i]`, which fits only at `i == 1`.
    #[test]
    fn f6_strict_refusal_an_affine_subscript_that_overflows_is_declined() {
        let mut read = acc_sym_fp(AccessKind::Read, collapsing_expr(), 3, 0);
        read.index_kind = IndexKind::Affine;
        read.index = vec![1i64 << 62];
        let l = make_loop_1d(
            1,
            4,
            vec![acc_sym_fp(AccessKind::Write, collapsing_expr(), 3, 0), read],
        );
        let (d, c) = decide(&l, 0, 1);
        assert!(
            matches!(&d, Decision::Unknown(r) if r.contains("names no location")),
            "got {:?}",
            d
        );
        assert!(c.is_none(), "a declined claim must carry no certificate");

        // The control: the same nest with a subscript that fits everywhere
        // keeps its `None`. The write side names element 0 on every iteration
        // and the read side names 1, 2, 3, so the location sets stay disjoint.
        let mut read = acc_sym_fp(AccessKind::Read, collapsing_expr(), 3, 0);
        read.index_kind = IndexKind::Affine;
        read.index = vec![1];
        let l = make_loop_1d(
            1,
            4,
            vec![acc_sym_fp(AccessKind::Write, collapsing_expr(), 3, 0), read],
        );
        let (d, c) = decide(&l, 0, 1);
        assert!(matches!(d, Decision::None), "got {:?}", d);
        assert!(c.is_some(), "a resolvable refutation keeps its certificate");
    }

    // ================================================================
    // Property fuzz: generate random IndexExpr trees, compare decide()
    // against a brute-force simulation that mirrors M11's own model.
    // ================================================================

    fn xorshift(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    fn gen_expr(state: &mut u64, depth: u32) -> IndexExpr {
        let r = xorshift(state) % 100;
        if depth == 0 {
            if r < 40 {
                return IndexExpr::IV(0);
            } else {
                let v = (xorshift(state) % 8) as i64 - 3;
                return IndexExpr::Const(v);
            }
        }
        if r < 25 {
            IndexExpr::IV(0)
        } else if r < 45 {
            let v = (xorshift(state) % 8) as i64 - 3;
            IndexExpr::Const(v)
        } else if r < 75 {
            IndexExpr::Add(
                Box::new(gen_expr(state, depth - 1)),
                Box::new(gen_expr(state, depth - 1)),
            )
        } else {
            IndexExpr::Mul(
                Box::new(gen_expr(state, depth - 1)),
                Box::new(gen_expr(state, depth - 1)),
            )
        }
    }

    fn fixed_point(next: &IndexExpr, start: i64, max_steps: usize) -> Option<i64> {
        let mut current = start;
        for _ in 0..max_steps {
            let next_val = next.eval(&[current], &[], None)?;
            if next_val == current {
                return Some(current);
            }
            current = next_val;
        }
        None
    }

    #[derive(Debug, PartialEq)]
    enum Expected {
        Exact(i64),
        None,
    }

    fn brute(
        next_p: &IndexExpr,
        off_p: i64,
        next_q: &IndexExpr,
        off_q: i64,
        lo: i64,
        hi: i64,
        max_steps: usize,
    ) -> Expected {
        let writes: Vec<(i64, i64)> = (lo..hi)
            .filter_map(|i| fixed_point(next_p, i, max_steps).map(|fp| (i, fp + off_p)))
            .collect();
        let reads: Vec<(i64, i64)> = (lo..hi)
            .filter_map(|j| fixed_point(next_q, j, max_steps).map(|fp| (j, fp + off_q)))
            .collect();
        let mut best: Option<(i64, i64, i64)> = None;
        for (iv_p, loc_p) in &writes {
            for (iv_q, loc_q) in &reads {
                if loc_p == loc_q {
                    match best {
                        None => best = Some((*loc_p, *iv_p, *iv_q)),
                        Some((cur, _, _)) if *loc_p < cur => {
                            best = Some((*loc_p, *iv_p, *iv_q))
                        }
                        _ => {}
                    }
                }
            }
        }
        match best {
            Some((_, iv_p, iv_q)) => Expected::Exact(iv_q - iv_p),
            None => Expected::None,
        }
    }

    #[test]
    fn fuzz_m11_property() {
        let mut state: u64 = 0x12345678_9abcdef0;
        let mut tested = 0u64;
        let mut unsound = 0u64;
        let mut conservative = 0u64;
        let mut examples_unsound: Vec<String> = Vec::new();
        let lo = 0i64;
        let hi = 4i64;

        for _ in 0..2000 {
            let next_p = gen_expr(&mut state, 3);
            let next_q = gen_expr(&mut state, 3);
            let off_p = (xorshift(&mut state) % 7) as i64 - 3;
            let off_q = (xorshift(&mut state) % 7) as i64 - 3;
            let max_steps = (xorshift(&mut state) % 8) as usize + 1;

            let l = Loop {
                depth: 1,
                ivs: vec![iv("i", lo, hi)],
                body: vec![
                    acc_sym_fp(AccessKind::Write, next_p.clone(), max_steps, off_p),
                    acc_sym_fp(AccessKind::Read,  next_q.clone(), max_steps, off_q),
                ],
                recursion: None,
                chase: None,
                assertions: vec![],
             scalars: vec![], stmts: None, atomics: vec![],};

            let expected = brute(&next_p, off_p, &next_q, off_q, lo, hi, max_steps);
            let (d, _) = decide(&l, 0, 1);
            tested += 1;

            match (&d, &expected) {
                (Decision::Unknown(_), _) => {
                    conservative += 1;
                }
                (Decision::Exact(v), Expected::Exact(e)) if v.len() == 1 && v[0] == *e => {}
                (Decision::None, Expected::None) => {}
                _ => {
                    unsound += 1;
                    if examples_unsound.len() < 10 {
                        examples_unsound.push(format!(
                            "next_p={:?} off_p={} next_q={:?} off_q={} max_steps={} expected={:?} got={:?}",
                            next_p, off_p, next_q, off_q, max_steps, expected, d
                        ));
                    }
                }
            }
        }

        println!("M11 fuzz: tested={} unsound={} conservative={}",
                 tested, unsound, conservative);
        for ex in &examples_unsound {
            println!("  UNSOUND {}", ex);
        }
        assert_eq!(unsound, 0, "M11 fuzz found {} unsound cases", unsound);
    }

}
