//! M8 — linear recurrences.
//!
//! Handles index expressions of the form
//!     A[x[iv[0]]]    with    x[k] = Σ coeffs[j] * x[k-1-j]
//! seeded by `initial`. Depth-1 only.
//!
//! Decision procedure:
//!   1. Both accesses have `IndexKind::Recurrence(_)`.
//!   2. If they share the same `RecurrenceId`, enumerate the sequence
//!      over the IV range, build value→iv map, find cross-IV collision.
//!   3. If mixed (one recurrence, one affine), find intersection of
//!      recurrence with affine function.
//!   4. For large ranges, use matrix exponentiation + interval sampling
//!      to find intersections without full enumeration.
//!   5. Return Exact if a common location exists, None otherwise.

use super::Decision;
use crate::certificate::{CConstraint, Certificate, Claim, Witness};
use crate::ir::*;

/// Maximum range size before switching to interval sampling.
const BSGS_THRESHOLD: usize = 1024;

/// Companion matrix for a linear recurrence.
/// For recurrence x[k] = c₁*x[k-1] + c₂*x[k-2] + ... + c_d*x[k-d],
/// the companion matrix M is d×d:
/// [c₁  c₂  ...  c_d]
/// [1   0   ...  0  ]
/// [0   1   ...  0  ]
/// [...          ...]
/// [0   0   ...  1  0]
/// State vector: [x[k], x[k-1], ..., x[k-d+1]]^T
#[derive(Debug, Clone)]
struct CompanionMatrix {
    mat: Vec<Vec<i64>>,
    order: usize,
}

impl CompanionMatrix {
    /// Build companion matrix from coefficients c[0..d-1] where
    /// x[k] = c[0]*x[k-1] + c[1]*x[k-2] + ... + c[d-1]*x[k-d]
    fn new(coeffs: &[i64]) -> Self {
        let d = coeffs.len();
        let mut mat = vec![vec![0i64; d]; d];
        for j in 0..d {
            mat[0][j] = coeffs[j];
        }
        for i in 1..d {
            mat[i][i - 1] = 1;
        }
        CompanionMatrix { mat, order: d }
    }

    /// Matrix multiplication (d×d) × (d×d) with overflow checking.
    fn mul(&self, other: &CompanionMatrix) -> Option<CompanionMatrix> {
        let d = self.order;
        let mut res = vec![vec![0i64; d]; d];
        for i in 0..d {
            for j in 0..d {
                let mut sum: i64 = 0;
                for k in 0..d {
                    let a = self.mat[i][k];
                    let b = other.mat[k][j];
                    sum = sum.checked_add(a.checked_mul(b)?)?;
                }
                res[i][j] = sum;
            }
        }
        Some(CompanionMatrix { mat: res, order: d })
    }

    /// Matrix-vector multiplication: mat * vec.
    fn mul_vec(&self, vec: &[i64]) -> Option<Vec<i64>> {
        let d = self.order;
        if vec.len() != d {
            return None;
        }
        let mut res = vec![0i64; d];
        for i in 0..d {
            let mut sum: i64 = 0;
            for j in 0..d {
                sum = sum.checked_add(self.mat[i][j].checked_mul(vec[j])?)?;
            }
            res[i] = sum;
        }
        Some(res)
    }

    /// Fast matrix exponentiation: M^exp.
    fn pow(&self, mut exp: u64) -> Option<CompanionMatrix> {
        let d = self.order;
        let mut result = CompanionMatrix::identity(d);
        let mut base = self.clone();

        while exp > 0 {
            if exp & 1 == 1 {
                result = result.mul(&base)?;
            }
            exp >>= 1;
            if exp > 0 {
                base = base.mul(&base)?;
            }
        }
        Some(result)
    }

    /// Identity matrix of size d×d.
    fn identity(d: usize) -> Self {
        let mut mat = vec![vec![0i64; d]; d];
        for i in 0..d {
            mat[i][i] = 1;
        }
        CompanionMatrix { mat, order: d }
    }
}

/// Recurrence sequence with fast evaluation via matrix exponentiation.
#[derive(Debug, Clone)]
struct FastRecurrence {
    /// Companion matrix for the recurrence.
    companion: CompanionMatrix,
    /// Initial state vector [x[d-1], x[d-2], ..., x[0]]^T.
    init_state: Vec<i64>,
    /// Order of the recurrence.
    order: usize,
}

impl FastRecurrence {
    /// Create from RecurrenceId.
    fn new(rec: &RecurrenceId) -> Option<Self> {
        let d = rec.coeffs.len();
        if rec.initial.len() != d || d == 0 {
            return None;
        }
        let companion = CompanionMatrix::new(&rec.coeffs);
        // State vector is [x[d-1], x[d-2], ..., x[0]]
        let init_state = rec.initial.iter().rev().copied().collect();
        Some(FastRecurrence {
            companion,
            init_state,
            order: d,
        })
    }

    /// Evaluate recurrence at index k using matrix exponentiation.
    /// Returns the value x[k].
    fn eval(&self, k: usize) -> Option<i64> {
        let d = self.order;
        if k < d {
            return Some(self.init_state[d - 1 - k]);
        }
        // Compute M^(k - d + 1) * init_state
        let power = k - d + 1;
        let mat_pow = self.companion.pow(power as u64)?;
        let state = mat_pow.mul_vec(&self.init_state)?;
        Some(state[0])
    }
}

/// Find intersection of two recurrences with offsets: rec_p[k1] + off_p == rec_q[k2] + off_q
fn find_intersection_offset(
    rec_p: &FastRecurrence,
    off_p: i64,
    rec_q: &FastRecurrence,
    off_q: i64,
    n: usize,
) -> Option<(usize, usize)> {
    find_intersections_offset(rec_p, off_p, rec_q, off_q, n, |_, _| true)
}

/// Every `(k1, k2)` with `rec_p[k1] + off_p == rec_q[k2] + off_q`, reported to
/// `on_pair` (which returns `true` to stop), plus the first one.
///
/// F-1: the uniqueness gate needs the whole colliding-pair set, and the
/// existing BSGS search only ever returns the first pair it happens to verify.
/// The enumeration below is complete and bounded by the module's own
/// `BSGS_THRESHOLD`, so it adds no new cap; beyond that threshold the answer
/// stays `Unknown` rather than guessing.
fn find_intersections_offset(
    rec_p: &FastRecurrence,
    off_p: i64,
    rec_q: &FastRecurrence,
    off_q: i64,
    n: usize,
    mut on_pair: impl FnMut(usize, usize) -> bool,
) -> Option<(usize, usize)> {
    if n == 0 || n > BSGS_THRESHOLD {
        return None;
    }
    let mut first: Option<(usize, usize)> = None;
    for k1 in 0..n {
        let v1 = match rec_p.eval(k1) {
            Some(v) => v,
            None => continue,
        };
        let target = match v1.checked_add(off_p) {
            Some(v) => v,
            None => continue,
        };
        for k2 in 0..n {
            let v2 = match rec_q.eval(k2) {
                Some(v) => v,
                None => continue,
            };
            if v2.checked_add(off_q) == Some(target) {
                if first.is_none() {
                    first = Some((k1, k2));
                }
                if on_pair(k1, k2) {
                    return first;
                }
            }
        }
    }
    first
}

/// Every `(k_rec, k_aff)` with `rec(k_rec) + off_rec == c_aff*(iv_lower +
/// k_aff*iv_step) + off_aff`, reported to `on_pair` (which returns `true` to
/// stop), plus the first.
///
/// GAP-3 producer half: the recurrence-vs-affine arms used to search only
/// SAME-step collisions (`k_rec == k_aff`), which misses cross-iteration
/// collisions and certifies an unsound `None` — one the checker's full-pair
/// re-derivation then rejects. This enumerates the whole pair (bounded by the
/// module's own `BSGS_THRESHOLD`), matching the recurrence-vs-recurrence arm
/// and the checker, so a `None` is emitted only when no pair collides at any
/// step. `k_rec` is the recurrence's step index; `k_aff` is the affine side's.
fn find_recurrence_affine_pairs(
    rec: &FastRecurrence,
    off_rec: i64,
    c_aff: i64,
    off_aff: i64,
    iv_lower: i64,
    iv_step: i64,
    n: usize,
    mut on_pair: impl FnMut(usize, usize) -> bool,
) -> Option<(usize, usize)> {
    if n == 0 || n > BSGS_THRESHOLD {
        return None;
    }
    let mut first: Option<(usize, usize)> = None;
    for k_rec in 0..n {
        let v = match rec.eval(k_rec) {
            Some(v) => v,
            None => continue,
        };
        let loc_rec = match v.checked_add(off_rec) {
            Some(v) => v,
            None => continue,
        };
        for k_aff in 0..n {
            // The affine side's location at step `k_aff`: c*(iv_lower + k*step) + off.
            let step_part = match (k_aff as i128).checked_mul(iv_step as i128) {
                Some(v) => v,
                None => continue,
            };
            let iv_aff = match (iv_lower as i128).checked_add(step_part) {
                Some(v) => v,
                None => continue,
            };
            let loc_aff = match (c_aff as i128)
                .checked_mul(iv_aff)
                .and_then(|v| v.checked_add(off_aff as i128))
            {
                Some(v) => v,
                None => continue,
            };
            if (loc_rec as i128) == loc_aff {
                if first.is_none() {
                    first = Some((k_rec, k_aff));
                }
                if on_pair(k_rec, k_aff) {
                    return first;
                }
            }
        }
    }
    first
}

/// Turn a filled uniqueness gate into M8's verdict.
///
/// `first` is the first colliding `(k_p, k_q)` step pair the enumerator saw, in
/// step space; the IVs are reconstructed from it exactly as the old first
/// witness path did, so a `Unique` verdict carries the same certificate shape
/// the checker already re-derives.
fn emit_m8(
    loop_: &Loop,
    p: usize,
    q: usize,
    iv_lower: i64,
    iv_step: i64,
    n: usize,
    gate: &super::m4::DistanceGate,
    first: Option<(usize, usize)>,
) -> (Decision, Option<Certificate>) {
    match gate.uniqueness() {
        // Two or more distances: the certificate would name one of several.
        // B.2 (the §9.5 amendment): the verdict stays Unknown and the artifact
        // gains the `CarriedDependence` existence claim. The witness is the
        // first colliding step pair, mapped back to IV coordinates exactly as
        // the `Unique` arm below maps it — the checker re-derives the pair
        // against the loop file, so the claim is as sound as that mapping.
        super::m4::DistanceUniqueness::NotUnique => {
            let cert = first.and_then(|(kp, kq)| {
                let iv_p = iv_lower + kp as i64 * iv_step;
                let iv_q = iv_lower + kq as i64 * iv_step;
                super::m0::carried_dependence_cert(loop_, (p, q), "M8", &[iv_p], &[iv_q])
            });
            (
                Decision::Unknown("M8: dependence distance is not unique (F-1)".into()),
                cert,
            )
        }
        // Exactly one distance, witnessed by the first pair that realized it.
        super::m4::DistanceUniqueness::Unique => {
            let (kp, kq) = first.expect("a Unique gate recorded a pair");
            let iv_p = iv_lower + kp as i64 * iv_step;
            let iv_q = iv_lower + kq as i64 * iv_step;
            let d = vec![iv_q - iv_p];
            let cert = Certificate {
                level: "M8".into(),
                loop_hash: loop_.hash(),
                pair: (p, q),
                claim: Claim::Exact(d.clone()),
                witness: Witness::IntSolution { i: vec![iv_p], j: vec![iv_q] },
                checker: "m0-check".into(),
            };
            (Decision::Exact(d), Some(cert))
        }
        // No collision. When the domain was inside the module's own threshold
        // the walk was exhaustive, so the absence is proved and keeps its
        // UnsatProof; past it the walk never ran and M8 abstains.
        super::m4::DistanceUniqueness::Unproven => {
            if n == 0 || n > BSGS_THRESHOLD {
                return (
                    Decision::Unknown("M8: domain beyond the bounded enumeration".into()),
                    None,
                );
            }
            let cert = Certificate {
                level: "M8".into(),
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

    let uses_rec = |a: &Access| matches!(&a.index_kind, IndexKind::Recurrence(_));
    if !uses_rec(ap) && !uses_rec(aq) {
        return (Decision::Unknown("M8: no recurrence index".into()), None);
    }

    if loop_.depth != 1 {
        return (Decision::Unknown("M8: depth>1 unsupported".into()), None);
    }
    if ap.base != aq.base {
        return (Decision::None, None);
    }

    let iv = &loop_.ivs[0];
    let iv_lower = iv.lower;
    let iv_upper = iv.upper;
    let iv_step = iv.step;

    if iv_step <= 0 || iv_lower >= iv_upper {
        return (Decision::None, None);
    }
    let count = ((iv_upper - iv_lower) as u64 + (iv_step as u64) - 1) / (iv_step as u64);
    let n = count as usize;

    let is_rec_p = matches!(&ap.index_kind, IndexKind::Recurrence(_));
    let is_rec_q = matches!(&aq.index_kind, IndexKind::Recurrence(_));

    if is_rec_p && is_rec_q {
        let rec_p = match &ap.index_kind { IndexKind::Recurrence(r) => r, _ => unreachable!() };
        let rec_q = match &aq.index_kind { IndexKind::Recurrence(r) => r, _ => unreachable!() };

        let fast_p = match FastRecurrence::new(rec_p) {
            Some(f) => f,
            None => return (Decision::Unknown("M8: failed to create FastRecurrence for p".into()), None),
        };
        let fast_q = match FastRecurrence::new(rec_q) {
            Some(f) => f,
            None => return (Decision::Unknown("M8: failed to create FastRecurrence for q".into()), None),
        };

        let off_p = match ap.offset.as_const() {
            Some(v) => v,
            None => return (Decision::Unknown("M8: non-const offset for p".into()), None),
        };
        let off_q = match aq.offset.as_const() {
            Some(v) => v,
            None => return (Decision::Unknown("M8: non-const offset for q".into()), None),
        };

        // F-1: enumerate the whole colliding-pair set (bounded by the module's
        // own threshold) and certify the distance only when it is unique.
        let mut gate = super::m4::DistanceGate::new();
        let first = find_intersections_offset(&fast_p, off_p, &fast_q, off_q, n, |kp, kq| {
            gate.note(&[kp as i64], &[kq as i64])
        });
        return emit_m8(&loop_, p, q, iv_lower, iv_step, n, &gate, first);
    } else if is_rec_p && !is_rec_q {
        let rec_p = match &ap.index_kind { IndexKind::Recurrence(r) => r, _ => unreachable!() };
        let fast_p = match FastRecurrence::new(rec_p) {
            Some(f) => f,
            None => return (Decision::Unknown("M8: failed to create FastRecurrence for p".into()), None),
        };
        let off_p = match ap.offset.as_const() {
            Some(v) => v,
            None => return (Decision::Unknown("M8: non-const offset for p".into()), None),
        };
        let c_q = aq.index.first().copied().unwrap_or(0);
        let off_q = match aq.offset.as_const() {
            Some(v) => v,
            None => return (Decision::Unknown("M8: non-const offset for q".into()), None),
        };

        // GAP-3 producer half: enumerate the WHOLE (k_p, k_q) pair, not just
        // same-step collisions, so a cross-iteration collision is never missed
        // into an unsound `None`. `k_rec = k_p` (recurrence write), `k_aff = k_q`.
        let mut gate = super::m4::DistanceGate::new();
        let first = find_recurrence_affine_pairs(
            &fast_p, off_p, c_q, off_q, iv_lower, iv_step, n,
            |kp, kq| gate.note(&[kp as i64], &[kq as i64]),
        );
        return emit_m8(&loop_, p, q, iv_lower, iv_step, n, &gate, first);
    } else if !is_rec_p && is_rec_q {
        let rec_q = match &aq.index_kind { IndexKind::Recurrence(r) => r, _ => unreachable!() };
        let fast_q = match FastRecurrence::new(rec_q) {
            Some(f) => f,
            None => return (Decision::Unknown("M8: failed to create FastRecurrence for q".into()), None),
        };
        let off_q = match aq.offset.as_const() {
            Some(v) => v,
            None => return (Decision::Unknown("M8: non-const offset for q".into()), None),
        };
        let c_p = ap.index.first().copied().unwrap_or(0);
        let off_p = match ap.offset.as_const() {
            Some(v) => v,
            None => return (Decision::Unknown("M8: non-const offset for p".into()), None),
        };

        // GAP-3 producer half: same full-pair enumeration as the mirrored arm.
        // `k_rec = k_q` (recurrence read), `k_aff = k_p` (affine write), so the
        // reported pair is swapped back to `(k_p, k_q)` for `emit_m8`.
        let mut gate = super::m4::DistanceGate::new();
        let first = find_recurrence_affine_pairs(
            &fast_q, off_q, c_p, off_p, iv_lower, iv_step, n,
            |kq, kp| gate.note(&[kp as i64], &[kq as i64]),
        );
        emit_m8(&loop_, p, q, iv_lower, iv_step, n, &gate, first.map(|(kq, kp)| (kp, kq)))
    } else {
        (Decision::Unknown("M8: both affine".into()), None)
    }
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

    fn fibonacci() -> RecurrenceId {
        // x[0]=0, x[1]=1, x[k] = x[k-1] + x[k-2]
        RecurrenceId {
            initial: vec![0, 1],
            coeffs: vec![1, 1],
        }
    }

    fn acc_rec(kind: AccessKind, rec: RecurrenceId, offset: i64) -> Access {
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
            index_kind: IndexKind::Recurrence(rec),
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
    fn fibonacci_seed() {
        let f = fibonacci();
        assert_eq!(f.eval(0), Some(0));
        assert_eq!(f.eval(1), Some(1));
        assert_eq!(f.eval(2), Some(1));
        assert_eq!(f.eval(3), Some(2));
        assert_eq!(f.eval(4), Some(3));
        assert_eq!(f.eval(5), Some(5));
        assert_eq!(f.eval(6), Some(8));
        assert_eq!(f.eval(7), Some(13));
    }

    #[test]
    fn linear_recurrence_constant() {
        // x[0]=1, coeffs=[1] → all ones
        let r = RecurrenceId { initial: vec![1], coeffs: vec![1] };
        assert_eq!(r.eval(0), Some(1));
        assert_eq!(r.eval(5), Some(1));
        assert_eq!(r.eval(100), Some(1));
    }

    #[test]
    fn malformed_returns_none() {
        // coeffs.len() != initial.len()
        let r = RecurrenceId { initial: vec![0], coeffs: vec![1, 1] };
        assert_eq!(r.eval(0), None);
    }

    #[test]
    fn decide_same_fibonacci() {
        // A[x[i]] = A[x[i]] over [0,8). The Fibonacci values are
        // 0,1,1,2,3,5,8,13, so x[1] == x[2] == 1 and the colliding pairs
        // include (1,1),(1,2),(2,1),(2,2) as well as every (k,k). The true
        // distance set is therefore {-1, 0, 1} -- three vectors, not one.
        // That is audit finding F-1, and the uniqueness gate refuses to
        // certify any single one of them.
        let l = make_loop_1d(0, 8, vec![
            acc_rec(AccessKind::Write, fibonacci(), 0),
            acc_rec(AccessKind::Read,  fibonacci(), 0),
        ]);
        let (d, cert) = decide(&l, 0, 1);
        assert!(
            matches!(&d, Decision::Unknown(r) if r == "M8: dependence distance is not unique (F-1)"),
            "got {:?}",
            d
        );
        assert!(cert.is_none());
    }

    #[test]
    fn decide_fibonacci_constant_shift() {
        // A[x[i]] = A[x[i] + 1]: since Fibonacci has distinct values 0,1,1,2,3,5,...
        // x[2]=1, x[3]=2. Location p at i=2 is 1; location q at i=3 is 3.
        // But p at i=3 is 2, q at i=1 is 2. So there's a cross collision.
        let l = make_loop_1d(0, 8, vec![
            acc_rec(AccessKind::Write, fibonacci(), 0),
            acc_rec(AccessKind::Read,  fibonacci(), 1),
        ]);
        let (d, _) = decide(&l, 0, 1);
        // The colliding pairs are (1,0),(2,0),(3,1),(3,2),(4,3), so the true
        // distance set is {1, 2} -- two vectors. That is audit finding F-1, and
        // the uniqueness gate refuses to certify either one.
        assert!(
            matches!(&d, Decision::Unknown(r) if r == "M8: dependence distance is not unique (F-1)"),
            "got {:?}",
            d
        );
    }

    #[test]
    fn decide_recurrence_vs_affine_disjoint() {
        // A[x[i]] where x is Fibonacci = {0, 1, 1, 2, 3, 5, 8, 13, ...}
        // vs A[100 + i] → affine locations {100, 101, ...}. Disjoint.
        let l = make_loop_1d(0, 8, vec![
            acc_rec(AccessKind::Write, fibonacci(), 0),
            {
                let mut a = acc_rec(AccessKind::Read, fibonacci(), 0);
                a.index_kind = IndexKind::Affine;
                a.index = vec![1];
                a.offset = OffsetValue::Const(100);
                a
            },
        ]);
        let (d, _) = decide(&l, 0, 1);
        assert!(matches!(d, Decision::None));
    }

    #[test]
    fn decide_too_large_returns_unknown() {
        // Same recurrence, same offset, over a range far past the module's own
        // BSGS_THRESHOLD. The old BSGS search found the (0,0) witness and
        // certified `Exact([0])`, but the Fibonacci values repeat at x[1] ==
        // x[2] == 1, so the true distance set also holds +1 and -1: the claim
        // named one of three. Past the bounded enumeration M8 cannot prove
        // uniqueness, so it abstains -- which is also what this test's name
        // always said it should do.
        let l = make_loop_1d(0, 100_000, vec![
            acc_rec(AccessKind::Write, fibonacci(), 0),
            acc_rec(AccessKind::Read,  fibonacci(), 0),
        ]);
        let (d, _) = decide(&l, 0, 1);
        assert!(matches!(d, Decision::Unknown(_)), "got {:?}", d);
    }

    // ================================================================
    // F-6 classification: M8's refutation *is* re-proved by enumeration
    // (`refutation_holds` has no closed-form arm for a recurrence
    // subscript), so the level carries the same theoretical exposure as
    // M7/M10/M11 — but its own threshold already sits inside the
    // checker's budget, so no guard is needed and none is added.
    //
    // `BSGS_THRESHOLD` (1024) bounds the domain M8 will certify at all,
    // which is a quarter of the checker's 4096 per-access cap, and the
    // pair walk is at most 1024^2, a quarter of its `1 << 22`. A domain
    // that would exceed the checker's budget is therefore already past
    // the module's own threshold and answered `Unknown` before any
    // certificate exists. The tests below pin both halves of that: the
    // ceiling is certifiable, and past it the level abstains.
    // ================================================================

    /// A constant recurrence — every term is 5 — with accesses offset by
    /// one: the two realized location sets are `{5}` and `{6}`, so no pair
    /// collides at any domain size and only the budget is in question.
    fn const5() -> RecurrenceId {
        RecurrenceId { initial: vec![5], coeffs: vec![1] }
    }

    #[test]
    fn f6_refutation_at_the_module_ceiling_fits_the_checkers_budget() {
        // Exactly `BSGS_THRESHOLD` iterations: the largest domain M8 will
        // certify. The checker's per-access cap is 4096 and its pair cap is
        // `1 << 22`, and 1024 x 1024 is inside both.
        let l = make_loop_1d(0, BSGS_THRESHOLD as i64, vec![
            acc_rec(AccessKind::Write, const5(), 0),
            acc_rec(AccessKind::Read,  const5(), 1),
        ]);
        assert!(
            super::super::m0::refutation_fits_checker_budget(&l, 0, 1),
            "the module's own ceiling must stay inside the checker's budget"
        );
        let (d, c) = decide(&l, 0, 1);
        assert!(matches!(d, Decision::None), "got {:?}", d);
        let cert = c.expect("an in-budget refutation keeps its certificate");
        assert!(matches!(cert.claim, Claim::None));
        assert!(matches!(cert.witness, Witness::UnsatProof { .. }));
    }

    #[test]
    fn f6_past_the_module_ceiling_the_level_abstains() {
        // One iteration past the ceiling: M8 abstains on its own account,
        // which is also what keeps it clear of the checker's budget. This is
        // why no F-6 guard is wired in here — the two thresholds already
        // agree, and a guard would be dead code.
        let l = make_loop_1d(0, BSGS_THRESHOLD as i64 + 1, vec![
            acc_rec(AccessKind::Write, const5(), 0),
            acc_rec(AccessKind::Read,  const5(), 1),
        ]);
        assert!(
            super::super::m0::refutation_fits_checker_budget(&l, 0, 1),
            "1025 iterations is still inside the checker's budget"
        );
        let (d, c) = decide(&l, 0, 1);
        assert!(
            matches!(&d, Decision::Unknown(r) if r.contains("bounded enumeration")),
            "got {:?}",
            d
        );
        assert!(c.is_none(), "an abstention carries no certificate");
    }
    // ================================================================
    // Property fuzz: random linear recurrences, compare decide() against
    // brute-force sequence enumeration.
    // ================================================================

    fn xorshift8(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    fn seq8(initial: &[i64], coeffs: &[i64], n: usize) -> Option<Vec<i64>> {
        if initial.len() != 2 || coeffs.len() != 2 { return None; }
        let mut x = vec![initial[0], initial[1]];
        while x.len() < n {
            let a = coeffs[0];
            let b = coeffs[1];
            let next = a.checked_mul(x[x.len() - 1])?.checked_add(b.checked_mul(x[x.len() - 2])?)?;
            x.push(next);
        }
        x.truncate(n);
        Some(x)
    }

    #[test]
    fn fuzz_m8_property() {
        let mut state: u64 = 0x8_0badc0de;
        let mut tested = 0u64;
        let mut unsound = 0u64;
        let mut conservative = 0u64;
        let mut examples: Vec<String> = Vec::new();

        for _ in 0..2000 {
            let init_p = [
                (xorshift8(&mut state) % 6) as i64 - 3,
                (xorshift8(&mut state) % 6) as i64 - 3,
            ];
            let coeffs_p = [
                (xorshift8(&mut state) % 4) as i64 - 1,
                (xorshift8(&mut state) % 4) as i64 - 1,
            ];
            let init_q = [
                (xorshift8(&mut state) % 6) as i64 - 3,
                (xorshift8(&mut state) % 6) as i64 - 3,
            ];
            let coeffs_q = [
                (xorshift8(&mut state) % 4) as i64 - 1,
                (xorshift8(&mut state) % 4) as i64 - 1,
            ];
            let off_p = (xorshift8(&mut state) % 5) as i64 - 2;
            let off_q = (xorshift8(&mut state) % 5) as i64 - 2;

            let lo = 0i64;
            let hi = 8i64;
            let n = (hi - lo) as usize;

            let xp = match seq8(&init_p, &coeffs_p, n) { Some(v) => v, None => continue };
            let xq = match seq8(&init_q, &coeffs_q, n) { Some(v) => v, None => continue };

            let wp: std::collections::HashSet<i64> = xp.iter().map(|&v| v + off_p).collect();
            let mut expected_exact = false;
            for &v in &xq {
                if wp.contains(&(v + off_q)) { expected_exact = true; break; }
            }

            let l = make_loop_1d(lo, hi, vec![
                acc_rec(AccessKind::Write, RecurrenceId { initial: init_p.to_vec(), coeffs: coeffs_p.to_vec() }, off_p),
                acc_rec(AccessKind::Read,  RecurrenceId { initial: init_q.to_vec(), coeffs: coeffs_q.to_vec() }, off_q),
            ]);

            let (d, _) = decide(&l, 0, 1);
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
                        "ip={:?} cp={:?} iq={:?} cq={:?} op={} oq={} expected_exact={} got={:?}",
                        init_p, coeffs_p, init_q, coeffs_q, off_p, off_q, expected_exact, d
                    ));
                }
            }
        }

        println!("M8 fuzz: tested={} unsound={} conservative={}",
                 tested, unsound, conservative);
        for ex in &examples { println!("  UNSOUND {}", ex); }
        assert_eq!(unsound, 0, "M8 fuzz found {} unsound", unsound);
    }

}
