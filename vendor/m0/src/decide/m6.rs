//! M6 — products.
//!
//! Handles index expressions that are polynomial of degree ≥ 2 in the
//! IVs: `A[i*j]`, `A[i*i + j]`, `A[i*i*i]`, etc. The certificate format
//! is unchanged: `Claim::Exact(Vec<i64>)` with `Witness::IntSolution`.
//! The checker evaluates the product expression via `IndexExpr::eval`.
//!
//! Decision procedure:
//!   1. Both accesses have `IndexKind::Product(_)`.
//!   2. Enumerate the finite set of locations each access visits over
//!      the IV range. Cap at 4096 enumerated values per access.
//!   3. If the location sets are disjoint → `Claim::None`.
//!   4. If they intersect, find the smallest common location L, find
//!      witness `i` for access p and `j` for access q such that both
//!      evaluate to L. Emit `Claim::Exact([j - i])` with that witness.
//!   5. If either IV range is too large → `Unknown`.

use super::Decision;
use crate::certificate::{CConstraint, Certificate, Claim, Witness};
use crate::ir::*;

const ENUM_CAP: usize = 4096;

/// Compute the (location, iv-vector) pair for every IV assignment.
/// Returns `None` if enumeration exceeds `ENUM_CAP`.
/// Degree-2 is M6's original. Degree 3 is cubic. Degree 4 is quartic.
/// Phase 5 §5.1.7 extends the cap to degree 8 so `i*i*i*i*i`-style polynomials
/// are decidable rather than refused. The cap still exists — a deeper tree is
/// beyond real code and its evaluation cost grows — but it is now a
/// large-but-finite guard rather than the degree-4 line that made §5.1.7 a
/// no-op. Above it the answer remains `Unknown`, never a guess, and the
/// `IndexExpr::eval` checked arithmetic turns an overflowing degree-8 value
/// into `Unknown` rather than a wrapped one.
const MAX_DEGREE: u32 = 8;

/// The degree at which §5.1.7's "cubic+" extension begins (degree ≥ 5).
pub const CUBIC_PLUS_MIN_DEGREE: u32 = 5;

fn enumerate_locations(
    access: &Access,
    ivs: &[IV],
) -> Option<Vec<(i64, Vec<i64>)>> {
    if ivs.is_empty() { return None; }
    let depth = ivs.len();

    // Cubic+ guard: cap the polynomial degree.
    if let IndexKind::Product(e) = &access.index_kind {
        if e.max_degree() > MAX_DEGREE {
            return None;
        }
    }

    // Compute the total enumeration size first.
    let mut total: u64 = 1;
    for iv in ivs {
        if iv.step <= 0 || iv.lower >= iv.upper { return None; }
        // F-8: the count is over the *effective* exclusive bound — `Le`
        // admits `upper` itself — so the boundary iteration of a `Le` loop
        // is enumerated instead of dropped.
        let hi = match super::m0::effective_exclusive_upper(iv) {
            Some(v) => v,
            None => return None,
        };
        let span = match hi.checked_sub(iv.lower) {
            Some(v) => v,
            None => return None,
        };
        let count = (span as u64 + (iv.step as u64) - 1) / (iv.step as u64);
        total = total.checked_mul(count)?;
        if total as usize > ENUM_CAP { return None; }
    }

    let offset = access.offset.as_const()?;
    let mut out = Vec::with_capacity(total as usize);

    // Recursive IV iteration.
    fn rec(
        access: &Access,
        ivs: &[IV],
        k: usize,
        cur: &mut Vec<i64>,
        offset: i64,
        out: &mut Vec<(i64, Vec<i64>)>,
    ) -> Option<()> {
        if k == ivs.len() {
            let base = match &access.index_kind {
                IndexKind::Affine => {
                    let mut loc: i64 = 0;
                    for (i, c) in access.index.iter().enumerate() {
                        loc = loc.checked_add(c.checked_mul(cur[i])?)?;
                    }
                    loc
                }
                IndexKind::Product(e) => e.eval(cur, &[], None)?,
                IndexKind::Range(range) => {
                    // Evaluate the range expression at the current IV values
                    match range {
                        RangeExpr::Mod { iv, modulus } => {
                            if *modulus <= 0 { return None; }
                            cur.get(*iv)?.rem_euclid(*modulus)
                        }
                        RangeExpr::ModParam { iv, modulus } => {
                            // Without environment, cannot evaluate
                            return None;
                        }
                        RangeExpr::Min { iv, cap } => {
                            let v = cur.get(*iv)?;
                            *std::cmp::min(v, cap)
                        }
                        RangeExpr::Max { iv, floor } => {
                            let v = cur.get(*iv)?;
                            *std::cmp::max(v, floor)
                        }
                    }
                }
                IndexKind::Polyhedral { a, b: _, dim } => {
                    // For polyhedral, evaluate the affine part
                    if cur.len() >= *dim {
                        let mut loc = 0i64;
                        for k in 0..*dim {
                            let coeff = a.first().map(|row| row.get(k).copied().unwrap_or(0)).unwrap_or(0);
                            let val = cur[k];
                            loc = loc.checked_add(coeff.checked_mul(val)?)?;
                        }
                        loc
                    } else {
                        return None;
                    }
                }
                // M6 doesn't handle Hash or Recurrence; the dispatcher
                // routes those to M7/M8 before M6 sees them.
                IndexKind::Hash(_) => return None,
                IndexKind::Recurrence(_) => return None,
                IndexKind::FixedPoint(_) => return None,
                IndexKind::SymbolicFixedPoint { .. } => return None,
            };
            let loc = base.checked_add(offset)?;
            out.push((loc, cur.clone()));
            return Some(());
        }
        let iv = &ivs[k];
        // F-8: walk to the effective exclusive bound (`Le` admits `upper`),
        // from `lower` by `step` — the loop's own lattice, boundary included.
        let hi = match super::m0::effective_exclusive_upper(iv) {
            Some(v) => v,
            None => return None,
        };
        let mut v = iv.lower;
        while v < hi {
            cur.push(v);
            rec(access, ivs, k + 1, cur, offset, out)?;
            cur.pop();
            v = v.checked_add(iv.step)?;
        }
        Some(())
    }

    let mut cur = Vec::with_capacity(depth);
    rec(access, ivs, 0, &mut cur, offset, &mut out)?;
    Some(out)
}

pub fn decide(loop_: &Loop, p: usize, q: usize) -> (Decision, Option<Certificate>) {
    let ap = &loop_.body[p];
    let aq = &loop_.body[q];

    let uses_product = |a: &Access| matches!(&a.index_kind, IndexKind::Product(_));
    if !uses_product(ap) && !uses_product(aq) {
        return (Decision::Unknown("M6: no product index".into()), None);
    }

    if ap.base != aq.base {
        // Different arrays cannot conflict.
        return (Decision::None, None);
    }

    let lp = match enumerate_locations(ap, &loop_.ivs) {
        Some(v) => v,
        None => return large_path(loop_, p, q),
    };
    let lq = match enumerate_locations(aq, &loop_.ivs) {
        Some(v) => v,
        None => return large_path(loop_, p, q),
    };

    // Both location lists are complete over the (capped) iteration space, so
    // this double walk sees the whole colliding-pair set. Feed it to the F-1
    // uniqueness gate instead of stopping at the smallest common location: the
    // gate keeps the first pair it sees as the witness, so a unique distance is
    // certified exactly as before, and a second distance degrades to Unknown.
    let mut gate = super::m4::DistanceGate::new();
    let mut witness: Option<(Vec<i64>, Vec<i64>)> = None;
    'outer: for (lp_loc, lp_iv) in &lp {
        for (lq_loc, lq_iv) in &lq {
            if lp_loc == lq_loc {
                if witness.is_none() {
                    witness = Some((lp_iv.clone(), lq_iv.clone()));
                }
                if gate.note(lp_iv, lq_iv) {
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
            Decision::Unknown("M6: dependence distance is not unique (F-1)".into()),
            witness
                .as_ref()
                .and_then(|(i, j)| super::m0::carried_dependence_cert(loop_, (p, q), "M6", i, j)),
        ),
        // Exactly one distance, witnessed by the first pair that realized it.
        super::m4::DistanceUniqueness::Unique => {
            let (i, j) = witness.expect("a Unique gate recorded a pair");
            // F-8: a witness on the `Le` boundary is sound but uncheckable —
            // `m0-check`'s bounds test reads `i[k] < ivs[k].upper` — so the
            // level declines rather than emit a refused certificate.
            if super::m0::witness_on_le_boundary(loop_, &i, &j) {
                return (super::m0::le_boundary_decline("M6"), None);
            }
            // Distance vector: j - i, per IV.
            let depth = loop_.depth;
            let mut d = Vec::with_capacity(depth);
            for k in 0..depth {
                d.push(j[k] - i[k]);
            }
            let cert = Certificate {
                level: "M6".into(),
                loop_hash: loop_.hash(),
                pair: (p, q),
                claim: Claim::Exact(d.clone()),
                witness: Witness::IntSolution { i, j },
                checker: "m0-check".into(),
            };
            (Decision::Exact(d), Some(cert))
        }
        // No common location → independence.
        super::m4::DistanceUniqueness::Unproven => {
            // No common location → independence.
            let cert = Certificate {
                level: "M6".into(),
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

// ============================================================================
// Large-range closed-form path (Phase 2 finalization)
// ============================================================================
//
// Full enumeration is capped at ENUM_CAP location pairs. For ranges beyond
// that, the quadratic Diophantine `P(t) = Q(u)` is reduced to a linear one
// by substituting one variable: enumerate the IV of one side (cost bounded
// by LARGE_CAP) and solve the other side exactly -- division for affine
// sides, the quadratic formula for degree-2 sides. Degree >= 3 on the
// *solved* side declines. The witness is a concrete (i, j) pair the checker
// verifies from scratch, so this path can only add accepted certificates,
// never wrong answers; when it finds nothing it returns Unknown (never a
// None claim, which the checker could not re-derive beyond its own caps).

/// Candidate sweep cap for the large-range path.
const LARGE_CAP: u64 = 1 << 20;

/// Polynomial coefficients (ascending: c0 + c1·x + c2·x² + c3·x³ + c4·x⁴)
/// of a single-variable `IndexExpr`. `None` above degree 4 or on overflow.
fn poly_expr(e: &IndexExpr, iv: usize) -> Option<[i64; 5]> {
    match e {
        IndexExpr::IV(k) => {
            if *k == iv {
                Some([0, 1, 0, 0, 0])
            } else {
                None
            }
        }
        IndexExpr::Const(n) => Some([*n, 0, 0, 0, 0]),
        IndexExpr::Add(a, b) => {
            let x = poly_expr(a, iv)?;
            let y = poly_expr(b, iv)?;
            let mut c = [0i64; 5];
            for k in 0..5 {
                c[k] = x[k].checked_add(y[k])?;
            }
            Some(c)
        }
        IndexExpr::Mul(a, b) => {
            let x = poly_expr(a, iv)?;
            let y = poly_expr(b, iv)?;
            let mut acc = [0i128; 5];
            for i in 0..5 {
                for j in 0..5 {
                    if i + j < 5 {
                        acc[i + j] += (x[i] as i128) * (y[j] as i128);
                    } else if x[i] != 0 && y[j] != 0 {
                        return None; // term above degree 4: out of scope
                    }
                }
            }
            let mut c = [0i64; 5];
            for k in 0..5 {
                c[k] = i64::try_from(acc[k]).ok()?;
            }
            Some(c)
        }
        IndexExpr::Div(_, _) => None, // Division is not a polynomial
        IndexExpr::Mod(_, _) => None, // Modulo is not a polynomial
        IndexExpr::Min(_, _) => None, // Min is not a polynomial
        IndexExpr::Max(_, _) => None, // Max is not a polynomial
        IndexExpr::Cmp(_, _, _) => None, // Comparison is not a polynomial
        IndexExpr::Load { .. } => None, // Load is not a polynomial
    }
}

/// Full location polynomial of an access (expression + offset). `None` for
/// non-polynomial index kinds, multi-variable loops, or degree > 4.
fn poly_of(access: &Access, iv: usize, depth: usize) -> Option<[i64; 5]> {
    let mut c = match &access.index_kind {
        IndexKind::Product(e) => poly_expr(e, iv)?,
        IndexKind::Affine => {
            if depth != 1 {
                return None;
            }
            [0, access.index.first().copied().unwrap_or(0), 0, 0, 0]
        }
        _ => return None,
    };
    let off = access.offset.as_const()?;
    c[0] = c[0].checked_add(off)?;
    Some(c)
}

/// Degree of a coefficient array.
fn degree(c: &[i64; 5]) -> u32 {
    for k in (1..5).rev() {
        if c[k] != 0 {
            return k as u32;
        }
    }
    0
}

/// Horner evaluation with checked arithmetic.
fn poly_eval(c: &[i64; 5], x: i64) -> Option<i64> {
    let mut acc: i128 = c[4] as i128;
    for k in (0..4).rev() {
        acc = acc * (x as i128) + (c[k] as i128);
    }
    i64::try_from(acc).ok()
}

/// Smallest `t ∈ [lo, hi)` with `P(t) = target`. Exact for degree <= 2;
/// declines above (no closed form in scope).
/// Every in-range integer `t` with `poly(t) == target`, ascending.
///
/// A degree-0 polynomial that matches makes **every** `t` in `[lo, hi)` a
/// solution, so the answer is a range rather than a short list; the caller
/// streams it, and the F-1 gate stops after the second distinct distance.
fn solve_poly_eq_all(c: &[i64; 5], target: i64, lo: i64, hi: i64) -> Vec<i64> {
    match degree(c) {
        0 => {
            if c[0] == target && lo < hi {
                (lo..hi).collect()
            } else {
                Vec::new()
            }
        }
        1 => {
            let a = c[1];
            let d = match target.checked_sub(c[0]) {
                Some(v) => v,
                None => return Vec::new(),
            };
            if d % a != 0 {
                return Vec::new();
            }
            let t = d / a;
            if t >= lo && t < hi {
                vec![t]
            } else {
                Vec::new()
            }
        }
        2 => {
            // a·t² + b·t + (c0 - target) = 0
            let a = c[2] as i128;
            let b = c[1] as i128;
            let cc = (c[0] as i128) - (target as i128);
            let disc = b * b - 4 * a * cc;
            if disc < 0 {
                return Vec::new();
            }
            let s = isqrt_i128(disc);
            if s * s != disc {
                return Vec::new();
            }
            let two_a = 2 * a;
            let neg_b = match b.checked_neg() {
                Some(v) => v,
                None => return Vec::new(),
            };
            let mut out: Vec<i64> = Vec::new();
            for num in [neg_b.checked_add(s), neg_b.checked_sub(s)] {
                let num = match num {
                    Some(n) => n,
                    None => continue,
                };
                if num % two_a != 0 {
                    continue;
                }
                let t = num / two_a;
                if t < (i64::MIN as i128) || t > (i64::MAX as i128) {
                    continue;
                }
                let t = t as i64;
                if t >= lo && t < hi && !out.contains(&t) {
                    out.push(t);
                }
            }
            out.sort_unstable();
            out
        }
        _ => Vec::new(),
    }
}

/// Integer square root (floor) for nonnegative `n`.
fn isqrt_i128(n: i128) -> i128 {
    if n < 2 {
        return n.max(0);
    }
    let mut x = (n as f64).sqrt() as i128;
    if x < 0 {
        x = 0;
    }
    while x > 0 && x.saturating_mul(x) > n {
        x -= 1;
    }
    while x.saturating_add(1).saturating_mul(x.saturating_add(1)) <= n {
        x += 1;
    }
    x
}

/// Closed-form witness search for a 1-D unit-step product loop whose full
/// enumeration exceeds ENUM_CAP. Returns the pair `(p-iv, q-iv)`.
///
/// Sweeps the IV of one side (ascending) and solves the other side exactly
/// for each candidate, so any hit is a genuine collision of the two full
/// location polynomials. Declines (`None`) beyond LARGE_CAP candidates, for
/// non-unit steps, and when the solved side has degree >= 3.
fn large_witness_1d(loop_: &Loop, ap: &Access, aq: &Access) -> Option<(i64, i64)> {
    large_witnesses_1d(loop_, ap, aq, |_, _| true)
}

/// Walk the closed-form witness search, reporting **every** colliding pair to
/// `on_pair` (which returns `true` to stop the walk), and return the first one.
///
/// The enumeration covers the whole of one side's IV range, so with a
/// non-stopping callback this is the complete solution set of the pair — which
/// is what the F-1 uniqueness gate needs. `large_witness_1d` is the
/// first-witness view the existing tests pin.
fn large_witnesses_1d(
    loop_: &Loop,
    ap: &Access,
    aq: &Access,
    mut on_pair: impl FnMut(i64, i64) -> bool,
) -> Option<(i64, i64)> {
    if loop_.depth != 1 {
        return None;
    }
    let iv0 = loop_.ivs.first()?;
    if iv0.step != 1 || iv0.lower >= iv0.upper {
        return None;
    }
    // F-8: the sweep and the solved side's range both run to the effective
    // exclusive bound, so a `Le` loop's boundary iteration is a candidate
    // rather than a blind spot.
    let (lo, hi) = (iv0.lower, super::m0::effective_exclusive_upper(iv0)?);
    let count = match hi.checked_sub(lo) {
        Some(v) => v as u64,
        None => return None,
    };
    if count > LARGE_CAP {
        return None;
    }
    let cp = poly_of(ap, 0, loop_.depth)?;
    let cq = poly_of(aq, 0, loop_.depth)?;
    let dp = degree(&cp);
    let dq = degree(&cq);

    // Enumerate the side whose partner is exactly solvable (degree <= 2).
    let (enum_c, solve_c, enum_is_q) = if dq > 2 && dp <= 2 {
        (&cq, &cp, true) // enumerate q's IV, solve p
    } else if dp > 2 && dq <= 2 {
        (&cp, &cq, false) // enumerate p's IV, solve q
    } else if dp <= 2 {
        (&cq, &cp, true) // both solvable: enumerate q, solve p
    } else {
        return None; // neither side exactly solvable
    };

    let mut first: Option<(i64, i64)> = None;
    for v in lo..hi {
        let tv = match poly_eval(enum_c, v) {
            Some(t) => t,
            None => return first,
        };
        for s in solve_poly_eq_all(solve_c, tv, lo, hi) {
            let pair = if enum_is_q { (s, v) } else { (v, s) };
            if first.is_none() {
                first = Some(pair);
            }
            if on_pair(pair.0, pair.1) {
                return first;
            }
        }
    }
    first
}

/// The large-range path: closed-form witness search when enumeration is
/// impossible. Only ever returns `Exact`; found witnesses are verified by
/// the checker from scratch, and absence is reported as `Unknown` (the
/// checker could not re-derive a `None` for such a range).
///
/// F-1: the search is complete over the enumerated side, so it can prove
/// uniqueness — but only by walking the whole range, which is exactly what it
/// already does. The walk is therefore streamed through the uniqueness gate,
/// and a pair with more than one distance degrades to `Unknown` instead of
/// certifying the first witness's value.
fn large_path(loop_: &Loop, p: usize, q: usize) -> (Decision, Option<Certificate>) {
    let ap = &loop_.body[p];
    let aq = &loop_.body[q];
    let mut gate = super::m4::DistanceGate::new();
    let first = large_witnesses_1d(loop_, ap, aq, |i, j| gate.note(&[i], &[j]));
    match gate.uniqueness() {
        super::m4::DistanceUniqueness::Unique => {
            let (i0, j0) = first.expect("a Unique gate recorded a pair");
            // F-8: a witness on the `Le` boundary is sound but uncheckable —
            // see `witness_on_le_boundary`.
            if super::m0::witness_on_le_boundary(loop_, &[i0], &[j0]) {
                return (super::m0::le_boundary_decline("M6"), None);
            }
            let d = vec![j0 - i0];
            let cert = Certificate {
                level: "M6".into(),
                loop_hash: loop_.hash(),
                pair: (p, q),
                claim: Claim::Exact(d.clone()),
                witness: Witness::IntSolution { i: vec![i0], j: vec![j0] },
                checker: "m0-check".into(),
            };
            (Decision::Exact(d), Some(cert))
        }
        // Two or more distances: the closed-form walk saw the whole solution
        // set, so this is a proof, not an abstention. B.2 (the §9.5
        // amendment): the verdict stays Unknown and the artifact gains the
        // `CarriedDependence` existence claim, witnessed by the first
        // colliding pair the walk recorded.
        super::m4::DistanceUniqueness::NotUnique => (
            Decision::Unknown("M6: dependence distance is not unique (F-1)".into()),
            first
                .and_then(|(i0, j0)| super::m0::carried_dependence_cert(loop_, (p, q), "M6", &[i0], &[j0])),
        ),
        // No witness at all: the closed-form path cannot prove absence to the
        // checker's satisfaction, so it stays Unknown -- never a None claim.
        super::m4::DistanceUniqueness::Unproven => (
            Decision::Unknown(
                "M6: range too large for enumeration and no closed-form witness".into(),
            ),
            None,
        ),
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

    /// A depth-1 loop `for (i = lo; i < hi; i++)` over `body`.
    fn make_loop_1d(lo: i64, hi: i64, body: Vec<Access>) -> Loop {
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

    /// An access whose index is a product (non-affine) expression.
    fn acc_product(kind: AccessKind, e: IndexExpr, offset: i64) -> Access {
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
            index_kind: IndexKind::Product(e),
        }
    }

    /// An access with a plain affine index.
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

    /// The house xorshift, so the fuzzers here are deterministic.
    fn xorshift(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    /// A random product expression over `depth` IVs, kept inside degree 4.
    fn gen_product_expr(state: &mut u64, depth: usize) -> IndexExpr {
        match xorshift(state) % 6 {
            0 => IndexExpr::IV((xorshift(state) as usize) % depth),
            1 => IndexExpr::Const((xorshift(state) % 7) as i64 - 3),
            2 => IndexExpr::Add(
                Box::new(gen_product_expr(state, depth)),
                Box::new(gen_product_expr(state, depth)),
            ),
            3 => IndexExpr::Add(
                Box::new(IndexExpr::Mul(
                    Box::new(IndexExpr::Const(-1)),
                    Box::new(gen_product_expr(state, depth)),
                )),
                Box::new(gen_product_expr(state, depth)),
            ),
            4 => IndexExpr::Mul(
                Box::new(IndexExpr::IV((xorshift(state) as usize) % depth)),
                Box::new(IndexExpr::Const((xorshift(state) % 3) as i64 + 1)),
            ),
            _ => IndexExpr::Mul(
                Box::new(IndexExpr::IV((xorshift(state) as usize) % depth)),
                Box::new(IndexExpr::IV((xorshift(state) as usize) % depth)),
            ),
        }
    }

    /// Ground truth: every location the two accesses share over `[lo, hi)`,
    /// as the brute-force oracle the fuzzers compare against.
    fn brute_product(
        ep: &IndexExpr,
        off_p: i64,
        eq: &IndexExpr,
        off_q: i64,
        lo: i64,
        hi: i64,
    ) -> Vec<i64> {
        let mut out = Vec::new();
        for t in lo..hi {
            for u in lo..hi {
                let lp = match ep.eval(&[t], &[], None) {
                    Some(v) => v,
                    None => continue,
                };
                let lq = match eq.eval(&[u], &[], None) {
                    Some(v) => v,
                    None => continue,
                };
                if lp.checked_add(off_p) == lq.checked_add(off_q) {
                    if !out.contains(&lp) {
                        out.push(lp);
                    }
                }
            }
        }
        out.sort_unstable();
        out
    }

    #[test]
    fn eval_iexpr_simple() {
        let e = IndexExpr::Add(
            Box::new(IndexExpr::Mul(
                Box::new(IndexExpr::IV(0)),
                Box::new(IndexExpr::IV(0)),
            )),
            Box::new(IndexExpr::Const(1)),
        );
        assert_eq!(e.eval(&[3], &[], None), Some(10));
        assert_eq!(e.eval(&[-2], &[], None), Some(5));
    }

    #[test]
    fn eval_iexpr_overflow_is_none() {
        let e = IndexExpr::Mul(
            Box::new(IndexExpr::IV(0)),
            Box::new(IndexExpr::IV(0)),
        );
        // i64::MAX squared overflows, and an overflow must be `None` rather
        // than a wrapped value the analyzer would then certify.
        assert_eq!(e.eval(&[i64::MAX], &[], None), None);
    }

    #[test]
    fn max_degree_correct() {
        assert_eq!(IndexExpr::Const(3).max_degree(), 0);
        assert_eq!(IndexExpr::IV(0).max_degree(), 1);
        let sq = IndexExpr::Mul(
            Box::new(IndexExpr::IV(0)),
            Box::new(IndexExpr::IV(0)),
        );
        assert_eq!(sq.max_degree(), 2);
        let cube = IndexExpr::Mul(Box::new(sq.clone()), Box::new(IndexExpr::IV(0)));
        assert_eq!(cube.max_degree(), 3);
    }

    #[test]
    fn enumerate_small_range() {
        // A[i*i] over i in 0..4 visits {0, 1, 4, 9}.
        let e = IndexExpr::Mul(
            Box::new(IndexExpr::IV(0)),
            Box::new(IndexExpr::IV(0)),
        );
        let a = acc_product(AccessKind::Write, e, 0);
        let got = enumerate_locations(&a, &[iv("i", 0, 4)]).expect("enumerable");
        let locs: Vec<i64> = got.iter().map(|(l, _)| *l).collect();
        assert_eq!(locs, vec![0, 1, 4, 9]);
    }

    #[test]
    fn decide_products_same_location() {
        // A[i*i] = A[i*i]: the same location every iteration, so the only
        // distance is 0.
        let e = IndexExpr::Mul(
            Box::new(IndexExpr::IV(0)),
            Box::new(IndexExpr::IV(0)),
        );
        let l = make_loop_1d(
            0,
            8,
            vec![
                acc_product(AccessKind::Write, e.clone(), 0),
                acc_product(AccessKind::Read, e, 0),
            ],
        );
        let (d, cert) = decide(&l, 0, 1);
        assert!(
            matches!(&d, Decision::Exact(v) if v == &vec![0]),
            "got {:?}",
            d
        );
        assert!(cert.is_some());
    }

    #[test]
    fn decide_products_different_locations() {
        // A[i*i] vs A[i*i + 100]: over 0..8 the two location sets are
        // {0,1,4,9,16,25,36,49} and {100,...,149}, disjoint, so the pair is
        // independent. (An offset of 1 would NOT do: i*i and i*i+1 share the
        // location 1, at write i=1 / read j=0.)
        let sq = IndexExpr::Mul(
            Box::new(IndexExpr::IV(0)),
            Box::new(IndexExpr::IV(0)),
        );
        let shifted = IndexExpr::Add(
            Box::new(sq.clone()),
            Box::new(IndexExpr::Const(100)),
        );
        let l = make_loop_1d(
            0,
            8,
            vec![
                acc_product(AccessKind::Write, sq, 0),
                acc_product(AccessKind::Read, shifted, 0),
            ],
        );
        let (d, _cert) = decide(&l, 0, 1);
        assert!(matches!(d, Decision::None), "got {:?}", d);
    }

    #[test]
    fn decide_products_large_range_uses_closed_form() {
        // A range past ENUM_CAP, so the closed-form large path answers.
        let e = IndexExpr::Mul(
            Box::new(IndexExpr::IV(0)),
            Box::new(IndexExpr::IV(0)),
        );
        let l = make_loop_1d(
            0,
            100_000,
            vec![
                acc_product(AccessKind::Write, e.clone(), 0),
                acc_product(AccessKind::Read, e, 0),
            ],
        );
        let (d, cert) = decide(&l, 0, 1);
        assert!(
            matches!(&d, Decision::Exact(v) if v == &vec![0]),
            "got {:?}",
            d
        );
        assert!(cert.is_some());
    }

    #[test]
    fn large_witness_square_vs_linear() {
        // write A[i*i], read A[i + 1]: t² = u + 1 with smallest common
        // location 1 at (t, u) = (1, 0).
        let e = IndexExpr::Mul(
            Box::new(IndexExpr::IV(0)),
            Box::new(IndexExpr::IV(0)),
        );
        let l = make_loop_1d(0, 100_000, vec![
            acc_product(AccessKind::Write, e, 0),
            acc_affine(vec![1], 1),
        ]);
        assert_eq!(large_witness_1d(&l, &l.body[0], &l.body[1]), Some((1, 0)));
        // The first witness is (t, u) = (1, 0) at distance -1, but it is not
        // the only one: every t in 1..316 gives u = t*t - 1, so the distance
        // set is {t*t - 1 - t}. That is audit finding F-1 on the closed-form
        // path, and the uniqueness gate refuses to certify one of them.
        let (d, cert) = decide(&l, 0, 1);
        assert!(
            matches!(&d, Decision::Unknown(r) if r == "M6: dependence distance is not unique (F-1)"),
            "got {:?}",
            d
        );
        // Per the recorded amendment (stubs.md §2026-10-19), the decline now
        // carries a CarriedDependence existence cert — never a distance cert.
        assert!(matches!(&cert, Some(c) if matches!(c.claim, Claim::CarriedDependence)));
        assert!(!matches!(&cert, Some(c) if matches!(c.claim, Claim::Exact(_) | Claim::Direction(_))));
    }

    #[test]
    fn large_witness_linear_vs_square() {
        // write A[2*i], read A[i*i]: 2t = u² -> smallest (t, u) = (0, 0).
        let lin = IndexExpr::Mul(
            Box::new(IndexExpr::Const(2)),
            Box::new(IndexExpr::IV(0)),
        );
        let sq = IndexExpr::Mul(
            Box::new(IndexExpr::IV(0)),
            Box::new(IndexExpr::IV(0)),
        );
        let l = make_loop_1d(0, 100_000, vec![
            acc_product(AccessKind::Write, lin, 0),
            acc_product(AccessKind::Read, sq, 0),
        ]);
        assert_eq!(large_witness_1d(&l, &l.body[0], &l.body[1]), Some((0, 0)));
    }

    #[test]
    fn large_witness_no_collision_is_unknown() {
        // write A[i*i], read A[-i - 1]: locations are >= 0 vs <= -1, so no
        // collision exists; the closed-form path must report Unknown (it
        // cannot prove absence to the checker's satisfaction) -- never None.
        let sq = IndexExpr::Mul(
            Box::new(IndexExpr::IV(0)),
            Box::new(IndexExpr::IV(0)),
        );
        let neg = IndexExpr::Add(
            Box::new(IndexExpr::Mul(
                Box::new(IndexExpr::Const(-1)),
                Box::new(IndexExpr::IV(0)),
            )),
            Box::new(IndexExpr::Const(-1)),
        );
        let l = make_loop_1d(0, 100_000, vec![
            acc_product(AccessKind::Write, sq, 0),
            acc_product(AccessKind::Read, neg, 0),
        ]);
        assert_eq!(large_witness_1d(&l, &l.body[0], &l.body[1]), None);
        let (d, _) = decide(&l, 0, 1);
        assert!(matches!(d, Decision::Unknown(_)), "got {:?}", d);
    }

    #[test]
    fn fuzz_m6_property() {
        // Over random product loops on small ranges, the enumerated path must
        // agree with brute force on existence, and every `Exact` it emits must
        // name a distance that really occurs.
        let mut state: u64 = 0x005e_ed00_0000_0001;
        let mut tested = 0u64;
        let mut unsound = 0u64;
        let mut examples: Vec<String> = Vec::new();
        for _ in 0..3000 {
            let expr_p = gen_product_expr(&mut state, 1);
            let expr_q = gen_product_expr(&mut state, 1);
            if expr_p.max_degree() > 4 || expr_q.max_degree() > 4 {
                continue;
            }
            let off_p = (xorshift(&mut state) % 5) as i64 - 2;
            let off_q = (xorshift(&mut state) % 5) as i64 - 2;
            let lo = 0i64;
            let hi = 10i64;
            let l = make_loop_1d(lo, hi, vec![
                acc_product(AccessKind::Write, expr_p.clone(), off_p),
                acc_product(AccessKind::Read,  expr_q.clone(), off_q),
            ]);
            let (d, _cert) = decide(&l, 0, 1);
            let truth = brute_product(&expr_p, off_p, &expr_q, off_q, lo, hi);
            tested += 1;
            match d {
                Decision::None => {
                    if !truth.is_empty() {
                        unsound += 1;
                        if examples.len() < 5 {
                            examples.push(format!("None but {:?} collide", truth));
                        }
                    }
                }
                Decision::Exact(dist) => {
                    // The claimed distance must really occur: some (t, u) with
                    // u - t == dist names the same location on both sides.
                    let mut occurs = false;
                    for t in lo..hi {
                        for u in lo..hi {
                            if u - t != dist[0] {
                                continue;
                            }
                            let lp = expr_p.eval(&[t], &[], None);
                            let lq = expr_q.eval(&[u], &[], None);
                            if lp.is_some()
                                && lp.and_then(|v| v.checked_add(off_p))
                                    == lq.and_then(|v| v.checked_add(off_q))
                            {
                                occurs = true;
                            }
                        }
                    }
                    if !occurs {
                        unsound += 1;
                        if examples.len() < 5 {
                            examples.push(format!("Exact({:?}) does not occur", dist));
                        }
                    }
                }
                Decision::Unknown(_) => {}
            }
        }
        println!("M6 fuzz: tested={} unsound={}", tested, unsound);
        for ex in &examples {
            println!("  UNSOUND {}", ex);
        }
        assert_eq!(unsound, 0, "M6 fuzz found {} unsound cases", unsound);
    }

    #[test]
    fn fuzz_m6_large_witness_vs_enumeration() {
        // For random polynomial 1-D loops over small ranges, the closed-form
        // path must agree with full enumeration on existence whenever its
        // solved side is degree <= 2, and every witness it returns must be a
        // genuine colliding pair inside the range.
        let mut state: u64 = 0x1607_9e00_dc0d_e001;
        let mut tested = 0u64;
        let mut missed = 0u64;
        let mut examples: Vec<String> = Vec::new();
        for _ in 0..3000 {
            let expr_p = gen_product_expr(&mut state, 3);
            let expr_q = gen_product_expr(&mut state, 3);
            if expr_p.max_degree() > 4 || expr_q.max_degree() > 4 {
                continue;
            }
            let off_p = (xorshift(&mut state) % 5) as i64 - 2;
            let off_q = (xorshift(&mut state) % 5) as i64 - 2;
            let lo = 0i64;
            let hi = 10i64;
            let l = make_loop_1d(lo, hi, vec![
                acc_product(AccessKind::Write, expr_p.clone(), off_p),
                acc_product(AccessKind::Read,  expr_q.clone(), off_q),
            ]);
            let w = large_witness_1d(&l, &l.body[0], &l.body[1]);
            let expected = brute_product(&expr_p, off_p, &expr_q, off_q, lo, hi);
            tested += 1;

            // Any reported witness must be genuine.
            if let Some((t, u)) = w {
                assert!(t >= lo && t < hi && u >= lo && u < hi, "witness out of range");
                let lp = expr_p.eval(&[t], &[], None);
                let lq = expr_q.eval(&[u], &[], None);
                assert_eq!(
                    lp.and_then(|v| v.checked_add(off_p)),
                    lq.and_then(|v| v.checked_add(off_q)),
                    "witness ({}, {}) does not collide",
                    t,
                    u
                );
            }

            // A collision the enumeration found must not be missed whenever
            // the solved side is exactly solvable (degree <= 2).
            let solved_degree = {
                let cp = poly_of(&l.body[0], 0, 1);
                let cq = poly_of(&l.body[1], 0, 1);
                match (cp, cq) {
                    (Some(a), Some(b)) => degree(&a).min(degree(&b)),
                    _ => u32::MAX,
                }
            };
            if !expected.is_empty() && solved_degree <= 2 && w.is_none() {
                missed += 1;
                if examples.len() < 5 {
                    examples.push(format!(
                        "missed a collision: p={:?}+{} q={:?}+{}",
                        expr_p, off_p, expr_q, off_q
                    ));
                }
            }
        }
        println!("M6 large fuzz: tested={} missed={}", tested, missed);
        for ex in &examples {
            println!("  MISSED {}", ex);
        }
        assert_eq!(missed, 0, "M6 large fuzz missed {} collisions", missed);
    }
    // -----------------------------------------------------------------------
    // F-8: `bound_op = Le` — the boundary iteration is enumerated
    // -----------------------------------------------------------------------

    /// A depth-1 loop with an explicit `bound_op`: `Le` admits `upper` itself,
    /// so the enumeration must reach one value further than under `Lt`.
    fn make_loop_1d_op(lo: i64, hi: i64, op: CmpOp, body: Vec<Access>) -> Loop {
        Loop {
            ivs: vec![IV::with_bound_op("i", lo, hi, 1, op)],
            ..make_loop_1d(lo, hi, body)
        }
    }

    /// The brute-force oracle for a depth-1 product pair: the true distance
    /// set over the IV values the loop really takes (`Le` includes `upper`).
    fn product_true_distance_set(
        lo: i64,
        hi: i64,
        op: CmpOp,
        fp: impl Fn(i64) -> Option<i64>,
        fq: impl Fn(i64) -> Option<i64>,
    ) -> Vec<i64> {
        let excl = match op {
            CmpOp::Lt => hi,
            CmpOp::Le => match hi.checked_add(1) {
                Some(v) => v,
                None => return Vec::new(),
            },
            CmpOp::Gt | CmpOp::Ge => return Vec::new(),
        };
        let mut vals = Vec::new();
        let mut v = lo;
        while v < excl {
            vals.push(v);
            v += 1;
        }
        let mut dists: Vec<i64> = Vec::new();
        for &i in &vals {
            let lp = match fp(i) {
                Some(v) => v,
                None => continue,
            };
            for &j in &vals {
                if fq(j) == Some(lp) {
                    let d = j - i;
                    if !dists.contains(&d) {
                        dists.push(d);
                    }
                }
            }
        }
        dists
    }

    /// F-8, bug class 1 on the M6 path: a `Le` loop whose only collision
    /// involves the boundary iteration.
    ///
    /// `for (i = 0; i <= 3; i++) A[i*i] = A[i*i + 9];` — the two location
    /// polynomials coincide when `i^2 = j^2 + 9`, i.e. `(i - j)(i + j) = 9`,
    /// whose only in-domain factorisation is `i = 3, j = 0`: the boundary
    /// iteration. Pre-fix `enumerate_locations` walked `[0, upper)` = `{0, 1,
    /// 2}`, saw no common location, and answered `None` — a wrong `None` on a
    /// loop that really is dependent. Post-fix the walk reaches `i = 3`, the
    /// collision is found, and the verdict is oracle-sound.
    ///
    /// The certified answer declines to `Unknown` because the only witness
    /// sits on the boundary and `m0-check`'s bounds test reads
    /// `i[k] < ivs[k].upper` (see `m0::witness_on_le_boundary`).
    #[test]
    fn f8_a_le_product_pair_whose_only_collision_is_on_the_boundary() {
        let l = make_loop_1d_op(
            0,
            3,
            CmpOp::Le,
            vec![
                acc_product(
                    AccessKind::Write,
                    IndexExpr::Mul(Box::new(IndexExpr::IV(0)), Box::new(IndexExpr::IV(0))),
                    0,
                ),
                acc_product(
                    AccessKind::Read,
                    IndexExpr::Mul(Box::new(IndexExpr::IV(0)), Box::new(IndexExpr::IV(0))),
                    9,
                ),
            ],
        );
        let truth = product_true_distance_set(0, 3, CmpOp::Le, |i| Some(i * i), |j| Some(j * j + 9));
        assert_eq!(
            truth,
            vec![-3],
            "oracle sanity: the only colliding pair is (3, 0)"
        );
        let (d, _c) = decide(&l, 0, 1);
        match &d {
            Decision::Exact(v) => assert!(
                v.iter().all(|x| truth.contains(x)),
                "claimed Exact({:?}) but the true distance set is {:?}",
                v,
                truth
            ),
            Decision::None => panic!(
                "claimed None but the true distance set is {:?} — the boundary \
                 iteration was dropped again",
                truth
            ),
            Decision::Unknown(_) => {}
        }
    }

    /// The `Lt` control: under `<` the domain is `{0, 1, 2}`, `i^2 = j^2 + 9`
    /// has no solution, and `None` is the true answer — the widening must not
    /// manufacture a collision on an `Lt` loop.
    #[test]
    fn f8_the_lt_product_control_keeps_its_none() {
        let l = make_loop_1d_op(
            0,
            3,
            CmpOp::Lt,
            vec![
                acc_product(
                    AccessKind::Write,
                    IndexExpr::Mul(Box::new(IndexExpr::IV(0)), Box::new(IndexExpr::IV(0))),
                    0,
                ),
                acc_product(
                    AccessKind::Read,
                    IndexExpr::Mul(Box::new(IndexExpr::IV(0)), Box::new(IndexExpr::IV(0))),
                    9,
                ),
            ],
        );
        let truth = product_true_distance_set(0, 3, CmpOp::Lt, |i| Some(i * i), |j| Some(j * j + 9));
        assert!(
            truth.is_empty(),
            "oracle sanity: no colliding pair under `<`"
        );
        let (d, _c) = decide(&l, 0, 1);
        assert!(matches!(d, Decision::None), "got {:?}", d);
    }

}