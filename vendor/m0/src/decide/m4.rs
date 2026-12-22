//! M4 — affine guards.
//!
//! Scope (v1): constant-bounded comparisons on a single IV.
//!
//!   i < C     → upper = min(upper, C)
//!   i <= C    → upper = min(upper, C + 1)
//!   i > C     → lower = max(lower, C + 1)
//!   i >= C    → lower = max(lower, C)
//!   i == C    → Unknown (not affine)
//!   i != C    → Unknown (interval minus one point)
//!   i < j     → Unknown (IV-vs-IV, M4.5/M6 territory)
//!   A || B    → Unknown (disjunction of domains)
//!
//! Algorithm:
//!   1. If neither access has a guard, M4 has nothing to do → Unknown.
//!   2. Narrow the loop's IVs by intersecting (base bounds, guard on p,
//!      guard on q).
//!   3. If the narrowed domain is empty → the two accesses never
//!      co-execute → None with an UnsatProof.
//!   4. Otherwise build a Loop with the narrowed IVs and no guards,
//!      call M0 on it, relabel certificate to "M4".
//!
//! Certificates are emitted against the NARROWED loop, exactly as M2g
//! and M2a emit against their rewritten loops. The checker is unchanged:
//! it reads `index`/`offset` and `ivs[k].lower/upper` from the narrowed
//! loop, which is standard M0 input.

use super::{m0, Decision};
use crate::certificate::{CConstraint, Certificate, Claim, Witness, RewriteRule};
use crate::fud::{build_cfg_from_loop, build_fud_chains, constant_prop, AbsVal, ConstPropResult};
use crate::fud::induct::OpId;
use crate::ir::*;
use crate::solver::inverse::invert_rational;
use crate::solver::integer::{satisfies_inequalities, verifies};

// ============================================================================
// F-1: the distance-uniqueness gate
// ============================================================================

/// What a level has proven about the *set* of dependence distances of a pair.
///
/// `Claim::Exact(d)` documents "the dependence distance is exactly the vector"
/// (`README.md`) — that `d` is **the** distance, not merely *a* distance. A
/// level that enumerated the complete set of colliding iteration pairs can
/// prove that; one that stopped at the first witness cannot. The distinction
/// is not academic: both m0 and SPP derive the carried *level* from the single
/// certified value (`certificate::dependence_level`, the leftmost non-zero
/// component; SPP's `layer1/cert.rs::map_claim` does the same), so a
/// non-unique distance can tell a consumer the dependence is carried at one
/// level only and license an illegal interchange.
///
/// `Direction` is **not** a safe fallback: the checker's `Direction` arm
/// (`checker/main.rs::claim_ok`) requires only that `dir[k]` holds for the
/// *witness* pair's `j[k] - i[k]`, exactly like `Exact`. It re-derives one
/// solution, not the uniformity of the whole set, so a `Direction` claim
/// certifies no more than the witness it carries. The only sound degradation
/// is `Unknown`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DistanceUniqueness {
    /// Exactly one distance vector occurs.
    Unique,
    /// Two or more distinct distance vectors occur.
    NotUnique,
    /// The level did not enumerate the whole solution set, so uniqueness is
    /// unproven. Callers must treat this exactly like [`Self::NotUnique`].
    Unproven,
}

/// Streaming accumulator for [`DistanceUniqueness`].
///
/// Feed it **every** colliding iteration pair the level enumerated — not just
/// the first witness — and read [`Self::uniqueness`] at the end. [`Self::note`]
/// returns `true` as soon as a second, distinct distance is seen, so a caller
/// walking a large domain can stop early instead of materialising the whole
/// pair set.
#[derive(Debug, Default)]
pub struct DistanceGate {
    first_i: Vec<i64>,
    first_j: Vec<i64>,
    seen_one: bool,
    not_unique: bool,
    /// The first recorded pair that is **cross-iteration** — at least one
    /// level's IV differs between its two ends.
    ///
    /// The F-1 gate's `Unique` arm certifies `first_i`/`first_j`, which is
    /// whatever pair the caller happened to enumerate first — and a walk that
    /// starts at the domain's lower corner routinely records a *same-iteration*
    /// pair first (a collision at `i == j` is a collision like any other). The
    /// B.2 `CarriedDependence` claim (the §9.5 amendment) may not use such a
    /// pair: a same-iteration collision is a loop-*independent* dependence, and
    /// the checker's arm rejects it. Retaining the first cross-iteration pair
    /// separately is what lets a `NotUnique` verdict still carry the existence
    /// claim — and a `NotUnique` verdict always has one, because two distinct
    /// distance vectors cannot both be zero.
    carried_i: Vec<i64>,
    carried_j: Vec<i64>,
    seen_carried: bool,
}

impl DistanceGate {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record one colliding pair `(i, j)`. Returns `true` when the caller can
    /// stop enumerating: a second, different distance vector has been seen.
    pub fn note(&mut self, i: &[i64], j: &[i64]) -> bool {
        // The carried witness is retained from the first pair that qualifies,
        // on every path out of this function — including the early exits, so a
        // caller that stops enumerating the moment the gate answers still has
        // the pair the answer rests on.
        if !self.seen_carried && is_cross_iteration(i, j) {
            self.carried_i = i.to_vec();
            self.carried_j = j.to_vec();
            self.seen_carried = true;
        }
        if self.not_unique {
            return true;
        }
        if !self.seen_one {
            self.first_i = i.to_vec();
            self.first_j = j.to_vec();
            self.seen_one = true;
            return false;
        }
        if i.len() != self.first_i.len() || j.len() != self.first_j.len() {
            // Arity is fixed by the loop's depth; a mismatch is a caller bug
            // and the conservative answer is "not unique".
            self.not_unique = true;
            return true;
        }
        for k in 0..i.len() {
            let (new, old) = match (
                j[k].checked_sub(i[k]),
                self.first_j[k].checked_sub(self.first_i[k]),
            ) {
                (Some(a), Some(b)) => (a, b),
                // An overflowing distance is not a distance this level may
                // certify, and comparing it is not sound either.
                _ => {
                    self.not_unique = true;
                    return true;
                }
            };
            if new != old {
                self.not_unique = true;
                return true;
            }
        }
        false
    }

    /// The first recorded pair, as the witness for a `Unique` verdict.
    pub fn witness(&self) -> Option<(&[i64], &[i64])> {
        if !self.seen_one {
            return None;
        }
        Some((&self.first_i, &self.first_j))
    }

    /// The first recorded pair that is **cross-iteration**, as the witness for
    /// a `CarriedDependence` claim (B.2, the §9.5 amendment).
    ///
    /// `None` when every pair the caller recorded was same-iteration — which,
    /// for a gate whose verdict is [`DistanceUniqueness::NotUnique`], cannot
    /// happen: two distinct distance vectors cannot both be the zero vector, so
    /// the pair that produced the second one is cross-iteration and is
    /// retained here. A gate that recorded nothing, or recorded only
    /// same-iteration pairs (a `Unique` verdict with distance 0), yields
    /// `None` and the caller keeps its abstention.
    pub fn carried_witness(&self) -> Option<(&[i64], &[i64])> {
        if !self.seen_carried {
            return None;
        }
        Some((&self.carried_i, &self.carried_j))
    }

    /// The verdict over the pairs recorded so far. A gate that recorded
    /// nothing has proven nothing, which is [`DistanceUniqueness::Unproven`] —
    /// the caller's own refutation path handles the empty case.
    pub fn uniqueness(&self) -> DistanceUniqueness {
        if self.not_unique {
            DistanceUniqueness::NotUnique
        } else if self.seen_one {
            DistanceUniqueness::Unique
        } else {
            DistanceUniqueness::Unproven
        }
    }
}

/// Whether a pair is **cross-iteration**: at least one level's IV differs
/// between its two ends. A pair that agrees everywhere is a same-iteration
/// (loop-independent) collision, which is not a *carried* dependence.
fn is_cross_iteration(i: &[i64], j: &[i64]) -> bool {
    i.len() == j.len() && i.iter().zip(j.iter()).any(|(a, b)| a != b)
}

/// Floor division, `i128`-widened so no intermediate can overflow.
fn floor_div_i128(a: i64, b: i64) -> Option<i64> {
    if b == 0 {
        return None;
    }
    let (a, b) = (a as i128, b as i128);
    let q = a / b;
    let r = a % b;
    let q = if r != 0 && ((r < 0) != (b < 0)) { q - 1 } else { q };
    i64::try_from(q).ok()
}

/// Ceiling division, `i128`-widened so no intermediate can overflow.
fn ceil_div_i128(a: i64, b: i64) -> Option<i64> {
    if b == 0 {
        return None;
    }
    let (a, b) = (a as i128, b as i128);
    let q = a / b;
    let r = a % b;
    let q = if r != 0 && ((r < 0) == (b < 0)) { q + 1 } else { q };
    i64::try_from(q).ok()
}

/// The integer `t` range implied by `lo <= base + t*s <= hi`, as
/// `(t_min, t_max)` with `None` meaning unbounded. `None` overall means the
/// constraint is unsatisfiable.
fn t_range(lo: i64, hi: i64, base: i64, s: i64) -> Option<(Option<i64>, Option<i64>)> {
    if s == 0 {
        return if lo <= base && base <= hi {
            Some((None, None))
        } else {
            None
        };
    }
    if s > 0 {
        // t >= ceil((lo - base)/s),  t <= floor((hi - base)/s)
        let d_lo = lo.checked_sub(base)?;
        let d_hi = hi.checked_sub(base)?;
        Some((Some(ceil_div_i128(d_lo, s)?), Some(floor_div_i128(d_hi, s)?)))
    } else {
        // s < 0 flips both inequalities:
        //   t <= floor((lo - base)/s),  t >= ceil((hi - base)/s)
        let d_lo = lo.checked_sub(base)?;
        let d_hi = hi.checked_sub(base)?;
        Some((Some(ceil_div_i128(d_hi, s)?), Some(floor_div_i128(d_lo, s)?)))
    }
}

/// The B.2 certificate for M4's closed-form decline: the existence claim,
/// witnessed by a cross-iteration pair of the solution line the exact solver
/// found. `None` — the caller keeps its bare `Unknown` — when the line holds no
/// such pair, which [`super::m0::carried_dependence_cert`] also enforces on the
/// witness it is given.
fn m4_carried_cert(
    loop_: &Loop,
    p: usize,
    q: usize,
    particular: (i64, i64),
    ip: i64,
    iq: i64,
    lo_p: i64,
    hi_p: i64,
    lo_q: i64,
    hi_q: i64,
) -> Option<Certificate> {
    let (i, j) = cross_iteration_pair(particular, ip, iq, lo_p, hi_p, lo_q, hi_q)
        .unwrap_or(particular);
    super::m0::carried_dependence_cert(loop_, (p, q), "M4", &[i], &[j])
}

/// A **cross-iteration** colliding pair of a depth-1 affine pair over the
/// closed boxes, or `None` when every collision it has is same-iteration.
///
/// The colliding pairs are the integer points of one line,
/// `particular + t·(si, sj)`, and the in-box ones form a contiguous run of it.
/// The exact solver hands back *a* point of that run, and it is routinely the
/// same-iteration one — the minimal solution of the Diophantine system — which
/// the B.2 `CarriedDependence` claim may not be witnessed by: a collision at
/// `i == j` is loop-*independent*, and the checker's arm refuses it. So the run
/// is walked for a point whose two components differ.
///
/// A `NotUnique` verdict guarantees one exists: two distinct distance vectors
/// cannot both be the zero vector, so the run holds a point with `j - i != 0`.
/// The walk reads the run's two ends off the same `t_range` arithmetic
/// [`depth1_unique_distance`] proves uniqueness with, so the witness and the
/// verdict cannot disagree about which pairs exist.
fn cross_iteration_pair(
    particular: (i64, i64),
    ip: i64,
    iq: i64,
    lo_p: i64,
    hi_p: i64,
    lo_q: i64,
    hi_q: i64,
) -> Option<(i64, i64)> {
    let (i0, j0) = particular;
    if i0 != j0 {
        return Some((i0, j0));
    }
    // The line's direction: the homogeneous solutions of `ip·Δi - iq·Δj = 0`.
    let (si, sj) = match (ip == 0, iq == 0) {
        // Both subscripts constant, or only `j`'s: `i` is free.
        (true, true) | (true, false) => (1i64, 0i64),
        // `i` is pinned by its own coefficient; `j` is free.
        (false, true) => (0, 1),
        (false, false) => {
            let g = crate::decide::gcd_i64(ip, iq);
            (iq / g, ip / g)
        }
    };
    let (i_span, j_span) = match (t_range(lo_p, hi_p, i0, si), t_range(lo_q, hi_q, j0, sj)) {
        (Some(a), Some(b)) => (a, b),
        _ => return None,
    };
    let t_min = match (i_span.0, j_span.0) {
        (Some(a), Some(b)) => a.max(b),
        (Some(a), None) => a,
        (None, Some(b)) => b,
        (None, None) => return None,
    };
    let t_max = match (i_span.1, j_span.1) {
        (Some(a), Some(b)) => a.min(b),
        (Some(a), None) => a,
        (None, Some(b)) => b,
        (None, None) => return None,
    };
    if t_min > t_max {
        return None;
    }
    // `i - j` is affine in `t` with a non-zero slope exactly when the distance
    // is not unique, so at least one end of the run carries a non-zero
    // distance — which is what "cross-iteration" means.
    for t in [t_min, t_max] {
        let i = i0.checked_add(si.checked_mul(t)?)?;
        let j = j0.checked_add(sj.checked_mul(t)?)?;
        if i != j {
            return Some((i, j));
        }
    }
    None
}

/// F-1: is the dependence distance of a depth-1 affine pair **unique**?
///
/// The pair collides exactly where `ip*i + op_ == iq*j + oq_`, over the closed
/// boxes `i in [lo_p, hi_p]` and `j in [lo_q, hi_q]`; the distance set is
/// `{ j - i }` over those pairs. `Some(true)` means the set is a single
/// vector, `Some(false)` that it has two or more, and `None` that it is empty.
///
/// The proof is by construction rather than by search, so it costs O(1)
/// arithmetic and needs no enumeration cap. The integer solutions of the
/// single equation `ip*i - iq*j = rhs` form the coset
/// `(i0, j0) + t*(iq/g, ip/g)` with `g = gcd(|ip|, |iq|)`; intersecting that
/// line with the two boxes gives one integer interval for `t`. The distance
/// along it is `(j0 - i0) + t*(ip - iq)/g`, which is constant when
/// `ip == iq` and strictly monotonic otherwise — so the set has one element
/// exactly when the `t` interval does.
///
/// The degenerate `ip == iq == 0` shape (both accesses name one fixed
/// location) is not a line: every pair in the box collides, and the distance
/// set is the whole Minkowski difference of the two boxes.
///
/// Public because M0's Fourier-Motzkin stage (`decide::m0`, Stages 7/8/9) needs
/// exactly this proof: it hands back *one* witness, and the only way to certify
/// that witness's distance as *the* distance without enumerating past the
/// module caps (AGENTS.md §5.2) is this closed form. The signature and the
/// arithmetic are unchanged — only the visibility is.
pub fn depth1_unique_distance(
    ip: i64,
    op_: i64,
    iq: i64,
    oq: i64,
    lo_p: i64,
    hi_p: i64,
    lo_q: i64,
    hi_q: i64,
) -> Option<bool> {
    let rhs = oq.checked_sub(op_)?;
    let g = crate::decide::gcd_i64(ip, iq);
    if g == 0 {
        // Both indices are zero: both locations are constants.
        if rhs != 0 {
            return None;
        }
        // Every (i, j) in the box collides. The distance set of two contiguous
        // integer boxes is the contiguous interval [lo_q - hi_p, hi_q - lo_p].
        let low = lo_q.checked_sub(hi_p)?;
        let high = hi_q.checked_sub(lo_p)?;
        return Some(low == high);
    }

    // A particular solution of ip*i - iq*j = rhs, if one exists.
    let (i0, j0) = depth1_particular(ip, iq, rhs)?;

    let si = iq / g; // step of i along the solution line
    let sj = ip / g; // step of j along the solution line

    let i_bounds = t_range(lo_p, hi_p, i0, si)?;
    let j_bounds = t_range(lo_q, hi_q, j0, sj)?;

    // Intersect the two t intervals (None = unbounded on that side).
    let t_min = match (i_bounds.0, j_bounds.0) {
        (Some(a), Some(b)) => a.max(b),
        (Some(a), None) => a,
        (None, Some(b)) => b,
        (None, None) => i64::MIN,
    };
    let t_max = match (i_bounds.1, j_bounds.1) {
        (Some(a), Some(b)) => a.min(b),
        (Some(a), None) => a,
        (None, Some(b)) => b,
        (None, None) => i64::MAX,
    };
    if t_min > t_max {
        return None;
    }

    // d(t) = (j0 - i0) + t*(sj - si): constant iff ip == iq.
    let slope = (sj as i128) - (si as i128);
    if slope == 0 {
        return Some(true);
    }
    // Strictly monotonic, so distinct t give distinct distances.
    Some(t_min == t_max)
}

/// One integer solution of `ip*i - iq*j = rhs`, or `None` when there is none.
/// Assumes not both of `ip`, `iq` are zero.
fn depth1_particular(ip: i64, iq: i64, rhs: i64) -> Option<(i64, i64)> {
    // Reduce to a*x + b*y = c with a = ip, b = -iq.
    let (a, b, c) = (ip as i128, -(iq as i128), rhs as i128);
    let g = crate::decide::gcd_i64(ip, iq) as i128;
    if c % g != 0 {
        return None;
    }
    let (a, b, c) = (a / g, b / g, c / g);
    // Extended Euclid on (a, b) gives x, y with a*x + b*y = 1.
    let (x, y) = ext_gcd(a, b)?;
    let i = x.checked_mul(c)?;
    let j = y.checked_mul(c)?;
    if i < i64::MIN as i128 || i > i64::MAX as i128 || j < i64::MIN as i128 || j > i64::MAX as i128
    {
        return None;
    }
    Some((i as i64, j as i64))
}

/// `(x, y)` with `a*x + b*y = gcd(a, b)` for a **positive** gcd, or `None` if
/// both inputs are zero. The sign is normalized: the extended Euclid loop
/// above can land on `-gcd`, and a caller that divides by it would flip the
/// particular solution's sign.
fn ext_gcd(a: i128, b: i128) -> Option<(i128, i128)> {
    let (mut old_r, mut r) = (a, b);
    let (mut old_s, mut s) = (1i128, 0i128);
    let (mut old_t, mut t) = (0i128, 1i128);
    while r != 0 {
        let q = old_r / r;
        let tmp = old_r - q * r;
        old_r = r;
        r = tmp;
        let tmp = old_s - q * s;
        old_s = s;
        s = tmp;
        let tmp = old_t - q * t;
        old_t = t;
        t = tmp;
    }
    if old_r == 0 {
        return None;
    }
    if old_r < 0 {
        old_r = -old_r;
        old_s = -old_s;
        old_t = -old_t;
    }
    Some((old_s, old_t))
}

// ============================================================================
// Constant propagation wiring (Phase 4 §2.1)
// ============================================================================

/// Demonstrate that constant_prop is wired: if any scalars are proven
/// constant, we could use them for guard folding in the future.
/// For now, this is a no-op that shows the data flow works.
#[allow(unused)]
fn const_prop_demo(const_prop: &Option<ConstPropResult>, chains: &crate::fud::FudChains) {
    if let Some(res) = const_prop {
        // In the future, we could iterate over scalar ops and check if
        // any are AbsVal::Const(c), then use those constants to fold
        // guards that reference those scalars.
        // For now, just verify the analysis ran.
        let _constants_found = res.value.values().any(|v| matches!(v, AbsVal::Const(_)));
    }
}

/// Fold `Access.expr` strings using constants from `ConstPropResult`.
///
/// The frontend may produce `Access.expr` containing scalar variable names
/// (e.g., `"(i << 1) + s"` where `s` is a scalar). If constant propagation
/// proves `s = 5`, we substitute and re-normalize to affine `index`/`offset`.
///
/// Returns `true` if any access was modified.
fn fold_access_exprs_with_constants(
    loop_: &mut Loop,
    const_prop: &ConstPropResult,
    cfg: &CFG,
    chains: &crate::fud::FudChains,
) -> bool {
    // Build the OpGraph to map OpId -> scalar variable name
    let op_graph = crate::fud::induct::build_op_graph(cfg, &chains.chain);

    // Build map: scalar variable name -> constant value
    // We look at definition ops (not φ-nodes) that have a constant value
    // and map them to their variable name.
    let mut const_map: std::collections::HashMap<String, i64> = std::collections::HashMap::new();

    for op_id in 0..op_graph.n_defs {
        if let Some(AbsVal::Const(c)) = const_prop.value.get(&OpId(op_id)) {
            let var_idx = op_graph.op_var[op_id];
            if var_idx < cfg.vars.len() {
                let var_name = &cfg.vars[var_idx].name;
                // Skip IVs - they're not really "constant" in the folding sense
                if var_idx >= loop_.ivs.len() {
                    const_map.insert(var_name.clone(), *c);
                }
            }
        }
    }

    // Also check φ-nodes that are proven constant
    for op_id in op_graph.n_defs..op_graph.n_defs + op_graph.n_phis {
        if let Some(AbsVal::Const(c)) = const_prop.value.get(&OpId(op_id)) {
            let var_idx = op_graph.op_var[op_id];
            if var_idx < cfg.vars.len() {
                let var_name = &cfg.vars[var_idx].name;
                if var_idx >= loop_.ivs.len() {
                    const_map.insert(var_name.clone(), *c);
                }
            }
        }
    }

    if const_map.is_empty() {
        return false;
    }

    // Now fold each access's expr
    let mut modified = false;
    for access in &mut loop_.body {
        if let Some(expr_str) = &access.expr {
            // Try to substitute constants and re-parse
            let folded_expr = substitute_constants(expr_str, &const_map);
            if folded_expr != *expr_str {
                // Try to re-normalize the folded expression
                if let Some(parsed) = crate::decide::m2g::parse_expr(&folded_expr) {
                    let ivs = &loop_.ivs;
                    if let Some((coeffs, offset)) = crate::decide::m2g::to_affine_strict(&parsed, ivs) {
                        // Successfully normalized! Update the access.
                        access.index = coeffs;
                        access.offset = crate::ir::OffsetValue::Const(offset);
                        access.expr = None; // Clear since we've normalized
                        modified = true;
                    }
                }
            }
        }
    }

    modified
}

/// Substitute known constant values for variable names in an expression string.
fn substitute_constants(expr: &str, const_map: &std::collections::HashMap<String, i64>) -> String {
    let mut result = String::with_capacity(expr.len());
    let mut i = 0;
    let chars: Vec<char> = expr.chars().collect();

    while i < chars.len() {
        let c = chars[i];
        if c.is_alphabetic() || c == '_' {
            // Parse identifier
            let start = i;
            while i < chars.len() && (chars[i].is_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            let ident: String = chars[start..i].iter().collect();
            if let Some(&val) = const_map.get(&ident) {
                result.push_str(&val.to_string());
            } else {
                result.push_str(&ident);
            }
        } else {
            result.push(c);
            i += 1;
        }
    }
    result
}

// ============================================================================
// IV narrowing
// ============================================================================

/// Narrow `base` IVs by intersecting with every constraint in `guards`.
/// Returns `Some(narrowed)` if the resulting domain is non-empty on every
/// IV, `None` if any IV's domain becomes empty (or a constraint is out of
/// range / arithmetic overflows).
///
/// F-8: the narrowing arithmetic is done in *exclusive-upper* space, so it
/// starts from the IV's **effective** exclusive bound (`Le` admits `upper`
/// itself) and re-encodes the result as `Lt` — the encoding every other
/// producer in this crate emits, the one `m0-check`'s bounds check reads
/// (`i[k] < ivs[k].upper`), and the one `m0::decide`'s own walks expect.
/// Keeping the base `bound_op` while storing an exclusive bound in `upper`
/// would describe a domain one iteration wider than the guard leaves.
fn narrow_ivs(base: &[IV], guards: &[&Guard]) -> Option<Vec<IV>> {
    let mut ivs = base.to_vec();
    // The lattice each level's narrowed domain must stay on: the ORIGINAL
    // lower and step. The narrowing below only ever raises `lower` and drops
    // `upper`, and the lattice is the original's — a narrowed `lower` that is
    // not on it would describe a shifted set of iterations.
    let lattices: Vec<(i64, i64)> = base.iter().map(|iv| (iv.lower, iv.step)).collect();
    for g in guards {
        for c in &g.constraints {
            if c.iv >= ivs.len() {
                return None;
            }
            let iv = &mut ivs[c.iv];
            let hi = super::m0::effective_exclusive_upper(iv)?;
            match c.op {
                CmpOp::Lt => iv.upper = hi.min(c.bound),
                CmpOp::Le => {
                    let ub = c.bound.checked_add(1)?;
                    iv.upper = hi.min(ub);
                }
                CmpOp::Gt => {
                    let lb = c.bound.checked_add(1)?;
                    iv.lower = iv.lower.max(lb);
                }
                CmpOp::Ge => iv.lower = iv.lower.max(c.bound),
            }
            // `upper` now holds the effective exclusive bound.
            iv.bound_op = CmpOp::Lt;
        }
    }
    for (k, iv) in ivs.iter_mut().enumerate() {
        // The narrowed lower end must sit on the loop's own lattice. A guard
        // narrows to an interval whose lower end is generally NOT a lattice
        // point (`lower = -2, step = 3`, guard `i >= 0` leaves `lo = 0`, a
        // value the loop never assigns), and a walk from there visits phantom
        // iterations while missing real ones — the same off-lattice reading
        // `allowed_ivs_for` had, here on the narrow-and-delegate path.
        // `m0-check`'s `executing_iterations` snaps the same way.
        let (origin, step) = lattices[k];
        let lo = super::m0::snap_up_to_lattice(origin, step, iv.lower)?;
        iv.lower = lo;
        // Empty domain on any IV → pair never co-executes.
        if iv.lower >= iv.upper {
            return None;
        }
    }
    Some(ivs)
}

/// Public re-export for checker-side re-application (H-3).
pub fn narrow(loop_: &Loop, p: usize, q: usize) -> Option<Loop> {
    let (gp, gq) = guards_of(loop_, p, q);
    let mut all_guards: Vec<&Guard> = Vec::new();
    if let Some(g) = gp { all_guards.push(g); }
    if let Some(g) = gq { all_guards.push(g); }

    let narrowed_ivs = match narrow_ivs(&loop_.ivs, &all_guards) {
        Some(v) => v,
        None => return None,
    };
    Some(Loop {
        depth: loop_.depth,
        ivs: narrowed_ivs,
        body: loop_.body.clone(),
        recursion: loop_.recursion.clone(),
        chase: loop_.chase.clone(),
        assertions: vec![],
        scalars: vec![],
        stmts: None, atomics: vec![],
    })
}

/// Collect the guards on the two accesses of interest, ignoring `None`.
fn guards_of(loop_: &Loop, p: usize, q: usize) -> (Option<&Guard>, Option<&Guard>) {
    (loop_.body[p].guard.as_ref(), loop_.body[q].guard.as_ref())
}

/// The half-open range `[lo, hi)` a guard leaves on `base`, in the loop's own
/// coordinates — the single narrowing rule [`guard_range`], [`allowed_ivs_for`]
/// and [`guarded_domain`] all read, so the interval form, the walk and the
/// budget count cannot disagree about which iterations exist.
///
/// Two properties the fuzzer's `Guard` population forced:
///
/// * `hi` starts from the IV's **effective** exclusive bound (F-8: `Le`
///   admits `upper` itself), so a guard on a `Le` loop narrows the real
///   domain rather than one iteration short of it;
/// * `lo` is snapped up onto the lattice `lower + k*step` the loop really
///   visits. A guard narrows to an interval whose lower end need not be a
///   lattice point (`lower = 0, step = 2`, guard `i >= 1` leaves `lo = 1`),
///   and walking from there visits phantom iterations while missing real
///   ones — the off-lattice walk that produced wrong `Exact` verdicts on
///   stepped guarded nests. `m0-check`'s `executing_iterations` snaps the
///   same way before it enumerates.
///
/// `None` when the guard empties the domain, the step is non-positive (the
/// loop runs no iteration), or arithmetic overflows.
fn narrowed_bounds(base: &IV, guard: Option<&Guard>, iv_idx: usize) -> Option<(i64, i64)> {
    if base.step <= 0 {
        return None;
    }
    // Tracked in *exclusive*-upper space and only converted at the end:
    // `Le bound` caps the exclusive upper at `bound + 1`, which is the
    // inclusive `bound`. Doing the arithmetic in inclusive space would
    // silently widen the range by one iteration and hand the solver a
    // collision at an iteration the loop never reaches.
    let mut lo = base.lower;
    let mut hi = super::m0::effective_exclusive_upper(base)?;
    if let Some(g) = guard {
        for c in &g.constraints {
            if c.iv != iv_idx {
                continue;
            }
            match c.op {
                CmpOp::Lt => hi = hi.min(c.bound),
                CmpOp::Le => hi = hi.min(c.bound.checked_add(1)?),
                CmpOp::Gt => lo = lo.max(c.bound.checked_add(1)?),
                CmpOp::Ge => lo = lo.max(c.bound),
            }
        }
    }
    if lo >= hi {
        return None;
    }
    // Snap the lower end up onto the loop's own lattice.
    let lo = super::m0::snap_up_to_lattice(base.lower, base.step, lo)?;
    if lo >= hi {
        return None;
    }
    Some((lo, hi))
}

/// The inclusive iteration range a guard leaves on `base`, without enumerating
/// it -- the interval form of [`allowed_ivs_for`], so a wide domain can be
/// handed to the exact integer solver instead of walked.
///
/// `None` when the guard empties the domain or a constraint index is out of
/// range, matching `allowed_ivs_for`'s failure modes.
fn guard_range(base: &IV, guard: Option<&Guard>, iv_idx: usize) -> Option<(i64, i64)> {
    let (lo, hi) = narrowed_bounds(base, guard, iv_idx)?;
    // `hi > lo >= lower`, so the subtraction cannot underflow.
    Some((lo, hi - 1))
}

/// Whether `m0-check` can re-prove an M4 absence claim *without* enumerating
/// the pair.
///
/// `refutation_holds` settles a depth-1, unit-step, plain-affine pair in closed
/// form (`no_collision_closed_form`): the collision condition is one linear
/// Diophantine equation whose solution line each range clips to an interval, so
/// solvability is four integer comparisons and no domain-size budget applies.
/// Any wider shape — a `range` or `indirect` subscript, a multi-coefficient
/// index, a deeper or stepped nest — makes that arm bail out, and the checker
/// then re-proves by enumeration inside its own budget.
///
/// This mirrors the checker's *fragment*, not its budget: the caps themselves
/// live in [`super::m0::refutation_fits_checker_budget`], which is the single
/// place they are stated. Knowing which side of the line a shape falls on is
/// what keeps the budget check from declining certificates the checker confirms
/// for free.
fn closed_form_refutable(loop_: &Loop, p: usize, q: usize) -> bool {
    if loop_.depth != 1 || loop_.ivs.len() != 1 || loop_.ivs[0].step != 1 {
        return false;
    }
    for a in [&loop_.body[p], &loop_.body[q]] {
        if !matches!(a.index_kind, IndexKind::Affine)
            || a.range.is_some()
            || a.indirect.is_some()
            || a.index.len() != 1
        {
            return false;
        }
    }
    true
}

/// M4's exact integer decision: solve the collision equation together with both
/// guarded ranges as one mixed integer system.
///
/// The pair of accesses collides exactly when
///
/// ```text
///     ip·i - iq·j = oq - op        with  lo_p <= i <= hi_p,  lo_q <= j <= hi_q
/// ```
///
/// which is `A·x = b`, `C·x <= d` in four inequalities.
/// [`crate::solver::integer::solve_integer_mixed`] settles it over the
/// integers: the equation is reduced by Hermite normal form, whose divisibility
/// test is decisive, and the box is decided by integer Fourier-Motzkin. So a
/// `NoSolution` here is a *proof* that no guarded iteration pair collides --
/// the conclusion the enumeration below reaches only after walking up to
/// `CAP`×`CAP` pairs, and it never reaches at all once the domain is larger.
///
/// Returns `None` to mean "the exact solver did not decide", in which case the
/// caller falls through to the enumeration path. Also returns `None` for a
/// non-unit step: the guard leaves a sublattice `{lo + k·step}`, not an
/// interval, and a box relaxation over it could report a collision at an
/// iteration the loop never reaches.
fn decide_exact(
    loop_: &Loop,
    p: usize,
    q: usize,
    vals_p: (i64, i64),
    vals_q: (i64, i64),
    ip: i64,
    iq: i64,
    op_: i64,
    oq: i64,
) -> Option<(Decision, Option<Certificate>)> {
    let (lo_p, hi_p) = vals_p;
    let (lo_q, hi_q) = vals_q;
    if loop_.ivs[0].step != 1 || loop_.depth != 1 {
        return None;
    }
    let diff = oq.checked_sub(op_)?;

    // A·x = b over x = (i, j).
    let a = crate::solver::inverse::Matrix::from_rows(&[vec![ip, -iq]])?;
    let b = [diff];
    // C·x <= d: the two guarded ranges.
    let c = crate::solver::inverse::Matrix::from_rows(&[
        vec![1, 0],
        vec![-1, 0],
        vec![0, 1],
        vec![0, -1],
    ])?;
    let d = [hi_p, -lo_p, hi_q, -lo_q];

    match crate::solver::integer::solve_integer_mixed(&a, &b, &c, &d) {
        crate::solver::integer::IntSolveResult::Solutions { particular, .. } => {
            let (i, j) = (particular[0], particular[1]);
            // Re-check the collision and the ranges from scratch: the solver is
            // trusted, but a certificate must stand on its own arithmetic.
            let loc_p = ip.checked_mul(i)?.checked_add(op_)?;
            let loc_q = iq.checked_mul(j)?.checked_add(oq)?;
            if loc_p != loc_q || i < lo_p || i > hi_p || j < lo_q || j > hi_q {
                return None;
            }
            // F-1: the solver hands back *a* witness. Certify the distance only
            // when it is *the* distance, which this shape proves in closed form
            // (see `depth1_unique_distance`). `Some(false)` is a definitive
            // "more than one distance", so it degrades to Unknown; `None` means
            // the closed form found no colliding pair at all, which disagrees
            // with the solver — decline and let the enumeration path below
            // settle it rather than guessing which of the two is right.
            match depth1_unique_distance(ip, op_, iq, oq, lo_p, hi_p, lo_q, hi_q) {
                Some(true) => {}
                Some(false) => {
                    // B.2 (the §9.5 amendment): the decline keeps the fact the
                    // closed form did prove — a colliding pair exists. The
                    // witness must be cross-iteration, and the solver's
                    // particular solution routinely is not, so the solution
                    // line is walked for one that is.
                    return Some((
                        Decision::Unknown(
                            "M4: dependence distance is not unique (F-1)".into(),
                        ),
                        m4_carried_cert(loop_, p, q, (i, j), ip, iq, lo_p, hi_p, lo_q, hi_q),
                    ))
                }
                None => return None,
            }
            // F-8: a witness on the `Le` boundary is sound but uncheckable
            // — `m0-check`'s bounds test reads `i[k] < ivs[k].upper` — so
            // the level declines rather than emit a refused certificate.
            if super::m0::witness_on_le_boundary(loop_, &[i], &[j]) {
                return Some((super::m0::le_boundary_decline("M4"), None));
            }
            let dist = vec![j - i];
            let cert = Certificate {
                level: "M4".into(),
                loop_hash: loop_.hash(),
                pair: (p, q),
                claim: Claim::Exact(dist.clone()),
                witness: Witness::IntSolution {
                    i: vec![i],
                    j: vec![j],
                },
                checker: "m0-check-v1".into(),
            };
            Some((Decision::Exact(dist), Some(cert)))
        }
        crate::solver::integer::IntSolveResult::NoSolution => {
            // Proven: no guarded pair collides. The certificate keeps M4's
            // existing UnsatProof shape.
            //
            // F-6: `m0-check` re-proves this absence in closed form for exactly
            // the shape decided here — a depth-1, unit-step, plain-affine pair,
            // which `no_collision_closed_form` settles with one Diophantine
            // equation and four integer comparisons, at any domain size. A pair
            // carrying a `range` or an `indirect` has a subscript that
            // expression does not model, so the checker falls through to
            // `no_dependence_by_enumeration` and refuses a walk past its own
            // budget. Only that case is gated: applying the budget blindly
            // would decline refutations the checker confirms for free.
            if !closed_form_refutable(loop_, p, q)
                && !super::m0::refutation_fits_checker_budget(loop_, p, q)
            {
                return Some((
                    Decision::Unknown(
                        "M4: refutation exceeds the checker's enumeration budget".into(),
                    ),
                    None,
                ));
            }
            let cert = Certificate {
                level: "M4".into(),
                loop_hash: loop_.hash(),
                pair: (p, q),
                claim: Claim::None,
                witness: Witness::UnsatProof {
                    constraints: vec![CConstraint {
                        coeffs: vec![0; loop_.depth],
                        constant: -1,
                    }],
                },
                checker: "m0-check-v1".into(),
            };
            Some((Decision::None, Some(cert)))
        }
        crate::solver::integer::IntSolveResult::Unknown => {
            // Fallback for square matrices: try rational inverse directly.
            // This handles non-unimodular matrices where HNF fails but a rational
            // solution exists and happens to be integral.
            if a.rows == a.cols {
                if let Some((num, den)) = invert_rational(&a) {
                    // x = A^-1 * b = (num/den) * b
                    // Check if each component is integral
                    let mut particular = Vec::with_capacity(a.rows);
                    for i in 0..a.rows {
                        for j in 0..a.cols {
                            // num[i][j] / den[i][j] * b[j]
                            // = (num[i][j] * b[j]) / den[i][j]
                            let num_val = num.get(i, j) as i128 * b[j] as i128;
                            let den_val = den.get(i, j) as i128;
                            if den_val == 0 || num_val % den_val != 0 {
                                return None;
                            }
                            let val = num_val / den_val;
                            if val < i64::MIN as i128 || val > i64::MAX as i128 {
                                return None;
                            }
                            particular.push(val as i64);
                        }
                    }
                    // Verify the solution satisfies the original equation
                    if verifies(&a, &particular, &b)
                        && satisfies_inequalities(&c, &particular, &d)
                    {
                        let (i, j) = (particular[0], particular[1]);
                        let loc_p = ip.checked_mul(i)?.checked_add(op_)?;
                        let loc_q = iq.checked_mul(j)?.checked_add(oq)?;
                        if loc_p != loc_q || i < lo_p || i > hi_p || j < lo_q || j > hi_q {
                            return None;
                        }
                        // F-1: same uniqueness gate as the HNF path above.
                        match depth1_unique_distance(ip, op_, iq, oq, lo_p, hi_p, lo_q, hi_q) {
                            Some(true) => {}
                            Some(false) => {
                                // B.2: as on the HNF path above — the decline
                                // carries the existence claim, witnessed by a
                                // cross-iteration pair of the solution line.
                                return Some((
                                    Decision::Unknown(
                                        "M4: dependence distance is not unique (F-1)".into(),
                                    ),
                                    m4_carried_cert(loop_, p, q, (i, j), ip, iq, lo_p, hi_p, lo_q, hi_q),
                                ))
                            }
                            None => return None,
                        }
                        // F-8: a witness on the `Le` boundary is sound but
                        // uncheckable — see `witness_on_le_boundary`.
                        if super::m0::witness_on_le_boundary(loop_, &[i], &[j]) {
                            return Some((super::m0::le_boundary_decline("M4"), None));
                        }
                        let dist = vec![j - i];
                        let cert = Certificate {
                            level: "M4".into(),
                            loop_hash: loop_.hash(),
                            pair: (p, q),
                            claim: Claim::Exact(dist.clone()),
                            witness: Witness::IntSolution {
                                i: vec![i],
                                j: vec![j],
                            },
                            checker: "m0-check-v1".into(),
                        };
                        return Some((Decision::Exact(dist), Some(cert)));
                    }
                }
            }
            None
        },
    }
}

// ============================================================================
// Public API
// ============================================================================

/// Enumerate the values of IV `k` that satisfy a guard, intersected
/// with the base IV range.
///
/// The walk is [`narrowed_bounds`] materialised: it starts from the
/// lattice-snapped lower end and steps by `base.step`, so it visits exactly
/// the points `lower + k*step` the loop assigns inside the narrowed domain —
/// no phantom iteration off the lattice, and none of the real ones missed.
fn allowed_ivs_for(base: &IV, guard: Option<&Guard>, iv_idx: usize) -> Option<Vec<i64>> {
    let (lo, hi) = narrowed_bounds(base, guard, iv_idx)?;
    let mut vals = Vec::new();
    let mut v = lo;
    while v < hi {
        vals.push(v);
        v = v.checked_add(base.step)?;
    }
    if vals.is_empty() { None } else { Some(vals) }
}

/// The outcome of asking how many iterations an access actually runs on.
enum GuardedDomain {
    /// The guard leaves no iterations: the access never executes.
    Empty,
    /// More iterations than the enumeration budget, or a shape M4 will not
    /// walk (a non-positive step). M4 abstains.
    TooLarge,
    /// Every admissible iteration value, in order.
    Values(Vec<i64>),
}

/// [`allowed_ivs_for`] behind a budget that is checked *before* allocating.
///
/// The raw enumerator is a hazard: its output length is the number of loop
/// iterations, so a guarded loop over `i in [0, 1<<40)` builds a trillion-entry
/// `Vec` and dies in the allocator before any budget can be consulted. Counting
/// from the guard's interval form first turns "too big to walk" into an answer
/// rather than a crash.
fn guarded_domain(base: &IV, guard: Option<&Guard>, iv_idx: usize, cap: i64) -> GuardedDomain {
    // A non-positive step runs no iteration at all. M0's stepped entry
    // answers `Unknown` for the same out-of-contract shape, and a `None`
    // certificate here would be one `m0-check` refuses at the door
    // ("carried loop is malformed"), so the level abstains rather than
    // claims. Checked before the range helper, which reads the step.
    if base.step <= 0 {
        return GuardedDomain::TooLarge;
    }
    let (lo, hi) = match guard_range(base, guard, iv_idx) {
        Some(r) => r,
        None => return GuardedDomain::Empty,
    };
    let step = base.step as i128;
    let count = (hi as i128 - lo as i128) / step + 1;
    if count > cap as i128 {
        return GuardedDomain::TooLarge;
    }
    match allowed_ivs_for(base, guard, iv_idx) {
        Some(v) => GuardedDomain::Values(v),
        None => GuardedDomain::Empty,
    }
}

/// The M4 refutation certificate: `Claim::None` backed by an `UnsatProof`.
///
/// The constraint it carries is deliberately the trivial contradiction; the
/// checker does not read a proof out of it (it re-derives the non-collision from
/// the loop and the access pair), so what the certificate records is the *claim*
/// and the pair it applies to.
///
/// F-6: that re-derivation is free only for the shapes `refutation_holds`
/// settles in closed form — an access whose own guard empties its domain
/// (`never_executes`), which is what the `GuardedDomain::Empty` caller proves and
/// what leaves a zero-length domain the budget check below passes untouched.
/// Every other caller reaches here with a live domain on both sides, so the
/// checker falls through to `no_dependence_by_enumeration` and refuses a walk
/// past its own budget. The budget is therefore checked before the claim is
/// made: an unusable certificate for a correct verdict is still a defect, and
/// `Unknown` is always sound. Raising the checker's cap is not an option
/// (AGENTS.md §5.2).
fn none_certificate(loop_: &Loop, p: usize, q: usize) -> (Decision, Option<Certificate>) {
    if !super::m0::refutation_fits_checker_budget(loop_, p, q) {
        return (
            Decision::Unknown(
                "M4: refutation exceeds the checker's enumeration budget".into(),
            ),
            None,
        );
    }
    (
        Decision::None,
        Some(Certificate {
            level: "M4".into(),
            loop_hash: loop_.hash(),
            pair: (p, q),
            claim: Claim::None,
            witness: Witness::UnsatProof {
                constraints: vec![CConstraint {
                    coeffs: vec![0; loop_.depth],
                    constant: -1,
                }],
            },
            checker: "m0-check-v1".into(),
        }),
    )
}

/// What the per-access absence walk concluded.
enum Absence {
    /// No colliding pair exists in either access's own guarded domain.
    Verified,
    /// A colliding pair exists: the narrow-and-delegate absence is refuted,
    /// exactly as `m0-check` refutes the certificate.
    Refuted,
    /// The absence could not be settled here — another level owns the
    /// subscript, the domain is past the budget, or arithmetic overflowed.
    Unverifiable,
}

/// Every iteration vector on which `access` executes: the loop's lattice per
/// level, narrowed by that access's own guard on that level.
///
/// This is the per-access form of the domain — the one a dependence actually
/// ranges over, since the two sides of a colliding pair sit at *different*
/// iterations. `narrowed_bounds` supplies each level's range, so this walk
/// cannot disagree with `allowed_ivs_for` about which iterations exist.
///
/// `Some(vec![])` means the access never executes — a guard that empties a
/// level (or arithmetic that cannot be carried out, which the caller's budget
/// check declines through the same `effective_exclusive_upper` rule). Either
/// way there is no iteration to collide at. `None` means the domain is past
/// `cap` or the IV is out of contract.
fn per_access_domain(access: &Access, loop_: &Loop, cap: i64) -> Option<Vec<Vec<i64>>> {
    if loop_.ivs.len() != loop_.depth {
        return None;
    }
    let mut levels: Vec<Vec<i64>> = Vec::with_capacity(loop_.depth);
    let mut total: i128 = 1;
    for k in 0..loop_.depth {
        let iv = &loop_.ivs[k];
        if iv.step <= 0 {
            return None;
        }
        let (lo, hi) = match narrowed_bounds(iv, access.guard.as_ref(), k) {
            Some(r) => r,
            // This level's guarded domain is empty, so the access never
            // executes on it at all.
            None => return Some(Vec::new()),
        };
        let mut vals = Vec::new();
        let mut v = lo;
        while v < hi {
            vals.push(v);
            v = v.checked_add(iv.step)?;
        }
        if vals.is_empty() {
            return Some(Vec::new());
        }
        total *= vals.len() as i128;
        if total > cap as i128 {
            return None;
        }
        levels.push(vals);
    }
    // The cartesian product, in the loop's own level order.
    let d = loop_.depth;
    let mut out = Vec::with_capacity(total as usize);
    let mut idx = vec![0usize; d];
    loop {
        out.push(idx.iter().enumerate().map(|(k, &m)| levels[k][m]).collect());
        let mut k = d;
        loop {
            if k == 0 {
                return Some(out);
            }
            k -= 1;
            idx[k] += 1;
            if idx[k] < levels[k].len() {
                break;
            }
            idx[k] = 0;
        }
    }
}

/// Whether the two accesses' own guarded domains hold no colliding pair — the
/// re-derivation `m0-check` performs when it confirms an absence
/// (`no_dependence_by_enumeration`), done producer-side over the same
/// per-access domains.
///
/// The narrow-and-delegate path intersects both guards into one IV set. That
/// is exact for a collision *inside* the intersection, but an absence needs
/// more: a dependence links two different iterations, so access p can collide
/// with access q at an iteration the intersection excludes (disjoint guards
/// with overlapping location ranges, say). Claiming `None` from the
/// intersected domain alone is the unsound direction — it licenses a `Doall`
/// of a loop that really is dependent, and the checker refuses the artifact
/// ("UnsatProof refuted by the loop"). The pair is therefore re-walked per
/// access, and only a verified absence keeps the `None`.
///
/// Budgeted exactly like the checker's own enumeration — 4096 executing
/// iterations per access, `1 << 22` for the pair walk; the caps are the
/// soundness boundary and are not raised here (AGENTS.md §5.2).
fn verify_absence(loop_: &Loop, p: usize, q: usize) -> Absence {
    /// `m0-check`'s per-access domain cap (`no_dependence_by_enumeration`).
    const DOMAIN_CAP: i64 = 4096;
    /// `m0-check`'s pair-walk cap.
    const PAIR_CAP: i128 = 1 << 22;

    // The domains first: an access whose own guarded domain is empty never
    // executes, which refutes every dependence on it whatever its subscript
    // is — the same subscript-independent reading `m0-check`'s `never_executes`
    // arm applies, and the reason a range-carrying pair with an empty guard
    // keeps its `None`.
    let dom_p = match per_access_domain(&loop_.body[p], loop_, DOMAIN_CAP) {
        Some(v) => v,
        None => return Absence::Unverifiable,
    };
    let dom_q = match per_access_domain(&loop_.body[q], loop_, DOMAIN_CAP) {
        Some(v) => v,
        None => return Absence::Unverifiable,
    };
    if dom_p.is_empty() || dom_q.is_empty() {
        return Absence::Verified;
    }
    // Both sides execute, so the absence needs the locations — and only the
    // shapes this level can evaluate from `index`/`offset` qualify. Anything
    // else is the owning level's to decide, and an absence that cannot be
    // re-derived is declined rather than claimed.
    for a in [&loop_.body[p], &loop_.body[q]] {
        if !matches!(a.index_kind, IndexKind::Affine)
            || a.range.is_some()
            || a.indirect.is_some()
            || a.index.len() != loop_.depth
            || a.offset.as_const().is_none()
        {
            return Absence::Unverifiable;
        }
    }
    if (dom_p.len() as i128) * (dom_q.len() as i128) > PAIR_CAP {
        return Absence::Unverifiable;
    }
    let ip = &loop_.body[p].index;
    let iq = &loop_.body[q].index;
    let op_ = match loop_.body[p].offset.as_const() {
        Some(v) => v,
        None => return Absence::Unverifiable,
    };
    let oq = match loop_.body[q].offset.as_const() {
        Some(v) => v,
        None => return Absence::Unverifiable,
    };
    let loc = |index: &[i64], off: i64, iv: &[i64]| -> Option<i64> {
        let mut acc = off;
        for k in 0..loop_.depth {
            acc = index[k].checked_mul(iv[k])?.checked_add(acc)?;
        }
        Some(acc)
    };
    for i in &dom_p {
        let lp = match loc(ip, op_, i) {
            Some(v) => v,
            None => return Absence::Unverifiable,
        };
        for j in &dom_q {
            let lq = match loc(iq, oq, j) {
                Some(v) => v,
                None => return Absence::Unverifiable,
            };
            if lp == lq {
                return Absence::Refuted;
            }
        }
    }
    Absence::Verified
}

/// Fallback for non-affine accesses: intersect both guards and delegate.
/// This is conservative — it can miss dependences when the two accesses
/// have different guards — but it is sound.
///
/// The soundness of the *absence* half of that claim is not free, though: the
/// intersected domain is a subset of each access's own guarded domain, so a
/// `None` drawn from it (including the empty-intersection "no co-execution"
/// case) is only sound once the per-access domains have been walked — see
/// [`verify_absence`]. A collision out there refutes the claim, and
/// `m0-check` refuses the certificate, so the level answers `Unknown`
/// instead of emitting one.
fn decide_via_delegation(loop_: &Loop, p: usize, q: usize) -> (Decision, Option<Certificate>) {
    let (gp, gq) = guards_of(loop_, p, q);
    let mut all_guards: Vec<&Guard> = Vec::new();
    if let Some(g) = gp { all_guards.push(g); }
    if let Some(g) = gq { all_guards.push(g); }

    let narrowed_ivs = match narrow_ivs(&loop_.ivs, &all_guards) {
        Some(v) => v,
        None => {
            // F-6 first: a refutation the checker cannot reach is declined for
            // the budget reason, exactly as `none_certificate` would decline it.
            if !super::m0::refutation_fits_checker_budget(loop_, p, q) {
                return (
                    Decision::Unknown(
                        "M4: refutation exceeds the checker's enumeration budget".into(),
                    ),
                    None,
                );
            }
            // The guards leave no common iteration. That is not by itself an
            // absence proof — a dependence links two *different* iterations —
            // so the per-access walk decides whether `None` stands.
            return match verify_absence(loop_, p, q) {
                Absence::Verified => none_certificate(loop_, p, q),
                _ => (
                    Decision::Unknown(
                        "M4: empty guard intersection, absence not verified per access".into(),
                    ),
                    None,
                ),
            };
        }
    };
    let narrowed = Loop {
        depth: loop_.depth,
        ivs: narrowed_ivs,
        body: loop_.body.clone(),
        recursion: loop_.recursion.clone(),
        chase: loop_.chase.clone(),
        assertions: vec![],
     scalars: vec![], stmts: None, atomics: vec![],};
    let (d, c) = m0::decide(&narrowed, p, q);
    // A `None` from the intersected loop is sound only if the per-access
    // domains hold no collision either; an `Exact` found inside the
    // intersection is a real collision and needs no re-walk.
    if matches!(d, Decision::None)
        && !matches!(verify_absence(loop_, p, q), Absence::Verified)
    {
        return (
            Decision::Unknown(
                "M4: narrowed-domain absence not verified per access".into(),
            ),
            None,
        );
    }
    (d, c.map(|mut cert| {
        cert.level = "M4".into();
        cert.loop_hash = loop_.hash();
        cert.witness = Witness::Rewrite {
            rule: RewriteRule::M4GuardNarrow,
            original: Box::new(loop_.clone()),
            rewritten: Box::new(narrowed),
            inner: Box::new(cert.witness),
        };
        cert
    }))
}

/// M4 entry point — same signature as `m0::decide`.
///
/// For depth-1 affine accesses, M4 decides directly by enumerating
/// each access's guard-filtered IV domain and looking for a location
/// collision. The two domains are tracked separately, which is the
/// correct semantics when only one side has a guard.
///
/// Non-affine accesses fall back to narrow-and-delegate, which is
/// conservative (may miss dependences) but sound.
/// Decide with pre-computed constant propagation results.
/// This is the main entry point when called from the dispatcher.
pub fn decide_with_const_prop(
    loop_: &Loop,
    p: usize,
    q: usize,
    const_prop: Option<ConstPropResult>,
) -> (Decision, Option<Certificate>) {
    let ap = &loop_.body[p];
    let aq = &loop_.body[q];

    let (gp, gq) = guards_of(loop_, p, q);
    if gp.is_none() && gq.is_none() {
        return (Decision::Unknown("M4: no guards".into()), None);
    }

    if loop_.depth != 1 {
        return decide_via_delegation(loop_, p, q);
    }
    if !matches!(ap.index_kind, IndexKind::Affine)
        || !matches!(aq.index_kind, IndexKind::Affine)
    {
        return decide_via_delegation(loop_, p, q);
    }
    // A `range` encoding makes `index`/`offset` stale placeholders whatever
    // `index_kind` says (it defaults to `Affine`): the IR documents the two
    // fields as MUST-NOT-read whenever `Access::range` is `Some(_)`, and the
    // pair is M2b's to decide on the range. Building M4's exact system — or
    // walking its guarded domains — from the placeholders answers for a
    // subscript the program never evaluates, unsound in both directions (a
    // wrong `Exact`, or a wrong `None` licensing a `Doall` of a dependent
    // loop). The delegation path keeps the one subscript-independent question
    // this level can still settle — an empty guarded domain means no
    // co-execution, so `None` — and otherwise hands the pair to M0, whose
    // input-language guard declines the placeholders.
    if ap.range.is_some() || aq.range.is_some() {
        return decide_via_delegation(loop_, p, q);
    }
    if ap.base != aq.base {
        return (Decision::None, None);
    }

    // Offsets must be concrete for M4's exact decision procedure.
    // Validate early before doing any work.
    if ap.offset.as_const().is_none() {
        return (Decision::Unknown("symbolic offset".into()), None);
    }
    if aq.offset.as_const().is_none() {
        return (Decision::Unknown("symbolic offset".into()), None);
    }

    let ip = ap.index[0];
    let iq = aq.index[0];

    let base_iv = &loop_.ivs[0];

    // --- constant propagation ---
    // Use pre-computed constant propagation results from the dispatcher.
    // If not provided, compute it here (fallback for direct calls).
    let (chains_opt, cfg_opt, annotated_opt) = if const_prop.is_some() {
        build_cfg_from_loop(loop_)
            .map(|cfg| {
                let (annotated, chains) = build_fud_chains(&cfg);
                (Some(chains), Some(cfg), Some(annotated))
            })
            .unwrap_or((None, None, None))
    } else {
        // Fallback: compute it here if not provided
        build_cfg_from_loop(loop_)
            .map(|cfg| {
                let (annotated, chains) = build_fud_chains(&cfg);
                let res = constant_prop(&annotated, &chains);
                (Some(chains), Some(cfg), Some(annotated))
            })
            .unwrap_or((None, None, None))
    };

    // Fold constants in Access.expr using constant propagation results
    // This can turn non-affine expressions like "(i << 1) + s" into affine
    // index+offset when constant propagation proves s is constant.
    let mut loop_mut = loop_.clone();
    if let (Some(ref const_prop), Some(ref chains), Some(ref cfg), Some(ref annotated)) =
        (&const_prop, &chains_opt, &cfg_opt, &annotated_opt)
    {
        // Demonstrate the wiring works (no-op for now, but shows data flow)
        const_prop_demo(&Some(const_prop.clone()), chains);

        // Fold constants in access expressions
        let _modified = fold_access_exprs_with_constants(&mut loop_mut, const_prop, cfg, chains);
    }

    // ---------- exact integer path ----------
    // Decide from the guarded *ranges* before materialising either domain.
    // `guard_range` costs nothing on a wide loop, whereas enumerating the
    // iteration values below would build a vector with as many entries as the
    // loop has iterations: on a 2^40-iteration loop that is a trillion-element
    // allocation, and the exact solver that could have answered the question in
    // closed form would never be reached.
    //
    // An empty guarded range is itself the answer -- the access never executes,
    // so no pair involving it can collide -- and must be caught here for the
    // same reason.
    let ap = &loop_mut.body[p];
    let aq = &loop_mut.body[q];
    let ip = ap.index[0];
    let iq = aq.index[0];
    // Re-extract offsets after potential constant folding (they remain constant).
    let op_ = match ap.offset.as_const() {
        Some(v) => v,
        None => return (Decision::Unknown("symbolic offset after folding".into()), None),
    };
    let oq = match aq.offset.as_const() {
        Some(v) => v,
        None => return (Decision::Unknown("symbolic offset after folding".into()), None),
    };
    let base_iv = &loop_mut.ivs[0];

    // A non-positive step runs no iteration: out-of-contract input that
    // `Loop::validate` refuses and `m0::decide_stepped` answers `Unknown`
    // for. A `None` certificate would be one `m0-check` refuses at the door
    // ("carried loop is malformed"), so this level abstains the same way
    // rather than emit an unusable artifact.
    if base_iv.step <= 0 {
        return (
            Decision::Unknown("M4: IV step must be positive".into()),
            None,
        );
    }

    let rp = guard_range(base_iv, gp, 0);
    let rq = guard_range(base_iv, gq, 0);
    match (rp, rq) {
        (Some(rp), Some(rq)) => {
            if let Some(out) = decide_exact(&loop_mut, p, q, rp, rq, ip, iq, op_, oq) {
                return out;
            }
        }
        // Either access never executes under its guard: nothing can collide.
        _ => return none_certificate(&loop_mut, p, q),
    }

    // Beyond this point the exact solver did not decide (a stepped or
    // multi-level loop, or a shape it cannot settle), so walk the pairs. The
    // domains are budgeted *before* being built, so a huge guarded loop is
    // reported as undecided instead of allocating it.
    const CAP: usize = 4096;
    let (vals_p, vals_q) = match (
        guarded_domain(base_iv, gp, 0, CAP as i64),
        guarded_domain(base_iv, gq, 0, CAP as i64),
    ) {
        (GuardedDomain::Values(a), GuardedDomain::Values(b)) => (a, b),
        // Either access never executes under its guard: nothing can collide.
        (GuardedDomain::Empty, _) | (_, GuardedDomain::Empty) => {
            return none_certificate(&loop_mut, p, q)
        }
        _ => return (Decision::Unknown("M4: domain too large".into()), None),
    };

    // F-1: this walk visits every pair of the two guarded domains, so it sees
    // the whole solution set — feed it to the uniqueness gate instead of
    // stopping at the first witness. The gate's early exit keeps the common
    // non-unique shape from walking the rest of the domain.
    let mut gate = DistanceGate::new();
    'outer: for &i in &vals_p {
        let loc_p = match ip.checked_mul(i).and_then(|v| v.checked_add(op_)) {
            Some(v) => v,
            None => continue,
        };
        for &j in &vals_q {
            let loc_q = match iq.checked_mul(j).and_then(|v| v.checked_add(oq)) {
                Some(v) => v,
                None => continue,
            };
            if loc_p == loc_q {
                if gate.note(&[i], &[j]) {
                    break 'outer;
                }
            }
        }
    }

    match gate.uniqueness() {
        // Two or more distances: the certificate would name one of several, so
        // the honest answer is Unknown. B.2 (the §9.5 amendment): the verdict
        // keeps its meaning, and the artifact gains the `CarriedDependence`
        // existence claim the gate's first colliding pair witnesses. The
        // certificate binds to the loop on disk (`loop_`), the loop the
        // checker re-derives the witness against; the witness IVs are the
        // original loop's (the const-prop folding above touches access
        // expressions, never the IVs).
        DistanceUniqueness::NotUnique => (
            Decision::Unknown("M4: dependence distance is not unique (F-1)".into()),
            super::m0::carried_dependence_from_gate(loop_, (p, q), "M4", &gate),
        ),
        // Exactly one distance, witnessed by the first pair that realized it.
        DistanceUniqueness::Unique => {
            let (wi, wj) = gate.witness().expect("a Unique gate recorded a pair");
            // F-8: a witness on the `Le` boundary is sound but uncheckable —
            // see `witness_on_le_boundary`.
            if super::m0::witness_on_le_boundary(loop_, wi, wj) {
                return (super::m0::le_boundary_decline("M4"), None);
            }
            let d = vec![wj[0] - wi[0]];
            let cert = Certificate {
                level: "M4".into(),
                loop_hash: loop_mut.hash(),
                pair: (p, q),
                claim: Claim::Exact(d.clone()),
                witness: Witness::IntSolution { i: wi.to_vec(), j: wj.to_vec() },
                checker: "m0-check-v1".into(),
            };
            (Decision::Exact(d), Some(cert))
        }
        // No collision at all. Emit UnsatProof.
        DistanceUniqueness::Unproven => none_certificate(&loop_mut, p, q),
    }
}

/// Backward-compatible entry point that computes constant propagation internally.
/// Prefer `decide_with_const_prop` when the caller already has the results.
pub fn decide(loop_: &Loop, p: usize, q: usize) -> (Decision, Option<Certificate>) {
    decide_with_const_prop(loop_, p, q, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    // -----------------------------------------------------------------------
    // F-1: the uniqueness gate, checked against brute force
    // -----------------------------------------------------------------------

    /// The ground truth: enumerate the two boxes, collect the distance set.
    fn brute_distance_set(
        ip: i64,
        op_: i64,
        iq: i64,
        oq: i64,
        lo_p: i64,
        hi_p: i64,
        lo_q: i64,
        hi_q: i64,
    ) -> Vec<i64> {
        let mut set: Vec<i64> = Vec::new();
        for i in lo_p..=hi_p {
            for j in lo_q..=hi_q {
                if let (Some(a), Some(b)) = (
                    ip.checked_mul(i).and_then(|v| v.checked_add(op_)),
                    iq.checked_mul(j).and_then(|v| v.checked_add(oq)),
                ) {
                    if a == b {
                        let d = j - i;
                        if !set.contains(&d) {
                            set.push(d);
                        }
                    }
                }
            }
        }
        set
    }

    /// The closed-form prover must agree with enumeration on every shape:
    /// empty set, singleton, and larger.
    fn check_closed_form(
        ip: i64,
        op_: i64,
        iq: i64,
        oq: i64,
        lo_p: i64,
        hi_p: i64,
        lo_q: i64,
        hi_q: i64,
    ) {
        let truth = brute_distance_set(ip, op_, iq, oq, lo_p, hi_p, lo_q, hi_q);
        let got = depth1_unique_distance(ip, op_, iq, oq, lo_p, hi_p, lo_q, hi_q);
        let want: Option<bool> = match truth.len() {
            0 => None,
            1 => Some(true),
            _ => Some(false),
        };
        assert_eq!(
            got, want,
            "ip={} op={} iq={} oq={} boxes=[{},{}]x[{},{}]: truth {:?}",
            ip, op_, iq, oq, lo_p, hi_p, lo_q, hi_q, truth
        );
    }

    #[test]
    fn f1_closed_form_matches_brute_force_over_a_shape_grid() {
        // The grid is deliberately wide: negative and multi-unit coefficients
        // (so the solution line's step is not always 1), zero coefficients on
        // either side, offsets on both sides, and boxes that are single points,
        // symmetric about zero, and far from the origin (so the t-interval
        // arithmetic has to survive large magnitudes).
        let coeffs = [-7i64, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 7, 9];
        let offs = [-9i64, -4, -1, 0, 1, 4, 9, 13];
        let boxes = [
            (-9i64, -9i64),
            (-9, -7),
            (-9, 3),
            (-4, 4),
            (0, 0),
            (0, 1),
            (0, 6),
            (5, 5),
            (5, 11),
            (-100, -95),
            (100, 106),
            (0, 13),
        ];
        let mut cases = 0u64;
        for &ip in &coeffs {
            for &iq in &coeffs {
                for &op_ in &offs {
                    for &oq in &offs {
                        for &(lp, hp) in &boxes {
                            for &(lq, hq) in &boxes {
                                check_closed_form(ip, op_, iq, oq, lp, hp, lq, hq);
                                cases += 1;
                            }
                        }
                    }
                }
            }
        }
        assert!(cases > 1_000_000, "the grid shrank to {} cases", cases);
    }

    #[test]
    fn f1_closed_form_handles_the_documented_shapes() {
        // `A[i] = A[i-1]` over 0..8: every colliding pair sits at distance +1.
        assert_eq!(depth1_unique_distance(1, 0, 1, -1, 0, 7, 0, 7), Some(true));
        // `A[i] = A[2*i]` over 0..8: four distances, so Exact is not warranted.
        assert_eq!(depth1_unique_distance(1, 0, 2, 0, 0, 7, 0, 7), Some(false));
        // `A[i] = A[2*i+1]` over 0..8: distances -1..-4.
        assert_eq!(depth1_unique_distance(1, 0, 2, 1, 0, 7, 0, 7), Some(false));
        // `A[2*i] = A[2*i+1]`: the GCD test refutes it, so the set is empty.
        assert_eq!(depth1_unique_distance(2, 0, 2, 1, 0, 7, 0, 7), None);
        // Both indices zero and the offsets equal: every pair collides.
        assert_eq!(depth1_unique_distance(0, 0, 0, 0, 0, 3, 0, 3), Some(false));
        // ... and over a single point on each side, the distance is unique.
        assert_eq!(depth1_unique_distance(0, 0, 0, 0, 2, 2, 5, 5), Some(true));
        // A one-iteration window pins the distance even at a 2:1 stride ratio.
        assert_eq!(depth1_unique_distance(1, 0, 2, 0, 0, 0, 0, 0), Some(true));
    }

    #[test]
    fn f1_gate_accumulates_the_distance_set() {
        let mut g = DistanceGate::new();
        assert_eq!(g.uniqueness(), DistanceUniqueness::Unproven);
        assert!(g.witness().is_none());

        // First pair: distance (0, 1).
        assert!(!g.note(&[0, 0], &[0, 1]));
        assert_eq!(g.uniqueness(), DistanceUniqueness::Unique);

        // Same distance again: still unique, and the witness is unchanged.
        assert!(!g.note(&[3, 4], &[3, 5]));
        assert_eq!(g.uniqueness(), DistanceUniqueness::Unique);
        assert_eq!(g.witness(), Some((&[0, 0][..], &[0, 1][..])));

        // A different distance: not unique, and note reports "stop".
        assert!(g.note(&[0, 0], &[1, 1]));
        assert_eq!(g.uniqueness(), DistanceUniqueness::NotUnique);

        // Once not unique, every further note says stop.
        assert!(g.note(&[9, 9], &[9, 9]));
        assert_eq!(g.uniqueness(), DistanceUniqueness::NotUnique);
    }

    #[test]
    fn f1_gate_treats_an_overflowing_distance_as_not_unique() {
        let mut g = DistanceGate::new();
        assert!(!g.note(&[i64::MAX], &[i64::MAX]));
        // j - i overflows here, so no distance may be certified.
        assert!(g.note(&[0], &[i64::MIN]));
        assert_eq!(g.uniqueness(), DistanceUniqueness::NotUnique);
    }

    fn iv(name: &str, lo: i64, hi: i64) -> IV {
        IV::new(name, lo, hi, 1)
    }

    fn cmp(iv: usize, op: CmpOp, bound: i64) -> Cmp {
        Cmp { iv, op, bound }
    }

    fn acc(kind: AccessKind, g: Option<Guard>) -> Access {
        Access {
            array_length: None,
            kind,
            base: "A".into(),
            index: vec![1],
            elem_size: 8,
            offset: OffsetValue::Const(0),
            expr: None,
            indirect: None,
            guard: g,
            range: None,
            index_kind: IndexKind::Affine,
        }
    }

    #[test]
    fn narrow_lt() {
        let base = vec![iv("i", 0, 64)];
        let g = Guard { constraints: vec![cmp(0, CmpOp::Lt, 32)] };
        let n = narrow_ivs(&base, &[&g]).unwrap();
        assert_eq!(n[0].lower, 0);
        assert_eq!(n[0].upper, 32);
    }

    #[test]
    fn narrow_le() {
        let base = vec![iv("i", 0, 64)];
        let g = Guard { constraints: vec![cmp(0, CmpOp::Le, 31)] };
        let n = narrow_ivs(&base, &[&g]).unwrap();
        assert_eq!(n[0].upper, 32);
    }

    #[test]
    fn narrow_gt() {
        let base = vec![iv("i", 0, 64)];
        let g = Guard { constraints: vec![cmp(0, CmpOp::Gt, 15)] };
        let n = narrow_ivs(&base, &[&g]).unwrap();
        assert_eq!(n[0].lower, 16);
        assert_eq!(n[0].upper, 64);
    }

    #[test]
    fn narrow_ge() {
        let base = vec![iv("i", 0, 64)];
        let g = Guard { constraints: vec![cmp(0, CmpOp::Ge, 16)] };
        let n = narrow_ivs(&base, &[&g]).unwrap();
        assert_eq!(n[0].lower, 16);
    }

    #[test]
    fn narrow_intersection() {
        let base = vec![iv("i", 0, 64)];
        let g1 = Guard { constraints: vec![cmp(0, CmpOp::Lt, 32)] };
        let g2 = Guard { constraints: vec![cmp(0, CmpOp::Ge, 16)] };
        let n = narrow_ivs(&base, &[&g1, &g2]).unwrap();
        assert_eq!(n[0].lower, 16);
        assert_eq!(n[0].upper, 32);
    }

    #[test]
    fn narrow_empty() {
        let base = vec![iv("i", 0, 64)];
        let g1 = Guard { constraints: vec![cmp(0, CmpOp::Lt, 10)] };
        let g2 = Guard { constraints: vec![cmp(0, CmpOp::Ge, 10)] };
        assert!(narrow_ivs(&base, &[&g1, &g2]).is_none());
    }

    #[test]
    fn narrow_disjoint_upper_lower() {
        let base = vec![iv("i", 0, 64)];
        let g1 = Guard { constraints: vec![cmp(0, CmpOp::Lt, 5)] };
        let g2 = Guard { constraints: vec![cmp(0, CmpOp::Ge, 10)] };
        assert!(narrow_ivs(&base, &[&g1, &g2]).is_none());
    }

    #[test]
    fn narrow_out_of_range_iv_index() {
        let base = vec![iv("i", 0, 64)];
        let g = Guard { constraints: vec![cmp(2, CmpOp::Lt, 10)] };
        assert!(narrow_ivs(&base, &[&g]).is_none());
    }

    #[test]
    fn narrow_multi_iv() {
        let base = vec![iv("i", 0, 64), iv("j", 0, 64)];
        let g = Guard {
            constraints: vec![cmp(0, CmpOp::Lt, 32), cmp(1, CmpOp::Ge, 8)],
        };
        let n = narrow_ivs(&base, &[&g]).unwrap();
        assert_eq!((n[0].lower, n[0].upper), (0, 32));
        assert_eq!((n[1].lower, n[1].upper), (8, 64));
    }

    #[test]
    fn decide_no_guards_returns_unknown() {
        let l = Loop {
            depth: 1,
            ivs: vec![iv("i", 0, 64)],
            body: vec![acc(AccessKind::Write, None), acc(AccessKind::Read, None)],
            recursion: None,
            chase: None,
            assertions: vec![],
         scalars: vec![], stmts: None, atomics: vec![],};
        let (d, _) = decide(&l, 0, 1);
        assert!(matches!(d, Decision::Unknown(_)));
    }

    #[test]
    fn decide_empty_domain_returns_none() {
        let g = Guard { constraints: vec![cmp(0, CmpOp::Lt, 0)] };
        let l = Loop {
            depth: 1,
            ivs: vec![iv("i", 0, 64)],
            body: vec![
                acc(AccessKind::Write, Some(g.clone())),
                acc(AccessKind::Read, Some(g)),
            ],
            recursion: None,
            chase: None,
            assertions: vec![],
         scalars: vec![], stmts: None, atomics: vec![],};
        let (d, cert) = decide(&l, 0, 1);
        assert!(matches!(d, Decision::None));
        assert!(cert.is_some());
        assert_eq!(cert.unwrap().level, "M4");
    }

    #[test]
    fn decide_guarded_intersection_exact() {
        // if (i < 32) A[i] = A[i+1];
        // write guarded i<32, read guarded i<32, both inside [0,64)
        // narrowed to [0,32), M0 sees A[i] = A[i+1] on [0,32) → EXACT -1
        let g = Guard { constraints: vec![cmp(0, CmpOp::Lt, 32)] };
        let l = Loop {
            depth: 1,
            ivs: vec![iv("i", 0, 64)],
            body: vec![
                acc(AccessKind::Write, Some(g.clone())),
                {
                    let mut a = acc(AccessKind::Read, Some(g));
                    a.index = vec![1];
                    a.offset = OffsetValue::Const(1);
                    a
                },
            ],
            recursion: None,
            chase: None,
            assertions: vec![],
         scalars: vec![], stmts: None, atomics: vec![],};
        let (d, cert) = decide(&l, 0, 1);
        match d {
            Decision::Exact(v) => assert_eq!(v, vec![-1]),
            other => panic!("expected Exact, got {:?}", other),
        }
        let cert = cert.expect("cert");
        assert_eq!(cert.level, "M4");
    }

    #[test]
    fn decide_disjoint_guards_none() {
        // if (i < 32) A[i] = 0;  if (i >= 32) A[i] = 1;
        let g1 = Guard { constraints: vec![cmp(0, CmpOp::Lt, 32)] };
        let g2 = Guard { constraints: vec![cmp(0, CmpOp::Ge, 32)] };
        let l = Loop {
            depth: 1,
            ivs: vec![iv("i", 0, 64)],
            body: vec![
                acc(AccessKind::Write, Some(g1)),
                acc(AccessKind::Write, Some(g2)),
            ],
            recursion: None,
            chase: None,
            assertions: vec![],
         scalars: vec![], stmts: None, atomics: vec![],};
        let (d, cert) = decide(&l, 0, 1);
        assert!(matches!(d, Decision::None));
        assert_eq!(cert.unwrap().level, "M4");
    }

    // ================================================================
    // F-6: a refutation is only worth emitting where `m0-check` can
    // re-prove it. `refutation_holds` settles three shapes in closed
    // form — an access whose own guard empties its domain
    // (`never_executes`), a depth-1 unit-step plain-affine pair
    // (`no_collision_closed_form`), and disjoint location bounds
    // (`trusted_location_bound`) — and everything else by walking the
    // pair inside its own budget: 4096 executing iterations per access,
    // `1 << 22` for the pair. A walk past that is refused, so the
    // producer declines instead of writing a certificate its own
    // checker must reject.
    // ================================================================

    /// A depth-1 nest over `[0, hi)` with a guard on each side whose
    /// *intersection* is empty while each side's own domain is the whole
    /// window: the pair never co-executes, so the absence is correct, and
    /// only the checker's budget is in question.
    fn f6_disjoint_guards(hi: i64) -> Loop {
        Loop {
            depth: 1,
            ivs: vec![iv("i", 0, hi)],
            body: vec![
                acc(AccessKind::Write, Some(Guard { constraints: vec![cmp(0, CmpOp::Lt, hi / 2)] })),
                acc(AccessKind::Read, Some(Guard { constraints: vec![cmp(0, CmpOp::Ge, hi / 2)] })),
            ],
            recursion: None,
            chase: None,
            assertions: vec![],
         scalars: vec![], stmts: None, atomics: vec![],}
    }

    #[test]
    fn f6_wide_disjoint_guards_keep_the_claim() {
        // 5000 iterations per side — past the checker's 4096 per-access cap
        // — yet the claim stands: this is a depth-1 unit-step plain-affine
        // pair, which `no_collision_closed_form` settles by clipping the
        // solution line to the two separately narrowed ranges. No domain
        // size is involved, so there is no budget to exceed and the guard
        // must not fire. (`huge_disjoint_guards_decided_without_enumerating`
        // pins the same property at 2^40.)
        let l = f6_disjoint_guards(5000);
        let (d, c) = decide(&l, 0, 1);
        assert!(matches!(d, Decision::None), "got {:?}", d);
        assert_eq!(c.expect("the closed-form refutation keeps its certificate").level, "M4");
        assert!(closed_form_refutable(&l, 0, 1));
    }

    /// A depth-1 pair carrying a `range` subscript, which the checker's
    /// closed-form arm does not model, over a domain past its budget.
    fn f6_ranged_wide() -> Loop {
        Loop {
            depth: 1,
            ivs: vec![iv("i", 0, 3000)],
            body: vec![
                {
                    let mut a = acc(AccessKind::Write, Some(Guard { constraints: vec![cmp(0, CmpOp::Ge, 0)] }));
                    a.index = vec![4];
                    a
                },
                {
                    let mut a = acc(AccessKind::Read, None);
                    a.index = vec![0];
                    a.offset = OffsetValue::Const(1);
                    a.range = Some(RangeExpr::Mod { iv: 0, modulus: 3 });
                    a
                },
            ],
            recursion: None,
            chase: None,
            assertions: vec![],
         scalars: vec![], stmts: None, atomics: vec![],}
    }

    #[test]
    fn f6_wide_ranged_pair_declines() {
        // The write side lands on the even numbers, the read side on
        // {1, 2, 3}, so the refutation is correct — but the checker has
        // no closed-form arm for a range subscript, so it would have to
        // walk 3000 x 3000 = 9M pairs, past its `1 << 22`. Decline.
        //
        // F-7: the decline now happens earlier and for a stronger reason.
        // The read's `range` makes its `index`/`offset` stale placeholders,
        // so M4's input-language guard hands the pair to the delegation path
        // before any system is built from them — the budget question never
        // arises. The F-6 property this test pins (no certificate the checker
        // must refuse) holds a fortiori; the wide domain is kept to show the
        // abstention is not budget-dependent.
        let l = f6_ranged_wide();
        let (d, c) = decide(&l, 0, 1);
        assert!(
            matches!(&d, Decision::Unknown(r) if r.contains("range")),
            "got {:?}",
            d
        );
        assert!(c.is_none(), "a declined claim must carry no certificate");
        assert!(!closed_form_refutable(&l, 0, 1));
    }

    #[test]
    fn f6_narrow_disjoint_guards_keep_the_claim() {
        // The same shape over 64 iterations: the checker can walk it, so
        // the absence is still certified. This is the case the guard must
        // not swallow — and it is what `decide_disjoint_guards_none`
        // above already pins.
        let l = f6_disjoint_guards(64);
        let (d, c) = decide(&l, 0, 1);
        assert!(matches!(d, Decision::None), "got {:?}", d);
        assert_eq!(c.expect("an in-budget refutation keeps its certificate").level, "M4");
    }

    /// A depth-2 nest over `[0, n) x [0, n)` — `n^2` iterations — whose
    /// two guards partition the outer IV, so the intersection is empty.
    fn f6_disjoint_guards_nest(n: i64) -> Loop {
        Loop {
            depth: 2,
            ivs: vec![iv("i", 0, n), iv("j", 0, n)],
            body: vec![
                {
                    let mut a = acc(AccessKind::Write, None);
                    a.index = vec![n, 1];
                    a.guard = Some(Guard { constraints: vec![cmp(0, CmpOp::Lt, n / 2)] });
                    a
                },
                {
                    let mut a = acc(AccessKind::Read, None);
                    a.index = vec![n, 1];
                    a.offset = OffsetValue::Const(1);
                    a.guard = Some(Guard { constraints: vec![cmp(0, CmpOp::Ge, n / 2)] });
                    a
                },
            ],
            recursion: None,
            chase: None,
            assertions: vec![],
         scalars: vec![], stmts: None, atomics: vec![],}
    }

    #[test]
    fn f6_wide_nest_disjoint_guards_decline() {
        // 100 x 100 = 10,000 iterations, past the checker's per-access
        // cap, reached through the narrow-and-delegate path.
        let l = f6_disjoint_guards_nest(100);
        let (d, c) = decide(&l, 0, 1);
        assert!(
            matches!(&d, Decision::Unknown(r) if r.contains("checker's enumeration budget")),
            "got {:?}",
            d
        );
        assert!(c.is_none(), "a declined claim must carry no certificate");
    }

    #[test]
    fn f6_narrow_nest_disjoint_guards_keep_the_claim() {
        // 8 x 8 = 64 iterations: inside the budget, so the absence is
        // still certified through the same path.
        let l = f6_disjoint_guards_nest(8);
        let (d, c) = decide(&l, 0, 1);
        assert!(matches!(d, Decision::None), "got {:?}", d);
        assert_eq!(c.expect("an in-budget refutation keeps its certificate").level, "M4");
    }

    /// A stepped loop over `[0, hi)` with stride 2 — `hi / 2` iterations —
    /// whose exact solver declines (a non-unit step leaves a sublattice)
    /// and whose pair walk finds no collision: an even-stride write
    /// against an odd-offset read.
    fn f6_stepped(hi: i64) -> Loop {
        Loop {
            depth: 1,
            ivs: vec![IV::new("i", 0, hi, 2)],
            body: vec![
                acc(AccessKind::Write, Some(Guard { constraints: vec![cmp(0, CmpOp::Ge, 0)] })),
                {
                    let mut a = acc(AccessKind::Read, Some(Guard { constraints: vec![cmp(0, CmpOp::Ge, 0)] }));
                    a.index = vec![2];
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
    fn f6_wide_stepped_walk_declines() {
        // 4096 iterations per side: inside M4's own 4096 walk cap, but the
        // pair walk is 16.7M — past the checker's `1 << 22`.
        let l = f6_stepped(8192);
        let (d, c) = decide(&l, 0, 1);
        assert!(
            matches!(&d, Decision::Unknown(r) if r.contains("checker's enumeration budget")),
            "got {:?}",
            d
        );
        assert!(c.is_none(), "a declined claim must carry no certificate");
    }

    #[test]
    fn f6_narrow_stepped_walk_keeps_the_claim() {
        // 32 iterations per side: the pair walk is 1024, inside the
        // checker's budget, so the absence is still certified.
        let l = f6_stepped(64);
        let (d, c) = decide(&l, 0, 1);
        assert!(matches!(d, Decision::None), "got {:?}", d);
        assert_eq!(c.expect("an in-budget refutation keeps its certificate").level, "M4");
    }

    /// A wide, plain-affine, guarded pair the checker settles in closed
    /// form: `A[2i] = A[2i+1]` has no integer solution at all, so
    /// `no_collision_closed_form` proves the absence with four integer
    /// comparisons and no domain-size budget applies.
    fn f6_plain_affine_wide() -> Loop {
        Loop {
            depth: 1,
            ivs: vec![iv("i", 0, 5000)],
            body: vec![
                {
                    let mut a = acc(AccessKind::Write, Some(Guard { constraints: vec![cmp(0, CmpOp::Ge, 0)] }));
                    a.index = vec![2];
                    a
                },
                {
                    let mut a = acc(AccessKind::Read, Some(Guard { constraints: vec![cmp(0, CmpOp::Ge, 0)] }));
                    a.index = vec![2];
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
    fn f6_closed_form_refutation_survives_a_wide_domain() {
        // 5000 iterations per side — 25M pairs, far past the checker's
        // pair cap — yet the checker never enumerates: the closed-form
        // arm answers first. Declining here would lose a certificate the
        // checker confirms for free, which is why the budget guard is
        // scoped to the shapes the closed form does not cover.
        let l = f6_plain_affine_wide();
        let (d, c) = decide(&l, 0, 1);
        assert!(matches!(d, Decision::None), "got {:?}", d);
        assert_eq!(c.expect("the closed-form refutation keeps its certificate").level, "M4");
        assert!(closed_form_refutable(&l, 0, 1));
    }

    #[test]
    fn f6_closed_form_refutable_mirrors_the_checkers_fragment() {
        // Plain affine, depth 1, unit step: covered.
        let l = f6_plain_affine_wide();
        assert!(closed_form_refutable(&l, 0, 1));
        // A `range` subscript is not: the checker's closed-form arm bails
        // and the pair is re-proved by enumeration.
        let mut ranged = f6_plain_affine_wide();
        ranged.body[1].range = Some(RangeExpr::Mod { iv: 0, modulus: 4 });
        assert!(!closed_form_refutable(&ranged, 0, 1));
        // A stepped nest is not either.
        let mut stepped = f6_plain_affine_wide();
        stepped.ivs[0] = IV::new("i", 0, 5000, 2);
        assert!(!closed_form_refutable(&stepped, 0, 1));
        // Nor is a deeper one.
        let mut deep = f6_plain_affine_wide();
        deep.depth = 2;
        deep.ivs.push(iv("j", 0, 8));
        deep.body[0].index = vec![1, 0];
        deep.body[1].index = vec![1, 0];
        assert!(!closed_form_refutable(&deep, 0, 1));
    }

    #[test]
    fn f6_budget_matches_the_shared_helper() {
        let wide = f6_disjoint_guards(5000);
        let narrow = f6_disjoint_guards(64);
        assert!(!super::super::m0::refutation_fits_checker_budget(&wide, 0, 1));
        assert!(super::super::m0::refutation_fits_checker_budget(&narrow, 0, 1));
        // The closed-form shape is past the pair budget yet still declined
        // nowhere: the guard is scoped, so the helper's answer is not the
        // whole story.
        let closed = f6_plain_affine_wide();
        assert!(!super::super::m0::refutation_fits_checker_budget(&closed, 0, 1));
    }

    fn guarded(kind: AccessKind, ip: i64, off: i64, g: Option<(&str, i64)>) -> Access {
        acc_with_guard(kind, ip, off, g)
    }

    fn one_guarded_loop(
        w: (i64, i64, Option<(&str, i64)>),
        r: (i64, i64, Option<(&str, i64)>),
        upper: i64,
    ) -> Loop {
        Loop {
            depth: 1,
            ivs: vec![iv("i", 0, upper)],
            body: vec![
                guarded(AccessKind::Write, w.0, w.1, w.2),
                guarded(AccessKind::Read, r.0, r.1, r.2),
            ],
            recursion: None,
            chase: None,
            assertions: vec![],
         scalars: vec![], stmts: None, atomics: vec![],}
    }

    /// B.2: M4's closed-form decline carries the existence claim, witnessed by
    /// a **cross-iteration** pair.
    ///
    /// `for (i = 0; i < 8; i++) { if (i < 4) A[2i] = 1; s = A[i]; }` — the
    /// write is guarded to `[0, 4)`, the read is unguarded over `[0, 8)`, and
    /// the colliding pairs are `(i, 2i)` for `i ∈ [0, 4)` at four distances
    /// `{0, 1, 2, 3}`. The exact solver's particular solution is the minimal
    /// one, `(0, 0)` — a *same-iteration* collision, which the
    /// `CarriedDependence` claim may not certify — so the witness is walked
    /// along the solution line to `(3, 6)`, which collides (`2·3 == 6`) and is
    /// carried. `m0-check` re-derives exactly that pair.
    #[test]
    fn the_closed_form_decline_carries_a_carried_dependence_cert() {
        let l = one_guarded_loop((2, 0, Some(("lt", 4))), (1, 0, None), 8);
        let (d, cert) = decide_with_const_prop(&l, 0, 1, None);
        assert!(
            matches!(&d, Decision::Unknown(r) if r.contains("not unique")),
            "got {:?}",
            d
        );
        let c = cert.expect("the decline carries the existence claim");
        assert_eq!(c.level, "M4");
        assert_eq!(c.loop_hash, l.hash());
        assert!(
            matches!(c.claim, Claim::CarriedDependence),
            "got {:?}",
            c.claim
        );
        match &c.witness {
            Witness::IntSolution { i, j } => {
                assert_eq!(i, &vec![3]);
                assert_eq!(j, &vec![6]);
            }
            other => panic!("unexpected witness {:?}", other),
        }
    }

    /// The witness walk finds a cross-iteration pair whenever the line has one,
    /// and refuses to invent one when it does not.
    #[test]
    fn cross_iteration_pair_walks_the_solution_line() {
        // `2i == j` over the boxes: the line through (0, 0) with direction
        // (1, 2); the run inside [0, 3] x [0, 6] is t in [0, 3].
        assert_eq!(cross_iteration_pair((0, 0), 2, 1, 0, 3, 0, 6), Some((3, 6)));
        // A particular solution that is already cross-iteration is kept.
        assert_eq!(cross_iteration_pair((1, 2), 2, 1, 0, 3, 0, 6), Some((1, 2)));
        // A run of one point, same-iteration: nothing to certify.
        assert_eq!(cross_iteration_pair((0, 0), 2, 1, 0, 0, 0, 0), None);
        // `i` pinned, `j` free: the direction is (0, 1), and the run's lower
        // end is the first cross-iteration point on it.
        assert_eq!(cross_iteration_pair((5, 5), 1, 0, 0, 8, 0, 8), Some((5, 0)));
        // Both subscripts constant: `i` is free, `j` is pinned at 2.
        assert_eq!(cross_iteration_pair((2, 2), 0, 0, 0, 8, 2, 2), Some((0, 2)));
    }

    /// A guarded pair whose domains are far larger than the enumeration CAP.
    /// Pre-exact M4 returned `Unknown("domain too large")`; the mixed integer
    /// solver proves the collision outright.
    #[test]
    fn exact_path_decides_beyond_enumeration_cap() {
        // for (i = 0; i < 100000; i++) { if (i >= 50000) A[2i] = 1;
        //                                     s = A[2i + 1]; }
        // Collision needs 2i == 2j + 1 -- odd/even mismatch, provably None.
        let l = one_guarded_loop(
            (2, 0, Some(("ge", 50000))),
            (2, 1, Some(("ge", 50000))),
            100_000,
        );
        let (d, cert) = decide(&l, 0, 1);
        assert!(matches!(d, Decision::None), "got {:?}", d);
        let cert = cert.expect("cert");
        assert_eq!(cert.level, "M4");
        // Proven absence: the checker re-derives this by enumeration, so the
        // witness must be the unsatisfiability form it expects.
        assert!(matches!(cert.claim, Claim::None));
        assert!(matches!(cert.witness, Witness::UnsatProof { .. }));
        assert_eq!(cert.loop_hash, l.hash());
        assert_eq!(cert.pair, (0, 1));
    }

    /// Same shape, but now the equation has a solution deep inside the guarded
    /// domain -- found without walking 50000^2 pairs.
    #[test]
    fn exact_path_finds_far_witness() {
        // A[2i] written for i >= 50000, A[2i + 2] read for i >= 50000:
        // 2p == 2q + 2 => p == q + 1, so the distance the checker must see is 1.
        let l = one_guarded_loop(
            (2, 0, Some(("ge", 50000))),
            (2, 2, Some(("ge", 50000))),
            100_000,
        );
        let (d, cert) = decide(&l, 0, 1);
        let cert = match (d, cert) {
            (Decision::Exact(v), Some(c)) => {
                assert_eq!(v.len(), 1);
                c
            }
            (other, _) => panic!("expected Exact, got {:?}", other),
        };
        // Re-verify everything the checker would: the witness pair collides,
        // both iterations are inside the guarded ranges, and the claimed
        // distance equals j - i. The ranges here are [50000, 99999] on both IVs.
        let (i, j) = match &cert.witness {
            Witness::IntSolution { i, j } => (i[0], j[0]),
            other => panic!("expected IntSolution, got {:?}", other),
        };
        assert!(i >= 50000 && i < 100_000, "i = {i}");
        assert!(j >= 50000 && j < 100_000, "j = {j}");
        assert_eq!(2 * i + 0, 2 * j + 2, "witness locations must collide");
        let Claim::Exact(dist) = &cert.claim else {
            panic!("claim should be Exact");
        };
        assert_eq!(dist[0], j - i);
    }

    /// The guard range must be exactly the enumerated one, inclusive bounds
    /// included: `le B` allows B, `lt B` allows B-1, and both agree with
    /// `allowed_ivs_for` (the enumeration the exact path replaced).
    #[test]
    fn guard_range_matches_enumeration() {
        let mut state: u64 = 0x5_eed_1234;
        for _ in 0..400 {
            let upper = 1 + (xorshift4(&mut state) % 40) as i64;
            let base = iv("i", 0, upper);
            for (op, bname) in [
                (CmpOp::Lt, "lt"),
                (CmpOp::Le, "le"),
                (CmpOp::Gt, "gt"),
                (CmpOp::Ge, "ge"),
            ] {
                for bound in 0..(upper + 3) {
                    let g = Guard {
                        constraints: vec![cmp(0, op, bound)],
                    };
                    let enumerated = allowed_ivs_for(&base, Some(&g), 0);
                    let ranged = guard_range(&base, Some(&g), 0);
                    match (&enumerated, &ranged) {
                        (Some(v), Some((lo, hi))) => {
                            assert_eq!(*lo, *v.first().unwrap(), "{bname} {bound}");
                            assert_eq!(*hi, *v.last().unwrap(), "{bname} {bound}");
                        }
                        (None, None) => {}
                        (a, b) => panic!("mismatch for {bname} {bound}: {:?} vs {:?}", a, b),
                    }
                }
            }
        }
    }

    #[test]
    fn guard_range_refuses_step_and_empty_domain() {
        // A guard that empties the domain yields None, like allowed_ivs_for.
        let base = iv("i", 0, 10);
        let g = Guard {
            constraints: vec![cmp(0, CmpOp::Ge, 10)],
        };
        assert_eq!(guard_range(&base, Some(&g), 0), None);
        // No guard at all: the full inclusive iteration space.
        assert_eq!(guard_range(&base, None, 0), Some((0, 9)));
    }

        fn xorshift4(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    fn acc_with_guard(
        kind: AccessKind, ip: i64, off: i64, guard: Option<(&str, i64)>,
    ) -> Access {
        Access {
            array_length: None,
            kind,
            base: "A".into(),
            index: vec![ip],
            elem_size: 8,
            offset: OffsetValue::Const(off),
            expr: None,
            indirect: None,
            guard: guard.map(|(op, bound)| Guard {
                constraints: vec![Cmp {
                    iv: 0,
                    op: match op {
                        "lt" => CmpOp::Lt,
                        "le" => CmpOp::Le,
                        "gt" => CmpOp::Gt,
                        _ => CmpOp::Ge,
                    },
                    bound,
                }],
            }),
            range: None,
            index_kind: IndexKind::Affine,
        }
    }

    #[test]
    fn fuzz_m4_property() {
        let mut state: u64 = 0x4_abcdef01;
        let mut tested = 0u64;
        let mut unsound = 0u64;
        let mut conservative = 0u64;
        let mut examples: Vec<String> = Vec::new();

        for _ in 0..2000 {
            let ip = match xorshift4(&mut state) % 3 { 0 => 0, 1 => 1, _ => 2 };
            let iq = match xorshift4(&mut state) % 3 { 0 => 0, 1 => 1, _ => 2 };
            let op_ = (xorshift4(&mut state) % 5) as i64 - 2;
            let oq = (xorshift4(&mut state) % 5) as i64 - 2;

            let guard_kind = xorshift4(&mut state) % 5;
            let bound = (xorshift4(&mut state) % 16) as i64;
            let (gq, lo, hi): (Option<(&str, i64)>, i64, i64) = match guard_kind {
                0 => (None, 0, 16),
                1 => (Some(("lt", bound)), 0, 16.min(bound)),
                2 => (Some(("le", bound)), 0, 16.min(bound + 1)),
                3 => (Some(("gt", bound)), 0.max(bound + 1), 16),
                _ => (Some(("ge", bound)), 0.max(bound), 16),
            };
            if lo >= hi { continue; }

            let l = Loop {
                depth: 1,
                ivs: vec![IV::new("i", 0, 16, 1)],
                body: vec![
                    acc_with_guard(AccessKind::Write, ip, op_, None),
                    acc_with_guard(AccessKind::Read,  iq, oq, gq),
                ],
                recursion: None, chase: None, assertions: vec![],
             scalars: vec![], stmts: None, atomics: vec![],};

            let mut wp = std::collections::HashSet::new();
            for i in 0..16 { wp.insert(ip * i + op_); }
            let mut expected_exact = false;
            for j in lo..hi {
                if wp.contains(&(iq * j + oq)) { expected_exact = true; break; }
            }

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
                        "ip={} op={} iq={} oq={} guard={:?} range=[{}, {}) expected_exact={} got={:?}",
                        ip, op_, iq, oq, gq, lo, hi, expected_exact, d
                    ));
                }
            }
        }

        println!("M4 fuzz: tested={} unsound={} conservative={}",
                 tested, unsound, conservative);
        for ex in &examples { println!("  UNSOUND {}", ex); }
        assert_eq!(unsound, 0, "M4 fuzz found {} unsound", unsound);
    }

    /// A guarded loop far too large to walk must be decided, not allocated.
    ///
    /// Regression: the guarded domains used to be materialised as a `Vec` with
    /// one entry per iteration before anything was consulted, so this shape
    /// asked the allocator for a trillion entries and died. Both accesses here
    /// touch disjoint location windows, which the exact path proves in closed
    /// form.
    #[test]
    fn huge_disjoint_guards_decided_without_enumerating() {
        let up = 1i64 << 40;
        let l = Loop {
            depth: 1,
            ivs: vec![IV::new("i", 0, up, 1)],
            body: vec![
                acc_with_guard(AccessKind::Write, 1, 0, Some(("ge", 100))),
                acc_with_guard(AccessKind::Read, 1, 7, Some(("lt", 60))),
            ],
            recursion: None, chase: None, assertions: vec![],
         scalars: vec![], stmts: None, atomics: vec![],};
        let (d, cert) = decide(&l, 0, 1);
        assert!(matches!(d, Decision::None), "got {:?}", d);
        let cert = cert.expect("absence claim needs a certificate");
        assert!(matches!(cert.claim, Claim::None));
        assert!(matches!(cert.witness, Witness::UnsatProof { .. }));
    }

    /// The mirror case on the same enormous domain: the windows do overlap, so
    /// the answer is an exact dependence whose witness lies far outside the
    /// enumeration budget.
    #[test]
    fn huge_overlapping_guards_find_far_witness() {
        let up = 1i64 << 40;
        let l = Loop {
            depth: 1,
            ivs: vec![IV::new("i", 0, up, 1)],
            body: vec![
                acc_with_guard(AccessKind::Write, 1, 0, Some(("lt", 60))),
                acc_with_guard(AccessKind::Read, 1, 7, None),
            ],
            recursion: None, chase: None, assertions: vec![],
         scalars: vec![], stmts: None, atomics: vec![],};
        let (d, cert) = decide(&l, 0, 1);
        let Witness::IntSolution { i, j } = &cert.expect("exact needs a witness").witness else {
            panic!("expected IntSolution witness");
        };
        assert_eq!(i[0], j[0] + 7, "locations must collide");
        match &d {
            Decision::Exact(dist) => assert_eq!(*dist, vec![j[0] - i[0]]),
            other => panic!("expected Exact, got {:?}", other),
        }
    }

    /// A stepped loop is outside the closed-form fragment *and* outside the
    /// enumeration budget. It must abstain promptly rather than try to build
    /// the iteration list.
    #[test]
    fn huge_stepped_domain_abstains() {
        let up = 1i64 << 40;
        let l = Loop {
            depth: 1,
            ivs: vec![IV::new("i", 0, up, 2)],
            body: vec![
                acc_with_guard(AccessKind::Write, 1, 0, Some(("lt", 100_000))),
                acc_with_guard(AccessKind::Read, 1, 7, Some(("ge", 0))),
            ],
            recursion: None, chase: None, assertions: vec![],
         scalars: vec![], stmts: None, atomics: vec![],};
        let (d, cert) = decide(&l, 0, 1);
        assert!(matches!(d, Decision::Unknown(_)), "got {:?}", d);
        assert!(cert.is_none(), "an abstention must not certify anything");
    }

    /// The budgeted domain must agree with the raw enumerator it replaces, in
    /// both the values it returns and the point at which it declines to.
    #[test]
    fn guarded_domain_agrees_with_enumerator() {
        let mut state: u64 = 0x_c0ffee_1234;
        for _ in 0..300 {
            let upper = 1 + (xorshift4(&mut state) % 60) as i64;
            let step = 1 + (xorshift4(&mut state) % 3) as i64;
            let base = IV::new("i", 0, upper, step);
            let (op, _) = [("lt", 0), ("le", 1), ("gt", 2), ("ge", 3)]
                [(xorshift4(&mut state) % 4) as usize];
            let bound = (xorshift4(&mut state) % (upper as u64 + 4)) as i64;
            let g = Guard { constraints: vec![cmp(0, cmpop_of(op), bound)] };

            let cap = 8i64;
            match guarded_domain(&base, Some(&g), 0, cap) {
                GuardedDomain::Empty => {
                    assert!(allowed_ivs_for(&base, Some(&g), 0).is_none(),
                            "empty vs enumerator disagreed at {op} {bound} step {step}");
                }
                GuardedDomain::TooLarge => {
                    let all = allowed_ivs_for(&base, Some(&g), 0).unwrap();
                    assert!(all.len() > cap as usize,
                            "declined a domain of {} <= cap {cap}", all.len());
                }
                GuardedDomain::Values(v) => {
                    let all = allowed_ivs_for(&base, Some(&g), 0).unwrap();
                    assert_eq!(v, all, "values disagreed at {op} {bound} step {step}");
                    assert!(v.len() <= cap as usize);
                }
            }
        }
    }

    fn cmpop_of(name: &str) -> CmpOp {
        match name {
            "lt" => CmpOp::Lt,
            "le" => CmpOp::Le,
            "gt" => CmpOp::Gt,
            _ => CmpOp::Ge,
        }
    }

/// Test that constant propagation folds scalar variables in Access.expr
    /// into affine index/offset before M4 decides.
    #[test]
    fn const_prop_folds_expr_in_m4() {
        // Loop with a scalar variable `s` that gets assigned a constant value
        // and is used in an access expression: A[2*i + s]
        // After constant propagation, `s = 5`, so the expr folds to index [2],
        // offset 5 -- which is what makes the pair decidable at all, because the
        // write's own `index` field is only a placeholder until then.
        let g = Guard { constraints: vec![cmp(0, CmpOp::Lt, 64)] };
        let l = Loop {
            depth: 1,
            ivs: vec![iv("i", 0, 64)],
            body: vec![
                // Write with expr containing scalar `s`
                Access {
    array_length: None,
                    kind: AccessKind::Write,
                    base: "A".into(),
                    index: vec![1],  // placeholder, will be normalized
                    elem_size: 8,
                    offset: OffsetValue::Const(0),
                    expr: Some("2*i + s".into()),
                    indirect: None,
                    guard: Some(g.clone()),
                    range: None,
                    index_kind: IndexKind::Affine,
                },
                // Read with simple affine index, one element off the write's
                // folded offset so the collision has a definite distance.
                Access {
    array_length: None,
                    kind: AccessKind::Read,
                    base: "A".into(),
                    index: vec![2],
                    elem_size: 8,
                    offset: OffsetValue::Const(1),
                    expr: None,
                    indirect: None,
                    guard: Some(g),
                    range: None,
                    index_kind: IndexKind::Affine,
                },
            ],
            recursion: None,
            chase: None,
            assertions: vec![],
            scalars: vec![ScalarVar { name: "s".into(), ty: ScalarTy::I64 }],
            stmts: Some(vec![
                LoopStmt { id: 0, kind: StmtKind::Assign { target: 1, expr: ScalarExpr::Const(5) } },
            ]),
            atomics: vec![],
        };
        // Fold `s = 5` the way the dispatcher does, then hand the result to M4:
        // the folding path only runs when the caller supplies the propagation,
        // and calling `decide` directly leaves the write's index a stale
        // placeholder (which is what the old version of this test did).
        let cfg = build_cfg_from_loop(&l).expect("cfg");
        let (annotated, chains) = build_fud_chains(&cfg);
        let cp = constant_prop(&annotated, &chains);
        let (d, cert) = decide_with_const_prop(&l, 0, 1, Some(cp));
        // The write folds to index [2], offset 5; the read is index [2], offset 1.
        // Collision: 2*i + 5 == 2*j + 1  =>  j - i == 2, and that is the ONLY
        // distance (the solution line has a non-zero slope and the guarded box
        // admits exactly one step of it), so Exact([2]) is warranted.
        assert!(
            matches!(&d, Decision::Exact(v) if v == &vec![2]),
            "got {:?}",
            d
        );
        let cert = cert.expect("cert");
        assert_eq!(cert.level, "M4");
    }

    /// The same folding on the shape this test originally carried, recorded so
    /// the reason its expectation changed is not lost.
    ///
    /// `(i << 1) + s` folds to index [2], offset 5 exactly as `2*i + s` does
    /// (`m2g::to_affine_strict` handles `Expr::Shl`). Against the read at
    /// index [2], offset 0 the collision equation is `2*i + 5 == 2*j`, i.e.
    /// `2*(j - i) == 5`, which has no integer solution -- so the pair is
    /// independent and the verdict is `None`.
    ///
    /// The old test called `m4::decide` directly, which passes no propagation
    /// and therefore never folds: the write's `index` stayed at its placeholder
    /// `[1]`, M4 analysed `A[i]` against `A[2*j]` (whose true distance set has
    /// 32 elements), and the pre-F-1 code certified the first witness's
    /// distance. That is the unsound claim this gate removes, and it is why the
    /// assertion had to move from "not Unknown" to the real answer.
    #[test]
    fn const_prop_folds_a_shift_expr_and_refutes_the_pair() {
        let g = Guard { constraints: vec![cmp(0, CmpOp::Lt, 64)] };
        let l = Loop {
            depth: 1,
            ivs: vec![iv("i", 0, 64)],
            body: vec![
                Access {
    array_length: None,
                    kind: AccessKind::Write,
                    base: "A".into(),
                    index: vec![1], // placeholder: `expr` carries the real index
                    elem_size: 8,
                    offset: OffsetValue::Const(0),
                    expr: Some("(i << 1) + s".into()),
                    indirect: None,
                    guard: Some(g.clone()),
                    range: None,
                    index_kind: IndexKind::Affine,
                },
                Access {
    array_length: None,
                    kind: AccessKind::Read,
                    base: "A".into(),
                    index: vec![2],
                    elem_size: 8,
                    offset: OffsetValue::Const(0),
                    expr: None,
                    indirect: None,
                    guard: Some(g),
                    range: None,
                    index_kind: IndexKind::Affine,
                },
            ],
            recursion: None,
            chase: None,
            assertions: vec![],
            scalars: vec![ScalarVar { name: "s".into(), ty: ScalarTy::I64 }],
            stmts: Some(vec![LoopStmt {
                id: 0,
                kind: StmtKind::Assign { target: 1, expr: ScalarExpr::Const(5) },
            }]),
            atomics: vec![],
        };
        let cfg = build_cfg_from_loop(&l).expect("cfg");
        let (annotated, chains) = build_fud_chains(&cfg);
        let cp = constant_prop(&annotated, &chains);
        let (d, _cert) = decide_with_const_prop(&l, 0, 1, Some(cp));
        assert!(matches!(d, Decision::None), "got {:?}", d);
    }

    /// Without the propagation there is nothing to fold, so the write's `index`
    /// is the stale placeholder `[1]` and M4 analyses `A[i]` against `A[2*j]`.
    /// That model has 32 distances, so the F-1 gate refuses to certify one.
    #[test]
    fn without_const_prop_the_placeholder_index_yields_a_non_unique_pair() {
        let g = Guard { constraints: vec![cmp(0, CmpOp::Lt, 64)] };
        let l = Loop {
            depth: 1,
            ivs: vec![iv("i", 0, 64)],
            body: vec![
                Access {
    array_length: None,
                    kind: AccessKind::Write,
                    base: "A".into(),
                    index: vec![1],
                    elem_size: 8,
                    offset: OffsetValue::Const(0),
                    expr: Some("(i << 1) + s".into()),
                    indirect: None,
                    guard: Some(g.clone()),
                    range: None,
                    index_kind: IndexKind::Affine,
                },
                Access {
    array_length: None,
                    kind: AccessKind::Read,
                    base: "A".into(),
                    index: vec![2],
                    elem_size: 8,
                    offset: OffsetValue::Const(0),
                    expr: None,
                    indirect: None,
                    guard: Some(g),
                    range: None,
                    index_kind: IndexKind::Affine,
                },
            ],
            recursion: None,
            chase: None,
            assertions: vec![],
            scalars: vec![ScalarVar { name: "s".into(), ty: ScalarTy::I64 }],
            stmts: Some(vec![LoopStmt {
                id: 0,
                kind: StmtKind::Assign { target: 1, expr: ScalarExpr::Const(5) },
            }]),
            atomics: vec![],
        };
        let (d, _cert) = decide(&l, 0, 1);
        assert!(
            matches!(&d, Decision::Unknown(r) if r == "M4: dependence distance is not unique (F-1)"),
            "got {:?}",
            d
        );
    }

    // -----------------------------------------------------------------------
    // F-7 — a `range` encoding is not read through the affine placeholders
    // -----------------------------------------------------------------------

    /// A range-carrying access in the shape the IR documents: `index` and
    /// `offset` are stale placeholders (`A[i % C + k]` lowers to
    /// `index = [0]` with `k` in `offset`), and the real subscript is the
    /// `range`. `index_kind` stays `Affine` — its default — which is exactly
    /// what let the placeholders through before this fix.
    fn range_acc(kind: AccessKind, modulus: i64, offset: i64, g: Option<Guard>) -> Access {
        Access {
            array_length: None,
            kind,
            base: "A".into(),
            index: vec![0],
            elem_size: 8,
            offset: OffsetValue::Const(offset),
            expr: None,
            indirect: None,
            guard: g,
            range: Some(RangeExpr::Mod { iv: 0, modulus }),
            index_kind: IndexKind::Affine,
        }
    }

    /// The brute-force oracle for a depth-1 `A[i % C + o]` pair: enumerate the
    /// executed iteration pairs and evaluate **both** sides through the range
    /// semantics (`i % modulus + offset`), never through the placeholders.
    /// Enumeration is ground truth; the implementation under test is never
    /// consulted.
    fn range_pair_truth(
        modulus: i64,
        off_p: i64,
        off_q: i64,
        vals_p: &[i64],
        vals_q: &[i64],
    ) -> Vec<i64> {
        let mut set: Vec<i64> = Vec::new();
        for &i in vals_p {
            let lp = i % modulus + off_p;
            for &j in vals_q {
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

    /// The F-6 sweep's measured unsoundness, on the path that produced it:
    /// `A[i%3] = A[i%3+1]` over [0, 64). A guard routes the pair to M4 (the
    /// dispatcher's guard arm precedes its range arm), and M4's exact system
    /// was built from the placeholders — `A[0]` against `A[1]`, two fixed
    /// disjoint locations — which proved a `None` for a pair that really
    /// collides (m0-check rejected the certificate). The guard below is
    /// trivially true over [0, 64), so the oracle sees the whole loop.
    #[test]
    fn f7_the_measured_repro_through_m4_is_unknown_not_none() {
        let l = Loop {
            depth: 1,
            ivs: vec![iv("i", 0, 64)],
            body: vec![
                range_acc(
                    AccessKind::Write,
                    3,
                    0,
                    Some(Guard { constraints: vec![cmp(0, CmpOp::Lt, 64)] }),
                ),
                range_acc(AccessKind::Read, 3, 1, None),
            ],
            recursion: None,
            chase: None,
            assertions: vec![],
            scalars: vec![], stmts: None, atomics: vec![],
        };
        let (d, cert) = decide(&l, 0, 1);
        let vals: Vec<i64> = (0..64).collect();
        let truth = range_pair_truth(3, 0, 1, &vals, &vals);
        assert!(!truth.is_empty(), "oracle sanity: the pair really collides");
        assert_range_verdict_sound(&d, &truth, "A[i%3] = A[i%3+1] through M4");
        assert!(
            matches!(&d, Decision::Unknown(_)),
            "M4 must abstain on a range subscript, got {:?}",
            d
        );
        assert!(cert.is_none(), "an abstention carries no certificate");
    }

    /// The one subscript-independent question M4 can still settle for a range
    /// pair: a guard that empties the domain. No iteration executes the write,
    /// so no pair can collide — whatever the subscript. The fix must not
    /// weaken that path into an abstention.
    #[test]
    fn f7_an_empty_guarded_domain_keeps_its_subscript_independent_none() {
        let l = Loop {
            depth: 1,
            ivs: vec![iv("i", 0, 64)],
            body: vec![
                range_acc(
                    AccessKind::Write,
                    3,
                    0,
                    Some(Guard { constraints: vec![cmp(0, CmpOp::Ge, 64)] }),
                ),
                range_acc(AccessKind::Read, 3, 1, None),
            ],
            recursion: None,
            chase: None,
            assertions: vec![],
            scalars: vec![], stmts: None, atomics: vec![],
        };
        let (d, _cert) = decide(&l, 0, 1);
        // The write never executes, so its side of the oracle is empty.
        let vals: Vec<i64> = (0..64).collect();
        let truth = range_pair_truth(3, 0, 1, &[], &vals);
        assert!(truth.is_empty(), "oracle sanity: nothing co-executes");
        assert_range_verdict_sound(&d, &truth, "empty guarded domain over a range pair");
        assert!(
            matches!(d, Decision::None),
            "an empty domain is a subscript-independent None, got {:?}",
            d
        );
    }

    /// `A[i%3] = A[i%3+10]` really has an empty distance set, but proving it
    /// needs the range semantics — M2b's, not M4's. Answering from the
    /// placeholders would be a guess (here `A[0]` vs `A[10]`, coincidentally
    /// also disjoint, but for the wrong reason); the sound answer is Unknown.
    #[test]
    fn f7_a_guarded_disjoint_range_pair_abstains_rather_than_guessing() {
        let l = Loop {
            depth: 1,
            ivs: vec![iv("i", 0, 64)],
            body: vec![
                range_acc(
                    AccessKind::Write,
                    3,
                    0,
                    Some(Guard { constraints: vec![cmp(0, CmpOp::Lt, 64)] }),
                ),
                range_acc(AccessKind::Read, 3, 10, None),
            ],
            recursion: None,
            chase: None,
            assertions: vec![],
            scalars: vec![], stmts: None, atomics: vec![],
        };
        let (d, cert) = decide(&l, 0, 1);
        let vals: Vec<i64> = (0..64).collect();
        let truth = range_pair_truth(3, 0, 10, &vals, &vals);
        assert!(truth.is_empty(), "oracle sanity: the pair never collides");
        assert_range_verdict_sound(&d, &truth, "A[i%3] = A[i%3+10] through M4");
        assert!(
            matches!(&d, Decision::Unknown(_)),
            "M4 must not guess a range pair's absence, got {:?}",
            d
        );
        assert!(cert.is_none(), "an abstention carries no certificate");
    }

    /// The control: a guarded plain-affine pair is decided by M4's own
    /// arithmetic exactly as before — the guard costs the level nothing on
    /// its own input language.
    #[test]
    fn f7_a_plain_affine_guarded_pair_is_unaffected() {
        let l = Loop {
            depth: 1,
            ivs: vec![iv("i", 0, 64)],
            body: vec![
                acc(
                    AccessKind::Write,
                    Some(Guard { constraints: vec![cmp(0, CmpOp::Lt, 32)] }),
                ),
                acc(AccessKind::Read, None),
            ],
            recursion: None,
            chase: None,
            assertions: vec![],
            scalars: vec![], stmts: None, atomics: vec![],
        };
        let (d, cert) = decide(&l, 0, 1);
        assert!(
            matches!(d, Decision::Exact(ref v) if v == &vec![0]),
            "got {:?}",
            d
        );
        assert_eq!(
            cert.expect("an Exact must carry its certificate").level,
            "M4"
        );
    }
    // -----------------------------------------------------------------------
    // The stepped + guarded walk (bug class 2 of the domain-walk audit)
    // -----------------------------------------------------------------------

    /// A stepped IV: the loop assigns `lo, lo + step, ...` below `hi`, which is
    /// *not* every integer in `[lo, hi)`.
    fn iv_step(name: &str, lo: i64, hi: i64, step: i64) -> IV {
        IV::new(name, lo, hi, step)
    }

    /// The brute-force oracle for a guarded depth-1 pair: the true distance
    /// set, walked over the lattice `lower + k*step` each side's guard leaves.
    /// Written here rather than by calling `allowed_ivs_for` or any other
    /// implementation helper, so a bug in the walk under test cannot hide
    /// behind a shared one.
    ///
    /// The domain is the loop's own lattice *filtered* by the guard — never
    /// the guard's interval walked from its lower end, which is exactly the
    /// off-lattice reading the fix removed.
    fn guarded_true_distance_set(
        base: (i64, i64, i64),
        ip: i64,
        op_: i64,
        gp: Option<&Guard>,
        iq: i64,
        oq: i64,
        gq: Option<&Guard>,
    ) -> Vec<i64> {
        let (lo0, hi0, step) = base;
        let holds = |g: Option<&Guard>, v: i64| -> bool {
            match g {
                None => true,
                Some(g) => g.constraints.iter().all(|c| match c.op {
                    CmpOp::Lt => v < c.bound,
                    CmpOp::Le => v <= c.bound,
                    CmpOp::Gt => v > c.bound,
                    CmpOp::Ge => v >= c.bound,
                }),
            }
        };
        let domain = |g: Option<&Guard>| -> Vec<i64> {
            let mut vals = Vec::new();
            let mut v = lo0;
            while v < hi0 {
                if holds(g, v) {
                    vals.push(v);
                }
                v += step;
            }
            vals
        };
        let dp = domain(gp);
        let dq = domain(gq);
        let mut dists: Vec<i64> = Vec::new();
        for &i in &dp {
            let lp = ip * i + op_;
            for &j in &dq {
                if iq * j + oq == lp {
                    let d = j - i;
                    if !dists.contains(&d) {
                        dists.push(d);
                    }
                }
            }
        }
        dists
    }

    /// The one-sided soundness assertion the output lattice allows.
    fn assert_m4_verdict_sound(d: &Decision, truth: &[i64], what: &str) {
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

    /// Bug class 2, fuzz seed 268439291 (the `guard` population): a stepped
    /// loop `for (iv0 = -4; iv0 < 5; iv0 += 3)` — lattice `{-4, -1, 2}` — with
    /// a read guarded `iv0 > -4`, whose guarded domain is `{-1, 2}`.
    ///
    /// Pre-fix `allowed_ivs_for` narrowed `lo` to `-3` and walked `-3, 0, 3`:
    /// off-lattice values the loop never assigns. The pair
    /// `B[-iv0 - 1] = B[-iv0 - 3]` collides there at distance `-2` — a
    /// dependence between two runs of the program that never happen — and the
    /// level certified it as `Exact([-2])`. Post-fix the walk snaps `lo` onto
    /// the lattice, visits `{-1, 2}` exactly, finds no colliding pair, and
    /// answers `None`.
    #[test]
    fn stepped_guard_walk_visits_only_the_lattice_seed_268439291() {
        let g = Guard {
            constraints: vec![cmp(0, CmpOp::Gt, -4)],
        };
        let l = Loop {
            depth: 1,
            ivs: vec![iv_step("iv0", -4, 5, 3)],
            body: vec![
                {
                    let mut a = acc(AccessKind::Write, None);
                    a.base = "B".into();
                    a.index = vec![-1];
                    a.offset = OffsetValue::Const(-1);
                    a
                },
                {
                    let mut a = acc(AccessKind::Read, None);
                    a.base = "A".into();
                    a.index = vec![2];
                    a.offset = OffsetValue::Const(3);
                    a
                },
                {
                    let mut a = acc(AccessKind::Read, Some(g.clone()));
                    a.base = "B".into();
                    a.index = vec![-1];
                    a.offset = OffsetValue::Const(-3);
                    a
                },
            ],
            recursion: None,
            chase: None,
            assertions: vec![],
            scalars: vec![],
            stmts: None,
            atomics: vec![],
        };
        let truth = guarded_true_distance_set((-4, 5, 3), -1, -1, None, -1, -3, Some(&g));
        assert!(
            truth.is_empty(),
            "oracle sanity: no colliding pair on the real lattice"
        );
        let (d, _c) = decide(&l, 0, 2);
        assert_m4_verdict_sound(&d, &truth, "B[-i-1] = B[-i-3], step 3, guard i > -4");
        // The regression this test pins: the pre-fix verdict was Exact([-2]).
        assert!(
            !matches!(d, Decision::Exact(_)),
            "a phantom off-lattice collision was certified again: {:?}",
            d
        );
    }

    /// Bug class 2, fuzz seed 268439525: a stepped loop
    /// `for (iv0 = -3; iv0 < 17; iv0 += 4)` — lattice `{-3, 1, 5, 9, 13}` —
    /// with a read guarded `iv0 >= 6`, whose guarded domain is `{9, 13}`.
    ///
    /// Pre-fix the walk ran `6, 10, 14` (off-lattice) and certified
    /// `Exact([-9])` from the phantom pair `(6, -3)`. Post-fix it snaps to
    /// `{9, 13}`, finds no colliding pair, and answers `None`.
    #[test]
    fn stepped_guard_walk_visits_only_the_lattice_seed_268439525() {
        let g = Guard {
            constraints: vec![cmp(0, CmpOp::Ge, 6)],
        };
        let l = Loop {
            depth: 1,
            ivs: vec![iv_step("iv0", -3, 17, 4)],
            body: vec![
                {
                    let mut a = acc(AccessKind::Read, Some(g.clone()));
                    a.index = vec![2];
                    a.offset = OffsetValue::Const(-2);
                    a
                },
                {
                    let mut a = acc(AccessKind::Write, None);
                    a.index = vec![-2];
                    a.offset = OffsetValue::Const(4);
                    a
                },
            ],
            recursion: None,
            chase: None,
            assertions: vec![],
            scalars: vec![],
            stmts: None,
            atomics: vec![],
        };
        let truth = guarded_true_distance_set((-3, 17, 4), 2, -2, Some(&g), -2, 4, None);
        assert!(
            truth.is_empty(),
            "oracle sanity: no colliding pair on the real lattice"
        );
        let (d, _c) = decide(&l, 0, 1);
        assert_m4_verdict_sound(&d, &truth, "A[2i-2] = A[-2i+4], step 4, guard i >= 6");
        assert!(
            !matches!(d, Decision::Exact(_)),
            "a phantom off-lattice collision was certified again: {:?}",
            d
        );
    }

    /// The other direction of the same bug: an off-lattice guard lower bound
    /// also *misses* real collisions. `for (i = 0; i < 10; i += 2)` runs
    /// `{0, 2, 4, 6, 8}`; a read guarded `i >= 3` really runs `{4, 6, 8}`, but
    /// the pre-fix walk started at `3` and visited `{3, 5, 7, 9}` — none of
    /// which the loop assigns — so the pair `A[2i] = A[2i]` came back `None`
    /// even though it collides at `(4, 4)`, `(6, 6)` and `(8, 8)`.
    #[test]
    fn stepped_guard_walk_does_not_miss_real_collisions() {
        let g = Guard {
            constraints: vec![cmp(0, CmpOp::Ge, 3)],
        };
        let l = Loop {
            depth: 1,
            ivs: vec![iv_step("i", 0, 10, 2)],
            body: vec![
                {
                    let mut a = acc(AccessKind::Write, None);
                    a.index = vec![2];
                    a.offset = OffsetValue::Const(0);
                    a
                },
                {
                    let mut a = acc(AccessKind::Read, Some(g.clone()));
                    a.index = vec![2];
                    a.offset = OffsetValue::Const(0);
                    a
                },
            ],
            recursion: None,
            chase: None,
            assertions: vec![],
            scalars: vec![],
            stmts: None,
            atomics: vec![],
        };
        let truth = guarded_true_distance_set((0, 10, 2), 2, 0, None, 2, 0, Some(&g));
        assert_eq!(truth, vec![0], "oracle sanity: distance 0 at (4,4),(6,6),(8,8)");
        let (d, cert) = decide(&l, 0, 1);
        assert_m4_verdict_sound(&d, &truth, "A[2i] = A[2i], step 2, guard i >= 3");
        assert!(
            matches!(d, Decision::Exact(ref v) if v == &vec![0]),
            "the real collision was refuted: {:?}",
            d
        );
        assert!(cert.is_some(), "an Exact must carry its certificate");
    }

    /// The unstepped control: a unit-step guarded pair is decided exactly as
    /// before — the lattice snap is a no-op when `step == 1`, so the guard
    /// narrowing this level always did is all that happens.
    #[test]
    fn unstepped_guarded_pair_is_unchanged() {
        let g = Guard {
            constraints: vec![cmp(0, CmpOp::Lt, 32)],
        };
        let l = Loop {
            depth: 1,
            ivs: vec![iv("i", 0, 64)],
            body: vec![
                acc(AccessKind::Write, Some(g.clone())),
                {
                    let mut a = acc(AccessKind::Read, Some(g));
                    a.index = vec![1];
                    a.offset = OffsetValue::Const(1);
                    a
                },
            ],
            recursion: None,
            chase: None,
            assertions: vec![],
            scalars: vec![],
            stmts: None,
            atomics: vec![],
        };
        let truth = guarded_true_distance_set((0, 64, 1), 1, 0, Some(&Guard { constraints: vec![cmp(0, CmpOp::Lt, 32)] }), 1, 1, Some(&Guard { constraints: vec![cmp(0, CmpOp::Lt, 32)] }));
        assert_eq!(truth, vec![-1], "oracle sanity: distance -1 on [0, 32)");
        let (d, cert) = decide(&l, 0, 1);
        assert!(
            matches!(d, Decision::Exact(ref v) if v == &vec![-1]),
            "got {:?}",
            d
        );
        assert_eq!(
            cert.expect("an Exact must carry its certificate").level,
            "M4"
        );
    }

    /// F-8 on the guarded path: a `Le` loop's guard narrows the *effective*
    /// domain, so the boundary iteration participates. `for (i = 0; i <= 5;
    /// i++)` with a read guarded `i <= 3` really runs the read on `{0..3}` and
    /// the write on `{0..5}`; the pair `A[i] = A[i + 3]` collides at
    /// `(0, 3)` — the guarded read's boundary — at distance `3`.
    #[test]
    fn f8_a_le_guarded_pair_sees_its_boundary() {
        let g = Guard {
            constraints: vec![cmp(0, CmpOp::Le, 3)],
        };
        let l = Loop {
            depth: 1,
            ivs: vec![IV::with_bound_op("i", 0, 5, 1, CmpOp::Le)],
            body: vec![
                {
                    let mut a = acc(AccessKind::Write, None);
                    a.index = vec![1];
                    a.offset = OffsetValue::Const(0);
                    a
                },
                {
                    let mut a = acc(AccessKind::Read, Some(g.clone()));
                    a.index = vec![1];
                    a.offset = OffsetValue::Const(3);
                    a
                },
            ],
            recursion: None,
            chase: None,
            assertions: vec![],
            scalars: vec![],
            stmts: None,
            atomics: vec![],
        };
        // Oracle over the true domains: write on {0..5}, read on {0..3}.
        let mut truth: Vec<i64> = Vec::new();
        for i in 0..=5i64 {
            for j in 0..=3i64 {
                if i == j + 3 && !truth.contains(&(j - i)) {
                    truth.push(j - i);
                }
            }
        }
        assert_eq!(truth, vec![-3], "oracle sanity: the pair collides at (3, 0)");
        let (d, _c) = decide(&l, 0, 1);
        assert_m4_verdict_sound(&d, &truth, "A[i] = A[i+3] over i <= 5, read guarded i <= 3");
        assert!(
            !matches!(d, Decision::None),
            "the guarded boundary collision was refuted: {:?}",
            d
        );
    }

    // -----------------------------------------------------------------------
    // The narrow-and-delegate absence: the intersection is not the domain
    // -----------------------------------------------------------------------

    /// The brute-force oracle for a guarded depth-2 pair: the true distance
    /// set, walked over each access's OWN per-level guarded lattice — a
    /// dependence links two different iterations, so the two sides range over
    /// different domains. Written here rather than by calling any
    /// implementation helper.
    fn guarded2_true_distance_set(
        ivs: &[IV],
        ip: [i64; 2],
        op_: i64,
        gp: Option<&Guard>,
        iq: [i64; 2],
        oq: i64,
        gq: Option<&Guard>,
    ) -> Vec<(i64, i64)> {
        let holds = |g: Option<&Guard>, k: usize, v: i64| -> bool {
            match g {
                None => true,
                Some(g) => g.constraints.iter().filter(|c| c.iv == k).all(|c| match c.op {
                    CmpOp::Lt => v < c.bound,
                    CmpOp::Le => v <= c.bound,
                    CmpOp::Gt => v > c.bound,
                    CmpOp::Ge => v >= c.bound,
                }),
            }
        };
        let level = |g: Option<&Guard>, k: usize| -> Vec<i64> {
            let iv = &ivs[k];
            let mut vals = Vec::new();
            let mut v = iv.lower;
            while v < iv.upper {
                if holds(g, k, v) {
                    vals.push(v);
                }
                v += iv.step;
            }
            vals
        };
        let l0p = level(gp, 0);
        let l1p = level(gp, 1);
        let l0q = level(gq, 0);
        let l1q = level(gq, 1);
        let mut dists: Vec<(i64, i64)> = Vec::new();
        for &a in &l0p {
            for &b in &l1p {
                let lp = ip[0] * a + ip[1] * b + op_;
                for &c in &l0q {
                    for &d in &l1q {
                        if iq[0] * c + iq[1] * d + oq == lp {
                            let e = (c - a, d - b);
                            if !dists.contains(&e) {
                                dists.push(e);
                            }
                        }
                    }
                }
            }
        }
        dists
    }

    /// The narrow-and-delegate absence, fuzz seed 268448154 (the `guard`
    /// population): disjoint guards on the inner level of a stepped nest,
    /// `iv1 <= 9` against `iv1 > 10`, with location ranges that overlap.
    ///
    /// The intersected domain is empty, and the pre-fix level read that as
    /// "no co-execution" and answered `None`. But a dependence links two
    /// *different* iterations: the write runs on `iv1 <= 9` and the read on
    /// `iv1 > 10`, and `B[-2*iv0 - 2*iv1 + 1] = B[iv0 + 1]` collides at
    /// `(iv0, iv1) = (4, -6)` against `(4, 12)`. `m0-check` refuses the
    /// certificate ("UnsatProof refuted by the loop"), so the level now
    /// re-walks each access's own domain before claiming anything and answers
    /// `Unknown` when the absence does not hold there.
    #[test]
    fn disjoint_guards_with_overlapping_locations_are_not_refuted() {
        let g0 = Guard {
            constraints: vec![cmp(1, CmpOp::Le, 9)],
        };
        let g1 = Guard {
            constraints: vec![cmp(1, CmpOp::Gt, 10)],
        };
        let ivs = vec![iv_step("iv0", 4, 20, 4), iv_step("iv1", -6, 14, 2)];
        let l = Loop {
            depth: 2,
            ivs: ivs.clone(),
            body: vec![
                {
                    let mut a = acc(AccessKind::Write, Some(g0.clone()));
                    a.base = "B".into();
                    a.index = vec![-2, -2];
                    a.offset = OffsetValue::Const(1);
                    a
                },
                {
                    let mut a = acc(AccessKind::Write, Some(g1.clone()));
                    a.base = "B".into();
                    a.index = vec![1, 0];
                    a.offset = OffsetValue::Const(1);
                    a
                },
            ],
            recursion: None,
            chase: None,
            assertions: vec![],
            scalars: vec![],
            stmts: None,
            atomics: vec![],
        };
        let truth = guarded2_true_distance_set(
            &ivs,
            [-2, -2],
            1,
            Some(&g0),
            [1, 0],
            1,
            Some(&g1),
        );
        assert!(
            !truth.is_empty(),
            "oracle sanity: the per-access domains do collide"
        );
        let (d, _c) = decide(&l, 0, 1);
        assert_m4_verdict_sound(&d, &truth.iter().map(|(a, b)| *a).collect::<Vec<_>>().as_slice(), "disjoint guards, overlapping locations");
        // The regression this test pins: the pre-fix verdict was `None`.
        assert!(
            !matches!(d, Decision::None),
            "the empty guard intersection was read as an absence again: {:?}",
            d
        );
    }

    /// The control for the same path: disjoint guards whose location ranges
    /// are also disjoint really have no colliding pair, so `None` stands —
    /// the shape `tests/m4_loops/m005.json` pins end to end.
    #[test]
    fn disjoint_guards_with_disjoint_locations_keep_their_none() {
        let g0 = Guard {
            constraints: vec![cmp(0, CmpOp::Lt, 32)],
        };
        let g1 = Guard {
            constraints: vec![cmp(0, CmpOp::Ge, 32)],
        };
        let l = Loop {
            depth: 1,
            ivs: vec![iv("i", 0, 64)],
            body: vec![
                acc(AccessKind::Write, Some(g0.clone())),
                acc(AccessKind::Write, Some(g1.clone())),
            ],
            recursion: None,
            chase: None,
            assertions: vec![],
            scalars: vec![],
            stmts: None,
            atomics: vec![],
        };
        let truth = guarded_true_distance_set((0, 64, 1), 1, 0, Some(&g0), 1, 0, Some(&g1));
        assert!(
            truth.is_empty(),
            "oracle sanity: the location ranges are disjoint"
        );
        let (d, cert) = decide(&l, 0, 1);
        assert!(matches!(d, Decision::None), "got {:?}", d);
        assert_eq!(
            cert.expect("a proved absence keeps its certificate").level,
            "M4"
        );
    }

}