//! Phase 9a §4.2 — production emitters for the two Phase 4 claim kinds.
//!
//! Phase 4 introduced [`Claim::TripCount`] and [`Claim::ScalarDependence`]
//! together with the checker arms that verify them, but nothing in `m0-decide`
//! ever *constructed* one: the only certificates carrying those witnesses were
//! hand-built by the Phase 4 tests. That left the claims asserting facts no
//! producer could evidence.
//!
//! Phase 9a closed the gap by giving the analyses a CFG worth analysing —
//! [`crate::fud::build_cfg_from_loop`] now emits the five-block loop with the
//! back edge `latch(3) → header(1)`, so [`crate::fud::induct`] finds a real
//! induction variable and [`crate::fud::scalar_dd`] finds loop-carried
//! situations. This module turns those results into certificates.
//!
//! # What is and is not trusted across the boundary
//!
//! An emitted certificate carries the CFG itself, not the analysis's
//! conclusions. `m0-check` rebuilds the FUD chains from that CFG, re-runs
//! `induct` / `scalar_dd` itself, and requires its own result to agree with the
//! claim. A producer that mis-ran an analysis therefore produces a certificate
//! the checker rejects; the emitters below still run the same analyses up front,
//! so a well-formed loop only ever produces a certificate that checks.
//!
//! # The two disciplines that make the carried CFG checkable (F-3b, F-7)
//!
//! **The carried CFG must be reproducible from the loop file.** `m0-check`
//! re-derives it — `build_cfg_from_loop` over the loop on disk, or over the loop
//! a named relabel route (`m3::recursion_analysis`, `m5::expand`) produces from
//! it — and requires the carried CFG to equal what it computed. Every emitter
//! below therefore builds its CFG by exactly that pipeline over the loop it was
//! handed, and a caller that analyses a *different* loop must relabel the
//! certificate's hash and let the checker re-apply the same route (which is what
//! `decide::m3::trip_count_certificate` and the M5 arm of `decide_evidence` do).
//! A CFG built any other way is a certificate the checker must refuse.
//!
//! **A trip-count claim speaks for the IV it names.** [`loop_trip_count_certificate`]
//! resolves the IV first and reads the bound from *that* IV's own `ivs` entry,
//! so the name, the header, the CFG's header guard, the bound and the count all
//! describe one loop. Taking the bound from `ivs.first()` instead paired the
//! outermost IV's bound with the innermost IV's name — finding F-7.

use super::{Certificate, Claim, RuntimeCheckLeg, Witness};
use crate::fud::{
    build_cfg_from_loop, build_fud_chains, induct, scalar_dd, trip_count, InductionVariable,
};
use crate::fud::ScalarDistance as Sd;
use crate::ir::atomic::{AtomicFact, AtomicOp};
use crate::ir::stmt::StmtKind;
use crate::ir::{CmpOp, Loop};

/// The evidence recovered from one loop's CFG, kept together so a caller cannot
/// pair a claim with a CFG it was not computed from.
pub struct LoopEvidence {
    /// The φ-annotated CFG the analyses read — the CFG a certificate carries.
    pub cfg: crate::ir::cfg::CFG,
    /// The induction variables `induct` proved on that CFG.
    pub ivs: Vec<InductionVariable>,
}

impl LoopEvidence {
    /// Build the CFG for `loop_` and run the FUD analyses over it.
    ///
    /// Returns `None` when the loop has no induction variables: without an IV
    /// there is no guard and no latch, so there is no loop to count and nothing
    /// for `induct` to classify.
    pub fn from_loop(loop_: &Loop) -> Option<LoopEvidence> {
        let cfg = build_cfg_from_loop(loop_)?;
        let (annotated, chains) = build_fud_chains(&cfg);
        let ind = induct(&annotated, &chains);
        Some(LoopEvidence { cfg: annotated, ivs: ind.ivs })
    }

    /// The IV driving the loop header `header`, as classified by the same
    /// `induct` run that produced [`LoopEvidence::ivs`].
    pub fn iv_at(&self, header: usize) -> Option<&InductionVariable> {
        self.ivs.iter().find(|iv| iv.loop_ == header)
    }
}

/// A trip-count certificate for the loop of `loop_` whose header is `header`.
///
/// The trip count is computed from the IV's *derived* closed form: `a` and `b`
/// come from `induct` over the carried CFG, exactly as `m0-check` will recompute
/// them. `bound` is the guard's limit — the one input the CFG does not encode,
/// because the builder emits the guard as a predicate on the IV alone.
///
/// Returns `None` when the loop is not countable (a non-terminating or
/// overflowing trip count): [`Claim::TripCount`] speaks only for loops whose
/// count and exit value are concrete, and an uncountable claim would be a
/// checker rejection rather than a certificate worth emitting.
pub fn trip_count_certificate(
    loop_: &Loop,
    header: usize,
    bound: i64,
    bound_step: i64,
    pair: (usize, usize),
    level: &str,
    companion_step: Option<i64>,
) -> Option<Certificate> {
    let ev = LoopEvidence::from_loop(loop_)?;
    let iv = ev.iv_at(header)?;
    let tc = trip_count(iv.a, iv.b, bound, bound_step);
    let (count, exit_value) = match (tc.count, tc.exit_value) {
        (Some(c), Some(e)) => (c, e),
        _ => return None,
    };
    // Copy the IV's identity out before moving the CFG into the witness.
    let (iv_var, iv_loop) = (iv.var, iv.loop_);
    Some(Certificate {
        level: level.to_string(),
        loop_hash: loop_.hash(),
        pair,
        claim: Claim::TripCount { count, exit_value },
        witness: Witness::TripCountEvidence {
            cfg: Box::new(ev.cfg),
            iv_var,
            loop_: iv_loop,
            bound,
            bound_step,
            companion_step,
        },
        checker: "m0-check".to_string(),
    })
}

/// The header block of the loop a `Loop`'s *first* induction variable drives.
///
/// Emitters need a header to name in the witness, and the convention throughout
/// the frontend is that IV `k` is registered at scalar slot `k`; the first IV
/// is the one a depth-1 loop's guard tests. Returns `None` if `induct` proves no
/// IV for that loop at all — a loop whose IV is not carried is not a loop the
/// trip-count claim can speak for.
pub fn primary_iv_header(loop_: &Loop) -> Option<usize> {
    let ev = LoopEvidence::from_loop(loop_)?;
    ev.ivs.iter().find(|iv| iv.var == 0).map(|iv| iv.loop_)
}

/// The header block [`primary_iv_header`] resolves, **together with the guard
/// bound of the IV the certificate will actually name**.
///
/// # Why the two are resolved together (F-7)
///
/// `primary_iv_header` names the header of IV 0, but the IV the witness names
/// is the one [`LoopEvidence::iv_at`] resolves *at that header* — which for a
/// nested nest is the innermost IV, because that is the IV whose guard the
/// flattened CFG's header block carries (the builder emits one guard per IV
/// into the same header block, so the header's guard set is the innermost IV's).
/// Taking the bound from `ivs.first()` therefore paired the **outermost** IV's
/// bound with the **innermost** IV's name: `for (i=0;i<5;i++) for (j=0;j<3;j++)`
/// certified `TripCount { count: 5 }` naming `iv_var: 1` (`j`) — a loop that
/// runs 3 times. `m0-check` accepted it because it faithfully re-derived the
/// count from the certificate's own (wrong) `bound` input.
///
/// The bound is consequently read from the named IV's own `ivs` entry, so the
/// name, the header, the CFG's guard, the bound and the count all describe the
/// same loop. A depth-1 nest cannot expose the old pairing — there
/// `ivs.first()` *is* the named IV — which is why every previous fixture
/// passed.
///
/// Returns `None` when the loop has no IVs, when `induct` classifies no IV at
/// the header, when the named IV is not one of the loop's own `ivs` (so its
/// bound cannot be read), or when the named IV's guard does not terminate (a
/// descending `Gt`/`Ge` guard on the ascending IV this IR requires — see
/// [`Loop::validate`](crate::ir::Loop::validate), which mandates `step > 0`).
///
/// # The bound is the guard's *effective* exclusive bound (F-8)
///
/// The named IV's guard is `iv <op> iv.upper`, and the executor enumerates the
/// lattice `lower, lower + step, …` narrowed by that guard to the half-open
/// range `m0-check`'s own `executing_iterations` walks: `Lt` keeps `upper`,
/// `Le` admits `upper` itself so the effective exclusive bound is `upper + 1`
/// (the same conversion `decide::m3::cfg_ascending_bound` applies to a
/// recursion's guard). `trip_count` models only the `x < bound` form, so
/// feeding it the raw `upper` of a `Le` loop certifies the `Lt` count — one
/// short of the iterations the loop really runs. The bound returned here is
/// therefore the effective one, and the count claimed from it is the true
/// iteration count.
fn primary_iv_header_and_bound(loop_: &Loop) -> Option<(usize, i64)> {
    let ev = LoopEvidence::from_loop(loop_)?;
    let header = ev.ivs.iter().find(|iv| iv.var == 0).map(|iv| iv.loop_)?;
    let named = ev.iv_at(header)?;
    let iv = loop_.ivs.get(named.var)?;
    let bound = match iv.bound_op {
        // `iv < upper`  — the lattice below `upper`.
        CmpOp::Lt => iv.upper,
        // `iv <= upper` — the lattice below `upper + 1`.
        CmpOp::Le => iv.upper.checked_add(1)?,
        // An ascending IV can never satisfy a descending guard: the loop does
        // not terminate, so it has no countable trip count to claim.
        CmpOp::Gt | CmpOp::Ge => return None,
    };
    Some((header, bound))
}

/// A trip-count certificate for a loop whose guards are the IR's own `ivs`.
///
/// [`trip_count_certificate`] needs a header and a bound, and both are already
/// in the loop for the ordinary case: the CFG builder tests IV `k` against
/// `ivs[k].upper` at header block `1 + k` (entry is block 0), so this is the
/// shape a M5-expanded or M8-recurrence loop presents.
///
/// # Which loop is claimed (F-7)
///
/// The claim speaks for the loop the witness *names*: the IV `induct`
/// classifies at the header, whose guard is the one the flattened CFG's header
/// block carries. For a depth-1 nest that is the loop's only IV; for a nested
/// nest it is the innermost IV, and the claimed count is that loop's trip
/// count. The alternative — keeping the outermost count and renaming the IV to
/// match — would leave the witness's `bound` disagreeing with the CFG's own
/// header guard, so the checker could not bind `bound` to the CFG it
/// re-derives (see the F-3b binding in `src/checker/main.rs`). Claiming the
/// named IV's count is what keeps every field of the certificate describing one
/// loop. A nest that wants per-level counts emits one certificate per level;
/// this emitter claims exactly the level it names.
///
/// # The count is the TRUE iteration count (F-8)
///
/// The bound is the named IV's guard converted to the exclusive `x < bound`
/// form `trip_count` models, per the IV's `bound_op`: a `Le` loop
/// (`for (i = 0; i <= 5; i++)`) runs `i = 0..5` — six iterations — so its
/// effective bound is `upper + 1` and the claim is 6, not the 5 the raw
/// `upper` would certify. The checker re-derives the same effective bound from
/// the named IV's own `bound_op`, so producer and checker agree on the true
/// semantics rather than on a shared off-by-one.
///
/// Returns `None` when the loop has no IVs, when `induct` does not classify the
/// named IV as linear, when the named IV's guard does not terminate, or when
/// the resulting count is not concrete.
pub fn loop_trip_count_certificate(
    loop_: &Loop,
    pair: (usize, usize),
    level: &str,
) -> Option<Certificate> {
    let (header, bound) = primary_iv_header_and_bound(loop_)?;
    trip_count_certificate(loop_, header, bound, 0, pair, level, None)
}

/// A scalar-dependence certificate for the strongest loop-carried dependence
/// [`crate::fud::scalar_dd`] finds on `loop_`'s CFG.
///
/// Selection is deliberately mechanical: of the `(def, use)` situations the
/// analysis reports, take the first one the loop makes *carried* ([`Sd::One`],
/// [`Sd::AnyBefore`] or [`Sd::AnyAtOrBefore`]). An `Sd::Zero` situation is
/// intra-iteration and says nothing a plain data-flow fact would not, so those
/// are skipped; a loop with no carried dependence yields `None` rather than a
/// padded claim.
///
/// The checker re-derives the whole `situations` table from the carried CFG, so
/// the `def`/`use` ids here are positions the checker confirms, not positions it
/// takes on faith.
pub fn scalar_dependence_certificate(
    loop_: &Loop,
    pair: (usize, usize),
    level: &str,
) -> Option<Certificate> {
    let cfg = build_cfg_from_loop(loop_)?;
    let (annotated, chains) = build_fud_chains(&cfg);
    if annotated.blocks.len() <= 1 {
        return None;
    }
    let dd = scalar_dd(&annotated, &chains);
    // A carried situation requires a real header; no headers means the CFG is a
    // straight-line DAG and there is nothing loop-carried to claim.
    if dd.headers.is_empty() {
        return None;
    }
    let carried = |s: &Sd| matches!(s, Sd::One | Sd::AnyBefore | Sd::AnyAtOrBefore);
    let (def, use_, distance) = dd
        .situations
        .iter()
        .find(|(_, s)| carried(*s))
        .map(|((d, u), s)| (*d, *u, *s))?;
    Some(Certificate {
        level: level.to_string(),
        loop_hash: loop_.hash(),
        pair,
        claim: Claim::ScalarDependence { def, use_, distance },
        witness: Witness::ScalarDependenceEvidence {
            cfg: Box::new(annotated),
            asserted_def: def,
            asserted_use: use_,
        },
        checker: "m0-check".to_string(),
    })
}

/// The `pair` field for an evidence certificate: the loop's first two accesses
/// when it has them, else `(0, 0)`.
///
/// A trip-count or scalar-dependence claim is about the *loop* rather than about
/// an access pair, but `Certificate::pair` is part of the serialised format and
/// the checker's other arms index `loop_.body` with it, so evidence
/// certificates carry a pair that is at least in range for the loop that
/// produced them.
pub fn evidence_pair(loop_: &Loop) -> (usize, usize) {
    if loop_.body.len() >= 2 {
        (0, 1)
    } else {
        (0, 0)
    }
}

// ============================================================================
// Phase 5 §5.9 (Ch. 7.6) — run-time dependence testing
// ============================================================================

/// The index coefficient shared by both accesses of a candidate anti-dependence,
/// provided it is the only thing that can make them collide.
///
/// The run-time test exists for exactly one shape: a depth-1, step-1, affine
/// loop where a write and a read of the same base use indices that differ by a
/// constant multiple of the IV. `A[i] = A[i-1]` is the canonical member — the
/// loop is not independent (`A[i]` reads what the previous iteration wrote), so
/// a plain "assume independent" version would be wrong, and only a run-time test
/// can license the vectorized version.
///
/// Returns `(coeff, k)` where `coeff` is the (equal) index coefficient of both
/// accesses and `k = |coeff|` is the distance in *lattice* elements. `None` when
/// the pair is outside this shape — a different base, a non-affine index, a
/// guard, an indirection, a step that is not 1 — in which case no run-time test
/// is emitted rather than a guessed one.
fn runtime_check_shape(loop_: &Loop, p: usize, q: usize) -> Option<(i64, i64)> {
    if loop_.depth != 1 || loop_.ivs.len() != 1 || loop_.ivs[0].step != 1 {
        return None;
    }
    let ap = loop_.body.get(p)?;
    let aq = loop_.body.get(q)?;
    if ap.base != aq.base
        || ap.index_kind != crate::ir::IndexKind::Affine
        || aq.index_kind != crate::ir::IndexKind::Affine
    {
        return None;
    }
    // A guard, range, indirection or surface expression means the true index is
    // not the affine `index · iv + offset`, so the shape is not one this test
    // speaks for.
    for a in [ap, aq] {
        if a.guard.is_some() || a.range.is_some() || a.indirect.is_some() || a.expr.is_some() {
            return None;
        }
    }
    let (cp, cq) = (ap.index.first().copied()?, aq.index.first().copied()?);
    if cp == 0 || cp != cq {
        return None;
    }
    Some((cp, cp.unsigned_abs() as i64))
}

/// The *canonical* run-time check for an access pair, or `None` when the pair is
/// outside the §5.9 shape.
///
/// The predicate is `NonStraddling || ByteEqual` — the two conjunctive legs the
/// checker also reconstructs. This function exists so a caller can ask "does
/// this pair have a run-time test, and what is it?" without building a
/// certificate; [`runtime_check_certificate`] is the certificate form, and both
/// compute the legs the same way so they cannot drift.
pub fn runtime_check_legs(loop_: &Loop, p: usize, q: usize) -> Option<Vec<RuntimeCheckLeg>> {
    runtime_check_shape(loop_, p, q)?;
    Some(vec![
        RuntimeCheckLeg::NonStraddling,
        RuntimeCheckLeg::ByteEqual,
    ])
}

/// A [`Claim::RuntimeCheck`] certificate for the loop's access pair, or `None`
/// when the pair admits no run-time test (see [`runtime_check_shape`]).
///
/// This is the §5.9 output type the reference calls for: it does **not** claim
/// the accesses are independent — it claims that the emitter identified this
/// pair as a run-time versioning candidate and that `legs` is the analysis's
/// answer. `m0-check` re-derives `legs` from the loop's exact index coefficients
/// and element sizes, so a certificate asserting the wrong check is rejected,
/// and there is no arm that reads the claim as independence.
pub fn runtime_check_certificate(
    loop_: &Loop,
    p: usize,
    q: usize,
    level: &str,
) -> Option<Certificate> {
    let legs = runtime_check_legs(loop_, p, q)?;
    Some(Certificate {
        level: level.to_string(),
        loop_hash: loop_.hash(),
        pair: (p, q),
        claim: Claim::RuntimeCheck { legs },
        witness: Witness::RuntimeCheckEvidence { pair: (p, q) },
        checker: "m0-check".to_string(),
    })
}

/// Phase 6 §6.2 — an array-region certificate for `loop_`'s access `access`.
///
/// The region is derived by [`crate::region::region_of_access`] over the loop's
/// own IV domain. Returns `None` when the access has no derivable region (a
/// non-affine index the analysis refuses): a claim the checker would reject is
/// not worth emitting.
///
/// The certificate carries the loop itself in
/// [`Witness::ArrayRegionEvidence`]; `m0-check` re-derives the region from that
/// loop and requires the derived box to be contained in the claimed one.
pub fn array_region_certificate(
    loop_: &Loop,
    access: usize,
    pair: (usize, usize),
    level: &str,
) -> Option<Certificate> {
    if access >= loop_.body.len() {
        return None;
    }
    let region = crate::region::region_of_access(&loop_.body[access], loop_)?;
    Some(Certificate {
        level: level.to_string(),
        loop_hash: loop_.hash(),
        pair,
        claim: Claim::ArrayRegion { access, region },
        witness: Witness::ArrayRegionEvidence { loop_: Box::new(loop_.clone()) },
        checker: "m0-check".to_string(),
    })
}

/// Phase 6 §6.2 — the whole-array `MayUse` / `MayMod` / `Kill` summary of
/// `loop_`.
///
/// Built by [`crate::region::loop_summary`], which reads the loop's accesses
/// directly (the scalar CFG does not model array accesses — see
/// [`crate::region`]'s module docs). The checker rebuilds the same summary from
/// the carried loop and requires exact agreement.
pub fn function_summary_certificate(
    loop_: &Loop,
    pair: (usize, usize),
    level: &str,
) -> Option<Certificate> {
    if loop_.body.is_empty() {
        return None;
    }
    let s = crate::region::loop_summary(loop_);
    Some(Certificate {
        level: level.to_string(),
        loop_hash: loop_.hash(),
        pair,
        claim: Claim::FunctionSummary {
            func: format!("loop:{}", loop_.hash()),
            may_use: s.may_use,
            may_mod: s.may_mod,
            kill: s.kill,
        },
        witness: Witness::ArrayRegionEvidence { loop_: Box::new(loop_.clone()) },
        checker: "m0-check".to_string(),
    })
}

/// Phase 5 §5.1.8 — a reduction certificate for the first reduction
/// [`crate::ir::reduction::detect_reductions`] finds on `loop_`.
///
/// Returns `None` when the loop has no scalar statement body (the analyses need
/// a CFG with real definitions), when no reduction is detected, or when the
/// detected reduction's operator is not one the checker can re-prove — a loop
/// with nothing certifiable produces no claim rather than an uncertifiable one.
pub fn reduction_certificate(
    loop_: &Loop,
    pair: (usize, usize),
    level: &str,
) -> Option<Certificate> {
    let cfg = crate::fud::build_cfg_from_loop(loop_)?;
    let (_annotated, chains) = crate::fud::build_fud_chains(&cfg);
    let r = crate::ir::reduction::detect_reductions(&cfg, &chains)
        .into_iter()
        .next()?;
    // Item 4: the claim certifies AC + identity, so only an operator the
    // checker re-proves may be claimed. `detect_reductions` already refuses
    // user-defined operators; this guard is the emitter's own half of the same
    // boundary, so a future detector that reported one could not produce a
    // certificate the checker would reject.
    crate::ir::reduction::reprove_ac(&r.kind, r.identity).ok()?;
    Some(Certificate {
        level: level.to_string(),
        loop_hash: loop_.hash(),
        pair,
        claim: Claim::Reduction { var: r.var, loop_: r.loop_, kind: r.kind },
        witness: Witness::Phase5Evidence { loop_: Box::new(loop_.clone()) },
        checker: "m0-check".to_string(),
    })
}

/// Phase 5 §5.1.11 — a loop-kind certificate for `loop_`.
///
/// The dependence set is rebuilt with [`crate::decide::loop_dependences`] and
/// classified by [`crate::ir::loopkind::classify_loop_kind`]. The checker does
/// exactly the same rebuild, so the claim is accepted iff the classification is
/// reproducible.
pub fn loop_kind_certificate(
    loop_: &Loop,
    pair: (usize, usize),
    level: &str,
) -> Option<Certificate> {
    let deps = crate::decide::loop_dependences(loop_);
    let kind = crate::ir::loopkind::classify_loop_kind(loop_, &deps);
    Some(Certificate {
        level: level.to_string(),
        loop_hash: loop_.hash(),
        pair,
        claim: Claim::LoopKind(kind),
        witness: Witness::Phase5Evidence { loop_: Box::new(loop_.clone()) },
        checker: "m0-check".to_string(),
    })
}

/// Phase 5 §5.1.9 — an alignment certificate for `loop_`.
///
/// Returns `None` when the loop's dependences admit no alignment (a cycle with
/// nonzero total distance); asserting an alignment the loop does not admit would
/// be a checker rejection, not a certificate worth writing.
pub fn alignment_certificate(
    loop_: &Loop,
    pair: (usize, usize),
    level: &str,
) -> Option<Certificate> {
    let deps = crate::decide::loop_dependences(loop_);
    let align = crate::fud::compute_alignment(loop_, &deps)?;
    Some(Certificate {
        level: level.to_string(),
        loop_hash: loop_.hash(),
        pair,
        claim: Claim::Aligned(align),
        witness: Witness::Phase5Evidence { loop_: Box::new(loop_.clone()) },
        checker: "m0-check".to_string(),
    })
}

// ============================================================================
// Item 7 — library-effect summaries
// ============================================================================

/// One [`Claim::LibraryEffect`] certificate per loop-body call whose callee has
/// a known identity in the checker's provenance table.
///
/// The summary is *read out of the table*, never computed: the emitter's job is
/// to notice that the loop calls a library function and to attach the table's
/// fact about it. A callee that is not in the table produces **no**
/// certificate — there is nothing to certify, and such a call already poisons
/// the loop through the purity path (an unknown callee blocks
/// [`crate::ir::purity::Purity::Pure`], so the loop is never treated as
/// effect-free). Emitting a guessed summary for it would be exactly the
/// "trust me" Corollary A1 forbids.
///
/// The witness names the statement index in the loop's own `stmts`, so the
/// checker reads the callee back out of the loop file rather than believing the
/// claim's `function` field.
pub fn library_effect_certificates(loop_: &Loop) -> Vec<Certificate> {
    let Some(stmts) = &loop_.stmts else {
        return Vec::new();
    };
    let pair = evidence_pair(loop_);
    let mut out = Vec::new();
    for (stmt, s) in stmts.iter().enumerate() {
        let StmtKind::Call { callee, .. } = &s.kind else {
            continue;
        };
        let Some((library, effect)) =
            crate::certificate::library::library_effect_summary(callee)
        else {
            continue;
        };
        out.push(Certificate {
            level: "LIBEFFECT".to_string(),
            loop_hash: loop_.hash(),
            pair,
            claim: Claim::LibraryEffect {
                library: library.to_string(),
                function: callee.clone(),
                effect,
            },
            witness: Witness::LibraryEffectEvidence { stmt },
            checker: "m0-check".to_string(),
        });
    }
    out
}

// ============================================================================
// Item 6 — memory-model awareness
// ============================================================================

/// One [`Claim::Ordering`] certificate per release-store/acquire-load pair the
/// loop's **declared** atomic facts induce.
///
/// The emitter reads `loop_.atomics` — the explicit memory-model declaration —
/// and names every `(store, load)` pair on the same location where the store
/// precedes the load, the store's ordering is releasing, and the load's is at
/// least acquire. The claim's `kind` is the store's declared ordering, which is
/// what the checker re-derives.
///
/// A loop that declares no atomics, or declares none in a synchronizing pair,
/// produces no certificate: the ordering relation is a fact about the
/// declaration, and there is no ambient memory model to fall back on.
pub fn ordering_certificates(loop_: &Loop) -> Vec<Certificate> {
    let pair = evidence_pair(loop_);
    let mut out = Vec::new();
    for (s, store) in loop_.atomics.iter().enumerate() {
        if store.op != AtomicOp::Store || !store.ordering.releases() {
            continue;
        }
        for (l, load) in loop_.atomics.iter().enumerate().skip(s + 1) {
            if load.op != AtomicOp::Load || !load.ordering.acquires() {
                continue;
            }
            if !store.same_location(load) {
                continue;
            }
            out.push(Certificate {
                level: "ORDERING".to_string(),
                loop_hash: loop_.hash(),
                pair,
                claim: Claim::Ordering {
                    kind: store.ordering,
                    pair: (s, l),
                },
                witness: Witness::OrderingEvidence { pair: (s, l) },
                checker: "m0-check".to_string(),
            });
        }
    }
    out
}

/// The canonical ordering pair a loop's declared atomics induce, if any.
///
/// The predicate form of [`ordering_certificates`]: the first qualifying
/// `(store, load)` pair, so a caller can ask "does this loop declare a
/// synchronizing pair?" without building a certificate. Both compute the pair
/// the same way, so they cannot drift.
pub fn ordering_pair(atomics: &[AtomicFact]) -> Option<(usize, usize)> {
    for (s, store) in atomics.iter().enumerate() {
        if store.op != AtomicOp::Store || !store.ordering.releases() {
            continue;
        }
        for (l, load) in atomics.iter().enumerate().skip(s + 1) {
            if load.op != AtomicOp::Load
                || !load.ordering.acquires()
                || !store.same_location(load)
            {
                continue;
            }
            return Some((s, l));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::IV;

    /// A perfectly-nested depth-`d` nest whose IVs all step by 1 from 0, with
    /// one affine access pair so the loop is decided and evidenced.
    fn nest(bounds: &[i64]) -> Loop {
        let d = bounds.len();
        let row: i64 = bounds[1..].iter().product();
        let json = format!(
            "{{\"depth\":{},\"ivs\":[{}],\"body\":[{},{}],\"scalars\":[{}]}}",
            d,
            bounds
                .iter()
                .enumerate()
                .map(|(k, b)| format!(
                    "{{\"name\":\"iv{}\",\"lower\":0,\"upper\":{},\"step\":1}}",
                    k, b
                ))
                .collect::<Vec<_>>()
                .join(","),
            format!(
                "{{\"kind\":\"write\",\"base\":\"A\",\"index\":[{}],\"elem_size\":8,\"offset\":0}}",
                (0..d)
                    .map(|k| if k + 1 == d { "1".to_string() } else { row.to_string() })
                    .collect::<Vec<_>>()
                    .join(",")
            ),
            format!(
                "{{\"kind\":\"read\",\"base\":\"A\",\"index\":[{}],\"elem_size\":8,\"offset\":1}}",
                (0..d)
                    .map(|k| if k + 1 == d { "1".to_string() } else { row.to_string() })
                    .collect::<Vec<_>>()
                    .join(",")
            ),
            (0..d)
                .map(|k| format!("{{\"name\":\"iv{}\",\"ty\":\"I64\"}}", k))
                .collect::<Vec<_>>()
                .join(",")
        );
        serde_json::from_str(&json).expect("the generated nest must parse")
    }

    /// F-7: the claim, the named IV, the header and the bound must all describe
    /// the same loop. Before the fix the bound came from `ivs.first()` — the
    /// OUTERMOST IV — while the witness named the innermost, so a nested nest
    /// certified the outer count under the inner name.
    #[test]
    fn f7_a_nested_trip_count_claims_the_count_of_the_iv_it_names() {
        // (bounds, the innermost IV's index, its real trip count)
        let cases: [(&[i64], usize, i64); 5] = [
            (&[9], 0, 9),
            (&[5, 3], 1, 3),
            (&[7, 2], 1, 2),
            (&[2, 3, 5], 2, 5),
            (&[6, 2, 4, 3], 3, 3),
        ];
        for (bounds, inner_var, inner_count) in cases {
            let loop_ = nest(bounds);
            let cert = loop_trip_count_certificate(&loop_, (0, 1), "M0")
                .expect("the nest must produce a trip-count certificate");
            let Witness::TripCountEvidence {
                cfg,
                iv_var,
                bound,
                bound_step,
                ..
            } = &cert.witness
            else {
                panic!("expected TripCountEvidence");
            };
            let Claim::TripCount { count, exit_value } = &cert.claim else {
                panic!("expected a TripCount claim");
            };

            // The witness names the innermost IV …
            assert_eq!(
                *iv_var, inner_var,
                "{:?}: the witness must name the innermost IV",
                bounds
            );
            // … the bound is THAT IV's own upper bound …
            assert_eq!(
                *bound,
                loop_.ivs[inner_var].upper,
                "{:?}: the bound must be the named IV's own upper bound",
                bounds
            );
            // … and the claim is that loop's trip count, not the outer one.
            assert_eq!(
                *count, inner_count,
                "{:?}: the claim must be the named loop's count",
                bounds
            );
            assert_eq!(*exit_value, inner_count);
            assert_eq!(*bound_step, 0, "the CFG's guard is invariant");

            // The CFG's own header guard is the same IV at the same bound, so
            // every field of the certificate describes one loop.
            let guards: Vec<(usize, i64)> = cfg.blocks
                .iter()
                .flat_map(|b| b.guards.iter().map(|g| (g.iv, g.bound)))
                .collect();
            assert_eq!(
                guards,
                vec![(inner_var, loop_.ivs[inner_var].upper)],
                "{:?}: the carried CFG's guard must be the named IV's",
                bounds
            );

            // A depth-1 nest is unchanged: there `ivs.first()` *is* the named
            // IV, which is why every previous fixture passed.
            if bounds.len() == 1 {
                assert_eq!(*count, bounds[0]);
            } else if bounds[0] != inner_count {
                // The old pairing is gone: the outer count is no longer
                // claimed under the inner name.
                assert_ne!(
                    *count, bounds[0],
                    "{:?}: the outermost count must not be claimed",
                    bounds
                );
            }
        }
    }

    /// The invariant the checker's F-3b binding relies on: the CFG a
    /// certificate carries is exactly what `build_cfg_from_loop` +
    /// `build_fud_chains` produce for the loop it was computed from, so the
    /// checker can re-derive it from the loop file and require equality.
    #[test]
    fn the_carried_cfg_is_reproducible_from_the_loop_it_was_built_from() {
        for bounds in [&[9][..], &[5, 3][..], &[2, 3, 5][..]] {
            let loop_ = nest(bounds);
            let cert = loop_trip_count_certificate(&loop_, (0, 1), "M0").expect("a certificate");
            let Witness::TripCountEvidence { cfg, .. } = &cert.witness else {
                panic!("expected TripCountEvidence");
            };
            let raw = build_cfg_from_loop(&loop_).expect("a loop with an IV has a CFG");
            let (rebuilt, _chains) = build_fud_chains(&raw);
            assert_eq!(
                rebuilt, **cfg,
                "{:?}: the carried CFG must be reproducible from the loop",
                bounds
            );

            // … and the scalar-dependence witness carries the same discipline.
            let dd = scalar_dependence_certificate(&loop_, (0, 1), "SCALARDD")
                .expect("a scalar-dependence certificate");
            let Witness::ScalarDependenceEvidence { cfg: dcfg, .. } = &dd.witness else {
                panic!("expected ScalarDependenceEvidence");
            };
            assert_eq!(rebuilt, **dcfg);
        }
    }

    /// A non-unit step is honoured: `for (j = 0; j < 4; j += 2)` runs twice.
    #[test]
    fn f7_a_stepped_inner_iv_claims_its_own_count() {
        let json = r#"{"depth":2,
            "ivs":[{"name":"iv0","lower":0,"upper":10,"step":1},
                   {"name":"iv1","lower":0,"upper":4,"step":2}],
            "body":[{"kind":"write","base":"A","index":[4,1],"elem_size":8,"offset":0},
                    {"kind":"read","base":"A","index":[4,1],"elem_size":8,"offset":1}],
            "scalars":[{"name":"iv0","ty":"I64"},{"name":"iv1","ty":"I64"}]}"#;
        let loop_: Loop = serde_json::from_str(json).unwrap();
        let cert = loop_trip_count_certificate(&loop_, (0, 1), "M0").expect("a certificate");
        let Witness::TripCountEvidence { iv_var, bound, .. } = &cert.witness else {
            panic!("expected TripCountEvidence")
        };
        let Claim::TripCount { count, .. } = &cert.claim else {
            panic!("expected a TripCount claim")
        };
        assert_eq!(*iv_var, 1, "the innermost IV is named");
        assert_eq!(*bound, 4, "its own upper bound");
        assert_eq!(*count, 2, "j = 0, 2 — two iterations");
        assert_eq!(loop_.ivs[1], IV::new("iv1", 0, 4, 2));
    }

    /// A depth-1 loop with one affine access pair, so the trip-count
    /// certificate is the only evidence the decider emits for it.
    fn single(lower: i64, upper: i64, step: i64, op: &str) -> Loop {
        let json = format!(
            "{{\"depth\":1,\"ivs\":[{{\"name\":\"i\",\"lower\":{},\"upper\":{},\"step\":{},\
             \"bound_op\":\"{}\"}}],\"body\":[{{\"kind\":\"write\",\"base\":\"A\",\"index\":[1],\
             \"elem_size\":8,\"offset\":0}},{{\"kind\":\"read\",\"base\":\"A\",\"index\":[1],\
             \"elem_size\":8,\"offset\":1}}]}}",
            lower, upper, step, op
        );
        serde_json::from_str(&json).expect("the generated loop must parse")
    }

    /// The claim and the effective bound a loop's certificate carries.
    fn claim_of(loop_: &Loop) -> (i64, i64, i64) {
        let cert = loop_trip_count_certificate(loop_, (0, 1), "M0").expect("a certificate");
        let Witness::TripCountEvidence { bound, .. } = &cert.witness else {
            panic!("expected TripCountEvidence")
        };
        let Claim::TripCount { count, exit_value } = &cert.claim else {
            panic!("expected a TripCount claim")
        };
        (*bound, *count, *exit_value)
    }

    /// F-8: a `Le` guard admits `upper` itself, so the certified count is the
    /// TRUE iteration count — one more than the `Lt` count the raw `upper`
    /// used to certify.
    ///
    /// `for (i = 0; i <= 5; i++)` runs `i = 0..5` — six iterations, exiting at
    /// 6 — while `for (i = 0; i < 5; i++)` runs five, exiting at 5. The
    /// executor's rule (the half-open range `m0-check`'s `executing_iterations`
    /// enumerates, and `decide::m3::cfg_ascending_bound`'s conversion) makes
    /// the effective exclusive bound of a `Le` guard `upper + 1`.
    #[test]
    fn f8_a_le_loop_certifies_its_true_count() {
        let (bound, count, exit) = claim_of(&single(0, 5, 1, "le"));
        assert_eq!(bound, 6, "the effective bound of `i <= 5` is 6");
        assert_eq!(count, 6, "i = 0..5 — six iterations");
        assert_eq!(exit, 6, "the IV exits at 6");

        // The same shape under `Lt` is unchanged: five iterations.
        let (bound, count, exit) = claim_of(&single(0, 5, 1, "lt"));
        assert_eq!(bound, 5, "the effective bound of `i < 5` is 5");
        assert_eq!(count, 5, "i = 0..4 — five iterations");
        assert_eq!(exit, 5, "the IV exits at 5");

        // A `Le` loop whose domain is empty still counts zero: `i <= 0` from 1
        // never runs, exactly as `i < 1` from 1 does not.
        assert_eq!(claim_of(&single(1, 0, 1, "le")), (1, 0, 1));
        assert_eq!(claim_of(&single(1, 1, 1, "le")), (2, 1, 2));
    }

    /// F-8 with a non-unit step: the count is the number of *lattice* points
    /// the guard admits, so whether `upper` is itself on the lattice decides
    /// whether `Le` differs from `Lt`.
    ///
    /// `for (i = 0; i <= 4; i += 2)` runs `i = 0, 2, 4` — three iterations —
    /// where `i < 4` runs only `0, 2`. `for (i = 0; i <= 5; i += 2)` runs the
    /// same three, because 5 is not on the lattice `0, 2, 4, …`.
    #[test]
    fn f8_a_stepped_le_loop_certifies_its_true_count() {
        // Lattice hit: 4 is on `0, 2, 4, …`, so `Le` runs one more than `Lt`.
        assert_eq!(claim_of(&single(0, 4, 2, "le")), (5, 3, 6));
        assert_eq!(claim_of(&single(0, 4, 2, "lt")), (4, 2, 4));
        // Lattice miss: 5 is not on the lattice, so `Le` and `Lt` agree.
        assert_eq!(claim_of(&single(0, 5, 2, "le")), (6, 3, 6));
        assert_eq!(claim_of(&single(0, 5, 2, "lt")), (5, 3, 6));
    }

    /// F-8: the bound conversion changes only the number the claim is computed
    /// from — the carried CFG still encodes the IV's own guard verbatim
    /// (`Le` against the raw `upper`), which is what lets `m0-check` re-derive
    /// the CFG from the loop file and re-apply the same conversion.
    #[test]
    fn f8_the_carried_cfg_still_encodes_the_ivs_own_guard() {
        let loop_ = single(0, 5, 1, "le");
        let cert = loop_trip_count_certificate(&loop_, (0, 1), "M0").expect("a certificate");
        let Witness::TripCountEvidence { cfg, bound, .. } = &cert.witness else {
            panic!("expected TripCountEvidence")
        };
        // The effective bound is what the count is computed from …
        assert_eq!(*bound, 6);
        // … while the CFG's guard is the IV's own, unconverted.
        let guards: Vec<(usize, i64)> = cfg
            .blocks
            .iter()
            .flat_map(|b| b.guards.iter().map(|g| (g.iv, g.bound)))
            .collect();
        assert_eq!(guards, vec![(0, 5)], "the carried CFG guards `i <= 5`, not `i < 6`");
        assert_eq!(loop_.ivs[0], IV::with_bound_op("i", 0, 5, 1, CmpOp::Le));
    }

    /// F-8: a descending `Gt`/`Ge` guard on the ascending IV this IR requires
    /// (`Loop::validate` mandates `step > 0`) never terminates, so there is no
    /// countable trip count to claim — the emitter declines rather than
    /// certifying a number.
    #[test]
    fn f8_a_descending_guard_on_an_ascending_iv_has_no_count() {
        assert!(loop_trip_count_certificate(&single(0, 5, 1, "gt"), (0, 1), "M0").is_none());
        assert!(loop_trip_count_certificate(&single(0, 5, 1, "ge"), (0, 1), "M0").is_none());
    }
}
