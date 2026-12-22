//! 2026-10-27 §9.5 amendment: the checker arm for [`m0::certificate::Claim::Stencil`].
//!
//! The claim certifies that a loop is a **nearest-neighbor stencil**: every
//! dependence its body carries is a single-level distance of exactly ±1, and
//! every other access pair is independent. A consumer (a shift-based SIMD
//! emitter) relies on the *completeness* of that statement — a hidden
//! distance-2 dependence would silently corrupt the shifted lanes — so the
//! re-derivation below rebuilds the loop's full dependence set and inspects
//! every pair, exactly as `Claim::LoopKind`'s arm does.
//!
//! # What is re-derived, and what is taken on trust
//!
//! Nothing about the dependences is taken on trust. The set is rebuilt with
//! [`m0::decide::loop_dependences`] — the same dispatcher-driven computation
//! the producer ran, walking every ordered same-base pair and recording an
//! entry for each pair it decides `Exact` or `Unknown` — so the arm sees the
//! loop's *complete* carried set rather than the pairs a certificate chose to
//! name. The claim itself is a unit variant: it carries no distance, no level
//! and no pair, so there is no field of it to disagree with. The only thing
//! that can be wrong is the property, and the property is checked against the
//! set the loop on disk really produces.
//!
//! # Why an empty set is refused
//!
//! A loop with no carried dependence is a Doall, which `Claim::None` and
//! `Claim::LoopKind` already speak for. Accepting a `Stencil` claim over one
//! would certify a carry that does not exist — the same class of error as
//! accepting one over a distance-2 loop, and it is refused for the same
//! reason.

use m0::decide::{loop_dependences, stencil};
use m0::ir::dependence::Dependence;
use m0::ir::Loop;

/// Re-derive the stencil property from `loop_` (the hash-bound loop on disk).
///
/// Returns `Ok(())` when every carried pair's distance vector is a unit
/// vector (±1 at exactly one level, 0 elsewhere) and every other pair is
/// independent; `Err` with the reason otherwise.
///
/// The three refusals, each of which is a REJECT:
///
/// - a **malformed** loop (one [`Loop::validate`] rejects) — the arm will not
///   reason about a loop whose shape it cannot read;
/// - an **empty** dependence set — a Doall, which carries nothing and so is
///   not a stencil;
/// - an entry that is **not a single-level ±1 carry** — a distance of
///   magnitude 2 or more (the shape that corrupts a consumer's shifted
///   lanes), a same-iteration distance of 0, a diagonal shift with two
///   non-zero components, a distance vector that does not speak for every
///   level, or an `unknown` edge (a pair the dispatcher could not decide, so
///   its distance is not something this claim may guess).
pub fn verify(loop_: &Loop) -> Result<(), String> {
    // The caller in `main.rs` already hash-bound and validated the loop; the
    // guard is repeated here so the arm is safe on its own — a malformed loop
    // is refused rather than indexed into.
    loop_.validate().map_err(|e| format!("stencil claim on a malformed loop: {}", e))?;

    let deps = loop_dependences(loop_);
    if deps.is_empty() {
        return Err(format!(
            "stencil claim on a loop with no carried dependence: the dependence \
             set of the hash-bound loop is empty, so the loop is Doall rather \
             than a nearest-neighbour stencil (depth {})",
            loop_.depth
        ));
    }

    for d in &deps {
        check_edge(d, loop_.depth)?;
    }
    Ok(())
}

/// One entry's half of the property, with the refusal naming the pair and the
/// distance that failed it.
fn check_edge(d: &Dependence, depth: usize) -> Result<(), String> {
    // An `unknown` edge is a pair the dispatcher could not decide: it may be
    // any dependence, so its distance is not a fact this claim may assert.
    // It carries the empty distance vector, so the unit-vector test refuses
    // it too — this arm is what names the reason.
    if d.unknown {
        return Err(format!(
            "stencil claim contradicted by an undecided pair: pair ({}, {}) kind \
             {:?} has no decided distance, so the loop's carried set is not \
             fully established",
            d.src, d.dst, d.kind
        ));
    }
    // A same-iteration dependence is not a carry. A unit vector implies this
    // (one component is ±1, so the vector is not all-zero), and the test is
    // made explicitly so the two halves of the property are both stated.
    if !d.is_loop_carried() {
        return Err(format!(
            "stencil claim contradicted by a loop-independent dependence: pair \
             ({}, {}) kind {:?} has the all-zero distance {:?}",
            d.src, d.dst, d.kind, d.distance
        ));
    }
    if !stencil::is_unit_vector(&d.distance, depth) {
        return Err(format!(
            "stencil claim contradicted by pair ({}, {}): kind {:?}, distance \
             {:?} is not a unit vector (±1 at exactly one level, 0 at every \
             other) for a depth-{} loop",
            d.src, d.dst, d.kind, d.distance, depth
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use m0::certificate::Claim;
    use m0::ir::{Access, AccessKind, IV, OffsetValue};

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
            index_kind: m0::ir::IndexKind::Affine,
        }
    }

    fn loop1(body: Vec<Access>, lo: i64, hi: i64, step: i64) -> Loop {
        Loop {
            depth: 1,
            ivs: vec![IV::new("i", lo, hi, step)],
            body,
            recursion: None,
            chase: None,
            assertions: vec![],
            scalars: vec![],
            stmts: None,
            atomics: vec![],
        }
    }

    /// `a[i] = a[i-1] + b[i]`: the canonical stencil. The third access is on a
    /// different base, so it contributes no edge and the set the arm
    /// re-derives is exactly the one carried pair (both directions).
    #[test]
    fn the_nearest_neighbour_loop_is_accepted() {
        let l = loop1(
            vec![
                acc(AccessKind::Write, 1, 0),
                acc(AccessKind::Read, 1, -1),
                Access {
    array_length: None,
                    base: "B".into(),
                    ..acc(AccessKind::Read, 1, 0)
                },
            ],
            0,
            64,
            1,
        );
        let deps = loop_dependences(&l);
        assert_eq!(deps.len(), 2, "only the A pair carries: {:?}", deps);
        assert!(verify(&l).is_ok(), "{:?}", verify(&l));
    }

    #[test]
    fn a_two_access_stencil_is_accepted() {
        let l = loop1(
            vec![
                acc(AccessKind::Write, 1, 0),
                acc(AccessKind::Read, 1, -1),
            ],
            0,
            64,
            1,
        );
        assert!(verify(&l).is_ok(), "{:?}", verify(&l));
    }

    /// `a[i] = a[i-2] + b[i]`: a distance-2 carry, refused with the pair named.
    #[test]
    fn a_distance_two_carry_is_refused() {
        let l = loop1(
            vec![
                acc(AccessKind::Write, 1, 0),
                acc(AccessKind::Read, 1, -2),
            ],
            0,
            64,
            1,
        );
        let err = verify(&l).expect_err("a distance-2 carry is not a stencil");
        assert!(err.contains("pair (0, 1)"), "{}", err);
        assert!(err.contains("unit vector"), "{}", err);
    }

    /// A Doall map: an empty dependence set, refused.
    #[test]
    fn a_doall_is_refused() {
        let l = loop1(
            vec![
                acc(AccessKind::Write, 1, 0),
                acc(AccessKind::Read, 1, 0),
            ],
            0,
            64,
            1,
        );
        let mut body = l.body;
        body[1].base = "B".into();
        let doall = Loop {
            body,
            ..l
        };
        let err = verify(&doall).expect_err("a Doall carries nothing");
        assert!(err.contains("no carried dependence"), "{}", err);
    }

    /// `A[i] = A[i]`: a real dependence at distance 0, refused as a
    /// same-iteration carry rather than a stencil one.
    #[test]
    fn a_same_iteration_dependence_is_refused() {
        let l = loop1(
            vec![
                acc(AccessKind::Write, 1, 0),
                acc(AccessKind::Read, 1, 0),
            ],
            0,
            64,
            1,
        );
        let err = verify(&l).expect_err("distance 0 is not a stencil carry");
        assert!(err.contains("pair (0, 1)"), "{}", err);
    }

    /// `A[i] = A[2*i]`: an undecided pair, refused as an unestablished set.
    #[test]
    fn an_undecided_pair_is_refused() {
        let l = loop1(
            vec![
                acc(AccessKind::Write, 1, 0),
                acc(AccessKind::Read, 2, 0),
            ],
            0,
            64,
            1,
        );
        let err = verify(&l).expect_err("an undecided pair is not a stencil");
        assert!(err.contains("undecided pair"), "{}", err);
    }

    /// A malformed loop is refused rather than indexed into.
    #[test]
    fn a_malformed_loop_is_refused() {
        let mut l = loop1(
            vec![
                acc(AccessKind::Write, 1, 0),
                acc(AccessKind::Read, 1, -1),
            ],
            0,
            64,
            1,
        );
        l.ivs.clear();
        let err = verify(&l).expect_err("a loop with no IV is malformed");
        assert!(err.contains("malformed"), "{}", err);
    }

    /// The claim variant the arm answers for: a unit variant, so there is no
    /// field of it to disagree with — the property is the whole content.
    #[test]
    fn the_claim_is_a_unit_variant() {
        let c = Claim::Stencil;
        assert!(!matches!(c, Claim::Exact(_) | Claim::Level(_) | Claim::Direction(_)));
    }
}
