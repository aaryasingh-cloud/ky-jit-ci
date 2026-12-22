//! 2026-10-27 §9.5 amendment: the producer for
//! [`crate::certificate::Claim::Stencil`].
//!
//! Emits the claim when — and only when — the loop is a nearest-neighbor
//! stencil: every dependence its body carries is a single-level distance of
//! exactly ±1, and every other access pair is independent. The dependence set
//! is the shared [`crate::decide::loop_dependences`] computation (the same one
//! the checker re-runs), so the producer asserts nothing the checker cannot
//! re-derive.
//!
//! # Why the completeness half needs no extra work here
//!
//! `loop_dependences` walks **every** ordered same-base pair of the loop and
//! records an entry for exactly those the dispatcher decides `Exact` or
//! `Unknown`; a pair it decides `None` contributes nothing, and a pair on a
//! different base (or two reads) is skipped because it cannot depend. The set
//! is therefore already the complete list of the loop's carried dependences,
//! so "every entry is a unit vector" and "every other same-base pair is
//! independent" are one statement about one set — and a hidden distance-2
//! dependence would show up as an entry and fail the unit-vector test below
//! rather than hiding outside it. That is the property a shift-based SIMD
//! consumer relies on: it moves each vector lane by one element, so a carry it
//! was not told about corrupts the lanes silently.
//!
//! # Why an empty set emits nothing
//!
//! A loop with no carried dependence is a Doall, and `Claim::None` /
//! `Claim::LoopKind` already speak for it. A `Stencil` claim there would be
//! noise at best and misleading at worst (it reads as "carried by one"), so
//! the producer requires a non-empty set.

use crate::certificate::{Certificate, Claim, Witness};
use crate::decide::loop_dependences;
use crate::ir::dependence::Dependence;
use crate::ir::Loop;

/// Whether `distance` is a **unit vector**: ±1 at exactly one level and 0 at
/// every other.
///
/// The length must be the loop's `depth`. A shorter vector does not describe
/// the levels it omits, so accepting one would certify a distance the
/// dependence never stated — the conservative answer for a vector of the wrong
/// length is "not a unit vector", which withholds the claim rather than
/// over-stating it.
///
/// A unit vector is necessarily **cross-iteration**: one component is ±1, so
/// the vector is not all-zero, so [`Dependence::is_loop_independent`] is false
/// and [`Dependence::is_loop_carried`] is true. That is why the carried half
/// of the stencil property needs no separate test — see
/// [`is_stencil_dependence`].
pub fn is_unit_vector(distance: &[i64], depth: usize) -> bool {
    if distance.len() != depth {
        return false;
    }
    let mut non_zero = 0usize;
    for &d in distance {
        match d {
            0 => {}
            1 | -1 => non_zero += 1,
            // |d| >= 2 at some level: a multi-element shift, which is exactly
            // the shape that would corrupt a consumer's shifted lanes.
            _ => return false,
        }
    }
    // Exactly one level may carry the ±1. An all-zero vector is a
    // same-iteration dependence (not a stencil carry), and a vector with two
    // non-zero components is a diagonal shift, not a nearest-neighbour one.
    non_zero == 1
}

/// Whether one recorded dependence is a stencil's: a single-level ±1 carry.
///
/// The carried test is [`Dependence::is_loop_carried`], which is implied by
/// the unit-vector test (see [`is_unit_vector`]) and is checked anyway so the
/// two halves of the property are stated where they are asserted. It also
/// refuses an `unknown` edge outright: such an edge carries the empty distance
/// vector, so it fails the unit-vector test on its own, and a pair the
/// dispatcher could not decide is a pair whose distance this claim must not
/// guess.
pub fn is_stencil_dependence(d: &Dependence, depth: usize) -> bool {
    d.is_loop_carried() && is_unit_vector(&d.distance, depth)
}

/// Whether `deps` is a stencil's dependence set: non-empty, with every entry a
/// single-level ±1 carry.
///
/// The non-emptiness is part of the property, not a formality — see the module
/// docs. The checker requires exactly the same predicate of the set it
/// re-derives, so the claim is accepted iff the property is reproducible.
pub fn is_stencil_set(deps: &[Dependence], depth: usize) -> bool {
    !deps.is_empty() && deps.iter().all(|d| is_stencil_dependence(d, depth))
}

/// The stencil certificate for `loop_`, or `None` when the loop is not a
/// nearest-neighbor stencil (or its dependence set cannot be established).
///
/// The dependence set is rebuilt with [`crate::decide::loop_dependences`] —
/// the same computation the checker's arm re-runs — and the claim is emitted
/// exactly when that set is non-empty and every entry is a single-level ±1
/// carry. A loop whose set is empty (a Doall), whose set holds a distance of
/// magnitude 2 or more, or whose set holds an undecided pair produces **no**
/// certificate: none of those is a nearest-neighbour stencil, and an
/// unemitted claim changes no decision.
pub fn stencil_certificate(loop_: &Loop) -> Option<Certificate> {
    let deps = loop_dependences(loop_);
    if !is_stencil_set(&deps, loop_.depth) {
        return None;
    }
    Some(Certificate {
        level: "STENCIL".to_string(),
        loop_hash: loop_.hash(),
        pair: crate::certificate::emit::evidence_pair(loop_),
        claim: Claim::Stencil,
        witness: Witness::Phase5Evidence { loop_: Box::new(loop_.clone()) },
        checker: "m0-check".to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::dependence::DepKind;
    use crate::ir::{Access, AccessKind, IV, OffsetValue};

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
            index_kind: crate::ir::IndexKind::Affine,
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

    #[test]
    fn unit_vector_accepts_exactly_one_pm_one_component() {
        assert!(is_unit_vector(&[1], 1));
        assert!(is_unit_vector(&[-1], 1));
        assert!(is_unit_vector(&[1, 0], 2));
        assert!(is_unit_vector(&[0, -1], 2));
        assert!(is_unit_vector(&[0, 0, 1], 3));
        // All zero: a same-iteration dependence, not a carry.
        assert!(!is_unit_vector(&[0], 1));
        assert!(!is_unit_vector(&[0, 0], 2));
        // Magnitude 2 or more at some level.
        assert!(!is_unit_vector(&[2], 1));
        assert!(!is_unit_vector(&[-2], 1));
        assert!(!is_unit_vector(&[1, 2], 2));
        // Two non-zero components: a diagonal shift.
        assert!(!is_unit_vector(&[1, 1], 2));
        assert!(!is_unit_vector(&[1, -1], 2));
        // A vector that does not speak for every level.
        assert!(!is_unit_vector(&[1, 0], 3));
        assert!(!is_unit_vector(&[], 1));
    }

    #[test]
    fn the_nearest_neighbour_loop_emits_the_claim() {
        let l = loop1(
            vec![
                acc(AccessKind::Write, 1, 0),
                acc(AccessKind::Read, 1, -1),
            ],
            0,
            64,
            1,
        );
        let c = stencil_certificate(&l).expect("a[i] = a[i-1] is a stencil");
        assert_eq!(c.level, "STENCIL");
        assert_eq!(c.loop_hash, l.hash());
        assert_eq!(c.pair, (0, 1));
        assert!(matches!(c.claim, Claim::Stencil), "got {:?}", c.claim);
        assert_eq!(c.checker, "m0-check");
        match &c.witness {
            Witness::Phase5Evidence { loop_ } => assert_eq!(loop_.hash(), l.hash()),
            other => panic!("wrong witness: {:?}", other),
        }
    }

    #[test]
    fn a_distance_two_loop_emits_nothing() {
        let l = loop1(
            vec![
                acc(AccessKind::Write, 1, 0),
                acc(AccessKind::Read, 1, -2),
            ],
            0,
            64,
            1,
        );
        assert!(stencil_certificate(&l).is_none());
    }

    #[test]
    fn a_doall_map_emits_nothing() {
        // `b[i] = a[i]`: different bases, so no dependence at all.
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
            depth: 1,
            ivs: vec![IV::new("i", 0, 64, 1)],
            body,
            recursion: None,
            chase: None,
            assertions: vec![],
            scalars: vec![],
            stmts: None,
            atomics: vec![],
        };
        assert!(stencil_certificate(&doall).is_none());
    }

    #[test]
    fn a_same_iteration_dependence_emits_nothing() {
        // `A[i] = A[i]`: a real dependence at distance 0, which is not a carry.
        let l = loop1(
            vec![
                acc(AccessKind::Write, 1, 0),
                acc(AccessKind::Read, 1, 0),
            ],
            0,
            64,
            1,
        );
        assert!(stencil_certificate(&l).is_none());
    }

    #[test]
    fn an_undecided_pair_emits_nothing() {
        // `A[i] = A[2*i]`: four distances, so the dispatcher answers Unknown
        // and the set holds a conservative edge with no distance at all.
        let l = loop1(
            vec![
                acc(AccessKind::Write, 1, 0),
                acc(AccessKind::Read, 2, 0),
            ],
            0,
            64,
            1,
        );
        let deps = loop_dependences(&l);
        assert!(
            deps.iter().any(|d| d.unknown),
            "the shape must reach the conservative edge, got {:?}",
            deps
        );
        assert!(stencil_certificate(&l).is_none());
    }

    #[test]
    fn a_stepped_lattice_with_no_executed_collision_emits_nothing() {
        // `for (i = 0; i < 8; i += 2) A[i] = A[i-1]` — the write and the read
        // never meet on the lattice the loop really runs.
        let l = loop1(
            vec![
                acc(AccessKind::Write, 1, 0),
                acc(AccessKind::Read, 1, -1),
            ],
            0,
            8,
            2,
        );
        assert!(stencil_certificate(&l).is_none());
    }

    #[test]
    fn a_two_level_unit_vector_is_a_stencil() {
        // `A[i][j] = A[i-1][j]` on an 8-wide row: the write names `8i + j`, the
        // read `8i + j - 8`, so the distance is (+1, 0) — one level, ±1.
        let l = Loop {
            depth: 2,
            ivs: vec![
                IV::new("i", 0, 8, 1),
                IV::new("j", 0, 8, 1),
            ],
            body: vec![
                Access {
    array_length: None,
                    index: vec![8, 1],
                    ..acc(AccessKind::Write, 0, 0)
                },
                Access {
    array_length: None,
                    index: vec![8, 1],
                    ..acc(AccessKind::Read, 0, -8)
                },
            ],
            recursion: None,
            chase: None,
            assertions: vec![],
            scalars: vec![],
            stmts: None,
            atomics: vec![],
        };
        let deps = loop_dependences(&l);
        assert_eq!(deps.len(), 2, "both ordered pairs carry: {:?}", deps);
        for d in &deps {
            assert!(is_stencil_dependence(d, 2), "{:?}", d);
        }
        let c = stencil_certificate(&l).expect("a one-row shift is a stencil");
        assert!(matches!(c.claim, Claim::Stencil), "got {:?}", c.claim);
    }

    #[test]
    fn the_row_major_wrap_is_not_a_stencil() {
        // `A[i][j] = A[i][j+1]` on an 8-wide row: the write names `8i + j`, the
        // read `8i + j + 1`. The colliding pairs are (i, j) against (i, j-1)
        // and (i, j) against (i+1, j+7), so the true distance set holds
        // (0, -1) and (-1, 7) — two vectors, neither of them the only one, so
        // the dispatcher answers Unknown and the set holds an edge with no
        // distance at all.
        let l = Loop {
            depth: 2,
            ivs: vec![
                IV::new("i", 0, 8, 1),
                IV::new("j", 0, 8, 1),
            ],
            body: vec![
                Access {
    array_length: None,
                    index: vec![8, 1],
                    ..acc(AccessKind::Write, 0, 0)
                },
                Access {
    array_length: None,
                    index: vec![8, 1],
                    ..acc(AccessKind::Read, 0, 1)
                },
            ],
            recursion: None,
            chase: None,
            assertions: vec![],
            scalars: vec![],
            stmts: None,
            atomics: vec![],
        };
        let deps = loop_dependences(&l);
        assert!(
            deps.iter().any(|d| d.unknown),
            "the wrap shape must reach the conservative edge, got {:?}",
            deps
        );
        assert!(stencil_certificate(&l).is_none());
    }

    #[test]
    fn a_write_write_shift_is_a_stencil() {
        // `A[i] = 1; A[i+1] = 2` — an output dependence at distance -1.
        let l = loop1(
            vec![
                acc(AccessKind::Write, 1, 0),
                acc(AccessKind::Write, 1, 1),
            ],
            0,
            64,
            1,
        );
        let c = stencil_certificate(&l).expect("a unit output carry is a stencil");
        assert!(matches!(c.claim, Claim::Stencil), "got {:?}", c.claim);
        // And the reverse pair is the mirror image: both entries are unit
        // vectors, which is what the checker re-derives.
        let deps = loop_dependences(&l);
        assert_eq!(deps.len(), 2, "both ordered pairs carry: {:?}", deps);
        for d in &deps {
            assert_eq!(d.kind, DepKind::Output);
            assert!(is_stencil_dependence(d, 1), "{:?}", d);
        }
    }
}
