//! M7 — hash functions.
//!
//! Handles index expressions of the form
//!     ((iv * c) >> shift) & mask
//! where `iv` is the single loop IV, `c` is a 64-bit multiplier,
//! `shift` is a logical right shift, and `mask` is a bitwise AND mask.
//!
//! Decision procedure (depth-1 only):
//!   1. Both accesses have `IndexKind::Hash(_)` with the SAME HashExpr.
//!   2. Enumerate `hash(i)` for `i` over the IV range. Cap at 65536.
//!   3. Build the collision map: for each hash value, which IVs produce it.
//!   4. If no collision (hash injective on the domain) → `Claim::None`.
//!   5. If a collision at (i, j) with `hash(i) == hash(j)` and `i != j`,
//!      emit `Claim::Exact([j - i])` with that witness.
//!   6. If enumeration exceeds cap → `Unknown`.
//!
//! Refutations (step 4) are additionally bounded by the *checker's* budget:
//! `m0-check` has no closed-form arm for a hash subscript, so it re-proves an
//! absence claim by walking the pair itself, and it refuses a walk past its own
//! caps. See [`refutation_fits_checker_budget`](super::m0::refutation_fits_checker_budget).
//!
//! That walk is also *fail-closed*: `refutation_location` computes a location
//! with `checked_add` and answers `None` — "this iteration names no location" —
//! when `hash(iv) + offset` does not fit in an `i64`, and the first such
//! iteration refuses the whole absence claim. M7 mirrors that strictness: an
//! overflowing iteration is not given a saturated stand-in location, and an
//! absence over a domain containing one is declined to `Unknown` rather than
//! certified. See [`locations_resolve`].

use super::Decision;
use crate::certificate::{CConstraint, Certificate, Claim, Witness};
use crate::ir::*;

const ENUM_CAP: usize = 65536;

/// Enumerate the (iv, hash) pairs for a depth-1 loop.
fn enumerate_hashes(iv: &IV, h: &HashExpr) -> Option<Vec<(i64, i64)>> {
    if iv.step <= 0 || iv.lower >= iv.upper {
        return None;
    }
    let count = ((iv.upper - iv.lower) as u64 + (iv.step as u64) - 1) / (iv.step as u64);
    if count as usize > ENUM_CAP {
        return None;
    }
    let mut out = Vec::with_capacity(count as usize);
    let mut v = iv.lower;
    while v < iv.upper {
        out.push((v, h.eval(v)));
        v = v.checked_add(iv.step)?;
    }
    Some(out)
}

/// Whether every iteration of the enumerated domain names a location
/// `m0-check` can resolve for an access with this `offset`.
///
/// The checker's `refutation_location` adds the offset to `hash(iv)` with
/// `checked_add` and answers `None` when the sum does not fit in an `i64`; its
/// enumeration arm then refuses the whole absence claim rather than skip the
/// iteration. So a refutation is only confirmable where every location on both
/// sides resolves, and this predicate is the producer-side mirror of that rule
/// — deliberately *not* narrowed to "both sides fail at the same index": the
/// checker's walk bails out on the first unresolvable location it meets,
/// whichever side it is on and whatever the partner iteration names.
///
/// The domain is the one [`enumerate_hashes`] already walked, which is the
/// loop's own lattice. A guard would narrow it further (the checker walks the
/// guard-narrowed domain), so this is conservative in exactly one direction: it
/// can decline a refutation the checker would have confirmed, never the
/// reverse.
fn locations_resolve(entries: &[(i64, i64)], offset: i64) -> bool {
    entries.iter().all(|(_, hash)| hash.checked_add(offset).is_some())
}

pub fn decide(loop_: &Loop, p: usize, q: usize) -> (Decision, Option<Certificate>) {
    let ap = &loop_.body[p];
    let aq = &loop_.body[q];

    fn hash_of(a: &Access) -> Option<&HashExpr> {
        match &a.index_kind {
            IndexKind::Hash(h) => Some(h),
            _ => None,
        }
    }

    let hp = match hash_of(ap) {
        Some(h) => h,
        None => return (Decision::Unknown("M7: p is not hash-indexed".into()), None),
    };
    let hq = match hash_of(aq) {
        Some(h) => h,
        None => return (Decision::Unknown("M7: q is not hash-indexed".into()), None),
    };

    if hp != hq {
        return (
            Decision::Unknown("M7: accesses use different hash functions".into()),
            None,
        );
    }

    if ap.base != aq.base {
        return (Decision::None, None);
    }
    if loop_.depth != 1 {
        return (Decision::Unknown("M7: depth>1 unsupported".into()), None);
    }

    let entries = match enumerate_hashes(&loop_.ivs[0], hp) {
        Some(e) => e,
        None => {
            return (
                Decision::Unknown("M7: cannot enumerate hash values (too large)".into()),
                None,
            )
        }
    };

    // Enumerate locations on both sides and look for a collision.
    //
    // Location of the write at IV i is `hash(i) + offset_p`.
    // Location of the read at IV j is `hash(j) + offset_q`.
    // A dependence exists iff some (i, j) in the domain produces
    // equal locations. We build a map from read-location to a
    // witnessing IV, then walk the write side looking for a match.
    //
    // This is correct by construction: the witness's locations are
    // computed exactly the way the checker computes them, so if we
    // find a match here, the checker will accept.
    use std::collections::HashMap;
    let offset_p = match ap.offset.as_const() {
        Some(v) => v,
        None => return (Decision::Unknown("symbolic offset".into()), None),
    };
    let offset_q = match aq.offset.as_const() {
        Some(v) => v,
        None => return (Decision::Unknown("symbolic offset".into()), None),
    };

    // F-6 (the checker's strict evaluator): the location of an access at IV `v`
    // is `hash(v) + offset`, and it names a location only when that sum fits in
    // an `i64`. `m0-check`'s `refutation_location` adds with `checked_add` and
    // answers `None` when it does not, and `no_dependence_by_enumeration` reads
    // the first such iteration as a refusal of the entire absence claim. This
    // level used to saturate instead, which fabricated a location the checker
    // cannot derive and — at the `i64::MAX` sentinel two independent overflows
    // share — a collision that does not exist. It now reads an overflowing
    // iteration as naming no location, which is the IR's own fail-closed rule
    // (H-2) and the reading the brute-force oracle in `tests/loop_fuzz.rs`
    // takes, and the absence arm below declines rather than certify a
    // refutation the checker must refuse.
    let mut read_by_loc: HashMap<i64, Vec<i64>> = HashMap::new();
    for (iv_q, hash_q) in &entries {
        match hash_q.checked_add(offset_q) {
            Some(loc_q) => {
                // F-1: keep EVERY read IV per location, not just the smallest,
                // so the uniqueness gate sees the whole colliding-pair set.
                read_by_loc.entry(loc_q).or_default().push(*iv_q);
            }
            None => continue,
        }
    }

    let mut gate = super::m4::DistanceGate::new();
    'outer: for (iv_p, hash_p) in &entries {
        let loc_p = match hash_p.checked_add(offset_p) {
            Some(v) => v,
            None => continue,
        };
        if let Some(ivs_q) = read_by_loc.get(&loc_p) {
            for &iv_q in ivs_q {
                if gate.note(&[*iv_p], &[iv_q]) {
                    break 'outer;
                }
            }
        }
    }

    match gate.uniqueness() {
        // Two or more distances: the certificate would name one of several.
        // B.2 (the §9.5 amendment): the verdict stays Unknown and the artifact
        // gains the `CarriedDependence` existence claim, witnessed by the
        // gate's first colliding pair.
        super::m4::DistanceUniqueness::NotUnique => (
            Decision::Unknown("M7: dependence distance is not unique (F-1)".into()),
            super::m0::carried_dependence_from_gate(loop_, (p, q), "M7", &gate),
        ),
        // Exactly one distance, witnessed by the first pair that realized it.
        super::m4::DistanceUniqueness::Unique => {
            let (wi, wj) = gate.witness().expect("a Unique gate recorded a pair");
            let (iv_p, iv_q) = (wi[0], wj[0]);
            let d = vec![iv_q - iv_p];
            let cert = Certificate {
                level: "M7".into(),
                loop_hash: loop_.hash(),
                pair: (p, q),
                claim: Claim::Exact(d.clone()),
                witness: Witness::IntSolution {
                    i: vec![iv_p],
                    j: vec![iv_q],
                },
                checker: "m0-check-v1".into(),
            };
            (Decision::Exact(d), Some(cert))
        }
        // Exhaustive enumeration found no overlapping location: no dependence.
        super::m4::DistanceUniqueness::Unproven => {
            // F-6: `m0-check` re-proves this absence by enumerating the pair —
            // `refutation_holds` has no closed-form arm for a hash subscript, so
            // the walk is the only thing that can confirm it — and it refuses a
            // walk past its own budget (4096 executing iterations per access,
            // `1 << 22` for the pair). M7's own cap is 65536, so a domain this
            // level can still enumerate may already be past what the checker can
            // re-derive; emitting the certificate anyway would only write an
            // artifact its own checker must reject. Decline instead: `Unknown`
            // is always sound, and raising the checker's cap is not an option
            // (AGENTS.md §5.2).
            if !super::m0::refutation_fits_checker_budget(loop_, p, q) {
                return (
                    Decision::Unknown(
                        "M7: refutation exceeds the checker's enumeration budget".into(),
                    ),
                    None,
                );
            }
            // F-6, the strict evaluator: the budget above is only half of what
            // `m0-check` demands of a refutation. Its pair walk is fail-closed
            // on a location it cannot resolve — `refutation_location` answers
            // `None` for an iteration whose `hash(iv) + offset` does not fit,
            // and `no_dependence_by_enumeration` treats the first one as
            // "the absence claim is not established". Skipping such an
            // iteration (the reading this level and the brute-force oracle
            // share, and the IR's H-2 rule) proves the absence over the
            // *remaining* domain, which is not the domain the checker walks.
            // A certificate for it would be refused, so the claim is declined:
            // `Unknown` is always sound, and an unusable artifact for a correct
            // verdict is still a defect.
            if !locations_resolve(&entries, offset_p) || !locations_resolve(&entries, offset_q) {
                return (
                    Decision::Unknown(
                        "M7: an iteration names no location the checker can resolve \
                         (hash + offset overflows), so the refutation is refused"
                            .into(),
                    ),
                    None,
                );
            }
            let cert = Certificate {
                level: "M7".into(),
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
            (Decision::None, Some(cert))
        }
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

    fn acc_hash(kind: AccessKind, h: HashExpr, offset: i64) -> Access {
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
            index_kind: IndexKind::Hash(h),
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
    fn hash_eval_identity() {
        // c=1, shift=0, mask=all ones → identity
        let h = HashExpr { c: 1, shift: 0, mask: -1 };
        assert_eq!(h.eval(0), 0);
        assert_eq!(h.eval(5), 5);
        assert_eq!(h.eval(100), 100);
    }

    #[test]
    fn hash_eval_shift() {
        // c=1, shift=1, mask=all ones → i >> 1
        let h = HashExpr { c: 1, shift: 1, mask: -1 };
        assert_eq!(h.eval(0), 0);
        assert_eq!(h.eval(1), 0);
        assert_eq!(h.eval(2), 1);
        assert_eq!(h.eval(3), 1);
        assert_eq!(h.eval(4), 2);
    }

    #[test]
    fn hash_eval_multiply_shift_mask() {
        // Knuth-style: (i * 2654435761) >> 16 & 0xff
        let h = HashExpr {
            c: 2654435761,
            shift: 16,
            mask: 0xff,
        };
        // Just check it runs and produces a value in [0, 255]
        for i in 0..100 {
            let v = h.eval(i);
            assert!((0..=255).contains(&v), "out of range: {}", v);
        }
    }

    #[test]
    fn decide_same_hash_same_offset() {
        // A[hash(i)] = A[hash(i)] with identical hash, offset 0
        // → EXACT [0] (identity witness at i=0)
        let h = HashExpr { c: 1, shift: 0, mask: -1 };
        let l = make_loop_1d(0, 16, vec![
            acc_hash(AccessKind::Write, h.clone(), 0),
            acc_hash(AccessKind::Read,  h, 0),
        ]);
        let (d, cert) = decide(&l, 0, 1);
        assert!(matches!(d, Decision::Exact(ref v) if v == &vec![0]));
        assert_eq!(cert.unwrap().level, "M7");
    }

    #[test]
    fn decide_hash_collision_shift() {
        // (i >> 1) has collisions: 0,1 → 0; 2,3 → 1.
        // The first collision is at (0, 1) with hash both 0.
        // Distance = 1 - 0 = 1.
        let h = HashExpr { c: 1, shift: 1, mask: -1 };
        let l = make_loop_1d(0, 4, vec![
            acc_hash(AccessKind::Write, h.clone(), 0),
            acc_hash(AccessKind::Read,  h, 0),
        ]);
        let (d, _) = decide(&l, 0, 1);
        // The hash `i >> 1` is not injective: over [0,4) it maps
        // {0,1} -> 0 and {2,3} -> 1, so the colliding pairs are
        // (0,0),(0,1),(1,0),(1,1),(2,2),(2,3),(3,2),(3,3) and the true
        // distance set is {-1, 0, 1} -- three vectors, not one. That is
        // audit finding F-1, and the uniqueness gate refuses to certify
        // any single one of them, so the honest verdict is Unknown.
        assert!(
            matches!(&d, Decision::Unknown(r) if r == "M7: dependence distance is not unique (F-1)"),
            "got {:?}",
            d
        );
    }

    #[test]
    fn decide_too_large_returns_unknown() {
        let h = HashExpr { c: 1, shift: 0, mask: -1 };
        let l = make_loop_1d(0, 200_000, vec![
            acc_hash(AccessKind::Write, h.clone(), 0),
            acc_hash(AccessKind::Read,  h, 0),
        ]);
        let (d, _) = decide(&l, 0, 1);
        assert!(matches!(d, Decision::Unknown(_)));
    }

    #[test]
    fn decide_different_hashes_unknown() {
        let h1 = HashExpr { c: 1, shift: 0, mask: -1 };
        let h2 = HashExpr { c: 2, shift: 0, mask: -1 };
        let l = make_loop_1d(0, 8, vec![
            acc_hash(AccessKind::Write, h1, 0),
            acc_hash(AccessKind::Read,  h2, 0),
        ]);
        let (d, _) = decide(&l, 0, 1);
        assert!(matches!(d, Decision::Unknown(_)));
    }

    // ================================================================
    // F-6: a refutation is only worth emitting where `m0-check` can
    // re-prove it. The checker has no closed-form arm for a hash
    // subscript, so it walks the pair inside its own budget — 4096
    // executing iterations per access, `1 << 22` for the pair — and
    // refuses a walk past it. M7's own cap is 65536, so there is a
    // band of domains the level can enumerate and the checker cannot.
    // ================================================================

    /// An injective hash whose image is the even numbers, paired with
    /// accesses whose offsets differ by one: the write side lands only
    /// on even locations, the read side only on odd ones, so no pair
    /// collides at any domain size. That makes the refutation itself
    /// correct and leaves the checker's budget as the only question.
    fn even_hash() -> HashExpr {
        HashExpr { c: 2, shift: 0, mask: -1 }
    }

    #[test]
    fn f6_wide_domain_refutation_is_declined() {
        // 5000 iterations: inside M7's 65536 cap, past the checker's
        // 4096 per-access cap.
        let l = make_loop_1d(0, 5000, vec![
            acc_hash(AccessKind::Write, even_hash(), 0),
            acc_hash(AccessKind::Read,  even_hash(), 1),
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
        // The same shape at 2000 iterations: the pair walk is 4M, inside
        // the checker's `1 << 22`, so the absence is still certified.
        // This is the case the guard must not swallow.
        let l = make_loop_1d(0, 2000, vec![
            acc_hash(AccessKind::Write, even_hash(), 0),
            acc_hash(AccessKind::Read,  even_hash(), 1),
        ]);
        let (d, c) = decide(&l, 0, 1);
        assert!(matches!(d, Decision::None), "got {:?}", d);
        let cert = c.expect("an in-budget refutation keeps its certificate");
        assert!(matches!(cert.claim, Claim::None));
        assert!(matches!(cert.witness, Witness::UnsatProof { .. }));
    }

    #[test]
    fn f6_budget_matches_the_shared_helper() {
        // The guard is the shared helper, not a second copy of the caps:
        // whatever it says about a loop is what the producer acts on.
        let wide = make_loop_1d(0, 5000, vec![
            acc_hash(AccessKind::Write, even_hash(), 0),
            acc_hash(AccessKind::Read,  even_hash(), 1),
        ]);
        let narrow = make_loop_1d(0, 2000, vec![
            acc_hash(AccessKind::Write, even_hash(), 0),
            acc_hash(AccessKind::Read,  even_hash(), 1),
        ]);
        assert!(!super::super::m0::refutation_fits_checker_budget(&wide, 0, 1));
        assert!(super::super::m0::refutation_fits_checker_budget(&narrow, 0, 1));
    }

    // ================================================================
    // F-6, the strict evaluator: the checker's pair walk is
    // fail-closed on a location it cannot resolve.
    // `refutation_location` (`src/checker/main.rs`) adds the offset to
    // `hash(iv)` with `checked_add` and answers `None` when the sum
    // does not fit in an `i64`; `no_dependence_by_enumeration` reads
    // the first such iteration as "the absence claim is not
    // established" and refuses the whole refutation. M7 used to
    // saturate instead, so a refutation over a domain containing an
    // overflowing iteration was certified and then rejected — the
    // class `tests/loop_fuzz.rs` characterizes as
    // `checker_strict_refusal` (46 in-contract replay rejects at full
    // scale, all M7/M11).
    //
    // The minimal pair below was verified end to end against the real
    // binaries (`m0-decide` + `m0-check`): the read offset at +4 is
    // REJECTed, the same nest with the read offset at +2 — every
    // location fits — is ACCEPTed with its `Claim::None` intact.
    // ================================================================

    /// The measured repro's hash: `((iv * 5) >> 1) & -1`. Over
    /// `iv0 in [-5, 1)` every value but `hash(0) == 0` lands within 11
    /// of `i64::MAX`, so `hash(iv) + 4` overflows at `iv = -1` while
    /// `hash(iv) + 2` still fits (it is exactly `i64::MAX`).
    fn overflow_hash() -> HashExpr {
        HashExpr { c: 5, shift: 1, mask: -1 }
    }

    /// The repro nest: a write at `hash(iv) - 2` and a read at
    /// `hash(iv) + read_offset` over `[-5, 1)`. The two location sets
    /// are disjoint for either offset (the hash values are 2..11 apart
    /// and the offsets differ by `read_offset + 2`), so the *verdict*
    /// `None` is correct in both cases; only the artifact differs.
    fn overflow_nest(read_offset: i64) -> Loop {
        make_loop_1d(
            -5,
            1,
            vec![
                acc_hash(AccessKind::Write, overflow_hash(), -2),
                acc_hash(AccessKind::Read, overflow_hash(), read_offset),
            ],
        )
    }

    /// The write offset alone is enough to make a location unresolvable:
    /// `hash(iv) + i64::MAX` overflows on every iteration but `iv = 0`, whose
    /// hash is 0. The read side lands on `hash(iv) - 4`, which always fits and
    /// never reaches `i64::MAX`, so there is no collision to find and the
    /// absence is declined rather than certified.
    #[test]
    fn f6_strict_refusal_the_write_side_overflowing_declines() {
        let l = make_loop_1d(
            -5,
            1,
            vec![
                acc_hash(AccessKind::Write, overflow_hash(), i64::MAX),
                acc_hash(AccessKind::Read, overflow_hash(), -4),
            ],
        );
        let (d, c) = decide(&l, 0, 1);
        assert!(
            matches!(&d, Decision::Unknown(r) if r.contains("names no location")),
            "got {:?}",
            d
        );
        assert!(c.is_none(), "a declined claim must carry no certificate");
    }

    /// The regression: the read offset at +4 overflows at `iv = -1`, so the
    /// absence is no longer certified. The verdict is still sound — the two
    /// location sets really are disjoint — but the artifact would be refused,
    /// and F-6 answers `Unknown` rather than emit it.
    #[test]
    fn f6_strict_refusal_an_unresolvable_location_is_declined() {
        let l = overflow_nest(4);
        // Oracle sanity: the refutation itself is correct, so this is purely
        // the artifact question. Every write location is `hash(iv) - 2` and
        // every read location is `hash(iv) + 4`; the two sets are disjoint
        // because no two hash values in the domain differ by exactly 6.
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

    /// The control, and the narrowness argument: the same nest with the read
    /// offset at +2 names a location on every iteration, so the absence keeps
    /// its certificate. `m0-check` accepts that artifact (verified by hand:
    /// `m0-decide` reports `NONE` for both ordered pairs and `m0-check`
    /// answers `ACCEPT`), which is why the decline above must not swallow it.
    #[test]
    fn f6_strict_refusal_the_resolvable_control_keeps_its_none() {
        let l = overflow_nest(2);
        // The domain is 6 iterations per access, so the pair walk is 36 — far
        // inside the checker's budget — and every location fits: the only
        // thing that could refuse this refutation is an unresolvable location.
        assert!(
            super::super::m0::refutation_fits_checker_budget(&l, 0, 1),
            "the control must be inside the checker's budget"
        );
        let entries = super::enumerate_hashes(&l.ivs[0], &overflow_hash())
            .expect("the control's domain enumerates");
        assert!(
            super::locations_resolve(&entries, -2) && super::locations_resolve(&entries, 2),
            "the control's locations must all resolve"
        );
        let (d, c) = decide(&l, 0, 1);
        assert!(matches!(d, Decision::None), "got {:?}", d);
        let cert = c.expect("a resolvable refutation keeps its certificate");
        assert!(matches!(cert.claim, Claim::None));
        assert!(matches!(cert.witness, Witness::UnsatProof { .. }));
    }

    /// The rule is the checker's, not a guess about which overflow matters:
    /// `locations_resolve` is exactly "every `hash(iv) + offset` fits", so a
    /// single overflowing iteration on either side is enough, and a domain
    /// with none is not declined however large the hash values are.
    #[test]
    fn f6_strict_refusal_the_rule_is_every_location_not_every_pair() {
        let entries = super::enumerate_hashes(
            &IV::new("i", -5, 1, 1),
            &overflow_hash(),
        )
        .expect("the domain enumerates");
        // `hash(-1) + 4` overflows; `hash(-1) + 2` is exactly `i64::MAX`.
        assert!(!super::locations_resolve(&entries, 4));
        assert!(super::locations_resolve(&entries, 2));
        assert!(super::locations_resolve(&entries, -2));
        // A hash whose image is small resolves at any offset in range.
        let small = super::enumerate_hashes(&IV::new("i", 0, 8, 1), &even_hash())
            .expect("the domain enumerates");
        assert!(super::locations_resolve(&small, 1));
    }
    // ================================================================
    // Property fuzz: random hash functions on both sides (same hash
    // enforced, since M7 only handles equal-hash cases), random
    // offsets. Compares decide() against brute-force location
    // enumeration.
    // ================================================================

    fn xorshift7(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    fn hash_loc(h: &HashExpr, i: i64) -> i64 {
        let v = (i * h.c) >> h.shift;
        if h.mask >= 0 { v & h.mask } else { v }
    }

    #[test]
    fn fuzz_m7_property() {
        let mut state: u64 = 0x7_12345678;
        let mut tested = 0u64;
        let mut unsound = 0u64;
        let mut conservative = 0u64;
        let mut examples: Vec<String> = Vec::new();

        for _ in 0..3000 {
            let c = (xorshift7(&mut state) % 6) as i64 + 1;
            let shift = (xorshift7(&mut state) % 4) as u32;
            let mask = match xorshift7(&mut state) % 6 {
                0 => -1i64,
                1 => 0,
                2 => 1,
                3 => 3,
                4 => 7,
                _ => 15,
            };
            let h = HashExpr { c, shift, mask };
            let off_p = (xorshift7(&mut state) % 9) as i64 - 4;
            let off_q = (xorshift7(&mut state) % 9) as i64 - 4;

            let lo = 0i64;
            let hi = 16i64;

            let l = make_loop_1d(lo, hi, vec![
                acc_hash(AccessKind::Write, h.clone(), off_p),
                acc_hash(AccessKind::Read,  h.clone(), off_q),
            ]);

            // Brute-force: same hash on both sides, so loc_p(i) = hash(i) + off_p,
            // loc_q(j) = hash(j) + off_q. Collision iff hash(i) + off_p == hash(j) + off_q.
            let mut wp: std::collections::HashSet<i64> = std::collections::HashSet::new();
            for i in lo..hi { wp.insert(hash_loc(&h, i) + off_p); }
            let mut expected_exact = false;
            for j in lo..hi {
                if wp.contains(&(hash_loc(&h, j) + off_q)) { expected_exact = true; break; }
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
                        "h=(c={}, s={}, m={}) op={} oq={} expected_exact={} got={:?}",
                        c, shift, mask, off_p, off_q, expected_exact, d
                    ));
                }
            }
        }

        println!("M7 fuzz: tested={} unsound={} conservative={}",
                 tested, unsound, conservative);
        for ex in &examples { println!("  UNSOUND {}", ex); }
        assert_eq!(unsound, 0, "M7 fuzz found {} unsound", unsound);
    }

}
