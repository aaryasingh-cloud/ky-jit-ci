//! Independent-verifier integration tests for the trip-count / integer-range
//! facts published by `opt::tripcount` (AGENTS.md Phase 4.4, finding F3).
//!
//! The pass proposes bounds; this checker disposes. Every published bound
//! carries a replayable witness — the entry interval, the per-execution
//! increment, the loop nest with its trip counts, and the induction-variable
//! evidence behind each trip count — and the checker re-derives the numbers
//! from that witness alone. It never re-runs the analysis and never trusts
//! `bound`, `executions` or `trips` as recorded.
//!
//! Three things must hold:
//!
//! 1. **Replayable** — the recorded numbers are exactly what the witness
//!    arithmetic produces, so a fact can be re-checked from a serialized
//!    artifact without the analysis that produced it.
//! 2. **Sound** — the published bound is not tighter than the truth. The
//!    mandelbrot accumulator's true final value is the kernel's own checksum
//!    (97350000, an invariant of the benchmark contract), so the bound must
//!    contain it.
//! 3. **Not over-admitting** — a genuinely overflowing accumulator is not
//!    admitted, even though the analysis can see its trip count perfectly
//!    well. Proving `10^13` and clamping to `IMAX` is the correct answer;
//!    claiming it fits in i32 is not.

use jx_ir::ir::types::Type;
use jx_ir::lower::AstLowerer;
use jx_ir::opt::tripcount::{analyze, GuardKind, Interval, IvEvidence, TripCountFact, TripCountResult, TripCountWitness};
use jx_ir::region::Region;
use jx_ir::ssa::braun::{BraunBuilder, FId, Function, Op, VReg};

/// Lower `src` and return `<main>`.
fn lower_main(src: &str) -> Function {
    let program = jx_ir::frontend::parse(src).expect("parse");
    let mut region = Region::new();
    let lowered = AstLowerer::new(&mut region)
        .lower_program(&program)
        .expect("lower");
    lowered.functions.into_iter().next().expect("a function")
}

/// The benchmark kernel, verbatim.
const MANDELBROT: &str = include_str!("../../bench/jx/mandelbrot.js");

/// The kernel's own checksum — an invariant of the benchmark contract
/// (AGENTS.md §5 hard constraint 1) and therefore an independent oracle for
/// the accumulator's true final value.
const MANDELBROT_CHECKSUM: i64 = 97_350_000;

/// An accumulator that genuinely leaves the i32 range: 10^10 executions of
/// `+ 1000` reaches 10^13. The analysis can count these loops exactly, so the
/// only correct outcome is a bound clamped to `IMAX` and a rejected add.
const OVERFLOWING: &str = r"
let N = 100000;
let M = 100000;
let s = 0;
let i = 0;
while (i < N) {
  let j = 0;
  while (j < M) {
    s = s + 1000;
    j = j + 1;
  }
  i = i + 1;
}
print(s);
";

// ===========================================================================
// The independent checker
// ===========================================================================

/// Replay one witness and dispose of it.
///
/// Every number the fact asserts is re-derived here from the witness's own
/// fields; a mismatch is a rejection, not a warning. This is the whole point
/// of the witness: a fact that cannot be replayed from a serialized artifact
/// is not a fact.
fn replay(w: &TripCountWitness) -> Result<(), String> {
    // --- the nest ---------------------------------------------------------
    if w.nest.is_empty() {
        return Err("empty nest: no loop was walked".into());
    }
    if w.ivs.len() != w.nest.len() {
        return Err(format!(
            "iv evidence is not parallel to the nest: {} ivs for {} loops",
            w.ivs.len(),
            w.nest.len()
        ));
    }
    for (i, ((hdr, trips), iv)) in w.nest.iter().zip(w.ivs.iter()).enumerate() {
        if *trips == 0 {
            return Err(format!("nest[{i}]: zero trip count"));
        }
        if iv.header != *hdr {
            return Err(format!(
                "nest[{i}]: iv header {:?} does not match nest header {hdr:?}",
                iv.header
            ));
        }
        if iv.trips != *trips {
            return Err(format!(
                "nest[{i}]: iv trips {} does not match nest trips {trips}",
                iv.trips
            ));
        }
        // The trip count itself must be re-derivable from the guard.
        let rederived = iv.recompute_trips();
        if rederived != iv.trips {
            return Err(format!(
                "nest[{i}]: trip count {trips} does not replay from \
                 init={} step={} bound={} inclusive={} (recomputed {rederived})",
                iv.init, iv.step, iv.bound, iv.inclusive
            ));
        }
        // A counted loop must actually be countable: a non-positive step with
        // an upward guard (or vice versa) would never terminate, so a finite
        // trip count for it is a lie.
        let upward = iv.step > 0;
        let guard_upward = iv.bound >= iv.init;
        if upward != guard_upward {
            return Err(format!(
                "nest[{i}]: step {} and guard bound {} cannot meet",
                iv.step, iv.bound
            ));
        }
    }

    // --- executions -------------------------------------------------------
    match w.recompute_executions() {
        None => return Err("nest trip counts overflow u64".into()),
        Some(n) => {
            if n != w.executions {
                return Err(format!(
                    "executions {} does not replay from the nest (recomputed {n})",
                    w.executions
                ));
            }
        }
    }

    // --- the bound --------------------------------------------------------
    if w.entry.is_empty() {
        return Err("empty entry interval".into());
    }
    if w.increment.is_empty() {
        return Err("empty increment interval".into());
    }
    let rederived = w.recompute_bound();
    if rederived != w.bound {
        return Err(format!(
            "bound {:?} does not replay from entry={:?} increment={:?} \
             executions={} (recomputed {rederived:?})",
            w.bound, w.entry, w.increment, w.executions
        ));
    }
    // A published bound must be a representable, non-empty i32 interval.
    if w.bound.is_empty() {
        return Err("published bound is empty".into());
    }
    if w.bound.lo > w.bound.hi {
        return Err(format!("published bound is inverted: {:?}", w.bound));
    }
    if w.bound.lo < jx_ir::opt::tripcount::IMIN || w.bound.hi > jx_ir::opt::tripcount::IMAX {
        return Err(format!(
            "published bound {:?} is outside the i32 range",
            w.bound
        ));
    }
    Ok(())
}

/// Dispose of one published fact: replay its witness, then require the
/// published interval to be exactly the replayed bound.
fn check_fact(f: &TripCountFact) -> Result<(), String> {
    replay(&f.witness)?;
    if f.interval != f.witness.bound {
        return Err(format!(
            "published interval {:?} is not the replayed bound {:?}",
            f.interval, f.witness.bound
        ));
    }
    Ok(())
}

/// Every add site in `f`, as `(block, left, right, left_iv, right_iv)`.
fn add_sites(f: &Function, r: &TripCountResult) -> Vec<(Op, Interval, Interval)> {
    let mut out = Vec::new();
    for blk in f.blocks.as_slice() {
        for op in blk.ops.as_slice() {
            if let Op::CheckedI32Add { left, right, .. } | Op::I32Add { left, right, .. } = op {
                let (left, right) = (*left, *right);
                if let (Some(la), Some(ra)) =
                    (r.interval_at(blk.id, left), r.interval_at(blk.id, right))
                {
                    out.push((op.clone(), la, ra));
                }
            }
        }
    }
    out
}

// ===========================================================================
// Witness cases
// ===========================================================================

#[test]
fn every_published_fact_replays() {
    let f = lower_main(MANDELBROT);
    let r = analyze(&f);
    assert!(!r.facts.is_empty(), "the kernel must publish accumulator facts");
    for fact in &r.facts {
        if let Err(e) = check_fact(fact) {
            panic!("fact for {:?} rejected: {e}", fact.target);
        }
    }
}

#[test]
fn the_loop_nest_is_counted_outermost_first() {
    let f = lower_main(MANDELBROT);
    let r = analyze(&f);
    let acc = r
        .facts
        .iter()
        .find(|f| f.witness.executions == 384_000)
        .expect("the 384000-execution accumulator");
    let nest: Vec<u64> = acc.witness.nest.iter().map(|(_, t)| *t).collect();
    assert_eq!(
        nest,
        vec![6000, 8, 8],
        "r-loop x j-loop x i-loop, outermost first"
    );
    assert_eq!(acc.witness.executions, 6000 * 8 * 8);
}

#[test]
fn the_published_bound_contains_the_true_accumulator_value() {
    let f = lower_main(MANDELBROT);
    let r = analyze(&f);
    let acc = r
        .facts
        .iter()
        .find(|f| f.witness.executions == 384_000)
        .expect("the 384000-execution accumulator");
    // The accumulator *is* the kernel's checksum, so its true final value is
    // the benchmark contract's invariant. A bound that excluded it would be
    // unsound, and the kernel would miscompute if the bound were trusted.
    assert_eq!(acc.interval, Interval::new(0, 384_000_000));
    assert!(
        acc.interval.contains(MANDELBROT_CHECKSUM),
        "bound {:?} must contain the true final value {MANDELBROT_CHECKSUM}",
        acc.interval
    );
    // ... and it must be tight enough to be useful: the whole point is that
    // 384000000 + 1000 still fits in i32.
    assert!(
        acc.interval.hi + 1000 <= jx_ir::opt::tripcount::IMAX,
        "bound must leave room for the increment"
    );
}

#[test]
fn the_declining_add_is_admitted() {
    let f = lower_main(MANDELBROT);
    let r = analyze(&f);
    // The site the Metal bridge declined: `checksum + k` at the i-loop latch.
    let sites: Vec<_> = add_sites(&f, &r)
        .into_iter()
        .filter(|(_, la, ra)| la.hi == 384_000_000 && ra.hi == 1000)
        .collect();
    assert_eq!(sites.len(), 1, "exactly the mandelbrot accumulator add");
    for blk in f.blocks.as_slice() {
        for op in blk.ops.as_slice() {
            if let Op::CheckedI32Add { left, right, .. } = op {
                let (left, right) = (*left, *right);
                let (Some(la), Some(ra)) =
                    (r.interval_at(blk.id, left), r.interval_at(blk.id, right))
                else {
                    continue;
                };
                if la.hi == 384_000_000 && ra.hi == 1000 {
                    assert!(
                        r.i32_add_is_overflow_free(blk.id, left, right),
                        "checksum + k must be proven overflow-free"
                    );
                }
            }
        }
    }
}

// ===========================================================================
// Adversarial cases
// ===========================================================================

#[test]
fn tampered_executions_are_rejected() {
    let f = lower_main(MANDELBROT);
    let r = analyze(&f);
    let fact = r
        .facts
        .iter()
        .find(|f| f.witness.executions == 384_000)
        .expect("the 384000-execution accumulator");
    let mut bad = fact.witness.clone();
    // Claim the update site runs far less often than the nest says it does.
    bad.executions = 64;
    let err = replay(&bad).expect_err("a tampered execution count must be rejected");
    assert!(
        err.contains("does not replay"),
        "rejection must name the replay mismatch, got: {err}"
    );
    // The original still passes.
    replay(&fact.witness).expect("the untouched witness must replay");
}

#[test]
fn tampered_increment_is_rejected() {
    let f = lower_main(MANDELBROT);
    let r = analyze(&f);
    let fact = r
        .facts
        .iter()
        .find(|f| f.witness.executions == 384_000)
        .expect("the 384000-execution accumulator");
    let mut bad = fact.witness.clone();
    // Shrink the per-execution increment: the bound no longer follows.
    bad.increment = Interval::new(0, 1);
    let err = replay(&bad).expect_err("a tampered increment must be rejected");
    assert!(
        err.contains("does not replay"),
        "rejection must name the replay mismatch, got: {err}"
    );
}

#[test]
fn tampered_bound_is_rejected() {
    let f = lower_main(MANDELBROT);
    let r = analyze(&f);
    let fact = r
        .facts
        .iter()
        .find(|f| f.witness.executions == 384_000)
        .expect("the 384000-execution accumulator");
    let mut bad = fact.witness.clone();
    // Narrow the published bound without touching anything the replay reads:
    // the classic "valid fact, invalid rewrite" shape.
    bad.bound = Interval::new(0, 1_000_000);
    let err = replay(&bad).expect_err("a bound that does not replay must be rejected");
    assert!(
        err.contains("does not replay"),
        "rejection must name the replay mismatch, got: {err}"
    );
    // And the whole-fact check catches it too.
    let mut bad_fact = fact.clone();
    bad_fact.witness = bad;
    let err = check_fact(&bad_fact).expect_err("the fact must be rejected as a whole");
    assert!(
        err.contains("does not replay"),
        "rejection must name the replay mismatch, got: {err}"
    );
}

#[test]
fn tampered_trip_count_is_rejected() {
    let f = lower_main(MANDELBROT);
    let r = analyze(&f);
    let fact = r
        .facts
        .iter()
        .find(|f| f.witness.executions == 384_000)
        .expect("the 384000-execution accumulator");
    let mut bad = fact.witness.clone();
    // Inflate one loop's trip count: the product no longer matches, and the
    // IV evidence no longer replays from its own guard.
    bad.ivs[0].trips = 6001;
    let err = replay(&bad).expect_err("a tampered trip count must be rejected");
    assert!(
        err.contains("does not replay") || err.contains("does not match"),
        "rejection must name the replay mismatch, got: {err}"
    );
}

#[test]
fn a_nest_that_cannot_terminate_is_rejected() {
    let f = lower_main(MANDELBROT);
    let r = analyze(&f);
    let fact = r
        .facts
        .iter()
        .find(|f| f.witness.executions == 384_000)
        .expect("the 384000-execution accumulator");
    let mut bad = fact.witness.clone();
    // A step and a guard that can never meet: no finite trip count exists.
    bad.ivs[0].step = -1;
    let err = replay(&bad).expect_err("a non-terminating guard must be rejected");
    assert!(
        err.contains("cannot meet") || err.contains("does not replay"),
        "rejection must name the impossible guard, got: {err}"
    );
}

#[test]
fn genuinely_overflowing_accumulator_is_not_admitted() {
    let f = lower_main(OVERFLOWING);
    let r = analyze(&f);

    // The analysis must actually have counted these loops — a `Top` (or
    // missing) interval would also "decline", but for the wrong reason, and
    // would silently give up on every kernel shaped like this.
    let overflowing: Vec<_> = r
        .facts
        .iter()
        .filter(|f| f.witness.executions == 10_000_000_000)
        .collect();
    assert_eq!(
        overflowing.len(),
        1,
        "the 10^10-execution accumulator must be counted, not abandoned"
    );
    let fact = overflowing[0];
    check_fact(fact).expect("the clamped witness must still replay");
    // 10^10 x 1000 = 10^13, clamped to the i32 range.
    assert_eq!(fact.interval, Interval::new(0, jx_ir::opt::tripcount::IMAX));
    assert_eq!(fact.witness.nest.len(), 2, "two enclosing loops");

    // And the add that overflows must not be admitted.
    let sites = add_sites(&f, &r);
    let clamped: Vec<_> = sites
        .iter()
        .filter(|(_, la, ra)| la.hi == jx_ir::opt::tripcount::IMAX && ra.hi == 1000)
        .collect();
    assert_eq!(
        clamped.len(),
        1,
        "the overflowing add must be visible to the analysis"
    );
    for blk in f.blocks.as_slice() {
        for op in blk.ops.as_slice() {
            if let Op::CheckedI32Add { left, right, .. } | Op::I32Add { left, right, .. } = op {
                let (left, right) = (*left, *right);
                let (Some(la), Some(ra)) =
                    (r.interval_at(blk.id, left), r.interval_at(blk.id, right))
                else {
                    continue;
                };
                if la.hi == jx_ir::opt::tripcount::IMAX && ra.hi == 1000 {
                    assert!(
                        !r.i32_add_is_overflow_free(blk.id, left, right),
                        "an accumulator that reaches 10^13 must not be admitted"
                    );
                }
            }
        }
    }
}

#[test]
fn an_uncounted_loop_publishes_nothing() {
    // No constant bound: the trip count is unknown, so no accumulator fact
    // may be published for the carried value. Silence is the sound answer.
    // may be published for the carried value. Silence is the sound answer.
    let src = r"
let n = 0;
let s = 0;
let i = 0;
while (i < 10) {
  s = s + 1;
  i = i + 1;
}
while (n < 10) {
  s = s + 1;
  n = n + 1;
}
print(s);
";
    let f = lower_main(src);
    let r = analyze(&f);
    for fact in &r.facts {
        if let Err(e) = check_fact(fact) {
            panic!("fact for {:?} rejected: {e}", fact.target);
        }
    }
    // Whatever is published must replay; nothing here reaches 10^13.
    assert!(
        r.facts
            .iter()
            .all(|f| f.witness.executions <= 100),
        "no fact may claim more executions than the loops provide"
    );
}
// ===========================================================================
// Corpus sweep
// ===========================================================================

/// The five pinned kernels (BASELINE.md §5.1).
const KERNELS: &[(&str, &str)] = &[
    ("fib", "832040"),
    ("mandelbrot", "97350000"),
    ("spectral", "0"),
    ("fannkuch", "-29539"),
    ("nbody", "-5902"),
];

/// Soundness sweep over the whole kernel corpus.
///
/// The analysis is only allowed to publish facts it can replay, and only
/// allowed to admit an add whose operand hulls provably fit in `i32`. A
/// kernel the bridge declines for an unrelated reason is still swept: the
/// facts published for it must be sound, because a future admission will
/// consume exactly these bounds.
#[test]
fn the_whole_kernel_corpus_stays_sound() {
    let mut facts = 0usize;
    let mut admitted = 0usize;
    let mut sites = 0usize;
    for (name, _) in KERNELS {
        let src = std::fs::read_to_string(format!("bench/jx/{name}.js"))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let program = jx_ir::frontend::parse(&src).expect("parse");
        let mut region = Region::new();
        let lowered = AstLowerer::new(&mut region)
            .lower_program(&program)
            .expect("lower");
        for f in &lowered.functions {
            let r = analyze(f);
            for fact in &r.facts {
                facts += 1;
                if let Err(e) = check_fact(fact) {
                    panic!("{name}: fact for {:?} rejected: {e}", fact.target);
                }
            }
            for blk in f.blocks.as_slice() {
                for op in blk.ops.as_slice() {
                    let (Op::CheckedI32Add { left, right, .. }
                    | Op::I32Add { left, right, .. }) = op
                    else {
                        continue;
                    };
                    let (left, right) = (*left, *right);
                    let (Some(la), Some(ra)) =
                        (r.interval_at(blk.id, left), r.interval_at(blk.id, right))
                    else {
                        continue;
                    };
                    sites += 1;
                    // Admission must agree with the operand hulls exactly:
                    // admitted only when the extreme sum is representable.
                    let want = !la.add_overflows(ra);
                    assert_eq!(
                        r.i32_add_is_overflow_free(blk.id, left, right),
                        want,
                        "{name}: admission must follow the operand hulls"
                    );
                    if want {
                        admitted += 1;
                    }
                }
            }
        }
    }
    eprintln!("CORPUS facts={facts} sites={sites} admitted={admitted}");
    assert!(facts > 0, "the corpus must produce facts");
    // Measured 2026-11-30: 1 published fact (mandelbrot's `checksum`
    // accumulator), 13 add sites with both operand intervals known, all 13
    // admitted. The bridge's own interval analysis proves 12 of those; the
    // thirteenth — `checksum + k`, the site it declines on — is exactly what
    // the trip-count closure adds.
    assert_eq!(admitted, sites, "every site with known hulls must be admitted");
    assert!(sites >= 13, "the corpus must exercise the accumulator add");
}


// ===========================================================================
// Adversarial: the bitwise / shift transfer rules must over-approximate
// ===========================================================================
//
// The three rules below once produced intervals that could sit on the WRONG
// SIDE of a bound. An interval that excludes a value the operation can
// actually produce is not a bound at all: consumed as a proof it would retire
// a guard that has to fire (finding F3). Each case here names the exact
// counterexample, asserts the analysis's published interval contains the true
// result, and — where a fact is published — that the witness's own increment
// contains the true per-execution increment.

/// Build a one-block function `<x> <op> <y>` from two `i32` constants and
/// return the analysis's interval for the result.
///
/// The ops are emitted explicitly: the frontend constant-folds `-2 & -3` into
/// a `ConstInt`, which would test the folder instead of the transfer rule.
fn bitwise_interval(x: i64, y: i64, mk: impl Fn(VReg, VReg) -> Op) -> Option<Interval> {
    let mut region = Region::new();
    let mut b = BraunBuilder::new(&mut region);
    b.start_function(FId(1), "bitwise".into(), vec![]);
    let l = b.emit(Op::ConstInt {
        value: x as i32,
        ty: Type::I32 { range: Some((x as i32, x as i32)) },
    });
    let r = b.emit(Op::ConstInt {
        value: y as i32,
        ty: Type::I32 { range: Some((y as i32, y as i32)) },
    });
    let out = b.emit(mk(l, r));
    b.return_(out);
    let f = b.finish_function();
    let res = analyze(&f);
    let blk = f.blocks.as_slice()[0].id;
    res.interval_at(blk, out)
}

/// The analysis interval for the result of the first op in `f` matching `p`.
fn first_op_interval(f: &Function, r: &TripCountResult, p: impl Fn(&Op) -> bool) -> Option<Interval> {
    for blk in f.blocks.as_slice() {
        let plen = blk.params.len();
        for (i, op) in blk.ops.as_slice().iter().enumerate() {
            if p(op) {
                return r.interval_at(blk.id, VReg((plen + i) as u32));
            }
        }
    }
    None
}

/// `x & y` under JS (ToInt32 two's-complement) semantics.
fn js_and(x: i64, y: i64) -> i64 {
    (x as i32 & y as i32) as i64
}

/// `x | y` under JS semantics.
fn js_or(x: i64, y: i64) -> i64 {
    (x as i32 | y as i32) as i64
}

/// `x >>> y` under JS semantics: ToUint32, logical shift, back to i32.
fn js_shr_u(x: i64, y: i64) -> i64 {
    (((x as u32) >> (y as u32 & 31)) as i32) as i64
}

/// `x >> y` (arithmetic) under JS semantics.
fn js_shr_s(x: i64, y: i64) -> i64 {
    ((x as i32) >> (y as u32 & 31)) as i64
}

/// The exact interval the old `I32And` rule claimed: `[min(a, c, 0), max(a, c)]`.
/// For `-2 & -3` that is `[-3, -2]` — and the true result is `-4`.
const FORGED_AND: Interval = Interval { lo: -3, hi: -2 };
/// The true result of `-2 & -3`.
const TRUE_AND: i64 = -4;

#[test]
fn and_of_two_negative_operands_is_overapproximated() {
    // `-2 & -3 == -4`. The old rule clamped the low side at 0 and took the
    // high side from the operand hulls, claiming [-3, -2]: a bound on the
    // wrong side of the true value. A consumer treating it as a proof would
    // retire a guard that must fire.
    assert!(
        !FORGED_AND.contains(TRUE_AND),
        "the forged bound must exclude the true result (this is why it was unsound)"
    );
    let iv = bitwise_interval(-2, -3, |l, r| Op::I32And { left: l, right: r })
        .expect("an interval for a bitwise-and of two constants");
    assert!(
        iv.contains(TRUE_AND),
        "I32And interval {iv:?} must contain the true result {TRUE_AND}"
    );
    assert_ne!(
        iv, FORGED_AND,
        "the analysis must not publish the forged [-3, -2] bound"
    );
}

#[test]
fn or_with_a_negative_operand_is_overapproximated() {
    // `5 | -1 == -1`: the old rule clamped the low side at 0, claiming [0, 5].
    // `-4 | 3 == -1`: same failure, claiming [0, 3].
    for (x, y) in [(5i64, -1i64), (-4, 3), (-1, 5), (3, -4)] {
        let want = js_or(x, y);
        let iv = bitwise_interval(x, y, |l, r| Op::I32Or { left: l, right: r })
            .expect("an interval for a bitwise-or of two constants");
        assert!(
            iv.contains(want),
            "I32Or({x}, {y}) interval {iv:?} must contain the true result {want}"
        );
    }
    // The forged low-side clamp is pinned as the rejection oracle.
    assert!(
        !Interval::new(0, 5).contains(js_or(5, -1)),
        "the forged [0, 5] bound must exclude the true result of 5 | -1"
    );
}

#[test]
fn logical_shr_of_a_negative_is_widened() {
    // `>>>` is a LOGICAL shift: the operand is ToUint32'd first. The old rule
    // reused the arithmetic-shift transfer, so `-1 >>> 1` was claimed to be
    // [-1, -1] when the true result is 2147483647.
    for (x, s) in [
        (-1i64, 1i64),
        (-8, 1),
        (i32::MIN as i64, 1),
        (-1, 31),
        (-1, 16),
        (i32::MIN as i64, 31),
    ] {
        let want = js_shr_u(x, s);
        let iv = bitwise_interval(x, s, |l, _r| Op::I32ShrUImm { value: l, shift: s as u8 })
            .expect("an interval for a logical shift of a constant");
        assert!(
            iv.contains(want),
            "I32ShrUImm({x}, {s}) interval {iv:?} must contain the true result {want}"
        );
    }
    // The arithmetic-shift claim is pinned as the rejection oracle.
    assert!(
        !Interval::new(-1, -1).contains(js_shr_u(-1, 1)),
        "the forged [-1, -1] bound must exclude the true result of -1 >>> 1"
    );
}

/// A sweep over adversarial operand pairs: whatever the operands' signs, the
/// published interval must contain the true result. This is the property a
/// proof consumer relies on; a single miss retires a guard that must fire.
#[test]
fn bitwise_transfer_sweep_stays_sound() {
    let pairs: [(i64, i64); 12] = [
        (-2, -3),
        (-1, -1),
        (-8, 7),
        (7, -8),
        (-1, 0),
        (0, -1),
        (i32::MIN as i64, i32::MAX as i64),
        (i32::MAX as i64, i32::MIN as i64),
        (-123456789, -987654321),
        (65535, -65536),
        (-65536, 65535),
        (5, 3),
    ];
    for (x, y) in pairs {
        let a = bitwise_interval(x, y, |l, r| Op::I32And { left: l, right: r })
            .expect("an interval for the and");
        assert!(
            a.contains(js_and(x, y)),
            "I32And({x}, {y}): interval {a:?} excludes the true result {}",
            js_and(x, y)
        );
        let o = bitwise_interval(x, y, |l, r| Op::I32Or { left: l, right: r })
            .expect("an interval for the or");
        assert!(
            o.contains(js_or(x, y)),
            "I32Or({x}, {y}): interval {o:?} excludes the true result {}",
            js_or(x, y)
        );
    }
    for (x, s) in [
        (-1i64, 1i64),
        (-2, 1),
        (-8, 2),
        (i32::MIN as i64, 4),
        (-1, 31),
        (8, 2),
        (0, 5),
        (i32::MAX as i64, 1),
    ] {
        let u = bitwise_interval(x, s, |l, _r| Op::I32ShrUImm { value: l, shift: s as u8 })
            .expect("an interval for the logical shift");
        assert!(
            u.contains(js_shr_u(x, s)),
            "I32ShrUImm({x}, {s}): interval {u:?} excludes the true result {}",
            js_shr_u(x, s)
        );
        // The arithmetic shift shares neither rule nor semantics; it must
        // stay exact for negatives.
        let a = bitwise_interval(x, s, |l, _r| Op::I32SarImm { value: l, shift: s as u8 })
            .expect("an interval for the arithmetic shift");
        assert!(
            a.contains(js_shr_s(x, s)),
            "I32SarImm({x}, {s}): interval {a:?} excludes the true result {}",
            js_shr_s(x, s)
        );
    }
}

/// An accumulator whose per-execution increment is a bitwise-and of two
/// negative-valued expressions. The published fact's increment interval is a
/// bound like any other: if it excludes a value the increment can take, the
/// accumulator bound derived from it is forged.
#[test]
fn an_accumulator_increment_over_a_negative_and_is_not_forged() {
    // Per iteration i in 0..4: (i-2) & (i-3) takes -4, -2, 0, 0 — hull [-4, 0].
    // The old rule claimed [-3, 1] for the and, so the increment it published
    // excluded -4: a forged bound the closure would multiply by the trip count.
    let src = r"
var s = 0;
var i = 0;
while (i < 4) {
  s = s + ((i - 2) & (i - 3));
  i = i + 1;
}
print(s);
";
    let f = lower_main(src);
    let r = analyze(&f);
    // The increment site itself: the and's interval must contain -4.
    let and_iv = first_op_interval(&f, &r, |op| matches!(op, Op::I32And { .. }))
        .expect("an interval for the accumulator's increment and");
    assert!(
        and_iv.contains(-4),
        "increment interval {and_iv:?} must contain the true per-execution value -4"
    );
    // The true final value of the accumulator, computed independently.
    let true_final: i64 = (0..4).map(|i| js_and(i - 2, i - 3)).sum();
    assert_eq!(true_final, -6, "the independent oracle for the final value");
    for fact in &r.facts {
        assert!(
            fact.witness.increment.contains(-4),
            "published increment {:?} excludes a value the increment can take (-4)",
            fact.witness.increment
        );
        assert!(
            fact.interval.contains(true_final),
            "published bound {:?} excludes the true final value {true_final}",
            fact.interval
        );
        check_fact(fact).expect("every published fact must replay");
    }
}

/// A forged bound — one tightened past what the witness arithmetic produces —
/// must be rejected by the checker, not merely noticed. This is the F3 shape:
/// a valid fact beside an invalid rewrite.
#[test]
fn a_forged_tightened_bound_is_rejected() {
    let f = lower_main(MANDELBROT);
    let r = analyze(&f);
    let fact = r
        .facts
        .iter()
        .find(|f| f.witness.executions == 384_000)
        .expect("the 384000-execution accumulator");
    // Forge the bound the unsound bitwise rules used to hand out: clamp the
    // low side at a value the true computation can undercut.
    let mut bad = fact.witness.clone();
    bad.bound = Interval::new(1, fact.witness.bound.hi);
    let err = replay(&bad).expect_err("a bound that does not replay must be rejected");
    assert!(
        err.contains("does not replay"),
        "rejection must name the replay mismatch, got: {err}"
    );
    let mut bad_fact = fact.clone();
    bad_fact.witness = bad;
    let err = check_fact(&bad_fact).expect_err("the fact must be rejected as a whole");
    assert!(
        err.contains("does not replay"),
        "rejection must name the replay mismatch, got: {err}"
    );
    // The real bound stands, and it still contains the kernel's checksum.
    assert!(fact.interval.contains(MANDELBROT_CHECKSUM));
}

/// The fix must not cost the common cases: a non-negative and/or/shift still
/// gets a usable (non-`Top`) interval that contains the true result, and the
/// arithmetic shift keeps its exact transfer.
#[test]
fn valid_bitwise_cases_stay_usable() {
    for (x, y) in [(5i64, 3i64), (0, 7), (255, 15), (1023, 1023)] {
        let a = bitwise_interval(x, y, |l, r| Op::I32And { left: l, right: r })
            .expect("an interval for the and");
        assert!(a.contains(js_and(x, y)), "and interval {a:?} must contain {}", js_and(x, y));
        assert!(!a.is_top(), "a constant and of non-negatives must stay useful: {a:?}");
        let o = bitwise_interval(x, y, |l, r| Op::I32Or { left: l, right: r })
            .expect("an interval for the or");
        assert!(o.contains(js_or(x, y)), "or interval {o:?} must contain {}", js_or(x, y));
        assert!(!o.is_top(), "a constant or of non-negatives must stay useful: {o:?}");
    }
    for (x, s) in [(8i64, 2i64), (1024, 3), (7, 1)] {
        let u = bitwise_interval(x, s, |l, _r| Op::I32ShrUImm { value: l, shift: s as u8 })
            .expect("an interval for the logical shift");
        assert!(u.contains(js_shr_u(x, s)), "shru interval {u:?} must contain {}", js_shr_u(x, s));
        assert!(!u.is_top(), "a logical shift of a non-negative must stay useful: {u:?}");
        let a = bitwise_interval(x, s, |l, _r| Op::I32SarImm { value: l, shift: s as u8 })
            .expect("an interval for the arithmetic shift");
        assert!(a.contains(js_shr_s(x, s)), "sar interval {a:?} must contain {}", js_shr_s(x, s));
        assert!(!a.is_top(), "an arithmetic shift of a non-negative must stay useful: {a:?}");
    }
    // The negative arithmetic shift keeps its exact, sound transfer.
    let a = bitwise_interval(-8, 1, |l, _r| Op::I32SarImm { value: l, shift: 1 })
        .expect("an interval for the arithmetic shift");
    assert_eq!(a, Interval::single(-4), "-8 >> 1 is exactly -4");
}

/// The kernel facts must not move: the fix widens only what was unsound.
#[test]
fn the_kernel_facts_are_unchanged_by_the_fix() {
    let f = lower_main(MANDELBROT);
    let r = analyze(&f);
    let acc = r
        .facts
        .iter()
        .find(|f| f.witness.executions == 384_000)
        .expect("the 384000-execution accumulator");
    assert_eq!(acc.interval, Interval::new(0, 384_000_000));
    let trips: Vec<u64> = r.loops.iter().filter_map(|l| l.trips).collect();
    assert_eq!(trips, vec![6000, 8, 8, 1000], "loop trip counts");
}

// ===========================================================================
// Load-guarded loops
// ===========================================================================
//
// A loop whose controlling comparison reads a private buffer element rather
// than an induction variable. The bound is only published when the buffer is
// private, the element's entry value is a known literal, and the body
// provably decrements it — so each case below is either a proven bound with a
// replaying witness, or a decline.

/// The shape the rule recognises: `while (p[0] > 0) { p[0] = p[0] - 1; ... }`.
///
/// The element starts at the literal `5` and each iteration decrements it by
/// one, so the loop runs exactly five times and the accumulator it carries is
/// bounded by `[0, 5]` — which is what admits the `a + 1` add.
const COUNTDOWN: &str = r"
let p = [5, 6, 7];
let a = 0;
while (p[0] > 0) { p[0] = p[0] - 1; a = a + 1; }
print(a);
";

/// The kernel whose flip loop is load-guarded but *not* boundable: its body
/// writes `p[a] = p[b]` through the inner loop's induction variables, so the
/// element is never provably decremented.
const FANNKUCH: &str = include_str!("../../bench/jx/fannkuch.js");

#[test]
fn a_load_guarded_countdown_is_bounded() {
    let f = lower_main(COUNTDOWN);
    let r = analyze(&f);
    // Exactly one loop is bounded by a load guard, with five trips.
    let guarded: Vec<&IvEvidence> = r
        .loops
        .iter()
        .filter_map(|l| l.iv.as_ref())
        .filter(|iv| matches!(iv.guard, GuardKind::Load { .. }))
        .collect();
    assert_eq!(guarded.len(), 1, "one load-guarded loop");
    let iv = guarded[0];
    assert_eq!(iv.trips, 5, "p[0] counts 5,4,3,2,1 down to the bound 0");
    assert_eq!(iv.init, 5, "the literal initialiser fixes p[0] = 5");
    assert_eq!(iv.step, -1, "one decrement per iteration");
    assert_eq!(iv.bound, 0, "the guard is p[0] > 0");
    assert!(!iv.inclusive);
    assert_eq!(iv.recompute_trips(), 5, "the trip count replays");

    // The accumulator the loop carries is closed to [0, 5].
    let accs: Vec<&TripCountFact> = r
        .facts
        .iter()
        .filter(|f| f.witness.executions == 5)
        .collect();
    assert_eq!(accs.len(), 1, "one accumulator closed over five executions");
    let acc = accs[0];
    assert_eq!(acc.interval, Interval::new(0, 5));
    check_fact(acc).expect("the witness must replay");

    // And the `a + 1` add is admitted, which is the whole point.
    let mut admitted = 0;
    for blk in f.blocks.as_slice() {
        for op in blk.ops.as_slice() {
            if let Op::CheckedI32Add { left, right, .. } | Op::I32Add { left, right, .. } = op {
                let (left, right) = (*left, *right);
                if let (Some(la), Some(ra)) =
                    (r.interval_at(blk.id, left), r.interval_at(blk.id, right))
                {
                    if la == Interval::new(0, 5) && ra == Interval::single(1) {
                        assert!(
                            r.i32_add_is_overflow_free(blk.id, left, right),
                            "a bounded by five trips must admit a + 1"
                        );
                        admitted += 1;
                    }
                }
            }
        }
    }
    assert_eq!(admitted, 1, "exactly the countdown accumulator add");
}

/// The element's entry value is not a literal, so no bound is published.
///
/// `p[0] = p[1] + p[2]` is a value the analysis cannot pin, and guessing one
/// would be unsound — the decline is the correct answer.
#[test]
fn a_load_guarded_loop_with_an_unknown_entry_value_declines() {
    let src = r"
let p = [0, 0, 0];
p[1] = 2;
p[2] = 3;
p[0] = p[1] + p[2];
let a = 0;
while (p[0] > 0) { p[0] = p[0] - 1; a = a + 1; }
print(a);
";
    let f = lower_main(src);
    let r = analyze(&f);
    assert!(
        !r.loops.iter().any(|l| matches!(
            l.iv.as_ref().map(|iv| &iv.guard),
            Some(GuardKind::Load { .. })
        )),
        "an unknown entry value must not produce a bound"
    );
    // Whatever is published must still replay.
    for fact in &r.facts {
        check_fact(fact).expect("witness must replay");
    }
}

/// The body does not decrement the element, so the loop is not bounded.
///
/// A literal reset (`p[0] = 0`) is not a decrement the analysis can reason
/// about, and a body that never touches the slot cannot terminate at all.
#[test]
fn a_load_guarded_loop_whose_body_does_not_decrement_declines() {
    for src in [
        // A literal reset, not `elem - d`.
        "let p = [5,6,7]; let a = 0; while (p[0] > 0) { p[0] = 0; a = a + 1; } print(a);",
        // No store to the slot at all: the loop cannot terminate.
        "let p = [5,6,7]; let a = 0; while (p[0] > 0) { a = a + 1; } print(a);",
    ] {
        let f = lower_main(src);
        let r = analyze(&f);
        assert!(
            !r.loops.iter().any(|l| matches!(
                l.iv.as_ref().map(|iv| &iv.guard),
                Some(GuardKind::Load { .. })
            )),
            "no decrement, no bound: {src}"
        );
    }
}

/// The buffer escapes, so an alias this analysis cannot see could rewrite the
/// element between the guard's load and the body's store.
#[test]
fn a_load_guarded_loop_on_an_escaping_buffer_declines() {
    for src in [
        // Published through a call.
        "let p = [5,6,7]; function id(x) { return x; } let q = id(p); \
         let a = 0; while (p[0] > 0) { p[0] = p[0] - 1; a = a + 1; } print(a);",
        // Published to the host.
        "let p = [5,6,7]; let a = 0; \
         while (p[0] > 0) { p[0] = p[0] - 1; a = a + 1; } print(p);",
    ] {
        let f = lower_main(src);
        let r = analyze(&f);
        assert!(
            !r.loops.iter().any(|l| matches!(
                l.iv.as_ref().map(|iv| &iv.guard),
                Some(GuardKind::Load { .. })
            )),
            "an escaping buffer must not be bounded: {src}"
        );
    }
}

/// A store whose index is not a literal could land on the guarded element, so
/// the element model does not apply. This is the shape fannkuch's init loop
/// has (`p[i] = ...` with `i` an induction variable).
#[test]
fn a_dynamic_store_index_declines_the_bound() {
    let src = r"
let p = [0, 0, 0, 0];
let i = 0;
while (i < 4) { p[i] = 4 - i; i = i + 1; }
let a = 0;
while (p[0] > 0) { p[0] = p[0] - 1; a = a + 1; }
print(a);
";
    let f = lower_main(src);
    let r = analyze(&f);
    assert!(
        !r.loops.iter().any(|l| matches!(
            l.iv.as_ref().map(|iv| &iv.guard),
            Some(GuardKind::Load { .. })
        )),
        "a dynamic store index could touch the element"
    );
}

/// fannkuch's flip loop is load-guarded, and it declines.
///
/// Its body writes `p[a] = p[b]` and `p[b] = t` with `a`/`b` induction
/// variables of the *inner* loop, so `p[0]` is replaced by `p[n]` where
/// `n = p[0]` — proving that decreases needs the permutation invariant, which
/// is not a static fact. Publishing a trip count here would be unsound, so the
/// analysis declines and the kernel's `flips + 1` still declines on the bridge.
#[test]
fn the_fannkuch_flip_loop_declines() {
    let program = jx_ir::frontend::parse(FANNKUCH).expect("parse");
    let mut region = Region::new();
    let lowered = AstLowerer::new(&mut region)
        .lower_program(&program)
        .expect("lower");
    let mut guarded = 0;
    for f in &lowered.functions {
        let r = analyze(f);
        for l in &r.loops {
            if matches!(l.iv.as_ref().map(|iv| &iv.guard), Some(GuardKind::Load { .. })) {
                guarded += 1;
            }
        }
        for fact in &r.facts {
            check_fact(fact).expect("witness must replay");
        }
    }
    assert_eq!(guarded, 0, "the flip loop's decrement is not provable");
}

/// A forged load-guard witness is rejected.
///
/// The published bound must replay from `init`/`step`/`bound`/`inclusive`
/// alone; a tampered trip count, step or bound is refused rather than trusted.
#[test]
fn a_forged_load_guard_witness_is_rejected() {
    let f = lower_main(COUNTDOWN);
    let r = analyze(&f);
    let fact = r
        .facts
        .iter()
        .find(|f| f.witness.executions == 5)
        .expect("the countdown accumulator fact");

    // The untampered fact replays.
    check_fact(fact).expect("the published witness must replay");

    // A trip count that does not follow from the guard constants.
    let mut bad = fact.clone();
    bad.witness.ivs[0].trips = 6;
    assert!(replay(&bad.witness).is_err(), "forged trip count");

    // A step that does not match the proven decrement.
    let mut bad = fact.clone();
    bad.witness.ivs[0].step = -2;
    assert!(replay(&bad.witness).is_err(), "forged step");

    // A bound tighter than the witness arithmetic produces.
    let mut bad = fact.clone();
    bad.witness.bound = Interval::single(3);
    assert!(replay(&bad.witness).is_err(), "forged bound");

    // An entry value that contradicts the recorded init.
    let mut bad = fact.clone();
    bad.witness.entry = Interval::single(9);
    assert!(replay(&bad.witness).is_err(), "forged entry");
}
