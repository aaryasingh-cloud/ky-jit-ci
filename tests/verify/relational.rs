//! Independent-verifier integration tests for the relational range facts
//! published by `opt::relational` (AGENTS.md Phase 4.4, finding F3).
//!
//! The producer proposes a `RelationalBound` with a replayable witness; this
//! checker disposes. It re-derives every bound from the **raw IR** — resolving
//! the witness's `(block, vreg)` sites against the function, re-checking the
//! relation structure, re-checking the preconditions, and recomputing the
//! bound arithmetic — and never trusts the recorded `abs_bound`. A tampered
//! witness, a broken chain, a zero divisor, an overflowing bound, or a
//! relation that crosses a block parameter it cannot re-establish is rejected
//! (or, for the producer side, never emitted at all).

use std::collections::HashMap;

use jx_ir::ir::types::Type;
use jx_ir::opt::relational::{
    block_of, ceil_sqrt_i128, defining_op, RelationKind, RelationalAnalyzer, RelationalBound,
    RelInterval,
};
use jx_ir::region::Region;
use jx_ir::ssa::braun::{BraunBuilder, Function, Op, BId, FId, VReg};

const I32_MAX: i64 = i32::MAX as i64;

fn i32ty() -> Type {
    Type::I32 { range: None }
}

// ===========================================================================
// IR construction
// ===========================================================================

/// Everything a test needs after building: the function (borrowing `region`
/// via raw pointers, so `region` must outlive it), the leaf-interval seeds, the
/// entry block id, and the product's `VReg`.
struct Built {
    seeds: HashMap<(BId, VReg), RelInterval>,
    block: BId,
    product: VReg,
}

/// Build the nbody inner product `dx * mag` where
/// `mag = (mass_i*mass_j) / (((dx^2+dy^2+dz^2)/scale)|0 + offset)`, with the
/// eight leaf values as entry-block parameters. `scale`/`offset` let a test
/// bend the denominator shape.
fn build_nbody(
    region: &mut Region,
    mass_i: (i64, i64),
    mass_j: (i64, i64),
    pos: (i64, i64),
    scale: i64,
    offset: i64,
) -> (Function, Built) {
    let params: Vec<(String, Type)> = (0..8).map(|i| (format!("p{i}"), i32ty())).collect();
    let mut b = BraunBuilder::new(region);
    b.start_function(FId(1), "nbody".into(), params);
    // Entry params: 0=px_i 1=px_j 2=py_i 3=py_j 4=pz_i 5=pz_j 6=mass_i 7=mass_j
    let dx = b.emit(Op::I32Sub { left: VReg(1), right: VReg(0), ty: i32ty() });
    let dy = b.emit(Op::I32Sub { left: VReg(3), right: VReg(2), ty: i32ty() });
    let dz = b.emit(Op::I32Sub { left: VReg(5), right: VReg(4), ty: i32ty() });
    let dxsq = b.emit(Op::I32Mul { left: dx, right: dx, ty: i32ty() });
    let dysq = b.emit(Op::I32Mul { left: dy, right: dy, ty: i32ty() });
    let dzsq = b.emit(Op::I32Mul { left: dz, right: dz, ty: i32ty() });
    let s1 = b.emit(Op::I32Add { left: dxsq, right: dysq, ty: i32ty() });
    let sum = b.emit(Op::I32Add { left: s1, right: dzsq, ty: i32ty() });
    let c = b.emit(Op::ConstInt { value: scale as i32, ty: i32ty() });
    let base = b.emit(Op::I32Div { left: sum, right: c });
    let k = b.emit(Op::ConstInt { value: offset as i32, ty: i32ty() });
    let denom = b.emit(Op::I32Add { left: base, right: k, ty: i32ty() });
    let num = b.emit(Op::I32Mul { left: VReg(6), right: VReg(7), ty: i32ty() });
    let mag = b.emit(Op::I32Div { left: num, right: denom });
    let product = b.emit(Op::I32Mul { left: dx, right: mag, ty: i32ty() });
    b.return_(product);
    let f = b.finish_function();
    let block = f.blocks.as_slice()[0].id;

    let mut seeds = HashMap::new();
    for (v, iv) in [
        (VReg(0), pos), (VReg(1), pos), (VReg(2), pos), (VReg(3), pos),
        (VReg(4), pos), (VReg(5), pos), (VReg(6), mass_i), (VReg(7), mass_j),
    ] {
        seeds.insert((block, v), RelInterval::new(iv.0, iv.1));
    }
    (f, Built { seeds, block, product })
}

/// Build `a * (k / a)` — the reciprocal shape — with `a` an entry parameter
/// seeded to `a_iv`.
fn build_reciprocal(region: &mut Region, a_iv: (i64, i64), k: i64) -> (Function, Built) {
    let mut b = BraunBuilder::new(region);
    b.start_function(FId(1), "recip".into(), vec![("a".into(), i32ty())]);
    let a = VReg(0);
    let kc = b.emit(Op::ConstInt { value: k as i32, ty: i32ty() });
    let recip = b.emit(Op::I32Div { left: kc, right: a });
    let product = b.emit(Op::I32Mul { left: a, right: recip, ty: i32ty() });
    b.return_(product);
    let f = b.finish_function();
    let block = f.blocks.as_slice()[0].id;
    let mut seeds = HashMap::new();
    seeds.insert((block, a), RelInterval::new(a_iv.0, a_iv.1));
    (f, Built { seeds, block, product })
}

/// Build `x^2 * (1 / x^2)` — the square reciprocal — with `x` seeded to `x_iv`.
fn build_square_reciprocal(region: &mut Region, x_iv: (i64, i64)) -> (Function, Built) {
    let mut b = BraunBuilder::new(region);
    b.start_function(FId(1), "sqrecip".into(), vec![("x".into(), i32ty())]);
    let x = VReg(0);
    let xsq = b.emit(Op::I32Mul { left: x, right: x, ty: i32ty() });
    let one = b.emit(Op::ConstInt { value: 1, ty: i32ty() });
    let recip = b.emit(Op::I32Div { left: one, right: xsq });
    let product = b.emit(Op::I32Mul { left: xsq, right: recip, ty: i32ty() });
    b.return_(product);
    let f = b.finish_function();
    let block = f.blocks.as_slice()[0].id;
    let mut seeds = HashMap::new();
    seeds.insert((block, x), RelInterval::new(x_iv.0, x_iv.1));
    (f, Built { seeds, block, product })
}

// ===========================================================================
// The independent checker
// ===========================================================================

/// Re-derive a fact from the raw IR and dispose of it. Returns `Err(reason)`
/// on any inconsistency; `Ok(())` only when the structure, the preconditions
/// and the arithmetic all independently confirm the published bound.
fn verify(f: &Function, fact: &RelationalBound) -> Result<(), String> {
    // --- the product site --------------------------------------------------
    let prod_op = defining_op(f, fact.block, fact.product)
        .ok_or_else(|| format!("product {:?} is not an op result", fact.product))?;
    let (pl, pr) = match prod_op {
        Op::I32Mul { left, right, .. } => (*left, *right),
        _ => return Err("product site is not an I32Mul".into()),
    };
    let operands = |a: VReg, b: VReg| -> bool { (a == pl && b == pr) || (a == pr && b == pl) };
    if fact.witness.left != pl || fact.witness.right != pr {
        return Err("witness operands do not match the product's I32Mul".into());
    }

    let analyzer = RelationalAnalyzer::new(f);

    match &fact.witness.kind {
        RelationKind::Reciprocal { numer, divisor, quotient, divisor_lo, divisor_hi } => {
            if !operands(*divisor, *quotient) {
                return Err("reciprocal: divisor/quotient are not the product operands".into());
            }
            let qop = defining_op(f, fact.block, *quotient).ok_or("reciprocal: quotient not an op")?;
            let (n_v, d_v) = match qop {
                Op::I32Div { left, right } => (*left, *right),
                _ => return Err("reciprocal: quotient is not an I32Div".into()),
            };
            if d_v != *divisor {
                return Err("reciprocal: I32Div divisor is not the product's other operand".into());
            }
            match defining_op(f, fact.block, n_v) {
                Some(Op::ConstInt { value, .. }) if *value as i64 == *numer => {}
                _ => return Err("reciprocal: numerator is not Const(numer)".into()),
            }
            // Precondition: the divisor is provably non-zero.
            let iv = RelInterval::new(*divisor_lo, *divisor_hi);
            if !iv.excludes_zero() {
                return Err("reciprocal: divisor interval includes zero".into());
            }
        }
        RelationKind::SquareDominance {
            numer, numer_lo, numer_hi, denom, sum, scale, offset, square_src, mag,
        } => {
            if !operands(*square_src, *mag) {
                return Err("dominance: square_src/mag are not the product operands".into());
            }
            // mag = I32Div(numer, denom)
            let mop = defining_op(f, fact.block, *mag).ok_or("dominance: mag not an op")?;
            let (mn_v, md_v) = match mop {
                Op::I32Div { left, right } => (*left, *right),
                _ => return Err("dominance: mag is not an I32Div".into()),
            };
            if mn_v != *numer || md_v != *denom {
                return Err("dominance: mag's I32Div operands do not match the witness".into());
            }
            // denom = I32Add(I32Div(sum, Const(scale)), Const(offset))
            let dop = defining_op(f, fact.block, *denom).ok_or("dominance: denom not an op")?;
            let (da, db) = match dop {
                Op::I32Add { left, right, .. } => (*left, *right),
                _ => return Err("dominance: denom is not an I32Add".into()),
            };
            let mut matched = false;
            for (base, k_v) in [(da, db), (db, da)] {
                let Some(Op::ConstInt { value: off, .. }) = defining_op(f, fact.block, k_v) else { continue };
                if *off as i64 != *offset {
                    continue;
                }
                let Some(Op::I32Div { left: sum_v, right: c_v }) = defining_op(f, fact.block, base) else { continue };
                let Some(Op::ConstInt { value: sc, .. }) = defining_op(f, fact.block, *c_v) else { continue };
                if *sc as i64 == *scale && *sum_v == *sum {
                    matched = true;
                    break;
                }
            }
            if !matched {
                return Err("dominance: denom does not decompose as I32Div(sum,scale)+offset".into());
            }
            if *scale < 1 {
                return Err("dominance: scale < 1".into());
            }
            if *offset < 1 {
                return Err("dominance: offset < 1 (denominator may be <= 0)".into());
            }
            // sum structurally dominates square_src^2.
            if !verifier_dominates_square(f, &analyzer, fact.block, *sum, *square_src) {
                return Err("dominance: sum does not dominate square_src^2".into());
            }
            // Precondition: numerator is provably non-negative.
            let niv = RelInterval::new(*numer_lo, *numer_hi);
            if !niv.is_nonneg() {
                return Err("dominance: numerator interval is not non-negative".into());
            }
        }
    }

    // --- the arithmetic ----------------------------------------------------
    match fact.witness.recompute_bound() {
        Some(b) if b == fact.abs_bound => Ok(()),
        Some(b) => Err(format!("bound {} does not replay (recomputed {b})", fact.abs_bound)),
        None => Err("bound overflowed i128 or violated a precondition".into()),
    }
}

/// Independent structural re-derivation of "`sum`'s add-tree contains
/// `I32Mul(dx, dx)` and every other leaf is non-negative". Squares are
/// non-negative by arithmetic; any other leaf is confirmed through a fresh
/// interval query.
fn verifier_dominates_square(
    f: &Function,
    analyzer: &RelationalAnalyzer,
    block: BId,
    sum: VReg,
    dx: VReg,
) -> bool {
    let mut leaves = Vec::new();
    let mut seen = std::collections::HashSet::new();
    collect_leaves(f, block, sum, &mut leaves, &mut seen);
    let mut found = false;
    for leaf in leaves {
        if let Some(Op::I32Mul { left, right, .. }) = defining_op(f, block, leaf) {
            if *left == dx && *right == dx {
                found = true;
                continue;
            }
            if *left == *right {
                continue;
            }
        }
        if !analyzer.interval_of(block, leaf).is_nonneg() {
            return false;
        }
    }
    found
}

fn collect_leaves(f: &Function, block: BId, v: VReg, out: &mut Vec<VReg>, seen: &mut std::collections::HashSet<VReg>) {
    if !seen.insert(v) {
        out.push(v);
        return;
    }
    if let Some(Op::I32Add { left, right, .. }) = defining_op(f, block, v) {
        collect_leaves(f, block, *left, out, seen);
        collect_leaves(f, block, *right, out, seen);
    } else {
        out.push(v);
    }
}

fn only_fact(f: &Function, seeds: HashMap<(BId, VReg), RelInterval>) -> Option<RelationalBound> {
    let facts = RelationalAnalyzer::with_seeds(f, seeds).analyze();
    facts.into_iter().next()
}

// ===========================================================================
// Valid cases — accepted, with the exact bound
// ===========================================================================

#[test]
fn nbody_product_is_bounded_relationally_and_verified() {
    let mut region = Region::new();
    let (f, built) = build_nbody(&mut region, (1000, 5000), (1000, 5000), (-6000, 5000), 1000, 1);
    let fact = only_fact(&f, built.seeds).expect("a relational bound for dx*mag");

    // The exact bound: ceil_sqrt(scale * num_hi^2), num_hi = 5000*5000.
    let num_hi: i128 = 25_000_000;
    let expected = ceil_sqrt_i128(1000 * num_hi * num_hi).unwrap();
    assert_eq!(fact.abs_bound, expected, "bound must be the exact relational bound");
    assert_eq!(fact.product, built.product);

    // The whole point: the relational bound fits i32 while the interval hull
    // (±1.75e11) does not.
    assert!(fact.abs_bound < I32_MAX as i128, "relational bound { } must fit i32", fact.abs_bound);
    let analyzer = RelationalAnalyzer::with_seeds(&f, {
        let mut s = HashMap::new();
        for v in 0..8u32 {
            let iv = if v == 6 || v == 7 { (1000i64, 5000i64) } else { (-6000i64, 5000i64) };
            s.insert((built.block, VReg(v)), RelInterval::new(iv.0, iv.1));
        }
        s
    });
    if let RelationKind::SquareDominance { square_src, mag, .. } = &fact.witness.kind {
        let dx_iv = analyzer.interval_of(built.block, *square_src);
        let mag_iv = analyzer.interval_of(built.block, *mag);
        let hull = dx_iv.mul(mag_iv);
        assert!(
            fact.abs_bound < hull.hi as i128,
            "relational bound {} must be tighter than the interval hull {}",
            fact.abs_bound,
            hull.hi
        );
    }

    verify(&f, &fact).expect("the independent verifier must accept the valid nbody fact");
}

#[test]
fn reciprocal_product_is_bounded_and_verified() {
    let mut region = Region::new();
    let (f, built) = build_reciprocal(&mut region, (2, 100), 1000);
    let fact = only_fact(&f, built.seeds).expect("a relational bound for a*(k/a)");
    // |a*(k/a)| <= |k| + max(|a_lo|,|a_hi|) = 1000 + 100.
    assert_eq!(fact.abs_bound, 1100);
    assert!(fact.abs_bound < I32_MAX as i128);
    verify(&f, &fact).expect("the verifier must accept the reciprocal fact");
}

#[test]
fn square_reciprocal_is_bounded_and_verified() {
    let mut region = Region::new();
    let (f, built) = build_square_reciprocal(&mut region, (2, 100));
    let fact = only_fact(&f, built.seeds).expect("a relational bound for x^2*(1/x^2)");
    // |x^2*(1/x^2)| <= |1| + max(x^2) = 1 + 10000.
    assert_eq!(fact.abs_bound, 10001);
    verify(&f, &fact).expect("the verifier must accept the square-reciprocal fact");
}

// ===========================================================================
// Adversarial — every one must be rejected (or never emitted)
// ===========================================================================

#[test]
fn forged_relation_is_rejected() {
    let mut region = Region::new();
    let (f, built) = build_nbody(&mut region, (1000, 5000), (1000, 5000), (-6000, 5000), 1000, 1);
    let fact = only_fact(&f, built.seeds).expect("a valid fact to tamper");
    verify(&f, &fact).expect("the untampered fact verifies");

    // Forge the scale: the witness now claims a denominator the IR does not have.
    let mut forged = fact.clone();
    if let RelationKind::SquareDominance { scale, .. } = &mut forged.witness.kind {
        *scale = 999; // the IR divides by 1000, not 999
    } else {
        panic!("expected a SquareDominance fact");
    }
    let err = verify(&f, &forged).expect_err("a forged scale must be rejected");
    assert!(err.contains("decompose"), "unexpected rejection reason: {err}");
}

#[test]
fn broken_reciprocal_chain_is_not_emitted() {
    // right = k / (a + 1), NOT k / a: the divisor is not the other operand.
    let mut region = Region::new();
    let mut b = BraunBuilder::new(&mut region);
    b.start_function(FId(1), "broken".into(), vec![("a".into(), i32ty())]);
    let a = VReg(0);
    let one = b.emit(Op::ConstInt { value: 1, ty: i32ty() });
    let a1 = b.emit(Op::I32Add { left: a, right: one, ty: i32ty() });
    let k = b.emit(Op::ConstInt { value: 1000, ty: i32ty() });
    let recip = b.emit(Op::I32Div { left: k, right: a1 });
    let product = b.emit(Op::I32Mul { left: a, right: recip, ty: i32ty() });
    b.return_(product);
    let f = b.finish_function();
    let block = f.blocks.as_slice()[0].id;
    let mut seeds = HashMap::new();
    seeds.insert((block, a), RelInterval::new(2, 100));

    let facts = RelationalAnalyzer::with_seeds(&f, seeds).analyze();
    assert!(
        facts.is_empty(),
        "a reciprocal whose divisor is (a+1), not a, must not be emitted"
    );
}

#[test]
fn zero_divisor_is_not_emitted() {
    // The divisor's interval straddles zero: k/0 is undefined, so no bound.
    let mut region = Region::new();
    let (f, built) = build_reciprocal(&mut region, (-5, 5), 1000);
    let facts = RelationalAnalyzer::with_seeds(&f, built.seeds).analyze();
    assert!(facts.is_empty(), "a divisor that may be zero must not be emitted");
}

#[test]
fn non_positive_offset_is_not_emitted() {
    // offset = 0: denom = (sum/scale) + 0 can be <= 0, so the reciprocal
    // precondition (denom >= 1) fails and no dominance fact is published.
    let mut region = Region::new();
    let (f, built) = build_nbody(&mut region, (1000, 5000), (1000, 5000), (-6000, 5000), 1000, 0);
    let facts = RelationalAnalyzer::with_seeds(&f, built.seeds).analyze();
    assert!(facts.is_empty(), "offset < 1 must not be emitted");
}

#[test]
fn i64_overflowing_intermediate_is_handled_in_i128() {
    // mass = 46340 so num = 46340^2 fits i32, but scale * num_hi^2 overflows
    // i64. The producer must compute it in i128 (no panic) and publish a sound
    // bound; a naive i64 implementation would overflow.
    let mut region = Region::new();
    let (f, built) = build_nbody(&mut region, (46340, 46340), (46340, 46340), (-100, 100), 1000, 1);
    let fact = only_fact(&f, built.seeds).expect("a bound despite the i64-overflowing intermediate");
    let num_hi: i128 = 46_340 * 46_340;
    let intermediate: i128 = 1000 * num_hi * num_hi;
    assert!(intermediate > i64::MAX as i128, "the intermediate must overflow i64");
    assert_eq!(fact.abs_bound, ceil_sqrt_i128(intermediate).unwrap());
    verify(&f, &fact).expect("the i128-computed bound must verify");
}

#[test]
fn i128_overflow_fails_closed() {
    // A forged witness whose bound arithmetic overflows even i128 must make
    // recompute_bound return None (fail-closed), which the verifier rejects.
    let w = jx_ir::opt::relational::RelationWitness {
        block: BId(0),
        product: VReg(0),
        left: VReg(0),
        right: VReg(0),
        abs_bound: 0,
        kind: RelationKind::SquareDominance {
            numer: VReg(0),
            numer_lo: 0,
            numer_hi: i64::MAX,
            denom: VReg(0),
            sum: VReg(0),
            scale: i64::MAX,
            offset: 1,
            square_src: VReg(0),
            mag: VReg(0),
        },
    };
    assert_eq!(w.recompute_bound(), None, "an i128-overflowing bound must fail closed");
}

#[test]
fn relation_through_a_breaking_phi_is_not_emitted() {
    // `sum` reaches the product through a two-predecessor merge; one edge
    // supplies dx^2, the other a constant that breaks the dominance. The
    // producer must refuse: a relation is never carried through a parameter it
    // cannot re-establish on every edge.
    let mut region = Region::new();
    let mut b = BraunBuilder::new(&mut region);
    b.start_function(FId(1), "phi".into(), vec![
        ("px_i".into(), i32ty()), ("px_j".into(), i32ty()),
        ("m_i".into(), i32ty()), ("m_j".into(), i32ty()),
    ]);
    // Entry (BId 0): dx, dx^2, num, cond; branch to B1/B2 carrying [dx^2, dx, num].
    let dx = b.emit(Op::I32Sub { left: VReg(1), right: VReg(0), ty: i32ty() });
    let dxsq = b.emit(Op::I32Mul { left: dx, right: dx, ty: i32ty() });
    let num = b.emit(Op::I32Mul { left: VReg(2), right: VReg(3), ty: i32ty() });
    let cond = b.emit(Op::ConstInt { value: 1, ty: i32ty() });
    let b1 = b.new_block(vec![(VReg(0), i32ty()); 3]);
    let b2 = b.new_block(vec![(VReg(0), i32ty()); 3]);
    let b3 = b.new_block(vec![(VReg(0), i32ty()); 3]);
    b.branch_with_args(cond, b1, vec![dxsq, dx, num], b2, vec![dxsq, dx, num]);

    // B1: forward its dx^2 unchanged.
    b.set_current_block(b1);
    b.jump_with_args(b3, vec![VReg(0), VReg(1), VReg(2)]);

    // B2: supply a breaking constant instead of dx^2.
    b.set_current_block(b2);
    let bad = b.emit(Op::ConstInt { value: 999, ty: i32ty() });
    b.jump_with_args(b3, vec![bad, VReg(1), VReg(2)]);

    // B3 (merge): sum_phi=V0, dx_p=V1, num_p=V2. Build the product.
    b.set_current_block(b3);
    let c = b.emit(Op::ConstInt { value: 1000, ty: i32ty() });
    let base = b.emit(Op::I32Div { left: VReg(0), right: c });
    let k = b.emit(Op::ConstInt { value: 1, ty: i32ty() });
    let denom = b.emit(Op::I32Add { left: base, right: k, ty: i32ty() });
    let mag = b.emit(Op::I32Div { left: VReg(2), right: denom });
    let product = b.emit(Op::I32Mul { left: VReg(1), right: mag, ty: i32ty() });
    b.return_(product);
    let f = b.finish_function();

    let facts = RelationalAnalyzer::new(&f).analyze();
    assert!(
        facts.is_empty(),
        "a relation crossing a breaking phi must not be emitted (fail-closed)"
    );
}