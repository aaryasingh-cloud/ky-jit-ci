//! End-to-end T1 numeric tests: the pass proposes, the independent verifier
//! disposes (finding F3).
//!
//! The witness cases prove a proven rewrite survives verification; the
//! adversarial cases prove a rewrite the witnesses do not license — or an
//! effect claim they do not justify — is rejected even when every fact in the
//! package is individually valid.

use jx_ir::ir::pcssa::cfg::Cfg;
use jx_ir::ir::pcssa::effects::{EffectSummary, Location};
use jx_ir::ir::pcssa::ids::{BlockId, InstId, ValueId};
use jx_ir::ir::pcssa::ops::{PcConst, PcOp};
use jx_ir::ir::pcssa::transform::IndependentVerifier;
use jx_ir::opt::t1_pass::{
    discover_t1_sites, run_t1_pass, T1Function, T1RejectReason, T1SiteKind,
};
use jx_ir::opt::t1_numeric::T1Fact;
use jx_ir::verify::t1_numeric::{verify_t1_pass, verify_t1_transform, T1VerifyCtx, T1VerifyError};
use jx_ir::verify::PcssaFunction;
use std::collections::{BTreeMap, HashMap, HashSet};

fn vid(n: u32) -> ValueId {
    ValueId(n)
}
fn iid(n: u32) -> InstId {
    InstId(n)
}

/// One block: `arr = TypedArrayLoad(buf=1, idx=2)`, `Return(arr)`.
fn ta_function() -> (Cfg, HashMap<InstId, PcOp>, HashMap<InstId, BlockId>, HashMap<ValueId, InstId>) {
    let mut cfg = Cfg::new();
    let b0 = cfg.add_block();
    let mut insts = HashMap::new();
    let mut inst_block = HashMap::new();
    let mut value_inst = HashMap::new();
    insts.insert(iid(0), PcOp::TypedArrayLoad { arr: vid(1), idx: vid(2) });
    inst_block.insert(iid(0), b0);
    value_inst.insert(vid(3), iid(0));
    insts.insert(iid(1), PcOp::Return { val: Some(vid(3)) });
    inst_block.insert(iid(1), b0);
    value_inst.insert(vid(4), iid(1));
    cfg.block_mut(b0).instructions.push(iid(0));
    cfg.block_mut(b0).instructions.push(iid(1));
    (cfg, insts, inst_block, value_inst)
}

/// Generic (pre-transform) effects: the typed-array load may throw and may
/// call user code (a detached buffer or a proxy-like receiver).
fn generic_effects() -> HashMap<InstId, EffectSummary> {
    let mut e = EffectSummary::pure();
    e.may_throw = true;
    e.may_call_user_code = true;
    e.reads.insert(Location::Elements(vid(1)));
    let mut m = HashMap::new();
    m.insert(iid(0), e);
    m.insert(iid(1), EffectSummary::pure());
    m
}

fn full_facts() -> HashSet<T1Fact> {
    [
        T1Fact::NonNull(vid(1)),
        T1Fact::TypedArrayKind(vid(1), "Float64Array"),
        T1Fact::StableBacking(vid(1)),
        T1Fact::GcPin(vid(1)),
        T1Fact::ExactInteger(vid(2)),
        T1Fact::IntRange(vid(2), 0, 99),
        // Half-open: the inclusive interval [0, 99] is licensed by [0, 100).
        T1Fact::InBounds(vid(2), 0, 100),
        T1Fact::NoByteOffsetOverflow(vid(1), vid(2), 8),
    ]
    .into_iter()
    .collect()
}

/// The `PcssaFunction` view the verifier consumes, mirroring the CFG above.
fn pcssa_view(insts: &HashMap<InstId, PcOp>) -> PcssaFunction {
    let mut f = PcssaFunction::new(BlockId(0));
    f.blocks.insert(BlockId(0), vec![iid(0), iid(1)]);
    for (&inst, op) in insts {
        f.insts.insert(inst, op.clone());
    }
    f
}

fn run_pass(
    supplied: &HashSet<T1Fact>,
) -> (
    jx_ir::opt::t1_pass::T1PassReport,
    HashMap<InstId, PcOp>,
    HashMap<InstId, EffectSummary>,
) {
    let (cfg, insts, inst_block, value_inst) = ta_function();
    let effects = generic_effects();
    let fact_ids = BTreeMap::new();
    let bitwise: Vec<(InstId, ValueId)> = Vec::new();
    let f = T1Function {
        cfg: &cfg,
        insts: &insts,
        inst_block: &inst_block,
        value_inst: &value_inst,
        effects: &effects,
        supplied,
        fact_ids: &fact_ids,
        bitwise_sites: &bitwise,
    };
    let mut v = IndependentVerifier::new();
    let report = run_t1_pass(&f, &mut v);
    (report, insts, effects)
}

// ---------------------------------------------------------------------------
// Witness cases: a proven rewrite survives independent verification.
// ---------------------------------------------------------------------------

#[test]
fn proven_raw_load_survives_independent_verification() {
    let supplied = full_facts();
    let (report, insts, before) = run_pass(&supplied);
    assert_eq!(report.applied.len(), 1, "the load must be rewritten");
    assert!(report.helper_calls.is_empty());

    let func = pcssa_view(&insts);
    let bitwise = BTreeMap::new();
    let ctx = T1VerifyCtx {
        func: &func,
        facts: &supplied,
        before: &before,
        bitwise_operands: &bitwise,
    };
    verify_t1_pass(&report, &ctx).expect("an honest report must verify");

    // The rewrite is real: the raw load is pure and reads only the elements.
    let after = &report.effects_after[&iid(0)];
    assert!(!after.may_throw && !after.may_call_user_code);
    assert!(after.reads.contains(&Location::Elements(vid(1))));
    assert!(after.writes.is_empty());
}

#[test]
fn every_discovered_site_is_accounted_for() {
    let supplied = full_facts();
    let (cfg, insts, inst_block, value_inst) = ta_function();
    let effects = generic_effects();
    let fact_ids = BTreeMap::new();
    let bitwise: Vec<(InstId, ValueId)> = Vec::new();
    let f = T1Function {
        cfg: &cfg,
        insts: &insts,
        inst_block: &inst_block,
        value_inst: &value_inst,
        effects: &effects,
        supplied: &supplied,
        fact_ids: &fact_ids,
        bitwise_sites: &bitwise,
    };
    let sites = discover_t1_sites(&f);
    assert_eq!(sites.len(), 1);
    assert_eq!(sites[0].kind, T1SiteKind::TypedArrayLoad);
    assert_eq!(sites[0].operands, vec![vid(1), vid(2)]);

    let mut v = IndependentVerifier::new();
    let report = run_t1_pass(&f, &mut v);
    assert!(report.covers_every_site(&sites));
}

#[test]
fn honest_fallback_verifies_and_names_the_missing_witness() {
    // No GcPin: a compacting GC may still relocate the backing store, so the
    // load must go through a helper call.
    let mut supplied = full_facts();
    supplied.remove(&T1Fact::GcPin(vid(1)));
    let (report, insts, before) = run_pass(&supplied);
    assert!(report.applied.is_empty());
    assert_eq!(report.helper_calls, vec![iid(0)]);
    match &report.rejected[0].reason {
        T1RejectReason::MissingFacts(missing) => {
            assert!(missing.contains(&T1Fact::GcPin(vid(1))));
        }
        other => panic!("expected MissingFacts, got {other:?}"),
    }

    let func = pcssa_view(&insts);
    let bitwise = BTreeMap::new();
    let ctx = T1VerifyCtx {
        func: &func,
        facts: &supplied,
        before: &before,
        bitwise_operands: &bitwise,
    };
    verify_t1_pass(&report, &ctx).expect("an honest fallback must verify");
    // The generic effects are untouched.
    assert!(report.effects_after[&iid(0)].may_throw);
}

// ---------------------------------------------------------------------------
// Adversarial cases: tampered reports are rejected (F3).
// ---------------------------------------------------------------------------

#[test]
fn adversarial_rewrite_of_the_wrong_op_is_rejected() {
    let supplied = full_facts();
    let (mut report, insts, before) = run_pass(&supplied);
    // Point the applied transform at an instruction that is not the load.
    if let Some(t) = report.applied.first_mut() {
        match t {
            jx_ir::opt::t1_numeric::T1Transform::TypedArrayLoadToRaw { inst, .. } => {
                *inst = iid(1);
            }
            other => panic!("unexpected transform {other:?}"),
        }
    }
    let func = pcssa_view(&insts);
    let bitwise = BTreeMap::new();
    let ctx = T1VerifyCtx {
        func: &func,
        facts: &supplied,
        before: &before,
        bitwise_operands: &bitwise,
    };
    let err = verify_t1_pass(&report, &ctx).expect_err("must be rejected");
    assert!(
        matches!(err, T1VerifyError::UnapprovedRule { .. }),
        "got {err:?}"
    );
}

#[test]
fn adversarial_effect_claim_the_witnesses_do_not_license_is_rejected() {
    let supplied = full_facts();
    let (mut report, insts, before) = run_pass(&supplied);
    // Forge a "raw" load that still may throw: the refinement did not happen.
    let mut fake = EffectSummary::pure();
    fake.may_throw = true;
    fake.reads.insert(Location::Elements(vid(1)));
    report.effects_after.insert(iid(0), fake);

    let func = pcssa_view(&insts);
    let bitwise = BTreeMap::new();
    let ctx = T1VerifyCtx {
        func: &func,
        facts: &supplied,
        before: &before,
        bitwise_operands: &bitwise,
    };
    let err = verify_t1_pass(&report, &ctx).expect_err("must be rejected");
    assert!(
        matches!(err, T1VerifyError::RawAccessRetainsEffect { field: "may_throw", .. }),
        "got {err:?}"
    );
}

#[test]
fn adversarial_dropped_site_is_rejected() {
    let supplied = full_facts();
    let (mut report, insts, before) = run_pass(&supplied);
    // Remove the helper routing for an op that is neither applied nor routed.
    report.applied.clear();
    report.helper_calls.clear();

    let func = pcssa_view(&insts);
    let bitwise = BTreeMap::new();
    let ctx = T1VerifyCtx {
        func: &func,
        facts: &supplied,
        before: &before,
        bitwise_operands: &bitwise,
    };
    let err = verify_t1_pass(&report, &ctx).expect_err("must be rejected");
    assert!(
        matches!(err, T1VerifyError::CoverageGap { inst } if inst == iid(0)),
        "got {err:?}"
    );
}

#[test]
fn adversarial_double_handling_is_rejected() {
    let supplied = full_facts();
    let (mut report, insts, before) = run_pass(&supplied);
    // The same op applied AND routed to a helper call.
    report.helper_calls.push(iid(0));

    let func = pcssa_view(&insts);
    let bitwise = BTreeMap::new();
    let ctx = T1VerifyCtx {
        func: &func,
        facts: &supplied,
        before: &before,
        bitwise_operands: &bitwise,
    };
    let err = verify_t1_pass(&report, &ctx).expect_err("must be rejected");
    assert!(
        matches!(err, T1VerifyError::DoubleHandled { inst } if inst == iid(0)),
        "got {err:?}"
    );
}

#[test]
fn adversarial_negative_index_is_rejected() {
    let func = pcssa_view(&{
        let (_, insts, _, _) = ta_function();
        insts
    });
    let mut facts = full_facts();
    facts.remove(&T1Fact::IntRange(vid(2), 0, 99));
    facts.insert(T1Fact::IntRange(vid(2), -5, 99));
    let before = generic_effects();
    let bitwise = BTreeMap::new();
    let ctx = T1VerifyCtx {
        func: &func,
        facts: &facts,
        before: &before,
        bitwise_operands: &bitwise,
    };
    let t = jx_ir::opt::t1_numeric::T1Transform::TypedArrayLoadToRaw {
        inst: iid(0),
        buffer: vid(1),
        index: vid(2),
        facts: facts.iter().copied().collect(),
    };
    let err = verify_t1_transform(&t, &ctx, &before).expect_err("must be rejected");
    assert!(
        matches!(err, T1VerifyError::NegativeIndex { lo: -5, .. }),
        "got {err:?}"
    );
}

#[test]
fn adversarial_unproven_integer_unboxing_is_rejected() {
    // 1/2 == 0.5 in JS: unboxing a division to i32 is a different program.
    let mut func = PcssaFunction::new(BlockId(0));
    func.blocks.insert(BlockId(0), vec![iid(0)]);
    func.insts.insert(iid(0), PcOp::Div { a: vid(1), b: vid(2) });
    let facts: HashSet<T1Fact> = [
        T1Fact::ExactInteger(vid(1)),
        T1Fact::ExactInteger(vid(2)),
        T1Fact::IntRange(vid(1), 0, 10),
        T1Fact::IntRange(vid(2), 1, 10),
    ]
    .into_iter()
    .collect();
    let mut before = HashMap::new();
    let mut be = EffectSummary::pure();
    be.may_throw = true;
    before.insert(iid(0), be);
    let mut after = HashMap::new();
    after.insert(iid(0), EffectSummary::pure());
    let bitwise = BTreeMap::new();
    let ctx = T1VerifyCtx {
        func: &func,
        facts: &facts,
        before: &before,
        bitwise_operands: &bitwise,
    };
    let t = jx_ir::opt::t1_numeric::T1Transform::IntArithUnbox {
        inst: iid(0),
        facts: Vec::new(),
    };
    let err = verify_t1_transform(&t, &ctx, &after).expect_err("must be rejected");
    assert!(
        matches!(err, T1VerifyError::NonIntegerPreservingOp { .. }),
        "got {err:?}"
    );
}

#[test]
fn adversarial_unboxing_whose_result_leaves_i32_is_rejected() {
    let mut func = PcssaFunction::new(BlockId(0));
    func.blocks.insert(BlockId(0), vec![iid(0)]);
    func.insts.insert(iid(0), PcOp::Add { a: vid(1), b: vid(2) });
    let facts: HashSet<T1Fact> = [
        T1Fact::ExactInteger(vid(1)),
        T1Fact::ExactInteger(vid(2)),
        T1Fact::IntRange(vid(1), 0, i64::from(i32::MAX)),
        T1Fact::IntRange(vid(2), 0, i64::from(i32::MAX)),
    ]
    .into_iter()
    .collect();
    let mut before = HashMap::new();
    let mut be = EffectSummary::pure();
    be.may_throw = true;
    before.insert(iid(0), be);
    let mut after = HashMap::new();
    after.insert(iid(0), EffectSummary::pure());
    let bitwise = BTreeMap::new();
    let ctx = T1VerifyCtx {
        func: &func,
        facts: &facts,
        before: &before,
        bitwise_operands: &bitwise,
    };
    let t = jx_ir::opt::t1_numeric::T1Transform::IntArithUnbox {
        inst: iid(0),
        facts: Vec::new(),
    };
    let err = verify_t1_transform(&t, &ctx, &after).expect_err("must be rejected");
    assert!(
        matches!(err, T1VerifyError::IntResultOverflows { .. }),
        "got {err:?}"
    );
}

#[test]
fn adversarial_bitwise_site_without_a_declaration_is_rejected() {
    let mut func = PcssaFunction::new(BlockId(0));
    func.blocks.insert(BlockId(0), vec![iid(4)]);
    func.insts.insert(iid(4), PcOp::Const { val: PcConst::Int(1) });
    let facts: HashSet<T1Fact> = [T1Fact::ExactInteger(vid(9))].into_iter().collect();
    let mut before = HashMap::new();
    before.insert(iid(4), EffectSummary::pure());
    let mut after = HashMap::new();
    after.insert(iid(4), EffectSummary::pure());
    let bitwise = BTreeMap::new(); // never declared
    let ctx = T1VerifyCtx {
        func: &func,
        facts: &facts,
        before: &before,
        bitwise_operands: &bitwise,
    };
    let t = jx_ir::opt::t1_numeric::T1Transform::BitwiseToInt32 {
        inst: iid(4),
        facts: Vec::new(),
    };
    let err = verify_t1_transform(&t, &ctx, &after).expect_err("must be rejected");
    assert!(
        matches!(err, T1VerifyError::UnapprovedRule { .. }),
        "got {err:?}"
    );
}

#[test]
fn adversarial_raw_store_reading_the_wrong_location_is_rejected() {
    let mut func = PcssaFunction::new(BlockId(0));
    func.blocks.insert(BlockId(0), vec![iid(0)]);
    func.insts.insert(
        iid(0),
        PcOp::TypedArrayStore { arr: vid(1), idx: vid(2), val: vid(3) },
    );
    let facts = full_facts();
    let mut before = HashMap::new();
    let mut be = EffectSummary::pure();
    be.may_throw = true;
    be.may_call_user_code = true;
    // The generic store's footprint is unknown, so `AllFields` IS a subset:
    // the refinement direction is fine. What is wrong is that a raw store
    // must write exactly the receiver's elements.
    be.reads = jx_ir::ir::pcssa::effects::LocationSet::top();
    be.writes = jx_ir::ir::pcssa::effects::LocationSet::top();
    before.insert(iid(0), be);
    // The "raw" store writes the whole object instead of its elements.
    let mut after = HashMap::new();
    let mut ae = EffectSummary::pure();
    ae.reads.insert(Location::Elements(vid(1)));
    ae.writes.insert(Location::AllFields(vid(1)));
    after.insert(iid(0), ae);
    let bitwise = BTreeMap::new();
    let ctx = T1VerifyCtx {
        func: &func,
        facts: &facts,
        before: &before,
        bitwise_operands: &bitwise,
    };
    let t = jx_ir::opt::t1_numeric::T1Transform::TypedArrayStoreToRaw {
        inst: iid(0),
        buffer: vid(1),
        index: vid(2),
        value: vid(3),
        facts: facts.iter().copied().collect(),
    };
    let err = verify_t1_transform(&t, &ctx, &after).expect_err("must be rejected");
    assert!(
        matches!(err, T1VerifyError::WritesNotElements { .. }),
        "got {err:?}"
    );
}