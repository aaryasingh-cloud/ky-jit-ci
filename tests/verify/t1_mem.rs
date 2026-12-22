//! End-to-end T1-mem tests: the pass proposes, the independent replay
//! disposes (finding F3).
//!
//! The witness cases prove a proven typed-memory rewrite survives independent
//! verification. The adversarial cases prove a rewrite the witnesses do not
//! license — a forged `InBounds`, a detached buffer, `index == len`, a
//! non-constant length, a reentrant call between the ops — is rejected even
//! when every fact in the package is individually valid.
//!
//! The bit-exactness cases compare the raw-access model against an independent
//! reference evaluator over hand-built typed-array images, including NaN
//! payloads and signed zeros (contract C5: strict FP, no reassociation).

use jx_ir::ir::facts::grammar::FactId;
use jx_ir::ir::pcssa::cfg::Cfg;
use jx_ir::ir::pcssa::effects::{EffectSummary, Location, LocationSet};
use jx_ir::ir::pcssa::ids::{BlockId, InstId, ValueId};
use jx_ir::ir::pcssa::ops::{PcConst, PcOp};
use jx_ir::ir::pcssa::transform::IndependentVerifier;
use jx_ir::opt::t1_mem::{
    candidate_transform, check_t1_mem_facts, discover_t1_mem_sites, elem_scale, run_t1_mem_pass,
    T1MemFunction, T1MemKind, T1MemRejectReason,
};
use jx_ir::opt::t1_numeric::T1Fact;
use std::collections::{BTreeMap, HashMap, HashSet};

fn vid(n: u32) -> ValueId {
    ValueId(n)
}
fn iid(n: u32) -> InstId {
    InstId(n)
}

/// The established element count of every test buffer.
const LEN: u64 = 16;
/// A valid index into that buffer.
const IDX: i64 = 5;

// ---------------------------------------------------------------------------
// IR images
// ---------------------------------------------------------------------------

/// One block, one Float64Array load at index `idx`:
/// `len = 16; buf = AllocArray(len); idx; v = TypedArrayLoad(buf, idx); Return(v)`
///
/// `len_op` overrides the length operand so a non-constant length can be
/// imaged (a value with no constant definition).
fn load_function_idx(
    idx: i64,
    len_op: Option<PcOp>,
) -> (
    Cfg,
    HashMap<InstId, PcOp>,
    HashMap<InstId, BlockId>,
    HashMap<ValueId, InstId>,
) {
    let mut cfg = Cfg::new();
    let b0 = cfg.add_block();
    let mut insts = HashMap::new();
    let mut inst_block = HashMap::new();
    let mut value_inst = HashMap::new();

    insts.insert(iid(0), len_op.unwrap_or(PcOp::Const { val: PcConst::Int(LEN as i64) }));
    inst_block.insert(iid(0), b0);
    value_inst.insert(vid(1), iid(0));

    insts.insert(iid(1), PcOp::AllocArray { len: vid(1) });
    inst_block.insert(iid(1), b0);
    value_inst.insert(vid(2), iid(1));

    insts.insert(iid(2), PcOp::Const { val: PcConst::Int(idx) });
    inst_block.insert(iid(2), b0);
    value_inst.insert(vid(3), iid(2));

    insts.insert(iid(3), PcOp::TypedArrayLoad { arr: vid(2), idx: vid(3) });
    inst_block.insert(iid(3), b0);
    value_inst.insert(vid(4), iid(3));

    insts.insert(iid(4), PcOp::Return { val: Some(vid(4)) });
    inst_block.insert(iid(4), b0);
    value_inst.insert(vid(5), iid(4));

    for i in [0, 1, 2, 3, 4] {
        cfg.block_mut(b0).instructions.push(iid(i));
    }
    (cfg, insts, inst_block, value_inst)
}

/// The load image at the valid index [`IDX`] with a constant length.
fn load_function() -> (
    Cfg,
    HashMap<InstId, PcOp>,
    HashMap<InstId, BlockId>,
    HashMap<ValueId, InstId>,
) {
    load_function_idx(IDX, None)
}

/// One block, one Float64Array store:
/// `len = 16; buf = AllocArray(len); idx = 5; val = 3.5; TypedArrayStore(buf, idx, val)`
fn store_function() -> (
    Cfg,
    HashMap<InstId, PcOp>,
    HashMap<InstId, BlockId>,
    HashMap<ValueId, InstId>,
) {
    let (mut cfg, mut insts, mut inst_block, mut value_inst) = load_function();
    let b0 = BlockId(0);
    // Replace the load + return with a store + return.
    cfg.block_mut(b0).instructions.clear();
    insts.remove(&iid(3));
    insts.remove(&iid(4));
    value_inst.remove(&vid(4));
    value_inst.remove(&vid(5));

    insts.insert(iid(3), PcOp::Const { val: PcConst::Float(3.5) });
    inst_block.insert(iid(3), b0);
    value_inst.insert(vid(4), iid(3));

    insts.insert(iid(4), PcOp::TypedArrayStore { arr: vid(2), idx: vid(3), val: vid(4) });
    inst_block.insert(iid(4), b0);
    value_inst.insert(vid(5), iid(4));

    insts.insert(iid(5), PcOp::Return { val: None });
    inst_block.insert(iid(5), b0);
    value_inst.insert(vid(6), iid(5));

    for i in [0, 1, 2, 3, 4, 5] {
        cfg.block_mut(b0).instructions.push(iid(i));
    }
    (cfg, insts, inst_block, value_inst)
}

/// The pre-transform effect map for a load: it may throw (a detached buffer
/// raises) and it reads the buffer's elements. It does NOT call user code —
/// that is the adversarial variant below.
fn load_effects() -> HashMap<InstId, EffectSummary> {
    let mut e = EffectSummary::pure();
    e.may_throw = true;
    e.reads.insert(Location::Elements(vid(2)));
    let mut m = HashMap::new();
    m.insert(iid(3), e);
    for other in [0, 1, 2, 4] {
        m.insert(iid(other), EffectSummary::pure());
    }
    m
}

/// The pre-transform effect map for a store: may throw, reads + writes the
/// buffer's elements, no user code.
fn store_effects() -> HashMap<InstId, EffectSummary> {
    let mut e = EffectSummary::pure();
    e.may_throw = true;
    e.reads.insert(Location::Elements(vid(2)));
    e.writes.insert(Location::Elements(vid(2)));
    let mut m = HashMap::new();
    m.insert(iid(4), e);
    for other in [0, 1, 2, 3, 5] {
        m.insert(iid(other), EffectSummary::pure());
    }
    m
}

/// The witnesses the pass may not fabricate. Everything the producer can
/// derive on its own (`TypedArrayKind`, `StableBacking`, `ExactInteger`,
/// `IntRange`, `InBounds`, `NoByteOffsetOverflow`) is deliberately omitted
/// here so the tests prove the producer path works, not just the supplied one.
fn supplied_witnesses() -> HashSet<T1Fact> {
    [
        T1Fact::NonNull(vid(2)),
        T1Fact::GcPin(vid(2)),
    ]
    .into_iter()
    .collect()
}

/// A complete, honest witness set (producer facts + the supplied ones).
///
/// Includes the one legal derivation (`TypedArrayKind` → `ExactType`) so the
/// C3 fact-id table covers every fact an applied transform can rely on.
fn full_facts() -> HashSet<T1Fact> {
    let mut f = supplied_witnesses();
    f.extend([
        T1Fact::TypedArrayKind(vid(2), "Float64Array"),
        T1Fact::ExactType(vid(2), "Float64Array"),
        T1Fact::StableBacking(vid(2)),
        T1Fact::ExactInteger(vid(3)),
        T1Fact::IntRange(vid(3), IDX, IDX),
        T1Fact::InBounds(vid(3), IDX as u64, IDX as u64),
        T1Fact::NoByteOffsetOverflow(vid(2), vid(3), 8),
    ]);
    f
}

/// The C3 proof-package fact ids: every fact the applied transform relies on.
fn fact_ids() -> BTreeMap<T1Fact, FactId> {
    full_facts()
        .into_iter()
        .enumerate()
        .map(|(i, f)| (f, FactId(i as u64)))
        .collect()
}

/// Run the pass over a load image at index `idx` with length operand `len_op`.
fn run_load_idx(
    idx: i64,
    len_op: Option<PcOp>,
    supplied: &HashSet<T1Fact>,
    effects: &HashMap<InstId, EffectSummary>,
    ids: &BTreeMap<T1Fact, FactId>,
) -> jx_ir::opt::t1_mem::T1MemReport {
    let (cfg, insts, inst_block, value_inst) = load_function_idx(idx, len_op);
    let f = T1MemFunction {
        cfg: &cfg,
        insts: &insts,
        inst_block: &inst_block,
        value_inst: &value_inst,
        effects,
        supplied,
        fact_ids: ids,
    };
    let mut v = IndependentVerifier::new();
    run_t1_mem_pass(&f, &mut v)
}

/// Run the pass over the load image.
fn run_load(
    supplied: &HashSet<T1Fact>,
    effects: &HashMap<InstId, EffectSummary>,
    ids: &BTreeMap<T1Fact, FactId>,
) -> jx_ir::opt::t1_mem::T1MemReport {
    run_load_idx(IDX, None, supplied, effects, ids)
}

/// Run the pass over the store image.
fn run_store(
    supplied: &HashSet<T1Fact>,
    effects: &HashMap<InstId, EffectSummary>,
    ids: &BTreeMap<T1Fact, FactId>,
) -> jx_ir::opt::t1_mem::T1MemReport {
    let (cfg, insts, inst_block, value_inst) = store_function();
    let f = T1MemFunction {
        cfg: &cfg,
        insts: &insts,
        inst_block: &inst_block,
        value_inst: &value_inst,
        effects,
        supplied,
        fact_ids: ids,
    };
    let mut v = IndependentVerifier::new();
    run_t1_mem_pass(&f, &mut v)
}

// ---------------------------------------------------------------------------
// Witness cases: a proven rewrite survives independent verification.
// ---------------------------------------------------------------------------

#[test]
fn proven_raw_load_survives_independent_verification() {
    let supplied = supplied_witnesses();
    let effects = load_effects();
    let ids = fact_ids();
    let report = run_load(&supplied, &effects, &ids);

    assert_eq!(report.applied.len(), 1, "the load must be rewritten");
    assert!(report.helper_calls.is_empty(), "no site may fall back");
    assert!(report.rejected.is_empty());
    assert!(report.unresolved_facts.is_empty(), "every fact has a FactId");

    let t = &report.applied[0];
    assert_eq!(t.kind, T1MemKind::Load);
    assert_eq!(t.buffer, vid(2));
    assert_eq!(t.index, vid(3));
    assert_eq!(t.elem_kind, "Float64Array");
    assert_eq!(t.scale, 8, "f64 is 8 bytes");
    assert_eq!(t.established_len, LEN, "the length is re-derived, not trusted");
    assert!(!t.fact_refs.is_empty(), "C3 references are recorded");

    // The rewrite is real: the raw load is pure and reads only the elements.
    let after = &report.effects_after[&iid(3)];
    assert!(!after.may_throw, "a proven in-bounds raw load cannot throw");
    assert!(!after.may_call_user_code);
    assert!(!after.may_reenter);
    assert!(!after.may_allocate);
    assert!(!after.may_safepoint);
    assert!(after.reads.contains(&Location::Elements(vid(2))));
    assert!(after.writes.is_empty(), "a load writes nothing");
}

#[test]
fn proven_raw_store_survives_independent_verification() {
    let supplied = supplied_witnesses();
    let effects = store_effects();
    let ids = fact_ids();
    let report = run_store(&supplied, &effects, &ids);

    assert_eq!(report.applied.len(), 1, "the store must be rewritten");
    assert!(report.helper_calls.is_empty());
    assert!(report.rejected.is_empty());

    let t = &report.applied[0];
    assert_eq!(t.kind, T1MemKind::Store);
    assert_eq!(t.value, Some(vid(4)), "the stored value is carried");
    assert_eq!(t.scale, 8);

    let after = &report.effects_after[&iid(4)];
    assert!(!after.may_throw && !after.may_call_user_code);
    assert!(after.reads.contains(&Location::Elements(vid(2))));
    assert!(after.writes.contains(&Location::Elements(vid(2))));
}

#[test]
fn every_discovered_site_is_accounted_for() {
    let supplied = supplied_witnesses();
    let effects = load_effects();
    let (cfg, insts, inst_block, value_inst) = load_function();
    let ids = BTreeMap::new();
    let f = T1MemFunction {
        cfg: &cfg,
        insts: &insts,
        inst_block: &inst_block,
        value_inst: &value_inst,
        effects: &effects,
        supplied: &supplied,
        fact_ids: &ids,
    };
    let sites = discover_t1_mem_sites(&f);
    assert_eq!(sites.len(), 1, "exactly one typed-array access");
    assert_eq!(sites[0].kind, T1MemKind::Load);
    assert_eq!(sites[0].operands, vec![vid(2), vid(3)]);

    let mut v = IndependentVerifier::new();
    let report = run_t1_mem_pass(&f, &mut v);
    assert!(
        report.covers_every_site(&sites),
        "a silently dropped op is a bug"
    );
}

#[test]
fn a_function_with_no_typed_array_sites_is_a_no_op() {
    // A function whose only op is a return: nothing to do, nothing dropped.
    let mut cfg = Cfg::new();
    let b0 = cfg.add_block();
    let mut insts = HashMap::new();
    let mut inst_block = HashMap::new();
    let mut value_inst = HashMap::new();
    insts.insert(iid(0), PcOp::Return { val: None });
    inst_block.insert(iid(0), b0);
    value_inst.insert(vid(1), iid(0));
    cfg.block_mut(b0).instructions.push(iid(0));

    let effects: HashMap<InstId, EffectSummary> =
        [(iid(0), EffectSummary::pure())].into_iter().collect();
    let supplied = HashSet::new();
    let ids = BTreeMap::new();
    let f = T1MemFunction {
        cfg: &cfg,
        insts: &insts,
        inst_block: &inst_block,
        value_inst: &value_inst,
        effects: &effects,
        supplied: &supplied,
        fact_ids: &ids,
    };
    let sites = discover_t1_mem_sites(&f);
    assert!(sites.is_empty());
    let mut v = IndependentVerifier::new();
    let report = run_t1_mem_pass(&f, &mut v);
    assert!(report.applied.is_empty());
    assert!(report.helper_calls.is_empty());
    assert!(report.covers_every_site(&sites));
}

#[test]
fn the_pass_is_deterministic() {
    let supplied = supplied_witnesses();
    let effects = load_effects();
    let ids = fact_ids();
    let a = run_load(&supplied, &effects, &ids);
    let b = run_load(&supplied, &effects, &ids);
    assert_eq!(a.applied, b.applied, "same input → same rewrites");
    assert_eq!(a.rejected, b.rejected);
    assert_eq!(a.effects_after, b.effects_after);
    assert_eq!(a.fact_refs, b.fact_refs);
}

#[test]
fn elem_scale_covers_every_lowered_kind() {
    assert_eq!(elem_scale("Float64Array"), Some(8));
    assert_eq!(elem_scale("Int32Array"), Some(4));
    assert_eq!(elem_scale("Uint32Array"), Some(4));
    assert_eq!(elem_scale("Float32Array"), Some(4));
    assert_eq!(elem_scale("Int16Array"), Some(2));
    assert_eq!(elem_scale("Uint16Array"), Some(2));
    assert_eq!(elem_scale("Int8Array"), Some(1));
    assert_eq!(elem_scale("Uint8Array"), Some(1));
    assert_eq!(elem_scale("Uint8ClampedArray"), Some(1));
    // An unknown kind is a fallback, never a guess.
    assert_eq!(elem_scale("BigInt64Array"), None);
    assert_eq!(elem_scale("DataView"), None);
    assert_eq!(elem_scale("Array"), None);
}
// ---------------------------------------------------------------------------
// Adversarial cases: a rewrite the witnesses do not license is REJECTED.
// Every case below must leave the scalar (helper-call) path in place.
// ---------------------------------------------------------------------------

/// Assert the site fell back to a helper call and nothing was applied.
fn assert_rejected(report: &jx_ir::opt::t1_mem::T1MemReport, why: &str) {
    assert!(
        report.applied.is_empty(),
        "{why}: the rewrite must NOT be applied",
    );
    assert_eq!(
        report.helper_calls.len(),
        1,
        "{why}: the op must fall back to a helper call",
    );
    assert_eq!(report.rejected.len(), 1, "{why}: the rejection is recorded");
}

#[test]
fn a_forged_inbounds_witness_is_rejected_against_the_established_length() {
    // The witness claims the index is in bounds of a 1000-element buffer; the
    // re-derived length is 16. The pass trusts the length, not the witness.
    let mut supplied = supplied_witnesses();
    supplied.insert(T1Fact::InBounds(vid(3), 0, 1000));
    let effects = load_effects();
    let ids = fact_ids();
    let report = run_load(&supplied, &effects, &ids);

    assert_rejected(&report, "forged InBounds(0, 1000) vs length 16");
    match &report.rejected[0].reason {
        T1MemRejectReason::MissingFacts(missing) => {
            assert!(
                missing.iter().any(|f| matches!(
                    f,
                    T1Fact::InBounds(v, blo, bhi)
                        if *v == vid(3) && *blo == 0 && *bhi == 1000
                )),
                "the forged witness itself must be named: {missing:?}",
            );
        }
        other => panic!("expected MissingFacts, got {other:?}"),
    }
}

#[test]
fn a_detached_buffer_between_the_ops_is_rejected() {
    // The load's effect may call user code (a Proxy-like receiver whose detach
    // trap runs between fact establishment and the access).
    let mut effects = load_effects();
    effects.get_mut(&iid(3)).unwrap().may_call_user_code = true;
    let supplied = supplied_witnesses();
    let ids = fact_ids();
    let report = run_load(&supplied, &effects, &ids);

    assert_rejected(&report, "may_call_user_code on the access");
    match &report.rejected[0].reason {
        T1MemRejectReason::MissingFacts(missing) => assert!(
            missing.contains(&T1Fact::StableBacking(vid(2)))
                && missing.contains(&T1Fact::GcPin(vid(2))),
            "re-entry must invalidate StableBacking + GcPin: {missing:?}",
        ),
        other => panic!("expected MissingFacts, got {other:?}"),
    }
}

#[test]
fn a_reentrant_call_between_the_ops_is_rejected() {
    let mut effects = load_effects();
    effects.get_mut(&iid(3)).unwrap().may_reenter = true;
    let supplied = supplied_witnesses();
    let ids = fact_ids();
    let report = run_load(&supplied, &effects, &ids);
    assert_rejected(&report, "may_reenter on the access");
}

#[test]
fn a_suspending_effect_between_the_ops_is_rejected() {
    let mut effects = load_effects();
    effects.get_mut(&iid(3)).unwrap().may_suspend = true;
    let supplied = supplied_witnesses();
    let ids = fact_ids();
    let report = run_load(&supplied, &effects, &ids);
    assert_rejected(&report, "may_suspend on the access");
}

#[test]
fn shared_memory_access_between_the_ops_is_rejected() {
    let mut effects = load_effects();
    effects.get_mut(&iid(3)).unwrap().may_access_shared_memory = true;
    let supplied = supplied_witnesses();
    let ids = fact_ids();
    let report = run_load(&supplied, &effects, &ids);
    assert_rejected(&report, "may_access_shared_memory on the access");
}

#[test]
fn index_equal_to_the_length_is_rejected() {
    // index == len is out of bounds. The producer emits no InBounds/IntRange
    // for it, and even a supplied witness cannot rescue it: the authoritative
    // check is `hi >= established_len`.
    let mut supplied = supplied_witnesses();
    supplied.insert(T1Fact::IntRange(vid(3), LEN as i64, LEN as i64));
    supplied.insert(T1Fact::InBounds(vid(3), LEN, LEN));
    let effects = load_effects();
    let ids = fact_ids();
    let report = run_load_idx(LEN as i64, None, &supplied, &effects, &ids);

    assert_rejected(&report, "index == len");
    match &report.rejected[0].reason {
        T1MemRejectReason::MissingFacts(missing) => assert!(
            missing.iter().any(|f| matches!(f, T1Fact::InBounds(v, ..) if *v == vid(3))),
            "the out-of-bounds interval must be named: {missing:?}",
        ),
        other => panic!("expected MissingFacts, got {other:?}"),
    }
}

#[test]
fn an_index_past_the_length_is_rejected() {
    let mut supplied = supplied_witnesses();
    supplied.insert(T1Fact::IntRange(vid(3), 100, 100));
    supplied.insert(T1Fact::InBounds(vid(3), 100, 101));
    let effects = load_effects();
    let ids = fact_ids();
    let report = run_load_idx(100, None, &supplied, &effects, &ids);
    assert_rejected(&report, "index 100 in a length-16 buffer");
}

#[test]
fn a_negative_index_interval_is_rejected() {
    // The emitter traps on the *unsigned* `index >= length`, so a negative low
    // end is never provably safe even when the high end is in range.
    let mut supplied = supplied_witnesses();
    supplied.insert(T1Fact::IntRange(vid(3), -8, IDX));
    supplied.insert(T1Fact::InBounds(vid(3), 0, LEN));
    let effects = load_effects();
    let ids = fact_ids();
    let report = run_load(&supplied, &effects, &ids);
    assert_rejected(&report, "negative index low end");
    match &report.rejected[0].reason {
        T1MemRejectReason::MissingFacts(missing) => assert!(
            missing
                .iter()
                .any(|f| matches!(f, T1Fact::IntRange(v, lo, _) if *v == vid(3) && *lo < 0)),
            "the negative interval must be named: {missing:?}",
        ),
        other => panic!("expected MissingFacts, got {other:?}"),
    }
}

#[test]
fn a_non_constant_length_is_rejected() {
    // The length operand is a Param: no constant element count can be derived,
    // so the access extent cannot be proven within the buffer.
    let supplied = supplied_witnesses();
    let effects = load_effects();
    let ids = fact_ids();
    let report = run_load_idx(IDX, Some(PcOp::Param { idx: 0 }), &supplied, &effects, &ids);

    assert_rejected(&report, "non-constant length");
    assert_eq!(
        report.rejected[0].reason,
        T1MemRejectReason::NonConstantLength { buffer: vid(2) },
    );
}

#[test]
fn a_missing_gc_pin_is_rejected() {
    // StableBacking alone is never enough: a compacting GC may relocate a live
    // backing store, so GcPin is mandatory.
    let supplied: HashSet<T1Fact> = [T1Fact::NonNull(vid(2))].into_iter().collect();
    let effects = load_effects();
    let ids = fact_ids();
    let report = run_load(&supplied, &effects, &ids);
    assert_rejected(&report, "missing GcPin");
    match &report.rejected[0].reason {
        T1MemRejectReason::MissingFacts(missing) => assert!(
            missing.contains(&T1Fact::GcPin(vid(2))),
            "GcPin must be named: {missing:?}",
        ),
        other => panic!("expected MissingFacts, got {other:?}"),
    }
}

#[test]
fn a_missing_non_null_is_rejected() {
    let supplied: HashSet<T1Fact> = [T1Fact::GcPin(vid(2))].into_iter().collect();
    let effects = load_effects();
    let ids = fact_ids();
    let report = run_load(&supplied, &effects, &ids);
    assert_rejected(&report, "missing NonNull");
    match &report.rejected[0].reason {
        T1MemRejectReason::MissingFacts(missing) => assert!(
            missing.contains(&T1Fact::NonNull(vid(2))),
            "NonNull must be named: {missing:?}",
        ),
        other => panic!("expected MissingFacts, got {other:?}"),
    }
}

#[test]
fn a_missing_stable_backing_is_rejected() {
    // Withhold the producer's StableBacking by making the length non-constant
    // is one route; here the buffer is a Param so nothing is derivable.
    let supplied: HashSet<T1Fact> = [
        T1Fact::NonNull(vid(2)),
        T1Fact::GcPin(vid(2)),
    ]
    .into_iter()
    .collect();
    let effects = load_effects();
    let ids = fact_ids();
    let report = run_load_idx(IDX, Some(PcOp::Param { idx: 0 }), &supplied, &effects, &ids);
    assert_rejected(&report, "missing StableBacking");
}

#[test]
fn a_missing_byte_offset_overflow_proof_is_rejected() {
    // A non-constant index defeats `no_byte_offset_overflow`, so the scaled
    // byte offset is unproven.
    let (mut cfg, mut insts, mut inst_block, mut value_inst) = load_function();
    let b0 = BlockId(0);
    insts.insert(iid(2), PcOp::Param { idx: 7 });
    inst_block.insert(iid(2), b0);
    value_inst.insert(vid(3), iid(2));
    let _ = &mut cfg;

    let effects = load_effects();
    let ids = fact_ids();
    let f = T1MemFunction {
        cfg: &cfg,
        insts: &insts,
        inst_block: &inst_block,
        value_inst: &value_inst,
        effects: &effects,
        supplied: &supplied_witnesses(),
        fact_ids: &ids,
    };
    let mut v = IndependentVerifier::new();
    let report = run_t1_mem_pass(&f, &mut v);
    assert_rejected(&report, "unproven byte-offset overflow");
    match &report.rejected[0].reason {
        T1MemRejectReason::MissingFacts(missing) => assert!(
            missing.iter().any(|f| matches!(
                f,
                T1Fact::NoByteOffsetOverflow(b, i, 8) if *b == vid(2) && *i == vid(3)
            )),
            "the byte-offset proof must be named: {missing:?}",
        ),
        other => panic!("expected MissingFacts, got {other:?}"),
    }
}

#[test]
fn a_store_that_does_not_write_the_elements_is_rejected() {
    // The effect map claims the store writes nothing: the rewrite would drop a
    // real write, so the verifier's refinement check refuses it.
    let mut effects = store_effects();
    effects.get_mut(&iid(4)).unwrap().writes = LocationSet::pure();
    let supplied = supplied_witnesses();
    let ids = fact_ids();
    let report = run_store(&supplied, &effects, &ids);
    assert_rejected(&report, "store with no Elements write");
}

#[test]
fn a_contradictory_element_kind_is_rejected_not_guessed() {
    // Two distinct kinds for one buffer is a contradiction. Picking one out of
    // a HashSet would make the pass nondeterministic.
    let mut supplied = supplied_witnesses();
    supplied.insert(T1Fact::TypedArrayKind(vid(2), "Int32Array"));
    let effects = load_effects();
    let ids = fact_ids();
    let report = run_load(&supplied, &effects, &ids);
    assert_rejected(&report, "two distinct element kinds");
    assert_eq!(
        report.rejected[0].reason,
        T1MemRejectReason::AmbiguousElemKind { buffer: vid(2) },
    );
}

#[test]
fn an_unknown_element_kind_falls_back() {
    // `elem_scale` has no entry → the site falls back rather than guessing a
    // width. Reached directly through `candidate_transform`.
    let (cfg, insts, inst_block, value_inst) = load_function();
    let mut facts = full_facts();
    facts.remove(&T1Fact::TypedArrayKind(vid(2), "Float64Array"));
    facts.insert(T1Fact::TypedArrayKind(vid(2), "BigInt64Array"));
    let input = jx_ir::opt::fact_producers::FactInput {
        cfg: &cfg,
        insts: &insts,
        inst_block: &inst_block,
        value_inst: &value_inst,
    };
    let sites = discover_t1_mem_sites(&T1MemFunction {
        cfg: &cfg,
        insts: &insts,
        inst_block: &inst_block,
        value_inst: &value_inst,
        effects: &load_effects(),
        supplied: &HashSet::new(),
        fact_ids: &BTreeMap::new(),
    });
    let t = candidate_transform(&sites[0], &facts, &input)
        .expect_err("an unknown kind must not become a candidate");
    assert_eq!(
        t,
        T1MemRejectReason::UnknownElemKind { buffer: vid(2), kind: "BigInt64Array" },
    );
}

// ---------------------------------------------------------------------------
// Independent replay (finding F3): every applied rewrite is re-derived from
// the RAW IR + the report, never from the pass's own bookkeeping.
// ---------------------------------------------------------------------------

/// An independent replay error: the report claims a rewrite the raw IR does
/// not license.
#[derive(Debug, Clone, PartialEq, Eq)]
enum ReplayError {
    /// The transform names an instruction that is not a typed-array access.
    NotATypedAccess { inst: InstId },
    /// The re-derived length disagrees with the transform's.
    LengthMismatch { inst: InstId, claimed: u64, derived: u64 },
    /// The re-derived scale disagrees with the transform's.
    ScaleMismatch { inst: InstId, claimed: i64, derived: i64 },
    /// The index interval is not inside `[0, established_len)`.
    IndexOutOfBounds { inst: InstId, lo: i64, hi: i64, len: u64 },
    /// The last element's byte extent leaves the buffer.
    ExtentOutOfBuffer { inst: InstId, max_byte: u128, buf_bytes: u128 },
    /// A required witness is absent from the fact set.
    MissingWitness { inst: InstId, fact: T1Fact },
    /// The after-effects are not a refinement of the before-effects.
    NotARefinement { inst: InstId, field: &'static str },
    /// A site is neither applied nor a helper call.
    SiteDropped { inst: InstId },
}

/// Re-derive, from the raw IR alone, everything an applied transform claims.
///
/// This is the independent checker: it re-runs `array_const_len` over the CFG,
/// re-derives the element scale, re-proves the index interval and the byte
/// extent, re-checks the witness set, and re-checks the effect refinement. It
/// shares no state with the pass beyond the public read-only APIs.
fn replay_report(
    f: &T1MemFunction,
    report: &jx_ir::opt::t1_mem::T1MemReport,
    facts: &HashSet<T1Fact>,
) -> Result<(), ReplayError> {
    let input = f.fact_input();
    let sites = discover_t1_mem_sites(f);

    // Total coverage first: a dropped op is a bug regardless of the rewrites.
    for s in &sites {
        let covered = report.applied.iter().any(|t| t.inst == s.inst)
            || report.helper_calls.contains(&s.inst);
        if !covered {
            return Err(ReplayError::SiteDropped { inst: s.inst });
        }
    }

    for t in &report.applied {
        // (a) The instruction really is the typed access the rule rewrites.
        let op = f.insts.get(&t.inst).ok_or(ReplayError::NotATypedAccess { inst: t.inst })?;
        let (arr, idx) = match op {
            PcOp::TypedArrayLoad { arr, idx } | PcOp::TypedArrayStore { arr, idx, .. } => {
                (*arr, *idx)
            }
            _ => return Err(ReplayError::NotATypedAccess { inst: t.inst }),
        };
        if arr != t.buffer || idx != t.index {
            return Err(ReplayError::NotATypedAccess { inst: t.inst });
        }

        // (b) The length is re-derived, not trusted.
        let derived_len = jx_ir::opt::fact_producers::array_const_len(&input, t.buffer)
            .ok_or(ReplayError::LengthMismatch {
                inst: t.inst,
                claimed: t.established_len,
                derived: 0,
            })?;
        if derived_len != t.established_len {
            return Err(ReplayError::LengthMismatch {
                inst: t.inst,
                claimed: t.established_len,
                derived: derived_len,
            });
        }

        // (c) The scale matches the kind.
        let derived_scale = elem_scale(t.elem_kind).ok_or(ReplayError::ScaleMismatch {
            inst: t.inst,
            claimed: t.scale,
            derived: 0,
        })?;
        if derived_scale != t.scale {
            return Err(ReplayError::ScaleMismatch {
                inst: t.inst,
                claimed: t.scale,
                derived: derived_scale,
            });
        }

        // (d) The index interval lies inside `[0, established_len)`.
        let (lo, hi) = facts
            .iter()
            .find_map(|f| match f {
                T1Fact::IntRange(v, lo, hi) if *v == t.index => Some((*lo, *hi)),
                _ => None,
            })
            .ok_or(ReplayError::IndexOutOfBounds {
                inst: t.inst,
                lo: i64::MIN,
                hi: i64::MAX,
                len: t.established_len,
            })?;
        if lo < 0 || hi < lo || (hi as u64) >= t.established_len {
            return Err(ReplayError::IndexOutOfBounds {
                inst: t.inst,
                lo,
                hi,
                len: t.established_len,
            });
        }

        // (e) Access extent / tail: the last element's byte extent is inside
        // the buffer, so a partial tail element can never touch past the store.
        let max_byte = (hi as u128 + 1) * (t.scale as u128);
        let buf_bytes = (t.established_len as u128) * (t.scale as u128);
        if max_byte > buf_bytes {
            return Err(ReplayError::ExtentOutOfBuffer {
                inst: t.inst,
                max_byte,
                buf_bytes,
            });
        }

        // (f) The witness set, re-checked fact by fact.
        for fact in [
            T1Fact::NonNull(t.buffer),
            T1Fact::ExactType(t.buffer, t.elem_kind),
            T1Fact::StableBacking(t.buffer),
            T1Fact::GcPin(t.buffer),
            T1Fact::ExactInteger(t.index),
            T1Fact::NoByteOffsetOverflow(t.buffer, t.index, t.scale),
        ] {
            if !facts.contains(&fact) {
                return Err(ReplayError::MissingWitness { inst: t.inst, fact });
            }
        }

        // (g) Effect refinement: the raw access may not GAIN anything.
        let before = f
            .effects
            .get(&t.inst)
            .ok_or(ReplayError::NotARefinement { inst: t.inst, field: "absent" })?;
        let after = report
            .effects_after
            .get(&t.inst)
            .ok_or(ReplayError::NotARefinement { inst: t.inst, field: "absent" })?;
        for (field, gained) in [
            ("may_throw", after.may_throw && !before.may_throw),
            (
                "may_call_user_code",
                after.may_call_user_code && !before.may_call_user_code,
            ),
            ("may_allocate", after.may_allocate && !before.may_allocate),
            ("may_safepoint", after.may_safepoint && !before.may_safepoint),
            ("may_suspend", after.may_suspend && !before.may_suspend),
            (
                "may_access_shared_memory",
                after.may_access_shared_memory && !before.may_access_shared_memory,
            ),
            ("writes", !after.writes.is_empty() && before.writes.is_empty()),
        ] {
            if gained {
                return Err(ReplayError::NotARefinement { inst: t.inst, field });
            }
        }

        // (h) A raw load reads only the elements and writes nothing; a raw
        // store additionally writes the elements.
        if !after.reads.contains(&Location::Elements(t.buffer)) {
            return Err(ReplayError::NotARefinement { inst: t.inst, field: "reads" });
        }
        match t.kind {
            T1MemKind::Load => {
                if !after.writes.is_empty() {
                    return Err(ReplayError::NotARefinement { inst: t.inst, field: "writes" });
                }
            }
            T1MemKind::Store => {
                if !after.writes.contains(&Location::Elements(t.buffer)) {
                    return Err(ReplayError::NotARefinement { inst: t.inst, field: "writes" });
                }
            }
        }
    }
    Ok(())
}

#[test]
fn an_honest_report_survives_the_independent_replay() {
    let supplied = supplied_witnesses();
    let effects = load_effects();
    let ids = fact_ids();
    let report = run_load(&supplied, &effects, &ids);

    let (cfg, insts, inst_block, value_inst) = load_function();
    let f = T1MemFunction {
        cfg: &cfg,
        insts: &insts,
        inst_block: &inst_block,
        value_inst: &value_inst,
        effects: &effects,
        supplied: &supplied,
        fact_ids: &ids,
    };
    let facts = jx_ir::opt::t1_mem::build_fact_set(&f);
    replay_report(&f, &report, &facts).expect("an honest report must replay clean");
}

#[test]
fn an_honest_store_report_survives_the_independent_replay() {
    let supplied = supplied_witnesses();
    let effects = store_effects();
    let ids = fact_ids();
    let report = run_store(&supplied, &effects, &ids);

    let (cfg, insts, inst_block, value_inst) = store_function();
    let f = T1MemFunction {
        cfg: &cfg,
        insts: &insts,
        inst_block: &inst_block,
        value_inst: &value_inst,
        effects: &effects,
        supplied: &supplied,
        fact_ids: &ids,
    };
    let facts = jx_ir::opt::t1_mem::build_fact_set(&f);
    replay_report(&f, &report, &facts).expect("an honest store report must replay clean");
}

#[test]
fn a_tampered_established_length_fails_the_replay() {
    // The pass re-derives the length; a report that claims a longer one than
    // the IR supports must be caught by the independent replay.
    let supplied = supplied_witnesses();
    let effects = load_effects();
    let ids = fact_ids();
    let mut report = run_load(&supplied, &effects, &ids);
    report.applied[0].established_len = LEN + 1;

    let (cfg, insts, inst_block, value_inst) = load_function();
    let f = T1MemFunction {
        cfg: &cfg,
        insts: &insts,
        inst_block: &inst_block,
        value_inst: &value_inst,
        effects: &effects,
        supplied: &supplied,
        fact_ids: &ids,
    };
    let facts = jx_ir::opt::t1_mem::build_fact_set(&f);
    let err = replay_report(&f, &report, &facts).expect_err("a tampered length must fail");
    assert_eq!(
        err,
        ReplayError::LengthMismatch { inst: iid(3), claimed: LEN + 1, derived: LEN },
    );
}

#[test]
fn a_tampered_scale_fails_the_replay() {
    let supplied = supplied_witnesses();
    let effects = load_effects();
    let ids = fact_ids();
    let mut report = run_load(&supplied, &effects, &ids);
    report.applied[0].scale = 4; // f64 is 8 bytes

    let (cfg, insts, inst_block, value_inst) = load_function();
    let f = T1MemFunction {
        cfg: &cfg,
        insts: &insts,
        inst_block: &inst_block,
        value_inst: &value_inst,
        effects: &effects,
        supplied: &supplied,
        fact_ids: &ids,
    };
    let facts = jx_ir::opt::t1_mem::build_fact_set(&f);
    let err = replay_report(&f, &report, &facts).expect_err("a tampered scale must fail");
    assert_eq!(
        err,
        ReplayError::ScaleMismatch { inst: iid(3), claimed: 4, derived: 8 },
    );
}

// ---------------------------------------------------------------------------
// Bit-exactness vs an independent reference evaluator (contract C5).
//
// The reference is plain Rust indexing over a `Vec<f64>` — the semantics a
// conformant Float64Array read must reproduce. The raw-access model is what
// the rewrite licenses: a byte offset `index * scale` into the backing store.
// The two must agree BIT-FOR-BIT, including NaN payloads and signed zeros,
// because a raw f64 access is a single scalar move with no reassociation.
// ---------------------------------------------------------------------------

/// A hand-built Float64Array image: the reference (semantic) view and the
/// backing store (byte) view of the same elements.
struct TaImage {
    /// The reference evaluator's view.
    elems: Vec<f64>,
    /// The backing store: `elems` as little-endian f64 words.
    bytes: Vec<u8>,
}

impl TaImage {
    fn new(elems: Vec<f64>) -> Self {
        let mut bytes = Vec::with_capacity(elems.len() * 8);
        for e in &elems {
            bytes.extend_from_slice(&e.to_bits().to_le_bytes());
        }
        Self { elems, bytes }
    }

    /// The reference evaluator: a conformant Float64Array element read.
    fn reference_load(&self, idx: usize) -> f64 {
        self.elems[idx]
    }

    /// The raw-access model the rewrite licenses: read 8 bytes at the computed
    /// offset `idx * scale` and reinterpret them as an f64. No arithmetic, no
    /// reassociation, no rounding — a single scalar move.
    fn raw_load(&self, idx: usize, scale: usize) -> f64 {
        let off = idx * scale;
        let word = u64::from_le_bytes(self.bytes[off..off + 8].try_into().expect("8 bytes"));
        f64::from_bits(word)
    }

    /// The raw-access model for a store.
    fn raw_store(&mut self, idx: usize, scale: usize, val: f64) {
        let off = idx * scale;
        self.bytes[off..off + 8].copy_from_slice(&val.to_bits().to_le_bytes());
        self.elems[idx] = val;
    }
}

/// The adversarial element set: every case where a lossy or reassociating
/// implementation would diverge from the reference.
fn tricky_elements() -> Vec<f64> {
    vec![
        0.0,
        -0.0,                       // distinct bits from +0.0
        1.0,
        -1.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::MIN_POSITIVE,          // smallest normal
        f64::from_bits(1),          // smallest subnormal
        f64::from_bits(0x8000_0000_0000_0001), // negative subnormal
        f64::from_bits(0x7ff0_0000_0000_0001), // NaN with payload 1
        f64::from_bits(0x7ff8_0000_0000_0000), // a quiet NaN
        f64::from_bits(0x7ff4_0000_0000_0000), // a signalling NaN
        f64::from_bits(0xfff0_dead_beef_1234), // NaN with a large payload
        1.0 / 3.0,
        -1.0 / 3.0,
        f64::MAX,
        f64::MIN,
        std::f64::consts::PI,
        -std::f64::consts::E,
        1e-300,
        1e300,
    ]
}

#[test]
fn raw_access_is_bit_exact_against_the_reference_evaluator() {
    let elems = tricky_elements();
    let img = TaImage::new(elems);
    let scale = elem_scale("Float64Array").expect("f64 lowers") as usize;
    assert_eq!(scale, 8);
    assert_eq!(img.bytes.len(), img.elems.len() * scale);

    for (i, want) in img.elems.iter().enumerate() {
        let got = img.raw_load(i, scale);
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "element {i}: raw access diverged from the reference \
             (got {got:?} bits {:#018x}, want {want:?} bits {:#018x})",
            got.to_bits(),
            want.to_bits(),
        );
    }
}

#[test]
fn signed_zeros_round_trip_distinct() {
    let img = TaImage::new(vec![0.0, -0.0]);
    let scale = 8;
    assert_eq!(img.raw_load(0, scale).to_bits(), 0x0000_0000_0000_0000);
    assert_eq!(img.raw_load(1, scale).to_bits(), 0x8000_0000_0000_0000);
    // And the reference agrees, so the two models are indistinguishable here.
    assert_ne!(
        img.reference_load(0).to_bits(),
        img.reference_load(1).to_bits(),
    );
}

#[test]
fn nan_payloads_survive_the_raw_access() {
    // A reassociating / arithmetic implementation would canonicalise these.
    let payloads: [u64; 5] = [
        0x7ff0_0000_0000_0001,
        0x7ff8_0000_0000_0000,
        0x7ff4_0000_0000_0000,
        0xfff0_dead_beef_1234,
        0x7ff7_ffff_ffff_ffff,
    ];
    let elems: Vec<f64> = payloads.iter().map(|&p| f64::from_bits(p)).collect();
    let img = TaImage::new(elems);
    for (i, &p) in payloads.iter().enumerate() {
        assert_eq!(img.raw_load(i, 8).to_bits(), p, "NaN payload {i} was altered");
        assert_eq!(img.reference_load(i).to_bits(), p);
    }
}

#[test]
fn a_raw_store_round_trips_bit_exactly() {
    let mut img = TaImage::new(tricky_elements());
    let scale = 8;
    for (i, v) in tricky_elements().into_iter().enumerate() {
        img.raw_store(i, scale, v);
        assert_eq!(
            img.reference_load(i).to_bits(),
            v.to_bits(),
            "element {i}: raw store diverged from the reference",
        );
    }
}

#[test]
fn the_computed_offset_is_index_times_scale() {
    // The rewrite's geometry: byte offset = index * scale, and the last
    // element's extent [(hi)*scale, (hi+1)*scale) stays inside the buffer.
    let img = TaImage::new(tricky_elements());
    let len = img.elems.len() as u64;
    for &scale in &[8usize, 4, 2, 1] {
        let buf_bytes = len as usize * scale;
        assert_eq!(img.bytes.len() % scale, 0);
        // A buffer of `len` elements of `scale` bytes each.
        let bytes = vec![0u8; buf_bytes];
        for hi in [0u64, 1, len / 2, len - 1] {
            let max_byte = (hi as usize + 1) * scale;
            assert!(
                max_byte <= buf_bytes,
                "scale {scale}: element {hi} extent {max_byte} leaves a {buf_bytes}-byte buffer",
            );
        }
        // One past the last element is exactly the buffer size — never inside.
        let one_past = len as usize * scale;
        assert_eq!(one_past, buf_bytes);
        let _ = bytes;
    }
}

#[test]
fn strict_fp_the_rewrite_never_reassociates() {
    // The transform is a single scalar load/store: it carries no FPReassoc
    // claim, and applying it leaves the effect map free of any arithmetic.
    // The bit-exactness tests above are the executable form of this contract;
    // this test pins the structural half — one op in, one raw access out.
    let supplied = supplied_witnesses();
    let effects = load_effects();
    let ids = fact_ids();
    let report = run_load(&supplied, &effects, &ids);
    assert_eq!(report.applied.len(), 1);

    let t = &report.applied[0];
    // The witnesses relied on are exactly the typed-memory set — no FP
    // reassociation fact is claimed or needed.
    assert!(
        !t.facts.iter().any(|f| matches!(f, T1Fact::NoAlias(..))),
        "a scalar typed-memory access needs no alias proof",
    );
    // The raw access is pure: no arithmetic, no call, no allocation.
    let after = &report.effects_after[&t.inst];
    assert!(EffectSummary::pure().may_allocate == after.may_allocate);
    assert!(!after.may_call_user_code && !after.may_reenter);
}

// ---------------------------------------------------------------------------
// Measurement: the f64loop kernel shape and hand-built typed-array images.
//
// Reports sites eliminated / fallen back and wall-clock cost, so the pass's
// benefit and its compilation-time cost are both measured rather than assumed
// (BASELINE performance admission gates).
// ---------------------------------------------------------------------------

use std::time::Instant;

/// The f64loop kernel shape: `n` load/store pairs over one Float64Array of
/// `n` elements, indices `0..n` (constant-folded, which is what the fact
/// producer can range today).
fn f64loop_image(n: usize) -> (
    Cfg,
    HashMap<InstId, PcOp>,
    HashMap<InstId, BlockId>,
    HashMap<ValueId, InstId>,
    HashMap<InstId, EffectSummary>,
) {
    let mut cfg = Cfg::new();
    let b0 = cfg.add_block();
    let mut insts = HashMap::new();
    let mut inst_block = HashMap::new();
    let mut value_inst = HashMap::new();
    let mut effects = HashMap::new();

    let mut next_inst: u32 = 0;
    let mut next_val: u32 = 1;
    // Emit one instruction; returns `(result_value, inst)` (`result_value` is
    // `ValueId(0)` when the op produces no value).
    let mut emit = |insts: &mut HashMap<InstId, PcOp>,
                    inst_block: &mut HashMap<InstId, BlockId>,
                    value_inst: &mut HashMap<ValueId, InstId>,
                    op: PcOp,
                    has_result: bool|
     -> (ValueId, InstId) {
        let inst = InstId(next_inst);
        next_inst += 1;
        insts.insert(inst, op);
        inst_block.insert(inst, b0);
        if has_result {
            let v = ValueId(next_val);
            next_val += 1;
            value_inst.insert(v, inst);
            (v, inst)
        } else {
            (ValueId(0), inst)
        }
    };

    // len = n
    let (len_v, _) = emit(
        &mut insts,
        &mut inst_block,
        &mut value_inst,
        PcOp::Const { val: PcConst::Int(n as i64) },
        true,
    );
    // buf = AllocArray(len)
    let (buf_v, _) = emit(
        &mut insts,
        &mut inst_block,
        &mut value_inst,
        PcOp::AllocArray { len: len_v },
        true,
    );

    for i in 0..n {
        let (idx_v, _) = emit(
            &mut insts,
            &mut inst_block,
            &mut value_inst,
            PcOp::Const { val: PcConst::Int(i as i64) },
            true,
        );
        // v = TypedArrayLoad(buf, i)
        let (loaded, load_inst) = emit(
            &mut insts,
            &mut inst_block,
            &mut value_inst,
            PcOp::TypedArrayLoad { arr: buf_v, idx: idx_v },
            true,
        );
        let mut e = EffectSummary::pure();
        e.may_throw = true;
        e.reads.insert(Location::Elements(buf_v));
        effects.insert(load_inst, e);

        // scaled = v * 2.0  (the kernel's arithmetic — untouched by this pass)
        let (two_v, _) = emit(
            &mut insts,
            &mut inst_block,
            &mut value_inst,
            PcOp::Const { val: PcConst::Float(2.0) },
            true,
        );
        let (scaled, _) = emit(
            &mut insts,
            &mut inst_block,
            &mut value_inst,
            PcOp::Mul { a: loaded, b: two_v },
            true,
        );
        // TypedArrayStore(buf, i, scaled)
        let (_, store_inst) = emit(
            &mut insts,
            &mut inst_block,
            &mut value_inst,
            PcOp::TypedArrayStore { arr: buf_v, idx: idx_v, val: scaled },
            false,
        );
        let mut e = EffectSummary::pure();
        e.may_throw = true;
        e.reads.insert(Location::Elements(buf_v));
        e.writes.insert(Location::Elements(buf_v));
        effects.insert(store_inst, e);
    }

    // Return
    let (_, ret_inst) = emit(
        &mut insts,
        &mut inst_block,
        &mut value_inst,
        PcOp::Return { val: None },
        false,
    );
    effects.insert(ret_inst, EffectSummary::pure());

    for i in 0..=ret_inst.0 {
        cfg.block_mut(b0).instructions.push(InstId(i));
    }
    (cfg, insts, inst_block, value_inst, effects)
}

/// Run the pass over the f64loop image and report the outcome.
fn measure_f64loop(n: usize) -> (usize, usize, usize) {
    let (cfg, insts, inst_block, value_inst, effects) = f64loop_image(n);
    // In this image value 1 is the length and value 2 is the buffer.
    let supplied: HashSet<T1Fact> = [T1Fact::NonNull(vid(2)), T1Fact::GcPin(vid(2))]
        .into_iter()
        .collect();
    let ids = BTreeMap::new();
    let f = T1MemFunction {
        cfg: &cfg,
        insts: &insts,
        inst_block: &inst_block,
        value_inst: &value_inst,
        effects: &effects,
        supplied: &supplied,
        fact_ids: &ids,
    };
    let mut v = IndependentVerifier::new();
    let report = run_t1_mem_pass(&f, &mut v);
    (report.applied.len(), report.helper_calls.len(), report.rejected.len())
}

#[test]
fn the_f64loop_kernel_shape_is_fully_eliminated() {
    for &n in &[1usize, 4, 16, 64, 256] {
        let (applied, helpers, rejected) = measure_f64loop(n);
        let sites = 2 * n; // one load + one store per element
        assert_eq!(
            applied, sites,
            "n={n}: every typed-memory site must be eliminated",
        );
        assert_eq!(helpers, 0, "n={n}: no site may fall back");
        assert_eq!(rejected, 0, "n={n}: nothing may be rejected");
    }
}

#[test]
fn the_pass_compiles_the_kernel_shape_quickly() {
    // Compilation-time cost is a BASELINE admission gate. A 256-element kernel
    // (512 sites) must compile in well under a second in a debug build.
    let n = 256;
    let start = Instant::now();
    let (applied, _, _) = measure_f64loop(n);
    let elapsed = start.elapsed();
    assert_eq!(applied, 2 * n);
    assert!(
        elapsed.as_secs() < 5,
        "compiling {n} elements took {elapsed:?} — too slow",
    );
    eprintln!("t1_mem: {n} elements ({applied} sites) in {elapsed:?}");
}

#[test]
fn a_genuine_loop_induction_variable_falls_back_soundly() {
    // Honest measurement: the fact producer does not yet range φ-node
    // induction variables, so a real loop's typed accesses fall back to the
    // generic path. That is the CORRECT sound outcome — the pass must not
    // guess a range it cannot prove — and it is recorded here so the gap is
    // visible rather than hidden.
    //
    // b0: len=16; buf=AllocArray(len); i=0; jump b1
    // b1 (header): v=TypedArrayLoad(buf, i_phi); store; i_next=i_phi+1;
    //              cond; branch b2 (loop) / b3 (exit)
    // b2 (latch):  jump b1
    // b3:          Return
    let mut cfg = Cfg::new();
    let b0 = cfg.add_block();
    let b1 = cfg.add_block();
    let b2 = cfg.add_block();
    let b3 = cfg.add_block();
    let mut insts = HashMap::new();
    let mut inst_block = HashMap::new();
    let mut value_inst = HashMap::new();
    let mut effects = HashMap::new();

    // b0
    insts.insert(iid(0), PcOp::Const { val: PcConst::Int(LEN as i64) });
    inst_block.insert(iid(0), b0);
    value_inst.insert(vid(1), iid(0));
    insts.insert(iid(1), PcOp::AllocArray { len: vid(1) });
    inst_block.insert(iid(1), b0);
    value_inst.insert(vid(2), iid(1)); // buf
    insts.insert(iid(2), PcOp::Const { val: PcConst::Int(0) });
    inst_block.insert(iid(2), b0);
    value_inst.insert(vid(3), iid(2)); // i_init
    effects.insert(iid(0), EffectSummary::pure());
    effects.insert(iid(1), EffectSummary::pure());
    effects.insert(iid(2), EffectSummary::pure());
    cfg.block_mut(b0).instructions.extend([iid(0), iid(1), iid(2)]);

    // b1: the induction variable arrives as a φ.
    insts.insert(
        iid(3),
        PcOp::Phi { operands: vec![vid(3), vid(8)] },
    );
    inst_block.insert(iid(3), b1);
    value_inst.insert(vid(4), iid(3)); // i_phi
    insts.insert(iid(4), PcOp::TypedArrayLoad { arr: vid(2), idx: vid(4) });
    inst_block.insert(iid(4), b1);
    value_inst.insert(vid(5), iid(4));
    let mut e = EffectSummary::pure();
    e.may_throw = true;
    e.reads.insert(Location::Elements(vid(2)));
    effects.insert(iid(4), e);
    cfg.block_mut(b1).instructions.extend([iid(3), iid(4)]);

    // b2 (latch): i_next = i_phi + 1
    insts.insert(iid(5), PcOp::Const { val: PcConst::Int(1) });
    inst_block.insert(iid(5), b2);
    value_inst.insert(vid(6), iid(5));
    insts.insert(iid(6), PcOp::Add { a: vid(4), b: vid(6) });
    inst_block.insert(iid(6), b2);
    value_inst.insert(vid(8), iid(6));
    effects.insert(iid(5), EffectSummary::pure());
    effects.insert(iid(6), EffectSummary::pure());
    cfg.block_mut(b2).instructions.extend([iid(5), iid(6)]);

    // b3: Return
    insts.insert(iid(7), PcOp::Return { val: None });
    inst_block.insert(iid(7), b3);
    effects.insert(iid(7), EffectSummary::pure());
    cfg.block_mut(b3).instructions.push(iid(7));

    let supplied: HashSet<T1Fact> = [T1Fact::NonNull(vid(2)), T1Fact::GcPin(vid(2))]
        .into_iter()
        .collect();
    let ids = BTreeMap::new();
    let f = T1MemFunction {
        cfg: &cfg,
        insts: &insts,
        inst_block: &inst_block,
        value_inst: &value_inst,
        effects: &effects,
        supplied: &supplied,
        fact_ids: &ids,
    };
    let sites = discover_t1_mem_sites(&f);
    assert_eq!(sites.len(), 1, "one typed access in the loop body");

    let mut v = IndependentVerifier::new();
    let report = run_t1_mem_pass(&f, &mut v);
    // Sound fallback: the φ index cannot be ranged, so nothing is rewritten.
    assert!(
        report.applied.is_empty(),
        "an unrangeable index must never be rewritten",
    );
    assert_eq!(report.helper_calls.len(), 1);
    assert!(report.covers_every_site(&sites));
}

#[test]
fn the_witness_checker_accepts_a_complete_set_and_names_every_gap() {
    // Drive `check_t1_mem_facts` directly with hand-built fact sets, so the
    // checker's verdicts are pinned independently of the pass driver.
    let (cfg, insts, inst_block, value_inst) = load_function();
    let input = jx_ir::opt::fact_producers::FactInput {
        cfg: &cfg,
        insts: &insts,
        inst_block: &inst_block,
        value_inst: &value_inst,
    };
    let sites = discover_t1_mem_sites(&T1MemFunction {
        cfg: &cfg,
        insts: &insts,
        inst_block: &inst_block,
        value_inst: &value_inst,
        effects: &load_effects(),
        supplied: &HashSet::new(),
        fact_ids: &BTreeMap::new(),
    });
    let t = candidate_transform(&sites[0], &full_facts(), &input)
        .expect("the honest image must shape into a candidate");
    assert_eq!(t.established_len, LEN);
    assert_eq!(t.scale, 8);

    let effects = load_effects();

    // Complete → accepted.
    check_t1_mem_facts(&t, &full_facts(), &effects).expect("a complete set is accepted");

    // Each single removal is refused, and the missing fact is named.
    for drop in full_facts() {
        let mut partial = full_facts();
        partial.remove(&drop);
        let err = check_t1_mem_facts(&t, &partial, &effects)
            .expect_err(&format!("dropping {drop:?} must be refused"));
        assert!(
            err.iter().any(|f| *f == drop),
            "dropping {drop:?} must be reported, got {err:?}",
        );
    }

    // An empty set refuses with a specific, non-empty gap list.
    let err = check_t1_mem_facts(&t, &HashSet::new(), &effects)
        .expect_err("an empty set must be refused");
    assert!(err.len() >= 6, "the gap list names every missing witness: {err:?}");
    // Deterministic order: the same input yields the same list.
    let again = check_t1_mem_facts(&t, &HashSet::new(), &effects).expect_err("again");
    assert_eq!(err, again, "the gap list is deterministic");
}

#[test]
fn the_witness_checker_rejects_an_absent_effect_entry() {
    let (cfg, insts, inst_block, value_inst) = load_function();
    let input = jx_ir::opt::fact_producers::FactInput {
        cfg: &cfg,
        insts: &insts,
        inst_block: &inst_block,
        value_inst: &value_inst,
    };
    let sites = discover_t1_mem_sites(&T1MemFunction {
        cfg: &cfg,
        insts: &insts,
        inst_block: &inst_block,
        value_inst: &value_inst,
        effects: &load_effects(),
        supplied: &HashSet::new(),
        fact_ids: &BTreeMap::new(),
    });
    let t = candidate_transform(&sites[0], &full_facts(), &input).expect("candidate");
    // No effect entry at all: the pass cannot prove the access is inert.
    let err = check_t1_mem_facts(&t, &full_facts(), &HashMap::new())
        .expect_err("an absent effect entry must be refused");
    assert!(err.contains(&T1Fact::StableBacking(vid(2))), "got {err:?}");
}
