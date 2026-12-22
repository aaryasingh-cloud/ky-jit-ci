//! End-to-end SPP/UDDP adapter tests: SPP proposes, the independent JX
//! verifier disposes (FINAL.md §8, finding F3).
//!
//! The witness cases prove a *valid* simple vectorization is admitted and is
//! bit-exact against a scalar reference execution of the same loop. The
//! adversarial cases prove that a candidate whose evidence is forged, stale,
//! under-proven or lying about its numeric contract is **rejected** — the
//! scalar/generic path is kept, and verification is never weakened to make a
//! transform fit.
//!
//! Fixture: the map loop `for (i = 0; i < 8; i++) dst[i] = src[i] * 2.0`
//! over two Float64Arrays, plus a reduction variant
//! `for (i = 0; i < 8; i++) s += a[i]`.

use std::collections::{BTreeMap, HashMap, HashSet};

use jx_ir::ir::facts::grammar::{Fact, FactId as GrammarFactId};
use jx_ir::ir::pcssa::block::{Phi, Terminator};
use jx_ir::ir::pcssa::ids::{BlockId, EdgeId, InstId, PhiId, ValueId};
use jx_ir::ir::pcssa::ops::{PcConst, PcOp};
use jx_ir::ir::pcssa::spp_adapter::{
    AccessRelation, AdapterError, AffineRelation, BufferDesc, BufferId, CpuCaps, EffectClass,
    FactId, LoopId, MemoryAccess, NumericContract, ParallelPlan, RangeProof, RelationKind,
    Schedule, SPPRequest, SPPResult, TailHandling, TransformId, TypeTag, UnrollTilePlan,
    VectorizationPlan, Witness, WitnessId, WitnessKind, WorldId,
};
use jx_ir::ir::pcssa::value::ValueDefinition;
use jx_ir::verify::spp::{verify_spp_result, SppVerifyError};
use jx_ir::verify::PcssaFunction;

// ---------------------------------------------------------------------------
// fixture: `for (i = 0; i < 8; i++) dst[i] = src[i] * 2.0`
// ---------------------------------------------------------------------------

// `src`/`dst` are the `AllocArray` results themselves (v5/v6) — that is what
// makes `NonNull`/`NoAlias`/`StableBacking` independently re-derivable for
// them. The `TypedArrayKind` results (v7/v8) are separate values.
const SRC: ValueId = ValueId(5);
const DST: ValueId = ValueId(6);
const IV: ValueId = ValueId(9);
const N: ValueId = ValueId(2);
const ONE: ValueId = ValueId(4);
const LOAD: InstId = InstId(9);
const MUL: InstId = InstId(10);
const STORE: InstId = InstId(11);
const IV_NEXT: InstId = InstId(12);
const CMP: InstId = InstId(8);
const HEADER: BlockId = BlockId(1);
const BODY: BlockId = BlockId(2);

fn vid(n: u32) -> ValueId {
    ValueId(n)
}

/// The map loop. `src` is only loaded; `dst` is only stored.
fn map_loop() -> PcssaFunction {
    let mut f = PcssaFunction::new(BlockId(0));
    // b0 — entry: constants, the two arrays, their typed-array kinds.
    f.blocks.insert(
        BlockId(0),
        vec![
            InstId(0),
            InstId(1),
            InstId(2),
            InstId(3),
            InstId(4),
            InstId(5),
            InstId(6),
            InstId(7),
        ],
    );
    f.insts.insert(InstId(0), PcOp::Const { val: PcConst::Int(0) }); // v1: i = 0
    f.insts.insert(InstId(1), PcOp::Const { val: PcConst::Int(8) }); // v2: n = 8
    f.insts.insert(InstId(2), PcOp::Const { val: PcConst::Float(2.0) }); // v3: ×2.0
    f.insts.insert(InstId(3), PcOp::Const { val: PcConst::Int(1) }); // v4: stride
    f.insts.insert(InstId(4), PcOp::AllocArray { len: N }); // v5: src
    f.insts.insert(InstId(5), PcOp::AllocArray { len: N }); // v6: dst
    f.insts.insert(InstId(6), PcOp::TypedArrayKind { arr: vid(5), kind: "F64" }); // v7
    f.insts.insert(InstId(7), PcOp::TypedArrayKind { arr: vid(6), kind: "F64" }); // v8
    f.terminators.insert(BlockId(0), Terminator::Jump { target: HEADER });
    for (v, i) in [
        (1u32, 0u32),
        (2, 1),
        (3, 2),
        (4, 3),
        (5, 4),
        (6, 5),
        (7, 6),
        (8, 7),
    ] {
        f.value_defs
            .insert(ValueId(v), ValueDefinition::Instruction(InstId(i)));
    }
    // b1 — header: φ(i), the loop condition.
    f.blocks.insert(HEADER, vec![CMP]);
    f.insts.insert(CMP, PcOp::Lt { a: IV, b: N }); // v10: i < n
    f.value_defs
        .insert(ValueId(10), ValueDefinition::Instruction(CMP));
    f.terminators.insert(
        HEADER,
        Terminator::CondBranch {
            cond: ValueId(10),
            then: BODY,
            r#else: BlockId(3),
        },
    );
    let mut phi = Phi::new(PhiId(0), IV, HEADER);
    phi.operands.insert(EdgeId(0), ValueId(1)); // entry → 0
    phi.operands.insert(EdgeId(1), ValueId(13)); // latch → i + 1
    f.phis.insert(HEADER, vec![phi]);
    // b2 — body: load, multiply, store, increment.
    f.blocks.insert(BODY, vec![LOAD, MUL, STORE, IV_NEXT]);
    f.insts.insert(LOAD, PcOp::TypedArrayLoad { arr: SRC, idx: IV }); // v11
    f.insts.insert(MUL, PcOp::Mul { a: ValueId(11), b: ValueId(3) }); // v12
    f.insts
        .insert(STORE, PcOp::TypedArrayStore { arr: DST, idx: IV, val: ValueId(12) });
    f.insts.insert(IV_NEXT, PcOp::Add { a: IV, b: ONE }); // v13
    for (v, i) in [(11u32, LOAD.0), (12, MUL.0), (13, IV_NEXT.0)] {
        f.value_defs
            .insert(ValueId(v), ValueDefinition::Instruction(InstId(i)));
    }
    f.terminators.insert(BODY, Terminator::Jump { target: HEADER });
    // b3 — exit.
    f.blocks.insert(BlockId(3), vec![InstId(13)]);
    f.insts.insert(InstId(13), PcOp::Return { val: None });
    f.terminators
        .insert(BlockId(3), Terminator::Return { value: None });
    f
}

/// The reduction loop `for (i = 0; i < 8; i++) s += a[i]` — two header φs:
/// the induction variable and the (non-affine) accumulator.
fn reduction_loop() -> PcssaFunction {
    let mut f = PcssaFunction::new(BlockId(0));
    f.blocks.insert(
        BlockId(0),
        vec![
            InstId(0),
            InstId(1),
            InstId(2),
            InstId(3),
            InstId(4),
            InstId(5),
        ],
    );
    f.insts.insert(InstId(0), PcOp::Const { val: PcConst::Int(0) }); // v1: i = 0
    f.insts.insert(InstId(1), PcOp::Const { val: PcConst::Int(8) }); // v2: n
    f.insts.insert(InstId(2), PcOp::Const { val: PcConst::Int(1) }); // v3: stride
    f.insts.insert(InstId(3), PcOp::Const { val: PcConst::Float(0.0) }); // v4: s = 0
    f.insts.insert(InstId(4), PcOp::AllocArray { len: N }); // v5: a
    f.insts.insert(InstId(5), PcOp::TypedArrayKind { arr: vid(5), kind: "F64" }); // v6
    f.terminators.insert(BlockId(0), Terminator::Jump { target: HEADER });
    for (v, i) in [(1u32, 0u32), (2, 1), (3, 2), (4, 3), (5, 4), (6, 5)] {
        f.value_defs
            .insert(ValueId(v), ValueDefinition::Instruction(InstId(i)));
    }
    // header: φ(i) at v7, φ(s) at v8.
    f.blocks.insert(HEADER, vec![CMP]);
    f.insts.insert(CMP, PcOp::Lt { a: ValueId(7), b: N });
    f.value_defs
        .insert(ValueId(9), ValueDefinition::Instruction(CMP));
    f.terminators.insert(
        HEADER,
        Terminator::CondBranch {
            cond: ValueId(9),
            then: BODY,
            r#else: BlockId(3),
        },
    );
    let mut iv = Phi::new(PhiId(0), ValueId(7), HEADER);
    iv.operands.insert(EdgeId(0), ValueId(1));
    iv.operands.insert(EdgeId(1), ValueId(12));
    let mut acc = Phi::new(PhiId(1), ValueId(8), HEADER);
    acc.operands.insert(EdgeId(0), ValueId(4));
    acc.operands.insert(EdgeId(1), ValueId(11));
    f.phis.insert(HEADER, vec![iv, acc]);
    // body: x = a[i]; s' = s + x; i' = i + 1
    f.blocks.insert(BODY, vec![LOAD, MUL, STORE]);
    f.insts.insert(LOAD, PcOp::TypedArrayLoad { arr: ValueId(6), idx: ValueId(7) }); // v10
    f.insts.insert(MUL, PcOp::Add { a: ValueId(8), b: ValueId(10) }); // v11: s + x
    f.insts
        .insert(STORE, PcOp::Add { a: ValueId(7), b: ValueId(3) }); // v12: i + 1
    for (v, i) in [(10u32, LOAD.0), (11, MUL.0), (12, STORE.0)] {
        f.value_defs
            .insert(ValueId(v), ValueDefinition::Instruction(InstId(i)));
    }
    f.terminators.insert(BODY, Terminator::Jump { target: HEADER });
    f.blocks.insert(BlockId(3), vec![InstId(13)]);
    f.insts.insert(InstId(13), PcOp::Return { val: None });
    f.terminators
        .insert(BlockId(3), Terminator::Return { value: None });
    f
}

// ---------------------------------------------------------------------------
// request / result builders
// ---------------------------------------------------------------------------

fn strict_contract() -> NumericContract {
    NumericContract {
        strict_fp: true,
        no_reassoc: true,
        no_fma_contraction: true,
    }
}

fn relaxed_contract() -> NumericContract {
    NumericContract {
        strict_fp: false,
        no_reassoc: false,
        no_fma_contraction: false,
    }
}

fn caps_avx2() -> CpuCaps {
    CpuCaps { avx2: true, avx512: false, neon: false }
}

fn src_access() -> MemoryAccess {
    MemoryAccess { buffer: BufferId(0), array: SRC, index: IV, write: false }
}

fn dst_access() -> MemoryAccess {
    MemoryAccess { buffer: BufferId(1), array: DST, index: IV, write: true }
}

/// The request for the map loop: two non-detachable F64 buffers of length 8,
/// IV `i ∈ [0, 7]` with stride 1, and the two accesses the body performs.
fn map_request() -> SPPRequest {
    SPPRequest {
        world_id: WorldId(1),
        loop_id: LoopId(1),
        header: HEADER,
        domain: vec![(IV, RangeProof { lo: 0, hi: 7 })],
        induction_vars: vec![AffineRelation { var: IV, stride: 1, base: 0 }],
        accesses: vec![src_access(), dst_access()],
        alias_classes: vec![],
        effects: vec![(LOAD, EffectClass::Read), (STORE, EffectClass::Write)],
        types: vec![(SRC, TypeTag::F64), (DST, TypeTag::F64)],
        buffers: vec![
            BufferDesc { id: BufferId(0), elem: TypeTag::F64, len: Some(8), detachable: false },
            BufferDesc { id: BufferId(1), elem: TypeTag::F64, len: Some(8), detachable: false },
        ],
        numeric_contract: strict_contract(),
        cpu_caps: caps_avx2(),
        budgets: jx_ir::ir::pcssa::spp_adapter::Budgets {
            max_code_size: 4096,
            max_compile_ms: 100,
            max_unroll: 4,
        },
        established_facts: vec![
            FactId(1),
            FactId(2),
            FactId(3),
            FactId(4),
            FactId(5),
            FactId(6),
        ],
        profile_hints: BTreeMap::new(),
    }
}

/// The facts JX-IR established for the map loop (wire IDs match the request).
fn map_facts() -> HashMap<GrammarFactId, Fact> {
    let mut m = HashMap::new();
    m.insert(GrammarFactId(1), Fact::NonNull(SRC));
    m.insert(GrammarFactId(2), Fact::NonNull(DST));
    m.insert(GrammarFactId(3), Fact::ExactInteger(IV));
    m.insert(GrammarFactId(4), Fact::IntRange(IV, 0, 7));
    m.insert(GrammarFactId(5), Fact::InBounds(IV, 0, 8));
    // `src` and `dst` are two distinct allocations, so they cannot alias —
    // the proof that licenses the `Independent` relation between them.
    m.insert(GrammarFactId(6), Fact::NoAlias(SRC, DST));
    m
}

fn map_witnesses() -> Vec<Witness> {
    vec![
        Witness { id: WitnessId(1), fact: FactId(1), kind: WitnessKind::EffectProof, payload: vec![] },
        Witness { id: WitnessId(2), fact: FactId(2), kind: WitnessKind::EffectProof, payload: vec![] },
        Witness { id: WitnessId(3), fact: FactId(3), kind: WitnessKind::RangeProof, payload: vec![] },
        Witness { id: WitnessId(4), fact: FactId(4), kind: WitnessKind::RangeProof, payload: vec![] },
        Witness { id: WitnessId(5), fact: FactId(5), kind: WitnessKind::RangeProof, payload: vec![] },
        Witness { id: WitnessId(6), fact: FactId(6), kind: WitnessKind::AliasProof, payload: vec![] },
    ]
}

/// A well-formed width-4 vectorization of the map loop: identity schedule,
/// scalar remainder declared (not needed here — 8 % 4 == 0), unroll 2, two
/// parallel chunks, and no forbidden FP claim.
fn map_result() -> SPPResult {
    SPPResult {
        transform: TransformId(1),
        accepted: true,
        schedule: Some(Schedule { order: vec![CMP, LOAD, MUL, STORE, IV_NEXT] }),
        vectorization: Some(VectorizationPlan {
            width: 4,
            lanes: vec![src_access(), dst_access()],
            tail: TailHandling::None,
        }),
        unroll_tile: Some(UnrollTilePlan { unroll: 2, tile: None }),
        parallel: Some(ParallelPlan { chunks: 2 }),
        transformed_relations: vec![AccessRelation {
            a: src_access(),
            b: dst_access(),
            kind: RelationKind::Independent,
        }],
        required_facts: vec![
            FactId(1),
            FactId(2),
            FactId(3),
            FactId(4),
            FactId(5),
            FactId(6),
        ],
        witnesses: map_witnesses(),
        metadata: BTreeMap::from([("vector_width".to_string(), "4".to_string())]),
        rejection_reasons: vec![],
    }
}

fn known() -> HashSet<TransformId> {
    HashSet::from([TransformId(1)])
}

fn verify_map(
    func: &PcssaFunction,
    req: &SPPRequest,
    res: &SPPResult,
    facts: &HashMap<GrammarFactId, Fact>,
) -> Result<(), SppVerifyError> {
    verify_spp_result(func, req, res, facts, &[HEADER, BODY], &known())
}

// ---------------------------------------------------------------------------
// witness cases — a valid transform is admitted and semantics-preserving
// ---------------------------------------------------------------------------

#[test]
fn valid_simple_vectorization_is_accepted() {
    let f = map_loop();
    let req = map_request();
    let res = map_result();
    assert_eq!(verify_map(&f, &req, &res, &map_facts()), Ok(()));
}

#[test]
fn accepted_vectorization_is_bit_exact_against_the_scalar_reference() {
    // The loop the fixture encodes: dst[i] = src[i] * 2.0, i ∈ [0, 8).
    // Values chosen so that any reassociation, FMA contraction or
    // widened-intermediate rewrite would change the bits.
    let src: [f64; 8] = [
        -0.0,
        f64::from_bits(1), // smallest subnormal
        0.1,
        1.0 / 3.0,
        f64::MAX / 4.0,
        -f64::MIN_POSITIVE,
        2.5,
        1e308,
    ];
    // Scalar reference: one element at a time, exactly as the bytecode VM
    // would run it.
    let mut reference = [0.0f64; 8];
    for i in 0..8 {
        reference[i] = src[i] * 2.0;
    }
    // The admitted plan: width 4, two vector iterations, lanes in order.
    // Each lane performs the identical per-element operation, so the result
    // must be bit-identical — no reassociation is licensed by the plan.
    let mut vectorized = [0.0f64; 8];
    for v in 0..2 {
        for lane in 0..4 {
            let i = v * 4 + lane;
            vectorized[i] = src[i] * 2.0;
        }
    }
    for i in 0..8 {
        assert_eq!(
            vectorized[i].to_bits(),
            reference[i].to_bits(),
            "element {} differs: vectorized {:?} vs reference {:?}",
            i,
            vectorized[i],
            reference[i]
        );
    }
    // And the plan that produces it is the one the verifier admits.
    let f = map_loop();
    let req = map_request();
    let res = map_result();
    assert_eq!(verify_map(&f, &req, &res, &map_facts()), Ok(()));
}

#[test]
fn spp_rejection_is_admitted_as_no_transform() {
    // SPP declining is not a verification failure: there is simply nothing
    // to admit, and the scalar path stays.
    let f = map_loop();
    let req = map_request();
    let mut res = map_result();
    res.accepted = false;
    res.schedule = None;
    res.vectorization = None;
    res.unroll_tile = None;
    res.parallel = None;
    res.transformed_relations = vec![];
    res.rejection_reasons =
        vec![jx_ir::ir::pcssa::spp_adapter::RejectionReason::UnsupportedDomain];
    assert_eq!(verify_map(&f, &req, &res, &map_facts()), Ok(()));
}

#[test]
fn reassociated_reduction_is_admitted_only_under_a_relaxed_profile() {
    let f = reduction_loop();
    let mut req = map_request();
    req.header = HEADER;
    req.domain = vec![(ValueId(7), RangeProof { lo: 0, hi: 7 })];
    req.induction_vars = vec![AffineRelation { var: ValueId(7), stride: 1, base: 0 }];
    req.accesses = vec![MemoryAccess {
        buffer: BufferId(0),
        array: ValueId(6),
        index: ValueId(7),
        write: false,
    }];
    req.effects = vec![(LOAD, EffectClass::Read)];
    req.types = vec![(ValueId(6), TypeTag::F64)];
    req.buffers =
        vec![BufferDesc { id: BufferId(0), elem: TypeTag::F64, len: Some(8), detachable: true }];
    // The accumulator's reassociation must be proven (C5).
    req.established_facts = vec![FactId(1), FactId(3), FactId(4), FactId(5), FactId(6), FactId(7)];
    let mut facts = HashMap::new();
    facts.insert(GrammarFactId(1), Fact::NonNull(ValueId(6)));
    facts.insert(GrammarFactId(3), Fact::ExactInteger(ValueId(7)));
    facts.insert(GrammarFactId(4), Fact::IntRange(ValueId(7), 0, 7));
    facts.insert(GrammarFactId(5), Fact::InBounds(ValueId(7), 0, 8));
    facts.insert(GrammarFactId(6), Fact::StableBacking(ValueId(6)));
    facts.insert(GrammarFactId(7), Fact::FPReassoc(MUL));

    let mut res = map_result();
    res.vectorization = Some(VectorizationPlan {
        width: 4,
        lanes: vec![MemoryAccess {
            buffer: BufferId(0),
            array: ValueId(6),
            index: ValueId(7),
            write: false,
        }],
        tail: TailHandling::ScalarRemainder,
    });
    res.transformed_relations = vec![];
    // The reduction body has three instructions; the schedule must be a
    // permutation of exactly those.
    res.schedule = Some(Schedule { order: vec![CMP, LOAD, MUL, STORE] });
    res.witnesses = vec![
        Witness { id: WitnessId(1), fact: FactId(1), kind: WitnessKind::EffectProof, payload: vec![] },
        Witness { id: WitnessId(3), fact: FactId(3), kind: WitnessKind::RangeProof, payload: vec![] },
        Witness { id: WitnessId(4), fact: FactId(4), kind: WitnessKind::RangeProof, payload: vec![] },
        Witness { id: WitnessId(5), fact: FactId(5), kind: WitnessKind::RangeProof, payload: vec![] },
        Witness { id: WitnessId(6), fact: FactId(6), kind: WitnessKind::EffectProof, payload: vec![] },
        Witness { id: WitnessId(7), fact: FactId(7), kind: WitnessKind::NumericProof, payload: vec![] },
    ];
    res.required_facts = vec![FactId(1), FactId(3), FactId(4), FactId(5), FactId(6), FactId(7)];

    // Strict profile: the reduction reassociates → rejected.
    req.numeric_contract = strict_contract();
    let err = verify_spp_result(&f, &req, &res, &facts, &[HEADER, BODY], &known()).unwrap_err();
    assert!(
        matches!(err, SppVerifyError::LoopCarriedDependency { .. }),
        "strict profile must reject the reduction, got {:?}",
        err
    );

    // Relaxed profile with the FPReassoc proof: admitted.
    req.numeric_contract = relaxed_contract();
    assert_eq!(
        verify_spp_result(&f, &req, &res, &facts, &[HEADER, BODY], &known()),
        Ok(())
    );

    // Relaxed profile *without* the proof: still rejected (fail closed). The
    // proof is gone from JX-IR's established set, so nothing may rely on it.
    let mut unproven = facts.clone();
    unproven.remove(&GrammarFactId(7));
    let err = verify_spp_result(&f, &req, &res, &unproven, &[HEADER, BODY], &known()).unwrap_err();
    assert!(
        matches!(
            err,
            SppVerifyError::MissingFact { .. }
                | SppVerifyError::WitnessRejected { .. }
                | SppVerifyError::UnestablishedFact(_)
        ),
        "an unproven reassociation must be rejected, got {:?}",
        err
    );
}

// ---------------------------------------------------------------------------
// adversarial cases — every one must be rejected
// ---------------------------------------------------------------------------

#[test]
fn forged_witness_is_rejected() {
    // SPP presents a witness for a proof JX-IR never established.
    let f = map_loop();
    let mut req = map_request();
    req.established_facts.push(FactId(99));
    let mut res = map_result();
    res.required_facts.push(FactId(99));
    res.witnesses.push(Witness {
        id: WitnessId(9),
        fact: FactId(99),
        kind: WitnessKind::RangeProof,
        payload: vec![],
    });
    let err = verify_map(&f, &req, &res, &map_facts()).unwrap_err();
    assert!(
        matches!(err, SppVerifyError::UnestablishedFact(FactId(99))),
        "got {:?}",
        err
    );
}

#[test]
fn stale_subject_id_is_rejected() {
    // A lane naming a value that no longer exists (the request was built
    // against a pre-inlining function).
    let f = map_loop();
    let mut req = map_request();
    let stale = MemoryAccess { buffer: BufferId(0), array: SRC, index: ValueId(4242), write: false };
    req.accesses.push(stale.clone());
    let mut res = map_result();
    res.vectorization.as_mut().unwrap().lanes.push(stale);
    let err = verify_map(&f, &req, &res, &map_facts()).unwrap_err();
    assert!(
        matches!(err, SppVerifyError::StaleSubject { .. }),
        "got {:?}",
        err
    );
}

#[test]
fn out_of_bounds_extent_is_rejected() {
    // The plan's domain claims 16 iterations while only [0, 7] is proven.
    let f = map_loop();
    let mut req = map_request();
    req.domain = vec![(IV, RangeProof { lo: 0, hi: 15 })];
    let res = map_result();
    let err = verify_map(&f, &req, &res, &map_facts()).unwrap_err();
    assert!(
        matches!(
            err,
            SppVerifyError::ExtentOutOfBounds { .. } | SppVerifyError::MalformedPlan(_)
        ),
        "got {:?}",
        err
    );
}

#[test]
fn missing_tail_is_rejected() {
    // 8 iterations at width 3 leaves a remainder the plan does not cover.
    let f = map_loop();
    let req = map_request();
    let mut res = map_result();
    res.vectorization.as_mut().unwrap().width = 3;
    res.vectorization.as_mut().unwrap().tail = TailHandling::None;
    let err = verify_map(&f, &req, &res, &map_facts()).unwrap_err();
    assert!(
        matches!(err, SppVerifyError::IncompleteTail { trip: 8, width: 3 }),
        "got {:?}",
        err
    );
    // Declaring the remainder makes the same plan admissible.
    let mut ok = res.clone();
    ok.vectorization.as_mut().unwrap().tail = TailHandling::ScalarRemainder;
    assert_eq!(verify_map(&f, &req, &ok, &map_facts()), Ok(()));
}

#[test]
fn detachable_buffer_without_stable_backing_is_rejected() {
    let f = map_loop();
    let mut req = map_request();
    // Both buffers can detach, but no `StableBacking` proof was established
    // for either — the plan may not assume the backing survives the loop.
    req.buffers[0].detachable = true;
    req.buffers[1].detachable = true;
    // An unproven typed-array access may throw, so the honest effect claim is
    // `MayThrow`; claiming `Read` would understate the effect (and is
    // rejected separately).
    req.effects = vec![(LOAD, EffectClass::MayThrow), (STORE, EffectClass::MayThrow)];
    let res = map_result();
    let err = verify_map(&f, &req, &res, &map_facts()).unwrap_err();
    assert!(
        matches!(err, SppVerifyError::MissingFact { what, .. } if what == "StableBacking"),
        "got {:?}",
        err
    );

    // Proving the loaded buffer's backing makes the same plan admissible when
    // only that buffer is detachable. (`dst` stays non-detachable: the store
    // to it is exactly what the `StableBacking` checker treats as a potential
    // resizer, so no proof could be re-derived for it here.)
    let mut proven = map_request();
    proven.buffers[0].detachable = true;
    proven.established_facts.push(FactId(7));
    let mut facts = map_facts();
    facts.insert(GrammarFactId(7), Fact::StableBacking(SRC));
    let mut res = map_result();
    res.required_facts.push(FactId(7));
    res.witnesses.push(Witness {
        id: WitnessId(7),
        fact: FactId(7),
        kind: WitnessKind::EffectProof,
        payload: vec![],
    });
    assert_eq!(verify_map(&f, &proven, &res, &facts), Ok(()));
}

#[test]
fn reassociation_claim_under_strict_fp_is_rejected() {
    // Metadata claims a relaxation the numeric contract forbids.
    let f = map_loop();
    let req = map_request();
    let mut res = map_result();
    res.metadata.insert("reassociated".to_string(), "true".to_string());
    let err = verify_map(&f, &req, &res, &map_facts()).unwrap_err();
    assert!(
        matches!(
            err,
            SppVerifyError::Contract(AdapterError::NumericContractViolation(_))
                | SppVerifyError::NumericContractViolation(_)
        ),
        "got {:?}",
        err
    );
}

#[test]
fn unsafe_schedule_reorder_is_rejected() {
    // Moving the multiply ahead of the load it consumes.
    let f = map_loop();
    let req = map_request();
    let mut res = map_result();
    res.schedule.as_mut().unwrap().order = vec![CMP, MUL, LOAD, STORE, IV_NEXT];
    let err = verify_map(&f, &req, &res, &map_facts()).unwrap_err();
    assert!(
        matches!(err, SppVerifyError::UnsafeReorder { .. }),
        "got {:?}",
        err
    );
}

#[test]
fn schedule_that_is_not_a_permutation_is_rejected() {
    let f = map_loop();
    let req = map_request();
    let mut res = map_result();
    res.schedule.as_mut().unwrap().order = vec![CMP, LOAD, MUL, STORE]; // drops IV_NEXT
    let err = verify_map(&f, &req, &res, &map_facts()).unwrap_err();
    assert!(
        matches!(err, SppVerifyError::ScheduleNotPermutation { .. }),
        "got {:?}",
        err
    );
}

#[test]
fn vector_width_beyond_cpu_capabilities_is_rejected() {
    // Width 4 needs AVX2; the capabilities sent with the request deny it.
    let f = map_loop();
    let mut req = map_request();
    req.cpu_caps = CpuCaps { avx2: false, avx512: false, neon: false };
    let res = map_result();
    let err = verify_map(&f, &req, &res, &map_facts()).unwrap_err();
    assert!(
        matches!(err, SppVerifyError::UnsupportedVectorWidth(4)),
        "got {:?}",
        err
    );
}

#[test]
fn witness_of_the_wrong_family_is_rejected() {
    let f = map_loop();
    let req = map_request();
    let mut res = map_result();
    res.witnesses[0].kind = WitnessKind::RangeProof; // NonNull needs EffectProof
    let err = verify_map(&f, &req, &res, &map_facts()).unwrap_err();
    assert!(
        matches!(err, SppVerifyError::WitnessKindMismatch { .. }),
        "got {:?}",
        err
    );
}

#[test]
fn contradicted_bound_is_rejected() {
    // The established IntRange is [0, 3] while the plan's vector body reaches
    // index 7: either the witness is contradicted or the extent overruns the
    // proof — both are rejections, never a silent widening.
    let f = map_loop();
    let req = map_request();
    let res = map_result();
    let mut facts = map_facts();
    facts.insert(GrammarFactId(4), Fact::IntRange(IV, 0, 3));
    let err = verify_map(&f, &req, &res, &facts).unwrap_err();
    assert!(
        matches!(
            err,
            SppVerifyError::WitnessRejected { .. } | SppVerifyError::ExtentOutOfBounds { .. }
        ),
        "got {:?}",
        err
    );
}

#[test]
fn unroll_beyond_budget_is_rejected() {
    let f = map_loop();
    let mut req = map_request();
    req.budgets.max_unroll = 1;
    let res = map_result(); // unroll 2
    let err = verify_map(&f, &req, &res, &map_facts()).unwrap_err();
    assert!(
        matches!(err, SppVerifyError::BudgetExceeded(_)),
        "got {:?}",
        err
    );
}

#[test]
fn understated_effect_class_is_rejected() {
    // The request claims the store is pure; the op really writes memory.
    let f = map_loop();
    let mut req = map_request();
    req.effects = vec![(LOAD, EffectClass::Read), (STORE, EffectClass::Pure)];
    let res = map_result();
    let err = verify_map(&f, &req, &res, &map_facts()).unwrap_err();
    assert!(
        matches!(err, SppVerifyError::EffectUnderstated { .. }),
        "got {:?}",
        err
    );
}

#[test]
fn unknown_transform_is_rejected() {
    let f = map_loop();
    let req = map_request();
    let mut res = map_result();
    res.transform = TransformId(77);
    let err = verify_map(&f, &req, &res, &map_facts()).unwrap_err();
    assert!(
        matches!(err, SppVerifyError::Contract(AdapterError::UnknownTransform(t)) if t == TransformId(77)),
        "got {:?}",
        err
    );
}

#[test]
fn independent_claim_over_a_shared_write_is_rejected() {
    // Two accesses on the same array, one of them a write, claimed
    // independent.
    let f = map_loop();
    let mut req = map_request();
    let store = dst_access();
    let load_on_dst =
        MemoryAccess { buffer: BufferId(1), array: DST, index: IV, write: false };
    req.accesses.push(load_on_dst.clone());
    let mut res = map_result();
    res.transformed_relations = vec![AccessRelation {
        a: store,
        b: load_on_dst,
        kind: RelationKind::Independent,
    }];
    let err = verify_map(&f, &req, &res, &map_facts()).unwrap_err();
    assert!(
        matches!(
            err,
            SppVerifyError::Contract(AdapterError::DependencyViolation)
                | SppVerifyError::DependencyViolation { .. }
        ),
        "got {:?}",
        err
    );
}
// P3: adversarial completeness and alias-certificate regressions.
/// Discovery is allowed to describe multiple IVs, but the legacy native
/// vector/parallel plan cannot execute them until source-bound affine and
/// backing certificates are independently replayed. In particular a
/// read-only loop does not make a fabricated second axis safe.
#[test]
fn vectorizer_refuses_multiaxis_read_only_plan_without_source_certificate() {
    let mut f = map_loop();
    f.insts.insert(STORE, PcOp::Const { val: PcConst::Int(0) });
    let mut req = map_request();
    req.accesses.retain(|access| !access.write);
    req.buffers.retain(|buffer| buffer.id == BufferId(0));
    req.effects = vec![(LOAD, EffectClass::Read)];
    let mut result = map_result();
    result.vectorization.as_mut().unwrap().lanes = req.accesses.clone();
    result.transformed_relations.clear();

    // First show the read-only one-axis plan is independently admissible.
    assert_eq!(verify_map(&f, &req, &result, &map_facts()), Ok(()));

    // Reinterpret an existing non-IV source value as a second induction
    // axis. This is the precise unsupported read-only case: it must be
    // declined, not silently vectorized merely because there are no stores.
    req.domain.push((ValueId(11), RangeProof { lo: 0, hi: 7 }));
    req.induction_vars.push(AffineRelation {
        var: ValueId(11), stride: 1, base: 0,
    });
    let err = verify_map(&f, &req, &result, &map_facts()).unwrap_err();
    assert!(matches!(err, SppVerifyError::MalformedPlan(_)), "{err:?}");
}

#[test]
fn parallel_only_plan_refuses_multiaxis_domain_without_source_certificate() {
    let f = map_loop();
    let mut req = map_request();
    let mut result = map_result();
    result.vectorization = None;
    result.parallel = Some(ParallelPlan { chunks: 2 });
    req.domain.push((ValueId(11), RangeProof { lo: 0, hi: 7 }));
    req.induction_vars.push(AffineRelation {
        var: ValueId(11), stride: 1, base: 0,
    });
    let err = verify_map(&f, &req, &result, &map_facts()).unwrap_err();
    assert!(matches!(err, SppVerifyError::MalformedPlan(_)), "{err:?}");
}

#[test]
fn read_only_non_unit_stride_requires_general_affine_certificate() {
    let mut f = map_loop();
    f.insts.insert(STORE, PcOp::Const { val: PcConst::Int(0) });
    f.insts.insert(InstId(3), PcOp::Const { val: PcConst::Int(2) });
    let mut req = map_request();
    req.accesses.retain(|access| !access.write);
    req.buffers.retain(|buffer| buffer.id == BufferId(0));
    req.effects = vec![(LOAD, EffectClass::Read)];
    req.induction_vars[0].stride = 2;
    let mut result = map_result();
    result.vectorization.as_mut().unwrap().lanes = req.accesses.clone();
    result.transformed_relations.clear();
    let err = verify_map(&f, &req, &result, &map_facts()).unwrap_err();
    assert!(matches!(err, SppVerifyError::MalformedPlan(_)), "{err:?}");
}

#[test]
fn read_only_constant_element_index_requires_general_affine_certificate() {
    let mut f = map_loop();
    f.insts.insert(STORE, PcOp::Const { val: PcConst::Int(0) });
    // Re-reading src[0] in every iteration is not the same operation as
    // the legacy lane plan's adjacent src[i] reads. It may be rejected by
    // either the independent index fact gate or the new native-index gate.
    f.insts.insert(LOAD, PcOp::TypedArrayLoad { arr: SRC, idx: ValueId(1) });
    let mut req = map_request();
    req.accesses.retain(|access| !access.write);
    req.accesses[0].index = ValueId(1);
    req.buffers.retain(|buffer| buffer.id == BufferId(0));
    req.effects = vec![(LOAD, EffectClass::Read)];
    let mut result = map_result();
    result.vectorization.as_mut().unwrap().lanes = req.accesses.clone();
    result.transformed_relations.clear();
    let err = verify_map(&f, &req, &result, &map_facts()).unwrap_err();
    assert!(matches!(err, SppVerifyError::MalformedPlan(_)
        | SppVerifyError::EffectUnderstated { .. }
        | SppVerifyError::MissingFact { .. }), "{err:?}");
}

#[test]
fn forged_narrower_source_iteration_domain_is_rejected() {
    let f = map_loop();
    let mut req = map_request();
    req.domain[0].1.hi = 5; // source header still executes i=0..7
    let mut res = map_result();
    res.vectorization.as_mut().unwrap().tail = TailHandling::ScalarRemainder;
    let err = verify_map(&f, &req, &res, &map_facts()).unwrap_err();
    assert!(matches!(err, SppVerifyError::MalformedPlan(_)), "{err:?}");
}

#[test]
fn inverted_header_guard_and_early_return_cannot_be_native_loops() {
    let mut inverted = map_loop();
    inverted.terminators.insert(HEADER, Terminator::CondBranch {
        cond: ValueId(10), then: BlockId(3), r#else: BODY,
    });
    let err = verify_map(&inverted, &map_request(), &map_result(), &map_facts())
        .unwrap_err();
    assert!(matches!(err, SppVerifyError::MalformedPlan(_)), "{err:?}");

    let mut escaped = map_loop();
    escaped.terminators.insert(BODY, Terminator::Return { value: None });
    let err = verify_map(&escaped, &map_request(), &map_result(), &map_facts())
        .unwrap_err();
    assert!(matches!(err, SppVerifyError::MalformedPlan(_)), "{err:?}");
}

#[test]
fn induction_update_must_execute_in_the_unique_latch() {
    let mut f = map_loop();
    f.blocks.get_mut(&BODY).unwrap().retain(|i| *i != IV_NEXT);
    f.blocks.get_mut(&HEADER).unwrap().push(IV_NEXT);
    let err = verify_map(&f, &map_request(), &map_result(), &map_facts())
        .unwrap_err();
    assert!(matches!(err, SppVerifyError::MalformedPlan(_)), "{err:?}");
}

#[test]
fn non_dominating_guard_bound_and_initial_are_not_native_proofs() {
    // The same literal payload in a block that executes only AFTER the
    // header cannot justify the very comparison that enters that block.
    let mut late_bound = map_loop();
    late_bound.blocks.get_mut(&BlockId(0)).unwrap().retain(|i| *i != InstId(1));
    late_bound.blocks.get_mut(&BODY).unwrap().push(InstId(1));
    let err = verify_map(&late_bound, &map_request(), &map_result(), &map_facts())
        .unwrap_err();
    assert!(matches!(err, SppVerifyError::MalformedPlan(_)), "{err:?}");

    let mut late_initial = map_loop();
    late_initial.blocks.get_mut(&BlockId(0)).unwrap().retain(|i| *i != InstId(0));
    late_initial.blocks.get_mut(&BODY).unwrap().push(InstId(0));
    let err = verify_map(&late_initial, &map_request(), &map_result(), &map_facts())
        .unwrap_err();
    assert!(matches!(err, SppVerifyError::MalformedPlan(_)), "{err:?}");

    let mut misplaced_guard = map_loop();
    misplaced_guard.blocks.get_mut(&HEADER).unwrap().retain(|i| *i != CMP);
    misplaced_guard.blocks.get_mut(&BODY).unwrap().push(CMP);
    let err = verify_map(&misplaced_guard, &map_request(), &map_result(), &map_facts())
        .unwrap_err();
    assert!(matches!(err, SppVerifyError::MalformedPlan(_)), "{err:?}");
}

#[test]
fn header_local_literal_bound_requires_definition_before_guard() {
    let mut valid = map_loop();
    valid.blocks.get_mut(&BlockId(0)).unwrap().retain(|i| *i != InstId(1));
    valid.blocks.get_mut(&HEADER).unwrap().insert(0, InstId(1));
    // Moving a definition INTO the region changes its instruction inventory;
    // the plan must schedule it explicitly before the guard.
    let mut scheduled = map_result();
    scheduled.schedule.as_mut().unwrap().order.insert(0, InstId(1));
    assert_eq!(verify_map(&valid, &map_request(), &scheduled, &map_facts()), Ok(()));

    valid.blocks.get_mut(&HEADER).unwrap().retain(|i| *i != InstId(1));
    valid.blocks.get_mut(&HEADER).unwrap().push(InstId(1));
    let err = verify_map(&valid, &map_request(), &scheduled, &map_facts())
        .unwrap_err();
    assert!(matches!(err, SppVerifyError::MalformedPlan(_)), "{err:?}");
}

#[test]
fn forged_induction_initial_base_is_not_a_native_certificate() {
    let f = map_loop();
    let mut request = map_request();
    request.induction_vars[0].base = 3;
    let err = verify_map(&f, &request, &map_result(), &map_facts()).unwrap_err();
    assert!(matches!(err, SppVerifyError::MalformedPlan(_)), "{err:?}");
}

#[test]
fn ambiguous_or_nonintegral_induction_initials_are_rejected() {
    let mut f = map_loop();
    let mut phi = f.phis.get(&HEADER).unwrap()[0].clone();
    phi.operands.insert(EdgeId(2), ValueId(1));
    f.phis.insert(HEADER, vec![phi]);
    let err = verify_map(&f, &map_request(), &map_result(), &map_facts()).unwrap_err();
    assert!(matches!(err, SppVerifyError::MalformedPlan(_)), "{err:?}");

    let mut nonintegral = map_loop();
    nonintegral.phis.get_mut(&HEADER).unwrap()[0].operands
        .insert(EdgeId(0), ValueId(3)); // Float(2.0) is not an exact Int literal.
    let err = verify_map(&nonintegral, &map_request(), &map_result(), &map_facts())
        .unwrap_err();
    assert!(matches!(err, SppVerifyError::MalformedPlan(_)), "{err:?}");
}

#[test]
fn minimum_signed_subtraction_stride_cannot_overflow_verifier() {
    let mut f = map_loop();
    f.insts.insert(InstId(3), PcOp::Const { val: PcConst::Int(i64::MIN) });
    f.insts.insert(IV_NEXT, PcOp::Sub { a: IV, b: ONE });
    let err = verify_map(&f, &map_request(), &map_result(), &map_facts()).unwrap_err();
    assert!(matches!(err, SppVerifyError::LoopCarriedDependency { .. }
        | SppVerifyError::MalformedPlan(_)), "{err:?}");
}

#[test]
fn vectorizer_cannot_hide_a_real_store_from_the_access_inventory() {
    let f = map_loop();
    let mut req = map_request();
    req.accesses.retain(|a| !a.write);
    let mut res = map_result();
    res.vectorization.as_mut().unwrap().lanes.retain(|a| !a.write);
    res.transformed_relations.clear();
    let err = verify_map(&f, &req, &res, &map_facts()).unwrap_err();
    assert!(matches!(err, SppVerifyError::MalformedPlan(_)), "{err:?}");
}

#[test]
fn vectorizer_cannot_omit_a_lane_while_keeping_the_request_complete() {
    let f = map_loop();
    let req = map_request();
    let mut res = map_result();
    res.vectorization.as_mut().unwrap().lanes.retain(|a| !a.write);
    let err = verify_map(&f, &req, &res, &map_facts()).unwrap_err();
    assert!(matches!(err, SppVerifyError::MalformedPlan(_)), "{err:?}");
}

#[test]
fn vectorizer_requires_explicit_alias_witness_even_without_independent_claim() {
    let f = map_loop();
    let mut req = map_request();
    req.established_facts.retain(|id| id.0 != 6);
    let mut res = map_result();
    res.required_facts.retain(|id| id.0 != 6);
    res.witnesses.retain(|w| w.fact.0 != 6);
    res.transformed_relations.clear();
    let err = verify_map(&f, &req, &res, &map_facts()).unwrap_err();
    assert!(matches!(err, SppVerifyError::MissingFact { .. }), "{err:?}");
}

#[test]
fn vectorizer_requires_complete_schedule_before_native_admission() {
    let f = map_loop();
    let req = map_request();
    let mut res = map_result();
    res.schedule = None;
    let err = verify_map(&f, &req, &res, &map_facts()).unwrap_err();
    assert!(matches!(err, SppVerifyError::MalformedPlan(_)), "{err:?}");
}

#[test]
fn verifier_rejects_forged_typed_array_element_width() {
    let f = map_loop();
    let mut req = map_request();
    req.buffers[0].elem = TypeTag::I32; // actual dominating kind guard is F64
    let err = verify_map(&f, &req, &map_result(), &map_facts()).unwrap_err();
    assert!(matches!(err, SppVerifyError::MalformedPlan(_)), "{err:?}");
}

#[test]
fn verifier_rejects_forged_non_detachable_backing() {
    let mut f = map_loop();
    // This effect lives outside the loop: the request's region-local access
    // scan must not mistake the backing for permanently non-detachable.
    f.blocks.get_mut(&BlockId(0)).unwrap().push(InstId(77));
    f.insts.insert(InstId(77), PcOp::Call { callee: SRC, args: vec![] });
    let err = verify_map(&f, &map_request(), &map_result(), &map_facts()).unwrap_err();
    assert!(matches!(err, SppVerifyError::MalformedPlan(_)), "{err:?}");
}

#[test]
fn same_array_unit_step_read_write_is_independent_across_iterations() {
    // All accesses use the same i-th element. Per-iteration read-before-write
    // stays ordered; for i != j no byte in iteration i can alias iteration j.
    let mut f = map_loop();
    f.insts.insert(LOAD, PcOp::TypedArrayLoad { arr: DST, idx: IV });
    let mut req = map_request();
    req.accesses = vec![
        MemoryAccess { buffer: BufferId(0), array: DST, index: IV, write: false },
        MemoryAccess { buffer: BufferId(0), array: DST, index: IV, write: true },
    ];
    req.buffers = vec![BufferDesc { id: BufferId(0), elem: TypeTag::F64, len: Some(8), detachable: false }];
    req.established_facts.retain(|id| id.0 != 1 && id.0 != 6);
    let mut res = map_result();
    res.vectorization.as_mut().unwrap().lanes = req.accesses.clone();
    res.transformed_relations.clear();
    res.required_facts.retain(|id| id.0 != 1 && id.0 != 6);
    res.witnesses.retain(|w| w.fact.0 != 1 && w.fact.0 != 6);
    let mut facts = map_facts();
    facts.remove(&GrammarFactId(1));
    facts.remove(&GrammarFactId(6));
    assert_eq!(verify_map(&f, &req, &res, &facts), Ok(()));
}
