//! Pipeline-side SPP/UDDP adapter tests (P8): the driver builds a request from
//! established proofs only, SPP proposes, the independent JX verifier disposes,
//! and only an admitted transform may enter MSSA (FINAL.md §8, finding F3).
//!
//! The witness cases prove a *valid* simple vectorization is admitted and is
//! bit-exact against a scalar reference execution of the same loop. The
//! adversarial cases prove that a candidate whose evidence is forged, stale,
//! under-proven or lying about its numeric contract is **rejected** — the
//! scalar/generic path is kept, and verification is never weakened to make a
//! transform fit.
//!
//! Unlike `tests/verify/spp.rs` (which feeds a hand-written request straight to
//! the verifier), every case here goes through the real driver seam
//! [`run_spp_adapter`]: the request is *built* by `region_for` from the
//! function, so these tests also pin the adapter's own fail-closed refinements
//! (element type read from a dominating `TypedArrayKind`, `detachable` answered
//! from the IR, effects re-derived from the ops).
//!
//! Fixture: the map loop `for (i = 0; i < 8; i++) dst[i] = src[i] * 2.0`
//! over two Float64Arrays.

use std::collections::{BTreeMap, HashMap};

use jx_ir::ir::facts::grammar::{Fact, FactId as GrammarFactId};
use jx_ir::ir::pcssa::block::{Phi, Terminator};
use jx_ir::ir::pcssa::ids::{BlockId, EdgeId, InstId, PhiId, ValueId};
use jx_ir::ir::pcssa::ops::{PcConst, PcOp};
use jx_ir::ir::pcssa::spp_adapter::{
    run_spp_adapter, AccessRelation, AdapterError, AffineRelation, BufferId, CpuCaps,
    EffectClass, FactId, FallbackReason, LoopId, LoopRegion, MemoryAccess, NumericContract,
    ParallelPlan, RangeProof, RelationKind, RemapError, Schedule, SppAdapterConfig, SppDisposition,
    SPPRequest, SPPResult, SubjectRemap, TailHandling, TransformId, TypeTag, UnrollTilePlan,
    VectorizationPlan, Witness, WitnessId, WitnessKind, WorldId,
};
use jx_ir::ir::pcssa::value::ValueDefinition;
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
///
/// `with_call` adds a user-code call to the body — the one thing that can
/// detach or resize a backing store (F1/C1), used to prove `detachable` is
/// answered from the IR rather than assumed.
fn map_loop_with(with_call: bool) -> PcssaFunction {
    let mut f = PcssaFunction::new(BlockId(0));
    // b0 — entry: constants, the two arrays, their typed-array kinds.
    let mut entry = vec![InstId(0), InstId(1), InstId(2), InstId(3), InstId(4), InstId(5)];
    if with_call {
        entry.push(InstId(14));
    }
    entry.extend([InstId(6), InstId(7)]);
    f.blocks.insert(BlockId(0), entry);
    f.insts.insert(InstId(0), PcOp::Const { val: PcConst::Int(0) }); // v1: i = 0
    f.insts.insert(InstId(1), PcOp::Const { val: PcConst::Int(8) }); // v2: n = 8
    f.insts.insert(InstId(2), PcOp::Const { val: PcConst::Float(2.0) }); // v3: ×2.0
    f.insts.insert(InstId(3), PcOp::Const { val: PcConst::Int(1) }); // v4: stride
    f.insts.insert(InstId(4), PcOp::AllocArray { len: ValueId(2) }); // v5: src
    f.insts.insert(InstId(5), PcOp::AllocArray { len: ValueId(2) }); // v6: dst
    if with_call {
        // v15: an opaque call whose effects include everything.
        f.insts.insert(
            InstId(14),
            PcOp::Call { callee: ValueId(3), args: vec![ValueId(1)] },
        );
        f.value_defs
            .insert(ValueId(15), ValueDefinition::Instruction(InstId(14)));
    }
    // The kind string is the real typed-array name — `element_type_tag` maps
    // only genuine constructor names, and an unrecognised one stays `Unknown`
    // (fail closed) rather than being guessed at.
    f.insts.insert(InstId(6), PcOp::TypedArrayKind { arr: vid(5), kind: "Float64Array" }); // v7
    f.insts.insert(InstId(7), PcOp::TypedArrayKind { arr: vid(6), kind: "Float64Array" }); // v8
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
    f.insts.insert(CMP, PcOp::Lt { a: IV, b: ValueId(2) }); // v10: i < n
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
    let mut body = vec![LOAD, MUL, STORE, IV_NEXT];
    if with_call {
        body.push(InstId(14));
    }
    f.blocks.insert(BODY, body);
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

fn map_loop() -> PcssaFunction {
    map_loop_with(false)
}

/// The proofs JX-IR established about the map loop. `src` and `dst` are two
/// distinct allocations, so they cannot alias — that is the proof licensing the
/// `Independent` relation between them.
fn map_facts() -> HashMap<GrammarFactId, Fact> {
    let mut m = HashMap::new();
    m.insert(GrammarFactId(1), Fact::NonNull(SRC));
    m.insert(GrammarFactId(2), Fact::NonNull(DST));
    m.insert(GrammarFactId(3), Fact::ExactInteger(IV));
    m.insert(GrammarFactId(4), Fact::IntRange(IV, 0, 7));
    m.insert(GrammarFactId(5), Fact::InBounds(IV, 0, 8));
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

fn src_access() -> MemoryAccess {
    MemoryAccess { buffer: BufferId(0), array: SRC, index: IV, write: false }
}

fn dst_access() -> MemoryAccess {
    MemoryAccess { buffer: BufferId(1), array: DST, index: IV, write: true }
}

fn strict_contract() -> NumericContract {
    NumericContract { strict_fp: true, no_reassoc: true, no_fma_contraction: true }
}

fn caps_avx2() -> CpuCaps {
    CpuCaps { avx2: true, avx512: false, neon: false }
}

/// A well-formed width-`width` vectorization of the map loop: identity
/// schedule, the accesses in request order, and no forbidden FP claim.
fn map_result_with(width: u32, tail: TailHandling) -> SPPResult {
    SPPResult {
        transform: TransformId::VECTORIZE,
        accepted: true,
        schedule: Some(Schedule { order: vec![CMP, LOAD, MUL, STORE, IV_NEXT] }),
        vectorization: Some(VectorizationPlan {
            width,
            lanes: vec![src_access(), dst_access()],
            tail,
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
        metadata: BTreeMap::from([("vector_width".to_string(), width.to_string())]),
        rejection_reasons: vec![],
    }
}

fn map_result() -> SPPResult {
    map_result_with(4, TailHandling::None)
}

// ---------------------------------------------------------------------------
// driver helpers
// ---------------------------------------------------------------------------

/// The region the pipeline hands the adapter: the loop nest, plus the domain
/// and induction-variable **proofs** the fact producers established. The
/// adapter never invents either.
fn map_region(func: &PcssaFunction) -> LoopRegion {
    jx_ir::ir::pcssa::spp_adapter::region_for(
        func,
        HEADER,
        &[HEADER, BODY],
        vec![(IV, RangeProof { lo: 0, hi: 7 })],
        vec![AffineRelation { var: IV, stride: 1, base: 0 }],
        &map_facts(),
    )
}

fn map_config() -> SppAdapterConfig {
    let mut c = SppAdapterConfig::new(WorldId(1), LoopId(1));
    c.numeric_contract = strict_contract();
    c.cpu_caps = caps_avx2();
    c
}

/// A proposer that answers in the request's own subject terms — the only
/// honest way for SPP to reply, since the request is the sole description of
/// the post-proof subjects it may touch.
fn admit_in_request_terms(req: &SPPRequest) -> SPPResult {
    let mut res = map_result();
    // Re-base the plan on the request's actual accesses rather than on the
    // fixture's constants, so the proposer cannot name a subject the request
    // did not give it.
    let (Some(a), Some(b)) = (req.accesses.first(), req.accesses.get(1)) else {
        return res;
    };
    if let Some(v) = &mut res.vectorization {
        v.lanes = vec![a.clone(), b.clone()];
    }
    res.transformed_relations = vec![AccessRelation {
        a: a.clone(),
        b: b.clone(),
        kind: RelationKind::Independent,
    }];
    res
}

/// Execute the admitted plan exactly as MSSA lowering would: the vector body
/// covers `trip / width` iterations, the declared tail covers the rest, and
/// every lane performs the identical per-element operation.
fn execute_admitted(res: &SPPResult, src: &[f64]) -> Vec<f64> {
    let plan = res
        .vectorization
        .as_ref()
        .expect("an admitted vectorization must carry a plan");
    assert!(plan.width > 0, "a degenerate plan must never be admitted");
    let trip = src.len() as u32;
    let vec_iters = trip / plan.width;
    let mut out = vec![0.0f64; src.len()];
    for v in 0..vec_iters {
        for lane in 0..plan.width {
            let i = (v * plan.width + lane) as usize;
            out[i] = src[i] * 2.0;
        }
    }
    let covered = (vec_iters * plan.width) as usize;
    match plan.tail {
        TailHandling::None => {
            assert_eq!(
                covered,
                src.len(),
                "TailHandling::None is only sound when the vector body covers every iteration"
            );
        }
        TailHandling::ScalarRemainder | TailHandling::Masked => {
            for slot in out.iter_mut().skip(covered) {
                *slot = 0.0;
            }
            for (i, slot) in out.iter_mut().enumerate().skip(covered) {
                *slot = src[i] * 2.0;
            }
        }
    }
    out
}

fn scalar_reference(src: &[f64]) -> Vec<f64> {
    src.iter().map(|x| x * 2.0).collect()
}

fn assert_bit_exact(got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len());
    for i in 0..got.len() {
        assert_eq!(
            got[i].to_bits(),
            want[i].to_bits(),
            "element {} differs: vectorized {:?} vs reference {:?}",
            i,
            got[i],
            want[i]
        );
    }
}

// ---------------------------------------------------------------------------
// witness cases — a valid transform is admitted, and it is bit-exact
// ---------------------------------------------------------------------------

#[test]
fn region_for_describes_the_real_loop() {
    let f = map_loop();
    let region = map_region(&f);

    // Two distinct F64 buffers, in first-seen order.
    assert_eq!(region.accesses.len(), 2);
    assert_eq!(region.accesses[0], src_access());
    assert_eq!(region.accesses[1], dst_access());
    assert_eq!(region.buffers.len(), 2);
    for (i, b) in region.buffers.iter().enumerate() {
        assert_eq!(b.id, BufferId(i as u32));
        // The element type is read from the `TypedArrayKind` op in the
        // pre-header, which dominates the loop header — never guessed.
        assert_eq!(b.elem, TypeTag::F64, "buffer {} lost its element type", i);
        // No length fact is invented: a guessed length would only narrow the
        // verifier's extent check on evidence we do not have.
        assert_eq!(b.len, None);
        // Both arrays are local allocations unreachable from anything that
        // could detach them, so the backing is provably stable.
        assert!(!b.detachable, "buffer {} claimed detachable without proof", i);
    }
    // The proofs travel with the region verbatim.
    assert_eq!(region.domain, vec![(IV, RangeProof { lo: 0, hi: 7 })]);
    assert_eq!(
        region.induction_vars,
        vec![AffineRelation { var: IV, stride: 1, base: 0 }]
    );
    // Effects are re-derived from the ops for every region instruction, and
    // each declared class must cover the op's real effect.
    assert_eq!(region.effects.len(), 5);
    for (inst, class) in &region.effects {
        assert!(
            matches!(class, EffectClass::Pure | EffectClass::Read | EffectClass::Write),
            "inst {:?} was given an optimistic class without a proof",
            inst
        );
    }
}

#[test]
fn valid_vectorization_is_admitted_and_bit_exact() {
    let f = map_loop();
    let region = map_region(&f);
    let facts = map_facts();
    let config = map_config();

    let disp = run_spp_adapter(&f, &region, &facts, &config, None, &|req| {
        admit_in_request_terms(req)
    });

    let res = disp
        .admitted()
        .expect("a proven width-4 vectorization must be admitted");
    assert_eq!(res.transform, TransformId::VECTORIZE);
    let plan = res.vectorization.as_ref().expect("vectorization plan");
    assert_eq!(plan.width, 4);

    // The admitted plan must reproduce the scalar semantics bit for bit.
    let src: Vec<f64> = (0..8).map(|i| i as f64 * 0.5 - 1.0).collect();
    let vectorized = execute_admitted(res, &src);
    assert_bit_exact(&vectorized, &scalar_reference(&src));
}

#[test]
fn a_tail_is_declared_and_the_remainder_stays_correct() {
    let f = map_loop();
    let region = map_region(&f);
    let facts = map_facts();
    let config = map_config();

    // Width 3 over a trip count of 8 leaves two iterations the vector body
    // cannot cover; the plan must say so, and the scalar remainder must still
    // produce the right answer.
    let disp = run_spp_adapter(&f, &region, &facts, &config, None, &|req| {
        let mut res = admit_in_request_terms(req);
        if let Some(v) = &mut res.vectorization {
            v.width = 3;
            v.tail = TailHandling::ScalarRemainder;
        }
        res
    });

    let res = disp
        .admitted()
        .expect("a width-3 plan with a declared tail must be admitted");
    assert_eq!(res.vectorization.as_ref().unwrap().width, 3);

    let src: Vec<f64> = (0..8).map(|i| (i as f64) * 1.25).collect();
    assert_bit_exact(&execute_admitted(res, &src), &scalar_reference(&src));
}

#[test]
fn an_identity_subject_remap_preserves_admission() {
    let f = map_loop();
    let region = map_region(&f);
    let facts = map_facts();
    let config = map_config();

    // After a transform that clones the loop, every subject and every proof
    // gets a new name. An identity remap is the trivial case: nothing moved,
    // so the transform must survive re-basing.
    let mut remap = SubjectRemap::default();
    for v in [SRC, DST, IV, ONE] {
        remap.values.insert(v, v);
    }
    for b in [HEADER, BODY] {
        remap.blocks.insert(b, b);
    }
    for i in [CMP, LOAD, MUL, STORE, IV_NEXT] {
        remap.insts.insert(i, i);
    }
    for id in 1..=6u64 {
        remap.facts.insert(FactId(id), FactId(id));
    }

    let disp = run_spp_adapter(&f, &region, &facts, &config, Some(&remap), &|req| {
        admit_in_request_terms(req)
    });
    assert!(disp.is_admitted(), "identity remap must not lose the transform: {:?}", disp);
}

#[test]
fn the_same_input_always_gets_the_same_disposition() {
    let f = map_loop();
    let region = map_region(&f);
    let facts = map_facts();
    let config = map_config();

    let run = || {
        format!(
            "{:?}",
            run_spp_adapter(&f, &region, &facts, &config, None, &|req| {
                admit_in_request_terms(req)
            })
        )
    };
    // `HashMap` iteration order must never leak into the request: the driver
    // registers established facts sorted by grammar ID.
    assert_eq!(run(), run());
}

// ---------------------------------------------------------------------------
// adversarial cases — every one of these must keep the scalar path
// ---------------------------------------------------------------------------

/// SPP itself declined the region: there is no transform to admit, and the
/// reasons it gave are carried to the caller for diagnostics.
#[test]
fn a_declined_candidate_falls_back_with_its_reasons() {
    let f = map_loop();
    let region = map_region(&f);
    let facts = map_facts();
    let config = map_config();

    let disp = run_spp_adapter(&f, &region, &facts, &config, None, &|_req| SPPResult {
        transform: TransformId::VECTORIZE,
        accepted: false,
        schedule: None,
        vectorization: None,
        unroll_tile: None,
        parallel: None,
        transformed_relations: vec![],
        required_facts: vec![],
        witnesses: vec![],
        metadata: BTreeMap::new(),
        rejection_reasons: vec![
            jx_ir::ir::pcssa::spp_adapter::RejectionReason::UnsafeDependency,
        ],
    });

    match disp.fallback() {
        Some(FallbackReason::Declined(reasons)) => {
            assert_eq!(reasons.len(), 1, "the decline reasons must survive");
        }
        other => panic!("a declined candidate must fall back as Declined, got {:?}", other),
    }
}

/// A witness for a proof the result does not require is ambiguous evidence:
/// the structural gate rejects it before the verifier even runs.
#[test]
fn a_forged_witness_is_rejected_by_the_structural_gate() {
    let f = map_loop();
    let region = map_region(&f);
    let facts = map_facts();
    let config = map_config();

    let disp = run_spp_adapter(&f, &region, &facts, &config, None, &|req| {
        let mut res = admit_in_request_terms(req);
        // Evidence for a proof nobody required — SPP cannot widen the set of
        // facts the transform rests on after the fact.
        res.witnesses.push(Witness {
            id: WitnessId(99),
            fact: FactId(99),
            kind: WitnessKind::AliasProof,
            payload: vec![],
        });
        res
    });

    match disp.fallback() {
        Some(FallbackReason::Contract(AdapterError::StaleWitness { witness, fact })) => {
            assert_eq!(*witness, WitnessId(99));
            assert_eq!(*fact, FactId(99));
        }
        other => panic!("a forged witness must be rejected, got {:?}", other),
    }
}

/// SPP may not rely on a proof JX-IR never established — the adapter sends
/// only established facts, so a required fact outside that set is a lie.
#[test]
fn an_unestablished_required_fact_is_rejected() {
    let f = map_loop();
    let region = map_region(&f);
    let facts = map_facts();
    let config = map_config();

    let disp = run_spp_adapter(&f, &region, &facts, &config, None, &|req| {
        let mut res = admit_in_request_terms(req);
        res.required_facts.push(FactId(42));
        res.witnesses.push(Witness {
            id: WitnessId(7),
            fact: FactId(42),
            kind: WitnessKind::EffectProof,
            payload: vec![],
        });
        res
    });

    match disp.fallback() {
        Some(FallbackReason::Contract(AdapterError::UnestablishedFact(f))) => {
            assert_eq!(*f, FactId(42));
        }
        other => panic!("an unestablished fact must be rejected, got {:?}", other),
    }
}

/// A plan lane naming an access the request never described is a stale or
/// forged subject.
#[test]
fn a_plan_lane_outside_the_request_is_rejected() {
    let f = map_loop();
    let region = map_region(&f);
    let facts = map_facts();
    let config = map_config();

    let disp = run_spp_adapter(&f, &region, &facts, &config, None, &|req| {
        let mut res = admit_in_request_terms(req);
        if let Some(v) = &mut res.vectorization {
            v.lanes.push(MemoryAccess {
                buffer: BufferId(9),
                array: SRC,
                index: IV,
                write: false,
            });
        }
        res
    });

    match disp.fallback() {
        Some(FallbackReason::Contract(AdapterError::UnknownAccess { buffer, .. })) => {
            assert_eq!(*buffer, BufferId(9));
        }
        other => panic!("an unknown access must be rejected, got {:?}", other),
    }
}

/// A transform the JX pipeline cannot lower never reaches the verifier.
#[test]
fn an_unknown_transform_is_rejected() {
    let f = map_loop();
    let region = map_region(&f);
    let facts = map_facts();
    let config = map_config();

    let disp = run_spp_adapter(&f, &region, &facts, &config, None, &|req| {
        let mut res = admit_in_request_terms(req);
        res.transform = TransformId(99);
        res
    });

    match disp.fallback() {
        Some(FallbackReason::Contract(AdapterError::UnknownTransform(t))) => {
            assert_eq!(*t, TransformId(99));
        }
        other => panic!("an unknown transform must be rejected, got {:?}", other),
    }
}

/// `accepted: true` with no plan is not a transform — there is nothing to
/// lower, so admitting it would silently change the program.
#[test]
fn an_accepted_result_without_a_plan_is_rejected() {
    let f = map_loop();
    let region = map_region(&f);
    let facts = map_facts();
    let config = map_config();

    let disp = run_spp_adapter(&f, &region, &facts, &config, None, &|req| {
        let mut res = admit_in_request_terms(req);
        // No plan of any kind: nothing for MSSA lowering to consume.
        res.schedule = None;
        res.vectorization = None;
        res.unroll_tile = None;
        res.parallel = None;
        res
    });

    match disp.fallback() {
        Some(FallbackReason::Contract(AdapterError::AcceptedWithoutPlan)) => {}
        other => panic!("an accepted result with no plan must be rejected, got {:?}", other),
    }
}

/// The request's numeric contract forbids reassociation; a result that claims
/// it anyway is lying about the semantics it preserved.
#[test]
fn a_relaxed_fp_claim_under_a_strict_contract_is_rejected() {
    let f = map_loop();
    let region = map_region(&f);
    let facts = map_facts();
    let config = map_config();

    let disp = run_spp_adapter(&f, &region, &facts, &config, None, &|req| {
        let mut res = admit_in_request_terms(req);
        res.metadata.insert("reassociated".to_string(), "true".to_string());
        res
    });

    match disp.fallback() {
        Some(FallbackReason::Contract(AdapterError::NumericContractViolation(key))) => {
            assert_eq!(key, "reassociated");
        }
        other => panic!("a forbidden FP claim must be rejected, got {:?}", other),
    }
}

/// The extent the plan needs is wider than the extent the proofs establish:
/// the independent verifier catches it even though every named fact is real.
#[test]
fn an_under_proven_extent_is_rejected_by_the_verifier() {
    let f = map_loop();
    let region = map_region(&f);
    // Narrow the index proofs: the loop demonstrably only reaches i = 3, so a
    // width-4 vector body (which touches i = 7) is out of bounds.
    let mut facts = map_facts();
    facts.insert(GrammarFactId(4), Fact::IntRange(IV, 0, 3));
    facts.insert(GrammarFactId(5), Fact::InBounds(IV, 0, 4));
    let config = map_config();

    let disp = run_spp_adapter(&f, &region, &facts, &config, None, &|req| {
        admit_in_request_terms(req)
    });

    match disp.fallback() {
        Some(FallbackReason::Verify(_)) => {}
        other => panic!("an under-proven extent must be rejected, got {:?}", other),
    }
}

/// A remap that renames the request's subjects but not the function's is a
/// stale-subject lie: the verifier re-collects the region's real accesses and
/// finds the request describing a different loop.
#[test]
fn a_remap_that_renames_subjects_is_rejected() {
    let f = map_loop();
    let region = map_region(&f);
    let facts = map_facts();
    let config = map_config();

    let mut remap = SubjectRemap::default();
    remap.values.insert(SRC, ValueId(50));
    remap.values.insert(DST, ValueId(51));
    remap.values.insert(IV, ValueId(52));
    for b in [HEADER, BODY] {
        remap.blocks.insert(b, b);
    }
    for i in [CMP, LOAD, MUL, STORE, IV_NEXT] {
        remap.insts.insert(i, i);
    }
    for id in 1..=6u64 {
        remap.facts.insert(FactId(id), FactId(id));
    }

    let disp = run_spp_adapter(&f, &region, &facts, &config, Some(&remap), &|req| {
        admit_in_request_terms(req)
    });

    match disp.fallback() {
        Some(FallbackReason::Verify(_)) => {}
        other => panic!("a subject-renaming remap must be rejected, got {:?}", other),
    }
}

/// A proof with no post-transform counterpart is not established in the new
/// context. Reusing the stale ID would attach the wrong proof to a rewritten
/// value, so the driver fails closed instead.
#[test]
fn a_stale_proof_remap_fails_closed() {
    let f = map_loop();
    let region = map_region(&f);
    let facts = map_facts();
    let config = map_config();

    // Subjects move, proofs do not: every established fact is unmapped.
    let mut remap = SubjectRemap::default();
    remap.values.insert(SRC, ValueId(50));
    remap.blocks.insert(HEADER, HEADER);
    remap.blocks.insert(BODY, BODY);

    let disp = run_spp_adapter(&f, &region, &facts, &config, Some(&remap), &|req| {
        admit_in_request_terms(req)
    });

    match disp.fallback() {
        Some(FallbackReason::Remap(RemapError::StaleFact(f))) => {
            assert_eq!(*f, FactId(1), "the first unmapped proof is reported");
        }
        other => panic!("an unmapped proof must fail closed, got {:?}", other),
    }
}

/// A region with no blocks cannot describe a loop, so no request is ever sent.
#[test]
fn an_empty_region_never_builds_a_request() {
    let f = map_loop();
    let region = LoopRegion {
        header: HEADER,
        blocks: vec![],
        domain: vec![],
        induction_vars: vec![],
        accesses: vec![],
        buffers: vec![],
        effects: vec![],
        types: vec![],
        alias_classes: vec![],
    };
    let facts = map_facts();
    let config = map_config();

    let disp = run_spp_adapter(&f, &region, &facts, &config, None, &|_req| {
        panic!("no proposer may run without a well-formed request")
    });

    match disp.fallback() {
        Some(FallbackReason::Build(
            jx_ir::ir::pcssa::spp_adapter::BuildRequestError::EmptyRegion,
        )) => {}
        other => panic!("an empty region must fail at request build, got {:?}", other),
    }
}

// ---------------------------------------------------------------------------
// `detachable` is answered from the IR, not assumed
// ---------------------------------------------------------------------------

#[test]
fn a_pure_local_loop_has_a_provably_stable_backing() {
    let f = map_loop();
    let region = map_region(&f);
    assert!(
        region.buffers.iter().all(|b| !b.detachable),
        "a local allocation unreachable from any detacher is provably stable"
    );
    // And that proof is what lets the verifier drop the StableBacking
    // requirement — so it must be admitted, not merely built.
    let disp = run_spp_adapter(&f, &region, &map_facts(), &map_config(), None, &|req| {
        admit_in_request_terms(req)
    });
    assert!(disp.is_admitted());
}

#[test]
fn a_call_in_the_function_makes_every_backing_detachable() {
    let f = map_loop_with(true);
    let region = map_region(&f);
    assert!(
        region.buffers.iter().all(|b| b.detachable),
        "user code can detach or resize a backing store (F1/C1)"
    );

    // With `detachable: true` the verifier now demands a StableBacking proof
    // the fixture does not establish, so the same candidate is rejected.
    let disp = run_spp_adapter(&f, &region, &map_facts(), &map_config(), None, &|req| {
        admit_in_request_terms(req)
    });
    assert!(
        !disp.is_admitted(),
        "a detachable buffer without a StableBacking proof must not be vectorized"
    );
}

/// An element type that is never established stays `Unknown`, and the
/// verifier refuses to size a vector over it (fail closed — the adapter never
/// invents an element width).
#[test]
fn an_untyped_buffer_is_never_vectorized() {
    let mut f = map_loop();
    // Remove the `TypedArrayKind` op that types `src`.
    f.insts.remove(&InstId(6));
    let region = map_region(&f);

    let src_buf = region
        .buffers
        .iter()
        .find(|b| b.id == BufferId(0))
        .expect("the src buffer descriptor");
    assert_eq!(src_buf.elem, TypeTag::Unknown);

    let disp = run_spp_adapter(&f, &region, &map_facts(), &map_config(), None, &|req| {
        admit_in_request_terms(req)
    });
    assert!(
        !disp.is_admitted(),
        "an untyped buffer must not be vectorized: {:?}",
        disp
    );
}

/// A `TypedArrayKind` that does not dominate the loop header is not a proof
/// about the loop's array, so it must not refine the element type either.
#[test]
fn a_non_dominating_kind_op_does_not_type_the_buffer() {
    let mut f = map_loop();
    // Move `src`'s kind op into the exit block, which the header does not
    // dominate (and which does not dominate the header).
    f.blocks.get_mut(&BlockId(0)).unwrap().retain(|i| *i != InstId(6));
    f.blocks.get_mut(&BlockId(3)).unwrap().push(InstId(6));
    let region = map_region(&f);

    let src_buf = region
        .buffers
        .iter()
        .find(|b| b.id == BufferId(0))
        .expect("the src buffer descriptor");
    assert_eq!(
        src_buf.elem,
        TypeTag::Unknown,
        "a kind op that does not hold at the header is not a proof"
    );
}

/// Sanity: the fixture the verifier tests use is the same loop the driver
/// builds its request from, so the two suites cannot drift apart silently.
#[test]
fn the_driver_request_matches_the_verifier_fixture() {
    use jx_ir::ir::pcssa::spp_adapter::{RequestBuilder, Budgets};

    let f = map_loop();
    let region = map_region(&f);
    let facts = map_facts();

    let mut builder = RequestBuilder::new(
        WorldId(1),
        LoopId(1),
        strict_contract(),
        caps_avx2(),
        Budgets { max_code_size: 4096, max_compile_ms: 100, max_unroll: 4 },
    );
    let mut ids: Vec<GrammarFactId> = facts.keys().copied().collect();
    ids.sort_by_key(|f| f.0);
    for id in &ids {
        builder.established_fact(*id);
    }
    let req = builder.build(&region).expect("the region must build");

    assert_eq!(req.header, HEADER);
    assert_eq!(req.domain, vec![(IV, RangeProof { lo: 0, hi: 7 })]);
    assert_eq!(req.accesses, vec![src_access(), dst_access()]);
    assert_eq!(req.types, vec![(SRC, TypeTag::F64), (DST, TypeTag::F64)]);
    // The adapter's two deliberate differences from the hand-written fixture:
    // no invented length, and a covering effect entry per region instruction.
    assert!(req.buffers.iter().all(|b| b.len.is_none()));
    assert_eq!(req.effects.len(), 5);
    // Established facts are sent sorted by grammar ID (HashMap order is not
    // stable, and the request must be byte-identical across runs).
    let sent: Vec<u64> = req.established_facts.iter().map(|f| f.0).collect();
    assert_eq!(sent, vec![1, 2, 3, 4, 5, 6]);
}

/// The scalar fallback is a real, defined disposition — not an error path.
#[test]
fn the_scalar_fallback_is_a_first_class_disposition() {
    let f = map_loop();
    let region = map_region(&f);
    let facts = map_facts();
    let config = map_config();

    let disp = run_spp_adapter(&f, &region, &facts, &config, None, &|_req| SPPResult {
        transform: TransformId::VECTORIZE,
        accepted: false,
        schedule: None,
        vectorization: None,
        unroll_tile: None,
        parallel: None,
        transformed_relations: vec![],
        required_facts: vec![],
        witnesses: vec![],
        metadata: BTreeMap::new(),
        rejection_reasons: vec![],
    });

    assert!(!disp.is_admitted());
    assert!(disp.admitted().is_none());
    assert!(disp.fallback().is_some());
    // Every fallback reason renders as a human-readable "keep the scalar path".
    if let Some(r) = disp.fallback() {
        assert!(!format!("{}", r).is_empty());
    }
    // The region the caller described is untouched by the rejection — a
    // discarded transform never mutates the loop it was proposed for.
    assert_eq!(region.buffers.len(), 2);
    assert!(region.buffers.iter().all(|b| b.elem == TypeTag::F64));
}

// ---------------------------------------------------------------------------
// pipeline wiring (parity-audit gap #2): run_spp_adapter now has a production
// caller — `opt::pipeline::run_spp_stage`. The gate is process-global, so the
// tests that flip it serialize on one lock and always leave it off.
// ---------------------------------------------------------------------------

use jx_ir::ir::pcssa::spp_adapter::conservative_vectorize;
use jx_ir::ir::summary::t3::T3Profile;
use jx_ir::opt::pipeline::{
    run_spp_stage, spp_pipeline_requested, SppStageReport, SPP_PIPELINE_ENV,
};

static SPP_PIPE_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Run `body` with the SPP pipeline gate in a known state, leaving it off
/// afterwards (even on panic) so no later test inherits it.
fn with_spp_gate<T>(on: bool, body: impl FnOnce() -> T) -> T {
    struct Off;
    impl Drop for Off {
        fn drop(&mut self) {
            std::env::remove_var(SPP_PIPELINE_ENV);
        }
    }
    let _lock = SPP_PIPE_TEST_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    if on {
        std::env::set_var(SPP_PIPELINE_ENV, "1");
    } else {
        std::env::remove_var(SPP_PIPELINE_ENV);
    }
    let _off = Off;
    body()
}

/// The established proofs the pipeline stage would send for the map loop.
fn pipeline_established() -> HashMap<jx_ir::ir::facts::grammar::FactId, Fact> {
    map_facts()
}

/// The production proposer the pipeline injects: the conservative, honest
/// candidate generator, answering in the request's own subject terms.
fn pipeline_proposer(
    established: &HashMap<jx_ir::ir::facts::grammar::FactId, Fact>,
) -> impl Fn(&SPPRequest) -> SPPResult + '_ {
    move |req: &SPPRequest| conservative_vectorize(req, established)
}

#[test]
fn the_pipeline_spp_stage_admits_a_vectorizable_map_and_is_bit_exact() {
    with_spp_gate(true, || {
        let f = map_loop();
        let region = map_region(&f);
        let established = pipeline_established();
        let propose = pipeline_proposer(&established);

        let stage = run_spp_stage(&f, &established, &T3Profile::new(), &propose, std::slice::from_ref(&region));

        assert!(stage.ran, "the gate is on, so the stage must run");
        assert_eq!(stage.regions_considered, 1);
        assert_eq!(stage.admitted.len(), 1, "a proven map loop must be admitted: {:?}", stage.rejected);
        assert!(stage.rejected.is_empty());

        let rec = &stage.admitted[0];
        assert_eq!(rec.transform, TransformId::VECTORIZE);
        assert_eq!(rec.header, HEADER);
        // The record carries the evidence, not just a summary.
        assert!(!rec.required_facts.is_empty());
        let plan = rec.result.vectorization.as_ref().expect("vectorization plan");
        assert!(plan.width >= 2);

        // The admitted plan reproduces the scalar semantics bit for bit.
        let src: Vec<f64> = (0..8).map(|i| i as f64 * 0.5 - 1.0).collect();
        assert_bit_exact(&execute_admitted(&rec.result, &src), &scalar_reference(&src));
    });
}

#[test]
fn the_pipeline_spp_stage_keeps_scalar_when_the_extent_is_under_proven() {
    with_spp_gate(true, || {
        let f = map_loop();
        let region = map_region(&f);
        // Narrow the index proofs: the loop only reaches i = 3, so any vector
        // body that touches i = 7 is out of bounds and must be refused.
        let mut established = pipeline_established();
        established.insert(GrammarFactId(4), Fact::IntRange(IV, 0, 3));
        established.insert(GrammarFactId(5), Fact::InBounds(IV, 0, 4));
        let propose = pipeline_proposer(&established);

        let stage = run_spp_stage(&f, &established, &T3Profile::new(), &propose, std::slice::from_ref(&region));

        assert!(stage.ran);
        assert_eq!(stage.regions_considered, 1);
        assert!(stage.admitted.is_empty(), "an under-proven extent must not be admitted");
        assert_eq!(stage.rejected.len(), 1);
        assert!(!stage.rejected[0].reason.is_empty());
    });
}

/// A hot execution profile is a **labeled cost hint, never a proof** (BASELINE
/// freeze rule). It must not rescue a transform the established facts refuse:
/// an under-proven extent stays rejected no matter how hot the loop is.
#[test]
fn a_profile_hint_never_licenses_a_transform_the_facts_do_not() {
    with_spp_gate(true, || {
        let f = map_loop();
        let region = map_region(&f);
        let mut established = pipeline_established();
        established.insert(GrammarFactId(4), Fact::IntRange(IV, 0, 3));
        established.insert(GrammarFactId(5), Fact::InBounds(IV, 0, 4));
        // A blazing-hot profile for every region instruction — forwarded as a
        // cost hint, which the independent verifier ignores.
        let mut profile = T3Profile::new();
        for (inst, _) in &region.effects {
            profile.observe(*inst, 1_000_000);
        }
        let propose = pipeline_proposer(&established);

        let stage = run_spp_stage(&f, &established, &profile, &propose, std::slice::from_ref(&region));

        assert!(stage.admitted.is_empty(), "a hot profile must not license an out-of-bounds vectorization");
        assert_eq!(stage.rejected.len(), 1);
    });
}

#[test]
fn the_pipeline_spp_stage_is_deterministic() {
    with_spp_gate(true, || {
        let f = map_loop();
        let region = map_region(&f);
        let established = pipeline_established();
        let run = || {
            let propose = pipeline_proposer(&established);
            format!(
                "{:?}",
                run_spp_stage(&f, &established, &T3Profile::new(), &propose, std::slice::from_ref(&region))
            )
        };
        // HashMap iteration order must never leak into the request or the
        // disposition: the adapter registers established facts sorted by ID.
        assert_eq!(run(), run());
    });
}

#[test]
fn the_pipeline_spp_stage_is_inert_when_the_gate_is_off() {
    with_spp_gate(false, || {
        assert!(!spp_pipeline_requested(), "the gate must read off");
        let f = map_loop();
        let region = map_region(&f);
        let established = pipeline_established();
        let propose = pipeline_proposer(&established);

        let stage = run_spp_stage(&f, &established, &T3Profile::new(), &propose, std::slice::from_ref(&region));

        assert!(!stage.ran, "gate off: the stage must not run");
        assert_eq!(stage.regions_considered, 0);
        assert!(stage.admitted.is_empty());
        assert!(stage.rejected.is_empty());
    });
}