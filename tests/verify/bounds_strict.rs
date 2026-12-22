//! Strict `InBounds` / index-range verification — finding F3.
//!
//! The fact grammar is explicit (`ir::facts::grammar`):
//!
//! * `IntRange(v, lo, hi)` — `value ∈ [lo, hi]`, **inclusive**.
//! * `InBounds(v, lo, hi)` — `value ∈ [lo, hi)`, **half-open** (exclusive
//!   `hi`), "as an array/typed-array index".
//!
//! The emitter traps on the *unsigned* `index >= length`, so the exclusive
//! end of an `InBounds` payload is exactly the value that traps. A checker
//! that reads the payload `hi` as inclusive therefore admits the forged
//! boundary claim `InBounds(v, 0, len)` for an index interval that can name
//! `len` — an access one past the last element, licensed by a fact that
//! proves the opposite.
//!
//! Every test here is a **negative** test: each one hands a checker a claim
//! that is individually well-formed but does not license the access, and
//! requires the checker to refuse it on its own rather than relying on the
//! producer's strictness to keep the claim out of the package.
//!
//! The positive controls pin the half-open reading itself: an index interval
//! `[0, 9]` is licensed by `InBounds(idx, 0, 10)`, and nothing narrower.

use std::collections::{BTreeMap, HashMap, HashSet};

use jx_ir::ir::facts::grammar::{Fact, FactId as GrammarFactId};
use jx_ir::ir::facts::validity::DominatorTree;
use jx_ir::ir::facts::witness::{check_fact, check_in_bounds, WitnessContext, WitnessError};
use jx_ir::ir::pcssa::block::{Phi, Terminator};
use jx_ir::ir::pcssa::effects::{EffectSummary, Location};
use jx_ir::ir::pcssa::ids::{BlockId, EdgeId, InstId, PhiId, ValueId};
use jx_ir::ir::pcssa::ops::{PcConst, PcOp};
use jx_ir::ir::pcssa::spp_adapter::{
    AccessRelation, AffineRelation, BufferDesc, BufferId, Budgets, CpuCaps, EffectClass, FactId,
    LoopId, MemoryAccess, NumericContract, ParallelPlan, RangeProof, RelationKind, Schedule,
    SPPRequest, SPPResult, TailHandling, TransformId, TypeTag, UnrollTilePlan, VectorizationPlan,
    Witness, WitnessId, WitnessKind, WorldId,
};
use jx_ir::ir::pcssa::value::ValueDefinition;
use jx_ir::opt::t1_numeric::{T1Fact, T1Transform};
use jx_ir::verify::ranges::verify_ranges;
use jx_ir::verify::spp::{verify_spp_result, SppVerifyError};
use jx_ir::verify::t1_numeric::{verify_t1_transform, T1VerifyCtx, T1VerifyError};
use jx_ir::verify::PcssaFunction;

fn vid(n: u32) -> ValueId {
    ValueId(n)
}
fn iid(n: u32) -> InstId {
    InstId(n)
}

// ===========================================================================
// Part 1 — `verify::ranges`: the element-access index check.
// ===========================================================================

/// One block holding a single typed-array load at `InstId(0)`.
fn ta_load_func() -> PcssaFunction {
    let mut f = PcssaFunction::new(BlockId(0));
    f.blocks.insert(BlockId(0), vec![iid(0)]);
    f.insts
        .insert(iid(0), PcOp::TypedArrayLoad { arr: vid(1), idx: vid(2) });
    f.terminators
        .insert(BlockId(0), Terminator::Return { value: None });
    f
}

fn facts(fs: &[T1Fact]) -> HashSet<T1Fact> {
    fs.iter().copied().collect()
}

/// Positive control: the half-open reading. An inclusive index interval
/// `[0, 9]` is licensed by `InBounds(idx, 0, 10)` — the payload's exclusive
/// end is one past the last index the interval can name.
#[test]
fn ranges_accepts_an_index_interval_inside_the_half_open_payload() {
    let f = ta_load_func();
    let fs = facts(&[
        T1Fact::IntRange(vid(2), 0, 9),
        T1Fact::InBounds(vid(2), 0, 10),
    ]);
    assert!(
        verify_ranges(&f, &fs).is_ok(),
        "IntRange [0, 9] inside InBounds [0, 10) must verify"
    );
}

/// The forged boundary claim, narrowest form: an index interval that is a
/// single point sitting exactly on the payload's exclusive end. This is
/// `InBounds(v, 0, len)` with `v == len` — the `index >= length` trap.
#[test]
fn ranges_rejects_an_index_equal_to_the_exclusive_end() {
    let f = ta_load_func();
    let fs = facts(&[
        T1Fact::IntRange(vid(2), 10, 10),
        T1Fact::InBounds(vid(2), 0, 10),
    ]);
    let err = verify_ranges(&f, &fs).unwrap_err();
    assert_eq!(
        err,
        jx_ir::verify::ranges::RangeError::OutOfBounds {
            inst: iid(0),
            idx: vid(2),
            range: (10, 10),
        },
        "an index that reaches the payload's exclusive end is the trap, not a proof"
    );
}

/// The forged boundary claim, interval form: an index interval whose upper
/// end *reaches* the exclusive end. Reading the payload `hi` as inclusive
/// would let this through.
#[test]
fn ranges_rejects_an_index_interval_that_reaches_the_exclusive_end() {
    let f = ta_load_func();
    let fs = facts(&[
        T1Fact::IntRange(vid(2), 0, 10),
        T1Fact::InBounds(vid(2), 0, 10),
    ]);
    let err = verify_ranges(&f, &fs).unwrap_err();
    assert_eq!(
        err,
        jx_ir::verify::ranges::RangeError::OutOfBounds {
            inst: iid(0),
            idx: vid(2),
            range: (0, 10),
        },
        "hi == bhi must be refused: index 10 is outside [0, 10)"
    );
}

/// A wholly out-of-range index (`idx > len`) is refused regardless of how
/// the payload is spelled.
#[test]
fn ranges_rejects_an_index_above_the_proven_extent() {
    let f = ta_load_func();
    let fs = facts(&[
        T1Fact::IntRange(vid(2), 12, 20),
        T1Fact::InBounds(vid(2), 0, 8),
    ]);
    assert!(verify_ranges(&f, &fs).is_err());
}

/// A negative low end is never provably safe: the emitter traps on the
/// *unsigned* compare, so `-1` wraps to a huge index.
#[test]
fn ranges_rejects_a_negative_index() {
    let f = ta_load_func();
    let fs = facts(&[
        T1Fact::IntRange(vid(2), -1, 5),
        T1Fact::InBounds(vid(2), 0, 8),
    ]);
    assert!(verify_ranges(&f, &fs).is_err());
}

/// An empty payload (`blo == bhi`) claims `v ∈ [blo, blo)` — the empty set.
/// It proves nothing, and a lenient reader would treat it as "any index is
/// fine", so it must be refused rather than skipped.
#[test]
fn ranges_rejects_an_empty_in_bounds_payload() {
    let f = ta_load_func();
    let fs = facts(&[
        T1Fact::IntRange(vid(2), 0, 4),
        T1Fact::InBounds(vid(2), 5, 5),
    ]);
    assert!(
        verify_ranges(&f, &fs).is_err(),
        "an empty half-open payload proves nothing"
    );
}

/// A missing `InBounds` fact is a refusal, not a bypass.
#[test]
fn ranges_rejects_a_missing_in_bounds_fact() {
    let f = ta_load_func();
    let fs = facts(&[T1Fact::IntRange(vid(2), 0, 4)]);
    assert!(verify_ranges(&f, &fs).is_err());
}

// ===========================================================================
// Part 2 — `verify::t1_numeric`: the typed-memory witness check.
// ===========================================================================

fn ta_load_transform() -> T1Transform {
    T1Transform::TypedArrayLoadToRaw {
        inst: iid(0),
        buffer: vid(1),
        index: vid(2),
        facts: full_witnesses().into_iter().collect(),
    }
}

/// The complete, honest witness set for `TypedArrayLoad(arr=1, idx=2)`.
fn full_witnesses() -> HashSet<T1Fact> {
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

fn before_effects() -> HashMap<InstId, EffectSummary> {
    let mut e = EffectSummary::pure();
    e.may_throw = true;
    e.may_call_user_code = true;
    e.reads.insert(Location::Elements(vid(1)));
    let mut m = HashMap::new();
    m.insert(iid(0), e);
    m
}

fn after_effects() -> HashMap<InstId, EffectSummary> {
    let mut e = EffectSummary::pure();
    e.reads.insert(Location::Elements(vid(1)));
    let mut m = HashMap::new();
    m.insert(iid(0), e);
    m
}

/// The verification context plus the temporaries it borrows, so a test can
/// build one value and hand `&c.ctx` to the checker.
struct T1Case {
    func: PcssaFunction,
    facts: HashSet<T1Fact>,
    before: HashMap<InstId, EffectSummary>,
    after: HashMap<InstId, EffectSummary>,
    bitwise: BTreeMap<InstId, ValueId>,
}

impl T1Case {
    fn new(facts: HashSet<T1Fact>) -> Self {
        Self {
            func: ta_load_func(),
            facts,
            before: before_effects(),
            after: after_effects(),
            bitwise: BTreeMap::new(),
        }
    }

    fn ctx(&self) -> T1VerifyCtx<'_> {
        T1VerifyCtx {
            func: &self.func,
            facts: &self.facts,
            before: &self.before,
            bitwise_operands: &self.bitwise,
        }
    }

    /// Verify the typed-array load rewrite against this case's fact set.
    fn verify(&self) -> Result<(), T1VerifyError> {
        verify_t1_transform(&ta_load_transform(), &self.ctx(), &self.after)
    }
}

/// Positive control: the honest witness set survives independent
/// verification, and the rewrite is real (the raw load is pure).
#[test]
fn t1_accepts_an_index_interval_inside_the_half_open_payload() {
    let case = T1Case::new(full_witnesses());
    case.verify().expect("an honest report must verify");
}

/// The forged boundary claim: `InBounds(v, 0, 100)` claims `v ∈ [0, 100)`,
/// so an index interval that can name `100` is the `index >= length` trap.
/// Reading the payload `hi` as inclusive would let this through.
#[test]
fn t1_rejects_an_index_interval_that_reaches_the_exclusive_end() {
    let mut fs = full_witnesses();
    fs.remove(&T1Fact::IntRange(vid(2), 0, 99));
    fs.insert(T1Fact::IntRange(vid(2), 0, 100));
    let err = T1Case::new(fs).verify().unwrap_err();
    assert!(
        matches!(
            err,
            T1VerifyError::IndexNotInBounds {
                range: (0, 100),
                bounds: (0, 100),
                ..
            }
        ),
        "hi == bhi must be refused, got {:?}",
        err
    );
}

/// The `v == len` forgery in its narrowest form: a single-point interval
/// sitting exactly on the payload's exclusive end.
#[test]
fn t1_rejects_an_index_equal_to_the_exclusive_end() {
    let mut fs = full_witnesses();
    fs.remove(&T1Fact::IntRange(vid(2), 0, 99));
    fs.insert(T1Fact::IntRange(vid(2), 100, 100));
    let err = T1Case::new(fs).verify().unwrap_err();
    assert!(
        matches!(err, T1VerifyError::IndexNotInBounds { .. }),
        "an index equal to the exclusive end must be refused, got {:?}",
        err
    );
}

/// An empty payload (`blo == bhi`) proves nothing: the claim is vacuous,
/// not a licence for the access.
#[test]
fn t1_rejects_an_empty_in_bounds_payload() {
    let mut fs = full_witnesses();
    fs.remove(&T1Fact::InBounds(vid(2), 0, 100));
    fs.insert(T1Fact::InBounds(vid(2), 50, 50));
    let err = T1Case::new(fs).verify().unwrap_err();
    assert!(
        matches!(err, T1VerifyError::IndexNotInBounds { .. }),
        "an empty half-open payload proves nothing, got {:?}",
        err
    );
}

/// A self-contradictory index interval (`lo > hi`) proves nothing either.
#[test]
fn t1_rejects_an_empty_index_interval() {
    let mut fs = full_witnesses();
    fs.remove(&T1Fact::IntRange(vid(2), 0, 99));
    fs.insert(T1Fact::IntRange(vid(2), 7, 3));
    let err = T1Case::new(fs).verify().unwrap_err();
    assert!(
        matches!(err, T1VerifyError::IndexNotInBounds { .. }),
        "a self-contradictory index interval proves nothing, got {:?}",
        err
    );
}

/// A payload that is too narrow for the interval (`hi > bhi`) is refused.
#[test]
fn t1_rejects_an_index_interval_above_the_proven_extent() {
    let mut fs = full_witnesses();
    fs.remove(&T1Fact::InBounds(vid(2), 0, 100));
    fs.insert(T1Fact::InBounds(vid(2), 0, 10));
    let err = T1Case::new(fs).verify().unwrap_err();
    assert!(
        matches!(err, T1VerifyError::IndexNotInBounds { .. }),
        "an interval above the proven extent must be refused, got {:?}",
        err
    );
}

// ===========================================================================
// Part 3 — `verify::spp`: the fact-admission gate.
// ===========================================================================
//
// The SPP verifier is the last gate before a vectorized loop reaches emitted
// code, and it admits every fact the plan relies on through `admit_fact`.
// The per-family witness checker is not the only reader of an `InBounds`
// payload, so this gate re-derives the half-open containment itself instead
// of trusting the payload's spelling.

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

/// `for (i = 0; i < 8; i++) dst[i] = src[i] * 2.0` over two Float64Arrays.
fn map_loop() -> PcssaFunction {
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
            InstId(6),
            InstId(7),
        ],
    );
    f.insts.insert(InstId(0), PcOp::Const { val: PcConst::Int(0) });
    f.insts.insert(InstId(1), PcOp::Const { val: PcConst::Int(8) });
    f.insts.insert(InstId(2), PcOp::Const { val: PcConst::Float(2.0) });
    f.insts.insert(InstId(3), PcOp::Const { val: PcConst::Int(1) });
    f.insts.insert(InstId(4), PcOp::AllocArray { len: N });
    f.insts.insert(InstId(5), PcOp::AllocArray { len: N });
    f.insts
        .insert(InstId(6), PcOp::TypedArrayKind { arr: SRC, kind: "F64" });
    f.insts
        .insert(InstId(7), PcOp::TypedArrayKind { arr: DST, kind: "F64" });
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
    f.blocks.insert(HEADER, vec![CMP]);
    f.insts.insert(CMP, PcOp::Lt { a: IV, b: N });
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
    phi.operands.insert(EdgeId(0), ValueId(1));
    phi.operands.insert(EdgeId(1), ValueId(13));
    f.phis.insert(HEADER, vec![phi]);
    f.blocks.insert(BODY, vec![LOAD, MUL, STORE, IV_NEXT]);
    f.insts.insert(LOAD, PcOp::TypedArrayLoad { arr: SRC, idx: IV });
    f.insts.insert(MUL, PcOp::Mul { a: ValueId(11), b: ValueId(3) });
    f.insts
        .insert(STORE, PcOp::TypedArrayStore { arr: DST, idx: IV, val: ValueId(12) });
    f.insts.insert(IV_NEXT, PcOp::Add { a: IV, b: ONE });
    for (v, i) in [(11u32, LOAD.0), (12, MUL.0), (13, IV_NEXT.0)] {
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

fn src_access() -> MemoryAccess {
    MemoryAccess { buffer: BufferId(0), array: SRC, index: IV, write: false }
}
fn dst_access() -> MemoryAccess {
    MemoryAccess { buffer: BufferId(1), array: DST, index: IV, write: true }
}

fn strict_contract() -> NumericContract {
    NumericContract { strict_fp: true, no_reassoc: true, no_fma_contraction: true }
}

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
        cpu_caps: CpuCaps { avx2: true, avx512: false, neon: false },
        budgets: Budgets { max_code_size: 4096, max_compile_ms: 100, max_unroll: 4 },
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
        witnesses: vec![
            Witness {
                id: WitnessId(1),
                fact: FactId(1),
                kind: WitnessKind::EffectProof,
                payload: vec![],
            },
            Witness {
                id: WitnessId(2),
                fact: FactId(2),
                kind: WitnessKind::EffectProof,
                payload: vec![],
            },
            Witness {
                id: WitnessId(3),
                fact: FactId(3),
                kind: WitnessKind::RangeProof,
                payload: vec![],
            },
            Witness {
                id: WitnessId(4),
                fact: FactId(4),
                kind: WitnessKind::RangeProof,
                payload: vec![],
            },
            Witness {
                id: WitnessId(5),
                fact: FactId(5),
                kind: WitnessKind::RangeProof,
                payload: vec![],
            },
            Witness {
                id: WitnessId(6),
                fact: FactId(6),
                kind: WitnessKind::AliasProof,
                payload: vec![],
            },
        ],
        metadata: BTreeMap::from([("vector_width".to_string(), "4".to_string())]),
        rejection_reasons: vec![],
    }
}

/// The honest fact set: `IntRange(IV, 0, 7)` (inclusive) paired with
/// `InBounds(IV, 0, 8)` (half-open) — the payload's exclusive end is one
/// past the last index the interval can name.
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

/// Positive control: the honest half-open pair is admitted.
#[test]
fn spp_admits_an_index_interval_inside_the_half_open_payload() {
    let f = map_loop();
    assert_eq!(verify_map(&f, &map_request(), &map_result(), &map_facts()), Ok(()));
}

/// The forged boundary claim: `InBounds(IV, 0, 8)` claims `IV ∈ [0, 8)`, but
/// the declared domain lets `IV` reach `8`. Reading the payload `hi` as
/// inclusive would let this through.
///
/// The domain is shifted to `[1, 8]` so the trip count stays a multiple of
/// the vector width — the refusal must come from the bounds check, not from
/// an unrelated tail complaint.
#[test]
fn spp_rejects_an_in_bounds_payload_that_does_not_cover_the_domain() {
    let f = map_loop();
    let mut req = map_request();
    req.domain = vec![(IV, RangeProof { lo: 1, hi: 8 })];
    let err = verify_map(&f, &req, &map_result(), &map_facts()).unwrap_err();
    assert!(
        matches!(err, SppVerifyError::ExtentOutOfBounds { .. }),
        "a domain reaching the payload's exclusive end must be refused, got {:?}",
        err
    );
}

/// An empty payload (`lo == hi`) claims the empty set: it proves nothing,
/// and a lenient reader would treat it as "any index is fine".
#[test]
fn spp_rejects_an_empty_in_bounds_payload() {
    let f = map_loop();
    let mut facts = map_facts();
    facts.insert(GrammarFactId(5), Fact::InBounds(IV, 8, 8));
    let err = verify_map(&f, &map_request(), &map_result(), &facts).unwrap_err();
    assert!(
        matches!(
            err,
            SppVerifyError::WitnessRejected { .. } | SppVerifyError::ExtentOutOfBounds { .. }
        ),
        "an empty half-open payload proves nothing, got {:?}",
        err
    );
}

/// A payload whose exclusive end sits *below* the domain's low end proves
/// nothing about the accesses the loop actually performs.
#[test]
fn spp_rejects_an_in_bounds_payload_below_the_domain() {
    let f = map_loop();
    let mut facts = map_facts();
    facts.insert(GrammarFactId(5), Fact::InBounds(IV, 0, 4));
    let err = verify_map(&f, &map_request(), &map_result(), &facts).unwrap_err();
    assert!(
        matches!(err, SppVerifyError::ExtentOutOfBounds { .. }),
        "a payload below the domain must be refused, got {:?}",
        err
    );
}

// ===========================================================================
// Part 4 — `ir::facts::witness::check_in_bounds`: the per-family checker.
// ===========================================================================
//
// The grammar is `value ∈ [lo, hi)` — **exclusive** `hi` — and the emitter
// traps on the unsigned `index >= length`. The per-family witness checker
// re-derives the containment for a constant subject itself, so the forged
// boundary claim `InBounds(v, 0, len)` with `v == len` must be refused here
// rather than trusted from the producer (F3): a witness is not a licence,
// and this checker is the last reader before the payload reaches code.

/// One block whose `ValueId(1)` is the integer constant `c`.
fn const_index_func(c: i64) -> PcssaFunction {
    let mut f = PcssaFunction::new(BlockId(0));
    f.blocks.insert(BlockId(0), vec![iid(0)]);
    f.insts.insert(iid(0), PcOp::Const { val: PcConst::Int(c) });
    f.value_defs
        .insert(vid(1), ValueDefinition::Instruction(iid(0)));
    f.terminators
        .insert(BlockId(0), Terminator::Return { value: None });
    f
}

/// Witness `fact` against a function whose subject is the constant `c`.
fn witness_const(fact: &Fact, c: i64) -> Result<(), WitnessError> {
    let f = const_index_func(c);
    let effects: HashMap<InstId, EffectSummary> = HashMap::new();
    let doms = DominatorTree::new();
    check_in_bounds(fact, &WitnessContext::new(&f, &effects, &doms))
}

/// Positive control: a constant strictly inside the half-open payload. The
/// last index `[lo, hi)` can name is `hi - 1`.
#[test]
fn witness_accepts_a_constant_inside_the_half_open_payload() {
    assert!(witness_const(&Fact::InBounds(vid(1), 0, 9), 8).is_ok());
    assert!(witness_const(&Fact::InBounds(vid(1), 3, 4), 3).is_ok());
    // The family router agrees.
    let f = const_index_func(8);
    let effects: HashMap<InstId, EffectSummary> = HashMap::new();
    let doms = DominatorTree::new();
    let ctx = WitnessContext::new(&f, &effects, &doms);
    assert!(check_fact(&Fact::InBounds(vid(1), 0, 9), &ctx).is_ok());
}

/// The forged boundary claim: `InBounds(v, 0, len)` with `v == len`. The
/// payload's exclusive end is exactly the `index >= length` trap, so the
/// checker must contradict it on its own.
#[test]
fn witness_rejects_a_constant_on_the_exclusive_end() {
    assert!(
        matches!(
            witness_const(&Fact::InBounds(vid(1), 0, 8), 8),
            Err(WitnessError::Contradicted { .. })
        ),
        "v == hi is the trap, not a proof"
    );
    // The family router refuses it the same way.
    let f = const_index_func(8);
    let effects: HashMap<InstId, EffectSummary> = HashMap::new();
    let doms = DominatorTree::new();
    let ctx = WitnessContext::new(&f, &effects, &doms);
    assert!(matches!(
        check_fact(&Fact::InBounds(vid(1), 0, 8), &ctx),
        Err(WitnessError::Contradicted { .. })
    ));
}

/// An empty payload (`lo == hi`) claims the empty set: it proves nothing,
/// and a lenient reader would treat it as "every index is fine".
#[test]
fn witness_rejects_an_empty_in_bounds_payload() {
    assert!(
        matches!(
            witness_const(&Fact::InBounds(vid(1), 5, 5), 5),
            Err(WitnessError::Malformed { .. })
        ),
        "an empty half-open payload proves nothing"
    );
    // The inverted interval is malformed for the same reason.
    assert!(matches!(
        witness_const(&Fact::InBounds(vid(1), 6, 5), 5),
        Err(WitnessError::Malformed { .. })
    ));
}

/// A non-constant subject is not re-derivable from the defining op alone:
/// the checker fails closed rather than guessing.
#[test]
fn witness_fails_closed_on_a_non_constant_subject() {
    let mut f = PcssaFunction::new(BlockId(0));
    f.blocks.insert(BlockId(0), vec![iid(0)]);
    f.insts.insert(iid(0), PcOp::Add { a: vid(2), b: vid(3) });
    f.value_defs
        .insert(vid(1), ValueDefinition::Instruction(iid(0)));
    f.terminators
        .insert(BlockId(0), Terminator::Return { value: None });
    let effects: HashMap<InstId, EffectSummary> = HashMap::new();
    let doms = DominatorTree::new();
    let ctx = WitnessContext::new(&f, &effects, &doms);
    assert!(matches!(
        check_in_bounds(&Fact::InBounds(vid(1), 0, 8), &ctx),
        Err(WitnessError::NotWitnessed { .. })
    ));
}