//! DORADD-footprint Phase 0 (audit P0 soundness bugs) — negative tests.
//!
//! Before any footprint relaxation may lean on the alias/effects code, the
//! three audit P0 bugs must be provably fixed. Every test here is either a
//! *negative* test (the unsound answer must now be rejected or answered
//! conservatively) or a *precision control* (a proved-disjoint pair must
//! still commute / not alias, so the fix did not simply disable
//! optimization).
//!
//! Bug 1 — `can_commute` (`src/ir/pcssa/effects.rs`) checked R/W and W/R but
//! not W/W: two writes to overlapping locations commuted (WAW hazard). The
//! rule reaches `verify::spp`'s schedule validation and the PC-SSA gate.
//! Bug 2 — `LocationSet::intersects` was exact-equality only:
//! `AllFields(base)` did not intersect `Field(base, key)`, `AnyElements` did
//! not intersect `Elements(base)`, and two different SSA bases that may
//! alias did not intersect.
//! Bug 3 — `AliasClass::may_alias` answered "no alias" for a dynamic
//! property key against a static key, and for different bases.
//!
//! The witness side (`src/ir/facts/witness/no_alias.rs`) is the only place
//! two values may be *proved* non-aliasing; it stays fail-closed (heap
//! constants and every opaque subject are not witnessed).

use std::collections::{BTreeMap, HashMap, HashSet};

use jx_ir::ir::facts::grammar::Fact;
use jx_ir::ir::facts::grammar::FactId as GrammarFactId;
use jx_ir::ir::facts::validity::DominatorTree;
use jx_ir::ir::facts::witness::{check_no_alias, WitnessContext, WitnessError};
use jx_ir::ir::pcssa::block::{Phi, Terminator};
use jx_ir::ir::pcssa::effects::{
    can_commute, AliasClass, EffectSummary, Location, LocationSet, PropertyKey,
};
use jx_ir::ir::pcssa::ids::{BlockId, EdgeId, InstId, PhiId, ValueId};
use jx_ir::ir::pcssa::ops::{PcConst, PcOp};
use jx_ir::ir::pcssa::spp_adapter::{
    AffineRelation, BufferDesc, BufferId, CpuCaps, EffectClass, FactId, LoopId, MemoryAccess,
    NumericContract, RangeProof, Schedule, SPPRequest, SPPResult, TransformId, TypeTag, WorldId,
    Budgets,
};
use jx_ir::ir::pcssa::value::ValueDefinition;
use jx_ir::verify::alias::{verify_alias, AliasError};
use jx_ir::verify::spp::{verify_spp_result, SppVerifyError};
use jx_ir::verify::PcssaFunction;

fn vid(n: u32) -> ValueId {
    ValueId(n)
}
fn iid(n: u32) -> InstId {
    InstId(n)
}

// ---------------------------------------------------------------------------
// section A — bug 1: can_commute must not commute W/W
// ---------------------------------------------------------------------------

fn write_only(loc: Location) -> EffectSummary {
    let mut e = EffectSummary::pure();
    e.writes.insert(loc);
    e
}

#[test]
fn wa_writes_to_the_same_field_do_not_commute() {
    let w1 = write_only(Location::Field(vid(1), 0));
    let w2 = write_only(Location::Field(vid(1), 0));
    assert!(
        !can_commute(&w1, &w2),
        "two writes to one field must not commute (WAW)"
    );
    assert!(!can_commute(&w2, &w1), "the WAW hazard is symmetric");
}

#[test]
fn wa_writes_through_hierarchical_locations_do_not_commute() {
    // AllFields(base) covers Field(base, key).
    let all = write_only(Location::AllFields(vid(1)));
    let one = write_only(Location::Field(vid(1), 0));
    assert!(!can_commute(&all, &one));
    assert!(!can_commute(&one, &all));
    // AnyElements covers every Elements(base).
    let any = write_only(Location::AnyElements);
    let elems = write_only(Location::Elements(vid(2)));
    assert!(!can_commute(&any, &elems));
    assert!(!can_commute(&elems, &any));
}

#[test]
fn wa_writes_through_possibly_aliased_bases_do_not_commute() {
    // Different SSA values may denote the same object; without a witnessed
    // NoAlias (invisible to can_commute) the writes must not commute.
    let a = write_only(Location::Elements(vid(1)));
    let b = write_only(Location::Elements(vid(2)));
    assert!(!can_commute(&a, &b));
    assert!(!can_commute(&b, &a));
}

#[test]
fn wa_writes_commute_only_when_proved_disjoint() {
    // Precision control: distinct fixed slots of one object, and distinct
    // SSA scalars, are proved disjoint and still commute.
    let f0 = write_only(Location::Field(vid(1), 0));
    let f8 = write_only(Location::Field(vid(1), 8));
    assert!(can_commute(&f0, &f8));
    assert!(can_commute(&f8, &f0));
    let s1 = write_only(Location::Scalar(vid(1)));
    let s2 = write_only(Location::Scalar(vid(2)));
    assert!(can_commute(&s1, &s2));
}

#[test]
fn commute_regression_the_other_hazards_still_block() {
    // W/R and R/W (pre-existing), plus the effect-level blockers.
    let mut w = EffectSummary::pure();
    w.writes.insert(Location::Field(vid(1), 0));
    let mut r = EffectSummary::pure();
    r.reads.insert(Location::Field(vid(1), 0));
    assert!(!can_commute(&w, &r) && !can_commute(&r, &w));
    let mut t = EffectSummary::pure();
    t.may_throw = true;
    assert!(!can_commute(&t, &EffectSummary::pure()));
    let mut g = EffectSummary::pure();
    g.may_allocate = true;
    assert!(!can_commute(&g, &EffectSummary::pure()));
    let mut o = EffectSummary::pure();
    o.may_call_user_code = true;
    assert!(!can_commute(&o, &EffectSummary::pure()));
    // Pure ops still commute.
    assert!(can_commute(&EffectSummary::pure(), &EffectSummary::pure()));
}

// ---------------------------------------------------------------------------
// section B — bug 2: LocationSet::intersects must be fail-closed
// ---------------------------------------------------------------------------

fn set(locs: &[Location]) -> LocationSet {
    let mut s = LocationSet::new();
    for l in locs {
        s.insert(*l);
    }
    s
}

#[test]
fn intersects_all_fields_covers_field_of_the_same_base() {
    let all = set(&[Location::AllFields(vid(1))]);
    let field = set(&[Location::Field(vid(1), 0)]);
    assert!(all.intersects(&field), "AllFields(base) covers Field(base, key)");
    assert!(field.intersects(&all));
}

#[test]
fn intersects_any_elements_covers_every_elements() {
    let any = set(&[Location::AnyElements]);
    let elems = set(&[Location::Elements(vid(1))]);
    assert!(any.intersects(&elems), "AnyElements covers Elements(base)");
    assert!(elems.intersects(&any));
}

#[test]
fn intersects_different_bases_overlap_unless_proved_disjoint() {
    // Two SSA values may alias; intersects cannot see NoAlias witnesses.
    assert!(set(&[Location::Field(vid(1), 0)]).intersects(&set(&[Location::Field(vid(2), 0)])));
    assert!(set(&[Location::Elements(vid(1))]).intersects(&set(&[Location::Elements(vid(2))])));
    assert!(set(&[Location::AllFields(vid(1))]).intersects(&set(&[Location::AllFields(vid(2))])));
}

#[test]
fn intersects_proved_disjoint_pairs_still_do_not() {
    // Precision controls: distinct fixed slots of one base, distinct SSA
    // scalars, and anything against the empty set.
    assert!(!set(&[Location::Field(vid(1), 0)]).intersects(&set(&[Location::Field(vid(1), 8)])));
    assert!(!set(&[Location::Scalar(vid(1))]).intersects(&set(&[Location::Scalar(vid(2))])));
    assert!(!LocationSet::new().intersects(&LocationSet::new()));
    assert!(!set(&[Location::Field(vid(1), 0)]).intersects(&LocationSet::new()));
    assert!(!LocationSet::new().intersects(&set(&[Location::Field(vid(1), 0)])));
}

#[test]
fn intersects_unknown_top_is_conservative_against_empty() {
    // An unknown footprint intersects everything, empty side included: no
    // caller may commute across it.
    assert!(LocationSet::top().intersects(&LocationSet::new()));
    assert!(LocationSet::new().intersects(&LocationSet::top()));
    assert!(set(&[Location::Top]).intersects(&LocationSet::new()));
    assert!(LocationSet::top().intersects(&set(&[Location::Field(vid(1), 0)])));
}

// ---------------------------------------------------------------------------
// section C — bug 3: AliasClass::may_alias must be conservative
// ---------------------------------------------------------------------------

fn prop(base: u32, key: PropertyKey) -> AliasClass {
    AliasClass::Property { base: vid(base), key }
}
fn elem(base: u32) -> AliasClass {
    AliasClass::Element { base: vid(base) }
}

#[test]
fn dynamic_key_aliases_every_key_of_the_same_base() {
    let dyn_key = prop(1, PropertyKey::Dynamic);
    let stat0 = prop(1, PropertyKey::Static(0));
    let stat1 = prop(1, PropertyKey::Static(1));
    assert!(dyn_key.may_alias(&stat0) && stat0.may_alias(&dyn_key));
    assert!(dyn_key.may_alias(&stat1) && stat1.may_alias(&dyn_key));
    assert!(dyn_key.may_alias(&dyn_key));
    // A dynamic key may be an index: it aliases the element store too.
    assert!(dyn_key.may_alias(&elem(1)) && elem(1).may_alias(&dyn_key));
}

#[test]
fn static_field_and_element_store_of_one_base_stay_disjoint() {
    // Precision control: a static named field is not the element store.
    let stat0 = prop(1, PropertyKey::Static(0));
    assert!(!stat0.may_alias(&elem(1)) && !elem(1).may_alias(&stat0));
}

#[test]
fn different_bases_may_alias_without_a_witness() {
    let p1 = prop(1, PropertyKey::Static(0));
    let p2 = prop(2, PropertyKey::Static(0));
    assert!(p1.may_alias(&p2) && p2.may_alias(&p1));
    assert!(elem(1).may_alias(&elem(2)) && elem(2).may_alias(&elem(1)));
    assert!(p1.may_alias(&elem(2)) && elem(2).may_alias(&p1));
}

#[test]
fn alias_class_precision_controls_are_kept() {
    // Same base, same key aliases; same base, distinct static keys do not.
    assert!(prop(1, PropertyKey::Static(0)).may_alias(&prop(1, PropertyKey::Static(0))));
    assert!(!prop(1, PropertyKey::Static(0)).may_alias(&prop(1, PropertyKey::Static(1))));
    assert!(elem(1).may_alias(&elem(1)));
    // Top aliases everything; scalars follow the unique-definition invariant
    // and are not heap locations.
    assert!(AliasClass::Top.may_alias(&prop(1, PropertyKey::Static(0))));
    assert!(AliasClass::Top.may_alias(&AliasClass::Scalar(vid(1))));
    assert!(AliasClass::Scalar(vid(1)).may_alias(&AliasClass::Scalar(vid(1))));
    assert!(!AliasClass::Scalar(vid(1)).may_alias(&AliasClass::Scalar(vid(2))));
    assert!(!AliasClass::Scalar(vid(1)).may_alias(&prop(1, PropertyKey::Static(0))));
    assert!(!prop(1, PropertyKey::Static(0)).may_alias(&AliasClass::Scalar(vid(1))));
}

// ---------------------------------------------------------------------------
// section D — the alias verifier (verify::alias) end-to-end
// ---------------------------------------------------------------------------

/// One block holding the given `(inst, op)` pairs.
fn one_block(insts: Vec<(InstId, PcOp)>) -> PcssaFunction {
    let mut f = PcssaFunction::new(BlockId(0));
    f.blocks.insert(BlockId(0), insts.iter().map(|(i, _)| *i).collect());
    for (i, op) in insts {
        f.insts.insert(i, op);
    }
    f.terminators.insert(BlockId(0), Terminator::Return { value: None });
    f
}

fn eff_writes(locs: &[Location]) -> EffectSummary {
    let mut e = EffectSummary::pure();
    for l in locs {
        e.writes.insert(*l);
    }
    e
}

#[test]
fn all_fields_write_between_two_accesses_is_an_intervening_effect() {
    // Load field 8, a whole-object write, load field 8 again. The pair
    // may-alias (same base, same key); the intervening whole-object write
    // must be seen as touching Field(1, 8) — the old exact-equality
    // `intersects` missed it.
    let f = one_block(vec![
        (iid(0), PcOp::Load { addr: vid(1), offset: 8 }),
        (iid(1), PcOp::SetProp { obj: vid(1), key: vid(9), val: vid(2) }),
        (iid(2), PcOp::Load { addr: vid(1), offset: 8 }),
    ]);
    let mut effects = HashMap::new();
    effects.insert(iid(0), EffectSummary::pure());
    // A whole-object write with no user-code effect: only the *location*
    // overlap can catch it.
    effects.insert(iid(1), eff_writes(&[Location::AllFields(vid(1))]));
    effects.insert(iid(2), EffectSummary::pure());
    let err = verify_alias(&f, &effects).unwrap_err();
    assert_eq!(err, AliasError::InterveningEffect { inst: iid(1) }, "got {err:?}");
}

#[test]
fn intervening_write_to_a_distinct_slot_of_the_same_base_is_accepted() {
    // Precision control: Field(1, 0) and Field(1, 8) are proved disjoint, so
    // the intervening write does not touch the second load.
    let f = one_block(vec![
        (iid(0), PcOp::Load { addr: vid(1), offset: 8 }),
        (iid(1), PcOp::Store { addr: vid(1), offset: 0, val: vid(2) }),
        (iid(2), PcOp::Load { addr: vid(1), offset: 8 }),
    ]);
    let mut effects = HashMap::new();
    effects.insert(iid(0), EffectSummary::pure());
    effects.insert(iid(1), eff_writes(&[Location::Field(vid(1), 0)]));
    effects.insert(iid(2), EffectSummary::pure());
    assert_eq!(verify_alias(&f, &effects), Ok(()));
}

#[test]
fn dynamic_setprop_then_field_load_is_a_may_alias_write() {
    // A dynamic-key write (SetProp → AllFields + Dynamic class) followed by a
    // fixed-field load: the pair may alias, so the write must be recorded.
    // The old `may_alias` said "no alias" for Dynamic vs Static and skipped
    // the check entirely.
    let f = one_block(vec![
        (iid(0), PcOp::SetProp { obj: vid(1), key: vid(9), val: vid(2) }),
        (iid(1), PcOp::Load { addr: vid(1), offset: 8 }),
    ]);
    let mut effects = HashMap::new();
    effects.insert(iid(0), eff_writes(&[Location::AllFields(vid(1))]));
    effects.insert(iid(1), EffectSummary::pure());
    let err = verify_alias(&f, &effects).unwrap_err();
    assert_eq!(err, AliasError::MayAlias { a: vid(1), b: vid(1) }, "got {err:?}");
    // The honest way through: the write summary is the top effect.
    let mut top_effects = HashMap::new();
    let mut top = EffectSummary::pure();
    top.writes = LocationSet::top();
    top_effects.insert(iid(0), top);
    top_effects.insert(iid(1), EffectSummary::pure());
    assert_eq!(verify_alias(&f, &top_effects), Ok(()));
}

#[test]
fn store_then_load_through_aliased_bases_is_rejected() {
    // Two different SSA bases (a store through one, a load through another)
    // may denote the same object. Without a witnessed NoAlias the verifier
    // must not assume disjointness: the old `may_alias` returned false for
    // different bases and the pair was skipped.
    let f = one_block(vec![
        (iid(0), PcOp::Store { addr: vid(1), offset: 8, val: vid(2) }),
        (iid(1), PcOp::Load { addr: vid(3), offset: 8 }),
    ]);
    let mut effects = HashMap::new();
    effects.insert(iid(0), eff_writes(&[Location::Field(vid(1), 8)]));
    effects.insert(iid(1), EffectSummary::pure());
    let err = verify_alias(&f, &effects).unwrap_err();
    assert_eq!(err, AliasError::MayAlias { a: vid(1), b: vid(3) }, "got {err:?}");
    // A top write summary is the honest conservative answer.
    let mut top_effects = HashMap::new();
    let mut top = EffectSummary::pure();
    top.writes = LocationSet::top();
    top_effects.insert(iid(0), top);
    top_effects.insert(iid(1), EffectSummary::pure());
    assert_eq!(verify_alias(&f, &top_effects), Ok(()));
    // Precision control: the *same* base with the write recorded verifies.
    let f_same = one_block(vec![
        (iid(0), PcOp::Store { addr: vid(1), offset: 8, val: vid(2) }),
        (iid(1), PcOp::Load { addr: vid(1), offset: 8 }),
    ]);
    let mut same_effects = HashMap::new();
    same_effects.insert(iid(0), eff_writes(&[Location::Field(vid(1), 8)]));
    same_effects.insert(iid(1), EffectSummary::pure());
    assert_eq!(verify_alias(&f_same, &same_effects), Ok(()));
}

#[test]
fn element_accesses_through_aliased_bases_are_conservative() {
    // StoreElem through one array, LoadElem through another: the two bases
    // may be the same array.
    let f = one_block(vec![
        (iid(0), PcOp::StoreElem { arr: vid(1), idx: vid(2), val: vid(3) }),
        (iid(1), PcOp::LoadElem { arr: vid(4), idx: vid(2) }),
    ]);
    let mut effects = HashMap::new();
    effects.insert(iid(0), eff_writes(&[Location::Elements(vid(1))]));
    effects.insert(iid(1), EffectSummary::pure());
    let err = verify_alias(&f, &effects).unwrap_err();
    assert_eq!(err, AliasError::MayAlias { a: vid(1), b: vid(4) }, "got {err:?}");
}

#[test]
fn missing_effect_summary_between_aliasing_accesses_is_an_intervening_effect() {
    // A missing summary is the top effect (fail closed).
    let f = one_block(vec![
        (iid(0), PcOp::Store { addr: vid(1), offset: 8, val: vid(2) }),
        (iid(1), PcOp::Add { a: vid(2), b: vid(3) }),
        (iid(2), PcOp::Load { addr: vid(1), offset: 8 }),
    ]);
    let mut effects = HashMap::new();
    effects.insert(iid(0), eff_writes(&[Location::Field(vid(1), 8)]));
    effects.insert(iid(2), EffectSummary::pure());
    let err = verify_alias(&f, &effects).unwrap_err();
    assert_eq!(err, AliasError::InterveningEffect { inst: iid(1) }, "got {err:?}");
}

// ---------------------------------------------------------------------------
// section E — the SPP schedule validation (verify::spp) end-to-end
// ---------------------------------------------------------------------------

// Fixture shape (mirrors tests/verify/spp.rs): the map loop
// `for (i = 0; i < 8; i++) dst[i] = src[i] * 2.0`, with an optional extra
// body instruction so a W/W pair or a call can be scheduled.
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
/// The optional extra body instruction (a second store, or a call).
const EXTRA: InstId = InstId(14);
const CALLEE: ValueId = ValueId(20);
const HEADER: BlockId = BlockId(1);
const BODY: BlockId = BlockId(2);

/// The map loop, optionally with a second store to `dst` (`extra_store`) or a
/// call in the body (`extra_call`). The body order is
/// `LOAD, [CALL|STORE2], MUL, STORE, IV_NEXT`.
fn loop_with(extra: Option<PcOp>) -> PcssaFunction {
    let mut f = PcssaFunction::new(BlockId(0));
    f.blocks.insert(
        BlockId(0),
        vec![iid(0), iid(1), iid(2), iid(3), iid(4), iid(5), iid(6), iid(7)],
    );
    f.insts.insert(iid(0), PcOp::Const { val: PcConst::Int(0) }); // v1: i = 0
    f.insts.insert(iid(1), PcOp::Const { val: PcConst::Int(8) }); // v2: n = 8
    f.insts.insert(iid(2), PcOp::Const { val: PcConst::Float(2.0) }); // v3
    f.insts.insert(iid(3), PcOp::Const { val: PcConst::Int(1) }); // v4: stride
    f.insts.insert(iid(4), PcOp::AllocArray { len: N }); // v5: src
    f.insts.insert(iid(5), PcOp::AllocArray { len: N }); // v6: dst
    f.insts.insert(iid(6), PcOp::TypedArrayKind { arr: SRC, kind: "F64" }); // v7
    f.insts.insert(iid(7), PcOp::TypedArrayKind { arr: DST, kind: "F64" }); // v8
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
    // header: φ(i) at v9, the loop condition at v10.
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
    // body: load, [extra], multiply, store, increment.
    let mut body = vec![LOAD];
    if let Some(op) = extra {
        f.insts.insert(iid(14), op);
        body.push(iid(14));
    }
    body.extend([MUL, STORE, IV_NEXT]);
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
    f.blocks.insert(BlockId(3), vec![iid(13)]);
    f.insts.insert(iid(13), PcOp::Return { val: None });
    f.terminators
        .insert(BlockId(3), Terminator::Return { value: None });
    f
}

/// A second store to `dst` in the body: `LOAD, EXTRA, MUL, STORE, IV_NEXT`.
fn waW_loop() -> PcssaFunction {
    loop_with(Some(PcOp::TypedArrayStore {
        arr: DST,
        idx: IV,
        val: ValueId(11),
    }))
}

/// A call in the body: `LOAD, EXTRA, MUL, STORE, IV_NEXT`.
fn call_loop() -> PcssaFunction {
    loop_with(Some(PcOp::Call {
        callee: CALLEE,
        args: vec![ValueId(11)],
    }))
}

fn src_access() -> MemoryAccess {
    MemoryAccess { buffer: BufferId(0), array: SRC, index: IV, write: false }
}
fn dst_access() -> MemoryAccess {
    MemoryAccess { buffer: BufferId(1), array: DST, index: IV, write: true }
}

fn request(effects: Vec<(InstId, EffectClass)>) -> SPPRequest {
    SPPRequest {
        world_id: WorldId(1),
        loop_id: LoopId(1),
        header: HEADER,
        domain: vec![(IV, RangeProof { lo: 0, hi: 7 })],
        induction_vars: vec![AffineRelation { var: IV, stride: 1, base: 0 }],
        accesses: vec![src_access(), dst_access()],
        alias_classes: vec![],
        effects,
        types: vec![(SRC, TypeTag::F64), (DST, TypeTag::F64)],
        buffers: vec![
            BufferDesc { id: BufferId(0), elem: TypeTag::F64, len: Some(8), detachable: false },
            BufferDesc { id: BufferId(1), elem: TypeTag::F64, len: Some(8), detachable: false },
        ],
        numeric_contract: NumericContract {
            strict_fp: true,
            no_reassoc: true,
            no_fma_contraction: true,
        },
        cpu_caps: CpuCaps { avx2: true, avx512: false, neon: false },
        budgets: Budgets { max_code_size: 4096, max_compile_ms: 100, max_unroll: 4 },
        established_facts: vec![FactId(1), FactId(2), FactId(3), FactId(4), FactId(5)],
        profile_hints: BTreeMap::new(),
    }
}

/// The facts JX-IR established for the loop (the accesses are proven, so the
/// typed-array ops refine to non-throwing, non-reentrant memory ops).
fn facts() -> HashMap<GrammarFactId, Fact> {
    let mut m = HashMap::new();
    m.insert(GrammarFactId(1), Fact::NonNull(SRC));
    m.insert(GrammarFactId(2), Fact::NonNull(DST));
    m.insert(GrammarFactId(3), Fact::ExactInteger(IV));
    m.insert(GrammarFactId(4), Fact::IntRange(IV, 0, 7));
    m.insert(GrammarFactId(5), Fact::InBounds(IV, 0, 8));
    m
}

/// A schedule-only accepted result (no vectorization, no relations): the
/// schedule gate is what is under test.
fn schedule_result(order: Vec<InstId>) -> SPPResult {
    SPPResult {
        transform: TransformId(1),
        accepted: true,
        schedule: Some(Schedule { order }),
        vectorization: None,
        unroll_tile: None,
        parallel: None,
        transformed_relations: vec![],
        required_facts: vec![],
        witnesses: vec![],
        metadata: BTreeMap::new(),
        rejection_reasons: vec![],
    }
}

fn known() -> HashSet<TransformId> {
    HashSet::from([TransformId(1)])
}

fn verify(
    func: &PcssaFunction,
    req: &SPPRequest,
    res: &SPPResult,
    facts: &HashMap<GrammarFactId, Fact>,
) -> Result<(), SppVerifyError> {
    verify_spp_result(func, req, res, facts, &[HEADER, BODY], &known())
}

/// The request for the WAW loop: the region holds TWO writes to `dst`, and
/// the request must declare the complete access inventory (duplicates
/// counted — two identical stores are two observable instructions).
fn request_waw() -> SPPRequest {
    let mut req = request(vec![
        (LOAD, EffectClass::Read),
        (STORE, EffectClass::Write),
        (EXTRA, EffectClass::Write),
    ]);
    req.accesses.push(dst_access());
    req
}

#[test]
fn schedule_commuting_two_writes_to_one_array_is_rejected() {
    // The body stores to `dst` twice; the schedule moves the second store
    // ahead of the first. Both accesses are proven (the facts refine them to
    // plain memory ops), so the only thing that can stop the WAW reorder is
    // the commute rule itself. (In today's op model a typed-array store also
    // *reads* its array, so the W/R clause already blocks this pair; the new
    // W/W clause is the fail-closed guarantee for write-only footprints, and
    // section A isolates it directly.)
    let f = waW_loop();
    let req = request_waw();
    let identity = schedule_result(vec![CMP, LOAD, EXTRA, MUL, STORE, IV_NEXT]);
    // Control: the identity schedule is admitted.
    assert_eq!(verify(&f, &req, &identity, &facts()), Ok(()));
    // The WAW reorder is rejected.
    let swapped = schedule_result(vec![CMP, LOAD, STORE, EXTRA, MUL, IV_NEXT]);
    let err = verify(&f, &req, &swapped, &facts()).unwrap_err();
    assert!(
        matches!(err, SppVerifyError::UnsafeReorder { before: STORE, after: EXTRA }),
        "two writes to one array must not commute, got {err:?}"
    );
}

#[test]
fn schedule_commuting_a_call_across_an_access_is_rejected() {
    // A call has no callee summary the verifier may trust: its effect is the
    // top effect (may throw, may run user code, touches everything), so it
    // never commutes — not with arithmetic, and not with a proven store.
    let f = call_loop();
    let req = request(vec![(LOAD, EffectClass::Read), (STORE, EffectClass::Write)]);
    let identity = schedule_result(vec![CMP, LOAD, EXTRA, MUL, STORE, IV_NEXT]);
    assert_eq!(verify(&f, &req, &identity, &facts()), Ok(()));
    // Call moved after the multiply.
    let err = verify(
        &f,
        &req,
        &schedule_result(vec![CMP, LOAD, MUL, EXTRA, STORE, IV_NEXT]),
        &facts(),
    )
    .unwrap_err();
    assert!(
        matches!(err, SppVerifyError::UnsafeReorder { before: MUL, after: EXTRA }),
        "a call must not commute with arithmetic, got {err:?}"
    );
    // Call moved after the (proven) store.
    let err = verify(
        &f,
        &req,
        &schedule_result(vec![CMP, LOAD, STORE, MUL, EXTRA, IV_NEXT]),
        &facts(),
    )
    .unwrap_err();
    assert!(
        matches!(err, SppVerifyError::UnsafeReorder { before: STORE, after: EXTRA }),
        "a call must not commute with a proven store, got {err:?}"
    );
}

#[test]
fn request_understating_a_calls_effects_is_rejected() {
    // Claiming a call is pure (i.e. asserting a callee summary that does not
    // exist) is an understated effect.
    let f = call_loop();
    let req = request(vec![
        (LOAD, EffectClass::Read),
        (STORE, EffectClass::Write),
        (EXTRA, EffectClass::Pure),
    ]);
    let err = verify(&f, &req, &schedule_result(vec![CMP, LOAD, EXTRA, MUL, STORE, IV_NEXT]), &facts())
        .unwrap_err();
    assert!(
        matches!(err, SppVerifyError::EffectUnderstated { inst: EXTRA }),
        "got {err:?}"
    );
    // Claiming it merely reads is still a lie (a call may throw).
    let req_read = request(vec![
        (LOAD, EffectClass::Read),
        (STORE, EffectClass::Write),
        (EXTRA, EffectClass::Read),
    ]);
    let err = verify(
        &f,
        &req_read,
        &schedule_result(vec![CMP, LOAD, EXTRA, MUL, STORE, IV_NEXT]),
        &facts(),
    )
    .unwrap_err();
    assert!(
        matches!(err, SppVerifyError::EffectUnderstated { inst: EXTRA }),
        "got {err:?}"
    );
}

#[test]
fn schedule_reordering_a_proven_store_past_pure_arithmetic_is_admitted() {
    // Precision control: a store and the (pure) induction increment commute,
    // so the schedule gate still admits honest reorders — the stricter
    // commute rule did not disable scheduling.
    let f = loop_with(None);
    let req = request(vec![(LOAD, EffectClass::Read), (STORE, EffectClass::Write)]);
    let res = schedule_result(vec![CMP, LOAD, MUL, IV_NEXT, STORE]);
    assert_eq!(verify(&f, &req, &res, &facts()), Ok(()));
}

// ---------------------------------------------------------------------------
// section F — the NoAlias witness checker stays fail-closed
// ---------------------------------------------------------------------------

fn witness_ctx(insts: &[(InstId, PcOp)], defs: &[(ValueId, InstId)]) -> PcssaFunction {
    let mut f = PcssaFunction::new(BlockId(0));
    f.blocks.insert(BlockId(0), insts.iter().map(|(i, _)| *i).collect());
    for (i, op) in insts {
        f.insts.insert(*i, op.clone());
    }
    f.terminators.insert(BlockId(0), Terminator::Return { value: None });
    for (v, i) in defs {
        f.value_defs.insert(*v, ValueDefinition::Instruction(*i));
    }
    f
}

#[test]
fn no_alias_witness_rejects_every_unprovable_subject() {
    // Parameters, φ-nodes, call results, property loads, element loads, raw
    // loads and heap (string) constants may all denote the same object.
    let cases: Vec<PcOp> = vec![
        PcOp::Param { idx: 0 },
        PcOp::Phi { operands: vec![vid(50)] },
        PcOp::Call { callee: vid(50), args: vec![] },
        PcOp::GetProp { obj: vid(50), key: vid(51) },
        PcOp::LoadElem { arr: vid(50), idx: vid(51) },
        PcOp::TypedArrayLoad { arr: vid(50), idx: vid(51) },
        PcOp::Load { addr: vid(50), offset: 0 },
        PcOp::Const { val: PcConst::Str("x".into()) },
    ];
    for op in &cases {
        let f = witness_ctx(
            &[(iid(0), op.clone()), (iid(1), PcOp::Alloc { size: vid(9) })],
            &[(vid(1), iid(0)), (vid(2), iid(1))],
        );
        let effects: HashMap<InstId, EffectSummary> = HashMap::new();
        let doms = DominatorTree::new();
        let ctx = WitnessContext::new(&f, &effects, &doms);
        assert!(
            matches!(
                check_no_alias(&Fact::NoAlias(vid(1), vid(2)), &ctx),
                Err(WitnessError::NotWitnessed { .. })
            ),
            "subject defined by {op:?} must not be witnessed as non-aliasing"
        );
    }
    // Two string literals may be the same interned object.
    let f = witness_ctx(
        &[
            (iid(0), PcOp::Const { val: PcConst::Str("x".into()) }),
            (iid(1), PcOp::Const { val: PcConst::Str("x".into()) }),
        ],
        &[(vid(1), iid(0)), (vid(2), iid(1))],
    );
    let effects: HashMap<InstId, EffectSummary> = HashMap::new();
    let doms = DominatorTree::new();
    let ctx = WitnessContext::new(&f, &effects, &doms);
    assert!(matches!(
        check_no_alias(&Fact::NoAlias(vid(1), vid(2)), &ctx),
        Err(WitnessError::NotWitnessed { .. })
    ));
}

#[test]
fn no_alias_witness_admits_only_proved_disjoint_pairs() {
    let effects: HashMap<InstId, EffectSummary> = HashMap::new();
    let doms = DominatorTree::new();
    // Two distinct allocations never alias.
    let f = witness_ctx(
        &[
            (iid(0), PcOp::Alloc { size: vid(9) }),
            (iid(1), PcOp::AllocArray { len: vid(9) }),
        ],
        &[(vid(1), iid(0)), (vid(2), iid(1))],
    );
    let ctx = WitnessContext::new(&f, &effects, &doms);
    assert!(check_no_alias(&Fact::NoAlias(vid(1), vid(2)), &ctx).is_ok());
    // Two non-heap constants never alias.
    let f2 = witness_ctx(
        &[
            (iid(0), PcOp::Const { val: PcConst::Int(1) }),
            (iid(1), PcOp::Const { val: PcConst::Null }),
        ],
        &[(vid(1), iid(0)), (vid(2), iid(1))],
    );
    let ctx2 = WitnessContext::new(&f2, &effects, &doms);
    assert!(check_no_alias(&Fact::NoAlias(vid(1), vid(2)), &ctx2).is_ok());
    // Self-alias is malformed; one defining instruction for two values is a
    // contradiction.
    assert!(matches!(
        check_no_alias(&Fact::NoAlias(vid(1), vid(1)), &ctx),
        Err(WitnessError::Malformed { .. })
    ));
    let f3 = witness_ctx(
        &[(iid(0), PcOp::Alloc { size: vid(9) })],
        &[(vid(1), iid(0)), (vid(2), iid(0))],
    );
    let ctx3 = WitnessContext::new(&f3, &effects, &doms);
    assert!(matches!(
        check_no_alias(&Fact::NoAlias(vid(1), vid(2)), &ctx3),
        Err(WitnessError::Contradicted { .. })
    ));
}