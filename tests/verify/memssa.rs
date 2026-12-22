//! Independent-verifier integration tests for the MemorySSA overlay
//! (`src/ir/pcssa/memory.rs`; BASELINE Phase 4.1 / 4.4, findings F1 and F3).
//!
//! The overlay proposes a virtual memory-dependence graph; this checker
//! disposes. It never re-runs the builder: it re-derives the events from the
//! ops through its own category table, re-derives the reaching definitions
//! as a monotone set-valued worklist fixpoint, and cross-checks every use,
//! every φ operand against the live predecessor edges, every def-use chain
//! and every fact the overlay leaned on.
//!
//! What must hold:
//!
//! 1. **Sound** — a use reads the version that actually reaches it, across
//!    straight-line code, diamonds and loops (loop-carried memory φ-nodes
//!    included). An observable call, a missing effect summary and an
//!    unmodeled op are all `Top` clobbers that kill every tracked location
//!    (finding F1: a callback return can consume a stale assumption).
//! 2. **Fail closed** — an alias query answers `MayAlias` unless the two
//!    locations are categorically disjoint or an *admitted* `Fact::NoAlias`
//!    covers the two bases. A forged fact is rejected by the witness checker
//!    and never reaches the query.
//! 3. **Not over-admitting** — a stale use, a dropped event, a tampered φ
//!    operand, a missing φ, a broken def-use chain and a force-admitted
//!    forged fact are all rejected by [`verify_memory_ssa`].

use std::collections::{BTreeMap, HashMap};

use jx_ir::backend::mssa::{PcssaFunctionView, PcssaOp};
use jx_ir::ir::facts::grammar::Fact;
use jx_ir::ir::pcssa::block::Terminator;
use jx_ir::ir::pcssa::cfg::Cfg;
use jx_ir::ir::pcssa::edge::{EdgeKind, EdgeOrigin};
use jx_ir::ir::pcssa::effects::{EffectSummary, Location};
use jx_ir::ir::pcssa::ids::{BlockId, InstId, ValueId};
use jx_ir::ir::pcssa::memory::{
    apply_memory_fault, build_memory_ssa, verify_memory_ssa, AliasVerdict, FactSet, MayAliasReason,
    MemLoc, MemorySsaFault, MemVersionKind, MemorySsaError, NoAliasBasis,
};
use jx_ir::ir::pcssa::ops::{PcConst, PcOp};
use jx_ir::ir::pcssa::value::ValueDefinition;
use jx_ir::verify::PcssaFunction;

fn vid(n: u32) -> ValueId {
    ValueId(n)
}
fn iid(n: u32) -> InstId {
    InstId(n)
}
fn blk(n: u32) -> BlockId {
    BlockId(n)
}

// ---------------------------------------------------------------------------
// A tiny PC-SSA image builder. Integration tests cannot use the lib's
// `cfg(test)` fixtures, so the images are built here — the same discipline
// `tests/verify/facts.rs` uses.
// ---------------------------------------------------------------------------

struct Img {
    f: PcssaFunction,
    cfg: Cfg,
}

impl Img {
    fn new() -> Self {
        Self {
            f: PcssaFunction::new(blk(0)),
            cfg: Cfg::new(),
        }
    }

    fn block(mut self, b: BlockId) -> Self {
        let id = self.cfg.add_block();
        assert_eq!(id, b, "blocks must be added in ascending order");
        self.f.blocks.entry(b).or_default();
        self
    }

    fn inst(mut self, b: BlockId, inst: InstId, op: PcOp, result: ValueId) -> Self {
        self.f.insts.insert(inst, op);
        self.f.blocks.entry(b).or_default().push(inst);
        self.f
            .value_defs
            .insert(result, ValueDefinition::Instruction(inst));
        self
    }

    /// An instruction with no result value.
    fn inst_void(mut self, b: BlockId, inst: InstId, op: PcOp) -> Self {
        self.f.insts.insert(inst, op);
        self.f.blocks.entry(b).or_default().push(inst);
        self
    }

    fn term(mut self, b: BlockId, t: Terminator) -> Self {
        self.f.terminators.insert(b, t);
        self
    }

    fn param(mut self, v: ValueId, idx: u32) -> Self {
        self.f
            .value_defs
            .insert(v, ValueDefinition::Parameter(jx_ir::ir::pcssa::ids::ParamId(idx)));
        self
    }

    fn edge(mut self, from: BlockId, to: BlockId) -> Self {
        self.cfg
            .add_edge(
                from,
                to,
                jx_ir::ir::pcssa::edge::EdgeKind::Normal,
                jx_ir::ir::pcssa::edge::EdgeOrigin::BlockExit,
            )
            .expect("add_edge");
        self
    }

    fn build(self) -> (PcssaFunction, Cfg) {
        (self.f, self.cfg)
    }
}

fn no_effects() -> HashMap<InstId, EffectSummary> {
    HashMap::new()
}

fn no_facts() -> FactSet {
    FactSet::new()
}

/// The `ObjectAllFields` location of a freshly allocated object.
fn obj_fields(v: ValueId) -> MemLoc {
    MemLoc::ObjectAllFields { base: v }
}

/// The `ObjectField` location at `offset` of `base`.
fn field(base: ValueId, offset: u32) -> MemLoc {
    MemLoc::ObjectField { base, offset }
}

// ---------------------------------------------------------------------------
// 1. Soundness: the version a use reads is the version that reaches it
// ---------------------------------------------------------------------------

#[test]
fn straight_line_store_then_load_depends_on_the_store() {
    // b0: o = Alloc; v = Const 2; Store(o, 0, v); r = Load(o, 0); Return r
    let (f, cfg) = Img::new()
        .block(blk(0))
        .inst(blk(0), iid(0), PcOp::Alloc { size: vid(9) }, vid(1))
        .inst(blk(0), iid(1), PcOp::Const { val: PcConst::Int(2) }, vid(2))
        .inst_void(blk(0), iid(2), PcOp::Store { addr: vid(1), offset: 0, val: vid(2) })
        .inst(blk(0), iid(3), PcOp::Load { addr: vid(1), offset: 0 }, vid(3))
        .term(blk(0), Terminator::Return { value: Some(vid(3)) })
        .build();

    let ov = build_memory_ssa(&f, &cfg, &no_effects(), &no_facts());
    verify_memory_ssa(&f, &cfg, &no_effects(), &no_facts(), &ov).expect("overlay verifies");

    let loc = field(vid(1), 0);
    // The load reads the version the store defined, not the entry state.
    let before = ov.version_at(iid(3), &loc).expect("a version reaches the load");
    assert_eq!(
        ov.version(before).map(|v| v.kind),
        Some(MemVersionKind::Def(iid(2))),
        "the load must observe the store"
    );
    assert!(ov.depends_on(iid(3), iid(2)), "load depends on the store");
    assert!(!ov.depends_on(iid(3), iid(0)), "load does not depend on the alloc");
    assert!(ov.clobbers(iid(2), &loc), "the store writes the field");
    assert_eq!(ov.stats().defs, 2, "two memory defs: the alloc and the store");
    assert_eq!(ov.stats().uses, 1, "one memory use (the load)");
    assert_eq!(ov.stats().phis, 0, "no join in a single block");
    assert!(ov.stats().converged, "a single-block function converges at once");
}

#[test]
fn a_store_between_two_loads_splits_their_versions() {
    // b0: o = Alloc; a = Load(o,0); v = Const 2; Store(o,0,v); b = Load(o,0); Return b
    //
    // The query "does the second load observe the store?" must be yes, and the
    // first load must *not* be retroactively re-pointed at it: each use reads
    // the version that reaches *it*.
    let (f, cfg) = Img::new()
        .block(blk(0))
        .inst(blk(0), iid(0), PcOp::Alloc { size: vid(9) }, vid(1))
        .inst(blk(0), iid(1), PcOp::Load { addr: vid(1), offset: 0 }, vid(2))
        .inst(blk(0), iid(2), PcOp::Const { val: PcConst::Int(2) }, vid(3))
        .inst_void(blk(0), iid(3), PcOp::Store { addr: vid(1), offset: 0, val: vid(3) })
        .inst(blk(0), iid(4), PcOp::Load { addr: vid(1), offset: 0 }, vid(4))
        .term(blk(0), Terminator::Return { value: Some(vid(4)) })
        .build();

    let ov = build_memory_ssa(&f, &cfg, &no_effects(), &no_facts());
    verify_memory_ssa(&f, &cfg, &no_effects(), &no_facts(), &ov).expect("overlay verifies");

    let loc = field(vid(1), 0);
    let first = ov.version_at(iid(1), &loc).expect("a version reaches the first load");
    let second = ov.version_at(iid(4), &loc).expect("a version reaches the second load");
    assert_ne!(first, second, "the store splits the two loads' versions");
    assert_eq!(
        ov.version(first).map(|v| v.kind),
        Some(MemVersionKind::Def(iid(0))),
        "the first load observes the alloc (nothing else ran)"
    );
    assert_eq!(
        ov.version(second).map(|v| v.kind),
        Some(MemVersionKind::Def(iid(3))),
        "the second load observes the store"
    );
    assert!(!ov.depends_on(iid(1), iid(3)), "the first load predates the store");
    assert!(ov.depends_on(iid(4), iid(3)), "the second load observes the store");
    assert_eq!(ov.stats().uses, 2, "two memory uses");
}

#[test]
fn a_diamond_join_gets_a_memory_phi_with_one_operand_per_edge() {
    // b0: Store(o,0,c); CondBranch p -> b1 | b2
    // b1: Store(o,0,c2); Jump b3
    // b2: Jump b3
    // b3: r = Load(o,0); Return r
    let (f, cfg) = Img::new()
        .block(blk(0))
        .block(blk(1))
        .block(blk(2))
        .block(blk(3))
        .inst(blk(0), iid(0), PcOp::Const { val: PcConst::Int(1) }, vid(2))
        .inst_void(blk(0), iid(1), PcOp::Store { addr: vid(1), offset: 0, val: vid(2) })
        .term(blk(0), Terminator::CondBranch { cond: vid(3), then: blk(1), r#else: blk(2) })
        .inst(blk(1), iid(2), PcOp::Const { val: PcConst::Int(7) }, vid(4))
        .inst_void(blk(1), iid(3), PcOp::Store { addr: vid(1), offset: 0, val: vid(4) })
        .term(blk(1), Terminator::Jump { target: blk(3) })
        .term(blk(2), Terminator::Jump { target: blk(3) })
        .inst(blk(3), iid(4), PcOp::Load { addr: vid(1), offset: 0 }, vid(5))
        .term(blk(3), Terminator::Return { value: Some(vid(5)) })
        .param(vid(1), 0)
        .param(vid(3), 1)
        .edge(blk(0), blk(1))
        .edge(blk(0), blk(2))
        .edge(blk(1), blk(3))
        .edge(blk(2), blk(3))
        .build();

    let ov = build_memory_ssa(&f, &cfg, &no_effects(), &no_facts());
    verify_memory_ssa(&f, &cfg, &no_effects(), &no_facts(), &ov).expect("overlay verifies");

    assert_eq!(ov.stats().phis, 1, "one memory φ at the join");
    let phi = ov.phis().values().next().expect("the join φ");
    assert_eq!(phi.block, blk(3));
    assert_eq!(phi.loc, field(vid(1), 0));
    assert_eq!(phi.operands.len(), 2, "one operand per live predecessor edge");
    // The φ is what the join block's load reads.
    let v = ov.version_at(iid(4), &phi.loc).expect("version at the load");
    assert_eq!(ov.version(v).map(|x| x.kind), Some(MemVersionKind::Phi(phi.id)));
    // Through the φ the load depends on both stores.
    assert!(ov.depends_on(iid(4), iid(1)));
    assert!(ov.depends_on(iid(4), iid(3)));
}

#[test]
fn a_loop_carries_the_memory_dependence_through_the_header_phi() {
    // b0: Jump b1
    // b1 (header): r = Load(o,0); CondBranch p -> b2 | b3
    // b2 (body):    Store(o,0,c); Jump b1        <- latch
    // b3:           Return r
    let (f, cfg) = Img::new()
        .block(blk(0))
        .block(blk(1))
        .block(blk(2))
        .block(blk(3))
        .term(blk(0), Terminator::Jump { target: blk(1) })
        .inst(blk(1), iid(0), PcOp::Load { addr: vid(1), offset: 0 }, vid(2))
        .term(blk(1), Terminator::CondBranch { cond: vid(3), then: blk(2), r#else: blk(3) })
        .inst(blk(2), iid(1), PcOp::Const { val: PcConst::Int(5) }, vid(4))
        .inst_void(blk(2), iid(2), PcOp::Store { addr: vid(1), offset: 0, val: vid(4) })
        .term(blk(2), Terminator::Jump { target: blk(1) })
        .term(blk(3), Terminator::Return { value: Some(vid(2)) })
        .param(vid(1), 0)
        .param(vid(3), 1)
        .edge(blk(0), blk(1))
        .edge(blk(1), blk(2))
        .edge(blk(2), blk(1))
        .edge(blk(1), blk(3))
        .build();

    let ov = build_memory_ssa(&f, &cfg, &no_effects(), &no_facts());
    verify_memory_ssa(&f, &cfg, &no_effects(), &no_facts(), &ov).expect("overlay verifies");

    let loc = field(vid(1), 0);
    assert_eq!(ov.stats().phis, 1, "the loop header needs a memory φ");
    let phi = ov.phis().values().next().expect("the header φ");
    assert_eq!(phi.block, blk(1), "the φ lives at the loop header");
    assert_eq!(phi.operands.len(), 2, "entry edge + latch edge");
    // The header's load reads the φ, and through it depends on the body store:
    // this is the loop-carried memory dependence a single RPO pass would miss.
    let v = ov.version_at(iid(0), &loc).expect("version at the header load");
    assert_eq!(ov.version(v).map(|x| x.kind), Some(MemVersionKind::Phi(phi.id)));
    assert!(
        ov.depends_on(iid(0), iid(2)),
        "the header load depends on the body store through the φ"
    );
    assert!(ov.stats().converged);
}

// ---------------------------------------------------------------------------
// 2. Fail closed: unknown effects clobber everything (finding F1 / C1)
// ---------------------------------------------------------------------------

#[test]
fn an_observable_call_clobbers_every_tracked_location() {
    // b0: Store(o,0,c); f = Call(callee); r = Load(o,0); Return r
    let mut effects = HashMap::new();
    let mut call = EffectSummary::pure();
    call.may_call_user_code = true;
    call.may_throw = true;
    // The callee *claims* it only touches another object — irrelevant: an
    // observable call can run arbitrary code.
    call.reads.insert(Location::Field(vid(9), 0));
    call.writes.insert(Location::Field(vid(9), 0));
    effects.insert(iid(2), call);

    let (f, cfg) = Img::new()
        .block(blk(0))
        .inst(blk(0), iid(0), PcOp::Const { val: PcConst::Int(1) }, vid(2))
        .inst_void(blk(0), iid(1), PcOp::Store { addr: vid(1), offset: 0, val: vid(2) })
        .inst(blk(0), iid(2), PcOp::Call { callee: vid(8), args: vec![] }, vid(3))
        .inst(blk(0), iid(3), PcOp::Load { addr: vid(1), offset: 0 }, vid(4))
        .term(blk(0), Terminator::Return { value: Some(vid(4)) })
        .param(vid(1), 0)
        .param(vid(8), 1)
        .param(vid(9), 2)
        .build();

    let ov = build_memory_ssa(&f, &cfg, &effects, &no_facts());
    verify_memory_ssa(&f, &cfg, &effects, &no_facts(), &ov).expect("overlay verifies");

    assert!(ov.is_top_clobber(iid(2)), "an observable call is a Top clobber");
    assert!(
        ov.depends_on(iid(3), iid(2)),
        "the load after the call depends on the call"
    );
    assert!(
        !ov.depends_on(iid(3), iid(1)),
        "the store before the call is killed by the clobber"
    );
    assert_eq!(ov.stats().top_clobbers, 1);
}

#[test]
fn a_call_with_no_effect_summary_clobbers_everything() {
    let (f, cfg) = Img::new()
        .block(blk(0))
        .inst_void(blk(0), iid(0), PcOp::Store { addr: vid(1), offset: 0, val: vid(2) })
        .inst(blk(0), iid(1), PcOp::Call { callee: vid(8), args: vec![] }, vid(3))
        .inst(blk(0), iid(2), PcOp::Load { addr: vid(1), offset: 0 }, vid(4))
        .term(blk(0), Terminator::Return { value: Some(vid(4)) })
        .param(vid(1), 0)
        .param(vid(2), 1)
        .param(vid(8), 2)
        .build();

    let ov = build_memory_ssa(&f, &cfg, &no_effects(), &no_facts());
    verify_memory_ssa(&f, &cfg, &no_effects(), &no_facts(), &ov).expect("overlay verifies");

    assert!(ov.is_top_clobber(iid(1)), "no summary means the top effect");
    assert!(ov.depends_on(iid(2), iid(1)));
    assert!(!ov.depends_on(iid(2), iid(0)));
}

#[test]
fn a_non_observable_call_with_a_precise_write_set_clobbers_only_that_set() {
    // b0: o = Alloc; o2 = Alloc; Store(o,0,c); f = Call (writes only Field(o2,0));
    //     a = Load(o,0); b = Load(o2,0); Return a
    //
    // `NoAlias(o, o2)` is witnessed (two distinct allocations), so the call's
    // write to `o2` cannot be observed through `o`. Without that fact the
    // overlay would (correctly) clobber both.
    let mut effects = HashMap::new();
    let mut call = EffectSummary::pure();
    call.may_throw = true;
    call.reads.insert(Location::Field(vid(2), 0));
    call.writes.insert(Location::Field(vid(2), 0));
    effects.insert(iid(4), call);

    let (f, cfg) = Img::new()
        .block(blk(0))
        .inst(blk(0), iid(0), PcOp::Alloc { size: vid(9) }, vid(1))
        .inst(blk(0), iid(1), PcOp::Alloc { size: vid(9) }, vid(2))
        .inst(blk(0), iid(2), PcOp::Const { val: PcConst::Int(1) }, vid(3))
        .inst_void(blk(0), iid(3), PcOp::Store { addr: vid(1), offset: 0, val: vid(3) })
        .inst(blk(0), iid(4), PcOp::Call { callee: vid(8), args: vec![] }, vid(4))
        .inst(blk(0), iid(5), PcOp::Load { addr: vid(1), offset: 0 }, vid(5))
        .inst(blk(0), iid(6), PcOp::Load { addr: vid(2), offset: 0 }, vid(6))
        .term(blk(0), Terminator::Return { value: Some(vid(5)) })
        .param(vid(8), 0)
        .param(vid(9), 1)
        .build();

    let facts = FactSet::admit_all(&[Fact::NoAlias(vid(1), vid(2))], &f, &cfg, &effects);
    assert_eq!(facts.rejected().len(), 0, "two allocations are witnessed");

    let ov = build_memory_ssa(&f, &cfg, &effects, &facts);
    verify_memory_ssa(&f, &cfg, &effects, &facts, &ov).expect("overlay verifies");

    assert!(!ov.is_top_clobber(iid(4)), "a precise, unobservable call is not Top");
    // The untouched field still observes the store.
    assert!(ov.depends_on(iid(5), iid(3)), "the untouched field keeps its def");
    assert!(!ov.depends_on(iid(5), iid(4)));
    // The written field observes the call.
    assert!(ov.depends_on(iid(6), iid(4)), "the written field observes the call");
    assert!(!ov.depends_on(iid(6), iid(3)));
}

#[test]
fn without_the_no_alias_fact_the_same_call_clobbers_both_objects() {
    // The identical shape, but with no facts: the overlay must fail closed and
    // make the load of `o` depend on the call too. This is the difference a
    // witnessed fact makes — and why a forged one must never be admitted.
    let mut effects = HashMap::new();
    let mut call = EffectSummary::pure();
    call.may_throw = true;
    call.reads.insert(Location::Field(vid(2), 0));
    call.writes.insert(Location::Field(vid(2), 0));
    effects.insert(iid(4), call);

    let (f, cfg) = Img::new()
        .block(blk(0))
        .inst(blk(0), iid(0), PcOp::Alloc { size: vid(9) }, vid(1))
        .inst(blk(0), iid(1), PcOp::Alloc { size: vid(9) }, vid(2))
        .inst(blk(0), iid(2), PcOp::Const { val: PcConst::Int(1) }, vid(3))
        .inst_void(blk(0), iid(3), PcOp::Store { addr: vid(1), offset: 0, val: vid(3) })
        .inst(blk(0), iid(4), PcOp::Call { callee: vid(8), args: vec![] }, vid(4))
        .inst(blk(0), iid(5), PcOp::Load { addr: vid(1), offset: 0 }, vid(5))
        .inst(blk(0), iid(6), PcOp::Load { addr: vid(2), offset: 0 }, vid(6))
        .term(blk(0), Terminator::Return { value: Some(vid(5)) })
        .param(vid(8), 0)
        .param(vid(9), 1)
        .build();

    let ov = build_memory_ssa(&f, &cfg, &effects, &no_facts());
    verify_memory_ssa(&f, &cfg, &effects, &no_facts(), &ov).expect("overlay verifies");

    assert!(ov.depends_on(iid(5), iid(4)), "no fact: the call clobbers both");
    assert!(!ov.depends_on(iid(5), iid(3)));
    assert!(ov.depends_on(iid(6), iid(4)));
    assert!(!ov.depends_on(iid(6), iid(3)));
    // And the query agrees.
    assert_eq!(
        ov.alias_verdict(&field(vid(1), 0), &field(vid(2), 0)),
        AliasVerdict::MayAlias(MayAliasReason::UnknownBase)
    );
}

#[test]
fn an_admitted_memory_dependence_free_op_is_not_a_clobber() {
    // b0: Store(o,0,c); k = Const 3 (pure, MemoryDependenceFree); r = Load(o,0)
    let mut effects = HashMap::new();
    // The witness checker needs a summary for the *subject* instruction, and
    // an empty one: a pure op has no reads and no writes.
    effects.insert(iid(2), EffectSummary::pure());

    let (f, cfg) = Img::new()
        .block(blk(0))
        .inst(blk(0), iid(0), PcOp::Const { val: PcConst::Int(1) }, vid(2))
        .inst_void(blk(0), iid(1), PcOp::Store { addr: vid(1), offset: 0, val: vid(2) })
        .inst(blk(0), iid(2), PcOp::Const { val: PcConst::Int(3) }, vid(3))
        .inst(blk(0), iid(3), PcOp::Load { addr: vid(1), offset: 0 }, vid(4))
        .term(blk(0), Terminator::Return { value: Some(vid(4)) })
        .param(vid(1), 0)
        .build();

    let facts = FactSet::admit_all(
        &[Fact::MemoryDependenceFree(iid(2))],
        &f,
        &cfg,
        &effects,
    );
    assert_eq!(facts.rejected().len(), 0, "the pure const is witnessed");

    let ov = build_memory_ssa(&f, &cfg, &effects, &facts);
    verify_memory_ssa(&f, &cfg, &effects, &facts, &ov).expect("overlay verifies");

    assert!(!ov.is_top_clobber(iid(2)), "a dependence-free op clobbers nothing");
    assert!(ov.depends_on(iid(3), iid(1)), "the store still reaches the load");
    assert_eq!(ov.stats().defs, 1);
}

// ---------------------------------------------------------------------------
// 3. Alias queries are answered from established facts only (finding F3)
// ---------------------------------------------------------------------------

#[test]
fn categorically_disjoint_locations_need_no_fact() {
    let (f, cfg) = Img::new()
        .block(blk(0))
        .inst(blk(0), iid(0), PcOp::Const { val: PcConst::Int(1) }, vid(2))
        .inst_void(blk(0), iid(1), PcOp::Store { addr: vid(1), offset: 0, val: vid(2) })
        .inst(blk(0), iid(2), PcOp::Load { addr: vid(1), offset: 8 }, vid(3))
        .term(blk(0), Terminator::Return { value: Some(vid(3)) })
        .param(vid(1), 0)
        .build();

    let ov = build_memory_ssa(&f, &cfg, &no_effects(), &no_facts());

    // Different offsets of one object are disjoint with no fact at all.
    assert_eq!(
        ov.alias_verdict(&field(vid(1), 0), &field(vid(1), 8)),
        AliasVerdict::NoAlias(NoAliasBasis::DistinctLocations)
    );
    // The bump allocator's state word is a different universe.
    assert_eq!(
        ov.alias_verdict(&MemLoc::BumpState, &field(vid(1), 0)),
        AliasVerdict::NoAlias(NoAliasBasis::DistinctLocations)
    );
    // Distinct global slots are disjoint; the "all globals" bucket is not.
    assert_eq!(
        ov.alias_verdict(&MemLoc::Global { slot: 1 }, &MemLoc::Global { slot: 2 }),
        AliasVerdict::NoAlias(NoAliasBasis::DistinctLocations)
    );
    assert!(ov
        .alias_verdict(&MemLoc::Global { slot: 1 }, &MemLoc::Global { slot: jx_ir::ir::pcssa::memory::GLOBAL_ALL })
        .is_no_alias()
        == false);
    // The same location obviously may alias.
    assert_eq!(
        ov.alias_verdict(&field(vid(1), 0), &field(vid(1), 0)),
        AliasVerdict::MayAlias(MayAliasReason::SameLocation)
    );
    // An opaque location (no base to reason about) fails closed.
    assert_eq!(
        ov.alias_verdict(&MemLoc::Top, &field(vid(1), 0)),
        AliasVerdict::MayAlias(MayAliasReason::OpaqueLocation)
    );
    // Two different bases with no fact: unknown, so may-alias.
    assert_eq!(
        ov.alias_verdict(&field(vid(1), 0), &field(vid(7), 0)),
        AliasVerdict::MayAlias(MayAliasReason::UnknownBase)
    );
}

#[test]
fn an_admitted_no_alias_fact_sharpens_the_query() {
    // b0: a = Alloc; b = Alloc; Return a
    let (f, cfg) = Img::new()
        .block(blk(0))
        .inst(blk(0), iid(0), PcOp::Alloc { size: vid(9) }, vid(1))
        .inst(blk(0), iid(1), PcOp::Alloc { size: vid(9) }, vid(2))
        .inst(blk(0), iid(2), PcOp::Load { addr: vid(1), offset: 0 }, vid(3))
        .term(blk(0), Terminator::Return { value: Some(vid(3)) })
        .param(vid(9), 0)
        .build();

    let facts = FactSet::admit_all(&[Fact::NoAlias(vid(1), vid(2))], &f, &cfg, &no_effects());
    assert_eq!(facts.rejected().len(), 0, "two distinct allocations are witnessed");
    assert!(facts.no_alias(vid(1), vid(2)));
    // The relation is symmetric.
    assert!(facts.no_alias(vid(2), vid(1)));

    let ov = build_memory_ssa(&f, &cfg, &no_effects(), &facts);
    verify_memory_ssa(&f, &cfg, &no_effects(), &facts, &ov).expect("overlay verifies");

    assert_eq!(
        ov.alias_verdict(&field(vid(1), 0), &field(vid(2), 0)),
        AliasVerdict::NoAlias(NoAliasBasis::WitnessedFact { a: vid(1), b: vid(2) })
    );
    assert_eq!(
        ov.alias_verdict(&obj_fields(vid(1)), &obj_fields(vid(2))),
        AliasVerdict::NoAlias(NoAliasBasis::WitnessedFact { a: vid(1), b: vid(2) })
    );
    // A third allocation is not covered by the fact.
    assert_eq!(
        ov.alias_verdict(&field(vid(1), 0), &field(vid(7), 0)),
        AliasVerdict::MayAlias(MayAliasReason::UnknownBase)
    );
}

#[test]
fn a_forged_no_alias_fact_never_reaches_the_query() {
    // Two loads: nothing proves their results are distinct objects.
    let (f, cfg) = Img::new()
        .block(blk(0))
        .inst(blk(0), iid(0), PcOp::Load { addr: vid(9), offset: 0 }, vid(1))
        .inst(blk(0), iid(1), PcOp::Load { addr: vid(9), offset: 8 }, vid(2))
        .inst(blk(0), iid(2), PcOp::Load { addr: vid(1), offset: 0 }, vid(3))
        .term(blk(0), Terminator::Return { value: Some(vid(3)) })
        .param(vid(9), 0)
        .build();

    let forged = Fact::NoAlias(vid(1), vid(2));
    let facts = FactSet::admit_all(&[forged.clone()], &f, &cfg, &no_effects());

    assert_eq!(facts.admitted().len(), 0, "the forged fact is not admitted");
    assert_eq!(facts.rejected().len(), 1, "and it is recorded as rejected");
    assert!(!facts.no_alias(vid(1), vid(2)));

    let ov = build_memory_ssa(&f, &cfg, &no_effects(), &facts);
    verify_memory_ssa(&f, &cfg, &no_effects(), &facts, &ov).expect("overlay verifies");

    // The query fails closed: two different bases, no proof.
    assert_eq!(
        ov.alias_verdict(&field(vid(1), 0), &field(vid(2), 0)),
        AliasVerdict::MayAlias(MayAliasReason::UnknownBase)
    );
}

#[test]
fn a_force_admitted_forged_fact_is_rejected_by_the_verifier() {
    // The same forged fact, but smuggled past the witness checker by calling
    // `FactSet::admit` directly. The overlay would answer `NoAlias`; the
    // independent verifier must refuse the overlay anyway.
    let (f, cfg) = Img::new()
        .block(blk(0))
        .inst(blk(0), iid(0), PcOp::Load { addr: vid(9), offset: 0 }, vid(1))
        .inst(blk(0), iid(1), PcOp::Load { addr: vid(9), offset: 8 }, vid(2))
        .inst(blk(0), iid(2), PcOp::Load { addr: vid(1), offset: 0 }, vid(3))
        .term(blk(0), Terminator::Return { value: Some(vid(3)) })
        .param(vid(9), 0)
        .build();

    let mut facts = FactSet::new();
    facts.admit(&Fact::NoAlias(vid(1), vid(2)));

    let ov = build_memory_ssa(&f, &cfg, &no_effects(), &facts);
    // The overlay itself is (wrongly) confident.
    assert!(ov
        .alias_verdict(&field(vid(1), 0), &field(vid(2), 0))
        .is_no_alias());
    // The verifier is not.
    let err = verify_memory_ssa(&f, &cfg, &no_effects(), &facts, &ov)
        .expect_err("a force-admitted forged fact must be rejected");
    assert!(
        matches!(err, MemorySsaError::FactNotAdmitted { .. }),
        "got {err}"
    );
}

// ---------------------------------------------------------------------------
// 4. Adversarial: a tampered overlay must be rejected (finding F3)
// ---------------------------------------------------------------------------

/// The straight-line shape the fault-injection tests tamper with:
/// `b0: o = Alloc; v = Const 2; Store(o,0,v); r = Load(o,0); Return r`.
fn tamper_target() -> (PcssaFunction, Cfg) {
    Img::new()
        .block(blk(0))
        .inst(blk(0), iid(0), PcOp::Alloc { size: vid(9) }, vid(1))
        .inst(blk(0), iid(1), PcOp::Const { val: PcConst::Int(2) }, vid(2))
        .inst_void(blk(0), iid(2), PcOp::Store { addr: vid(1), offset: 0, val: vid(2) })
        .inst(blk(0), iid(3), PcOp::Load { addr: vid(1), offset: 0 }, vid(3))
        .term(blk(0), Terminator::Return { value: Some(vid(3)) })
        .param(vid(9), 0)
        .build()
}

/// The loop shape the φ-fault tests tamper with.
fn loop_target() -> (PcssaFunction, Cfg) {
    Img::new()
        .block(blk(0))
        .block(blk(1))
        .block(blk(2))
        .block(blk(3))
        .term(blk(0), Terminator::Jump { target: blk(1) })
        .inst(blk(1), iid(0), PcOp::Load { addr: vid(1), offset: 0 }, vid(2))
        .term(
            blk(1),
            Terminator::CondBranch { cond: vid(3), then: blk(2), r#else: blk(3) },
        )
        .inst(blk(2), iid(1), PcOp::Const { val: PcConst::Int(5) }, vid(4))
        .inst_void(blk(2), iid(2), PcOp::Store { addr: vid(1), offset: 0, val: vid(4) })
        .term(blk(2), Terminator::Jump { target: blk(1) })
        .term(blk(3), Terminator::Return { value: Some(vid(2)) })
        .param(vid(1), 0)
        .param(vid(3), 1)
        .edge(blk(0), blk(1))
        .edge(blk(1), blk(2))
        .edge(blk(2), blk(1))
        .edge(blk(1), blk(3))
        .build()
}

#[test]
fn a_stale_use_is_rejected() {
    // Point the load at the entry version: it now "observes" a state from
    // before the store. The independent reaching set disagrees.
    let (f, cfg) = tamper_target();
    let ov0 = build_memory_ssa(&f, &cfg, &no_effects(), &no_facts());
    let mut ov = ov0.clone();
    let use_id = ov.uses()[0].id;
    apply_memory_fault(&mut ov, MemorySsaFault::StaleUse(use_id));
    let err = verify_memory_ssa(&f, &cfg, &no_effects(), &no_facts(), &ov)
        .expect_err("a stale use must be rejected");
    assert!(
        matches!(
            err,
            MemorySsaError::StaleVersion { .. } | MemorySsaError::VersionNotDominating { .. }
        ),
        "got {err}"
    );
}

#[test]
fn a_dropped_event_is_rejected() {
    // Remove the store's memory event: the overlay now claims a def it cannot
    // justify from the op.
    let (f, cfg) = tamper_target();
    let ov0 = build_memory_ssa(&f, &cfg, &no_effects(), &no_facts());
    let mut ov = ov0.clone();
    apply_memory_fault(&mut ov, MemorySsaFault::DropEvent(iid(2)));
    let err = verify_memory_ssa(&f, &cfg, &no_effects(), &no_facts(), &ov)
        .expect_err("a dropped event must be rejected");
    assert!(
        matches!(
            err,
            MemorySsaError::MissingEvent { .. }
                | MemorySsaError::UntrackedLocation { .. }
                | MemorySsaError::StaleVersion { .. }
        ),
        "got {err}"
    );
}

#[test]
fn a_broken_def_use_chain_is_rejected() {
    let (f, cfg) = tamper_target();
    let ov0 = build_memory_ssa(&f, &cfg, &no_effects(), &no_facts());
    let use_id = ov0.uses()[0].id;
    let mut ov = ov0;
    apply_memory_fault(&mut ov, MemorySsaFault::DropUseFromChain(use_id));
    let err = verify_memory_ssa(&f, &cfg, &no_effects(), &no_facts(), &ov)
        .expect_err("a broken def-use chain must be rejected");
    assert!(
        matches!(err, MemorySsaError::DefUseChainMismatch { .. }),
        "got {err}"
    );
}

#[test]
fn a_stale_phi_operand_is_rejected() {
    // The loop header's φ claims the latch edge carries the entry state, so
    // the header load would ignore the body store.
    let (f, cfg) = loop_target();
    let ov0 = build_memory_ssa(&f, &cfg, &no_effects(), &no_facts());
    let mut ov = ov0.clone();
    let (phi, edge) = {
        let p = ov.phis().values().next().expect("the header φ");
        // The latch edge is the one whose source is the body block.
        let e = *p.operands.keys().max().expect("an operand");
        (p.id, e)
    };
    apply_memory_fault(&mut ov, MemorySsaFault::StalePhiOperand { phi, edge });
    let err = verify_memory_ssa(&f, &cfg, &no_effects(), &no_facts(), &ov)
        .expect_err("a stale φ operand must be rejected");
    assert!(
        matches!(
            err,
            MemorySsaError::PhiOperandMismatch { .. } | MemorySsaError::StaleVersion { .. }
        ),
        "got {err}"
    );
}

#[test]
fn a_dropped_phi_operand_is_rejected() {
    let (f, cfg) = loop_target();
    let ov0 = build_memory_ssa(&f, &cfg, &no_effects(), &no_facts());
    let mut ov = ov0.clone();
    let (phi, edge) = {
        let p = ov.phis().values().next().expect("the header φ");
        let e = *p.operands.keys().max().expect("an operand");
        (p.id, e)
    };
    apply_memory_fault(&mut ov, MemorySsaFault::DropPhiOperand { phi, edge });
    let err = verify_memory_ssa(&f, &cfg, &no_effects(), &no_facts(), &ov)
        .expect_err("a dropped φ operand must be rejected");
    assert!(
        matches!(err, MemorySsaError::PhiMissingOperand { .. }),
        "got {err}"
    );
}

#[test]
fn a_dropped_phi_is_rejected() {
    // Remove the header φ entirely: the loop-carried dependence disappears
    // and the header load reads the entry state.
    let (f, cfg) = loop_target();
    let ov0 = build_memory_ssa(&f, &cfg, &no_effects(), &no_facts());
    let mut ov = ov0.clone();
    let phi = ov.phis().values().next().expect("the header φ").id;
    apply_memory_fault(&mut ov, MemorySsaFault::DropPhi(phi));
    let err = verify_memory_ssa(&f, &cfg, &no_effects(), &no_facts(), &ov)
        .expect_err("a dropped φ must be rejected");
    assert!(
        matches!(
            err,
            MemorySsaError::MissingPhi { .. }
                | MemorySsaError::StaleVersion { .. }
                | MemorySsaError::PhiNotDominating { .. }
        ),
        "got {err}"
    );
}

#[test]
fn an_unconverged_overlay_is_rejected() {
    // `stats.converged` is the builder's own convergence witness; the
    // verifier refuses to reason about an overlay that never stabilised.
    let (f, cfg) = tamper_target();
    let ov0 = build_memory_ssa(&f, &cfg, &no_effects(), &no_facts());
    let mut ov = ov0;
    apply_memory_fault(&mut ov, MemorySsaFault::MarkUnconverged);
    let err = verify_memory_ssa(&f, &cfg, &no_effects(), &no_facts(), &ov)
        .expect_err("an unconverged overlay must be rejected");
    assert!(matches!(err, MemorySsaError::NotConverged { .. }), "got {err}");
}

/// The array shape the invented-use test tampers with.
fn array_target() -> (PcssaFunction, Cfg) {
    Img::new()
        .block(blk(0))
        .inst(blk(0), iid(0), PcOp::AllocArray { len: vid(9) }, vid(1))
        .inst(blk(0), iid(1), PcOp::ArrayLength { arr: vid(1) }, vid(2))
        .inst(blk(0), iid(2), PcOp::Const { val: PcConst::Int(2) }, vid(3))
        .inst_void(
            blk(0),
            iid(3),
            PcOp::StoreElem {
                arr: vid(1),
                idx: vid(4),
                val: vid(3),
            },
        )
        .inst(
            blk(0),
            iid(4),
            PcOp::LoadElem {
                arr: vid(1),
                idx: vid(4),
            },
            vid(5),
        )
        .term(blk(0), Terminator::Return { value: Some(vid(5)) })
        .param(vid(9), 0)
        .param(vid(4), 1)
        .build()
}

#[test]
fn a_use_the_instruction_does_not_read_is_rejected() {
    // Record a use of `ArrayLength` on the element load, which reads only the
    // elements: the overlay claims a dependence the op cannot produce.
    let (f, cfg) = array_target();
    let ov0 = build_memory_ssa(&f, &cfg, &no_effects(), &no_facts());
    // Sanity: the length really is a tracked location here.
    assert!(
        ov0.locations().contains(&MemLoc::ArrayLength { base: vid(1) }),
        "the length read must be tracked"
    );
    let mut ov = ov0;
    apply_memory_fault(
        &mut ov,
        MemorySsaFault::InventUse {
            inst: iid(4),
            loc: MemLoc::ArrayLength { base: vid(1) },
        },
    );
    let err = verify_memory_ssa(&f, &cfg, &no_effects(), &no_facts(), &ov)
        .expect_err("a use the instruction does not read must be rejected");
    assert!(
        matches!(err, MemorySsaError::UseNotReadByInst { .. }),
        "got {err}"
    );
}

// ---------------------------------------------------------------------------
// 5. Query cost on real kernels (small)
// ---------------------------------------------------------------------------

/// The semantic op the overlay models, for a machine-level view op.
///
/// Total and conservative: only the ops the overlay has a category for are
/// translated; everything else is `PcOp::Other`, which the overlay (and the
/// independent verifier) treat as an unmodeled op and fail closed on.
fn semantic_op(op: &PcssaOp) -> PcOp {
    match op {
        PcssaOp::RawLoad { addr, offset, .. } => PcOp::Load {
            addr: *addr,
            offset: *offset,
        },
        PcssaOp::RawStore {
            addr, offset, val, ..
        } => PcOp::Store {
            addr: *addr,
            offset: *offset,
            val: *val,
        },
        PcssaOp::Alloc { .. } => PcOp::Alloc { size: ValueId(0) },
        PcssaOp::Call { target, args, .. } => PcOp::Call {
            callee: *target,
            args: args.clone(),
        },
        PcssaOp::DirectCall { args, .. } | PcssaOp::HelperCall { args, .. } => PcOp::Call {
            callee: ValueId(0),
            args: args.clone(),
        },
        _ => PcOp::Other,
    }
}

fn remap_terminator(t: &Terminator, at: impl Fn(BlockId) -> BlockId) -> Terminator {
    match t {
        Terminator::Jump { target } => Terminator::Jump { target: at(*target) },
        Terminator::CondBranch { cond, then, r#else } => Terminator::CondBranch {
            cond: *cond,
            then: at(*then),
            r#else: at(*r#else),
        },
        Terminator::Switch {
            disc,
            cases,
            default,
        } => Terminator::Switch {
            disc: *disc,
            cases: cases.iter().map(|(k, b)| (*k, at(*b))).collect(),
            default: at(*default),
        },
        Terminator::Return { value } => Terminator::Return { value: *value },
        Terminator::Throw { value } => Terminator::Throw { value: *value },
        Terminator::TryEnter {
            body,
            catch,
            finally,
        } => Terminator::TryEnter {
            body: at(*body),
            catch: at(*catch),
            finally: finally.map(at),
        },
        Terminator::Unreachable => Terminator::Unreachable,
    }
}

/// A lowered bytecode view as the `(PcssaFunction, Cfg)` pair the overlay eats.
///
/// The lowering drops unreachable bytecode blocks, so the view's block ids have
/// gaps and are re-based onto a fresh `Cfg` here. Value φ-nodes are *not*
/// carried over: their operands are `EdgeId`-keyed and re-basing renumbers the
/// edges. The MemorySSA overlay never reads them — it derives its own memory
/// φs from the CFG — so nothing the overlay reasons about is lost.
fn view_to_image(view: &PcssaFunctionView) -> (PcssaFunction, Cfg) {
    let mut cfg = Cfg::new();
    let mut remap: BTreeMap<BlockId, BlockId> = BTreeMap::new();
    for b in view.blocks.keys() {
        let id = cfg.add_block();
        remap.insert(*b, id);
    }
    let at = |b: BlockId| remap.get(&b).copied().unwrap_or(b);

    let mut f = PcssaFunction::new(at(view.entry));
    for (b, insts) in &view.blocks {
        f.blocks.insert(at(*b), insts.clone());
    }
    for (i, inst) in &view.insts {
        f.insts.insert(*i, semantic_op(&inst.op));
    }
    for (b, t) in &view.terminators {
        f.terminators.insert(at(*b), remap_terminator(t, at));
    }
    f.value_defs = view.value_defs.clone();
    for (_, (src, dst)) in &view.edges {
        // A view whose edge targets a sealed block would be malformed; the
        // CFG is fresh here, so this cannot fire.
        cfg.add_edge(at(*src), at(*dst), EdgeKind::Normal, EdgeOrigin::BlockExit)
            .expect("a fresh CFG accepts every view edge");
    }
    (f, cfg)
}

/// Parse + lower `src` to the VM's bytecode, exactly as the driver does.
fn module_of(src: &str) -> jx_ir::vm::bytecode::BytecodeModule {
    let prog = jx_ir::frontend::parse(src).expect("parse");
    jx_ir::lower::BytecodeLowerer::lower_program(&prog)
        .expect("lower")
        .module
}

#[test]
fn kernel_query_cost_is_small() {
    // Drive the real bytecode → PC-SSA path, so the measurement is over
    // kernel-shaped code rather than a hand-built image.
    let sources = [
        ("fib", include_str!("../../bench/jx/fib.js")),
        ("mandelbrot", include_str!("../../bench/jx/mandelbrot.js")),
        ("spectral", include_str!("../../bench/jx/spectral.js")),
        ("fannkuch", include_str!("../../bench/jx/fannkuch.js")),
        ("nbody", include_str!("../../bench/jx/nbody.js")),
    ];
    let mut funcs = 0usize;
    let mut total_queries = 0u64;
    let mut total_ns = 0u64;
    let mut worst_ns = 0u64;
    for (name, src) in sources {
        let m = module_of(src);
        let views = jx_ir::lower::bytecode_to_pcssa::build_all_views(&m).expect("lower all views");
        for low in &views {
            let (f, cfg) = view_to_image(&low.view);
            // The overlay's side-tables are `HashMap`-keyed; the lowering
            // produces `BTreeMap` (deterministic iteration). Same content,
            // different container.
            let effects: HashMap<InstId, EffectSummary> =
                low.effects.iter().map(|(k, v)| (*k, v.clone())).collect();
            let facts = FactSet::admit_all(&[], &f, &cfg, &effects);
            let ov = build_memory_ssa(&f, &cfg, &effects, &facts);
            verify_memory_ssa(&f, &cfg, &effects, &facts, &ov)
                .unwrap_or_else(|e| panic!("{name}: overlay must verify: {e}"));
            let cost = ov.measure_query_cost(64);
            funcs += 1;
            total_queries += cost.queries;
            total_ns += cost.total_ns;
            worst_ns = worst_ns.max(cost.ns_per_query);
            // Every kernel function must converge, and the overlay must be
            // non-trivial (a kernel with no tracked location would make the
            // measurement meaningless).
            assert!(ov.stats().converged, "{name}: must converge");
            assert!(ov.stats().blocks > 0, "{name}: must have blocks");
            assert!(
                ov.stats().defs + ov.stats().uses > 0,
                "{name}: must have memory traffic"
            );
        }
    }
    assert!(funcs >= 5, "all five kernels must lower: got {funcs}");
    assert!(total_queries > 0, "at least one kernel produced queries");
    // A query is a couple of `MemLoc` comparisons plus a fact-set lookup:
    // sub-microsecond per query is the bar for an admission-gate check.
    let per_query_ns = total_ns as f64 / total_queries as f64;
    assert!(
        per_query_ns < 1_000.0,
        "alias query cost {per_query_ns:.1} ns/query is too high"
    );
    assert!(worst_ns < 1_000, "worst function: {worst_ns} ns/query");
    // The measurement itself (visible under `--nocapture`).
    println!(
        "memssa kernel query cost: {funcs} functions, {total_queries} queries, \
         {per_query_ns:.1} ns/query mean, {worst_ns} ns/query worst"
    );
}