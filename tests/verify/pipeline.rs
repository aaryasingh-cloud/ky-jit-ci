//! End-to-end opt-pipeline tests — BASELINE Phase 7 (FINAL.md §7), findings
//! F3 and F7.
//!
//! `opt::pipeline::run_pipeline` is the single runner that chains the
//! landed packages over one semantic PC-SSA image:
//!
//! ```text
//!   T1 numeric ──▶ T1-mem ──▶ T2 property ──▶ T3 calls ──▶ T4 escape ──▶ T5 loops
//! ```
//!
//! This file is the independent disposition of that runner. It builds one
//! hand-made image that carries a site for **every** pass — a typed-array
//! load, a property access on a parameter receiver, a witnessed call, a
//! promotable allocation beside an escaping one, and a two-level counted
//! nest — and then checks the three properties the runner promises:
//!
//! * **Order and completeness.** The passes run in the fixed order, each
//!   one accounts for every site it discovered, and the report says what it
//!   did. Nothing is silently dropped.
//! * **Soundness (F3).** A forged witness is refused by the *independent*
//!   replay, not trusted because the producer agreed with itself. Each pass's
//!   `reverify_*` entry point is driven directly with a hand-tampered report
//!   so the check is shown to be non-vacuous, and a forged T1 `InBounds`
//!   payload rolls T1 back without cascading into the later passes.
//! * **Budgets (F7).** Past the global budget the pass does not run at all
//!   and the generic path is what ships — a defined fallback, never a crash
//!   and never a partially-installed rewrite. The transform budget is a hard
//!   cap: a pass whose rewrites do not fit in what remains is rolled back
//!   whole, because a pass is adopted or refused as a unit.
//!
//! ## T1-mem and the kernel-shaped images
//!
//! T1-mem runs immediately after T1 numeric and is handed a view with the
//! instructions T1 already rewrote removed, so one instruction is never
//! rewritten twice. The kernel-shaped section at the end of this file feeds
//! counted typed-array loops through the whole runner and measures what
//! that split buys: when T1's report is refused **as a unit** — one
//! transform its independent checker will not license takes the whole pass
//! down — T1-mem re-examines the typed-array sites on their own and
//! installs the ones that are sound, re-deriving the established length
//! from the image rather than trusting any witness for it.
//!
//! ## The proof-gated emit stage over a staged image
//!
//! The last section drives the *carrying API* the emit stage is wired
//! through: `StagedFunction` publishes the witness tables and the
//! established fact families a stager established for one image, and
//! `run_proof_gated_emit_stage` hands them to the runner above. What is
//! pinned there is that the publication is not decorative — a staged image
//! *with* established facts is offered to the passes and the typed-memory
//! package fires on it, an image *without* them is skipped before any pass
//! sees it, a forged fact is rolled back with the pre-chain image kept, and
//! two runs of one image agree.
//!
//! ## Honest scope
//!
//! Real bytecode → PC-SSA lowering emits `PcssaInst`, not the semantic
//! `PcOp` these passes consume, so there is no end-to-end wiring yet: the
//! images below are hand-built, the same discipline `tests/verify/t5.rs`
//! uses. What is measured is the *runner's* behaviour over real pass
//! reports, not generated code.

use jx_ir::backend::mssa::{
    BinOp, ConstImm, CmpOp, MType, PcssaFunctionView, PcssaInst, PcssaOp,
};
use jx_ir::ir::facts::grammar::{Fact, FactId, FuncId};
use jx_ir::ir::pcssa::block::{Phi, PhiState, Terminator};
use jx_ir::ir::pcssa::cfg::Cfg;
use jx_ir::ir::pcssa::edge::{EdgeKind, EdgeOrigin};
use jx_ir::ir::pcssa::effects::{EffectSummary, Location, PropertyKey};
use jx_ir::ir::pcssa::facts_producer::ObjectModel;
use jx_ir::ir::pcssa::ids::{BlockId, ConstantId, EdgeId, InstId, ParamId, PhiId, ValueId};
use jx_ir::ir::pcssa::ops::{Guard, PcConst, PcOp, PcPropertyOp};
use jx_ir::ir::pcssa::spp_adapter::{
    conservative_vectorize, region_for, AffineRelation, RangeProof, SPPRequest,
};
use jx_ir::ir::pcssa::transform::IndependentVerifier;
use jx_ir::ir::pcssa::value::ValueDefinition;
use jx_ir::ir::summary::serialize::FunctionSummary;
use jx_ir::ir::summary::t3::{CallGraph, T3Profile};
use jx_ir::ir::summary::world::WorldState;
use jx_ir::ir::types::Type;
use jx_ir::opt::pipeline::{
    check_raw_ops_untouched, protected_insts, run_pipeline, run_spp_stage, reverify_t1_mem,
    reverify_t2, reverify_t3, reverify_t4, reverify_t5, spp_pipeline_requested, PassOutcome,
    PassResult, PipelineBudgets, PipelineInput, PipelineReport, WitnessTables, SPP_PIPELINE_ENV,
};
use jx_ir::opt::t1_mem::{
    build_fact_set as build_t1_mem_fact_set, discover_t1_mem_sites, run_t1_mem_pass, T1MemFunction,
    T1MemKind, T1MemReport, T1MemSite,
};
use jx_ir::opt::t1_numeric::T1Fact;
use jx_ir::opt::t1_pass::{discover_t1_sites, T1Function};
use jx_ir::opt::t2_property::{discover_t2_sites, run_t2_pass, T2Class, T2Function};
use jx_ir::opt::t3_calls::{generic_call_effects, T3Fact, T3Transform};
use jx_ir::opt::t3_pass::{discover_t3_sites, run_t3_pass, T3Function};
use jx_ir::opt::t4_escape::{
    discover_t4_sites, run_t4_pass, T4Function, T4PassReport, T4_MAX_PROMOTIONS, T4_MAX_ROUNDS,
};
use jx_ir::opt::t5_loop::{discover_nests, run_t5_pass, T5Config, T5Function};
use jx_ir::ssa::ShapeId;
use jx_ir::verify::PcssaFunction;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

// ---------------------------------------------------------------------------
// Ids
// ---------------------------------------------------------------------------

// Id helpers. `const` so the id plan below can be stated as constants.
const fn vid(n: u32) -> ValueId {
    ValueId(n)
}
const fn iid(n: u32) -> InstId {
    InstId(n)
}
const fn fid(n: u32) -> FuncId {
    FuncId(n)
}
const fn shape(n: u16) -> ShapeId {
    ShapeId(n)
}

// The combined image's id plan. The two-level nest (built by `nest_pieces`
// below) allocates `ValueId(1..=30)` and `InstId(0..=29)`; everything the
// other four passes consume lives in a disjoint high range so no id is
// shadowed. Pass discovery walks blocks in id order and instructions in
// block-list order, so high ids are safe.
const TA_BUF: ValueId = vid(13); // the nest's typed-array base (a parameter)
const TA_IDX: ValueId = vid(200); // the T1 site's index (a parameter)
const TA_OUT: ValueId = vid(201);
const TA_LOAD: InstId = iid(1000);

const CALLEE: ValueId = vid(202); // the T3 site's callee (a parameter)
const CALLEE_DEF: InstId = iid(1001);
const CALL: InstId = iid(1002);

const RECV: ValueId = vid(203); // the T2 site's receiver (a parameter)
const KEY: ValueId = vid(204);
const PROP_OUT: ValueId = vid(205);
const GETPROP: InstId = iid(1003);

const LOCAL_SIZE: ValueId = vid(210);
const LOCAL: ValueId = vid(211); // the promotable allocation
const LOCAL_A: ValueId = vid(212);
const LOCAL_B: ValueId = vid(213);
const LOCAL_FA: ValueId = vid(214);
const LOCAL_FB: ValueId = vid(215);
const LOCAL_SUM: ValueId = vid(216);

const ESC_SIZE: ValueId = vid(217);
const ESCAPING: ValueId = vid(218); // returned: it escapes

const LOCAL_SIZE_INST: InstId = iid(2000);
const LOCAL_ALLOC: InstId = iid(2001);
const LOCAL_A_INST: InstId = iid(2002);
const LOCAL_STORE_A: InstId = iid(2003);
const LOCAL_B_INST: InstId = iid(2004);
const LOCAL_STORE_B: InstId = iid(2005);
const LOCAL_LOAD_A: InstId = iid(2006);
const LOCAL_LOAD_B: InstId = iid(2007);
const LOCAL_SUM_INST: InstId = iid(2008);
const ESC_SIZE_INST: InstId = iid(2009);
const ESCAPING_ALLOC: InstId = iid(2010);

/// Block 8 — the nest's `after` block, which no loop analysis scans.
const AFTER: BlockId = BlockId(8);

// ---------------------------------------------------------------------------
// The two-level counted nest
//
// Block ids are allocated outermost-first as `h_k = 1+4k, b_k = 2+4k,
// l_k = 3+4k, x_k = 4+4k`, so every non-back edge of the innermost level
// points at a higher id — the precondition `check_block_order` states.
//
//   entry(0) ─▶ h1(1) ─▶ b1(2) ─▶ h2(4) ─▶ b2(5) ─▶ l2(6) ─┐
//                │          ▲        │                    │
//                │          └────────┼── x2(7) ─▶ l1(3) ─┘
//                └─▶ after(8)
// ---------------------------------------------------------------------------

/// One function image, in the pieces the passes consume.
struct Pieces {
    cfg: Cfg,
    insts: BTreeMap<InstId, PcOp>,
    inst_block: HashMap<InstId, BlockId>,
    value_inst: HashMap<ValueId, InstId>,
    effects: HashMap<InstId, EffectSummary>,
    /// block → its instruction list, in order. Mirrors
    /// `cfg.block(b).instructions`: `emit` writes both, so a discovery walk
    /// over either one sees the same program.
    blocks: BTreeMap<BlockId, Vec<InstId>>,
    /// block → its terminator. Mirrors `cfg.block(b).terminator`; `term`
    /// writes both, because `LoopFinder` reads the CFG.
    terms: BTreeMap<BlockId, Terminator>,
    next_value: u32,
    next_inst_id: u32,
}

impl Pieces {
    fn new() -> Self {
        Pieces {
            cfg: Cfg::new(),
            insts: BTreeMap::new(),
            inst_block: HashMap::new(),
            value_inst: HashMap::new(),
            effects: HashMap::new(),
            blocks: BTreeMap::new(),
            terms: BTreeMap::new(),
            next_value: 1,
            next_inst_id: 0,
        }
    }

    fn block(&mut self) -> BlockId {
        let b = self.cfg.add_block();
        self.blocks.entry(b).or_default();
        b
    }

    /// A dense value id, exactly as the landed nest builder allocates.
    fn value(&mut self) -> ValueId {
        let v = ValueId(self.next_value);
        self.next_value += 1;
        v
    }

    /// A dense instruction id.
    fn inst(&mut self) -> InstId {
        let i = InstId(self.next_inst_id);
        self.next_inst_id += 1;
        i
    }

    fn emit(&mut self, block: BlockId, op: PcOp, result: ValueId, eff: EffectSummary) -> InstId {
        let i = self.inst();
        self.insts.insert(i, op);
        self.inst_block.insert(i, block);
        self.value_inst.insert(result, i);
        self.effects.insert(i, eff);
        self.blocks.entry(block).or_default().push(i);
        self.cfg.block_mut(block).instructions.push(i);
        i
    }

    /// Emit at an explicit instruction id with an explicit result value.
    ///
    /// The combined image's id plan is stated as constants below, so the
    /// fixture and the assertions that name its sites cannot drift apart: a
    /// dense allocation would silently renumber them the moment an
    /// instruction is added anywhere earlier in the file.
    fn emit_at(
        &mut self,
        block: BlockId,
        inst: InstId,
        result: ValueId,
        op: PcOp,
        eff: EffectSummary,
    ) {
        assert!(
            self.insts.insert(inst, op).is_none(),
            "InstId({}) is allocated twice",
            inst.0
        );
        self.inst_block.insert(inst, block);
        self.value_inst.insert(result, inst);
        self.effects.insert(inst, eff);
        self.blocks.entry(block).or_default().push(inst);
        self.cfg.block_mut(block).instructions.push(inst);
        self.next_inst_id = self.next_inst_id.max(inst.0 + 1);
        self.next_value = self.next_value.max(result.0 + 1);
    }

    /// `emit_at` for an instruction with no result value.
    fn emit_void_at(&mut self, block: BlockId, inst: InstId, op: PcOp, eff: EffectSummary) {
        assert!(
            self.insts.insert(inst, op).is_none(),
            "InstId({}) is allocated twice",
            inst.0
        );
        self.inst_block.insert(inst, block);
        self.effects.insert(inst, eff);
        self.blocks.entry(block).or_default().push(inst);
        self.cfg.block_mut(block).instructions.push(inst);
        self.next_inst_id = self.next_inst_id.max(inst.0 + 1);
    }

    fn edge(&mut self, from: BlockId, to: BlockId) {
        self.cfg
            .add_edge(from, to, EdgeKind::Normal, EdgeOrigin::BlockExit)
            .expect("a live edge to an unsealed block");
    }

    fn term(&mut self, block: BlockId, t: Terminator) {
        self.terms.insert(block, t.clone());
        self.cfg.block_mut(block).terminator = Some(t);
    }
}

/// Build the two-level counted nest `i ∈ i0..i1`, `j ∈ 0..C` whose body is
/// `a[i*C+j] = 0; u = a[(i-1)*C+j]; a[i*C+j] = u + 1` — the canonical
/// propagatable shape, for which exactly one interchange is legal.
fn nest_pieces(i0: i64, i1: i64, c: i64) -> Pieces {
    let mut p = Pieces::new();
    let entry = p.block();
    let h1 = p.block();
    let b1 = p.block();
    let l1 = p.block();
    let h2 = p.block();
    let b2 = p.block();
    let l2 = p.block();
    let x2 = p.block();
    let after = p.block();

    // ---- level 1: i ∈ i0..i1, step 1 ------------------------------------
    let init1 = p.value();
    p.emit(
        entry,
        PcOp::Const {
            val: PcConst::Int(i0),
        },
        init1,
        EffectSummary::pure(),
    );
    let iv1 = p.value();
    let inc1 = p.value();
    let bound1 = p.value();
    let cond1 = p.value();
    p.emit(
        h1,
        PcOp::Phi {
            operands: vec![init1, inc1],
        },
        iv1,
        EffectSummary::pure(),
    );
    p.emit(
        h1,
        PcOp::Const {
            val: PcConst::Int(i1),
        },
        bound1,
        EffectSummary::pure(),
    );
    p.emit(
        h1,
        PcOp::Lt {
            a: iv1,
            b: bound1,
        },
        cond1,
        EffectSummary::pure(),
    );
    p.term(
        h1,
        Terminator::CondBranch {
            cond: cond1,
            then: b1,
            r#else: after,
        },
    );
    let step1 = p.value();
    p.emit(
        l1,
        PcOp::Const {
            val: PcConst::Int(1),
        },
        step1,
        EffectSummary::pure(),
    );
    p.emit(
        l1,
        PcOp::Add {
            a: iv1,
            b: step1,
        },
        inc1,
        EffectSummary::pure(),
    );
    p.term(l1, Terminator::Jump { target: h1 });

    // ---- level 2: j ∈ 0..C, step 1 (pre-header is b1) --------------------
    let init2 = p.value();
    p.emit(
        b1,
        PcOp::Const {
            val: PcConst::Int(0),
        },
        init2,
        EffectSummary::pure(),
    );
    let iv2 = p.value();
    let inc2 = p.value();
    let bound2 = p.value();
    let cond2 = p.value();
    p.emit(
        h2,
        PcOp::Phi {
            operands: vec![init2, inc2],
        },
        iv2,
        EffectSummary::pure(),
    );
    p.emit(
        h2,
        PcOp::Const {
            val: PcConst::Int(c),
        },
        bound2,
        EffectSummary::pure(),
    );
    p.emit(
        h2,
        PcOp::Lt {
            a: iv2,
            b: bound2,
        },
        cond2,
        EffectSummary::pure(),
    );
    p.term(
        h2,
        Terminator::CondBranch {
            cond: cond2,
            then: b2,
            r#else: x2,
        },
    );
    let step2 = p.value();
    p.emit(
        l2,
        PcOp::Const {
            val: PcConst::Int(1),
        },
        step2,
        EffectSummary::pure(),
    );
    p.emit(
        l2,
        PcOp::Add {
            a: iv2,
            b: step2,
        },
        inc2,
        EffectSummary::pure(),
    );
    p.term(l2, Terminator::Jump { target: h2 });

    // ---- the array base: a parameter, defined outside the nest ----------
    let arr = p.value();
    p.emit(
        entry,
        PcOp::Param { idx: 0 },
        arr,
        EffectSummary::pure(),
    );

    // ---- the body: a[i*C+j] = 0; u = a[(i-1)*C+j]; a[i*C+j] = u + 1 -------
    let c4 = p.value();
    p.emit(
        b2,
        PcOp::Const {
            val: PcConst::Int(c),
        },
        c4,
        EffectSummary::pure(),
    );
    let t = p.value();
    p.emit(
        b2,
        PcOp::Mul { a: iv1, b: c4 },
        t,
        EffectSummary::pure(),
    );
    let w = p.value();
    p.emit(b2, PcOp::Add { a: t, b: iv2 }, w, EffectSummary::pure());
    let zero = p.value();
    p.emit(
        b2,
        PcOp::Const {
            val: PcConst::Int(0),
        },
        zero,
        EffectSummary::pure(),
    );
    let _out0 = p.value();
    p.emit(
        b2,
        PcOp::TypedArrayStore {
            arr,
            idx: w,
            val: zero,
        },
        _out0,
        access_effects(arr, true),
    );
    let one = p.value();
    p.emit(
        b2,
        PcOp::Const {
            val: PcConst::Int(1),
        },
        one,
        EffectSummary::pure(),
    );
    let im1 = p.value();
    p.emit(
        b2,
        PcOp::Sub { a: iv1, b: one },
        im1,
        EffectSummary::pure(),
    );
    let cc = p.value();
    p.emit(
        b2,
        PcOp::Const {
            val: PcConst::Int(c),
        },
        cc,
        EffectSummary::pure(),
    );
    let t2v = p.value();
    p.emit(
        b2,
        PcOp::Mul { a: im1, b: cc },
        t2v,
        EffectSummary::pure(),
    );
    let r = p.value();
    p.emit(
        b2, PcOp::Add { a: t2v, b: iv2 }, r, EffectSummary::pure(),
    );
    let u = p.value();
    p.emit(
        b2,
        PcOp::TypedArrayLoad { arr, idx: r },
        u,
        access_effects(arr, false),
    );
    let one2 = p.value();
    p.emit(
        b2,
        PcOp::Const {
            val: PcConst::Int(1),
        },
        one2,
        EffectSummary::pure(),
    );
    let v = p.value();
    p.emit(
        b2, PcOp::Add { a: u, b: one2 }, v, EffectSummary::pure(),
    );
    let c4b = p.value();
    p.emit(
        b2,
        PcOp::Const {
            val: PcConst::Int(c),
        },
        c4b,
        EffectSummary::pure(),
    );
    let t3v = p.value();
    p.emit(
        b2,
        PcOp::Mul { a: iv1, b: c4b },
        t3v,
        EffectSummary::pure(),
    );
    let w2 = p.value();
    p.emit(
        b2, PcOp::Add { a: t3v, b: iv2 }, w2, EffectSummary::pure(),
    );
    let _out2 = p.value();
    p.emit(
        b2,
        PcOp::TypedArrayStore {
            arr,
            idx: w2,
            val: v,
        },
        _out2,
        access_effects(arr, true),
    );

    // ---- edges -----------------------------------------------------------
    p.edge(entry, h1);
    p.edge(h1, b1);
    p.edge(h1, after);
    p.edge(b1, h2);
    p.edge(h2, b2);
    p.edge(h2, x2);
    p.edge(b2, l2);
    p.edge(l2, h2);
    p.edge(x2, l1);
    p.edge(l1, h1);

    // Blocks the nest builder leaves open.
    p.term(x2, Terminator::Jump { target: l1 });
    p
}

/// Effects of a modelled element access on `base`: the memory of that base
/// and nothing else. A real pipeline only claims this with the backing/type
/// facts; the pass consumes what the caller supplies.
fn access_effects(base: ValueId, write: bool) -> EffectSummary {
    let mut e = EffectSummary::pure();
    if write {
        e.writes.insert(Location::Elements(base));
    } else {
        e.reads.insert(Location::Elements(base));
    }
    e
}

/// Generic effects of a property access: the receiver may be a proxy and the
/// key may name a getter.
fn property_effects(obj: ValueId) -> EffectSummary {
    let mut e = EffectSummary::pure();
    e.may_throw = true;
    e.may_call_user_code = true;
    e.may_reenter = true;
    e.reads.insert(Location::AllFields(obj));
    e.writes.insert(Location::AllFields(obj));
    e
}

/// Generic effects of a typed-array load: a detached buffer or a proxy-like
/// receiver may throw and may run user code.
fn ta_load_effects(base: ValueId) -> EffectSummary {
    let mut e = EffectSummary::pure();
    e.may_throw = true;
    e.may_call_user_code = true;
    e.reads.insert(Location::Elements(base));
    e
}

/// Generic effects of a typed-array store: a detached buffer may throw and
/// the store reads and writes the buffer's elements.
fn ta_store_effects(base: ValueId) -> EffectSummary {
    let mut e = EffectSummary::pure();
    e.may_throw = true;
    e.reads.insert(Location::Elements(base));
    e.writes.insert(Location::Elements(base));
    e
}

// ---------------------------------------------------------------------------
// The combined image
// ---------------------------------------------------------------------------

/// One function carrying a site for every pass:
///
/// | where | what | which pass |
/// |-------|------|-------------|
/// | block 0 | `TypedArrayLoad(arr, #200)` | T1 (raw load) |
/// | block 0 | `Call(callee, [ta])` | T3 (direct call) |
/// | block 0 | `GetProp(recv, #7)` | T2 (guarded) |
/// | block 8 | two-field `Alloc`, summed | T4 (promoted) |
/// | block 8 | three-field `Alloc`, returned | T4 (declined: escapes) |
/// | blocks 1–7 | two-level counted nest | T5 (interchange) |
///
/// Block 0's order is load-bearing: T3's F1 reentrancy scan walks the
/// instructions between the callee's definition and the call, so the
/// `may_reenter` property access must come *after* the call, and T2's
/// receiver is a parameter (no defining instruction) so its site is guarded
/// rather than specialized and never dirties a region.
fn combined_image() -> (PcssaFunction, Cfg, HashMap<InstId, EffectSummary>) {
    let mut p = nest_pieces(1, 5, 4);

    // ---- T1: a typed-array load with a parameter index -------------------
    p.emit_at(
        BlockId(0),
        TA_LOAD,
        TA_OUT,
        PcOp::TypedArrayLoad {
            arr: TA_BUF,
            idx: TA_IDX,
        },
        ta_load_effects(TA_BUF),
    );

    // ---- T3: the callee's definition, then the call ----------------------
    p.emit_at(
        BlockId(0),
        CALLEE_DEF,
        CALLEE,
        PcOp::Param { idx: 1 },
        EffectSummary::pure(),
    );
    p.emit_void_at(
        BlockId(0),
        CALL,
        PcOp::Call {
            callee: CALLEE,
            args: vec![TA_OUT],
        },
        generic_call_effects(),
    );

    // ---- T2: a property access on a parameter receiver -------------------
    p.emit_at(
        BlockId(0),
        GETPROP,
        PROP_OUT,
        PcOp::GetProp {
            obj: RECV,
            key: KEY,
        },
        property_effects(RECV),
    );

    // ---- T4: a promotable two-field object, and an escaping one ----------
    p.emit_at(
        AFTER,
        LOCAL_SIZE_INST,
        LOCAL_SIZE,
        PcOp::Const {
            val: PcConst::Int(24),
        },
        EffectSummary::pure(),
    );
    p.emit_at(
        AFTER,
        LOCAL_ALLOC,
        LOCAL,
        PcOp::Alloc { size: LOCAL_SIZE },
        EffectSummary::pure(),
    );
    p.emit_at(
        AFTER,
        LOCAL_A_INST,
        LOCAL_A,
        PcOp::Const {
            val: PcConst::Int(1),
        },
        EffectSummary::pure(),
    );
    p.emit_void_at(
        AFTER,
        LOCAL_STORE_A,
        PcOp::Store {
            addr: LOCAL,
            offset: 8,
            val: LOCAL_A,
        },
        EffectSummary::pure(),
    );
    p.emit_at(
        AFTER,
        LOCAL_B_INST,
        LOCAL_B,
        PcOp::Const {
            val: PcConst::Int(2),
        },
        EffectSummary::pure(),
    );
    p.emit_void_at(
        AFTER,
        LOCAL_STORE_B,
        PcOp::Store {
            addr: LOCAL,
            offset: 16,
            val: LOCAL_B,
        },
        EffectSummary::pure(),
    );
    p.emit_at(
        AFTER,
        LOCAL_LOAD_A,
        LOCAL_FA,
        PcOp::Load {
            addr: LOCAL,
            offset: 8,
        },
        EffectSummary::pure(),
    );
    p.emit_at(
        AFTER,
        LOCAL_LOAD_B,
        LOCAL_FB,
        PcOp::Load {
            addr: LOCAL,
            offset: 16,
        },
        EffectSummary::pure(),
    );
    p.emit_at(
        AFTER,
        LOCAL_SUM_INST,
        LOCAL_SUM,
        PcOp::Add {
            a: LOCAL_FA,
            b: LOCAL_FB,
        },
        EffectSummary::pure(),
    );
    p.emit_at(
        AFTER,
        ESC_SIZE_INST,
        ESC_SIZE,
        PcOp::Const {
            val: PcConst::Int(32),
        },
        EffectSummary::pure(),
    );
    p.emit_at(
        AFTER,
        ESCAPING_ALLOC,
        ESCAPING,
        PcOp::Alloc { size: ESC_SIZE },
        EffectSummary::pure(),
    );

    // ---- terminators the nest builder leaves open ------------------------
    p.term(BlockId(0), Terminator::Jump { target: BlockId(1) });
    p.term(
        AFTER,
        Terminator::Return {
            value: Some(ESCAPING),
        },
    );

    to_function(p)
}

/// Convert the pieces into the `PcssaFunction` the pipeline consumes.
fn to_function(p: Pieces) -> (PcssaFunction, Cfg, HashMap<InstId, EffectSummary>) {
    let mut f = PcssaFunction::new(BlockId(0));
    f.blocks = p.blocks;
    f.insts = p.insts;
    f.terminators = p.terms;
    for (&v, &i) in &p.value_inst {
        f.value_defs.insert(v, ValueDefinition::Instruction(i));
    }
    // Parameters: every value the fixture reads but no instruction defines.
    // `verify::escape::verify_promotion` refuses a use with no registry
    // entry, so these must be present — and a parameter dominates the entry,
    // which is exactly what the dominance check assumes.
    f.value_defs
        .entry(TA_IDX)
        .or_insert(ValueDefinition::Parameter(ParamId(2)));
    f.value_defs
        .entry(CALLEE)
        .or_insert(ValueDefinition::Parameter(ParamId(1)));
    f.value_defs
        .entry(RECV)
        .or_insert(ValueDefinition::Parameter(ParamId(3)));
    f.value_defs
        .entry(KEY)
        .or_insert(ValueDefinition::Parameter(ParamId(4)));
    (f, p.cfg, p.effects)
}

// ---------------------------------------------------------------------------
// The witness tables
// ---------------------------------------------------------------------------

/// The shape-registry knowledge T2 consumes: the parameter receiver
/// (`RECV`) has shape 42 with one own data property at static key 7 (slot
/// offset 16) and prototype chain `[42, 0]`.
fn t2_model() -> ObjectModel {
    ObjectModel::new()
        .with_shape(RECV, shape(42))
        .with_own_props(RECV, vec![PropertyKey::Static(7)])
        .with_proto_chain(RECV, vec![shape(42), shape(0)])
}

/// The C3 proof-package ids for the four facts T2 establishes for `RECV`.
/// A fact with no id cannot be serialized, so the artifact must not claim it.
fn t2_fact_ids() -> HashMap<Fact, FactId> {
    HashMap::from([
        (Fact::NonNull(RECV), FactId(1)),
        (Fact::ShapeFact(RECV, shape(42)), FactId(2)),
        (
            Fact::OwnDataProperty(RECV, PropertyKey::Static(7)),
            FactId(3),
        ),
        (
            Fact::PrototypeFact(RECV, vec![shape(42), shape(0)]),
            FactId(4),
        ),
    ])
}

/// The modelled integer interval every arithmetic operand of the hand-built
/// image lives in. Wide enough to cover the nest's index arithmetic and the
/// block-8 field sum, narrow enough that every derived result — including all
/// four multiplication corners — still fits in `i32`, so an unboxing is exact
/// rather than a silent wrap.
const MODELLED_INT_RANGE: (i64, i64) = (-1024, 1024);

/// The T1 witnesses for the typed-array load: the receiver is exactly a
/// `Float64Array` with stable, pinned backing, and the index is an exact
/// integer in `[0, 99]` licensed by the half-open payload `[0, 100)`.
fn ta_facts() -> HashSet<T1Fact> {
    [
        T1Fact::NonNull(TA_BUF),
        T1Fact::TypedArrayKind(TA_BUF, "Float64Array"),
        // The one legal derivation the pass performs (`TypedArrayKind` is the
        // exact-type claim in another shape). It reaches the transform's fact
        // list, so it must be nameable too.
        T1Fact::ExactType(TA_BUF, "Float64Array"),
        T1Fact::StableBacking(TA_BUF),
        T1Fact::GcPin(TA_BUF),
        T1Fact::ExactInteger(TA_IDX),
        T1Fact::IntRange(TA_IDX, 0, 99),
        // Half-open: the inclusive interval [0, 99] is licensed by [0, 100).
        T1Fact::InBounds(TA_IDX, 0, 100),
        T1Fact::NoByteOffsetOverflow(TA_BUF, TA_IDX, 8),
    ]
    .into_iter()
    .collect()
}

/// An exact-integer witness and a bounded range for every operand of every
/// integer-arithmetic op in `func`.
///
/// This is what makes the pass's proposals *honest* rather than merely
/// accepted: `check_t1_facts` only asks that **some** exact-integer/range pair
/// exists anywhere in the fact set before it proposes an `IntArithUnbox`, so
/// the typed-array witnesses alone would license a proposal on every `Add` in
/// the nest — and the independent checker, which requires the pair on the
/// op's *real* operands, would then refuse the whole pass. Supplying the pair
/// per operand is the only way the two agree, and it is what a real producer
/// establishes for a counted loop over integer-valued elements.
///
/// The walk is derived from the image, so it cannot drift from it: an op added
/// to the fixture is witnessed automatically.
fn int_arith_witnesses(func: &PcssaFunction) -> HashSet<T1Fact> {
    let mut facts = HashSet::new();
    for op in func.insts.values() {
        let (a, b) = match op {
            PcOp::Add { a, b }
            | PcOp::Sub { a, b }
            | PcOp::Mul { a, b }
            | PcOp::CheckedAdd { a, b }
            | PcOp::CheckedMul { a, b } => (*a, *b),
            _ => continue,
        };
        for v in [a, b] {
            facts.insert(T1Fact::ExactInteger(v));
            facts.insert(T1Fact::IntRange(
                v,
                MODELLED_INT_RANGE.0,
                MODELLED_INT_RANGE.1,
            ));
        }
    }
    facts
}

/// The complete T1 witness set for `func`.
fn t1_facts(func: &PcssaFunction) -> HashSet<T1Fact> {
    let mut f = ta_facts();
    f.extend(int_arith_witnesses(func));
    f
}

/// A complete `T1Fact` → `FactId` map: every fact the pass can record must be
/// nameable, or the C3/F6 packaging gate refuses the artifact. Derived from
/// the same set the pass works with, so no relied-on witness is left without
/// an id.
fn t1_fact_ids(func: &PcssaFunction) -> BTreeMap<T1Fact, FactId> {
    let mut m = BTreeMap::new();
    for (n, f) in t1_facts(func).into_iter().enumerate() {
        m.insert(f, FactId(n as u64 + 1));
    }
    m
}

/// The T3 witnesses: the callee value is the constant `fid(7)` and the
/// closed world proves that target. The summary's effects are what the
/// licensed refinement must equal exactly.
fn t3_facts() -> HashSet<T3Fact> {
    [
        T3Fact::ConstantCallee(CALLEE, fid(7)),
        T3Fact::CallTarget(CALLEE, fid(7)),
    ]
    .into_iter()
    .collect()
}

fn t3_fact_ids() -> BTreeMap<T3Fact, FactId> {
    let mut m = BTreeMap::new();
    for (n, f) in t3_facts().into_iter().enumerate() {
        m.insert(f, FactId(n as u64 + 1));
    }
    m
}

fn t3_summary() -> FunctionSummary {
    FunctionSummary {
        func_id: fid(7),
        name: "callee".to_string(),
        param_types: vec![Type::JxValue],
        return_type: Type::JxValue,
        effects: EffectSummary::pure(),
        facts: Vec::new(),
        bytecode_hash: [3u8; 32],
        summary_hash: [0u8; 32],
    }
}

/// The T4 proof-package ids for the promoted allocation, mirroring
/// `tests/verify/t4.rs`.
fn t4_fact_ids() -> HashMap<Fact, FactId> {
    HashMap::from([
        (Fact::NoEscape(LOCAL), FactId(30)),
        (Fact::NoCapture(LOCAL), FactId(10)),
        (Fact::IdentityPreserved(LOCAL), FactId(20)),
    ])
}

/// Everything the passes consume besides the image and the effect map.
///
/// The T1 witness set is derived from the very image the pipeline runs on, so
/// the two cannot drift apart.
fn witnesses() -> WitnessTables {
    let (func, _cfg, _effects) = combined_image();
    let mut w = WitnessTables::default();
    w.t1_supplied = t1_facts(&func);
    w.t1_fact_ids = t1_fact_ids(&func);
    w.t2_model = t2_model();
    w.t2_key_map = BTreeMap::from([(KEY, PropertyKey::Static(7))]);
    w.t2_slot_offsets = HashMap::from([((RECV, PropertyKey::Static(7)), 16)]);
    w.t2_fact_ids = t2_fact_ids();
    w.t2_deopt_base = 1000;
    w.t3_supplied = t3_facts();
    w.t3_fact_ids = t3_fact_ids();
    w.t3_summaries = BTreeMap::from([(fid(7), t3_summary())]);
    w.t3_call_graph = CallGraph::new();
    w.t3_profile = T3Profile::new();
    w.t3_world = WorldState {
        version: 1,
        world_hash: [5u8; 32],
        mutations: BTreeSet::new(),
    };
    w.t4_fact_ids = t4_fact_ids();
    w
}

/// The default budget: large enough that every pass is admitted.
fn budgets() -> PipelineBudgets {
    PipelineBudgets::default()
}

fn input() -> PipelineInput {
    let (func, cfg, effects) = combined_image();
    PipelineInput {
        func,
        cfg,
        effects,
        witnesses: witnesses(),
    }
}

// ---------------------------------------------------------------------------
// 1. Order and completeness
// ---------------------------------------------------------------------------

#[test]
fn five_passes_chain_in_order_over_one_image() {
    let report = run_pipeline(input(), &budgets());

    // Every pass ran and survived its independent re-verification.
    assert!(report.t1.verified(), "T1: {:?}", report.t1.outcome);
    assert!(report.t1_mem.verified(), "T1-mem: {:?}", report.t1_mem.outcome);
    assert!(report.t2.verified(), "T2: {:?}", report.t2.outcome);
    assert!(report.t3.verified(), "T3: {:?}", report.t3.outcome);
    assert!(report.t4.verified(), "T4: {:?}", report.t4.outcome);
    assert!(report.t5.verified(), "T5: {:?}", report.t5.outcome);
    assert!(report.is_clean(), "no pass may be rolled back here");
    assert!(report.rolled_back_passes().is_empty());
    assert_eq!(report.stats.passes_run, 6);
    assert_eq!(report.stats.passes_verified, 6);
    assert_eq!(report.stats.passes_rolled_back, 0);
    assert_eq!(report.stats.passes_skipped, 0);

    // ---- T1: the proven load and the witnessed arithmetic are rewritten ---
    let t1 = report.t1.report().expect("T1 ran");
    assert!(
        t1.applied.iter().any(|t| t.inst() == TA_LOAD),
        "the witnessed typed-array load is rewritten: {:?}",
        t1.applied.iter().map(|t| t.inst()).collect::<Vec<_>>()
    );
    assert!(
        t1.applied.len() > 1,
        "every integer-arithmetic op whose operands carry the pair is \
         rewritten too: {:?}",
        t1.applied.len()
    );
    // The nest's typed-array sites name no index witness, so they fall back
    // honestly instead of vanishing.
    assert!(
        !t1.helper_calls.is_empty(),
        "the unwitnessed nest sites must fall back, not vanish: {:?}",
        t1.helper_calls.len()
    );
    assert!(t1.unresolved_facts.is_empty(), "every fact is nameable");
    // The refinement is real: the raw load is pure.
    let after = &t1.effects_after[&TA_LOAD];
    assert!(!after.may_throw && !after.may_call_user_code);
    assert!(after.reads.contains(&Location::Elements(TA_BUF)));

    // ---- T2: the parameter receiver is guarded, never specialized -------
    let t2 = report.t2.report().expect("T2 ran");
    assert_eq!(t2.applied.len(), 1);
    assert_eq!(t2.applied[0].inst(), GETPROP);
    assert_eq!(
        t2.applied[0].class(),
        T2Class::Guarded,
        "a receiver with no defining instruction can be guarded, not specialized"
    );
    assert_eq!(t2.stats.guarded, 1);
    // A guarded rewrite claims no fact reference — that would be a lie (F3).
    assert!(t2.fact_refs.is_empty());
    assert!(t2.unresolved_facts.is_empty());
    assert!(t2.property_ops.contains_key(&GETPROP));

    // ---- T3: the witnessed call becomes a direct call --------------------
    let t3 = report.t3.report().expect("T3 ran");
    assert_eq!(t3.applied.len(), 1);
    assert_eq!(t3.applied[0].inst(), CALL);
    assert!(
        matches!(t3.applied[0], T3Transform::DirectCall { .. }),
        "got {:?}",
        t3.applied[0]
    );
    assert!(t3.helper_calls.is_empty());
    assert!(t3.unresolved_facts.is_empty());
    assert_eq!(t3.fact_refs[&CALL].len(), 2, "two witnesses, two refs");

    // ---- T4: the local object is promoted, the escaping one is not ------
    let t4 = report.t4.report().expect("T4 ran");
    assert_eq!(t4.applied.len(), 1);
    assert_eq!(t4.applied[0].inst(), LOCAL_ALLOC);
    assert_eq!(t4.declined.len(), 1, "the returned allocation escapes");
    assert_eq!(t4.declined[0].inst, ESCAPING_ALLOC);
    assert!(t4.unresolved_facts.is_empty());
    // The rewrite is real: the allocation, its stores and its loads are gone.
    assert!(!t4.func_after.insts.contains_key(&LOCAL_ALLOC));
    assert!(t4.func_after.insts.contains_key(&ESCAPING_ALLOC));

    // ---- T5: the legal nest yields exactly one interchange --------------
    let t5 = report.t5.report().expect("T5 ran");
    // The nest is legal for two reorderings, and the pass emits both: an
    // interchange of the two levels, then a 2×2 tiling of the result. Each
    // carries its own dependence witness, and each was re-derived
    // independently before it was allowed to stand.
    assert_eq!(t5.applied.len(), 2, "interchange, then tiling");
    assert_eq!(t5.witnesses.len(), 2, "one witness per applied transform");
    assert!(t5.unresolved_facts.is_empty());
    assert_eq!(t5.witnesses[0].kind.name(), "interchange");
    assert_eq!(t5.witnesses[1].kind.name(), "tiling");

    // ---- T1-mem: the typed-memory package T1 numeric could not reach ----
    // Every typed-array site on this image names `TA_BUF`, a parameter with
    // no `AllocArray`, so no established length can be re-derived for any of
    // them and the whole family falls back — the honest answer, and the
    // reason this image exercises the pass's refusal path rather than its
    // rewrite path (the kernel-shaped images below do that).
    let mem = report.t1_mem.report().expect("T1-mem ran");
    assert!(mem.applied.is_empty(), "no site is provable here");
    assert!(
        !mem.helper_calls.is_empty(),
        "the unwitnessed sites must fall back, not vanish"
    );
    assert!(mem.unresolved_facts.is_empty());
    // Coverage, re-derived from the image rather than read out of the
    // report: the sites the pass saw are the typed-array ops minus the one
    // T1 already rewrote, and every one of them is accounted for.
    {
        let (func, cfg, effects) = combined_image();
        let (insts, inst_block, value_inst) = flat(&func);
        // The runner hands T1-mem a view with the instructions T1 already
        // rewrote removed; reproduce that here so the site set matches.
        let claimed: HashSet<InstId> = report
            .t1
            .report()
            .map(|r| r.applied.iter().map(|t| t.inst()).collect())
            .unwrap_or_default();
        let mem_insts: HashMap<InstId, PcOp> = insts
            .iter()
            .filter(|(i, _)| !claimed.contains(i))
            .map(|(i, op)| (*i, op.clone()))
            .collect();
        let view = T1MemFunction {
            cfg: &cfg,
            insts: &mem_insts,
            inst_block: &inst_block,
            value_inst: &value_inst,
            effects: &effects,
            supplied: &t1_facts(&func),
            fact_ids: &t1_fact_ids(&func),
        };
        let sites = discover_t1_mem_sites(&view);
        assert_eq!(sites.len(), 3, "the nest's three typed-array accesses");
        assert!(
            mem.covers_every_site(&sites),
            "T1-mem dropped a site: {:?}",
            mem.helper_calls
        );
    }

    // ---- the runner's own accounting ------------------------------------
    // The runner's total is exactly the sum of what the passes
    // installed — no transform is counted twice and none is invented.
    let per_pass: usize = [
        report.t1.report().as_ref().map_or(0, |r| r.applied.len()),
        report.t1_mem.report().as_ref().map_or(0, |r| r.applied.len()),
        report.t2.report().as_ref().map_or(0, |r| r.applied.len()),
        report.t3.report().as_ref().map_or(0, |r| r.applied.len()),
        report.t4.report().as_ref().map_or(0, |r| r.applied.len()),
        report.t5.report().as_ref().map_or(0, |r| r.applied.len()),
    ]
    .into_iter()
    .sum();
    assert_eq!(report.transforms_applied(), per_pass);
    assert_eq!(report.transforms_applied(), 17);
    assert!(!report.kept_generic());
    // T4 is the only pass that rewrites the image, and it removed eight
    // instructions (alloc, two stores, two loads) while inserting two
    // `undefined` anchors.
    assert!(report.stats.instructions_after < report.stats.instructions_before);
    // The code-size currency is only spent by inlining, and T3 lowered this
    // call directly instead of inlining it — so the honest number here is
    // zero, and the budget stays available for a pass that would use it.
    assert_eq!(report.stats.code_size_charged, 0);
    assert!(report.stats.generic_fallbacks > 0);
}

#[test]
fn every_pass_accounts_for_every_site_it_discovered() {
    // The coverage invariant, re-derived here from the image rather than
    // read out of the report: a site that silently vanishes would be a
    // soundness hole.
    let report = run_pipeline(input(), &budgets());

    let (func, cfg, effects) = combined_image();
    let (insts, inst_block, value_inst) = flat(&func);

    let t1_view = T1Function {
        cfg: &cfg,
        insts: &insts,
        inst_block: &inst_block,
        value_inst: &value_inst,
        effects: &effects,
        supplied: &t1_facts(&func),
        fact_ids: &t1_fact_ids(&func),
        bitwise_sites: &[],
    };
    let t1_sites = discover_t1_sites(&t1_view);
    assert!(t1_sites.len() >= 3, "load + nest accesses + integer ops");
    assert!(
        report
            .t1
            .report()
            .expect("T1 ran")
            .covers_every_site(&t1_sites),
        "T1 dropped a site"
    );

    let t2_view = T2Function {
        cfg: &cfg,
        insts: &insts,
        inst_block: &inst_block,
        value_inst: &value_inst,
        effects: &effects,
        model: &t2_model(),
        key_map: &BTreeMap::from([(KEY, PropertyKey::Static(7))]),
        slot_offsets: &HashMap::from([((RECV, PropertyKey::Static(7)), 16)]),
        fact_ids: &t2_fact_ids(),
        deopt_base: 1000,
        max_recipes: 16,
    };
    let t2_sites = discover_t2_sites(&t2_view);
    assert_eq!(t2_sites.len(), 1);
    assert!(
        report
            .t2
            .report()
            .expect("T2 ran")
            .covers_every_site(&t2_sites),
        "T2 dropped a site"
    );

    let t3_view = T3Function {
        cfg: &cfg,
        insts: &insts,
        inst_block: &inst_block,
        value_inst: &value_inst,
        effects: &effects,
        const_values: &HashMap::new(),
        supplied: &t3_facts(),
        fact_ids: &t3_fact_ids(),
        summaries: &BTreeMap::from([(fid(7), t3_summary())]),
        costs: &BTreeMap::new(),
        call_graph: &CallGraph::new(),
        profile: &T3Profile::new(),
        budget: jx_ir::opt::t3_calls::InlineBudget::default(),
        world: &WorldState {
            version: 1,
            world_hash: [5u8; 32],
            mutations: BTreeSet::new(),
        },
    };
    let t3_sites = discover_t3_sites(&t3_view);
    assert_eq!(t3_sites.len(), 1);
    assert!(
        report
            .t3
            .report()
            .expect("T3 ran")
            .covers_every_site(&t3_sites),
        "T3 dropped a site"
    );

    let t4_sites = discover_t4_sites(&func);
    assert_eq!(t4_sites.len(), 2, "the local and the escaping allocation");
    assert!(
        report
            .t4
            .report()
            .expect("T4 ran")
            .covers_every_site(&t4_sites),
        "T4 dropped a site"
    );

    let t5_view = T5Function {
        cfg: &cfg,
        insts: &insts,
        inst_block: &inst_block,
        value_inst: &value_inst,
        effects: &effects,
        supplied: &HashSet::new(),
        fact_ids: &HashMap::new(),
    };
    let nests = discover_nests(&t5_view);
    assert_eq!(nests.len(), 1, "one recognised nest");
    assert!(
        report
            .t5
            .report()
            .expect("T5 ran")
            .covers_every_nest(&nests),
        "T5 dropped a nest"
    );
}

#[test]
fn two_runs_of_the_same_image_agree_except_for_the_timings() {
    let a = run_pipeline(input(), &budgets());
    let b = run_pipeline(input(), &budgets());

    assert_eq!(a.stats, b.stats, "the report is a pure function of the input");
    assert_eq!(a.t1.outcome, b.t1.outcome);
    assert_eq!(a.t1_mem.outcome, b.t1_mem.outcome);
    assert_eq!(a.t2.outcome, b.t2.outcome);
    assert_eq!(a.t3.outcome, b.t3.outcome);
    assert_eq!(a.t4.outcome, b.t4.outcome);
    assert_eq!(a.t5.outcome, b.t5.outcome);
    assert_eq!(a.func_after.insts, b.func_after.insts);
    assert_eq!(a.func_after.blocks, b.func_after.blocks);
    assert_eq!(a.func_after.terminators, b.func_after.terminators);
    assert_eq!(a.func_after.value_defs, b.func_after.value_defs);
    assert_eq!(a.effects_after, b.effects_after);

    // The one field that is allowed to differ: the timings. Everything else
    // above is a pure function of the input.
    assert!(a.timings.total_ns > 0);
    assert!(
        a.timings.total_ns >= a.timings.t1_ns + a.timings.t5_ns,
        "the total covers the passes"
    );
}

// ---------------------------------------------------------------------------
// 2. Soundness (F3): a forged witness is refused by the independent replay
// ---------------------------------------------------------------------------

#[test]
fn a_forged_bounds_payload_rolls_t1_back() {
    // The producer's own gate only checks `lo <= hi` on the `InBounds`
    // payload. The independent replay additionally requires the proven index
    // interval to sit strictly inside the half-open payload: a forged
    // `InBounds(v, 0, 50)` beside `IntRange(v, 0, 99)` is exactly the
    // `index >= length` trap F3 is about, and only the replay catches it.
    let mut w = witnesses();
    assert!(w.t1_supplied.remove(&T1Fact::InBounds(TA_IDX, 0, 100)));
    w.t1_supplied.insert(T1Fact::InBounds(TA_IDX, 0, 50));
    // Name the forged fact too, so the refusal is the *replay's*, not the
    // C3/F6 packaging gate's.
    w.t1_fact_ids
        .insert(T1Fact::InBounds(TA_IDX, 0, 50), FactId(99));

    let (func, cfg, effects) = combined_image();
    let report = run_pipeline(
        PipelineInput {
            func,
            cfg,
            effects,
            witnesses: w,
        },
        &budgets(),
    );

    assert!(
        report.t1.rolled_back(),
        "the forged payload must be refused: {:?}",
        report.t1.outcome
    );
    let reason = report.t1.rollback_reason().expect("a reason");
    assert!(
        reason.contains("not inside proven"),
        "the refusal must name the bounds violation, got: {reason}"
    );
    assert_eq!(report.rolled_back_passes(), vec!["T1"], "no cascade");

    // The rollback is local: the later passes still ran and still verified,
    // because the pre-pass image is what they were handed.
    assert!(report.t2.verified(), "T2: {:?}", report.t2.outcome);
    assert!(report.t3.verified(), "T3: {:?}", report.t3.outcome);
    assert!(report.t4.verified(), "T4: {:?}", report.t4.outcome);
    assert!(report.t5.verified(), "T5: {:?}", report.t5.outcome);
    assert!(!report.is_clean());

    // And the refused rewrite really is absent. The pass's own report still
    // shows what it *proposed* — the refined, pure load — which is exactly
    // why the independent replay has to exist; what the pipeline ships is
    // the pre-pass effect map, so the generic path is what runs for it.
    let t1 = report.t1.report().expect("T1 ran");
    assert!(
        t1.applied.len() > 1,
        "the producer still proposed every rewrite it found: {:?}",
        t1.applied.len()
    );
    assert!(
        !t1.effects_after[&TA_LOAD].may_throw,
        "the producer believed its own refinement"
    );
    assert!(report.effects_after[&TA_LOAD].may_throw);
    assert!(report.effects_after[&TA_LOAD].may_call_user_code);
}

#[test]
fn a_tampered_t2_recipe_rolls_t2_back() {
    // Drive the pipeline's own disposition directly with a hand-tampered
    // report: the producer emits a rewrite whose property op lost a guard,
    // so the terminal is no longer licensed. The shared C2 verifier must
    // refuse it — the check is not vacuous.
    let (func, cfg, effects) = combined_image();
    let (insts, inst_block, value_inst) = flat(&func);
    let model = t2_model();
    let keys = BTreeMap::from([(KEY, PropertyKey::Static(7))]);
    let slots = HashMap::from([((RECV, PropertyKey::Static(7)), 16)]);
    let ids = t2_fact_ids();
    let view = T2Function {
        cfg: &cfg,
        insts: &insts,
        inst_block: &inst_block,
        value_inst: &value_inst,
        effects: &effects,
        model: &model,
        key_map: &keys,
        slot_offsets: &slots,
        fact_ids: &ids,
        deopt_base: 1000,
        max_recipes: 16,
    };
    let sites = discover_t2_sites(&view);
    let mut verifier = IndependentVerifier::new();
    let honest = run_t2_pass(&view, &mut verifier);
    reverify_t2(&honest, &sites).expect("the honest report must verify");

    // ---- tamper: drop the own-property guard from the emitted recipe -----
    // The terminal is a raw slot load, and the C2 vocabulary requires
    // `GuardOwnProperty` to license it: without it, a reconfigured descriptor
    // or a getter on the prototype is exactly the F3 hole — a *valid* shape
    // fact behind an unsound rewrite. `verify_recipe` refuses the recipe
    // outright, and the refusal names the guard.
    let mut tampered = honest.clone();
    {
        let op = tampered
            .property_ops
            .get_mut(&GETPROP)
            .expect("the guarded load emits a property op");
        match op {
            PcPropertyOp::GetProperty { recipe, .. } => {
                // The constructor emits the whole C2 load recipe: not-null,
                // exact shape, prototype intact, own data property, stable
                // descriptor, and — where the receiver could still be
                // reached by an unknown call — no-unknown-call.
                let before = recipe.guards.len();
                assert!(
                    recipe
                        .guards
                        .iter()
                        .any(|g| matches!(g, Guard::GuardOwnProperty { .. })),
                    "the load's recipe must carry the own-property guard: {:?}",
                    recipe.guards
                );
                recipe
                    .guards
                    .retain(|g| !matches!(g, Guard::GuardOwnProperty { .. }));
                assert_eq!(recipe.guards.len(), before - 1, "one guard dropped");
            }
            other => panic!("expected a property load, got {other:?}"),
        }
    }
    let err = reverify_t2(&tampered, &sites).expect_err("a tampered recipe must be refused");
    assert!(
        err.contains("missing required guard"),
        "the refusal must name the missing guard, got: {err}"
    );

    // ---- tamper: a rewrite with no recipe at all -------------------------
    let mut headless = honest.clone();
    headless.property_ops.clear();
    let err = reverify_t2(&headless, &sites).expect_err("a recipe-less rewrite must be refused");
    assert!(
        err.contains("no recipe"),
        "got: {err}"
    );
}

#[test]
fn a_tampered_t3_target_rolls_t3_back() {
    let (func, cfg, effects) = combined_image();
    let (insts, inst_block, value_inst) = flat(&func);
    let supplied = t3_facts();
    let fact_ids = t3_fact_ids();
    let summaries = BTreeMap::from([(fid(7), t3_summary())]);
    let view = T3Function {
        cfg: &cfg,
        insts: &insts,
        inst_block: &inst_block,
        value_inst: &value_inst,
        effects: &effects,
        const_values: &HashMap::new(),
        supplied: &supplied,
        fact_ids: &fact_ids,
        summaries: &summaries,
        costs: &BTreeMap::new(),
        call_graph: &CallGraph::new(),
        profile: &T3Profile::new(),
        budget: jx_ir::opt::t3_calls::InlineBudget::default(),
        world: &WorldState {
            version: 1,
            world_hash: [5u8; 32],
            mutations: BTreeSet::new(),
        },
    };
    let sites = discover_t3_sites(&view);
    let mut verifier = IndependentVerifier::new();
    let honest = run_t3_pass(&view, &mut verifier);
    reverify_t3(&honest, &view, &func, &effects, &sites).expect("the honest report must verify");

    // ---- tamper: aim the direct call at a target no witness names --------
    let mut tampered = honest.clone();
    match &mut tampered.applied[0] {
        T3Transform::DirectCall { target, .. } => *target = fid(99),
        other => panic!("expected a direct call, got {other:?}"),
    }
    let err = reverify_t3(&tampered, &view, &func, &effects, &sites)
        .expect_err("an unwitnessed target must be refused");
    assert!(
        err.contains("CallTarget") || err.contains("fact"),
        "the refusal must name the missing witness, got: {err}"
    );
}

#[test]
fn a_forged_t4_promotion_rolls_t4_back() {
    // The classic F3 shape: a report that claims a promotion of an
    // allocation the checker can prove escapes.
    let (func, _cfg, effects) = combined_image();
    let sites = discover_t4_sites(&func);
    let view = T4Function {
        func: &func,
        effects: &effects,
        fact_ids: &t4_fact_ids(),
        max_promotions: jx_ir::opt::t4_escape::T4_MAX_PROMOTIONS,
        max_rounds: jx_ir::opt::t4_escape::T4_MAX_ROUNDS,
    };
    let mut verifier = IndependentVerifier::new();
    let honest = run_t4_pass(&view, &mut verifier);
    reverify_t4(&honest, &func, &sites).expect("the honest report must verify");

    // ---- tamper: delete the *escaping* allocation instead ----------------
    let mut tampered = honest.clone();
    let mut after = func.clone();
    after.insts.remove(&ESCAPING_ALLOC);
    after.blocks.get_mut(&AFTER).expect("block 8").retain(|&i| i != ESCAPING_ALLOC);
    after.value_defs.remove(&ESCAPING);
    after.terminators.insert(
        AFTER,
        Terminator::Return {
            value: Some(LOCAL_SIZE),
        },
    );
    tampered.func_after = after;

    let err = reverify_t4(&tampered, &func, &sites)
        .expect_err("deleting an escaping allocation must be refused");
    assert!(
        err.contains("escapes"),
        "the refusal must name the escape path, got: {err}"
    );

    // ---- tamper: claim a rewrite that removed nothing --------------------
    let mut lazy = honest.clone();
    lazy.func_after = func.clone();
    let err = reverify_t4(&lazy, &func, &sites).expect_err("a no-op claim must be refused");
    assert!(
        err.contains("no allocation") || err.contains("removed nothing"),
        "got: {err}"
    );
}

#[test]
fn a_dropped_dependence_rolls_t5_back() {
    // A witness that drops a dependence makes an illegal reordering look
    // legal. The pass's own gate only inspects the dependences that are
    // present, so the pipeline re-derives the set from the raw IR — this
    // test shows that re-derivation is what catches the drop.
    let (func, cfg, effects) = combined_image();
    let (insts, inst_block, value_inst) = flat(&func);
    let view = T5Function {
        cfg: &cfg,
        insts: &insts,
        inst_block: &inst_block,
        value_inst: &value_inst,
        effects: &effects,
        supplied: &HashSet::new(),
        fact_ids: &HashMap::new(),
    };
    let nests = discover_nests(&view);
    let mut verifier = IndependentVerifier::new();
    let honest = run_t5_pass(
        &view,
        &T5Config {
            max_transforms: 8,
            relaxed_fp: false,
        },
        &mut verifier,
    );
    reverify_t5(&honest, &view, &nests).expect("the honest report must verify");

    // ---- tamper: drop one dependence from the witness --------------------
    let mut tampered = honest.clone();
    let w = &mut tampered.witnesses[0];
    assert!(!w.dependences.is_empty(), "the nest has dependences to drop");
    w.dependences.remove(0);
    let err = reverify_t5(&tampered, &view, &nests)
        .expect_err("a witness with a dropped dependence must be refused");
    assert!(
        err.contains("dependence"),
        "the refusal must name the dependence mismatch, got: {err}"
    );

    // ---- tamper: a reordering with no witness at all ---------------------
    let mut witness_less = honest.clone();
    witness_less.witnesses.clear();
    let err = reverify_t5(&witness_less, &view, &nests)
        .expect_err("a reordering with no witness must be refused");
    assert!(
        err.contains("witness"),
        "got: {err}"
    );
}

// ---------------------------------------------------------------------------
// 3. Budgets (F7)
// ---------------------------------------------------------------------------

#[test]
fn a_spent_budget_keeps_the_generic_path() {
    // No transforms may be installed, so no pass runs at all. The generic
    // path is what ships — a defined fallback, never a crash and never a
    // partially-installed rewrite.
    let (func, cfg, effects) = combined_image();
    let before_ids: BTreeSet<InstId> = func.insts.keys().copied().collect();
    let report = run_pipeline(
        PipelineInput {
            func,
            cfg,
            effects,
            witnesses: witnesses(),
        },
        &PipelineBudgets {
            max_transforms: 0,
            ..PipelineBudgets::default()
        },
    );

    for (name, outcome) in [
        ("T1", &report.t1.outcome),
        ("T1-mem", &report.t1_mem.outcome),
        ("T2", &report.t2.outcome),
        ("T3", &report.t3.outcome),
        ("T4", &report.t4.outcome),
        ("T5", &report.t5.outcome),
    ] {
        assert_eq!(*outcome, PassOutcome::SkippedBudget, "{name} must not run");
    }
    assert!(report.t1.report().is_none());
    assert!(report.t1_mem.report().is_none());
    assert!(report.t2.report().is_none());
    assert!(report.t3.report().is_none());
    assert!(report.t4.report().is_none());
    assert!(report.t5.report().is_none());
    assert!(report.kept_generic());
    assert_eq!(report.stats.passes_run, 0);
    assert_eq!(report.stats.passes_skipped, 6);
    assert_eq!(report.stats.transforms_applied, 0);
    assert_eq!(report.stats.code_size_charged, 0);
    // The image is untouched.
    let after_ids: BTreeSet<InstId> = report.func_after.insts.keys().copied().collect();
    assert_eq!(before_ids, after_ids);
    assert!(report.rolled_back_passes().is_empty());
}

#[test]
fn a_tight_code_size_budget_stops_the_pipeline_mid_chain() {
    // One instruction of code size is enough to admit a pass but not to
    // charge anything meaningful: the first pass that would spend more than
    // remains is not run, and the passes after it are skipped too. What
    // matters is that nothing is ever *partially* installed.
    let (func, cfg, effects) = combined_image();
    let report = run_pipeline(
        PipelineInput {
            func,
            cfg,
            effects,
            witnesses: witnesses(),
        },
        &PipelineBudgets {
            max_transforms: 64,
            max_code_size: 0,
            ..PipelineBudgets::default()
        },
    );
    assert_eq!(report.stats.passes_run, 0, "no currency, no pass");
    assert_eq!(report.stats.passes_skipped, 6);
    assert!(report.kept_generic());
}

#[test]
fn a_one_transform_budget_admits_only_the_first_pass() {
    // One transform of currency. T1 finds twelve rewrites on this image and
    // has no per-pass knob the runner could clamp, so the whole pass is
    // refused rather than half-installed — a partially installed pass is
    // exactly what the runner exists to prevent. T1-mem then runs with the
    // one transform still unspent: every typed-array site on this image
    // names a parameter buffer, so it proves none of them and charges
    // nothing. T2 fits in the one transform still unspent, and T3..T5 are
    // skipped: no pass ever spends currency an earlier pass already used.
    let (func, cfg, effects) = combined_image();
    let report = run_pipeline(
        PipelineInput {
            func,
            cfg,
            effects,
            witnesses: witnesses(),
        },
        &PipelineBudgets {
            max_transforms: 1,
            ..PipelineBudgets::default()
        },
    );
    assert!(
        report.t1.rolled_back(),
        "T1's twelve rewrites cannot fit in one transform: {:?}",
        report.t1.outcome
    );
    assert!(
        report
            .t1
            .rollback_reason()
            .expect("a reason")
            .contains("transform budget"),
        "the refusal must name the budget: {:?}",
        report.t1.rollback_reason()
    );
    assert_eq!(report.t1.report().expect("T1 ran").applied.len(), 12);
    // Nothing T1 proposed was installed: what it proposed is still measured,
    // so the admission gates can see how much work the budget threw away.
    // T1-mem ran too and proved nothing, so it adds nothing to that number.
    assert_eq!(report.stats.transforms_proposed, 13);
    assert!(report.t1_mem.verified(), "T1-mem: {:?}", report.t1_mem.outcome);
    assert_eq!(
        report.t1_mem.report().expect("T1-mem ran").applied.len(),
        0,
        "no site on this image has a re-derivable length"
    );
    assert!(report.t2.verified(), "T2: {:?}", report.t2.outcome);
    assert_eq!(report.t2.report().expect("T2 ran").applied.len(), 1);
    for (name, outcome) in [
        ("T3", &report.t3.outcome),
        ("T4", &report.t4.outcome),
        ("T5", &report.t5.outcome),
    ] {
        assert_eq!(*outcome, PassOutcome::SkippedBudget, "{name} must not run");
    }
    assert_eq!(report.stats.transforms_applied, 1);
    assert_eq!(report.stats.passes_skipped, 3);
    assert_eq!(report.stats.passes_rolled_back, 1);
    assert!(!report.kept_generic());
    // T4 never ran, so the image is the input image.
    let (func, _cfg, _e) = combined_image();
    assert_eq!(
        report.func_after.insts.keys().copied().collect::<BTreeSet<_>>(),
        func.insts.keys().copied().collect::<BTreeSet<_>>()
    );
}

// ---------------------------------------------------------------------------
// 4. Measurement
// ---------------------------------------------------------------------------

#[test]
fn pipeline_time_is_measured_per_pass_on_kernel_shaped_images() {
    // The BASELINE admission gates measure compilation time, so the runner
    // records it. This is a structural check plus a print: the numbers
    // themselves are only meaningful against a baseline, which the gate
    // harness owns.
    let report = run_pipeline(input(), &budgets());
    let t = &report.timings;
    assert!(t.total_ns > 0, "the runner must time itself");
    assert!(
        t.total_ns >= t.t1_ns + t.t1_mem_ns + t.t2_ns + t.t3_ns + t.t4_ns + t.t5_ns,
        "the total must cover every pass"
    );

    // A deeper nest costs more to analyse than the two-level one, and the
    // runner reports it without ever letting the number feed a decision.
    let (deep_func, deep_cfg, deep_effects) = nest_only_image(1, 40, 32);
    let deep = run_pipeline(
        PipelineInput {
            func: deep_func,
            cfg: deep_cfg,
            effects: deep_effects,
            witnesses: WitnessTables::default(),
        },
        &budgets(),
    );
    assert!(deep.timings.t5_ns > 0);
    assert!(deep.t5.verified(), "T5: {:?}", deep.t5.outcome);

    println!(
        "pipeline: total={}ns t1={}ns t1_mem={}ns t2={}ns t3={}ns t4={}ns \
         t5={}ns (deep-nest t5={}ns, {} insts)",
        t.total_ns,
        t.t1_ns,
        t.t1_mem_ns,
        t.t2_ns,
        t.t3_ns,
        t.t4_ns,
        t.t5_ns,
        deep.timings.t5_ns,
        deep.stats.instructions_before,
    );
}

/// A nest-only image: no T1/T2/T3/T4 sites, so the run measures T5 alone.
fn nest_only_image(i0: i64, i1: i64, c: i64) -> (PcssaFunction, Cfg, HashMap<InstId, EffectSummary>) {
    let mut p = nest_pieces(i0, i1, c);
    p.term(
        BlockId(8),
        Terminator::Return {
            value: Some(vid(13)),
        },
    );
    to_function(p)
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// The flat instruction maps the passes consume, derived from the image —
/// the same derivation the runner performs.
fn flat(
    func: &PcssaFunction,
) -> (
    HashMap<InstId, PcOp>,
    HashMap<InstId, BlockId>,
    HashMap<ValueId, InstId>,
) {
    let mut insts: HashMap<InstId, PcOp> = HashMap::new();
    let mut inst_block: HashMap<InstId, BlockId> = HashMap::new();
    let mut value_inst: HashMap<ValueId, InstId> = HashMap::new();
    for (&b, list) in &func.blocks {
        for &i in list {
            inst_block.insert(i, b);
        }
    }
    for (&i, op) in &func.insts {
        insts.insert(i, op.clone());
    }
    for (&v, d) in &func.value_defs {
        if let ValueDefinition::Instruction(i) = d {
            value_inst.insert(v, *i);
        }
    }
    (insts, inst_block, value_inst)
}
// ---------------------------------------------------------------------------
// 5. T1-mem in the chain: kernel-shaped typed-array loops
// ---------------------------------------------------------------------------

/// The element count of the kernel-shaped images. Small enough that the
/// reference evaluator runs in nanoseconds, large enough that the loop is a
/// real counted loop rather than an unrolled special case.
const KERNEL_N: i64 = 8;

/// The ids a test asserts on. The image itself is rebuilt for every run —
/// `Cfg` is not `Clone` (its `EdgeId`s are a permanent, dense allocation),
/// which is exactly why [`PipelineInput`] takes it by value.
#[derive(Debug, Clone, Copy)]
struct KernelIds {
    /// The `Float64Array` the loop reads.
    src: ValueId,
    /// The `Float64Array` the loop writes.
    dst: ValueId,
    /// A third, shorter buffer carrying one access no witness licenses.
    bad: ValueId,
    /// That access's index: a parameter, so nothing can be derived for it.
    bad_idx: ValueId,
    /// The loop's induction variable — a header phi.
    iv: ValueId,
    /// The increment's constant operand.
    one: ValueId,
    /// `src[iv]` — the load.
    load: InstId,
    /// `dst[iv] = v` — the store.
    store: InstId,
    /// `bad[bad_idx]` — the unlicensed access.
    bad_load: InstId,
}

/// A counted loop over two constant-length `Float64Array`s, the shape a
/// mandelbrot/nbody-style elementwise kernel lowers to:
///
/// ```text
///   src = AllocArray(8); dst = AllocArray(8); bad = AllocArray(4)
///   for (iv = 0; iv < 8; iv++) { v = src[iv]; dst[iv] = v; iv = iv + 1 }
///   return dst
/// ```
///
/// plus one access on `bad` at a parameter index, which no witness can
/// license. That access is what makes T1 numeric's report refusable **as a
/// unit** once a forged interval is supplied for it, which is how the kernel
/// images below show T1-mem recovering the sound rewrites.
///
/// The body is an elementwise copy rather than an arithmetic kernel: the
/// `PcOp` arithmetic vocabulary is JS-semantic (`js.add`, …), not
/// float-specialised, so a copy is the one body whose reference evaluator is
/// exact without inventing op semantics the IR does not have.
fn kernel_build() -> (
    KernelIds,
    PcssaFunction,
    Cfg,
    HashMap<InstId, EffectSummary>,
) {
    let mut p = Pieces::new();
    let entry = p.block();
    let header = p.block();
    let body = p.block();
    let after = p.block();

    // ---- entry: the buffers, their kinds, and the IV's init --------------
    let n = p.value();
    p.emit(
        entry,
        PcOp::Const {
            val: PcConst::Int(KERNEL_N),
        },
        n,
        EffectSummary::pure(),
    );
    let src = p.value();
    p.emit(entry, PcOp::AllocArray { len: n }, src, EffectSummary::pure());
    let dst = p.value();
    p.emit(entry, PcOp::AllocArray { len: n }, dst, EffectSummary::pure());
    let short = p.value();
    p.emit(
        entry,
        PcOp::Const { val: PcConst::Int(4) },
        short,
        EffectSummary::pure(),
    );
    let bad = p.value();
    p.emit(
        entry,
        PcOp::AllocArray { len: short },
        bad,
        EffectSummary::pure(),
    );
    // The element kinds, stated as ops as well as witnessed.
    for arr in [src, dst, bad] {
        let kind_result = p.value();
        p.emit(
            entry,
            PcOp::TypedArrayKind {
                arr,
                kind: "Float64Array",
            },
            kind_result,
            EffectSummary::pure(),
        );
    }
    let i0 = p.value();
    p.emit(
        entry,
        PcOp::Const { val: PcConst::Int(0) },
        i0,
        EffectSummary::pure(),
    );

    // ---- header: the induction variable, `iv ∈ [0, KERNEL_N)` ------------
    let iv = p.value();
    let inc = p.value();
    p.emit(
        header,
        PcOp::Phi {
            operands: vec![i0, inc],
        },
        iv,
        EffectSummary::pure(),
    );
    let bound = p.value();
    p.emit(
        header,
        PcOp::Const {
            val: PcConst::Int(KERNEL_N),
        },
        bound,
        EffectSummary::pure(),
    );
    let cond = p.value();
    p.emit(
        header,
        PcOp::Lt { a: iv, b: bound },
        cond,
        EffectSummary::pure(),
    );
    p.term(
        header,
        Terminator::CondBranch {
            cond,
            then: body,
            r#else: after,
        },
    );

    // ---- body: `dst[iv] = src[iv]`, then the increment -------------------
    let v = p.value();
    let load = p.emit(
        body,
        PcOp::TypedArrayLoad { arr: src, idx: iv },
        v,
        kernel_load_effects(src),
    );
    let stored = p.value();
    let store = p.emit(
        body,
        PcOp::TypedArrayStore {
            arr: dst,
            idx: iv,
            val: v,
        },
        stored,
        kernel_store_effects(dst),
    );
    let one = p.value();
    p.emit(
        body,
        PcOp::Const { val: PcConst::Int(1) },
        one,
        EffectSummary::pure(),
    );
    p.emit(body, PcOp::Add { a: iv, b: one }, inc, EffectSummary::pure());
    p.term(body, Terminator::Jump { target: header });

    // ---- the unlicensed access: a parameter index into the short buffer --
    let bad_idx = p.value();
    let bad_v = p.value();
    let bad_load = p.emit(
        entry,
        PcOp::TypedArrayLoad {
            arr: bad,
            idx: bad_idx,
        },
        bad_v,
        kernel_load_effects(bad),
    );

    p.term(entry, Terminator::Jump { target: header });
    p.term(after, Terminator::Return { value: Some(dst) });

    p.edge(entry, header);
    p.edge(header, body);
    p.edge(header, after);
    p.edge(body, header);

    let mut func = PcssaFunction::new(BlockId(0));
    func.blocks = p.blocks;
    func.insts = p.insts;
    func.terminators = p.terms;
    for (&val, &inst) in &p.value_inst {
        func
            .value_defs
            .insert(val, ValueDefinition::Instruction(inst));
    }
    // The one value no instruction defines. A parameter dominates the entry,
    // which is what the dominance checks assume.
    func
        .value_defs
        .insert(bad_idx, ValueDefinition::Parameter(ParamId(9)));

    let ids = KernelIds {
        src,
        dst,
        bad,
        bad_idx,
        iv,
        one,
        load,
        store,
        bad_load,
    };
    (ids, func, p.cfg, p.effects)
}

/// The T1/T1-mem witnesses for the kernel image.
///
/// Everything the fact producers derive on their own — `TypedArrayKind`,
/// `StableBacking` (a constant-length `AllocArray` has no resize path), the
/// one legal `TypedArrayKind` → `ExactType` derivation — is deliberately
/// left out, so the tests prove the producer path and not just the supplied
/// one. What is supplied is exactly what only a caller can establish today:
/// the non-null receivers, the GC pins, and the **induction variable's
/// interval**. `opt::fact_producers::loop_iv_range` is the landed
/// derivation for that interval and `produce_facts` does not call it yet, so
/// the witness table stands in for it — the same position the combined
/// image's `ta_facts` takes for its parameter index.
fn kernel_witnesses(k: &KernelIds) -> HashSet<T1Fact> {
    let mut f = HashSet::new();
    for buf in [k.src, k.dst, k.bad] {
        f.insert(T1Fact::NonNull(buf));
        f.insert(T1Fact::GcPin(buf));
    }
    // The IV's interval: inclusive `[0, N-1]`, licensed by the half-open
    // payload `[0, N)`.
    f.insert(T1Fact::ExactInteger(k.iv));
    f.insert(T1Fact::IntRange(k.iv, 0, KERNEL_N - 1));
    f.insert(T1Fact::InBounds(k.iv, 0, KERNEL_N as u64));
    for buf in [k.src, k.dst] {
        f.insert(T1Fact::NoByteOffsetOverflow(buf, k.iv, 8));
    }
    // The increment's operand pair, so T1's integer-arithmetic rule and its
    // independent checker agree on the op's *real* operands.
    f.insert(T1Fact::ExactInteger(k.one));
    f.insert(T1Fact::IntRange(k.one, 1, 1));
    f
}

/// The same witnesses with one poisoned pair: an index interval `[0, 7]`
/// licensed by the half-open payload `[0, 5)` on the four-element buffer.
///
/// T1 numeric's own gate only asks that the payload is not
/// self-contradictory (`lo <= hi`), so it *proposes* the rewrite; its
/// independent checker then refuses it, and because a pass is adopted or
/// refused **as a unit**, the whole T1 report — the two sound typed-memory
/// rewrites included — is rolled back. T1-mem re-examines the sites on
/// their own and installs the two that are sound.
fn kernel_witnesses_forged(k: &KernelIds) -> HashSet<T1Fact> {
    let mut f = kernel_witnesses(k);
    f.insert(T1Fact::ExactInteger(k.bad_idx));
    f.insert(T1Fact::IntRange(k.bad_idx, 0, 7));
    f.insert(T1Fact::InBounds(k.bad_idx, 0, 5));
    f.insert(T1Fact::NoByteOffsetOverflow(k.bad, k.bad_idx, 8));
    f
}

/// A complete `T1Fact` → `FactId` map for the kernel image: every fact the
/// pass can record must be nameable, or the C3/F6 packaging gate refuses the
/// artifact. Built from the *merged* set the pass works with — producer
/// facts, supplied witnesses and the one legal derivation — so no
/// relied-on witness is left without an id.
fn kernel_fact_ids(supplied: &HashSet<T1Fact>) -> BTreeMap<T1Fact, FactId> {
    let (_ids, func, cfg, effects) = kernel_build();
    let (insts, inst_block, value_inst) = flat(&func);
    let empty: BTreeMap<T1Fact, FactId> = BTreeMap::new();
    let view = T1MemFunction {
        cfg: &cfg,
        insts: &insts,
        inst_block: &inst_block,
        value_inst: &value_inst,
        effects: &effects,
        supplied,
        fact_ids: &empty,
    };
    // Sorted, so the ids are a function of the fact set and not of `HashSet`
    // iteration order: two runs of the same image must name the same witness
    // with the same `FactId`.
    let mut all: Vec<T1Fact> = build_t1_mem_fact_set(&view).into_iter().collect();
    all.sort();
    all.into_iter()
        .enumerate()
        .map(|(i, f)| (f, FactId(i as u64 + 1)))
        .collect()
}

/// One pipeline run over a freshly built kernel image with `supplied` as its
/// T1 witnesses. The image is rebuilt per run because `Cfg` is not `Clone`.
fn kernel_run(supplied: &HashSet<T1Fact>) -> (PipelineReport, KernelIds) {
    let (ids, func, cfg, effects) = kernel_build();
    let report = run_pipeline(
        PipelineInput {
            func,
            cfg,
            effects,
            witnesses: WitnessTables {
                t1_supplied: supplied.clone(),
                t1_fact_ids: kernel_fact_ids(supplied),
                ..WitnessTables::default()
            },
        },
        &budgets(),
    );
    (report, ids)
}

/// Generic effects of a typed-array access on a receiver this function
/// allocated itself: a detached buffer may throw, and the access reads (and,
/// for a store, writes) the buffer's elements.
///
/// Unlike [`ta_load_effects`] this does **not** claim user code may run: the
/// receiver is a fresh `AllocArray`, not a proxy. That difference is
/// load-bearing — `may_call_user_code` is exactly what the typed-memory
/// effect gate refuses, so a proxy-like receiver is a sound fallback and a
/// self-allocated one is a candidate.
fn kernel_load_effects(base: ValueId) -> EffectSummary {
    let mut e = EffectSummary::pure();
    e.may_throw = true;
    e.reads.insert(Location::Elements(base));
    e
}

/// [`kernel_load_effects`] for a store: reads and writes the elements.
fn kernel_store_effects(base: ValueId) -> EffectSummary {
    let mut e = kernel_load_effects(base);
    e.writes.insert(Location::Elements(base));
    e
}

/// The reference evaluator and the raw byte model for the kernel's body,
/// `dst[i] = src[i]`, over `n` `scale`-byte elements.
///
/// The reference is plain Rust indexing over a `Vec<f64>` — the semantics a
/// conformant typed-array copy has. The raw model is what an eliminated
/// access becomes: an 8-byte little-endian read at `i * scale` and the
/// matching write. The two must agree **bit for bit**, including the NaN
/// payloads and the signed zeros a semantic copy is free to canonicalise
/// and a raw one is not (contract C5: strict FP, no reassociation).
fn assert_raw_copy_is_bit_exact_against_the_reference(n: usize, scale: usize) {
    let payloads: [u64; 8] = [
        0x0000_0000_0000_0000, // +0
        0x8000_0000_0000_0000, // -0
        0x7ff0_0000_0000_0001, // NaN with payload 1
        0x7ff8_0000_0000_0000, // a quiet NaN
        0x7ff4_0000_0000_0000, // a signalling NaN
        0xfff0_dead_beef_1234, // NaN with a large payload
        f64::INFINITY.to_bits(),
        f64::MIN_POSITIVE.to_bits(),
    ];
    assert!(payloads.len() >= n, "the payload table covers the kernel");

    // The reference: a conformant element copy, as little-endian bytes.
    let mut want: Vec<u8> = Vec::with_capacity(n * scale);
    for &p in &payloads[..n] {
        want.extend_from_slice(&p.to_le_bytes());
    }

    // The raw model: byte offsets, exactly as an eliminated access computes
    // them — the geometry the pass licensed (`scale`, `established_len`).
    let mut got: Vec<u8> = vec![0u8; n * scale];
    for i in 0..n {
        let off = i * scale;
        let word = u64::from_le_bytes(want[off..off + 8].try_into().expect("8 bytes"));
        got[off..off + 8].copy_from_slice(&word.to_le_bytes());
    }

    for i in 0..n {
        let off = i * scale;
        let want_bits = u64::from_le_bytes(want[off..off + 8].try_into().expect("8 bytes"));
        let got_bits = u64::from_le_bytes(got[off..off + 8].try_into().expect("8 bytes"));
        assert_eq!(
            got_bits, want_bits,
            "element {i}: the raw access diverged from the reference \
             ({got_bits:#x} vs {want_bits:#x})"
        );
    }
}

#[test]
fn a_kernel_shaped_typed_array_loop_eliminates_to_raw_accesses() {
    let supplied = kernel_witnesses(&{
        let (ids, ..) = kernel_build();
        ids
    });
    let (report, k) = kernel_run(&supplied);

    // With the full witness set T1 numeric runs first and installs the
    // typed-array rewrites itself: its rules cover exactly this case.
    assert!(report.t1.verified(), "T1: {:?}", report.t1.outcome);
    let t1 = report.t1.report().expect("T1 ran");
    assert!(
        t1.applied.iter().any(|t| t.inst() == k.load),
        "the load is rewritten: {:?}",
        t1.applied.iter().map(|t| t.inst()).collect::<Vec<_>>()
    );
    assert!(t1.applied.iter().any(|t| t.inst() == k.store));

    // So T1-mem must NOT rewrite the same instructions again: one rewrite
    // per instruction, and one charge against the transform budget. It sees
    // only the access no witness licenses, and refuses it honestly.
    assert!(
        report.t1_mem.verified(),
        "T1-mem: {:?}",
        report.t1_mem.outcome
    );
    let mem = report.t1_mem.report().expect("T1-mem ran");
    assert!(
        mem.applied.is_empty(),
        "no instruction may be rewritten twice: {:?}",
        mem.applied.iter().map(|t| t.inst).collect::<Vec<_>>()
    );
    assert_eq!(mem.helper_calls, vec![k.bad_load]);
    assert!(mem.unresolved_facts.is_empty());

    // The runner's accounting agrees: its total is exactly what the passes
    // installed, and T1-mem added nothing to it.
    let per_pass: usize = [
        report.t1.report().map_or(0, |r| r.applied.len()),
        report
            .t1_mem
            .report()
            .map_or(0, |r| r.applied.len()),
    ]
    .into_iter()
    .sum();
    assert_eq!(report.transforms_applied(), per_pass);

    // The elimination is real: both accesses are pure scalar reads/writes
    // of their buffer's elements, with no throw and no user code.
    for (inst, buf, write) in [(k.load, k.src, false), (k.store, k.dst, true)] {
        let e = &report.effects_after[&inst];
        assert!(!e.may_throw, "InstId({}) still may throw", inst.0);
        assert!(!e.may_call_user_code, "InstId({}) still may call", inst.0);
        assert!(e.reads.contains(&Location::Elements(buf)));
        assert_eq!(write, e.writes.contains(&Location::Elements(buf)));
    }

    // And the raw geometry the passes licensed is bit-exact against the
    // reference evaluator.
    assert_raw_copy_is_bit_exact_against_the_reference(KERNEL_N as usize, 8);
}

#[test]
fn a_unit_refusal_of_t1_still_gets_the_typed_memory_rewrites() {
    let (ids, ..) = kernel_build();
    let supplied = kernel_witnesses_forged(&ids);
    let (report, k) = kernel_run(&supplied);

    // T1's report is refused as a unit: one transform its independent
    // checker will not license takes the whole pass down, the two sound
    // typed-memory rewrites included. Nothing it proposed is installed.
    assert!(report.t1.rolled_back(), "T1: {:?}", report.t1.outcome);
    assert_eq!(report.rolled_back_passes(), vec!["T1"], "no cascade");
    // The producer still believed its own refinement — which is exactly why
    // the independent replay has to exist. What the *pipeline* ships for
    // these two sites comes from T1-mem, asserted below.
    let t1 = report.t1.report().expect("T1 ran");
    assert!(
        !t1.effects_after[&k.load].may_throw,
        "the producer believed its own refinement"
    );

    // T1-mem re-examines every typed-array site on its own — T1 installed
    // nothing, so nothing is excluded from its view — and installs the two
    // that are sound, with the established length re-derived from the image
    // rather than trusted from any witness.
    assert!(
        report.t1_mem.verified(),
        "T1-mem: {:?}",
        report.t1_mem.outcome
    );
    let mem = report.t1_mem.report().expect("T1-mem ran");
    assert_eq!(mem.applied.len(), 2, "the load and the store");
    let load = mem
        .applied
        .iter()
        .find(|t| t.inst == k.load)
        .expect("the load is rewritten");
    assert_eq!(load.kind, T1MemKind::Load);
    assert_eq!(load.buffer, k.src);
    assert_eq!(load.index, k.iv);
    assert_eq!(load.elem_kind, "Float64Array");
    assert_eq!(load.scale, 8, "f64 is 8 bytes");
    assert_eq!(
        load.established_len,
        KERNEL_N as u64,
        "the length is re-derived, not trusted"
    );
    assert!(!load.fact_refs.is_empty(), "C3 references are recorded");
    let store = mem
        .applied
        .iter()
        .find(|t| t.inst == k.store)
        .expect("the store is rewritten");
    assert_eq!(store.kind, T1MemKind::Store);
    assert_eq!(store.buffer, k.dst);
    assert_eq!(store.established_len, KERNEL_N as u64);

    // The poisoned access is refused, and the refusal names the interval
    // rather than the packaging gate.
    assert_eq!(mem.helper_calls, vec![k.bad_load]);
    assert!(mem.unresolved_facts.is_empty());
    match &mem.rejected[0].reason {
        jx_ir::opt::t1_mem::T1MemRejectReason::MissingFacts(missing) => assert!(
            missing
                .iter()
                .any(|f| matches!(f, T1Fact::InBounds(v, ..) if *v == k.bad_idx)),
            "the out-of-bounds interval must be named: {missing:?}"
        ),
        other => panic!("expected MissingFacts, got {other:?}"),
    }

    // The rollback is local: every later pass still ran, because the
    // pre-pass image is what they were handed.
    assert!(report.t2.verified(), "T2: {:?}", report.t2.outcome);
    assert!(report.t3.verified(), "T3: {:?}", report.t3.outcome);
    assert!(report.t4.verified(), "T4: {:?}", report.t4.outcome);
    assert!(report.t5.verified(), "T5: {:?}", report.t5.outcome);
    assert!(!report.is_clean());
    assert_eq!(report.stats.passes_rolled_back, 1);

    // What ships is the pure raw access for both sites.
    for (inst, buf, write) in [(k.load, k.src, false), (k.store, k.dst, true)] {
        let e = &report.effects_after[&inst];
        assert!(!e.may_throw && !e.may_call_user_code);
        assert!(e.reads.contains(&Location::Elements(buf)));
        assert_eq!(write, e.writes.contains(&Location::Elements(buf)));
    }

    // The eliminated loop is bit-exact against the reference evaluator.
    assert_raw_copy_is_bit_exact_against_the_reference(KERNEL_N as usize, 8);
}

#[test]
fn a_budget_that_refuses_t1_as_a_unit_still_fits_the_typed_memory_rewrites() {
    // T1 bundles the typed-memory rewrites with the integer arithmetic, so a
    // budget that fits the former but not the latter refuses T1 whole —
    // and T1-mem, which only needs the two typed-memory rewrites, fits.
    let (ids, ..) = kernel_build();
    let supplied = kernel_witnesses(&ids);
    let (ids, func, cfg, effects) = kernel_build();
    let report = run_pipeline(
        PipelineInput {
            func,
            cfg,
            effects,
            witnesses: WitnessTables {
                t1_supplied: supplied.clone(),
                t1_fact_ids: kernel_fact_ids(&supplied),
                ..WitnessTables::default()
            },
        },
        &PipelineBudgets {
            max_transforms: 2,
            ..PipelineBudgets::default()
        },
    );
    let k = ids;

    assert!(
        report.t1.rolled_back(),
        "T1's three rewrites cannot fit in two: {:?}",
        report.t1.outcome
    );
    assert!(
        report
            .t1
            .rollback_reason()
            .expect("a reason")
            .contains("transform budget")
    );
    assert!(
        report.t1_mem.verified(),
        "T1-mem: {:?}",
        report.t1_mem.outcome
    );
    assert_eq!(
        report
            .t1_mem
            .report()
            .expect("T1-mem ran")
            .applied
            .len(),
        2,
        "the two typed-memory rewrites fit"
    );
    assert_eq!(report.stats.transforms_applied, 2);
    assert_eq!(report.stats.passes_rolled_back, 1);
    // The budget is spent, so the remaining passes do not run at all.
    for (name, outcome) in [
        ("T2", &report.t2.outcome),
        ("T3", &report.t3.outcome),
        ("T4", &report.t4.outcome),
        ("T5", &report.t5.outcome),
    ] {
        assert_eq!(*outcome, PassOutcome::SkippedBudget, "{name} must not run");
    }
    assert_raw_copy_is_bit_exact_against_the_reference(KERNEL_N as usize, 8);
}

#[test]
fn a_tight_budget_rolls_t1_mem_back_on_its_own() {
    // One transform of currency and two typed-memory rewrites to install:
    // T1-mem has no per-pass knob, so the whole pass is refused rather than
    // half-installed, and the generic path is what ships for both sites.
    let (ids, ..) = kernel_build();
    let supplied = kernel_witnesses_forged(&ids);
    let (ids, func, cfg, effects) = kernel_build();
    let report = run_pipeline(
        PipelineInput {
            func,
            cfg,
            effects,
            witnesses: WitnessTables {
                t1_supplied: supplied.clone(),
                t1_fact_ids: kernel_fact_ids(&supplied),
                ..WitnessTables::default()
            },
        },
        &PipelineBudgets {
            max_transforms: 1,
            ..PipelineBudgets::default()
        },
    );
    let k = ids;

    assert!(report.t1.rolled_back(), "T1: {:?}", report.t1.outcome);
    assert!(
        report.t1_mem.rolled_back(),
        "T1-mem's two rewrites cannot fit in one: {:?}",
        report.t1_mem.outcome
    );
    assert!(
        report
            .t1_mem
            .rollback_reason()
            .expect("a reason")
            .contains("transform budget")
    );
    assert_eq!(report.rolled_back_passes(), vec!["T1", "T1-mem"]);
    assert_eq!(report.stats.transforms_applied, 0);
    assert!(report.kept_generic());
    // Nothing was installed, so the shipped effect map is the generic one.
    assert!(report.effects_after[&k.load].may_throw);
    assert!(report.effects_after[&k.store].may_throw);
}

#[test]
fn a_tampered_t1_mem_report_is_refused_by_the_runners_own_replay() {
    // Drive the pipeline's disposition directly with hand-tampered reports,
    // the same discipline the T2/T3/T4 tampered cases use: the producer is
    // not the only thing that has to agree with a rewrite.
    let (ids, func, cfg, effects) = kernel_build();
    let supplied = kernel_witnesses(&ids);
    let (insts, inst_block, value_inst) = flat(&func);
    let ids_map = kernel_fact_ids(&supplied);
    let view = T1MemFunction {
        cfg: &cfg,
        insts: &insts,
        inst_block: &inst_block,
        value_inst: &value_inst,
        effects: &effects,
        supplied: &supplied,
        fact_ids: &ids_map,
    };
    let facts = build_t1_mem_fact_set(&view);
    let sites = discover_t1_mem_sites(&view);
    let mut verifier = IndependentVerifier::new();
    let honest = run_t1_mem_pass(&view, &mut verifier);
    assert_eq!(honest.applied.len(), 2, "the load and the store");
    assert!(reverify_t1_mem(&honest, &view, &facts, &effects, &sites).is_ok());

    // (a) A length the image does not prove. The producer's own gate never
    //     re-derives it from the report, so only the replay catches this.
    let mut t = honest.clone();
    t.applied[0].established_len = 1 << 20;
    let err = reverify_t1_mem(&t, &view, &facts, &effects, &sites).unwrap_err();
    assert!(err.contains("the image proves"), "{err}");

    // (b) Operands the op does not have.
    let mut t = honest.clone();
    t.applied[0].index = ids.dst;
    let err = reverify_t1_mem(&t, &view, &facts, &effects, &sites).unwrap_err();
    assert!(err.contains("operands"), "{err}");

    // (c) A scale the claimed element kind does not have.
    let mut t = honest.clone();
    t.applied[0].scale = 4;
    let err = reverify_t1_mem(&t, &view, &facts, &effects, &sites).unwrap_err();
    assert!(err.contains("element scale"), "{err}");

    // (d) An element kind no witness establishes for the buffer. The fact
    //     producer hardcodes `Float64Array` for every typed-array op, so a
    //     second kind for one buffer is a contradiction, never a choice.
    let mut t = honest.clone();
    t.applied[0].elem_kind = "Int32Array";
    t.applied[0].scale = 4;
    let err = reverify_t1_mem(&t, &view, &facts, &effects, &sites).unwrap_err();
    assert!(err.contains("element kind"), "{err}");

    // (e) One instruction rewritten twice: two charges for one rewrite.
    let mut t = honest.clone();
    t.applied.push(t.applied[0].clone());
    let err = reverify_t1_mem(&t, &view, &facts, &effects, &sites).unwrap_err();
    assert!(err.contains("rewritten twice"), "{err}");

    // (f) A site the report does not account for.
    let mut t = honest.clone();
    t.helper_calls.clear();
    let err = reverify_t1_mem(&t, &view, &facts, &effects, &sites).unwrap_err();
    assert!(
        err.contains("does not account for every discovered site"),
        "{err}"
    );

    // (g) A witness with no `FactId`: the artifact cannot be serialized into
    //     a proof package, so it is not installed (C3/F6).
    let mut t = honest.clone();
    t.unresolved_facts.insert(T1Fact::GcPin(ids.src));
    let err = reverify_t1_mem(&t, &view, &facts, &effects, &sites).unwrap_err();
    assert!(err.contains("cannot be serialized"), "{err}");

    // (h) An index interval the buffer does not contain — the `index >=
    //     length` trap, which the producer's per-witness gate would let
    //     through as long as the payload is not self-contradictory.
    let mut forged = supplied.clone();
    forged.remove(&T1Fact::InBounds(ids.iv, 0, KERNEL_N as u64));
    forged.insert(T1Fact::InBounds(ids.iv, 0, 5));
    let forged_ids = kernel_fact_ids(&forged);
    let forged_view = T1MemFunction {
        cfg: &cfg,
        insts: &insts,
        inst_block: &inst_block,
        value_inst: &value_inst,
        effects: &effects,
        supplied: &forged,
        fact_ids: &forged_ids,
    };
    let forged_facts = build_t1_mem_fact_set(&forged_view);
    let mut verifier = IndependentVerifier::new();
    let proposed = run_t1_mem_pass(&forged_view, &mut verifier);
    assert_eq!(
        proposed.applied.len(),
        2,
        "the producer believed its own payload"
    );
    let err = reverify_t1_mem(&proposed, &forged_view, &forged_facts, &effects, &sites).unwrap_err();
    assert!(err.contains("does not license"), "{err}");
}

#[test]
fn a_call_before_the_access_rolls_t1_mem_back() {
    // The producer's effect gate looks only at the access's own summary, so
    // a call earlier in the same block is invisible to it. The runner's
    // replay scans the block, because a call may run arbitrary code that
    // detaches, resizes or frees the backing store between fact
    // establishment and the access — invalidating `StableBacking` and the
    // GC pin. This is the F3 case: a valid fact is not a valid rewrite.
    let mut p = Pieces::new();
    let b0 = p.block();
    let n = p.value();
    p.emit(
        b0,
        PcOp::Const {
            val: PcConst::Int(KERNEL_N),
        },
        n,
        EffectSummary::pure(),
    );
    let buf = p.value();
    p.emit(b0, PcOp::AllocArray { len: n }, buf, EffectSummary::pure());
    let kind_result = p.value();
    p.emit(
        b0,
        PcOp::TypedArrayKind {
            arr: buf,
            kind: "Float64Array",
        },
        kind_result,
        EffectSummary::pure(),
    );
    let callee = p.value();
    p.emit_void_at(
        b0,
        InstId(500),
        PcOp::Call {
            callee,
            args: Vec::new(),
        },
        generic_call_effects(),
    );
    // A parameter index, witnessed below. A *constant* index would be
    // imaged with the degenerate half-open payload `InBounds(v, k, k)` the
    // producer emits for one, which every independent checker refuses as an
    // empty interval — a different (and pre-existing) refusal, not the one
    // this case is about.
    let idx = p.value();
    let v = p.value();
    let load = p.emit(
        b0,
        PcOp::TypedArrayLoad { arr: buf, idx },
        v,
        kernel_load_effects(buf),
    );
    p.term(b0, Terminator::Return { value: Some(v) });

    let mut func = PcssaFunction::new(BlockId(0));
    func.blocks = p.blocks;
    func.insts = p.insts;
    func.terminators = p.terms;
    for (&val, &inst) in &p.value_inst {
        func
            .value_defs
            .insert(val, ValueDefinition::Instruction(inst));
    }
    func
        .value_defs
        .insert(callee, ValueDefinition::Parameter(ParamId(1)));
    func
        .value_defs
        .insert(idx, ValueDefinition::Parameter(ParamId(2)));

    let supplied: HashSet<T1Fact> = [
        T1Fact::NonNull(buf),
        T1Fact::GcPin(buf),
        T1Fact::ExactInteger(idx),
        T1Fact::IntRange(idx, 0, KERNEL_N - 1),
        T1Fact::InBounds(idx, 0, KERNEL_N as u64),
        T1Fact::NoByteOffsetOverflow(buf, idx, 8),
    ]
    .into_iter()
    .collect();
    let (insts, inst_block, value_inst) = flat(&func);
    let ids: BTreeMap<T1Fact, FactId> = supplied
        .iter()
        .enumerate()
        .map(|(i, f)| (*f, FactId(i as u64 + 1)))
        .collect();
    let view = T1MemFunction {
        cfg: &p.cfg,
        insts: &insts,
        inst_block: &inst_block,
        value_inst: &value_inst,
        effects: &p.effects,
        supplied: &supplied,
        fact_ids: &ids,
    };
    let facts = build_t1_mem_fact_set(&view);
    let sites = discover_t1_mem_sites(&view);
    let mut verifier = IndependentVerifier::new();
    let report = run_t1_mem_pass(&view, &mut verifier);
    assert_eq!(
        report.applied.len(),
        1,
        "the producer's own gate does not see the call"
    );
    assert_eq!(report.applied[0].inst, load);
    let err = reverify_t1_mem(&report, &view, &facts, &p.effects, &sites).unwrap_err();
    assert!(err.contains("may re-enter"), "{err}");
    assert!(err.contains("InstId(500)"), "{err}");
}

#[test]
fn the_kernel_image_is_deterministic_through_the_runner() {
    // The SPP gate is a process-global env var, so a gate-on test running
    // concurrently can flip it between the two runs below and the report
    // stops being comparable. Hold the gate lock with the gate forced off:
    // determinism is about the image and the six passes, and the SPP stage
    // has its own determinism tests.
    with_spp_gate(false, || {
        let (ids, ..) = kernel_build();
        let supplied = kernel_witnesses_forged(&ids);
        let (a, ka) = kernel_run(&supplied);
        let (b, kb) = kernel_run(&supplied);
        assert_eq!(ka.load, kb.load, "the ids are stable across builds");

        assert_eq!(a.stats, b.stats, "the report is a pure function of the input");
        assert_eq!(a.t1_mem.outcome, b.t1_mem.outcome);
        assert_eq!(a.effects_after, b.effects_after);
        assert_eq!(a.func_after.insts, b.func_after.insts);
        let ma = a.t1_mem.report().expect("T1-mem ran");
        let mb = b.t1_mem.report().expect("T1-mem ran");
        assert_eq!(ma.applied, mb.applied, "the same rewrites in the same order");
        assert_eq!(ma.rejected, mb.rejected);
        assert_eq!(ma.fact_refs, mb.fact_refs);
        assert_eq!(ma.facts_used, mb.facts_used);
        assert!(a.timings.t1_mem_ns > 0, "T1-mem is timed on its own");
    });
}

#[test]
fn per_pass_counts_and_timing_on_the_kernel_shaped_images() {
    // The BASELINE admission gates measure compilation time and the benefit
    // of every optimization, so the runner records both. This is a
    // structural check plus a print: the numbers themselves are only
    // meaningful against a baseline, which the gate harness owns.
    let (ids, ..) = kernel_build();
    let (clean, kc) = kernel_run(&kernel_witnesses(&ids));
    let (forged, kf) = kernel_run(&kernel_witnesses_forged(&ids));
    assert_eq!(kc.load, kf.load, "the ids are stable across builds");

    let t = &clean.timings;
    assert!(t.total_ns > 0, "the runner must time itself");
    assert!(
        t.total_ns >= t.t1_ns + t.t1_mem_ns + t.t2_ns + t.t3_ns + t.t4_ns + t.t5_ns,
        "the total must cover every pass"
    );

    println!(
        "kernel image: total={}ns t1={}ns t1_mem={}ns t2={}ns t3={}ns t4={}ns \
         t5={}ns",
        t.total_ns, t.t1_ns, t.t1_mem_ns, t.t2_ns, t.t3_ns, t.t4_ns, t.t5_ns
    );
    println!(
        "kernel image, clean witnesses: t1={} applied, t1_mem={} applied / {} \
         helper, {} transforms installed, {} rolled back",
        clean.t1.report().map_or(0, |r| r.applied.len()),
        clean.t1_mem.report().map_or(0, |r| r.applied.len()),
        clean
            .t1_mem
            .report()
            .map_or(0, |r| r.helper_calls.len()),
        clean.transforms_applied(),
        clean.stats.passes_rolled_back,
    );
    println!(
        "kernel image, forged witnesses: t1={} applied (rolled back: {}), \
         t1_mem={} applied / {} helper, {} transforms installed",
        forged.t1.report().map_or(0, |r| r.applied.len()),
        forged.t1.rolled_back(),
        forged.t1_mem.report().map_or(0, |r| r.applied.len()),
        forged
            .t1_mem
            .report()
            .map_or(0, |r| r.helper_calls.len()),
        forged.transforms_applied(),
    );

    // The split is what the measurement is about: the same image, the same
    // witnesses except one poisoned pair, and the typed-memory rewrites
    // survive the unit refusal of the pass that bundles them.
    assert_eq!(clean.t1_mem.report().map_or(0, |r| r.applied.len()), 0);
    assert_eq!(forged.t1_mem.report().map_or(0, |r| r.applied.len()), 2);
    assert_eq!(forged.transforms_applied(), 2);
}

// ---------------------------------------------------------------------------
// 7. Raw buffer ops: a lowered image is offered to no pass
//
// The passes consume a *semantic* image. A **lowered machine** image — what
// the Metal bridge and both backends' proof-gated stages hand this runner —
// is a different thing: its element addresses are `Gep`s, its arithmetic is
// `Bin`, its buffer base is a machine `Alloc`, and its element accesses are
// `RawLoad`/`RawStore`. Projected into this vocabulary those become
// `PcOp::Other` and `PcOp::Load`/`PcOp::Store`, and the projection is lossy
// in the one place that matters: a `RawStore`'s `ty` is the stored element's
// width while its instruction's declared type is `Void`, so re-rendering one
// from `PcOp::Store` narrows a double store to nothing. That is a wrong
// answer rather than a slow one — `spectral` answers `-Infinity` and a
// for-of literal answers `NaN` when it happens.
//
// What this section pins is the runner's own answer to it, in two limbs:
//
//   * **the pre-pass decline** — an image carrying a raw buffer access at an
//     address no pass models is offered to no pass at all, so nothing is
//     proposed and nothing is installed; and
//   * **the image-level replay** — a report that *did* rewrite one is
//     refused by `reverify_t4`, which is the second opinion that catches a
//     producer which got such an image anyway.
//
// The A/B below is what makes the decline load-bearing rather than
// decorative: the very same fixture with the one protected access removed is
// an image every pass runs over and rewrites, exactly as it always did.
// ---------------------------------------------------------------------------

/// The machine ops a lowered image carries, in the projection the bridge
/// applies: a `Gep` and a machine `Alloc` are `PcOp::Other`, and a
/// `RawLoad`/`RawStore` is `PcOp::Load`/`PcOp::Store`.
const GEP: InstId = iid(3000);
const GEP_VAL: ValueId = vid(300);
const RAW_LOAD: InstId = iid(3001);
const RAW_LOAD_VAL: ValueId = vid(301);
const RAW_STORE: InstId = iid(3002);

/// One pass's disposition, read through one type so the six heterogeneous
/// `PassResult`s of a report can be walked in a loop.
trait Disposition {
    fn outcome(&self) -> &PassOutcome;
    /// Did the pass actually run (so a report exists)?
    fn ran(&self) -> bool;
}

impl<T> Disposition for PassResult<T> {
    fn outcome(&self) -> &PassOutcome {
        &self.outcome
    }
    fn ran(&self) -> bool {
        self.report().is_some()
    }
}

/// The six passes of one report, in chain order.
fn passes(r: &PipelineReport) -> Vec<(&'static str, &dyn Disposition)> {
    vec![
        ("T1", &r.t1 as &dyn Disposition),
        ("T1-mem", &r.t1_mem),
        ("T2", &r.t2),
        ("T3", &r.t3),
        ("T4", &r.t4),
        ("T5", &r.t5),
    ]
}

/// The combined image plus one machine buffer access: a `Gep` and a raw load
/// and store through it, in the entry block.
fn lowered_image() -> (PcssaFunction, Cfg, HashMap<InstId, EffectSummary>) {
    let (mut func, cfg, effects) = combined_image();
    // The `Gep` — an op no pass models, exactly as a lowered image has it.
    func.insts.insert(GEP, PcOp::Other);
    func.value_defs.insert(GEP_VAL, ValueDefinition::Instruction(GEP));
    // The raw load and store through it. Their address is the `Gep`'s result,
    // which is not an allocation this image made, so they are protected.
    func.insts.insert(
        RAW_LOAD,
        PcOp::Load {
            addr: GEP_VAL,
            offset: 0,
        },
    );
    func.value_defs
        .insert(RAW_LOAD_VAL, ValueDefinition::Instruction(RAW_LOAD));
    func.insts.insert(
        RAW_STORE,
        PcOp::Store {
            addr: GEP_VAL,
            offset: 0,
            val: RAW_LOAD_VAL,
        },
    );
    // Appended to the entry block's list. `run_pipeline` re-syncs the CFG's
    // block lists from the image on entry, so only the image is edited here.
    func.blocks
        .get_mut(&BlockId(0))
        .expect("the entry block")
        .extend([GEP, RAW_LOAD, RAW_STORE]);
    (func, cfg, effects)
}

/// A raw access on an allocation this image made is a **field access**, not a
/// buffer access, and the guard must not touch it.
///
/// This is the narrowness half. T4's whole job is promoting exactly this
/// shape, so a guard that fired on every `PcOp::Load`/`Store` would delete
/// the pass rather than protect it.
#[test]
fn a_raw_access_on_an_allocation_is_still_a_field_access() {
    let mut p = Pieces::new();
    let entry = p.block();
    let size = p.value();
    p.emit(
        entry,
        PcOp::Const {
            val: PcConst::Int(24),
        },
        size,
        EffectSummary::pure(),
    );
    let obj = p.value();
    p.emit(entry, PcOp::Alloc { size }, obj, EffectSummary::pure());
    let v = p.value();
    p.emit(
        entry,
        PcOp::Const {
            val: PcConst::Int(7),
        },
        v,
        EffectSummary::pure(),
    );
    p.emit_void_at(
        entry,
        iid(50),
        PcOp::Store {
            addr: obj,
            offset: 8,
            val: v,
        },
        EffectSummary::pure(),
    );
    let loaded = p.value();
    p.emit_at(
        entry,
        iid(51),
        loaded,
        PcOp::Load {
            addr: obj,
            offset: 8,
        },
        EffectSummary::pure(),
    );
    p.term(entry, Terminator::Return { value: Some(loaded) });

    let mut func = PcssaFunction::new(entry);
    func.blocks = p.blocks;
    func.insts = p.insts;
    func.terminators = p.terms;
    for (&val, &inst) in &p.value_inst {
        func
            .value_defs
            .insert(val, ValueDefinition::Instruction(inst));
    }

    assert!(
        protected_insts(&func).is_empty(),
        "a field access on an allocation is not a buffer access: {:?}",
        protected_insts(&func)
    );
    assert!(
        check_raw_ops_untouched(&func, &func).is_ok(),
        "and there is nothing to protect"
    );
}

/// The combined image — every pass's site, every witness — still runs and
/// rewrites. The A/B control for the decline below: the only difference is
/// the one protected access.
#[test]
fn the_same_image_without_the_buffer_access_is_offered_to_every_pass() {
    let report = run_pipeline(input(), &budgets());
    assert!(report.is_clean(), "no pass may be rolled back: {:?}", report.rolled_back_passes());
    for (name, r) in passes(&report) {
        assert_eq!(*r.outcome(), PassOutcome::Verified, "{name}");
        assert!(r.ran(), "{name} ran");
    }
    assert!(
        report.transforms_applied() > 0,
        "the fixture is one the chain really rewrites, so the decline below \
         is about the buffer access and not about an empty image"
    );
}

/// An image carrying a raw buffer access is offered to no pass, and comes
/// back bit-identical.
///
/// Every limb of the fail-closed contract is checked: no pass ran (so no
/// report exists to mis-read), nothing was installed, the image is the one
/// the runner was handed instruction for instruction, the effect map is
/// untouched, and the reason names the op that was off limits.
#[test]
fn a_lowered_buffer_image_is_offered_to_no_pass() {
    let (func, cfg, effects) = lowered_image();
    let protected = protected_insts(&func);
    assert_eq!(
        protected,
        BTreeSet::from([RAW_LOAD, RAW_STORE]),
        "both raw accesses are off limits — their address is the GEP's \
         result, which is not an allocation this image made"
    );

    let report = run_pipeline(
        PipelineInput {
            func: func.clone(),
            cfg,
            effects: effects.clone(),
            witnesses: witnesses(),
        },
        &budgets(),
    );

    for (name, r) in passes(&report) {
        let PassOutcome::RolledBack { reason } = r.outcome() else {
            panic!("{name}: the runner must refuse, not run: {:?}", r.outcome());
        };
        assert!(!r.ran(), "{name} was not offered the image");
        assert!(
            reason.contains("raw buffer access"),
            "{name}: the reason names the guard: {reason}"
        );
        assert!(
            reason.contains(&format!("InstId({})", RAW_LOAD.0)),
            "{name}: the reason names the op: {reason}"
        );
    }
    assert!(!report.is_clean());
    assert!(report.kept_generic());
    assert_eq!(report.transforms_applied(), 0);

    // The image is the one the runner was handed — instruction for
    // instruction, block list for block list, terminator for terminator.
    assert_eq!(report.func_after.insts, func.insts);
    assert_eq!(report.func_after.blocks, func.blocks);
    assert_eq!(report.func_after.terminators, func.terminators);
    assert_eq!(report.func_after.value_defs, func.value_defs);
    // `Phi` carries no `PartialEq`, so the φ map is compared by its debug
    // rendering — which is also the honest check, since a φ's operands are
    // keyed by `EdgeId` and a renumbered edge would show up there.
    assert_eq!(
        format!("{:?}", report.func_after.phis),
        format!("{:?}", func.phis),
        "the φ map is the one the runner was handed"
    );
    assert_eq!(report.func_after.entry, func.entry);
    // And the effect map, which is the other half of the chain's state.
    assert_eq!(report.effects_after, effects);

    // Accounting: six passes visited, none verified, none skipped for
    // budget — the refusal is the runner's own, not the budget's.
    assert_eq!(report.stats.passes_run, 6);
    assert_eq!(report.stats.passes_verified, 0);
    assert_eq!(report.stats.passes_rolled_back, 6);
    assert_eq!(report.stats.passes_skipped, 0);
    assert_eq!(report.stats.transforms_proposed, 0);
    assert_eq!(report.stats.transforms_applied, 0);
    assert_eq!(
        report.stats.instructions_before,
        report.stats.instructions_after
    );
}

/// A report that rewrote a raw buffer access is refused, and the refusal is
/// about the rewrite rather than about the promotion beside it.
///
/// The adversarial half, driven the way every other pass's replay is driven
/// here: the producer is handed an image it may rewrite, its honest report is
/// accepted, and the *same* report with the protected access rewritten is
/// refused. Showing the honest report pass first is what makes the check
/// non-vacuous — a replay that refused everything would "catch" the tamper
/// for the wrong reason.
#[test]
fn a_report_that_rewrites_a_raw_buffer_access_is_refused() {
    // A promotable two-field object (whose field accesses are *not*
    // protected) beside one machine buffer access (which is).
    let mut p = Pieces::new();
    let entry = p.block();
    let size = p.value();
    p.emit(
        entry,
        PcOp::Const {
            val: PcConst::Int(24),
        },
        size,
        EffectSummary::pure(),
    );
    let obj = p.value();
    p.emit(entry, PcOp::Alloc { size }, obj, EffectSummary::pure());
    let a = p.value();
    p.emit(
        entry,
        PcOp::Const {
            val: PcConst::Int(1),
        },
        a,
        EffectSummary::pure(),
    );
    p.emit_void_at(
        entry,
        iid(50),
        PcOp::Store {
            addr: obj,
            offset: 8,
            val: a,
        },
        EffectSummary::pure(),
    );
    let loaded = p.value();
    p.emit_at(
        entry,
        iid(51),
        loaded,
        PcOp::Load {
            addr: obj,
            offset: 8,
        },
        EffectSummary::pure(),
    );
    // The buffer access: a `Gep` and a raw store through it, fed by the
    // promotable object's field — so the producer's own promotion rewrites
    // the raw store's operand, which is exactly the rewrite the guard exists
    // to refuse.
    let gep_val = p.value();
    p.emit_at(entry, GEP, gep_val, PcOp::Other, EffectSummary::pure());
    p.emit_void_at(
        entry,
        RAW_STORE,
        PcOp::Store {
            addr: gep_val,
            offset: 0,
            val: loaded,
        },
        EffectSummary::pure(),
    );
    p.term(
        entry,
        Terminator::Return {
            value: Some(gep_val),
        },
    );

    let mut func = PcssaFunction::new(entry);
    func.blocks = p.blocks;
    func.insts = p.insts;
    func.terminators = p.terms;
    for (&val, &inst) in &p.value_inst {
        func
            .value_defs
            .insert(val, ValueDefinition::Instruction(inst));
    }
    let effects = p.effects.clone();

    assert_eq!(
        protected_insts(&func),
        BTreeSet::from([RAW_STORE]),
        "the raw store is off limits; the field access on the allocation \
         is not, and neither is the GEP that computes the address"
    );

    let view = T4Function {
        func: &func,
        effects: &effects,
        fact_ids: &HashMap::new(),
        max_promotions: T4_MAX_PROMOTIONS,
        max_rounds: T4_MAX_ROUNDS,
    };
    let sites = discover_t4_sites(&func);
    let mut verifier = IndependentVerifier::new();
    let report: T4PassReport = run_t4_pass(&view, &mut verifier);

    // The producer, handed the image directly, really does rewrite the raw
    // store — its promotion forwards the field load into the store's value
    // operand. That is the load-bearing half of the evidence: the guard is
    // not refusing a hypothetical, it is refusing what the pass actually
    // does when the runner's own decline is bypassed.
    assert_ne!(
        report.func_after.insts.get(&RAW_STORE),
        func.insts.get(&RAW_STORE),
        "the producer rewrites the raw store, so the runner must not offer \
         it the image"
    );
    let err = reverify_t4(&report, &func, &sites)
        .expect_err("a rewrite of a raw buffer access must be refused");
    assert!(
        err.contains("raw buffer access"),
        "the refusal names the guard: {err}"
    );
    assert!(
        err.contains(&format!("InstId({})", RAW_STORE.0)),
        "and the op it refused: {err}"
    );
}

/// The same replay accepts a report that left the raw store alone, so the
/// refusal above is about the rewrite and not about the image.
///
/// A checker that refused every image carrying a protected access would
/// "catch" the tamper for the wrong reason, and would also refuse the
/// ordinary case. This is the control that rules that out: the only
/// difference from the fixture above is that the raw store's value is a
/// constant rather than the promotable object's field, so the producer has
/// no reason to touch it — and then a hand-tampered rewrite of it is still
/// refused.
#[test]
fn a_report_that_left_the_raw_store_alone_is_accepted() {
    let mut p = Pieces::new();
    let entry = p.block();
    let size = p.value();
    p.emit(
        entry,
        PcOp::Const {
            val: PcConst::Int(24),
        },
        size,
        EffectSummary::pure(),
    );
    let obj = p.value();
    p.emit(entry, PcOp::Alloc { size }, obj, EffectSummary::pure());
    let a = p.value();
    p.emit(
        entry,
        PcOp::Const {
            val: PcConst::Int(1),
        },
        a,
        EffectSummary::pure(),
    );
    p.emit_void_at(
        entry,
        iid(50),
        PcOp::Store {
            addr: obj,
            offset: 8,
            val: a,
        },
        EffectSummary::pure(),
    );
    let loaded = p.value();
    p.emit_at(
        entry,
        iid(51),
        loaded,
        PcOp::Load {
            addr: obj,
            offset: 8,
        },
        EffectSummary::pure(),
    );
    // The buffer access, fed by the constant rather than by the field, so
    // the promotion has no reason to reach it.
    let gep_val = p.value();
    p.emit_at(entry, GEP, gep_val, PcOp::Other, EffectSummary::pure());
    p.emit_void_at(
        entry,
        RAW_STORE,
        PcOp::Store {
            addr: gep_val,
            offset: 0,
            val: a,
        },
        EffectSummary::pure(),
    );
    p.term(entry, Terminator::Return { value: Some(loaded) });

    let mut func = PcssaFunction::new(entry);
    func.blocks = p.blocks;
    func.insts = p.insts;
    func.terminators = p.terms;
    for (&val, &inst) in &p.value_inst {
        func
            .value_defs
            .insert(val, ValueDefinition::Instruction(inst));
    }
    let effects = p.effects.clone();

    let fact_ids: HashMap<Fact, FactId> = HashMap::from([
        (Fact::NoEscape(obj), FactId(30)),
        (Fact::NoCapture(obj), FactId(10)),
        (Fact::IdentityPreserved(obj), FactId(20)),
    ]);
    let view = T4Function {
        func: &func,
        effects: &effects,
        fact_ids: &fact_ids,
        max_promotions: T4_MAX_PROMOTIONS,
        max_rounds: T4_MAX_ROUNDS,
    };
    let sites = discover_t4_sites(&func);
    let mut verifier = IndependentVerifier::new();
    let report: T4PassReport = run_t4_pass(&view, &mut verifier);

    assert_eq!(
        report.func_after.insts.get(&RAW_STORE),
        func.insts.get(&RAW_STORE),
        "the producer left the raw store alone, so there is nothing to refuse"
    );
    reverify_t4(&report, &func, &sites)
        .expect("a report that left the raw store alone is accepted");

    // And the tamper is still caught: the same report with the raw store
    // rewritten in place, every instruction id surviving.
    let mut tampered = report;
    tampered.func_after.insts.insert(
        RAW_STORE,
        PcOp::Const {
            val: PcConst::Int(0),
        },
    );
    let err = reverify_t4(&tampered, &func, &sites)
        .expect_err("a rewrite of a raw buffer access must be refused");
    assert!(
        err.contains("raw buffer access") && err.contains(&format!("InstId({})", RAW_STORE.0)),
        "the refusal names the guard and the op: {err}"
    );
}

// ---------------------------------------------------------------------------
// The chain must never change an observable value
//
// The unit tests above pin the runner's contract over a hand-built image.
// This one pins the thing the contract exists for, end to end against the
// real driver: with `JX_BRIDGE_PIPELINE` on, the two shapes whose lowered
// images carry raw buffer accesses answer exactly what the stock run answers
// — `spectral`'s frozen checksum, not `-Infinity`, and the for-of literal's
// sum, not `NaN`. The chain used to be non-deterministic here as well, so
// the chained run is repeated rather than sampled once.
// ---------------------------------------------------------------------------

/// Run the driver on `src` with `--tier=metal-only`, with the chain gate set
/// to `gate` (`None` leaves it unset, which is the stock configuration).
fn run_jx(gate: Option<&str>, src: &str) -> (Option<i32>, String, String) {
    let dir = std::env::temp_dir().join("jx-raw-op-guard");
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join(format!("p_{}.js", std::process::id()));
    std::fs::write(&path, src).expect("write the scratch program");
    let mut cmd = std::process::Command::new(env!("CARGO_BIN_EXE_jx"));
    cmd.arg("--tier=metal-only")
        .arg(&path)
        .env_remove("JX_FORCE_VM")
        .env_remove("JX_BRIDGE_PIPELINE");
    if let Some(g) = gate {
        cmd.env("JX_BRIDGE_PIPELINE", g);
    }
    let out = cmd.output().expect("spawn jx");
    let _ = std::fs::remove_file(&path);
    (
        out.status.code(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn the_chain_never_changes_an_observable_value() {
    // `spectral`: two private stack buffers, read and written through GEPs in
    // counted loops. The frozen checksum is 0; the chain used to answer
    // `Infinity` or `-Infinity`, differently on each run.
    let spectral = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("bench/jx/spectral.js"),
    )
    .expect("read bench/jx/spectral.js");
    let (code, stock, _) = run_jx(None, &spectral);
    assert_eq!(code, Some(0), "spectral must be admitted with the gate off");
    assert_eq!(stock.trim(), "0", "spectral's frozen checksum");
    for attempt in 0..4 {
        let (code, chained, _) = run_jx(Some("1"), &spectral);
        assert_eq!(
            code,
            Some(0),
            "attempt {attempt}: spectral must still be admitted with the chain on"
        );
        assert_eq!(
            chained.trim(),
            "0",
            "attempt {attempt}: the chain changed spectral's answer to {chained:?}"
        );
    }

    // A for-of over an array literal: one private stack buffer, read through
    // a GEP. The stock run answers 7.5; the chain used to answer `NaN`.
    let forof = "var s = 0; for (var x of [1.5, 2.5, 3.5]) { s += x; } print(s);\n";
    let (code, stock, _) = run_jx(None, forof);
    assert_eq!(code, Some(0), "the for-of shape must be admitted");
    assert_eq!(stock.trim(), "7.5", "the stock answer");
    let (code, chained, _) = run_jx(Some("1"), forof);
    assert_eq!(code, Some(0), "the for-of shape must still be admitted");
    assert_eq!(
        chained.trim(),
        "7.5",
        "the chain changed the for-of answer to {chained:?}"
    );
}

#[cfg(feature = "llvm-backend")]
mod proof_gated_emit_stage {
    // The proof-gated emit stage only exists when the LLVM backend is
    // compiled in: `jx_ir::backend::llvm` is `#[cfg(feature = "llvm-backend")]`,
    // so the import and every user of it live inside this gated module.
    use super::*;
    use jx_ir::backend::llvm::pipeline::{
        run_proof_gated_emit_stage, staged_tag, ProofGatedEmitOutcome, ProofGatedEmitReport,
        StagedFunction,
    };

    // ---------------------------------------------------------------------------
    // The proof-gated emit stage over a staged image
    //
    // `run_proof_gated_emit_stage` is the wiring that makes the proof-gated
    // stage reachable from artifact emission. The emit-gate round built the
    // registry and the `.jxproof` record; what this section pins is the
    // **carrying API**: that the witness tables and the established fact
    // families a stager publishes on a `StagedFunction` actually reach
    // `opt::pipeline`, so the passes fire on a staged image instead of
    // skipping it for want of anything to stand on.
    //
    // The image is the M3 kernel shape as a *machine* view that still carries
    // the pre-lowering semantic ops under `staged_tag` tags — the same
    // discipline `tests/metal_artifact.rs` uses, over the same program the
    // kernel-shaped section above feeds the runner directly. What is measured
    // is the stage's behaviour over the real chain report, not generated code:
    // a machine view carries no effect map, so a typed-memory refinement
    // installs nothing into it and the generic path is what ships.
    // ---------------------------------------------------------------------------

    // The staged kernel's id plan. Stated as constants so the fixture and the
    // assertions that name its sites cannot drift apart.
    //
    // The four pooled immediates (`S_POOL_*`) are phantom values: they have a
    // constant-pool definition and no instruction, and a `CONST`-tagged
    // instruction names one so the semantic image gets a `PcOp::Const` whose
    // result the allocation's length can be traced back to. That is the whole
    // point of the tag — a machine instruction carries no immediate, so
    // without it a staged view cannot name the length its allocations have and
    // the typed-memory package's re-derived length proves nothing.
    const S_N: ValueId = vid(1);
    const S_FOUR: ValueId = vid(2);
    const S_SRC: ValueId = vid(3);
    const S_DST: ValueId = vid(4);
    const S_BAD: ValueId = vid(5);
    const S_I0: ValueId = vid(6);
    const S_ONE: ValueId = vid(7);
    const S_IV: ValueId = vid(8);
    const S_COND: ValueId = vid(9);
    const S_V: ValueId = vid(10);
    const S_INC: ValueId = vid(11);
    const S_BAD_IDX: ValueId = vid(12);
    const S_BAD_V: ValueId = vid(13);
    const S_POOL_N: ValueId = vid(20);
    const S_POOL_FOUR: ValueId = vid(21);
    const S_POOL_I0: ValueId = vid(22);
    const S_POOL_ONE: ValueId = vid(23);

    const I_N: InstId = iid(0);
    const I_SRC: InstId = iid(1);
    const I_DST: InstId = iid(2);
    const I_FOUR: InstId = iid(3);
    const I_BAD: InstId = iid(4);
    const I_I0: InstId = iid(5);
    const I_ONE: InstId = iid(6);
    const I_BAD_LOAD: InstId = iid(7);
    const I_CMP: InstId = iid(8);
    const I_LOAD: InstId = iid(9);
    const I_STORE: InstId = iid(10);
    const I_INC: InstId = iid(11);
    /// The φ's placeholder instruction: absent from `insts` and from every
    /// block list, exactly as `bin/jx/llvm_entry` builds one.
    const I_PHI: InstId = iid(20);

    /// A `CONST`-tagged instruction naming pooled value `pool`.
    fn staged_const(pool: ValueId) -> PcssaOp {
        PcssaOp::Other {
            tag: staged_tag::CONST,
            operands: vec![pool],
        }
    }

    /// The M3 kernel shape as a machine view that still carries the
    /// pre-lowering semantic ops under staged tags.
    ///
    /// `dst[i] = src[i]` over two constant-length `Float64Array`s, plus the one
    /// access no witness licenses — a parameter index into a four-element
    /// buffer — which is what shows a per-site fallback rather than a pass-wide
    /// refusal. The loop is a real loop: the header's φ is EdgeId-keyed, and
    /// the increment is a machine `Bin` that projects to `PcOp::Other`, so the
    /// arithmetic is invisible to the passes exactly as it is in a lowered
    /// image.
    fn staged_kernel_view() -> PcssaFunctionView {
        PcssaFunctionView {
            entry: BlockId(0),
            ret_ty: MType::Ptr,
            blocks: BTreeMap::from([
                (
                    BlockId(0),
                    vec![I_N, I_SRC, I_DST, I_FOUR, I_BAD, I_I0, I_ONE, I_BAD_LOAD],
                ),
                (BlockId(1), vec![I_CMP]),
                (BlockId(2), vec![I_LOAD, I_STORE, I_INC]),
                (BlockId(3), vec![]),
            ]),
            insts: BTreeMap::from([
                (
                    I_N,
                    PcssaInst {
                        id: I_N,
                        op: staged_const(S_POOL_N),
                        ty: MType::I64,
                    },
                ),
                (
                    I_SRC,
                    PcssaInst {
                        id: I_SRC,
                        op: PcssaOp::Other {
                            tag: staged_tag::ALLOC_ARRAY,
                            operands: vec![S_N],
                        },
                        ty: MType::Ptr,
                    },
                ),
                (
                    I_DST,
                    PcssaInst {
                        id: I_DST,
                        op: PcssaOp::Other {
                            tag: staged_tag::ALLOC_ARRAY,
                            operands: vec![S_N],
                        },
                        ty: MType::Ptr,
                    },
                ),
                (
                    I_FOUR,
                    PcssaInst {
                        id: I_FOUR,
                        op: staged_const(S_POOL_FOUR),
                        ty: MType::I64,
                    },
                ),
                (
                    I_BAD,
                    PcssaInst {
                        id: I_BAD,
                        op: PcssaOp::Other {
                            tag: staged_tag::ALLOC_ARRAY,
                            operands: vec![S_FOUR],
                        },
                        ty: MType::Ptr,
                    },
                ),
                (
                    I_I0,
                    PcssaInst {
                        id: I_I0,
                        op: staged_const(S_POOL_I0),
                        ty: MType::I64,
                    },
                ),
                (
                    I_ONE,
                    PcssaInst {
                        id: I_ONE,
                        op: staged_const(S_POOL_ONE),
                        ty: MType::I64,
                    },
                ),
                (
                    I_BAD_LOAD,
                    PcssaInst {
                        id: I_BAD_LOAD,
                        op: PcssaOp::Other {
                            tag: staged_tag::TYPED_ARRAY_LOAD,
                            operands: vec![S_BAD, S_BAD_IDX],
                        },
                        ty: MType::F64,
                    },
                ),
                (
                    I_CMP,
                    PcssaInst {
                        id: I_CMP,
                        op: PcssaOp::ICmp {
                            op: CmpOp::Lt,
                            ty: MType::I8,
                            a: S_IV,
                            b: S_N,
                        },
                        ty: MType::I8,
                    },
                ),
                (
                    I_LOAD,
                    PcssaInst {
                        id: I_LOAD,
                        op: PcssaOp::Other {
                            tag: staged_tag::TYPED_ARRAY_LOAD,
                            operands: vec![S_SRC, S_IV],
                        },
                        ty: MType::F64,
                    },
                ),
                (
                    I_STORE,
                    PcssaInst {
                        id: I_STORE,
                        op: PcssaOp::Other {
                            tag: staged_tag::TYPED_ARRAY_STORE,
                            operands: vec![S_DST, S_IV, S_V],
                        },
                        ty: MType::Void,
                    },
                ),
                (
                    I_INC,
                    PcssaInst {
                        id: I_INC,
                        op: PcssaOp::Bin {
                            op: BinOp::Add,
                            ty: MType::I64,
                            a: S_IV,
                            b: S_ONE,
                        },
                        ty: MType::I64,
                    },
                ),
            ]),
            phis: BTreeMap::from([(
                BlockId(1),
                vec![Phi {
                    id: PhiId(0),
                    result: S_IV,
                    operands: BTreeMap::from([(EdgeId(0), S_I0), (EdgeId(3), S_INC)]),
                    state: PhiState::Completed,
                    block: BlockId(1),
                }],
            )]),
            terminators: BTreeMap::from([
                (BlockId(0), Terminator::Jump { target: BlockId(1) }),
                (
                    BlockId(1),
                    Terminator::CondBranch {
                        cond: S_COND,
                        then: BlockId(2),
                        r#else: BlockId(3),
                    },
                ),
                (BlockId(2), Terminator::Jump { target: BlockId(1) }),
                (BlockId(3), Terminator::Return { value: Some(S_DST) }),
            ]),
            value_defs: BTreeMap::from([
                (S_N, ValueDefinition::Instruction(I_N)),
                (S_FOUR, ValueDefinition::Instruction(I_FOUR)),
                (S_SRC, ValueDefinition::Instruction(I_SRC)),
                (S_DST, ValueDefinition::Instruction(I_DST)),
                (S_BAD, ValueDefinition::Instruction(I_BAD)),
                (S_I0, ValueDefinition::Instruction(I_I0)),
                (S_ONE, ValueDefinition::Instruction(I_ONE)),
                (S_BAD_V, ValueDefinition::Instruction(I_BAD_LOAD)),
                (S_COND, ValueDefinition::Instruction(I_CMP)),
                (S_V, ValueDefinition::Instruction(I_LOAD)),
                (S_INC, ValueDefinition::Instruction(I_INC)),
                (S_IV, ValueDefinition::Instruction(I_PHI)),
                (S_BAD_IDX, ValueDefinition::Parameter(ParamId(0))),
                // The pooled immediates the `CONST` tags name.
                (S_POOL_N, ValueDefinition::Constant(ConstantId(0))),
                (S_POOL_FOUR, ValueDefinition::Constant(ConstantId(1))),
                (S_POOL_I0, ValueDefinition::Constant(ConstantId(2))),
                (S_POOL_ONE, ValueDefinition::Constant(ConstantId(3))),
            ]),
            params: vec![(S_BAD_IDX, MType::I64)],
            constants: BTreeMap::from([
                (ConstantId(0), (MType::I64, ConstImm::Int(KERNEL_N))),
                (ConstantId(1), (MType::I64, ConstImm::Int(4))),
                (ConstantId(2), (MType::I64, ConstImm::Int(0))),
                (ConstantId(3), (MType::I64, ConstImm::Int(1))),
            ]),
            edges: BTreeMap::from([
                (EdgeId(0), (BlockId(0), BlockId(1))),
                (EdgeId(1), (BlockId(1), BlockId(2))),
                (EdgeId(2), (BlockId(1), BlockId(3))),
                (EdgeId(3), (BlockId(2), BlockId(1))),
            ]),
        }
    }

    /// The generic (pre-transform) effect summaries for the staged kernel.
    ///
    /// The allocations and the scalar ops are pure; the typed-array accesses
    /// read (and, for the store, write) their buffer's elements and may throw —
    /// a detached buffer throws — but never re-enter, which is precisely the
    /// property the typed-memory package needs before it may replace one with
    /// a raw access. An instruction left out of the map is not the same as one
    /// left pure: the passes fill a hole conservatively, which refuses the
    /// rewrite rather than guessing.
    fn staged_kernel_effects() -> HashMap<InstId, EffectSummary> {
        let mut e: HashMap<InstId, EffectSummary> = HashMap::new();
        for inst in [I_N, I_SRC, I_DST, I_FOUR, I_BAD, I_I0, I_ONE, I_CMP, I_INC] {
            e.insert(inst, EffectSummary::pure());
        }
        for (inst, buf) in [(I_BAD_LOAD, S_BAD), (I_LOAD, S_SRC)] {
            let mut load = EffectSummary::pure();
            load.may_throw = true;
            load.reads.insert(Location::Elements(buf));
            e.insert(inst, load);
        }
        let mut store = EffectSummary::pure();
        store.may_throw = true;
        store.reads.insert(Location::Elements(S_DST));
        store.writes.insert(Location::Elements(S_DST));
        e.insert(I_STORE, store);
        e
    }

    /// The T1 witnesses for the staged kernel.
    ///
    /// Exactly what only a caller can establish: the non-null receivers, the
    /// GC pins, and the induction variable's interval. Everything the fact
    /// producers derive on their own — the element kind, the stable backing of
    /// a constant-length allocation, the one legal kind → exact-type
    /// derivation — is deliberately left out, so the tests prove the producer
    /// path and not just the supplied one.
    fn staged_kernel_witnesses() -> HashSet<T1Fact> {
        let mut f = HashSet::new();
        for buf in [S_SRC, S_DST, S_BAD] {
            f.insert(T1Fact::NonNull(buf));
            f.insert(T1Fact::GcPin(buf));
        }
        // The IV's interval: inclusive `[0, N-1]`, licensed by the half-open
        // payload `[0, N)`.
        f.insert(T1Fact::ExactInteger(S_IV));
        f.insert(T1Fact::IntRange(S_IV, 0, KERNEL_N - 1));
        f.insert(T1Fact::InBounds(S_IV, 0, KERNEL_N as u64));
        for buf in [S_SRC, S_DST] {
            f.insert(T1Fact::NoByteOffsetOverflow(buf, S_IV, 8));
        }
        f
    }

    /// The same witnesses with one poisoned *site*: the four-element buffer's
    /// parameter index carries an interval `[0, 7]` licensed by the half-open
    /// payload `[0, 5)`.
    ///
    /// T1 numeric's own gate only asks that the payload is not
    /// self-contradictory, so it *proposes* the rewrite; its independent
    /// checker then refuses it, and because a pass is adopted or refused **as a
    /// unit**, the whole T1 report — the two sound typed-memory rewrites
    /// included — is rolled back. T1-mem re-examines the sites on their own and
    /// installs the two that are sound.
    fn staged_kernel_witnesses_one_poisoned_site() -> HashSet<T1Fact> {
        let mut f = staged_kernel_witnesses();
        f.insert(T1Fact::ExactInteger(S_BAD_IDX));
        f.insert(T1Fact::IntRange(S_BAD_IDX, 0, 7));
        f.insert(T1Fact::InBounds(S_BAD_IDX, 0, 5));
        f.insert(T1Fact::NoByteOffsetOverflow(S_BAD, S_BAD_IDX, 8));
        f
    }

    /// The same witnesses with the *loop's own* payload poisoned: an index
    /// interval `[0, N-1]` licensed by the half-open payload `[0, 5)`.
    ///
    /// Finding F3 in its purest form: a valid-looking fact is not a valid
    /// rewrite. Both typed-memory stages refuse it — T1 numeric's replay
    /// requires the interval to sit strictly below the payload's exclusive end,
    /// and T1-mem's replay requires the same licence within the re-derived
    /// length — so nothing is installed and the pre-chain image is what ships.
    fn staged_kernel_witnesses_forged_payload() -> HashSet<T1Fact> {
        let mut f = staged_kernel_witnesses();
        f.remove(&T1Fact::InBounds(S_IV, 0, KERNEL_N as u64));
        f.insert(T1Fact::InBounds(S_IV, 0, 5));
        f
    }

    /// A complete `T1Fact` → `FactId` map for the staged kernel: every fact a
    /// pass records must be nameable, or the C3/F6 packaging gate refuses the
    /// artifact. Built from the merged set the passes work with — the supplied
    /// witnesses plus what the producers derive from the image (the element
    /// kind, the stable backing of a constant-length allocation, and the one
    /// legal kind → exact-type derivation) — and sorted, so two runs name the
    /// same witness with the same `FactId`.
    fn staged_kernel_fact_ids(supplied: &HashSet<T1Fact>) -> BTreeMap<T1Fact, FactId> {
        let mut all: Vec<T1Fact> = supplied.iter().copied().collect();
        for buf in [S_SRC, S_DST, S_BAD] {
            all.push(T1Fact::TypedArrayKind(buf, "Float64Array"));
            all.push(T1Fact::StableBacking(buf));
            all.push(T1Fact::ExactType(buf, "Float64Array"));
        }
        all.sort();
        all.dedup();
        all.into_iter()
            .enumerate()
            .map(|(i, f)| (f, FactId(i as u64 + 1)))
            .collect()
    }

    /// The fact-family names the stage's skip check reads. Documentation only —
    /// the stage tests emptiness, never names.
    fn staged_kernel_fact_names(supplied: &HashSet<T1Fact>) -> Vec<&'static str> {
        let mut names: Vec<&'static str> = supplied
            .iter()
            .map(|f| match f {
                T1Fact::NonNull(_) => "NonNull",
                T1Fact::ExactType(..) => "ExactType",
                T1Fact::ExactInteger(_) => "ExactInteger",
                T1Fact::IntRange(..) => "IntRange",
                T1Fact::InBounds(..) => "InBounds",
                T1Fact::StableBacking(_) => "StableBacking",
                T1Fact::GcPin(_) => "GcPin",
                T1Fact::TypedArrayKind(..) => "TypedArrayKind",
                T1Fact::NoByteOffsetOverflow(..) => "NoByteOffsetOverflow",
                _ => "Fact",
            })
            .collect();
        names.sort_unstable();
        names.dedup();
        names
    }

    /// Stage one image with `supplied` as its T1 witnesses and `facts` as its
    /// established fact families, and run the proof-gated emit stage over it.
    ///
    /// The stage is driven directly rather than through the emitter: what is
    /// under test is the carrying API — that a stager's publication reaches the
    /// runner — not the object file that comes out the other end.
    fn run_staged(
        view: PcssaFunctionView,
        supplied: HashSet<T1Fact>,
        facts: Vec<&'static str>,
    ) -> ProofGatedEmitOutcome {
        let witnesses = WitnessTables {
            t1_supplied: supplied.clone(),
            t1_fact_ids: staged_kernel_fact_ids(&supplied),
            ..WitnessTables::default()
        };
        run_proof_gated_emit_stage(vec![StagedFunction::new(
            view,
            staged_kernel_effects(),
            witnesses,
            facts,
        )])
    }

    /// The declared pass account for the typed-memory pass.
    fn typed_memory_account(report: &ProofGatedEmitReport) -> (usize, usize, usize) {
        let p = report
            .passes
            .iter()
            .find(|p| p.name == "jx-typed-memory-eliminate")
            .expect("every declared pass must be accounted for");
        (p.applied, p.fallback, p.verified)
    }

    /// **A staged image with established facts applies the typed-memory pass.**
    ///
    /// The publication is not decorative: the witnesses and the fact families
    /// the stager carries reach `opt::pipeline`, the typed-memory transform is
    /// applied, and it survives the independent replay. The stage also names
    /// *which* package installed it — T1 numeric's rules cover exactly this
    /// case, so it claims both sites and T1-mem re-examines only what is left,
    /// which is the one access no witness licenses. One rewrite per
    /// instruction, and the account says so.
    #[test]
    fn a_staged_typed_loop_with_established_facts_applies_the_typed_memory_transform() {
        let supplied = staged_kernel_witnesses();
        let outcome = run_staged(
            staged_kernel_view(),
            supplied.clone(),
            staged_kernel_fact_names(&supplied),
        );
        let report = &outcome.report;
        assert!(report.enabled, "the stage must have been admitted");
        assert_eq!(report.functions, 1);
        assert_eq!(report.skipped, 0, "the image has established facts");
        assert_eq!(report.installed, 1);
        assert_eq!(report.declined_installs, 0);

        // The chain's own account, per stage. T1 numeric claimed both sites;
        // T1-mem re-examined the one access no witness licenses and refused it
        // honestly rather than rewriting an instruction twice.
        let chain = outcome.functions[0]
            .report()
            .expect("the stage ran the chain");
        assert!(chain.t1.verified(), "T1: {:?}", chain.t1.outcome);
        let t1 = chain.t1.report().expect("T1 ran");
        assert_eq!(
            t1.applied.len(),
            2,
            "the load and the store: {:?}",
            t1.applied.iter().map(|t| t.inst()).collect::<Vec<_>>()
        );
        assert!(chain.t1_mem.verified(), "T1-mem: {:?}", chain.t1_mem.outcome);
        let mem = chain.t1_mem.report().expect("T1-mem ran");
        assert!(
            mem.applied.is_empty(),
            "no instruction may be rewritten twice: {:?}",
            mem.applied.iter().map(|t| t.inst).collect::<Vec<_>>()
        );
        assert_eq!(mem.helper_calls, vec![I_BAD_LOAD]);

        // The pass account: two transforms installed and verified. The one
        // unlicensed access is counted once per stage that examined it, which
        // is what the account sums.
        assert_eq!(typed_memory_account(report), (2, 2, 2));

        // The elimination is real: both accesses are pure scalar reads/writes
        // of their buffer's elements, with no throw and no user code.
        for (inst, buf, write) in [(I_LOAD, S_SRC, false), (I_STORE, S_DST, true)] {
            let e = &chain.effects_after[&inst];
            assert!(!e.may_throw, "InstId({}) still may throw", inst.0);
            assert!(!e.may_call_user_code, "InstId({}) still may call", inst.0);
            assert!(e.reads.contains(&Location::Elements(buf)));
            assert_eq!(write, e.writes.contains(&Location::Elements(buf)));
        }

        // And the raw geometry the passes licensed is bit-exact against the
        // reference evaluator.
        assert_raw_copy_is_bit_exact_against_the_reference(KERNEL_N as usize, 8);

        // The machine view carries no effect map, so a refinement installs
        // nothing into it: the view is carried back exactly as staged, which is
        // a success rather than a refusal, and the generic path is what ships.
        let view = &outcome.functions[0];
        for (id, inst) in &staged_kernel_view().insts {
            assert_eq!(&view.view().insts[id], inst, "InstId({}) changed", id.0);
        }
    }

    /// **A unit refusal of T1 leaves the typed-memory rewrites to T1-mem.**
    ///
    /// This is the evidence that the typed-memory package itself fires on a
    /// staged image: one poisoned site takes T1 numeric down as a unit, T1-mem
    /// re-examines every typed-array site on its own — T1 installed nothing, so
    /// nothing is excluded from its view — and installs the two that are sound,
    /// re-deriving the established length from the image rather than trusting
    /// any witness for it. The pass account counts what the chain shipped, per
    /// stage, so the refusal of T1 numeric does not zero T1-mem's rewrites.
    #[test]
    fn a_unit_refusal_of_t1_leaves_the_typed_memory_rewrites_to_t1_mem() {
        let supplied = staged_kernel_witnesses_one_poisoned_site();
        let outcome = run_staged(
            staged_kernel_view(),
            supplied.clone(),
            staged_kernel_fact_names(&supplied),
        );
        let report = &outcome.report;
        assert_eq!(report.skipped, 0, "the image has established facts");
        assert_eq!(report.installed, 1);
        assert_eq!(report.declined_installs, 0);

        let chain = outcome.functions[0]
            .report()
            .expect("the stage ran the chain");
        // T1's report is refused as a unit: one transform its independent
        // checker will not license takes the whole pass down, the two sound
        // typed-memory rewrites included. Nothing it proposed is installed.
        assert!(chain.t1.rolled_back(), "T1: {:?}", chain.t1.outcome);

        // T1-mem installs the two sound rewrites and falls back on the poisoned
        // one, naming the interval rather than the packaging gate.
        assert!(chain.t1_mem.verified(), "T1-mem: {:?}", chain.t1_mem.outcome);
        let mem = chain.t1_mem.report().expect("T1-mem ran");
        assert_eq!(mem.applied.len(), 2, "the load and the store");
        let load = mem
            .applied
            .iter()
            .find(|t| t.inst == I_LOAD)
            .expect("the load is rewritten");
        assert_eq!(load.kind, T1MemKind::Load);
        assert_eq!(load.buffer, S_SRC);
        assert_eq!(load.index, S_IV);
        assert_eq!(load.elem_kind, "Float64Array");
        assert_eq!(load.scale, 8, "f64 is 8 bytes");
        assert_eq!(
            load.established_len,
            KERNEL_N as u64,
            "the length is re-derived, not trusted"
        );
        assert!(!load.fact_refs.is_empty(), "C3 references are recorded");
        let store = mem
            .applied
            .iter()
            .find(|t| t.inst == I_STORE)
            .expect("the store is rewritten");
        assert_eq!(store.kind, T1MemKind::Store);
        assert_eq!(store.buffer, S_DST);
        assert_eq!(store.established_len, KERNEL_N as u64);
        assert_eq!(mem.helper_calls, vec![I_BAD_LOAD]);
        assert!(mem.unresolved_facts.is_empty());
        match &mem.rejected[0].reason {
            jx_ir::opt::t1_mem::T1MemRejectReason::MissingFacts(missing) => assert!(
                missing
                    .iter()
                    .any(|f| matches!(f, T1Fact::InBounds(v, ..) if *v == S_BAD_IDX)),
                "the out-of-bounds interval must be named: {missing:?}"
            ),
            other => panic!("expected MissingFacts, got {other:?}"),
        }

        // The pass account: the two rewrites T1-mem installed are counted and
        // verified. The poisoned site fell back once — in T1-mem, which
        // re-examined it after T1 numeric's report was refused as a unit; T1
        // numeric itself *proposed* that rewrite, which is why its own gate is
        // not the last word.
        assert_eq!(typed_memory_account(report), (2, 1, 2));

        // What ships for the two sound sites is the pure raw access.
        for (inst, buf, write) in [(I_LOAD, S_SRC, false), (I_STORE, S_DST, true)] {
            let e = &chain.effects_after[&inst];
            assert!(!e.may_throw && !e.may_call_user_code);
            assert!(e.reads.contains(&Location::Elements(buf)));
            assert_eq!(write, e.writes.contains(&Location::Elements(buf)));
        }
        // The rollback is local: every later pass still ran, because the
        // pre-pass image is what they were handed.
        assert!(chain.t2.verified(), "T2: {:?}", chain.t2.outcome);
        assert!(chain.t3.verified(), "T3: {:?}", chain.t3.outcome);
        assert!(chain.t4.verified(), "T4: {:?}", chain.t4.outcome);
        assert!(chain.t5.verified(), "T5: {:?}", chain.t5.outcome);
        assert!(!chain.is_clean());
        assert_eq!(chain.stats.passes_rolled_back, 1);

        // The eliminated loop is bit-exact against the reference evaluator.
        assert_raw_copy_is_bit_exact_against_the_reference(KERNEL_N as usize, 8);
    }

    /// **A staged image with no established fact is skipped.**
    ///
    /// Empty is the stage's documented skip condition: a function with no fact
    /// set is never offered to a pass, because there is nothing for a pass to
    /// stand on and the passes are never asked to fabricate witnesses. The
    /// image is offered, counted, and left exactly as staged — which is also
    /// what keeps the artifact's stack maps sound by construction.
    #[test]
    fn a_staged_image_with_no_established_fact_is_skipped_before_any_pass_sees_it() {
        let outcome = run_staged(staged_kernel_view(), staged_kernel_witnesses(), Vec::new());
        let report = &outcome.report;
        assert!(report.enabled, "the stage must have been admitted");
        assert_eq!(report.functions, 1);
        assert_eq!(report.skipped, 1, "no established fact is the skip condition");
        assert_eq!(report.installed, 0, "a skipped function is never installed");
        assert_eq!(report.declined_installs, 0);
        for p in &report.passes {
            assert_eq!(
                (p.applied, p.fallback, p.verified),
                (0, 0, 0),
                "{} must not run over a function with no established fact",
                p.name
            );
        }
        // The chain never ran, so there is no report and the view is exactly as
        // staged.
        let staged = &outcome.functions[0];
        assert!(staged.report().is_none(), "no pass saw the image");
        for (id, inst) in &staged_kernel_view().insts {
            assert_eq!(&staged.view().insts[id], inst, "InstId({}) changed", id.0);
        }
    }

    /// **A forged fact rolls the pass back and keeps the pre-chain image.**
    ///
    /// Finding F3: a valid-looking fact is not a valid rewrite. The forged
    /// payload is accepted by the producer's own gate — it is merely not
    /// self-contradictory — and refused by *both* independent replays, so
    /// nothing is installed, the account says so, and the view the stage
    /// carries back is the pre-chain image op for op. The generic path is what
    /// ships, which is always a correct answer.
    #[test]
    fn a_forged_fact_rolls_the_pass_back_and_keeps_the_pre_chain_image() {
        let supplied = staged_kernel_witnesses_forged_payload();
        let names = staged_kernel_fact_names(&supplied);
        let staged = staged_kernel_view();
        let outcome = run_staged(staged.clone(), supplied, names);
        let report = &outcome.report;
        assert_eq!(report.skipped, 0, "the image still has established facts");

        let chain = outcome.functions[0]
            .report()
            .expect("the stage ran the chain");
        assert!(chain.t1.rolled_back(), "T1: {:?}", chain.t1.outcome);
        assert!(chain.t1_mem.rolled_back(), "T1-mem: {:?}", chain.t1_mem.outcome);
        assert_eq!(
            chain.rolled_back_passes(),
            vec!["T1", "T1-mem"],
            "no cascade into the later passes"
        );
        // Nothing was installed, and the pre-chain effect map is what ships:
        // the access still may throw, because no rewrite survived.
        assert_eq!(typed_memory_account(report), (0, 2, 0));
        assert!(
            chain.effects_after[&I_LOAD].may_throw,
            "the pre-chain summary is what ships"
        );

        // The view is the pre-chain image, op for op: the carry-back succeeded
        // and changed nothing, because the chain's image is the image it was
        // given.
        assert_eq!(report.installed, 1);
        assert_eq!(report.declined_installs, 0);
        let after = &outcome.functions[0];
        for (id, inst) in &staged.insts {
            assert_eq!(&after.view().insts[id], inst, "InstId({}) changed", id.0);
        }
        assert_eq!(after.view().blocks, staged.blocks);
        assert_eq!(after.view().terminators, staged.terminators);
    }

    /// **Two runs of one staged image agree.**
    ///
    /// An AOT artifact cache is keyed on content. If the stage made its report
    /// depend on *which process* ran it — a `HashSet` iteration order leaking
    /// into a count or a `FactId` — every rebuild would miss the cache, and
    /// worse, the object a hit served would not be the object that was
    /// verified.
    #[test]
    fn the_staged_stage_is_deterministic() {
        let supplied = staged_kernel_witnesses_one_poisoned_site();
        let names = staged_kernel_fact_names(&supplied);
        let a = run_staged(staged_kernel_view(), supplied.clone(), names.clone());
        let b = run_staged(staged_kernel_view(), supplied, names);
        assert_eq!(a.report, b.report, "two runs of the same image must agree");
        assert_eq!(
            a.report.record_bytes(),
            b.report.record_bytes(),
            "and the artifact's record must be byte-identical"
        );
        // The chain's image is a pure function of the staged one, too.
        for (x, y) in a.functions.iter().zip(b.functions.iter()) {
            assert_eq!(x.view().insts, y.view().insts);
            assert_eq!(x.view().blocks, y.view().blocks);
        }
    }

    /// The staged kernel with its length constant un-nameable: the `CONST` tag
    /// names a value the constant pool does not define.
    ///
    /// The projection reads a staged constant's payload out of the pool through
    /// the value's definition, so a tag that names nothing projects to
    /// `PcOp::Other` — and with no `PcOp::Const` in the image, the allocation's
    /// length is not a compile-time constant. That is precisely what the
    /// typed-memory package needs before it may prove an access extent, so
    /// every site falls back rather than being rewritten on a guess.
    fn staged_kernel_view_unnamed_const() -> PcssaFunctionView {
        let mut view = staged_kernel_view();
        view.value_defs.remove(&S_POOL_N);
        view
    }

    /// **A staged constant the pool does not name proves nothing.**
    ///
    /// The fail-closed limb of the `CONST` tag: the projection never invents an
    /// immediate. A tag whose pool entry is missing projects to `PcOp::Other`,
    /// the allocation's length stops being a compile-time constant, and the
    /// typed-memory package refuses every site — naming the reason — instead of
    /// trusting a witness for the length it could not re-derive.
    #[test]
    fn a_const_tag_the_pool_does_not_define_proves_no_length() {
        let supplied = staged_kernel_witnesses();
        let names = staged_kernel_fact_names(&supplied);
        let outcome = run_staged(
            staged_kernel_view_unnamed_const(),
            supplied.clone(),
            names,
        );
        let report = &outcome.report;
        assert_eq!(report.skipped, 0, "the image has established facts");
        assert_eq!(report.installed, 1, "an unchanged image installs cleanly");
        assert_eq!(report.declined_installs, 0);

        let chain = outcome.functions[0]
            .report()
            .expect("the stage ran the chain");
        // Both stages ran and refused every site: a fallback is a correct
        // answer, never a silent drop, so both reports are verified.
        assert!(chain.t1.verified(), "T1: {:?}", chain.t1.outcome);
        assert!(chain.t1_mem.verified(), "T1-mem: {:?}", chain.t1_mem.outcome);
        let t1 = chain.t1.report().expect("T1 ran");
        assert!(t1.applied.is_empty(), "no transform may be installed");
        assert_eq!(t1.helper_calls.len(), 3, "every typed-array site fell back");
        let mem = chain.t1_mem.report().expect("T1-mem ran");
        assert!(mem.applied.is_empty(), "no transform may be installed");
        assert_eq!(mem.helper_calls.len(), 3, "every typed-array site fell back");
        assert!(
            mem.rejected.iter().any(|r| r.reason
                == jx_ir::opt::t1_mem::T1MemRejectReason::NonConstantLength { buffer: S_SRC }),
            "the un-nameable length must be named: {:?}",
            mem.rejected
        );
        assert_eq!(typed_memory_account(report), (0, 6, 0));
    }
}

// ---------------------------------------------------------------------------
// 8. The SPP/UDDP adapter stage (parity-audit gap #2)
//
// `run_spp_adapter` now has a production caller: `run_pipeline` runs the SPP
// stage after T5, env-gated on `JX_SPP_PIPELINE` (default OFF). These tests
// pin the two properties the gate must hold — stock-off is inert and the gate
// is transparent to the compiled image — and that a proven map loop is admitted
// end-to-end through the full runner. The gate is process-global, so the tests
// that flip it serialize on one lock and always leave it off.
// ---------------------------------------------------------------------------

static SPP_GATE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Run `body` with the SPP pipeline gate in a known state, leaving it off
/// afterwards (even on panic) so no later test inherits it.
fn with_spp_gate<T>(on: bool, body: impl FnOnce() -> T) -> T {
    struct Off;
    impl Drop for Off {
        fn drop(&mut self) {
            std::env::remove_var(SPP_PIPELINE_ENV);
        }
    }
    let _lock = SPP_GATE_LOCK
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

/// A single-level, unit-stride `dst[i] = src[i]` map loop over two
/// Float64Arrays — the discoverable shape the SPP stage vectorizes. Built with
/// `PcOp::Phi` instructions and a real CFG so T5's nest discovery recognizes
/// it, exactly as the kernel image does.
struct SppMapIds {
    src: ValueId,
    dst: ValueId,
    iv: ValueId,
}

fn spp_map_build() -> (SppMapIds, PcssaFunction, Cfg, HashMap<InstId, EffectSummary>) {
    let mut p = Pieces::new();
    let entry = p.block();
    let header = p.block();
    let body = p.block();
    let after = p.block();

    let n = p.value();
    p.emit(entry, PcOp::Const { val: PcConst::Int(8) }, n, EffectSummary::pure());
    let src = p.value();
    p.emit(entry, PcOp::AllocArray { len: n }, src, EffectSummary::pure());
    let dst = p.value();
    p.emit(entry, PcOp::AllocArray { len: n }, dst, EffectSummary::pure());
    for arr in [src, dst] {
        let k = p.value();
        p.emit(
            entry,
            PcOp::TypedArrayKind { arr, kind: "Float64Array" },
            k,
            EffectSummary::pure(),
        );
    }
    let i0 = p.value();
    p.emit(entry, PcOp::Const { val: PcConst::Int(0) }, i0, EffectSummary::pure());

    let iv = p.value();
    let inc = p.value();
    p.emit(header, PcOp::Phi { operands: vec![i0, inc] }, iv, EffectSummary::pure());
    let bound = p.value();
    p.emit(header, PcOp::Const { val: PcConst::Int(8) }, bound, EffectSummary::pure());
    let cond = p.value();
    p.emit(header, PcOp::Lt { a: iv, b: bound }, cond, EffectSummary::pure());
    p.term(header, Terminator::CondBranch { cond, then: body, r#else: after });

    let v = p.value();
    p.emit(body, PcOp::TypedArrayLoad { arr: src, idx: iv }, v, kernel_load_effects(src));
    let stored = p.value();
    p.emit(
        body,
        PcOp::TypedArrayStore { arr: dst, idx: iv, val: v },
        stored,
        kernel_store_effects(dst),
    );
    let one = p.value();
    p.emit(body, PcOp::Const { val: PcConst::Int(1) }, one, EffectSummary::pure());
    p.emit(body, PcOp::Add { a: iv, b: one }, inc, EffectSummary::pure());
    p.term(body, Terminator::Jump { target: header });

    p.term(entry, Terminator::Jump { target: header });
    p.term(after, Terminator::Return { value: Some(dst) });
    p.edge(entry, header);
    p.edge(header, body);
    p.edge(header, after);
    p.edge(body, header);

    let mut func = PcssaFunction::new(BlockId(0));
    func.blocks = p.blocks;
    func.insts = p.insts;
    func.terminators = p.terms;
    func.phis.insert(
        header,
        vec![Phi {
            id: PhiId(0),
            result: iv,
            operands: BTreeMap::from([(EdgeId(0), i0), (EdgeId(3), inc)]),
            state: PhiState::Completed,
            block: header,
        }],
    );
    for (&val, &inst) in &p.value_inst {
        func.value_defs.insert(val, ValueDefinition::Instruction(inst));
    }
    (SppMapIds { src, dst, iv }, func, p.cfg, p.effects)
}

/// Reuse the real PC-SSA/CFG map fixture but change the counted loop to a
/// non-unit, optionally descending stride. This ensures the production
/// discovery path (not just the axis helper) sees both signed directions.
fn spp_map_restride(
    init: i64, step: i64, bound: i64,
) -> (SppMapIds, PcssaFunction, Cfg, HashMap<InstId, EffectSummary>) {
    assert_ne!(step, 0);
    let (ids, mut func, cfg, effects) = spp_map_build();
    let def = |func: &PcssaFunction, value: ValueId| -> InstId {
        match func.value_defs.get(&value) {
            Some(ValueDefinition::Instruction(inst)) => *inst,
            _ => panic!("expected instruction-defined value"),
        }
    };
    let phi = &func.phis[&BlockId(1)][0];
    let init_value = phi.operands[&EdgeId(0)];
    let inc_value = phi.operands[&EdgeId(3)];
    let inc_inst = def(&func, inc_value);
    let step_value = match func.op(inc_inst) {
        Some(PcOp::Add { a, b }) if *a == ids.iv => *b,
        _ => panic!("expected increment operation"),
    };
    let step_inst = def(&func, step_value);
    let init_inst = def(&func, init_value);
    let (guard_inst, bound_value) = func.insts.iter().find_map(|(&inst, op)| match op {
        PcOp::Lt { a, b } if *a == ids.iv => Some((inst, *b)),
        _ => None,
    }).expect("expected header comparison");
    let bound_inst = def(&func, bound_value);
    func.insts.insert(init_inst, PcOp::Const { val: PcConst::Int(init) });
    func.insts.insert(step_inst, PcOp::Const { val: PcConst::Int(step.abs()) });
    func.insts.insert(bound_inst, PcOp::Const { val: PcConst::Int(bound) });
    func.insts.insert(inc_inst, if step > 0 {
        PcOp::Add { a: ids.iv, b: step_value }
    } else {
        PcOp::Sub { a: ids.iv, b: step_value }
    });
    func.insts.insert(guard_inst, if step > 0 {
        PcOp::Lt { a: ids.iv, b: bound_value }
    } else {
        PcOp::Gt { a: ids.iv, b: bound_value }
    });
    (ids, func, cfg, effects)
}

/// Construct the public T5 discovery view from the exact fixture, keeping
/// source instruction blocks and value definitions intact.
fn spp_map_discovered_nests(
    func: &PcssaFunction,
    cfg: &Cfg,
    effects: &HashMap<InstId, EffectSummary>,
) -> Vec<(BlockId, Result<jx_ir::opt::t5_loop::LoopNest, jx_ir::opt::t5_loop::T5Decline>)> {
    let insts: HashMap<InstId, PcOp> = func.insts.iter()
        .map(|(&inst, op)| (inst, op.clone())).collect();
    let inst_block: HashMap<InstId, BlockId> = func.blocks.iter()
        .flat_map(|(&block, ids)| ids.iter().map(move |&inst| (inst, block)))
        .collect();
    let value_inst: HashMap<ValueId, InstId> = func.value_defs.iter()
        .filter_map(|(&value, def)| match def {
            ValueDefinition::Instruction(inst) => Some((value, *inst)),
            _ => None,
        }).collect();
    let supplied = HashSet::new();
    let fact_ids = HashMap::new();
    discover_nests(&T5Function {
        cfg, insts: &insts, inst_block: &inst_block,
        value_inst: &value_inst, effects,
        supplied: &supplied, fact_ids: &fact_ids,
    })
}

#[test]
fn spp_t5_extent_never_contains_the_post_loop_exit_block() {
    let (_ids, func, cfg, effects) = spp_map_build();
    let nests = spp_map_discovered_nests(&func, &cfg, &effects);
    let (_, Ok(nest)) = nests.iter()
        .find(|(header, _)| *header == BlockId(1))
        .expect("counted header must be discoverable")
    else { panic!("simple counted loop must be recognized"); };
    assert!(nest.blocks.contains(&BlockId(2)), "the body/latch must be in the loop");
    assert!(!nest.blocks.contains(&BlockId(3)),
        "the post-loop exit is not an iteration effect");
}

#[test]
fn spp_t5_declines_reversed_guard_successor_without_native_permission() {
    let (ids, mut func, mut cfg, effects) = spp_map_build();
    let header = BlockId(1);
    let Terminator::CondBranch { cond, then, r#else } =
        func.terminators[&header] else {
        panic!("expected counted guard");
    };
    // If the same comparison now executes the exit block on true, the
    // claimed trip count no longer describes guest execution.
    let swapped = Terminator::CondBranch {
        cond, then: r#else, r#else: then,
    };
    func.terminators.insert(header, swapped.clone());
    cfg.block_mut(header).terminator = Some(swapped);
    let nests = spp_map_discovered_nests(&func, &cfg, &effects);
    assert!(!nests.iter().any(|(h, n)| *h == header && n.is_ok()),
        "a true-edge exit cannot establish a counted loop");
    let report = with_spp_gate(true, || run_pipeline(PipelineInput {
        func, cfg, effects,
        witnesses: WitnessTables {
            t5_fact_ids: spp_map_fact_ids(&ids),
            ..WitnessTables::default()
        },
    }, &budgets()));
    assert_eq!(report.stats.spp_regions_considered, 0,
        "an inverted loop-body edge must have no SPP native candidate");
}

#[test]
fn spp_t5_refuses_conditional_latch_backedges() {
    let (ids, mut func, mut cfg, effects) = spp_map_build();
    let latch = BlockId(2);
    let header = BlockId(1);
    let after = BlockId(3);
    let cond = match func.terminators[&header] {
        Terminator::CondBranch { cond, .. } => cond,
        _ => panic!("expected guard"),
    };
    let conditional = Terminator::CondBranch {
        cond, then: header, r#else: after,
    };
    func.terminators.insert(latch, conditional.clone());
    cfg.block_mut(latch).terminator = Some(conditional);
    cfg.add_edge(latch, after, EdgeKind::Normal, EdgeOrigin::BlockExit)
        .expect("new early-exit edge");
    let nests = spp_map_discovered_nests(&func, &cfg, &effects);
    assert!(!nests.iter().any(|(h, n)| *h == header && n.is_ok()),
        "an optional latch exit invalidates the counted trip domain");
    let report = with_spp_gate(true, || run_pipeline(PipelineInput {
        func, cfg, effects,
        witnesses: WitnessTables {
            t5_fact_ids: spp_map_fact_ids(&ids),
            ..WitnessTables::default()
        },
    }, &budgets()));
    assert_eq!(report.stats.spp_regions_considered, 0);
}

#[test]
fn spp_t5_refuses_early_exit_edges_between_header_and_latch() {
    let (ids, mut func, mut cfg, effects) = spp_map_build();
    let header = BlockId(1);
    let latch = BlockId(2);
    let after = BlockId(3);
    let gate = cfg.add_block();
    let cond = match func.terminators[&header] {
        Terminator::CondBranch { cond, .. } => cond,
        _ => panic!("expected guard"),
    };
    // Replace header->latch with header->gate; gate can branch to either
    // latch or after. The CFG contains an early exit, so its trip count is
    // no longer guaranteed by the header comparison alone.
    cfg.remove_edge(EdgeId(1)).expect("retire header->latch edge");
    cfg.add_edge(header, gate, EdgeKind::Normal, EdgeOrigin::BlockExit)
        .expect("new body-entry edge");
    cfg.add_edge(gate, latch, EdgeKind::Normal, EdgeOrigin::BlockExit)
        .expect("new latch edge");
    cfg.add_edge(gate, after, EdgeKind::Normal, EdgeOrigin::BlockExit)
        .expect("new early-exit edge");
    let new_header = Terminator::CondBranch {
        cond, then: gate, r#else: after,
    };
    let gate_branch = Terminator::CondBranch {
        cond, then: latch, r#else: after,
    };
    func.blocks.insert(gate, vec![]);
    func.terminators.insert(header, new_header.clone());
    func.terminators.insert(gate, gate_branch.clone());
    cfg.block_mut(header).terminator = Some(new_header);
    cfg.block_mut(gate).terminator = Some(gate_branch);
    let nests = spp_map_discovered_nests(&func, &cfg, &effects);
    assert!(!nests.iter().any(|(h, n)| *h == header && n.is_ok()),
        "an early exit from the loop body invalidates the counted domain");
    let report = with_spp_gate(true, || run_pipeline(PipelineInput {
        func, cfg, effects,
        witnesses: WitnessTables {
            t5_fact_ids: spp_map_fact_ids(&ids),
            ..WitnessTables::default()
        },
    }, &budgets()));
    assert_eq!(report.stats.spp_regions_considered, 0);
}

/// The grammar proofs the SPP stage would send for the map loop: the two
/// non-null receivers, the exact-integer induction variable with its proven
/// interval, and the non-aliasing of the two distinct allocations.
fn spp_map_fact_ids(k: &SppMapIds) -> HashMap<Fact, FactId> {
    HashMap::from([
        (Fact::NonNull(k.src), FactId(1)),
        (Fact::NonNull(k.dst), FactId(2)),
        (Fact::ExactInteger(k.iv), FactId(3)),
        (Fact::IntRange(k.iv, 0, 7), FactId(4)),
        (Fact::InBounds(k.iv, 0, 8), FactId(5)),
        (Fact::NoAlias(k.src, k.dst), FactId(6)),
    ])
}

#[test]
fn the_spp_gate_off_leaves_the_stock_pipeline_untouched() {
    with_spp_gate(false, || {
        assert!(!spp_pipeline_requested(), "the gate must read off");
        let report = run_pipeline(input(), &budgets());
        // The SPP stage never ran: nothing considered, admitted or rejected, no
        // time charged — and the six T1..T5 passes are exactly what ran.
        assert_eq!(report.stats.spp_regions_considered, 0);
        assert_eq!(report.stats.spp_admitted, 0);
        assert_eq!(report.stats.spp_rejected, 0);
        assert_eq!(report.timings.spp_ns, 0);
        assert_eq!(report.stats.passes_run, 6);
        assert_eq!(report.stats.passes_verified, 6);
    });
}

#[test]
fn the_spp_gate_is_transparent_to_the_compiled_image() {
    // The gate changes what the SPP stage *records*, never the image or the
    // effect map the pipeline ships: an admitted transform is a witness-
    // carrying record a Metal backend lowers, not a rewrite this stage
    // installs. So gate-on and gate-off produce a byte-identical image.
    let off = with_spp_gate(false, || run_pipeline(input(), &budgets()));
    let on = with_spp_gate(true, || run_pipeline(input(), &budgets()));
    assert_eq!(off.func_after.insts, on.func_after.insts);
    assert_eq!(off.func_after.blocks, on.func_after.blocks);
    assert_eq!(off.func_after.terminators, on.func_after.terminators);
    assert_eq!(off.func_after.value_defs, on.func_after.value_defs);
    assert_eq!(off.effects_after, on.effects_after);
    // The gate-on run exercised the stage over the standard image without
    // disturbing the six passes, and every region it considered was either
    // admitted or rejected with a reason — none silently dropped.
    assert_eq!(on.stats.passes_run, 6);
    assert_eq!(
        on.stats.spp_regions_considered,
        on.stats.spp_admitted + on.stats.spp_rejected,
        "every considered region has a disposition"
    );
}

#[test]
fn the_spp_stage_admits_a_map_loop_through_the_full_pipeline() {
    with_spp_gate(true, || {
        let (ids, func, cfg, effects) = spp_map_build();
        let report = run_pipeline(
            PipelineInput {
                func,
                cfg,
                effects,
                witnesses: WitnessTables {
                    t5_fact_ids: spp_map_fact_ids(&ids),
                    ..WitnessTables::default()
                },
            },
            &budgets(),
        );
        assert_eq!(
            report.stats.spp_regions_considered, 1,
            "the map loop is the one eligible region"
        );
        assert_eq!(
            report.stats.spp_admitted, 1,
            "a proven map loop must be admitted end-to-end ({} rejected)",
            report.stats.spp_rejected
        );
    });
}

/// Non-unit counted loops must reach the same independent SPP pipeline
/// stage as +1 loops. A safe refusal by an independent checker is fine;
/// producing an unverified native kernel is not.
#[test]
fn the_spp_stage_discovers_signed_nonunit_strides_without_rewriting_guest_code() {
    for (init, step, bound) in [(0, 2, 8), (6, -2, -1)] {
        let run = || {
            let (ids, func, cfg, effects) = spp_map_restride(init, step, bound);
            run_pipeline(
                PipelineInput {
                    func,
                    cfg,
                    effects,
                    witnesses: WitnessTables {
                        t5_fact_ids: spp_map_fact_ids(&ids),
                        ..WitnessTables::default()
                    },
                },
                &budgets(),
            )
        };
        let off = with_spp_gate(false, run);
        let on = with_spp_gate(true, run);
        assert_eq!(
            on.stats.spp_regions_considered, 1,
            "signed stride {step} must be discovered"
        );
        assert_eq!(
            on.stats.spp_admitted + on.stats.spp_rejected, 1,
            "signed stride {step} must receive an explicit disposition"
        );
        // Other pipeline passes may transform the image. The opt-in SPP
        // stage itself must not alter the image relative to the gate-off run.
        assert_eq!(on.func_after.insts, off.func_after.insts);
        assert_eq!(on.func_after.blocks, off.func_after.blocks);
        assert_eq!(on.func_after.terminators, off.func_after.terminators);
    }
}

/// The PC-SSA discovery path now considers bounded rectangular nests with
/// multiple induction axes. This does not give permission to vectorize their
/// affine index expression: that remains an independently checked proposal.
#[test]
fn spp_pipeline_discovers_two_level_rectangular_nests_as_candidates_only() {
    let fixture = || {
        let mut p = nest_pieces(0, 4, 4);
        p.term(BlockId(0), Terminator::Jump { target: BlockId(1) });
        p.term(BlockId(8), Terminator::Return { value: None });
        let (func, cfg, effects) = to_function(p);
        PipelineInput {
            func, cfg, effects,
            witnesses: WitnessTables::default(),
        }
    };
    let initial = fixture();
    let discovered = spp_map_discovered_nests(
        &initial.func, &initial.cfg, &initial.effects);
    let (_, Ok(nest)) = discovered.iter()
        .find(|(header, _)| *header == BlockId(1))
        .expect("outer nest header")
    else { panic!("rectangular two-level nest was not recognized"); };
    assert_eq!(nest.levels.len(), 2, "both axes must reach the SPP proposer");

    let off = with_spp_gate(false, || run_pipeline(fixture(), &budgets()));
    let on = with_spp_gate(true, || run_pipeline(fixture(), &budgets()));
    assert_eq!(on.stats.spp_regions_considered, 1,
        "one maximal rectangular nest must reach SPP");
    assert_eq!(on.stats.spp_admitted + on.stats.spp_rejected, 1,
        "every multidimensional candidate must get an explicit disposition");
    // The SPP discovery path never changes guest instructions, regardless
    // of whether the independently checked candidate is accepted.
    assert_eq!(on.func_after.insts, off.func_after.insts);
    assert_eq!(on.func_after.terminators, off.func_after.terminators);
    assert_eq!(on.func_after.blocks, off.func_after.blocks);
}

/// The stage's own record, driven directly over the map loop's region: the
/// DORADD Phase-1 footprint table is derived (and the typed-array accesses
/// carry *known* footprints in it) before the adapter round-trip, and the
/// proven map loop is still admitted.
#[test]
fn the_spp_stage_derives_a_verified_footprint_table_for_the_map_loop() {
    with_spp_gate(true, || {
        let (ids, func, _cfg, _effects) = spp_map_build();
        // The established proofs, keyed the way the stage keys them.
        let established: HashMap<FactId, Fact> = spp_map_fact_ids(&ids)
            .into_iter()
            .map(|(fact, id)| (id, fact))
            .collect();
        // The region the stage would offer: the map loop's header and body,
        // with the IV domain and the unit-step relation as *proofs*.
        let region = region_for(
            &func,
            BlockId(1),
            &[BlockId(1), BlockId(2)],
            vec![(ids.iv, RangeProof { lo: 0, hi: 7 })],
            vec![AffineRelation {
                var: ids.iv,
                stride: 1,
                base: 0,
            }],
            &established,
        );
        assert_eq!(
            region.accesses.len(),
            2,
            "the map loop touches two typed arrays"
        );
        let propose = |req: &SPPRequest| conservative_vectorize(req, &established);
        let report = run_spp_stage(
            &func,
            &established,
            &T3Profile::default(),
            &propose,
            std::slice::from_ref(&region),
        );
        assert_eq!(report.regions_considered, 1, "one region was offered");
        assert_eq!(
            report.admitted.len(),
            1,
            "the proven map loop is admitted end-to-end ({:?})",
            report.rejected
        );
        // DORADD Phase 1: the table exists, and it is not the all-unknown
        // one — the typed-array accesses carry byte intervals the rules
        // prove, which is what lets the schedule gate discharge a reorder.
        assert!(
            report.footprint_entries > 0,
            "the stage derived a footprint table"
        );
        assert!(
            report.footprint_known > 0,
            "the accesses carry known footprints, not the unknown one"
        );
    });
}

/// Measurement (ignored by default): the SPP stage's pipeline-time delta and
/// the transforms it applies on a kernel-shaped image. Run with:
/// `cargo test --test verify -- --ignored --nocapture measure_spp`
#[test]
#[ignore = "measurement only"]
fn measure_spp_pipeline_delta_on_a_kernel_shaped_image() {
    use std::time::Instant;
    let iters = 3000u32;
    let run = || {
        let (ids, func, cfg, effects) = spp_map_build();
        run_pipeline(
            PipelineInput {
                func,
                cfg,
                effects,
                witnesses: WitnessTables {
                    t5_fact_ids: spp_map_fact_ids(&ids),
                    ..WitnessTables::default()
                },
            },
            &budgets(),
        )
    };
    let off = with_spp_gate(false, || {
        let t0 = Instant::now();
        let mut last = None;
        for _ in 0..iters {
            last = Some(run());
        }
        (t0.elapsed(), last.unwrap().stats.transforms_applied)
    });
    let on = with_spp_gate(true, || {
        let t0 = Instant::now();
        let mut last = None;
        for _ in 0..iters {
            last = Some(run());
        }
        let r = last.unwrap();
        (
            t0.elapsed(),
            r.stats.transforms_applied,
            r.stats.spp_regions_considered,
            r.stats.spp_admitted,
            r.stats.spp_rejected,
        )
    });
    eprintln!(
        "MEASURE spp: {} iters | stock(off) {:?} ({:?}/iter, t1..t5 applied={}) | \
         gate(on) {:?} ({:?}/iter, t1..t5 applied={}) | spp regions={} admitted={} rejected={} | \
         delta {:?}/iter",
        iters,
        off.0,
        off.0 / iters,
        off.1,
        on.0,
        on.0 / iters,
        on.1,
        on.2,
        on.3,
        on.4,
        on.0.saturating_sub(off.0) / iters,
    );
}
