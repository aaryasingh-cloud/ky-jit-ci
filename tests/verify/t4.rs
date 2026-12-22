//! Independent T4 escape / SROA replay — BASELINE Phase 7.4 (FINAL.md §7 T4),
//! findings F3 and F7.
//!
//! The pass (`opt::t4_escape`) is the *producer*: it proposes deleting
//! allocations and forwarding their fields. This file is the independent
//! checker. It re-derives every input the pass consumed — allocation sites,
//! the escape fixed point, the observable edges, the field-state dataflow's
//! answers — from the same raw IR pieces, and then disposes of the pass's
//! report against it:
//!
//! * **Witness cases** prove a proven rewrite survives the replay: the
//!   allocation was independently proven non-escaping, the rewritten function
//!   evaluates to the *same value* as the original under a small Rust
//!   interpreter written here (not the pass's), the independent
//!   `verify::escape::verify_promotion` accepts it, and the report covers
//!   every site exactly once.
//! * **Adversarial cases** prove the things F3 is about: a forged `NoEscape`
//!   fact never licenses an escaping allocation, an identity observation
//!   (`===`) keeps the object alive, a call argument keeps it alive, a
//!   five-field object exceeds the register budget, a diamond load is not
//!   forwarded, and a materialization map that would have to guess is
//!   reported as a gap rather than emitted.
//! * **Direct verifier cases** drive `verify::escape::verify_promotion` with
//!   hand-tampered rewrites, so each `PromotionError` variant is shown to be
//!   reachable — the checker is not vacuous.
//!
//! Nothing here calls the pass's internal helpers: only its public entry
//! points and the independent verifiers.

use jx_ir::ir::facts::grammar::{Fact, FactId};
use jx_ir::ir::pcssa::block::Terminator;
use jx_ir::ir::pcssa::cfg::Cfg;
use jx_ir::ir::pcssa::effects::EffectSummary;
use jx_ir::ir::pcssa::ids::{BlockId, InstId, ParamId, ValueId};
use jx_ir::ir::pcssa::ops::{PcConst, PcOp};
use jx_ir::ir::pcssa::runtime::FieldId;
use jx_ir::ir::pcssa::value::ValueDefinition;
use jx_ir::opt::escape::pcssa::{analyze as pc_analyze, PcEscape, PcSroaPlan};
use jx_ir::opt::t4_escape::{
    discover_t4_sites, run_t4_pass, T4DeclineReason, T4Function, T4PassReport, T4Site,
};
use jx_ir::verify::PcssaFunction;
use jx_ir::verify::escape::verify_promotion;
use std::collections::{BTreeSet, HashMap, HashSet};

fn vid(n: u32) -> ValueId {
    ValueId(n)
}
fn iid(n: u32) -> InstId {
    InstId(n)
}
fn blk(n: u32) -> BlockId {
    BlockId(n)
}

/// The sentinel the landed analysis reports for a terminator edge: a
/// terminator carries no instruction id.
const TERM: InstId = InstId(u32::MAX);

// ---------------------------------------------------------------------------
// A tiny PC-SSA image builder. Integration tests cannot use the lib's
// `cfg(test)` fixtures, so the images are built here — the same discipline
// `tests/verify/memssa.rs` uses.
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
        self.f.value_defs.insert(v, ValueDefinition::Parameter(ParamId(idx)));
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

/// An `Alloc { size }` whose size constant is `8 + 8 * fields`.
fn alloc_size(fields: u32) -> PcOp {
    PcOp::Const {
        val: PcConst::Int(8 + 8 * fields as i64),
    }
}

fn cint(n: i64) -> PcOp {
    PcOp::Const {
        val: PcConst::Int(n),
    }
}

fn no_effects() -> HashMap<InstId, EffectSummary> {
    HashMap::new()
}

fn no_facts() -> HashMap<Fact, FactId> {
    HashMap::new()
}

/// Run the pass with the default budgets.
fn run(func: &PcssaFunction) -> T4PassReport {
    let f = T4Function {
        func,
        effects: &no_effects(),
        fact_ids: &no_facts(),
        max_promotions: jx_ir::opt::t4_escape::T4_MAX_PROMOTIONS,
        max_rounds: jx_ir::opt::t4_escape::T4_MAX_ROUNDS,
    };
    let mut verifier = jx_ir::ir::pcssa::transform::IndependentVerifier::new();
    run_t4_pass(&f, &mut verifier)
}

/// Run the pass with an explicit promotion budget.
fn run_budget(func: &PcssaFunction, max_promotions: usize) -> T4PassReport {
    let f = T4Function {
        func,
        effects: &no_effects(),
        fact_ids: &no_facts(),
        max_promotions,
        max_rounds: jx_ir::opt::t4_escape::T4_MAX_ROUNDS,
    };
    let mut verifier = jx_ir::ir::pcssa::transform::IndependentVerifier::new();
    run_t4_pass(&f, &mut verifier)
}

/// Run the pass with an explicit fact-id map.
fn run_facts(func: &PcssaFunction, ids: &HashMap<Fact, FactId>) -> T4PassReport {
    let f = T4Function {
        func,
        effects: &no_effects(),
        fact_ids: ids,
        max_promotions: jx_ir::opt::t4_escape::T4_MAX_PROMOTIONS,
        max_rounds: jx_ir::opt::t4_escape::T4_MAX_ROUNDS,
    };
    let mut verifier = jx_ir::ir::pcssa::transform::IndependentVerifier::new();
    run_t4_pass(&f, &mut verifier)
}

// ---------------------------------------------------------------------------
// A small, independent evaluator.
//
// It is deliberately written here rather than imported: the point of the
// witness cases is that the *before* and *after* functions compute the same
// answer under an interpreter that shares no code with the pass. It covers
// exactly the op vocabulary the fixtures use, and panics on anything else —
// so a fixture that silently grows an unmodelled op fails loudly instead of
// being skipped.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
enum Val {
    Int(i64),
    Undef,
    /// An object handle: index into the evaluator's heap. Two handles are
    /// equal only when they name the same object, which is what `===` means.
    Obj(usize),
}

impl Val {
    fn int(self) -> i64 {
        match self {
            Val::Int(i) => i,
            _ => panic!("evaluator: expected an integer, found {:?}", self),
        }
    }
}

struct Eval<'a> {
    func: &'a PcssaFunction,
    env: HashMap<ValueId, Val>,
    heap: Vec<Vec<Option<Val>>>,
    params: Vec<Val>,
}

impl<'a> Eval<'a> {
    fn new(func: &'a PcssaFunction, params: Vec<Val>) -> Self {
        Eval {
            func,
            env: HashMap::new(),
            heap: Vec::new(),
            params,
        }
    }

    fn val(&self, v: ValueId) -> Val {
        *self.env.get(&v).unwrap_or(&Val::Undef)
    }

    fn slot(offset: i64) -> usize {
        assert!(offset >= 8 && (offset - 8) % 8 == 0, "evaluator: header access");
        ((offset - 8) / 8) as usize
    }

    fn run(&mut self, entry: BlockId) -> Val {
        let mut cur = entry;
        for _ in 0..10_000 {
            let insts = self.func.blocks.get(&cur).cloned().unwrap_or_default();
            for &inst in &insts {
                let op = self.func.insts.get(&inst).expect("evaluator: instruction");
                let r = self.func.inst_result(inst);
                match op {
                    PcOp::Const { val } => {
                        if let Some(r) = r {
                            self.env.insert(
                                r,
                                match val {
                                    PcConst::Int(i) => Val::Int(*i),
                                    PcConst::Bool(b) => Val::Int(i64::from(*b)),
                                    PcConst::Undefined | PcConst::Null => Val::Undef,
                                    PcConst::Float(_) | PcConst::Str(_) => {
                                        panic!("evaluator: unmodelled constant")
                                    }
                                },
                            );
                        }
                    }
                    PcOp::Param { idx } => {
                        if let Some(r) = r {
                            let v = self
                                .params
                                .get(*idx as usize)
                                .copied()
                                .unwrap_or(Val::Undef);
                            self.env.insert(r, v);
                        }
                    }
                    PcOp::Alloc { .. } => {
                        if let Some(r) = r {
                            self.heap.push(Vec::new());
                            self.env.insert(r, Val::Obj(self.heap.len() - 1));
                        }
                    }
                    PcOp::Store { addr, offset, val } => {
                        let Val::Obj(h) = self.val(*addr) else {
                            panic!("evaluator: store through a non-object")
                        };
                        let s = Self::slot(*offset);
                        let v = self.val(*val);
                        if self.heap[h].len() <= s {
                            self.heap[h].resize(s + 1, None);
                        }
                        self.heap[h][s] = Some(v);
                    }
                    PcOp::Load { addr, offset } => {
                        let Val::Obj(h) = self.val(*addr) else {
                            panic!("evaluator: load through a non-object")
                        };
                        let s = Self::slot(*offset);
                        let v = self.heap[h].get(s).copied().flatten().unwrap_or(Val::Undef);
                        if let Some(r) = r {
                            self.env.insert(r, v);
                        }
                    }
                    PcOp::Add { a, b } => {
                        if let Some(r) = r {
                            self.env.insert(r, Val::Int(self.val(*a).int() + self.val(*b).int()));
                        }
                    }
                    PcOp::Eq { a, b } => {
                        if let Some(r) = r {
                            self.env
                                .insert(r, Val::Int(i64::from(self.val(*a) == self.val(*b))));
                        }
                    }
                    _ => panic!("evaluator: unmodelled op {:?}", op),
                }
            }
            match self.func.terminators.get(&cur).expect("evaluator: terminator") {
                Terminator::Return { value } => {
                    return value.map(|v| self.val(v)).unwrap_or(Val::Undef)
                }
                Terminator::Throw { value } => return self.val(*value),
                Terminator::Jump { target } => cur = *target,
                Terminator::CondBranch {
                    cond,
                    then,
                    r#else,
                } => cur = if self.val(*cond).int() != 0 { *then } else { *r#else },
                _ => panic!("evaluator: unmodelled terminator"),
            }
        }
        panic!("evaluator: did not terminate");
    }
}

/// Evaluate `func` from its entry with no parameters.
fn evaluate(func: &PcssaFunction) -> Val {
    Eval::new(func, Vec::new()).run(func.entry)
}

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

/// A two-field object, both fields written then read, summed and returned.
/// The canonical promotable shape.
fn two_field_local() -> PcssaFunction {
    Img::new()
        .inst(blk(0), iid(0), alloc_size(2), vid(0))
        .inst(blk(0), iid(1), PcOp::Alloc { size: vid(0) }, vid(1))
        .inst(blk(0), iid(2), cint(1), vid(2))
        .inst_void(blk(0), iid(3), PcOp::Store { addr: vid(1), offset: 8, val: vid(2) })
        .inst(blk(0), iid(4), cint(2), vid(3))
        .inst_void(blk(0), iid(5), PcOp::Store { addr: vid(1), offset: 16, val: vid(3) })
        .inst(blk(0), iid(6), PcOp::Load { addr: vid(1), offset: 8 }, vid(4))
        .inst(blk(0), iid(7), PcOp::Load { addr: vid(1), offset: 16 }, vid(5))
        .inst(blk(0), iid(8), PcOp::Add { a: vid(4), b: vid(5) }, vid(6))
        .term(blk(0), Terminator::Return { value: Some(vid(6)) })
        .build()
        .0
}

/// The same object, returned to the caller: it escapes.
fn returned_object() -> PcssaFunction {
    Img::new()
        .inst(blk(0), iid(0), alloc_size(2), vid(0))
        .inst(blk(0), iid(1), PcOp::Alloc { size: vid(0) }, vid(1))
        .inst(blk(0), iid(2), cint(1), vid(2))
        .inst_void(blk(0), iid(3), PcOp::Store { addr: vid(1), offset: 8, val: vid(2) })
        .term(blk(0), Terminator::Return { value: Some(vid(1)) })
        .build()
        .0
}

/// The object handed to a call: it is captured.
fn call_arg_object() -> PcssaFunction {
    Img::new()
        .inst(blk(0), iid(0), alloc_size(2), vid(0))
        .inst(blk(0), iid(1), PcOp::Alloc { size: vid(0) }, vid(1))
        .param(vid(2), 0)
        .inst_void(blk(0), iid(3), PcOp::Call { callee: vid(2), args: vec![vid(1)] })
        .term(blk(0), Terminator::Return { value: None })
        .build()
        .0
}

/// The object compared with `===`: its identity is observed.
fn identity_observed() -> PcssaFunction {
    Img::new()
        .inst(blk(0), iid(0), alloc_size(2), vid(0))
        .inst(blk(0), iid(1), PcOp::Alloc { size: vid(0) }, vid(1))
        .param(vid(2), 0)
        .inst(blk(0), iid(3), PcOp::Eq { a: vid(1), b: vid(2) }, vid(3))
        .term(blk(0), Terminator::Return { value: Some(vid(3)) })
        .build()
        .0
}

/// A five-field object: non-escaping, but past `SROA_MAX_FIELDS`.
fn five_field_object() -> PcssaFunction {
    Img::new()
        .inst(blk(0), iid(0), alloc_size(5), vid(0))
        .inst(blk(0), iid(1), PcOp::Alloc { size: vid(0) }, vid(1))
        .inst(blk(0), iid(2), cint(1), vid(2))
        .inst_void(blk(0), iid(3), PcOp::Store { addr: vid(1), offset: 8, val: vid(2) })
        .inst(blk(0), iid(4), cint(2), vid(3))
        .inst_void(blk(0), iid(5), PcOp::Store { addr: vid(1), offset: 16, val: vid(3) })
        .inst(blk(0), iid(6), cint(3), vid(4))
        .inst_void(blk(0), iid(7), PcOp::Store { addr: vid(1), offset: 24, val: vid(4) })
        .inst(blk(0), iid(8), cint(4), vid(5))
        .inst_void(blk(0), iid(9), PcOp::Store { addr: vid(1), offset: 32, val: vid(5) })
        .inst(blk(0), iid(10), cint(5), vid(6))
        .inst_void(blk(0), iid(11), PcOp::Store { addr: vid(1), offset: 40, val: vid(6) })
        .inst(blk(0), iid(12), PcOp::Load { addr: vid(1), offset: 8 }, vid(7))
        .inst(blk(0), iid(13), PcOp::Load { addr: vid(1), offset: 16 }, vid(8))
        .inst(blk(0), iid(14), PcOp::Load { addr: vid(1), offset: 24 }, vid(9))
        .inst(blk(0), iid(15), PcOp::Load { addr: vid(1), offset: 32 }, vid(10))
        .inst(blk(0), iid(16), PcOp::Load { addr: vid(1), offset: 40 }, vid(11))
        .inst(blk(0), iid(17), PcOp::Add { a: vid(7), b: vid(8) }, vid(12))
        .inst(blk(0), iid(18), PcOp::Add { a: vid(12), b: vid(9) }, vid(13))
        .inst(blk(0), iid(19), PcOp::Add { a: vid(13), b: vid(10) }, vid(14))
        .inst(blk(0), iid(20), PcOp::Add { a: vid(14), b: vid(11) }, vid(15))
        .term(blk(0), Terminator::Return { value: Some(vid(15)) })
        .build()
        .0
}

/// A diamond: field 0 is written differently on each arm, then read at the
/// join. The reaching store is not unique, so the load is not forwardable.
///
/// The condition is a true constant, so only one arm ever runs — but the
/// analysis meets both, which is exactly the point: forwarding would have to
/// pick one.
fn diamond_unforwardable() -> PcssaFunction {
    Img::new()
        .block(blk(0))
        .block(blk(1))
        .block(blk(2))
        .block(blk(3))
        .inst(blk(0), iid(0), alloc_size(2), vid(0))
        .inst(blk(0), iid(1), PcOp::Alloc { size: vid(0) }, vid(1))
        .inst(blk(0), iid(2), cint(1), vid(2))
        .term(blk(0), Terminator::CondBranch { cond: vid(2), then: blk(1), r#else: blk(2) })
        .inst(blk(1), iid(3), cint(10), vid(3))
        .inst_void(blk(1), iid(4), PcOp::Store { addr: vid(1), offset: 8, val: vid(3) })
        .term(blk(1), Terminator::Jump { target: blk(3) })
        .inst(blk(2), iid(5), cint(20), vid(4))
        .inst_void(blk(2), iid(6), PcOp::Store { addr: vid(1), offset: 8, val: vid(4) })
        .term(blk(2), Terminator::Jump { target: blk(3) })
        .inst(blk(3), iid(7), PcOp::Load { addr: vid(1), offset: 8 }, vid(5))
        .term(blk(3), Terminator::Return { value: Some(vid(5)) })
        .edge(blk(0), blk(1))
        .edge(blk(0), blk(2))
        .edge(blk(1), blk(3))
        .edge(blk(2), blk(3))
        .build()
        .0
}

/// Field 1 is never written on any path, then read: it reads `undefined`.
fn unwritten_field_load() -> PcssaFunction {
    Img::new()
        .inst(blk(0), iid(0), alloc_size(2), vid(0))
        .inst(blk(0), iid(1), PcOp::Alloc { size: vid(0) }, vid(1))
        .inst(blk(0), iid(2), cint(1), vid(2))
        .inst_void(blk(0), iid(3), PcOp::Store { addr: vid(1), offset: 8, val: vid(2) })
        .inst(blk(0), iid(4), PcOp::Load { addr: vid(1), offset: 16 }, vid(3))
        .term(blk(0), Terminator::Return { value: Some(vid(3)) })
        .build()
        .0
}

/// An outer object holding an inner one. Round 1 promotes the outer; the
/// inner's only remaining uses are then field accesses, so round 2 promotes
/// it too. This is the nested-SROA-by-iteration case.
fn nested_objects() -> PcssaFunction {
    Img::new()
        .inst(blk(0), iid(0), alloc_size(2), vid(0))
        .inst(blk(0), iid(1), PcOp::Alloc { size: vid(0) }, vid(1))
        .inst(blk(0), iid(2), alloc_size(2), vid(2))
        .inst(blk(0), iid(3), PcOp::Alloc { size: vid(2) }, vid(3))
        .inst_void(blk(0), iid(4), PcOp::Store { addr: vid(1), offset: 8, val: vid(3) })
        .inst(blk(0), iid(5), cint(7), vid(4))
        .inst_void(blk(0), iid(6), PcOp::Store { addr: vid(3), offset: 8, val: vid(4) })
        .inst(blk(0), iid(7), cint(8), vid(5))
        .inst_void(blk(0), iid(8), PcOp::Store { addr: vid(3), offset: 16, val: vid(5) })
        .inst(blk(0), iid(9), PcOp::Load { addr: vid(1), offset: 8 }, vid(6))
        .inst(blk(0), iid(10), PcOp::Load { addr: vid(6), offset: 8 }, vid(7))
        .inst(blk(0), iid(11), PcOp::Load { addr: vid(6), offset: 16 }, vid(8))
        .inst(blk(0), iid(12), PcOp::Add { a: vid(7), b: vid(8) }, vid(9))
        .term(blk(0), Terminator::Return { value: Some(vid(9)) })
        .build()
        .0
}

/// An inner object stored into a container that is itself returned. The inner
/// escapes via the store, so it keeps its allocation — and the store edge
/// must still carry a reassembly map.
fn stored_into_escaping_container() -> PcssaFunction {
    Img::new()
        .inst(blk(0), iid(0), alloc_size(2), vid(0))
        .inst(blk(0), iid(1), PcOp::Alloc { size: vid(0) }, vid(1))
        .inst(blk(0), iid(2), alloc_size(2), vid(2))
        .inst(blk(0), iid(3), PcOp::Alloc { size: vid(2) }, vid(3))
        .inst(blk(0), iid(4), cint(5), vid(4))
        .inst_void(blk(0), iid(5), PcOp::Store { addr: vid(3), offset: 8, val: vid(4) })
        .inst_void(blk(0), iid(6), PcOp::Store { addr: vid(1), offset: 8, val: vid(3) })
        .inst(blk(0), iid(7), PcOp::Load { addr: vid(1), offset: 8 }, vid(5))
        .term(blk(0), Terminator::Return { value: Some(vid(1)) })
        .build()
        .0
}

/// A diamond whose arms write field 0 differently, then the object is
/// returned. The field state at the return edge is *unknown*, so no complete
/// map exists: the pass must report a gap, not guess.
fn materialization_gap() -> PcssaFunction {
    Img::new()
        .block(blk(0))
        .block(blk(1))
        .block(blk(2))
        .block(blk(3))
        .inst(blk(0), iid(0), alloc_size(2), vid(0))
        .inst(blk(0), iid(1), PcOp::Alloc { size: vid(0) }, vid(1))
        .inst(blk(0), iid(2), cint(0), vid(2))
        .term(blk(0), Terminator::CondBranch { cond: vid(2), then: blk(1), r#else: blk(2) })
        .inst(blk(1), iid(3), cint(10), vid(3))
        .inst_void(blk(1), iid(4), PcOp::Store { addr: vid(1), offset: 8, val: vid(3) })
        .term(blk(1), Terminator::Jump { target: blk(3) })
        .inst(blk(2), iid(5), cint(20), vid(4))
        .inst_void(blk(2), iid(6), PcOp::Store { addr: vid(1), offset: 8, val: vid(4) })
        .term(blk(2), Terminator::Jump { target: blk(3) })
        .term(blk(3), Terminator::Return { value: Some(vid(1)) })
        .edge(blk(0), blk(1))
        .edge(blk(0), blk(2))
        .edge(blk(1), blk(3))
        .edge(blk(2), blk(3))
        .build()
        .0
}

/// Three independent promotable objects: the budget stops after the first.
fn three_independent_objects() -> PcssaFunction {
    Img::new()
        .inst(blk(0), iid(0), alloc_size(1), vid(0))
        .inst(blk(0), iid(1), PcOp::Alloc { size: vid(0) }, vid(1))
        .inst(blk(0), iid(2), alloc_size(1), vid(2))
        .inst(blk(0), iid(3), PcOp::Alloc { size: vid(2) }, vid(3))
        .inst(blk(0), iid(4), alloc_size(1), vid(4))
        .inst(blk(0), iid(5), PcOp::Alloc { size: vid(4) }, vid(5))
        .inst(blk(0), iid(6), cint(1), vid(6))
        .inst_void(blk(0), iid(7), PcOp::Store { addr: vid(1), offset: 8, val: vid(6) })
        .inst(blk(0), iid(8), cint(2), vid(7))
        .inst_void(blk(0), iid(9), PcOp::Store { addr: vid(3), offset: 8, val: vid(7) })
        .inst(blk(0), iid(10), cint(3), vid(8))
        .inst_void(blk(0), iid(11), PcOp::Store { addr: vid(5), offset: 8, val: vid(8) })
        .inst(blk(0), iid(12), PcOp::Load { addr: vid(1), offset: 8 }, vid(9))
        .inst(blk(0), iid(13), PcOp::Load { addr: vid(3), offset: 8 }, vid(10))
        .inst(blk(0), iid(14), PcOp::Load { addr: vid(5), offset: 8 }, vid(11))
        .inst(blk(0), iid(15), PcOp::Add { a: vid(9), b: vid(10) }, vid(12))
        .inst(blk(0), iid(16), PcOp::Add { a: vid(12), b: vid(11) }, vid(13))
        .term(blk(0), Terminator::Return { value: Some(vid(13)) })
        .build()
        .0
}

/// An array allocation: never scalar-replaced by this pass.
fn array_allocation() -> PcssaFunction {
    Img::new()
        .inst(blk(0), iid(0), cint(4), vid(0))
        .inst(blk(0), iid(1), PcOp::AllocArray { len: vid(0) }, vid(1))
        .inst(blk(0), iid(2), PcOp::ArrayLength { arr: vid(1) }, vid(2))
        .term(blk(0), Terminator::Return { value: Some(vid(2)) })
        .build()
        .0
}

/// A mixed function: one promotable object, one object captured by a call,
/// one array. Used for the site-coverage check only — the evaluator does not
/// model calls, so this fixture is deliberately never evaluated.
fn mixed_sites() -> PcssaFunction {
    Img::new()
        .inst(blk(0), iid(0), alloc_size(2), vid(0))
        .inst(blk(0), iid(1), PcOp::Alloc { size: vid(0) }, vid(1))
        .inst(blk(0), iid(2), cint(1), vid(2))
        .inst_void(blk(0), iid(3), PcOp::Store { addr: vid(1), offset: 8, val: vid(2) })
        .inst(blk(0), iid(4), cint(2), vid(3))
        .inst_void(blk(0), iid(5), PcOp::Store { addr: vid(1), offset: 16, val: vid(3) })
        .inst(blk(0), iid(6), PcOp::Load { addr: vid(1), offset: 8 }, vid(4))
        .inst(blk(0), iid(7), PcOp::Load { addr: vid(1), offset: 16 }, vid(5))
        .inst(blk(0), iid(8), PcOp::Add { a: vid(4), b: vid(5) }, vid(6))
        .inst(blk(0), iid(9), alloc_size(2), vid(7))
        .inst(blk(0), iid(10), PcOp::Alloc { size: vid(7) }, vid(8))
        .inst(blk(0), iid(11), cint(3), vid(9))
        .inst_void(blk(0), iid(12), PcOp::Store { addr: vid(8), offset: 8, val: vid(9) })
        .param(vid(10), 0)
        .inst_void(blk(0), iid(13), PcOp::Call { callee: vid(10), args: vec![vid(8)] })
        .inst(blk(0), iid(14), cint(4), vid(11))
        .inst(blk(0), iid(15), PcOp::AllocArray { len: vid(11) }, vid(12))
        .inst(blk(0), iid(16), PcOp::Add { a: vid(6), b: vid(9) }, vid(13))
        .term(blk(0), Terminator::Return { value: Some(vid(13)) })
        .build()
        .0
}

// ---------------------------------------------------------------------------
// The independent replay
// ---------------------------------------------------------------------------

/// Re-derives everything the pass consumed, from the same raw IR, and
/// disposes of the pass's report against it.
struct T4Replay {
    before: PcssaFunction,
    sites: Vec<T4Site>,
}

impl T4Replay {
    fn new(func: &PcssaFunction) -> Self {
        T4Replay {
            before: func.clone(),
            sites: discover_t4_sites(func),
        }
    }

    /// The escape verdict this replay derives, independently of the pass.
    ///
    /// Read from the allocation's own record, because that is what the pass
    /// licenses from: `PcEscapeResult::escape_of` answers from a value-keyed
    /// map that is only "raised by its uses", so a value stored into a
    /// tracked container looks non-escaping there even though the container's
    /// state reached it. The per-allocation record carries the joined
    /// verdict, and it is the one the rewrite is checked against.
    fn escape_of(&self, v: ValueId) -> PcEscape {
        pc_analyze(&self.before)
            .alloc_of(v)
            .map(|a| a.escape)
            .unwrap_or(PcEscape::HeapEscape)
    }

    /// Every observable edge of every allocation that survives in `after`,
    /// as `(alloc, edge_inst, block, path)`. Derived here from the raw IR,
    /// never read out of the pass's report.
    fn surviving_edges(after: &PcssaFunction) -> BTreeSet<(ValueId, InstId, BlockId, &'static str)> {
        let res = pc_analyze(after);
        let mut out = BTreeSet::new();
        for (idx, a) in res.allocs().iter().enumerate() {
            for e in res.edges_of(idx as u32) {
                out.insert((a.result, e.inst(), e.block(), e.path()));
            }
        }
        out
    }

    /// The edges the report carries a materialization entry for.
    fn reported_edges(report: &T4PassReport) -> BTreeSet<(ValueId, InstId, BlockId, &'static str)> {
        report
            .materializations
            .iter()
            .map(|m| (m.alloc, m.edge_inst, m.block, m.path))
            .collect()
    }
}

/// A canonical, comparable signature of a report: what was promoted, what was
/// declined and why, and the rewritten function itself.
fn signature(r: &T4PassReport) -> String {
    let mut s = String::new();
    for t in &r.applied {
        s.push_str(&format!(
            "+i{}:v{}:n{}:f{}:s{};",
            t.inst().0,
            t.alloc().0,
            t.field_count(),
            t.loads_forwarded(),
            t.stores_removed()
        ));
    }
    for d in &r.declined {
        s.push_str(&format!("-i{}:v{}:{};", d.inst.0, d.alloc.0, d.reason.label()));
    }
    s.push_str(&format!("|{:?}|{:?}", r.func_after, r.stats));
    s
}

/// The single decline reason recorded for `inst`.
fn only_decline(report: &T4PassReport, inst: InstId) -> T4DeclineReason {
    let hits: Vec<&T4DeclineReason> = report
        .declined
        .iter()
        .filter(|d| d.inst == inst)
        .map(|d| &d.reason)
        .collect();
    assert_eq!(hits.len(), 1, "exactly one decline for {:?}", inst);
    hits[0].clone()
}

/// Assert the pass promoted nothing and declined `inst` for `reason`.
fn assert_declined(report: &T4PassReport, inst: InstId, reason: T4DeclineReason) {
    assert!(report.applied.is_empty(), "nothing may be promoted");
    assert_eq!(only_decline(report, inst), reason);
}

// ---------------------------------------------------------------------------
// Witness: a proven promotion
// ---------------------------------------------------------------------------

#[test]
fn promoted_local_object_is_bit_exact() {
    let before = two_field_local();
    let replay = T4Replay::new(&before);
    let report = run(&before);

    // The replay proves the premise independently: the allocation dies with
    // the frame.
    assert_eq!(replay.escape_of(vid(1)), PcEscape::NoEscape);

    // Exactly one rewrite, and it is the one the replay licensed.
    assert_eq!(report.applied.len(), 1);
    let t = &report.applied[0];
    assert_eq!(t.inst(), iid(1));
    assert_eq!(t.alloc(), vid(1));
    assert_eq!(t.field_count(), 2);
    assert_eq!(t.loads_forwarded(), 2);
    assert_eq!(t.stores_removed(), 2);
    assert!(report.covers_every_site(&replay.sites));

    // The allocation, both stores and both loads are gone; the sum now reads
    // the two constants directly.
    let after = &report.func_after;
    assert!(!after
        .insts
        .values()
        .any(|op| matches!(op, PcOp::Alloc { .. } | PcOp::AllocArray { .. })));
    assert!(!after
        .insts
        .values()
        .any(|op| matches!(op, PcOp::Store { .. } | PcOp::Load { .. })));
    let add = after
        .insts
        .values()
        .find(|op| matches!(op, PcOp::Add { .. }))
        .expect("the sum survives");
    match add {
        PcOp::Add { a, b } => {
            assert_eq!(*a, vid(2), "field 0 forwards to its store's value");
            assert_eq!(*b, vid(3), "field 1 forwards to its store's value");
        }
        _ => unreachable!(),
    }

    // The independent escape checker accepts the rewrite on its own terms.
    let rep = verify_promotion(&before, after).expect("verify_promotion");
    assert_eq!(rep.promoted, vec![vid(1)]);
    assert_eq!(rep.loads_forwarded, 2);
    assert_eq!(rep.stores_removed, 2);

    // And the two functions compute the same answer under an interpreter
    // that shares no code with the pass.
    assert_eq!(evaluate(&before), Val::Int(3));
    assert_eq!(evaluate(after), Val::Int(3));
}

#[test]
fn unwritten_field_reads_undefined() {
    let before = unwritten_field_load();
    let replay = T4Replay::new(&before);
    let report = run(&before);

    assert_eq!(replay.escape_of(vid(1)), PcEscape::NoEscape);
    assert_eq!(report.applied.len(), 1);
    assert_eq!(report.applied[0].alloc(), vid(1));

    // The load is replaced by the `undefined` constant, not by a guess.
    let after = &report.func_after;
    assert!(after
        .insts
        .values()
        .any(|op| matches!(op, PcOp::Const { val: PcConst::Undefined })));
    assert!(!after.insts.values().any(|op| matches!(op, PcOp::Load { .. })));

    assert_eq!(evaluate(&before), Val::Undef);
    assert_eq!(evaluate(after), Val::Undef);
}

#[test]
fn nested_objects_are_promoted_by_iteration() {
    let before = nested_objects();
    let replay = T4Replay::new(&before);
    let report = run(&before);

    // Both allocations die with the frame, so both are promotable — but the
    // inner one only becomes so once the outer is gone.
    assert_eq!(replay.escape_of(vid(1)), PcEscape::NoEscape);
    assert_eq!(replay.escape_of(vid(3)), PcEscape::NoEscape);

    // The landed plan blocks *both*, for two different coarse reasons, and
    // the pass promotes both anyway. That is the re-derivation doing real
    // work rather than inheriting a verdict: the outer is blocked because the
    // fixed point unions a container's points-to set with what it holds, so
    // an object storing a pointer "points at" two allocations and no read
    // through it forwards; the inner is blocked because a store into another
    // object is an observable edge, which only stops being true once the
    // outer's allocation — and with it the store — is gone.
    let landed = pc_analyze(&before);
    assert_eq!(
        landed.alloc_of(vid(1)).expect("outer").sroa,
        PcSroaPlan::Blocked("a field read is not forwardable")
    );
    assert_eq!(
        landed.alloc_of(vid(3)).expect("inner").sroa,
        PcSroaPlan::Blocked("reaches an observable edge")
    );

    assert_eq!(report.applied.len(), 2, "nested SROA needs two rounds");
    assert_eq!(report.applied[0].inst(), iid(1), "the outer goes first");
    assert_eq!(report.applied[1].inst(), iid(3), "then the inner");
    assert!(report.stats.rounds >= 2, "the iteration re-analysed");
    assert!(report.covers_every_site(&replay.sites));

    // Nothing survives: no allocation, no store, no load. The two constants
    // the inner's fields held are summed directly.
    let after = &report.func_after;
    assert!(!after
        .insts
        .values()
        .any(|op| matches!(op, PcOp::Alloc { .. } | PcOp::AllocArray { .. })));
    assert!(!after
        .insts
        .values()
        .any(|op| matches!(op, PcOp::Store { .. } | PcOp::Load { .. })));

    // The independent checker accepted each round on its own terms.
    assert_eq!(evaluate(&before), Val::Int(15));
    assert_eq!(evaluate(after), Val::Int(15));
}

// ---------------------------------------------------------------------------
// Adversarial: things that must keep their allocation
// ---------------------------------------------------------------------------

#[test]
fn returned_object_keeps_its_allocation_and_maps_the_return() {
    let before = returned_object();
    let replay = T4Replay::new(&before);
    let report = run(&before);

    assert_eq!(replay.escape_of(vid(1)), PcEscape::HeapEscape);
    assert_declined(&report, iid(1), T4DeclineReason::Escapes("return"));

    // The allocation survives, and the return edge carries a complete map.
    let after = &report.func_after;
    assert!(after.insts.values().any(|op| matches!(op, PcOp::Alloc { .. })));
    let m = report
        .materializations
        .iter()
        .find(|m| m.path == "return")
        .expect("the return edge is observable");
    assert_eq!(m.alloc, vid(1));
    assert_eq!(m.edge_inst, TERM);
    assert_eq!(m.block, blk(0));
    let map = m.map.as_ref().expect("a complete map");
    assert_eq!(map.virtual_objects.len(), 1);
    let fields: &Vec<(FieldId, ValueId)> =
        map.virtual_objects.values().next().unwrap();
    assert_eq!(
        fields,
        &vec![(FieldId(0), vid(2))],
        "field 0 reassembles to the value the reaching store wrote"
    );

    // Coverage: every edge the independent analysis finds is reported.
    assert_eq!(
        T4Replay::surviving_edges(after),
        T4Replay::reported_edges(&report)
    );

    assert_eq!(evaluate(&before), Val::Obj(0));
    assert_eq!(evaluate(after), Val::Obj(0));
}

#[test]
fn call_arg_object_is_captured() {
    let before = call_arg_object();
    let replay = T4Replay::new(&before);
    let report = run(&before);

    // A call argument is `ArgEscape`, and the analysis records the edge it
    // took, so the escape check fires before the capture check does. The
    // specific `Captured` verdict is only reachable for a capture the fixed
    // point records without raising the state, which no op in the vocabulary
    // produces.
    assert_eq!(replay.escape_of(vid(1)), PcEscape::ArgEscape);
    assert_declined(&report, iid(1), T4DeclineReason::Escapes("capture"));
    assert!(report
        .func_after
        .insts
        .values()
        .any(|op| matches!(op, PcOp::Alloc { .. })));
}

#[test]
fn identity_observed_object_is_not_promoted() {
    let before = identity_observed();
    let replay = T4Replay::new(&before);
    let report = run(&before);

    // `===` runs ToPrimitive, which is arbitrary user code: the object must
    // exist as an object at that point. The analysis records that as an
    // identity edge *and* raises the state, so the escape check fires first.
    assert_eq!(replay.escape_of(vid(1)), PcEscape::HeapEscape);
    assert_declined(&report, iid(1), T4DeclineReason::Escapes("identity"));
    assert!(report
        .func_after
        .insts
        .values()
        .any(|op| matches!(op, PcOp::Alloc { .. })));
    assert_eq!(evaluate(&before), Val::Int(0));
    assert_eq!(evaluate(&report.func_after), Val::Int(0));
}

#[test]
fn five_field_object_exceeds_the_field_budget() {
    let before = five_field_object();
    let replay = T4Replay::new(&before);
    let report = run(&before);

    // The decline is the register budget, not an escape: the replay proves
    // the object never leaves the frame.
    assert_eq!(replay.escape_of(vid(1)), PcEscape::NoEscape);
    assert_declined(&report, iid(1), T4DeclineReason::TooManyFields);
    assert_eq!(evaluate(&before), Val::Int(15));
    assert_eq!(evaluate(&report.func_after), Val::Int(15));
}

#[test]
fn diamond_load_is_not_forwarded() {
    let before = diamond_unforwardable();
    let replay = T4Replay::new(&before);
    let report = run(&before);

    assert_eq!(replay.escape_of(vid(1)), PcEscape::NoEscape);
    assert_declined(&report, iid(1), T4DeclineReason::UnforwardableLoad);

    // The load survives, so the join still reads whichever store reached it.
    let after = &report.func_after;
    assert!(after.insts.values().any(|op| matches!(op, PcOp::Load { .. })));
    assert!(after.insts.values().any(|op| matches!(op, PcOp::Alloc { .. })));

    assert_eq!(evaluate(&before), Val::Int(10));
    assert_eq!(evaluate(after), Val::Int(10));
}

#[test]
fn stored_into_escaping_container_keeps_the_allocation_and_maps_the_store() {
    let before = stored_into_escaping_container();
    let replay = T4Replay::new(&before);
    let report = run(&before);

    // The container is returned, so anything stored into it escapes too.
    assert_eq!(replay.escape_of(vid(1)), PcEscape::HeapEscape);
    assert_eq!(replay.escape_of(vid(3)), PcEscape::HeapEscape);
    assert_declined(&report, iid(3), T4DeclineReason::Escapes("store"));

    // The store edge carries the inner object's reassembly map.
    let m = report
        .materializations
        .iter()
        .find(|m| m.path == "store")
        .expect("the store edge is observable");
    assert_eq!(m.alloc, vid(3));
    assert_eq!(m.edge_inst, iid(6));
    let map = m.map.as_ref().expect("a complete map");
    let fields: &Vec<(FieldId, ValueId)> =
        map.virtual_objects.values().next().unwrap();
    assert_eq!(
        fields,
        &vec![(FieldId(0), vid(4))]
    );

    // The container's own return edge maps field 0 to the inner allocation.
    let cm = report
        .materializations
        .iter()
        .find(|m| m.path == "return")
        .expect("the container's return edge is observable");
    assert_eq!(cm.alloc, vid(1));
    let cmap = cm.map.as_ref().expect("a complete map");
    let cfields: &Vec<(FieldId, ValueId)> =
        cmap.virtual_objects.values().next().unwrap();
    assert_eq!(
        cfields,
        &vec![(FieldId(0), vid(3))]
    );

    assert_eq!(
        T4Replay::surviving_edges(&report.func_after),
        T4Replay::reported_edges(&report)
    );
    assert_eq!(evaluate(&before), Val::Obj(0));
    assert_eq!(evaluate(&report.func_after), Val::Obj(0));
}

#[test]
fn materialization_gap_is_reported_not_guessed() {
    let before = materialization_gap();
    let replay = T4Replay::new(&before);
    let report = run(&before);

    assert_eq!(replay.escape_of(vid(1)), PcEscape::HeapEscape);
    assert_declined(&report, iid(1), T4DeclineReason::Escapes("return"));

    // Two arms disagree about field 0, so no complete map exists. The pass
    // must say so rather than emit a partial one.
    let m = report
        .materializations
        .iter()
        .find(|m| m.path == "return")
        .expect("the return edge is observable");
    assert!(m.map.is_none(), "a map that would guess is not emitted");
    assert_eq!(m.gap, Some("field state unknown at the edge"));
    assert_eq!(report.stats.materialization_gaps, 1);
    assert_eq!(report.stats.materializations, 0);

    // The gap is still *covered*: the edge is named, just not resolved.
    assert_eq!(
        T4Replay::surviving_edges(&report.func_after),
        T4Replay::reported_edges(&report)
    );
}

#[test]
fn array_allocation_is_never_scalar_replaced() {
    let before = array_allocation();
    let report = run(&before);

    assert_declined(
        &report,
        iid(1),
        T4DeclineReason::UnreadableFieldCount,
    );
    assert!(report
        .func_after
        .insts
        .values()
        .any(|op| matches!(op, PcOp::AllocArray { .. })));
}

// ---------------------------------------------------------------------------
// Budget, coverage, determinism
// ---------------------------------------------------------------------------

#[test]
fn budget_exhaustion_is_deterministic() {
    let before = three_independent_objects();
    let replay = T4Replay::new(&before);
    for v in [vid(1), vid(3), vid(5)] {
        assert_eq!(replay.escape_of(v), PcEscape::NoEscape);
    }

    let first = run_budget(&before, 1);
    assert_eq!(first.applied.len(), 1, "the budget admits one promotion");
    assert_eq!(first.applied[0].inst(), iid(1), "the lowest site wins");
    assert_eq!(first.stats.budget_exhausted, 2);
    assert_eq!(
        only_decline(&first, iid(3)),
        T4DeclineReason::BudgetExceeded
    );
    assert_eq!(
        only_decline(&first, iid(5)),
        T4DeclineReason::BudgetExceeded
    );
    assert!(first.covers_every_site(&replay.sites));

    // The same budget, run again, decides identically.
    let second = run_budget(&before, 1);
    assert_eq!(signature(&first), signature(&second));

    // With the default budget all three go, and the answer is unchanged.
    let all = run(&before);
    assert_eq!(all.applied.len(), 3);
    assert_eq!(all.stats.budget_exhausted, 0);
    assert_eq!(evaluate(&before), Val::Int(6));
    assert_eq!(evaluate(&all.func_after), Val::Int(6));
    assert_eq!(evaluate(&first.func_after), Val::Int(6));
}

#[test]
fn every_site_is_covered_exactly_once() {
    let before = mixed_sites();
    let replay = T4Replay::new(&before);
    let report = run(&before);

    assert_eq!(replay.sites.len(), 3, "two objects and one array");
    assert!(report.covers_every_site(&replay.sites));

    // Each site appears exactly once across the two lists.
    let mut seen: BTreeSet<InstId> = BTreeSet::new();
    for t in &report.applied {
        assert!(seen.insert(t.inst()), "site handled twice");
    }
    for d in &report.declined {
        assert!(seen.insert(d.inst), "site handled twice");
    }
    assert_eq!(seen.len(), replay.sites.len());

    // The promotable one is promoted; the captured one and the array are not.
    assert_eq!(report.applied.len(), 1);
    assert_eq!(report.applied[0].inst(), iid(1));
    assert_eq!(
        only_decline(&report, iid(10)),
        T4DeclineReason::Escapes("capture")
    );
    assert_eq!(
        only_decline(&report, iid(15)),
        T4DeclineReason::UnreadableFieldCount
    );
}

#[test]
fn the_pass_is_deterministic() {
    let before = nested_objects();
    let a = run(&before);
    let b = run(&before);
    assert_eq!(signature(&a), signature(&b));
    assert_eq!(a.applied.len(), 2);
}

// ---------------------------------------------------------------------------
// Facts: reported, never approximated, and never a licence
// ---------------------------------------------------------------------------

#[test]
fn escape_facts_are_reported_unresolved_without_a_fact_id() {
    let before = two_field_local();
    let report = run(&before);
    assert_eq!(report.applied.len(), 1);

    // The escape families have no `FactRef` in the DPS plan vocabulary, so
    // with no ids supplied every one of them is *unresolved* — the artifact
    // must not claim a proof it cannot name.
    let expected: HashSet<Fact> = [
        Fact::NoEscape(vid(1)),
        Fact::NoCapture(vid(1)),
        Fact::IdentityPreserved(vid(1)),
    ]
    .into_iter()
    .collect();
    assert_eq!(report.facts_used, expected);
    assert_eq!(report.unresolved_facts, expected);
    assert!(report.fact_refs.get(&iid(1)).map_or(true, |r| r.is_empty()));
    assert_eq!(report.stats.fact_refs, 0);
}

#[test]
fn fact_ids_are_honored_when_the_package_names_them() {
    let before = two_field_local();
    let mut ids = HashMap::new();
    ids.insert(Fact::NoEscape(vid(1)), FactId(30));
    ids.insert(Fact::NoCapture(vid(1)), FactId(10));
    ids.insert(Fact::IdentityPreserved(vid(1)), FactId(20));

    let report = run_facts(&before, &ids);
    assert_eq!(report.applied.len(), 1);

    // Recorded, sorted by id, and fully resolved.
    let refs = report.fact_refs.get(&iid(1)).expect("refs for the rewrite");
    assert_eq!(refs, &vec![FactId(10), FactId(20), FactId(30)]);
    assert!(report.unresolved_facts.is_empty());
    assert_eq!(report.stats.fact_refs, 3);
}

#[test]
fn forged_facts_do_not_license_an_escaping_allocation() {
    let before = returned_object();
    // A proof package that *claims* the returned object does not escape.
    let mut ids = HashMap::new();
    ids.insert(Fact::NoEscape(vid(1)), FactId(7));
    ids.insert(Fact::NoCapture(vid(1)), FactId(8));

    let report = run_facts(&before, &ids);

    // The analysis, not the package, decides: the object is still returned.
    assert_declined(&report, iid(1), T4DeclineReason::Escapes("return"));
    assert!(report.fact_refs.is_empty(), "no rewrite, so no refs");
    assert!(report.facts_used.is_empty(), "and nothing was relied on");
    assert!(report.func_after.insts.values().any(|op| matches!(op, PcOp::Alloc { .. })));
}

// ---------------------------------------------------------------------------
// The independent escape checker, driven with hand-tampered rewrites.
//
// Each `PromotionError` variant is shown to be reachable, so the check the
// pass runs on every rewrite is not vacuous.
// ---------------------------------------------------------------------------

#[test]
fn verifier_rejects_a_new_allocation() {
    let before = two_field_local();
    let good = run(&before);
    assert_eq!(good.applied.len(), 1);

    // A rewrite that introduces an allocation the original did not have.
    let mut tampered = good.func_after.clone();
    let fresh_inst = InstId(900);
    let fresh_val = ValueId(900);
    tampered.insts.insert(fresh_inst, PcOp::Alloc { size: vid(2) });
    tampered.blocks.entry(blk(0)).or_default().push(fresh_inst);
    tampered
        .value_defs
        .insert(fresh_val, ValueDefinition::Instruction(fresh_inst));

    match verify_promotion(&before, &tampered) {
        Err(jx_ir::verify::escape::PromotionError::NewAllocation { val }) => {
            assert_eq!(val, fresh_val)
        }
        other => panic!("expected NewAllocation, got {:?}", other),
    }
}

#[test]
fn verifier_rejects_an_undefined_use() {
    let before = two_field_local();
    let good = run(&before);

    // A use of the deleted allocation, with nothing defining it.
    let mut tampered = good.func_after.clone();
    let use_inst = InstId(901);
    tampered
        .insts
        .insert(use_inst, PcOp::Load { addr: vid(1), offset: 8 });
    tampered.blocks.entry(blk(0)).or_default().push(use_inst);

    match verify_promotion(&before, &tampered) {
        Err(jx_ir::verify::escape::PromotionError::UndefinedUse { val }) => {
            assert_eq!(val, vid(1))
        }
        other => panic!("expected UndefinedUse, got {:?}", other),
    }
}

#[test]
fn verifier_rejects_an_undominated_use() {
    // A value defined on one arm of a branch and used at the join: the
    // signature of a load forwarded to a store that does not reach it.
    let before = Img::new()
        .block(blk(0))
        .block(blk(1))
        .block(blk(2))
        .block(blk(3))
        .inst(blk(0), iid(0), cint(1), vid(0))
        .term(
            blk(0),
            Terminator::CondBranch { cond: vid(0), then: blk(1), r#else: blk(2) },
        )
        .inst(blk(1), iid(1), cint(5), vid(1))
        .term(blk(1), Terminator::Jump { target: blk(3) })
        .term(blk(2), Terminator::Jump { target: blk(3) })
        .inst(blk(3), iid(2), PcOp::Add { a: vid(1), b: vid(0) }, vid(2))
        .term(blk(3), Terminator::Return { value: Some(vid(2)) })
        .edge(blk(0), blk(1))
        .edge(blk(0), blk(2))
        .edge(blk(1), blk(3))
        .edge(blk(2), blk(3))
        .build()
        .0;

    match verify_promotion(&before, &before) {
        Err(jx_ir::verify::escape::PromotionError::UseNotDominated { val, inst }) => {
            assert_eq!(val, vid(1));
            assert_eq!(inst, iid(2));
        }
        other => panic!("expected UseNotDominated, got {:?}", other),
    }
}

#[test]
fn verifier_rejects_a_deleted_escaping_allocation() {
    let before = returned_object();

    // The allocation and its store are deleted and the return is rewired to
    // a parameter, so no use is left undefined — but the object was returned.
    let mut tampered = before.clone();
    for dead in [iid(1), iid(2), iid(3)] {
        tampered.insts.remove(&dead);
        tampered
            .blocks
            .get_mut(&blk(0))
            .unwrap()
            .retain(|i| *i != dead);
    }
    tampered.value_defs.remove(&vid(1));
    tampered
        .terminators
        .insert(blk(0), Terminator::Return { value: Some(vid(2)) });
    tampered
        .value_defs
        .insert(vid(2), ValueDefinition::Parameter(ParamId(0)));

    match verify_promotion(&before, &tampered) {
        Err(jx_ir::verify::escape::PromotionError::DeletedEscapingAllocation { val, reason }) => {
            assert_eq!(val, vid(1));
            assert_eq!(reason, "return");
        }
        other => panic!("expected DeletedEscapingAllocation, got {:?}", other),
    }
}

#[test]
fn verifier_rejects_a_rewrite_that_removed_nothing() {
    let before = two_field_local();
    match verify_promotion(&before, &before) {
        Err(jx_ir::verify::escape::PromotionError::NothingPromoted) => {}
        other => panic!("expected NothingPromoted, got {:?}", other),
    }
}
