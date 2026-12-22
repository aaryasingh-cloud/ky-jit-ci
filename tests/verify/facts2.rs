//! Adversarial independent-verifier tests for the effect-dependent, call and
//! typed-array fact families the PC-SSA fact producer establishes
//! (`src/ir/pcssa/facts_producer.rs`; BASELINE Phase 4 / FINAL.md §6, F1/C1,
//! F3).
//!
//! `tests/verify/facts.rs` covers the op-semantic, constant and loop-bound
//! families. This module covers the four families whose admission depends on
//! *evidence the producer must go out and prove*:
//!
//! 1. **`StableBacking`** — the backing store cannot detach, resize or free
//!    between the defining op and the use. Adversarial: a `Call` anywhere in
//!    the function (re-entry can detach — F1/C1), an element/property store
//!    on the subject, an effect flagging re-entry / suspension / shared
//!    memory, or a *missing* effect summary. Unknown = absent.
//! 2. **`CallTarget`** — a direct call site whose single callee the
//!    closed-world call graph established. Adversarial: an indirect callee
//!    (load / property read / call result / φ / parameter), a site the graph
//!    does not name, and any re-entering instruction (a callback return could
//!    otherwise consume a stale target assumption — F1/C1).
//! 3. **Typed-array `InBounds`** — the index interval ⊆ `[0, len)` with
//!    `len` itself *established* by the IR. Adversarial: an index at or past
//!    the length, a negative index, an unproven length (a parameter), φ'ed
//!    buffers whose lengths disagree, and a length-clipped payload the
//!    witness cannot replay. The length is never invented.
//! 4. **`PrototypeFact` chains** — the full registry chain, whose
//!    `proto_chain_hash` is the `GuardPrototypeIntact` invalidation trigger.
//!    Adversarial: a stale chain (one that does not hash to the chain the
//!    registry establishes), an empty chain, a cycle in the registry, and a
//!    scalar subject.
//!
//! Every fact the producer publishes over these images is re-derived here
//! from its witness alone — through the landed per-family
//! [`jx_ir::ir::facts::witness::check_fact`] where that checker models the
//! family, and through an independent re-analysis written here where it does
//! not (a φ-defined induction variable is `NotWitnessed` there, fail closed).
//! A forged claim is rejected, never trusted (F3).

use jx_ir::ir::facts::grammar::{Fact, FuncId};
use jx_ir::ir::facts::validity::DominatorTree;
use jx_ir::ir::facts::witness::{check_fact, WitnessContext, WitnessError};
use jx_ir::ir::guards::proto_chain_hash;
use jx_ir::ir::pcssa::block::{Phi, PhiState, Terminator};
use jx_ir::ir::pcssa::effects::{EffectSummary, PropertyKey};
use jx_ir::ir::facts::grammar::ShapeIntegrity;
use jx_ir::ir::pcssa::facts_producer::{
    integrity_after_calls, rederive_proto_chain_identity, rederive_shape_identity, FactProducer,
    FactWitness, ObjectModel, ProducedFact, RealmStableIdentities, RealmStableIdentity,
    ShapeContent, ShapeContentHash,
};
use jx_ir::ir::pcssa::ids::{BlockId, EdgeId, InstId, InternalDefId, ParamId, PhiId, ValueId};
use jx_ir::ir::pcssa::ops::{PcConst, PcOp};
use jx_ir::ir::pcssa::transform::facts_invalidated_by_unknown_call;
use jx_ir::ir::pcssa::value::ValueDefinition;
use jx_ir::ir::types::Type;
use jx_ir::ssa::braun::ShapeId;
use jx_ir::verify::PcssaFunction;
use std::collections::{BTreeMap, HashMap};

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
// A tiny PC-SSA builder (integration tests cannot use the lib's `cfg(test)`
// fixtures, so the images are built here — same discipline as facts.rs).
// ---------------------------------------------------------------------------

struct FnBuilder {
    f: PcssaFunction,
}

impl FnBuilder {
    fn new(entry: BlockId) -> Self {
        Self {
            f: PcssaFunction::new(entry),
        }
    }

    fn block(mut self, b: BlockId, insts: Vec<InstId>) -> Self {
        self.f.blocks.insert(b, insts);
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

    fn term(mut self, b: BlockId, t: Terminator) -> Self {
        self.f.terminators.insert(b, t);
        self
    }

    fn phi(
        mut self,
        b: BlockId,
        id: u32,
        result: ValueId,
        operands: Vec<(u32, ValueId)>,
    ) -> Self {
        let mut ops = BTreeMap::new();
        for (e, v) in operands {
            ops.insert(EdgeId(e), v);
        }
        self.f.phis.entry(b).or_default().push(Phi {
            id: PhiId(id),
            result,
            operands: ops,
            state: PhiState::Completed,
            block: b,
        });
        self.f
            .value_defs
            .insert(result, ValueDefinition::InternalDefinition(InternalDefId(id)));
        self
    }

    fn param(mut self, v: ValueId, idx: u32) -> Self {
        self.f
            .value_defs
            .insert(v, ValueDefinition::Parameter(ParamId(idx)));
        self
    }

    fn build(self) -> PcssaFunction {
        self.f
    }
}

// ---------------------------------------------------------------------------
// Effect-summary helpers — the effect-dependent families fail closed without
// them, so every fixture that expects a fact must seal its instructions.
// ---------------------------------------------------------------------------

/// Which single flag a *non-pure* summary carries.
#[derive(Clone, Copy, Debug)]
enum Flag {
    MayReenter,
    MaySuspend,
    MaySharedMemory,
    MayCallUserCode,
    MayCallHost,
}

fn flagged(flag: Flag) -> EffectSummary {
    let mut e = EffectSummary::pure();
    match flag {
        Flag::MayReenter => e.may_reenter = true,
        Flag::MaySuspend => e.may_suspend = true,
        Flag::MaySharedMemory => e.may_access_shared_memory = true,
        Flag::MayCallUserCode => e.may_call_user_code = true,
        Flag::MayCallHost => e.may_call_host = true,
    }
    e
}

/// Every instruction of `f` gets a pure summary.
fn all_pure(f: &PcssaFunction) -> HashMap<InstId, EffectSummary> {
    let mut m = HashMap::new();
    for insts in f.blocks.values() {
        for &i in insts {
            m.insert(i, EffectSummary::pure());
        }
    }
    m
}

/// Every instruction pure except `inst`, which carries `flag`.
fn all_pure_except(f: &PcssaFunction, inst: InstId, flag: Flag) -> HashMap<InstId, EffectSummary> {
    let mut m = all_pure(f);
    m.insert(inst, flagged(flag));
    m
}

// ---------------------------------------------------------------------------
// The replay harness: the function under check plus the effect / dominator
// context the per-family checkers consult.
// ---------------------------------------------------------------------------

struct Replay<'a> {
    f: &'a PcssaFunction,
    effects: HashMap<InstId, EffectSummary>,
    doms: DominatorTree,
}

impl<'a> Replay<'a> {
    fn new(f: &'a PcssaFunction) -> Self {
        Self {
            f,
            effects: HashMap::new(),
            doms: DominatorTree::new(),
        }
    }

    fn with_effects(f: &'a PcssaFunction, effects: HashMap<InstId, EffectSummary>) -> Self {
        Self {
            f,
            effects,
            doms: DominatorTree::new(),
        }
    }

    fn ctx(&self) -> WitnessContext<'_> {
        WitnessContext::new(self.f, &self.effects, &self.doms)
    }
}

fn family(fact: &Fact) -> &'static str {
    match fact {
        Fact::NonNull(_) => "NonNull",
        Fact::ValueType(..) => "ValueType",
        Fact::ExactInteger(_) => "ExactInteger",
        Fact::IntRange(..) => "IntRange",
        Fact::ShapeFact(..) => "ShapeFact",
        Fact::OwnDataProperty(..) => "OwnDataProperty",
        Fact::PrototypeFact(..) => "PrototypeFact",
        Fact::InBounds(..) => "InBounds",
        Fact::StableBacking(_) => "StableBacking",
        Fact::NoAlias(..) => "NoAlias",
        Fact::NoEscape(_) => "NoEscape",
        Fact::NoCapture(_) => "NoCapture",
        Fact::IdentityPreserved(_) => "IdentityPreserved",
        Fact::MemoryDependenceFree(_) => "MemoryDependenceFree",
        Fact::CallTarget(..) => "CallTarget",
        Fact::Aligned(..) => "Aligned",
        Fact::FPReassoc(_) => "FPReassoc",
    }
}

fn subject(fact: &Fact) -> Option<ValueId> {
    fact.subject_value()
}

/// Run the producer with the supplied effect summaries and call graph.
fn produce(
    f: &PcssaFunction,
    model: ObjectModel,
    effects: HashMap<InstId, EffectSummary>,
    targets: BTreeMap<InstId, FuncId>,
) -> Vec<ProducedFact> {
    FactProducer::new(f, model)
        .with_effects(effects)
        .with_direct_call_targets(targets)
        .produce()
}

/// [`produce`], keeping the realm-stable identities published beside the
/// shape / prototype facts. Borrows the model so a test can re-derive from the
/// same model afterwards.
fn produce_identities(
    f: &PcssaFunction,
    model: &ObjectModel,
) -> (Vec<ProducedFact>, RealmStableIdentities) {
    FactProducer::new(f, model.clone()).produce_with_identities()
}

fn has_fact(facts: &[ProducedFact], want: &Fact) -> bool {
    facts.iter().any(|pf| &pf.fact == want)
}

fn count_family(facts: &[ProducedFact], name: &str) -> usize {
    facts.iter().filter(|pf| family(&pf.fact) == name).count()
}

fn find_fact<'a>(facts: &'a [ProducedFact], want: &Fact) -> Option<&'a ProducedFact> {
    facts.iter().find(|pf| &pf.fact == want)
}

/// Every `InBounds` payload published for `v`, sorted — the complete set of
/// index intervals the producer claims for one subject.
fn in_bounds_on(facts: &[ProducedFact], v: ValueId) -> Vec<(u64, u64)> {
    let mut out: Vec<(u64, u64)> = facts
        .iter()
        .filter_map(|pf| match pf.fact {
            Fact::InBounds(subj, lo, hi) if subj == v => Some((lo, hi)),
            _ => None,
        })
        .collect();
    out.sort_unstable();
    out
}

/// Assert every produced fact survives independent re-derivation.
fn replay_all(r: &Replay, facts: &[ProducedFact], what: &str) {
    for pf in facts {
        replay(r, pf).unwrap_or_else(|e| panic!("{}: fact {:?} failed replay: {}", what, pf.fact, e));
    }
}
// ---------------------------------------------------------------------------
// Independent replay — re-derive each claim from its witness alone.
// ---------------------------------------------------------------------------

/// Re-derive `pf`'s claim from its witness alone. `Err` carries the reason.
fn replay(r: &Replay, pf: &ProducedFact) -> Result<(), String> {
    match &pf.witness {
        // The witness must name the instruction that actually defines the
        // subject — a stale or repointed witness is rejected here, before the
        // landed checker even runs.
        FactWitness::DefiningOp { inst } => {
            let v = subject(&pf.fact).ok_or("fact has no value subject")?;
            match r.f.value_defs.get(&v) {
                Some(ValueDefinition::Instruction(i)) if *i == *inst => {}
                other => {
                    return Err(format!(
                        "witness names inst {:?} but the subject {:?} is defined by {:?}",
                        inst, v, other
                    ))
                }
            }
            // The landed independent per-family checker re-reads the defining
            // op from the IR and re-derives the claim (F3: never trust the
            // recorded payload).
            check_fact(&pf.fact, &r.ctx()).map_err(|e| e.to_string())
        }
        FactWitness::Constant { inst, value } => {
            let v = subject(&pf.fact).ok_or("fact has no value subject")?;
            let names_def = matches!(
                r.f.value_defs.get(&v),
                Some(ValueDefinition::Instruction(i)) if *i == *inst
            );
            let value_matches = match r.f.op(*inst) {
                Some(PcOp::Const { val: PcConst::Int(c) }) => *c == *value,
                Some(PcOp::Const { val: PcConst::Float(f) }) => {
                    f.is_finite() && f.fract() == 0.0 && *f as i64 == *value
                }
                _ => false,
            };
            if !names_def || !value_matches {
                return Err(format!(
                    "constant witness (inst {:?}, value {}) does not match the IR definition of {:?}",
                    inst, value, v
                ));
            }
            check_fact(&pf.fact, &r.ctx()).map_err(|e| e.to_string())
        }
        FactWitness::LoopBound { .. } => replay_loop_bound(r, pf),
    }
}

/// block -> successors, recomputed here (never imported from the producer).
fn succs_of(f: &PcssaFunction) -> BTreeMap<BlockId, Vec<BlockId>> {
    let mut succs: BTreeMap<BlockId, Vec<BlockId>> = BTreeMap::new();
    for (&b, term) in &f.terminators {
        let targets: Vec<BlockId> = match term {
            Terminator::Jump { target } => vec![*target],
            Terminator::CondBranch { then, r#else, .. } => vec![*then, *r#else],
            Terminator::Switch { cases, default, .. } => {
                let mut v: Vec<BlockId> = cases.iter().map(|(_, b)| *b).collect();
                v.push(*default);
                v
            }
            Terminator::TryEnter { body, catch, finally } => {
                let mut v = vec![*body, *catch];
                if let Some(x) = finally {
                    v.push(*x);
                }
                v
            }
            Terminator::Return { .. } | Terminator::Throw { .. } | Terminator::Unreachable => vec![],
        };
        succs.insert(b, targets);
    }
    succs
}

fn preds_of(succs: &BTreeMap<BlockId, Vec<BlockId>>) -> BTreeMap<BlockId, Vec<BlockId>> {
    let mut preds: BTreeMap<BlockId, Vec<BlockId>> = BTreeMap::new();
    for (b, targets) in succs {
        for t in targets {
            preds.entry(*t).or_default().push(*b);
        }
    }
    preds
}

fn reachable_from(start: BlockId, succs: &BTreeMap<BlockId, Vec<BlockId>>) -> BTreeMap<BlockId, bool> {
    let mut seen: BTreeMap<BlockId, bool> = BTreeMap::new();
    let mut stack: Vec<BlockId> = succs.get(&start).cloned().unwrap_or_default();
    while let Some(b) = stack.pop() {
        if seen.insert(b, true).is_none() {
            if let Some(s) = succs.get(&b) {
                stack.extend(s.iter().copied());
            }
        }
    }
    seen
}

fn is_loop_header(f: &PcssaFunction, h: BlockId) -> bool {
    let succs = succs_of(f);
    let preds = preds_of(&succs);
    let reach = reachable_from(h, &succs);
    preds
        .get(&h)
        .map(|ps| ps.iter().any(|p| reach.contains_key(p)))
        .unwrap_or(false)
}

fn def_op(f: &PcssaFunction, v: ValueId) -> Option<&PcOp> {
    f.value_defs
        .get(&v)
        .and_then(|d| d.as_instruction())
        .and_then(|i| f.op(i))
}

fn const_int(f: &PcssaFunction, v: ValueId) -> Option<i64> {
    match def_op(f, v) {
        Some(PcOp::Const { val: PcConst::Int(c) }) => Some(*c),
        _ => None,
    }
}

/// An independent re-analysis of the counted loop at `header`.
#[derive(Clone, Copy)]
struct LoopShape {
    init: i64,
    step: i64,
    bound: i64,
    inclusive: bool,
    upward: bool,
}

fn reground_loop(f: &PcssaFunction, header: BlockId, iv: ValueId) -> Option<LoopShape> {
    if !is_loop_header(f, header) {
        return None;
    }
    let phis = f.phis.get(&header)?;
    let phi = phis.iter().find(|p| p.result == iv)?;
    let mut back: Option<ValueId> = None;
    let mut step = 0i64;
    for ov in phi.operands.values() {
        let s = match def_op(f, *ov)? {
            PcOp::Add { a, b } | PcOp::CheckedAdd { a, b } => {
                if *a == iv {
                    const_int(f, *b)
                } else if *b == iv {
                    const_int(f, *a)
                } else {
                    None
                }
            }
            PcOp::Sub { a, b } => {
                if *a == iv {
                    const_int(f, *b).map(|k| k.wrapping_neg())
                } else {
                    None
                }
            }
            _ => continue,
        };
        if let Some(s) = s {
            if back.is_some() {
                return None; // several increments: not a clean counted loop
            }
            back = Some(*ov);
            step = s;
        }
    }
    let back = back?;
    if step == 0 {
        return None;
    }
    let mut init: Option<i64> = None;
    for ov in phi.operands.values() {
        if *ov == back {
            continue;
        }
        let c = const_int(f, *ov)?;
        init = Some(init.map_or(c, |m| m.min(c)));
    }
    let init = init?;
    let cond = match f.terminators.get(&header)? {
        Terminator::CondBranch { cond, .. } => *cond,
        _ => return None,
    };
    let (a, b, lt, le) = match def_op(f, cond)? {
        PcOp::Lt { a, b } => (*a, *b, true, false),
        PcOp::Le { a, b } => (*a, *b, false, true),
        PcOp::Gt { a, b } => (*a, *b, false, false),
        PcOp::Ge { a, b } => (*a, *b, false, true),
        _ => return None,
    };
    let (bound, iv_is_a) = if a == iv {
        (const_int(f, b)?, true)
    } else if b == iv {
        (const_int(f, a)?, false)
    } else {
        return None;
    };
    let (inclusive, upward) = match (lt, le, iv_is_a) {
        (true, _, true) => (false, true),
        (true, _, false) => (false, false),
        (_, true, true) => (true, true),
        (_, true, false) => (true, false),
        (false, false, true) => (false, false),
        (false, false, false) => (false, true),
    };
    Some(LoopShape { init, step, bound, inclusive, upward })
}

fn interval_of(s: &LoopShape) -> Option<(i64, i64)> {
    if s.step == 0 {
        return None;
    }
    let (lo, hi) = match (s.upward, s.inclusive) {
        (true, false) => (s.init, s.bound - 1),
        (true, true) => (s.init, s.bound),
        (false, false) => (s.bound + 1, s.init),
        (false, true) => (s.bound, s.init),
    };
    if lo > hi {
        return None;
    }
    Some((lo, hi))
}

/// The oracle: every value the IV actually holds at the header.
fn simulate(s: &LoopShape) -> Vec<i64> {
    let mut out = Vec::new();
    let mut v = s.init;
    for _ in 0..100_000 {
        let cont = match (s.upward, s.inclusive) {
            (true, false) => v < s.bound,
            (true, true) => v <= s.bound,
            (false, false) => v > s.bound,
            (false, true) => v >= s.bound,
        };
        if !cont {
            return out;
        }
        out.push(v);
        v += s.step;
    }
    out
}

/// Replay a loop-bound fact: re-ground the witness in the IR, recompute the
/// interval, compare against the payload, then check the interval contains
/// every value the loop really visits.
fn replay_loop_bound(r: &Replay, pf: &ProducedFact) -> Result<(), String> {
    let FactWitness::LoopBound { header, iv, init, step, bound, inclusive } = pf.witness.clone()
    else {
        return Err("not a loop-bound witness".into());
    };
    if !matches!(pf.fact, Fact::ExactInteger(_) | Fact::IntRange(..) | Fact::InBounds(..)) {
        return Err(format!("loop witness attached to non-loop family {:?}", pf.fact));
    }
    let shape = reground_loop(r.f, header, iv)
        .ok_or_else(|| format!("no counted loop at header {:?} for iv {:?}", header, iv))?;
    if (shape.init, shape.step, shape.bound, shape.inclusive) != (init, step, bound, inclusive) {
        return Err(format!(
            "witness fields (init={}, step={}, bound={}, inclusive={}) contradict the IR \
             (init={}, step={}, bound={}, inclusive={})",
            init, step, bound, inclusive, shape.init, shape.step, shape.bound, shape.inclusive
        ));
    }
    let (rlo, rhi) = interval_of(&shape).ok_or("re-grounded loop has no finite interval")?;
    match &pf.fact {
        Fact::ExactInteger(_) => {}
        Fact::IntRange(_, lo, hi) => {
            if (*lo, *hi) != (rlo, rhi) {
                return Err(format!(
                    "payload interval [{}, {}] is not the re-derived interval [{}, {}]",
                    lo, hi, rlo, rhi
                ));
            }
        }
        Fact::InBounds(_, lo, hi) => {
            // Half-open payload: the derived inclusive interval widened by
            // one. A length-clipped payload is unpublishable — the witness
            // pins the claim to exactly this interval.
            if *lo != rlo as u64 || *hi != (rhi + 1) as u64 {
                return Err(format!(
                    "payload bounds [{}, {}) are not the derived interval [{}, {}] widened by one",
                    lo, hi, rlo, rhi
                ));
            }
        }
        _ => return Err(format!("loop witness attached to non-loop family {:?}", pf.fact)),
    }
    if matches!(pf.fact, Fact::IntRange(..) | Fact::InBounds(..)) {
        let visited = simulate(&shape);
        if visited.len() >= 100_000 {
            return Err("loop does not terminate within the simulation cap".into());
        }
        let (clo, chi) = match &pf.fact {
            Fact::InBounds(_, lo, hi) => (*lo as i64, *hi as i64 - 1), // half-open
            _ => (rlo, rhi),
        };
        if let Some(bad) = visited.iter().find(|v| **v < clo || **v > chi) {
            return Err(format!(
                "visited value {} escapes the claimed interval [{}, {}]",
                bad, clo, chi
            ));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

/// A Float64Array image: `buf = AllocArray(len)`, `view = TypedArrayKind(buf)`,
/// `x = view[idx]` — the shape the T1 numeric path consumes.
fn ta_const_index(len: i64, idx: i64) -> PcssaFunction {
    FnBuilder::new(blk(0))
        .inst(blk(0), iid(0), PcOp::Const { val: PcConst::Int(len) }, vid(1))
        .inst(blk(0), iid(1), PcOp::AllocArray { len: vid(1) }, vid(2))
        .inst(
            blk(0),
            iid(2),
            PcOp::TypedArrayKind { arr: vid(2), kind: "Float64" },
            vid(3),
        )
        .inst(blk(0), iid(3), PcOp::Const { val: PcConst::Int(idx) }, vid(4))
        .inst(blk(0), iid(4), PcOp::TypedArrayLoad { arr: vid(3), idx: vid(4) }, vid(5))
        .term(blk(0), Terminator::Return { value: Some(vid(5)) })
        .build()
}

/// The same image plus one extra instruction `extra` in the entry block.
fn ta_const_index_with(len: i64, idx: i64, extra: PcOp, result: ValueId, inst: InstId) -> PcssaFunction {
    FnBuilder::new(blk(0))
        .inst(blk(0), iid(0), PcOp::Const { val: PcConst::Int(len) }, vid(1))
        .inst(blk(0), iid(1), PcOp::AllocArray { len: vid(1) }, vid(2))
        .inst(
            blk(0),
            iid(2),
            PcOp::TypedArrayKind { arr: vid(2), kind: "Float64" },
            vid(3),
        )
        .inst(blk(0), iid(3), PcOp::Const { val: PcConst::Int(idx) }, vid(4))
        .inst(blk(0), iid(4), PcOp::TypedArrayLoad { arr: vid(3), idx: vid(4) }, vid(5))
        .inst(blk(0), inst, extra, result)
        .term(blk(0), Terminator::Return { value: Some(vid(5)) })
        .build()
}

/// A Float64Array whose length is a *parameter* — the IR establishes no
/// length, so no typed-array bounds fact is publishable.
fn ta_unproven_length() -> PcssaFunction {
    FnBuilder::new(blk(0))
        .param(vid(1), 0)
        .inst(blk(0), iid(1), PcOp::AllocArray { len: vid(1) }, vid(2))
        .inst(
            blk(0),
            iid(2),
            PcOp::TypedArrayKind { arr: vid(2), kind: "Float64" },
            vid(3),
        )
        .inst(blk(0), iid(3), PcOp::Const { val: PcConst::Int(0) }, vid(4))
        .inst(blk(0), iid(4), PcOp::TypedArrayLoad { arr: vid(3), idx: vid(4) }, vid(5))
        .term(blk(0), Terminator::Return { value: Some(vid(5)) })
        .build()
}

/// Two buffers of *different* established lengths joined by a φ, then viewed
/// and indexed: no operand pair agrees, so no length is established.
fn ta_phi_buffers_disagree() -> PcssaFunction {
    FnBuilder::new(blk(0))
        .inst(blk(0), iid(0), PcOp::Const { val: PcConst::Int(4) }, vid(1))
        .inst(blk(0), iid(1), PcOp::Const { val: PcConst::Int(8) }, vid(2))
        .inst(blk(0), iid(2), PcOp::AllocArray { len: vid(1) }, vid(3))
        .inst(blk(0), iid(3), PcOp::AllocArray { len: vid(2) }, vid(4))
        .inst(blk(0), iid(4), PcOp::Const { val: PcConst::Bool(true) }, vid(5))
        .term(
            blk(0),
            Terminator::CondBranch { cond: vid(5), then: blk(1), r#else: blk(2) },
        )
        .block(blk(1), vec![])
        .term(blk(1), Terminator::Jump { target: blk(3) })
        .block(blk(2), vec![])
        .term(blk(2), Terminator::Jump { target: blk(3) })
        .block(blk(3), vec![])
        .phi(blk(3), 0, vid(6), vec![(0, vid(3)), (1, vid(4))]) // buffer φ
        .inst(
            blk(3),
            iid(5),
            PcOp::TypedArrayKind { arr: vid(6), kind: "Float64" },
            vid(7),
        )
        .inst(blk(3), iid(6), PcOp::Const { val: PcConst::Int(0) }, vid(8))
        .inst(blk(3), iid(7), PcOp::TypedArrayLoad { arr: vid(7), idx: vid(8) }, vid(9))
        .term(blk(3), Terminator::Return { value: Some(vid(9)) })
        .build()
}

/// Both φ operands name the *same* buffer, so the length is established even
/// though the buffer arrives through a join.
fn ta_phi_buffers_agree() -> PcssaFunction {
    FnBuilder::new(blk(0))
        .inst(blk(0), iid(0), PcOp::Const { val: PcConst::Int(4) }, vid(1))
        .inst(blk(0), iid(1), PcOp::AllocArray { len: vid(1) }, vid(2))
        .inst(blk(0), iid(2), PcOp::Const { val: PcConst::Bool(true) }, vid(3))
        .term(
            blk(0),
            Terminator::CondBranch { cond: vid(3), then: blk(1), r#else: blk(2) },
        )
        .block(blk(1), vec![])
        .term(blk(1), Terminator::Jump { target: blk(3) })
        .block(blk(2), vec![])
        .term(blk(2), Terminator::Jump { target: blk(3) })
        .block(blk(3), vec![])
        .phi(blk(3), 0, vid(4), vec![(0, vid(2)), (1, vid(2))]) // same buffer
        .inst(
            blk(3),
            iid(3),
            PcOp::TypedArrayKind { arr: vid(4), kind: "Float64" },
            vid(5),
        )
        .inst(blk(3), iid(4), PcOp::Const { val: PcConst::Int(2) }, vid(6))
        .inst(blk(3), iid(5), PcOp::TypedArrayLoad { arr: vid(5), idx: vid(6) }, vid(7))
        .term(blk(3), Terminator::Return { value: Some(vid(7)) })
        .build()
}

/// A counted loop indexing a Float64Array: `for (i = 0; i < bound; i++) x += view[i]`.
/// `buffer_len` is the view's established element count.
fn ta_loop(buffer_len: i64, bound: i64) -> PcssaFunction {
    FnBuilder::new(blk(0))
        .inst(blk(0), iid(0), PcOp::Const { val: PcConst::Int(0) }, vid(1)) // iv init
        .inst(blk(0), iid(1), PcOp::Const { val: PcConst::Int(bound) }, vid(2)) // guard bound
        .inst(blk(0), iid(2), PcOp::Const { val: PcConst::Int(1) }, vid(3)) // step
        .inst(blk(0), iid(3), PcOp::Const { val: PcConst::Int(buffer_len) }, vid(4))
        .inst(blk(0), iid(4), PcOp::AllocArray { len: vid(4) }, vid(5)) // buffer
        .inst(
            blk(0),
            iid(5),
            PcOp::TypedArrayKind { arr: vid(5), kind: "Float64" },
            vid(6),
        ) // view
        .term(blk(0), Terminator::Jump { target: blk(1) })
        .block(blk(1), vec![])
        .phi(blk(1), 0, vid(7), vec![(0, vid(1)), (1, vid(8))]) // iv
        .inst(blk(1), iid(6), PcOp::Lt { a: vid(7), b: vid(2) }, vid(9)) // guard
        .term(
            blk(1),
            Terminator::CondBranch { cond: vid(9), then: blk(2), r#else: blk(3) },
        )
        .block(blk(2), vec![])
        .inst(blk(2), iid(7), PcOp::TypedArrayLoad { arr: vid(6), idx: vid(7) }, vid(10))
        .inst(blk(2), iid(8), PcOp::Add { a: vid(7), b: vid(3) }, vid(8)) // inc
        .term(blk(2), Terminator::Jump { target: blk(1) })
        .block(blk(3), vec![])
        .term(blk(3), Terminator::Return { value: Some(vid(10)) })
        .build()
}

/// One direct call site whose callee is a statically stable constant.
fn direct_call_image() -> PcssaFunction {
    FnBuilder::new(blk(0))
        .inst(blk(0), iid(0), PcOp::Const { val: PcConst::Str("callee".into()) }, vid(1))
        .inst(blk(0), iid(1), PcOp::Const { val: PcConst::Int(1) }, vid(2))
        .inst(blk(0), iid(2), PcOp::Call { callee: vid(1), args: vec![vid(2)] }, vid(3))
        .term(blk(0), Terminator::Return { value: Some(vid(3)) })
        .build()
}

/// Two direct call sites with distinct statically stable callees.
fn two_call_sites_image() -> PcssaFunction {
    FnBuilder::new(blk(0))
        .inst(blk(0), iid(0), PcOp::Const { val: PcConst::Str("f".into()) }, vid(1))
        .inst(blk(0), iid(1), PcOp::Const { val: PcConst::Str("g".into()) }, vid(2))
        .inst(blk(0), iid(2), PcOp::Call { callee: vid(1), args: vec![] }, vid(3))
        .inst(blk(0), iid(3), PcOp::Call { callee: vid(2), args: vec![] }, vid(4))
        .term(blk(0), Terminator::Return { value: Some(vid(3)) })
        .build()
}

/// A call whose callee arrives through `how` — every shape here is *indirect*,
/// so no `CallTarget` is publishable for it.
fn indirect_call_image(how: Indirect) -> PcssaFunction {
    let mut b = FnBuilder::new(blk(0))
        .inst(blk(0), iid(0), PcOp::Const { val: PcConst::Int(0) }, vid(9)); // slot base
    match how {
        Indirect::Load => {
            b = b.inst(blk(0), iid(1), PcOp::Load { addr: vid(9), offset: 0 }, vid(1));
        }
        Indirect::GetProp => {
            b = b
                .inst(blk(0), iid(1), PcOp::Const { val: PcConst::Int(3) }, vid(8))
                .inst(blk(0), iid(2), PcOp::GetProp { obj: vid(9), key: vid(8) }, vid(1));
        }
        Indirect::CallResult => {
            b = b
                .inst(blk(0), iid(1), PcOp::Const { val: PcConst::Str("h".into()) }, vid(7))
                .inst(blk(0), iid(2), PcOp::Call { callee: vid(7), args: vec![] }, vid(1));
        }
        Indirect::Param => {
            b = b.param(vid(1), 0);
        }
        Indirect::Phi => {
            b = b
                .inst(blk(0), iid(1), PcOp::Const { val: PcConst::Str("f".into()) }, vid(10))
                .inst(blk(0), iid(2), PcOp::Const { val: PcConst::Str("g".into()) }, vid(11))
                .inst(blk(0), iid(3), PcOp::Const { val: PcConst::Bool(true) }, vid(12))
                .term(
                    blk(0),
                    Terminator::CondBranch { cond: vid(12), then: blk(1), r#else: blk(2) },
                )
                .block(blk(1), vec![])
                .term(blk(1), Terminator::Jump { target: blk(3) })
                .block(blk(2), vec![])
                .term(blk(2), Terminator::Jump { target: blk(3) })
                .block(blk(3), vec![])
                .phi(blk(3), 0, vid(1), vec![(0, vid(10)), (1, vid(11))]);
        }
    }
    // The call lives in the block that defines its callee: the entry block for
    // every shape but `Phi`, whose callee is defined at the join.
    let (call_block, call_inst) = match how {
        Indirect::Load => (blk(0), iid(2)),
        Indirect::GetProp => (blk(0), iid(3)),
        Indirect::CallResult => (blk(0), iid(3)),
        Indirect::Param => (blk(0), iid(1)),
        Indirect::Phi => (blk(3), iid(4)),
    };
    b.inst(call_block, call_inst, PcOp::Call { callee: vid(1), args: vec![] }, vid(2))
        .term(call_block, Terminator::Return { value: Some(vid(2)) })
        .build()
}

#[derive(Clone, Copy, Debug)]
enum Indirect {
    Load,
    GetProp,
    CallResult,
    Param,
    Phi,
}

/// A plain object allocation, the T2 subject.
fn obj_image() -> PcssaFunction {
    FnBuilder::new(blk(0))
        .inst(blk(0), iid(0), PcOp::Const { val: PcConst::Int(16) }, vid(1))
        .inst(blk(0), iid(1), PcOp::Alloc { size: vid(1) }, vid(2))
        .term(blk(0), Terminator::Return { value: Some(vid(2)) })
        .build()
}

// ---------------------------------------------------------------------------
// 1. StableBacking — the backing store cannot detach/resize/free between ops
// ---------------------------------------------------------------------------

/// The Float64Array image with an extra instruction inserted before the load.
fn ta_with_extra(extra: PcOp, result: ValueId, inst: InstId) -> PcssaFunction {
    ta_const_index_with(8, 3, extra, result, inst)
}

#[test]
fn stable_backing_established_for_an_untouched_float64array() {
    let f = ta_const_index(8, 3);
    let effects = all_pure(&f);
    let facts = produce(&f, ObjectModel::new(), effects.clone(), BTreeMap::new());
    // Both the buffer and the view are array-like subjects with no
    // invalidator anywhere in the function.
    assert!(has_fact(&facts, &Fact::StableBacking(vid(2))), "buffer");
    assert!(has_fact(&facts, &Fact::StableBacking(vid(3))), "view");
    assert_eq!(count_family(&facts, "StableBacking"), 2);
    replay_all(&Replay::with_effects(&f, effects), &facts, "stable backing");
}

#[test]
fn stable_backing_absent_when_a_call_can_detach_between_the_ops() {
    // F1/C1: a call anywhere in the function can re-enter and detach or
    // resize the backing. The producer must publish nothing, and the forged
    // claim must be *contradicted* by the IR — not merely unwitnessed.
    let f = FnBuilder::new(blk(0))
        .inst(blk(0), iid(0), PcOp::Const { val: PcConst::Int(8) }, vid(1))
        .inst(blk(0), iid(1), PcOp::AllocArray { len: vid(1) }, vid(2))
        .inst(
            blk(0),
            iid(2),
            PcOp::TypedArrayKind { arr: vid(2), kind: "Float64" },
            vid(3),
        )
        .inst(blk(0), iid(3), PcOp::Const { val: PcConst::Int(3) }, vid(4))
        .inst(blk(0), iid(4), PcOp::Const { val: PcConst::Str("detach".into()) }, vid(6))
        .inst(blk(0), iid(5), PcOp::Call { callee: vid(6), args: vec![] }, vid(7))
        .inst(blk(0), iid(6), PcOp::TypedArrayLoad { arr: vid(3), idx: vid(4) }, vid(5))
        .term(blk(0), Terminator::Return { value: Some(vid(5)) })
        .build();
    let effects = all_pure(&f);
    let facts = produce(&f, ObjectModel::new(), effects.clone(), BTreeMap::new());
    assert_eq!(count_family(&facts, "StableBacking"), 0);
    // Everything else the producer can still prove survives replay.
    replay_all(&Replay::with_effects(&f, effects.clone()), &facts, "detach image");
    // The forged claim is actively disproved.
    let r = Replay::with_effects(&f, effects);
    for subject in [vid(2), vid(3)] {
        assert!(
            matches!(
                check_fact(&Fact::StableBacking(subject), &r.ctx()),
                Err(WitnessError::Contradicted { .. })
            ),
            "a forged StableBacking({:?}) must be contradicted by the call",
            subject
        );
    }
}

#[test]
fn stable_backing_absent_when_an_effect_may_invalidate() {
    // Re-entry, suspension and shared memory each withdraw the claim; the
    // forged fact is contradicted either way.
    for flag in [
        Flag::MayReenter,
        Flag::MaySuspend,
        Flag::MaySharedMemory,
    ] {
        let f = ta_const_index(8, 3);
        let effects = all_pure_except(&f, iid(4), flag);
        let facts = produce(&f, ObjectModel::new(), effects.clone(), BTreeMap::new());
        assert_eq!(
            count_family(&facts, "StableBacking"),
            0,
            "{:?} must withdraw StableBacking",
            flag
        );
        let r = Replay::with_effects(&f, effects);
        assert!(
            matches!(
                check_fact(&Fact::StableBacking(vid(2)), &r.ctx()),
                Err(WitnessError::Contradicted { .. })
            ),
            "{:?} must contradict a forged StableBacking",
            flag
        );
    }
}

#[test]
fn stable_backing_absent_without_effect_summaries() {
    // An unknown effect is never treated as a benign one: no summaries, no
    // fact — and the checker fails closed on the same image.
    let f = ta_const_index(8, 3);
    let facts = FactProducer::new(&f, ObjectModel::new()).produce();
    assert_eq!(count_family(&facts, "StableBacking"), 0);
    let r = Replay::new(&f);
    assert!(matches!(
        check_fact(&Fact::StableBacking(vid(2)), &r.ctx()),
        Err(WitnessError::NotWitnessed { .. })
    ));
    // A partially-sealed image fails closed too (one missing summary).
    let mut partial = all_pure(&f);
    partial.remove(&iid(4));
    let facts = produce(&f, ObjectModel::new(), partial.clone(), BTreeMap::new());
    assert_eq!(count_family(&facts, "StableBacking"), 0);
    let r = Replay::with_effects(&f, partial);
    assert!(matches!(
        check_fact(&Fact::StableBacking(vid(2)), &r.ctx()),
        Err(WitnessError::NotWitnessed { .. })
    ));
}

#[test]
fn stable_backing_absent_when_the_subject_is_stored_through() {
    // An element store through the view, and a property store on it, each
    // withdraw the view's claim (the landed checker's region scan).
    for (extra, result, inst) in [
        (
            PcOp::TypedArrayStore { arr: vid(3), idx: vid(4), val: vid(6) },
            vid(7),
            iid(5),
        ),
        (
            PcOp::SetProp { obj: vid(3), key: vid(4), val: vid(6) },
            vid(7),
            iid(5),
        ),
    ] {
        let mut f = ta_with_extra(extra, result, inst);
        // A value for the stored payload.
        f.insts.insert(
            iid(9),
            PcOp::Const { val: PcConst::Float(1.0) },
        );
        f.value_defs
            .insert(vid(6), ValueDefinition::Instruction(iid(9)));
        f.blocks.get_mut(&blk(0)).unwrap().insert(4, iid(9));
        let effects = all_pure(&f);
        let facts = produce(&f, ObjectModel::new(), effects.clone(), BTreeMap::new());
        assert!(
            !has_fact(&facts, &Fact::StableBacking(vid(3))),
            "a store through the view must withdraw its StableBacking"
        );
        let r = Replay::with_effects(&f, effects);
        assert!(matches!(
            check_fact(&Fact::StableBacking(vid(3)), &r.ctx()),
            Err(WitnessError::Contradicted { .. })
        ));
    }
}

#[test]
fn stable_backing_forged_on_a_non_array_subject_is_rejected() {
    // A load result is not array-like: the forged claim is not witnessed.
    let f = FnBuilder::new(blk(0))
        .param(vid(1), 0)
        .inst(blk(0), iid(0), PcOp::Load { addr: vid(1), offset: 0 }, vid(2))
        .term(blk(0), Terminator::Return { value: Some(vid(2)) })
        .build();
    let effects = all_pure(&f);
    let facts = produce(&f, ObjectModel::new(), effects.clone(), BTreeMap::new());
    assert_eq!(count_family(&facts, "StableBacking"), 0);
    let r = Replay::with_effects(&f, effects);
    assert!(matches!(
        check_fact(&Fact::StableBacking(vid(2)), &r.ctx()),
        Err(WitnessError::NotWitnessed { .. })
    ));
    // And a subject the function does not define at all.
    assert!(matches!(
        check_fact(&Fact::StableBacking(vid(99)), &r.ctx()),
        Err(WitnessError::NotWitnessed { .. })
    ));
}

#[test]
fn stable_backing_survives_a_store_to_an_unrelated_array() {
    // Soundness, not just conservatism: a store to a *different* array cannot
    // detach this one's backing, so the claim stands. (The landed checker's
    // region scan rejects only stores whose `arr` is the subject.)
    let f = FnBuilder::new(blk(0))
        .inst(blk(0), iid(0), PcOp::Const { val: PcConst::Int(8) }, vid(1))
        .inst(blk(0), iid(1), PcOp::Const { val: PcConst::Int(4) }, vid(2))
        .inst(blk(0), iid(2), PcOp::AllocArray { len: vid(1) }, vid(3)) // subject
        .inst(blk(0), iid(3), PcOp::AllocArray { len: vid(2) }, vid(4)) // other
        .inst(blk(0), iid(4), PcOp::Const { val: PcConst::Int(0) }, vid(5))
        .inst(blk(0), iid(5), PcOp::Const { val: PcConst::Float(2.0) }, vid(6))
        .inst(blk(0), iid(6), PcOp::StoreElem { arr: vid(4), idx: vid(5), val: vid(6) }, vid(7))
        .term(blk(0), Terminator::Return { value: Some(vid(3)) })
        .build();
    let effects = all_pure(&f);
    let facts = produce(&f, ObjectModel::new(), effects.clone(), BTreeMap::new());
    assert!(has_fact(&facts, &Fact::StableBacking(vid(3))));
    assert!(!has_fact(&facts, &Fact::StableBacking(vid(4))));
    replay_all(&Replay::with_effects(&f, effects), &facts, "unrelated store");
}

// ---------------------------------------------------------------------------
// 2. CallTarget — a direct site whose one callee the closed-world graph proved
// ---------------------------------------------------------------------------

fn target(inst: InstId, func: u32) -> BTreeMap<InstId, FuncId> {
    let mut m = BTreeMap::new();
    m.insert(inst, FuncId(func));
    m
}

#[test]
fn call_target_established_for_a_direct_site_with_a_stable_callee() {
    let f = direct_call_image();
    let effects = all_pure(&f);
    let facts = produce(
        &f,
        ObjectModel::new(),
        effects.clone(),
        target(iid(2), 7),
    );
    assert_eq!(count_family(&facts, "CallTarget"), 1);
    let pf = find_fact(&facts, &Fact::CallTarget(vid(1), FuncId(7)))
        .expect("the direct site's target must be published");
    // The witness names the instruction that defines the callee value.
    assert!(matches!(
        pf.witness,
        FactWitness::DefiningOp { inst } if inst == iid(0)
    ));
    replay_all(&Replay::with_effects(&f, effects), &facts, "call target");
}

#[test]
fn call_target_absent_without_a_supplied_graph() {
    // No call graph: no claim, however stable the callee looks.
    let f = direct_call_image();
    let effects = all_pure(&f);
    let facts = produce(&f, ObjectModel::new(), effects, BTreeMap::new());
    assert_eq!(count_family(&facts, "CallTarget"), 0);
    // And without effect summaries the effect-dependent family is silent
    // even with a graph.
    let facts = FactProducer::new(&f, ObjectModel::new())
        .with_direct_call_targets(target(iid(2), 7))
        .produce();
    assert_eq!(count_family(&facts, "CallTarget"), 0);
}

#[test]
fn call_target_absent_for_every_indirect_callee_shape() {
    // A load, a property read, a call result, a parameter and a φ are each
    // "the callee could be anything": the producer publishes nothing, and the
    // forged claim is not witnessed.
    for how in [
        Indirect::Load,
        Indirect::GetProp,
        Indirect::CallResult,
        Indirect::Param,
        Indirect::Phi,
    ] {
        let f = indirect_call_image(how);
        let effects = all_pure(&f);
        let call_inst = match how {
            Indirect::Load => iid(2),
            Indirect::GetProp => iid(3),
            Indirect::CallResult => iid(3),
            Indirect::Param => iid(1),
            Indirect::Phi => iid(4),
        };
        let facts = produce(
            &f,
            ObjectModel::new(),
            effects.clone(),
            target(call_inst, 7),
        );
        assert!(
            !has_fact(&facts, &Fact::CallTarget(vid(1), FuncId(7))),
            "{:?}: an indirect callee must not get a CallTarget",
            how
        );
        let r = Replay::with_effects(&f, effects);
        assert!(
            matches!(
                check_fact(&Fact::CallTarget(vid(1), FuncId(7)), &r.ctx()),
                Err(WitnessError::NotWitnessed { .. })
            ),
            "{:?}: a forged CallTarget must fail closed",
            how
        );
        // Everything the producer *did* publish still replays.
        replay_all(&r, &facts, "indirect callee image");
    }
}

#[test]
fn call_target_absent_when_the_supplied_site_is_not_a_call() {
    // F3: the graph names an instruction that is not a call, or a call whose
    // callee is a different value. Both are re-grounded against the IR and
    // dropped.
    let f = direct_call_image();
    let effects = all_pure(&f);
    // iid(0) is the callee constant, not a call.
    let facts = produce(
        &f,
        ObjectModel::new(),
        effects.clone(),
        target(iid(0), 7),
    );
    assert_eq!(count_family(&facts, "CallTarget"), 0);
    // iid(2) is the call but names callee vid(1); a graph entry for a
    // different FuncId is still honoured (the graph is the authority on the
    // target), but a graph entry for a *different site* is not.
    let two = two_call_sites_image();
    let effects2 = all_pure(&two);
    let facts = produce(
        &two,
        ObjectModel::new(),
        effects2.clone(),
        target(iid(3), 9),
    );
    assert_eq!(count_family(&facts, "CallTarget"), 1);
    assert!(has_fact(&facts, &Fact::CallTarget(vid(2), FuncId(9))));
    assert!(!has_fact(&facts, &Fact::CallTarget(vid(1), FuncId(9))));
    replay_all(&Replay::with_effects(&two, effects2), &facts, "two sites");
}

#[test]
fn call_target_absent_when_a_callback_return_can_consume_a_stale_target() {
    // F1/C1: any instruction that may call user code, re-enter or suspend
    // before the site withdraws the claim — and actively contradicts it.
    for flag in [Flag::MayCallUserCode, Flag::MayReenter, Flag::MaySuspend] {
        let f = direct_call_image();
        let effects = all_pure_except(&f, iid(0), flag);
        let facts = produce(
            &f,
            ObjectModel::new(),
            effects.clone(),
            target(iid(2), 7),
        );
        assert_eq!(
            count_family(&facts, "CallTarget"),
            0,
            "{:?} must withdraw CallTarget",
            flag
        );
        let r = Replay::with_effects(&f, effects);
        assert!(
            matches!(
                check_fact(&Fact::CallTarget(vid(1), FuncId(7)), &r.ctx()),
                Err(WitnessError::Contradicted { .. })
            ),
            "{:?} must contradict a forged CallTarget",
            flag
        );
    }
    // A host call does not re-enter, so it leaves the claim standing — the
    // landed checker's exact predicate, mirrored by the producer.
    let f = direct_call_image();
    let effects = all_pure_except(&f, iid(0), Flag::MayCallHost);
    let facts = produce(
        &f,
        ObjectModel::new(),
        effects.clone(),
        target(iid(2), 7),
    );
    assert_eq!(count_family(&facts, "CallTarget"), 1);
    replay_all(&Replay::with_effects(&f, effects), &facts, "host call");
}

#[test]
fn call_target_absent_without_effect_summaries() {
    let f = direct_call_image();
    let facts = FactProducer::new(&f, ObjectModel::new())
        .with_direct_call_targets(target(iid(2), 7))
        .produce();
    assert_eq!(count_family(&facts, "CallTarget"), 0);
    let r = Replay::new(&f);
    assert!(matches!(
        check_fact(&Fact::CallTarget(vid(1), FuncId(7)), &r.ctx()),
        Err(WitnessError::NotWitnessed { .. })
    ));
    // One missing summary out of three fails closed too.
    let mut partial = all_pure(&f);
    partial.remove(&iid(1));
    let facts = produce(
        &f,
        ObjectModel::new(),
        partial.clone(),
        target(iid(2), 7),
    );
    assert_eq!(count_family(&facts, "CallTarget"), 0);
    let r = Replay::with_effects(&f, partial);
    assert!(matches!(
        check_fact(&Fact::CallTarget(vid(1), FuncId(7)), &r.ctx()),
        Err(WitnessError::NotWitnessed { .. })
    ));
}

#[test]
fn call_target_forged_on_an_undefined_subject_is_rejected() {
    let f = direct_call_image();
    let effects = all_pure(&f);
    let r = Replay::with_effects(&f, effects);
    assert!(matches!(
        check_fact(&Fact::CallTarget(vid(99), FuncId(7)), &r.ctx()),
        Err(WitnessError::NotWitnessed { .. })
    ));
    // A parameter-defined callee has no defining instruction: not witnessed.
    let f = indirect_call_image(Indirect::Param);
    let effects = all_pure(&f);
    let r = Replay::with_effects(&f, effects);
    assert!(matches!(
        check_fact(&Fact::CallTarget(vid(1), FuncId(7)), &r.ctx()),
        Err(WitnessError::NotWitnessed { .. })
    ));
}

// ---------------------------------------------------------------------------
// 3. Typed-array InBounds — the index interval inside a *proven* length
// ---------------------------------------------------------------------------

#[test]
fn typed_array_in_bounds_established_for_a_constant_index() {
    let f = ta_const_index(8, 3);
    let effects = all_pure(&f);
    let facts = produce(&f, ObjectModel::new(), effects.clone(), BTreeMap::new());
    // The value pass's vacuous [c, c+1) and the length-established [0, len).
    assert!(has_fact(&facts, &Fact::InBounds(vid(4), 3, 4)));
    assert!(has_fact(&facts, &Fact::InBounds(vid(4), 0, 8)));
    replay_all(&Replay::with_effects(&f, effects), &facts, "const index");
}

#[test]
fn typed_array_in_bounds_absent_past_the_length() {
    // idx > len is out of bounds: no length-established claim, and the forged
    // one is contradicted by the constant.
    for idx in [9i64, 100] {
        let f = ta_const_index(8, idx);
        let effects = all_pure(&f);
        let facts = produce(&f, ObjectModel::new(), effects.clone(), BTreeMap::new());
        assert_eq!(
            in_bounds_on(&facts, vid(4)),
            vec![(idx as u64, idx as u64 + 1)],
            "index {} is not inside [0, 8): only the vacuous [c, c+1) may stand",
            idx
        );
        let r = Replay::with_effects(&f, effects);
        assert!(matches!(
            check_fact(&Fact::InBounds(vid(4), 0, 8), &r.ctx()),
            Err(WitnessError::Contradicted { .. })
        ));
    }
}

#[test]
fn typed_array_in_bounds_absent_at_exactly_the_length() {
    // idx == len is out of bounds for a length-`len` view, and the producer
    // refuses to publish it: the emitter's test is `index >= length`, so the
    // strict interval is [0, len). Only the vacuous [c, c+1) survives.
    //
    // The landed witness checker reads the payload `hi` as *half-open*
    // (`in_bounds.rs` contradicts `InBounds(8, 0, 8)` for the constant 8), so
    // the forged claim is refuted by the witness itself. That is finding F3
    // in miniature — a witness is not a licence — and here the checker
    // refuses the forgery on its own instead of relying on the producer's
    // strictness to keep the out-of-bounds claim out of the fact set.
    let f = ta_const_index(8, 8);
    let effects = all_pure(&f);
    let facts = produce(&f, ObjectModel::new(), effects.clone(), BTreeMap::new());
    assert_eq!(in_bounds_on(&facts, vid(4)), vec![(8, 9)]);
    let r = Replay::with_effects(&f, effects);
    assert!(
        matches!(
            check_fact(&Fact::InBounds(vid(4), 0, 8), &r.ctx()),
            Err(WitnessError::Contradicted { .. })
        ),
        "the checker's half-open reading must refute the forged claim"
    );
    // The producer's own output is nevertheless strictly half-open.
    for (lo, hi) in in_bounds_on(&facts, vid(4)) {
        assert!(lo < hi, "an InBounds payload must be a non-empty interval");
    }
}

#[test]
fn typed_array_in_bounds_absent_for_a_negative_index() {
    // The emitter traps on the unsigned compare, so a negative index is never
    // provably in bounds — not even inside a length-established interval.
    let f = ta_const_index(8, -1);
    let effects = all_pure(&f);
    let facts = produce(&f, ObjectModel::new(), effects.clone(), BTreeMap::new());
    assert!(!has_fact(&facts, &Fact::InBounds(vid(4), 0, 8)));
    // The value pass publishes nothing for a negative constant either.
    assert!(!has_fact(&facts, &Fact::InBounds(vid(4), 0, 1)));
    let r = Replay::with_effects(&f, effects);
    assert!(matches!(
        check_fact(&Fact::InBounds(vid(4), 0, 8), &r.ctx()),
        Err(WitnessError::Contradicted { .. })
    ));
}

#[test]
fn typed_array_in_bounds_absent_when_the_length_is_not_proven() {
    // A parameter length: the IR establishes no extent, so no
    // length-established claim. The value pass's vacuous [c, c+1) for the
    // constant index is sound and still stands — the length is never invented.
    let f = ta_unproven_length();
    let effects = all_pure(&f);
    let facts = produce(&f, ObjectModel::new(), effects.clone(), BTreeMap::new());
    assert_eq!(in_bounds_on(&facts, vid(4)), vec![(0, 1)]);
    let r = Replay::with_effects(&f, effects);
    // The witness checker re-derives only the constant-vs-interval relation;
    // it has no knowledge of the buffer's length, so it cannot refute a
    // forged length claim. Establishing the length is the producer's job,
    // and here it refuses — the length is never invented.
    assert!(check_fact(&Fact::InBounds(vid(4), 0, 8), &r.ctx()).is_ok());
    // A φ of buffers whose lengths disagree establishes nothing either.
    let f = ta_phi_buffers_disagree();
    let effects = all_pure(&f);
    let facts = produce(&f, ObjectModel::new(), effects.clone(), BTreeMap::new());
    assert_eq!(in_bounds_on(&facts, vid(8)), vec![(0, 1)]);
    replay_all(&Replay::with_effects(&f, effects), &facts, "φ disagree");
}

#[test]
fn typed_array_in_bounds_established_through_an_agreeing_phi() {
    // Both φ operands name the same buffer, so the length is established even
    // though the buffer arrives through a join.
    let f = ta_phi_buffers_agree();
    let effects = all_pure(&f);
    let facts = produce(&f, ObjectModel::new(), effects.clone(), BTreeMap::new());
    assert!(has_fact(&facts, &Fact::InBounds(vid(6), 0, 4)));
    replay_all(&Replay::with_effects(&f, effects), &facts, "φ agree");
}

#[test]
fn typed_array_in_bounds_established_for_an_induction_variable() {
    // `for (i = 0; i < 8; i++) view[i]` over a length-8 buffer: the loop's
    // full interval [0, 8) fits the proven length, so the claim stands and
    // replays through the independent loop re-analysis.
    let f = ta_loop(8, 8);
    let effects = all_pure(&f);
    let facts = produce(&f, ObjectModel::new(), effects.clone(), BTreeMap::new());
    assert!(has_fact(&facts, &Fact::InBounds(vid(7), 0, 8)));
    // The loop pass also publishes the exact-integer and range claims.
    assert!(has_fact(&facts, &Fact::ExactInteger(vid(7))));
    assert!(has_fact(&facts, &Fact::IntRange(vid(7), 0, 7)));
    replay_all(&Replay::with_effects(&f, effects), &facts, "iv in bounds");
}

#[test]
fn typed_array_in_bounds_never_clipped_to_the_length() {
    // The loop can reach the length: the interval [0, 12) does not fit a
    // length-8 buffer, so the typed-array pass publishes nothing rather than
    // a clipped [0, 8) claim it could not replay. The sound loop-interval
    // claim [0, 12) is still published (by the loop pass) and replays.
    let f = ta_loop(8, 12);
    let effects = all_pure(&f);
    let facts = produce(&f, ObjectModel::new(), effects.clone(), BTreeMap::new());
    assert!(has_fact(&facts, &Fact::InBounds(vid(7), 0, 12)));
    assert!(
        !has_fact(&facts, &Fact::InBounds(vid(7), 0, 8)),
        "a length-clipped payload is unpublishable"
    );
    replay_all(&Replay::with_effects(&f, effects), &facts, "unclipped");
}

#[test]
fn typed_array_in_bounds_absent_for_a_loop_that_starts_out_of_bounds() {
    // A loop whose interval dips below zero: the emitter traps on the
    // unsigned compare, so no bounds claim at all.
    let f = FnBuilder::new(blk(0))
        .inst(blk(0), iid(0), PcOp::Const { val: PcConst::Int(-2) }, vid(1))
        .inst(blk(0), iid(1), PcOp::Const { val: PcConst::Int(8) }, vid(2))
        .inst(blk(0), iid(2), PcOp::Const { val: PcConst::Int(1) }, vid(3))
        .inst(blk(0), iid(3), PcOp::Const { val: PcConst::Int(8) }, vid(4))
        .inst(blk(0), iid(4), PcOp::AllocArray { len: vid(4) }, vid(5))
        .inst(
            blk(0),
            iid(5),
            PcOp::TypedArrayKind { arr: vid(5), kind: "Float64" },
            vid(6),
        )
        .term(blk(0), Terminator::Jump { target: blk(1) })
        .block(blk(1), vec![])
        .phi(blk(1), 0, vid(7), vec![(0, vid(1)), (1, vid(8))])
        .inst(blk(1), iid(6), PcOp::Lt { a: vid(7), b: vid(2) }, vid(9))
        .term(
            blk(1),
            Terminator::CondBranch { cond: vid(9), then: blk(2), r#else: blk(3) },
        )
        .block(blk(2), vec![])
        .inst(blk(2), iid(7), PcOp::TypedArrayLoad { arr: vid(6), idx: vid(7) }, vid(10))
        .inst(blk(2), iid(8), PcOp::Add { a: vid(7), b: vid(3) }, vid(8))
        .term(blk(2), Terminator::Jump { target: blk(1) })
        .block(blk(3), vec![])
        .term(blk(3), Terminator::Return { value: Some(vid(10)) })
        .build();
    let effects = all_pure(&f);
    let facts = produce(&f, ObjectModel::new(), effects.clone(), BTreeMap::new());
    // The range claim is published (it is sound), but no bounds claim.
    assert!(has_fact(&facts, &Fact::IntRange(vid(7), -2, 7)));
    assert!(!has_fact(&facts, &Fact::InBounds(vid(7), 0, 8)));
    assert!(!has_fact(&facts, &Fact::InBounds(vid(7), 0, 9)));
    replay_all(&Replay::with_effects(&f, effects), &facts, "negative iv");
}

#[test]
fn typed_array_in_bounds_absent_when_the_view_is_not_over_a_proven_buffer() {
    // A load result viewed as a typed array: no allocation, no length.
    let f = FnBuilder::new(blk(0))
        .param(vid(1), 0)
        .inst(blk(0), iid(0), PcOp::Load { addr: vid(1), offset: 0 }, vid(2))
        .inst(
            blk(0),
            iid(1),
            PcOp::TypedArrayKind { arr: vid(2), kind: "Float64" },
            vid(3),
        )
        .inst(blk(0), iid(2), PcOp::Const { val: PcConst::Int(0) }, vid(4))
        .inst(blk(0), iid(3), PcOp::TypedArrayLoad { arr: vid(3), idx: vid(4) }, vid(5))
        .term(blk(0), Terminator::Return { value: Some(vid(5)) })
        .build();
    let effects = all_pure(&f);
    let facts = produce(&f, ObjectModel::new(), effects.clone(), BTreeMap::new());
    // Only the vacuous [0, 1) for the constant index: a load result is not a
    // buffer the IR allocated, so no length is established.
    assert_eq!(in_bounds_on(&facts, vid(4)), vec![(0, 1)]);
    // The view's `StableBacking` does stand — the region between the
    // `TypedArrayKind` and the load holds no invalidator, and the landed
    // checker accepts any `TypedArrayKind` subject. But a stable backing
    // with no established length licenses nothing: finding F3 in miniature,
    // a valid fact is not a valid rewrite.
    assert_eq!(count_family(&facts, "StableBacking"), 1);
    replay_all(&Replay::with_effects(&f, effects), &facts, "unbacked view");
}

// ---------------------------------------------------------------------------
// 4. PrototypeFact chains — the GuardPrototypeIntact invalidation trigger
// ---------------------------------------------------------------------------

/// An ordinary object with a registered single-hop prototype chain.
fn obj_with_chain(chain: Vec<ShapeId>) -> (PcssaFunction, ObjectModel) {
    let f = obj_image();
    let model = ObjectModel::new().with_proto_chain(vid(2), chain);
    (f, model)
}

#[test]
fn prototype_fact_published_for_the_registered_chain() {
    let (f, model) = obj_with_chain(vec![ShapeId(1)]);
    let facts = produce(&f, model, HashMap::new(), BTreeMap::new());
    let pf = find_fact(&facts, &Fact::PrototypeFact(vid(2), vec![ShapeId(1)]))
        .expect("the registered chain must be published");
    // The witness names the allocation that makes the subject an object.
    assert!(matches!(
        pf.witness,
        FactWitness::DefiningOp { inst } if inst == iid(1)
    ));
    replay_all(&Replay::new(&f), &facts, "proto chain");
}

#[test]
fn prototype_fact_absent_without_a_registered_chain() {
    // No registry entry: no claim (the chain is never invented).
    let f = obj_image();
    let facts = produce(&f, ObjectModel::new(), HashMap::new(), BTreeMap::new());
    assert_eq!(count_family(&facts, "PrototypeFact"), 0);
    // An empty registered chain is malformed (every object has a root), so it
    // is dropped rather than published.
    let (f, model) = obj_with_chain(vec![]);
    let facts = produce(&f, model, HashMap::new(), BTreeMap::new());
    assert_eq!(count_family(&facts, "PrototypeFact"), 0);
    // And the forged empty-chain claim is malformed, not merely unwitnessed.
    let r = Replay::new(&f);
    assert!(matches!(
        check_fact(&Fact::PrototypeFact(vid(2), vec![]), &r.ctx()),
        Err(WitnessError::Malformed { .. })
    ));
}

#[test]
fn prototype_chain_is_extended_to_full_depth() {
    // The registry knows the chain continues past the first hop: the
    // published fact names every hop, and its hash — the value a
    // `GuardPrototypeIntact` compares at runtime — is the hash of the *full*
    // chain, not the stale single-hop one.
    let f = obj_image();
    let model = ObjectModel::new()
        .with_proto_chain(vid(2), vec![ShapeId(1)])
        .with_shape_proto_chain(ShapeId(1), vec![ShapeId(2), ShapeId(3)]);
    let facts = produce(&f, model, HashMap::new(), BTreeMap::new());
    let want = vec![ShapeId(1), ShapeId(2), ShapeId(3)];
    let pf = find_fact(&facts, &Fact::PrototypeFact(vid(2), want.clone()))
        .expect("the chain must be published at full depth");
    assert!(matches!(
        pf.witness,
        FactWitness::DefiningOp { inst } if inst == iid(1)
    ));
    assert_eq!(proto_chain_hash(&want), proto_chain_hash(&want));
    assert_ne!(
        proto_chain_hash(&want),
        proto_chain_hash(&[ShapeId(1)]),
        "the extended chain must hash differently from the stale single hop"
    );
    replay_all(&Replay::new(&f), &facts, "extended chain");
}

#[test]
fn prototype_chain_walk_is_cycle_safe() {
    // A registry cycle must not loop forever and must not repeat a shape.
    let f = obj_image();
    let model = ObjectModel::new()
        .with_proto_chain(vid(2), vec![ShapeId(1)])
        .with_shape_proto_chain(ShapeId(1), vec![ShapeId(2)])
        .with_shape_proto_chain(ShapeId(2), vec![ShapeId(1)]);
    let facts = produce(&f, model, HashMap::new(), BTreeMap::new());
    let want = vec![ShapeId(1), ShapeId(2)];
    assert!(has_fact(&facts, &Fact::PrototypeFact(vid(2), want.clone())));
    assert_ne!(proto_chain_hash(&want), proto_chain_hash(&[ShapeId(1)]));
    replay_all(&Replay::new(&f), &facts, "cyclic registry");
}

#[test]
fn prototype_chain_is_capped_at_max_hops() {
    // A 40-deep registry chain is published to the cap and no further: the
    // walk terminates and the payload stays replayable.
    let f = obj_image();
    let mut model = ObjectModel::new().with_proto_chain(vid(2), vec![ShapeId(0)]);
    for i in 0..40u16 {
        model = model.with_shape_proto_chain(ShapeId(i), vec![ShapeId(i + 1)]);
    }
    let facts = produce(&f, model, HashMap::new(), BTreeMap::new());
    let pf = facts
        .iter()
        .find(|pf| matches!(&pf.fact, Fact::PrototypeFact(_, _)))
        .expect("a capped chain is still published");
    let Fact::PrototypeFact(_, chain) = &pf.fact else {
        unreachable!()
    };
    assert_eq!(chain.len(), 32, "the walk is capped at MAX_PROTO_HOPS");
    assert_eq!(chain[0], ShapeId(0));
    assert_eq!(chain[31], ShapeId(31));
    replay_all(&Replay::new(&f), &facts, "capped chain");
}

#[test]
fn prototype_fact_forged_on_a_scalar_is_contradicted() {
    // An integer constant is provably not an object: the forged claim is
    // actively disproved, not merely unwitnessed.
    let f = FnBuilder::new(blk(0))
        .inst(blk(0), iid(0), PcOp::Const { val: PcConst::Int(7) }, vid(1))
        .term(blk(0), Terminator::Return { value: Some(vid(1)) })
        .build();
    let facts = produce(&f, ObjectModel::new(), HashMap::new(), BTreeMap::new());
    assert_eq!(count_family(&facts, "PrototypeFact"), 0);
    let r = Replay::new(&f);
    assert!(matches!(
        check_fact(&Fact::PrototypeFact(vid(1), vec![ShapeId(1)]), &r.ctx()),
        Err(WitnessError::Contradicted { .. })
    ));
    // A load result may not be an object: fail closed.
    let f = FnBuilder::new(blk(0))
        .param(vid(1), 0)
        .inst(blk(0), iid(0), PcOp::Load { addr: vid(1), offset: 0 }, vid(2))
        .term(blk(0), Terminator::Return { value: Some(vid(2)) })
        .build();
    let facts = produce(&f, ObjectModel::new(), HashMap::new(), BTreeMap::new());
    assert_eq!(count_family(&facts, "PrototypeFact"), 0);
    let r = Replay::new(&f);
    assert!(matches!(
        check_fact(&Fact::PrototypeFact(vid(2), vec![ShapeId(1)]), &r.ctx()),
        Err(WitnessError::NotWitnessed { .. })
    ));
}

#[test]
fn own_data_property_drops_a_dynamic_key() {
    // A dynamic key cannot pin a stable descriptor, so the producer drops it
    // rather than publishing a claim the landed checker calls malformed.
    let f = obj_image();
    let model = ObjectModel::new()
        .with_shape(vid(2), ShapeId(5))
        .with_own_props(
            vid(2),
            vec![PropertyKey::Static(3), PropertyKey::Dynamic],
        );
    let facts = produce(&f, model, HashMap::new(), BTreeMap::new());
    assert!(has_fact(&facts, &Fact::ShapeFact(vid(2), ShapeId(5))));
    assert!(has_fact(
        &facts,
        &Fact::OwnDataProperty(vid(2), PropertyKey::Static(3))
    ));
    assert_eq!(count_family(&facts, "OwnDataProperty"), 1);
    replay_all(&Replay::new(&f), &facts, "own props");
}

// ---------------------------------------------------------------------------
// 5. Realm-stable shape identity (F6/C3) — the content-derived half of a
//    shape fact, re-derived from the model alone
// ---------------------------------------------------------------------------

/// An ordinary object with a registered shape *and* registered shape content,
/// so a realm-stable identity can be derived for it.
fn obj_with_shape_content(shape: ShapeId, content: ShapeContent) -> (PcssaFunction, ObjectModel) {
    let f = obj_image();
    let model = ObjectModel::new()
        .with_shape(vid(2), shape)
        .with_shape_content(shape, content);
    (f, model)
}

/// Two ordinary objects in one image, so two values can carry two shapes.
fn two_obj_image() -> PcssaFunction {
    FnBuilder::new(blk(0))
        .inst(blk(0), iid(0), PcOp::Const { val: PcConst::Int(16) }, vid(1))
        .inst(blk(0), iid(1), PcOp::Alloc { size: vid(1) }, vid(2))
        .inst(blk(0), iid(2), PcOp::Alloc { size: vid(1) }, vid(3))
        .term(blk(0), Terminator::Return { value: Some(vid(2)) })
        .build()
}

/// A two-field shape: `{x: f64, y: object}`.
fn two_field_content() -> ShapeContent {
    ShapeContent {
        field_names: vec!["x".to_string(), "y".to_string()],
        field_types: vec![Type::F64, Type::GenericObject],
        proto: None,
    }
}

/// Re-derive a produced fact's realm-stable identity from the model alone and
/// compare it with the identity published beside the fact.
///
/// This is the independent half of the identity claim: the published digest is
/// treated as a *claim*, and the evidence is the model the checker can see
/// (F3). A mismatch is a rejection, not a warning.
fn replay_identity(
    model: &ObjectModel,
    pf: &ProducedFact,
    ids: &RealmStableIdentities,
) -> Result<(), String> {
    let v = subject(&pf.fact).ok_or_else(|| format!("{:?} has no value subject", pf.fact))?;
    match ids.for_fact(&pf.fact) {
        Some(RealmStableIdentity::Shape(si)) => {
            let rederived = rederive_shape_identity(model, v, si.local).ok_or_else(|| {
                format!("shape {:?} of {:?} has no derivable identity", si.local, v)
            })?;
            if rederived != si.content {
                return Err(format!(
                    "shape identity mismatch for {:?}: published {}, re-derived {}",
                    v, si.content, rederived
                ));
            }
        }
        Some(RealmStableIdentity::ProtoChain(pi)) => {
            let rederived = rederive_proto_chain_identity(model, v, &pi.local).ok_or_else(|| {
                format!("chain {:?} of {:?} has no derivable identity", pi.local, v)
            })?;
            if rederived != pi.content {
                return Err(format!(
                    "chain identity mismatch for {:?}: published {}, re-derived {}",
                    v, pi.content, rederived
                ));
            }
        }
        None => {
            return Err(format!(
                "no realm-stable identity published beside {:?}",
                pf.fact
            ))
        }
    }
    Ok(())
}

/// Re-derive every shape / prototype fact's identity, and check the identity
/// table carries nothing the facts do not.
fn replay_all_identities(
    model: &ObjectModel,
    facts: &[ProducedFact],
    ids: &RealmStableIdentities,
    what: &str,
) {
    let mut covered = 0usize;
    for pf in facts {
        if matches!(&pf.fact, Fact::ShapeFact(..) | Fact::PrototypeFact(..)) {
            replay_identity(model, pf, ids)
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            covered += 1;
        }
    }
    assert_eq!(
        covered,
        ids.shapes.len() + ids.proto_chains.len(),
        "{what}: the identity table must cover exactly the shape/prototype facts"
    );
}

#[test]
fn shape_fact_publishes_a_realm_stable_identity_beside_the_local_id() {
    let (f, model) = obj_with_shape_content(ShapeId(7), two_field_content());
    let (facts, ids) = produce_identities(&f, &model);
    let pf = find_fact(&facts, &Fact::ShapeFact(vid(2), ShapeId(7)))
        .expect("the registered shape must be published");
    // The witness is unchanged: it still names the allocation.
    assert!(matches!(
        pf.witness,
        FactWitness::DefiningOp { inst } if inst == iid(1)
    ));
    // Beside it, the realm-stable identity.
    let Some(RealmStableIdentity::Shape(si)) = ids.for_fact(&pf.fact) else {
        panic!("a shape fact with registered content must publish an identity");
    };
    assert_eq!(si.local, ShapeId(7), "the local id is kept for in-process use");
    assert!(!si.content.is_zero(), "the identity is a real digest");
    // And it re-derives from the model alone.
    assert_eq!(
        rederive_shape_identity(&model, vid(2), ShapeId(7)),
        Some(si.content)
    );
    replay_all(&Replay::new(&f), &facts, "shape identity");
    replay_all_identities(&model, &facts, &ids, "shape identity");
}

#[test]
fn identical_content_under_different_local_ids_has_identically() {
    // The same shape content, registered under two different process-local
    // ids on two different values. A `ShapeId` is a registry index, so the two
    // processes that built these models could hand out any numbers at all —
    // the realm-stable identity must not move.
    let f = two_obj_image();
    let model = ObjectModel::new()
        .with_shape(vid(2), ShapeId(7))
        .with_shape(vid(3), ShapeId(0x0BAD))
        .with_shape_content(ShapeId(7), two_field_content())
        .with_shape_content(ShapeId(0x0BAD), two_field_content());
    let (facts, ids) = produce_identities(&f, &model);
    let a = find_fact(&facts, &Fact::ShapeFact(vid(2), ShapeId(7))).expect("shape 7");
    let b = find_fact(&facts, &Fact::ShapeFact(vid(3), ShapeId(0x0BAD))).expect("shape 0x0BAD");
    let (Some(RealmStableIdentity::Shape(sa)), Some(RealmStableIdentity::Shape(sb))) =
        (ids.for_fact(&a.fact), ids.for_fact(&b.fact))
    else {
        panic!("both shapes must publish identities");
    };
    assert_eq!(sa.content, sb.content, "same content, same digest");
    assert_ne!(sa.local, sb.local, "different local ids");
    replay_all_identities(&model, &facts, &ids, "two realms");
}

#[test]
fn the_serialized_identity_carries_no_process_local_id() {
    // F6: a serialized fact must not encode a process-local identity. The
    // canonical bytes are invariant under the local numbering — which is only
    // possible if no `ShapeId` and no `ValueId` enters them.
    //
    // Run A: local id 7 on value 2. Run B: local id 0x0BAD on value 3. Same
    // content, different local numbering, different value numbering.
    let fa = obj_image();
    let ma = ObjectModel::new()
        .with_shape(vid(2), ShapeId(7))
        .with_shape_content(ShapeId(7), two_field_content());
    let fb = two_obj_image();
    let mb = ObjectModel::new()
        .with_shape(vid(3), ShapeId(0x0BAD))
        .with_shape_content(ShapeId(0x0BAD), two_field_content());
    let (_, ida) = produce_identities(&fa, &ma);
    let (_, idb) = produce_identities(&fb, &mb);
    assert_eq!(ida.canonical_bytes(), idb.canonical_bytes());
    assert_eq!(ida.digest(), idb.digest());

    // Structural proof that only digests enter: each published identity adds
    // exactly one 32-byte blake3 digest and nothing else. A `ShapeId` (2 bytes)
    // or a `ValueId` (4 bytes) would have to show up as extra bytes.
    let empty = RealmStableIdentities::default().canonical_bytes().len();
    assert_eq!(
        ida.canonical_bytes().len() - empty,
        32,
        "one shape identity must serialize to exactly one digest"
    );
    let f = two_obj_image();
    let model = ObjectModel::new()
        .with_shape(vid(2), ShapeId(7))
        .with_shape(vid(3), ShapeId(0x0BAD))
        .with_shape_content(ShapeId(7), two_field_content())
        .with_shape_content(ShapeId(0x0BAD), two_field_content());
    let (_, two) = produce_identities(&f, &model);
    assert_eq!(two.canonical_bytes().len() - empty, 64);
    // Both identities are the same digest (same content), and the serialization
    // is sorted by digest — so swapping which value carries which local id
    // leaves the bytes untouched. That is only possible if no `ShapeId` and no
    // `ValueId` enters them.
    let swapped = ObjectModel::new()
        .with_shape(vid(2), ShapeId(0x0BAD))
        .with_shape(vid(3), ShapeId(7))
        .with_shape_content(ShapeId(7), two_field_content())
        .with_shape_content(ShapeId(0x0BAD), two_field_content());
    let (_, swapped_ids) = produce_identities(&f, &swapped);
    assert_eq!(two.canonical_bytes(), swapped_ids.canonical_bytes());
    assert_eq!(two.digest(), swapped_ids.digest());
}

#[test]
fn different_content_has_differently() {
    let base = two_field_content();
    // A prototype shape whose content is registered, so a "different
    // prototype" case is about the *link* rather than about unknown content.
    let proto_content = ShapeContent {
        field_names: vec!["p".to_string()],
        field_types: vec![Type::F64],
        proto: None,
    };
    let cases: Vec<(&str, ShapeContent)> = vec![
        (
            "a different field name",
            ShapeContent { field_names: vec!["x".into(), "z".into()], ..base.clone() },
        ),
        (
            "a different field type",
            ShapeContent {
                field_types: vec![Type::F64, Type::I64 { range: None }],
                ..base.clone()
            },
        ),
        (
            "a different arity",
            ShapeContent {
                field_names: vec!["x".into()],
                field_types: vec![Type::F64],
                proto: None,
            },
        ),
        (
            "a different prototype",
            ShapeContent { proto: Some(ShapeId(1)), ..base.clone() },
        ),
    ];
    let model = ObjectModel::new()
        .with_shape_content(ShapeId(7), base)
        .with_shape_content(ShapeId(1), proto_content);
    let want = model.shape_content_hash(ShapeId(7)).expect("content registered");
    for (what, content) in cases {
        let m = model.clone().with_shape_content(ShapeId(7), content);
        let got = m.shape_content_hash(ShapeId(7)).expect("content registered");
        assert_ne!(got, want, "{what} must change the realm-stable identity");
    }
    // The name vectors and the type vectors are hashed independently, so a
    // descriptor whose two vectors disagree in length still hashes
    // unambiguously rather than silently dropping a field.
    let ragged = model.clone().with_shape_content(
        ShapeId(7),
        ShapeContent {
            field_names: vec!["x".into(), "y".into()],
            field_types: vec![Type::F64],
            proto: None,
        },
    );
    assert_ne!(
        ragged.shape_content_hash(ShapeId(7)),
        Some(want),
        "a ragged descriptor is a different shape"
    );
    // A prototype whose own content is unknown fails closed: the chain's
    // identity is never derived from a description the model was not given.
    let unknown_proto = ObjectModel::new().with_shape_content(
        ShapeId(7),
        ShapeContent { proto: Some(ShapeId(1)), ..two_field_content() },
    );
    assert_eq!(unknown_proto.shape_content_hash(ShapeId(7)), None);
    // And a shape with no registered content at all has no identity.
    assert_eq!(ObjectModel::new().shape_content_hash(ShapeId(7)), None);
}

#[test]
fn a_shape_with_no_registered_content_keeps_its_fact_and_gains_no_identity() {
    // Fail closed in both directions: the fact is still published (the shape
    // registry knows the shape), but no realm-stable identity is invented for
    // a description the model was never given.
    let f = obj_image();
    let model = ObjectModel::new().with_shape(vid(2), ShapeId(7));
    let (facts, ids) = produce_identities(&f, &model);
    assert!(has_fact(&facts, &Fact::ShapeFact(vid(2), ShapeId(7))));
    assert!(ids.is_empty(), "no content, no identity");
    assert_eq!(rederive_shape_identity(&model, vid(2), ShapeId(7)), None);
    // A chain whose shapes have no content likewise gains no identity.
    let model = ObjectModel::new()
        .with_shape(vid(2), ShapeId(1))
        .with_proto_chain(vid(2), vec![ShapeId(1)]);
    let (facts, ids) = produce_identities(&f, &model);
    assert!(has_fact(&facts, &Fact::PrototypeFact(vid(2), vec![ShapeId(1)])));
    assert!(ids.proto_chains.is_empty(), "no content, no chain identity");
    assert_eq!(
        rederive_proto_chain_identity(&model, vid(2), &[ShapeId(1)]),
        None
    );
}

#[test]
fn a_forged_shape_identity_is_rejected_by_the_witness_checker() {
    // Value 2 carries shape 7 = {x: f64, y: object}; value 3 carries shape 8 =
    // {x: f64, z: object}. Different content, so different realm-stable
    // identity.
    let f = two_obj_image();
    let model = ObjectModel::new()
        .with_shape(vid(2), ShapeId(7))
        .with_shape(vid(3), ShapeId(8))
        .with_shape_content(
            ShapeId(7),
            ShapeContent {
                field_names: vec!["x".into(), "y".into()],
                field_types: vec![Type::F64, Type::GenericObject],
                proto: None,
            },
        )
        .with_shape_content(
            ShapeId(8),
            ShapeContent {
                field_names: vec!["x".into(), "z".into()],
                field_types: vec![Type::F64, Type::GenericObject],
                proto: None,
            },
        );
    let (facts, ids) = produce_identities(&f, &model);
    let Some(RealmStableIdentity::Shape(honest)) =
        ids.for_fact(&Fact::ShapeFact(vid(2), ShapeId(7)))
    else {
        panic!("shape 7 must publish an identity");
    };
    // The forgery: value 3's fact carrying value 2's digest. The checker
    // re-derives from the model, so the claim collapses.
    let forged = honest.content;
    let rederived = rederive_shape_identity(&model, vid(3), ShapeId(8))
        .expect("shape 8 has registered content");
    assert_ne!(
        forged, rederived,
        "a digest claimed for the wrong shape must not re-derive"
    );
    // A digest claimed for a shape this value does not have is not this
    // value's fact at all.
    assert_eq!(rederive_shape_identity(&model, vid(2), ShapeId(8)), None);
    assert_eq!(rederive_shape_identity(&model, vid(2), ShapeId(999)), None);
    // And the reserved no-identity marker is never a valid digest.
    assert!(!honest.content.is_zero());
    replay_all_identities(&model, &facts, &ids, "forged shape identity");
}

#[test]
fn a_stale_proto_chain_identity_is_rejected() {
    // v1: shape 1 → shape 2, and shape 2 = {x: f64}.
    let content_of = |ty: Type| ShapeContent {
        field_names: vec!["x".to_string()],
        field_types: vec![ty],
        proto: None,
    };
    let v1 = ObjectModel::new()
        .with_proto_chain(vid(2), vec![ShapeId(1)])
        .with_shape_proto_chain(ShapeId(1), vec![ShapeId(2)])
        .with_shape_content(
            ShapeId(1),
            ShapeContent {
                field_names: vec!["a".into()],
                field_types: vec![Type::F64],
                proto: Some(ShapeId(2)),
            },
        )
        .with_shape_content(ShapeId(2), content_of(Type::F64));
    let (f, _) = obj_with_chain(vec![ShapeId(1)]);
    let (facts, ids) = produce_identities(&f, &v1);
    let Some(RealmStableIdentity::ProtoChain(stale)) =
        ids.for_fact(&Fact::PrototypeFact(vid(2), vec![ShapeId(1), ShapeId(2)]))
    else {
        panic!("the extended chain must publish an identity");
    };
    replay_all_identities(&v1, &facts, &ids, "proto chain identity");

    // v2: the prototype's own field type moved from f64 to i64. The chain the
    // registry now resolves is the same *shape ids*, but a different
    // prototype — so the v1 digest is stale and must be rejected.
    let v2 = v1.clone().with_shape_content(ShapeId(2), content_of(Type::I64 { range: None }));
    let rederived = rederive_proto_chain_identity(&v2, vid(2), &[ShapeId(1), ShapeId(2)])
        .expect("the v2 chain still has content");
    assert_ne!(
        stale.content, rederived,
        "a digest computed against an older prototype must not re-derive"
    );
    // A chain payload that is not the registered chain resolved to full depth
    // is rejected before it is even hashed.
    assert_eq!(
        rederive_proto_chain_identity(&v2, vid(2), &[ShapeId(1)]),
        None,
        "a truncated chain payload is not the published chain"
    );
    assert_eq!(
        rederive_proto_chain_identity(&v2, vid(2), &[ShapeId(2), ShapeId(1)]),
        None,
        "a reordered chain payload is not the published chain"
    );
    // Order matters for the identity itself, exactly as it does for the
    // `GuardPrototypeIntact` chain hash.
    let reversed = v2.proto_chain_content_hash(&[ShapeId(2), ShapeId(1)]);
    assert_ne!(reversed, Some(rederived));
}

#[test]
fn proto_chain_identity_covers_every_hop_and_is_cycle_safe() {
    let f = obj_image();
    let model = ObjectModel::new()
        .with_proto_chain(vid(2), vec![ShapeId(1)])
        .with_shape_proto_chain(ShapeId(1), vec![ShapeId(2), ShapeId(3)])
        .with_shape_content(
            ShapeId(1),
            ShapeContent {
                field_names: vec!["a".into()],
                field_types: vec![Type::F64],
                proto: Some(ShapeId(2)),
            },
        )
        .with_shape_content(
            ShapeId(2),
            ShapeContent {
                field_names: vec!["b".into()],
                field_types: vec![Type::F64],
                proto: Some(ShapeId(3)),
            },
        )
        .with_shape_content(
            ShapeId(3),
            ShapeContent {
                field_names: vec!["c".into()],
                field_types: vec![Type::F64],
                proto: None,
            },
        );
    let (facts, ids) = produce_identities(&f, &model);
    let want = vec![ShapeId(1), ShapeId(2), ShapeId(3)];
    assert!(has_fact(&facts, &Fact::PrototypeFact(vid(2), want.clone())));
    let Some(RealmStableIdentity::ProtoChain(pi)) =
        ids.for_fact(&Fact::PrototypeFact(vid(2), want.clone()))
    else {
        panic!("the full-depth chain must publish an identity");
    };
    assert_eq!(pi.local, want);
    // The chain identity is the identity of the whole chain, not of its head.
    assert_eq!(
        pi.content,
        model.proto_chain_content_hash(&want).expect("content registered")
    );
    assert_ne!(
        pi.content,
        model.proto_chain_content_hash(&[ShapeId(1)]).expect("content registered"),
        "the stale single hop must hash differently"
    );
    replay_all_identities(&model, &facts, &ids, "full-depth chain identity");

    // A registry cycle terminates with the back edge cut, and the identity of
    // the cyclic chain is still derivable.
    let cyclic = ObjectModel::new()
        .with_proto_chain(vid(2), vec![ShapeId(1)])
        .with_shape_proto_chain(ShapeId(1), vec![ShapeId(2)])
        .with_shape_proto_chain(ShapeId(2), vec![ShapeId(1)])
        .with_shape_content(
            ShapeId(1),
            ShapeContent {
                field_names: vec!["a".into()],
                field_types: vec![Type::F64],
                proto: Some(ShapeId(2)),
            },
        )
        .with_shape_content(
            ShapeId(2),
            ShapeContent {
                field_names: vec!["b".into()],
                field_types: vec![Type::F64],
                proto: Some(ShapeId(1)),
            },
        );
    let (facts, ids) = produce_identities(&f, &cyclic);
    let want = vec![ShapeId(1), ShapeId(2)];
    assert!(has_fact(&facts, &Fact::PrototypeFact(vid(2), want.clone())));
    let Some(RealmStableIdentity::ProtoChain(pi)) =
        ids.for_fact(&Fact::PrototypeFact(vid(2), want))
    else {
        panic!("a cyclic chain must still publish an identity");
    };
    assert!(!pi.content.is_zero());
    replay_all_identities(&cyclic, &facts, &ids, "cyclic chain identity");
}

#[test]
fn the_chain_identity_is_capped_exactly_where_the_payload_is() {
    // A 40-deep registry chain publishes 32 hops; the identity must describe
    // exactly those 32 hops and no more.
    let f = obj_image();
    let mut model = ObjectModel::new().with_proto_chain(vid(2), vec![ShapeId(0)]);
    for i in 0..40u16 {
        model = model.with_shape_proto_chain(ShapeId(i), vec![ShapeId(i + 1)]);
        model = model.with_shape_content(
            ShapeId(i),
            ShapeContent {
                field_names: vec![format!("f{i}")],
                field_types: vec![Type::F64],
                proto: Some(ShapeId(i + 1)),
            },
        );
    }
    model = model.with_shape_content(
        ShapeId(40),
        ShapeContent { field_names: vec!["f40".into()], field_types: vec![Type::F64], proto: None },
    );
    let (facts, ids) = produce_identities(&f, &model);
    let pf = facts
        .iter()
        .find(|pf| matches!(&pf.fact, Fact::PrototypeFact(_, _)))
        .expect("a capped chain is still published");
    let Fact::PrototypeFact(_, chain) = &pf.fact else {
        unreachable!()
    };
    assert_eq!(chain.len(), 32);
    let Some(RealmStableIdentity::ProtoChain(pi)) = ids.for_fact(&pf.fact) else {
        panic!("a capped chain must publish an identity");
    };
    assert_eq!(pi.local.len(), 32, "the identity names the published hops");
    assert_eq!(
        pi.content,
        model.proto_chain_content_hash(chain).expect("content registered"),
        "the identity is the identity of the published prefix"
    );
    replay_all_identities(&model, &facts, &ids, "capped chain identity");

    // The truncation is part of the digest: the same 32 shapes walked from a
    // root whose chain *ends* there hash differently from a root whose chain
    // was cut at the cap.
    let complete = build_chain(32, |i| if i == 31 { None } else { Some(ShapeId(i + 1)) });
    let cut = build_chain(33, |i| if i == 32 { None } else { Some(ShapeId(i + 1)) });
    let h_complete = complete.shape_content_hash(ShapeId(0)).expect("content");
    let h_cut = cut.shape_content_hash(ShapeId(0)).expect("content");
    assert_ne!(
        h_complete, h_cut,
        "a capped walk must not hash like a complete one over the same shapes"
    );
    // ...and the cap is measured from the root of the walk, so a deeper root
    // gets its own (also capped) digest.
    let deep = cut.shape_content_hash(ShapeId(1)).expect("content");
    assert_ne!(h_cut, deep, "the cap is measured from the root of the walk");
}

/// A model whose shapes `0..len` each carry distinct content and the proto
/// link `f` describes.
fn build_chain(len: u16, f: impl Fn(u16) -> Option<ShapeId>) -> ObjectModel {
    let mut model = ObjectModel::new();
    for i in 0..len {
        model = model.with_shape_content(
            ShapeId(i),
            ShapeContent {
                field_names: vec![format!("f{i}")],
                field_types: vec![Type::F64],
                proto: f(i),
            },
        );
    }
    model
}

// ---------------------------------------------------------------------------
// 6. Corpus measurement — the five kernels' hot-loop shapes plus typed-array
//    images, every published fact re-derived from its witness
// ---------------------------------------------------------------------------

/// Per-family counts over one image, for the measurement report.
fn family_counts(facts: &[ProducedFact]) -> BTreeMap<&'static str, usize> {
    let mut m: BTreeMap<&'static str, usize> = BTreeMap::new();
    for pf in facts {
        *m.entry(family(&pf.fact)).or_insert(0) += 1;
    }
    m
}

/// `fib`: a recursive function with two direct call sites.
fn fib_image() -> PcssaFunction {
    FnBuilder::new(blk(0))
        .param(vid(2), 0) // n
        .inst(blk(0), iid(0), PcOp::Const { val: PcConst::Int(2) }, vid(1))
        .inst(blk(0), iid(1), PcOp::Lt { a: vid(2), b: vid(1) }, vid(3))
        .term(
            blk(0),
            Terminator::CondBranch { cond: vid(3), then: blk(1), r#else: blk(2) },
        )
        .block(blk(1), vec![])
        .term(blk(1), Terminator::Return { value: Some(vid(2)) })
        .block(blk(2), vec![])
        .inst(blk(2), iid(2), PcOp::Const { val: PcConst::Str("fib".into()) }, vid(4))
        .inst(blk(2), iid(3), PcOp::Const { val: PcConst::Int(1) }, vid(5))
        .inst(blk(2), iid(4), PcOp::Sub { a: vid(2), b: vid(5) }, vid(6))
        .inst(blk(2), iid(5), PcOp::Call { callee: vid(4), args: vec![vid(6)] }, vid(7))
        .inst(blk(2), iid(6), PcOp::Const { val: PcConst::Int(2) }, vid(8))
        .inst(blk(2), iid(7), PcOp::Sub { a: vid(2), b: vid(8) }, vid(9))
        .inst(blk(2), iid(8), PcOp::Call { callee: vid(4), args: vec![vid(9)] }, vid(10))
        .inst(blk(2), iid(9), PcOp::Add { a: vid(7), b: vid(10) }, vid(11))
        .term(blk(2), Terminator::Return { value: Some(vid(11)) })
        .build()
}

/// `mandelbrot`: two nested counted loops over scalar float arithmetic.
fn mandelbrot_image() -> PcssaFunction {
    FnBuilder::new(blk(0))
        .inst(blk(0), iid(0), PcOp::Const { val: PcConst::Int(0) }, vid(1)) // y
        .inst(blk(0), iid(1), PcOp::Const { val: PcConst::Int(20) }, vid(2)) // h
        .inst(blk(0), iid(2), PcOp::Const { val: PcConst::Int(1) }, vid(3)) // step
        .term(blk(0), Terminator::Jump { target: blk(1) })
        .block(blk(1), vec![])
        .phi(blk(1), 0, vid(4), vec![(0, vid(1)), (1, vid(13))]) // y iv
        .inst(blk(1), iid(3), PcOp::Lt { a: vid(4), b: vid(2) }, vid(5))
        .term(
            blk(1),
            Terminator::CondBranch { cond: vid(5), then: blk(2), r#else: blk(6) },
        )
        .block(blk(2), vec![])
        .inst(blk(2), iid(4), PcOp::Const { val: PcConst::Int(0) }, vid(6)) // x
        .inst(blk(2), iid(5), PcOp::Const { val: PcConst::Int(40) }, vid(7)) // w
        .term(blk(2), Terminator::Jump { target: blk(3) })
        .block(blk(3), vec![])
        .phi(blk(3), 0, vid(8), vec![(0, vid(6)), (1, vid(12))]) // x iv
        .inst(blk(3), iid(6), PcOp::Lt { a: vid(8), b: vid(7) }, vid(9))
        .term(
            blk(3),
            Terminator::CondBranch { cond: vid(9), then: blk(4), r#else: blk(5) },
        )
        .block(blk(4), vec![])
        .inst(blk(4), iid(7), PcOp::Mul { a: vid(4), b: vid(8) }, vid(10))
        .inst(blk(4), iid(8), PcOp::Add { a: vid(10), b: vid(4) }, vid(11))
        .inst(blk(4), iid(9), PcOp::Add { a: vid(8), b: vid(3) }, vid(12)) // x inc
        .term(blk(4), Terminator::Jump { target: blk(3) })
        .block(blk(5), vec![])
        .inst(blk(5), iid(10), PcOp::Add { a: vid(4), b: vid(3) }, vid(13)) // y inc
        .term(blk(5), Terminator::Jump { target: blk(1) })
        .block(blk(6), vec![])
        .term(blk(6), Terminator::Return { value: Some(vid(11)) })
        .build()
}

/// `spectral`: a counted loop reading a Float64Array view (no stores).
fn spectral_image() -> PcssaFunction {
    FnBuilder::new(blk(0))
        .inst(blk(0), iid(0), PcOp::Const { val: PcConst::Int(0) }, vid(1))
        .inst(blk(0), iid(1), PcOp::Const { val: PcConst::Int(16) }, vid(2))
        .inst(blk(0), iid(2), PcOp::Const { val: PcConst::Int(1) }, vid(3))
        .inst(blk(0), iid(3), PcOp::Const { val: PcConst::Int(16) }, vid(4))
        .inst(blk(0), iid(4), PcOp::AllocArray { len: vid(4) }, vid(5))
        .inst(
            blk(0),
            iid(5),
            PcOp::TypedArrayKind { arr: vid(5), kind: "Float64" },
            vid(6),
        )
        .term(blk(0), Terminator::Jump { target: blk(1) })
        .block(blk(1), vec![])
        .phi(blk(1), 0, vid(7), vec![(0, vid(1)), (1, vid(11))])
        .inst(blk(1), iid(6), PcOp::Lt { a: vid(7), b: vid(2) }, vid(8))
        .term(
            blk(1),
            Terminator::CondBranch { cond: vid(8), then: blk(2), r#else: blk(3) },
        )
        .block(blk(2), vec![])
        .inst(blk(2), iid(7), PcOp::TypedArrayLoad { arr: vid(6), idx: vid(7) }, vid(9))
        .inst(blk(2), iid(8), PcOp::Add { a: vid(7), b: vid(3) }, vid(11))
        .term(blk(2), Terminator::Jump { target: blk(1) })
        .block(blk(3), vec![])
        .term(blk(3), Terminator::Return { value: Some(vid(9)) })
        .build()
}

/// `fannkuch`: a counted loop that writes through an array — the store
/// withdraws the array's `StableBacking`.
fn fannkuch_image() -> PcssaFunction {
    FnBuilder::new(blk(0))
        .inst(blk(0), iid(0), PcOp::Const { val: PcConst::Int(0) }, vid(1))
        .inst(blk(0), iid(1), PcOp::Const { val: PcConst::Int(10) }, vid(2))
        .inst(blk(0), iid(2), PcOp::Const { val: PcConst::Int(1) }, vid(3))
        .inst(blk(0), iid(3), PcOp::Const { val: PcConst::Int(10) }, vid(4))
        .inst(blk(0), iid(4), PcOp::AllocArray { len: vid(4) }, vid(5))
        .term(blk(0), Terminator::Jump { target: blk(1) })
        .block(blk(1), vec![])
        .phi(blk(1), 0, vid(6), vec![(0, vid(1)), (1, vid(10))])
        .inst(blk(1), iid(5), PcOp::Lt { a: vid(6), b: vid(2) }, vid(7))
        .term(
            blk(1),
            Terminator::CondBranch { cond: vid(7), then: blk(2), r#else: blk(4) },
        )
        .block(blk(2), vec![])
        .inst(
            blk(2),
            iid(6),
            PcOp::StoreElem { arr: vid(5), idx: vid(6), val: vid(6) },
            vid(8),
        )
        .inst(blk(2), iid(7), PcOp::Add { a: vid(6), b: vid(3) }, vid(10))
        .term(blk(2), Terminator::Jump { target: blk(1) })
        .block(blk(4), vec![])
        .term(blk(4), Terminator::Return { value: Some(vid(8)) })
        .build()
}

/// `nbody`: a counted loop of float arithmetic over a Float64Array view.
fn nbody_image() -> PcssaFunction {
    FnBuilder::new(blk(0))
        .inst(blk(0), iid(0), PcOp::Const { val: PcConst::Int(0) }, vid(1))
        .inst(blk(0), iid(1), PcOp::Const { val: PcConst::Int(5) }, vid(2))
        .inst(blk(0), iid(2), PcOp::Const { val: PcConst::Int(1) }, vid(3))
        .inst(blk(0), iid(3), PcOp::Const { val: PcConst::Int(5) }, vid(4))
        .inst(blk(0), iid(4), PcOp::AllocArray { len: vid(4) }, vid(5))
        .inst(
            blk(0),
            iid(5),
            PcOp::TypedArrayKind { arr: vid(5), kind: "Float64" },
            vid(6),
        )
        .term(blk(0), Terminator::Jump { target: blk(1) })
        .block(blk(1), vec![])
        .phi(blk(1), 0, vid(7), vec![(0, vid(1)), (1, vid(12))])
        .inst(blk(1), iid(6), PcOp::Lt { a: vid(7), b: vid(2) }, vid(8))
        .term(
            blk(1),
            Terminator::CondBranch { cond: vid(8), then: blk(2), r#else: blk(3) },
        )
        .block(blk(2), vec![])
        .inst(blk(2), iid(7), PcOp::TypedArrayLoad { arr: vid(6), idx: vid(7) }, vid(9))
        .inst(blk(2), iid(8), PcOp::Mul { a: vid(9), b: vid(9) }, vid(10))
        .inst(blk(2), iid(9), PcOp::Add { a: vid(7), b: vid(3) }, vid(12))
        .term(blk(2), Terminator::Jump { target: blk(1) })
        .block(blk(3), vec![])
        .term(blk(3), Terminator::Return { value: Some(vid(10)) })
        .build()
}

/// The corpus: the five kernels' hot-loop shapes plus the typed-array images
/// the adversarial tests above exercise.
fn corpus() -> Vec<(&'static str, PcssaFunction, BTreeMap<InstId, FuncId>)> {
    let mut fib_targets = BTreeMap::new();
    fib_targets.insert(iid(5), FuncId(1));
    fib_targets.insert(iid(8), FuncId(1));
    vec![
        ("fib", fib_image(), fib_targets),
        ("mandelbrot", mandelbrot_image(), BTreeMap::new()),
        ("spectral", spectral_image(), BTreeMap::new()),
        ("fannkuch", fannkuch_image(), BTreeMap::new()),
        ("nbody", nbody_image(), BTreeMap::new()),
        ("ta-const-index", ta_const_index(8, 3), BTreeMap::new()),
        ("ta-iv-index", ta_loop(8, 8), BTreeMap::new()),
        (
            "ta-iv-overruns",
            ta_loop(8, 12),
            BTreeMap::new(),
        ),
    ]
}

#[test]
fn corpus_every_published_fact_is_independently_replayable() {
    let mut grand: BTreeMap<&'static str, usize> = BTreeMap::new();
    for (name, f, targets) in corpus() {
        let effects = all_pure(&f);
        let facts = produce(&f, ObjectModel::new(), effects.clone(), targets);
        // No fact is published twice (a duplicate adds no evidence).
        for (i, pf) in facts.iter().enumerate() {
            assert!(
                !facts[..i]
                    .iter()
                    .any(|q| q.fact == pf.fact && q.witness == pf.witness),
                "{}: duplicate claim {:?}",
                name,
                pf.fact
            );
        }
        // Every claim survives independent re-derivation.
        replay_all(&Replay::with_effects(&f, effects), &facts, name);
        let counts = family_counts(&facts);
        for (k, v) in &counts {
            *grand.entry(k).or_insert(0) += v;
        }
        println!("{name}: {} facts {:?}", facts.len(), counts);
    }
    println!("corpus total: {} facts {:?}", grand.values().sum::<usize>(), grand);
    // The four families this module covers are all exercised by the corpus.
    assert!(grand.get("StableBacking").copied().unwrap_or(0) > 0);
    assert!(grand.get("CallTarget").copied().unwrap_or(0) > 0);
    assert!(grand.get("InBounds").copied().unwrap_or(0) > 0);
    assert!(grand.get("ExactInteger").copied().unwrap_or(0) > 0);
}

#[test]
fn corpus_kernel_shapes_pin_their_fact_counts() {
    // The measured per-family counts of each kernel's hot-loop shape, over
    // *every* family the producer can publish. These are the numbers the T1
    // admission path is planned against, so a change in the producer — a new
    // family, a withdrawn claim, a duplicate — shows up here as a diff
    // rather than a surprise.
    let expect: &[(&str, &[(&str, usize)])] = &[
        (
            "fib",
            &[
                ("CallTarget", 1),
                ("ExactInteger", 3),
                ("InBounds", 3),
                ("IntRange", 3),
                ("NonNull", 8),
                ("ValueType", 8),
            ],
        ),
        (
            "mandelbrot",
            &[
                ("ExactInteger", 7),
                ("InBounds", 7),
                ("IntRange", 7),
                ("NonNull", 11),
                ("ValueType", 11),
            ],
        ),
        (
            "spectral",
            &[
                ("ExactInteger", 5),
                ("InBounds", 5),
                ("IntRange", 5),
                ("NonNull", 7),
                ("StableBacking", 2),
                ("ValueType", 7),
            ],
        ),
        (
            "fannkuch",
            &[
                ("ExactInteger", 5),
                ("InBounds", 5),
                ("IntRange", 5),
                ("NonNull", 7),
                ("ValueType", 7),
            ],
        ),
        (
            "nbody",
            &[
                ("ExactInteger", 5),
                ("InBounds", 5),
                ("IntRange", 5),
                ("NonNull", 8),
                ("StableBacking", 2),
                ("ValueType", 8),
            ],
        ),
        (
            "ta-const-index",
            &[
                ("ExactInteger", 2),
                ("InBounds", 3),
                ("IntRange", 2),
                ("NonNull", 3),
                ("StableBacking", 2),
                ("ValueType", 3),
            ],
        ),
        (
            "ta-iv-index",
            &[
                ("ExactInteger", 5),
                ("InBounds", 5),
                ("IntRange", 5),
                ("NonNull", 7),
                ("StableBacking", 2),
                ("ValueType", 7),
            ],
        ),
        (
            "ta-iv-overruns",
            &[
                ("ExactInteger", 5),
                ("InBounds", 5),
                ("IntRange", 5),
                ("NonNull", 7),
                ("StableBacking", 2),
                ("ValueType", 7),
            ],
        ),
    ];
    for (name, f, targets) in corpus() {
        let effects = all_pure(&f);
        let facts = produce(&f, ObjectModel::new(), effects, targets);
        let counts = family_counts(&facts);
        let want = expect
            .iter()
            .find(|(n, _)| *n == name)
            .unwrap_or_else(|| panic!("no expectation recorded for {}", name))
            .1;
        // Every expected family has exactly its pinned count...
        for (family, n) in want {
            assert_eq!(
                counts.get(family).copied().unwrap_or(0),
                *n,
                "{}: {} count",
                name,
                family
            );
        }
        // ...and no family outside the table appears.
        assert_eq!(
            counts.len(),
            want.len(),
            "{}: unexpected families {:?}",
            name,
            counts
        );
    }
}

#[test]
fn corpus_unknown_call_invalidation_covers_the_new_families() {
    // The verifier-side invalidation table must name every family an unknown
    // call can withdraw — including the two this module adds.
    let kinds = facts_invalidated_by_unknown_call();
    assert!(kinds.contains(&jx_ir::ir::pcssa::transform::FactKind::StableBacking));
    assert!(kinds.contains(&jx_ir::ir::pcssa::transform::FactKind::ShapeProperty));
    // A call in any corpus image withdraws both effect-dependent families.
    for (name, f, _targets) in corpus() {
        if name != "fib" {
            continue; // fib is the only image with calls
        }
        let mut effects = all_pure(&f);
        for e in effects.values_mut() {
            e.may_call_user_code = true;
        }
        let facts = produce(&f, ObjectModel::new(), effects, BTreeMap::new());
        assert_eq!(count_family(&facts, "CallTarget"), 0, "{}", name);
        assert_eq!(count_family(&facts, "StableBacking"), 0, "{}", name);
    }
}

// ---------------------------------------------------------------------------
// 6. Object integrity in the shape identity (audit-parity REPORT §2.4)
//
// `Object.freeze` / `Object.seal` / `Object.preventExtensions` change what a
// store to the object *means* without changing its shape: the layout is
// identical, so a `ShapeFact` stays true while the direct-offset rewrite it
// used to license becomes wrong (finding F3 — the Metal probe printed `2`
// where the VM printed `1`). The realm-stable identity published beside the
// fact therefore covers the integrity bits, and the independent checker
// re-derives them from the model instead of trusting the published digest.
// ---------------------------------------------------------------------------

/// An ordinary object with registered shape *and* content, plus a registered
/// integrity state for its value.
fn obj_with_integrity(integrity: ShapeIntegrity) -> (PcssaFunction, ObjectModel) {
    let (f, model) = obj_with_shape_content(ShapeId(7), two_field_content());
    (f, model.with_value_integrity(vid(2), integrity))
}

#[test]
fn an_extensible_shape_keeps_exactly_its_content_digest() {
    // The ordinary state must not move any existing identity: with no
    // integrity registered, the published identity is the content digest,
    // bit for bit. Everything already built keeps comparing equal.
    let (f, model) = obj_with_shape_content(ShapeId(7), two_field_content());
    let (facts, ids) = produce_identities(&f, &model);
    let Some(RealmStableIdentity::Shape(si)) =
        ids.for_fact(&Fact::ShapeFact(vid(2), ShapeId(7)))
    else {
        panic!("a registered shape publishes an identity");
    };
    assert_eq!(
        si.content,
        model
            .shape_content_hash(ShapeId(7))
            .expect("registered content derives a digest"),
        "the extensible state extends nothing"
    );
    assert_eq!(
        model.shape_identity_for_value(vid(2), ShapeId(7)),
        Some(si.content)
    );
    replay_all_identities(&model, &facts, &ids, "extensible identity");
}

#[test]
fn a_frozen_value_publishes_an_identity_that_covers_the_bits() {
    let (f, extensible) = obj_with_integrity(ShapeIntegrity::EXTENSIBLE);
    let (_, frozen_model) = obj_with_integrity(ShapeIntegrity::FROZEN);
    let (frozen_facts, frozen_ids) = produce_identities(&f, &frozen_model);
    let (extensible_facts, extensible_ids) = produce_identities(&f, &extensible);

    let Some(RealmStableIdentity::Shape(frozen)) =
        frozen_ids.for_fact(&Fact::ShapeFact(vid(2), ShapeId(7)))
    else {
        panic!("a frozen value still publishes an identity");
    };
    let Some(RealmStableIdentity::Shape(plain)) =
        extensible_ids.for_fact(&Fact::ShapeFact(vid(2), ShapeId(7)))
    else {
        panic!("an extensible value still publishes an identity");
    };
    // Same layout, same local shape id — different identity, because the
    // frozen state is part of what the identity describes.
    assert_eq!(frozen.local, plain.local);
    assert_ne!(
        frozen.content, plain.content,
        "a frozen shape must not share an identity with the extensible shape of the same layout"
    );
    // The claim re-derives from the model alone, so the independent checker
    // agrees with the producer.
    assert_eq!(
        rederive_shape_identity(&frozen_model, vid(2), ShapeId(7)),
        Some(frozen.content)
    );
    assert_eq!(
        rederive_shape_identity(&extensible, vid(2), ShapeId(7)),
        Some(plain.content)
    );
    // And every fact of both runs survives the replay.
    replay_all(&Replay::new(&f), &frozen_facts, "frozen identity");
    replay_all_identities(&frozen_model, &frozen_facts, &frozen_ids, "frozen identity");
    replay_all_identities(&extensible, &extensible_facts, &extensible_ids, "extensible identity");
}

#[test]
fn a_forged_frozen_identity_is_rejected_by_the_checker() {
    // The F3 adversarial case: the extensible digest published beside a frozen
    // value's shape fact. The checker re-derives from the model, so the claim
    // collapses instead of being trusted.
    let (f, extensible) = obj_with_integrity(ShapeIntegrity::EXTENSIBLE);
    let (_, frozen_model) = obj_with_integrity(ShapeIntegrity::FROZEN);
    let (_, extensible_ids) = produce_identities(&f, &extensible);
    let Some(RealmStableIdentity::Shape(plain)) =
        extensible_ids.for_fact(&Fact::ShapeFact(vid(2), ShapeId(7)))
    else {
        panic!("the extensible run publishes an identity");
    };
    let rederived = rederive_shape_identity(&frozen_model, vid(2), ShapeId(7))
        .expect("a frozen value with registered content has an identity");
    assert_ne!(
        plain.content, rederived,
        "an extensible digest must not re-derive for a frozen value"
    );
    // The same digest published for a value the model never froze is not that
    // value's identity either.
    assert_eq!(
        rederive_shape_identity(&extensible, vid(2), ShapeId(7)),
        Some(plain.content),
        "the honest extensible digest still re-derives for the extensible value"
    );
}

#[test]
fn seal_freeze_and_prevent_extensions_are_three_distinct_identities() {
    // The three states are three different answers, so they are three
    // different digests: a package or cache entry that compared only "frozen
    // or not" could reuse a sealed shape's specialized access for a frozen
    // one (or the reverse), which is exactly the confusion the audit found.
    let (f, _) = obj_with_integrity(ShapeIntegrity::EXTENSIBLE);
    let mut digests: Vec<(u8, ShapeContentHash)> = Vec::new();
    for state in [
        ShapeIntegrity::NON_EXTENSIBLE,
        ShapeIntegrity::SEALED,
        ShapeIntegrity::FROZEN,
    ] {
        let model = ObjectModel::new()
            .with_shape(vid(2), ShapeId(7))
            .with_shape_content(ShapeId(7), two_field_content())
            .with_value_integrity(vid(2), state);
        let digest = model
            .shape_identity_for_value(vid(2), ShapeId(7))
            .expect("registered content derives an identity");
        digests.push((state.hash_byte().expect("restricted"), digest));
    }
    let unique: std::collections::BTreeSet<_> = digests.iter().map(|(_, d)| *d).collect();
    assert_eq!(unique.len(), 3, "the three restricted states are three identities");
    // And none of them equals the extensible digest.
    let plain = ObjectModel::new()
        .with_shape(vid(2), ShapeId(7))
        .with_shape_content(ShapeId(7), two_field_content())
        .shape_identity_for_value(vid(2), ShapeId(7))
        .expect("registered content derives an identity");
    for (_, d) in &digests {
        assert_ne!(d, &plain);
    }
    let _ = &f;
}

#[test]
fn frozen_and_extensible_twins_of_one_shape_stay_distinct() {
    // Two values sharing one shape and one content: freezing one must not
    // move the other's identity, and each must re-derive its own.
    let f = two_obj_image();
    let model = ObjectModel::new()
        .with_shape(vid(2), ShapeId(7))
        .with_shape(vid(3), ShapeId(7))
        .with_shape_content(ShapeId(7), two_field_content())
        .with_value_integrity(vid(2), ShapeIntegrity::FROZEN);
    let (facts, ids) = produce_identities(&f, &model);
    let (Some(RealmStableIdentity::Shape(frozen)), Some(RealmStableIdentity::Shape(plain))) = (
        ids.for_fact(&Fact::ShapeFact(vid(2), ShapeId(7))),
        ids.for_fact(&Fact::ShapeFact(vid(3), ShapeId(7))),
    ) else {
        panic!("both twins publish identities");
    };
    assert_eq!(frozen.local, plain.local, "one shape, one local id");
    assert_ne!(frozen.content, plain.content, "but two identities");
    assert_eq!(
        rederive_shape_identity(&model, vid(2), ShapeId(7)),
        Some(frozen.content)
    );
    assert_eq!(
        rederive_shape_identity(&model, vid(3), ShapeId(7)),
        Some(plain.content)
    );
    // The extensible twin's identity is exactly the content digest: freezing
    // its sibling changed nothing about it.
    assert_eq!(
        plain.content,
        model
            .shape_content_hash(ShapeId(7))
            .expect("registered content derives a digest")
    );
    replay_all_identities(&model, &facts, &ids, "frozen twins");
}

#[test]
fn integrity_call_sites_are_applied_to_their_argument() {
    // The producer-side detection: a call site the caller resolved to
    // `Object.freeze` marks the call's first argument, and the identity
    // published beside that argument's shape fact covers the bits.
    //
    // inst 0: c0 = Const 16
    // inst 1: o  = Alloc            (the object)
    // inst 2: f  = Const "Object.freeze"   (the callee value)
    // inst 3: r  = Call(f, [o])     (the freeze)
    // inst 4: Return(o)
    let f = FnBuilder::new(blk(0))
        .inst(blk(0), iid(0), PcOp::Const { val: PcConst::Int(16) }, vid(1))
        .inst(blk(0), iid(1), PcOp::Alloc { size: vid(1) }, vid(2))
        .inst(blk(0), iid(2), PcOp::Const { val: PcConst::Str("Object.freeze".into()) }, vid(3))
        .inst(blk(0), iid(3), PcOp::Call { callee: vid(3), args: vec![vid(2)] }, vid(4))
        .term(blk(0), Terminator::Return { value: Some(vid(2)) })
        .build();
    let model = ObjectModel::new()
        .with_shape(vid(2), ShapeId(7))
        .with_shape_content(ShapeId(7), two_field_content());
    let calls = BTreeMap::from([(iid(3), ShapeIntegrity::FROZEN)]);

    // The model the independent checker re-derives from: the caller's model
    // *plus the same evidence* (the resolved call site). A checker that was
    // not given the call map could not re-derive the frozen digest, which is
    // why the production route registers the state on the model directly
    // (`ObjectModel::with_value_integrity`) and the call map is the
    // convenience form for a caller that hands the checker the same map.
    let evidenced = model.clone().with_value_integrity(vid(2), ShapeIntegrity::FROZEN);
    let (facts, ids) = FactProducer::new(&f, model.clone())
        .with_integrity_calls(calls)
        .produce_with_identities();
    let Some(RealmStableIdentity::Shape(si)) = ids.for_fact(&Fact::ShapeFact(vid(2), ShapeId(7)))
    else {
        panic!("the allocation publishes an identity");
    };
    // The identity is the frozen one — exactly the digest direct registration
    // derives, so the call-site route and the registration route cannot
    // diverge.
    assert_eq!(
        si.content,
        evidenced
            .shape_identity_for_value(vid(2), ShapeId(7))
            .expect("registered content derives an identity")
    );
    // And the checker, given the same evidence, agrees.
    replay_all_identities(&evidenced, &facts, &ids, "integrity call");

    // Without the call map the producer publishes nothing extra: the identity
    // is the plain content digest (fail closed on the *identity* extension —
    // the store gate's own decline is the caller's registration, see t2.rs).
    let (_, plain_ids) = FactProducer::new(&f, model.clone()).produce_with_identities();
    let Some(RealmStableIdentity::Shape(plain)) =
        plain_ids.for_fact(&Fact::ShapeFact(vid(2), ShapeId(7)))
    else {
        panic!("the allocation publishes an identity without the map too");
    };
    assert_eq!(plain.content, model.shape_content_hash(ShapeId(7)).unwrap());
    assert_ne!(plain.content, si.content);
}

#[test]
fn a_forged_integrity_call_site_is_ignored() {
    // The call map is a claim about the IR, and the IR is re-checked: a site
    // that is not a call, and a call with no arguments, establish nothing.
    let f = FnBuilder::new(blk(0))
        .inst(blk(0), iid(0), PcOp::Const { val: PcConst::Int(16) }, vid(1))
        .inst(blk(0), iid(1), PcOp::Alloc { size: vid(1) }, vid(2))
        .inst(blk(0), iid(2), PcOp::Call { callee: vid(9), args: vec![] }, vid(5))
        .term(blk(0), Terminator::Return { value: Some(vid(2)) })
        .build();
    let model = ObjectModel::new()
        .with_shape(vid(2), ShapeId(7))
        .with_shape_content(ShapeId(7), two_field_content());
    // iid(1) is an allocation, not a call; iid(2) is a call with no arguments.
    let calls = BTreeMap::from([
        (iid(1), ShapeIntegrity::FROZEN),
        (iid(2), ShapeIntegrity::FROZEN),
    ]);
    let (_, ids) = FactProducer::new(&f, model.clone())
        .with_integrity_calls(calls)
        .produce_with_identities();
    let Some(RealmStableIdentity::Shape(si)) = ids.for_fact(&Fact::ShapeFact(vid(2), ShapeId(7)))
    else {
        panic!("the allocation publishes an identity");
    };
    assert_eq!(
        si.content,
        model.shape_content_hash(ShapeId(7)).unwrap(),
        "a forged call site establishes no state"
    );
}

#[test]
fn integrity_composition_is_monotone_across_call_sites() {
    // Two call sites on one value: freeze then seal. The monotone answer is
    // frozen — the weaker later claim cannot clear the stronger earlier one.
    let f = FnBuilder::new(blk(0))
        .inst(blk(0), iid(0), PcOp::Const { val: PcConst::Int(16) }, vid(1))
        .inst(blk(0), iid(1), PcOp::Alloc { size: vid(1) }, vid(2))
        .inst(blk(0), iid(2), PcOp::Call { callee: vid(8), args: vec![vid(2)] }, vid(5))
        .inst(blk(0), iid(3), PcOp::Call { callee: vid(9), args: vec![vid(2)] }, vid(6))
        .term(blk(0), Terminator::Return { value: Some(vid(2)) })
        .build();
    let model = ObjectModel::new()
        .with_shape(vid(2), ShapeId(7))
        .with_shape_content(ShapeId(7), two_field_content());
    let calls = BTreeMap::from([
        (iid(2), ShapeIntegrity::FROZEN),
        (iid(3), ShapeIntegrity::SEALED),
    ]);
    let sites: Vec<(InstId, ShapeIntegrity)> =
        calls.iter().map(|(&i, &s)| (i, s)).collect();
    let merged = integrity_after_calls(&model, &f, &sites);
    assert_eq!(merged.get(&vid(2)), Some(&ShapeIntegrity::FROZEN));
    // And the reverse order gives the same answer: the composition is
    // order-independent because it is monotone.
    let mut reversed = sites.clone();
    reversed.reverse();
    assert_eq!(integrity_after_calls(&model, &f, &reversed), merged);
}
