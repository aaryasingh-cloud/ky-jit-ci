//! Independent-verifier integration tests for the PC-SSA fact producers
//! (`src/ir/pcssa/facts_producer.rs`; BASELINE Phase 4 / FINAL.md §6,
//! finding F3).
//!
//! The producer proposes facts; this checker disposes. Every produced fact
//! carries a replayable witness, and the checker re-derives the claim from
//! that witness alone — it never re-runs the producer and never trusts the
//! recorded [`Fact`] payload.
//!
//! Three things must hold:
//!
//! 1. **Replayable** — every fact's claim is exactly what its witness
//!    re-derives. The op-semantic and constant families are re-derived from
//!    the IR itself through the landed per-family
//!    [`jx_ir::ir::facts::witness::check_fact`]; the loop-bound families
//!    (whose witnesses are richer than the per-family checkers model, exactly
//!    like `opt::tripcount`) are re-derived by an independent re-analysis
//!    written here, plus an arithmetic simulation oracle.
//! 2. **Sound** — a published interval contains every value the subject can
//!    actually hold (the simulation oracle enumerates the loop's real
//!    iterations), and a published constant range contains the constant.
//! 3. **Not over-admitting** — a forged witness, a fact gone stale after the
//!    IR moved under it, and a range that does not cover its subject are all
//!    rejected. Values the producer cannot prove (params, loads, calls, φ
//!    outside a counted loop, null/undefined) get no facts at all.

use jx_ir::ir::facts::validity::DominatorTree;
use jx_ir::ir::facts::witness::{check_fact, WitnessContext};
use jx_ir::ir::pcssa::block::{Phi, PhiState, Terminator};
use jx_ir::ir::pcssa::effects::{EffectSummary, PropertyKey};
use jx_ir::ir::pcssa::facts_producer::{FactProducer, FactWitness, ObjectModel, ProducedFact};
use jx_ir::ir::pcssa::ids::{BlockId, EdgeId, InstId, InternalDefId, ParamId, PhiId, ValueId};
use jx_ir::ir::pcssa::ops::{PcConst, PcOp};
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
// A tiny PC-SSA builder. Integration tests cannot use the lib's `cfg(test)`
// fixtures (`witness::fixtures::func`), so the images are built here.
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

    /// An ordinary instruction in `b` whose result is `result`.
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

    /// A φ-node at `b`; its result is registered as an `InternalDefinition`
    /// (the same discipline the PC-SSA builder uses).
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

/// The replay harness: the function under check plus the (empty) effect and
/// dominator context the per-family checkers consult. An empty effect map
/// means "no effect information" — the top effect, fail closed.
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

    fn ctx(&self) -> WitnessContext<'_> {
        WitnessContext::new(self.f, &self.effects, &self.doms)
    }
}

/// Family name, for coverage reporting.
fn family(fact: &jx_ir::ir::facts::grammar::Fact) -> &'static str {
    use jx_ir::ir::facts::grammar::Fact;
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

// ---------------------------------------------------------------------------
// Independent replay
// ---------------------------------------------------------------------------

/// The value a fact is about, or `None` for instruction-only families.
fn subject(fact: &jx_ir::ir::facts::grammar::Fact) -> Option<ValueId> {
    use jx_ir::ir::facts::grammar::Fact;
    match fact {
        Fact::NonNull(v)
        | Fact::ValueType(v, _)
        | Fact::ExactInteger(v)
        | Fact::IntRange(v, _, _)
        | Fact::ShapeFact(v, _)
        | Fact::OwnDataProperty(v, _)
        | Fact::PrototypeFact(v, _)
        | Fact::StableBacking(v)
        | Fact::NoEscape(v)
        | Fact::NoCapture(v)
        | Fact::IdentityPreserved(v)
        | Fact::Aligned(v, _) => Some(*v),
        Fact::InBounds(v, _, _) => Some(*v),
        Fact::NoAlias(a, _) => Some(*a),
        Fact::CallTarget(v, _) => Some(*v),
        Fact::MemoryDependenceFree(_) | Fact::FPReassoc(_) => None,
    }
}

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
            // payload).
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

/// The `(lo, hi)` an `IntRange`/`InBounds` payload claims, or `None` for
/// other families.
fn claimed_interval(fact: &jx_ir::ir::facts::grammar::Fact) -> Option<(i64, i64)> {
    use jx_ir::ir::facts::grammar::Fact;
    match fact {
        Fact::IntRange(_, lo, hi) => Some((*lo, *hi)),
        Fact::InBounds(_, lo, hi) => Some((*lo as i64, *hi as i64)),
        _ => None,
    }
}

/// block → successors, recomputed here (never imported from the producer).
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
            Terminator::Return { .. } | Terminator::Throw { .. } | Terminator::Unreachable => {
                vec![]
            }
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

/// An independent re-analysis of the counted loop at `header`: the IV's
/// entry value, step, guard bound and inclusivity — derived from the IR, not
/// from any witness.
#[derive(Clone, Copy)]
struct LoopShape {
    init: i64,
    step: i64,
    bound: i64,
    inclusive: bool,
    /// Loop continues while the IV rises toward `bound`.
    upward: bool,
}

fn reground_loop(f: &PcssaFunction, header: BlockId, iv: ValueId) -> Option<LoopShape> {
    if !is_loop_header(f, header) {
        return None;
    }
    let phis = f.phis.get(&header)?;
    let phi = phis.iter().find(|p| p.result == iv)?;
    // The back-edge operand is `iv + step` (or `step + iv`), step a constant;
    // a falling loop's `iv - k` is the negative step `-k`.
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
    // Every other operand must be an integer constant (bounded entry).
    let mut init: Option<i64> = None;
    for ov in phi.operands.values() {
        if *ov == back {
            continue;
        }
        let c = const_int(f, *ov)?;
        init = Some(init.map_or(c, |m| m.min(c)));
    }
    let init = init?;
    // The header guard: a comparison of the IV against an integer bound.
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
    // Normalize: (inclusive, upward). Gt/Ge with iv on the left are falling
    // guards; with iv on the right they are rising guards.
    let (inclusive, upward) = match (lt, le, iv_is_a) {
        (true, _, true) => (false, true),   // iv < bound
        (true, _, false) => (false, false), // bound < iv
        (_, true, true) => (true, true),    // iv <= bound
        (_, true, false) => (true, false),  // bound <= iv
        (false, false, true) => (false, false), // iv > bound
        (false, false, false) => (false, true), // bound > iv
    };
    Some(LoopShape { init, step, bound, inclusive, upward })
}

/// The interval the loop shape establishes — computed here, independently of
/// the producer's own arithmetic.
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
    out // did not terminate within the cap: caller rejects
}

/// Replay a loop-bound fact: re-ground the witness in the IR, recompute the
/// interval, compare against the payload, and check the interval contains
/// every value the loop really visits.
fn replay_loop_bound(r: &Replay, pf: &ProducedFact) -> Result<(), String> {
    use jx_ir::ir::facts::grammar::Fact;
    let FactWitness::LoopBound { header, iv, init, step, bound, inclusive } =
        pf.witness.clone()
    else {
        return Err("not a loop-bound witness".into());
    };
    if !matches!(pf.fact, Fact::ExactInteger(_) | Fact::IntRange(..) | Fact::InBounds(..)) {
        return Err(format!("loop witness attached to non-loop family {:?}", pf.fact));
    }
    // 1. Re-ground: the witness fields must match an independent re-analysis.
    let shape = reground_loop(r.f, header, iv)
        .ok_or_else(|| format!("no counted loop at header {:?} for iv {:?}", header, iv))?;
    if (shape.init, shape.step, shape.bound, shape.inclusive) != (init, step, bound, inclusive) {
        return Err(format!(
            "witness fields (init={}, step={}, bound={}, inclusive={}) contradict the IR \
             (init={}, step={}, bound={}, inclusive={})",
            init, step, bound, inclusive, shape.init, shape.step, shape.bound, shape.inclusive
        ));
    }
    // 2. Interval facts: recompute the interval and check the payload is
    // exactly what the witness derives, then check it contains every value
    // the loop really visits. The integer-ness fact carries no interval —
    // the re-grounded shape (an integer init plus an integer step)
    // establishes it.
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
            // The producer publishes the half-open interval [lo, hi), i.e.
            // the derived inclusive interval widened by one. That claim is
            // true under BOTH readings of the payload — the landed checker
            // validates `InBounds` inclusively while the grammar doc says
            // half-open — so the replay pins the exact mapping and then
            // checks containment under the stricter (half-open) reading.
            if *lo != rlo as u64 || *hi != (rhi + 1) as u64 {
                return Err(format!(
                    "payload bounds [{}, {}) are not the derived interval [{}, {}] widened by one",
                    lo, hi, rlo, rhi
                ));
            }
        }
        _ => return Err(format!("loop witness attached to non-loop family {:?}", pf.fact)),
    }
    if claimed_interval(&pf.fact).is_some() {
        // Soundness oracle: every visited value lies inside the claim, and
        // the loop really terminates.
        let (clo, chi) = match &pf.fact {
            Fact::InBounds(_, lo, hi) => (*lo as i64, *hi as i64 - 1), // half-open
            _ => (rlo, rhi),
        };
        let visited = simulate(&shape);
        if visited.len() >= 100_000 {
            return Err("loop does not terminate within the simulation cap".into());
        }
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

/// One block exercising every op-semantic family the producer establishes:
/// an allocation (with shape knowledge), constants of every kind, arithmetic,
/// checked arithmetic, a length, a comparison — and the unprovable values
/// (param, load, call, get, null/undefined) that must yield nothing.
fn kitchen_sink() -> (PcssaFunction, ObjectModel) {
    let f = FnBuilder::new(blk(0))
        // v10 = Alloc(size=v9) — the object under T2 admission.
        .inst(blk(0), iid(0), PcOp::Const { val: PcConst::Int(16) }, vid(9))
        .inst(blk(0), iid(1), PcOp::Alloc { size: vid(9) }, vid(10))
        // Constants.
        .inst(blk(0), iid(2), PcOp::Const { val: PcConst::Int(5) }, vid(20))
        .inst(blk(0), iid(3), PcOp::Const { val: PcConst::Float(2.0) }, vid(21))
        .inst(blk(0), iid(4), PcOp::Const { val: PcConst::Float(2.5) }, vid(22))
        .inst(blk(0), iid(5), PcOp::Const { val: PcConst::Str("s".into()) }, vid(23))
        .inst(blk(0), iid(6), PcOp::Const { val: PcConst::Bool(true) }, vid(24))
        .inst(blk(0), iid(7), PcOp::Const { val: PcConst::Null }, vid(25))
        .inst(blk(0), iid(8), PcOp::Const { val: PcConst::Undefined }, vid(26))
        // Arithmetic / checked / length / comparison.
        .inst(blk(0), iid(9), PcOp::Add { a: vid(20), b: vid(21) }, vid(30))
        .inst(blk(0), iid(10), PcOp::CheckedAdd { a: vid(20), b: vid(20) }, vid(31))
        .inst(blk(0), iid(11), PcOp::ArrayLength { arr: vid(10) }, vid(32))
        .inst(blk(0), iid(12), PcOp::Lt { a: vid(20), b: vid(32) }, vid(33))
        // Unprovable values: param, load, call, get — no facts.
        .param(vid(40), 0)
        .inst(blk(0), iid(13), PcOp::Load { addr: vid(40), offset: 0 }, vid(41))
        .inst(blk(0), iid(14), PcOp::Call { callee: vid(40), args: vec![vid(20)] }, vid(42))
        .inst(blk(0), iid(15), PcOp::GetProp { obj: vid(10), key: vid(20) }, vid(43))
        .term(blk(0), Terminator::Return { value: Some(vid(30)) })
        .build();
    let model = ObjectModel::new()
        .with_shape(vid(10), ShapeId(42))
        .with_own_props(vid(10), vec![PropertyKey::Static(0), PropertyKey::Static(8)])
        .with_proto_chain(vid(10), vec![ShapeId(7), ShapeId(3)]);
    (f, model)
}

/// A counted loop, the shape every kernel reduces to:
///
/// ```text
/// b0: i = 0            ; preheader
/// b1: iv = φ(0, inc)   ; header: if (iv < 10) goto b2 else b3
/// b2: inc = iv + 1     ; body: sum = sum + arr[iv]
///     goto b1
/// b3: return sum
/// ```
fn counted_loop(bound: i64) -> PcssaFunction {
    FnBuilder::new(blk(0))
        .inst(blk(0), iid(0), PcOp::Const { val: PcConst::Int(0) }, vid(1)) // init
        .inst(blk(0), iid(1), PcOp::Const { val: PcConst::Int(bound) }, vid(2)) // bound
        .inst(blk(0), iid(2), PcOp::Const { val: PcConst::Int(1) }, vid(3)) // step
        .term(blk(0), Terminator::Jump { target: blk(1) })
        .block(blk(1), vec![])
        .phi(blk(1), 0, vid(4), vec![(0, vid(1)), (1, vid(5))]) // iv
        .inst(blk(1), iid(3), PcOp::Lt { a: vid(4), b: vid(2) }, vid(6)) // guard
        .term(
            blk(1),
            Terminator::CondBranch { cond: vid(6), then: blk(2), r#else: blk(3) },
        )
        .block(blk(2), vec![])
        .inst(blk(2), iid(4), PcOp::Add { a: vid(4), b: vid(3) }, vid(5)) // inc
        .inst(blk(2), iid(5), PcOp::LoadElem { arr: vid(7), idx: vid(4) }, vid(8))
        .term(blk(2), Terminator::Jump { target: blk(1) })
        .block(blk(3), vec![])
        .term(blk(3), Terminator::Return { value: Some(vid(8)) })
        .build()
}

// ---------------------------------------------------------------------------
// 1. Replayable: every produced fact survives independent re-derivation
// ---------------------------------------------------------------------------

#[test]
fn op_and_constant_facts_survive_the_landed_checkers() {
    let (f, model) = kitchen_sink();
    let facts = FactProducer::new(&f, model).produce();
    assert!(!facts.is_empty(), "the producer established nothing");
    let r = Replay::new(&f);
    for pf in &facts {
        replay(&r, pf).unwrap_or_else(|e| panic!("fact {:?} failed replay: {}", pf.fact, e));
    }
    // Fact ids are dense and never reused.
    for (i, pf) in facts.iter().enumerate() {
        assert_eq!(pf.id, jx_ir::ir::facts::grammar::FactId(i as u64));
    }
}

#[test]
fn loop_bound_facts_survive_independent_replay() {
    let f = counted_loop(10);
    let facts = FactProducer::new(&f, ObjectModel::new()).produce();
    let loops: Vec<&ProducedFact> = facts
        .iter()
        .filter(|pf| matches!(pf.witness, FactWitness::LoopBound { .. }))
        .collect();
    assert_eq!(loops.len(), 3, "IV should get ExactInteger/IntRange/InBounds");
    let r = Replay::new(&f);
    for pf in &loops {
        replay(&r, pf).unwrap_or_else(|e| panic!("loop fact {:?} failed replay: {}", pf.fact, e));
    }
    // The interval is the loop's real extent: iv visits 0..=9.
    let iv_range = facts
        .iter()
        .find(|pf| {
            matches!(pf.fact, jx_ir::ir::facts::grammar::Fact::IntRange(..))
                && matches!(pf.witness, FactWitness::LoopBound { .. })
        })
        .expect("an IntRange fact for the induction variable");
    assert_eq!(claimed_interval(&iv_range.fact), Some((0, 9)));
}

#[test]
fn falling_loop_is_bounded_too() {
    // `for (i = 9; i > 0; i -= 1)` — a falling IV with a falling guard.
    let f = FnBuilder::new(blk(0))
        .inst(blk(0), iid(0), PcOp::Const { val: PcConst::Int(9) }, vid(1))
        .inst(blk(0), iid(1), PcOp::Const { val: PcConst::Int(0) }, vid(2))
        .inst(blk(0), iid(2), PcOp::Const { val: PcConst::Int(1) }, vid(3))
        .term(blk(0), Terminator::Jump { target: blk(1) })
        .block(blk(1), vec![])
        .phi(blk(1), 0, vid(4), vec![(0, vid(1)), (1, vid(5))])
        .inst(blk(1), iid(3), PcOp::Gt { a: vid(4), b: vid(2) }, vid(6))
        .term(
            blk(1),
            Terminator::CondBranch { cond: vid(6), then: blk(2), r#else: blk(3) },
        )
        .block(blk(2), vec![])
        .inst(blk(2), iid(4), PcOp::Sub { a: vid(4), b: vid(3) }, vid(5))
        .term(blk(2), Terminator::Jump { target: blk(1) })
        .block(blk(3), vec![])
        .term(blk(3), Terminator::Return { value: Some(vid(4)) })
        .build();
    let facts = FactProducer::new(&f, ObjectModel::new()).produce();
    let r = Replay::new(&f);
    let mut ranges = 0;
    for pf in &facts {
        if matches!(pf.witness, FactWitness::LoopBound { .. }) {
            replay(&r, pf).unwrap_or_else(|e| panic!("falling loop fact failed: {}", e));
            if matches!(pf.fact, jx_ir::ir::facts::grammar::Fact::IntRange(..)) {
                // iv visits 9,8,...,1 — never 0.
                assert_eq!(claimed_interval(&pf.fact), Some((1, 9)));
                ranges += 1;
            }
        }
    }
    assert_eq!(ranges, 1);
}

// ---------------------------------------------------------------------------
// 2. Not over-admitting
// ---------------------------------------------------------------------------

#[test]
fn forged_loop_witness_is_rejected() {
    let f = counted_loop(10);
    let facts = FactProducer::new(&f, ObjectModel::new()).produce();
    let r = Replay::new(&f);
    // Tamper with the witness: claim the guard bound is 4, not 10. The
    // payload still says [0, 9]; the re-grounding must catch the lie.
    let genuine = facts
        .iter()
        .find(|pf| {
            matches!(pf.fact, jx_ir::ir::facts::grammar::Fact::IntRange(..))
                && matches!(pf.witness, FactWitness::LoopBound { .. })
        })
        .expect("an IntRange fact for the induction variable")
        .clone();
    let mut forged = genuine.clone();
    if let FactWitness::LoopBound { header, iv, init, step, bound, inclusive } = genuine.witness {
        assert_eq!(bound, 10);
        forged.witness = FactWitness::LoopBound { header, iv, init, step, bound: 4, inclusive };
    } else {
        unreachable!("the IntRange fact carries a loop witness");
    }
    let err = replay(&r, &forged).expect_err("a forged bound must be rejected");
    assert!(
        err.contains("contradict the IR") || err.contains("not the re-derived"),
        "unexpected rejection reason: {}",
        err
    );
    // The untampered fact still replays.
    for pf in &facts {
        if matches!(pf.witness, FactWitness::LoopBound { .. }) {
            replay(&r, pf).expect("the genuine fact must replay");
        }
    }
}

#[test]
fn forged_defining_op_witness_is_rejected() {
    // A function with both an allocation and a load: repointing an
    // allocation's witness at the load must fail the independent checker.
    let f = FnBuilder::new(blk(0))
        .inst(blk(0), iid(0), PcOp::Alloc { size: vid(9) }, vid(10))
        .inst(blk(0), iid(1), PcOp::Load { addr: vid(10), offset: 0 }, vid(11))
        .term(blk(0), Terminator::Return { value: Some(vid(10)) })
        .build();
    let model = ObjectModel::new().with_shape(vid(10), ShapeId(42));
    let facts = FactProducer::new(&f, model).produce();
    let r = Replay::new(&f);
    for pf in &facts {
        replay(&r, pf).expect("genuine allocation facts must replay");
        let mut forged = pf.clone();
        forged.witness = FactWitness::DefiningOp { inst: iid(1) }; // the Load
        assert!(
            replay(&r, &forged).is_err(),
            "witness repointed at a Load must be rejected for {:?}",
            pf.fact
        );
    }
}

#[test]
fn stale_fact_after_mutation_is_rejected() {
    let (f, model) = kitchen_sink();
    let facts = FactProducer::new(&f, model).produce();
    // The IR moves: the allocation is replaced by a load (a rewrite the
    // producer never saw). Every object fact about v10 is now stale.
    let mut mutated = f.clone();
    mutated
        .value_defs
        .insert(vid(10), ValueDefinition::Instruction(iid(13))); // the Load
    let r = Replay::new(&mutated);
    let mut checked = 0;
    for pf in &facts {
        let subject = match pf.fact {
            jx_ir::ir::facts::grammar::Fact::NonNull(v)
            | jx_ir::ir::facts::grammar::Fact::ValueType(v, _)
            | jx_ir::ir::facts::grammar::Fact::ShapeFact(v, _)
            | jx_ir::ir::facts::grammar::Fact::OwnDataProperty(v, _)
            | jx_ir::ir::facts::grammar::Fact::PrototypeFact(v, _)
            | jx_ir::ir::facts::grammar::Fact::ExactInteger(v)
            | jx_ir::ir::facts::grammar::Fact::IntRange(v, _, _)
            | jx_ir::ir::facts::grammar::Fact::InBounds(v, _, _) => v,
            _ => continue,
        };
        if subject != vid(10) {
            continue;
        }
        checked += 1;
        assert!(
            check_fact(&pf.fact, &r.ctx()).is_err(),
            "stale fact {:?} survived the mutation",
            pf.fact
        );
    }
    assert!(checked >= 5, "expected the object families to go stale");

    // A constant changes under a recorded range: 5 becomes 50.
    let mut mutated_const = f.clone();
    mutated_const.insts.insert(
        iid(2),
        PcOp::Const { val: PcConst::Int(50) },
    );
    let rc = Replay::new(&mutated_const);
    let stale = facts
        .iter()
        .find(|pf| matches!(&pf.fact, jx_ir::ir::facts::grammar::Fact::IntRange(v, 5, 5) if *v == vid(20)))
        .expect("the producer published IntRange(v20, 5, 5)");
    match check_fact(&stale.fact, &rc.ctx()) {
        Err(jx_ir::ir::facts::witness::WitnessError::Contradicted { .. }) => {}
        other => panic!("a stale constant range must be contradicted, got {:?}", other),
    }
}

#[test]
fn uncovering_and_impossible_claims_are_rejected() {
    // Hand-crafted facts the producer would never emit. Each must be
    // rejected by the landed independent checker.
    let f = FnBuilder::new(blk(0))
        .inst(blk(0), iid(0), PcOp::Const { val: PcConst::Int(5) }, vid(1))
        .inst(blk(0), iid(1), PcOp::Const { val: PcConst::Int(-3) }, vid(2))
        .inst(blk(0), iid(2), PcOp::Const { val: PcConst::Null }, vid(3))
        .inst(blk(0), iid(3), PcOp::Const { val: PcConst::Float(2.5) }, vid(4))
        .inst(blk(0), iid(4), PcOp::Alloc { size: vid(1) }, vid(5))
        .term(blk(0), Terminator::Return { value: Some(vid(1)) })
        .build();
    let r = Replay::new(&f);
    use jx_ir::ir::facts::grammar::Fact;
    let bad: Vec<Fact> = vec![
        Fact::IntRange(vid(1), 6, 6),  // does not cover the constant 5
        Fact::IntRange(vid(1), 7, 6),  // empty range
        Fact::InBounds(vid(1), 0, 0),  // 5 is outside [0, 0]
        Fact::InBounds(vid(2), 0, 10), // a negative index is never in bounds
        Fact::InBounds(vid(2), 0, 0),
        Fact::NonNull(vid(3)),         // null is not non-null
        Fact::ExactInteger(vid(4)),    // 2.5 is not an exact integer
        Fact::ValueType(vid(1), Type::Bool), // an int const is not a bool
        Fact::ShapeFact(vid(1), ShapeId(1)), // a scalar has no shape
        Fact::OwnDataProperty(vid(1), PropertyKey::Static(0)), // not an object
        Fact::OwnDataProperty(vid(5), PropertyKey::Dynamic), // dynamic key
        Fact::PrototypeFact(vid(5), vec![]), // empty chain
    ];
    for fact in &bad {
        assert!(
            check_fact(fact, &r.ctx()).is_err(),
            "the checker accepted an unsound claim: {:?}",
            fact
        );
    }
    // The genuine claims about the same values are accepted, so the
    // rejections above are about the claims, not the fixtures.
    assert!(check_fact(&Fact::IntRange(vid(1), 5, 5), &r.ctx()).is_ok());
    assert!(check_fact(&Fact::InBounds(vid(1), 5, 6), &r.ctx()).is_ok());
    assert!(check_fact(&Fact::ShapeFact(vid(5), ShapeId(9)), &r.ctx()).is_ok());
}

#[test]
fn producer_never_emits_uncovering_ranges() {
    // Over every fixture: a published range/bounds whose subject is an
    // integer constant must contain that constant.
    let (f, model) = kitchen_sink();
    let facts = FactProducer::new(&f, model).produce();
    for pf in &facts {
        let Some((lo, hi)) = claimed_interval(&pf.fact) else {
            continue;
        };
        let subject = match pf.fact {
            jx_ir::ir::facts::grammar::Fact::IntRange(v, _, _)
            | jx_ir::ir::facts::grammar::Fact::InBounds(v, _, _) => v,
            _ => continue,
        };
        if let Some(c) = const_int(&f, subject) {
            assert!(
                c >= lo && c <= hi,
                "published [{}, {}] does not cover the constant {} ({:?})",
                lo,
                hi,
                c,
                pf.fact
            );
        }
    }
}

#[test]
fn unprovable_values_get_no_facts() {
    let (f, model) = kitchen_sink();
    let facts = FactProducer::new(&f, model).produce();
    let subjects: Vec<ValueId> = facts
        .iter()
        .map(|pf| match pf.fact {
            jx_ir::ir::facts::grammar::Fact::NonNull(v)
            | jx_ir::ir::facts::grammar::Fact::ValueType(v, _)
            | jx_ir::ir::facts::grammar::Fact::ExactInteger(v)
            | jx_ir::ir::facts::grammar::Fact::IntRange(v, _, _)
            | jx_ir::ir::facts::grammar::Fact::InBounds(v, _, _)
            | jx_ir::ir::facts::grammar::Fact::ShapeFact(v, _)
            | jx_ir::ir::facts::grammar::Fact::OwnDataProperty(v, _)
            | jx_ir::ir::facts::grammar::Fact::PrototypeFact(v, _) => v,
            _ => ValueId(u32::MAX),
        })
        .collect();
    // v40 param, v41 load, v42 call, v43 get, v25 null, v26 undefined.
    for unprovable in [vid(40), vid(41), vid(42), vid(43), vid(25), vid(26)] {
        assert!(
            !subjects.contains(&unprovable),
            "the producer claimed something about the unprovable value {:?}",
            unprovable
        );
    }
    // Checked arithmetic gets no ExactInteger (the landed checker does not
    // model it — an unprovable fact is absent, never assumed).
    assert!(!facts.iter().any(|pf| matches!(
        &pf.fact,
        jx_ir::ir::facts::grammar::Fact::ExactInteger(v) if *v == vid(31)
    )));
}

#[test]
fn dynamic_keys_and_empty_chains_are_dropped() {
    let f = FnBuilder::new(blk(0))
        .inst(blk(0), iid(0), PcOp::Alloc { size: vid(9) }, vid(10))
        .term(blk(0), Terminator::Return { value: Some(vid(10)) })
        .build();
    let model = ObjectModel::new()
        .with_own_props(vid(10), vec![PropertyKey::Static(0), PropertyKey::Dynamic])
        .with_proto_chain(vid(10), vec![]);
    let facts = FactProducer::new(&f, model).produce();
    assert!(facts.iter().any(|pf| matches!(
        &pf.fact,
        jx_ir::ir::facts::grammar::Fact::OwnDataProperty(v, k)
            if *v == vid(10) && *k == PropertyKey::Static(0)
    )));
    assert!(!facts.iter().any(|pf| matches!(
        &pf.fact,
        jx_ir::ir::facts::grammar::Fact::OwnDataProperty(_, PropertyKey::Dynamic)
    )));
    assert!(!facts.iter().any(|pf| matches!(
        &pf.fact,
        jx_ir::ir::facts::grammar::Fact::PrototypeFact(..)
    )));
}

// ---------------------------------------------------------------------------
// 3. Corpus / kernel coverage measurement (report only — admission is not
//    wired to this producer).
// ---------------------------------------------------------------------------

/// Representative PC-SSA images mirroring the five benchmark kernels and the
/// metal corpus patterns. No source→`PcOp` lowering exists yet (the landed
/// `lower::bytecode_to_pcssa` builds the backend's machine-level
/// `PcssaFunctionView`), so the images are built directly here; the counts
/// are therefore a floor on real coverage, and every fact published over
/// them is independently replayed above.
#[test]
fn corpus_and_kernel_fact_coverage() {
    let mut per_family: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut total = 0usize;
    let mut sites = 0usize;

    let mut measure = |name: &'static str, f: &PcssaFunction, model: ObjectModel| {
        let facts = FactProducer::new(f, model).produce();
        let r = Replay::new(f);
        for pf in &facts {
            replay(&r, pf).unwrap_or_else(|e| panic!("{}: {:?} failed replay: {}", name, pf.fact, e));
            *per_family.entry(family(&pf.fact)).or_default() += 1;
        }
        total += facts.len();
        sites += 1;
        println!("{:24} {:3} facts", name, facts.len());
    };

    // Kernel pattern 1 — counted loop with a constant bound (mandelbrot's
    // i/j/k nests, spectral's power iteration, nbody's advance loop).
    measure("kernel/counted_loop", &counted_loop(8), ObjectModel::new());
    // Kernel pattern 2 — nested counted loops (mandelbrot's j inside r).
    let nested = FnBuilder::new(blk(0))
        .inst(blk(0), iid(0), PcOp::Const { val: PcConst::Int(0) }, vid(1))
        .inst(blk(0), iid(1), PcOp::Const { val: PcConst::Int(6000) }, vid(2))
        .inst(blk(0), iid(2), PcOp::Const { val: PcConst::Int(1) }, vid(3))
        .inst(blk(0), iid(3), PcOp::Const { val: PcConst::Int(8) }, vid(12))
        .term(blk(0), Terminator::Jump { target: blk(1) })
        .block(blk(1), vec![])
        .phi(blk(1), 0, vid(4), vec![(0, vid(1)), (1, vid(5))]) // r
        .inst(blk(1), iid(4), PcOp::Lt { a: vid(4), b: vid(2) }, vid(6))
        .term(blk(1), Terminator::CondBranch { cond: vid(6), then: blk(2), r#else: blk(6) })
        .block(blk(2), vec![])
        .inst(blk(2), iid(5), PcOp::Const { val: PcConst::Int(0) }, vid(7)) // j init
        .inst(blk(2), iid(6), PcOp::Const { val: PcConst::Int(1) }, vid(13)) // j step
        .term(blk(2), Terminator::Jump { target: blk(3) })
        .block(blk(3), vec![])
        .phi(blk(3), 1, vid(8), vec![(0, vid(7)), (1, vid(9))]) // j
        .inst(blk(3), iid(7), PcOp::Lt { a: vid(8), b: vid(12) }, vid(10))
        .term(blk(3), Terminator::CondBranch { cond: vid(10), then: blk(4), r#else: blk(5) })
        .block(blk(4), vec![])
        .inst(blk(4), iid(8), PcOp::Add { a: vid(8), b: vid(13) }, vid(9))
        .term(blk(4), Terminator::Jump { target: blk(3) })
        .block(blk(5), vec![])
        .inst(blk(5), iid(9), PcOp::Add { a: vid(4), b: vid(3) }, vid(5))
        .term(blk(5), Terminator::Jump { target: blk(1) })
        .block(blk(6), vec![])
        .term(blk(6), Terminator::Return { value: Some(vid(4)) })
        .build();
    measure("kernel/nested_loops", &nested, ObjectModel::new());

    // Corpus pattern — an allocation site with registry shape knowledge (the
    // 60-shape metal corpus: object literals with stable own descriptors).
    let (obj_site, obj_model) = kitchen_sink();
    measure("corpus/object_shape_site", &obj_site, obj_model);

    // Corpus pattern — fib's comparison/arithmetic mix (no loop).
    let fib_mix = FnBuilder::new(blk(0))
        .param(vid(1), 0)
        .inst(blk(0), iid(0), PcOp::Const { val: PcConst::Int(2) }, vid(2))
        .inst(blk(0), iid(1), PcOp::Lt { a: vid(1), b: vid(2) }, vid(3))
        .inst(blk(0), iid(2), PcOp::Const { val: PcConst::Int(1) }, vid(4))
        .inst(blk(0), iid(3), PcOp::Sub { a: vid(1), b: vid(4) }, vid(5))
        .inst(blk(0), iid(4), PcOp::Const { val: PcConst::Int(2) }, vid(6))
        .inst(blk(0), iid(5), PcOp::Sub { a: vid(1), b: vid(6) }, vid(7))
        .inst(blk(0), iid(6), PcOp::Add { a: vid(5), b: vid(7) }, vid(8))
        .term(blk(0), Terminator::Return { value: Some(vid(8)) })
        .build();
    measure("kernel/fib_arith_mix", &fib_mix, ObjectModel::new());

    drop(measure); // release the borrows before reporting
    println!("\nfact coverage over {} representative sites:", sites);
    for (fam, n) in &per_family {
        println!("  {:24} {}", fam, n);
    }
    println!("  {:24} {}", "TOTAL", total);

    // The coverage delta: admission previously had NO facts from this
    // producer for any of these sites. The families the T1/T2 admission
    // rules demand must now be established where the IR proves them.
    for needed in [
        "NonNull",
        "ValueType",
        "ExactInteger",
        "IntRange",
        "InBounds",
        "ShapeFact",
        "OwnDataProperty",
        "PrototypeFact",
    ] {
        assert!(
            per_family.get(needed).copied().unwrap_or(0) > 0,
            "family {} was never established over the corpus images",
            needed
        );
    }
    // The loop sites are where the delta concentrates: each counted-loop IV
    // contributes ExactInteger + IntRange + InBounds (3 facts × 3 loops).
    assert!(per_family["IntRange"] >= 3);
    assert!(per_family["InBounds"] >= 3);
    assert!(total >= 30, "expected a substantial fact set, got {}", total);
}