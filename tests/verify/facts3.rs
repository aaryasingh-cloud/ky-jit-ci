//! Induction-variable ranging over the **instruction-form φ** — the gap the
//! T1-mem round pinned as `a_genuine_loop_induction_variable_falls_back_soundly`
//! (tests/verify/t1_mem.rs, read-only).
//!
//! `tests/verify/facts.rs` proves the loop-bound families over the *canonical*
//! φ representation (the block-level `func.phis` registry, operands keyed by
//! `EdgeId`). Real images also carry φ-nodes as **instructions** — a
//! `PcOp::Phi` placed in the header block, which is what the T1 pipeline
//! (`opt::fact_producers`, `opt::t1_mem`) and the pinned T1-mem image emit.
//! The producer used to read only the registry, so a genuine counted loop in
//! that representation got no `IntRange`/`InBounds` and every typed access in
//! it fell back to the generic path. That was sound, and it is what this
//! module closes: the producer now ranges the IV in **both** representations,
//! and a genuine loop's typed accesses get `InBounds`.
//!
//! Three properties are pinned here:
//!
//! 1. **Ranged** — a counted loop whose IV arrives as an instruction-form φ
//!    publishes `ExactInteger` + `IntRange` for the IV and `InBounds` for a
//!    typed access inside the guard, with the half-open `[lo, hi)` payload
//!    (`hi` exclusive) the emitter's unsigned compare needs. The interval is
//!    the tight trip-count-derived one, not the guard bound.
//! 2. **Replayable** — every published fact is re-derived here from its
//!    witness alone: the witness fields are re-grounded against an
//!    independent re-analysis of the IR, the interval is recomputed with
//!    independent `i128` arithmetic, and a simulation oracle enumerates every
//!    value the loop really visits. The landed per-family checkers must never
//!    *contradict* a published claim (they fail closed on φ-nodes).
//! 3. **Not over-admitting** — a forged trip count, a non-constant delta, a
//!    decrementing loop whose interval would go negative, an extent that
//!    escapes `i64`, an access outside the guard, and disagreeing back-edge
//!    operands all get no claim (or are rejected on replay).

use jx_ir::ir::facts::grammar::Fact;
use jx_ir::ir::facts::validity::DominatorTree;
use jx_ir::ir::facts::witness::{check_fact, WitnessContext, WitnessError};
use jx_ir::ir::pcssa::block::{Phi, PhiState, Terminator};
use jx_ir::ir::pcssa::effects::EffectSummary;
use jx_ir::ir::pcssa::facts_producer::{FactProducer, FactWitness, ObjectModel, ProducedFact};
use jx_ir::ir::pcssa::ids::{BlockId, EdgeId, InstId, InternalDefId, ParamId, PhiId, ValueId};
use jx_ir::ir::pcssa::ops::{PcConst, PcOp};
use jx_ir::ir::pcssa::value::ValueDefinition;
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
// fixtures, so the images are built here — the same discipline facts.rs and
// facts2.rs use. Instruction ids are allocated in call order; value ids come
// from `Ids` so a fixture can name the values it needs to refer to.
// ---------------------------------------------------------------------------

struct FnBuilder {
    f: PcssaFunction,
    next_i: u32,
}

impl FnBuilder {
    fn new(entry: BlockId) -> Self {
        Self {
            f: PcssaFunction::new(entry),
            next_i: 0,
        }
    }

    fn block(&mut self, b: BlockId) -> &mut Self {
        self.f.blocks.entry(b).or_default();
        self
    }

    /// An ordinary instruction in `b` whose result is `result`.
    fn inst(&mut self, b: BlockId, op: PcOp, result: ValueId) -> InstId {
        let inst = InstId(self.next_i);
        self.next_i += 1;
        self.f.insts.insert(inst, op);
        self.f.blocks.entry(b).or_default().push(inst);
        self.f
            .value_defs
            .insert(result, ValueDefinition::Instruction(inst));
        inst
    }

    /// The **instruction-form φ**: a `PcOp::Phi` placed in `b`, its result
    /// registered as an instruction definition (the CORRECTION-C discipline
    /// the T1 pipeline's `value_inst` map uses).
    fn phi_inst(&mut self, b: BlockId, result: ValueId, operands: Vec<ValueId>) -> InstId {
        let inst = InstId(self.next_i);
        self.next_i += 1;
        self.f.insts.insert(inst, PcOp::Phi { operands });
        self.f.blocks.entry(b).or_default().push(inst);
        self.f
            .value_defs
            .insert(result, ValueDefinition::Instruction(inst));
        inst
    }

    /// The canonical registry φ (operands keyed by `EdgeId`), for the
    /// both-representations control.
    #[allow(dead_code)]
    fn phi(
        &mut self,
        b: BlockId,
        id: u32,
        result: ValueId,
        operands: Vec<(u32, ValueId)>,
    ) -> &mut Self {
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

    fn param(&mut self, v: ValueId, idx: u32) -> &mut Self {
        self.f
            .value_defs
            .insert(v, ValueDefinition::Parameter(ParamId(idx)));
        self
    }

    fn term(&mut self, b: BlockId, t: Terminator) -> &mut Self {
        self.f.terminators.insert(b, t);
        self
    }

    fn build(self) -> PcssaFunction {
        self.f
    }
}

/// Value-id allocation for a fixture, so the ids it hands out are unique and
/// deterministic.
struct Ids {
    next: u32,
}

impl Ids {
    fn new() -> Self {
        Self { next: 1 }
    }
    fn v(&mut self) -> ValueId {
        let n = self.next;
        self.next += 1;
        ValueId(n)
    }
}

// ---------------------------------------------------------------------------
// The replay harness: the function under check plus the (empty) effect and
// dominator context the landed per-family checkers consult.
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

    fn ctx(&self) -> WitnessContext<'_> {
        WitnessContext::new(self.f, &self.effects, &self.doms)
    }
}

fn subject(fact: &Fact) -> Option<ValueId> {
    fact.subject_value()
}

fn produce(f: &PcssaFunction) -> Vec<ProducedFact> {
    FactProducer::new(f, ObjectModel::new()).produce()
}

fn has_fact(facts: &[ProducedFact], want: &Fact) -> bool {
    facts.iter().any(|pf| &pf.fact == want)
}

fn find_fact<'a>(facts: &'a [ProducedFact], want: &Fact) -> Option<&'a ProducedFact> {
    facts.iter().find(|pf| &pf.fact == want)
}

/// Every `InBounds` payload published for `v`, sorted.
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

/// Every `IntRange` payload published for `v`, sorted.
fn int_ranges_on(facts: &[ProducedFact], v: ValueId) -> Vec<(i64, i64)> {
    let mut out: Vec<(i64, i64)> = facts
        .iter()
        .filter_map(|pf| match pf.fact {
            Fact::IntRange(subj, lo, hi) if subj == v => Some((lo, hi)),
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
// Independent replay — re-derive each claim from its witness alone. Nothing
// here is imported from the producer: the CFG walk, the loop re-analysis and
// the interval arithmetic are all written against the IR directly.
// ---------------------------------------------------------------------------

fn replay(r: &Replay, pf: &ProducedFact) -> Result<(), String> {
    match &pf.witness {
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
            landed_must_not_contradict(r, pf)?;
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
            landed_must_not_contradict(r, pf)?;
            check_fact(&pf.fact, &r.ctx()).map_err(|e| e.to_string())
        }
        FactWitness::LoopBound { .. } => replay_loop_bound(r, pf),
    }
}

/// The landed per-family checkers model constants, not φ-nodes: for a
/// loop-bound claim they must fail closed (`NotWitnessed`) or accept — a
/// `Contradicted`/`Malformed` verdict would mean the IR disproves a claim the
/// producer published, which is exactly what finding F3 forbids.
fn landed_must_not_contradict(r: &Replay, pf: &ProducedFact) -> Result<(), String> {
    match check_fact(&pf.fact, &r.ctx()) {
        Ok(()) => Ok(()),
        Err(WitnessError::NotWitnessed { .. }) => Ok(()),
        Err(e) => Err(format!("the landed checker contradicts the claim: {}", e)),
    }
}

/// The `(lo, hi)` an `IntRange`/`InBounds` payload claims, or `None` for
/// other families.
fn claimed_interval(fact: &Fact) -> Option<(i64, i64)> {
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
/// from any witness. Both φ representations are re-grounded: the block
/// registry and the instruction form.
#[derive(Clone, Copy)]
struct LoopShape {
    init: i64,
    step: i64,
    bound: i64,
    inclusive: bool,
    /// Loop continues while the IV rises toward `bound`.
    upward: bool,
}

/// The operand values of the φ at `header` whose result is `iv`, in either
/// representation. `None` when no such φ exists.
fn phi_operands_of(f: &PcssaFunction, header: BlockId, iv: ValueId) -> Option<Vec<ValueId>> {
    if let Some(phis) = f.phis.get(&header) {
        if let Some(phi) = phis.iter().find(|p| p.result == iv) {
            return Some(phi.operands.values().copied().collect());
        }
    }
    for &inst in f.blocks.get(&header).into_iter().flatten() {
        if let Some(PcOp::Phi { operands }) = f.op(inst) {
            let defines_iv = matches!(
                f.value_defs.get(&iv),
                Some(ValueDefinition::Instruction(i)) if *i == inst
            );
            if defines_iv {
                return Some(operands.clone());
            }
        }
    }
    None
}

fn reground_loop(f: &PcssaFunction, header: BlockId, iv: ValueId) -> Option<LoopShape> {
    if !is_loop_header(f, header) {
        return None;
    }
    let operands = phi_operands_of(f, header, iv)?;
    // The back-edge operand is `iv + step` (or `step + iv`), step a constant;
    // a falling loop's `iv - k` is the negative step `-k`.
    let mut back: Option<ValueId> = None;
    let mut step = 0i64;
    for ov in &operands {
        if back == Some(*ov) {
            continue; // the same back-edge value on another edge: one increment
        }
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
    for ov in &operands {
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

/// The interval the loop shape establishes — computed here with independent
/// `i128` arithmetic (trip count = ceil(span / |step|); the last visited
/// value is the one before the first rejected value).
fn interval_of(s: &LoopShape) -> Option<(i64, i64)> {
    if s.step == 0 {
        return None;
    }
    let (init, step, bound) = (i128::from(s.init), i128::from(s.step), i128::from(s.bound));
    let upward = step > 0;
    // The last value the guard accepts (an exclusive guard rejects the bound).
    let last_accepted = if upward {
        if s.inclusive { bound } else { bound - 1 }
    } else if s.inclusive {
        bound
    } else {
        bound + 1
    };
    let span = if upward {
        last_accepted - init + 1
    } else {
        init - last_accepted + 1
    };
    if span <= 0 {
        return None; // the guard is already false at entry
    }
    let mag = step.abs();
    let trips = span / mag + i128::from(span % mag != 0);
    let end = init + trips * step; // the first value the guard rejects
    let last = end - step; // the final value the header really sees
    let (lo, hi) = if upward { (init, last) } else { (last, init) };
    let lo = i64::try_from(lo).ok()?;
    let hi = i64::try_from(hi).ok()?;
    if lo > hi {
        return None;
    }
    Some((lo, hi))
}

/// The oracle: every value the IV actually holds at the header. The walk runs
/// in `i128` so an extent at the `i64` edge cannot wrap the way a naive
/// `v += step` in `i64` would (that wrap would make a terminating loop look
/// non-terminating, or vice versa).
fn simulate(s: &LoopShape) -> Vec<i64> {
    let mut out = Vec::new();
    let mut v: i128 = i128::from(s.init);
    let step = i128::from(s.step);
    let bound = i128::from(s.bound);
    for _ in 0..100_000 {
        let cont = match (s.upward, s.inclusive) {
            (true, false) => v < bound,
            (true, true) => v <= bound,
            (false, false) => v > bound,
            (false, true) => v >= bound,
        };
        if !cont {
            return out;
        }
        // Every visited value satisfies the guard, so it lies between `init`
        // and `bound` — both `i64` — and the narrowing cannot fail.
        match i64::try_from(v) {
            Ok(x) => out.push(x),
            Err(_) => return vec![0; 100_000], // fail closed: treat as non-terminating
        }
        v += step;
    }
    out // did not terminate within the cap: caller rejects
}

/// Replay a loop-bound fact: re-ground the witness in the IR, recompute the
/// interval, compare against the payload, and check the interval contains
/// every value the loop really visits.
fn replay_loop_bound(r: &Replay, pf: &ProducedFact) -> Result<(), String> {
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
            // The producer publishes the half-open interval [lo, hi): the
            // derived inclusive interval widened by one, `hi` exclusive.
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
    // The landed checker models constants, not φ-nodes: it must fail closed
    // here, never contradict.
    landed_must_not_contradict(r, pf)
}

// ---------------------------------------------------------------------------
// Fixtures — the genuine counted loop, in the instruction-φ representation.
// ---------------------------------------------------------------------------

/// The header guard's comparison, in source form (`iv <op> bound`).
#[derive(Clone, Copy)]
enum Cmp {
    Lt,
    Le,
    Gt,
    Ge,
}

/// One counted loop over a typed array:
///
/// ```text
/// b0: len; buf = AllocArray(len); init; bound; |step|; jump b1
/// b1 (header): iv = φ[init, inc]        ; the instruction-form φ
///              cond = iv <op> bound
///              CondBranch(cond, then = b2, else = b3)
/// b2 (body):   v = TypedArrayLoad(buf, iv)
///              inc = iv + |step|   (step >= 0)
///                  = iv - |step|   (step < 0)
///              jump b1
/// b3:          Return(v)
/// ```
///
/// The access sits in the body — inside the region the header guard covers —
/// which is where a typed access is provably in bounds.
struct LoopSpec {
    /// The buffer's established element count.
    len: i64,
    /// The IV's entry value.
    init: i64,
    /// The IV's per-iteration increment; the sign gives the direction.
    step: i64,
    /// The guard's bound.
    bound: i64,
    /// The guard's comparison.
    cmp: Cmp,
    /// Where the increment's non-IV operand comes from.
    inc: Inc,
    /// Where the IV's entry value comes from.
    entry: Entry,
    /// Emit the increment commuted (`step + iv`).
    commuted: bool,
    /// Emit a negative increment as `iv + (-k)` rather than `iv - k`.
    add_negative: bool,
}

/// The increment's non-IV operand.
#[derive(Clone, Copy)]
enum Inc {
    /// An integer constant.
    Const,
    /// A parameter — a delta the IR cannot pin.
    Param,
}

/// The IV's entry operand.
#[derive(Clone, Copy)]
enum Entry {
    /// The `init` integer constant.
    Const,
    /// A parameter — an entry value the IR cannot pin.
    Param,
}

/// The canonical unit-step rising loop over a `len`-element buffer.
fn genuine_loop(len: i64, bound: i64) -> PcssaFunction {
    counted_loop_inst(LoopSpec {
        len,
        init: 0,
        step: 1,
        bound,
        cmp: Cmp::Lt,
        inc: Inc::Const,
        entry: Entry::Const,
        commuted: false,
        add_negative: false,
    })
}

fn counted_loop_inst(s: LoopSpec) -> PcssaFunction {
    assert_ne!(s.step, i64::MIN, "|step| must be representable");
    let mut b = FnBuilder::new(blk(0));
    let mut ids = Ids::new();
    // b0 — entry.
    let v_len = ids.v();
    b.inst(blk(0), PcOp::Const { val: PcConst::Int(s.len) }, v_len);
    let buf = ids.v();
    b.inst(blk(0), PcOp::AllocArray { len: v_len }, buf);
    let entry_val = match s.entry {
        Entry::Const => {
            let v = ids.v();
            b.inst(blk(0), PcOp::Const { val: PcConst::Int(s.init) }, v);
            v
        }
        Entry::Param => {
            let v = ids.v();
            b.param(v, 0);
            v
        }
    };
    let v_bound = ids.v();
    b.inst(blk(0), PcOp::Const { val: PcConst::Int(s.bound) }, v_bound);
    // The increment's non-IV operand: a constant, or a parameter.
    let delta = match s.inc {
        Inc::Const => {
            let v = ids.v();
            let mag = if s.add_negative && s.step < 0 {
                s.step // `iv + (-k)`: the negative constant itself
            } else {
                s.step.unsigned_abs() as i64
            };
            b.inst(blk(0), PcOp::Const { val: PcConst::Int(mag) }, v);
            v
        }
        Inc::Param => {
            let v = ids.v();
            b.param(v, 1);
            v
        }
    };
    b.term(blk(0), Terminator::Jump { target: blk(1) });
    // b1 — header: the IV arrives as an instruction-form φ.
    let iv = ids.v();
    let inc = ids.v(); // defined in the body, carried on the back edge
    b.phi_inst(blk(1), iv, vec![entry_val, inc]);
    let cond = ids.v();
    let guard = match s.cmp {
        Cmp::Lt => PcOp::Lt { a: iv, b: v_bound },
        Cmp::Le => PcOp::Le { a: iv, b: v_bound },
        Cmp::Gt => PcOp::Gt { a: iv, b: v_bound },
        Cmp::Ge => PcOp::Ge { a: iv, b: v_bound },
    };
    b.inst(blk(1), guard, cond);
    b.term(blk(1), Terminator::CondBranch { cond, then: blk(2), r#else: blk(3) });
    // b2 — body: the typed access, then the increment.
    let loaded = ids.v();
    b.inst(blk(2), PcOp::TypedArrayLoad { arr: buf, idx: iv }, loaded);
    let use_add = s.step >= 0 || s.add_negative;
    let inc_op = if use_add {
        if s.commuted {
            PcOp::Add { a: delta, b: iv }
        } else {
            PcOp::Add { a: iv, b: delta }
        }
    } else if s.commuted {
        // `k - iv` is not an increment of `iv` — the recognition must refuse.
        PcOp::Sub { a: delta, b: iv }
    } else {
        PcOp::Sub { a: iv, b: delta }
    };
    b.inst(blk(2), inc_op, inc);
    b.term(blk(2), Terminator::Jump { target: blk(1) });
    // b3 — exit.
    b.term(blk(3), Terminator::Return { value: Some(loaded) });
    b.build()
}

// ---------------------------------------------------------------------------
// 1. Ranged: a genuine loop's typed access gets InBounds.
// ---------------------------------------------------------------------------

#[test]
fn a_genuine_loop_iv_gets_ranged_and_its_access_gets_in_bounds() {
    // The pinned T1-mem shape, with the access in the body (where the guard
    // covers it): `for (i = 0; i < 16; i++) x = buf[i]` over a 16-element
    // buffer, the IV arriving as an instruction-form φ.
    let f = genuine_loop(16, 16);
    let facts = produce(&f);
    let r = Replay::new(&f);
    replay_all(&r, &facts, "genuine loop");

    // The IV is found: the φ result is the value the load indexes.
    let iv = iv_of(&f);
    assert!(
        has_fact(&facts, &Fact::ExactInteger(iv)),
        "the IV is an exact integer: {:?}",
        facts.iter().map(|p| p.fact.clone()).collect::<Vec<_>>()
    );
    assert_eq!(int_ranges_on(&facts, iv), vec![(0, 15)], "the tight interval");
    assert_eq!(
        in_bounds_on(&facts, iv),
        vec![(0, 16)],
        "the half-open index interval over every value the IV holds"
    );

    // The claim is replayable: the witness re-grounds in the IR.
    let pf = find_fact(&facts, &Fact::InBounds(iv, 0, 16)).expect("the InBounds fact");
    let FactWitness::LoopBound { header, iv: w_iv, init, step, bound, inclusive } = &pf.witness
    else {
        panic!("the InBounds claim carries a loop-bound witness");
    };
    assert_eq!((*init, *step, *bound, *inclusive), (0, 1, 16, false));
    assert!(is_loop_header(&f, *header));
    assert_eq!(*w_iv, iv);
}

/// The φ result of the single loop in a `counted_loop_inst` image: the value
/// the typed load indexes.
fn iv_of(f: &PcssaFunction) -> ValueId {
    for insts in f.blocks.values() {
        for &inst in insts {
            if let Some(PcOp::TypedArrayLoad { idx, .. }) = f.op(inst) {
                return *idx;
            }
        }
    }
    panic!("no typed access in the image");
}

#[test]
fn a_strided_loop_keeps_the_tight_trip_count_interval() {
    // `for (i = 0; i < 11; i += 3)` visits 0, 3, 6, 9 — a bound-derived
    // interval would also admit 10, the trip-count-derived one does not.
    let f = counted_loop_inst(LoopSpec {
        len: 16,
        init: 0,
        step: 3,
        bound: 11,
        cmp: Cmp::Lt,
        inc: Inc::Const,
        entry: Entry::Const,
        commuted: false,
        add_negative: false,
    });
    let facts = produce(&f);
    replay_all(&Replay::new(&f), &facts, "strided loop");
    let iv = iv_of(&f);
    assert_eq!(int_ranges_on(&facts, iv), vec![(0, 9)]);
    assert_eq!(in_bounds_on(&facts, iv), vec![(0, 10)]);
}

#[test]
fn the_canonical_registry_phi_is_still_ranged() {
    // Control: the same loop with the φ in the block registry (the form
    // facts.rs covers) is ranged exactly as before — the extension adds a
    // representation, it does not move the old one.
    let mut b = FnBuilder::new(blk(0));
    let mut ids = Ids::new();
    let v_len = ids.v();
    b.inst(blk(0), PcOp::Const { val: PcConst::Int(16) }, v_len);
    let buf = ids.v();
    b.inst(blk(0), PcOp::AllocArray { len: v_len }, buf);
    let v_init = ids.v();
    b.inst(blk(0), PcOp::Const { val: PcConst::Int(0) }, v_init);
    let v_bound = ids.v();
    b.inst(blk(0), PcOp::Const { val: PcConst::Int(16) }, v_bound);
    let v_step = ids.v();
    b.inst(blk(0), PcOp::Const { val: PcConst::Int(1) }, v_step);
    b.term(blk(0), Terminator::Jump { target: blk(1) });
    let iv = ids.v();
    let inc = ids.v();
    b.phi(blk(1), 0, iv, vec![(0, v_init), (1, inc)]);
    let cond = ids.v();
    b.inst(blk(1), PcOp::Lt { a: iv, b: v_bound }, cond);
    b.term(blk(1), Terminator::CondBranch { cond, then: blk(2), r#else: blk(3) });
    let loaded = ids.v();
    b.inst(blk(2), PcOp::TypedArrayLoad { arr: buf, idx: iv }, loaded);
    b.inst(blk(2), PcOp::Add { a: iv, b: v_step }, inc);
    b.term(blk(2), Terminator::Jump { target: blk(1) });
    b.term(blk(3), Terminator::Return { value: Some(loaded) });
    let f = b.build();

    let facts = produce(&f);
    replay_all(&Replay::new(&f), &facts, "canonical registry phi");
    assert_eq!(int_ranges_on(&facts, iv), vec![(0, 15)]);
    assert_eq!(in_bounds_on(&facts, iv), vec![(0, 16)]);
}

// ---------------------------------------------------------------------------
// 2. Not over-admitting: forged evidence and unprovable shapes get no claim.
// ---------------------------------------------------------------------------

#[test]
fn a_forged_trip_count_is_rejected() {
    // The witness is the replayable evidence, so a tampered witness is the
    // attack this design exists to stop: the independent re-derivation
    // re-grounds every field against the IR and refuses a claim the witness
    // does not derive.
    let f = genuine_loop(16, 16);
    let facts = produce(&f);
    let r = Replay::new(&f);
    let iv = iv_of(&f);
    let good = find_fact(&facts, &Fact::InBounds(iv, 0, 16))
        .expect("the InBounds fact")
        .clone();
    replay(&r, &good).expect("the true fact replays");

    let FactWitness::LoopBound { header, iv: w_iv, init, step, .. } = good.witness.clone() else {
        unreachable!("the fact carries a loop-bound witness");
    };
    // (a) The bound is shrunk from 16 to 8 — a forged trip count.
    let forged_witness = ProducedFact {
        id: good.id,
        fact: Fact::InBounds(iv, 0, 8),
        witness: FactWitness::LoopBound {
            header,
            iv: w_iv,
            init,
            step,
            bound: 8,
            inclusive: false,
        },
    };
    let err = replay(&r, &forged_witness).expect_err("a shrunken bound must not replay");
    assert!(err.contains("contradict the IR"), "unexpected rejection: {}", err);
    // (b) The entry value is moved off the IR's constant.
    let forged_init = ProducedFact {
        id: good.id,
        fact: Fact::IntRange(iv, 3, 15),
        witness: FactWitness::LoopBound {
            header,
            iv: w_iv,
            init: 3,
            step,
            bound: 16,
            inclusive: false,
        },
    };
    let err = replay(&r, &forged_init).expect_err("a moved init must not replay");
    assert!(err.contains("contradict the IR"), "unexpected rejection: {}", err);
    // (c) The payload is narrowed under a true witness: the claim is not what
    // the witness derives.
    let forged_payload = ProducedFact {
        id: good.id,
        fact: Fact::InBounds(iv, 0, 8),
        witness: good.witness.clone(),
    };
    let err = replay(&r, &forged_payload)
        .expect_err("a payload the witness does not derive must not replay");
    assert!(err.contains("not the derived interval"), "unexpected rejection: {}", err);
    // (d) The payload is widened past the buffer: [0, 17) over 16 elements.
    let forged_wide = ProducedFact {
        id: good.id,
        fact: Fact::InBounds(iv, 0, 17),
        witness: good.witness.clone(),
    };
    assert!(replay(&r, &forged_wide).is_err(), "an over-wide claim must not replay");

    // And the producer itself published none of the forged claims.
    assert!(!has_fact(&facts, &Fact::InBounds(iv, 0, 8)));
    assert!(!has_fact(&facts, &Fact::InBounds(iv, 0, 17)));
    assert!(!has_fact(&facts, &Fact::IntRange(iv, 3, 15)));
}

#[test]
fn a_non_constant_delta_gets_no_claim() {
    // `for (i = 0; i < 16; i += n)` with `n` a parameter: the increment is
    // not a constant, so no interval is derivable — fail closed.
    let f = counted_loop_inst(LoopSpec {
        len: 16,
        init: 0,
        step: 1,
        bound: 16,
        cmp: Cmp::Lt,
        inc: Inc::Param,
        entry: Entry::Const,
        commuted: false,
        add_negative: false,
    });
    let facts = produce(&f);
    replay_all(&Replay::new(&f), &facts, "non-constant delta");
    let iv = iv_of(&f);
    assert!(int_ranges_on(&facts, iv).is_empty(), "an unprovable delta establishes no range");
    assert!(in_bounds_on(&facts, iv).is_empty());
    assert!(!has_fact(&facts, &Fact::ExactInteger(iv)));
}

#[test]
fn a_non_constant_entry_gets_no_claim() {
    // The IV enters at a parameter: unbounded below, so no interval.
    let f = counted_loop_inst(LoopSpec {
        len: 16,
        init: 0,
        step: 1,
        bound: 16,
        cmp: Cmp::Lt,
        inc: Inc::Const,
        entry: Entry::Param,
        commuted: false,
        add_negative: false,
    });
    let facts = produce(&f);
    replay_all(&Replay::new(&f), &facts, "non-constant entry");
    let iv = iv_of(&f);
    assert!(int_ranges_on(&facts, iv).is_empty());
    assert!(in_bounds_on(&facts, iv).is_empty());
    assert!(!has_fact(&facts, &Fact::ExactInteger(iv)));
}

#[test]
fn a_zero_step_gets_no_claim() {
    // `iv + 0` never terminates: not a counted loop.
    let f = counted_loop_inst(LoopSpec {
        len: 16,
        init: 0,
        step: 0,
        bound: 16,
        cmp: Cmp::Lt,
        inc: Inc::Const,
        entry: Entry::Const,
        commuted: false,
        add_negative: false,
    });
    let facts = produce(&f);
    replay_all(&Replay::new(&f), &facts, "zero step");
    let iv = iv_of(&f);
    assert!(int_ranges_on(&facts, iv).is_empty());
    assert!(in_bounds_on(&facts, iv).is_empty());
}

#[test]
fn a_commuted_increment_is_recognized() {
    // `step + iv` is the same increment as `iv + step`.
    let f = counted_loop_inst(LoopSpec {
        len: 16,
        init: 0,
        step: 1,
        bound: 16,
        cmp: Cmp::Lt,
        inc: Inc::Const,
        entry: Entry::Const,
        commuted: true,
        add_negative: false,
    });
    let facts = produce(&f);
    replay_all(&Replay::new(&f), &facts, "commuted increment");
    let iv = iv_of(&f);
    assert_eq!(int_ranges_on(&facts, iv), vec![(0, 15)]);
    assert_eq!(in_bounds_on(&facts, iv), vec![(0, 16)]);
}

#[test]
fn a_negative_constant_increment_is_recognized() {
    // A falling loop written `iv + (-1)` rather than `iv - 1`.
    let f = counted_loop_inst(LoopSpec {
        len: 16,
        init: 15,
        step: -1,
        bound: 0,
        cmp: Cmp::Ge,
        inc: Inc::Const,
        entry: Entry::Const,
        commuted: false,
        add_negative: true,
    });
    let facts = produce(&f);
    replay_all(&Replay::new(&f), &facts, "negative constant increment");
    let iv = iv_of(&f);
    assert_eq!(int_ranges_on(&facts, iv), vec![(0, 15)]);
    assert_eq!(in_bounds_on(&facts, iv), vec![(0, 16)]);
}

#[test]
fn k_minus_iv_is_not_an_increment() {
    // `k - iv` is not an increment of `iv` (it falls while `iv` rises), so a
    // falling loop written that way establishes nothing.
    let f = counted_loop_inst(LoopSpec {
        len: 16,
        init: 15,
        step: -1,
        bound: 0,
        cmp: Cmp::Ge,
        inc: Inc::Const,
        entry: Entry::Const,
        commuted: true,
        add_negative: false,
    });
    let facts = produce(&f);
    replay_all(&Replay::new(&f), &facts, "k - iv");
    let iv = iv_of(&f);
    assert!(int_ranges_on(&facts, iv).is_empty());
    assert!(in_bounds_on(&facts, iv).is_empty());
}

// ---------------------------------------------------------------------------
// 3. Decrementing loops: ranged when the interval stays a valid index range.
// ---------------------------------------------------------------------------

#[test]
fn a_decrementing_loop_is_ranged_when_its_interval_stays_non_negative() {
    // `for (i = 15; i >= 0; i--) x = buf[i]` over 16 elements: the falling IV
    // visits 15..0, so [0, 16) is the half-open index interval.
    let f = counted_loop_inst(LoopSpec {
        len: 16,
        init: 15,
        step: -1,
        bound: 0,
        cmp: Cmp::Ge,
        inc: Inc::Const,
        entry: Entry::Const,
        commuted: false,
        add_negative: false,
    });
    let facts = produce(&f);
    replay_all(&Replay::new(&f), &facts, "decrementing loop");
    let iv = iv_of(&f);
    assert_eq!(int_ranges_on(&facts, iv), vec![(0, 15)]);
    assert_eq!(in_bounds_on(&facts, iv), vec![(0, 16)]);
}

#[test]
fn a_decrementing_loop_into_negative_indices_gets_no_in_bounds() {
    // `for (i = 0; i > -5; i--)` visits 0..-4: the interval is real, but it
    // reaches a negative index, and the emitter traps on the unsigned
    // `index >= length` compare — so no InBounds claim is published.
    let f = counted_loop_inst(LoopSpec {
        len: 16,
        init: 0,
        step: -1,
        bound: -5,
        cmp: Cmp::Gt,
        inc: Inc::Const,
        entry: Entry::Const,
        commuted: false,
        add_negative: false,
    });
    let facts = produce(&f);
    replay_all(&Replay::new(&f), &facts, "decrementing into negatives");
    let iv = iv_of(&f);
    assert_eq!(int_ranges_on(&facts, iv), vec![(-4, 0)], "the interval is still published");
    assert!(in_bounds_on(&facts, iv).is_empty(), "but it is not an index interval");
}

#[test]
fn a_step_against_the_guard_direction_gets_no_claim() {
    // A falling step under a rising guard never terminates: no finite
    // interval is sound, so nothing is published.
    let f = counted_loop_inst(LoopSpec {
        len: 16,
        init: 0,
        step: -1,
        bound: 10,
        cmp: Cmp::Lt,
        inc: Inc::Const,
        entry: Entry::Const,
        commuted: false,
        add_negative: false,
    });
    let facts = produce(&f);
    replay_all(&Replay::new(&f), &facts, "step against the guard");
    let iv = iv_of(&f);
    assert!(int_ranges_on(&facts, iv).is_empty());
    assert!(in_bounds_on(&facts, iv).is_empty());
    assert!(!has_fact(&facts, &Fact::ExactInteger(iv)));
}

// ---------------------------------------------------------------------------
// 4. Extent arithmetic at the i64 edge: i128 throughout, never a wrap.
// ---------------------------------------------------------------------------

#[test]
fn an_extent_at_the_i64_edge_is_derived_without_wrapping() {
    // `for (i = MAX-3; i < MAX; i += 2)` visits MAX-3 and MAX-1. The exit
    // value `init + trips * step` is `MAX + 1` — it escapes i64, and the
    // i128 arithmetic carries it without wrapping (a naive i64 sum would
    // wrap to `MIN + 2` and publish a lie).
    let f = counted_loop_inst(LoopSpec {
        len: 16,
        init: i64::MAX - 3,
        step: 2,
        bound: i64::MAX,
        cmp: Cmp::Lt,
        inc: Inc::Const,
        entry: Entry::Const,
        commuted: false,
        add_negative: false,
    });
    let facts = produce(&f);
    replay_all(&Replay::new(&f), &facts, "i64 edge, rising");
    let iv = iv_of(&f);
    assert_eq!(int_ranges_on(&facts, iv), vec![(i64::MAX - 3, i64::MAX - 1)]);
    assert_eq!(
        in_bounds_on(&facts, iv),
        vec![(i64::MAX as u64 - 3, i64::MAX as u64)],
        "the half-open widening of the top interval still fits u64"
    );

    // The mirror at the bottom edge: `for (i = MIN+3; i > MIN; i -= 2)`
    // visits MIN+3 and MIN+1.
    let f = counted_loop_inst(LoopSpec {
        len: 16,
        init: i64::MIN + 3,
        step: -2,
        bound: i64::MIN,
        cmp: Cmp::Gt,
        inc: Inc::Const,
        entry: Entry::Const,
        commuted: false,
        add_negative: false,
    });
    let facts = produce(&f);
    replay_all(&Replay::new(&f), &facts, "i64 edge, falling");
    let iv = iv_of(&f);
    assert_eq!(int_ranges_on(&facts, iv), vec![(i64::MIN + 1, i64::MIN + 3)]);
    assert!(
        in_bounds_on(&facts, iv).is_empty(),
        "a negative lower bound is never an index interval"
    );
}

#[test]
fn a_guard_already_false_at_entry_gets_no_claim() {
    // The body never runs, so the only value the φ holds is the unvisited
    // entry value — the analysis refuses to publish an extent for it.
    for (init, bound, cmp) in [(10, 5, Cmp::Lt), (0, i64::MIN, Cmp::Lt), (5, 10, Cmp::Gt)] {
        let f = counted_loop_inst(LoopSpec {
            len: 16,
            init,
            step: 1,
            bound,
            cmp,
            inc: Inc::Const,
            entry: Entry::Const,
            commuted: false,
            add_negative: false,
        });
        let facts = produce(&f);
        replay_all(&Replay::new(&f), &facts, "guard false at entry");
        let iv = iv_of(&f);
        assert!(
            int_ranges_on(&facts, iv).is_empty(),
            "init={} bound={}: no extent is publishable",
            init,
            bound,
        );
        assert!(in_bounds_on(&facts, iv).is_empty());
    }
}

// ---------------------------------------------------------------------------
// 5. The access must sit where the guard has been shown to hold.
// ---------------------------------------------------------------------------

/// The pinned T1-mem image shape — the φ as an instruction, the typed access
/// **in the header**, before the guard is evaluated. The IV is a counted
/// loop's induction variable, so it is ranged; the claim is the
/// header-region one (every value the IV holds *at the header*), and the
/// site-gated typed-array pass adds no second claim beside it.
#[test]
fn the_pinned_t1_mem_image_ranges_its_iv() {
    let mut b = FnBuilder::new(blk(0));
    let mut ids = Ids::new();
    let v_len = ids.v();
    b.inst(blk(0), PcOp::Const { val: PcConst::Int(16) }, v_len);
    let buf = ids.v();
    b.inst(blk(0), PcOp::AllocArray { len: v_len }, buf);
    let v_init = ids.v();
    b.inst(blk(0), PcOp::Const { val: PcConst::Int(0) }, v_init);
    let v_bound = ids.v();
    b.inst(blk(0), PcOp::Const { val: PcConst::Int(16) }, v_bound);
    let v_step = ids.v();
    b.inst(blk(0), PcOp::Const { val: PcConst::Int(1) }, v_step);
    b.term(blk(0), Terminator::Jump { target: blk(1) });
    // b1 (header): the φ, then the access, then the guard.
    let iv = ids.v();
    let inc = ids.v();
    b.phi_inst(blk(1), iv, vec![v_init, inc]);
    let loaded = ids.v();
    b.inst(blk(1), PcOp::TypedArrayLoad { arr: buf, idx: iv }, loaded);
    let cond = ids.v();
    b.inst(blk(1), PcOp::Lt { a: iv, b: v_bound }, cond);
    b.term(blk(1), Terminator::CondBranch { cond, then: blk(2), r#else: blk(3) });
    // b2 (latch): the increment only.
    b.inst(blk(2), PcOp::Add { a: iv, b: v_step }, inc);
    b.term(blk(2), Terminator::Jump { target: blk(1) });
    b.term(blk(3), Terminator::Return { value: Some(loaded) });
    let f = b.build();

    let facts = produce(&f);
    replay_all(&Replay::new(&f), &facts, "access in the header");
    // The IV is ranged: the loop is a counted loop whichever block the
    // access sits in.
    assert!(has_fact(&facts, &Fact::ExactInteger(iv)));
    assert_eq!(int_ranges_on(&facts, iv), vec![(0, 15)]);
    assert_eq!(
        in_bounds_on(&facts, iv),
        vec![(0, 16)],
        "exactly one index claim — the header-region interval; the site-gated \
         pass publishes no second claim beside it"
    );
}

/// The access sits **after** the loop, where the IV holds the exit value. The
/// interval is never widened to cover such a use: the claim stays the
/// header-region one, and no payload reaching the exit value is published.
#[test]
fn an_out_of_guard_use_never_widens_the_interval() {
    let mut b = FnBuilder::new(blk(0));
    let mut ids = Ids::new();
    let v_len = ids.v();
    b.inst(blk(0), PcOp::Const { val: PcConst::Int(16) }, v_len);
    let buf = ids.v();
    b.inst(blk(0), PcOp::AllocArray { len: v_len }, buf);
    let v_init = ids.v();
    b.inst(blk(0), PcOp::Const { val: PcConst::Int(0) }, v_init);
    let v_bound = ids.v();
    b.inst(blk(0), PcOp::Const { val: PcConst::Int(16) }, v_bound);
    let v_step = ids.v();
    b.inst(blk(0), PcOp::Const { val: PcConst::Int(1) }, v_step);
    b.term(blk(0), Terminator::Jump { target: blk(1) });
    let iv = ids.v();
    let inc = ids.v();
    b.phi_inst(blk(1), iv, vec![v_init, inc]);
    let cond = ids.v();
    b.inst(blk(1), PcOp::Lt { a: iv, b: v_bound }, cond);
    b.term(blk(1), Terminator::CondBranch { cond, then: blk(2), r#else: blk(3) });
    let loaded = ids.v();
    b.inst(blk(2), PcOp::TypedArrayLoad { arr: buf, idx: iv }, loaded);
    b.inst(blk(2), PcOp::Add { a: iv, b: v_step }, inc);
    b.term(blk(2), Terminator::Jump { target: blk(1) });
    // b3 (exit): one more access with the IV, now holding the exit value 16.
    let escaped = ids.v();
    b.inst(blk(3), PcOp::TypedArrayLoad { arr: buf, idx: iv }, escaped);
    b.term(blk(3), Terminator::Return { value: Some(escaped) });
    let f = b.build();

    let facts = produce(&f);
    replay_all(&Replay::new(&f), &facts, "access after the loop");
    assert_eq!(int_ranges_on(&facts, iv), vec![(0, 15)]);
    assert_eq!(in_bounds_on(&facts, iv), vec![(0, 16)]);
    assert!(
        !has_fact(&facts, &Fact::IntRange(iv, 0, 16)) && !has_fact(&facts, &Fact::InBounds(iv, 0, 17)),
        "no payload is widened to cover the exit value the post-loop access sees"
    );
}

#[test]
fn an_interval_that_can_reach_the_length_is_never_clipped() {
    // `for (i = 0; i < 20; i++) x = buf[i]` over a 16-element buffer: the
    // interval can reach the length, so the typed-array pass publishes
    // nothing for the site — and never a length-clipped [0, 16) payload it
    // could not replay. The sound loop-interval claim [0, 20) stands (the
    // established length is the consumer's gate, exactly as the landed
    // T1-mem pass enforces it).
    let f = genuine_loop(16, 20);
    let facts = produce(&f);
    replay_all(&Replay::new(&f), &facts, "interval reaching the length");
    let iv = iv_of(&f);
    assert_eq!(int_ranges_on(&facts, iv), vec![(0, 19)], "the range is still published");
    assert_eq!(in_bounds_on(&facts, iv), vec![(0, 20)]);
    assert!(
        !has_fact(&facts, &Fact::InBounds(iv, 0, 16)),
        "a length-clipped payload is unpublishable"
    );
}

// ---------------------------------------------------------------------------
// 6. Back edges: one increment, or none.
// ---------------------------------------------------------------------------

/// Two latch blocks carrying **different** increments (`iv + 1` and `iv + 2`):
/// the visited extent depends on which arm loops back, so no single interval
/// describes it.
#[test]
fn disagreeing_back_edge_increments_get_no_claim() {
    let mut b = FnBuilder::new(blk(0));
    let mut ids = Ids::new();
    let v_len = ids.v();
    b.inst(blk(0), PcOp::Const { val: PcConst::Int(16) }, v_len);
    let buf = ids.v();
    b.inst(blk(0), PcOp::AllocArray { len: v_len }, buf);
    let v_init = ids.v();
    b.inst(blk(0), PcOp::Const { val: PcConst::Int(0) }, v_init);
    let v_bound = ids.v();
    b.inst(blk(0), PcOp::Const { val: PcConst::Int(8) }, v_bound);
    let k1 = ids.v();
    b.inst(blk(0), PcOp::Const { val: PcConst::Int(1) }, k1);
    let k2 = ids.v();
    b.inst(blk(0), PcOp::Const { val: PcConst::Int(2) }, k2);
    b.term(blk(0), Terminator::Jump { target: blk(1) });
    // b1 (header): three operands — the entry value and two increments.
    let iv = ids.v();
    let inc1 = ids.v();
    let inc2 = ids.v();
    b.phi_inst(blk(1), iv, vec![v_init, inc1, inc2]);
    let cond = ids.v();
    b.inst(blk(1), PcOp::Lt { a: iv, b: v_bound }, cond);
    b.term(blk(1), Terminator::CondBranch { cond, then: blk(2), r#else: blk(4) });
    // b2: the access (inside the guard region), then arm one computes iv + 1
    // and either loops back or falls through to arm two.
    let loaded = ids.v();
    b.inst(blk(2), PcOp::TypedArrayLoad { arr: buf, idx: iv }, loaded);
    b.inst(blk(2), PcOp::Add { a: iv, b: k1 }, inc1);
    let arm = ids.v();
    b.inst(blk(2), PcOp::Const { val: PcConst::Bool(true) }, arm);
    b.term(blk(2), Terminator::CondBranch { cond: arm, then: blk(3), r#else: blk(5) });
    // b3: back edge one.
    b.term(blk(3), Terminator::Jump { target: blk(1) });
    // b5: arm two computes iv + 2 and loops back — back edge two.
    b.inst(blk(5), PcOp::Add { a: iv, b: k2 }, inc2);
    b.term(blk(5), Terminator::Jump { target: blk(1) });
    b.term(blk(4), Terminator::Return { value: Some(loaded) });
    let f = b.build();

    let facts = produce(&f);
    replay_all(&Replay::new(&f), &facts, "disagreeing back edges");
    assert!(int_ranges_on(&facts, iv).is_empty(), "two increments: no interval");
    assert!(in_bounds_on(&facts, iv).is_empty());
}

/// A diamond whose arms both fall through to **one** hoisted `iv + step`: two
/// back edges carrying the same value are one increment, so the loop is
/// admitted.
#[test]
fn agreeing_back_edge_increments_are_one_increment() {
    let mut b = FnBuilder::new(blk(0));
    let mut ids = Ids::new();
    let v_len = ids.v();
    b.inst(blk(0), PcOp::Const { val: PcConst::Int(16) }, v_len);
    let buf = ids.v();
    b.inst(blk(0), PcOp::AllocArray { len: v_len }, buf);
    let v_init = ids.v();
    b.inst(blk(0), PcOp::Const { val: PcConst::Int(0) }, v_init);
    let v_bound = ids.v();
    b.inst(blk(0), PcOp::Const { val: PcConst::Int(8) }, v_bound);
    let v_step = ids.v();
    b.inst(blk(0), PcOp::Const { val: PcConst::Int(1) }, v_step);
    b.term(blk(0), Terminator::Jump { target: blk(1) });
    // b1 (header): the entry value and the SAME increment on both back edges.
    let iv = ids.v();
    let inc = ids.v();
    b.phi_inst(blk(1), iv, vec![v_init, inc, inc]);
    let cond = ids.v();
    b.inst(blk(1), PcOp::Lt { a: iv, b: v_bound }, cond);
    b.term(blk(1), Terminator::CondBranch { cond, then: blk(2), r#else: blk(4) });
    // b2: the access, the hoisted increment, then a diamond whose arms both
    // loop back carrying that one increment.
    let loaded = ids.v();
    b.inst(blk(2), PcOp::TypedArrayLoad { arr: buf, idx: iv }, loaded);
    b.inst(blk(2), PcOp::Add { a: iv, b: v_step }, inc);
    let arm = ids.v();
    b.inst(blk(2), PcOp::Const { val: PcConst::Bool(true) }, arm);
    b.term(blk(2), Terminator::CondBranch { cond: arm, then: blk(3), r#else: blk(5) });
    b.term(blk(3), Terminator::Jump { target: blk(1) });
    b.term(blk(5), Terminator::Jump { target: blk(1) });
    b.term(blk(4), Terminator::Return { value: Some(loaded) });
    let f = b.build();

    let facts = produce(&f);
    replay_all(&Replay::new(&f), &facts, "agreeing back edges");
    assert_eq!(int_ranges_on(&facts, iv), vec![(0, 7)]);
    assert_eq!(in_bounds_on(&facts, iv), vec![(0, 8)]);
}

/// Two entry edges carrying **different** constants (a pre-header diamond
/// entering at 0 and at 5): the visited extent depends on which edge was
/// taken, so no single `init` describes it.
#[test]
fn two_entry_constants_get_no_claim() {
    let mut b = FnBuilder::new(blk(0));
    let mut ids = Ids::new();
    let v_len = ids.v();
    b.inst(blk(0), PcOp::Const { val: PcConst::Int(16) }, v_len);
    let buf = ids.v();
    b.inst(blk(0), PcOp::AllocArray { len: v_len }, buf);
    let c0 = ids.v();
    b.inst(blk(0), PcOp::Const { val: PcConst::Int(0) }, c0);
    let c5 = ids.v();
    b.inst(blk(0), PcOp::Const { val: PcConst::Int(5) }, c5);
    let v_bound = ids.v();
    b.inst(blk(0), PcOp::Const { val: PcConst::Int(8) }, v_bound);
    let v_step = ids.v();
    b.inst(blk(0), PcOp::Const { val: PcConst::Int(1) }, v_step);
    let arm = ids.v();
    b.inst(blk(0), PcOp::Const { val: PcConst::Bool(true) }, arm);
    b.term(blk(0), Terminator::CondBranch { cond: arm, then: blk(4), r#else: blk(5) });
    b.term(blk(4), Terminator::Jump { target: blk(1) });
    b.term(blk(5), Terminator::Jump { target: blk(1) });
    // b1 (header): two entry constants and one increment.
    let iv = ids.v();
    let inc = ids.v();
    b.phi_inst(blk(1), iv, vec![c0, c5, inc]);
    let cond = ids.v();
    b.inst(blk(1), PcOp::Lt { a: iv, b: v_bound }, cond);
    b.term(blk(1), Terminator::CondBranch { cond, then: blk(2), r#else: blk(3) });
    let loaded = ids.v();
    b.inst(blk(2), PcOp::TypedArrayLoad { arr: buf, idx: iv }, loaded);
    b.inst(blk(2), PcOp::Add { a: iv, b: v_step }, inc);
    b.term(blk(2), Terminator::Jump { target: blk(1) });
    b.term(blk(3), Terminator::Return { value: Some(loaded) });
    let f = b.build();

    let facts = produce(&f);
    replay_all(&Replay::new(&f), &facts, "two entry constants");
    assert!(int_ranges_on(&facts, iv).is_empty(), "two entries: no single init");
    assert!(in_bounds_on(&facts, iv).is_empty());
}

// ---------------------------------------------------------------------------
// 7. Kernel IV coverage — the measurement the T1-mem round asked for: the
//    counted loops of the two array kernels, imaged faithfully in the
//    instruction-φ representation, with every published fact replayed.
//    (No source→`PcOp` lowering exists yet, so the images are hand-built —
//    the same discipline `tests/verify/facts.rs::corpus_and_kernel_fact_coverage`
//    establishes; the counts are a floor on real coverage.)
// ---------------------------------------------------------------------------

/// Every value a typed access in `f` uses as its index, in first-seen order.
fn access_indices(f: &PcssaFunction) -> Vec<ValueId> {
    let mut out: Vec<ValueId> = Vec::new();
    for insts in f.blocks.values() {
        for &inst in insts {
            let idx = match f.op(inst) {
                Some(PcOp::TypedArrayLoad { idx, .. }) | Some(PcOp::TypedArrayStore { idx, .. }) => {
                    Some(*idx)
                }
                _ => None,
            };
            if let Some(idx) = idx {
                if !out.contains(&idx) {
                    out.push(idx);
                }
            }
        }
    }
    out
}

/// The typed-access sites in `f` (one per load/store instruction).
fn access_sites(f: &PcssaFunction) -> usize {
    let mut n = 0usize;
    for insts in f.blocks.values() {
        for &inst in insts {
            if matches!(
                f.op(inst),
                Some(PcOp::TypedArrayLoad { .. }) | Some(PcOp::TypedArrayStore { .. })
            ) {
                n += 1;
            }
        }
    }
    n
}

/// mandelbrot's `r`/`j`/`i` nest (bench/jx/mandelbrot.js), with the grid row
/// stood in by an 8-element buffer so the innermost access is a typed one:
///
/// ```text
/// b0: r=0; REPEAT=6000; buf=AllocArray(8); jump b1
/// b1 (r): r=φ(0, r_inc); if (r < REPEAT) b2 else b9
/// b2:     j=0; H=8; jump b3
/// b3 (j): j=φ(0, j_inc); if (j < H) b4 else b8
/// b4:     i=0; W=8; jump b5
/// b5 (i): i=φ(0, i_inc); if (i < W) b6 else b7
/// b6:     v = buf[i]; i_inc = i + 1; jump b5
/// b7:     j_inc = j + 1; jump b3
/// b8:     r_inc = r + 1; jump b1
/// b9:     Return(v)
/// ```
fn kernel_mandelbrot_nest() -> PcssaFunction {
    let mut b = FnBuilder::new(blk(0));
    let mut ids = Ids::new();
    // b0 — the outer entry.
    let r_init = ids.v();
    b.inst(blk(0), PcOp::Const { val: PcConst::Int(0) }, r_init);
    let repeat = ids.v();
    b.inst(blk(0), PcOp::Const { val: PcConst::Int(6000) }, repeat);
    let r_step = ids.v();
    b.inst(blk(0), PcOp::Const { val: PcConst::Int(1) }, r_step);
    let v_len = ids.v();
    b.inst(blk(0), PcOp::Const { val: PcConst::Int(8) }, v_len);
    let buf = ids.v();
    b.inst(blk(0), PcOp::AllocArray { len: v_len }, buf);
    b.term(blk(0), Terminator::Jump { target: blk(1) });
    // b1 — the r header.
    let r_iv = ids.v();
    let r_inc = ids.v();
    b.phi_inst(blk(1), r_iv, vec![r_init, r_inc]);
    let c = ids.v();
    b.inst(blk(1), PcOp::Lt { a: r_iv, b: repeat }, c);
    b.term(blk(1), Terminator::CondBranch { cond: c, then: blk(2), r#else: blk(9) });
    // b2 — the j pre-header.
    let j_init = ids.v();
    b.inst(blk(2), PcOp::Const { val: PcConst::Int(0) }, j_init);
    let h = ids.v();
    b.inst(blk(2), PcOp::Const { val: PcConst::Int(8) }, h);
    let j_step = ids.v();
    b.inst(blk(2), PcOp::Const { val: PcConst::Int(1) }, j_step);
    b.term(blk(2), Terminator::Jump { target: blk(3) });
    // b3 — the j header.
    let j_iv = ids.v();
    let j_inc = ids.v();
    b.phi_inst(blk(3), j_iv, vec![j_init, j_inc]);
    let c = ids.v();
    b.inst(blk(3), PcOp::Lt { a: j_iv, b: h }, c);
    b.term(blk(3), Terminator::CondBranch { cond: c, then: blk(4), r#else: blk(8) });
    // b4 — the i pre-header.
    let i_init = ids.v();
    b.inst(blk(4), PcOp::Const { val: PcConst::Int(0) }, i_init);
    let w = ids.v();
    b.inst(blk(4), PcOp::Const { val: PcConst::Int(8) }, w);
    let i_step = ids.v();
    b.inst(blk(4), PcOp::Const { val: PcConst::Int(1) }, i_step);
    b.term(blk(4), Terminator::Jump { target: blk(5) });
    // b5 — the i header.
    let i_iv = ids.v();
    let i_inc = ids.v();
    b.phi_inst(blk(5), i_iv, vec![i_init, i_inc]);
    let c = ids.v();
    b.inst(blk(5), PcOp::Lt { a: i_iv, b: w }, c);
    b.term(blk(5), Terminator::CondBranch { cond: c, then: blk(6), r#else: blk(7) });
    // b6 — the i body: the typed access, then the increment.
    let loaded = ids.v();
    b.inst(blk(6), PcOp::TypedArrayLoad { arr: buf, idx: i_iv }, loaded);
    b.inst(blk(6), PcOp::Add { a: i_iv, b: i_step }, i_inc);
    b.term(blk(6), Terminator::Jump { target: blk(5) });
    // b7 — the i exit: the j increment.
    b.inst(blk(7), PcOp::Add { a: j_iv, b: j_step }, j_inc);
    b.term(blk(7), Terminator::Jump { target: blk(3) });
    // b8 — the j exit: the r increment.
    b.inst(blk(8), PcOp::Add { a: r_iv, b: r_step }, r_inc);
    b.term(blk(8), Terminator::Jump { target: blk(1) });
    b.term(blk(9), Terminator::Return { value: Some(loaded) });
    b.build()
}

/// mandelbrot's inner iteration loop, `while (k < MAX_ITER && mag <= 4.0)`,
/// in the shape a short-circuit `&&` lowers to: the header guard is the IV
/// comparison, the escape condition is a second branch inside the body. The
/// IV is bounded by the header guard alone — the loop only ever exits
/// earlier, never later.
fn kernel_mandelbrot_k_loop() -> PcssaFunction {
    let mut b = FnBuilder::new(blk(0));
    let mut ids = Ids::new();
    let k_init = ids.v();
    b.inst(blk(0), PcOp::Const { val: PcConst::Int(0) }, k_init);
    let max_iter = ids.v();
    b.inst(blk(0), PcOp::Const { val: PcConst::Int(1000) }, max_iter);
    let k_step = ids.v();
    b.inst(blk(0), PcOp::Const { val: PcConst::Int(1) }, k_step);
    let zr = ids.v();
    b.param(zr, 0);
    let zi = ids.v();
    b.param(zi, 1);
    b.term(blk(0), Terminator::Jump { target: blk(1) });
    // b1 — the k header: the guard is `k < MAX_ITER`.
    let k_iv = ids.v();
    let k_inc = ids.v();
    b.phi_inst(blk(1), k_iv, vec![k_init, k_inc]);
    let c = ids.v();
    b.inst(blk(1), PcOp::Lt { a: k_iv, b: max_iter }, c);
    b.term(blk(1), Terminator::CondBranch { cond: c, then: blk(2), r#else: blk(4) });
    // b2 — the escape condition, then the body.
    let mag = ids.v();
    b.inst(blk(2), PcOp::Le { a: zr, b: zi }, mag);
    b.term(blk(2), Terminator::CondBranch { cond: mag, then: blk(3), r#else: blk(4) });
    b.inst(blk(3), PcOp::Add { a: k_iv, b: k_step }, k_inc);
    b.term(blk(3), Terminator::Jump { target: blk(1) });
    b.term(blk(4), Terminator::Return { value: Some(k_iv) });
    b.build()
}

/// nbody's inner `j` loop (bench/jx/nbody.js): `while (j < N) { if (i != j)
/// { dx = px[j]; dy = py[j]; dz = pz[j]; ... } j = j + 1 }` over three
/// 5-element buffers. The accesses sit inside the `i != j` arm, which is
/// inside the region the `j < N` guard covers.
fn kernel_nbody_j_loop() -> PcssaFunction {
    let mut b = FnBuilder::new(blk(0));
    let mut ids = Ids::new();
    let j_init = ids.v();
    b.inst(blk(0), PcOp::Const { val: PcConst::Int(0) }, j_init);
    let n = ids.v();
    b.inst(blk(0), PcOp::Const { val: PcConst::Int(5) }, n);
    let j_step = ids.v();
    b.inst(blk(0), PcOp::Const { val: PcConst::Int(1) }, j_step);
    let v_len = ids.v();
    b.inst(blk(0), PcOp::Const { val: PcConst::Int(5) }, v_len);
    let px = ids.v();
    b.inst(blk(0), PcOp::AllocArray { len: v_len }, px);
    let py = ids.v();
    b.inst(blk(0), PcOp::AllocArray { len: v_len }, py);
    let pz = ids.v();
    b.inst(blk(0), PcOp::AllocArray { len: v_len }, pz);
    let i_val = ids.v();
    b.param(i_val, 0);
    b.term(blk(0), Terminator::Jump { target: blk(1) });
    // b1 — the j header.
    let j_iv = ids.v();
    let j_inc = ids.v();
    b.phi_inst(blk(1), j_iv, vec![j_init, j_inc]);
    let c = ids.v();
    b.inst(blk(1), PcOp::Lt { a: j_iv, b: n }, c);
    b.term(blk(1), Terminator::CondBranch { cond: c, then: blk(2), r#else: blk(6) });
    // b2 — the `i != j` arm test.
    let ne = ids.v();
    b.inst(blk(2), PcOp::Ne { a: i_val, b: j_iv }, ne);
    b.term(blk(2), Terminator::CondBranch { cond: ne, then: blk(3), r#else: blk(4) });
    // b3 — the three accesses.
    let dx = ids.v();
    b.inst(blk(3), PcOp::TypedArrayLoad { arr: px, idx: j_iv }, dx);
    let dy = ids.v();
    b.inst(blk(3), PcOp::TypedArrayLoad { arr: py, idx: j_iv }, dy);
    let dz = ids.v();
    b.inst(blk(3), PcOp::TypedArrayLoad { arr: pz, idx: j_iv }, dz);
    b.term(blk(3), Terminator::Jump { target: blk(4) });
    // b4 — the increment, then the back edge.
    b.inst(blk(4), PcOp::Add { a: j_iv, b: j_step }, j_inc);
    b.term(blk(4), Terminator::Jump { target: blk(1) });
    b.term(blk(6), Terminator::Return { value: Some(dx) });
    b.build()
}

/// nbody's trailing `t` loop: `while (t < N) { sum += px[t] + py[t] + pz[t];
/// t = t + 1 }`.
fn kernel_nbody_t_loop() -> PcssaFunction {
    let mut b = FnBuilder::new(blk(0));
    let mut ids = Ids::new();
    let t_init = ids.v();
    b.inst(blk(0), PcOp::Const { val: PcConst::Int(0) }, t_init);
    let n = ids.v();
    b.inst(blk(0), PcOp::Const { val: PcConst::Int(5) }, n);
    let t_step = ids.v();
    b.inst(blk(0), PcOp::Const { val: PcConst::Int(1) }, t_step);
    let v_len = ids.v();
    b.inst(blk(0), PcOp::Const { val: PcConst::Int(5) }, v_len);
    let px = ids.v();
    b.inst(blk(0), PcOp::AllocArray { len: v_len }, px);
    let py = ids.v();
    b.inst(blk(0), PcOp::AllocArray { len: v_len }, py);
    let pz = ids.v();
    b.inst(blk(0), PcOp::AllocArray { len: v_len }, pz);
    b.term(blk(0), Terminator::Jump { target: blk(1) });
    let t_iv = ids.v();
    let t_inc = ids.v();
    b.phi_inst(blk(1), t_iv, vec![t_init, t_inc]);
    let c = ids.v();
    b.inst(blk(1), PcOp::Lt { a: t_iv, b: n }, c);
    b.term(blk(1), Terminator::CondBranch { cond: c, then: blk(2), r#else: blk(3) });
    let a = ids.v();
    b.inst(blk(2), PcOp::TypedArrayLoad { arr: px, idx: t_iv }, a);
    let d = ids.v();
    b.inst(blk(2), PcOp::TypedArrayLoad { arr: py, idx: t_iv }, d);
    let e = ids.v();
    b.inst(blk(2), PcOp::TypedArrayLoad { arr: pz, idx: t_iv }, e);
    b.inst(blk(2), PcOp::Add { a: t_iv, b: t_step }, t_inc);
    b.term(blk(2), Terminator::Jump { target: blk(1) });
    b.term(blk(3), Terminator::Return { value: Some(a) });
    b.build()
}

/// nbody's outer `s` loop: `while (s < steps) { ...; s = s + 1 }` — a counted
/// loop with no typed access of its own.
fn kernel_nbody_s_loop() -> PcssaFunction {
    let mut b = FnBuilder::new(blk(0));
    let mut ids = Ids::new();
    let s_init = ids.v();
    b.inst(blk(0), PcOp::Const { val: PcConst::Int(0) }, s_init);
    let steps = ids.v();
    b.inst(blk(0), PcOp::Const { val: PcConst::Int(2000) }, steps);
    let s_step = ids.v();
    b.inst(blk(0), PcOp::Const { val: PcConst::Int(1) }, s_step);
    b.term(blk(0), Terminator::Jump { target: blk(1) });
    let s_iv = ids.v();
    let s_inc = ids.v();
    b.phi_inst(blk(1), s_iv, vec![s_init, s_inc]);
    let c = ids.v();
    b.inst(blk(1), PcOp::Lt { a: s_iv, b: steps }, c);
    b.term(blk(1), Terminator::CondBranch { cond: c, then: blk(2), r#else: blk(3) });
    b.inst(blk(2), PcOp::Add { a: s_iv, b: s_step }, s_inc);
    b.term(blk(2), Terminator::Jump { target: blk(1) });
    b.term(blk(3), Terminator::Return { value: Some(s_iv) });
    b.build()
}

#[test]
fn kernel_iv_coverage_is_measured_and_every_fact_replays() {
    // (name, image, the IV intervals the producer must range, the InBounds
    // payload every typed-access index must carry).
    let cases: Vec<(&str, PcssaFunction, Vec<(i64, i64)>, Vec<(u64, u64)>)> = vec![
        (
            "mandelbrot/r.j.i nest",
            kernel_mandelbrot_nest(),
            vec![(0, 7), (0, 7), (0, 5999)],
            vec![(0, 8)],
        ),
        ("mandelbrot/k (&& guard)", kernel_mandelbrot_k_loop(), vec![(0, 999)], vec![]),
        ("nbody/j (i != j arm)", kernel_nbody_j_loop(), vec![(0, 4)], vec![(0, 5)]),
        ("nbody/t (sum loop)", kernel_nbody_t_loop(), vec![(0, 4)], vec![(0, 5)]),
        ("nbody/s (steps loop)", kernel_nbody_s_loop(), vec![(0, 1999)], vec![]),
    ];

    let mut ivs_ranged = 0usize;
    let mut access_sites_covered = 0usize;
    for (name, f, want_ranges, want_bounds) in &cases {
        let facts = produce(f);
        // Every published fact — including the constant and allocation
        // families these images also carry — survives independent replay.
        replay_all(&Replay::new(f), &facts, name);

        // The IV intervals, one per loop-bound IntRange fact.
        let mut ranges: Vec<(i64, i64)> = facts
            .iter()
            .filter(|pf| matches!(pf.witness, FactWitness::LoopBound { .. }))
            .filter_map(|pf| match pf.fact {
                Fact::IntRange(_, lo, hi) => Some((lo, hi)),
                _ => None,
            })
            .collect();
        ranges.sort_unstable();
        assert_eq!(&ranges, want_ranges, "{}: the ranged IV intervals", name);

        // Every typed-access index carries the expected InBounds claim.
        let indices = access_indices(f);
        assert_eq!(
            indices.len(),
            want_bounds.len(),
            "{}: one distinct access index per expected claim",
            name
        );
        for idx in &indices {
            assert_eq!(in_bounds_on(&facts, *idx), *want_bounds, "{}: index coverage", name);
        }
        // Every ranged IV is an exact integer too (the third loop-bound
        // family), and every access site is covered by its index's claim.
        let exact = facts
            .iter()
            .filter(|pf| matches!(pf.witness, FactWitness::LoopBound { .. }))
            .filter(|pf| matches!(pf.fact, Fact::ExactInteger(_)))
            .count();
        assert_eq!(exact, ranges.len(), "{}: every ranged IV is an exact integer", name);

        ivs_ranged += ranges.len();
        access_sites_covered += access_sites(f);
        println!(
            "{:26} {:>2} IVs ranged, {:>2} typed-access sites covered",
            name,
            ranges.len(),
            access_sites(f)
        );
    }
    println!(
        "kernel IV coverage: {} induction variables ranged, {} typed-access sites covered",
        ivs_ranged, access_sites_covered
    );
    // The floor this round establishes: every counted loop in both kernels is
    // ranged, and every typed access inside a guard region is covered.
    assert_eq!(ivs_ranged, 7, "r/j/i + k + j + t + s");
    assert_eq!(access_sites_covered, 7, "buf[i] + px/py/pz[j] + px/py/pz[t]");
}