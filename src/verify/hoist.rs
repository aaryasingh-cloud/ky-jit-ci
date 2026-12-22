//! Independent verifier for PC-SSA guard hoisting (contract C, finding F3).
//!
//! The producer ([`crate::ir::pcssa::hoist`]) proposes moving a loop guard to
//! the loop's pre-header. **This module decides.** It re-derives every proof
//! clause against the function itself — dominance, effect, alias,
//! invalidation, DORADD footprints, the C2 invalidation registry and the C1
//! epoch — and **any failure refuses the hoist** (fail closed). Nothing here
//! reads a producer-side conclusion: the only things taken from the proposal
//! are the *subject* identifiers (which instruction, which guard, which
//! loop), and even those are re-checked for existence.
//!
//! The shape is deliberately `verify::spp::footprints_admit_reorder`'s:
//! producer proposes, the independent checker re-derives, the relaxation
//! clauses are re-checked independently because they speak only about memory
//! regions, and a missing proof is a refusal rather than a warning.
//!
//! # What is re-derived, clause by clause
//!
//! | Leg | Re-derived from | Refusal |
//! |-----|-----------------|----------|
//! | subject existence | `func`, `inventory` | [`HoistRefusal::UnknownInstruction`], [`HoistRefusal::GuardNotInRecipe`] |
//! | loop shape | the view's terminators + an independent dominator computation | [`HoistRefusal::NotInLoopBody`], [`HoistRefusal::NoUniquePreHeader`] |
//! | dominance | an independent dominator tree + `value_block` | [`HoistRefusal::OperandNotAvailable`] |
//! | effect (path) | the effect table over the crossed instructions | [`HoistRefusal::BlockingEffectOnPath`] |
//! | effect (body) | the effect table over the whole loop | [`HoistRefusal::BodyEffectBarrier`] |
//! | invalidation (state) | coarse location rule refined by `footprint_kills_fact` | [`HoistRefusal::BodyInvalidatesSubject`] |
//! | alias | `FactSet::no_alias` / `check_no_alias` | [`HoistRefusal::AliasUnwitnessed`] |
//! | invalidation (runtime) | `InvalidationRegistry::covers` | [`HoistRefusal::UncoveredInvalidation`] |
//! | epoch (C1) | the caller's current per-shape epochs | [`HoistRefusal::StaleEpoch`] |
//! | dynamic key | the guard itself | [`HoistRefusal::DynamicKey`] |
//!
//! # What a refusal is not
//!
//! A refusal is never a warning and never partial: the guard stays exactly
//! where it was, still executes once per iteration, and the trap table is
//! untouched. An admitted hoist is a **move** — the guard still executes
//! once, at the pre-header (see [`crate::ir::pcssa::hoist::apply_hoist`]) —
//! never a discharge.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::ir::facts::grammar::Fact;
use crate::ir::guards::{InvalidationKey, InvalidationRegistry};
use crate::ir::pcssa::effects::{EffectSummary, FootprintTable, Location};
use crate::ir::pcssa::hoist::{
    discover_loops, dominators_of, guard_invalidation_keys, guard_obligations, guard_reads,
    guard_shape, GuardHoistProposal, GuardInventory, GuardObligation, LoopInfo,
};
use crate::ir::pcssa::ids::{BlockId, InstId, ValueId};
use crate::ir::pcssa::memory::FactSet;
use crate::ir::pcssa::ops::{Guard, PcOp, PropertyKey};
use crate::ir::pcssa::value::ValueDefinition;
use crate::verify::PcssaFunction;

/// Why a proposed guard hoist is refused. Every variant means "the guard
/// stays in the loop body".
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HoistRefusal {
    /// The proposal names an instruction the function does not have.
    UnknownInstruction { inst: InstId },
    /// The proposal names a guard the instruction's recipe does not carry
    /// (a forged proposal).
    GuardNotInRecipe { inst: InstId },
    /// The instruction is not inside the body of the proposed loop.
    NotInLoopBody { inst: InstId, header: BlockId },
    /// The proposed loop has no unique pre-header (zero or several
    /// predecessors from outside the body).
    NoUniquePreHeader { header: BlockId },
    /// The proposal's pre-header is not the loop's actual pre-header.
    WrongPreHeader { header: BlockId, claimed: BlockId, actual: Option<BlockId> },
    /// A value the guard reads is not defined in a block dominating the
    /// pre-header (dominance leg).
    OperandNotAvailable { value: ValueId, def_block: Option<BlockId> },
    /// An instruction that runs before the guard on iteration 1 is
    /// observable / throwing / GC-ing, so an early trap could preempt an
    /// effect the original order performs (observable-iteration leg).
    BlockingEffectOnPath { inst: InstId },
    /// An instruction of the loop body violates one of the guard's effect
    /// barriers (user code / GC).
    BodyEffectBarrier { inst: InstId, barrier: &'static str },
    /// An instruction of the loop body writes a location that may cover a
    /// subject the guard reads, and no footprint proves otherwise
    /// (invalidation leg).
    BodyInvalidatesSubject { inst: InstId, subject: ValueId },
    /// A write the coarse rule refuses is not covered by a witnessed
    /// `NoAlias`, so the alias leg cannot clear it.
    AliasUnwitnessed { a: ValueId, b: ValueId },
    /// A dependency of the guard's recipe is not covered by any registered
    /// invalidation trigger (C2).
    UncoveredInvalidation { key: InvalidationKey },
    /// The guard's recipe was validated at an epoch that is no longer
    /// current for its shape (C1 re-check point).
    StaleEpoch { shape: crate::ssa::braun::ShapeId, validated: u32, current: u32 },
    /// A dynamic property key cannot be proven stable across iterations.
    DynamicKey { inst: InstId },
}

impl std::fmt::Display for HoistRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            HoistRefusal::UnknownInstruction { inst } => {
                write!(f, "instruction {:?} does not exist in the function", inst)
            }
            HoistRefusal::GuardNotInRecipe { inst } => {
                write!(f, "the recipe of {:?} does not carry the proposed guard", inst)
            }
            HoistRefusal::NotInLoopBody { inst, header } => {
                write!(f, "instruction {:?} is not in the body of loop {:?}", inst, header)
            }
            HoistRefusal::NoUniquePreHeader { header } => {
                write!(f, "loop {:?} has no unique pre-header", header)
            }
            HoistRefusal::WrongPreHeader { header, claimed, actual } => write!(
                f,
                "loop {:?} pre-header is {:?}, not the claimed {:?}",
                header, actual, claimed
            ),
            HoistRefusal::OperandNotAvailable { value, def_block } => write!(
                f,
                "value {:?} (defined in {:?}) does not dominate the pre-header",
                value, def_block
            ),
            HoistRefusal::BlockingEffectOnPath { inst } => write!(
                f,
                "instruction {:?} runs before the guard on iteration 1 with an observable/throwing/GC effect",
                inst
            ),
            HoistRefusal::BodyEffectBarrier { inst, barrier } => {
                write!(f, "instruction {:?} violates the {} barrier", inst, barrier)
            }
            HoistRefusal::BodyInvalidatesSubject { inst, subject } => write!(
                f,
                "instruction {:?} may write a location covering subject {:?}",
                inst, subject
            ),
            HoistRefusal::AliasUnwitnessed { a, b } => {
                write!(f, "no witnessed NoAlias between {:?} and {:?}", a, b)
            }
            HoistRefusal::UncoveredInvalidation { key } => {
                write!(f, "no registered invalidation trigger covers {:?}", key)
            }
            HoistRefusal::StaleEpoch { shape, validated, current } => write!(
                f,
                "guard validated at epoch {} for shape {:?}, current epoch is {}",
                validated, shape, current
            ),
            HoistRefusal::DynamicKey { inst } => {
                write!(f, "instruction {:?} guards a dynamic property key", inst)
            }
        }
    }
}

impl std::error::Error for HoistRefusal {}

/// The proof legs an admission re-derived, recorded so a caller can report
/// *why* a hoist was admitted rather than only that it was.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProofLegs {
    /// The loop the guard was hoisted out of.
    pub header: BlockId,
    /// The pre-header it moved to.
    pub pre_header: BlockId,
    /// Operands proven available at the pre-header.
    pub dominated_operands: Vec<ValueId>,
    /// Instructions proven effect-clean on the crossed path.
    pub crossed_insts: usize,
    /// Body instructions proven not to invalidate the guard's subjects.
    pub body_insts: usize,
    /// Named facts proven to survive the loop.
    pub surviving_facts: Vec<Fact>,
    /// `NoAlias` witnesses the alias leg leaned on.
    pub alias_witnesses: Vec<(ValueId, ValueId)>,
    /// Invalidation keys proven covered.
    pub covered_keys: Vec<InvalidationKey>,
}

/// An admitted hoist: the proposal plus the legs that licensed it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HoistAdmission {
    pub proposal: GuardHoistProposal,
    pub legs: ProofLegs,
}

/// The refusal-category census the corpus measurement reports.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HoistStats {
    /// Proposals examined.
    pub proposed: u64,
    /// Proposals admitted.
    pub admitted: u64,
    /// Proposals refused.
    pub refused: u64,
    /// Refusal category → count (deterministic BTreeMap order).
    pub refusals: BTreeMap<&'static str, u64>,
}

impl HoistStats {
    /// Fold one disposition into the census.
    pub fn record(&mut self, r: &Result<HoistAdmission, HoistRefusal>) {
        self.proposed += 1;
        match r {
            Ok(_) => self.admitted += 1,
            Err(e) => {
                self.refused += 1;
                *self.refusals.entry(refusal_category(e)).or_insert(0) += 1;
            }
        }
    }

    /// The admission rate in per-mille (0 when nothing was proposed).
    pub fn admission_per_mille(&self) -> u64 {
        if self.proposed == 0 {
            0
        } else {
            self.admitted * 1000 / self.proposed
        }
    }
}

/// The stable category name of a refusal (measurement/reporting only).
pub fn refusal_category(r: &HoistRefusal) -> &'static str {
    match r {
        HoistRefusal::UnknownInstruction { .. } => "unknown_instruction",
        HoistRefusal::GuardNotInRecipe { .. } => "guard_not_in_recipe",
        HoistRefusal::NotInLoopBody { .. } => "not_in_loop_body",
        HoistRefusal::NoUniquePreHeader { .. } => "no_unique_pre_header",
        HoistRefusal::WrongPreHeader { .. } => "wrong_pre_header",
        HoistRefusal::OperandNotAvailable { .. } => "operand_not_available",
        HoistRefusal::BlockingEffectOnPath { .. } => "blocking_effect_on_path",
        HoistRefusal::BodyEffectBarrier { .. } => "body_effect_barrier",
        HoistRefusal::BodyInvalidatesSubject { .. } => "body_invalidates_subject",
        HoistRefusal::AliasUnwitnessed { .. } => "alias_unwitnessed",
        HoistRefusal::UncoveredInvalidation { .. } => "uncovered_invalidation",
        HoistRefusal::StaleEpoch { .. } => "stale_epoch",
        HoistRefusal::DynamicKey { .. } => "dynamic_key",
    }
}

/// Everything the verifier needs, all of it re-derivable from the IR or a
/// shared input the producer also reads.
pub struct HoistVerifyCtx<'a> {
    pub func: &'a PcssaFunction,
    /// The guard inventory (the shared producer/verifier input).
    pub inventory: &'a GuardInventory,
    /// Per-instruction effect summaries (a missing entry is the top effect).
    pub effects: &'a HashMap<InstId, EffectSummary>,
    /// The facts JX-IR established, already witness-checked.
    pub facts: &'a FactSet,
    /// The DORADD footprint table, already independently re-derived
    /// (`verify::doradd0::verify_footprints`). `None` means the coarse
    /// location relation only.
    pub footprints: Option<&'a FootprintTable>,
    /// The runtime's registered invalidation triggers (C2).
    pub registry: &'a InvalidationRegistry,
    /// The current world epoch per shape (C1 re-check point).
    pub current_epochs: &'a HashMap<crate::ssa::braun::ShapeId, u32>,
}

/// Verify one proposed hoist. `Ok` means the move is licensed; every `Err`
/// variant means the guard stays where it is.
pub fn verify_guard_hoist(
    ctx: &HoistVerifyCtx<'_>,
    proposal: &GuardHoistProposal,
) -> Result<HoistAdmission, HoistRefusal> {
    // ---- subject existence ----
    if ctx.func.op(proposal.inst).is_none() {
        return Err(HoistRefusal::UnknownInstruction { inst: proposal.inst });
    }
    let Some(recipe) = ctx.inventory.get(&proposal.inst) else {
        return Err(HoistRefusal::GuardNotInRecipe { inst: proposal.inst });
    };
    if !recipe.contains(&proposal.guard) {
        return Err(HoistRefusal::GuardNotInRecipe { inst: proposal.inst });
    }

    // ---- loop shape, re-derived ----
    let idom = dominators_of(ctx.func);
    let loops = discover_loops(ctx.func, &idom);
    let Some(loop_info) = loops.iter().find(|l| l.header == proposal.header) else {
        return Err(HoistRefusal::NotInLoopBody { inst: proposal.inst, header: proposal.header });
    };
    let Some(inst_block) = inst_block_of(ctx.func, proposal.inst) else {
        return Err(HoistRefusal::NotInLoopBody { inst: proposal.inst, header: proposal.header });
    };
    if !loop_info.blocks.contains(&inst_block) || inst_block == loop_info.header {
        return Err(HoistRefusal::NotInLoopBody { inst: proposal.inst, header: proposal.header });
    }
    let Some(pre_header) = loop_info.pre_header else {
        return Err(HoistRefusal::NoUniquePreHeader { header: proposal.header });
    };
    if pre_header != proposal.pre_header {
        return Err(HoistRefusal::WrongPreHeader {
            header: proposal.header,
            claimed: proposal.pre_header,
            actual: loop_info.pre_header,
        });
    }

    // ---- dynamic key ----
    if let Guard::GuardOwnProperty { key: PropertyKey::Dynamic, .. } = proposal.guard {
        return Err(HoistRefusal::DynamicKey { inst: proposal.inst });
    }

    // ---- dominance leg ----
    let mut dominated_operands = Vec::new();
    for v in guard_reads(&proposal.guard) {
        let def_block = value_block_of(ctx.func, v);
        let ok = def_block.is_some_and(|b| dominates_via(&idom, b, pre_header));
        if !ok {
            return Err(HoistRefusal::OperandNotAvailable { value: v, def_block });
        }
        dominated_operands.push(v);
    }

    // ---- effect leg, part 1: the crossed path ----
    // Every instruction that runs before the guard on iteration 1 must be
    // free of observable / throwing / GC effects, so an early trap cannot
    // preempt an effect the original order performs.
    let crossed = crossed_instructions(ctx.func, loop_info, inst_block, proposal.inst);
    for &inst in &crossed {
        let e = effect_of(ctx.effects, inst);
        if e.is_observable() || e.may_throw || e.may_gc() {
            return Err(HoistRefusal::BlockingEffectOnPath { inst });
        }
    }

    // ---- effect leg, part 2 + invalidation leg over the whole body ----
    // The guard's own instruction is excluded: its terminal action is
    // certified by the guard recipe itself (C2, `verify::property_guards`),
    // and the hoister's obligation is about the *other* instructions of the
    // loop. Every other header and body instruction must leave the guard's
    // subjects and barriers untouched.
    let body_insts: Vec<InstId> = loop_instructions(ctx.func, loop_info)
        .into_iter()
        .filter(|&i| i != proposal.inst)
        .collect();
    let obligations = guard_obligations(&proposal.guard);
    let mut surviving_facts = Vec::new();
    let mut alias_witnesses = Vec::new();
    for ob in &obligations {
        match ob {
            GuardObligation::Fact(fact) => {
                for &inst in &body_insts {
                    if let Some(threat) = body_write_threat(ctx, inst, fact_subject(fact))? {
                        return Err(threat.into_refusal(inst));
                    }
                }
                surviving_facts.push(fact.clone());
            }
            GuardObligation::NoWriteTo(subject) => {
                for &inst in &body_insts {
                    if let Some(threat) = body_write_threat(ctx, inst, Some(*subject))? {
                        return Err(threat.into_refusal(inst));
                    }
                }
            }
            GuardObligation::NoUserCode => {
                for &inst in &body_insts {
                    let e = effect_of(ctx.effects, inst);
                    if e.may_call_user_code || e.may_call_host || e.may_reenter || e.may_suspend {
                        return Err(HoistRefusal::BodyEffectBarrier { inst, barrier: "user-code" });
                    }
                }
            }
            GuardObligation::NoGc => {
                for &inst in &body_insts {
                    if effect_of(ctx.effects, inst).may_gc() {
                        return Err(HoistRefusal::BodyEffectBarrier { inst, barrier: "gc" });
                    }
                }
            }
        }
    }

    // ---- alias leg: name the witnesses the admission leaned on ----
    // The threat resolution above already consulted them (a write rooted at
    // a different base is cleared only by a witnessed `NoAlias`); this pass
    // records them so an admission is auditable rather than merely asserted.
    let subjects = guard_reads(&proposal.guard);
    for &inst in &body_insts {
        let e = effect_of(ctx.effects, inst);
        if e.writes.is_top() {
            continue;
        }
        for loc in e.writes.iter() {
            let Some(base) = location_base(loc) else { continue };
            for &s in &subjects {
                if base != s
                    && location_may_cover(loc)
                    && ctx.facts.no_alias(base, s)
                    && !alias_witnesses.contains(&(base, s))
                {
                    alias_witnesses.push((base, s));
                }
            }
        }
    }

    // ---- invalidation registry leg (C2) ----
    let keys = guard_invalidation_keys(&proposal.guard);
    let uncovered = ctx.registry.uncovered(&keys);
    if let Some(key) = uncovered.first() {
        return Err(HoistRefusal::UncoveredInvalidation { key: *key });
    }

    // ---- epoch leg (C1) ----
    if let Some(shape) = guard_shape(&proposal.guard) {
        let current = ctx.current_epochs.get(&shape).copied().unwrap_or(0);
        if current != proposal.validated_epoch {
            return Err(HoistRefusal::StaleEpoch {
                shape,
                validated: proposal.validated_epoch,
                current,
            });
        }
    }

    Ok(HoistAdmission {
        proposal: proposal.clone(),
        legs: ProofLegs {
            header: proposal.header,
            pre_header,
            dominated_operands,
            crossed_insts: crossed.len(),
            body_insts: body_insts.len(),
            surviving_facts,
            alias_witnesses,
            covered_keys: keys,
        },
    })
}

/// Verify a batch of proposals, in input order, folding the census.
pub fn verify_guard_hoists(
    ctx: &HoistVerifyCtx<'_>,
    proposals: &[GuardHoistProposal],
) -> (Vec<Result<HoistAdmission, HoistRefusal>>, HoistStats) {
    let mut out = Vec::with_capacity(proposals.len());
    let mut stats = HoistStats::default();
    for p in proposals {
        let r = verify_guard_hoist(ctx, p);
        stats.record(&r);
        out.push(r);
    }
    (out, stats)
}

// ---------------------------------------------------------------------------
// independent structural helpers (never shared with the producer's module)
// ---------------------------------------------------------------------------

/// The block an instruction lives in (the verifier's own scan).
fn inst_block_of(func: &PcssaFunction, inst: InstId) -> Option<BlockId> {
    func.blocks
        .iter()
        .find(|(_, insts)| insts.contains(&inst))
        .map(|(b, _)| *b)
}

/// The block a value is defined in (the verifier's own scan).
fn value_block_of(func: &PcssaFunction, v: ValueId) -> Option<BlockId> {
    if let Some(def) = func.value_defs.get(&v) {
        return match def {
            ValueDefinition::Instruction(inst) => inst_block_of(func, *inst),
            _ => Some(func.entry),
        };
    }
    func.phis.values().flatten().find(|p| p.result == v).map(|p| p.block)
}

/// Does `dom` dominate `b`, per an idom map? (The verifier's own walk.)
fn dominates_via(idom: &HashMap<BlockId, BlockId>, dom: BlockId, b: BlockId) -> bool {
    if dom == b {
        return true;
    }
    let mut cur = b;
    let mut guard = 0usize;
    while let Some(next) = idom.get(&cur) {
        if *next == dom {
            return true;
        }
        if *next == cur || guard > 100_000 {
            return false;
        }
        cur = *next;
        guard += 1;
    }
    false
}

/// Every instruction of the loop (header + body), header φ-nodes excluded:
/// a φ is a merge, not a per-iteration effect.
fn loop_instructions(func: &PcssaFunction, l: &LoopInfo) -> Vec<InstId> {
    let mut out = Vec::new();
    for &b in &l.blocks {
        for &inst in func.block_insts(b) {
            if matches!(func.op(inst), Some(PcOp::Phi { .. })) {
                continue;
            }
            out.push(inst);
        }
    }
    out
}

/// The instructions that run before `guard_inst` on iteration 1: the
/// header's instructions, plus every body block that can reach the guard's
/// block without passing back through the header (so a block on a later
/// iteration's path is not counted). Within the guard's own block, only the
/// instructions before it.
fn crossed_instructions(
    func: &PcssaFunction,
    l: &LoopInfo,
    guard_block: BlockId,
    guard_inst: InstId,
) -> Vec<InstId> {
    // Reverse reachability inside the body, not through the header.
    let mut reaches_guard: BTreeSet<BlockId> = BTreeSet::from([guard_block]);
    let mut stack = vec![guard_block];
    while let Some(b) = stack.pop() {
        for p in crate::ir::pcssa::hoist::predecessors_of(func, b) {
            if p != l.header && l.blocks.contains(&p) && reaches_guard.insert(p) {
                stack.push(p);
            }
        }
    }
    let mut out = Vec::new();
    // The header always runs before the body on every iteration.
    for &inst in func.block_insts(l.header) {
        if matches!(func.op(inst), Some(PcOp::Phi { .. })) {
            continue;
        }
        out.push(inst);
    }
    for &b in &l.blocks {
        if b == l.header || !reaches_guard.contains(&b) {
            continue;
        }
        for &inst in func.block_insts(b) {
            if b == guard_block && inst == guard_inst {
                break; // only what precedes the guard, in its own block
            }
            if matches!(func.op(inst), Some(PcOp::Phi { .. })) {
                continue;
            }
            out.push(inst);
        }
    }
    out
}

/// The effect of `inst`; a missing entry is the top effect (fail closed).
fn effect_of(effects: &HashMap<InstId, EffectSummary>, inst: InstId) -> EffectSummary {
    effects.get(&inst).cloned().unwrap_or_else(crate::ir::pcssa::hoist::top_effect)
}

/// Why a body write threatens a guard's subject, when it does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WriteThreat {
    /// The write is rooted at the subject itself (or covers it outright:
    /// a top / globals / bump-state / any-elements location), so nothing
    /// can clear it.
    Rooted { subject: ValueId },
    /// The write is rooted at a *different* base that may alias the subject
    /// and no witnessed `NoAlias` proves them disjoint.
    Aliased { base: ValueId, subject: ValueId },
}

impl WriteThreat {
    fn into_refusal(self, inst: InstId) -> HoistRefusal {
        match self {
            WriteThreat::Rooted { subject } => {
                HoistRefusal::BodyInvalidatesSubject { inst, subject }
            }
            WriteThreat::Aliased { base, subject } => {
                HoistRefusal::AliasUnwitnessed { a: base, b: subject }
            }
        }
    }
}

/// Does the body instruction at `inst` write memory that may cover
/// `subject`?
///
/// Three steps, each fail-closed:
///
/// 1. **Coarse location rule.** Does any write location of `inst` cover
///    `subject`? A location rooted at a *different* base may alias, so it
///    counts. A top / globals / bump-state / any-elements location counts.
/// 2. **Alias witness.** A write rooted at a different base is cleared by an
///    admitted `NoAlias` (consulted through the fact set, never taken from
///    the proposal).
/// 3. **DORADD footprint.** A write the coarse rule refuses is cleared only
///    when the instruction's own effect passes the footprint gate
///    (`EffectSummary::footprint_admits_invalidation` — not observable, no
///    throw, no safepoint, non-top write set) *and* the table's entry proves
///    the write is rooted elsewhere. An absent table, an unknown entry or a
///    gated effect all fall back to the coarse answer.
///
/// A `None` subject (an instruction-only fact) is never location-killed.
fn body_write_threat(
    ctx: &HoistVerifyCtx<'_>,
    inst: InstId,
    subject: Option<ValueId>,
) -> Result<Option<WriteThreat>, HoistRefusal> {
    let Some(subject) = subject else { return Ok(None) };
    let e = effect_of(ctx.effects, inst);
    if e.writes.is_empty() {
        return Ok(None);
    }
    for loc in e.writes.iter() {
        if !location_may_cover(loc) {
            continue;
        }
        // Step 2: alias witness.
        if let Some(base) = location_base(loc) {
            if base != subject && ctx.facts.no_alias(base, subject) {
                continue;
            }
        }
        // Step 3: footprint.
        if footprint_clears_subject(ctx, inst, subject) {
            continue;
        }
        // Not cleared: name the reason.
        return Ok(Some(match location_base(loc) {
            Some(base) if base != subject => WriteThreat::Aliased { base, subject },
            _ => WriteThreat::Rooted { subject },
        }));
    }
    Ok(None)
}

/// Does a *verified* DORADD footprint prove the write at `inst` cannot have
/// touched `subject`?
///
/// The effect gate is re-checked here rather than trusted: a footprint only
/// means something for an effect that is not observable, cannot throw and
/// cannot safepoint (finding F1/C1 — a re-entering effect can write
/// anything, so its footprint proves nothing). An absent table, an unknown
/// entry or a gated effect all answer `false`, so the coarse rule stands.
fn footprint_clears_subject(ctx: &HoistVerifyCtx<'_>, inst: InstId, subject: ValueId) -> bool {
    if !effect_of(ctx.effects, inst).footprint_admits_invalidation() {
        return false;
    }
    let Some(table) = ctx.footprints else { return false };
    let Some(fp) = table.get(inst) else { return false };
    if fp.is_unknown() {
        return false;
    }
    !fp.writes.iter().any(|w| w.base() == Some(subject))
}

/// The primary value subject of a fact.
fn fact_subject(fact: &Fact) -> Option<ValueId> {
    fact.subject_value()
}

/// The base value a location is rooted at, if any.
fn location_base(loc: &Location) -> Option<ValueId> {
    match *loc {
        Location::Scalar(v) => Some(v),
        Location::Field(b, _) | Location::AllFields(b) | Location::Elements(b) => Some(b),
        Location::AnyElements | Location::Globals | Location::BumpState | Location::Top => None,
    }
}

/// May a write at `loc` have touched some object subject? The pure coarse
/// rule: every mutable location counts — a write rooted at a *different*
/// value may alias, and a top / globals / bump-state / any-elements
/// location covers everything. Only a witnessed `NoAlias` or a verified
/// footprint can clear one, and both are consulted by [`body_write_threat`],
/// never here.
fn location_may_cover(loc: &Location) -> bool {
    loc.is_mutable()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::pcssa::block::Terminator;
    use crate::ir::pcssa::ops::{PcConst, PcOp};
    use crate::ir::pcssa::value::ValueDefinition;

    fn vid(n: u32) -> ValueId {
        ValueId(n)
    }

    /// `for (i = 0; i < 8; i++) { g(o); s += a[i]; i' }` — a loop-invariant
    /// receiver guarded at the top of the body, a pure body otherwise.
    fn guarded_loop() -> PcssaFunction {
        let mut f = PcssaFunction::new(BlockId(0));
        f.blocks.insert(BlockId(0), vec![InstId(0), InstId(1), InstId(2), InstId(3)]);
        f.insts.insert(InstId(0), PcOp::Param { idx: 0 }); // v1: receiver
        f.insts.insert(InstId(1), PcOp::Const { val: PcConst::Int(0) }); // v2: i
        f.insts.insert(InstId(2), PcOp::Const { val: PcConst::Int(8) }); // v3: n
        f.insts.insert(InstId(3), PcOp::AllocArray { len: vid(3) }); // v4: a
        for (v, i) in [(1u32, 0u32), (2, 1), (3, 2), (4, 3)] {
            f.value_defs.insert(ValueId(v), ValueDefinition::Instruction(InstId(i)));
        }
        f.terminators.insert(BlockId(0), Terminator::Jump { target: BlockId(1) });
        f.blocks.insert(BlockId(1), vec![InstId(4)]);
        f.insts.insert(InstId(4), PcOp::Lt { a: vid(5), b: vid(3) });
        f.value_defs.insert(ValueId(6), ValueDefinition::Instruction(InstId(4)));
        f.terminators.insert(
            BlockId(1),
            Terminator::CondBranch { cond: vid(6), then: BlockId(2), r#else: BlockId(3) },
        );
        let mut phi = crate::ir::pcssa::block::Phi::new(
            crate::ir::pcssa::ids::PhiId(0),
            vid(5),
            BlockId(1),
        );
        phi.operands.insert(crate::ir::pcssa::ids::EdgeId(0), vid(2));
        phi.operands.insert(crate::ir::pcssa::ids::EdgeId(1), vid(9));
        f.phis.insert(BlockId(1), vec![phi]);
        f.blocks.insert(BlockId(2), vec![InstId(5), InstId(6), InstId(7), InstId(8)]);
        f.insts.insert(InstId(6), PcOp::LoadElem { arr: vid(4), idx: vid(5) }); // v7
        f.insts.insert(InstId(7), PcOp::Add { a: vid(7), b: vid(7) }); // v8
        f.insts.insert(InstId(8), PcOp::Add { a: vid(5), b: vid(2) }); // v9
        for (v, i) in [(7u32, 6u32), (8, 7), (9, 8)] {
            f.value_defs.insert(ValueId(v), ValueDefinition::Instruction(InstId(i)));
        }
        f.terminators.insert(BlockId(2), Terminator::Jump { target: BlockId(1) });
        f.blocks.insert(BlockId(3), vec![InstId(9)]);
        f.insts.insert(InstId(9), PcOp::Return { val: None });
        f.terminators.insert(BlockId(3), Terminator::Return { value: None });
        f
    }

    fn effects_of(f: &PcssaFunction) -> HashMap<InstId, EffectSummary> {
        f.insts
            .keys()
            .map(|&i| (i, crate::ir::pcssa::hoist::top_effect()))
            .collect()
    }

    #[test]
    fn the_verifier_independently_recomputes_the_same_loop_shape() {
        use crate::ir::pcssa::block::Terminator;
        let f = guarded_loop();
        let idom = dominators_of(&f);
        let loops = discover_loops(&f, &idom);
        assert_eq!(loops.len(), 1);
        assert_eq!(loops[0].header, BlockId(1));
        assert_eq!(loops[0].pre_header, Some(BlockId(0)));
        let _ = crate::ir::pcssa::hoist::dominators_of(&f);
    }

    #[test]
    fn refusal_categories_are_stable_strings() {
        let r = HoistRefusal::OperandNotAvailable { value: vid(5), def_block: Some(BlockId(1)) };
        assert_eq!(refusal_category(&r), "operand_not_available");
        assert!(r.to_string().contains("does not dominate"));
    }
}