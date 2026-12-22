//! T3 pass driver — call-site discovery, candidate ordering, budget
//! accounting, and the fallback report (BASELINE.md Phase 7.3, FINAL.md §7 T3).
//!
//! The pass *proposes*; `crate::verify::t3_calls` *disposes*. Every candidate
//! is witness-checked by [`check_t3_facts`], applied by [`apply_t3`], and
//! validated by the [`IndependentVerifier`] before it enters the report. A
//! site that fails any step falls back to a runtime helper call and names the
//! specific missing witness — never "not optimized".
//!
//! Candidate priority per site (first success wins; a site is handled at most
//! once, so the verifier's coverage check has no double-handling to find):
//!
//! 1. [`T3Transform::IntrinsicLower`] — exact builtin identity.
//! 2. [`T3Transform::InlineCall`] — proven target inside the code-size /
//!    register-pressure budget.
//! 3. [`T3Transform::ConstantArgCall`] — proven target + constant arguments.
//! 4. [`T3Transform::DevirtualizedCall`] — shape-guarded target.
//! 5. [`T3Transform::DirectCall`] — proven target, no guard.
//!
//! **Budget exhaustion keeps the generic path.** When the inliner refuses for
//! [`T3WitnessError::BudgetExhausted`] the site is *not* re-tried as a
//! lower-priority call-target rewrite: the profile selected inlining for it,
//! and silently substituting a different specialization would spend the
//! code-size budget the admission gates measure without the cost
//! justification that earned it (invariant 13). Witness failures, by
//! contrast, cascade — a site whose inlining lacks a shape witness may still
//! have a proven direct target.

use crate::ir::facts::grammar::{FactId, FuncId};
use crate::ir::facts::validity::DominatorTree;
use crate::ir::pcssa::cfg::Cfg;
use crate::ir::pcssa::effects::EffectSummary;
use crate::ir::pcssa::ids::{BlockId, InstId, ValueId};
use crate::ir::pcssa::ops::PcOp;
use crate::ir::pcssa::transform::{IndependentVerifier, ValidationError};
use crate::ir::summary::serialize::FunctionSummary;
use crate::ir::summary::t3::{CallGraph, T3Profile};
use crate::ir::summary::world::WorldState;
use crate::opt::t3_calls::{
    record_fact_refs, reentrant_between, run_t3_checked, BudgetUse, InlineBudget, InlineCost,
    InlineVia, T3Const, T3Fact, T3Transform, T3WitnessError,
};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

/// One function's T3 inputs. Mirrors [`crate::opt::t1_pass::T1Function`]:
/// borrowed IR plus the witness/cost tables the caller owns.
#[derive(Clone, Copy)]
pub struct T3Function<'a> {
    pub cfg: &'a Cfg,
    pub insts: &'a HashMap<InstId, PcOp>,
    pub inst_block: &'a HashMap<InstId, BlockId>,
    /// value → defining instruction (for the F1 reentrancy scan).
    pub value_inst: &'a HashMap<ValueId, InstId>,
    /// Effect map *before* the pass; the pass rewrites it in place.
    pub effects: &'a HashMap<InstId, EffectSummary>,
    /// Values proven compile-time constants, with the constant itself.
    pub const_values: &'a HashMap<ValueId, T3Const>,
    /// Witnesses established for this function (supplied only — the two
    /// sound derivations are added by the pass, not by the caller).
    pub supplied: &'a HashSet<T3Fact>,
    /// Grammar fact ids, for the C3 proof package.
    pub fact_ids: &'a BTreeMap<T3Fact, FactId>,
    /// Current callee summaries (effect contract source).
    pub summaries: &'a BTreeMap<FuncId, FunctionSummary>,
    /// Measured inlining costs. Absent entries fall back to the documented
    /// deterministic estimate (see [`estimate_inline_cost`]).
    pub costs: &'a BTreeMap<FuncId, InlineCost>,
    /// Closed-world call graph. Only used to *order* candidates; it never
    /// establishes a call target by itself (F6/invariant 5).
    pub call_graph: &'a CallGraph,
    /// Execution counts. Selection only — never a proof.
    pub profile: &'a T3Profile,
    pub budget: InlineBudget,
    pub world: &'a WorldState,
}

/// Which rule a discovered site is a candidate for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum T3SiteKind {
    /// A `PcOp::Call` whose callee has an exact builtin identity.
    IntrinsicCandidate,
    /// A call with a proven target.
    CallTargetCandidate,
}

/// One rewrite candidate: the instruction plus the operands the rule's
/// witnesses must be attached to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct T3Site {
    pub inst: InstId,
    pub kind: T3SiteKind,
    pub callee: ValueId,
    pub args: Vec<ValueId>,
}

/// Why a candidate was not applied. Always specific.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum T3RejectReason {
    /// The op is not a call, so no T3 rule covers it.
    NoCandidate,
    /// The witness check failed; carries the exact error.
    Witness(T3WitnessError),
    /// The independent verifier refused the effect refinement.
    VerifierRejected(ValidationError),
}

/// One rejected candidate (the site falls back to a runtime helper call).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct T3Rejection {
    pub inst: InstId,
    pub kind: T3SiteKind,
    pub reason: T3RejectReason,
    /// The callee the candidate chain named, when it named one. Recorded so
    /// the independent checker can validate that callee's effect contract
    /// even for a site that fell back — an internally inconsistent summary
    /// is a defect in the artifact, not merely a missed optimization.
    pub target: Option<FuncId>,
}

/// Deterministic planner-level inlining cost model.
///
/// Used only when the caller supplied no measured cost for a callee. It is a
/// pure function of the callee's [`FunctionSummary`] — the verifier
/// re-computes it from the same summary, so it is a re-derivation, not a
/// producer claim. Real measurements (BASELINE admission gates: instructions
/// per operation, native code size) replace it in the AOT pipeline.
pub fn estimate_inline_cost(s: &FunctionSummary) -> InlineCost {
    // Parameters and declared facts are the body's observable surface; the
    // effect flags price the prologue/epilogue a direct call would need.
    let mut code_size = 4 + s.param_types.len() as u32 + s.facts.len() as u32;
    let mut registers = 2 + s.param_types.len() as u32;
    if s.effects.may_allocate {
        code_size += 2;
        registers += 1;
    }
    if s.effects.may_throw {
        code_size += 3;
    }
    if s.effects.may_suspend {
        code_size += 6;
        registers += 2;
    }
    if s.effects.may_call_user_code || s.effects.may_reenter {
        code_size += 4;
        registers += 1;
    }
    InlineCost {
        code_size,
        registers,
    }
}

/// The result of running the T3 pass over one function.
#[derive(Debug, Clone, Default)]
pub struct T3PassReport {
    /// Transforms that passed witness-check + verifier validation, in
    /// deterministic site order.
    pub applied: Vec<T3Transform>,
    /// Candidates that fell back to a helper call, in the same order.
    pub rejected: Vec<T3Rejection>,
    /// Instructions that must be lowered through a runtime helper call.
    pub helper_calls: Vec<InstId>,
    /// C3 proof-package fact references per rewritten instruction.
    pub fact_refs: BTreeMap<InstId, Vec<FactId>>,
    /// Witnesses the applied transforms actually relied on.
    pub facts_used: BTreeSet<T3Fact>,
    /// Witnesses relied on but absent from `fact_ids` — they cannot be
    /// serialized into a proof package, so the artifact must not claim them.
    pub unresolved_facts: BTreeSet<T3Fact>,
    /// Effect map after every applied transform.
    pub effects_after: HashMap<InstId, EffectSummary>,
    /// Budget consumed by the inlinings this pass admitted.
    pub budget_used: BudgetUse,
    /// Counters for the admission gates (measured benefit).
    pub stats: T3Stats,
}

/// Measured-benefit counters. Every number is a deterministic property of
/// the pass run, so the gates can compare it across builds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct T3Stats {
    /// Call sites discovered.
    pub sites: u32,
    /// Direct-call rewrites applied.
    pub direct_calls: u32,
    /// Shape-guarded devirtualizations applied.
    pub devirtualized: u32,
    /// Inlinings applied.
    pub inlined: u32,
    /// Constant-argument specializations applied.
    pub const_arg_specialized: u32,
    /// Intrinsic lowerings applied.
    pub intrinsics_lowered: u32,
    /// Sites refused because the inlining budget was exhausted.
    pub budget_exhausted: u32,
    /// Sites that fell back to a helper call for any reason.
    pub helper_falls: u32,
    /// Instructions added by inlining (code-size currency spent).
    pub inlined_instructions: u32,
    /// Peak register pressure added by inlining.
    pub inlined_registers: u32,
    /// Dynamic-dispatch sites removed (direct + devirtualized + inlined +
    /// constant-arg + intrinsic): the throughput proxy of the package.
    pub dispatch_sites_removed: u32,
}

impl T3Stats {
    /// Record one applied transform.
    fn note(&mut self, t: &T3Transform) {
        match t {
            T3Transform::DirectCall { .. } => self.direct_calls += 1,
            T3Transform::DevirtualizedCall { .. } => self.devirtualized += 1,
            T3Transform::InlineCall { cost, .. } => {
                self.inlined += 1;
                self.inlined_instructions += cost.code_size;
                self.inlined_registers = self.inlined_registers.max(cost.registers);
            }
            T3Transform::ConstantArgCall { .. } => self.const_arg_specialized += 1,
            T3Transform::IntrinsicLower { .. } => self.intrinsics_lowered += 1,
        }
        self.dispatch_sites_removed += 1;
    }
}

impl T3PassReport {
    /// True when every discovered site is accounted for: applied or helper.
    /// The verifier re-derives this independently.
    pub fn covers_every_site(&self, sites: &[T3Site]) -> bool {
        let mut seen: BTreeSet<InstId> = BTreeSet::new();
        for t in &self.applied {
            if !seen.insert(t.inst()) {
                return false; // double-handled
            }
        }
        for inst in &self.helper_calls {
            if !seen.insert(*inst) {
                return false;
            }
        }
        seen.len() == sites.len() && sites.iter().all(|s| seen.contains(&s.inst))
    }
}

/// Discover every call site, in deterministic block/instruction order.
pub fn discover_t3_sites(f: &T3Function) -> Vec<T3Site> {
    let mut sites = Vec::new();
    let mut blocks: Vec<BlockId> = (0..f.cfg.block_count()).map(BlockId).collect();
    blocks.sort_by_key(|b| b.0);
    for block in blocks {
        for &inst in &f.cfg.block(block).instructions {
            let Some(op) = f.insts.get(&inst) else { continue };
            if let PcOp::Call { callee, args } = op {
                sites.push(T3Site {
                    inst,
                    kind: T3SiteKind::CallTargetCandidate,
                    callee: *callee,
                    args: args.clone(),
                });
            }
        }
    }
    sites
}

/// The fact set every site works with: the caller's supplied witnesses plus
/// the two sound derivations (constant argument → type/range; callee summary
/// → no-reentry/no-throw/no-suspend).
///
/// Computed once per pass — it does not depend on the site. The per-site part
/// is only the F1 reentrancy filter in [`site_facts`].
///
/// Nothing outside this set is trusted by [`crate::opt::t3_calls::check_t3_facts`].
fn base_facts(f: &T3Function) -> HashSet<T3Fact> {
    let mut facts = f.supplied.clone();
    for (v, c) in f.const_values {
        facts.extend(crate::opt::t3_calls::derive_arg_facts(*v, c));
    }
    for s in f.summaries.values() {
        facts.extend(crate::opt::t3_calls::derive_callee_facts(s.func_id, s));
    }
    facts
}

/// The F1 reentrancy filter for one site: `Some(filtered)` when a re-entering
/// instruction runs between the callee value's definition and this call site,
/// so the shape witnesses must be dropped; `None` when `base` is already the
/// site's working set (the overwhelmingly common case, and the reason the
/// base set is not cloned per site).
fn site_facts(
    f: &T3Function,
    site: &T3Site,
    base: &HashSet<T3Fact>,
    dom: &DominatorTree,
) -> Option<HashSet<T3Fact>> {
    let def = f.value_inst.get(&site.callee).copied()?;
    if !reentrant_between(f.cfg, f.inst_block, f.effects, dom, def, site.inst) {
        return None;
    }
    let mut facts = base.clone();
    facts.retain(|fact| !matches!(fact, T3Fact::CalleeShape(..)));
    Some(facts)
}

/// Order sites for budget allocation: hottest first (profile), ties by
/// instruction id. Selection only — a cold site with witnesses is still
/// proven, it just receives the budget later.
fn budget_order(sites: &[T3Site], profile: &T3Profile) -> Vec<usize> {
    let mut order: Vec<usize> = (0..sites.len()).collect();
    order.sort_by(|&a, &b| {
        let ca = profile.count(sites[a].inst);
        let cb = profile.count(sites[b].inst);
        cb.cmp(&ca)
            .then_with(|| sites[a].inst.0.cmp(&sites[b].inst.0))
            .then_with(|| a.cmp(&b))
    });
    order
}

/// The candidate chain for one site, highest priority first.
fn candidates(site: &T3Site, facts: &HashSet<T3Fact>) -> Vec<T3Transform> {
    let mut out = Vec::new();
    // 1. Exact builtin identity.
    for id in crate::ir::summary::t3::INTRINSIC_TABLE {
        let want = T3Fact::ExactIntrinsic(site.callee, *id);
        if facts.contains(&want) {
            out.push(T3Transform::IntrinsicLower {
                inst: site.inst,
                callee: site.callee,
                args: site.args.clone(),
                intrinsic: *id,
                facts: vec![want],
            });
        }
    }
    // 2-5. Call-target rewrites, for every target the witnesses prove.
    let mut targets: Vec<FuncId> = Vec::new();
    for fact in facts {
        if let T3Fact::CallTarget(callee, target) = fact {
            if *callee == site.callee && !targets.contains(target) {
                targets.push(*target);
            }
        }
    }
    targets.sort_by_key(|t| t.0);
    for target in targets {
        let ct = T3Fact::CallTarget(site.callee, target);
        let const_callee = T3Fact::ConstantCallee(site.callee, target);
        let has_const_callee = facts.contains(&const_callee);
        // 2. Inlining.
        let via = if has_const_callee {
            Some(InlineVia::ConstantCallee)
        } else {
            facts.iter().find_map(|f| match f {
                T3Fact::ShapeCallTarget(shape, t) if *t == target => {
                    let shape = *shape;
                    facts
                        .iter()
                        .find_map(|g| match g {
                            T3Fact::CalleeShape(callee, s) if *callee == site.callee && *s == shape => {
                                Some(InlineVia::ShapeGuard(shape))
                            }
                            _ => None,
                        })
                }
                _ => None,
            })
        };
        if let Some(via) = via {
            out.push(T3Transform::InlineCall {
                inst: site.inst,
                callee: site.callee,
                args: site.args.clone(),
                target,
                via,
                // Filled in by the pass once the cost is known; the witness
                // check compares it against the measured/estimated cost.
                cost: crate::opt::t3_calls::InlineCost::default(),
                facts: vec![ct.clone()],
            });
        }
        // 3. Constant-argument specialization (needs a constant callee).
        if has_const_callee {
            let const_args: Vec<(ValueId, T3Const)> = site
                .args
                .iter()
                .filter_map(|a| {
                    facts.iter().find_map(|f| match f {
                        T3Fact::ConstantArg(v, c) if v == a => Some((*a, c.clone())),
                        _ => None,
                    })
                })
                .collect();
            if !const_args.is_empty() {
                out.push(T3Transform::ConstantArgCall {
                    inst: site.inst,
                    callee: site.callee,
                    args: site.args.clone(),
                    target,
                    // Deterministic clone identity: the target plus the
                    // constant arguments (F6: a new unit with its own deps).
                    clone_id: FuncId(target.0.wrapping_add(0x8000_0000)),
                    const_args,
                    facts: vec![ct.clone(), const_callee.clone()],
                });
            }
        }
        // 4. Devirtualization (shape-guarded).
        for fact in facts {
            if let T3Fact::ShapeCallTarget(shape, t) = fact {
                if *t != target {
                    continue;
                }
                let shape = *shape;
                let guarded = facts.contains(&T3Fact::CalleeShape(site.callee, shape));
                if guarded {
                    out.push(T3Transform::DevirtualizedCall {
                        inst: site.inst,
                        callee: site.callee,
                        args: site.args.clone(),
                        target,
                        shape,
                        facts: vec![
                            T3Fact::CalleeShape(site.callee, shape),
                            T3Fact::ShapeCallTarget(shape, target),
                            ct.clone(),
                        ],
                    });
                }
            }
        }
        // 5. Direct call.
        if has_const_callee {
            out.push(T3Transform::DirectCall {
                inst: site.inst,
                callee: site.callee,
                args: site.args.clone(),
                target,
                facts: vec![const_callee.clone(), ct],
            });
        }
    }
    out
}

/// The callee the candidate chain for `site` named, if any — the target of
/// its first candidate that carries one. Recorded on a rejection so the
/// independent checker can validate that callee's effect contract even when
/// the site fell back.
fn chain_target(site: &T3Site, facts: &HashSet<T3Fact>) -> Option<FuncId> {
    candidates(site, facts)
        .into_iter()
        .find_map(|t| t.target())
}

/// Fill in the inlining cost of a candidate from the measured table, or the
/// documented deterministic estimate. `None` when the callee has no summary
/// (the witness check will reject it).
fn inline_cost(
    t: &T3Transform,
    f: &T3Function,
) -> Option<crate::opt::t3_calls::InlineCost> {
    let T3Transform::InlineCall { target, .. } = t else {
        return None;
    };
    if let Some(&c) = f.costs.get(target) {
        return Some(c);
    }
    f.summaries.get(target).map(estimate_inline_cost)
}

/// Run the T3 pass over one function.
///
/// Deterministic: sites are visited in block/instruction order, and the
/// budget is charged in profile order (hottest first). The report lists
/// applied transforms in site order regardless.
pub fn run_t3_pass(f: &T3Function, verifier: &mut IndependentVerifier) -> T3PassReport {
    let sites = discover_t3_sites(f);
    let mut report = T3PassReport::default();
    report.stats.sites = sites.len() as u32;

    // The effect map the pass rewrites, starting from the caller's "before".
    let mut effects = f.effects.clone();

    // The site-independent part of the fact set, computed once.
    let base = base_facts(f);
    // F1 scans need the dominator tree; it is a function property, not a
    // site property.
    let dom = DominatorTree::from_cfg(f.cfg);

    // Budget is charged hottest-first; results are recorded in site order.
    let order = budget_order(&sites, f.profile);
    let mut chosen: BTreeMap<usize, Result<T3Transform, T3RejectReason>> = BTreeMap::new();

    for &idx in &order {
        let site = &sites[idx];
        // The filtered set only exists when the F1 scan invalidates a shape
        // witness; otherwise the base set is borrowed directly.
        let filtered = site_facts(f, site, &base, &dom);
        let facts: &HashSet<T3Fact> = filtered.as_ref().unwrap_or(&base);
        let chain = candidates(site, &facts);
        if chain.is_empty() {
            chosen.insert(
                idx,
                Err(T3RejectReason::Witness(T3WitnessError::MissingFacts(
                    Vec::new(),
                ))),
            );
            continue;
        }
        let mut outcome = Err(T3RejectReason::Witness(T3WitnessError::MissingFacts(
            Vec::new(),
        )));
        for mut cand in chain {
            if let Some(cost) = inline_cost(&cand, f) {
                if let T3Transform::InlineCall { cost: slot, .. } = &mut cand {
                    *slot = cost;
                }
            }
            match run_t3_checked(
                &cand,
                &facts,
                f.summaries,
                f.costs,
                f.budget,
                report.budget_used,
                f.world,
                &effects,
                verifier,
            ) {
                Ok(after) => {
                    if let T3Transform::InlineCall { cost, .. } = &cand {
                        // Charged only after the verifier accepted it.
                        report.budget_used.code_size += cost.code_size;
                        report.budget_used.registers += cost.registers;
                        report.budget_used.sites += 1;
                    }
                    effects = after;
                    outcome = Ok(cand);
                    break;
                }
                Err(T3WitnessError::BudgetExhausted { .. }) => {
                    // Invariant 13: budget exhaustion keeps the generic path.
                    report.stats.budget_exhausted += 1;
                    outcome = Err(T3RejectReason::Witness(T3WitnessError::BudgetExhausted {
                        cost: inline_cost(&cand, f).unwrap_or_default(),
                        remaining: f.budget.remaining(report.budget_used),
                    }));
                    break;
                }
                Err(e) => outcome = Err(T3RejectReason::Witness(e)),
            }
        }
        chosen.insert(idx, outcome);
    }

    for (idx, site) in sites.iter().enumerate() {
        match chosen.remove(&idx) {
            Some(Ok(t)) => {
                record_fact_refs(
                    &mut report.facts_used,
                    &mut report.unresolved_facts,
                    report.fact_refs.entry(site.inst).or_default(),
                    &t,
                    f.fact_ids,
                );
                report.stats.note(&t);
                report.applied.push(t);
            }
            Some(Err(reason)) => {
                // The chain's named callee, so the independent checker can
                // validate that callee's effect contract even for a site that
                // fell back.
                let filtered = site_facts(f, site, &base, &dom);
                let facts: &HashSet<T3Fact> = filtered.as_ref().unwrap_or(&base);
                report.rejected.push(T3Rejection {
                    inst: site.inst,
                    kind: site.kind,
                    reason,
                    target: chain_target(site, facts),
                });
                report.helper_calls.push(site.inst);
                report.stats.helper_falls += 1;
            }
            None => {
                report.helper_calls.push(site.inst);
                report.stats.helper_falls += 1;
            }
        }
    }

    report.effects_after = effects;
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::pcssa::effects::EffectSummary;
    use crate::ir::summary::serialize::FunctionSummary;
    use crate::ir::summary::t3::CallGraph;
    use crate::ir::types::Type;

    fn vid(n: u32) -> ValueId {
        ValueId(n)
    }
    fn iid(n: u32) -> InstId {
        InstId(n)
    }
    fn fid(n: u32) -> FuncId {
        FuncId(n)
    }

    fn summary(target: FuncId, effects: EffectSummary) -> FunctionSummary {
        FunctionSummary {
            func_id: target,
            name: "f".to_string(),
            param_types: vec![Type::JxValue, Type::JxValue],
            return_type: Type::JxValue,
            effects,
            facts: Vec::new(),
            bytecode_hash: [3u8; 32],
            summary_hash: [0u8; 32],
        }
    }

    fn world() -> WorldState {
        WorldState {
            version: 1,
            world_hash: [5u8; 32],
            mutations: BTreeSet::new(),
        }
    }

    /// One block with `call(callee, args)` at instruction 1.
    fn one_call_cfg() -> (Cfg, HashMap<InstId, PcOp>, HashMap<InstId, BlockId>) {
        let mut cfg = Cfg::new();
        let b0 = cfg.add_block();
        cfg.block_mut(b0).instructions.push(iid(1));
        let mut insts = HashMap::new();
        insts.insert(
            iid(1),
            PcOp::Call {
                callee: vid(1),
                args: vec![vid(2)],
            },
        );
        let inst_block: HashMap<InstId, BlockId> = [(iid(1), b0)].into_iter().collect();
        (cfg, insts, inst_block)
    }

    fn base_function<'a>(
        cfg: &'a Cfg,
        insts: &'a HashMap<InstId, PcOp>,
        inst_block: &'a HashMap<InstId, BlockId>,
        supplied: &'a HashSet<T3Fact>,
        summaries: &'a BTreeMap<FuncId, FunctionSummary>,
        costs: &'a BTreeMap<FuncId, InlineCost>,
        profile: &'a T3Profile,
        budget: InlineBudget,
    ) -> T3Function<'a> {
        let const_values: HashMap<ValueId, T3Const> = HashMap::new();
        let value_inst: HashMap<ValueId, InstId> = HashMap::new();
        // The "before" map: every call site starts from the generic summary.
        let mut effects: HashMap<InstId, EffectSummary> = HashMap::new();
        for (inst, op) in insts {
            if matches!(op, PcOp::Call { .. }) {
                effects.insert(*inst, crate::opt::t3_calls::generic_call_effects());
            }
        }
        let fact_ids: BTreeMap<T3Fact, FactId> = BTreeMap::new();
        let call_graph: &'static CallGraph = Box::leak(Box::new(CallGraph::new()));
        let world: &'static WorldState = Box::leak(Box::new(world()));
        T3Function {
            cfg,
            insts,
            inst_block,
            value_inst: Box::leak(Box::new(value_inst)),
            effects: Box::leak(Box::new(effects)),
            const_values: Box::leak(Box::new(const_values)),
            supplied,
            fact_ids: Box::leak(Box::new(fact_ids)),
            summaries,
            costs,
            call_graph,
            profile,
            budget,
            world,
        }
    }

    #[test]
    fn discovers_only_calls() {
        let (cfg, insts, inst_block) = one_call_cfg();
        let supplied = HashSet::new();
        let summaries = BTreeMap::new();
        let costs = BTreeMap::new();
        let profile = T3Profile::new();
        let f = base_function(
            &cfg,
            &insts,
            &inst_block,
            &supplied,
            &summaries,
            &costs,
            &profile,
            InlineBudget::default(),
        );
        let sites = discover_t3_sites(&f);
        assert_eq!(sites.len(), 1);
        assert_eq!(sites[0].callee, vid(1));
        assert_eq!(sites[0].args, vec![vid(2)]);
    }

    #[test]
    fn unproven_call_falls_back_to_helper_and_names_the_gap() {
        let (cfg, insts, inst_block) = one_call_cfg();
        let supplied = HashSet::new();
        let summaries: BTreeMap<FuncId, FunctionSummary> =
            [(fid(7), summary(fid(7), EffectSummary::pure()))]
                .into_iter()
                .collect();
        let costs = BTreeMap::new();
        let profile = T3Profile::new();
        let f = base_function(
            &cfg,
            &insts,
            &inst_block,
            &supplied,
            &summaries,
            &costs,
            &profile,
            InlineBudget::default(),
        );
        let mut v = IndependentVerifier::new();
        let report = run_t3_pass(&f, &mut v);
        assert!(report.applied.is_empty());
        assert_eq!(report.helper_calls, vec![iid(1)]);
        assert_eq!(report.stats.helper_falls, 1);
        assert!(report.covers_every_site(&discover_t3_sites(&f)));
    }

    #[test]
    fn proven_direct_call_is_applied_and_effects_refined() {
        let (cfg, insts, inst_block) = one_call_cfg();
        let supplied: HashSet<T3Fact> = [
            T3Fact::ConstantCallee(vid(1), fid(7)),
            T3Fact::CallTarget(vid(1), fid(7)),
        ]
        .into_iter()
        .collect();
        let mut callee = EffectSummary::pure();
        callee.may_throw = true;
        let summaries: BTreeMap<FuncId, FunctionSummary> =
            [(fid(7), summary(fid(7), callee))].into_iter().collect();
        let costs = BTreeMap::new();
        let profile = T3Profile::new();
        let f = base_function(
            &cfg,
            &insts,
            &inst_block,
            &supplied,
            &summaries,
            &costs,
            &profile,
            InlineBudget::default(),
        );
        let mut v = IndependentVerifier::new();
        let report = run_t3_pass(&f, &mut v);
        assert_eq!(report.applied.len(), 1);
        assert!(matches!(
            report.applied[0],
            T3Transform::DirectCall { .. }
        ));
        assert_eq!(report.stats.direct_calls, 1);
        assert_eq!(report.stats.dispatch_sites_removed, 1);
        assert!(report.helper_calls.is_empty());
        // The refined effects keep the callee's throw and drop allocation.
        let e = &report.effects_after[&iid(1)];
        assert!(e.may_throw);
        assert!(!e.may_allocate);
        assert!(!e.may_suspend);
    }

    #[test]
    fn intrinsic_lowering_wins_over_call_target_rewrites() {
        let (cfg, insts, inst_block) = one_call_cfg();
        let supplied: HashSet<T3Fact> = [
            T3Fact::ExactIntrinsic(vid(1), crate::ir::summary::t3::IntrinsicId::MathSqrt),
            T3Fact::ArgExactType(vid(2), "Float64"),
            T3Fact::ConstantCallee(vid(1), fid(7)),
            T3Fact::CallTarget(vid(1), fid(7)),
        ]
        .into_iter()
        .collect();
        let summaries: BTreeMap<FuncId, FunctionSummary> =
            [(fid(7), summary(fid(7), EffectSummary::pure()))]
                .into_iter()
                .collect();
        let costs = BTreeMap::new();
        let profile = T3Profile::new();
        let f = base_function(
            &cfg,
            &insts,
            &inst_block,
            &supplied,
            &summaries,
            &costs,
            &profile,
            InlineBudget::default(),
        );
        let mut v = IndependentVerifier::new();
        let report = run_t3_pass(&f, &mut v);
        assert_eq!(report.applied.len(), 1);
        assert!(matches!(
            report.applied[0],
            T3Transform::IntrinsicLower { .. }
        ));
        assert_eq!(report.stats.intrinsics_lowered, 1);
    }

    #[test]
    fn budget_exhaustion_keeps_the_generic_path() {
        let (cfg, insts, inst_block) = one_call_cfg();
        let supplied: HashSet<T3Fact> = [
            T3Fact::ConstantCallee(vid(1), fid(7)),
            T3Fact::CallTarget(vid(1), fid(7)),
        ]
        .into_iter()
        .collect();
        let summaries: BTreeMap<FuncId, FunctionSummary> =
            [(fid(7), summary(fid(7), EffectSummary::pure()))]
                .into_iter()
                .collect();
        // A cost far larger than the budget.
        let costs: BTreeMap<FuncId, InlineCost> = [(fid(7), InlineCost {
            code_size: 100_000,
            registers: 4,
        })]
        .into_iter()
        .collect();
        let profile = T3Profile::new();
        let f = base_function(
            &cfg,
            &insts,
            &inst_block,
            &supplied,
            &summaries,
            &costs,
            &profile,
            InlineBudget::default(),
        );
        let mut v = IndependentVerifier::new();
        let report = run_t3_pass(&f, &mut v);
        assert!(report.applied.is_empty(), "no inlining admitted");
        assert_eq!(report.helper_calls, vec![iid(1)]);
        assert_eq!(report.stats.budget_exhausted, 1);
        assert_eq!(report.budget_used, BudgetUse::default());
        assert!(matches!(
            report.rejected[0].reason,
            T3RejectReason::Witness(T3WitnessError::BudgetExhausted { .. })
        ));
    }

    #[test]
    fn profile_orders_budget_but_never_proves_a_target() {
        // Two sites, one budget slot. The hotter site gets it; the colder
        // one falls back — even though both have identical witnesses.
        let mut cfg = Cfg::new();
        let b0 = cfg.add_block();
        cfg.block_mut(b0).instructions.extend([iid(1), iid(2)]);
        let mut insts = HashMap::new();
        insts.insert(iid(1), PcOp::Call { callee: vid(1), args: vec![] });
        insts.insert(iid(2), PcOp::Call { callee: vid(3), args: vec![] });
        let inst_block: HashMap<InstId, BlockId> =
            [(iid(1), b0), (iid(2), b0)].into_iter().collect();

        let supplied: HashSet<T3Fact> = [
            T3Fact::ConstantCallee(vid(1), fid(7)),
            T3Fact::CallTarget(vid(1), fid(7)),
            T3Fact::ConstantCallee(vid(3), fid(8)),
            T3Fact::CallTarget(vid(3), fid(8)),
        ]
        .into_iter()
        .collect();
        let summaries: BTreeMap<FuncId, FunctionSummary> = [
            (fid(7), summary(fid(7), EffectSummary::pure())),
            (fid(8), summary(fid(8), EffectSummary::pure())),
        ]
        .into_iter()
        .collect();
        let costs: BTreeMap<FuncId, InlineCost> = [
            (fid(7), InlineCost { code_size: 20, registers: 3 }),
            (fid(8), InlineCost { code_size: 20, registers: 3 }),
        ]
        .into_iter()
        .collect();
        let mut profile = T3Profile::new();
        profile.observe(iid(2), 1_000); // site 2 is hotter
        let budget = InlineBudget {
            max_code_size: 30,
            max_register_pressure: 8,
            max_sites: 1,
        };
        let f = base_function(
            &cfg,
            &insts,
            &inst_block,
            &supplied,
            &summaries,
            &costs,
            &profile,
            budget,
        );
        let mut v = IndependentVerifier::new();
        let report = run_t3_pass(&f, &mut v);
        assert_eq!(report.applied.len(), 1);
        assert_eq!(report.applied[0].inst(), iid(2), "hot site wins the budget");
        assert_eq!(report.helper_calls, vec![iid(1)]);
        assert_eq!(report.budget_used.sites, 1);
        assert_eq!(report.budget_used.code_size, 20);
    }

    #[test]
    fn estimate_inline_cost_is_deterministic_and_prices_effects() {
        let pure = estimate_inline_cost(&summary(fid(1), EffectSummary::pure()));
        assert_eq!(
            estimate_inline_cost(&summary(fid(1), EffectSummary::pure())),
            pure
        );
        let mut heavy = EffectSummary::pure();
        heavy.may_allocate = true;
        heavy.may_throw = true;
        heavy.may_suspend = true;
        heavy.may_call_user_code = true;
        let costly = estimate_inline_cost(&summary(fid(1), heavy));
        assert!(costly.code_size > pure.code_size);
        assert!(costly.registers > pure.registers);
    }

    #[test]
    fn constant_argument_specialization_uses_the_derived_witnesses() {
        let (cfg, insts, inst_block) = one_call_cfg();
        let supplied: HashSet<T3Fact> = [
            T3Fact::ConstantCallee(vid(1), fid(7)),
            T3Fact::CallTarget(vid(1), fid(7)),
        ]
        .into_iter()
        .collect();
        let summaries: BTreeMap<FuncId, FunctionSummary> =
            [(fid(7), summary(fid(7), EffectSummary::pure()))]
                .into_iter()
                .collect();
        let costs = BTreeMap::new();
        let profile = T3Profile::new();
        let const_values: HashMap<ValueId, T3Const> =
            [(vid(2), T3Const::Int(5))].into_iter().collect();
        let f = T3Function {
            const_values: &const_values,
            ..base_function(
                &cfg,
                &insts,
                &inst_block,
                &supplied,
                &summaries,
                &costs,
                &profile,
                InlineBudget::default(),
            )
        };
        let mut v = IndependentVerifier::new();
        let report = run_t3_pass(&f, &mut v);
        assert_eq!(report.applied.len(), 1);
        assert!(matches!(
            report.applied[0],
            T3Transform::ConstantArgCall { .. }
        ));
        assert_eq!(report.stats.const_arg_specialized, 1);
    }
}