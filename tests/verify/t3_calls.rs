//! T3 integration tests — the producer → verifier boundary
//! (BASELINE.md Phase 7.3, FINAL.md §7 T3, finding F3).
//!
//! These drive `opt::t3_pass` and `verify::t3_calls` the way the artifact
//! pipeline will: the pass proposes rewrites of `PcOp::Call` sites, the
//! independent checker disposes, and adversarial (tampered) reports must be
//! rejected rather than trusted.
//!
//! Every case here is a *closed-world* program: the call graph, the callee
//! summaries and the witness set are built by the test, so "the whole
//! program says no other target can exist" is a property of the fixture, not
//! an assumption about the real frontend.

use jx_ir::ir::facts::grammar::{FactId, FuncId};
use jx_ir::ir::pcssa::cfg::Cfg;
use jx_ir::ir::pcssa::effects::EffectSummary;
use jx_ir::ir::pcssa::ids::{BlockId, InstId, ValueId};
use jx_ir::ir::pcssa::ops::PcOp;
use jx_ir::ir::pcssa::transform::IndependentVerifier;
use jx_ir::ir::summary::serialize::FunctionSummary;
use jx_ir::ir::summary::t3::{
    CallGraph, IntrinsicId, T3Profile, INTRINSIC_TABLE,
};
use jx_ir::ir::summary::world::{MutationKind, WorldState};
use jx_ir::ir::types::Type;
use jx_ir::opt::t3_calls::{
    generic_call_effects, BudgetUse, InlineBudget, InlineCost, T3Const, T3Fact, T3Transform,
};
use jx_ir::opt::t3_pass::{discover_t3_sites, run_t3_pass, T3Function};
use jx_ir::ssa::braun::ShapeId;
use jx_ir::verify::{t3_calls as verify_t3, PcssaFunction};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

fn vid(n: u32) -> ValueId {
    ValueId(n)
}
fn iid(n: u32) -> InstId {
    InstId(n)
}
fn fid(n: u32) -> FuncId {
    FuncId(n)
}
fn sid(n: u16) -> jx_ir::opt::t3_calls::T3Shape {
    jx_ir::opt::t3_calls::T3Shape(ShapeId(n))
}

/// The instruction the fixture uses to define callee value `v`.
fn def_inst(v: u32) -> InstId {
    InstId(1000 + v)
}

fn world() -> WorldState {
    WorldState {
        version: 1,
        world_hash: [5u8; 32],
        mutations: BTreeSet::new(),
    }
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

/// A closed-world fixture: one block, N call sites, and the tables the pass
/// and the checker both read.
struct Fixture {
    cfg: Cfg,
    insts: HashMap<InstId, PcOp>,
    inst_block: HashMap<InstId, BlockId>,
    value_inst: HashMap<ValueId, InstId>,
    effects: HashMap<InstId, EffectSummary>,
    const_values: HashMap<ValueId, T3Const>,
    supplied: HashSet<T3Fact>,
    fact_ids: BTreeMap<T3Fact, FactId>,
    summaries: BTreeMap<FuncId, FunctionSummary>,
    costs: BTreeMap<FuncId, InlineCost>,
    call_graph: CallGraph,
    profile: T3Profile,
    budget: InlineBudget,
    world: WorldState,
    func: PcssaFunction,
}

impl Fixture {
    /// One call site: `call(callee, args...)` at instruction `inst`.
    ///
    /// Every callee value also gets a real defining instruction (a `Param`,
    /// as a closure/parameter load would be) placed *before* the call, so the
    /// F1 reentrancy scan has a genuine definition to start from.
    fn with_calls(sites: &[(u32, u32, &[u32])]) -> Self {
        let mut cfg = Cfg::new();
        let b0 = cfg.add_block();
        let mut insts = HashMap::new();
        let mut inst_block = HashMap::new();
        let mut value_inst = HashMap::new();
        let mut effects = HashMap::new();
        let mut func = PcssaFunction::new(BlockId(0));
        let mut block_insts = Vec::new();
        for &(inst, callee, args) in sites {
            let args: Vec<ValueId> = args.iter().map(|a| vid(*a)).collect();
            // The callee's defining instruction, ahead of the call.
            let def = def_inst(callee);
            insts.insert(def, PcOp::Param { idx: callee });
            inst_block.insert(def, b0);
            value_inst.insert(vid(callee), def);
            block_insts.push(def);
            insts.insert(
                iid(inst),
                PcOp::Call {
                    callee: vid(callee),
                    args: args.clone(),
                },
            );
            inst_block.insert(iid(inst), b0);
            effects.insert(iid(inst), generic_call_effects());
            block_insts.push(iid(inst));
            func.insts.insert(def, PcOp::Param { idx: callee });
            func.insts.insert(
                iid(inst),
                PcOp::Call {
                    callee: vid(callee),
                    args,
                },
            );
        }
        cfg.block_mut(b0).instructions.extend(block_insts.iter().copied());
        func.blocks.insert(BlockId(0), block_insts);
        Fixture {
            cfg,
            insts,
            inst_block,
            value_inst,
            effects,
            const_values: HashMap::new(),
            supplied: HashSet::new(),
            fact_ids: BTreeMap::new(),
            summaries: BTreeMap::new(),
            costs: BTreeMap::new(),
            call_graph: CallGraph::new(),
            profile: T3Profile::new(),
            budget: InlineBudget::default(),
            world: world(),
            func,
        }
    }

    fn fact(mut self, f: T3Fact) -> Self {
        self.supplied.insert(f.clone());
        self.fact_ids.insert(f, FactId(self.fact_ids.len() as u64 + 1));
        self
    }

    fn summary_for(mut self, target: FuncId, effects: EffectSummary) -> Self {
        self.summaries.insert(target, summary(target, effects));
        self
    }

    fn cost(mut self, target: FuncId, cost: InlineCost) -> Self {
        self.costs.insert(target, cost);
        self
    }

    fn constant(mut self, v: ValueId, c: T3Const) -> Self {
        self.const_values.insert(v, c);
        self
    }

    fn input(&self) -> T3Function<'_> {
        T3Function {
            cfg: &self.cfg,
            insts: &self.insts,
            inst_block: &self.inst_block,
            value_inst: &self.value_inst,
            effects: &self.effects,
            const_values: &self.const_values,
            supplied: &self.supplied,
            fact_ids: &self.fact_ids,
            summaries: &self.summaries,
            costs: &self.costs,
            call_graph: &self.call_graph,
            profile: &self.profile,
            budget: self.budget,
            world: &self.world,
        }
    }

    fn ctx(&self) -> verify_t3::T3VerifyCtx<'_> {
        verify_t3::T3VerifyCtx {
            func: &self.func,
            facts: &self.supplied,
            before: &self.effects,
            summaries: &self.summaries,
            costs: &self.costs,
            const_values: &self.const_values,
            value_inst: &self.value_inst,
            inst_block: &self.inst_block,
            cfg: &self.cfg,
            profile: &self.profile,
            budget: self.budget,
            world: &self.world,
            fact_ids: &self.fact_ids,
        }
    }

    fn run(&self) -> (jx_ir::opt::t3_pass::T3PassReport, IndependentVerifier) {
        let mut v = IndependentVerifier::new();
        let report = run_t3_pass(&self.input(), &mut v);
        (report, v)
    }
}

/// Run the pass and require the independent checker to accept the report.
fn run_verified(f: &Fixture) -> jx_ir::opt::t3_pass::T3PassReport {
    let (report, _v) = f.run();
    verify_t3::verify_t3_pass(&report, &f.ctx()).expect("verifier must accept");
    report
}

// ---------------------------------------------------------------------------
// 1. Direct-call lowering
// ---------------------------------------------------------------------------

#[test]
fn direct_call_lands_and_the_verifier_accepts_it() {
    let f = Fixture::with_calls(&[(1, 1, &[2])])
        .fact(T3Fact::ConstantCallee(vid(1), fid(7)))
        .fact(T3Fact::CallTarget(vid(1), fid(7)))
        .summary_for(fid(7), EffectSummary::pure());
    let report = run_verified(&f);
    assert_eq!(report.applied.len(), 1);
    assert!(matches!(
        report.applied[0],
        T3Transform::DirectCall { .. }
    ));
    assert_eq!(report.stats.direct_calls, 1);
    assert_eq!(report.stats.dispatch_sites_removed, 1);
    assert!(report.helper_calls.is_empty());
    assert!(report.unresolved_facts.is_empty());
    // The proof package records a reference per witness.
    assert_eq!(report.fact_refs[&iid(1)].len(), 2);
}

#[test]
fn a_call_with_no_witnesses_falls_back_and_names_the_gap() {
    let f = Fixture::with_calls(&[(1, 1, &[2])]).summary_for(fid(7), EffectSummary::pure());
    let report = run_verified(&f);
    assert!(report.applied.is_empty());
    assert_eq!(report.helper_calls, vec![iid(1)]);
    assert_eq!(report.stats.helper_falls, 1);
    assert_eq!(report.stats.dispatch_sites_removed, 0);
}

#[test]
fn a_constant_callee_without_a_call_target_is_not_enough() {
    // Constant identity alone: the closed-world target is unproven, so the
    // site must fall back rather than guess a target.
    let f = Fixture::with_calls(&[(1, 1, &[2])])
        .fact(T3Fact::ConstantCallee(vid(1), fid(7)))
        .summary_for(fid(7), EffectSummary::pure());
    let report = run_verified(&f);
    assert!(report.applied.is_empty());
    assert_eq!(report.helper_calls, vec![iid(1)]);
}

// ---------------------------------------------------------------------------
// 2. Devirtualization (shape-guarded target)
// ---------------------------------------------------------------------------

#[test]
fn devirtualization_needs_the_shape_mapping_not_just_the_shape() {
    // Shape witness present, whole-program mapping absent → fallback.
    let f = Fixture::with_calls(&[(1, 1, &[2])])
        .fact(T3Fact::CalleeShape(vid(1), sid(2)))
        .fact(T3Fact::CallTarget(vid(1), fid(7)))
        .summary_for(fid(7), EffectSummary::pure());
    let report = run_verified(&f);
    assert!(report.applied.is_empty());
    assert_eq!(report.helper_calls, vec![iid(1)]);
}

#[test]
fn devirtualization_lands_with_the_whole_program_mapping() {
    let f = Fixture::with_calls(&[(1, 1, &[2])])
        .fact(T3Fact::CalleeShape(vid(1), sid(2)))
        .fact(T3Fact::ShapeCallTarget(sid(2), fid(7)))
        .fact(T3Fact::CallTarget(vid(1), fid(7)))
        .summary_for(fid(7), EffectSummary::pure());
    let report = run_verified(&f);
    assert_eq!(report.applied.len(), 1);
    assert!(matches!(
        report.applied[0],
        T3Transform::DevirtualizedCall { .. }
    ));
    assert_eq!(report.stats.devirtualized, 1);
}

// ---------------------------------------------------------------------------
// 3. Bounded inlining
// ---------------------------------------------------------------------------

#[test]
fn inlining_lands_inside_the_budget_and_charges_it() {
    let cost = InlineCost {
        code_size: 40,
        registers: 6,
    };
    let f = Fixture::with_calls(&[(1, 1, &[2])])
        .fact(T3Fact::ConstantCallee(vid(1), fid(7)))
        .fact(T3Fact::CallTarget(vid(1), fid(7)))
        .summary_for(fid(7), EffectSummary::pure())
        .cost(fid(7), cost);
    let report = run_verified(&f);
    assert_eq!(report.applied.len(), 1);
    let T3Transform::InlineCall { cost: got, .. } = &report.applied[0] else {
        panic!("expected an inlining");
    };
    assert_eq!(*got, cost);
    assert_eq!(report.stats.inlined, 1);
    assert_eq!(report.stats.inlined_instructions, 40);
    assert_eq!(
        report.budget_used,
        BudgetUse {
            code_size: 40,
            registers: 6,
            sites: 1
        }
    );
}

#[test]
fn budget_exhaustion_keeps_the_generic_path() {
    let f = Fixture::with_calls(&[(1, 1, &[2])])
        .fact(T3Fact::ConstantCallee(vid(1), fid(7)))
        .fact(T3Fact::CallTarget(vid(1), fid(7)))
        .summary_for(fid(7), EffectSummary::pure())
        .cost(
            fid(7),
            InlineCost {
                code_size: 100_000,
                registers: 4,
            },
        );
    let report = run_verified(&f);
    assert!(report.applied.is_empty(), "no inlining admitted");
    assert_eq!(report.helper_calls, vec![iid(1)]);
    assert_eq!(report.stats.budget_exhausted, 1);
    assert_eq!(report.budget_used, BudgetUse::default());
}

#[test]
fn the_hot_site_receives_the_budget_first() {
    // Two proven sites, one budget slot. The profile decides *which*, never
    // *whether* — both have identical witnesses.
    let cost = InlineCost {
        code_size: 20,
        registers: 3,
    };
    let mut f = Fixture::with_calls(&[(1, 1, &[2]), (2, 3, &[4])])
        .fact(T3Fact::ConstantCallee(vid(1), fid(7)))
        .fact(T3Fact::CallTarget(vid(1), fid(7)))
        .fact(T3Fact::ConstantCallee(vid(3), fid(8)))
        .fact(T3Fact::CallTarget(vid(3), fid(8)))
        .summary_for(fid(7), EffectSummary::pure())
        .summary_for(fid(8), EffectSummary::pure())
        .cost(fid(7), cost)
        .cost(fid(8), cost);
    f.profile.observe(iid(2), 1_000);
    f.budget = InlineBudget {
        max_code_size: 30,
        max_register_pressure: 8,
        max_sites: 1,
    };
    let report = run_verified(&f);
    assert_eq!(report.applied.len(), 1);
    assert_eq!(report.applied[0].inst(), iid(2), "the hot site wins");
    assert_eq!(report.helper_calls, vec![iid(1)]);
    assert_eq!(report.budget_used.sites, 1);
}

#[test]
fn a_cold_site_with_witnesses_is_still_proven() {
    // No profile entry at all: the site is proven and inlined on its merits.
    let cost = InlineCost {
        code_size: 10,
        registers: 2,
    };
    let f = Fixture::with_calls(&[(1, 1, &[2])])
        .fact(T3Fact::ConstantCallee(vid(1), fid(7)))
        .fact(T3Fact::CallTarget(vid(1), fid(7)))
        .summary_for(fid(7), EffectSummary::pure())
        .cost(fid(7), cost);
    let report = run_verified(&f);
    assert_eq!(report.applied.len(), 1);
    assert!(matches!(
        report.applied[0],
        T3Transform::InlineCall { .. }
    ));
}

// ---------------------------------------------------------------------------
// 4. Constant-argument specialization
// ---------------------------------------------------------------------------

#[test]
fn constant_argument_specialization_lands() {
    let f = Fixture::with_calls(&[(1, 1, &[2])])
        .fact(T3Fact::ConstantCallee(vid(1), fid(7)))
        .fact(T3Fact::CallTarget(vid(1), fid(7)))
        .summary_for(fid(7), EffectSummary::pure())
        .constant(vid(2), T3Const::Int(5));
    let report = run_verified(&f);
    assert_eq!(report.applied.len(), 1);
    assert!(matches!(
        report.applied[0],
        T3Transform::ConstantArgCall { .. }
    ));
    assert_eq!(report.stats.const_arg_specialized, 1);
}

#[test]
fn a_non_constant_argument_is_not_specialized() {
    let f = Fixture::with_calls(&[(1, 1, &[2])])
        .fact(T3Fact::ConstantCallee(vid(1), fid(7)))
        .fact(T3Fact::CallTarget(vid(1), fid(7)))
        .summary_for(fid(7), EffectSummary::pure());
    let report = run_verified(&f);
    // No constant argument: the chain falls through to the direct call.
    assert_eq!(report.applied.len(), 1);
    assert!(matches!(
        report.applied[0],
        T3Transform::DirectCall { .. }
    ));
}

// ---------------------------------------------------------------------------
// 5. Intrinsic lowering
// ---------------------------------------------------------------------------

#[test]
fn every_table_intrinsic_lowers_with_a_number_argument() {
    for id in INTRINSIC_TABLE {
        let f = Fixture::with_calls(&[(1, 1, &[2])])
            .fact(T3Fact::ExactIntrinsic(vid(1), *id))
            .fact(T3Fact::ArgExactType(vid(2), "Float64"));
        let report = run_verified(&f);
        assert_eq!(report.applied.len(), 1, "{}", id.name());
        let T3Transform::IntrinsicLower { intrinsic, .. } = &report.applied[0] else {
            panic!("{}: expected an intrinsic lowering", id.name());
        };
        assert_eq!(*intrinsic, *id);
        assert_eq!(report.stats.intrinsics_lowered, 1);
    }
}

#[test]
fn a_builtin_outside_the_table_is_never_lowered() {
    // No `ExactIntrinsic` witness exists for anything outside the table, so
    // the site cannot even become a candidate.
    let f = Fixture::with_calls(&[(1, 1, &[2])])
        .fact(T3Fact::ArgExactType(vid(2), "Float64"));
    let report = run_verified(&f);
    assert!(report.applied.is_empty());
    assert_eq!(report.helper_calls, vec![iid(1)]);
}

#[test]
fn a_mutated_object_world_invalidates_builtin_identity() {
    let mut f = Fixture::with_calls(&[(1, 1, &[2])])
        .fact(T3Fact::ExactIntrinsic(vid(1), IntrinsicId::MathSqrt))
        .fact(T3Fact::ArgExactType(vid(2), "Float64"));
    f.world.mutations.insert(MutationKind::Object);
    let report = run_verified(&f);
    assert!(report.applied.is_empty());
    assert_eq!(report.helper_calls, vec![iid(1)]);
}

// ---------------------------------------------------------------------------
// Adversarial: tampered reports the checker must reject (F3)
// ---------------------------------------------------------------------------

#[test]
fn the_checker_rejects_a_refinement_the_summary_does_not_license() {
    let f = Fixture::with_calls(&[(1, 1, &[2])])
        .fact(T3Fact::ConstantCallee(vid(1), fid(7)))
        .fact(T3Fact::CallTarget(vid(1), fid(7)))
        .summary_for(fid(7), EffectSummary::pure());
    let (mut report, _v) = f.run();
    assert_eq!(report.applied.len(), 1);
    // Tamper: claim the call is pure when the callee may throw.
    let mut lying = EffectSummary::pure();
    lying.may_throw = true;
    *report.effects_after.get_mut(&iid(1)).unwrap() = lying;
    let err = verify_t3::verify_t3_pass(&report, &f.ctx())
        .expect_err("a refinement the summary does not license must be rejected");
    assert!(
        matches!(
            err,
            verify_t3::T3VerifyError::EffectMismatch { inst, .. } if inst == iid(1)
        ),
        "got {err:?}"
    );
}

#[test]
fn the_checker_rejects_a_transform_naming_the_wrong_operands() {
    let f = Fixture::with_calls(&[(1, 1, &[2])])
        .fact(T3Fact::ConstantCallee(vid(1), fid(7)))
        .fact(T3Fact::CallTarget(vid(1), fid(7)))
        .summary_for(fid(7), EffectSummary::pure());
    let (mut report, _v) = f.run();
    assert_eq!(report.applied.len(), 1);
    // Tamper: retarget the transform at a different callee value.
    if let T3Transform::DirectCall { callee, .. } = &mut report.applied[0] {
        *callee = vid(99);
    } else {
        panic!("expected a direct call");
    }
    let err = verify_t3::verify_t3_pass(&report, &f.ctx())
        .expect_err("a rule that does not match the op must be rejected");
    assert!(
        matches!(err, verify_t3::T3VerifyError::UnapprovedRule { .. }),
        "got {err:?}"
    );
}

#[test]
fn the_checker_rejects_a_dropped_witness() {
    let f = Fixture::with_calls(&[(1, 1, &[2])])
        .fact(T3Fact::ConstantCallee(vid(1), fid(7)))
        .fact(T3Fact::CallTarget(vid(1), fid(7)))
        .summary_for(fid(7), EffectSummary::pure());
    let (report, _v) = f.run();
    assert_eq!(report.applied.len(), 1);
    // Tamper: remove the CallTarget witness from the checker's fact set.
    let mut facts = f.supplied.clone();
    facts.remove(&T3Fact::CallTarget(vid(1), fid(7)));
    let ctx = verify_t3::T3VerifyCtx {
        facts: &facts,
        ..f.ctx()
    };
    let err = verify_t3::verify_t3_pass(&report, &ctx)
        .expect_err("a missing witness must be rejected");
    assert!(
        matches!(
            err,
            verify_t3::T3VerifyError::MissingFact { inst, .. } if inst == iid(1)
        ),
        "got {err:?}"
    );
}

#[test]
fn the_checker_rejects_a_summary_that_hides_reentrancy() {
    let mut callee = EffectSummary::pure();
    callee.may_call_user_code = true; // may_reenter stays false — a lie
    let f = Fixture::with_calls(&[(1, 1, &[2])])
        .fact(T3Fact::ConstantCallee(vid(1), fid(7)))
        .fact(T3Fact::CallTarget(vid(1), fid(7)))
        .summary_for(fid(7), callee);
    let (report, _v) = f.run();
    // The pass refuses the inconsistent summary, so the site falls back.
    assert!(report.applied.is_empty());
    assert_eq!(report.helper_calls, vec![iid(1)]);
    // And the checker refuses it too, independently.
    let err = verify_t3::verify_t3_pass(&report, &f.ctx())
        .expect_err("an inconsistent summary must be rejected");
    assert!(
        matches!(
            err,
            verify_t3::T3VerifyError::CalleeContractViolated { .. }
        ),
        "got {err:?}"
    );
}

#[test]
fn the_checker_rejects_a_coverage_gap() {
    let f = Fixture::with_calls(&[(1, 1, &[2])])
        .fact(T3Fact::ConstantCallee(vid(1), fid(7)))
        .fact(T3Fact::CallTarget(vid(1), fid(7)))
        .summary_for(fid(7), EffectSummary::pure());
    let (mut report, _v) = f.run();
    assert_eq!(report.applied.len(), 1);
    // Tamper: drop the helper fallback so the site is double-counted.
    report.helper_calls.push(iid(1));
    let err = verify_t3::verify_t3_pass(&report, &f.ctx())
        .expect_err("a double-handled call must be rejected");
    assert!(
        matches!(err, verify_t3::T3VerifyError::DoubleHandled { inst } if inst == iid(1)),
        "got {err:?}"
    );
}

#[test]
fn the_checker_rejects_an_inlining_cost_that_was_not_measured() {
    let f = Fixture::with_calls(&[(1, 1, &[2])])
        .fact(T3Fact::ConstantCallee(vid(1), fid(7)))
        .fact(T3Fact::CallTarget(vid(1), fid(7)))
        .summary_for(fid(7), EffectSummary::pure())
        .cost(
            fid(7),
            InlineCost {
                code_size: 10,
                registers: 2,
            },
        );
    let (mut report, _v) = f.run();
    assert!(
        matches!(report.applied.first(), Some(T3Transform::InlineCall { .. })),
        "the default budget admits the measured cost"
    );
    // Tamper: inflate the declared cost after the fact.
    if let Some(T3Transform::InlineCall { cost, .. }) = report.applied.first_mut() {
        cost.code_size += 1_000;
    }
    let err = verify_t3::verify_t3_pass(&report, &f.ctx())
        .expect_err("an unmeasured cost must be rejected");
    assert!(
        matches!(
            err,
            verify_t3::T3VerifyError::CostMismatch { inst, .. } if inst == iid(1)
        ),
        "got {err:?}"
    );
}

#[test]
fn inlining_without_a_measured_cost_falls_back_rather_than_estimating() {
    // The estimate exists for planning, but an inlining is only admitted
    // against a cost the caller actually measured (BASELINE admission gate:
    // native code size / compilation time). A missing measurement is a
    // witness failure, so the chain cascades to the direct call — it is not
    // a budget exhaustion, which alone keeps the generic path.
    let f = Fixture::with_calls(&[(1, 1, &[2])])
        .fact(T3Fact::ConstantCallee(vid(1), fid(7)))
        .fact(T3Fact::CallTarget(vid(1), fid(7)))
        .summary_for(fid(7), EffectSummary::pure());
    let report = run_verified(&f);
    assert_eq!(report.applied.len(), 1);
    assert!(
        matches!(report.applied[0], T3Transform::DirectCall { .. }),
        "the site is still proven, just not inlined"
    );
    assert_eq!(report.stats.inlined, 0);
    assert_eq!(report.budget_used, BudgetUse::default());
}

#[test]
fn the_checker_rejects_a_non_deterministic_clone_identity() {
    let f = Fixture::with_calls(&[(1, 1, &[2])])
        .fact(T3Fact::ConstantCallee(vid(1), fid(7)))
        .fact(T3Fact::CallTarget(vid(1), fid(7)))
        .summary_for(fid(7), EffectSummary::pure())
        .constant(vid(2), T3Const::Int(5));
    let (mut report, _v) = f.run();
    assert!(matches!(
        report.applied.first(),
        Some(T3Transform::ConstantArgCall { .. })
    ));
    // Tamper: a process-local clone id (F6).
    if let Some(T3Transform::ConstantArgCall { clone_id, .. }) = report.applied.first_mut() {
        *clone_id = fid(0xdead_beef);
    }
    let err = verify_t3::verify_t3_pass(&report, &f.ctx())
        .expect_err("a non-deterministic clone identity must be rejected");
    assert!(
        matches!(
            err,
            verify_t3::T3VerifyError::CloneIdNotDeterministic { .. }
        ),
        "got {err:?}"
    );
}

#[test]
fn the_checker_rejects_an_intrinsic_with_a_non_number_argument() {
    let f = Fixture::with_calls(&[(1, 1, &[2])])
        .fact(T3Fact::ExactIntrinsic(vid(1), IntrinsicId::MathSqrt))
        .fact(T3Fact::ArgExactType(vid(2), "Float64"));
    let (mut report, _v) = f.run();
    assert_eq!(report.applied.len(), 1);
    // Tamper: drop the argument witness from the checker's fact set.
    let mut facts = f.supplied.clone();
    facts.remove(&T3Fact::ArgExactType(vid(2), "Float64"));
    let ctx = verify_t3::T3VerifyCtx {
        facts: &facts,
        ..f.ctx()
    };
    let err = verify_t3::verify_t3_pass(&report, &ctx)
        .expect_err("a non-number intrinsic argument must be rejected");
    assert!(
        matches!(
            err,
            verify_t3::T3VerifyError::IntrinsicArgNotNumber { .. }
        ),
        "got {err:?}"
    );
}

#[test]
fn the_checker_rejects_a_stale_shape_witness() {
    // A re-entering instruction runs *between* the callee's definition and
    // the call: the shape→code mapping is only proven for the world as
    // observed at the definition (finding F1, C1).
    let mut f = Fixture::with_calls(&[(2, 1, &[3])])
        .fact(T3Fact::CalleeShape(vid(1), sid(2)))
        .fact(T3Fact::ShapeCallTarget(sid(2), fid(7)))
        .fact(T3Fact::CallTarget(vid(1), fid(7)))
        .summary_for(fid(7), EffectSummary::pure());
    let mut reentrant = EffectSummary::pure();
    reentrant.may_call_user_code = true;
    reentrant.may_reenter = true;
    // A property load (a getter) sitting between the definition and the call.
    let between = iid(1500);
    f.insts.insert(
        between,
        PcOp::GetProp {
            obj: vid(1),
            key: vid(3),
        },
    );
    f.inst_block.insert(between, BlockId(0));
    f.effects.insert(between, reentrant);
    f.cfg.block_mut(BlockId(0)).instructions.insert(1, between);
    f.func.insts.insert(
        between,
        PcOp::GetProp {
            obj: vid(1),
            key: vid(3),
        },
    );
    f.func.blocks.get_mut(&BlockId(0)).unwrap().insert(1, between);
    let report = run_verified(&f);
    assert!(
        report.applied.is_empty(),
        "a stale shape witness must not license a guarded rewrite"
    );
    assert_eq!(report.helper_calls, vec![iid(2)]);
}

// ---------------------------------------------------------------------------
// Determinism
// ---------------------------------------------------------------------------

#[test]
fn the_pass_is_deterministic() {
    let build = || {
        Fixture::with_calls(&[(1, 1, &[2]), (2, 3, &[4])])
            .fact(T3Fact::ConstantCallee(vid(1), fid(7)))
            .fact(T3Fact::CallTarget(vid(1), fid(7)))
            .fact(T3Fact::ConstantCallee(vid(3), fid(8)))
            .fact(T3Fact::CallTarget(vid(3), fid(8)))
            .summary_for(fid(7), EffectSummary::pure())
            .summary_for(fid(8), EffectSummary::pure())
            .cost(
                fid(7),
                InlineCost {
                    code_size: 10,
                    registers: 2,
                },
            )
            .cost(
                fid(8),
                InlineCost {
                    code_size: 12,
                    registers: 2,
                },
            )
    };
    let a = run_verified(&build());
    let b = run_verified(&build());
    assert_eq!(a.applied, b.applied);
    assert_eq!(a.helper_calls, b.helper_calls);
    assert_eq!(a.budget_used, b.budget_used);
    assert_eq!(a.stats, b.stats);
    assert_eq!(a.fact_refs, b.fact_refs);
}

#[test]
fn discovery_finds_every_call_and_nothing_else() {
    let mut f = Fixture::with_calls(&[(1, 1, &[2]), (5, 3, &[4, 6])]);
    // A non-call instruction must be ignored.
    f.insts.insert(
        iid(3),
        PcOp::Add {
            a: vid(1),
            b: vid(2),
        },
    );
    f.inst_block.insert(iid(3), BlockId(0));
    f.cfg.block_mut(BlockId(0)).instructions.push(iid(3));
    let sites = discover_t3_sites(&f.input());
    assert_eq!(sites.len(), 2);
    assert_eq!(sites[0].inst, iid(1));
    assert_eq!(sites[1].inst, iid(5));
    assert_eq!(sites[1].args, vec![vid(4), vid(6)]);
}