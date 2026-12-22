//! End-to-end DPS plan tests: the planner proposes, the independent verifier
//! disposes (findings F3 and F6).
//!
//! The witness cases prove an honest plan — native where every witness is
//! present, helper calls where one is absent — verifies. The adversarial
//! cases prove that a plan edited after the fact (a tampered artifact, a
//! forged `Direct` entry, an effect removal the witnesses do not license, a
//! native function that quietly calls the VM, a budget overrun, a wrong
//! dependency hash) is rejected rather than trusted.

use jx_ir::ir::facts::grammar::FuncId;
use jx_ir::ir::pcssa::effects::{EffectSummary, Location};
use jx_ir::ir::pcssa::ids::{InstId, ValueId};
use jx_ir::ir::pcssa::ops::{PcConst, PcOp};
use jx_ir::ir::summary::deps::DependencyGraph;
use jx_ir::ir::summary::dps::{
    compute_dps_hash, plan_dps, AdmittedPackage, DecisionReason, DpsFunctionInput, DpsInput,
    DpsPlan, DpsPolicy, ExecutionChoice, FactRef, OpChoice, DPS_MANIFEST_ENTRY_NAME,
    DPS_PLAN_VERSION,
};
use jx_ir::ir::summary::serialize::FunctionSummary;
use jx_ir::ir::summary::world::WorldState;
use jx_ir::ir::types::Type;
use jx_ir::opt::t1_numeric::T1Fact;
use jx_ir::verify::dps::{verify_dps_plan, DpsVerifyError};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

fn vid(n: u32) -> ValueId {
    ValueId(n)
}
fn iid(n: u32) -> InstId {
    InstId(n)
}

fn world_state() -> WorldState {
    WorldState {
        version: 1,
        world_hash: [7u8; 32],
        mutations: BTreeSet::new(),
    }
}

fn full_facts() -> HashSet<T1Fact> {
    [
        T1Fact::NonNull(vid(1)),
        T1Fact::TypedArrayKind(vid(1), "Float64Array"),
        T1Fact::StableBacking(vid(1)),
        T1Fact::GcPin(vid(1)),
        T1Fact::ExactInteger(vid(2)),
        T1Fact::IntRange(vid(2), 0, 99),
        // Half-open: the inclusive interval [0, 99] is licensed by [0, 100).
        T1Fact::InBounds(vid(2), 0, 100),
        T1Fact::NoByteOffsetOverflow(vid(1), vid(2), 8),
    ]
    .into_iter()
    .collect()
}

fn effects() -> HashMap<InstId, EffectSummary> {
    let mut e = EffectSummary::pure();
    e.may_throw = true;
    e.may_call_user_code = true;
    e.reads.insert(Location::Elements(vid(1)));
    let mut m = HashMap::new();
    m.insert(iid(0), e);
    m.insert(iid(1), EffectSummary::pure());
    m
}

fn summary(fid: FuncId, name: &str, hash: u8) -> FunctionSummary {
    FunctionSummary {
        func_id: fid,
        name: name.to_string(),
        param_types: vec![],
        return_type: Type::I32 { range: None },
        effects: EffectSummary::pure(),
        facts: vec![],
        bytecode_hash: [0u8; 32],
        summary_hash: [hash; 32],
    }
}

/// One admitted function: a proven typed-array load plus a `Return`.
fn program(
    facts: HashSet<T1Fact>,
) -> (BTreeMap<FuncId, DpsFunctionInput>, DependencyGraph) {
    let mut ops = BTreeMap::new();
    ops.insert(iid(0), PcOp::TypedArrayLoad { arr: vid(1), idx: vid(2) });
    ops.insert(iid(1), PcOp::Return { val: Some(vid(3)) });
    let mut functions = BTreeMap::new();
    functions.insert(
        FuncId(1),
        DpsFunctionInput {
            func_id: FuncId(1),
            admitted: true,
            callees: vec![],
            facts,
            effects: effects(),
            ops,
        },
    );
    let mut summaries = DependencyGraph::default();
    summaries.nodes.insert(FuncId(1), summary(FuncId(1), "f1", 3));
    (functions, summaries)
}

fn input<'a>(
    functions: &'a BTreeMap<FuncId, DpsFunctionInput>,
    summaries: &'a DependencyGraph,
    world: &'a WorldState,
) -> DpsInput<'a> {
    DpsInput {
        functions,
        world_state: world,
        summaries,
    }
}

// ---------------------------------------------------------------------------
// Witness cases: an honest plan verifies.
// ---------------------------------------------------------------------------

#[test]
fn honest_plan_verifies() {
    let (functions, summaries) = program(full_facts());
    let world = world_state();
    let policy = DpsPolicy::default();
    let plan = plan_dps(&input(&functions, &summaries, &world), &policy);
    verify_dps_plan(&plan, &input(&functions, &summaries, &world), &policy)
        .expect("an honest plan must verify");

    let f = plan.function(FuncId(1)).expect("planned");
    assert_eq!(f.choice, ExecutionChoice::Native);
    assert_eq!(f.reason, DecisionReason::FactsComplete);
    assert_eq!(f.direct_ops, 1);
    assert_eq!(f.helper_ops, 1);
    // The direct entry names its witnesses and the effects it removes.
    let direct = f.ops.iter().find(|o| o.choice == OpChoice::Direct).expect("direct");
    assert!(!direct.facts.is_empty());
    assert!(direct.dropped.contains(&"may_throw".to_string()));
    assert!(direct.dropped.contains(&"may_call_user_code".to_string()));
    // F6: per-variant build deps, not process-local identities.
    assert_eq!(f.dep_hashes, vec![[3u8; 32]]);
}

#[test]
fn honest_fallback_plan_verifies() {
    let mut facts = full_facts();
    facts.remove(&T1Fact::GcPin(vid(1)));
    let (functions, summaries) = program(facts);
    let world = world_state();
    let policy = DpsPolicy::default();
    let plan = plan_dps(&input(&functions, &summaries, &world), &policy);
    verify_dps_plan(&plan, &input(&functions, &summaries, &world), &policy)
        .expect("an honest fallback must verify");

    let f = plan.function(FuncId(1)).expect("planned");
    assert_eq!(f.direct_ops, 0);
    let helper = f.ops.iter().find(|o| o.inst == iid(0)).expect("op");
    assert_eq!(helper.choice, OpChoice::HelperCall);
    match &helper.reason {
        DecisionReason::MissingFact(name) => assert!(name.contains("GcPin"), "reason: {name}"),
        other => panic!("expected MissingFact, got {other:?}"),
    }
}

#[test]
fn plan_round_trips_through_the_artifact_payload() {
    let (functions, summaries) = program(full_facts());
    let world = world_state();
    let policy = DpsPolicy::default();
    let plan = plan_dps(&input(&functions, &summaries, &world), &policy);

    let bytes = plan.to_bytes();
    let back = DpsPlan::from_bytes(&bytes).expect("decode");
    assert_eq!(back, plan);
    assert_eq!(compute_dps_hash(&back), plan.plan_hash);
    verify_dps_plan(&back, &input(&functions, &summaries, &world), &policy)
        .expect("a decoded plan must verify");

    // The manifest carries it as a C3 Metadata entry.
    let (name, payload) = plan.manifest_entry();
    assert_eq!(name, DPS_MANIFEST_ENTRY_NAME);
    assert_eq!(payload, bytes);
    assert_eq!(plan.manifest_hash(), *blake3::hash(&bytes).as_bytes());
}

#[test]
fn fact_refs_round_trip_for_the_closed_vocabulary() {
    for f in full_facts() {
        let r = FactRef::from_t1_fact(&f).expect("mirror");
        assert_eq!(r.to_t1_fact(), Some(f), "round trip {f:?}");
    }
    // An unknown kind is reported, never guessed.
    assert_eq!(
        FactRef::ExactType(1, "Float32Array".to_string()).to_t1_fact(),
        None
    );
}

#[test]
fn policy_without_the_t1_package_plans_no_direct_ops() {
    let (functions, summaries) = program(full_facts());
    let world = world_state();
    let policy = DpsPolicy {
        admitted_packages: Vec::new(),
        ..DpsPolicy::default()
    };
    let plan = plan_dps(&input(&functions, &summaries, &world), &policy);
    verify_dps_plan(&plan, &input(&functions, &summaries, &world), &policy)
        .expect("a conservative plan must verify");
    let f = plan.function(FuncId(1)).expect("planned");
    assert_eq!(f.direct_ops, 0);
    assert_eq!(f.helper_ops, 2);
    // Every op is a helper call with a specific, non-clear reason: the
    // eligible load names its incomplete witnesses, the `Return` names the
    // absent package.
    assert!(f
        .ops
        .iter()
        .all(|o| o.choice == OpChoice::HelperCall
            && !matches!(o.reason, DecisionReason::FactsComplete)));
    assert_eq!(policy.admitted_packages, Vec::<AdmittedPackage>::new());
}

// ---------------------------------------------------------------------------
// Adversarial cases: tampered plans are rejected.
// ---------------------------------------------------------------------------

/// Re-hash a tampered plan so that only the substantive check can fire.
fn rehash(plan: &mut DpsPlan) {
    plan.plan_hash = compute_dps_hash(plan);
}

#[test]
fn adversarial_tampered_plan_is_rejected() {
    let (functions, summaries) = program(full_facts());
    let world = world_state();
    let policy = DpsPolicy::default();
    let mut plan = plan_dps(&input(&functions, &summaries, &world), &policy);
    plan.functions.get_mut(&FuncId(1)).expect("f").direct_ops = 99;
    // NOTE: deliberately NOT re-hashed — this is the artifact-tampering case.
    assert_eq!(
        verify_dps_plan(&plan, &input(&functions, &summaries, &world), &policy),
        Err(DpsVerifyError::PlanHashMismatch)
    );
}

#[test]
fn adversarial_future_plan_version_is_rejected() {
    let (functions, summaries) = program(full_facts());
    let world = world_state();
    let policy = DpsPolicy::default();
    let mut plan = plan_dps(&input(&functions, &summaries, &world), &policy);
    plan.version = DPS_PLAN_VERSION + 1;
    rehash(&mut plan);
    assert_eq!(
        verify_dps_plan(&plan, &input(&functions, &summaries, &world), &policy),
        Err(DpsVerifyError::VersionMismatch {
            found: DPS_PLAN_VERSION + 1,
            expected: DPS_PLAN_VERSION,
        })
    );
}

#[test]
fn adversarial_forged_direct_entry_is_rejected() {
    let (functions, summaries) = program(full_facts());
    let world = world_state();
    let policy = DpsPolicy::default();
    let mut plan = plan_dps(&input(&functions, &summaries, &world), &policy);
    let f = plan.functions.get_mut(&FuncId(1)).expect("f");
    // Forge a Direct entry for the `Return`, which no package covers.
    f.ops[1].choice = OpChoice::Direct;
    f.ops[1].reason = DecisionReason::FactsComplete;
    f.ops[1].dropped = vec!["may_throw".to_string()];
    f.direct_ops = 2;
    f.helper_ops = 0;
    rehash(&mut plan);
    assert_eq!(
        verify_dps_plan(&plan, &input(&functions, &summaries, &world), &policy),
        Err(DpsVerifyError::PackageNotAdmitted {
            func: "FuncId(1)".to_string(),
            inst: iid(1),
        })
    );
}

#[test]
fn adversarial_unlicensed_effect_removal_is_rejected() {
    let (functions, summaries) = program(full_facts());
    let world = world_state();
    let policy = DpsPolicy::default();
    let mut plan = plan_dps(&input(&functions, &summaries, &world), &policy);
    let f = plan.functions.get_mut(&FuncId(1)).expect("f");
    // Claim an effect removal the refinement does not perform.
    f.ops[0].dropped = vec!["may_allocate".to_string()];
    rehash(&mut plan);
    assert_eq!(
        verify_dps_plan(&plan, &input(&functions, &summaries, &world), &policy),
        Err(DpsVerifyError::DroppedFieldsMismatch {
            func: "FuncId(1)".to_string(),
            inst: iid(0),
            claimed: vec!["may_allocate".to_string()],
            actual: vec!["may_call_user_code".to_string(), "may_throw".to_string()],
        })
    );
}

#[test]
fn adversarial_forced_fallback_where_a_proof_existed_is_rejected() {
    let (functions, summaries) = program(full_facts());
    let world = world_state();
    let policy = DpsPolicy::default();
    let mut plan = plan_dps(&input(&functions, &summaries, &world), &policy);
    let f = plan.functions.get_mut(&FuncId(1)).expect("f");
    f.ops[0].choice = OpChoice::HelperCall;
    f.ops[0].reason = DecisionReason::MissingFact("nothing".to_string());
    f.ops[0].facts = Vec::new();
    f.ops[0].dropped = Vec::new();
    f.direct_ops = 0;
    f.helper_ops = 2;
    rehash(&mut plan);
    assert_eq!(
        verify_dps_plan(&plan, &input(&functions, &summaries, &world), &policy),
        Err(DpsVerifyError::HelperCallUnjustified {
            func: "FuncId(1)".to_string(),
            inst: iid(0),
        })
    );
}

#[test]
fn adversarial_helper_reason_naming_a_present_witness_is_rejected() {
    let (functions, summaries) = program(full_facts());
    let world = world_state();
    let policy = DpsPolicy::default();
    let mut plan = plan_dps(&input(&functions, &summaries, &world), &policy);
    let f = plan.functions.get_mut(&FuncId(1)).expect("f");
    f.ops[0].choice = OpChoice::HelperCall;
    // GcPin IS present, so this reason is a lie.
    f.ops[0].reason = DecisionReason::MissingFact("GcPin(ValueId(1))".to_string());
    f.ops[0].facts = Vec::new();
    f.ops[0].dropped = Vec::new();
    f.direct_ops = 0;
    f.helper_ops = 2;
    rehash(&mut plan);
    assert_eq!(
        verify_dps_plan(&plan, &input(&functions, &summaries, &world), &policy),
        Err(DpsVerifyError::HelperCallUnjustified {
            func: "FuncId(1)".to_string(),
            inst: iid(0),
        })
    );
}

#[test]
fn adversarial_dropped_op_entry_is_rejected() {
    let (functions, summaries) = program(full_facts());
    let world = world_state();
    let policy = DpsPolicy::default();
    let mut plan = plan_dps(&input(&functions, &summaries, &world), &policy);
    let f = plan.functions.get_mut(&FuncId(1)).expect("f");
    f.ops.remove(0); // the load is no longer planned
    f.helper_ops = 0;
    rehash(&mut plan);
    assert_eq!(
        verify_dps_plan(&plan, &input(&functions, &summaries, &world), &policy),
        Err(DpsVerifyError::OpCoverageGap {
            func: "FuncId(1)".to_string(),
            inst: iid(0),
        })
    );
}

#[test]
fn adversarial_native_function_calling_a_vm_callee_is_rejected() {
    let (mut functions, mut summaries) = program(full_facts());
    functions.get_mut(&FuncId(1)).expect("f").callees = vec![FuncId(2)];
    let mut ops2 = BTreeMap::new();
    ops2.insert(iid(0), PcOp::Const { val: PcConst::Int(1) });
    functions.insert(
        FuncId(2),
        DpsFunctionInput {
            func_id: FuncId(2),
            admitted: false,
            callees: vec![],
            facts: HashSet::new(),
            effects: HashMap::new(),
            ops: ops2,
        },
    );
    summaries.nodes.insert(FuncId(2), summary(FuncId(2), "f2", 4));
    summaries.edges.insert(FuncId(1), vec![FuncId(2)]);
    let world = world_state();
    let policy = DpsPolicy::default();

    // The honest plan falls back for f1.
    let honest = plan_dps(&input(&functions, &summaries, &world), &policy);
    assert_eq!(
        honest.function(FuncId(1)).expect("f1").reason,
        DecisionReason::CalleeNotSpecialized(FuncId(2))
    );
    verify_dps_plan(&honest, &input(&functions, &summaries, &world), &policy)
        .expect("the honest fallback must verify");

    // Forge f1 as Native anyway.
    let mut forged = honest;
    let f1 = forged.functions.get_mut(&FuncId(1)).expect("f1");
    f1.choice = ExecutionChoice::Native;
    f1.reason = DecisionReason::FactsComplete;
    rehash(&mut forged);
    assert_eq!(
        verify_dps_plan(&forged, &input(&functions, &summaries, &world), &policy),
        Err(DpsVerifyError::NativeUnjustified {
            func: "FuncId(1)".to_string(),
            detail: "callee FuncId(2) is not native".to_string(),
        })
    );
}

#[test]
fn adversarial_native_past_the_budget_is_rejected() {
    let (mut functions, summaries) = program(full_facts());
    functions.insert(
        FuncId(2),
        DpsFunctionInput {
            func_id: FuncId(2),
            admitted: true,
            callees: vec![],
            facts: full_facts(),
            effects: effects(),
            ops: {
                let mut m = BTreeMap::new();
                m.insert(iid(0), PcOp::TypedArrayLoad { arr: vid(1), idx: vid(2) });
                m
            },
        },
    );
    let world = world_state();
    let policy = DpsPolicy {
        max_native_functions: Some(1),
        ..DpsPolicy::default()
    };
    let mut plan = plan_dps(&input(&functions, &summaries, &world), &policy);
    let f2 = plan.functions.get_mut(&FuncId(2)).expect("f2");
    f2.choice = ExecutionChoice::Native;
    f2.reason = DecisionReason::FactsComplete;
    rehash(&mut plan);
    assert_eq!(
        verify_dps_plan(&plan, &input(&functions, &summaries, &world), &policy),
        Err(DpsVerifyError::NativeUnjustified {
            func: "FuncId(2)".to_string(),
            detail: "native-function budget exhausted".to_string(),
        })
    );
}

#[test]
fn adversarial_vm_reason_that_names_no_failing_precondition_is_rejected() {
    let (functions, summaries) = program(full_facts());
    let world = world_state();
    let policy = DpsPolicy::default();
    let mut plan = plan_dps(&input(&functions, &summaries, &world), &policy);
    let f = plan.functions.get_mut(&FuncId(1)).expect("f");
    f.choice = ExecutionChoice::Vm;
    f.reason = DecisionReason::NotAdmitted; // but the function IS admitted
    rehash(&mut plan);
    assert_eq!(
        verify_dps_plan(&plan, &input(&functions, &summaries, &world), &policy),
        Err(DpsVerifyError::VmReasonInconsistent {
            func: "FuncId(1)".to_string(),
            reason: "NotAdmitted".to_string(),
        })
    );
}

#[test]
fn adversarial_wrong_dependency_hashes_are_rejected() {
    let (functions, summaries) = program(full_facts());
    let world = world_state();
    let policy = DpsPolicy::default();
    let mut plan = plan_dps(&input(&functions, &summaries, &world), &policy);
    plan.functions
        .get_mut(&FuncId(1))
        .expect("f")
        .dep_hashes = vec![[9u8; 32]];
    rehash(&mut plan);
    assert_eq!(
        verify_dps_plan(&plan, &input(&functions, &summaries, &world), &policy),
        Err(DpsVerifyError::DepHashMismatch {
            func: "FuncId(1)".to_string(),
        })
    );
}

#[test]
fn adversarial_plan_for_an_unknown_function_is_rejected() {
    let (functions, summaries) = program(full_facts());
    let world = world_state();
    let policy = DpsPolicy::default();
    let mut plan = plan_dps(&input(&functions, &summaries, &world), &policy);
    let mut ghost = plan.function(FuncId(1)).expect("f").clone();
    ghost.func_id = FuncId(77);
    plan.functions.insert(FuncId(77), ghost);
    rehash(&mut plan);
    assert_eq!(
        verify_dps_plan(&plan, &input(&functions, &summaries, &world), &policy),
        Err(DpsVerifyError::FunctionSetMismatch {
            missing: Vec::new(),
            extra: vec!["FuncId(77)".to_string()],
        })
    );
}

#[test]
fn adversarial_native_in_a_mismatched_world_is_rejected() {
    let (functions, summaries) = program(full_facts());
    // The recorded world is a different version than the policy allows.
    let world = WorldState {
        version: 9,
        world_hash: [7u8; 32],
        mutations: BTreeSet::new(),
    };
    let policy = DpsPolicy::default();
    let honest = plan_dps(&input(&functions, &summaries, &world), &policy);
    assert_eq!(
        honest.function(FuncId(1)).expect("f").choice,
        ExecutionChoice::Vm
    );
    verify_dps_plan(&honest, &input(&functions, &summaries, &world), &policy)
        .expect("the honest fallback must verify");

    // Forge Native in the mismatched world.
    let mut forged = honest;
    let f = forged.functions.get_mut(&FuncId(1)).expect("f");
    f.choice = ExecutionChoice::Native;
    f.reason = DecisionReason::FactsComplete;
    rehash(&mut forged);
    assert_eq!(
        verify_dps_plan(&forged, &input(&functions, &summaries, &world), &policy),
        Err(DpsVerifyError::NativeUnjustified {
            func: "FuncId(1)".to_string(),
            detail: "world state does not match the policy".to_string(),
        })
    );
}

#[test]
fn adversarial_unmodeled_op_blocks_native() {
    let (mut functions, summaries) = program(full_facts());
    functions
        .get_mut(&FuncId(1))
        .expect("f")
        .ops
        .insert(iid(2), PcOp::Other);
    let world = world_state();
    let policy = DpsPolicy::default();
    let plan = plan_dps(&input(&functions, &summaries, &world), &policy);
    let f = plan.function(FuncId(1)).expect("f");
    assert_eq!(f.choice, ExecutionChoice::Vm);
    assert!(matches!(f.reason, DecisionReason::UnmodeledOp(_)));
    verify_dps_plan(&plan, &input(&functions, &summaries, &world), &policy)
        .expect("the honest fallback must verify");
}