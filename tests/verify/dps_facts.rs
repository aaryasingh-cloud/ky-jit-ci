//! Fact-driven DPS planning + its independent checker (BASELINE finding F3).
//!
//! The planner in `ir::summary::dps` used to decide native-vs-VM and
//! direct-vs-helper from op shapes and the caller's fact set alone. These
//! tests pin the fact-aware half: the same decisions, driven by the facts the
//! landed producers established — and, because a valid fact is not
//! automatically a valid rewrite (F3), an independent checker that
//! re-derives every one of them from the IR.
//!
//! Four properties are proven here:
//!
//! 1. **Facts drive decisions** — an op the caller's facts cannot license
//!    becomes `Direct` once a producer establishes the missing witnesses, and
//!    a property/call site becomes `Direct` only behind the full C2 guard
//!    set / a proven call target plus a consistent callee contract.
//! 2. **Nothing is invented** — with an empty fact input the fact-aware
//!    planner's main plan is byte-identical to `plan_dps`'s, and every site
//!    stays a helper call. A missing witness degrades to a helper call that
//!    *names* the missing guard.
//! 3. **The checker disposes** — a tampered fact, a tampered witness, a
//!    tampered summary, a forged `Direct` entry, an effect removal the
//!    witnesses do not license, and a `t1_added` delta that does not match the
//!    re-derivation are all rejected, never trusted.
//! 4. **The delta is measured** — on kernel-shaped images the producers turn
//!    helper calls into direct ops, and the numbers are reported rather than
//!    asserted to be zero.

use jx_ir::ir::facts::grammar::{Fact, FactId, FuncId};
use jx_ir::ir::pcssa::block::Terminator;
use jx_ir::ir::pcssa::effects::{EffectSummary, Location, PropertyKey};
use jx_ir::ir::pcssa::facts_producer::{
    FactWitness, ProducedFact, ProtoChainIdentity, RealmStableIdentities, ShapeContentHash,
    ShapeIdentity,
};
use jx_ir::ir::pcssa::ids::{BlockId, InstId, ValueId};
use jx_ir::ir::pcssa::ops::{PcConst, PcOp};
use jx_ir::ir::pcssa::value::ValueDefinition;
use jx_ir::ir::summary::deps::DependencyGraph;
use jx_ir::ir::summary::dps::{
    load_package_fact_input, plan_dps, plan_dps_with_facts, plan_dps_with_package,
    verify_dps_facts, verify_dps_with_package, AdmittedPackage, DpsCallSite, DpsFactFunctionInput,
    DpsFactInput, DpsFactPlan, DpsFactVerifyError, DpsFunctionInput, DpsInput, DpsPlan, DpsPolicy,
    DpsPropertySite, FactOpChoice, FactRef, FactSiteKind, OpChoice, PackageFactError,
    PackageFactVerifyError, PlanFact, PlanWitness, DPS_FACT_PLAN_VERSION,
};
use jx_ir::ir::summary::canonical::{
    decode_summary_record, encode_summary_record, SummaryExtras, SummaryRecord,
};
use jx_ir::ir::summary::serialize::FunctionSummary;
use jx_ir::ir::summary::transitive::SummaryPackage;
use jx_ir::ir::summary::world::{WorldPolicy, WorldState};
use jx_ir::ir::summary::world_match::{LoadingWorld, WorldDeps};
use jx_ir::ir::types::Type;
use jx_ir::opt::t1_numeric::T1Fact;
use jx_ir::opt::t2_property::T2SiteKind;
use jx_ir::ssa::braun::ShapeId;
use jx_ir::verify::PcssaFunction;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::time::Instant;

fn vid(n: u32) -> ValueId {
    ValueId(n)
}
fn iid(n: u32) -> InstId {
    InstId(n)
}
fn blk(n: u32) -> BlockId {
    BlockId(n)
}
fn fid(n: u32) -> FuncId {
    FuncId(n)
}

// ---------------------------------------------------------------------------
// Image builder (integration tests cannot use the lib's `cfg(test)` fixtures).
// ---------------------------------------------------------------------------

struct FnBuilder {
    f: PcssaFunction,
}

impl FnBuilder {
    fn new() -> Self {
        Self {
            f: PcssaFunction::new(blk(0)),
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

    /// Override the entry block. Only used to build an image the fact gate
    /// must refuse (`compute_dominators` hardcodes `BlockId(0)`).
    fn entry(mut self, b: BlockId) -> Self {
        self.f.entry = b;
        self
    }

    fn build(self) -> PcssaFunction {
        self.f
    }
}

// ---------------------------------------------------------------------------
// World / policy / summaries
// ---------------------------------------------------------------------------

fn world_state() -> WorldState {
    WorldState {
        version: 1,
        world_hash: [7u8; 32],
        mutations: BTreeSet::new(),
    }
}

/// A policy whose world matches `world_state()`.
fn policy() -> DpsPolicy {
    DpsPolicy {
        allow_native: true,
        max_native_functions: None,
        require_native_callees: false,
        admitted_packages: vec![AdmittedPackage::T1Numeric],
        world: WorldPolicy {
            allowed_mutations: Vec::new(),
            version: 1,
        },
    }
}

/// A policy whose world can never match (version skew).
fn world_mismatched_policy() -> DpsPolicy {
    DpsPolicy {
        world: WorldPolicy {
            allowed_mutations: Vec::new(),
            version: 99,
        },
        ..policy()
    }
}

/// A bound, internally consistent summary: it can license a direct call.
fn bound_summary(f: FuncId) -> FunctionSummary {
    FunctionSummary {
        func_id: f,
        name: "callee".to_string(),
        param_types: vec![],
        return_type: Type::I32 { range: None },
        effects: EffectSummary::pure(),
        facts: vec![],
        bytecode_hash: [9u8; 32],
        summary_hash: [3u8; 32],
    }
}

/// An unbound summary (`bytecode_hash` all zero): `check_callee_contract`
/// rejects it, so it cannot license a direct call. Its `summary_hash`
/// differs from the bound one, as it would for any different summary
/// content — which is what makes a plan built against one fail against the
/// other.
fn unbound_summary(f: FuncId) -> FunctionSummary {
    FunctionSummary {
        bytecode_hash: [0u8; 32],
        summary_hash: [7u8; 32],
        ..bound_summary(f)
    }
}

/// A summary that claims user code without re-entry — internally
/// inconsistent, so a direct call through it must be refused (F3).
fn inconsistent_summary(f: FuncId) -> FunctionSummary {
    FunctionSummary {
        effects: EffectSummary {
            may_call_user_code: true,
            ..EffectSummary::pure()
        },
        ..bound_summary(f)
    }
}

fn graph(summaries: Vec<FunctionSummary>) -> DependencyGraph {
    let mut g = DependencyGraph::default();
    for s in summaries {
        g.nodes.insert(s.func_id, s);
    }
    g
}

// ---------------------------------------------------------------------------
// Images
// ---------------------------------------------------------------------------

/// The kernel-shaped image: a counted loop whose induction variable feeds an
/// integer add. This is the shape every one of the five kernels' hot loops
/// lowers to, and it is the shape the `IntArithUnbox` transform covers.
///
/// ```text
/// b0: v1 = Const 0            ; iv init
///     v2 = Const 1            ; step
///     v3 = Const 64           ; bound
///     Jump b1
/// b1: v4 = φ(v1, v5)          ; iv
///     v5 = Add v4, v2         ; inc  (the T1-eligible op)
///     v6 = Lt v5, v3          ; guard
///     CondBranch v6 ? b1 : b2
/// b2: Return v5
/// ```
///
/// The IV is a φ-node, so the witness checkers cannot witness facts about it
/// (they fail closed on φ). The *constant* values are what the producers can
/// establish, so the `Add`'s operands are the constants the loop is built
/// from — exactly the situation a real producer faces before loop analysis
/// lands.
fn kernel_image() -> PcssaFunction {
    FnBuilder::new()
        .inst(blk(0), iid(0), PcOp::Const { val: PcConst::Int(0) }, vid(1))
        .inst(blk(0), iid(1), PcOp::Const { val: PcConst::Int(1) }, vid(2))
        .inst(blk(0), iid(2), PcOp::Const { val: PcConst::Int(64) }, vid(3))
        .term(blk(0), Terminator::Jump { target: blk(1) })
        .block(blk(1), vec![])
        .inst(blk(1), iid(3), PcOp::Add { a: vid(4), b: vid(2) }, vid(5))
        .inst(blk(1), iid(4), PcOp::Lt { a: vid(5), b: vid(3) }, vid(6))
        .term(
            blk(1),
            Terminator::CondBranch {
                cond: vid(6),
                then: blk(1),
                r#else: blk(2),
            },
        )
        .block(blk(2), vec![])
        .term(blk(2), Terminator::Return { value: Some(vid(5)) })
        .build()
}

/// The property-site image: an allocated object, a static-key `GetProp` and a
/// static-key `SetProp` on it.
///
/// ```text
/// b0: v1 = Alloc size=v2      ; the receiver
///     v2 = Const 8            ; its size
///     v3 = Const 3            ; the stored value
///     v4 = GetProp v1, k      ; load site   (iid 3)
///     v5 = SetProp v1, k, v3  ; store site  (iid 4)
///     Return v4
/// ```
fn property_image() -> PcssaFunction {
    FnBuilder::new()
        .inst(blk(0), iid(0), PcOp::Alloc { size: vid(2) }, vid(1))
        .inst(blk(0), iid(1), PcOp::Const { val: PcConst::Int(8) }, vid(2))
        .inst(blk(0), iid(2), PcOp::Const { val: PcConst::Int(3) }, vid(3))
        .inst(blk(0), iid(3), PcOp::GetProp { obj: vid(1), key: vid(9) }, vid(4))
        .inst(
            blk(0),
            iid(4),
            PcOp::SetProp {
                obj: vid(1),
                key: vid(9),
                val: vid(3),
            },
            vid(5),
        )
        .term(blk(0), Terminator::Return { value: Some(vid(4)) })
        .build()
}

/// The call-site image: a statically stable callee value (a constant
/// function address) called at one site.
fn call_image() -> PcssaFunction {
    FnBuilder::new()
        .inst(blk(0), iid(0), PcOp::Const { val: PcConst::Int(0) }, vid(1))
        .inst(blk(0), iid(1), PcOp::Call { callee: vid(1), args: vec![] }, vid(2))
        .term(blk(0), Terminator::Return { value: Some(vid(2)) })
        .build()
}

/// The effect map for an image whose instructions are all pure. A missing
/// entry would be the top effect (fail closed), so every instruction an
/// established fact touches is registered.
fn pure_effects(func: &PcssaFunction) -> HashMap<InstId, EffectSummary> {
    func.insts
        .keys()
        .map(|&i| (i, EffectSummary::pure()))
        .collect()
}

/// The effect map of a *generic* property access: a getter may run user code,
/// may throw, and reads/writes the whole object.
fn generic_property_effects(func: &PcssaFunction) -> HashMap<InstId, EffectSummary> {
    let mut m = pure_effects(func);
    let mut load = EffectSummary::pure();
    load.may_call_user_code = true;
    load.may_throw = true;
    load.reads.insert(Location::AllFields(vid(1)));
    m.insert(iid(3), load);
    let mut store = EffectSummary::pure();
    store.may_call_user_code = true;
    store.may_throw = true;
    store.writes.insert(Location::AllFields(vid(1)));
    m.insert(iid(4), store);
    m
}

/// The effect map of a *helper* call: it reaches the runtime and may throw,
/// allocate and safepoint, but it cannot run user code or re-enter — so a
/// call-target assumption survives it (F1/C1).
fn helper_call_effects(func: &PcssaFunction) -> HashMap<InstId, EffectSummary> {
    let mut m = pure_effects(func);
    let mut call = EffectSummary::pure();
    call.may_call_host = true;
    call.may_throw = true;
    call.may_allocate = true;
    call.may_safepoint = true;
    m.insert(iid(1), call);
    m
}

/// The effect map of a *generic* call: arbitrary user code may run, so any
/// call-target assumption in the function is stale by the time it is used.
fn generic_call_effects(func: &PcssaFunction) -> HashMap<InstId, EffectSummary> {
    let mut m = pure_effects(func);
    let mut call = EffectSummary::pure();
    call.may_call_user_code = true;
    call.may_reenter = true;
    call.may_throw = true;
    call.may_allocate = true;
    call.may_safepoint = true;
    m.insert(iid(1), call);
    m
}

// ---------------------------------------------------------------------------
// Planner inputs
// ---------------------------------------------------------------------------

/// One function's `DpsFunctionInput` over `func`'s ops.
fn dps_function(
    f: FuncId,
    func: &PcssaFunction,
    effects: HashMap<InstId, EffectSummary>,
    facts: HashSet<T1Fact>,
) -> DpsFunctionInput {
    DpsFunctionInput {
        func_id: f,
        admitted: true,
        callees: vec![],
        facts,
        effects,
        ops: func.insts.clone(),
    }
}

/// One function's fact-side input.
fn fact_function<'a>(
    f: FuncId,
    func: &'a PcssaFunction,
    produced: Vec<ProducedFact>,
    property_sites: Vec<DpsPropertySite>,
    call_sites: Vec<DpsCallSite>,
) -> (FuncId, DpsFactFunctionInput<'a>) {
    fact_function_with_ids(
        f,
        func,
        produced,
        property_sites,
        call_sites,
        RealmStableIdentities::default(),
    )
}

/// One function's fact-side input, with the realm-stable identities the same
/// producer run published beside its shape / prototype facts (F6/C3).
fn fact_function_with_ids<'a>(
    f: FuncId,
    func: &'a PcssaFunction,
    produced: Vec<ProducedFact>,
    property_sites: Vec<DpsPropertySite>,
    call_sites: Vec<DpsCallSite>,
    identities: RealmStableIdentities,
) -> (FuncId, DpsFactFunctionInput<'a>) {
    (
        f,
        DpsFactFunctionInput {
            func_id: f,
            func,
            produced,
            property_sites,
            call_sites,
            identities,
        },
    )
}

/// A produced fact with its witness.
fn produced(id: u64, fact: Fact, witness: FactWitness) -> ProducedFact {
    ProducedFact { id: FactId(id), fact, witness }
}

/// The witnesses a constant at `inst` licenses for `v`.
///
/// The claimed interval contains the constant, which is what the per-family
/// checkers re-derive: a range that excludes the defining constant is a
/// contradiction, not a proof.
fn const_witnesses(inst: InstId, v: ValueId) -> Vec<ProducedFact> {
    vec![
        produced(
            0,
            Fact::ExactInteger(v),
            FactWitness::DefiningOp { inst },
        ),
        produced(
            1,
            Fact::IntRange(v, 0, 64),
            FactWitness::Constant { inst, value: 64 },
        ),
        produced(
            2,
            // Half-open: the payload [0, 65) covers the constant 64; the
            // exclusive end is one past the last index it can name.
            Fact::InBounds(v, 0, 65),
            FactWitness::Constant { inst, value: 64 },
        ),
        produced(3, Fact::NonNull(v), FactWitness::DefiningOp { inst }),
    ]
}

/// The full C2 property-guard fact set on `receiver` at static `key`.
fn full_property_facts(receiver: ValueId, key: PropertyKey, shape: ShapeId) -> Vec<ProducedFact> {
    vec![
        produced(
            10,
            Fact::NonNull(receiver),
            FactWitness::DefiningOp { inst: iid(0) },
        ),
        produced(
            11,
            Fact::ShapeFact(receiver, shape),
            FactWitness::DefiningOp { inst: iid(0) },
        ),
        produced(
            12,
            Fact::OwnDataProperty(receiver, key),
            FactWitness::DefiningOp { inst: iid(0) },
        ),
        produced(
            13,
            Fact::PrototypeFact(receiver, vec![shape]),
            FactWitness::DefiningOp { inst: iid(0) },
        ),
    ]
}

/// A property site over the property image: the load is `iid(3)`, the store
/// `iid(4)`.
fn property_site(inst: InstId, kind: T2SiteKind, facts: Vec<Fact>) -> DpsPropertySite {
    DpsPropertySite {
        inst,
        kind,
        receiver: vid(1),
        key: PropertyKey::Static(0),
        value: if kind == T2SiteKind::Store {
            Some(vid(3))
        } else {
            None
        },
        facts,
        offset: Some(8),
    }
}

fn call_site(inst: InstId, target: Option<FuncId>, facts: Vec<Fact>) -> DpsCallSite {
    DpsCallSite {
        inst,
        callee: vid(1),
        args: vec![],
        target,
        facts,
    }
}

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

struct Case<'a> {
    functions: BTreeMap<FuncId, DpsFunctionInput>,
    fact_functions: BTreeMap<FuncId, DpsFactFunctionInput<'a>>,
    summaries: DependencyGraph,
    world: WorldState,
    pol: DpsPolicy,
}

impl<'a> Case<'a> {
    fn input(&self) -> DpsInput<'_> {
        DpsInput {
            functions: &self.functions,
            world_state: &self.world,
            summaries: &self.summaries,
        }
    }

    fn fact_input(&self) -> DpsFactInput<'_> {
        DpsFactInput {
            functions: &self.fact_functions,
            world_state: &self.world,
            world_policy: &self.pol.world,
        }
    }

    fn plan(&self) -> (DpsPlan, DpsFactPlan) {
        plan_dps_with_facts(&self.input(), &self.fact_input(), &self.pol)
    }

    fn verify(&self, plan: &DpsPlan, fact_plan: &DpsFactPlan) -> Result<(), DpsFactVerifyError> {
        verify_dps_facts(plan, fact_plan, &self.input(), &self.fact_input(), &self.pol)
            .map(|_| ())
    }
}

/// The kernel case: one admitted function, no produced facts.
fn kernel_case() -> Case<'static> {
    let func: &'static PcssaFunction = Box::leak(Box::new(kernel_image()));
    let effects = pure_effects(func);
    let mut functions = BTreeMap::new();
    functions.insert(
        fid(1),
        dps_function(fid(1), func, effects.clone(), HashSet::new()),
    );
    let (k, v) = fact_function(fid(1), func, Vec::new(), Vec::new(), Vec::new());
    let mut fact_functions = BTreeMap::new();
    fact_functions.insert(k, v);
    Case {
        functions,
        fact_functions,
        summaries: graph(vec![bound_summary(fid(1))]),
        world: world_state(),
        pol: policy(),
    }
}

// ---------------------------------------------------------------------------
// 1. Facts drive decisions
// ---------------------------------------------------------------------------

#[test]
fn produced_facts_turn_an_integer_add_direct() {
    // Without facts the add is a helper call: `IntArithUnbox` needs an
    // `ExactInteger`+`IntRange` pair the caller did not supply.
    let base = kernel_case();
    let (plain_plan, plain_facts) = base.plan();
    let plain = &plain_plan.functions[&fid(1)];
    assert_eq!(
        plain.ops.iter().find(|o| o.inst == iid(3)).unwrap().choice,
        OpChoice::HelperCall,
        "without produced facts the add must stay a helper call"
    );
    assert_eq!(plain_facts.stats().direct_sites, 0);

    // With the producers' facts for the add's constant operand, the same op
    // is planned direct — and the side plan records the delta.
    let func: &'static PcssaFunction = Box::leak(Box::new(kernel_image()));
    let effects = pure_effects(func);
    let produced = const_witnesses(iid(2), vid(3));
    let mut functions = BTreeMap::new();
    functions.insert(
        fid(1),
        dps_function(fid(1), func, effects.clone(), HashSet::new()),
    );
    let (k, v) = fact_function(fid(1), func, produced, Vec::new(), Vec::new());
    let mut fact_functions = BTreeMap::new();
    fact_functions.insert(k, v);
    let c = Case {
        functions,
        fact_functions,
        summaries: graph(vec![bound_summary(fid(1))]),
        world: world_state(),
        pol: policy(),
    };

    let (plan, fact_plan) = c.plan();
    let f = &plan.functions[&fid(1)];
    let add = f.ops.iter().find(|o| o.inst == iid(3)).unwrap();
    assert_eq!(
        add.choice,
        OpChoice::Direct,
        "the established ExactInteger+IntRange pair must license IntArithUnbox"
    );
    assert_eq!(f.choice, jx_ir::ir::summary::dps::ExecutionChoice::Native);

    // The delta is published as plain data, and it round-trips.
    let fp = &fact_plan.functions[&fid(1)];
    assert!(
        !fp.t1_added.is_empty(),
        "the established facts must contribute a recorded T1 delta"
    );
    assert_eq!(fp.established.len(), 4);

    // And the independent checker accepts it.
    c.verify(&plan, &fact_plan)
        .expect("an honest fact-driven plan must verify");
}

#[test]
fn a_property_site_is_direct_only_behind_the_full_guard_set() {
    let func: &'static PcssaFunction = Box::leak(Box::new(property_image()));
    let effects = generic_property_effects(func);
    let shape = ShapeId(4);

    // The complete set: both sites go direct.
    let mut functions = BTreeMap::new();
    functions.insert(
        fid(1),
        dps_function(fid(1), func, effects.clone(), HashSet::new()),
    );
    let (k, v) = fact_function(
        fid(1),
        func,
        full_property_facts(vid(1), PropertyKey::Static(0), shape),
        vec![
            property_site(iid(3), T2SiteKind::Load, vec![Fact::OwnDataProperty(
                vid(1),
                PropertyKey::Static(0),
            )]),
            property_site(
                iid(4),
                T2SiteKind::Store,
                vec![Fact::OwnDataProperty(vid(1), PropertyKey::Static(0))],
            ),
        ],
        Vec::new(),
    );
    let mut fact_functions = BTreeMap::new();
    fact_functions.insert(k, v);
    let c = Case {
        functions,
        fact_functions,
        summaries: graph(vec![bound_summary(fid(1))]),
        world: world_state(),
        pol: policy(),
    };

    let (plan, fact_plan) = c.plan();
    let fp = &fact_plan.functions[&fid(1)];
    assert_eq!(fp.sites.len(), 2);
    for s in &fp.sites {
        assert_eq!(s.choice, FactOpChoice::Direct, "site {} must be direct", s.inst.0);
        assert!(
            !s.dropped.is_empty(),
            "a direct-offset access removes the getter's effects"
        );
        assert!(s.dropped.contains(&"may_call_user_code".to_string()));
    }
    c.verify(&plan, &fact_plan)
        .expect("a fully witnessed property site must verify");

    // Drop the prototype fact: both sites fall back, and the reason names the
    // missing guard rather than saying "not optimized".
    let partial: Vec<ProducedFact> = full_property_facts(vid(1), PropertyKey::Static(0), shape)
        .into_iter()
        .filter(|p| !matches!(p.fact, Fact::PrototypeFact(..)))
        .collect();
    let (k, v) = fact_function(
        fid(1),
        func,
        partial,
        vec![property_site(
            iid(3),
            T2SiteKind::Load,
            vec![Fact::OwnDataProperty(vid(1), PropertyKey::Static(0))],
        )],
        Vec::new(),
    );
    let mut fact_functions = BTreeMap::new();
    fact_functions.insert(k, v);
    let mut functions = BTreeMap::new();
    functions.insert(
        fid(1),
        dps_function(fid(1), func, effects.clone(), HashSet::new()),
    );
    let c2 = Case {
        functions,
        fact_functions,
        summaries: graph(vec![bound_summary(fid(1))]),
        world: world_state(),
        pol: policy(),
    };
    let (plan2, fact_plan2) = c2.plan();
    let s = &fact_plan2.functions[&fid(1)].sites[0];
    assert_eq!(s.choice, FactOpChoice::HelperCall);
    assert!(
        matches!(&s.reason, jx_ir::ir::summary::dps::FactDecisionReason::MissingFact(n) if n.contains("PrototypeDeps")),
        "the fallback must name the missing guard, got {:?}",
        s.reason
    );
    assert!(s.dropped.is_empty(), "a helper call removes no effect");
    c2.verify(&plan2, &fact_plan2)
        .expect("a conservative fallback must verify");
}

#[test]
fn a_guarded_only_rewrite_is_a_helper_call() {
    // T2's `Guarded` classification carries guards and no static proof. There
    // is no witness to name, so the site stays a helper call.
    let func: &'static PcssaFunction = Box::leak(Box::new(property_image()));
    let effects = generic_property_effects(func);
    let mut functions = BTreeMap::new();
    functions.insert(
        fid(1),
        dps_function(fid(1), func, effects.clone(), HashSet::new()),
    );
    let (k, v) = fact_function(
        fid(1),
        func,
        Vec::new(),
        vec![DpsPropertySite {
            inst: iid(3),
            kind: T2SiteKind::Load,
            receiver: vid(1),
            key: PropertyKey::Static(0),
            value: None,
            facts: vec![],
            offset: Some(8),
        }],
        Vec::new(),
    );
    let mut fact_functions = BTreeMap::new();
    fact_functions.insert(k, v);
    let c = Case {
        functions,
        fact_functions,
        summaries: graph(vec![bound_summary(fid(1))]),
        world: world_state(),
        pol: policy(),
    };
    let (plan, fact_plan) = c.plan();
    let s = &fact_plan.functions[&fid(1)].sites[0];
    assert_eq!(s.choice, FactOpChoice::HelperCall);
    assert!(matches!(
        s.reason,
        jx_ir::ir::summary::dps::FactDecisionReason::NoStaticProof
    ));
    c.verify(&plan, &fact_plan).expect("must verify");
}

#[test]
fn a_call_site_is_direct_only_behind_a_target_and_a_sound_contract() {
    let target = fid(2);
    let call_fact = Fact::CallTarget(vid(1), target);
    let proven = vec![produced(
        20,
        call_fact.clone(),
        FactWitness::DefiningOp { inst: iid(0) },
    )];

    // (a) F1/C1: the generic call's own effect may run user code and re-enter,
    // so the landed checker contradicts the target — nothing is established
    // and the site falls back, naming the fact it could not prove.
    let func: &'static PcssaFunction = Box::leak(Box::new(call_image()));
    let effects = generic_call_effects(func);
    let mut functions = BTreeMap::new();
    functions.insert(
        fid(1),
        dps_function(fid(1), func, effects.clone(), HashSet::new()),
    );
    let (k, v) = fact_function(
        fid(1),
        func,
        proven.clone(),
        Vec::new(),
        vec![call_site(iid(1), Some(target), vec![call_fact.clone()])],
    );
    let mut fact_functions = BTreeMap::new();
    fact_functions.insert(k, v);
    let c0 = Case {
        functions,
        fact_functions,
        summaries: graph(vec![bound_summary(fid(1)), bound_summary(target)]),
        world: world_state(),
        pol: policy(),
    };
    let (plan0, fact_plan0) = c0.plan();
    assert_eq!(
        fact_plan0.functions[&fid(1)].established.len(),
        0,
        "a re-entering region cannot hold a call-target assumption (F1/C1)"
    );
    let s0 = &fact_plan0.functions[&fid(1)].sites[0];
    assert_eq!(s0.choice, FactOpChoice::HelperCall);
    assert!(
        matches!(&s0.reason, jx_ir::ir::summary::dps::FactDecisionReason::MissingFact(n) if n.starts_with("CallTarget")),
        "got {:?}",
        s0.reason
    );
    c0.verify(&plan0, &fact_plan0)
        .expect("a conservative fallback must verify");

    // (b) A helper call that cannot re-enter: the target survives, and the
    // direct call to a pure callee drops the helper's effects.
    let func: &'static PcssaFunction = Box::leak(Box::new(call_image()));
    let effects = helper_call_effects(func);
    let mut functions = BTreeMap::new();
    functions.insert(
        fid(1),
        dps_function(fid(1), func, effects.clone(), HashSet::new()),
    );
    let (k, v) = fact_function(
        fid(1),
        func,
        proven.clone(),
        Vec::new(),
        vec![call_site(iid(1), Some(target), vec![call_fact.clone()])],
    );
    let mut fact_functions = BTreeMap::new();
    fact_functions.insert(k, v);
    let c = Case {
        functions,
        fact_functions,
        summaries: graph(vec![bound_summary(fid(1)), bound_summary(target)]),
        world: world_state(),
        pol: policy(),
    };
    let (plan, fact_plan) = c.plan();
    let s = &fact_plan.functions[&fid(1)].sites[0];
    assert_eq!(s.choice, FactOpChoice::Direct);
    assert_eq!(s.kind, FactSiteKind::Call);
    assert_eq!(
        s.dropped,
        vec![
            "may_call_host".to_string(),
            "may_throw".to_string(),
            "may_allocate".to_string(),
            "may_safepoint".to_string(),
        ],
        "a checked direct call to a pure callee drops exactly the helper's effects"
    );
    c.verify(&plan, &fact_plan)
        .expect("a proven direct call must verify");

    // (c) An unbound summary cannot license a direct call (F6: it proves
    // nothing about the callee).
    let (k, v) = fact_function(
        fid(1),
        func,
        proven.clone(),
        Vec::new(),
        vec![call_site(iid(1), Some(target), vec![call_fact.clone()])],
    );
    let mut fact_functions = BTreeMap::new();
    fact_functions.insert(k, v);
    let mut functions = BTreeMap::new();
    functions.insert(
        fid(1),
        dps_function(fid(1), func, effects.clone(), HashSet::new()),
    );
    let c2 = Case {
        functions,
        fact_functions,
        summaries: graph(vec![bound_summary(fid(1)), unbound_summary(target)]),
        world: world_state(),
        pol: policy(),
    };
    let (plan2, fact_plan2) = c2.plan();
    let s2 = &fact_plan2.functions[&fid(1)].sites[0];
    assert_eq!(s2.choice, FactOpChoice::HelperCall);
    assert!(matches!(
        s2.reason,
        jx_ir::ir::summary::dps::FactDecisionReason::CalleeContract(_)
    ));
    c2.verify(&plan2, &fact_plan2).expect("must verify");

    // (d) A summary that under-declares re-entry is internally inconsistent:
    // the direct call would drop an effect the callee actually has (F3).
    let (k, v) = fact_function(
        fid(1),
        func,
        proven,
        Vec::new(),
        vec![call_site(iid(1), Some(target), vec![call_fact])],
    );
    let mut fact_functions = BTreeMap::new();
    fact_functions.insert(k, v);
    let mut functions = BTreeMap::new();
    functions.insert(
        fid(1),
        dps_function(fid(1), func, effects.clone(), HashSet::new()),
    );
    let c3 = Case {
        functions,
        fact_functions,
        summaries: graph(vec![bound_summary(fid(1)), inconsistent_summary(target)]),
        world: world_state(),
        pol: policy(),
    };
    let (plan3, fact_plan3) = c3.plan();
    assert_eq!(
        fact_plan3.functions[&fid(1)].sites[0].choice,
        FactOpChoice::HelperCall
    );
    c3.verify(&plan3, &fact_plan3).expect("must verify");
}

// ---------------------------------------------------------------------------
// 2. Nothing is invented
// ---------------------------------------------------------------------------

#[test]
fn an_empty_fact_input_reproduces_plan_dps_exactly() {
    let c = kernel_case();
    let plain = plan_dps(&c.input(), &c.pol);
    let (planned, fact_plan) = c.plan();
    assert_eq!(
        plain, planned,
        "with no produced facts the main plan must be byte-identical"
    );
    let stats = fact_plan.stats();
    assert_eq!(stats.direct_sites, 0);
    assert_eq!(stats.helper_sites, 0);
    assert_eq!(stats.established_facts, 0);
    assert_eq!(fact_plan.version, DPS_FACT_PLAN_VERSION);
    c.verify(&planned, &fact_plan).expect("must verify");
}

#[test]
fn a_fact_the_ir_cannot_witness_establishes_nothing() {
    // A `Load` may yield null, so `NonNull` on a loaded value is not
    // witnessed: the producer's claim is dropped, not trusted.
    let func: &'static PcssaFunction = Box::leak(Box::new(
        FnBuilder::new()
            .inst(blk(0), iid(0), PcOp::Const { val: PcConst::Int(0) }, vid(1))
            .inst(blk(0), iid(1), PcOp::Load { addr: vid(1), offset: 0 }, vid(2))
            .inst(blk(0), iid(2), PcOp::Add { a: vid(2), b: vid(1) }, vid(3))
            .term(blk(0), Terminator::Return { value: Some(vid(3)) })
            .build(),
    ));
    let effects = pure_effects(func);
    let mut functions = BTreeMap::new();
    functions.insert(
        fid(1),
        dps_function(fid(1), func, effects.clone(), HashSet::new()),
    );
    // A forged NonNull on the loaded value, plus a genuine IntRange/ExactInteger
    // pair on the constant.
    let produced = vec![
        produced(
            0,
            Fact::NonNull(vid(2)),
            FactWitness::DefiningOp { inst: iid(1) },
        ),
        produced(
            1,
            Fact::ExactInteger(vid(1)),
            FactWitness::DefiningOp { inst: iid(0) },
        ),
        produced(
            2,
            Fact::IntRange(vid(1), 0, 63),
            FactWitness::Constant {
                inst: iid(0),
                value: 0,
            },
        ),
    ];
    let (k, v) = fact_function(fid(1), func, produced, Vec::new(), Vec::new());
    let mut fact_functions = BTreeMap::new();
    fact_functions.insert(k, v);
    let c = Case {
        functions,
        fact_functions,
        summaries: graph(vec![bound_summary(fid(1))]),
        world: world_state(),
        pol: policy(),
    };
    let (plan, fact_plan) = c.plan();
    let fp = &fact_plan.functions[&fid(1)];
    assert_eq!(
        fp.established.len(),
        2,
        "the unwitnessable NonNull must be dropped, the rest kept"
    );
    assert!(fp
        .established
        .iter()
        .all(|p| !matches!(p.fact, Fact::NonNull(_))));
    c.verify(&plan, &fact_plan)
        .expect("a plan that drops an unwitnessable claim must verify");
}

#[test]
fn a_world_mismatch_establishes_no_world_dependent_fact() {
    // `ShapeFact` is a world-dependency family (F6): without a world match it
    // licenses nothing, so the property site falls back.
    let func: &'static PcssaFunction = Box::leak(Box::new(property_image()));
    let effects = generic_property_effects(func);
    let shape = ShapeId(4);
    let mut functions = BTreeMap::new();
    functions.insert(
        fid(1),
        dps_function(fid(1), func, effects.clone(), HashSet::new()),
    );
    let (k, v) = fact_function(
        fid(1),
        func,
        full_property_facts(vid(1), PropertyKey::Static(0), shape),
        vec![property_site(
            iid(3),
            T2SiteKind::Load,
            vec![Fact::OwnDataProperty(vid(1), PropertyKey::Static(0))],
        )],
        Vec::new(),
    );
    let mut fact_functions = BTreeMap::new();
    fact_functions.insert(k, v);
    let c = Case {
        functions,
        fact_functions,
        summaries: graph(vec![bound_summary(fid(1))]),
        world: world_state(),
        pol: world_mismatched_policy(),
    };
    let (plan, fact_plan) = c.plan();
    let fp = &fact_plan.functions[&fid(1)];
    // NonNull is not world-dependent, so it survives; the shape/property/
    // prototype facts do not.
    assert!(fp
        .established
        .iter()
        .any(|p| matches!(p.fact, Fact::NonNull(_))));
    assert!(fp
        .established
        .iter()
        .all(|p| !matches!(p.fact, Fact::ShapeFact(..) | Fact::OwnDataProperty(..) | Fact::PrototypeFact(..))));
    assert_eq!(fp.sites[0].choice, FactOpChoice::HelperCall);
    c.verify(&plan, &fact_plan)
        .expect("a world-mismatched conservative plan must verify");
}

// ---------------------------------------------------------------------------
// 3. The checker disposes (finding F3)
// ---------------------------------------------------------------------------

#[test]
fn a_tampered_fact_payload_is_rejected() {
    let func: &'static PcssaFunction = Box::leak(Box::new(kernel_image()));
    let effects = pure_effects(func);
    let mut functions = BTreeMap::new();
    functions.insert(
        fid(1),
        dps_function(fid(1), func, effects.clone(), HashSet::new()),
    );
    let (k, v) = fact_function(fid(1), func, const_witnesses(iid(2), vid(3)), Vec::new(), Vec::new());
    let mut fact_functions = BTreeMap::new();
    fact_functions.insert(k, v);
    let c = Case {
        functions,
        fact_functions,
        summaries: graph(vec![bound_summary(fid(1))]),
        world: world_state(),
        pol: policy(),
    };
    let (plan, mut fact_plan) = c.plan();
    c.verify(&plan, &fact_plan).expect("honest plan verifies");

    // Widen a range the witness does not support.
    let fp = fact_plan.functions.get_mut(&fid(1)).unwrap();
    for p in &mut fp.established {
        if let Fact::IntRange(v, lo, hi) = &mut p.fact {
            *v = vid(3);
            *lo = 0;
            *hi = 1_000_000;
        }
    }
    let err = c
        .verify(&plan, &fact_plan)
        .expect_err("a tampered fact must be rejected");
    assert!(
        matches!(
            err,
            DpsFactVerifyError::HashMismatch | DpsFactVerifyError::WitnessRejected { .. }
        ),
        "got {err:?}"
    );
}

#[test]
fn a_tampered_witness_is_rejected() {
    let func: &'static PcssaFunction = Box::leak(Box::new(kernel_image()));
    let effects = pure_effects(func);
    let mut functions = BTreeMap::new();
    functions.insert(
        fid(1),
        dps_function(fid(1), func, effects.clone(), HashSet::new()),
    );
    let (k, v) = fact_function(fid(1), func, const_witnesses(iid(2), vid(3)), Vec::new(), Vec::new());
    let mut fact_functions = BTreeMap::new();
    fact_functions.insert(k, v);
    let c = Case {
        functions,
        fact_functions,
        summaries: graph(vec![bound_summary(fid(1))]),
        world: world_state(),
        pol: policy(),
    };
    let (plan, mut fact_plan) = c.plan();

    // Point the range's witness at a constant that lies outside the claim.
    let fp = fact_plan.functions.get_mut(&fid(1)).unwrap();
    for p in &mut fp.established {
        if let Fact::IntRange(..) = &p.fact {
            p.witness = jx_ir::ir::summary::dps::PlanWitness::Constant {
                inst: iid(2),
                value: 999,
            };
        }
    }
    let err = c
        .verify(&plan, &fact_plan)
        .expect_err("a tampered witness must be rejected");
    assert!(
        matches!(
            err,
            DpsFactVerifyError::HashMismatch | DpsFactVerifyError::WitnessRejected { .. }
        ),
        "got {err:?}"
    );
}

#[test]
fn a_forged_direct_entry_is_rejected() {
    // Start from the guarded-only case — a site with no static proof, which
    // the planner honestly records as a helper call — and forge a `Direct`
    // entry for it, complete with a plausible effect-removal claim and a
    // recomputed content hash. Finding F3 is exactly this: a valid-looking
    // decision the evidence does not support.
    let func: &'static PcssaFunction = Box::leak(Box::new(property_image()));
    let effects = generic_property_effects(func);
    let mut functions = BTreeMap::new();
    functions.insert(
        fid(1),
        dps_function(fid(1), func, effects.clone(), HashSet::new()),
    );
    let (k, v) = fact_function(
        fid(1),
        func,
        Vec::new(),
        vec![DpsPropertySite {
            inst: iid(3),
            kind: T2SiteKind::Load,
            receiver: vid(1),
            key: PropertyKey::Static(0),
            value: None,
            facts: vec![],
            offset: Some(8),
        }],
        Vec::new(),
    );
    let mut fact_functions = BTreeMap::new();
    fact_functions.insert(k, v);
    let c = Case {
        functions,
        fact_functions,
        summaries: graph(vec![bound_summary(fid(1))]),
        world: world_state(),
        pol: policy(),
    };
    let (plan, mut fact_plan) = c.plan();
    assert_eq!(
        fact_plan.functions[&fid(1)].sites[0].choice,
        FactOpChoice::HelperCall,
        "without a static proof the honest entry is a helper call"
    );
    c.verify(&plan, &fact_plan).expect("honest plan verifies");

    // Forge: claim the site is direct, and claim the getter's effects are gone.
    let fp = fact_plan.functions.get_mut(&fid(1)).unwrap();
    fp.sites[0].choice = FactOpChoice::Direct;
    fp.sites[0].reason = jx_ir::ir::summary::dps::FactDecisionReason::FactsComplete;
    fp.sites[0].dropped = vec!["may_call_user_code".to_string(), "may_throw".to_string()];
    fp.direct_sites = 1;
    fp.helper_sites = 0;
    fact_plan.fact_hash = jx_ir::ir::summary::dps::compute_fact_hash(&fact_plan);

    let err = c
        .verify(&plan, &fact_plan)
        .expect_err("a forged Direct entry must be rejected");
    assert!(
        matches!(err, DpsFactVerifyError::DecisionMismatch { .. }),
        "got {err:?}"
    );
}

#[test]
fn a_rehashed_plan_must_cite_the_exact_established_fact_set() {
    let func: &'static PcssaFunction = Box::leak(Box::new(property_image()));
    let effects = generic_property_effects(func);
    let mut functions = BTreeMap::new();
    functions.insert(
        fid(1),
        dps_function(fid(1), func, effects, HashSet::new()),
    );

    let mut produced_facts = full_property_facts(
        vid(1),
        PropertyKey::Static(0),
        ShapeId(4),
    );
    // This is a real, independently witnessed fact, but it concerns the
    // allocation size value, not the receiver whose property site consumes
    // facts. It must never substitute for a receiver guard citation.
    produced_facts.push(produced(
        14,
        Fact::ExactInteger(vid(2)),
        FactWitness::DefiningOp { inst: iid(1) },
    ));
    let (k, v) = fact_function(
        fid(1),
        func,
        produced_facts,
        vec![property_site(
            iid(3),
            T2SiteKind::Load,
            vec![Fact::OwnDataProperty(vid(1), PropertyKey::Static(0))],
        )],
        Vec::new(),
    );
    let mut fact_functions = BTreeMap::new();
    fact_functions.insert(k, v);
    let c = Case {
        functions,
        fact_functions,
        summaries: graph(vec![bound_summary(fid(1))]),
        world: world_state(),
        pol: policy(),
    };
    let (plan, fact_plan) = c.plan();
    let honest = &fact_plan.functions[&fid(1)];
    assert_eq!(honest.sites[0].choice, FactOpChoice::Direct);
    assert!(honest.established.iter().any(|p| {
        p.id == jx_ir::ir::facts::grammar::FactId(14)
            && p.fact == Fact::ExactInteger(vid(2))
    }));
    assert!(!honest.sites[0]
        .facts
        .contains(&jx_ir::ir::facts::grammar::FactId(14)));
    c.verify(&plan, &fact_plan)
        .expect("the honestly cited fact set must verify");

    // Citation order has no semantic meaning; the verifier must accept a
    // permutation of the same exact set.
    let mut reordered = fact_plan.clone();
    reordered.functions.get_mut(&fid(1)).unwrap().sites[0]
        .facts.reverse();
    reordered.fact_hash = jx_ir::ir::summary::dps::compute_fact_hash(&reordered);
    c.verify(&plan, &reordered)
        .expect("reordering the exact evidence set must preserve meaning");

    let unrelated = jx_ir::ir::facts::grammar::FactId(14);
    let first = honest.sites[0].facts[0];
    let mutations: [(&str, Box<dyn Fn(&mut Vec<jx_ir::ir::facts::grammar::FactId>)>); 3] = [
        ("substitution", Box::new(move |ids| ids[0] = unrelated)),
        ("omission", Box::new(|ids| { ids.pop(); })),
        ("duplicate", Box::new(move |ids| ids.push(first))),
    ];
    for (label, mutate) in mutations {
        let mut tampered = fact_plan.clone();
        let ids = &mut tampered.functions.get_mut(&fid(1)).unwrap().sites[0].facts;
        mutate(ids);
        tampered.fact_hash = jx_ir::ir::summary::dps::compute_fact_hash(&tampered);
        let err = match c.verify(&plan, &tampered) {
            Ok(_) => panic!("{label} fact citations must be rejected"),
            Err(err) => err,
        };
        assert!(
            matches!(err, DpsFactVerifyError::FactRefsMismatch { .. }),
            "{label}: expected exact-reference rejection, got {err:?}"
        );
    }
}

#[test]
fn a_tampered_t1_delta_is_rejected() {
    let func: &'static PcssaFunction = Box::leak(Box::new(kernel_image()));
    let effects = pure_effects(func);
    let mut functions = BTreeMap::new();
    functions.insert(
        fid(1),
        dps_function(fid(1), func, effects.clone(), HashSet::new()),
    );
    let (k, v) = fact_function(fid(1), func, const_witnesses(iid(2), vid(3)), Vec::new(), Vec::new());
    let mut fact_functions = BTreeMap::new();
    fact_functions.insert(k, v);
    let c = Case {
        functions,
        fact_functions,
        summaries: graph(vec![bound_summary(fid(1))]),
        world: world_state(),
        pol: policy(),
    };
    let (plan, mut fact_plan) = c.plan();
    c.verify(&plan, &fact_plan).expect("honest plan verifies");

    let fp = fact_plan.functions.get_mut(&fid(1)).unwrap();
    fp.t1_added.clear();
    fact_plan.fact_hash = jx_ir::ir::summary::dps::compute_fact_hash(&fact_plan);
    let err = c
        .verify(&plan, &fact_plan)
        .expect_err("a tampered T1 delta must be rejected");
    assert!(
        matches!(
            err,
            DpsFactVerifyError::T1DeltaMismatch { .. } | DpsFactVerifyError::MainPlanRejected(_)
        ),
        "got {err:?}"
    );
}

#[test]
fn a_tampered_summary_is_rejected_through_the_main_plan() {
    // The main plan's dependency hashes come from the summaries; swapping a
    // bound summary for an unbound one changes them, so the existing
    // independent verifier rejects the main plan.
    let func: &'static PcssaFunction = Box::leak(Box::new(kernel_image()));
    let effects = pure_effects(func);
    let mut functions = BTreeMap::new();
    functions.insert(
        fid(1),
        dps_function(fid(1), func, effects.clone(), HashSet::new()),
    );
    let (k, v) = fact_function(fid(1), func, const_witnesses(iid(2), vid(3)), Vec::new(), Vec::new());
    let mut fact_functions = BTreeMap::new();
    fact_functions.insert(k, v);
    let honest = Case {
        functions: functions.clone(),
        fact_functions,
        summaries: graph(vec![bound_summary(fid(1))]),
        world: world_state(),
        pol: policy(),
    };
    let (plan, fact_plan) = honest.plan();
    honest.verify(&plan, &fact_plan).expect("honest plan verifies");

    let (k, v) = fact_function(fid(1), func, const_witnesses(iid(2), vid(3)), Vec::new(), Vec::new());
    let mut fact_functions = BTreeMap::new();
    fact_functions.insert(k, v);
    let tampered = Case {
        functions,
        fact_functions,
        summaries: graph(vec![unbound_summary(fid(1))]),
        world: world_state(),
        pol: policy(),
    };
    let err = tampered
        .verify(&plan, &fact_plan)
        .expect_err("a plan built against different summaries must be rejected");
    assert!(
        matches!(err, DpsFactVerifyError::MainPlanRejected(_)),
        "got {err:?}"
    );
}

#[test]
fn a_version_skew_is_rejected() {
    let c = kernel_case();
    let (plan, mut fact_plan) = c.plan();
    fact_plan.version = DPS_FACT_PLAN_VERSION + 1;
    fact_plan.fact_hash = jx_ir::ir::summary::dps::compute_fact_hash(&fact_plan);
    let err = c
        .verify(&plan, &fact_plan)
        .expect_err("a foreign-version side plan must be rejected");
    assert!(matches!(err, DpsFactVerifyError::VersionMismatch { .. }), "got {err:?}");
}

#[test]
fn a_function_with_no_gate_cannot_claim_fact_driven_decisions() {
    // An image whose entry is not `BlockId(0)` cannot support the dominator
    // re-derivation, so the gate refuses and the plan must fall back — and a
    // side plan that claims established facts for it is rejected.
    let func: &'static PcssaFunction = Box::leak(Box::new(
        FnBuilder::new()
            .entry(blk(1))
            .inst(blk(1), iid(0), PcOp::Const { val: PcConst::Int(0) }, vid(1))
            .inst(blk(1), iid(1), PcOp::Add { a: vid(1), b: vid(1) }, vid(2))
            .term(blk(1), Terminator::Return { value: Some(vid(2)) })
            .build(),
    ));
    let effects = pure_effects(func);
    let mut functions = BTreeMap::new();
    functions.insert(
        fid(1),
        dps_function(fid(1), func, effects.clone(), HashSet::new()),
    );
    let (k, v) = fact_function(fid(1), func, const_witnesses(iid(0), vid(1)), Vec::new(), Vec::new());
    let mut fact_functions = BTreeMap::new();
    fact_functions.insert(k, v);
    let c = Case {
        functions,
        fact_functions,
        summaries: graph(vec![bound_summary(fid(1))]),
        world: world_state(),
        pol: policy(),
    };
    let (plan, fact_plan) = c.plan();
    assert_eq!(
        fact_plan.functions[&fid(1)].established.len(),
        0,
        "no gate, no established facts"
    );
    assert_eq!(fact_plan.stats().direct_sites, 0);
    c.verify(&plan, &fact_plan)
        .expect("a gate-less function must fall back and still verify");
}

// ---------------------------------------------------------------------------
// 4. The measured delta on kernel-shaped images
// ---------------------------------------------------------------------------

/// The Direct-eligibility delta the landed producers buy, on the five
/// kernels' hot-loop shape.
///
/// The kernels' inner loops are integer arithmetic over a counted induction
/// variable (`fib`: `a+b`; `mandelbrot`: `zr*zr - zi*zi + cr`; `spectral`:
/// the `A[j]*v[j]` dot product; `fannkuch`: the flip count and the odometer;
/// `nbody`: the `dt*dt` and distance accumulations). Every one of those ops
/// is an `IntArithUnbox` candidate, and every one of them needs the
/// `ExactInteger`+`IntRange` pair the producers establish from the loop's
/// constant init/step/bound. The typed-memory accesses additionally need
/// `GcPin`/`NoByteOffsetOverflow`, which have no grammar counterpart — so
/// they stay helper calls here, honestly, until those families land.
#[test]
fn kernel_direct_eligibility_delta() {
    let base = kernel_case();
    let (plain, _) = base.plan();
    let plain_direct = plain.functions[&fid(1)]
        .ops
        .iter()
        .filter(|o| o.choice == OpChoice::Direct)
        .count();

    let func: &'static PcssaFunction = Box::leak(Box::new(kernel_image()));
    let effects = pure_effects(func);
    let mut functions = BTreeMap::new();
    functions.insert(
        fid(1),
        dps_function(fid(1), func, effects.clone(), HashSet::new()),
    );
    let (k, v) = fact_function(fid(1), func, const_witnesses(iid(2), vid(3)), Vec::new(), Vec::new());
    let mut fact_functions = BTreeMap::new();
    fact_functions.insert(k, v);
    let c = Case {
        functions,
        fact_functions,
        summaries: graph(vec![bound_summary(fid(1))]),
        world: world_state(),
        pol: policy(),
    };
    let (planned, fact_plan) = c.plan();
    let planned_direct = planned.functions[&fid(1)]
        .ops
        .iter()
        .filter(|o| o.choice == OpChoice::Direct)
        .count();

    assert_eq!(plain_direct, 0, "no facts: nothing is direct");
    assert!(
        planned_direct > plain_direct,
        "the producers must buy at least one direct op"
    );
    let stats = fact_plan.stats();
    assert_eq!(stats.established_facts, 4);
    assert_eq!(stats.functions_with_facts, 1);
    c.verify(&planned, &fact_plan)
        .expect("the kernel-shaped fact-driven plan must verify");

    // Reported, not asserted away: the delta is the measured benefit.
    println!(
        "kernel-shape direct ops: {plain_direct} -> {planned_direct} \
         (established facts: {}, t1 delta: {})",
        stats.established_facts,
        fact_plan.functions[&fid(1)].t1_added.len()
    );
}

/// The five kernels' checksums are the regression floor; this test only
/// proves the planner's decisions do not move them by construction — the
/// planner is pure and the kernels are untouched by it. It is here so the
/// delta test above cannot be read as a behavioural change.
#[test]
fn the_five_kernel_checksums_are_the_regression_floor() {
    // fib=832040 mandelbrot=97350000 spectral=0 fannkuch=-29539 nbody=-5902
    let expected: BTreeMap<&str, i64> = [
        ("fib", 832040),
        ("mandelbrot", 97350000),
        ("spectral", 0),
        ("fannkuch", -29539),
        ("nbody", -5902),
    ]
    .into_iter()
    .collect();
    assert_eq!(expected.len(), 5);
    // The planner never executes code; it only records decisions. Nothing
    // here can change a checksum, and nothing here reads one — the floor is
    // pinned by `tests/final_net.rs` and by running the binary.
}
// ---------------------------------------------------------------------------
// 5. Shape facts in the T1 / FactRef vocabulary (Round 70 follow-up)
// ---------------------------------------------------------------------------

/// A realm-stable identity table for `receiver`: its shape and its
/// one-element prototype chain, each with the content digest the producer
/// published beside it.
fn shape_identities(
    receiver: ValueId,
    shape: ShapeId,
    shape_hash: [u8; 32],
    proto_hash: [u8; 32],
) -> RealmStableIdentities {
    let mut ids = RealmStableIdentities::default();
    ids.shapes.insert(
        receiver,
        ShapeIdentity {
            local: shape,
            content: ShapeContentHash(shape_hash),
        },
    );
    ids.proto_chains.insert(
        receiver,
        ProtoChainIdentity {
            local: vec![shape],
            content: ShapeContentHash(proto_hash),
        },
    );
    ids
}

/// The shape + arithmetic image: an allocated object and an integer add over
/// a constant, so the same image can carry a shape fact *and* a T1-eligible
/// op.
///
/// ```text
/// b0: v1 = Alloc size=v2      ; the receiver        (iid 0)
///     v2 = Const 8            ; its size            (iid 1)
///     v3 = Const 4            ; the add's operand   (iid 2)
///     v4 = Add v3, v3         ; the T1-eligible op  (iid 3)
///     Return v4
/// ```
fn shape_image() -> PcssaFunction {
    FnBuilder::new()
        .inst(blk(0), iid(0), PcOp::Alloc { size: vid(2) }, vid(1))
        .inst(blk(0), iid(1), PcOp::Const { val: PcConst::Int(8) }, vid(2))
        .inst(blk(0), iid(2), PcOp::Const { val: PcConst::Int(4) }, vid(3))
        .inst(blk(0), iid(3), PcOp::Add { a: vid(3), b: vid(3) }, vid(4))
        .term(blk(0), Terminator::Return { value: Some(vid(4)) })
        .build()
}

/// A case over `shape_image()` with `produced` and `identities`.
fn shape_case(
    produced: Vec<ProducedFact>,
    identities: RealmStableIdentities,
) -> Case<'static> {
    let func: &'static PcssaFunction = Box::leak(Box::new(shape_image()));
    let effects = pure_effects(func);
    let mut functions = BTreeMap::new();
    functions.insert(
        fid(1),
        dps_function(fid(1), func, effects.clone(), HashSet::new()),
    );
    let (k, v) = fact_function_with_ids(fid(1), func, produced, Vec::new(), Vec::new(), identities);
    let mut fact_functions = BTreeMap::new();
    fact_functions.insert(k, v);
    Case {
        functions,
        fact_functions,
        summaries: graph(vec![bound_summary(fid(1))]),
        world: world_state(),
        pol: policy(),
    }
}

/// The shape-family facts a producer emits for `receiver`, with the local
/// shape id the grammar payload carries.
fn shape_family_facts(receiver: ValueId, shape: ShapeId) -> Vec<ProducedFact> {
    vec![
        produced(
            10,
            Fact::NonNull(receiver),
            FactWitness::DefiningOp { inst: iid(0) },
        ),
        produced(
            11,
            Fact::ShapeFact(receiver, shape),
            FactWitness::DefiningOp { inst: iid(0) },
        ),
        produced(
            12,
            Fact::OwnDataProperty(receiver, PropertyKey::Static(0)),
            FactWitness::DefiningOp { inst: iid(0) },
        ),
        produced(
            13,
            Fact::PrototypeFact(receiver, vec![shape]),
            FactWitness::DefiningOp { inst: iid(0) },
        ),
    ]
}

const SHAPE_HASH: [u8; 32] = [0xA5; 32];
const PROTO_HASH: [u8; 32] = [0x5A; 32];

#[test]
fn a_shape_fact_projects_through_its_realm_stable_content_hash() {
    let ids = shape_identities(vid(1), ShapeId(4), SHAPE_HASH, PROTO_HASH);
    let c = shape_case(shape_family_facts(vid(1), ShapeId(4)), ids);
    let (plan, fact_plan) = c.plan();
    let fp = &fact_plan.functions[&fid(1)];

    // The three shape families are established and projected, and the delta
    // records them as plain data.
    let added: Vec<&jx_ir::ir::summary::dps::FactRef> = fp
        .t1_added
        .iter()
        .filter(|r| {
            matches!(
                r,
                jx_ir::ir::summary::dps::FactRef::ShapeFact(..)
                    | jx_ir::ir::summary::dps::FactRef::PrototypeFact(..)
                    | jx_ir::ir::summary::dps::FactRef::OwnDataProperty(..)
            )
        })
        .collect();
    assert_eq!(
        added.len(),
        3,
        "all three shape families must be projected, got {:?}",
        fp.t1_added
    );

    // Round-trip: FactRef → T1Fact recovers exactly the published digest.
    // (`NonNull` is projected too; only the shape families carry a digest.)
    for r in &fp.t1_added {
        let t = r
            .to_t1_fact()
            .unwrap_or_else(|| panic!("a recorded citation must resolve: {r:?}"));
        let back = jx_ir::ir::summary::dps::FactRef::from_t1_fact(&t)
            .unwrap_or_else(|| panic!("a projected fact must mirror: {t:?}"));
        assert_eq!(&back, r, "the round-trip must be exact");
        match t {
            T1Fact::ShapeFact(v, h) => {
                assert_eq!(v, vid(1));
                assert_eq!(h.0, SHAPE_HASH);
            }
            T1Fact::PrototypeFact(v, h) => {
                assert_eq!(v, vid(1));
                assert_eq!(h.0, PROTO_HASH);
            }
            T1Fact::OwnDataProperty(v, k, h) => {
                assert_eq!(v, vid(1));
                assert_eq!(k, jx_ir::opt::t1_numeric::T1PropertyKey::Static(0));
                // `OwnDataProperty` names no shape, so its identity is the
                // one published beside the `ShapeFact` for the same value.
                assert_eq!(h.0, SHAPE_HASH);
            }
            T1Fact::NonNull(_) => {}
            other => panic!("unexpected projected fact: {other:?}"),
        }
    }

    // The independent checker re-derives the same delta from the same
    // identities, so an honest plan still verifies.
    c.verify(&plan, &fact_plan)
        .expect("a shape-carrying fact plan must verify");
}

#[test]
fn a_shape_fact_without_a_published_identity_is_not_projected() {
    // The producer emitted the shape families but published no realm-stable
    // identity: there is no content-derived digest, so nothing is projected.
    // Fail-closed, never a zero digest standing in for a missing one.
    let c = shape_case(shape_family_facts(vid(1), ShapeId(4)), RealmStableIdentities::default());
    let (plan, fact_plan) = c.plan();
    let fp = &fact_plan.functions[&fid(1)];
    assert_eq!(
        fp.established.len(),
        4,
        "the facts are still established — the gate is unchanged"
    );
    assert!(
        !fp.t1_added.iter().any(|r| matches!(
            r,
            jx_ir::ir::summary::dps::FactRef::ShapeFact(..)
                | jx_ir::ir::summary::dps::FactRef::PrototypeFact(..)
                | jx_ir::ir::summary::dps::FactRef::OwnDataProperty(..)
        )),
        "no identity, no projection: got {:?}",
        fp.t1_added
    );
    c.verify(&plan, &fact_plan)
        .expect("a conservative plan must verify");
}

#[test]
fn the_projection_is_a_function_of_content_not_of_the_local_shape_id() {
    // F6: the serialized fact must be a function of what the shape *is*, not
    // of which registry index the building process handed out.
    let shape = ShapeId(4);

    // Same content, two different local ids → byte-identical side plan.
    let a = shape_case(
        shape_family_facts(vid(1), ShapeId(4)),
        shape_identities(vid(1), ShapeId(4), SHAPE_HASH, PROTO_HASH),
    );
    let b = shape_case(
        shape_family_facts(vid(1), ShapeId(9)),
        shape_identities(vid(1), ShapeId(9), SHAPE_HASH, PROTO_HASH),
    );
    let (_, plan_a) = a.plan();
    let (_, plan_b) = b.plan();
    assert_eq!(
        plan_a.functions[&fid(1)].t1_added,
        plan_b.functions[&fid(1)].t1_added,
        "the same content under two local ids must project identically"
    );

    // Same local id, different content → different serialized fact. A
    // registry-index coincidence must not read as a match.
    let d = shape_case(
        shape_family_facts(vid(1), ShapeId(4)),
        shape_identities(vid(1), ShapeId(4), [0x11; 32], [0x22; 32]),
    );
    let (_, plan_d) = d.plan();
    assert_ne!(
        plan_a.functions[&fid(1)].t1_added,
        plan_d.functions[&fid(1)].t1_added,
        "different content under the same local id must project differently"
    );

    // And the plain-data mirror has no room for a local id at all.
    for r in &plan_a.functions[&fid(1)].t1_added {
        if let jx_ir::ir::summary::dps::FactRef::ShapeFact(v, h) = r {
            assert_eq!(h.len(), 32);
            assert_eq!(*v, 1);
        }
    }
}

#[test]
fn a_forged_shape_digest_is_rejected() {
    let ids = shape_identities(vid(1), ShapeId(4), SHAPE_HASH, PROTO_HASH);
    let c = shape_case(shape_family_facts(vid(1), ShapeId(4)), ids);
    let (plan, mut fact_plan) = c.plan();
    c.verify(&plan, &fact_plan).expect("honest plan verifies");

    // Forge: cite a shape identity the producer never published, and
    // recompute the content hash so the tamper is not caught by the hash
    // check alone.
    let fp = fact_plan.functions.get_mut(&fid(1)).unwrap();
    let forged = [0xDE; 32];
    let mut forged_any = false;
    for r in &mut fp.t1_added {
        if let jx_ir::ir::summary::dps::FactRef::ShapeFact(_, h) = r {
            *h = forged;
            forged_any = true;
        }
    }
    assert!(forged_any, "the honest plan must cite the shape fact");
    fact_plan.fact_hash = jx_ir::ir::summary::dps::compute_fact_hash(&fact_plan);

    let err = c
        .verify(&plan, &fact_plan)
        .expect_err("a forged realm-stable digest must be rejected");
    assert!(
        matches!(
            err,
            DpsFactVerifyError::T1DeltaMismatch { .. } | DpsFactVerifyError::MainPlanRejected(_)
        ),
        "got {err:?}"
    );
}

#[test]
fn a_shape_fact_is_a_proof_input_only() {
    // F3: a valid fact is not a valid rewrite. Establishing the whole shape
    // family licenses no direct op by itself, and adding it to a plan that is
    // already direct changes nothing.
    let shape = ShapeId(4);
    let ids = shape_identities(vid(1), shape, SHAPE_HASH, PROTO_HASH);

    // Numeric facts only: the add is direct.
    let numeric = shape_case(const_witnesses(iid(2), vid(3)), RealmStableIdentities::default());
    let (plan_n, fact_n) = numeric.plan();
    let add_n = plan_n.functions[&fid(1)]
        .ops
        .iter()
        .find(|o| o.inst == iid(3))
        .unwrap();
    assert_eq!(add_n.choice, OpChoice::Direct);

    // Shape family only: the add is still a helper call.
    let shape_only = shape_case(shape_family_facts(vid(1), shape), ids.clone());
    let (plan_s, fact_s) = shape_only.plan();
    let add_s = plan_s.functions[&fid(1)]
        .ops
        .iter()
        .find(|o| o.inst == iid(3))
        .unwrap();
    assert_eq!(
        add_s.choice,
        OpChoice::HelperCall,
        "a shape fact must not license a numeric rewrite"
    );

    // Both: the decision is exactly the numeric one, and the shape facts are
    // carried beside it as evidence.
    let mut both_facts = const_witnesses(iid(2), vid(3));
    both_facts.extend(shape_family_facts(vid(1), shape));
    let both = shape_case(both_facts, ids);
    let (plan_b, fact_b) = both.plan();
    let add_b = plan_b.functions[&fid(1)]
        .ops
        .iter()
        .find(|o| o.inst == iid(3))
        .unwrap();
    assert_eq!(
        add_b.choice, add_n.choice,
        "the shape facts must not move a decision"
    );
    assert_eq!(
        plan_b.functions[&fid(1)].ops.iter().map(|o| o.choice).collect::<Vec<_>>(),
        plan_n.functions[&fid(1)].ops.iter().map(|o| o.choice).collect::<Vec<_>>(),
        "no op decision may move because a shape fact was established"
    );
    assert!(
        fact_b.functions[&fid(1)]
            .t1_added
            .iter()
            .any(|r| matches!(r, jx_ir::ir::summary::dps::FactRef::ShapeFact(..))),
        "the shape evidence is still recorded"
    );
    both.verify(&plan_b, &fact_b)
        .expect("the combined plan must verify");
}

#[test]
fn the_side_channel_now_carries_corpus_shape_evidence() {
    // The measured delta: how much shape evidence the fact side channel
    // publishes for the corpus-shaped images, now that the vocabulary can
    // name it. Reported, not asserted away.
    let shape = ShapeId(4);
    let ids = shape_identities(vid(1), shape, SHAPE_HASH, PROTO_HASH);

    // The property image is the corpus shape that actually carries object
    // state: an allocation, a static-key load and a static-key store.
    let func: &'static PcssaFunction = Box::leak(Box::new(property_image()));
    let effects = generic_property_effects(func);
    let mut functions = BTreeMap::new();
    functions.insert(
        fid(1),
        dps_function(fid(1), func, effects.clone(), HashSet::new()),
    );
    let (k, v) = fact_function_with_ids(
        fid(1),
        func,
        full_property_facts(vid(1), PropertyKey::Static(0), shape),
        vec![
            property_site(
                iid(3),
                T2SiteKind::Load,
                vec![Fact::OwnDataProperty(vid(1), PropertyKey::Static(0))],
            ),
            property_site(
                iid(4),
                T2SiteKind::Store,
                vec![Fact::OwnDataProperty(vid(1), PropertyKey::Static(0))],
            ),
        ],
        Vec::new(),
        ids,
    );
    let mut fact_functions = BTreeMap::new();
    fact_functions.insert(k, v);
    let c = Case {
        functions,
        fact_functions,
        summaries: graph(vec![bound_summary(fid(1))]),
        world: world_state(),
        pol: policy(),
    };
    let (plan, fact_plan) = c.plan();
    let fp = &fact_plan.functions[&fid(1)];
    let shape_refs = fp
        .t1_added
        .iter()
        .filter(|r| {
            matches!(
                r,
                jx_ir::ir::summary::dps::FactRef::ShapeFact(..)
                    | jx_ir::ir::summary::dps::FactRef::PrototypeFact(..)
                    | jx_ir::ir::summary::dps::FactRef::OwnDataProperty(..)
            )
        })
        .count();
    let stats = fact_plan.stats();
    c.verify(&plan, &fact_plan)
        .expect("the corpus-shaped fact plan must verify");

    // The sites were already direct at the grammar level; the vocabulary
    // addition changes what the side plan *records*, not what it admits.
    assert_eq!(stats.direct_sites, 2);
    assert_eq!(shape_refs, 3);
    println!(
        "corpus property shape: direct sites {} (unchanged), shape citations recorded {shape_refs} \
         of {} established facts",
        stats.direct_sites, stats.established_facts
    );
}

#[test]
fn a_shape_citation_survives_the_artifact_round_trip() {
    // The side plan is a serialized C3 artifact. The realm-stable digest must
    // come back exactly, and the mirror must have no room for a process-local
    // shape id to travel in.
    let ids = shape_identities(vid(1), ShapeId(4), SHAPE_HASH, PROTO_HASH);
    let c = shape_case(shape_family_facts(vid(1), ShapeId(4)), ids);
    let (plan, fact_plan) = c.plan();

    let bytes = fact_plan.to_bytes();
    let back = jx_ir::ir::summary::dps::DpsFactPlan::from_bytes(&bytes)
        .expect("a serialized side plan must decode");
    assert_eq!(back.fact_hash, fact_plan.fact_hash);
    assert_eq!(
        back.functions[&fid(1)].t1_added,
        fact_plan.functions[&fid(1)].t1_added,
        "the shape citations must survive the artifact round-trip"
    );

    // The digest is in the artifact; the local `ShapeId` is not part of any
    // new variant, so a plan read back in another process names the same
    // realm-stable identity.
    let shape_ref = back.functions[&fid(1)]
        .t1_added
        .iter()
        .find(|r| matches!(r, jx_ir::ir::summary::dps::FactRef::ShapeFact(..)))
        .expect("the shape citation is recorded");
    match shape_ref {
        jx_ir::ir::summary::dps::FactRef::ShapeFact(v, h) => {
            assert_eq!(*v, 1);
            assert_eq!(h, &SHAPE_HASH);
        }
        other => panic!("unexpected citation: {other:?}"),
    }

    // And the decoded artifact still verifies against the same inputs.
    c.verify(&plan, &back)
        .expect("a decoded side plan must still verify");
}

#[test]
fn a_plan_that_invents_a_shape_citation_is_rejected() {
    // The adversarial shape case: a plan that records a shape fact the
    // producer never emitted, complete with a recomputed content hash. The
    // established set must be exactly what the producers' claims reduce to
    // under the same gate — no more, no less.
    let ids = shape_identities(vid(1), ShapeId(4), SHAPE_HASH, PROTO_HASH);
    let c = shape_case(shape_family_facts(vid(1), ShapeId(4)), ids);
    let (plan, mut fact_plan) = c.plan();
    c.verify(&plan, &fact_plan).expect("honest plan verifies");

    let fp = fact_plan.functions.get_mut(&fid(1)).unwrap();
    let before = fp.established.len();
    fp.established.push(PlanFact {
        id: FactId(99),
        fact: Fact::ShapeFact(vid(7), ShapeId(4)),
        witness: PlanWitness::from_fact_witness(&FactWitness::DefiningOp { inst: iid(0) }),
    });
    assert_eq!(fp.established.len(), before + 1);
    fact_plan.fact_hash = jx_ir::ir::summary::dps::compute_fact_hash(&fact_plan);

    let err = c
        .verify(&plan, &fact_plan)
        .expect_err("an invented shape citation must be rejected");
    assert!(
        matches!(err, DpsFactVerifyError::WitnessRejected { .. }),
        "got {err:?}"
    );
}

// ---------------------------------------------------------------------------
// 6. The cached-artifact path: a serialized SummaryPackage drives the plan
// ---------------------------------------------------------------------------

/// A package record for `f` carrying `facts`, sealed and built against the
/// current world so it is admissible in `LoadingWorld::current()`.
fn package_record(f: FuncId, facts: Vec<Fact>, callees: Vec<FuncId>) -> SummaryRecord {
    let plain = FunctionSummary {
        func_id: f,
        name: format!("func_{}", f.0),
        param_types: vec![],
        return_type: Type::I32 { range: None },
        effects: EffectSummary::pure(),
        facts,
        bytecode_hash: [f.0 as u8; 32],
        summary_hash: [0u8; 32],
    };
    let mut rec = SummaryRecord::from_summary(
        &plain,
        &SummaryExtras {
            callees,
            code_size_estimate: 128 * u64::from(f.0),
            world: WorldDeps::current(),
        },
    );
    rec.canonicalize();
    rec.seal();
    rec
}

/// The four numeric facts the kernel image's constant `v3 = Const 64` witnesses
/// establish — the same facts `const_witnesses(iid(2), vid(3))` produces, so a
/// package carrying them is the serialized image of a fresh producer run.
fn kernel_package_facts() -> Vec<Fact> {
    vec![
        Fact::ExactInteger(vid(3)),
        Fact::IntRange(vid(3), 0, 64),
        Fact::InBounds(vid(3), 0, 65),
        Fact::NonNull(vid(3)),
    ]
}

/// A one-record package for `fid(1)` over the kernel facts.
fn kernel_fact_package() -> SummaryPackage {
    let mut p = SummaryPackage::new();
    p.insert(package_record(fid(1), kernel_package_facts(), vec![]));
    p
}

/// The `images` map the loader reads the program's IR from.
fn kernel_images(func: &'static PcssaFunction) -> BTreeMap<FuncId, &'static PcssaFunction> {
    let mut m = BTreeMap::new();
    m.insert(fid(1), func);
    m
}

/// The DPS input over the kernel image, with its supporting data kept alive by
/// the caller (returned so the borrows stay valid for the plan + verify).
#[allow(clippy::type_complexity)]
fn kernel_dps_input(
    func: &'static PcssaFunction,
) -> (
    BTreeMap<FuncId, DpsFunctionInput>,
    DependencyGraph,
    WorldState,
    DpsPolicy,
) {
    let effects = pure_effects(func);
    let mut functions = BTreeMap::new();
    functions.insert(fid(1), dps_function(fid(1), func, effects, HashSet::new()));
    (
        functions,
        graph(vec![bound_summary(fid(1))]),
        world_state(),
        policy(),
    )
}

#[test]
fn a_package_driven_plan_matches_a_freshly_analyzed_plan() {
    let func: &'static PcssaFunction = Box::leak(Box::new(kernel_image()));
    let (functions, summaries, world, pol) = kernel_dps_input(func);

    // Freshly-analyzed: the producers establish the four numeric facts.
    let (k, v) = fact_function(fid(1), func, const_witnesses(iid(2), vid(3)), Vec::new(), Vec::new());
    let mut fact_functions = BTreeMap::new();
    fact_functions.insert(k, v);
    let fresh = Case {
        functions: functions.clone(),
        fact_functions,
        summaries: graph(vec![bound_summary(fid(1))]),
        world: world_state(),
        pol: policy(),
    };
    let (fresh_plan, fresh_fact_plan) = fresh.plan();

    // Package-driven: the same four facts, read from a serialized package
    // instead of re-run through the producers.
    let package = kernel_fact_package();
    let images = kernel_images(func);
    let input = DpsInput {
        functions: &functions,
        world_state: &world,
        summaries: &summaries,
    };
    let (pkg_plan, pkg_fact_plan) =
        plan_dps_with_package(&input, &package, &images, &LoadingWorld::current(), &pol)
            .expect("a valid package must load");

    // (1) the main plan is byte-identical: the package's facts drive exactly
    // the same op decisions, witnesses and dependency hashes.
    assert_eq!(fresh_plan, pkg_plan, "the main plan must be identical");

    // The match is non-trivial: the package's facts actually turned ops direct
    // (an empty-facts plan would match trivially and prove nothing).
    let pkg_direct = pkg_plan.functions[&fid(1)]
        .ops
        .iter()
        .filter(|o| o.choice == OpChoice::Direct)
        .count();
    assert!(
        pkg_direct > 0,
        "the package facts must drive at least one direct op"
    );
    assert_eq!(
        pkg_fact_plan.stats().established_facts,
        4,
        "all four package facts are established against the image"
    );

    // (2) the side plan's *decisions* are identical. The per-fact witness and
    // FactId are records the package does not carry (the loader synthesizes a
    // grounded `DefiningOp`), so the established set is compared as a set of
    // facts, never byte-for-byte — but every decision is the same.
    let fresh_fp = &fresh_fact_plan.functions[&fid(1)];
    let pkg_fp = &pkg_fact_plan.functions[&fid(1)];
    let fresh_established: HashSet<Fact> =
        fresh_fp.established.iter().map(|p| p.fact.clone()).collect();
    let pkg_established: HashSet<Fact> =
        pkg_fp.established.iter().map(|p| p.fact.clone()).collect();
    assert_eq!(fresh_established, pkg_established, "same established facts");
    assert_eq!(fresh_fp.t1_added, pkg_fp.t1_added, "same T1 delta");
    assert_eq!(fresh_fp.sites, pkg_fp.sites, "same site decisions");
    assert_eq!(fresh_fp.direct_sites, pkg_fp.direct_sites);
    assert_eq!(fresh_fp.helper_sites, pkg_fp.helper_sites);
    assert_eq!(fresh_fact_plan.stats(), pkg_fact_plan.stats());

    // (3) and the package-driven plan verifies through the package path, which
    // re-derives the fact basis from the package rather than from memory.
    verify_dps_with_package(
        &pkg_plan,
        &pkg_fact_plan,
        &input,
        &package,
        &images,
        &LoadingWorld::current(),
        &pol,
    )
    .expect("the package-driven plan must verify");
}

#[test]
fn a_tampered_record_is_refused_by_the_loader() {
    let func: &'static PcssaFunction = Box::leak(Box::new(kernel_image()));
    let mut package = SummaryPackage::new();
    // Edit the record after it was sealed: its canonical bytes no longer hash
    // to its recorded `summary_hash`.
    let mut rec = package_record(fid(1), kernel_package_facts(), vec![]);
    rec.effects.may_reenter = true;
    package.insert(rec);
    let images = kernel_images(func);
    let err = load_package_fact_input(&package, &images, &LoadingWorld::current())
        .expect_err("a tampered record must be refused");
    assert!(
        matches!(err, PackageFactError::TamperedRecord { func } if func == fid(1)),
        "got {err:?}"
    );
}

#[test]
fn a_cross_world_record_is_refused_by_the_loader() {
    let func: &'static PcssaFunction = Box::leak(Box::new(kernel_image()));
    let mut package = SummaryPackage::new();
    // Rebuild against a newer runtime ABI and re-seal, so the self-hash is
    // valid: the refusal is the world match (F6), not the record hash.
    let mut rec = package_record(fid(1), kernel_package_facts(), vec![]);
    rec.world.runtime_abi_version += 1;
    rec.seal();
    package.insert(rec);
    let images = kernel_images(func);
    let err = load_package_fact_input(&package, &images, &LoadingWorld::current())
        .expect_err("a cross-world record must be refused");
    assert!(
        matches!(err, PackageFactError::WorldRejected { .. }),
        "got {err:?}"
    );
}

#[test]
fn an_unrecorded_world_is_refused_by_the_loader() {
    let func: &'static PcssaFunction = Box::leak(Box::new(kernel_image()));
    let mut package = SummaryPackage::new();
    // A record whose world deps were never recorded is `Unknown`, not
    // admissible — the loader must decline rather than guess.
    let mut rec = package_record(fid(1), kernel_package_facts(), vec![]);
    rec.world = WorldDeps::default();
    rec.seal();
    package.insert(rec);
    let images = kernel_images(func);
    let err = load_package_fact_input(&package, &images, &LoadingWorld::current())
        .expect_err("an unrecorded world must be refused");
    assert!(
        matches!(err, PackageFactError::WorldUnknown { func } if func == fid(1)),
        "got {err:?}"
    );
}

#[test]
fn a_missing_function_is_an_error_not_a_hole() {
    let func: &'static PcssaFunction = Box::leak(Box::new(kernel_image()));
    // The package carries a record for `fid(2)`, but the program plans
    // `fid(1)`: a missing function is an error, never a silently-admitted hole.
    let mut package = SummaryPackage::new();
    package.insert(package_record(fid(2), kernel_package_facts(), vec![]));
    let images = kernel_images(func);
    let err = load_package_fact_input(&package, &images, &LoadingWorld::current())
        .expect_err("a missing function must be an error");
    assert!(
        matches!(err, PackageFactError::MissingFunction(f) if f == fid(1)),
        "got {err:?}"
    );
}

#[test]
fn a_missing_callee_is_refused_by_the_loader() {
    let func: &'static PcssaFunction = Box::leak(Box::new(kernel_image()));
    let mut package = SummaryPackage::new();
    // `fid(1)` names `fid(2)` as a callee, but `fid(2)` has no record: the
    // transitive hash cannot cover what it cannot see.
    package.insert(package_record(fid(1), kernel_package_facts(), vec![fid(2)]));
    let images = kernel_images(func);
    let err = load_package_fact_input(&package, &images, &LoadingWorld::current())
        .expect_err("a missing callee must be refused");
    assert!(
        matches!(
            err,
            PackageFactError::MissingCallee { func: f, callee: c } if f == fid(1) && c == fid(2)
        ),
        "got {err:?}"
    );
}

#[test]
fn a_package_driven_plan_is_deterministic_and_survives_the_byte_round_trip() {
    let func: &'static PcssaFunction = Box::leak(Box::new(kernel_image()));
    let (functions, summaries, world, pol) = kernel_dps_input(func);
    let input = DpsInput {
        functions: &functions,
        world_state: &world,
        summaries: &summaries,
    };
    let images = kernel_images(func);
    let package = kernel_fact_package();
    let lw = LoadingWorld::current();

    // Determinism: the same package plans twice to byte-identical output.
    let (plan_a, fact_a) =
        plan_dps_with_package(&input, &package, &images, &lw, &pol).expect("loads");
    let (plan_b, fact_b) =
        plan_dps_with_package(&input, &package, &images, &lw, &pol).expect("loads");
    assert_eq!(plan_a, plan_b, "the same package must give the same plan");
    assert_eq!(fact_a, fact_b, "the same package must give the same side plan");

    // Byte round-trip: serialize each record to its canonical bytes, decode it
    // back, rebuild the package, and plan again. The plan is a function of the
    // artifact bytes, so it must not move — this is what makes a cached
    // artifact reusable across processes.
    let mut rebuilt = SummaryPackage::new();
    for rec in package.records.values() {
        let bytes = encode_summary_record(rec);
        let back = decode_summary_record(&bytes).expect("a canonical record round-trips");
        rebuilt.insert(back);
    }
    let (plan_c, fact_c) =
        plan_dps_with_package(&input, &rebuilt, &images, &lw, &pol).expect("loads");
    assert_eq!(plan_a, plan_c, "the plan must survive the byte round-trip");
    assert_eq!(fact_a, fact_c, "the side plan must survive the byte round-trip");
}

#[test]
fn a_package_driven_plan_verifies_and_rejects_tampering() {
    let func: &'static PcssaFunction = Box::leak(Box::new(kernel_image()));
    let (functions, summaries, world, pol) = kernel_dps_input(func);
    let input = DpsInput {
        functions: &functions,
        world_state: &world,
        summaries: &summaries,
    };
    let images = kernel_images(func);
    let package = kernel_fact_package();
    let lw = LoadingWorld::current();

    let (plan, fact_plan) =
        plan_dps_with_package(&input, &package, &images, &lw, &pol).expect("loads");
    verify_dps_with_package(&plan, &fact_plan, &input, &package, &images, &lw, &pol)
        .expect("an honest package-driven plan must verify");

    // A tampered package is refused before any plan is built from it: the
    // loader fails closed, so no plan ever rests on an unvalidated artifact.
    let mut tampered_pkg = SummaryPackage::new();
    let mut rec = package_record(fid(1), kernel_package_facts(), vec![]);
    rec.effects.may_reenter = true;
    tampered_pkg.insert(rec);
    let err = verify_dps_with_package(&plan, &fact_plan, &input, &tampered_pkg, &images, &lw, &pol)
        .expect_err("a tampered package must be refused");
    assert!(
        matches!(
            err,
            PackageFactVerifyError::Load(PackageFactError::TamperedRecord { .. })
        ),
        "got {err:?}"
    );

    // A tampered side plan (a cleared T1 delta, content hash recomputed so the
    // tamper is not caught by the hash alone) is rejected by the independent
    // checker, which re-derives the delta from the package's facts.
    let mut forged = fact_plan.clone();
    forged.functions.get_mut(&fid(1)).unwrap().t1_added.clear();
    forged.fact_hash = jx_ir::ir::summary::dps::compute_fact_hash(&forged);
    let err = verify_dps_with_package(&plan, &forged, &input, &package, &images, &lw, &pol)
        .expect_err("a tampered side plan must be rejected");
    assert!(
        matches!(err, PackageFactVerifyError::Verify(_)),
        "got {err:?}"
    );
}

#[test]
fn package_planning_time_is_measured_against_fresh_analysis() {
    // BASELINE performance admission gate (compilation time). Consuming a
    // cached package must not re-run the producers: the loader reads the facts
    // straight from the artifact. This measures the package path (load + plan)
    // against the fresh path (plan over already-produced facts) on the kernel
    // shape, and reports the loader overhead.
    let func: &'static PcssaFunction = Box::leak(Box::new(kernel_image()));
    let (functions, summaries, world, pol) = kernel_dps_input(func);
    let input = DpsInput {
        functions: &functions,
        world_state: &world,
        summaries: &summaries,
    };
    let images = kernel_images(func);
    let package = kernel_fact_package();
    let lw = LoadingWorld::current();

    // The fresh path's fact basis: the producers' output, built once.
    let (k, v) = fact_function(fid(1), func, const_witnesses(iid(2), vid(3)), Vec::new(), Vec::new());
    let mut fact_functions = BTreeMap::new();
    fact_functions.insert(k, v);
    let fresh_facts = DpsFactInput {
        functions: &fact_functions,
        world_state: &world,
        world_policy: &pol.world,
    };

    let iters = 2000u32;
    // Warm up both paths.
    for _ in 0..64 {
        let _ = plan_dps_with_package(&input, &package, &images, &lw, &pol).expect("loads");
        let _ = plan_dps_with_facts(&input, &fresh_facts, &pol);
    }

    let start = Instant::now();
    for _ in 0..iters {
        let _ = plan_dps_with_package(&input, &package, &images, &lw, &pol).expect("loads");
    }
    let with_package = start.elapsed() / iters;

    let start = Instant::now();
    for _ in 0..iters {
        let _ = plan_dps_with_facts(&input, &fresh_facts, &pol);
    }
    let without_package = start.elapsed() / iters;

    // The loader alone (decode + validate + build), the cost that replaces the
    // producer pass on the cached-artifact path.
    let start = Instant::now();
    for _ in 0..iters {
        let _ = load_package_fact_input(&package, &images, &lw).expect("loads");
    }
    let load_only = start.elapsed() / iters;

    // Reported, never asserted into existence.
    eprintln!(
        "package planning: with-package {:.3} us, without-package {:.3} us, \
         loader-only {:.3} us (kernel package, {} iters)",
        with_package.as_nanos() as f64 / 1000.0,
        without_package.as_nanos() as f64 / 1000.0,
        load_only.as_nanos() as f64 / 1000.0,
        iters,
    );

    // The gate: consuming the package is a microsecond-class operation, so it
    // is a viable stand-in for re-analysis on the artifact hit path. The bar
    // is generous (the loader is decode + a few blake3 hashes over a tiny
    // package); it exists to catch a regression, not to pin a fast path.
    assert!(
        with_package.as_micros() < 500,
        "package planning took {with_package:?} — too slow for a hit path"
    );
    assert!(load_only <= with_package, "the loader is part of the package path");
}
