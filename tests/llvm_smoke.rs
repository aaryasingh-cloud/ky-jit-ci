//! Smoke test: can we initialize the native target and create a target machine
//! through inkwell with the llvm-backend feature?
#![cfg(feature = "llvm-backend")]

use inkwell::targets::{InitializationConfig, Target, TargetMachine};

#[test]
fn native_target_registers() {
    Target::initialize_all(&InitializationConfig::default());
    let r = Target::initialize_native(&InitializationConfig::default());
    eprintln!("initialize_native -> {:?}", r);
    let triple = TargetMachine::get_default_triple();
    eprintln!("triple = {}", triple.to_string());
    let t = Target::from_triple(&triple);
    eprintln!("from_triple -> {:?}", t.is_ok());
    let t = t.expect("target from triple");
    let tm = t.create_target_machine(
        &triple,
        "generic",
        "",
        inkwell::OptimizationLevel::Default,
        inkwell::targets::RelocMode::Default,
        inkwell::targets::CodeModel::Default,
    );
    eprintln!("target machine -> {:?}", tm.is_some());
    assert!(tm.is_some());
}

// ---------------------------------------------------------------------------
// A φ whose incoming edge leaves a block the lowering SPLIT
//
// `build_function` runs the LLVM verifier, so these are the narrowest
// possible regression for the two errors the defect produced:
//
//   * "PHI node entries do not match predecessors" — the φ named the
//     pre-split block, which is no longer a predecessor of anything once the
//     helper call / guard ended it with a conditional branch.
//   * "Instruction does not dominate all uses" — the φ consumed a value
//     defined in the post-split continuation, attributed to a block that does
//     not dominate it.
//
// The lowering tracks each MSSA block's TAIL (the post-split continuation)
// and names it for φ incoming operands. See `tests/llvm_exec.rs` T2-D for the
// same shapes executed end to end.
// ---------------------------------------------------------------------------

use jx_ir::backend::llvm::LlvmBuilder;
use jx_ir::backend::mssa::{CmpOp, ConstImm, MOp, MType, MValueId, MssaFunction};
use jx_ir::backend::metal_dispatch::{runtime_helper_dispatch_id, RuntimeHelper};
use jx_ir::ir::pcssa::ids::EdgeId;
use std::collections::BTreeMap;

/// `b0: owner = AllocObject(shape, 2); owner[0] = 42; i = 0; goto b1` — two
/// helper calls, so the lowering splits `b0` into a prefix and two
/// continuations. The loop header's φs take their entry operand from `b0`
/// and their back-edge operand from `b2`; `phi_owner` also consumes the
/// `AllocObject` return word, which is defined in the first continuation.
fn phi_over_a_helper_split_mssa() -> MssaFunction {
    let mut f = MssaFunction::new(MType::I64);
    let b0 = f.entry;
    let b1 = f.add_block();
    let b2 = f.add_block();
    let b3 = f.add_block();

    let shape = f.add_inst(b0, MOp::Const { ty: MType::I64, imm: ConstImm::Int(7) }, MType::I64);
    let count = f.add_inst(b0, MOp::Const { ty: MType::I64, imm: ConstImm::Int(2) }, MType::I64);
    let owner = f.add_inst(
        b0,
        MOp::HelperCall {
            helper: runtime_helper_dispatch_id(RuntimeHelper::AllocObject),
            args: vec![MValueId(shape.0), MValueId(count.0)],
            ret: MType::I64,
        },
        MType::I64,
    );
    let idx0 = f.add_inst(b0, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    let val42 = f.add_inst(b0, MOp::Const { ty: MType::I64, imm: ConstImm::Int(42) }, MType::I64);
    let _store = f.add_inst(
        b0,
        MOp::HelperCall {
            helper: runtime_helper_dispatch_id(RuntimeHelper::StoreRootScalar),
            args: vec![MValueId(owner.0), MValueId(idx0.0), MValueId(val42.0)],
            ret: MType::I64,
        },
        MType::I64,
    );
    let i0 = f.add_inst(b0, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    let ten = f.add_inst(b0, MOp::Const { ty: MType::I64, imm: ConstImm::Int(10) }, MType::I64);
    let one = f.add_inst(b0, MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64);
    f.add_inst(b0, MOp::Jump { target: b1 }, MType::Void);

    let mut ops_i = BTreeMap::new();
    ops_i.insert(EdgeId(0), (b0, MValueId(i0.0)));
    let phi_i = f.add_inst(b1, MOp::Phi { block: b1, operands: ops_i }, MType::I64);
    let mut ops_owner = BTreeMap::new();
    ops_owner.insert(EdgeId(0), (b0, MValueId(owner.0)));
    let phi_owner = f.add_inst(b1, MOp::Phi { block: b1, operands: ops_owner }, MType::I64);
    let cmp = f.add_inst(
        b1,
        MOp::ICmp { op: CmpOp::Lt, ty: MType::I64, a: MValueId(phi_i.0), b: MValueId(ten.0) },
        MType::I8,
    );
    f.add_inst(b1, MOp::Br { cond: MValueId(cmp.0), then: b2, els: b3 }, MType::Void);

    let i2 = f.add_inst(
        b2,
        MOp::Add { ty: MType::I64, a: MValueId(phi_i.0), b: MValueId(one.0) },
        MType::I64,
    );
    f.add_inst(b2, MOp::Jump { target: b1 }, MType::Void);

    let read = f.add_inst(
        b3,
        MOp::HelperCall {
            helper: runtime_helper_dispatch_id(RuntimeHelper::ReadRootSlot),
            args: vec![MValueId(phi_owner.0), MValueId(idx0.0)],
            ret: MType::I64,
        },
        MType::I64,
    );
    f.add_inst(b3, MOp::Ret { val: Some(MValueId(read.0)) }, MType::Void);

    if let MOp::Phi { operands, .. } = &mut f.insts.get_mut(&jx_ir::backend::mssa::MInstId(phi_i.0)).unwrap().op {
        operands.insert(EdgeId(1), (b2, MValueId(i2.0)));
    }
    if let MOp::Phi { operands, .. } =
        &mut f.insts.get_mut(&jx_ir::backend::mssa::MInstId(phi_owner.0)).unwrap().op
    {
        operands.insert(EdgeId(1), (b2, MValueId(owner.0)));
    }
    f
}

/// The helper-split shape must lower to IR the LLVM verifier accepts.
#[test]
fn phi_over_a_helper_split_block_verifies() {
    let context = inkwell::context::Context::create();
    let mut builder = LlvmBuilder::new(&context, "jx_smoke_phi_helper_split");
    builder
        .build_function(&phi_over_a_helper_split_mssa())
        .expect("a φ naming the split block's tail must verify");
}

/// The same shape with a `Guard` instead of the second helper call: the guard
/// splits the block too, and its pass block is the real predecessor.
#[test]
fn phi_over_a_guard_split_block_verifies() {
    let mut f = MssaFunction::new(MType::I64);
    let b0 = f.entry;
    let b1 = f.add_block();
    let b2 = f.add_block();
    let b3 = f.add_block();

    let i0 = f.add_inst(b0, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    let zero = f.add_inst(b0, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    let ten = f.add_inst(b0, MOp::Const { ty: MType::I64, imm: ConstImm::Int(10) }, MType::I64);
    let one = f.add_inst(b0, MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64);
    let ok = f.add_inst(
        b0,
        MOp::ICmp { op: CmpOp::Ge, ty: MType::I64, a: MValueId(zero.0), b: MValueId(zero.0) },
        MType::I8,
    );
    f.add_inst(b0, MOp::Guard { cond: MValueId(ok.0), trap: 7 }, MType::Void);
    f.add_inst(b0, MOp::Jump { target: b1 }, MType::Void);

    let mut ops_i = BTreeMap::new();
    ops_i.insert(EdgeId(0), (b0, MValueId(i0.0)));
    let phi_i = f.add_inst(b1, MOp::Phi { block: b1, operands: ops_i }, MType::I64);
    let cmp = f.add_inst(
        b1,
        MOp::ICmp { op: CmpOp::Lt, ty: MType::I64, a: MValueId(phi_i.0), b: MValueId(ten.0) },
        MType::I8,
    );
    f.add_inst(b1, MOp::Br { cond: MValueId(cmp.0), then: b2, els: b3 }, MType::Void);

    let i2 = f.add_inst(
        b2,
        MOp::Add { ty: MType::I64, a: MValueId(phi_i.0), b: MValueId(one.0) },
        MType::I64,
    );
    f.add_inst(b2, MOp::Jump { target: b1 }, MType::Void);
    f.add_inst(b3, MOp::Ret { val: Some(MValueId(phi_i.0)) }, MType::Void);

    if let MOp::Phi { operands, .. } = &mut f.insts.get_mut(&jx_ir::backend::mssa::MInstId(phi_i.0)).unwrap().op {
        operands.insert(EdgeId(1), (b2, MValueId(i2.0)));
    }

    let context = inkwell::context::Context::create();
    let mut builder = LlvmBuilder::new(&context, "jx_smoke_phi_guard_split");
    builder
        .build_function(&f)
        .expect("a φ naming the guard pass block must verify");
}

// ---------------------------------------------------------------------------
// The proof-gated stage: policy-gated in, witness-gated inside, metrics out
// ---------------------------------------------------------------------------
//
// `backend::llvm::pipeline` owns the gate; the JX pass drivers in `src/opt/`
// own the proof. These tests pin the seam between them with the real T1
// driver over a real PC-SSA function — a `TypedArrayLoad` the T1 pass can
// rewrite when every witness is present:
//
//   * default-off: the stage runs nothing, whatever the function carries;
//   * enabled-on: the named pass runs, applies, and the IndependentVerifier
//     issues a certificate per applied transform;
//   * tampered facts: a witness removed is a fallback, never a rewrite;
//   * no facts at all: the stage skips the function before any pass sees it;
//   * metrics: per-pass counts, in `PROOF_GATED_PASSES` declaration order.

use std::collections::{HashMap, HashSet};

use jx_ir::backend::llvm::pipeline::{
    policy_for, policy_for_with_gating, run_proof_gated_stage, OptimizationLevel, PassCounts,
    PipelinePolicy, ProofGatedFunction, ProofGatedMetrics, ProofGatedPass, PROOF_GATED_PASSES,
};
use jx_ir::ir::facts::grammar::FactId;
use jx_ir::ir::pcssa::cfg::Cfg;
use jx_ir::ir::pcssa::effects::{EffectSummary, Location};
use jx_ir::ir::pcssa::ids::{BlockId, InstId, ValueId};
use jx_ir::ir::pcssa::ops::PcOp;
use jx_ir::ir::pcssa::transform::IndependentVerifier;
use jx_ir::opt::t1_numeric::T1Fact;
use jx_ir::opt::t1_pass::{run_t1_pass, T1Function, T1RejectReason};

/// One admitted PC-SSA function offered to the proof-gated stage.
///
/// The shape is the T1 pass's own fixture shape — `arr = TypedArrayLoad(buf,
/// idx); return arr` with the generic (unoptimized) effect summary. What
/// varies between instances is the supplied witness set — full, tampered, or
/// absent — which is exactly the axis the stage's gate turns on.
struct TaFunction {
    cfg: Cfg,
    insts: HashMap<InstId, PcOp>,
    inst_block: HashMap<InstId, BlockId>,
    value_inst: HashMap<ValueId, InstId>,
    effects: HashMap<InstId, EffectSummary>,
    supplied: HashSet<T1Fact>,
    fact_ids: BTreeMap<T1Fact, FactId>,
    /// Fact-family names derived from `supplied`: what the stage's skip
    /// check reads.
    fact_names: Vec<&'static str>,
    /// Pass names the stage offered to this function, in order — evidence
    /// that the pipeline, not the test, decides what runs.
    offered: Vec<&'static str>,
    /// What each offered pass reported, in the same order as `offered`.
    pass_counts: Vec<(&'static str, PassCounts)>,
}

fn vid(n: u32) -> ValueId {
    ValueId(n)
}

fn iid(n: u32) -> InstId {
    InstId(n)
}

/// The generic effect summary for the fixture's ops — what the function looks
/// like *before* any transform: a typed-array load may throw and may call
/// user code (the detach check), so it reads `Elements(buf)`.
fn effects_for(insts: &HashMap<InstId, PcOp>) -> HashMap<InstId, EffectSummary> {
    let mut out = HashMap::new();
    for (&inst, op) in insts {
        let mut e = EffectSummary::pure();
        if let PcOp::TypedArrayLoad { arr, .. } = op {
            e.may_throw = true;
            e.may_call_user_code = true;
            e.reads.insert(Location::Elements(*arr));
        }
        out.insert(inst, e);
    }
    out
}

/// Every witness the T1 typed-array rewrite needs.
fn full_witnesses() -> HashSet<T1Fact> {
    [
        T1Fact::NonNull(vid(1)),
        T1Fact::TypedArrayKind(vid(1), "Float64Array"),
        T1Fact::StableBacking(vid(1)),
        T1Fact::GcPin(vid(1)),
        T1Fact::ExactInteger(vid(2)),
        T1Fact::IntRange(vid(2), 0, 99),
        T1Fact::InBounds(vid(2), 0, 99),
    ]
    .into_iter()
    .collect()
}

/// The fact-family name the stage's skip check reports. Documentation only —
/// the pipeline tests emptiness, never names.
fn fact_name(fact: &T1Fact) -> &'static str {
    match fact {
        T1Fact::NonNull(_) => "NonNull",
        T1Fact::ExactType(..) => "ExactType",
        T1Fact::ExactInteger(_) => "ExactInteger",
        T1Fact::IntRange(..) => "IntRange",
        T1Fact::InBounds(..) => "InBounds",
        T1Fact::StableBacking(_) => "StableBacking",
        T1Fact::NoAlias(..) => "NoAlias",
        T1Fact::GcPin(_) => "GcPin",
        T1Fact::TypedArrayKind(..) => "TypedArrayKind",
        T1Fact::NoByteOffsetOverflow(..) => "NoByteOffsetOverflow",
        T1Fact::LoopPollSafepoint(_) => "LoopPollSafepoint",
        T1Fact::ShapeFact(..) => "ShapeFact",
        T1Fact::PrototypeFact(..) => "PrototypeFact",
        T1Fact::OwnDataProperty(..) => "OwnDataProperty",
    }
}

fn ta_function(supplied: HashSet<T1Fact>) -> TaFunction {
    let mut cfg = Cfg::new();
    let b0 = cfg.add_block();
    let mut insts = HashMap::new();
    let mut inst_block = HashMap::new();
    let mut value_inst = HashMap::new();
    insts.insert(iid(0), PcOp::TypedArrayLoad { arr: vid(1), idx: vid(2) });
    inst_block.insert(iid(0), b0);
    value_inst.insert(vid(3), iid(0));
    insts.insert(iid(1), PcOp::Return { val: Some(vid(3)) });
    inst_block.insert(iid(1), b0);
    cfg.block_mut(b0).instructions.push(iid(0));
    cfg.block_mut(b0).instructions.push(iid(1));
    let effects = effects_for(&insts);
    let mut fact_names: Vec<&'static str> = supplied.iter().map(fact_name).collect();
    fact_names.sort_unstable();
    TaFunction {
        cfg,
        insts,
        inst_block,
        value_inst,
        effects,
        supplied,
        fact_ids: BTreeMap::new(),
        fact_names,
        offered: Vec::new(),
        pass_counts: Vec::new(),
    }
}

impl ProofGatedFunction for TaFunction {
    fn established_facts(&self) -> &[&'static str] {
        &self.fact_names
    }

    fn run_pass(
        &mut self,
        pass: &ProofGatedPass,
        verifier: &mut IndependentVerifier,
    ) -> PassCounts {
        self.offered.push(pass.name);
        let counts = match pass.name {
            // The one proof-gated pass with a wired producer in this build:
            // the T1 numeric driver, which witness-checks every candidate
            // and verifier-validates every rewrite itself.
            "jx-typed-memory-eliminate" => {
                let f = T1Function {
                    cfg: &self.cfg,
                    insts: &self.insts,
                    inst_block: &self.inst_block,
                    value_inst: &self.value_inst,
                    effects: &self.effects,
                    supplied: &self.supplied,
                    fact_ids: &self.fact_ids,
                    bitwise_sites: &[],
                };
                let report = run_t1_pass(&f, verifier);
                // Every applied transform reached the verifier and passed
                // its refinement check; so did every one it refused. A
                // candidate the witness check rejected first never got that
                // far, which is why `verified` can be smaller than
                // `applied + fallback`.
                let verifier_rejected = report
                    .rejected
                    .iter()
                    .filter(|r| matches!(r.reason, T1RejectReason::VerifierRejected(_)))
                    .count();
                PassCounts {
                    applied: report.applied.len(),
                    fallback: report.helper_calls.len(),
                    verified: report.applied.len() + verifier_rejected,
                }
            }
            // No producer is wired for the remaining names in this build. A
            // pass that cannot prove anything applies nothing: it does not
            // guess, and `jx-fp-reassoc` stays dark until a unit asserts
            // FPReassoc (C5).
            _ => PassCounts::default(),
        };
        self.pass_counts.push((pass.name, counts));
        counts
    }
}

/// Default-off: the stage runs nothing, whatever the function carries.
///
/// The policy gate is consulted before a pass is offered, so a function
/// with a full witness set still sees no pass and produces no metrics.
#[test]
fn the_default_policy_runs_no_proof_gated_pass() {
    let policy: PipelinePolicy = policy_for(OptimizationLevel::Default);
    assert!(!policy.enable_proof_gated, "the stage must be opt-in");
    let mut f = ta_function(full_witnesses());
    let metrics: ProofGatedMetrics =
        run_proof_gated_stage(&policy, std::slice::from_mut(&mut f));

    assert!(!metrics.enabled);
    assert!(
        f.offered.is_empty(),
        "no pass may be offered when the policy is off"
    );
    assert_eq!(metrics.transforms_applied(), 0);
    assert_eq!(metrics.transforms_fallback(), 0);
    assert_eq!(metrics.verifications(), 0);
    assert_eq!(metrics.functions_offered(), 0);
    assert_eq!(
        metrics.functions_skipped(),
        0,
        "a refused stage does not even count functions"
    );
    // The metrics still name every declared pass, so a report reads as the
    // plan it came from.
    assert_eq!(metrics.passes.len(), PROOF_GATED_PASSES.len());
}

/// Enabled-on: the named pass runs over the function whose facts are
/// established, applies the rewrite, and the IndependentVerifier issues a
/// certificate per applied transform.
#[test]
fn an_admitted_stage_runs_the_named_pass_and_verifies_it() {
    let policy = policy_for_with_gating(OptimizationLevel::Default, true);
    let mut f = ta_function(full_witnesses());
    let metrics = run_proof_gated_stage(&policy, std::slice::from_mut(&mut f));

    assert!(metrics.enabled);
    // Every declared pass was offered, in declaration order — the pipeline
    // decides what runs, not the function.
    let names: Vec<&'static str> = PROOF_GATED_PASSES.iter().map(|p| p.name).collect();
    assert_eq!(f.offered, names, "every declared pass is offered, in order");

    // The T1 pass applied its one rewrite, fell back on nothing, and the
    // verifier certified it.
    let t1 = metrics
        .pass("jx-typed-memory-eliminate")
        .expect("the T1 pass is declared");
    assert_eq!(t1.functions_offered, 1);
    assert_eq!(t1.applied, 1, "the typed-array load must be rewritten");
    assert_eq!(t1.fallback, 0);
    assert_eq!(
        t1.verified, 1,
        "the applied transform reached the IndependentVerifier"
    );
    assert_eq!(metrics.transforms_applied(), 1);
    let t1_counts = f
        .pass_counts
        .iter()
        .find(|(name, _)| *name == "jx-typed-memory-eliminate")
        .map(|(_, c)| c)
        .expect("the T1 pass was offered");
    assert_eq!(
        t1_counts.verified, 1,
        "the verifier validated the rewrite inside the pass"
    );

    // The passes with no wired producer applied nothing rather than guessing.
    for name in [
        "jx-guard-specialize",
        "jx-bounded-inline",
        "jx-const-arg-specialize",
        "jx-fp-reassoc",
    ] {
        let m = metrics.pass(name).expect("declared");
        assert_eq!(m.applied, 0, "{name} has no producer in this build");
        assert_eq!(m.fallback, 0, "{name} must not invent a fallback either");
        assert_eq!(m.verified, 0, "{name} verified nothing");
    }
}

/// Tampered facts: a witness removed is a fallback, never a rewrite.
///
/// `GcPin` is not derivable from `StableBacking` — a compacting GC can still
/// relocate the backing store — so removing it must cost the rewrite. The
/// function still carries facts (so the stage offers it), but the pass
/// refuses the transform: applied 0, fallback 1, no certificate.
#[test]
fn a_function_with_tampered_facts_gets_no_pass_applied() {
    let policy = policy_for_with_gating(OptimizationLevel::Default, true);
    let mut supplied = full_witnesses();
    supplied.remove(&T1Fact::GcPin(vid(1)));
    let mut f = ta_function(supplied);
    let metrics = run_proof_gated_stage(&policy, std::slice::from_mut(&mut f));

    let t1 = metrics
        .pass("jx-typed-memory-eliminate")
        .expect("declared");
    assert_eq!(t1.functions_offered, 1, "a tampered function still has facts");
    assert_eq!(t1.applied, 0, "a missing witness must cost the rewrite");
    assert_eq!(t1.fallback, 1, "the site falls back to a helper call");
    assert_eq!(
        t1.verified, 0,
        "a witness-check refusal never reaches the verifier"
    );
    assert_eq!(metrics.transforms_applied(), 0);
    // The generic effects still describe the unoptimized load: the fallback
    // keeps the throwing, user-code-calling semantics the rewrite would have
    // discharged.
    assert!(f.effects[&iid(0)].may_throw);
    assert!(f.effects[&iid(0)].may_call_user_code);
}

/// No facts at all: the stage skips the function before any pass sees it.
///
/// This is the pipeline's own gate — distinct from the pass's witness gate.
/// A skipped function is counted, not silently dropped.
#[test]
fn a_function_with_no_facts_is_skipped_before_any_pass() {
    let policy = policy_for_with_gating(OptimizationLevel::Default, true);
    let mut f = ta_function(HashSet::new());
    assert!(f.established_facts().is_empty());
    let metrics = run_proof_gated_stage(&policy, std::slice::from_mut(&mut f));

    assert!(
        f.offered.is_empty(),
        "no pass may see a function with no fact set"
    );
    assert_eq!(metrics.functions_skipped(), 1);
    assert_eq!(metrics.functions_offered(), 0);
    assert_eq!(metrics.transforms_applied(), 0);
    for m in &metrics.passes {
        assert_eq!(m.functions_skipped, 1, "`{}` must report the skip", m.name);
        assert_eq!(m.applied, 0);
        assert_eq!(m.verified, 0);
    }
}

/// Metrics report per-pass counts, in declaration order.
///
/// Two functions — one fully witnessed, one tampered — so the per-pass
/// numbers are a real sum rather than a single event, and the report names
/// every declared pass with the fact family that licenses it.
#[test]
fn metrics_report_per_pass_counts() {
    let policy = policy_for_with_gating(OptimizationLevel::Aggressive, true);
    let mut good = ta_function(full_witnesses());
    let mut tampered = {
        let mut supplied = full_witnesses();
        supplied.remove(&T1Fact::GcPin(vid(1)));
        ta_function(supplied)
    };
    let metrics = run_proof_gated_stage(&policy, &mut [good, tampered]);

    assert_eq!(metrics.passes.len(), PROOF_GATED_PASSES.len());
    for (m, declared) in metrics.passes.iter().zip(PROOF_GATED_PASSES.iter()) {
        assert_eq!(m.name, declared.name);
        assert_eq!(m.requires_fact, declared.requires_fact);
    }
    let t1 = metrics
        .pass("jx-typed-memory-eliminate")
        .expect("declared");
    assert_eq!(t1.functions_offered, 2, "both functions carry facts");
    assert_eq!(t1.applied, 1, "only the fully-witnessed function rewrites");
    assert_eq!(t1.fallback, 1, "the tampered one falls back");
    assert_eq!(t1.verified, 1, "only the applied transform reached the verifier");
    assert_eq!(metrics.transforms_applied(), 1);
    assert_eq!(metrics.transforms_fallback(), 1);
    assert_eq!(metrics.verifications(), 1);
    // The policy reports the level it was built for.
    assert_eq!(policy.level, OptimizationLevel::Aggressive);
    assert_eq!(policy.pass_pipeline, "default<O3>");
    assert!(policy.enable_proof_gated);
}
