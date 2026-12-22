//! Cranelift's proof-gated stage — the LLVM backend's gate, mirrored.
//!
//! `backend::llvm::pipeline` landed a policy-gated stage that runs the JX
//! proof-gated passes over PC-SSA *before* lowering. This suite is the
//! Cranelift twin's independent disposition. It pins four properties:
//!
//! 1. **Default off.** A pipeline built the ordinary way refuses the stage:
//!    no function is handed to the chain, nothing is rewritten, and the
//!    artifact is exactly what the stock pipeline produces — down to the
//!    emitted machine code, which is compared byte for byte against a
//!    pipeline that admits the stage.
//! 2. **Opt in runs the passes, and the verifier runs with them.** With the
//!    gate admitted, the chain runs T1 → T1-mem → T2 → T3 → T4 → T5 over the
//!    offered function, the witnessed typed-array load is rewritten, and the
//!    `IndependentVerifier` certified the rewrite inside the pass.
//! 3. **A tampered witness is a fallback, never a rewrite.** Removing one
//!    fact costs the transform; the image and the effect map keep the
//!    generic semantics the rewrite would have discharged.
//! 4. **Cross-backend parity.** The same PC-SSA image and the same witness
//!    tables through the LLVM stage and the Cranelift stage apply the same
//!    transforms, and the same MSSA kernel executes bit-exactly through both
//!    backends — including with the stage admitted on the Cranelift side.
//!
//! The proof itself is not re-decided here: the stage calls
//! `opt::pipeline::run_pipeline`, the single runner both backends share, so
//! every transform is witness-checked by the pass that proposes it and
//! independently re-verified afterwards (finding F3).
//!
//! The execution half is gated on BOTH backends: a differential test that
//! only has one side is not a differential test.

#![cfg(feature = "cranelift-backend")]

mod cranelift_common;

use std::collections::{BTreeMap, HashMap, HashSet};

use cranelift_common::Compiled;
use jx_ir::artifact::cache::ArtifactCache;
use jx_ir::artifact::format::{InstalledVariant, NativeVariant, StackMap, TargetFeatures, UnwindInfo};
use jx_ir::artifact::install::install_native_variant;
use jx_ir::backend::cranelift::emit::{
    extract_text_and_symbol as cl_extract_text, link_text_image as cl_link, CraneliftEmitter,
};
use jx_ir::backend::cranelift::pipeline::{
    policy_for, policy_for_with_gating, run_proof_gated_stage, CraneliftOptLevel, CraneliftPipeline,
    PipelinePolicy, ProofGatedFunction, ProofGatedMetrics, PROOF_GATED_PASSES,
};
use jx_ir::backend::cranelift::CraneliftBuilder;
use jx_ir::backend::mssa::{ConstImm, MInstId, MOp, MType, MValueId, MssaFunction};
use jx_ir::ir::facts::grammar::FactId;
use jx_ir::ir::pcssa::block::Terminator;
use jx_ir::ir::pcssa::cfg::Cfg;
use jx_ir::ir::pcssa::effects::{EffectSummary, Location};
use jx_ir::ir::pcssa::ids::{InstId, ParamId, ValueId};
use jx_ir::ir::pcssa::ops::PcOp;
use jx_ir::ir::pcssa::transform::IndependentVerifier;
use jx_ir::ir::pcssa::value::ValueDefinition;
use jx_ir::opt::pipeline::{
    run_pipeline, PipelineBudgets, PipelineInput, PipelineReport, WitnessTables,
};
use jx_ir::opt::t1_numeric::T1Fact;
use jx_ir::opt::t1_pass::T1RejectReason;
use jx_ir::verify::PcssaFunction;

// ---------------------------------------------------------------------------
// The image: `arr = TypedArrayLoad(buf, idx); return arr`
// ---------------------------------------------------------------------------

const fn vid(n: u32) -> ValueId {
    ValueId(n)
}
const fn iid(n: u32) -> InstId {
    InstId(n)
}

/// The typed-array buffer (a parameter).
const BUF: ValueId = vid(1);
/// The element index (a parameter).
const IDX: ValueId = vid(2);
/// The load's result.
const OUT: ValueId = vid(3);
const LOAD: InstId = iid(0);

/// The generic effect summary for the load — what the function looks like
/// *before* any transform: a typed-array load may throw and may call user
/// code (the detach check), so it reads `Elements(buf)`.
fn ta_load_effects() -> EffectSummary {
    let mut e = EffectSummary::pure();
    e.may_throw = true;
    e.may_call_user_code = true;
    e.reads.insert(Location::Elements(BUF));
    e
}

/// Build the image. Called once per side that needs it: the `Cfg` is not
/// `Clone` (its `EdgeId`s are a permanent, dense allocation), so a caller
/// that runs the stage twice over the same function builds the input twice.
fn image() -> (PcssaFunction, Cfg, HashMap<InstId, EffectSummary>) {
    let mut cfg = Cfg::new();
    let b0 = cfg.add_block();
    cfg.block_mut(b0).instructions.push(LOAD);

    let mut func = PcssaFunction::new(b0);
    func.blocks.insert(b0, vec![LOAD]);
    func.insts.insert(LOAD, PcOp::TypedArrayLoad { arr: BUF, idx: IDX });
    func.terminators
        .insert(b0, Terminator::Return { value: Some(OUT) });
    // CORRECTION-C registry: the load's result, plus the two parameters. A
    // parameter dominates the entry, which is what the dominance checks
    // assume.
    func.value_defs.insert(OUT, ValueDefinition::Instruction(LOAD));
    func.value_defs
        .insert(BUF, ValueDefinition::Parameter(ParamId(0)));
    func.value_defs
        .insert(IDX, ValueDefinition::Parameter(ParamId(1)));

    let mut effects = HashMap::new();
    effects.insert(LOAD, ta_load_effects());
    (func, cfg, effects)
}

/// Every witness the T1 typed-array rewrite needs.
///
/// The same set `tests/verify/pipeline.rs` feeds the full chain, so the
/// refusal paths exercised below are the pass's own, not a fixture artifact.
fn full_witnesses() -> HashSet<T1Fact> {
    [
        T1Fact::NonNull(BUF),
        T1Fact::TypedArrayKind(BUF, "Float64Array"),
        // The one legal derivation the pass performs (`TypedArrayKind` is the
        // exact-type claim in another shape).
        T1Fact::ExactType(BUF, "Float64Array"),
        T1Fact::StableBacking(BUF),
        T1Fact::GcPin(BUF),
        T1Fact::ExactInteger(IDX),
        T1Fact::IntRange(IDX, 0, 99),
        // Half-open: the inclusive interval [0, 99] is licensed by [0, 100).
        T1Fact::InBounds(IDX, 0, 100),
        T1Fact::NoByteOffsetOverflow(BUF, IDX, 8),
    ]
    .into_iter()
    .collect()
}

/// A complete `T1Fact` → `FactId` map: every fact the pass records must be
/// nameable, or the C3/F6 packaging gate refuses the artifact.
fn fact_ids(supplied: &HashSet<T1Fact>) -> BTreeMap<T1Fact, FactId> {
    supplied
        .iter()
        .enumerate()
        .map(|(n, f)| (*f, FactId(n as u64 + 1)))
        .collect()
}

/// The fact-family names the stage's skip check reads. Documentation only —
/// the stage tests emptiness, never names.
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

fn fact_names(supplied: &HashSet<T1Fact>) -> Vec<&'static str> {
    let mut names: Vec<&'static str> = supplied.iter().map(fact_name).collect();
    names.sort_unstable();
    names
}

// ---------------------------------------------------------------------------
// The Cranelift-side function offered to the stage
// ---------------------------------------------------------------------------

/// One admitted PC-SSA function, handed to the stage whole.
///
/// The image is held in an `Option` so the test can *observe* that a refused
/// stage never consumed it: `take_pipeline_input` is the only way the option
/// empties, and `install_report` the only way the report slot fills.
struct ClFunction {
    input: Option<PipelineInput>,
    facts: Vec<&'static str>,
    report: Option<PipelineReport>,
}

impl ClFunction {
    fn new(supplied: HashSet<T1Fact>) -> Self {
        let (func, cfg, effects) = image();
        Self {
            input: Some(PipelineInput {
                func,
                cfg,
                effects,
                witnesses: WitnessTables {
                    t1_supplied: supplied.clone(),
                    t1_fact_ids: fact_ids(&supplied),
                    ..WitnessTables::default()
                },
            }),
            facts: fact_names(&supplied),
            report: None,
        }
    }
}

impl ProofGatedFunction for ClFunction {
    fn established_facts(&self) -> &[&'static str] {
        &self.facts
    }

    fn take_pipeline_input(&mut self) -> PipelineInput {
        self.input
            .take()
            .expect("the stage takes the image exactly once per admitted function")
    }

    fn install_report(&mut self, report: PipelineReport) {
        self.report = Some(report);
    }
}

/// The declared pass names, in declaration order.
fn pass_names() -> Vec<&'static str> {
    PROOF_GATED_PASSES.iter().map(|p| p.name).collect()
}

/// `sum(a: f64*, n: i64) -> f64` — the M3 kernel, the same shape
/// `tests/cranelift_differential.rs` runs through both backends.
///
/// Lives at the top level because both halves use it: the default-off
/// comparison compiles it through Cranelift, and the cross-backend half
/// compiles it through LLVM as well.
fn f64loop_mssa() -> MssaFunction {
    let mut f = MssaFunction::new(MType::F64);
    f.params.push((MValueId(0), MType::Ptr));
    f.params.push((MValueId(1), MType::I64));
    let b0 = f.entry;
    let b1 = f.add_block();
    let b2 = f.add_block();
    let b3 = f.add_block();
    f.add_inst_at(
        b0,
        MInstId(100),
        MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) },
        MType::I64,
    );
    f.add_inst_at(
        b0,
        MInstId(101),
        MOp::Const { ty: MType::F64, imm: ConstImm::Float(0.0f64.to_bits()) },
        MType::F64,
    );
    f.add_inst_at(
        b0,
        MInstId(102),
        MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) },
        MType::I64,
    );
    f.add_inst_at(b0, MInstId(103), MOp::Jump { target: b1 }, MType::Void);
    let mut ops_i = BTreeMap::new();
    ops_i.insert(jx_ir::ir::pcssa::ids::EdgeId(0), (b0, MValueId(100)));
    ops_i.insert(jx_ir::ir::pcssa::ids::EdgeId(1), (b2, MValueId(111)));
    f.add_inst_at(b1, MInstId(104), MOp::Phi { block: b1, operands: ops_i }, MType::I64);
    let mut ops_sum = BTreeMap::new();
    ops_sum.insert(jx_ir::ir::pcssa::ids::EdgeId(0), (b0, MValueId(101)));
    ops_sum.insert(jx_ir::ir::pcssa::ids::EdgeId(1), (b2, MValueId(110)));
    f.add_inst_at(b1, MInstId(105), MOp::Phi { block: b1, operands: ops_sum }, MType::F64);
    f.add_inst_at(
        b1,
        MInstId(106),
        MOp::ICmp {
            op: jx_ir::backend::mssa::CmpOp::Lt,
            ty: MType::I64,
            a: MValueId(104),
            b: MValueId(1),
        },
        MType::I8,
    );
    f.add_inst_at(
        b1,
        MInstId(107),
        MOp::Br { cond: MValueId(106), then: b2, els: b3 },
        MType::Void,
    );
    f.add_inst_at(
        b2,
        MInstId(108),
        MOp::Gep { ty: MType::F64, base: MValueId(0), index: MValueId(104) },
        MType::Ptr,
    );
    f.add_inst_at(
        b2,
        MInstId(109),
        MOp::Load { ty: MType::F64, addr: MValueId(108), offset: 0 },
        MType::F64,
    );
    f.add_inst_at(
        b2,
        MInstId(110),
        MOp::FAdd { ty: MType::F64, a: MValueId(105), b: MValueId(109) },
        MType::F64,
    );
    f.add_inst_at(
        b2,
        MInstId(111),
        MOp::Add { ty: MType::I64, a: MValueId(104), b: MValueId(102) },
        MType::I64,
    );
    f.add_inst_at(b2, MInstId(112), MOp::Jump { target: b1 }, MType::Void);
    f.add_inst_at(b3, MInstId(113), MOp::Ret { val: Some(MValueId(105)) }, MType::Void);
    f
}

// ---------------------------------------------------------------------------
// 1. Default off
// ---------------------------------------------------------------------------

/// Default-off: the stage runs nothing, whatever the function carries.
///
/// The policy gate is consulted before a function is handed to the chain, so
/// a function with a full witness set still sees no pass, keeps its image,
/// and produces no metrics.
#[test]
fn the_default_policy_runs_no_proof_gated_pass() {
    let policy: PipelinePolicy = policy_for(CraneliftOptLevel::Aggressive);
    assert!(!policy.enable_proof_gated, "the stage must be opt-in");
    let mut f = ClFunction::new(full_witnesses());

    let metrics: ProofGatedMetrics =
        run_proof_gated_stage(&policy, std::slice::from_mut(&mut f));

    assert!(!metrics.enabled);
    assert!(
        f.input.is_some(),
        "a refused stage must not consume the function's image"
    );
    assert!(
        f.report.is_none(),
        "a refused stage must not install a report"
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
    // plan it came from — and the vocabulary is the LLVM backend's.
    assert_eq!(metrics.passes.len(), PROOF_GATED_PASSES.len());
    assert_eq!(
        metrics.passes.iter().map(|p| p.name).collect::<Vec<_>>(),
        pass_names()
    );
}

/// Default-off, at the artifact level: admitting the stage changes nothing
/// the ISA sees.
///
/// The gate lives entirely on the PC-SSA side of the lowering, so a pipeline
/// built with the stage admitted must emit the same machine code as one built
/// without it. Compared byte for byte on the entry function's `.text`, which
/// is the claim that matters — the object headers around it are not code.
#[test]
fn an_admitted_gate_emits_the_same_code_as_the_default() {
    let mssa = f64loop_mssa();

    let default_text = cl_entry_text(&mssa, CraneliftOptLevel::Aggressive, false);
    let admitted_text = cl_entry_text(&mssa, CraneliftOptLevel::Aggressive, true);
    assert_eq!(
        default_text, admitted_text,
        "admitting the proof-gated stage must not change the emitted code"
    );

    // And the ISA itself is untouched by the knob: same level, verifier on.
    let plain = CraneliftPipeline::new(CraneliftOptLevel::Aggressive).expect("isa");
    let gated =
        CraneliftPipeline::new_with_proof_gating(CraneliftOptLevel::Aggressive, true).expect("isa");
    assert!(!plain.policy().enable_proof_gated);
    assert!(gated.policy().enable_proof_gated);
    assert_eq!(plain.opt_level(), gated.opt_level());
    assert!(gated.opt_level().verify(), "the IR verifier stays unconditional");
}

// ---------------------------------------------------------------------------
// 2. Opt in: the passes run, and the verifier runs with them
// ---------------------------------------------------------------------------

/// Enabled-on: the chain runs over the function whose facts are established,
/// applies the rewrite, and the `IndependentVerifier` certified it.
#[test]
fn an_admitted_stage_runs_the_chain_and_verifies_it() {
    let policy = policy_for_with_gating(CraneliftOptLevel::Aggressive, true);
    let mut f = ClFunction::new(full_witnesses());

    let metrics = run_proof_gated_stage(&policy, std::slice::from_mut(&mut f));

    assert!(metrics.enabled);
    assert!(f.input.is_none(), "the stage consumed the image it was offered");
    let report = f.report.as_ref().expect("the stage installed a report");

    // The chain's own account: one transform installed, nothing rolled back,
    // nothing left generic.
    assert_eq!(report.transforms_applied(), 1);
    assert!(report.is_clean(), "no pass may be rolled back here");
    assert!(report.rolled_back_passes().is_empty());
    assert_eq!(report.stats.passes_run, 6, "all six stages ran");
    assert_eq!(report.stats.passes_verified, 6);
    // T1-mem is a stage of its own — the typed-memory package over the sites
    // T1 numeric could not prove — so it ran and was verified even though
    // this image leaves it nothing to rewrite.
    assert!(
        report.t1_mem.report.is_some(),
        "T1-mem ran: {:?}",
        report.t1_mem.outcome
    );
    assert!(report.t1_mem.verified(), "T1-mem: {:?}", report.t1_mem.outcome);
    assert!(!report.t1_mem.rolled_back());

    // The named pass that did the work: the typed-array load, rewritten and
    // verifier-certified.
    let t1 = metrics
        .pass("jx-typed-memory-eliminate")
        .expect("the T1 pass is declared");
    assert_eq!(t1.functions_offered, 1);
    assert_eq!(t1.applied, 1, "the typed-array load must be rewritten");
    assert_eq!(t1.fallback, 0, "a fully witnessed site does not fall back");
    assert_eq!(
        t1.verified, 1,
        "the applied transform reached the IndependentVerifier"
    );
    assert_eq!(metrics.transforms_applied(), 1);
    assert_eq!(metrics.chain_transforms_applied(), 1);

    // The refinement is real: the raw load is pure, and it still reads the
    // buffer's elements — the rewrite discharged the throw and the detach
    // check rather than deleting the access.
    let t1_report = report.t1.report().expect("T1 ran");
    assert!(report.t1.verified(), "T1: {:?}", report.t1.outcome);
    assert_eq!(t1_report.applied.len(), 1);
    let after = &report.effects_after[&LOAD];
    assert!(!after.may_throw, "the raw load cannot throw");
    assert!(!after.may_call_user_code, "the raw load cannot re-enter");
    assert!(after.reads.contains(&Location::Elements(BUF)));

    // Every declared pass was offered to the function, in declaration order,
    // and the ones with no site on this image applied nothing rather than
    // guessing.
    for m in &metrics.passes {
        assert_eq!(m.functions_offered, 1, "`{}` must be offered", m.name);
    }
    for name in [
        "jx-guard-specialize",
        "jx-bounded-inline",
        "jx-const-arg-specialize",
        "jx-fp-reassoc",
    ] {
        let m = metrics.pass(name).expect("declared");
        assert_eq!(m.applied, 0, "{name} has no site on this image");
        assert_eq!(m.verified, 0, "{name} verified nothing");
    }
    // The chain reports the stages no declared name covers, so nothing it
    // installed is invisible.
    assert_eq!(metrics.chain.rolled_back.len(), 0);
    assert!(metrics.chain.instructions_before >= 1);
    assert_eq!(
        metrics.chain.instructions_after,
        metrics.chain.instructions_before,
        "a no-op rewrite must not renumber the image"
    );
}

// ---------------------------------------------------------------------------
// 3. Tampered facts
// ---------------------------------------------------------------------------

/// Tampered facts: a witness removed is a fallback, never a rewrite.
///
/// `GcPin` is not derivable from `StableBacking` — a compacting GC can still
/// relocate the backing store — so removing it must cost the rewrite. The
/// function still carries facts (so the chain is offered it), but the pass
/// refuses the transform: applied 0, fallback 1, no certificate, and the
/// generic effects survive untouched.
#[test]
fn a_function_with_tampered_facts_gets_no_pass_applied() {
    let policy = policy_for_with_gating(CraneliftOptLevel::Aggressive, true);
    let mut supplied = full_witnesses();
    assert!(supplied.remove(&T1Fact::GcPin(BUF)), "the witness was there");
    let mut f = ClFunction::new(supplied);

    let metrics = run_proof_gated_stage(&policy, std::slice::from_mut(&mut f));
    let report = f.report.as_ref().expect("the stage installed a report");

    let t1 = metrics
        .pass("jx-typed-memory-eliminate")
        .expect("declared");
    assert_eq!(t1.functions_offered, 1, "a tampered function still has facts");
    assert_eq!(t1.applied, 0, "a missing witness must cost the rewrite");
    // Two, not one: T1 numeric declines the site and records its helper
    // call, and because it installed nothing the site is still unclaimed, so
    // the T1-mem package is offered the same site and declines it too. Each
    // stage accounts for the site it was handed; the chain's own
    // `generic_fallbacks` is the same total.
    assert_eq!(t1.fallback, 2, "both T1 stages fall back on the same site");
    assert_eq!(
        report.t1.report().expect("T1 ran").helper_calls.len(),
        1,
        "T1 numeric's own fallback"
    );
    assert_eq!(
        report
            .t1_mem
            .report()
            .expect("T1-mem ran")
            .helper_calls
            .len(),
        1,
        "T1-mem took over the site T1 left unclaimed"
    );
    assert_eq!(report.stats.generic_fallbacks, 2);
    assert_eq!(
        t1.verified, 0,
        "a witness-check refusal never reaches the verifier"
    );
    assert_eq!(metrics.transforms_applied(), 0);
    assert_eq!(metrics.chain_transforms_applied(), 0);

    // The generic effects still describe the unoptimized load: the fallback
    // keeps the throwing, user-code-calling semantics the rewrite would have
    // discharged.
    let after = &report.effects_after[&LOAD];
    assert!(after.may_throw, "the fallback keeps the generic semantics");
    assert!(after.may_call_user_code);
    assert!(after.reads.contains(&Location::Elements(BUF)));
    // The pass accounted for the site rather than dropping it.
    let t1_report = report.t1.report().expect("T1 ran");
    assert!(t1_report.applied.is_empty());
    assert_eq!(t1_report.helper_calls, vec![LOAD]);
    assert!(
        matches!(
            t1_report.rejected[0].reason,
            T1RejectReason::MissingFacts(_)
        ),
        "the refusal must name the missing witness, got {:?}",
        t1_report.rejected[0].reason
    );
}

/// No facts at all: the stage skips the function before the chain sees it.
///
/// This is the stage's own gate — distinct from a pass's witness gate. A
/// skipped function is counted, not silently dropped, and its image is never
/// consumed.
#[test]
fn a_function_with_no_facts_is_skipped_before_the_chain() {
    let policy = policy_for_with_gating(CraneliftOptLevel::Aggressive, true);
    let mut f = ClFunction::new(HashSet::new());
    assert!(f.established_facts().is_empty());

    let metrics = run_proof_gated_stage(&policy, std::slice::from_mut(&mut f));

    assert!(
        f.input.is_some(),
        "a skipped function must not be handed to the chain"
    );
    assert!(f.report.is_none(), "a skipped function gets no report");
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
    let policy = policy_for_with_gating(CraneliftOptLevel::Aggressive, true);
    let good = ClFunction::new(full_witnesses());
    let tampered = {
        let mut supplied = full_witnesses();
        supplied.remove(&T1Fact::GcPin(BUF));
        ClFunction::new(supplied)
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
    // The tampered function's site is offered to both T1 stages — T1
    // numeric declines it, and because nothing was installed the site is
    // still unclaimed for T1-mem, which declines it too. Two stages, two
    // fallbacks, one site.
    assert_eq!(t1.fallback, 2, "the tampered site falls back in both stages");
    assert_eq!(t1.verified, 1, "only the applied transform reached the verifier");
    assert_eq!(metrics.transforms_applied(), 1);
    assert_eq!(metrics.transforms_fallback(), 2);
    assert_eq!(metrics.verifications(), 1);
    assert_eq!(metrics.chain_transforms_applied(), 1);
    // The policy reports the level it was built for.
    assert_eq!(policy.level, CraneliftOptLevel::Aggressive);
    assert_eq!(policy.pass_pipeline, "speed");
    assert!(policy.enable_proof_gated);
}

// ---------------------------------------------------------------------------
// 4. Cross-backend parity (both backends)
// ---------------------------------------------------------------------------

#[cfg(feature = "llvm-backend")]
mod cross_backend {
    use super::*;
    use jx_ir::backend::llvm::pipeline::{
        policy_for_with_gating as llvm_policy,
        run_proof_gated_stage as llvm_run_stage, OptimizationLevel, PassCounts,
        ProofGatedFunction as LlvmProofGatedFunction, ProofGatedPass as LlvmProofGatedPass,
        PROOF_GATED_PASSES as LLVM_PASSES,
    };

    /// The LLVM-side function: the same image, the same witnesses, offered
    /// to the LLVM stage the way `tests/llvm_smoke.rs` offers them.
    ///
    /// It runs the **same shared chain** the Cranelift stage runs
    /// (`opt::pipeline::run_pipeline`, the single runner both backends call)
    /// and reads its per-pass accounts the way the LLVM backend's own
    /// `stage_account` does. Only the T1 pass has a wired producer in either
    /// build, so the other four names apply nothing rather than guessing —
    /// which is exactly what makes the two sides comparable.
    struct LlvmFunction {
        input: Option<PipelineInput>,
        facts: Vec<&'static str>,
        report: Option<PipelineReport>,
    }

    fn llvm_function(supplied: HashSet<T1Fact>) -> LlvmFunction {
        let (func, cfg, effects) = image();
        LlvmFunction {
            input: Some(PipelineInput {
                func,
                cfg,
                effects,
                witnesses: WitnessTables {
                    t1_supplied: supplied.clone(),
                    t1_fact_ids: fact_ids(&supplied),
                    ..WitnessTables::default()
                },
            }),
            facts: fact_names(&supplied),
            report: None,
        }
    }

    /// Which chain stage serves each declared pass name, and what it did —
    /// the LLVM backend's own mapping, restated so this side of the parity
    /// check reads the chain the way the real stage does.
    ///
    /// `jx-typed-memory-eliminate` is served by **two** stages: T1 numeric
    /// and the T1-mem package over the sites T1 could not prove. Its account
    /// is the sum of both stages' own numbers, and a stage that was rolled
    /// back contributes nothing it did not install.
    fn stage_account(name: &str, r: &PipelineReport) -> (usize, usize, bool) {
        let t1 = || {
            (
                r.t1.report().map_or(0, |t| t.applied.len())
                    + r.t1_mem.report().map_or(0, |t| t.applied.len()),
                r.t1.report().map_or(0, |t| t.helper_calls.len())
                    + r.t1_mem.report().map_or(0, |t| t.helper_calls.len()),
                r.t1.rolled_back() || r.t1_mem.rolled_back(),
            )
        };
        match name {
            "jx-typed-memory-eliminate" => t1(),
            "jx-guard-specialize" => (
                r.t2.report().map_or(0, |t| t.applied.len()),
                r.t2.report().map_or(0, |t| t.rejected.len()),
                r.t2.rolled_back(),
            ),
            "jx-bounded-inline" => (
                r.t3.report().map_or(0, |t| t.stats.inlined as usize),
                r.t3.report().map_or(0, |t| t.stats.helper_falls as usize),
                r.t3.rolled_back(),
            ),
            "jx-const-arg-specialize" => (
                r.t3.report().map_or(0, |t| t.stats.const_arg_specialized as usize),
                0,
                r.t3.rolled_back(),
            ),
            // `jx-fp-reassoc` has no stage: the only pass that may relax
            // IEEE-754 evaluation order stays off until something asserts
            // the fact that licenses it.
            _ => (0, 0, false),
        }
    }

    impl LlvmProofGatedFunction for LlvmFunction {
        fn established_facts(&self) -> &[&'static str] {
            &self.facts
        }

        fn run_pass(
            &mut self,
            pass: &LlvmProofGatedPass,
            _verifier: &mut IndependentVerifier,
        ) -> PassCounts {
            // The chain is T1 → T1-mem → T2 → T3 → T4 → T5 over one image, so
            // it runs once per function and every pass offered afterwards
            // reads the same report — the same shape as the real stage.
            if self.report.is_none() {
                let input = self
                    .input
                    .take()
                    .expect("the stage takes the image exactly once per admitted function");
                self.report = Some(run_pipeline(input, &PipelineBudgets::default()));
            }
            let Some(report) = self.report.as_ref() else {
                return PassCounts::default();
            };
            let (applied, fallback, rolled_back) = stage_account(pass.name, report);
            PassCounts {
                applied: if rolled_back { 0 } else { applied },
                fallback,
                verified: if rolled_back { 0 } else { applied },
            }
        }
    }

    /// The two backends' stages are the same gate over the same proof.
    ///
    /// One image, one witness set, run through both stages: the per-pass
    /// counts must agree name for name, and the Cranelift chain's own total
    /// must equal the LLVM stage's total — the second backend is not a second
    /// opinion about what is legal.
    #[test]
    fn both_backends_stages_apply_the_same_transforms() {
        // The vocabulary is shared, entry for entry.
        assert_eq!(PROOF_GATED_PASSES.len(), LLVM_PASSES.len());
        for (cl, lv) in PROOF_GATED_PASSES.iter().zip(LLVM_PASSES.iter()) {
            assert_eq!(cl.name, lv.name);
            assert_eq!(cl.requires_fact, lv.requires_fact);
            assert_eq!(cl.enabled, lv.enabled);
        }

        let policy = policy_for_with_gating(CraneliftOptLevel::Aggressive, true);
        let llvm_pol = llvm_policy(OptimizationLevel::Aggressive, true);

        let mut cl = ClFunction::new(full_witnesses());
        let m_cl = run_proof_gated_stage(&policy, std::slice::from_mut(&mut cl));

        let mut lv = llvm_function(full_witnesses());
        let m_lv = llvm_run_stage(&llvm_pol, std::slice::from_mut(&mut lv));

        assert!(m_cl.enabled && m_lv.enabled);
        assert_eq!(m_cl.passes.len(), m_lv.passes.len());
        for (c, l) in m_cl.passes.iter().zip(m_lv.passes.iter()) {
            assert_eq!(c.name, l.name, "the passes must be declared in the same order");
            assert_eq!(c.applied, l.applied, "{}: applied", c.name);
            assert_eq!(c.fallback, l.fallback, "{}: fallback", c.name);
            assert_eq!(c.verified, l.verified, "{}: verified", c.name);
            assert_eq!(c.functions_offered, l.functions_offered, "{}", c.name);
        }
        assert_eq!(m_cl.transforms_applied(), m_lv.transforms_applied());
        assert_eq!(m_cl.transforms_fallback(), m_lv.transforms_fallback());
        assert_eq!(m_cl.verifications(), m_lv.verifications());
        // The chain's own account covers the stages no declared name names,
        // and on this image that is exactly the one T1 rewrite.
        assert_eq!(m_cl.chain_transforms_applied(), m_lv.transforms_applied());
        assert_eq!(m_cl.chain_transforms_applied(), 1);

        // T1-mem is a stage of the shared chain, not a second opinion about
        // it: both backends read the same report off the same image, so the
        // typed-memory package's own numbers are identical too. It ran and
        // was verified on both sides, and on this image it rewrote nothing —
        // T1 numeric had already claimed the only site.
        let cl_report = cl.report.as_ref().expect("the stage installed a report");
        let lv_report = lv.report.as_ref().expect("the stage installed a report");
        assert!(cl_report.t1_mem.verified(), "T1-mem: {:?}", cl_report.t1_mem.outcome);
        assert!(lv_report.t1_mem.verified(), "T1-mem: {:?}", lv_report.t1_mem.outcome);
        assert_eq!(cl_report.t1_mem.outcome, lv_report.t1_mem.outcome);
        assert_eq!(
            cl_report.t1_mem.report().map_or(0, |r| r.applied.len()),
            lv_report.t1_mem.report().map_or(0, |r| r.applied.len()),
            "T1-mem applied the same number of rewrites on both sides"
        );
        assert_eq!(
            cl_report.t1_mem.report().map_or(0, |r| r.helper_calls.len()),
            lv_report.t1_mem.report().map_or(0, |r| r.helper_calls.len()),
            "T1-mem fell back on the same sites on both sides"
        );
        assert_eq!(cl_report.stats.passes_run, 6, "six stages on both sides");
        assert_eq!(cl_report.stats.passes_run, lv_report.stats.passes_run);
        // The declared pass's applied count is the sum of the two T1 stages,
        // so the arm that reads T1-mem is what makes these agree.
        assert_eq!(
            m_cl.pass("jx-typed-memory-eliminate").expect("declared").applied,
            cl_report.t1.report().map_or(0, |r| r.applied.len())
                + cl_report.t1_mem.report().map_or(0, |r| r.applied.len())
        );

        // And the same disagreement when the witness is tampered: both sides
        // refuse, neither rewrites.
        let mut supplied = full_witnesses();
        supplied.remove(&T1Fact::GcPin(BUF));
        let mut cl_t = ClFunction::new(supplied.clone());
        let mut lv_t = llvm_function(supplied);
        let m_cl_t = run_proof_gated_stage(&policy, std::slice::from_mut(&mut cl_t));
        let m_lv_t = llvm_run_stage(&llvm_pol, std::slice::from_mut(&mut lv_t));
        assert_eq!(m_cl_t.transforms_applied(), 0);
        assert_eq!(m_lv_t.transforms_applied(), 0);
        assert_eq!(m_cl_t.transforms_fallback(), m_lv_t.transforms_fallback());
        // Two, and the same two on both sides: the site is declined by T1
        // numeric, stays unclaimed, and is declined again by T1-mem. The
        // per-pass loop above already checked these agree name for name.
        assert_eq!(m_cl_t.transforms_fallback(), 2);
        let cl_t_report = cl_t.report.as_ref().expect("the stage installed a report");
        let lv_t_report = lv_t.report.as_ref().expect("the stage installed a report");
        assert_eq!(
            cl_t_report.t1.report().map_or(0, |r| r.helper_calls.len()),
            1
        );
        assert_eq!(
            cl_t_report.t1_mem.report().map_or(0, |r| r.helper_calls.len()),
            1
        );
        assert_eq!(
            cl_t_report.t1_mem.report().map_or(0, |r| r.helper_calls.len()),
            lv_t_report.t1_mem.report().map_or(0, |r| r.helper_calls.len()),
            "T1-mem's fallback is the same on both backends"
        );
    }

    // -----------------------------------------------------------------------
    // The execution half: one kernel, two backends, bit-exact.
    // -----------------------------------------------------------------------

    /// Compile one MSSA function through the LLVM backend and install it
    /// (W^X), exactly as `tests/cranelift_differential.rs` does.
    fn compile_llvm(mssa: &MssaFunction, tag: &str, func_id: u32) -> (InstalledVariant, usize) {
        use jx_ir::backend::llvm::{link_text_image, LlvmBuilder, LlvmEmitter, LlvmPipeline};

        let context = inkwell::context::Context::create();
        let mut builder = LlvmBuilder::new(&context, tag);
        builder.build_function(mssa).expect("LLVM IR build");
        let triple = inkwell::targets::TargetMachine::get_default_triple();
        let triple_str = triple.as_str().to_str().unwrap().to_string();
        let pipeline = LlvmPipeline::new(OptimizationLevel::Aggressive, &triple_str).expect("pipeline");
        pipeline.run(builder.module()).expect("pipeline run");
        let emitter = LlvmEmitter::new(&triple_str).expect("emitter");
        let obj = emitter.emit(builder.module()).expect("emit");
        let entry = format!("jx_func_{}", mssa.entry.0);
        let linked = link_text_image(&obj.code, &entry).expect("link");

        let variant = NativeVariant {
            func_id,
            bytecode_hash: [0u8; 32],
            summary_hashes: vec![],
            target_features: TargetFeatures { arch: "x86_64".into(), features: vec![] },
            abi_fingerprint: [0u8; 32],
            code: linked.image,
            relocations: vec![],
            stack_maps: Vec::<StackMap>::new(),
            unwind_info: UnwindInfo {
                func_id,
                frame_size: 0,
                spill_map: HashMap::new(),
                gc_ref_offsets: vec![],
                continuation_links: vec![],
            },
        };
        let dir = std::env::temp_dir().join(format!("{tag}-clpipe-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let cache = ArtifactCache::new(dir).unwrap();
        let installed = install_native_variant(&variant, &cache).expect("install");
        (installed, linked.entry as usize)
    }

    /// The entry function's `.text`, for the byte-identical comparison.
    #[test]
    fn both_backends_execute_the_m3_kernel_bit_exactly() {
        let mssa = f64loop_mssa();

        // Cranelift, through the ordinary (stage-refusing) pipeline.
        let cl: Compiled =
            cranelift_common::compile(&mssa, CraneliftOptLevel::Aggressive).expect("cl compile");
        // Cranelift again, through a pipeline that admits the stage: the
        // gate never reaches the ISA, so this is the same code.
        let admitted = cl_entry_text(&mssa, CraneliftOptLevel::Aggressive, true);
        let default = cl_entry_text(&mssa, CraneliftOptLevel::Aggressive, false);
        assert_eq!(default, admitted, "the admitted gate must emit the same code");

        let (lv, loff) = compile_llvm(&mssa, "jx-clpipe-f64", 301);
        let kc: extern "C" fn(*const f64, i64) -> f64 =
            unsafe { std::mem::transmute(cl.entry_ptr()) };
        let kl: extern "C" fn(*const f64, i64) -> f64 =
            unsafe { std::mem::transmute(lv.code_ptr.add(loff)) };

        // The C5 corners: empty, one element, signed zero, both infinities,
        // a signalling NaN payload, and a long run.
        let buffers: Vec<Vec<f64>> = vec![
            vec![],
            vec![3.5],
            vec![1.0, -1.0],
            vec![-0.0, 0.0, -0.0],
            (0..1000).map(|i| (i as f64) * 0.5 - 250.0).collect(),
            vec![f64::INFINITY, -f64::INFINITY, 1.0],
            vec![f64::NAN, 1.0, f64::INFINITY, -f64::INFINITY],
            vec![f64::from_bits(0x7ff8_0000_0000_0001), f64::INFINITY, -f64::INFINITY],
        ];
        for buf in &buffers {
            let rc = kc(buf.as_ptr(), buf.len() as i64);
            let rl = kl(buf.as_ptr(), buf.len() as i64);
            assert_eq!(
                rc.to_bits(),
                rl.to_bits(),
                "f64loop len {}: cranelift {rc:?} != llvm {rl:?}",
                buf.len()
            );
            let reference: f64 = buf.iter().fold(0.0f64, |a, b| a + b);
            assert_eq!(
                rc.to_bits(),
                reference.to_bits(),
                "f64loop len {}: cranelift disagrees with the reference",
                buf.len()
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Shared lowering helper
// ---------------------------------------------------------------------------

/// The entry function's `.text` bytes for `mssa` compiled through Cranelift
/// at `opt`, with the proof-gated stage admitted (`gating`) or refused.
///
/// The full admission path runs exactly as it runs for the shipped shapes:
/// the Cranelift IR verifier over the built function, then the C4
/// machine-map coverage check. Neither is weakened by the gate.
fn cl_entry_text(mssa: &MssaFunction, opt: CraneliftOptLevel, gating: bool) -> Vec<u8> {
    let mut builder = CraneliftBuilder::new("jx_cl_pipeline");
    builder
        .build_function(mssa)
        .expect("MSSA → Cranelift IR must build");
    let pipeline = CraneliftPipeline::new_with_proof_gating(opt, gating).expect("pipeline");
    let isa = pipeline.isa().expect("isa handle");
    builder
        .verify_with(&*isa)
        .expect("the Cranelift verifier must accept the built IR");
    builder
        .verify_machine_map_coverage(mssa)
        .expect("C4 machine-map coverage");
    let emitter = CraneliftEmitter::new(isa, "jx_cl_pipeline").expect("emitter");
    let emitted = emitter.compile(&builder, mssa).expect("emit");
    let symbol = builder.entry_symbol().to_string();
    let (text, _) = cl_extract_text(&emitted.code, &symbol)
        .expect("the object must define its entry symbol");
    let _ = cl_link; // the linker is exercised by `cranelift_common::compile`
    text
}
// ---------------------------------------------------------------------------
// 5. The emit stage's registry: the same gate, the same account
// ---------------------------------------------------------------------------

/// The M3 kernel shape as a *machine* view — the shape the artifact path
/// lowers, carrying the pre-lowering semantic op under a staged tag.
fn ta_load_view() -> jx_ir::backend::mssa::PcssaFunctionView {
    use jx_ir::backend::mssa::{ConstImm, PcssaInst, PcssaOp};
    use jx_ir::ir::pcssa::ids::ConstantId;

    jx_ir::backend::mssa::PcssaFunctionView {
        entry: jx_ir::ir::pcssa::ids::BlockId(0),
        ret_ty: MType::I64,
        blocks: BTreeMap::from([(jx_ir::ir::pcssa::ids::BlockId(0), vec![LOAD, iid(1)])]),
        insts: BTreeMap::from([
            (
                LOAD,
                PcssaInst {
                    id: LOAD,
                    op: PcssaOp::Other {
                        tag: jx_ir::backend::cranelift::proof_gated::staged_tag::TYPED_ARRAY_LOAD,
                        operands: vec![BUF, IDX],
                    },
                    ty: MType::Ptr,
                },
            ),
            (
                iid(1),
                PcssaInst {
                    id: iid(1),
                    op: PcssaOp::Bin {
                        op: jx_ir::backend::mssa::BinOp::Add,
                        ty: MType::I64,
                        a: BUF,
                        b: IDX,
                    },
                    ty: MType::I64,
                },
            ),
        ]),
        phis: BTreeMap::new(),
        terminators: BTreeMap::from([(
            jx_ir::ir::pcssa::ids::BlockId(0),
            Terminator::Return {
                value: Some(ValueId(4)),
            },
        )]),
        value_defs: BTreeMap::from([
            (OUT, ValueDefinition::Instruction(LOAD)),
            (ValueId(4), ValueDefinition::Instruction(iid(1))),
            (BUF, ValueDefinition::Parameter(ParamId(0))),
            (IDX, ValueDefinition::Parameter(ParamId(1))),
        ]),
        params: vec![(BUF, MType::I64), (IDX, MType::I64)],
        constants: BTreeMap::from([(ConstantId(0), (MType::I64, ConstImm::Int(1)))]),
        edges: BTreeMap::new(),
    }
}

/// The emit stage's effect map: the generic summary for the staged load,
/// keyed by instruction — the shape `StagedFunction::new` takes.
fn ta_load_effects_map() -> HashMap<InstId, EffectSummary> {
    HashMap::from([(LOAD, ta_load_effects())])
}

/// The emit stage is the pipeline's own stage behind a registry.
///
/// `run_proof_gated_emit_stage` projects a staged machine view, offers it to
/// the very same `run_proof_gated_stage` this suite drives directly, and
/// reports what that stage did. So the emit report's per-pass counts must
/// equal the metrics of a direct stage run over the same image and the same
/// witnesses: the registry is plumbing, not a second opinion about what is
/// legal.
#[test]
fn the_emit_stage_reports_what_the_stage_run_did() {
    use jx_ir::backend::cranelift::proof_gated::{
        run_proof_gated_emit_stage, StagedFunction,
    };

    let supplied = full_witnesses();
    let witnesses = WitnessTables {
        t1_supplied: supplied.clone(),
        t1_fact_ids: fact_ids(&supplied),
        ..WitnessTables::default()
    };

    // The emit stage, over the staged machine view.
    let outcome = run_proof_gated_emit_stage(
        CraneliftOptLevel::Aggressive,
        vec![StagedFunction::new(
            ta_load_view(),
            ta_load_effects_map(),
            witnesses.clone(),
            fact_names(&supplied),
        )],
    );

    // The stage, over the same image offered directly.
    let mut direct = ClFunction::new(supplied);
    let metrics = run_proof_gated_stage(
        &policy_for_with_gating(CraneliftOptLevel::Aggressive, true),
        std::slice::from_mut(&mut direct),
    );

    assert!(outcome.report.enabled && metrics.enabled);
    assert_eq!(outcome.report.functions, 1);
    assert_eq!(outcome.report.skipped, 0);
    assert_eq!(outcome.report.unprojectable, 0);
    assert_eq!(outcome.report.passes.len(), metrics.passes.len());
    for (emitted, direct) in outcome.report.passes.iter().zip(metrics.passes.iter()) {
        assert_eq!(emitted.name, direct.name);
        assert_eq!(emitted.applied, direct.applied, "{}: applied", direct.name);
        assert_eq!(emitted.fallback, direct.fallback, "{}: fallback", direct.name);
        assert_eq!(emitted.verified, direct.verified, "{}: verified", direct.name);
    }
    assert_eq!(
        outcome.report.passes.iter().map(|p| p.applied).sum::<usize>(),
        metrics.transforms_applied()
    );
}

/// A rewrite installs into the machine view only when every op of the
/// resulting image has a machine rendering.
///
/// On this image the chain's T1 stage refines the *effect map* — which a
/// machine view does not carry — and leaves the image alone, so the install
/// carries the image back unchanged and succeeds: the generic path is what
/// ships, which is always a correct answer. The forged image is refused by
/// the independent replay, so the chain installed nothing and the view is
/// left exactly as staged too. The refusal path itself — an op the machine
/// view cannot render — is pinned in `proof_gated`'s own unit tests, where a
/// report can be handed a rewritten image directly.
#[test]
fn a_rewrite_installs_only_when_the_view_can_render_it() {
    use jx_ir::backend::cranelift::proof_gated::{
        run_proof_gated_emit_stage, StagedFunction,
    };
    use jx_ir::backend::mssa::PcssaOp;

    let witnesses_for = |supplied: HashSet<T1Fact>| WitnessTables {
        t1_supplied: supplied.clone(),
        t1_fact_ids: fact_ids(&supplied),
        ..WitnessTables::default()
    };
    let staged_load_op = |f: &jx_ir::backend::cranelift::proof_gated::StagedFunction| {
        f.view().insts[&LOAD].op.clone()
    };

    // Well-witnessed: the transform is applied and independently verified,
    // and the resulting image installs cleanly — unchanged, because the
    // refinement it made was to the effect map.
    let outcome = run_proof_gated_emit_stage(
        CraneliftOptLevel::Aggressive,
        vec![StagedFunction::new(
            ta_load_view(),
            ta_load_effects_map(),
            witnesses_for(full_witnesses()),
            fact_names(&full_witnesses()),
        )],
    );
    assert_eq!(outcome.report.installed, 1, "{:?}", outcome.report);
    assert_eq!(outcome.report.declined_installs, 0);
    assert_eq!(
        outcome
            .report
            .passes
            .iter()
            .find(|p| p.name == "jx-typed-memory-eliminate")
            .map(|p| (p.applied, p.fallback, p.verified)),
        Some((1, 0, 1)),
        "the transform applied and was verified"
    );
    assert!(
        matches!(
            staged_load_op(&outcome.functions[0]),
            PcssaOp::Other { tag, .. } if tag == jx_ir::backend::cranelift::proof_gated::staged_tag::TYPED_ARRAY_LOAD
        ),
        "an effect-map refinement installs no image change: {:?}",
        staged_load_op(&outcome.functions[0])
    );

    // Forged: the replay refuses the transform, so the chain installed
    // nothing and the view keeps the op it was staged with.
    let mut forged = full_witnesses();
    forged.remove(&T1Fact::InBounds(IDX, 0, 100));
    forged.insert(T1Fact::InBounds(IDX, 0, 50));
    let outcome = run_proof_gated_emit_stage(
        CraneliftOptLevel::Aggressive,
        vec![StagedFunction::new(
            ta_load_view(),
            ta_load_effects_map(),
            witnesses_for(forged),
            fact_names(&full_witnesses()),
        )],
    );
    assert_eq!(outcome.report.installed, 1, "an unchanged view installs cleanly");
    assert!(
        matches!(
            staged_load_op(&outcome.functions[0]),
            PcssaOp::Other { tag, .. } if tag == jx_ir::backend::cranelift::proof_gated::staged_tag::TYPED_ARRAY_LOAD
        ),
        "a rolled-back transform must leave the staged op in place: {:?}",
        staged_load_op(&outcome.functions[0])
    );
}
