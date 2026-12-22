//! LLVM Optimization Pipeline
//!
//! Configures and runs LLVM optimization passes on the module.
//! Passes are controlled by optimization level and only include
//! transforms that are proven correct via PC-SSA facts.
//!
//! On LLVM 13+ (this build binds LLVM 21) the legacy `PassManagerBuilder`
//! C API is gone, so the pipeline is driven through the new pass manager:
//! `Module::run_passes("default<O2>", &target_machine, options)`.
//
// ---------------------------------------------------------------------------
// Pipeline policy (BASELINE.md freeze rule + M3)
//
// The policy has two halves, and keeping them straight is the whole point:
//
//   * **Proof gating happens before LLVM, not inside it.** A JX-Metal unit
//     reaches this pipeline only after the scalar bridge has admitted it,
//     which means every fact the lowering relied on (non-null receiver,
//     exact type, in-bounds index, stable backing, call target, …) already
//     held on the machine that compiled it. LLVM therefore only ever sees
//     IR that is *already* proven; it is not asked to prove anything, and
//     nothing here can turn an unproven unit into a proven one.
//
//   * **The proof-dependent transforms are opt-in and off.** The JX-specific
//     passes that would consume PC-SSA facts directly — guard-aware
//     specialization, bounded inlining against a code-size budget,
//     constant-argument specialization — are listed in
//     [`PROOF_GATED_PASSES`] with the fact each one requires. None of them
//     is enabled by [`LlvmPipeline::run`]: an unproven transform is worse
//     than a missed one, because a missed one is merely slow.
//
//   * **The gate is a policy, and the policy defaults to off.**
//     [`PipelinePolicy::enable_proof_gated`] is the one switch a caller
//     flips to admit the proof-gated stage ([`run_proof_gated_stage`]). It
//     is `false` unless a caller asks for it by name, and even then a pass
//     runs only on functions whose facts are established: the stage skips
//     a function with an empty fact set before any pass sees it, and each
//     pass still witness-gates every transform it applies — the JX drivers
//     in `src/opt/` are already built that way, so a missing witness is a
//     fallback to the generic path rather than a guess. The build-time
//     `ProofGatedPass::enabled` column stays `false` for every entry (the
//     AOT-hardening freeze, pinned by the artifact policy test); the policy
//     knob composes with that freeze instead of overriding it, and it never
//     reaches `Module::run_passes` — [`LlvmPipeline::run`] verifies and
//     optimizes exactly as before, stage admitted or not.
//
// The optimization *level* is therefore an explicit, named choice made by
// the caller ([`LlvmPipeline::new`]), never inferred from the module, and
// [`LlvmPipeline::run`] verifies the module before it optimizes it: an
// invalid module is a compiler bug, and optimizing one would only launder
// the bug into the artifact.
// ---------------------------------------------------------------------------

use crate::backend::mssa::MssaFunction;
use crate::ir::pcssa::transform::IndependentVerifier;
use inkwell::{
    module::Module,
    values::{BasicValueEnum, InstructionOpcode},
    passes::PassBuilderOptions,
    OptimizationLevel as InkwellOptLevel,
    targets::{TargetMachine, Target, TargetTriple, InitializationConfig, RelocMode, CodeModel},
};

/// Optimization level for the LLVM pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptimizationLevel {
    /// No optimizations (-O0)
    None,
    /// Less optimizations (-O1)
    Less,
    /// Default optimizations (-O2)
    Default,
    /// Aggressive optimizations (-O3)
    Aggressive,
}

impl From<OptimizationLevel> for InkwellOptLevel {
    fn from(level: OptimizationLevel) -> Self {
        match level {
            OptimizationLevel::None => InkwellOptLevel::None,
            OptimizationLevel::Less => InkwellOptLevel::Less,
            OptimizationLevel::Default => InkwellOptLevel::Default,
            OptimizationLevel::Aggressive => InkwellOptLevel::Aggressive,
        }
    }
}

impl OptimizationLevel {
    /// The new-PM pipeline string for this level (`default<O0>` … `default<O3>`).
    /// The exact string handed to `Module::run_passes`.
    pub fn pass_pipeline(&self) -> &'static str {
        match self {
            OptimizationLevel::None => "default<O0>",
            OptimizationLevel::Less => "default<O1>",
            OptimizationLevel::Default => "default<O2>",
            OptimizationLevel::Aggressive => "default<O3>",
        }
    }

    /// Every level, in ascending order, so a caller can enumerate the policy
    /// without knowing how many variants there are.
    pub const ALL: [OptimizationLevel; 4] = [
        OptimizationLevel::None,
        OptimizationLevel::Less,
        OptimizationLevel::Default,
        OptimizationLevel::Aggressive,
    ];
}

/// A JX transform that consumes a PC-SSA fact, and therefore may only run
/// when that fact has been produced and independently checked.
///
/// The list is documentation with teeth: [`enabled_passes`] reads it, so a
/// pass cannot be quietly switched on without appearing here, and
/// [`ProofGatedPass::is_enabled`] is the single place that decides whether
/// one is live *unconditionally in this build*. Every entry is `false` —
/// the AOT-hardening round's freeze, pinned by the artifact policy test. A
/// caller that wants the transforms anyway does not edit this column; it
/// sets [`PipelinePolicy::enable_proof_gated`], which admits the
/// policy-gated stage where each pass runs only on functions whose facts
/// are established and still witness-gates every transform it applies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProofGatedPass {
    /// Name as it would appear in a pass pipeline string.
    pub name: &'static str,
    /// The fact family that licenses it (see `src/ir/facts/`).
    pub requires_fact: &'static str,
    /// Whether this build runs it unconditionally. `false` for every entry:
    /// the freeze the artifact policy test pins. The conditional route is
    /// the policy-gated stage ([`run_proof_gated_stage`]), which does not
    /// consult this column — see [`PipelinePolicy::enable_proof_gated`].
    pub enabled: bool,
    /// Why it is off, or what it buys when it is on.
    pub note: &'static str,
}

impl ProofGatedPass {
    /// Whether this pass runs in this build.
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }
}

/// Every proof-dependent transform this pipeline knows about.
///
/// Ordered by the milestone that would enable each one, so the list reads as
/// a plan rather than an inventory. Nothing here is a stock LLVM pass: each
/// one needs a fact that only the JX fact system can produce, which is
/// exactly why none of them can be turned on by picking a higher `-O` level.
pub const PROOF_GATED_PASSES: &[ProofGatedPass] = &[
    ProofGatedPass {
        name: "jx-guard-specialize",
        requires_fact: "ShapeFact + PrototypeFact + OwnDataProperty",
        enabled: false,
        note: "property fast paths behind an emitted shape guard; needs the C2 guard recipe vocabulary shared with the VM ICs",
    },
    ProofGatedPass {
        name: "jx-bounded-inline",
        requires_fact: "CallTarget + FunctionSummary(effects, capture, exception)",
        enabled: false,
        note: "inlining under a code-size and register-pressure budget; unbounded inlining is not a proof-gated transform and stays LLVM's business",
    },
    ProofGatedPass {
        name: "jx-const-arg-specialize",
        requires_fact: "ValueType + IntRange",
        enabled: false,
        note: "clone a callee per constant argument; the clone must re-verify, so it is gated on the summary of the specialized body",
    },
    ProofGatedPass {
        name: "jx-typed-memory-eliminate",
        requires_fact: "NonNull + ExactType + ExactInteger + InBounds + StableBacking",
        enabled: false,
        note: "Float64Array element access to a raw load/store; the T1 facts are already checked before lowering, so this pass would only move the win earlier",
    },
    ProofGatedPass {
        name: "jx-fp-reassoc",
        requires_fact: "FPReassoc",
        enabled: false,
        note: "the only pass that may relax IEEE-754 evaluation order; off, because C5 requires signed zero and NaN to be exact and no unit asserts FPReassoc",
    },
];

/// The proof-gated passes this build actually runs.
///
/// Empty today, and asserted to be empty by the policy test: a non-empty
/// answer would mean a fact-consuming transform had been switched on without
/// the witness checks that license it.
pub fn enabled_passes() -> Vec<&'static ProofGatedPass> {
    PROOF_GATED_PASSES.iter().filter(|p| p.is_enabled()).collect()
}

/// The resolved pipeline policy for one optimization level.
///
/// This is the whole answer to "which passes run?": the stock `default<O*>`
/// string LLVM is handed, plus the (currently empty) set of JX proof-gated
/// transforms layered on top. A caller that wants to know what it is getting
/// reads this instead of guessing from the level's name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PipelinePolicy {
    pub level: OptimizationLevel,
    /// The exact string handed to `Module::run_passes`.
    pub pass_pipeline: &'static str,
    /// How many proof-gated transforms this build enables (always 0 today).
    pub proof_gated_enabled: usize,
    /// The policy gate for the proof-gated JX stage.
    ///
    /// `false` by default — the stage does not run, no pass sees a function,
    /// and the compiled artifact is exactly what the stock pipeline
    /// produces. `true` admits the stage ([`run_proof_gated_stage`]): each
    /// named pass in [`PROOF_GATED_PASSES`] is then offered to every
    /// function whose established-fact set is non-empty, and every
    /// transform a pass applies is still witness-checked and
    /// verifier-validated inside the pass. The knob never reaches
    /// `Module::run_passes` and never changes what [`LlvmPipeline::run`]
    /// does to a module: it gates the PC-SSA-side stage that runs before
    /// lowering, so admitting it cannot alter an artifact unless the caller
    /// actually runs the stage over rewritten PC-SSA first.
    pub enable_proof_gated: bool,
}

/// The policy for `level`: the proof-gated stage refused.
pub fn policy_for(level: OptimizationLevel) -> PipelinePolicy {
    PipelinePolicy {
        level,
        pass_pipeline: level.pass_pipeline(),
        proof_gated_enabled: enabled_passes().len(),
        enable_proof_gated: false,
    }
}

/// The policy for `level`, with the proof-gated stage explicitly admitted or
/// refused.
///
/// The default ([`policy_for`]) refuses it: a caller must ask for the stage
/// by name, which is what keeps "on" a reviewable decision rather than a
/// drift. Asking does not touch the build-time column
/// ([`PipelinePolicy::proof_gated_enabled`] stays 0 and every
/// [`PROOF_GATED_PASSES`] entry stays `enabled: false`); it only opens the
/// conditional route, where the per-function fact check and the passes' own
/// witness gates still apply.
pub fn policy_for_with_gating(level: OptimizationLevel, enable_proof_gated: bool) -> PipelinePolicy {
    PipelinePolicy {
        enable_proof_gated,
        ..policy_for(level)
    }
}

/// What one proof-gated pass did to one function.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PassCounts {
    /// Transforms applied. Each one was witness-checked and validated by
    /// the `IndependentVerifier` before it entered this count.
    pub applied: usize,
    /// Sites that fell back to the generic path — a missing witness, or an
    /// effect refinement the verifier refused. A fallback is a correct
    /// answer, never a silent drop.
    pub fallback: usize,
    /// Transforms the pass submitted to the `IndependentVerifier`. Every
    /// applied transform is in here; a submission the verifier refused is
    /// in `fallback` instead. A candidate the witness check refused first
    /// is in neither — it never reached the verifier.
    pub verified: usize,
}

/// Per-pass metrics for one proof-gated stage run.
///
/// One entry per pass in [`PROOF_GATED_PASSES`], in the same order, so a
/// report reads as the plan it came from.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PassMetrics {
    /// The pass name, as declared in [`PROOF_GATED_PASSES`].
    pub name: &'static str,
    /// The fact family that licenses it, as declared.
    pub requires_fact: &'static str,
    /// Functions with a non-empty established-fact set offered to this pass.
    pub functions_offered: usize,
    /// Functions skipped before the pass saw them: no established fact.
    pub functions_skipped: usize,
    /// Transforms applied across every offered function.
    pub applied: usize,
    /// Sites that fell back across every offered function.
    pub fallback: usize,
    /// Transforms submitted to the `IndependentVerifier` across every
    /// offered function — the evidence that verification ran, not merely
    /// that a pass was offered.
    pub verified: usize,
}

/// The metrics for one proof-gated stage run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProofGatedMetrics {
    /// The policy gate as the stage found it. `false` means the stage
    /// declined to run: every count below is zero and no pass saw a
    /// function.
    pub enabled: bool,
    /// Per-pass counts, in [`PROOF_GATED_PASSES`] order.
    pub passes: Vec<PassMetrics>,
}

impl ProofGatedMetrics {
    /// Transforms applied across every pass.
    pub fn transforms_applied(&self) -> usize {
        self.passes.iter().map(|p| p.applied).sum()
    }

    /// Sites that fell back across every pass.
    pub fn transforms_fallback(&self) -> usize {
        self.passes.iter().map(|p| p.fallback).sum()
    }

    /// Transforms submitted to the `IndependentVerifier` across every pass.
    pub fn verifications(&self) -> usize {
        self.passes.iter().map(|p| p.verified).sum()
    }

    /// Functions the stage offered to its passes (non-empty fact set).
    pub fn functions_offered(&self) -> usize {
        self.passes.first().map_or(0, |p| p.functions_offered)
    }

    /// Functions the stage skipped for want of any established fact.
    pub fn functions_skipped(&self) -> usize {
        self.passes.first().map_or(0, |p| p.functions_skipped)
    }

    /// One pass's metrics, by declared name.
    pub fn pass(&self, name: &str) -> Option<&PassMetrics> {
        self.passes.iter().find(|p| p.name == name)
    }
}

/// One PC-SSA function offered to the proof-gated stage.
///
/// Implemented by the compile path, which owns the PC-SSA image and the
/// facts established for it. The stage asks two questions and nothing else:
/// does this function have any established fact, and what did one named pass
/// do to it. It never inspects the IR and never invents a fact — which
/// transform is legal is the pass's decision (its witness check), and
/// whether a rewrite preserved the effects is the `IndependentVerifier`'s.
pub trait ProofGatedFunction {
    /// The fact families established for this function.
    ///
    /// Empty is the stage's skip condition: a function with no fact set is
    /// never offered to a pass, because there is nothing for a pass to
    /// stand on and the passes are never asked to fabricate witnesses.
    fn established_facts(&self) -> &[&'static str];

    /// Run one named pass over this function and report what it did.
    ///
    /// Called only when the policy admits the stage and this function's
    /// fact set is non-empty. Implementations dispatch to the real
    /// witness-gated drivers (`opt::t1_pass::run_t1_pass`, …); a pass with
    /// no wired producer applies nothing rather than guessing. The verifier
    /// is threaded by the stage so its certificates stay unique across the
    /// whole run.
    fn run_pass(
        &mut self,
        pass: &ProofGatedPass,
        verifier: &mut IndependentVerifier,
    ) -> PassCounts;
}

/// Run the proof-gated JX stage under `policy`.
///
/// The gate, in order:
///
/// 1. **Policy.** [`PipelinePolicy::enable_proof_gated`] is `false` by
///    default; the stage returns zeroed metrics without touching a
///    function. Nothing here can switch itself on.
/// 2. **Facts.** A function whose established-fact set is empty is skipped
///    before any pass sees it — counted in the metrics, not silently
///    dropped.
/// 3. **Witnesses.** Every transform a pass applies was witness-checked
///    and verifier-validated inside the pass. The stage deliberately adds
///    no second, weaker gate: a fact *name* matching a pass's
///    `requires_fact` string is not a proof, and re-checking names here
///    could only admit transforms the pass itself would refuse.
///
/// Deterministic: functions are visited in slice order and passes in
/// [`PROOF_GATED_PASSES`] order, so the metrics are reproducible.
pub fn run_proof_gated_stage<F: ProofGatedFunction>(
    policy: &PipelinePolicy,
    functions: &mut [F],
) -> ProofGatedMetrics {
    let mut metrics = ProofGatedMetrics {
        enabled: policy.enable_proof_gated,
        passes: PROOF_GATED_PASSES
            .iter()
            .map(|p| PassMetrics {
                name: p.name,
                requires_fact: p.requires_fact,
                ..PassMetrics::default()
            })
            .collect(),
    };
    if !policy.enable_proof_gated {
        return metrics;
    }
    // One verifier per stage run: it is threaded through every pass so its
    // certificates stay unique across the whole run, and no pass can
    // self-validate by supplying its own.
    let mut verifier = IndependentVerifier::new();
    for f in functions.iter_mut() {
        if f.established_facts().is_empty() {
            for m in &mut metrics.passes {
                m.functions_skipped += 1;
            }
            continue;
        }
        for (pass, m) in PROOF_GATED_PASSES.iter().zip(metrics.passes.iter_mut()) {
            let counts = f.run_pass(pass, &mut verifier);
            m.functions_offered += 1;
            m.applied += counts.applied;
            m.fallback += counts.fallback;
            m.verified += counts.verified;
        }
    }
    metrics
}

/// The level the artifact and in-memory paths compile at.
///
/// `Default` (`-O2`) is the deliberate choice, not a default that drifted
/// here: it is the level the artifact path and the in-memory tier share, so
/// an artifact's answer is the compiled tier's answer rather than a second
/// opinion. `Aggressive` is available to a caller that asks for it by name,
/// but nothing in the Metal path asks, because `-O3` buys little on this IR
/// and costs compile time and code size — both of which are admission gates.
pub fn artifact_level() -> OptimizationLevel {
    OptimizationLevel::Default
}

/// Normalize a triple string. `TargetTriple`'s `Display` impl prints
/// `TargetTriple("x86_64-...")` — feeding that back into `TargetTriple::create`
/// yields an invalid triple, so strip the wrapper if present.
pub fn sanitize_triple(s: &str) -> &str {
    let t = s.trim();
    if let Some(inner) = t.strip_prefix("TargetTriple(\"") {
        if let Some(inner) = inner.strip_suffix("\")") {
            return inner;
        }
    }
    t
}

/// An already-folded scalar leaf has no computations to optimize. Its only
/// optional instructions are unused frame allocas emitted by the builder.
fn trivial_return(module: &Module) -> bool {
    if module.get_first_global().is_some() {
        return false;
    }
    let mut functions = module.get_functions();
    let Some(f) = functions.next() else { return false; };
    if functions.next().is_some() || f.count_params() != 0 || f.count_basic_blocks() != 1 {
        return false;
    }
    let Some(block) = f.get_first_basic_block() else { return false; };
    let mut returned = false;
    for i in block.get_instructions() {
        if returned { return false; }
        match i.get_opcode() {
            InstructionOpcode::Alloca if i.get_first_use().is_none() => {},
            InstructionOpcode::Return => {
                if i.get_num_operands() != 1 { return false; }
                let Some(value) = i.get_operand(0).and_then(|op| op.value()) else { return false; };
                let scalar = match value {
                    BasicValueEnum::IntValue(v) => v.get_type().get_bit_width() == 64 && v.is_constant_int(),
                    BasicValueEnum::FloatValue(v) => v.get_type().get_bit_width() == 64 && v.get_constant().is_some(),
                    _ => false,
                };
                if !scalar { return false; }
                returned = true;
            },
            _ => return false,
        }
    }
    returned
}

/// LLVM optimization pipeline configuration.
pub struct LlvmPipeline {
    level: OptimizationLevel,
    target_machine: TargetMachine,
    /// The policy gate, carried so [`LlvmPipeline::policy`] reports it.
    /// `new` builds the default-off pipeline; only
    /// [`LlvmPipeline::new_with_proof_gating`] can admit the stage.
    enable_proof_gated: bool,
}

impl LlvmPipeline {
    /// Create a new optimization pipeline.
    ///
    /// The proof-gated stage is refused (`policy().enable_proof_gated` is
    /// `false`): every existing caller gets exactly the pipeline it got
    /// before the gate existed.
    pub fn new(level: OptimizationLevel, target_triple: &str) -> Result<Self, String> {
        Target::initialize_all(&InitializationConfig::default());
        Target::initialize_native(&InitializationConfig::default()).map_err(|e| e)?;
        let triple = TargetTriple::create(sanitize_triple(target_triple));
        let target = Target::from_triple(&triple).map_err(|e| e.to_string())?;

        let target_machine = target
            .create_target_machine(
                &triple,
                "generic",
                "",
                level.into(),
                RelocMode::Default,
                CodeModel::Default,
            )
            .ok_or("Failed to create target machine")?;

        Ok(LlvmPipeline {
            level,
            target_machine,
            enable_proof_gated: false,
        })
    }

    /// Create a pipeline with the proof-gated stage explicitly admitted or
    /// refused.
    ///
    /// The flag gates only the PC-SSA-side stage
    /// ([`LlvmPipeline::run_proof_gated`]): [`LlvmPipeline::run`] verifies
    /// and optimizes the module exactly as [`LlvmPipeline::new`] builds it,
    /// so asking for the stage never changes the stock pipeline's output
    /// for a given module.
    pub fn new_with_proof_gating(
        level: OptimizationLevel,
        target_triple: &str,
        enable_proof_gated: bool,
    ) -> Result<Self, String> {
        let pipeline = Self::new(level, target_triple)?;
        Ok(LlvmPipeline {
            enable_proof_gated,
            ..pipeline
        })
    }

    /// Run the optimization pipeline on a module.
    ///
    /// The module is verified *first*, at every level: an invalid module is a
    /// compiler bug, and optimizing one only launders the bug into the
    /// artifact. Verification is never weakened by the optimization level —
    /// `-O0` verifies exactly as strictly as `-O3` — and the proof-gated
    /// policy has no say here either: with the stage admitted or refused,
    /// `run` verifies unconditionally before any pass touches the module.
    pub fn run(&self, module: &Module) -> Result<(), String> {
        module.verify().map_err(|e| e.to_string())?;
        // O1 retains standard LLVM attribute inference and cleanup. O2 adds
        // no useful work for a literal scalar leaf; all other modules retain
        // their requested pipeline, including explicit aggressive builds.
        let passes = if self.level == OptimizationLevel::Default && trivial_return(module) {
            "default<O1>"
        } else {
            self.level.pass_pipeline()
        };
        module
            .run_passes(passes, &self.target_machine, PassBuilderOptions::create())
            .map_err(|e| e.to_string())
    }

    /// Run the proof-gated JX stage under this pipeline's policy.
    ///
    /// A separate entry point from [`LlvmPipeline::run`] on purpose: the
    /// stage rewrites PC-SSA *before* lowering, while `run` verifies and
    /// optimizes the LLVM module *after* it. A default pipeline refuses the
    /// stage (its policy is off), so existing callers observe no change;
    /// a pipeline built by [`LlvmPipeline::new_with_proof_gating`] with the
    /// flag set offers each named pass to every function whose facts are
    /// established, and the passes witness-gate every transform themselves.
    pub fn run_proof_gated<F: ProofGatedFunction>(&self, functions: &mut [F]) -> ProofGatedMetrics {
        run_proof_gated_stage(&self.policy(), functions)
    }

    /// The resolved policy this pipeline runs, for reporting and tests.
    ///
    /// Note the one deliberate divergence: a literal scalar leaf at
    /// `Default` is compiled at `default<O1>` because O2 adds no useful work
    /// for it. The *policy* still reports `default<O2>` — the level the
    /// caller asked for — so a report never claims a level the pipeline did
    /// not run, and the divergence is a documented fast path inside `run`,
    /// not a second level. The reported `enable_proof_gated` is the gate
    /// this pipeline was built with, so a report never claims the
    /// proof-gated stage ran when the policy refused it.
    pub fn policy(&self) -> PipelinePolicy {
        PipelinePolicy {
            enable_proof_gated: self.enable_proof_gated,
            ..policy_for(self.level)
        }
    }

    /// Get the target machine.
    pub fn target_machine(&self) -> &TargetMachine {
        &self.target_machine
    }

    /// Get the optimization level.
    pub fn level(&self) -> OptimizationLevel {
        self.level
    }
}

/// Run the JX-specific optimization pipeline on a module.
///
/// The standard `default<O*>` pipeline is used. The proof-dependent
/// transforms (bounded inlining budgets, guard-aware specialization) do not
/// layer onto this function: they run over PC-SSA *before* lowering,
/// admitted by [`PipelinePolicy::enable_proof_gated`] through
/// [`run_proof_gated_stage`], each pass witness-gated and
/// verifier-validated on its own.
pub fn run_jx_pipeline(module: &Module, level: OptimizationLevel) -> Result<(), String> {
    let triple = TargetMachine::get_default_triple();
    let triple_str = triple.as_str().to_str().map_err(|e| e.to_string())?;
    let pipeline = LlvmPipeline::new(level, triple_str)?;
    pipeline.run(module)
}

// Keep the MssaFunction import used: the pipeline is documented to consume
// MSSA-derived modules; the type anchors the API contract for callers.
#[allow(dead_code)]
fn _pipeline_consumes_mssa(_f: &MssaFunction) {}

// ===========================================================================
// The proof-gated AOT emit stage — opt-in, default off
// ===========================================================================
//
// [`run_proof_gated_stage`] above is the gate. This is the wiring that makes
// it reachable from artifact emission, and the reason it has to be a
// registry rather than a parameter.
//
// The emit path (`bin/jx/llvm_entry::emit_artifact`) lowers PC-SSA to
// JX-MSSA and then to LLVM IR *before* it hands a module to
// [`LlvmEmitter::emit`](crate::backend::llvm::LlvmEmitter::emit), so by the
// time the emitter runs there is no PC-SSA left in scope to offer the stage.
// The image therefore travels through a thread-local slot: whoever holds a
// PC-SSA image stages it here, and the emitter — the one point in the path
// this file owns — consumes it, runs the stage, and re-lowers the result.
//
// Three properties are load-bearing:
//
// * **Default off.** [`proof_gated_emit_requested`] reads one environment
//   variable and nothing else. Unset, the emitter never consults the
//   registry and behaves exactly as it always has, byte for byte.
// * **Nothing is invented.** A staged image is projected into the semantic
//   vocabulary the passes consume; an op with no semantic counterpart
//   projects to `PcOp::Other`, so a pass offered it discovers no site and
//   applies nothing. A rewrite the machine view cannot express is *not*
//   installed — the view is left exactly as staged and the generic path is
//   what ships.
// * **What the chain can and cannot change is stated, not implied.** The
//   chain rewrites the *effect map* for T1/T1-mem/T2/T3/T5 and the *image*
//   only for T4 (`opt::pipeline`'s own contract). A machine view carries no
//   effect map, so an effect refinement is recorded in the artifact's
//   proof-gated record and installs nothing; an image rewrite installs when
//   every op of the resulting image has a machine rendering. The record is
//   therefore the honest account of what ran, and the emitted code is
//   unchanged unless a rewrite actually reached the view.
// * **The artifact says what ran.** The stage's account is embedded in the
//   emitted object as a section, so the manifest's hashes cover it and a
//   reader can tell a proof-gated artifact from a stock one.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};

use crate::backend::mssa::{ConstImm, MType, PcssaFunctionView, PcssaInst, PcssaOp};
use crate::ir::pcssa::effects::EffectSummary;
use crate::ir::pcssa::ids::{BlockId, InstId, ValueId};
use crate::ir::pcssa::ops::{PcConst, PcOp};
use crate::ir::pcssa::value::ValueDefinition;
use crate::ir::pcssa::{Cfg, EdgeKind, EdgeOrigin};
use crate::opt::pipeline::{
    run_pipeline, PassResult, PipelineBudgets, PipelineInput, PipelineReport, WitnessTables,
};
use crate::verify::PcssaFunction;

/// Environment variable that opts the current process into the proof-gated
/// AOT emit stage.
///
/// Read here, in the backend, and nowhere else: the opt-in is a build/host
/// policy rather than a guest-visible language feature, so it deliberately
/// has no CLI flag. Unset, empty or `0` means off — and off is the only
/// state any existing caller has ever seen.
pub const PROOF_GATED_EMIT_ENV: &str = "JX_PROOF_GATED_EMIT";

/// Whether the current process asked for the proof-gated emit stage.
///
/// The whole opt-in. A caller that wants the stage sets this variable; a
/// caller that does not gets the stock emitter, and no amount of staging
/// changes that, because a stock emit never reads the registry.
pub fn proof_gated_emit_requested() -> bool {
    match std::env::var(PROOF_GATED_EMIT_ENV) {
        Ok(v) => !v.is_empty() && v != "0",
        Err(_) => false,
    }
}

/// Stable `PcssaOp::Other` tags a staged image uses to name the semantic op
/// an instruction still carries.
///
/// `PcssaOp::Other` is the documented "semantic op the machine IR does not
/// model yet" carrier, and the machine view the artifact path lowers is
/// exactly that: a *lowered* image whose typed-array loads, property reads
/// and calls have already become raw memory ops, GEPs and helper calls. A
/// staged image may therefore still carry the pre-lowering semantic op
/// under one of these tags, and [`project_op`] reads it back.
///
/// The range starts at `0x5058_0001` so it cannot collide with the `tag: 0`
/// the scalar bridge uses for a genuinely unmapped op: a view that says
/// nothing semantic is projected as nothing semantic.
pub mod staged_tag {
    /// `TypedArrayLoad { arr, idx }`.
    pub const TYPED_ARRAY_LOAD: u32 = 0x5058_0001;
    /// `TypedArrayStore { arr, idx, val }`.
    pub const TYPED_ARRAY_STORE: u32 = 0x5058_0002;
    /// `GetProp { obj, key }`.
    pub const GET_PROP: u32 = 0x5058_0003;
    /// `SetProp { obj, key, val }`.
    pub const SET_PROP: u32 = 0x5058_0004;
    /// `LoadElem { arr, idx }`.
    pub const LOAD_ELEM: u32 = 0x5058_0005;
    /// `StoreElem { arr, idx, val }`.
    pub const STORE_ELEM: u32 = 0x5058_0006;
    /// `ArrayLength { arr }`.
    pub const ARRAY_LENGTH: u32 = 0x5058_0007;
    /// `AllocArray { len }`.
    pub const ALLOC_ARRAY: u32 = 0x5058_0008;
    /// `Call { callee, args… }` — operand 0 is the callee, the rest are args.
    pub const CALL: u32 = 0x5058_0009;
    /// `Const { val }` — operand 0 names the value whose definition is
    /// `ValueDefinition::Constant` in the staged view.
    ///
    /// A machine instruction carries no immediate: the payload of a constant
    /// lives in the view's constant pool, keyed by `ConstantId`, and nowhere
    /// else. The tag therefore names the *pool entry* through the value's
    /// definition, and [`project_op`] reads the payload out of the pool —
    /// the one place a staged image can name one, and the only reason this
    /// tag exists at all.
    ///
    /// It is what lets the typed-memory package fire on a staged image: its
    /// established length is re-derived from the image
    /// (`opt::fact_producers::array_const_len` walks an `AllocArray` back to
    /// a `Const`), and a staged view whose allocation length is a pooled
    /// constant projects to nothing provable without this tag.
    pub const CONST: u32 = 0x5058_000A;
}

/// One PC-SSA image staged for the proof-gated emit stage.
///
/// The staged image is the **machine** view the artifact path lowers, plus
/// the witnesses a pass may stand on. The stage projects it into the
/// semantic vocabulary, runs the T1–T5 chain over the projection, and
/// carries whatever the chain installed back into the view.
pub struct StagedFunction {
    view: PcssaFunctionView,
    effects: HashMap<InstId, EffectSummary>,
    witnesses: WitnessTables,
    facts: Vec<&'static str>,
    /// Machine type per instruction id, captured from the view before the
    /// stage so a re-rendered raw memory op keeps the type the view
    /// declared for it.
    inst_ty: BTreeMap<u32, MType>,
    /// The chain's report, installed by the first pass offered.
    report: Option<PipelineReport>,
}

impl StagedFunction {
    /// Stage `view` with the generic (pre-transform) `effects`, the
    /// `witnesses` a pass may stand on, and the fact families established
    /// for it.
    ///
    /// `facts` is the stage's non-empty gate: a function with no established
    /// fact is skipped before any pass sees it, because there is nothing for
    /// a pass to stand on and the passes never fabricate witnesses. The
    /// witnesses themselves travel in `witnesses` — an empty table is an
    /// honest "nothing is proven here", and every pass fails closed on it.
    ///
    /// The tables are **typed and serializable** (C3/F6): each family's
    /// `*_fact_ids` map names every fact a pass may record with the
    /// `FactId` the proof package serializes, which is a *content*
    /// identity — never a process-local registry index — so a staged
    /// image's proofs travel with it and a fact with no id is a fact the
    /// packaging gate refuses rather than one the artifact claims.
    ///
    /// `effects` is the *generic* summary, before any transform: every pass
    /// reads it to decide whether a rewrite is even legal (a raw typed-memory
    /// access must not re-enter), and refines it from there. Leaving an
    /// instruction out is not the same as leaving it pure — the passes fill a
    /// hole conservatively, which refuses the rewrite rather than guessing.
    pub fn new(
        view: PcssaFunctionView,
        effects: HashMap<InstId, EffectSummary>,
        witnesses: WitnessTables,
        facts: Vec<&'static str>,
    ) -> Self {
        let inst_ty = view.insts.iter().map(|(id, inst)| (id.0, inst.ty)).collect();
        StagedFunction {
            view,
            effects,
            witnesses,
            facts,
            inst_ty,
            report: None,
        }
    }

    /// The machine view, as staged or as the stage left it.
    pub fn view(&self) -> &PcssaFunctionView {
        &self.view
    }

    /// The machine view, consumed.
    pub fn into_view(self) -> PcssaFunctionView {
        self.view
    }

    /// The chain's report, when the stage ran.
    pub fn report(&self) -> Option<&PipelineReport> {
        self.report.as_ref()
    }

    /// Carry the chain's resulting image back into the machine view.
    ///
    /// Returns `false` — leaving the view exactly as staged — when any
    /// instruction of the resulting image has no sound machine rendering, or
    /// when the chain changed the block set (the view's edge table is not
    /// part of the chain's output, so it cannot be carried across a CFG
    /// change). A rewrite the machine view cannot express is not installed:
    /// the generic path is what ships, which is always a correct answer.
    pub fn install(&mut self) -> bool {
        let Some(after) = self.report.as_ref().map(|r| r.func_after.clone()) else {
            return false;
        };
        install_image(&after, &mut self.view, &self.inst_ty)
    }
}

/// Project a machine view into the semantic image the passes consume.
fn project(
    view: &PcssaFunctionView,
    effects: &HashMap<InstId, EffectSummary>,
    witnesses: &WitnessTables,
) -> Result<PipelineInput, String> {
    let insts = view
        .insts
        .iter()
        .map(|(id, inst)| (*id, project_op(&inst.op, view)))
        .collect();
    let func = PcssaFunction {
        entry: view.entry,
        blocks: view.blocks.clone(),
        insts,
        terminators: view.terminators.clone(),
        value_defs: view.value_defs.clone(),
        phis: view.phis.clone(),
    };
    Ok(PipelineInput {
        func,
        cfg: cfg_of_view(view)?,
        // The caller's generic summaries. Instructions it did not summarise
        // are filled in conservatively — never optimistically — by the
        // passes that need a complete map.
        effects: effects.clone(),
        witnesses: witnesses.clone(),
    })
}

/// The semantic op a machine op stands for.
///
/// `RawLoad`/`RawStore` are exact: a raw load *is* a raw load at both
/// levels. An `Other`-tagged op is read through [`staged_tag`]. Everything
/// else — `Bin`, `Shift`, `Convert`, `Gep`, `DirectCall`, `HelperCall`,
/// `Guard`, `Trap`, the machine `Alloc` — is a machine-level op with no
/// semantic counterpart, and `PcOp::Other` is the honest answer: a pass
/// offered `Other` discovers no site and applies nothing.
///
/// `view` is read only for the tags whose payload is not in the instruction:
/// a staged constant names a pool entry through its value's definition, and
/// the pool is the only place its immediate lives.
fn project_op(op: &PcssaOp, view: &PcssaFunctionView) -> PcOp {
    match op {
        PcssaOp::RawLoad { addr, offset, .. } => PcOp::Load {
            addr: *addr,
            offset: *offset,
        },
        PcssaOp::RawStore { addr, offset, val, .. } => PcOp::Store {
            addr: *addr,
            offset: *offset,
            val: *val,
        },
        PcssaOp::Other { tag, operands } => project_other(*tag, operands, view),
        _ => PcOp::Other,
    }
}

/// Read a staged `Other` tag back as the semantic op it names.
///
/// A tag outside [`staged_tag`] is `PcOp::Other`: an unmapped op claims no
/// semantics, which is the only safe reading of one.
fn project_other(tag: u32, operands: &[ValueId], view: &PcssaFunctionView) -> PcOp {
    let v = |i: usize| operands.get(i).copied().unwrap_or(ValueId(0));
    match tag {
        staged_tag::TYPED_ARRAY_LOAD => PcOp::TypedArrayLoad {
            arr: v(0),
            idx: v(1),
        },
        staged_tag::TYPED_ARRAY_STORE => PcOp::TypedArrayStore {
            arr: v(0),
            idx: v(1),
            val: v(2),
        },
        staged_tag::GET_PROP => PcOp::GetProp {
            obj: v(0),
            key: v(1),
        },
        staged_tag::SET_PROP => PcOp::SetProp {
            obj: v(0),
            key: v(1),
            val: v(2),
        },
        staged_tag::LOAD_ELEM => PcOp::LoadElem {
            arr: v(0),
            idx: v(1),
        },
        staged_tag::STORE_ELEM => PcOp::StoreElem {
            arr: v(0),
            idx: v(1),
            val: v(2),
        },
        staged_tag::ARRAY_LENGTH => PcOp::ArrayLength { arr: v(0) },
        staged_tag::ALLOC_ARRAY => PcOp::AllocArray { len: v(0) },
        staged_tag::CALL => PcOp::Call {
            callee: v(0),
            args: operands.get(1..).unwrap_or(&[]).to_vec(),
        },
        staged_tag::CONST => project_const(operands, view),
        _ => PcOp::Other,
    }
}

/// The semantic constant a staged [`staged_tag::CONST`] names.
///
/// The tag's operand is a value whose definition is a constant-pool entry;
/// the payload is that entry's `ConstImm`. A tag that names a value the pool
/// does not define — or a payload with no semantic counterpart, a string
/// literal — projects to `PcOp::Other`: an unnamed immediate is not a
/// constant this stage may invent, and a pass offered `Other` applies
/// nothing.
fn project_const(operands: &[ValueId], view: &PcssaFunctionView) -> PcOp {
    let Some(&v) = operands.first() else {
        return PcOp::Other;
    };
    let Some(ValueDefinition::Constant(cid)) = view.value_defs.get(&v) else {
        return PcOp::Other;
    };
    let Some((_, imm)) = view.constants.get(cid) else {
        return PcOp::Other;
    };
    match pc_const_of(imm) {
        Some(val) => PcOp::Const { val },
        None => PcOp::Other,
    }
}

/// The semantic constant a machine immediate stands for.
///
/// `ConstImm::Float` carries IEEE-754 *bits* (the machine pool's storage
/// form), so the projection rebuilds the value rather than reinterpreting
/// the integer: `f64::from_bits` is exact, and a double constant a pass
/// reasons about is the double the stager put in the pool.
fn pc_const_of(imm: &ConstImm) -> Option<PcConst> {
    match imm {
        ConstImm::Int(n) => Some(PcConst::Int(*n)),
        ConstImm::Float(bits) => Some(PcConst::Float(f64::from_bits(*bits))),
        ConstImm::Bool(b) => Some(PcConst::Bool(*b)),
        ConstImm::Null => Some(PcConst::Null),
        ConstImm::Undef => Some(PcConst::Undefined),
    }
}

/// Rebuild the `Cfg` a staged view describes.
///
/// Same construction `lower::bytecode_to_pcssa` uses, and for the same
/// reason: `Cfg::add_edge` maintains only the edge table, while the passes
/// and the dominance computation read the block lists, so the live edges are
/// mirrored in afterwards.
fn cfg_of_view(view: &PcssaFunctionView) -> Result<Cfg, String> {
    let mut cfg = Cfg::new();
    for bid in view.blocks.keys() {
        while cfg.block_count() <= bid.0 {
            cfg.add_block();
        }
    }
    for (bid, insts) in &view.blocks {
        let blk = cfg.block_mut(*bid);
        blk.instructions.clone_from(insts);
        if let Some(t) = view.terminators.get(bid) {
            blk.set_terminator(t.clone());
        }
    }
    for (&e, &(src, tgt)) in &view.edges {
        let got = cfg
            .add_edge(src, tgt, EdgeKind::Normal, EdgeOrigin::BlockExit)
            .map_err(|err| {
                format!("staged view edge {e:?} ({src:?} → {tgt:?}) does not rebuild: {err:?}")
            })?;
        if got != e {
            return Err(format!(
                "staged view edge ids are not dense: expected {e:?}, rebuilt as {got:?}"
            ));
        }
    }
    let live: Vec<(crate::ir::pcssa::EdgeId, BlockId, BlockId)> = cfg
        .live_edges()
        .map(|(e, ed)| (e, ed.source, ed.target))
        .collect();
    for (e, src, tgt) in live {
        cfg.block_mut(src).successors.push(e);
        cfg.block_mut(tgt).predecessors.push(e);
    }
    Ok(cfg)
}

/// Carry the chain's resulting image back into the machine view.
///
/// `false` leaves the view untouched. See [`StagedFunction::install`].
fn install_image(
    after: &PcssaFunction,
    view: &mut PcssaFunctionView,
    inst_ty: &BTreeMap<u32, MType>,
) -> bool {
    // The CFG is not part of the chain's output, so a rewrite that changes
    // the block set cannot be carried back: refuse rather than leave the
    // view's edge table describing blocks that no longer exist.
    if after.blocks.keys().copied().collect::<Vec<_>>()
        != view.blocks.keys().copied().collect::<Vec<_>>()
    {
        return false;
    }
    let mut insts: BTreeMap<InstId, PcssaInst> = BTreeMap::new();
    for (id, op) in &after.insts {
        // A fresh instruction the stage created has no machine type on
        // record, and guessing one would be exactly the kind of invention
        // this stage exists to refuse.
        let Some(&ty) = inst_ty.get(&id.0) else {
            return false;
        };
        let Some(machine) = render_inst(*id, op, ty, view.insts.get(id).map(|i| &i.op)) else {
            return false;
        };
        insts.insert(*id, machine);
    }
    // Every instruction a block claims must exist: a dangling id would lower
    // to an undef value, which is a wrong answer rather than a slow one.
    for ids in after.blocks.values() {
        for id in ids {
            if !insts.contains_key(id) {
                return false;
            }
        }
    }
    view.insts = insts;
    view.blocks = after.blocks.clone();
    view.terminators = after.terminators.clone();
    view.value_defs = after.value_defs.clone();
    view.phis = after.phis.clone();
    true
}

/// The machine rendering of one semantic op, or `None` when there is none.
///
/// `ty` is the machine type the view declared for this instruction, which is
/// also the type of the value it produces — so a raw load rendered from a
/// typed-array load is exactly as wide as the element the view said it
/// loads. Any other op keeps the machine op it was projected from: the chain
/// rewrites the *effect map* for T1/T1-mem/T2/T3/T5 and the *image* only for
/// T4, so an op the chain left alone still has the machine rendering it
/// arrived with. An op the chain introduced with no machine counterpart
/// (`Const`, `AllocArray`, `Call`, the arithmetic and comparison families, …)
/// is a refusal, not a guess.
fn render_inst(
    id: InstId,
    op: &PcOp,
    ty: MType,
    original: Option<&PcssaOp>,
) -> Option<PcssaInst> {
    let machine = match op {
        PcOp::Load { addr, offset } => PcssaOp::RawLoad {
            ty,
            addr: *addr,
            offset: *offset,
        },
        PcOp::Store { addr, offset, val } => PcssaOp::RawStore {
            ty,
            addr: *addr,
            offset: *offset,
            val: *val,
        },
        _ => original.cloned()?,
    };
    Some(PcssaInst { id, op: machine, ty })
}

impl ProofGatedFunction for StagedFunction {
    fn established_facts(&self) -> &[&'static str] {
        &self.facts
    }

    fn run_pass(
        &mut self,
        pass: &ProofGatedPass,
        _verifier: &mut IndependentVerifier,
    ) -> PassCounts {
        // The chain is T1 → T2 → T3 → T4 → T5 over one image, so it runs
        // once per function and every pass offered afterwards reads the same
        // report. `opt::pipeline` re-disposes of each pass against its
        // independent verifier and rolls a refusal back, so the counts below
        // are what survived that, not what a pass claimed.
        if self.report.is_none() {
            let Ok(input) = project(&self.view, &self.effects, &self.witnesses) else {
                // A view that cannot be projected is offered nothing.
                return PassCounts::default();
            };
            self.report = Some(run_pipeline(input, &PipelineBudgets::default()));
        }
        let Some(report) = self.report.as_ref() else {
            return PassCounts::default();
        };
        let (applied, fallback) = stage_account(pass.name, report);
        PassCounts {
            applied,
            fallback,
            // Every counted transform survived its own stage's independent
            // re-verification: `stage_account` counts a stage's rewrites only
            // when the chain admitted that stage, so what is counted here is
            // what survived, not what a pass claimed.
            verified: applied,
        }
    }
}

/// Which chain stage accounts for each declared pass name, and what it did.
///
/// The five declared names and the chain's stages are not one-to-one: the
/// chain folds constant-argument specialization into T3's own report, and no
/// stage implements `jx-fp-reassoc` (C5 requires signed zero and NaN to be
/// exact, and nothing asserts `FPReassoc`). The mapping is written out rather
/// than inferred so a report never claims a transform under a name that did
/// not run it.
///
/// Returns `(applied, fallback)`: the transforms the chain **installed** for
/// this pass, and the sites it routed to the generic path. A stage counts
/// its rewrites only when the chain admitted that stage's report — a stage
/// that was rolled back, skipped or declined installed nothing, so it
/// contributes nothing.
///
/// The counting is per *stage*, not per pass, and that is load-bearing for
/// the typed-memory name: it is served by two stages, and a refusal of T1
/// numeric says nothing about the rewrites T1-mem installed afterwards from
/// the pre-T1 image. Zeroing the pair because one of the two was refused
/// would under-report a chain that shipped sound rewrites — the artifact
/// would describe less than what ran.
fn stage_account(name: &str, r: &PipelineReport) -> (usize, usize) {
    let t1 = || {
        (
            installed(&r.t1, r.t1.report().map_or(0, |t| t.applied.len()))
                + installed(&r.t1_mem, r.t1_mem.report().map_or(0, |t| t.applied.len())),
            r.t1.report().map_or(0, |t| t.helper_calls.len())
                + r.t1_mem.report().map_or(0, |t| t.helper_calls.len()),
        )
    };
    match name {
        "jx-typed-memory-eliminate" => t1(),
        "jx-guard-specialize" => (
            installed(&r.t2, r.t2.report().map_or(0, |t| t.applied.len())),
            r.t2.report().map_or(0, |t| t.rejected.len()),
        ),
        "jx-bounded-inline" => (
            installed(
                &r.t3,
                r.t3.report().map_or(0, |t| t.stats.inlined as usize),
            ),
            r.t3.report().map_or(0, |t| t.stats.helper_falls as usize),
        ),
        "jx-const-arg-specialize" => (
            installed(
                &r.t3,
                r.t3.report().map_or(0, |t| t.stats.const_arg_specialized as usize),
            ),
            0,
        ),
        // `jx-fp-reassoc` has no stage: the only pass that may relax
        // IEEE-754 evaluation order stays off until something asserts the
        // fact that licenses it.
        _ => (0, 0),
    }
}

/// What one chain stage installed: its applied count when the chain admitted
/// the stage's report, and nothing when it did not.
///
/// The stage's own independent re-verification already decided which of its
/// rewrites survived — a pass is adopted or refused as a unit — so the only
/// question left is whether the chain kept that unit.
fn installed<T>(stage: &PassResult<T>, applied: usize) -> usize {
    if stage.verified() {
        applied
    } else {
        0
    }
}

thread_local! {
    /// PC-SSA images staged for the proof-gated AOT emit stage.
    ///
    /// Per-thread and consumed (not read) by the emitter, so no state
    /// outlives one emission and a later compile in the same process cannot
    /// inherit an earlier program's image.
    static STAGED_FUNCTIONS: RefCell<Vec<StagedFunction>> = const { RefCell::new(Vec::new()) };
}

/// Stage one PC-SSA image for the next proof-gated emit.
///
/// Staging is inert unless [`proof_gated_emit_requested`]: a stock emit never
/// reads the registry, so a caller that stages and does not opt in changes
/// nothing.
pub fn stage_proof_gated_function(function: StagedFunction) {
    STAGED_FUNCTIONS.with(|s| s.borrow_mut().push(function));
}

/// Drop every staged image.
pub fn clear_staged_functions() {
    STAGED_FUNCTIONS.with(|s| s.borrow_mut().clear());
}

/// Consume the staged images. Empty when none were published.
pub fn take_staged_functions() -> Vec<StagedFunction> {
    STAGED_FUNCTIONS.with(|s| std::mem::take(&mut *s.borrow_mut()))
}

/// How many images are staged right now.
pub fn staged_function_count() -> usize {
    STAGED_FUNCTIONS.with(|s| s.borrow().len())
}

/// One declared pass's account of a stage run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProofGatedPassAccount {
    pub name: &'static str,
    /// Transforms that survived witness-check and independent
    /// re-verification.
    pub applied: usize,
    /// Sites that fell back to the generic path — a correct answer, never a
    /// silent drop.
    pub fallback: usize,
    /// Transforms submitted to the `IndependentVerifier`.
    pub verified: usize,
}

/// What one proof-gated emit stage did, for the artifact to record.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProofGatedEmitReport {
    /// Whether the stage was admitted.
    pub enabled: bool,
    /// Images offered to the stage.
    pub functions: usize,
    /// Images skipped before any pass saw them: no established fact.
    pub skipped: usize,
    /// Images whose resulting image was carried back into the machine view.
    pub installed: usize,
    /// Images whose resulting image had no sound machine rendering, so the
    /// view was left exactly as staged.
    pub declined_installs: usize,
    /// Per-pass accounts, in [`PROOF_GATED_PASSES`] order.
    pub passes: Vec<ProofGatedPassAccount>,
}

/// The staged images after the stage, plus what the stage did.
pub struct ProofGatedEmitOutcome {
    pub functions: Vec<StagedFunction>,
    pub report: ProofGatedEmitReport,
}

impl ProofGatedEmitReport {
    /// The deterministic text record embedded in the emitted object.
    ///
    /// One `key value` pair per line in a fixed order, so two emits of the
    /// same image produce the same bytes. It is metadata, never code: it
    /// names what the stage did, and the manifest's hashes cover it.
    pub fn record_bytes(&self) -> Vec<u8> {
        let mut s = String::from("jx-proof-gated-emit 1\n");
        s.push_str(&format!("enabled {}\n", u8::from(self.enabled)));
        s.push_str(&format!("functions {}\n", self.functions));
        s.push_str(&format!("skipped {}\n", self.skipped));
        s.push_str(&format!("installed {}\n", self.installed));
        s.push_str(&format!("declined {}\n", self.declined_installs));
        for p in &self.passes {
            s.push_str(&format!(
                "pass {} applied {} fallback {} verified {}\n",
                p.name, p.applied, p.fallback, p.verified
            ));
        }
        // A NUL terminator gives the section a definite end without making
        // the reader depend on the section's size.
        s.push('\0');
        s.into_bytes()
    }
}

/// Run the proof-gated stage over `functions` under an admitted policy.
///
/// The policy is admitted here because the caller already opted in — the
/// environment variable *is* the policy knob on this path. The per-function
/// fact check and every pass's own witness gate still apply, exactly as in
/// [`run_proof_gated_stage`], and the resulting image is carried back into
/// each machine view only when it can be rendered soundly.
pub fn run_proof_gated_emit_stage(mut functions: Vec<StagedFunction>) -> ProofGatedEmitOutcome {
    let policy = policy_for_with_gating(artifact_level(), true);
    let metrics = run_proof_gated_stage(&policy, &mut functions);
    let mut installed = 0usize;
    let mut declined_installs = 0usize;
    for f in functions.iter_mut() {
        if f.report().is_none() {
            continue;
        }
        if f.install() {
            installed += 1;
        } else {
            declined_installs += 1;
        }
    }
    let report = ProofGatedEmitReport {
        enabled: metrics.enabled,
        functions: functions.len(),
        skipped: metrics.passes.first().map_or(0, |p| p.functions_skipped),
        passes: metrics
            .passes
            .iter()
            .map(|m| ProofGatedPassAccount {
                name: m.name,
                applied: m.applied,
                fallback: m.fallback,
                verified: m.verified,
            })
            .collect(),
        installed,
        declined_installs,
    };
    ProofGatedEmitOutcome { functions, report }
}

/// Verify and optimize `module` with a target machine the caller owns.
///
/// The same gate [`LlvmPipeline::run`] applies — verify first, at every
/// level, unconditionally — driven by a machine the caller already has, so a
/// re-lowered artifact is optimized by the *same* machine that
/// code-generates it (PIC, for the tiny linker) rather than by a second one
/// built from a triple string.
pub fn run_with_target_machine(
    module: &Module,
    level: OptimizationLevel,
    target_machine: &TargetMachine,
) -> Result<(), String> {
    module.verify().map_err(|e| e.to_string())?;
    let passes = if level == OptimizationLevel::Default && trivial_return(module) {
        "default<O1>"
    } else {
        level.pass_pipeline()
    };
    module
        .run_passes(passes, target_machine, PassBuilderOptions::create())
        .map_err(|e| e.to_string())
}

/// The ELF section the proof-gated record rides in.
pub const PROOF_GATED_RECORD_SECTION: &str = ".jxproof";

#[cfg(test)]
mod tests {
    use super::*;
    use inkwell::context::Context;

    #[test]
    fn test_pipeline_runs() {
        let context = Context::create();
        let module = context.create_module("test_pipeline");

        // Add a simple function
        let i32_type = context.i32_type();
        let fn_type = i32_type.fn_type(&[i32_type.into()], false);
        let func = module.add_function("test_func", fn_type, None);
        let entry = context.append_basic_block(func, "entry");
        let builder = context.create_builder();
        builder.position_at_end(entry);
        let param = func.get_nth_param(0).unwrap().into_int_value();
        let result = builder.build_int_add(param, i32_type.const_int(1, false), "add").unwrap();
        builder.build_return(Some(&result)).unwrap();

        // Run pipeline
        let result = run_jx_pipeline(&module, OptimizationLevel::Default);
        assert!(result.is_ok());
    }

    #[test]
    fn test_pipeline_levels() {
        let context = Context::create();
        let module = context.create_module("test_levels");

        let i32_type = context.i32_type();
        let fn_type = i32_type.fn_type(&[i32_type.into()], false);
        let func = module.add_function("test_func", fn_type, None);
        let entry = context.append_basic_block(func, "entry");
        let builder = context.create_builder();
        builder.position_at_end(entry);
        let param = func.get_nth_param(0).unwrap().into_int_value();
        let result = builder.build_int_add(param, i32_type.const_int(1, false), "add").unwrap();
        builder.build_return(Some(&result)).unwrap();

        // Test all levels
        for level in [
            OptimizationLevel::None,
            OptimizationLevel::Less,
            OptimizationLevel::Default,
            OptimizationLevel::Aggressive,
        ] {
            let result = run_jx_pipeline(&module, level);
            assert!(result.is_ok(), "Pipeline failed at level {:?}", level);
        }
    }

    #[test]
    fn folded_scalar_leaf_matches_full_o2_object() {
        use inkwell::targets::FileType;
        let ctx = Context::create();
        let triple = TargetMachine::get_default_triple();
        let p = LlvmPipeline::new(OptimizationLevel::Default, triple.as_str().to_str().unwrap()).unwrap();
        let check = |value: inkwell::values::BasicValueEnum| {
            let make = || {
                let m = ctx.create_module("scalar");
                let ty = match value {
                    BasicValueEnum::IntValue(v) => v.get_type().fn_type(&[], false),
                    BasicValueEnum::FloatValue(v) => v.get_type().fn_type(&[], false),
                    _ => unreachable!(),
                };
                let f = m.add_function("scalar", ty, None);
                let b = ctx.create_builder();
                b.position_at_end(ctx.append_basic_block(f, "entry"));
                b.build_alloca(ctx.ptr_type(inkwell::AddressSpace::default()), "frame").unwrap();
                b.build_return(Some(&value)).unwrap();
                m.set_triple(&triple);
                m.set_data_layout(&p.target_machine().get_target_data().get_data_layout());
                m
            };
            let old = make();
            let new = make();
            assert!(trivial_return(&new));
            old.run_passes("default<O2>", p.target_machine(), PassBuilderOptions::create()).unwrap();
            p.run(&new).unwrap();
            let a = p.target_machine().write_to_memory_buffer(&old, FileType::Object).unwrap();
            let b = p.target_machine().write_to_memory_buffer(&new, FileType::Object).unwrap();
            assert_eq!(a.as_slice(), b.as_slice());
        };
        for v in [0, 1, -1, 42, i64::MIN, i64::MAX] {
            check(ctx.i64_type().const_int(v as u64, true).into());
        }
        for v in [0.0, -0.0, 1.5, f64::MIN_POSITIVE, f64::MAX, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            check(ctx.f64_type().const_float(v).into());
        }
    }

    #[test]
    fn scalar_leaf_gate_rejects_parameter_and_used_stack() {
        let ctx = Context::create();
        let m = ctx.create_module("parameter");
        let ty = ctx.i64_type();
        let f = m.add_function("f", ty.fn_type(&[ty.into()], false), None);
        let b = ctx.create_builder();
        b.position_at_end(ctx.append_basic_block(f, "entry"));
        b.build_return(Some(&f.get_nth_param(0).unwrap())).unwrap();
        assert!(!trivial_return(&m));

        let m = ctx.create_module("memory");
        let f = m.add_function("f", ty.fn_type(&[], false), None);
        b.position_at_end(ctx.append_basic_block(f, "entry"));
        let ptr = b.build_alloca(ty, "slot").unwrap();
        b.build_store(ptr, ty.const_int(1, false)).unwrap();
        b.build_return(Some(&ty.const_int(2, false))).unwrap();
        assert!(!trivial_return(&m));
    }

    #[test]
    fn test_pipeline_creation() {
        let target_triple = TargetMachine::get_default_triple();
        let triple_str = target_triple.as_str().to_str().unwrap();
        let pipeline = LlvmPipeline::new(OptimizationLevel::Default, triple_str);
        assert!(pipeline.is_ok(), "pipeline creation failed: {:?}", pipeline.err());
    }

    /// The default policy refuses the proof-gated stage at every level, and
    /// the build-time freeze the artifact policy test pins still holds: no
    /// pass in `PROOF_GATED_PASSES` is unconditionally enabled. Asking for
    /// the stage is a policy decision, not a table edit.
    #[test]
    fn default_policy_refuses_the_proof_gated_stage() {
        for level in OptimizationLevel::ALL {
            let policy = policy_for(level);
            assert!(
                !policy.enable_proof_gated,
                "{level:?}: the proof-gated stage must be opt-in"
            );
            assert_eq!(
                policy.proof_gated_enabled, 0,
                "{level:?}: no proof-gated transform is build-time enabled"
            );
        }
        assert!(enabled_passes().is_empty(), "no pass is unconditionally live");
        for pass in PROOF_GATED_PASSES {
            assert!(
                !pass.is_enabled(),
                "`{}` must stay build-time off; the policy gate is the only route",
                pass.name
            );
        }
        // Asking for the stage opens the conditional route and nothing else.
        let on = policy_for_with_gating(OptimizationLevel::Default, true);
        assert!(on.enable_proof_gated);
        assert_eq!(on.pass_pipeline, "default<O2>");
        assert_eq!(on.level, OptimizationLevel::Default);
        assert_eq!(
            on.proof_gated_enabled, 0,
            "the policy knob must not flip the build-time column"
        );
        assert_eq!(
            policy_for_with_gating(OptimizationLevel::Aggressive, false),
            policy_for(OptimizationLevel::Aggressive),
            "an explicit refusal is the default policy"
        );
    }

    /// A module the LLVM verifier rejects is refused by `run` before any
    /// pass — at every level, with the proof-gated stage admitted or
    /// refused. The policy gate never reaches verification.
    #[test]
    fn verify_is_unconditional_at_every_level_either_way() {
        let ctx = Context::create();
        let triple = TargetMachine::get_default_triple();
        let triple_str = triple.as_str().to_str().unwrap();
        // A basic block with no terminator: the verifier's narrowest catch.
        let broken = || {
            let m = ctx.create_module("unterminated");
            let f = m.add_function("f", ctx.i64_type().fn_type(&[], false), None);
            let b = ctx.create_builder();
            b.position_at_end(ctx.append_basic_block(f, "entry"));
            b.build_alloca(ctx.i64_type(), "slot").unwrap();
            m
        };
        for level in OptimizationLevel::ALL {
            for gating in [false, true] {
                let pipeline =
                    LlvmPipeline::new_with_proof_gating(level, triple_str, gating).unwrap();
                let err = pipeline
                    .run(&broken())
                    .expect_err("an unterminated block must be refused before optimization");
                assert!(
                    !err.is_empty(),
                    "{level:?} (gating {gating}): the verifier must name the defect"
                );
            }
        }
    }

    /// The policy knob does not change the stock pipeline's output: the
    /// default build, an explicit refusal, and an admitted stage all compile
    /// the same module to the same object bytes. Default-off behaviour is
    /// therefore unchanged, and admitting the stage cannot alter an
    /// artifact unless the caller runs the stage over rewritten PC-SSA
    /// first.
    #[test]
    fn the_policy_knob_does_not_change_the_stock_pipeline_output() {
        use inkwell::targets::FileType;
        let ctx = Context::create();
        let triple = TargetMachine::get_default_triple();
        let triple_str = triple.as_str().to_str().unwrap();
        let make = || {
            let m = ctx.create_module("policy_identity");
            let ty = ctx.i64_type();
            let f = m.add_function("f", ty.fn_type(&[ty.into()], false), None);
            let b = ctx.create_builder();
            b.position_at_end(ctx.append_basic_block(f, "entry"));
            let p = f.get_nth_param(0).unwrap().into_int_value();
            let inc = b.build_int_add(p, ty.const_int(3, false), "inc").unwrap();
            let r = b.build_int_mul(inc, p, "mul").unwrap();
            b.build_return(Some(&r)).unwrap();
            m.set_triple(&triple);
            m
        };
        let bytes = |gating: Option<bool>| {
            let pipeline = match gating {
                None => LlvmPipeline::new(OptimizationLevel::Default, triple_str).unwrap(),
                Some(on) => {
                    LlvmPipeline::new_with_proof_gating(OptimizationLevel::Default, triple_str, on)
                        .unwrap()
                }
            };
            let m = make();
            m.set_data_layout(&pipeline.target_machine().get_target_data().get_data_layout());
            pipeline.run(&m).unwrap();
            pipeline
                .target_machine()
                .write_to_memory_buffer(&m, FileType::Object)
                .unwrap()
                .as_slice()
                .to_vec()
        };
        let default = bytes(None);
        assert!(!default.is_empty(), "the emitter must produce object bytes");
        assert_eq!(
            default,
            bytes(Some(false)),
            "an explicit refusal must match the default build byte for byte"
        );
        assert_eq!(
            default,
            bytes(Some(true)),
            "admitting the stage must not change the stock pipeline's output"
        );
    }
}
