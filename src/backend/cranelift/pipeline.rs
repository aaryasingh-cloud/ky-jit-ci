//! ISA construction and optimization level for the Cranelift backend.
//!
//! Cranelift has no separate "target machine" object: the ISA *is* the
//! pipeline. [`CraneliftPipeline`] therefore owns the one thing the LLVM
//! backend's [`crate::backend::llvm::LlvmPipeline`] would own — the
//! optimization level — and hands back a ready [`isa::OwnedTargetIsa`].
//!
//! The level names mirror the LLVM ones so a caller can switch backends
//! without a second vocabulary:
//!
//! | LLVM                    | Cranelift      |
//! |-------------------------|----------------|
//! | `None`                  | `none`         |
//! | `Default`               | `speed`        |
//! | `Aggressive`            | `speed`        |
//!
//! Cranelift exposes no `speed_and_size` analogue of LLVM's `Aggressive` that
//! also inlines across the module, so `Aggressive` maps to `speed` — the
//! fastest setting. Code size is reported separately by the acceptance tests
//! rather than traded away silently.
//!
// ---------------------------------------------------------------------------
//! The proof-gated stage (mirror of `backend::llvm::pipeline`)
//!
//! The LLVM backend landed a policy-gated stage that runs the JX proof-gated
//! passes over PC-SSA *before* lowering. This module carries the same stage
//! for Cranelift, because the second backend must not be a second opinion:
//! the same policy, the same gate order, the same pass vocabulary, and the
//! same proof. Three things are shared rather than re-decided here:
//!
//!   * **The proof.** The stage runs [`crate::opt::pipeline::run_pipeline`] —
//!    the single T1 → T2 → T3 → T4 → T5 runner — so every transform is
//!    witness-checked by the pass that proposes it and independently
//!    re-verified afterwards, with the pass rolled back whole when the
//!    checker refuses (finding F3). Cranelift adds no second, weaker gate.
//!
//!   * **The vocabulary.** [`PROOF_GATED_PASSES`] is the LLVM backend's list,
//!    entry for entry: the same names, the same required fact families, the
//!    same `enabled: false` freeze. A report from either backend therefore
//!    reads as the same plan.
//!
//!   * **The default.** [`PipelinePolicy::enable_proof_gated`] is `false`
//!    unless a caller asks for the stage by name, and the Cranelift IR
//!    verifier stays unconditional at every level — admitting the stage
//!    cannot weaken a check, it can only let proven rewrites through.
//!
//! What differs is only where the stage sits: Cranelift has no separate
//! target machine, so the policy's `pass_pipeline` column is the
//! `opt_level` setting string rather than an LLVM pass list, and the stage's
//! output is the rewritten PC-SSA image the MSSA lowering consumes.

use cranelift_codegen::isa;
use cranelift_codegen::settings;
use cranelift_codegen::settings::Configurable;
use cranelift_native;

use crate::ir::facts::grammar::Fact;
use crate::opt::pipeline::{
    run_pipeline, PipelineBudgets, PipelineInput, PipelineReport,
};
use crate::opt::t1_mem::T1MemRejectReason;
use crate::opt::t1_pass::T1RejectReason;
use crate::opt::t2_property::T2RejectReason;
use crate::opt::t3_calls::T3Transform;
use crate::opt::t3_pass::T3RejectReason;
use crate::opt::t5_loop::T5Decline;

/// Optimization level, named to match the LLVM backend's vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CraneliftOptLevel {
    /// Minimise compile time. Used for the smoke/exec shapes where the
    /// interesting property is that the code runs, not how fast.
    None,
    /// Balanced.
    Default,
    /// Fastest code. Used for the f64-loop shape, which is the one the M3
    /// gate measures.
    Aggressive,
}

impl Default for CraneliftOptLevel {
    fn default() -> Self {
        CraneliftOptLevel::Default
    }
}

impl CraneliftOptLevel {
    /// The `opt_level` setting string.
    pub fn setting(self) -> &'static str {
        match self {
            CraneliftOptLevel::None => "none",
            CraneliftOptLevel::Default | CraneliftOptLevel::Aggressive => "speed",
        }
    }

    /// Whether this level runs the IR verifier during compilation.
    ///
    /// Always on: the verifier is the backend's own structural check and it is
    /// cheap relative to a mis-lowered unit reaching native code.
    pub fn verify(self) -> bool {
        true
    }

    /// Every level, in ascending order, so a caller can enumerate the policy
    /// without knowing how many variants there are.
    ///
    /// The LLVM backend's list has four entries because LLVM has four levels;
    /// Cranelift has three, and the missing rung (`Less`) is the honest
    /// answer rather than a level mapped onto a setting it does not have.
    pub const ALL: [CraneliftOptLevel; 3] = [
        CraneliftOptLevel::None,
        CraneliftOptLevel::Default,
        CraneliftOptLevel::Aggressive,
    ];
}

// ---------------------------------------------------------------------------
// The proof-gated pass vocabulary
// ---------------------------------------------------------------------------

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
///
/// This is the LLVM backend's list, entry for entry (same names, same
/// required fact families, same notes): the two backends must not grow
/// separate vocabularies for the same transforms.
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
/// a plan rather than an inventory. Nothing here is a stock Cranelift pass:
/// each one needs a fact that only the JX fact system can produce, which is
/// exactly why none of them can be turned on by picking a faster
/// `opt_level`.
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
        note: "inlining under a code-size and register-pressure budget; unbounded inlining is not a proof-gated transform and stays the backend's business",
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

// ---------------------------------------------------------------------------
// The policy
// ---------------------------------------------------------------------------

/// The resolved pipeline policy for one optimization level.
///
/// This is the whole answer to "which passes run?": the `opt_level` setting
/// the ISA is built with, plus the (currently empty) set of JX proof-gated
/// transforms layered on top. A caller that wants to know what it is getting
/// reads this instead of guessing from the level's name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PipelinePolicy {
    pub level: CraneliftOptLevel,
    /// The exact `opt_level` setting string the ISA builder is handed
    /// (`none` / `speed`).
    ///
    /// Unlike the LLVM policy's `default<O*>` column this is not a pass
    /// list: Cranelift's own pipeline is fixed per level, and the JX
    /// proof-gated work happens before the ISA ever sees the IR.
    pub pass_pipeline: &'static str,
    /// How many proof-gated transforms this build enables (always 0 today).
    pub proof_gated_enabled: usize,
    /// The policy gate for the proof-gated JX stage.
    ///
    /// `false` by default — the stage does not run, no function is handed to
    /// it, and the compiled artifact is exactly what the stock pipeline
    /// produces. `true` admits the stage ([`run_proof_gated_stage`]): the
    /// T1–T5 chain is then offered to every function whose established-fact
    /// set is non-empty, and every transform it installs was witness-checked
    /// and independently re-verified inside the chain, with the offending
    /// pass rolled back rather than half-installed. The knob never reaches
    /// the ISA and never changes what [`CraneliftPipeline::isa`] builds: it
    /// gates the PC-SSA-side stage that runs before lowering, so admitting
    /// it cannot alter an artifact unless the caller actually lowers the
    /// rewritten image.
    pub enable_proof_gated: bool,
}

/// The policy for `level`: the proof-gated stage refused.
pub fn policy_for(level: CraneliftOptLevel) -> PipelinePolicy {
    PipelinePolicy {
        level,
        pass_pipeline: level.setting(),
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
pub fn policy_for_with_gating(level: CraneliftOptLevel, enable_proof_gated: bool) -> PipelinePolicy {
    PipelinePolicy {
        enable_proof_gated,
        ..policy_for(level)
    }
}

// ---------------------------------------------------------------------------
// The metrics
// ---------------------------------------------------------------------------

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

/// The chain's own account of one stage run, read straight off the
/// [`PipelineReport`] the runner produced.
///
/// The per-pass list is the *declared plan*: five names shared with the LLVM
/// backend. The chain runs five stages, and two of them do work no declared
/// name covers — T4 (escape / scalar replacement) has no entry in the shared
/// vocabulary, and T3's direct-call, devirtualization and intrinsic rules
/// are not what `jx-bounded-inline` / `jx-const-arg-specialize` name. This
/// struct is where that work is reported, so the per-pass numbers stay a
/// faithful reading of the plan and nothing the chain installed is
/// invisible.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ChainMetrics {
    /// Transforms the chain installed across all five stages.
    pub transforms_applied: usize,
    /// Transforms any stage proposed, installed or not.
    pub transforms_proposed: usize,
    /// Sites that fell back to the generic path or a runtime helper.
    pub generic_fallbacks: usize,
    /// Stages whose rewrites the independent re-verification refused, in
    /// run order — one entry per rolled-back stage per function. Non-empty
    /// means the generic path is what ships for that stage.
    pub rolled_back: Vec<&'static str>,
    /// Instructions in the images before and after the chain ran.
    pub instructions_before: u32,
    pub instructions_after: u32,
}

/// The metrics for one proof-gated stage run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProofGatedMetrics {
    /// The policy gate as the stage found it. `false` means the stage
    /// declined to run: every count below is zero and no function was
    /// handed to the chain.
    pub enabled: bool,
    /// Per-pass counts, in [`PROOF_GATED_PASSES`] order.
    pub passes: Vec<PassMetrics>,
    /// The chain's own account, including the stages no declared pass
    /// names.
    pub chain: ChainMetrics,
}

impl ProofGatedMetrics {
    /// Transforms applied across every declared pass.
    ///
    /// The declared plan's total. The chain may have installed more (T4,
    /// and T3's unnamed rules) — see [`ProofGatedMetrics::chain`] and
    /// [`ProofGatedMetrics::chain_transforms_applied`].
    pub fn transforms_applied(&self) -> usize {
        self.passes.iter().map(|p| p.applied).sum()
    }

    /// Everything the chain installed, declared pass or not.
    pub fn chain_transforms_applied(&self) -> usize {
        self.chain.transforms_applied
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

// ---------------------------------------------------------------------------
// The stage
// ---------------------------------------------------------------------------

/// One PC-SSA function offered to the proof-gated stage.
///
/// Implemented by the compile path, which owns the PC-SSA image and the
/// facts established for it. The stage asks one question before it runs
/// anything — does this function have any established fact — and then hands
/// the whole image to the chain. It never inspects the IR and never invents
/// a fact: which transform is legal is the pass's decision (its witness
/// check), and whether a rewrite preserved the effects is the independent
/// re-verification's.
pub trait ProofGatedFunction {
    /// The fact families established for this function.
    ///
    /// Empty is the stage's skip condition: a function with no fact set is
    /// never handed to the chain, because there is nothing for a pass to
    /// stand on and the passes are never asked to fabricate witnesses.
    fn established_facts(&self) -> &[&'static str];

    /// Hand the stage this function's PC-SSA image, effect map and witness
    /// tables.
    ///
    /// Called only when the policy admits the stage and this function's
    /// fact set is non-empty. The image is handed over **by value**: the
    /// `Cfg` is not `Clone` (its `EdgeId`s are a permanent, dense
    /// allocation — cloning one would fork the identity every φ operand and
    /// every proof reference is keyed by), so a caller that needs to run the
    /// stage twice over the same function builds the input twice. The
    /// function is left without an image until
    /// [`ProofGatedFunction::install_report`] puts the chain's result back.
    fn take_pipeline_input(&mut self) -> PipelineInput;

    /// Take the chain's result back: the rewritten image and the refined
    /// effect map are what lowering consumes.
    ///
    /// Always called once per admitted function, after the chain returns —
    /// including when the chain installed nothing, because "the generic
    /// path is what ships" is a result the caller must be able to observe.
    fn install_report(&mut self, report: PipelineReport);
}

/// Run the proof-gated JX stage under `policy`.
///
/// The gate, in order:
///
/// 1. **Policy.** [`PipelinePolicy::enable_proof_gated`] is `false` by
///    default; the stage returns zeroed metrics without touching a
///    function. Nothing here can switch itself on.
/// 2. **Facts.** A function whose established-fact set is empty is skipped
///    before the chain sees it — counted in the metrics, not silently
///    dropped.
/// 3. **Witnesses, then the independent checker.** The chain
///    ([`run_pipeline`]) witness-gates every transform it proposes and
///    independently re-verifies every pass afterwards, rolling the pass
///    back whole when the checker refuses. The stage deliberately adds no
///    second, weaker gate: a fact *name* matching a pass's
///    `requires_fact` string is not a proof, and re-checking names here
///    could only admit transforms the pass itself would refuse.
///
/// The budget is [`PipelineBudgets::default`] — the strict one, with
/// `t5_relaxed_fp: false`. Admitting the stage therefore never relaxes
/// IEEE-754 evaluation order (C5): a loop nest that would need FP
/// reassociation falls back unless a unit actually asserts `FPReassoc`.
///
/// Deterministic: functions are visited in slice order, so the metrics are
/// reproducible.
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
        chain: ChainMetrics::default(),
    };
    if !policy.enable_proof_gated {
        return metrics;
    }
    for f in functions.iter_mut() {
        if f.established_facts().is_empty() {
            for m in &mut metrics.passes {
                m.functions_skipped += 1;
            }
            continue;
        }
        // The chain: T1 → T2 → T3 → T4 → T5 over the function's own image,
        // witness-gated inside every pass and independently re-verified
        // after each one. One call per admitted function, so the five
        // stages see one another's output exactly as the runner orders them.
        let report = run_pipeline(f.take_pipeline_input(), &PipelineBudgets::default());
        for (pass, m) in PROOF_GATED_PASSES.iter().zip(metrics.passes.iter_mut()) {
            m.functions_offered += 1;
            let counts = pass_counts(pass.name, &report);
            m.applied += counts.applied;
            m.fallback += counts.fallback;
            m.verified += counts.verified;
        }
        metrics.chain.transforms_applied += report.transforms_applied();
        metrics.chain.transforms_proposed += report.stats.transforms_proposed as usize;
        metrics.chain.generic_fallbacks += report.stats.generic_fallbacks as usize;
        metrics.chain
            .rolled_back
            .extend(report.rolled_back_passes());
        metrics.chain.instructions_before += report.stats.instructions_before;
        metrics.chain.instructions_after += report.stats.instructions_after;
        f.install_report(report);
    }
    metrics
}

/// What one declared pass did, read off the chain's report.
///
/// The mapping is the whole reason the two backends' reports read the same:
/// each declared name is served by the chain stage that implements it, and
/// the counts are that stage's own numbers rather than a re-derivation. Two
/// rules keep the numbers honest:
///
/// * **`applied` is split by transform kind, never duplicated.** T3's
///   `InlineCall` rewrites are `jx-bounded-inline`'s and its
///   `ConstantArgCall` rewrites are `jx-const-arg-specialize`'s, so the
///   per-pass sum never counts one rewrite twice.
/// * **`fallback` is attributed once, to the pass that discovered the
///   site.** The T3 pass records one rejected list and does not say which
///   rule a declined candidate was offered to, so those sites are reported
///   under `jx-bounded-inline` (the call-target discovery path) and
///   `jx-const-arg-specialize` reports none of them. The true total is
///   [`ProofGatedMetrics::chain`]'s `generic_fallbacks`.
///
/// `verified` counts submissions that reached the `IndependentVerifier`:
/// every applied transform, plus every one the verifier refused (which is
/// then a `fallback`). A candidate the witness check refused first reached
/// neither.
///
/// The chain runs **six** stages — T1, T1-mem, T2, T3, T4, T5 — against five
/// declared pass names, so one name can be served by two stages:
/// `jx-typed-memory-eliminate` sums T1 numeric and the T1-mem package that
/// takes the sites T1 could not prove. The sum is read off both stages'
/// own reports, exactly as the LLVM backend reads them, so the two
/// backends' per-pass accounts agree on the same image. A stage that was
/// rolled back installed nothing, so it contributes zero rather than a
/// count the independent checker threw away.
fn pass_counts(name: &str, report: &PipelineReport) -> PassCounts {
    /// Applied transforms plus the ones the verifier refused, for a pass
    /// whose report carries `applied` and a rejected list with a
    /// `VerifierRejected` reason.
    fn verified_with<R>(applied: usize, rejected: &[R], is_verifier: impl Fn(&R) -> bool) -> usize {
        applied + rejected.iter().filter(|r| is_verifier(r)).count()
    }
    match name {
        // T1: typed-memory elimination, which is two chain stages — T1
        // numeric and the T1-mem package over the sites T1 could not prove.
        // One declared name serves both, so the account is the sum of the
        // two stages' own numbers; a witness refusal in either is a helper
        // call, which *is* the generic path — a correct answer, not a drop.
        "jx-typed-memory-eliminate" => {
            let t1 = report.t1.report.as_ref();
            let t1_mem = report.t1_mem.report.as_ref();
            let applied =
                t1.map_or(0, |r| r.applied.len()) + t1_mem.map_or(0, |r| r.applied.len());
            let fallback = t1.map_or(0, |r| r.helper_calls.len())
                + t1_mem.map_or(0, |r| r.helper_calls.len());
            let verified = t1.map_or(0, |r| {
                verified_with(r.applied.len(), &r.rejected, |x| {
                    matches!(x.reason, T1RejectReason::VerifierRejected(_))
                })
            }) + t1_mem.map_or(0, |r| {
                verified_with(r.applied.len(), &r.rejected, |x| {
                    matches!(x.reason, T1MemRejectReason::VerifierRejected(_))
                })
            });
            // A rolled-back stage submitted nothing that survived, so its
            // rewrites and the verifier submissions behind them are out of
            // the count rather than reported as installed.
            let rolled_back = report.t1.rolled_back() || report.t1_mem.rolled_back();
            PassCounts {
                applied: if rolled_back { 0 } else { applied },
                fallback,
                verified: if rolled_back { 0 } else { verified },
            }
        }
        // T2: property specialization behind an emitted guard.
        "jx-guard-specialize" => match &report.t2.report {
            Some(r) => PassCounts {
                applied: r.applied.len(),
                fallback: r.rejected.len(),
                verified: verified_with(r.applied.len(), &r.rejected, |x| {
                    matches!(x.reason, T2RejectReason::VerifierRejected(_))
                }),
            },
            None => PassCounts::default(),
        },
        // T3: bounded inlining, split out of the calls stage by rule.
        "jx-bounded-inline" => match &report.t3.report {
            Some(r) => {
                let applied = r
                    .applied
                    .iter()
                    .filter(|t| matches!(t, T3Transform::InlineCall { .. }))
                    .count();
                PassCounts {
                    applied,
                    fallback: r.rejected.len(),
                    verified: verified_with(applied, &r.rejected, |x| {
                        matches!(x.reason, T3RejectReason::VerifierRejected(_))
                    }),
                }
            }
            None => PassCounts::default(),
        },
        // T3: constant-argument specialization, the other named rule of the
        // same stage. Its declined sites are counted once, under the pass
        // that discovered them.
        "jx-const-arg-specialize" => match &report.t3.report {
            Some(r) => {
                let applied = r
                    .applied
                    .iter()
                    .filter(|t| matches!(t, T3Transform::ConstantArgCall { .. }))
                    .count();
                PassCounts {
                    applied,
                    fallback: 0,
                    verified: applied,
                }
            }
            None => PassCounts::default(),
        },
        // T5: the one rule that may relax IEEE-754 order. An applied loop
        // transform that reordered a floating-point dependence carries
        // `Fact::FPReassoc` in the facts it declares it relied on, so its
        // presence is the evidence the reordering happened; a nest that
        // would have needed it without the relaxed profile is a decline,
        // which is the generic path.
        "jx-fp-reassoc" => match &report.t5.report {
            Some(r) => {
                let applied = r
                    .applied
                    .iter()
                    .filter(|t| {
                        t.facts()
                            .iter()
                            .any(|f| matches!(f, Fact::FPReassoc(_)))
                    })
                    .count();
                let fallback = r
                    .declined
                    .iter()
                    .filter(|(_, d)| matches!(d, T5Decline::FpReassocWithoutProfile { .. }))
                    .count();
                PassCounts {
                    applied,
                    fallback,
                    verified: applied,
                }
            }
            None => PassCounts::default(),
        },
        _ => PassCounts::default(),
    }
}

/// Builds the ISA a [`crate::backend::cranelift::CraneliftBuilder`] compiles with.
pub struct CraneliftPipeline {
    opt: CraneliftOptLevel,
    /// The policy gate for the proof-gated stage. `false` unless the caller
    /// asks for the stage by name; see [`PipelinePolicy::enable_proof_gated`].
    enable_proof_gated: bool,
}

impl CraneliftPipeline {
    /// A pipeline at `opt`.
    ///
    /// The proof-gated stage is refused (`policy().enable_proof_gated` is
    /// `false`): every existing caller gets exactly the pipeline it got
    /// before the gate existed.
    pub fn new(opt: CraneliftOptLevel) -> Result<Self, String> {
        Ok(Self {
            opt,
            enable_proof_gated: false,
        })
    }

    /// The optimization level this pipeline was built with.
    pub fn opt_level(&self) -> CraneliftOptLevel {
        self.opt
    }

    /// A pipeline at `opt`, with the proof-gated stage explicitly admitted or
    /// refused.
    ///
    /// The flag gates only the PC-SSA-side stage
    /// ([`CraneliftPipeline::run_proof_gated`]). [`CraneliftPipeline::isa`]
    /// builds exactly the ISA [`CraneliftPipeline::new`] builds — the knob
    /// never reaches the ISA settings — so asking for the stage cannot change
    /// what the stock pipeline produces for a given function, and refusing it
    /// (the default) leaves every existing caller byte-identical.
    pub fn new_with_proof_gating(
        opt: CraneliftOptLevel,
        enable_proof_gated: bool,
    ) -> Result<Self, String> {
        Ok(Self {
            opt,
            enable_proof_gated,
        })
    }

    /// Run the proof-gated JX stage under this pipeline's policy.
    ///
    /// A separate entry point from [`CraneliftPipeline::isa`] on purpose: the
    /// stage rewrites PC-SSA *before* the MSSA lowering, while the ISA is
    /// built *after* it. A default pipeline refuses the stage (its policy is
    /// off), so existing callers observe no change; a pipeline built by
    /// [`CraneliftPipeline::new_with_proof_gating`] with the flag set offers
    /// each named pass to every function whose facts are established, and the
    /// passes witness-gate every transform themselves.
    pub fn run_proof_gated<F: ProofGatedFunction>(&self, functions: &mut [F]) -> ProofGatedMetrics {
        run_proof_gated_stage(&self.policy(), functions)
    }

    /// The resolved policy this pipeline runs, for reporting and tests.
    ///
    /// The reported `enable_proof_gated` is the gate this pipeline was built
    /// with, so a report never claims the proof-gated stage ran when the
    /// policy refused it. Unlike the LLVM policy there is no divergence to
    /// document: Cranelift's `opt_level` setting is fixed per level, and the
    /// JX proof-gated work happens entirely before the ISA sees the IR.
    pub fn policy(&self) -> PipelinePolicy {
        PipelinePolicy {
            enable_proof_gated: self.enable_proof_gated,
            ..policy_for(self.opt)
        }
    }

    /// The host ISA, configured for this pipeline's optimization level.
    ///
    /// `cranelift_native::builder()` autodetects the host CPU, which is what
    /// makes Cranelift the low-latency backend: there is no separate
    /// feature-detection step and no generic baseline to opt out of. The
    /// detected feature set is reported by [`Self::isa_features`] so the
    /// artifact can record what it was actually built for.
    pub fn isa(&self) -> Result<isa::OwnedTargetIsa, String> {
        // `cranelift_native::builder()` already performs the host-triple
        // lookup and enables every CPU feature `std::is_x86_feature_detected!`
        // reports, so there is no separate feature-detection step and no
        // generic baseline to opt out of.
        let isa_builder = cranelift_native::builder()
            .map_err(|_| "cranelift: host target is not supported")?;
        // `opt_level` and `enable_verifier` are SHARED settings: an
        // `isa::Builder` carries only the ISA-specific group, so the shared
        // group is built separately and handed to `finish`. The JX ABI is
        // `extern "C"`; `opt_level` is the only knob that changes observable
        // semantics, and it does not (Cranelift has no fast-math flag on
        // `fadd`/`fmul`/`fdiv`).
        let mut shared = settings::builder();
        shared
            .set("opt_level", self.opt.setting())
            .map_err(|e| format!("cranelift: bad opt_level {:?}: {e}", self.opt.setting()))?;
        shared
            .set("enable_verifier", if self.opt.verify() { "true" } else { "false" })
            .map_err(|e| format!("cranelift: bad enable_verifier: {e}"))?;
        isa_builder
            .finish(settings::Flags::new(shared))
            .map_err(|e| format!("cranelift: cannot finish ISA: {e}"))
    }

    /// The ISA's enabled feature names, for the artifact's `TargetFeatures`.
    pub fn isa_features(isa: &dyn isa::TargetIsa) -> Vec<String> {
        isa.isa_flags()
            .iter()
            .filter(|f| f.as_bool().unwrap_or(false))
            .map(|f| f.name.to_string())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels_map_to_settings() {
        assert_eq!(CraneliftOptLevel::None.setting(), "none");
        assert_eq!(CraneliftOptLevel::Default.setting(), "speed");
        assert_eq!(CraneliftOptLevel::Aggressive.setting(), "speed");
    }

    #[test]
    fn verifier_always_on() {
        for lvl in [
            CraneliftOptLevel::None,
            CraneliftOptLevel::Default,
            CraneliftOptLevel::Aggressive,
        ] {
            assert!(lvl.verify());
        }
    }

    #[test]
    fn isa_builds_for_host() {
        let p = CraneliftPipeline::new(CraneliftOptLevel::Aggressive).unwrap();
        let isa = p.isa().expect("host ISA");
        // The host triple must be a real target, and the flags must reflect
        // the level we asked for. `target_lexicon` is not a direct dependency
        // of this crate, so the architecture is checked through its `Display`
        // form rather than by matching the enum.
        assert_eq!(isa.triple().architecture.to_string(), "x86_64");
        assert_eq!(isa.flags().opt_level(), settings::OptLevel::Speed);
    }

    #[test]
    fn features_are_reported() {
        let p = CraneliftPipeline::new(CraneliftOptLevel::Default).unwrap();
        let isa = p.isa().expect("host ISA");
        // Autodetection must produce at least one enabled feature on any
        // x86-64 host; an empty list would mean the ISA was built generic.
        assert!(
            !CraneliftPipeline::isa_features(&*isa).is_empty(),
            "autodetected ISA reported no features"
        );
    }

    // ------------------------------------------------------------------
    // The proof-gated stage's policy
    // ------------------------------------------------------------------

    #[test]
    fn policy_refuses_the_stage_by_default() {
        for lvl in CraneliftOptLevel::ALL {
            let p = policy_for(lvl);
            assert!(
                !p.enable_proof_gated,
                "{lvl:?}: the stage must be refused unless asked for"
            );
            assert_eq!(p.proof_gated_enabled, 0, "{lvl:?}: no pass is live");
            assert_eq!(p.pass_pipeline, lvl.setting(), "{lvl:?}: setting");
        }
    }

    #[test]
    fn asking_for_the_stage_enables_no_pass() {
        // Admitting the stage is not the same as switching a transform on:
        // the build-time column stays 0 and every declared pass stays frozen.
        let p = policy_for_with_gating(CraneliftOptLevel::Aggressive, true);
        assert!(p.enable_proof_gated);
        assert_eq!(p.proof_gated_enabled, 0);
        assert!(enabled_passes().is_empty());
        for pass in PROOF_GATED_PASSES {
            assert!(!pass.is_enabled(), "{} is live", pass.name);
        }
    }

    #[test]
    fn every_declared_pass_names_a_fact_family() {
        // A pass with no required fact would be a stock transform wearing a
        // proof-gated name; a pass with no note would be an unexplained knob.
        for pass in PROOF_GATED_PASSES {
            assert!(!pass.name.is_empty());
            assert!(!pass.requires_fact.is_empty(), "{}", pass.name);
            assert!(!pass.note.is_empty(), "{}", pass.name);
        }
        // Names are unique: the metrics are keyed by them.
        let mut names: Vec<&str> = PROOF_GATED_PASSES.iter().map(|p| p.name).collect();
        names.sort_unstable();
        let before = names.len();
        names.dedup();
        assert_eq!(names.len(), before, "duplicate pass name");
    }

    /// A function the stage must never touch while the policy is off.
    ///
    /// `take_pipeline_input` panics, so the only way this test can pass is if
    /// the stage returns before handing any function to the chain.
    struct Untouchable;

    impl ProofGatedFunction for Untouchable {
        fn established_facts(&self) -> &[&'static str] {
            &["NonNull"]
        }

        fn take_pipeline_input(&mut self) -> PipelineInput {
            unreachable!("the stage touched a function while the policy was off")
        }

        fn install_report(&mut self, _report: PipelineReport) {
            unreachable!("the stage installed a report while the policy was off")
        }
    }

    #[test]
    fn stage_refused_by_policy_never_touches_a_function() {
        let mut funcs = vec![Untouchable, Untouchable];
        let m = run_proof_gated_stage(&policy_for(CraneliftOptLevel::Aggressive), &mut funcs);
        assert!(!m.enabled);
        assert_eq!(m.transforms_applied(), 0);
        assert_eq!(m.verifications(), 0);
        assert_eq!(m.functions_offered(), 0);
        assert_eq!(m.functions_skipped(), 0);
        // Every declared pass is still named, so a refused run reads as the
        // plan it declined to execute.
        assert_eq!(m.passes.len(), PROOF_GATED_PASSES.len());
    }

    #[test]
    fn pipeline_reports_the_gate_it_was_built_with() {
        let off = CraneliftPipeline::new(CraneliftOptLevel::Default).unwrap();
        assert!(!off.policy().enable_proof_gated);
        // The gate never reaches the ISA: the settings are the level's, and
        // the verifier stays on either way.
        let on = CraneliftPipeline::new_with_proof_gating(CraneliftOptLevel::Default, true).unwrap();
        assert!(on.policy().enable_proof_gated);
        assert_eq!(on.opt_level(), off.opt_level());
        assert!(on.opt_level().verify());
        let refused =
            CraneliftPipeline::new_with_proof_gating(CraneliftOptLevel::None, false).unwrap();
        assert!(!refused.policy().enable_proof_gated);
        assert_eq!(refused.policy().pass_pipeline, "none");
    }

    /// The two backends must not grow separate vocabularies for the same
    /// transforms: a report from either one has to read as the same plan.
    #[cfg(feature = "llvm-backend")]
    #[test]
    fn pass_vocabulary_matches_the_llvm_backend() {
        let llvm = crate::backend::llvm::pipeline::PROOF_GATED_PASSES;
        assert_eq!(PROOF_GATED_PASSES.len(), llvm.len());
        for (cl, lv) in PROOF_GATED_PASSES.iter().zip(llvm.iter()) {
            assert_eq!(cl.name, lv.name);
            assert_eq!(cl.requires_fact, lv.requires_fact);
            assert_eq!(cl.enabled, lv.enabled);
        }
    }
}