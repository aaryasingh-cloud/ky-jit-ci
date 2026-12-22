//! The single opt-pipeline runner — BASELINE Phase 7 (FINAL.md §7), findings
//! F3 and F7.
//!
//! One entry point chains the landed packages over semantic PC-SSA in a
//! fixed order:
//!
//! ```text
//!   T1 numeric ──▶ T1-mem ──▶ T2 property ──▶ T3 calls ──▶ T4 escape ──▶ T5 loops
//! ```
//!
//! **T1-mem sits immediately after T1 numeric** because that is where its
//! dependencies are satisfied and its consumer is served:
//!
//! * it needs the *established* length, the `StableBacking` witness and the
//!   `InBounds`/`IntRange` interval of the index — all of which are
//!   re-derived from the CFG and the image by the fact producers
//!   (`opt::fact_producers`, including the φ-IV ranging), so any point in
//!   the chain would do for those; and
//! * it refines the **effect map**, which every later pass reads. T5 in
//!   particular licenses loop reordering and vectorization from the
//!   dependence witnesses it derives, and a typed-array access that still
//!   looks like a throwing, user-code-calling helper is a dependence it
//!   must assume. So T1-mem has to run *before* T5, and running it before
//!   T2/T3/T4 as well lets those passes see the pure raw access too.
//!
//! It runs *after* T1 numeric rather than instead of it because the two
//! overlap on one instruction family and the runner installs **one rewrite
//! per instruction**: T1 numeric's typed-array rules are `Float64Array`-
//! only, and T1-mem is the kind-general package that re-derives the
//! established length, checks the full byte extent and re-checks every
//! witness. T1-mem is therefore handed a view with the instructions T1
//! already rewrote removed, so it claims exactly the typed-memory sites T1
//! could not prove — never the same op twice, and never a second charge
//! against the transform budget for one rewrite.
//!
//! and threads exactly two pieces of state through the chain: the **function
//! image** and the **effect map**. T1/T1-mem/T2/T3/T5 refine the effect map
//! only; T4 additionally rewrites the image (it deletes allocations, field
//! loads and field stores, rebuilds every block's instruction list, and
//! inserts fresh `Const(undefined)` anchors), so the flat instruction maps
//! the other passes consume are re-derived from the image *after* T4 rather
//! than carried across it — a stale `InstId` must never reach a later pass.
//!
//! ## Soundness (finding F3)
//!
//! A pass is a *producer*: it proposes rewrites and self-checks them. This
//! runner never lets a proposal through on the producer's own word. After
//! every pass the runner re-disposes of the pass's whole report against the
//! **independent** verifier for that family — `verify::t1_numeric`,
//! `verify::property_guards`, `verify::t3_calls`, `verify::escape`, and T5's
//! replayable dependence witness — and only then hands the result to the next
//! pass. A refusal **rolls that pass back**: the next pass sees the image as
//! it was before, and the generic path is what ships.
//!
//! The two checks are genuinely different code paths, and the difference is
//! load-bearing. The T1 producer's own fact gate accepts an `InBounds`
//! payload that merely is not self-contradictory (`lo <= hi`); the
//! independent checker additionally requires the proven index interval to
//! sit strictly inside the half-open payload. A forged `InBounds(v, 0, 50)`
//! beside an `IntRange(v, 0, 99)` is exactly the `index >= length` trap F3 is
//! about, and only the replay catches it — see
//! `tests/verify/pipeline.rs::a_forged_bounds_payload_rolls_t1_back`.
//!
//! A rollback never cascades: a later pass is not punished for an earlier
//! pass's refusal, and an earlier pass's rewrites are never silently kept.
//! Every pass also has to account for every site it discovered
//! (`covers_every_site` / `covers_every_nest`) and may only emit an artifact
//! whose witnesses it can actually name (C3/F6: an artifact that references
//! a fact with no `FactId` cannot be serialized, so it is not installed).
//!
//! ## Raw buffer ops (a lowered image is not a semantic one)
//!
//! The passes consume a *semantic* image. A **lowered machine** image — what
//! the Metal bridge and both backends' proof-gated stages hand this runner —
//! is a different thing: its element addresses are `Gep`s, its arithmetic is
//! `Bin`, its buffer base is a machine `Alloc`, and its element accesses are
//! `RawLoad`/`RawStore`. Projected into this vocabulary those become
//! `PcOp::Other` and `PcOp::Load`/`PcOp::Store`, and the projection is
//! **lossy in the one place that matters**: a `RawStore`'s `ty` is the stored
//! element's width while its instruction's declared type is `Void`, so
//! re-rendering one from `PcOp::Store` narrows a double store to nothing.
//! That is a wrong answer, not a slow one — `spectral` answers `-Infinity`
//! and a for-of literal answers `NaN` — so the runner refuses the image
//! rather than transforming it. See [`raw_op_decline`] and
//! [`check_raw_ops_untouched`], and the tests in
//! `tests/verify/pipeline.rs` that pin both limbs.
//!
//! ## Budgets
//!
//! Every pass is admitted against a global transform budget and a global
//! code-size budget; the per-pass knobs are clamped by what remains of the
//! global ones, so no pass can spend currency an earlier pass already used.
//! Past the budget the pass does not run at all
//! ([`PassOutcome::SkippedBudget`]) and the generic path is kept — a defined
//! fallback, never a crash and never a partially-installed rewrite.
//!
//! The transform budget is a **hard cap**, and a pass is adopted or refused
//! as a unit: only T2, T3 and T5 expose a knob the runner can clamp by what
//! is left, so for T1, T1-mem and T4 the check after the pass is the only
//! enforcement there is. A pass whose rewrites do not fit is rolled back
//! with a budget reason rather than charged past the cap — see
//! `tests/verify/pipeline.rs::a_one_transform_budget_admits_only_the_first_pass`.
//!
//! ## Determinism
//!
//! The pass order is fixed and every pass visits its sites in
//! instruction-id order, so the report — and the resulting image — is a pure
//! function of the input. The only non-reproducible field is
//! [`PipelineTimings`], which is measurement metadata and never feeds a
//! decision.
//!
//! One determinism trap is worth naming: a T5 dependence's iteration vectors
//! are `HashMap<u32, i64>`, and a `HashMap`'s `Debug` rendering follows its
//! per-process hash seed. Comparing claimed against re-derived dependences
//! with `{d:?}` would therefore refuse a sound witness at random, so
//! [`canonical_dependence`] sorts each vector's entries before rendering.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::time::Instant;

use crate::ir::facts::grammar::{Fact, FactId, FuncId};
use crate::ir::pcssa::cfg::Cfg;
use crate::ir::pcssa::effects::{EffectSummary, Location, PropertyKey};
use crate::ir::pcssa::facts_producer::ObjectModel;
use crate::ir::pcssa::ids::{BlockId, InstId, ValueId};
use crate::ir::pcssa::ops::{PcOp, PcPropertyOp};
use crate::ir::pcssa::transform::IndependentVerifier;
use crate::ir::pcssa::value::ValueDefinition;
use crate::ir::summary::serialize::FunctionSummary;
use crate::ir::summary::t3::{CallGraph, T3Profile};
use crate::ir::summary::world::WorldState;
use crate::opt::t1_numeric::T1Fact;
use crate::opt::fact_producers::array_const_len;
use crate::opt::t1_mem::{
    build_fact_set as build_t1_mem_fact_set, discover_t1_mem_sites, elem_scale, run_t1_mem_pass,
    T1MemFunction, T1MemKind, T1MemReport, T1MemSite, T1MemTransform,
};
use crate::opt::t1_pass::{
    build_fact_set, discover_t1_sites, run_t1_pass, T1Function, T1PassReport, T1Site,
};
use crate::opt::t2_property::{
    discover_t2_sites, run_t2_pass, T2Function, T2PassReport, T2Site,
};
use crate::opt::t3_calls::{InlineBudget, InlineCost, T3Const, T3Fact};
use crate::opt::t3_pass::{discover_t3_sites, run_t3_pass, T3Function, T3PassReport, T3Site};
use crate::opt::t4_escape::{
    discover_t4_sites, run_t4_pass, T4Function, T4PassReport, T4Site, T4_MAX_PROMOTIONS,
    T4_MAX_ROUNDS,
};
use crate::opt::t5_loop::{
    analyse_fusion, analyse_nest, check_t5_facts, discover_nests, run_t5_pass, Dependence,
    DependenceWitness, LoopNest, T5Config, T5Decline, T5Function, T5LoopKind, T5PassReport,
};
use crate::ir::pcssa::spp_adapter::{
    conservative_vectorize, region_for, AffineRelation, FallbackReason, LoopRegion, RangeProof,
    SppAdapterConfig, SppDisposition, SPPRequest, SPPResult, TransformId as SppTransformId,
    WorldId as SppWorldId, LoopId as SppLoopId,
};
use crate::verify::escape::verify_promotion;
use crate::verify::property_guards::{full_registry, verify_property_ops};
use crate::verify::t1_numeric::{verify_t1_pass, T1VerifyCtx};
use crate::verify::t3_calls::{verify_t3_pass, T3VerifyCtx};
use crate::verify::PcssaFunction;

// ===========================================================================
// The witness tables
// ===========================================================================

/// Everything the passes consume besides the function image and the
/// effect map: the witnesses each family's independent checker replays
/// against, the `FactId` map that makes an artifact serializable, and the
/// per-pass configuration.
///
/// A table the caller leaves empty is an honest "nothing is proven here":
/// every pass fails closed and its sites stay on the generic path. Nothing
/// in this struct is invented by the pipeline — a witness the caller did not
/// supply is a witness no pass may use.
#[derive(Debug, Clone)]
pub struct WitnessTables {
    // -- T1: numeric / typed memory --------------------------------------
    /// Witnesses established for this function (the producer's own
    /// derivations are added by the pass, not by the caller).
    pub t1_supplied: HashSet<T1Fact>,
    /// `T1Fact` → `FactId`, for the C3 proof-package references.
    pub t1_fact_ids: BTreeMap<T1Fact, FactId>,
    /// Declared bitwise ToInt32/ToUint32 sites: inst → its operand. The
    /// general `PcOp` vocabulary has no bitwise variant, so the lowering
    /// declares them; the checker still requires the `ExactInteger` witness
    /// on the declared operand.
    pub t1_bitwise_sites: Vec<(InstId, ValueId)>,

    // -- T2: property -----------------------------------------------------
    /// The shape-registry knowledge (`ObjectModel`) the fact producer and
    /// the T2 admission path both read.
    pub t2_model: ObjectModel,
    /// The caller's static-key resolution.
    pub t2_key_map: BTreeMap<ValueId, PropertyKey>,
    /// `(receiver, key)` → its slot offset.
    pub t2_slot_offsets: HashMap<(ValueId, PropertyKey), usize>,
    /// `Fact` → `FactId`, for the C3 proof-package references.
    pub t2_fact_ids: HashMap<Fact, FactId>,
    /// Base trap id for the deopt continuations the recipes name.
    pub t2_deopt_base: u64,
    /// How many direct-offset recipes one function may carry.
    pub t2_max_recipes: usize,

    // -- T3: calls --------------------------------------------------------
    /// Values proven compile-time constants, with the constant itself.
    pub t3_const_values: HashMap<ValueId, T3Const>,
    /// Witnesses established for this function.
    pub t3_supplied: HashSet<T3Fact>,
    /// `T3Fact` → `FactId`, for the C3 proof-package references.
    pub t3_fact_ids: BTreeMap<T3Fact, FactId>,
    /// Current callee summaries (the effect-contract source).
    pub t3_summaries: BTreeMap<FuncId, FunctionSummary>,
    /// Measured inlining costs; absent entries fall back to the documented
    /// deterministic estimate.
    pub t3_costs: BTreeMap<FuncId, InlineCost>,
    /// Closed-world call graph. Only used to *order* candidates; it never
    /// establishes a call target by itself (F6 / invariant 5).
    pub t3_call_graph: CallGraph,
    /// Execution counts. Selection only — never a proof.
    pub t3_profile: T3Profile,
    /// Snapshot of the world the summaries were built against.
    pub t3_world: WorldState,

    // -- T4: escape / scalar replacement ----------------------------------
    /// `Fact` → `FactId`, for the C3 proof-package references.
    pub t4_fact_ids: HashMap<Fact, FactId>,
    /// Code-size budget, in installed promotions.
    pub t4_max_promotions: usize,
    /// Iteration bound for nested SROA.
    pub t4_max_rounds: usize,

    // -- T5: loops --------------------------------------------------------
    /// Witness facts supplied for this function (alias facts, FP profile).
    pub t5_supplied: HashSet<Fact>,
    /// `Fact` → `FactId`, for the C3 proof-package references.
    pub t5_fact_ids: HashMap<Fact, FactId>,
}

impl Default for WitnessTables {
    fn default() -> Self {
        Self {
            t1_supplied: HashSet::new(),
            t1_fact_ids: BTreeMap::new(),
            t1_bitwise_sites: Vec::new(),
            t2_model: ObjectModel::new(),
            t2_key_map: BTreeMap::new(),
            t2_slot_offsets: HashMap::new(),
            t2_fact_ids: HashMap::new(),
            t2_deopt_base: 0,
            t2_max_recipes: 16,
            t3_const_values: HashMap::new(),
            t3_supplied: HashSet::new(),
            t3_fact_ids: BTreeMap::new(),
            t3_summaries: BTreeMap::new(),
            t3_costs: BTreeMap::new(),
            t3_call_graph: CallGraph::new(),
            t3_profile: T3Profile::new(),
            t3_world: WorldState {
                version: 0,
                world_hash: [0u8; 32],
                mutations: BTreeSet::new(),
            },
            t4_fact_ids: HashMap::new(),
            t4_max_promotions: T4_MAX_PROMOTIONS,
            t4_max_rounds: T4_MAX_ROUNDS,
            t5_supplied: HashSet::new(),
            t5_fact_ids: HashMap::new(),
        }
    }
}

// ===========================================================================
// Budgets
// ===========================================================================

/// The pipeline's admission budget.
///
/// Two global currencies — installed transforms and added code size — are
/// shared by every pass; the per-pass knobs are clamped by what remains
/// of them, so a later pass can never spend what an earlier pass already
/// spent. The BASELINE admission gates measure native code size and
/// compilation time, and an unbounded pipeline is the classic way to blow
/// both.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipelineBudgets {
    /// How many transforms the whole pipeline may install.
    pub max_transforms: usize,
    /// How many instructions of code size the whole pipeline may add.
    pub max_code_size: u64,
    /// T2: how many direct-offset recipes one function may carry.
    pub t2_max_recipes: usize,
    /// T3: the inlining budget.
    pub t3_inline: InlineBudget,
    /// T4: promotions and iteration rounds.
    pub t4_max_promotions: usize,
    pub t4_max_rounds: usize,
    /// T5: how many loop transforms one pass run may emit.
    pub t5_max_transforms: usize,
    /// T5: the relaxed-FP profile, which licenses FP reordering.
    pub t5_relaxed_fp: bool,
}

impl Default for PipelineBudgets {
    fn default() -> Self {
        Self {
            max_transforms: 64,
            max_code_size: 4096,
            t2_max_recipes: 16,
            t3_inline: InlineBudget::default(),
            t4_max_promotions: T4_MAX_PROMOTIONS,
            t4_max_rounds: T4_MAX_ROUNDS,
            t5_max_transforms: 8,
            t5_relaxed_fp: false,
        }
    }
}

impl PipelineBudgets {
    /// Transforms still installable, given what the pipeline has spent.
    fn transforms_left(&self, spent: usize) -> usize {
        self.max_transforms.saturating_sub(spent)
    }

    /// Code size still addable, given what the pipeline has spent.
    fn code_size_left(&self, spent: u64) -> u64 {
        self.max_code_size.saturating_sub(spent)
    }

    /// May another transform be installed at all?
    fn admits_more(&self, spent_transforms: usize, spent_code_size: u64) -> bool {
        self.transforms_left(spent_transforms) > 0 && self.code_size_left(spent_code_size) > 0
    }
}

// ===========================================================================
// The report
// ===========================================================================

/// What the pipeline decided to do with one pass's report.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PassOutcome {
    /// The pass ran and its rewrites survived the independent
    /// re-verification. Its output is what the next pass sees.
    Verified,
    /// The pass ran and proposed rewrites; the independent re-verification
    /// refused them — **or** the runner declined to offer it the image at
    /// all, because the image carries an op the semantic vocabulary cannot
    /// reproduce (see [`raw_op_decline`]). Either way the rewrites were
    /// **not** installed: the next pass sees the pre-pass image, and the
    /// generic path is what ships.
    RolledBack {
        /// Why the independent checker refused, in the checker's own words.
        reason: String,
    },
    /// The pass did not run: the global budget was already spent. Nothing
    /// was proposed and nothing was installed.
    SkippedBudget,
}

/// One pass's report plus the pipeline's disposition of it.
#[derive(Debug, Clone)]
pub struct PassResult<T> {
    /// The pass's report, or `None` when the pass did not run.
    pub report: Option<T>,
    pub outcome: PassOutcome,
}

impl<T> PassResult<T> {
    fn skipped() -> Self {
        Self {
            report: None,
            outcome: PassOutcome::SkippedBudget,
        }
    }

    /// The pass's report, when it ran.
    pub fn report(&self) -> Option<&T> {
        self.report.as_ref()
    }

    /// Did the pass run and survive independent re-verification?
    pub fn verified(&self) -> bool {
        matches!(self.outcome, PassOutcome::Verified)
    }

    /// Did the pass run and get rolled back?
    pub fn rolled_back(&self) -> bool {
        matches!(self.outcome, PassOutcome::RolledBack { .. })
    }

    /// Why the pass was rolled back, if it was.
    pub fn rollback_reason(&self) -> Option<&str> {
        match &self.outcome {
            PassOutcome::RolledBack { reason } => Some(reason),
            _ => None,
        }
    }
}

/// Measured-benefit and measured-cost counters for the whole run. Every
/// number is a deterministic property of the run, so the admission gates can
/// compare it across builds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PipelineStats {
    /// Passes that ran (verified or rolled back).
    pub passes_run: u32,
    /// Passes whose rewrites were installed.
    pub passes_verified: u32,
    /// Passes whose rewrites were rolled back.
    pub passes_rolled_back: u32,
    /// Passes that did not run because the budget was spent.
    pub passes_skipped: u32,
    /// Transforms installed (verified passes only).
    pub transforms_applied: u32,
    /// Transforms any pass proposed, installed or not.
    pub transforms_proposed: u32,
    /// Sites that fell back to the generic path or a runtime helper.
    pub generic_fallbacks: u32,
    /// Instructions in the image before the pipeline ran.
    pub instructions_before: u32,
    /// Instructions in the image after the pipeline ran.
    pub instructions_after: u32,
    /// Code size the pipeline charged against the global budget.
    pub code_size_charged: u64,
    /// SPP stage: loop regions offered to the adapter (gate on only).
    pub spp_regions_considered: u32,
    /// SPP stage: transforms that survived the adapter + independent verifier.
    pub spp_admitted: u32,
    /// SPP stage: regions that fell back to the scalar path, with a reason.
    pub spp_rejected: u32,
}

/// Wall-clock cost per pass, in nanoseconds.
///
/// **Measurement metadata only.** It never feeds an admission decision, and
/// it is the one field of [`PipelineReport`] that is not a pure function of
/// the input.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PipelineTimings {
    pub t1_ns: u128,
    /// T1-mem runs inside T1's window in the chain but is timed on its own:
    /// the admission gates measure compilation time per pass, and a pass
    /// whose cost is hidden inside another's cannot be gated.
    pub t1_mem_ns: u128,
    pub t2_ns: u128,
    pub t3_ns: u128,
    pub t4_ns: u128,
    pub t5_ns: u128,
    /// The SPP/UDDP adapter stage (gate on only). Measurement metadata only.
    pub spp_ns: u128,
    pub total_ns: u128,
}

/// What one pipeline run did.
#[derive(Debug, Clone)]
pub struct PipelineReport {
    pub spp: SppStageReport,
    pub t1: PassResult<T1PassReport>,
    /// The typed-memory package: the sites T1 numeric could not prove.
    pub t1_mem: PassResult<T1MemReport>,
    pub t2: PassResult<T2PassReport>,
    pub t3: PassResult<T3PassReport>,
    pub t4: PassResult<T4PassReport>,
    pub t5: PassResult<T5PassReport>,
    pub stats: PipelineStats,
    pub timings: PipelineTimings,
    /// The function image the pipeline produced. Equal to the input image
    /// whenever nothing was installed.
    pub func_after: PcssaFunction,
    /// The effect map the pipeline produced.
    pub effects_after: HashMap<InstId, EffectSummary>,
}

impl PipelineReport {
    /// How many transforms were installed across all passes.
    pub fn transforms_applied(&self) -> usize {
        self.stats.transforms_applied as usize
    }

    /// The names of the passes that were rolled back, in pass order.
    pub fn rolled_back_passes(&self) -> Vec<&'static str> {
        let mut out = Vec::new();
        for (name, r) in [
            ("T1", &self.t1 as &dyn RolledBack),
            ("T1-mem", &self.t1_mem),
            ("T2", &self.t2),
            ("T3", &self.t3),
            ("T4", &self.t4),
            ("T5", &self.t5),
        ] {
            if r.rolled_back() {
                out.push(name);
            }
        }
        out
    }

    /// `true` when no pass was rolled back: every installed rewrite survived
    /// its independent re-verification.
    pub fn is_clean(&self) -> bool {
        !self.t1.rolled_back()
            && !self.t1_mem.rolled_back()
            && !self.t2.rolled_back()
            && !self.t3.rolled_back()
            && !self.t4.rolled_back()
            && !self.t5.rolled_back()
    }

    /// `true` when the pipeline installed nothing: the generic path is what
    /// ships, which is always a correct answer.
    pub fn kept_generic(&self) -> bool {
        self.stats.transforms_applied == 0
    }
}

/// Local helper so [`PipelineReport::rolled_back_passes`] can walk the
/// heterogeneous `PassResult`s through one array.
trait RolledBack {
    fn rolled_back(&self) -> bool;
}

impl<T> RolledBack for PassResult<T> {
    fn rolled_back(&self) -> bool {
        PassResult::rolled_back(self)
    }
}

// ===========================================================================
// The input
// ===========================================================================

/// One pipeline run's input: the function image, the generic effect map, the
/// CFG's edge structure, and the witness tables.
///
/// The **image** (`func`) is the single source of truth for instructions:
/// the pipeline derives the flat `insts` / `inst_block` / `value_inst` maps
/// the passes consume from it, and re-derives them after T4. The **CFG**
/// contributes the edge structure (and therefore the `EdgeId`s φ operands are
/// keyed by) plus the block terminators; its per-block instruction lists are
/// re-synced from the image on entry and after every pass that may have
/// rewritten them, so a stale CFG can never make a pass scan an instruction
/// that no longer exists.
///
/// The CFG is taken **by value**: it is not `Clone` (its `EdgeId`s are a
/// permanent, dense allocation — cloning one would fork the identity every
/// φ operand and every proof reference is keyed by), and T4's rewrite has to
/// re-sync the block lists in place. Callers that need to run the pipeline
/// twice over the same function build the input twice.
pub struct PipelineInput {
    pub func: PcssaFunction,
    pub cfg: Cfg,
    /// Generic (pre-transform) effects per instruction. Instructions the
    /// caller did not summarise are filled in conservatively — never
    /// optimistically — by the passes that need a complete map.
    pub effects: HashMap<InstId, EffectSummary>,
    pub witnesses: WitnessTables,
}

// ===========================================================================
// Raw buffer ops: what a lowered image carries that the vocabulary cannot
// reproduce
// ===========================================================================

/// A raw memory access at an address this image did not allocate.
///
/// `PcOp::Load` / `PcOp::Store` are the semantic vocabulary's raw memory
/// family, and a pass may reason about one only when its address is an
/// allocation the same image made: that is a field access on an object the
/// vocabulary models, and T4's promotion is exactly the rewrite licensed for
/// it.
///
/// A raw access at **any other address** is a machine buffer access. A
/// lowered image computes an element address with a `Gep` — which projects to
/// `PcOp::Other`, an op no pass models — and reads or writes through it, and
/// a buffer's base is itself a machine `Alloc` or a block parameter
/// threading one. Neither is an address the semantic vocabulary allocated,
/// and the projection cannot carry what the machine op pins: a `RawStore`'s
/// `ty` is the stored element's width while its instruction's declared type
/// is `Void`, so re-rendering one from `PcOp::Store` silently narrows a
/// double store to nothing. That is a wrong answer rather than a slow one,
/// so the chain declines the image instead of touching it.
pub fn is_protected_raw_access(func: &PcssaFunction, op: &PcOp) -> bool {
    let addr = match op {
        PcOp::Load { addr, .. } => *addr,
        PcOp::Store { addr, .. } => *addr,
        _ => return false,
    };
    !allocates(func, addr)
}

/// Whether `v` is the result of an allocation op of `func`.
///
/// A `Param`, a φ, a constant, a load and — in a lowered image — a `Gep` are
/// all "not an allocation here": the vocabulary did not make the object, so
/// it cannot promise anything about its layout.
fn allocates(func: &PcssaFunction, v: ValueId) -> bool {
    let Some(ValueDefinition::Instruction(inst)) = func.value_defs.get(&v) else {
        return false;
    };
    matches!(
        func.insts.get(inst),
        Some(PcOp::Alloc { .. } | PcOp::AllocArray { .. })
    )
}

/// Every instruction of `func` the passes must leave exactly as it is.
///
/// Empty for an image whose raw accesses are all field accesses on
/// allocations it made — the ordinary semantic case, where every pass runs
/// exactly as it always did.
pub fn protected_insts(func: &PcssaFunction) -> BTreeSet<InstId> {
    func.insts
        .iter()
        .filter(|(_, op)| is_protected_raw_access(func, op))
        .map(|(&inst, _)| inst)
        .collect()
}

/// Why no pass may be offered `func`, when there is a reason.
///
/// This is the runner's own admission, structurally the same shape as the
/// budget check one branch below: a pass that is not offered the image
/// proposes nothing and installs nothing, and the generic path is what
/// ships. It is deliberately **not** a per-site fallback — a pass that
/// rewrote the modellable half of an image and left the buffer half alone
/// would still hand the backend an image whose raw accesses it had
/// re-rendered, which is the state this guard exists to prevent.
fn raw_op_decline(func: &PcssaFunction) -> Option<String> {
    let protected = protected_insts(func);
    if protected.is_empty() {
        return None;
    }
    let named: Vec<String> = protected
        .iter()
        .take(4)
        .map(|i| format!("InstId({})", i.0))
        .collect();
    let more = if protected.len() > named.len() {
        ", …"
    } else {
        ""
    };
    Some(format!(
        "the image carries {} raw buffer access(es) at an address no pass \
         models ({}{}), so the pass is not offered it: the semantic \
         vocabulary cannot reproduce a machine buffer access, and the \
         generic path is what ships",
        protected.len(),
        named.join(", "),
        more
    ))
}

/// Refuse a rewrite that changed one of the instructions the passes must
/// leave alone.
///
/// The image-level limb of the raw-op guard, and the second opinion on the
/// pre-pass decline: the decline means a pass is never handed such an image
/// in the first place, and this catches a producer that got one anyway — a
/// hand-tampered report, or a pass that introduced a protected access where
/// there was none. Comparing the ops rather than the instruction *ids* is
/// what makes it a real check: a rewrite that kept every id and changed a
/// buffer access's address is exactly the mis-projection being refused.
pub fn check_raw_ops_untouched(
    before: &PcssaFunction,
    after: &PcssaFunction,
) -> Result<(), String> {
    let protected = protected_insts(before);
    if protected.is_empty() {
        return Ok(());
    }
    for inst in &protected {
        if before.insts.get(inst) != after.insts.get(inst) {
            return Err(format!(
                "the raw buffer access at InstId({}) was rewritten, and the \
                 semantic vocabulary cannot reproduce a machine buffer \
                 access, so the pre-pass image is kept",
                inst.0
            ));
        }
    }
    Ok(())
}

/// Record a pass the runner declined to offer the image at all.
///
/// It counts as **run and refused**: the chain visited the pass's slot and
/// disposed of it, nothing was proposed, so it installs no transform, and
/// the generic path is what ships — the same disposition a rolled-back pass
/// ends in, which is why it reports [`PassOutcome::RolledBack`]. Keeping the
/// `passes_run == verified + rolled_back + skipped` invariant intact is what
/// lets the admission gates read the counters without a special case.
fn declined(stats: &mut PipelineStats, reason: String) -> PassOutcome {
    stats.passes_run += 1;
    stats.passes_rolled_back += 1;
    PassOutcome::RolledBack { reason }
}

/// A pass the runner declined to offer the image at all: no report, nothing
/// installed, the pre-pass image is what the next pass sees.
///
/// `None` when the image is one every pass may run over — the ordinary
/// semantic case, where the chain behaves exactly as it always did.
fn declined_result<T>(stats: &mut PipelineStats, func: &PcssaFunction) -> Option<PassResult<T>> {
    let reason = raw_op_decline(func)?;
    Some(PassResult {
        report: None,
        outcome: declined(stats, reason),
    })
}

// ===========================================================================
// The SPP/UDDP adapter stage (parity-audit gap #2)
// ===========================================================================
//
// `run_spp_adapter` (`ir/pcssa/spp_adapter.rs`) is the PC-SSA SPP trust chain:
// it builds a request from established proofs only, lets SPP propose, and
// disposes of the candidate through the structural contract gate and the
// independent `verify::spp` 6-gate verifier. Until this stage landed it had
// zero production callers — the whole chain was test-only. This is the single
// production seam.
//
// The stage is **env-gated** (`JX_SPP_PIPELINE`, default OFF) and
// **fail-closed**: only a `SppDisposition::Admitted` candidate — one that
// survived both gates — is recorded as a witness-carrying record; every
// `Fallback` keeps the scalar/generic path and is recorded with its reason.
// The gate is resolved per call (never cached), so a test that flips it is
// never frozen by an earlier read, and a stock run with the gate off touches
// nothing: no region is discovered, no adapter runs, no counter moves.

/// The environment variable that opts a process into the SPP pipeline stage.
pub const SPP_PIPELINE_ENV: &str = "JX_SPP_PIPELINE";

/// Whether the current process asked for the SPP stage.
///
/// Resolved per admission rather than cached in a `OnceLock`, exactly like the
/// bridge-pipeline gate: an admission is a whole-program compile, not a hot
/// path, and a cached answer would freeze the first read for the life of the
/// process. `""` and `"0"` are off; any other value is on.
pub fn spp_pipeline_requested() -> bool {
    match std::env::var(SPP_PIPELINE_ENV) {
        Ok(v) => !v.is_empty() && v != "0",
        Err(_) => false,
    }
}

/// The world epoch the SPP stage stamps its DORADD Phase-1 footprints with.
///
/// A footprint is only meaningful against the world it was computed in, and
/// the independent verifier refuses any other stamp as stale. A pipeline run
/// has exactly one world — the same identity the stage already mints its
/// region configs with (`SppWorldId(1)`) — so one constant is the whole
/// story. A second world would need its own epoch and its own table, never a
/// footprint widened to cover both.
const SPP_FOOTPRINT_EPOCH: u64 = 1;

/// One SPP transform that survived both gates: the witness-carrying record the
/// Metal path may lower. Carries the full admitted [`SPPResult`] (plan +
/// witnesses + required facts) so a backend never has to trust a summary.
#[derive(Debug, Clone)]
pub struct SppAdmitted {
    /// The loop header the transform applies to.
    pub header: BlockId,
    /// The transform kind SPP proposed (a known, lowerable one).
    pub transform: SppTransformId,
    /// The vector width of the admitted plan, when it is a vectorization.
    pub width: Option<u32>,
    /// The established proofs the transform relied on (grammar IDs).
    pub required_facts: Vec<FactId>,
    /// The admitted candidate itself — candidate + evidence, never trusted
    /// beyond this point without the backend's own lowering checks.
    pub result: SPPResult,
}

/// One region the SPP stage offered to the adapter that fell back to scalar.
#[derive(Debug, Clone)]
pub struct SppRejection {
    /// The loop header the region described.
    pub header: BlockId,
    /// Why the scalar path was kept, in the adapter/verifier's own words.
    pub reason: String,
}

/// What the SPP stage did over one function.
///
/// A pure record: every field but the wall-clock timing the runner measures is
/// a deterministic function of the image and the established proofs, so two
/// runs over the same program agree.
#[derive(Debug, Clone, Default)]
pub struct SppStageReport {
    /// Independently replayed P3 host-kernel candidates; not JS native permission.
    pub p2p4_checked: Vec<crate::verify::spp_fill_pairs::CheckedFillPairs>,
    pub p2p4_refused: usize,

    /// Did the gate admit the stage at all? `false` means nothing ran.
    pub ran: bool,
    /// How many eligible loop regions were offered to the adapter.
    pub regions_considered: usize,
    /// Transforms that entered the image as witness-carrying records.
    pub admitted: Vec<SppAdmitted>,
    /// Regions that fell back to scalar, each with its reason.
    pub rejected: Vec<SppRejection>,
    /// DORADD Phase-1 footprint entries the stage derived across its regions
    /// — the producer side of the chain, before the verifier re-derived them.
    /// `0` when the stage did not run.
    pub footprint_entries: usize,
    /// How many of those entries the producer proved exactly. The rest are
    /// the unknown footprint, which proves nothing: the verifier's
    /// re-derivation gate refuses a table that claims more than the rules
    /// produce, and the schedule gate refuses a pair either side of which is
    /// unknown.
    pub footprint_known: usize,
}

impl SppStageReport {
    /// The record for a run where the gate was off: nothing ran, nothing
    /// changed. This is the stock-pipeline result.
    fn off() -> Self {
        SppStageReport::default()
    }
}

/// The established proofs the SPP stage may send, keyed by grammar `FactId`.
///
/// Built from the witness table's T5 fact IDs — the same proofs the T5 pass
/// serializes into the C3 proof package. The adapter sends only these; the
/// verifier re-derives each against the IR, so a fact that is not actually
/// true is rejected there rather than trusted here.
fn spp_established_facts(w: &WitnessTables) -> HashMap<FactId, Fact> {
    w.t5_fact_ids
        .iter()
        .map(|(fact, id)| (*id, fact.clone()))
        .collect()
}

/// Convert a verified T5 counted-loop level to the *reachable* IV bounds.
///
/// The T5 bound is exclusive, and strides may be greater than one or negative.
/// Using `bound - 1` for all loops both misstates the domain and can fabricate
/// an unreachable IV. Compute the final visited IV and the exit update with
/// checked i128 arithmetic; only exact JS safe integers enter SPP. This is
/// a discovery hint, not an execution proof: the SPP independent verifier
/// still rechecks the IV and the guards against PC-SSA.
fn spp_axis_from_level(
    lvl: &crate::opt::t5_loop::NestLevel,
) -> Option<(RangeProof, AffineRelation)> {
    const SAFE: i128 = 9_007_199_254_740_991;
    let trips = lvl.trips();
    if lvl.step == 0 || trips == 0 { return None; }
    let initial = i128::from(lvl.init);
    let step = i128::from(lvl.step);
    let last = initial.checked_add(step.checked_mul(i128::from(trips - 1))?)?;
    let exit = last.checked_add(step)?;
    if [initial, last, exit].iter().any(|v| !(-SAFE..=SAFE).contains(v)) {
        return None;
    }
    let last = i64::try_from(last).ok()?;
    let (lo, hi) = if lvl.step > 0 {
        (lvl.init, last)
    } else {
        (last, lvl.init)
    };
    Some((
        RangeProof { lo, hi },
        AffineRelation { var: lvl.iv, stride: lvl.step, base: lvl.init },
    ))
}

/// Extract every axis of a rectangular T5 nest without inventing any
/// iteration facts. Independent verification remains the execution gate.
fn spp_axes_from_nest(
    nest: &LoopNest,
) -> Option<(Vec<(ValueId, RangeProof)>, Vec<AffineRelation>)> {
    const MAX_DIMENSIONS: usize = 4;
    const MAX_CANDIDATE_ITERATIONS: u128 = 1_000_000;
    if nest.levels.is_empty() || nest.levels.len() > MAX_DIMENSIONS {
        return None;
    }
    let mut domain = Vec::with_capacity(nest.levels.len());
    let mut induction_vars = Vec::with_capacity(nest.levels.len());
    let mut seen_ivs = HashSet::new();
    let mut total_iterations = 1u128;
    for level in &nest.levels {
        let trips = level.trips();
        total_iterations = total_iterations.checked_mul(u128::from(trips))?;
        if total_iterations > MAX_CANDIDATE_ITERATIONS || !seen_ivs.insert(level.iv) {
            return None;
        }
        let (range, induction) = spp_axis_from_level(level)?;
        domain.push((induction.var, range));
        induction_vars.push(induction);
    }
    Some((domain, induction_vars))
}

/// The eligible loop regions the SPP stage offers the adapter.
///
/// Regions come from T5's own rectangular counted-nest discovery
/// (`discover_nests`). Positive and negative non-unit strides are supported
/// on each axis, but only when every visited IV and its exit update fit in
/// JavaScript's safe integer range. At most four distinct axes and one
/// million iteration points are offered to the candidate proposer.
/// Unbounded, zero-trip, nonrectangular or unproven loops are not guessed at.
///
/// `domain` and `induction_vars` are candidate analysis inputs, NOT native
/// execution permission. Even a bounded region needs independent source,
/// dependence and backing-store verification before any lowering.
fn spp_loop_regions(
    cfg: &Cfg,
    func: &PcssaFunction,
    effects: &HashMap<InstId, EffectSummary>,
    established: &HashMap<FactId, Fact>,
) -> Vec<LoopRegion> {
    let (insts, inst_block, value_inst) = flat_from_func(func);
    let supplied: HashSet<Fact> = HashSet::new();
    let fact_ids: HashMap<Fact, FactId> = HashMap::new();
    let view = T5Function {
        cfg,
        insts: &insts,
        inst_block: &inst_block,
        value_inst: &value_inst,
        effects,
        supplied: &supplied,
        fact_ids: &fact_ids,
    };
    let mut out = Vec::new();
    for (header, nest) in discover_nests(&view) {
        let Ok(nest) = nest else { continue };
        // This is only a proposal for bounded rectangular domains. The
        // SPP verifier independently checks semantics and can refuse it.
        let Some((domain, induction_vars)) = spp_axes_from_nest(&nest) else {
            continue;
        };
        let blocks: Vec<BlockId> = nest.blocks.iter().copied().collect();
        let region = region_for(func, header, &blocks, domain, induction_vars, established);
        // Only loops that actually touch a typed array are worth a round-trip.
        if region.accesses.is_empty() {
            continue;
        }
        out.push(region);
    }
    out
}

/// Run the SPP/UDDP adapter stage over one function's loop regions.
///
/// The production caller of the adapter round-trip. For each eligible region
/// it builds a request from established proofs only, lets `propose` answer in
/// the request's own subject terms, and disposes of the candidate through the
/// adapter's structural gate and the independent `verify::spp` verifier. Only
/// an admitted candidate is recorded; every fallback keeps the scalar path and
/// is recorded with its reason.
///
/// The round-trip itself is
/// [`crate::ir::pcssa::spp_adapter::run_spp_adapter`] when no footprint table
/// is in play and
/// [`crate::verify::spp::run_spp_adapter_with_footprints`] when one is; the
/// two are the same sequence, and the second exists only because the frozen
/// `spp_adapter` boundary cannot carry a table.
///
/// DORADD Phase 1: before the round-trip, the stage derives the region's
/// footprint table from the post-T1 effect table and the established facts
/// ([`crate::verify::spp::derive_region_footprints`]) and carries it through
/// the verifier. The table is a *claim*: the verifier re-derives it
/// independently and discards the transform if it does not match, so what the
/// table buys is only the schedule gate's ability to discharge a reorder the
/// coarse location rule refuses — never a bypass of any other gate.
///
/// Gate-off is the stock result: nothing runs, nothing is recorded.
pub fn run_spp_stage(
    func: &PcssaFunction,
    established: &HashMap<FactId, Fact>,
    profile: &T3Profile,
    propose: &dyn Fn(&SPPRequest) -> SPPResult,
    regions: &[LoopRegion],
) -> SppStageReport {
    if !spp_pipeline_requested() {
        return SppStageReport::off();
    }
    let mut report = SppStageReport {
        ran: true,
        ..SppStageReport::default()
    };
    for region in regions {
        report.regions_considered += 1;
        // A stable per-region world/loop identity: the header block id, so two
        // runs over the same image mint the same ids (determinism).
        let mut config = SppAdapterConfig::new(SppWorldId(1), SppLoopId(region.header.0));
        // Execution profiles travel as **labeled cost hints only** — never as
        // facts (BASELINE freeze rule: a hint is not a proof). They may steer a
        // proposer's cost model; the independent verifier ignores them, so a
        // hint can never license a transform the established proofs do not.
        for (inst, _) in &region.effects {
            if let Some(&count) = profile.hot_sites.get(inst) {
                config
                    .profile_hints
                    .insert(format!("hot_site_{}", inst.0), count.to_string());
            }
        }
        // DORADD Phase 1: the producer's footprint table for this region,
        // derived from the refined effect table and the admissible fact set —
        // the exact bundle the verifier re-derives it against. A region whose
        // request cannot even be built is refused here, in the adapter's own
        // words, rather than sent.
        let footprints = match crate::verify::spp::derive_region_footprints(
            func,
            region,
            established,
            &config,
            SPP_FOOTPRINT_EPOCH,
        ) {
            Ok(t) => t,
            Err(e) => {
                report.rejected.push(SppRejection {
                    header: region.header,
                    reason: FallbackReason::Build(e).to_string(),
                });
                continue;
            }
        };
        for (_, fp) in footprints.iter() {
            report.footprint_entries += 1;
            if !fp.is_unknown() {
                report.footprint_known += 1;
            }
        }
        if std::env::var("JX_SPP_P2P4_PACKET").is_ok_and(|v|v=="1") {
            match crate::verify::spp::spp_request_for(region,established,&config)
                .map_err(|e|format!("request: {e:?}"))
                .and_then(|req| {
                    let packet=crate::opt::spp_affine_preflight::preflight_packet(
                        func,&req,established,
                    ).map_err(|e|format!("P2: {e:?}"))?;
                    crate::verify::spp_fill_pairs::verify_source(
                        func,&req,&region.blocks,established,&packet,
                    ).map_err(|e|format!("P3: {e:?}"))
                }) {
                Ok(checked)=>report.p2p4_checked.push(checked),
                Err(_)=>report.p2p4_refused+=1,
            }
        }
        let disp = crate::verify::spp::run_spp_adapter_with_footprints(
            func,
            region,
            established,
            &config,
            &footprints,
            SPP_FOOTPRINT_EPOCH,
            propose,
        );
        match disp {
            SppDisposition::Admitted(result) => {
                let width = result.vectorization.as_ref().map(|v| v.width);
                let required_facts = result
                    .required_facts
                    .iter()
                    .map(|f| f.to_grammar())
                    .collect();
                report.admitted.push(SppAdmitted {
                    header: region.header,
                    transform: result.transform,
                    width,
                    required_facts,
                    result,
                });
            }
            SppDisposition::Fallback(reason) => {
                report.rejected.push(SppRejection {
                    header: region.header,
                    reason: reason.to_string(),
                });
            }
        }
    }
    report
}

// ===========================================================================
// The runner
// ===========================================================================

/// Run T1 → T2 → T3 → T4 → T5 over one function, witness-gated,
/// budget-enforced, with per-pass independent re-verification and
/// rollback-on-failure.
///
/// See the module docs for the soundness contract. The returned report owns
/// the resulting image and effect map; the input's function image and effect
/// map are cloned on entry and never mutated (the CFG is consumed — see
/// [`PipelineInput`]).
pub fn run_pipeline(input: PipelineInput, budgets: &PipelineBudgets) -> PipelineReport {
    let started = Instant::now();

    let PipelineInput {
        func: input_func,
        mut cfg,
        effects: input_effects,
        witnesses,
    } = input;

    let mut func = input_func;
    let mut effects = input_effects;
    sync_cfg(&mut cfg, &func);

    let mut stats = PipelineStats::default();
    stats.instructions_before = inst_count(&func) as u32;

    // ---- T1: numeric / typed memory --------------------------------------
    let t1_started = Instant::now();
    let t1 = {
        let w = &witnesses;
        if let Some(refused) = declined_result(&mut stats, &func) {
            refused
        } else if !budgets.admits_more(stats.transforms_applied as usize, stats.code_size_charged) {
            skipped(&mut stats);
            PassResult::skipped()
        } else {
            let (insts, inst_block, value_inst) = flat_from_func(&func);
            let view = T1Function {
                cfg: &cfg,
                insts: &insts,
                inst_block: &inst_block,
                value_inst: &value_inst,
                effects: &effects,
                supplied: &w.t1_supplied,
                fact_ids: &w.t1_fact_ids,
                bitwise_sites: &w.t1_bitwise_sites,
            };
            let facts = build_fact_set(&view);
            let bitwise: BTreeMap<InstId, ValueId> =
                w.t1_bitwise_sites.iter().copied().collect();
            let sites = discover_t1_sites(&view);
            let mut verifier = IndependentVerifier::new();
            let report = run_t1_pass(&view, &mut verifier);
            let outcome = match reverify_t1(&report, &func, &facts, &effects, &bitwise, &sites) {
                Ok(()) => {
                    // The budget is a cap, not a hint: a pass that cannot fit
                    // is not installed at all.
                    if let Some(o) = over_budget(&mut stats, budgets, report.applied.len(), "T1") {
                        o
                    } else {
                        effects = report.effects_after.clone();
                        charge(&mut stats, report.applied.len(), report.helper_calls.len());
                        PassOutcome::Verified
                    }
                }
                Err(reason) => {
                    rolled_back(&mut stats, report.applied.len());
                    PassOutcome::RolledBack { reason }
                }
            };
            PassResult {
                report: Some(report),
                outcome,
            }
        }
    };
    let t1_ns = t1_started.elapsed().as_nanos();

    // ---- T1-mem: typed memory ---------------------------------------------
    // The focused typed-memory package, run immediately after T1 numeric
    // (see the module docs for the dependency argument). It is handed a view
    // with the instructions T1 already rewrote *removed*, so one instruction
    // is never rewritten twice and the transform budget is never charged
    // twice for one rewrite. A T1 that was rolled back or skipped installed
    // nothing, so nothing is removed in that case — its sites are still
    // unclaimed and T1-mem is free to prove them.
    let t1_mem_started = Instant::now();
    let t1_mem = {
        let w = &witnesses;
        if let Some(refused) = declined_result(&mut stats, &func) {
            refused
        } else if !budgets.admits_more(stats.transforms_applied as usize, stats.code_size_charged) {
            skipped(&mut stats);
            PassResult::skipped()
        } else {
            let (insts, inst_block, value_inst) = flat_from_func(&func);
            // Only what T1 *installed* is excluded. A T1 that was rolled
            // back — by its independent checker or by the budget — installed
            // nothing, so its sites are still unclaimed and T1-mem is free
            // to prove them; excluding them would silently drop rewrites
            // the pipeline never shipped.
            let claimed: HashSet<InstId> = match &t1.outcome {
                PassOutcome::Verified => t1
                    .report
                    .as_ref()
                    .map_or_else(HashSet::new, |r| r.applied.iter().map(|t| t.inst()).collect()),
                _ => HashSet::new(),
            };
            let mem_insts: HashMap<InstId, PcOp> = insts
                .iter()
                .filter(|(inst, _)| !claimed.contains(inst))
                .map(|(inst, op)| (*inst, op.clone()))
                .collect();
            let view = T1MemFunction {
                cfg: &cfg,
                insts: &mem_insts,
                inst_block: &inst_block,
                value_inst: &value_inst,
                effects: &effects,
                supplied: &w.t1_supplied,
                fact_ids: &w.t1_fact_ids,
            };
            let facts = build_t1_mem_fact_set(&view);
            let sites = discover_t1_mem_sites(&view);
            let mut verifier = IndependentVerifier::new();
            let report = run_t1_mem_pass(&view, &mut verifier);
            let outcome = match reverify_t1_mem(&report, &view, &facts, &effects, &sites) {
                Ok(()) => {
                    // No per-pass knob, exactly as for T1: the budget is a
                    // cap, not a hint, so a pass that cannot fit is not
                    // installed at all.
                    if let Some(o) = over_budget(&mut stats, budgets, report.applied.len(), "T1-mem")
                    {
                        o
                    } else {
                        effects = report.effects_after.clone();
                        charge(&mut stats, report.applied.len(), report.helper_calls.len());
                        PassOutcome::Verified
                    }
                }
                Err(reason) => {
                    rolled_back(&mut stats, report.applied.len());
                    PassOutcome::RolledBack { reason }
                }
            };
            PassResult {
                report: Some(report),
                outcome,
            }
        }
    };
    let t1_mem_ns = t1_mem_started.elapsed().as_nanos();

    // ---- T2: property ----------------------------------------------------
    let t2_started = Instant::now();
    let t2 = {
        let w = &witnesses;
        if let Some(refused) = declined_result(&mut stats, &func) {
            refused
        } else {
            let left = budgets.transforms_left(stats.transforms_applied as usize);
            if left == 0 || budgets.code_size_left(stats.code_size_charged) == 0 {
                skipped(&mut stats);
                PassResult::skipped()
            } else {
                let (insts, inst_block, value_inst) = flat_from_func(&func);
                let max_recipes = budgets.t2_max_recipes.min(w.t2_max_recipes).min(left);
                let view = T2Function {
                    cfg: &cfg,
                    insts: &insts,
                    inst_block: &inst_block,
                    value_inst: &value_inst,
                    effects: &effects,
                    model: &w.t2_model,
                    key_map: &w.t2_key_map,
                    slot_offsets: &w.t2_slot_offsets,
                    fact_ids: &w.t2_fact_ids,
                    deopt_base: w.t2_deopt_base,
                    max_recipes,
                };
                let sites = discover_t2_sites(&view);
                let mut verifier = IndependentVerifier::new();
                let report = run_t2_pass(&view, &mut verifier);
                let outcome = match reverify_t2(&report, &sites) {
                    Ok(()) => {
                        if let Some(o) =
                            over_budget(&mut stats, budgets, report.applied.len(), "T2")
                        {
                            o
                        } else {
                            effects = report.effects_after.clone();
                            charge(
                                &mut stats,
                                report.applied.len(),
                                report.stats.generic as usize,
                            );
                            PassOutcome::Verified
                        }
                    }
                    Err(reason) => {
                        rolled_back(&mut stats, report.applied.len());
                        PassOutcome::RolledBack { reason }
                    }
                };
                PassResult {
                    report: Some(report),
                    outcome,
                }
            }
        }
    };
    let t2_ns = t2_started.elapsed().as_nanos();

    // ---- T3: calls -------------------------------------------------------
    let t3_started = Instant::now();
    let t3 = {
        let w = &witnesses;
        if let Some(refused) = declined_result(&mut stats, &func) {
            refused
        } else if !budgets.admits_more(stats.transforms_applied as usize, stats.code_size_charged) {
            skipped(&mut stats);
            PassResult::skipped()
        } else {
            let (insts, inst_block, value_inst) = flat_from_func(&func);
            // The inlining budget is clamped by the global code-size budget
            // so T3 cannot spend currency an earlier pass already used.
            let mut inline = budgets.t3_inline;
            let room = budgets.code_size_left(stats.code_size_charged);
            inline.max_code_size = inline.max_code_size.min(u32::try_from(room).unwrap_or(u32::MAX));
            let view = T3Function {
                cfg: &cfg,
                insts: &insts,
                inst_block: &inst_block,
                value_inst: &value_inst,
                effects: &effects,
                const_values: &w.t3_const_values,
                supplied: &w.t3_supplied,
                fact_ids: &w.t3_fact_ids,
                summaries: &w.t3_summaries,
                costs: &w.t3_costs,
                call_graph: &w.t3_call_graph,
                profile: &w.t3_profile,
                budget: inline,
                world: &w.t3_world,
            };
            let sites = discover_t3_sites(&view);
            let mut verifier = IndependentVerifier::new();
            let report = run_t3_pass(&view, &mut verifier);
            let outcome = match reverify_t3(&report, &view, &func, &effects, &sites) {
                Ok(()) => {
                    if let Some(o) = over_budget(&mut stats, budgets, report.applied.len(), "T3") {
                        o
                    } else {
                        effects = report.effects_after.clone();
                        stats.code_size_charged += u64::from(report.budget_used.code_size);
                        charge(&mut stats, report.applied.len(), report.helper_calls.len());
                        PassOutcome::Verified
                    }
                }
                Err(reason) => {
                    rolled_back(&mut stats, report.applied.len());
                    PassOutcome::RolledBack { reason }
                }
            };
            PassResult {
                report: Some(report),
                outcome,
            }
        }
    };
    let t3_ns = t3_started.elapsed().as_nanos();

    // ---- T4: escape / scalar replacement ---------------------------------
    // The one pass that rewrites the image. Its output is adopted only after
    // the independent escape re-derivation accepts the *composite* rewrite,
    // and the flat maps plus the CFG are re-derived from the new image
    // before T5 runs.
    let t4_started = Instant::now();
    let t4 = {
        let w = &witnesses;
        if let Some(refused) = declined_result(&mut stats, &func) {
            refused
        } else {
            let left = budgets.transforms_left(stats.transforms_applied as usize);
            if left == 0 || budgets.code_size_left(stats.code_size_charged) == 0 {
                skipped(&mut stats);
                PassResult::skipped()
            } else {
                let max_promotions = budgets.t4_max_promotions.min(w.t4_max_promotions).min(left);
                let view = T4Function {
                    func: &func,
                    effects: &effects,
                    fact_ids: &w.t4_fact_ids,
                    max_promotions,
                    max_rounds: budgets.t4_max_rounds.min(w.t4_max_rounds),
                };
                let sites = discover_t4_sites(&func);
                let mut verifier = IndependentVerifier::new();
                let report = run_t4_pass(&view, &mut verifier);
                let outcome = match reverify_t4(&report, &func, &sites) {
                    Ok(()) => {
                        if let Some(o) =
                            over_budget(&mut stats, budgets, report.applied.len(), "T4")
                        {
                            o
                        } else {
                            func = report.func_after.clone();
                            effects = report.effects_after.clone();
                            sync_cfg(&mut cfg, &func);
                            charge(
                                &mut stats,
                                report.applied.len(),
                                report.stats.kept as usize,
                            );
                            PassOutcome::Verified
                        }
                    }
                    Err(reason) => {
                        rolled_back(&mut stats, report.applied.len());
                        PassOutcome::RolledBack { reason }
                    }
                };
                PassResult {
                    report: Some(report),
                    outcome,
                }
            }
        }
    };
    let t4_ns = t4_started.elapsed().as_nanos();

    // ---- T5: loops -------------------------------------------------------
    let t5_started = Instant::now();
    let t5 = {
        let w = &witnesses;
        if let Some(refused) = declined_result(&mut stats, &func) {
            refused
        } else {
            let left = budgets.transforms_left(stats.transforms_applied as usize);
            if left == 0 || budgets.code_size_left(stats.code_size_charged) == 0 {
                skipped(&mut stats);
                PassResult::skipped()
            } else {
                let (insts, inst_block, value_inst) = flat_from_func(&func);
                let view = T5Function {
                    cfg: &cfg,
                    insts: &insts,
                    inst_block: &inst_block,
                    value_inst: &value_inst,
                    effects: &effects,
                    supplied: &w.t5_supplied,
                    fact_ids: &w.t5_fact_ids,
                };
                let nests = discover_nests(&view);
                let cfg5 = T5Config {
                    max_transforms: budgets.t5_max_transforms.min(left),
                    relaxed_fp: budgets.t5_relaxed_fp,
                };
                let mut verifier = IndependentVerifier::new();
                let report = run_t5_pass(&view, &cfg5, &mut verifier);
                let outcome = match reverify_t5(&report, &view, &nests) {
                    Ok(()) => {
                        if let Some(o) =
                            over_budget(&mut stats, budgets, report.applied.len(), "T5")
                        {
                            o
                        } else {
                            effects = report.effects_after.clone();
                            charge(&mut stats, report.applied.len(), report.declined.len());
                            PassOutcome::Verified
                        }
                    }
                    Err(reason) => {
                        rolled_back(&mut stats, report.applied.len());
                        PassOutcome::RolledBack { reason }
                    }
                };
                PassResult {
                    report: Some(report),
                    outcome,
                }
            }
        }
    };
    let t5_ns = t5_started.elapsed().as_nanos();

    // ---- SPP/UDDP adapter stage (gate on only) ---------------------------
    // Runs after T5 so it sees the post-T5 image and the effect map T5
    // refined. Gate-off is the stock path: no region is discovered, no adapter
    // runs, no counter moves, the image is byte-identical. Gate-on offers each
    // eligible loop region to `run_spp_adapter`; only an admitted, verifier-
    // checked candidate is recorded, and every fallback keeps the scalar path
    // with its reason. The stage installs nothing into the image itself — the
    // witness-carrying records it produces are what a Metal backend lowers,
    // and that lowering is the backend's own proof-gated stage.
    let spp_started = Instant::now();
    let spp = if spp_pipeline_requested() {
        // T4 may have rewritten the image's block contents; re-sync the CFG
        // from the current image so nest discovery walks the post-T5 program,
        // never a stale pre-T4 view. This mutates only the CFG (not part of the
        // report), so it is transparent to the shipped image and effects.
        sync_cfg(&mut cfg, &func);
        let established = spp_established_facts(&witnesses);
        let regions = spp_loop_regions(&cfg, &func, &effects, &established);
        // P1/P3 opt-in: before the existing SPP proposer, derive complete
        // affine byte-address relations and independently check all
        // cross-iteration conflicts. This is a NEW restriction, never a
        // shortcut around the SPP structural/independent verifier. Only
        // statically bounded same-array regions currently qualify. P4 native
        // execution is NOT enabled by this proof alone.
        let propose = |req: &SPPRequest| {
            let mut candidate = conservative_vectorize(req, &established);
            if candidate.accepted && crate::opt::spp_affine_preflight::requested() {
                if let Err(reason) =
                    crate::opt::spp_affine_preflight::preflight(&func, req, &established)
                {
                    candidate.accepted = false;
                    candidate.schedule = None;
                    candidate.vectorization = None;
                    candidate.unroll_tile = None;
                    candidate.parallel = None;
                    candidate.transformed_relations.clear();
                    candidate.required_facts.clear();
                    candidate.witnesses.clear();
                    candidate.rejection_reasons.push(
                        crate::ir::pcssa::spp_adapter::RejectionReason::UnsupportedDomain
                    );
                    candidate.metadata.insert(
                        "affine_preflight_refusal".to_string(),
                        format!("{reason:?}"),
                    );
                }
            }
            candidate
        };
        run_spp_stage(&func, &established, &witnesses.t3_profile, &propose, &regions)
    } else {
        SppStageReport::off()
    };
    // Only the gate-on run charges time: a gate-off run did no work, and a
    // nonzero number there would be the `Instant` overhead, not a measurement.
    let spp_ns = if spp.ran { spp_started.elapsed().as_nanos() } else { 0 };
    stats.spp_regions_considered += spp.regions_considered as u32;
    stats.spp_admitted += spp.admitted.len() as u32;
    stats.spp_rejected += spp.rejected.len() as u32;

    stats.instructions_after = inst_count(&func) as u32;

    PipelineReport {
        spp,
        t1,
        t1_mem,
        t2,
        t3,
        t4,
        t5,
        stats,
        timings: PipelineTimings {
            t1_ns,
            t1_mem_ns,
            t2_ns,
            t3_ns,
            t4_ns,
            t5_ns,
            spp_ns,
            total_ns: started.elapsed().as_nanos(),
        },
        func_after: func,
        effects_after: effects,
    }
}

/// Record one pass's cost against the global budget and the stats.
fn charge(stats: &mut PipelineStats, applied: usize, fallbacks: usize) {
    stats.passes_run += 1;
    stats.passes_verified += 1;
    stats.transforms_applied += applied as u32;
    stats.transforms_proposed += applied as u32;
    stats.generic_fallbacks += fallbacks as u32;
}

/// Record a pass that ran and was rolled back. It ran, so it counts as run;
/// nothing it proposed was installed, so it installs no transform — but what
/// it *proposed* is still measured, so the admission gates can see how much
/// work the independent checker threw away.
fn rolled_back(stats: &mut PipelineStats, proposed: usize) {
    stats.passes_run += 1;
    stats.passes_rolled_back += 1;
    stats.transforms_proposed += proposed as u32;
}

/// The global transform budget is a **hard cap**, and a pass is adopted or
/// refused as a unit: there is no way to install half of what a pass
/// proposed, and a half-installed pass is exactly the state this runner
/// exists to prevent. So a pass whose rewrites do not fit in what remains is
/// rolled back rather than charged past the cap.
///
/// Only T2, T3 and T5 expose a per-pass knob the runner can clamp by what is
/// left; T1, T1-mem and T4 do not, and for them this check is the only enforcement
/// there is. `None` when the pass fits.
fn over_budget(
    stats: &mut PipelineStats,
    budgets: &PipelineBudgets,
    applied: usize,
    pass: &str,
) -> Option<PassOutcome> {
    let left = budgets.transforms_left(stats.transforms_applied as usize);
    if applied <= left {
        return None;
    }
    rolled_back(stats, applied);
    Some(PassOutcome::RolledBack {
        reason: format!(
            "{pass}: {applied} transform(s) do not fit in the {left} still \
             left of the pipeline's transform budget, so none of them is \
             installed"
        ),
    })
}

/// Record a pass that never ran because the budget was spent.
fn skipped(stats: &mut PipelineStats) {
    stats.passes_skipped += 1;
}

// ===========================================================================
// Per-pass independent re-verification
// ===========================================================================
//
// Each function below is the pipeline's own disposition of one pass's report.
// They are public so the independent replay in `tests/verify/pipeline.rs` can
// drive them directly with a hand-tampered report and show the check is not
// vacuous — a producer that forges a witness must be refused here, not
// trusted because the pass already agreed with itself.

/// Re-verify a whole T1 report against the independent numeric checker.
///
/// The fact set handed to the checker is the one the pass actually worked
/// with (`build_fact_set`: producer facts + supplied witnesses + the one
/// legal derivation), so the replay cannot be dodged by supplying a narrower
/// set than the pass used.
pub fn reverify_t1(
    report: &T1PassReport,
    func: &PcssaFunction,
    facts: &HashSet<T1Fact>,
    before: &HashMap<InstId, EffectSummary>,
    bitwise_operands: &BTreeMap<InstId, ValueId>,
    sites: &[T1Site],
) -> Result<(), String> {
    let ctx = T1VerifyCtx {
        func,
        facts,
        before,
        bitwise_operands,
    };
    verify_t1_pass(report, &ctx).map_err(|e| e.to_string())?;
    if !report.covers_every_site(sites) {
        return Err("T1: the report does not account for every discovered site".to_string());
    }
    check_serializable(
        report.unresolved_facts.iter().count(),
        "T1",
        report
            .unresolved_facts
            .iter()
            .map(|f| format!("{f:?}"))
            .collect(),
    )
}

/// Re-verify a whole T1-mem report: the pipeline's own disposition of the
/// typed-memory package.
///
/// The landed independent replay for this family is
/// `tests/verify/t1_mem.rs`, which a runner cannot call, and there is no
/// family checker for it under `src/verify/` — so the replay lives here. It
/// is written in the **opposite direction** from the producer's forward
/// walk, which is what makes it a real second opinion rather than a copy:
/// the producer starts at the IR and asks which witnesses license a
/// rewrite, while this replay starts at each rewrite the report *claims* and
/// re-derives every one of its claims from the raw image and the fact set. A
/// report that names operands the op does not have, a length it did not
/// re-derive, or an index interval that does not fit the buffer is refused
/// here even though the producer agreed with itself.
///
/// Two of the checks are deliberately **stronger** than the producer's own
/// gate, because a valid fact is not automatically a valid rewrite (F3):
///
/// * the index interval is the **intersection** of every `IntRange`
///   witness for the index. The producer checks each witness separately,
///   which agrees with an intersection only while at most one exists; a
///   second, narrower witness silently narrows what is proven and the
///   replay sees it.
/// * the instructions **preceding** the access in its block are scanned for
///   a re-entrant invalidator. The producer looks only at the access's own
///   effect summary, so a call — or an element store that may resize the
///   backing — earlier in the same block is invisible to it.
///
/// The replay is scoped to the rewrites the report installs, so an
/// unwitnessed typed-array access elsewhere in the function falls back to a
/// helper call (the producer's per-site answer) instead of rolling the whole
/// pass back. The whole-function checkers under `src/verify/`
/// (`verify_ranges`, `verify_stable_backing`) refuse a function that
/// contains *any* unproven access, which would turn an honest per-site
/// fallback into a per-pass refusal — the runner's contract is the former.
pub fn reverify_t1_mem(
    report: &T1MemReport,
    view: &T1MemFunction<'_>,
    facts: &HashSet<T1Fact>,
    before: &HashMap<InstId, EffectSummary>,
    sites: &[T1MemSite],
) -> Result<(), String> {
    // One rewrite per instruction: two transforms on one op charge the
    // transform budget twice for a single rewrite.
    let mut seen: BTreeSet<InstId> = BTreeSet::new();
    for t in &report.applied {
        if !seen.insert(t.inst) {
            return Err(format!(
                "T1-mem: InstId({}) is rewritten twice in one report",
                t.inst.0
            ));
        }
    }
    for t in &report.applied {
        replay_one_t1_mem_transform(t, report, view, facts, before)?;
    }
    if !report.covers_every_site(sites) {
        return Err("T1-mem: the report does not account for every discovered site".to_string());
    }
    check_serializable(
        report.unresolved_facts.iter().count(),
        "T1-mem",
        report
            .unresolved_facts
            .iter()
            .map(|f| format!("{f:?}"))
            .collect(),
    )
}

/// Re-derive one claimed typed-memory rewrite from the raw image and the
/// fact set. Every clause names the instruction it refused.
fn replay_one_t1_mem_transform(
    t: &T1MemTransform,
    report: &T1MemReport,
    view: &T1MemFunction<'_>,
    facts: &HashSet<T1Fact>,
    before: &HashMap<InstId, EffectSummary>,
) -> Result<(), String> {
    let at = format!("T1-mem: InstId({})", t.inst.0);

    // (1) The op really is a typed-array access with exactly these operands.
    let Some(op) = view.insts.get(&t.inst) else {
        return Err(format!(
            "{at}: the report rewrites an instruction that is not in the image"
        ));
    };
    let (arr, idx, val) = match op {
        PcOp::TypedArrayLoad { arr, idx } => (*arr, *idx, None),
        PcOp::TypedArrayStore { arr, idx, val } => (*arr, *idx, Some(*val)),
        _ => return Err(format!("{at}: the rewritten op is not a typed-array access")),
    };
    let kind_matches = matches!(
        (t.kind, op),
        (T1MemKind::Load, PcOp::TypedArrayLoad { .. }) | (T1MemKind::Store, PcOp::TypedArrayStore { .. })
    );
    if !kind_matches || arr != t.buffer || idx != t.index || val != t.value {
        return Err(format!(
            "{at}: the report names operands or a variant the op does not have"
        ));
    }

    // (2) The element scale is the one the claimed kind really has.
    if t.scale <= 0 || elem_scale(t.elem_kind) != Some(t.scale) {
        return Err(format!(
            "{at}: scale {} is not the element scale of {}",
            t.scale, t.elem_kind
        ));
    }

    // (3) The established length is re-derived here, never read out of the
    //     report. A non-constant length proves no access extent at all.
    let len = array_const_len(&view.fact_input(), t.buffer).ok_or_else(|| {
        format!(
            "{at}: the buffer's length is not a compile-time constant, so no \
             access extent can be proven"
        )
    })?;
    if len != t.established_len {
        return Err(format!(
            "{at}: the report claims an established length of {} but the image \
             proves {len}",
            t.established_len
        ));
    }
    if len == 0 || len > i64::MAX as u64 {
        return Err(format!(
            "{at}: an established length of {len} admits no access"
        ));
    }

    // (4) Exactly one element kind is witnessed for the buffer, and it is
    //     the one the rewrite claims. Two distinct kinds are a
    //     contradiction, never a choice.
    let kinds: BTreeSet<&'static str> = facts
        .iter()
        .filter_map(|f| match f {
            T1Fact::TypedArrayKind(v, k) if *v == t.buffer => Some(*k),
            _ => None,
        })
        .collect();
    if kinds.len() != 1 || !kinds.contains(t.elem_kind) {
        return Err(format!(
            "{at}: {} element kind(s) are witnessed for the buffer but the \
             rewrite claims {}",
            kinds.len(),
            t.elem_kind
        ));
    }

    // (5) The index interval: the intersection of EVERY `IntRange` witness.
    let mut ranges: Vec<(i64, i64)> = facts
        .iter()
        .filter_map(|f| match f {
            T1Fact::IntRange(v, lo, hi) if *v == t.index => Some((*lo, *hi)),
            _ => None,
        })
        .collect();
    ranges.sort_unstable();
    let (lo, hi) = intersect_ranges(&ranges).ok_or_else(|| {
        format!("{at}: no IntRange witness proves the index is an exact integer")
    })?;
    if lo < 0 || lo > hi {
        return Err(format!(
            "{at}: index interval [{lo}, {hi}] is not a non-empty \
             non-negative interval"
        ));
    }
    // `index == len` is the unsigned-trap boundary, so the interval must sit
    // strictly inside `[0, len)`.
    if hi >= len as i64 {
        return Err(format!(
            "{at}: index interval [{lo}, {hi}] is not inside the proven \
             length {len}"
        ));
    }
    // Every `InBounds` payload must license that interval and must not
    // over-claim the buffer. The payload is half-open, so `hi == bhi` is the
    // `index >= length` trap.
    let mut bounds: Vec<(u64, u64)> = facts
        .iter()
        .filter_map(|f| match f {
            T1Fact::InBounds(v, blo, bhi) if *v == t.index => Some((*blo, *bhi)),
            _ => None,
        })
        .collect();
    bounds.sort_unstable();
    if bounds.is_empty() {
        return Err(format!("{at}: no InBounds witness licenses the index"));
    }
    for (blo, bhi) in &bounds {
        if *bhi > len || *blo > lo as u64 || hi as u64 >= *bhi {
            return Err(format!(
                "{at}: InBounds payload [{blo}, {bhi}) does not license the \
                 interval [{lo}, {hi}] within the proven length {len}"
            ));
        }
    }

    // (6) Access extent: the last element's byte range must lie inside the
    //     backing store, so a partial tail element can never touch bytes
    //     past it. Widened to u128 so the check itself cannot overflow.
    let max_byte = (hi as u128 + 1) * t.scale as u128;
    let buf_bytes = len as u128 * t.scale as u128;
    if max_byte > buf_bytes {
        return Err(format!(
            "{at}: the access extent {max_byte} bytes exceeds the {buf_bytes}-byte \
             backing store"
        ));
    }

    // (7) The witnesses the rewrite relies on, re-derived from the fact set.
    for f in [
        T1Fact::NonNull(t.buffer),
        T1Fact::ExactType(t.buffer, t.elem_kind),
        T1Fact::StableBacking(t.buffer),
        T1Fact::GcPin(t.buffer),
        T1Fact::ExactInteger(t.index),
        T1Fact::NoByteOffsetOverflow(t.buffer, t.index, t.scale),
    ] {
        if !facts.contains(&f) {
            return Err(format!("{at}: the witness {f:?} is not established"));
        }
    }

    // (8) The effect refinement is what the report says it is: a pure scalar
    //     access, and a store that really replaces a store.
    let after = report
        .effects_after
        .get(&t.inst)
        .ok_or_else(|| format!("{at}: the report's effect map has no entry for it"))?;
    if after.may_throw
        || after.may_call_user_code
        || after.may_call_host
        || after.may_reenter
        || after.may_suspend
        || after.may_access_shared_memory
    {
        return Err(format!(
            "{at}: the refined effect summary is not a pure scalar access"
        ));
    }
    if !after.reads.contains(&Location::Elements(t.buffer)) {
        return Err(format!(
            "{at}: the refined summary does not read the buffer's elements"
        ));
    }
    if matches!(t.kind, T1MemKind::Store) {
        if !after.writes.contains(&Location::Elements(t.buffer)) {
            return Err(format!(
                "{at}: the refined summary does not write the buffer's elements"
            ));
        }
        match before.get(&t.inst) {
            Some(e) if e.writes.contains(&Location::Elements(t.buffer)) || e.writes.is_top() => {}
            _ => {
                return Err(format!(
                    "{at}: the pre-pass op did not write the buffer's elements, so \
                     the rewrite deletes an effect"
                ))
            }
        }
    }

    // (9) No re-entrant invalidator between the block entry and the access:
    //     a call may run arbitrary code, and an element store or a property
    //     write on the same buffer may detach, resize or free the backing
    //     store — invalidating `StableBacking` and the GC pin between fact
    //     establishment and the access.
    if let Some(&block) = view.inst_block.get(&t.inst) {
        for &prev in &view.cfg.block(block).instructions {
            if prev == t.inst {
                break;
            }
            let Some(p_op) = view.insts.get(&prev) else {
                continue;
            };
            match p_op {
                PcOp::Call { .. } => {
                    return Err(format!(
                        "{at}: the call at InstId({}) may re-enter and invalidate \
                         the backing",
                        prev.0
                    ))
                }
                PcOp::TypedArrayStore { arr, .. } | PcOp::StoreElem { arr, .. } if *arr == t.buffer => {
                    return Err(format!(
                        "{at}: the element store at InstId({}) may resize the \
                         backing before the access",
                        prev.0
                    ))
                }
                PcOp::SetProp { obj, .. } if *obj == t.buffer => {
                    return Err(format!(
                        "{at}: the property write at InstId({}) may reconfigure the \
                         backing before the access",
                        prev.0
                    ))
                }
                _ => {}
            }
        }
    }

    Ok(())
}

/// The intersection of a set of inclusive intervals: the widest interval
/// every one of them contains. `None` when the set is empty or the
/// intervals do not all overlap.
fn intersect_ranges(ranges: &[(i64, i64)]) -> Option<(i64, i64)> {
    let mut iter = ranges.iter();
    let &(first_lo, first_hi) = iter.next()?;
    let mut lo = first_lo;
    let mut hi = first_hi;
    for &(rlo, rhi) in iter {
        lo = lo.max(rlo);
        hi = hi.min(rhi);
    }
    (lo <= hi).then_some((lo, hi))
}

/// Re-verify a whole T2 report against the independent property-guard
/// checker.
///
/// The checker replays every emitted recipe: a direct-offset terminal must
/// stand behind the full C2 guard set, and every invalidation key the recipe
/// depends on must be one a registered trigger can actually deliver. An
/// under-registered runtime therefore fails *closed*.
pub fn reverify_t2(report: &T2PassReport, sites: &[T2Site]) -> Result<(), String> {
    let registry = full_registry();
    let ops: Vec<PcPropertyOp> = report.property_ops.values().cloned().collect();
    verify_property_ops(&ops, &registry).map_err(|e| e.to_string())?;
    if ops.len() != report.applied.len() {
        return Err(format!(
            "T2: {} applied rewrites but {} property ops emitted — a rewrite \
             reached the backend with no recipe",
            report.applied.len(),
            ops.len()
        ));
    }
    if !report.covers_every_site(sites) {
        return Err("T2: the report does not account for every discovered site".to_string());
    }
    check_serializable(
        report.unresolved_facts.iter().count(),
        "T2",
        report
            .unresolved_facts
            .iter()
            .map(|f| format!("{f:?}"))
            .collect(),
    )
}

/// Re-verify a whole T3 report against the independent call checker.
pub fn reverify_t3(
    report: &T3PassReport,
    view: &T3Function<'_>,
    func: &PcssaFunction,
    before: &HashMap<InstId, EffectSummary>,
    sites: &[T3Site],
) -> Result<(), String> {
    let ctx = T3VerifyCtx {
        func,
        facts: view.supplied,
        before,
        summaries: view.summaries,
        costs: view.costs,
        const_values: view.const_values,
        value_inst: view.value_inst,
        inst_block: view.inst_block,
        cfg: view.cfg,
        profile: view.profile,
        budget: view.budget,
        world: view.world,
        fact_ids: view.fact_ids,
    };
    verify_t3_pass(report, &ctx).map_err(|e| e.to_string())?;
    if !report.covers_every_site(sites) {
        return Err("T3: the report does not account for every discovered site".to_string());
    }
    check_serializable(
        report.unresolved_facts.iter().count(),
        "T3",
        report
            .unresolved_facts
            .iter()
            .map(|f| format!("{f:?}"))
            .collect(),
    )
}

/// Re-verify a whole T4 report against the independent escape checker.
///
/// The producer installs one promotion at a time and re-analyses between
/// rounds, so each step was checked against the function as it then stood.
/// The pipeline disposes of the **composite** rewrite instead: `before` is
/// the image the pass was handed and `func_after` is everything it did, so a
/// chain of individually-sound steps that is unsound as a whole is caught
/// here rather than shipped.
pub fn reverify_t4(
    report: &T4PassReport,
    before: &PcssaFunction,
    sites: &[T4Site],
) -> Result<(), String> {
    // The raw-op guard, first: a rewrite that touched a machine buffer
    // access is refused before anything else looks at it, so the reason
    // names the op that was off limits rather than whatever the escape
    // checker happened to notice second.
    check_raw_ops_untouched(before, &report.func_after)?;
    if report.applied.is_empty() {
        // Nothing was installed, so there is no composite rewrite to check —
        // and the pre-pass image is what the next pass sees, which is
        // trivially sound. `verify_promotion` reports a *no-op* as
        // `NothingPromoted`, which is not a soundness violation, so driving
        // it here would turn "the pass honestly declined every site" into a
        // spurious rollback. The image is still held to the one thing a
        // no-op must satisfy: the producer may not have touched it.
        if inst_ids(&report.func_after) != inst_ids(before) {
            return Err(
                "T4: the pass installed nothing yet rewrote the function image".to_string(),
            );
        }
    } else {
        verify_promotion(before, &report.func_after).map_err(|e| e.to_string())?;
    }
    if !report.covers_every_site(sites) {
        return Err("T4: the report does not account for every discovered site".to_string());
    }
    check_serializable(
        report.unresolved_facts.iter().count(),
        "T4",
        report
            .unresolved_facts
            .iter()
            .map(|f| format!("{f:?}"))
            .collect(),
    )
}

/// Re-verify a whole T5 report by replaying every dependence witness against
/// the post-pass image.
///
/// `verify::loop_dep::verify_loop_dependence` consumes
/// `opt::simd_tiling::LoopNest`, not the `t5_loop::LoopNest` the pass works
/// with, so the replay route is the witness's own re-derivation
/// (`rederive_relations`), the order criterion (`check_order`), the FP gate
/// and the alias witnesses — the same four checks `check_t5_facts` performs,
/// driven here from outside the pass.
///
/// Those four are the pass's *own* gate, so on their own they would only show
/// the producer agreed with itself. The replay therefore adds the one check
/// the pass structurally cannot make: an **independent re-derivation of the
/// dependence set** from the raw IR (`analyse_nest` / `analyse_fusion`), which
/// is what catches a witness that dropped a dependence to make an illegal
/// reordering look legal — the pass's gate only inspects the dependences that
/// are present, never the ones that are missing.
pub fn reverify_t5(
    report: &T5PassReport,
    view: &T5Function<'_>,
    nests: &[(BlockId, Result<LoopNest, T5Decline>)],
) -> Result<(), String> {
    if report.witnesses.len() != report.applied.len() {
        return Err(format!(
            "T5: {} applied transforms but {} dependence witnesses — a \
             reordering reached the backend with no witness",
            report.applied.len(),
            report.witnesses.len()
        ));
    }
    for w in &report.witnesses {
        check_t5_facts(w, view).map_err(|e| format!("T5: {e:?}"))?;
        reverify_dependences(w, view, nests)?;
    }
    if !report.covers_every_nest(nests) {
        return Err("T5: the report does not account for every discovered nest".to_string());
    }
    check_serializable(
        report.unresolved_facts.iter().count(),
        "T5",
        report
            .unresolved_facts
            .iter()
            .map(|f| format!("{f:?}"))
            .collect(),
    )
}

/// A canonical, iteration-order-independent rendering of one dependence.
///
/// `Dependence::pairs` holds `HashMap<u32, i64>` iteration vectors, and a
/// `HashMap`'s `Debug` output follows its hash order — which is seeded per
/// process. Formatting a dependence with `{d:?}` therefore produces a
/// different string on every run for the *same* dependence, and comparing
/// those strings would refuse a sound witness at random. Sorting each
/// vector's entries by level before rendering makes the comparison a function
/// of the dependence's content alone.
fn canonical_dependence(d: &Dependence) -> String {
    fn vec_str(v: &HashMap<u32, i64>) -> String {
        let mut entries: Vec<(u32, i64)> = v.iter().map(|(&k, &x)| (k, x)).collect();
        entries.sort_unstable();
        format!("{entries:?}")
    }
    let pairs: Vec<String> = d
        .pairs
        .iter()
        .map(|(a, b)| format!("({}, {})", vec_str(a), vec_str(b)))
        .collect();
    format!(
        "{:?} -> {:?} in {:?} {:?}/{:?} on ValueId({}) [{}]",
        d.from,
        d.to,
        d.to_block,
        d.kind,
        d.source,
        d.subject.0,
        pairs.join(", "),
    )
}

/// Re-derive the witness's dependence set from the raw IR and require the
/// witness to carry exactly it.
///
/// A fusion's subject set spans two nests, so its sibling is looked up by the
/// header the witness names in the independently discovered nest list — never
/// read out of the witness itself, which is the thing under test.
fn reverify_dependences(
    w: &DependenceWitness,
    view: &T5Function<'_>,
    nests: &[(BlockId, Result<LoopNest, T5Decline>)],
) -> Result<(), String> {
    let analysis = match w.kind {
        T5LoopKind::Fusion { second, .. } => {
            let sibling = nests
                .iter()
                .find_map(|(h, r)| if *h == second { r.as_ref().ok() } else { None });
            let Some(sibling) = sibling else {
                return Err(format!(
                    "T5: the fusion witness names sibling header {second:?}, which the \
                     independent nest discovery does not recognise"
                ));
            };
            analyse_fusion(&w.nest, sibling, view).map_err(|e| format!("T5: {e:?}"))?
        }
        _ => analyse_nest(&w.nest, view).map_err(|e| format!("T5: {e:?}"))?,
    };
    let mut claimed: Vec<String> = w.dependences.iter().map(canonical_dependence).collect();
    let mut rederived: Vec<String> = analysis
        .dependences
        .iter()
        .map(canonical_dependence)
        .collect();
    claimed.sort();
    rederived.sort();
    if claimed != rederived {
        // Name the actual disagreement, not just its size: a witness that
        // claims the right *number* of dependences but the wrong ones is the
        // interesting case, and a count-only message hides it.
        let only_claimed: Vec<&str> = claimed
            .iter()
            .filter(|d| !rederived.contains(d))
            .map(String::as_str)
            .collect();
        let only_rederived: Vec<&str> = rederived
            .iter()
            .filter(|d| !claimed.contains(d))
            .map(String::as_str)
            .collect();
        return Err(format!(
            "T5: the witness's dependence set is not the one an independent \
             re-derivation produces (claimed {}, re-derived {}; claimed but \
             not re-derived: [{}]; re-derived but not claimed: [{}])",
            claimed.len(),
            rederived.len(),
            only_claimed.join("; "),
            only_rederived.join("; "),
        ));
    }
    Ok(())
}

/// The C3/F6 packaging gate: an artifact that references a fact it cannot
/// name cannot be serialized into a proof package, so the pipeline does not
/// install it. This never *admits* anything unsound — it only declines to
/// ship a rewrite whose witnesses the packager would have to invent.
fn check_serializable(unresolved: usize, pass: &str, facts: Vec<String>) -> Result<(), String> {
    if unresolved == 0 {
        return Ok(());
    }
    Err(format!(
        "{pass}: the artifact claims {unresolved} fact(s) with no FactId and \
         cannot be serialized into a proof package: {}",
        facts.join(", ")
    ))
}

// ===========================================================================
// Image helpers
// ===========================================================================

/// The flat instruction maps the passes consume, derived from the image.
///
/// Derived rather than carried: T4 deletes instructions and inserts fresh
/// ones, so a map threaded across it would name `InstId`s that no longer
/// exist.
fn flat_from_func(
    func: &PcssaFunction,
) -> (
    HashMap<InstId, PcOp>,
    HashMap<InstId, BlockId>,
    HashMap<ValueId, InstId>,
) {
    let mut insts: HashMap<InstId, PcOp> = HashMap::new();
    let mut inst_block: HashMap<InstId, BlockId> = HashMap::new();
    let mut value_inst: HashMap<ValueId, InstId> = HashMap::new();
    for (&b, list) in &func.blocks {
        for &i in list {
            inst_block.insert(i, b);
        }
    }
    for (&i, op) in &func.insts {
        insts.insert(i, op.clone());
    }
    for (&v, d) in &func.value_defs {
        if let ValueDefinition::Instruction(i) = d {
            value_inst.insert(v, *i);
        }
    }
    (insts, inst_block, value_inst)
}

/// Re-sync a CFG's per-block instruction lists and terminators from the
/// image.
///
/// The CFG owns the edge structure (and therefore the `EdgeId`s φ operands
/// are keyed by), which no pass rewrites; the image owns the instructions and
/// the terminator operands, which T4 does. Syncing both keeps the two views
/// from disagreeing about what a block contains.
fn sync_cfg(cfg: &mut Cfg, func: &PcssaFunction) {
    for raw in 0..cfg.block_count() {
        let b = BlockId(raw);
        let list = func.blocks.get(&b).cloned().unwrap_or_default();
        let block = cfg.block_mut(b);
        block.instructions = list;
        block.terminator = func.terminators.get(&b).cloned();
    }
}

/// How many instructions the image holds.
fn inst_count(func: &PcssaFunction) -> usize {
    func.insts.len()
}

/// The instruction ids an image holds, as a set.
///
/// Used to hold a no-op rewrite to its contract: a pass that installed
/// nothing must not have added, removed or renumbered an instruction.
fn inst_ids(func: &PcssaFunction) -> BTreeSet<InstId> {
    func.insts.keys().copied().collect()
}

#[cfg(test)]
mod spp_stride_domain_tests {
    use super::*;
    use crate::opt::t5_loop::NestLevel;
    use std::collections::BTreeSet;

    fn level(init: i64, step: i64, bound: i64) -> NestLevel {
        NestLevel {
            level: 1, header: BlockId(1), latch: BlockId(2),
            iv: ValueId(8), init, step, bound,
            blocks: BTreeSet::new(),
            guard: if step > 0 { "Lt" } else { "Gt" },
        }
    }

    #[test]
    fn forward_strides_report_last_reachable_iv_not_exclusive_bound() {
        let (range, iv) = spp_axis_from_level(&level(2, 3, 13)).unwrap();
        assert_eq!((range.lo, range.hi), (2, 11));
        assert_eq!((iv.base, iv.stride), (2, 3));
    }

    #[test]
    fn reverse_strides_report_last_reachable_iv_not_exclusive_bound() {
        let (range, iv) = spp_axis_from_level(&level(11, -3, 0)).unwrap();
        assert_eq!((range.lo, range.hi), (2, 11));
        assert_eq!((iv.base, iv.stride), (11, -3));
    }

    #[test]
    fn zero_trip_and_inexact_exit_updates_refuse_admission() {
        assert!(spp_axis_from_level(&level(0, 2, 0)).is_none());
        assert!(spp_axis_from_level(&level(0, -2, 0)).is_none());
        assert!(spp_axis_from_level(&level(9_007_199_254_740_990, 2,
            9_007_199_254_740_991)).is_none());
        assert!(spp_axis_from_level(&level(-9_007_199_254_740_990, -2,
            -9_007_199_254_740_991)).is_none());
    }

    fn nest(levels: Vec<NestLevel>) -> LoopNest {
        LoopNest { levels, blocks: BTreeSet::new() }
    }

    #[test]
    fn multidimensional_domains_include_every_signed_stride_axis() {
        let outer = level(0, 2, 8);
        let mut inner = level(9, -3, 0);
        inner.level = 2;
        inner.header = BlockId(3);
        inner.latch = BlockId(4);
        inner.iv = ValueId(9);
        let (domain, ivs) = spp_axes_from_nest(&nest(vec![outer, inner])).unwrap();
        assert_eq!(domain.len(), 2);
        assert_eq!((domain[0].0, domain[0].1.lo, domain[0].1.hi),
                   (ValueId(8), 0, 6));
        assert_eq!((domain[1].0, domain[1].1.lo, domain[1].1.hi),
                   (ValueId(9), 3, 9));
        assert_eq!((ivs[0].base, ivs[0].stride), (0, 2));
        assert_eq!((ivs[1].base, ivs[1].stride), (9, -3));
    }

    #[test]
    fn four_dimensional_bounded_nests_are_candidate_only() {
        let levels: Vec<NestLevel> = (0..4).map(|i| {
            let mut axis = if i % 2 == 0 {
                level(1, 2, 9)
            } else {
                level(10, -2, 2)
            };
            axis.level = i + 1;
            axis.iv = ValueId(8 + i);
            axis
        }).collect();
        let (domain, induction) = spp_axes_from_nest(&nest(levels)).unwrap();
        assert_eq!(domain.len(), 4);
        assert_eq!(induction.len(), 4);
        assert_eq!((domain[0].1.lo, domain[0].1.hi), (1, 7));
        assert_eq!((domain[3].1.lo, domain[3].1.hi), (4, 10));
    }

    #[test]
    fn duplicate_iv_large_product_and_empty_axis_refuse_multidimensional_admission() {
        assert!(spp_axes_from_nest(&nest(vec![
            level(0, 1, 8), level(0, 1, 8),
        ])).is_none(), "duplicate induction variable");
        let mut second = level(0, 1, 2000);
        second.iv = ValueId(9);
        assert!(spp_axes_from_nest(&nest(vec![
            level(0, 1, 2000), second.clone(),
        ])).is_none(), "excessive iteration product");
        second.init = 2000;
        assert!(spp_axes_from_nest(&nest(vec![
            level(0, 1, 4), second,
        ])).is_none(), "zero-trip inner dimension");
        assert!(spp_axes_from_nest(&nest(Vec::new())).is_none());
        let dimensions = (0..5).map(|i| {
            let mut axis = level(0, 1, 2);
            axis.iv = ValueId(8 + i);
            axis
        }).collect();
        assert!(spp_axes_from_nest(&nest(dimensions)).is_none(),
            "more than four axes exceeds the verified proof contract");
    }
}
