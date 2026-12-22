//! Independent SPP/UDDP verifier — FINAL.md §8, BASELINE.md Phase 8.
//!
//! SPP output is a *candidate plus evidence*, never a trusted transform
//! (FINAL.md §0.1 invariant 10). This module is the second and decisive gate:
//! it re-derives every claim an [`SPPResult`] makes against the PC-SSA
//! function itself, and **any failure discards the transform** — the
//! scalar/generic path is kept. Verification is never weakened to make a
//! transform fit.
//!
//! What is checked here (and *not* trusted from the result):
//!
//! 1. **Witnesses** — every witness must name a fact JX-IR actually
//!    established, its kind must match the fact family, and the fact must be
//!    independently re-derivable from the IR (`check_fact`). A forged or
//!    stale witness fails closed.
//! 2. **Subjects** — every value/instruction the result names must exist in
//!    the function (no stale subject IDs after inlining/cloning/SROA).
//! 3. **Access extents and tails** — the vector body's widest touched index
//!    must stay inside the *proven* index bounds (`IntRange` ∩ `InBounds`),
//!    the index must be an exact integer, and a trip count that is not a
//!    multiple of the width must declare a tail.
//! 4. **Memory stability** — a detachable buffer may only be vectorized with
//!    an established `StableBacking` proof, and the array must be `NonNull`.
//! 5. **Loop-carried dependencies** — every header φ must be an affine
//!    induction variable declared in the request with the stride the IR
//!    actually shows; a reduction (non-affine loop-carried value) blocks
//!    vectorization unless the numeric contract opted into reassociation.
//! 6. **Schedules** — a schedule must be a permutation of the region's
//!    instructions and must not invert any non-commuting pair (effects are
//!    re-derived from the ops, refined only by proven facts).
//! 7. **Strict FP** — metadata may not claim reassociation / FMA contraction
//!    / relaxed FP that the request's numeric contract forbids.
//! 8. **Budgets and CPU capabilities** — unroll within budget, vector width
//!    within the capabilities sent with the request.
//!
//! The structural contract gate (`validate_result_contract`) runs first; it
//! is our own code, not SPP's, and everything after it is independent of it.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;

use crate::ir::facts::grammar::{Fact, FactId as GrammarFactId};
use crate::ir::facts::validity::DominatorTree;
use crate::ir::facts::witness::{check_fact, check_no_alias, WitnessContext, WitnessError};
use crate::ir::pcssa::block::Terminator;
use crate::ir::pcssa::effects::{
    can_commute, EffectSummary, Footprint, FootprintTable, Location, LocationSet,
};
use crate::ir::pcssa::ids::{BlockId, InstId, ValueId};
use crate::ir::pcssa::memory::FactSet;
use crate::ir::pcssa::ops::{PcConst, PcOp};
use crate::ir::pcssa::spp_adapter::{
    collect_typed_array_region, validate_result_contract, AdapterError, BufferDesc, BufferId,
    AffineRelation, BuildRequestError, EffectClass, FactId, FallbackReason, LoopRegion,
    MemoryAccess, RangeProof, RelationKind, RequestBuilder, SppAdapterConfig, SppDisposition,
    SPPRequest, SPPResult, TailHandling, TransformId, WitnessId, WitnessKind,
};
use crate::ir::pcssa::value::ValueDefinition;
use crate::verify::PcssaFunction;

/// Everything the verifier needs: the function under verification, the
/// request we sent, the candidate result, the facts JX-IR established, and
/// the loop region the request described.
#[derive(Debug, Clone, Copy)]
pub struct SppVerifyCtx<'a> {
    pub func: &'a PcssaFunction,
    pub request: &'a SPPRequest,
    pub result: &'a SPPResult,
    /// Facts JX-IR established for this function, keyed by grammar `FactId`.
    pub established: &'a HashMap<GrammarFactId, Fact>,
    /// The loop region's blocks, in deterministic order.
    pub region_blocks: &'a [BlockId],
    /// Transform IDs the pipeline knows how to lower.
    pub known_transforms: &'a HashSet<TransformId>,
    /// DORADD Phase-1 footprints, when the caller supplied a table that
    /// passed independent re-derivation (`verify::doradd0`). `None` means
    /// the coarse location relation only — the default, and what every
    /// existing caller gets.
    pub footprints: Option<&'a FootprintTable>,
}

/// Why a candidate SPP transform is discarded. Every variant means "keep the
/// scalar/generic path" — none of them is a warning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SppVerifyError {
    /// The structural contract gate (our own adapter code) rejected it.
    Contract(AdapterError),
    /// SPP relied on a proof JX-IR never established.
    UnestablishedFact(FactId),
    /// A witness could not be independently re-derived from the IR.
    WitnessRejected { fact: FactId, reason: String },
    /// The witness kind does not match the fact family it is attached to.
    WitnessKindMismatch { witness: WitnessId, fact: FactId },
    /// The result names a value/instruction that does not exist.
    StaleSubject { what: &'static str, id: u32 },
    /// The plan needs a fact that was never established for its subject.
    MissingFact { what: &'static str, subject: u32 },
    /// The vector body's widest touched index exceeds the proven bounds.
    ExtentOutOfBounds { index: ValueId, proven_hi: i64, needed_hi: i64 },
    /// Trip count is not a multiple of the width and no tail is declared.
    IncompleteTail { trip: i64, width: u32 },
    /// A detachable buffer is vectorized without a `StableBacking` proof.
    DetachableBuffer { buffer: BufferId, array: ValueId },
    /// A loop-carried value that is not an affine induction variable.
    LoopCarriedDependency { phi: ValueId },
    /// Two accesses claimed `Independent` share an array with a write.
    DependencyViolation { a: ValueId, b: ValueId },
    /// The plan is malformed (degenerate width, unknown element type, ...).
    MalformedPlan(String),
    /// The request understates an instruction's effects.
    EffectUnderstated { inst: InstId },
    /// The schedule is not a permutation of the region's instructions.
    ScheduleNotPermutation { inst: InstId },
    /// The schedule moves a non-commuting pair across each other.
    UnsafeReorder { before: InstId, after: InstId },
    /// A supplied DORADD Phase-1 footprint table failed independent
    /// re-derivation: the transform is discarded and the coarse relation
    /// stands (fail closed).
    UnverifiedFootprint(String),
    /// The plan exceeds a budget sent with the request.
    BudgetExceeded(String),
    /// Vector width exceeds the CPU capabilities sent with the request.
    UnsupportedVectorWidth(u32),
    /// Metadata claims an FP relaxation the numeric contract forbids.
    NumericContractViolation(String),
}

impl fmt::Display for SppVerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SppVerifyError::Contract(e) => write!(f, "SPP result violates the adapter contract: {}", e),
            SppVerifyError::UnestablishedFact(id) => write!(f, "SPP relied on unestablished fact {:?}", id),
            SppVerifyError::WitnessRejected { fact, reason } => {
                write!(f, "witness for fact {:?} rejected: {}", fact, reason)
            }
            SppVerifyError::WitnessKindMismatch { witness, fact } => {
                write!(f, "witness {:?} kind does not match fact {:?}", witness, fact)
            }
            SppVerifyError::StaleSubject { what, id } => write!(f, "stale subject: {} #{}", what, id),
            SppVerifyError::MissingFact { what, subject } => {
                write!(f, "missing fact for subject #{}: {}", subject, what)
            }
            SppVerifyError::ExtentOutOfBounds { index, proven_hi, needed_hi } => write!(
                f,
                "vectorized extent for index {:?} needs hi {} but only {} is proven",
                index, needed_hi, proven_hi
            ),
            SppVerifyError::IncompleteTail { trip, width } => write!(
                f,
                "trip count {} is not a multiple of vector width {} and no tail is declared",
                trip, width
            ),
            SppVerifyError::DetachableBuffer { buffer, array } => write!(
                f,
                "buffer {:?} (array {:?}) is detachable with no StableBacking proof",
                buffer, array
            ),
            SppVerifyError::LoopCarriedDependency { phi } => {
                write!(f, "loop-carried value {:?} is not an affine induction variable", phi)
            }
            SppVerifyError::DependencyViolation { a, b } => {
                write!(f, "accesses on {:?}/{:?} claimed independent but share a write", a, b)
            }
            SppVerifyError::MalformedPlan(m) => write!(f, "malformed SPP plan: {}", m),
            SppVerifyError::EffectUnderstated { inst } => {
                write!(f, "request understates the effects of instruction {:?}", inst)
            }
            SppVerifyError::ScheduleNotPermutation { inst } => {
                write!(f, "schedule is not a permutation of the region (instruction {:?})", inst)
            }
            SppVerifyError::UnsafeReorder { before, after } => write!(
                f,
                "schedule moves non-commuting {:?} before {:?}",
                before, after
            ),
            SppVerifyError::UnverifiedFootprint(reason) => write!(
                f,
                "footprint table failed independent re-derivation: {}",
                reason
            ),
            SppVerifyError::BudgetExceeded(m) => write!(f, "budget exceeded: {}", m),
            SppVerifyError::UnsupportedVectorWidth(w) => {
                write!(f, "vector width {} exceeds the CPU capabilities sent", w)
            }
            SppVerifyError::NumericContractViolation(m) => {
                write!(f, "numeric contract violation: {}", m)
            }
        }
    }
}

impl std::error::Error for SppVerifyError {}

impl AdapterError {
    fn display(&self) -> String {
        match self {
            AdapterError::AcceptedWithoutPlan => "accepted without a plan".into(),
            AdapterError::AcceptedWithRejectionReasons => "accepted with rejection reasons".into(),
            AdapterError::UnwitnessedFact(f) => format!("unwitnessed fact {:?}", f),
            AdapterError::StaleWitness { witness, fact } => {
                format!("stale witness {:?} for fact {:?}", witness, fact)
            }
            AdapterError::DependencyViolation => "dependency violation".into(),
            AdapterError::UnknownTransform(t) => format!("unknown transform {:?}", t),
            AdapterError::UnestablishedFact(f) => format!("unestablished fact {:?}", f),
            AdapterError::UnknownAccess { .. } => "plan references an unknown access".into(),
            AdapterError::UnsupportedVectorWidth(w) => format!("unsupported vector width {}", w),
            AdapterError::DuplicateWitness(w) => format!("duplicate witness {:?}", w),
            AdapterError::NumericContractViolation(m) => format!("numeric contract violation: {}", m),
            AdapterError::EmptyPlan => "degenerate plan".into(),
        }
    }
}

impl fmt::Display for AdapterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.display())
    }
}

// ---------------------------------------------------------------------------
// entry points
// ---------------------------------------------------------------------------

/// Verify one candidate SPP transform. `Ok(())` means the transform may enter
/// MSSA/native code; every `Err` discards it and keeps the scalar path.
pub fn verify_spp_transform(ctx: &SppVerifyCtx) -> Result<(), SppVerifyError> {
    // Gate 0 — our own structural contract (not SPP's claim).
    validate_result_contract(ctx.result, ctx.request, ctx.known_transforms)
        .map_err(SppVerifyError::Contract)?;

    // Shared independent context: effects re-derived from the ops, dominators
    // computed from the function view (never taken from the request).
    let effects = all_effects(ctx.func);
    let doms = dominator_tree(ctx.func);
    let wctx = WitnessContext::new(ctx.func, &effects, &doms);

    // Gate 1 — witnesses: established, right family, independently derivable.
    verify_witnesses(ctx, &wctx)?;
    // Gate 2 — required facts must be established (independently of the
    // request's own `established_facts` list).
    for f in &ctx.result.required_facts {
        if !ctx.established.contains_key(&f.to_grammar()) {
            return Err(SppVerifyError::UnestablishedFact(*f));
        }
    }
    // Gate 3 — subject freshness.
    verify_subjects(ctx)?;
    // Gate 4 — the request must describe this function, not a stale one.
    verify_request_matches_function(ctx, &wctx)?;

    if !ctx.result.accepted {
        // A rejection carries no transform; nothing to admit.
        return Ok(());
    }

    // Gate 5 — the plan itself.
    if let Some(v) = &ctx.result.vectorization {
        verify_vectorization(ctx, &wctx, v)?;
    }
    if ctx.result.vectorization.is_some() || ctx.result.parallel.is_some() {
        verify_complete_cross_iteration_safety(ctx, &wctx)?;
    }
    verify_relations(ctx, &wctx)?;
    if let Some(s) = &ctx.result.schedule {
        verify_schedule(ctx, &wctx, s)?;
    }
    verify_numeric_claims(ctx)?;
    verify_budgets(ctx)?;
    Ok(())
}

/// Convenience wrapper around [`verify_spp_transform`].
pub fn verify_spp_result(
    func: &PcssaFunction,
    request: &SPPRequest,
    result: &SPPResult,
    established: &HashMap<GrammarFactId, Fact>,
    region_blocks: &[BlockId],
    known_transforms: &HashSet<TransformId>,
) -> Result<(), SppVerifyError> {
    verify_spp_transform(&SppVerifyCtx {
        func,
        request,
        result,
        established,
        region_blocks,
        known_transforms,
        footprints: None,
    })
}

/// The DORADD Phase-1 producer input bundle for one SPP request: the
/// refined effect table and the admissible fact set, derived exactly as
/// [`verify_spp_result_with_footprints`] re-derives them.
///
/// A producer deriving a footprint table for that entry point MUST derive
/// it from this bundle: the verifier re-derives the table against the
/// same effect gate and the same fact set, so producer and verifier can
/// never disagree about which proofs exist or which effects are clean.
pub fn footprint_producer_inputs(
    func: &PcssaFunction,
    request: &SPPRequest,
    established: &HashMap<GrammarFactId, Fact>,
) -> (HashMap<InstId, EffectSummary>, FactSet) {
    let effects = all_effects(func);
    let doms = dominator_tree(func);
    let wctx = WitnessContext::new(func, &effects, &doms);
    let refined = refined_effect_table(func, request, established);
    let fact_set = footprint_fact_set(func, established, &wctx, request.header);
    (refined, fact_set)
}

/// The effect table the footprint producer and the footprint verifier
/// both use: every instruction's effect, refined only by proven facts —
/// the same derivation the schedule gate itself uses.
///
/// A caller deriving footprints for
/// [`verify_spp_result_with_footprints`] MUST derive them from this table:
/// the footprint producer's effect gate (an observable / throwing /
/// safepointing op cannot carry a complete footprint) is re-derived by the
/// verifier from the very same table, so producer and verifier can never
/// disagree about the gate.
pub fn refined_effect_table(
    func: &PcssaFunction,
    request: &SPPRequest,
    established: &HashMap<GrammarFactId, Fact>,
) -> HashMap<InstId, EffectSummary> {
    let effects = all_effects(func);
    let doms = dominator_tree(func);
    let wctx = WitnessContext::new(func, &effects, &doms);
    // `refined_effect` reads only func / request / established, never the
    // result, so a placeholder result is enough to build the context.
    let placeholder = SPPResult {
        transform: TransformId(0),
        accepted: false,
        schedule: None,
        vectorization: None,
        unroll_tile: None,
        parallel: None,
        transformed_relations: vec![],
        required_facts: vec![],
        witnesses: vec![],
        metadata: BTreeMap::new(),
        rejection_reasons: vec![],
    };
    let ctx = SppVerifyCtx {
        func,
        request,
        result: &placeholder,
        established,
        region_blocks: &[],
        known_transforms: &HashSet::new(),
        footprints: None,
    };
    func.insts
        .keys()
        .map(|&inst| (inst, refined_effect(&ctx, &wctx, inst)))
        .collect()
}

/// The fact set the footprint relation may lean on: exactly the facts this
/// gate admits ([`admit_fact`]'s three steps — established, not
/// contradicted, and either re-derived from the IR or a value fact whose
/// subject dominates the region header). A fact the gate refuses is not in
/// the set, so it cannot sharpen a footprint either.
///
/// `InBounds` payloads are read strictly half-open by the footprint
/// producer and empty payloads prove nothing there, matching this gate's
/// own reading.
fn footprint_fact_set(
    func: &PcssaFunction,
    established: &HashMap<GrammarFactId, Fact>,
    wctx: &WitnessContext,
    header: BlockId,
) -> FactSet {
    let mut set = FactSet::new();
    for fact in established.values() {
        let admitted = match check_fact(fact, wctx) {
            Ok(()) => true,
            Err(WitnessError::Contradicted { .. }) | Err(WitnessError::Malformed { .. }) => false,
            Err(WitnessError::NotWitnessed { .. }) => match fact_tier(fact) {
                FactTier::Memory => false,
                FactTier::Value => fact
                    .subject_value()
                    .and_then(|v| value_block(func, v))
                    .is_some_and(|b| wctx.dominators.dominates(b, header)),
            },
        };
        if admitted {
            set.admit(fact);
        }
    }
    set
}

/// Convenience wrapper around [`verify_spp_transform`] with a DORADD
/// Phase-1 footprint table.
///
/// The table is a producer claim, so it is re-derived independently
/// (`verify::doradd0::verify_footprints`, over the fact set this gate
/// admits and the refined effect table) *before* the schedule gate may
/// lean on it. A table that fails re-derivation discards the whole
/// transform — fail closed, the coarse location relation then stands.
/// `expected_epoch` is the world epoch the table is checked against; a
/// stale stamp is refused the same way.
///
/// What the verified table buys: the schedule gate may admit a reorder
/// the coarse location rule refuses when both instructions carry known
/// footprints that *prove* the write set disjoint from the read set
/// (same-base disjoint intervals / key sets, or different bases covered
/// by an admitted `NoAlias`). The effect clauses (GC, observable, throw,
/// atomics) are re-checked independently — the footprint relation speaks
/// only about memory regions, so a relaxation may never bypass them.
pub fn verify_spp_result_with_footprints(
    func: &PcssaFunction,
    request: &SPPRequest,
    result: &SPPResult,
    established: &HashMap<GrammarFactId, Fact>,
    region_blocks: &[BlockId],
    known_transforms: &HashSet<TransformId>,
    footprints: &FootprintTable,
    expected_epoch: u64,
) -> Result<(), SppVerifyError> {
    // Independent re-derivation of the producer's footprint table (F3).
    let (refined, fact_set) = footprint_producer_inputs(func, request, established);
    crate::verify::doradd0::verify_footprints(
        func,
        &refined,
        &fact_set,
        footprints,
        expected_epoch,
    )
    .map_err(|e| SppVerifyError::UnverifiedFootprint(e.to_string()))?;
    verify_spp_transform(&SppVerifyCtx {
        func,
        request,
        result,
        established,
        region_blocks,
        known_transforms,
        footprints: Some(footprints),
    })
}

// ---------------------------------------------------------------------------
// the DORADD Phase-1 producer bundle and the footprint-aware round-trip
// ---------------------------------------------------------------------------

/// Build the SPP request for `region` exactly as [`run_spp_adapter`] builds
/// it: the same builder, the same deterministic fact-registration order
/// (`HashMap` iteration order is not stable, and the request must be
/// byte-identical across runs), the same cost hints.
///
/// A producer that derives a footprint table for
/// [`verify_spp_result_with_footprints`] MUST build its request through this
/// function: the verifier re-derives the table against the request the
/// adapter itself built, so a producer that built a *different* request would
/// only ever fail re-derivation (fail closed) — never widen what the table
/// may claim.
pub fn spp_request_for(
    region: &LoopRegion,
    established: &HashMap<GrammarFactId, Fact>,
    config: &SppAdapterConfig,
) -> Result<SPPRequest, BuildRequestError> {
    let mut builder = RequestBuilder::new(
        config.world_id,
        config.loop_id,
        config.numeric_contract.clone(),
        config.cpu_caps,
        config.budgets,
    );
    // Deterministic registration order, as in `run_spp_adapter`.
    let mut fact_ids: Vec<GrammarFactId> = established.keys().copied().collect();
    fact_ids.sort_by_key(|f| f.0);
    for f in &fact_ids {
        builder.established_fact(*f);
    }
    for (label, value) in &config.profile_hints {
        builder.cost_hint(label.clone(), value.clone());
    }
    builder.build(region)
}

/// Derive the DORADD Phase-1 footprint table a producer may hand to
/// [`verify_spp_result_with_footprints`] for `region`.
///
/// This is the documented producer bundle and nothing else: the *refined*
/// effect table (every instruction's effect, refined only by proven facts —
/// the same derivation the schedule gate itself uses) and the admissible
/// fact set, both obtained from [`footprint_producer_inputs`], fed to
/// `ir::pcssa::memory::derive_footprints` at `epoch`. The table is a
/// **claim**: the verifier re-derives it independently before any
/// disjointness admission may lean on it, so a table this function did not
/// honestly derive is discarded there rather than trusted here.
pub fn derive_region_footprints(
    func: &PcssaFunction,
    region: &LoopRegion,
    established: &HashMap<GrammarFactId, Fact>,
    config: &SppAdapterConfig,
    epoch: u64,
) -> Result<FootprintTable, BuildRequestError> {
    let request = spp_request_for(region, established, config)?;
    let (refined, fact_set) = footprint_producer_inputs(func, &request, established);
    Ok(crate::ir::pcssa::memory::derive_footprints(
        func, &refined, &fact_set, epoch,
    ))
}

/// One full adapter round-trip over one loop region, carrying a DORADD
/// Phase-1 footprint table through the independent verifier.
///
/// This is [`run_spp_adapter`]'s exact sequence — build the request from
/// established proofs only, let `propose` answer in the request's own
/// subject terms, dispose of the candidate through the adapter's structural
/// gate and the independent verifier — with one difference: the verifier is
/// [`verify_spp_result_with_footprints`], so the schedule gate may lean on a
/// footprint table that has itself passed independent re-derivation.
///
/// It lives here, beside the verifier it calls, because `run_spp_adapter`
/// sits on the frozen `ir::pcssa::spp_adapter` boundary and cannot take a
/// table. The two must stay in step: every clause below is the corresponding
/// clause of `run_spp_adapter`, in the same order, with the same fail-closed
/// dispositions. Nothing here is a shortcut around the six gates — the
/// footprint table is *additional* evidence the verifier re-derives, never a
/// replacement for any gate.
pub fn run_spp_adapter_with_footprints(
    func: &PcssaFunction,
    region: &LoopRegion,
    established: &HashMap<GrammarFactId, Fact>,
    config: &SppAdapterConfig,
    footprints: &FootprintTable,
    expected_epoch: u64,
    propose: &dyn Fn(&SPPRequest) -> SPPResult,
) -> SppDisposition {
    // --- 1. build the request from established proofs only -----------------
    let request = match spp_request_for(region, established, config) {
        Ok(r) => r,
        Err(e) => return SppDisposition::Fallback(FallbackReason::Build(e)),
    };

    // --- 2. propose (SPP answers in the request's own subject terms) -------
    let proposed = propose(&request);

    // --- 3. re-base both on the post-transform subjects (fail closed) -------
    // The pipeline passes no remap; the clause is kept so the two functions
    // stay line-for-line comparable.
    let region_blocks = region.blocks.clone();

    // --- 4. gate 0: our own structural contract ----------------------------
    if let Err(e) = validate_result_contract(&proposed, &request, &config.known_transforms) {
        return SppDisposition::Fallback(FallbackReason::Contract(e));
    }

    // --- 5. the independent verifier, footprint-aware ----------------------
    match verify_spp_result_with_footprints(
        func,
        &request,
        &proposed,
        established,
        &region_blocks,
        &config.known_transforms,
        footprints,
        expected_epoch,
    ) {
        Ok(()) => {}
        Err(SppVerifyError::Contract(e)) => {
            return SppDisposition::Fallback(FallbackReason::Contract(e))
        }
        Err(e) => return SppDisposition::Fallback(FallbackReason::Verify(e)),
    }

    // --- 6. dispose ---------------------------------------------------------
    if proposed.accepted {
        SppDisposition::Admitted(proposed)
    } else {
        SppDisposition::Fallback(FallbackReason::Declined(proposed.rejection_reasons))
    }
}

// ---------------------------------------------------------------------------
// gate 1: witnesses
// ---------------------------------------------------------------------------

/// The witness kind a fact family must be evidenced with. Part of the
/// contract vocabulary: a witness of the wrong kind is a forged witness.
///
/// Public so the pipeline's SPP proposer derives witness kinds from the same
/// function the verifier checks them with — the two can never disagree about
/// which kind evidences which fact family. A proposer that guessed a kind the
/// verifier rejects would only ever fail closed; sharing the mapping keeps an
/// honest proposal admissible.
pub fn witness_kind_for_fact(fact: &Fact) -> Option<WitnessKind> {
    expected_witness_kind(fact)
}

fn expected_witness_kind(fact: &Fact) -> Option<WitnessKind> {
    match fact {
        Fact::ExactInteger(_) | Fact::IntRange(..) | Fact::InBounds(..) | Fact::Aligned(..) => {
            Some(WitnessKind::RangeProof)
        }
        Fact::NonNull(_)
        | Fact::StableBacking(_)
        | Fact::NoEscape(_)
        | Fact::NoCapture(_)
        | Fact::IdentityPreserved(_)
        | Fact::MemoryDependenceFree(_) => Some(WitnessKind::EffectProof),
        Fact::NoAlias(..) => Some(WitnessKind::AliasProof),
        Fact::FPReassoc(_) => Some(WitnessKind::NumericProof),
        Fact::ValueType(..)
        | Fact::ShapeFact(..)
        | Fact::OwnDataProperty(..)
        | Fact::PrototypeFact(..)
        | Fact::CallTarget(..) => Some(WitnessKind::DependenceProof),
    }
}

fn verify_witnesses(ctx: &SppVerifyCtx, wctx: &WitnessContext) -> Result<(), SppVerifyError> {
    for w in &ctx.result.witnesses {
        let gid = w.fact.to_grammar();
        let Some(fact) = ctx.established.get(&gid) else {
            return Err(SppVerifyError::UnestablishedFact(w.fact));
        };
        let expected = expected_witness_kind(fact).ok_or_else(|| {
            SppVerifyError::WitnessKindMismatch { witness: w.id, fact: w.fact }
        })?;
        if expected != w.kind {
            return Err(SppVerifyError::WitnessKindMismatch { witness: w.id, fact: w.fact });
        }
        // Independent re-derivation. The witness payload is audit evidence
        // for humans; it is never parsed for a trust decision.
        admit_fact(ctx, wctx, fact)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// gate 3: subject freshness
// ---------------------------------------------------------------------------

fn verify_subjects(ctx: &SppVerifyCtx) -> Result<(), SppVerifyError> {
    let check_value = |v: ValueId, what: &'static str| -> Result<(), SppVerifyError> {
        if value_exists(ctx.func, v) {
            Ok(())
        } else {
            Err(SppVerifyError::StaleSubject { what, id: v.0 })
        }
    };
    if let Some(v) = &ctx.result.vectorization {
        for lane in &v.lanes {
            check_value(lane.array, "vectorized lane array")?;
            check_value(lane.index, "vectorized lane index")?;
        }
    }
    for r in &ctx.result.transformed_relations {
        check_value(r.a.array, "relation access array")?;
        check_value(r.a.index, "relation access index")?;
        check_value(r.b.array, "relation access array")?;
        check_value(r.b.index, "relation access index")?;
    }
    if let Some(s) = &ctx.result.schedule {
        for i in &s.order {
            if !ctx.func.insts.contains_key(i) {
                return Err(SppVerifyError::StaleSubject { what: "scheduled instruction", id: i.0 });
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// gate 4: the request must describe this function
// ---------------------------------------------------------------------------

fn verify_request_matches_function(
    ctx: &SppVerifyCtx,
    wctx: &WitnessContext,
) -> Result<(), SppVerifyError> {
    // The request must describe the COMPLETE memory-access inventory, not
    // just a subset of genuine IR instructions. Omitting one write would
    // invalidate every claimed cross-iteration dependence proof. Count
    // duplicates too: two identical stores are two observable instructions.
    let (region_accesses, _) = collect_typed_array_region(ctx.func, ctx.region_blocks);
    let inventory = |xs: &[MemoryAccess]| {
        let mut counts = HashMap::new();
        for x in xs {
            *counts.entry((x.buffer, x.array, x.index, x.write)).or_insert(0_usize) += 1;
        }
        counts
    };
    if inventory(&region_accesses) != inventory(&ctx.request.accesses) {
        return Err(SppVerifyError::MalformedPlan(
            "incomplete, duplicated, or remapped typed-array access inventory".into(),
        ));
    }
    // Every effect class the request declares must cover the effect the op
    // actually has (refined only by proven facts).
    for (inst, class) in &ctx.request.effects {
        if ctx.func.op(*inst).is_none() {
            return Err(SppVerifyError::StaleSubject {
                what: "request effect instruction",
                id: inst.0,
            });
        }
        let e = refined_effect(ctx, wctx, *inst);
        if !effect_class_covers(*class, &e) {
            return Err(SppVerifyError::EffectUnderstated { inst: *inst });
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// gate 5: the plan
// ---------------------------------------------------------------------------

fn verify_vectorization(
    ctx: &SppVerifyCtx,
    wctx: &WitnessContext,
    v: &crate::ir::pcssa::spp_adapter::VectorizationPlan,
) -> Result<(), SppVerifyError> {
    if v.width == 0 || v.lanes.is_empty() {
        return Err(SppVerifyError::MalformedPlan("degenerate vector plan".into()));
    }
    // Width must be one the capabilities sent with the request actually
    // support: ≤2 lanes is the SSE2 baseline, ≤4 needs AVX2, ≤8 needs
    // AVX-512, anything wider is not a machine width we can emit.
    let caps = ctx.request.cpu_caps;
    let supported = match v.width {
        0 => false,
        1 | 2 => true,
        3 | 4 => caps.avx2,
        5..=8 => caps.avx512,
        _ => false,
    };
    if !supported {
        return Err(SppVerifyError::UnsupportedVectorWidth(v.width));
    }

    // Loop-carried dependencies: every header φ must be an affine induction
    // variable the request declares with the stride the IR actually shows
    // (or a proven reassociable reduction).
    verify_loop_carried(ctx, &wctx)?;

    for lane in &v.lanes {
        verify_access_extent(ctx, wctx, lane, v.width, v.tail)?;
        verify_buffer_stability(ctx, wctx, lane)?;
    }
    Ok(())
}

/// Every header φ must be an affine IV (`φ = φ + k`, `k` an integer constant)
/// and the request must declare it with that exact stride and a domain range.
///
/// A non-affine loop-carried value is a **reduction**: vectorizing it
/// reassociates the operator, which the strict numeric contract forbids. It
/// is admitted only when the request's contract permits reassociation **and**
/// an established, independently re-derived `FPReassoc` proof covers the
/// reducing instruction (C5).
fn verify_loop_carried(ctx: &SppVerifyCtx, wctx: &WitnessContext) -> Result<(), SppVerifyError> {
    let header = ctx.request.header;
    let phis = ctx.func.phis.get(&header).cloned().unwrap_or_default();
    for phi in &phis {
        match affine_stride(ctx.func, phi) {
            Some(stride) => {
                match ctx.request.induction_vars.iter().find(|iv| iv.var == phi.result) {
                    Some(iv) if iv.stride == stride => {
                        // The request's base is a machine-code initialization
                        // operand, not mere metadata. Bind it to the unique
                        // constant entry operand of the PC-SSA header phi.
                        // A dynamic or ambiguous entry requires a separate
                        // guard/certificate and cannot enter this native tier.
                        if affine_initial(ctx.func, phi) != Some(iv.base) {
                            return Err(SppVerifyError::MalformedPlan(format!(
                                "induction variable {:?} base is not established by its header phi",
                                phi.result
                            )));
                        }
                        if index_range(ctx, phi.result).is_none() {
                            return Err(SppVerifyError::MissingFact {
                                what: "domain range for induction variable",
                                subject: phi.result.0,
                            });
                        }
                    }
                    Some(_) => {
                        return Err(SppVerifyError::MalformedPlan(format!(
                            "induction variable {:?} declared with a stride the IR does not show",
                            phi.result
                        )))
                    }
                    None => {
                        return Err(SppVerifyError::MalformedPlan(format!(
                            "loop-carried value {:?} is an affine IV but is not declared in the request",
                            phi.result
                        )))
                    }
                }
            }
            None => {
                if ctx.request.numeric_contract.no_reassoc {
                    return Err(SppVerifyError::LoopCarriedDependency { phi: phi.result });
                }
                // Relaxed profile: the reassociation must still be proven.
                let Some(inst) = reducing_inst(ctx.func, phi) else {
                    return Err(SppVerifyError::LoopCarriedDependency { phi: phi.result });
                };
                admit_fact(ctx, wctx, &Fact::FPReassoc(inst))?;
            }
        }
    }
    Ok(())
}

/// The reducing instruction behind a loop-carried φ: the `Add`/`Sub`/`Mul`
/// among its operands (the op whose reassociation the plan relies on).
fn reducing_inst(func: &PcssaFunction, phi: &crate::ir::pcssa::block::Phi) -> Option<InstId> {
    for operand in phi.operands.values() {
        let Some(inst) = def_inst_of(func, *operand) else { continue };
        match func.op(inst) {
            Some(PcOp::Add { .. }) | Some(PcOp::Sub { .. }) | Some(PcOp::Mul { .. }) => {
                return Some(inst)
            }
            _ => {}
        }
    }
    None
}

/// Unique, literal entry value of a two-predecessor counted induction phi.
/// The other operand must be an actual recurrence of this phi. This check
/// does not infer base from the SPP request or from runtime observations.
fn affine_initial(
    func: &PcssaFunction,
    phi: &crate::ir::pcssa::block::Phi,
) -> Option<i64> {
    if phi.operands.len() != 2 {
        return None;
    }
    let mut initial = None;
    let mut recurrences = 0usize;
    for operand in phi.operands.values() {
        let inst = def_inst_of(func, *operand)?;
        match func.op(inst)? {
            PcOp::Const { val: PcConst::Int(base) } => {
                if initial.replace(*base).is_some() {
                    return None;
                }
            }
            PcOp::Add { a, b } if *a == phi.result || *b == phi.result => {
                let step = if *a == phi.result { *b } else { *a };
                const_int(func, step)?;
                recurrences += 1;
            }
            PcOp::Sub { a, b } if *a == phi.result => {
                const_int(func, *b)?.checked_neg()?;
                recurrences += 1;
            }
            _ => return None,
        }
    }
    if recurrences == 1 { initial } else { None }
}

/// The stride `k` if `phi` is an affine induction variable (`φ + k` / `φ - k`
/// with integer constant `k`), else `None`.
fn affine_stride(func: &PcssaFunction, phi: &crate::ir::pcssa::block::Phi) -> Option<i64> {
    for operand in phi.operands.values() {
        let Some(inst) = def_inst_of(func, *operand) else { continue };
        let Some(op) = func.op(inst) else { continue };
        let k = match op {
            PcOp::Add { a, b } if *a == phi.result => const_int(func, *b),
            PcOp::Add { a, b } if *b == phi.result => const_int(func, *a),
            PcOp::Sub { a, b } if *a == phi.result => const_int(func, *b).and_then(i64::checked_neg),
            _ => None,
        };
        if let Some(k) = k {
            return Some(k);
        }
    }
    None
}

fn const_int(func: &PcssaFunction, v: ValueId) -> Option<i64> {
    let inst = def_inst_of(func, v)?;
    match func.op(inst)? {
        PcOp::Const { val: PcConst::Int(k) } => Some(*k),
        _ => None,
    }
}

/// The proven iteration range of an index value, from the request's domain.
fn index_range(ctx: &SppVerifyCtx, index: ValueId) -> Option<(i64, i64)> {
    ctx.request
        .domain
        .iter()
        .find(|(v, _)| *v == index)
        .map(|(_, r)| (r.lo, r.hi))
}

/// The stride of an index value (1 when it is not a declared induction
/// variable). Non-unit strides are conservatively rejected until PC-SSA
/// carries exact iteration counts and full affine access certificates.
fn index_stride(ctx: &SppVerifyCtx, index: ValueId) -> i64 {
    ctx.request
        .induction_vars
        .iter()
        .find(|iv| iv.var == index)
        .map(|iv| iv.stride)
        .unwrap_or(1)
}

/// Unit-stride vector footprint, computed without signed machine overflow.
/// A domain spanning more than i64::MAX iterations is not representable in
/// the current SPP tail contract and must fail closed rather than wrap.
fn checked_vector_extent(
    lo: i64,
    hi: i64,
    width: u32,
    tail: TailHandling,
) -> Result<Option<i64>, SppVerifyError> {
    if width == 0 || hi < lo {
        return Err(SppVerifyError::MalformedPlan("invalid vector width or index domain".into()));
    }
    let trip = i128::from(hi) - i128::from(lo) + 1;
    let trip_i64 = i64::try_from(trip).map_err(|_| {
        SppVerifyError::MalformedPlan("vector trip count exceeds i64 range".into())
    })?;
    let lanes = i128::from(width);
    if trip % lanes != 0 && tail == TailHandling::None {
        return Err(SppVerifyError::IncompleteTail { trip: trip_i64, width });
    }
    let vec_elements = (trip / lanes) * lanes;
    if vec_elements == 0 {
        return Ok(None);
    }
    let end = i128::from(lo) + vec_elements - 1;
    let end = i64::try_from(end).map_err(|_| {
        SppVerifyError::MalformedPlan("vector access extent exceeds i64 range".into())
    })?;
    Ok(Some(end))
}

/// Extent + tail check for one vectorized lane.
///
/// Only unit-stride domains are admitted until precise non-unit access
/// relations and trip-count certificates are implemented. The last vector
/// lane must be inside both independently proven facts and known buffer size.
fn verify_access_extent(
    ctx: &SppVerifyCtx,
    wctx: &WitnessContext,
    lane: &MemoryAccess,
    width: u32,
    tail: TailHandling,
) -> Result<(), SppVerifyError> {
    let stride = index_stride(ctx, lane.index);
    if stride != 1 {
        return Err(SppVerifyError::MalformedPlan(format!(
            "non-unit stride {} for index {:?} lacks an affine footprint certificate",
            stride, lane.index
        )));
    }
    let Some((lo, hi)) = index_range(ctx, lane.index) else {
        return Err(SppVerifyError::MissingFact {
            what: "domain range for vectorized index",
            subject: lane.index.0,
        });
    };
    let Some(needed_hi) = checked_vector_extent(lo, hi, width, tail)? else {
        // No SIMD iterations: the declared scalar tail is responsible.
        return Ok(());
    };

    require_witnessed_fact(ctx, wctx, Fact::ExactInteger(lane.index))?;
    let proven = proven_index_bounds(ctx, wctx, lane.index)?;
    let (proven_lo, proven_hi) = proven.ok_or_else(|| SppVerifyError::MissingFact {
        what: "IntRange/InBounds for vectorized index",
        subject: lane.index.0,
    })?;
    if proven_lo > lo || proven_hi < needed_hi {
        return Err(SppVerifyError::ExtentOutOfBounds { index: lane.index, proven_hi, needed_hi });
    }

    if let Some(buf) = ctx.request.buffers.iter().find(|b| b.id == lane.buffer) {
        if let Some(len) = buf.len {
            if i128::from(needed_hi) >= i128::from(len) {
                let proven_hi = i64::try_from(len.saturating_sub(1)).unwrap_or(i64::MAX);
                return Err(SppVerifyError::ExtentOutOfBounds {
                    index: lane.index, proven_hi, needed_hi,
                });
            }
        }
    }
    Ok(())
}

/// Memory stability: `NonNull` always, `StableBacking` when the buffer is
/// detachable, and a known element type (the vector width is in elements).
fn verify_buffer_stability(
    ctx: &SppVerifyCtx,
    wctx: &WitnessContext,
    lane: &MemoryAccess,
) -> Result<(), SppVerifyError> {
    let Some(buf) = ctx.request.buffers.iter().find(|b| b.id == lane.buffer) else {
        return Err(SppVerifyError::StaleSubject { what: "lane buffer", id: lane.buffer.0 });
    };
    if buf.elem == crate::ir::pcssa::spp_adapter::TypeTag::Unknown {
        return Err(SppVerifyError::MalformedPlan(format!(
            "buffer {:?} has no proven element type",
            lane.buffer
        )));
    }
    // A request's element width and detachability are assertions, not
    // evidence. Re-derive them from the IR, independently of the producer.
    // A dominating typed-array kind guard must agree with the claimed kind.
    let mut observed_kind = None;
    for (&inst, op) in &ctx.func.insts {
        if let PcOp::TypedArrayKind { arr, kind } = op {
            // PC-SSA may represent the typed view as the guard's input
            // (`arr`) or as its SSA result; both carry the same kind fact.
            let bound_subject = *arr == lane.array
                || matches!(ctx.func.value_defs.get(&lane.array),
                    Some(ValueDefinition::Instruction(def)) if *def == inst);
            if !bound_subject || !inst_block(ctx.func, inst)
                .is_some_and(|b| wctx.dominators.dominates(b, ctx.request.header)) {
                continue;
            }
            // PC-SSA currently emits both canonical constructor strings
            // (Float64Array) and compact IR tags (F64) in established guards.
            // Only explicit, width-known spellings are admitted.
            let tag = match kind.as_ref() {
                "F64" => crate::ir::pcssa::spp_adapter::TypeTag::F64,
                "I32" => crate::ir::pcssa::spp_adapter::TypeTag::I32,
                "U32" => crate::ir::pcssa::spp_adapter::TypeTag::U32,
                "I64" => crate::ir::pcssa::spp_adapter::TypeTag::I64,
                _ => crate::ir::pcssa::spp_adapter::element_type_tag(kind),
            };
            if let Some(prev) = observed_kind {
                if prev != tag {
                    return Err(SppVerifyError::MalformedPlan("conflicting dominating element kinds".into()));
                }
            }
            observed_kind = Some(tag);
        }
    }
    if observed_kind != Some(buf.elem) {
        return Err(SppVerifyError::MalformedPlan(
            "buffer element kind differs from dominating typed-array guard".into(),
        ));
    }
    if !buf.detachable && independent_backing_may_detach(ctx.func, lane.array) {
        return Err(SppVerifyError::MalformedPlan(
            "claimed stable backing can detach through JavaScript re-entry".into(),
        ));
    }
    require_witnessed_fact(ctx, wctx, Fact::NonNull(lane.array))?;
    if buf.detachable {
        require_witnessed_fact(ctx, wctx, Fact::StableBacking(lane.array))?;
    }
    Ok(())
}

/// Independent re-derivation of the producer's conservative detach check.
/// Without P0 lease-based exclusion this is only a compiler-side fact; the
/// native lowering must still acquire the actual BackingLease before effects.
fn independent_backing_may_detach(func: &PcssaFunction, arr: ValueId) -> bool {
    if !matches!(def_inst_of(func, arr).and_then(|id| func.op(id)),
        Some(PcOp::AllocArray { .. }) | Some(PcOp::TypedArrayKind { .. })) {
        return true;
    }
    func.insts.values().any(|op| matches!(op,
        PcOp::Call { .. } | PcOp::GetProp { .. } | PcOp::SetProp { .. }
        | PcOp::LoadElem { .. } | PcOp::StoreElem { .. }
        | PcOp::ArrayLength { .. } | PcOp::Other))
}

/// P3 safety preflight: before any loop-wide vector/parallel transform,
/// independently require a complete per-access inventory and prove that no
/// write can conflict with another iteration. Until affine certificates are
/// carried through PC-SSA -> SPP -> MSSA, only the one-dimensional unit-step
/// typed-array case is admitted. A same-array pair with the SAME induction
/// index is safe across distinct iterations (but ordered within each
/// iteration); distinct arrays must have a witnessed NoAlias proof. This
/// intentionally declines interleaved writes pending the P1/P2 proof chain.
/// The legacy vector/parallel codegen enumerates one contiguous IV for ALL
/// memory lanes. General affine PC-SSA discovery must not silently upgrade
/// to native permission: this structural preflight is intentionally stricter
/// than the mathematical 1D–4D dependence-certificate producer.
fn legacy_native_single_iv_indexes(
    domain: &[(ValueId, RangeProof)],
    induction_vars: &[AffineRelation],
    accesses: &[MemoryAccess],
    header_phis: Option<&[crate::ir::pcssa::block::Phi]>,
) -> bool {
    if domain.len() != 1 || induction_vars.len() != 1 {
        return false;
    }
    let iv = &induction_vars[0];
    domain[0].0 == iv.var
        && iv.stride == 1
        && accesses.iter().all(|access| access.index == iv.var)
        && header_phis
            .is_some_and(|phis| phis.iter().any(|phi| phi.result == iv.var))
}

/// Reconstruct the exact legacy one-block counted-loop domain from the
/// source header comparison and backedge. A producer-supplied range is NOT
/// a substitute for this check: a narrower range could silently omit
/// iterations, and a wider range could access memory after the JS loop exits.
///
/// More complex CFGs must take the separately certified general native path.
fn verify_legacy_native_loop_header(ctx: &SppVerifyCtx) -> Result<(), SppVerifyError> {
    const SAFE: i128 = 9_007_199_254_740_991;
    let refuse = || SppVerifyError::MalformedPlan(
        "legacy native entry requires an independently matched source loop header, bounds and backedge".into()
    );
    let header = ctx.request.header;
    let iv = &ctx.request.induction_vars[0];
    let (domain_var, claimed_range) = ctx.request.domain[0];
    let Some(Terminator::CondBranch { cond, then, r#else }) =
        ctx.func.terminators.get(&header)
    else { return Err(refuse()); };
    // The supported baseline kernel has exactly one body/latch block.
    // The scheduling region may include the header or just the body, but
    // never an extra guest-executable block. Refuse early exits, reversed
    // guards and larger CFGs until independently certified.
    if !ctx.region_blocks.contains(then)
        || ctx.region_blocks.iter().any(|b| *b != header && *b != *then)
        || ctx.region_blocks.contains(r#else)
        || then == r#else
        || !matches!(
            ctx.func.terminators.get(then),
            Some(Terminator::Jump { target }) if *target == header
        )
    {
        return Err(refuse());
    }
    let guard_inst = def_inst_of(ctx.func, *cond).ok_or_else(refuse)?;
    // A comparison defined after the header, or in an unrelated block,
    // cannot be the condition that governs entering this loop.
    if inst_block(ctx.func, guard_inst) != Some(header) {
        return Err(refuse());
    }
    let guard_op = ctx.func.op(guard_inst).ok_or_else(refuse)?;
    let (bound_var, inclusive) = match guard_op {
        PcOp::Lt { a, b } if *a == domain_var => (*b, false),
        PcOp::Le { a, b } if *a == domain_var => (*b, true),
        PcOp::Gt { a, b } if *b == domain_var => (*a, false),
        PcOp::Ge { a, b } if *b == domain_var => (*a, true),
        _ => return Err(refuse()),
    };
    let bound_inst = def_inst_of(ctx.func, bound_var).ok_or_else(refuse)?;
    let bound_block = inst_block(ctx.func, bound_inst).ok_or_else(refuse)?;
    let doms = dominator_tree(ctx.func);
    if !doms.dominates(bound_block, header) {
        return Err(refuse());
    }
    // The header is allowed to define its own literal bound, but only
    // BEFORE the comparison. Later SSA definitions may not be hoisted
    // backwards across the guest condition.
    if bound_block == header {
        let ops = ctx.func.block_insts(header);
        let bound_pos = ops.iter().position(|inst| *inst == bound_inst).ok_or_else(refuse)?;
        let guard_pos = ops.iter().position(|inst| *inst == guard_inst).ok_or_else(refuse)?;
        if bound_pos >= guard_pos {
            return Err(refuse());
        }
    }
    let bound = i128::from(const_int(ctx.func, bound_var).ok_or_else(refuse)?);
    let last = bound - if inclusive { 0 } else { 1 };
    let initial = i128::from(iv.base);
    // The checked exit update must also be a JS safe integer.
    if last < initial
        || !(-SAFE..=SAFE).contains(&initial)
        || !(-SAFE..=SAFE).contains(&last)
        || last + 1 > SAFE
        || i128::from(claimed_range.lo) != initial
        || i128::from(claimed_range.hi) != last
    {
        return Err(refuse());
    }
    // A recurrence in the header/entry or another unreachable block is
    // not a backedge update. Require its actual instruction in the unique
    // body block, which unconditionally jumps back to the checked header.
    let phi = ctx.func.phis.get(&header)
        .and_then(|phis| phis.iter().find(|phi| phi.result == iv.var))
        .ok_or_else(refuse)?;
    // The literal entry value must exist before reaching the loop header.
    // A constant created by the body cannot serve as a back-edge-external
    // initial input, even if its numerical payload happens to match.
    let base_is_dominating = phi.operands.values().any(|value| {
        const_int(ctx.func, *value) == Some(iv.base)
            && def_inst_of(ctx.func, *value)
                .and_then(|inst| inst_block(ctx.func, inst))
                .is_some_and(|block| block != header && doms.dominates(block, header))
    });
    if !base_is_dominating {
        return Err(refuse());
    }
    let update = phi.operands.values().filter_map(|v| def_inst_of(ctx.func, *v))
        .find(|inst| matches!(ctx.func.op(*inst),
            Some(PcOp::Add { a, b }) if *a == iv.var || *b == iv.var
        ) || matches!(ctx.func.op(*inst),
            Some(PcOp::Sub { a, .. }) if *a == iv.var
        )).ok_or_else(refuse)?;
    if !ctx.func.block_insts(*then).contains(&update) {
        return Err(refuse());
    }
    Ok(())
}

fn verify_complete_cross_iteration_safety(
    ctx: &SppVerifyCtx,
    wctx: &WitnessContext,
) -> Result<(), SppVerifyError> {
    // SPP may discover multi-axis regions, but the legacy vector/parallel
    // plan has no independently replayed affine source or BackingLease
    // certificate. Decline even read-only regions whose indices differ.
    if !legacy_native_single_iv_indexes(
        &ctx.request.domain,
        &ctx.request.induction_vars,
        &ctx.request.accesses,
        ctx.func.phis.get(&ctx.request.header).map(Vec::as_slice),
    ) {
        return Err(SppVerifyError::MalformedPlan(
            "legacy native plan requires one unit-step header IV for every access; general affine regions need independent source-bound certificates".into(),
        ));
    }
    verify_legacy_native_loop_header(ctx)?;
    if ctx.result.schedule.is_none() {
        return Err(SppVerifyError::MalformedPlan(
            "native loop proposal lacks a complete instruction schedule".into(),
        ));
    }
    if let Some(v) = &ctx.result.vectorization {
        let mut expected = ctx.request.accesses.clone();
        let mut declared = v.lanes.clone();
        let key = |a: &MemoryAccess| (a.buffer.0, a.array.0, a.index.0, a.write);
        expected.sort_by_key(key);
        declared.sort_by_key(key);
        if expected != declared {
            return Err(SppVerifyError::MalformedPlan(
                "vector lanes omit or duplicate a typed-array access".into(),
            ));
        }
    } else {
        // A parallel-only plan must still reject reductions and any other
        // unproven loop-carried state: vectorization cannot be its proxy.
        verify_loop_carried(ctx, wctx)?;
        // Even without SIMD, parallel chunks need exact access bounds and
        // stable storage before any worker can touch the backing.
        for lane in &ctx.request.accesses {
            verify_access_extent(ctx, wctx, lane, 1, TailHandling::None)?;
            verify_buffer_stability(ctx, wctx, lane)?;
        }
    }
    let accesses = &ctx.request.accesses;
    if accesses.is_empty() {
        return Err(SppVerifyError::MalformedPlan(
            "loop-wide transform has no typed-array access inventory".into(),
        ));
    }
    // Do not parallelize callbacks, property getters, generic memory or
    // allocation. Until a separate effect certificate exists, permit only
    // typed-array operations and explicitly modeled pure numeric/control ops.
    for inst in region_insts(ctx) {
        let safe_op = matches!(ctx.func.op(inst),
            Some(PcOp::Const { .. } | PcOp::Param { .. }
                | PcOp::Add { .. } | PcOp::Sub { .. } | PcOp::Mul { .. }
                | PcOp::Div { .. } | PcOp::Mod { .. } | PcOp::Neg { .. }
                | PcOp::CheckedAdd { .. } | PcOp::CheckedMul { .. }
                | PcOp::Eq { .. } | PcOp::Ne { .. } | PcOp::Lt { .. }
                | PcOp::Le { .. } | PcOp::Gt { .. } | PcOp::Ge { .. }
                | PcOp::TypedArrayLoad { .. } | PcOp::TypedArrayStore { .. }
                | PcOp::Jump { .. } | PcOp::Branch { .. }));
        let e = refined_effect(ctx, wctx, inst);
        if !safe_op || e.may_call_user_code || e.may_allocate || e.may_safepoint || e.may_throw {
            return Err(SppVerifyError::MalformedPlan(
                "unproven JavaScript effect in proposed native loop".into(),
            ));
        }
    }
    // One independent induction variable with a unit step is the only
    // supported write-index certificate. Non-affine, shifted, multidimensional
    // or constant write indices are deliberately refused for now.
    for write in accesses.iter().filter(|a| a.write) {
        if ctx.request.domain.len() != 1 || ctx.request.induction_vars.len() != 1
            || ctx.request.domain[0].0 != write.index
            || ctx.request.induction_vars[0].var != write.index
            || ctx.request.induction_vars[0].stride != 1
            || !ctx.func.phis.get(&ctx.request.header)
                .is_some_and(|phis| phis.iter().any(|p| p.result == write.index))
        {
            return Err(SppVerifyError::MalformedPlan(
                "write index lacks a certified single-IV unit-step relation".into(),
            ));
        }
    }
    for (i, a) in accesses.iter().enumerate() {
        for b in &accesses[i + 1..] {
            if !a.write && !b.write { continue; }
            if a.array == b.array {
                if a.index != b.index {
                    return Err(SppVerifyError::DependencyViolation { a: a.array, b: b.array });
                }
                // Both use the same unit-step IV: iterations have disjoint
                // element indices; in-iteration instruction order is retained.
                continue;
            }
            // Synthetic BufferIds are *not* actual storage identities:
            // different TypedArray values may alias the same ArrayBuffer.
            // Require a live, re-derived NoAlias fact that is explicitly
            // bound to this candidate's required-fact and witness sets.
            let no_alias = [Fact::NoAlias(a.array, b.array), Fact::NoAlias(b.array, a.array)]
                .iter().any(|want| {
                    find_established(ctx.established, want).is_some_and(|(id, _)| {
                        let wire = FactId::from(*id);
                        ctx.result.required_facts.contains(&wire)
                            && ctx.result.witnesses.iter().any(|w| w.fact == wire)
                            && admit_fact(ctx, wctx, want).is_ok()
                    })
                });
            if !no_alias {
                return Err(SppVerifyError::MissingFact {
                    what: "witnessed NoAlias for cross-iteration memory accesses",
                    subject: a.array.0,
                });
            }
        }
    }
    Ok(())
}

/// `Independent` claims need proof: same array + a write is never independent;
/// different arrays need an established, re-derived `NoAlias` fact.
fn verify_relations(ctx: &SppVerifyCtx, wctx: &WitnessContext) -> Result<(), SppVerifyError> {
    for r in &ctx.result.transformed_relations {
        if r.kind != RelationKind::Independent {
            continue; // claiming a dependency is conservative
        }
        if r.a.array == r.b.array {
            if r.a.write || r.b.write {
                return Err(SppVerifyError::DependencyViolation { a: r.a.array, b: r.b.array });
            }
        } else {
            require_witnessed_fact(ctx, wctx, Fact::NoAlias(r.a.array, r.b.array))?;
        }
    }
    Ok(())
}

/// A schedule must be a permutation of the region's instructions, must not
/// invert a non-commuting pair, and must not move a use before its
/// definition (SSA respect — an effect check alone cannot see data flow).
fn verify_schedule(
    ctx: &SppVerifyCtx,
    wctx: &WitnessContext,
    s: &crate::ir::pcssa::spp_adapter::Schedule,
) -> Result<(), SppVerifyError> {
    let region = region_insts(ctx);
    if s.order.len() != region.len() {
        return Err(SppVerifyError::ScheduleNotPermutation { inst: s.order.first().copied().unwrap_or(InstId(0)) });
    }
    let mut seen: HashSet<InstId> = HashSet::new();
    for i in &s.order {
        if !region.contains(i) || !seen.insert(*i) {
            return Err(SppVerifyError::ScheduleNotPermutation { inst: *i });
        }
    }
    let pos = |i: InstId| region.iter().position(|x| *x == i);
    for i in 0..s.order.len() {
        for j in (i + 1)..s.order.len() {
            let (a, b) = (s.order[i], s.order[j]);
            let (Some(oa), Some(ob)) = (pos(a), pos(b)) else {
                return Err(SppVerifyError::ScheduleNotPermutation { inst: a });
            };
            // `a` now runs before `b`; if the original order was the opposite
            // and the pair does not commute, the reorder is unsound.
            if oa > ob {
                let ea = refined_effect(ctx, wctx, a);
                let eb = refined_effect(ctx, wctx, b);
                if !can_commute(&ea, &eb) && !footprints_admit_reorder(ctx, wctx, a, b, &ea, &eb) {
                    return Err(SppVerifyError::UnsafeReorder { before: a, after: b });
                }
            }
        }
    }
    // SSA respect: no instruction may run before the definition of a value it
    // reads. A definition *inside* the region must be scheduled earlier; a
    // definition *outside* the region is available at region entry only if
    // its block dominates the region's entry (the loop header) — that is the
    // usual loop-pre-header obligation, checked here rather than assumed.
    let new_pos: HashMap<InstId, usize> =
        s.order.iter().enumerate().map(|(p, i)| (*i, p)).collect();
    for (j, inst) in s.order.iter().enumerate() {
        let Some(op) = ctx.func.op(*inst) else { continue };
        for v in op_reads(op) {
            let Some(def) = def_inst_of(ctx.func, v) else { continue };
            if region.contains(&def) {
                match new_pos.get(&def) {
                    Some(p) if *p < j => {}
                    _ => {
                        return Err(SppVerifyError::UnsafeReorder { before: def, after: *inst })
                    }
                }
            } else {
                // Out-of-region definition: it must dominate the region entry.
                let dom = value_block(ctx.func, v)
                    .is_some_and(|b| wctx.dominators.dominates(b, ctx.request.header));
                if !dom {
                    return Err(SppVerifyError::UnsafeReorder { before: def, after: *inst });
                }
            }
        }
    }
    Ok(())
}

/// DORADD Phase 1: may a pair the coarse location rule refuses still be
/// reordered, because both instructions carry *verified* footprints that
/// prove the write set disjoint from the read set?
///
/// The footprint relation speaks only about memory regions, so the
/// effect clauses the coarse rule also checks (GC, observable, throw,
/// atomics) must be clean independently — a relaxation may never weaken
/// those. The disjointness itself is witnessed: same-base disjoint
/// intervals / key sets, or different bases covered by an admitted
/// `NoAlias` (re-checked here through the witness checker, never taken
/// from the request).
fn footprints_admit_reorder(
    ctx: &SppVerifyCtx,
    wctx: &WitnessContext,
    a: InstId,
    b: InstId,
    ea: &EffectSummary,
    eb: &EffectSummary,
) -> bool {
    let Some(table) = ctx.footprints else {
        return false; // no table supplied: the coarse relation stands
    };
    let (Some(fa), Some(fb)) = (table.get(a), table.get(b)) else {
        return false; // an uncomputed footprint proves nothing
    };
    if fa.is_unknown() || fb.is_unknown() {
        return false;
    }
    // The effect clauses, re-checked.
    for e in [ea, eb] {
        if e.may_gc() || e.is_observable() || e.may_throw || e.atomic_ordering.is_some() {
            return false;
        }
    }
    let no_alias = |x: ValueId, y: ValueId| check_no_alias(&Fact::NoAlias(x, y), wctx).is_ok();
    // `a` now runs before `b`: b's writes must not reach a's reads, a's
    // writes must not reach b's reads, and the two write sets must be
    // disjoint (the WAW clause of the Phase-0 commute rule).
    !fa.write_kills_read(fb, &no_alias)
        && !fb.write_kills_read(fa, &no_alias)
        && !fa
            .writes
            .iter()
            .any(|w| fb.writes.iter().any(|v| w.overlaps(v, &no_alias)))
}

/// Every value an op reads (exhaustive over `PcOp`; the match has no catch-all
/// so a new variant cannot silently escape the SSA-respect check).
fn op_reads(op: &PcOp) -> Vec<ValueId> {
    match op {
        PcOp::Const { .. } | PcOp::Param { .. } | PcOp::Jump { .. } | PcOp::Other => vec![],
        PcOp::Add { a, b }
        | PcOp::Sub { a, b }
        | PcOp::Mul { a, b }
        | PcOp::Div { a, b }
        | PcOp::Mod { a, b }
        | PcOp::CheckedAdd { a, b }
        | PcOp::CheckedMul { a, b }
        | PcOp::Eq { a, b }
        | PcOp::Ne { a, b }
        | PcOp::Lt { a, b }
        | PcOp::Le { a, b }
        | PcOp::Gt { a, b }
        | PcOp::Ge { a, b }
        | PcOp::LoadElem { arr: a, idx: b }
        | PcOp::TypedArrayLoad { arr: a, idx: b }
        | PcOp::GetProp { obj: a, key: b } => vec![*a, *b],
        PcOp::Neg { a } | PcOp::Load { addr: a, .. } | PcOp::Alloc { size: a }
        | PcOp::AllocArray { len: a } | PcOp::ArrayLength { arr: a }
        | PcOp::TypedArrayKind { arr: a, .. } | PcOp::Branch { cond: a, .. }
        | PcOp::Throw { val: a } => vec![*a],
        PcOp::Store { addr, val, .. } => vec![*addr, *val],
        PcOp::StoreElem { arr, idx, val } => vec![*arr, *idx, *val],
        PcOp::TypedArrayStore { arr, idx, val } => vec![*arr, *idx, *val],
        PcOp::SetProp { obj, key, val } => vec![*obj, *key, *val],
        PcOp::Phi { operands } => operands.clone(),
        PcOp::Return { val } => val.iter().copied().collect(),
        PcOp::Call { callee, args } => {
            let mut v = vec![*callee];
            v.extend(args.iter().copied());
            v
        }
    }
}

fn verify_numeric_claims(ctx: &SppVerifyCtx) -> Result<(), SppVerifyError> {
    let nc = &ctx.request.numeric_contract;
    let claims = |key: &str| {
        ctx.result
            .metadata
            .get(key)
            .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "true" | "1" | "yes"))
            .unwrap_or(false)
    };
    if nc.no_reassoc && claims("reassociated") {
        return Err(SppVerifyError::NumericContractViolation("reassociated".into()));
    }
    if nc.no_fma_contraction && claims("fma_contracted") {
        return Err(SppVerifyError::NumericContractViolation("fma_contracted".into()));
    }
    if nc.strict_fp && claims("relaxed_fp") {
        return Err(SppVerifyError::NumericContractViolation("relaxed_fp".into()));
    }
    Ok(())
}

fn verify_budgets(ctx: &SppVerifyCtx) -> Result<(), SppVerifyError> {
    if let Some(u) = &ctx.result.unroll_tile {
        if u.unroll > ctx.request.budgets.max_unroll {
            return Err(SppVerifyError::BudgetExceeded(format!(
                "unroll {} exceeds budget {}",
                u.unroll, ctx.request.budgets.max_unroll
            )));
        }
    }
    if let Some(p) = &ctx.result.parallel {
        if p.chunks == 0 {
            return Err(SppVerifyError::BudgetExceeded("zero parallel chunks".into()));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// fact lookup / independent re-derivation
// ---------------------------------------------------------------------------

/// Find an established fact structurally equal to `want`, deterministically
/// (smallest FactId first). Returns the wire ID together with the fact.
fn find_established<'a>(
    established: &'a HashMap<GrammarFactId, Fact>,
    want: &Fact,
) -> Option<(&'a GrammarFactId, &'a Fact)> {
    let mut hits: Vec<(&GrammarFactId, &Fact)> = established
        .iter()
        .filter(|(_, f)| *f == want)
        .map(|(k, f)| (k, f))
        .collect();
    hits.sort_by_key(|(k, _)| **k);
    hits.into_iter().next()
}

/// Which tier of independent evidence a fact family needs.
///
/// * **Value facts** describe an SSA *value*. SSA values are immutable, so a
///   fact established at a value's definition holds at every use it
///   dominates — dominance is the independent check. The per-family witness
///   checkers are deliberately conservative (they re-derive constants and
///   simple defs only), so `NotWitnessed` on a φ-node induction variable
///   means "not re-derivable from the op alone", **not** "false".
/// * **Memory facts** describe memory or instructions, which *can* be
///   invalidated between definition and use. Their witness checkers already
///   scan the whole function for invalidators (calls, stores, re-entry), so
///   `NotWitnessed` there means the IR cannot support the claim: reject.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FactTier {
    Value,
    Memory,
}

fn fact_tier(fact: &Fact) -> FactTier {
    match fact {
        Fact::StableBacking(_)
        | Fact::NoAlias(..)
        | Fact::MemoryDependenceFree(_)
        | Fact::FPReassoc(_) => FactTier::Memory,
        _ => FactTier::Value,
    }
}

/// Admit one fact the plan relies on. Three independent steps, in order:
///
/// 1. **Established** — the fact must be in JX-IR's established set (SPP may
///    only rely on proofs it was given; the adapter never fabricates one).
/// 2. **Not contradicted** — the per-family witness checker must not report
///    `Contradicted`/`Malformed` (the IR actively disproves the claim).
/// 3. **Re-derived or dominated** — either the checker fully re-derives the
///    fact from the IR, or (value facts only) the subject is defined in a
///    block dominating the loop region, which is all SSA immutability needs.
///
/// Anything else fails closed: the transform is discarded.
///
/// `InBounds` additionally gets a **local half-open re-derivation** here
/// (F3). The grammar is `value ∈ [lo, hi)` — *exclusive* `hi` — and the
/// emitter traps on the unsigned `index >= length`, so a payload whose
/// exclusive end is reached by the subject is the trap, not a proof. The
/// per-family witness checker is not the only reader of this payload, and a
/// lenient reading there must not become a licence here: this gate re-derives
/// the containment itself instead of trusting it.
fn admit_fact(ctx: &SppVerifyCtx, wctx: &WitnessContext, want: &Fact) -> Result<(), SppVerifyError> {
    let subject = want.subject_value().map(|v| v.0).unwrap_or(0);
    let Some((gid, fact)) = find_established(ctx.established, want) else {
        return Err(SppVerifyError::MissingFact { what: fact_what(want), subject });
    };
    let wire = FactId::from(*gid);
    if let Fact::InBounds(v, lo, hi) = fact {
        admit_in_bounds_half_open(wctx, wire, *v, *lo, *hi)?;
    }
    match check_fact(fact, wctx) {
        Ok(()) => Ok(()),
        Err(WitnessError::Contradicted { by, .. }) => {
            Err(SppVerifyError::WitnessRejected { fact: wire, reason: by })
        }
        Err(WitnessError::Malformed { reason, .. }) => {
            Err(SppVerifyError::WitnessRejected { fact: wire, reason })
        }
        Err(WitnessError::NotWitnessed { .. }) => match fact_tier(fact) {
            FactTier::Memory => Err(SppVerifyError::WitnessRejected {
                fact: wire,
                reason: "memory fact is not re-derivable from the IR".into(),
            }),
            FactTier::Value => {
                // SSA immutability: the fact holds at every use its subject
                // dominates. The region's entry is the loop header.
                let doms = wctx.dominators;
                let dominated = want
                    .subject_value()
                    .map(|v| value_block(ctx.func, v))
                    .flatten()
                    .is_some_and(|b| doms.dominates(b, ctx.request.header));
                if dominated {
                    Ok(())
                } else {
                    Err(SppVerifyError::WitnessRejected {
                        fact: wire,
                        reason: "subject does not dominate the vectorized region".into(),
                    })
                }
            }
        },
    }
}

/// The plan may only rely on facts that are established **and** independently
/// re-derivable from the IR.
fn require_witnessed_fact(
    ctx: &SppVerifyCtx,
    wctx: &WitnessContext,
    want: Fact,
) -> Result<(), SppVerifyError> {
    admit_fact(ctx, wctx, &want)
}

fn fact_what(fact: &Fact) -> &'static str {
    match fact {
        Fact::NonNull(_) => "NonNull",
        Fact::ValueType(..) => "ValueType",
        Fact::ExactInteger(_) => "ExactInteger",
        Fact::IntRange(..) => "IntRange",
        Fact::ShapeFact(..) => "ShapeFact",
        Fact::OwnDataProperty(..) => "OwnDataProperty",
        Fact::PrototypeFact(..) => "PrototypeFact",
        Fact::InBounds(..) => "InBounds",
        Fact::StableBacking(_) => "StableBacking",
        Fact::NoAlias(..) => "NoAlias",
        Fact::NoEscape(_) => "NoEscape",
        Fact::NoCapture(_) => "NoCapture",
        Fact::IdentityPreserved(_) => "IdentityPreserved",
        Fact::MemoryDependenceFree(_) => "MemoryDependenceFree",
        Fact::CallTarget(..) => "CallTarget",
        Fact::Aligned(..) => "Aligned",
        Fact::FPReassoc(_) => "FPReassoc",
    }
}

/// Local half-open re-derivation of one `InBounds(v, lo, hi)` payload (F3).
///
/// The grammar is `value ∈ [lo, hi)` — **exclusive** `hi` — and the emitter
/// traps on the unsigned `index >= length`. Two things must therefore hold
/// before this fact can license a vectorized access:
///
/// 1. **Non-empty payload** — `lo < hi`. `lo == hi` claims `v ∈ [lo, lo)`,
///    the empty set: it proves nothing, and a lenient reader would treat it
///    as "every index is fine".
/// 2. **Constant subject strictly inside** — when `v` is an integer constant
///    `c`, `c ∈ [lo, hi)` must hold, i.e. `lo <= c < hi`. `c == hi` is the
///    forged boundary claim (`InBounds(v, 0, len)` with `v == len`): it is
///    exactly the `index >= length` trap the emitter emits, so it must be
///    rejected here rather than trusted from the per-family checker.
///
/// Non-constant subjects are left to the per-family witness checker and the
/// dominance rule; this gate only refuses the payload-level forgeries it can
/// see on its own.
fn admit_in_bounds_half_open(
    wctx: &WitnessContext,
    wire: FactId,
    v: ValueId,
    lo: u64,
    hi: u64,
) -> Result<(), SppVerifyError> {
    if lo >= hi {
        return Err(SppVerifyError::WitnessRejected {
            fact: wire,
            reason: format!(
                "InBounds payload [{}, {}) is empty: an exclusive interval with lo == hi proves nothing",
                lo, hi
            ),
        });
    }
    if let Some(c) = const_int(wctx.func, v) {
        let inside = c >= 0 && (c as u64) >= lo && (c as u64) < hi;
        if !inside {
            return Err(SppVerifyError::WitnessRejected {
                fact: wire,
                reason: format!(
                    "constant index {} is not inside the half-open payload [{}, {})",
                    c, lo, hi
                ),
            });
        }
    }
    Ok(())
}

/// Intersect the proven index bounds: `IntRange` (inclusive) ∩ `InBounds`
/// (`[lo, hi)` normalized to inclusive). `None` when nothing is proven.
///
/// Each contributing fact must itself pass [`admit_fact`] — an established
/// but contradicted bound is a rejection, not a narrower interval.
fn proven_index_bounds(
    ctx: &SppVerifyCtx,
    wctx: &WitnessContext,
    index: ValueId,
) -> Result<Option<(i64, i64)>, SppVerifyError> {
    let mut lo = i64::MIN;
    let mut hi = i64::MAX;
    let mut any = false;
    // Structural match by family + subject over the established set.
    let mut hits: Vec<&Fact> = ctx
        .established
        .values()
        .filter(|f| match f {
            Fact::IntRange(v, ..) | Fact::InBounds(v, ..) => *v == index,
            _ => false,
        })
        .collect();
    hits.sort_by_key(|f| fact_sort_key(f));
    for fact in hits {
        admit_fact(ctx, wctx, fact)?;
        match fact {
            Fact::IntRange(_, a, b) => {
                lo = lo.max(*a);
                hi = hi.min(*b);
                any = true;
            }
            Fact::InBounds(_, a, b) => {
                // [a, b) → inclusive [a, b-1]
                lo = lo.max(*a as i64);
                hi = hi.min((*b as i64).saturating_sub(1));
                any = true;
            }
            _ => {}
        }
    }
    Ok(if any { Some((lo, hi)) } else { None })
}

/// Deterministic ordering key for facts (family tag, then payload).
fn fact_sort_key(f: &Fact) -> (u8, i64, i64) {
    match f {
        Fact::IntRange(_, a, b) => (0, *a, *b),
        Fact::InBounds(_, a, b) => (1, *a as i64, *b as i64),
        _ => (2, 0, 0),
    }
}

// ---------------------------------------------------------------------------
// effect re-derivation
// ---------------------------------------------------------------------------

/// The *generic* effect of an op, before any fact refinement. Fail-closed:
/// unmodeled ops read/write everything and may call user code.
fn generic_effect(op: &PcOp) -> EffectSummary {
    let mut e = EffectSummary::pure();
    match op {
        PcOp::Const { .. } | PcOp::Param { .. } | PcOp::Phi { .. } | PcOp::TypedArrayKind { .. } => {}
        PcOp::Branch { .. } | PcOp::Jump { .. } | PcOp::Return { .. } => {}
        PcOp::Add { .. }
        | PcOp::Sub { .. }
        | PcOp::Mul { .. }
        | PcOp::Div { .. }
        | PcOp::Mod { .. }
        | PcOp::Neg { .. }
        | PcOp::Eq { .. }
        | PcOp::Ne { .. }
        | PcOp::Lt { .. }
        | PcOp::Le { .. }
        | PcOp::Gt { .. }
        | PcOp::Ge { .. } => {}
        // Checked variants trap on overflow.
        PcOp::CheckedAdd { .. } | PcOp::CheckedMul { .. } => e.may_throw = true,
        PcOp::Load { .. } => {
            e.reads.insert(Location::Top);
        }
        PcOp::Store { .. } => {
            e.reads.insert(Location::Top);
            e.writes.insert(Location::Top);
        }
        PcOp::Alloc { .. } | PcOp::AllocArray { .. } => e.may_allocate = true,
        PcOp::ArrayLength { .. } => {
            e.may_throw = true;
            e.may_call_user_code = true;
            e.reads.insert(Location::Top);
        }
        PcOp::LoadElem { arr, .. } => {
            e.may_throw = true;
            e.may_call_user_code = true;
            e.reads.insert(Location::Elements(*arr));
        }
        PcOp::StoreElem { arr, .. } => {
            e.may_throw = true;
            e.may_call_user_code = true;
            e.reads.insert(Location::Elements(*arr));
            e.writes.insert(Location::Elements(*arr));
        }
        PcOp::TypedArrayLoad { arr, .. } => {
            e.may_throw = true;
            e.may_call_user_code = true;
            e.reads.insert(Location::Elements(*arr));
        }
        PcOp::TypedArrayStore { arr, .. } => {
            e.may_throw = true;
            e.may_call_user_code = true;
            e.reads.insert(Location::Elements(*arr));
            e.writes.insert(Location::Elements(*arr));
        }
        PcOp::Call { .. } => {
            e.may_call_user_code = true;
            e.may_throw = true;
            e.reads = LocationSet::top();
            e.writes = LocationSet::top();
        }
        PcOp::GetProp { .. } | PcOp::SetProp { .. } => {
            e.may_call_user_code = true;
            e.may_throw = true;
            e.reads = LocationSet::top();
            e.writes = LocationSet::top();
        }
        PcOp::Throw { .. } => e.may_throw = true,
        PcOp::Other => {
            e.may_throw = true;
            e.may_call_user_code = true;
            e.reads = LocationSet::top();
            e.writes = LocationSet::top();
        }
    }
    e
}

fn all_effects(func: &PcssaFunction) -> HashMap<InstId, EffectSummary> {
    func.insts
        .iter()
        .map(|(inst, op)| (*inst, generic_effect(op)))
        .collect()
}

/// The effect of an instruction, refined **only** by proven facts: a typed
/// array access whose NonNull/StableBacking/ExactInteger/bounds facts all
/// hold cannot throw or call user code, so it commutes like a raw memory op.
/// A non-detachable buffer needs no `StableBacking` proof (nothing can
/// destabilize it); an unknown buffer is treated as detachable (fail closed).
fn refined_effect(ctx: &SppVerifyCtx, wctx: &WitnessContext, inst: InstId) -> EffectSummary {
    let Some(op) = ctx.func.op(inst) else {
        let mut e = EffectSummary::pure();
        e.may_throw = true;
        e.may_call_user_code = true;
        e.reads = LocationSet::top();
        e.writes = LocationSet::top();
        return e;
    };
    let mut e = generic_effect(op);
    if let PcOp::TypedArrayLoad { arr, idx } | PcOp::TypedArrayStore { arr, idx, .. } = op {
        let detachable = request_buffer_for(ctx, *arr)
            .map(|b| b.detachable)
            .unwrap_or(true);
        if access_is_proven(ctx, wctx, *arr, *idx, detachable) {
            e.may_throw = false;
            e.may_call_user_code = false;
        }
    }
    e
}

/// The request's buffer descriptor behind `arr` (via the request's accesses).
fn request_buffer_for<'a>(ctx: &'a SppVerifyCtx, arr: ValueId) -> Option<&'a BufferDesc> {
    let access = ctx.request.accesses.iter().find(|a| a.array == arr)?;
    ctx.request.buffers.iter().find(|b| b.id == access.buffer)
}

/// Are all the facts a typed-array access needs admitted? `StableBacking`
/// is required only for a detachable buffer.
fn access_is_proven(
    ctx: &SppVerifyCtx,
    wctx: &WitnessContext,
    arr: ValueId,
    idx: ValueId,
    detachable: bool,
) -> bool {
    let ok = |want: Fact| admit_fact(ctx, wctx, &want).is_ok();
    ok(Fact::NonNull(arr))
        && ok(Fact::ExactInteger(idx))
        && proven_index_bounds(ctx, wctx, idx).is_ok_and(|b| b.is_some())
        && (!detachable || ok(Fact::StableBacking(arr)))
}

/// Does the request's declared effect class cover the instruction's real
/// (refined) effect? An understated class is a stale/forged request.
fn effect_class_covers(claimed: EffectClass, e: &EffectSummary) -> bool {
    match claimed {
        EffectClass::Pure => {
            !e.may_throw
                && !e.may_call_user_code
                && !e.may_allocate
                && !e.may_safepoint
                && e.reads.is_empty()
                && e.writes.is_empty()
        }
        EffectClass::Read => {
            !e.may_throw && !e.may_call_user_code && !e.may_allocate && e.writes.is_empty()
        }
        EffectClass::Write => !e.may_throw && !e.may_call_user_code && !e.may_allocate,
        EffectClass::Call => !e.may_throw,
        EffectClass::MayThrow | EffectClass::MayGC => true,
    }
}

// ---------------------------------------------------------------------------
// small structural helpers (independent of the builder/CFG modules)
// ---------------------------------------------------------------------------

fn def_inst_of(func: &PcssaFunction, v: ValueId) -> Option<InstId> {
    match func.value_defs.get(&v)? {
        ValueDefinition::Instruction(inst) => Some(*inst),
        _ => None,
    }
}

/// The block a value is defined in. Instruction results live in their
/// defining instruction's block; parameters, constants and entry definitions
/// are available from function entry (so they dominate every block); φ
/// results live in their φ's block.
fn value_block(func: &PcssaFunction, v: ValueId) -> Option<BlockId> {
    if let Some(def) = func.value_defs.get(&v) {
        return match def {
            ValueDefinition::Instruction(inst) => inst_block(func, *inst),
            _ => Some(func.entry),
        };
    }
    func.phis.values().flatten().find(|p| p.result == v).map(|p| p.block)
}

/// Does the function define `v` at all (instruction result, φ, parameter,
/// constant, entry or internal definition)?
fn value_exists(func: &PcssaFunction, v: ValueId) -> bool {
    func.value_defs.contains_key(&v)
        || func.phis.values().flatten().any(|p| p.result == v)
}

/// The block containing `inst` (linear scan over the view's block map).
fn inst_block(func: &PcssaFunction, inst: InstId) -> Option<BlockId> {
    func.blocks
        .iter()
        .find(|(_, insts)| insts.contains(&inst))
        .map(|(b, _)| *b)
}

fn region_insts(ctx: &SppVerifyCtx) -> Vec<InstId> {
    let mut out = Vec::new();
    for b in ctx.region_blocks {
        for &inst in ctx.func.block_insts(*b) {
            // A loop-header φ is a merge, not a schedulable per-iteration op:
            // its back-edge operand is defined in the body (the *previous*
            // iteration), so scheduling it against the body would be a false
            // use-before-def. The φ's own legality — that it is an affine
            // induction variable with the declared stride — is checked
            // separately by `verify_loop_carried`, so excluding it here
            // removes a false positive without removing a real check.
            if matches!(ctx.func.op(inst), Some(crate::ir::pcssa::ops::PcOp::Phi { .. })) {
                continue;
            }
            out.push(inst);
        }
    }
    out
}

fn succs(t: &Terminator) -> Vec<BlockId> {
    match t {
        Terminator::Jump { target } => vec![*target],
        Terminator::CondBranch { then, r#else, .. } => vec![*then, *r#else],
        Terminator::Switch { cases, default, .. } => {
            cases.iter().map(|(_, b)| *b).chain(std::iter::once(*default)).collect()
        }
        Terminator::TryEnter { body, catch, finally } => {
            let mut v = vec![*body, *catch];
            if let Some(f) = finally {
                v.push(*f);
            }
            v
        }
        Terminator::Return { .. } | Terminator::Throw { .. } | Terminator::Unreachable => vec![],
    }
}

/// Immediate dominators over the function view (iterative fixpoint, so the
/// verifier never depends on the builder's own CFG bookkeeping).
fn dominator_tree(func: &PcssaFunction) -> DominatorTree {
    let mut order: Vec<BlockId> = Vec::new();
    let mut seen: BTreeSet<BlockId> = BTreeSet::new();
    let mut stack = vec![func.entry];
    seen.insert(func.entry);
    while let Some(b) = stack.pop() {
        order.push(b);
        for s in func.terminators.get(&b).map(succs).unwrap_or_default() {
            if seen.insert(s) {
                stack.push(s);
            }
        }
    }
    let all: BTreeSet<BlockId> = order.iter().copied().collect();
    let mut dom: BTreeMap<BlockId, BTreeSet<BlockId>> = BTreeMap::new();
    for &b in &order {
        dom.insert(b, all.clone());
    }
    dom.insert(func.entry, BTreeSet::from([func.entry]));
    let mut changed = true;
    let mut rounds = 0usize;
    while changed && rounds <= order.len() + 2 {
        changed = false;
        rounds += 1;
        for &b in &order {
            if b == func.entry {
                continue;
            }
            let preds: Vec<BlockId> = order
                .iter()
                .copied()
                .filter(|p| func.terminators.get(p).map(succs).unwrap_or_default().contains(&b))
                .collect();
            let mut new_dom: Option<BTreeSet<BlockId>> = None;
            for p in preds {
                let pd = dom.get(&p).cloned().unwrap_or_default();
                new_dom = Some(match new_dom {
                    None => pd,
                    Some(acc) => acc.intersection(&pd).copied().collect(),
                });
            }
            if let Some(mut nd) = new_dom {
                nd.insert(b);
                if dom.get(&b) != Some(&nd) {
                    dom.insert(b, nd);
                    changed = true;
                }
            }
        }
    }
    let idom: HashMap<BlockId, BlockId> = order
        .iter()
        .filter_map(|&b| {
            if b == func.entry {
                return Some((b, b));
            }
            let doms = dom.get(&b)?;
            // The immediate dominator is the dominator with the largest
            // dominator set other than `b` itself.
            doms.iter()
                .copied()
                .filter(|d| *d != b)
                .max_by_key(|d| dom.get(d).map(|s| s.len()).unwrap_or(0))
                .map(|d| (b, d))
        })
        .collect();
    DominatorTree::from_idom(idom)
}
#[cfg(test)]
mod spp_checked_extent_p3_tests {
    use super::*;

    #[test]
    fn checked_extent_handles_near_i64_max_and_scalar_tail() {
        assert_eq!(checked_vector_extent(i64::MAX - 7, i64::MAX, 4, TailHandling::None).unwrap(), Some(i64::MAX));
        assert_eq!(checked_vector_extent(7, 9, 4, TailHandling::ScalarRemainder).unwrap(), None);
        assert_eq!(checked_vector_extent(7, 13, 4, TailHandling::ScalarRemainder).unwrap(), Some(10));
        assert!(matches!(checked_vector_extent(7, 13, 4, TailHandling::None), Err(SppVerifyError::IncompleteTail { .. })));
    }

    #[test]
    fn checked_extent_rejects_overflowing_domain_and_zero_width() {
        assert!(matches!(checked_vector_extent(i64::MIN, i64::MAX, 4, TailHandling::ScalarRemainder), Err(SppVerifyError::MalformedPlan(_))));
        assert!(matches!(checked_vector_extent(i64::MAX, i64::MIN, 4, TailHandling::ScalarRemainder), Err(SppVerifyError::MalformedPlan(_))));
        assert!(matches!(checked_vector_extent(0, 5, 0, TailHandling::ScalarRemainder), Err(SppVerifyError::MalformedPlan(_))));
    }
}

#[cfg(test)]
mod spp_legacy_native_index_shape_tests {
    use super::*;
    use crate::ir::pcssa::block::Phi;
    use crate::ir::pcssa::ids::PhiId;

    fn fixture() -> (
        Vec<(ValueId, RangeProof)>,
        Vec<AffineRelation>,
        Vec<MemoryAccess>,
        Vec<Phi>,
    ) {
        let var = ValueId(9);
        (
            vec![(var, RangeProof { lo: 0, hi: 7 })],
            vec![AffineRelation { var, stride: 1, base: 0 }],
            vec![MemoryAccess {
                buffer: BufferId(0),
                array: ValueId(5),
                index: var,
                write: false,
            }],
            vec![Phi::new(PhiId(0), var, BlockId(1))],
        )
    }

    #[test]
    fn matching_one_axis_read_and_write_are_legacy_eligible() {
        let (domain, ivs, mut access, phis) = fixture();
        assert!(legacy_native_single_iv_indexes(&domain, &ivs, &access, Some(&phis)));
        access[0].write = true;
        assert!(legacy_native_single_iv_indexes(&domain, &ivs, &access, Some(&phis)));
    }

    #[test]
    fn multidimensional_and_mismatched_ivs_are_rejected() {
        let (mut domain, mut ivs, access, phis) = fixture();
        domain.push((ValueId(10), RangeProof { lo: 0, hi: 7 }));
        ivs.push(AffineRelation { var: ValueId(10), stride: 1, base: 0 });
        assert!(!legacy_native_single_iv_indexes(&domain, &ivs, &access, Some(&phis)));
        domain.pop();
        ivs.pop();
        domain[0].0 = ValueId(10);
        assert!(!legacy_native_single_iv_indexes(&domain, &ivs, &access, Some(&phis)));
        assert!(!legacy_native_single_iv_indexes(&[], &ivs, &access, Some(&phis)));
    }

    #[test]
    fn constant_index_nonunit_stride_and_missing_header_phi_are_rejected() {
        let (domain, mut ivs, mut access, phis) = fixture();
        access[0].index = ValueId(1);
        assert!(!legacy_native_single_iv_indexes(&domain, &ivs, &access, Some(&phis)));
        access[0].index = ValueId(9);
        ivs[0].stride = 2;
        assert!(!legacy_native_single_iv_indexes(&domain, &ivs, &access, Some(&phis)));
        ivs[0].stride = 1;
        assert!(!legacy_native_single_iv_indexes(&domain, &ivs, &access, None));
    }
}

#[cfg(test)]
mod spp_induction_initial_tests {
    use super::*;
    use crate::ir::pcssa::block::Phi;
    use crate::ir::pcssa::ids::{EdgeId, PhiId};

    fn counted_phi(init: i64, negative: bool, step: i64) -> (PcssaFunction, Phi) {
        let mut f = PcssaFunction::new(BlockId(0));
        let iv = ValueId(9);
        f.insts.insert(InstId(0), PcOp::Const { val: PcConst::Int(init) });
        f.insts.insert(InstId(1), PcOp::Const { val: PcConst::Int(step) });
        f.insts.insert(InstId(2), if negative {
            PcOp::Sub { a: iv, b: ValueId(2) }
        } else {
            PcOp::Add { a: iv, b: ValueId(2) }
        });
        for (v, inst) in [(ValueId(1), InstId(0)), (ValueId(2), InstId(1)),
                          (ValueId(3), InstId(2))] {
            f.value_defs.insert(v, ValueDefinition::Instruction(inst));
        }
        let mut phi = Phi::new(PhiId(0), iv, BlockId(1));
        phi.operands.insert(EdgeId(0), ValueId(1));
        phi.operands.insert(EdgeId(1), ValueId(3));
        (f, phi)
    }

    #[test]
    fn literal_induction_bases_are_rederived_from_pc_ssa() {
        let (f, phi) = counted_phi(4, false, 2);
        assert_eq!(affine_initial(&f, &phi), Some(4));
        let (f, phi) = counted_phi(11, true, 3);
        assert_eq!(affine_initial(&f, &phi), Some(11));
    }

    #[test]
    fn ambiguous_or_nonliteral_bases_fail_closed() {
        let (mut f, mut phi) = counted_phi(0, false, 1);
        phi.operands.insert(EdgeId(2), ValueId(1));
        assert_eq!(affine_initial(&f, &phi), None);
        phi.operands.remove(&EdgeId(2));
        f.insts.insert(InstId(0), PcOp::Const { val: PcConst::Float(0.0) });
        assert_eq!(affine_initial(&f, &phi), None);
    }

    #[test]
    fn minimum_signed_subtraction_does_not_overflow_base_proof() {
        let (mut f, phi) = counted_phi(0, true, i64::MIN);
        assert_eq!(affine_initial(&f, &phi), None);
        f.insts.insert(InstId(1), PcOp::Const { val: PcConst::Int(1) });
        assert_eq!(affine_initial(&f, &phi), Some(0));
    }
}
