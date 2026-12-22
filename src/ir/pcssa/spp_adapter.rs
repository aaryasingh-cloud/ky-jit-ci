//! PC-SSA SPP/UDDP adapter contract — pc_ssa.md Phase 10, FINAL.md §8.
//! RETIRED 2026-12-05: the duplicate dead module `src/spp/adapter/**` (zero production callers) was removed; this is the single live SPP adapter.
//!
//! Trust boundary (FINAL.md §0.1 invariant 10): an `SPPResult` is a *candidate
//! plus evidence*, never a trusted transform. Two independent gates dispose of
//! it before anything reaches MSSA/native code:
//!
//! 1. [`validate_result_contract`] (this module) — the structural contract:
//!    known transform, a plan when accepted, every required fact witnessed, no
//!    stale proof IDs, no dependency lies, and **every required fact already
//!    established by JX-IR** (`SPPRequest::established_facts`).
//! 2. `crate::verify::spp` — the independent verifier that re-derives each
//!    claim (access extents/tails, schedule, strict-FP, memory/exception
//!    cases) against the PC-SSA function itself.
//!
//! Failure of either gate discards the transform and keeps the scalar /
//! generic path ([`Fallback::Scalar`]). Verification is never weakened to
//! make a transform fit.
use super::ids::{BlockId, InstId, ValueId};
use super::ops::PcOp;
use super::value::ValueDefinition;
use crate::ir::facts::grammar;
use crate::ir::pcssa::block::Terminator;
use crate::verify::spp::SppVerifyError;
use crate::verify::PcssaFunction;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;

macro_rules! id { ($n:ident) => { #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize)] pub struct $n(pub u32); } }
id!(LoopId); id!(BufferId); id!(TransformId); id!(WitnessId);

/// Wire-level proof ID on the SPP boundary.
///
/// Backed by `u64` to match [`grammar::FactId`] exactly: the adapter must
/// never truncate a proof ID, because a truncated ID can collide with a
/// different fact and silently attach the wrong proof. Conversions between
/// the two are therefore lossless.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize)]
pub struct FactId(pub u64);

impl FactId {
    /// The grammar-level fact this wire ID denotes.
    pub fn to_grammar(self) -> grammar::FactId {
        grammar::FactId(self.0)
    }
}

impl From<grammar::FactId> for FactId {
    fn from(f: grammar::FactId) -> Self {
        FactId(f.0)
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct WorldId(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct RangeProof { pub lo: i64, pub hi: i64 }
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct AffineRelation { pub var: ValueId, pub stride: i64, pub base: i64 }
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MemoryAccess {
    /// The backing buffer this access goes through.
    pub buffer: BufferId,
    /// The array/typed-array **value** the access loads from or stores to
    /// (the subject of NonNull/StableBacking facts).
    pub array: ValueId,
    /// The index value (the subject of ExactInteger/IntRange/InBounds facts).
    pub index: ValueId,
    pub write: bool,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum AliasClassLocal { Scalar, Property, Element, Top }
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum EffectClass { Pure, Read, Write, Call, MayThrow, MayGC }
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum TypeTag { I32, U32, I64, F64, OrderedF64, Ref, Unknown }
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct BufferDesc { pub id: BufferId, pub elem: TypeTag, pub len: Option<u64>, pub detachable: bool }
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct NumericContract { pub strict_fp: bool, pub no_reassoc: bool, pub no_fma_contraction: bool }
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CpuCaps { pub avx2: bool, pub avx512: bool, pub neon: bool }
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Budgets { pub max_code_size: u32, pub max_compile_ms: u32, pub max_unroll: u32 }

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SPPRequest {
    pub world_id: WorldId,
    pub loop_id: LoopId,
    pub header: BlockId,
    pub domain: Vec<(ValueId, RangeProof)>,
    pub induction_vars: Vec<AffineRelation>,
    pub accesses: Vec<MemoryAccess>,
    pub alias_classes: Vec<(ValueId, AliasClassLocal)>,
    pub effects: Vec<(InstId, EffectClass)>,
    pub types: Vec<(ValueId, TypeTag)>,
    pub buffers: Vec<BufferDesc>,
    pub numeric_contract: NumericContract,
    pub cpu_caps: CpuCaps,
    pub budgets: Budgets,
    /// Proof IDs JX-IR has **already established** for this region (fact
    /// grammar `FactId`s). SPP may only *rely on* facts in this set; a result
    /// whose `required_facts` reference anything else is rejected
    /// ([`AdapterError::UnestablishedFact`]). Only established facts are ever
    /// sent — the adapter never fabricates a proof to make a request fit.
    pub established_facts: Vec<FactId>,
    /// Execution-profile observations, sent as **labeled cost hints only**.
    /// They may steer SPP's cost model; they are never facts and never
    /// license a transform (BASELINE.md freeze rule: a hint is not a proof).
    pub profile_hints: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct AccessRelation { pub a: MemoryAccess, pub b: MemoryAccess, pub kind: RelationKind }
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum RelationKind { Raw, War, Waw, Independent }

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Schedule { pub order: Vec<InstId> }
/// How the plan covers the iterations the vector body does not.
///
/// A vector body of width `w` over a trip count that is not a multiple of
/// `w` **must** declare a tail: silently dropping the remainder changes the
/// program's observable result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum TailHandling {
    /// The vector body covers the whole iteration space (trip count is a
    /// multiple of the width, as proven by the domain).
    None,
    /// Remaining iterations execute on the scalar/generic path.
    ScalarRemainder,
    /// Remaining iterations are predicated off with a mask.
    Masked,
}
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct VectorizationPlan { pub width: u32, pub lanes: Vec<MemoryAccess>, pub tail: TailHandling }
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct UnrollTilePlan { pub unroll: u32, pub tile: Option<u32> }
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ParallelPlan { pub chunks: u32 }

#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum WitnessKind { DependenceProof, RangeProof, AliasProof, EffectProof, NumericProof }
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Witness { pub id: WitnessId, pub fact: FactId, pub kind: WitnessKind, pub payload: Vec<u8> }

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum RejectionReason { MissingFact(FactId), UnsafeDependency, StaleProofId(FactId), BudgetExceeded, UnsupportedDomain }

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SPPResult {
    pub transform: TransformId,
    pub accepted: bool,
    pub schedule: Option<Schedule>,
    pub vectorization: Option<VectorizationPlan>,
    pub unroll_tile: Option<UnrollTilePlan>,
    pub parallel: Option<ParallelPlan>,
    pub transformed_relations: Vec<AccessRelation>,
    pub required_facts: Vec<FactId>,
    pub witnesses: Vec<Witness>,
    pub metadata: BTreeMap<String, String>,
    pub rejection_reasons: Vec<RejectionReason>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AdapterError {
    AcceptedWithoutPlan,
    AcceptedWithRejectionReasons,
    UnwitnessedFact(FactId),
    StaleWitness { witness: WitnessId, fact: FactId },
    DependencyViolation,
    UnknownTransform(TransformId),
    /// A required fact was never established by JX-IR — SPP may not rely on
    /// proofs it was not given (the adapter sends only established facts).
    UnestablishedFact(FactId),
    /// A plan lane or transformed relation references an access that is not
    /// part of the request (stale or forged subject).
    UnknownAccess { buffer: BufferId, index: ValueId, write: bool },
    /// Vector width exceeds the CPU capabilities sent with the request.
    UnsupportedVectorWidth(u32),
    /// Two witnesses share an ID (ambiguous evidence).
    DuplicateWitness(WitnessId),
    /// Result metadata claims a floating-point relaxation the request's
    /// numeric contract forbids (reassociation / FMA contraction / relaxed).
    NumericContractViolation(String),
    /// A plan is present but degenerate (zero width, zero lanes, zero
    /// chunks, zero unroll).
    EmptyPlan,
}

/// Does the result's metadata claim `key` is true (case-insensitive)?
fn claims_truthy(res: &SPPResult, key: &str) -> bool {
    res.metadata
        .get(key)
        .map(|v| {
            let v = v.trim().to_ascii_lowercase();
            v == "true" || v == "1" || v == "yes"
        })
        .unwrap_or(false)
}

/// Trust boundary: validate result against request. SPP output never auto-trusted.
///
/// Structural gate only — the independent semantic re-derivation lives in
/// `crate::verify::spp`. Anything this function rejects is discarded and the
/// scalar/generic path is kept.
pub fn validate_result_contract(res: &SPPResult, req: &SPPRequest, known_transforms: &std::collections::HashSet<TransformId>) -> Result<(), AdapterError> {
    if !known_transforms.contains(&res.transform) { return Err(AdapterError::UnknownTransform(res.transform)); }
    if res.accepted {
        if res.schedule.is_none() && res.vectorization.is_none() && res.unroll_tile.is_none() && res.parallel.is_none() { return Err(AdapterError::AcceptedWithoutPlan); }
        if !res.rejection_reasons.is_empty() { return Err(AdapterError::AcceptedWithRejectionReasons); }

        // --- facts: only already-established proofs may be relied upon ---
        let established: std::collections::HashSet<FactId> = req.established_facts.iter().copied().collect();
        for f in &res.required_facts {
            if !established.contains(f) { return Err(AdapterError::UnestablishedFact(*f)); }
        }
        let witnessed: std::collections::HashSet<FactId> = res.witnesses.iter().map(|w| w.fact).collect();
        for f in &res.required_facts { if !witnessed.contains(f) { return Err(AdapterError::UnwitnessedFact(*f)); } }
        // stale proof IDs: witness referencing fact not in required_facts
        let mut seen_witnesses = std::collections::HashSet::new();
        for w in &res.witnesses {
            if !seen_witnesses.insert(w.id) { return Err(AdapterError::DuplicateWitness(w.id)); }
            if !res.required_facts.contains(&w.fact) { return Err(AdapterError::StaleWitness { witness: w.id, fact: w.fact }); }
        }

        // --- plan shape: no degenerate plans, no lanes outside the request ---
        if let Some(v) = &res.vectorization {
            if v.width == 0 || v.lanes.is_empty() { return Err(AdapterError::EmptyPlan); }
            if v.width > 4 && !req.cpu_caps.avx512 { return Err(AdapterError::UnsupportedVectorWidth(v.width)); }
            for lane in &v.lanes {
                if !req.accesses.contains(lane) {
                    return Err(AdapterError::UnknownAccess { buffer: lane.buffer, index: lane.index, write: lane.write });
                }
            }
        }
        if let Some(p) = &res.parallel { if p.chunks == 0 { return Err(AdapterError::EmptyPlan); } }
        if let Some(u) = &res.unroll_tile {
            if u.unroll == 0 { return Err(AdapterError::EmptyPlan); }
            if let Some(t) = u.tile { if t == 0 { return Err(AdapterError::EmptyPlan); } }
        }

        // --- relations: known subjects only, no dependency lies ---
        for r in &res.transformed_relations {
            if !req.accesses.contains(&r.a) {
                return Err(AdapterError::UnknownAccess { buffer: r.a.buffer, index: r.a.index, write: r.a.write });
            }
            if !req.accesses.contains(&r.b) {
                return Err(AdapterError::UnknownAccess { buffer: r.b.buffer, index: r.b.index, write: r.b.write });
            }
            if r.kind == RelationKind::Independent && r.a.buffer == r.b.buffer && (r.a.write || r.b.write) {
                return Err(AdapterError::DependencyViolation);
            }
        }

        // --- numeric contract: metadata may not claim a forbidden relaxation ---
        let nc = &req.numeric_contract;
        if nc.no_reassoc && claims_truthy(res, "reassociated") {
            return Err(AdapterError::NumericContractViolation("reassociated".into()));
        }
        if nc.no_fma_contraction && claims_truthy(res, "fma_contracted") {
            return Err(AdapterError::NumericContractViolation("fma_contracted".into()));
        }
        if nc.strict_fp && claims_truthy(res, "relaxed_fp") {
            return Err(AdapterError::NumericContractViolation("relaxed_fp".into()));
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fallback { Scalar }
pub fn on_reject(_res: &SPPResult) -> Fallback { Fallback::Scalar }

/// A loop region described in PC-SSA terms, ready to be translated into an
/// [`SPPRequest`].
///
/// Everything here must already be *established* by JX-IR (fact producers /
/// analyses). The builder re-checks internal consistency; it never invents a
/// proof to make a region fit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoopRegion {
    pub header: BlockId,
    /// Blocks making up the loop body, in deterministic order.
    pub blocks: Vec<BlockId>,
    pub domain: Vec<(ValueId, RangeProof)>,
    pub induction_vars: Vec<AffineRelation>,
    pub accesses: Vec<MemoryAccess>,
    pub buffers: Vec<BufferDesc>,
    pub effects: Vec<(InstId, EffectClass)>,
    pub types: Vec<(ValueId, TypeTag)>,
    pub alias_classes: Vec<(ValueId, AliasClassLocal)>,
}

/// Why a region cannot be turned into a well-formed request. Every variant
/// means "no request is sent" — the region stays on the scalar/generic path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BuildRequestError {
    /// The region names no blocks.
    EmptyRegion,
    /// An access indexes a buffer the region does not describe.
    UnknownBuffer(BufferId),
    /// An access index is neither an induction variable nor in the domain,
    /// so SPP cannot reason about its extent.
    UnsupportedIndex(ValueId),
}

/// Builds [`SPPRequest`]s from PC-SSA loop regions.
///
/// Disciplines enforced here:
/// * only proofs **already established** by JX-IR are registered
///   ([`RequestBuilder::established_fact`]) and sent;
/// * profile observations are recorded as **labeled cost hints** only
///   ([`RequestBuilder::cost_hint]) — never as facts;
/// * the numeric contract, CPU capabilities and budgets travel with the
///   request so SPP cannot silently widen them.
#[derive(Debug, Clone)]
pub struct RequestBuilder {
    pub world_id: WorldId,
    pub loop_id: LoopId,
    pub numeric_contract: NumericContract,
    pub cpu_caps: CpuCaps,
    pub budgets: Budgets,
    established: Vec<FactId>,
    profile_hints: BTreeMap<String, String>,
}

impl RequestBuilder {
    pub fn new(world_id: WorldId, loop_id: LoopId, numeric_contract: NumericContract, cpu_caps: CpuCaps, budgets: Budgets) -> Self {
        Self { world_id, loop_id, numeric_contract, cpu_caps, budgets, established: Vec::new(), profile_hints: BTreeMap::new() }
    }

    /// Register a proof JX-IR has already established for this region and
    /// return its wire ID. Registering the same grammar fact twice is a no-op
    /// (IDs are stable, never re-minted).
    pub fn established_fact(&mut self, f: grammar::FactId) -> FactId {
        let wire = FactId::from(f);
        if !self.established.contains(&wire) { self.established.push(wire); }
        wire
    }

    /// The established proof IDs that will be sent with the request.
    pub fn established_facts(&self) -> &[FactId] { &self.established }

    /// Record an execution-profile observation as a **labeled cost hint**.
    /// Hints may steer SPP's cost model; they never license a transform.
    pub fn cost_hint(&mut self, label: impl Into<String>, value: impl Into<String>) {
        self.profile_hints.insert(label.into(), value.into());
    }

    /// Translate a region into a request, re-checking consistency.
    pub fn build(&self, region: &LoopRegion) -> Result<SPPRequest, BuildRequestError> {
        if region.blocks.is_empty() { return Err(BuildRequestError::EmptyRegion); }
        for a in &region.accesses {
            if !region.buffers.iter().any(|b| b.id == a.buffer) {
                return Err(BuildRequestError::UnknownBuffer(a.buffer));
            }
            let known_index = region.induction_vars.iter().any(|iv| iv.var == a.index)
                || region.domain.iter().any(|(v, _)| *v == a.index);
            if !known_index { return Err(BuildRequestError::UnsupportedIndex(a.index)); }
        }
        Ok(SPPRequest {
            world_id: self.world_id,
            loop_id: self.loop_id,
            header: region.header,
            domain: region.domain.clone(),
            induction_vars: region.induction_vars.clone(),
            accesses: region.accesses.clone(),
            alias_classes: region.alias_classes.clone(),
            effects: region.effects.clone(),
            types: region.types.clone(),
            buffers: region.buffers.clone(),
            numeric_contract: self.numeric_contract.clone(),
            cpu_caps: self.cpu_caps,
            budgets: self.budgets,
            established_facts: self.established.clone(),
            profile_hints: self.profile_hints.clone(),
        })
    }
}

/// Map a typed-array constructor name to the element [`TypeTag`] SPP may
/// assume. Only exact-width kinds map; anything else is [`TypeTag::Unknown`]
/// so SPP cannot assume an element width it was not given.
pub fn element_type_tag(kind: &str) -> TypeTag {
    match kind {
        "Float64Array" => TypeTag::F64,
        "Int32Array" => TypeTag::I32,
        "Uint32Array" => TypeTag::U32,
        "BigInt64Array" => TypeTag::I64,
        _ => TypeTag::Unknown,
    }
}

/// Collect the typed-array accesses of `blocks` from a PC-SSA function view.
///
/// Reads only `PcOp::TypedArrayLoad` / `PcOp::TypedArrayStore` (the ops SPP
/// can vectorize) plus `PcOp::TypedArrayKind` for element types. Buffer IDs
/// are assigned per distinct array value in first-seen order.
///
/// Conservative by construction: `len` is `None` (no length fact is read
/// here) and `detachable` is `true` (a typed array is detachable unless a
/// `StableBacking`-class fact says otherwise — and facts are *not* invented
/// by this collector).
pub fn collect_typed_array_region(func: &PcssaFunction, blocks: &[BlockId]) -> (Vec<MemoryAccess>, Vec<BufferDesc>) {
    let mut buffer_of: HashMap<ValueId, BufferId> = HashMap::new();
    let mut buffers: Vec<BufferDesc> = Vec::new();
    let mut accesses: Vec<MemoryAccess> = Vec::new();

    let buffer_for = |arr: ValueId, buffers: &mut Vec<BufferDesc>, buffer_of: &mut HashMap<ValueId, BufferId>| -> BufferId {
        *buffer_of.entry(arr).or_insert_with(|| {
            let id = BufferId(buffers.len() as u32);
            buffers.push(BufferDesc { id, elem: TypeTag::Unknown, len: None, detachable: true });
            id
        })
    };

    for &b in blocks {
        for &inst in func.block_insts(b) {
            match func.op(inst) {
                Some(PcOp::TypedArrayKind { arr, kind }) => {
                    let id = buffer_for(*arr, &mut buffers, &mut buffer_of);
                    let tag = element_type_tag(kind);
                    if let Some(desc) = buffers.iter_mut().find(|d| d.id == id) { desc.elem = tag; }
                }
                Some(PcOp::TypedArrayLoad { arr, idx }) => {
                    let id = buffer_for(*arr, &mut buffers, &mut buffer_of);
                    accesses.push(MemoryAccess { buffer: id, array: *arr, index: *idx, write: false });
                }
                Some(PcOp::TypedArrayStore { arr, idx, .. }) => {
                    let id = buffer_for(*arr, &mut buffers, &mut buffer_of);
                    accesses.push(MemoryAccess { buffer: id, array: *arr, index: *idx, write: true });
                }
                _ => {}
            }
        }
    }
    (accesses, buffers)
}

// ---------------------------------------------------------------------------
// pipeline-side driver — request → SPP → independent verification → MSSA
// ---------------------------------------------------------------------------

/// The transform IDs the JX pipeline knows how to lower into MSSA. A result
/// naming anything else is rejected by the structural gate before any
/// independent verification runs.
impl TransformId {
    /// Vectorize a proven loop body.
    pub const VECTORIZE: TransformId = TransformId(1);
    /// Unroll / tile a proven loop body.
    pub const UNROLL_TILE: TransformId = TransformId(2);
    /// Distribute a proven Doall loop across chunks.
    pub const PARALLEL: TransformId = TransformId(3);
}

/// The transforms this build can lower — the vocabulary the structural gate
/// checks a candidate against.
pub fn known_transforms() -> HashSet<TransformId> {
    HashSet::from([
        TransformId::VECTORIZE,
        TransformId::UNROLL_TILE,
        TransformId::PARALLEL,
    ])
}

/// Why a candidate SPP transform never reached MSSA. Every variant means
/// "keep the scalar/generic path" — none of them is a warning, and none of
/// them is a reason to weaken a check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FallbackReason {
    /// The region could not be turned into a well-formed request, so nothing
    /// was ever sent to SPP.
    Build(BuildRequestError),
    /// A subject/proof remap failed closed after inlining / cloning / loop
    /// rewriting / SROA.
    Remap(RemapError),
    /// The structural contract gate — this module's own code, not SPP's —
    /// rejected the candidate.
    Contract(AdapterError),
    /// The independent verifier (`crate::verify::spp`) rejected the candidate.
    Verify(SppVerifyError),
    /// SPP itself declined the region: there is no transform to admit.
    Declined(Vec<RejectionReason>),
}

impl fmt::Display for FallbackReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FallbackReason::Build(e) => write!(f, "no request could be built: {:?}", e),
            FallbackReason::Remap(e) => write!(f, "subject remap failed closed: {:?}", e),
            FallbackReason::Contract(e) => write!(f, "adapter contract violated: {}", e),
            FallbackReason::Verify(e) => write!(f, "independent verification failed: {}", e),
            FallbackReason::Declined(rs) => {
                write!(f, "SPP declined the region ({} reason(s))", rs.len())
            }
        }
    }
}

/// The disposition of one adapter round-trip over one loop region.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SppDisposition {
    /// Both gates passed: the transform may enter MSSA/native code.
    Admitted(SPPResult),
    /// Discarded; the scalar/generic path is kept.
    Fallback(FallbackReason),
}

impl SppDisposition {
    /// Did the transform survive both gates?
    pub fn is_admitted(&self) -> bool {
        matches!(self, SppDisposition::Admitted(_))
    }

    /// The admitted transform, if any. This is the only thing MSSA lowering
    /// may consume.
    pub fn admitted(&self) -> Option<&SPPResult> {
        match self {
            SppDisposition::Admitted(r) => Some(r),
            SppDisposition::Fallback(_) => None,
        }
    }

    /// Why the scalar path was kept, if it was.
    pub fn fallback(&self) -> Option<&FallbackReason> {
        match self {
            SppDisposition::Admitted(_) => None,
            SppDisposition::Fallback(r) => Some(r),
        }
    }
}

/// Everything one round-trip needs that is not the region itself.
///
/// The numeric contract, CPU capabilities and budgets travel with the request
/// so SPP cannot silently widen them; `known_transforms` is the vocabulary the
/// structural gate checks a candidate against.
#[derive(Debug, Clone)]
pub struct SppAdapterConfig {
    pub world_id: WorldId,
    pub loop_id: LoopId,
    pub numeric_contract: NumericContract,
    pub cpu_caps: CpuCaps,
    pub budgets: Budgets,
    pub known_transforms: HashSet<TransformId>,
    /// Execution-profile observations, forwarded as **labeled cost hints only**.
    pub profile_hints: BTreeMap<String, String>,
}

impl SppAdapterConfig {
    /// A strict, capability-free default: no FP relaxation, SSE2-width vectors
    /// only, and the transforms this build can lower.
    pub fn new(world_id: WorldId, loop_id: LoopId) -> Self {
        Self {
            world_id,
            loop_id,
            numeric_contract: NumericContract {
                strict_fp: true,
                no_reassoc: true,
                no_fma_contraction: true,
            },
            cpu_caps: CpuCaps { avx2: false, avx512: false, neon: false },
            budgets: Budgets { max_code_size: 4096, max_compile_ms: 100, max_unroll: 4 },
            known_transforms: known_transforms(),
            profile_hints: BTreeMap::new(),
        }
    }
}

/// Derive a [`LoopRegion`] for `blocks` from a PC-SSA function view.
///
/// Accesses and buffers come from [`collect_typed_array_region`]; `domain` and
/// `induction_vars` are **proofs** and must be supplied by the caller (T5's
/// loop-nest analysis and the fact producers) — this function never invents
/// one to make a region fit.
///
/// Two refinements over the raw collector, both fail-closed:
/// * `BufferDesc::detachable` is answered from the IR by
///   [`backing_can_detach`] — `true` unless the array is provably unreachable
///   from anything that could detach it;
/// * `BufferDesc::len` stays `None`: no length fact is read here, and a
///   guessed length would only narrow the verifier's extent check on evidence
///   we do not have.
pub fn region_for(
    func: &PcssaFunction,
    header: BlockId,
    blocks: &[BlockId],
    domain: Vec<(ValueId, RangeProof)>,
    induction_vars: Vec<AffineRelation>,
    established: &HashMap<grammar::FactId, grammar::Fact>,
) -> LoopRegion {
    let (accesses, mut buffers) = collect_typed_array_region(func, blocks);
    for b in &mut buffers {
        let arr = accesses.iter().find(|a| a.buffer == b.id).map(|a| a.array);
        b.detachable = match arr {
            Some(v) => backing_can_detach(func, v),
            // An access-less buffer descriptor cannot be reasoned about.
            None => true,
        };
    }

    // Refine element types. `collect_typed_array_region` only scans the region
    // blocks, but the `TypedArrayKind` op that types an array usually lives in
    // the pre-header (outside the region), so the element type must be read
    // from wherever it is established — and trusted only when it provably
    // holds at the loop header (its block dominates the header). A buffer with
    // no dominating kind op stays `Unknown`, and the verifier rejects any plan
    // over it (fail closed): the adapter never invents an element width.
    let doms = dominator_sets(func);
    for b in &mut buffers {
        let arr = match accesses.iter().find(|a| a.buffer == b.id) {
            Some(a) => a.array,
            None => continue,
        };
        'find_kind: for (block, insts) in &func.blocks {
            // `block` must dominate the header — i.e. the header's dominator
            // set contains `block` — so the kind op provably holds on entry.
            if !doms.get(&header).is_some_and(|d| d.contains(block)) {
                continue;
            }
            for &inst in insts {
                if let Some(PcOp::TypedArrayKind { arr: ka, kind }) = func.op(inst) {
                    if *ka == arr {
                        b.elem = element_type_tag(kind);
                        break 'find_kind;
                    }
                }
            }
        }
    }

    let mut effects = Vec::new();
    for &b in blocks {
        for &inst in func.block_insts(b) {
            // A loop-header φ is a merge, not a schedulable per-iteration op.
            // It is excluded from the region's effect list — and therefore from
            // the schedule the proposer builds and the verifier's permutation
            // / SSA check — so the two see exactly the same body ops. The φ's
            // legality is checked independently by `verify::spp`'s
            // `verify_loop_carried`; excluding it here is not a relaxation.
            if matches!(func.op(inst), Some(PcOp::Phi { .. })) {
                continue;
            }
            effects.push((inst, effect_class_for(func, func.op(inst), established)));
        }
    }

    let mut types: Vec<(ValueId, TypeTag)> = Vec::new();
    let mut alias_classes: Vec<(ValueId, AliasClassLocal)> = Vec::new();
    for a in &accesses {
        if !alias_classes.iter().any(|(v, _)| *v == a.array) {
            alias_classes.push((a.array, AliasClassLocal::Element));
        }
        let tag = buffers
            .iter()
            .find(|b| b.id == a.buffer)
            .map(|b| b.elem)
            .unwrap_or(TypeTag::Unknown);
        if tag != TypeTag::Unknown && !types.iter().any(|(v, _)| *v == a.array) {
            types.push((a.array, tag));
        }
    }

    LoopRegion {
        header,
        blocks: blocks.to_vec(),
        domain,
        induction_vars,
        accesses,
        buffers,
        effects,
        types,
        alias_classes,
    }
}

/// Dominator sets over the function view — the same iterative fixpoint the
/// independent verifier uses, so the adapter never depends on the builder's
/// own CFG bookkeeping (deterministic: `BTreeMap`/`BTreeSet` throughout).
///
/// Used only to refine a buffer's element type from a `TypedArrayKind` op that
/// provably holds at the loop header.
fn dominator_sets(func: &PcssaFunction) -> BTreeMap<BlockId, BTreeSet<BlockId>> {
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
            Terminator::Return { .. } | Terminator::Throw { .. } | Terminator::Unreachable => {
                vec![]
            }
        }
    }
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
    dom
}

/// Can the backing store behind `arr` detach, resize or free while the loop
/// runs?
///
/// `false` is a **proof obligation**, not an observation: it licenses the
/// verifier to skip the `StableBacking` requirement for this buffer, so it may
/// only be answered "no" when the IR itself shows that nothing can reach the
/// array. The scan is therefore whole-function and conservative — without an
/// escape analysis we cannot tell whether a *copy* of `arr` reaches a call, so
/// any re-entrant operation anywhere in the function makes every buffer
/// detachable:
///
/// * the array must be defined by `AllocArray` / `TypedArrayKind` — a local
///   allocation, never a parameter and never a value user code handed us;
/// * no `Call` (re-entry can detach or resize — F1/C1), `GetProp` / `SetProp`
///   (accessors), `LoadElem` / `StoreElem` / `ArrayLength` (generic element
///   ops can grow the backing or run user code), or the catch-all `Other`
///   (top effects: it could be anything, including a detach) may appear
///   anywhere in the function.
///
/// A `TypedArrayStore` to the array is **not** a detacher: it writes one
/// element of a fixed-length typed array and can neither resize nor free the
/// backing. That is the single place this answer is sharper than the
/// `StableBacking` witness checker, which treats any store as a potential
/// resizer.
fn backing_can_detach(func: &PcssaFunction, arr: ValueId) -> bool {
    let local = match def_op(func, arr) {
        Some(PcOp::AllocArray { .. }) | Some(PcOp::TypedArrayKind { .. }) => true,
        _ => false,
    };
    if !local {
        return true;
    }
    for (_block, insts) in &func.blocks {
        for &inst in insts {
            match func.op(inst) {
                Some(PcOp::Call { .. })
                | Some(PcOp::GetProp { .. })
                | Some(PcOp::SetProp { .. })
                | Some(PcOp::LoadElem { .. })
                | Some(PcOp::StoreElem { .. })
                | Some(PcOp::ArrayLength { .. })
                | Some(PcOp::Other) => return true,
                _ => {}
            }
        }
    }
    false
}

/// The op that defines `v`, when `v` is an instruction result.
fn def_op(func: &PcssaFunction, v: ValueId) -> Option<&PcOp> {
    match func.value_defs.get(&v)? {
        ValueDefinition::Instruction(inst) => func.op(*inst),
        _ => None,
    }
}

/// The effect class to declare for one region instruction.
///
/// The class must **cover** the effect the verifier re-derives from the op
/// (refined only by proven facts) — an understated class is a stale or forged
/// request. Ops the driver cannot prove pure therefore get
/// [`EffectClass::MayThrow`], which covers every effect.
fn effect_class_for(
    func: &PcssaFunction,
    op: Option<&PcOp>,
    established: &HashMap<grammar::FactId, grammar::Fact>,
) -> EffectClass {
    let Some(op) = op else {
        return EffectClass::MayThrow;
    };
    match op {
        // Structurally pure: no memory, no throw, no allocation, no call.
        PcOp::Const { .. }
        | PcOp::Param { .. }
        | PcOp::Phi { .. }
        | PcOp::TypedArrayKind { .. }
        | PcOp::Branch { .. }
        | PcOp::Jump { .. }
        | PcOp::Return { .. }
        | PcOp::Add { .. }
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
        | PcOp::Ge { .. } => EffectClass::Pure,
        // Checked variants trap on overflow.
        PcOp::CheckedAdd { .. } | PcOp::CheckedMul { .. } => EffectClass::MayThrow,
        PcOp::Alloc { .. } | PcOp::AllocArray { .. } => EffectClass::MayGC,
        PcOp::TypedArrayLoad { arr, idx } => {
            if access_is_proven(func, established, *arr, *idx) {
                EffectClass::Read
            } else {
                EffectClass::MayThrow
            }
        }
        PcOp::TypedArrayStore { arr, idx, .. } => {
            if access_is_proven(func, established, *arr, *idx) {
                EffectClass::Write
            } else {
                EffectClass::MayThrow
            }
        }
        _ => EffectClass::MayThrow,
    }
}

/// Structural mirror of the verifier's `access_is_proven`: are the facts a
/// typed-array access needs present in the established set?
///
/// Used **only** to pick an honest effect class. If this answers "proven" and
/// the verifier's independent re-derivation disagrees, the transform is
/// discarded at the plan gate — the plan gate's requirements are a superset of
/// these — so an optimistic answer here can never admit an unsound transform.
fn access_is_proven(
    func: &PcssaFunction,
    established: &HashMap<grammar::FactId, grammar::Fact>,
    arr: ValueId,
    idx: ValueId,
) -> bool {
    let has = |want: &grammar::Fact| established.values().any(|f| f == want);
    has(&grammar::Fact::NonNull(arr))
        && has(&grammar::Fact::ExactInteger(idx))
        && proven_index_bounds(established, idx).is_some()
        // The backing must be provably stable: either it cannot detach at all
        // (a local allocation unreachable from any detacher), or an explicit
        // `StableBacking` proof says so. `backing_can_detach` answers "can it
        // detach", so the proven case is its negation.
        && (!backing_can_detach(func, arr) || has(&grammar::Fact::StableBacking(arr)))
}

/// Intersect the proven bounds of `idx`: `IntRange` (inclusive) ∩ `InBounds`
/// (`[lo, hi)` normalized to inclusive). `None` when nothing is proven.
fn proven_index_bounds(
    established: &HashMap<grammar::FactId, grammar::Fact>,
    idx: ValueId,
) -> Option<(i64, i64)> {
    let mut lo = i64::MIN;
    let mut hi = i64::MAX;
    let mut any = false;
    for f in established.values() {
        match *f {
            grammar::Fact::IntRange(v, a, b) if v == idx => {
                lo = lo.max(a);
                hi = hi.min(b);
                any = true;
            }
            grammar::Fact::InBounds(v, a, b) if v == idx => {
                lo = lo.max(a as i64);
                hi = hi.min((b as i64).saturating_sub(1));
                any = true;
            }
            _ => {}
        }
    }
    if any {
        Some((lo, hi))
    } else {
        None
    }
}

/// One full adapter round-trip over one loop region: build the request from
/// established proofs only, let `propose` answer it, then dispose of the
/// candidate through the two independent gates. Only an admitted transform
/// reaches MSSA; everything else keeps the scalar/generic path.
///
/// `remap` re-bases the request and the result on post-transform subjects
/// (after inlining / cloning / loop rewriting / SROA). It is applied **after**
/// the proposal, because SPP answers in the request's own subject terms, and it
/// fails closed: a proof with no post-transform counterpart discards the
/// transform rather than silently re-basing it on a stale proof.
///
/// `propose` is the SPP seam. It is injected rather than called directly so the
/// frozen `spp_bridge` boundary stays untouched and so tests can supply
/// candidates — including forged ones — without a live SPP process.
pub fn run_spp_adapter(
    func: &PcssaFunction,
    region: &LoopRegion,
    established: &HashMap<grammar::FactId, grammar::Fact>,
    config: &SppAdapterConfig,
    remap: Option<&SubjectRemap>,
    propose: &dyn Fn(&SPPRequest) -> SPPResult,
) -> SppDisposition {
    // --- 1. build the request from established proofs only -----------------
    let mut builder = RequestBuilder::new(
        config.world_id,
        config.loop_id,
        config.numeric_contract.clone(),
        config.cpu_caps,
        config.budgets,
    );
    // Deterministic registration order: `HashMap` iteration order is not
    // stable, and the request must be byte-identical across runs.
    let mut fact_ids: Vec<grammar::FactId> = established.keys().copied().collect();
    fact_ids.sort_by_key(|f| f.0);
    for f in &fact_ids {
        builder.established_fact(*f);
    }
    for (label, value) in &config.profile_hints {
        builder.cost_hint(label.clone(), value.clone());
    }
    let request = match builder.build(region) {
        Ok(r) => r,
        Err(e) => return SppDisposition::Fallback(FallbackReason::Build(e)),
    };

    // --- 2. propose (SPP answers in the request's own subject terms) -------
    let proposed = propose(&request);

    // --- 3. re-base both on the post-transform subjects (fail closed) -------
    let (request, result, region_blocks) = match remap {
        Some(r) => {
            let req = match r.remap_request_checked(&request) {
                Ok(v) => v,
                Err(e) => return SppDisposition::Fallback(FallbackReason::Remap(e)),
            };
            let res = match r.remap_result_checked(&proposed) {
                Ok(v) => v,
                Err(e) => return SppDisposition::Fallback(FallbackReason::Remap(e)),
            };
            let blocks: Vec<BlockId> = region.blocks.iter().map(|b| r.remap_block(*b)).collect();
            (req, res, blocks)
        }
        None => (request, proposed, region.blocks.clone()),
    };

    // --- 4. gate 0: our own structural contract ----------------------------
    // Runs first so a structural rejection is attributed to the adapter's own
    // gate, never to SPP's word. The verifier re-runs it as its gate 0; the
    // function is pure, so the second run cannot disagree with this one.
    if let Err(e) = validate_result_contract(&result, &request, &config.known_transforms) {
        return SppDisposition::Fallback(FallbackReason::Contract(e));
    }

    // --- 5. the independent verifier ---------------------------------------
    match crate::verify::spp::verify_spp_result(
        func,
        &request,
        &result,
        established,
        &region_blocks,
        &config.known_transforms,
    ) {
        Ok(()) => {}
        Err(SppVerifyError::Contract(e)) => {
            return SppDisposition::Fallback(FallbackReason::Contract(e))
        }
        Err(e) => return SppDisposition::Fallback(FallbackReason::Verify(e)),
    }

    // --- 6. dispose ---------------------------------------------------------
    if result.accepted {
        SppDisposition::Admitted(result)
    } else {
        SppDisposition::Fallback(FallbackReason::Declined(result.rejection_reasons))
    }
}

// ---------------------------------------------------------------------------
// The default production proposer (the SPP seam)
// ---------------------------------------------------------------------------

/// The conservative, deterministic proposer the pipeline injects as the SPP
/// seam when no real SPP backend is wired in yet.
///
/// It is a **pure function of the request** (plus the established proofs the
/// caller already holds, used only to attach correctly-kinded witnesses): it
/// proposes a vectorization that describes *exactly* the accesses, effects and
/// proofs the request carries — nothing wider, no subject the request did not
/// name, no fact the request did not establish, no FP relaxation the numeric
/// contract forbids. Every claim it makes is one the independent verifier
/// (`crate::verify::spp`) re-derives from the IR, so an honest proposal over a
/// genuinely vectorizable loop is admitted and a proposal the evidence does not
/// support is rejected — the scalar path is kept either way it is wrong.
///
/// This is deliberately *not* an optimizer. It never widens an extent past the
/// proven bounds, never claims `Independent` without an established `NoAlias`,
/// and declines (rather than guessing) when the request describes nothing it
/// can vectorize. The proposer's job is to be honest; the verifier's job is to
/// be the gate.
pub fn conservative_vectorize(
    req: &SPPRequest,
    established: &HashMap<grammar::FactId, grammar::Fact>,
) -> SPPResult {
    // Nothing to vectorize: no declared access. Decline rather than invent one.
    if req.accesses.is_empty() {
        return declined(TransformId::VECTORIZE, RejectionReason::UnsupportedDomain);
    }

    // Vector width from the capabilities the request actually carries. A wider
    // width than the evidence supports is caught by the verifier's extent
    // check (fail closed), but proposing the baseline width keeps an honest
    // proposal admissible on the common case.
    let width = if req.cpu_caps.avx512 {
        8
    } else if req.cpu_caps.avx2 {
        4
    } else {
        2
    };

    // Required facts = exactly the established proofs sent with the request.
    // The adapter never fabricates one, and the verifier re-derives each.
    let required_facts: Vec<FactId> = req.established_facts.clone();

    // One correctly-kinded witness per required fact. The kind comes from the
    // same function the verifier checks with, so an honest proposal is never
    // rejected for a mismatched kind. A fact with no derivable kind (or one
    // absent from the established set) is skipped here and caught by the
    // verifier's own gate — never silently witnessed with a guessed kind.
    let mut witnesses = Vec::with_capacity(required_facts.len());
    for (n, fid) in required_facts.iter().enumerate() {
        let gid = fid.to_grammar();
        let kind = match established.get(&gid) {
            Some(fact) => match crate::verify::spp::witness_kind_for_fact(fact) {
                Some(k) => k,
                None => continue,
            },
            None => continue,
        };
        witnesses.push(Witness {
            id: WitnessId((n as u32) + 1),
            fact: *fid,
            kind,
            payload: Vec::new(),
        });
    }

    // Relations: claim `Independent` only between distinct arrays whose
    // non-aliasing is an established, re-derivable proof. Same-array or
    // unproven pairs are left unclaimed — the verifier checks what is claimed
    // and the scalar path covers the rest.
    let no_alias = |a: ValueId, b: ValueId| {
        established.values().any(|f| matches!(f, grammar::Fact::NoAlias(x, y) if (*x == a && *y == b) || (*x == b && *y == a)))
    };
    let mut transformed_relations = Vec::new();
    for i in 0..req.accesses.len() {
        for j in (i + 1)..req.accesses.len() {
            let (a, b) = (&req.accesses[i], &req.accesses[j]);
            if a.array != b.array && no_alias(a.array, b.array) {
                transformed_relations.push(AccessRelation {
                    a: a.clone(),
                    b: b.clone(),
                    kind: RelationKind::Independent,
                });
            }
        }
    }

    // Schedule: the region's own instruction order (the request's effect list
    // is exactly that, in block order). An identity schedule reorders nothing,
    // so it can never invert a non-commuting pair or violate SSA respect.
    let schedule = Schedule {
        order: req.effects.iter().map(|(inst, _)| *inst).collect(),
    };

    SPPResult {
        transform: TransformId::VECTORIZE,
        accepted: true,
        schedule: Some(schedule),
        vectorization: Some(VectorizationPlan {
            width,
            lanes: req.accesses.clone(),
            // A declared scalar remainder is sound for any trip count; the
            // verifier still checks the vector body's extent against the
            // proven bounds.
            tail: TailHandling::ScalarRemainder,
        }),
        unroll_tile: None,
        parallel: None,
        transformed_relations,
        required_facts,
        witnesses,
        metadata: BTreeMap::from([("vector_width".to_string(), width.to_string())]),
        rejection_reasons: Vec::new(),
    }
}

/// A declined candidate: no transform, with the reason SPP would report.
fn declined(transform: TransformId, reason: RejectionReason) -> SPPResult {
    SPPResult {
        transform,
        accepted: false,
        schedule: None,
        vectorization: None,
        unroll_tile: None,
        parallel: None,
        transformed_relations: Vec::new(),
        required_facts: Vec::new(),
        witnesses: Vec::new(),
        metadata: BTreeMap::new(),
        rejection_reasons: vec![reason],
    }
}

#[derive(Debug, Clone, Default)]
pub struct SubjectRemap {
    pub values: HashMap<ValueId, ValueId>,
    pub blocks: HashMap<BlockId, BlockId>,
    pub loops: HashMap<LoopId, LoopId>,
    pub insts: HashMap<InstId, InstId>,
    /// Proof-ID mapping after inlining / cloning / loop rewriting / SROA.
    ///
    /// **Never identity-mapped.** A proof established about a pre-transform
    /// subject is not a proof about the post-transform subject: reusing a
    /// stale `FactId` would attach the wrong proof to a rewritten value.
    /// [`SubjectRemap::remap_fact`] therefore returns `Option`, and every
    /// unchecked remap *drops* unmapped facts (fail closed).
    pub facts: HashMap<FactId, FactId>,
}
impl SubjectRemap {
    pub fn remap_value(&self, v: ValueId) -> ValueId { self.values.get(&v).copied().unwrap_or(v) }
    pub fn remap_block(&self, b: BlockId) -> BlockId { self.blocks.get(&b).copied().unwrap_or(b) }
    pub fn remap_loop(&self, l: LoopId) -> LoopId { self.loops.get(&l).copied().unwrap_or(l) }
    pub fn remap_inst(&self, i: InstId) -> InstId { self.insts.get(&i).copied().unwrap_or(i) }
    /// Map a proof ID. `None` = no post-transform proof corresponds to it;
    /// callers must treat that as "not established", never as "unchanged".
    pub fn remap_fact(&self, f: FactId) -> Option<FactId> { self.facts.get(&f).copied() }

    /// Lossy request remap: unmapped proof IDs are **dropped** from
    /// `established_facts` (a proof with no post-transform counterpart is not
    /// established in the new context). Prefer
    /// [`SubjectRemap::remap_request_checked`] on the transform path.
    pub fn remap_request(&self, req: &SPPRequest) -> SPPRequest {
        SPPRequest {
            world_id: req.world_id,
            loop_id: self.remap_loop(req.loop_id),
            header: self.remap_block(req.header),
            domain: req.domain.iter().map(|(v, r)| (self.remap_value(*v), r.clone())).collect(),
            induction_vars: req.induction_vars.iter().map(|a| AffineRelation { var: self.remap_value(a.var), stride: a.stride, base: a.base }).collect(),
            accesses: req.accesses.iter().map(|a| MemoryAccess { buffer: a.buffer, array: self.remap_value(a.array), index: self.remap_value(a.index), write: a.write }).collect(),
            alias_classes: req.alias_classes.iter().map(|(v, c)| (self.remap_value(*v), *c)).collect(),
            effects: req.effects.iter().map(|(i, c)| (self.remap_inst(*i), *c)).collect(),
            types: req.types.iter().map(|(v, t)| (self.remap_value(*v), *t)).collect(),
            buffers: req.buffers.clone(),
            numeric_contract: req.numeric_contract.clone(),
            cpu_caps: req.cpu_caps,
            budgets: req.budgets,
            established_facts: req.established_facts.iter().filter_map(|f| self.remap_fact(*f)).collect(),
            profile_hints: req.profile_hints.clone(),
        }
    }

    /// Fail-closed request remap: any established proof without a
    /// post-transform mapping is an error (the request cannot be re-sent
    /// against a context where its proofs no longer hold).
    pub fn remap_request_checked(&self, req: &SPPRequest) -> Result<SPPRequest, RemapError> {
        for f in &req.established_facts {
            if self.remap_fact(*f).is_none() { return Err(RemapError::StaleFact(*f)); }
        }
        Ok(self.remap_request(req))
    }

    /// Lossy result remap: witnesses whose proof has no post-transform
    /// mapping are dropped together with their `required_facts` entry, so a
    /// stale proof can never survive as "witnessed".
    pub fn remap_result(&self, res: &SPPResult) -> SPPResult {
        let required: Vec<FactId> = res.required_facts.iter().filter_map(|f| self.remap_fact(*f)).collect();
        SPPResult {
            transform: res.transform,
            accepted: res.accepted,
            schedule: res.schedule.as_ref().map(|s| Schedule { order: s.order.iter().map(|i| self.remap_inst(*i)).collect() }),
            vectorization: res.vectorization.as_ref().map(|v| VectorizationPlan {
                width: v.width,
                lanes: v.lanes.iter().map(|a| MemoryAccess { buffer: a.buffer, array: self.remap_value(a.array), index: self.remap_value(a.index), write: a.write }).collect(),
                tail: v.tail,
            }),
            unroll_tile: res.unroll_tile.clone(),
            parallel: res.parallel.clone(),
            transformed_relations: res.transformed_relations.iter().map(|r| AccessRelation {
                a: MemoryAccess { buffer: r.a.buffer, array: self.remap_value(r.a.array), index: self.remap_value(r.a.index), write: r.a.write },
                b: MemoryAccess { buffer: r.b.buffer, array: self.remap_value(r.b.array), index: self.remap_value(r.b.index), write: r.b.write },
                kind: r.kind,
            }).collect(),
            required_facts: required.clone(),
            witnesses: res.witnesses.iter()
                .filter_map(|w| {
                    let f = self.remap_fact(w.fact)?;
                    if !required.contains(&f) { return None; }
                    Some(Witness { id: w.id, fact: f, kind: w.kind.clone(), payload: w.payload.clone() })
                })
                .collect(),
            metadata: res.metadata.clone(),
            rejection_reasons: res.rejection_reasons.clone(),
        }
    }

    /// Fail-closed result remap: any proof (required or witnessed) without a
    /// post-transform mapping is an error — the transform is discarded, not
    /// silently re-based on a stale proof.
    pub fn remap_result_checked(&self, res: &SPPResult) -> Result<SPPResult, RemapError> {
        for f in &res.required_facts {
            if self.remap_fact(*f).is_none() { return Err(RemapError::StaleFact(*f)); }
        }
        for w in &res.witnesses {
            match self.remap_fact(w.fact) {
                Some(_) => {}
                None => return Err(RemapError::StaleWitness { witness: w.id, fact: w.fact }),
            }
        }
        Ok(self.remap_result(res))
    }
}

/// Why a subject/proof could not be carried across a transform. Every variant
/// means "discard the transform", never "assume unchanged".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RemapError {
    /// A proof ID has no post-transform counterpart.
    StaleFact(FactId),
    /// A witness is attached to a proof with no post-transform counterpart.
    StaleWitness { witness: WitnessId, fact: FactId },
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req() -> SPPRequest {
        SPPRequest {
            world_id: WorldId(1),
            loop_id: LoopId(0),
            header: BlockId(1),
            domain: vec![(ValueId(0), RangeProof { lo: 0, hi: 10 })],
            induction_vars: vec![AffineRelation { var: ValueId(0), stride: 1, base: 0 }],
            accesses: vec![
                MemoryAccess { buffer: BufferId(0), array: ValueId(1), index: ValueId(0), write: false },
                MemoryAccess { buffer: BufferId(0), array: ValueId(1), index: ValueId(0), write: true },
                MemoryAccess { buffer: BufferId(0), array: ValueId(1), index: ValueId(1), write: false },
            ],
            alias_classes: vec![(ValueId(1), AliasClassLocal::Top)],
            effects: vec![(InstId(2), EffectClass::Read)],
            types: vec![(ValueId(0), TypeTag::F64)],
            buffers: vec![BufferDesc { id: BufferId(0), elem: TypeTag::F64, len: Some(16), detachable: true }],
            numeric_contract: NumericContract { strict_fp: true, no_reassoc: true, no_fma_contraction: true },
            cpu_caps: CpuCaps { avx2: true, avx512: false, neon: false },
            budgets: Budgets { max_code_size: 4096, max_compile_ms: 10, max_unroll: 8 },
            established_facts: vec![FactId(0)],
            profile_hints: BTreeMap::new(),
        }
    }
    fn ok_result() -> SPPResult {
        SPPResult {
            transform: TransformId(0),
            accepted: true,
            schedule: Some(Schedule { order: vec![InstId(2)] }),
            vectorization: None,
            unroll_tile: None,
            parallel: None,
            transformed_relations: vec![],
            required_facts: vec![FactId(0)],
            witnesses: vec![Witness { id: WitnessId(0), fact: FactId(0), kind: WitnessKind::RangeProof, payload: vec![] }],
            metadata: BTreeMap::new(),
            rejection_reasons: vec![],
        }
    }
    fn known() -> std::collections::HashSet<TransformId> {
        let mut kt = std::collections::HashSet::new();
        kt.insert(TransformId(0));
        kt
    }

    #[test] fn valid_result_accepted() { assert!(validate_result_contract(&ok_result(), &req(), &known()).is_ok()); }
    #[test] fn accepted_without_plan_rejected() { let mut r = ok_result(); r.schedule = None; assert!(matches!(validate_result_contract(&r, &req(), &known()), Err(AdapterError::AcceptedWithoutPlan))); }
    #[test] fn unwitnessed_fact_rejected() { let mut r = ok_result(); r.witnesses.clear(); assert!(matches!(validate_result_contract(&r, &req(), &known()), Err(AdapterError::UnwitnessedFact(FactId(0))))); }
    #[test] fn stale_witness_rejected() { let mut r = ok_result(); r.witnesses.push(Witness { id: WitnessId(1), fact: FactId(99), kind: WitnessKind::AliasProof, payload: vec![] }); assert!(matches!(validate_result_contract(&r, &req(), &known()), Err(AdapterError::StaleWitness { .. }))); }
    #[test] fn dependency_violation_rejected() { let mut r = ok_result(); r.transformed_relations.push(AccessRelation { a: MemoryAccess { buffer: BufferId(0), array: ValueId(1), index: ValueId(0), write: true }, b: MemoryAccess { buffer: BufferId(0), array: ValueId(1), index: ValueId(1), write: false }, kind: RelationKind::Independent }); assert!(matches!(validate_result_contract(&r, &req(), &known()), Err(AdapterError::DependencyViolation))); }
    #[test] fn unknown_transform_rejected() { let kt = std::collections::HashSet::new(); assert!(matches!(validate_result_contract(&ok_result(), &req(), &kt), Err(AdapterError::UnknownTransform(_)))); }
    #[test] fn reject_falls_back_to_scalar() { let mut r = ok_result(); r.accepted = false; r.rejection_reasons.push(RejectionReason::BudgetExceeded); assert_eq!(on_reject(&r), Fallback::Scalar); }

    // --- new trust-boundary checks -------------------------------------------------
    #[test] fn unestablished_fact_rejected() {
        // SPP may only rely on proofs JX-IR already established.
        let mut r = ok_result();
        r.required_facts.push(FactId(42));
        r.witnesses.push(Witness { id: WitnessId(1), fact: FactId(42), kind: WitnessKind::AliasProof, payload: vec![] });
        assert!(matches!(validate_result_contract(&r, &req(), &known()), Err(AdapterError::UnestablishedFact(FactId(42)))));
    }
    #[test] fn unknown_access_lane_rejected() {
        let mut r = ok_result();
        r.vectorization = Some(VectorizationPlan {
            width: 2,
            lanes: vec![MemoryAccess { buffer: BufferId(0), array: ValueId(1), index: ValueId(7), write: false }],
            tail: TailHandling::ScalarRemainder,
        });
        assert!(matches!(validate_result_contract(&r, &req(), &known()), Err(AdapterError::UnknownAccess { .. })));
    }
    #[test] fn unsupported_vector_width_rejected() {
        let mut r = ok_result();
        r.vectorization = Some(VectorizationPlan {
            width: 8,
            lanes: vec![MemoryAccess { buffer: BufferId(0), array: ValueId(1), index: ValueId(0), write: false }],
            tail: TailHandling::ScalarRemainder,
        });
        assert!(matches!(validate_result_contract(&r, &req(), &known()), Err(AdapterError::UnsupportedVectorWidth(8))));
    }
    #[test] fn duplicate_witness_rejected() {
        let mut r = ok_result();
        r.witnesses.push(Witness { id: WitnessId(0), fact: FactId(0), kind: WitnessKind::RangeProof, payload: vec![1] });
        assert!(matches!(validate_result_contract(&r, &req(), &known()), Err(AdapterError::DuplicateWitness(WitnessId(0)))));
    }
    #[test] fn reassociation_under_strict_contract_rejected() {
        let mut r = ok_result();
        r.metadata.insert("reassociated".into(), "true".into());
        assert!(matches!(validate_result_contract(&r, &req(), &known()), Err(AdapterError::NumericContractViolation(_))));
    }
    #[test] fn degenerate_vector_plan_rejected() {
        let mut r = ok_result();
        r.vectorization = Some(VectorizationPlan { width: 0, lanes: vec![], tail: TailHandling::None });
        assert!(matches!(validate_result_contract(&r, &req(), &known()), Err(AdapterError::EmptyPlan)));
    }
    #[test] fn zero_chunk_parallel_plan_rejected() {
        let mut r = ok_result();
        r.parallel = Some(ParallelPlan { chunks: 0 });
        assert!(matches!(validate_result_contract(&r, &req(), &known()), Err(AdapterError::EmptyPlan)));
    }

    // --- request builder -----------------------------------------------------------
    fn region() -> LoopRegion {
        LoopRegion {
            header: BlockId(1),
            blocks: vec![BlockId(1), BlockId(2)],
            domain: vec![(ValueId(0), RangeProof { lo: 0, hi: 15 })],
            induction_vars: vec![AffineRelation { var: ValueId(0), stride: 1, base: 0 }],
            accesses: vec![MemoryAccess { buffer: BufferId(0), array: ValueId(1), index: ValueId(0), write: false }],
            buffers: vec![BufferDesc { id: BufferId(0), elem: TypeTag::F64, len: None, detachable: true }],
            effects: vec![(InstId(2), EffectClass::Read)],
            types: vec![(ValueId(0), TypeTag::F64)],
            alias_classes: vec![(ValueId(1), AliasClassLocal::Element)],
        }
    }
    fn builder() -> RequestBuilder {
        RequestBuilder::new(
            WorldId(1),
            LoopId(0),
            NumericContract { strict_fp: true, no_reassoc: true, no_fma_contraction: true },
            CpuCaps { avx2: true, avx512: false, neon: false },
            Budgets { max_code_size: 4096, max_compile_ms: 10, max_unroll: 8 },
        )
    }
    #[test] fn builder_builds_request_from_region() {
        let r = builder().build(&region()).unwrap();
        assert_eq!(r.header, BlockId(1));
        assert_eq!(r.accesses.len(), 1);
        assert_eq!(r.buffers.len(), 1);
        assert!(r.established_facts.is_empty());
    }
    #[test] fn builder_sends_only_established_facts() {
        let mut b = builder();
        let w = b.established_fact(grammar::FactId(7));
        assert_eq!(w, FactId(7));
        assert_eq!(b.established_facts(), &[FactId(7)]);
        // A profile observation is a labeled cost hint, never a fact.
        b.cost_hint("loop_hotness", "0.91");
        assert_eq!(b.established_facts(), &[FactId(7)]);
        let r = b.build(&region()).unwrap();
        assert_eq!(r.established_facts, vec![FactId(7)]);
        assert_eq!(r.profile_hints.get("loop_hotness").map(String::as_str), Some("0.91"));
    }
    #[test] fn builder_rejects_unknown_buffer() {
        let mut reg = region();
        reg.accesses.push(MemoryAccess { buffer: BufferId(9), array: ValueId(1), index: ValueId(0), write: false });
        assert!(matches!(builder().build(&reg), Err(BuildRequestError::UnknownBuffer(BufferId(9)))));
    }
    #[test] fn builder_rejects_unsupported_index() {
        let mut reg = region();
        reg.accesses.push(MemoryAccess { buffer: BufferId(0), array: ValueId(1), index: ValueId(42), write: false });
        assert!(matches!(builder().build(&reg), Err(BuildRequestError::UnsupportedIndex(ValueId(42)))));
    }
    #[test] fn builder_rejects_empty_region() {
        let mut reg = region();
        reg.blocks.clear();
        assert!(matches!(builder().build(&reg), Err(BuildRequestError::EmptyRegion)));
    }
    #[test] fn fact_id_bridge_is_lossless() {
        let g = grammar::FactId(u64::MAX - 1);
        let w = FactId::from(g);
        assert_eq!(w.0, g.0);
        assert_eq!(w.to_grammar(), g);
    }
    #[test] fn element_type_tag_is_conservative() {
        assert_eq!(element_type_tag("Float64Array"), TypeTag::F64);
        assert_eq!(element_type_tag("Int32Array"), TypeTag::I32);
        assert_eq!(element_type_tag("Float32Array"), TypeTag::Unknown);
        assert_eq!(element_type_tag("DataView"), TypeTag::Unknown);
    }
    #[test]
    fn collect_typed_array_region_reads_real_ops() {
        let mut f = PcssaFunction::new(BlockId(0));
        f.blocks.insert(BlockId(0), vec![InstId(0), InstId(1), InstId(2)]);
        f.insts.insert(InstId(0), PcOp::TypedArrayKind { arr: ValueId(1), kind: "Float64Array" });
        f.insts.insert(InstId(1), PcOp::TypedArrayLoad { arr: ValueId(1), idx: ValueId(2) });
        f.insts.insert(InstId(2), PcOp::TypedArrayStore { arr: ValueId(1), idx: ValueId(2), val: ValueId(3) });
        let (accesses, buffers) = collect_typed_array_region(&f, &[BlockId(0)]);
        assert_eq!(accesses.len(), 2);
        assert!(accesses.iter().any(|a| !a.write));
        assert!(accesses.iter().any(|a| a.write));
        // The array value travels with each access (it is the subject of the
        // NonNull/StableBacking facts the verifier will demand).
        assert!(accesses.iter().all(|a| a.array == ValueId(1)));
        assert_eq!(buffers.len(), 1);
        // Conservative: no length fact is read here, and the buffer stays
        // detachable unless a StableBacking-class fact says otherwise.
        assert_eq!(buffers[0].elem, TypeTag::F64);
        assert_eq!(buffers[0].len, None);
        assert!(buffers[0].detachable);
    }

    // --- subject remap (never reuse stale proof IDs) --------------------------------
    #[test] fn remap_after_clone() {
        let mut rm = SubjectRemap::default();
        rm.values.insert(ValueId(0), ValueId(100));
        rm.blocks.insert(BlockId(1), BlockId(50));
        rm.loops.insert(LoopId(0), LoopId(7));
        let r2 = rm.remap_request(&req());
        assert_eq!(r2.loop_id, LoopId(7));
        assert_eq!(r2.header, BlockId(50));
        assert_eq!(r2.domain[0].0, ValueId(100));
    }
    #[test] fn remap_drops_unmapped_facts() {
        let mut rm = SubjectRemap::default();
        rm.facts.insert(FactId(0), FactId(50));
        let r2 = rm.remap_request(&req());
        // FactId(0) maps to 50; anything unmapped is dropped, never reused.
        assert_eq!(r2.established_facts, vec![FactId(50)]);
    }
    #[test] fn remap_request_checked_rejects_stale_fact() {
        let mut rm = SubjectRemap::default();
        rm.facts.insert(FactId(0), FactId(50));
        let mut r = req();
        r.established_facts.push(FactId(9)); // no post-transform counterpart
        assert!(matches!(rm.remap_request_checked(&r), Err(RemapError::StaleFact(FactId(9)))));
    }
    #[test] fn remap_result_checked_rejects_stale_witness() {
        let mut rm = SubjectRemap::default();
        rm.facts.insert(FactId(0), FactId(50));
        let mut res = ok_result();
        // Witness-only staleness: the proof was never required, but the
        // witness still points at a proof with no post-transform mapping.
        res.witnesses.push(Witness { id: WitnessId(1), fact: FactId(9), kind: WitnessKind::AliasProof, payload: vec![] });
        assert!(matches!(rm.remap_result_checked(&res), Err(RemapError::StaleWitness { witness: WitnessId(1), fact: FactId(9) })));
    }
    #[test] fn remap_result_drops_stale_witness_and_keeps_mapped() {
        let mut rm = SubjectRemap::default();
        rm.facts.insert(FactId(0), FactId(50));
        let mut res = ok_result();
        res.required_facts.push(FactId(9));
        res.witnesses.push(Witness { id: WitnessId(1), fact: FactId(9), kind: WitnessKind::AliasProof, payload: vec![] });
        let out = rm.remap_result(&res);
        assert_eq!(out.required_facts, vec![FactId(50)]);
        assert_eq!(out.witnesses.len(), 1);
        assert_eq!(out.witnesses[0].fact, FactId(50));
    }
    #[test] fn serde_roundtrip() {
        let r = ok_result();
        let b = bincode::serialize(&r).unwrap();
        let back: SPPResult = bincode::deserialize(&b).unwrap();
        assert_eq!(r, back);
        let rq = req();
        let bq = bincode::serialize(&rq).unwrap();
        let backq: SPPRequest = bincode::deserialize(&bq).unwrap();
        assert_eq!(rq, backq);
    }
}
