// Profile-Guided Variant Selection — M4 First Release Candidate (BASELINE.md M4)
//
// Per BASELINE M4: Per-unit artifact reuse, offline profile-guided selection,
// startup layout, only native variants justified by corpus.
//
// This module implements cost/benefit analysis for selecting which functions
// should have native variants based on execution profiles.

use crate::artifact::format::{NativeVariant, TargetFeatures};
use crate::artifact::cache::CachedVariant;
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::path::Path;

/// Unique identifier for a shape (object layout).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct ShapeId(pub u64);

/// Type feedback observed at a value slot.
/// Note: Float64 uses ordered bits for Eq/Hash (NaN != NaN, but we use bit pattern)
#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum TypeFeedback {
    Undefined,
    Null,
    Boolean,
    Int32(i32),
    Float64(u64), // Store as raw bits for Eq/Hash
    String,
    Symbol,
    Object(ShapeId),
    Function(u32), // func_id
    Array,
    TypedArray(u8), // element kind
    Unknown,
}

/// Shape feedback for property access.
#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct ShapeFeedback {
    pub shape_id: ShapeId,
    pub property_name: String,
    pub offset: u32,
    pub is_stable: bool,
}

/// A hot execution path through a function.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct HotPath {
    pub blocks: Vec<u32>, // block IDs in order
    pub frequency: u64,
    pub entry_pc: u32,
    pub exit_pc: u32,
}

/// Execution profile for a single function.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ExecutionProfile {
    pub func_id: u32,
    pub call_count: u64,
    pub total_time_ns: u64,
    pub hot_paths: Vec<HotPath>,
    pub type_feedback: HashMap<u32, TypeFeedback>, // slot -> dominant type
    pub shape_feedback: HashMap<u32, ShapeFeedback>, // slot -> dominant shape
    pub bytecode_size: usize,
    pub has_native_variant: bool,
    pub native_variant_hash: Option<[u8; 32]>,
}

/// Aggregate profile across the entire corpus.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CorpusProfile {
    pub total_functions: u32,
    pub hot_functions: Vec<u32>, // top 20% by call_count * time
    pub common_types: HashMap<TypeFeedback, u64>,
    pub common_shapes: HashMap<ShapeId, u64>,
    pub total_calls: u64,
    pub total_time_ns: u64,
    pub profile_version: u32,
}

/// Cost/benefit analysis for a native variant.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct VariantJustification {
    pub func_id: u32,
    pub variant_hash: [u8; 32],
    pub estimated_speedup: f64,
    pub code_size_bytes: usize,
    pub compilation_time_ms: u64,
    pub benefit_score: f64, // speedup * frequency / (code_size + compilation_cost)
    pub is_justified: bool,
    pub reason: String,
}

/// Profile-guided variant selector.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ProfileGuidedSelector {
    pub profiles: HashMap<u32, ExecutionProfile>, // func_id -> profile
    pub corpus: CorpusProfile,
    /// Minimum call count to consider a function "hot"
    pub hot_threshold_calls: u64,
    /// Minimum total time (ns) to consider a function "hot"
    pub hot_threshold_time_ns: u64,
    /// Maximum code size budget for native variants (bytes)
    pub code_size_budget: usize,
    /// Maximum compilation time budget (ms)
    pub compilation_time_budget_ms: u64,
    /// Minimum benefit score to justify native compilation
    pub min_benefit_score: f64,
}

impl Default for ProfileGuidedSelector {
    fn default() -> Self {
        Self::new()
    }
}

impl ProfileGuidedSelector {
    /// Create a new selector with default thresholds.
    pub fn new() -> Self {
        ProfileGuidedSelector {
            profiles: HashMap::new(),
            corpus: CorpusProfile {
                total_functions: 0,
                hot_functions: Vec::new(),
                common_types: HashMap::new(),
                common_shapes: HashMap::new(),
                total_calls: 0,
                total_time_ns: 0,
                profile_version: 1,
            },
            hot_threshold_calls: 1000,
            hot_threshold_time_ns: 1_000_000, // 1ms
            code_size_budget: 50_000_000, // 50MB
            compilation_time_budget_ms: 30_000, // 30 seconds
            min_benefit_score: 1.0,
        }
    }

    /// Create a selector with custom thresholds.
    pub fn with_thresholds(
        hot_threshold_calls: u64,
        hot_threshold_time_ns: u64,
        code_size_budget: usize,
        compilation_time_budget_ms: u64,
        min_benefit_score: f64,
    ) -> Self {
        ProfileGuidedSelector {
            profiles: HashMap::new(),
            corpus: CorpusProfile {
                total_functions: 0,
                hot_functions: Vec::new(),
                common_types: HashMap::new(),
                common_shapes: HashMap::new(),
                total_calls: 0,
                total_time_ns: 0,
                profile_version: 1,
            },
            hot_threshold_calls,
            hot_threshold_time_ns,
            code_size_budget,
            compilation_time_budget_ms,
            min_benefit_score,
        }
    }

    /// Record an execution of a function.
    pub fn record_execution(&mut self, func_id: u32, time_ns: u64, path: HotPath) {
        let profile = self.profiles.entry(func_id).or_insert_with(|| ExecutionProfile {
            func_id,
            call_count: 0,
            total_time_ns: 0,
            hot_paths: Vec::new(),
            type_feedback: HashMap::new(),
            shape_feedback: HashMap::new(),
            bytecode_size: 0,
            has_native_variant: false,
            native_variant_hash: None,
        });

        profile.call_count += 1;
        profile.total_time_ns += time_ns;

        // Update hot paths (keep top 10 by frequency)
        let mut paths = profile.hot_paths.clone();
        paths.push(path);
        paths.sort_by_key(|p| std::cmp::Reverse(p.frequency));
        if paths.len() > 10 {
            paths.truncate(10);
        }
        profile.hot_paths = paths;

        // Update corpus totals
        self.corpus.total_calls += 1;
        self.corpus.total_time_ns += time_ns;
    }

    /// Record type feedback for a value slot.
    pub fn record_type_feedback(&mut self, func_id: u32, slot: u32, ty: TypeFeedback) {
        if let Some(profile) = self.profiles.get_mut(&func_id) {
            profile.type_feedback.insert(slot, ty.clone());
            *self.corpus.common_types.entry(ty).or_insert(0) += 1;
        }
    }

    /// Record shape feedback for a property access.
    pub fn record_shape_feedback(&mut self, func_id: u32, slot: u32, shape: ShapeFeedback) {
        if let Some(profile) = self.profiles.get_mut(&func_id) {
            profile.shape_feedback.insert(slot, shape.clone());
            *self.corpus.common_shapes.entry(shape.shape_id).or_insert(0) += 1;
        }
    }

    /// Finalize the corpus profile (compute hot functions, etc.).
    pub fn finalize(&mut self) -> CorpusProfile {
        self.corpus.total_functions = self.profiles.len() as u32;

        // Compute hot functions: top 20% by call_count * total_time_ns
        let mut func_scores: Vec<(u32, u128)> = self.profiles.iter()
            .map(|(fid, p)| (*fid, (p.call_count as u128) * (p.total_time_ns as u128)))
            .collect();
        func_scores.sort_by_key(|(_, score)| std::cmp::Reverse(*score));

        let hot_count = (self.corpus.total_functions as usize * 20 / 100).max(1);
        self.corpus.hot_functions = func_scores.into_iter()
            .take(hot_count)
            .map(|(fid, _)| fid)
            .collect();

        self.corpus.profile_version += 1;
        self.corpus.clone()
    }

    /// Select which native variants to use based on profiles.
    /// Returns the subset of available variants that are justified by the profile.
    pub fn select_variants(&self, available: &[NativeVariant]) -> Vec<NativeVariant> {
        let mut justified = Vec::new();
        let mut total_code_size = 0usize;
        let mut total_compilation_time = 0u64;

        // Score each available variant
        let mut scored: Vec<VariantJustification> = available.iter()
            .filter_map(|v| self.justify_variant(v))
            .collect();

        // Sort by benefit score descending
        scored.sort_by(|a, b| b.benefit_score.partial_cmp(&a.benefit_score).unwrap_or(std::cmp::Ordering::Equal));

        // Select variants within budget
        for justification in scored {
            if total_code_size + justification.code_size_bytes > self.code_size_budget {
                break;
            }
            if total_compilation_time + justification.compilation_time_ms > self.compilation_time_budget_ms {
                break;
            }
            if !justification.is_justified {
                break;
            }

            // Find the original variant
            if let Some(variant) = available.iter().find(|v| v.func_id == justification.func_id) {
                justified.push(variant.clone());
                total_code_size += justification.code_size_bytes;
                total_compilation_time += justification.compilation_time_ms;
            }
        }

        justified
    }

    /// Analyze whether a specific native variant is justified by the profile.
    pub fn justify_native(&self, variant: &NativeVariant) -> bool {
        self.justify_variant(variant).map(|j| j.is_justified).unwrap_or(false)
    }

    /// Get detailed justification for a variant.
    pub fn justify_variant(&self, variant: &NativeVariant) -> Option<VariantJustification> {
        let profile = self.profiles.get(&variant.func_id)?;
        
        // Estimate speedup based on profile characteristics
        let estimated_speedup = self.estimate_speedup(profile, variant);
        
        // Estimate code size (use actual if available, otherwise estimate)
        let code_size_bytes = variant.code.len();
        
        // Estimate compilation time (rough heuristic: 1ms per KB of bytecode)
        let compilation_time_ms = (profile.bytecode_size / 1024).max(1) as u64;
        
        // Calculate benefit score
        let frequency_weight = (profile.call_count as f64).ln().max(1.0);
        let time_weight = (profile.total_time_ns as f64 / 1_000_000.0).max(1.0); // ms
        let benefit_score = estimated_speedup * frequency_weight * time_weight / 
            ((code_size_bytes as f64 / 1024.0).max(1.0) + (compilation_time_ms as f64 / 1000.0).max(1.0));

        let is_justified = benefit_score >= self.min_benefit_score
            && profile.call_count >= self.hot_threshold_calls
            && profile.total_time_ns >= self.hot_threshold_time_ns;

        let reason = if !is_justified {
            if profile.call_count < self.hot_threshold_calls {
                format!("below call threshold ({} < {})", profile.call_count, self.hot_threshold_calls)
            } else if profile.total_time_ns < self.hot_threshold_time_ns {
                format!("below time threshold ({}ns < {}ns)", profile.total_time_ns, self.hot_threshold_time_ns)
            } else {
                format!("benefit score too low ({:.2} < {:.2})", benefit_score, self.min_benefit_score)
            }
        } else {
            format!("justified: speedup={:.2}x, calls={}, time={}ms, score={:.2}", 
                estimated_speedup, profile.call_count, profile.total_time_ns / 1_000_000, benefit_score)
        };

        Some(VariantJustification {
            func_id: variant.func_id,
            variant_hash: blake3::hash(&variant.code).into(),
            estimated_speedup,
            code_size_bytes,
            compilation_time_ms,
            benefit_score,
            is_justified,
            reason,
        })
    }

    /// Estimate speedup for a function based on its profile and the native variant.
    fn estimate_speedup(&self, profile: &ExecutionProfile, variant: &NativeVariant) -> f64 {
        let mut speedup = 1.0;

        // Base speedup from native compilation
        speedup *= 2.0; // Conservative base speedup

        // Bonus for type stability
        let stable_types = profile.type_feedback.values().filter(|t| {
            !matches!(t, TypeFeedback::Unknown)
        }).count();
        if stable_types > 0 {
            speedup *= 1.0 + (stable_types as f64 * 0.1).min(0.5);
        }

        // Bonus for shape stability
        let stable_shapes = profile.shape_feedback.values().filter(|s| s.is_stable).count();
        if stable_shapes > 0 {
            speedup *= 1.0 + (stable_shapes as f64 * 0.15).min(0.5);
        }

        // Bonus for hot paths (loop-heavy code benefits more)
        let has_hot_loops = profile.hot_paths.iter().any(|p| {
            // Simple heuristic: path with many blocks likely has loops
            p.blocks.len() > 5 && p.frequency > profile.call_count / 10
        });
        if has_hot_loops {
            speedup *= 1.5;
        }

        // Bonus for SIMD-capable target features
        if variant.target_features.features.iter().any(|f| f.contains("avx") || f.contains("sse") || f.contains("neon")) {
            // Check if function has numeric operations that could benefit
            let has_numeric = profile.type_feedback.values().any(|t| {
                matches!(t, TypeFeedback::Int32(_) | TypeFeedback::Float64(_) | TypeFeedback::TypedArray(_))
            });
            if has_numeric {
                speedup *= 1.3;
            }
        }

        // Cap at reasonable maximum
        speedup.min(10.0)
    }

    /// Get all justifications for available variants (for debugging/analysis).
    pub fn get_all_justifications(&self, available: &[NativeVariant]) -> Vec<VariantJustification> {
        available.iter()
            .filter_map(|v| self.justify_variant(v))
            .collect()
    }

    /// Save selector state to disk.
    pub fn save(&self, path: &Path) -> Result<(), std::io::Error> {
        let data = bincode::serialize(self).map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
        std::fs::write(path, data)
    }

    /// Load selector state from disk.
    pub fn load(path: &Path) -> Result<Self, std::io::Error> {
        let data = std::fs::read(path)?;
        let selector: ProfileGuidedSelector = bincode::deserialize(&data)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
        Ok(selector)
    }
}

impl CorpusProfile {
    /// Check if a function is in the hot set.
    pub fn is_hot(&self, func_id: u32) -> bool {
        self.hot_functions.contains(&func_id)
    }

    /// Get the most common type feedback.
    pub fn dominant_type(&self) -> Option<TypeFeedback> {
        self.common_types.iter()
            .max_by_key(|(_, count)| *count)
            .map(|(t, _)| t.clone())
    }

    /// Get the most common shape.
    pub fn dominant_shape(&self) -> Option<ShapeId> {
        self.common_shapes.iter()
            .max_by_key(|(_, count)| *count)
            .map(|(s, _)| *s)
    }
}

// ---------------------------------------------------------------------------
// Native variant selection — BASELINE M3 ("missing native variants → all
// correct") and M4 ("per-unit artifact reuse, offline profile-guided
// selection, only native variants justified by corpus").
//
// An artifact may carry several native variants for one function: one per
// backend (llvm/cranelift) and one per CPU feature set. Choosing between them
// is a *host* question, never a profile question: a variant the host cannot
// execute is not a slower variant, it is an illegal instruction. So the rules
// here are pure capability matching — ABI, architecture, backend tag, CPU
// features — and every refusal names the function, the reason and the
// fallback. The profile-guided selector below answers a different question
// (which functions are *worth* a native variant at all) and its answers are
// cost hints, never proofs: nothing here admits a unit, and nothing here
// weakens the verifier that does.
// ---------------------------------------------------------------------------

/// The namespaced prefix a backend tag carries inside
/// `TargetFeatures::features`. It is namespaced so it can never collide with
/// a real CPU feature name such as `avx2` (see
/// `crate::backend::cranelift::BACKEND_TAG`).
pub const BACKEND_TAG_PREFIX: &str = "backend=";

/// The backend an absent tag means: the one that has always been built.
pub const DEFAULT_BACKEND: &str = "llvm";

/// Every `backend=` tag a feature list carries, in list order.
pub fn backend_tags(features: &[String]) -> Vec<String> {
    features
        .iter()
        .filter_map(|f| f.strip_prefix(BACKEND_TAG_PREFIX).map(|n| n.to_string()))
        .collect()
}

/// The CPU features a feature list carries, with every backend tag removed.
pub fn cpu_features_of(features: &[String]) -> Vec<String> {
    features
        .iter()
        .filter(|f| !f.starts_with(BACKEND_TAG_PREFIX))
        .cloned()
        .collect()
}

/// The backend a variant was built by: its tag, or [`DEFAULT_BACKEND`] when it
/// carries none. Mirrors `NativeBackend::from_features` so the artifact and
/// the dispatcher agree on what an untagged variant means.
pub fn backend_of(features: &[String]) -> String {
    backend_tags(features)
        .first()
        .cloned()
        .unwrap_or_else(|| DEFAULT_BACKEND.to_string())
}

/// Normalize a CPU feature name so two spellings of the same feature compare
/// equal. Cranelift reports its ISA flags as `has_avx2`; the host probe
/// reports `avx2`. `sse4_2` and `sse4.2` are the same instruction set. The
/// mapping is deliberately conservative: an unknown name normalizes to
/// itself, so an unrecognised feature is *missing* rather than silently
/// satisfied.
pub fn normalize_feature(name: &str) -> String {
    let stripped = name.strip_prefix("has_").unwrap_or(name);
    stripped.replace('_', ".")
}

/// What this process can execute: the architecture, the target triple, the
/// CPU features the host actually has, the runtime ABI fingerprint native
/// code must be built against, and the backend that was asked for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostCapabilities {
    pub arch: String,
    pub target_triple: String,
    /// Sorted, deduplicated host CPU features (see
    /// [`crate::artifact::cache::world::host_cpu_features`]).
    pub cpu_features: Vec<String>,
    pub abi_fingerprint: [u8; 32],
    /// Backend name (`"llvm"` / `"cranelift"`) this process will run.
    pub backend: String,
}

impl HostCapabilities {
    /// This process's capabilities.
    pub fn current(abi_fingerprint: [u8; 32], backend: &str) -> Self {
        HostCapabilities {
            arch: std::env::consts::ARCH.to_string(),
            target_triple: crate::artifact::cache::world::current_target_triple(),
            cpu_features: crate::artifact::cache::world::host_cpu_features(),
            abi_fingerprint,
            backend: backend.to_string(),
        }
    }

    /// Whether the host has every feature in `required`. The error names the
    /// missing ones, sorted, so a diagnostic can say exactly what is absent.
    pub fn supports(&self, required: &[String]) -> Result<(), Vec<String>> {
        let host: HashSet<String> = self
            .cpu_features
            .iter()
            .map(|f| normalize_feature(f))
            .collect();
        let mut missing: Vec<String> = required
            .iter()
            .filter(|f| !host.contains(&normalize_feature(f)))
            .cloned()
            .collect();
        missing.sort();
        missing.dedup();
        if missing.is_empty() {
            Ok(())
        } else {
            Err(missing)
        }
    }
}

/// Why a native variant cannot be used on this host. Every variant is a
/// precise, actionable reason — never a bare "not available" — because the
/// caller's next step is to run the function on JX-VM bytecode instead.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VariantRejection {
    /// No native variant exists for this host at all.
    NoVariants,
    /// Built against a different runtime ABI fingerprint.
    AbiMismatch {
        func_id: u32,
        expected: [u8; 32],
        got: [u8; 32],
    },
    /// Built for a different architecture.
    ArchMismatch {
        func_id: u32,
        expected: String,
        got: String,
    },
    /// Built by a different backend than the one this process runs.
    BackendMismatch {
        func_id: u32,
        expected: String,
        got: String,
    },
    /// Carries more than one distinct backend tag: a malformed artifact, not
    /// something to guess at.
    AmbiguousBackendTag {
        func_id: u32,
        tags: Vec<String>,
    },
    /// Requires a CPU feature this host does not have.
    UnsupportedCpuFeatures {
        func_id: u32,
        missing: Vec<String>,
    },
    /// A cached record was refused by the cache itself: a world mismatch, a
    /// stale reclamation epoch, or bytes that do not hash to their key.
    CacheRefused {
        func_id: u32,
        detail: String,
    },
    /// The variant's recorded world does not match this process's world.
    WorldMismatch {
        func_id: u32,
        detail: String,
    },
}

impl VariantRejection {
    /// Ordering used when several variants are refused: the most fundamental
    /// reason wins, so a diagnostic never blames a missing CPU feature for
    /// what is really an ABI mismatch.
    pub fn priority(&self) -> u8 {
        match self {
            VariantRejection::NoVariants => 0,
            VariantRejection::AbiMismatch { .. } => 1,
            VariantRejection::ArchMismatch { .. } => 2,
            VariantRejection::BackendMismatch { .. } => 3,
            VariantRejection::AmbiguousBackendTag { .. } => 4,
            VariantRejection::UnsupportedCpuFeatures { .. } => 5,
            VariantRejection::CacheRefused { .. } => 6,
            VariantRejection::WorldMismatch { .. } => 7,
        }
    }

    /// The function this refusal is about.
    pub fn func_id(&self) -> Option<u32> {
        match self {
            VariantRejection::NoVariants => None,
            VariantRejection::AbiMismatch { func_id, .. }
            | VariantRejection::ArchMismatch { func_id, .. }
            | VariantRejection::BackendMismatch { func_id, .. }
            | VariantRejection::AmbiguousBackendTag { func_id, .. }
            | VariantRejection::UnsupportedCpuFeatures { func_id, .. }
            | VariantRejection::CacheRefused { func_id, .. }
            | VariantRejection::WorldMismatch { func_id, .. } => Some(*func_id),
        }
    }
}

impl std::fmt::Display for VariantRejection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            VariantRejection::NoVariants => write!(
                f,
                "no native variant present for this host; falling back to JX-VM bytecode"
            ),
            VariantRejection::AbiMismatch { func_id, expected, got } => write!(
                f,
                "func_id {func_id}: native variant was built for ABI {} but this process is {}; \
                 falling back to JX-VM bytecode",
                hex::encode(expected),
                hex::encode(got)
            ),
            VariantRejection::ArchMismatch { func_id, expected, got } => write!(
                f,
                "func_id {func_id}: native variant was built for {got} but this process is {expected}; \
                 falling back to JX-VM bytecode"
            ),
            VariantRejection::BackendMismatch { func_id, expected, got } => write!(
                f,
                "func_id {func_id}: native variant was built by the {got} backend but this process \
                 runs the {expected} backend; falling back to JX-VM bytecode"
            ),
            VariantRejection::AmbiguousBackendTag { func_id, tags } => write!(
                f,
                "func_id {func_id}: native variant carries conflicting backend tags {tags:?}; \
                 falling back to JX-VM bytecode"
            ),
            VariantRejection::UnsupportedCpuFeatures { func_id, missing } => write!(
                f,
                "func_id {func_id}: native variant requires CPU features this host does not have \
                 ({}) falling back to JX-VM bytecode",
                missing.join(", ")
            ),
            VariantRejection::CacheRefused { func_id, detail } => write!(
                f,
                "func_id {func_id}: the cached native unit was refused ({detail}); \
                 falling back to JX-VM bytecode"
            ),
            VariantRejection::WorldMismatch { func_id, detail } => write!(
                f,
                "func_id {func_id}: native variant's world does not match this process ({detail}); \
                 falling back to JX-VM bytecode"
            ),
        }
    }
}

/// Check one variant against the host. `Ok(())` means the variant may be
/// installed and executed here.
pub fn check_variant(
    variant: &NativeVariant,
    host: &HostCapabilities,
) -> Result<(), VariantRejection> {
    check_claim(
        variant.func_id,
        &variant.target_features,
        variant.abi_fingerprint,
        host,
    )
}

/// Check any variant-shaped claim — a packaged [`NativeVariant`] or a cached
/// record, which carries the same three facts without the code — against the
/// host.
///
/// The rules are capability rules only, in a fixed order so the refusal names
/// the most fundamental problem first: ABI, then architecture, then backend,
/// then CPU features. Nothing here admits a unit and nothing here substitutes
/// for the verifier.
pub fn check_claim(
    func_id: u32,
    target_features: &TargetFeatures,
    abi_fingerprint: [u8; 32],
    host: &HostCapabilities,
) -> Result<(), VariantRejection> {
    if abi_fingerprint != host.abi_fingerprint {
        return Err(VariantRejection::AbiMismatch {
            func_id,
            expected: host.abi_fingerprint,
            got: abi_fingerprint,
        });
    }
    if target_features.arch != host.arch {
        return Err(VariantRejection::ArchMismatch {
            func_id,
            expected: host.arch.clone(),
            got: target_features.arch.clone(),
        });
    }
    let tags = backend_tags(&target_features.features);
    if tags.len() > 1 {
        return Err(VariantRejection::AmbiguousBackendTag { func_id, tags });
    }
    let built_by = backend_of(&target_features.features);
    if built_by != host.backend {
        return Err(VariantRejection::BackendMismatch {
            func_id,
            expected: host.backend.clone(),
            got: built_by,
        });
    }
    if let Err(missing) = host.supports(&cpu_features_of(&target_features.features)) {
        return Err(VariantRejection::UnsupportedCpuFeatures { func_id, missing });
    }
    Ok(())
}

/// Check a variant's recorded world against the world this process would
/// compile it in. The world comparison is the cache's own: it names the
/// component that moved instead of collapsing two worlds into one verdict.
pub fn check_world(
    func_id: u32,
    recorded: &crate::artifact::cache::world::WorldManifest,
    current: &crate::artifact::cache::world::WorldManifest,
) -> Result<(), VariantRejection> {
    recorded
        .compare(current)
        .map_err(|m| VariantRejection::WorldMismatch {
            func_id,
            detail: m.to_string(),
        })
}

/// How specialized a usable variant is: more required CPU features means it
/// was built for a narrower, faster machine. Ties break on the code bytes so
/// the choice never depends on input order.
fn specificity(variant: &NativeVariant) -> (usize, &[u8]) {
    (
        claim_specificity(&variant.target_features.features),
        variant.code.as_slice(),
    )
}

/// How many CPU features a claim requires. Shared by the packaged-variant and
/// cached-record paths so "most specialized wins" means the same thing for
/// both.
pub fn claim_specificity(features: &[String]) -> usize {
    cpu_features_of(features).len()
}

/// Select the one variant to install for this host out of everything an
/// artifact carries.
///
/// The rules, in order:
/// 1. A variant must match the host's ABI fingerprint, architecture and
///    backend, and must not require a CPU feature the host lacks. Anything
///    else is refused — never installed and hoped to work.
/// 2. Among the variants that pass, the most specialized one wins: if the
///    artifact carries both a baseline and an AVX2 build of a function and
///    the host has AVX2, the AVX2 build is the one that runs.
/// 3. When nothing qualifies, the refusal names the most fundamental reason
///    (ABI before architecture before backend before CPU features), so the
///    diagnostic points at the real problem.
pub fn select_variant<'a>(
    variants: &'a [NativeVariant],
    host: &HostCapabilities,
) -> Result<&'a NativeVariant, VariantRejection> {
    if variants.is_empty() {
        return Err(VariantRejection::NoVariants);
    }
    let mut best: Option<&'a NativeVariant> = None;
    let mut worst: Option<VariantRejection> = None;
    for variant in variants {
        match check_variant(variant, host) {
            Ok(()) => {
                let take = match best {
                    None => true,
                    Some(cur) => specificity(variant) > specificity(cur),
                };
                if take {
                    best = Some(variant);
                }
            }
            Err(rejection) => {
                let take = match &worst {
                    None => true,
                    Some(cur) => rejection.priority() < cur.priority(),
                };
                if take {
                    worst = Some(rejection);
                }
            }
        }
    }
    match best {
        Some(v) => Ok(v),
        None => Err(worst.unwrap_or(VariantRejection::NoVariants)),
    }
}

/// What a load-time pass over an artifact's variants decided, per function.
#[derive(Debug, Clone)]
pub struct VariantClassification<'a> {
    /// func_id → the variant to install. A function appears here only when a
    /// variant exists that this host can actually execute.
    pub usable: std::collections::BTreeMap<u32, &'a NativeVariant>,
    /// Functions that have variants but none this host can run. These are
    /// the *missing native variants* of BASELINE M3: they run on JX-VM
    /// bytecode, and each carries the reason.
    pub refused: Vec<(u32, VariantRejection)>,
}

impl<'a> VariantClassification<'a> {
    /// The variant to install for `func_id`, if any.
    pub fn variant_for(&self, func_id: u32) -> Option<&'a NativeVariant> {
        self.usable.get(&func_id).copied()
    }

    /// Why `func_id` has no native variant here, if it has variants at all.
    pub fn refusal_for(&self, func_id: u32) -> Option<&VariantRejection> {
        self.refused
            .iter()
            .find(|(id, _)| *id == func_id)
            .map(|(_, r)| r)
    }
}

/// Partition an artifact's variants into the ones this host can run and the
/// ones it cannot. A function with several variants gets its best usable one;
/// a function with only unusable variants is reported once, with the most
/// fundamental reason.
pub fn classify_variants<'a>(
    variants: &'a [NativeVariant],
    host: &HostCapabilities,
) -> VariantClassification<'a> {
    let mut usable: std::collections::BTreeMap<u32, &'a NativeVariant> =
        std::collections::BTreeMap::new();
    let mut refused: Vec<(u32, VariantRejection)> = Vec::new();
    for variant in variants {
        match check_variant(variant, host) {
            Ok(()) => {
                let take = match usable.get(&variant.func_id) {
                    None => true,
                    Some(cur) => specificity(variant) > specificity(cur),
                };
                if take {
                    usable.insert(variant.func_id, variant);
                }
            }
            Err(rejection) => {
                let replace = match refused.iter().find(|(id, _)| *id == variant.func_id) {
                    None => true,
                    Some((_, cur)) => rejection.priority() < cur.priority(),
                };
                if replace {
                    refused.retain(|(id, _)| *id != variant.func_id);
                    refused.push((variant.func_id, rejection));
                }
            }
        }
    }
    refused.sort_by_key(|(id, _)| *id);
    VariantClassification { usable, refused }
}

/// The per-unit cache key for one function's native variant on this host.
///
/// The key names everything that makes two builds of the same function
/// different code: the architecture, the target triple, the backend and the
/// CPU feature set. A unit built for an AVX2 host and a unit built for a
/// baseline host therefore live under different keys in the same cache, and
/// a lookup on the wrong machine is a clean miss rather than a wrong answer.
pub fn variant_cache_key(func_id: u32, host: &HostCapabilities) -> [u8; 32] {
    blake3::hash(
        format!(
            "jx-native-variant|func_id={func_id}|arch={}|triple={}|backend={}|cpu={}",
            host.arch,
            host.target_triple,
            host.backend,
            host.cpu_features.join(",")
        )
        .as_bytes(),
    )
    .into()
}

// ---------------------------------------------------------------------------
// Offline profile-guided selection (M4)
// ---------------------------------------------------------------------------

/// What an offline, profile-guided selection pass decided.
///
/// The plan is a *build* decision: which functions get a native variant
/// inside a code-size budget. It is not an admission decision — a selected
/// function still has to pass the verifier, the guard recipes and the C4
/// machine-map check before any of its code is installed, and a function the
/// plan skips simply stays on JX-VM bytecode.
///
/// The plan is complete: `selected.len() + skipped.len()` is the number of
/// candidate variants, so nothing is dropped silently and every omission
/// carries the reason it was omitted.
#[derive(Debug, Clone)]
pub struct SelectionPlan {
    /// Chosen variants, best benefit first.
    pub selected: Vec<VariantJustification>,
    /// Everything not chosen, with the reason. A cold function is not a
    /// failure; it is a function the corpus did not pay for.
    pub skipped: Vec<VariantJustification>,
    /// The code-size budget the selection ran under.
    pub budget_bytes: usize,
    /// Total code size of the selected variants.
    pub selected_code_bytes: usize,
}

impl SelectionPlan {
    /// The variants the plan chose, in the artifact's own terms.
    pub fn selected_variants(&self, available: &[NativeVariant]) -> Vec<NativeVariant> {
        self.selected
            .iter()
            .filter_map(|j| {
                available
                    .iter()
                    .find(|v| v.func_id == j.func_id)
                    .cloned()
            })
            .collect()
    }

    /// Whether the whole selection fits the budget.
    pub fn within_budget(&self) -> bool {
        self.selected_code_bytes <= self.budget_bytes
    }
}

impl ProfileGuidedSelector {
    /// Offline selection: decide which of `available` get native variants
    /// within `budget_bytes`.
    ///
    /// **A profile is a cost hint, never a proof.** Nothing here admits a
    /// unit, weakens a check, or overrides the verifier: it only orders
    /// candidates by measured benefit and stops at the budget. A function
    /// this plan skips runs on JX-VM bytecode, which is always correct.
    pub fn plan_offline(
        &self,
        available: &[NativeVariant],
        budget_bytes: usize,
    ) -> SelectionPlan {
        // A variant the corpus never ran has no justification either. It is
        // recorded as skipped with its reason rather than dropped, so the
        // plan accounts for every candidate: selected + skipped is the whole
        // input, and every omission is auditable.
        let mut scored: Vec<VariantJustification> = available
            .iter()
            .map(|v| {
                self.justify_variant(v).unwrap_or_else(|| VariantJustification {
                    func_id: v.func_id,
                    variant_hash: blake3::hash(&v.code).into(),
                    estimated_speedup: 0.0,
                    code_size_bytes: v.code.len(),
                    compilation_time_ms: 0,
                    benefit_score: 0.0,
                    is_justified: false,
                    reason: NO_PROFILE_REASON.to_string(),
                })
            })
            .collect();
        // Best benefit first; ties break on func_id so the plan is a
        // function of the input, never of a hash-map iteration order.
        scored.sort_by(|a, b| {
            b.benefit_score
                .partial_cmp(&a.benefit_score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.func_id.cmp(&b.func_id))
        });

        self.apply_budget(scored, budget_bytes)
    }

    /// The budget loop every plan runs through, whichever path ranked the
    /// candidates.
    ///
    /// `scored` arrives best-first. A candidate is taken when it is
    /// justified *and* it fits both budgets; everything else is skipped with
    /// the reason it was skipped. A candidate a budget refuses keeps the
    /// reason it was a candidate at all, prefixed by the budget that refused
    /// it, so "justified, but the artifact has no room for it" reads as one
    /// sentence instead of a justification that contradicts its own outcome.
    fn apply_budget(
        &self,
        scored: Vec<VariantJustification>,
        budget_bytes: usize,
    ) -> SelectionPlan {
        let mut selected: Vec<VariantJustification> = Vec::new();
        let mut skipped: Vec<VariantJustification> = Vec::new();
        let mut total_code_size = 0usize;
        let mut total_compilation_time = 0u64;
        for mut justification in scored {
            if !justification.is_justified {
                skipped.push(justification);
                continue;
            }
            if total_code_size + justification.code_size_bytes > budget_bytes {
                justification.reason = format!(
                    "code-size budget exceeded ({} + {} > {} bytes): {}",
                    total_code_size, justification.code_size_bytes, budget_bytes, justification.reason
                );
                skipped.push(justification);
                continue;
            }
            if total_compilation_time + justification.compilation_time_ms
                > self.compilation_time_budget_ms
            {
                justification.reason = format!(
                    "compilation-time budget exceeded ({} + {} > {} ms): {}",
                    total_compilation_time,
                    justification.compilation_time_ms,
                    self.compilation_time_budget_ms,
                    justification.reason
                );
                skipped.push(justification);
                continue;
            }
            total_code_size += justification.code_size_bytes;
            total_compilation_time += justification.compilation_time_ms;
            selected.push(justification);
        }

        SelectionPlan {
            selected,
            skipped,
            budget_bytes,
            selected_code_bytes: total_code_size,
        }
    }

    /// The variants [`Self::plan_offline`] chose, in the artifact's terms.
    pub fn select_within_budget(
        &self,
        available: &[NativeVariant],
        budget_bytes: usize,
    ) -> Vec<NativeVariant> {
        self.plan_offline(available, budget_bytes)
            .selected_variants(available)
    }
}

// ---------------------------------------------------------------------------
// The corpus profile file (M4): the offline input to profile-guided selection
// ---------------------------------------------------------------------------
//
// BASELINE M4 asks for "offline profile-guided selection … only native
// variants justified by corpus". The corpus has to come from somewhere, and
// the somewhere is a file a build tool writes after a measured run. This is
// that file's format, and it is deliberately the smallest thing that answers
// the one question selection asks: *how often did the corpus run this
// function?*
//
// ```text
// # jx-corpus-profile v1 — per-function hit counts
// key	hits
// 0	2692537
// 1	4000
// hash:0031c7…e4	900
// ```
//
// Four rules make it a format rather than a convention:
//
// 1. **One syntax, strictly parsed.** Tab-separated records, LF line endings
//    (a CRLF file is accepted; a lone CR is not), `#` whole-line comments, a
//    required `key\thits` header, and exactly two fields per record. Anything
//    else is refused *whole*: a malformed line is an error naming the line,
//    and a profile that did not parse completely produces no plan at all. A
//    partial profile would be worse than no profile, because it would
//    silently under-justify every function after the bad line.
// 2. **A key is either a func_id or a content hash.** `0` names the function
//    the artifact calls func_id 0; `hash:<64 lowercase hex>` names the
//    function whose *bytecode* hashes to that value. The hash form exists
//    because a func_id is a process-local identity (BASELINE F6): a profile
//    written by one build must still name the same function in another.
// 3. **Nothing but a count.** No types, no shapes, no times, no code sizes.
//    A profile is a cost hint and nothing else — it never admits a unit,
//    never weakens a check and never reaches the verifier. Everything
//    selection needs to know about the code itself (its size, its claims, its
//    ABI) is read from the artifact, which is the thing being decided about.
// 4. **Deterministic.** The same bytes always produce the same plan. The
//    ranking is (hits, code size, func_id, variant hash) — none of which
//    depends on a hash-map iteration order or on the order the variants were
//    listed in.

/// The environment variable that names a corpus profile file.
///
/// Unset or empty means no profile-driven selection, which is the default: a
/// build that ships every variant it can prove is the safe default, and a
/// profile only ever *narrows* that set.
pub const SELECTION_PROFILE_ENV: &str = "JX_SELECTION_PROFILE";

/// The environment variable that overrides how many hits a function needs
/// before the corpus is said to pay for it. Unset or empty means
/// [`DEFAULT_MIN_HITS`]. A value that is not a number is an error rather
/// than something to guess at.
pub const SELECTION_MIN_HITS_ENV: &str = "JX_SELECTION_MIN_HITS";

/// The default hit gate. One observed execution is evidence; what keeps a
/// corpus of noise from shipping everything is the code-size budget, not the
/// gate.
pub const DEFAULT_MIN_HITS: u64 = 1;

/// The compilation-time budget (ms) the corpus path plans under. The corpus
/// measures hits, not compile time, so this is the selector's own default
/// rather than a measured number.
pub const CORPUS_COMPILATION_TIME_BUDGET_MS: u64 = 30_000;

/// The required first line of a corpus profile.
pub const CORPUS_PROFILE_HEADER: &str = "key\thits";

/// The reason a candidate the corpus never ran is skipped with. Shared by
/// every path so "the corpus never ran this" means one thing.
pub const NO_PROFILE_REASON: &str = "no profile data: the corpus never ran this function";

/// How a corpus profile names a function.
///
/// The two forms exist because the two things a profile can be keyed on are
/// not equally stable: a func_id is assigned by one build, a bytecode hash is
/// a property of the code.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ProfileKey {
    /// The function the artifact calls `func_id`.
    FuncId(u32),
    /// The function whose bytecode hashes to this value.
    BytecodeHash([u8; 32]),
}

impl ProfileKey {
    /// Parse one key field. The grammar is total and closed: a decimal
    /// func_id, or `hash:` plus 64 lowercase hex digits. Anything else is a
    /// refusal with the reason, never a silent reinterpretation.
    pub fn parse(text: &str) -> Result<Self, String> {
        if text.is_empty() {
            return Err("the key is empty".to_string());
        }
        if let Some(hex) = text.strip_prefix("hash:") {
            if hex.len() != 64 {
                return Err(format!(
                    "a `hash:` key carries 64 hex digits, this one carries {}",
                    hex.len()
                ));
            }
            if hex.bytes().any(|b| b.is_ascii_uppercase()) {
                return Err("a `hash:` key is lowercase hex".to_string());
            }
            let bytes = hex::decode(hex).map_err(|e| format!("a `hash:` key must be hex: {e}"))?;
            let mut out = [0u8; 32];
            out.copy_from_slice(&bytes);
            return Ok(ProfileKey::BytecodeHash(out));
        }
        if !text.bytes().all(|b| b.is_ascii_digit()) {
            return Err(
                "a key is either a decimal func_id or `hash:<64 lowercase hex>`".to_string()
            );
        }
        if text.len() > 1 && text.starts_with('0') {
            return Err("a func_id carries no leading zeros".to_string());
        }
        text.parse::<u32>()
            .map(ProfileKey::FuncId)
            .map_err(|_| format!("`{text}` is not a func_id in 0..={}", u32::MAX))
    }

    /// Whether this key names the function `variant` is a build of.
    pub fn matches(&self, variant: &NativeVariant) -> bool {
        match self {
            ProfileKey::FuncId(func_id) => *func_id == variant.func_id,
            ProfileKey::BytecodeHash(hash) => *hash == variant.bytecode_hash,
        }
    }
}

impl std::fmt::Display for ProfileKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ProfileKey::FuncId(func_id) => write!(f, "{func_id}"),
            ProfileKey::BytecodeHash(hash) => write!(f, "hash:{}", hex::encode(hash)),
        }
    }
}

/// One refused line, without the file it came from. Line numbers count every
/// line in the file, comments included, so a diagnostic points at the line a
/// reader can see.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProfileLineError {
    /// The `key\thits` header is missing or wrong.
    Header { line: usize, found: String },
    /// The line is not two tab-separated fields, or a field does not parse.
    Malformed { line: usize, detail: String },
    /// The same key appears twice. A corpus that contradicts itself about a
    /// function is refused rather than averaged.
    Duplicate { line: usize, key: String },
}

impl std::fmt::Display for ProfileLineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ProfileLineError::Header { line, found } => write!(
                f,
                "line {line}: expected the header `{CORPUS_PROFILE_HEADER}`, found `{found}`"
            ),
            ProfileLineError::Malformed { line, detail } => {
                write!(f, "line {line}: {detail}")
            }
            ProfileLineError::Duplicate { line, key } => {
                write!(f, "line {line}: `{key}` appears more than once")
            }
        }
    }
}

/// Why a corpus profile was refused. Every variant names the file, so a
/// build log says which profile to fix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProfileError {
    /// The file could not be read.
    Read { path: std::path::PathBuf, detail: String },
    /// The file is not UTF-8. The format is text; bytes that are not text are
    /// not a profile.
    NotUtf8 { path: std::path::PathBuf },
    /// A line was refused.
    Line {
        path: std::path::PathBuf,
        error: ProfileLineError,
    },
    /// An environment override is not a number.
    MinHits { raw: String },
}

impl std::fmt::Display for ProfileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ProfileError::Read { path, detail } => {
                write!(f, "corpus profile `{}`: {detail}", path.display())
            }
            ProfileError::NotUtf8 { path } => {
                write!(f, "corpus profile `{}`: not UTF-8 text", path.display())
            }
            ProfileError::Line { path, error } => {
                write!(f, "corpus profile `{}`: {error}", path.display())
            }
            ProfileError::MinHits { raw } => write!(
                f,
                "{SELECTION_MIN_HITS_ENV}=`{raw}` is not a hit count in 0..={}",
                u64::MAX
            ),
        }
    }
}

impl std::error::Error for ProfileError {}

/// Parse a corpus profile's text into its records, in file order.
///
/// The whole text is validated before anything is returned: a profile with
/// one bad line yields an error, never the records that happened to precede
/// it. That is what makes a malformed profile a refusal rather than a
/// quietly smaller corpus.
pub fn parse_corpus_profile(text: &str) -> Result<Vec<(ProfileKey, u64)>, ProfileLineError> {
    let mut segments: Vec<&str> = text.split('\n').collect();
    // A trailing newline terminates the last record; it is not an empty line.
    if text.ends_with('\n') {
        segments.pop();
    }
    if segments.is_empty() {
        return Err(ProfileLineError::Header {
            line: 1,
            found: String::new(),
        });
    }

    let mut entries: Vec<(ProfileKey, u64)> = Vec::new();
    let mut seen: HashSet<ProfileKey> = HashSet::new();
    let mut header_seen = false;
    for (index, raw) in segments.iter().enumerate() {
        let number = index + 1;
        // CRLF is accepted; a bare CR is part of a field and will not parse.
        let text = raw.strip_suffix('\r').unwrap_or(raw);
        if text.starts_with('#') {
            continue;
        }
        if !header_seen {
            if text != CORPUS_PROFILE_HEADER {
                return Err(ProfileLineError::Header {
                    line: number,
                    found: text.to_string(),
                });
            }
            header_seen = true;
            continue;
        }
        if text.is_empty() {
            return Err(ProfileLineError::Malformed {
                line: number,
                detail: "an empty line is not a record".to_string(),
            });
        }
        let fields: Vec<&str> = text.split('\t').collect();
        if fields.len() != 2 {
            return Err(ProfileLineError::Malformed {
                line: number,
                detail: format!(
                    "a record is `key<TAB>hits`; this one has {} field(s)",
                    fields.len()
                ),
            });
        }
        let key = ProfileKey::parse(fields[0]).map_err(|detail| ProfileLineError::Malformed {
            line: number,
            detail,
        })?;
        let hits = parse_hits(fields[1]).ok_or_else(|| ProfileLineError::Malformed {
            line: number,
            detail: format!(
                "`{}` is not a hit count: a decimal number of at most {} digits, no sign, \
                 no separators, no leading zeros",
                fields[1],
                u64::MAX.to_string().len()
            ),
        })?;
        if !seen.insert(key) {
            return Err(ProfileLineError::Duplicate {
                line: number,
                key: key.to_string(),
            });
        }
        entries.push((key, hits));
    }
    if !header_seen {
        return Err(ProfileLineError::Header {
            line: segments.len(),
            found: String::new(),
        });
    }
    Ok(entries)
}

/// A hit count: decimal digits, no sign, no separators, no leading zeros.
/// `0` is a count; `00`, `+1`, `1_000` and `-1` are not.
fn parse_hits(text: &str) -> Option<u64> {
    if text.is_empty() || text.len() > u64::MAX.to_string().len() {
        return None;
    }
    if text.len() > 1 && text.starts_with('0') {
        return None;
    }
    if !text.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    text.parse::<u64>().ok()
}

/// A corpus profile read from disk: per-function hit counts, in file order.
///
/// The file's order is part of the input and is preserved, but no decision
/// depends on it — see [`ProfileGuidedSelector::plan_from_corpus`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CorpusHitProfile {
    /// `(key, hits)` in the order the file listed them.
    pub entries: Vec<(ProfileKey, u64)>,
}

impl CorpusHitProfile {
    /// How many functions the corpus names.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the corpus names no function at all, which is a valid answer:
    /// nothing is justified, and everything runs on JX-VM bytecode.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Every hit the corpus recorded, across every function.
    pub fn total_hits(&self) -> u64 {
        self.entries.iter().map(|(_, hits)| *hits).sum()
    }

    /// The hit count the corpus recorded for `variant`, if it recorded one.
    ///
    /// When a profile names the same function under both key forms, the
    /// larger count wins: the strongest evidence about a function, never the
    /// order the file happened to list it in.
    pub fn hits_for(&self, variant: &NativeVariant) -> Option<u64> {
        self.entries
            .iter()
            .filter(|(key, _)| key.matches(variant))
            .map(|(_, hits)| *hits)
            .max()
    }
}

/// Read and strictly validate a corpus profile file.
///
/// Refuses whole: an unreadable, non-UTF-8 or malformed file is an error, and
/// the caller gets no plan from it.
pub fn read_corpus_profile(path: &Path) -> Result<CorpusHitProfile, ProfileError> {
    let bytes = std::fs::read(path).map_err(|e| ProfileError::Read {
        path: path.to_path_buf(),
        detail: e.to_string(),
    })?;
    let text = std::str::from_utf8(&bytes).map_err(|_| ProfileError::NotUtf8 {
        path: path.to_path_buf(),
    })?;
    let entries = parse_corpus_profile(text).map_err(|error| ProfileError::Line {
        path: path.to_path_buf(),
        error,
    })?;
    Ok(CorpusHitProfile { entries })
}

/// The minimal corpus profile of a PGO profile's per-function entry counts.
///
/// The legacy native path already measures function entries
/// (`pgo::drift::SerializedProfile::function_entries`); this projects them
/// onto the format selection reads, so a profile produced there needs no
/// translation step and no second parser. The projection is read-only: it
/// consumes their public shape and changes nothing about it.
pub fn corpus_profile_from_pgo(pgo: &crate::pgo::drift::SerializedProfile) -> CorpusHitProfile {
    CorpusHitProfile {
        entries: pgo
            .function_entries
            .iter()
            .map(|(func_id, hits)| (ProfileKey::FuncId(*func_id), *hits))
            .collect(),
    }
}

/// The hit gate `JX_SELECTION_MIN_HITS` asks for, or [`DEFAULT_MIN_HITS`].
///
/// An unset or empty variable means the default; a variable that is set to
/// something that is not a number is an error, because a build that silently
/// used a different gate than the one asked for is not the build that was
/// asked for.
pub fn min_hits_from_env() -> Result<u64, ProfileError> {
    match std::env::var(SELECTION_MIN_HITS_ENV) {
        Err(_) => Ok(DEFAULT_MIN_HITS),
        Ok(raw) if raw.is_empty() => Ok(DEFAULT_MIN_HITS),
        Ok(raw) => raw
            .parse::<u64>()
            .map_err(|_| ProfileError::MinHits { raw }),
    }
}

/// Plan which of `available` get native variants, from a corpus profile file.
///
/// This is the offline selection path: read the corpus, rank the candidates by
/// what the corpus paid for, and stop at the code-size budget. **A profile is
/// a cost hint, never a proof.** Nothing here admits a unit, weakens a check
/// or overrides the verifier — it only decides which variants are worth
/// building. A function this plan skips runs on JX-VM bytecode, which is
/// always correct.
pub fn selection_from_profile(
    path: &Path,
    available: &[NativeVariant],
    budget_bytes: usize,
    min_hits: u64,
) -> Result<SelectionPlan, ProfileError> {
    let corpus = read_corpus_profile(path)?;
    Ok(selection_from_corpus(
        &corpus,
        available,
        budget_bytes,
        min_hits,
    ))
}

/// Plan from a corpus profile that has already been read and validated.
pub fn selection_from_corpus(
    corpus: &CorpusHitProfile,
    available: &[NativeVariant],
    budget_bytes: usize,
    min_hits: u64,
) -> SelectionPlan {
    // The corpus measures hits, not time: the time gate is off and the hit
    // gate is the selector's call threshold, read as "hits". The benefit
    // score orders candidates; the budget is what gates them. The selector
    // carries the same budget the plan runs under, so a caller that inspects
    // the selector sees the budget that was actually applied.
    let selector = ProfileGuidedSelector::with_thresholds(
        min_hits,
        0,
        budget_bytes,
        CORPUS_COMPILATION_TIME_BUDGET_MS,
        0.0,
    );
    selector.plan_from_corpus(corpus, available, budget_bytes)
}

/// The env-gated driver: `JX_SELECTION_PROFILE=<path>` names a corpus
/// profile, and `JX_SELECTION_MIN_HITS=<n>` optionally raises the hit gate.
///
/// `Ok(None)` means the variable is unset or empty — no profile-driven
/// selection, which is the default and the behaviour every caller has today.
/// `Err` means a profile was asked for and could not be used: a malformed
/// profile, an unreadable file, or an override that is not a number. The
/// caller's correct response to an error is to build without the profile,
/// never to build with half of one.
pub fn selection_from_env(
    available: &[NativeVariant],
    budget_bytes: usize,
) -> Result<Option<SelectionPlan>, ProfileError> {
    let path = match std::env::var(SELECTION_PROFILE_ENV) {
        Ok(raw) if !raw.is_empty() => std::path::PathBuf::from(raw),
        _ => return Ok(None),
    };
    let min_hits = min_hits_from_env()?;
    selection_from_profile(&path, available, budget_bytes, min_hits).map(Some)
}

impl ProfileGuidedSelector {
    /// Offline selection from a corpus profile: rank by what the corpus paid
    /// for, take what fits the code-size budget, and account for the rest.
    ///
    /// The ranking is `(hits, code size, func_id, variant hash)`, all of which
    /// are properties of the input, so the plan is a function of the profile
    /// and the artifact — never of a hash-map iteration order, and never of
    /// the order the variants were listed in. Hits lead because they are the
    /// only benefit evidence a corpus provides; code size follows so that,
    /// between two functions the corpus ran equally often, the cheaper build
    /// is the one that fits.
    ///
    /// Every candidate is charged for the code it would actually ship, so
    /// `selected_code_bytes <= budget_bytes` holds by construction. A
    /// function with several builds is charged once per build the plan takes:
    /// the budget is never exceeded, and which of a function's builds a host
    /// ends up running is the load-time question
    /// ([`select_variant`](crate::artifact::selection::select_variant))
    /// answers, not this one.
    pub fn plan_from_corpus(
        &self,
        corpus: &CorpusHitProfile,
        available: &[NativeVariant],
        budget_bytes: usize,
    ) -> SelectionPlan {
        let min_hits = self.hot_threshold_calls;
        let mut scored: Vec<VariantJustification> = available
            .iter()
            .map(|v| {
                let code_size_bytes = v.code.len();
                let base = VariantJustification {
                    func_id: v.func_id,
                    variant_hash: blake3::hash(&v.code).into(),
                    // Not measured: a corpus counts executions, it does not
                    // time them, and an invented speedup would be a number
                    // nobody measured.
                    estimated_speedup: 0.0,
                    code_size_bytes,
                    compilation_time_ms: 0,
                    benefit_score: 0.0,
                    is_justified: false,
                    reason: String::new(),
                };
                match corpus.hits_for(v) {
                    None => VariantJustification {
                        reason: NO_PROFILE_REASON.to_string(),
                        ..base
                    },
                    Some(hits) if hits < min_hits => VariantJustification {
                        benefit_score: hits as f64,
                        reason: format!("below hit threshold ({hits} < {min_hits})"),
                        ..base
                    },
                    Some(hits) => VariantJustification {
                        benefit_score: hits as f64,
                        is_justified: true,
                        reason: format!(
                            "justified by the corpus: hits={hits}, code={code_size_bytes}B"
                        ),
                        ..base
                    },
                }
            })
            .collect();
        scored.sort_by(|a, b| {
            b.benefit_score
                .total_cmp(&a.benefit_score)
                .then_with(|| a.code_size_bytes.cmp(&b.code_size_bytes))
                .then_with(|| a.func_id.cmp(&b.func_id))
                .then_with(|| a.variant_hash.cmp(&b.variant_hash))
        });
        self.apply_budget(scored, budget_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::artifact::format::{NativeVariant, RelocKind, RelocTarget, Relocation, StackMap, TargetFeatures, UnwindInfo};
    use std::collections::HashMap;

    fn make_test_variant(func_id: u32, code_size: usize) -> NativeVariant {
        NativeVariant {
            func_id,
            bytecode_hash: [func_id as u8; 32],
            summary_hashes: vec![],
            target_features: TargetFeatures {
                arch: "x86_64".to_string(),
                features: vec!["avx2".to_string()],
            },
            abi_fingerprint: [1; 32],
            code: vec![0x90; code_size], // NOPs
            relocations: Vec::new(),
            stack_maps: Vec::new(),
            unwind_info: UnwindInfo {
                func_id,
                frame_size: 0,
                spill_map: HashMap::new(),
                gc_ref_offsets: Vec::new(),
                continuation_links: Vec::new(),
            },
        }
    }

    fn make_hot_path() -> HotPath {
        HotPath {
            blocks: vec![0, 1, 2, 3],
            frequency: 1000,
            entry_pc: 0,
            exit_pc: 10,
        }
    }

    #[test]
    fn test_profile_guided_selection() {
        let mut selector = ProfileGuidedSelector::new();
        
        // Record executions for a hot function
        for _ in 0..5000 {
            selector.record_execution(1, 100_000, make_hot_path());
        }
        selector.record_type_feedback(1, 0, TypeFeedback::Int32(42));
        selector.record_type_feedback(1, 1, TypeFeedback::Float64(3.14_f64.to_bits()));
        selector.record_shape_feedback(1, 2, ShapeFeedback {
            shape_id: ShapeId(123),
            property_name: "x".to_string(),
            offset: 8,
            is_stable: true,
        });
        
        // Record executions for a cold function
        for _ in 0..10 {
            selector.record_execution(2, 10_000, make_hot_path());
        }
        
        selector.finalize();
        
        // Available variants
        let available = vec![
            make_test_variant(1, 1000), // hot function
            make_test_variant(2, 1000), // cold function
        ];
        
        let selected = selector.select_variants(&available);
        
        // Only hot function should be selected
        assert_eq!(selected.len(), 1);
        assert_eq!(selected[0].func_id, 1);
    }

    #[test]
    fn test_corpus_profile_aggregation() {
        let mut selector = ProfileGuidedSelector::new();
        
        // Function 1: hot, int-heavy
        for _ in 0..1000 {
            selector.record_execution(1, 1_000_000, make_hot_path());
            selector.record_type_feedback(1, 0, TypeFeedback::Int32(1));
        }
        
        // Function 2: hot, float-heavy
        for _ in 0..1000 {
            selector.record_execution(2, 1_000_000, make_hot_path());
            selector.record_type_feedback(2, 0, TypeFeedback::Float64(1.0_f64.to_bits()));
        }
        
        // Function 3: cold
        for _ in 0..10 {
            selector.record_execution(3, 10_000, make_hot_path());
        }
        
        let corpus = selector.finalize();
        
        assert_eq!(corpus.total_functions, 3);
        assert_eq!(corpus.hot_functions.len(), 1); // top 20% of 3 = 1 (rounded up)
        assert!(corpus.hot_functions.contains(&1) || corpus.hot_functions.contains(&2));
        assert_eq!(corpus.common_types.get(&TypeFeedback::Int32(1)), Some(&1000));
        assert_eq!(corpus.common_types.get(&TypeFeedback::Float64(1.0_f64.to_bits())), Some(&1000));
    }

    #[test]
    fn test_native_justification() {
        let mut selector = ProfileGuidedSelector::with_thresholds(
            100, // low call threshold
            100_000, // low time threshold
            10_000_000, // 10MB budget
            10_000, // 10s compilation budget
            0.5, // low benefit threshold
        );
        
        // Hot function with stable types
        for _ in 0..1000 {
            selector.record_execution(1, 1_000_000, make_hot_path());
        }
        selector.record_type_feedback(1, 0, TypeFeedback::Int32(42));
        selector.record_type_feedback(1, 1, TypeFeedback::Float64(3.14_f64.to_bits()));
        selector.record_shape_feedback(1, 2, ShapeFeedback {
            shape_id: ShapeId(123),
            property_name: "x".to_string(),
            offset: 8,
            is_stable: true,
        });
        selector.finalize();
        
        let variant = make_test_variant(1, 5000);
        let justified = selector.justify_native(&variant);
        
        assert!(justified, "hot function with stable types should be justified");
        
        let justification = selector.justify_variant(&variant).unwrap();
        assert!(justification.is_justified);
        assert!(justification.estimated_speedup > 1.0);
        assert!(justification.benefit_score > 0.5);
    }

    #[test]
    fn test_cold_function_not_justified() {
        let mut selector = ProfileGuidedSelector::new();
        
        // Cold function
        for _ in 0..10 {
            selector.record_execution(1, 10_000, make_hot_path());
        }
        selector.finalize();
        
        let variant = make_test_variant(1, 5000);
        let justified = selector.justify_native(&variant);
        
        assert!(!justified, "cold function should not be justified");
    }

    #[test]
    fn test_code_size_budget_respected() {
        let mut selector = ProfileGuidedSelector::with_thresholds(
            100,
            100_000,
            10_000, // Very small budget: 10KB
            10_000,
            0.5,
        );
        
        for _ in 0..1000 {
            selector.record_execution(1, 1_000_000, make_hot_path());
            selector.record_execution(2, 1_000_000, make_hot_path());
        }
        selector.finalize();
        
        let available = vec![
            make_test_variant(1, 8000), // 8KB each
            make_test_variant(2, 8000),
        ];
        
        let selected = selector.select_variants(&available);
        
        // Should only fit one variant within 10KB budget
        assert_eq!(selected.len(), 1);
    }

    #[test]
    fn test_save_load_selector() {
        let mut selector = ProfileGuidedSelector::new();
        for _ in 0..1000 {
            selector.record_execution(1, 1_000_000, make_hot_path());
        }
        selector.finalize();
        
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("selector.bin");
        
        selector.save(&path).unwrap();
        let loaded = ProfileGuidedSelector::load(&path).unwrap();
        
        assert_eq!(loaded.profiles.len(), 1);
        assert_eq!(loaded.corpus.total_functions, 1);
        assert_eq!(loaded.corpus.hot_functions, vec![1]);
    }

    // -----------------------------------------------------------------------
    // Variant selection (M3 missing variants / M4 per-variant selection)
    // -----------------------------------------------------------------------

    /// A host that can run anything the test corpus asks for.
    fn host() -> HostCapabilities {
        HostCapabilities {
            arch: "x86_64".to_string(),
            target_triple: "x86_64-linux".to_string(),
            cpu_features: vec![
                "avx2".to_string(),
                "fma".to_string(),
                "sse4.2".to_string(),
            ],
            abi_fingerprint: [7; 32],
            backend: "llvm".to_string(),
        }
    }

    fn variant_with(func_id: u32, features: Vec<String>, code: Vec<u8>) -> NativeVariant {
        NativeVariant {
            func_id,
            bytecode_hash: [func_id as u8; 32],
            summary_hashes: vec![],
            target_features: TargetFeatures {
                arch: "x86_64".to_string(),
                features,
            },
            abi_fingerprint: [7; 32],
            code,
            relocations: Vec::new(),
            stack_maps: Vec::new(),
            unwind_info: UnwindInfo {
                func_id,
                frame_size: 0,
                spill_map: HashMap::new(),
                gc_ref_offsets: Vec::new(),
                continuation_links: Vec::new(),
            },
        }
    }

    #[test]
    fn a_variant_requiring_a_feature_the_host_lacks_is_refused() {
        let h = host();
        let v = variant_with(1, vec!["avx512f".to_string()], vec![0x90]);
        let rejection = check_variant(&v, &h).unwrap_err();
        assert_eq!(
            rejection,
            VariantRejection::UnsupportedCpuFeatures {
                func_id: 1,
                missing: vec!["avx512f".to_string()],
            }
        );
        // The diagnostic names the function, the missing feature and the
        // fallback — a caller can print it and run bytecode.
        let msg = rejection.to_string();
        assert!(msg.contains("func_id 1"), "{msg}");
        assert!(msg.contains("avx512f"), "{msg}");
        assert!(msg.contains("JX-VM bytecode"), "{msg}");
    }

    #[test]
    fn cranelift_spellings_of_host_features_are_the_same_feature() {
        let h = host();
        // Cranelift reports ISA flags as `has_*` with underscores; the host
        // probe reports `avx2` / `sse4.2`. Both must be satisfied here.
        let v = variant_with(
            1,
            vec!["has_avx2".to_string(), "has_sse4_2".to_string()],
            vec![0x90],
        );
        assert!(check_variant(&v, &h).is_ok());
        // A feature the host really does not have still refuses, under
        // either spelling. The refusal names the feature as the variant
        // spelled it, so it is traceable back to the artifact.
        let v = variant_with(2, vec!["has_avx512f".to_string()], vec![0x90]);
        assert_eq!(
            check_variant(&v, &h).unwrap_err(),
            VariantRejection::UnsupportedCpuFeatures {
                func_id: 2,
                missing: vec!["has_avx512f".to_string()],
            }
        );
    }

    #[test]
    fn a_variant_built_by_another_backend_is_refused() {
        let h = host();
        let llvm = variant_with(1, vec!["backend=llvm".to_string()], vec![0x90]);
        let cl = variant_with(2, vec!["backend=cranelift".to_string()], vec![0x90]);
        assert!(check_variant(&llvm, &h).is_ok());
        assert_eq!(
            check_variant(&cl, &h).unwrap_err(),
            VariantRejection::BackendMismatch {
                func_id: 2,
                expected: "llvm".to_string(),
                got: "cranelift".to_string(),
            }
        );
        // An untagged variant means the default backend, exactly as
        // `NativeBackend::from_features` reads it.
        assert_eq!(backend_of(&[]), "llvm");
        assert!(check_variant(&variant_with(3, vec![], vec![0x90]), &h).is_ok());
    }

    #[test]
    fn conflicting_backend_tags_are_refused_rather_than_guessed() {
        let h = host();
        let v = variant_with(
            1,
            vec!["backend=llvm".to_string(), "backend=cranelift".to_string()],
            vec![0x90],
        );
        assert_eq!(
            check_variant(&v, &h).unwrap_err(),
            VariantRejection::AmbiguousBackendTag {
                func_id: 1,
                tags: vec!["llvm".to_string(), "cranelift".to_string()],
            }
        );
    }

    #[test]
    fn a_different_abi_or_arch_is_refused() {
        let h = host();
        let mut v = variant_with(1, vec![], vec![0x90]);
        v.abi_fingerprint = [8; 32];
        assert_eq!(
            check_variant(&v, &h).unwrap_err(),
            VariantRejection::AbiMismatch {
                func_id: 1,
                expected: [7; 32],
                got: [8; 32],
            }
        );
        let mut v = variant_with(2, vec![], vec![0x90]);
        v.target_features.arch = "aarch64".to_string();
        assert_eq!(
            check_variant(&v, &h).unwrap_err(),
            VariantRejection::ArchMismatch {
                func_id: 2,
                expected: "x86_64".to_string(),
                got: "aarch64".to_string(),
            }
        );
    }

    #[test]
    fn selection_prefers_the_most_specialized_usable_variant() {
        let h = host();
        let baseline = variant_with(1, vec![], vec![0x90, 0x90]);
        let avx2 = variant_with(1, vec!["avx2".to_string()], vec![0x91]);
        let avx512 = variant_with(1, vec!["avx512f".to_string()], vec![0x92]);
        // The AVX2 build wins: the host has AVX2, and the AVX512 build is
        // not runnable here at all.
        let order1 = [baseline.clone(), avx512.clone(), avx2.clone()];
        let chosen = select_variant(&order1, &h).unwrap();
        assert_eq!(chosen.code, avx2.code);
        // Order of the input must not matter.
        let order2 = [avx512, avx2.clone(), baseline.clone()];
        let chosen = select_variant(&order2, &h).unwrap();
        assert_eq!(chosen.code, avx2.code);
        // With only the baseline present, the baseline runs.
        let only_baseline = [baseline];
        let chosen = select_variant(&only_baseline, &h).unwrap();
        assert_eq!(chosen.code, vec![0x90, 0x90]);
    }

    #[test]
    fn selection_reports_the_most_fundamental_reason_when_nothing_runs() {
        let h = host();
        let mut wrong_abi = variant_with(1, vec!["avx512f".to_string()], vec![0x90]);
        wrong_abi.abi_fingerprint = [9; 32];
        let mut wrong_arch = variant_with(2, vec![], vec![0x90]);
        wrong_arch.target_features.arch = "aarch64".to_string();
        // ABI outranks architecture and CPU features, so the diagnostic
        // points at the real problem.
        let both = [wrong_arch, wrong_abi];
        let rejection = select_variant(&both, &h).unwrap_err();
        assert_eq!(rejection.priority(), 1);
        assert!(rejection.to_string().contains("ABI"), "{rejection}");
    }

    #[test]
    fn an_empty_variant_list_is_a_missing_variant_not_a_panic() {
        let h = host();
        assert_eq!(
            select_variant(&[], &h).unwrap_err(),
            VariantRejection::NoVariants
        );
        let class = classify_variants(&[], &h);
        assert!(class.usable.is_empty());
        assert!(class.refused.is_empty());
    }

    #[test]
    fn classification_separates_usable_variants_from_missing_ones() {
        let h = host();
        let good = variant_with(1, vec![], vec![0x90]);
        let bad = variant_with(2, vec!["avx512f".to_string()], vec![0x91]);
        let both = [good.clone(), bad];
        let class = classify_variants(&both, &h);
        assert_eq!(class.variant_for(1).map(|v| v.code.clone()), Some(vec![0x90]));
        assert!(class.variant_for(2).is_none());
        let refusal = class.refusal_for(2).expect("func 2 must be reported");
        assert_eq!(refusal.func_id(), Some(2));
        assert!(refusal.to_string().contains("avx512f"), "{refusal}");
        // A function with no variants at all is not a refusal: it simply has
        // nothing to select.
        assert!(class.refusal_for(99).is_none());
    }

    #[test]
    fn the_cache_key_separates_backends_and_cpu_sets() {
        let mut h = host();
        let base = variant_cache_key(1, &h);
        // Same function, same host: the key is stable.
        assert_eq!(base, variant_cache_key(1, &h));
        // A different backend is a different unit.
        h.backend = "cranelift".to_string();
        assert_ne!(base, variant_cache_key(1, &h));
        // A different CPU feature set is a different unit, so a baseline
        // host and an AVX2 host never share one.
        h.backend = "llvm".to_string();
        h.cpu_features = vec!["sse4.2".to_string()];
        assert_ne!(base, variant_cache_key(1, &h));
        // A different function is a different unit.
        assert_ne!(base, variant_cache_key(2, &host()));
    }

    #[test]
    fn an_offline_plan_selects_only_what_the_corpus_pays_for() {
        let mut selector = ProfileGuidedSelector::new();
        // func 1 is hot; func 2 is cold.
        for _ in 0..5000 {
            selector.record_execution(1, 100_000, make_hot_path());
        }
        selector.record_execution(2, 1, make_hot_path());
        selector.finalize();

        let available = vec![make_test_variant(1, 4000), make_test_variant(2, 4000)];
        let plan = selector.plan_offline(&available, 1_000_000);
        assert_eq!(plan.selected.len(), 1, "only the hot function is chosen");
        assert_eq!(plan.selected[0].func_id, 1);
        assert_eq!(plan.skipped.len(), 1);
        assert!(plan.skipped[0].reason.contains("threshold"), "{}", plan.skipped[0].reason);
        assert!(plan.within_budget());

        // A tight budget drops even the justified variant rather than
        // exceeding it.
        let plan = selector.plan_offline(&available, 100);
        assert!(plan.selected.is_empty());
        assert!(!plan.within_budget() || plan.selected_code_bytes == 0);
        // The plan is a build decision, not an admission: the selected
        // variants come back in the artifact's own terms.
        let chosen = selector.select_within_budget(&available, 1_000_000);
        assert_eq!(chosen.len(), 1);
        assert_eq!(chosen[0].func_id, 1);
    }

    #[test]
    fn an_offline_plan_accounts_for_every_candidate_variant() {
        let mut selector = ProfileGuidedSelector::new();
        // func 1 is hot; func 2 is cold; func 3 was never run at all.
        for _ in 0..5000 {
            selector.record_execution(1, 100_000, make_hot_path());
        }
        selector.record_execution(2, 1, make_hot_path());
        selector.finalize();

        let available = vec![
            make_test_variant(1, 4000),
            make_test_variant(2, 4000),
            make_test_variant(3, 4000),
        ];
        let plan = selector.plan_offline(&available, 1_000_000);

        // Nothing is dropped: the plan accounts for all three candidates.
        assert_eq!(plan.selected.len() + plan.skipped.len(), available.len());
        assert_eq!(plan.selected.len(), 1);
        assert_eq!(plan.selected[0].func_id, 1);
        // A function the corpus never ran is a decision with a reason, not a
        // silent omission.
        let never_run = plan
            .skipped
            .iter()
            .find(|j| j.func_id == 3)
            .expect("a never-run function must still be accounted for");
        assert!(never_run.reason.contains("no profile data"), "{}", never_run.reason);
        assert!(!never_run.is_justified);
    }

    // -----------------------------------------------------------------------
    // The corpus profile file (M4)
    // -----------------------------------------------------------------------

    /// A canonical rendering of a plan: two plans are the same plan exactly
    /// when these bytes are the same.
    fn canonical(plan: &SelectionPlan) -> String {
        let mut out = String::new();
        for j in plan.selected.iter().chain(plan.skipped.iter()) {
            out.push_str(&format!(
                "{}|{}|{}|{}|{}\n",
                if j.is_justified { "S" } else { "X" },
                j.func_id,
                j.code_size_bytes,
                j.benefit_score,
                j.reason
            ));
        }
        out.push_str(&format!(
            "budget={} committed={}\n",
            plan.budget_bytes, plan.selected_code_bytes
        ));
        out
    }

    #[test]
    fn a_corpus_profile_names_functions_by_id_or_by_content_hash() {
        let text = format!(
            "# jx-corpus-profile v1\nkey\thits\n7\t900\nhash:{}\t42\n",
            hex::encode([9u8; 32])
        );
        let entries = parse_corpus_profile(&text).expect("a well-formed profile parses");
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0], (ProfileKey::FuncId(7), 900));
        assert_eq!(entries[1], (ProfileKey::BytecodeHash([9; 32]), 42));

        // Both key forms find the function they name.
        let corpus = CorpusHitProfile { entries };
        assert_eq!(corpus.hits_for(&make_test_variant(7, 16)), Some(900));
        assert_eq!(corpus.hits_for(&make_test_variant(9, 16)), Some(42));
        assert_eq!(corpus.hits_for(&make_test_variant(8, 16)), None);
        // A hash key is the stable form: it survives a func_id renumbering.
        let mut renumbered = make_test_variant(70, 16);
        renumbered.bytecode_hash = [9; 32];
        assert_eq!(corpus.hits_for(&renumbered), Some(42));
    }

    #[test]
    fn a_malformed_profile_is_refused_whole_rather_than_partially() {
        let cases: &[(&str, &str)] = &[
            ("", "no header at all"),
            ("\n", "a newline is not a header"),
            ("key\thits\n", "a header and no records is an empty corpus"),
            ("0\t1\n", "the header is required, not optional"),
            ("key hits\n0\t1\n", "the header must be tab-separated"),
            ("key\thits\n0\n", "a record needs two fields"),
            ("key\thits\n0\t1\t2\n", "a record needs exactly two fields"),
            ("key\thits\n0\t-1\n", "a hit count is not signed"),
            ("key\thits\n0\t+1\n", "a hit count carries no sign"),
            ("key\thits\n0\t1_000\n", "a hit count carries no separators"),
            ("key\thits\n0\t007\n", "a hit count carries no leading zeros"),
            ("key\thits\n0\t\n", "an empty count is not zero"),
            ("key\thits\n0\tabc\n", "a count is a number"),
            ("key\thits\n0\t99999999999999999999999\n", "a count fits u64"),
            ("key\thits\n\n0\t1\n", "an empty line is not a record"),
            ("key\thits\n0\t1\n\n", "not even at the end of the file"),
            ("key\thits\nfib\t1\n", "a key is an id or a hash"),
            ("key\thits\n01\t1\n", "a func_id carries no leading zeros"),
            ("key\thits\nhash:00\t1\n", "a hash key is 64 hex digits"),
            ("key\thits\nhash:00..\t1\n", "a hash key is hex"),
            ("key\thits\n0\t1\n0\t2\n", "the same key twice"),
            ("key\thits\n0\t1\n# a comment is fine\n1\t2\n", "this one is well formed"),
        ];
        for (text, what) in cases {
            let parsed = parse_corpus_profile(text);
            if what.contains("well formed") || what.contains("empty corpus") {
                assert!(parsed.is_ok(), "{what} should parse: {text:?}");
                continue;
            }
            let error = parsed.expect_err(&format!("{what} must be refused: {text:?}"));
            let message = error.to_string();
            assert!(
                message.starts_with("line "),
                "{what}: a refusal names the line, got `{message}`"
            );
        }
    }

    #[test]
    fn a_refusal_names_the_line_a_reader_can_see() {
        // Comments count as lines, so the number in the diagnostic is the
        // number in the file rather than the number of records read so far.
        let text = "# one\n# two\nkey\thits\n0\t1\n1\tnope\n";
        let error = parse_corpus_profile(text).expect_err("line 5 is malformed");
        match &error {
            ProfileLineError::Malformed { line, detail } => {
                assert_eq!(*line, 5, "comments count as lines");
                assert!(detail.contains("`nope`"), "{detail}");
                assert!(detail.contains("not a hit count"), "{detail}");
            }
            other => panic!("expected a malformed line, got {other:?}"),
        }
        assert!(error.to_string().contains("line 5"), "{error}");

        let dup = parse_corpus_profile("key\thits\n0\t1\n0\t2\n").expect_err("a duplicate");
        assert_eq!(
            dup,
            ProfileLineError::Duplicate {
                line: 3,
                key: "0".to_string()
            }
        );
    }

    #[test]
    fn an_empty_corpus_is_a_valid_answer_rather_than_an_error() {
        let corpus = CorpusHitProfile::default();
        assert!(corpus.is_empty());
        assert_eq!(corpus.total_hits(), 0);
        let available = vec![make_test_variant(1, 64)];
        let plan = selection_from_corpus(&corpus, &available, 1 << 20, DEFAULT_MIN_HITS);
        assert!(plan.selected.is_empty(), "nothing was run, so nothing is justified");
        assert_eq!(plan.skipped.len(), 1);
        assert!(plan.skipped[0].reason.contains("no profile data"));
    }

    #[test]
    fn the_corpus_plan_ranks_by_hits_and_stops_at_the_budget() {
        let text = "key\thits\n0\t1000000\n1\t500\n2\t10\n";
        let corpus = CorpusHitProfile {
            entries: parse_corpus_profile(text).unwrap(),
        };
        // Four candidates, each 64 bytes; the corpus never ran func 3.
        let available: Vec<NativeVariant> = (0..4).map(|f| make_test_variant(f, 64)).collect();

        let plan = selection_from_corpus(&corpus, &available, 192, DEFAULT_MIN_HITS);
        let chosen: Vec<u32> = plan.selected.iter().map(|j| j.func_id).collect();
        assert_eq!(chosen, vec![0, 1, 2], "the three the corpus ran, hottest first");
        assert_eq!(plan.selected_code_bytes, 192);
        assert!(plan.within_budget());
        assert_eq!(plan.skipped.len(), 1);
        assert!(plan.skipped[0].reason.contains("no profile data"));

        // A budget with room for one: the hottest fits, the rest are refused
        // by the budget and say so, rather than by a threshold.
        let tight = selection_from_corpus(&corpus, &available, 64, DEFAULT_MIN_HITS);
        assert_eq!(tight.selected.len(), 1);
        assert_eq!(tight.selected[0].func_id, 0);
        assert_eq!(tight.selected_code_bytes, 64);
        assert!(tight.within_budget());
        assert_eq!(tight.skipped.len(), 3);
        let by_budget = tight
            .skipped
            .iter()
            .filter(|j| j.reason.contains("code-size budget exceeded"))
            .count();
        assert_eq!(by_budget, 2, "funcs 1 and 2 were refused by the budget");
        assert!(
            tight
                .skipped
                .iter()
                .any(|j| j.reason.contains("no profile data")),
            "func 3 was refused by the corpus"
        );
    }

    #[test]
    fn the_hit_gate_is_the_threshold_asked_for() {
        let text = "key\thits\n0\t5\n1\t50\n";
        let corpus = CorpusHitProfile {
            entries: parse_corpus_profile(text).unwrap(),
        };
        let available: Vec<NativeVariant> = (0..2).map(|f| make_test_variant(f, 64)).collect();

        let strict = selection_from_corpus(&corpus, &available, 1 << 20, 10);
        assert_eq!(strict.selected.len(), 1, "only func 1 clears ten hits");
        assert_eq!(strict.selected[0].func_id, 1);
        let refused = &strict.skipped[0];
        assert_eq!(refused.func_id, 0);
        assert!(
            refused.reason.contains("below hit threshold (5 < 10)"),
            "{}",
            refused.reason
        );
    }

    #[test]
    fn the_corpus_plan_does_not_depend_on_the_order_variants_are_listed_in() {
        let text = "key\thits\n0\t100\n1\t100\n2\t100\n3\t100\n";
        let corpus = CorpusHitProfile {
            entries: parse_corpus_profile(text).unwrap(),
        };
        let forward: Vec<NativeVariant> = (0..4).map(|f| make_test_variant(f, 64)).collect();
        let mut backward = forward.clone();
        backward.reverse();

        let a = selection_from_corpus(&corpus, &forward, 128, DEFAULT_MIN_HITS);
        let b = selection_from_corpus(&corpus, &backward, 128, DEFAULT_MIN_HITS);
        assert_eq!(canonical(&a), canonical(&b), "the same input, the same plan");

        // Equal hits and equal code break on func_id, so the plan is the
        // ascending pair rather than whichever variant came first.
        let chosen: Vec<u32> = a.selected.iter().map(|j| j.func_id).collect();
        assert_eq!(chosen, vec![0, 1]);
    }

    #[test]
    fn a_pgo_profile_projects_onto_the_corpus_format() {
        let pgo = crate::pgo::drift::SerializedProfile {
            timestamp: 0,
            trap_counts: Vec::new(),
            call_site_feedback: Vec::new(),
            block_counts: Vec::new(),
            osr_counts: Vec::new(),
            function_entries: vec![(3, 12), (4, 7)],
        };
        let corpus = corpus_profile_from_pgo(&pgo);
        assert_eq!(corpus.len(), 2);
        assert_eq!(corpus.total_hits(), 19);
        assert_eq!(corpus.hits_for(&make_test_variant(3, 8)), Some(12));
        assert_eq!(corpus.hits_for(&make_test_variant(4, 8)), Some(7));
        // The projection round-trips through the file format unchanged.
        let text = format!(
            "{CORPUS_PROFILE_HEADER}\n{}\n",
            corpus
                .entries
                .iter()
                .map(|(k, h)| format!("{k}\t{h}"))
                .collect::<Vec<_>>()
                .join("\n")
        );
        assert_eq!(parse_corpus_profile(&text).unwrap(), corpus.entries);
    }

    #[test]
    fn a_corpus_profile_file_round_trips_through_disk() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("corpus.tsv");
        std::fs::write(
            &path,
            "# jx-corpus-profile v1\nkey\thits\n0\t1000\n1\t2\n",
        )
        .unwrap();

        let corpus = read_corpus_profile(&path).unwrap();
        assert_eq!(corpus.len(), 2);

        // A file that does not exist, and a file that is not text, are both
        // refusals that name the file.
        let missing = dir.path().join("nope.tsv");
        let error = read_corpus_profile(&missing).expect_err("no such file");
        assert!(error.to_string().contains("nope.tsv"), "{error}");

        let binary = dir.path().join("binary.tsv");
        std::fs::write(&binary, [0x00, 0xFF, 0xFE]).unwrap();
        let error = read_corpus_profile(&binary).expect_err("not UTF-8");
        assert!(error.to_string().contains("not UTF-8"), "{error}");
    }
}