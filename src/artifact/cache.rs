// Authenticated Artifact Cache — M1 Packaged Bytecode Path (BASELINE.md C3 + M1)
// Extended for M4: Per-unit artifact reuse, offline profile-guided selection
// Extended for P9: whole-program admission on a complete world-manifest match,
// fail-closed authentication, and reclamation separated from invalidation.
//
// Per BASELINE C3: versioning, hashes, signatures, manifest, compatibility rules.
// Per M1: artifact cache with validation. Cache stores validated packages and
// installed native variants for fast startup.
// Per M4: Per-unit cache with LRU eviction, dependency-based invalidation,
// profile-guided variant selection.
// Per P9 (FINAL.md §11):
// - A cache hit is valid only on a **complete world-manifest match**: compiler
//   identity, verifier version, bytecode/source/module identity, the transitive
//   dependency manifest, target triple + CPU features, every ABI version, the
//   FP profile and the host/intrinsic summaries. Source hash + CPU alone is
//   not a key.
// - Authentication is fail-closed: blake3 content hashes are re-derived from
//   the bytes on disk and the keyed MAC is verified. Unsigned, unknown-key and
//   tampered artifacts are refused, never installed.
// - Invalidation is not reclamation: a retired entry leaves service at once,
//   but its files are freed only by an explicit reclaim step.
//
// Design:
// - Content-addressed by package hash (blake3 of bytecode + metadata)
// - Each entry stores the package, the world it was built for, and installed
//   native variant paths
// - Validation + authentication + world match on get/put
// - W^X enforcement: code pages executable, metadata pages writable
// - Per-unit access: func_id + variant_hash for fine-grained reuse
// - LRU eviction with configurable size limits
// - Dependency hash tracking for invalidation

use blake3::Hasher;
use hex;
use crate::artifact::format::summaries::{
    split_trailer, ArtifactSummaries, SummaryAdmissionError, SUMMARIES_SECTION_VERSION,
    SUMMARIES_TRAILER_LEN,
};
use crate::artifact::format::trailer::{
    split_artifact_trailers, TrailerKind, TRAILER_HEADER_LEN,
};
use crate::artifact::cache::metrics::{
    BudgetResource, CacheGauges, CacheMetrics, CacheMetricsRecorder, CacheOp, METRICS_FILE,
};
use crate::artifact::format::{NativeVariant, Package, StackMap, UnwindInfo, PACKAGE_VERSION};
use crate::artifact::selection::{selection_from_env, ProfileError, SelectionPlan};
use crate::artifact::validate::{validate_package, ValidationError};
use crate::artifact::format::jxgm::{verify_gc_stack_map_section, GcPollSites};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

// P9: the complete cache-admission key and the authentication policy live
// beside this file. They are declared here rather than in `src/lib.rs` so the
// artifact subtree stays self-contained.
pub mod world;
pub mod auth;
// P9: the cache's own instrumentation. The Phase-9 gate asks for measured
// cold/warm/total time, hit rate and budget enforcement, and a number a
// caller could edit is not a measurement — so the counters live here, behind
// the cache, and are handed out as read-only snapshots.
pub mod metrics;

/// Default unit-count budget: one million live native units.
///
/// The byte budget is 1GB by default; the unit budget is stated separately
/// because a cache can be nearly empty in bytes and still hold more units
/// than an index is meant to describe. The default is deliberately large
/// enough that no existing caller changes behaviour, and small enough that
/// the limit is real rather than decorative.
pub const DEFAULT_MAX_UNITS: usize = 1_048_576;

/// The share of a cache's memory budget that offline profile-guided selection
/// may commit to native code (M4).
///
/// A put charges each selected variant's code twice — once inside the package
/// file, which embeds it, and once as the installed unit file — beside the
/// package's own bytecode and metadata, and a cache holds more than one
/// artifact. A quarter therefore leaves room for the duplicate, the fixed
/// sections and the rest of the cache's contents, while the cache's own byte
/// budget stays the hard limit that refuses by name whatever does not fit.
/// See [`ArtifactCache::selection_budget_bytes`].
pub const SELECTION_BUDGET_SHARE: u64 = 4;

/// One function whose native unit a package load can take from the cache
/// instead of recompiling.
#[derive(Debug, Clone)]
pub struct ReuseUnit {
    pub func_id: u32,
    /// The cached unit: world-matched, epoch-current, and its code bytes
    /// re-hashed from disk.
    pub cached: CachedVariant,
    /// The variant the package itself carries for this function, when it
    /// carries one. Present so a caller can compare the two before choosing.
    pub packaged: Option<NativeVariant>,
}

/// What loading one package would do, function by function (BASELINE M4:
/// per-unit artifact reuse).
///
/// The plan is decided *before* anything is installed, so a caller can report
/// it, measure it, or decline it. Every branch is fail-closed:
///
/// * `reuse` — a cached unit whose world matches this process exactly. Its
///   code was authenticated against the bytes on disk.
/// * `recompile` — the package carries a variant this host can run, but no
///   cached unit matches, so the function is compiled fresh.
/// * `decline` — the package carries variants and *none* of them can run
///   here (wrong ABI, architecture, backend, or a CPU feature the host
///   lacks). These are BASELINE M3's missing native variants: the function
///   runs on JX-VM bytecode, and the reason travels with it.
/// * `vm_only` — the package carries no native variant for the function at
///   all, so bytecode is its only path.
#[derive(Debug, Clone)]
pub struct UnitReusePlan {
    pub reuse: Vec<ReuseUnit>,
    pub recompile: Vec<u32>,
    pub decline: Vec<(u32, crate::artifact::selection::VariantRejection)>,
    pub vm_only: Vec<u32>,
    /// Functions the package carries at least one native variant for.
    pub considered: usize,
}

impl UnitReusePlan {
    /// Fraction of the functions with native variants that a cache hit
    /// covers. Zero when there is nothing to reuse.
    pub fn hit_rate(&self) -> f64 {
        if self.considered == 0 {
            0.0
        } else {
            self.reuse.len() as f64 / self.considered as f64
        }
    }

    /// Functions that will run natively after this load.
    pub fn native_funcs(&self) -> usize {
        self.reuse.len() + self.recompile.len()
    }
}

/// Cache entry for a validated package.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CacheEntry {
    pub package_hash: [u8; 32],
    pub native_variants: Vec<CachedVariant>,
    pub installed_at: SystemTime,
    pub last_accessed: SystemTime,
    pub access_count: u64,
    /// P9: the complete world this entry was built for. A hit requires an
    /// exact match against the current world — not just the content hash.
    pub world: world::WorldManifest,
    /// P9: true once the entry has been invalidated. A retired entry is out of
    /// service immediately; its files are freed later by
    /// [`ArtifactCache::reclaim_retired`].
    pub retired: bool,
}

/// Cached native variant with file paths and metadata.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CachedVariant {
    pub func_id: u32,
    pub variant_hash: [u8; 32],
    pub code_path: PathBuf,
    pub metadata_path: PathBuf,
    pub bytecode_hash: [u8; 32],
    pub summary_hashes: Vec<[u8; 32]>,
    pub target_features: crate::artifact::format::TargetFeatures,
    pub abi_fingerprint: [u8; 32],
    pub installed_at: SystemTime,
    pub last_accessed: SystemTime,
    pub access_count: u64,
    pub code_size: usize,
    pub metadata_size: usize,
    /// P9: blake3 of the world manifest this variant was compiled for.
    pub world_hash: [u8; 32],
    /// P9: the reclamation epoch this variant was recorded under.
    pub reclamation_epoch: u64,
    /// P9: retired variants are out of service but not yet freed.
    pub retired: bool,
}

/// One invalidated-but-not-yet-freed cache object.
///
/// This is the whole point of separating invalidation from reclamation: the
/// record survives here, with its paths, until an explicit reclaim runs.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PendingReclamation {
    pub package_hash: [u8; 32],
    pub func_id: u32,
    pub variant_hash: [u8; 32],
    pub code_path: PathBuf,
    pub metadata_path: PathBuf,
    /// Present when the whole package file goes with the last variant.
    pub package_path: Option<PathBuf>,
    pub size_bytes: u64,
    pub retired_at_epoch: u64,
}

/// Dependency tracking for cache invalidation.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct DependencyInfo {
    pub func_id: u32,
    pub depends_on: Vec<u32>, // func_ids this function depends on
    pub world_hash: [u8; 32],
    pub bytecode_hash: [u8; 32],
}

/// Cache index mapping package hash to cache entry.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct CacheIndex {
    pub entries: HashMap<[u8; 32], CacheEntry>,
    /// Per-unit index: func_id -> variant_hash -> package_hash
    pub unit_index: HashMap<u32, HashMap<[u8; 32], [u8; 32]>>,
    /// Dependency tracking for invalidation
    pub dependencies: HashMap<u32, DependencyInfo>,
    /// LRU access order (most recent at back)
    pub lru_order: VecDeque<([u8; 32], u32, [u8; 32])>, // (package_hash, func_id, variant_hash)
    /// Maximum cache size in bytes
    pub max_size_bytes: u64,
    /// P9: maximum number of live native units the cache will hold. The
    /// unit-count half of the memory budget: a cache can be nearly empty in
    /// bytes and still hold more units than the index is meant to describe.
    pub max_units: usize,
    /// Current cache size in bytes
    pub current_size_bytes: u64,
    /// P9: invalidated objects awaiting reclamation (invalidate != free).
    pub pending_reclamation: Vec<PendingReclamation>,
    /// P9: the reclamation epoch of this cache. Bumped when native code this
    /// cache's entries may name has been unmapped, and **persisted**, so a
    /// cache opened later (in this process or the next one) refuses entries
    /// recorded under an older epoch rather than naming pages that are gone.
    pub reclamation_epoch: u64,
}

/// Authenticated artifact cache.
pub struct ArtifactCache {
    pub root: PathBuf,
    index: Arc<Mutex<CacheIndex>>,
    /// Maximum cache size in bytes (default: 1GB)
    max_size_bytes: u64,
    /// P9: maximum number of live native units (default: 1M). Enforced on
    /// every put alongside the byte budget, so a cache that is small in bytes
    /// is not unbounded in units.
    max_units: usize,
    /// P9: the world this cache admits artifacts for. Every get/put is
    /// measured against it.
    world: world::WorldManifest,
    /// P9: how the cache authenticates what it hands out.
    auth: auth::AuthPolicy,
    /// P9: the reclamation epoch this cache was opened under. Entries recorded
    /// under an older epoch are stale: the code they name may have been
    /// unmapped. A cache opened *after* a reclamation starts at the newer
    /// epoch, so entries persisted by an earlier process are refused.
    epoch: u64,
    /// P9: this cache's own instrumentation. Write-side only; a caller reads a
    /// snapshot through [`ArtifactCache::metrics`].
    metrics: Mutex<CacheMetricsRecorder>,
    /// P9: true once an event the persisted record carries has been recorded
    /// and not yet written. Read paths never set it, so a warm read costs no
    /// extra write; the record is flushed with the next index write and when
    /// the handle is dropped.
    metrics_dirty: AtomicBool,
}

/// Errors from cache operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CacheError {
    Io(String),
    Validation(ValidationError),
    NotFound,
    AlreadyExists,
    Corrupted(String),
    /// P9: the cached artifact was built for a different world.
    World(world::WorldMismatch),
    /// P9: authentication refused the artifact (tamper, bad MAC, unknown key).
    Auth(auth::AuthError),
    /// P9: a version limit was exceeded.
    VersionLimit {
        component: &'static str,
        got: u32,
        max: u32,
    },
    /// P9/C3: the artifact's summaries section did not admit into this world.
    ///
    /// A package that carries summaries is only served when every record
    /// re-derives its own hash, the whole-program world hash re-derives from
    /// the records beside it, every callee has a record, and every record's
    /// declared world dependencies are satisfied by the world being loaded
    /// into. Each of those is named here so a refusal is diagnosable rather
    /// than silent.
    Summaries(SummaryAdmissionError),
    /// P9: the memory budget refused a put.
    ///
    /// The two budgets are independent — bytes and live units — and the
    /// refusal names which one refused, what its limit was, and what was
    /// asked of it. A budget failure is a *refusal*, never a silent eviction
    /// of something a live frame may still be executing.
    BudgetExceeded {
        /// Which budget refused.
        resource: BudgetResource,
        /// The budget's limit, in the resource's own units.
        limit: u64,
        /// What the put needed beyond it.
        requested: u64,
    },
    /// M4: a corpus profile was asked for and could not be used.
    ///
    /// Profile-guided selection fails closed. A profile that is missing,
    /// unreadable, not UTF-8 text, malformed on any line, self-contradicting,
    /// or paired with a hit gate that is not a number refuses the put rather
    /// than falling back to "select everything" or "select nothing" — a build
    /// that silently used a different corpus than the one asked for is not the
    /// build that was asked for. The refusal names the file and the line, so a
    /// build log says which profile to fix.
    SelectionProfile(ProfileError),
}

impl std::fmt::Display for CacheError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CacheError::Io(e) => write!(f, "I/O error: {}", e),
            CacheError::Validation(e) => write!(f, "validation error: {}", e),
            CacheError::NotFound => write!(f, "not found in cache"),
            CacheError::AlreadyExists => write!(f, "already exists in cache"),
            CacheError::Corrupted(e) => write!(f, "cache corrupted: {}", e),
            CacheError::World(m) => write!(f, "world mismatch: {}", m),
            CacheError::Auth(e) => write!(f, "authentication failed: {}", e),
            CacheError::VersionLimit { component, got, max } => write!(
                f,
                "{} version {} exceeds the supported maximum {}",
                component, got, max
            ),
            CacheError::Summaries(e) => write!(f, "summaries not admissible: {}", e),
            CacheError::BudgetExceeded {
                resource,
                limit,
                requested,
            } => write!(
                f,
                "memory budget exceeded: {} limit {} cannot hold {}",
                resource, limit, requested
            ),
            CacheError::SelectionProfile(e) => {
                write!(f, "selection profile refused: {}", e)
            }
        }
    }
}

impl std::error::Error for CacheError {}

impl From<std::io::Error> for CacheError {
    fn from(e: std::io::Error) -> Self {
        CacheError::Io(e.to_string())
    }
}

impl From<ValidationError> for CacheError {
    fn from(e: ValidationError) -> Self {
        CacheError::Validation(e)
    }
}

impl From<world::WorldMismatch> for CacheError {
    fn from(e: world::WorldMismatch) -> Self {
        CacheError::World(e)
    }
}

impl From<auth::AuthError> for CacheError {
    fn from(e: auth::AuthError) -> Self {
        CacheError::Auth(e)
    }
}

impl From<SummaryAdmissionError> for CacheError {
    fn from(e: SummaryAdmissionError) -> Self {
        CacheError::Summaries(e)
    }
}

impl ArtifactCache {
    /// Create a new cache at the given root directory.
    pub fn new(root: PathBuf) -> Result<Self, CacheError> {
        Self::with_max_size(root, 1_073_741_824) // 1GB default
    }

    /// Create a new cache with a specific maximum size.
    pub fn with_max_size(root: PathBuf, max_size_bytes: u64) -> Result<Self, CacheError> {
        Self::build(root, max_size_bytes, world::WorldManifest::current_zeroed(), auth::AuthPolicy::Open)
    }

    /// Create a cache that admits only artifacts built for `world`.
    pub fn with_world(root: PathBuf, world: world::WorldManifest) -> Result<Self, CacheError> {
        Self::build(root, 1_073_741_824, world, auth::AuthPolicy::Open)
    }

    /// Create a cache with an explicit authentication policy.
    pub fn with_auth(root: PathBuf, auth: auth::AuthPolicy) -> Result<Self, CacheError> {
        Self::build(root, 1_073_741_824, world::WorldManifest::current_zeroed(), auth)
    }

    /// Create a cache with both memory budgets set explicitly.
    ///
    /// The byte budget bounds the bytes on disk; the unit budget bounds the
    /// number of live native units the index describes. Both are enforced on
    /// every put, and a refusal names which one refused.
    pub fn with_limits(
        root: PathBuf,
        max_size_bytes: u64,
        max_units: usize,
    ) -> Result<Self, CacheError> {
        Self::build_with_limits(
            root,
            max_size_bytes,
            max_units,
            world::WorldManifest::current_zeroed(),
            auth::AuthPolicy::Open,
        )
    }

    /// The full constructor: size budget, admission world and auth policy.
    pub fn build(
        root: PathBuf,
        max_size_bytes: u64,
        world: world::WorldManifest,
        auth: auth::AuthPolicy,
    ) -> Result<Self, CacheError> {
        Self::build_with_limits(root, max_size_bytes, DEFAULT_MAX_UNITS, world, auth)
    }

    /// [`ArtifactCache::build`] with the unit-count budget stated explicitly.
    ///
    /// The unit budget is persisted with the index, so a cache reopened later
    /// keeps the limit it was opened with rather than silently growing.
    fn build_with_limits(
        root: PathBuf,
        max_size_bytes: u64,
        max_units: usize,
        world: world::WorldManifest,
        auth: auth::AuthPolicy,
    ) -> Result<Self, CacheError> {
        fs::create_dir_all(&root)?;
        fs::create_dir_all(root.join("packages"))?;
        fs::create_dir_all(root.join("native"))?;
        fs::create_dir_all(root.join("metadata"))?;
        fs::create_dir_all(root.join("retired"))?;

        let index_path = root.join("index.bin");
        let index = if index_path.exists() {
            match fs::read(&index_path) {
                Ok(bytes) => match bincode::deserialize::<CacheIndex>(&bytes) {
                    // An index written by an older format (or a tampered one)
                    // is not trusted: the cache starts empty rather than
                    // admitting entries it cannot interpret.
                    Ok(mut index) => {
                        if index.max_size_bytes == 0 {
                            index.max_size_bytes = max_size_bytes;
                        }
                        // An index from before the unit budget existed reads
                        // back with no limit recorded; it gets this cache's
                        // limit rather than an accidental zero, which would
                        // refuse every put.
                        if index.max_units == 0 {
                            index.max_units = max_units;
                        }
                        index
                    }
                    Err(_) => CacheIndex {
                        max_size_bytes,
                        max_units,
                        ..CacheIndex::default()
                    },
                },
                Err(_) => CacheIndex {
                    max_size_bytes,
                    max_units,
                    ..CacheIndex::default()
                },
            }
        } else {
            CacheIndex {
                entries: HashMap::new(),
                unit_index: HashMap::new(),
                dependencies: HashMap::new(),
                lru_order: VecDeque::new(),
                max_size_bytes,
                max_units,
                current_size_bytes: 0,
                pending_reclamation: Vec::new(),
                reclamation_epoch: 0,
            }
        };

        // The epoch comes from the index, not from the process: it is
        // persisted so a cache opened after a reclamation — in this process or
        // the next one — refuses entries recorded under the older epoch.
        let epoch = index.reclamation_epoch;
        // The admission world carries the same epoch, so an entry recorded
        // now is stamped with the epoch it was actually recorded under.
        let mut world = world;
        world.reclamation_epoch = epoch;
        // The event record a previous process left behind, read before the
        // root and the policy move into the cache. Fail-closed: a record that
        // does not verify is an empty one.
        let metrics = Mutex::new(Self::load_metrics(&root, auth.key()));

        Ok(ArtifactCache {
            root,
            index: Arc::new(Mutex::new(index)),
            max_size_bytes,
            max_units,
            world,
            auth,
            epoch,
            metrics,
            metrics_dirty: AtomicBool::new(false),
        })
    }

    /// The world this cache admits artifacts for.
    pub fn current_world(&self) -> &world::WorldManifest {
        &self.world
    }

    /// Replace the admission world. Used when the guest source changes.
    pub fn set_world(&mut self, world: world::WorldManifest) {
        self.world = world;
    }

    /// Register the blake3 of the guest source this cache is compiling for.
    /// The source hash is part of the world key, so a different source is a
    /// different world even when the bytecode hash collides.
    pub fn set_source_hash(&mut self, source_hash: [u8; 32]) {
        self.world.source_hash = source_hash;
        self.world.canonicalize();
    }

    /// Attach the runtime ABI fingerprint to the admission world.
    pub fn set_abi_fingerprint(&mut self, abi_fingerprint: [u8; 32]) {
        self.world.abi_fingerprint = abi_fingerprint;
    }

    /// Name the code generator this cache admits artifacts for.
    ///
    /// The backend is part of the world key: a unit built by LLVM and a
    /// unit built by Cranelift are different artifacts even for the same
    /// program, target and ABI, so they must never share a cache entry.
    /// Changing it turns every previously recorded unit into a world
    /// mismatch — a clean miss that is recompiled, never a wrong answer
    /// served from the other backend's bytes.
    pub fn set_backend(&mut self, backend: &str) {
        self.world.backend = backend.to_string();
        self.world.canonicalize();
    }

    /// The authentication policy in force.
    pub fn auth_policy(&self) -> &auth::AuthPolicy {
        &self.auth
    }

    /// Require a valid keyed MAC for every artifact this cache hands out.
    pub fn require_authentication(&mut self, key: [u8; 32]) {
        self.auth = auth::AuthPolicy::with_key(key);
    }

    /// The maximum cache size in bytes.
    pub fn max_size_bytes(&self) -> u64 {
        self.max_size_bytes
    }

    /// The maximum number of live native units the cache will hold.
    ///
    /// The unit-count half of the memory budget. It is enforced on every put
    /// alongside the byte budget, so a cache with room in bytes is not
    /// unbounded in units.
    pub fn max_units(&self) -> usize {
        self.max_units
    }

    /// A read-only snapshot of everything this cache has measured.
    ///
    /// There is no way to write to it: the counters are recorded by the cache
    /// itself as operations happen, and a caller gets a copy. That is what
    /// makes the P9 numbers — cold, warm, total, hit rate, budget refusals,
    /// reclamation — evidence rather than an assertion.
    pub fn metrics(&self) -> CacheMetrics {
        let gauges = self.gauges();
        let mut recorder = match self.metrics.lock() {
            Ok(m) => m,
            Err(poisoned) => poisoned.into_inner(),
        };
        recorder.stamp_gauges(gauges);
        recorder.snapshot()
    }

    /// The live gauges a metrics snapshot is stamped with.
    ///
    /// Read under the index lock so a snapshot never describes a cache state
    /// that never existed: the byte total, the live unit count and the
    /// pending-reclamation depth are all read from the same index generation.
    fn gauges(&self) -> CacheGauges {
        let index = match self.index.lock() {
            Ok(i) => i,
            Err(poisoned) => poisoned.into_inner(),
        };
        let unit_count = index
            .entries
            .values()
            .map(|e| e.native_variants.iter().filter(|v| !v.retired).count())
            .sum();
        CacheGauges {
            size_bytes: index.current_size_bytes,
            unit_count,
            max_size_bytes: index.max_size_bytes,
            max_units: index.max_units,
            entries: index.entries.len(),
            pending_reclamation: index.pending_reclamation.len(),
        }
    }

    /// Record one read and its outcome. A hit and a miss are timed in
    /// separate buckets, and both count as reads.
    fn record_read(&self, hit: CacheOp, miss: CacheOp, elapsed: Duration, ok: bool) {
        let op = if ok { hit } else { miss };
        self.record_op(op, elapsed);
    }

    /// Record one operation and its duration.
    fn record_op(&self, op: CacheOp, elapsed: Duration) {
        let mut recorder = match self.metrics.lock() {
            Ok(m) => m,
            Err(poisoned) => poisoned.into_inner(),
        };
        recorder.record(op, elapsed);
    }

    /// Record that a put was refused by a named budget.
    fn record_refusal(&self, resource: BudgetResource) {
        {
            let mut recorder = match self.metrics.lock() {
                Ok(m) => m,
                Err(poisoned) => poisoned.into_inner(),
            };
            recorder.record_refusal(resource);
        }
        self.mark_metrics_dirty();
    }

    /// Record that one object was staged for reclamation — retired out of
    /// service, with its files still on disk.
    fn record_retirement(&self) {
        {
            let mut recorder = match self.metrics.lock() {
                Ok(m) => m,
                Err(poisoned) => poisoned.into_inner(),
            };
            recorder.record_retirement();
        }
        self.mark_metrics_dirty();
    }

    /// Record what one reclamation step actually freed.
    fn record_reclamation(&self, objects: u64, bytes: u64) {
        {
            let mut recorder = match self.metrics.lock() {
                Ok(m) => m,
                Err(poisoned) => poisoned.into_inner(),
            };
            recorder.record_reclamation(objects, bytes);
        }
        self.mark_metrics_dirty();
    }

    /// Record that one live unit was evicted to make room.
    fn record_eviction(&self) {
        {
            let mut recorder = match self.metrics.lock() {
                Ok(m) => m,
                Err(poisoned) => poisoned.into_inner(),
            };
            recorder.record_eviction();
        }
        self.mark_metrics_dirty();
    }

    /// Record one offline profile-guided selection plan (M4) into this cache's
    /// metrics, so the decision a load made is visible through the same
    /// read-only snapshot every other number is.
    ///
    /// Recording a plan changes nothing about admission: the counters say
    /// which variants the build chose and why it refused the rest, and a
    /// later read is still a hit only if the world, the bytes and the MAC all
    /// check out. A profile narrows what gets built; it never widens what
    /// gets served.
    ///
    /// The decision is written to disk as it is made. A selection runs on a
    /// path that records no index entry, so this is the one event that would
    /// otherwise die with the process that made it — and the P9 gate asks
    /// that a cache opened by the next process can still say what the build
    /// chose.
    pub fn record_selection_plan(&self, plan: &SelectionPlan) {
        {
            let mut recorder = match self.metrics.lock() {
                Ok(m) => m,
                Err(poisoned) => poisoned.into_inner(),
            };
            recorder.record_selection(plan);
        }
        self.mark_metrics_dirty();
        let _ = self.persist_metrics();
    }

    /// Stage one retired object for reclamation, counting it as it goes.
    ///
    /// Every route to reclamation — eviction, invalidation, dependency change,
    /// explicit removal — stages through here, so the retired-object count is
    /// the number of objects that actually left service rather than a number
    /// reconstructed from a code path someone remembered to update.
    fn stage_reclamation(&self, index: &mut CacheIndex, pending: PendingReclamation) {
        index.pending_reclamation.push(pending);
        self.record_retirement();
    }

    /// The reclamation epoch this cache is admitting under.
    pub fn reclamation_epoch(&self) -> u64 {
        self.epoch
    }

    /// Record that native code this cache's entries may name has been
    /// reclaimed. Every entry recorded under an older epoch becomes stale and
    /// is refused until it is rebuilt.
    ///
    /// This is the explicit notification that keeps invalidation and
    /// reclamation separate: the ledger unmaps, and the *owner of the cache*
    /// decides when cached entries stop being admissible. The new epoch is
    /// persisted, so a cache opened later — in this process or the next one —
    /// inherits it.
    pub fn note_reclamation(&mut self) {
        self.epoch += 1;
        self.world.reclamation_epoch = self.epoch;
        let mut index = match self.index.lock() {
            Ok(i) => i,
            Err(_) => return,
        };
        index.reclamation_epoch = self.epoch;
        let _ = self.persist_index(&mut index);
    }

    /// Fold a [`crate::artifact::install::ReclamationLedger`]'s reclamation
    /// generation into this cache's epoch.
    ///
    /// The ledger unmaps code; it does not know which cache named it. This is
    /// the handoff: the owner of both calls it after a real unmap so entries
    /// recorded under the older epoch stop being served.
    pub fn note_reclamation_generation(&mut self, generation: u64) {
        if generation > self.epoch {
            self.epoch = generation;
            self.world.reclamation_epoch = self.epoch;
            let mut index = match self.index.lock() {
                Ok(i) => i,
                Err(_) => return,
            };
            index.reclamation_epoch = self.epoch;
            let _ = self.persist_index(&mut index);
        }
    }

    /// Get a package from the cache by its hash.
    ///
    /// A hit requires **all** of: the entry exists, is not retired, its
    /// recorded world matches the current world completely, its content hash
    /// re-derives from the bytes on disk, its MAC verifies, and its versions
    /// are within limits. Any failure is a miss.
    pub fn get(&self, package_hash: &[u8; 32]) -> Option<Package> {
        self.admit(package_hash).ok()
    }

    /// [`ArtifactCache::get`] with the refusal reason preserved.
    ///
    /// This is the diagnostic entry point: a caller that wants to know *why*
    /// a hit was refused (wrong world, tampered bytes, bad MAC, stale epoch)
    /// uses this instead of `get`.
    ///
    /// The call is measured: a hit and a miss are timed separately and both
    /// count as reads, so the hit rate the cache reports is a fraction of work
    /// actually done. [`ArtifactCache::admit_measured`] is the unmeasured
    /// form used where the read is an internal step rather than an operation.
    pub fn admit(&self, package_hash: &[u8; 32]) -> Result<Package, CacheError> {
        let started = Instant::now();
        let outcome = self.admit_measured(package_hash);
        self.record_read(CacheOp::GetHit, CacheOp::GetMiss, started.elapsed(), outcome.is_ok());
        outcome
    }

    /// The full P9 admission chain, with no instrumentation.
    ///
    /// Every check [`ArtifactCache::admit`] makes is made here too, so a
    /// caller that must not disturb the metrics — a validation probe, or an
    /// internal step of another operation — gets exactly the same answer.
    fn admit_measured(&self, package_hash: &[u8; 32]) -> Result<Package, CacheError> {
        // 1. Index lookup: present, not retired.
        let recorded_world = {
            let index = self
                .index
                .lock()
                .map_err(|_| CacheError::Io("lock poisoned".into()))?;
            let entry = index
                .entries
                .get(package_hash)
                .ok_or(CacheError::NotFound)?;
            if entry.retired {
                return Err(CacheError::NotFound);
            }
            entry.world.clone()
        };

        // 2. Load the bytes and decode them.
        let pkg_path = self.root.join("packages").join(hex::encode(package_hash));
        let bytes = fs::read(&pkg_path).map_err(|_| CacheError::NotFound)?;
        let pkg = Package::decode(&bytes).map_err(CacheError::Corrupted)?;

        // 3. Version limits (fail closed on anything newer than we support).
        check_version_limits(&pkg)?;

        // 4. Authentication: re-derive the content hash from the sections and
        //    verify the keyed MAC. Tampered or unsigned artifacts stop here.
        auth::authenticate_package(&pkg, &self.auth)?;

        // 5. Structural validation.
        validate_package(&pkg)?;

        // 6. Summaries admission (C3/P9). A package that carries per-function
        //    summary records is only a hit when those records still admit into
        //    the world this process loads into: each record's self-hash, the
        //    whole-program world hash re-derived from the records beside it,
        //    the call-graph closure, and every record's world verdict. A
        //    package with no summaries is admitted exactly as it always was.
        self.admit_summaries(&pkg)?;
        // 6b. GC stack map admission (F2/C4). A package that carries a JXGM
        //     section is only a hit when that section still validates against
        //     the image it describes: the collector acts on these bytes, so a
        //     section that does not check out is a refusal, never a guess. A
        //     package with no section is admitted exactly as it always was.
        self.admit_gc_stack_maps(&pkg)?;

        // 7. Complete world-manifest match. This is the admission gate: the
        //    recorded world is compared field by field against the world this
        //    process would build the same program in.
        let current = self.world.for_package(&pkg);
        recorded_world.compare(&current)?;
        // A stale epoch is refused even when everything else matches: the code
        // this entry names may already have been unmapped.
        if recorded_world.reclamation_epoch < self.epoch {
            return Err(CacheError::World(world::WorldMismatch::StaleEpoch {
                entry_epoch: recorded_world.reclamation_epoch,
                current_epoch: self.epoch,
            }));
        }

        // 8. Touch LRU/access stats for a real hit.
        {
            let mut index = self
                .index
                .lock()
                .map_err(|_| CacheError::Io("lock poisoned".into()))?;
            if let Some(entry) = index.entries.get_mut(package_hash) {
                let now = SystemTime::now();
                entry.last_accessed = now;
                entry.access_count += 1;
                // One LRU record per real variant, so eviction stays honest.
                let variants: Vec<(u32, [u8; 32])> = entry
                    .native_variants
                    .iter()
                    .map(|v| (v.func_id, v.variant_hash))
                    .collect();
                for (func_id, variant_hash) in variants {
                    Self::update_lru(&mut index, *package_hash, func_id, variant_hash);
                }
                let _ = self.persist_index(&index);
            }
        }

        Ok(pkg)
    }

    /// Admit a package's summaries section into this cache's world.
    ///
    /// A package with no section has nothing to check and is admitted exactly
    /// as it always was. A package *with* a section is checked in full, and
    /// every failure is a refusal: this is the fail-closed half of C3, and it
    /// runs on both the put path (so an inadmissible package never enters the
    /// cache) and the hit path (so a tampered or stale one is never served).
    fn admit_summaries(&self, package: &Package) -> Result<(), CacheError> {
        match &package.summaries {
            None => Ok(()),
            Some(section) => section
                .admit(&self.world.loading_world())
                .map_err(CacheError::Summaries),
        }
    }

    /// Read only the summaries trailer of a package file on disk.
    ///
    /// A unit admission must make the same summaries checks a package
    /// admission makes, and it must not read a whole package to do it: the
    /// sections are the last things in the file, so a few small reads at known
    /// offsets are enough. A package file that is absent — a bare unit, or one
    /// whose package was reclaimed — carries no summaries, which is not an
    /// error; a file whose trailer is present but not readable exactly is.
    ///
    /// The reads walk the trailers rather than assuming one: a container may
    /// carry the JXGM GC stack map section *outside* the JXSM summaries
    /// section, and a reader that only looked at the last 16 bytes would call
    /// such a file summary-free and skip the admission it owes.
    fn package_summaries_on_disk(path: &Path) -> Result<Option<ArtifactSummaries>, CacheError> {
        use std::io::{Read, Seek, SeekFrom};

        let mut file = match fs::File::open(path) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(CacheError::Io(e.to_string())),
        };
        let len = file
            .metadata()
            .map_err(|e| CacheError::Io(e.to_string()))?
            .len() as usize;
        // The end of the region still to be identified, walking inward.
        let mut end = len;
        loop {
            if end < TRAILER_HEADER_LEN {
                return Ok(None);
            }
            let mut frame = [0u8; TRAILER_HEADER_LEN];
            file.seek(SeekFrom::End(-(end as i64)))
                .map_err(|e| CacheError::Io(e.to_string()))?;
            file.read_exact(&mut frame)
                .map_err(|e| CacheError::Io(e.to_string()))?;
            let Some(kind) = TrailerKind::from_magic(&frame[0..4]) else {
                // Not a section this build reads. For a bare package body that
                // is simply the body's own last bytes.
                return Ok(None);
            };
            let version = u32::from_le_bytes([frame[4], frame[5], frame[6], frame[7]]);
            if version != kind.version() {
                return Err(CacheError::Summaries(SummaryAdmissionError::Malformed(
                    format!(
                        "{} section version mismatch: got {version}, expected {}",
                        kind.name(),
                        kind.version()
                    ),
                )));
            }
            let body_len = u64::from_le_bytes([
                frame[8], frame[9], frame[10], frame[11], frame[12], frame[13], frame[14],
                frame[15],
            ]) as usize;
            let total = body_len.checked_add(TRAILER_HEADER_LEN).ok_or_else(|| {
                CacheError::Summaries(SummaryAdmissionError::Malformed(format!(
                    "{} section length overflow",
                    kind.name()
                )))
            })?;
            if total > end {
                return Err(CacheError::Summaries(SummaryAdmissionError::Malformed(
                    format!("{} section body out of bounds", kind.name()),
                )));
            }
            if kind == TrailerKind::GcStackMaps {
                // Not the section we are after: step over it and look at what
                // precedes it.
                end -= total;
                continue;
            }
            let mut tail = vec![0u8; total];
            file.seek(SeekFrom::End(-(end as i64)))
                .map_err(|e| CacheError::Io(e.to_string()))?;
            file.read_exact(&mut tail)
                .map_err(|e| CacheError::Io(e.to_string()))?;
            // `split_trailer` re-checks the version and requires the body to be
            // the canonical encoding of the section it claims to be, so the two
            // reads above cannot be used to smuggle in a non-canonical section.
            let (base_len, section) = split_trailer(&tail).map_err(|e| {
                CacheError::Summaries(SummaryAdmissionError::Malformed(e))
            })?;
            debug_assert_eq!(base_len, 0, "the tail is exactly the section");
            return Ok(section);
        }
    }

    /// Admit a package's GC stack map section, if it carries one.
    ///
    /// The JXGM section is what a collector acts on, so it is validated
    /// against the image it describes rather than trusted: every record's own
    /// hash, the section hash chaining them, the frame size the package
    /// records, and coverage of every poll site the package declares. A
    /// package with no section has nothing to check and is admitted exactly as
    /// it always was; a package whose section does not validate is refused.
    fn admit_gc_stack_maps(&self, package: &Package) -> Result<(), CacheError> {
        let Some(section) = &package.gc_stack_maps else {
            return Ok(());
        };
        // The section names the function it belongs to. A package whose native
        // variants say nothing about that function has no poll sites to check
        // coverage against, and a section nobody can check is not admissible.
        let variant = package
            .native_variants
            .iter()
            .find(|nv| nv.func_id == section.func_id)
            .ok_or_else(|| {
                CacheError::Corrupted(format!(
                    "GC stack map section names function {}, which this package has no native variant for",
                    section.func_id
                ))
            })?;
        verify_gc_stack_map_section(
            section,
            variant.unwind_info.frame_size,
            &GcPollSites::from_artifact(&variant.stack_maps),
        )
        .map_err(|e| {
            CacheError::Corrupted(format!(
                "GC stack map section for function {} is not admissible: {e}",
                section.func_id
            ))
        })
    }

    /// Put a package into the cache.
    ///
    /// The entry records the complete world it was built for, so a later get
    /// can refuse it when any component of that world has moved.
    ///
    /// The write is measured. A put the memory budget refuses is counted as a
    /// refusal naming the resource that refused it, and is *not* counted as a
    /// write — so the put timing is the cost of writes that happened, and the
    /// refusal counters are the evidence that the budget is enforced.
    pub fn put(&mut self, package: Package) -> Result<(), CacheError> {
        let started = Instant::now();
        match self.put_measured(package) {
            Ok(()) => {
                self.record_op(CacheOp::Put, started.elapsed());
                Ok(())
            }
            Err(e) => {
                if let CacheError::BudgetExceeded { resource, .. } = &e {
                    self.record_refusal(*resource);
                }
                Err(e)
            }
        }
    }

    /// [`ArtifactCache::put`] with no instrumentation.
    ///
    /// Every admission check the measured wrapper reports on is made here, so
    /// the two cannot drift: a package refused here is refused there.
    fn put_measured(&mut self, package: Package) -> Result<(), CacheError> {
        // Version limits first: an artifact newer than this build understands
        // is refused before anything else looks at it.
        check_version_limits(&package)?;
        // Validate before caching
        validate_package(&package)?;
        // Authenticate what we are about to store: a package that fails its
        // own content hash or MAC never enters the cache.
        auth::authenticate_package(&package, &self.auth)?;
        // Summaries admission (C3/P9): a package whose summary records do not
        // admit into this world never enters the cache either, so a later hit
        // cannot be the first place the check runs.
        self.admit_summaries(&package)?;
        // GC stack map admission (F2/C4): the section a collector acts on is
        // validated against the image it describes before the package enters
        // the cache, so a later hit cannot be the first place the check runs.
        self.admit_gc_stack_maps(&package)?;

        let package_hash = package.header.content_hash;
        let mut recorded_world = self.world.for_package(&package);
        // The entry is stamped with the epoch it is actually recorded under,
        // so a later reclamation makes it stale.
        recorded_world.reclamation_epoch = self.epoch;
        recorded_world.canonicalize();

        // Check if already cached
        {
            let index = self.index.lock().map_err(|_| CacheError::Io("lock poisoned".into()))?;
            if index.entries.contains_key(&package_hash) {
                return Err(CacheError::AlreadyExists);
            }
        }

        // Write package to disk
        let pkg_path = self.root.join("packages").join(hex::encode(package_hash));
        let encoded = package.encode();
        fs::write(&pkg_path, &encoded)?;

        // Install native variants and record paths
        let mut native_variants = Vec::new();
        let mut total_new_bytes = encoded.len() as u64;
        for nv in &package.native_variants {
            let variant_hash = blake3::hash(&nv.code).into();
            let code_path = self.root.join("native").join(hex::encode(variant_hash));
            let metadata_path = self.root.join("metadata").join(hex::encode(variant_hash));

            // Write code and metadata (install_native_variant does the W^X mapping)
            // Here we just write the raw bytes; install.rs handles the mmap
            fs::write(&code_path, &nv.code)?;
            let metadata_bytes = bincode::serialize(&(nv.stack_maps.clone(), nv.unwind_info.clone()))
                .map_err(|e| CacheError::Corrupted(format!("metadata serialize: {}", e)))?;
            fs::write(&metadata_path, &metadata_bytes)?;
            total_new_bytes += nv.code.len() as u64 + metadata_bytes.len() as u64;

            native_variants.push(CachedVariant {
                func_id: nv.func_id,
                variant_hash,
                code_path,
                metadata_path,
                bytecode_hash: nv.bytecode_hash,
                summary_hashes: nv.summary_hashes.clone(),
                target_features: nv.target_features.clone(),
                abi_fingerprint: nv.abi_fingerprint,
                installed_at: SystemTime::now(),
                last_accessed: SystemTime::now(),
                access_count: 0,
                code_size: nv.code.len(),
                metadata_size: metadata_bytes.len(),
                world_hash: recorded_world.hash(),
                reclamation_epoch: self.epoch,
                retired: false,
            });
        }

        // Update index
        let mut index = self.index.lock().map_err(|_| CacheError::Io("lock poisoned".into()))?;
        // Memory budget: the whole-program put path enforces it too, not just
        // the per-unit path. Both halves are checked before the entry is
        // recorded: the bytes it will occupy, and the units it will add.
        self.ensure_space(&mut index, total_new_bytes)?;
        self.ensure_unit_capacity(&mut index, native_variants.len())?;
        index.entries.insert(
            package_hash,
            CacheEntry {
                package_hash,
                native_variants,
                installed_at: SystemTime::now(),
                last_accessed: SystemTime::now(),
                access_count: 0,
                world: recorded_world,
                retired: false,
            },
        );
        // The budget is only real if what we just wrote is charged for it.
        index.current_size_bytes = index.current_size_bytes.saturating_add(total_new_bytes);
        self.persist_index(&mut index)?;

        Ok(())
    }

    /// Put a package into the cache, narrowed by an offline corpus profile
    /// when one is asked for (BASELINE M4: "only native variants justified by
    /// corpus").
    ///
    /// `JX_SELECTION_PROFILE` unset — the default, and what every caller had
    /// before this existed — is exactly [`ArtifactCache::put`]: the same
    /// admission chain, the same bytes on disk, the same metrics, because it
    /// *is* `put`. When the variable names a corpus profile, the plan that
    /// profile produces is recorded through
    /// [`ArtifactCache::record_selection_plan`] and only the variants the plan
    /// selected are installed. A skipped variant is never written to disk, so
    /// the artifact that ships is the artifact the corpus paid for — and a
    /// function the plan skipped runs on JX-VM bytecode, which is correct
    /// rather than failed.
    ///
    /// **A profile is a cost hint, never a proof.** Narrowing happens *before*
    /// admission, not inside it: the narrowed package goes through the same
    /// version limits, structural validation, authentication, summaries
    /// admission and GC stack map admission every other put goes through, and
    /// a load-time capability check is unchanged by it. Selection decides
    /// which variants ship; it never decides which ones are admissible, and
    /// nothing recorded here can make a later read a hit.
    ///
    /// The budget the plan runs under is this cache's own memory budget, so
    /// "the corpus pays for it" and "the cache has room for it" are one
    /// question rather than two, and the bytes the plan commits are charged to
    /// the cache exactly as an unnarrowed put's would be.
    ///
    /// A profile that cannot be read or parsed refuses the put, naming the
    /// file: a build asked to narrow by a corpus it cannot read fails closed
    /// rather than silently shipping every variant — or none.
    pub fn put_with_selection(&mut self, package: Package) -> Result<(), CacheError> {
        let budget = self.selection_budget_bytes();
        let plan = match selection_from_env(&package.native_variants, budget) {
            Ok(Some(plan)) => plan,
            // Off by default: byte-for-byte the behaviour every caller has
            // today, because the call below is the one they already make.
            Ok(None) => return self.put(package),
            // A profile was asked for and could not be used. Fail closed:
            // never a silent fallback to shipping everything.
            Err(e) => return Err(CacheError::SelectionProfile(e)),
        };
        // The decision is evidence whether or not the narrowed put that
        // follows succeeds: the counters say which variants this build chose
        // and why it refused the rest, which is the whole point of recording
        // them on the write path rather than reconstructing them later.
        self.record_selection_plan(&plan);
        let narrowed = self.narrow_to_selection(package, &plan);
        self.put(narrowed)
    }

    /// The code-size budget offline selection runs under on this put path.
    ///
    /// A put charges every selected variant's code twice — once inside the
    /// package file, which embeds it, and once as the installed unit file —
    /// beside the package's own bytecode and metadata, and the cache holds
    /// more than one artifact. So the code a plan may commit is a fraction of
    /// the cache's memory budget rather than all of it: planning under the
    /// whole budget would produce plans whose put the byte budget then refuses
    /// by name, which would make the narrowing look like a failure instead of
    /// the saving it is. The cache's own byte budget remains the hard limit
    /// and still refuses by name whatever does not fit.
    fn selection_budget_bytes(&self) -> usize {
        let room = self.max_size_bytes / SELECTION_BUDGET_SHARE;
        usize::try_from(room).unwrap_or(usize::MAX)
    }

    /// The package a selection plan leaves behind: every variant the plan
    /// selected, in the order the producer listed them, and nothing it
    /// skipped.
    ///
    /// Matching is on `(func_id, code hash)` and the filter is
    /// order-preserving, so the narrowed artifact is a function of the plan
    /// and the package — never of a hash-map iteration order, and never of the
    /// order the plan happened to rank candidates in. The pair matters: two
    /// builds of one function can carry the same bytes, and two functions'
    /// builds are told apart by the func_id the plan charged, so a plan that
    /// selected one build ships that build rather than every variant that
    /// happens to share its code.
    ///
    /// When anything was skipped, the manifest is rebuilt for the variants
    /// that remain. The content hash covers bytecode and metadata, which
    /// narrowing does not touch, so the narrowed artifact is still the same
    /// program under the same identity — only its native builds are fewer. A
    /// GC stack map section describes one native frame; when the plan removes
    /// that frame the section goes with it, because a section nobody can check
    /// is not admissible, and the bytecode's own safepoint maps — which
    /// narrowing never touches — are what the VM runs on. A section whose
    /// frame was never shipped is left exactly as it was: narrowing an
    /// artifact must never make one admissible that was not.
    fn narrow_to_selection(&self, mut package: Package, plan: &SelectionPlan) -> Package {
        let selected: HashSet<(u32, [u8; 32])> = plan
            .selected
            .iter()
            .map(|j| (j.func_id, j.variant_hash))
            .collect();
        let before = package.native_variants.len();
        // The frames the producer shipped, before narrowing: a GC stack map
        // section is only ever dropped for a frame the plan removed, never
        // for one that was never there. Selection narrows an artifact; it
        // does not repair one.
        let shipped_frames: HashSet<u32> =
            package.native_variants.iter().map(|v| v.func_id).collect();
        package.native_variants.retain(|v| {
            let code_hash: [u8; 32] = blake3::hash(&v.code).into();
            selected.contains(&(v.func_id, code_hash))
        });
        if package.native_variants.len() == before {
            // The plan selected every candidate: the artifact is exactly what
            // the producer built, so it ships exactly as it was built — same
            // manifest, same signature, same bytes.
            return package;
        }
        package.finalize();
        // The signed message covers the manifest entries, and narrowing
        // changed them. A cache that holds the signing secret re-signs the
        // narrowed artifact with it, so what ships is what a later load
        // authenticates; a cache that does not hold it signs nothing, and the
        // put is refused exactly as the unnarrowed one would have been.
        // Selection never mints a signature it was not given the secret for.
        if package.manifest.signature.is_some() {
            if let Some(key) = self.auth.key() {
                package.sign(&key);
            }
        }
        if let Some(section) = &package.gc_stack_maps {
            let frame_was_shipped = shipped_frames.contains(&section.func_id);
            let frame_still_shipped = package
                .native_variants
                .iter()
                .any(|v| v.func_id == section.func_id);
            if frame_was_shipped && !frame_still_shipped {
                package.gc_stack_maps = None;
            }
        }
        package
    }

    /// Validate a cached package without loading it fully.
    ///
    /// Validation here means the full P9 admission chain: version limits,
    /// authentication, structural validation and the complete world match.
    ///
    /// It runs the unmeasured admission: a validation probe answers the same
    /// question a hit answers, but it is a probe, not a read, so it does not
    /// move the hit rate the cache reports.
    pub fn validate(&self, package_hash: &[u8; 32]) -> Result<(), ValidationError> {
        self.admit_measured(package_hash).map(|_| ()).map_err(|e| match e {
            CacheError::Validation(v) => v,
            CacheError::Auth(a) => ValidationError::SignatureInvalid {
                reason: format!("authentication failed: {a}"),
            },
            CacheError::VersionLimit { got, max, .. } => {
                ValidationError::UnsupportedVersion { expected: max, got }
            }
            CacheError::World(m) => ValidationError::SignatureInvalid {
                reason: format!("world mismatch: {m}"),
            },
            CacheError::Summaries(SummaryAdmissionError::MissingCallee {
                callee, ..
            }) => ValidationError::MissingSummary { func_id: callee },
            CacheError::Summaries(e) => ValidationError::SignatureInvalid {
                reason: format!("summaries not admissible: {e}"),
            },
            other => ValidationError::ContentHashMismatch {
                expected: *package_hash,
                got: [0; 32],
            },
        })
    }

    /// Remove a package from the cache.
    ///
    /// **Removal is not reclamation.** The entry leaves the index and stops
    /// being served immediately; its files are staged in
    /// [`CacheIndex::pending_reclamation`] and only freed by
    /// [`ArtifactCache::reclaim_retired`], once the caller has established
    /// that no frame is executing in that code.
    pub fn remove(&mut self, package_hash: &[u8; 32]) -> Result<(), CacheError> {
        let mut index = self.index.lock().map_err(|_| CacheError::Io("lock poisoned".into()))?;
        let epoch = self.epoch;
        if let Some(entry) = index.entries.remove(package_hash) {
            let pkg_path = self.root.join("packages").join(hex::encode(package_hash));
            // Stage the package file itself, then the per-variant files.
            let size = fs::metadata(&pkg_path).map(|m| m.len()).unwrap_or(0);
            self.stage_reclamation(
                &mut index,
                PendingReclamation {
                    package_hash: *package_hash,
                    func_id: u32::MAX,
                    variant_hash: [0; 32],
                    code_path: pkg_path.clone(),
                    metadata_path: pkg_path.clone(),
                    package_path: Some(pkg_path),
                    size_bytes: size,
                    retired_at_epoch: epoch,
                },
            );
            for nv in &entry.native_variants {
                self.stage_reclamation(
                    &mut index,
                    PendingReclamation {
                        package_hash: *package_hash,
                        func_id: nv.func_id,
                        variant_hash: nv.variant_hash,
                        code_path: nv.code_path.clone(),
                        metadata_path: nv.metadata_path.clone(),
                        package_path: None,
                        size_bytes: (nv.code_size + nv.metadata_size) as u64,
                        retired_at_epoch: epoch,
                    },
                );
            }
            // Drop from the unit index and LRU so nothing can be served again.
            for nv in &entry.native_variants {
                if let Some(m) = index.unit_index.get_mut(&nv.func_id) {
                    m.remove(&nv.variant_hash);
                    if m.is_empty() {
                        index.unit_index.remove(&nv.func_id);
                    }
                }
            }
            index
                .lru_order
                .retain(|(ph, _, _)| ph != package_hash);
            index
                .dependencies
                .retain(|_, d| d.bytecode_hash != *package_hash);

            self.persist_index(&mut index)?;
        }
        Ok(())
    }

    /// Clear the entire cache.
    ///
    /// Like [`ArtifactCache::remove`], this retires rather than frees: every
    /// entry leaves the index now and its files are staged for
    /// [`ArtifactCache::reclaim_retired`].
    pub fn clear(&mut self) -> Result<(), CacheError> {
        let hashes: Vec<[u8; 32]> = {
            let index = self.index.lock().map_err(|_| CacheError::Io("lock poisoned".into()))?;
            index.entries.keys().copied().collect()
        };
        for h in hashes {
            self.remove(&h)?;
        }
        Ok(())
    }

    /// Get cache statistics.
    pub fn stats(&self) -> CacheStats {
        let index = self.index.lock().unwrap();
        let mut total_size = 0u64;
        for entry in index.entries.values() {
            let pkg_path = self.root.join("packages").join(hex::encode(entry.package_hash));
            if let Ok(meta) = fs::metadata(&pkg_path) {
                total_size += meta.len();
            }
            for nv in &entry.native_variants {
                if let Ok(meta) = fs::metadata(&nv.code_path) {
                    total_size += meta.len();
                }
                if let Ok(meta) = fs::metadata(&nv.metadata_path) {
                    total_size += meta.len();
                }
            }
        }
        CacheStats {
            entry_count: index.entries.len(),
            total_size_bytes: total_size,
        }
    }

    /// Get a specific native variant (per-unit) from the cache.
    /// Returns the cached variant if it exists and is valid.
    ///
    /// A hit requires the unit to be present, un-retired, recorded under the
    /// current world, and its code bytes on disk to still hash to the recorded
    /// `variant_hash` (a real tamper check, not an index lookup).
    pub fn get_unit(&self, func_id: u32, variant_hash: &[u8; 32]) -> Option<CachedVariant> {
        self.admit_unit(func_id, variant_hash).ok()
    }

    /// [`ArtifactCache::get_unit`] with the refusal reason preserved.
    ///
    /// The read is measured: an admitted unit is a hit, a refused one a miss,
    /// and both count as reads on the per-unit path.
    pub fn admit_unit(
        &self,
        func_id: u32,
        variant_hash: &[u8; 32],
    ) -> Result<CachedVariant, CacheError> {
        let started = Instant::now();
        let outcome = self.admit_unit_measured(func_id, variant_hash);
        self.record_read(
            CacheOp::GetUnitHit,
            CacheOp::GetUnitMiss,
            started.elapsed(),
            outcome.is_ok(),
        );
        outcome
    }

    /// [`ArtifactCache::admit_unit`] with no instrumentation.
    fn admit_unit_measured(
        &self,
        func_id: u32,
        variant_hash: &[u8; 32],
    ) -> Result<CachedVariant, CacheError> {
        let mut index = self
            .index
            .lock()
            .map_err(|_| CacheError::Io("lock poisoned".into()))?;
        let variant = self.validate_unit(&index, func_id, variant_hash)?;

        // Update LRU and access stats
        let package_hash = index
            .unit_index
            .get(&func_id)
            .and_then(|m| m.get(variant_hash))
            .copied()
            .ok_or(CacheError::NotFound)?;
        let now = SystemTime::now();
        if let Some(entry) = index.entries.get_mut(&package_hash) {
            entry.last_accessed = now;
            entry.access_count += 1;
            if let Some(v) = entry
                .native_variants
                .iter_mut()
                .find(|v| v.variant_hash == *variant_hash)
            {
                v.last_accessed = now;
                v.access_count += 1;
            }
        }
        Self::update_lru(&mut index, package_hash, func_id, *variant_hash);

        // Persist index updates
        let _ = self.persist_index(&index);

        Ok(variant)
    }

    /// Look a unit up without recording an access.
    ///
    /// A load-time reuse plan asks "would this unit be served?" for every
    /// function in a package before installing anything, and a plan that
    /// changes the cache's LRU order as a side effect would make the second
    /// plan over the same package answer differently. Every check
    /// [`ArtifactCache::admit_unit`] makes is made here too — presence,
    /// retirement, world match, reclamation epoch, and the content hash
    /// re-derived from the bytes on disk — so a read-only probe is exactly as
    /// strict as a serving one.
    pub fn find_unit(
        &self,
        func_id: u32,
        variant_hash: &[u8; 32],
    ) -> Result<CachedVariant, CacheError> {
        let index = self
            .index
            .lock()
            .map_err(|_| CacheError::Io("lock poisoned".into()))?;
        self.validate_unit(&index, func_id, variant_hash)
    }

    /// Every admission check for one cached unit, against a locked index.
    ///
    /// Split out of [`ArtifactCache::admit_unit`] so the serving path and the
    /// read-only probe cannot drift apart: a unit that would be refused on a
    /// hit must be refused on a probe too, or a reuse plan would install code
    /// the cache would not have handed out.
    fn validate_unit(
        &self,
        index: &CacheIndex,
        func_id: u32,
        variant_hash: &[u8; 32],
    ) -> Result<CachedVariant, CacheError> {
        // Look up in unit index
        let package_hash = index
            .unit_index
            .get(&func_id)
            .and_then(|m| m.get(variant_hash))
            .copied()
            .ok_or(CacheError::NotFound)?;

        // Get the cache entry
        let entry = index
            .entries
            .get(&package_hash)
            .ok_or(CacheError::NotFound)?;
        if entry.retired {
            return Err(CacheError::NotFound);
        }

        // Find the specific variant
        let variant = entry
            .native_variants
            .iter()
            .find(|v| v.variant_hash == *variant_hash)
            .ok_or(CacheError::NotFound)?;
        if variant.retired {
            return Err(CacheError::NotFound);
        }
        let variant = variant.clone();

        // World match: the unit's recorded world hash must be the world this
        // process would compile it in.
        let expected = self
            .world
            .for_unit(variant.bytecode_hash, &variant.summary_hashes)
            .hash();
        if variant.world_hash != expected {
            return Err(CacheError::World(world::WorldMismatch::WorldHash {
                expected,
                got: variant.world_hash,
            }));
        }
        // A unit recorded before a reclamation is stale.
        let epoch = self.epoch;
        if variant.reclamation_epoch < epoch {
            return Err(CacheError::World(world::WorldMismatch::StaleEpoch {
                entry_epoch: variant.reclamation_epoch,
                current_epoch: epoch,
            }));
        }

        // Content authentication: re-hash the bytes actually on disk.
        let code = fs::read(&variant.code_path).map_err(|_| CacheError::NotFound)?;
        let actual: [u8; 32] = blake3::hash(&code).into();
        if actual != *variant_hash {
            return Err(CacheError::Auth(auth::AuthError::ContentHashMismatch {
                reason: format!(
                    "cached code for func_id {func_id} does not hash to its variant hash"
                ),
            }));
        }

        // Summaries admission (C3/P9): the owning package's summaries section
        // is checked here too, so a unit is served only when the summaries it
        // was built against still admit into this world. Only the section's
        // trailer is read, never the whole package.
        let pkg_path = self.root.join("packages").join(hex::encode(package_hash));
        if let Some(section) = Self::package_summaries_on_disk(&pkg_path)? {
            section
                .admit(&self.world.loading_world())
                .map_err(CacheError::Summaries)?;
        }

        Ok(variant)
    }

    /// Plan a package load: which functions reuse a cached unit, which are
    /// recompiled, and which have no native variant this host can run.
    ///
    /// This is the per-unit half of BASELINE M4. A package is not one
    /// artifact: each function's native unit is admitted on its own world, so
    /// a load reuses the units that still match and recompiles — or declines
    /// to bytecode — the rest. There is no cross-world leakage: a unit is
    /// served only when its recorded world matches this process exactly and
    /// its own claim (ABI, architecture, backend, CPU features) is one this
    /// host can execute, so a unit built for another machine — or by another
    /// backend — is not found rather than found-and-refused.
    ///
    /// The plan is read-only: it probes the cache without recording an
    /// access, so planning twice over the same package gives the same answer.
    pub fn plan_unit_reuse(
        &self,
        package: &Package,
        host: &crate::artifact::selection::HostCapabilities,
    ) -> UnitReusePlan {
        use crate::artifact::selection::classify_variants;

        let classification = classify_variants(&package.native_variants, host);

        // Every function the package carries a native variant for, whether or
        // not one is usable here.
        let mut with_variants: Vec<u32> = package
            .native_variants
            .iter()
            .map(|v| v.func_id)
            .collect::<std::collections::BTreeSet<u32>>()
            .into_iter()
            .collect();

        let mut reuse: Vec<ReuseUnit> = Vec::new();
        let mut recompile: Vec<u32> = Vec::new();
        for func_id in &with_variants {
            let Some(packaged) = classification.variant_for(*func_id) else {
                continue;
            };
            match self.find_unit_for_host(*func_id, host) {
                Ok(cached) => reuse.push(ReuseUnit {
                    func_id: *func_id,
                    cached,
                    packaged: Some(packaged.clone()),
                }),
                Err(_) => recompile.push(*func_id),
            }
        }

        let decline: Vec<(u32, crate::artifact::selection::VariantRejection)> =
            classification.refused.clone();
        let declined_ids: std::collections::BTreeSet<u32> =
            decline.iter().map(|(id, _)| *id).collect();

        // Functions with no native variant at all: bytecode is their only
        // path, which is a correct path, not a failure.
        let mut vm_only: Vec<u32> = package
            .bytecode
            .functions
            .iter()
            .map(|f| f.func_id)
            .filter(|id| !with_variants.contains(id))
            .collect();
        vm_only.sort_unstable();
        vm_only.dedup();

        with_variants.retain(|id| !declined_ids.contains(id));
        let considered = with_variants.len();

        UnitReusePlan {
            reuse,
            recompile,
            decline,
            vm_only,
            considered,
        }
    }

    /// A poisoned cache lock is a refusal, not a panic: the caller runs
    /// JX-VM bytecode instead of native code.
    fn refusal(err: CacheError) -> crate::artifact::selection::VariantRejection {
        crate::artifact::selection::VariantRejection::CacheRefused {
            func_id: 0,
            detail: err.to_string(),
        }
    }

    /// The cached unit this host would use for `func_id`, with the access
    /// recorded (LRU order, access counts, persisted index).
    ///
    /// A unit is served only when every admission check passes — presence,
    /// retirement, the complete world match, the reclamation epoch, and the
    /// content hash re-derived from the bytes on disk — *and* the record's
    /// own claim (ABI, architecture, backend, CPU features) is one this host
    /// can execute. Among several usable units the most specialized wins, so
    /// an AVX2 build is preferred over a baseline build of the same function
    /// on an AVX2 host.
    ///
    /// The error names the most fundamental reason nothing is admissible, so
    /// a caller can report it and run JX-VM bytecode instead.
    ///
    /// The read is measured on the per-unit path: a served unit is a hit, a
    /// refusal a miss, and both count as reads.
    pub fn admit_unit_for_host(
        &mut self,
        func_id: u32,
        host: &crate::artifact::selection::HostCapabilities,
    ) -> Result<CachedVariant, crate::artifact::selection::VariantRejection> {
        let started = Instant::now();
        let outcome = self.admit_unit_for_host_measured(func_id, host);
        self.record_read(
            CacheOp::GetUnitHit,
            CacheOp::GetUnitMiss,
            started.elapsed(),
            outcome.is_ok(),
        );
        outcome
    }

    /// [`ArtifactCache::admit_unit_for_host`] with no instrumentation.
    fn admit_unit_for_host_measured(
        &mut self,
        func_id: u32,
        host: &crate::artifact::selection::HostCapabilities,
    ) -> Result<CachedVariant, crate::artifact::selection::VariantRejection> {
        let mut index = self
            .index
            .lock()
            .map_err(|_| CacheError::Io("lock poisoned".into()))
            .map_err(Self::refusal)?;
        let (variant, package_hash) = self.select_unit_for_host(&index, func_id, host)?;

        // Record the access, exactly as `admit_unit` does.
        let now = SystemTime::now();
        if let Some(entry) = index.entries.get_mut(&package_hash) {
            entry.last_accessed = now;
            entry.access_count += 1;
            if let Some(v) = entry
                .native_variants
                .iter_mut()
                .find(|v| v.variant_hash == variant.variant_hash)
            {
                v.last_accessed = now;
                v.access_count += 1;
            }
        }
        Self::update_lru(&mut index, package_hash, func_id, variant.variant_hash);
        let _ = self.persist_index(&index);

        Ok(variant)
    }

    /// [`ArtifactCache::admit_unit_for_host`] without recording an access:
    /// the read-only probe a load-time plan asks for every function before
    /// anything is installed.
    pub fn find_unit_for_host(
        &self,
        func_id: u32,
        host: &crate::artifact::selection::HostCapabilities,
    ) -> Result<CachedVariant, crate::artifact::selection::VariantRejection> {
        let index = self
            .index
            .lock()
            .map_err(|_| CacheError::Io("lock poisoned".into()))
            .map_err(Self::refusal)?;
        self.select_unit_for_host(&index, func_id, host)
            .map(|(variant, _)| variant)
    }

    /// Choose among every unit recorded for `func_id` the one this host can
    /// run, against an already-locked index.
    ///
    /// Candidates are visited in sorted-hash order and the winner is chosen
    /// by (most CPU features required, then lowest hash), so the answer is a
    /// function of the cache's contents and never of a hash-map iteration
    /// order. A unit the cache itself refuses — a world mismatch, a stale
    /// epoch, bytes that do not hash to their key — is skipped, and its
    /// reason is remembered for the diagnostic if nothing else qualifies.
    fn select_unit_for_host(
        &self,
        index: &CacheIndex,
        func_id: u32,
        host: &crate::artifact::selection::HostCapabilities,
    ) -> Result<(CachedVariant, [u8; 32]), crate::artifact::selection::VariantRejection> {
        use crate::artifact::selection::{check_claim, claim_specificity, VariantRejection};

        let Some(by_hash) = index.unit_index.get(&func_id) else {
            return Err(VariantRejection::NoVariants);
        };
        let mut hashes: Vec<[u8; 32]> = by_hash.keys().copied().collect();
        hashes.sort();

        let mut best: Option<(CachedVariant, [u8; 32], usize)> = None;
        let mut worst: Option<VariantRejection> = None;
        for variant_hash in hashes {
            let variant = match self.validate_unit(index, func_id, &variant_hash) {
                Ok(v) => v,
                Err(e) => {
                    let rejection = VariantRejection::CacheRefused {
                        func_id,
                        detail: e.to_string(),
                    };
                    let take = match &worst {
                        None => true,
                        Some(cur) => rejection.priority() < cur.priority(),
                    };
                    if take {
                        worst = Some(rejection);
                    }
                    continue;
                }
            };
            match check_claim(
                func_id,
                &variant.target_features,
                variant.abi_fingerprint,
                host,
            ) {
                Ok(()) => {
                    let specificity = claim_specificity(&variant.target_features.features);
                    let package_hash = by_hash[&variant_hash];
                    let take = match &best {
                        None => true,
                        Some((_, _, cur)) => specificity > *cur,
                    };
                    if take {
                        best = Some((variant, package_hash, specificity));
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
            Some((variant, package_hash, _)) => Ok((variant, package_hash)),
            None => Err(worst.unwrap_or(VariantRejection::NoVariants)),
        }
    }

    /// Put a specific native variant into the cache (per-unit).
    /// This allows caching individual function variants without a full package.
    ///
    /// Measured like the whole-program put: a write that happened is timed,
    /// and a write the unit budget refused is counted as a refusal naming the
    /// resource that refused it.
    pub fn put_unit(&mut self, func_id: u32, variant: CachedVariant) -> Result<(), CacheError> {
        let started = Instant::now();
        match self.put_unit_measured(func_id, variant) {
            Ok(()) => {
                self.record_op(CacheOp::PutUnit, started.elapsed());
                Ok(())
            }
            Err(e) => {
                if let CacheError::BudgetExceeded { resource, .. } = &e {
                    self.record_refusal(*resource);
                }
                Err(e)
            }
        }
    }

    /// [`ArtifactCache::put_unit`] with no instrumentation.
    fn put_unit_measured(&mut self, func_id: u32, variant: CachedVariant) -> Result<(), CacheError> {
        let variant_hash = variant.variant_hash;
        // Read code from file to compute package hash
        let code_bytes = fs::read(&variant.code_path).map_err(|e| CacheError::Io(e.to_string()))?;
        let package_hash = blake3::hash(&code_bytes).into(); // Use code hash as package hash for single units
        // The code on disk must be the code the caller says it is.
        let actual: [u8; 32] = blake3::hash(&code_bytes).into();
        if actual != variant_hash {
            return Err(CacheError::Auth(auth::AuthError::ContentHashMismatch {
                reason: format!(
                    "code at {} does not hash to variant hash {}",
                    variant.code_path.display(),
                    hex::encode(variant_hash)
                ),
            }));
        }

        let mut unit_world = self
            .world
            .for_unit(variant.bytecode_hash, &variant.summary_hashes);
        unit_world.reclamation_epoch = self.epoch;
        unit_world.canonicalize();

        let mut index = self.index.lock().map_err(|_| CacheError::Io("lock poisoned".into()))?;

        // Check if already exists
        if let Some(entry) = index.entries.get(&package_hash) {
            if entry.native_variants.iter().any(|v| v.variant_hash == variant_hash) {
                return Err(CacheError::AlreadyExists);
            }
        }

        // Ensure we have space (trigger LRU eviction if needed)
        let variant_size = variant.code_size as u64 + variant.metadata_size as u64;
        self.ensure_space(&mut index, variant_size)?;
        // The unit-count half of the budget, on the per-unit path too: a cache
        // with room in bytes is not unbounded in units.
        self.ensure_unit_capacity(&mut index, 1)?;

        // Get or create cache entry
        let entry = index.entries.entry(package_hash).or_insert_with(|| CacheEntry {
            package_hash,
            native_variants: Vec::new(),
            installed_at: SystemTime::now(),
            last_accessed: SystemTime::now(),
            access_count: 0,
            world: unit_world.clone(),
            retired: false,
        });

        // Add variant to entry
        let mut variant = variant;
        variant.world_hash = unit_world.hash();
        variant.reclamation_epoch = self.epoch;
        variant.retired = false;
        entry.native_variants.push(variant.clone());
        entry.last_accessed = SystemTime::now();
        entry.access_count += 1;

        // Update unit index
        index.unit_index
            .entry(func_id)
            .or_default()
            .insert(variant_hash, package_hash);

        // Update LRU
        Self::update_lru(&mut index, package_hash, func_id, variant_hash);

        // Update size tracking
        index.current_size_bytes += variant_size;

        // Persist
        self.persist_index(&mut index)?;

        Ok(())
    }

    /// Invalidate cache entries based on dependency hashes.
    ///
    /// **Invalidation is not reclamation** (FINAL.md §11). This marks the
    /// affected entries retired — out of service immediately, refused by every
    /// subsequent get — and stages their files in
    /// [`CacheIndex::pending_reclamation`]. Nothing is freed here: a frame
    /// that is still executing in a retired variant needs its pages. Call
    /// [`ArtifactCache::reclaim_retired`] to actually free them.
    ///
    /// Returns the number of variants invalidated.
    pub fn invalidate_by_dependency(&mut self, changed_func_ids: &[u32], new_world_hash: &[u8; 32]) -> Result<usize, CacheError> {
        let mut index = self.index.lock().map_err(|_| CacheError::Io("lock poisoned".into()))?;
        let mut removed_count = 0;

        // Find all functions that depend on changed functions
        let mut to_invalidate = Vec::new();
        for (func_id, dep_info) in &index.dependencies {
            for &changed_id in changed_func_ids {
                if dep_info.depends_on.contains(&changed_id) {
                    // Check if world hash actually changed
                    if dep_info.world_hash != *new_world_hash {
                        to_invalidate.push(*func_id);
                    }
                    break;
                }
            }
        }

        // Also invalidate the changed functions themselves
        to_invalidate.extend(changed_func_ids.iter().copied());
        to_invalidate.sort_unstable();
        to_invalidate.dedup();

        let epoch = self.epoch;

        // Retire invalidated variants (out of service now, freed later).
        for func_id in to_invalidate {
            if let Some(variant_map) = index.unit_index.remove(&func_id) {
                for (variant_hash, package_hash) in variant_map {
                    // Stage the files for later reclamation.
                    let staged = {
                        if let Some(entry) = index.entries.get_mut(&package_hash) {
                            entry.retired = true;
                            let mut staged = Vec::new();
                            for v in entry.native_variants.iter_mut() {
                                if v.variant_hash == variant_hash && !v.retired {
                                    v.retired = true;
                                    staged.push(PendingReclamation {
                                        package_hash,
                                        func_id,
                                        variant_hash,
                                        code_path: v.code_path.clone(),
                                        metadata_path: v.metadata_path.clone(),
                                        package_path: None,
                                        size_bytes: (v.code_size + v.metadata_size) as u64,
                                        retired_at_epoch: epoch,
                                    });
                                }
                            }
                            staged
                        } else {
                            Vec::new()
                        }
                    };
                    for p in staged {
                        self.stage_reclamation(&mut index, p);
                        removed_count += 1;
                    }

                    // Drop from LRU so it is never evicted-as-live again.
                    index.lru_order.retain(|(ph, fid, vh)| !(*ph == package_hash && *fid == func_id && *vh == variant_hash));
                }
            }

            // Remove dependency info
            index.dependencies.remove(&func_id);
        }

        self.persist_index(&mut index)?;
        Ok(removed_count)
    }

    /// Retire one unit without touching its files. The variant stops being
    /// served immediately; reclamation happens later.
    pub fn retire_unit(&mut self, func_id: u32, variant_hash: &[u8; 32]) -> Result<bool, CacheError> {
        let mut index = self.index.lock().map_err(|_| CacheError::Io("lock poisoned".into()))?;
        let package_hash = match index.unit_index.get(&func_id).and_then(|m| m.get(variant_hash)) {
            Some(h) => *h,
            None => return Ok(false),
        };
        let epoch = self.epoch;
        let mut retired = false;
        // Stage first (immutable borrow), then mutate, so the entry and the
        // pending list are never borrowed at the same time.
        let staged: Option<PendingReclamation> = {
            let entry = match index.entries.get(&package_hash) {
                Some(e) => e,
                None => return Ok(false),
            };
            let v = match entry
                .native_variants
                .iter()
                .find(|v| v.variant_hash == *variant_hash && !v.retired)
            {
                Some(v) => v,
                None => return Ok(false),
            };
            Some(PendingReclamation {
                package_hash,
                func_id,
                variant_hash: *variant_hash,
                code_path: v.code_path.clone(),
                metadata_path: v.metadata_path.clone(),
                package_path: None,
                size_bytes: (v.code_size + v.metadata_size) as u64,
                retired_at_epoch: epoch,
            })
        };
        if let Some(pending) = staged {
            if let Some(entry) = index.entries.get_mut(&package_hash) {
                for v in entry.native_variants.iter_mut() {
                    if v.variant_hash == *variant_hash {
                        v.retired = true;
                    }
                }
                entry.retired = entry.native_variants.iter().all(|v| v.retired);
            }
            self.stage_reclamation(&mut index, pending);
            retired = true;
        }
        index.unit_index.remove(&func_id);
        index.lru_order.retain(|(ph, fid, vh)| !(*ph == package_hash && *fid == func_id && *vh == *variant_hash));
        self.persist_index(&mut index)?;
        Ok(retired)
    }

    /// Free the files of retired entries.
    ///
    /// This is the reclamation half of invalidation. It is a separate,
    /// explicit step so a caller can establish that no frame is executing in
    /// the retired code before the pages go away. Returns the number of
    /// objects freed.
    ///
    /// What it freed is recorded: the object count and the byte count are the
    /// evidence that reclamation actually happened, as opposed to a staged
    /// list that was emptied on disk while the accounting said otherwise.
    pub fn reclaim_retired(&mut self) -> Result<usize, CacheError> {
        let mut index = self.index.lock().map_err(|_| CacheError::Io("lock poisoned".into()))?;
        let pending = std::mem::take(&mut index.pending_reclamation);
        let mut freed = 0usize;
        let mut freed_bytes = 0u64;
        let mut freed_packages: Vec<[u8; 32]> = Vec::new();

        for p in &pending {
            let _ = fs::remove_file(&p.code_path);
            let _ = fs::remove_file(&p.metadata_path);
            if let Some(pkg_path) = &p.package_path {
                let _ = fs::remove_file(pkg_path);
            }
            index.current_size_bytes = index.current_size_bytes.saturating_sub(p.size_bytes);
            // The record goes with the files. An index that still described a
            // reclaimed object would grow for ever and would describe things
            // that are no longer there — and the next process to open this
            // directory would read that description as fact.
            if let Some(entry) = index.entries.get_mut(&p.package_hash) {
                entry
                    .native_variants
                    .retain(|v| v.variant_hash != p.variant_hash);
                entry.retired = entry.native_variants.iter().all(|v| v.retired);
            }
            freed += 1;
            freed_bytes = freed_bytes.saturating_add(p.size_bytes);
            freed_packages.push(p.package_hash);
        }
        self.record_reclamation(freed as u64, freed_bytes);

        // Drop entries whose every variant has been reclaimed: an entry with
        // no variants left describes nothing, and the unit index has no route
        // to it any more.
        for package_hash in freed_packages {
            let empty = index
                .entries
                .get(&package_hash)
                .map(|e| e.native_variants.is_empty())
                .unwrap_or(false);
            if empty {
                index.entries.remove(&package_hash);
                index.unit_index.retain(|_, variants| {
                    variants.retain(|_, owner| *owner != package_hash);
                    !variants.is_empty()
                });
            }
        }

        self.persist_index(&mut index)?;
        Ok(freed)
    }

    /// How many retired objects are waiting to be freed.
    pub fn pending_reclamation_count(&self) -> usize {
        self.index
            .lock()
            .map(|i| i.pending_reclamation.len())
            .unwrap_or(0)
    }

    /// Whether `package_hash` has been invalidated and is awaiting reclamation.
    pub fn is_retired(&self, package_hash: &[u8; 32]) -> bool {
        self.index
            .lock()
            .ok()
            .and_then(|i| i.entries.get(package_hash).map(|e| e.retired))
            .unwrap_or(false)
    }

    /// Register dependency information for a function.
    pub fn register_dependency(&mut self, dep_info: DependencyInfo) -> Result<(), CacheError> {
        let mut index = self.index.lock().map_err(|_| CacheError::Io("lock poisoned".into()))?;
        index.dependencies.insert(dep_info.func_id, dep_info);
        self.persist_index(&mut index)?;
        Ok(())
    }

    /// Ensure cache has space for new entry, evicting LRU entries if needed.
    ///
    /// The byte half of the memory budget. When nothing is left to evict and
    /// the budget still cannot hold what was asked, the refusal names the
    /// budget and both numbers rather than reporting a generic corruption: a
    /// full cache is a budget fact, not a broken one.
    fn ensure_space(&self, index: &mut CacheIndex, needed_bytes: u64) -> Result<(), CacheError> {
        while index.current_size_bytes + needed_bytes > index.max_size_bytes {
            if !self.evict_lru(index)? {
                return Err(CacheError::BudgetExceeded {
                    resource: BudgetResource::Bytes,
                    limit: index.max_size_bytes,
                    requested: needed_bytes,
                });
            }
        }
        Ok(())
    }

    /// Ensure the cache has room for `needed_units` more live units, evicting
    /// LRU units if it does not.
    ///
    /// The unit-count half of the memory budget. It is checked separately
    /// from the byte budget because the two fail independently: a cache can be
    /// nearly empty in bytes and still hold more units than its index is meant
    /// to describe. A single put that needs more units than the whole budget
    /// is refused outright rather than evicting everything to discover that.
    fn ensure_unit_capacity(
        &self,
        index: &mut CacheIndex,
        needed_units: usize,
    ) -> Result<(), CacheError> {
        let limit = index.max_units;
        if needed_units > limit {
            return Err(CacheError::BudgetExceeded {
                resource: BudgetResource::Units,
                limit: limit as u64,
                requested: needed_units as u64,
            });
        }
        while live_unit_count(index) + needed_units > limit {
            if !self.evict_lru(index)? {
                return Err(CacheError::BudgetExceeded {
                    resource: BudgetResource::Units,
                    limit: limit as u64,
                    requested: needed_units as u64,
                });
            }
        }
        Ok(())
    }

    /// Evict the least recently used entry.
    /// Returns true if an entry was evicted, false if cache is empty.
    ///
    /// Eviction retires and stages; it never frees. The pages may still be
    /// executing in a live frame, so the actual unmap is
    /// [`ArtifactCache::reclaim_retired`]'s job, after the caller has
    /// established that no frame remains.
    ///
    /// Each eviction is counted, because "the budget made room" is a claim the
    /// P9 gate asks to see measured rather than inferred.
    fn evict_lru(&self, index: &mut CacheIndex) -> Result<bool, CacheError> {
        let epoch = self.epoch;
        if let Some((package_hash, func_id, variant_hash)) = index.lru_order.pop_front() {
            self.record_eviction();
            // Remove from unit index
            if let Some(variant_map) = index.unit_index.get_mut(&func_id) {
                variant_map.remove(&variant_hash);
                if variant_map.is_empty() {
                    index.unit_index.remove(&func_id);
                }
            }

            if let Some(entry) = index.entries.get_mut(&package_hash) {
                // Retire the evicted variant and stage its files.
                let mut staged = Vec::new();
                for nv in entry.native_variants.iter_mut() {
                    if nv.variant_hash == variant_hash && !nv.retired {
                        nv.retired = true;
                        staged.push(PendingReclamation {
                            package_hash,
                            func_id,
                            variant_hash,
                            code_path: nv.code_path.clone(),
                            metadata_path: nv.metadata_path.clone(),
                            package_path: None,
                            size_bytes: (nv.code_size + nv.metadata_size) as u64,
                            retired_at_epoch: epoch,
                        });
                        index.current_size_bytes = index
                            .current_size_bytes
                            .saturating_sub((nv.code_size + nv.metadata_size) as u64);
                    }
                }
                let all_retired = entry.native_variants.iter().all(|v| v.retired);
                entry.retired = all_retired;
                for p in staged {
                    self.stage_reclamation(index, p);
                }

                // The package file goes too, but only once every variant in it
                // is out of service.
                if all_retired {
                    let pkg_path = self.root.join("packages").join(hex::encode(package_hash));
                    let size = fs::metadata(&pkg_path).map(|m| m.len()).unwrap_or(0);
                    self.stage_reclamation(
                        index,
                        PendingReclamation {
                            package_hash,
                            func_id: u32::MAX,
                            variant_hash: [0; 32],
                            code_path: pkg_path.clone(),
                            metadata_path: pkg_path.clone(),
                            package_path: Some(pkg_path),
                            size_bytes: size,
                            retired_at_epoch: epoch,
                        },
                    );
                    index.current_size_bytes = index.current_size_bytes.saturating_sub(size);
                    index.entries.remove(&package_hash);
                }

                // Remove dependency info
                index.dependencies.remove(&func_id);

                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Update LRU order - move to back (most recent).
    fn update_lru(index: &mut CacheIndex, package_hash: [u8; 32], func_id: u32, variant_hash: [u8; 32]) {
        // Remove existing entry if present
        index.lru_order.retain(|(ph, fid, vh)| !(*ph == package_hash && *fid == func_id && *vh == variant_hash));
        // Add to back (most recent)
        index.lru_order.push_back((package_hash, func_id, variant_hash));
    }

    /// Get cache statistics with LRU info.
    pub fn stats_detailed(&self) -> DetailedCacheStats {
        let index = self.index.lock().unwrap();
        let mut total_size = 0u64;
        let mut variant_count = 0usize;
        
        for entry in index.entries.values() {
            let pkg_path = self.root.join("packages").join(hex::encode(entry.package_hash));
            if let Ok(meta) = fs::metadata(&pkg_path) {
                total_size += meta.len();
            }
            for nv in &entry.native_variants {
                variant_count += 1;
                if let Ok(meta) = fs::metadata(&nv.code_path) {
                    total_size += meta.len();
                }
                if let Ok(meta) = fs::metadata(&nv.metadata_path) {
                    total_size += meta.len();
                }
            }
        }
        
        DetailedCacheStats {
            entry_count: index.entries.len(),
            variant_count,
            total_size_bytes: total_size,
            max_size_bytes: index.max_size_bytes,
            lru_length: index.lru_order.len(),
            dependency_count: index.dependencies.len(),
        }
    }

    fn persist_index(&self, index: &CacheIndex) -> Result<(), CacheError> {
        let index_path = self.root.join("index.bin");
        let encoded = bincode::serialize(index).map_err(|e| CacheError::Corrupted(e.to_string()))?;
        fs::write(&index_path, &encoded)?;
        // The event record travels with the index: a process that wrote one
        // wrote the other, so a cache opened by the next one sees both.
        self.flush_metrics();
        Ok(())
    }

    /// Read the persisted event record into a fresh recorder.
    ///
    /// Fail-closed, exactly like the index: a missing file is an empty record
    /// (this cache has not recorded an event yet), and a file that does not
    /// verify — truncated, tampered, or written for a key this cache does not
    /// hold — is also an empty record. A cache never reports a number it
    /// cannot substantiate, and a broken record never stops the cache from
    /// serving artifacts: admission does not read it.
    fn load_metrics(root: &Path, key: Option<[u8; 32]>) -> CacheMetricsRecorder {
        let mut recorder = CacheMetricsRecorder::new();
        if let Ok(bytes) = fs::read(root.join(METRICS_FILE)) {
            if let Some(persisted) = metrics::decode_persisted(&bytes, key.as_ref()) {
                recorder.adopt(&persisted);
            }
        }
        recorder
    }

    /// Where the event record lives for this cache.
    fn metrics_path(&self) -> PathBuf {
        self.root.join(METRICS_FILE)
    }

    /// Mark that an event the record carries has been recorded.
    fn mark_metrics_dirty(&self) {
        self.metrics_dirty.store(true, Ordering::SeqCst);
    }

    /// Write the event record if anything has been recorded since the last
    /// write. Read paths never call this, so a warm read costs nothing.
    fn flush_metrics(&self) {
        if !self.metrics_dirty.swap(false, Ordering::SeqCst) {
            return;
        }
        let _ = self.persist_metrics();
    }

    /// Write the event record, atomically.
    ///
    /// The bytes go to a sibling temporary file and are renamed into place, so
    /// a process that reads the record concurrently never sees a half-written
    /// one: it sees either the previous record or this one. The temporary name
    /// carries this process's id, so two caches over one directory — this
    /// process's and another's — never write through the same scratch file.
    fn persist_metrics(&self) -> Result<(), CacheError> {
        let persisted = {
            let recorder = match self.metrics.lock() {
                Ok(m) => m,
                Err(poisoned) => poisoned.into_inner(),
            };
            recorder.persisted()
        };
        let Some(encoded) = metrics::encode_persisted(&persisted, self.auth.key().as_ref()) else {
            return Ok(());
        };
        let path = self.metrics_path();
        let temp = path.with_extension(format!("{}.tmp", std::process::id()));
        fs::write(&temp, &encoded)?;
        fs::rename(&temp, &path)?;
        Ok(())
    }
}

impl Drop for ArtifactCache {
    /// Flush the event record on the way out.
    ///
    /// A selection decision is recorded on a path that writes no index entry,
    /// so without this the decision a build made would die with the process
    /// that made it — which is precisely what the P9 cross-process gate asks
    /// not to happen. Best-effort: a cache whose directory has already gone
    /// away has nothing to tell the next process.
    fn drop(&mut self) {
        self.flush_metrics();
    }
}

/// Live (un-retired) native units recorded in `index`.
///
/// The unit-count budget counts what is *in service*, not what is staged for
/// reclamation: a retired unit is already out of service, and charging the
/// budget for it would keep a cache full of objects nothing can reach.
fn live_unit_count(index: &CacheIndex) -> usize {
    index
        .entries
        .values()
        .map(|e| e.native_variants.iter().filter(|v| !v.retired).count())
        .sum()
}

/// Version limits (BASELINE C3: versioning).
///
/// A cache entry is only admissible when every version it carries is one this
/// build understands. Anything newer is refused rather than guessed at: an
/// artifact we cannot interpret is not an artifact we can run.
fn check_version_limits(package: &Package) -> Result<(), CacheError> {
    const MAX_PACKAGE_VERSION: u32 = PACKAGE_VERSION;
    // The per-function blob is a bincode `BytecodeModule`, whose first field
    // is its version word.
    const MAX_BYTECODE_FORMAT_VERSION: u32 = crate::vm::bytecode::BYTECODE_VERSION;
    if package.header.version > MAX_PACKAGE_VERSION {
        return Err(CacheError::VersionLimit {
            component: "package",
            got: package.header.version,
            max: MAX_PACKAGE_VERSION,
        });
    }
    if package.header.version == 0 {
        return Err(CacheError::VersionLimit {
            component: "package",
            got: 0,
            max: MAX_PACKAGE_VERSION,
        });
    }
    for func in &package.bytecode.functions {
        // The per-function bytecode blob is a self-identifying container whose
        // leading version word must be one we support.
        if func.bytecode.len() >= 4 {
            let v = u32::from_le_bytes([
                func.bytecode[0],
                func.bytecode[1],
                func.bytecode[2],
                func.bytecode[3],
            ]);
            if v > MAX_BYTECODE_FORMAT_VERSION {
                return Err(CacheError::VersionLimit {
                    component: "bytecode",
                    got: v,
                    max: MAX_BYTECODE_FORMAT_VERSION,
                });
            }
        }
    }
    Ok(())
}

/// Detailed cache statistics.
#[derive(Debug, Clone)]
pub struct DetailedCacheStats {
    pub entry_count: usize,
    pub variant_count: usize,
    pub total_size_bytes: u64,
    pub max_size_bytes: u64,
    pub lru_length: usize,
    pub dependency_count: usize,
}

/// Cache statistics.
#[derive(Debug, Clone)]
pub struct CacheStats {
    pub entry_count: usize,
    pub total_size_bytes: u64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::artifact::format::{
        ConstantPool, DependencyGraph, FunctionBytecode, FunctionEffects, FunctionSummary,
        Manifest, ManifestEntry, ManifestEntryKind, NativeVariant, Package, PackageHeader,
        RelocKind, RelocTarget, Relocation, StackMap, TargetFeatures, TypeInfoSummary, UnwindInfo,
    };
    use crate::vm::bytecode::{Block, BytecodeFunction, BytecodeModule, Constant, Handler, Marker, MarkerKind, Pc};
    use crate::vm::opcodes::{BlockId, FuncIdx, Instr, Opcode, Reg};
    use std::fs;
    use tempfile::tempdir;

    fn make_test_package() -> Package {
        let current_target = format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS);
        let mut pkg = Package::new(current_target, [1; 32]);
        let mut func = BytecodeFunction {
            name: "test".to_string(),
            param_count: 0,
            register_count: 2,
            constants: vec![Constant::Int(42)],
            blocks: vec![Block {
                instrs: vec![
                    Instr::Const { dst: 0, k: 0 },
                    Instr::Ret { val: 0 },
                ],
            }],
            handlers: Vec::new(),
            markers: vec![
                Marker { pc: Pc::new(0, 0), kind: MarkerKind::Alloc },
                Marker { pc: Pc::new(0, 1), kind: MarkerKind::Safepoint },
            ],
            src_map: Vec::new(),
        };
        let module = BytecodeModule::new(vec![func.clone()], 0);
        let bytecode = module.encode();
        pkg.bytecode.functions.push(FunctionBytecode {
            func_id: 0,
            name: "test".to_string(),
            bytecode,
            handler_table: Vec::new(),
            stack_maps: vec![
                StackMap {
                    pc: Pc::new(0, 0),
                    live_gc_refs: Vec::new(),
                },
                StackMap {
                    pc: Pc::new(0, 1),
                    live_gc_refs: Vec::new(),
                },
            ],
        });
        pkg.bytecode.constants.entries.push(Constant::Int(42));
        pkg.metadata.summaries.push(FunctionSummary {
            func_id: 0,
            name: "test".to_string(),
            param_count: 0,
            register_count: 2,
            bytecode_hash: [2; 32],
            effects: FunctionEffects {
                may_allocate: false,
                may_call: false,
                may_throw: false,
                may_suspend: false,
                reads_globals: false,
                writes_globals: false,
            },
            call_targets: Vec::new(),
            type_info: TypeInfoSummary {
                param_types: Vec::new(),
                return_type: None,
                local_types: Vec::new(),
            },
        });
        pkg.metadata.dependency_graph = DependencyGraph {
            edges: Vec::new(),
            world_hash: [0; 32],
        };
        pkg.finalize();
        pkg
    }

    fn make_test_package_with_native() -> Package {
        let mut pkg = make_test_package();
        pkg.native_variants.push(NativeVariant {
            func_id: 0,
            bytecode_hash: [2; 32],
            summary_hashes: vec![[3; 32]],
            target_features: TargetFeatures {
                arch: "x86_64".to_string(),
                features: vec!["avx2".to_string()],
            },
            abi_fingerprint: [1; 32],
            code: vec![0x48, 0xC7, 0xC0, 0x2A, 0x00, 0x00, 0x00, 0xC3], // mov rax, 42; ret
            relocations: Vec::new(),
            stack_maps: Vec::new(),
            unwind_info: UnwindInfo {
                func_id: 0,
                frame_size: 0,
                spill_map: std::collections::HashMap::new(),
                gc_ref_offsets: Vec::new(),
                continuation_links: Vec::new(),
            },
        });
        pkg.finalize();
        pkg
    }

    #[test]
    fn test_cache_put_get() {
        let dir = tempdir().unwrap();
        let mut cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        let pkg = make_test_package_with_native();
        let hash = pkg.header.content_hash;

        cache.put(pkg.clone()).unwrap();

        let retrieved = cache.get(&hash).unwrap();
        assert_eq!(retrieved.header.content_hash, hash);
        assert_eq!(retrieved.bytecode.functions.len(), 1);
        assert_eq!(retrieved.native_variants.len(), 1);
    }

    #[test]
    fn test_cache_validate() {
        let dir = tempdir().unwrap();
        let mut cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        let pkg = make_test_package_with_native();
        let hash = pkg.header.content_hash;

        cache.put(pkg).unwrap();
        cache.validate(&hash).unwrap();
    }

    #[test]
    fn test_cache_rejects_invalid_package() {
        let dir = tempdir().unwrap();
        let mut cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        let mut pkg = make_test_package();
        pkg.header.content_hash = [99; 32]; // corrupt

        let err = cache.put(pkg).unwrap_err();
        assert!(matches!(err, CacheError::Validation(_)));
    }

    #[test]
    fn test_cache_persists_index() {
        let dir = tempdir().unwrap();
        let mut cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        let pkg = make_test_package();
        let hash = pkg.header.content_hash;

        cache.put(pkg).unwrap();
        drop(cache);

        // Reopen cache
        let cache2 = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        let retrieved = cache2.get(&hash).unwrap();
        assert_eq!(retrieved.header.content_hash, hash);
    }

    #[test]
    fn test_cache_remove() {
        let dir = tempdir().unwrap();
        let mut cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        let pkg = make_test_package();
        let hash = pkg.header.content_hash;

        cache.put(pkg).unwrap();
        assert!(cache.get(&hash).is_some());

        cache.remove(&hash).unwrap();
        assert!(cache.get(&hash).is_none());
    }

    #[test]
    fn test_cache_clear() {
        let dir = tempdir().unwrap();
        let mut cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        let pkg = make_test_package();
        let hash = pkg.header.content_hash;

        cache.put(pkg).unwrap();
        assert_eq!(cache.stats().entry_count, 1);

        cache.clear().unwrap();
        assert_eq!(cache.stats().entry_count, 0);
        assert!(cache.get(&hash).is_none());
    }

    #[test]
    fn test_cache_duplicate_rejected() {
        let dir = tempdir().unwrap();
        let mut cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        let pkg = make_test_package();

        cache.put(pkg.clone()).unwrap();
        let err = cache.put(pkg).unwrap_err();
        assert!(matches!(err, CacheError::AlreadyExists));
    }

    // -----------------------------------------------------------------------
    // P9: complete world-manifest admission
    // -----------------------------------------------------------------------

    #[test]
    fn a_hit_requires_the_complete_world_to_match() {
        let dir = tempdir().unwrap();
        let mut cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        let pkg = make_test_package();
        let hash = pkg.header.content_hash;
        cache.put(pkg).unwrap();

        // Same world: hit.
        assert!(cache.get(&hash).is_some());

        // A different guest source is a different world, even though the
        // cached bytes are untouched.
        cache.set_source_hash([0xAA; 32]);
        assert!(cache.get(&hash).is_none());
        assert!(matches!(
            cache.admit(&hash),
            Err(CacheError::World(world::WorldMismatch::SourceHash { .. }))
        ));
    }

    #[test]
    fn source_hash_and_cpu_features_alone_are_not_the_key() {
        // Same source, same CPU features, a different compiler version: the
        // cached bytes are still unsound to install.
        let dir = tempdir().unwrap();
        let mut cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        let pkg = make_test_package();
        let hash = pkg.header.content_hash;
        cache.put(pkg).unwrap();

        let mut moved = cache.current_world().clone();
        moved.compiler_version = "0.0.0-other".to_string();
        cache.set_world(moved);

        assert!(cache.get(&hash).is_none());
        assert!(matches!(
            cache.admit(&hash),
            Err(CacheError::World(world::WorldMismatch::CompilerVersion { .. }))
        ));
    }

    #[test]
    fn every_abi_version_bump_is_a_miss() {
        let dir = tempdir().unwrap();
        let mut cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        let pkg = make_test_package();
        let hash = pkg.header.content_hash;
        cache.put(pkg).unwrap();
        let pristine = cache.current_world().clone();

        for (bump, label) in [
            (
                (|w: &mut world::WorldManifest| w.abi_versions.runtime += 1) as fn(&mut world::WorldManifest),
                "runtime",
            ),
            (
                (|w: &mut world::WorldManifest| w.abi_versions.object += 1) as fn(&mut world::WorldManifest),
                "object",
            ),
            (
                (|w: &mut world::WorldManifest| w.abi_versions.gc_stackmap += 1)
                    as fn(&mut world::WorldManifest),
                "gc",
            ),
            (
                (|w: &mut world::WorldManifest| w.abi_versions.exception_continuation += 1)
                    as fn(&mut world::WorldManifest),
                "exc",
            ),
            (
                (|w: &mut world::WorldManifest| w.abi_versions.bytecode_format += 1)
                    as fn(&mut world::WorldManifest),
                "bc",
            ),
        ] {
            let mut moved = cache.current_world().clone();
            bump(&mut moved);
            cache.set_world(moved.clone());
            assert!(
                cache.get(&hash).is_none(),
                "a {} ABI bump must refuse the hit",
                label
            );
            // Restore the pristine world for the next iteration.
            cache.set_world(pristine.clone());
        }
    }

    #[test]
    fn a_callee_summary_change_is_a_miss_with_identical_source() {
        // The caller's source is unchanged, but a callee it depends on was
        // recompiled. The transitive dependency manifest is derived from the
        // callee summaries the package consumed, so it moves even though the
        // caller's own bytecode does not.
        let base = world::WorldManifest::current_zeroed();

        let caller = make_test_package();
        let deps_before = world::WorldManifest::transitive_dependencies_of(&caller);

        let mut moved_callee = make_test_package();
        moved_callee.metadata.summaries[0].bytecode_hash = [0x33; 32];
        moved_callee.finalize();
        let deps_after = world::WorldManifest::transitive_dependencies_of(&moved_callee);

        assert_ne!(
            deps_before, deps_after,
            "a moved callee summary must move the dependency manifest"
        );

        // And that manifest is part of the world key: two worlds identical in
        // every other respect but for their dependencies do not match.
        let mut before = base.clone();
        before.transitive_dependencies = deps_before;
        before.canonicalize();
        let mut after = base;
        after.transitive_dependencies = deps_after;
        after.canonicalize();
        assert!(matches!(
            before.compare(&after),
            Err(world::WorldMismatch::TransitiveDependencies { .. })
        ));
    }

    #[test]
    fn a_stale_reclamation_epoch_is_refused() {
        let dir = tempdir().unwrap();
        let mut cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        let pkg = make_test_package();
        let hash = pkg.header.content_hash;
        cache.put(pkg).unwrap();
        assert!(cache.get(&hash).is_some());

        // A real reclamation happened: everything recorded under the older
        // epoch is stale and must be rebuilt rather than reused.
        cache.note_reclamation();
        assert!(cache.get(&hash).is_none());
        assert!(matches!(
            cache.admit(&hash),
            Err(CacheError::World(world::WorldMismatch::StaleEpoch { .. }))
        ));
    }

    #[test]
    fn a_cache_opened_after_a_reclamation_refuses_the_old_index() {
        // Cross-process staleness: the index on disk was written under an
        // older epoch, so a freshly opened cache must not admit it.
        let dir = tempdir().unwrap();
        let hash = {
            let mut cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
            let pkg = make_test_package();
            let hash = pkg.header.content_hash;
            cache.put(pkg).unwrap();
            // A real reclamation: the new epoch is persisted with the index.
            cache.note_reclamation();
            hash
        };
        // A freshly opened cache inherits the newer epoch from the index.
        let cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        assert!(cache.get(&hash).is_none());
        assert!(matches!(
            cache.admit(&hash),
            Err(CacheError::World(world::WorldMismatch::StaleEpoch { .. }))
        ));
    }

    // -----------------------------------------------------------------------
    // P9: fail-closed authentication
    // -----------------------------------------------------------------------

    #[test]
    fn tampered_bytes_on_disk_are_refused() {
        let dir = tempdir().unwrap();
        let mut cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        let pkg = make_test_package();
        let hash = pkg.header.content_hash;
        cache.put(pkg).unwrap();
        assert!(cache.get(&hash).is_some());

        // Flip a byte in the stored package. The content hash no longer
        // re-derives, so the entry is refused.
        let pkg_path = dir.path().join("packages").join(hex::encode(hash));
        let mut bytes = fs::read(&pkg_path).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0xFF;
        fs::write(&pkg_path, &bytes).unwrap();

        assert!(cache.get(&hash).is_none());
        assert!(matches!(
            cache.admit(&hash),
            Err(CacheError::Auth(auth::AuthError::ContentHashMismatch { .. }))
                | Err(CacheError::Corrupted(_))
        ));
    }

    #[test]
    fn a_truncated_package_is_refused() {
        let dir = tempdir().unwrap();
        let mut cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        let pkg = make_test_package();
        let hash = pkg.header.content_hash;
        cache.put(pkg).unwrap();

        let pkg_path = dir.path().join("packages").join(hex::encode(hash));
        let bytes = fs::read(&pkg_path).unwrap();
        fs::write(&pkg_path, &bytes[..bytes.len() / 2]).unwrap();

        assert!(cache.get(&hash).is_none());
    }

    #[test]
    fn a_bad_mac_is_refused() {
        let dir = tempdir().unwrap();
        let key = [7u8; 32];
        let mut cache = ArtifactCache::with_auth(dir.path().to_path_buf(), auth::AuthPolicy::with_key(key)).unwrap();
        let mut pkg = make_test_package();
        pkg.sign(&key);
        let hash = pkg.header.content_hash;
        cache.put(pkg).unwrap();

        // Corrupt the MAC in the stored bytes.
        let pkg_path = dir.path().join("packages").join(hex::encode(hash));
        let mut bytes = fs::read(&pkg_path).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0xFF;
        fs::write(&pkg_path, &bytes).unwrap();

        assert!(cache.get(&hash).is_none());
        assert!(matches!(
            cache.admit(&hash),
            Err(CacheError::Auth(auth::AuthError::MacMismatch { .. }))
                | Err(CacheError::Auth(auth::AuthError::ContentHashMismatch { .. }))
                | Err(CacheError::Corrupted(_))
        ));
    }

    #[test]
    fn an_unsigned_package_never_enters_an_authenticated_cache() {
        let dir = tempdir().unwrap();
        let mut cache = ArtifactCache::with_auth(
            dir.path().to_path_buf(),
            auth::AuthPolicy::with_key([7u8; 32]),
        )
        .unwrap();
        let pkg = make_test_package(); // unsigned
        let err = cache.put(pkg).unwrap_err();
        assert!(matches!(err, CacheError::Auth(auth::AuthError::Unsigned)), "got {err:?}");
    }

    #[test]
    fn a_package_signed_with_an_unknown_key_is_refused() {
        let dir = tempdir().unwrap();
        let mut cache = ArtifactCache::with_auth(
            dir.path().to_path_buf(),
            auth::AuthPolicy::with_key([8u8; 32]),
        )
        .unwrap();
        let mut pkg = make_test_package();
        pkg.sign(&[7u8; 32]); // signed with a key we do not hold
        let err = cache.put(pkg).unwrap_err();
        assert!(
            matches!(err, CacheError::Auth(auth::AuthError::UnknownKey { .. })),
            "got {err:?}"
        );
    }

    #[test]
    fn a_signed_package_round_trips_through_an_authenticated_cache() {
        let dir = tempdir().unwrap();
        let key = [7u8; 32];
        let mut cache = ArtifactCache::with_auth(dir.path().to_path_buf(), auth::AuthPolicy::with_key(key)).unwrap();
        let mut pkg = make_test_package();
        pkg.sign(&key);
        let hash = pkg.header.content_hash;
        cache.put(pkg).unwrap();
        assert!(cache.get(&hash).is_some());
    }

    // -----------------------------------------------------------------------
    // P9: version limits and memory budgets
    // -----------------------------------------------------------------------

    #[test]
    fn a_future_package_version_is_refused() {
        let dir = tempdir().unwrap();
        let mut cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        let mut pkg = make_test_package();
        pkg.header.version = PACKAGE_VERSION + 1;
        pkg.finalize();
        let err = cache.put(pkg).unwrap_err();
        assert!(
            matches!(err, CacheError::VersionLimit { component: "package", .. }),
            "got {err:?}"
        );
    }

    #[test]
    fn a_future_bytecode_version_is_refused() {
        let dir = tempdir().unwrap();
        let mut cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        let mut pkg = make_test_package();
        // The function blob is a bincode `BytecodeModule`; its first field is
        // the version word.
        let v = (crate::vm::bytecode::BYTECODE_VERSION + 1).to_le_bytes();
        pkg.bytecode.functions[0].bytecode[..4].copy_from_slice(&v);
        pkg.finalize();
        let err = cache.put(pkg).unwrap_err();
        assert!(
            matches!(err, CacheError::VersionLimit { component: "bytecode", .. }),
            "got {err:?}"
        );
    }

    #[test]
    fn the_memory_budget_is_enforced_on_the_whole_program_path() {
        let dir = tempdir().unwrap();
        // A budget far too small for one package.
        let mut cache = ArtifactCache::with_max_size(dir.path().to_path_buf(), 8).unwrap();
        let pkg = make_test_package_with_native();
        let err = cache.put(pkg).unwrap_err();
        assert!(
            matches!(
                err,
                CacheError::BudgetExceeded {
                    resource: BudgetResource::Bytes,
                    ..
                }
            ),
            "a cache that cannot make room must refuse, naming the byte budget, got {err:?}"
        );
        // The refusal is a counter, not an inference from this assertion.
        let m = cache.metrics();
        assert_eq!(m.refused_bytes, 1);
        assert_eq!(m.put.count, 0, "a refused write is not a write");
    }

    // -----------------------------------------------------------------------
    // P9: invalidation is not reclamation
    // -----------------------------------------------------------------------

    fn make_cached_unit(dir: &Path, func_id: u32) -> CachedVariant {
        let code: Vec<u8> = vec![0x48, 0xC7, 0xC0, 0x2A, 0x00, 0x00, 0x00, 0xC3];
        let variant_hash: [u8; 32] = blake3::hash(&code).into();
        let code_path = dir.join("native").join(hex::encode(variant_hash));
        let metadata_path = dir.join("metadata").join(hex::encode(variant_hash));
        fs::write(&code_path, &code).unwrap();
        fs::write(&metadata_path, b"meta").unwrap();
        CachedVariant {
            func_id,
            variant_hash,
            code_path,
            metadata_path,
            bytecode_hash: [2; 32],
            summary_hashes: vec![[3; 32]],
            target_features: crate::artifact::format::TargetFeatures {
                arch: "x86_64".to_string(),
                features: vec!["avx2".to_string()],
            },
            abi_fingerprint: [1; 32],
            installed_at: SystemTime::now(),
            last_accessed: SystemTime::now(),
            access_count: 0,
            code_size: code.len(),
            metadata_size: 4,
            world_hash: [0; 32],
            reclamation_epoch: 0,
            retired: false,
        }
    }

    #[test]
    fn invalidation_retires_without_freeing_and_reclamation_frees() {
        let dir = tempdir().unwrap();
        let mut cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        let unit = make_cached_unit(dir.path(), 1);
        let variant_hash = unit.variant_hash;
        let code_path = unit.code_path.clone();
        cache.put_unit(1, unit).unwrap();

        cache
            .register_dependency(DependencyInfo {
                func_id: 2,
                depends_on: vec![1],
                world_hash: [0; 32],
                bytecode_hash: [2; 32],
            })
            .unwrap();

        // Invalidate: func 2 depends on func 1, whose world hash moved.
        let invalidated = cache
            .invalidate_by_dependency(&[1], &[0x99; 32])
            .unwrap();
        assert!(invalidated >= 1, "the dependent unit must be invalidated");

        // Out of service immediately...
        assert!(cache.get_unit(1, &variant_hash).is_none());
        assert!(cache.get_unit(2, &variant_hash).is_none());
        // ...but the bytes are still there: a live frame may need them.
        assert!(code_path.exists(), "invalidation must not free the pages");
        assert_eq!(cache.pending_reclamation_count(), 1);

        // Reclamation is the explicit second step.
        let freed = cache.reclaim_retired().unwrap();
        assert_eq!(freed, 1);
        assert!(!code_path.exists(), "reclamation must free the pages");
        assert_eq!(cache.pending_reclamation_count(), 0);
    }

    #[test]
    fn a_retired_unit_is_refused_even_though_its_file_survives() {
        let dir = tempdir().unwrap();
        let mut cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        let unit = make_cached_unit(dir.path(), 5);
        let variant_hash = unit.variant_hash;
        cache.put_unit(5, unit).unwrap();
        assert!(cache.get_unit(5, &variant_hash).is_some());

        assert!(cache.retire_unit(5, &variant_hash).unwrap());
        assert!(cache.get_unit(5, &variant_hash).is_none());
        assert_eq!(cache.pending_reclamation_count(), 1);
    }

    #[test]
    fn a_tampered_cached_unit_is_refused() {
        let dir = tempdir().unwrap();
        let mut cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        let unit = make_cached_unit(dir.path(), 9);
        let variant_hash = unit.variant_hash;
        cache.put_unit(9, unit).unwrap();
        assert!(cache.get_unit(9, &variant_hash).is_some());

        // Tamper with the cached code: it no longer hashes to the variant hash.
        fs::write(&dir.path().join("native").join(hex::encode(variant_hash)), b"evil").unwrap();
        assert!(cache.get_unit(9, &variant_hash).is_none());
        assert!(matches!(
            cache.admit_unit(9, &variant_hash),
            Err(CacheError::Auth(auth::AuthError::ContentHashMismatch { .. }))
        ));
    }

    #[test]
    fn a_unit_built_for_another_world_is_refused() {
        let dir = tempdir().unwrap();
        let mut cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        let unit = make_cached_unit(dir.path(), 3);
        let variant_hash = unit.variant_hash;
        cache.put_unit(3, unit).unwrap();

        // The world moves (a new compiler, say) without the bytes changing.
        let mut moved = cache.current_world().clone();
        moved.compiler_version = "9.9.9".to_string();
        cache.set_world(moved);

        assert!(cache.get_unit(3, &variant_hash).is_none());
        assert!(matches!(
            cache.admit_unit(3, &variant_hash),
            Err(CacheError::World(world::WorldMismatch::WorldHash { .. }))
        ));
    }

    #[test]
    fn an_unreadable_index_is_not_trusted() {
        let dir = tempdir().unwrap();
        // Write a well-formed package first so the index exists.
        let mut cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        let pkg = make_test_package();
        let hash = pkg.header.content_hash;
        cache.put(pkg).unwrap();
        drop(cache);

        // Corrupt the index: the cache must start empty rather than admit
        // entries it cannot interpret.
        fs::write(dir.path().join("index.bin"), b"not a bincode index").unwrap();
        let cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        assert!(cache.get(&hash).is_none());
        assert_eq!(cache.stats().entry_count, 0);
    }

    // -----------------------------------------------------------------------
    // M4: per-unit reuse planning
    // -----------------------------------------------------------------------

    /// A host that matches the test corpus's packaged variants: x86-64 with
    /// AVX2, the ABI the fixtures claim, the default backend.
    fn test_host() -> crate::artifact::selection::HostCapabilities {
        crate::artifact::selection::HostCapabilities {
            arch: "x86_64".to_string(),
            target_triple: format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS),
            cpu_features: vec![
                "avx2".to_string(),
                "fma".to_string(),
                "sse4.2".to_string(),
            ],
            abi_fingerprint: [1; 32],
            backend: "llvm".to_string(),
        }
    }

    /// A cached unit recorded as if `host` had built it: the same claim a
    /// packaged variant carries (ABI, architecture, backend, CPU features),
    /// filed under the content hash the cache authenticates against.
    ///
    /// `code` distinguishes two builds of the same function: the cache files
    /// a unit under the hash of its bytes, so identical bytes are the same
    /// unit, not two.
    fn cached_unit_for(
        dir: &Path,
        func_id: u32,
        host: &crate::artifact::selection::HostCapabilities,
        code: &[u8],
    ) -> CachedVariant {
        let variant_hash: [u8; 32] = blake3::hash(code).into();
        let code_path = dir.join("native").join(hex::encode(variant_hash));
        let metadata_path = dir.join("metadata").join(hex::encode(variant_hash));
        fs::create_dir_all(code_path.parent().unwrap()).unwrap();
        fs::create_dir_all(metadata_path.parent().unwrap()).unwrap();
        fs::write(&code_path, code).unwrap();
        fs::write(&metadata_path, b"meta").unwrap();
        CachedVariant {
            func_id,
            variant_hash,
            code_path,
            metadata_path,
            bytecode_hash: [2; 32],
            summary_hashes: vec![[3; 32]],
            target_features: crate::artifact::format::TargetFeatures {
                arch: host.arch.clone(),
                features: host
                    .cpu_features
                    .iter()
                    .cloned()
                    .chain(std::iter::once(format!(
                        "{}{}",
                        crate::artifact::selection::BACKEND_TAG_PREFIX,
                        host.backend
                    )))
                    .collect(),
            },
            abi_fingerprint: host.abi_fingerprint,
            installed_at: SystemTime::now(),
            last_accessed: SystemTime::now(),
            access_count: 0,
            code_size: code.len(),
            metadata_size: 4,
            world_hash: [0; 32],
            reclamation_epoch: 0,
            retired: false,
        }
    }

    /// The default fixture code: `mov rax, 42; ret`.
    fn unit_code() -> Vec<u8> {
        vec![0x48, 0xC7, 0xC0, 0x2A, 0x00, 0x00, 0x00, 0xC3]
    }

    #[test]
    fn a_reuse_plan_separates_reuse_recompile_decline_and_vm_only() {
        let dir = tempdir().unwrap();
        let mut cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        let host = test_host();

        // func 0 has a usable packaged variant AND a cached unit: reuse.
        let pkg = make_test_package_with_native();
        let unit = cached_unit_for(dir.path(), 0, &host, &unit_code());
        cache.put_unit(0, unit).unwrap();

        let plan = cache.plan_unit_reuse(&pkg, &host);
        assert_eq!(plan.reuse.len(), 1, "func 0 must reuse its cached unit");
        assert_eq!(plan.reuse[0].func_id, 0);
        assert!(plan.reuse[0].packaged.is_some(), "the packaged variant travels with the plan");
        assert!(plan.recompile.is_empty());
        assert!(plan.decline.is_empty());
        assert_eq!(plan.considered, 1);
        assert_eq!(plan.hit_rate(), 1.0);
        assert_eq!(plan.native_funcs(), 1);
    }

    #[test]
    fn a_usable_variant_without_a_cached_unit_is_recompiled() {
        let dir = tempdir().unwrap();
        let cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        let host = test_host();
        let pkg = make_test_package_with_native();

        // Nothing in the cache: the function is recompiled, not declined.
        let plan = cache.plan_unit_reuse(&pkg, &host);
        assert!(plan.reuse.is_empty());
        assert_eq!(plan.recompile, vec![0]);
        assert!(plan.decline.is_empty());
        assert_eq!(plan.hit_rate(), 0.0);
        assert_eq!(plan.native_funcs(), 1, "a recompiled function still runs natively");
    }

    #[test]
    fn a_variant_this_host_cannot_run_is_declined_not_installed() {
        let dir = tempdir().unwrap();
        let cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        let mut pkg = make_test_package_with_native();
        // The only variant for func 0 needs a feature this host lacks.
        pkg.native_variants[0].target_features.features = vec!["avx512f".to_string()];

        let plan = cache.plan_unit_reuse(&pkg, &test_host());
        assert!(plan.reuse.is_empty());
        assert!(plan.recompile.is_empty(), "an unrunnable variant is never recompiled into a hit");
        assert_eq!(plan.decline.len(), 1);
        let (func_id, refusal) = &plan.decline[0];
        assert_eq!(*func_id, 0);
        assert!(
            refusal.to_string().contains("avx512f"),
            "the refusal must name the missing feature: {refusal}"
        );
        assert_eq!(plan.native_funcs(), 0, "the function runs on JX-VM bytecode");
    }

    #[test]
    fn a_function_with_no_variant_at_all_is_vm_only() {
        let dir = tempdir().unwrap();
        let cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        let host = test_host();
        // A package whose bytecode has two functions but a variant for none.
        let mut pkg = make_test_package();
        pkg.bytecode.functions.push(pkg.bytecode.functions[0].clone());
        pkg.bytecode.functions[1].func_id = 1;
        pkg.finalize();

        let plan = cache.plan_unit_reuse(&pkg, &host);
        assert_eq!(plan.vm_only, vec![0, 1]);
        assert_eq!(plan.considered, 0);
        assert_eq!(plan.hit_rate(), 0.0, "nothing to reuse is not a failed reuse");
        assert!(plan.decline.is_empty(), "no variant is not a refusal");
    }

    #[test]
    fn a_unit_this_host_cannot_run_is_a_miss_not_a_hit() {
        let dir = tempdir().unwrap();
        let mut cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        let host = test_host();
        let pkg = make_test_package_with_native();

        // A unit built for a machine with a feature this host lacks: the
        // hazard case. Serving it would be a SIGILL, so it is not served.
        let mut fancy = host.clone();
        fancy.cpu_features = host.cpu_features.iter().cloned().chain(["avx512f".to_string()]).collect();
        let unit = cached_unit_for(dir.path(), 0, &fancy, &unit_code());
        cache.put_unit(0, unit).unwrap();

        let plan = cache.plan_unit_reuse(&pkg, &host);
        assert!(plan.reuse.is_empty(), "an unrunnable unit is a clean miss");
        assert_eq!(plan.recompile, vec![0]);

        // The fancy machine, planning the same package, reuses its own unit.
        let plan = cache.plan_unit_reuse(&pkg, &fancy);
        assert_eq!(plan.reuse.len(), 1);
    }

    #[test]
    fn a_baseline_unit_is_reused_on_a_faster_machine() {
        let dir = tempdir().unwrap();
        let mut cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        let host = test_host();
        let pkg = make_test_package_with_native();

        // A baseline build runs correctly on an AVX2 host, so reusing it is
        // sound and saves a compile. The plan says so rather than forcing a
        // recompile that would produce the same answer.
        let mut baseline = host.clone();
        baseline.cpu_features = vec![];
        let unit = cached_unit_for(dir.path(), 0, &baseline, &unit_code());
        cache.put_unit(0, unit).unwrap();

        let plan = cache.plan_unit_reuse(&pkg, &host);
        assert_eq!(plan.reuse.len(), 1, "a baseline unit is reusable everywhere");
        assert!(plan.recompile.is_empty());
    }

    #[test]
    fn the_most_specialized_usable_unit_is_the_one_reused() {
        let dir = tempdir().unwrap();
        let mut cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        let host = test_host();
        let pkg = make_test_package_with_native();

        // Both a baseline and an AVX2 build are recorded for the same
        // function. The AVX2 build is the one worth running here.
        let mut baseline = host.clone();
        baseline.cpu_features = vec![];
        cache
            .put_unit(0, cached_unit_for(dir.path(), 0, &baseline, &[0x48, 0xC7, 0xC0, 0x01, 0x00, 0x00, 0x00, 0xC3]))
            .unwrap();
        cache
            .put_unit(0, cached_unit_for(dir.path(), 0, &host, &[0x48, 0xC7, 0xC0, 0x02, 0x00, 0x00, 0x00, 0xC3]))
            .unwrap();

        let plan = cache.plan_unit_reuse(&pkg, &host);
        assert_eq!(plan.reuse.len(), 1);
        let reused = &plan.reuse[0].cached;
        assert!(
            reused.target_features.features.iter().any(|f| f == "avx2"),
            "the specialized build wins: {:?}",
            reused.target_features.features
        );
    }

    #[test]
    fn a_unit_recorded_by_another_backend_is_a_miss_not_a_hit() {
        let dir = tempdir().unwrap();
        let mut cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        let host = test_host();
        let pkg = make_test_package_with_native();

        // Filed under the Cranelift key; this process runs LLVM.
        let mut cl = host.clone();
        cl.backend = "cranelift".to_string();
        let unit = cached_unit_for(dir.path(), 0, &cl, &unit_code());
        cache.put_unit(0, unit).unwrap();

        let plan = cache.plan_unit_reuse(&pkg, &host);
        assert!(plan.reuse.is_empty(), "another backend's unit is a clean miss");
        assert_eq!(plan.recompile, vec![0]);
    }

    #[test]
    fn planning_is_read_only_and_repeatable() {
        let dir = tempdir().unwrap();
        let mut cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        let host = test_host();
        let pkg = make_test_package_with_native();
        let unit = cached_unit_for(dir.path(), 0, &host, &unit_code());
        let key = unit.variant_hash;
        cache.put_unit(0, unit).unwrap();

        let first = cache.plan_unit_reuse(&pkg, &host);
        let second = cache.plan_unit_reuse(&pkg, &host);
        assert_eq!(first.reuse.len(), second.reuse.len());
        assert_eq!(first.hit_rate(), second.hit_rate());
        // A plan must not consume the unit it plans to reuse: the serving
        // path still finds it afterwards.
        assert!(cache.get_unit(0, &key).is_some());
    }
}