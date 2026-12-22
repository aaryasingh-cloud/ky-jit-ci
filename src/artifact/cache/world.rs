// World Manifest — the complete cache-admission key (FINAL.md §11, BASELINE C3).
//
// A cache hit is valid **only** on a complete world-manifest match. Source hash
// plus CPU features is *not* enough: two builds that agree on those two can
// still disagree on the compiler that ran, the verifier version that admitted
// the unit, the bytecode/module identity, the transitive dependency manifest,
// every ABI version, the FP profile, or the host/intrinsic summaries the code
// was specialized against. Any one of those differences makes the cached
// native code unsound to install, so every one of them is part of the key.
//
// Determinism: every collection is sorted before it enters the canonical
// encoding, and the encoding is length-prefixed field by field, so the same
// world always hashes to the same 32 bytes in any process on any machine.
// No `HashMap` iteration order ever reaches the hash.

use blake3::Hasher;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::artifact::format::{Package, PACKAGE_VERSION};
use crate::ir::summary::world_match::LoadingWorld;

/// Identity of the compiler that produced the artifact.
pub const COMPILER_ID: &str = "jx-ir";
/// Version of the compiler that produced the artifact.
pub const COMPILER_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Version of the independent verifier whose verdict the artifact carries.
/// A verifier that learns a new rule must not accept artifacts produced under
/// the old one, so this is part of the world key.
pub const VERIFIER_VERSION: u32 = 1;

/// Runtime ABI version: the JXValue boundary representation, the heap object
/// header, the calling convention and the frame layout native code assumes.
pub const RUNTIME_ABI_VERSION: u32 = 1;

/// Object ABI version: the ordinary-object/shape layout native code loads from.
pub const OBJECT_ABI_VERSION: u32 = 1;

/// GC / stack-map ABI version: the safepoint record format and the derived
/// pointer rules the collector applies to native frames.
pub const GC_STACKMAP_ABI_VERSION: u32 = 1;

/// Exception / continuation ABI version: the unwind record format and the
/// native-to-generic continuation state map.
pub const EXCEPTION_CONTINUATION_ABI_VERSION: u32 = 1;

/// Bytecode format version carried by the package container.
pub const BYTECODE_FORMAT_VERSION: u32 = PACKAGE_VERSION;

/// The reclamation epoch this process starts at. The epoch is bumped by the
/// reclamation ledger when it actually unmaps a code region, so an entry
/// stored before a reclamation is *stale* and must not be reused.
///
/// The authoritative epoch lives in the cache index (see
/// [`crate::artifact::cache::CacheIndex::reclamation_epoch`]), which is
/// persisted so a cache opened later inherits it. This process-global
/// generation is the ledger's side of the handoff: the ledger unmaps code
/// without knowing which cache named it, and the cache's owner folds the
/// generation in with
/// [`crate::artifact::cache::ArtifactCache::note_reclamation_generation`].
pub const INITIAL_RECLAMATION_EPOCH: u64 = 1;

/// Process-global reclamation generation. Bumped only by real reclamation.
static RECLAMATION_EPOCH: AtomicU64 = AtomicU64::new(INITIAL_RECLAMATION_EPOCH);

/// The current reclamation generation.
pub fn current_reclamation_epoch() -> u64 {
    RECLAMATION_EPOCH.load(Ordering::SeqCst)
}

/// Advance the reclamation generation. Called by the reclamation ledger after
/// it unmaps a code region; a cache that folds this in refuses every entry
/// recorded under an older epoch.
pub fn advance_reclamation_epoch() -> u64 {
    RECLAMATION_EPOCH.fetch_add(1, Ordering::SeqCst) + 1
}

/// Floating-point profile the artifact was compiled under.
///
/// Strict is the default and the only profile that may be assumed silently
/// (FINAL.md invariant 9): no implicit reassociation, no unsafe integer
/// narrowing, no FMA contraction. `Relaxed` exists only as an explicit opt-in
/// and is part of the world key, so a relaxed artifact can never be served to
/// a strict world.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum FpProfile {
    /// Strict JS numeric semantics (default).
    Strict,
    /// Explicitly opted-in relaxed profile.
    Relaxed,
}

impl FpProfile {
    /// The profile this process runs under: strict, always.
    pub fn current() -> Self {
        FpProfile::Strict
    }

    fn tag(self) -> u8 {
        match self {
            FpProfile::Strict => b'S',
            FpProfile::Relaxed => b'R',
        }
    }

    /// This profile as the summary world-match profile.
    ///
    /// The cache key and the summary world-match are two vocabularies over the
    /// same fact ("strict by default, relaxed only when asked for"), so they
    /// are bridged explicitly rather than assumed to be the same type: a
    /// relaxed artifact can never be served to a strict world, in either
    /// vocabulary.
    pub fn to_summary_profile(self) -> crate::ir::summary::world_match::FpProfile {
        match self {
            FpProfile::Strict => crate::ir::summary::world_match::FpProfile::Strict,
            FpProfile::Relaxed => crate::ir::summary::world_match::FpProfile::Relaxed,
        }
    }
}

/// Every ABI version a native artifact depends on. A bump in any one of them
/// invalidates the artifact, so they travel together and are compared
/// field by field (never collapsed into one opaque number, so a mismatch
/// names the ABI that moved).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AbiVersions {
    pub runtime: u32,
    pub object: u32,
    pub gc_stackmap: u32,
    pub exception_continuation: u32,
    pub bytecode_format: u32,
}

impl AbiVersions {
    /// The ABI versions of this process.
    pub fn current() -> Self {
        AbiVersions {
            runtime: RUNTIME_ABI_VERSION,
            object: OBJECT_ABI_VERSION,
            gc_stackmap: GC_STACKMAP_ABI_VERSION,
            exception_continuation: EXCEPTION_CONTINUATION_ABI_VERSION,
            bytecode_format: BYTECODE_FORMAT_VERSION,
        }
    }
}

impl Default for AbiVersions {
    fn default() -> Self {
        AbiVersions::current()
    }
}

/// Identity of the host / intrinsic summaries the artifact was specialized
/// against (FINAL.md §2.3: registered runtime and host summaries are trusted
/// computing base and are versioned).
///
/// Both lists are sorted, so the identity is a set, not a sequence.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostSummaryIdentity {
    /// Intrinsic symbol names the artifact may call.
    pub intrinsic_ids: Vec<String>,
    /// blake3 of each intrinsic's canonical summary (symbol, arity, effects).
    pub summary_hashes: Vec<[u8; 32]>,
}

impl HostSummaryIdentity {
    /// An empty host world: no registered intrinsics.
    pub fn none() -> Self {
        HostSummaryIdentity::default()
    }

    /// Canonicalize in place: sort and deduplicate both lists.
    pub fn canonicalize(&mut self) {
        self.intrinsic_ids.sort();
        self.intrinsic_ids.dedup();
        self.summary_hashes.sort_unstable();
        self.summary_hashes.dedup();
    }

    /// The host world this process exposes: the native runtime-helper table is
    /// the trusted computing base a Metal unit may be specialized against, so
    /// its symbols *and* their effect summaries are part of the world key.
    pub fn current() -> Self {
        let mut ids: Vec<String> = crate::backend::metal_dispatch::RUNTIME_HELPER_TABLE
            .iter()
            .map(|row| row.symbol.to_string())
            .collect();
        let mut hashes: Vec<[u8; 32]> = crate::backend::metal_dispatch::RUNTIME_HELPER_TABLE
            .iter()
            .map(intrinsic_summary_hash)
            .collect();
        ids.sort();
        ids.dedup();
        hashes.sort_unstable();
        hashes.dedup();
        HostSummaryIdentity {
            intrinsic_ids: ids,
            summary_hashes: hashes,
        }
    }
}

/// blake3 of one intrinsic's canonical summary: symbol, fixed arity, variadic
/// flag and the upper-bound effects the caller must assume.
fn intrinsic_summary_hash(row: &crate::backend::metal_dispatch::RuntimeHelperEntry) -> [u8; 32] {
    let mut h = Hasher::new();
    h.update(b"intrinsic-summary-v1");
    h.update(row.symbol.as_bytes());
    h.update(&[0]);
    h.update(&(row.fixed_args as u64).to_le_bytes());
    h.update(&[u8::from(row.variadic)]);
    h.update(&[u8::from(row.effects.may_throw)]);
    h.update(&[u8::from(row.effects.may_reenter)]);
    h.update(&[u8::from(row.effects.may_allocate)]);
    *h.finalize().as_bytes()
}

/// The complete world a cached artifact was built for.
///
/// Every field is load-bearing: a difference in any one of them means the
/// cached bytes were produced by a different compilation world and must not
/// be installed. [`WorldManifest::compare`] reports *which* component moved so
/// a miss is diagnosable rather than silent.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldManifest {
    // --- Toolchain identity ---
    /// Which compiler produced the artifact.
    pub compiler_id: String,
    /// Which version of that compiler.
    pub compiler_version: String,
    /// Which version of the independent verifier admitted it.
    pub verifier_version: u32,

    // --- Program identity ---
    /// blake3 of the guest source.
    pub source_hash: [u8; 32],
    /// blake3 of the packaged bytecode section.
    pub bytecode_hash: [u8; 32],
    /// blake3 of the module records (imports/exports).
    pub module_hash: [u8; 32],
    /// Transitive dependency manifest: the sorted set of summary hashes the
    /// unit consumed. Not the same as the source hash — a callee's summary can
    /// change without the caller's source changing.
    pub transitive_dependencies: Vec<[u8; 32]>,
    /// Whole-program world hash (dependency graph identity).
    pub world_hash: [u8; 32],

    // --- Target identity ---
    /// LLVM-style target triple the object was emitted for.
    pub target_triple: String,
    /// Which code generator produced the artifact (`"llvm"` / `"cranelift"`).
    ///
    /// Part of the toolchain identity, not a property of the machine: an
    /// LLVM-built unit and a Cranelift-built unit are different artifacts
    /// even for the same program, target and ABI, so they must never share
    /// a cache entry. A unit recorded by one backend is a world mismatch
    /// for the other — a clean miss, never a wrong answer.
    pub backend: String,
    /// Required CPU features (sorted). The host must be a superset.
    pub cpu_features: Vec<String>,
    /// blake3 over the runtime layout facts native code depends on.
    pub abi_fingerprint: [u8; 32],

    // --- ABI versions ---
    pub abi_versions: AbiVersions,

    // --- Numeric + host policy ---
    /// FP profile the unit was compiled under.
    pub fp_profile: FpProfile,
    /// Host / intrinsic summary identities.
    pub host_summaries: HostSummaryIdentity,

    // --- Lifetime ---
    /// Reclamation epoch the entry was recorded under.
    pub reclamation_epoch: u64,
}

/// Which component of the world failed to match. Reported so a cache miss is
/// never silent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorldMismatch {
    CompilerId { expected: String, got: String },
    CompilerVersion { expected: String, got: String },
    VerifierVersion { expected: u32, got: u32 },
    SourceHash { expected: [u8; 32], got: [u8; 32] },
    BytecodeHash { expected: [u8; 32], got: [u8; 32] },
    ModuleHash { expected: [u8; 32], got: [u8; 32] },
    TransitiveDependencies { expected: Vec<[u8; 32]>, got: Vec<[u8; 32]> },
    WorldHash { expected: [u8; 32], got: [u8; 32] },
    TargetTriple { expected: String, got: String },
    Backend { expected: String, got: String },
    CpuFeatures { expected: Vec<String>, got: Vec<String> },
    AbiFingerprint { expected: [u8; 32], got: [u8; 32] },
    RuntimeAbiVersion { expected: u32, got: u32 },
    ObjectAbiVersion { expected: u32, got: u32 },
    GcStackmapAbiVersion { expected: u32, got: u32 },
    ExceptionContinuationAbiVersion { expected: u32, got: u32 },
    BytecodeFormatVersion { expected: u32, got: u32 },
    FpProfile { expected: FpProfile, got: FpProfile },
    HostSummaries { expected: HostSummaryIdentity, got: HostSummaryIdentity },
    /// The entry predates a reclamation: it is stale and must be recompiled.
    StaleEpoch { entry_epoch: u64, current_epoch: u64 },
}

impl std::fmt::Display for WorldMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WorldMismatch::CompilerId { expected, got } => {
                write!(f, "compiler id: expected {expected}, got {got}")
            }
            WorldMismatch::CompilerVersion { expected, got } => {
                write!(f, "compiler version: expected {expected}, got {got}")
            }
            WorldMismatch::VerifierVersion { expected, got } => {
                write!(f, "verifier version: expected {expected}, got {got}")
            }
            WorldMismatch::SourceHash { .. } => write!(f, "source hash"),
            WorldMismatch::BytecodeHash { .. } => write!(f, "bytecode hash"),
            WorldMismatch::ModuleHash { .. } => write!(f, "module hash"),
            WorldMismatch::TransitiveDependencies { .. } => {
                write!(f, "transitive dependency manifest")
            }
            WorldMismatch::WorldHash { .. } => write!(f, "whole-program world hash"),
            WorldMismatch::TargetTriple { expected, got } => {
                write!(f, "target triple: expected {expected}, got {got}")
            }
            WorldMismatch::Backend { expected, got } => {
                write!(f, "native backend: expected {expected}, got {got}")
            }
            WorldMismatch::CpuFeatures { expected, got } => {
                write!(f, "cpu features: expected {expected:?}, got {got:?}")
            }
            WorldMismatch::AbiFingerprint { .. } => write!(f, "ABI fingerprint"),
            WorldMismatch::RuntimeAbiVersion { expected, got } => {
                write!(f, "runtime ABI version: expected {expected}, got {got}")
            }
            WorldMismatch::ObjectAbiVersion { expected, got } => {
                write!(f, "object ABI version: expected {expected}, got {got}")
            }
            WorldMismatch::GcStackmapAbiVersion { expected, got } => {
                write!(f, "GC/stack-map ABI version: expected {expected}, got {got}")
            }
            WorldMismatch::ExceptionContinuationAbiVersion { expected, got } => {
                write!(
                    f,
                    "exception/continuation ABI version: expected {expected}, got {got}"
                )
            }
            WorldMismatch::BytecodeFormatVersion { expected, got } => {
                write!(f, "bytecode format version: expected {expected}, got {got}")
            }
            WorldMismatch::FpProfile { expected, got } => {
                write!(f, "FP profile: expected {expected:?}, got {got:?}")
            }
            WorldMismatch::HostSummaries { .. } => write!(f, "host/intrinsic summaries"),
            WorldMismatch::StaleEpoch {
                entry_epoch,
                current_epoch,
            } => write!(
                f,
                "stale reclamation epoch: entry {entry_epoch}, current {current_epoch}"
            ),
        }
    }
}

impl std::error::Error for WorldMismatch {}

/// The CPU features this host actually has, as a sorted set of feature names.
///
/// A cached variant is admissible only when its required set is a subset of
/// this one; the *host* set is what the world key records, so a machine with
/// more features never serves code to a machine with fewer.
pub fn host_cpu_features() -> Vec<String> {
    let mut feats: Vec<String> = Vec::new();
    #[cfg(target_arch = "x86_64")]
    {
        for (name, has) in [
            ("sse2", std::is_x86_feature_detected!("sse2")),
            ("sse4.2", std::is_x86_feature_detected!("sse4.2")),
            ("popcnt", std::is_x86_feature_detected!("popcnt")),
            ("avx", std::is_x86_feature_detected!("avx")),
            ("avx2", std::is_x86_feature_detected!("avx2")),
            ("fma", std::is_x86_feature_detected!("fma")),
            ("bmi1", std::is_x86_feature_detected!("bmi1")),
            ("bmi2", std::is_x86_feature_detected!("bmi2")),
            ("avx512f", std::is_x86_feature_detected!("avx512f")),
        ] {
            if has {
                feats.push(name.to_string());
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        feats.push("neon".to_string());
        if std::arch::is_aarch64_feature_detected!("sve") {
            feats.push("sve".to_string());
        }
    }
    feats.sort();
    feats.dedup();
    feats
}

/// The target triple this process builds for, in the same shape the emitter
/// records (`<arch>-<os>`).
pub fn current_target_triple() -> String {
    format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS)
}

impl WorldManifest {
    /// The process world with an unset program identity. The program half of
    /// the key is filled in per artifact (see [`WorldManifest::for_package`]
    /// and [`WorldManifest::for_unit`]); the toolchain/target/ABI half is
    /// always taken from this process.
    pub fn current_zeroed() -> Self {
        WorldManifest::current([0; 32], [0; 32], [0; 32], Vec::new(), [0; 32])
    }

    /// The world for `program`, with every toolchain/target/ABI field taken
    /// from this process. `program` supplies only the parts that come from the
    /// thing being compiled.
    pub fn current(
        source_hash: [u8; 32],
        bytecode_hash: [u8; 32],
        module_hash: [u8; 32],
        transitive_dependencies: Vec<[u8; 32]>,
        world_hash: [u8; 32],
    ) -> Self {
        WorldManifest {
            compiler_id: COMPILER_ID.to_string(),
            compiler_version: COMPILER_VERSION.to_string(),
            verifier_version: VERIFIER_VERSION,
            source_hash,
            bytecode_hash,
            module_hash,
            transitive_dependencies: sorted_hashes(transitive_dependencies),
            world_hash,
            target_triple: current_target_triple(),
            backend: crate::artifact::selection::DEFAULT_BACKEND.to_string(),
            cpu_features: host_cpu_features(),
            abi_fingerprint: [0; 32],
            abi_versions: AbiVersions::current(),
            fp_profile: FpProfile::current(),
            host_summaries: HostSummaryIdentity::current(),
            // The ambient epoch is the process generation; a cache overrides
            // it with its own persisted epoch when it admits anything.
            reclamation_epoch: current_reclamation_epoch(),
        }
    }

    /// Attach the runtime ABI fingerprint (the layout facts native code
    /// depends on) to this world.
    pub fn with_abi_fingerprint(mut self, abi_fingerprint: [u8; 32]) -> Self {
        self.abi_fingerprint = abi_fingerprint;
        self
    }

    /// blake3 of a package's module records — the module identity half of the
    /// program key. It is independent of the bytecode bytes: two packages with
    /// identical bytecode but different import/export graphs are different
    /// worlds.
    pub fn module_hash_of(package: &Package) -> [u8; 32] {
        let bytes = bincode::serialize(&package.bytecode.module_records)
            .unwrap_or_default();
        *Hasher::new().update(&bytes).finalize().as_bytes()
    }

    /// The transitive dependency manifest of a package: the sorted set of
    /// per-function summary hashes it consumed. A callee's summary can change
    /// without the caller's source changing, so this is tracked separately
    /// from `source_hash`.
    pub fn transitive_dependencies_of(package: &Package) -> Vec<[u8; 32]> {
        let mut hs: Vec<[u8; 32]> = package
            .metadata
            .summaries
            .iter()
            .map(|s| s.bytecode_hash)
            .collect();
        // Every callee named by the dependency graph, resolved through the
        // summaries so a callee whose summary moved is visible here.
        for edge in &package.metadata.dependency_graph.edges {
            if let Some(callee) = package
                .metadata
                .summaries
                .iter()
                .find(|s| s.func_id == edge.to)
            {
                hs.push(callee.bytecode_hash);
            }
        }
        sorted_hashes(hs)
    }

    /// The world `package` was (or would be) built for: the program identity
    /// comes from the package, everything else from this process.
    pub fn for_package(&self, package: &Package) -> WorldManifest {
        let mut w = self.clone();
        w.bytecode_hash = package.header.content_hash;
        w.module_hash = Self::module_hash_of(package);
        w.transitive_dependencies = Self::transitive_dependencies_of(package);
        w.world_hash = package.metadata.dependency_graph.world_hash;
        w.canonicalize();
        w
    }

    /// This world as the [`LoadingWorld`] a summary is admitted into.
    ///
    /// The cache key and the summary world-match use the same underlying facts
    /// — the runtime and GC/stack-map ABI versions, the FP profile, and the
    /// host/intrinsic summaries this process exposes — so a unit whose world
    /// key matches is measured against exactly the world it was built for.
    /// The host list is zipped symbol-to-hash: a lookup is a content
    /// comparison, never an identity comparison (F6).
    pub fn loading_world(&self) -> LoadingWorld {
        let mut host_summaries = std::collections::BTreeMap::new();
        for (symbol, hash) in self
            .host_summaries
            .intrinsic_ids
            .iter()
            .zip(self.host_summaries.summary_hashes.iter())
        {
            host_summaries.insert(symbol.clone(), *hash);
        }
        LoadingWorld {
            runtime_abi_version: self.abi_versions.runtime,
            gc_stackmap_abi_version: self.abi_versions.gc_stackmap,
            fp_profile: self.fp_profile.to_summary_profile(),
            host_summaries,
        }
    }

    /// The world one cached unit was (or would be) built for. A bare unit has
    /// no module records, so its module identity is the empty hash and its
    /// dependency manifest is its own summary set.
    pub fn for_unit(&self, bytecode_hash: [u8; 32], summary_hashes: &[[u8; 32]]) -> WorldManifest {
        let mut w = self.clone();
        w.bytecode_hash = bytecode_hash;
        w.module_hash = [0; 32];
        w.transitive_dependencies = sorted_hashes(summary_hashes.to_vec());
        w.world_hash = *Hasher::new()
            .update(&bytecode_hash)
            .update(&(summary_hashes.len() as u64).to_le_bytes())
            .finalize()
            .as_bytes();
        w.canonicalize();
        w
    }

    /// Canonicalize every collection in place. Called before hashing or
    /// comparing so two worlds that differ only in ordering are the same world.
    pub fn canonicalize(&mut self) {
        self.transitive_dependencies = sorted_hashes(std::mem::take(&mut self.transitive_dependencies));
        self.cpu_features.sort();
        self.cpu_features.dedup();
        self.host_summaries.canonicalize();
    }

    /// blake3 of the canonical encoding: the cache key.
    pub fn hash(&self) -> [u8; 32] {
        *Hasher::new().update(&self.canonical_bytes()).finalize().as_bytes()
    }

    /// The canonical byte encoding. Length-prefixed field by field, so no two
    /// different worlds can produce the same bytes.
    pub fn canonical_bytes(&self) -> Vec<u8> {
        let mut w = WorldWriter::new();
        w.field(b"compiler-id", self.compiler_id.as_bytes());
        w.field(b"compiler-version", self.compiler_version.as_bytes());
        w.u64(b"verifier-version", self.verifier_version as u64);
        w.field(b"source-hash", &self.source_hash);
        w.field(b"bytecode-hash", &self.bytecode_hash);
        w.field(b"module-hash", &self.module_hash);
        w.hashes(b"transitive-deps", &self.transitive_dependencies);
        w.field(b"world-hash", &self.world_hash);
        w.field(b"target-triple", self.target_triple.as_bytes());
        w.field(b"backend", self.backend.as_bytes());
        w.strings(b"cpu-features", &self.cpu_features);
        w.field(b"abi-fingerprint", &self.abi_fingerprint);
        w.u64(b"runtime-abi", self.abi_versions.runtime as u64);
        w.u64(b"object-abi", self.abi_versions.object as u64);
        w.u64(b"gc-stackmap-abi", self.abi_versions.gc_stackmap as u64);
        w.u64(
            b"exception-continuation-abi",
            self.abi_versions.exception_continuation as u64,
        );
        w.u64(b"bytecode-format", self.abi_versions.bytecode_format as u64);
        w.u8(b"fp-profile", self.fp_profile.tag());
        w.strings(b"intrinsic-ids", &self.host_summaries.intrinsic_ids);
        w.hashes(b"host-summaries", &self.host_summaries.summary_hashes);
        w.u64(b"reclamation-epoch", self.reclamation_epoch);
        w.finish()
    }

    /// Compare this world (the one an entry was built for) against `current`
    /// (the world this process is). `Ok(())` means a complete match.
    ///
    /// The comparison is deliberately *not* a hash comparison: it names the
    /// component that moved, and it never collapses two different worlds into
    /// one verdict.
    pub fn compare(&self, current: &WorldManifest) -> Result<(), WorldMismatch> {
        if self.compiler_id != current.compiler_id {
            return Err(WorldMismatch::CompilerId {
                expected: current.compiler_id.clone(),
                got: self.compiler_id.clone(),
            });
        }
        if self.compiler_version != current.compiler_version {
            return Err(WorldMismatch::CompilerVersion {
                expected: current.compiler_version.clone(),
                got: self.compiler_version.clone(),
            });
        }
        if self.verifier_version != current.verifier_version {
            return Err(WorldMismatch::VerifierVersion {
                expected: current.verifier_version,
                got: self.verifier_version,
            });
        }
        if self.source_hash != current.source_hash {
            return Err(WorldMismatch::SourceHash {
                expected: current.source_hash,
                got: self.source_hash,
            });
        }
        if self.bytecode_hash != current.bytecode_hash {
            return Err(WorldMismatch::BytecodeHash {
                expected: current.bytecode_hash,
                got: self.bytecode_hash,
            });
        }
        if self.module_hash != current.module_hash {
            return Err(WorldMismatch::ModuleHash {
                expected: current.module_hash,
                got: self.module_hash,
            });
        }
        if self.transitive_dependencies != current.transitive_dependencies {
            return Err(WorldMismatch::TransitiveDependencies {
                expected: current.transitive_dependencies.clone(),
                got: self.transitive_dependencies.clone(),
            });
        }
        if self.world_hash != current.world_hash {
            return Err(WorldMismatch::WorldHash {
                expected: current.world_hash,
                got: self.world_hash,
            });
        }
        if self.target_triple != current.target_triple {
            return Err(WorldMismatch::TargetTriple {
                expected: current.target_triple.clone(),
                got: self.target_triple.clone(),
            });
        }
        if self.backend != current.backend {
            return Err(WorldMismatch::Backend {
                expected: current.backend.clone(),
                got: self.backend.clone(),
            });
        }
        if self.cpu_features != current.cpu_features {
            return Err(WorldMismatch::CpuFeatures {
                expected: current.cpu_features.clone(),
                got: self.cpu_features.clone(),
            });
        }
        if self.abi_fingerprint != current.abi_fingerprint {
            return Err(WorldMismatch::AbiFingerprint {
                expected: current.abi_fingerprint,
                got: self.abi_fingerprint,
            });
        }
        if self.abi_versions.runtime != current.abi_versions.runtime {
            return Err(WorldMismatch::RuntimeAbiVersion {
                expected: current.abi_versions.runtime,
                got: self.abi_versions.runtime,
            });
        }
        if self.abi_versions.object != current.abi_versions.object {
            return Err(WorldMismatch::ObjectAbiVersion {
                expected: current.abi_versions.object,
                got: self.abi_versions.object,
            });
        }
        if self.abi_versions.gc_stackmap != current.abi_versions.gc_stackmap {
            return Err(WorldMismatch::GcStackmapAbiVersion {
                expected: current.abi_versions.gc_stackmap,
                got: self.abi_versions.gc_stackmap,
            });
        }
        if self.abi_versions.exception_continuation
            != current.abi_versions.exception_continuation
        {
            return Err(WorldMismatch::ExceptionContinuationAbiVersion {
                expected: current.abi_versions.exception_continuation,
                got: self.abi_versions.exception_continuation,
            });
        }
        if self.abi_versions.bytecode_format != current.abi_versions.bytecode_format {
            return Err(WorldMismatch::BytecodeFormatVersion {
                expected: current.abi_versions.bytecode_format,
                got: self.abi_versions.bytecode_format,
            });
        }
        if self.fp_profile != current.fp_profile {
            return Err(WorldMismatch::FpProfile {
                expected: current.fp_profile,
                got: self.fp_profile,
            });
        }
        if self.host_summaries != current.host_summaries {
            return Err(WorldMismatch::HostSummaries {
                expected: current.host_summaries.clone(),
                got: self.host_summaries.clone(),
            });
        }
        // A stale entry is refused even when everything else matches: the
        // reclamation ledger has already unmapped code this entry may point at.
        if self.reclamation_epoch < current.reclamation_epoch {
            return Err(WorldMismatch::StaleEpoch {
                entry_epoch: self.reclamation_epoch,
                current_epoch: current.reclamation_epoch,
            });
        }
        Ok(())
    }

    /// Whether `self` (an entry's world) is fully compatible with `current`.
    pub fn matches(&self, current: &WorldManifest) -> bool {
        self.compare(current).is_ok()
    }
}

/// Sort and deduplicate a hash set.
fn sorted_hashes(mut hs: Vec<[u8; 32]>) -> Vec<[u8; 32]> {
    hs.sort_unstable();
    hs.dedup();
    hs
}

/// Length-prefixed canonical writer. Every field is
/// `tag_len | tag | payload_len | payload`, so no concatenation of two
/// different field sequences can collide.
struct WorldWriter {
    buf: Vec<u8>,
}

impl WorldWriter {
    fn new() -> Self {
        WorldWriter { buf: Vec::new() }
    }

    fn field(&mut self, tag: &[u8], payload: &[u8]) {
        self.buf.extend_from_slice(&(tag.len() as u64).to_le_bytes());
        self.buf.extend_from_slice(tag);
        self.buf
            .extend_from_slice(&(payload.len() as u64).to_le_bytes());
        self.buf.extend_from_slice(payload);
    }

    fn u64(&mut self, tag: &[u8], v: u64) {
        self.field(tag, &v.to_le_bytes());
    }

    fn u8(&mut self, tag: &[u8], v: u8) {
        self.field(tag, &[v]);
    }

    fn hashes(&mut self, tag: &[u8], hs: &[[u8; 32]]) {
        let mut payload = Vec::with_capacity(hs.len() * 32);
        for h in hs {
            payload.extend_from_slice(h);
        }
        self.field(tag, &payload);
    }

    fn strings(&mut self, tag: &[u8], ss: &[String]) {
        let mut payload = Vec::new();
        for s in ss {
            payload.extend_from_slice(&(s.len() as u64).to_le_bytes());
            payload.extend_from_slice(s.as_bytes());
        }
        self.field(tag, &payload);
    }

    fn finish(self) -> Vec<u8> {
        self.buf
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn world() -> WorldManifest {
        let mut w = WorldManifest::current([1; 32], [2; 32], [3; 32], vec![[9; 32]], [4; 32]);
        w.abi_fingerprint = [5; 32];
        w
    }

    #[test]
    fn identical_worlds_match_and_hash_identically() {
        let a = world();
        let b = world();
        assert!(a.matches(&b));
        assert_eq!(a.hash(), b.hash());
    }

    #[test]
    fn the_hash_is_stable_across_canonicalization() {
        let mut a = world();
        let mut b = world();
        b.transitive_dependencies.reverse();
        b.cpu_features.reverse();
        a.canonicalize();
        b.canonicalize();
        assert_eq!(a.hash(), b.hash());
    }

    #[test]
    fn source_hash_alone_is_not_enough() {
        // Same source, same CPU, different compiler version → still a miss.
        let a = world();
        let mut b = world();
        b.compiler_version = "0.0.0-other".to_string();
        assert!(!a.matches(&b));
        assert!(matches!(
            a.compare(&b),
            Err(WorldMismatch::CompilerVersion { .. })
        ));
    }

    #[test]
    fn every_abi_version_is_part_of_the_key() {
        let base = world();
        for (mutate, label) in [
            (
                (|w: &mut WorldManifest| w.abi_versions.runtime += 1) as fn(&mut WorldManifest),
                "runtime",
            ),
            (
                (|w: &mut WorldManifest| w.abi_versions.object += 1) as fn(&mut WorldManifest),
                "object",
            ),
            (
                (|w: &mut WorldManifest| w.abi_versions.gc_stackmap += 1) as fn(&mut WorldManifest),
                "gc",
            ),
            (
                (|w: &mut WorldManifest| w.abi_versions.exception_continuation += 1)
                    as fn(&mut WorldManifest),
                "exc",
            ),
            (
                (|w: &mut WorldManifest| w.abi_versions.bytecode_format += 1)
                    as fn(&mut WorldManifest),
                "bc",
            ),
        ] {
            let mut other = base.clone();
            mutate(&mut other);
            assert!(!base.matches(&other), "{} ABI bump must be a miss", label);
        }
    }

    #[test]
    fn a_callee_summary_change_is_a_miss_even_with_identical_source() {
        let base = world();
        let mut other = world();
        other.transitive_dependencies = vec![[7; 32]];
        assert!(matches!(
            base.compare(&other),
            Err(WorldMismatch::TransitiveDependencies { .. })
        ));
    }

    #[test]
    fn a_relaxed_fp_profile_never_matches_a_strict_world() {
        let base = world();
        let mut other = world();
        other.fp_profile = FpProfile::Relaxed;
        assert!(matches!(
            base.compare(&other),
            Err(WorldMismatch::FpProfile { .. })
        ));
    }

    #[test]
    fn a_stale_reclamation_epoch_is_refused() {
        let mut entry = world();
        entry.reclamation_epoch = 1;
        let mut current = world();
        current.reclamation_epoch = 2;
        assert!(matches!(
            entry.compare(&current),
            Err(WorldMismatch::StaleEpoch { .. })
        ));
    }

    #[test]
    fn host_summary_identity_is_the_runtime_helper_table() {
        let host = HostSummaryIdentity::current();
        assert!(!host.intrinsic_ids.is_empty());
        assert_eq!(host.intrinsic_ids.len(), host.summary_hashes.len());
        // Sorted, so it is a set.
        let mut sorted = host.intrinsic_ids.clone();
        sorted.sort();
        assert_eq!(sorted, host.intrinsic_ids);
    }

    #[test]
    fn host_cpu_features_are_sorted_and_deduped() {
        let f = host_cpu_features();
        let mut s = f.clone();
        s.sort();
        s.dedup();
        assert_eq!(s, f);
    }
}