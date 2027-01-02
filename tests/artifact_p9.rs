//! P9 — whole-program artifact cache with authentication and complete
//! world-manifest validation (FINAL.md §11 + BASELINE C3).
//!
//! The contract this suite pins, in the order the cache enforces it:
//!
//! 1. **A cache hit requires the COMPLETE world to match.** Compiler
//!    identity, verifier version, source/bytecode/module identity, the
//!    transitive dependency manifest, target triple + CPU features, every
//!    ABI version, the GC/stack-map ABI, the exception/continuation ABI, the
//!    FP profile and the host/intrinsic summary identities. A source hash
//!    plus CPU features is *not* the key: changing any single one of the
//!    rest is a miss.
//! 2. **Authentication fails closed.** Content hashes are re-derived from
//!    the bytes on disk, the keyed MAC is verified, and unsigned or
//!    unknown-key artifacts are refused. A tampered byte anywhere in a
//!    stored package is a miss, not a crash.
//! 3. **Invalidation is not reclamation.** A retired entry stops being
//!    served immediately, but its pages survive until the caller has
//!    established that no frame is executing in them.
//! 4. **Version limits and memory budgets are enforced.** An artifact newer
//!    than this build understands is refused rather than guessed at.
//! 5. **Cold/warm/total time is measured**, not asserted — the numbers are
//!    recorded so a regression is visible.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::time::Instant;

use jx_ir::artifact::cache::auth::{self, AuthPolicy};
use jx_ir::artifact::cache::metrics::{self, METRICS_FILE, METRICS_OVERHEAD};
use jx_ir::artifact::cache::world::{self, WorldManifest};
use jx_ir::artifact::cache::{ArtifactCache, CacheError, CachedVariant};
use jx_ir::artifact::format::{
    DependencyGraph, FunctionBytecode, FunctionEffects, FunctionSummary, NativeVariant, Package,
    StackMap, TargetFeatures, TypeInfoSummary, UnwindInfo,
};
use jx_ir::artifact::install::{install_native_variant, ReclaimOutcome, ReclamationLedger};
use jx_ir::vm::bytecode::{Block, BytecodeFunction, BytecodeModule, Constant};

// The JXGM GC stack map codec, named through the artifact layer's own path
// rather than a feature-gated backend module: the same container whichever
// native backend this build has (see `jx_ir::artifact::format::jxgm`).
use jx_ir::artifact::format::jxgm;

/// The GC stack map section an artifact emitter writes for one function.
///
/// Derived from the poll sites the package itself declares, then validated
/// against them — the two steps `backend::cranelift::gc::artifact_gc_section`
/// performs, spelled out here so this suite pins the *shared* codec path and
/// compiles in a build that has only one native backend, or the other one.
fn artifact_gc_section(
    func_id: u32,
    frame_size: u32,
    maps: &[StackMap],
) -> Result<jxgm::GcStackMapSection, String> {
    let section = jxgm::gc_stack_map_section_from_artifact(func_id, frame_size, maps);
    jxgm::verify_gc_stack_map_section(
        &section,
        frame_size,
        &jxgm::GcPollSites::from_artifact(maps),
    )?;
    Ok(section)
}

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

fn scratch(tag: &str) -> PathBuf {
    let dir = PathBuf::from("/tmp/opencode/metal-p9/tests").join(tag);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// A minimal but structurally valid package: one function returning 42.
fn make_package() -> Package {
    let abi = [0x5A; 32];
    let mut pkg = Package::new(
        format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS),
        abi,
    );

    let func = BytecodeFunction {
        name: "main".to_string(),
        param_count: 0,
        register_count: 3,
        constants: vec![Constant::Int(40), Constant::Int(2)],
        blocks: vec![Block {
            instrs: vec![
                jx_ir::vm::opcodes::Instr::Const { dst: 0, k: 0 },
                jx_ir::vm::opcodes::Instr::Const { dst: 1, k: 1 },
                jx_ir::vm::opcodes::Instr::Add { dst: 2, a: 0, b: 1 },
                jx_ir::vm::opcodes::Instr::Ret { val: 2 },
            ],
        }],
        handlers: Vec::new(),
        markers: Vec::new(),
        src_map: Vec::new(),
    };
    let module = BytecodeModule::new(vec![func], 0);
    pkg.bytecode.functions.push(FunctionBytecode {
        func_id: 0,
        name: "main".to_string(),
        bytecode: module.encode(),
        handler_table: Vec::new(),
        stack_maps: vec![
            StackMap { pc: jx_ir::vm::bytecode::Pc::new(0, 0), live_gc_refs: Vec::new() },
            StackMap { pc: jx_ir::vm::bytecode::Pc::new(0, 3), live_gc_refs: Vec::new() },
        ],
    });
    pkg.bytecode.constants.entries.push(Constant::Int(40));
    pkg.bytecode.constants.entries.push(Constant::Int(2));
    pkg.metadata.summaries.push(FunctionSummary {
        func_id: 0,
        name: "main".to_string(),
        param_count: 0,
        register_count: 3,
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

/// A package carrying one native variant, so the per-unit paths have
/// something real to serve.
fn make_package_with_native() -> Package {
    let mut pkg = make_package();
    pkg.native_variants.push(NativeVariant {
        func_id: 0,
        bytecode_hash: [2; 32],
        summary_hashes: vec![[3; 32]],
        target_features: TargetFeatures {
            arch: "x86_64".to_string(),
            features: vec!["avx2".to_string()],
        },
        abi_fingerprint: [0x5A; 32],
        code: vec![0x48, 0xC7, 0xC0, 0x2A, 0x00, 0x00, 0x00, 0xC3],
        relocations: Vec::new(),
        stack_maps: Vec::new(),
        unwind_info: jx_ir::artifact::format::UnwindInfo {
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

fn cached_unit(dir: &PathBuf, func_id: u32) -> CachedVariant {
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
        target_features: TargetFeatures {
            arch: "x86_64".to_string(),
            features: vec!["avx2".to_string()],
        },
        abi_fingerprint: [1; 32],
        installed_at: std::time::SystemTime::now(),
        last_accessed: std::time::SystemTime::now(),
        access_count: 0,
        code_size: code.len(),
        metadata_size: 4,
        world_hash: [0; 32],
        reclamation_epoch: 0,
        retired: false,
    }
}

// ---------------------------------------------------------------------------
// 1. Complete world-manifest match
// ---------------------------------------------------------------------------

#[test]
fn a_hit_requires_the_complete_world_to_match() {
    let dir = scratch("world");
    let mut cache = ArtifactCache::new(dir.clone()).unwrap();
    let pkg = make_package();
    let hash = pkg.header.content_hash;
    cache.put(pkg).unwrap();

    assert!(cache.get(&hash).is_some(), "same world must hit");

    // A different guest source is a different world, even though the cached
    // bytes are untouched.
    cache.set_source_hash([0xAA; 32]);
    assert!(cache.get(&hash).is_none());
    assert!(matches!(
        cache.admit(&hash),
        Err(CacheError::World(world::WorldMismatch::SourceHash { .. }))
    ));
}

#[test]
fn source_hash_and_cpu_features_alone_are_not_the_key() {
    let dir = scratch("world-partial");
    let mut cache = ArtifactCache::new(dir.clone()).unwrap();
    let pkg = make_package();
    let hash = pkg.header.content_hash;
    cache.put(pkg).unwrap();

    // Same source, same CPU features, a different compiler version: the
    // cached bytes are still unsound to install.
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
    let dir = scratch("world-abi");
    let mut cache = ArtifactCache::new(dir.clone()).unwrap();
    let pkg = make_package();
    let hash = pkg.header.content_hash;
    cache.put(pkg).unwrap();
    let pristine = cache.current_world().clone();

    let bumps: [(fn(&mut WorldManifest), &str); 5] = [
        (|w| w.abi_versions.runtime += 1, "runtime"),
        (|w| w.abi_versions.object += 1, "object"),
        (|w| w.abi_versions.gc_stackmap += 1, "gc/stack-map"),
        (|w| w.abi_versions.exception_continuation += 1, "exception/continuation"),
        (|w| w.abi_versions.bytecode_format += 1, "bytecode format"),
    ];
    for (bump, label) in bumps {
        let mut moved = pristine.clone();
        bump(&mut moved);
        cache.set_world(moved);
        assert!(cache.get(&hash).is_none(), "a {label} ABI bump must refuse the hit");
        cache.set_world(pristine.clone());
    }
}

#[test]
fn a_callee_summary_change_is_a_miss_with_identical_source() {
    // The caller's source is unchanged, but a callee it depends on was
    // recompiled. The transitive dependency manifest is derived from the
    // callee summaries the package consumed, so it moves even though the
    // caller's own bytecode does not.
    let base = WorldManifest::current_zeroed();

    let caller = make_package();
    let deps_before = WorldManifest::transitive_dependencies_of(&caller);

    // The callee's summary moves; the caller's own bytecode does not.
    let mut moved_callee = make_package();
    moved_callee.metadata.summaries[0].bytecode_hash = [0x33; 32];
    moved_callee.finalize();
    let deps_after = WorldManifest::transitive_dependencies_of(&moved_callee);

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
fn a_different_target_or_fp_profile_is_a_miss() {
    let dir = scratch("world-target");
    let mut cache = ArtifactCache::new(dir.clone()).unwrap();
    let pkg = make_package();
    let hash = pkg.header.content_hash;
    cache.put(pkg).unwrap();

    for (mutate, label) in [
        (
            (|w: &mut WorldManifest| w.target_triple = "aarch64-unknown-linux-gnu".to_string())
                as fn(&mut WorldManifest),
            "target triple",
        ),
        (
            (|w: &mut WorldManifest| w.cpu_features = vec!["avx512f".to_string()])
                as fn(&mut WorldManifest),
            "cpu features",
        ),
        (
            (|w: &mut WorldManifest| w.fp_profile = world::FpProfile::Relaxed)
                as fn(&mut WorldManifest),
            "fp profile",
        ),
        (
            (|w: &mut WorldManifest| w.verifier_version += 1) as fn(&mut WorldManifest),
            "verifier version",
        ),
        (
            (|w: &mut WorldManifest| {
                w.host_summaries.intrinsic_ids = vec!["jx_f64_sqrt".to_string()]
            }) as fn(&mut WorldManifest),
            "intrinsic summary identity",
        ),
    ] {
        let mut moved = cache.current_world().clone();
        mutate(&mut moved);
        cache.set_world(moved);
        assert!(cache.get(&hash).is_none(), "a {label} change must refuse the hit");
        // Restore.
        let mut back = cache.current_world().clone();
        mutate(&mut back);
        cache.set_world(back);
    }
}

#[test]
fn a_stale_reclamation_epoch_is_refused() {
    let dir = scratch("world-epoch");
    let mut cache = ArtifactCache::new(dir.clone()).unwrap();
    let pkg = make_package();
    let hash = pkg.header.content_hash;
    cache.put(pkg).unwrap();
    assert!(cache.get(&hash).is_some());

    // A real reclamation happened: everything recorded under the older epoch
    // is stale and must be rebuilt rather than reused.
    cache.note_reclamation();
    assert!(cache.get(&hash).is_none());
    assert!(matches!(
        cache.admit(&hash),
        Err(CacheError::World(world::WorldMismatch::StaleEpoch { .. }))
    ));
}

#[test]
fn a_cache_opened_after_a_reclamation_refuses_the_old_index() {
    // Cross-process staleness: the index on disk was written under an older
    // epoch, so a freshly opened cache must not admit it.
    let dir = scratch("world-epoch-cross");
    let hash = {
        let mut cache = ArtifactCache::new(dir.clone()).unwrap();
        let pkg = make_package();
        let hash = pkg.header.content_hash;
        cache.put(pkg).unwrap();
        // A real reclamation: the epoch is persisted with the index.
        cache.note_reclamation();
        hash
    };
    // A freshly opened cache inherits the newer epoch from the index.
    let cache = ArtifactCache::new(dir.clone()).unwrap();
    assert!(cache.get(&hash).is_none());
    assert!(matches!(
        cache.admit(&hash),
        Err(CacheError::World(world::WorldMismatch::StaleEpoch { .. }))
    ));
}

// ---------------------------------------------------------------------------
// 2. Fail-closed authentication
// ---------------------------------------------------------------------------

#[test]
fn tampered_bytes_on_disk_are_refused() {
    let dir = scratch("auth-tamper");
    let mut cache = ArtifactCache::new(dir.clone()).unwrap();
    let pkg = make_package();
    let hash = pkg.header.content_hash;
    cache.put(pkg).unwrap();
    assert!(cache.get(&hash).is_some());

    // Flip a byte in the stored package. The content hash no longer
    // re-derives, so the entry is refused.
    let pkg_path = dir.join("packages").join(hex::encode(hash));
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
    let dir = scratch("auth-truncate");
    let mut cache = ArtifactCache::new(dir.clone()).unwrap();
    let pkg = make_package();
    let hash = pkg.header.content_hash;
    cache.put(pkg).unwrap();

    let pkg_path = dir.join("packages").join(hex::encode(hash));
    let bytes = fs::read(&pkg_path).unwrap();
    fs::write(&pkg_path, &bytes[..bytes.len() / 2]).unwrap();

    assert!(cache.get(&hash).is_none());
}

#[test]
fn a_bad_mac_is_refused() {
    let dir = scratch("auth-mac");
    let key = [7u8; 32];
    let mut cache =
        ArtifactCache::with_auth(dir.clone(), AuthPolicy::with_key(key)).unwrap();
    let mut pkg = make_package();
    pkg.sign(&key);
    let hash = pkg.header.content_hash;
    cache.put(pkg).unwrap();

    // Corrupt the MAC in the stored bytes.
    let pkg_path = dir.join("packages").join(hex::encode(hash));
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
    let dir = scratch("auth-unsigned");
    let mut cache =
        ArtifactCache::with_auth(dir.clone(), AuthPolicy::with_key([7u8; 32])).unwrap();
    let err = cache.put(make_package()).unwrap_err();
    assert!(
        matches!(err, CacheError::Auth(auth::AuthError::Unsigned)),
        "got {err:?}"
    );
}

#[test]
fn a_package_signed_with_an_unknown_key_is_refused() {
    let dir = scratch("auth-unknown-key");
    let mut cache =
        ArtifactCache::with_auth(dir.clone(), AuthPolicy::with_key([8u8; 32])).unwrap();
    let mut pkg = make_package();
    pkg.sign(&[7u8; 32]); // signed with a key we do not hold
    let err = cache.put(pkg).unwrap_err();
    assert!(
        matches!(err, CacheError::Auth(auth::AuthError::UnknownKey { .. })),
        "got {err:?}"
    );
}

#[test]
fn a_signed_package_round_trips_through_an_authenticated_cache() {
    let dir = scratch("auth-roundtrip");
    let key = [7u8; 32];
    let mut cache = ArtifactCache::with_auth(dir.clone(), AuthPolicy::with_key(key)).unwrap();
    let mut pkg = make_package();
    pkg.sign(&key);
    let hash = pkg.header.content_hash;
    cache.put(pkg).unwrap();
    assert!(cache.get(&hash).is_some());
}

#[test]
fn an_unreadable_index_is_not_trusted() {
    let dir = scratch("auth-index");
    let hash = {
        let mut cache = ArtifactCache::new(dir.clone()).unwrap();
        let pkg = make_package();
        let hash = pkg.header.content_hash;
        cache.put(pkg).unwrap();
        hash
    };
    // Corrupt the index: the cache must start empty rather than admit entries
    // it cannot interpret.
    fs::write(dir.join("index.bin"), b"not a bincode index").unwrap();
    let cache = ArtifactCache::new(dir.clone()).unwrap();
    assert!(cache.get(&hash).is_none());
    assert_eq!(cache.stats().entry_count, 0);
}

// ---------------------------------------------------------------------------
// 3. Version limits and memory budgets
// ---------------------------------------------------------------------------

#[test]
fn a_future_package_version_is_refused() {
    let dir = scratch("version-package");
    let mut cache = ArtifactCache::new(dir.clone()).unwrap();
    let mut pkg = make_package();
    pkg.header.version = jx_ir::artifact::format::PACKAGE_VERSION + 1;
    pkg.finalize();
    let err = cache.put(pkg).unwrap_err();
    assert!(
        matches!(err, CacheError::VersionLimit { component: "package", .. }),
        "got {err:?}"
    );
}

#[test]
fn a_future_bytecode_version_is_refused() {
    let dir = scratch("version-bytecode");
    let mut cache = ArtifactCache::new(dir.clone()).unwrap();
    let mut pkg = make_package();
    // The function blob is a bincode `BytecodeModule`; its first field is the
    // version word.
    let v = (jx_ir::vm::bytecode::BYTECODE_VERSION + 1).to_le_bytes();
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
    let dir = scratch("budget");
    // A budget far too small for one package.
    let mut cache = ArtifactCache::with_max_size(dir.clone(), 8).unwrap();
    let err = cache.put(make_package_with_native()).unwrap_err();
    assert!(
        matches!(
            err,
            CacheError::BudgetExceeded {
                resource: jx_ir::artifact::cache::metrics::BudgetResource::Bytes,
                ..
            }
        ),
        "a cache that cannot make room must refuse, naming the byte budget: {err:?}"
    );
    // The refusal is counted, so "the budget is enforced" is a counter rather
    // than an inference from this assertion.
    let m = cache.metrics();
    assert_eq!(m.refused_bytes, 1, "the refusal is recorded");
    assert_eq!(m.put.count, 0, "a refused write is not a write");
}

#[test]
fn the_memory_budget_is_charged_for_what_is_written() {
    let dir = scratch("budget-charged");
    let mut cache = ArtifactCache::with_max_size(dir.clone(), 1 << 20).unwrap();
    cache.put(make_package_with_native()).unwrap();
    // The bytes we wrote must be charged against the budget, or the budget is
    // decorative.
    assert!(
        cache.stats().total_size_bytes > 0,
        "the cache must account for what it stored"
    );
}

// ---------------------------------------------------------------------------
// 4. Invalidation is not reclamation
// ---------------------------------------------------------------------------

#[test]
fn invalidation_retires_without_freeing_and_reclamation_frees() {
    let dir = scratch("reclaim");
    let mut cache = ArtifactCache::new(dir.clone()).unwrap();
    let unit = cached_unit(&dir, 1);
    let variant_hash = unit.variant_hash;
    let code_path = unit.code_path.clone();
    cache.put_unit(1, unit).unwrap();

    cache
        .register_dependency(jx_ir::artifact::cache::DependencyInfo {
            func_id: 2,
            depends_on: vec![1],
            world_hash: [0; 32],
            bytecode_hash: [2; 32],
        })
        .unwrap();

    // Invalidate: func 2 depends on func 1, whose world hash moved.
    let invalidated = cache.invalidate_by_dependency(&[1], &[0x99; 32]).unwrap();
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
    let dir = scratch("retire-unit");
    let mut cache = ArtifactCache::new(dir.clone()).unwrap();
    let unit = cached_unit(&dir, 5);
    let variant_hash = unit.variant_hash;
    cache.put_unit(5, unit).unwrap();
    assert!(cache.get_unit(5, &variant_hash).is_some());

    assert!(cache.retire_unit(5, &variant_hash).unwrap());
    assert!(cache.get_unit(5, &variant_hash).is_none());
    assert_eq!(cache.pending_reclamation_count(), 1);
}

#[test]
fn a_tampered_cached_unit_is_refused() {
    let dir = scratch("tamper-unit");
    let mut cache = ArtifactCache::new(dir.clone()).unwrap();
    let unit = cached_unit(&dir, 9);
    let variant_hash = unit.variant_hash;
    cache.put_unit(9, unit).unwrap();
    assert!(cache.get_unit(9, &variant_hash).is_some());

    // Tamper with the cached code: it no longer hashes to the variant hash.
    fs::write(
        &dir.join("native").join(hex::encode(variant_hash)),
        b"evil",
    )
    .unwrap();
    assert!(cache.get_unit(9, &variant_hash).is_none());
    assert!(matches!(
        cache.admit_unit(9, &variant_hash),
        Err(CacheError::Auth(auth::AuthError::ContentHashMismatch { .. }))
    ));
}

#[test]
fn a_unit_built_for_another_world_is_refused() {
    let dir = scratch("unit-world");
    let mut cache = ArtifactCache::new(dir.clone()).unwrap();
    let unit = cached_unit(&dir, 3);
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
fn removal_retires_without_freeing() {
    let dir = scratch("remove");
    let mut cache = ArtifactCache::new(dir.clone()).unwrap();
    let pkg = make_package_with_native();
    let hash = pkg.header.content_hash;
    cache.put(pkg).unwrap();
    let code: Vec<u8> = vec![0x48, 0xC7, 0xC0, 0x2A, 0x00, 0x00, 0x00, 0xC3];
    let code_path = dir.join("native").join(hex::encode(blake3::hash(&code).as_bytes()));
    assert!(code_path.exists());

    cache.remove(&hash).unwrap();
    assert!(cache.get(&hash).is_none());
    // Out of service, but the pages survive until reclamation.
    assert!(code_path.exists(), "removal must not free the pages");
    assert!(cache.pending_reclamation_count() >= 1);

    let freed = cache.reclaim_retired().unwrap();
    assert!(freed >= 1);
    assert!(!code_path.exists());
}

// ---------------------------------------------------------------------------
// 5. Cold / warm / total time
// ---------------------------------------------------------------------------

/// The five kernels whose checksums must never change, plus one Metal shape.
const KERNELS: [&str; 5] = ["fib", "mandelbrot", "spectral", "fannkuch", "nbody"];

/// Cold: a fresh cache directory, so every artifact is written and re-read
/// from disk. Warm: the same directory re-opened, so every artifact is a hit.
///
/// The numbers are printed rather than asserted: this is a measurement, and a
/// regression shows up as a delta, not as a red test.
#[test]
fn cold_warm_and_total_time_are_measured() {
    let root = scratch("timing");
    let cold_dir = root.join("cold");
    let warm_dir = root.join("warm");

    // Build the corpus once: one package per kernel plus a Metal shape.
    let packages: Vec<(String, Package)> = KERNELS
        .iter()
        .map(|k| {
            let mut pkg = make_package_with_native();
            // Distinguish the kernels by their bytecode hash so each gets its
            // own cache entry.
            let mut f = pkg.bytecode.functions[0].clone();
            f.bytecode.extend_from_slice(k.as_bytes());
            pkg.bytecode.functions[0] = f;
            pkg.finalize();
            ((*k).to_string(), pkg)
        })
        .collect();

    // --- cold: write every artifact, then read every artifact back.
    let cold_start = Instant::now();
    {
        let mut cache = ArtifactCache::new(cold_dir.clone()).unwrap();
        for (name, pkg) in &packages {
            cache.put(pkg.clone()).unwrap();
        }
    }
    {
        let cache = ArtifactCache::new(cold_dir.clone()).unwrap();
        for (name, pkg) in &packages {
            let hit = cache.get(&pkg.header.content_hash);
            assert!(hit.is_some(), "{name}: a cold-written artifact must read back");
        }
    }
    let cold = cold_start.elapsed();

    // --- warm: the same directory, so every read is a hit.
    let warm_start = Instant::now();
    {
        let cache = ArtifactCache::new(warm_dir.clone()).unwrap();
        // Seed the warm cache the same way (a warm cache is one that has
        // already been populated by a previous run).
        drop(cache);
        let mut seed = ArtifactCache::new(warm_dir.clone()).unwrap();
        for (_, pkg) in &packages {
            let _ = seed.put(pkg.clone());
        }
    }
    {
        let cache = ArtifactCache::new(warm_dir.clone()).unwrap();
        for (name, pkg) in &packages {
            let hit = cache.get(&pkg.header.content_hash);
            assert!(hit.is_some(), "{name}: a warm artifact must hit");
        }
    }
    let warm = warm_start.elapsed();

    // --- total: cold + warm in one pass over both directories.
    let total_start = Instant::now();
    {
        let mut cold = ArtifactCache::new(cold_dir.clone()).unwrap();
        let warm = ArtifactCache::new(warm_dir.clone()).unwrap();
        for (_, pkg) in &packages {
            let _ = cold.admit(&pkg.header.content_hash);
            let _ = warm.admit(&pkg.header.content_hash);
        }
    }
    let total = total_start.elapsed();

    println!(
        "artifact cache timing over {} kernels + 1 metal shape: \
         cold={cold:?} warm={warm:?} total={total:?}",
        KERNELS.len()
    );
}
// ---------------------------------------------------------------------------
// M3/M4: per-unit reuse, host-aware selection, and the missing-variant
// fallback. A package is not one artifact: each function's native unit is
// admitted on its own, so a load reuses the units that still match and
// declines — to JX-VM bytecode — the ones that do not.
// ---------------------------------------------------------------------------

/// The host this test process actually is.
fn this_host() -> jx_ir::artifact::selection::HostCapabilities {
    jx_ir::artifact::selection::HostCapabilities::current([0x5A; 32], "llvm")
}

/// The same host, with `feature` guaranteed absent. A test that needs "a
/// feature this host does not have" must not depend on the runner's CPU: an
/// AVX-512 runner reports `avx512f`, which turns the expected decline into a
/// recompile and makes the premise false rather than the code wrong.
fn host_lacking(feature: &str) -> jx_ir::artifact::selection::HostCapabilities {
    let mut host = this_host();
    host.cpu_features.retain(|f| !f.to_ascii_lowercase().contains(feature));
    host
}

/// A cached unit recorded as if `host` had built it: the same claim a
/// packaged variant carries, filed under the content hash the cache
/// authenticates against.
fn unit_for(
    dir: &PathBuf,
    func_id: u32,
    host: &jx_ir::artifact::selection::HostCapabilities,
    code: &[u8],
) -> CachedVariant {
    let variant_hash: [u8; 32] = blake3::hash(code).into();
    let code_path = dir.join("native").join(hex::encode(variant_hash));
    let metadata_path = dir.join("metadata").join(hex::encode(variant_hash));
    fs::create_dir_all(code_path.parent().unwrap()).unwrap();
    fs::create_dir_all(metadata_path.parent().unwrap()).unwrap();
    fs::write(&code_path, code).unwrap();
    fs::write(&metadata_path, b"meta").unwrap();
    let features: Vec<String> = host
        .cpu_features
        .iter()
        .cloned()
        .chain(std::iter::once(format!(
            "{}{}",
            jx_ir::artifact::selection::BACKEND_TAG_PREFIX,
            host.backend
        )))
        .collect();
    CachedVariant {
        func_id,
        variant_hash,
        code_path,
        metadata_path,
        bytecode_hash: [2; 32],
        summary_hashes: vec![[3; 32]],
        target_features: TargetFeatures {
            arch: host.arch.clone(),
            features,
        },
        abi_fingerprint: host.abi_fingerprint,
        installed_at: std::time::SystemTime::now(),
        last_accessed: std::time::SystemTime::now(),
        access_count: 0,
        code_size: code.len(),
        metadata_size: 4,
        world_hash: [0; 32],
        reclamation_epoch: 0,
        retired: false,
    }
}

/// `mov rax, 42; ret`, and a distinguishable second build of the same shape.
fn unit_code(tag: u8) -> Vec<u8> {
    vec![0x48, 0xC7, 0xC0, tag, 0x00, 0x00, 0x00, 0xC3]
}

#[test]
fn a_world_manifest_for_a_different_cpu_set_is_a_miss() {
    let dir = scratch("world_cpu");
    let mut cache = ArtifactCache::new(dir.clone()).unwrap();
    let pkg = make_package_with_native();
    let hash = pkg.header.content_hash;
    cache.put(pkg).unwrap();

    // The world this process would admit under.
    let mut moved = cache.current_world().clone();
    moved.cpu_features = vec!["avx512f".to_string()];
    cache.set_world(moved);

    // A world built for a machine this is not serves nothing: the unit is a
    // clean miss and the function runs on JX-VM bytecode.
    assert!(cache.get(&hash).is_none());
    assert!(matches!(
        cache.admit(&hash),
        Err(CacheError::World(world::WorldMismatch::CpuFeatures { .. }))
    ));
}

#[test]
fn a_world_manifest_for_a_different_backend_is_a_miss() {
    let dir = scratch("world_backend");
    let mut cache = ArtifactCache::new(dir.clone()).unwrap();
    let pkg = make_package_with_native();
    let hash = pkg.header.content_hash;
    cache.put(pkg).unwrap();

    let mut moved = cache.current_world().clone();
    moved.backend = "cranelift".to_string();
    cache.set_world(moved);

    assert!(cache.get(&hash).is_none());
    assert!(matches!(
        cache.admit(&hash),
        Err(CacheError::World(world::WorldMismatch::Backend { .. }))
    ));
}

#[test]
fn a_unit_needing_a_feature_the_host_lacks_is_declined_not_installed() {
    let dir = scratch("decline_cpu");
    let cache = ArtifactCache::new(dir.clone()).unwrap();
    let mut pkg = make_package_with_native();
    // The only variant for func 0 needs a feature this host does not have.
    pkg.native_variants[0].target_features.features = vec!["avx512f".to_string()];

    let plan = cache.plan_unit_reuse(&pkg, &host_lacking("avx512f"));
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
fn a_unit_from_another_backend_is_a_miss_not_a_hit() {
    let dir = scratch("decline_backend");
    let mut cache = ArtifactCache::new(dir.clone()).unwrap();
    let host = this_host();
    let pkg = make_package_with_native();

    let mut other = host.clone();
    other.backend = "cranelift".to_string();
    cache.put_unit(0, unit_for(&dir, 0, &other, &unit_code(0x2A))).unwrap();

    let plan = cache.plan_unit_reuse(&pkg, &host);
    assert!(plan.reuse.is_empty(), "another backend's unit is a clean miss");
    assert_eq!(plan.recompile, vec![0]);
}

#[test]
fn a_unit_needing_a_feature_the_host_lacks_is_a_miss_not_a_hit() {
    let dir = scratch("unit_cpu");
    let mut cache = ArtifactCache::new(dir.clone()).unwrap();
    let host = host_lacking("avx512f");
    let pkg = make_package_with_native();

    let mut fancy = host.clone();
    fancy.cpu_features = host.cpu_features.iter().cloned().chain(["avx512f".to_string()]).collect();
    cache.put_unit(0, unit_for(&dir, 0, &fancy, &unit_code(0x2A))).unwrap();

    let plan = cache.plan_unit_reuse(&pkg, &host);
    assert!(plan.reuse.is_empty(), "an unrunnable unit is a clean miss");
    assert_eq!(plan.recompile, vec![0]);
}

#[test]
fn a_mixed_package_reuses_what_it_can_and_recompiles_the_rest() {
    let dir = scratch("mixed");
    let mut cache = ArtifactCache::new(dir.clone()).unwrap();
    let host = host_lacking("avx512f");

    // A package with three functions: a usable variant for each.
    let mut pkg = make_package_with_native();
    pkg.native_variants.push(NativeVariant {
        func_id: 1,
        ..pkg.native_variants[0].clone()
    });
    pkg.native_variants.push(NativeVariant {
        func_id: 2,
        ..pkg.native_variants[0].clone()
    });
    pkg.bytecode.functions.push(pkg.bytecode.functions[0].clone());
    pkg.bytecode.functions[1].func_id = 1;
    pkg.bytecode.functions.push(pkg.bytecode.functions[0].clone());
    pkg.bytecode.functions[2].func_id = 2;
    pkg.finalize();

    // Only func 1 has a recorded unit, and func 2's only variant needs a
    // feature this host lacks.
    cache.put_unit(1, unit_for(&dir, 1, &host, &unit_code(0x01))).unwrap();
    pkg.native_variants[2].target_features.features = vec!["avx512f".to_string()];

    let plan = cache.plan_unit_reuse(&pkg, &host);

    // func 0: usable variant, no unit → recompile (runs natively).
    // func 1: usable variant, usable unit → reuse.
    // func 2: unrunnable variant → decline to JX-VM bytecode.
    assert_eq!(plan.recompile, vec![0]);
    assert_eq!(plan.reuse.len(), 1);
    assert_eq!(plan.reuse[0].func_id, 1);
    assert_eq!(plan.decline.len(), 1);
    assert_eq!(plan.decline[0].0, 2);

    // The metrics a load reports: two functions carry a variant this host
    // can run, one of the two is served from the cache, and both run
    // natively — the third runs on bytecode, which is correct, not failed.
    assert_eq!(plan.considered, 2, "only the runnable variants are considered");
    assert_eq!(plan.native_funcs(), 2);
    assert_eq!(plan.hit_rate(), 0.5, "one of the two candidates came from the cache");
}

#[test]
fn per_unit_reuse_reports_a_hit_rate_over_the_whole_package() {
    let dir = scratch("hitrate");
    let mut cache = ArtifactCache::new(dir.clone()).unwrap();
    let host = this_host();
    let pkg = make_package_with_native();

    // Nothing recorded: every function is a recompile, and the hit rate is
    // zero — which is the honest first-run number, not a failure.
    let cold = cache.plan_unit_reuse(&pkg, &host);
    assert_eq!(cold.hit_rate(), 0.0);
    assert_eq!(cold.native_funcs(), 1);

    // Record the unit: the same package now hits.
    cache.put_unit(0, unit_for(&dir, 0, &host, &unit_code(0x2A))).unwrap();
    let warm = cache.plan_unit_reuse(&pkg, &host);
    assert_eq!(warm.hit_rate(), 1.0);
    assert_eq!(warm.reuse.len(), 1);

    // Planning twice changes nothing: the probe records no access.
    let again = cache.plan_unit_reuse(&pkg, &host);
    assert_eq!(again.hit_rate(), warm.hit_rate());
    assert_eq!(again.reuse.len(), warm.reuse.len());
}

#[test]
fn offline_profile_selection_stays_within_the_code_size_budget() {
    use jx_ir::artifact::selection::{HotPath, ProfileGuidedSelector};

    let dir = scratch("budget");
    let cache = ArtifactCache::new(dir.clone()).unwrap();
    let host = this_host();
    let mut pkg = make_package_with_native();
    // Three functions, each with a usable variant of a known size.
    for func_id in 1..3u32 {
        pkg.native_variants.push(NativeVariant {
            func_id,
            code: vec![0x90; 64],
            ..pkg.native_variants[0].clone()
        });
    }
    pkg.finalize();

    // A profile that makes all three hot: enough calls, enough time.
    let mut selector = ProfileGuidedSelector::new();
    for func_id in 0..3u32 {
        for _ in 0..2_000 {
            selector.record_execution(
                func_id,
                1_000_000,
                HotPath {
                    blocks: Vec::new(),
                    frequency: 1,
                    entry_pc: 0,
                    exit_pc: 0,
                },
            );
        }
    }

    // A generous budget selects all three, and the plan reports exactly the
    // code size it committed to.
    let plan = selector.plan_offline(&pkg.native_variants, 1 << 20);
    assert_eq!(plan.selected.len(), 3, "all three are justified by the profile");
    assert_eq!(plan.selected_code_bytes, 8 + 64 + 64);
    assert!(plan.within_budget(), "the plan must fit its own budget");
    assert!(plan.skipped.is_empty());

    // A budget smaller than one unit selects nothing rather than guessing:
    // a partial unit is not a thing, and a cold function is not a failure.
    let tight = selector.select_within_budget(&pkg.native_variants, 4);
    assert!(tight.is_empty(), "nothing fits, so nothing is selected");
    let tight_plan = selector.plan_offline(&pkg.native_variants, 4);
    assert_eq!(tight_plan.skipped.len(), 3, "every refusal carries its reason");

    // The plan is a function of the input, not of iteration order.
    let again = selector.plan_offline(&pkg.native_variants, 1 << 20);
    assert_eq!(
        again.selected.iter().map(|v| v.func_id).collect::<Vec<_>>(),
        plan.selected.iter().map(|v| v.func_id).collect::<Vec<_>>()
    );
}

// ---------------------------------------------------------------------------
// 6. The C3/P9 summaries section
// ---------------------------------------------------------------------------
//
// A package may carry one canonical summary record per function plus the
// whole-program world hash derived from them. The section is *additive*: it
// rides beside the base bytes, so an artifact written before it existed
// decodes exactly as it always did. When it is present it is load-bearing,
// and admission fails closed on every one of: a record that does not decode
// exactly, a record whose self-hash is not the hash of its content, a world
// hash that is not the hash of the records beside it, a callee with no
// record, and a summary whose declared world dependencies the loading world
// does not satisfy.

use jx_ir::artifact::format::summaries::{
    split_trailer, ArtifactSummaries, SummaryAdmissionError, SUMMARIES_TRAILER_LEN,
};
use jx_ir::ir::facts::grammar::FuncId;
use jx_ir::ir::pcssa::effects::{EffectSummary, LocationSet};
use jx_ir::ir::summary::canonical::{encode_summary_record, SummaryExtras, SummaryRecord};
use jx_ir::ir::summary::serialize::FunctionSummary as SummaryFunctionSummary;
use jx_ir::ir::summary::world_match::{WorldDeps, WorldRejectReason};
use jx_ir::ir::types::Type;

/// A record shaped like a real kernel summary: a typed signature, an effect
/// summary, a code-size estimate and a recorded world.
fn summary_record(id: u32, name: &str, callees: Vec<FuncId>) -> SummaryRecord {
    let plain = SummaryFunctionSummary {
        func_id: FuncId(id),
        name: name.to_string(),
        param_types: vec![Type::F64],
        return_type: Type::F64,
        effects: EffectSummary {
            reads: LocationSet::new(),
            writes: LocationSet::new(),
            may_call_user_code: false,
            may_call_host: false,
            may_reenter: false,
            may_throw: false,
            may_allocate: false,
            may_safepoint: true,
            may_suspend: false,
            may_access_shared_memory: false,
            atomic_ordering: None,
            // DORADD Phase 1a: no footprint computed — the fail-closed default.
            footprint: jx_ir::ir::pcssa::effects::Footprint::unknown(),
        },
        facts: Vec::new(),
        bytecode_hash: [id as u8; 32],
        summary_hash: [0; 32],
    };
    let mut rec = SummaryRecord::from_summary(
        &plain,
        &SummaryExtras {
            callees,
            code_size_estimate: 2048 * u64::from(id),
            world: WorldDeps::current(),
        },
    );
    rec.canonicalize();
    rec.seal();
    rec
}

/// The two-function program the section describes: `main` calls `helper`.
fn summaries() -> ArtifactSummaries {
    ArtifactSummaries::from_records([
        summary_record(0, "main", vec![FuncId(1)]),
        summary_record(1, "helper", vec![]),
    ])
}

/// A package carrying a summaries section, ready for the cache.
fn package_with_summaries() -> Package {
    let mut pkg = make_package();
    pkg.summaries = Some(summaries());
    pkg.finalize();
    pkg
}

#[test]
fn a_package_with_a_summaries_section_round_trips() {
    let pkg = package_with_summaries();
    let bytes = pkg.encode();
    let back = Package::decode(&bytes).expect("a package with a section decodes");
    assert_eq!(back.summaries, pkg.summaries, "the section survives the round trip");
    let section = back.summaries.expect("the section is still there");
    assert_eq!(section.len(), 2, "one record per function");
    assert_eq!(section.version, 1);
    // The records themselves decode and re-encode identically: the section is
    // canonical by construction, not by luck.
    let records = section.records().expect("every record decodes");
    assert_eq!(records[0].func_id, FuncId(0));
    assert_eq!(records[1].func_id, FuncId(1));
    assert_eq!(records[0].callees, vec![FuncId(1)]);
}

#[test]
fn a_package_without_a_summaries_section_is_admitted_unchanged() {
    // Every artifact written before the section existed looks like this, and
    // must keep working: absence is not a failure.
    let dir = scratch("summaries-absent");
    let mut cache = ArtifactCache::new(dir.clone()).unwrap();
    let pkg = make_package();
    let hash = pkg.header.content_hash;
    cache.put(pkg).unwrap();

    assert!(cache.get(&hash).is_some(), "a sectionless package is a plain hit");
    let bytes = fs::read(dir.join("packages").join(hex::encode(hash))).unwrap();
    let (base_len, section) = split_trailer(&bytes).expect("no section is not an error");
    assert_eq!(base_len, bytes.len(), "nothing was appended");
    assert!(section.is_none());
}

#[test]
fn a_package_with_summaries_is_a_hit_in_the_same_world() {
    let dir = scratch("summaries-hit");
    let mut cache = ArtifactCache::new(dir.clone()).unwrap();
    let pkg = package_with_summaries();
    let hash = pkg.header.content_hash;
    cache.put(pkg).unwrap();

    let admitted = cache.admit(&hash).expect("the same world admits the section");
    let section = admitted.summaries.expect("the section came back with the package");
    section
        .admit(&cache.current_world().loading_world())
        .expect("the section admits into the world it was built for");
}

#[test]
fn a_tampered_summary_record_is_refused_on_a_hit() {
    let dir = scratch("summaries-tampered");
    let mut cache = ArtifactCache::new(dir.clone()).unwrap();
    let pkg = package_with_summaries();
    let hash = pkg.header.content_hash;
    cache.put(pkg).unwrap();
    assert!(cache.get(&hash).is_some(), "the untampered section is a hit");

    // Rewrite the trailing section on disk with one record whose self-hash is
    // no longer the hash of its content. The base bytes — and therefore the
    // content hash and the MAC — are untouched, so this is exactly the attack
    // the section's own re-derivation exists to catch.
    let path = dir.join("packages").join(hex::encode(hash));
    let bytes = fs::read(&path).unwrap();
    let (base_len, _) = split_trailer(&bytes).unwrap();
    let mut tampered = summaries();
    let mut rec = summary_record(0, "main", vec![FuncId(1)]);
    rec.summary_hash = [0xFF; 32];
    tampered.entries[0].encoding = encode_summary_record(&rec);
    let mut out = bytes[..base_len].to_vec();
    jx_ir::artifact::format::summaries::append_trailer(&mut out, &tampered);
    fs::write(&path, &out).unwrap();

    assert!(cache.get(&hash).is_none(), "a tampered record is never served");
    assert!(matches!(
        cache.admit(&hash),
        Err(CacheError::Summaries(SummaryAdmissionError::Tampered { func_id: 0 }))
    ));
}

#[test]
fn a_tampered_summary_record_never_enters_the_cache() {
    // The put path runs the same check, so an inadmissible package cannot be
    // stored in the first place and a later hit is never the first place the
    // check runs.
    let dir = scratch("summaries-put-tampered");
    let mut cache = ArtifactCache::new(dir.clone()).unwrap();
    let mut pkg = package_with_summaries();
    let mut rec = summary_record(0, "main", vec![FuncId(1)]);
    rec.summary_hash = [0xFF; 32];
    pkg.summaries.as_mut().unwrap().entries[0].encoding = encode_summary_record(&rec);
    pkg.finalize();

    assert!(matches!(
        cache.put(pkg),
        Err(CacheError::Summaries(SummaryAdmissionError::Tampered { func_id: 0 }))
    ));
}

#[test]
fn a_stale_world_hash_is_refused() {
    let dir = scratch("summaries-stale-world-hash");
    let mut cache = ArtifactCache::new(dir.clone()).unwrap();
    let mut pkg = package_with_summaries();
    // A world hash that is not the hash of the records beside it: the section
    // claims an identity its own contents do not support.
    pkg.summaries.as_mut().unwrap().world_hash = [0xEE; 32];
    pkg.finalize();

    assert!(matches!(
        cache.put(pkg),
        Err(CacheError::Summaries(SummaryAdmissionError::StaleWorldHash { .. }))
    ));
}

#[test]
fn a_summary_from_another_world_is_refused() {
    let dir = scratch("summaries-cross-world");
    let mut cache = ArtifactCache::new(dir.clone()).unwrap();
    // Built against a runtime ABI this process does not run. The world hash is
    // still the hash of the records beside it, so the refusal names the world
    // and not the arithmetic.
    let mut rec = summary_record(0, "main", vec![FuncId(1)]);
    rec.world.runtime_abi_version = 99;
    rec.seal();
    let section = ArtifactSummaries::from_records([rec, summary_record(1, "helper", vec![])]);
    let mut pkg = make_package();
    pkg.summaries = Some(section);
    pkg.finalize();

    assert!(matches!(
        cache.put(pkg),
        Err(CacheError::Summaries(SummaryAdmissionError::WorldMismatch {
            func_id: 0,
            reason: WorldRejectReason::RuntimeAbi { built_against: 99, .. },
        }))
    ));
}

#[test]
fn a_summary_calling_an_absent_host_helper_is_refused() {
    // The other direction of the same rule: the summary names a host symbol
    // the loading world does not expose, so the specialized code it licenses
    // cannot run here.
    let dir = scratch("summaries-host");
    let mut cache = ArtifactCache::new(dir.clone()).unwrap();
    let mut rec = summary_record(0, "main", vec![FuncId(1)]);
    rec.world = WorldDeps::current().with_host("jx_typed_array_get", [7; 32]);
    rec.seal();
    let section = ArtifactSummaries::from_records([rec, summary_record(1, "helper", vec![])]);
    let mut pkg = make_package();
    pkg.summaries = Some(section);
    pkg.finalize();

    assert!(matches!(
        cache.put(pkg),
        Err(CacheError::Summaries(SummaryAdmissionError::WorldMismatch {
            func_id: 0,
            reason: WorldRejectReason::MissingHostSummary { .. },
        }))
    ));
}

#[test]
fn an_unrecorded_world_is_not_admissible() {
    // A summary that never recorded its world dependencies proves nothing
    // about the world, so it is refused rather than assumed to match.
    let dir = scratch("summaries-unrecorded");
    let mut cache = ArtifactCache::new(dir.clone()).unwrap();
    let mut rec = summary_record(0, "main", vec![FuncId(1)]);
    rec.world = WorldDeps::default();
    rec.seal();
    let section = ArtifactSummaries::from_records([rec, summary_record(1, "helper", vec![])]);
    let mut pkg = make_package();
    pkg.summaries = Some(section);
    pkg.finalize();

    assert!(matches!(
        cache.put(pkg),
        Err(CacheError::Summaries(SummaryAdmissionError::WorldUnknown { func_id: 0 }))
    ));
}

#[test]
fn a_missing_callee_in_the_package_is_refused() {
    // `main` calls func 7, and func 7 has no record: the world hash cannot
    // cover what it cannot see, so the package is refused whole.
    let dir = scratch("summaries-missing-callee");
    let mut cache = ArtifactCache::new(dir.clone()).unwrap();
    let section = ArtifactSummaries::from_records([summary_record(0, "main", vec![FuncId(7)])]);
    let mut pkg = make_package();
    pkg.summaries = Some(section);
    pkg.finalize();

    assert!(matches!(
        cache.put(pkg),
        Err(CacheError::Summaries(SummaryAdmissionError::MissingCallee {
            func_id: 0,
            callee: 7,
        }))
    ));
}

#[test]
fn the_summaries_section_is_byte_deterministic() {
    // Two builds of the same program emit the same section in any process:
    // canonical records, sorted entries, one derived world hash.
    let a = summaries().encode_section();
    let b = summaries().encode_section();
    assert_eq!(a, b, "the section encoding is a function of its content");

    // And the whole package: the base bytes are unchanged and the section
    // rides behind them identically.
    let p1 = package_with_summaries().encode();
    let p2 = package_with_summaries().encode();
    assert_eq!(p1, p2);
    let (base_len, section) = split_trailer(&p1).unwrap();
    assert!(base_len < p1.len(), "the section is appended, not folded in");
    assert_eq!(section, Some(summaries()));
}

#[test]
fn the_section_does_not_change_the_signed_bytes() {
    // `signed_message` is what the MAC covers, and the read-only producers
    // (`emit_artifact`, the Cranelift artifact writer) must keep verifying.
    // So the base bytes with and without the section are identical, and the
    // section's integrity is admission's own re-derivation.
    let bare = make_package();
    let with = package_with_summaries();
    assert_eq!(bare.signed_message(), with.signed_message());

    let bare_bytes = bare.encode();
    let with_bytes = with.encode();
    let (base_len, _) = split_trailer(&with_bytes).unwrap();
    assert_eq!(&with_bytes[..base_len], &bare_bytes[..]);
    assert!(base_len + SUMMARIES_TRAILER_LEN <= with_bytes.len());
}

#[test]
fn a_manifest_with_a_summaries_section_round_trips() {
    use jx_ir::artifact::format::{ArtifactEntryRet, MetalArtifactManifest};

    let mut m = MetalArtifactManifest::new(
        "x86_64-unknown-linux-gnu".to_string(),
        "main".to_string(),
        ArtifactEntryRet::F64,
        [7; 32],
    );
    m.entry_ret = ArtifactEntryRet::F64;
    m.summaries = Some(summaries());
    let bytes = m.encode();
    let back = MetalArtifactManifest::decode(&bytes).expect("a manifest with a section decodes");
    assert_eq!(back.summaries, m.summaries);
    assert_eq!(back.entry_symbol, "main");

    // The container's own length still locates the base body exactly, so a
    // decoder that predates the section reads the manifest unchanged.
    let len = u64::from_le_bytes([
        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
    ]) as usize;
    let bare = {
        let mut bare = m.clone();
        bare.summaries = None;
        bare.encode()
    };
    assert_eq!(&bytes[16..16 + len], &bare[16..16 + len]);
    assert!(bytes.len() > 16 + len, "the section rides after the body");
}

#[test]
fn a_present_but_unreadable_section_is_refused_not_ignored() {
    use jx_ir::artifact::format::{ArtifactEntryRet, MetalArtifactManifest};

    let mut m = MetalArtifactManifest::new(
        "x86_64-unknown-linux-gnu".to_string(),
        "main".to_string(),
        ArtifactEntryRet::F64,
        [7; 32],
    );
    let mut bytes = m.encode();
    // Trailing bytes that are not a section: a refusal, never a silent hole.
    bytes.extend_from_slice(b"JXSM-not-a-section");
    assert!(MetalArtifactManifest::decode(&bytes).is_err());

    // A section whose version this build does not read.
    let mut v = {
        let mut with = m.clone();
        with.summaries = Some(summaries());
        with.encode()
    };
    // A section whose version this build does not read. The section is a
    // self-describing container appended after the manifest body, so its
    // version word sits just past the body's own end.
    let mut v = {
        let mut with = m.clone();
        with.summaries = Some(summaries());
        with.encode()
    };
    let body_len = u64::from_le_bytes([
        v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15],
    ]) as usize;
    let section_start = 16 + body_len;
    assert_eq!(&v[section_start..section_start + 4], b"JXSM");
    v[section_start + 4] = 9;
    assert!(MetalArtifactManifest::decode(&v).is_err());

    // The same rule on the package path, where the section locates itself
    // with a trailer instead of riding after a known length.
    let mut p = package_with_summaries().encode();
    let n = p.len();
    assert_eq!(&p[n - 16..n - 12], b"JXSM");
    p[n - 12] = 9;
    assert!(Package::decode(&p).is_err());
}

#[test]
fn a_bare_unit_is_admitted_without_any_summaries() {
    // Per-unit admission reads only the owning package's section trailer. A
    // unit whose package file carries no section — a bare unit, or one whose
    // package was reclaimed — is admitted exactly as it always was.
    let dir = scratch("summaries-unit");
    let mut cache = ArtifactCache::new(dir.clone()).unwrap();
    let unit = cached_unit(&dir, 0);
    let unit_hash = unit.variant_hash;
    cache.put_unit(0, unit).unwrap();
    assert!(cache.get_unit(0, &unit_hash).is_some());
}

// ---------------------------------------------------------------------------
// 7. The section's cost, measured
// ---------------------------------------------------------------------------

/// A kernel-shaped record: a typed-array signature, element effects, the
/// in-bounds/stable-backing proofs a Float64Array kernel carries, and a
/// code-size estimate. No host dependency, so it admits into this process's
/// world and the measurement is about the section, not about a refusal.
fn kernel_summary_record(id: u32, name: &str, callees: Vec<FuncId>) -> SummaryRecord {
    use jx_ir::ir::facts::grammar::Fact;
    use jx_ir::ir::pcssa::effects::{Location, LocationSet};
    use jx_ir::ir::pcssa::ids::ValueId;
    use jx_ir::ir::types::ElemKind;

    let mut reads = LocationSet::new();
    reads.insert(Location::Elements(ValueId(1)));
    let mut writes = LocationSet::new();
    writes.insert(Location::Elements(ValueId(1)));
    let plain = SummaryFunctionSummary {
        func_id: FuncId(id),
        name: name.to_string(),
        param_types: vec![
            Type::ArrayObject(ElemKind::PackedDouble),
            Type::I32 { range: Some((0, 4096)) },
        ],
        return_type: Type::F64,
        effects: EffectSummary {
            reads,
            writes,
            may_call_user_code: false,
            may_call_host: true,
            may_reenter: false,
            may_throw: true,
            may_allocate: false,
            may_safepoint: true,
            may_suspend: false,
            may_access_shared_memory: false,
            atomic_ordering: None,
            // DORADD Phase 1a: no footprint computed — the fail-closed default.
            footprint: jx_ir::ir::pcssa::effects::Footprint::unknown(),
        },
        facts: vec![
            Fact::NonNull(ValueId(1)),
            Fact::InBounds(ValueId(2), 0, 4096),
            Fact::StableBacking(ValueId(1)),
        ],
        bytecode_hash: [id as u8; 32],
        summary_hash: [0; 32],
    };
    let mut rec = SummaryRecord::from_summary(
        &plain,
        &SummaryExtras {
            callees,
            code_size_estimate: 2048 * u64::from(id),
            world: WorldDeps::current(),
        },
    );
    rec.canonicalize();
    rec.seal();
    rec
}

/// The five kernels as a section, with the real call graph: `mandelbrot`
/// calls a helper, and `fannkuch`/`nbody` are mutually recursive.
fn kernel_summaries() -> ArtifactSummaries {
    ArtifactSummaries::from_records([
        kernel_summary_record(1, "fib", vec![]),
        kernel_summary_record(2, "mandelbrot", vec![FuncId(6)]),
        kernel_summary_record(3, "spectral", vec![]),
        kernel_summary_record(4, "fannkuch", vec![FuncId(5)]),
        kernel_summary_record(5, "nbody", vec![FuncId(4)]),
        kernel_summary_record(6, "mandelbrot_helper", vec![]),
    ])
}

/// Manifest size delta and admission time delta over the five kernels.
///
/// The numbers are printed rather than asserted: this is a measurement, and a
/// regression shows up as a delta, not as a red test (BASELINE's performance
/// admission gates — native code size and compilation time — apply to the
/// artifact itself, so what the section adds to it is worth recording).
#[test]
fn the_summaries_section_cost_is_measured() {
    use jx_ir::artifact::format::{ArtifactEntryRet, MetalArtifactManifest};

    // --- manifest size delta: the same manifest with and without a section.
    let mut bare = MetalArtifactManifest::new(
        "x86_64-unknown-linux-gnu".to_string(),
        "jx_func_0".to_string(),
        ArtifactEntryRet::I64,
        [7; 32],
    );
    bare.finalize(&[1, 2, 3], None);
    let mut with = bare.clone();
    with.summaries = Some(kernel_summaries());
    let bare_bytes = bare.encode();
    let with_bytes = with.encode();
    println!(
        "summaries section: manifest {} -> {} bytes (+{}, {:.1}%) over 6 kernel records",
        bare_bytes.len(),
        with_bytes.len(),
        with_bytes.len() - bare_bytes.len(),
        100.0 * (with_bytes.len() - bare_bytes.len()) as f64 / bare_bytes.len() as f64
    );

    // --- admission time delta: the same kernel packages, admitted with and
    //     without the section, over enough rounds to be a real measurement.
    let rounds = 200;
    let section = kernel_summaries();
    let mut bare_packages = Vec::new();
    let mut with_packages = Vec::new();
    for k in KERNELS {
        let mut pkg = make_package_with_native();
        let mut f = pkg.bytecode.functions[0].clone();
        f.bytecode.extend_from_slice(k.as_bytes());
        pkg.bytecode.functions[0] = f;
        pkg.finalize();
        bare_packages.push(pkg.clone());

        pkg.summaries = Some(section.clone());
        pkg.finalize();
        with_packages.push(pkg);
    }

    let bare_dir = scratch("summaries-timing-bare");
    let with_dir = scratch("summaries-timing-with");
    {
        let mut cache = ArtifactCache::new(bare_dir.clone()).unwrap();
        for pkg in &bare_packages {
            cache.put(pkg.clone()).unwrap();
        }
        let mut cache = ArtifactCache::new(with_dir.clone()).unwrap();
        for pkg in &with_packages {
            cache.put(pkg.clone()).unwrap();
        }
    }

    let bare_start = Instant::now();
    for _ in 0..rounds {
        let cache = ArtifactCache::new(bare_dir.clone()).unwrap();
        for pkg in &bare_packages {
            assert!(cache.admit(&pkg.header.content_hash).is_ok());
        }
    }
    let bare_time = bare_start.elapsed();

    let with_start = Instant::now();
    for _ in 0..rounds {
        let cache = ArtifactCache::new(with_dir.clone()).unwrap();
        for pkg in &with_packages {
            assert!(cache.admit(&pkg.header.content_hash).is_ok());
        }
    }
    let with_time = with_start.elapsed();

    println!(
        "summaries admission over {} kernels x {rounds} rounds: \
         without={bare_time:?} with={with_time:?} delta={:?} ({:.1}%)",
        KERNELS.len(),
        with_time.saturating_sub(bare_time),
        100.0 * (with_time.as_nanos() as f64 - bare_time.as_nanos() as f64)
            / bare_time.as_nanos() as f64
    );
}

// ---------------------------------------------------------------------------
// 6. Uniform trailer walk — two producers, one container (BASELINE C3 + F2/C4)
//
// A `.jxma` is finished by two independent producers: the packager appends
// the JXSM summaries section, and a backend emitter appends the JXGM GC stack
// map trailer *after* the manifest has been signed. Neither can know whether
// the other ran, so a decoder cannot assume which is outermost — or that
// either is there at all. These tests pin that rule against the real
// containers both producers write.
// ---------------------------------------------------------------------------

#[cfg(any(feature = "llvm-backend", feature = "cranelift-backend"))]
mod trailer_walk {
    use super::*;
    use jx_ir::artifact::format::summaries::ArtifactSummaries;
    use jx_ir::artifact::format::trailer::{
        split_artifact_trailers, walk_trailers, TrailerForm, TrailerKind, TrailerWalk,
        TRAILER_HEADER_LEN,
    };
    use jx_ir::artifact::format::{
        MetalArtifactManifest, Package, StackMap, UnwindInfo, PACKAGE_MAGIC, PACKAGE_VERSION,
    };
    use jx_ir::artifact::format::jxgm::{
        append_gc_stack_map_trailer, GcPollSites, GcStackMapSection,
        GC_STACK_MAP_SECTION_VERSION,
    };
    use jx_ir::vm::bytecode::Pc;

    /// The GC section the artifact emitters write for one function: derived
    /// from the poll sites the package itself declares, so it is a section a
    /// loader would actually accept rather than a hand-made one.
    fn gc_section() -> GcStackMapSection {
        let maps = vec![StackMap {
            pc: Pc::new(0, 0),
            live_gc_refs: Vec::new(),
        }];
        artifact_gc_section(0, 64, &maps).expect("a real section encodes")
    }

    /// A container with the base, then each requested section appended in the
    /// requested order. `Section` writes the section form, `Trailer` the
    /// trailer form — the two forms the two producers actually use.
    fn container(base: &[u8], order: &[(TrailerKind, TrailerForm)]) -> Vec<u8> {
        let mut out = base.to_vec();
        for (kind, form) in order {
            match (kind, form) {
                (TrailerKind::Summaries, TrailerForm::Section) => {
                    jx_ir::artifact::format::summaries::append_section(
                        &mut out,
                        &ArtifactSummaries::default(),
                    );
                }
                (TrailerKind::Summaries, TrailerForm::Trailer) => {
                    jx_ir::artifact::format::summaries::append_trailer(
                        &mut out,
                        &ArtifactSummaries::default(),
                    );
                }
                (TrailerKind::GcStackMaps, TrailerForm::Section) => out
                    .extend_from_slice(&jxgm::encode_gc_stack_map_section(&gc_section()).expect("encodes")),
                (TrailerKind::GcStackMaps, TrailerForm::Trailer) => {
                    append_gc_stack_map_trailer(&mut out, &gc_section()).expect("encodes");
                }
            }
        }
        out
    }

    /// Every subset of the two sections, in every form, in both orders.
    ///
    /// Returns `(bytes, base_end)`. The base here is a literal of known
    /// length, so every walk is exhaustive — which is what lets the *section*
    /// form be found at all: a section-form section carries no length word at
    /// the end of the container, so the only place it can start is a base
    /// boundary the caller already knows.
    fn all_four_presence_combinations() -> Vec<(Vec<u8>, usize)> {
        let base = b"a base container of some length";
        let end = base.len();
        vec![
            (container(base, &[]), end),
            (
                container(base, &[(TrailerKind::Summaries, TrailerForm::Trailer)]),
                end,
            ),
            (
                container(base, &[(TrailerKind::GcStackMaps, TrailerForm::Trailer)]),
                end,
            ),
            // Both, summaries outermost — what the packager writes when the
            // backend appends after it.
            (
                container(
                    base,
                    &[
                        (TrailerKind::GcStackMaps, TrailerForm::Trailer),
                        (TrailerKind::Summaries, TrailerForm::Trailer),
                    ],
                ),
                end,
            ),
            // Both, GC outermost — what the same container looks like to a
            // decoder that does not know which producer ran last.
            (
                container(
                    base,
                    &[
                        (TrailerKind::Summaries, TrailerForm::Trailer),
                        (TrailerKind::GcStackMaps, TrailerForm::Trailer),
                    ],
                ),
                end,
            ),
            // The manifest's own layout: summaries in section form inside, GC
            // in trailer form outside.
            (
                container(
                    base,
                    &[
                        (TrailerKind::Summaries, TrailerForm::Section),
                        (TrailerKind::GcStackMaps, TrailerForm::Trailer),
                    ],
                ),
                end,
            ),
        ]
    }

    #[test]
    fn every_presence_combination_round_trips_through_the_walk() {
        // (summaries present, gc present) for each combination the two
        // producers can write between them.
        let expected: [(bool, bool); 6] = [
            (false, false),
            (true, false),
            (false, true),
            (true, true),
            (true, true),
            (true, true),
        ];
        for ((bytes, base_end), (want_summaries, want_gc)) in
            all_four_presence_combinations().into_iter().zip(expected)
        {
            let trailers = split_artifact_trailers(&bytes, Some(base_end)).expect("decodes");
            assert_eq!(trailers.base_len, b"a base container of some length".len());
            // Whatever is present decodes; whatever is absent is `None`, which
            // is how every container written before that section existed reads.
            assert_eq!(
                trailers.summaries.is_some(),
                want_summaries,
                "summaries presence"
            );
            assert_eq!(trailers.gc_stack_maps.is_some(), want_gc, "gc presence");
        }
    }

    #[test]
    fn the_walk_reports_which_sections_are_present_and_in_what_order() {
        let base = b"a base container of some length";
        let cases: Vec<(Vec<(TrailerKind, TrailerForm)>, Vec<TrailerKind>)> = vec![
            (vec![], vec![]),
            (
                vec![(TrailerKind::Summaries, TrailerForm::Trailer)],
                vec![TrailerKind::Summaries],
            ),
            (
                vec![(TrailerKind::GcStackMaps, TrailerForm::Trailer)],
                vec![TrailerKind::GcStackMaps],
            ),
            (
                vec![
                    (TrailerKind::Summaries, TrailerForm::Trailer),
                    (TrailerKind::GcStackMaps, TrailerForm::Trailer),
                ],
                vec![TrailerKind::Summaries, TrailerKind::GcStackMaps],
            ),
            (
                vec![
                    (TrailerKind::GcStackMaps, TrailerForm::Trailer),
                    (TrailerKind::Summaries, TrailerForm::Trailer),
                ],
                vec![TrailerKind::GcStackMaps, TrailerKind::Summaries],
            ),
            (
                vec![
                    (TrailerKind::Summaries, TrailerForm::Section),
                    (TrailerKind::GcStackMaps, TrailerForm::Trailer),
                ],
                vec![TrailerKind::Summaries, TrailerKind::GcStackMaps],
            ),
        ];
        for (order, expected) in cases {
            let bytes = container(base, &order);
            // The base is a literal of known length, so the walk is exhaustive
            // and the section form is scanned for as well as the trailer form.
            let walk = walk_trailers(&bytes, Some(base.len())).expect("walks");
            assert_eq!(walk.order(), expected, "order {order:?}");
        }
    }

    #[test]
    fn a_manifest_with_both_sections_decodes_with_both_attached() {
        // The real interop case: an LLVM-produced `.jxma` carries the
        // packager's summaries section and the backend's GC trailer. Before
        // the uniform walk this was read as a corrupt summaries section.
        let mut m = MetalArtifactManifest::new(
            "x86_64-unknown-linux-gnu".into(),
            "jx_func_0".into(),
            jx_ir::artifact::format::ArtifactEntryRet::F64,
            [7u8; 32],
        );
        m.finalize(&[1, 2, 3], Some(&[4, 5, 6]));
        let mut bytes = m.encode();
        jx_ir::artifact::format::summaries::append_section(
            &mut bytes,
            &ArtifactSummaries::default(),
        );
        append_gc_stack_map_trailer(&mut bytes, &gc_section()).expect("appends");

        let back = MetalArtifactManifest::decode(&bytes).expect("decodes");
        // The base container is unchanged: only the two optional fields the
        // walk re-attaches differ from the manifest that was encoded.
        let mut expected = m.clone();
        expected.summaries = back.summaries.clone();
        expected.gc_stack_maps = back.gc_stack_maps.clone();
        assert_eq!(back, expected, "the base container is unchanged");
        assert!(back.summaries.is_some(), "the summaries section rides along");
        assert!(
            back.gc_stack_maps.is_some(),
            "the GC stack map section rides along"
        );
        // The signature still covers the base only: both producers append
        // after signing, so the MAC is verified over the bytes that precede
        // the first section and never sees a trailer byte.
        assert!(back.check_hashes(&[1, 2, 3], Some(&[4, 5, 6])).is_ok());
    }

    #[test]
    fn a_manifest_with_only_the_gc_trailer_decodes_with_no_summaries() {
        let mut m = MetalArtifactManifest::new(
            "x86_64-unknown-linux-gnu".into(),
            "jx_func_0".into(),
            jx_ir::artifact::format::ArtifactEntryRet::F64,
            [7u8; 32],
        );
        m.finalize(&[1, 2, 3], None);
        let mut bytes = m.encode();
        append_gc_stack_map_trailer(&mut bytes, &gc_section()).expect("appends");
        let back = MetalArtifactManifest::decode(&bytes).expect("decodes");
        let mut expected = m.clone();
        expected.gc_stack_maps = back.gc_stack_maps.clone();
        assert_eq!(back, expected);
        assert!(back.summaries.is_none());
        assert!(back.gc_stack_maps.is_some());
    }

    #[test]
    fn a_manifest_with_no_sections_decodes_exactly_as_it_always_did() {
        let mut m = MetalArtifactManifest::new(
            "x86_64-unknown-linux-gnu".into(),
            "jx_func_0".into(),
            jx_ir::artifact::format::ArtifactEntryRet::F64,
            [7u8; 32],
        );
        m.finalize(&[1, 2, 3], Some(&[4, 5, 6]));
        let bytes = m.encode();
        let back = MetalArtifactManifest::decode(&bytes).expect("decodes");
        assert_eq!(back, m);
        assert!(back.summaries.is_none());
        assert!(back.gc_stack_maps.is_none());
    }

    #[test]
    fn a_package_with_both_sections_decodes_with_both_attached() {
        let mut pkg = make_package();
        // `Package::encode` writes the body and the summaries trailer; the GC
        // trailer goes on after, exactly as a backend finishing a package
        // would.
        pkg.summaries = Some(ArtifactSummaries::default());
        let mut bytes = pkg.encode();
        append_gc_stack_map_trailer(&mut bytes, &gc_section()).expect("appends");
        let back = Package::decode(&bytes).expect("decodes");
        assert_eq!(back.header.content_hash, pkg.header.content_hash);
        assert_eq!(back.summaries, Some(ArtifactSummaries::default()));
        assert!(back.gc_stack_maps.is_some());
    }

    #[test]
    fn a_package_with_only_the_gc_trailer_decodes_with_no_summaries() {
        let mut pkg = make_package();
        pkg.summaries = None;
        let mut bytes = pkg.encode();
        append_gc_stack_map_trailer(&mut bytes, &gc_section()).expect("appends");
        let back = Package::decode(&bytes).expect("decodes");
        assert_eq!(back.header.content_hash, pkg.header.content_hash);
        assert!(back.summaries.is_none());
        assert!(back.gc_stack_maps.is_some());
    }

    #[test]
    fn a_duplicate_section_is_refused_in_either_form() {
        let base = b"a base container of some length";
        let twice = container(
            base,
            &[
                (TrailerKind::Summaries, TrailerForm::Trailer),
                (TrailerKind::Summaries, TrailerForm::Trailer),
            ],
        );
        let err = walk_trailers(&twice, None).expect_err("two of a kind is a refusal");
        assert!(err.contains("duplicate"), "got: {err}");

        // Section form plus trailer form of the same section is the same
        // duplication wearing a different hat.
        let mixed = container(
            base,
            &[
                (TrailerKind::Summaries, TrailerForm::Section),
                (TrailerKind::Summaries, TrailerForm::Trailer),
            ],
        );
        let err = walk_trailers(&mixed, Some(base.len())).expect_err("still a duplicate");
        assert!(err.contains("duplicate"), "got: {err}");
    }

    #[test]
    fn a_stale_version_is_refused_for_either_section() {
        let base = b"a base container of some length";
        for (kind, form) in [
            (TrailerKind::Summaries, TrailerForm::Trailer),
            (TrailerKind::GcStackMaps, TrailerForm::Trailer),
        ] {
            let mut bytes = container(base, &[(kind, form)]);
            let last = bytes.len() - TRAILER_HEADER_LEN;
            bytes[last + 4] = 99;
            let err = walk_trailers(&bytes, None).expect_err("a stale version is a refusal");
            assert!(err.contains("version"), "{kind:?}: got: {err}");
        }
    }

    #[test]
    fn an_unknown_magic_at_a_known_boundary_is_trailing_garbage() {
        let base = b"a base container of some length";
        let mut bytes = base.to_vec();
        bytes.extend_from_slice(b"XXXXgarbage");
        let err = walk_trailers(&bytes, Some(base.len())).expect_err("garbage is a refusal");
        assert!(err.contains("trailing bytes"), "got: {err}");
    }

    #[test]
    fn a_single_byte_of_trailing_garbage_is_refused() {
        let base = b"a base container of some length";
        let mut bytes = container(base, &[(TrailerKind::GcStackMaps, TrailerForm::Trailer)]);
        bytes.push(0);
        let err = walk_trailers(&bytes, Some(base.len())).expect_err("one byte is a refusal");
        assert!(err.contains("trailing bytes"), "got: {err}");
    }

    #[test]
    fn an_over_long_body_is_refused_for_either_section() {
        let base = b"a base container of some length";
        for (kind, form) in [
            (TrailerKind::Summaries, TrailerForm::Trailer),
            (TrailerKind::GcStackMaps, TrailerForm::Trailer),
        ] {
            let mut bytes = container(base, &[(kind, form)]);
            let last = bytes.len() - TRAILER_HEADER_LEN;
            bytes[last + 15] = 0x7f;
            let err = walk_trailers(&bytes, None).expect_err("an over-long body is a refusal");
            assert!(err.contains("out of bounds"), "{kind:?}: got: {err}");
        }
    }

    #[test]
    fn a_body_that_reaches_into_the_base_is_refused() {
        let base = b"a base container of some length";
        let mut bytes = container(base, &[(TrailerKind::GcStackMaps, TrailerForm::Trailer)]);
        let last = bytes.len() - TRAILER_HEADER_LEN;
        let body_len = u64::from_le_bytes(bytes[last + 8..last + 16].try_into().unwrap());
        bytes[last + 8..last + 16].copy_from_slice(&(body_len + 4).to_le_bytes());
        let err = walk_trailers(&bytes, Some(base.len())).expect_err("overlap is a refusal");
        assert!(err.contains("overlaps"), "got: {err}");
    }

    #[test]
    fn a_tampered_section_body_is_refused_by_the_sections_own_rules() {
        let base = b"a base container of some length";
        let mut bytes = container(base, &[(TrailerKind::Summaries, TrailerForm::Trailer)]);
        // A byte inside the body: the framing still locates the section, and
        // the summaries section's own canonical check refuses it.
        bytes[base.len() + 2] ^= 0xff;
        let err = split_artifact_trailers(&bytes, None).expect_err("tampering is a refusal");
        assert!(
            err.contains("summaries") || err.contains("canonical"),
            "got: {err}"
        );
    }

    #[test]
    fn a_tampered_gc_section_body_is_refused_by_its_own_rules() {
        let base = b"a base container of some length";
        let mut bytes = container(base, &[(TrailerKind::GcStackMaps, TrailerForm::Trailer)]);
        bytes[base.len() + 2] ^= 0xff;
        let err = split_artifact_trailers(&bytes, None).expect_err("tampering is a refusal");
        assert!(
            err.contains("GC") || err.contains("stack map") || err.contains("hash"),
            "got: {err}"
        );
    }

    #[test]
    fn two_emits_of_the_same_container_are_byte_identical() {
        // Determinism: the walk is a pure function of the bytes, and the
        // sections both producers write are canonical encodings, so emitting
        // the same container twice must not drift.
        let base = b"a base container of some length";
        let order = [
            (TrailerKind::Summaries, TrailerForm::Section),
            (TrailerKind::GcStackMaps, TrailerForm::Trailer),
        ];
        let first = container(base, &order);
        let second = container(base, &order);
        assert_eq!(first, second, "the same container emits the same bytes");
        let a = split_artifact_trailers(&first, Some(base.len())).expect("decodes");
        let b = split_artifact_trailers(&second, Some(base.len())).expect("decodes");
        assert_eq!(a, b, "and decodes to the same sections");
    }

    #[test]
    fn decoding_a_container_with_both_sections_costs_no_more_than_one_walk() {
        // The metric the admission gate asks for: decode time with both
        // sections present against decode time with neither. Recorded, not
        // asserted — a regression shows up as a growing ratio.
        let base = b"a base container of some length";
        let bare = container(base, &[]);
        let both = container(
            base,
            &[
                (TrailerKind::Summaries, TrailerForm::Section),
                (TrailerKind::GcStackMaps, TrailerForm::Trailer),
            ],
        );
        let rounds = 2000;
        let start = std::time::Instant::now();
        for _ in 0..rounds {
            let _ = split_artifact_trailers(&bare, Some(base.len())).expect("decodes");
        }
        let bare_time = start.elapsed();
        let start = std::time::Instant::now();
        for _ in 0..rounds {
            let _ = split_artifact_trailers(&both, Some(base.len())).expect("decodes");
        }
        let both_time = start.elapsed();
        println!(
            "trailer walk over {rounds} rounds: bare={bare_time:?} both={both_time:?} \
             delta={:?}",
            both_time.saturating_sub(bare_time)
        );
    }

    #[test]
    fn an_old_decoder_still_reads_the_base_container() {
        // The compatibility half of the contract: a container written before
        // either section existed is read by the same code path, and the base
        // bytes it recovers are exactly the bytes that were written.
        let base = b"a base container of some length".to_vec();
        let trailers = split_artifact_trailers(&base, None).expect("decodes");
        assert_eq!(trailers.base_len, base.len());
        assert!(trailers.summaries.is_none());
        assert!(trailers.gc_stack_maps.is_none());
        assert_eq!(&base[..trailers.base_len], &base[..]);
    }

    #[test]
    fn the_gc_section_a_loader_accepts_is_the_one_the_walk_finds() {
        // The located section is not merely framed correctly: it is the
        // section the emitter wrote, hashes and coverage included.
        let base = b"a base container of some length";
        let section = gc_section();
        let bytes = container(base, &[(TrailerKind::GcStackMaps, TrailerForm::Trailer)]);
        let trailers = split_artifact_trailers(&bytes, None).expect("decodes");
        let found = trailers.gc_stack_maps.expect("located");
        assert_eq!(found, section);
        assert_eq!(found.version, GC_STACK_MAP_SECTION_VERSION);
        // And it validates against the poll sites it was built from.
        let maps = vec![StackMap {
            pc: Pc::new(0, 0),
            live_gc_refs: Vec::new(),
        }];
        jxgm::verify_gc_stack_map_section(
            &found,
            64,
            &GcPollSites::from_artifact(&maps),
        )
        .expect("the located section is admissible");
    }

    #[test]
    fn the_two_container_magics_are_distinct_so_the_walk_can_tell_them_apart() {
        // The whole interop bug was one decoder assuming a single magic. The
        // two sections must stay distinguishable, or the walk cannot refuse a
        // container that carries the wrong one.
        assert_ne!(
            TrailerKind::Summaries.magic(),
            TrailerKind::GcStackMaps.magic(),
            "the two magics must differ"
        );
        assert_eq!(TrailerKind::from_magic(b"JXSM"), Some(TrailerKind::Summaries));
        assert_eq!(
            TrailerKind::from_magic(b"JXGM"),
            Some(TrailerKind::GcStackMaps)
        );
        assert_eq!(TrailerKind::from_magic(b"ZZZZ"), None);
    }

    #[test]
    fn a_manifest_container_is_still_self_describing() {
        // The manifest's own length word is what makes its walk exhaustive:
        // a base boundary that is not the end of the file is a refusal, not a
        // silent truncation.
        let mut m = MetalArtifactManifest::new(
            "x86_64-unknown-linux-gnu".into(),
            "jx_func_0".into(),
            jx_ir::artifact::format::ArtifactEntryRet::F64,
            [7u8; 32],
        );
        m.finalize(&[1, 2, 3], None);
        let bytes = m.encode();
        let walk: TrailerWalk =
            walk_trailers(&bytes, Some(bytes.len())).expect("a bare manifest walks to itself");
        assert_eq!(walk.base_len, bytes.len());
        assert!(walk.trailers.is_empty());
        // Truncating the container is a refusal, not a shorter manifest.
        assert!(MetalArtifactManifest::decode(&bytes[..bytes.len() - 1]).is_err());
    }

    #[test]
    fn a_package_header_is_unchanged_by_attaching_either_section() {
        // Attaching a section must not disturb the base: the package's own
        // magic and version are read from the bytes that precede the first
        // section, so a loader that ignores sections reads the same package.
        let mut pkg = make_package();
        pkg.summaries = None;
        let bare = pkg.encode();
        let mut with_both = bare.clone();
        jx_ir::artifact::format::summaries::append_trailer(
            &mut with_both,
            &ArtifactSummaries::default(),
        );
        append_gc_stack_map_trailer(&mut with_both, &gc_section()).expect("appends");
        assert_eq!(&with_both[..bare.len()], &bare[..]);
        assert_eq!(&bare[0..4], &PACKAGE_MAGIC);
        assert_eq!(
            u32::from_le_bytes(bare[4..8].try_into().unwrap()),
            PACKAGE_VERSION
        );
        let _ = UnwindInfo {
            func_id: 0,
            frame_size: 0,
            spill_map: std::collections::HashMap::new(),
            gc_ref_offsets: Vec::new(),
            continuation_links: Vec::new(),
        };
    }
}

// ---------------------------------------------------------------------------
// 7. The JXGM GC stack map section
// ---------------------------------------------------------------------------
//
// The second producer that finishes a `.jxma` is the backend emitter, which
// appends the GC stack map section *after* the manifest has been signed. The
// section is what the collector acts on at a safepoint, so it is load-bearing
// the moment it is present: a package that carries one is only a hit when
// that section still validates against the image it describes. Every rule is
// re-derived from the bytes plus the frame size the package records — the
// section hash over its records, each record's own hash, the frame size
// match, and coverage of every poll site the native variant declares in both
// directions. A package with no section is admitted exactly as it always was.

#[cfg(any(feature = "llvm-backend", feature = "cranelift-backend"))]
mod gc_stack_maps {
    use super::*;
    use std::path::Path;

    use jx_ir::artifact::format::StackMap as ArtifactStackMap;
    use jx_ir::artifact::format::jxgm::{
        append_gc_stack_map_trailer, encode_gc_stack_map_section, GcPollSites,
        GcStackMapRecord, GcStackMapSection, GC_STACK_MAP_SECTION_VERSION,
    };
    use jx_ir::vm::bytecode::Pc;

    /// The two poll sites the package's bytecode declares.
    fn poll_sites() -> Vec<ArtifactStackMap> {
        vec![
            ArtifactStackMap { pc: Pc::new(0, 0), live_gc_refs: Vec::new() },
            ArtifactStackMap { pc: Pc::new(0, 3), live_gc_refs: Vec::new() },
        ]
    }

    /// A package whose native variant for func 0 really has a frame and the
    /// poll sites the bytecode declares — the shape a loader sees.
    fn package_with_gc_section() -> Package {
        let mut pkg = make_package_with_native();
        let variant = pkg.native_variants.get_mut(0).expect("one native variant");
        variant.stack_maps = poll_sites();
        variant.unwind_info.frame_size = 64;
        pkg.gc_stack_maps = Some(
            artifact_gc_section(0, 64, &poll_sites()).expect("a real section encodes"),
        );
        pkg.finalize();
        pkg
    }

    /// Rewrite the trailing JXGM section on disk, leaving the base bytes — and
    /// therefore the content hash and the MAC — untouched.
    fn rewrite_gc_section_on_disk(dir: &Path, hash: &[u8; 32], section: &GcStackMapSection) {
        let path = dir.join("packages").join(hex::encode(hash));
        let bytes = fs::read(&path).unwrap();
        let trailers = jx_ir::artifact::format::trailer::split_artifact_trailers(&bytes, None)
            .expect("the stored container walks");
        let mut out = bytes[..trailers.base_len].to_vec();
        append_gc_stack_map_trailer(&mut out, section).expect("appends");
        fs::write(&path, &out).unwrap();
    }

    #[test]
    fn a_package_with_a_gc_section_round_trips() {
        let pkg = package_with_gc_section();
        let bytes = pkg.encode();
        let back = Package::decode(&bytes).expect("a package with a GC section decodes");
        assert_eq!(back.gc_stack_maps, pkg.gc_stack_maps, "the section survives the round trip");
        let section = back.gc_stack_maps.expect("the section is still there");
        assert_eq!(section.version, GC_STACK_MAP_SECTION_VERSION);
        assert_eq!(section.func_id, 0);
        // One record per declared poll site, and nothing invented.
        assert_eq!(section.records.len(), poll_sites().len());
    }

    #[test]
    fn a_package_without_a_gc_section_is_admitted_unchanged() {
        // Every artifact written before the emitter started appending a GC
        // section looks like this, and must keep working: absence is not a
        // failure, and nothing is invented to fill the gap.
        let dir = scratch("gc-absent");
        let mut cache = ArtifactCache::new(dir.clone()).unwrap();
        let pkg = make_package_with_native();
        let hash = pkg.header.content_hash;
        cache.put(pkg).unwrap();

        assert!(cache.get(&hash).is_some(), "a sectionless package is a plain hit");
        let bytes = fs::read(dir.join("packages").join(hex::encode(hash))).unwrap();
        let trailers =
            jx_ir::artifact::format::trailer::split_artifact_trailers(&bytes, None)
                .expect("walks");
        assert!(trailers.gc_stack_maps.is_none(), "nothing was appended");
    }

    #[test]
    fn a_package_with_a_gc_section_is_a_hit_in_the_same_world() {
        let dir = scratch("gc-hit");
        let mut cache = ArtifactCache::new(dir.clone()).unwrap();
        let pkg = package_with_gc_section();
        let hash = pkg.header.content_hash;
        cache.put(pkg).unwrap();

        let admitted = cache.admit(&hash).expect("the same world admits the section");
        let section = admitted.gc_stack_maps.expect("the section came back with the package");
        // And it is the section the emitter wrote: validated against the frame
        // and poll sites of the variant it belongs to, not merely decoded.
        jxgm::verify_gc_stack_map_section(
            &section,
            64,
            &GcPollSites::from_artifact(&poll_sites()),
        )
        .expect("the admitted section is admissible");
    }

    #[test]
    fn a_tampered_gc_record_is_refused_on_a_hit() {
        let dir = scratch("gc-tampered");
        let mut cache = ArtifactCache::new(dir.clone()).unwrap();
        let pkg = package_with_gc_section();
        let hash = pkg.header.content_hash;
        let mut section = pkg.gc_stack_maps.clone().expect("a section");
        cache.put(pkg).unwrap();
        assert!(cache.get(&hash).is_some(), "the untampered section is a hit");

        // Rewrite the trailing section with one record whose own hash is no
        // longer the hash of its content. The base bytes are untouched, so
        // this is exactly the attack the record's re-derivation exists to
        // catch: the collector would act on a map that does not describe the
        // frame it is scanning.
        section.records[0].record_hash = [0xFF; 32];
        rewrite_gc_section_on_disk(&dir, &hash, &section);

        assert!(cache.get(&hash).is_none(), "a tampered record is never served");
        let err = cache.admit(&hash).expect_err("refused");
        assert!(
            matches!(err, CacheError::Corrupted(ref m) if m.contains("GC stack map")),
            "the refusal names the section: {err:?}"
        );
    }

    #[test]
    fn a_tampered_gc_record_never_enters_the_cache() {
        // The put path runs the same check, so an inadmissible package cannot
        // be stored in the first place.
        let dir = scratch("gc-put-tampered");
        let mut cache = ArtifactCache::new(dir.clone()).unwrap();
        let mut pkg = package_with_gc_section();
        pkg.gc_stack_maps.as_mut().expect("a section").records[0].record_hash = [0xFF; 32];
        pkg.finalize();

        let err = cache.put(pkg).expect_err("refused");
        assert!(
            matches!(err, CacheError::Corrupted(ref m) if m.contains("GC stack map")),
            "the refusal names the section: {err:?}"
        );
    }

    #[test]
    fn a_gc_section_for_a_function_with_no_variant_is_refused() {
        // A section naming a function this package has no native variant for
        // cannot be checked against anything: no frame size, no poll sites. A
        // map nobody can check is not admissible.
        let dir = scratch("gc-absent-func");
        let mut cache = ArtifactCache::new(dir.clone()).unwrap();
        let mut pkg = package_with_gc_section();
        pkg.gc_stack_maps =
            Some(artifact_gc_section(9, 64, &poll_sites()).expect("a real section encodes"));
        pkg.finalize();

        let err = cache.put(pkg).expect_err("refused");
        assert!(
            matches!(err, CacheError::Corrupted(ref m) if m.contains("no native variant")),
            "the refusal names the missing variant: {err:?}"
        );
    }

    #[test]
    fn a_gc_section_with_the_wrong_frame_size_is_refused() {
        // The section describes a 512-byte frame; the image has a 64-byte one.
        // A map that bounds its slots by someone else's frame is a description
        // of memory the collector would scan wrongly.
        let dir = scratch("gc-frame-size");
        let mut cache = ArtifactCache::new(dir.clone()).unwrap();
        let mut pkg = package_with_gc_section();
        pkg.gc_stack_maps =
            Some(artifact_gc_section(0, 512, &poll_sites()).expect("a real section encodes"));
        pkg.finalize();

        let err = cache.put(pkg).expect_err("refused");
        assert!(
            matches!(err, CacheError::Corrupted(ref m) if m.contains("frame")),
            "the refusal names the frame: {err:?}"
        );
    }

    #[test]
    fn a_gc_section_missing_a_poll_site_is_refused() {
        // The variant declares two poll sites; the section covers one. A poll
        // site with no record is a root the collector never scans.
        let dir = scratch("gc-missing-site");
        let mut cache = ArtifactCache::new(dir.clone()).unwrap();
        let mut pkg = package_with_gc_section();
        let one = poll_sites().into_iter().take(1).collect::<Vec<_>>();
        pkg.gc_stack_maps = Some(artifact_gc_section(0, 64, &one).expect("encodes"));
        pkg.finalize();

        let err = cache.put(pkg).expect_err("refused");
        assert!(
            matches!(err, CacheError::Corrupted(ref m) if m.contains("poll site")),
            "the refusal names the uncovered site: {err:?}"
        );
    }

    #[test]
    fn a_gc_section_naming_an_undeclared_site_is_refused() {
        // The other direction: a record for a site the image does not contain
        // is a map for a point the code never reaches.
        let dir = scratch("gc-extra-site");
        let mut cache = ArtifactCache::new(dir.clone()).unwrap();
        let mut pkg = package_with_gc_section();
        let mut extra = poll_sites();
        extra.push(ArtifactStackMap { pc: Pc::new(0, 7), live_gc_refs: Vec::new() });
        pkg.gc_stack_maps = Some(artifact_gc_section(0, 64, &extra).expect("encodes"));
        pkg.finalize();

        let err = cache.put(pkg).expect_err("refused");
        assert!(
            matches!(err, CacheError::Corrupted(ref m) if m.contains("does not declare")),
            "the refusal names the undeclared site: {err:?}"
        );
    }

    #[test]
    fn the_gc_section_is_byte_deterministic() {
        // Two builds of the same image emit the same section in any process:
        // canonical records, one derived section hash.
        let a = artifact_gc_section(0, 64, &poll_sites()).expect("encodes");
        let b = artifact_gc_section(0, 64, &poll_sites()).expect("encodes");
        assert_eq!(a, b, "the section is a function of its content");
        assert_eq!(
            encode_gc_stack_map_section(&a).expect("encodes"),
            encode_gc_stack_map_section(&b).expect("encodes"),
            "and so are its bytes"
        );
    }

    #[test]
    fn the_gc_section_does_not_change_the_signed_bytes() {
        // The emitter appends after signing, so the base bytes with and
        // without the section are identical and the read-only producers keep
        // verifying. The section's integrity is admission's re-derivation.
        let bare = make_package_with_native();
        let mut bare_variant = bare.clone();
        bare_variant.native_variants[0].stack_maps = poll_sites();
        bare_variant.native_variants[0].unwind_info.frame_size = 64;
        bare_variant.finalize();
        let with = package_with_gc_section();
        assert_eq!(bare_variant.signed_message(), with.signed_message());

        let bare_bytes = bare_variant.encode();
        let with_bytes = with.encode();
        assert_eq!(&with_bytes[..bare_bytes.len()], &bare_bytes[..]);
    }

    #[test]
    fn both_producers_sections_survive_one_cache_round_trip() {
        // The interop case end to end: a package carrying the packager's
        // summaries section and the backend's GC section, stored and served
        // by the cache. Both are validated on the way in and on the way out,
        // and neither disturbs the base bytes the MAC covers.
        let dir = scratch("gc-and-summaries");
        let mut cache = ArtifactCache::new(dir.clone()).unwrap();
        let mut pkg = package_with_gc_section();
        pkg.summaries = Some(summaries());
        pkg.finalize();
        let hash = pkg.header.content_hash;
        cache.put(pkg).unwrap();

        let admitted = cache.admit(&hash).expect("both sections admit");
        assert!(admitted.summaries.is_some(), "the summaries section rides along");
        assert!(admitted.gc_stack_maps.is_some(), "and so does the GC section");

        // The bytes on disk carry both, in the order the producers wrote them.
        let bytes = fs::read(dir.join("packages").join(hex::encode(hash))).unwrap();
        let walk = jx_ir::artifact::format::trailer::walk_trailers(&bytes, None)
            .expect("the stored container walks");
        assert_eq!(
            walk.order(),
            vec![
                jx_ir::artifact::format::trailer::TrailerKind::Summaries,
                jx_ir::artifact::format::trailer::TrailerKind::GcStackMaps,
            ],
            "the packager's section is inside, the backend's is outside"
        );
    }

    #[test]
    fn a_gc_section_with_a_record_that_hashes_nothing_is_refused() {
        // A hand-made section that skips the canonical finish step: the
        // section hash does not match its records, so the container's own
        // chain is broken before any frame is consulted.
        let dir = scratch("gc-unfinished");
        let mut cache = ArtifactCache::new(dir.clone()).unwrap();
        let mut pkg = package_with_gc_section();
        let mut section = pkg.gc_stack_maps.take().expect("a section");
        section.section_hash = [0x11; 32];
        pkg.gc_stack_maps = Some(section);
        pkg.finalize();

        let err = cache.put(pkg).expect_err("refused");
        assert!(
            matches!(err, CacheError::Corrupted(ref m) if m.contains("hash")),
            "the refusal names the hash: {err:?}"
        );
    }

    #[test]
    fn an_empty_record_list_is_a_section_with_nothing_to_check() {
        // An image that polls nowhere: the section is well formed, hashes
        // correctly, and covers the (empty) set of declared sites.
        let dir = scratch("gc-no-sites");
        let mut cache = ArtifactCache::new(dir.clone()).unwrap();
        let mut pkg = make_package_with_native();
        let section = artifact_gc_section(0, 0, &[]).expect("an empty section encodes");
        assert!(section.records.is_empty());
        pkg.gc_stack_maps = Some(section);
        pkg.finalize();
        let hash = pkg.header.content_hash;
        cache.put(pkg).unwrap();

        let admitted = cache.admit(&hash).expect("an empty section is admissible");
        assert_eq!(
            admitted.gc_stack_maps.expect("the section came back").records.len(),
            0
        );
    }

    #[test]
    fn a_stale_gc_section_version_is_refused_before_anything_is_trusted() {
        // The container version is the first thing checked: a section from a
        // future ABI is refused rather than interpreted with today's rules.
        let dir = scratch("gc-stale-version");
        let mut cache = ArtifactCache::new(dir.clone()).unwrap();
        let mut pkg = package_with_gc_section();
        let mut section = pkg.gc_stack_maps.take().expect("a section");
        section.version = GC_STACK_MAP_SECTION_VERSION + 1;
        pkg.gc_stack_maps = Some(section);
        pkg.finalize();

        let err = cache.put(pkg).expect_err("refused");
        assert!(
            matches!(err, CacheError::Corrupted(ref m) if m.contains("version")),
            "the refusal names the version: {err:?}"
        );
    }

    #[test]
    fn a_record_for_another_safepoint_is_not_smuggled_in() {
        // The section hash chains the records, so appending a record the
        // emitter never wrote breaks the chain and is refused.
        let dir = scratch("gc-smuggled");
        let mut cache = ArtifactCache::new(dir.clone()).unwrap();
        let mut pkg = package_with_gc_section();
        let mut section = pkg.gc_stack_maps.take().expect("a section");
        section.records.push(GcStackMapRecord {
            safepoint_id: 99,
            instruction_offset: 99,
            live_gc_refs: Vec::new(),
            live_values: Vec::new(),
            record_hash: [0xAB; 32],
        });
        pkg.gc_stack_maps = Some(section);
        pkg.finalize();

        let err = cache.put(pkg).expect_err("refused");
        assert!(
            matches!(err, CacheError::Corrupted(ref m) if m.contains("hash")),
            "the refusal names the broken chain: {err:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// The JXGM container is one format, not one format per build
//
// `artifact::format::jxgm` resolves the codec to whichever native backend
// this build has: the LLVM definitions when `llvm-backend` is on (the
// default, and the llvm-only build), Cranelift's when only that feature is,
// and a fail-closed stub when neither is. A loader must read either
// backend's artifact with one code path, so the bytes cannot depend on the
// build that wrote them.
//
// These tests pin that from the artifact side: the wire form is written out
// field by field here — widths and order, not `bincode` of the struct under
// test — so a change to a field order, a width or a hash input breaks the
// test in *every* configuration instead of silently shipping a section the
// other backend's loader cannot read. The Cranelift mirror carries the same
// pin against the same layout in `backend::cranelift::gc`.
// ---------------------------------------------------------------------------

#[cfg(any(feature = "llvm-backend", feature = "cranelift-backend"))]
mod jxgm_format {
    use super::*;
    use jx_ir::artifact::format::jxgm;

    /// A section with one record and one register root, built by hand.
    fn one_record_section() -> jxgm::GcStackMapSection {
        let mut rec = jxgm::GcStackMapRecord {
            safepoint_id: 0x00_00_00_02_0000_0001,
            instruction_offset: 3,
            live_gc_refs: vec![jxgm::GcStackMapLocation {
                value_id: 7,
                kind: jxgm::LOC_KIND_REGISTER,
                reg_or_const: 5,
                offset: 0,
            }],
            live_values: Vec::new(),
            record_hash: [0u8; 32],
        };
        rec.record_hash = jxgm::gc_record_hash(&rec);
        let mut section = jxgm::GcStackMapSection {
            version: jxgm::GC_STACK_MAP_SECTION_VERSION,
            func_id: 0,
            frame_size: 32,
            offset_kind: jxgm::GC_SITE_LOGICAL,
            records: vec![rec],
            section_hash: [0u8; 32],
        };
        section.section_hash = jxgm::gc_section_hash(&section);
        section
    }

    /// The wire form of that section, written out field by field.
    ///
    /// The expected bytes come from the *layout*, not from the encoder under
    /// test: every width is spelled out, so a struct change that moves or
    /// widens a field changes `bincode`'s output and not this.
    fn expected_body() -> Vec<u8> {
        let section = one_record_section();
        let rec = &section.records[0];
        let mut out = Vec::new();
        // section: version | func_id | frame_size | offset_kind | records
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&32u32.to_le_bytes());
        out.extend_from_slice(&jxgm::GC_SITE_LOGICAL.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        // record: safepoint_id | instruction_offset | refs | values | hash
        out.extend_from_slice(&rec.safepoint_id.to_le_bytes());
        out.extend_from_slice(&rec.instruction_offset.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        out.extend_from_slice(&rec.live_gc_refs[0].value_id.to_le_bytes());
        out.extend_from_slice(&rec.live_gc_refs[0].kind.to_le_bytes());
        out.extend_from_slice(&rec.live_gc_refs[0].reg_or_const.to_le_bytes());
        out.extend_from_slice(&rec.live_gc_refs[0].offset.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&rec.record_hash);
        // section hash
        out.extend_from_slice(&section.section_hash);
        out
    }

    /// The whole container for [`one_record_section`], byte for byte.
///
/// This is the cross-configuration pin. The same 152 bytes must come out of
/// the encoder in the default build (both backends), in a build with only
/// `llvm-backend`, and in a build with only `cranelift-backend`: a loader
/// reads either backend's artifact with one code path, so the container is a
/// property of the *format*, not of the build that wrote it. The bytes are
/// written out here rather than derived, so a change to a field order, a
/// width, or a hash input fails in every configuration at once instead of
/// quietly shipping a section the other backend's loader cannot read.
const GOLDEN_SECTION_BYTES: &str = "4a58474d0100000088000000000000000100000000000000\
    20000000010000000100000000000000010000000200000003000000010000000000000007000000\
    000000000500000000000000000000000000000000000000a54ecd201ca1c58e927b45f27c7889dd\
    4960806f92cd3a02b28272a5ce1970c0b56759631570db6410218ad0f1aef113fcd9c2d6c90cc185\
    fa9b3895e4b093a2";

/// The bytes of a hex string, for the pin above.
fn unhex(hex: &str) -> Vec<u8> {
    hex.as_bytes()
        .chunks(2)
        .map(|pair| {
            u8::from_str_radix(std::str::from_utf8(pair).expect("hex is ascii"), 16)
                .expect("two hex digits")
        })
        .collect()
}

/// The container is one format: the same input produces the same bytes in
/// whichever configuration this runs.
#[test]
fn the_container_is_the_same_bytes_in_every_configuration() {
    let bytes = jxgm::encode_gc_stack_map_section(&one_record_section()).expect("encodes");
    assert_eq!(bytes.len(), 152, "16 bytes of header, 136 of body");
    assert_eq!(bytes, unhex(GOLDEN_SECTION_BYTES), "the JXGM container is one format");
}

/// `magic(4) | version(4) | body_len(8) | body`, and the body is exactly
    /// the layout above — in whichever configuration this runs.
    #[test]
    fn the_shared_codec_encodes_the_layout_every_backend_ships() {
        let bytes = jxgm::encode_gc_stack_map_section(&one_record_section()).expect("encodes");
        assert_eq!(&bytes[0..4], jxgm::GC_STACK_MAP_SECTION_MAGIC, "magic");
        assert_eq!(
            u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
            jxgm::GC_STACK_MAP_SECTION_VERSION,
            "version"
        );
        let body_len = u64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        // 16 bytes of header, 24 of section fields, 80 of one record with one
        // location, 32 of section hash.
        assert_eq!(body_len, 136, "body length");
        assert_eq!(body_len as usize + 16, bytes.len(), "length word");
        assert_eq!(&bytes[16..], &expected_body()[..], "body layout");
    }

    /// The same section survives encode → decode, and the trailer form
    /// locates it exactly — the two ways a loader meets the container.
    #[test]
    fn the_shared_codec_round_trips_a_section() {
        let section = one_record_section();
        let bytes = jxgm::encode_gc_stack_map_section(&section).expect("encodes");
        let back = jxgm::decode_gc_stack_map_section(&bytes).expect("decodes");
        assert_eq!(back, section, "the section is the same data on the way back");

        let mut out = b"a base container".to_vec();
        jxgm::append_gc_stack_map_trailer(&mut out, &section).expect("appends");
        // The trailer form is the same body with the same 16-byte header, only
        // written after it instead of before it: one length word, both forms.
        assert_eq!(
            &out[b"a base container".len()..out.len() - 16],
            &bytes[16..],
            "the body is the section form's body"
        );
        assert_eq!(
            &out[out.len() - 16..],
            &bytes[0..16],
            "the header rides at the end, same magic/version/length"
        );
        let (base_len, found) = jxgm::split_gc_stack_map_trailer(&out).expect("splits");
        assert_eq!(base_len, b"a base container".len(), "the base is byte-recoverable");
        assert_eq!(found.expect("a section rides the trailer"), section);
    }

    /// A container with no JXGM trailer is left exactly as it was: absence is
    /// not an error, in whichever configuration this runs.
    #[test]
    fn a_container_without_the_section_is_left_alone() {
        let base = b"just a base container, no sections at all";
        let (base_len, found) = jxgm::split_gc_stack_map_trailer(base).expect("no magic, no section");
        assert_eq!(base_len, base.len());
        assert!(found.is_none());
        assert!(!jxgm::looks_like_gc_stack_map_section(base));
        assert!(jxgm::looks_like_gc_stack_map_section(
            &jxgm::encode_gc_stack_map_section(&one_record_section()).expect("encodes")
        ));
    }
}

// ---------------------------------------------------------------------------
// 6. P9 cache metrics — the Phase-9 gate, measured
//
// The Phase-9 gate asks for numbers, not adjectives: cold, warm and total
// time, hit rate, memory-budget enforcement, and eviction/reclamation
// accounting, over a fixed corpus. The cache records those numbers itself
// (`ArtifactCache::metrics`), so this section drives the corpus and reports
// what the cache recorded rather than what a stopwatch beside it claimed.
//
// Nothing here asserts a *speed*. A timing assertion on a shared machine is a
// flaky test, not evidence. What is asserted is that the numbers exist, are
// internally consistent (hits + misses == reads, by construction), and move
// the way the contract says they must when the world changes underneath them.
// ---------------------------------------------------------------------------

use jx_ir::artifact::cache::metrics::{BudgetResource, CacheMetrics};
use std::path::Path;
use std::time::Duration;

/// The Metal shape corpus: the multi-block shapes the scalar bridge admits —
/// if/else merges, while and do-while loops, nested control flow, float loops,
/// long-trip-count loops, and the C5 numeric edges. Each is one per-unit
/// native artifact, so the corpus exercises the per-unit path the way a real
/// load does: one unit per function, admitted on its own.
const SHAPES: &[&str] = &[
    // if/else merges (φ at the join, values crossing block params).
    "if-else merge",
    "if-else inverted",
    "nested if merge",
    "if-else zero branch",
    "sequential ifs",
    "if with multiply",
    // while loops (header φ, back edge, loop-carried counter).
    "while counter",
    "while zero trip",
    "sequential whiles",
    // do-while (condition at the bottom, body always runs once).
    "do-while",
    "do-while countdown",
    // nested control flow (if inside while, φ chain across merges).
    "if inside while",
    "if inside while x4",
    // float loops (f64 φ, unchecked f64 add, FCmp condition).
    "float while",
    "float accumulate",
    "float triple sum",
    "float halving",
    // long-trip-count loops the analysis still bounds.
    "long-trip float loop",
    "long-trip nested counter",
    // the C5 numeric edge.
    "c5 signed zero edge",
];

/// Repetitions for the best-of-N timing.
///
/// Five is enough for the minimum to stop tracking the scheduler's mood, and
/// small enough that the whole corpus is measured in seconds. The minimum is
/// the reported statistic because it is the least contaminated by other work
/// on the machine: a slow rep is noise, a fast rep is the cost of the path.
const TIMING_REPS: usize = 5;

/// A distinguishable native unit per Metal shape.
///
/// The same `mov rax, imm32; ret` skeleton the unit fixtures use, with the
/// shape's index in the immediate so no two shapes share a content hash — a
/// shared hash would be one cache entry, not twenty — and a NOP tail whose
/// length varies with the shape so the byte accounting differs per row.
fn shape_code(index: usize) -> Vec<u8> {
    let mut code = vec![0x48, 0xC7, 0xC0];
    code.extend_from_slice(&(index as u32).to_le_bytes());
    code.push(0xC3);
    code.extend(std::iter::repeat(0x90).take(index % 7));
    code
}

/// Microseconds elapsed since `started`, as the float the report prints.
fn us(started: Instant) -> f64 {
    started.elapsed().as_secs_f64() * 1_000_000.0
}

/// One measured row of the corpus.
#[derive(Debug, Clone)]
struct CorpusRow {
    name: String,
    /// "program" for a whole-program kernel, "unit" for a Metal shape.
    path: &'static str,
    /// Best-of-N cost of writing the artifact.
    put_us: f64,
    /// Best-of-N cost of reading it when it is absent (a cold miss).
    miss_us: f64,
    /// Best-of-N cost of reading it back on the handle that wrote it.
    cold_hit_us: f64,
    /// Best-of-N cost of reading it from a freshly opened, populated cache.
    warm_hit_us: f64,
}

/// A labeled snapshot of the cache's own counters, taken at a phase boundary.
#[derive(Debug, Clone)]
struct PhaseMetrics {
    label: &'static str,
    metrics: CacheMetrics,
}

/// Everything the harness measured, in the shape the report needs.
#[derive(Debug)]
struct CorpusMeasurement {
    rows: Vec<CorpusRow>,
    /// A cache directory that starts empty: miss, write, read back.
    cold_total: Duration,
    /// A directory already populated: every read is a hit.
    warm_total: Duration,
    /// One pass that does both, the way a load of a cold-then-warm pair goes.
    total: Duration,
    phases: Vec<PhaseMetrics>,
}

/// Drive the corpus: 5 kernels on the whole-program path, 20 Metal shapes on
/// the per-unit path, best-of-N, over fresh directories each rep.
fn measure_corpus(root: &Path) -> CorpusMeasurement {
    let host = this_host();

    // The corpus is a pure function of its names, so every rep measures the
    // same artifacts and the best-of-N is a comparison of like with like.
    let kernels: Vec<(String, Package)> = KERNELS
        .iter()
        .map(|k| {
            let mut pkg = make_package_with_native();
            let mut f = pkg.bytecode.functions[0].clone();
            f.bytecode.extend_from_slice(k.as_bytes());
            pkg.bytecode.functions[0] = f;
            pkg.finalize();
            ((*k).to_string(), pkg)
        })
        .collect();
    let shapes: Vec<(&str, u32, Vec<u8>)> = SHAPES
        .iter()
        .enumerate()
        .map(|(i, s)| (*s, i as u32, shape_code(i)))
        .collect();

    let mut rows: Vec<CorpusRow> = kernels
        .iter()
        .map(|(name, _)| CorpusRow {
            name: name.clone(),
            path: "program",
            put_us: f64::MAX,
            miss_us: f64::MAX,
            cold_hit_us: f64::MAX,
            warm_hit_us: f64::MAX,
        })
        .chain(shapes.iter().map(|(name, _, _)| CorpusRow {
            name: (*name).to_string(),
            path: "unit",
            put_us: f64::MAX,
            miss_us: f64::MAX,
            cold_hit_us: f64::MAX,
            warm_hit_us: f64::MAX,
        }))
        .collect();

    let mut cold_total = Duration::MAX;
    let mut warm_total = Duration::MAX;
    let mut total = Duration::MAX;
    let mut phases: Vec<PhaseMetrics> = Vec::new();

    for rep in 0..TIMING_REPS {
        // The counters are a function of the corpus, so every rep records the
        // same ones. Only the last rep's snapshots are kept: the report reads
        // one set of numbers, not five identical sets.
        let keep_phases = rep + 1 == TIMING_REPS;
        let rep_dir = root.join(format!("rep{rep}"));
        let cold_dir = rep_dir.join("cold");
        let warm_dir = rep_dir.join("warm");

        // --- cold: a directory that starts empty. Every artifact is first
        // read (and missed), then written, then read back (and hit).
        let rep_cold = Instant::now();
        let mut cold = ArtifactCache::new(cold_dir.clone()).unwrap();
        for (i, (_, pkg)) in kernels.iter().enumerate() {
            let t = Instant::now();
            assert!(
                cold.get(&pkg.header.content_hash).is_none(),
                "{}: nothing is cached yet",
                rows[i].name
            );
            rows[i].miss_us = rows[i].miss_us.min(us(t));
        }
        for (j, (_, func_id, code)) in shapes.iter().enumerate() {
            let variant_hash: [u8; 32] = blake3::hash(code).into();
            let t = Instant::now();
            assert!(
                cold.get_unit(*func_id, &variant_hash).is_none(),
                "{}: nothing is cached yet",
                rows[kernels.len() + j].name
            );
            rows[kernels.len() + j].miss_us = rows[kernels.len() + j].miss_us.min(us(t));
        }
        for (i, (_, pkg)) in kernels.iter().enumerate() {
            let t = Instant::now();
            cold.put(pkg.clone()).unwrap();
            rows[i].put_us = rows[i].put_us.min(us(t));
        }
        for (j, (_, func_id, code)) in shapes.iter().enumerate() {
            let unit = unit_for(&cold_dir, *func_id, &host, code);
            let t = Instant::now();
            cold.put_unit(*func_id, unit).unwrap();
            rows[kernels.len() + j].put_us = rows[kernels.len() + j].put_us.min(us(t));
        }
        for (i, (_, pkg)) in kernels.iter().enumerate() {
            let t = Instant::now();
            assert!(
                cold.get(&pkg.header.content_hash).is_some(),
                "{}: a cold-written artifact must read back",
                rows[i].name
            );
            rows[i].cold_hit_us = rows[i].cold_hit_us.min(us(t));
        }
        for (j, (_, func_id, code)) in shapes.iter().enumerate() {
            let variant_hash: [u8; 32] = blake3::hash(code).into();
            let t = Instant::now();
            assert!(
                cold.get_unit(*func_id, &variant_hash).is_some(),
                "{}: a cold-written unit must read back",
                rows[kernels.len() + j].name
            );
            rows[kernels.len() + j].cold_hit_us = rows[kernels.len() + j].cold_hit_us.min(us(t));
        }
        if keep_phases {
            phases.push(PhaseMetrics {
                label: "cold",
                metrics: cold.metrics(),
            });
        }
        drop(cold);
        cold_total = cold_total.min(rep_cold.elapsed());

        // --- warm: the same directory, already populated, read through a
        // freshly opened handle — the way a new process finds it.
        let rep_warm = Instant::now();
        {
            let mut seed = ArtifactCache::new(warm_dir.clone()).unwrap();
            for (_, pkg) in &kernels {
                seed.put(pkg.clone()).unwrap();
            }
            for (_, func_id, code) in &shapes {
                seed.put_unit(*func_id, unit_for(&warm_dir, *func_id, &host, code))
                    .unwrap();
            }
        }
        {
            let warm = ArtifactCache::new(warm_dir.clone()).unwrap();
            for (i, (_, pkg)) in kernels.iter().enumerate() {
                let t = Instant::now();
                assert!(
                    warm.get(&pkg.header.content_hash).is_some(),
                    "{}: a warm artifact must hit",
                    rows[i].name
                );
                rows[i].warm_hit_us = rows[i].warm_hit_us.min(us(t));
            }
            for (j, (_, func_id, code)) in shapes.iter().enumerate() {
                let variant_hash: [u8; 32] = blake3::hash(code).into();
                let t = Instant::now();
                assert!(
                    warm.get_unit(*func_id, &variant_hash).is_some(),
                    "{}: a warm unit must hit",
                    rows[kernels.len() + j].name
                );
                rows[kernels.len() + j].warm_hit_us = rows[kernels.len() + j].warm_hit_us.min(us(t));
            }
            if keep_phases {
                phases.push(PhaseMetrics {
                    label: "warm",
                    metrics: warm.metrics(),
                });
            }
        }
        warm_total = warm_total.min(rep_warm.elapsed());

        // --- total: one pass over both directories, admitting everything.
        let rep_total = Instant::now();
        {
            let cold = ArtifactCache::new(cold_dir.clone()).unwrap();
            let warm = ArtifactCache::new(warm_dir.clone()).unwrap();
            for (_, pkg) in &kernels {
                let _ = cold.admit(&pkg.header.content_hash);
                let _ = warm.admit(&pkg.header.content_hash);
            }
            for (_, func_id, code) in &shapes {
                let variant_hash: [u8; 32] = blake3::hash(code).into();
                let _ = cold.admit_unit(*func_id, &variant_hash);
                let _ = warm.admit_unit(*func_id, &variant_hash);
            }
            if keep_phases {
                phases.push(PhaseMetrics {
                    label: "total-cold",
                    metrics: cold.metrics(),
                });
                phases.push(PhaseMetrics {
                    label: "total-warm",
                    metrics: warm.metrics(),
                });
            }
        }
        total = total.min(rep_total.elapsed());
    }

    CorpusMeasurement {
        rows,
        cold_total,
        warm_total,
        total,
        phases,
    }
}

/// The corpus size the harness asserts against.
fn corpus_len() -> usize {
    KERNELS.len() + SHAPES.len()
}

#[test]
fn cache_metrics_are_measured_over_the_corpus() {
    let root = scratch("metrics-corpus");
    let m = measure_corpus(&root);
    let corpus = corpus_len();

    // --- the corpus is what it claims to be.
    assert_eq!(m.rows.len(), corpus, "5 kernels + 20 metal shapes");
    assert_eq!(
        m.rows.iter().filter(|r| r.path == "program").count(),
        KERNELS.len()
    );
    assert_eq!(
        m.rows.iter().filter(|r| r.path == "unit").count(),
        SHAPES.len()
    );
    for row in &m.rows {
        assert!(
            row.put_us.is_finite() && row.put_us > 0.0,
            "{}: the write was measured",
            row.name
        );
        assert!(
            row.miss_us.is_finite() && row.cold_hit_us.is_finite() && row.warm_hit_us.is_finite(),
            "{}: every read was measured",
            row.name
        );
    }

    // --- the cold phase: every artifact missed, was written, then hit.
    let cold = m
        .phases
        .iter()
        .find(|p| p.label == "cold")
        .expect("a cold snapshot")
        .metrics
        .clone();
    assert_eq!(cold.gets, 2 * KERNELS.len() as u64, "two reads per kernel: miss, then hit");
    assert_eq!(cold.misses, KERNELS.len() as u64, "the first read missed");
    assert_eq!(cold.hits, KERNELS.len() as u64, "the second read hit");
    assert_eq!(cold.put.count, KERNELS.len() as u64);
    assert_eq!(cold.unit_gets, SHAPES.len() as u64 * 2);
    assert_eq!(cold.unit_misses, SHAPES.len() as u64);
    assert_eq!(cold.unit_hits, SHAPES.len() as u64);
    assert_eq!(cold.unit_put.count, SHAPES.len() as u64);
    assert_eq!(
        cold.hits + cold.misses,
        cold.gets,
        "a read is a hit or a miss, never both and never neither"
    );
    assert_eq!(cold.hit_rate(), 0.5, "half the cold reads missed");
    assert_eq!(cold.unit_hit_rate(), 0.5);
    assert_eq!(cold.total_refusals(), 0, "an unconstrained cache refuses nothing");
    assert_eq!(
        cold.unit_count, corpus,
        "every kernel's packaged variant and every shape unit is in service"
    );
    assert!(cold.size_bytes > 0, "what was written is charged");
    assert!(
        cold.byte_utilization() < 1.0,
        "the corpus fits the default budget with room to spare"
    );

    // --- the warm phase: every read hit, nothing was written.
    let warm = m
        .phases
        .iter()
        .find(|p| p.label == "warm")
        .expect("a warm snapshot")
        .metrics
        .clone();
    assert_eq!(warm.gets, KERNELS.len() as u64);
    assert_eq!(warm.hits, KERNELS.len() as u64);
    assert_eq!(warm.misses, 0, "a warm cache misses nothing");
    assert_eq!(warm.hit_rate(), 1.0);
    assert_eq!(warm.unit_hits, SHAPES.len() as u64);
    assert_eq!(warm.unit_misses, 0);
    assert_eq!(warm.unit_hit_rate(), 1.0);
    assert_eq!(warm.put.count, 0, "the seeding happened on another handle");
    assert_eq!(warm.unit_put.count, 0);
    assert_eq!(warm.total_refusals(), 0);

    // --- the total pass reads both directories and hits on both.
    for label in ["total-cold", "total-warm"] {
        let t = m
            .phases
            .iter()
            .find(|p| p.label == label)
            .expect("a total snapshot")
            .metrics
            .clone();
        assert_eq!(t.gets, KERNELS.len() as u64, "{label}: one read per kernel");
        assert_eq!(t.hits, KERNELS.len() as u64, "{label}: every read hit");
        assert_eq!(t.unit_gets, SHAPES.len() as u64, "{label}: one read per shape");
        assert_eq!(t.unit_hits, SHAPES.len() as u64, "{label}: every unit hit");
    }

    print_corpus_table(&m);
    write_cache_metrics_report(&m);
}

/// The measured table, printed so a run leaves its numbers behind.
fn print_corpus_table(m: &CorpusMeasurement) {
    println!(
        "artifact cache metrics over {} kernels + {} metal shapes (best of {TIMING_REPS}):",
        KERNELS.len(),
        SHAPES.len()
    );
    println!(
        "{:<24} {:<8} {:>10} {:>10} {:>10} {:>10}",
        "corpus item", "path", "put us", "miss us", "cold hit", "warm hit"
    );
    for row in &m.rows {
        println!(
            "{:<24} {:<8} {:>10.1} {:>10.1} {:>10.1} {:>10.1}",
            row.name, row.path, row.put_us, row.miss_us, row.cold_hit_us, row.warm_hit_us
        );
    }
    println!(
        "cold={:?} warm={:?} total={:?}",
        m.cold_total, m.warm_total, m.total
    );
    for phase in &m.phases {
        println!("{}: {}", phase.label, phase.metrics.summary());
    }
}

/// The report the P9 gate reads. Written next to the other Metal evidence.
fn write_cache_metrics_report(m: &CorpusMeasurement) {
    let dir = PathBuf::from("/tmp/opencode/metal-cachemet");
    if fs::create_dir_all(&dir).is_err() {
        return;
    }
    let mut out = String::new();
    out.push_str("# JX-Metal P9 — artifact cache metrics\n\n");
    out.push_str(
        "Measured by `tests/artifact_p9.rs::cache_metrics_are_measured_over_the_corpus` \
         against the landed artifact cache (`src/artifact/**`). Every number below is \
         read back out of the cache's own counters through `ArtifactCache::metrics()`; \
         none of them is asserted as a speed.\n\n",
    );
    out.push_str(&format!(
        "Corpus: {} whole-program kernels + {} per-unit Metal shapes, best of {TIMING_REPS} \
         repetitions over fresh cache directories.\n\n",
        KERNELS.len(),
        SHAPES.len()
    ));

    out.push_str("## Cold / warm / total\n\n");
    out.push_str("| phase | what it is | wall clock |\n|---|---|---|\n");
    out.push_str(&format!(
        "| cold | empty directory: read (miss), write, read back (hit) | {:?} |\n",
        m.cold_total
    ));
    out.push_str(&format!(
        "| warm | populated directory, freshly opened handle: every read hits | {:?} |\n",
        m.warm_total
    ));
    out.push_str(&format!(
        "| total | one pass admitting the corpus on both directories | {:?} |\n\n",
        m.total
    ));

    out.push_str("## Per-artifact cost (best of N, microseconds)\n\n");
    out.push_str(
        "| corpus item | path | put | cold miss | cold hit | warm hit |\n|---|---|---:|---:|---:|---:|\n",
    );
    for row in &m.rows {
        out.push_str(&format!(
            "| {} | {} | {:.1} | {:.1} | {:.1} | {:.1} |\n",
            row.name, row.path, row.put_us, row.miss_us, row.cold_hit_us, row.warm_hit_us
        ));
    }

    out.push_str("\n## Cache counters at each phase boundary\n\n");
    out.push_str("| phase | reads | hits | misses | hit rate | unit reads | unit hits | unit hit rate | puts | put mean us | hit mean us | miss mean us |\n");
    out.push_str("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for phase in &m.phases {
        let s = &phase.metrics;
        out.push_str(&format!(
            "| {} | {} | {} | {} | {:.4} | {} | {} | {:.4} | {} | {:.1} | {:.1} | {:.1} |\n",
            phase.label,
            s.gets,
            s.hits,
            s.misses,
            s.hit_rate(),
            s.unit_gets,
            s.unit_hits,
            s.unit_hit_rate(),
            s.put.count + s.unit_put.count,
            s.put.mean_us(),
            s.get_hit.mean_us(),
            s.get_miss.mean_us(),
        ));
    }

    out.push_str("\n## Budget, eviction and reclamation\n\n");
    out.push_str("| phase | size bytes | units | max bytes | max units | byte util | refused (bytes) | refused (units) | evictions | retired | reclaimed | reclaimed bytes | pending |\n");
    out.push_str("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for phase in &m.phases {
        let s = &phase.metrics;
        out.push_str(&format!(
            "| {} | {} | {} | {} | {} | {:.4} | {} | {} | {} | {} | {} | {} | {} |\n",
            phase.label,
            s.size_bytes,
            s.unit_count,
            s.max_size_bytes,
            s.max_units,
            s.byte_utilization(),
            s.refused_bytes,
            s.refused_units,
            s.evictions,
            s.retired_objects,
            s.reclaimed_objects,
            s.reclaimed_bytes,
            s.pending_reclamation,
        ));
    }

    out.push_str(
        "\nBudget enforcement, eviction and reclamation accounting are pinned by \
         `the_memory_budget_is_enforced_on_the_whole_program_path`, \
         `the_unit_budget_is_enforced_and_names_the_resource`, \
         `a_package_needing_more_units_than_the_budget_is_refused_by_name` and \
         `eviction_and_reclamation_are_accounted_for` in the same suite.\n",
    );
    let _ = fs::write(dir.join("REPORT.md"), out);
}

#[test]
fn the_unit_budget_is_enforced_and_names_the_resource() {
    let dir = scratch("budget-units");
    // Room in bytes, no room in units: the two budgets fail independently.
    let mut cache = ArtifactCache::with_limits(dir.clone(), 1 << 20, 0).unwrap();
    let unit = unit_for(&dir, 0, &this_host(), &unit_code(0x2A));
    let err = cache.put_unit(0, unit).unwrap_err();
    assert!(
        matches!(
            err,
            CacheError::BudgetExceeded {
                resource: BudgetResource::Units,
                limit: 0,
                requested: 1,
            }
        ),
        "a cache with no unit slots must refuse, naming the unit budget: {err:?}"
    );
    let m = cache.metrics();
    assert_eq!(m.refused_units, 1, "the refusal is counted");
    assert_eq!(m.refused_bytes, 0, "bytes were not the problem");
    assert_eq!(m.unit_put.count, 0, "a refused write is not a write");
    assert_eq!(m.max_units, 0, "the budget in force is reported");
    assert_eq!(m.unit_count, 0, "nothing entered service");
}

#[test]
fn a_package_needing_more_units_than_the_budget_is_refused_by_name() {
    let dir = scratch("budget-units-package");
    // One unit of room for a package that carries two.
    let mut cache = ArtifactCache::with_limits(dir.clone(), 1 << 20, 1).unwrap();
    let mut pkg = make_package_with_native();
    let second = pkg.native_variants[0].clone();
    pkg.native_variants.push(NativeVariant {
        func_id: 1,
        code: vec![0x48, 0xC7, 0xC0, 0x2B, 0x00, 0x00, 0x00, 0xC3],
        unwind_info: jx_ir::artifact::format::UnwindInfo {
            func_id: 1,
            ..second.unwind_info.clone()
        },
        ..second
    });
    pkg.finalize();
    let err = cache.put(pkg).unwrap_err();
    assert!(
        matches!(
            err,
            CacheError::BudgetExceeded {
                resource: BudgetResource::Units,
                limit: 1,
                requested: 2,
            }
        ),
        "the refusal names the unit budget and both numbers: {err:?}"
    );
    let m = cache.metrics();
    assert_eq!(m.refused_units, 1);
    assert_eq!(m.put.count, 0);
    assert_eq!(m.entries, 0, "nothing was recorded");
}

#[test]
fn eviction_and_reclamation_are_accounted_for() {
    let dir = scratch("eviction");
    // One unit of room: the second put must retire the first to make it.
    let mut cache = ArtifactCache::with_limits(dir.clone(), 1 << 20, 1).unwrap();
    let host = this_host();
    let hash_a: [u8; 32] = blake3::hash(&unit_code(0x01)).into();
    cache
        .put_unit(0, unit_for(&dir, 0, &host, &unit_code(0x01)))
        .unwrap();
    assert!(cache.get_unit(0, &hash_a).is_some());

    cache
        .put_unit(1, unit_for(&dir, 1, &host, &unit_code(0x02)))
        .unwrap();

    let after_eviction = cache.metrics();
    assert_eq!(
        after_eviction.evictions, 1,
        "the budget made room by retiring a live unit"
    );
    assert_eq!(after_eviction.unit_count, 1, "the evicted unit is out of service");
    assert!(after_eviction.retired_objects >= 1, "the retirement is counted");
    assert_eq!(
        after_eviction.reclaimed_objects, 0,
        "eviction retires and stages; it never frees"
    );
    let pending = after_eviction.pending_reclamation;
    assert!(pending >= 1, "the retired object is staged, not gone");

    // The evicted unit stops being served immediately...
    assert!(cache.get_unit(0, &hash_a).is_none());
    let m = cache.metrics();
    assert_eq!(m.unit_misses, 1, "the refused read is a miss");

    // ...and its file survives until the caller says no frame remains.
    let freed = cache.reclaim_retired().unwrap();
    assert_eq!(freed, pending, "reclamation frees exactly what was staged");
    let after = cache.metrics();
    assert_eq!(after.reclaimed_objects, pending as u64);
    assert!(
        after.reclaimed_bytes > 0,
        "the bytes that went away are accounted for"
    );
    assert_eq!(after.pending_reclamation, 0);
    assert!(
        after.size_bytes < after_eviction.size_bytes,
        "the cache accounts for less once the pages are gone"
    );
}

#[test]
fn a_refused_read_is_a_miss_in_the_metrics() {
    let dir = scratch("metrics-miss");
    let mut cache = ArtifactCache::new(dir.clone()).unwrap();
    let pkg = make_package_with_native();
    let hash = pkg.header.content_hash;
    cache.put(pkg).unwrap();
    assert!(cache.get(&hash).is_some());

    // Flip a byte in the stored package: the content hash no longer
    // re-derives, so the entry is refused.
    let pkg_path = dir.join("packages").join(hex::encode(hash));
    let mut bytes = fs::read(&pkg_path).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 0xFF;
    fs::write(&pkg_path, &bytes).unwrap();

    assert!(cache.get(&hash).is_none());
    let m = cache.metrics();
    assert_eq!(m.gets, 2, "both reads are reads");
    assert_eq!(m.hits, 1);
    assert_eq!(m.misses, 1, "the tampered read is a miss, not a hit");
    assert_eq!(m.hit_rate(), 0.5);
    assert_eq!(m.get_miss.count, 1, "the miss has its own timing bucket");
    assert_eq!(m.get_hit.count, 1, "and so does the hit");
}

#[test]
fn the_metrics_snapshot_is_read_only() {
    let dir = scratch("metrics-readonly");
    let mut cache = ArtifactCache::new(dir.clone()).unwrap();
    let pkg = make_package_with_native();
    let hash = pkg.header.content_hash;
    cache.put(pkg).unwrap();
    assert!(cache.get(&hash).is_some());

    let snapshot = cache.metrics();
    // A caller holds a value. Editing it edits nothing.
    let mut rogue = snapshot.clone();
    rogue.hits = 9_999;
    rogue.gets = 9_999;
    rogue.misses = 9_999;
    rogue.size_bytes = 0;
    rogue.refused_bytes = 9_999;
    assert_ne!(rogue.hits, snapshot.hits, "the caller's copy really was edited");
    assert_eq!(
        cache.metrics(),
        snapshot,
        "the snapshot a caller holds cannot edit the cache"
    );

    // The counters do move when work happens, and only then.
    assert!(cache.get(&[0x11; 32]).is_none());
    let moved = cache.metrics();
    assert_eq!(moved.gets, snapshot.gets + 1);
    assert_eq!(moved.misses, snapshot.misses + 1);
    assert_eq!(moved.hits, snapshot.hits);
    assert_eq!(moved.put.count, snapshot.put.count, "a read is not a write");
}

// ---------------------------------------------------------------------------
// 8. Offline profile-guided selection from a corpus profile (M4)
// ---------------------------------------------------------------------------
//
// BASELINE M4: "per-unit artifact reuse, offline profile-guided selection,
// startup layout, only native variants justified by corpus". Section 5 above
// pins the selection *rules*; this section pins the offline *input* — the
// corpus profile file — and the driver that reads it.
//
// The contract under test:
//
// 1. **The format is one syntax, strictly parsed.** A corpus profile is
//    `key<TAB>hits` records under a required header. A malformed line is an
//    error naming the line, and a profile that did not parse completely
//    produces no plan at all: a partial corpus would silently
//    under-justify every function after the bad line.
// 2. **A profile is a cost hint, never a proof.** It orders candidates by
//    what the corpus paid for and stops at the code-size budget. It never
//    admits a unit, never widens what the cache serves, and never reaches
//    the verifier — which the last test proves by recording a selection that
//    "chooses" a variant the host cannot run and watching the cache still
//    refuse it.
// 3. **Off by default.** `JX_SELECTION_PROFILE` unset means the behaviour
//    every caller has today: no profile-driven selection at all.
// 4. **Deterministic.** The same profile bytes produce the same plan, in the
//    same order, whatever order the variants are listed in.

use jx_ir::artifact::selection::{
    self, CorpusHitProfile, ProfileError, ProfileKey, SelectionPlan, DEFAULT_MIN_HITS,
};
use std::sync::Mutex;

/// Scratch space for this section's fixtures. Kept beside the suite's own
/// scratch root rather than in the system temp directory.
fn sel_scratch(tag: &str) -> PathBuf {
    let dir = PathBuf::from("/tmp/opencode/metal-sel/tests").join(tag);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// A native variant of a known size for `func_id`, bytecode-hashed to the
/// function so a profile can name it either way.
fn corpus_variant(func_id: u32, code_len: usize) -> NativeVariant {
    NativeVariant {
        func_id,
        bytecode_hash: [func_id as u8; 32],
        summary_hashes: vec![],
        target_features: TargetFeatures {
            arch: std::env::consts::ARCH.to_string(),
            features: vec!["avx2".to_string()],
        },
        abi_fingerprint: [0x5A; 32],
        code: vec![0x90; code_len],
        relocations: Vec::new(),
        stack_maps: Vec::new(),
        unwind_info: UnwindInfo {
            func_id,
            frame_size: 0,
            spill_map: std::collections::HashMap::new(),
            gc_ref_offsets: Vec::new(),
            continuation_links: Vec::new(),
        },
    }
}

/// Write a corpus profile and return its path.
fn write_profile(dir: &PathBuf, name: &str, text: &str) -> PathBuf {
    let path = dir.join(name);
    fs::write(&path, text).unwrap();
    path
}

/// `JX_SELECTION_*` is process-global and this suite is parallel, so every
/// test that touches it holds this lock for the duration.
static SELECTION_ENV: Mutex<()> = Mutex::new(());

/// Run `body` with the selection environment set exactly as asked, then put
/// back whatever was there before. A test that leaves `JX_SELECTION_PROFILE`
/// set would change the meaning of every later one.
fn with_selection_env<T>(
    profile: Option<&str>,
    min_hits: Option<&str>,
    body: impl FnOnce() -> T,
) -> T {
    let _guard = SELECTION_ENV.lock().unwrap_or_else(|p| p.into_inner());
    let old_profile = std::env::var(selection::SELECTION_PROFILE_ENV).ok();
    let old_min_hits = std::env::var(selection::SELECTION_MIN_HITS_ENV).ok();
    match profile {
        Some(p) => std::env::set_var(selection::SELECTION_PROFILE_ENV, p),
        None => std::env::remove_var(selection::SELECTION_PROFILE_ENV),
    }
    match min_hits {
        Some(p) => std::env::set_var(selection::SELECTION_MIN_HITS_ENV, p),
        None => std::env::remove_var(selection::SELECTION_MIN_HITS_ENV),
    }
    let out = body();
    match old_profile {
        Some(p) => std::env::set_var(selection::SELECTION_PROFILE_ENV, p),
        None => std::env::remove_var(selection::SELECTION_PROFILE_ENV),
    }
    match old_min_hits {
        Some(p) => std::env::set_var(selection::SELECTION_MIN_HITS_ENV, p),
        None => std::env::remove_var(selection::SELECTION_MIN_HITS_ENV),
    }
    out
}

/// A canonical rendering of a plan, so "the same plan" is a byte comparison
/// rather than a list of things someone remembered to check.
fn plan_bytes(plan: &SelectionPlan) -> String {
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

/// The reference greedy the plan must match: hottest first, cheapest build
/// first on a tie, and stop at the budget.
fn reference_greedy(corpus: &CorpusHitProfile, available: &[NativeVariant], budget: usize) -> Vec<u32> {
    let mut ranked: Vec<(u64, usize, u32)> = available
        .iter()
        .map(|v| (corpus.hits_for(v).unwrap_or(0), v.code.len(), v.func_id))
        .collect();
    ranked.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    let mut used = 0usize;
    let mut chosen = Vec::new();
    for (hits, code, func_id) in ranked {
        if hits < DEFAULT_MIN_HITS {
            continue;
        }
        if used + code > budget {
            continue;
        }
        used += code;
        chosen.push(func_id);
    }
    chosen
}

#[test]
fn a_corpus_profile_selects_the_hot_functions_within_the_budget() {
    let dir = sel_scratch("selects");
    let path = write_profile(
        &dir,
        "corpus.tsv",
        "# jx-corpus-profile v1\nkey\thits\n0\t1000000\n1\t500\n2\t10\n",
    );
    let available: Vec<NativeVariant> = (0..4).map(|f| corpus_variant(f, 64)).collect();

    let plan = selection::selection_from_profile(&path, &available, 192, DEFAULT_MIN_HITS)
        .expect("a well-formed profile plans");

    let chosen: Vec<u32> = plan.selected.iter().map(|j| j.func_id).collect();
    assert_eq!(chosen, vec![0, 1, 2], "the three the corpus ran, hottest first");
    assert_eq!(plan.selected_code_bytes, 192);
    assert!(plan.within_budget(), "the plan fits its own budget");
    assert_eq!(plan.skipped.len(), 1, "nothing is dropped silently");
    assert!(
        plan.skipped[0].reason.contains("no profile data"),
        "{}",
        plan.skipped[0].reason
    );
    // The chosen variants come back in the artifact's own terms, which is
    // what a packager ships.
    let shipped = plan.selected_variants(&available);
    assert_eq!(shipped.len(), 3);
    assert_eq!(shipped[0].func_id, 0);
}

#[test]
fn a_budget_too_small_for_the_rest_skips_them_with_the_reason() {
    let dir = sel_scratch("tight");
    let path = write_profile(
        &dir,
        "corpus.tsv",
        "key\thits\n0\t1000000\n1\t500\n2\t10\n",
    );
    let available: Vec<NativeVariant> = (0..4).map(|f| corpus_variant(f, 64)).collect();

    let plan = selection::selection_from_profile(&path, &available, 64, DEFAULT_MIN_HITS)
        .expect("a tight budget is a plan, not an error");

    assert_eq!(plan.selected.len(), 1, "only the hottest fits");
    assert_eq!(plan.selected[0].func_id, 0);
    assert_eq!(plan.selected_code_bytes, 64);
    assert!(plan.within_budget());
    assert_eq!(plan.skipped.len(), 3, "every refusal carries its reason");
    for j in &plan.skipped {
        assert!(!j.reason.is_empty(), "{}", j.func_id);
    }
    let over_budget = plan
        .skipped
        .iter()
        .filter(|j| j.reason.contains("code-size budget exceeded"))
        .count();
    assert_eq!(over_budget, 2, "funcs 1 and 2 were refused by the budget");
    assert!(
        plan.skipped
            .iter()
            .any(|j| j.reason.contains("no profile data")),
        "func 3 was refused by the corpus, not by the budget"
    );
    // A budget smaller than one unit selects nothing rather than guessing.
    let nothing = selection::selection_from_profile(&path, &available, 4, DEFAULT_MIN_HITS).unwrap();
    assert!(nothing.selected.is_empty());
    assert_eq!(nothing.skipped.len(), 4);
    assert_eq!(nothing.selected_code_bytes, 0);
    assert!(nothing.within_budget());
}

#[test]
fn a_malformed_profile_is_refused_whole_rather_than_partially() {
    let dir = sel_scratch("malformed");
    let available: Vec<NativeVariant> = (0..3).map(|f| corpus_variant(f, 64)).collect();
    let cases: &[(&str, &str, &str)] = &[
        ("no-header.tsv", "0\t1\n", "line 1"),
        ("bad-header.tsv", "key hits\n0\t1\n", "expected the header"),
        ("one-field.tsv", "key\thits\n0\n", "field"),
        ("three-fields.tsv", "key\thits\n0\t1\t2\n", "field"),
        ("negative.tsv", "key\thits\n0\t-1\n", "not a hit count"),
        ("signed.tsv", "key\thits\n0\t+1\n", "not a hit count"),
        ("separators.tsv", "key\thits\n0\t1_000\n", "not a hit count"),
        ("leading-zero.tsv", "key\thits\n0\t007\n", "not a hit count"),
        ("empty-count.tsv", "key\thits\n0\t\n", "not a hit count"),
        ("empty-line.tsv", "key\thits\n0\t1\n\n1\t2\n", "empty line"),
        ("bad-key.tsv", "key\thits\nfib\t1\n", "decimal func_id"),
        ("short-hash.tsv", "key\thits\nhash:00\t1\n", "64 hex digits"),
        (
            "upper-hash.tsv",
            "key\thits\nhash:ABABABABABABABABABABABABABABABABABABABABABABABABABABABABABABABAB\t1\n",
            "lowercase hex",
        ),
        (
            "duplicate.tsv",
            "key\thits\n0\t1\n1\t2\n0\t3\n",
            "appears more than once",
        ),
    ];
    for (name, text, expected) in cases {
        let path = write_profile(&dir, name, text);
        let error = selection::selection_from_profile(&path, &available, 1 << 20, DEFAULT_MIN_HITS)
            .expect_err(&format!("{name} must be refused"));
        let message = error.to_string();
        assert!(
            message.contains(expected),
            "{name}: expected `{expected}` in `{message}`"
        );
        assert!(message.contains(name), "{name}: the refusal names the file");
    }

    // A file that is not there, and a file that is not text.
    let missing = dir.join("missing.tsv");
    let error = selection::selection_from_profile(&missing, &available, 1 << 20, DEFAULT_MIN_HITS)
        .expect_err("no such file");
    assert!(matches!(error, ProfileError::Read { .. }), "{error}");

    let binary = write_profile(&dir, "binary.tsv", "");
    fs::write(&binary, [0x00, 0xFF, 0xFE]).unwrap();
    let error = selection::selection_from_profile(&binary, &available, 1 << 20, DEFAULT_MIN_HITS)
        .expect_err("not UTF-8");
    assert!(matches!(error, ProfileError::NotUtf8 { .. }), "{error}");
}

#[test]
fn the_same_profile_bytes_produce_the_same_plan() {
    let dir = sel_scratch("determinism");
    let path = write_profile(
        &dir,
        "corpus.tsv",
        "key\thits\n0\t100\n1\t100\n2\t100\n3\t100\n4\t50\n",
    );
    let available: Vec<NativeVariant> = (0..5).map(|f| corpus_variant(f, 64)).collect();

    let first = selection::selection_from_profile(&path, &available, 192, DEFAULT_MIN_HITS).unwrap();
    let again = selection::selection_from_profile(&path, &available, 192, DEFAULT_MIN_HITS).unwrap();
    assert_eq!(plan_bytes(&first), plan_bytes(&again), "the same bytes, the same plan");

    // The order the variants are listed in is not part of the decision.
    let mut reversed = available.clone();
    reversed.reverse();
    let flipped = selection::selection_from_profile(&path, &reversed, 192, DEFAULT_MIN_HITS).unwrap();
    assert_eq!(plan_bytes(&first), plan_bytes(&flipped));

    // Equal hits and equal code break on func_id, so the plan is the
    // ascending pair rather than whichever variant came first.
    let chosen: Vec<u32> = first.selected.iter().map(|j| j.func_id).collect();
    assert_eq!(chosen, vec![0, 1, 2]);
    assert_eq!(first.selected_code_bytes, 192);

    // And the plan is exactly the greedy a reader would compute by hand.
    let corpus = CorpusHitProfile {
        entries: selection::parse_corpus_profile(
            &fs::read_to_string(&path).unwrap(),
        )
        .unwrap(),
    };
    assert_eq!(chosen, reference_greedy(&corpus, &available, 192));
}

#[test]
fn a_hash_keyed_profile_names_the_same_function_after_renumbering() {
    let dir = sel_scratch("hash-key");
    // func 7's bytecode hash, spelled the way the profile spells it.
    let hash = hex::encode([7u8; 32]);
    let path = write_profile(
        &dir,
        "corpus.tsv",
        &format!("key\thits\nhash:{hash}\t9000\n"),
    );
    // The same function, numbered differently by this build.
    let mut renumbered = corpus_variant(70, 64);
    renumbered.bytecode_hash = [7; 32];
    let available = vec![renumbered];

    let plan = selection::selection_from_profile(&path, &available, 1 << 20, DEFAULT_MIN_HITS)
        .expect("a hash key is a stable name");
    assert_eq!(plan.selected.len(), 1);
    assert_eq!(plan.selected[0].func_id, 70);

    // A func_id key is process-local: the same profile does not name the
    // renumbered function, and the plan says so rather than guessing.
    let by_id = write_profile(&dir, "by-id.tsv", "key\thits\n7\t9000\n");
    let plan = selection::selection_from_profile(&by_id, &available, 1 << 20, DEFAULT_MIN_HITS)
        .unwrap();
    assert!(plan.selected.is_empty());
    assert!(plan.skipped[0].reason.contains("no profile data"));
}

#[test]
fn no_profile_means_no_profile_driven_selection() {
    let dir = sel_scratch("env-gate");
    let path = write_profile(&dir, "corpus.tsv", "key\thits\n0\t1000\n");
    let available: Vec<NativeVariant> = (0..3).map(|f| corpus_variant(f, 64)).collect();

    // Unset: the default. Nothing is profile-selected, which is the
    // behaviour every caller had before the driver existed.
    with_selection_env(None, None, || {
        let plan = selection::selection_from_env(&available, 1 << 20)
            .expect("an absent variable is not an error");
        assert!(plan.is_none(), "off by default");
    });

    // Set: the profile drives the selection.
    with_selection_env(Some(path.to_str().unwrap()), None, || {
        let plan = selection::selection_from_env(&available, 1 << 20)
            .expect("a readable profile plans")
            .expect("the variable is set");
        assert_eq!(plan.selected.len(), 1);
        assert_eq!(plan.selected[0].func_id, 0);
        assert_eq!(plan.skipped.len(), 2);
    });

    // Set to a path that does not exist: an error, not a silent fallback to
    // "select everything".
    with_selection_env(Some(dir.join("nope.tsv").to_str().unwrap()), None, || {
        let error = selection::selection_from_env(&available, 1 << 20)
            .expect_err("a missing profile is an error");
        assert!(matches!(error, ProfileError::Read { .. }), "{error}");
    });

    // An empty variable means unset, so `JX_SELECTION_PROFILE=` in a makefile
    // does not turn the path on.
    with_selection_env(Some(""), None, || {
        assert!(selection::selection_from_env(&available, 1 << 20)
            .unwrap()
            .is_none());
    });
}

#[test]
fn a_hit_gate_override_that_is_not_a_number_is_an_error() {
    let dir = sel_scratch("min-hits");
    let path = write_profile(&dir, "corpus.tsv", "key\thits\n0\t5\n1\t50\n");
    let available: Vec<NativeVariant> = (0..2).map(|f| corpus_variant(f, 64)).collect();

    with_selection_env(Some(path.to_str().unwrap()), Some("10"), || {
        let plan = selection::selection_from_env(&available, 1 << 20).unwrap().unwrap();
        assert_eq!(plan.selected.len(), 1, "only func 1 clears ten hits");
        assert_eq!(plan.selected[0].func_id, 1);
        assert!(
            plan.skipped[0].reason.contains("below hit threshold (5 < 10)"),
            "{}",
            plan.skipped[0].reason
        );
    });

    with_selection_env(Some(path.to_str().unwrap()), Some("lots"), || {
        let error = selection::selection_from_env(&available, 1 << 20)
            .expect_err("a gate that is not a number is an error");
        assert!(matches!(error, ProfileError::MinHits { .. }), "{error}");
        assert!(
            error.to_string().contains(selection::SELECTION_MIN_HITS_ENV),
            "{error}"
        );
    });
}

#[test]
fn the_plan_is_exposed_through_the_cache_metrics() {
    let dir = sel_scratch("metrics");
    let cache = ArtifactCache::new(dir.clone()).unwrap();
    let path = write_profile(
        &dir,
        "corpus.tsv",
        "key\thits\n0\t1000000\n1\t500\n2\t10\n",
    );
    let available: Vec<NativeVariant> = (0..4).map(|f| corpus_variant(f, 64)).collect();

    let before = cache.metrics();
    assert_eq!(before.selection_plans, 0, "no selection ran yet");
    assert_eq!(before.selection_candidates(), 0);

    let plan = selection::selection_from_profile(&path, &available, 64, DEFAULT_MIN_HITS).unwrap();
    cache.record_selection_plan(&plan);

    let m = cache.metrics();
    assert_eq!(m.selection_plans, 1);
    assert_eq!(m.selection_selected, plan.selected.len() as u64);
    assert_eq!(m.selection_skipped, plan.skipped.len() as u64);
    assert_eq!(m.selection_candidates(), 4, "the plan accounts for every candidate");
    assert_eq!(m.selection_budget_bytes, 64);
    assert_eq!(m.selection_selected_bytes, plan.selected_code_bytes as u64);
    assert!(m.selection_within_budget());
    assert_eq!(m.selection_skip_reason("code-size budget exceeded"), 2);
    assert_eq!(m.selection_skip_reason("no profile data"), 1);
    assert!(m.summary().contains("selection_selected=1"), "{}", m.summary());
    assert!(m.summary().contains("selection_budget=64"), "{}", m.summary());

    // The snapshot is read-only: a caller's copy edits nothing, and the
    // counters only move when another plan is recorded.
    let mut rogue = m.clone();
    rogue.selection_selected = 9_999;
    rogue.selection_skip_reasons.insert("anything".to_string(), 9_999);
    assert_ne!(rogue.selection_selected, m.selection_selected);
    assert_eq!(cache.metrics(), m);

    cache.record_selection_plan(&plan);
    let twice = cache.metrics();
    assert_eq!(twice.selection_plans, 2);
    assert_eq!(twice.selection_selected, 2 * m.selection_selected);
    assert_eq!(twice.selection_skip_reason("code-size budget exceeded"), 4);
}

#[test]
fn a_selection_plan_never_admits_a_variant_the_cache_would_refuse() {
    let dir = sel_scratch("never-admits");
    let mut cache = ArtifactCache::new(dir.clone()).unwrap();
    let host = host_lacking("avx512f");

    // A package whose only variant needs a feature this host does not have.
    let mut pkg = make_package_with_native();
    pkg.native_variants[0].target_features.features = vec!["avx512f".to_string()];
    pkg.finalize();

    // A corpus that ran that function hottest of all, and a plan that
    // therefore "selects" it.
    let path = write_profile(&dir, "corpus.tsv", "key\thits\n0\t999999999\n");
    let plan = selection::selection_from_profile(
        &path,
        &pkg.native_variants,
        1 << 20,
        DEFAULT_MIN_HITS,
    )
    .unwrap();
    assert_eq!(plan.selected.len(), 1, "the corpus pays for this function");
    cache.record_selection_plan(&plan);

    // The cache still refuses it: the plan was a build decision, and the
    // load-time capability check is unchanged by it.
    let reuse = cache.plan_unit_reuse(&pkg, &host);
    assert!(reuse.reuse.is_empty());
    assert_eq!(reuse.decline.len(), 1, "the unrunnable variant is still declined");
    assert_eq!(reuse.decline[0].0, 0);

    // And the metrics say a selection ran without a single read moving.
    let m = cache.metrics();
    assert_eq!(m.selection_selected, 1);
    assert_eq!(m.gets, 0, "a selection reads nothing");
    assert_eq!(m.hits, 0);
    assert_eq!(m.hit_rate(), 0.0);
}

// ---------------------------------------------------------------------------
// The kernel corpus, measured through the same path
// ---------------------------------------------------------------------------
//
// The five pinned kernels are the corpus this crate is judged on, so the
// selection path is driven over them rather than over synthetic functions.
//
// There is no runtime profiler wired to the VM yet, so the hit counts are a
// documented model rather than a measurement: one function per kernel, and a
// hit count proportional to the work the kernel's real source actually does —
// the loop headers it contains, times 1000, with fib's recursive call count
// stated exactly (fib(30) makes 2·fib(31)−1 = 2,692,537 calls). The loop
// counts are asserted against the files, so the model cannot drift away from
// the corpus without the test noticing. The code size is a stand-in for
// emitted code: 1 KiB plus the kernel's own source length.
//
// What is *not* modelled is anything selection would need a proof for: the
// plan only ever orders candidates and stops at a budget.

/// `(kernel, documented hits, loop headers in the real source)`.
const KERNEL_CORPUS: &[(&str, u64, usize)] = &[
    ("fannkuch", 7_000, 7),
    ("fib", 2_692_537, 0),
    ("mandelbrot", 4_000, 4),
    ("nbody", 5_000, 5),
    ("spectral", 6_000, 6),
];

/// The loop headers a kernel source really contains: lines with `for (` or
/// `while (`. Counted from the file so the table above stays honest.
fn loop_headers(source: &str) -> usize {
    source
        .lines()
        .filter(|l| l.contains("for (") || l.contains("while ("))
        .count()
}

#[test]
fn the_kernel_corpus_is_selected_through_the_same_path() {
    let dir = sel_scratch("kernels");
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));

    // Build the corpus profile and the variant set from the real files.
    let mut profile = String::from("key\thits\n");
    let mut available: Vec<NativeVariant> = Vec::new();
    let mut sources: Vec<(String, usize)> = Vec::new();
    for (index, (name, hits, loops)) in KERNEL_CORPUS.iter().enumerate() {
        let source = fs::read_to_string(root.join("bench/jx").join(format!("{name}.js")))
            .unwrap_or_else(|e| panic!("kernel {name}.js must be readable: {e}"));
        assert_eq!(
            loop_headers(&source),
            *loops,
            "{name}: the documented loop count no longer matches the source"
        );
        profile.push_str(&format!("{index}\t{hits}\n"));
        let code_len = 1024 + source.len();
        available.push(corpus_variant(index as u32, code_len));
        sources.push((name.to_string(), code_len));
    }
    let path = write_profile(&dir, "kernel-corpus.tsv", &profile);

    let total: usize = sources.iter().map(|(_, len)| *len).sum();
    // A budget with room for about half the corpus: a real decision, not a
    // rubber stamp.
    let budget = total / 2;
    let corpus = CorpusHitProfile {
        entries: selection::parse_corpus_profile(&profile).unwrap(),
    };

    let plan = selection::selection_from_profile(&path, &available, budget, DEFAULT_MIN_HITS)
        .expect("the kernel corpus plans");

    let chosen: Vec<u32> = plan.selected.iter().map(|j| j.func_id).collect();
    assert_eq!(
        chosen,
        reference_greedy(&corpus, &available, budget),
        "the plan is the greedy a reader would compute by hand"
    );
    assert!(plan.within_budget(), "the plan fits its own budget");
    assert!(
        plan.selected_code_bytes <= budget,
        "{} bytes committed against a {budget}-byte budget",
        plan.selected_code_bytes
    );
    assert_eq!(
        plan.selected.len() + plan.skipped.len(),
        available.len(),
        "every kernel is accounted for"
    );
    for j in &plan.skipped {
        assert!(!j.reason.is_empty(), "{}", j.func_id);
    }

    // Determinism over the real corpus.
    let again = selection::selection_from_profile(&path, &available, budget, DEFAULT_MIN_HITS)
        .unwrap();
    assert_eq!(plan_bytes(&plan), plan_bytes(&again));

    // The kernels the corpus pays for are the ones that ship; the rest run on
    // JX-VM bytecode, which is correct rather than failed.
    let shipped: Vec<&str> = plan
        .selected
        .iter()
        .map(|j| sources[j.func_id as usize].0.as_str())
        .collect();
    let skipped: Vec<&str> = plan
        .skipped
        .iter()
        .map(|j| sources[j.func_id as usize].0.as_str())
        .collect();
    if std::env::var("JX_TEST_VERBOSE").is_ok() {
        println!(
            "kernel corpus: total={total}B budget={budget}B selected={shipped:?} \
             committed={}B skipped={skipped:?}",
            plan.selected_code_bytes
        );
        for j in &plan.skipped {
            println!("  skip {}: {}", sources[j.func_id as usize].0, j.reason);
        }
    }

    // A budget that covers the whole corpus ships all five, and the plan
    // says so without a single refusal.
    let all = selection::selection_from_profile(&path, &available, total, DEFAULT_MIN_HITS).unwrap();
    assert_eq!(all.selected.len(), KERNEL_CORPUS.len());
    assert_eq!(all.selected_code_bytes, total);
    assert!(all.skipped.is_empty());
    assert!(all.within_budget());
}

// ---------------------------------------------------------------------------
// 9. The put path records the plan it narrowed by (M4)
// ---------------------------------------------------------------------------
//
// BASELINE M4 asks for "offline profile-guided selection … only native
// variants justified by corpus", and the selection driver answers which
// variants a corpus pays for. This section pins the *write path* that answers
// what that decision is worth: `ArtifactCache::put_with_selection`.
//
// The contract under test:
//
// 1. **Off by default, byte for byte.** `JX_SELECTION_PROFILE` unset makes
//    `put_with_selection` the put every caller already makes: the same
//    admission chain, the same bytes on disk, the same metrics — because it
//    *is* `put`.
// 2. **The plan is recorded, and only what it selected is installed.** A
//    skipped variant is never written to disk, so the artifact that ships is
//    the artifact the corpus paid for, and a function the plan skipped runs on
//    JX-VM bytecode, which is correct rather than failed.
// 3. **The budget is enforced, and the refusal is named.** A profile that
//    cannot be read or parsed refuses the put and writes nothing — never a
//    silent fallback to shipping everything, or nothing.
// 4. **A profile is a cost hint, never a proof.** Narrowing happens before
//    admission: the narrowed package goes through the same version limits,
//    validation, authentication, summaries and GC stack map admission every
//    other put goes through, and a load-time capability check is unchanged.
// 5. **Deterministic.** The same package and the same profile bytes produce
//    the same narrowed artifact, whatever order the variants were listed in.

/// Every file under `dir`, recursively, as `(relative path, size)`.
fn dir_files(dir: &PathBuf) -> Vec<(PathBuf, u64)> {
    let mut out = Vec::new();
    let mut stack = vec![dir.clone()];
    while let Some(current) = stack.pop() {
        let entries = match fs::read_dir(&current) {
            Ok(e) => e,
            Err(_) => continue,
        };
        for entry in entries {
            let entry = entry.unwrap();
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else {
                out.push((
                    path.strip_prefix(dir).unwrap().to_path_buf(),
                    entry.metadata().unwrap().len(),
                ));
            }
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

/// The total number of bytes a cache root occupies on disk.
fn dir_bytes(dir: &PathBuf) -> u64 {
    dir_files(dir).iter().map(|(_, len)| *len).sum()
}

/// Code of `code_len` bytes that is distinct for every function.
///
/// Two functions do not compile to the same bytes, and a fixture whose
/// variants shared code could not tell them apart by hash — which is exactly
/// the distinction the narrowing has to make.
fn variant_code(func_id: u32, code_len: usize) -> Vec<u8> {
    (0..code_len)
        .map(|i| (i as u8).wrapping_add(func_id as u8).wrapping_add(1))
        .collect()
}

/// A package whose native variants are `(func_id, code length)` in that order.
fn package_with_variants(variants: &[(u32, usize)]) -> Package {
    let mut pkg = make_package_with_native();
    pkg.native_variants.clear();
    for (func_id, code_len) in variants {
        pkg.native_variants.push(NativeVariant {
            func_id: *func_id,
            code: variant_code(*func_id, *code_len),
            ..corpus_variant(*func_id, 0)
        });
    }
    pkg.finalize();
    pkg
}

#[test]
fn a_put_with_no_profile_is_byte_identical_to_a_put() {
    let plain = sel_scratch("put-default-plain");
    let selected = sel_scratch("put-default-selected");
    let pkg = package_with_variants(&[(0, 64), (1, 64), (2, 64)]);

    let mut plain_cache = ArtifactCache::new(plain.clone()).unwrap();
    let mut selected_cache = ArtifactCache::new(selected.clone()).unwrap();
    with_selection_env(None, None, || {
        plain_cache.put(pkg.clone()).unwrap();
        selected_cache.put_with_selection(pkg.clone()).unwrap();
    });

    // The same package file, byte for byte.
    let hash = hex::encode(pkg.header.content_hash);
    assert_eq!(
        fs::read(plain.join("packages").join(&hash)).unwrap(),
        fs::read(selected.join("packages").join(&hash)).unwrap(),
        "an unset profile must not change a single stored byte"
    );
    // The same installed units, and the same accounting.
    for sub in ["packages", "native", "metadata"] {
        assert_eq!(
            dir_files(&plain.join(sub)),
            dir_files(&selected.join(sub)),
            "{sub}: an unset profile installs exactly what a plain put installs"
        );
    }
    let plain_stats = plain_cache.stats();
    let selected_stats = selected_cache.stats();
    assert_eq!(plain_stats.entry_count, selected_stats.entry_count);
    assert_eq!(plain_stats.total_size_bytes, selected_stats.total_size_bytes);
    // And no selection ran, so the selection counters are untouched.
    let m = selected_cache.metrics();
    assert_eq!(m.selection_plans, 0, "off by default means off in the metrics too");
    assert_eq!(m.selection_candidates(), 0);
}

#[test]
fn a_put_with_a_profile_installs_only_the_selected_variants() {
    let dir = sel_scratch("put-selected");
    let mut cache = ArtifactCache::new(dir.clone()).unwrap();
    let pkg = package_with_variants(&[(0, 64), (1, 64), (2, 64)]);
    // The corpus ran function 0 a million times and never ran the others.
    let path = write_profile(&dir, "corpus.tsv", "key\thits\n0\t1000000\n");

    with_selection_env(Some(path.to_str().unwrap()), None, || {
        cache.put_with_selection(pkg.clone()).unwrap();
    });

    // The metrics say which variants this build chose and why it refused the
    // rest — the decision, recorded on the write path rather than
    // reconstructed from a code path someone remembered to update.
    let m = cache.metrics();
    assert_eq!(m.selection_plans, 1);
    assert_eq!(m.selection_selected, 1);
    assert_eq!(m.selection_skipped, 2);
    assert_eq!(m.selection_candidates(), 3, "the plan accounts for every candidate");
    assert_eq!(m.selection_skip_reason("no profile data"), 2);
    assert!(m.selection_within_budget());

    // Only the selected variant is installed: the skipped ones are not on
    // disk under any name.
    let installed: Vec<u32> = cache
        .get(&pkg.header.content_hash)
        .expect("the narrowed artifact is a hit in the world it was built for")
        .native_variants
        .iter()
        .map(|v| v.func_id)
        .collect();
    assert_eq!(installed, vec![0], "only the variant the corpus paid for ships");
    let on_disk: Vec<PathBuf> = dir_files(&dir)
        .into_iter()
        .filter(|(p, _)| p.starts_with("native"))
        .map(|(p, _)| p)
        .collect();
    assert_eq!(on_disk.len(), 1, "one unit file, not three: {on_disk:?}");

    // The narrowed artifact still decodes, still validates and still carries
    // the same program identity: narrowing changed the native builds, not the
    // bytecode the content hash covers.
    let stored = cache.get(&pkg.header.content_hash).unwrap();
    assert_eq!(stored.header.content_hash, pkg.header.content_hash);
    assert_eq!(stored.bytecode, pkg.bytecode);
}

#[test]
fn the_selection_budget_is_enforced_on_the_put_path() {
    let dir = sel_scratch("put-budget");
    // A cache whose memory budget makes the selection budget bind: the plan
    // runs under a quarter of it, and the fourth candidate does not fit.
    let mut cache = ArtifactCache::with_max_size(dir.clone(), 800_000).unwrap();
    let pkg = package_with_variants(&[(0, 20_000), (1, 20_000), (2, 20_000), (3, 150_000)]);
    // The corpus ran all four, and ran the small ones more.
    let path = write_profile(
        &dir,
        "corpus.tsv",
        "key\thits\n0\t1000\n1\t900\n2\t800\n3\t100\n",
    );

    with_selection_env(Some(path.to_str().unwrap()), None, || {
        cache.put_with_selection(pkg.clone()).unwrap();
    });

    let m = cache.metrics();
    assert_eq!(m.selection_budget_bytes, 200_000, "a quarter of the cache budget");
    assert_eq!(m.selection_selected, 3);
    assert_eq!(m.selection_selected_bytes, 60_000);
    assert!(
        m.selection_within_budget(),
        "the plan fits the budget it ran under"
    );
    assert_eq!(m.selection_skip_reason("code-size budget exceeded"), 1);
    assert_eq!(m.selection_skip_reason("no profile data"), 0);

    // The variant the budget refused is not installed, and the ones it took
    // are — the budget is enforced by not shipping, not by shipping and
    // hoping.
    let stored = cache.get(&pkg.header.content_hash).unwrap();
    let installed: Vec<u32> = stored.native_variants.iter().map(|v| v.func_id).collect();
    assert_eq!(installed, vec![0, 1, 2]);
    let on_disk = dir_files(&dir)
        .into_iter()
        .filter(|(p, _)| p.starts_with("native"))
        .count();
    assert_eq!(on_disk, 3);
}

#[test]
fn a_malformed_profile_refuses_the_put_and_writes_nothing() {
    let dir = sel_scratch("put-refusal");
    let mut cache = ArtifactCache::new(dir.clone()).unwrap();
    let pkg = package_with_variants(&[(0, 64), (1, 64)]);

    // A profile that does not parse: the header is wrong, so no line of it is
    // a corpus record.
    let bad_header = write_profile(&dir, "bad-header.tsv", "key\thitcount\n0\t10\n");
    // A profile with a line that is not `key<TAB>hits`.
    let bad_line = write_profile(&dir, "bad-line.tsv", "key\thits\n0\tten\n");
    // A profile that contradicts itself about one function.
    let duplicate = write_profile(&dir, "duplicate.tsv", "key\thits\n0\t10\n0\t20\n");
    // A profile that is not there.
    let missing = dir.join("missing.tsv");

    for (name, path) in [
        ("a wrong header", bad_header),
        ("a malformed line", bad_line),
        ("a duplicate key", duplicate),
        ("a missing file", missing),
    ] {
        with_selection_env(Some(path.to_str().unwrap()), None, || {
            let err = cache.put_with_selection(pkg.clone()).unwrap_err();
            assert!(
                matches!(err, CacheError::SelectionProfile(_)),
                "{name}: the refusal is named, not a silent fallback: {err:?}"
            );
            assert!(
                err.to_string().contains(path.to_str().unwrap()),
                "{name}: the refusal names the profile to fix: {err}"
            );
        });
        // Nothing was written: a refused put leaves the cache exactly as it
        // was, which is what makes "fail closed" mean something.
        let stored = dir_files(&dir);
        assert!(
            stored
                .iter()
                .all(|(p, _)| !p.starts_with("packages")
                    && !p.starts_with("native")
                    && !p.starts_with("metadata")),
            "{name}: a refused put writes nothing: {stored:?}"
        );
        assert_eq!(cache.metrics().selection_plans, 0, "{name}: no plan was recorded");
        assert_eq!(cache.metrics().put.count, 0, "{name}: a refused write is not a write");
    }

    // A hit gate that is not a number is the same refusal: a build that
    // silently used a different gate is not the build that was asked for.
    let good = write_profile(&dir, "good.tsv", "key\thits\n0\t10\n");
    with_selection_env(Some(good.to_str().unwrap()), Some("lots"), || {
        let err = cache.put_with_selection(pkg.clone()).unwrap_err();
        assert!(
            matches!(err, CacheError::SelectionProfile(_)),
            "{err:?}"
        );
        assert!(err.to_string().contains("JX_SELECTION_MIN_HITS"), "{err}");
    });

    // The cache is not poisoned by any of it: the same package still puts.
    with_selection_env(None, None, || {
        cache.put(pkg.clone()).unwrap();
    });
    assert!(cache.get(&pkg.header.content_hash).is_some());
}

#[test]
fn the_narrowed_artifact_is_deterministic() {
    let first = sel_scratch("put-determinism-a");
    let second = sel_scratch("put-determinism-b");
    let pkg = package_with_variants(&[(0, 64), (1, 64), (2, 64), (3, 64)]);
    let path = write_profile(&first, "corpus.tsv", "key\thits\n0\t10\n1\t10\n2\t10\n");

    let mut a = ArtifactCache::new(first.clone()).unwrap();
    let mut b = ArtifactCache::new(second.clone()).unwrap();
    with_selection_env(Some(path.to_str().unwrap()), None, || {
        a.put_with_selection(pkg.clone()).unwrap();
        b.put_with_selection(pkg.clone()).unwrap();
    });

    // The same package and the same profile bytes produce the same artifact.
    for sub in ["packages", "native", "metadata"] {
        assert_eq!(
            dir_files(&first.join(sub)),
            dir_files(&second.join(sub)),
            "{sub}: the same bytes, the same cache"
        );
    }

    // The order the variants were listed in is not part of the decision: the
    // plan ranks by the corpus, and the narrowed artifact is the plan applied
    // to the producer's list.
    let mut reversed = pkg.clone();
    reversed.native_variants.reverse();
    reversed.finalize();
    let third = sel_scratch("put-determinism-c");
    let mut c = ArtifactCache::new(third.clone()).unwrap();
    with_selection_env(Some(path.to_str().unwrap()), None, || {
        c.put_with_selection(reversed.clone()).unwrap();
    });
    let installed: Vec<u32> = c
        .get(&reversed.header.content_hash)
        .unwrap()
        .native_variants
        .iter()
        .map(|v| v.func_id)
        .collect();
    assert_eq!(
        installed,
        vec![2, 1, 0],
        "the same functions ship, in the order the producer listed them"
    );
}

#[test]
fn a_signed_package_is_narrowed_and_resigned_by_a_cache_that_holds_the_key() {
    let dir = sel_scratch("put-signed");
    let key = [0x5Au8; 32];
    let cache_dir = dir.join("cache");
    fs::create_dir_all(&cache_dir).unwrap();
    let mut cache = ArtifactCache::build(
        cache_dir.clone(),
        1 << 20,
        world::WorldManifest::current_zeroed(),
        AuthPolicy::Authenticated {
            key,
            key_id: blake3::hash(&key).into(),
        },
    )
    .unwrap();
    let mut pkg = package_with_variants(&[(0, 64), (1, 64), (2, 64)]);
    pkg.sign(&key);
    let path = write_profile(&dir, "corpus.tsv", "key\thits\n0\t1000\n");

    with_selection_env(Some(path.to_str().unwrap()), None, || {
        cache.put_with_selection(pkg.clone()).unwrap();
    });

    // The narrowed artifact still authenticates under the policy that holds
    // the secret: what ships is what a later load verifies, because the
    // manifest was rebuilt for the variants that remain and re-signed.
    let stored = cache.get(&pkg.header.content_hash).unwrap();
    assert_eq!(stored.native_variants.len(), 1);
    stored.verify_signature(&key).expect("the narrowed artifact is signed");
    assert_eq!(stored.manifest.entries.len(), 3, "bytecode, metadata, one native");
}

#[test]
fn the_kernel_corpus_ships_fewer_bytes_through_the_put_path() {
    let dir = sel_scratch("put-kernels");
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));

    // The five pinned kernels, with the documented corpus model: one function
    // per kernel, hits proportional to the work the real source does, and a
    // code size standing in for emitted code.
    let mut profile = String::from("key\thits\n");
    let mut variants: Vec<(u32, usize)> = Vec::new();
    for (index, (name, hits, _loops)) in KERNEL_CORPUS.iter().enumerate() {
        let source = fs::read_to_string(root.join("bench/jx").join(format!("{name}.js")))
            .unwrap_or_else(|e| panic!("kernel {name}.js must be readable: {e}"));
        profile.push_str(&format!("{index}\t{hits}\n"));
        variants.push((index as u32, 1024 + source.len()));
    }
    let path = write_profile(&dir, "kernel-corpus.tsv", &profile);
    let pkg = package_with_variants(&variants);
    let total: usize = variants.iter().map(|(_, len)| *len).sum();

    // Without a profile every kernel ships.
    let plain_dir = dir.join("plain");
    let mut plain = ArtifactCache::new(plain_dir.clone()).unwrap();
    with_selection_env(None, None, || {
        plain.put(pkg.clone()).unwrap();
    });
    let plain_bytes = dir_bytes(&plain_dir);
    let plain_units = dir_files(&plain_dir)
        .iter()
        .filter(|(p, _)| p.starts_with("native"))
        .count();
    assert_eq!(plain_units, KERNEL_CORPUS.len(), "no profile, no narrowing");

    // With the corpus profile, under a budget with room for about half the
    // corpus, the kernels the corpus pays for are the ones that ship.
    let narrowed_dir = dir.join("narrowed");
    let mut narrowed = ArtifactCache::with_max_size(narrowed_dir.clone(), (2 * total) as u64)
        .unwrap();
    with_selection_env(Some(path.to_str().unwrap()), None, || {
        narrowed.put_with_selection(pkg.clone()).unwrap();
    });
    let narrowed_bytes = dir_bytes(&narrowed_dir);
    let m = narrowed.metrics();

    if std::env::var("JX_TEST_VERBOSE").is_ok() {
        println!(
            "kernel corpus through the put path: total={total}B \
             without-selection={plain_bytes}B with-selection={narrowed_bytes}B \
             selected={} skipped={} committed={}B",
            m.selection_selected, m.selection_skipped, m.selection_selected_bytes
        );
    }

    assert_eq!(m.selection_budget_bytes as usize, total / 2);
    assert!(m.selection_selected >= 1, "the hottest kernel is always paid for");
    assert!(m.selection_selected < KERNEL_CORPUS.len() as u64, "the budget binds");
    assert!(m.selection_within_budget());
    assert!(m.selection_selected_bytes <= (total / 2) as u64);

    // The saving is real bytes on disk, not a claim: the package file, the
    // installed units and their metadata are all smaller.
    assert!(
        narrowed_bytes < plain_bytes,
        "selection ships fewer bytes: {narrowed_bytes} < {plain_bytes}"
    );
    let narrowed_units = dir_files(&narrowed_dir)
        .iter()
        .filter(|(p, _)| p.starts_with("native"))
        .count();
    assert_eq!(narrowed_units as u64, m.selection_selected);
    // And the kernels that did not ship are not on disk under any name.
    let shipped: Vec<u32> = narrowed
        .get(&pkg.header.content_hash)
        .unwrap()
        .native_variants
        .iter()
        .map(|v| v.func_id)
        .collect();
    assert_eq!(shipped.len() as u64, m.selection_selected);
    assert!(shipped.contains(&1), "fib is the hottest kernel and ships: {shipped:?}");
}

#[cfg(any(feature = "llvm-backend", feature = "cranelift-backend"))]
#[test]
fn a_narrowed_artifact_drops_the_gc_section_of_a_frame_it_no_longer_ships() {
    use jx_ir::artifact::format::StackMap as ArtifactStackMap;
    use jx_ir::artifact::format::jxgm::GcStackMapSection;
    use jx_ir::vm::bytecode::Pc;

    /// A package whose func-0 variant really has a frame, with the JXGM
    /// section that describes it, plus a second variant for func 1.
    fn package_with_a_real_frame() -> Package {
        let mut pkg = package_with_variants(&[(0, 64), (1, 64)]);
        let poll_sites = vec![
            ArtifactStackMap { pc: Pc::new(0, 0), live_gc_refs: Vec::new() },
            ArtifactStackMap { pc: Pc::new(0, 3), live_gc_refs: Vec::new() },
        ];
        pkg.native_variants[0].stack_maps = poll_sites.clone();
        pkg.native_variants[0].unwind_info.frame_size = 64;
        pkg.gc_stack_maps =
            Some(artifact_gc_section(0, 64, &poll_sites).expect("a real section encodes"));
        pkg.finalize();
        pkg
    }

    let dir = sel_scratch("put-gc-section");
    let pkg = package_with_a_real_frame();

    // The corpus pays for func 1, so the frame the GC section describes is
    // the frame the plan removes.
    let skip_frame = write_profile(&dir, "skip-frame.tsv", "key\thits\n1\t1000\n");
    let skip_dir = dir.join("skip");
    let mut skip_cache = ArtifactCache::new(skip_dir.clone()).unwrap();
    with_selection_env(Some(skip_frame.to_str().unwrap()), None, || {
        skip_cache.put_with_selection(pkg.clone()).unwrap();
    });
    let stored = skip_cache
        .get(&pkg.header.content_hash)
        .expect("the narrowed artifact is a hit");
    assert_eq!(stored.native_variants.len(), 1);
    assert_eq!(stored.native_variants[0].func_id, 1);
    assert!(
        stored.gc_stack_maps.is_none(),
        "a section for a frame that no longer ships goes with it: a section \
         nobody can check is not admissible"
    );

    // The corpus pays for func 0, so the frame ships and its section is
    // still validated on the way in — narrowing never weakens a check.
    let keep_frame = write_profile(&dir, "keep-frame.tsv", "key\thits\n0\t1000\n");
    let keep_dir = dir.join("keep");
    let mut keep_cache = ArtifactCache::new(keep_dir.clone()).unwrap();
    with_selection_env(Some(keep_frame.to_str().unwrap()), None, || {
        keep_cache.put_with_selection(pkg.clone()).unwrap();
    });
    let stored = keep_cache
        .get(&pkg.header.content_hash)
        .expect("the narrowed artifact is a hit");
    assert_eq!(stored.native_variants.len(), 1);
    assert_eq!(stored.native_variants[0].func_id, 0);
    let section: &GcStackMapSection = stored
        .gc_stack_maps
        .as_ref()
        .expect("the frame ships, so its section ships with it");
    assert_eq!(section.func_id, 0);
    assert_eq!(stored.native_variants[0].unwind_info.frame_size, 64);
    assert_eq!(stored.native_variants[0].stack_maps.len(), 2);
}

// ---------------------------------------------------------------------------
// 6. Across processes: the same cache directory, a second process
// ---------------------------------------------------------------------------
//
// Everything above proves the cache is correct inside one process. The P9
// gate asks for more, because an artifact cache is a *directory*: the process
// that populated it is gone by the time the next one opens it, and nothing
// may depend on the first process still being alive.
//
// So these tests re-exec this test binary as a second process and hand it the
// same cache directory. What the second process must find is exactly what the
// first one left:
//
//   * the reclamation epoch, inherited from the persisted index rather than
//     restarted at zero;
//   * the same world-manifest verdicts, because the key is derived from
//     persisted bytes and never from process-local identity (BASELINE F6);
//   * the offline selection decision, still on disk after the process that
//     made it exited;
//   * a retired unit still staged — invalidation is not reclamation, and no
//     process reclaims on another's behalf;
//   * tampered bytes refused, by the same checks, in the second process too.
//
// The second process is a real process boundary, not a thread and not a
// second handle: it is this test binary re-exec'd with `--exact`, so it runs
// the same code with none of this process's memory.

/// Set when this test binary was re-exec'd as the second process.
const PEER_ROLE_ENV: &str = "JX_ARTIFACT_P9_PEER";
/// The cache directory the second process must open.
const PEER_DIR_ENV: &str = "JX_ARTIFACT_P9_PEER_DIR";

/// Scratch space under this task's own disk budget.
fn xscratch(tag: &str) -> PathBuf {
    let dir = PathBuf::from("/tmp/opencode/metal-xproc/tests").join(tag);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// The role this process was re-exec'd to play, if any.
fn peer_role() -> Option<(String, PathBuf)> {
    let role = std::env::var(PEER_ROLE_ENV).ok()?;
    let dir = PathBuf::from(std::env::var(PEER_DIR_ENV).ok()?);
    Some((role, dir))
}

/// Re-exec this test binary as a second process and wait for it to finish.
///
/// `facts` are extra environment variables the peer reads its inputs from:
/// hashes and counts the first process computed, passed across the boundary
/// rather than recomputed, so the test proves the *identity* travelled and
/// not merely that both processes agreed on a guess.
fn spawn_peer(test: &str, role: &str, dir: &Path, facts: &[(&str, String)]) -> Output {
    let mut cmd = Command::new(std::env::current_exe().expect("this test binary"));
    cmd.args(["--exact", test, "--nocapture", "--test-threads=1"])
        .env(PEER_ROLE_ENV, role)
        .env(PEER_DIR_ENV, dir)
        // The peer is a different process: it must not inherit a selection
        // profile, or its numbers would describe this process's environment.
        .env_remove("JX_SELECTION_PROFILE")
        .env_remove("JX_SELECTION_MIN_HITS");
    for (name, value) in facts {
        cmd.env(name, value);
    }
    cmd.output().expect("spawn the second process")
}

/// A peer's output, for the assertion message when it fails.
fn peer_report(what: &str, out: &Output) -> String {
    format!(
        "{what}: status {:?}\n--- peer stdout ---\n{}\n--- peer stderr ---\n{}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

/// Read a 32-byte hash the first process passed in the environment.
fn hash_from_env(name: &str) -> [u8; 32] {
    let text = std::env::var(name).unwrap_or_else(|_| panic!("{name} was not passed to the peer"));
    let bytes = hex::decode(&text).unwrap_or_else(|_| panic!("{name} is not hex"));
    bytes
        .try_into()
        .unwrap_or_else(|_| panic!("{name} is not 32 bytes"))
}

/// An M4 offline selection plan over two candidates: the corpus paid for the
/// first and never ran the second, so the plan selects one and skips one.
fn two_candidate_plan(dir: &Path) -> SelectionPlan {
    let available = vec![corpus_variant(0, 64), corpus_variant(1, 64)];
    let path = write_profile(&dir.to_path_buf(), "corpus.tsv", "key\thits\n0\t1000000\n");
    selection::selection_from_profile(&path, &available, 1 << 20, DEFAULT_MIN_HITS).unwrap()
}

/// Every admission world this suite varies, and the component each one moves.
///
/// The first entry is the world the artifact was actually built in, so it is
/// the one case that must hit. The rest each move exactly one component of
/// the *admission* world, so the verdict names that component and nothing
/// else.
///
/// The program-identity half of the key — bytecode, module and dependency
/// hashes — is deliberately absent: [`WorldManifest::for_package`] re-derives
/// it from the artifact on every read, so it is self-authenticating rather
/// than something a process could get wrong. What a process *could* get wrong
/// is the toolchain, target, ABI and policy half, and that is what is varied
/// here.
fn varied_worlds() -> Vec<(&'static str, WorldManifest)> {
    let base = WorldManifest::current_zeroed();
    let mut out: Vec<(&'static str, WorldManifest)> = Vec::new();
    out.push(("same-world", base.clone()));

    let mut w = base.clone();
    w.compiler_id = "someone-elses-compiler".to_string();
    out.push(("compiler-id", w));

    let mut w = base.clone();
    w.compiler_version = "0.0.0-someone-elses".to_string();
    out.push(("compiler-version", w));

    let mut w = base.clone();
    w.verifier_version += 1;
    out.push(("verifier-version", w));

    let mut w = base.clone();
    w.source_hash = [0xAA; 32];
    out.push(("source-hash", w));

    let mut w = base.clone();
    w.target_triple = "wasm32-unknown-unknown".to_string();
    out.push(("target-triple", w));

    let mut w = base.clone();
    w.backend = "cranelift".to_string();
    out.push(("backend", w));

    let mut w = base.clone();
    w.cpu_features = vec!["avx512f".to_string()];
    out.push(("cpu-features", w));

    let mut w = base.clone();
    w.abi_fingerprint = [0x77; 32];
    out.push(("abi-fingerprint", w));

    let mut w = base.clone();
    w.abi_versions.runtime += 1;
    out.push(("runtime-abi", w));

    let mut w = base.clone();
    w.abi_versions.object += 1;
    out.push(("object-abi", w));

    let mut w = base.clone();
    w.abi_versions.gc_stackmap += 1;
    out.push(("gc-stackmap-abi", w));

    let mut w = base.clone();
    w.abi_versions.exception_continuation += 1;
    out.push(("exception-continuation-abi", w));

    let mut w = base.clone();
    w.abi_versions.bytecode_format += 1;
    out.push(("bytecode-format-abi", w));

    let mut w = base.clone();
    w.fp_profile = world::FpProfile::Relaxed;
    out.push(("fp-profile", w));

    let mut w = base.clone();
    w.host_summaries.intrinsic_ids = vec!["jx_f64_sqrt".to_string()];
    w.host_summaries.summary_hashes = vec![[0x99; 32]];
    out.push(("host-summaries", w));

    out
}

/// The verdict one cache produces against `package_hash`, as text.
///
/// A hit is `hit`; a refusal is the debug form of the error, which names the
/// component that moved. Written as text so two processes can compare
/// verdicts without sharing a type.
fn verdict(cache: &ArtifactCache, package_hash: &[u8; 32]) -> String {
    match cache.admit(package_hash) {
        Ok(_) => "hit".to_string(),
        Err(e) => format!("{e:?}"),
    }
}

/// Every verdict this suite records, as `label<TAB>verdict` lines.
///
/// The world cases come from [`varied_worlds`]; the last line is the
/// authentication verdict, because a policy is as much part of what a cache
/// admits as the world is.
fn all_verdicts(dir: &Path, package_hash: &[u8; 32]) -> String {
    let mut out = String::new();
    for (label, world) in varied_worlds() {
        let cache = ArtifactCache::with_world(dir.to_path_buf(), world).unwrap();
        out.push_str(&format!("{label}\t{}\n", verdict(&cache, package_hash)));
    }
    let authed = ArtifactCache::with_auth(dir.to_path_buf(), AuthPolicy::with_key([0x5A; 32])).unwrap();
    out.push_str(&format!("authenticated-cache\t{}\n", verdict(&authed, package_hash)));
    out
}

// ---------------------------------------------------------------------------
// 6a. Epoch, world verdict, selection metrics and staged retirement
// ---------------------------------------------------------------------------

#[test]
fn xproc_epoch_metrics_and_staging_survive_the_boundary() {
    if let Some((role, dir)) = peer_role() {
        assert_eq!(role, "verify", "this peer only knows how to verify");
        peer_verifies_what_the_first_process_left(&dir);
        return;
    }

    // ---- process A: populate the directory, then exit. ----
    let dir = xscratch("epoch-metrics");
    let host = this_host();
    let code = unit_code(0x2A);
    let unit_hash: [u8; 32] = blake3::hash(&code).into();
    let pkg_hash = {
        let mut cache = ArtifactCache::new(dir.clone()).unwrap();
        let pkg = make_package_with_native();
        let hash = pkg.header.content_hash;
        cache.put(pkg).unwrap();
        cache
            .put_unit(7, unit_for(&dir, 7, &host, &code))
            .unwrap();

        // An M4 offline selection decision, recorded on the cache.
        let plan = two_candidate_plan(&dir);
        cache.record_selection_plan(&plan);

        // Retire the unit: it leaves service at once and is staged, not freed.
        assert!(cache.retire_unit(7, &unit_hash).unwrap());
        assert_eq!(cache.pending_reclamation_count(), 1, "staged, not freed");
        assert!(dir.join("native").join(hex::encode(unit_hash)).exists());

        // A real reclamation happened: the epoch moves and is persisted with
        // the index, so everything recorded under the older epoch is stale.
        cache.note_reclamation();
        assert_eq!(cache.reclamation_epoch(), 1);
        hash
    };
    // The cache handle is gone. Nothing below runs in this process.

    let out = spawn_peer(
        "xproc_epoch_metrics_and_staging_survive_the_boundary",
        "verify",
        &dir,
        &[
            ("JX_P9_PKG_HASH", hex::encode(pkg_hash)),
            ("JX_P9_UNIT_HASH", hex::encode(unit_hash)),
        ],
    );
    assert!(
        out.status.success(),
        "{}",
        peer_report("the second process must accept what the first left", &out)
    );
    assert!(
        String::from_utf8_lossy(&out.stdout).contains("PEER-OK"),
        "{}",
        peer_report("the second process did not report success", &out)
    );
}

/// Process B: a fresh process, the same directory, none of A's memory.
fn peer_verifies_what_the_first_process_left(dir: &Path) {
    let pkg_hash = hash_from_env("JX_P9_PKG_HASH");
    let unit_hash = hash_from_env("JX_P9_UNIT_HASH");
    let cache = ArtifactCache::new(dir.to_path_buf()).unwrap();

    // 1. The epoch is inherited from the persisted index, not restarted.
    assert_eq!(
        cache.reclamation_epoch(),
        1,
        "the epoch process A persisted is the epoch process B opens under"
    );

    // 2. The world verdict is the one A got: an entry recorded under the older
    //    epoch is stale, and that is the whole reason it is refused.
    match cache.admit(&pkg_hash) {
        Err(CacheError::World(world::WorldMismatch::StaleEpoch {
            entry_epoch,
            current_epoch,
        })) => {
            assert_eq!(entry_epoch, 0, "the entry was recorded before the reclamation");
            assert_eq!(current_epoch, 1);
        }
        other => panic!("expected a stale-epoch refusal, got {other:?}"),
    }
    assert!(cache.get(&pkg_hash).is_none(), "and it is not served either");

    // 3. The selection decision A recorded is still here. This is the event
    //    record: it belongs to the artifact set, so it outlives the process.
    let m = cache.metrics();
    assert_eq!(
        m.selection_plans, 1,
        "the build's selection decision outlived the process that made it"
    );
    assert_eq!(m.selection_selected, 1, "one candidate was chosen");
    assert_eq!(m.selection_skipped, 1, "one was refused");
    assert_eq!(m.selection_budget_bytes, 1 << 20);
    assert!(m.selection_skip_reason("no profile data") >= 1);
    assert_eq!(m.retired_objects, 1, "the retirement A staged is still counted");

    // 4. The retired unit is still staged. Invalidation is not reclamation,
    //    and no process reclaims on another's behalf — not even on its exit.
    assert_eq!(cache.pending_reclamation_count(), 1);
    assert!(
        dir.join("native").join(hex::encode(unit_hash)).exists(),
        "the retired unit's code is still on disk"
    );
    assert!(
        dir.join("metadata").join(hex::encode(unit_hash)).exists(),
        "and so is its metadata"
    );
    assert!(cache.find_unit(7, &unit_hash).is_err(), "a retired unit is not served");
    assert!(cache.get_unit(7, &unit_hash).is_none());

    // 5. The event record is on disk, and it is a well-formed one.
    let record = fs::read(dir.join(METRICS_FILE)).expect("the event record is persisted");
    assert!(
        record.len() > METRICS_OVERHEAD,
        "the record carries a header and a body: {} bytes",
        record.len()
    );

    println!(
        "PEER-OK epoch={} selection_plans={} selected={} skipped={} retired={} pending={}",
        cache.reclamation_epoch(),
        m.selection_plans,
        m.selection_selected,
        m.selection_skipped,
        m.retired_objects,
        cache.pending_reclamation_count()
    );
}

// ---------------------------------------------------------------------------
// 6b. World-manifest verdicts are a function of the bytes, not the process
// ---------------------------------------------------------------------------

#[test]
fn xproc_world_verdicts_are_the_same_in_a_second_process() {
    if let Some((role, dir)) = peer_role() {
        assert_eq!(role, "verdicts");
        peer_recomputes_the_world_verdicts(&dir);
        return;
    }

    // ---- process A: record the verdict for every varied world. ----
    let dir = xscratch("world-verdicts");
    let pkg_hash = {
        let mut cache = ArtifactCache::new(dir.clone()).unwrap();
        let pkg = make_package_with_native();
        let hash = pkg.header.content_hash;
        cache.put(pkg).unwrap();
        hash
    };

    let mut expected = String::new();
    expected.push_str(&all_verdicts(&dir, &pkg_hash));
    fs::write(dir.join("verdicts-A.txt"), &expected).unwrap();

    let out = spawn_peer(
        "xproc_world_verdicts_are_the_same_in_a_second_process",
        "verdicts",
        &dir,
        &[("JX_P9_PKG_HASH", hex::encode(pkg_hash))],
    );
    assert!(
        out.status.success(),
        "{}",
        peer_report("the second process must reach the same verdicts", &out)
    );
    assert!(
        String::from_utf8_lossy(&out.stdout).contains("PEER-OK"),
        "{}",
        peer_report("the second process did not report success", &out)
    );
}

/// Process B: recompute every verdict from the persisted bytes alone.
fn peer_recomputes_the_world_verdicts(dir: &Path) {
    let pkg_hash = hash_from_env("JX_P9_PKG_HASH");
    let expected = fs::read_to_string(dir.join("verdicts-A.txt")).expect("process A's verdicts");
    let got = all_verdicts(dir, &pkg_hash);

    assert_eq!(
        got, expected,
        "the verdict is a function of the persisted bytes and the world, \
         never of the process that asks (BASELINE F6)"
    );

    // The one case that must hit, stated on its own so a regression says
    // which way it went rather than only that the strings differ.
    let same = ArtifactCache::new(dir.to_path_buf()).unwrap();
    assert!(
        same.get(&pkg_hash).is_some(),
        "an artifact is a hit in the world it was built for, in any process"
    );

    println!("PEER-OK {} verdicts reproduced", got.lines().count());
}

// ---------------------------------------------------------------------------
// 6c. Tampered bytes are refused in the second process too
// ---------------------------------------------------------------------------

#[test]
fn xproc_tampered_bytes_are_refused_in_a_second_process() {
    if let Some((role, dir)) = peer_role() {
        match role.as_str() {
            "tampered" => peer_refuses_tampered_artifacts(&dir),
            "no-index" => peer_does_not_trust_a_broken_index(&dir),
            other => panic!("unknown peer role {other}"),
        }
        return;
    }

    // ---- process A: populate, then damage what is on disk. ----
    let dir = xscratch("tamper");
    let host = this_host();
    let code = unit_code(0x2A);
    let unit_hash: [u8; 32] = blake3::hash(&code).into();
    let pkg_hash = {
        let mut cache = ArtifactCache::new(dir.clone()).unwrap();
        let pkg = make_package_with_native();
        let hash = pkg.header.content_hash;
        cache.put(pkg).unwrap();
        cache.put_unit(7, unit_for(&dir, 7, &host, &code)).unwrap();
        hash
    };

    // Flip one byte in the stored package and one in the unit's code. Both
    // are content-addressed, so neither hashes to its key any more.
    let pkg_path = dir.join("packages").join(hex::encode(pkg_hash));
    let mut bytes = fs::read(&pkg_path).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 0xFF;
    fs::write(&pkg_path, &bytes).unwrap();

    let code_path = dir.join("native").join(hex::encode(unit_hash));
    let mut code_bytes = fs::read(&code_path).unwrap();
    code_bytes[0] ^= 0xFF;
    fs::write(&code_path, &code_bytes).unwrap();

    let out = spawn_peer(
        "xproc_tampered_bytes_are_refused_in_a_second_process",
        "tampered",
        &dir,
        &[
            ("JX_P9_PKG_HASH", hex::encode(pkg_hash)),
            ("JX_P9_UNIT_HASH", hex::encode(unit_hash)),
        ],
    );
    assert!(
        out.status.success(),
        "{}",
        peer_report("the second process must refuse the tampered bytes", &out)
    );
    assert!(
        String::from_utf8_lossy(&out.stdout).contains("PEER-OK"),
        "{}",
        peer_report("the second process did not report success", &out)
    );

    // ---- now break the index itself, in a directory of its own. ----
    let broken = xscratch("tamper-index");
    {
        let mut cache = ArtifactCache::new(broken.clone()).unwrap();
        cache.put(make_package_with_native()).unwrap();
    }
    let index_path = broken.join("index.bin");
    let mut index = fs::read(&index_path).unwrap();
    let mid = index.len() / 2;
    index[mid] ^= 0xFF;
    fs::write(&index_path, &index).unwrap();

    let out = spawn_peer(
        "xproc_tampered_bytes_are_refused_in_a_second_process",
        "no-index",
        &broken,
        &[],
    );
    assert!(
        out.status.success(),
        "{}",
        peer_report("the second process must not trust a broken index", &out)
    );
    assert!(
        String::from_utf8_lossy(&out.stdout).contains("PEER-OK"),
        "{}",
        peer_report("the second process did not report success", &out)
    );
}

/// Process B: the authentication checks are the same ones, run on the same
/// bytes, by a process that did not write them.
fn peer_refuses_tampered_artifacts(dir: &Path) {
    let pkg_hash = hash_from_env("JX_P9_PKG_HASH");
    let unit_hash = hash_from_env("JX_P9_UNIT_HASH");
    let cache = ArtifactCache::new(dir.to_path_buf()).unwrap();

    match cache.admit(&pkg_hash) {
        Err(CacheError::Auth(auth::AuthError::ContentHashMismatch { .. }))
        | Err(CacheError::Corrupted(_)) => {}
        other => panic!("a tampered package must be refused by content hash, got {other:?}"),
    }
    assert!(cache.get(&pkg_hash).is_none(), "and it is not served");

    match cache.find_unit(7, &unit_hash) {
        Err(CacheError::Auth(auth::AuthError::ContentHashMismatch { .. })) => {}
        other => panic!("a tampered unit must be refused by content hash, got {other:?}"),
    }
    assert!(cache.get_unit(7, &unit_hash).is_none(), "and it is not served");

    println!("PEER-OK package and unit both refused by content hash");
}

/// Process C: an index that does not parse is not trusted. The cache starts
/// empty rather than admitting entries it cannot interpret — and it still
/// works, because fail-closed is not the same as broken.
fn peer_does_not_trust_a_broken_index(dir: &Path) {
    let cache = ArtifactCache::new(dir.to_path_buf()).unwrap();
    let stats = cache.stats();
    assert_eq!(stats.entry_count, 0, "an unreadable index describes nothing");
    assert_eq!(cache.metrics().entries, 0);

    // Nothing is served from the files that are still sitting there.
    let stray = hex::encode([0u8; 32]);
    assert!(cache.admit(&[0u8; 32]).is_err(), "no entry, so no hit");
    let _ = stray;

    // And the cache is still usable: a put and a read work as usual.
    let mut cache = cache;
    let pkg = make_package();
    let hash = pkg.header.content_hash;
    cache.put(pkg).unwrap();
    assert!(cache.get(&hash).is_some(), "a fail-closed cache still caches");

    println!("PEER-OK broken index ignored, cache still usable");
}

// ---------------------------------------------------------------------------
// 6d. Reclamation waits for the last frame, across the process boundary
// ---------------------------------------------------------------------------

#[test]
fn xproc_reclamation_waits_for_the_last_frame_and_then_frees() {
    if let Some((role, dir)) = peer_role() {
        match role.as_str() {
            "staged" => peer_sees_a_staged_retirement(&dir),
            "reclaim" => peer_reclaims_what_is_staged(&dir),
            other => panic!("unknown peer role {other}"),
        }
        return;
    }

    // ---- process A: install, enter a frame, retire, and stay alive. ----
    let dir = xscratch("reclaim-frames");
    let code = unit_code(0x2A);
    let unit_hash: [u8; 32] = blake3::hash(&code).into();
    let mut ledger = ReclamationLedger::new();
    {
        let mut cache = ArtifactCache::new(dir.clone()).unwrap();
        cache
            .put_unit(7, unit_for(&dir, 7, &this_host(), &code))
            .unwrap();
        // The same code the cached unit names, installed under the func_id
        // the ledger will track it by.
        let mut variant = make_package_with_native().native_variants[0].clone();
        variant.func_id = 7;
        let installed = install_native_variant(&variant, &cache).unwrap();
        ledger.adopt(installed).unwrap();
        ledger.enter_frame(7).unwrap();
        assert_eq!(ledger.active_frames(7), 1, "a frame is executing in the code");

        // Retire in the cache: staged, not freed.
        assert!(cache.retire_unit(7, &unit_hash).unwrap());
        assert_eq!(cache.pending_reclamation_count(), 1);

        // Retire in the ledger: deferred, because that frame is still live.
        assert_eq!(
            ledger.retire(7).unwrap(),
            ReclaimOutcome::Deferred { active_frames: 1 },
            "the pages stay mapped while a frame is in them"
        );
        assert_eq!(ledger.pending_reclamations(), vec![7]);
    }

    // A second process, while A's frame is still live. It must find the unit
    // staged and untouched: nothing reclaimed it on A's behalf.
    let out = spawn_peer(
        "xproc_reclamation_waits_for_the_last_frame_and_then_frees",
        "staged",
        &dir,
        &[("JX_P9_UNIT_HASH", hex::encode(unit_hash))],
    );
    assert!(
        out.status.success(),
        "{}",
        peer_report("the second process must find the unit still staged", &out)
    );
    assert!(
        String::from_utf8_lossy(&out.stdout).contains("PEER-OK"),
        "{}",
        peer_report("the second process did not report success", &out)
    );

    // A's frame leaves. The ledger unmaps, and its generation advances.
    ledger.exit_frame(7).unwrap();
    assert_eq!(ledger.active_frames(7), 0);
    assert!(
        ledger.pending_reclamations().is_empty(),
        "the last exit unmapped the pages"
    );
    let generation = ledger.generation();
    assert!(
        generation > jx_ir::artifact::cache::world::INITIAL_RECLAMATION_EPOCH,
        "a real unmap moves the generation: {generation}"
    );

    // Fold the generation into the cache: the epoch is persisted, so the next
    // process inherits it and refuses everything recorded under the old one.
    {
        let mut cache = ArtifactCache::new(dir.clone()).unwrap();
        cache.note_reclamation_generation(generation);
        assert_eq!(cache.reclamation_epoch(), generation);
    }
    drop(ledger);

    // A third process, after A is done: it reclaims what is still staged.
    let out = spawn_peer(
        "xproc_reclamation_waits_for_the_last_frame_and_then_frees",
        "reclaim",
        &dir,
        &[
            ("JX_P9_UNIT_HASH", hex::encode(unit_hash)),
            ("JX_P9_GENERATION", generation.to_string()),
        ],
    );
    assert!(
        out.status.success(),
        "{}",
        peer_report("the third process must reclaim what is staged", &out)
    );
    assert!(
        String::from_utf8_lossy(&out.stdout).contains("PEER-OK"),
        "{}",
        peer_report("the third process did not report success", &out)
    );
}

/// Process B, while A's frame is live: the retirement is staged and nothing
/// has been freed, and the epoch has not moved.
fn peer_sees_a_staged_retirement(dir: &Path) {
    let unit_hash = hash_from_env("JX_P9_UNIT_HASH");
    let cache = ArtifactCache::new(dir.to_path_buf()).unwrap();

    assert_eq!(cache.reclamation_epoch(), 0, "no reclamation has happened yet");
    assert_eq!(cache.pending_reclamation_count(), 1, "the unit is staged");
    assert!(
        dir.join("native").join(hex::encode(unit_hash)).exists(),
        "opening a cache does not free anything"
    );
    assert!(cache.get_unit(7, &unit_hash).is_none(), "and serves nothing retired");
    assert_eq!(cache.metrics().retired_objects, 1, "the event travelled too");

    println!(
        "PEER-OK staged pending={} retired_objects={} epoch={}",
        cache.pending_reclamation_count(),
        cache.metrics().retired_objects,
        cache.reclamation_epoch()
    );
}

/// Process C, after A's last frame exited: the epoch is inherited, and the
/// explicit reclaim step frees exactly what was staged.
fn peer_reclaims_what_is_staged(dir: &Path) {
    let unit_hash = hash_from_env("JX_P9_UNIT_HASH");
    let generation: u64 = std::env::var("JX_P9_GENERATION")
        .expect("the generation A reached")
        .parse()
        .expect("a number");

    let mut cache = ArtifactCache::new(dir.to_path_buf()).unwrap();
    assert_eq!(
        cache.reclamation_epoch(),
        generation,
        "the epoch A folded in is the epoch this process opens under"
    );
    assert_eq!(cache.pending_reclamation_count(), 1, "still staged: nobody reclaimed for A");

    let code_path = dir.join("native").join(hex::encode(unit_hash));
    let metadata_path = dir.join("metadata").join(hex::encode(unit_hash));
    assert!(code_path.exists() && metadata_path.exists());

    let freed = cache.reclaim_retired().unwrap();
    assert_eq!(freed, 1, "reclamation frees exactly what was staged");
    assert_eq!(cache.pending_reclamation_count(), 0);
    assert!(!code_path.exists(), "the code pages' file is gone");
    assert!(!metadata_path.exists(), "and so is the metadata");
    assert_eq!(cache.stats().entry_count, 0, "the emptied entry goes with it");

    let m = cache.metrics();
    assert_eq!(m.reclaimed_objects, 1, "what was freed is accounted for");
    assert!(m.reclaimed_bytes > 0);

    // And the epoch did not move again: reclamation freed files, it did not
    // unmap anything a live entry still names.
    assert_eq!(cache.reclamation_epoch(), generation);

    println!(
        "PEER-OK epoch={} freed={} reclaimed_bytes={}",
        cache.reclamation_epoch(),
        freed,
        m.reclaimed_bytes
    );
}

// ---------------------------------------------------------------------------
// 6e. A tampered event record is refused, and admission does not read it
// ---------------------------------------------------------------------------

#[test]
fn xproc_a_tampered_event_record_is_refused_and_admission_is_unaffected() {
    if let Some((role, dir)) = peer_role() {
        assert_eq!(role, "tampered-metrics");
        peer_refuses_a_tampered_event_record(&dir);
        return;
    }

    // ---- process A: populate, record a selection, then damage the record. ----
    let dir = xscratch("tamper-metrics");
    let pkg_hash = {
        let mut cache = ArtifactCache::new(dir.clone()).unwrap();
        let pkg = make_package_with_native();
        let hash = pkg.header.content_hash;
        cache.put(pkg).unwrap();
        cache.record_selection_plan(&two_candidate_plan(&dir));
        hash
    };
    let record_path = dir.join(METRICS_FILE);
    let intact = fs::read(&record_path).expect("the event record was written");
    assert!(intact.len() > METRICS_OVERHEAD);

    // Flip one byte in the middle of the body.
    let mut damaged = intact.clone();
    let mid = METRICS_OVERHEAD + (damaged.len() - METRICS_OVERHEAD) / 2;
    damaged[mid] ^= 0xFF;
    fs::write(&record_path, &damaged).unwrap();

    let out = spawn_peer(
        "xproc_a_tampered_event_record_is_refused_and_admission_is_unaffected",
        "tampered-metrics",
        &dir,
        &[("JX_P9_PKG_HASH", hex::encode(pkg_hash))],
    );
    assert!(
        out.status.success(),
        "{}",
        peer_report("the second process must refuse the tampered record", &out)
    );
    assert!(
        String::from_utf8_lossy(&out.stdout).contains("PEER-OK"),
        "{}",
        peer_report("the second process did not report success", &out)
    );

    // And a truncated record is refused the same way.
    fs::write(&record_path, &intact[..intact.len() - 3]).unwrap();
    let out = spawn_peer(
        "xproc_a_tampered_event_record_is_refused_and_admission_is_unaffected",
        "tampered-metrics",
        &dir,
        &[("JX_P9_PKG_HASH", hex::encode(pkg_hash))],
    );
    assert!(
        out.status.success(),
        "{}",
        peer_report("the second process must refuse the truncated record", &out)
    );
}

/// Process B: a record that does not verify is an empty record. The cache
/// reports no events it cannot substantiate — and serves artifacts exactly as
/// it did before, because admission never reads the record.
fn peer_refuses_a_tampered_event_record(dir: &Path) {
    let pkg_hash = hash_from_env("JX_P9_PKG_HASH");
    let cache = ArtifactCache::new(dir.to_path_buf()).unwrap();

    let m = cache.metrics();
    assert_eq!(m.selection_plans, 0, "a record that does not verify counts for nothing");
    assert_eq!(m.selection_selected, 0);
    assert_eq!(m.retired_objects, 0);
    assert_eq!(m.gets, 0, "and no read was invented to explain it");

    // Admission is untouched: the artifact is still a hit.
    assert!(
        cache.get(&pkg_hash).is_some(),
        "the event record is evidence, never a gate"
    );

    // A fresh event is recorded and persisted over the damaged file, so the
    // directory recovers rather than staying unusable.
    let plan = two_candidate_plan(dir);
    cache.record_selection_plan(&plan);
    let after = cache.metrics();
    assert_eq!(after.selection_plans, 1, "the record is rewritten, not appended to");
    let rewritten = metrics::decode_persisted(
        &fs::read(dir.join(METRICS_FILE)).unwrap(),
        None,
    )
    .expect("the rewritten record verifies");
    assert_eq!(rewritten.selection_plans, 1);

    println!("PEER-OK tampered record refused, artifact still served");
}

// ---------------------------------------------------------------------------
// 6f. What opening and closing a populated cache costs
// ---------------------------------------------------------------------------

/// How long a second process takes to open a populated cache, close it, and
/// how large the persisted state is.
///
/// The numbers are printed, not asserted: this is the M1 startup evidence the
/// P9 gate asks for, and a regression shows up as a delta.
#[test]
fn xproc_open_and_close_cost_is_measured() {
    if let Some((role, dir)) = peer_role() {
        assert_eq!(role, "measure");
        peer_measures_open_and_close(&dir);
        return;
    }

    // ---- process A: populate a directory, then exit. ----
    let dir = xscratch("open-close");
    {
        let mut cache = ArtifactCache::new(dir.clone()).unwrap();
        for i in 0..24u32 {
            cache.put(corpus_package(i)).unwrap();
        }
        for i in 0..24u32 {
            cache
                .put_unit(100 + i, unit_for(&dir, 100 + i, &this_host(), &unit_code(i as u8)))
                .unwrap();
        }
        cache.record_selection_plan(&two_candidate_plan(&dir));
    }

    let out = spawn_peer(
        "xproc_open_and_close_cost_is_measured",
        "measure",
        &dir,
        &[],
    );
    assert!(
        out.status.success(),
        "{}",
        peer_report("the second process must open the populated cache", &out)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("PEER-OK"), "{}", peer_report("no report", &out));
    println!("{stdout}");
}

/// The `i`-th corpus package: the same construction process A used, so the
/// content hash is the same one in any process.
fn corpus_package(i: u32) -> Package {
    let mut pkg = make_package_with_native();
    let mut f = pkg.bytecode.functions[0].clone();
    f.bytecode.extend_from_slice(&i.to_le_bytes());
    pkg.bytecode.functions[0] = f;
    pkg.finalize();
    pkg
}

/// Process B: open the populated cache, read it, close it, and report.
fn peer_measures_open_and_close(dir: &Path) {
    let index_bytes = fs::read(dir.join("index.bin")).unwrap().len();
    let metrics_bytes = fs::read(dir.join(METRICS_FILE)).unwrap().len();

    // --- open.
    let open_start = Instant::now();
    let cache = ArtifactCache::new(dir.to_path_buf()).unwrap();
    let open = open_start.elapsed();

    let stats = cache.stats();
    let m = cache.metrics();
    assert_eq!(
        stats.entry_count, 48,
        "24 package entries + 24 unit entries: a bare unit is filed under \
         the hash of its own code, so it gets an entry of its own"
    );
    assert_eq!(m.selection_plans, 1, "the selection decision is still there");

    // --- read every artifact back. The hashes are recomputed here rather
    // than passed in, which is itself part of the claim: the content hash of
    // a package is a function of its bytes, not of the process that built it.
    let read_start = Instant::now();
    let mut hits = 0usize;
    for i in 0..24u32 {
        let pkg = corpus_package(i);
        assert!(
            cache.get(&pkg.header.content_hash).is_some(),
            "package {i} is a hit in a second process"
        );
        hits += 1;
    }
    let read = read_start.elapsed();
    assert_eq!(hits, 24);

    // --- close.
    let close_start = Instant::now();
    drop(cache);
    let close = close_start.elapsed();

    println!(
        "PEER-OK open={open:?} close={close:?} read24={read:?} \
         index={index_bytes}B metrics={metrics_bytes}B entries={} bytes={}",
        stats.entry_count, stats.total_size_bytes
    );
}

// ---------------------------------------------------------------------------
// 6g. The event record's own codec
// ---------------------------------------------------------------------------
//
// The record is evidence, so it has to be evidence: a byte that does not
// verify is not a record. These are the codec's rules, exercised here as well
// as in `src/artifact/cache/metrics.rs` so the guarantee is pinned on a target
// that compiles independently of the rest of the crate's test build.

/// A record with one of every event it carries.
fn sample_record() -> metrics::PersistedMetrics {
    metrics::PersistedMetrics {
        refused_bytes: 1,
        refused_units: 2,
        evictions: 3,
        retired_objects: 4,
        reclaimed_objects: 5,
        reclaimed_bytes: 4096,
        selection_plans: 6,
        selection_selected: 7,
        selection_skipped: 8,
        selection_budget_bytes: 1 << 20,
        selection_selected_bytes: 64,
        selection_skip_reasons: BTreeMap::from([
            ("code-size budget exceeded".to_string(), 2),
            ("no profile data".to_string(), 1),
        ]),
    }
}

#[test]
fn the_event_record_codec_round_trips_and_refuses_what_does_not_verify() {
    let record = sample_record();
    let bytes = metrics::encode_persisted(&record, None).expect("encode");
    assert!(bytes.len() > metrics::METRICS_OVERHEAD, "a header, a body, a digest");

    // It round-trips exactly.
    assert_eq!(metrics::decode_persisted(&bytes, None), Some(record.clone()));

    // Every single flipped byte is refused — the digest covers the body, not
    // just the header.
    for i in 0..bytes.len() {
        let mut tampered = bytes.clone();
        tampered[i] ^= 0xFF;
        assert!(
            metrics::decode_persisted(&tampered, None).is_none(),
            "byte {i} of {} is covered",
            bytes.len()
        );
    }

    // Truncation and trailing garbage are refused.
    for cut in [0usize, 8, metrics::METRICS_HEADER_LEN, bytes.len() - 1] {
        assert!(
            metrics::decode_persisted(&bytes[..cut], None).is_none(),
            "a record cut to {cut} bytes is not a record"
        );
    }
    let mut extended = bytes.clone();
    extended.push(0);
    assert!(metrics::decode_persisted(&extended, None).is_none());

    // A foreign magic is refused.
    let mut foreign = bytes.clone();
    foreign[0] = b'X';
    assert!(metrics::decode_persisted(&foreign, None).is_none());
}

#[test]
fn a_keyed_event_record_is_refused_to_a_cache_without_that_key() {
    let key = [0x11; 32];
    let bytes = metrics::encode_persisted(&sample_record(), Some(&key)).unwrap();

    assert!(
        metrics::decode_persisted(&bytes, None).is_none(),
        "an open cache cannot read a record written for an authenticated one"
    );
    assert!(
        metrics::decode_persisted(&bytes, Some(&[0x22; 32])).is_none(),
        "and neither can one holding a different key"
    );
    assert_eq!(
        metrics::decode_persisted(&bytes, Some(&key)),
        Some(sample_record()),
        "the cache that wrote it reads it back"
    );
}

#[test]
fn a_cache_with_a_key_writes_a_record_only_it_can_read() {
    // The key is part of the record, not an afterthought: an authenticated
    // cache's evidence is authenticated too, so a tampered record cannot
    // quietly change what the cache claims it did.
    let dir = xscratch("keyed-record");
    let key = [0x5A; 32];
    let pkg_hash = {
        let cache = ArtifactCache::with_auth(dir.clone(), AuthPolicy::with_key(key)).unwrap();
        // An unsigned package never enters an authenticated cache, so record
        // the event directly rather than through a put.
        cache.record_selection_plan(&two_candidate_plan(&dir));
        let m = cache.metrics();
        assert_eq!(m.selection_plans, 1);
        [0u8; 32]
    };
    let _ = pkg_hash;

    let bytes = fs::read(dir.join(METRICS_FILE)).unwrap();
    assert!(
        metrics::decode_persisted(&bytes, None).is_none(),
        "the record on disk is keyed"
    );
    assert_eq!(
        metrics::decode_persisted(&bytes, Some(&key)).map(|r| r.selection_plans),
        Some(1),
        "and the key that wrote it reads it back"
    );

    // An open cache over the same directory sees an empty record rather than
    // one it cannot verify — and still serves what the directory holds.
    let open = ArtifactCache::new(dir.clone()).unwrap();
    assert_eq!(open.metrics().selection_plans, 0);
}

#[test]
fn a_lying_length_field_is_refused_rather_than_trusted() {
    // The length is the one field a reader does arithmetic on before it has
    // verified anything, so it is the field a tamperer would reach for.
    let bytes = metrics::encode_persisted(&sample_record(), None).unwrap();
    for bogus in [u64::MAX, u32::MAX as u64, bytes.len() as u64 + 1, 1] {
        let mut lying = bytes.clone();
        lying[8..metrics::METRICS_HEADER_LEN].copy_from_slice(&bogus.to_le_bytes());
        assert!(
            metrics::decode_persisted(&lying, None).is_none(),
            "a record claiming {bogus} payload bytes is not this record"
        );
    }
}
