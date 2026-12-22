//! End-to-end summary tests: the packager proposes, the independent verifier
//! disposes (BASELINE Phase 9.1, FINAL.md §11, findings F3 and F6).
//!
//! The witness cases prove that a canonical summary round-trips exactly, that
//! its transitive hash covers the whole call graph, and that a summary built
//! against the loading world is admissible. The adversarial cases prove that a
//! summary edited after the fact (a tampered record, a stale transitive hash, a
//! summary from a different world) is rejected rather than trusted.
//!
//! F6 is load-bearing here in both directions: an unrelated function's
//! mismatch must not discard another function's verdict, and identity is
//! content (symbol + blake3 of the host summary), never a process-local id.

use jx_ir::ir::facts::grammar::FuncId;
use jx_ir::ir::pcssa::effects::{EffectSummary, Location, LocationSet};
use jx_ir::ir::pcssa::ids::ValueId;
use jx_ir::ir::summary::canonical::{
    decode_summary_record, encode_summary_record, record_hash, verify_summary_record,
    SummaryExtras, SummaryRecord, SUMMARY_ENCODING_VERSION,
};
use jx_ir::ir::summary::serialize::{FunctionSummary, SummaryError};
use jx_ir::ir::summary::transitive::{
    compute_transitive_hash_of, SummaryPackage, TransitiveHashError,
};
use jx_ir::ir::summary::world_match::{
    admissible_functions, match_package_world, match_summary_world, FpProfile, LoadingWorld,
    WorldDeps, WorldRejectReason, WorldVerdict,
};
use jx_ir::ir::types::{ElemKind, Type};
use std::time::Instant;

// ---------------------------------------------------------------------------
// Fixtures — modelled on the real kernels so the timing measurement below is
// about the encoding, not about a synthetic record.
// ---------------------------------------------------------------------------

fn effects() -> EffectSummary {
    let mut reads = LocationSet::new();
    reads.insert(Location::Elements(ValueId(1)));
    reads.insert(Location::Scalar(ValueId(2)));
    let mut writes = LocationSet::new();
    writes.insert(Location::Elements(ValueId(1)));
    EffectSummary {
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
    }
}

/// A record shaped like a Float64Array kernel summary: element reads/writes, a
/// host helper dependency, an in-bounds proof and a code-size estimate.
fn kernel_record(id: u32, name: &str, callees: Vec<FuncId>) -> SummaryRecord {
    let plain = FunctionSummary {
        func_id: FuncId(id),
        name: name.to_string(),
        param_types: vec![
            Type::ArrayObject(ElemKind::PackedDouble),
            Type::I32 { range: Some((0, 4096)) },
        ],
        return_type: Type::F64,
        effects: effects(),
        facts: vec![
            jx_ir::ir::facts::grammar::Fact::NonNull(ValueId(1)),
            jx_ir::ir::facts::grammar::Fact::InBounds(ValueId(2), 0, 4096),
            jx_ir::ir::facts::grammar::Fact::StableBacking(ValueId(1)),
        ],
        bytecode_hash: [id as u8; 32],
        summary_hash: [0u8; 32],
    };
    let mut rec = SummaryRecord::from_summary(
        &plain,
        &SummaryExtras {
            callees,
            code_size_estimate: 2048 * u64::from(id),
            world: WorldDeps::current().with_host(&host_symbol(id), [id as u8; 32]),
        },
    );
    rec.canonicalize();
    rec.seal();
    rec
}

/// The five benchmark kernels as a package: `mandelbrot` calls a helper, the
/// rest are leaves. `fannkuch` and `nbody` are mutually recursive so the
/// cycle-safety path is exercised by real-shaped data, not just a toy.
fn kernel_package() -> SummaryPackage {
    let mut p = SummaryPackage::new();
    p.insert(kernel_record(1, "fib", vec![]));
    p.insert(kernel_record(2, "mandelbrot", vec![FuncId(6)]));
    p.insert(kernel_record(3, "spectral", vec![]));
    p.insert(kernel_record(4, "fannkuch", vec![FuncId(5)]));
    p.insert(kernel_record(5, "nbody", vec![FuncId(4)]));
    p.insert(kernel_record(6, "mandelbrot_step", vec![]));
    p
}

/// The loading world, exposing the host summary each kernel was built against.
///
/// Symbols are distinct per function (a real runtime exposes many), so each
/// function's dependency is checked on its own content.
fn loading_world() -> LoadingWorld {
    let mut w = LoadingWorld::current();
    for id in 1u32..=6 {
        w = w.with_host(&host_symbol(id), [id as u8; 32]);
    }
    w
}

/// The host helper symbol function `id` was specialized against.
fn host_symbol(id: u32) -> String {
    format!("jx_typed_array_load_{}", id)
}

// ---------------------------------------------------------------------------
// Witness cases
// ---------------------------------------------------------------------------

#[test]
fn a_canonical_summary_round_trips_exactly() {
    let rec = kernel_record(2, "mandelbrot", vec![FuncId(6)]);
    let bytes = encode_summary_record(&rec);
    let back = decode_summary_record(&bytes).expect("a well-formed record decodes");
    assert_eq!(rec, back, "round-trip must be exact");
    assert_eq!(verify_summary_record(&back), Ok(()));
}

#[test]
fn two_serializations_of_one_summary_are_byte_identical() {
    // Determinism: the artifact cache keys on these bytes, so any difference
    // between two builds of the same program is a spurious cache miss (or,
    // worse, a collision).
    let a = kernel_record(2, "mandelbrot", vec![FuncId(6)]);
    let mut b = kernel_record(2, "mandelbrot", vec![FuncId(6)]);
    // Shuffle every collection the producer could emit in a different order.
    b.facts.reverse();
    b.callees = vec![FuncId(6), FuncId(6)];
    b.world.host_summaries.reverse();
    b.canonicalize();
    b.seal();
    assert_eq!(encode_summary_record(&a), encode_summary_record(&b));
    assert_eq!(record_hash(&a), record_hash(&b));
}

#[test]
fn the_transitive_hash_covers_the_whole_call_graph() {
    let p = kernel_package();
    // mandelbrot -> mandelbrot_step: its hash must cover both.
    let mandel = p.transitive_hash(FuncId(2)).unwrap();
    let step = p.transitive_hash(FuncId(6)).unwrap();
    assert_ne!(mandel, step);
    assert_eq!(p.transitive_dep_hashes(FuncId(2)).len(), 2);
    assert_eq!(p.transitive_dep_hashes(FuncId(6)).len(), 1);
    // A leaf's closure is itself, so `fib` and `spectral` differ only by their
    // own content.
    assert_ne!(
        p.transitive_hash(FuncId(1)).unwrap(),
        p.transitive_hash(FuncId(3)).unwrap()
    );
    // The convenience free function agrees with the method.
    assert_eq!(
        compute_transitive_hash_of(&p, FuncId(2)).unwrap(),
        mandel
    );
}

#[test]
fn a_summary_built_against_the_loading_world_is_admissible() {
    let p = kernel_package();
    let world = loading_world();
    let verdicts = p.world_verdicts(&world);
    assert_eq!(verdicts.len(), p.len(), "every function keeps a verdict");
    for (f, v) in &verdicts {
        assert!(v.is_admissible(), "{:?} must be admissible: {:?}", f, v);
    }
    let admissible = admissible_functions(
        p.records.iter().map(|(f, r)| (*f, r)),
        &world,
        |r| &r.world,
    );
    assert_eq!(admissible.len(), p.len());
}

// ---------------------------------------------------------------------------
// Adversarial cases
// ---------------------------------------------------------------------------

#[test]
fn a_tampered_summary_is_rejected() {
    let rec = kernel_record(2, "mandelbrot", vec![FuncId(6)]);
    let mut bytes = encode_summary_record(&rec);
    // Flip a bit in the payload of the last field (the self-hash): the record
    // still decodes, but its content no longer matches its own hash.
    let n = bytes.len();
    bytes[n - 1] ^= 0x01;
    let back = decode_summary_record(&bytes).expect("still structurally valid");
    assert_eq!(
        verify_summary_record(&back),
        Err(SummaryError::HashMismatch),
        "an edited record must not verify"
    );

    // A semantic edit that keeps the hash field intact is caught the same way.
    let mut edited = rec.clone();
    edited.effects.may_reenter = true;
    assert_eq!(
        verify_summary_record(&edited),
        Err(SummaryError::HashMismatch)
    );

    // Truncation and trailing bytes are decode errors, not partial trust.
    assert!(decode_summary_record(&bytes[..bytes.len() - 3]).is_err());
    let mut extra = bytes.clone();
    extra.extend_from_slice(&[0u8; 4]);
    assert!(decode_summary_record(&extra).is_err());
    assert!(decode_summary_record(&[]).is_err());
}

#[test]
fn a_stale_transitive_hash_is_rejected() {
    let mut p = kernel_package();
    let good = p.transitive_hash(FuncId(2)).unwrap();
    assert_eq!(p.verify_transitive_hash(FuncId(2), good), Ok(()));

    // The callee's summary changes (a recompile with a different code size):
    // the caller's recorded hash is now stale.
    let mut step = p.record(FuncId(6)).unwrap().clone();
    step.code_size_estimate += 64;
    step.seal();
    p.insert(step);
    assert_eq!(
        p.verify_transitive_hash(FuncId(2), good),
        Err(TransitiveHashError::Stale {
            func: FuncId(2),
            expected: good,
            found: p.transitive_hash(FuncId(2)).unwrap(),
        }),
        "a stale transitive hash must be rejected, not assumed current"
    );

    // A callee with no summary in the package is an error, not a hole.
    let mut hole = SummaryPackage::new();
    hole.insert(kernel_record(1, "fib", vec![FuncId(99)]));
    assert_eq!(
        hole.transitive_hash(FuncId(1)),
        Err(TransitiveHashError::MissingSummary(FuncId(99)))
    );
}

#[test]
fn a_cross_world_summary_is_rejected() {
    let p = kernel_package();

    // A newer runtime ABI: the JXValue boundary moved under the code.
    let mut world = loading_world();
    world.runtime_abi_version += 1;
    let v = match_summary_world(&p.record(FuncId(2)).unwrap().world, &world);
    assert!(matches!(
        v,
        WorldVerdict::Reject(WorldRejectReason::RuntimeAbi { .. })
    ));

    // A newer GC / stack-map ABI: the safepoint records no longer parse.
    let mut world = loading_world();
    world.gc_stackmap_abi_version += 1;
    assert!(matches!(
        match_summary_world(&p.record(FuncId(2)).unwrap().world, &world),
        WorldVerdict::Reject(WorldRejectReason::GcStackmapAbi { .. })
    ));

    // A relaxed world: strict and relaxed artifacts are different programs.
    let mut world = loading_world();
    world.fp_profile = FpProfile::Relaxed;
    assert!(matches!(
        match_summary_world(&p.record(FuncId(2)).unwrap().world, &world),
        WorldVerdict::Reject(WorldRejectReason::FpProfile { .. })
    ));

    // A host summary that changed: the code was specialized against the old one.
    let world = LoadingWorld::current().with_host(&host_symbol(2), [0xAAu8; 32]);
    assert!(matches!(
        match_summary_world(&p.record(FuncId(2)).unwrap().world, &world),
        WorldVerdict::Reject(WorldRejectReason::HostSummaryChanged { .. })
    ));

    // A host summary the loading world does not expose at all.
    let world = LoadingWorld::current();
    assert!(matches!(
        match_summary_world(&p.record(FuncId(2)).unwrap().world, &world),
        WorldVerdict::Reject(WorldRejectReason::MissingHostSummary { .. })
    ));

    // A summary whose world deps were never recorded is Unknown — a decline,
    // never a silent match.
    let mut unrecorded = p.record(FuncId(2)).unwrap().clone();
    unrecorded.world = WorldDeps::default();
    let v = match_summary_world(&unrecorded.world, &loading_world());
    assert_eq!(v, WorldVerdict::Unknown);
    assert!(!v.is_admissible());
}

#[test]
fn a_cycle_in_the_call_graph_terminates_and_hashes_stably() {
    // fannkuch <-> nbody are mutually recursive in the fixture; a real package
    // also contains self-recursion.
    let p = kernel_package();
    assert!(p.has_cycle(), "the fixture contains a cycle by construction");
    let first = p.transitive_hash(FuncId(4)).unwrap();
    let second = p.transitive_hash(FuncId(4)).unwrap();
    assert_eq!(first, second, "a cycle must not make the hash unstable");
    assert_eq!(
        p.transitive_dep_hashes(FuncId(4)).len(),
        2,
        "each node of the cycle is hashed exactly once"
    );

    let mut selfrec = SummaryPackage::new();
    selfrec.insert(kernel_record(7, "self", vec![FuncId(7)]));
    assert!(selfrec.has_cycle());
    assert_eq!(selfrec.transitive_dep_hashes(FuncId(7)).len(), 1);
    assert_eq!(
        selfrec.transitive_hash(FuncId(7)).unwrap(),
        selfrec.transitive_hash(FuncId(7)).unwrap()
    );
}

#[test]
fn an_unrelated_function_never_discards_another_verdict() {
    // F6: a transitive world match must not discard unrelated functions.
    let mut p = kernel_package();
    // `nbody` is rebuilt against a different host summary; every other
    // function is untouched.
    let mut nbody = p.record(FuncId(5)).unwrap().clone();
    nbody.world = WorldDeps::current().with_host(&host_symbol(5), [0xBBu8; 32]);
    nbody.seal();
    p.insert(nbody);

    let verdicts = p.world_verdicts(&loading_world());
    assert_eq!(verdicts.len(), p.len(), "no function is dropped");
    assert!(verdicts[&FuncId(1)].is_admissible());
    assert!(verdicts[&FuncId(2)].is_admissible());
    assert!(verdicts[&FuncId(3)].is_admissible());
    assert!(verdicts[&FuncId(4)].is_admissible());
    assert!(verdicts[&FuncId(6)].is_admissible());
    assert!(!verdicts[&FuncId(5)].is_admissible());

    // The per-function API agrees, and keeps the unrelated functions too.
    let per_fn = match_package_world(
        p.records.iter().map(|(f, r)| (*f, r)),
        &loading_world(),
        |r| &r.world,
    );
    assert_eq!(per_fn.len(), p.len());
    assert!(!per_fn[&FuncId(5)].is_admissible());

    // And an unrelated edit does not move another function's transitive hash.
    let mut q = kernel_package();
    let before = q.transitive_hash(FuncId(2)).unwrap();
    q.insert(kernel_record(50, "unrelated", vec![]));
    assert_eq!(before, q.transitive_hash(FuncId(2)).unwrap());
}

#[test]
fn an_unknown_encoding_version_is_rejected() {
    let rec = kernel_record(2, "mandelbrot", vec![FuncId(6)]);
    let mut bytes = encode_summary_record(&rec);
    // The version field is the first field: tag_len(8) | tag | payload_len(8) | payload.
    let payload_at = 8 + b"enc-version".len() + 8;
    bytes[payload_at] = (SUMMARY_ENCODING_VERSION + 1) as u8;
    assert!(matches!(
        decode_summary_record(&bytes),
        Err(SummaryError::UnsupportedVersion(_))
    ));
}

// ---------------------------------------------------------------------------
// Measurement — BASELINE performance admission gate (compilation time)
// ---------------------------------------------------------------------------

#[test]
fn kernel_summary_serialization_is_fast_enough_to_matter() {
    // The packager serializes one summary per function for every artifact it
    // writes. This is a build-time cost, so the bar is "not the bottleneck":
    // well under a millisecond per kernel record, and the whole five-kernel
    // package in the same class.
    let rec = kernel_record(2, "mandelbrot", vec![FuncId(6)]);
    let iters = 2000;

    // Warm up, then measure.
    for _ in 0..64 {
        let _ = encode_summary_record(&rec);
    }
    let start = Instant::now();
    let mut last_len = 0usize;
    for _ in 0..iters {
        last_len = encode_summary_record(&rec).len();
    }
    let per_record = start.elapsed() / iters;

    let pkg = kernel_package();
    let start = Instant::now();
    for _ in 0..64 {
        let _ = pkg.world_hash();
    }
    let per_package = start.elapsed() / 64;

    // Reported so the number is measured, never asserted into existence.
    eprintln!(
        "summary encode: {} bytes/record, {:.3} us/record; package world_hash {:.3} us",
        last_len,
        per_record.as_nanos() as f64 / 1000.0,
        per_package.as_nanos() as f64 / 1000.0,
    );

    // The gate: encoding a kernel record must stay in the microsecond class.
    assert!(
        per_record.as_micros() < 500,
        "encoding a kernel record took {:?} — too slow for a build-time path",
        per_record
    );
    assert!(last_len > 0);
}