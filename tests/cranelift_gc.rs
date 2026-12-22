//! JX-Metal — GC stack maps as *image-side* data for **Cranelift** artifacts
//! (BASELINE finding F2 / contract C4).
//!
//! The LLVM backend landed the JXGM container in `backend::llvm::gc`: a
//! self-describing section (`magic | version | body_len | bincode(body)`)
//! carrying one function's GC stack maps as bytes a loader can read off an
//! artifact with no compiler, no process and no trust in whoever produced
//! them. This suite is the Cranelift twin of `tests/metal_gc_aot.rs`, and it
//! pins the same claims for the Cranelift artifact path:
//!
//! 1. **The maps travel inside the artifact.** The encoded section is written
//!    as the `.jxgcstackmaps` ELF section of the emitted object, and the same
//!    body is appended to the `.jxma` manifest as a self-locating trailer, so
//!    a container written before the section existed decodes exactly as it
//!    always did.
//! 2. **They are fail-closed.** Every record carries a blake3 hash of its own
//!    content and the section a hash chaining those records;
//!    `verify_gc_stack_map_section` re-derives all of it plus poll-site
//!    coverage and frame bounds. A dropped record (even with the section hash
//!    repaired), a root outside its frame, a register outside the GPR file, a
//!    constant standing in for a heap pointer — each is a refusal.
//! 3. **They are byte-deterministic and additive.** Two emits in two separate
//!    processes produce the same bytes including the new section, and the
//!    standalone image still runs under `env -i`.
//! 4. **Both backends agree.** The same `MssaFunction` lowered through LLVM
//!    and through Cranelift produces the same stack-map records — the same
//!    sites, the same roots. A second backend behind the same contract is
//!    only a second backend if it describes the same program.
//!
//! Cranelift produces `GC_SITE_LOGICAL` sections only: its maps are the
//! artifact-manifest form (`Pc::new(block, in-block index)`), which is the
//! form a packager can write without knowing where code generation will put
//! anything. The native-offset producer stays LLVM's, because only that
//! backend reads offsets off emitted IR.
//!
//! # What the artifact path can and cannot describe today
//!
//! A poll lowers to a call to the runtime helper `jx_safepoint`, and a
//! standalone artifact has no host process to resolve that call — so a
//! *polling* shape is refused at link time, exactly as the LLVM artifact path
//! refuses it. The manifest-level tests below therefore use a shape with no
//! poll site, and the record-level tests read the section off the **object**
//! through the emitter directly, which is the same builder, the same verifier
//! and the same C4 coverage check the artifact path runs.
//!
//! The second limit is the D2 heap-unification gap, and this suite pins it
//! rather than papering over it: `native_stack_maps` records a live GC
//! reference as `GcRefLocation::Register(value_id)` — the *logical* value id,
//! not a machine register — because the packager-facing form has no slot for
//! a machine location yet. A value id of 16 or more is therefore not a
//! register, and the fail-closed producer refuses it. See
//! [`a_root_the_backend_cannot_place_yet_is_refused`].
//!
//! Feature-gated on `cranelift-backend`; the cross-backend half additionally
//! needs `llvm-backend`.

#![cfg(feature = "cranelift-backend")]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use jx_ir::artifact::format::MetalArtifactManifest;
use jx_ir::backend::cranelift::emit::{extract_text_and_symbol, symbol_sizes};
use jx_ir::backend::cranelift::gc::{
    artifact_gc_section, decode_gc_stack_map_section, encode_gc_stack_map_section, elf_gc_section,
    gc_record_hash, gc_section_hash, gc_stack_map_section_from_artifact,
    split_gc_stack_map_trailer, verify_gc_stack_map_section, GcPollSites, GcStackMapLocation,
    GcStackMapRecord, GcStackMapSection, GC_SITE_LOGICAL, GC_STACK_MAP_SECTION_NAME,
    LOC_KIND_STACK,
};
use jx_ir::backend::cranelift::pipeline::{CraneliftOptLevel, CraneliftPipeline};
use jx_ir::backend::cranelift::{CraneliftBuilder, CraneliftEmitter};
use jx_ir::backend::mssa::continuation::frame::FrameLayout;
use jx_ir::backend::mssa::{
    ConstImm, MBlockId, MInstId, MOp, MType, MValueId, MssaFunction, RegClass,
};
use jx_ir::ir::pcssa::ids::{EdgeId, InstId, ValueId};
use jx_ir::vm::bytecode::Pc;

/// Per-task scratch root. Everything this suite writes lives here.
const SCRATCH: &str = "/tmp/opencode/metal-cl-gc/tests";

/// Set in a child process spawned by
/// [`two_processes_produce_byte_identical_artifacts`]: the child emits and
/// prints digests instead of asserting, so the parent can compare across a
/// real process boundary.
const CHILD_ENV: &str = "JX_CL_GC_DETERMINISM_CHILD";

/// Prefix on the digest lines the child prints.
const DIGEST_PREFIX: &str = "CLGCDIGEST ";

static NEXT: AtomicUsize = AtomicUsize::new(0);

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

fn scratch(tag: &str) -> PathBuf {
    let dir = Path::new(SCRATCH).join(format!(
        "{tag}_{}_{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("scratch dir: {e}"));
    dir
}

/// One emitted artifact plus the paths it was written to.
struct Emitted {
    art: jx_ir::backend::cranelift::CraneliftArtifact,
}

impl Emitted {
    fn exe(&self) -> &Path {
        &self.art.exe_path
    }
    fn object(&self) -> &Path {
        &self.art.object_path
    }
    fn manifest(&self) -> &Path {
        &self.art.manifest_path
    }
}

/// Emit a standalone artifact for `mssa` into a fresh scratch directory.
fn emit_shape(tag: &str, mssa: &MssaFunction) -> Emitted {
    let dir = scratch(tag);
    let out = dir.join("shape");
    let art = jx_ir::backend::cranelift::emit_artifact(
        mssa,
        CraneliftOptLevel::Aggressive,
        &out,
        [0u8; 32],
    )
    .unwrap_or_else(|e| panic!("{tag}: Cranelift artifact emission failed: {e}"));
    Emitted { art }
}

/// Run a command with **no environment at all**.
///
/// The "no compiler at run time" claim is only worth making if the artifact
/// does not quietly depend on `PATH`, `LD_LIBRARY_PATH` or a `CC` to start.
fn run_clean(cmd: &Path) -> (Option<i32>, String, String) {
    let out = Command::new(cmd)
        .env_clear()
        .output()
        .unwrap_or_else(|e| panic!("failed to spawn `{}`: {e}", cmd.display()));
    (
        out.status.code(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// The manifest bytes on disk, with the GC stack map trailer split off.
///
/// A loader never relies on a decoder tolerating trailing bytes, so neither
/// does this suite: the base is recovered by splitting the trailer, and the
/// base is what decodes as the manifest.
fn read_manifest_and_section(path: &Path) -> (MetalArtifactManifest, GcStackMapSection) {
    let bytes = fs::read(path).expect("read manifest");
    let (base_len, section) = split_gc_stack_map_trailer(&bytes).expect("the trailer must split");
    let manifest = MetalArtifactManifest::decode(&bytes[..base_len])
        .expect("the base must still decode as the manifest it always was");
    (
        manifest,
        section.expect("a Cranelift artifact ships its GC stack map section"),
    )
}

/// The sites an artifact declares, read off the artifact.
fn sites_of(manifest: &MetalArtifactManifest) -> GcPollSites {
    GcPollSites::from_artifact(&manifest.stack_maps)
}

// ---------------------------------------------------------------------------
// Shape corpus
// ---------------------------------------------------------------------------

/// Append one instruction with an explicit id, and name its value.
///
/// By convention the definition of `MInstId(n)` is `MValueId(n)`, so a shape
/// only has to keep its ids distinct.
fn put(f: &mut MssaFunction, block: MBlockId, id: u32, op: MOp, ty: MType) -> MValueId {
    f.add_inst_at(block, MInstId(id), op, ty);
    MValueId(id)
}

/// Add one operand to an existing phi.
fn patch_phi(f: &mut MssaFunction, phi: MInstId, edge: EdgeId, operand: (MBlockId, MValueId)) {
    let MOp::Phi { operands, .. } = &mut f
        .insts
        .get_mut(&phi)
        .expect("the phi being patched exists")
        .op
    else {
        panic!("only a phi takes a back-edge operand");
    };
    operands.insert(edge, operand);
}

/// `fn() -> i64 { 42 }` — a shape with no poll site at all.
///
/// The empty-section case is not a corner case: an image that polls nowhere
/// is admissible, and the section that describes it has to be as valid as the
/// one describing a loop.
fn const_i64() -> MssaFunction {
    let mut f = MssaFunction::new(MType::I64);
    let entry = f.entry;
    let v = put(
        &mut f,
        entry,
        10,
        MOp::Const { ty: MType::I64, imm: ConstImm::Int(42) },
        MType::I64,
    );
    put(&mut f, entry, 11, MOp::Ret { val: Some(v) }, MType::Void);
    f
}

/// The value the const shape returns.
const CONST_RESULT: &str = "42";

/// `fn() -> i64 { let s = 0; for (i = 0; i < 100; i = i + 1) { s = s + i } s }`
///
/// The loop, with **two** safepoints on the back edge and *no* live GC
/// reference recorded at either — which is what every shape the Metal path
/// admits today actually ships: the poll sites are recorded, the roots are
/// not (the D2 heap-unification gap). Two sites rather than one so that
/// "covers fewer sites than the artifact declares" is a case this suite can
/// actually construct; with a single site, a section over the first record
/// *is* the whole section and the undercoverage check would be vacuous.
///
/// Neither safepoint is its block's last instruction: `emit_safepoint`
/// records an explicit poll only when code follows it, so a trailing one
/// would produce no map and every coverage assertion below would be vacuous.
fn polling_loop() -> MssaFunction {
    loop_with_safepoint(Vec::new())
}

/// The same loop, with the induction variable marked as a live GC reference
/// at the poll.
///
/// This is the shape a *complete* D2 would ship. It is used here only to pin
/// what the backend does with it today — see
/// [`a_root_the_backend_cannot_place_yet_is_refused`].
fn rooted_polling_loop() -> MssaFunction {
    loop_with_safepoint(vec![(ValueId(20), RegClass::Gpr)])
}

fn loop_with_safepoint(live: Vec<(ValueId, RegClass)>) -> MssaFunction {
    let mut f = MssaFunction::new(MType::I64);
    let b0 = f.entry;
    let header = f.add_block();
    let body = f.add_block();
    let exit = f.add_block();

    // b0: the initial values, then into the header.
    let i0 = put(&mut f, b0, 10, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    let s0 = put(&mut f, b0, 11, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    let one = put(&mut f, b0, 12, MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64);
    let limit = put(&mut f, b0, 13, MOp::Const { ty: MType::I64, imm: ConstImm::Int(100) }, MType::I64);
    put(&mut f, b0, 14, MOp::Jump { target: header }, MType::Void);

    // header: the phis (entry operand only — the back edge does not exist
    // yet), the compare, the branch.
    let phi_i = put(
        &mut f,
        header,
        20,
        MOp::Phi {
            block: header,
            operands: BTreeMap::from([(EdgeId(0), (b0, i0))]),
        },
        MType::I64,
    );
    let phi_s = put(
        &mut f,
        header,
        21,
        MOp::Phi {
            block: header,
            operands: BTreeMap::from([(EdgeId(0), (b0, s0))]),
        },
        MType::I64,
    );
    let cmp = put(
        &mut f,
        header,
        22,
        MOp::ICmp { op: jx_ir::backend::mssa::CmpOp::Lt, ty: MType::I64, a: phi_i, b: limit },
        MType::I8,
    );
    put(&mut f, header, 23, MOp::Br { cond: cmp, then: body, els: exit }, MType::Void);

    // body: the first poll, the accumulation, the second poll, the back edge.
    put(&mut f, body, 29, MOp::Safepoint { id: 2 }, MType::Void);
    let s2 = put(
        &mut f,
        body,
        30,
        MOp::Add { ty: MType::I64, a: phi_s, b: phi_i },
        MType::I64,
    );
    let i2 = put(&mut f, body, 31, MOp::Add { ty: MType::I64, a: phi_i, b: one }, MType::I64);
    put(&mut f, body, 32, MOp::Safepoint { id: 1 }, MType::Void);
    put(&mut f, body, 33, MOp::Jump { target: header }, MType::Void);

    // exit.
    put(&mut f, exit, 40, MOp::Ret { val: Some(phi_s) }, MType::Void);

    // The back edge exists now, so each phi gets its second operand.
    patch_phi(&mut f, MInstId(phi_i.0), EdgeId(1), (body, i2));
    patch_phi(&mut f, MInstId(phi_s.0), EdgeId(1), (body, s2));

    if !live.is_empty() {
        let gc_refs: Vec<ValueId> = live.iter().map(|(v, _)| *v).collect();
        let live_values: Vec<(ValueId, jx_ir::backend::mssa::MachineLoc)> = live
            .into_iter()
            .map(|(v, class)| (v, jx_ir::backend::mssa::MachineLoc::reg(class)))
            .collect();
        f.safepoints.push(jx_ir::backend::mssa::Safepoint {
            inst_id: InstId(32),
            live_gc_refs: gc_refs,
            live_values,
        });
    }
    f
}

/// Compile `mssa` through the emitter directly, with `gc_bytes` attached as
/// the object's `.jxgcstackmaps` section, and return the object bytes.
///
/// `None` attaches no section at all, which is a different thing from
/// attaching an empty one: the object either carries the section or it does
/// not, and the additive claim below is about the former not disturbing the
/// latter.
///
/// This is the path a polling shape takes: a standalone artifact has no host
/// process to resolve the `jx_safepoint` call a poll lowers to, so
/// [`emit_shape`] refuses such a shape at link time. The facts it *would*
/// have carried are still real and independently checkable — this runs the
/// same builder, the same verifier and the same C4 coverage check the
/// artifact path runs, and stops at the object.
fn object_with_section(tag: &str, mssa: &MssaFunction, gc_bytes: Option<Vec<u8>>) -> Vec<u8> {
    let mut builder = CraneliftBuilder::new("jx_cl_gc");
    builder
        .build_function(mssa)
        .unwrap_or_else(|e| panic!("{tag}: MSSA → Cranelift IR failed: {e}"));
    let pipeline = CraneliftPipeline::new(CraneliftOptLevel::Aggressive).expect("pipeline");
    let isa = pipeline.isa().expect("isa handle");
    builder
        .verify_with(&*isa)
        .unwrap_or_else(|e| panic!("{tag}: the Cranelift verifier must accept the IR: {e}"));
    builder
        .verify_machine_map_coverage(mssa)
        .unwrap_or_else(|e| panic!("{tag}: C4 machine-map coverage failed: {e}"));
    let emitter = CraneliftEmitter::new(isa, "jx_cl_gc").expect("emitter");
    let emitter = match gc_bytes {
        Some(bytes) => emitter.with_gc_section(bytes),
        None => emitter,
    };
    emitter
        .compile(&builder, mssa)
        .unwrap_or_else(|e| panic!("{tag}: object emission failed: {e}"))
        .code
}

/// The section bytes a shape's own maps produce, validated, plus the frame
/// size the section is bounded by.
fn section_bytes_for(tag: &str, mssa: &MssaFunction) -> (Vec<u8>, u32, GcStackMapSection) {
    let maps = jx_ir::backend::cranelift::machine_maps(mssa)
        .unwrap_or_else(|e| panic!("{tag}: the shape must produce its machine maps: {e}"));
    let frame = FrameLayout::new(mssa).frame_size();
    let section = artifact_gc_section(0, frame, &maps)
        .unwrap_or_else(|e| panic!("{tag}: the section must be admissible: {e}"));
    let bytes = encode_gc_stack_map_section(&section)
        .unwrap_or_else(|e| panic!("{tag}: the section must encode: {e}"));
    (bytes, frame, section)
}

// ---------------------------------------------------------------------------
// 1. The artifact's own maps, as a validated section
// ---------------------------------------------------------------------------

/// **An image that polls nowhere ships an empty, admissible section.**
///
/// A shape with no safepoint is not a broken shape; it is one the collector
/// never has to stop. The section that describes it must be as valid as the
/// one describing a loop — zero records, zero declared sites, coverage in
/// both directions trivially satisfied — and the artifact must still run.
#[test]
fn an_image_that_polls_nowhere_ships_an_empty_admissible_section() {
    let e = emit_shape("no-polls", &const_i64());
    let (manifest, section) = read_manifest_and_section(e.manifest());

    assert!(
        manifest.stack_maps.is_empty(),
        "this shape has no safepoint, so it declares no site"
    );
    assert!(
        section.records.is_empty(),
        "and its section has no record to describe one with"
    );
    assert_eq!(section.offset_kind, GC_SITE_LOGICAL);
    assert_eq!(section.frame_size, manifest.unwind_info.frame_size);
    verify_gc_stack_map_section(&section, section.frame_size, &sites_of(&manifest))
        .expect("an image that polls nowhere is admissible");

    // The standalone image runs, with nothing but the C runtime.
    let (code, stdout, stderr) = run_clean(e.exe());
    assert_eq!(code, Some(0), "the artifact must exit cleanly: {stderr}");
    assert_eq!(stdout.trim(), CONST_RESULT, "the value must be right");
}

/// **The section is additive: a manifest with it appended decodes exactly as
/// it did without it.**
///
/// The trailer form is self-locating, so the base container is recoverable
/// byte for byte and a loader that predates the section never sees it.
#[test]
fn the_section_is_additive_to_the_manifest_container() {
    let e = emit_shape("additive", &const_i64());
    let on_disk = fs::read(e.manifest()).expect("read manifest");
    let (base_len, section) = split_gc_stack_map_trailer(&on_disk).expect("the trailer must split");
    let section = section.expect("a Cranelift artifact ships its GC stack map section");
    let manifest = MetalArtifactManifest::decode(&on_disk[..base_len])
        .expect("the base must still decode as the manifest it always was");
    let base = &on_disk[..base_len];

    // Appending the section to the base leaves the base untouched and
    // round-trips losslessly.
    let mut with_section = base.to_vec();
    jx_ir::backend::cranelift::gc::append_gc_stack_map_trailer(&mut with_section, &section)
        .expect("append");
    let (base_len, found) =
        split_gc_stack_map_trailer(&with_section).expect("the trailer must split");
    assert_eq!(
        &with_section[..base_len],
        base,
        "the base container is untouched"
    );
    assert_eq!(found.expect("the section is there"), section, "lossless");

    // The base still decodes as the manifest it always was.
    assert_eq!(
        MetalArtifactManifest::decode(&with_section[..base_len]).expect("decode"),
        manifest,
        "the manifest is unchanged"
    );

    // And a manifest with no section splits to "no section", not to an error.
    let (len, none) = split_gc_stack_map_trailer(base).expect("no magic, no section");
    assert_eq!(len, base.len());
    assert!(none.is_none());
}

// ---------------------------------------------------------------------------
// 2. Fail-closed validation
// ---------------------------------------------------------------------------

/// **A section that lies is refused, in every way a section can lie.**
///
/// Each tamper below is one a corrupt cache, a truncated write or a hostile
/// producer could produce. The section hash catches the ones that change
/// content; repairing the hash does not help, because coverage and frame
/// bounds are re-derived from the image's own declared sites.
#[test]
fn a_lying_section_is_refused() {
    let mssa = polling_loop();
    let (bytes, frame, section) = section_bytes_for("tamper", &mssa);
    let maps = jx_ir::backend::cranelift::machine_maps(&mssa).expect("machine maps");
    let sites = GcPollSites::from_artifact(&maps);
    assert!(!section.records.is_empty(), "this shape has a poll site");

    // (a) A record deleted and the section hash repaired: coverage catches it.
    let mut holed = section.clone();
    holed.records.remove(0);
    holed.section_hash = gc_section_hash(&holed);
    let err = verify_gc_stack_map_section(&holed, frame, &sites)
        .expect_err("a poll site with no record must be refused");
    assert!(err.contains("no stack map record"), "got: {err}");

    // (b) A root the frame cannot hold, with both hash levels repaired. The
    //    artifact's maps declare no roots, so the tamper adds one — a
    //    producer claiming a root the frame cannot hold is exactly the lie
    //    the bounds check exists to catch.
    let mut outside = section.clone();
    outside.records[0]
        .live_gc_refs
        .push(GcStackMapLocation {
            value_id: 9_999,
            kind: LOC_KIND_STACK,
            reg_or_const: 0,
            offset: frame as i32 + 64,
        });
    for rec in &mut outside.records {
        rec.record_hash = gc_record_hash(rec);
    }
    outside.section_hash = gc_section_hash(&outside);
    let err = verify_gc_stack_map_section(&outside, frame, &sites)
        .expect_err("a root outside the frame must be refused");
    assert!(err.contains("outside the"), "got: {err}");

    // (c) A record's bytes flipped on the way to the loader: either the body
    //    no longer decodes or the record hash no longer matches it.
    let mut flipped = bytes.clone();
    let past_header = 16 + 8;
    flipped[past_header] ^= 0x01;
    match decode_gc_stack_map_section(&flipped) {
        Ok(tampered) => assert!(
            verify_gc_stack_map_section(&tampered, frame, &sites).is_err(),
            "a tampered record must be refused"
        ),
        Err(_) => {}
    }

    // (d) A frame size that is not the frame the image has.
    let err = verify_gc_stack_map_section(&section, frame + 8, &sites)
        .expect_err("the section must describe the image's frame");
    assert!(err.contains("the image has"), "got: {err}");

    // And the untouched section still passes every one of those checks.
    verify_gc_stack_map_section(&section, frame, &sites)
        .expect("the intact section is admissible");
}

/// **A truncated or mis-versioned container is refused, not guessed at.**
#[test]
fn a_malformed_container_is_refused() {
    let mssa = polling_loop();
    let (bytes, _, _) = section_bytes_for("malformed", &mssa);

    assert!(decode_gc_stack_map_section(&bytes[..bytes.len() - 1]).is_err());
    let mut extra = bytes.clone();
    extra.push(0);
    assert!(decode_gc_stack_map_section(&extra).is_err());
    let mut magic = bytes.clone();
    magic[0] = b'X';
    assert!(decode_gc_stack_map_section(&magic).is_err());
    let mut stale = bytes.clone();
    stale[4] = 9;
    assert!(decode_gc_stack_map_section(&stale).is_err());
    // Too short to even hold a header.
    assert!(decode_gc_stack_map_section(&bytes[..4]).is_err());
}

/// **A section that undercovers the manifest is refused — the packaging path
/// is fail-closed too.**
///
/// This is the check that matters for a cache: an artifact whose section
/// covers fewer sites than its manifest declares would let the collector stop
/// at a PC with no map.
#[test]
fn a_section_that_undercovers_the_artifact_is_refused() {
    let mssa = polling_loop();
    let maps = jx_ir::backend::cranelift::machine_maps(&mssa).expect("machine maps");
    let frame = FrameLayout::new(&mssa).frame_size();
    assert!(!maps.is_empty(), "this shape has a poll site");

    // A section covering only the first declared site, with a consistent
    // section hash, validated against all of them.
    let only_first = gc_stack_map_section_from_artifact(0, frame, &maps[..1]);
    let err = verify_gc_stack_map_section(&only_first, frame, &GcPollSites::from_artifact(&maps))
        .expect_err("an undercovering section must be refused");
    assert!(err.contains("no stack map record"), "got: {err}");

    // A section describing a site the artifact does not declare is refused
    // too — here the declared sites are all covered and one phantom record is
    // added on top, so the refusal can only come from the extra record.
    let mut phantom = gc_stack_map_section_from_artifact(0, frame, &maps);
    phantom
        .records
        .push(GcStackMapRecord {
            safepoint_id: Pc::new(9, 9).to_u64(),
            instruction_offset: 9,
            live_gc_refs: vec![],
            live_values: vec![],
            record_hash: [0u8; 32],
        });
    for rec in &mut phantom.records {
        rec.record_hash = gc_record_hash(rec);
    }
    phantom.section_hash = gc_section_hash(&phantom);
    let err = verify_gc_stack_map_section(&phantom, frame, &GcPollSites::from_artifact(&maps))
        .expect_err("a phantom record must be refused");
    assert!(err.contains("does not declare"), "got: {err}");
}

/// **A root the backend cannot place yet is refused, not shipped as a lie.**
///
/// This is the D2 heap-unification gap, pinned. `native_stack_maps` records a
/// live GC reference as `GcRefLocation::Register(value_id)` — the *logical*
/// value id, because the packager-facing form has no slot for a machine
/// location until C4 state reconciliation runs. The section's
/// `LOC_KIND_REGISTER` names a *machine* register, and a value id of 16 or
/// more is not one.
///
/// The refusal is the correct outcome and the reason the producer validates
/// before writing anything: shipping the section would hand the collector a
/// root in a register that does not exist, which is a use-after-move waiting
/// for a moving GC. The alternative — relaxing the register bound — would
/// make the section admissible and the collector wrong.
#[test]
fn a_root_the_backend_cannot_place_yet_is_refused() {
    let mssa = rooted_polling_loop();
    let maps = jx_ir::backend::cranelift::machine_maps(&mssa).expect("machine maps");
    assert!(
        maps.iter().any(|m| !m.live_gc_refs.is_empty()),
        "the rooted shape must record its root for this test to mean anything"
    );
    let frame = FrameLayout::new(&mssa).frame_size();

    let err = artifact_gc_section(0, frame, &maps)
        .expect_err("a root in a register that does not exist must be refused");
    assert!(
        err.contains("not an x86-64 general register"),
        "the refusal must name the register problem, got: {err}"
    );

    // The section is still *buildable* — the producer's job is to describe,
    // and the verifier's is to refuse — so the refusal is the validator's,
    // not a panic or a silently dropped root.
    let built = gc_stack_map_section_from_artifact(0, frame, &maps);
    assert!(
        verify_gc_stack_map_section(&built, frame, &GcPollSites::from_artifact(&maps)).is_err(),
        "and the verifier refuses the same section the producer refused"
    );
}

// ---------------------------------------------------------------------------
// 3. Determinism and the standalone run
// ---------------------------------------------------------------------------

/// **Two processes produce byte-identical artifacts, including the section.**
///
/// The section is derived from the artifact's own maps, so its determinism
/// follows from theirs — but the claim worth pinning is the whole container:
/// object, manifest, manifest-plus-section, image, and the object of a
/// *polling* shape with a real section in it.
///
/// The comparison is across a real process boundary, not a double emit in one
/// process: the child is this same test binary, re-executed with the child
/// environment variable set, so anything process-local (a randomized hash
/// seed, a counter, a clock) shows up as a difference rather than hiding
/// behind a warm allocator.
#[test]
fn two_processes_produce_byte_identical_artifacts() {
    /// What one side emits: the four containers compared below.
    fn digests() -> Vec<(&'static str, Vec<u8>)> {
        let plain = emit_shape("det-plain", &const_i64());
        let (_, my_section) = read_manifest_and_section(plain.manifest());
        let mut manifest_plus = fs::read(plain.manifest()).expect("read manifest");
        jx_ir::backend::cranelift::gc::append_gc_stack_map_trailer(&mut manifest_plus, &my_section)
            .expect("append");

        // A polling shape, so the object compared below carries a section
        // with real records in it rather than an empty one.
        let polling = polling_loop();
        let (gc_bytes, _, _) = section_bytes_for("det-polling", &polling);
        let polling_object = object_with_section("det-polling", &polling, Some(gc_bytes));

        vec![
            ("object", fs::read(plain.object()).expect("object")),
            ("manifest", fs::read(plain.manifest()).expect("manifest")),
            ("manifest+section", manifest_plus),
            ("image", fs::read(plain.exe()).expect("image")),
            ("polling-object", polling_object),
        ]
    }

    if std::env::var_os(CHILD_ENV).is_some() {
        // Child: emit and print digests. No assertions — the parent asserts.
        for (name, bytes) in digests() {
            println!("{DIGEST_PREFIX}{name}={}", blake3::hash(&bytes).to_hex());
        }
        return;
    }

    let mine = digests();
    let exe = std::env::current_exe().expect("this test's own binary");
    let child = Command::new(&exe)
        .arg("--exact")
        .arg("two_processes_produce_byte_identical_artifacts")
        .arg("--nocapture")
        .env(CHILD_ENV, "1")
        .output()
        .unwrap_or_else(|e| panic!("re-execute this test binary: {e}"));
    assert!(
        child.status.success(),
        "the child process failed: {}",
        String::from_utf8_lossy(&child.stderr)
    );
    let child_stdout = String::from_utf8_lossy(&child.stdout);

    for (name, bytes) in &mine {
        let want = blake3::hash(bytes).to_hex();
        let line = format!("{DIGEST_PREFIX}{name}=");
        let got = child_stdout
            .lines()
            .find_map(|l| l.trim().strip_prefix(&line))
            .unwrap_or_else(|| panic!("the child did not report a digest for {name}"));
        assert_eq!(
            got,
            want.as_str(),
            "{name} must be byte-identical across processes"
        );
    }
}

/// **The standalone image still runs, with no environment at all.**
///
/// The section is metadata: nothing in the code references it. Shipping it
/// must not change what the artifact computes.
#[test]
fn the_standalone_image_still_runs() {
    let e = emit_shape("run", &const_i64());
    let (code, stdout, stderr) = run_clean(e.exe());
    assert_eq!(code, Some(0), "the artifact must exit cleanly: {stderr}");
    assert_eq!(stdout.trim(), CONST_RESULT, "the value must be right");

    // The manifest-with-section container is what a loader would read; the
    // image it describes is the one that just ran.
    let (manifest, section) = read_manifest_and_section(e.manifest());
    verify_gc_stack_map_section(&section, manifest.unwind_info.frame_size, &sites_of(&manifest))
        .expect("the shipped section must validate");
}

// ---------------------------------------------------------------------------
// 4. The section inside the emitted object
// ---------------------------------------------------------------------------

/// **The object carries the section, and a loader can read it back.**
///
/// This is the end-to-end half of the contract: the artifact's maps → records
/// with logical PCs → the `.jxgcstackmaps` section of the object on disk. The
/// section is then validated against the poll sites the object itself
/// declares — coverage is re-derived from the artifact's maps, never from the
/// records being checked.
#[test]
fn the_object_carries_the_section_a_loader_can_read() {
    let mssa = polling_loop();
    let (bytes, frame, built) = section_bytes_for("object-section", &mssa);
    let object = object_with_section("object-section", &mssa, Some(bytes.clone()));

    let section = elf_gc_section(&object)
        .expect("the object must be readable")
        .expect("the object must carry the GC stack map section");
    assert_eq!(
        section.offset_kind, GC_SITE_LOGICAL,
        "the packaging path describes logical PCs"
    );
    assert_eq!(section.frame_size, frame);
    assert_eq!(section.func_id, built.func_id);
    assert!(
        !section.records.is_empty(),
        "the loop's poll site must produce a record"
    );
    assert_eq!(
        section.records[0].safepoint_id,
        Pc::new(
            (section.records[0].safepoint_id >> 32) as u32,
            section.records[0].safepoint_id as u32
        )
        .to_u64(),
        "the record names a logical PC"
    );

    // The bytes in the section are exactly the bytes that were attached.
    assert_eq!(
        encode_gc_stack_map_section(&section).expect("re-encode"),
        bytes,
        "the section round-trips through the object byte for byte"
    );
    assert_eq!(section, built, "and it is the section that was built");

    // Fail-closed, against the sites this object declares.
    let maps = jx_ir::backend::cranelift::machine_maps(&mssa).expect("machine maps");
    verify_gc_stack_map_section(&section, frame, &GcPollSites::from_artifact(&maps))
        .expect("the emitted section must validate");

    println!(
        "object: records={} frame={} section={}B",
        section.records.len(),
        frame,
        bytes.len()
    );
}

/// **The section is additive to the object: the code is unchanged and the
/// symbol table still describes the function.**
///
/// Nothing in the emitted code references the metadata object, so a linker
/// that keeps non-allocatable sections ships the maps and one that drops them
/// loses metadata only — never correctness.
#[test]
fn the_section_does_not_disturb_the_object_it_is_written_into() {
    let mssa = polling_loop();
    let (bytes, _, _) = section_bytes_for("additive-object", &mssa);
    let with = object_with_section("additive-with", &mssa, Some(bytes));
    let without = object_with_section("additive-without", &mssa, None);

    let secs_with = jx_ir::backend::cranelift::gc::elf_sections(&with).expect("sections");
    let secs_without = jx_ir::backend::cranelift::gc::elf_sections(&without).expect("sections");
    assert!(
        secs_with.iter().any(|s| s.name == GC_STACK_MAP_SECTION_NAME),
        "the object must carry the section"
    );
    assert!(
        !secs_without.iter().any(|s| s.name == GC_STACK_MAP_SECTION_NAME),
        "an object emitted without one must not invent it"
    );

    // The text section is unchanged: the section is metadata, not code.
    let text_with = secs_with.iter().find(|s| s.name == ".text").expect(".text");
    let text_without = secs_without.iter().find(|s| s.name == ".text").expect(".text");
    assert_eq!(text_with.size, text_without.size, "the code is the same size");
    assert_eq!(
        &with[text_with.offset..text_with.offset + text_with.size],
        &without[text_without.offset..text_without.offset + text_without.size],
        "the code bytes are identical"
    );

    // And the object still defines the compiled function. In a relocatable
    // object `st_value` is section-relative, so the entry offset is 0 when
    // the function is the first thing in `.text` — which it is here. What
    // matters is that the symbol resolves at all, that it lands inside
    // `.text`, and that the code it names is non-empty.
    let syms = symbol_sizes(&with).expect("symbols");
    assert!(
        syms.keys().any(|s| s == "jx_func_0"),
        "the object still defines the compiled function, got {syms:?}"
    );
    let (text, entry) = extract_text_and_symbol(&with, "jx_func_0").expect("the entry symbol");
    assert!(!text.is_empty(), "the object still carries code");
    assert!(
        (entry as usize) < text.len(),
        "the entry offset {entry} lands inside .text ({} bytes)",
        text.len()
    );
    assert!(
        syms.get("jx_func_0").copied().unwrap_or(0) > 0,
        "the compiled function has a size, got {syms:?}"
    );
}

// ---------------------------------------------------------------------------
// 5. Cross-backend differential
// ---------------------------------------------------------------------------

/// **The same MSSA produces the same records through both backends.**
///
/// A second native backend behind the same JX-MSSA contract is only a second
/// backend if it describes the same program. Both sides here build the
/// *packaging* form of the section — logical PCs, register roots — from the
/// same `MssaFunction` through each backend's own `native_stack_maps`
/// projection, so what is compared is the description, not the code.
///
/// The frame size agrees too, and for a reason worth stating: both backends
/// report the frame the *MSSA layout* describes, not the frame each code
/// generator happens to emit. The emitted frames differ; the described one is
/// the reconciliation target.
#[cfg(feature = "llvm-backend")]
#[test]
fn the_same_mssa_produces_the_same_records_through_both_backends() {
    use jx_ir::backend::llvm::{LlvmBuilder, LlvmEmitter};

    let mssa = polling_loop();

    // Cranelift: the artifact path's own projection.
    let cl_maps = jx_ir::backend::cranelift::machine_maps(&mssa).expect("cranelift maps");
    let cl_frame = FrameLayout::new(&mssa).frame_size();
    let cl_section = artifact_gc_section(0, cl_frame, &cl_maps).expect("cranelift section");

    // LLVM: the same projection, from the same MSSA.
    let context = inkwell::context::Context::create();
    let mut llvm_builder = LlvmBuilder::new(&context, "jx_cl_gc_diff");
    llvm_builder.build_function(&mssa).expect("LLVM IR build");
    llvm_builder
        .verify_machine_map_coverage(&mssa)
        .expect("C4 machine-map coverage");
    let llvm_maps = llvm_builder.native_stack_maps(&mssa);
    let llvm_frame = FrameLayout::new(&mssa).frame_size();
    let llvm_section = jx_ir::backend::llvm::gc::gc_stack_map_section_from_artifact(
        0,
        llvm_frame,
        &llvm_maps,
    );

    // The maps themselves agree, so the sections built from them must.
    assert_eq!(cl_maps, llvm_maps, "both backends describe the same sites and roots");
    assert_eq!(cl_section.offset_kind, llvm_section.offset_kind);
    assert_eq!(cl_section.func_id, llvm_section.func_id);
    assert_eq!(cl_section.frame_size, llvm_section.frame_size);
    assert_eq!(
        cl_section.records.len(),
        llvm_section.records.len(),
        "one record per declared site on both sides"
    );

    for (cl, ll) in cl_section.records.iter().zip(llvm_section.records.iter()) {
        assert_eq!(cl.safepoint_id, ll.safepoint_id, "the same site");
        assert_eq!(
            cl.instruction_offset, ll.instruction_offset,
            "the same logical position"
        );
        assert_eq!(cl.live_gc_refs, ll.live_gc_refs, "the same roots, in the same places");
        // The record hash is a function of the content, so equal content
        // means equal hashes — and a difference here would mean one backend
        // had quietly changed what it records.
        assert_eq!(cl.record_hash, ll.record_hash, "the same content hashes the same");
    }

    // Both sections validate against the sites they were built from.
    verify_gc_stack_map_section(&cl_section, cl_frame, &GcPollSites::from_artifact(&cl_maps))
        .expect("the Cranelift section must validate");
    verify_gc_stack_map_section(
        &llvm_section,
        llvm_frame,
        &jx_ir::backend::llvm::gc::GcPollSites::from_artifact(&llvm_maps),
    )
    .expect("the LLVM section must validate");

    // The Cranelift object really is a Cranelift object, and the LLVM one
    // really is an LLVM object: the differential is between two code
    // generators, not one backend compared with itself.
    let (gc_bytes, _, _) = section_bytes_for("diff-cl", &mssa);
    let cl_object = object_with_section("diff-cl", &mssa, Some(gc_bytes));
    let triple = inkwell::targets::TargetMachine::get_default_triple()
        .as_str()
        .to_str()
        .unwrap()
        .to_string();
    let llvm_object = LlvmEmitter::new(&triple)
        .expect("emitter")
        .emit(llvm_builder.module())
        .expect("emit")
        .code;
    assert_eq!(
        elf_gc_section(&cl_object)
            .expect("readable")
            .expect("the Cranelift object carries its section"),
        cl_section,
        "the Cranelift object ships the section it was given"
    );
    assert_ne!(
        cl_object.len(),
        llvm_object.len(),
        "the two backends do not emit the same bytes — they are two code \
         generators, and only the description has to agree"
    );
}

/// **The D2 gap is shared, not a Cranelift quirk.**
///
/// The rooted shape is refused by *both* backends' validators, from the same
/// projection. That is the evidence that the gap lives in the packager-facing
/// form — which C4 state reconciliation has to close — and not in one code
/// generator's lowering.
#[cfg(feature = "llvm-backend")]
#[test]
fn the_root_placement_gap_is_shared_by_both_backends() {
    use jx_ir::backend::llvm::LlvmBuilder;

    let mssa = rooted_polling_loop();
    let frame = FrameLayout::new(&mssa).frame_size();

    let cl_maps = jx_ir::backend::cranelift::machine_maps(&mssa).expect("cranelift maps");
    let context = inkwell::context::Context::create();
    let mut llvm_builder = LlvmBuilder::new(&context, "jx_cl_gc_gap");
    llvm_builder.build_function(&mssa).expect("LLVM IR build");
    let llvm_maps = llvm_builder.native_stack_maps(&mssa);

    // Same projection, same unplaceable root.
    assert_eq!(cl_maps, llvm_maps, "both backends record the root the same way");

    let cl_built = gc_stack_map_section_from_artifact(0, frame, &cl_maps);
    let ll_built = jx_ir::backend::llvm::gc::gc_stack_map_section_from_artifact(
        0,
        frame,
        &llvm_maps,
    );
    assert_eq!(cl_built, ll_built, "the two sections are the same section");

    let cl_err = verify_gc_stack_map_section(&cl_built, frame, &GcPollSites::from_artifact(&cl_maps))
        .expect_err("the Cranelift validator must refuse it");
    let ll_err = verify_gc_stack_map_section(
        &ll_built,
        frame,
        &jx_ir::backend::llvm::gc::GcPollSites::from_artifact(&llvm_maps),
    )
    .expect_err("the LLVM validator must refuse it too");
    assert!(
        cl_err.contains("not an x86-64 general register"),
        "got: {cl_err}"
    );
    assert!(
        ll_err.contains("not an x86-64 general register"),
        "got: {ll_err}"
    );
}