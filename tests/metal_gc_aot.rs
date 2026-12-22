//! JX-Metal — GC stack maps as *image-side* data (BASELINE F2 / contract C4).
//!
//! The compiler-side half of the contract lives in `backend::llvm::gc`: the
//! stack maps are built from the MSSA safepoints, their offsets are read off
//! the emitted IR, and coverage is re-derived from the safepoints rather than
//! from the records being checked. This suite is the other half — the half a
//! deployed artifact needs:
//!
//! 1. **The maps travel inside the artifact.** `StackMapEmitter::emit_gc_section`
//!    writes them as the `.jxgcstackmaps` ELF section of the emitted object, so
//!    a loader reads them off the bytes on disk with no compiler present; and
//!    `append_gc_stack_map_trailer` appends the same body to the `.jxma`
//!    manifest, self-locating, so a container written before the section
//!    existed decodes exactly as it always did.
//! 2. **They are fail-closed.** Every record carries a blake3 hash of its own
//!    content and the section a hash chaining those records;
//!    `verify_gc_stack_map_section` re-derives all of it plus poll-site
//!    coverage and frame bounds. A dropped record (even with the section hash
//!    repaired), a root outside its frame, a register outside the GPR file, a
//!    constant standing in for a heap pointer — each is a refusal.
//! 3. **They are byte-deterministic and additive.** Two emits of the same
//!    program produce the same bytes including the new section, and the
//!    standalone image still runs under `env -i`.
//!
//! Both producer paths are exercised. The **packaging** path takes the maps an
//! artifact manifest already ships and re-encodes them with hashes; the
//! **native** path takes MSSA safepoints and writes the section into the object
//! the emitter produces. They use different site identities for a reason this
//! suite pins down: an IR instruction index is not stable across code
//! generation (see `code_generation_moves_the_ir_so_the_artifact_uses_logical_pcs`),
//! which is exactly why the packager's maps are logical PCs.
//!
//! Feature-gated on `llvm-backend`; without it the suite reports the fallback.

#![cfg(feature = "llvm-backend")]

use std::path::{Path, PathBuf};
use std::process::Command;

use jx_ir::artifact::format::MetalArtifactManifest;
use jx_ir::backend::llvm::emit::{elf_sections, LlvmEmitter};
use jx_ir::backend::llvm::gc::{
    build_stack_maps_in_function, decode_gc_stack_map_section, encode_gc_stack_map_section,
    gc_record_hash, gc_section_hash, gc_stack_map_section_from_artifact,
    safepoint_call_offsets, split_gc_stack_map_trailer, verify_gc_stack_map_section, GcPollSites,
    GcStackMapSection, StackMapEmitter, GC_STACK_MAP_SECTION_NAME, LOC_KIND_STACK,
};
use jx_ir::backend::llvm::LlvmBuilder;
use jx_ir::backend::mssa::continuation::frame::FrameLayout;
use jx_ir::backend::mssa::{MInstId, MOp, MType, MValueId, MssaFunction};
use jx_ir::vm::bytecode::Pc;

/// Per-task scratch root. Everything this suite writes lives here.
const SCRATCH: &str = "/tmp/opencode/metal-gcaot/tests";

/// An admitted shape that **allocates**: the object literal makes the artifact
/// carry real GC-poll sites. A shape with no safepoints would make every
/// coverage assertion below vacuous.
const ALLOCATING_SHAPE: &str = "let o = {x: 1.5};\no.x;\n";

/// The value the allocating shape returns.
const ALLOCATING_SHAPE_RESULT: &str = "1.5";

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

fn scratch(tag: &str) -> PathBuf {
    let dir = Path::new(SCRATCH).join(format!("{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    dir
}

/// What one emission produced: the image, the object and the manifest bytes.
struct Artifact {
    image: PathBuf,
    object: PathBuf,
    manifest_bytes: Vec<u8>,
}

/// Emit a standalone artifact for `src` through the real driver.
fn emit_artifact(tag: &str, src: &str) -> Artifact {
    let dir = scratch(tag);
    let src_path = dir.join("shape.js");
    std::fs::write(&src_path, src).expect("write source");
    let out = dir.join("shape");
    let emitted = Command::new(env!("CARGO_BIN_EXE_jx"))
        .arg("--tier=metal-only")
        .arg("-o")
        .arg(&out)
        .arg(&src_path)
        .output()
        .expect("spawn jx");
    assert!(
        emitted.status.success(),
        "{tag}: artifact emission failed: {}",
        String::from_utf8_lossy(&emitted.stderr)
    );
    let manifest_bytes = std::fs::read(dir.join("shape.jxma")).expect("read manifest");
    Artifact {
        image: out,
        object: dir.join("shape.o"),
        manifest_bytes,
    }
}

/// Run a deployed image with no environment at all.
fn run_deployed(exe: &Path) -> (Option<i32>, String, String) {
    let out = Command::new("env")
        .arg("-i")
        .arg(exe)
        .output()
        .unwrap_or_else(|e| panic!("spawn the artifact under `env -i`: {e}"));
    (
        out.status.code(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// Decode the manifest a shipped container carries.
///
/// The loader protocol: the JXGM trailer is split off *first*, and the base
/// container is what a manifest decoder reads. The base is byte-recoverable,
/// so a decoder never has to tolerate trailing bytes — and one that tries to
/// read the trailer as its own extension refuses, which is the correct
/// answer for a container this build cannot read exactly.
fn read_manifest(bytes: &[u8]) -> MetalArtifactManifest {
    let (base_len, _) =
        split_gc_stack_map_trailer(bytes).expect("the container must split");
    MetalArtifactManifest::decode(&bytes[..base_len]).expect("the manifest must decode")
}

/// The section the artifact's own maps describe, in packaging form.
fn section_from(a: &Artifact) -> (MetalArtifactManifest, GcStackMapSection) {
    let manifest = read_manifest(&a.manifest_bytes);
    let section = jx_ir::backend::llvm::gc::gc_stack_map_section_from_artifact(
        manifest.unwind_info.func_id,
        manifest.unwind_info.frame_size,
        &manifest.stack_maps,
    );
    (manifest, section)
}

// ---------------------------------------------------------------------------
// 1. The artifact's own maps, as a validated section
// ---------------------------------------------------------------------------

/// **An allocating artifact really does carry GC-poll sites, and they survive
/// as a validated section.**
///
/// The manifest is the packager's description of the object; the section is the
/// same description re-encoded with hashes, in the form a loader reads off the
/// image. This is the evidence that the maps are real: the shape allocates, so
/// `stack_maps` is non-empty, and every site the manifest declares is covered
/// by exactly one record.
///
/// The current scalar bridge records the poll sites but marks no live GC
/// reference at them (the D2 heap-unification gap: `live_gc_refs` and
/// `gc_ref_offsets` are empty for every admitted shape). The section is
/// therefore validated for what it can be validated for here — coverage,
/// determinism, frame bounds — and the native path below is what proves the
/// root locations themselves round-trip. A section is not wrong for describing
/// a site with nothing live at it; it would be wrong for describing one the
/// image does not have, and that is what the validator refuses.
#[test]
fn the_artifacts_own_maps_survive_as_a_validated_section() {
    let a = emit_artifact("validated", ALLOCATING_SHAPE);
    let (manifest, section) = section_from(&a);

    assert!(
        !manifest.stack_maps.is_empty(),
        "an allocating shape must record GC-poll sites, got none"
    );
    assert_eq!(
        section.records.len(),
        manifest.stack_maps.len(),
        "one record per declared site"
    );
    assert!(
        manifest.unwind_info.frame_size > 0,
        "a compiled function has a frame"
    );
    assert_eq!(
        section.offset_kind,
        jx_ir::backend::llvm::gc::GC_SITE_LOGICAL,
        "the packaging path describes logical PCs"
    );

    // Fail-closed, against the sites the artifact itself declares.
    verify_gc_stack_map_section(
        &section,
        manifest.unwind_info.frame_size,
        &GcPollSites::from_artifact(&manifest.stack_maps),
    )
    .expect("the packaging path must validate");

    println!(
        "validated: sites={} frame={} section={}B",
        section.records.len(),
        section.frame_size,
        encode_gc_stack_map_section(&section).expect("encode").len()
    );
}

/// **The section is additive: a manifest with it appended decodes exactly as
/// it did without it.**
///
/// The trailer form is self-locating, so the base container is recoverable
/// byte for byte and a loader that predates the section never sees it. The
/// artifact path appends the section itself, so the shipped container is the
/// case under test: splitting it must yield the manifest untouched *and* a
/// base that, on its own, is a container with no section at all.
#[test]
fn the_section_is_additive_to_the_manifest_container() {
    let a = emit_artifact("additive", ALLOCATING_SHAPE);
    let (manifest, section) = section_from(&a);

    let (base_len, found) =
        split_gc_stack_map_trailer(&a.manifest_bytes).expect("the trailer must split");
    let found = found.expect("the shipped manifest carries the section");
    assert_eq!(found, section, "the round trip is lossless");

    // The base container is byte-recoverable and decodes as the manifest it
    // always was.
    let reread = read_manifest(&a.manifest_bytes[..base_len]);
    assert_eq!(reread, manifest, "the manifest is unchanged");

    // And that base — a container written before the section existed — splits
    // to "no section", not to an error.
    let (base_only, none) =
        split_gc_stack_map_trailer(&a.manifest_bytes[..base_len]).expect("no magic, no section");
    assert_eq!(base_only, base_len, "the base is the whole container");
    assert!(none.is_none());
}

// ---------------------------------------------------------------------------
// 2. Fail-closed validation
// ---------------------------------------------------------------------------

/// **A section that lies is refused, in every way a section can lie.**
///
/// Each tamper below is one a corrupt cache, a truncated write or a hostile
/// producer could produce. The section hash catches the ones that change
/// content; repairing the hash does not help, because coverage and frame bounds
/// are re-derived from the image's own declared sites.
#[test]
fn a_lying_section_is_refused() {
    let a = emit_artifact("tamper", ALLOCATING_SHAPE);
    let (manifest, section) = section_from(&a);
    let frame = manifest.unwind_info.frame_size;
    let sites = GcPollSites::from_artifact(&manifest.stack_maps);
    assert!(section.records.len() >= 2, "this shape has several sites");

    // (a) A record deleted and the section hash repaired: coverage catches it.
    let mut holed = section.clone();
    holed.records.remove(0);
    holed.section_hash = gc_section_hash(&holed);
    let err = verify_gc_stack_map_section(&holed, frame, &sites)
        .expect_err("a poll site with no record must be refused");
    assert!(err.contains("no stack map record"), "got: {err}");

    // (b) A root moved outside its frame, with both hash levels repaired. The
    //    artifact's own maps declare no roots, so the tamper adds one — a
    //    producer claiming a root the frame cannot hold is exactly the lie the
    //    bounds check exists to catch.
    let mut outside = section.clone();
    outside.records[0]
        .live_gc_refs
        .push(jx_ir::backend::llvm::gc::GcStackMapLocation {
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
    let mut bytes = encode_gc_stack_map_section(&section).expect("encode");
    let past_header = 16 + 8;
    bytes[past_header] ^= 0x01;
    match decode_gc_stack_map_section(&bytes) {
        Ok(tampered) => {
            assert!(
                verify_gc_stack_map_section(&tampered, frame, &sites).is_err(),
                "a tampered record must be refused"
            );
        }
        Err(_) => {}
    }

    // (d) A frame size that is not the frame the image has.
    let err = verify_gc_stack_map_section(&section, frame + 8, &sites)
        .expect_err("the section must describe the image's frame");
    assert!(err.contains("the image has"), "got: {err}");

    // And the untouched section still passes every one of those checks.
    verify_gc_stack_map_section(&section, frame, &sites).expect("the intact section is admissible");
}

/// **A truncated or mis-versioned container is refused, not guessed at.**
#[test]
fn a_malformed_container_is_refused() {
    let a = emit_artifact("malformed", ALLOCATING_SHAPE);
    let (_, section) = section_from(&a);
    let bytes = encode_gc_stack_map_section(&section).expect("encode");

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

/// **A section that undercovers the manifest is refused — the packaging path is
/// fail-closed too.**
///
/// This is the check that matters for a cache: an artifact whose section covers
/// fewer sites than its manifest declares would let the collector stop at a PC
/// with no map.
#[test]
fn a_section_that_undercovers_the_manifest_is_refused() {
    let a = emit_artifact("undercover", ALLOCATING_SHAPE);
    let manifest = read_manifest(&a.manifest_bytes);
    let frame = manifest.unwind_info.frame_size;
    assert!(manifest.stack_maps.len() >= 2, "this shape has several sites");

    // A section covering only the first declared site, with a consistent
    // section hash, validated against all of them.
    let only_first = jx_ir::backend::llvm::gc::gc_stack_map_section_from_artifact(
        manifest.unwind_info.func_id,
        frame,
        &manifest.stack_maps[..1],
    );
    let err = verify_gc_stack_map_section(
        &only_first,
        frame,
        &GcPollSites::from_artifact(&manifest.stack_maps),
    )
    .expect_err("an undercovering section must be refused");
    assert!(err.contains("no stack map record"), "got: {err}");

    // A section describing a site the manifest does not declare is refused
    // too — here the declared sites are all covered and one phantom record is
    // added on top, so the refusal can only come from the extra record.
    let mut phantom_section = jx_ir::backend::llvm::gc::gc_stack_map_section_from_artifact(
        manifest.unwind_info.func_id,
        frame,
        &manifest.stack_maps,
    );
    phantom_section
        .records
        .push(jx_ir::backend::llvm::gc::GcStackMapRecord {
            safepoint_id: Pc::new(9, 9).to_u64(),
            instruction_offset: 9,
            live_gc_refs: vec![],
            live_values: vec![],
            record_hash: [0u8; 32],
        });
    for rec in &mut phantom_section.records {
        rec.record_hash = gc_record_hash(rec);
    }
    phantom_section.section_hash = gc_section_hash(&phantom_section);
    let err = verify_gc_stack_map_section(
        &phantom_section,
        frame,
        &GcPollSites::from_artifact(&manifest.stack_maps),
    )
    .expect_err("a phantom record must be refused");
    assert!(err.contains("does not declare"), "got: {err}");
}

// ---------------------------------------------------------------------------
// 3. Determinism and the standalone run
// ---------------------------------------------------------------------------

/// **Two emits are byte-identical, including the new section.**
///
/// The section is derived from the artifact's own maps, so its determinism
/// follows from theirs — but the claim worth pinning is the whole container:
/// object, manifest, and manifest-plus-section. The artifact path appends the
/// section itself, so the bytes on disk are the evidence: the ELF surgery is
/// a pure function of the object and the section, with no timestamp, path or
/// ordering of its own to leak in.
#[test]
fn two_emits_are_byte_identical_including_the_section() {
    let first = emit_artifact("det-a", ALLOCATING_SHAPE);
    let second = emit_artifact("det-b", ALLOCATING_SHAPE);

    let obj_a = std::fs::read(&first.object).expect("object a");
    let obj_b = std::fs::read(&second.object).expect("object b");
    assert_eq!(obj_a, obj_b, "the object is byte-identical across processes");

    assert_eq!(
        first.manifest_bytes, second.manifest_bytes,
        "the manifest is byte-identical across processes"
    );

    // The shipped container already ends with the section, so the "plus" is
    // what is on disk rather than a second append.
    let (base_a, section_a) =
        split_gc_stack_map_trailer(&first.manifest_bytes).expect("the trailer must split");
    let (base_b, section_b) =
        split_gc_stack_map_trailer(&second.manifest_bytes).expect("the trailer must split");
    let section_a = section_a.expect("the first artifact carries the section");
    let section_b = section_b.expect("the second artifact carries the section");
    assert_eq!(section_a, section_b, "the section is byte-identical");
    assert_eq!(
        &first.manifest_bytes[..base_a],
        &second.manifest_bytes[..base_b],
        "the base container is byte-identical"
    );

    let img_a = std::fs::read(&first.image).expect("image a");
    let img_b = std::fs::read(&second.image).expect("image b");
    assert_eq!(img_a, img_b, "the linked image is byte-identical");
}

/// **The standalone image still runs, with no environment at all.**
///
/// The section is metadata: nothing in the code references it. Shipping it
/// must not change what the artifact computes.
#[test]
fn the_standalone_image_still_runs() {
    let a = emit_artifact("run", ALLOCATING_SHAPE);
    let (code, stdout, stderr) = run_deployed(&a.image);
    assert_eq!(code, Some(0), "the artifact must exit cleanly: {stderr}");
    assert_eq!(stdout.trim(), ALLOCATING_SHAPE_RESULT, "the value must be right");

    // The shipped container is what a loader would read; the image it
    // describes is the one that just ran.
    let (manifest, section) = section_from(&a);
    let (base_len, found) =
        split_gc_stack_map_trailer(&a.manifest_bytes).expect("the trailer must split");
    let base = manifest.encode();
    assert_eq!(
        &a.manifest_bytes[..base_len],
        &base[..],
        "the base container is the manifest, byte for byte"
    );
    verify_gc_stack_map_section(
        found.as_ref().expect("the section is there"),
        manifest.unwind_info.frame_size,
        &GcPollSites::from_artifact(&manifest.stack_maps),
    )
    .expect("the shipped section must validate");
    assert_eq!(found.as_ref(), Some(&section), "the shipped section is the artifact's own");
}

// ---------------------------------------------------------------------------
// 3b. The shipped artifact: the section inside the object and the manifest
// ---------------------------------------------------------------------------

/// The GC stack map section read straight off an object's bytes, the way a
/// loader reads it: no compiler, no manifest, nothing but the ELF.
fn object_section(object: &[u8]) -> GcStackMapSection {
    let secs = elf_sections(object).expect("section table");
    let sec = secs
        .iter()
        .find(|s| s.name == GC_STACK_MAP_SECTION_NAME)
        .expect("the object must carry the GC stack map section");
    let end = sec.offset + sec.size;
    decode_gc_stack_map_section(&object[sec.offset..end]).expect("the section must decode")
}

/// The section a shipped `.jxma` carries as its trailer.
fn shipped_section(manifest_bytes: &[u8]) -> GcStackMapSection {
    let (_, found) = split_gc_stack_map_trailer(manifest_bytes).expect("the trailer must split");
    found.expect("the shipped manifest carries the section")
}

/// **The artifact the driver ships carries the section inside its object.**
///
/// This is the end of the shipping path: `jx --tier=metal-only -o` writes an
/// object whose `.jxgcstackmaps` section is the artifact's own maps, encoded
/// with hashes, and validated against the poll sites the manifest declares.
/// The object is still a sound relocatable object afterwards — the surgery is
/// additive metadata, so the structural verifier that ran before it still
/// passes on the bytes that were written.
#[test]
fn the_shipped_object_carries_the_gc_stack_map_section() {
    let a = emit_artifact("shipped-object", ALLOCATING_SHAPE);
    let manifest = read_manifest(&a.manifest_bytes);
    let object = std::fs::read(&a.object).expect("the object on disk");
    let frame = manifest.unwind_info.frame_size;
    assert!(manifest.stack_maps.len() >= 2, "this shape has several sites");

    // The section is there, as a non-allocatable PROGBITS section: metadata,
    // not code, so a linker that keeps it ships the maps and one that drops
    // them loses metadata only.
    let secs = elf_sections(&object).expect("section table");
    let sec = secs
        .iter()
        .find(|s| s.name == GC_STACK_MAP_SECTION_NAME)
        .expect("the object must carry the GC stack map section");
    assert_eq!(sec.sh_type, 1, "the section is PROGBITS");
    assert_eq!(sec.flags & 0x2, 0, "the section is not allocated: nothing loads it");

    // It decodes, and it validates fail-closed against the sites the
    // manifest declares.
    let section = object_section(&object);
    assert_eq!(section.offset_kind, jx_ir::backend::llvm::gc::GC_SITE_LOGICAL);
    assert_eq!(section.func_id, manifest.unwind_info.func_id);
    assert_eq!(section.frame_size, frame);
    assert_eq!(section.records.len(), manifest.stack_maps.len());
    verify_gc_stack_map_section(&section, frame, &GcPollSites::from_artifact(&manifest.stack_maps))
        .expect("the shipped section must validate");

    // It is the section the artifact's own maps describe — not a re-derivation
    // that happens to look similar.
    let (_, from_manifest) = section_from(&a);
    assert_eq!(section, from_manifest, "object and manifest describe the same maps");

    // The object is still a sound relocatable object: the structural gate the
    // emitter ran before the surgery still passes on the bytes written.
    jx_ir::backend::llvm::emit::verify_standalone_object(&object)
        .expect("the section-carrying object must still be structurally sound");

    // And the code is untouched: the entry symbol is still defined and the
    // text section still holds it.
    let syms = jx_ir::backend::llvm::emit::elf_symbols(&object, &secs).expect("symbols");
    assert!(
        syms.iter().any(|s| s.name == manifest.entry_symbol),
        "the entry symbol survives the surgery"
    );
}

/// **Both halves of the shipped artifact describe the same section.**
///
/// The object's section and the manifest's trailer are built from the same
/// maps in the same call, so they must agree byte for byte. A loader that
/// reads one and validates the other is checking a real invariant, not a
/// coincidence of encoding.
#[test]
fn the_shipped_manifest_and_object_describe_the_same_section() {
    let a = emit_artifact("shipped-both", ALLOCATING_SHAPE);
    let manifest = read_manifest(&a.manifest_bytes);
    let object = std::fs::read(&a.object).expect("the object on disk");

    let from_object = object_section(&object);
    let from_manifest = shipped_section(&a.manifest_bytes);
    assert_eq!(
        from_object, from_manifest,
        "the object's section and the manifest's trailer are the same section"
    );

    // The raw bytes agree too: the trailer is `body | magic | version |
    // body_len`, so its body is the section's body verbatim.
    let encoded = encode_gc_stack_map_section(&from_object).expect("encode");
    let body_len = encoded.len() - 16;
    let (base_len, _) = split_gc_stack_map_trailer(&a.manifest_bytes).expect("split");
    assert_eq!(
        &a.manifest_bytes[base_len..base_len + body_len],
        &encoded[16..],
        "the trailer body is the section body"
    );
    assert_eq!(
        &a.manifest_bytes[base_len + body_len..base_len + body_len + 4],
        b"JXGM",
        "the trailer is self-locating"
    );

    // The manifest's hashes cover the object that carries the section, so
    // neither half can be swapped without the other noticing.
    let image = std::fs::read(&a.image).expect("the image on disk");
    manifest
        .check_hashes(&object, Some(&image))
        .expect("the manifest must describe the bytes on disk");
}

/// **A tampered section in the shipped object is refused by a loader.**
///
/// The section is image-side data: what a collector acts on is what it reads
/// off the object, so every tamper a corrupt cache or a hostile producer
/// could write has to be caught by the same validation the shipper ran. The
/// manifest's object hash is the second line of defence — a tampered object
/// no longer hashes to what the manifest says it is.
#[test]
fn a_tampered_section_in_the_shipped_object_is_refused() {
    let a = emit_artifact("shipped-tamper", ALLOCATING_SHAPE);
    let manifest = read_manifest(&a.manifest_bytes);
    let object = std::fs::read(&a.object).expect("the object on disk");
    let frame = manifest.unwind_info.frame_size;
    let sites = GcPollSites::from_artifact(&manifest.stack_maps);
    let secs = elf_sections(&object).expect("section table");
    let sec = secs
        .iter()
        .find(|s| s.name == GC_STACK_MAP_SECTION_NAME)
        .expect("the section");
    let start = sec.offset;
    let intact = object_section(&object);
    assert!(intact.records.len() >= 2, "this shape has several sites");

    // (a) One byte flipped inside the section: either the body no longer
    //     decodes or a record no longer hashes to its content.
    let mut flipped = object.clone();
    flipped[start + 20] ^= 0x01;
    match decode_gc_stack_map_section(&flipped[start..start + sec.size]) {
        Ok(tampered) => assert!(
            verify_gc_stack_map_section(&tampered, frame, &sites).is_err(),
            "a flipped byte must be refused"
        ),
        Err(_) => {}
    }

    // (b) A record dropped and the section hash repaired: coverage is
    //     re-derived from the declared sites, so the hole is still caught.
    let mut holed = intact.clone();
    holed.records.remove(0);
    holed.section_hash = gc_section_hash(&holed);
    let err = verify_gc_stack_map_section(&holed, frame, &sites)
        .expect_err("a poll site with no record must be refused");
    assert!(err.contains("no stack map record"), "got: {err}");

    // (c) The manifest's own view: an object whose section was edited no
    //     longer hashes to what the manifest recorded.
    let image = std::fs::read(&a.image).expect("the image on disk");
    let mut edited = std::fs::read(&a.object).expect("the object on disk");
    edited[start + 20] ^= 0x01;
    assert!(
        manifest.check_hashes(&edited, Some(&image)).is_err(),
        "the manifest must notice a changed object"
    );
    manifest
        .check_hashes(&object, Some(&image))
        .expect("the untouched object still matches");
}

/// **Both backends ship the same section for the same maps.**
///
/// C4 is a contract, not a backend: the LLVM artifact path and the Cranelift
/// artifact path both turn one set of machine maps into image-side data. A
/// loader validates either one with the same rules and reads the same wire
/// form, so the packagers must agree byte for byte on the same input — the
/// maps a backend hands its packager are the artifact's own, and what the
/// packager does with them is shared, not per-backend.
///
/// The maps here are the artifact form both backends produce: logical PCs and
/// roots named as registers or frame slots. Register numbers stay inside the
/// GPR file and slots inside the frame, because that is what an admissible
/// map is — a packager handed anything else must refuse, which is the
/// fail-closed half of the contract and is pinned elsewhere.
#[cfg(feature = "cranelift-backend")]
#[test]
fn both_backends_ship_the_same_section_for_the_same_maps() {
    use jx_ir::artifact::format::{GcRefLocation, StackMap};

    let frame = 64u32;
    let maps = vec![
        // One site with a register root and a frame-slot root.
        StackMap {
            pc: jx_ir::vm::bytecode::Pc::new(0, 0),
            live_gc_refs: vec![GcRefLocation::Register(3), GcRefLocation::StackSlot(8)],
        },
        // A second site, so coverage is more than one record.
        StackMap {
            pc: jx_ir::vm::bytecode::Pc::new(0, 7),
            live_gc_refs: vec![GcRefLocation::Register(12)],
        },
    ];
    let sites = GcPollSites::from_artifact(&maps);

    // Both packagers, each validated fail-closed against the same sites.
    let llvm = gc_stack_map_section_from_artifact(0, frame, &maps);
    verify_gc_stack_map_section(&llvm, frame, &sites).expect("the LLVM section must validate");
    let cl = jx_ir::backend::cranelift::gc::artifact_gc_section(0, frame, &maps)
        .expect("the Cranelift section must validate");

    // Same content: same frame, same offset kind, same sites, same roots.
    assert_eq!(llvm.frame_size, cl.frame_size, "the same frame");
    assert_eq!(llvm.offset_kind, cl.offset_kind, "the same offset kind");
    assert_eq!(llvm.func_id, cl.func_id, "the same function identity");
    assert_eq!(llvm.records.len(), cl.records.len(), "the same sites");
    for (l, c) in llvm.records.iter().zip(cl.records.iter()) {
        assert_eq!(l.safepoint_id, c.safepoint_id, "the same site identity");
        assert_eq!(
            l.instruction_offset, c.instruction_offset,
            "the same logical offset"
        );
        assert_eq!(l.live_gc_refs, c.live_gc_refs, "the same roots, in the same places");
    }

    // And the same bytes: the two backends keep their own copy of the codec,
    // so the equivalence worth pinning is the wire form itself. A loader that
    // reads one can read the other without knowing which backend wrote it.
    let llvm_bytes = encode_gc_stack_map_section(&llvm).expect("encode");
    let cl_bytes = jx_ir::backend::cranelift::gc::encode_gc_stack_map_section(&cl)
        .expect("encode");
    assert_eq!(
        llvm_bytes, cl_bytes,
        "both backends encode the same maps as the same section bytes"
    );

    // Fail-closed is shared too: the same inadmissible maps are refused by
    // both packagers, for the same reason. A root outside the frame is not a
    // location, and neither backend may ship one as if it were.
    let mut bad = maps.clone();
    bad[0].live_gc_refs[1] = GcRefLocation::StackSlot(frame as i32 + 64);
    let bad_sites = GcPollSites::from_artifact(&bad);
    let llvm_bad = gc_stack_map_section_from_artifact(0, frame, &bad);
    let llvm_err = verify_gc_stack_map_section(&llvm_bad, frame, &bad_sites)
        .expect_err("the LLVM packager must refuse a root outside the frame");
    let cl_err = jx_ir::backend::cranelift::gc::artifact_gc_section(0, frame, &bad)
        .expect_err("the Cranelift packager must refuse the same maps");
    assert!(
        llvm_err.contains("outside the") && cl_err.contains("outside the"),
        "both refuse for the same reason: llvm={llvm_err:?} cl={cl_err:?}"
    );

    // Each backend's own artifact path is what ships this section: the
    // Cranelift path writes it into its object and appends it to its manifest
    // trailer (pinned by `cranelift_artifact`/`cranelift_gc`), and the LLVM
    // path — the driver path this suite exercises above — now does exactly
    // the same. The packagers agreeing is what makes those two shipping
    // paths interchangeable to a loader.
}

// ---------------------------------------------------------------------------
// 4. The native path: the section inside the emitted object
// ---------------------------------------------------------------------------

/// A loop with an explicit safepoint and a pointer parameter, so the maps have
/// a real GC root (the receiver) and a real poll site in the loop body.
fn safepoint_loop_mssa() -> MssaFunction {
    use jx_ir::backend::mssa::{ConstImm, CmpOp};
    use jx_ir::ir::pcssa::ids::EdgeId;
    use std::collections::BTreeMap;

    let mut f = MssaFunction::new(MType::F64);
    f.params.push((MValueId(0), MType::Ptr));
    f.params.push((MValueId(1), MType::I64));
    let b0 = f.entry;
    let body = f.add_block();
    let header = f.add_block();
    let exit = f.add_block();

    f.add_inst_at(b0, MInstId(100), MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    f.add_inst_at(b0, MInstId(101), MOp::Const { ty: MType::F64, imm: ConstImm::Float(0.0f64.to_bits()) }, MType::F64);
    f.add_inst_at(b0, MInstId(102), MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64);
    f.add_inst_at(b0, MInstId(103), MOp::Jump { target: header }, MType::Void);

    let mut ops_i = BTreeMap::new();
    ops_i.insert(EdgeId(0), (b0, MValueId(100)));
    ops_i.insert(EdgeId(1), (body, MValueId(111)));
    f.add_inst_at(header, MInstId(104), MOp::Phi { block: header, operands: ops_i }, MType::I64);

    let mut ops_sum = BTreeMap::new();
    ops_sum.insert(EdgeId(0), (b0, MValueId(101)));
    ops_sum.insert(EdgeId(1), (body, MValueId(110)));
    f.add_inst_at(header, MInstId(105), MOp::Phi { block: header, operands: ops_sum }, MType::F64);

    f.add_inst_at(header, MInstId(106), MOp::ICmp { op: CmpOp::Lt, ty: MType::I64, a: MValueId(104), b: MValueId(1) }, MType::I8);
    f.add_inst_at(header, MInstId(107), MOp::Br { cond: MValueId(106), then: body, els: exit }, MType::Void);

    f.add_inst_at(body, MInstId(108), MOp::Gep { ty: MType::F64, base: MValueId(0), index: MValueId(104) }, MType::Ptr);
    f.add_inst_at(body, MInstId(109), MOp::Load { ty: MType::F64, addr: MValueId(108), offset: 0 }, MType::F64);
    f.add_inst_at(body, MInstId(110), MOp::FAdd { ty: MType::F64, a: MValueId(105), b: MValueId(109) }, MType::F64);
    f.add_inst_at(body, MInstId(111), MOp::Add { ty: MType::I64, a: MValueId(104), b: MValueId(102) }, MType::I64);
    // Not the block's last instruction: `emit_safepoints` records an explicit
    // poll only when code follows it.
    f.add_inst_at(body, MInstId(112), MOp::Safepoint { id: 7 }, MType::Void);
    f.add_inst_at(body, MInstId(113), MOp::Jump { target: header }, MType::Void);

    f.add_inst_at(exit, MInstId(114), MOp::Safepoint { id: 8 }, MType::Void);
    f.add_inst_at(exit, MInstId(115), MOp::Ret { val: Some(MValueId(105)) }, MType::Void);
    f
}

/// **Code generation moves the IR, so the artifact's maps are logical PCs.**
///
/// This is the finding that decides the two producers' site identities, and it
/// is worth a test of its own: `LlvmEmitter::emit` is not idempotent on the
/// module. Writing the object inserts instructions (here a `Shl` ahead of the
/// loop body's first `GetElementPtr`), so an IR instruction index read before
/// the write is off by one against the object that was written.
///
/// The packager's maps therefore name sites by *logical* PC — MSSA block plus
/// in-block index, exactly what `LlvmBuilder::native_stack_maps` records — and
/// the C4 reconciliation step maps logical state to machine locations after
/// code generation, not before. A stack map section that claimed a native
/// offset derived pre-codegen would be a map for a point the code never
/// reaches, which is the failure the coverage check refuses.
#[test]
fn code_generation_moves_the_ir_so_the_artifact_uses_logical_pcs() {
    let mut mssa = safepoint_loop_mssa();
    mssa.emit_safepoints();

    let context = inkwell::context::Context::create();
    let mut builder = LlvmBuilder::new(&context, "jx_gc_aot_shift");
    let func = builder.build_function(&mssa).expect("IR build");

    let before = safepoint_call_offsets(&func);
    assert!(!before.is_empty(), "the loop body must emit a jx_safepoint");

    let triple = inkwell::targets::TargetMachine::get_default_triple()
        .as_str()
        .to_str()
        .unwrap()
        .to_string();
    let _object = LlvmEmitter::new(&triple)
        .expect("emitter")
        .emit(builder.module())
        .expect("emit")
        .code;

    let after = safepoint_call_offsets(&func);
    assert_eq!(
        after.len(),
        before.len(),
        "code generation must not add or remove poll calls"
    );
    assert_ne!(
        before, after,
        "code generation moves the poll calls, so an IR index is not a stable \
         image-side offset: before {before:?}, after {after:?}"
    );
}

/// **The native path writes the section into the object it emits.**
///
/// This is the end-to-end half of the contract: MSSA safepoints → records with
/// real instruction offsets read off the emitted IR → the `.jxgcstackmaps`
/// section of the object on disk. The section is then validated against the
/// poll sites the object itself declares — coverage is re-derived from the
/// MSSA and the emitted function, never from the records being checked.
///
/// The sites are read at the point the records describe, before the object is
/// written; see `code_generation_moves_the_ir_so_the_artifact_uses_logical_pcs`
/// for why that ordering is the honest one.
#[test]
fn the_native_path_writes_the_section_into_the_object() {
    let mut mssa = safepoint_loop_mssa();
    mssa.emit_safepoints();
    assert!(
        !mssa.safepoints.is_empty(),
        "the loop must produce safepoints to map"
    );

    let context = inkwell::context::Context::create();
    let mut builder = LlvmBuilder::new(&context, "jx_gc_aot_native");
    let func = builder.build_function(&mssa).expect("IR build");

    // Offsets and coverage come off the emitted IR, at the point the records
    // describe it.
    let offsets = safepoint_call_offsets(&func);
    assert!(!offsets.is_empty(), "the loop body must emit a jx_safepoint");
    assert!(
        offsets.windows(2).all(|w| w[0] < w[1]),
        "offsets must follow emitted order, got {offsets:?}"
    );
    let sites = GcPollSites::from_function(&mssa, &func);

    let records = build_stack_maps_in_function(&mssa, &func);
    assert_eq!(records.len(), offsets.len(), "one record per poll call");
    jx_ir::backend::llvm::gc::verify_stack_map_offsets(&records, &offsets)
        .expect("offsets must match the IR");
    jx_ir::backend::llvm::gc::verify_stack_map_coverage(&mssa, &records)
        .expect("every safepoint must be covered");

    let frame_size = FrameLayout::new(&mssa).frame_size();
    assert!(frame_size > 0, "a compiled function has a frame");

    let mut emitter = StackMapEmitter::new(builder.module());
    for r in &records {
        emitter.add_record(r.clone());
    }
    emitter
        .emit_gc_section(0, frame_size)
        .expect("the section must attach to the module");

    let triple = inkwell::targets::TargetMachine::get_default_triple()
        .as_str()
        .to_str()
        .unwrap()
        .to_string();
    let object = LlvmEmitter::new(&triple)
        .expect("emitter")
        .emit(builder.module())
        .expect("emit")
        .code;

    let secs = elf_sections(&object).expect("section table");
    let sec = secs
        .iter()
        .find(|s| s.name == GC_STACK_MAP_SECTION_NAME)
        .expect("the object must carry the GC stack map section");
    let bytes = &object[sec.offset..sec.offset + sec.size];
    let section = decode_gc_stack_map_section(bytes).expect("the section must decode");

    assert_eq!(
        section.offset_kind,
        jx_ir::backend::llvm::gc::GC_SITE_NATIVE,
        "the native path describes code offsets"
    );
    assert_eq!(section.records.len(), records.len());
    assert!(
        section.records.iter().all(|r| r.instruction_offset > 0),
        "every record carries a real instruction offset"
    );
    // The pointer parameter is a live GC reference at every site: this is the
    // root the collector must scan and update, and it is what the admitted
    // artifact shapes do not yet record.
    assert!(
        section.records.iter().all(|r| !r.live_gc_refs.is_empty()),
        "the receiver is a root the collector must scan at every site"
    );
    assert!(
        section
            .records
            .iter()
            .all(|r| !r.live_values.is_empty()),
        "a deopt resumer needs every live value, not just the roots"
    );

    // Fail-closed, against the sites this object declares.
    verify_gc_stack_map_section(&section, frame_size, &sites)
        .expect("the emitted section must validate");

    // A section that drops a site is refused even with the hash repaired.
    let mut holed = section.clone();
    holed.records.remove(0);
    holed.section_hash = gc_section_hash(&holed);
    assert!(
        verify_gc_stack_map_section(&holed, frame_size, &sites).is_err(),
        "a poll site with no record must be refused"
    );

    // A root the frame cannot hold is refused even with both hashes repaired.
    let mut outside = section.clone();
    outside.records[0].live_gc_refs[0].kind = LOC_KIND_STACK;
    outside.records[0].live_gc_refs[0].offset = frame_size as i32 + 64;
    for rec in &mut outside.records {
        rec.record_hash = gc_record_hash(rec);
    }
    outside.section_hash = gc_section_hash(&outside);
    let err = verify_gc_stack_map_section(&outside, frame_size, &sites)
        .expect_err("a root outside the frame must be refused");
    assert!(err.contains("outside the"), "got: {err}");

    println!(
        "native: records={} frame={} offsets={:?} section={}B",
        section.records.len(),
        frame_size,
        section.records.iter().map(|r| r.instruction_offset).collect::<Vec<_>>(),
        bytes.len()
    );
}

/// **The section is additive to the object: the code is unchanged and the
/// symbol table still describes the function.**
///
/// Nothing in the emitted code references the metadata global, so a linker
/// that keeps non-allocatable sections ships the maps and one that drops them
/// loses metadata only — never correctness.
#[test]
fn the_section_does_not_disturb_the_object_it_is_written_into() {
    let mut mssa = safepoint_loop_mssa();
    mssa.emit_safepoints();

    let context = inkwell::context::Context::create();
    let mut with = LlvmBuilder::new(&context, "jx_gc_aot_with");
    let f_with = with.build_function(&mssa).expect("IR build");
    let frame = FrameLayout::new(&mssa).frame_size();
    let records = build_stack_maps_in_function(&mssa, &f_with);
    let mut emitter = StackMapEmitter::new(with.module());
    for r in &records {
        emitter.add_record(r.clone());
    }
    emitter.emit_gc_section(0, frame).expect("section attaches");

    let mut without = LlvmBuilder::new(&context, "jx_gc_aot_without");
    without.build_function(&mssa).expect("IR build");

    let triple = inkwell::targets::TargetMachine::get_default_triple()
        .as_str()
        .to_str()
        .unwrap()
        .to_string();
    let obj_with = LlvmEmitter::new(&triple)
        .expect("emitter")
        .emit(with.module())
        .expect("emit")
        .code;
    let obj_without = LlvmEmitter::new(&triple)
        .expect("emitter")
        .emit(without.module())
        .expect("emit")
        .code;

    let secs_with = elf_sections(&obj_with).expect("sections");
    let secs_without = elf_sections(&obj_without).expect("sections");
    assert!(secs_with.iter().any(|s| s.name == GC_STACK_MAP_SECTION_NAME));
    assert!(!secs_without.iter().any(|s| s.name == GC_STACK_MAP_SECTION_NAME));

    // The text section is unchanged: the section is metadata, not code.
    let text_with = secs_with.iter().find(|s| s.name == ".text").expect(".text");
    let text_without = secs_without.iter().find(|s| s.name == ".text").expect(".text");
    assert_eq!(text_with.size, text_without.size, "the code is the same size");
    assert_eq!(
        &obj_with[text_with.offset..text_with.offset + text_with.size],
        &obj_without[text_without.offset..text_without.offset + text_without.size],
        "the code bytes are identical"
    );

    // And the object still defines the compiled function.
    let syms = jx_ir::backend::llvm::emit::elf_symbols(&obj_with, &secs_with).expect("symbols");
    assert!(
        syms.iter().any(|s| s.name == "jx_func_0"),
        "the object still defines the compiled function"
    );
}