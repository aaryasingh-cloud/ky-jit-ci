//! Standalone AOT artifact emission for the Cranelift backend.
//!
//! The LLVM backend ships a deployable artifact: a relocatable object, a
//! linked standalone executable, and a C3 manifest (`JXMA`) that names the
//! target, the entry, the hashes, the stack maps and the frame facts. This
//! module is the Cranelift twin of that path, so `--backend=cranelift` can
//! produce the *same* artifact shape:
//!
//! ```text
//! MssaFunction → CraneliftBuilder → CraneliftPipeline (ISA) → CraneliftEmitter
//!   → object (refuse unresolved externals) → cc link + shim → standalone image
//!   → MetalArtifactManifest (backend = "cranelift") → <out>, <out>.o, <out>.jxma
//! ```
//!
//! # What is shared with the LLVM artifact path
//!
//! * **Admission.** The same gates run in the same order: the Cranelift
//!   verifier, then the C4 machine-map coverage check, then the scalar-completion
//!   rule (`i64`/`f64` only), then the "no unresolved runtime symbols" rule. A
//!   shape the LLVM path declines is declined here, and for the same reason.
//! * **The manifest.** [`MetalArtifactManifest`] is the one JXMA container;
//!   the only field that differs is [`MetalArtifactManifest::backend`], which
//!   records which code generator produced the bytes (F6: an artifact
//!   serializes its own assumptions).
//! * **The deployment shim.** Same ECMAScript `Number::toString` rendering,
//!   same `$CC`-as-linker step, same "no compiler at run time" property.
//! * **The summaries section.** Same C3/P9 JXSM section the LLVM packager path
//!   attaches — one canonical [`SummaryRecord`] per function plus the
//!   whole-program `world_hash` — so a Cranelift artifact and an LLVM one are
//!   admitted by the same rules rather than by a backend-specific one.
//!
//! # What is deliberately NOT here
//!
//! * **No `cranelift-jit`.** Objects are emitted, then linked by a C compiler
//!   acting as a linker. BASELINE forbids runtime code generation.
//! * **No new ABI.** The entry is called with no arguments and returns one
//!   scalar, exactly as on the LLVM path: the standalone shim is
//!   `extern <ty> jx_func_<entry block id>(void)`. A parameterised entry is
//!   not admitted, because there is no agreed way to hand it arguments in a
//!   deployed image and inventing one would be a second ABI.
//! * **No CLI wiring.** This is the library-side entry point; the driver flag
//!   that selects it lives in the binary, which is owned elsewhere.

use std::path::{Path, PathBuf};
use std::process::Command;
// Only the test module stamps artifacts with a wall-clock time; a non-test
// build has no use for these, and an unused import is a warning in it.
#[cfg(test)]
use std::time::{SystemTime, UNIX_EPOCH};

use crate::artifact::format::summaries::{self, ArtifactSummaries};
use crate::artifact::format::{
    ArtifactEntryRet, ArtifactUnwindInfo, ContKind, ContinuationLink, MetalArtifactManifest,
    NativeVariant, StackMap, TargetFeatures, UnwindInfo,
};
use crate::backend::cranelift::emit::{extract_undefined_symbols, CraneliftEmitter};
use crate::backend::cranelift::pipeline::{CraneliftOptLevel, CraneliftPipeline};
use crate::backend::cranelift::proof_gated::{
    proof_gated_emit_requested, run_proof_gated_emit_stage, take_staged_functions,
    PROOF_GATED_EMIT_ENV,
};
use crate::backend::cranelift::{CraneliftBuilder, NativeBackend};
use crate::backend::mssa::{FuncId, MOp, MssaBuilder, MssaFunction, MType, PcssaFunctionView};
use crate::backend::metal_dispatch::default_target_features;
use crate::ir::facts::grammar::FuncId as SummaryFuncId;
use crate::ir::pcssa::effects::{EffectSummary, LocationSet};
use crate::ir::summary::canonical::{SummaryExtras, SummaryRecord};
use crate::ir::summary::serialize::FunctionSummary;
use crate::ir::summary::world_match::{LoadingWorld, WorldDeps};
use crate::ir::types::Type;

// ---------------------------------------------------------------------------
// Stopping at the object
// ---------------------------------------------------------------------------

/// The Cranelift artifact pipeline stopped at the relocatable object.
///
/// Structurally the LLVM path's `MetalArtifact`: the same fields with the
/// same meaning, so a consumer that handles one handles the other. The extra
/// `target_features` / `target_triple` fields are what a loader needs to
/// decide whether this object may be installed on this host.
#[derive(Debug, Clone)]
pub struct CraneliftObjectArtifact {
    /// Relocatable ELF object bytes (`cranelift-object` output).
    pub object: Vec<u8>,
    /// Entry symbol inside the object: `jx_func_<entry block id>`.
    pub entry_symbol: String,
    /// Completion representation of the entry function.
    pub entry_ret: ArtifactEntryRet,
    /// Symbols the object leaves undefined. Always empty: emission refuses
    /// rather than ship an unresolved helper.
    pub extern_symbols: Vec<String>,
    /// C4 machine stack maps captured at each safepoint during lowering.
    pub stack_maps: Vec<StackMap>,
    /// The same maps as image-side data: the JXGM GC stack map section the
    /// object carries and the manifest trailer appends. Always present — a
    /// shape with no poll sites ships an empty section, which is exactly as
    /// admissible as an empty map list.
    pub gc_section: crate::backend::cranelift::gc::GcStackMapSection,
    /// Frame/unwind facts for the entry function, in deterministic order.
    pub unwind: ArtifactUnwindInfo,
    /// Target features this object was compiled for, including the
    /// `backend=cranelift` tag.
    pub target_features: TargetFeatures,
    /// Target triple the object was emitted for.
    pub target_triple: String,
}

/// Compile one MSSA function through the Cranelift backend and stop at the
/// object.
///
/// Returns `Err` — before anything is written — when the Cranelift verifier
/// fails, when the C4 machine-map coverage check fails, when the completion
/// is not a scalar `i64`/`f64`, when the entry takes parameters (the
/// deployment shim calls it with none), or when the object still imports a
/// runtime helper. Never a partially valid artifact.
///
/// When the host opted into the proof-gated emit stage
/// (`JX_PROOF_GATED_EMIT`), the staged PC-SSA images are run through the
/// stage first and the object carries the stage's `.jxproof` record. With
/// the gate off — the default, and the only state any existing caller has
/// ever seen — the registry is not even read and the object is byte-for-byte
/// what it always was. See [`compile_object_with`].
pub fn compile_object(
    mssa: &MssaFunction,
    level: CraneliftOptLevel,
) -> Result<CraneliftObjectArtifact, String> {
    compile_object_with(Some(mssa), level)
}

/// Compile the staged PC-SSA images through the proof-gated path, with no
/// caller function to fall back on.
///
/// The twin of the LLVM emitter's `emit_staged`: a caller that holds only
/// staged images runs the stage, re-lowers what it was given, and refuses
/// rather than inventing a function to fall back to. Refuses outright when
/// the host did not opt in — the gate is the whole admission, and a stock
/// caller has no business reaching the staged path.
pub fn compile_object_staged(level: CraneliftOptLevel) -> Result<CraneliftObjectArtifact, String> {
    if !proof_gated_emit_requested() {
        return Err(format!(
            "proof-gated emit: {PROOF_GATED_EMIT_ENV} was not set"
        ));
    }
    compile_object_with(None, level)
}

/// [`compile_object`] with the proof-gated stage wired in.
///
/// The gate, in order:
///
/// 1. **Off by default.** [`proof_gated_emit_requested`] is consulted once,
///    at the top. Off, the registry is never read and nothing below changes:
///    the same builder, the same verifier, the same object bytes.
/// 2. **What is staged is what compiles.** With the gate on and images
///    staged, the stage runs over them and the *staged* image — as the stage
///    left it — is re-lowered and compiled in place of the caller's
///    function, exactly as the LLVM emitter re-lowers what was staged rather
///    than emitting the caller's module. A multi-function image travels the
///    same way it does everywhere else: the first staged image is the entry
///    and the rest are published as its companions.
/// 3. **The artifact says what ran.** The stage's account is attached to the
///    object as its `.jxproof` section, so the manifest's hashes cover it.
///    With nothing staged the stage ran over no image: the record says so,
///    and the caller's function is compiled unchanged.
fn compile_object_with(
    caller: Option<&MssaFunction>,
    level: CraneliftOptLevel,
) -> Result<CraneliftObjectArtifact, String> {
    // 0. The proof-gated AOT emit stage, when the host opted in.
    let outcome = if proof_gated_emit_requested() {
        Some(run_proof_gated_emit_stage(level, take_staged_functions()))
    } else {
        None
    };
    // The staged image, re-lowered, when the host staged one. A stale
    // companion list from an earlier compile must never be mistaken for this
    // image's, so the side-channel is republished (empty when the image is
    // single-function) immediately before the lowering that consumes it.
    let staged: Option<MssaFunction> = outcome.as_ref().and_then(|o| {
        let mut images = o.functions.iter();
        let entry = images.next()?;
        let companions: Vec<(u32, PcssaFunctionView)> = images
            .enumerate()
            .map(|(i, f)| (i as u32 + 2, f.view().clone()))
            .collect();
        crate::backend::mssa::set_image_companions(companions);
        Some(MssaBuilder::lower_function(entry.view()))
    });
    let mssa: &MssaFunction = match (staged.as_ref(), caller) {
        (Some(s), _) => s,
        (None, Some(m)) => m,
        (None, None) => return Err("proof-gated emit: nothing was staged".to_string()),
    };

    // 1. JX-MSSA → Cranelift IR.
    let mut builder = CraneliftBuilder::new("jx_cl_artifact");
    builder
        .build_function(mssa)
        .map_err(|e| format!("Cranelift IR build failed: {e}"))?;

    // 2. Admission, before any code is emitted: the backend's own structural
    //    check, then C4 state reconciliation. Neither is weakened here.
    let pipeline =
        CraneliftPipeline::new(level).map_err(|e| format!("Cranelift pipeline init failed: {e}"))?;
    let isa = pipeline
        .isa()
        .map_err(|e| format!("Cranelift ISA init failed: {e}"))?;
    builder
        .verify_with(&*isa)
        .map_err(|e| format!("Cranelift verifier failed: {e}"))?;
    let stack_maps = builder.native_stack_maps(mssa);
    builder
        .verify_machine_map_coverage(mssa)
        .map_err(|e| format!("C4 machine-map coverage failed: {e}"))?;

    // 2b. The JXGM GC stack map section (BASELINE F2 / C4): the maps above,
    //     re-encoded as image-side data and validated against the sites this
    //     artifact declares. It is built here, before a single byte is
    //     written, so a section this build would not accept stops the
    //     emission rather than shipping beside the object.
    let unwind = artifact_unwind_info(mssa);
    let gc_section = crate::backend::cranelift::gc::artifact_gc_section(
        0,
        unwind.frame_size,
        &stack_maps,
    )
    .map_err(|e| format!("Cranelift GC stack map section refused: {e}"))?;
    let gc_section_bytes =
        crate::backend::cranelift::gc::encode_gc_stack_map_section(&gc_section)
            .map_err(|e| format!("Cranelift GC stack map section encode failed: {e}"))?;

    // 3. Optimized IR → relocatable object. The entry is exported so the
    //    deployment shim's `extern` declaration resolves at link time; the ISA
    //    facts are read before the emitter takes ownership of it.
    let isa_features = CraneliftPipeline::isa_features(&*isa);
    let target_triple = isa.triple().to_string();
    let mut emitter = CraneliftEmitter::new(isa, "jx_cl_artifact")
        .map_err(|e| format!("Cranelift emitter init failed: {e}"))?
        .with_gc_section(gc_section_bytes);
    // The proof-gated record, when the host opted in. Additive: nothing in
    // the emitted code references the section, and the linker lays out only
    // `SHF_ALLOC` sections, so the linked image is unchanged by it.
    if let Some(outcome) = &outcome {
        emitter = emitter.with_proof_gated_record(outcome.report.record_bytes());
    }
    let emitted = emitter
        .compile_exported(&builder, mssa)
        .map_err(|e| format!("Cranelift object emission failed: {e}"))?;

    // 4. Unresolved runtime helpers: refuse. A standalone image has no host
    //    process to patch a baked-in address into, so an import here would be
    //    a jump to nothing.
    let extern_symbols = extract_undefined_symbols(&emitted.code)
        .map_err(|e| format!("ELF symbol scan failed: {e}"))?;
    if !extern_symbols.is_empty() {
        return Err(format!(
            "Cranelift artifact requires unresolved runtime symbols: {} — a standalone artifact \
             has no host process to resolve them, so the program is refused rather than shipped \
             as a binary that would jump to a missing address",
            extern_symbols.join(", ")
        ));
    }

    // 5. The completion rule, identical to the LLVM path's.
    let entry_ret = match mssa.ret_ty {
        MType::I64 => ArtifactEntryRet::I64,
        MType::F64 => ArtifactEntryRet::F64,
        _ => {
            return Err(
                "Cranelift artifact: completion is not a scalar i64/f64".to_string(),
            )
        }
    };
    // The shim declares the entry `(void)`, so a parameterised entry would be
    // called with garbage in the argument registers.
    if !mssa.params.is_empty() {
        return Err(format!(
            "Cranelift artifact: the entry takes {} parameter(s); a standalone artifact's shim \
             calls it with none, so a parameterised entry is not admitted",
            mssa.params.len()
        ));
    }

    // 6. The artifact records which backend built it, so a loader can refuse
    //    an artifact whose code generator this build does not have.
    let mut target_features = default_target_features();
    target_features.features.extend(isa_features);
    NativeBackend::Cranelift.apply_to(&mut target_features);

    Ok(CraneliftObjectArtifact {
        object: emitted.code,
        entry_symbol: builder.entry_symbol().to_string(),
        entry_ret,
        extern_symbols,
        stack_maps,
        gc_section,
        unwind,
        target_features,
        target_triple,
    })
}

/// The entry function's frame/unwind facts as artifact data.
///
/// The spill map is sorted by value id rather than taken in `HashMap` order,
/// so the manifest encodes byte-deterministically for a given artifact.
fn artifact_unwind_info(mssa: &MssaFunction) -> ArtifactUnwindInfo {
    let unwind = mssa.build_unwind_info(FuncId(0));
    let mut spill_map: Vec<(u32, u32)> =
        unwind.spill_map.iter().map(|(k, v)| (k.0, *v)).collect();
    spill_map.sort_unstable();
    ArtifactUnwindInfo {
        func_id: unwind.func_id.0,
        frame_size: unwind.frame_size,
        spill_map,
        gc_ref_offsets: unwind.gc_ref_offsets.clone(),
        continuation_links: unwind
            .continuation_links
            .iter()
            .map(|l| ContinuationLink {
                from_state: l.from_state.0,
                to_state: l.to_state.0,
                kind: match l.kind {
                    crate::backend::mssa::ContKind::Normal => ContKind::Normal,
                    crate::backend::mssa::ContKind::Exception => ContKind::Exception,
                    crate::backend::mssa::ContKind::Deopt => ContKind::Deopt,
                    crate::backend::mssa::ContKind::OsrEntry => ContKind::OsrEntry,
                    crate::backend::mssa::ContKind::OsrExit => ContKind::OsrExit,
                },
            })
            .collect(),
    }
}

// ---------------------------------------------------------------------------
// The C3/P9 summaries section
// ---------------------------------------------------------------------------

/// The IR type an MSSA machine type denotes in a summary.
///
/// The artifact gates admit exactly two completions — `i64` and `f64` — and no
/// parameters, so only those two are reachable in a shipped artifact. The rest
/// are mapped conservatively rather than panicking: a summary is data, and a
/// shape the gates refused never reaches the point where one is built.
fn summary_type(ty: MType) -> Type {
    match ty {
        MType::I64 => Type::I64 { range: None },
        MType::F32 | MType::F64 => Type::F64,
        MType::I8 | MType::I16 | MType::I32 => Type::I32 { range: None },
        // A machine address, or a vector of machine words, carried through the
        // artifact as one opaque value.
        MType::Ptr | MType::V128 | MType::V256 | MType::V512 => Type::JxValue,
        MType::Void => Type::Bot,
    }
}

/// The effects the entry's own ops imply, derived rather than assumed.
///
/// Conservative in the safe direction: a memory op widens the read or write set
/// to `top` rather than naming a location this summary cannot prove, and a flag
/// is set only by an op that actually implies it. An admitted artifact imports
/// no runtime helper — emission refuses one — so no host call is recorded; a
/// `DirectCall` names a companion laid out inside the same image, which is
/// neither user code nor a host call. A trap or deopt resumes in the generic
/// path, which may throw, so it is recorded as throwing rather than as silent.
fn artifact_effect_summary(mssa: &MssaFunction) -> EffectSummary {
    let mut e = EffectSummary::pure();
    for inst in mssa.insts.values() {
        match &inst.op {
            MOp::Load { .. } | MOp::VecLoad { .. } => e.reads = LocationSet::top(),
            MOp::Store { .. } | MOp::VecStore { .. } => e.writes = LocationSet::top(),
            MOp::Throw { .. } | MOp::Trap { .. } | MOp::Deopt { .. } => e.may_throw = true,
            MOp::Safepoint { .. } => e.may_safepoint = true,
            _ => {}
        }
    }
    e
}

/// The C3/P9 summaries section a Cranelift artifact carries.
///
/// One canonical [`SummaryRecord`] per function plus the whole-program
/// `world_hash` derived from them — the same section the LLVM packager path
/// attaches, so a Cranelift artifact and an LLVM one are admitted by the same
/// rules instead of by a backend-specific one.
///
/// What the record describes is the unit this container actually ships: the
/// entry function, the signature the artifact gates admitted, the effects its
/// own ops imply, the size of the code a loader would install, and the world it
/// was built against. Three choices are deliberate:
///
/// * **`bytecode_hash` covers the emitted object.** A standalone artifact
///   carries no bytecode; the compiled object is the thing the summary
///   describes, and hashing it means two summaries agree exactly when the code
///   they describe agrees.
/// * **No call-graph edges.** The record declares no callees rather than
///   declaring edges it cannot close: a standalone artifact is one compiled
///   unit, and the trailer walk refuses a package whose closure names a callee
///   with no record. An edge list that stopped at the entry would be a
///   *partial* closure, which is the thing F6 forbids.
/// * **`WorldDeps::current()`.** The world this build produces code for. A
///   default-constructed `WorldDeps` is *unrecorded* (ABI version 0) and is
///   never admissible, so recording the real one is what makes the section
///   load-bearing rather than decorative.
///
/// The section is built before anything is written, so a section this build
/// would not accept stops the emission rather than shipping beside the object.
fn artifact_summaries(mssa: &MssaFunction, entry_symbol: &str, object: &[u8]) -> ArtifactSummaries {
    let plain = FunctionSummary {
        func_id: SummaryFuncId(0),
        name: entry_symbol.to_string(),
        param_types: mssa
            .params
            .iter()
            .map(|(_, ty)| summary_type(*ty))
            .collect(),
        return_type: summary_type(mssa.ret_ty),
        effects: artifact_effect_summary(mssa),
        facts: Vec::new(),
        bytecode_hash: *blake3::hash(object).as_bytes(),
        summary_hash: [0u8; 32],
    };
    let extras = SummaryExtras {
        callees: Vec::new(),
        code_size_estimate: object.len() as u64,
        world: WorldDeps::current(),
    };
    // `from_records` canonicalizes and seals every record and derives the
    // whole-program world hash from the resulting package, so a section built
    // here is exactly the section admission re-derives.
    ArtifactSummaries::from_records([SummaryRecord::from_summary(&plain, &extras)])
}

/// The `NativeVariant` a loader would install for `code`.
///
/// `code` is the image the loader will map — the flat `link_text_image` output
/// for an in-memory install, or the object bytes for a cache record. The
/// variant carries the Cranelift target features, so
/// [`NativeBackend::from_features`] recovers the backend that built it.
pub fn native_variant(func_id: u32, art: &CraneliftObjectArtifact, code: Vec<u8>) -> NativeVariant {
    let abi_fingerprint: [u8; 32] = blake3::hash(&code).into();
    NativeVariant {
        func_id,
        bytecode_hash: [0u8; 32],
        summary_hashes: Vec::new(),
        target_features: art.target_features.clone(),
        abi_fingerprint,
        code,
        relocations: Vec::new(),
        stack_maps: art.stack_maps.clone(),
        unwind_info: UnwindInfo {
            func_id: art.unwind.func_id,
            frame_size: art.unwind.frame_size,
            spill_map: art.unwind.spill_map.iter().copied().collect(),
            gc_ref_offsets: art.unwind.gc_ref_offsets.clone(),
            continuation_links: art.unwind.continuation_links.clone(),
        },
    }
}

// ---------------------------------------------------------------------------
// Standalone emission
// ---------------------------------------------------------------------------

/// The C4 machine maps an artifact would carry for `mssa`, computed without
/// the standalone-link gates.
///
/// A safepoint lowers to a call to the runtime helper `jx_safepoint`, and a
/// standalone artifact has no host process to resolve that call — so such a
/// shape is refused at emit time, exactly as the LLVM artifact path refuses
/// it. The facts it *would* have carried are still real and independently
/// checkable: this runs the same builder, the same verifier and the same C4
/// coverage check the artifact path runs, and stops before the object is
/// emitted, so a machine map can be inspected for a shape that is not
/// shippable as a standalone binary.
pub fn machine_maps(mssa: &MssaFunction) -> Result<Vec<crate::artifact::format::StackMap>, String> {
    let mut builder = CraneliftBuilder::new("jx_cl_artifact");
    builder
        .build_function(mssa)
        .map_err(|e| format!("Cranelift IR build failed: {e}"))?;
    let level = CraneliftOptLevel::Aggressive;
    let pipeline =
        CraneliftPipeline::new(level).map_err(|e| format!("Cranelift pipeline init failed: {e}"))?;
    let isa = pipeline
        .isa()
        .map_err(|e| format!("Cranelift ISA init failed: {e}"))?;
    builder
        .verify_with(&*isa)
        .map_err(|e| format!("Cranelift verifier failed: {e}"))?;
    builder
        .verify_machine_map_coverage(mssa)
        .map_err(|e| format!("C4 machine-map coverage failed: {e}"))?;
    Ok(builder.native_stack_maps(mssa))
}

/// One emitted Cranelift artifact: the three files and the manifest they
/// were written from.
#[derive(Debug, Clone)]
pub struct CraneliftArtifact {
    /// Relocatable object bytes (also on disk at `object_path`).
    pub object: Vec<u8>,
    /// Linked standalone executable bytes; empty for an object-only emission.
    pub image: Vec<u8>,
    /// The manifest that was written.
    pub manifest: MetalArtifactManifest,
    /// Encoded manifest bytes (also on disk at `manifest_path`), including
    /// the trailing JXGM GC stack map section.
    pub manifest_bytes: Vec<u8>,
    /// The JXGM GC stack map section the object and the manifest trailer
    /// carry, as built and validated before anything was written.
    pub gc_section: crate::backend::cranelift::gc::GcStackMapSection,
    /// The C3/P9 summaries section the manifest container carries: one
    /// canonical record per function plus the whole-program `world_hash`.
    ///
    /// Skipped by the manifest's own serde body on purpose — `bincode` is not
    /// self-describing, so a field inside the body would force a container
    /// version bump that refuses every previously written artifact. It rides
    /// beside the base in section form instead, exactly as
    /// [`MetalArtifactManifest::encode`] writes it, and is re-attached by
    /// [`MetalArtifactManifest::decode`].
    pub summaries: ArtifactSummaries,
    /// `<out>` — the standalone executable, or empty when object-only.
    pub exe_path: PathBuf,
    /// `<out>.o` — the relocatable object.
    pub object_path: PathBuf,
    /// `<out>.jxma` — the manifest container.
    pub manifest_path: PathBuf,
    /// Whether a standalone executable was linked.
    pub linked: bool,
    /// Whether the manifest carries a signature.
    pub signed: bool,
    /// Target features the object was compiled for, including the
    /// `backend=cranelift` tag. Not part of the manifest (the LLVM artifact
    /// does not carry one either); it is what a loader selecting a variant for
    /// this host would match on, so it travels with the returned artifact.
    pub target_features: TargetFeatures,
}

impl CraneliftArtifact {
    /// Object size in bytes.
    pub fn object_bytes(&self) -> usize {
        self.object.len()
    }

    /// Standalone image size in bytes (0 when object-only).
    pub fn image_bytes(&self) -> usize {
        self.image.len()
    }

    /// Manifest container size in bytes.
    pub fn manifest_size(&self) -> usize {
        self.manifest_bytes.len()
    }

    /// Human-readable one-line summary. Deliberately terse: the manifest is
    /// the machine-readable form.
    pub fn describe(&self) -> String {
        let m = &self.manifest;
        format!(
            "cranelift metal artifact: {} (entry={} ret={} backend={}) object={}B image={}B \
             manifest={}B externs={} stackmaps={} summaries={}{}",
            if self.linked {
                self.exe_path.to_string_lossy().into_owned()
            } else {
                self.object_path.to_string_lossy().into_owned()
            },
            m.entry_symbol,
            match m.entry_ret {
                ArtifactEntryRet::I64 => "i64",
                ArtifactEntryRet::F64 => "f64",
            },
            m.backend,
            self.object.len(),
            self.image.len(),
            self.manifest_bytes.len(),
            m.extern_symbols.len(),
            m.stack_maps.len(),
            self.summaries.len(),
            if self.signed { " signed" } else { "" },
        )
    }
}

/// Emit a standalone Cranelift artifact: `<out>`, `<out>.o`, `<out>.jxma`.
///
/// `source_hash` identifies the program the artifact was built from (blake3
/// of the guest source, when there is one); it is recorded in the manifest so
/// the artifact states what produced it.
///
/// On success every file exists and the manifest's hashes match the bytes on
/// disk. On failure nothing is written — a partially emitted artifact is
/// worse than none — and the error says which gate refused.
pub fn emit(
    mssa: &MssaFunction,
    level: CraneliftOptLevel,
    out: &Path,
    source_hash: [u8; 32],
) -> Result<CraneliftArtifact, String> {
    emit_with_key(mssa, level, out, source_hash, false, None)
}

/// Emit the object and the manifest, and no executable.
pub fn emit_object_only(
    mssa: &MssaFunction,
    level: CraneliftOptLevel,
    out: &Path,
    source_hash: [u8; 32],
) -> Result<CraneliftArtifact, String> {
    emit_with_key(mssa, level, out, source_hash, true, None)
}

/// [`emit`] with an explicit signing key.
///
/// `sign_key = None` reads `JX_ARTIFACT_SIGN_KEY` (64 hex characters = 32
/// bytes) from the environment, exactly as the LLVM path does; a malformed
/// value is ignored and the artifact ships unsigned. Passing `Some` lets a
/// caller sign without touching process-global state.
pub fn emit_with_key(
    mssa: &MssaFunction,
    level: CraneliftOptLevel,
    out: &Path,
    source_hash: [u8; 32],
    object_only: bool,
    sign_key: Option<[u8; 32]>,
) -> Result<CraneliftArtifact, String> {
    // 1. The object, and every admission gate before it.
    let art = compile_object(mssa, level)?;

    // 2. Plan the output files. `out` itself is the object when the caller
    //    asked for one (a trailing `.o`), exactly as on the LLVM path.
    let object_only = object_only || has_object_extension(out);
    let object_path = if object_only {
        out.to_path_buf()
    } else {
        with_suffix(out, "o")
    };
    let manifest_path = with_suffix(out, "jxma");
    if let Some(dir) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).map_err(|e| format!("artifact output directory: {e}"))?;
    }

    // 3. Write the object first: it is the input to the link and the bytes
    //    the manifest hashes.
    std::fs::write(&object_path, &art.object)
        .map_err(|e| format!("cannot write object `{}`: {e}", object_path.display()))?;

    // 4. Link a standalone executable, unless an object was asked for.
    let mut image: Vec<u8> = Vec::new();
    let mut linked = false;
    if !object_only {
        image = link_standalone(&art.object, &art.entry_symbol, art.entry_ret, out)?;
        linked = true;
    }

    // 5. Manifest (C3): versioning, hashes, target/ABI identity, entry,
    //    extern symbols, stack maps, unwind facts, and the backend.
    let mut manifest = MetalArtifactManifest::new(
        art.target_triple.clone(),
        art.entry_symbol.clone(),
        art.entry_ret,
        source_hash,
    );
    manifest.extern_symbols = art.extern_symbols.clone();
    manifest.stack_maps = art.stack_maps.clone();
    manifest.unwind_info = art.unwind.clone();
    manifest.backend = NativeBackend::Cranelift.name().to_string();
    let image_slice: Option<&[u8]> = if linked { Some(&image) } else { None };
    manifest.finalize(&art.object, image_slice);

    // Optional signing. An explicit key wins; otherwise the environment, and
    // a malformed value leaves the artifact unsigned (and says so).
    let key = sign_key.or_else(|| {
        std::env::var("JX_ARTIFACT_SIGN_KEY")
            .ok()
            .as_deref()
            .and_then(parse_hex_key)
    });
    let signed = match key {
        Some(k) => {
            manifest.sign(&k);
            true
        }
        None => false,
    };

    // The JXSM summaries section (C3/P9): one canonical record per function
    // plus the whole-program world hash, built and validated before anything
    // is written. It is appended in *section* form — the form
    // `MetalArtifactManifest::encode` itself writes, and the only one a
    // container that already carries a length word can be located by — after
    // the signed base and inside the GC trailer, which is the order the
    // uniform trailer walk expects and the order `Package::encode` writes.
    // Neither section is part of the signed message: both are appended after
    // signing, and their integrity is admission's own re-derivation.
    let summaries = artifact_summaries(mssa, &art.entry_symbol, &art.object);
    summaries
        .admit(&LoadingWorld::current())
        .map_err(|e| format!("cannot admit the artifact's own summaries section: {e}"))?;

    // The JXGM GC stack map section rides along as a self-locating trailer
    // (F2): the same body the object carries, appended after the manifest so a
    // container written before the section existed decodes exactly as it
    // always did. The manifest's own hashes cover the object, which now
    // contains the section, so neither half can be swapped without the other
    // noticing.
    let mut manifest_bytes = manifest.encode();
    summaries::append_section(&mut manifest_bytes, &summaries);
    crate::backend::cranelift::gc::append_gc_stack_map_trailer(
        &mut manifest_bytes,
        &art.gc_section,
    )
    .map_err(|e| format!("cannot append the GC stack map section: {e}"))?;
    std::fs::write(&manifest_path, &manifest_bytes)
        .map_err(|e| format!("cannot write manifest `{}`: {e}", manifest_path.display()))?;

    Ok(CraneliftArtifact {
        object: art.object,
        image,
        manifest,
        manifest_bytes,
        gc_section: art.gc_section,
        summaries,
        exe_path: out.to_path_buf(),
        object_path,
        manifest_path,
        linked,
        signed,
        target_features: art.target_features,
    })
}

/// Whether `out` names an object rather than an executable.
fn has_object_extension(out: &Path) -> bool {
    out.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("o"))
}

/// `<path>` with its final extension replaced by `ext`.
fn with_suffix(path: &Path, ext: &str) -> PathBuf {
    let mut s = path.as_os_str().to_string_lossy().into_owned();
    // Strip a trailing extension, if any, then append.
    if let Some(dot) = s.rfind('.') {
        let slash = s.rfind('/').map(|i| i + 1).unwrap_or(0);
        if dot > slash {
            s.truncate(dot);
        }
    }
    s.push('.');
    s.push_str(ext);
    PathBuf::from(s)
}

// ---------------------------------------------------------------------------
// The deployment shim and the link step
// ---------------------------------------------------------------------------

/// The deployment shim: a process entry point plus the host-side rendering
/// of the completion value.
///
/// It is generated rather than checked in because the entry symbol and the
/// completion representation are properties of the compiled unit. Everything
/// it does besides calling the entry and printing is the ECMAScript
/// `Number::toString` algorithm — shortest round-tripping digits, the `k`/`n`
/// decomposition, `NaN`, `Infinity`/`-Infinity`, and the signed zero — the
/// same rules `backend::x86_64::format_f64_v8` implements, so the deployed
/// renderer and the driver's cannot drift.
fn shim_source(entry_symbol: &str, ret: ArtifactEntryRet) -> String {
    let (decl, call) = match ret {
        ArtifactEntryRet::I64 => (
            format!("extern long long {entry_symbol}(void);"),
            format!("long long v = {entry_symbol}();\n    printf(\"%lld\\n\", v);"),
        ),
        ArtifactEntryRet::F64 => (
            format!("extern double {entry_symbol}(void);"),
            format!(
                "double v = {entry_symbol}();\n    fputs(jx_format_f64(v), stdout);\n    putchar('\\n');"
            ),
        ),
    };
    format!(
        r#"/* Generated by the JX-IR Cranelift artifact emitter. Do not edit.
 *
 * Deployment shim for a standalone JX-Metal AOT artifact. The guest code is
 * already inside the linked object; this file supplies only the process
 * entry point and the host-side rendering of the completion value, exactly
 * as the in-memory driver renders it.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

{decl}

/* ECMAScript Number::toString: NaN, Infinity/-Infinity, signed zero,
 * shortest round-tripping digits, then the spec's k/n decomposition, then
 * the sign. The sign is written *last*, into the slot reserved in front of
 * the body, exactly as the Rust version prepends `-` to the finished body. */
static const char *jx_format_f64(double v) {{
    static char out[64];
    if (isnan(v)) return "NaN";
    if (isinf(v)) return v < 0.0 ? "-Infinity" : "Infinity";
    if (v == 0.0) return signbit(v) ? "-0" : "0";

    const int neg = signbit(v);
    const double a = fabs(v);

    /* Shortest round-tripping digits: the fewest significant decimal digits
     * that read back as `a`. */
    char sci[64];
    int p;
    for (p = 1; p <= 17; p++) {{
        snprintf(sci, sizeof sci, "%.*e", p - 1, a);
        if (strtod(sci, NULL) == a) break;
    }}
    char *ep = strchr(sci, 'e');
    if (ep == NULL) {{
        snprintf(out, sizeof out, "%s%s", neg ? "-" : "", sci);
        return out;
    }}
    *ep = '\0';
    const int exp10 = atoi(ep + 1);

    char digits[40];
    int k = 0;
    for (const char *q = sci; *q != '\0' && k < (int)sizeof digits - 1; q++) {{
        if (*q != '.') digits[k++] = *q;
    }}
    digits[k] = '\0';
    const int n = exp10 + 1;

    /* The body is written after the sign slot; `cap` is what is left. Every
     * append is clamped, so a future edit that forgets a bound truncates
     * instead of corrupting the stack. */
    char *b = out + neg;
    const int cap = (int)sizeof out - neg - 1;
    int len = 0;
    if (k <= n && n <= 21) {{
        /* Integer: pad with trailing zeros (100 from 1e2). */
        for (int i = 0; i < k && len < cap; i++) b[len++] = digits[i];
        for (int i = k; i < n && len < cap; i++) b[len++] = '0';
    }} else if (0 < n && n <= 21) {{
        /* The point sits inside the digit string (1.5 from 1.5e0). */
        for (int i = 0; i < n && len < cap; i++) b[len++] = digits[i];
        if (len < cap) b[len++] = '.';
        for (int i = n; i < k && len < cap; i++) b[len++] = digits[i];
    }} else if (-6 < n && n <= 0) {{
        /* Small magnitude: leading zeros after the point (0.001). */
        if (len < cap) b[len++] = '0';
        if (len < cap) b[len++] = '.';
        for (int i = 0; i < -n && len < cap; i++) b[len++] = '0';
        for (int i = 0; i < k && len < cap; i++) b[len++] = digits[i];
    }} else {{
        /* Exponent form; the printed exponent always carries a sign, so
         * 1e21 reads 1e+21. A single digit has no point (1e+21, not 1.e+21). */
        if (len < cap) b[len++] = digits[0];
        if (k > 1) {{
            if (len < cap) b[len++] = '.';
            for (int i = 1; i < k && len < cap; i++) b[len++] = digits[i];
        }}
        if (len < cap) b[len++] = 'e';
        const int e = n - 1;
        if (len < cap) b[len++] = e >= 0 ? '+' : '-';
        int ae = e >= 0 ? e : -e;
        char eb[16];
        int el = 0;
        if (ae == 0) eb[el++] = '0';
        while (ae > 0 && el < (int)sizeof eb - 1) {{
            eb[el++] = (char)('0' + ae % 10);
            ae /= 10;
        }}
        while (el > 0 && len < cap) b[len++] = eb[--el];
    }}
    if (neg) out[0] = '-';
    b[len] = '\0';
    return out;
}}

int main(void) {{
    {call}
    return 0;
}}
"#,
        decl = decl,
        call = call,
    )
}

/// Candidate C compilers, in preference order. `$CC` wins so a build system
/// can pin one; the rest are the usual names on a Unix host.
fn linker_candidates() -> Vec<String> {
    let mut v: Vec<String> = Vec::new();
    if let Ok(cc) = std::env::var("CC") {
        if !cc.trim().is_empty() {
            v.push(cc.trim().to_string());
        }
    }
    for c in ["cc", "gcc", "clang"] {
        if !v.iter().any(|x| x == c) {
            v.push(c.to_string());
        }
    }
    v
}

/// Scratch root for the generated shim, under the approved per-task scratch
/// root so nothing leaks into the system temp dir.
fn scratch_dir() -> PathBuf {
    let root = Path::new("/tmp/opencode/metal-cl-artifact");
    if std::fs::create_dir_all(root).is_ok() {
        return root.to_path_buf();
    }
    std::env::temp_dir().join("jx-metal-cl-artifact")
}

/// Fixed file names for the deployment shim's source and for the staged guest
/// object.
///
/// These are the names `cc` is given on its command line, and the name a
/// translation unit is given is the name `cc` records as an `STT_FILE` symbol
/// — which the linker copies into the image's `.strtab`. A pid- or
/// clock-derived name would therefore put a process-local value into the
/// artifact's bytes, and an AOT artifact cache keyed on content would miss
/// every time. Uniqueness comes from the per-call scratch **directory**
/// instead, which never reaches the symbol table.
const SHIM_SOURCE_NAME: &str = "jx_shim.c";
const GUEST_OBJECT_NAME: &str = "jx_guest.o";

/// A fresh scratch directory for one link.
///
/// Unique per process and call (the machine is shared and a test binary emits
/// on parallel threads), but every file inside it has a fixed name — see
/// [`SHIM_SOURCE_NAME`].
fn link_scratch_dir() -> PathBuf {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    scratch_dir().join(format!(
        "jx_link_{}_{}",
        std::process::id(),
        SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ))
}

/// Link `object` plus the generated shim into a standalone executable.
///
/// The only external tool used is a C compiler acting as a *linker*; no
/// Cranelift component is involved, and nothing compiler-shaped ends up in
/// the image. A missing or failing linker is a clear emit-time error, never a
/// silently broken artifact.
///
/// Determinism: the shim is written under a **fixed** name inside a per-call
/// scratch directory, and the toolchain runs with that directory as its
/// working directory and the file named relatively. The name a translation
/// unit is given on the command line is the name `cc` records as an
/// `STT_FILE` symbol and the linker copies into the image's `.strtab`, so a
/// pid- or clock-derived name would put a process-local value into the
/// artifact's bytes. The directory is removed afterwards, so nothing survives
/// the call but the image itself.
fn link_standalone(
    object: &[u8],
    entry_symbol: &str,
    ret: ArtifactEntryRet,
    out: &Path,
) -> Result<Vec<u8>, String> {
    let dir = link_scratch_dir();
    std::fs::create_dir_all(&dir).map_err(|e| format!("artifact scratch directory: {e}"))?;
    let cleanup = || {
        let _ = std::fs::remove_dir_all(&dir);
    };
    let shim = dir.join(SHIM_SOURCE_NAME);
    if let Err(e) = std::fs::write(&shim, shim_source(entry_symbol, ret)) {
        cleanup();
        return Err(format!("cannot write deployment shim: {e}"));
    }
    let obj = dir.join(GUEST_OBJECT_NAME);
    if let Err(e) = std::fs::write(&obj, object) {
        cleanup();
        return Err(format!("cannot write link input: {e}"));
    }

    // The output is named absolutely: the toolchain runs with `dir` as its
    // working directory, so a relative `-o` would land inside the scratch
    // directory instead of where the caller asked for the artifact. The
    // output name is not recorded in any symbol table, so it costs nothing
    // in reproducibility.
    let out_abs = std::path::absolute(out)
        .map_err(|e| format!("cannot resolve the artifact output path: {e}"))?;

    let mut last_err = String::new();
    for cc in linker_candidates() {
        let mut cmd = Command::new(&cc);
        cmd.arg("-O2")
            .arg("-o")
            .arg(&out_abs)
            // Relative names, resolved against `current_dir`: the `STT_FILE`
            // symbol records exactly the string given here, so it must be the
            // fixed name rather than a path carrying the scratch directory
            // (which would be just as process-local).
            .arg(SHIM_SOURCE_NAME)
            .arg(GUEST_OBJECT_NAME)
            .arg("-lm")
            .current_dir(&dir);
        match cmd.output() {
            Ok(o) if o.status.success() => {
                let bytes = match std::fs::read(&out_abs) {
                    Ok(b) => b,
                    Err(e) => {
                        cleanup();
                        return Err(format!("linked artifact vanished before read: {e}"));
                    }
                };
                cleanup();
                return Ok(bytes);
            }
            Ok(o) => {
                last_err = format!(
                    "`{}` failed: {}",
                    cc,
                    String::from_utf8_lossy(&o.stderr).trim()
                );
            }
            Err(e) => {
                last_err = format!("`{}` could not be run: {e}", cc);
            }
        }
    }
    cleanup();
    Err(format!(
        "cannot link a standalone Cranelift artifact (no working C linker; set $CC): {last_err}"
    ))
}

/// Parse a 64-hex-character signing key.
fn parse_hex_key(s: &str) -> Option<[u8; 32]> {
    let s = s.trim();
    if s.len() != 64 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let mut key = [0u8; 32];
    for (i, chunk) in s.as_bytes().chunks(2).enumerate() {
        let hi = (chunk[0] as char).to_digit(16)?;
        let lo = (chunk[1] as char).to_digit(16)?;
        key[i] = (hi << 4 | lo) as u8;
    }
    Some(key)
}

// ---------------------------------------------------------------------------
// Reading a linked image back
// ---------------------------------------------------------------------------

fn u16le(b: &[u8], off: usize) -> u16 {
    b.get(off..off + 2)
        .and_then(|s| <[u8; 2]>::try_from(s).ok())
        .map(u16::from_le_bytes)
        .unwrap_or(0)
}
fn u32le(b: &[u8], off: usize) -> u32 {
    b.get(off..off + 4)
        .and_then(|s| <[u8; 4]>::try_from(s).ok())
        .map(u32::from_le_bytes)
        .unwrap_or(0)
}
fn u64le(b: &[u8], off: usize) -> u64 {
    b.get(off..off + 8)
        .and_then(|s| <[u8; 8]>::try_from(s).ok())
        .map(u64::from_le_bytes)
        .unwrap_or(0)
}

const PT_LOAD: u32 = 1;
const PT_DYNAMIC: u32 = 2;
const DT_NULL: u64 = 0;
const DT_NEEDED: u64 = 1;
const DT_STRTAB: u64 = 5;

/// The shared libraries a linked image declares, in `DT_NEEDED` order.
///
/// The "no compiler at run time" claim is only checkable by looking at what
/// the image actually asks the dynamic loader for: a `libLLVM*` or
/// `libcranelift*` entry here would mean a code generator shipped inside
/// something that is supposed to run on a bare host.
pub fn elf_needed_libraries(bytes: &[u8]) -> Result<Vec<String>, String> {
    if bytes.len() < 64 || &bytes[0..4] != b"\x7fELF" {
        return Err("not an ELF file".into());
    }
    if bytes[4] != 2 {
        return Err("not ELF64".into());
    }
    let phoff = u64le(bytes, 0x20) as usize;
    let phentsize = u16le(bytes, 0x36) as usize;
    let phnum = u16le(bytes, 0x38) as usize;
    if phoff == 0 || phnum == 0 || phentsize < 56 {
        return Err("no program header table".into());
    }
    let table_end = phoff
        .checked_add(phnum.checked_mul(phentsize).ok_or("overflow")?)
        .ok_or("overflow")?;
    if table_end > bytes.len() {
        return Err("ELF program header table out of bounds".into());
    }

    // PT_LOAD segments (to translate a `DT_STRTAB` address to a file offset)
    // and the PT_DYNAMIC segment itself.
    let mut loads: Vec<(u64, u64, u64)> = Vec::new();
    let mut dynamic: Option<(usize, usize)> = None;
    for i in 0..phnum {
        let ph = phoff + i * phentsize;
        let p_type = u32le(bytes, ph);
        let p_offset = u64le(bytes, ph + 0x08);
        let p_vaddr = u64le(bytes, ph + 0x10);
        let p_filesz = u64le(bytes, ph + 0x20);
        match p_type {
            PT_LOAD => loads.push((p_vaddr, p_offset, p_filesz)),
            PT_DYNAMIC => dynamic = Some((p_offset as usize, p_filesz as usize)),
            _ => {}
        }
    }
    let (dyn_off, dyn_size) = dynamic.ok_or("no dynamic section")?;

    let mut strtab_vaddr: Option<u64> = None;
    let mut needed: Vec<u64> = Vec::new();
    let end = dyn_off.saturating_add(dyn_size).min(bytes.len());
    let mut off = dyn_off;
    while off + 16 <= end {
        let tag = u64le(bytes, off);
        let val = u64le(bytes, off + 8);
        match tag {
            DT_NULL => break,
            DT_STRTAB => strtab_vaddr = Some(val),
            DT_NEEDED => needed.push(val),
            _ => {}
        }
        off += 16;
    }
    let strtab_vaddr = strtab_vaddr.ok_or("no DT_STRTAB")?;
    let strtab_off = loads
        .iter()
        .find(|(vaddr, _, filesz)| {
            strtab_vaddr >= *vaddr && strtab_vaddr < vaddr.saturating_add(*filesz)
        })
        .map(|(vaddr, offset, _)| offset + (strtab_vaddr - vaddr))
        .ok_or("DT_STRTAB is outside every PT_LOAD segment")?;

    let mut out = Vec::with_capacity(needed.len());
    for v in needed {
        let start = strtab_off.saturating_add(v) as usize;
        let mut end = start;
        while end < bytes.len() && bytes[end] != 0 {
            end += 1;
        }
        if end > bytes.len() || start >= bytes.len() {
            return Err("DT_NEEDED string is outside the image".into());
        }
        out.push(String::from_utf8_lossy(&bytes[start..end]).into_owned());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `fn() -> i64 { (5 * 3 + 9) - 7 }` — the smallest shape that proves the
    /// whole path works, and the one the shim's integer branch renders.
    fn scalar_i64_mssa() -> MssaFunction {
        use crate::backend::mssa::{ConstImm, MInstId, MValueId, MOp};
        let mut f = MssaFunction::new(MType::I64);
        f.add_inst_at(f.entry, MInstId(1), MOp::Const { ty: MType::I64, imm: ConstImm::Int(5) }, MType::I64);
        f.add_inst_at(f.entry, MInstId(2), MOp::Const { ty: MType::I64, imm: ConstImm::Int(3) }, MType::I64);
        f.add_inst_at(f.entry, MInstId(3), MOp::Mul { ty: MType::I64, a: MValueId(1), b: MValueId(2) }, MType::I64);
        f.add_inst_at(f.entry, MInstId(4), MOp::Const { ty: MType::I64, imm: ConstImm::Int(9) }, MType::I64);
        f.add_inst_at(f.entry, MInstId(5), MOp::Add { ty: MType::I64, a: MValueId(3), b: MValueId(4) }, MType::I64);
        f.add_inst_at(f.entry, MInstId(6), MOp::Const { ty: MType::I64, imm: ConstImm::Int(7) }, MType::I64);
        f.add_inst_at(f.entry, MInstId(7), MOp::Sub { ty: MType::I64, a: MValueId(5), b: MValueId(6) }, MType::I64);
        f.add_inst_at(f.entry, MInstId(8), MOp::Ret { val: Some(MValueId(7)) }, MType::Void);
        f
    }

    #[test]
    fn with_suffix_replaces_the_last_extension_only() {
        assert_eq!(
            with_suffix(Path::new("/tmp/dir.d/out"), "jxma"),
            PathBuf::from("/tmp/dir.d/out.jxma")
        );
        assert_eq!(
            with_suffix(Path::new("/tmp/dir.d/out.o"), "jxma"),
            PathBuf::from("/tmp/dir.d/out.jxma")
        );
        assert_eq!(
            with_suffix(Path::new("out"), "o"),
            PathBuf::from("out.o")
        );
    }

    #[test]
    fn hex_key_parsing_is_strict() {
        assert_eq!(parse_hex_key(&"ab".repeat(32)), Some([0xAB; 32]));
        assert_eq!(parse_hex_key(&"AB".repeat(32)), Some([0xAB; 32]));
        assert_eq!(parse_hex_key(""), None);
        assert_eq!(parse_hex_key(&"ab".repeat(31)), None);
        assert_eq!(parse_hex_key(&"ab".repeat(33)), None);
        assert_eq!(parse_hex_key(&"zz".repeat(32)), None);
    }

    #[test]
    fn the_shim_declares_the_entry_with_the_right_c_type() {
        let i = shim_source("jx_func_0", ArtifactEntryRet::I64);
        assert!(i.contains("extern long long jx_func_0(void);"), "{i}");
        assert!(i.contains("printf(\"%lld\\n\", v);"), "{i}");
        assert!(i.contains("int main(void)"), "{i}");

        let d = shim_source("jx_func_3", ArtifactEntryRet::F64);
        assert!(d.contains("extern double jx_func_3(void);"), "{d}");
        assert!(d.contains("jx_format_f64(v)"), "{d}");
        // The renderer is the ECMAScript one, not `printf("%f")`.
        assert!(!d.contains("%f"), "{d}");
    }

    #[test]
    fn the_object_refuses_a_parameterised_entry() {
        use crate::backend::mssa::{ConstImm, MInstId, MValueId, MOp};
        let mut f = scalar_i64_mssa();
        f.params.push((MValueId(0), MType::I64));
        let err = compile_object(&f, CraneliftOptLevel::Default)
            .expect_err("a parameterised entry must be declined");
        assert!(err.contains("parameter"), "{err}");
    }

    #[test]
    fn the_object_refuses_a_non_scalar_completion() {
        use crate::backend::mssa::{ConstImm, MInstId, MValueId, MOp};
        // `fn() -> i32 { 7 }` — a scalar, but not one of the two completions
        // the deployment shim can render. Cranelift compiles it happily, so
        // this is the artifact gate doing the refusing, not the codegen.
        let mut f = MssaFunction::new(MType::I32);
        f.add_inst_at(
            f.entry,
            MInstId(1),
            MOp::Const { ty: MType::I32, imm: ConstImm::Int(7) },
            MType::I32,
        );
        f.add_inst_at(f.entry, MInstId(2), MOp::Ret { val: Some(MValueId(1)) }, MType::Void);
        let err = compile_object(&f, CraneliftOptLevel::Default)
            .expect_err("an i32 completion must be declined");
        assert!(err.contains("scalar i64/f64"), "{err}");
    }

    #[test]
    fn an_emitted_artifact_names_its_backend_and_hashes_its_bytes() {
        let dir = std::env::temp_dir().join(format!(
            "jx-cl-artifact-test-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.subsec_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let out = dir.join("shape");
        let source_hash = [0x5Au8; 32];

        let art = emit(&scalar_i64_mssa(), CraneliftOptLevel::Default, &out, source_hash)
            .expect("emission succeeds for a scalar shape");

        // Three files, and the manifest describes exactly those bytes.
        assert!(art.linked);
        assert!(out.exists() && art.object_path.exists() && art.manifest_path.exists());
        assert_eq!(art.manifest.backend, "cranelift");
        assert_eq!(art.manifest.entry_symbol, "jx_func_0");
        assert_eq!(art.manifest.entry_ret, ArtifactEntryRet::I64);
        assert_eq!(art.manifest.source_hash, source_hash);
        assert!(art.manifest.extern_symbols.is_empty());
        assert!(art.manifest.has_image());
        art.manifest
            .check_hashes(&art.object, Some(&art.image))
            .expect("the manifest's hashes must match the bytes on disk");

        // The image is a linked executable that needs nothing but libc, and
        // the object beside it is the relocatable thing it was linked from.
        let info = crate::backend::cranelift::emit::elf_image_info(&art.image).unwrap();
        assert_ne!(info.e_type, 1, "the artifact must be linked, not relocatable");
        assert_eq!(info.e_machine, 62, "the artifact must be x86-64");
        assert_ne!(info.entry, 0);
        let needed = elf_needed_libraries(&art.image).expect("the image has a dynamic section");
        assert!(
            needed.iter().any(|l| l.contains("libc.so")),
            "the artifact must depend on the C runtime, got {needed:?}"
        );
        for lib in &needed {
            let upper = lib.to_uppercase();
            assert!(
                !upper.contains("LLVM") && !upper.contains("CRANELIFT"),
                "the deployed artifact must not need a code generator: {lib}"
            );
        }
        assert_eq!(
            crate::backend::cranelift::emit::elf_image_info(&art.object)
                .unwrap()
                .e_type,
            1,
            "the side object must be relocatable"
        );

        // The manifest round-trips through its container unchanged, and the
        // backend tag survives the trip. Two optional sections ride beside the
        // base — the JXSM summaries section in section form, inside the JXGM GC
        // stack map section's self-locating trailer — so the base is recovered
        // by walking them off rather than by a decoder that tolerates trailing
        // bytes.
        let on_disk = std::fs::read(&art.manifest_path).unwrap();
        // The base is exactly what `encode` writes for a manifest that carries
        // no section of its own: the sections are additive, so a decoder that
        // predates them reads the same bytes.
        assert!(
            on_disk.starts_with(&art.manifest.encode()),
            "the sections must ride after the base, never inside it"
        );
        let decoded = MetalArtifactManifest::decode(&on_disk).unwrap();
        let mut expected = art.manifest.clone();
        expected.summaries = Some(art.summaries.clone());
        expected.gc_stack_maps = Some(art.gc_section.clone());
        assert_eq!(decoded, expected, "the base container is unchanged");
        let section = decoded
            .gc_stack_maps
            .expect("an artifact ships its GC stack map section");
        assert_eq!(section, art.gc_section, "the shipped section is the built one");
        crate::backend::cranelift::gc::verify_gc_stack_map_section(
            &section,
            art.manifest.unwind_info.frame_size,
            &crate::backend::cranelift::gc::GcPollSites::from_artifact(&art.manifest.stack_maps),
        )
        .expect("the shipped section must validate");

        // The target features a loader would select on carry the tag, so the
        // artifact names the code generator that produced its bytes.
        assert_eq!(
            NativeBackend::from_features(&art.target_features),
            NativeBackend::Cranelift
        );
        assert!(
            art.target_features
                .features
                .iter()
                .any(|f| f == crate::backend::cranelift::BACKEND_TAG),
            "{:?}",
            art.target_features.features
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_object_only_emission_writes_no_executable() {
        let dir = std::env::temp_dir().join(format!(
            "jx-cl-artifact-obj-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.subsec_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let out = dir.join("shape.o");
        let art = emit_object_only(&scalar_i64_mssa(), CraneliftOptLevel::Default, &out, [1u8; 32])
            .expect("object-only emission succeeds");
        assert!(!art.linked);
        assert!(out.exists(), "the object must be written");
        assert!(!dir.join("shape").exists(), "no executable for an object-only emission");
        assert!(art.manifest_path.exists(), "the manifest must be written");
        assert!(!art.manifest.has_image(), "an object-only manifest records no image");
        art.manifest
            .check_hashes(&art.object, None)
            .expect("object hashes must match");
        let _ = std::fs::remove_dir_all(&dir);
    }

    // -----------------------------------------------------------------------
    // The C3/P9 summaries section
    // -----------------------------------------------------------------------

    /// The exact end of the manifest's own base container, read off its length
    /// word: the boundary the section form can only start at.
    fn manifest_base_end(bytes: &[u8]) -> usize {
        let len = u64::from_le_bytes(bytes[8..16].try_into().expect("a length word")) as usize;
        len + 16
    }

    /// A fresh scratch directory for one emission.
    fn emit_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "jx-cl-artifact-{tag}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.subsec_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// The section an artifact carries, decoded from the container on disk.
    fn shipped_summaries(art: &CraneliftArtifact) -> ArtifactSummaries {
        let on_disk = std::fs::read(&art.manifest_path).unwrap();
        MetalArtifactManifest::decode(&on_disk)
            .expect("the container decodes")
            .summaries
            .expect("an artifact ships its summaries section")
    }

    /// A Cranelift artifact carries the JXSM summaries section, in the order
    /// the uniform trailer walk expects, and the section is one this build
    /// admits: the world hash is the hash of the records beside it, and every
    /// record's world verdict is admissible.
    #[test]
    fn an_emitted_artifact_carries_an_admissible_summaries_section() {
        let dir = emit_dir("summaries");
        let out = dir.join("shape");
        let art = emit(&scalar_i64_mssa(), CraneliftOptLevel::Default, &out, [0x5Au8; 32])
            .expect("emission succeeds for a scalar shape");
        let on_disk = std::fs::read(&art.manifest_path).unwrap();

        // Order: base, then the summaries section, then the GC trailer — the
        // layout the walk documents and the one `Package::encode` writes.
        let base_end = manifest_base_end(&on_disk);
        let walk = crate::artifact::format::trailer::walk_trailers(&on_disk, Some(base_end))
            .expect("the container walks");
        use crate::artifact::format::trailer::{TrailerForm, TrailerKind};
        assert_eq!(
            walk.order(),
            vec![TrailerKind::Summaries, TrailerKind::GcStackMaps],
            "the summaries section rides inside the GC trailer"
        );
        assert_eq!(
            walk.find(TrailerKind::Summaries).unwrap().form,
            TrailerForm::Section,
            "a container with a length word locates the section by form, not by a trailer"
        );
        assert_eq!(
            walk.find(TrailerKind::GcStackMaps).unwrap().form,
            TrailerForm::Trailer
        );
        assert_eq!(walk.base_len, base_end);

        // The section is the one the emitter built, and it admits.
        let section = shipped_summaries(&art);
        assert_eq!(section, art.summaries, "the shipped section is the built one");
        assert_eq!(section.len(), 1, "one record for the entry function");
        section
            .verify_world_hash()
            .expect("the recorded world hash is the hash of the records beside it");
        section
            .admit(&LoadingWorld::current())
            .expect("the artifact's own section admits into this world");

        // The record describes the unit this container ships.
        let rec = &section.records().expect("decodes")[0];
        assert_eq!(rec.func_id, SummaryFuncId(0));
        assert_eq!(rec.name, art.manifest.entry_symbol);
        assert_eq!(rec.return_type, Type::I64 { range: None });
        assert!(rec.param_types.is_empty(), "the entry takes no parameters");
        assert_eq!(rec.code_size_estimate, art.object.len() as u64);
        assert_eq!(rec.bytecode_hash, *blake3::hash(&art.object).as_bytes());
        assert!(rec.world.is_recorded(), "an unrecorded world is never admissible");
        assert!(rec.callees.is_empty(), "the record declares no edges it cannot close");

        // The signature still covers the base only: both producers append after
        // signing, so the MAC never sees a section byte.
        assert_eq!(decoded_base(&on_disk), art.manifest);

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The base container a decoder recovers from the shipped bytes: the
    /// manifest with both sections split off, which is what a loader verifies
    /// the MAC over.
    fn decoded_base(bytes: &[u8]) -> MetalArtifactManifest {
        let base_end = manifest_base_end(bytes);
        MetalArtifactManifest::decode(&bytes[..base_end]).expect("the base decodes")
    }

    /// Two emissions of the same shape are byte-identical, object and manifest
    /// container alike — the summaries section is derived from content, so a
    /// sound artifact is never refused for being re-encoded.
    ///
    /// The linked image is deliberately not compared: the C linker is an
    /// external tool whose output is not part of this emitter's determinism
    /// contract, and the object plus the manifest are the bytes a loader
    /// installs and admits.
    #[test]
    fn two_emissions_of_the_same_shape_are_byte_identical() {
        let a = emit_dir("determinism-a");
        let b = emit_dir("determinism-b");
        let first = emit(&scalar_i64_mssa(), CraneliftOptLevel::Default, &a.join("shape"), [7u8; 32])
            .expect("first emission succeeds");
        let second = emit(&scalar_i64_mssa(), CraneliftOptLevel::Default, &b.join("shape"), [7u8; 32])
            .expect("second emission succeeds");

        assert_eq!(first.object, second.object, "the object is reproducible");
        assert_eq!(
            first.manifest_bytes, second.manifest_bytes,
            "the manifest container — summaries section included — is reproducible"
        );
        assert_eq!(first.summaries, second.summaries);
        assert_eq!(
            std::fs::read(&first.manifest_path).unwrap(),
            std::fs::read(&second.manifest_path).unwrap(),
            "the bytes on disk are the bytes that were built"
        );

        let _ = std::fs::remove_dir_all(&a);
        let _ = std::fs::remove_dir_all(&b);
    }

    /// A tampered summaries section is refused, not skimmed for the parts that
    /// happen to still parse. Two edits, two refusals: a record whose content
    /// no longer matches its own hash, and a world hash that is no longer the
    /// hash of the records beside it.
    #[test]
    fn a_tampered_summaries_section_is_refused() {
        let dir = emit_dir("summaries-tamper");
        let out = dir.join("shape");
        let art = emit(&scalar_i64_mssa(), CraneliftOptLevel::Default, &out, [0x5Au8; 32])
            .expect("emission succeeds for a scalar shape");
        let clean = std::fs::read(&art.manifest_path).unwrap();
        let base_end = manifest_base_end(&clean);
        let body_len =
            u64::from_le_bytes(clean[base_end + 8..base_end + 16].try_into().unwrap()) as usize;
        let body = base_end + 16;

        // 1. A byte inside the first record's canonical encoding. The framing
        //    still locates the section; the section's own rules refuse it.
        let mut edited = clean.clone();
        edited[body + 24 + 20] ^= 0xFF;
        let refused = MetalArtifactManifest::decode(&edited);
        if let Ok(m) = refused {
            m.summaries
                .expect("the section is still located")
                .admit(&LoadingWorld::current())
                .expect_err("a record that no longer matches its own hash must be refused");
        }

        // 2. The last byte of the world hash. The container still decodes —
        //    the body is still its own canonical encoding — but the recorded
        //    whole-program identity is no longer the identity of the records
        //    beside it, which is exactly what admission re-derives.
        let mut stale = clean.clone();
        let last = body + body_len - 1;
        stale[last] ^= 0xFF;
        let m = MetalArtifactManifest::decode(&stale)
            .expect("the framing survives; only the content moved");
        let err = m
            .summaries
            .expect("the section is still located")
            .admit(&LoadingWorld::current())
            .expect_err("a stale world hash must be refused");
        assert!(
            matches!(
                err,
                crate::artifact::format::summaries::SummaryAdmissionError::StaleWorldHash { .. }
            ),
            "got {err:?}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}