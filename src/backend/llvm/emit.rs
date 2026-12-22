//! LLVM Object Emission — ELF/Mach-O/COFF
//!
//! Emits native object files from LLVM modules with relocations,
//! stack maps, and unwind information.

use crate::backend::llvm::builder::LlvmBuilder;
use crate::backend::llvm::pipeline::{
    artifact_level, proof_gated_emit_requested, run_with_target_machine,
    run_proof_gated_emit_stage, take_staged_functions, ProofGatedEmitReport,
    PROOF_GATED_RECORD_SECTION,
};
use crate::backend::mssa::{Relocation, RelocKind, RelocTarget, UnwindInfo, FuncId, SpillSlot};
use crate::backend::mssa::MssaBuilder;
use inkwell::{
    context::Context,
    module::{Linkage, Module},
    targets::{TargetMachine, Target, TargetTriple, InitializationConfig, FileType, RelocMode, CodeModel},
    values::IntValue,
    OptimizationLevel,
};
use std::path::{Path, PathBuf};
use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// Emitted object file with metadata.
#[derive(Debug, Clone)]
pub struct EmittedObject {
    /// Raw object code bytes
    pub code: Vec<u8>,
    /// Relocations for code and data
    pub relocations: Vec<Relocation>,
    /// Stack maps for GC
    pub stack_maps: Vec<StackMap>,
    /// Unwind information for exception handling
    pub unwind_info: UnwindInfo,
}

/// Stack map for a function.
#[derive(Debug, Clone)]
pub struct StackMap {
    /// Function ID
    pub func_id: FuncId,
    /// Stack map records
    pub records: Vec<StackMapRecord>,
}

/// Stack map record.
#[derive(Debug, Clone)]
pub struct StackMapRecord {
    /// Safepoint ID
    pub safepoint_id: u64,
    /// Instruction offset
    pub instruction_offset: u32,
    /// Live GC references
    pub live_gc_refs: Vec<StackMapLocation>,
    /// All live values
    pub live_values: Vec<StackMapLocation>,
}

/// Stack map location.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StackMapLocation {
    Register(u32),
    Stack(i32),
    Constant(u64),
    SpillSlot(u32),
}

/// LLVM object emitter.
pub struct LlvmEmitter {
    target_machine: TargetMachine,
}

impl LlvmEmitter {
    /// Create a new object emitter for the target triple.
    pub fn new(target_triple: &str) -> Result<Self, String> {
        Target::initialize_all(&InitializationConfig::default());
        Target::initialize_native(&InitializationConfig::default()).map_err(|e| e)?;
        let triple = TargetTriple::create(crate::backend::llvm::pipeline::sanitize_triple(target_triple));
        let target = Target::from_triple(&triple).map_err(|e| e.to_string())?;

        // PIC, not Default: the linked image is mmap'd at an address the
        // linker does not choose (see `link_text_image`), so every reference
        // to a non-text section must be rip-relative. With the static model
        // LLVM materializes a `.rodata` address as a 32-bit *absolute*
        // (R_X86_64_32S), which the tiny linker cannot relocate and which
        // would be wrong wherever the image lands. PIC keeps those
        // references as R_X86_64_PC32/PLT32, which `link_text_image`
        // resolves. Calls to external runtime helpers stay PLT32.
        let target_machine = target
            .create_target_machine(
                &triple,
                "generic",
                "",
                OptimizationLevel::Default,
                RelocMode::PIC,
                CodeModel::Default,
            )
            .ok_or("Failed to create target machine")?;

        Ok(LlvmEmitter { target_machine })
    }

    /// Create an emitter with a specific target machine.
    pub fn with_target_machine(target_machine: TargetMachine) -> Self {
        LlvmEmitter { target_machine }
    }

    /// Emit an object file from a module.
    ///
    /// A module built for a standalone AOT artifact additionally carries its
    /// own runtime support: the object runtime helpers a Metal object unit
    /// imports (`jx_rt_alloc_object` and friends) exist in this process only
    /// as Rust shims over the host's heap, and a deployed image has no host
    /// process to resolve them. See [`attach_runtime_support`] for the gate
    /// that decides when the support object is merged in; every other
    /// module — the in-memory tier's `jx_func_<id>`, the comparison
    /// harness's, the tests' — is emitted exactly as before.
    pub fn emit(&self, module: &Module) -> Result<EmittedObject, String> {
        // The proof-gated stage, when the host opted in. Off by default and
        // never consulted otherwise, so a stock emit is byte-for-byte what it
        // has always been.
        if proof_gated_emit_requested() {
            return self.emit_proof_gated(Some(module));
        }
        self.emit_module(module)
    }

    /// Emit the staged PC-SSA images through the proof-gated path, with no
    /// caller module to fall back on.
    ///
    /// The artifact path always has a module — it built one before the stage
    /// ran — so [`LlvmEmitter::emit`] is what production uses. This entry is
    /// for a caller that holds only the staged images: it re-lowers them,
    /// verifies, optimizes and emits, and refuses rather than inventing a
    /// module to fall back to.
    pub fn emit_staged(&self) -> Result<EmittedObject, String> {
        if !proof_gated_emit_requested() {
            return Err(format!(
                "proof-gated emit: {} was not set",
                crate::backend::llvm::pipeline::PROOF_GATED_EMIT_ENV
            ));
        }
        self.emit_proof_gated(None)
    }

    /// Emit an artifact whose staged PC-SSA image ran the proof-gated stage.
    ///
    /// The stage rewrites PC-SSA, and the module the caller handed us was
    /// built *before* it ran — so when anything is staged, the staged images
    /// are re-lowered here into a fresh module, verified, optimized with this
    /// emitter's own target machine, and emitted in place of the caller's.
    /// With nothing staged the stage ran over no image: the record says so,
    /// and the caller's module — when there is one — is emitted unchanged.
    ///
    /// The re-lowered module is named [`STANDALONE_ARTIFACT_MODULE`] so it is
    /// gated and supported exactly as the driver's own artifact module is.
    fn emit_proof_gated(&self, module: Option<&Module>) -> Result<EmittedObject, String> {
        let outcome = run_proof_gated_emit_stage(take_staged_functions());
        if outcome.functions.is_empty() {
            let Some(module) = module else {
                return Err("proof-gated emit: nothing was staged".to_string());
            };
            attach_proof_gated_record(module, &outcome.report);
            return self.emit_module(module);
        }

        let context = Context::create();
        let mut builder = LlvmBuilder::new(&context, STANDALONE_ARTIFACT_MODULE);
        let mut mfuncs = Vec::with_capacity(outcome.functions.len());
        for f in &outcome.functions {
            // A stale companion list from an earlier compile must never be
            // mistaken for this image's.
            crate::backend::mssa::set_image_companions(Vec::new());
            mfuncs.push(MssaBuilder::lower_function(f.view()));
        }
        let mut mfuncs = mfuncs.into_iter();
        let entry = mfuncs
            .next()
            .ok_or_else(|| "proof-gated emit: no staged function".to_string())?;
        let companions: Vec<(u32, crate::backend::mssa::MssaFunction)> = mfuncs
            .enumerate()
            .map(|(i, m)| (i as u32 + 2, m))
            .collect();
        builder
            .build_image(&entry, &companions)
            .map_err(|e| format!("proof-gated re-lowering failed: {e}"))?;

        let module = builder.module();
        run_with_target_machine(module, artifact_level(), &self.target_machine)
            .map_err(|e| format!("proof-gated pipeline failed: {e}"))?;
        // The record rides *after* the optimization passes: a private global
        // nothing reads is exactly what global DCE removes.
        attach_proof_gated_record(module, &outcome.report);
        self.emit_module(module)
    }

    /// The stock emit: object bytes from `module`, plus the standalone
    /// artifact's own checks.
    ///
    /// Split out of [`LlvmEmitter::emit`] so the proof-gated path can reach
    /// the same tail — the same runtime-support merge, the same standalone
    /// verification — over a module it built itself.
    fn emit_module(&self, module: &Module) -> Result<EmittedObject, String> {
        // Emit to memory buffer
        let memory_buffer = self.target_machine
            .write_to_memory_buffer(module, FileType::Object)
            .map_err(|e| e.to_string())?;

        let code = memory_buffer.as_slice().to_vec();
        let code = attach_runtime_support(module, code)?;

        // A standalone artifact object is checked before it leaves the
        // emitter: at least one entry point, nothing unresolved, and every
        // relocation pointing at a symbol that exists. The in-memory tier's
        // modules are *not* gated here — they legitimately import the host's
        // runtime helpers, which the dispatcher resolves at install time.
        if module_is_standalone_artifact(module) {
            verify_standalone_object(&code)?;
        }

        // Extract relocations from the module
        let relocations = self.extract_relocations(module)?;

        // Extract stack maps (would come from LLVM's stack map section)
        let stack_maps = self.extract_stack_maps(module)?;

        // Build unwind info
        let unwind_info = self.build_unwind_info(module)?;

        Ok(EmittedObject {
            code,
            relocations,
            stack_maps,
            unwind_info,
        })
    }

    /// Emit object file to a path.
    pub fn emit_to_file(&self, module: &Module, path: &Path) -> Result<(), String> {
        self.target_machine
            .write_to_file(module, FileType::Object, path)
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Emit assembly to a path.
    pub fn emit_assembly_to_file(&self, module: &Module, path: &Path) -> Result<(), String> {
        self.target_machine
            .write_to_file(module, FileType::Assembly, path)
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Extract relocations from the module.
    fn extract_relocations(&self, _module: &Module) -> Result<Vec<Relocation>, String> {
        // In practice, relocations are extracted from the object file
        // For now, we collect them from MSSA metadata
        Ok(Vec::new())
    }

    /// Extract stack maps from the module.
    fn extract_stack_maps(&self, _module: &Module) -> Result<Vec<StackMap>, String> {
        // Stack maps are in the __llvm_stackmaps section (Mach-O)
        // or .llvm_stackmaps (ELF)
        // For now, return empty - real implementation parses the section
        Ok(Vec::new())
    }

    /// Build unwind info for all functions.
    fn build_unwind_info(&self, _module: &Module) -> Result<UnwindInfo, String> {
        // This would aggregate unwind info from all functions
        // For now, return a default
        Ok(UnwindInfo {
            func_id: FuncId(0),
            frame_size: 0,
            spill_map: HashMap::new(),
            gc_ref_offsets: Vec::new(),
            continuation_links: Vec::new(),
        })
    }

    /// Get the target machine.
    pub fn target_machine(&self) -> &TargetMachine {
        &self.target_machine
    }
}

/// The name of the private global the proof-gated record rides in.
const PROOF_GATED_RECORD_GLOBAL: &str = "jx_proof_gated_emit_record";

/// Embed the stage's account in `module` as a private, section-placed
/// constant.
///
/// The record is metadata, never code: it lives in its own ELF section so a
/// reader can find it without parsing anything else, and it is a pure
/// function of the stage's account, so two emits of the same image produce
/// the same bytes. The manifest hashes the object, so neither half can be
/// swapped without the other noticing — which is how an artifact states that
/// its code came out of the proof-gated stage rather than the stock one.
///
/// Attached *after* the optimization passes on purpose: a private global
/// nothing reads is exactly what global DCE removes.
fn attach_proof_gated_record(module: &Module, report: &ProofGatedEmitReport) {
    let bytes = report.record_bytes();
    let context = module.get_context();
    let i8 = context.i8_type();
    let values: Vec<IntValue> = bytes
        .iter()
        .map(|&b| i8.const_int(u64::from(b), false))
        .collect();
    let array_ty = i8.array_type(values.len() as u32);
    let global = module.add_global(array_ty, None, PROOF_GATED_RECORD_GLOBAL);
    // `IntType::const_array` builds the `[n x i8]` initializer; `ArrayType`'s
    // own `const_array` is for arrays of arrays.
    global.set_initializer(&i8.const_array(&values));
    global.set_constant(true);
    global.set_linkage(Linkage::Private);
    global.set_section(Some(PROOF_GATED_RECORD_SECTION));
}

// ---------------------------------------------------------------------------
// Standalone-artifact runtime support.
//
// A Metal object unit that allocates or touches an object calls runtime
// helpers through the block ABI. In this process those helpers are Rust
// shims over the host heap (`backend::metal_dispatch`), reached because the
// in-memory tier installs the object and immediately runs it. A deployed
// artifact has no such host: `emit_artifact` links the object with a shim
// that only declares `extern <ty> jx_func_<entry>(void)`, so any helper the
// object leaves undefined would be a call to an address nothing defines.
//
// The emitter therefore merges a small freestanding C support object into
// the artifact's own object, so the image carries its runtime with it. The
// merge is *gated*: it happens only for the artifact module, because
// `link_text_image` resolves any defined symbol in any SHF_ALLOC section,
// and a merged support object would silently redirect the in-memory tier's
// helper calls into a private C heap instead of the host's collector.
// ---------------------------------------------------------------------------

/// Module name the standalone artifact path builds its LLVM module under
/// (`src/bin/jx/llvm_entry.rs`). The gate below keys on it; a rename there
/// must be mirrored here, and `artifact_object_program_carries_its_runtime`
/// in `tests/metal_artifact.rs` fails if it is not.
pub const STANDALONE_ARTIFACT_MODULE: &str = "jx_metal_artifact";

/// Symbols the support object defines. A module whose undefined symbols are
/// a subset of these is self-contained once merged; anything else (a
/// deopt transfer) must stay undefined so the artifact path refuses it
/// honestly rather than shipping a jump to nothing.
///
/// Two groups, both defined by the support TU ([`runtime_support_source`]).
///
/// The **libc primitives** — `memset`, `memcpy`, `memmove`, `memcmp`,
/// `strlen` — are what the Metal lowering's native code references. LLVM
/// expresses a zero-fill, and a structure copy, as a *call* rather than an
/// inline loop, so a unit that zeroes an array imports `memset` and a unit
/// that copies a structure imports `memcpy`. That is exactly why
/// `spectral`'s native unit was declined until these landed: a standalone
/// artifact has no libc to resolve the name, so the image has to carry its
/// own. They are defined **weak**, because the deployment link already
/// stages the reference definitions
/// ([`crate::backend::elf::runtime_support_shim_object`]) as *strong*
/// symbols — a strong definition here would collide with the strong one
/// there and the link would fail with "multiple definition of `memset`".
/// Weak, the reference definition wins and these drop out of the image; a
/// caller that links only this object still gets a correct implementation
/// rather than an unresolved symbol.
///
/// The **`jx_rt_*` family** — the object runtime helpers, plus the three
/// members with no standalone implementation of their own: an indirect
/// call, a host-only pin, and the shape id behind a root handle. Those
/// three are defined in the support TU as *weak decliners* returning
/// `JX_RT_FALLBACK`, mirroring
/// [`crate::backend::elf::RUNTIME_SUPPORT_SHIM_SOURCE`], the reference
/// definition of the family's standalone half: the refusal sends the
/// generated code down its failure exit into `jx_trap` instead of jumping
/// to an address nothing defines. Weak, so a real implementation in either
/// translation unit wins without a duplicate-symbol link error.
const RUNTIME_SUPPORT_SYMBOLS: &[&str] = &[
    // The libc primitives, defined weak in the support TU — see above.
    "memset",
    "memcpy",
    "memmove",
    "memcmp",
    "strlen",
    // The `jx_rt_*` object runtime, and its three decliners.
    "jx_rt_alloc_object",
    "jx_rt_read_root_slot",
    "jx_rt_store_root_scalar",
    "jx_rt_store_root_reference",
    "jx_rt_load_root_reference",
    "jx_rt_release_root",
    "jx_rt_same_root_object",
    "jx_trap",
    "jx_rt_call",
    "jx_rt_pin_root",
    "jx_rt_root_shape",
];

/// True when `symbol` is one the runtime support object defines, so a
/// standalone artifact module importing only such symbols is self-contained
/// once the support object is merged into it.
///
/// The list is closed and this is the read-only view of it: widening the
/// gate is a deliberate edit to [`RUNTIME_SUPPORT_SYMBOLS`], and the
/// artifact tests assert against this rather than against the merge's
/// behaviour, so a name that arrives without a definition to satisfy it
/// fails here instead of shipping an image that jumps to nothing.
pub fn runtime_support_covers(symbol: &str) -> bool {
    RUNTIME_SUPPORT_SYMBOLS.contains(&symbol)
}

/// The merge half of the gate, over one object's bytes: true when every
/// symbol `obj` imports is one the runtime support object defines, so
/// merging it leaves nothing unresolved and the standalone gate has
/// nothing left to refuse.
///
/// This is the decision [`attach_runtime_support`] makes before it merges —
/// the module-name and "is there anything to satisfy" halves of that
/// function are the caller's, and are not repeated here. It exists so the
/// artifact tests can pin the widened list against *real emitted bytes*
/// rather than against a copy of the list: an object that imports `memset`
/// is admitted, and the same object with one symbol renamed to an
/// unprovided primitive is not.
pub fn runtime_support_merge_admits(obj: &[u8]) -> Result<bool, String> {
    let undefined = extract_undefined_symbols(obj)?;
    Ok(undefined.iter().all(|s| runtime_support_covers(s)))
}

/// True when `module` is the one the standalone artifact path builds.
fn module_is_standalone_artifact(module: &Module) -> bool {
    module.get_name().to_string_lossy() == STANDALONE_ARTIFACT_MODULE
}

/// Merge the runtime support object into `code` when `module` is a
/// standalone artifact module whose imports the support object can satisfy.
///
/// Returns `code` unchanged otherwise. Refuses (rather than guessing) when
/// the support object cannot be produced or linked: an artifact that cannot
/// carry its runtime must fail at build time, not at run time.
fn attach_runtime_support(module: &Module, code: Vec<u8>) -> Result<Vec<u8>, String> {
    if !module_is_standalone_artifact(module) {
        return Ok(code);
    }
    let undefined = extract_undefined_symbols(&code)?;
    if undefined.is_empty() {
        return Ok(code);
    }
    // Only merge when every import is one the support object defines. A unit
    // needing something else keeps its original undefined list, so the
    // artifact path's refusal names the same symbols it always did.
    let unknown: Vec<&String> = undefined
        .iter()
        .filter(|s| !RUNTIME_SUPPORT_SYMBOLS.contains(&s.as_str()))
        .collect();
    if !unknown.is_empty() {
        return Ok(code);
    }
    merge_runtime_support(&code)
}

/// Compile the freestanding support translation unit once per process and
/// cache the object bytes. A test binary that emits many programs runs `cc`
/// once.
static RUNTIME_SUPPORT_OBJ: OnceLock<Result<Vec<u8>, String>> = OnceLock::new();
static RUNTIME_SUPPORT_SEQ: AtomicU64 = AtomicU64::new(0);

/// Fixed file names for the support translation unit, its object, and the
/// three files the partial link stages.
///
/// The *names* are part of the artifact's bytes: `cc` records the
/// translation unit's name as an `STT_FILE` symbol and `ld -r` carries that
/// symbol into the merged object verbatim. A name built from a pid or a
/// sequence number therefore makes the emitted object depend on *which
/// process* built it — the same program, compiled twice, would hash
/// differently, and an AOT artifact cache keyed on content would miss every
/// time. Uniqueness comes from the per-call scratch **directory** instead,
/// which never reaches the symbol table.
const SUPPORT_SOURCE_NAME: &str = "jx_rt_support.c";
const SUPPORT_OBJECT_NAME: &str = "jx_rt_support.o";
const SUPPORT_GUEST_NAME: &str = "jx_rt_guest.o";
const SUPPORT_LIB_NAME: &str = "jx_rt_lib.o";
const SUPPORT_MERGED_NAME: &str = "jx_rt_merged.o";

/// A fresh scratch directory for one support build. Unique per process and
/// call (the machine is shared and cargo test emits on parallel threads),
/// but every file inside it has a fixed name — see [`SUPPORT_SOURCE_NAME`].
fn support_scratch_dir() -> PathBuf {
    std::env::temp_dir().join(format!(
        "jx_rt_support_{}_{}",
        std::process::id(),
        RUNTIME_SUPPORT_SEQ.fetch_add(1, Ordering::Relaxed)
    ))
}

fn runtime_support_object() -> Result<&'static [u8], String> {
    RUNTIME_SUPPORT_OBJ
        .get_or_init(|| compile_runtime_support())
        .as_ref()
        .map(|v| v.as_slice())
        .map_err(|e| e.clone())
}

fn compile_runtime_support() -> Result<Vec<u8>, String> {
    // A per-call scratch directory, with fixed file names inside it.
    let dir = support_scratch_dir();
    if std::fs::create_dir_all(&dir).is_err() {
        return Err("cannot create the runtime support scratch directory".into());
    }
    let src = dir.join(SUPPORT_SOURCE_NAME);
    let obj = dir.join(SUPPORT_OBJECT_NAME);
    let _ = std::fs::remove_file(&obj);
    if std::fs::write(&src, runtime_support_source()).is_err() {
        let _ = std::fs::remove_dir_all(&dir);
        return Err("cannot write the runtime support source".into());
    }
    // `-fno-stack-protector`: a stack canary would import
    // `__stack_chk_fail`, and the merged object must leave nothing
    // undefined. `-fno-builtin` and `-fno-tree-loop-distribute-patterns`
    // keep the compiler from turning the explicit byte loops into
    // `memcpy`/`memset` calls, which would import libc symbols for the same
    // reason. `-ffreestanding` says the same thing to the front end.
    let out = std::process::Command::new("cc")
        .args([
            "-ffreestanding",
            "-fno-stack-protector",
            "-fno-builtin",
            "-fno-tree-loop-distribute-patterns",
            "-fPIC",
            "-O2",
            "-c",
        ])
        // Relative names, resolved against `current_dir`: the `STT_FILE`
        // symbol records exactly the string given here, so it must be the
        // fixed name rather than a path that carries the scratch directory.
        .arg(SUPPORT_SOURCE_NAME)
        .arg("-o")
        .arg(SUPPORT_OBJECT_NAME)
        .current_dir(&dir)
        .output();
    let compiled = match out {
        Ok(o) if o.status.success() => Ok(()),
        Ok(o) => Err(format!(
            "runtime support compile failed: {}",
            String::from_utf8_lossy(&o.stderr)
        )),
        Err(e) => Err(format!("cannot run cc for the runtime support: {e}")),
    };
    let bytes = match compiled {
        Ok(()) => std::fs::read(&obj).map_err(|e| format!("cannot read the runtime support object: {e}")),
        Err(e) => Err(e),
    };
    let _ = std::fs::remove_dir_all(&dir);
    bytes
}

/// Partially link the support object into `code`.
///
/// `ld -r` (or a C driver's `-r`) is a relocatable link: it concatenates
/// sections and rewrites the symbol table, which is exactly the merge
/// needed and far less fragile than appending sections by hand. The
/// deployment shim already needs `cc`, so this adds no new toolchain
/// requirement.
fn merge_runtime_support(code: &[u8]) -> Result<Vec<u8>, String> {
    let support = runtime_support_object()?;
    // Fixed file names in a per-call directory: `ld -r` preserves the input
    // objects' own `STT_FILE` symbols, and a pid- or sequence-numbered
    // staging name must never be able to reach the merged bytes.
    let dir = support_scratch_dir();
    if std::fs::create_dir_all(&dir).is_err() {
        return Err("cannot create the runtime support merge directory".into());
    }
    let guest = dir.join(SUPPORT_GUEST_NAME);
    let lib = dir.join(SUPPORT_LIB_NAME);
    let merged = dir.join(SUPPORT_MERGED_NAME);
    let cleanup = || {
        let _ = std::fs::remove_dir_all(&dir);
    };
    if std::fs::write(&guest, code).is_err() || std::fs::write(&lib, support).is_err() {
        cleanup();
        return Err("cannot stage the objects for the runtime support merge".into());
    }
    // Same argument vector for every candidate: a C driver passes `-r`
    // straight through to the linker.
    let mut last_err = String::from("no linker candidate available");
    let mut linked = false;
    for cc in linker_candidates() {
        let out = std::process::Command::new(&cc)
            .arg("-r")
            .arg(SUPPORT_GUEST_NAME)
            .arg(SUPPORT_LIB_NAME)
            .arg("-o")
            .arg(SUPPORT_MERGED_NAME)
            .current_dir(&dir)
            .output();
        match out {
            Ok(o) if o.status.success() => {
                linked = true;
                break;
            }
            Ok(o) => {
                last_err = format!(
                    "{cc}: {}",
                    String::from_utf8_lossy(&o.stderr).trim()
                );
            }
            Err(e) => last_err = format!("{cc}: {e}"),
        }
    }
    let bytes = if linked {
        std::fs::read(&merged)
            .map_err(|e| format!("cannot read the merged object: {e}"))
    } else {
        Err(format!("runtime support merge failed: {last_err}"))
    };
    cleanup();
    let bytes = bytes?;
    // The merge is only useful if it left nothing undefined; anything else
    // would be an artifact that still jumps to a missing address.
    let left = extract_undefined_symbols(&bytes)?;
    if !left.is_empty() {
        return Err(format!(
            "runtime support merge left unresolved symbols: {}",
            left.join(", ")
        ));
    }
    Ok(bytes)
}

/// Candidate linkers for the partial link, in preference order. `$CC` wins so
/// a build system can pin one; `ld` is the last resort for a host with no C
/// driver on `PATH`.
fn linker_candidates() -> Vec<String> {
    let mut v: Vec<String> = Vec::new();
    if let Ok(cc) = std::env::var("CC") {
        if !cc.trim().is_empty() {
            v.push(cc.trim().to_string());
        }
    }
    for c in ["cc", "gcc", "clang", "ld"] {
        if !v.iter().any(|x| x == c) {
            v.push(c.to_string());
        }
    }
    v
}

/// The freestanding support translation unit, compiled into every standalone
/// artifact that touches an object.
///
/// It is deliberately freestanding: no libc, no libm, no compiler-rt. Every
/// system service is a raw Linux syscall and every buffer is static `.bss`,
/// so the only declared dependency of the linked executable stays the C
/// runtime the deployment shim already needs, and a run under `env -i`
/// cannot fail for want of an environment.
///
/// What it implements, and why each piece is sound:
///
///  - A native execution scope. A constructor enters it before the entry
///    function runs and a destructor leaves it afterwards, so a run is
///    balanced: entered exactly once, left exactly once. Every helper checks
///    the scope is active and declines otherwise, so a call outside a scope
///    is a refusal rather than a silent write to a dead table.
///
///  - A non-moving object heap. A standalone image has no collector to
///    satisfy, so a root stays valid for the life of the process and a raw
///    slot word is legitimate currency. The host pins before returning for
///    exactly the same reason; here nothing can move, so the pin is the
///    allocation itself.
///
///  - A shape/layout table registered on first use. The helper ABI passes
///    `(shape id, field count)` as machine words, and within one compile a
///    shape id denotes exactly one layout, so the first allocation for an id
///    fixes its field count and a later disagreement is refused rather than
///    guessed.
///
///  - Slot classification pinned by the first naming access. The host reads
///    the GC mask off the collector's own descriptor; a standalone image has
///    no descriptor to read, so the first access that names a slot decides
///    whether it is scalar or reference, and a conflicting access is
///    refused. For an admitted unit the lowering already knows which family
///    each slot belongs to, so this only ever confirms it.
///
/// A refusal is `JX_RT_FALLBACK`. The generated code turns that into a trap:
/// the process reports and exits 1 rather than answering wrongly.
///
/// Beyond the `jx_rt_*` family it also defines the **libc primitives** the
/// Metal lowering's native code references — `memset`, `memcpy`,
/// `memmove`, `memcmp`, `strlen`. LLVM expresses a zero-fill, and a
/// structure copy, as a call rather than an inline loop, so a unit that
/// zeroes an array imports `memset`; a standalone artifact has no libc to
/// resolve it, which is why `spectral`'s native unit was declined until
/// these landed. They are weak so the strong reference definitions the
/// deployment link stages (`backend::elf`'s support TU) win without a
/// duplicate-symbol link error — see the comment above their definitions.
///
/// That is the whole story for a *standalone* artifact, and it is why this
/// translation unit has no C1 handoff: there is no JX-VM in the process to
/// hand anything to. The in-process driver is the other half — its `jx_trap`
/// (`backend::metal_dispatch.rs`) turns the very same decline into a transfer
/// when a receiver is published and the unit's image was proven effect-free up
/// to that call, so the VM re-executes the module's entry function and
/// produces the answer. A deployed image keeps the report-and-exit, which is
/// always correct and never a wrong answer.
///
/// The three `jx_rt_*` family members with no standalone implementation of
/// their own — `jx_rt_call`, `jx_rt_pin_root`, `jx_rt_root_shape` — close the
/// family as **weak decliners** at the end of this TU, mirroring
/// [`crate::backend::elf::RUNTIME_SUPPORT_SHIM_SOURCE`]. Without them a
/// program referencing one leaves the symbol undefined, and the emit-time
/// gate ([`verify_standalone_object`]) refuses the object rather than
/// shipping a jump to nothing; with them the image is self-contained and the
/// decline runs the failure exit into `jx_trap` above — the same fail-closed
/// outcome, one layer lower.
fn runtime_support_source() -> &'static str {
    r#"/*
 * JX-Metal standalone-artifact runtime support.
 *
 * The artifact emitter compiles this translation unit and partially links it
 * into the object it produces, so a deployed image carries its own copy of
 * the object runtime instead of importing symbols no host resolves.
 */

#define JX_RT_OK 0
#define JX_RT_FALLBACK 1

/* Wire tags, mirroring `backend::metal_dispatch`. */
#define JX_RT_WIRE_UNDEFINED 0
#define JX_RT_WIRE_NULL 1
#define JX_RT_WIRE_BOOL 2
#define JX_RT_WIRE_INT32 3
#define JX_RT_WIRE_F64 4
#define JX_RT_WIRE_OBJECT 5
#define JX_RT_WIRE_ROOT 6
#define JX_RT_WIRE_RAW 7

/* Slot classification. 0 is "not yet named"; the first access pins it. */
#define JX_RT_KIND_UNNAMED 0
#define JX_RT_KIND_SCALAR 1
#define JX_RT_KIND_REFERENCE 2

/* The helper argument block: `RuntimeHelperArgs`, `#[repr(C)]`. */
typedef struct {
    unsigned long long words[6];
    unsigned long long tags[6];
    unsigned long long argc;
    unsigned long long ret;
    unsigned long long ret_tag;
    unsigned long long thrown;
    unsigned long long thrown_tag;
} jx_rt_args;

_Static_assert(sizeof(jx_rt_args) == 136, "RuntimeHelperArgs is 136 bytes");

/* One live root: an arena offset plus the shape facts the ABI carried. */
typedef struct {
    unsigned long long offset; /* kind bytes, then the padded payload */
    unsigned int shape;
    unsigned short field_count;
    unsigned char live;
    unsigned char pad;
} jx_rt_root;

/* One registered shape: an id and the field count it denotes. */
typedef struct {
    unsigned int shape;
    unsigned int field_count;
    unsigned char used;
} jx_rt_shape;

#define JX_RT_MAX_ROOTS 262144ull
#define JX_RT_ARENA_BYTES (4ull * 1024ull * 1024ull)
#define JX_RT_MAX_FIELDS 1024ull
#define JX_RT_MAX_SHAPES 4096ull

static jx_rt_root jx_rt_roots[JX_RT_MAX_ROOTS];
static unsigned long long jx_rt_free[JX_RT_MAX_ROOTS];
static unsigned long long jx_rt_free_n;
static unsigned long long jx_rt_next_root;
static unsigned long long jx_rt_root_high;
static jx_rt_shape jx_rt_shapes[JX_RT_MAX_SHAPES];
static unsigned char jx_rt_arena[JX_RT_ARENA_BYTES];
static unsigned long long jx_rt_arena_used;
static int jx_rt_scope_depth;

/* ------------------------------------------------------------------ *
 * Raw syscalls. No libc, so the image needs nothing but itself.
 * ------------------------------------------------------------------ */

static long jx_rt_syscall3(long nr, long a, long b, long c) {
    long ret;
    __asm__ volatile("syscall"
                     : "=a"(ret)
                     : "a"(nr), "D"(a), "S"(b), "d"(c)
                     : "rcx", "r11", "memory");
    return ret;
}

static void jx_rt_write(int fd, const char *buf, unsigned long long len) {
    jx_rt_syscall3(1, (long)fd, (long)buf, (long)len);
}

static void jx_rt_exit(int code) __attribute__((noreturn));
static void jx_rt_exit(int code) {
    jx_rt_syscall3(231, (long)code, 0, 0);
    __builtin_unreachable();
}

/* Decimal digits of `v`, most significant first. Returns the byte count. */
static unsigned long long jx_rt_utoa(unsigned long long v, char *buf) {
    char tmp[24];
    unsigned long long t = 0;
    unsigned long long n = 0;
    if (v == 0) {
        tmp[t++] = '0';
    }
    while (v != 0) {
        tmp[t++] = (char)('0' + (int)(v % 10));
        v /= 10;
    }
    while (t > 0) {
        buf[n++] = tmp[--t];
    }
    return n;
}

/*
 * The `extern "C"` symbol every Metal trap site calls.
 *
 * `lower_trap` ends a failed guard with `call jx_trap` followed by
 * `unreachable`, so this MUST NOT return: returning would fall into the
 * `unreachable` and kill the process with a signal instead of reporting
 * one. The contract is report + clean exit(1) - the same one `runtime.c`'s
 * `jx_trap` satisfies - never a signal, never a hang.
 *
 * This is the *deployed* copy, and it deliberately has no C1 handoff. A
 * runtime shim's decline (`JX_RT_FALLBACK`) is a trap like any other here,
 * and the in-process `jx_trap` in `metal_dispatch.rs` hands that trap's
 * continuation to the JX-VM when a receiver is published. A standalone
 * artifact cannot: this shim is freestanding C over raw syscalls with no
 * libc, no interpreter and no heap to resume into, and the deployed program
 * is required to import nothing outside its own runtime. So the answer here
 * stays the honest one - report the trap and leave with status 1 - rather
 * than a transfer that could not be made truthfully. The in-process driver
 * is where the handoff lives.
 */
void jx_trap(unsigned long long trap_id) __attribute__((noreturn));
void jx_trap(unsigned long long trap_id) {
    char buf[80];
    unsigned long long n = 0;
    const char *pre = "runtime trap ";
    const char *post = " (a guard failed)\n";
    while (*pre != 0) {
        buf[n++] = *pre++;
    }
    n += jx_rt_utoa(trap_id, buf + n);
    while (*post != 0) {
        buf[n++] = *post++;
    }
    jx_rt_write(2, buf, n);
    jx_rt_exit(1);
}

/* ------------------------------------------------------------------ *
 * Scope: enter once, leave once, refuse outside.
 * ------------------------------------------------------------------ */

/* Forget every root this scope issued and rewind the arena. `.bss` starts
 * zeroed, so the first enter has nothing to clear. */
static void jx_rt_scope_reset(void) {
    unsigned long long i;
    for (i = 1; i < jx_rt_root_high; i++) {
        jx_rt_roots[i].live = 0;
    }
    jx_rt_root_high = 0;
    jx_rt_next_root = 1;
    jx_rt_free_n = 0;
    jx_rt_arena_used = 0;
}

__attribute__((constructor)) static void jx_rt_startup(void) {
    jx_rt_scope_reset();
    jx_rt_scope_depth = 1;
}

__attribute__((destructor)) static void jx_rt_shutdown(void) {
    if (jx_rt_scope_depth != 1) {
        return; /* never entered: there is nothing to leave */
    }
    jx_rt_scope_reset();
    jx_rt_scope_depth = 0;
}

/* ------------------------------------------------------------------ *
 * Shape table, root table, arena.
 * ------------------------------------------------------------------ */

/* Record that `shape` denotes `count` fields. Refuses a disagreement: one
 * id, one layout, and a second count for the same id is a compiler bug. */
static int jx_rt_register_shape(unsigned int shape, unsigned int count) {
    unsigned long long i;
    for (i = 0; i < JX_RT_MAX_SHAPES; i++) {
        if (!jx_rt_shapes[i].used) {
            jx_rt_shapes[i].used = 1;
            jx_rt_shapes[i].shape = shape;
            jx_rt_shapes[i].field_count = count;
            return 1;
        }
        if (jx_rt_shapes[i].shape == shape) {
            return jx_rt_shapes[i].field_count == count;
        }
    }
    return 0; /* table full: refuse rather than guess */
}

static jx_rt_root *jx_rt_lookup(unsigned long long handle) {
    jx_rt_root *r;
    if (handle == 0 || handle >= JX_RT_MAX_ROOTS) {
        return 0;
    }
    r = &jx_rt_roots[handle];
    return r->live ? r : 0;
}

/* Kind bytes sit at the front of the block, the 8-byte-aligned payload
 * after them. */
static unsigned char *jx_rt_kinds(jx_rt_root *r) {
    return jx_rt_arena + r->offset;
}

static unsigned char *jx_rt_payload(jx_rt_root *r) {
    return jx_rt_arena + r->offset + (((unsigned long long)r->field_count + 7ull) & ~7ull);
}

/* Byte-wise access: no aliasing assumptions, no libc helper calls. */
static unsigned long long jx_rt_get(jx_rt_root *r, unsigned long long index) {
    unsigned char *p = jx_rt_payload(r) + index * 8ull;
    unsigned long long w = 0;
    int b;
    for (b = 0; b < 8; b++) {
        w |= (unsigned long long)p[b] << (8 * b);
    }
    return w;
}

static void jx_rt_put(jx_rt_root *r, unsigned long long index, unsigned long long w) {
    unsigned char *p = jx_rt_payload(r) + index * 8ull;
    int b;
    for (b = 0; b < 8; b++) {
        p[b] = (unsigned char)(w >> (8 * b));
    }
}

static void jx_rt_zero(unsigned char *p, unsigned long long n) {
    volatile unsigned char *v = p;
    unsigned long long i;
    for (i = 0; i < n; i++) {
        v[i] = 0;
    }
}

/* A second handle to the same payload, so a reference read hands back a
 * root that is released exactly once at scope end - the host's contract. */
static unsigned long long jx_rt_alias(jx_rt_root *src) {
    unsigned long long idx;
    jx_rt_root *dst;
    unsigned long long i;
    if (src == 0) {
        return 0;
    }
    if (jx_rt_free_n > 0) {
        idx = jx_rt_free[--jx_rt_free_n];
    } else {
        if (jx_rt_next_root >= JX_RT_MAX_ROOTS) {
            return 0;
        }
        idx = jx_rt_next_root++;
    }
    if (idx >= jx_rt_root_high) {
        jx_rt_root_high = idx + 1;
    }
    dst = &jx_rt_roots[idx];
    dst->offset = src->offset;
    dst->shape = src->shape;
    dst->field_count = src->field_count;
    dst->live = 1;
    for (i = 0; i < (unsigned long long)dst->field_count; i++) {
        jx_rt_kinds(dst)[i] = jx_rt_kinds(src)[i];
    }
    return idx;
}

/* ------------------------------------------------------------------ *
 * Helpers. Signatures and status codes mirror `metal_dispatch`'s shims.
 * ------------------------------------------------------------------ */

static int jx_rt_arity(jx_rt_args *a, unsigned long long want) {
    return a != 0 && a->argc >= want;
}

/* `(shape_id, field_count) -> root handle`. */
long long jx_rt_alloc_object(jx_rt_args *a) {
    unsigned long long shape;
    unsigned long long count;
    unsigned long long bytes;
    unsigned long long idx;
    jx_rt_root *r;
    unsigned long long i;

    if (!jx_rt_arity(a, 2)) {
        return JX_RT_FALLBACK;
    }
    if (jx_rt_scope_depth != 1) {
        return JX_RT_FALLBACK;
    }
    shape = a->words[0];
    count = a->words[1];
    if (count == 0 || count > JX_RT_MAX_FIELDS) {
        return JX_RT_FALLBACK;
    }
    if (shape > 0xFFFFull) {
        return JX_RT_FALLBACK; /* the collector's shape space is u16 */
    }
    if (!jx_rt_register_shape((unsigned int)shape, (unsigned int)count)) {
        return JX_RT_FALLBACK;
    }
    /* kind bytes, then the payload padded to 8 */
    bytes = (((count + 7ull) & ~7ull)) + count * 8ull;
    if (bytes > JX_RT_ARENA_BYTES || jx_rt_arena_used + bytes > JX_RT_ARENA_BYTES) {
        return JX_RT_FALLBACK;
    }
    if (jx_rt_free_n > 0) {
        idx = jx_rt_free[--jx_rt_free_n];
    } else {
        if (jx_rt_next_root >= JX_RT_MAX_ROOTS) {
            return JX_RT_FALLBACK;
        }
        idx = jx_rt_next_root++;
    }
    if (idx >= jx_rt_root_high) {
        jx_rt_root_high = idx + 1;
    }
    r = &jx_rt_roots[idx];
    r->offset = jx_rt_arena_used;
    r->shape = (unsigned int)shape;
    r->field_count = (unsigned short)count;
    r->live = 1;
    jx_rt_arena_used += bytes;
    /* Every field starts as the shape's declared zero value: `Bits(0)` for a
     * non-reference slot, a null reference for a GC-reference slot. Both are
     * a zero word here, and the arena is reused across runs, so it is
     * re-zeroed rather than assumed. */
    jx_rt_zero(jx_rt_arena + r->offset, bytes);
    for (i = 0; i < count; i++) {
        jx_rt_kinds(r)[i] = JX_RT_KIND_UNNAMED;
    }
    a->ret = idx;
    a->ret_tag = JX_RT_WIRE_ROOT;
    return JX_RT_OK;
}

/* `(root, index) -> raw word` (tag RAW) or a fresh root handle (tag ROOT).
 * A null reference slot has no root to hand back and no scalar word, so it
 * is refused - the caller falls back rather than treating null as 0. */
long long jx_rt_read_root_slot(jx_rt_args *a) {
    unsigned long long handle;
    unsigned long long index;
    jx_rt_root *r;
    unsigned long long w;

    if (!jx_rt_arity(a, 2) || jx_rt_scope_depth != 1) {
        return JX_RT_FALLBACK;
    }
    handle = a->words[0];
    index = a->words[1];
    r = jx_rt_lookup(handle);
    if (r == 0 || index >= (unsigned long long)r->field_count) {
        return JX_RT_FALLBACK;
    }
    if (jx_rt_kinds(r)[index] == JX_RT_KIND_REFERENCE) {
        unsigned long long child = jx_rt_get(r, index);
        unsigned long long fresh;
        if (child == 0) {
            return JX_RT_FALLBACK; /* null: no root, no word */
        }
        fresh = jx_rt_alias(jx_rt_lookup(child));
        if (fresh == 0) {
            return JX_RT_FALLBACK;
        }
        a->ret = fresh;
        a->ret_tag = JX_RT_WIRE_ROOT;
        return JX_RT_OK;
    }
    w = jx_rt_get(r, index);
    a->ret = w;
    a->ret_tag = JX_RT_WIRE_RAW;
    return JX_RT_OK;
}

/* `(root, index, raw scalar word) -> ()`. The word is stored verbatim: the
 * sign-extended i32 for INT32, the IEEE-754 bit pattern for F64. A slot the
 * first access named as a reference is refused. */
long long jx_rt_store_root_scalar(jx_rt_args *a) {
    unsigned long long handle;
    unsigned long long index;
    jx_rt_root *r;

    if (!jx_rt_arity(a, 3) || jx_rt_scope_depth != 1) {
        return JX_RT_FALLBACK;
    }
    handle = a->words[0];
    index = a->words[1];
    r = jx_rt_lookup(handle);
    if (r == 0 || index >= (unsigned long long)r->field_count) {
        return JX_RT_FALLBACK;
    }
    if (jx_rt_kinds(r)[index] == JX_RT_KIND_REFERENCE) {
        return JX_RT_FALLBACK;
    }
    jx_rt_kinds(r)[index] = JX_RT_KIND_SCALAR;
    jx_rt_put(r, index, a->words[2]);
    return JX_RT_OK;
}

/* `(owner, index, child) -> ()` - a write-barrier point. The heap does not
 * move, so there is no remembered set to update; the barrier obligation is
 * recorded by the slot's classification instead. */
long long jx_rt_store_root_reference(jx_rt_args *a) {
    unsigned long long owner;
    unsigned long long index;
    unsigned long long child;
    jx_rt_root *o;
    jx_rt_root *c;

    if (!jx_rt_arity(a, 3) || jx_rt_scope_depth != 1) {
        return JX_RT_FALLBACK;
    }
    owner = a->words[0];
    index = a->words[1];
    child = a->words[2];
    o = jx_rt_lookup(owner);
    c = jx_rt_lookup(child);
    if (o == 0 || c == 0 || index >= (unsigned long long)o->field_count) {
        return JX_RT_FALLBACK;
    }
    if (jx_rt_kinds(o)[index] == JX_RT_KIND_SCALAR) {
        return JX_RT_FALLBACK;
    }
    jx_rt_kinds(o)[index] = JX_RT_KIND_REFERENCE;
    jx_rt_put(o, index, child);
    return JX_RT_OK;
}

/* `(owner, index) -> root handle` - a fresh independent strong root. A
 * scalar or null slot issues no root, so there is nothing to hand back. */
long long jx_rt_load_root_reference(jx_rt_args *a) {
    unsigned long long owner;
    unsigned long long index;
    jx_rt_root *o;
    unsigned long long child;
    unsigned long long fresh;

    if (!jx_rt_arity(a, 2) || jx_rt_scope_depth != 1) {
        return JX_RT_FALLBACK;
    }
    owner = a->words[0];
    index = a->words[1];
    o = jx_rt_lookup(owner);
    if (o == 0 || index >= (unsigned long long)o->field_count) {
        return JX_RT_FALLBACK;
    }
    if (jx_rt_kinds(o)[index] != JX_RT_KIND_REFERENCE) {
        return JX_RT_FALLBACK;
    }
    child = jx_rt_get(o, index);
    if (child == 0) {
        return JX_RT_FALLBACK;
    }
    fresh = jx_rt_alias(jx_rt_lookup(child));
    if (fresh == 0) {
        return JX_RT_FALLBACK;
    }
    a->ret = fresh;
    a->ret_tag = JX_RT_WIRE_ROOT;
    return JX_RT_OK;
}

/* `(root) -> ()`. The handle slot is cleared, so a reused handle cannot
 * resurrect the old object. */
long long jx_rt_release_root(jx_rt_args *a) {
    unsigned long long handle;
    jx_rt_root *r;

    if (!jx_rt_arity(a, 1) || jx_rt_scope_depth != 1) {
        return JX_RT_FALLBACK;
    }
    handle = a->words[0];
    r = jx_rt_lookup(handle);
    if (r == 0) {
        return JX_RT_FALLBACK;
    }
    r->live = 0;
    r->offset = 0;
    r->field_count = 0;
    if (jx_rt_free_n < JX_RT_MAX_ROOTS) {
        jx_rt_free[jx_rt_free_n++] = handle;
    }
    return JX_RT_OK;
}

/* `(a, b) -> bool` - logical identity, never token-slot equality. Two live
 * handles to one payload compare equal. */
long long jx_rt_same_root_object(jx_rt_args *a) {
    unsigned long long x;
    unsigned long long y;
    jx_rt_root *ra;
    jx_rt_root *rb;

    if (!jx_rt_arity(a, 2) || jx_rt_scope_depth != 1) {
        return JX_RT_FALLBACK;
    }
    x = a->words[0];
    y = a->words[1];
    ra = jx_rt_lookup(x);
    rb = jx_rt_lookup(y);
    if (ra == 0 || rb == 0) {
        return JX_RT_FALLBACK;
    }
    a->ret = (ra->offset == rb->offset && ra->shape == rb->shape) ? 1u : 0u;
    a->ret_tag = JX_RT_WIRE_BOOL;
    return JX_RT_OK;
}

/* ------------------------------------------------------------------ *
 * The `jx_rt_*` family members with no standalone implementation, as
 * weak decliners. Mirrors `backend::elf::RUNTIME_SUPPORT_SHIM_SOURCE`,
 * the reference definition of the family's standalone half.
 *
 * `jx_rt_call` is an indirect call: the in-process dispatcher declines
 * every one until the C1 callback-return protocol lands, so declining
 * here returns the *same* answer rather than a weaker one, and a
 * standalone image has no host process to hand the call to anyway.
 * `jx_rt_pin_root` is a host-only pin - nothing in this image moves an
 * object (the arena is a bump allocator and no collector runs), so there
 * is no pin to take. `jx_rt_root_shape` is the shape id behind a root
 * handle, which only the host's shape table can answer.
 *
 * Each returns `JX_RT_FALLBACK`, the protocol's refusal rather than a
 * wrong answer: the generated code's failure exit then runs `jx_trap`
 * above, so the image reports a trap and exits 1 instead of jumping to
 * an address nothing defines - the same fail-closed outcome the
 * emit-time gate produces, reached one layer lower.
 *
 * Weak on purpose: nothing overrides them today (`runtime.c` defines
 * none of the three and the helpers above are the family's standalone
 * half), but if a real implementation ever lands in either translation
 * unit, the strong definition wins and these drop out of the link
 * instead of colliding with it.
 * ------------------------------------------------------------------ */

__attribute__((weak)) long jx_rt_call(const void *block)
{
    (void)block;
    return JX_RT_FALLBACK;
}

__attribute__((weak)) long jx_rt_pin_root(const void *block)
{
    (void)block;
    return JX_RT_FALLBACK;
}

__attribute__((weak)) long jx_rt_root_shape(const void *block)
{
    (void)block;
    return JX_RT_FALLBACK;
}

/* ------------------------------------------------------------------ *
 * The libc primitives the Metal lowering's native code references.
 *
 * LLVM expresses a zero-fill — and a structure copy — as a *call* rather
 * than an inline loop, so a unit that zeroes an array imports `memset`
 * and a unit that copies a structure imports `memcpy`. A standalone
 * artifact has no libc to resolve either name: before these definitions
 * landed, the emit-time gate refused `spectral`'s native unit outright,
 * naming `memset`.
 *
 * Freestanding, word at a time, and mirroring
 * `backend::elf::RUNTIME_SUPPORT_SHIM_SOURCE` — the reference
 * definition, which the deployment link stages as a *strong* symbol.
 * That is why these are weak: the image links this translation unit
 * *and* the reference object, and a strong definition here would collide
 * with the strong one there ("multiple definition of `memset`") and the
 * link would fail. Weak, the reference definition wins and these drop
 * out of the image; a caller that links only this object — the `-o x.o`
 * path, or a host that re-links the side object into its own program —
 * still gets a correct implementation rather than an unresolved symbol.
 *
 * The `cc` invocation in `compile_runtime_support` passes `-fno-builtin`
 * and `-fno-tree-loop-distribute-patterns`, so the byte loops below
 * cannot be turned back into calls to the very symbols they define.
 * ------------------------------------------------------------------ */

typedef __SIZE_TYPE__ jx_rt_size_t;
typedef unsigned long __attribute__((__may_alias__)) jx_rt_word;

#define JX_RT_WORD_BYTES 8
#define JX_RT_WORD_MASK (JX_RT_WORD_BYTES - 1)
#define JX_RT_ONES ((jx_rt_word)0x0101010101010101UL)
#define JX_RT_HIGHS ((jx_rt_word)0x8080808080808080UL)

_Static_assert(sizeof(jx_rt_word) == JX_RT_WORD_BYTES,
               "the word-at-a-time primitives assume a 64-bit long");

/* Copy n bytes forward, a word at a time once both pointers are aligned.
 * `static`: no symbol-table entry and no relocation of its own, so the
 * translation unit stays a self-contained object whatever the linker
 * does with it. Overlapping regions are the caller's problem to detect;
 * `memmove` does that and copies backward instead. */
static void jx_rt_copy_forward(unsigned char *d, const unsigned char *s, jx_rt_size_t n)
{
    while (n > 0 && (((unsigned long)d | (unsigned long)s) & JX_RT_WORD_MASK) != 0) {
        *d++ = *s++;
        n--;
    }
    while (n >= JX_RT_WORD_BYTES) {
        *(jx_rt_word *)d = *(const jx_rt_word *)s;
        d += JX_RT_WORD_BYTES;
        s += JX_RT_WORD_BYTES;
        n -= JX_RT_WORD_BYTES;
    }
    while (n > 0) {
        *d++ = *s++;
        n--;
    }
}

__attribute__((weak)) void *memset(void *dest, int c, jx_rt_size_t n)
{
    unsigned char *d = (unsigned char *)dest;
    unsigned char v = (unsigned char)c;
    jx_rt_word word = JX_RT_ONES * (jx_rt_word)v;

    while (n > 0 && ((unsigned long)d & JX_RT_WORD_MASK) != 0) {
        *d++ = v;
        n--;
    }
    while (n >= JX_RT_WORD_BYTES) {
        *(jx_rt_word *)d = word;
        d += JX_RT_WORD_BYTES;
        n -= JX_RT_WORD_BYTES;
    }
    while (n > 0) {
        *d++ = v;
        n--;
    }
    return dest;
}

__attribute__((weak)) void *memcpy(void *dest, const void *src, jx_rt_size_t n)
{
    jx_rt_copy_forward((unsigned char *)dest, (const unsigned char *)src, n);
    return dest;
}

__attribute__((weak)) void *memmove(void *dest, const void *src, jx_rt_size_t n)
{
    unsigned char *d = (unsigned char *)dest;
    const unsigned char *s = (const unsigned char *)src;

    if (d == s || n == 0) {
        return dest;
    }
    if (d < s || d >= s + n) {
        /* No overlap in the copy direction: forward is safe. */
        jx_rt_copy_forward(d, s, n);
        return dest;
    }
    /* Overlapping with the destination above the source: copy from the end
     * so every write lands on a byte no later read touches. */
    d += n;
    s += n;
    while (n > 0 && ((unsigned long)d & JX_RT_WORD_MASK) != 0) {
        *--d = *--s;
        n--;
    }
    while (n >= JX_RT_WORD_BYTES) {
        d -= JX_RT_WORD_BYTES;
        s -= JX_RT_WORD_BYTES;
        *(jx_rt_word *)d = *(const jx_rt_word *)s;
        n -= JX_RT_WORD_BYTES;
    }
    while (n > 0) {
        *--d = *--s;
        n--;
    }
    return dest;
}

__attribute__((weak)) int memcmp(const void *a, const void *b, jx_rt_size_t n)
{
    const unsigned char *pa = (const unsigned char *)a;
    const unsigned char *pb = (const unsigned char *)b;

    while (n >= JX_RT_WORD_BYTES) {
        jx_rt_word wa = *(const jx_rt_word *)pa;
        jx_rt_word wb = *(const jx_rt_word *)pb;
        if (wa != wb) {
            break;
        }
        pa += JX_RT_WORD_BYTES;
        pb += JX_RT_WORD_BYTES;
        n -= JX_RT_WORD_BYTES;
    }
    while (n > 0) {
        if (*pa != *pb) {
            return (int)*pa - (int)*pb;
        }
        pa++;
        pb++;
        n--;
    }
    return 0;
}

__attribute__((weak)) jx_rt_size_t strlen(const char *s)
{
    const unsigned char *p = (const unsigned char *)s;

    while (((unsigned long)p & JX_RT_WORD_MASK) != 0) {
        if (*p == 0) {
            return (jx_rt_size_t)(p - (const unsigned char *)s);
        }
        p++;
    }
    for (;;) {
        jx_rt_word w = *(const jx_rt_word *)p;
        /* Nonzero exactly when some byte of `w` is zero; on this
         * little-endian target the lowest set bit belongs to the
         * lowest-addressed zero byte, so its byte index is the
         * trailing-zero count divided by eight. */
        jx_rt_word t = (w - JX_RT_ONES) & ~w & JX_RT_HIGHS;
        if (t != 0) {
            return (jx_rt_size_t)(p - (const unsigned char *)s)
                + (jx_rt_size_t)(__builtin_ctzl(t) >> 3);
        }
        p += JX_RT_WORD_BYTES;
    }
}
"#
}

// ---------------------------------------------------------------------------
// Minimal ELF64 reader: extract the `.text` section and a symbol's offset,
// so an emitted relocatable object can be installed as raw executable code.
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

/// Extract (`.text` bytes, `symbol`'s offset within `.text`) from an ELF64
/// relocatable object. In a `.o`, `st_value` is section-relative, so the
/// function's entry point is `text_base + returned_offset`.
pub fn extract_text_and_symbol(obj: &[u8], symbol: &str) -> Result<(Vec<u8>, u64), String> {
    if obj.len() < 64 || &obj[0..4] != b"\x7fELF" {
        return Err("not an ELF file".into());
    }
    if obj[4] != 2 {
        return Err("not ELF64".into());
    }
    let shoff = u64le(obj, 0x28) as usize;
    let shentsize = u16le(obj, 0x3a) as usize;
    let shnum = u16le(obj, 0x3c) as usize;
    let shstrndx = u16le(obj, 0x3e) as usize;
    if shoff == 0 || shnum == 0 || shstrndx >= shnum || shentsize < 64 {
        return Err("ELF has no usable section headers".into());
    }
    let table_end = shoff.checked_add(shnum.checked_mul(shentsize).ok_or("ELF section table overflow")?).ok_or("ELF section table overflow")?;
    if table_end > obj.len() {
        return Err("ELF section table out of bounds".into());
    }

    let sh = |i: usize| &obj[shoff + i * shentsize..shoff + (i + 1) * shentsize];
    let shstr = sh(shstrndx);
    let names_start = u64le(shstr, 0x18) as usize;
    let names_len = u64le(shstr, 0x20) as usize;
    let names_end = names_start.checked_add(names_len).ok_or("ELF strtab overflow")?;
    if names_end > obj.len() {
        return Err("ELF strtab out of bounds".into());
    }
    let names = &obj[names_start..names_end];
    let sec_name = |i: usize| -> String {
        let noff = u32le(sh(i), 0) as usize;
        let Some(rest) = names.get(noff..) else { return String::new() };
        let end = rest.iter().position(|&c| c == 0).map(|p| p).unwrap_or(rest.len());
        String::from_utf8_lossy(&rest[..end]).into_owned()
    };

    let mut text: Option<(usize, usize)> = None;
    let mut symtab: Option<(usize, usize, usize)> = None;
    for i in 0..shnum {
        match sec_name(i).as_str() {
            ".text" => text = Some((u64le(sh(i), 0x18) as usize, u64le(sh(i), 0x20) as usize)),
            ".symtab" => {
                symtab = Some((
                    u64le(sh(i), 0x18) as usize,
                    u64le(sh(i), 0x20) as usize,
                    u16le(sh(i), 0x28) as usize,
                ))
            }
            _ => {}
        }
    }
    let (toff, tlen) = text.ok_or("no .text section")?;
    let text_end = toff.checked_add(tlen).ok_or("ELF .text overflow")?;
    if text_end > obj.len() {
        return Err("ELF .text out of bounds".into());
    }
    let text_bytes = obj[toff..text_end].to_vec();

    let (soff, slen, slink) = symtab.ok_or("no .symtab")?;
    if slink >= shnum {
        return Err("ELF symtab link out of bounds".into());
    }
    let strs = sh(slink);
    let str_start = u64le(strs, 0x18) as usize;
    let str_len = u64le(strs, 0x20) as usize;
    let str_end = str_start.checked_add(str_len).ok_or("ELF symstr overflow")?;
    if str_end > obj.len() {
        return Err("ELF symstr out of bounds".into());
    }
    let strtab = &obj[str_start..str_end];
    let sym_end = soff.checked_add(slen).ok_or("ELF symtab overflow")?;
    if sym_end > obj.len() {
        return Err("ELF symtab out of bounds".into());
    }
    let n = slen / 24;
    for i in 0..n {
        let e = &obj[soff + i * 24..soff + (i + 1) * 24];
        let name_off = u32le(e, 0) as usize;
        let Some(rest) = strtab.get(name_off..) else { continue };
        let end = rest.iter().position(|&c| c == 0).unwrap_or(rest.len());
        if &rest[..end] == symbol.as_bytes() {
            return Ok((text_bytes, u64le(e, 8))); // st_value
        }
    }
    Err(format!("symbol {symbol} not found"))
}

/// One ELF relocation: byte offset within `.text` and the symbol it targets.
///
/// `addend` is the relocation's own addend (for `R_X86_64_PC32`/`PLT32` it is
/// `-4`). A patcher that resolves the symbol later MUST apply it, or every
/// patched call lands four bytes off its target.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ElfRelocation {
    pub offset: u64,
    pub symbol: String,
    pub addend: i64,
}

/// Names an ELF64 relocatable object leaves undefined (its imports).
///
/// A standalone AOT artifact must ship none of these for the *guest* code:
/// an unresolved runtime helper would be linked into an image that jumps to
/// an address nothing defines. The emission path therefore reads this list
/// and refuses the artifact rather than producing a binary that crashes.
/// (Symbols the deployment shim itself imports — `printf` and friends — are
/// resolved by the system linker at build time and never appear here.)
pub fn extract_undefined_symbols(obj: &[u8]) -> Result<Vec<String>, String> {
    if obj.len() < 64 || &obj[0..4] != b"\x7fELF" || obj[4] != 2 {
        return Err("not an ELF64 file".into());
    }
    let shoff = u64le(obj, 0x28) as usize;
    let shentsize = u16le(obj, 0x3a) as usize;
    let shnum = u16le(obj, 0x3c) as usize;
    let shstrndx = u16le(obj, 0x3e) as usize;
    if shoff == 0 || shnum == 0 || shstrndx >= shnum || shentsize < 64 {
        return Err("ELF has no usable section headers".into());
    }
    let table_end = shoff
        .checked_add(shnum.checked_mul(shentsize).ok_or("overflow")?)
        .ok_or("overflow")?;
    if table_end > obj.len() {
        return Err("ELF section table out of bounds".into());
    }
    let sh = |i: usize| &obj[shoff + i * shentsize..shoff + (i + 1) * shentsize];
    let shstr = sh(shstrndx);
    let names = &obj[u64le(shstr, 0x18) as usize..u64le(shstr, 0x18) as usize + u64le(shstr, 0x20) as usize];
    let sec_name = |i: usize| -> String {
        let noff = u32le(sh(i), 0) as usize;
        let Some(rest) = names.get(noff..) else { return String::new() };
        let end = rest.iter().position(|&c| c == 0).unwrap_or(rest.len());
        String::from_utf8_lossy(&rest[..end]).into_owned()
    };

    let mut symtab: Option<(usize, usize, usize)> = None; // (offset, size, strtab link)
    for i in 0..shnum {
        if sec_name(i) == ".symtab" {
            symtab = Some((
                u64le(sh(i), 0x18) as usize,
                u64le(sh(i), 0x20) as usize,
                u16le(sh(i), 0x28) as usize,
            ));
        }
    }
    let Some((soff, slen, slink)) = symtab else { return Ok(Vec::new()) };
    if slink >= shnum {
        return Err("ELF symtab link out of bounds".into());
    }
    let strs = sh(slink);
    let str_start = u64le(strs, 0x18) as usize;
    let str_len = u64le(strs, 0x20) as usize;
    let str_end = str_start.checked_add(str_len).ok_or("ELF strtab overflow")?;
    if str_end > obj.len() {
        return Err("ELF symstr out of bounds".into());
    }
    let strtab = &obj[str_start..str_end];
    let sym_end = soff.checked_add(slen).ok_or("ELF symtab overflow")?;
    if sym_end > obj.len() {
        return Err("ELF symtab out of bounds".into());
    }

    let mut out: Vec<String> = Vec::new();
    let n = slen / 24;
    for i in 0..n {
        let e = &obj[soff + i * 24..soff + (i + 1) * 24];
        // An import is a *named* symbol with no defining section:
        // `st_shndx == SHN_UNDEF (0)`. Note that `st_value` is 0 for every
        // undefined symbol in a relocatable object — that is what "undefined"
        // means — so it must not be used to filter them out. Doing so made
        // this gate blind to every real import LLVM emits.
        if u16le(e, 6) != 0 {
            continue;
        }
        let name_off = u32le(e, 0) as usize;
        let Some(rest) = strtab.get(name_off..) else { continue };
        let end = rest.iter().position(|&c| c == 0).unwrap_or(rest.len());
        let name = String::from_utf8_lossy(&rest[..end]).into_owned();
        if !name.is_empty() && !out.iter().any(|s| s == &name) {
            out.push(name);
        }
    }
    out.sort();
    Ok(out)
}

// ---------------------------------------------------------------------------
// Emit-time hardening: the object an artifact ships is checked here, before
// anyone links or installs it.
//
// `extract_undefined_symbols` answers "what does this import?". The two
// functions below answer the rest of the fail-closed question: "is the entry
// really in here, and does every relocation point at something that exists?".
// Both are pure readers over the bytes already emitted, so they cost nothing
// at run time and cannot be fooled by a stale in-memory model of the object.
// ---------------------------------------------------------------------------

/// One ELF64 section header, read the way `readelf` reads it.
#[derive(Debug, Clone)]
pub struct ElfSection {
    pub name: String,
    /// `sh_type`: 1 = PROGBITS, 4 = RELA, 8 = NOBITS, …
    pub sh_type: u32,
    /// `sh_flags`: bit 1 (0x2) is `SHF_ALLOC`.
    pub flags: u64,
    /// `sh_offset`, `sh_size`.
    pub offset: usize,
    pub size: usize,
    /// `sh_link`: for `.symtab`, the index of its `.strtab`.
    pub link: u32,
    /// `sh_info`: for a RELA section, the index of the section it relocates.
    pub info: u32,
}

/// One `.symtab` entry.
#[derive(Debug, Clone)]
pub struct ElfSymbol {
    pub name: String,
    /// `st_shndx`: 0 = `SHN_UNDEF` (an import).
    pub shndx: u16,
    pub value: u64,
    pub size: u64,
}

/// Parse the section-header table of an ELF64 object, in section-table order.
///
/// Section-table order is the order the emitter wrote, so anything derived
/// from this vector is deterministic — a manifest or a report built from it
/// cannot inherit a hash-map iteration order.
pub fn elf_sections(bytes: &[u8]) -> Result<Vec<ElfSection>, String> {
    if bytes.len() < 64 || &bytes[0..4] != b"\x7fELF" || bytes[4] != 2 {
        return Err("not an ELF64 file".into());
    }
    let shoff = u64le(bytes, 0x28) as usize;
    let shentsize = u16le(bytes, 0x3a) as usize;
    let shnum = u16le(bytes, 0x3c) as usize;
    let shstrndx = u16le(bytes, 0x3e) as usize;
    if shoff == 0 || shnum == 0 || shstrndx >= shnum || shentsize < 64 {
        return Err("ELF has no usable section headers".into());
    }
    let table_end = shoff
        .checked_add(shnum.checked_mul(shentsize).ok_or("overflow")?)
        .ok_or("overflow")?;
    if table_end > bytes.len() {
        return Err("ELF section table out of bounds".into());
    }
    let sh = |i: usize| &bytes[shoff + i * shentsize..shoff + (i + 1) * shentsize];
    let shstr = sh(shstrndx);
    let names_off = u64le(shstr, 0x18) as usize;
    let names_len = u64le(shstr, 0x20) as usize;
    let names_end = names_off.checked_add(names_len).ok_or("overflow")?;
    if names_end > bytes.len() {
        return Err("ELF shstrtab out of bounds".into());
    }
    let names = &bytes[names_off..names_end];
    let sec_name = |i: usize| -> String {
        let noff = u32le(sh(i), 0) as usize;
        let Some(rest) = names.get(noff..) else { return String::new() };
        let end = rest.iter().position(|&c| c == 0).unwrap_or(rest.len());
        String::from_utf8_lossy(&rest[..end]).into_owned()
    };

    let mut out = Vec::with_capacity(shnum);
    for i in 0..shnum {
        let h = sh(i);
        out.push(ElfSection {
            name: sec_name(i),
            sh_type: u32le(h, 4),
            flags: u64le(h, 8),
            offset: u64le(h, 0x18) as usize,
            size: u64le(h, 0x20) as usize,
            link: u16le(h, 0x28) as u32,
            info: u32le(h, 0x2c) as u32,
        });
    }
    Ok(out)
}

/// Read every `.symtab` entry of an ELF64 object, in symbol-table order.
pub fn elf_symbols(bytes: &[u8], secs: &[ElfSection]) -> Result<Vec<ElfSymbol>, String> {
    let Some(sym) = secs.iter().find(|s| s.name == ".symtab") else {
        return Ok(Vec::new());
    };
    let Some(strs) = secs.get(sym.link as usize) else {
        return Err("ELF symtab link out of bounds".into());
    };
    let str_end = strs.offset.checked_add(strs.size).ok_or("overflow")?;
    if str_end > bytes.len() {
        return Err("ELF symstr out of bounds".into());
    }
    let strtab = &bytes[strs.offset..str_end];
    let sym_end = sym.offset.checked_add(sym.size).ok_or("overflow")?;
    if sym_end > bytes.len() {
        return Err("ELF symtab out of bounds".into());
    }
    let mut out = Vec::with_capacity(sym.size / 24);
    for i in 0..sym.size / 24 {
        let e = &bytes[sym.offset + i * 24..sym.offset + (i + 1) * 24];
        let name_off = u32le(e, 0) as usize;
        let name = match strtab.get(name_off..) {
            Some(rest) => {
                let end = rest.iter().position(|&c| c == 0).unwrap_or(rest.len());
                String::from_utf8_lossy(&rest[..end]).into_owned()
            }
            None => String::new(),
        };
        out.push(ElfSymbol {
            name,
            shndx: u16le(e, 6),
            value: u64le(e, 8),
            size: u64le(e, 16),
        });
    }
    Ok(out)
}

/// Every defined `jx_func_*` symbol in an artifact object, sorted.
///
/// A standalone artifact may hold several: a multi-function program lowers
/// each function to its own `jx_func_<block id>`, and the driver names one of
/// them as the entry. So this answers "which entry points does this object
/// offer?" — the *choice* belongs to the caller, which knows the MSSA entry
/// block. Uniqueness is not assumed here, because assuming it would refuse
/// every multi-function artifact.
pub fn artifact_entry_symbols(obj: &[u8]) -> Result<Vec<String>, String> {
    let secs = elf_sections(obj)?;
    let syms = elf_symbols(obj, &secs)?;
    let mut entries: Vec<String> = syms
        .iter()
        .filter(|s| s.shndx != 0 && s.name.starts_with("jx_func_"))
        .map(|s| s.name.clone())
        .collect();
    entries.sort();
    entries.dedup();
    Ok(entries)
}

/// Byte width of an x86-64 relocation's field, used for the bounds check.
fn x86_64_reloc_width(rtype: u64) -> usize {
    match rtype {
        1 => 8,  // R_X86_64_64
        2 | 3 | 4 | 9 | 10 | 11 | 12 | 14 | 24 | 41 => 4, // PC32/GOT32/PLT32/…
        _ => 8,  // conservative: never under-report the field
    }
}

/// Fail-closed structural gate over an emitted standalone-artifact object.
///
/// Checks, in order, and refuses on the first violation:
///
/// 1. the file is an ELF64 **relocatable** object (`e_type == ET_REL`);
/// 2. it defines at least one `jx_func_*` entry point — an artifact object
///    with none has nothing to call;
/// 3. it leaves **no** named symbol undefined — a standalone image has no
///    host process to resolve one, so an import here would link into a jump
///    to an address nothing defines;
/// 4. every relocation in a RELA section that targets an allocated section
///    resolves to a *defined* symbol, and its field lies inside the section
///    it patches — a dangling relocation is a corrupt object even when the
///    symbol table looks tidy;
/// 5. every allocated section's bytes lie inside the file.
///
/// This is the emit-side half of the artifact contract; the manifest is the
/// other half. Both are readers over the same bytes, so neither can disagree
/// with what was actually written.
///
/// The *entry* symbol is deliberately not chosen here: a multi-function
/// program lowers to several `jx_func_*` symbols and only the caller knows
/// which one the MSSA entry block became. [`verify_artifact_object`] is the
/// entry-aware form, for callers that do know.
pub fn verify_standalone_object(obj: &[u8]) -> Result<Vec<String>, String> {
    if obj.len() < 64 || &obj[0..4] != b"\x7fELF" || obj[4] != 2 {
        return Err("artifact object is not an ELF64 file".into());
    }
    if u16le(obj, 0x10) != 1 {
        return Err(format!(
            "artifact object is not a relocatable object (e_type = {})",
            u16le(obj, 0x10)
        ));
    }
    let secs = elf_sections(obj)?;
    let syms = elf_symbols(obj, &secs)?;

    // 2. At least one entry point exists.
    let entries = artifact_entry_symbols(obj)?;
    if entries.is_empty() {
        return Err("artifact object defines no `jx_func_*` entry symbol".into());
    }

    // 3. No unresolved externals.
    let undefined: Vec<&str> = syms
        .iter()
        .filter(|s| s.shndx == 0 && !s.name.is_empty())
        .map(|s| s.name.as_str())
        .collect();
    if !undefined.is_empty() {
        return Err(format!(
            "artifact object leaves unresolved runtime symbols: {} — a standalone artifact has no \
             host process to resolve them, so it is refused rather than shipped as a binary that \
             would jump to a missing address",
            undefined.join(", ")
        ));
    }

    verify_object_relocations(obj, &secs, &syms)?;
    verify_object_sections(obj, &secs)?;
    Ok(entries)
}

/// Fail-closed gate over an artifact object whose entry symbol is known.
///
/// The entry is checked **first**, before the structural gate: an object
/// whose entry is missing or undefined is refused for that reason, rather
/// than for whatever else happens to be wrong with it, because "there is no
/// way in" is the defect a caller needs to be told about. Then
/// [`verify_standalone_object`] runs over the whole file.
pub fn verify_artifact_object(obj: &[u8], entry_symbol: &str) -> Result<(), String> {
    let secs = elf_sections(obj)?;
    let syms = elf_symbols(obj, &secs)?;
    let entry = syms
        .iter()
        .find(|s| s.name == entry_symbol)
        .ok_or_else(|| format!("artifact object does not define its entry symbol `{entry_symbol}`"))?;
    if entry.shndx == 0 {
        return Err(format!(
            "artifact entry symbol `{entry_symbol}` is undefined — the object has no entry point"
        ));
    }
    verify_standalone_object(obj)?;
    Ok(())
}

/// Checks 4 and 5 of [`verify_standalone_object`], split out so both gates
/// share one implementation.
fn verify_object_relocations(
    obj: &[u8],
    secs: &[ElfSection],
    syms: &[ElfSymbol],
) -> Result<(), String> {
    for sec in secs {
        if sec.sh_type != SHT_RELA || sec.info as usize >= secs.len() {
            continue; // not SHT_RELA, or its target index is out of range
        }
        let target = &secs[sec.info as usize];
        if target.flags & SHF_ALLOC == 0 || target.sh_type == SHT_NOBITS {
            continue;
        }
        let rela_end = sec.offset.checked_add(sec.size).ok_or("overflow")?;
        if rela_end > obj.len() {
            return Err(format!("ELF `.rela.{}` out of bounds", target.name));
        }
        for k in 0..sec.size / 24 {
            let e = &obj[sec.offset + k * 24..sec.offset + (k + 1) * 24];
            let r_offset = u64le(e, 0);
            let r_info = u64le(e, 8);
            let sym_idx = (r_info >> 32) as usize;
            let rtype = r_info & 0xffff_ffff;
            let width = x86_64_reloc_width(rtype);
            let field_end = r_offset
                .checked_add(width as u64)
                .ok_or("relocation offset overflow")?;
            if field_end > target.size as u64 {
                return Err(format!(
                    "relocation at +{r_offset} in `.{}` is {} bytes wide and runs off the end of the section (size {})",
                    target.name, width, target.size
                ));
            }
            let sym = syms
                .get(sym_idx)
                .ok_or_else(|| format!("relocation in `.{}` names symbol index {sym_idx}, which does not exist", target.name))?;
            if sym.shndx == 0 {
                return Err(format!(
                    "relocation at +{r_offset} in `.{}` targets undefined symbol `{}`",
                    target.name, sym.name
                ));
            }
        }
    }
    Ok(())
}

/// Check 5 of [`verify_standalone_object`].
fn verify_object_sections(obj: &[u8], secs: &[ElfSection]) -> Result<(), String> {
    for sec in secs {
        if sec.flags & SHF_ALLOC == 0 || sec.sh_type == SHT_NOBITS {
            continue;
        }
        let end = sec.offset.checked_add(sec.size).ok_or("overflow")?;
        if end > obj.len() {
            return Err(format!("allocated section `{}` runs past the end of the object", sec.name));
        }
    }
    Ok(())
}

/// Section sizes of an emitted object, in section-table order.
///
/// The artifact-size breakdown a build report needs, read from the bytes
/// rather than tracked in parallel (where it could drift). Section-table
/// order is the emitter's own order, so the table is stable across runs.
pub fn artifact_section_sizes(obj: &[u8]) -> Result<Vec<(String, u64)>, String> {
    let secs = elf_sections(obj)?;
    Ok(secs
        .iter()
        .filter(|s| !s.name.is_empty())
        .map(|s| (s.name.clone(), s.size as u64))
        .collect())
}

/// C4 frame-fact check over an artifact's machine maps.
///
/// A stack map is only meaningful if the locations it names are inside the
/// frame it describes: a GC reference at or beyond `frame_size` is a map
/// that points at someone else's memory, and a spill slot outside the frame
/// is the same defect with a different name. Register numbers are checked
/// against the x86-64 general-register file, which is what this backend
/// lowers to. The check is a reader over the manifest, so it runs on the
/// artifact a loader is about to trust, not on the compiler's intentions.
pub fn verify_c4_frame_facts(
    stack_maps: &[crate::artifact::format::StackMap],
    unwind: &crate::artifact::format::ArtifactUnwindInfo,
) -> Result<(), String> {
    use crate::artifact::format::GcRefLocation;
    /// x86-64 general-purpose registers: the machine file this backend
    /// lowers to. A map naming a higher number is not a location.
    const X86_64_GPRS: u32 = 16;

    for (i, map) in stack_maps.iter().enumerate() {
        for loc in &map.live_gc_refs {
            match loc {
                GcRefLocation::Register(r) => {
                    if *r >= X86_64_GPRS {
                        return Err(format!(
                            "stack map {i} names GC reference in register {r}, which is not an x86-64 general register"
                        ));
                    }
                }
                GcRefLocation::StackSlot(off) => {
                    if unwind.frame_size == 0 || *off < 0 || *off as u32 >= unwind.frame_size {
                        return Err(format!(
                            "stack map {i} names GC reference at frame offset {off}, outside the {}-byte frame",
                            unwind.frame_size
                        ));
                    }
                }
            }
        }
    }
    for (value, slot) in &unwind.spill_map {
        if unwind.frame_size == 0 || *slot >= unwind.frame_size {
            return Err(format!(
                "spill map puts value {value} at frame offset {slot}, outside the {}-byte frame",
                unwind.frame_size
            ));
        }
    }
    for off in &unwind.gc_ref_offsets {
        if unwind.frame_size == 0 || *off >= unwind.frame_size {
            return Err(format!(
                "unwind info records a GC reference at frame offset {off}, outside the {}-byte frame",
                unwind.frame_size
            ));
        }
    }
    Ok(())
}
/// Structural facts about an ELF64 image, read the way `readelf` reads them.
///
/// Used by the artifact tests to prove the emitted file really is a
/// standalone executable (and not, say, a relocatable object or a core
/// dump) without shelling out to binutils.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ElfImageInfo {
    /// `e_type`: 1 = relocatable object, 2 = shared/PIE, 3 = plain EXEC.
    pub e_type: u16,
    /// `e_machine`: 62 = x86-64.
    pub e_machine: u16,
    /// `e_entry`, or 0 for a relocatable object.
    pub entry: u64,
    /// Number of `PT_LOAD` program headers.
    pub load_segments: usize,
    /// Total size of the file.
    pub file_size: usize,
}

/// Read the ELF64 header and program-header table of `bytes`.
pub fn elf_image_info(bytes: &[u8]) -> Result<ElfImageInfo, String> {
    if bytes.len() < 64 || &bytes[0..4] != b"\x7fELF" {
        return Err("not an ELF file".into());
    }
    if bytes[4] != 2 {
        return Err("not ELF64".into());
    }
    let phoff = u64le(bytes, 0x20) as usize;
    let phentsize = u16le(bytes, 0x36) as usize;
    let phnum = u16le(bytes, 0x38) as usize;
    let mut load_segments = 0usize;
    if phoff != 0 && phnum != 0 && phentsize >= 56 {
        let end = phoff
            .checked_add(phnum.checked_mul(phentsize).ok_or("overflow")?)
            .ok_or("overflow")?;
        if end > bytes.len() {
            return Err("ELF program header table out of bounds".into());
        }
        for i in 0..phnum {
            let p = &bytes[phoff + i * phentsize..phoff + (i + 1) * phentsize];
            if u32le(p, 0) == 1 {
                load_segments += 1;
            }
        }
    }
    Ok(ElfImageInfo {
        e_type: u16le(bytes, 0x10),
        e_machine: u16le(bytes, 0x12),
        entry: u64le(bytes, 0x18),
        load_segments,
        file_size: bytes.len(),
    })
}

/// The shared libraries a linked ELF64 image declares as dependencies
/// (`DT_NEEDED` in `.dynamic`, named via `.dynstr`).
///
/// This is the evidence that a standalone Metal artifact is genuinely
/// standalone: the deployed image must depend on the C runtime alone. A
/// `libLLVM*` entry here would mean a compiler was linked into something
/// that is supposed to run without one.
pub fn elf_needed_libraries(bytes: &[u8]) -> Result<Vec<String>, String> {
    let dyn_sec = find_section(bytes, ".dynamic")?;
    let str_sec = find_section(bytes, ".dynstr")?;
    let dynstr = &bytes[str_sec.0..str_sec.0 + str_sec.1];
    let mut out: Vec<String> = Vec::new();
    let mut off = dyn_sec.0;
    let end = dyn_sec.0 + dyn_sec.1;
    // Each Elf64_Dyn is (i64 tag, i64 val); DT_NEEDED == 1, DT_NULL == 0.
    while off + 16 <= end {
        let tag = i64le(bytes, off);
        let val = i64le(bytes, off + 8);
        off += 16;
        if tag == 0 {
            break;
        }
        if tag != 1 || val < 0 || val as usize >= dynstr.len() {
            continue;
        }
        let rest = &dynstr[val as usize..];
        let stop = rest.iter().position(|&c| c == 0).unwrap_or(rest.len());
        let name = String::from_utf8_lossy(&rest[..stop]).into_owned();
        if !name.is_empty() && !out.iter().any(|s| s == &name) {
            out.push(name);
        }
    }
    out.sort();
    Ok(out)
}

/// Locate a section by name, returning `(offset, size)` of its bytes.
fn find_section(bytes: &[u8], want: &str) -> Result<(usize, usize), String> {
    if bytes.len() < 64 || &bytes[0..4] != b"\x7fELF" || bytes[4] != 2 {
        return Err("not an ELF64 file".into());
    }
    let shoff = u64le(bytes, 0x28) as usize;
    let shentsize = u16le(bytes, 0x3a) as usize;
    let shnum = u16le(bytes, 0x3c) as usize;
    let shstrndx = u16le(bytes, 0x3e) as usize;
    if shoff == 0 || shnum == 0 || shstrndx >= shnum || shentsize < 64 {
        return Err("ELF has no usable section headers".into());
    }
    let table_end = shoff
        .checked_add(shnum.checked_mul(shentsize).ok_or("overflow")?)
        .ok_or("overflow")?;
    if table_end > bytes.len() {
        return Err("ELF section table out of bounds".into());
    }
    let sh = |i: usize| &bytes[shoff + i * shentsize..shoff + (i + 1) * shentsize];
    let shstr = sh(shstrndx);
    let names_off = u64le(shstr, 0x18) as usize;
    let names_len = u64le(shstr, 0x20) as usize;
    let names_end = names_off.checked_add(names_len).ok_or("overflow")?;
    if names_end > bytes.len() {
        return Err("ELF shstrtab out of bounds".into());
    }
    let names = &bytes[names_off..names_end];
    for i in 0..shnum {
        let noff = u32le(sh(i), 0) as usize;
        let Some(rest) = names.get(noff..) else { continue };
        let stop = rest.iter().position(|&c| c == 0).unwrap_or(rest.len());
        if &rest[..stop] == want.as_bytes() {
            let off = u64le(sh(i), 0x18) as usize;
            let size = u64le(sh(i), 0x20) as usize;
            let sec_end = off.checked_add(size).ok_or("overflow")?;
            if sec_end > bytes.len() {
                return Err(format!("ELF section `{want}` out of bounds"));
            }
            return Ok((off, size));
        }
    }
    Err(format!("ELF has no `{want}` section"))
}

/// Little-endian `i64` at `off`.
fn i64le(b: &[u8], off: usize) -> i64 {
    i64::from_le_bytes([
        b[off], b[off + 1], b[off + 2], b[off + 3], b[off + 4], b[off + 5], b[off + 6], b[off + 7],
    ])
}

/// Extract relocations from an ELF64 object's `.rela.text` section
/// (R_X86_64_PLT32/R_X86_64_PC32 call sites), so callers can patch calls to
/// runtime symbols (e.g. `jx_safepoint`) before executing the code.
pub fn extract_text_relocations(obj: &[u8]) -> Result<Vec<ElfRelocation>, String> {
    if obj.len() < 64 || &obj[0..4] != b"\x7fELF" || obj[4] != 2 {
        return Err("not an ELF64 file".into());
    }
    let shoff = u64le(obj, 0x28) as usize;
    let shentsize = u16le(obj, 0x3a) as usize;
    let shnum = u16le(obj, 0x3c) as usize;
    let shstrndx = u16le(obj, 0x3e) as usize;
    if shoff == 0 || shnum == 0 || shstrndx >= shnum || shentsize < 64 {
        return Err("ELF has no usable section headers".into());
    }
    let table_end = shoff
        .checked_add(shnum.checked_mul(shentsize).ok_or("overflow")?)
        .ok_or("overflow")?;
    if table_end > obj.len() {
        return Err("ELF section table out of bounds".into());
    }
    let sh = |i: usize| &obj[shoff + i * shentsize..shoff + (i + 1) * shentsize];
    let shstr = sh(shstrndx);
    let names = &obj[u64le(shstr, 0x18) as usize..u64le(shstr, 0x18) as usize + u64le(shstr, 0x20) as usize];
    let sec_name = |i: usize| -> String {
        let noff = u32le(sh(i), 0) as usize;
        let Some(rest) = names.get(noff..) else { return String::new() };
        let end = rest.iter().position(|&c| c == 0).unwrap_or(rest.len());
        String::from_utf8_lossy(&rest[..end]).into_owned()
    };

    // Find .rela.text and its linked symtab/strtab.
    let mut rela: Option<(usize, usize, usize)> = None; // (offset, size, sh_link)
    let mut symtab: Option<(usize, usize, usize)> = None;
    for i in 0..shnum {
        match sec_name(i).as_str() {
            ".rela.text" => rela = Some((u64le(sh(i), 0x18) as usize, u64le(sh(i), 0x20) as usize, u16le(sh(i), 0x28) as usize)),
            ".symtab" => symtab = Some((u64le(sh(i), 0x18) as usize, u64le(sh(i), 0x20) as usize, u16le(sh(i), 0x28) as usize)),
            _ => {}
        }
    }
    let Some((roff, rlen, rlink)) = rela else { return Ok(Vec::new()) };
    let Some((soff, slen, slink)) = symtab else { return Ok(Vec::new()) };
    if rlink >= shnum || slink >= shnum {
        return Err("ELF link out of bounds".into());
    }
    let strs = sh(slink);
    let strtab = &obj[u64le(strs, 0x18) as usize..u64le(strs, 0x18) as usize + u64le(strs, 0x20) as usize];
    let _ = rlink;

    let rend = roff.checked_add(rlen).ok_or("overflow")?;
    let send = soff.checked_add(slen).ok_or("overflow")?;
    if rend > obj.len() || send > obj.len() {
        return Err("ELF reloc/symtab out of bounds".into());
    }
    let mut out = Vec::new();
    let n = rlen / 24;
    for i in 0..n {
        let e = &obj[roff + i * 24..roff + (i + 1) * 24];
        let r_offset = u64le(e, 0);
        let r_info = u64le(e, 8);
        let r_addend = u64le(e, 16) as i64;
        let sym_idx = (r_info >> 32) as usize;
        let sym = &obj[soff + sym_idx * 24..soff + (sym_idx + 1) * 24];
        let name_off = u32le(sym, 0) as usize;
        let Some(rest) = strtab.get(name_off..) else { continue };
        let end = rest.iter().position(|&c| c == 0).unwrap_or(rest.len());
        let name = String::from_utf8_lossy(&rest[..end]).into_owned();
        if !name.is_empty() {
            out.push(ElfRelocation { offset: r_offset, symbol: name, addend: r_addend });
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Tiny static linker for emitted objects: lay out the SHF_ALLOC sections
// (.text, .rodata, …) contiguously in one executable image and apply the
// PC32/PLT32 relocations, so rip-relative references to .rodata constants
// resolve correctly. External (undefined) symbols are returned for the
// caller to patch post-install.
// ---------------------------------------------------------------------------

/// A linked, executable image plus the entry offset and unresolved externals.
#[derive(Debug, Clone)]
pub struct LinkedImage {
    pub image: Vec<u8>,
    /// Offset of the entry symbol within `image`.
    pub entry: u64,
    /// Unresolved external symbols: (offset within image of the rel32 field,
    /// symbol name) — patch these after install (W^X) with the real target.
    pub externals: Vec<ElfRelocation>,
}

const SHT_NOBITS: u32 = 8;
const SHF_ALLOC: u64 = 0x2;
/// `SHT_RELA`: a section of `Elf64_Rela` entries.
const SHT_RELA: u32 = 4;
const R_X86_64_PC32: u64 = 2;
const R_X86_64_PLT32: u64 = 4;

/// Link an ELF64 relocatable object into a single executable image.
pub fn link_text_image(obj: &[u8], entry_symbol: &str) -> Result<LinkedImage, String> {
    if obj.len() < 64 || &obj[0..4] != b"\x7fELF" || obj[4] != 2 {
        return Err("not an ELF64 file".into());
    }
    let shoff = u64le(obj, 0x28) as usize;
    let shentsize = u16le(obj, 0x3a) as usize;
    let shnum = u16le(obj, 0x3c) as usize;
    let shstrndx = u16le(obj, 0x3e) as usize;
    if shoff == 0 || shnum == 0 || shstrndx >= shnum || shentsize < 64 {
        return Err("ELF has no usable section headers".into());
    }
    let table_end = shoff
        .checked_add(shnum.checked_mul(shentsize).ok_or("overflow")?)
        .ok_or("overflow")?;
    if table_end > obj.len() {
        return Err("ELF section table out of bounds".into());
    }
    let sh = |i: usize| &obj[shoff + i * shentsize..shoff + (i + 1) * shentsize];
    let shstr = sh(shstrndx);
    let names = &obj[u64le(shstr, 0x18) as usize..u64le(shstr, 0x18) as usize + u64le(shstr, 0x20) as usize];
    let sec_name = |i: usize| -> String {
        let noff = u32le(sh(i), 0) as usize;
        let Some(rest) = names.get(noff..) else { return String::new() };
        let end = rest.iter().position(|&c| c == 0).unwrap_or(rest.len());
        String::from_utf8_lossy(&rest[..end]).into_owned()
    };

    // 1. Collect SHF_ALLOC sections and lay them out.
    let mut image: Vec<u8> = Vec::new();
    let mut image_off = vec![0u64; shnum];
    for i in 0..shnum {
        let flags = u64le(sh(i), 8);
        let ty = u32le(sh(i), 4);
        let size = u64le(sh(i), 0x20) as usize;
        if flags & SHF_ALLOC == 0 {
            continue;
        }
        let align = u64le(sh(i), 0x30).max(1).min(64) as usize;
        let off = (image.len() + align - 1) & !(align - 1);
        image.resize(off, 0);
        image_off[i] = off as u64;
        if ty != SHT_NOBITS {
            let start = u64le(sh(i), 0x18) as usize;
            let end = start.checked_add(size).ok_or("overflow")?;
            if end > obj.len() {
                return Err("ELF section out of bounds".into());
            }
            image.extend_from_slice(&obj[start..end]);
        } else {
            image.resize(off + size, 0);
        }
    }

    // 2. Resolve symbols to image offsets.
    let mut symtab: Option<(usize, usize, usize)> = None;
    for i in 0..shnum {
        if sec_name(i) == ".symtab" {
            symtab = Some((u64le(sh(i), 0x18) as usize, u64le(sh(i), 0x20) as usize, u16le(sh(i), 0x28) as usize));
        }
    }
    let (soff, slen, slink) = symtab.ok_or("no .symtab")?;
    if slink >= shnum {
        return Err("symtab link out of bounds".into());
    }
    let strs = sh(slink);
    let strtab = &obj[u64le(strs, 0x18) as usize..u64le(strs, 0x18) as usize + u64le(strs, 0x20) as usize];
    let sym_image_off = |idx: usize| -> Result<Option<(u64, String)>, String> {
        if idx == 0 {
            return Ok(None);
        }
        let e = &obj[soff + idx * 24..soff + (idx + 1) * 24];
        let shndx = u16le(e, 6) as usize;
        let value = u64le(e, 8);
        let name_off = u32le(e, 0) as usize;
        let Some(rest) = strtab.get(name_off..) else { return Ok(None) };
        let end = rest.iter().position(|&c| c == 0).unwrap_or(rest.len());
        let name = String::from_utf8_lossy(&rest[..end]).into_owned();
        if shndx == 0 {
            return Ok(Some((u64::MAX, name))); // undefined → external
        }
        if shndx >= shnum {
            return Err("symbol section out of bounds".into());
        }
        Ok(Some((image_off[shndx] + value, name)))
    };

    // 3. Apply relocations from every RELA section targeting an alloc section.
    let mut externals = Vec::new();
    let mut entry = None;
    for i in 0..shnum {
        if u32le(sh(i), 4) != 4 {
            continue; // SHT_RELA
        }
        let target = u16le(sh(i), 0x2c) as usize; // sh_info = target section
        if target >= shnum || u64le(sh(target), 8) & SHF_ALLOC == 0 {
            continue;
        }
        let roff = u64le(sh(i), 0x18) as usize;
        let rlen = u64le(sh(i), 0x20) as usize;
        let rend = roff.checked_add(rlen).ok_or("overflow")?;
        if rend > obj.len() {
            return Err("ELF rela out of bounds".into());
        }
        let base = image_off[target];
        let n = rlen / 24;
        for k in 0..n {
            let e = &obj[roff + k * 24..roff + (k + 1) * 24];
            let r_offset = u64le(e, 0);
            let r_info = u64le(e, 8);
            let r_addend = u64le(e, 16) as i64;
            let sym_idx = (r_info >> 32) as usize;
            let rtype = r_info & 0xffffffff;
            if rtype != R_X86_64_PC32 && rtype != R_X86_64_PLT32 {
                return Err(format!("unsupported alloc-section ELF relocation type {rtype}"));
            }
            let Some((s_off, name)) = sym_image_off(sym_idx)? else { continue };
            let p = base + r_offset; // image-relative position of the rel32 field
            let pos = p as usize;
            if pos + 4 > image.len() {
                return Err("relocation out of image bounds".into());
            }
            if s_off == u64::MAX {
                // External symbol: record for post-install patching.
                externals.push(ElfRelocation { offset: p, symbol: name, addend: r_addend });
                image[pos..pos + 4].copy_from_slice(&0i32.to_le_bytes());
            } else {
                // R_X86_64_PC32/PLT32: disp32 = S + A - P (the addend already
                // carries the -4; the CPU's rip-relative EA is P+4+disp).
                let rel = (s_off as i64 + r_addend) - (p as i64);
                let rel32 = i32::try_from(rel).map_err(|_| "relocation overflow".to_string())?;
                image[pos..pos + 4].copy_from_slice(&rel32.to_le_bytes());
            }
        }
    }

    // 4. Entry symbol.
    let send = soff.checked_add(slen).ok_or("overflow")?;
    if send > obj.len() {
        return Err("symtab out of bounds".into());
    }
    let n = slen / 24;
    for k in 0..n {
        let e = &obj[soff + k * 24..soff + (k + 1) * 24];
        let name_off = u32le(e, 0) as usize;
        let Some(rest) = strtab.get(name_off..) else { continue };
        let end = rest.iter().position(|&c| c == 0).unwrap_or(rest.len());
        if &rest[..end] == entry_symbol.as_bytes() {
            let shndx = u16le(e, 6) as usize;
            // An ELF symbol can name SHN_UNDEF, SHN_ABS (0xfff1), or a
            // processor/reserved index. None denotes an image section.
            // Reject it rather than indexing our finite section table.
            if shndx == 0 || shndx >= image_off.len() {
                continue;
            }
            entry = Some(image_off[shndx] + u64le(e, 8));
            break;
        }
    }
    let entry = entry.ok_or_else(|| format!("entry symbol {entry_symbol} not found"))?;

    Ok(LinkedImage { image, entry, externals })
}

/// Relocation entry for object emission.
#[derive(Debug, Clone)]
pub struct ObjectRelocation {
    /// Offset in the code section
    pub offset: u32,
    /// Relocation type (target-specific)
    pub kind: u32,
    /// Symbol name or index
    pub symbol: String,
    /// Addend
    pub addend: i64,
}

/// Convert MSSA relocation to object relocation.
pub fn mssa_reloc_to_object(reloc: &Relocation, func_offset: u32) -> ObjectRelocation {
    let kind = match reloc.kind {
        RelocKind::CodeRelative => 1,
        RelocKind::DataRelative => 2,
        RelocKind::Absolute => 3,
    };

    let symbol = match &reloc.target {
        RelocTarget::Function(fid) => format!("func_{}", fid.0),
        RelocTarget::Constant(cid) => format!("const_{}", cid.0),
        RelocTarget::GlobalSymbol(name) => name.clone(),
        RelocTarget::External(name) => name.clone(),
    };

    ObjectRelocation {
        offset: func_offset + reloc.offset,
        kind,
        symbol,
        addend: 0,
    }
}

/// Emit DWARF unwind info (CIE/FDE) for a function.
pub fn emit_unwind_info(
    _target_machine: &TargetMachine,
    _module: &Module,
    _func_id: FuncId,
    _frame_size: u32,
    _spill_slots: &[SpillSlot],
    _gc_ref_offsets: &[u32],
) -> Result<Vec<u8>, String> {
    // This would generate .eh_frame or .debug_frame sections
    // For now, return empty
    Ok(Vec::new())
}

#[cfg(test)]
mod tests {
    use super::*;
    use inkwell::context::Context;

    #[test]
    fn test_emit_object() {
        let context = Context::create();
        let module = context.create_module("test_emit");

        let i32_type = context.i32_type();
        let fn_type = i32_type.fn_type(&[i32_type.into()], false);
        let func = module.add_function("test_func", fn_type, None);
        let entry = context.append_basic_block(func, "entry");
        let builder = context.create_builder();
        builder.position_at_end(entry);
        let param = func.get_nth_param(0).unwrap().into_int_value();
        let result = builder.build_int_add(param, i32_type.const_int(1, false), "add").unwrap();
        builder.build_return(Some(&result)).unwrap();

        let target_triple = TargetMachine::get_default_triple();
        let target_triple = target_triple.as_str().to_str().unwrap().to_string();
        let emitter = LlvmEmitter::new(&target_triple).unwrap();

        let result = emitter.emit(&module);
        assert!(result.is_ok());

        let obj = result.unwrap();
        assert!(!obj.code.is_empty());
    }

    #[test]
    fn test_emit_to_file() {
        let context = Context::create();
        let module = context.create_module("test_emit_file");

        let i32_type = context.i32_type();
        let fn_type = i32_type.fn_type(&[i32_type.into()], false);
        let func = module.add_function("test_func", fn_type, None);
        let entry = context.append_basic_block(func, "entry");
        let builder = context.create_builder();
        builder.position_at_end(entry);
        let param = func.get_nth_param(0).unwrap().into_int_value();
        let result = builder.build_int_add(param, i32_type.const_int(1, false), "add").unwrap();
        builder.build_return(Some(&result)).unwrap();

        let target_triple = TargetMachine::get_default_triple();
        let target_triple = target_triple.as_str().to_str().unwrap().to_string();
        let emitter = LlvmEmitter::new(&target_triple).unwrap();

        let temp_dir = std::env::temp_dir();
        let output_path = temp_dir.join("test_emit.o");
        let result = emitter.emit_to_file(&module, &output_path);
        assert!(result.is_ok());

        // Clean up
        let _ = std::fs::remove_file(output_path);
    }

    #[test]
    fn test_reloc_conversion() {
        let reloc = Relocation {
            offset: 100,
            kind: RelocKind::CodeRelative,
            target: RelocTarget::Function(FuncId(42)),
        };

        let obj_reloc = mssa_reloc_to_object(&reloc, 0x1000);
        assert_eq!(obj_reloc.offset, 0x1000 + 100);
        assert_eq!(obj_reloc.kind, 1);
        assert_eq!(obj_reloc.symbol, "func_42");
    }

    #[test]
    fn test_emitted_object_structure() {
        let obj = EmittedObject {
            code: vec![0x48, 0x89, 0xc7],
            relocations: vec![],
            stack_maps: vec![],
            unwind_info: UnwindInfo {
                func_id: FuncId(1),
                frame_size: 32,
                spill_map: HashMap::new(),
                gc_ref_offsets: vec![8, 16],
                continuation_links: vec![],
            },
        };

        assert_eq!(obj.code.len(), 3);
        assert_eq!(obj.unwind_info.frame_size, 32);
        assert_eq!(obj.unwind_info.gc_ref_offsets.len(), 2);
    }

    /// The extern gate, exercised against a real emitted object rather than a
    /// hand-built one: a call to a runtime helper that nothing defines has to
    /// show up as an undefined symbol. If it did not, the artifact path would
    /// happily link a jump to an address no code occupies — the exact failure
    /// the gate exists to prevent.
    #[test]
    fn undefined_runtime_symbols_are_visible_in_the_emitted_object() {
        let context = Context::create();
        let module = context.create_module("extern_gate");
        let i64_type = context.i64_type();

        // A runtime helper the guest calls and nothing defines.
        let callee = module.add_function(
            "jx_rt_concat",
            i64_type.fn_type(&[i64_type.into()], false),
            None,
        );
        let func = module.add_function("jx_func_0", i64_type.fn_type(&[], false), None);
        let entry = context.append_basic_block(func, "entry");
        let builder = context.create_builder();
        builder.position_at_end(entry);
        let site = builder
            .build_call(callee, &[i64_type.const_int(0, false).into()], "concat")
            .unwrap();
        let ret = match site.try_as_basic_value() {
            inkwell::values::ValueKind::Basic(v) => v.into_int_value(),
            _ => panic!("the declared helper returns a value"),
        };
        builder.build_return(Some(&ret)).unwrap();

        let triple = TargetMachine::get_default_triple();
        let triple = triple.as_str().to_str().unwrap().to_string();
        let emitter = LlvmEmitter::new(&triple).unwrap();
        let obj = emitter.emit(&module).unwrap();

        let syms = extract_undefined_symbols(&obj.code)
            .expect("the emitted object is a well-formed ELF64 file");
        assert!(
            syms.iter().any(|s| s == "jx_rt_concat"),
            "the extern gate must see unresolved runtime symbols, got {syms:?}"
        );
    }

    /// A standalone-artifact module whose only import is a **family member**
    /// the support TU defines as a weak decliner merges, verifies, and ships.
    ///
    /// This is the emit-side half of the family's standalone closure: before
    /// the decliners landed in [`runtime_support_source`], this module was
    /// refused — `attach_runtime_support` skipped the merge and
    /// [`verify_standalone_object`] named `jx_rt_call` — so a program
    /// referencing the indirect-call row could not produce an artifact at all.
    /// The decliner is what closes the gap, and it must stay a *decliner*:
    /// defined, weak, and tiny, so the merged object imports nothing to
    /// satisfy it.
    #[test]
    fn a_family_member_import_merges_into_a_self_contained_object() {
        let context = Context::create();
        let module = context.create_module(STANDALONE_ARTIFACT_MODULE);
        let i64_type = context.i64_type();

        // `i64 jx_rt_call(ptr)` — the row exactly as the lowering declares it.
        let callee = module.add_function(
            "jx_rt_call",
            i64_type.fn_type(
                &[context
                    .ptr_type(inkwell::AddressSpace::default())
                    .into()],
                false,
            ),
            None,
        );
        let func = module.add_function("jx_func_0", i64_type.fn_type(&[], false), None);
        let entry = context.append_basic_block(func, "entry");
        let builder = context.create_builder();
        builder.position_at_end(entry);
        let site = builder
            .build_call(
                callee,
                &[context
                    .ptr_type(inkwell::AddressSpace::default())
                    .const_null()
                    .into()],
                "call",
            )
            .unwrap();
        let ret = match site.try_as_basic_value() {
            inkwell::values::ValueKind::Basic(v) => v.into_int_value(),
            _ => panic!("the declared helper returns a value"),
        };
        builder.build_return(Some(&ret)).unwrap();

        let triple = TargetMachine::get_default_triple();
        let triple = triple.as_str().to_str().unwrap().to_string();
        let emitter = LlvmEmitter::new(&triple).unwrap();
        let obj = emitter
            .emit(&module)
            .expect("a family member is in the support list, so the merge must satisfy it");

        // Self-contained: the merge left nothing undefined, which is exactly
        // what the emit-time gate checks before the object leaves here.
        let undefined = extract_undefined_symbols(&obj.code)
            .expect("the merged object is a well-formed ELF64 file");
        assert!(
            undefined.is_empty(),
            "the merged object still imports {undefined:?}"
        );

        // The decliner is in there: defined, and tiny — three returns and
        // nothing else, which is what keeps the object freestanding.
        let secs = elf_sections(&obj.code).expect("the merged object is an ELF64 file");
        let syms = elf_symbols(&obj.code, &secs).expect("the merged object has a symbol table");
        let call = syms
            .iter()
            .find(|s| s.name == "jx_rt_call")
            .expect("the merged object defines jx_rt_call");
        assert!(call.shndx != 0, "jx_rt_call must be defined, not imported");
        assert!(
            call.size <= 16,
            "a decliner is a return, not an implementation: {} bytes",
            call.size
        );
    }

    /// An import **outside** the support list is still refused, even next to
    /// one that is inside it.
    ///
    /// The gate is what makes the decliner a fallback rather than a licence:
    /// `attach_runtime_support` merges only when *every* import is in
    /// [`RUNTIME_SUPPORT_SYMBOLS`], so one unknown symbol keeps the whole
    /// object unmerged and [`verify_standalone_object`] refuses it, naming the
    /// symbol the operator has to act on.
    #[test]
    fn an_import_outside_the_support_list_is_still_refused() {
        let context = Context::create();
        let module = context.create_module(STANDALONE_ARTIFACT_MODULE);
        let i64_type = context.i64_type();
        let ptr_ty = context.ptr_type(inkwell::AddressSpace::default());

        // One listed family member and one symbol nothing defines.
        let listed = module.add_function("jx_rt_call", i64_type.fn_type(&[ptr_ty.into()], false), None);
        let unlisted = module.add_function(
            "jx_rt_concat",
            i64_type.fn_type(&[ptr_ty.into()], false),
            None,
        );
        let func = module.add_function("jx_func_0", i64_type.fn_type(&[], false), None);
        let entry = context.append_basic_block(func, "entry");
        let builder = context.create_builder();
        builder.position_at_end(entry);
        let a = match builder
            .build_call(listed, &[ptr_ty.const_null().into()], "call")
            .unwrap()
            .try_as_basic_value()
        {
            inkwell::values::ValueKind::Basic(v) => v.into_int_value(),
            _ => panic!("the listed helper returns a value"),
        };
        let b = match builder
            .build_call(unlisted, &[ptr_ty.const_null().into()], "concat")
            .unwrap()
            .try_as_basic_value()
        {
            inkwell::values::ValueKind::Basic(v) => v.into_int_value(),
            _ => panic!("the unlisted helper returns a value"),
        };
        let sum = builder.build_int_add(a, b, "sum").unwrap();
        builder.build_return(Some(&sum)).unwrap();

        let triple = TargetMachine::get_default_triple();
        let triple = triple.as_str().to_str().unwrap().to_string();
        let emitter = LlvmEmitter::new(&triple).unwrap();
        let err = emitter
            .emit(&module)
            .expect_err("an import outside the support list must be refused");
        assert!(
            err.contains("unresolved runtime symbols"),
            "the refusal must name the gate, got: {err}"
        );
        assert!(
            err.contains("jx_rt_concat"),
            "the refusal must name the unlisted symbol, got: {err}"
        );
    }

    // ---- synthetic ELF64 images ------------------------------------------
    //
    // The readers must fail closed on inputs the real emitter never produces,
    // so these tests build ELF64 images byte by byte.

    fn w16(b: &mut [u8], off: usize, v: u16) {
        b[off..off + 2].copy_from_slice(&v.to_le_bytes());
    }
    fn w32(b: &mut [u8], off: usize, v: u32) {
        b[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }
    fn w64(b: &mut [u8], off: usize, v: u64) {
        b[off..off + 8].copy_from_slice(&v.to_le_bytes());
    }

    /// A section payload plus the header fields the readers consult.
    struct Sec {
        name: &'static str,
        sh_type: u32,
        link: u32,
        entsize: u64,
        data: Vec<u8>,
    }

    fn sec(name: &'static str, sh_type: u32, data: Vec<u8>) -> Sec {
        Sec { name, sh_type, link: 0, entsize: 0, data }
    }

    /// Lay `secs` out after a 64-byte ELF64 header, append a section-name
    /// string table, and write the section header table. `SHT_SYMTAB`
    /// sections get their `sh_link` pointed at the string table, the way a
    /// real assembler would.
    fn elf64_with(secs: &[Sec]) -> Vec<u8> {
        let mut out = vec![0u8; 64];
        let mut placed: Vec<(usize, usize)> = Vec::new();
        for s in secs {
            while out.len() % 8 != 0 {
                out.push(0);
            }
            placed.push((out.len(), s.data.len()));
            out.extend_from_slice(&s.data);
        }
        while out.len() % 8 != 0 {
            out.push(0);
        }
        let shstr_off = out.len();
        let mut shstr: Vec<u8> = vec![0];
        let mut name_off: Vec<usize> = Vec::new();
        for s in secs {
            name_off.push(shstr.len());
            shstr.extend_from_slice(s.name.as_bytes());
            shstr.push(0);
        }
        let shstrtab_name = shstr.len();
        shstr.extend_from_slice(b".shstrtab\0");
        let shstr_size = shstr.len();
        out.extend_from_slice(&shstr);

        while out.len() % 8 != 0 {
            out.push(0);
        }
        let shoff = out.len();
        // Section indices: 0 is the null section, 1..=n are `secs`, and the
        // generated string table is last.
        let strtab_idx = secs
            .iter()
            .position(|s| s.sh_type == 3)
            .map(|i| i + 1)
            .unwrap_or(0);
        out.extend_from_slice(&[0u8; 64]);
        for (i, s) in secs.iter().enumerate() {
            let mut sh = [0u8; 64];
            w32(&mut sh, 0, name_off[i] as u32);
            w32(&mut sh, 4, s.sh_type);
            w64(&mut sh, 0x18, placed[i].0 as u64);
            w64(&mut sh, 0x20, placed[i].1 as u64);
            let link = if s.sh_type == 2 { strtab_idx as u32 } else { s.link };
            w32(&mut sh, 0x28, link);
            w64(&mut sh, 0x38, s.entsize);
            out.extend_from_slice(&sh);
        }
        let mut sh = [0u8; 64];
        w32(&mut sh, 0, shstrtab_name as u32);
        w32(&mut sh, 4, 3); // SHT_STRTAB
        w64(&mut sh, 0x18, shstr_off as u64);
        w64(&mut sh, 0x20, shstr_size as u64);
        out.extend_from_slice(&sh);

        out[0..4].copy_from_slice(b"\x7fELF");
        out[4] = 2; // ELFCLASS64
        out[5] = 1; // ELFDATA2LSB
        out[6] = 1; // EV_CURRENT
        w16(&mut out, 0x10, 1); // e_type = ET_REL
        w16(&mut out, 0x12, 62); // e_machine = EM_X86_64
        w32(&mut out, 0x14, 1); // e_version
        w64(&mut out, 0x28, shoff as u64); // e_shoff
        w16(&mut out, 0x34, 64); // e_ehsize
        w16(&mut out, 0x3a, 64); // e_shentsize
        w16(&mut out, 0x3c, (secs.len() + 2) as u16); // e_shnum
        w16(&mut out, 0x3e, (secs.len() + 1) as u16); // e_shstrndx
        out
    }

    /// A `.symtab`/`.strtab` pair holding exactly one symbol.
    fn symtab_with(name: &str, shndx: u16, value: u64) -> (Sec, Sec) {
        let mut strtab: Vec<u8> = vec![0];
        let name_at = strtab.len();
        strtab.extend_from_slice(name.as_bytes());
        strtab.push(0);
        let mut symtab = vec![0u8; 24]; // the null symbol
        let mut sym = [0u8; 24];
        w32(&mut sym, 0, name_at as u32);
        w16(&mut sym, 6, shndx);
        w64(&mut sym, 8, value);
        symtab.extend_from_slice(&sym);
        let mut s = sec(".symtab", 2, symtab); // SHT_SYMTAB
        s.entsize = 24;
        (s, sec(".strtab", 3, strtab)) // SHT_STRTAB
    }

    #[test]
    fn an_undefined_symbol_is_reported_as_an_import() {
        let (sym, str) = symtab_with("jx_rt_concat", 0, 1);
        let obj = elf64_with(&[sym, str]);
        let syms = extract_undefined_symbols(&obj).expect("well-formed ELF64");
        assert_eq!(syms, vec!["jx_rt_concat".to_string()]);
    }

    #[test]
    fn a_defined_symbol_is_not_an_import() {
        let (sym, str) = symtab_with("jx_func_0", 5, 0);
        let obj = elf64_with(&[sym, str]);
        assert!(extract_undefined_symbols(&obj).unwrap().is_empty());
    }

    #[test]
    fn malformed_objects_fail_closed() {
        // Not an ELF file at all.
        let junk = b"this is not an object file, but it is comfortably longer than sixty-four bytes";
        assert!(extract_undefined_symbols(junk).is_err());

        // A truncated header.
        let mut short = elf64_with(&[]);
        short.truncate(40);
        assert!(extract_undefined_symbols(&short).is_err());

        // A 32-bit ELF is not this reader's format.
        let mut elf32 = elf64_with(&[]);
        elf32[4] = 1;
        assert!(extract_undefined_symbols(&elf32).is_err());

        // A section table that claims to run past the end of the file.
        let mut lying = elf64_with(&[]);
        w64(&mut lying, 0x28, 1 << 20);
        assert!(extract_undefined_symbols(&lying).is_err());
    }

    #[test]
    fn needed_libraries_are_read_from_the_dynamic_section() {
        let mut dynstr: Vec<u8> = vec![0];
        let libc = dynstr.len();
        dynstr.extend_from_slice(b"libc.so.6\0");
        let libm = dynstr.len();
        dynstr.extend_from_slice(b"libm.so.6\0");
        let mut dynamic: Vec<u8> = Vec::new();
        // DT_NEEDED(1) libc, DT_NEEDED(1) libm, DT_NULL(0).
        for (tag, val) in [(1i64, libc as i64), (1, libm as i64), (0, 0)] {
            dynamic.extend_from_slice(&tag.to_le_bytes());
            dynamic.extend_from_slice(&val.to_le_bytes());
        }
        let obj = elf64_with(&[sec(".dynamic", 6, dynamic), sec(".dynstr", 3, dynstr)]);
        let needed = elf_needed_libraries(&obj).expect("well-formed ELF64");
        assert_eq!(needed, vec!["libc.so.6".to_string(), "libm.so.6".to_string()]);
    }
}