//! Shared helpers for the Cranelift-backend acceptance tests.
//!
//! Every shape goes through the SAME pipeline the LLVM backend uses, so the
//! differential tests compare two backends rather than two harnesses:
//!
//! ```text
//! MssaFunction → CraneliftBuilder → CraneliftPipeline (ISA) → CraneliftEmitter
//!              → link_text_image → install_native_variant → call
//! ```
//!
//! Admission and verification happen BEFORE the backend is chosen: the
//! Cranelift IR verifier runs on the built functions, and the C4 machine-map
//! coverage check runs against the MSSA function. Neither is weakened for
//! this backend — a failure declines the unit instead of emitting code.

#![cfg(feature = "cranelift-backend")]

use jx_ir::artifact::cache::ArtifactCache;
use jx_ir::artifact::format::{
    InstalledVariant, NativeVariant, StackMap, TargetFeatures, UnwindInfo,
};
use jx_ir::artifact::install::install_native_variant;
use jx_ir::backend::cranelift::emit::{link_text_image, symbol_sizes, CraneliftEmitter};
use jx_ir::backend::cranelift::pipeline::{CraneliftOptLevel, CraneliftPipeline};
use jx_ir::backend::cranelift::CraneliftBuilder;
use jx_ir::backend::mssa::MssaFunction;
use std::collections::HashMap;

/// A compiled, installed image plus everything the acceptance gates measure.
pub struct Compiled {
    /// The installed (W^X) variant. Dropping it unmaps the code.
    pub installed: InstalledVariant,
    /// Offset of the entry symbol inside the linked image.
    pub entry: usize,
    /// Raw object-file bytes, for code-size measurement.
    pub object: Vec<u8>,
    /// Entry symbol name (`jx_func_<entry block id>`).
    pub symbol: String,
    /// Wall-clock time the IR build + compile + emit took.
    pub compile_secs: f64,
    /// Total bytes of the image's own functions in the object's `.symtab`.
    pub code_bytes: u64,
}

/// Build, verify, emit, link and install one MSSA function.
///
/// `opt` is the Cranelift optimization level; the acceptance tests use
/// `Aggressive` for the measured shapes and `None` where only correctness
/// matters.
pub fn compile(mssa: &MssaFunction, opt: CraneliftOptLevel) -> Result<Compiled, String> {
    let started = std::time::Instant::now();

    // 1. Lower MSSA → Cranelift IR.
    let mut builder = CraneliftBuilder::new("jx_cl_test");
    builder.build_function(mssa)?;

    // 2. Admission: the Cranelift verifier is the backend's own structural
    //    check, and it runs on every function of the image.
    let pipeline = CraneliftPipeline::new(opt)?;
    let isa = pipeline.isa()?;
    builder.verify_with(&*isa)?;

    // 3. C4 state reconciliation: every MSSA value live at a safepoint must
    //    have a machine location. Same check the LLVM backend runs.
    builder.verify_machine_map_coverage(mssa)?;

    // 4. Emit a relocatable object.
    let emitter = CraneliftEmitter::new(isa, "jx_cl_test")?;
    let symbol = builder.entry_symbol().to_string();
    let emitted = emitter.compile(&builder, mssa)?;
    let object = emitted.code;

    // 5. Link into one executable image.
    let linked = link_text_image(&object, &symbol)?;

    // 6. Install through the same W^X path the LLVM backend uses.
    let variant = NativeVariant {
        func_id: 101,
        bytecode_hash: [0u8; 32],
        summary_hashes: vec![],
        target_features: TargetFeatures {
            arch: "x86_64".into(),
            features: CraneliftPipeline::isa_features(&*pipeline.isa()?),
        },
        abi_fingerprint: [0u8; 32],
        code: linked.image,
        relocations: vec![],
        stack_maps: Vec::<StackMap>::new(),
        unwind_info: UnwindInfo {
            func_id: 101,
            frame_size: 0,
            spill_map: HashMap::new(),
            gc_ref_offsets: vec![],
            continuation_links: vec![],
        },
    };
    let dir = std::env::temp_dir().join(format!(
        "jx-cl-{}-{}",
        std::process::id(),
        symbol.replace("jx_func_", "f")
    ));
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let cache = ArtifactCache::new(dir).map_err(|e| e.to_string())?;
    let installed = install_native_variant(&variant, &cache).map_err(|e| e.to_string())?;

    let compile_secs = started.elapsed().as_secs_f64();
    let code_bytes = symbol_sizes(&object)
        .unwrap_or_default()
        .values()
        .sum();

    Ok(Compiled {
        installed,
        entry: linked.entry as usize,
        object,
        symbol,
        compile_secs,
        code_bytes,
    })
}

impl Compiled {
    /// The entry point as an `extern "C"` function pointer.
    ///
    /// # Safety
    /// The caller must transmute to a signature that matches the MSSA
    /// function's parameters and return type.
    pub unsafe fn entry_ptr(&self) -> *const u8 {
        self.installed.code_ptr.add(self.entry)
    }
}

/// Every external symbol the object leaves undefined.
///
/// A standalone AOT artifact must ship none of these for guest code, because
/// an unresolved runtime helper would be linked into an image that jumps to
/// an address nothing defines. The acceptance tests assert the shapes they
/// build need no helper at all.
pub fn undefined_symbols(object: &[u8]) -> Vec<String> {
    jx_ir::backend::cranelift::emit::extract_undefined_symbols(object).unwrap_or_default()
}