//! JX-Metal LLVM Backend — JX-MSSA → LLVM IR lowering with stack maps,
//! GC integration, object emission, and DWARF debug info.
//!
//! This module implements the LLVM backend for the JX-Metal native path.
//! It consumes JX-MSSA (from `crate::backend::mssa`) and produces
//! optimized native code via LLVM.

pub mod builder;
pub mod pipeline;
pub mod gc;
pub mod native_v2;
pub mod spp_fill_pairs;
pub mod emit;
pub mod debug;

pub use builder::{LlvmBuilder, LlvmModule};
pub use pipeline::{
    LlvmPipeline, OptimizationLevel, PipelinePolicy, ProofGatedPass, PROOF_GATED_PASSES,
    artifact_level, enabled_passes, policy_for,
};
pub use gc::{LlvmGc, StackMapEmitter};
pub use emit::{
    LlvmEmitter, EmittedObject, extract_text_and_symbol, extract_text_relocations,
    link_text_image, extract_undefined_symbols, elf_image_info, elf_needed_libraries,
    artifact_entry_symbols, artifact_section_sizes, elf_sections, elf_symbols,
    verify_artifact_object, verify_c4_frame_facts, verify_standalone_object, ElfImageInfo,
    ElfRelocation, ElfSection, ElfSymbol, LinkedImage, STANDALONE_ARTIFACT_MODULE,
};
pub use debug::{LlvmDebug, SourceLocation};