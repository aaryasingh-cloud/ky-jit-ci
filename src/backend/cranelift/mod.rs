//! Cranelift native backend (FINAL.md §18 P5).
//!
//! P5 asks for a second native backend behind the **same** JX-MSSA contract:
//! identical input, identical JX ABI, identical acceptance tests, and a
//! backend selector that defaults to LLVM. This module is that backend.
//!
//! What is shared with the LLVM backend (and therefore NOT re-decided here):
//!
//! * **Admission and verification.** Proof checking, guard emission and the
//!   C4 machine-map coverage check all happen in the shared pipeline *before*
//!   a backend is chosen. Cranelift never weakens them — it consumes the same
//!   [`crate::backend::mssa::MFunction`] the LLVM backend consumes.
//! * **The runtime ABI.** Runtime helpers are `extern "C" i64 jx_rt_<name>(ptr
//!   block)` with a [`crate::backend::metal_dispatch::RuntimeHelperArgs`]-
//!   shaped argument block, resolved through the same
//!   [`crate::backend::metal_dispatch::RUNTIME_HELPER_TABLE`]. Trap, deopt,
//!   throw and safepoint entry points keep their LLVM-side names.
//! * **Installation.** Emitted objects are linked into a flat image and
//!   installed through [`crate::artifact::install::install_native_variant`],
//!   i.e. the same W^X path. There is deliberately **no** `cranelift-jit`
//!   dependency: BASELINE forbids runtime code generation.
//!
//! What differs is only the code generator: `cranelift-frontend` builds the
//! IR, `cranelift-codegen` compiles it, and `cranelift-module` +
//! `cranelift-object` emit a relocatable object (never a JIT image).

pub mod artifact;
pub mod builder;
pub mod debug;
pub mod dispatch;
pub mod emit;
pub mod gc;
pub mod pipeline;
pub mod proof_gated;

pub use artifact::{
    compile_object, compile_object_staged, elf_needed_libraries, emit as emit_artifact,
    emit_object_only, emit_with_key, machine_maps, native_variant, CraneliftArtifact,
    CraneliftObjectArtifact,
};
pub use gc::{
    artifact_gc_section, artifact_gc_section_bytes, elf_gc_section, elf_sections, ElfSection,
};
pub use builder::{CraneliftBuilder, SafepointMachineMap};
pub use debug::{
    build_debug_sections, debug_section_names, decode_source_loc, dwarf_file_table,
    dwarf_line_table, dwarf_lookup_line, encode_source_loc, line_at_flat_index, named_lines,
    source_line_map, source_line_map_for_lowered, DwarfRow, SourceLineMap, SourceLocation,
    PRODUCER,
};
pub use dispatch::{compile_via_cranelift, installed_code_bytes};
pub use emit::{CraneliftEmitter, EmittedObject, LinkedImage, link_text_image};
pub use pipeline::{
    ChainMetrics, CraneliftOptLevel, CraneliftPipeline, PassCounts, PassMetrics, PipelinePolicy,
    ProofGatedFunction, ProofGatedMetrics, ProofGatedPass, PROOF_GATED_PASSES, enabled_passes,
    policy_for, policy_for_with_gating, run_proof_gated_stage,
};
pub use proof_gated::{
    clear_staged_functions, proof_gated_emit_requested, run_proof_gated_emit_stage,
    stage_proof_gated_function, staged_function_count, staged_tag, take_staged_functions,
    ProofGatedEmitOutcome, ProofGatedEmitReport, ProofGatedPassAccount, StagedFunction,
    PROOF_GATED_EMIT_ENV, PROOF_GATED_RECORD_GLOBAL, PROOF_GATED_RECORD_SECTION,
};

use crate::artifact::format::TargetFeatures;

/// The artifact tag that selects this backend.
///
/// `TargetFeatures::features` is a free-form string list, so the backend
/// choice travels inside the artifact exactly like a CPU feature does. The
/// tag is namespaced (`backend=`) so it can never collide with a real feature
/// name such as `avx2`.
pub const BACKEND_TAG: &str = "backend=cranelift";

/// The tag the LLVM backend is recorded under (the default).
pub const LLVM_BACKEND_TAG: &str = "backend=llvm";

/// Which native code generator a unit is compiled with.
///
/// `Default` is [`NativeBackend::Llvm`]: adding Cranelift must not change the
/// behaviour of any existing artifact, and a missing tag means "whatever the
/// default was when this artifact was built".
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum NativeBackend {
    /// LLVM (primary AOT backend).
    Llvm,
    /// Cranelift (optional low-latency backend).
    Cranelift,
}

impl Default for NativeBackend {
    fn default() -> Self {
        NativeBackend::Llvm
    }
}

impl NativeBackend {
    /// The artifact tag for this backend.
    pub fn tag(self) -> &'static str {
        match self {
            NativeBackend::Llvm => LLVM_BACKEND_TAG,
            NativeBackend::Cranelift => BACKEND_TAG,
        }
    }

    /// Human-readable name, for diagnostics and reports.
    pub fn name(self) -> &'static str {
        match self {
            NativeBackend::Llvm => "llvm",
            NativeBackend::Cranelift => "cranelift",
        }
    }

    /// The backend an artifact's `TargetFeatures` selects.
    ///
    /// An absent tag, or any tag other than [`BACKEND_TAG`], yields
    /// [`NativeBackend::Llvm`] — the default. A malformed tag is not an error:
    /// artifacts are attacker-controlled input, and the safe answer to
    /// "unknown backend" is the one that has always been built.
    pub fn from_features(features: &TargetFeatures) -> Self {
        if features.features.iter().any(|f| f == BACKEND_TAG) {
            NativeBackend::Cranelift
        } else {
            NativeBackend::Llvm
        }
    }

    /// Write this backend's tag into a `TargetFeatures` list (idempotent).
    pub fn apply_to(self, features: &mut TargetFeatures) {
        let tag = self.tag();
        if !features.features.iter().any(|f| f == tag) {
            features.features.push(tag.to_string());
        }
    }
}

/// Whether the Cranelift backend was compiled in.
///
/// Callers that offer a `--backend=cranelift` choice use this to report a
/// clean "not built" instead of a link error. It is a `cfg`, not a runtime
/// probe: the crates are optional dependencies.
pub const fn cranelift_backend_enabled() -> bool {
    cfg!(feature = "cranelift-backend")
}

/// Whether the LLVM backend was compiled in.
pub const fn llvm_backend_enabled() -> bool {
    cfg!(feature = "llvm-backend")
}

/// Resolve a backend name (`"llvm"` / `"cranelift"`) to a [`NativeBackend`].
///
/// Returns `None` for an unknown name so a caller can reject it rather than
/// silently falling back — falling back on a typo would compile with a
/// backend the user did not ask for.
pub fn backend_by_name(name: &str) -> Option<NativeBackend> {
    match name {
        "llvm" => Some(NativeBackend::Llvm),
        "cranelift" => Some(NativeBackend::Cranelift),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feats(list: &[&str]) -> TargetFeatures {
        TargetFeatures {
            arch: "x86_64".into(),
            features: list.iter().map(|s| s.to_string()).collect(),
        }
    }

    #[test]
    fn default_is_llvm() {
        assert_eq!(NativeBackend::default(), NativeBackend::Llvm);
        assert_eq!(NativeBackend::from_features(&feats(&[])), NativeBackend::Llvm);
        assert_eq!(
            NativeBackend::from_features(&feats(&["avx2", "sse4.2"])),
            NativeBackend::Llvm
        );
    }

    #[test]
    fn tag_selects_cranelift() {
        assert_eq!(
            NativeBackend::from_features(&feats(&["avx2", BACKEND_TAG])),
            NativeBackend::Cranelift
        );
    }

    #[test]
    fn unknown_tag_is_not_cranelift() {
        // An artifact claiming a backend this build does not know about must
        // not be mistaken for Cranelift.
        assert_eq!(
            NativeBackend::from_features(&feats(&["backend=wasm"])),
            NativeBackend::Llvm
        );
    }

    #[test]
    fn apply_is_idempotent_and_preserves_features() {
        let mut f = feats(&["avx2"]);
        NativeBackend::Cranelift.apply_to(&mut f);
        NativeBackend::Cranelift.apply_to(&mut f);
        assert_eq!(f.features, vec!["avx2".to_string(), BACKEND_TAG.to_string()]);
    }

    #[test]
    fn names_round_trip() {
        assert_eq!(backend_by_name("llvm"), Some(NativeBackend::Llvm));
        assert_eq!(backend_by_name("cranelift"), Some(NativeBackend::Cranelift));
        assert_eq!(backend_by_name("Cranelift"), None);
        assert_eq!(backend_by_name(""), None);
    }

    #[test]
    fn feature_flag_matches_selection() {
        // If Cranelift is compiled in, selecting it must be possible; if it is
        // not, the selector still answers (it just declines at build time).
        if cranelift_backend_enabled() {
            assert_eq!(backend_by_name("cranelift"), Some(NativeBackend::Cranelift));
        }
    }
}