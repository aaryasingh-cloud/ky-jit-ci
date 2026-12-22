// JX-IR Library Root
// Re-exports all phases

// Phase 0: Reference Interpreter
pub mod reference;

// Phase 13: JS Front End — lexer + parser (Priority 1)
pub mod frontend;

// Phase 1: Braun SSA Construction
pub mod ssa;

// AST → SSA lowering
pub mod lower;

// Phase 1.2/1.3: JX-VM generic path — register bytecode, structural verifier,
// interpreter (AGENTS.md §9 Agent 3; spec/bytecode-semantics.md).
pub mod vm;

// End-to-end pipeline tests
pub mod e2e;

// Phase 2: Type Lattice (src/ir/types.rs)
pub mod ir;

// Phase 3: Region Container
pub mod region;

// Phase 4: IR Core (src/ir/mod.rs)

// Phase 5: Guards + T1 Speculative Tier
pub mod tiers {
    pub mod t1_speculative;
    pub mod t2_pic;
    pub mod t3_fallback;
    pub mod dispatch;
}

// Phase 6.1: Bounds-check elimination and other SSA optimizations
pub mod opt;

// Phase 6: T2 PIC-Generic Tier (in tiers/t2_pic.rs)

// Phase 7: Full IC Architecture
pub mod ic {
    pub mod full_ic;
    // Phase 2 (AGENTS.md §2.2): VM-side bounded ICs + feedback vectors.
    // `full_ic` stays until the Phase 3 migration gate (migration-matrix row 21).
    pub mod vm_ic;
    pub mod feedback;
    // M5: Adaptive IC states for conditional expansion trial.
    pub mod adaptive;
    // BASELINE C2: the shared property-guard vocabulary (guards, terminal
    // actions, retry rules, generic fallback, invalidation keys, guard→fact
    // mapping). One definition, consumed by the VM ICs and by Metal's
    // admission; `verify/property_guards.rs` re-checks it independently.
    pub mod guard_recipes;
}

// Phase 8: T0 Runtime Compiler
pub mod dynamic {
    pub mod t0_runtime;
    pub mod proxy_ops;
    pub mod with_scope;
    pub mod proto_invalid;
    pub mod recompile;
    pub mod code_cache;
}

// Phase 9: Dynamic Features (in dynamic/*)

// Phase 10: T0→T1 Recompilation (in dynamic/recompile.rs)

// Phase 11: Generational GC
pub mod gc {
    pub mod barriers;
    pub mod background;
    pub mod compaction;
    pub mod concurrent;
    pub mod gate;
    pub mod generational;
    pub mod incremental;
    pub mod roots;
    pub mod safepoints;
    pub mod weak;
}

// Phase 11.5: Runtime Heap & Layout (M2 Allocation/Layout Measurement)
pub mod runtime;

// Phase 12: Code cache for eval/Function

// Concurrent Compilation (Post-M5)
pub mod compile {
    pub mod concurrent;
}

// Phase 13: Backend
pub mod backend {
    pub mod x86_64;
    pub mod elf;
    pub mod mssa;
    pub mod metal_dispatch;
    pub mod perfmap;
    pub mod compare;
    #[cfg(feature = "llvm-backend")]
    pub mod llvm;
    // FINAL.md §18 P5: Cranelift as the optional second native backend. Same
    // JX-MSSA input, same JX ABI, same W^X install path as `llvm`; only the
    // code generator differs. LLVM stays the default.
    #[cfg(feature = "cranelift-backend")]
    pub mod cranelift;
    // Post-M5 (BASELINE Phase 11): Custom backend evaluation
    pub mod custom;
    // BASELINE R3-R4: Tier-1 baseline native execution
    pub mod baseline;
    // Four-tier plan W3-4: Tier-2 feedback-native execution (env-gated,
    // default off). Classifies hot functions from the VM's own feedback and
    // reuses the Tier-1 emitter; declines to the JX-VM on any miss.
    pub mod tier2;
}

// Phase 14: PGO + Drift
pub mod pgo {
    pub mod drift;
}

// M1: Artifact format, cache, validation, installation
pub mod artifact {
    pub mod format;
    pub mod validate;
    pub mod cache;
    pub mod install;
    pub mod reconcile;
    pub mod selection;
    pub mod profile;
}

// Task 3: the SPP bridge — lowered JS loop → m0 artifact IR → UDDP
// certificate → SPP Layer 1 classification → a verdict the backend acts on.
pub mod spp_bridge;

// RETIRED 2026-12-05: the duplicate dead SPP adapter module `spp::adapter`
// (src/spp/adapter/**, 2259 lines, zero production callers) was removed per the
// freeze rule. The single live adapter is `ir::pcssa::spp_adapter`.

// M5: DORADD Integration — Optional declared-resource scheduler (Conditional Expansion)
pub mod doradd;

// Phase 11 (Post-M5, optional research): GPU/PIM experiments — deterministic
// cost models only, no hardware access; admitted only when the workload
// amortizes the transfer cost (BASELINE.md Phase 11).
pub mod gpu;

// Post-M5 (BASELINE Phase 11): Software Transactional Memory for memory management.
// A software STM system (NOT Intel TSX) for managing concurrent memory operations
// with transactional semantics.
pub mod tsx;

// Pass 18.5: the derived-pointer verifier (Readme Part 10.2 / Part 17 invariant 4)
pub mod verify;

// Post-M5 (BASELINE Phase 11): Final integration of all post-M5 components
pub mod integration;

// Post-M5 (BASELINE Phase 11): Final validation suite for all components
pub mod validation;

// The C ABI: `jx_compile` / `jx_execute` / `jx_free` / `jx_last_error`, exported
// from the `cdylib` (Cargo.toml's `[lib] crate-type`) so a host process can
// compile and run JavaScript in-process. The ownership contract is in that
// module's header.
pub mod ffi;

// Re-export commonly used types
pub use crate::ssa::braun::{VReg, BId, FId, ShapeId, TrapId, Op, Block, Function, Module};
pub use crate::ir::types::{Type, ElemKind, FunctionTarget};
pub use crate::region::{Region, ArenaVec, TypedArena};
pub use crate::tiers::t2_pic::{Pic, PicState, OsrCounters};
pub use crate::ic::full_ic::{FullIc, IcState, IcKind, IcManager};
pub use crate::dynamic::t0_runtime::{T0Compiler, CodeCache};
pub use crate::gc::generational::{GcHeap, GcConfig};
pub use crate::gc::concurrent::{ConcurrentCollector, ConcurrentConfig, CollectionStats, GcError};
pub use crate::gc::background::{BackgroundMarker, MarkStats, GcRef};
pub use crate::compile::concurrent::{ConcurrentCompiler, CompilationTask, CompiledArtifact, CompilerStats, CompileError, StackMapEntry, RelocationEntry, RelocationKind, RelocationTarget};
pub use crate::runtime::{Heap, ObjectRef, ArrayKind, LayoutTable, ObjectLayout, FieldLayout, LayoutShapeId, PropertyKey, OBJECT_HEADER_SIZE, MeasurementCollector, MeasurementReport};
pub use crate::backend::x86_64::{X86Codegen, X86Encoder, X86Reg, simd_available};
pub use crate::backend::metal_dispatch::{MetalDispatcher, NativeFunction, InvalidationReason};
#[cfg(feature = "llvm-backend")]
pub use crate::backend::compare::{BackendComparison, KernelBenchmarks, BenchmarkResult, compare_backends, run_kernel_benchmarks};
pub use crate::pgo::drift::{DriftDetector, DriftConfig, ProfileCollector as DriftProfileCollector};
pub use crate::artifact::format::{Package, PackageHeader, BytecodeSection, FunctionBytecode, NativeVariant, Manifest, LoadedPackage, InstalledVariant, PACKAGE_MAGIC, PACKAGE_VERSION};
pub use crate::artifact::validate::{validate_package, ValidationError};
pub use crate::artifact::cache::{ArtifactCache, CacheEntry, CacheIndex, CacheError, CacheStats, CachedVariant, DependencyInfo, DetailedCacheStats};
pub use crate::artifact::install::{install_native_variant, uninstall_native_variant, NativeDispatchTable, InstallError};
pub use crate::artifact::selection::{ProfileGuidedSelector, ExecutionProfile, CorpusProfile, HotPath, TypeFeedback, ShapeFeedback, VariantJustification};
pub use crate::artifact::profile::{ProfileCollector, global_collector, init_global_collector, ProfileGuard};
pub use crate::vm::dispatch::{VmDispatcher, CompilationRequest, CompilationPriority, CompilationTrigger};
pub use crate::tiers::dispatch::{UnifiedDispatcher, DispatchPolicy};

// Front end: parse JS source into the AST every later phase consumes
pub use crate::frontend::{parse, parse_dynamic, parse_expression, Program};

// Post-M5 Integration & Validation
pub use crate::integration::{IntegrationManager, ComponentStatus, ComponentState, SystemHealth};
pub use crate::validation::{ValidationSuite, ValidationTest, ValidationCategory, ValidationResult, ValidationSummary, builtin_validation_tests};
