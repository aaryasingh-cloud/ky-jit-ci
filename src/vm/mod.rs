// JX-VM — the generic execution path (FINAL.md §0: "Generic Path — JX-VM:
// compact register bytecode, semantic helpers, inline caches and complete
// JavaScript behavior").
//
// Phase 1.2/1.3 skeleton (AGENTS.md §9 Agent 3):
//   - `opcodes`     — register bytecode instruction set + per-opcode contracts
//                     (spec/bytecode-semantics.md §1);
//   - `bytecode`    — versioned module/function format, constant pool, blocks,
//                     handlers, markers, src map, encode/decode;
//   - `verify`      — structural verifier (spec §2): runs before any execution;
//   - `interpreter` — dispatch loop for the core opcode families; the frame is
//                     a register file + PC + handler stack.
//
// Phase 2 adds `frame.rs` (lexical environments), `exceptions.rs`
// (finally/iterator close), `helpers.rs` (the full canonical semantic-helper
// set shared by bytecode, IC misses, native generic calls and differential
// tests — FINAL.md §3.3), `ops_*` per family, and `eval.rs`/`modules.rs`.

pub mod adaptive;
pub mod bytecode;
pub mod callback;
pub mod conformance;
pub mod coerce;
pub mod continuation;
pub mod native_transfer;
pub mod native_root_bridge;
pub mod dispatch;
pub mod eval;
pub mod fn_source;
pub mod exceptions;
pub mod fast_hash;
pub mod frame;
pub mod helpers;
pub mod loader;
pub mod modules;
pub mod interpreter;
pub mod intl_support;
pub mod intl;
pub mod intl_collator;
pub mod intl_datetime;
pub mod intl_display;
pub mod intl_duration;
pub mod intl_list;
pub mod intl_number;
pub mod intl_plural;
pub mod intl_relatime;
pub mod intl_segmenter;

pub mod opcodes;
pub mod ops_arrays;
pub mod ops_bigint;
pub mod ops_async;
pub mod ops_atomics;
pub mod agent_host;
pub mod atomics_async;
pub mod ops_calls;
pub mod ops_classes;
pub mod ops_exceptions;
pub mod ops_iter;
pub mod ops_iterator_helpers;
pub mod ops_set_algebra;
pub mod ops_zip;
pub mod ops_group_by;
pub mod ops_collection_ctor;
pub mod ops_array_async;
pub mod ops_async_dispose;
pub mod ops_disposable_stack;
pub mod ops_async_disposable_stack;
pub mod ops_weakref;
pub mod ops_finalization;
pub mod ops_objects;
pub mod ops_shadowrealm;
pub mod compat_descriptors;
pub mod compat_strings;
pub mod compat_define_many;
pub mod ops_strings;
pub mod ops_typedarray;
pub mod osr;
pub mod source;
#[cfg(feature="llvm-backend")]
pub mod spp_fill_pairs_entry;
#[cfg(feature="llvm-backend")]
pub mod spp_affine_native;
pub mod realms;
pub mod semantic_property;
#[cfg(test)]
mod taxonomy;
pub mod verify;

pub use adaptive::{AdaptiveController, CompilationBudget, CompilationTier, InvalidationReason, BudgetStatus};
pub use bytecode::{Block, BytecodeFunction, BytecodeModule, Constant, Handler, Marker, MarkerKind, Pc, BYTECODE_VERSION};
pub use dispatch::{VmDispatcher, CompilationRequest, CompilationPriority, CompilationTrigger};
pub use interpreter::{Frame, Interpreter};
pub use loader::{LoadError, PackageLoader};
pub use opcodes::{BlockId, ConstIdx, Family, FuncIdx, Instr, Opcode, Reg};
pub use osr::{OsrController, OsrEntry, OsrExit, ExitReason, WholePipelineCost, OsrError};
pub use source::run_source;
pub use verify::{verify_function, verify_module, VerifyError};
