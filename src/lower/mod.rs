// JX-IR AST → SSA Lowering (Phase 1 / Priority 2)
//
// Lowers the `frontend` AST onto Braun SSA IR. This is the pass that turns
// parsed JavaScript into the proof-carrying SSA form the rest of the compiler
// consumes.
//
// Design constraints (AGENTS.md §4):
//   - **No φ-nodes. Ever.** Values that cross a block boundary travel as block
//     parameters. `Op::Jump` carries no arguments, so a merge value is
//     expressed by declaring the parameter on the merge block; the mechanism
//     that materialises the value at runtime is a known gap (see AGENTS.md
//     §7.2) and does not affect the SSA structure produced here.
//   - No panics: every fallible operation returns `Result<_, String>`.
//   - Deterministic: same AST → byte-identical IR.
//   - Region allocation: all IR nodes come from the bump arena via BraunBuilder.

pub mod ast_to_ssa;

// Phase 1.2 (AGENTS.md §9 Agent 3): JX semantic model → register bytecode
// lowerer. Replaces `ast_to_ssa` only after the Phase 2 gate (migration-matrix
// row 4); both coexist until then.
pub mod semantic_to_bytecode;

// Phase 4 / M3: the VM's own `BytecodeModule` → verified PC-SSA view, so
// JX-Metal consumes the same bytecode artifact the JX-VM executes instead of
// re-compiling from source. Runs `vm::verify::verify_module` first (never
// trusts unverified bytecode) and `ir::pcssa`'s structural + dominance
// verifiers before handing the view to the Metal admission path.
pub mod bytecode_to_pcssa;

// Phase C conformance tests for the semantic→bytecode lowerer (round-10 agent).
pub mod lower_tests;

pub use ast_to_ssa::{AstLowerer, LoweredProgram, ShapeInfo};
pub use semantic_to_bytecode::{BytecodeLowerer, LoweredModule};
