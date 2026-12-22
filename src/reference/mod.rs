// JX-IR Reference Interpreter — Phase 0
// Ground truth semantics for all tiers. Closed-world subset only.
//
// Module layout:
//   interpreter.rs — full implementation (Value, Heap, Interpreter, AST, etc.)
//   mod.rs          — module declaration + public re-exports

pub mod frontend_lower;
pub mod interpreter;

pub use interpreter::{
    Value, ObjectRef, HeapObject, Heap, Shape, FnDef,
    Expr, Stmt, BinOp, UnOp, Interpreter,
};
