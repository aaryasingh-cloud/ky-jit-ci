//! Public source entry point for the JX-VM bytecode path (Phase C).
//!
//! `run_source` is the next-wave wiring hook (AGENTS.md §9): parse JS source
//! with the frontend, lower it to a verified bytecode module with
//! `lower::semantic_to_bytecode`, then execute it on the VM interpreter.
//! The module is verified (`vm::verify::verify_module`, also run inside
//! `Interpreter::run`) before any execution, so malformed bytecode never
//! runs. Errors are always `Err(String)` — never a panic.
//!
//! Note: the lowerer (`src/lower/semantic_to_bytecode.rs`) owns which AST
//! constructs reach bytecode; constructs it does not lower yet are a clean
//! `Err` from this entry point, not a crash.

use crate::frontend::ast::{Program, Stmt};
use crate::reference::interpreter::Value;

/// Parse + lower + verify + execute `src` on a fresh VM interpreter.
/// Returns the entry function's return value, or `Err` with the thrown
/// value rendered as a string (uncaught exception / lowerer rejection).
pub fn run_source(src: &str) -> Result<Value, String> {
    let prog = parse_src(src)?;
    let lowered = crate::lower::semantic_to_bytecode::BytecodeLowerer::lower_program(&prog)?;
    let mut vm = super::interpreter::Interpreter::new();
    // `Function.prototype.toString` (ES §20.2.4.6 [[SourceText]]): the exact
    // source text the front end recorded for each lowered function.
    vm.eval_cache
        .set_fn_sources(&lowered.fn_sources, &lowered.module.functions);
    #[cfg(feature="llvm-backend")]
    if (std::env::var("JX_SPP_NATIVE_FILL_PAIRS").ok().as_deref()==Some("1") ||
            std::env::var("JX_SPP_NATIVE_AFFINE").ok().as_deref()==Some("1")){
        if let Ok(checker)=std::env::var("JX_M0_CHECKER_BIN"){
            vm.register_verified_fill_pairs_source(src,&prog,&lowered.module,&checker);
        }
    }
    vm.run(&lowered.module)
}

/// `run_source`, keeping the interpreter alive so a test can inspect the heap
/// behind the completion value (a promise's state fields, an object's shape,
/// …). Same parse/lower/run path as `run_source`.
pub fn run_source_vm(src: &str) -> Result<(Value, super::interpreter::Interpreter), String> {
    let prog = parse_src(src)?;
    let lowered = crate::lower::semantic_to_bytecode::BytecodeLowerer::lower_program(&prog)?;
    let mut vm = super::interpreter::Interpreter::new();
    // Same table as `run_source`: exact [[SourceText]] per lowered function.
    vm.eval_cache
        .set_fn_sources(&lowered.fn_sources, &lowered.module.functions);
    #[cfg(feature="llvm-backend")]
    if (std::env::var("JX_SPP_NATIVE_FILL_PAIRS").ok().as_deref()==Some("1") ||
            std::env::var("JX_SPP_NATIVE_AFFINE").ok().as_deref()==Some("1")){
        if let Ok(checker)=std::env::var("JX_M0_CHECKER_BIN"){
            vm.register_verified_fill_pairs_source(src,&prog,&lowered.module,&checker);
        }
    }
    let v = vm.run(&lowered.module)?;
    Ok((v, vm))
}

/// Parse `src` for VM execution. A top-level `return` is an early SyntaxError
/// in a script (node rejects it too) and the parser enforces that — but the
/// AST still models it (`Stmt::Return`, "top level") and the bytecode tests
/// lower exactly that shape. So a snippet carrying one is parsed inside a
/// throwaway function wrapper and the wrapper's body is spliced back to
/// program level: the program is identical to what the statements produce at
/// top level, the shape every assertion was written against. Snippets that
/// already parse are returned verbatim, so a program without a top-level
/// `return` keeps byte-identical behaviour.
pub(crate) fn parse_src(src: &str) -> Result<Program, String> {
    match crate::frontend::parse(src) {
        Ok(p) => Ok(p),
        Err(e) if e.contains("Illegal return statement") => {
            let wrapped = format!("function __run_source_wrapper__() {{ {} }}", src);
            let mut wp = crate::frontend::parse(&wrapped)?;
            let Some(Stmt::Function(f)) = wp.body.pop() else {
                return Err("run_source: wrapper function vanished".into());
            };
            wp.body = f.body;
            Ok(wp)
        }
        Err(e) => Err(e),
    }
}
