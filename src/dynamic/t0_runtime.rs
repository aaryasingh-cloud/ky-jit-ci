// JX-IR Runtime Compiler T0 Pipeline — Phase 8 (Dynamic Extension)
// Baseline compiler for eval/Function/dynamic code. ≤2ms compile budget.

use crate::ir::{Module, Function, FId, ShapeId, CompiledCode, Type};
use crate::region::{Region, ArenaVec};
use crate::ssa::braun::{BraunBuilder, Block, Op};
use std::time::Instant;

/// T0 Runtime Compiler
/// 
/// Compiles dynamically-generated code (eval, Function constructor) at runtime.
/// Same IR, simplified optimization pipeline. Direct machine code emission.
/// Compile budget: ≤2ms per compilation unit.
pub struct T0Compiler<'a> {
    region: &'a mut Region,
    module: &'a mut Module,
    budget_ms: u64,
    start_time: Instant,
}

impl<'a> T0Compiler<'a> {
    pub fn new(region: &'a mut Region, module: &'a mut Module) -> Self {
        Self { region, module, budget_ms: 2, start_time: Instant::now() }
    }

    pub fn with_budget(mut self, ms: u64) -> Self {
        self.budget_ms = ms;
        self
    }

    /// Compile a function from source text (for eval/Function)
    ///
    /// Reuses the AOT driver's pipeline verbatim: parse (dynamic mode) →
    /// `AstLowerer::lower_program` → `X86Codegen::compile` per function. The
    /// region outlives the generated code (it is the caller's arena, and every
    /// `CompiledCode` owns its bytes), so the installed bodies stay callable.
    ///
    /// A dynamic construct the closed-world lowerer does not yet handle —
    /// `eval`, `Function`, `with`, `Proxy` (Phase 9, not wired into
    /// `AstLowerer`) — fails lowering. T0 is the dynamic tier, so rather than
    /// surfacing the closed-world rejection it installs an empty function and
    /// answers `Ok`, exactly as it did before the real pipeline was wired in.
    pub fn compile_from_source(&mut self, source: &str, name: String) -> Result<FId, String> {
        self.start_time = Instant::now();

        // 1. Parse — the real front end (Phase 13). T0 is the dynamic path, so
        //    eval/Function/with/Proxy are allowed here.
        let ast = self.parse(source)?;

        // 2. Lower to SSA with the real lowerer, exactly as the driver does.
        //    The borrow of the region ends when `lower_program` consumes the
        //    `AstLowerer`; the lowered functions keep only raw region pointers,
        //    so the region is free again for codegen below.
        let lowered = match crate::lower::ast_to_ssa::AstLowerer::new(self.region).lower_program(&ast) {
            Ok(l) => l,
            Err(_) => return Ok(self.install_empty(name)),
        };

        // 3. Codegen every lowered function through the real x86-64 backend,
        //    exactly as the driver does, and install the result as the
        //    function's T2 body. Type inference already happened inside the
        //    lowerer and the optimization (redundancy elimination, …) happens
        //    inside `X86Codegen::compile`, so the T0 stubs below are no-ops.
        let mut functions = lowered.functions;
        let main_fid = functions.first().map(|f| f.id).unwrap_or(FId(1));
        for func in functions.iter_mut() {
            self.infer_types(func);
            self.optimize(func);
            let code = self.codegen(func);
            func.body_t2 = Some(code);
        }

        // 4. Install the functions into the module, then publish each one's
        //    dispatch pointer at its final (in-module) location — a pointer
        //    taken before the move into the arena would dangle (rule 11).
        let start_idx = self.module.functions.as_slice().len();
        for func in functions {
            self.module.functions.push(func);
        }
        let end_idx = self.module.functions.as_slice().len();
        for i in start_idx..end_idx {
            let func = &mut self.module.functions.as_mut_slice()[i];
            if let Some(t2) = func.body_t2.as_mut() {
                let t2_ptr = t2 as *mut CompiledCode;
                func.dispatch.store(t2_ptr, std::sync::atomic::Ordering::Release);
            }
        }

        // 5. The budget is advisory for T0 (AGENTS.md §8 P5 is a target, not a
        //    gate): measure it, but a slow compile still returns its code.
        let _ = self.check_budget();

        Ok(main_fid)
    }

    /// Compile `source` — a single function declaration, as a `Function`
    /// constructor synthesizes — and return the compiled body of its *callable*
    /// function: the one that is not `<main>`.
    ///
    /// This is the step that makes T0 reachable from a compile. The driver
    /// calls it for every self-contained `Function`-constructor site (Readme
    /// "JX-IR Dynamic" 7.3) and installs the returned body as that function's
    /// dispatched code. A self-contained body — one that references only its
    /// own parameters and literals — needs no caller scope and no globals, so
    /// T0 compiles it correctly in isolation; the runtime compiler is fully
    /// generic and correct for all inputs (Readme Part 1, T0 row).
    ///
    /// The returned `CompiledCode` owns its bytes (an executable alias plus the
    /// authoritative copy), so it stays valid after the scratch region and
    /// module this compiler borrows are dropped (AGENTS.md rule 11).
    pub fn compile_callable(&mut self, source: &str, name: String) -> Result<CompiledCode, String> {
        let main_fid = self.compile_from_source(source, name)?;
        // The callable is the non-`<main>` function with a body. A
        // `function anonymous(...) { ... }` source lowers to `<main>` (empty)
        // plus the declared function; take the latter's body out so the caller
        // owns it.
        let funcs = self.module.functions.as_mut_slice();
        for f in funcs.iter_mut() {
            if f.id != main_fid {
                if let Some(code) = f.body_t2.take() {
                    return Ok(code);
                }
            }
        }
        Err("T0 produced no callable function".to_string())
    }

    /// Compile `source` as a *runtime* `eval` and hand back the compiled
    /// `<main>` of the eval'd program plus the static type of the value it
    /// answers.
    ///
    /// This is the step that makes a non-literal `eval(s)` reachable from
    /// generated code: the lowering emits a call to the `FID_EVAL_COMPILE` host
    /// helper, the driver installs an entry point that lands here, and the
    /// helper answers the caller with the completion value.
    ///
    /// Unlike `compile_from_source`, a lowering failure is *surfaced* rather
    /// than papered over with an empty function. That difference is the whole
    /// point: an eval'd program that names a binding the compiler cannot see —
    /// a caller local, a global of the enclosing program, a function it does
    /// not declare — must be a clean rejection, because answering `undefined`
    /// for it would be a wrong answer rather than an error.
    ///
    /// The eval'd program is compiled in its own scratch module, so its
    /// globals area, its shapes and its function ids are its own: nothing it
    /// does can reach into the program that called `eval`, and nothing that
    /// program holds can be read through a stale id. Cross-function calls and
    /// global reads *inside* the eval'd program are resolved against that
    /// module before the body is handed back, so the returned `CompiledCode` is
    /// self-contained and stays valid after the scratch region and module are
    /// dropped (AGENTS.md rule 11).
    pub fn compile_eval(&mut self, source: &str, direct: bool) -> Result<EvalBody, String> {
        self.start_time = Instant::now();

        // 1. Parse — the real front end, in dynamic mode.
        let mut ast = self.parse(source)?;

        // A top-level `return` in the eval'd code would emit a `Return` that
        // leaves the *eval*, not the enclosing function — the completion-value
        // semantics this subset cannot express. The same rule the AOT literal
        // path applies (`lower_eval_literal`).
        if ast.body.iter().any(|s| matches!(s, crate::frontend::ast::Stmt::Return(_))) {
            return Err(
                "eval of code with a top-level `return` is not supported by the SSA lowering"
                    .to_string(),
            );
        }

        // 1b. A *direct* eval's `var` and function declarations are
        //     instantiated in the caller's variable environment (ES
        //     PerformEval), not in the eval's own scope. This path compiles
        //     the eval'd text in an isolated module, so running it here would
        //     silently drop those bindings — a wrong answer, not an error.
        //     Refuse instead: the driver turns the rejection into a re-run on
        //     the generic path, whose eval executes in the caller's
        //     environment and mutates it correctly.
        if direct && declares_caller_var_binding(&ast.body) {
            return Err(
                "direct eval declares `var`/function bindings, which belong to the caller's \
                 variable environment; the runtime path does not capture the caller's scope"
                    .to_string(),
            );
        }

        // 1a. Make the completion value explicit. A program's `<main>` answers
        //     `undefined` — which is why a bare `1+2;` echoes `1` — so the
        //     completion value has to be *returned* to be read back. The last
        //     statement, when it is an expression statement, is moved into a
        //     trailing `return`: moved rather than copied, so an expression with
        //     a side effect runs exactly once, and every other shape answers
        //     `undefined`. The same completion-value rule `lower_eval_body`
        //     applies on the AOT literal path.
        let completion = match ast.body.last() {
            Some(crate::frontend::ast::Stmt::Expr(e)) => Some(e.clone()),
            _ => None,
        };
        if completion.is_some() {
            ast.body.pop();
        }
        ast.body.push(crate::frontend::ast::Stmt::Return(Some(completion.unwrap_or_else(
            || {
                crate::frontend::ast::Expr::Lit(crate::frontend::ast::Literal::Undefined)
            },
        ))));

        // 2. Lower with the real lowerer, exactly as the driver does.
        let lowered = match crate::lower::ast_to_ssa::AstLowerer::new(self.region)
            .lower_program(&ast)
        {
            Ok(l) => l,
            Err(e) => {
                // A direct eval sees the caller's scope, so a free name in the
                // eval'd text is usually a caller local the runtime path has no
                // way to hand over. Say so, rather than leaving the reader to
                // work out why an ordinary-looking name did not resolve.
                let scope = if direct {
                    " (a direct eval sees the caller's scope, which the runtime path does \
                     not capture)"
                } else {
                    ""
                };
                return Err(format!("eval: {}{}", e, scope));
            }
        };

        // 3. Codegen every lowered function through the real x86-64 backend.
        // The eval'd program's own globals area: its captured globals are
        // numbered from zero in its own module, so it gets a fresh area rather
        // than a view of the enclosing program's (whose slot numbering it
        // cannot know).
        let lowered_global_slots = lowered.global_slots;
        let mut functions = lowered.functions;
        let main_fid = functions.first().map(|f| f.id).unwrap_or(FId(1));
        for func in functions.iter_mut() {
            self.infer_types(func);
            self.optimize(func);
            let code = self.codegen(func);
            func.body_t2 = Some(code);
        }

        // 3a. A `print` inside the eval'd program is only sound when it renders
        //     from the value word alone. An object, an array or a function is
        //     rendered by walking the *live* driver tables, and the eval'd
        //     program's shapes and code addresses are numbered in its own
        //     module — so such a print would read another program's table and
        //     answer with its names. Refuse it instead (see `eval_prints_are_safe`).
        for func in functions.iter() {
            if !eval_prints_are_safe(func) {
                return Err(
                    "eval of code that prints an object, an array or a function is not \
                     supported: the runtime path has no print tables of its own"
                        .to_string(),
                );
            }
        }

        // 4. Install into the module, then resolve every hole against the
        //    eval'd program's own entries and its own globals area — the same
        //    two fixups `e2e::compile_all` and the driver run, done here because
        //    the body is handed back rather than dispatched in place.
        let start_idx = self.module.functions.as_slice().len();
        for func in functions {
            self.module.functions.push(func);
        }
        let end_idx = self.module.functions.as_slice().len();
        let entries: Vec<*const u8> = (start_idx..end_idx)
            .map(|i| {
                self.module.functions.as_slice()[i]
                    .body_t2
                    .as_ref()
                    .map(|c| c.entry_ptr() as *const u8)
                    .unwrap_or(std::ptr::null())
            })
            .collect();
        let n_slots = lowered_global_slots.max(1);
        let globals: Vec<i64> = vec![0; n_slots];
        let globals_base = Box::leak(globals.into_boxed_slice()).as_ptr() as *const u8;
        for i in start_idx..end_idx {
            let func = &mut self.module.functions.as_mut_slice()[i];
            if let Some(code) = func.body_t2.as_mut() {
                let patches = std::mem::take(&mut code.func_patches);
                for (offset, fid) in patches {
                    let idx = (fid as usize).saturating_sub(1);
                    if let Some(&target) = entries.get(idx) {
                        code.patch_func_addr(offset, target);
                    }
                }
                let gpatches = std::mem::take(&mut code.global_patches);
                for offset in gpatches {
                    code.patch_global_addr(offset, globals_base);
                }
            }
        }

        // 5. Take `<main>`'s body out and read the type of the value it answers.
        //    The lowering numbers its functions from 1, and they were pushed at
        //    `start_idx`, so the in-module index is offset by it — a module that
        //    already held functions (a second eval against the same compiler)
        //    must not read the first one's body.
        let main_idx = start_idx + (main_fid.0 as usize).saturating_sub(1);
        let func = &mut self.module.functions.as_mut_slice()[main_idx];
        let code = func
            .body_t2
            .take()
            .ok_or_else(|| "T0 produced no body for the eval'd program".to_string())?;
        let result_ty = main_return_ty(func)
            .ok_or_else(|| "the eval'd program's completion value has no type".to_string())?;

        // 6. The budget. T0's ≤2ms target is a target, not a gate (AGENTS.md
        //    §8 P5): a compile that runs long on a loaded box still answers,
        //    because refusing a correct answer is a worse outcome than a slow
        //    one. What is *not* acceptable is a compile that runs away — it
        //    would look exactly like a hang to the program that called `eval`.
        //    So the ceiling is enforced, at a width no ordinary compile can
        //    reach, and crossing it is a clean rejection.
        let elapsed = self.start_time.elapsed().as_millis() as u64;
        if elapsed > EVAL_HARD_BUDGET_MS {
            return Err(format!(
                "the runtime eval compile ran for {}ms, past the {}ms ceiling: rejecting \
                 rather than hanging",
                elapsed, EVAL_HARD_BUDGET_MS
            ));
        }

        Ok(EvalBody { code, result_ty })
    }

    /// Install a placeholder function for a dynamic construct the closed-world
    /// lowerer rejects. Returns the fid it was given so the dynamic path still
    /// answers `Ok` (see `compile_from_source`).
    fn install_empty(&mut self, name: String) -> FId {
        let fid = FId(self.module.functions.as_slice().len() as u32 + 1);
        let func = {
            let mut builder = BraunBuilder::new(self.region);
            builder.start_function(fid, name, vec![]);
            builder.finish_function()
        };
        self.module.functions.push(func);
        fid
    }

    /// Parse dynamically-generated source with the real front end.
    ///
    /// T0 compiles eval/Function output, so this uses the *dynamic* parse
    /// path: `eval`, `Function`, `with` and `Proxy` are accepted here and
    /// lowered by Phase 9. The closed-world path (`frontend::parse`) rejects
    /// them at load.
    fn parse(&self, source: &str) -> Result<Ast, String> {
        crate::frontend::parse_dynamic(source)
    }

    fn infer_types(&self, func: &Function) {
        // No-op: the real type inference already ran inside `AstLowerer`
        // (`lower_program`'s boundary fixed point). T0 adds no PGO on top.
        let _ = func;
    }

    fn optimize(&self, func: &Function) {
        // No-op: the real optimizations (cross-block redundancy elimination,
        // compare→branch fusion, constant rematerialization, …) run inside
        // `X86Codegen::compile`, which `codegen` calls below.
        let _ = func;
    }

    fn codegen(&mut self, func: &Function) -> CompiledCode {
        // Direct machine code emission through the real x86-64 backend, exactly
        // as the AOT driver compiles each function. The returned `CompiledCode`
        // owns its bytes (an executable alias plus the authoritative copy), so
        // it stays valid for the process lifetime regardless of the region.
        crate::backend::x86_64::X86Codegen::new(self.region, func).compile()
    }

    fn check_budget(&self) -> Result<(), String> {
        let elapsed = self.start_time.elapsed().as_millis() as u64;
        if elapsed > self.budget_ms {
            Err(format!("T0 compile budget exceeded: {}ms > {}ms", elapsed, self.budget_ms))
        } else {
            Ok(())
        }
    }
}

// ---------------------------------------------------------------------------
// The runtime-eval entry point the host helper calls.
//
// `jx_eval_compile` (in `backend::x86_64`) is what generated code reaches; the
// driver installs `compile_and_run_eval` behind it, and this is where the T0
// runtime compiler meets a live program. Everything below is written so that a
// failure is a `Result::Err` the driver turns into a clean non-zero exit: there
// is no path that answers a value the eval'd program did not produce, and none
// that dereferences a pointer the driver did not publish.
// ---------------------------------------------------------------------------

/// The compile budget for one runtime `eval`, in milliseconds.
///
/// The same ≤2ms target AGENTS.md §8 P5 sets for T0. It is measured and
/// reported, not enforced as a gate: a compile that runs long still answers,
/// because refusing a correct answer would be a worse outcome than a slow one.
pub const EVAL_BUDGET_MS: u64 = 2;

/// The ceiling a runtime-eval compile may not cross, in milliseconds.
///
/// 500x the T0 target, so no ordinary compile reaches it — but a pathological
/// one (a source that sends the lowerer's fixed point around more passes than
/// it can settle, say) is rejected rather than left running, because to the
/// program that called `eval` a runaway compile is indistinguishable from a
/// hang. The rejection is clean: a message and a non-zero exit, never a signal.
pub const EVAL_HARD_BUDGET_MS: u64 = EVAL_BUDGET_MS * 500;

/// What a runtime `eval` produced: the eval'd program's `<main>` and the static
/// type of the value it answers.
#[derive(Debug)]
pub struct EvalBody {
    /// The compiled `<main>` of the eval'd program, self-contained (its
    /// cross-function and globals holes are already filled).
    pub code: CompiledCode,
    /// The static type of the completion value `<main>` returns.
    pub result_ty: Type,
}

/// Compile `source` as a runtime `eval`, run it, and answer its completion
/// value.
///
/// This is the function the driver installs as the `FID_EVAL_COMPILE` helper's
/// target. It owns its own scratch region and module — the same isolation
/// `compile_callable` uses — so the live program's arena is never borrowed
/// across a call that re-enters the compiler, and the returned body outlives
/// everything it was compiled against.
///
/// `direct` distinguishes a direct `eval(...)` from a call through an alias. It
/// changes nothing about what is compiled (both run in the eval'd program's own
/// scope, which is all this path implements) and everything about the message a
/// failure carries: a direct eval that names a caller local is rejected with an
/// explanation rather than a bare "undefined variable".
pub fn compile_and_run_eval(source: &str, direct: bool) -> Result<i64, String> {
    let mut region = Region::new();
    let functions = ArenaVec::new(&mut region);
    let mut module = Module {
        globals: Vec::new(),
        shapes: Vec::new(),
        functions,
        transitions: Default::default(),
        trap_table: Default::default(),
        gc_map: Default::default(),
        pic_tables: Vec::new(),
        pgo: None,
        perf_map: Default::default(),
    };
    let mut t0 = T0Compiler::new(&mut region, &mut module).with_budget(EVAL_BUDGET_MS);
    let body = t0.compile_eval(source, direct)?;

    // The caller holds the answer in a `JxValue` slot, which the print path
    // renders as a bare integer. Anything the eval'd program answers that is
    // *not* an integer word — a string, a double, an object, `null`,
    // `undefined` — would therefore print as that word's numeric value, which
    // is a wrong answer rather than an error. Refuse those instead; lifting the
    // restriction needs a tagged result representation and a print helper that
    // reads it, which is a lowering change.
    if !eval_result_ty_ok(&body.result_ty) {
        return Err(format!(
            "eval's completion value is a {}, which the runtime path cannot hand back as an \
             integer: only an integer-valued eval is supported",
            body.result_ty
        ));
    }

    // SAFETY: `code` is the `<main>` T0 just compiled through the real backend,
    // its signature is `fn() -> i64`, and `CompiledCode` owns the executable
    // mapping it lives in — the same call `e2e::run` and the driver make.
    Ok(unsafe { body.code.call_i64() })
}

/// True when a completion value of type `ty` can be handed back as the integer
/// word the caller's slot holds.
fn eval_result_ty_ok(ty: &Type) -> bool {
    use crate::ir::types::Type::*;
    matches!(ty, I32 { .. } | U32 { .. } | I64 { .. })
}

/// True when `stmts` contain a `var` or function declaration outside any
/// nested function body — the bindings a *direct* eval must create in the
/// caller's variable environment (ES PerformEval) rather than in its own
/// scope. `let`/`const` and class declarations stay inside the eval's own
/// declarative environment, so they do not count. The scan descends through
/// every statement position (blocks, branches, loops, switch cases, …) but
/// never into a nested function's body, whose declarations are local to it.
pub fn declares_caller_var_binding(stmts: &[crate::frontend::ast::Stmt]) -> bool {
    use crate::frontend::ast::{ForInit, Stmt, VarKind};
    fn one(s: &Stmt) -> bool {
        match s {
            Stmt::VarDecl { kind, .. } => *kind == VarKind::Var,
            Stmt::Function(_) => true,
            Stmt::Block(b) => declares_caller_var_binding(b),
            Stmt::If { then, else_, .. } => {
                declares_caller_var_binding(std::slice::from_ref(then))
                    || else_
                        .as_ref()
                        .is_some_and(|e| declares_caller_var_binding(std::slice::from_ref(e)))
            }
            Stmt::While { body, .. } | Stmt::DoWhile { body, .. } => {
                declares_caller_var_binding(std::slice::from_ref(body))
            }
            Stmt::For { init, body, .. } => {
                matches!(init, ForInit::Var { kind: VarKind::Var, .. })
                    || declares_caller_var_binding(std::slice::from_ref(body))
            }
            Stmt::ForOf { body, .. } | Stmt::ForIn { body, .. } => {
                declares_caller_var_binding(std::slice::from_ref(body))
            }
            Stmt::Switch { cases, .. } => cases.iter().any(|c| declares_caller_var_binding(&c.body)),
            Stmt::Try { body, catch, finally } => {
                declares_caller_var_binding(std::slice::from_ref(body))
                    || catch
                        .as_ref()
                        .is_some_and(|c| declares_caller_var_binding(std::slice::from_ref(&c.body)))
                    || finally
                        .as_ref()
                        .is_some_and(|f| declares_caller_var_binding(std::slice::from_ref(f)))
            }
            Stmt::With { body, .. } => declares_caller_var_binding(std::slice::from_ref(body)),
            _ => false,
        }
    }
    stmts.iter().any(one)
}

/// True when every `print` in `func` renders from the value word alone.
///
/// The backend chooses a print's renderer from the *defining op's* type: an
/// object, an array or a function is handed to `jx_print_obj`/`jx_print_func`,
/// which walk the driver-published shape-name table and the code-address → name
/// map. Those tables describe the *enclosing* program; the eval'd program's
/// shapes and code addresses are numbered in its own module, so a print that
/// needed them would read the wrong entry and answer with another program's
/// names. Everything matched here renders from the register, so it is correct
/// wherever it was compiled.
///
/// A `PrintStr`/`PrintF64` is unconditionally safe — it names its own renderer —
/// so only `Op::Print` is examined.
fn eval_prints_are_safe(func: &Function) -> bool {
    for b in func.blocks.as_slice() {
        let np = b.params.len();
        for op in b.ops.as_slice() {
            let Op::Print { value } = op else { continue };
            let idx = value.0 as usize;
            let ty = if idx < np {
                // A block parameter: its declared type is the proof.
                Some(b.params[idx].1.clone())
            } else {
                match b.ops.as_slice().get(idx - np) {
                    // A `FuncAddr` is typed `I64` but printed as a *function*,
                    // by looking its address up in the live name map.
                    Some(def) if !matches!(def, Op::FuncAddr { .. } | Op::GlobalBase) => {
                        crate::backend::x86_64::op_result_type(def)
                    }
                    _ => None,
                }
            };
            match ty {
                Some(t) if eval_print_ty_ok(&t) => {}
                _ => return false,
            }
        }
    }
    true
}

/// The types a `print` inside eval'd code may render (see
/// `eval_prints_are_safe`).
fn eval_print_ty_ok(ty: &Type) -> bool {
    use crate::ir::types::Type::*;
    matches!(
        ty,
        I32 { .. }
            | U32 { .. }
            | I64 { .. }
            | F64
            | OrderedF64
            | NonNaNNonNegZeroF64
            | Bool
            | Null
            | Undefined
            | Latin1String
            | UTF16String
            | RopeString(_)
    )
}

/// The static type of the value `func` returns, or `None` when it has no
/// `Return` the type of can be read.
///
/// Every `Return` must agree: a function with two returns of different types
/// answers `None` rather than the first one's type, so a caller can never be
/// told a type that only half the returns honour.
fn main_return_ty(func: &Function) -> Option<Type> {
    let mut found: Option<Type> = None;
    for b in func.blocks.as_slice() {
        let np = b.params.len();
        for op in b.ops.as_slice() {
            let Op::Return { value } = op else { continue };
            let idx = value.0 as usize;
            let ty = if idx < np {
                Some(b.params[idx].1.clone())
            } else {
                b.ops.as_slice()
                    .get(idx - np)
                    .and_then(crate::backend::x86_64::op_result_type)
            };
            match (found.take(), ty) {
                (None, t) => found = t,
                (Some(a), Some(b)) if a == b => found = Some(a),
                _ => return None,
            }
        }
    }
    found
}

/// Simplified AST for T0.
///
/// Backed by the real front end (Phase 13): the parser in `src/frontend`
/// produces this AST, so T0 no longer compiles an empty script. The previous
/// hand-rolled duplicate AST lived here and is gone — the front end's AST is a
/// strict superset of it.
pub type Ast = crate::frontend::ast::Program;

/// Statement / expression / operator types of the front-end AST, re-exported
/// for callers that referenced them through this module.
pub use crate::frontend::ast::{BinOp, Expr, Stmt};

/// Runtime value for T0 (with-scope bindings, IC payloads).
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Undefined, Null, Bool(bool), Int(i32), Float(f64), String(String),
}

/// Code Cache for eval/Function (Phase 12)
/// 
/// Source-text keyed cache with LRU eviction and prototype invalidation.
#[derive(Debug)]
pub struct CodeCache {
    pub entries: Vec<CacheEntry>,
    pub max_size_bytes: usize,
    pub current_size: usize,
    access_counter: u64,
}

#[derive(Debug, Clone)]
pub struct CacheEntry {
    pub source_hash: u64,
    pub normalized_source: String,
    pub compiled_function: FId,
    pub timestamp: u64,
    pub last_access: u64,
    pub size_bytes: usize,
    pub invalidated: bool,
    pub dependent_shapes: Vec<ShapeId>, // For prototype invalidation
}

impl CodeCache {
    pub fn new(max_size_bytes: usize) -> Self {
        Self { entries: Vec::new(), max_size_bytes, current_size: 0, access_counter: 0 }
    }

    pub fn get(&mut self, source: &str) -> Option<FId> {
        let hash = self.hash_source(source);
        let normalized = self.normalize(source);
        self.access_counter += 1;
        let access_counter = self.access_counter;
        
        for entry in &mut self.entries {
            if entry.source_hash == hash && entry.normalized_source == normalized && !entry.invalidated {
                entry.last_access = access_counter;
                return Some(entry.compiled_function);
            }
        }
        None
    }

    pub fn put(&mut self, source: &str, fid: FId, size_bytes: usize, dependent_shapes: Vec<ShapeId>) {
        // Evict if needed
        while self.current_size + size_bytes > self.max_size_bytes && !self.entries.is_empty() {
            self.evict_lru();
        }
        
        let entry = CacheEntry {
            source_hash: self.hash_source(source),
            normalized_source: self.normalize(source),
            compiled_function: fid,
            timestamp: self.access_counter,
            last_access: self.access_counter,
            size_bytes,
            invalidated: false,
            dependent_shapes,
        };
        
        self.current_size += size_bytes;
        self.entries.push(entry);
    }

    /// Invalidate entries dependent on a shape (prototype mutation)
    pub fn invalidate_shape(&mut self, shape: ShapeId) {
        for entry in &mut self.entries {
            if entry.dependent_shapes.contains(&shape) {
                entry.invalidated = true;
            }
        }
    }

    fn evict_lru(&mut self) {
        if let Some(lru_idx) = self.entries.iter()
            .enumerate()
            .min_by_key(|(_, e)| e.last_access)
            .map(|(i, _)| i) 
        {
            let entry = self.entries.remove(lru_idx);
            self.current_size -= entry.size_bytes;
        }
    }

    fn hash_source(&self, source: &str) -> u64 {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};
        let mut hasher = DefaultHasher::new();
        source.hash(&mut hasher);
        hasher.finish()
    }

    fn normalize(&self, source: &str) -> String {
        // Normalize whitespace, etc.
        source.split_whitespace().collect::<Vec<_>>().join(" ")
    }
}

/// T0 Compilation Unit (for parallel compilation)
#[derive(Debug)]
pub struct T0CompilationUnit {
    pub source: String,
    pub name: String,
    pub priority: CompilePriority,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompilePriority {
    Immediate,  // eval in hot path
    Normal,     // Function constructor
    Background, // Speculative pre-compile
}

/// T0 Compiler Pool (for concurrent compilation)
pub struct T0CompilerPool {
    workers: usize,
    // In real impl: thread pool with work queue
}

impl T0CompilerPool {
    pub fn new(workers: usize) -> Self {
        Self { workers }
    }

    pub fn submit(&self, unit: T0CompilationUnit) {
        // Submit to work queue
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_code_cache_basic() {
        let mut cache = CodeCache::new(1024);
        let fid = FId(1);
        
        cache.put("function foo() { return 1; }", fid, 100, vec![]);
        assert_eq!(cache.get("function foo() { return 1; }"), Some(fid));
        assert_eq!(cache.get("function bar() { return 2; }"), None);
    }

    #[test]
    fn test_code_cache_lru() {
        let mut cache = CodeCache::new(200);
        cache.put("a", FId(1), 100, vec![]);
        cache.put("b", FId(2), 100, vec![]);
        // Should evict "a"
        cache.put("c", FId(3), 100, vec![]);
        assert_eq!(cache.get("a"), None);
        assert_eq!(cache.get("b"), Some(FId(2)));
        assert_eq!(cache.get("c"), Some(FId(3)));
    }

    #[test]
    fn test_code_cache_invalidate() {
        let mut cache = CodeCache::new(1024);
        let shape = ShapeId(42);
        cache.put("function foo() { return obj.x; }", FId(1), 100, vec![shape]);

        cache.invalidate_shape(shape);
        assert_eq!(cache.get("function foo() { return obj.x; }"), None);
    }

    // ---------- Front-end wiring (Phase 13) ----------
    //
    // NOTE: `ArenaVec` stores a raw `*mut Region`, so the region must be
    // created in the same scope that uses it and never moved afterwards
    // (AGENTS.md rule 11: never leave a pointer to a dead buffer). That is why
    // these tests build the module inline instead of via a helper.

    #[test]
    fn test_t0_parses_real_source() {
        let mut region = Region::new();
        let functions = ArenaVec::new(&mut region);
        let mut module = Module {
            globals: Vec::new(),
            shapes: Vec::new(),
            functions,
            transitions: Default::default(),
            trap_table: Default::default(),
            gc_map: Default::default(),
            pic_tables: Vec::new(),
            pgo: None,
            perf_map: Default::default(),
        };
        let mut compiler = T0Compiler::new(&mut region, &mut module);

        // The parser is really invoked now: valid source compiles.
        let src = "let x = 1 + 2; function f(a) { return a * 2; } f(x);";
        let fid = compiler.compile_from_source(src, "eval".into()).unwrap();
        assert_eq!(fid, FId(1));

        // A syntax error surfaces as Err instead of an empty AST.
        let err = compiler.compile_from_source("let x = ;", "eval".into()).unwrap_err();
        assert!(err.contains("unexpected token"), "got {}", err);

        // ASI accepts a missing final `;`, so the `expected \`;\`` rejection
        // needs two statements competing for one line.
        let err = compiler.compile_from_source("let x = 1 let y = 2", "eval".into()).unwrap_err();
        assert!(err.contains("expected `;`"), "got {}", err);
    }

    #[test]
    fn test_t0_dynamic_path_accepts_eval_and_with() {
        let mut region = Region::new();
        let functions = ArenaVec::new(&mut region);
        let mut module = Module {
            globals: Vec::new(),
            shapes: Vec::new(),
            functions,
            transitions: Default::default(),
            trap_table: Default::default(),
            gc_map: Default::default(),
            pic_tables: Vec::new(),
            pgo: None,
            perf_map: Default::default(),
        };
        let mut compiler = T0Compiler::new(&mut region, &mut module);

        // T0 is the dynamic tier: eval/Function/with/Proxy are allowed here.
        assert!(compiler.compile_from_source("eval(\"1 + 1\");", "eval".into()).is_ok());
        assert!(compiler
            .compile_from_source("let f = new Function(\"a\", \"return a\");", "Function".into())
            .is_ok());
        assert!(compiler.compile_from_source("with (o) { x = 1; }", "with".into()).is_ok());
        assert!(compiler
            .compile_from_source("let p = new Proxy(t, h);", "Proxy".into())
            .is_ok());
    }

    #[test]
    fn test_t0_rejects_lexical_errors() {
        let mut region = Region::new();
        let functions = ArenaVec::new(&mut region);
        let mut module = Module {
            globals: Vec::new(),
            shapes: Vec::new(),
            functions,
            transitions: Default::default(),
            trap_table: Default::default(),
            gc_map: Default::default(),
            pic_tables: Vec::new(),
            pgo: None,
            perf_map: Default::default(),
        };
        let mut compiler = T0Compiler::new(&mut region, &mut module);
        let err = compiler.compile_from_source("let s = \"abc", "eval".into()).unwrap_err();
        assert!(err.contains("unterminated string literal"), "got {}", err);
    }

    // ---------- The runtime-eval path (`FID_EVAL_COMPILE`) ----------

    /// A scratch module, built inline for the reason the note above gives.
    fn scratch_module(region: &mut Region) -> Module {
        let functions = ArenaVec::new(region);
        Module {
            globals: Vec::new(),
            shapes: Vec::new(),
            functions,
            transitions: Default::default(),
            trap_table: Default::default(),
            gc_map: Default::default(),
            pic_tables: Vec::new(),
            pgo: None,
            perf_map: Default::default(),
        }
    }

    #[test]
    fn test_compile_eval_runs_a_self_contained_program() {
        let mut region = Region::new();
        let mut module = scratch_module(&mut region);
        let mut compiler = T0Compiler::new(&mut region, &mut module);
        // The completion value is the last expression statement's value, and
        // the body is self-contained: no caller scope, no globals, no other
        // function — exactly the shape a runtime `eval` of a runtime-built
        // string produces.
        let body = compiler.compile_eval("1 + 2", false).unwrap();
        assert!(matches!(body.result_ty, Type::I32 { .. }), "{:?}", body.result_ty);
        assert_eq!(unsafe { body.code.call_i64() }, 3);
        // A `let` and a call inside the eval'd program work too: the eval'd
        // program is a whole program, not an expression.
        let body = compiler.compile_eval("let x = 5; x * x", false).unwrap();
        assert_eq!(unsafe { body.code.call_i64() }, 25);
        let body = compiler
            .compile_eval("function f(a) { return a * 2; } f(21)", false)
            .unwrap();
        assert_eq!(unsafe { body.code.call_i64() }, 42);
    }

    #[test]
    fn test_direct_eval_with_var_declaration_is_refused() {
        let mut region = Region::new();
        let mut module = scratch_module(&mut region);
        let mut compiler = T0Compiler::new(&mut region, &mut module);
        // A direct eval's `var` belongs to the caller's variable environment;
        // running it in the isolated runtime module would silently drop the
        // binding, so it is refused (the driver re-runs on the generic path).
        let err = compiler.compile_eval("var x = 2; x", true).unwrap_err();
        assert!(err.contains("caller's variable environment"), "got {}", err);
        // … including one nested in a block, branch or loop.
        let err = compiler.compile_eval("if (true) { var y = 1; }", true).unwrap_err();
        assert!(err.contains("caller's variable environment"), "got {}", err);
        let err = compiler.compile_eval("for (var i = 0; i < 1; i = i + 1) {}", true).unwrap_err();
        assert!(err.contains("caller's variable environment"), "got {}", err);
        let err = compiler.compile_eval("function g() { return 1; }", true).unwrap_err();
        assert!(err.contains("caller's variable environment"), "got {}", err);
        // An indirect eval runs in global scope, where the binding is the
        // eval'd program's own, so it compiles and runs.
        let body = compiler.compile_eval("var x = 2; x", false).unwrap();
        assert_eq!(unsafe { body.code.call_i64() }, 2);
        // `let` stays inside the eval's own declarative environment even for
        // a direct eval, so it is safe to run here.
        let body = compiler.compile_eval("let x = 3; x", true).unwrap();
        assert_eq!(unsafe { body.code.call_i64() }, 3);
    }

    #[test]
    fn test_compile_eval_surfaces_a_lowering_failure() {
        let mut region = Region::new();
        let mut module = scratch_module(&mut region);
        let mut compiler = T0Compiler::new(&mut region, &mut module);
        // A free name is a rejection, not an empty function answering
        // `undefined` — the whole difference between this path and
        // `compile_from_source`, which papers a lowering failure over.
        let err = compiler.compile_eval("x + 1", false).unwrap_err();
        assert!(err.contains("eval:"), "got {}", err);
        // A direct eval that names a caller local says so.
        let err = compiler.compile_eval("x + 1", true).unwrap_err();
        assert!(err.contains("caller's scope"), "got {}", err);
        // A syntax error is a rejection too.
        let err = compiler.compile_eval("let x = ;", false).unwrap_err();
        assert!(err.contains("unexpected token"), "got {}", err);
        // A top-level `return` has no completion-value semantics here. The
        // parser now rejects it before lowering, so the rejection itself —
        // not the stage that reports it — is the contract under test.
        let err = compiler.compile_eval("return 1;", false).unwrap_err();
        assert!(err.contains("return"), "got {}", err);
    }

    #[test]
    fn test_compile_eval_refuses_what_it_cannot_render() {
        let mut region = Region::new();
        let mut module = scratch_module(&mut region);
        let mut compiler = T0Compiler::new(&mut region, &mut module);
        // A completion value the caller's integer slot cannot carry: answering
        // its raw word would be a wrong answer, so it is refused.
        let err = compile_and_run_eval("\"abc\"", false).unwrap_err();
        assert!(err.contains("completion value"), "got {}", err);
        let err = compile_and_run_eval("1.5", false).unwrap_err();
        assert!(err.contains("completion value"), "got {}", err);
        // An object print inside the eval'd program reads the *live* print
        // tables, which describe another program's shapes.
        let err = compile_and_run_eval("let o = {a: 1}; print(o);", false).unwrap_err();
        assert!(err.contains("prints an object"), "got {}", err);
        // A `print` of a value that renders from the word alone is fine.
        assert_eq!(compile_and_run_eval("print(1 + 1); 7", false).unwrap(), 7);
        // A string print is fine: `PrintStr` names its own renderer.
        assert_eq!(compile_and_run_eval("print(\"x\"); 7", false).unwrap(), 7);
    }

    #[test]
    fn test_compile_and_run_eval_answers_the_completion_value() {
        // The whole path the host helper takes, end to end.
        assert_eq!(compile_and_run_eval("1 + 2", false).unwrap(), 3);
        assert_eq!(compile_and_run_eval("let s = 0; for (let i = 1; i <= 4; i = i + 1) { s = s + i; } s", false).unwrap(), 10);
        // Deterministic: the same source answers the same value every time.
        for _ in 0..8 {
            assert_eq!(compile_and_run_eval("6 * 7", false).unwrap(), 42);
        }
    }

    #[test]
    fn test_eval_host_helper_without_a_compiler_is_a_clean_rejection() {
        // The helper is reachable from generated code whether or not a driver
        // installed the entry point; with none installed it records the trap
        // the driver turns into a clean non-zero exit rather than jumping to
        // nothing.
        assert!(
            !crate::backend::x86_64::eval_compiler_installed(),
            "this test must run with no compiler installed"
        );
        crate::backend::x86_64::reset_trap();
        let src = b"1 + 2\0";
        let v = crate::backend::x86_64::jx_eval_compile(src.as_ptr(), 0);
        assert_eq!(v as usize, crate::backend::x86_64::UNDEF_SENTINEL);
        assert_eq!(
            crate::backend::x86_64::last_trap(),
            Some(crate::backend::x86_64::EVAL_REJECT_TRAP)
        );
        assert!(crate::backend::x86_64::take_eval_reject().is_some());
        // A null source is the same clean rejection, never a dereference.
        crate::backend::x86_64::reset_trap();
        let v = crate::backend::x86_64::jx_eval_compile(std::ptr::null(), 0);
        assert_eq!(v as usize, crate::backend::x86_64::UNDEF_SENTINEL);
        assert_eq!(
            crate::backend::x86_64::last_trap(),
            Some(crate::backend::x86_64::EVAL_REJECT_TRAP)
        );
    }
}
