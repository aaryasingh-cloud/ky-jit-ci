//! VM eval — Phase C eval: compile source to bytecode at runtime and run it
//! in a scope (AGENTS.md Phase 3.1: adapt `t0_runtime.rs` + `FID_EVAL_COMPILE`
//! to target the bytecode compiler).
//!
//! Contract provided here (the interpreter adopts it later):
//!
//!   - [`EvalCache::compile`] — parse JS source (`frontend::parse`), lower it
//!     to register bytecode (`BytecodeLowerer`), verify it
//!     (`vm::verify::verify_module`), cache it, and return the verified
//!     [`BytecodeModule`]. The cache is bounded; eviction is LRU with a
//!     deterministic tie-break (insertion order), so the same sequence of
//!     sources always leaves the same entries.
//!   - [`eval_source`] — the direct-eval entry point: compile in the caller's
//!     scope, modeled here as compiling to a module and running it with the
//!     caller frame's env (full scope wiring is Phase 3).
//!   - [`eval_and_run`] — compile (or cache-hit) and run in a fresh
//!     [`Interpreter`](super::interpreter::Interpreter), returning the
//!     completion value.
//!
//! Eval completion semantics: the source is wrapped as
//! `function __eval_body__() { <body> }` with the last expression statement
//! (if any) turned into `return <expr>`, and the module entry is pointed at
//! that function — so running the module yields the value of the last
//! expression statement, or `undefined` (ECMAScript eval completion value).
//!
//! Determinism: the cache is keyed by exact source text (no hashing of
//! unordered state), eviction is deterministic, and compilation is a pure
//! function of the source. No panics: parse/lower/verify failures are `Err`.

use std::rc::Rc;

use super::bytecode::{BytecodeFunction, BytecodeModule, Pc};
use super::interpreter::Frame;
use super::opcodes::Instr;
use super::verify::{verify_module, VerifyError};
use crate::frontend;
use crate::frontend::ast::{FunctionDecl, Program, Stmt};
use crate::lower::semantic_to_bytecode::BytecodeLowerer;
use crate::reference::interpreter::Value;

/// One cache entry: the source text and the verified module compiled from it.
#[derive(Debug, Clone)]
struct CacheEntry {
    source: String,
    /// Strictness the body was lowered with (a direct eval inherits its
    /// caller's; an indirect eval is always sloppy). Part of the cache key:
    /// the same source lowers differently in the two modes.
    strict: bool,
    new_target_ok: bool,
    /// Which [[HomeObject]] a direct eval's `super` reads (see
    /// `vm::helpers::SUPER_ROUTE_*`); part of the cache key because the same
    /// source lowers differently per route.
    super_route: u8,
    global_script: bool,
    /// Private names visible at the eval site (`#m` spellings, innermost
    /// class first). Part of the cache key: the same source parses
    /// differently depending on which names are in scope — `eval("this.#m")`
    /// is a SyntaxError outside a class that declares `#m`.
    private_names: Vec<String>,
    module: BytecodeModule,
    /// `Function.prototype.toString` [[SourceText]] for this module's
    /// functions, index-aligned with `module.functions` (see
    /// `vm::fn_source`). Retained here so a cache HIT still publishes the
    /// texts when the module is merged into a running arena.
    fn_sources: Vec<Option<Rc<str>>>,
    /// Logical access clock; ties break by position (insertion order), so
    /// eviction is fully deterministic.
    last_access: u64,
}

/// Bounded source-keyed cache of verified bytecode modules (LRU eviction).
pub struct EvalCache {
    capacity: usize,
    entries: Vec<CacheEntry>,
    access_counter: u64,
    /// Separate cache for dynamic-scope (eval-body) compiles, keyed the same
    /// way, so a source compiled as a program and as an eval body never
    /// collide.
    dynamic_entries: Vec<CacheEntry>,
    /// `fid -> [[SourceText]]` for `Function.prototype.toString`
    /// (`vm::fn_source`). Lives here rather than in a new `Interpreter`
    /// field so the bytecode arena's lifetime is unchanged; entries are
    /// validated against the function they were registered for, so a stale
    /// table can only fall back, never answer with another function's text.
    fn_sources: crate::vm::fn_source::FnSourceTable,
}

impl EvalCache {
    pub fn new(capacity: usize) -> Self {
        EvalCache {
            capacity: capacity.max(1),
            entries: Vec::new(),
            access_counter: 0,
            dynamic_entries: Vec::new(),
            fn_sources: crate::vm::fn_source::FnSourceTable::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Install `Function.prototype.toString` source text for the function
    /// arena that is about to become current: `texts[i]` describes
    /// `funcs[i]`. Entries are validated against `funcs`, so a later arena
    /// swap can only fall back, never answer with stale text.
    pub fn set_fn_sources(&mut self, texts: &[Option<Rc<str>>], funcs: &[BytecodeFunction]) {
        self.fn_sources.set(texts, funcs);
    }

    /// Register source text for functions APPENDED at `offset` by a runtime
    /// compile. Merges only append, so earlier `fid`s keep their meaning.
    pub fn extend_fn_sources(
        &mut self,
        offset: usize,
        texts: &[Option<Rc<str>>],
        funcs: &[BytecodeFunction],
    ) {
        self.fn_sources.extend(offset, texts, funcs);
    }

    /// The retained source text for `fid`, but only when the entry still
    /// describes `func`.
    pub fn fn_source(&self, fid: u32, func: &BytecodeFunction) -> Option<Rc<str>> {
        self.fn_sources.get(fid, func)
    }

    /// Number of retained source texts (diagnostics/tests).
    pub fn fn_source_count(&self) -> usize {
        self.fn_sources.len()
    }

    /// Cache lookup by exact source text; a hit refreshes the entry's LRU
    /// position (moved to the back = most recently used).
    pub fn get(&mut self, source: &str) -> Option<&BytecodeModule> {
        self.access_counter += 1;
        let now = self.access_counter;
        let i = self.entries.iter().position(|e| e.source == source)?;
        self.entries[i].last_access = now;
        let e = self.entries.remove(i);
        self.entries.push(e);
        Some(&self.entries[self.entries.len() - 1].module)
    }

    /// Compile JS source to a verified module (parse via `frontend::parse` +
    /// lower via `BytecodeLowerer` + verify via `verify_module`), cache it,
    /// and return it. A cache hit returns the same module without recompiling.
    pub fn compile(&mut self, source: &str) -> Result<BytecodeModule, String> {
        if let Some(m) = self.get(source) {
            return Ok(m.clone());
        }
        let module = compile_source(source)?;
        self.insert(source.to_string(), module.clone());
        Ok(module)
    }

    fn insert(&mut self, source: String, module: BytecodeModule) {
        if let Some(i) = self.entries.iter().position(|e| e.source == source) {
            self.entries.remove(i);
        }
        self.access_counter += 1;
        let now = self.access_counter;
        self.entries.push(CacheEntry {
            source,
            strict: false,
            new_target_ok: false,
            super_route: crate::vm::helpers::SUPER_ROUTE_NONE,
            global_script: false,
            private_names: Vec::new(),
            module,
            // `compile` (the standalone `eval_source`/`eval_and_run` API)
            // publishes no [[SourceText]]: it runs on a throwaway interpreter
            // that is never told which function is which, and a table it did
            // not validate is worse than none.
            fn_sources: Vec::new(),
            last_access: now,
        });
        // Evict the least-recently-used entry (smallest access clock; ties →
        // earliest position) until within capacity. Deterministic.
        while self.entries.len() > self.capacity {
            let mut min_i = 0;
            for i in 1..self.entries.len() {
                if self.entries[i].last_access < self.entries[min_i].last_access {
                    min_i = i;
                }
            }
            self.entries.remove(min_i);
        }
    }

    /// Compile eval/Function source in dynamic-scope mode (the source runs
    /// in the caller's scope): parse + `lower_eval_source` + verify, cached
    /// separately from program compiles.
    pub fn compile_dynamic(&mut self, source: &str, strict: bool) -> Result<BytecodeModule, String> {
        self.compile_dynamic_context(source, strict, false, crate::vm::helpers::SUPER_ROUTE_NONE, false, &[])
            .map(|(module, _texts)| module)
    }

    fn compile_dynamic_context(&mut self, source: &str, strict: bool, new_target_ok: bool, super_route: u8, global_script: bool, private_names: &[String]) -> Result<(BytecodeModule, Vec<Option<Rc<str>>>), String> {
        if let Some(i) = self
            .dynamic_entries
            .iter()
            .position(|e| e.source == source && e.strict == strict && e.new_target_ok == new_target_ok && e.super_route == super_route && e.global_script == global_script && e.private_names == private_names)
        {
            self.access_counter += 1;
            let now = self.access_counter;
            self.dynamic_entries[i].last_access = now;
            let e = self.dynamic_entries.remove(i);
            let out = (e.module.clone(), e.fn_sources.clone());
            self.dynamic_entries.push(e);
            return Ok(out);
        }
        let lowered = if global_script {
            BytecodeLowerer::lower_global_script_source_context(source, strict)
        } else {
            BytecodeLowerer::lower_eval_source_context(source, strict, new_target_ok, super_route, private_names)
        }
            .map_err(|e| format!("eval lower: {e}"))?;
        let fn_sources = lowered.fn_sources;
        let module = lowered.module;
        verify_module(&module).map_err(|errs: Vec<VerifyError>| {
            let mut s = String::from("eval: compiled module failed verification:");
            for e in &errs {
                s.push_str(&format!("\n  {e}"));
            }
            s
        })?;
        self.access_counter += 1;
        let now = self.access_counter;
        self.dynamic_entries.push(CacheEntry {
            source: source.to_string(),
            strict,
            new_target_ok,
            super_route,
            global_script,
            private_names: private_names.to_vec(),
            module: module.clone(),
            fn_sources: fn_sources.clone(),
            last_access: now,
        });
        while self.dynamic_entries.len() > self.capacity {
            let mut min_i = 0;
            for i in 1..self.dynamic_entries.len() {
                if self.dynamic_entries[i].last_access < self.dynamic_entries[min_i].last_access {
                    min_i = i;
                }
            }
            self.dynamic_entries.remove(min_i);
        }
        Ok((module, fn_sources))
    }

    /// Compile a program source WITHOUT the eval-body wrap (used by the
    /// `Function` constructor, which needs the declared function as module
    /// function 0): parse + `lower_program` + verify, cached separately.
    pub fn compile_program(&mut self, source: &str) -> Result<BytecodeModule, String> {
        if let Some(i) = self.dynamic_entries.iter().position(|e| e.source == source) {
            // reuse the dynamic cache only if it was stored as a program —
            // programs and eval bodies are cached separately, so use a
            // dedicated key prefix to avoid collisions.
            let _ = i;
        }
        let key = format!("\0program\0{source}");
        if let Some(i) = self.dynamic_entries.iter().position(|e| e.source == key) {
            self.access_counter += 1;
            let now = self.access_counter;
            self.dynamic_entries[i].last_access = now;
            let e = self.dynamic_entries.remove(i);
            self.dynamic_entries.push(e);
            return Ok(self.dynamic_entries[self.dynamic_entries.len() - 1].module.clone());
        }
        // Function constructor input must never use file-goal auto-detection.
        let prog = frontend::parse_script_only(source).map_err(|e| format!("parse: {e}"))?;
        let lowered = BytecodeLowerer::lower_program(&prog).map_err(|e| format!("lower: {e}"))?;
        let fn_sources = lowered.fn_sources;
        let module = lowered.module;
        verify_module(&module).map_err(|errs: Vec<VerifyError>| {
            let mut s = String::from("Function: compiled module failed verification:");
            for e in &errs {
                s.push_str(&format!("\n  {e}"));
            }
            s
        })?;
        self.access_counter += 1;
        let now = self.access_counter;
        self.dynamic_entries.push(CacheEntry {
            source: key,
            // A `Function` body is never strict-forced (it carries its own
            // directives); the flag only distinguishes cache entries.
            strict: false,
            new_target_ok: false,
            super_route: crate::vm::helpers::SUPER_ROUTE_NONE,
            global_script:false,
            // A `Function` body is a fresh scope: no private name is visible.
            private_names: Vec::new(),
            module: module.clone(),
            // Retained so a caller that merges this module can publish them;
            // the `Function` constructor registers its own synthesized
            // `anonymous` text for fid 0 (see `ops_async`).
            fn_sources,
            last_access: now,
        });
        while self.dynamic_entries.len() > self.capacity {
            let mut min_i = 0;
            for i in 1..self.dynamic_entries.len() {
                if self.dynamic_entries[i].last_access < self.dynamic_entries[min_i].last_access {
                    min_i = i;
                }
            }
            self.dynamic_entries.remove(min_i);
        }
        Ok(module)
    }
}

/// Merge a runtime-compiled module's functions into `base` (appended, with
/// `Closure`/`ClosureEnv` fid operands remapped by `offset`), so closures
/// created at runtime stay callable from the running module and vice versa.
/// Existing function indices are unchanged (merges only append).
pub fn merge_module(base: &BytecodeModule, extra: &BytecodeModule, offset: usize) -> BytecodeModule {
    let mut functions = base.functions.clone();
    for f in &extra.functions {
        let mut f2 = f.clone();
        for b in &mut f2.blocks {
            for i in &mut b.instrs {
                match i {
                    Instr::Closure { fid, .. } | Instr::ClosureEnv { fid, .. } => {
                        *fid += offset as u32;
                    }
                    _ => {}
                }
            }
        }
        functions.push(f2);
    }
    BytecodeModule {
        version: base.version,
        functions,
        entry: base.entry,
    }
}

impl super::interpreter::Interpreter {
    /// The `eval rd, rs` op (string source): compile the source in
    /// dynamic-scope mode, merge its functions into the running module, and
    /// push a frame for the eval body whose env is `env` (the caller's
    /// current env for direct eval; None → global env for indirect eval) and
    /// whose `this` is `this_val`. Returns `Ok(true)` when the frame was
    /// pushed (`rd` is written when it returns, like `Call`); `Ok(false)`
    /// never happens for string input (the handler covers non-strings);
    /// `Err(thrown)` is a JS value to unwind with (SyntaxError on bad
    /// source, or the eval'd code's own uncaught exception).
    /// Build the abrupt completion for a failed eval compile as a REAL
    /// `SyntaxError` object, not a `"SyntaxError: …"` string. `assert.throws(
    /// SyntaxError, …)` and `catch (e) { e instanceof SyntaxError }` both test
    /// the value's identity, so a string never satisfies them — the indirect
    /// eval `new.target` early error (test262
    /// `class/elements/*indirect-eval-err-contains-newtarget.js`) was
    /// reported as an uncaught string instead of a catchable SyntaxError.
    fn eval_syntax_error(&mut self, realm: u32, message: &str) -> Value {
        // The SyntaxError belongs to the evaluated Script's [[Realm]], even
        // when the caller is a different realm or the source is invalid.
        let error = if realm == 0 {
            self.vm_make_error("SyntaxError", message)
        } else {
            self.vm_make_error_for_realm(realm, "SyntaxError", message)
        };
        match error {
            Ok(v) => v,
            // A refusal is still better than a wrong answer: fall back to the
            // rendered string form (which `uncaught_err` still types).
            Err(_) => Value::String(format!("SyntaxError: {message}").into()),
        }
    }

    pub fn vm_eval(
        &mut self,
        src: &str,
        env: Option<Value>,
        this_val: Value,
        strict: bool,
    ) -> Result<bool, Value> {
        self.vm_eval_context(src, env, this_val, strict, None, crate::vm::helpers::SUPER_ROUTE_NONE)
    }

    pub(crate) fn vm_eval_global_script(&mut self,src:&str,lexical:Value,global:Value)->Result<bool,Value>{
        self.vm_eval_context_goal(src,Some(lexical),global,false,None,crate::vm::helpers::SUPER_ROUTE_NONE,true)
    }

    pub(crate) fn vm_eval_context(&mut self, src: &str, env: Option<Value>, this_val: Value, strict: bool, new_target: Option<Value>, super_route: u8) -> Result<bool, Value> {
        self.vm_eval_context_goal(src,env,this_val,strict,new_target,super_route,false)
    }

    fn vm_eval_context_goal(&mut self, src: &str, env: Option<Value>, this_val: Value, strict: bool, new_target: Option<Value>, super_route: u8, global_script:bool) -> Result<bool, Value> {
        let realm = self.vm_eval_home_realm(&env);
        // ES AllPrivateNamesValid: the eval'd text may reference the private
        // names the enclosing classes declare. They are published on each
        // class env by the lowering (`«privnames»`), so the union over the
        // caller's env chain is exactly the set the parser must accept.
        let private_names = self.vm_eval_private_names();
        let (eval_mod, eval_fn_sources) = match self.eval_cache.compile_dynamic_context(src, strict, new_target.is_some(), super_route, global_script, &private_names) {
            Ok(pair) => pair,
            Err(e) => return Err(self.eval_syntax_error(realm, &e)),
        };
        let base = match self.module.clone() {
            Some(b) => b,
            None => return Err(self.eval_syntax_error(realm, "eval with no module")),
        };
        let offset = base.functions.len();
        let merged = merge_module(&base, &eval_mod, offset);
        if let Err(errs) = verify_module(&merged) {
            return Err(self.eval_syntax_error(realm, &format!("eval verify failed: {errs:?}")));
        }
        // `Function.prototype.toString` (ES §20.2.4.6 [[SourceText]]): the
        // eval text's own functions keep the exact span the parser recorded
        // when it was parsed, at the `fid`s the merge just appended. Entries
        // are validated against `merged.functions`, so a later arena swap can
        // only fall back — never answer with another function's text.
        self.eval_cache
            .extend_fn_sources(offset, &eval_fn_sources, &merged.functions);
        let end=u32::try_from(merged.functions.len()).map_err(|_|self.eval_syntax_error(realm, "eval function arena overflow"))?;
        let start=u32::try_from(offset).map_err(|_|self.eval_syntax_error(realm, "eval function offset overflow"))?;
        if let Err(reason)=self.vm_register_realm_functions(realm,start,end){
            return Err(self.eval_syntax_error(realm, &reason));
        }
        let entry_fid = offset as u32 + eval_mod.entry;
        let entry_fn = match merged.functions.get(entry_fid as usize) {
            Some(f) => f.clone(),
            None => return Err(self.eval_syntax_error(realm, "eval entry out of range")),
        };
        // ES ImportCall evaluation step 1: `import(…)` resolves against the
        // referencing script or module. While a module body runs,
        // `active_module_unit` names it and the module branch of
        // `script_import_binding_phase` answers — a linked module graph
        // published that referrer when it registered the unit's path. A
        // plain Script or a standalone module entry has no module referrer,
        // so publish the host's active script here: without it an import
        // that exists solely inside the eval'd text threw
        // `ReferenceError: «dynamic-import» is not defined`, because the
        // module env owns that binding only for a *top-level* dynamic
        // `import(…)` (which the parser's scan can see). The publication is
        // idempotent and inert for eval text with no import call.
        if eval_source_has_dynamic_import(src) {
            self.ensure_script_import_owner();
        }
        let frame = Frame {
            func: entry_fid,
            regs: vec![Value::Undefined; entry_fn.register_count as usize],
            pc: Pc::new(0, 0),
            handlers: entry_fn.handlers.clone(),
            pending: None,
            this_val,
            env,
            ctor_this: None,
            self_closure: None,
            yields: Vec::new(),
            args: Vec::new(),
            ctor_class: None,
            new_target_override: new_target,
            super_initialized: false,
            is_super_ctor_call: false,
            env_stack: Vec::new(),
            tpk_obj: None,
            tpk_stage: None,
            pending_mcall: None,
            pending_iter_proto: None,
            pending_collection: Vec::new(),
            pending_reflect: Vec::new(),
            is_iter_close: false,
            iter_close_throwing: false,
            ret_promise: None,
            gen_obj: None,
            is_gen_resume: false,
            gen_start: false,
        };
        self.module = Some(Rc::new(merged));
        self.frames.push(frame);
        Ok(true)
    }
}

/// Whether eval/`Function` source text contains a dynamic-import call:
/// `import(…)`, or the proposal forms `import.defer(…)` / `import.source(…)`
/// (which the parser rewrites to the same host import binding).
///
/// Deliberately conservative and textual — the same philosophy as the
/// parser's `Program::has_eval_string_dynamic_import`: an `import(` inside
/// an eval string is invisible to the top-level parse, so the referrer has
/// to be published from the text itself. A false positive only publishes an
/// inert referrer (it is consulted solely by a `«dynamic-import»` lookup),
/// never a wrong answer.
fn eval_source_has_dynamic_import(src: &str) -> bool {
    let bytes = src.as_bytes();
    let mut search = 0usize;
    while let Some(rel) = src[search..].find("import") {
        let at = search + rel;
        let after = at + "import".len();
        search = after;
        // A standalone `import` token: not glued to a longer identifier on
        // either side (`important`, `myimport`, `import$x`).
        if at
            .checked_sub(1)
            .map(|i| bytes[i])
            .is_some_and(|p| p.is_ascii_alphanumeric() || p == b'_' || p == b'$')
        {
            continue;
        }
        if bytes
            .get(after)
            .copied()
            .is_some_and(|n| n.is_ascii_alphanumeric() || n == b'_' || n == b'$')
        {
            continue;
        }
        let rest = src[after..].trim_start();
        if rest.starts_with('(') || rest.starts_with(".defer(") || rest.starts_with(".source(") {
            return true;
        }
    }
    false
}

/// Parse + lower + verify one source string into a module whose entry function
/// returns the program's eval completion value.
fn compile_source(source: &str) -> Result<BytecodeModule, String> {
    let prog = frontend::parse(source).map_err(|e| format!("eval parse: {e}"))?;
    let wrapped = wrap_as_eval_body(&prog);
    let lowered =
        BytecodeLowerer::lower_program(&wrapped).map_err(|e| format!("eval lower: {e}"))?;
    let mut module = lowered.module;
    // The wrapped program is a single function declaration `__eval_body__`,
    // which `lower_program` places at function index 0; the `<main>` entry it
    // picks only binds the closure and returns `undefined`. Point the entry
    // at the body so running the module yields the eval completion value.
    module.entry = 0;
    verify_module(&module).map_err(|errs: Vec<VerifyError>| {
        let mut s = String::from("eval: compiled module failed verification:");
        for e in &errs {
            s.push_str(&format!("\n  {e}"));
        }
        s
    })?;
    Ok(module)
}

/// Wrap a parsed program as `function __eval_body__() { <body> }`, turning the
/// last expression statement (if any) into `return <expr>` so the module's
/// entry returns the eval completion value.
fn wrap_as_eval_body(prog: &Program) -> Program {
    let mut body = prog.body.clone();
    if let Some(Stmt::Expr(e)) = body.last() {
        let e = e.clone();
        body.pop();
        body.push(Stmt::Return(Some(e)));
    }
    Program::new(vec![Stmt::Function(FunctionDecl { source: None,
        name: "__eval_body__".to_string(),
        params: Vec::new(),
        body,
    })])
}

/// Direct eval semantics: compile in the caller's scope — here modeled as
/// compiling to a module and running with the caller frame's env (full wiring
/// is Phase 3; this module provides the verified-compile + cache contract).
pub fn eval_source(source: &str, cache: &mut EvalCache) -> Result<BytecodeModule, String> {
    cache.compile(source)
}

/// Compile (or fetch from the cache) and run `source` in a fresh interpreter,
/// returning the eval completion value. This is the shape the
/// `FID_EVAL_COMPILE` host helper will take once the interpreter adopts it.
pub fn eval_and_run(
    source: &str,
    cache: &mut EvalCache,
) -> Result<crate::reference::interpreter::Value, String> {
    let module = eval_source(source, cache)?;
    let mut interp = super::interpreter::Interpreter::new();
    interp.run(&module)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference::interpreter::Value;

    #[test]
    fn compile_simple_source_produces_verified_module() {
        let mut cache = EvalCache::new(8);
        let m = cache.compile("1 + 2").expect("compile must succeed");
        assert!(
            verify_module(&m).is_ok(),
            "compiled module must pass the structural verifier"
        );
    }

    #[test]
    fn cache_hit_returns_same_module() {
        let mut cache = EvalCache::new(8);
        let m1 = cache.compile("let x = 3; x * 2;").unwrap();
        let m2 = cache.compile("let x = 3; x * 2;").unwrap();
        assert_eq!(m1, m2, "cache hit must return the identical module");
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn capacity_bound_evicts_oldest_deterministically() {
        let mut cache = EvalCache::new(2);
        cache.compile("1 + 1").unwrap();
        cache.compile("2 + 2").unwrap();
        assert_eq!(cache.len(), 2);
        cache.compile("3 + 3").unwrap(); // evicts "1 + 1" (least recently used)
        assert_eq!(cache.len(), 2);
        assert!(cache.get("1 + 1").is_none(), "oldest entry must be evicted");
        assert!(cache.get("2 + 2").is_some());
        assert!(cache.get("3 + 3").is_some());
        // Touch "2 + 2" (hit → most recently used), then insert a 4th source:
        // "3 + 3" is now the least recently used and must be evicted.
        assert!(cache.get("2 + 2").is_some());
        cache.compile("4 + 4").unwrap();
        assert_eq!(cache.len(), 2);
        assert!(cache.get("3 + 3").is_none());
        assert!(cache.get("2 + 2").is_some());
        assert!(cache.get("4 + 4").is_some());
    }

    #[test]
    fn malformed_source_is_err_and_not_cached() {
        let mut cache = EvalCache::new(4);
        for bad in ["let x = ;", "1 +", "function {", "}", "let 1x = 2;"] {
            assert!(cache.compile(bad).is_err(), "must reject {bad:?} cleanly (no panic)");
        }
        assert_eq!(cache.len(), 0, "failed compiles must not enter the cache");
    }

    #[test]
    fn eval_runs_in_interpreter_and_returns_completion_value() {
        let mut cache = EvalCache::new(8);
        let v = eval_and_run("1 + 2", &mut cache).expect("eval 1+2");
        assert_eq!(v, Value::Int(3));
        let v = eval_and_run("let x = 5; x * 2;", &mut cache).expect("eval statements");
        assert_eq!(v, Value::Int(10), "completion value of the last expression statement");
        let v = eval_and_run("", &mut cache).expect("empty eval");
        assert_eq!(v, Value::Undefined);
        // eval_source returns the cached, verified module.
        let m = eval_source("1 + 2", &mut cache).unwrap();
        assert!(verify_module(&m).is_ok());
        assert_eq!(cache.len(), 3);
    }

    /// The lowerer's `fn_sources` is index-aligned with `module.functions`,
    /// and the published table is validated against the function it was
    /// registered for. A MIS-ALIGNED table (a different program occupying the
    /// same function ids) must therefore answer nothing at all — answering
    /// another function's source text would be a wrong answer, which is worse
    /// than the spec's NativeFunction fallback.
    #[test]
    fn a_misaligned_fn_source_table_can_only_fall_back() {
        let a = BytecodeLowerer::lower_program(
            &frontend::parse("function f(){return 1} function g(){return 2}").expect("parse a"),
        )
        .expect("lower a");
        let b = BytecodeLowerer::lower_program(
            &frontend::parse("function h(){return 3} function k(){return 4}").expect("parse b"),
        )
        .expect("lower b");
        assert_eq!(
            a.module.functions.len(),
            b.module.functions.len(),
            "the two programs occupy the same function ids"
        );
        // The alignment contract itself: `fn_sources[i]` describes
        // `module.functions[i]` for the program's own function nodes, in
        // order; the synthesized harness stubs and `<main>` appended after
        // them are simply not described (a shorter slice).
        assert_eq!(a.fn_sources.len(), 2, "one slot per collected function node");
        assert!(
            a.fn_sources.iter().all(|t| t.is_some()),
            "a declaration carries the span the parser recorded"
        );
        let mut cache = EvalCache::new(4);
        cache.set_fn_sources(&a.fn_sources, &a.module.functions);
        assert!(cache.fn_source_count() >= 2, "both declarations registered");
        let mut checked = 0;
        for (i, text) in a.fn_sources.iter().enumerate() {
            let Some(text) = text else { continue };
            let own = &a.module.functions[i];
            let other = &b.module.functions[i];
            assert_eq!(
                cache.fn_source(i as u32, own).as_deref(),
                Some(&**text),
                "fid {i} answers its own registered text"
            );
            assert_eq!(
                cache.fn_source(i as u32, other),
                None,
                "a DIFFERENT function at fid {i} falls back instead of inheriting the text"
            );
            checked += 1;
        }
        assert!(checked >= 2, "the program's own declarations carry spans");
        let last = a.module.functions.len() - 1; // `<main>`, pushed last
        assert!(
            cache
                .fn_source(last as u32, &a.module.functions[last])
                .is_none(),
            "a synthesized function (<main>) has no source text and falls back"
        );
    }
}
