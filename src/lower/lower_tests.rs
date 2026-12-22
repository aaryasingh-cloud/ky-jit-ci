//! Lowerer conformance tests — Phase C (frontend → bytecode path).
//!
//! Covers, over the public APIs only:
//!   1. Oxc adapter (`frontend::oxc_adapter`) vs the custom parser
//!      (`frontend::parse`) differential on the declared subset: both must
//!      accept, and the resulting structures must agree (top-level statement
//!      tags, program-scope bindings, closure list). Known divergences
//!      (try/catch/throw absent from the custom parser) are pinned in their
//!      own test so they stay visible.
//!   2. `semantic_to_bytecode::BytecodeLowerer` output passes
//!      `vm::verify::verify_module` (Phase C tie-in: lowerer output is
//!      verifier-clean).
//!   3. TDZ in lowering — documents the known gap (no ReferenceError).
//!   4. Determinism: same source lowered twice → byte-identical encoding.
//!   5. Interpreter end-to-end: lower → verify → `vm::interpreter::Interpreter`
//!      → assert the result `Value`.
//!   6. Error cases: malformed source → parse `Err`, unsupported constructs →
//!      clean lower `Err`; no panics anywhere.

#![cfg(test)]

use super::semantic_to_bytecode::{BytecodeLowerer, LoweredModule};
use crate::frontend::ast::{Expr, FunctionBody, Program, Stmt, VarKind};
use crate::frontend::semantic::{BindingKind, SemanticProgram, SourceKind};
use crate::frontend::{self, oxc_adapter};
use crate::reference::interpreter::Value;
use crate::vm::bytecode::BytecodeModule;
use crate::vm::interpreter::Interpreter;
use crate::vm::opcodes::Instr;
use crate::vm::verify::verify_module;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Parse a lowering-test snippet.
///
/// A `return` outside every function body is an early error in the custom
/// parser (node v22.23.5: "Illegal return statement"), and most snippets
/// below end in one. Such a snippet is parsed inside a throwaway function
/// wrapper and the wrapper's body is spliced back to program level: the
/// resulting `Program` is the same statement list the snippet names, so
/// every assertion keeps the shape it was written against. Snippets that
/// already parse are returned verbatim. Mirrors `vm::source::parse_src`.
fn parse_snippet(src: &str) -> Result<Program, String> {
    match frontend::parse(src) {
        Ok(p) => Ok(p),
        Err(e) if e.contains("Illegal return statement") => {
            let wrapped = format!("function __lower_test_wrapper__() {{ {} }}", src);
            let mut wp = frontend::parse(&wrapped)?;
            let Some(Stmt::Function(f)) = wp.body.pop() else {
                return Err("lower-test wrapper function vanished".into());
            };
            wp.body = f.body;
            Ok(wp)
        }
        Err(e) => Err(e),
    }
}

/// Parse with the custom parser and lower to a verified module.
fn lower(src: &str) -> LoweredModule {
    let p = parse_snippet(src).unwrap_or_else(|e| panic!("custom parser rejected {src:?}: {e}"));
    BytecodeLowerer::lower_program(&p).unwrap_or_else(|e| panic!("lowerer rejected {src:?}: {e}"))
}

fn kind_of(k: VarKind) -> BindingKind {
    match k {
        VarKind::Let => BindingKind::Let,
        VarKind::Const => BindingKind::Const,
        VarKind::Var => BindingKind::Var,
        // `using` / `await using` are lexically scoped like `let` (ES
        // explicit-resource-management); the semantic model has no distinct
        // BindingKind for them.
        VarKind::Using | VarKind::AwaitUsing => BindingKind::Let,
    }
}

/// Top-level statement tag, using the same tag strings the Oxc adapter
/// records in `SemanticProgram::top_level`. `Stmt::Empty` maps to `None`
/// because the adapter records nothing for an empty statement.
fn top_tag(s: &Stmt) -> Option<&'static str> {
    Some(match s {
        Stmt::Expr(_) => "expr",
        Stmt::VarDecl { .. } => "var",
        Stmt::Function(_) => "function",
        Stmt::Class(_) => "class",
        Stmt::Return(_) => "return",
        Stmt::If { .. } => "if",
        Stmt::While { .. } => "while",
        Stmt::DoWhile { .. } => "do-while",
        Stmt::Switch { .. } => "switch",
        Stmt::For { .. } => "for",
        Stmt::ForOf { .. } => "for-of",
        Stmt::ForIn { .. } => "for-in",
        Stmt::Block(_) => "block",
        Stmt::Break => "break",
        Stmt::Continue => "continue",
        Stmt::Empty => return None,
        Stmt::With { .. } => "with",
        // Round 13: dedicated exception nodes (match the oxc adapter's tags).
        Stmt::Try { .. } => "try",
        Stmt::Throw(_) => "throw",
    })
}

/// Program-scope bindings of the custom AST, in source order:
/// `(kind, name)` for each top-level `var`/`let`/`const` declarator and each
/// top-level `function`/`class` declaration.
fn custom_top_bindings(p: &Program) -> Vec<(BindingKind, String)> {
    let mut out = Vec::new();
    for s in &p.body {
        match s {
            Stmt::VarDecl { kind, decls } => {
                for d in decls {
                    out.push((kind_of(*kind), d.name.clone()));
                }
            }
            Stmt::Function(fd) => out.push((BindingKind::Function, fd.name.clone())),
            Stmt::Class(c) => out.push((BindingKind::Class, c.name.clone())),
            _ => {}
        }
    }
    out
}

/// Closures of the custom AST in source (pre-)order:
/// `(name, params, is_arrow)`.
fn custom_closures(p: &Program) -> Vec<(Option<String>, Vec<String>, bool)> {
    let mut out = Vec::new();
    for s in &p.body {
        walk_stmt(s, &mut out);
    }
    out
}

fn walk_stmt(s: &Stmt, out: &mut Vec<(Option<String>, Vec<String>, bool)>) {
    match s {
        Stmt::Expr(e) => walk_expr(e, out),
        Stmt::VarDecl { decls, .. } => {
            for d in decls {
                if let Some(e) = &d.init {
                    walk_expr(e, out);
                }
            }
        }
        Stmt::Function(fd) => {
            out.push((Some(fd.name.clone()), fd.params.clone(), false));
            for st in &fd.body {
                walk_stmt(st, out);
            }
        }
        Stmt::Class(c) => {
            if let Some(sc) = &c.superclass {
                walk_expr(sc, out);
            }
            for m in &c.members {
                // The adapter records method closures with `name: None`.
                out.push((None, m.func.params.clone(), false));
                for st in &m.func.body {
                    walk_stmt(st, out);
                }
            }
        }
        Stmt::Return(opt) => {
            if let Some(e) = opt {
                walk_expr(e, out);
            }
        }
        Stmt::If { cond, then, else_ } => {
            walk_expr(cond, out);
            walk_stmt(then, out);
            if let Some(e) = else_ {
                walk_stmt(e, out);
            }
        }
        Stmt::While { cond, body } | Stmt::DoWhile { cond, body } => {
            walk_expr(cond, out);
            walk_stmt(body, out);
        }
        Stmt::Switch { disc, cases } => {
            walk_expr(disc, out);
            for c in cases {
                if let Some(t) = &c.test {
                    walk_expr(t, out);
                }
                for st in &c.body {
                    walk_stmt(st, out);
                }
            }
        }
        Stmt::For { init, cond, update, body } => {
            match init {
                crate::frontend::ast::ForInit::Var { decls, .. } => {
                    for d in decls {
                        if let Some(e) = &d.init {
                            walk_expr(e, out);
                        }
                    }
                }
                crate::frontend::ast::ForInit::Expr(e) => walk_expr(e, out),
                crate::frontend::ast::ForInit::None => {}
            }
            if let Some(c) = cond {
                walk_expr(c, out);
            }
            if let Some(u) = update {
                walk_expr(u, out);
            }
            walk_stmt(body, out);
        }
        Stmt::ForOf { binding, iterable, body, .. } => {
            if let crate::frontend::ast::ForBinding::Target(e) = binding {
                walk_expr(e, out);
            }
            walk_expr(iterable, out);
            walk_stmt(body, out);
        }
        Stmt::ForIn { binding, object, body } => {
            if let crate::frontend::ast::ForBinding::Target(e) = binding {
                walk_expr(e, out);
            }
            walk_expr(object, out);
            walk_stmt(body, out);
        }
        Stmt::Block(stmts) => {
            for st in stmts {
                walk_stmt(st, out);
            }
        }
        Stmt::With { obj, body } => {
            walk_expr(obj, out);
            walk_stmt(body, out);
        }
        Stmt::Try { body, catch, finally } => {
            walk_stmt(body, out);
            if let Some(c) = catch {
                walk_stmt(&c.body, out);
            }
            if let Some(f) = finally {
                walk_stmt(f, out);
            }
        }
        Stmt::Throw(e) => walk_expr(e, out),
        Stmt::Break | Stmt::Continue | Stmt::Empty => {}
    }
}

fn walk_expr(e: &Expr, out: &mut Vec<(Option<String>, Vec<String>, bool)>) {
    match e {
        Expr::Lit(_) | Expr::Var(_) => {}
        Expr::Binary { left, right, .. } => {
            walk_expr(left, out);
            walk_expr(right, out);
        }
        Expr::Unary { arg, .. } | Expr::Update { arg, .. } => walk_expr(arg, out),
        Expr::Assign { target, value, .. } => {
            walk_expr(target, out);
            walk_expr(value, out);
        }
        Expr::Ternary { cond, then, else_ } => {
            walk_expr(cond, out);
            walk_expr(then, out);
            walk_expr(else_, out);
        }
        Expr::Call { callee, args } | Expr::New { callee, args } => {
            walk_expr(callee, out);
            for a in args {
                walk_expr(a, out);
            }
        }
        Expr::Member { obj, prop, .. } => {
            walk_expr(obj, out);
            walk_expr(prop, out);
        }
        Expr::Array(elems) => {
            for el in elems {
                walk_expr(el, out);
            }
        }
        Expr::Object(props) => {
            for p in props {
                walk_expr(&p.key, out);
                walk_expr(&p.value, out);
            }
        }
        Expr::Function(fe) => {
            out.push((fe.name.clone(), fe.params.clone(), fe.is_arrow));
            match &fe.body {
                FunctionBody::Block(stmts) => {
                    for st in stmts {
                        walk_stmt(st, out);
                    }
                }
                FunctionBody::Expr(e) => walk_expr(e, out),
            }
        }
    }
}

fn oxc_top_tags(p: &SemanticProgram) -> Vec<&'static str> {
    p.top_level.iter().map(|t| t.kind).collect()
}

fn oxc_top_bindings(p: &SemanticProgram) -> Vec<(BindingKind, String)> {
    p.scopes[0]
        .bindings
        .iter()
        .map(|b| (b.kind, b.name.clone()))
        .collect()
}

fn oxc_closures(p: &SemanticProgram) -> Vec<(Option<String>, Vec<String>, bool)> {
    p.closures
        .iter()
        .map(|c| (c.name.clone(), c.params.clone(), c.is_arrow))
        .collect()
}

// ---------------------------------------------------------------------------
// 1. Oxc adapter vs custom parser — differential on the declared subset
// ---------------------------------------------------------------------------

/// Declared subset: arith, if/else, while, for, function decl + call,
/// function expr, arrow, let/const/var, object literal, array literal,
/// typeof.
const DIFF_SUBSET: &[&str] = &[
    "var a = 2 + 3 * 4; a;",
    "var x = 1; if (x < 2) { x = 10; } else { x = 20; } x;",
    "var i = 0; while (i < 5) { i = i + 1; } i;",
    "var s = 0; for (var i = 0; i < 5; i = i + 1) { s = s + i; } s;",
    "function add(x, y) { return x + y; } add(20, 22);",
    "let f = function(a, b) { return a - b; }; f(5, 3);",
    "let d = (x) => x * 2; d(21);",
    "var a = 1; let b = 2; const c = 3; a + b + c;",
    "let o = {x: 1, y: 2}; o.x + o.y;",
    "let arr = [10, 20, 30]; arr[0] + arr[2];",
    "var t = typeof 1; t;",
    "function outer(p) { function inner() { return p; } return inner(); } outer(5);",
];

#[test]
fn oxc_adapter_matches_custom_parser_on_declared_subset() {
    for src in DIFF_SUBSET {
        let custom = frontend::parse(src)
            .unwrap_or_else(|e| panic!("custom parser rejected {src:?}: {e}"));
        let oxc = oxc_adapter::parse(src)
            .unwrap_or_else(|e| panic!("oxc adapter rejected {src:?}: {e}"));
        assert_eq!(
            oxc.source_kind,
            SourceKind::Script,
            "subset source {src:?} should parse as a script"
        );

        // The adapter records a "block" tag for any block statement visited
        // while still at program scope — which includes the bodies of
        // if/while/do-while/switch (those do not push a scope; only
        // for/for-in/for-of/function/catch/with do). The custom AST has no
        // separate top-level node for those bodies, so "block" tags are
        // filtered on both sides for this comparison (none of the subset
        // sources has a bare top-level block).
        let (ct, ot): (Vec<_>, Vec<_>) = (
            custom
                .body
                .iter()
                .filter_map(top_tag)
                .filter(|t| *t != "block")
                .collect(),
            oxc_top_tags(&oxc).into_iter().filter(|t| *t != "block").collect(),
        );
        assert_eq!(ct, ot, "top-level statement tags diverge for {src:?}");

        let (cb, ob) = (custom_top_bindings(&custom), oxc_top_bindings(&oxc));
        assert_eq!(cb, ob, "program-scope bindings diverge for {src:?}");

        let (cc, oc) = (custom_closures(&custom), oxc_closures(&oxc));
        assert_eq!(cc, oc, "closure list diverges for {src:?}");
    }
}

/// KNOWN DIVERGENCE (reported, not fixed here): the custom parser has no
/// try/catch/finally/throw PARITY (fixed in round 12): the custom parser now
/// accepts all exception forms (see `lexer.rs` `Kw` and `parser.rs`
/// `parse_stmt`/`parse_try`/`parse_throw`), matching the oxc adapter.
/// (Lowering to bytecode handlers is round-13 work — ast.rs `Stmt::Try` /
/// `Stmt::Throw` + `semantic_to_bytecode` arms.)
#[test]
fn parser_parity_try_catch_finally_throw() {
    for src in [
        "try { f(); } catch (e) { g(e); } finally { h(); }",
        "try { f(); } catch { g(); }",
        "try { f(); } finally { h(); }",
        "throw new Error('x');",
    ] {
        assert!(
            oxc_adapter::parse(src).is_ok(),
            "oxc adapter should accept declared-subset {src:?}"
        );
        assert!(
            frontend::parse(src).is_ok(),
            "custom parser now accepts {src:?} (round-12 parity fix)"
        );
    }
}

// ---------------------------------------------------------------------------
// 2. Lowering → structural verifier
// ---------------------------------------------------------------------------

/// Programs inside the Phase-1 skeleton of `semantic_to_bytecode`.
const LOWER_OK: &[&str] = &[
    "var a = 2; var b = 3; return a + b;",
    "function add(x, y) { return x + y; } return add(20, 22);",
    "var i = 0; var s = 0; while (i < 5) { s = s + i; i = i + 1; } return s;",
    "var x = 1; if (x < 2) { x = 10; } else { x = 20; } return x;",
    "var s = \"hi\"; return s;",
    "var b = true; return b;",
    "return 1 < 2;",
    "var x = 5; return -x;",
    "var x = 1; return !x;",
    "return 7 % 3;",
    "var x = 1.5; var y = 2.5; return x * y;",
    // NB: no `return` inside an if/while branch (the lowerer's `lower_if`
    // debug_asserts assume each branch seals exactly one block), and no
    // recursion — a function's own name is not bound inside its body yet
    // ("unknown function" error).
    "function f(n) { var r = 0; if (n < 2) { r = n; } else { r = n * 2; } return r; } return f(10);",
];

#[test]
fn lowered_modules_pass_structural_verifier() {
    for src in LOWER_OK {
        let lm = lower(src);
        verify_module(&lm.module)
            .unwrap_or_else(|errs| panic!("verify_module rejected {src:?}: {errs:?}"));
    }
}

// ---------------------------------------------------------------------------
// 3. TDZ in lowering — known gap, pinned as measured
// ---------------------------------------------------------------------------

/// TDZ IS ENFORCED (fixed in round 11): `semantic_to_bytecode` emits
/// `Instr::Tdz` at scope entry for let/const and `Instr::CheckTDZ` on every
/// lexical read, so a read that runs BEFORE the declaration raises a runtime
/// ReferenceError through the handler table — matching ECMA-262
/// GetBindingValue (node v22 throws `ReferenceError: Cannot access 'x'
/// before initialization`).
///
/// `let x;` (no initializer) is not itself a TDZ read: the declaration
/// initializes the binding to `undefined` (node v22.23.5 agrees), so the
/// read after it answers `undefined`, exactly like `var y;`.
#[test]
fn tdz_let_read_before_declaration_throws_runtime_reference_error() {
    let lm = lower("return x; let x = 1;");
    let has_tdz = lm
        .module
        .functions
        .iter()
        .flat_map(|f| f.blocks.iter())
        .flat_map(|b| b.instrs.iter())
        .any(|i| matches!(i, Instr::Tdz { .. } | Instr::CheckTDZ { .. }));
    assert!(has_tdz, "expected a lexical read to emit Instr::Tdz/CheckTDZ");
    let mut vm = Interpreter::new();
    let err = vm
        .run(&lm.module)
        .expect_err("read before `let x = 1` must throw at runtime");
    assert!(
        err.contains("ReferenceError"),
        "expected ReferenceError, got: {err}"
    );
    // `let x;` initializes to undefined, so the read after it does not throw.
    let lm2 = lower("let x; return x;");
    let mut vm2 = Interpreter::new();
    let v = vm2.run(&lm2.module).expect("`let x; return x;` must run");
    assert_eq!(v, Value::Undefined);
}

/// `var` is NOT in TDZ: `var y; return y;` still runs to `undefined`.
#[test]
fn tdz_var_without_init_is_undefined() {
    let lm = lower("var y; return y;");
    let mut vm = Interpreter::new();
    let v = vm.run(&lm.module).expect("lowered module must run");
    assert_eq!(v, Value::Undefined);
}

/// The closed-world refusal is now split by visibility, matching node:
/// a name declared NOWHERE in the program lowers to a runtime
/// `ReferenceError` (node throws when the read executes, so a whole-program
/// refusal would fail tests node passes).
///
/// "Declared somewhere" means declared in a scope `<main>` can actually see:
/// top-level statements and the blocks/if/loops/try they contain. Names bound
/// only INSIDE a function body — parameters, locals, `catch` params — are
/// invisible to top-level code, so they are NOT part of that set. Collecting
/// them made the harness prelude's own `catch (x)` inside `assert.throws`
/// enough to turn a spec-correct runtime `ReferenceError` into a whole-program
/// compile refusal (test262 `try { x || true } catch (e) { e instanceof
/// ReferenceError }`).
#[test]
fn use_before_decl_is_a_lower_error_not_a_runtime_reference_error() {
    // Bound only as a parameter of a function: invisible here → runtime
    // ReferenceError, exactly like node.
    let p = parse_snippet("function f(yy) { return 1; } f(1); return yy;").unwrap();
    let lm = BytecodeLowerer::lower_program(&p)
        .unwrap_or_else(|e| panic!("a name bound only inside a function must lower: {e}"));
    let mut vm = Interpreter::new();
    let err = vm
        .run(&lm.module)
        .expect_err("reading an invisible binding must throw at runtime");
    assert!(
        err.contains("ReferenceError"),
        "expected ReferenceError, got: {err}"
    );
    // Bound only as a function-body local: same story.
    let p2 = parse_snippet("function g() { var zz = 1; return zz; } g(); return zz;").unwrap();
    let lm2 = BytecodeLowerer::lower_program(&p2)
        .unwrap_or_else(|e| panic!("a function-body local must lower: {e}"));
    let mut vm2 = Interpreter::new();
    let err2 = vm2
        .run(&lm2.module)
        .expect_err("reading a function-body local must throw at runtime");
    assert!(
        err2.contains("ReferenceError"),
        "expected ReferenceError, got: {err2}"
    );
    // Declared nowhere: lowers, and the read throws at run time (node).
    let p3 = parse_snippet("return y;").unwrap();
    let lm3 = BytecodeLowerer::lower_program(&p3)
        .unwrap_or_else(|e| panic!("an undeclared read must lower: {e}"));
    let mut vm3 = Interpreter::new();
    let err3 = vm3
        .run(&lm3.module)
        .expect_err("reading an undeclared name must throw at runtime");
    assert!(
        err3.contains("ReferenceError"),
        "expected ReferenceError, got: {err3}"
    );
}

// ---------------------------------------------------------------------------
// 4. Determinism
// ---------------------------------------------------------------------------

#[test]
fn lowering_is_byte_deterministic() {
    // NB: the loop body only uses registers it also redefines (the verifier's
    // def-use fixpoint is a least fixpoint, so a body that merely *reads* a
    // pre-loop register — e.g. the closure register of a call — is flagged
    // "no dominating def"; known verifier limitation, not touched here).
    let src = "function dbl(n) { var r = 0; if (n > 0) { r = n * 2; } else { r = 0 - n; } return r; } \
               var t = dbl(21); \
               var s = 0; var i = 0; while (i < 10) { s = s + i * 2; i = i + 1; } \
               if (s > 0) { s = s + 1; } else { s = 0; } return s;";
    let e1 = lower(src).module.encode();
    let e2 = lower(src).module.encode();
    assert_eq!(e1, e2, "same source must lower to byte-identical bytecode");
    // Encode → decode roundtrip is faithful.
    let m = BytecodeModule::decode(&e1).expect("decode");
    assert_eq!(m, lower(src).module);
}

// ---------------------------------------------------------------------------
// 5. Interpreter end-to-end
// ---------------------------------------------------------------------------

/// Note: `lower_program`'s `<main>` returns its own fresh `Undef` register
/// unless the source has a top-level `return`, so the end-to-end programs
/// below use `return <expr>;` to observe a value (the top-level
/// expression-statement completion value is not modelled yet).
#[test]
fn interpreter_end_to_end_arithmetic() {
    let lm = lower("var a = 2; var b = 3; return a + b;");
    verify_module(&lm.module).expect("verifier-clean");
    let mut vm = Interpreter::new();
    let v = vm.run(&lm.module).expect("must run");
    assert_eq!(v, Value::Int(5));
}

#[test]
fn interpreter_end_to_end_function_call() {
    let lm = lower("function add(x, y) { return x + y; } return add(20, 22);");
    let mut vm = Interpreter::new();
    assert_eq!(vm.run(&lm.module).unwrap(), Value::Int(42));
}

#[test]
fn interpreter_end_to_end_loop_and_if_else_call() {
    let lm = lower("var i = 0; var s = 0; while (i < 5) { s = s + i; i = i + 1; } return s;");
    let mut vm = Interpreter::new();
    assert_eq!(vm.run(&lm.module).unwrap(), Value::Int(10));

    // if/else inside a called function: g(10) → 10 > 3 → 10 - 3 = 7.
    let lm = lower(
        "function g(x) { var r = x; if (x > 3) { r = x - 3; } else { r = x + 3; } return r; } return g(10);",
    );
    let mut vm = Interpreter::new();
    assert_eq!(vm.run(&lm.module).unwrap(), Value::Int(7));
}

// ---------------------------------------------------------------------------
// 6. Error cases — clean errors, no panics
// ---------------------------------------------------------------------------

#[test]
fn malformed_source_is_a_parse_error_not_a_panic() {
    for src in [
        "let x = ;",
        "function f( {",
        "let x = \"abc",
        "if (x { }",
        "1 +",
        "}",
        "let 1x = 2;",
        "class {",
    ] {
        assert!(frontend::parse(src).is_err(), "custom parser accepted {src:?}");
        assert!(oxc_adapter::parse(src).is_err(), "oxc adapter accepted {src:?}");
    }
}

#[test]
fn unsupported_constructs_are_clean_lower_errors_not_panics() {
    // All of these parse with the custom parser but sit outside the Phase-1
    // skeleton of `semantic_to_bytecode`; each must surface as `Err`.
    // (Update exprs, compound assignment and ternaries ARE lowered now —
    // pinned by the source_update_*/source_compound_*/source_ternary_* tests
    // in vm::taxonomy.)
    for src in [
        "class C { @dec m() {} }",    // decorated class MEMBER (clean refusal)
        // (class declarations ARE lowered now — pinned by the
        // source_class_* tests in vm::taxonomy)
        // (`with` IS lowered now — dynamic scope via push_with_env/
        // get_env_strict, pinned by the with_statement_dynamic_scope tests
        // in vm::taxonomy)
        // (an undeclared read is NOT a lower error any more: it lowers to a
        // runtime ReferenceError, pinned by
        // use_before_decl_is_a_lower_error_not_a_runtime_reference_error)
        // (a CLASS-LEVEL decorator IS lowered now — `@dec class C {}`
        // evaluates the decorator expression and applies its result, pinned
        // by class_level_decorators_lower_and_run below)
    ] {
        let p = parse_snippet(src).unwrap_or_else(|e| panic!("should parse {src:?}: {e}"));
        // `LoweredModule` is not `Debug`, so match instead of `unwrap_err`.
        let err = match BytecodeLowerer::lower_program(&p) {
            Ok(_) => panic!("lowerer unexpectedly accepted {src:?}"),
            Err(e) => e,
        };
        assert!(!err.is_empty(), "error message for {src:?} must be non-empty");
    }
}

#[test]
fn literals_and_member_access_now_lower() {
    // These used to be clean lowerer rejections; the VM lowerer now lowers
    // object/array literals and member access, so they must produce a
    // verified module (and run) instead of an `Err`.
    for src in [
        "let o = {a: 1};",
        "let a = [1, 2];",
        "var o = {a: 1}; return o.a;",
    ] {
        let p = parse_snippet(src).unwrap_or_else(|e| panic!("should parse {src:?}: {e}"));
        let lm = BytecodeLowerer::lower_program(&p)
            .unwrap_or_else(|e| panic!("lowerer must accept {src:?}: {e}"));
        verify_module(&lm.module)
            .unwrap_or_else(|e| panic!("module for {src:?} must verify: {e:?}"));
        let mut vm = Interpreter::new();
        let _ = vm
            .run(&lm.module)
            .unwrap_or_else(|e| panic!("module for {src:?} must run: {e}"));
    }
}

#[test]
fn class_level_decorators_lower_and_run() {
    // A class-level decorator is evaluated in the enclosing scope, in source
    // order, and the finished class object is handed to each decorator in
    // REVERSE list order; an `undefined` result keeps the class. Only the
    // class-level form is lowered — a decorated member still refuses.
    let src = r#"
var log = [];
function tag(n) { return function (c) { log.push(n); return undefined; }; }
@tag("a") @tag("b") class K {}
var Z = @(function (c) { return class Q {}; }) class {};
if (log.join(",") !== "b,a") { throw new Error("decorator order: " + log.join(",")); }
if (Z.name !== "Q") { throw new Error("replacement class not bound: " + Z.name); }
if (typeof K !== "function") { throw new Error("kept class is not a function: " + typeof K); }
"#;
    let p = parse_snippet(src).unwrap_or_else(|e| panic!("should parse: {e}"));
    let lm = BytecodeLowerer::lower_program(&p)
        .unwrap_or_else(|e| panic!("lowerer must accept a decorated class: {e}"));
    verify_module(&lm.module)
        .unwrap_or_else(|e| panic!("module must verify: {e:?}"));
    let mut vm = Interpreter::new();
    vm.run(&lm.module)
        .unwrap_or_else(|e| panic!("module must run: {e}"));
}

// ---------------------------------------------------------------------------
// 7. Compound assignment through a materialised environment Reference
// ---------------------------------------------------------------------------

#[test]
fn compound_assignment_writes_the_reference_not_a_later_shadow() {
    // ES PutValue writes the binding the Reference was created against, even
    // when a direct `eval("var x = …")` installs a more local shadow binding
    // while the right-hand side evaluates (test262
    // language/expressions/compound-assignment/S11.13.2_A6.{5,9,10}_T1.js).
    // node v22.23.5 reports the shadow here too (4/5/5); the spec — and this
    // engine — report 2/4/4.
    let src = r#"
function outer() {
  var x = 5;
  var read = function () { return x; };
  var r = (function () {
    x -= (eval("var x = 2;"), 1);
    return x;
  })();
  return r * 100 + x * 10 + read();
}
return outer();
"#;
    let lm = lower(src);
    verify_module(&lm.module).expect("verifier-clean");
    let mut vm = Interpreter::new();
    // r = 2 (the shadow), x = 4 (the referenced binding), read() = 4.
    assert_eq!(vm.run(&lm.module).unwrap(), Value::Int(244));
}

#[test]
fn compound_assignment_on_a_free_name_still_writes_the_binding() {
    // The ordinary cases the materialised reference must not disturb: a
    // `var` global, a `let` global, and a captured local, each written from
    // inside a closure. node v22.23.5 agrees on all three.
    let src = r#"
var q = 1;
function k() { q += 2; }
k();
let e = 1;
function u() { e += 4; }
u();
function nested() {
  var y = 7;
  function inner() { y -= 6; }
  inner();
  return y;
}
return q * 100 + e * 10 + nested();
"#;
    let lm = lower(src);
    verify_module(&lm.module).expect("verifier-clean");
    let mut vm = Interpreter::new();
    // q = 3, e = 5, y = 1.
    assert_eq!(vm.run(&lm.module).unwrap(), Value::Int(351));
}

#[test]
fn compound_assignment_inside_a_with_closure_writes_the_with_object() {
    // A closure lexically inside a `with` body keeps the `«with»` wrapper in
    // its [[Environment]], so a free name resolves against the with-object
    // first — the materialised-reference path must NOT bypass that (node:
    // v stays 5, o.v becomes 2).
    let src = r#"
var v = 5;
var o = { v: 1 };
var f;
with (o) { f = function () { v += 1; }; }
f();
return v * 10 + o.v;
"#;
    let lm = lower(src);
    verify_module(&lm.module).expect("verifier-clean");
    let mut vm = Interpreter::new();
    assert_eq!(vm.run(&lm.module).unwrap(), Value::Int(52));
}

#[test]
fn a_closure_inside_a_with_body_cannot_overwrite_an_immutable_binding() {
    // A closure lexically inside a `with` body keeps the `«with»` wrapper in
    // its [[Environment]], so a write to a free name the with-object does
    // NOT bind (blocked by `@@unscopables`) resolves outward to the
    // enclosing binding. When that binding is a `const`, PutValue is a
    // TypeError (node throws even in sloppy code) — it must never silently
    // create a sloppy global property, which is what the env-chain write did
    // before the declaration published its `«const»` marker.
    let src = r#"
const x = 1;
with ({x: 100, [Symbol.unscopables]: {x: true}}) {
  var f = function () { x = 2; };
  f();
}
return x;
"#;
    let lm = lower(src);
    verify_module(&lm.module).expect("verifier-clean");
    let mut vm = Interpreter::new();
    let err = vm.run(&lm.module).unwrap_err();
    assert!(
        err.contains("Assignment to constant variable"),
        "got: {err}"
    );
}

#[test]
fn a_with_object_property_still_receives_a_closure_write() {
    // The same closure write, but the with-object DOES bind the name (no
    // `@@unscopables` block): the property receives the value and the outer
    // `const` is untouched (node: v stays 5, o.v becomes 2).
    let src = r#"
const v = 5;
var o = { v: 1 };
with (o) {
  var f = function () { v = 2; };
  f();
}
return v * 10 + o.v;
"#;
    let lm = lower(src);
    verify_module(&lm.module).expect("verifier-clean");
    let mut vm = Interpreter::new();
    assert_eq!(vm.run(&lm.module).unwrap(), Value::Int(52));
}

#[test]
fn a_closure_cannot_overwrite_an_enclosing_functions_const() {
    // Without any `with`: a closure writing an enclosing function's `const`
    // is still a TypeError (ES PutValue on an immutable binding). The
    // lower-time `«cw»` guard only covers names the writing body itself
    // declares, so the binding's env slot must carry the immutability
    // marker for the env-chain write to refuse.
    let src = r#"
function outer() {
  const c = 1;
  var f = function () { c = 2; };
  f();
  return c;
}
return outer();
"#;
    let lm = lower(src);
    verify_module(&lm.module).expect("verifier-clean");
    let mut vm = Interpreter::new();
    let err = vm.run(&lm.module).unwrap_err();
    assert!(
        err.contains("Assignment to constant variable"),
        "got: {err}"
    );
}

#[test]
fn a_closure_can_still_write_an_enclosing_functions_let() {
    // The marker is per-binding: a mutable `let` of an enclosing function
    // stays writable through the env chain.
    let src = r#"
function outer() {
  let l = 1;
  var f = function () { l = 2; };
  f();
  return l;
}
return outer();
"#;
    let lm = lower(src);
    verify_module(&lm.module).expect("verifier-clean");
    let mut vm = Interpreter::new();
    assert_eq!(vm.run(&lm.module).unwrap(), Value::Int(2));
}

#[test]
fn a_nested_function_can_capture_a_rest_parameter() {
    // A rest parameter is spelled `...subs` in the parameter list but binds
    // the plain name `subs`. A capture walk that kept the `...` prefix
    // treated the rest array as an unrelated free name and refused the whole
    // body — which is exactly what test262's own `harness/deepEqual.js`
    // (`function lazyResult(strings, ...subs)` with a nested `acceptMappers`)
    // needs, so every deepEqual test failed to compile.
    let src = r#"
function lazyResult(strings, ...subs) {
  function acceptMappers(...mappers) {
    function toString() {
      return subs.length + ":" + mappers.length;
    }
    return { toString };
  }
  return acceptMappers;
}
var r = lazyResult("a", 1, 2)(9);
return String(r);
"#;
    let lm = lower(src);
    verify_module(&lm.module).expect("verifier-clean");
    let mut vm = Interpreter::new();
    assert_eq!(vm.run(&lm.module).unwrap(), Value::String("2:1".into()));
}

// ---------------------------------------------------------------------------
// 8. Compressed source map (FINAL.md §3.1: "source-location mappings stored
//    separately/compressed")
// ---------------------------------------------------------------------------

#[test]
fn src_map_records_the_line_each_function_was_lowered_from() {
    // The AST carries a `SourceSpan` on callables only (FunctionDecl,
    // FunctionExpr, ClassDecl), so a body's provenance is the line its
    // `function`/`class` keyword is on. That is the coarsest TRUE answer,
    // which is exactly what `backend::llvm::debug::source_line_map` asks for
    // ("a guess in a line table is worse than a coarser truth"): a debugger
    // reports the right region instead of a wrong line. `<main>` has no span
    // of its own, so it records nothing rather than a fabricated line 1.
    let src = concat!(
        "var a = 1;\n", //              1
        "\n", //                         2
        "function f(x) {\n", //          3
        "  return x + a;\n", //          4
        "}\n", //                        5
        "\n", //                         6
        "var g = function () {\n", //    7
        "  return f(2);\n", //           8
        "};\n", //                       9
        "\n", //                         10
        "class C {\n", //                11
        "  m() { return 3; }\n", //      12
        "}\n", //                        13
        "\n", //                         14
        "return g() + new C().m();\n", // 15
    );
    let lm = lower(src);
    // The verifier bounds-checks every src_map entry against the instruction
    // count (verify.rs), so this also pins "no out-of-range flat index".
    verify_module(&lm.module).expect("verifier-clean");
    let mut vm = Interpreter::new();
    assert_eq!(vm.run(&lm.module).unwrap(), Value::Int(6));

    let main = &lm.module.functions[lm.module.entry as usize];
    assert!(
        main.src_map.is_empty(),
        "<main> has no span, so it records no line: {:?}",
        main.src_map
    );

    // A body's line never changes while it is lowered, so the compressed
    // table is one entry at flat index 0 — and `line_at_flat_index`'s
    // "last entry at or before" rule then resolves EVERY instruction of the
    // body to that line.
    let mut seen: Vec<(String, u32)> = Vec::new();
    for f in &lm.module.functions {
        let Some((disp, ..)) = crate::vm::helpers::decode_fn_meta(&f.name) else {
            continue;
        };
        let Some(&(flat, line)) = f.src_map.first() else { continue };
        assert_eq!(f.src_map, vec![(flat, line)], "{disp}: one entry per line change");
        assert_eq!(flat, 0, "{disp}: the first instruction is on the construct's line");
        assert!(line >= 1, "{disp}: a recorded line is a real 1-based line");
        seen.push((disp, line));
    }
    for want in [
        ("f", 3),
        // NamedEvaluation: `var g = function () {}` infers the name "g".
        ("g", 7),
        ("m", 12),
        ("constructor", 11),
    ] {
        assert!(
            seen.contains(&(want.0.to_string(), want.1)),
            "{want:?} missing from {seen:?}"
        );
    }
}

#[test]
fn src_map_survives_the_bytecode_round_trip() {
    // The map is part of the artifact (FINAL.md §3.1), so a packaged program
    // keeps its line table: encode -> decode -> same entries.
    let src = "function f(x) {\n  return x * 2;\n}\nreturn f(21);\n";
    let lm = lower(src);
    verify_module(&lm.module).expect("verifier-clean");
    let back = crate::vm::bytecode::BytecodeModule::decode(&lm.module.encode())
        .expect("module round-trips");
    assert_eq!(back.functions.len(), lm.module.functions.len());
    for (a, b) in lm.module.functions.iter().zip(back.functions.iter()) {
        assert_eq!(a.src_map, b.src_map, "src_map preserved for {}", a.name);
    }
    let f = lm
        .module
        .functions
        .iter()
        .find(|f| crate::vm::helpers::decode_fn_meta(&f.name).is_some_and(|(d, ..)| d == "f"))
        .expect("the f function");
    assert_eq!(f.src_map, vec![(0, 1)]);
}

/// A direct eval inside a class member may reference the class's private
/// names (ES AllPrivateNamesValid). The lowering publishes each class's
/// declared names on its class env (`«privnames»`), the VM walks the caller's
/// env chain to collect them, and the parser accepts them. Without that the
/// eval'd text is an undeclared-private-name SyntaxError — which is exactly
/// what the 12 `private-*-visible-to-direct-eval*` test262 tests exercise.
#[test]
fn direct_eval_sees_the_enclosing_class_private_names() {
    let src = "class C {\n  #m = 44;\n  getWithEval() { return eval(\"this.#m\"); }\n}\nreturn new C().getWithEval();\n";
    let lm = lower(src);
    verify_module(&lm.module).expect("verifier-clean");
    let mut vm = Interpreter::new();
    let v = vm.run(&lm.module).expect("the eval must resolve `#m`");
    assert_eq!(v, Value::Int(44));
}

/// The same, from a field initializer (the `-on-initializer` variants): the
/// initializer runs with the class env in scope too.
#[test]
fn direct_eval_in_a_field_initializer_sees_the_private_names() {
    let src = "class C {\n  #m = 44;\n  v = eval(\"this.#m\");\n}\nreturn new C().v;\n";
    let lm = lower(src);
    verify_module(&lm.module).expect("verifier-clean");
    let mut vm = Interpreter::new();
    let v = vm.run(&lm.module).expect("the eval must resolve `#m`");
    assert_eq!(v, Value::Int(44));
}

/// A private name declared by an UNRELATED class is not in scope: the eval is
/// still a SyntaxError, so the brand never leaks across classes.
#[test]
fn direct_eval_does_not_see_an_unrelated_class_private_names() {
    let src = "class A { #a = 1; }\nclass B { #b = 2; getX() { return eval(\"this.#a\"); } }\nreturn new B().getX();\n";
    let lm = lower(src);
    verify_module(&lm.module).expect("verifier-clean");
    let mut vm = Interpreter::new();
    let err = vm
        .run(&lm.module)
        .expect_err("`#a` is not declared by B or any enclosing class");
    assert!(
        err.contains("SyntaxError"),
        "expected a SyntaxError, got: {err}"
    );
}

/// A class declaration's OWN binding is mutable: `class C {}` followed by
/// `C = null` in the declaring scope is legal (test262
/// scope-name-lex-close). Only the class-body-internal binding — the class
/// environment's, which the lowering publishes with a `«const»` companion
/// marker — is immutable.
#[test]
fn a_class_declaration_binding_is_writable_in_its_own_scope() {
    let src = "class C { method() { return C; } }\nvar cls = C;\nC = null;\nreturn cls.prototype.method() === cls;\n";
    let lm = lower(src);
    verify_module(&lm.module).expect("verifier-clean");
    let mut vm = Interpreter::new();
    let v = vm.run(&lm.module).expect("the write must be legal");
    assert_eq!(v, Value::Bool(true));
}

/// The same name inside a method body is the IMMUTABLE class-environment
/// binding, so the write is a TypeError (test262
/// scope-name-lex-open-no-heritage).
#[test]
fn a_class_name_write_inside_a_method_is_a_type_error() {
    let src = "class C { m() { C = null; } }\nreturn new C().m();\n";
    let lm = lower(src);
    verify_module(&lm.module).expect("verifier-clean");
    let mut vm = Interpreter::new();
    let err = vm
        .run(&lm.module)
        .expect_err("the class-env binding is immutable");
    assert!(
        err.contains("TypeError") && err.contains("constant"),
        "expected the immutable-binding TypeError, got: {err}"
    );
}

/// A closure written in the heritage clause captures the class environment
/// (ES ClassDefinitionEvaluation pushes classEnv before evaluating
/// ClassHeritage), so its write to the class name is a TypeError too
/// (test262 scope-name-lex-open-heritage). The closure must be written
/// INSIDE the heritage expression — one created earlier captures the
/// enclosing scope and legitimately writes that scope's mutable binding.
#[test]
fn a_heritage_clause_closure_sees_the_immutable_class_binding() {
    let src = "var set;\nclass C extends (set = function() { C = null; }) {}\nreturn set();\n";
    let lm = lower(src);
    verify_module(&lm.module).expect("verifier-clean");
    let mut vm = Interpreter::new();
    let err = vm
        .run(&lm.module)
        .expect_err("the heritage closure writes the class-env binding");
    assert!(
        err.contains("TypeError") && err.contains("constant"),
        "expected the immutable-binding TypeError, got: {err}"
    );
}

/// The heritage closure READS the class-environment binding (the class
/// object), while a closure created before the class still reads the
/// enclosing scope's own binding (test262 scope-name-lex-open-heritage's
/// `probeBefore`/`probeHeritage` pair).
#[test]
fn a_heritage_clause_closure_reads_the_class_env_binding() {
    let src = "var before = function() { return C; };\nvar probe;\nvar C = 'outside';\nvar cls = class C extends (probe = function() { return C; }) {};\nreturn before() === 'outside' && probe() === cls;\n";
    let lm = lower(src);
    verify_module(&lm.module).expect("verifier-clean");
    let mut vm = Interpreter::new();
    let v = vm.run(&lm.module).expect("both reads must succeed");
    assert_eq!(v, Value::Bool(true));
}
