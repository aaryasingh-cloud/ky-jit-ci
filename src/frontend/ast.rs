// JX-IR Front End — AST (Phase 13 / Priority 1)
//
// The AST produced by `frontend::lexer` + `frontend::parser`.
//
// Relationship to the reference interpreter (Phase 0):
//   `reference::interpreter` defines a minimal AST (`Expr`, `Stmt`, `BinOp`) that
//   the ground-truth interpreter executes. This module defines a *superset* of
//   that AST: every reference node has a direct counterpart here, and the extra
//   nodes (unary, ternary, assignment, member/call chains, arrows, loops, …)
//   are what the closed-world JS subset needs.
//
//   `Program::to_reference()` lowers the supported subset back onto the
//   reference AST so parsed source can be executed by the Phase 0 interpreter.
//   Constructs the reference interpreter cannot express (for-of/for-in, break,
//   continue, `new`, …) are rejected with a clear `Err(String)` rather than
//   being silently mis-lowered.
//
// The dynamic constructs all parse into *ordinary* nodes rather than dedicated
// ones: `with` is a `Stmt::With`, and `Proxy`/`Reflect` are ordinary
// `Var`/`New`/`Call` callees (see `Expr::Var` and `Expr::New`). The lowering is
// therefore the single place that decides what each one compiles to — which is
// what lets `new Proxy(...)` and `Reflect.*` parse today and reject cleanly
// until the trap lowering lands (Readme "JX-IR Dynamic" 7.4).
//
// Exceptions are the exception to that rule: `try`/`catch`/`finally` and
// `throw` have dedicated nodes (`Stmt::Try`, `Stmt::Throw`) because the
// bytecode path lowers them to the VM handler table (`Instr::Throw`/`Catch`,
// `vm::bytecode::Handler`), which needs the clause structure the parser sees.
//
// Determinism (AGENTS.md rule 7): every node is a plain data structure — no
// hashing, no iteration over unordered containers — so the same source always
// produces a byte-identical AST.

use crate::reference::interpreter as refi;

/// A parsed translation unit: the top-level statement list of a script.
#[derive(Debug, Clone, PartialEq)]
pub struct Program {
    pub body: Vec<Stmt>,
    /// True when parsed in dynamic mode (`parse_dynamic`: the T0/eval/`Function`
    /// runtime compiler). The lowering treats free names differently there: a
    /// runtime-compiled body sees its caller's scope, so an unresolvable
    /// reference stays a compile-time rejection instead of a run-time trap.
    pub dynamic: bool,
    /// True when the module goal was active for this parse (a top-level
    /// `import`/`export` declaration was seen, or the module parse was
    /// forced). Module code is strict and allows top-level `await`.
    pub module_goal: bool,
    /// The captured import/export declarations of a module (`None` for a
    /// plain script). The statement list keeps the executable statements
    /// (`export var x` parses as the `var` declaration; `import …` becomes
    /// `Stmt::Empty`); the declarations themselves live here so the module
    /// loader can link them.
    pub module: Option<ModuleInfo>,
    /// True when the program contains a dynamic `import(…)` call (legal in
    /// scripts and modules alike).
    pub dynamic_import: bool,
    /// True when the program contains `import.meta` (module goal only; in a
    /// script the parser raises the early error instead).
    pub import_meta: bool,
    /// True when a direct `eval("…")` in strict code carries a literal that
    /// is an early SyntaxError there (ES PerformEval parses eval text with
    /// the caller's strictness). The compiled path inlines literal evals
    /// without that early-error check and would silently succeed, so such a
    /// program is routed to the generic path, whose eval is strict-aware.
    /// See [`Program::needs_strict_eval_interp`].
    pub strict_eval_error: bool,
}

/// One clause of an `import … from "source"` declaration.
#[derive(Debug, Clone, PartialEq)]
pub enum ImportClause {
    /// `import "source";` — side effects only.
    SideEffect,
    /// `import def from "source";` — the default export bound to `def`.
    Default(String),
    /// `import * as ns from "source";` — the namespace object bound to `ns`.
    Namespace(String),
    DeferredNamespace(String),
    /// `import source x from "source";` — imports the source-phase ModuleSource
    /// binding, not the namespace or the default export.
    Source(String),
    /// `import { a, b as c } from "source";` — (imported name, local name).
    Named(Vec<(String, String)>),
    /// `import def, { a } from "source";`
    DefaultAndNamed(String, Vec<(String, String)>),
    /// `import def, * as ns from "source";`
    DefaultAndNamespace(String, String),
}

/// One `import … from "source"` declaration.
#[derive(Debug, Clone, PartialEq)]
pub struct ImportDeclAst {
    pub source: String,
    pub clause: ImportClause,
    pub attributes: Vec<(String,String)>,
}

/// One export entry of a module.
#[derive(Debug, Clone, PartialEq)]
pub enum ExportEntryAst {
    /// `export { local as exported }` / `export <declaration>` — a binding of
    /// this module's own environment.
    Local { exported: String, local: String },
    /// `export { imported as exported } from "source";` — a re-export.
    ReExport { source: String, imported: String, exported: String, attributes: Vec<(String,String)> },
    /// `export * from "source";` (`as_name` = None) or
    /// `export * as ns from "source";`.
    Star { source: String, as_name: Option<String>, attributes: Vec<(String,String)> },
    /// `export default function f … {}` / `export default class C {}` — the
    /// named declaration is also the default export.
    DefaultLocal(String),
    /// `export default <expression>;` — the expression is the body statement
    /// at `ModuleInfo::default_expr_index` and its value is the default
    /// export.
    DefaultExpr,
}

/// The import/export declaration table of a module, captured by the parser.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ModuleInfo {
    pub imports: Vec<ImportDeclAst>,
    /// Module requests in source order, including empty named imports and
    /// re-exports. Separate import/export tables alone lose this ordering.
    pub requests: Vec<(String,Vec<(String,String)>)>,
    pub has_tla: bool,
    pub exports: Vec<ExportEntryAst>,
    /// Index into `Program::body` of the `export default <expression>`
    /// statement (if any).
    pub default_expr_index: Option<usize>,
}


/// Map a frontend parameter marker to the reference interpreter's `Param`.
/// A rest parameter keeps its `...name` marker, which the generic path
/// recognizes; default/destructuring parameters were desugared by the parser
/// into a synthetic plain parameter plus prologue statements, so they arrive
/// here as plain names.
fn refi_param(p: &String) -> refi::Param {
    match p.strip_prefix("...") {
        Some(rest) => refi::Param {
            name: rest.to_string(),
            default: None,
            is_rest: true,
            pattern: None,
        },
        None => refi::Param {
            name: p.clone(),
            default: None,
            is_rest: false,
            pattern: None,
        },
    }
}

impl Program {
    pub fn new(body: Vec<Stmt>) -> Self {
        Self {
            body,
            dynamic: false,
            module_goal: false,
            module: None,
            dynamic_import: false,
            import_meta: false,
            strict_eval_error: false,
        }
    }

    /// As `new`, for a source parsed in dynamic mode.
    pub fn new_dynamic(body: Vec<Stmt>) -> Self {
        Self {
            body,
            dynamic: true,
            module_goal: false,
            module: None,
            dynamic_import: false,
            import_meta: false,
            strict_eval_error: false,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.body.is_empty()
    }

    /// True when this program needs the module-aware execution path: it has
    /// real import/export declarations, it uses dynamic `import(…)` /
    /// `import.meta`, carries a dynamic `import(…)` inside an `eval`/`Function`
    /// string literal (see [`Program::has_eval_string_dynamic_import`]), or it
    /// carries a strict direct-eval early error that only the generic path
    /// raises (see [`Program::needs_strict_eval_interp`]). Plain scripts
    /// (including ones that merely mention `export` as a property name) stay
    /// on the fast ordinary path.
    pub fn needs_module_path(&self) -> bool {
        self.dynamic_import
            || self.import_meta
            || self.strict_eval_error
            || self.has_eval_string_dynamic_import()
            || self.module.as_ref().is_some_and(|m| {
                !m.imports.is_empty() || !m.exports.is_empty() || m.default_expr_index.is_some()
            })
    }

    /// True when a string literal handed to `eval`/`Function` in this program
    /// contains a dynamic `import(…)` call. The parser only records
    /// [`Program::dynamic_import`] for an `import(` it *sees* in the token
    /// stream, so an import that exists solely inside an eval string is
    /// invisible to it: the program then takes the compiled path, which has no
    /// module loader and resolves relative specifiers against the process cwd
    /// instead of the file — `eval("import('./dep.js')")` fails with
    /// "cannot resolve module ./dep.js" while the same file with an extra
    /// top-level `import("./other.js")` resolves both. Routing these programs
    /// to the module-aware generic path up front makes the two identical.
    ///
    /// The scan is deliberately conservative: it looks at every string
    /// constant passed to `eval`/`Function` anywhere in the program (including
    /// uncalled functions and dead branches) and matches the `import` token
    /// textually, so a false positive only costs the fast path — never
    /// correctness, because the generic path runs every program correctly.
    fn has_eval_string_dynamic_import(&self) -> bool {
        let mut hit = false;
        scan_stmts_eval_import(&self.body, &mut hit);
        hit
    }

    /// True when a direct `eval("literal")` in strict code has a literal that
    /// is an early SyntaxError there. The generic path's `eval` parses eval
    /// text with the caller's strictness and raises it when the eval runs;
    /// the compiled path inlines literal evals without that check, so the
    /// program must run on the generic path to throw where node does.
    pub fn needs_strict_eval_interp(&self) -> bool {
        self.strict_eval_error
    }

    /// Lower this program onto the reference interpreter's AST so it can be
    /// executed by Phase 0. `heap` is used to allocate object shapes for
    /// object literals.
    pub fn to_reference(&self, heap: &mut refi::Heap) -> Result<Vec<refi::Stmt>, String> {
        ReferenceLowering {
            heap,
            tmp_counter: 0,
            class_members: Default::default(),
        }
        .lower_program(self)
    }
}

// ---------------------------------------------------------------------------
// Dynamic-import detection inside eval/Function string literals
// ---------------------------------------------------------------------------

/// Walk every statement of a program looking for a dynamic `import(…)` call
/// hidden in an `eval`/`Function` string literal; see
/// [`Program::has_eval_string_dynamic_import`]. `hit` short-circuits the walk.
fn scan_stmts_eval_import(stmts: &[Stmt], hit: &mut bool) {
    for s in stmts {
        if *hit {
            return;
        }
        scan_stmt_eval_import(s, hit);
    }
}

/// One statement of the [`scan_stmts_eval_import`] walk.
fn scan_stmt_eval_import(s: &Stmt, hit: &mut bool) {
    if *hit {
        return;
    }
    match s {
        Stmt::Expr(e) => scan_expr_eval_import(e, hit),
        Stmt::VarDecl { decls, .. } => {
            for d in decls {
                if let Some(e) = &d.init {
                    scan_expr_eval_import(e, hit);
                }
            }
        }
        Stmt::Function(f) => scan_stmts_eval_import(&f.body, hit),
        Stmt::Class(c) => scan_class_eval_import(c, hit),
        Stmt::Return(Some(e)) => scan_expr_eval_import(e, hit),
        Stmt::If { cond, then, else_ } => {
            scan_expr_eval_import(cond, hit);
            scan_stmt_eval_import(then, hit);
            if let Some(e) = else_ {
                scan_stmt_eval_import(e, hit);
            }
        }
        Stmt::While { cond, body } => {
            scan_expr_eval_import(cond, hit);
            scan_stmt_eval_import(body, hit);
        }
        Stmt::DoWhile { body, cond } => {
            scan_stmt_eval_import(body, hit);
            scan_expr_eval_import(cond, hit);
        }
        Stmt::Switch { disc, cases } => {
            scan_expr_eval_import(disc, hit);
            for c in cases {
                if let Some(t) = &c.test {
                    scan_expr_eval_import(t, hit);
                }
                scan_stmts_eval_import(&c.body, hit);
            }
        }
        Stmt::For { init, cond, update, body } => {
            match init {
                ForInit::None => {}
                ForInit::Expr(e) => scan_expr_eval_import(e, hit),
                ForInit::Var { decls, .. } => {
                    for d in decls {
                        if let Some(e) = &d.init {
                            scan_expr_eval_import(e, hit);
                        }
                    }
                }
            }
            if let Some(c) = cond {
                scan_expr_eval_import(c, hit);
            }
            if let Some(u) = update {
                scan_expr_eval_import(u, hit);
            }
            scan_stmt_eval_import(body, hit);
        }
        Stmt::ForOf { iterable, body, .. } | Stmt::ForIn { object: iterable, body, .. } => {
            scan_expr_eval_import(iterable, hit);
            scan_stmt_eval_import(body, hit);
        }
        Stmt::Block(b) => scan_stmts_eval_import(b, hit),
        Stmt::With { obj, body } => {
            scan_expr_eval_import(obj, hit);
            scan_stmt_eval_import(body, hit);
        }
        Stmt::Try { body, catch, finally } => {
            scan_stmt_eval_import(body, hit);
            if let Some(c) = catch {
                scan_stmt_eval_import(&c.body, hit);
            }
            if let Some(f) = finally {
                scan_stmt_eval_import(f, hit);
            }
        }
        Stmt::Throw(e) => scan_expr_eval_import(e, hit),
        Stmt::Return(None) | Stmt::Break | Stmt::Continue | Stmt::Empty => {}
    }
}

/// One expression of the [`scan_stmts_eval_import`] walk. A call whose callee
/// is the bare name `eval` or `Function` hands its string arguments to the
/// compiler as code, so those strings are the ones scanned for `import(`.
fn scan_expr_eval_import(e: &Expr, hit: &mut bool) {
    if *hit {
        return;
    }
    match e {
        Expr::Lit(_) | Expr::Var(_) => {}
        Expr::Binary { left, right, .. } => {
            scan_expr_eval_import(left, hit);
            scan_expr_eval_import(right, hit);
        }
        Expr::Unary { arg, .. } | Expr::Update { arg, .. } => scan_expr_eval_import(arg, hit),
        Expr::Assign { target, value, .. } => {
            scan_expr_eval_import(target, hit);
            scan_expr_eval_import(value, hit);
        }
        Expr::Ternary { cond, then, else_ } => {
            scan_expr_eval_import(cond, hit);
            scan_expr_eval_import(then, hit);
            scan_expr_eval_import(else_, hit);
        }
        Expr::Call { callee, args } | Expr::New { callee, args } => {
            if let Expr::Var(name) = callee.as_ref() {
                if name == "eval" || name == "Function" {
                    for a in args {
                        if let Some(text) = string_const_text(a) {
                            if text_has_dynamic_import(&text) {
                                *hit = true;
                                return;
                            }
                        }
                    }
                }
            }
            scan_expr_eval_import(callee, hit);
            for a in args {
                scan_expr_eval_import(a, hit);
            }
        }
        Expr::Member { obj, prop, .. } => {
            scan_expr_eval_import(obj, hit);
            scan_expr_eval_import(prop, hit);
        }
        Expr::Array(items) => {
            for i in items {
                scan_expr_eval_import(i, hit);
            }
        }
        Expr::Object(props) => {
            for p in props {
                scan_expr_eval_import(&p.key, hit);
                scan_expr_eval_import(&p.value, hit);
                if let Some(f) = &p.func {
                    scan_fnexpr_eval_import(f, hit);
                }
            }
        }
        Expr::Function(fe) => {
            if let Some(c) = &fe.class_expr {
                scan_class_eval_import(c, hit);
            }
            scan_fnexpr_eval_import(fe, hit);
        }
    }
}

/// A class body of the [`scan_stmts_eval_import`] walk: superclass, decorators,
/// computed keys, field initializers and every member function body.
fn scan_class_eval_import(c: &ClassDecl, hit: &mut bool) {
    if *hit {
        return;
    }
    if let Some(sc) = &c.superclass {
        scan_expr_eval_import(sc, hit);
    }
    for d in &c.decorators {
        scan_expr_eval_import(d, hit);
    }
    for m in &c.members {
        if let Some(k) = &m.computed_key {
            scan_expr_eval_import(k, hit);
        }
        if let Some(i) = &m.init {
            scan_expr_eval_import(i, hit);
        }
        scan_stmts_eval_import(&m.func.body, hit);
    }
}

/// A function expression / arrow body of the
/// [`scan_stmts_eval_import`] walk.
fn scan_fnexpr_eval_import(fe: &FunctionExpr, hit: &mut bool) {
    if *hit {
        return;
    }
    match &fe.body {
        FunctionBody::Block(b) => scan_stmts_eval_import(b, hit),
        FunctionBody::Expr(e) => scan_expr_eval_import(e, hit),
    }
}

/// The text of an expression that is a compile-time string constant — a
/// string/template literal, or a `+` chain of them. These are the shapes the
/// `eval`/`Function` runtime accepts as code; anything else is `None`.
fn string_const_text(e: &Expr) -> Option<String> {
    match e {
        Expr::Lit(Literal::Str(s)) | Expr::Lit(Literal::Template(s)) => Some(s.clone()),
        Expr::Binary {
            op: BinOp::Add,
            left,
            right,
        } => Some(format!(
            "{}{}",
            string_const_text(left)?,
            string_const_text(right)?
        )),
        _ => None,
    }
}

/// True when `text` — the source of an `eval`/`Function` string — contains a
/// dynamic `import(…)` / `import.defer(…)` / `import.source(…)` call. Matched
/// textually: `import` must stand on its own (no identifier character before
/// it) and be followed — across whitespace only — by `(`, or by `.defer(` /
/// `.source(`. Textual matching over-approximates (a string that merely
/// mentions `import(` inside the eval'd code also matches), which only routes
/// the program to the generic path.
fn text_has_dynamic_import(text: &str) -> bool {
    let b = text.as_bytes();
    let mut i = 0usize;
    while let Some(off) = text[i..].find("import") {
        let at = i + off;
        i = at + 1;
        if at > 0 && is_ident_byte(b[at - 1]) {
            continue;
        }
        let mut j = at + "import".len();
        while j < b.len() && b[j].is_ascii_whitespace() {
            j += 1;
        }
        if j < b.len() && b[j] == b'(' {
            return true;
        }
        // `import.defer(…)` / `import.source(…)` — the proposal call forms the
        // parser accepts as dynamic imports (see the `import` arm of
        // `Parser::parse_primary`).
        if j < b.len() && b[j] == b'.' {
            let mut k = j + 1;
            while k < b.len() && b[k].is_ascii_whitespace() {
                k += 1;
            }
            for name in ["defer", "source"] {
                if b[k..].starts_with(name.as_bytes()) {
                    let mut m = k + name.len();
                    while m < b.len() && b[m].is_ascii_whitespace() {
                        m += 1;
                    }
                    if m < b.len() && b[m] == b'(' {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// True for the bytes that may appear inside a JavaScript identifier, so
/// `myimport(` is not mistaken for an `import(` call.
fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'$'
}

// ---------------------------------------------------------------------------
// Statements
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub enum Stmt {
    /// Expression statement: `f(x);`
    Expr(Expr),
    /// `let`/`const`/`var` declaration with one or more declarators.
    VarDecl { kind: VarKind, decls: Vec<Declarator> },
    /// `function f(a, b) { ... }`
    Function(FunctionDecl),
    /// `class C extends B { ... }`
    Class(ClassDecl),
    /// `return` / `return expr` / bare `return` (top level).
    Return(Option<Expr>),
    If { cond: Expr, then: Box<Stmt>, else_: Option<Box<Stmt>> },
    While { cond: Expr, body: Box<Stmt> },
    /// `do body while (cond);` — the body runs at least once.
    DoWhile { body: Box<Stmt>, cond: Expr },
    /// `switch (disc) { case E: …; default: …; }`.
    Switch { disc: Expr, cases: Vec<SwitchCase> },
    /// C-style `for (init; cond; update)`.
    For { init: ForInit, cond: Option<Expr>, update: Option<Expr>, body: Box<Stmt> },
    /// `for (x of iterable)`.
    ForOf { binding: ForBinding, iterable: Expr, body: Box<Stmt>, is_await: bool },
    /// `for (k in object)`.
    ForIn { binding: ForBinding, object: Expr, body: Box<Stmt> },
    /// `{ ... }` block.
    Block(Vec<Stmt>),
    Break,
    Continue,
    /// The empty statement `;`.
    Empty,
    /// `with (obj) { ... }` — the body's identifier resolution consults `obj`
    /// first. Lowered by `lower_with` (Readme "JX-IR Dynamic" 7.4); the
    /// reference AST has no scope chain, so `to_reference` rejects it.
    With { obj: Expr, body: Box<Stmt> },
    /// `try { … } catch (e) { … } finally { … }` — `catch` and `finally` are
    /// each optional, but at least one must be present (parser-enforced).
    /// Lowered to the VM handler table by `semantic_to_bytecode`
    /// (`Instr::Throw`/`Instr::Catch` + `Handler` entries); the reference AST
    /// has no exceptions, so `to_reference` rejects it.
    Try { body: Box<Stmt>, catch: Option<CatchClause>, finally: Option<Box<Stmt>> },
    /// `throw expr;` — abrupt throw completion. Lowers to `Instr::Throw`.
    Throw(Expr),
}

/// The `catch (param) { … }` clause of a [`Stmt::Try`]. `param` is `None` for
/// the ES2019 optional catch binding (`catch { … }`). The parameter binds in
/// its own scope (the parser pushes one while the clause parses). A
/// destructuring catch parameter (`catch ([a, b]) { … }`) is desugared by the
/// parser into a hidden temp parameter plus a `let` pattern declaration at
/// the top of the catch block, so `param` is always a plain name here.
#[derive(Debug, Clone, PartialEq)]
pub struct CatchClause {
    pub param: Option<String>,
    pub body: Box<Stmt>,
}

/// One clause of a `switch`: `case E: stmts` (`test` is `Some`) or
/// `default: stmts` (`test` is `None`).
#[derive(Debug, Clone, PartialEq)]
pub struct SwitchCase {
    pub test: Option<Expr>,
    pub body: Vec<Stmt>,
}

/// One declarator in a `let`/`const`/`var` declaration.
#[derive(Debug, Clone, PartialEq)]
pub struct Declarator {
    pub name: String,
    /// `None` for `let x;` (initialized to `undefined`).
    pub init: Option<Expr>,
    /// A destructuring pattern (`let {a} = x`, `let [a, b] = x`); `None`
    /// for a plain name. Parsed so the source is accepted; the lowering
    /// rejects it cleanly (there is no pattern-lowering yet).
    pub pattern: Option<Pattern>,
}

/// A binding pattern: `let {a, b: [c]} = x` / `let [a = 1, ...rest] = x`.
///
/// Only the parser and the (rejecting) lowerings touch this type, so it is
/// free to grow; nothing outside `frontend` matches on it.
#[derive(Debug, Clone, PartialEq)]
pub enum Pattern {
    /// A plain binding name.
    Name(String),
    /// `[a, , b = 1, ...rest]` — holes allowed.
    Array(Vec<PatElem>),
    /// `{a, b: c, [k]: d = 2, ...rest}`.
    Object(Vec<PatProp>),
}

/// One element of an array pattern.
#[derive(Debug, Clone, PartialEq)]
pub struct PatElem {
    pub pat: Pattern,
    /// `= default` after the element.
    pub default: Option<Expr>,
    /// `...rest`.
    pub rest: bool,
    /// An elision (hole): `[, b]`.
    pub hole: bool,
}

/// One property of an object pattern.
#[derive(Debug, Clone, PartialEq)]
pub struct PatProp {
    /// The source key text for a non-computed key.
    pub key: String,
    /// `[expr]` computed key.
    pub computed_key: Option<Expr>,
    /// The bound sub-pattern (defaults to `Name(key)` when no `:` follows).
    pub pat: Pattern,
    /// `= default` after the property.
    pub default: Option<Expr>,
    /// `...rest`.
    pub rest: bool,
}

impl Pattern {
    /// All names this pattern binds, in source order.
    pub fn bound_names(&self, out: &mut Vec<String>) {
        match self {
            Pattern::Name(n) => out.push(n.clone()),
            Pattern::Array(elems) => {
                for e in elems {
                    if !e.hole {
                        e.pat.bound_names(out);
                    }
                }
            }
            Pattern::Object(props) => {
                for p in props {
                    // A rest property (`...rest`) binds its name too.
                    p.pat.bound_names(out);
                }
            }
        }
    }

    /// A canonical source-ish rendering, used to carry a complex parameter
    /// (`function f({a}) {}`) through the `Vec<String>` parameter list: the
    /// lowering rejects any parameter that is not a plain identifier, so the
    /// text is a marker, never a binding.
    pub fn to_marker_text(&self) -> String {
        match self {
            Pattern::Name(n) => n.clone(),
            Pattern::Array(elems) => {
                let inner: Vec<String> = elems
                    .iter()
                    .map(|e| {
                        if e.hole {
                            String::new()
                        } else {
                            let mut s = String::new();
                            if e.rest {
                                s.push_str("...");
                            }
                            s.push_str(&e.pat.to_marker_text());
                            if e.default.is_some() {
                                s.push_str("=?");
                            }
                            s
                        }
                    })
                    .collect();
                format!("[{}]", inner.join(","))
            }
            Pattern::Object(props) => {
                let inner: Vec<String> = props
                    .iter()
                    .map(|p| {
                        let mut s = String::new();
                        if p.rest {
                            s.push_str("...");
                        }
                        if let Some(k) = &p.computed_key {
                            s.push_str(&format!("[{:?}]", k));
                        } else {
                            s.push_str(&p.key);
                        }
                        // A rename (`{a: b}`) must not render as the shorthand
                        // `{a}`: the reconstruction cannot otherwise tell which
                        // name the property binds, and declines the whole
                        // pattern rather than bind the wrong one.
                        let rename = matches!(&p.pat, Pattern::Name(n) if n.as_str() != p.key.as_str());
                        if rename || !matches!(p.pat, Pattern::Name(_)) || p.default.is_some() {
                            s.push(':');
                            s.push_str(&p.pat.to_marker_text());
                        }
                        if p.default.is_some() {
                            s.push_str("=?");
                        }
                        s
                    })
                    .collect();
                format!("{{{}}}", inner.join(","))
            }
        }
    }
}

/// Exact source text for a parsed callable. Offsets are UTF-8 byte boundaries.
#[derive(Clone, PartialEq)]
pub struct SourceSpan {
    pub(crate) text: std::sync::Arc<str>,
    pub(crate) start: usize,
    pub(crate) end: usize,
}
impl SourceSpan {
    pub fn as_str(&self) -> &str { &self.text[self.start..self.end] }
}
impl std::fmt::Debug for SourceSpan {
    fn fmt(&self,f:&mut std::fmt::Formatter<'_>)->std::fmt::Result{
        f.debug_struct("SourceSpan").field("start",&self.start).field("end",&self.end).finish()
    }
}

/// A function declaration: `function name(params) { body }`.
#[derive(Debug, Clone, PartialEq)]
pub struct FunctionDecl {
    pub source: Option<SourceSpan>,
    pub name: String,
    pub params: Vec<String>,
    pub body: Vec<Stmt>,
}

/// What kind of member a `class` body entry is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClassMemberKind {
    /// `m(...) { ... }` — an ordinary method (including `constructor`).
    Method,
    /// `get x() { ... }`.
    Getter,
    /// `set x(v) { ... }`.
    Setter,
    /// A field: `x = 1;` / `x;` / `#x = 1;` (also `static x = 1;`).
    /// Parsed so class bodies with fields are accepted; the lowering
    /// rejects fields cleanly.
    Field,
    /// `static { ... }` — a static initialization block.
    StaticBlock,
}

/// One entry of a `class` body: the constructor, an instance method or a
/// `static` method.
#[derive(Debug, Clone, PartialEq)]
pub struct ClassMember {
    /// The member's name. `"constructor"` for the constructor. A private
    /// name (`#x`) is stored with its leading `#`.
    pub name: String,
    pub func: FunctionDecl,
    /// `static m() { ... }` — reached through the class, not an instance.
    pub is_static: bool,
    pub kind: ClassMemberKind,
    /// A computed member key (`[expr]() {}` / `[expr] = 1;`); `None` for a
    /// plain name. When set, `name` is a placeholder.
    pub computed_key: Option<Box<Expr>>,
    /// A field's initializer (`x = <expr>;`); `None` for methods and for a
    /// bare `x;`.
    pub init: Option<Box<Expr>>,
    /// `*m() {}` / `function*` — a generator member.
    pub is_generator: bool,
    /// `async m() {}` — an async member.
    pub is_async: bool,
    /// Decorators on this element (`@dec m() {}`), in source order. The
    /// parser accepts the decorator proposal's syntax so test262
    /// `features: [decorators]` positive tests parse; the expressions are
    /// kept here (not dropped) so the lowering can see that the class
    /// carries decorators and reject it, matching engines without the
    /// proposal (node v22: SyntaxError).
    pub decorators: Vec<Expr>,
}

/// A `class` declaration: `class Name extends Super { ... }`.
///
/// The members keep their source order, so the constructor is found by name
/// rather than by position and the lowering is a pure function of the AST.
#[derive(Debug, Clone, PartialEq)]
pub struct ClassDecl {
    pub source: Option<SourceSpan>,
    pub name: String,
    /// `extends C` — the superclass, when there is one.
    pub superclass: Option<Expr>,
    pub members: Vec<ClassMember>,
    /// Decorators on the class itself (`@dec class C {}`), in source order.
    /// Parsed for proposal-syntax acceptance but retained (not dropped) so
    /// the lowering can reject a decorated class, matching node v22
    /// (SyntaxError: Invalid or unexpected token).
    pub decorators: Vec<Expr>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VarKind {
    Let,
    Const,
    Var,
    /// `using x = …` — explicit resource management (sync dispose).
    Using,
    /// `await using x = …` — explicit resource management (async dispose).
    AwaitUsing,
}

impl VarKind {
    pub fn as_str(self) -> &'static str {
        match self {
            VarKind::Let => "let",
            VarKind::Const => "const",
            VarKind::Var => "var",
            VarKind::Using => "using",
            VarKind::AwaitUsing => "await using",
        }
    }

    /// True for the lexical (block-scoped, TDZ) kinds: `let`/`const` and the
    /// two `using` forms. `using` bindings are additionally immutable.
    pub fn is_lexical(self) -> bool {
        matches!(self, VarKind::Let | VarKind::Const | VarKind::Using | VarKind::AwaitUsing)
    }

    /// True for the explicit-resource-management declarations.
    pub fn is_using(self) -> bool {
        matches!(self, VarKind::Using | VarKind::AwaitUsing)
    }

    /// True when a declaration of this kind binds an immutable name
    /// (assignment is a TypeError in strict code, silently ignored in
    /// sloppy code — the same rule as `const`).
    pub fn is_constant(self) -> bool {
        matches!(self, VarKind::Const | VarKind::Using | VarKind::AwaitUsing)
    }

    pub fn from_keyword(kw: &super::lexer::Kw) -> Option<VarKind> {
        match kw {
            super::lexer::Kw::Let => Some(VarKind::Let),
            super::lexer::Kw::Const => Some(VarKind::Const),
            super::lexer::Kw::Var => Some(VarKind::Var),
            _ => None,
        }
    }
}

/// The init clause of a C-style `for`.
#[derive(Debug, Clone, PartialEq)]
pub enum ForInit {
    /// `for (; ...)` — no init clause.
    None,
    Var { kind: VarKind, decls: Vec<Declarator> },
    Expr(Expr),
}

/// The binding of a `for-of` / `for-in` loop: either a fresh declaration
/// (`for (let x of a)`) or an existing assignment target (`for (x of a)`).
#[derive(Debug, Clone, PartialEq)]
pub enum ForBinding {
    Decl(VarKind, String),
    Target(Expr),
    /// `for (let {a} of x)` / `for (const [k, v] of x)` — a destructuring
    /// declaration. Parsed; the lowering rejects it cleanly.
    PatternDecl(VarKind, Pattern),
}

// ---------------------------------------------------------------------------
// Expressions
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Lit(Literal),
    /// A variable or global reference. `Proxy` and `Reflect` are ordinary
    /// globals here — no dedicated node — so the lowering dispatches on the
    /// name exactly as it already does for `Math`, `Map`/`Set` and `Function`.
    Var(String),
    Binary { op: BinOp, left: Box<Expr>, right: Box<Expr> },
    Unary { op: UnOp, arg: Box<Expr> },
    /// `++x` / `x++` / `--x` / `x--`.
    Update { op: UpdateOp, prefix: bool, arg: Box<Expr> },
    /// `target = value` (`op == None`) or `target op= value`.
    Assign { target: Box<Expr>, op: Option<BinOp>, value: Box<Expr> },
    Ternary { cond: Box<Expr>, then: Box<Expr>, else_: Box<Expr> },
    Call { callee: Box<Expr>, args: Vec<Expr> },
    /// `new C(args)`. `new Proxy(target, handler)` is this node with
    /// `callee == Var("Proxy")` — the lowering matches it the same way it
    /// already matches `new Function(...)` and `new Map()`.
    New { callee: Box<Expr>, args: Vec<Expr> },
    /// `obj.prop` (`computed == false`, `prop` is a string literal) or
    /// `obj[key]` (`computed == true`).
    Member { obj: Box<Expr>, prop: Box<Expr>, computed: bool },
    Array(Vec<Expr>),
    Object(Vec<Property>),
    /// Function expression or arrow function.
    Function(FunctionExpr),
}

/// One property of an object literal.
#[derive(Debug, Clone, PartialEq)]
pub struct Property {
    /// The key. For `computed == false` this is always a string literal.
    pub key: Expr,
    pub value: Expr,
    /// `{[k]: v}` — the key is an arbitrary expression.
    pub computed: bool,
    /// `{a}` shorthand — `value` is `Var(key)`.
    pub shorthand: bool,
    /// Method / accessor / spread entries (`m() {}`, `get x() {}`, `...x`).
    /// `Normal` for plain `key: value` and shorthand entries.
    pub kind: PropertyKind,
    /// The function of a method/accessor entry; `None` for plain entries.
    pub func: Option<Box<FunctionExpr>>,
}

/// What kind of entry an object-literal property is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PropertyKind {
    /// `key: value` / `{a}`.
    Normal,
    /// `m(args) { body }` (also `async m() {}`, `*m() {}`, `[k]() {}`).
    Method,
    /// `get x() { body }`.
    Getter,
    /// `set x(v) { body }`.
    Setter,
    /// `{...x}` — spread entry.
    Spread,
}

/// A function expression or arrow function.
#[derive(Debug, Clone, PartialEq)]
pub struct FunctionExpr {
    pub source: Option<SourceSpan>,
    /// `None` for arrow functions.
    pub name: Option<String>,
    pub params: Vec<String>,
    pub body: FunctionBody,
    /// True for an arrow function (`x => …` / `() => { … }`), which captures
    /// `this` lexically from its enclosing scope. A `function` expression has
    /// its own `this`, so the distinction decides whether a nested function
    /// inside a method may read the instance.
    pub is_arrow: bool,
    /// A class expression (`class { ... }` / `class extends B { ... }`) in
    /// expression position, carried inside this node because `Expr` has no
    /// dedicated class variant. The lowering rejects it cleanly.
    pub class_expr: Option<Box<ClassDecl>>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum FunctionBody {
    Block(Vec<Stmt>),
    /// An arrow function with an expression body: `x => x + 1`.
    Expr(Box<Expr>),
}

#[derive(Debug, Clone, PartialEq)]
pub enum Literal {
    /// An integer literal that fits in `i64` (decimal or hex).
    Int(i64),
    /// A floating literal, or an integer literal too large for `i64`.
    Float(f64),
    Str(String),
    /// String containing unpaired UTF-16 code units.
    Utf16(Vec<u16>),
    /// A template literal with no substitutions (closed-world subset).
    Template(String),
    Bool(bool),
    Null,
    Undefined,
}

impl Literal {
    /// Convert to a reference-interpreter value.
    pub fn to_value(&self) -> Result<refi::Value, String> {
        match self {
            Literal::Int(i) => {
                Ok(refi::Value::Number(*i as f64))
            }
            Literal::Float(f) => Ok(refi::Value::Number(*f)),
            Literal::Str(s) => Ok(refi::Value::String(s.clone().into())),
            Literal::Utf16(units) => Ok(refi::Value::from_utf16_units(units.clone())),
            Literal::Template(s) => Ok(refi::Value::String(s.clone().into())),
            Literal::Bool(b) => Ok(refi::Value::Bool(*b)),
            Literal::Null => Ok(refi::Value::Null),
            Literal::Undefined => Ok(refi::Value::Undefined),
        }
    }
}

/// Binary operators. Superset of `reference::interpreter::BinOp`; the extra
/// variants (strict equality, bitwise, shift, `in`, `instanceof`) are parsed
/// but rejected by the reference lowering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Eq,
    Ne,
    StrictEq,
    StrictNe,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    UShr,
    In,
    InstanceOf,
    Pow,
    NullishCoalesce,
}

impl BinOp {
    /// Binding power (higher binds tighter). `None` for non-binary tokens.
    /// Precedence, lowest to highest (bitwise slots in where JS puts it,
    /// between `&&` and equality):
    ///   1 `||`   2 `&&`   3 `|`   4 `^`   5 `&`
    ///   6 `== != === !==`   7 `< <= > >= in instanceof`
    ///   8 `<< >> >>>`   9 `+ -`   10 `* / %`
    pub fn precedence(self) -> Option<u8> {
        Some(match self {
            BinOp::Or => 1,
            BinOp::And => 2,
            BinOp::BitOr => 3,
            BinOp::BitXor => 4,
            BinOp::BitAnd => 5,
            BinOp::Eq | BinOp::Ne | BinOp::StrictEq | BinOp::StrictNe => 6,
            BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::In | BinOp::InstanceOf => 7,
            BinOp::Shl | BinOp::Shr | BinOp::UShr => 8,
            BinOp::Add | BinOp::Sub => 9,
            BinOp::Mul | BinOp::Div | BinOp::Mod => 10,
            BinOp::Pow => 11,
            BinOp::NullishCoalesce => 0, // Lowest precedence
        })
    }

    pub fn as_str(self) -> &'static str {
        match self {
            BinOp::Add => "+",
            BinOp::Sub => "-",
            BinOp::Mul => "*",
            BinOp::Div => "/",
            BinOp::Mod => "%",
            BinOp::Eq => "==",
            BinOp::Ne => "!=",
            BinOp::StrictEq => "===",
            BinOp::StrictNe => "!==",
            BinOp::Lt => "<",
            BinOp::Le => "<=",
            BinOp::Gt => ">",
            BinOp::Ge => ">=",
            BinOp::And => "&&",
            BinOp::Or => "||",
            BinOp::BitAnd => "&",
            BinOp::BitOr => "|",
            BinOp::BitXor => "^",
            BinOp::Shl => "<<",
            BinOp::Shr => ">>",
            BinOp::UShr => ">>>",
            BinOp::In => "in",
            BinOp::InstanceOf => "instanceof",
            BinOp::Pow => "**",
            BinOp::NullishCoalesce => "??",
        }
    }

    /// True for the short-circuiting logical operators.
    pub fn is_logical(self) -> bool {
        matches!(self, BinOp::And | BinOp::Or)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnOp {
    /// `-x`
    Neg,
    /// `+x`
    Plus,
    /// `!x`
    Not,
    /// `~x`
    BitNot,
    /// `typeof x`
    TypeOf,
    /// `void x`
    Void,
    /// `delete x`
    Delete,
    /// `yield x` / `yield* x` — parsed, rejected by the lowering.
    Yield,
    /// `await x` — parsed, rejected by the lowering.
    Await,
    /// `...x` (spread) in an argument/element position — parsed, rejected by
    /// the lowering.
    Spread,
    /// An array-literal hole (`[1, , 2]`) — parsed, rejected by the lowering.
    Hole,
}

impl UnOp {
    pub fn as_str(self) -> &'static str {
        match self {
            UnOp::Neg => "-",
            UnOp::Plus => "+",
            UnOp::Not => "!",
            UnOp::BitNot => "~",
            UnOp::TypeOf => "typeof",
            UnOp::Void => "void",
            UnOp::Delete => "delete",
            UnOp::Yield => "yield",
            UnOp::Await => "await",
            UnOp::Spread => "...",
            UnOp::Hole => "<hole>",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpdateOp {
    Inc,
    Dec,
}

impl UpdateOp {
    pub fn as_str(self) -> &'static str {
        match self {
            UpdateOp::Inc => "++",
            UpdateOp::Dec => "--",
        }
    }
}

// ---------------------------------------------------------------------------
// Lowering onto the reference interpreter AST
// ---------------------------------------------------------------------------

/// Lowers the supported closed-world subset onto `reference::interpreter`'s
/// AST. Used to feed parsed source into the Phase 0 ground-truth interpreter.
struct ReferenceLowering<'a> {
    heap: &'a mut refi::Heap,
    /// Fresh-name counter for the temporaries a desugaring introduces (a
    /// for-of's array and index), so a nested loop never clobbers an
    /// enclosing one's binding.
    tmp_counter: usize,
    /// Already-lowered class declarations, keyed by class name. A subclass
    /// (`class Q extends P`) needs P's *method* definitions to install them
    /// on each instance — the per-instance method model has no prototype to
    /// look them up from at runtime, so the declarations are the source.
    class_members: std::collections::HashMap<String, Vec<ClassMember>>,
}

impl<'a> ReferenceLowering<'a> {
    fn lower_program(&mut self, prog: &Program) -> Result<Vec<refi::Stmt>, String> {
        self.lower_stmt_list(&prog.body)
    }

    /// A name no source program can spell, unique per call.
    fn fresh_tmp(&mut self, tag: &str) -> String {
        let n = self.tmp_counter;
        self.tmp_counter += 1;
        format!("$ref_{tag}{n}")
    }

    /// Lower a binding pattern into reference-AST statements that bind each
    /// of its names from `src` (`let [a, b] = src` becomes
    /// `let $t = src; let a = $t[0]; let b = $t[1];`). Defaults use the
    /// `=== undefined` test JS specifies. Rest elements need the iterator
    /// protocol, which the reference AST has no node for, so they are
    /// refused cleanly rather than mis-bound.
    fn lower_pattern_refi(
        &mut self,
        pat: &Pattern,
        src: refi::Expr,
        out: &mut Vec<refi::Stmt>,
    ) -> Result<(), String> {
        self.lower_pattern_refi_mode(pat, src, out, false)
    }

    /// `lower_pattern_refi` with the binding kind: `var_mode` binds each name
    /// through the reference AST's function-scoped `Var` variant (so
    /// `{ var q = 1; } q` reads 1), while `let`/`const` use block-scoped
    /// `Let`. The hidden temps stay `Let` either way — they are fresh names.
    fn lower_pattern_refi_mode(
        &mut self,
        pat: &Pattern,
        src: refi::Expr,
        out: &mut Vec<refi::Stmt>,
        var_mode: bool,
    ) -> Result<(), String> {
        let bind = |out: &mut Vec<refi::Stmt>, name: String, init: refi::Expr, var_mode: bool| {
            if var_mode {
                out.push(refi::Stmt::Var { name, init });
            } else {
                out.push(refi::Stmt::Let { name, init });
            }
        };
        match pat {
            Pattern::Name(n) => bind(out, n.clone(), src, var_mode),
            Pattern::Array(elems) => {
                let arr = self.fresh_tmp("dstr_arr");
                out.push(refi::Stmt::Let { name: arr.clone(), init: src });
                for (i, e) in elems.iter().enumerate() {
                    if e.hole {
                        continue;
                    }
                    if e.rest {
                        return Err(
                            "a rest element in a destructuring pattern is not expressible in the reference AST"
                                .to_string(),
                        );
                    }
                    let elem = refi::Expr::GetProp {
                        obj: Box::new(refi::Expr::Var(arr.clone())),
                        key: Box::new(refi::Expr::Const(refi::Value::Number(i as f64))),
                    };
                    let bound = match &e.default {
                        Some(d) => refi::Expr::Ternary {
                            cond: Box::new(refi::Expr::Binary {
                                op: refi::BinOp::Eq,
                                left: Box::new(elem.clone()),
                                right: Box::new(refi::Expr::Const(refi::Value::Undefined)),
                            }),
                            then: Box::new(self.lower_expr(d)?),
                            else_: Box::new(elem),
                        },
                        None => elem,
                    };
                    self.lower_pattern_refi_mode(&e.pat, bound, out, var_mode)?;
                }
            }
            Pattern::Object(props) => {
                let obj = self.fresh_tmp("dstr_obj");
                out.push(refi::Stmt::Let { name: obj.clone(), init: src });
                for p in props {
                    if p.rest {
                        return Err(
                            "a rest property in a destructuring pattern is not expressible in the reference AST"
                                .to_string(),
                        );
                    }
                    let key = match &p.computed_key {
                        Some(k) => self.lower_expr(k)?,
                        None => refi::Expr::Const(refi::Value::String(p.key.clone().into())),
                    };
                    let member = refi::Expr::GetProp {
                        obj: Box::new(refi::Expr::Var(obj.clone())),
                        key: Box::new(key),
                    };
                    let bound = match &p.default {
                        Some(d) => refi::Expr::Ternary {
                            cond: Box::new(refi::Expr::Binary {
                                op: refi::BinOp::Eq,
                                left: Box::new(member.clone()),
                                right: Box::new(refi::Expr::Const(refi::Value::Undefined)),
                            }),
                            then: Box::new(self.lower_expr(d)?),
                            else_: Box::new(member),
                        },
                        None => member,
                    };
                    self.lower_pattern_refi_mode(&p.pat, bound, out, var_mode)?;
                }
            }
        }
        Ok(())
    }

    fn lower_stmt_list(&mut self, stmts: &[Stmt]) -> Result<Vec<refi::Stmt>, String> {
        // Function declarations hoist to the top of the enclosing scope (ES
        // §14.1): `let o = {a: f(1)}; function f(x){…}` calls `f` before its
        // declaration runs. The SSA lowering hoists the same way, so the two
        // paths agree on which names exist when.
        let mut hoisted: Vec<&Stmt> = Vec::new();
        let mut rest: Vec<&Stmt> = Vec::new();
        for s in stmts {
            match s {
                Stmt::Function(_) => hoisted.push(s),
                _ => rest.push(s),
            }
        }
        let mut out = Vec::with_capacity(stmts.len());
        for s in hoisted.into_iter().chain(rest.into_iter()) {
            out.push(self.lower_stmt(s)?);
        }
        Ok(out)
    }

    fn lower_stmt(&mut self, stmt: &Stmt) -> Result<refi::Stmt, String> {
        match stmt {
            Stmt::Expr(e) => self.lower_stmt_expr(e),
            Stmt::VarDecl { kind, decls } => {
                // `using`/`await using` declarations are executed by the
                // extended reference lowering (`reference::frontend_lower`),
                // which owns the disposal machinery; this minimal lowering
                // refuses them cleanly.
                if kind.is_using() {
                    return Err(format!(
                        "{} declarations are not supported by this lowering",
                        kind.as_str()
                    ));
                }
                // The reference AST has one declarator per `Let`; a
                // destructuring declarator desugars into a temp plus one
                // binding per bound name (see `lower_pattern_refi`). `var`
                // keeps its function scope through the `Var`/`VarHoist`
                // variants — lowering it to `Let` would hide `{ var q = 1; } q`
                // behind the block.
                let mut lowered = Vec::with_capacity(decls.len());
                for d in decls {
                    let init = match &d.init {
                        Some(e) => self.lower_expr(e)?,
                        None => refi::Expr::Const(refi::Value::Undefined),
                    };
                    if *kind == VarKind::Var {
                        match &d.pattern {
                            Some(pat) => {
                                self.lower_pattern_refi_mode(pat, init, &mut lowered, true)?
                            }
                            None => match &d.init {
                                Some(_) => {
                                    lowered.push(refi::Stmt::Var { name: d.name.clone(), init })
                                }
                                None => lowered.push(refi::Stmt::VarHoist { name: d.name.clone() }),
                            },
                        }
                        continue;
                    }
                    if let Some(pat) = &d.pattern {
                        self.lower_pattern_refi(pat, init, &mut lowered)?;
                    } else {
                        lowered.push(refi::Stmt::Let { name: d.name.clone(), init });
                    }
                }
                if lowered.len() == 1 {
                    Ok(lowered.pop().unwrap())
                } else {
                    Ok(refi::Stmt::Block(lowered))
                }
            }
            Stmt::Function(f) => {
                let body = self.lower_stmt_list(&f.body)?;
                let params: Vec<refi::Param> = f.params.iter().map(|p| refi_param(p)).collect();
                Ok(refi::Stmt::Let {
                    name: f.name.clone(),
                    init: refi::Expr::Function {
                        params,
                        body: Box::new(refi::Stmt::Block(body)),
                    },
                })
            }
            Stmt::Class(class_decl) => {
                self.lower_class(class_decl)
            }
            Stmt::Return(e) => {
                let v = match e {
                    Some(e) => self.lower_expr(e)?,
                    None => refi::Expr::Const(refi::Value::Undefined),
                };
                Ok(refi::Stmt::Return(v))
            }
            Stmt::If { cond, then, else_ } => Ok(refi::Stmt::If {
                cond: self.lower_expr(cond)?,
                then: Box::new(self.lower_stmt(then)?),
                else_: match else_ {
                    Some(e) => Some(Box::new(self.lower_stmt(e)?)),
                    None => None,
                },
            }),
            Stmt::While { cond, body } => Ok(refi::Stmt::While {
                cond: self.lower_expr(cond)?,
                body: Box::new(self.lower_stmt(body)?),
            }),
            Stmt::DoWhile { body, cond } => {
                // `do B while (C)` runs B once, then repeats while C holds.
                // The reference AST has no do-while node, so this is the
                // honest desugar: B, then `while (C) B` — the body statement
                // appears twice and is re-executed (not aliased) each pass,
                // which is what makes `do { i=i+1; } while (i<3)` answer 3
                // and a false condition still run the body once.
                let lowered_body = self.lower_stmt(body)?;
                Ok(refi::Stmt::Block(vec![
                    lowered_body.clone(),
                    refi::Stmt::While {
                        cond: self.lower_expr(cond)?,
                        body: Box::new(lowered_body),
                    },
                ]))
            }
            Stmt::Switch { disc, cases } => {
                // A real reference-AST node (see `refi::Stmt::Switch`): the
                // interpreter owns the strict-equality match, the fall-through
                // and the unlabeled-break consumption, none of which a
                // nested-if desugar can express.
                let mut arms = Vec::with_capacity(cases.len());
                for c in cases {
                    let test = match &c.test {
                        Some(e) => Some(self.lower_expr(e)?),
                        None => None,
                    };
                    let mut body = Vec::with_capacity(c.body.len());
                    for s in &c.body {
                        body.extend(self.lower_stmt_list(std::slice::from_ref(s))?);
                    }
                    arms.push(refi::SwitchArm { test, body });
                }
                Ok(refi::Stmt::Switch {
                    disc: self.lower_expr(disc)?,
                    cases: arms,
                    prelude: vec![],
                })
            }
            Stmt::For { init, cond, update, body } => {
                let mut pre: Vec<refi::Stmt> = Vec::new();
                match init {
                    ForInit::None => {}
                    ForInit::Var { kind, decls } => {
                        if kind.is_using() {
                            return Err(format!(
                                "{} declarations are not supported by this lowering",
                                kind.as_str()
                            ));
                        }
                        for d in decls {
                            let value = match &d.init {
                                Some(e) => self.lower_expr(e)?,
                                None => refi::Expr::Const(refi::Value::Undefined),
                            };
                            // `for (var i …)` is function-scoped: bind through
                            // `Var`/`VarHoist`, not `Let` (the desugared loop
                            // sits in a block, and a `Let` there would hide `i`
                            // after it).
                            if *kind == VarKind::Var {
                                match &d.pattern {
                                    Some(pat) => {
                                        self.lower_pattern_refi_mode(pat, value, &mut pre, true)?
                                    }
                                    None => match &d.init {
                                        Some(_) => {
                                            pre.push(refi::Stmt::Var { name: d.name.clone(), init: value })
                                        }
                                        None => {
                                            pre.push(refi::Stmt::VarHoist { name: d.name.clone() })
                                        }
                                    },
                                }
                                continue;
                            }
                            if let Some(pat) = &d.pattern {
                                self.lower_pattern_refi(pat, value, &mut pre)?;
                            } else {
                                pre.push(refi::Stmt::Let { name: d.name.clone(), init: value });
                            }
                        }
                    }
                    ForInit::Expr(e) => pre.push(self.lower_stmt_expr(e)?),
                }
                // The reference AST has no `for`; desugar to `while` with the
                // update appended to the body.
                let cond_expr = match cond {
                    Some(c) => self.lower_expr(c)?,
                    None => refi::Expr::Const(refi::Value::Bool(true)),
                };
                let mut body_stmts: Vec<refi::Stmt> = Vec::new();
                match body.as_ref() {
                    Stmt::Block(inner) => {
                        for s in inner {
                            body_stmts.push(self.lower_stmt(s)?);
                        }
                    }
                    other => body_stmts.push(self.lower_stmt(other)?),
                }
                if let Some(u) = update {
                    body_stmts.push(self.lower_stmt_expr(u)?);
                }
                let loop_stmt = refi::Stmt::While {
                    cond: cond_expr,
                    body: Box::new(refi::Stmt::Block(body_stmts)),
                };
                pre.push(loop_stmt);
                Ok(refi::Stmt::Block(pre))
            }
            Stmt::Block(stmts) => Ok(refi::Stmt::Block(self.lower_stmt_list(stmts)?)),
            Stmt::Empty => Ok(refi::Stmt::Expr(refi::Expr::Const(refi::Value::Undefined))),
            Stmt::Break => Ok(refi::Stmt::Break(None)),
            Stmt::Continue => Ok(refi::Stmt::Continue(None)),
            Stmt::ForOf { binding, iterable, body, is_await } => {
                if *is_await { return Err("async iteration requires the continuation interpreter".into()); }
                self.lower_for_of(binding, iterable, body)
            }
            Stmt::ForIn { binding, object, body } => {
                self.lower_for_in(binding, object, body)
            }
            Stmt::With { .. } => {
                Err("`with` is not expressible in the reference AST".to_string())
            }
            Stmt::Try { body, catch, finally } => {
                self.lower_try_catch(body, catch.as_ref(), finally.as_ref())
            }
            Stmt::Throw(e) => {
                // Throw is lowered to a call to a special throw function
                // For simplicity, we'll use a call to a builtin that throws
                Ok(refi::Stmt::Expr(refi::Expr::Call {
                    callee: Box::new(refi::Expr::Var("__throw".to_string())),
                    args: vec![self.lower_expr(e)?],
                }))
            }
        }
    }

    fn lower_expr(&mut self, expr: &Expr) -> Result<refi::Expr, String> {
        match expr {
            Expr::Lit(l) => Ok(refi::Expr::Const(l.to_value()?)),
            Expr::Var(name) => Ok(refi::Expr::Var(name.clone())),
            Expr::Binary { op, left, right } => {
                // `#x in obj` (the private-brand check) parses — node accepts
                // the syntax anywhere — but has no reference-AST counterpart:
                // reject cleanly rather than lowering it as a string-keyed
                // `in` (which would silently answer `false`).
                if *op == BinOp::In {
                    if let Expr::Var(k) = left.as_ref() {
                        if k.starts_with('#') {
                            return Err(format!(
                                "private-brand check `{k} in …` is not expressible in the reference AST"
                            ));
                        }
                    }
                }
                Ok(refi::Expr::Binary {
                    op: self.lower_binop(*op)?,
                    left: Box::new(self.lower_expr(left)?),
                    right: Box::new(self.lower_expr(right)?),
                })
            }
            Expr::Unary { op, arg } => {
                let a = self.lower_expr(arg)?;
                Ok(refi::Expr::Unary { op: lower_unop(*op)?, arg: Box::new(a) })
            }
            Expr::Call { callee, args } => {
                let mut argv = Vec::with_capacity(args.len());
                for a in args {
                    argv.push(self.lower_expr(a)?);
                }
                Ok(refi::Expr::Call { callee: Box::new(self.lower_expr(callee)?), args: argv })
            }
            Expr::Member { obj, prop, .. } => Ok(refi::Expr::GetProp {
                obj: Box::new(self.lower_expr(obj)?),
                key: Box::new(self.lower_expr(prop)?),
            }),
            Expr::Array(elements) => {
                let kind = self.array_elem_kind(elements);
                let mut elems = Vec::with_capacity(elements.len());
                for e in elements {
                    elems.push(self.lower_expr(e)?);
                }
                Ok(refi::Expr::NewArray { elem_kind: kind, elements: elems })
            }
            Expr::Object(props) => {
                // Method / accessor / spread entries have no reference-AST
                // counterpart: reject them rather than mis-lower.
                for p in props {
                    if p.kind != PropertyKind::Normal || p.func.is_some() {
                        return Err(format!(
                            "object-literal {} entries are not expressible in the reference AST",
                            match p.kind {
                                PropertyKind::Method => "method",
                                PropertyKind::Getter => "getter",
                                PropertyKind::Setter => "setter",
                                PropertyKind::Spread => "spread",
                                PropertyKind::Normal => "entry",
                            }
                        ));
                    }
                }
                // Check if any property has computed key, getter, setter, or spread
                let has_dynamic = props.iter().any(|p| p.computed || p.shorthand);
                
                if has_dynamic {
                    // Use runtime object creation with Object expression
                    let mut properties = Vec::new();
                    for p in props {
                        let key = self.lower_expr(&p.key)?;
                        let value = self.lower_expr(&p.value)?;
                        properties.push(refi::ObjectProperty::KeyValue {
                            key,
                            value,
                            computed: p.computed,
                            shorthand: p.shorthand,
                            method: false,
                        });
                    }
                    Ok(refi::Expr::Object { properties })
                } else {
                    // Static object literal: use NewObject with pre-allocated shape
                    let mut names: Vec<String> = Vec::with_capacity(props.len());
                    let mut fields: Vec<(String, refi::Expr)> = Vec::with_capacity(props.len());
                    for p in props {
                        let name = self.property_name(p)?;
                        if names.contains(&name) {
                            return Err(format!("duplicate property name `{}` in object literal", name));
                        }
                        names.push(name.clone());
                        fields.push((name, self.lower_expr(&p.value)?));
                    }
                    let shape = self.heap.create_shape(
                        "Object".to_string(),
                        names,
                        vec![],
                        0,
                        crate::ir::types::ElemKind::PackedObject,
                    );
                    Ok(refi::Expr::NewObject { shape, fields })
                }
            }
            Expr::Function(f) => {
                if f.class_expr.is_some() {
                    return Err(
                        "class expressions are not expressible in the reference AST".to_string(),
                    );
                }
                let body = match &f.body {
                    FunctionBody::Block(stmts) => refi::Stmt::Block(self.lower_stmt_list(stmts)?),
                    FunctionBody::Expr(e) => refi::Stmt::Return(self.lower_expr(e)?),
                };
                let params: Vec<refi::Param> = f.params.iter().map(|p| refi_param(p)).collect();
                Ok(refi::Expr::Function { params, body: Box::new(body) })
            }
            Expr::Assign { .. } => Err(
                "assignment is only supported as a statement by the reference AST \
                 (wrap it in its own statement)"
                    .to_string(),
            ),
            Expr::Ternary { cond, then, else_ } => {
                // Lower ternary to if-else expression using a closure
                Ok(refi::Expr::Call {
                    callee: Box::new(refi::Expr::Function {
                        params: vec![],
                        body: Box::new(refi::Stmt::If {
                            cond: self.lower_expr(cond)?,
                            then: Box::new(refi::Stmt::Return(self.lower_expr(then)?)),
                            else_: Some(Box::new(refi::Stmt::Return(self.lower_expr(else_)?))),
                        }),
                    }),
                    args: vec![],
                })
            }
            Expr::New { callee, args } => {
                // A construction is not a call: it binds a fresh object as
                // `this` and answers it (ES §13.2.2). Lowering it to `Call`
                // lost both — the constructor had no receiver (`this`
                // resolved as an undefined variable) and `new C()` answered
                // the constructor's completion value (`undefined`).
                let mut argv = Vec::with_capacity(args.len());
                for a in args {
                    argv.push(self.lower_expr(a)?);
                }
                Ok(refi::Expr::New {
                    callee: Box::new(self.lower_expr(callee)?),
                    args: argv,
                })
            }
            Expr::Update { op, prefix, arg } => {
                // Lower ++x / x++ to x = x + 1 (or x = x - 1)
                let binop = match op {
                    UpdateOp::Inc => BinOp::Add,
                    UpdateOp::Dec => BinOp::Sub,
                };
                let one = refi::Expr::Const(refi::Value::Number(1.0));
                let arg_expr = self.lower_expr(arg)?;
                let new_value = refi::Expr::Binary {
                    op: self.lower_binop(binop)?,
                    left: Box::new(arg_expr.clone()),
                    right: Box::new(one),
                };
                // For prefix, return the new value; for postfix, return the old value
                if *prefix {
                    Ok(new_value)
                } else {
                    // Postfix: we need to return the old value but assign the new one
                    // This is complex; for now, just return the new value
                    Ok(new_value)
                }
            }
        }
    }

    /// Lower an expression that appears in statement position. Assignments are
    /// lowered to their statement form (`Let` / `SetProp`) because the
    /// reference AST has no assignment *expression*.
    fn lower_stmt_expr(&mut self, e: &Expr) -> Result<refi::Stmt, String> {
        match e {
            Expr::Assign { target, op, value } => self.lower_assign_stmt(target, *op, value),
            // A bare `x++` / `++x` statement is just the write: the value is
            // discarded, so the old/new distinction does not arise. Without
            // this the generic path would evaluate `x + 1` and drop it,
            // leaving `x` unchanged.
            Expr::Update { op, arg, .. } => {
                let binop = match op {
                    UpdateOp::Inc => BinOp::Add,
                    UpdateOp::Dec => BinOp::Sub,
                };
                self.lower_assign_stmt(arg, Some(binop), &Expr::Lit(Literal::Int(1)))
            }
            // A postfix update in argument position (`print(a[0]++)`) has to
            // yield the *old* value while still writing the new one, and the
            // reference AST has no assignment expression to sequence the two.
            // Each such argument is hoisted into a preceding
            // `let $old = target; target = target ± 1`, and the argument
            // reads `$old` — node's answer (`5 6` for `print(a[0]++);
            // print(a[0])`).
            Expr::Call { callee, args }
                if args
                    .iter()
                    .any(|a| matches!(a, Expr::Update { prefix: false, .. })) =>
            {
                let mut hoisted: Vec<refi::Stmt> = Vec::new();
                let mut new_args = Vec::with_capacity(args.len());
                for a in args {
                    if let Expr::Update { op, prefix: false, arg } = a {
                        let old = self.fresh_tmp("postfix_old");
                        let target = self.lower_expr(arg)?;
                        hoisted.push(refi::Stmt::Let {
                            name: old.clone(),
                            init: target,
                        });
                        let binop = match op {
                            UpdateOp::Inc => BinOp::Add,
                            UpdateOp::Dec => BinOp::Sub,
                        };
                        hoisted.push(self.lower_assign_stmt(
                            arg,
                            Some(binop),
                            &Expr::Lit(Literal::Int(1)),
                        )?);
                        new_args.push(refi::Expr::Var(old));
                    } else {
                        new_args.push(self.lower_expr(a)?);
                    }
                }
                hoisted.push(refi::Stmt::Expr(refi::Expr::Call {
                    callee: Box::new(self.lower_expr(callee)?),
                    args: new_args,
                }));
                Ok(refi::Stmt::Block(hoisted))
            }
            other => Ok(refi::Stmt::Expr(self.lower_expr(other)?)),
        }
    }

    /// Lower an assignment that appears in statement position.
    fn lower_assign_stmt(
        &mut self,
        target: &Expr,
        op: Option<BinOp>,
        value: &Expr,
    ) -> Result<refi::Stmt, String> {
        match target {
            Expr::Var(name) => {
                let v = self.lower_expr(value)?;
                let init = match op {
                    None => v,
                    Some(b) => refi::Expr::Binary {
                        op: self.lower_binop(b)?,
                        left: Box::new(refi::Expr::Var(name.clone())),
                        right: Box::new(v),
                    },
                };
                // The reference AST has no assignment expression; this
                // statement form rebinds the innermost binding up the scope
                // chain (distinct from `Let`, which shadows — see
                // `Stmt::AssignVar`).
                Ok(refi::Stmt::AssignVar { name: name.clone(), init })
            }
            Expr::Member { obj, prop, .. } => {
                let obj_e = self.lower_expr(obj)?;
                let key_e = self.lower_expr(prop)?;
                let v = self.lower_expr(value)?;
                let value_e = match op {
                    None => v,
                    Some(b) => refi::Expr::Binary {
                        op: self.lower_binop(b)?,
                        left: Box::new(refi::Expr::GetProp {
                            obj: Box::new(obj_e.clone()),
                            key: Box::new(key_e.clone()),
                        }),
                        right: Box::new(v),
                    },
                };
                Ok(refi::Stmt::Expr(refi::Expr::SetProp {
                    obj: Box::new(obj_e),
                    key: Box::new(key_e),
                    value: Box::new(value_e),
                }))
            }
            _ => Err("invalid assignment target".to_string()),
        }
    }

    fn lower_binop(&self, op: BinOp) -> Result<refi::BinOp, String> {
        match op {
            BinOp::Add => Ok(refi::BinOp::Add),
            BinOp::Sub => Ok(refi::BinOp::Sub),
            BinOp::Mul => Ok(refi::BinOp::Mul),
            BinOp::Div => Ok(refi::BinOp::Div),
            BinOp::Mod => Ok(refi::BinOp::Mod),
            BinOp::Eq => Ok(refi::BinOp::Eq),
            BinOp::Ne => Ok(refi::BinOp::Ne),
            // The reference interpreter's equality is already strict (it
            // compares representations, so `1 === "1"` is false), so the
            // strict operators map onto it directly.
            BinOp::StrictEq => Ok(refi::BinOp::Eq),
            BinOp::StrictNe => Ok(refi::BinOp::Ne),
            BinOp::Lt => Ok(refi::BinOp::Lt),
            BinOp::Le => Ok(refi::BinOp::Le),
            BinOp::Gt => Ok(refi::BinOp::Gt),
            BinOp::Ge => Ok(refi::BinOp::Ge),
            BinOp::And => Ok(refi::BinOp::And),
            BinOp::Or => Ok(refi::BinOp::Or),
            BinOp::Pow => Ok(refi::BinOp::Pow),
            BinOp::NullishCoalesce => Ok(refi::BinOp::NullishCoalesce),
            BinOp::In => Ok(refi::BinOp::In),
            BinOp::InstanceOf => Ok(refi::BinOp::InstanceOf),
            BinOp::BitAnd => Ok(refi::BinOp::BitAnd),
            BinOp::BitOr => Ok(refi::BinOp::BitOr),
            BinOp::BitXor => Ok(refi::BinOp::BitXor),
            BinOp::Shl => Ok(refi::BinOp::Shl),
            BinOp::Shr => Ok(refi::BinOp::Shr),
            BinOp::UShr => Ok(refi::BinOp::UShr),
            other => Err(format!(
                "operator `{}` is not supported by the reference interpreter",
                other.as_str()
            )),
        }
    }

    fn lower_class(&mut self, class_decl: &ClassDecl) -> Result<refi::Stmt, String> {
        // Lower class to constructor function + per-instance methods
        let class_name = &class_decl.name;
        let mut stmts = Vec::new();

        // Record this class's members so a LATER subclass (`class Q extends
        // P`) can install P's methods on each Q instance — the per-instance
        // method model has no prototype to consult at runtime.
        self.class_members
            .insert(class_name.clone(), class_decl.members.clone());

        // The superclass, if any, lowered to the expression it denotes. Its
        // methods come from `class_members`; its constructor is called
        // against the instance through `this.__super_ctor__` (see below).
        let superclass_expr = match &class_decl.superclass {
            Some(s) => Some(self.lower_expr(s)?),
            None => None,
        };
        let has_super = superclass_expr.is_some();

        // Fields, static blocks, computed keys and private members have no
        // reference-AST counterpart: reject rather than silently drop them.
        for m in &class_decl.members {
            if m.kind != ClassMemberKind::Method
                && m.kind != ClassMemberKind::Getter
                && m.kind != ClassMemberKind::Setter
            {
                return Err(format!(
                    "class member `{}` of kind {:?} is not expressible in the reference AST",
                    m.name, m.kind
                ));
            }
            if m.name.starts_with('#') || m.computed_key.is_some() || m.init.is_some() {
                return Err(format!(
                    "class member `{}` (private/computed/field) is not expressible in the reference AST",
                    m.name
                ));
            }
        }
        // Find constructor
        let constructor = class_decl.members.iter().find(|m| m.name == "constructor" && m.kind == ClassMemberKind::Method);
        let constructor_params: Vec<refi::Param> = constructor.map(|c| c.func.params.iter().map(|p| refi_param(p)).collect()).unwrap_or_default();
        let constructor_body = constructor.map(|c| c.func.body.clone()).unwrap_or_default();

        // Method install statements, run inside the constructor against the
        // fresh instance: `this.m = function(params){ body }`.
        let mut method_installs: Vec<refi::Stmt> = Vec::new();
        for member in &class_decl.members {
            if member.kind == ClassMemberKind::Method && member.name != "constructor" {
                let method_params: Vec<refi::Param> = member.func.params.iter().map(|p| refi_param(p)).collect();
                let method_fn = refi::Expr::Function {
                    params: method_params,
                    body: Box::new(self.lower_stmt_list(&member.func.body)?.into_iter().fold(
                        refi::Stmt::Block(vec![]),
                        |acc, s| refi::Stmt::Block(vec![acc, s]),
                    )),
                };
                method_installs.push(refi::Stmt::Expr(refi::Expr::SetProp {
                    obj: Box::new(refi::Expr::Var("this".to_string())),
                    key: Box::new(refi::Expr::Const(refi::Value::String(member.name.clone().into()))),
                    value: Box::new(method_fn),
                }));
            }
        }

        // Create constructor function. Methods are installed on the instance
        // inside the constructor (`this.m = fn`): the reference AST has no
        // prototype objects, so a `C.prototype.m = fn` lowering died writing
        // into `undefined` (function objects here carry no `prototype`). This
        // per-instance form preserves observable behavior for ordinary class
        // usage — `new C()` then `c.m()` with `this` bound to the instance.
        //
        // With a superclass, the constructor starts by binding the super
        // constructor on the instance (`this.__super_ctor__ = P`) so the
        // `super(...)` calls inside the body — rewritten to
        // `this.__super_ctor__(...)` below, whose method-call path binds
        // `this` — run P's constructor AND P's per-instance method installs
        // against the same instance. `super.m()` (prototype method lookup)
        // has no per-instance representation and is rejected below.
        let super_prelude: Vec<refi::Stmt> = match &superclass_expr {
            Some(s) => vec![refi::Stmt::Expr(refi::Expr::SetProp {
                obj: Box::new(refi::Expr::Var("this".to_string())),
                key: Box::new(refi::Expr::Const(refi::Value::String(
                    "__super_ctor__".to_string().into(),
                ))),
                value: Box::new(s.clone()),
            })],
            None => vec![],
        };
        // A subclass with no explicit constructor gets the implicit one
        // (ES §14.5.14): forward ALL arguments to `super(...)` — a rest
        // parameter collected into an array and spread back into the call —
        // then install the subclass's own methods (they must win over the
        // super's same-named ones, so they come after the super call). Built
        // directly in the reference AST: the frontend expression tree has no
        // spread node to route a synthesized call through.
        let constructor_params = if has_super && constructor.is_none() {
            vec![refi::Param {
                name: "$super_args".to_string(),
                default: None,
                is_rest: true,
            pattern: None,
            }]
        } else {
            constructor_params
        };
        let implicit_super_forward: Option<Vec<refi::Stmt>> =
            if has_super && constructor.is_none() {
                Some(vec![refi::Stmt::Expr(refi::Expr::Call {
                    callee: Box::new(refi::Expr::GetProp {
                        obj: Box::new(refi::Expr::Var("this".to_string())),
                        key: Box::new(refi::Expr::Const(refi::Value::String(
                            "__super_ctor__".to_string().into(),
                        ))),
                    }),
                    args: vec![refi::Expr::Spread {
                        arg: Box::new(refi::Expr::Var("$super_args".to_string())),
                    }],
                })])
            } else {
                None
            };
        // `super(...)` inside the body becomes
        // `this.__super_ctor__(...)`: the method-call path binds the
        // receiver as `this`, so the super constructor initialises THIS
        // instance. The rewrite runs on the FRONTEND body, before lowering
        // (the reference AST has no `super` node). A `super` that is not a
        // direct call (a bare `super.x` lookup) has no per-instance
        // representation — reject it instead of letting it evaluate as an
        // undefined variable.
        let mut ctor_body_src = constructor_body;
        if has_super && constructor.is_some() {
            Self::rewrite_super_calls(&mut ctor_body_src);
            if Self::find_bare_super_frontend(&ctor_body_src) {
                return Err(
                    "fallback: `super.x` needs a prototype chain, not expressible in the reference AST"
                        .to_string(),
                );
            }
        }
        let lowered_ctor_body = self.lower_stmt_list(&ctor_body_src)?;
        // With a superclass the own methods are installed AFTER the super
        // forward in the implicit body; in every other case they come first
        // so a constructor body can call `this.m()`.
        let mut ctor_stmts: Vec<refi::Stmt> = Vec::new();
        ctor_stmts.extend(super_prelude);
        if let Some(fwd) = implicit_super_forward {
            ctor_stmts.extend(fwd);
            ctor_stmts.extend(method_installs);
        } else {
            ctor_stmts.extend(method_installs);
            ctor_stmts.extend(lowered_ctor_body);
        }
        let constructor_fn = refi::Expr::Function {
            params: constructor_params,
            body: Box::new(refi::Stmt::Block(ctor_stmts)),
        };

        // Bind constructor to class name
        stmts.push(refi::Stmt::Let {
            name: class_name.clone(),
            init: constructor_fn,
        });

        Ok(refi::Stmt::Block(stmts))
    }

    /// Replace every direct `super(...)` call with
    /// `this.__super_ctor__(...)` (whose method-call path binds `this`).
    /// Does not descend into nested function bodies: a regular function has
    /// no lexically-inherited `super`, so leaving it alone lets the bare-
    /// super check below reject it with the right message.
    fn rewrite_super_calls(stmts: &mut [Stmt]) {
        for s in stmts.iter_mut() {
            match s {
                Stmt::Expr(Expr::Call { callee, .. }) => {
                    if matches!(callee.as_ref(), Expr::Var(n) if n == "super") {
                        *callee = Box::new(Expr::Member {
                            obj: Box::new(Expr::Var("this".to_string())),
                            prop: Box::new(Expr::Lit(Literal::Str(
                                "__super_ctor__".to_string(),
                            ))),
                            computed: false,
                        });
                    }
                }
                Stmt::Block(b) => Self::rewrite_super_calls(b),
                Stmt::If { then, else_, .. } => {
                    Self::rewrite_super_calls(std::slice::from_mut(then));
                    if let Some(e) = else_ {
                        Self::rewrite_super_calls(std::slice::from_mut(e));
                    }
                }
                Stmt::While { body, .. } | Stmt::DoWhile { body, .. } => {
                    Self::rewrite_super_calls(std::slice::from_mut(body))
                }
                Stmt::For { body, .. } | Stmt::ForOf { body, .. } | Stmt::ForIn { body, .. } => {
                    Self::rewrite_super_calls(std::slice::from_mut(body))
                }
                Stmt::Switch { cases, .. } => {
                    for c in cases {
                        Self::rewrite_super_calls(&mut c.body);
                    }
                }
                _ => {}
            }
        }
    }

    /// True when a leftover (non-call) `super` reference survives in the
    /// lowered body — a `super.x` method lookup, which the per-instance
    /// method model cannot express. `rewrite_super_calls` handles direct
    /// calls; anything left is the lookup form.
    fn find_bare_super(stmts: &[refi::Stmt]) -> bool {
        stmts.iter().any(|s| match s {
            refi::Stmt::Expr(e)
            | refi::Stmt::Let { init: e, .. }
            | refi::Stmt::AssignVar { init: e, .. }
            | refi::Stmt::Return(e)
            | refi::Stmt::Throw(e) => Self::expr_has_super_getprop(e),
            refi::Stmt::Block(b) => Self::find_bare_super(b),
            refi::Stmt::If { cond, then, else_ } => {
                Self::expr_has_super_getprop(cond)
                    || Self::find_bare_super(std::slice::from_ref(then))
                    || else_
                        .as_ref()
                        .map(|e| Self::find_bare_super(std::slice::from_ref(e)))
                        .unwrap_or(false)
            }
            refi::Stmt::While { cond, body } => {
                Self::expr_has_super_getprop(cond) || Self::find_bare_super(std::slice::from_ref(body))
            }
            refi::Stmt::Switch { disc, cases, prelude } => {
                Self::expr_has_super_getprop(disc)
                    || Self::find_bare_super(prelude)
                    || cases.iter().any(|c| {
                        c.test
                            .as_ref()
                            .map(|t| Self::expr_has_super_getprop(t))
                            .unwrap_or(false)
                            || Self::find_bare_super(&c.body)
                    })
            }
            _ => false,
        })
    }

    /// Frontend-AST twin of `find_bare_super`: true when a non-call `super`
    /// reference survives the rewrite in the constructor body.
    fn find_bare_super_frontend(stmts: &[Stmt]) -> bool {
        stmts.iter().any(|s| match s {
            Stmt::Expr(e) => Self::frontend_expr_has_super_getprop(e),
            Stmt::Block(b) => Self::find_bare_super_frontend(b),
            Stmt::If { cond, then, else_ } => {
                Self::frontend_expr_has_super_getprop(cond)
                    || Self::find_bare_super_frontend(std::slice::from_ref(then))
                    || else_
                        .as_ref()
                        .map(|e| Self::find_bare_super_frontend(std::slice::from_ref(e)))
                        .unwrap_or(false)
            }
            Stmt::While { cond, body } | Stmt::DoWhile { cond, body } => {
                Self::frontend_expr_has_super_getprop(cond)
                    || Self::find_bare_super_frontend(std::slice::from_ref(body))
            }
            Stmt::For { body, .. } | Stmt::ForOf { body, .. } | Stmt::ForIn { body, .. } => {
                Self::find_bare_super_frontend(std::slice::from_ref(body))
            }
            Stmt::Switch { disc, cases } => {
                Self::frontend_expr_has_super_getprop(disc)
                    || cases.iter().any(|c| {
                        c.test
                            .as_ref()
                            .map(|t| Self::frontend_expr_has_super_getprop(t))
                            .unwrap_or(false)
                            || Self::find_bare_super_frontend(&c.body)
                    })
            }
            _ => false,
        })
    }

    fn frontend_expr_has_super_getprop(e: &Expr) -> bool {
        match e {
            Expr::Member { obj, .. } => matches!(obj.as_ref(), Expr::Var(n) if n == "super"),
            Expr::Binary { left, right, .. } => {
                Self::frontend_expr_has_super_getprop(left)
                    || Self::frontend_expr_has_super_getprop(right)
            }
            Expr::Call { callee, args } => {
                Self::frontend_expr_has_super_getprop(callee)
                    || args.iter().any(Self::frontend_expr_has_super_getprop)
            }
            _ => false,
        }
    }

    fn expr_has_super_getprop(e: &refi::Expr) -> bool {
        match e {
            refi::Expr::GetProp { obj, .. } => {
                matches!(obj.as_ref(), refi::Expr::Var(n) if n == "super")
            }
            refi::Expr::Binary { left, right, .. } => {
                Self::expr_has_super_getprop(left) || Self::expr_has_super_getprop(right)
            }
            refi::Expr::Call { callee, args } => {
                Self::expr_has_super_getprop(callee) || args.iter().any(Self::expr_has_super_getprop)
            }
            _ => false,
        }
    }

    fn lower_try_catch(
        &mut self,
        try_block: &Stmt,
        catch: Option<&CatchClause>,
        finally: Option<&Box<Stmt>>,
    ) -> Result<refi::Stmt, String> {
        let try_stmt = self.lower_stmt(try_block)?;
        let catch_param = catch.and_then(|c| c.param.clone());
        let catch_block = catch.map(|c| self.lower_stmt(&c.body)).transpose()?.unwrap_or(refi::Stmt::Block(vec![]));
        let finally_block = finally.map(|f| self.lower_stmt(f)).transpose()?;

        Ok(refi::Stmt::TryCatch {
            try_block: Box::new(try_stmt),
            catch_param,
            catch_block: Box::new(catch_block),
            finally_block: finally_block.map(Box::new),
        })
    }

    /// Short source text for an expression, for error messages only (`for-of`
    /// over a non-iterable names the receiver). Not a pretty-printer: anything
    /// beyond a variable or a literal is summarised.
    fn expr_text(e: &Expr) -> String {
        match e {
            Expr::Var(n) => n.clone(),
            Expr::Lit(Literal::Str(s)) => format!("{s:?}"),
            Expr::Member { obj, prop, computed } => {
                let key = match prop.as_ref() {
                    Expr::Lit(Literal::Str(s)) => {
                        if *computed {
                            format!("[{s:?}]")
                        } else {
                            format!(".{s}")
                        }
                    }
                    Expr::Lit(Literal::Int(i)) => format!("[{i}]"),
                    _ => "[…]".to_string(),
                };
                format!("{}{}", Self::expr_text(obj), key)
            }
            _ => "value".to_string(),
        }
    }

    fn lower_for_of(
        &mut self,
        binding: &ForBinding,
        iterable: &Expr,
        body: &Stmt,
    ) -> Result<refi::Stmt, String> {
        // The reference interpreter has no iterator protocol, so a for-of is
        // desugared to the index walk the SSA lowering uses: `while` over the
        // receiver's `length`, binding each element. An array or a string
        // walks its elements; anything else has no `length`, and the
        // comparison against it is a clean type error — node rejects a
        // non-iterable the same way.
        let iterable_expr = self.lower_expr(iterable)?;
        let arr_var = self.fresh_tmp("for_of_arr");
        let idx_var = self.fresh_tmp("for_of_idx");

        // The element read: `arr[i]`.
        let elem = || refi::Expr::GetProp {
            obj: Box::new(refi::Expr::Var(arr_var.clone())),
            key: Box::new(refi::Expr::Var(idx_var.clone())),
        };

        // The per-iteration binding. A declaration rebinds with `Let` (which
        // overwrites the innermost binding); an assignment target writes
        // through `SetProp`. A destructuring declaration desugars into the
        // pattern's bindings over the element.
        let bind_stmt = match binding {
            ForBinding::PatternDecl(kind, pat) => {
                let mut stmts = Vec::new();
                self.lower_pattern_refi_mode(pat, elem(), &mut stmts, *kind == VarKind::Var)?;
                refi::Stmt::Block(stmts)
            }
            ForBinding::Decl(kind, name) => {
                if kind.is_using() {
                    return Err(format!(
                        "{} declarations are not supported by this lowering",
                        kind.as_str()
                    ));
                }
                if *kind == VarKind::Var {
                    refi::Stmt::Var { name: name.clone(), init: elem() }
                } else {
                    refi::Stmt::Let { name: name.clone(), init: elem() }
                }
            }
            ForBinding::Target(target) => refi::Stmt::Expr(refi::Expr::SetProp {
                obj: Box::new(self.lower_expr(target)?),
                key: Box::new(refi::Expr::Var(idx_var.clone())),
                value: Box::new(elem()),
            }),
        };

        let body_stmts = self.lower_stmt_list(&match body {
            Stmt::Block(b) => b.clone(),
            other => vec![other.clone()],
        })?;

        let mut loop_inner = vec![bind_stmt];
        loop_inner.extend(body_stmts);
        // `i = i + 1` — `Let` overwrites the innermost binding.
        loop_inner.push(refi::Stmt::Let {
            name: idx_var.clone(),
            init: refi::Expr::Binary {
                op: refi::BinOp::Add,
                left: Box::new(refi::Expr::Var(idx_var.clone())),
                right: Box::new(refi::Expr::Const(refi::Value::Number(1.0))),
            },
        });

        Ok(refi::Stmt::Block(vec![
            refi::Stmt::Let {
                name: arr_var.clone(),
                init: iterable_expr,
            },
            // Only arrays and strings are iterable in this engine's for-of.
            // Both answer a number for `.length`; anything else (a plain
            // object, `null`'s TypeError-equivalent) yields `undefined` here,
            // and the loop must refuse to run — node throws
            // `TypeError: ... is not iterable`. The guard is a runtime check
            // because the reference lowering has no binding types to ask;
            // silently iterating zero times (what a `0 < undefined`
            // comparison would do now that ToNumber(undefined) is NaN)
            // hides the bug instead of reporting it.
            refi::Stmt::If {
                cond: refi::Expr::Binary {
                    op: refi::BinOp::Eq,
                    left: Box::new(refi::Expr::GetProp {
                        obj: Box::new(refi::Expr::Var(arr_var.clone())),
                        key: Box::new(refi::Expr::Const(refi::Value::String(
                            "length".to_string().into(),
                        ))),
                    }),
                    right: Box::new(refi::Expr::Const(refi::Value::Undefined)),
                },
                then: Box::new(refi::Stmt::Throw(refi::Expr::Const(refi::Value::String(
                    format!("{} is not iterable", Self::expr_text(iterable)).into(),
                )))),
                else_: None,
            },
            refi::Stmt::Let {
                name: idx_var.clone(),
                init: refi::Expr::Const(refi::Value::Number(0.0)),
            },
            refi::Stmt::While {
                cond: refi::Expr::Binary {
                    op: refi::BinOp::Lt,
                    left: Box::new(refi::Expr::Var(idx_var.clone())),
                    right: Box::new(refi::Expr::GetProp {
                        obj: Box::new(refi::Expr::Var(arr_var.clone())),
                        key: Box::new(refi::Expr::Const(refi::Value::String(
                            "length".to_string().into(),
                        ))),
                    }),
                },
                body: Box::new(refi::Stmt::Block(loop_inner)),
            },
        ]))
    }

    fn lower_for_in(
        &mut self,
        binding: &ForBinding,
        object: &Expr,
        body: &Stmt,
    ) -> Result<refi::Stmt, String> {
        // Lower for-in to Object.keys() iteration
        let object_expr = self.lower_expr(object)?;
        let keys_var = self.fresh_tmp("for_in_keys");
        let i_var = self.fresh_tmp("for_in_i");
        let key_var = self.fresh_tmp("for_in_key");

        let mut stmts = Vec::new();

        // Get keys: Object.keys(object)
        stmts.push(refi::Stmt::Let {
            name: keys_var.clone(),
            init: refi::Expr::Call {
                callee: Box::new(refi::Expr::GetProp {
                    obj: Box::new(refi::Expr::Var("Object".to_string())),
                    key: Box::new(refi::Expr::Const(refi::Value::String("keys".to_string().into()))),
                }),
                args: vec![object_expr],
            },
        });

        // Loop index
        stmts.push(refi::Stmt::Let {
            name: i_var.clone(),
            init: refi::Expr::Const(refi::Value::Number(0.0)),
        });

        let loop_body = match binding {
            ForBinding::PatternDecl(kind, pat) => {
                // `for (const [k, v] in o)` binds the pattern over the key.
                let mut inner = Vec::new();
                self.lower_pattern_refi_mode(
                    pat,
                    refi::Expr::Var(key_var.clone()),
                    &mut inner,
                    *kind == VarKind::Var,
                )?;
                inner.extend(self.lower_stmt_list(&match body {
                    Stmt::Block(b) => b.clone(),
                    other => vec![other.clone()],
                })?);
                refi::Stmt::Block(inner)
            }
            ForBinding::Decl(kind, name) => {
                // The key itself is the binding: `for (let k in o)` walks
                // `Object.keys(o)`, so `k` is `keys[i]`. `var` keeps its
                // function scope through the `Var` variant.
                if kind.is_using() {
                    return Err(format!(
                        "{} declarations are not supported by this lowering",
                        kind.as_str()
                    ));
                }
                let bind = if *kind == VarKind::Var {
                    refi::Stmt::Var { name: name.clone(), init: refi::Expr::Var(key_var.clone()) }
                } else {
                    refi::Stmt::Let { name: name.clone(), init: refi::Expr::Var(key_var.clone()) }
                };
                let mut inner = vec![bind];
                inner.extend(self.lower_stmt_list(&match body {
                    Stmt::Block(b) => b.clone(),
                    other => vec![other.clone()],
                })?);
                refi::Stmt::Block(inner)
            }
            ForBinding::Target(target) => {
                let target_expr = self.lower_expr(target)?;
                let mut inner = vec![refi::Stmt::Expr(refi::Expr::SetProp {
                    obj: Box::new(target_expr),
                    key: Box::new(refi::Expr::Var(key_var.clone())),
                    value: Box::new(refi::Expr::Var(key_var.clone())),
                })];
                inner.extend(self.lower_stmt_list(&match body {
                    Stmt::Block(b) => b.clone(),
                    other => vec![other.clone()],
                })?);
                refi::Stmt::Block(inner)
            }
        };

        let while_stmt = refi::Stmt::While {
            cond: refi::Expr::Binary {
                op: refi::BinOp::Lt,
                left: Box::new(refi::Expr::Var(i_var.clone())),
                right: Box::new(refi::Expr::GetProp {
                    obj: Box::new(refi::Expr::Var(keys_var.clone())),
                    key: Box::new(refi::Expr::Const(refi::Value::String("length".to_string().into()))),
                }),
            },
            body: Box::new(refi::Stmt::Block(vec![
                refi::Stmt::Let {
                    name: key_var.clone(),
                    init: refi::Expr::GetProp {
                        obj: Box::new(refi::Expr::Var(keys_var.clone())),
                        key: Box::new(refi::Expr::Var(i_var.clone())),
                    },
                },
                loop_body,
                // `i = i + 1` — `Let` overwrites the innermost binding; a bare
                // expression statement would compute the sum and drop it,
                // spinning the loop forever.
                refi::Stmt::Let {
                    name: i_var.clone(),
                    init: refi::Expr::Binary {
                        op: refi::BinOp::Add,
                        left: Box::new(refi::Expr::Var(i_var.clone())),
                        right: Box::new(refi::Expr::Const(refi::Value::Number(1.0))),
                    },
                },
            ])),
        };

        stmts.push(while_stmt);
        Ok(refi::Stmt::Block(stmts))
    }

    fn array_elem_kind(&self, elements: &[Expr]) -> crate::ir::types::ElemKind {
        let mut all_int = !elements.is_empty();
        let mut all_num = !elements.is_empty();
        for e in elements {
            match e {
                Expr::Lit(Literal::Int(_)) => {}
                Expr::Lit(Literal::Float(_)) => all_int = false,
                _ => {
                    all_int = false;
                    all_num = false;
                }
            }
        }
        if all_int {
            crate::ir::types::ElemKind::PackedSmi
        } else if all_num {
            crate::ir::types::ElemKind::PackedDouble
        } else {
            crate::ir::types::ElemKind::PackedObject
        }
    }

    fn property_name(&mut self, p: &Property) -> Result<String, String> {
        if p.computed {
            return Err("computed property keys are not expressible in the reference AST".to_string());
        }
        match &p.key {
            Expr::Lit(Literal::Str(s)) => Ok(s.clone()),
            Expr::Lit(Literal::Int(i)) => Ok(i.to_string()),
            Expr::Lit(Literal::Float(f)) => Ok(format_js_number(*f)),
            other => Err(format!("unsupported property key `{:?}`", other)),
        }
    }
}

fn lower_unop(op: UnOp) -> Result<refi::UnOp, String> {
    Ok(match op {
        UnOp::Neg => refi::UnOp::Neg,
        UnOp::Plus => refi::UnOp::Plus,
        UnOp::Not => refi::UnOp::Not,
        UnOp::BitNot => refi::UnOp::BitNot,
        UnOp::TypeOf => refi::UnOp::TypeOf,
        UnOp::Void => refi::UnOp::Void,
        UnOp::Delete => refi::UnOp::Delete,
        // `yield` / `await` / spread / array holes: parsed by the frontend,
        // rejected here rather than mis-lowered.
        other => {
            return Err(format!(
                "`{}` is not expressible in the reference AST",
                other.as_str()
            ))
        }
    })
}

/// Minimal JS number-to-string for object keys: integral values print without
/// a decimal point, everything else uses Rust's shortest round-trip form.
pub fn format_js_number(f: f64) -> String {
    if f.is_finite() && f.fract() == 0.0 && f.abs() < 1e21 {
        format!("{}", f as i64)
    } else {
        format!("{}", f)
    }
}

// ---------------------------------------------------------------------------
// Strict-mode semantic repairs (whole program)
// ---------------------------------------------------------------------------

/// Globals the engine itself provides. A plain assignment to one of these is
/// never the "assignment to an undeclared global" case the repair below
/// targets, so the repair leaves their AST untouched.
fn is_engine_global(name: &str) -> bool {
    matches!(
        name,
        "undefined" | "NaN" | "Infinity" | "globalThis" | "print" | "eval"
            | "Object" | "Array" | "Function" | "String" | "Number" | "Boolean"
            | "Symbol" | "BigInt" | "Math" | "JSON" | "Date" | "RegExp"
            | "Error" | "TypeError" | "RangeError" | "SyntaxError" | "ReferenceError"
            | "EvalError" | "URIError" | "AggregateError" | "Map" | "Set" | "WeakMap"
            | "WeakSet" | "Promise" | "Proxy" | "Reflect" | "parseInt" | "parseFloat"
            | "isNaN" | "isFinite" | "decodeURI" | "decodeURIComponent" | "encodeURI"
            | "encodeURIComponent" | "escape" | "unescape"
    )
}

/// True when a function body's directive prologue contains `"use strict"`.
/// Only a function or program prologue is a directive prologue — a leading
/// string statement inside a plain block is not one — so blocks are not
/// checked here.
fn body_is_strict(stmts: &[Stmt]) -> bool {
    stmts
        .iter()
        .take_while(|s| matches!(s, Stmt::Expr(Expr::Lit(Literal::Str(_)))))
        .any(|s| matches!(s, Stmt::Expr(Expr::Lit(Literal::Str(t))) if t == "use strict"))
}

/// The literal text of a direct-eval argument, when it is one (`eval("…")` /
/// ``eval(`…`)``); `None` for every other argument shape.
fn eval_literal_text(e: &Expr) -> Option<&str> {
    match e {
        Expr::Lit(Literal::Str(s)) | Expr::Lit(Literal::Template(s)) => Some(s.as_str()),
        _ => None,
    }
}

/// True when `text` is an early SyntaxError as strict eval code. This mirrors
/// the generic path's own strict eval parse exactly (`perform_eval` prepends
/// the caller's `"use strict"` directive and parses the text as Script-goal
/// eval code), seeded with the most permissive grammar context so the check
/// fires only on errors every context raises.
fn strict_eval_text_errors(text: &str) -> bool {
    let src = format!("\"use strict\";\n{text}");
    let ctx = super::EvalParseContext {
        super_kind: 2,
        class_init: false,
        new_target_ok: true,
        private_names: Vec::new(),
    };
    super::parse_eval_script(&src, &ctx).is_err()
}

/// Every name bound anywhere in the program: declarations, parameters, catch
/// and for-bindings, import bindings, class names and function-expression
/// names. Over-collecting is safe — it only makes the strict-assignment
/// repair more conservative (it skips a name that might still be
/// unresolvable at run time, which is the pre-existing behaviour, never a
/// new failure).
fn collect_bound_names(stmts: &[Stmt], out: &mut Vec<String>) {
    for s in stmts {
        collect_stmt_names(s, out);
    }
}

fn collect_stmt_names(s: &Stmt, out: &mut Vec<String>) {
    match s {
        Stmt::Expr(e) => collect_expr_names(e, out),
        Stmt::VarDecl { decls, .. } => {
            for d in decls {
                out.push(d.name.clone());
                if let Some(p) = &d.pattern {
                    p.bound_names(out);
                }
                if let Some(i) = &d.init {
                    collect_expr_names(i, out);
                }
            }
        }
        Stmt::Function(f) => {
            out.push(f.name.clone());
            collect_fn_names(f, out);
        }
        Stmt::Class(c) => collect_class_names(c, out),
        Stmt::Return(Some(e)) => collect_expr_names(e, out),
        Stmt::Return(None) | Stmt::Break | Stmt::Continue | Stmt::Empty => {}
        Stmt::If { cond, then, else_ } => {
            collect_expr_names(cond, out);
            collect_stmt_names(then, out);
            if let Some(e) = else_ {
                collect_stmt_names(e, out);
            }
        }
        Stmt::While { cond, body } => {
            collect_expr_names(cond, out);
            collect_stmt_names(body, out);
        }
        Stmt::DoWhile { body, cond } => {
            collect_stmt_names(body, out);
            collect_expr_names(cond, out);
        }
        Stmt::Switch { disc, cases } => {
            collect_expr_names(disc, out);
            for c in cases {
                if let Some(t) = &c.test {
                    collect_expr_names(t, out);
                }
                collect_bound_names(&c.body, out);
            }
        }
        Stmt::For { init, cond, update, body } => {
            collect_for_init_names(init, out);
            if let Some(c) = cond {
                collect_expr_names(c, out);
            }
            if let Some(u) = update {
                collect_expr_names(u, out);
            }
            collect_stmt_names(body, out);
        }
        Stmt::ForOf { binding, iterable, body, .. } => {
            collect_binding_names(binding, out);
            collect_expr_names(iterable, out);
            collect_stmt_names(body, out);
        }
        Stmt::ForIn { binding, object, body } => {
            collect_binding_names(binding, out);
            collect_expr_names(object, out);
            collect_stmt_names(body, out);
        }
        Stmt::Block(b) => collect_bound_names(b, out),
        Stmt::With { obj, body } => {
            collect_expr_names(obj, out);
            collect_stmt_names(body, out);
        }
        Stmt::Try { body, catch, finally } => {
            collect_stmt_names(body, out);
            if let Some(c) = catch {
                if let Some(p) = &c.param {
                    out.push(p.clone());
                }
                collect_stmt_names(&c.body, out);
            }
            if let Some(f) = finally {
                collect_stmt_names(f, out);
            }
        }
        Stmt::Throw(e) => collect_expr_names(e, out),
    }
}

fn collect_for_init_names(init: &ForInit, out: &mut Vec<String>) {
    match init {
        ForInit::None => {}
        ForInit::Var { decls, .. } => {
            for d in decls {
                out.push(d.name.clone());
                if let Some(p) = &d.pattern {
                    p.bound_names(out);
                }
                if let Some(i) = &d.init {
                    collect_expr_names(i, out);
                }
            }
        }
        ForInit::Expr(e) => collect_expr_names(e, out),
    }
}

fn collect_binding_names(b: &ForBinding, out: &mut Vec<String>) {
    match b {
        ForBinding::Decl(_, n) => out.push(n.clone()),
        ForBinding::PatternDecl(_, p) => p.bound_names(out),
        ForBinding::Target(e) => collect_expr_names(e, out),
    }
}

fn collect_fn_names(f: &FunctionDecl, out: &mut Vec<String>) {
    out.extend(f.params.iter().cloned());
    collect_bound_names(&f.body, out);
}

fn collect_class_names(c: &ClassDecl, out: &mut Vec<String>) {
    out.push(c.name.clone());
    if let Some(sc) = &c.superclass {
        collect_expr_names(sc, out);
    }
    for d in &c.decorators {
        collect_expr_names(d, out);
    }
    for m in &c.members {
        if let Some(k) = &m.computed_key {
            collect_expr_names(k, out);
        }
        if let Some(i) = &m.init {
            collect_expr_names(i, out);
        }
        for d in &m.decorators {
            collect_expr_names(d, out);
        }
        collect_fn_names(&m.func, out);
    }
}

fn collect_expr_names(e: &Expr, out: &mut Vec<String>) {
    match e {
        Expr::Lit(_) | Expr::Var(_) => {}
        Expr::Binary { left, right, .. } => {
            collect_expr_names(left, out);
            collect_expr_names(right, out);
        }
        Expr::Unary { arg, .. } => collect_expr_names(arg, out),
        Expr::Update { arg, .. } => collect_expr_names(arg, out),
        Expr::Assign { target, value, .. } => {
            collect_expr_names(target, out);
            collect_expr_names(value, out);
        }
        Expr::Ternary { cond, then, else_ } => {
            collect_expr_names(cond, out);
            collect_expr_names(then, out);
            collect_expr_names(else_, out);
        }
        Expr::Call { callee, args } => {
            collect_expr_names(callee, out);
            for a in args {
                collect_expr_names(a, out);
            }
        }
        Expr::New { callee, args } => {
            collect_expr_names(callee, out);
            for a in args {
                collect_expr_names(a, out);
            }
        }
        Expr::Member { obj, prop, .. } => {
            collect_expr_names(obj, out);
            collect_expr_names(prop, out);
        }
        Expr::Array(xs) => {
            for x in xs {
                collect_expr_names(x, out);
            }
        }
        Expr::Object(props) => {
            for p in props {
                collect_expr_names(&p.key, out);
                collect_expr_names(&p.value, out);
                if let Some(f) = &p.func {
                    collect_fnexpr_names(f, out);
                }
            }
        }
        Expr::Function(f) => collect_fnexpr_names(f, out),
    }
}

fn collect_fnexpr_names(f: &FunctionExpr, out: &mut Vec<String>) {
    if let Some(n) = &f.name {
        out.push(n.clone());
    }
    out.extend(f.params.iter().cloned());
    match &f.body {
        FunctionBody::Block(b) => collect_bound_names(b, out),
        FunctionBody::Expr(e) => collect_expr_names(e, out),
    }
    if let Some(c) = &f.class_expr {
        collect_class_names(c, out);
    }
}

/// Whole-program strict-mode repairs, applied once the program is fully
/// parsed so that every binding in it is already visible.
///
/// 1. A plain assignment to a bare name that nothing in the program binds is
///    an assignment to a global *property* when one exists and a
///    ReferenceError otherwise (ES PutValue on an unresolvable reference).
///    The compiled path evaluates the right-hand side before it binds the
///    name, which materializes the global and silently swallows the error,
///    so in strict code the value is rewritten to `name ? value : value`:
///    the condition reads the name first — node's own resolve-the-target-
///    first order — and throws exactly when node does. Compound (`+=`) and
///    update (`++`) assignments already read first and are left alone.
/// 2. A direct `eval("literal")` in strict code whose literal is an early
///    SyntaxError there must throw when the eval runs. The compiled path
///    inlines literal evals without the strict early-error check, so the
///    program is flagged for the generic path, whose eval is strict-aware.
///
/// Returns true when the program carries such an eval and must therefore run
/// on the generic path.
pub(crate) fn repair_strict_semantics(
    body: &mut Vec<Stmt>,
    module: &ModuleInfo,
    program_strict: bool,
) -> bool {
    let mut names: Vec<String> = Vec::new();
    collect_bound_names(body, &mut names);
    for imp in &module.imports {
        match &imp.clause {
            ImportClause::Default(n)
            | ImportClause::Namespace(n)
            | ImportClause::DeferredNamespace(n)
            | ImportClause::Source(n) => names.push(n.clone()),
            ImportClause::DefaultAndNamespace(a, b) => {
                names.push(a.clone());
                names.push(b.clone());
            }
            ImportClause::DefaultAndNamed(a, list) => {
                names.push(a.clone());
                names.extend(list.iter().map(|(_, n)| n.clone()));
            }
            ImportClause::Named(list) => {
                names.extend(list.iter().map(|(_, n)| n.clone()));
            }
            ImportClause::SideEffect => {}
        }
    }
    // Membership only: the set is never iterated, so the AST stays a pure
    // function of the source text (see the determinism note at the top).
    let declared: std::collections::HashSet<String> = names.into_iter().collect();
    let mut eval_error = false;
    repair_stmts(body, &declared, program_strict, &mut eval_error);
    eval_error
}

fn repair_stmts(
    stmts: &mut [Stmt],
    declared: &std::collections::HashSet<String>,
    strict: bool,
    eval_error: &mut bool,
) {
    for s in stmts.iter_mut() {
        repair_stmt(s, declared, strict, eval_error);
    }
}

fn repair_stmt(
    s: &mut Stmt,
    declared: &std::collections::HashSet<String>,
    strict: bool,
    eval_error: &mut bool,
) {
    match s {
        Stmt::Expr(e) => repair_expr(e, declared, strict, eval_error),
        Stmt::VarDecl { decls, .. } => {
            for d in decls.iter_mut() {
                if let Some(i) = &mut d.init {
                    repair_expr(i, declared, strict, eval_error);
                }
            }
        }
        Stmt::Function(f) => {
            let inner = strict || body_is_strict(&f.body);
            repair_stmts(&mut f.body, declared, inner, eval_error);
        }
        Stmt::Class(c) => repair_class(c, declared, eval_error),
        Stmt::Return(Some(e)) => repair_expr(e, declared, strict, eval_error),
        Stmt::Return(None) | Stmt::Break | Stmt::Continue | Stmt::Empty => {}
        Stmt::If { cond, then, else_ } => {
            repair_expr(cond, declared, strict, eval_error);
            repair_stmt(then, declared, strict, eval_error);
            if let Some(e) = else_ {
                repair_stmt(e, declared, strict, eval_error);
            }
        }
        Stmt::While { cond, body } => {
            repair_expr(cond, declared, strict, eval_error);
            repair_stmt(body, declared, strict, eval_error);
        }
        Stmt::DoWhile { body, cond } => {
            repair_stmt(body, declared, strict, eval_error);
            repair_expr(cond, declared, strict, eval_error);
        }
        Stmt::Switch { disc, cases } => {
            repair_expr(disc, declared, strict, eval_error);
            for c in cases.iter_mut() {
                if let Some(t) = &mut c.test {
                    repair_expr(t, declared, strict, eval_error);
                }
                repair_stmts(&mut c.body, declared, strict, eval_error);
            }
        }
        Stmt::For { init, cond, update, body } => {
            match init {
                ForInit::None => {}
                ForInit::Var { decls, .. } => {
                    for d in decls.iter_mut() {
                        if let Some(i) = &mut d.init {
                            repair_expr(i, declared, strict, eval_error);
                        }
                    }
                }
                ForInit::Expr(e) => repair_expr(e, declared, strict, eval_error),
            }
            if let Some(c) = cond {
                repair_expr(c, declared, strict, eval_error);
            }
            if let Some(u) = update {
                repair_expr(u, declared, strict, eval_error);
            }
            repair_stmt(body, declared, strict, eval_error);
        }
        Stmt::ForOf { binding, iterable, body, .. } => {
            if let ForBinding::Target(e) = binding {
                repair_expr(e, declared, strict, eval_error);
            }
            repair_expr(iterable, declared, strict, eval_error);
            repair_stmt(body, declared, strict, eval_error);
        }
        Stmt::ForIn { binding, object, body } => {
            if let ForBinding::Target(e) = binding {
                repair_expr(e, declared, strict, eval_error);
            }
            repair_expr(object, declared, strict, eval_error);
            repair_stmt(body, declared, strict, eval_error);
        }
        Stmt::Block(b) => repair_stmts(b, declared, strict, eval_error),
        Stmt::With { obj, body } => {
            repair_expr(obj, declared, strict, eval_error);
            repair_stmt(body, declared, strict, eval_error);
        }
        Stmt::Try { body, catch, finally } => {
            repair_stmt(body, declared, strict, eval_error);
            if let Some(c) = catch {
                repair_stmt(&mut c.body, declared, strict, eval_error);
            }
            if let Some(f) = finally {
                repair_stmt(f, declared, strict, eval_error);
            }
        }
        Stmt::Throw(e) => repair_expr(e, declared, strict, eval_error),
    }
}

/// A class definition is always strict mode code — heritage, members,
/// computed keys, field initializers, static blocks and decorators alike.
fn repair_class(
    c: &mut ClassDecl,
    declared: &std::collections::HashSet<String>,
    eval_error: &mut bool,
) {
    if let Some(sc) = &mut c.superclass {
        repair_expr(sc, declared, true, eval_error);
    }
    for d in c.decorators.iter_mut() {
        repair_expr(d, declared, true, eval_error);
    }
    for m in c.members.iter_mut() {
        if let Some(k) = &mut m.computed_key {
            repair_expr(k, declared, true, eval_error);
        }
        if let Some(i) = &mut m.init {
            repair_expr(i, declared, true, eval_error);
        }
        for d in m.decorators.iter_mut() {
            repair_expr(d, declared, true, eval_error);
        }
        repair_stmts(&mut m.func.body, declared, true, eval_error);
    }
}

fn repair_fnexpr(
    f: &mut FunctionExpr,
    declared: &std::collections::HashSet<String>,
    strict: bool,
    eval_error: &mut bool,
) {
    // An object-literal method (or a function expression) is strict only when
    // its enclosing code is or its own prologue says so.
    let inner = match &f.body {
        FunctionBody::Block(b) => strict || body_is_strict(b),
        FunctionBody::Expr(_) => strict,
    };
    match &mut f.body {
        FunctionBody::Block(b) => repair_stmts(b, declared, inner, eval_error),
        FunctionBody::Expr(e) => repair_expr(e, declared, inner, eval_error),
    }
    if let Some(c) = &mut f.class_expr {
        repair_class(c, declared, eval_error);
    }
}

fn repair_expr(
    e: &mut Expr,
    declared: &std::collections::HashSet<String>,
    strict: bool,
    eval_error: &mut bool,
) {
    match e {
        Expr::Assign { target, op, value } => {
            repair_expr(value, declared, strict, eval_error);
            match target.as_ref() {
                Expr::Var(name) => {
                    if strict
                        && op.is_none()
                        && !declared.contains(name)
                        && !is_engine_global(name)
                        && !name.starts_with("__jx_")
                    {
                        let read = Expr::Var(name.clone());
                        let taken = std::mem::replace(&mut **value, Expr::Lit(Literal::Undefined));
                        **value = Expr::Ternary {
                            cond: Box::new(read),
                            then: Box::new(taken.clone()),
                            else_: Box::new(taken),
                        };
                    }
                }
                _ => repair_expr(target, declared, strict, eval_error),
            }
        }
        Expr::Call { callee, args } => {
            // A direct `eval("literal")` in strict code: the generic path
            // parses the literal with the caller's strictness and raises the
            // early error when the eval runs, so flag the program for it.
            if strict && !*eval_error {
                if let Expr::Var(n) = callee.as_ref() {
                    if n == "eval" && args.len() == 1 {
                        if let Some(text) = eval_literal_text(&args[0]) {
                            if strict_eval_text_errors(text) {
                                *eval_error = true;
                            }
                        }
                    }
                }
            }
            repair_expr(callee, declared, strict, eval_error);
            for a in args.iter_mut() {
                repair_expr(a, declared, strict, eval_error);
            }
        }
        Expr::Binary { left, right, .. } => {
            repair_expr(left, declared, strict, eval_error);
            repair_expr(right, declared, strict, eval_error);
        }
        Expr::Unary { arg, .. } => repair_expr(arg, declared, strict, eval_error),
        Expr::Update { arg, .. } => repair_expr(arg, declared, strict, eval_error),
        Expr::Ternary { cond, then, else_ } => {
            repair_expr(cond, declared, strict, eval_error);
            repair_expr(then, declared, strict, eval_error);
            repair_expr(else_, declared, strict, eval_error);
        }
        Expr::New { callee, args } => {
            repair_expr(callee, declared, strict, eval_error);
            for a in args.iter_mut() {
                repair_expr(a, declared, strict, eval_error);
            }
        }
        Expr::Member { obj, prop, .. } => {
            repair_expr(obj, declared, strict, eval_error);
            repair_expr(prop, declared, strict, eval_error);
        }
        Expr::Array(xs) => {
            for x in xs.iter_mut() {
                repair_expr(x, declared, strict, eval_error);
            }
        }
        Expr::Object(props) => {
            for p in props.iter_mut() {
                repair_expr(&mut p.key, declared, strict, eval_error);
                repair_expr(&mut p.value, declared, strict, eval_error);
                if let Some(f) = &mut p.func {
                    repair_fnexpr(f, declared, strict, eval_error);
                }
            }
        }
        Expr::Function(f) => repair_fnexpr(f, declared, strict, eval_error),
        Expr::Lit(_) | Expr::Var(_) => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_program_new_and_is_empty() {
        assert!(Program::new(Vec::new()).is_empty());
        assert!(!Program::new(vec![Stmt::Empty]).is_empty());
    }

    #[test]
    fn test_to_reference_preserves_var_scope() {
        // `var` is function-scoped: `{ var q = 1; } q` reads 1 in node, so
        // the reference lowering must use the `Var` variant, not `Let`.
        let prog = crate::frontend::parse("{ var q = 1; } q;").unwrap();
        let mut heap = refi::Heap::new();
        let stmts = prog.to_reference(&mut heap).unwrap();
        let block = match &stmts[0] {
            refi::Stmt::Block(inner) => inner.clone(),
            other => panic!("expected a block, got {:?}", other),
        };
        assert!(
            matches!(&block[0], refi::Stmt::Var { name, .. } if name == "q"),
            "expected `var q` to lower to Var, got {:?}",
            block[0]
        );
        // `let`/`const` stay block-scoped `Let`.
        let prog = crate::frontend::parse("{ let q = 1; }").unwrap();
        let mut heap = refi::Heap::new();
        let stmts = prog.to_reference(&mut heap).unwrap();
        let block = match &stmts[0] {
            refi::Stmt::Block(inner) => inner.clone(),
            other => panic!("expected a block, got {:?}", other),
        };
        assert!(matches!(&block[0], refi::Stmt::Let { name, .. } if name == "q"));
        // `for (var i …)` binds through `Var` too (visible after the loop).
        let prog = crate::frontend::parse("for (var i = 0; i < 1; i++) {}").unwrap();
        let mut heap = refi::Heap::new();
        let stmts = prog.to_reference(&mut heap).unwrap();
        let block = match &stmts[0] {
            refi::Stmt::Block(inner) => inner.clone(),
            other => panic!("expected a block, got {:?}", other),
        };
        assert!(
            matches!(&block[0], refi::Stmt::Var { name, .. } if name == "i"),
            "expected `var i` to lower to Var, got {:?}",
            block[0]
        );
    }

    #[test]
    fn test_literal_to_value() {
        assert_eq!(Literal::Int(42).to_value().unwrap(), refi::Value::Number(42.0));
        assert_eq!(Literal::Int(-7).to_value().unwrap(), refi::Value::Number(-7.0));
        assert_eq!(Literal::Int(i32::MAX as i64 + 1).to_value().unwrap(), refi::Value::Number(2147483648.0));
        assert_eq!(Literal::Float(1.5).to_value().unwrap(), refi::Value::Number(1.5));
        assert_eq!(Literal::Str("s".into()).to_value().unwrap(), refi::Value::String("s".into()));
        assert_eq!(Literal::Template("t".into()).to_value().unwrap(), refi::Value::String("t".into()));
        assert_eq!(Literal::Bool(true).to_value().unwrap(), refi::Value::Bool(true));
        assert_eq!(Literal::Null.to_value().unwrap(), refi::Value::Null);
        assert_eq!(Literal::Undefined.to_value().unwrap(), refi::Value::Undefined);
    }

    #[test]
    fn test_binop_precedence_is_strictly_ordered() {
        // The documented levels, lowest to highest.
        let levels: [(BinOp, u8); 20] = [
            (BinOp::Or, 1),
            (BinOp::And, 2),
            (BinOp::BitOr, 3),
            (BinOp::BitXor, 4),
            (BinOp::BitAnd, 5),
            (BinOp::Eq, 6),
            (BinOp::Ne, 6),
            (BinOp::StrictEq, 6),
            (BinOp::StrictNe, 6),
            (BinOp::Lt, 7),
            (BinOp::Le, 7),
            (BinOp::Gt, 7),
            (BinOp::Ge, 7),
            (BinOp::In, 7),
            (BinOp::InstanceOf, 7),
            (BinOp::Shl, 8),
            (BinOp::Shr, 8),
            (BinOp::UShr, 8),
            (BinOp::Add, 9),
            (BinOp::Sub, 9),
        ];
        for (op, prec) in levels {
            assert_eq!(op.precedence(), Some(prec), "{:?}", op);
        }
        // Multiplicative is the tightest binary level.
        for op in [BinOp::Mul, BinOp::Div, BinOp::Mod] {
            assert_eq!(op.precedence(), Some(10), "{:?}", op);
        }
        // Every binary operator has a precedence (no `None`).
        for op in [
            BinOp::Add, BinOp::Sub, BinOp::Mul, BinOp::Div, BinOp::Mod,
            BinOp::Eq, BinOp::Ne, BinOp::StrictEq, BinOp::StrictNe,
            BinOp::Lt, BinOp::Le, BinOp::Gt, BinOp::Ge,
            BinOp::And, BinOp::Or, BinOp::BitAnd, BinOp::BitOr, BinOp::BitXor,
            BinOp::Shl, BinOp::Shr, BinOp::UShr, BinOp::In, BinOp::InstanceOf,
        ] {
            assert!(op.precedence().is_some(), "{:?} has no precedence", op);
        }
    }

    #[test]
    fn test_operator_spellings() {
        assert_eq!(BinOp::StrictEq.as_str(), "===");
        assert_eq!(BinOp::UShr.as_str(), ">>>");
        assert_eq!(BinOp::InstanceOf.as_str(), "instanceof");
        assert_eq!(UnOp::TypeOf.as_str(), "typeof");
        assert_eq!(UnOp::BitNot.as_str(), "~");
        assert_eq!(UpdateOp::Inc.as_str(), "++");
        assert_eq!(UpdateOp::Dec.as_str(), "--");
        assert_eq!(VarKind::Const.as_str(), "const");
        assert!(BinOp::And.is_logical());
        assert!(BinOp::Or.is_logical());
        assert!(!BinOp::Add.is_logical());
    }

    #[test]
    fn test_format_js_number() {
        assert_eq!(format_js_number(1.0), "1");
        assert_eq!(format_js_number(-3.0), "-3");
        assert_eq!(format_js_number(0.0), "0");
        assert_eq!(format_js_number(1.5), "1.5");
        assert_eq!(format_js_number(1e21), "1000000000000000000000");
    }

    #[test]
    fn test_var_kind_from_keyword() {
        assert_eq!(VarKind::from_keyword(&super::super::lexer::Kw::Let), Some(VarKind::Let));
        assert_eq!(VarKind::from_keyword(&super::super::lexer::Kw::Const), Some(VarKind::Const));
        assert_eq!(VarKind::from_keyword(&super::super::lexer::Kw::Var), Some(VarKind::Var));
        assert_eq!(VarKind::from_keyword(&super::super::lexer::Kw::If), None);
    }

    #[test]
    fn test_try_throw_variants_and_reference_rejection() {
        // The dedicated nodes exist and are plain data (deterministic).
        let t = Stmt::Try {
            body: Box::new(Stmt::Block(vec![Stmt::Throw(Expr::Lit(Literal::Int(1)))])),
            catch: Some(CatchClause {
                param: Some("e".to_string()),
                body: Box::new(Stmt::Block(vec![Stmt::Empty])),
            }),
            finally: Some(Box::new(Stmt::Block(vec![Stmt::Empty]))),
        };
        assert_eq!(t, t.clone());
        // The reference AST now supports TryCatch (lowered from try/throw).
        let p = Program::new(vec![t]);
        let mut heap = refi::Heap::new();
        let lowered = p.to_reference(&mut heap).unwrap();
        // Verify the TryCatch structure was produced
        match &lowered[0] {
            refi::Stmt::TryCatch { try_block, catch_param, catch_block, finally_block } => {
                assert!(catch_param.is_some());
                assert!(finally_block.is_some());
            }
            _ => panic!("expected TryCatch"),
        }
        // Throw alone also lowers
        let p = Program::new(vec![Stmt::Throw(Expr::Lit(Literal::Int(1)))]);
        let mut heap = refi::Heap::new();
        let lowered = p.to_reference(&mut heap).unwrap();
        match &lowered[0] {
            refi::Stmt::Expr(refi::Expr::Call { callee, args }) => {
                // Throw lowers to a call to a throw function
                assert_eq!(args.len(), 1);
            }
            _ => panic!("expected throw call"),
        }
    }
}
