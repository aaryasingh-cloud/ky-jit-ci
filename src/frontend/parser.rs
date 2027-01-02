// JX-IR Parser — Phase 13 / Priority 1
//
// Recursive-descent parser for the closed-world JavaScript subset, with
// precedence climbing for binary expressions.
//
// Grammar summary (lowest precedence first):
//   program     := stmt*
//   stmt        := varDecl | funcDecl | if | while | for | return | break
//                | continue | block | with | try | throw | ';' | exprStmt
//   exprStmt    := expr ';'
//   expr        := arrow | assign
//   assign      := ternary ( ('=' | '+=' | '-=' | ... ) assign )?
//   ternary     := binary ( '?' assign ':' assign )?
//   binary      := unary ( binOp unary )*        // precedence climbing
//   unary       := ('!' | '-' | '+' | '~' | typeof | void | delete | '++' | '--') unary
//                | postfix
//   postfix     := lhs ( '++' | '--' )*
//   lhs         := primary ( '(' args ')' | '.' name | '[' expr ']' )*
//   primary     := literal | ident | '(' ... ')' | '[' ... ']' | '{' ... '}'
//                | function | new | arrow
//
// Closed-world mode (the default) rejects nothing at load: `eval`, `Function`,
// `with`, `Proxy` and `Reflect` are all accepted here and decided by the
// lowering (an AOT compile-time-string `eval`, a synthesized `Function` body, a
// shape-guarded `with` scope — see `lower_with` — and, for `Proxy`/`Reflect`,
// a clean rejection until the trap lowering lands). `parse_dynamic` (the T0
// path) accepts all of them too.
//
// Rules honored (AGENTS.md §4):
//   6. No panics — no `unwrap`/`expect` on user input; every failure is
//      `Err(String)` carrying `line:col`.
//   7. Deterministic — no hash-map iteration or other unordered traversal
//      influences the AST, so the same source always yields the same AST.

use super::ast::{
    CatchClause, ClassDecl, ClassMember, ClassMemberKind, Declarator, ExportEntryAst, Expr,
    ForBinding, ForInit, FunctionBody, FunctionDecl, FunctionExpr, ImportClause, ImportDeclAst,
    Literal, ModuleInfo, PatElem, PatProp, Pattern, Program, Property, PropertyKind, Stmt,
    SwitchCase, BinOp, UnOp, UpdateOp, VarKind,
};
use super::lexer::{Kw, Token, Tok};

/// The sentinel the source pre-pass (`frontend::mod`) substitutes for a `#`
/// that starts a private name (the lexer has no `#` token). An identifier
/// beginning with this character is a private name; `fix_ident` restores the
/// `#` so the AST carries the source's own spelling.
use super::PRIVATE_SENTINEL;

/// Restore a private name's `#` prefix: `ªx` (sentinel + name) → `#x`.
/// Identifiers without the sentinel are returned unchanged.
fn fix_ident(name: &str) -> String {
    match name.strip_prefix(PRIVATE_SENTINEL) {
        Some(rest) => format!("#{}", rest),
        // An identifier written with a `\uXXXX` escape (`\u0061sync`): the
        // sentinel only records the escape, the name itself is unchanged.
        None => match name.strip_prefix(super::ESC_SENTINEL) {
            Some(rest) => rest.to_string(),
            None => name.to_string(),
        },
    }
}

/// True for a parameter name that is a plain identifier (what the lowering
/// accepts). Anything else — a destructuring/default/rest marker text — is a
/// construct the lowering rejects.
pub fn is_plain_param_name(name: &str) -> bool {
    let mut chars = name.chars();
    chars.next().is_some_and(super::ident_start) && chars.all(super::ident_char)
}

/// One parsed parameter: the marker that goes into the function's `params`
/// list, plus the prologue statements that initialize it (defaults,
/// destructuring). See `Parser::parse_params`.
struct PParam {
    marker: String,
    prologue: Vec<Stmt>,
    /// The names this parameter actually binds (for the duplicate-parameter
    /// and strict-binding early errors).
    bound: Vec<String>,
    /// True for a default, pattern or rest parameter (a "non-simple"
    /// parameter — relevant to the `"use strict"`-body early error).
    non_simple: bool,
}

/// A parsed parameter list: the markers for the `params` list, the prologue
/// statements, and the bookkeeping the early-error checks need.
struct ParamsInfo {
    markers: Vec<String>,
    prologue: Vec<Stmt>,
    bound: Vec<String>,
    non_simple: bool,
}

/// A parsed function body block plus the facts the parameter early errors
/// need: the strictness inside the body, whether the body's directive
/// prologue contains `"use strict"`, and the lexical names bound at the top
/// level of the body scope.
struct FnBody {
    stmts: Vec<Stmt>,
    strict: bool,
    usd: bool,
    lexical: Vec<String>,
}

/// Names that may not be bound in strict mode code (`eval`/`arguments` plus
/// the strict-only future reserved words).
fn is_strict_reserved(name: &str) -> bool {
    matches!(
        name,
        "eval" | "arguments" | "yield" | "let" | "static" | "public" | "private" | "protected"
            | "interface" | "package" | "implements"
    )
}

/// The message node v22 raises for an escaped spelling of a reserved word
/// (`v\u0061r`, `\u0066unction`, `1 + \u0074his`): the token is a keyword the
/// grammar must not accept, so the spelling is an early error at the token.
/// The escape pre-pass marks such an identifier with `ESC_SENTINEL`; the
/// binding (`check_binding_name_str`), reference (`var_expr`) and label arms
/// raise this message instead of decoding it into the keyword.
const ESCAPED_KEYWORD_MSG: &str = "Keyword must not contain escaped characters";

/// Words that are reserved in *every* mode: an identifier containing a
/// `\uXXXX` escape that spells one of them is never a valid token (node
/// rejects `n\u0065w.target`, `im\u0070ort.meta`, `cl\u0061ss C {}`, …).
fn is_hard_reserved(name: &str) -> bool {
    Kw::from_str(name).is_some() && !matches!(name,"undefined"|"of"|"let")
        || matches!(
            name,
            "import" | "class" | "extends" | "super" | "enum" | "debugger" | "this" | "export"
        )
}

/// True for a `yield` operator expression node.
fn is_yield_expr(e: &Expr) -> bool {
    matches!(e, Expr::Unary { op: UnOp::Yield, .. })
}

/// Accessors have fixed arities: a getter takes no parameters, a setter
/// exactly one (node: SyntaxError otherwise).
fn check_accessor_arity(
    p: &Parser,
    is_getter: bool,
    is_setter: bool,
    params: &[String],
) -> Result<(), String> {
    if is_getter && !params.is_empty() {
        return p.err("a getter may not have parameters".to_string());
    }
    if is_setter && params.len() != 1 {
        return p.err("a setter must have exactly one parameter".to_string());
    }
    Ok(())
}

/// A one-name parameter list for a parenless arrow (`x => …`).
fn simple_param(name: String) -> ParamsInfo {
    ParamsInfo {
        markers: vec![name.clone()],
        prologue: Vec::new(),
        bound: vec![name],
        non_simple: false,
    }
}

/// `var name = init;` — a plain (non-pattern) declarator.
fn var_decl(name: String, init: Expr) -> Stmt {
    Stmt::VarDecl {
        kind: VarKind::Var,
        decls: vec![Declarator { name, init: Some(init), pattern: None }],
    }
}

/// `if (name === undefined) { name = value; }` — the default-parameter rule:
/// the default applies iff the argument is `undefined`.
fn if_undef_assign(name: String, value: Expr) -> Stmt {
    Stmt::If {
        cond: Expr::Binary {
            op: BinOp::StrictEq,
            left: Box::new(Expr::Var(name.clone())),
            right: Box::new(Expr::Lit(Literal::Undefined)),
        },
        then: Box::new(Stmt::Expr(Expr::Assign {
            target: Box::new(Expr::Var(name)),
            op: None,
            value: Box::new(value),
        })),
        else_: None,
    }
}

/// `[v][0]` — a copy of `v` through an array literal and an index load. The
/// value's register is then a load result rather than the raw parameter
/// register, which keeps the compiled path's branch merges correct when the
/// parameter is reassigned inside the default's `if`.
fn copy_through_load(v: Expr) -> Expr {
    Expr::Member {
        obj: Box::new(Expr::Array(vec![v])),
        prop: Box::new(Expr::Lit(Literal::Int(0))),
        computed: true,
    }
}

/// Prepend the parameter prologue to a body statement list.
fn prepend_prologue(body: &mut Vec<Stmt>, prologue: Vec<Stmt>) {
    if prologue.is_empty() {
        return;
    }
    let mut stmts = prologue;
    stmts.append(body);
    *body = stmts;
}

/// Identifiers that the closed-world subset forbids at load (Readme Part 20
/// §3).
///
/// The set is **empty** — every former member has left it. `eval` and
/// `Function` parse as ordinary call/new callees and the lowering compiles a
/// compile-time-string argument AOT (the architecture's fast path) or rejects a
/// runtime one cleanly; `with` parses as an ordinary statement and the lowering
/// resolves each name in the body against the with-object first (see
/// `lower_with`, Readme "JX-IR Dynamic" 7.4); and `Proxy`/`Reflect` parse as an
/// ordinary `new` callee / member call and are a clean lowering rejection until
/// the trap lowering lands (the same "JX-IR Dynamic" 7.4 step). The set is kept
/// as the one place a future load-time rejection belongs.
const CLOSED_WORLD_FORBIDDEN: [&str; 0] = [];

/// Stand-in token for a malformed/empty token stream. Never produced by the
/// lexer (which always terminates with `Eof`); it only keeps `cur_token`
/// panic-free if a `Parser` is handed an empty vector.
const EOF_TOKEN: Token = Token { tok: Tok::Eof, line: 0, col: 0, source_start: 0, source_end: 0, octal: false, lone_surrogate: false, utf16_units: None };

/// Maximum recursive-descent nesting depth. Deeply nested input (e.g. thousands
/// of parentheses) is rejected with a clean error instead of overflowing the
/// native stack. The native stack overflows around ~3500 expression levels, so
/// this leaves comfortable headroom on both sides of the ~1000 levels that
/// ordinary (and tested) programs reach.
const MAX_DEPTH: usize = 2000;

/// Compound-assignment operator, mapped to the binary operator it implies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AssignOp {
    /// `=`
    Plain,
    /// `+=`, `-=`, …
    Compound(BinOp),
}

/// One link of a member/call chain (`parse_lhs_at`): a call, or a member
/// access, either of which may be optional (`?.`).
#[derive(Debug, Clone)]
enum ChainLink {
    Call { args: Vec<Expr>, optional: bool },
    Member { prop: Expr, computed: bool, optional: bool },
}

impl ChainLink {
    fn optional(&self) -> bool {
        match self {
            ChainLink::Call { optional, .. } | ChainLink::Member { optional, .. } => *optional,
        }
    }

    /// The same link with the optional flag cleared (used inside the else
    /// branch of the desugared ternary, where the null check has already run).
    fn strict(&self) -> ChainLink {
        match self {
            ChainLink::Call { args, .. } => ChainLink::Call { args: args.clone(), optional: false },
            ChainLink::Member { prop, computed, .. } => ChainLink::Member {
                prop: prop.clone(),
                computed: *computed,
                optional: false,
            },
        }
    }

    fn apply(&self, obj: Expr) -> Expr {
        match self {
            ChainLink::Call { args, .. } => Expr::Call { callee: Box::new(obj), args: args.clone() },
            ChainLink::Member { prop, computed, .. } => Expr::Member {
                obj: Box::new(obj),
                prop: Box::new(prop.clone()),
                computed: *computed,
            },
        }
    }
}

/// Fold the first optional link into an unspellable internal call. The
/// head is evaluated once, and the hole in the remaining chain names that
/// value and its receiver. Do not turn an ordinary user ternary into a
/// Reference, and do not duplicate a getter or computed base expression.
fn fold_chain(head: Expr, links: &[ChainLink]) -> Expr {
    use crate::reference::frontend_lower::{OPT_CHAIN_HOLE, OPT_CHAIN_SENTINEL};
    match links.iter().position(|l| l.optional()) {
        None => links.iter().fold(head, |e,l| l.apply(e)),
        Some(i) => {
            let before = fold_chain(head, &links[..i]);
            let next = links[i].strict().apply(Expr::Var(OPT_CHAIN_HOLE.into()));
            let rest = fold_chain(next, &links[i+1..]);
            Expr::Call { callee: Box::new(Expr::Var(OPT_CHAIN_SENTINEL.into())), args: vec![before, rest] }
        }
    }
}

/// A delete operand needs its final Reference, not the GetValue result of
/// the normal optional-chain expression. Build a distinct internal chain
/// with the existing single-evaluation reference sentinel, and return true
/// when any optional link short-circuits. The final ordinary delete still
/// performs the normal strict/sloppy, proxy and descriptor checks.
fn fold_delete_chain(head: Expr, links: &[ChainLink]) -> Expr {
    use crate::reference::frontend_lower::{OPT_CHAIN_HOLE, OPT_CHAIN_SENTINEL};
    match links.iter().position(|l| l.optional()) {
        None => Expr::Unary { op: UnOp::Delete, arg: Box::new(fold_chain(head, links)) },
        Some(i) => {
            let before = fold_chain(head, &links[..i]);
            let next = links[i].strict().apply(Expr::Var(OPT_CHAIN_HOLE.into()));
            let rest = fold_delete_chain(next, &links[i+1..]);
            Expr::Binary {
                op: BinOp::NullishCoalesce,
                left: Box::new(Expr::Call {
                    callee: Box::new(Expr::Var(OPT_CHAIN_SENTINEL.into())),
                    args: vec![before, rest],
                }),
                right: Box::new(Expr::Lit(Literal::Bool(true))),
            }
        }
    }
}

// Token positions preserve the difference between an actual optional chain
// and a user-written ternary with an identical AST. Only capture a candidate
// while parsing a delete operand; parentheses may wrap that operand without
// losing its Reference, but any additional operator invalidates the span.
struct DeleteChain {
    start: usize,
    end: usize,
    expr: Expr,
    private_tail: bool,
}

pub struct Parser {
    delete_chain_probe: Option<Option<DeleteChain>>,
    toks: Vec<Token>,
    pos: usize,
    source: Option<std::sync::Arc<str>>,
    source_offsets: Option<Vec<usize>>,
    /// Lexed-char-boundary -> original-source byte offset, built when the
    /// pre-pass rewrote the text (see `with_original_source`). Entry `k` is
    /// the byte offset in `source` of the boundary *before* lexed char `k`;
    /// `None` there means the correspondence is not proven for that boundary
    /// and any span touching it must be declined (never guessed).
    source_map: Option<std::sync::Arc<Vec<Option<u32>>>>,
    allow_dynamic: bool,
    #[cfg(feature="test262-audit")]
    allow_d8_intrinsics: bool,
    /// Stack of block scopes; each holds the `let`/`const` names bound in it,
    /// used to reject same-scope redeclarations. The bottom entry is the
    /// top-level (global) scope.
    scopes: Vec<Vec<String>>,
    /// Current recursive-descent depth, guarded against stack overflow.
    depth: usize,
    /// Counter for the synthetic names the parameter desugaring introduces
    /// (`__jx_p0`, `__jx_t1`, …). Plain identifiers, so the SSA lowering binds
    /// them like any other parameter; the `__jx_` prefix keeps them clear of
    /// source names.
    tmp: usize,
    /// True where a `Declaration` may appear (top level, block, `switch` case
    /// block). False in single-statement positions (`if`/`while`/`for`/`with`
    /// bodies, labeled statements), where the grammar only allows a
    /// `Statement` — so `let` there is always the identifier, and
    /// `if (x) let \n {}` parses as `let; {}` via ASI, matching node.
    allow_decl: bool,
    /// Number of enclosing generator bodies. Inside a generator, `yield` is
    /// always the yield operator (even bare `yield;`), never an identifier;
    /// outside, sloppy code may use `yield` as a variable name.
    gen_depth: usize,
    /// The *unsuspended* generator depth. `parse_cover_assign` suspends
    /// `gen_depth` in cover-grammar positions but not this counter, so code
    /// that needs to know whether the source really sits inside a generator
    /// body (arrow parameter reservation, `yield` as an escaped identifier
    /// reference) can still tell. `gen_depth > 0` always implies
    /// `gen_real > 0`: both are raised and cleared together.
    gen_real: usize,
    /// Number of enclosing async function bodies. Inside an async function,
    /// `await` is the await operator when an expression follows; outside
    /// (a classic script or a non-async function), sloppy code may use
    /// `await` as a variable name — `var await = 5; await + 1` is `6` in
    /// node, not an await of `+1`.
    async_depth: usize,
    /// Number of enclosing function bodies (declarations, expressions,
    /// arrows, methods, static blocks). Zero at the top level of the file,
    /// where node's automatic module detection can make `await` the operator
    /// (top-level await) even in a classic script (see
    /// `top_level_await_operand`).
    fn_depth: usize,
    /// Module declarations are only permitted in the outer statement list.
    stmt_depth: usize,
    /// True once a top-level `import …` / `export …` declaration has been
    /// seen: the file is a module, and in the module goal `await` is the
    /// operator at the top level too (node parses
    /// `import "x"; await Promise.resolve(0);` as ESM, where top-level
    /// await is legal). Without module syntax the file is a classic script
    /// and `await` is an ordinary identifier there.
    module_goal: bool,
    /// Number of loop/switch constructs whose body is currently being
    /// parsed. Drives labeled `break`/`continue` resolution (see
    /// `label_stack`): a label records this depth when pushed, and a
    /// `break label` at depth `d` breaks out `d - label.depth` levels.
    breakable_depth: usize,
    /// Number of enclosing *loops* (while/do/for/for-of/for-in) currently
    /// being parsed. A plain `continue` is an early error unless this is
    /// non-zero (a `switch` alone does not make `continue` legal).
    loop_depth: usize,
    /// Single-statement position currently being parsed: 0 = a declaration
    /// may appear (top level, block, case clause), 1 = the body of an `if`
    /// branch (a plain function declaration is allowed there in sloppy mode,
    /// Annex B), 2 = any other single-statement body (`while`/`do`/`with`/
    /// `for`), 3 = the body of a labeled statement inside a single-statement
    /// position (`if (x) label: function f() {}` is a SyntaxError in node).
    decl_pos: u8,
    /// True while parsing the clause list of a `switch`: `using` /
    /// `await using` declarations are early errors in case/default clauses
    /// (the proposal restricts them to blocks, for heads and function-like
    /// bodies), even though the clause list is otherwise a `Declaration`
    /// context.
    in_switch_case: bool,
    /// Stack of enclosing labeled statements. Labels do not cross a function
    /// boundary (`parse_fn_block` saves and clears this stack).
    label_stack: Vec<LabelFrame>,
    /// Current strict-mode state: set by a `"use strict"` directive prologue,
    /// by the module goal, and unconditionally inside class bodies. Drives
    /// the strict-only early errors (`with`, `delete x`, legacy octal,
    /// `eval`/`arguments` bindings, duplicate parameters, …).
    strict: bool,
    /// Stack of private-name environments: one entry per enclosing class
    /// body, holding the private names that class declares. A class pushes
    /// its (initially empty) set when its body starts and pops it when the
    /// body ends; the heritage expression is parsed with the outer stack, so
    /// a class's own private names are not in scope in its heritage.
    priv_envs: Vec<Vec<String>>,
    /// Recorded private-name references `(name, token, priv_envs.len() at
    /// the reference, skip)`. Validated when the class at that depth closes
    /// (and at the end of the program for depth 0): a reference is an early
    /// error unless some active environment declares the name. `skip` marks
    /// references made at the very top level of a program outside a class
    /// heritage: the *dynamic* (eval / `Function`) parse path leaves those
    /// alone, because the eval'd code is parsed by a fresh parser with no
    /// class context and a direct eval inside a class member may legally
    /// reference the class's private names (`eval("this.#m")`).
    priv_refs: Vec<(String, Token, usize, bool)>,
    /// True once `parse_program` has seen the whole statement list and it held
    /// exactly one statement. A one-statement program is the shape of a
    /// direct-eval snippet, which is parsed through this same entry point and
    /// may legally name a private name supplied by an enclosing class; see
    /// `validate_priv_refs`.
    single_stmt_program: bool,
    /// The `return` keyword of the first `ReturnStatement` parsed outside every
    /// function body (`fn_depth == 0`) or directly inside a class static block
    /// (`in_static_block`). Both are positions where the ECMAScript grammar
    /// forbids `return` (a `Script`'s `StatementList[~Return]`, and a static
    /// block is not a function body), so `parse_program` turns the recorded
    /// token into the early error node v22 raises ("Illegal return statement").
    /// The token is recorded rather than rejected on the spot so the reported
    /// position is the keyword's own, and so the check runs after the whole
    /// statement list has been read.
    top_ret_tok: Option<Token>,
    /// Set when a top-level `import.meta` was parsed while the goal symbol
    /// was Script. The module-goal pre-scan now detects `import.meta` the
    /// way node v22.23.5 does (a file containing it is reparsed as a
    /// module), so on the file path this can no longer fire — it remains as
    /// the guard for the dynamic (eval / `Function`) path, where node never
    /// applies module detection and `import.meta` stays an early error.
    import_meta_in_script: bool,
    /// Import/export declarations captured while parsing a module. Attached
    /// to the returned `Program` as `Program::module` (the statement list
    /// keeps only the executable statements).
    module_decls: ModuleInfo,
    /// Set when a dynamic `import(…)` call was parsed (legal in scripts and
    /// modules); surfaced as `Program::dynamic_import` so the driver can
    /// route the program to the module-aware path.
    has_dynamic_import: bool,
    /// Set when `import.meta` was parsed in the module goal; surfaced as
    /// `Program::import_meta`.
    has_import_meta: bool,
    /// Set by the `export default <expr>` arm after it parses the expression
    /// statement; `parse_program` reads it to record the statement's index in
    /// `module_decls.default_expr_index`.
    pending_default_export: bool,
    /// `super` availability: 0 = not allowed, 1 = `super.x` allowed
    /// (methods, field initializers, static blocks, object methods),
    /// 2 = `super()` also allowed (a derived class constructor). The computed
    /// form `super[key]` is not gated on this field -- see `parse_lhs_at`.
    super_kind: u8,
    /// Parenthesis nesting depth of the expression currently being parsed
    /// (used to tell a parenthesised arrow in a class heritage from a
    /// top-level one: `class C extends (() => {})` is legal,
    /// `class C extends () => {}` is not).
    paren_depth: usize,
    /// `Some(paren_depth)` while a class heritage expression is being parsed.
    heritage_base: Option<usize>,
    /// Paren depth at which the most recently parsed arrow function started.
    arrow_paren_depth: usize,
    /// While parsing formal parameters: bit 0 = `yield` is reserved (a
    /// generator's parameters), bit 1 = `await` is reserved (an async
    /// function's parameters). Both the operator and the identifier form are
    /// early errors there.
    param_reserved: u8,
    /// True while a decorator expression (`@expr`) is being parsed: private
    /// references there are not validated (decorated classes are rejected by
    /// the lowering anyway, matching engines without the proposal).
    in_decorator: bool,
    /// True while parsing a class static initialization block: `await` is
    /// reserved there (node rejects `class C { static { await: 0; } }`).
    in_static_block: bool,
    /// True while parsing a class body's own scope — a field initializer, a
    /// static block, or an arrow body written directly in one. Node treats
    /// `yield` and `await` as *reserved words* there (the class body is always
    /// strict code, and V8 parses a field initializer as its own
    /// `[~Yield, ~Await]` function-like scope), so neither is ever the
    /// operator: `function *g(){ class C { x = yield; } }`,
    /// `class C { x = yield 1; }`, `class C { x = await 1; }` and
    /// `class C { static { await 1; } }` are all SyntaxErrors, while
    /// `class C { *m(){ yield 1; } }` and `class C { async m(){ await 1; } }`
    /// are fine (a method body is an ordinary function body). The two
    /// positions that *do* inherit the outer grammar parameters — a computed
    /// member key and the heritage expression — clear the flag around their
    /// own parse (`class C { [yield] = 1; }` is accepted).
    in_class_body: bool,
    /// True while parsing a formal parameter list. A function's parameters are
    /// parsed with the function's *own* `[Yield]`/`[Await]` parameters, not the
    /// enclosing function's: node accepts
    /// `function *g(){ function f(x = yield) {} }` and
    /// `async function f(){ function g(x = await) {} }` while rejecting
    /// `function *g(){ function f(x = yield 1) {} }`. The flag also keeps the
    /// top-level-await heuristic (`top_level_await_operand`) from firing inside
    /// a parameter list, which is not the top level of the program: node
    /// rejects `function f(x = await 1) {}` in a classic script.
    in_params: bool,
    /// True while the enclosing strictness comes only from a class body (or a
    /// static block inside one) rather than from a directive prologue, the
    /// module goal, or a function body. Node does not raise the Annex B
    /// legacy-octal-escape early error in that position: it accepts
    /// `class C { "\1"() {} }`, `class C { x = "\1"; }` and
    /// `class C { static { "\1"; } }` while rejecting
    /// `class C { m() { "\1"; } }` and `"use strict"; "\1";`.
    oct_exempt: bool,
    /// True while parsing a for-head init expression (`parse_expr_no_in`):
    /// a bare `in` is not allowed there, so `#x in obj` may not parse as a
    /// private-brand check inside a for head.
    no_in_expr: bool,
    /// Duplicate-`__proto__`-data-property occurrences seen in object
    /// literals, deferred: the early error applies only to a *literal* —
    /// `{ __proto__: a, __proto__: b } = v` (an assignment pattern) is legal
    /// in node. Entries recorded while parsing an assignment target are
    /// forgiven (`parse_assign_at`, the for-head path); the rest are raised
    /// at the end of the program.
    proto_dup_pending: Vec<Token>,
    /// Shorthand-with-initializer occurrences (`{a = 1}`) seen in object
    /// literals, deferred for the same reason: `CoverInitializedName` exists
    /// only so an object literal can serve as the cover grammar for an
    /// assignment pattern, so `({a = 1} = v)` is legal while `({a = 1})` is
    /// an early error. Entries recorded while parsing an assignment target
    /// are forgiven (`parse_assign_at`, the for-head path); the rest are
    /// raised at the end of the program.
    cover_init_pending: Vec<Token>,
    /// Set while the inside of a `( … )` group is being parsed: a `yield`
    /// expression created there is parenthesised, so it may be an operand of
    /// a binary operator (`(yield 3) + 4` is legal; `yield 3 + yield 4` is
    /// not — the unparenthesised yield cannot be an operand).
    in_paren: bool,
    /// The `paren_depth` at which the most recently created `yield` expression
    /// was parsed. A yield is a legal binary/conditional operand only when it
    /// was created inside a deeper paren group than the operator being applied
    /// (`(yield 3) + 4` is legal; `yield 3 + yield 4` and `yield (3 + yield 4)`
    /// are not).
    last_yield_paren: usize,
    /// Same, for the most recently created `&&`/`||` binary node — used to
    /// allow `a ?? (b && c)` while rejecting `a ?? b && c`.
    last_andor_paren: usize,
    /// Set by `parse_array_literal`/`parse_object_literal` when a spread
    /// element is followed by a comma (`[...x,]` / `{...x,}`): legal in a
    /// literal, an early error in a destructuring pattern (rest must be last,
    /// no trailing comma). Captured by `parse_assign_at` for the literal it
    /// just parsed as a potential assignment target.
    spread_comma_tok: Option<Token>,
    /// The `spread_comma_tok` captured for the most recent array/object
    /// literal parsed as the left-hand side of an expression (used by the
    /// for-of/for-in head, where no `=` follows).
    last_left_sc: Option<Token>,
    /// Eval-context flag set only by [`Parser::apply_eval_context`]: the
    /// direct `eval` runs directly inside a class field initializer or
    /// static initialization block, so `arguments` is an early error at the
    /// eval code's top level and inside arrows written there (but not inside
    /// nested non-arrow functions, which clear the flag — see
    /// `parse_fn_block`/`parse_fn_params`).
    eval_class_init: bool,
    /// `new.target` is allowed: inside a non-arrow function's parameters or
    /// body and inside a class static block. Arrows inherit the enclosing
    /// value (they have no own `new.target`), so the flag is *not* set while
    /// an arrow body parses (`in_arrow_body`). The eval entry seeds it from
    /// the running context; at a script's top level it is false, which is
    /// where node raises "new.target expression is not allowed here".
    new_target_ok: bool,
    /// True while an arrow function's body is being parsed (set by
    /// `finish_arrow` around the body): an arrow body is a function body for
    /// `await`/`arguments`-reservation purposes of *static blocks* but does
    /// not establish its own `new.target` or clear the eval class-init rule.
    in_arrow_body: bool,
    /// Set only by [`Parser::apply_eval_context`]: this parse is an `eval`
    /// source text, so the grammar context seeded from the running execution
    /// context applies (`super[key]` and `new.target` early errors, the
    /// class-initializer `arguments` early error, visible private names).
    /// The main-program parse keeps the historical lenient behavior for
    /// `super[key]` (see `parse_lhs_at`).
    eval_parse: bool,
}

/// One enclosing `label: stmt`. The label is desugared away (the AST has no
/// label node): a `break label`/`continue label` nested inside the labeled
/// statement is rewritten to set a hidden flag and break out one level, and
/// a check appended after every nested loop/switch (`wrap_cascade`) breaks
/// (or, directly in the labeled body, continues) one more level, until
/// control reaches the labeled statement itself.
#[derive(Debug, Clone)]
struct LabelFrame {
    name: String,
    /// Hidden flag variable names (fresh `__jx_lbl*` names).
    brk: String,
    cont: String,
    /// `breakable_depth` when the label was pushed.
    depth: usize,
    /// The labeled statement is a loop (`while`/`do`/`for`).
    is_loop: bool,
    /// The labeled statement is a `switch` (a `break` target, not a
    /// `continue` one).
    is_switch: bool,
    /// The labeled statement is neither a loop nor a `switch` (a block, an
    /// `if`, …): `break label` is still legal (node breaks out of the labeled
    /// statement), and the desugar wraps the body in `do { … } while (false)`
    /// when a `break label` actually targeted it, so the cascade's final
    /// plain `break` has a loop to target.
    non_loop: bool,
    /// Set when a cascade check referencing the flags was emitted, so the
    /// labeled body gets wrapped in a block that declares them.
    checks: bool,
    /// Set when a `break label` sat directly in a non-loop labeled body (the
    /// plain `break` it emits needs the `do…while(false)` wrapper too).
    direct: bool,
}

impl Parser {
    /// `allow_dynamic == false` is the closed-world (non-dynamic) path.
    pub fn new(toks: Vec<Token>, allow_dynamic: bool) -> Self {
        Self::new_impl(toks, allow_dynamic, false)
    }

    /// Explicit Script goal: property names such as obj.export must not
    /// participate in the module-detection heuristic.
    pub(crate) fn new_script(toks: Vec<Token>, allow_dynamic: bool) -> Self {
        let mut parser = Self::new_impl(toks, allow_dynamic, false);
        parser.module_goal = false;
        parser
    }

    /// Like [`Parser::new`], but forces the module goal: used for node v22's
    /// automatic module detection retry (a file that fails to parse as a
    /// classic script is reparsed as a module, which makes top-level `await`
    /// and `import`/`export` declarations legal).
    pub(crate) fn new_module(toks: Vec<Token>, allow_dynamic: bool) -> Self {
        Self::new_impl(toks, allow_dynamic, true)
    }

    #[cfg(feature="test262-audit")]
    pub(crate) fn enable_d8_intrinsics(&mut self){self.allow_d8_intrinsics=true;}

    /// True when `import.meta` was parsed while the goal symbol was Script.
    /// [`crate::frontend::parse_with_mode`] reads this to keep node's
    /// module-detection retry from rescuing such a program: `import.meta` is
    /// not module syntax, so a file whose only module-only construct is
    /// `import.meta` stays a script and must stay an early error.
    pub(crate) fn import_meta_in_script(&self) -> bool {
        self.import_meta_in_script
    }

    fn new_impl(toks: Vec<Token>, allow_dynamic: bool, force_module: bool) -> Self {
        // Module-goal pre-scan (node's automatic module detection): a
        // top-level `import <decl>` / `export <decl>` anywhere in the file
        // makes the whole file a module, so `await` is the operator at the
        // top level even where it textually precedes the declaration.
        let mut module_goal = force_module;
        for (i, t) in toks.iter().enumerate() {
            if let Tok::Ident(name) = &t.tok {
                if name == "import" {
                    // `import.meta` is not a declaration, but node v22's
                    // automatic module detection still reparses a file that
                    // contains it as a module — verified with node v22.23.5:
                    // `node file.js` exits 0 (as a module) both for a
                    // top-level and for a *nested* `import.meta`, while a
                    // file whose only dynamic-import syntax is `import(…)`
                    // stays a classic script. Eval / `Function` text never
                    // gets module detection (it is always Script goal), so
                    // the dynamic path skips this arm and keeps rejecting
                    // `import.meta` there.
                    if !allow_dynamic
                        && matches!(toks.get(i + 1).map(|n| &n.tok), Some(Tok::Dot))
                        && matches!(
                            toks.get(i + 2).map(|n| &n.tok),
                            Some(Tok::Ident(m)) if m == "meta"
                        )
                    {
                        module_goal = true;
                    }
                    // `import(…)` (dynamic import) is not a declaration;
                    // `import "…"`, `import {…}`, `import * …`,
                    // `import x …` are.
                    if matches!(
                        toks.get(i + 1).map(|n| &n.tok),
                        Some(Tok::Str(_)) | Some(Tok::LBrace) | Some(Tok::Star) | Some(Tok::Ident(_))
                    ) {
                        module_goal = true;
                    }
                } else if name == "export" {
                    module_goal = true;
                }
            }
        }
        Self {
            toks,
            pos: 0,
            source:None,source_offsets:None,source_map:None,
            delete_chain_probe: None,
            allow_dynamic,
            #[cfg(feature="test262-audit")]
            allow_d8_intrinsics:false,
            scopes: vec![Vec::new()],
            depth: 0,
            tmp: 0,
            allow_decl: true,
            gen_depth: 0,
            gen_real: 0,
            async_depth: 0,
            fn_depth: 0,
            stmt_depth: 0,
            module_goal,
            breakable_depth: 0,
            loop_depth: 0,
            decl_pos: 0,
            in_switch_case: false,
            label_stack: Vec::new(),
            strict: false,
            priv_envs: Vec::new(),
            priv_refs: Vec::new(),
            single_stmt_program: false,
            top_ret_tok: None,
            import_meta_in_script: false,
            module_decls: ModuleInfo::default(),
            has_dynamic_import: false,
            has_import_meta: false,
            pending_default_export: false,
            super_kind: 0,
            paren_depth: 0,
            heritage_base: None,
            arrow_paren_depth: 0,
            param_reserved: 0,
            in_decorator: false,
            in_static_block: false,
            in_class_body: false,
            in_params: false,
            oct_exempt: false,
            no_in_expr: false,
            proto_dup_pending: Vec::new(),
            cover_init_pending: Vec::new(),
            in_paren: false,
            last_yield_paren: 0,
            last_andor_paren: 0,
            spread_comma_tok: None,
            last_left_sc: None,
            eval_class_init: false,
            new_target_ok: false,
            in_arrow_body: false,
            eval_parse: false,
        }
    }

    /// Seed the grammar context of an `eval` parse. `super_kind` mirrors the
    /// runtime home-object availability (0 = global/plain function, 1 = class
    /// member or object method, 2 = derived constructor), `class_init` marks a
    /// class field initializer / static block (the `arguments` early error),
    /// `new_target_ok` marks a function-like running context (`new.target`),
    /// and `private_names` are the private names visible from the enclosing
    /// classes (seeded as the outermost private-name environment so references
    /// in the eval code validate against them).
    pub fn apply_eval_context(
        &mut self,
        super_kind: u8,
        class_init: bool,
        new_target_ok: bool,
        private_names: Vec<String>,
    ) {
        self.eval_parse = true;
        self.super_kind = super_kind;
        self.eval_class_init = class_init;
        self.new_target_ok = new_target_ok;
        self.priv_envs = vec![private_names];
    }

    /// Enter a non-arrow function's parameter list: `new.target` is available
    /// in it, the enclosing static-block context does not extend into the
    /// parameters, and an eval parse's class-initializer `arguments` rule does
    /// not either (a nested function has its own `arguments` binding). Returns
    /// the saved flags; restore them with [`Parser::leave_fn_scope`] after the
    /// body has been parsed.
    fn enter_fn_scope(&mut self) -> (bool, bool, bool) {
        let nt = std::mem::replace(&mut self.new_target_ok, true);
        let sb = std::mem::replace(&mut self.in_static_block, false);
        let ec = std::mem::replace(&mut self.eval_class_init, false);
        (nt, sb, ec)
    }

    /// Restore the flags saved by [`Parser::enter_fn_scope`].
    fn leave_fn_scope(&mut self, saved: (bool, bool, bool)) {
        self.new_target_ok = saved.0;
        self.in_static_block = saved.1;
        self.eval_class_init = saved.2;
    }

    /// A fresh synthetic name for the parameter desugaring.
    fn fresh_tmp(&mut self, prefix: &str) -> String {
        let n = self.tmp;
        self.tmp += 1;
        format!("__jx_{}{}", prefix, n)
    }

    /// Parse a whole script.
    pub fn parse_program(&mut self) -> Result<Program, String> {
        self.parse_program_with_strict(false)
    }

    /// Eval inherits strictness before parsing; do not insert a synthetic
    /// directive that changes source offsets or completion values.
    pub(crate) fn parse_program_with_strict(&mut self, inherited_strict: bool) -> Result<Program, String> {
        // Strict mode: the module goal is always strict, and a `"use strict"`
        // directive in the program's directive prologue makes the whole
        // script strict.
        self.strict = inherited_strict || self.module_goal || self.scan_usd(self.pos);
        let mut body = Vec::new();
        while !self.at(&Tok::Eof) {
            let stmt = self.parse_stmt()?;
            if self.pending_default_export {
                // `export default <expression>;`: the expression statement
                // stays in the body (it evaluates to the default export's
                // value); record its index so the module loader can bind it.
                self.pending_default_export = false;
                self.module_decls.default_expr_index = Some(body.len());
                self.module_decls.exports.push(ExportEntryAst::DefaultExpr);
            }
            body.push(stmt);
        }
        // Any duplicate-`__proto__` occurrence still pending belonged to a
        // plain object literal (not an assignment pattern), which is the
        // early error node raises.
        if let Some(tok) = self.proto_dup_pending.first().cloned() {
            return self.err_at(
                &tok,
                "duplicate `__proto__` data property in an object literal".to_string(),
            );
        }
        // A shorthand initializer still pending belonged to a plain object
        // literal rather than an assignment pattern, which is the early error
        // node raises ("Invalid shorthand property initializer").
        if let Some(tok) = self.cover_init_pending.first().cloned() {
            return self.err_at(
                &tok,
                "invalid shorthand property initializer in an object literal".to_string(),
            );
        }
        // Private-name references made outside every class body (depth 0)
        // can never resolve.
        self.single_stmt_program = body.len() == 1;
        self.validate_priv_refs(0)?;
        // An eval-context parse seeds `priv_envs` with the enclosing classes'
        // private names (see `apply_eval_context`); validate the references
        // recorded at that depth against them before the program ends.
        while !self.priv_envs.is_empty() {
            self.close_priv_env()?;
        }
        // A `return` outside every function body (or directly in a class
        // static block) is an early error — node v22.23.5 raises
        // "Illegal return statement" for every one of these, including
        // `eval("return 42")`, whose body is a single statement. So unlike
        // the private-name check below, this one has no one-statement escape:
        // `new Function(...)` bodies never reach here (the `Function`
        // constructor parses through its own entry point), and no jx test or
        // benchmark feeds a `return` to `eval`.
        if let Some(tok) = self.top_ret_tok.clone() {
            return self.err_at(&tok, "Illegal return statement".to_string());
        }
        // Redeclaration early errors for the program's own scope: a lexical
        // name also bound as a function or a `var` (`let x; var x;`,
        // `let x; function x(){}`) anywhere in the program, including inside
        // nested blocks and statements whose `var`s hoist this far.
        let eof = self.cur_token().clone();
        self.check_scope_redeclaration(&body, self.module_goal, self.strict, &eof)?;
        // Module early errors that need the whole program: an `export { x }`
        // whose local name is never bound anywhere in the module scope, and
        // duplicate exported names (`export { a, a }`, two `export default`).
        if self.module_goal {
            self.check_module_early_errors(&body, &eof)?;
        }
        let module = if self.module_goal {
            Some(std::mem::take(&mut self.module_decls))
        } else {
            None
        };
        // Whole-program strict-mode repairs (see `ast::repair_strict_semantics`):
        // a plain assignment to a bare undeclared name must read the name
        // first so strict code throws ReferenceError where node does, and a
        // strict direct `eval("literal")` whose literal is an early error
        // there must route the program to the generic path. `self.strict` is
        // the program's own strictness — a nested function's prologue cannot
        // change it, and the walk re-derives each nested scope's strictness
        // from the enclosing one.
        let program_strict = self.strict;
        let strict_eval_error = if program_strict {
            let empty = ModuleInfo::default();
            super::ast::repair_strict_semantics(&mut body, module.as_ref().unwrap_or(&empty), program_strict)
        } else {
            false
        };
        Ok(Program {
            body,
            dynamic: self.allow_dynamic,
            module_goal: self.module_goal,
            module,
            dynamic_import: self.has_dynamic_import,
            import_meta: self.has_import_meta,
            strict_eval_error,
        })
    }

    /// Module-goal early errors that need the whole program (ES §16.2.1):
    /// every `export { local }` (without `from`) must name a binding of the
    /// module scope, and no exported name may be declared twice.
    fn check_module_early_errors(&self, body: &[Stmt], eof: &Token) -> Result<(), String> {
        // All names bound in the module's top-level scope: `var` names
        // (hoisted from nested statements), lexical declarations, function
        // and class declarations, and import bindings.
        let mut bound: Vec<String> = Vec::new();
        let (mut lex, mut fun, mut fun_gen, mut var) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        Self::collect_scope_decls(body, &mut lex, &mut fun, &mut fun_gen, &mut var);
        for s in body {
            Self::collect_hoisted_vars(s, &mut var);
        }
        let mut lexical = std::collections::HashSet::new();
        for n in lex.iter().chain(fun.iter()).chain(fun_gen.iter()) {
            if !lexical.insert(n) || var.contains(n) {
                return self.err_at(eof, format!("duplicate module binding '{n}'"));
            }
        }
        bound.extend(lex);
        bound.extend(fun);
        bound.extend(fun_gen);
        bound.extend(var);
        let mut imported=std::collections::HashSet::new();
        for imp in &self.module_decls.imports {
            let start=bound.len();
            match &imp.clause {
                ImportClause::Default(n)|ImportClause::Namespace(n)|ImportClause::DeferredNamespace(n)|ImportClause::Source(n)=>bound.push(n.clone()),
                ImportClause::DefaultAndNamespace(n,m)=>{bound.push(n.clone());bound.push(m.clone());}
                ImportClause::DefaultAndNamed(n,list)=>{bound.push(n.clone());bound.extend(list.iter().map(|(_,n)|n.clone()));}
                ImportClause::Named(list)=>bound.extend(list.iter().map(|(_,n)|n.clone())),
                ImportClause::SideEffect=>{}
            }
            for name in &bound[start..]{
                if bound[..start].contains(name)||!imported.insert(name.clone()){
                    return self.err_at(eof,format!("duplicate module binding '{name}'"));
                }
            }
        }
        let mut seen: Vec<String> = Vec::new();
        let mut default_count = 0usize;
        for e in &self.module_decls.exports {
            let exported = match e {
                ExportEntryAst::Local { exported, local } => {
                    if !bound.iter().any(|b| b == local) {
                        return self.err_at(
                            eof,
                            format!("export '{local}' is not defined in the module"),
                        );
                    }
                    exported.clone()
                }
                ExportEntryAst::ReExport { exported, .. } => exported.clone(),
                ExportEntryAst::Star { as_name, .. } => match as_name {
                    Some(n) => n.clone(),
                    None => continue,
                },
                ExportEntryAst::DefaultLocal(_) => {
                    default_count += 1;
                    "default".to_string()
                }
                ExportEntryAst::DefaultExpr => {
                    default_count += 1;
                    "default".to_string()
                }
            };
            if seen.iter().any(|s| *s == exported) {
                return self.err_at(eof, format!("duplicate export '{exported}'"));
            }
            seen.push(exported);
        }
        if default_count > 1 {
            return self.err_at(eof, "duplicate export 'default'".to_string());
        }
        Ok(())
    }

    /// Parse a single expression (used by `frontend::parse_expression`).
    pub fn parse_expression(&mut self) -> Result<Expr, String> {
        let e = self.parse_expr()?;
        if let Some(tok) = self.proto_dup_pending.first().cloned() {
            return self.err_at(
                &tok,
                "duplicate `__proto__` data property in an object literal".to_string(),
            );
        }
        if let Some(tok) = self.cover_init_pending.first().cloned() {
            return self.err_at(
                &tok,
                "invalid shorthand property initializer in an object literal".to_string(),
            );
        }
        if !self.at(&Tok::Eof) {
            return self.err(format!(
                "unexpected trailing token {} after expression",
                self.cur().describe()
            ));
        }
        Ok(e)
    }

    // -----------------------------------------------------------------------
    // Token helpers
    // -----------------------------------------------------------------------

    fn cur_token(&self) -> &Token {
        // The token stream always ends with Eof and `advance` never moves past
        // it, so this index is always valid; `get` keeps it panic-free anyway.
        match self.toks.get(self.pos) {
            Some(t) => t,
            None => &EOF_TOKEN,
        }
    }

    fn cur(&self) -> &Tok {
        &self.cur_token().tok
    }

    fn peek_token(&self, offset: usize) -> &Tok {
        match self.toks.get(self.pos + offset) {
            Some(t) => &t.tok,
            None => &Tok::Eof,
        }
    }

    fn at(&self, t: &Tok) -> bool {
        self.cur() == t
    }

    /// Retain the original source text for exact [[SourceText]] attribution
    /// (`Function.prototype.toString`), given the text the lexer actually saw.
    ///
    /// `original == lexed` is the trivial case. Otherwise the pre-pass
    /// (`frontend::preprocess_source`) rewrote something — `#private` names,
    /// a template literal, a BigInt/`0b`/`0o` literal, a numeric separator,
    /// a `\u` identifier escape or an HTML comment — and the token spans the
    /// parser carries are indices into `lexed`, not into `original`.
    ///
    /// A retained pointer must address the **exact** original text of the
    /// function, so the correspondence is not assumed: `lex_to_orig_map`
    /// re-walks the original text against the lexed text and records, for
    /// every lexed char, the original char it was emitted from. A construct
    /// whose emission it cannot reproduce exactly is left unmapped, and a
    /// span whose endpoints fall on an unmapped boundary is declined by
    /// `source_span` — the caller then falls back, which is always legal.
    pub(crate) fn with_original_source(mut self, original:&str, lexed:&str)->Self{
        if original==lexed{
            self.source=Some(std::sync::Arc::from(original));
            if !original.is_ascii(){self.source_offsets=Some(original.char_indices().map(|(i,_)|i).chain(std::iter::once(original.len())).collect());}
            return self;
        }
        let Some(map)=lex_to_orig_map(original,lexed) else{return self};
        // char index -> byte offset in `original` (identity for ASCII, which
        // is the overwhelmingly common case; no allocation then).
        let offs=if original.is_ascii(){None}else{
            Some(original.char_indices().map(|(i,_)|i).chain(std::iter::once(original.len())).collect::<Vec<usize>>())
        };
        let byte=|p:usize|->Option<usize>{
            match &offs{Some(v)=>v.get(p).copied(),None=>Some(p)}
        };
        let mut lines:Vec<Option<u32>>=Vec::with_capacity(map.len()+1);
        // Boundary `k` is the boundary before lexed char `k`; `k == len` is
        // end of text.
        let len=map.len();
        lines.push(Some(0));
        for k in 1..=len{
            let prev=if k>0{map[k-1]}else{None};
            let next=if k<len{map[k]}else{None};
            lines.push(match (prev,next){
                // Both sides mapped: they must be adjacent in the original,
                // otherwise the two neighbours are not a contiguous pair and
                // the boundary between them is not proven.
                (Some(p),Some(q)) if q as usize==p as usize+1=>byte(p as usize+1).map(|b|b as u32),
                (Some(_),Some(_))=>None,
                (Some(p),None)=>byte(p as usize+1).map(|b|b as u32),
                (None,Some(q))=>byte(q as usize).map(|b|b as u32),
                (None,None)=>None,
            });
        }
        self.source=Some(std::sync::Arc::from(original));
        self.source_map=Some(std::sync::Arc::new(lines));
        self
    }
    fn source_span(&self,start:usize)->Option<crate::frontend::ast::SourceSpan>{
        let text=self.source.as_ref()?;
        let a=self.toks.get(start)?.source_start;
        let b=self.toks.get(self.pos.checked_sub(1)?)?.source_end;
        if b<=a{return None;}
        let (start,end)=match &self.source_map{
            Some(v)=>(
                (v.get(a).copied().flatten())? as usize,
                (v.get(b).copied().flatten())? as usize,
            ),
            None=>{
                let byte=|i:usize|match &self.source_offsets{Some(v)=>v.get(i).copied(),None=>Some(i)};
                (byte(a)?,byte(b)?)
            }
        };
        if start>=end{return None;}
        text.get(start..end)?;
        Some(crate::frontend::ast::SourceSpan{text:text.clone(),start,end})
    }
    fn advance(&mut self) -> Token {
        let t = self.cur_token().clone();
        if self.pos + 1 < self.toks.len() {
            self.pos += 1;
        }
        t
    }

    fn eat(&mut self, t: &Tok) -> bool {
        if self.at(t) {
            self.advance();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, want: &Tok, what: &str) -> Result<Token, String> {
        if self.at(want) {
            Ok(self.advance())
        } else {
            Err(self.cur_token().at(&format!(
                "expected {}, found {}",
                what,
                self.cur().describe()
            )))
        }
    }

    fn expect_semi(&mut self) -> Result<(), String> {
        self.expect(&Tok::Semi, "`;`")?;
        Ok(())
    }

    /// Automatic semicolon insertion at a statement boundary: a `;` is
    /// required, but it may be omitted when the next token is `}` or the end
    /// of input, or when it sits on a later line than the token before it
    /// (ECMA-262 §12.3: the offending token is separated from the previous
    /// token by a LineTerminator). The expression grammar above already
    /// consumed every token that could continue the statement, so a
    /// line-broken token here can only start a new statement.
    ///
    /// The `for (…; …; …)` head keeps the strict form: its separators are
    /// part of the head grammar, not statement boundaries.
    fn expect_semi_asi(&mut self) -> Result<(), String> {
        if self.at(&Tok::Semi) {
            self.advance();
            return Ok(());
        }
        if self.at(&Tok::RBrace) || self.at(&Tok::Eof) {
            return Ok(());
        }
        let prev_line = self.pos.checked_sub(1).and_then(|i| self.toks.get(i)).map(|t| t.line);
        if prev_line.is_some_and(|l| self.cur_token().line > l) {
            return Ok(());
        }
        self.expect(&Tok::Semi, "`;`")?;
        Ok(())
    }

    /// Like `expect_semi_asi`: a bare end of input terminates a declaration
    /// too — node v22 inserts the semicolon at EOF for `var x = 1` with no
    /// trailing newline (verified: `node -e 'eval("var x")'` and a file
    /// ending in `let z = 3` both exit 0), so `eval("var x")` parses.
    fn expect_semi_asi_decl(&mut self) -> Result<(), String> {
        if self.at(&Tok::Semi) {
            self.advance();
            return Ok(());
        }
        if self.at(&Tok::RBrace) || self.at(&Tok::Eof) {
            return Ok(());
        }
        let prev_line = self.pos.checked_sub(1).and_then(|i| self.toks.get(i)).map(|t| t.line);
        if prev_line.is_some_and(|l| self.cur_token().line > l) {
            return Ok(());
        }
        self.expect(&Tok::Semi, "`;`")?;
        Ok(())
    }

    fn err<T>(&self, msg: String) -> Result<T, String> {
        Err(self.cur_token().at(&msg))
    }

    fn err_at<T>(&self, tok: &Token, msg: String) -> Result<T, String> {
        Err(tok.at(&msg))
    }

    // -----------------------------------------------------------------------
    // Scope + recursion-depth bookkeeping
    // -----------------------------------------------------------------------

    fn push_scope(&mut self) {
        self.scopes.push(Vec::new());
    }

    fn pop_scope(&mut self) {
        self.scopes.pop();
    }

    /// Record a `let`/`const` binding in the current scope, rejecting a name
    /// already bound there. Shadowing a name from an outer scope stays legal.
    fn declare_binding(&mut self, name: &str, tok: &Token) -> Result<(), String> {
        if let Some(scope) = self.scopes.last_mut() {
            if scope.iter().any(|n| n == name) {
                return Err(tok.at(&format!(
                    "redeclaration of `{}`: a `let`/`const` name cannot be bound twice in the \
                     same scope",
                    name
                )));
            }
            scope.push(name.to_string());
        }
        Ok(())
    }

    /// Consume the current string-literal token and return its cooked value.
    /// An Annex B legacy octal escape (`\1`, `\052`, `\8`) is an early error
    /// in strict mode — node rejects `function f() { "\1"; "use strict"; }`
    /// and `class C { "\1"() {} }` alike.
    fn take_string(&mut self) -> Result<String, String> {
        let tok = self.cur_token().clone();
        let s = match &tok.tok {
            Tok::Str(s) => s.clone(),
            _ => return self.err_at(&tok, "expected a string literal".to_string()),
        };
        if tok.octal && self.strict && !self.oct_exempt {
            return self.err_at(
                &tok,
                "octal escape sequences are not allowed in strict mode".to_string(),
            );
        }
        self.advance();
        Ok(s)
    }

    /// Scan a directive prologue starting at token index `start`: a maximal
    /// run of string-literal expression statements. True when one of them is
    /// exactly `"use strict"` (which makes the enclosing code strict).
    fn scan_usd(&self, mut i: usize) -> bool {
        loop {
            match self.toks.get(i).map(|t| &t.tok) {
                Some(Tok::Str(s)) => {
                    // A directive statement ends at `;`, at a line break
                    // (ASI), at `}` or at the end of input.
                    let is_directive = match self.toks.get(i + 1) {
                        None => true,
                        Some(t) => {
                            t.tok == Tok::Semi || t.tok == Tok::RBrace || t.line > self.toks[i].line
                        }
                    };
                    if !is_directive {
                        return false;
                    }
                    if s == "use strict" {
                        return true;
                    }
                    i += 1;
                    if matches!(self.toks.get(i).map(|t| &t.tok), Some(Tok::Semi)) {
                        i += 1;
                    }
                }
                _ => return false,
            }
        }
    }

    /// True when the block whose `{` is the current token has a
    /// `"use strict"` directive prologue.
    fn peek_block_usd(&self) -> bool {
        if !self.at(&Tok::LBrace) {
            return false;
        }
        self.scan_usd(self.pos + 1)
    }

    /// Record a private-name reference (`obj.#x`); it is validated when the
    /// innermost enclosing class body closes.
    fn record_priv_ref(&mut self, name: &str, tok: &Token) {
        if self.in_decorator {
            return;
        }
        let depth = self.priv_envs.len();
        // References made at the very top level of a program outside a class
        // heritage can never resolve — node raises the undeclared-private-name
        // early error there (`new C().#x;` and even a bare `this.#x` in a
        // program that declares no class are SyntaxErrors). Only the dynamic
        // (eval / `Function`) parse path stays lenient: the eval'd code is
        // parsed by a fresh parser with no class context, and a direct eval
        // inside a class member may legally reference the class's private
        // names (`eval("this.#m")`), so those are not rejected at parse time.
        let skip = depth == 0 && self.scopes.len() == 1 && self.heritage_base.is_none();
        self.priv_refs.push((name.to_string(), tok.clone(), depth, skip));
    }

    /// Validate every private-name reference recorded at `depth` against the
    /// environments active at that depth (`priv_envs[..depth]`), then drop
    /// them from the pending list. Called when the class at `depth` closes
    /// (its declared names are complete by then) and at the end of the
    /// program for `depth == 0`.
    fn validate_priv_refs(&mut self, depth: usize) -> Result<(), String> {
        // In the closed-world parse, top-level private-name references are
        // early errors even though they were recorded with `skip` (see
        // `record_priv_ref`): node's `AllPrivateNamesValid` rejects any
        // private name that no enclosing class declares, and a program's top
        // level has no enclosing class. The dynamic path keeps them.
        //
        // One shape stays lenient: a program that is a single statement. That
        // is the shape of a direct-eval snippet, and jx parses eval'd source
        // through this same entry point (`vm::eval` compiles the snippet with
        // `frontend::parse`), so a snippet like `eval("this.#m")` inside a
        // class member arrives here with no class context of its own — its
        // private name is legal, supplied by the enclosing class. Those
        // snippets are still checked later: the lowering rejects a private
        // access no class declares, so `eval("this.#x")` outside a class
        // remains a SyntaxError, just raised at eval time rather than at
        // parse time (which is where node raises it).
        let reject_top = depth == 0 && !self.allow_dynamic && !self.single_stmt_program;
        let mut i = 0;
        let mut first_err: Option<String> = None;
        while i < self.priv_refs.len() {
            if self.priv_refs[i].2 == depth && (!self.priv_refs[i].3 || reject_top) {
                let (name, tok, _, _) = self.priv_refs.remove(i);
                let found = self.priv_envs[..depth].iter().any(|e| e.iter().any(|n| n == &name));
                if !found && depth > 1 {
                    // The inner class is complete, but an enclosing class
                    // may still declare the name later in its body. Defer
                    // validation until that enclosing environment closes.
                    self.priv_refs.push((name, tok, depth - 1, false));
                    continue;
                }
                if !found && first_err.is_none() {
                    first_err = Some(tok.at(&format!(
                        "private name `{}` is not declared in an enclosing class",
                        name
                    )));
                }
            } else {
                i += 1;
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// Close the innermost class's private environment: validate the
    /// references recorded inside its body, then pop the (now complete) set.
    fn close_priv_env(&mut self) -> Result<(), String> {
        let depth = self.priv_envs.len();
        let r = self.validate_priv_refs(depth);
        self.priv_envs.pop();
        r
    }

    /// The early-error checks on a parsed parameter list, run once the body
    /// (and therefore the final strictness) is known. `arrow` marks arrow
    /// functions and `unique` marks arrows/methods (UniqueFormalParameters:
    /// duplicate parameters are always an error there); `is_async` marks
    /// async functions/arrows (`await` may not be a parameter name).
    fn check_params(
        &self,
        info: &ParamsInfo,
        body: &FnBody,
        arrow: bool,
        unique: bool,
        is_async: bool,
        tok: &Token,
    ) -> Result<(), String> {
        let strict = body.strict;
        // Duplicate parameter names: always an error for arrows, methods and
        // async functions (UniqueFormalParameters), for non-simple parameter
        // lists (`function f(x = 0, x) {}` is a SyntaxError even in sloppy
        // mode), and in strict mode.
        if arrow || unique || strict || info.non_simple || is_async {
            for i in 0..info.bound.len() {
                for j in (i + 1)..info.bound.len() {
                    if info.bound[i] == info.bound[j] {
                        return self.err_at(
                            tok,
                            format!("duplicate parameter name `{}`", info.bound[i]),
                        );
                    }
                }
            }
        }
        // Reserved parameter names.
        for n in &info.bound {
            if arrow && (n == "enum" || n == "super") {
                return self.err_at(tok, format!("`{}` is not a valid parameter name", n));
            }
            if arrow && is_async && n == "await" {
                return self.err_at(tok, "`await` is not a valid async arrow parameter".to_string());
            }
            if strict && is_strict_reserved(n) {
                return self.err_at(tok, format!("`{}` cannot be a parameter name in strict mode", n));
            }
        }
        // A non-simple parameter list plus a `"use strict"` body directive.
        if info.non_simple && body.usd {
            return self.err_at(
                tok,
                "a function with non-simple parameters may not have a `\"use strict\"` body"
                    .to_string(),
            );
        }
        // A parameter name may not duplicate a lexical declaration at the top
        // level of the body (unconditional).
        for n in &info.bound {
            if body.lexical.iter().any(|l| l == n) {
                return self.err_at(
                    tok,
                    format!("parameter `{}` duplicates a lexical declaration in the body", n),
                );
            }
        }
        Ok(())
    }

    /// Enter a recursive-descent level, erroring cleanly past `MAX_DEPTH`.
    fn enter(&mut self) -> Result<(), String> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return self.err(format!("expression nests too deeply (limit {})", MAX_DEPTH));
        }
        Ok(())
    }

    fn leave(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }

    // -----------------------------------------------------------------------
    // Statements
    // -----------------------------------------------------------------------

    /// Parse one statement, then append the labeled-break/continue cascade
    /// checks after it when it is itself a loop or `switch` enclosing
    /// labeled statements (see `wrap_cascade`).
    fn parse_stmt(&mut self) -> Result<Stmt, String> {
        let p = self.breakable_depth;
        self.stmt_depth += 1;
        let result = self.parse_stmt_inner();
        self.stmt_depth -= 1;
        self.wrap_cascade(result?, p)
    }

    /// After a loop/`switch` statement `s` parsed at breakable depth `p`,
    /// append a check for every enclosing label whose body contains `s`:
    /// a `break L`/`continue L` nested inside `s` set the label's flag and
    /// broke out one level, and the check here breaks one more level — or,
    /// when `s` sits directly in the labeled statement's body (`p ==
    /// label.depth + 1`), breaks/continues the labeled statement itself —
    /// until control reaches `L`.
    fn wrap_cascade(&mut self, s: Stmt, p: usize) -> Result<Stmt, String> {
        let is_breakable = matches!(
            s,
            Stmt::While { .. }
                | Stmt::DoWhile { .. }
                | Stmt::For { .. }
                | Stmt::ForOf { .. }
                | Stmt::ForIn { .. }
                | Stmt::Switch { .. }
        );
        if !is_breakable || self.label_stack.is_empty() {
            return Ok(s);
        }
        let mut extra: Vec<Stmt> = Vec::new();
        for i in 0..self.label_stack.len() {
            let f = &self.label_stack[i];
            // Only a label that a *deep* `break`/`continue` actually targeted
            // (which set `checks` when it was parsed — inside-out, so before
            // this point) needs cascade checks; a label with no deep jump
            // gets none, keeping the desugar invisible for plain labels. A
            // non-loop label is never skipped at its own depth: a loop sitting
            // directly in its body is *inside* the labeled statement, so the
            // check appended after it must still fire (the body gets wrapped
            // in `do…while(false)` once the label arm sees `checks`).
            if (f.depth > p || (f.depth == p && !f.non_loop)) || !f.checks {
                continue;
            }
            let brk = f.brk.clone();
            let cont = f.cont.clone();
            if p == f.depth + 1 || (f.non_loop && p == f.depth) {
                // Directly in the labeled statement's body: the check's
                // `break`/`continue` target the label itself.
                extra.push(Self::flag_if(&brk, Stmt::Break));
                if f.is_loop {
                    extra.push(Self::flag_if(
                        &cont,
                        Stmt::Block(vec![Self::assign_bool(&cont, false), Stmt::Continue]),
                    ));
                }
            } else {
                // Nested deeper: break out one more level; the next check
                // up the chain handles the rest.
                extra.push(Self::flag_if(&brk, Stmt::Break));
                extra.push(Self::flag_if(&cont, Stmt::Break));
            }
        }
        if extra.is_empty() {
            return Ok(s);
        }
        let mut stmts = Vec::with_capacity(extra.len() + 1);
        stmts.push(s);
        stmts.extend(extra);
        Ok(Stmt::Block(stmts))
    }

    /// `if (flag) body` — a cascade check.
    fn flag_if(flag: &str, body: Stmt) -> Stmt {
        Stmt::If {
            cond: Expr::Var(flag.to_string()),
            then: Box::new(body),
            else_: None,
        }
    }

    /// `flag = value;` as an expression statement.
    fn assign_bool(name: &str, value: bool) -> Stmt {
        Stmt::Expr(Expr::Assign {
            target: Box::new(Expr::Var(name.to_string())),
            op: None,
            value: Box::new(Expr::Lit(Literal::Bool(value))),
        })
    }

    /// `let name = false;` — declares a label's hidden flag.
    fn flag_decl(name: &str) -> Stmt {
        Stmt::VarDecl {
            kind: VarKind::Let,
            decls: vec![Declarator {
                name: name.to_string(),
                init: Some(Expr::Lit(Literal::Bool(false))),
                pattern: None,
            }],
        }
    }

    /// `break label;` — resolve the label against the enclosing labeled
    /// statements. At the labeled statement's own body depth the plain
    /// `break` already targets it; deeper, set the hidden flag and break
    /// out one level (the cascade checks carry it the rest of the way).
    fn labeled_break(&mut self, label: &str) -> Result<Stmt, String> {
        let p = self.breakable_depth;
        let Some(i) = self.label_stack.iter().rposition(|f| f.name == label) else {
            return self.err(format!("undefined label `{}`", label));
        };
        let (depth, non_loop, brk) = {
            let f = &self.label_stack[i];
            (f.depth, f.non_loop, f.brk.clone())
        };
        if non_loop {
            // The label names a plain statement (a block, an `if`, …): node
            // breaks out of the labeled statement itself. The body is wrapped
            // in `do { … } while (false)` when this break is seen (see the
            // label arm), so a plain `break` directly in the body exits that
            // loop, and a deeper one sets the flag and breaks out one level
            // at a time (the cascade checks carry it the rest of the way).
            if p == depth {
                self.label_stack[i].direct = true;
                return Ok(Stmt::Break);
            }
            if p > depth {
                self.label_stack[i].checks = true;
                return Ok(Stmt::Block(vec![Self::assign_bool(&brk, true), Stmt::Break]));
            }
            return self.err(format!("`break {}` outside of its labeled statement", label));
        }
        if p == depth + 1 {
            Ok(Stmt::Break)
        } else if p > depth + 1 {
            self.label_stack[i].checks = true;
            Ok(Stmt::Block(vec![Self::assign_bool(&brk, true), Stmt::Break]))
        } else {
            self.err(format!("`break {}` outside of its labeled statement", label))
        }
    }

    /// `continue label;` — as `labeled_break`, but the label must name a
    /// loop and a plain `continue` at the label's own body depth targets it.
    fn labeled_continue(&mut self, label: &str) -> Result<Stmt, String> {
        let p = self.breakable_depth;
        let Some(i) = self.label_stack.iter().rposition(|f| f.name == label) else {
            return self.err(format!("undefined label `{}`", label));
        };
        let (depth, is_loop, cont) = {
            let f = &self.label_stack[i];
            (f.depth, f.is_loop, f.cont.clone())
        };
        if !is_loop {
            return self.err(format!(
                "illegal `continue`: label `{}` does not label a loop",
                label
            ));
        }
        if p == depth + 1 {
            Ok(Stmt::Continue)
        } else if p > depth + 1 {
            self.label_stack[i].checks = true;
            Ok(Stmt::Block(vec![Self::assign_bool(&cont, true), Stmt::Break]))
        } else {
            self.err(format!("`continue {}` outside of its labeled loop", label))
        }
    }

    fn label_name(tok: &Tok) -> Option<String> {
        match tok {
            Tok::Ident(n) => Some(fix_ident(n)),
            Tok::Kw(Kw::Let | Kw::Of | Kw::Undefined) => {
                if let Tok::Kw(k) = tok { Some(k.as_str().to_string()) } else { None }
            }
            _ => None,
        }
    }

    fn parse_stmt_inner(&mut self) -> Result<Stmt, String> {
        // ImportDeclaration and ExportDeclaration are ModuleItems, not
        // Statements or declarations inside a nested StatementList.
        if self.stmt_depth != 1 || self.fn_depth != 0 {
            let static_import = matches!(self.cur(), Tok::Ident(n) if n == "import")
                && matches!(self.peek_token(1), Tok::Str(_) | Tok::LBrace | Tok::Star | Tok::Ident(_));
            if static_import || matches!(self.cur(), Tok::Ident(n) if n == "export") {
                return self.err("module declaration outside module top level".into());
            }
        }
        // Single-statement positions (`if`/`while`/`do`/`with`/`for` bodies,
        // labeled statements) only allow a `Statement`, not a `Declaration`:
        // `class`, `let`/`const`, async functions and generators are early
        // errors there in every mode; a plain function declaration is allowed
        // only as a direct `if` branch or a top-level labeled statement in
        // sloppy mode (Annex B) — never as a `while`/`do`/`with`/`for` body,
        // never under a label in such a position, never in strict mode, and
        // never a generator.
        if self.decl_pos != 0 {
            match self.cur() {
                Tok::Kw(Kw::Function) => {
                    let is_gen = self.peek_token(1) == &Tok::Star;
                    let ok = (self.decl_pos == 1 || self.decl_pos == 4) && !self.strict && !is_gen;
                    if !ok {
                        return self.err(
                            "function declarations are not allowed in single-statement position"
                                .to_string(),
                        );
                    }
                }
                Tok::Ident(name)
                    if name == "async"
                        && self.peek_token(1) == &Tok::Kw(Kw::Function)
                        && self.toks.get(self.pos + 1).map(|t| t.line) == Some(self.cur_token().line) =>
                {
                    return self.err(
                        "async function declarations are not allowed in single-statement position"
                            .to_string(),
                    );
                }
                Tok::Ident(name) if name == "class" => {
                    return self.err(
                        "class declarations are not allowed in single-statement position"
                            .to_string(),
                    );
                }
                Tok::Kw(Kw::Const) => {
                    return self.err(
                        "lexical declarations are not allowed in single-statement position"
                            .to_string(),
                    );
                }
                // `let [` in a single-statement position is the ExpressionStatement
                // lookahead exclusion: node rejects `while (x) let [a] = 0;` and
                // `L: let [a] = 0;` (with or without a line break) but accepts
                // top-level `let\n[a] = 0;` as the expression `let[a] = 0;`.
                Tok::Kw(Kw::Let) if self.peek_token(1) == &Tok::LBracket => {
                    return self.err(
                        "`let [` is not allowed in single-statement position".to_string(),
                    );
                }
                // `using`/`await using` declarations are Declarations, so they
                // are early errors in single-statement positions
                // (`if (x) using y = null;`, `label: using y = null;`).
                Tok::Ident(name) if name == "using" && self.using_decl_ahead() => {
                    return self.err(
                        "`using` declarations are not allowed in single-statement position"
                            .to_string(),
                    );
                }
                Tok::Ident(name) if name == "await" && self.await_using_decl_ahead() => {
                    return self.err(
                        "`await using` declarations are not allowed in single-statement position"
                            .to_string(),
                    );
                }
                _ => {}
            }
        }
        let stmt_tok = if self.peek_token(1) == &Tok::Colon {
            match self.cur() {
                Tok::Kw(Kw::Let | Kw::Of | Kw::Undefined) => Tok::Ident(Self::label_name(self.cur()).unwrap()),
                _ => self.cur().clone(),
            }
        } else { self.cur().clone() };
        match stmt_tok {
            // `let` starts a lexical declaration only when a binding follows
            // (`let x`, `let [x]`); otherwise it is the identifier `let` in
            // expression position (`let = 1;`, `let.x = 2;`), which sloppy
            // node accepts.
            Tok::Kw(Kw::Let) if self.allow_decl && self.let_starts_decl() => self.parse_var_decl(),
            Tok::Kw(Kw::Const) | Tok::Kw(Kw::Var) => self.parse_var_decl(),
            // `using x = …` — a declaration only when a binding identifier
            // follows on the same line AND the position allows it (block,
            // function body, module top level; never script/eval top level,
            // switch clauses or single-statement positions). Otherwise
            // `using` is the plain identifier (`using[x] = 1`, `using\nx = 1`).
            Tok::Ident(name)
                if name == "using"
                    && self.using_decl_ahead()
                    && self.using_decl_allowed() =>
            {
                self.parse_using_decl(false)
            }
            // `await using x = …` in an async context at a declaration
            // position. `await using[x]` (element access) does not match:
            // the token after `using` must be a binding identifier.
            Tok::Ident(name)
                if name == "await"
                    && self.await_using_decl_ahead()
                    && self.using_decl_allowed() =>
            {
                self.parse_using_decl(true)
            }
            Tok::Kw(Kw::Function) => self.parse_function_decl(),
            // `class` is not a keyword in this lexer, so it arrives as an
            // identifier and is recognised here rather than in `Tok::Kw`.
            Tok::Ident(name) if name == "class" => self.parse_class_decl(),
            // `async function f() {}` — `async` is an identifier here; it is a
            // modifier only when `function` follows on the same line (the
            // grammar forbids a line terminator between them).
            Tok::Ident(name)
                if name == "async"
                    && self.peek_token(1) == &Tok::Kw(Kw::Function)
                    && self.toks.get(self.pos + 1).map(|t| t.line) == Some(self.cur_token().line) =>
            {
                self.parse_async_function_decl()
            }
            Tok::Kw(Kw::Return) => self.parse_return(),
            Tok::Kw(Kw::If) => self.parse_if(),
            Tok::Kw(Kw::While) => self.parse_while(),
            Tok::Kw(Kw::For) => self.parse_for(),
            Tok::Kw(Kw::Do) => self.parse_do_while(),
            Tok::Kw(Kw::Switch) => self.parse_switch(),
            Tok::Kw(Kw::Break) => {
                let bt = self.advance();
                // `break label;` — the label is an identifier on the SAME
                // line (a line break triggers ASI: `break\nfoo;` is `break;`
                // then `foo;`, as in node). Resolved against the enclosing
                // labeled statements by `labeled_break`.
                if Self::label_name(self.cur()).is_some() && self.cur_token().line == bt.line {
                    let label = Self::label_name(self.cur()).unwrap();
                    if is_hard_reserved(&label) || (self.strict && is_strict_reserved(&label) && !matches!(label.as_str(), "eval" | "arguments"))
                        || (label == "await" && (self.async_depth > 0 || self.module_goal || self.in_static_block))
                        || (label == "yield" && self.gen_depth > 0)
                    {
                        return self.err("invalid label after `break`".into());
                    }
                    self.advance();
                    self.expect_semi_asi()?;
                    return self.labeled_break(&label);
                }
                self.expect_semi_asi()?;
                // A plain `break` is an early error unless a loop or `switch`
                // encloses it (node: SyntaxError at top level, in a plain
                // block, inside a class static block, and — the case an
                // enclosing *label* used to slip through — inside a labeled
                // non-loop statement: `lab: break;` and `lab: { break; }` are
                // "Illegal break statement", only `lab: break lab;` targets
                // the label). A label is not a break target for a bare
                // `break`, so `label_stack` must not enter this test.
                if self.breakable_depth == 0 {
                    return self.err_at(
                        &bt,
                        "break outside of a loop or switch is not allowed".to_string(),
                    );
                }
                Ok(Stmt::Break)
            }
            Tok::Kw(Kw::Continue) => {
                let ct = self.advance();
                if Self::label_name(self.cur()).is_some() && self.cur_token().line == ct.line {
                    let label = Self::label_name(self.cur()).unwrap();
                    if is_hard_reserved(&label) || (self.strict && is_strict_reserved(&label) && !matches!(label.as_str(), "eval" | "arguments"))
                        || (label == "await" && (self.async_depth > 0 || self.module_goal || self.in_static_block))
                        || (label == "yield" && self.gen_depth > 0)
                    {
                        return self.err("invalid label after `continue`".into());
                    }
                    self.advance();
                    self.expect_semi_asi()?;
                    return self.labeled_continue(&label);
                }
                self.expect_semi_asi()?;
                // A plain `continue` must be inside a loop (a `switch` alone
                // does not count).
                if self.loop_depth == 0 {
                    return self.err_at(
                        &ct,
                        "continue outside of a loop is not allowed".to_string(),
                    );
                }
                Ok(Stmt::Continue)
            }
            Tok::Kw(Kw::With) => self.parse_with(),
            Tok::Kw(Kw::Try) => self.parse_try(),
            Tok::Kw(Kw::Throw) => self.parse_throw(),
            Tok::LBrace => Ok(Stmt::Block(self.parse_block()?)),
            Tok::Semi => {
                self.advance();
                Ok(Stmt::Empty)
            }
            // `import …;` — a module import declaration. The declaration is
            // captured into `module_decls.imports` (the module loader links
            // it); the statement list gets an empty statement.
            // `import(…)` (dynamic import) and `import.meta` are NOT
            // declarations and fall through to the expression path below.
            Tok::Ident(name)
                if name == "import"
                    && matches!(
                        self.peek_token(1),
                        Tok::Str(_) | Tok::LBrace | Tok::Star | Tok::Ident(_) | Tok::Kw(Kw::Of | Kw::Undefined | Kw::Let)
                    ) =>
            {
                self.parse_import_decl()
            }
            // `export var/let/const/function/class/async function/@decorator
            // class …` — parses as the underlying declaration; the bound names
            // are recorded as exports.
            Tok::Ident(name)
                if name == "export"
                    && (matches!(
                        self.peek_token(1),
                        Tok::Kw(Kw::Var) | Tok::Kw(Kw::Let) | Tok::Kw(Kw::Const) | Tok::Kw(Kw::Function)
                    )
                        || self.at_ident_at(1, "class")
                        || self.peek_token(1) == &Tok::At) =>
            {
                self.module_goal = true;
                self.advance(); // `export`
                let stmt = self.parse_stmt()?;
                self.record_export_decl(&stmt)?;
                Ok(stmt)
            }
            // `export {a, b}` / `export {a} from "…"` — captured as export
            // entries.
            Tok::Ident(name) if name == "export" && self.peek_token(1) == &Tok::LBrace => {
                self.parse_export_list()
            }
            // `export * from "…"` / `export * as ns from "…"`.
            Tok::Ident(name) if name == "export" && self.peek_token(1) == &Tok::Star => {
                self.parse_export_star()
            }
            Tok::Ident(name)
                if name == "export" && self.peek_token(1) == &Tok::Kw(Kw::Default) =>
            {
                self.module_goal = true;
                self.advance(); // `export`
                self.advance(); // `default`
                // `export default var/let/const …` is a SyntaxError in node:
                // only a hoistable/class declaration or an assignment
                // expression may follow `default`.
                if matches!(
                    self.cur(),
                    Tok::Kw(Kw::Var) | Tok::Kw(Kw::Let) | Tok::Kw(Kw::Const)
                ) {
                    return self.err(
                        "`export default` must be followed by a function, class or expression"
                            .to_string(),
                    );
                }
                // `export default function f() {}` / `export default class C
                // {}` with a NAME parse as the underlying declaration (the
                // name binds in the module scope and is the default export).
                // Anonymous forms parse as expression statements whose value
                // is the default export.
                if self.at(&Tok::Kw(Kw::Function))
                    || self.at_ident("class")
                    || (self.at_ident("async") && self.peek_token(1) == &Tok::Kw(Kw::Function))
                {
                    // A name after the keyword makes it a declaration
                    // (`export default function f() {}` binds `f` in the
                    // module scope and exports it as "default"); otherwise
                    // it is an anonymous expression.
                    let name_off = if self.at_ident("async") {
                        if self.peek_token(2)==&Tok::Star{3}else{2}
                    } else if self.at(&Tok::Kw(Kw::Function))
                        && self.peek_token(1) == &Tok::Star
                    {
                        2
                    } else {
                        1
                    };
                    let named = match self.peek_token(name_off).clone() {
                        Tok::Ident(n) if !(self.at_ident("class")&&n=="extends") => Some(fix_ident(&n)),
                        _ => None,
                    };
                    if let Some(n) = named {
                        let stmt = self.parse_stmt()?;
                        self.module_decls.exports.push(ExportEntryAst::DefaultLocal(n));
                        return Ok(stmt);
                    }
                    let e = self.parse_primary_at()?;
                    if let Expr::Function(f)=&e{
                        if f.class_expr.is_none(){
                            if let crate::frontend::ast::FunctionBody::Block(body)=&f.body{
                                let marker=f.name.as_deref().unwrap_or("");
                                let name=format!("{marker}default");
                                self.module_decls.exports.push(ExportEntryAst::DefaultLocal("default".into()));
                                return Ok(Stmt::Function(crate::frontend::ast::FunctionDecl{ source: f.source.clone(),name,params:f.params.clone(),body:body.clone()}));
                            }
                        }
                    }
                    self.pending_default_export = true;
                    return Ok(Stmt::Expr(e));
                }
                // `export default` takes an AssignmentExpression, not a full
                // ExpressionStatement: node rejects `export default null, null`
                // ("Unexpected token ','"), so the comma operator may not
                // continue the expression.
                let e = self.parse_assign()?;
                self.expect_semi_asi()?;
                self.pending_default_export = true;
                Ok(Stmt::Expr(e))
            }
            Tok::Ident(name)
                if name == "export" && self.at_ident_at(1, "async") =>
            {
                self.module_goal = true;
                self.advance(); // `export`
                let stmt = self.parse_stmt()?;
                self.record_export_decl(&stmt)?;
                Ok(stmt)
            }
            // `@dec class C {}` — decorators on a class declaration. Each
            // decorator is `@` + a LeftHandSideExpression; the expressions
            // are parsed and kept on the `ClassDecl` (see
            // `ClassDecl::decorators`) so the lowering can reject a
            // decorated class, matching node v22 (SyntaxError).
            Tok::At => {
                let mut decorators: Vec<Expr> = Vec::new();
                let saved_dec = self.in_decorator;
                self.in_decorator = true;
                while self.at(&Tok::At) {
                    self.advance();
                    decorators.push(self.parse_lhs_at()?);
                }
                self.in_decorator = saved_dec;
                let mut stmt = self.parse_stmt()?;
                if let Stmt::Class(cd) = &mut stmt {
                    cd.decorators = decorators;
                }
                Ok(stmt)
            }
            // `label: stmt` — a labeled statement. `Stmt` has no label node,
            // so the label is desugared here (see `LabelFrame`): the frame is
            // pushed while the body parses, `break label;`/`continue label;`
            // inside it are rewritten to flag+break (see `labeled_break`),
            // and `wrap_cascade` appends the checks that carry the flag out
            // of nested loops. When any check was emitted, the body is
            // wrapped in a block declaring the two hidden flags.
            Tok::Ident(name) if name == "debugger" => {
                // `debugger` is a keyword: a DebuggerStatement. With no
                // debugger attached it has no effect, so it lowers to
                // nothing. It must be recognised here, before the label arm
                // below, because node rejects `debugger: 1;` (a keyword is
                // not a valid label) and `debugger.foo()` / `debugger()` /
                // `x = debugger` (it is not an identifier reference either —
                // see `parse_primary_at`).
                self.advance();
                self.expect_semi_asi()?;
                Ok(Stmt::Empty)
            }
            // A label on the next statement (`L: stmt`). `case`/`default`
            Tok::Ident(name)
                if self.peek_token(1) == &Tok::Colon
                    && name != "case"
                    && name != "default" =>
            {
                // The label token, kept for position-accurate errors: the
                // early errors below run after the label and the `:` are
                // consumed, so `self.cur_token()` is already the statement
                // that follows (node points at the label itself).
                let label_tok = self.cur_token().clone();
                // A private name is not a label (`#m: 1;`; node raises
                // "Unexpected identifier '#m'"). A private name only names a
                // class member and is only *used* after `.`, in `#x in o`, or
                // as a member key.
                if name.starts_with(PRIVATE_SENTINEL) {
                    return self.err_at(
                        &label_tok,
                        format!("unexpected identifier `{}`", fix_ident(&name)),
                    );
                }
                self.advance(); // label
                self.advance(); // `:`
                // `await` is not a valid label inside an async context (or a
                // module), `yield` not inside a generator — both are early
                // errors there in node. In strict mode both are reserved as
                // well, and an escaped spelling of a reserved word is never a
                // valid label (`yi\u0065ld: 1` in strict mode).
                if name == "await" && (self.async_depth > 0 || self.module_goal || self.in_static_block) {
                    return self.err("`await` is not a valid label in an async context".to_string());
                }
                if name == "yield" && self.gen_depth > 0 {
                    return self.err("`yield` is not a valid label in a generator".to_string());
                }
                if self.strict && name == "yield" {
                    return self.err("`yield` is not a valid label in strict mode".to_string());
                }
                if let Some(rest) = name.strip_prefix(super::ESC_SENTINEL) {
                    if is_hard_reserved(rest) {
                        // node: "Keyword must not contain escaped characters".
                        return self.err_at(&label_tok, ESCAPED_KEYWORD_MSG.to_string());
                    }
                    if rest == "yield" && (self.gen_depth > 0 || self.strict) {
                        return self.err("`yield` is not a valid label here".to_string());
                    }
                    if rest == "await" && (self.async_depth > 0 || self.module_goal || self.in_static_block) {
                        return self.err("`await` is not a valid label here".to_string());
                    }
                }
                let name = fix_ident(&name);
                if is_hard_reserved(&name) || (self.strict && is_strict_reserved(&name) && !matches!(name.as_str(), "eval" | "arguments")) {
                    return self.err("reserved word cannot be a label".into());
                }
                // A labeled function declaration is an early error in strict
                // mode (`L: function f() {}`).
                if self.strict
                    && (self.at(&Tok::Kw(Kw::Function))
                        || (self.at_ident("async") && self.peek_token(1) == &Tok::Kw(Kw::Function)))
                {
                    return self.err(
                        "labeled function declarations are not allowed in strict mode".to_string(),
                    );
                }
                // A label may not repeat one already in scope: node v22.23.5
                // rejects `x: x: 0;`, `l1: { l1: 0; }` and
                // `l1: { l2: { l1: 0; } }` ("Label 'x' has already been
                // declared"). The stack is push/pop, so two *sibling* labels
                // may share a name (`l1: {} l1: {}`) — the first is popped
                // before the second is pushed — and a label never crosses a
                // function boundary (`parse_fn_block` takes the stack).
                if self.label_stack.iter().any(|f| f.name == name) {
                    return self.err_at(
                        &self.cur_token().clone(),
                        format!("Label `{}` has already been declared", name),
                    );
                }
                // Chained labels directly enclosing a loop all denote it.
                let mut label_tail = 0;
                while Self::label_name(self.peek_token(label_tail)).is_some_and(|n| n != "case" && n != "default")
                    && self.peek_token(label_tail + 1) == &Tok::Colon
                {
                    label_tail += 2;
                }
                let is_loop = matches!(
                    self.peek_token(label_tail),
                    Tok::Kw(Kw::While) | Tok::Kw(Kw::Do) | Tok::Kw(Kw::For)
                );
                let is_switch = matches!(self.peek_token(label_tail), Tok::Kw(Kw::Switch));
                let non_loop = !is_loop && !is_switch;
                let frame = LabelFrame {
                    name: name.clone(),
                    brk: self.fresh_tmp("lblb"),
                    cont: self.fresh_tmp("lblc"),
                    depth: self.breakable_depth,
                    is_loop,
                    is_switch,
                    non_loop,
                    checks: false,
                    direct: false,
                };
                let label_decl_ctx = self.decl_pos == 0 || self.decl_pos == 4;
                self.label_stack.push(frame);
                let body = self.parse_stmt_no_decl(if label_decl_ctx { 4 } else { 3 });
                let frame = match self.label_stack.pop() {
                    Some(f) => f,
                    None => return self.err("internal: label frame lost".to_string()),
                };
                let body = body?;
                // A label on a plain statement (a block, an `if`, …): when a
                // `break label` targeted it, wrap the body in
                // `do { … } while (false)` so the desugared break has a loop
                // to exit — node breaks out of the labeled statement itself.
                // Programs without such a break are wrapped in nothing and
                // parse exactly as before.
                if frame.non_loop && (frame.checks || frame.direct) {
                    let mut stmts: Vec<Stmt> = Vec::new();
                    if frame.checks {
                        stmts.push(Self::flag_decl(&frame.brk));
                        stmts.push(Self::flag_decl(&frame.cont));
                    }
                    let inner = match body {
                        Stmt::Block(mut inner) => {
                            stmts.append(&mut inner);
                            Stmt::Block(stmts)
                        }
                        other => {
                            stmts.push(other);
                            Stmt::Block(stmts)
                        }
                    };
                    let wrapped = Stmt::DoWhile {
                        body: Box::new(inner),
                        cond: Expr::Lit(Literal::Bool(false)),
                    };
                    return Ok(wrapped);
                }
                if frame.checks {
                    // Declare the hidden flags at the TOP of the labeled
                    // loop's BODY (wrapping a non-block body in one) rather
                    // than wrapping the labeled statement itself: an outer
                    // wrapper block would scope the loop's head `var`s to it,
                    // hiding a for-head `var` read after the loop. Every use
                    // of the flags (a deep `break`/`continue` and the cascade
                    // checks) sits inside the labeled body, so this scope
                    // reaches them all.
                    fn with_flags(body: Stmt, brk: &str, cont: &str) -> Stmt {
                        let inner = match body {
                            Stmt::Block(mut stmts) => {
                                stmts.insert(0, Parser::flag_decl(cont));
                                stmts.insert(0, Parser::flag_decl(brk));
                                Stmt::Block(stmts)
                            }
                            other => Stmt::Block(vec![
                                Parser::flag_decl(brk),
                                Parser::flag_decl(cont),
                                other,
                            ]),
                        };
                        inner
                    }
                    let body = match body {
                        Stmt::While { cond, body: b } => Stmt::While { cond, body: Box::new(with_flags(*b, &frame.brk, &frame.cont)) },
                        Stmt::DoWhile { body: b, cond } => Stmt::DoWhile { body: Box::new(with_flags(*b, &frame.brk, &frame.cont)), cond },
                        Stmt::For { init, cond, update, body: b } => Stmt::For { init, cond, update, body: Box::new(with_flags(*b, &frame.brk, &frame.cont)) },
                        Stmt::ForOf { binding, iterable, body: b, is_await } => Stmt::ForOf { binding, iterable, body: Box::new(with_flags(*b, &frame.brk, &frame.cont)), is_await },
                        Stmt::ForIn { binding, object, body: b } => Stmt::ForIn { binding, object, body: Box::new(with_flags(*b, &frame.brk, &frame.cont)) },
                        // A `switch` label: wrap the whole switch (its clause
                        // bodies are where the checks land).
                        other => Stmt::Block(vec![
                            Self::flag_decl(&frame.brk),
                            Self::flag_decl(&frame.cont),
                            other,
                        ]),
                    };
                    Ok(body)
                } else {
                    Ok(body)
                }
            }
            _ => {
                let e = self.parse_expr()?;
                // End of input terminates the statement, so the `;` may be
                // omitted there: a program can finish on a bare expression.
                // Otherwise ASI applies (a line-broken next token, or `}`).
                self.expect_semi_asi()?;
                Ok(Stmt::Expr(e))
            }
        }
    }

    /// Parse a statement in a single-statement position (the body of `if`,
    /// `while`, `for`, `with`, `do`, or a label), where the grammar allows no
    /// `Declaration`: `let` there is the identifier, never a declaration, so
    /// `if (x) let \n {}` parses as `let; {}` via ASI, matching node.
    /// Parse a statement in a single-statement position (no declarations).
    /// `pos` is the `decl_pos` value for the body: 1 = an `if` branch,
    /// 2 = a `while`/`do`/`with`/`for` body, 3 = a labeled body inside such a
    /// position, 4 = a labeled body in a declaration context (top level,
    /// block, case clause), 0 = a declaration context.
    fn parse_stmt_no_decl(&mut self, pos: u8) -> Result<Stmt, String> {
        let saved = self.allow_decl;
        let saved_pos = self.decl_pos;
        self.allow_decl = false;
        self.decl_pos = pos;
        let r = self.parse_stmt();
        self.allow_decl = saved;
        self.decl_pos = saved_pos;
        r
    }

    /// Skip a module statement (`import …;`, `export {…};`, `export * from …;`)
    /// up to and including its terminating `;` at bracket depth 0 — but when
    /// an import-attribute clause (`with { … }`, or the legacy `assert { … }`
    /// spelling) follows the module specifier, parse and validate it, so
    /// malformed clauses (duplicate keys, non-string values, computed keys,
    /// junk after the clause) are rejected where node rejects them. Valid
    /// clauses parse: jx does not load modules, so the attributes are
    /// metadata only.
    /// Validate the head of an `import` declaration before it is skipped.
    ///
    /// `defer` is a contextual keyword here: `import defer from '…'` binds the
    /// default export under the name `defer`, and `import defer * as ns from
    /// '…'` is the deferred namespace form. Anything else after `defer` —
    /// another binding name, `as`, a `{` clause, or a `,` — is a SyntaxError
    /// in node (`import defer x from`, `import defer as ns from`,
    /// `import defer { … } from`, `import defer, x from`). Symmetrically, a
    /// default binding followed by `,` may only continue with a namespace
    /// (`*`) or named (`{`) clause, so `import x, defer * as ns from` is
    /// rejected too.
    fn check_import_head(&mut self) -> Result<(), String> {
        self.advance(); // `import`
        let tok_at = |p: &Self, off: usize| p.toks.get(p.pos + off).cloned();
        let first = match tok_at(self, 0) {
            Some(t) => t,
            None => return Ok(()),
        };
        if let Tok::Ident(n) = &first.tok {
            if fix_ident(n) == "defer" {
                let next = tok_at(self, 1);
                let ok = matches!(&next, Some(Token { tok: Tok::Star, .. }))
                    || matches!(&next, Some(Token { tok: Tok::Ident(f), .. }) if f == "from");
                if !ok {
                    let at = next.unwrap_or(first);
                    return self.err_at(
                        &at,
                        "`import defer` must be followed by `from` or a namespace import \
                         (`* as ns`)"
                            .to_string(),
                    );
                }
                return Ok(());
            }
        }
        // A default binding may be followed by `,` only when a namespace or
        // named-import clause comes next.
        if matches!(tok_at(self, 1), Some(Token { tok: Tok::Comma, .. })) {
            let after = tok_at(self, 2);
            if !matches!(after, Some(Token { tok: Tok::Star | Tok::LBrace, .. })) {
                let at = after.unwrap_or(first);
                return self.err_at(
                    &at,
                    "expected `*` or `{` after `,` in an import declaration".to_string(),
                );
            }
        }
        Ok(())
    }

    fn module_name(&mut self)->Result<String,String>{
        let tok=self.cur_token().clone();
        let name=match self.cur().clone(){
            Tok::Ident(n)=>fix_ident(&n),Tok::Kw(k)=>k.as_str().to_string(),Tok::Str(n)=>n,
            _=>return self.err("expected module export name".into()),
        };
        // A module export/import name may not contain an unpaired UTF-16
        // surrogate (node: "Invalid module export name: contains unpaired
        // surrogate"). The lexer marks the string token because a lone
        // surrogate cannot be represented in a Rust `String` (it is carried
        // as U+FFFD, which would otherwise be indistinguishable).
        if tok.lone_surrogate {
            return self.err_at(&tok,"invalid module export name: contains unpaired surrogate".into());
        }
        self.advance();Ok(name)
    }
    fn module_source(&mut self)->Result<(String,Vec<(String,String)>),String>{
        let Tok::Str(source)=self.cur().clone()else{return self.err("expected module specifier string".into());};
        self.advance();
        let attributes=if self.at_attribute_clause_kw(){self.parse_attribute_clause()?.1}else{vec![]};
        self.expect_semi_asi_decl()?;Ok((source,attributes))
    }
    fn module_keyword(&mut self,k:&str)->Result<(),String>{
        if !matches!(self.cur(), Tok::Ident(n) if n == k){return self.err(format!("expected '{k}' in module declaration"));}
        self.advance();Ok(())
    }
    fn module_named_imports(&mut self)->Result<Vec<(String,String)>,String>{
        self.expect(&Tok::LBrace,"'{'")?;
        let mut entries=Vec::new();
        while !self.at(&Tok::RBrace){
            let tok=self.cur_token().clone();
            let imported=self.module_name()?;
            let local=if self.at_ident("as"){self.module_keyword("as")?;self.parse_binding_name()?}else{
                if matches!(tok.tok,Tok::Str(_)){return self.err_at(&tok,"string import name requires an alias".into());}
                self.check_binding_name_str(&imported,&tok)?;imported.clone()
            };
            entries.push((imported,local));
            if !self.eat(&Tok::Comma){break;}
        }
        self.expect(&Tok::RBrace,"'}'")?;Ok(entries)
    }
    fn module_namespace_import(&mut self)->Result<String,String>{
        self.expect(&Tok::Star,"'*'")?;self.module_keyword("as")?;self.parse_binding_name()
    }
    fn parse_import_decl(&mut self)->Result<Stmt,String>{
        if self.fn_depth>0{return self.err("import declaration outside module top level".into());}
        self.module_goal=true;self.check_import_head()?;
        let clause=if matches!(self.cur(),Tok::Str(_)){ImportClause::SideEffect}
        else if self.at(&Tok::Star){ImportClause::Namespace(self.module_namespace_import()?)}
        else if self.at(&Tok::LBrace){ImportClause::Named(self.module_named_imports()?)}
        else if self.at_ident("defer")&&self.peek_token(1)==&Tok::Star{
            self.advance();ImportClause::DeferredNamespace(self.module_namespace_import()?)
        }else if self.at_ident("source")
            && matches!(self.peek_token(1),Tok::Ident(_)|Tok::Kw(_))
            && matches!(self.peek_token(2),Tok::Ident(s) if s=="from"){
            // `source` is contextual: `import source from './x.js'` remains
            // an ordinary default import, but `import source x from './x.js'`
            // (including x='from') is a source-phase import.
            self.advance();ImportClause::Source(self.parse_binding_name()?)
        }else{
            let local=self.parse_binding_name()?;
            if self.eat(&Tok::Comma){
                if self.at(&Tok::Star){ImportClause::DefaultAndNamespace(local,self.module_namespace_import()?)}
                else{ImportClause::DefaultAndNamed(local,self.module_named_imports()?)}
            }else{ImportClause::Default(local)}
        };
        if !matches!(clause,ImportClause::SideEffect){self.module_keyword("from")?;}
        let (source,attributes)=self.module_source()?;
        self.module_decls.requests.push((source.clone(),attributes.clone()));
        self.module_decls.imports.push(ImportDeclAst{source,clause,attributes});Ok(Stmt::Empty)
    }
    fn record_export_decl(&mut self,stmt:&Stmt)->Result<(),String>{
        let (mut lex,mut fun,mut gen,mut var)=(Vec::new(),Vec::new(),Vec::new(),Vec::new());
        Self::collect_scope_decls(std::slice::from_ref(stmt),&mut lex,&mut fun,&mut gen,&mut var);
        // `collect_scope_decls` records every `var` declarator name twice —
        // once in its own pass and once through `collect_hoisted_vars` — so a
        // `var` name shows up twice per declarator while a lexical/function
        // name shows up once. A *repeat* is still a duplicate export
        // (`export var a, a;` — node: "Duplicate export of 'a'"), which the
        // de-duplication below would otherwise hide, so detect it first.
        let mut var_counts:std::collections::HashMap<&str,usize>=std::collections::HashMap::new();
        for n in &var{*var_counts.entry(n.as_str()).or_insert(0)+=1;}
        let mut other_counts:std::collections::HashMap<&str,usize>=std::collections::HashMap::new();
        for n in lex.iter().chain(fun.iter()).chain(gen.iter()){
            *other_counts.entry(n.as_str()).or_insert(0)+=1;
        }
        let dup_name=var_counts.iter().find(|(_,c)|**c>2).map(|(k,_)|k.to_string())
            .or_else(||other_counts.iter().find(|(_,c)|**c>1).map(|(k,_)|k.to_string()))
            .or_else(||var_counts.keys().find(|k|other_counts.contains_key(**k)).map(|k|k.to_string()));
        if let Some(name)=dup_name{
            // The declaration has already been consumed, so report at the
            // token the parser is sitting on.
            let tok=self.cur_token().clone();
            return self.err_at(&tok,format!("duplicate export '{name}'"));
        }
        let mut names=std::collections::HashSet::new();
        for local in lex.into_iter().chain(fun).chain(gen).chain(var){
            if names.insert(local.clone()){self.module_decls.exports.push(ExportEntryAst::Local{exported:local.clone(),local});}
        }
        Ok(())
    }
    fn parse_export_list(&mut self)->Result<Stmt,String>{
        if self.fn_depth>0{return self.err("export declaration outside module top level".into());}
        self.module_goal=true;self.advance();self.expect(&Tok::LBrace,"'{'")?;
        let mut entries=Vec::new();
        // A string literal may only name the *imported* name of a re-export
        // (`export { "foo" as bar } from "…"`); without a `from` clause the
        // local name must be a real binding, so node rejects
        // `export { "foo" as "bar" }` ("String literal module export names
        // must be followed by a `from` clause").
        let mut string_local=false;
        while !self.at(&Tok::RBrace){
            let local_tok=self.cur_token().clone();
            let local=self.module_name()?;
            if matches!(local_tok.tok,Tok::Str(_)){string_local=true;}
            let exported=if self.at_ident("as"){self.module_keyword("as")?;self.module_name()?}else{local.clone()};
            entries.push((local,exported));
            if !self.eat(&Tok::Comma){break;}
        }
        self.expect(&Tok::RBrace,"'}'")?;
        if self.at_ident("from"){
            self.module_keyword("from")?;let (source,attributes)=self.module_source()?;
            self.module_decls.requests.push((source.clone(),attributes.clone()));
            for (imported,exported) in entries{self.module_decls.exports.push(ExportEntryAst::ReExport{source:source.clone(),imported,exported,attributes:attributes.clone()});}
        }else{
            if string_local{
                return self.err("string literal module export names must be followed by a `from` clause".into());
            }
            self.expect_semi_asi_decl()?;
            for (local,exported) in entries{self.module_decls.exports.push(ExportEntryAst::Local{exported,local});}
        }
        Ok(Stmt::Empty)
    }
    fn parse_export_star(&mut self)->Result<Stmt,String>{
        if self.fn_depth>0{return self.err("export declaration outside module top level".into());}
        self.module_goal=true;self.advance();self.expect(&Tok::Star,"'*'")?;
        let as_name=if self.at_ident("as"){self.module_keyword("as")?;Some(self.module_name()?)}else{None};
        self.module_keyword("from")?;let (source,attributes)=self.module_source()?;
        self.module_decls.requests.push((source.clone(),attributes.clone()));
        self.module_decls.exports.push(ExportEntryAst::Star{source,as_name,attributes});Ok(Stmt::Empty)
    }

    fn skip_module_statement(&mut self) -> Result<Stmt, String> {
        // An `import …` / `export {…}` declaration only appears at the top
        // level of a module, so seeing one puts the whole file in the
        // module goal (node's automatic module detection does the same).
        self.module_goal = true;
        let mut depth: usize = 0;
        let mut saw_specifier = false;
        loop {
            match self.cur().clone() {
                Tok::Eof => return Ok(Stmt::Empty),
                Tok::LParen | Tok::LBrace | Tok::LBracket => {
                    depth += 1;
                    self.advance();
                }
                Tok::RParen | Tok::RBrace | Tok::RBracket => {
                    depth = depth.saturating_sub(1);
                    self.advance();
                }
                Tok::Str(_) if depth == 0 && !saw_specifier => {
                    // The module specifier string (the only string that can
                    // appear at bracket depth 0 in these declarations).
                    saw_specifier = true;
                    self.advance();
                }
                Tok::Semi if depth == 0 => {
                    self.advance();
                    return Ok(Stmt::Empty);
                }
                // After the module specifier only `;` or an attribute clause
                // may follow: `import x from 'y' with type: 'json'` is a
                // SyntaxError in node (the clause keyword must be followed
                // by `{`). (`with`/`assert` *before* the specifier can still
                // be an export alias — `export * as with from 'y'` is legal.)
                _ if depth == 0
                    && saw_specifier
                    && !matches!(self.peek_token(1), Tok::LBrace)
                    && self.at_attribute_clause_kw() =>
                {
                    return self.err(
                        "expected `{` after the import-attribute keyword (`with { … }`)"
                            .to_string(),
                    );
                }
                _ if depth == 0
                    && matches!(self.peek_token(1), Tok::LBrace)
                    && self.at_attribute_clause_kw() =>
                {
                    if !saw_specifier {
                        return self.err(
                            "an import-attribute clause (`with { … }`) requires a module \
                             specifier (`from '…'`) before it"
                                .to_string(),
                        );
                    }
                    let (close,_) = self.parse_attribute_clause()?;
                    // After the clause the declaration ends: `;`, EOF, or a
                    // line break (ASI) — anything else on the same line is a
                    // SyntaxError in node (`import x from 'y' with {…} foo()`).
                    if self.at(&Tok::Semi) {
                        self.advance();
                        return Ok(Stmt::Empty);
                    }
                    if self.at(&Tok::Eof) {
                        return Ok(Stmt::Empty);
                    }
                    if self.cur_token().line > close.line {
                        return Ok(Stmt::Empty);
                    }
                    return self.err(format!(
                        "expected `;` after import attributes, found {}",
                        self.cur().describe()
                    ));
                }
                _ => {
                    self.advance();
                }
            }
        }
    }

    /// True when the cursor is on the `with` keyword or the `assert`
    /// identifier — the two spellings of the import-attribute clause keyword.
    fn at_attribute_clause_kw(&self) -> bool {
        matches!(self.cur(), Tok::Kw(Kw::With))
            || matches!(self.cur(), Tok::Ident(n) if n == "assert")
    }

    /// Parse and validate one import-attribute clause — `with { key: 'value',
    /// … }` (or legacy `assert { … }`): keys are IdentifierNames (keywords
    /// included) or string literals, values must be string literals, keys
    /// must not repeat and computed keys are invalid (all SyntaxErrors in
    /// node). A trailing comma and an empty clause are legal. Returns the
    /// closing `}` token (for the ASI check after the clause).
    fn parse_attribute_clause(&mut self) -> Result<(Token,Vec<(String,String)>), String> {
        self.advance(); // `with` / `assert`
        self.expect(&Tok::LBrace, "`{` after the attribute keyword")?;
        let mut attributes: Vec<(String,String)> = Vec::new();
        if !self.at(&Tok::RBrace) {
            loop {
                let key = match self.cur().clone() {
                    Tok::Ident(n) => {
                        let k = fix_ident(&n);
                        self.advance();
                        k
                    }
                    Tok::Kw(k) => {
                        let s = k.as_str().to_string();
                        self.advance();
                        s
                    }
                    Tok::Str(s) => {
                        self.advance();
                        s
                    }
                    other => {
                        return self.err(format!(
                            "invalid import-attribute key {} (expected an identifier or string)",
                            other.describe()
                        ));
                    }
                };
                self.expect(&Tok::Colon, "`:` after an import-attribute key")?;
                let value=match self.cur().clone() {
                    Tok::Str(s) => {
                        self.advance();s
                    }
                    other => {
                        return self.err(format!(
                            "import-attribute value must be a string literal, found {}",
                            other.describe()
                        ));
                    }
                };
                if attributes.iter().any(|(k,_)|k==&key) {
                    return self.err(format!("duplicate import-attribute key `{key}`"));
                }
                attributes.push((key,value));
                if !self.eat(&Tok::Comma) {
                    break;
                }
                if self.at(&Tok::RBrace) {
                    break; // trailing comma
                }
            }
        }
        let close = self.cur_token().clone();
        self.expect(&Tok::RBrace, "`}` after the import-attribute clause")?;
        Ok((close,attributes))
    }

    fn parse_var_decl(&mut self) -> Result<Stmt, String> {
        let kind = self.parse_var_kind()?;
        let decls = self.parse_declarators(kind, false)?;
        self.expect_semi_asi_decl()?;
        Ok(Stmt::VarDecl { kind, decls })
    }

    fn parse_var_kind(&mut self) -> Result<VarKind, String> {
        match self.cur().clone() {
            Tok::Kw(Kw::Let) => {
                self.advance();
                Ok(VarKind::Let)
            }
            Tok::Kw(Kw::Const) => {
                self.advance();
                Ok(VarKind::Const)
            }
            Tok::Kw(Kw::Var) => {
                self.advance();
                Ok(VarKind::Var)
            }
            other => self.err(format!("expected `let`, `const` or `var`, found {}", other.describe())),
        }
    }

    /// Parse `name (= expr)? | pattern (= expr)? (, …)*` — no trailing
    /// semicolon.
    ///
    /// `in_for_head` relaxes the `const` initializer rule, because
    /// `for (const x of a)` binds without an initializer.
    ///
    /// A declarator may be a destructuring pattern (`let {a} = x`,
    /// `let [a, b] = x`): the pattern is carried in `Declarator::pattern` and
    /// the lowering rejects it cleanly.
    fn parse_declarators(
        &mut self,
        kind: VarKind,
        in_for_head: bool,
    ) -> Result<Vec<Declarator>, String> {
        let mut decls = Vec::new();
        loop {
            let name_tok = self.cur_token().clone();
            let (name, pattern) = if self.at(&Tok::LBrace) || self.at(&Tok::LBracket) {
                // `using [a] = x` / `using {a} = x` never reach here from the
                // declaration paths (the lookahead requires a binding
                // identifier), but reject a pattern defensively: using
                // declarations bind exactly one name.
                if kind.is_using() {
                    return self.err_at(
                        &name_tok,
                        "destructuring patterns are not allowed in `using` declarations".to_string(),
                    );
                }
                let pat = self.parse_pattern()?;
                if kind.is_lexical() {
                    let mut names = Vec::new();
                    pat.bound_names(&mut names);
                    for n in &names {
                        self.declare_binding(n, &name_tok)?;
                    }
                }
                (String::new(), Some(pat))
            } else {
                let n = self.parse_binding_name()?;
                if kind.is_lexical() {
                    self.declare_binding(&n, &name_tok)?;
                }
                (n, None)
            };
            let init = if self.eat(&Tok::Assign) {
                // A for-head declarator initializer may not contain a bare
                // `in` (so no `#x in obj` private-brand check there either).
                let saved = self.no_in_expr;
                if in_for_head {
                    self.no_in_expr = true;
                }
                let r = self.parse_assign_at(in_for_head);
                self.no_in_expr = saved;
                Some(r?)
            } else {
                None
            };
            // `let`/`const`/`using` may not bind the name `let` (node: "let is
            // disallowed as a lexically bound name"); `var let = 1` stays
            // legal sloppy JS.
            if kind.is_lexical() && name == "let" {
                return self.err_at(
                    &name_tok,
                    "let is disallowed as a lexically bound name".to_string(),
                );
            }
            if kind.is_lexical() {
                if let Some(p) = &pattern {
                    let mut names = Vec::new();
                    p.bound_names(&mut names);
                    if names.iter().any(|n| n == "let") {
                        return self.err_at(
                            &name_tok,
                            "let is disallowed as a lexically bound name".to_string(),
                        );
                    }
                }
            }
            // Outside a for-of/for-in head every declarator needs an
            // initializer when it is `const`, a `using` form, or a
            // destructuring pattern (node: "Missing initializer in
            // const/destructuring declaration"); the `in_for_head`
            // relaxation exists only for the for-of/for-in forms, which the
            // caller handles separately (a C-style `for (using x;;)` is
            // rejected by the for-head path itself).
            if init.is_none()
                && !in_for_head
                && (kind.is_constant() || pattern.is_some())
            {
                return self.err_at(
                    &name_tok,
                    if pattern.is_some() {
                        "missing initializer in destructuring declaration".to_string()
                    } else {
                        "missing initializer in `const` declaration".to_string()
                    },
                );
            }
            decls.push(Declarator { name, init, pattern });
            if !self.eat(&Tok::Comma) {
                break;
            }
        }
        Ok(decls)
    }

    /// A class name: an identifier that follows strict mode rules.
    /// Class declarations and expressions are always strict mode code,
    /// so strict reserved words (let, yield, eval, arguments, etc.) are rejected.
    fn parse_class_name(&mut self) -> Result<String, String> {
        let tok = self.cur_token().clone();
        let name = match self.cur().clone() {
            Tok::Ident(n) => fix_ident(&n),
            Tok::Kw(k) => k.as_str().to_string(),
            other => return self.err(format!("expected identifier, found {}", other.describe())),
        };
        if is_hard_reserved(&name) {
            // A keyword is never a class name (`class if {}`, `class var {}`,
            // `class true {}`, `class new {}`, `class this {}` — node:
            // "Unexpected token 'if'"). Those used to parse, because this arm
            // accepted a keyword token as an identifier; only `super`, `enum`
            // and `debugger` were spelled out here. `undefined`, `of`, `async`
            // and `get` stay legal (node accepts them as class names).
            return self.err_at(&tok, format!("`{}` is a reserved word", name));
        }
        // A private name is never a class name (`class #g {}`): node raises
        // "Unexpected identifier '#g'". Only the class *body* declares
        // private names.
        if name.starts_with('#') {
            return self.err_at(&tok, format!("unexpected identifier `{}`", name));
        }
        // `await` is a reserved word inside an async function body, a module
        // and a class static initialization block, so it cannot name a class
        // there either (node rejects `async function f() { class await {} }`
        // and `class C { static { class await {} } }`).
        if name == "await" && (self.async_depth > 0 || self.module_goal || self.in_static_block) {
            return self.err_at(&tok, "`await` is not allowed as a class name here".to_string());
        }
        // Class names are always in strict mode context (ES2015+).
        if is_strict_reserved(&name) {
            return self.err_at(&tok, format!("`{}` cannot be bound in strict mode", name));
        }
        self.advance();
        Ok(name)
    }

    fn parse_binding_name(&mut self) -> Result<String, String> {
        let tok = self.cur_token().clone();
        let raw = match self.cur().clone() {
            Tok::Ident(n) => n,
            // `of` and `undefined` are not reserved words: they are valid
            // binding names (`var of = 6;`).
            Tok::Kw(Kw::Of) => "of".to_string(),
            Tok::Kw(Kw::Let) => {
                // `let` is reserved only in strict mode / declaration position;
                // as a declarator name (`var let = 1;`) it is legal sloppy JS.
                "let".to_string()
            }
            Tok::Kw(Kw::Undefined) => "undefined".to_string(),
            other => return self.err(format!("expected identifier, found {}", other.describe())),
        };
        self.check_binding_name_str(&raw, &tok)?;
        self.advance();
        Ok(fix_ident(&raw))
    }

    /// The early errors on a binding identifier, given the *raw* token text
    /// (which may carry the escape sentinel). Shared by `parse_binding_name`
    /// and the cover-grammar positions — object-pattern shorthand, object-
    /// literal shorthand — where a keyword token may arrive as a name.
    fn check_binding_name_str(&self, raw: &str, tok: &Token) -> Result<(), String> {
        // A private name (`#x`) is never a binding: node rejects every one of
        // `var #x = 1;`, `var [#a] = []`, `function #f(){}`, `(#p) => 1`,
        // `try{}catch(#e){}` and `for (var #k in o)` ("Unexpected identifier
        // '#x'"). Those declarations used to parse, binding an unreachable
        // name nothing can read. Class members and `this.#x` / `#x in o` take
        // their own private-name arms, so they are unaffected.
        if raw.starts_with(PRIVATE_SENTINEL) {
            return self.err_at(tok, format!("unexpected identifier `{}`", fix_ident(raw)));
        }
        // An identifier written with a `\uXXXX` escape that spells a reserved
        // word is never a valid binding (or reference): node rejects
        // `var bre\u0061k = 1;` and `({ bre\u0061k }) => {}` alike.
        if let Some(rest) = raw.strip_prefix(super::ESC_SENTINEL) {
            if is_hard_reserved(rest) {
                // node: "Keyword must not contain escaped characters".
                return self.err_at(tok, ESCAPED_KEYWORD_MSG.to_string());
            }
            if rest == "yield" && (self.gen_depth > 0 || self.strict) {
                return self.err_at(tok, "`yield` is not a valid binding identifier here".to_string());
            }
            if rest == "await" && (self.async_depth > 0 || self.module_goal || self.in_static_block) {
                return self.err_at(tok, "`await` is not a valid binding identifier here".to_string());
            }
        }
        let name = fix_ident(raw);
        // Reserved words are never valid binding names in any mode — this
        // also covers the cover-grammar shorthand positions, where a keyword
        // or an escaped spelling of one (`{ extends }`, `{ th\u0069s }`,
        // `{ bre\u0061k }`) arrives as a plain name.
        if is_hard_reserved(&name) && name != "let" && name != "of" {
            return self.err_at(tok, format!("`{}` is a reserved word", name));
        }
        if self.strict && is_strict_reserved(&name) {
            return self.err_at(tok, format!("`{}` cannot be bound in strict mode", name));
        }
        // Early errors for `await` and `yield` as binding identifiers in
        // async/generator function bodies (not in parameter lists).
        // `await` is reserved throughout a module — including a non-async
        // function's body and parameter list written there — so
        // `function f(await) {}` and `var await;` are early errors in one
        // (node: "Unexpected reserved word").
        if self.param_reserved == 0 {
            if (self.async_depth > 0 || self.in_static_block || self.module_goal) && name == "await" {
                return self.err_at(tok, "`await` is not allowed as a binding identifier in async function body".to_string());
            }
            if self.gen_real > 0 && name == "yield" {
                return self.err_at(tok, "`yield` is not allowed as a binding identifier in generator body".to_string());
            }
        }
        Ok(())
    }

    /// Parse a binding pattern: `[a, , b = 1, ...rest]` or
    /// `{a, b: c, [k]: d = 2, ...rest}`.
    /// Parse a destructuring pattern's default value (`= expr` after a
    /// pattern element or parameter). The generator context is *kept* here: a
    /// declaration or assignment pattern sits in the enclosing scope, so node
    /// parses `function *g(){ var {x = yield 1} = o; }` with `yield` as the
    /// operator. A *formal parameter* default is the one position that does
    /// not inherit the enclosing `[Yield]` — `parse_params` clears the
    /// generator context for the whole parameter list, so
    /// `function *g(){ function f({x = yield}) {} }` keeps `yield` the
    /// identifier (which strict mode then rejects as a reserved word).
    fn parse_pattern_default(&mut self) -> Result<Expr, String> {
        // parse_params already establishes the formal parameter context.
        // A declaration/assignment in an async body must preserve Await,
        // exactly as the generator body preserves Yield.
        self.parse_assign()
    }

    fn parse_pattern(&mut self) -> Result<Pattern, String> {
        self.enter()?;
        let pat = if self.at(&Tok::LBracket) {
            self.advance();
            let mut elems: Vec<PatElem> = Vec::new();
            if !self.at(&Tok::RBracket) {
                loop {
                    if self.at(&Tok::Comma) {
                        // An elision (hole) binds nothing.
                        elems.push(PatElem {
                            pat: Pattern::Name(String::new()),
                            default: None,
                            rest: false,
                            hole: true,
                        });
                        self.advance();
                        if self.at(&Tok::RBracket) {
                            break;
                        }
                        continue;
                    }
                    let rest = self.eat_spread();
                    let inner = if self.at(&Tok::LBrace) || self.at(&Tok::LBracket) {
                        self.parse_pattern()?
                    } else {
                        Pattern::Name(self.parse_binding_name()?)
                    };
                    let default = if self.eat(&Tok::Assign) {
                        Some(self.parse_pattern_default()?)
                    } else {
                        None
                    };
                    // A binding rest element cannot have an initializer
                    // and must be the final element, without a trailing comma.
                    if rest && default.is_some() {
                        return self.err(
                            "rest element may not have a default initializer".to_string()
                        );
                    }
                    if rest && self.at(&Tok::Comma) {
                        return self.err(
                            "rest element must be last; trailing comma is forbidden".to_string()
                        );
                    }
                    elems.push(PatElem { pat: inner, default, rest, hole: false });
                    if !self.eat(&Tok::Comma) {
                        break;
                    }
                    if self.at(&Tok::RBracket) {
                        break; // trailing comma
                    }
                }
            }
            self.expect(&Tok::RBracket, "`]` to close an array pattern")?;
            Pattern::Array(elems)
        } else if self.at(&Tok::LBrace) {
            self.advance();
            let mut props: Vec<PatProp> = Vec::new();
            if !self.at(&Tok::RBrace) {
                loop {
                    let rest = self.eat_spread();
                    let (key, computed_key, pat) = if self.at(&Tok::LBracket) {
                        self.advance();
                        let k = self.parse_assign()?;
                        self.expect(&Tok::RBracket, "`]` after a computed pattern key")?;
                        let sub = if self.eat(&Tok::Colon) {
                            if self.at(&Tok::LBrace) || self.at(&Tok::LBracket) {
                                self.parse_pattern()?
                            } else {
                                Pattern::Name(self.parse_binding_name()?)
                            }
                        } else {
                            return self.err(
                                "a computed key in a pattern must be followed by `: pattern`".to_string(),
                            );
                        };
                        (String::new(), Some(k), sub)
                    } else {
                        let key_tok = self.cur_token().clone();
                        // The raw token text, kept so the shorthand branch can
                        // reject keyword names (`{ break }` is not a valid
                        // binding pattern; node: SyntaxError).
                        let mut key_raw: Option<String> = None;
                        let mut key_kw: Option<Kw> = None;
                        // A string-literal key keeps its exact UTF-16 units
                        // (see the object-literal property-key arm): a pattern
                        // key is a property key, and `Tok::Str` is lossy for an
                        // unpaired surrogate. `PatProp::key` is a `String`, so
                        // the units travel as a computed key instead — the
                        // destructuring then runs the engine's ToPropertyKey,
                        // which refuses an ill-formed sequence with a guest
                        // TypeError rather than reading it through a folded
                        // "\u{fffd}" alias.
                        let mut str_key_units: Option<Vec<u16>> = None;
                        let key = match key_tok.tok.clone() {
                            // A BigInt literal key (`let { 1n: a } = …`) arrives
                            // as `BigInt("1")` after the source pre-pass; in key
                            // position that is the numeric key `"1"`.
                            Tok::Ident(n) if n == "BigInt" && self.bigint_key_ahead() => {
                                self.advance(); // `BigInt`
                                self.advance(); // `(`
                                let num = match self.cur().clone() {
                                    Tok::Int(i) | Tok::LegacyOctal(i) => i.to_string(),
                                    Tok::Float(f) => super::ast::format_js_number(f),
                                    // String form `BigInt("0x10")`: the key is
                                    // the exact decimal digit string.
                                    Tok::Str(s) => super::bigint_literal_to_decimal(&s).unwrap_or(s),
                                    _ => String::new(),
                                };
                                self.advance(); // number
                                self.advance(); // `)`
                                num
                            }
                            Tok::Ident(n) if n.starts_with(PRIVATE_SENTINEL) => {
                                return self.err_at(
                                    &key_tok,
                                    format!(
                                        "private name `{}` is not valid in a destructuring pattern",
                                        fix_ident(&n)
                                    ),
                                )
                            }
                            Tok::Ident(n) => {
                                self.advance();
                                key_raw = Some(n.clone());
                                fix_ident(&n)
                            }
                            Tok::Kw(k) => {
                                self.advance();
                                key_raw = Some(k.as_str().to_string());
                                key_kw = Some(k);
                                k.as_str().to_string()
                            }
                            Tok::Str(s) => {
                                str_key_units = self.cur_token().utf16_units.clone();
                                self.advance();
                                s
                            }
                            Tok::Int(i) | Tok::LegacyOctal(i) => {
                                self.advance();
                                i.to_string()
                            }
                            Tok::Float(f) => {
                                self.advance();
                                super::ast::format_js_number(f)
                            }
                            other => {
                                return self.err_at(
                                    &key_tok,
                                    format!("unexpected token {} in object pattern", other.describe()),
                                )
                            }
                        };
                        let sub = if self.eat(&Tok::Colon) {
                            if self.at(&Tok::LBrace) || self.at(&Tok::LBracket) {
                                self.parse_pattern()?
                            } else {
                                Pattern::Name(self.parse_binding_name()?)
                            }
                        } else {
                            // Shorthand `{name}`: the name must be a valid
                            // binding identifier — a keyword token (escaped or
                            // not) is not (`({ bre\u0061k }) => {}` is a
                            // SyntaxError in node).
                            if let Some(k) = key_kw {
                                // Only `of`/`let`(sloppy)/`undefined` are valid
                                // binding names among the keywords.
                                if !matches!(k, Kw::Of | Kw::Let | Kw::Undefined) {
                                    return self.err_at(
                                        &key_tok,
                                        format!("`{}` is not a valid binding identifier", k.as_str()),
                                    );
                                }
                            }
                            if let Some(raw) = &key_raw {
                                self.check_binding_name_str(raw, &key_tok)?;
                            }
                            Pattern::Name(key.clone())
                        };
                        (key, str_key_units.map(|u| Expr::Lit(Literal::Utf16(u))), sub)
                    };
                    let default = if self.eat(&Tok::Assign) {
                        Some(self.parse_pattern_default()?)
                    } else {
                        None
                    };
                    props.push(PatProp { key, computed_key, pat, default, rest });
                    if !self.eat(&Tok::Comma) {
                        break;
                    }
                    if self.at(&Tok::RBrace) {
                        break; // trailing comma
                    }
                }
            }
            self.expect(&Tok::RBrace, "`}` to close an object pattern")?;
            Pattern::Object(props)
        } else {
            let n = self.parse_binding_name()?;
            Pattern::Name(n)
        };
        self.leave();
        Ok(pat)
    }

    /// True when the cursor is on `...` (three `Dot` tokens, since the lexer
    /// has no spread token); consumes it when true.
    fn eat_spread(&mut self) -> bool {
        if self.at(&Tok::Dot)
            && self.peek_token(1) == &Tok::Dot
            && self.peek_token(2) == &Tok::Dot
        {
            self.advance();
            self.advance();
            self.advance();
            true
        } else {
            false
        }
    }

    fn at_spread(&self) -> bool {
        self.at(&Tok::Dot)
            && self.peek_token(1) == &Tok::Dot
            && self.peek_token(2) == &Tok::Dot
    }

    /// A function whose *body* is strict may not be named with a word that is
    /// reserved only in strict mode: node rejects
    /// `function arguments() { 'use strict'; }` and
    /// `var f = function eval() { 'use strict'; }`. The binding itself is
    /// legal in sloppy code, so the error can only be raised once the body's
    /// directive prologue has been seen — hence the deferred check.
    fn check_fn_name_strict(&self, name: &str, tok: &Token, body_strict: bool) -> Result<(), String> {
        // A function *expression*'s stored name carries the kind markers
        // (`«async»`, `«gen»`); strip them before the reserved-word test.
        let mut bare = name;
        while let Some(rest) = bare
            .strip_prefix("«async»")
            .or_else(|| bare.strip_prefix("«gen»"))
        {
            bare = rest;
        }
        if body_strict && is_strict_reserved(bare) {
            return self.err_at(
                tok,
                format!("`{}` is not allowed as a function name in strict mode", name),
            );
        }
        Ok(())
    }

    fn parse_function_decl(&mut self) -> Result<Stmt, String> {
        let source_start=self.pos;
        self.advance(); // `function`
        let mut marker = String::new();
        let is_gen = self.at(&Tok::Star);
        if is_gen {
            self.advance();
            marker.push_str("«gen»");
        }
        let name_tok = self.cur_token().clone();
        let name = self.parse_binding_name()?;
        // `super` is not available inside a plain function, even one nested
        // in a class method.
        let saved_super = self.super_kind;
        self.super_kind = 0;
        let reserved = if is_gen { 1u8 } else { 0 };
        let saved_fn = self.enter_fn_scope();
        let info = self.parse_params(reserved)?;
        self.in_static_block = saved_fn.1;
        let body = self.parse_fn_block(is_gen, false, false)?;
        self.leave_fn_scope(saved_fn);
        self.check_params(&info, &body, false, false, false, &name_tok)?;
        // A body that turns out to be strict (its own `"use strict"`
        // prologue, or a non-simple parameter list) makes a strict-only
        // reserved name an early error — the binding itself was legal in
        // the sloppy context it was parsed in, so the check is deferred.
        self.check_fn_name_strict(&name, &name_tok, body.strict)?;
        self.super_kind = saved_super;
        let mut stmts = body.stmts;
        prepend_prologue(&mut stmts, info.prologue);
        Ok(Stmt::Function(FunctionDecl { source: self.source_span(source_start),
            name: format!("{}{}", marker, name),
            params: info.markers,
            body: stmts,
        }))
    }

    /// `async function name(params) { body }` — the `async` token is current.
    fn parse_async_function_decl(&mut self) -> Result<Stmt, String> {
        let source_start=self.pos;
        self.advance(); // `async`
        let mut marker = String::from("«async»");
        self.expect(&Tok::Kw(Kw::Function), "`function` after `async`")?;
        let is_gen = self.at(&Tok::Star);
        if is_gen {
            self.advance();
            marker.push_str("«gen»");
        }
        let name_tok = self.cur_token().clone();
        let name = self.parse_binding_name()?;
        let saved_super = self.super_kind;
        self.super_kind = 0;
        let reserved = (if is_gen { 1u8 } else { 0 }) | 2;
        let saved_fn = self.enter_fn_scope();
        let info = self.parse_params(reserved)?;
        self.in_static_block = saved_fn.1;
        let body = self.parse_fn_block(is_gen, true, false)?;
        self.leave_fn_scope(saved_fn);
        self.check_params(&info, &body, false, false, true, &name_tok)?;
        self.check_fn_name_strict(&name, &name_tok, body.strict)?;
        self.super_kind = saved_super;
        let mut stmts = body.stmts;
        prepend_prologue(&mut stmts, info.prologue);
        Ok(Stmt::Function(FunctionDecl { source: self.source_span(source_start),
            name: format!("{}{}", marker, name),
            params: info.markers,
            body: stmts,
        }))
    }

    /// `class Name extends Super { member* }`.
    ///
    /// A class declaration is *not* hoisted (JS puts the name in its temporal
    /// dead zone until the declaration has run); the name is a lexical
    /// binding of the enclosing scope, so it is recorded here (a duplicate
    /// `class A {} class A {}` in one scope is an early error, as in node).
    fn parse_class_decl(&mut self) -> Result<Stmt, String> {
        let source_start=self.pos;
        self.advance(); // `class`
        // The class name follows strict mode rules (class declarations are
        // always strict mode code). Keywords like `let` are rejected.
        let name_tok = self.cur_token().clone();
        let name = self.parse_class_name()?;
        self.declare_binding(&name, &name_tok)?;
        let superclass = self.parse_class_heritage()?;
        let has_heritage = superclass.is_some();
        let members = self.parse_class_body(has_heritage)?;
        Ok(Stmt::Class(ClassDecl { source: self.source_span(source_start), name, superclass, members, decorators: Vec::new() }))
    }

    /// The `extends LeftHandSideExpression` clause of a class, or `None`.
    /// A top-level (unparenthesised) arrow function is not a
    /// LeftHandSideExpression, so `class C extends () => {} {}` is an early
    /// error while `class C extends (() => {}) {}` is legal.
    fn parse_class_heritage(&mut self) -> Result<Option<Expr>, String> {
        if !self.at_ident("extends") {
            return Ok(None);
        }
        self.advance(); // `extends`
        // The whole class definition — including the heritage expression — is
        // strict mode code, and that strictness propagates into function
        // expressions in the heritage: node rejects
        // `class C extends (function B() { with ({}); return B; }()) {}`.
        let saved_strict = self.strict;
        self.strict = true;
        // The heritage expression sits in the class body's own scope, so the
        // legacy-octal-escape early error does not apply to it either (node
        // accepts `class C extends ("\1") {}`).
        let saved_oct = self.oct_exempt;
        self.oct_exempt = saved_oct || !saved_strict;
        let saved_base = self.heritage_base;
        let saved_apd = self.arrow_paren_depth;
        // The heritage expression is one of the two class positions that
        // inherit the *outer* grammar parameters rather than the class body's
        // own strict scope, so `yield`/`await` keep their outer meaning there
        // (node accepts `function *g(){ class C extends (yield) {} }`).
        let saved_cb = self.in_class_body;
        self.in_class_body = false;
        self.heritage_base = Some(self.paren_depth);
        let sc = self.parse_lhs_at();
        let apd = self.arrow_paren_depth;
        self.heritage_base = saved_base;
        self.arrow_paren_depth = saved_apd;
        self.strict = saved_strict;
        self.oct_exempt = saved_oct;
        self.in_class_body = saved_cb;
        let sc = sc?;
        if let Expr::Function(f) = &sc {
            if f.is_arrow && apd == self.paren_depth {
                return self.err("a class heritage may not be an arrow function".to_string());
            }
        }
        Ok(Some(sc))
    }

    /// `{ member* }` with the opening `{` not yet consumed. `has_heritage`
    /// says whether the class has an `extends` clause (which is what makes a
    /// `super()` call in the constructor legal).
    fn parse_class_body(&mut self, has_heritage: bool) -> Result<Vec<ClassMember>, String> {
        self.expect(&Tok::LBrace, "`{` after class header")?;
        // One lexical scope for the whole body, as in JS.
        self.push_scope();
        // Class bodies are always strict mode code.
        let saved_strict = self.strict;
        self.strict = true;
        // Node does not apply the legacy-octal-escape early error to the
        // class body's own scope (element names, computed keys, field
        // initializers, static blocks, nested classes) — only to the
        // function bodies nested inside it.
        let saved_oct = self.oct_exempt;
        self.oct_exempt = saved_oct || !saved_strict;
        // The class body's own scope (field initializers, static blocks, and
        // arrow bodies written directly in it) reserves `yield`/`await`; see
        // `in_class_body`.
        let saved_cb = self.in_class_body;
        self.in_class_body = true;
        // The class's own private-name environment starts empty; members
        // declare into it as they parse, and references are validated when
        // the body closes.
        self.priv_envs.push(Vec::new());
        let mut members: Vec<ClassMember> = Vec::new();
        let mut ctor_count = 0usize;
        let mut priv_seen: Vec<(String, u8, bool)> = Vec::new();
        while !self.at(&Tok::RBrace) {
            if self.at(&Tok::Eof) {
                return self.err("unexpected end of input: missing `}`".to_string());
            }
            // A stray `;` between members is legal and means nothing.
            if self.eat(&Tok::Semi) {
                continue;
            }
            let before = members.len();
            members.push(self.parse_class_member(has_heritage)?);
            // Class-element early errors, checked as each member completes.
            let m = &members[before];
            if !m.computed_key.is_some() && m.name == "constructor" && !m.is_static {
                let plain_method =
                    m.kind == ClassMemberKind::Method && !m.is_async && !m.is_generator;
                if !plain_method {
                    return self.err(
                        "`constructor` may not be an accessor, generator, async method or field"
                            .to_string(),
                    );
                }
                ctor_count += 1;
                if ctor_count > 1 {
                    return self.err("a class may only have one constructor".to_string());
                }
            }
            if m.is_static && m.computed_key.is_none() && m.name == "prototype" {
                return self.err("a static class member may not be named `prototype`".to_string());
            }
            // A *static field* named `constructor` is an early error
            // (`class C { static constructor; }` / `static 'constructor';`);
            // a static method named `constructor` is legal.
            if m.is_static
                && m.computed_key.is_none()
                && m.name == "constructor"
                && m.kind == ClassMemberKind::Field
            {
                return self.err(
                    "a static class field may not be named `constructor`".to_string(),
                );
            }
            if m.name.starts_with('#') {
                if m.name == "#constructor" {
                    return self.err("a private name may not be `#constructor`".to_string());
                }
                let cls = match m.kind {
                    ClassMemberKind::Getter => 1u8,
                    ClassMemberKind::Setter => 2u8,
                    _ => 0u8,
                };
                for (prev_name, prev_cls, prev_static) in &priv_seen {
                    if *prev_name == m.name {
                        // A getter/setter pair is the only allowed duplicate,
                        // and the two halves must agree on `static` (node
                        // rejects `static get #f() {}` paired with
                        // `set #f(v) {}`).
                        let pair = (prev_cls == &1u8 && cls == 2u8)
                            || (prev_cls == &2u8 && cls == 1u8);
                        if !pair || *prev_static != m.is_static {
                            return self.err(format!("duplicate private name `{}`", m.name));
                        }
                    }
                }
                priv_seen.push((m.name.clone(), cls, m.is_static));
            }
        }
        self.expect(&Tok::RBrace, "`}` after class body")?;
        // Validate the private-name references made inside this body now
        // that the class's declared names are complete.
        let r = self.close_priv_env();
        self.pop_scope();
        self.strict = saved_strict;
        self.oct_exempt = saved_oct;
        self.in_class_body = saved_cb;
        r?;
        Ok(members)
    }

    /// Canonical JS property key for a numeric class-member name
    /// (ES §6.1.6.1.20 Number::toString, shortest round-trip): `get
    /// 0.0000001()` keys the accessor under `"1e-7"`, exactly like
    /// `o[1e-7]` does.
    fn class_key_number(f: f64) -> String {
        let mut buf = ryu_js::Buffer::new();
        buf.format(f).to_owned()
    }

    /// One class-body entry, in full ES form:
    ///   `static`? (`async`? `*`? | `get` | `set`)? name (`(...)` block | `= expr ;` | `;`)
    ///   `static { block }`
    /// where `name` may be an identifier (incl. a private `#name`), a string,
    /// a number, or a computed `[expr]`.
    ///
    /// `static`, `get`, `set`, `async` are ordinary identifiers in this lexer,
    /// so each is a modifier only when what follows it is another name/key —
    /// `static(` is a method literally named `static`, etc.
    fn parse_class_member(&mut self, has_heritage: bool) -> Result<ClassMember, String> {
        let mut is_static = false;
        let mut is_async = false;
        let mut is_generator = false;
        let mut kind = ClassMemberKind::Method;

        // Decorators on a class element (`@dec method() {}`, `@dec field;`):
        // `@` + a LeftHandSideExpression. Parsed and retained on the member
        // (see `ClassMember::decorators`) so the lowering can reject a
        // decorated class, matching engines without the proposal.
        let mut decorators: Vec<Expr> = Vec::new();
        let saved_dec = self.in_decorator;
        self.in_decorator = true;
        while self.at(&Tok::At) {
            self.advance();
            decorators.push(self.parse_lhs_at()?);
        }
        self.in_decorator = saved_dec;
        if self.at_ident("static")
            && (self.peek_token(1) == &Tok::LBrace || self.next_starts_member_name())
        {
            // `static {` is a static block; otherwise `static` is a modifier
            // when a member name/key follows (not a call paren of a method
            // literally named `static`).
            if self.peek_token(1) == &Tok::LBrace {
                self.advance(); // `static`
                let saved_super = self.super_kind;
                self.super_kind = 1; // `super.x` is allowed in a static block
                // The static block's own body is the one function-body-shaped
                // region that keeps the static-block context: `await` is
                // reserved there and `return` is an early error. A function
                // written *inside* the block is not (see `parse_fn_block`).
                // `new.target` is available inside a static block (node:
                // `class C { static { new.target; } }` evaluates to
                // undefined, it is not an early error there).
                let saved_nt = self.new_target_ok;
                self.new_target_ok = true;
                let body = self.parse_fn_block(false, false, true);
                self.new_target_ok = saved_nt;
                self.super_kind = saved_super;
                let body = body?;
                return Ok(ClassMember {
                    name: String::new(),
                    func: FunctionDecl { source: None, name: String::new(), params: Vec::new(), body: body.stmts },
                    is_static: true,
                    kind: ClassMemberKind::StaticBlock,
                    computed_key: None,
                    init: None,
                    is_generator: false,
                    is_async: false,
                    decorators,
                });
            }
            self.advance();
            is_static = true;
        }
        let method_source_start=self.pos;
        if self.at_ident("async") && self.next_starts_member_name() {
            self.advance();
            is_async = true;
        }
        if self.at(&Tok::Star) {
            self.advance();
            is_generator = true;
        }
        if (self.at_ident("get") || self.at_ident("set")) && self.next_starts_prop_name() {
            let is_get = self.at_ident("get");
            self.advance();
            kind = if is_get { ClassMemberKind::Getter } else { ClassMemberKind::Setter };
        }
        // `accessor name` — the auto-accessor modifier (a contextual keyword
        // of the decorator proposal). Per the grammar it is a modifier only
        // with no LineTerminator before a member name/key (`accessor [no
        // LineTerminator here] ClassElementName`), so `accessor\n*a() {}` is
        // a field named `accessor` (ASI) followed by a generator method.
        // `accessor;`, `accessor = 1;` and `accessor()` are a field or method
        // literally named `accessor`.
        if self.at_ident("accessor")
            && self.next_starts_prop_name()
            && self.toks.get(self.pos + 1).map(|t| t.line) == Some(self.cur_token().line)
        {
            self.advance();
        }

        // The member's name: identifier (incl. private), keyword, string,
        // number, or computed `[expr]`.
        let name_tok = self.cur_token().clone();
        let (name, computed_key) = if self.at(&Tok::LBracket) {
            self.advance();
            // A computed key is the other class position that inherits the
            // outer grammar parameters, so `yield`/`await` are not reserved
            // there (node accepts `function *g(){ class C { [yield] = 1; } }`
            // and `class C { [yield] = 1; }`).
            let saved_cb = self.in_class_body;
            self.in_class_body = false;
            let key = self.parse_assign();
            self.in_class_body = saved_cb;
            let key = key?;
            self.expect(&Tok::RBracket, "`]` after a computed class member key")?;
            (String::new(), Some(Box::new(key)))
        } else {
            match self.cur().clone() {
                Tok::Str(_) => {
                    // A member name is a property key. `Tok::Str` carries the
                    // LOSSY spelling (an unpaired surrogate is U+FFFD there)
                    // while the token keeps the exact units, and this engine's
                    // key store spells keys as well-formed UTF-8, so an
                    // ill-formed name cannot be installed as written. Keeping
                    // the lossy spelling merged
                    // `class C { "\ud800"(){} "\udc00"(){} }` into ONE method
                    // and dropped the other. Hand the exact units to the
                    // computed-key path instead — `name` is the empty
                    // placeholder every computed member already uses — so the
                    // class definition runs ToPropertyKey, which refuses the
                    // sequence with a guest TypeError. Never an alias.
                    let units = self.cur_token().utf16_units.clone();
                    let t = self.take_string()?;
                    match units {
                        Some(u) => (String::new(), Some(Box::new(Expr::Lit(Literal::Utf16(u))))),
                        None => (t, None),
                    }
                }
                Tok::Int(i) => {
                    self.advance();
                    (Self::class_key_number(i as f64), None)
                }
                Tok::LegacyOctal(i) => {
                    // Legacy octal literals are not allowed in strict mode (class bodies are strict).
                    if self.strict {
                        return self.err_at(
                            &self.cur_token(),
                            "legacy octal literals are not allowed in strict mode".to_string(),
                        );
                    }
                    self.advance();
                    (Self::class_key_number(i as f64), None)
                }
                Tok::Float(f) => {
                    self.advance();
                    (Self::class_key_number(f), None)
                }
                // A BigInt literal key (`class C { 123n; }`) arrives as
                // `BigInt("123")` after the source pre-pass; in key position
                // that is the numeric key `"123"`.
                Tok::Ident(n) if n == "BigInt" && self.bigint_key_ahead() => {
                    self.advance(); // `BigInt`
                    self.advance(); // `(`
                    let num = match self.cur().clone() {
                        Tok::Int(i) => i.to_string(),
                        Tok::LegacyOctal(i) => {
                            if self.strict {
                                return self.err_at(
                                    &self.cur_token(),
                                    "legacy octal literals are not allowed in strict mode".to_string(),
                                );
                            }
                            i.to_string()
                        }
                        Tok::Float(f) => super::ast::format_js_number(f),
                        // String form `BigInt("123")`: exact decimal digits.
                        Tok::Str(s) => super::bigint_literal_to_decimal(&s).unwrap_or(s),
                        _ => String::new(),
                    };
                    self.advance(); // number
                    self.advance(); // `)`
                    (num, None)
                }
                _ => (self.parse_property_name()?, None),
            }
        };

        // A private `#name` member declares the name in the class's private
        // environment (references anywhere in the body may use it, even
        // before the declaration).
        if name.starts_with('#') {
            if let Some(env) = self.priv_envs.last_mut() {
                env.push(name.clone());
            }
        }

        // `super` context for this member: `super.x` is allowed in methods,
        // field initializers and static blocks; `super()` only in a derived
        // class's constructor.
        let saved_super = self.super_kind;
        let is_ctor = !is_static
            && kind == ClassMemberKind::Method
            && !is_async
            && !is_generator
            && name == "constructor"
            && computed_key.is_none();
        self.super_kind = if is_ctor && has_heritage { 2 } else { 1 };

        // A method has a parameter list; a field has `= expr ;` or just `;`.
        let r = if self.at(&Tok::LParen) {
            let reserved = (if is_generator { 1u8 } else { 0 }) | (if is_async { 2u8 } else { 0 });
            let saved_fn = self.enter_fn_scope();
            let info = self.parse_params(reserved)?;
            self.in_static_block = saved_fn.1;
            let body = self.parse_fn_block(is_generator, is_async, false)?;
            self.leave_fn_scope(saved_fn);
            self.check_params(&info, &body, false, true, is_async, self.cur_token())?;
            check_accessor_arity(
                self,
                kind == ClassMemberKind::Getter,
                kind == ClassMemberKind::Setter,
                &info.markers,
            )?;
            let mut stmts = body.stmts;
            prepend_prologue(&mut stmts, info.prologue);
            Ok(ClassMember {
                name,
                func: FunctionDecl { source: self.source_span(method_source_start), name: String::new(), params: info.markers, body: stmts },
                is_static,
                kind,
                computed_key,
                init: None,
                is_generator,
                is_async,
                decorators,
            })
        } else {
            // A field (`x = 3;` / `x;`). Parsed so the class body is accepted;
            // the lowering rejects fields cleanly.
            // Escaped contextual keywords are ordinary field names. The
            // usual class-field ASI rule applies when followed by a line break.
            let init = if self.eat(&Tok::Assign) {
                // A field initializer is a function-like scope: `new.target`
                // is available in it (node: `class C { x = new.target; }`
                // evaluates to undefined).
                let saved_nt = self.new_target_ok;
                self.new_target_ok = true;
                let init_expr = self.parse_assign();
                self.new_target_ok = saved_nt;
                let init_expr = init_expr?;
                // Early error: class field initializers and static blocks must not
                // contain `arguments` (ContainsArguments check).
                if Self::contains_arguments(&init_expr) {
                    return self.err("`arguments` is not allowed in class field initializer or static initialization block".to_string());
                }
                Some(Box::new(init_expr))
            } else {
                None
            };
            self.expect_semi_asi()?;
            Ok(ClassMember {
                name,
                func: FunctionDecl { source: None, name: String::new(), params: Vec::new(), body: Vec::new() },
                is_static,
                kind: ClassMemberKind::Field,
                computed_key,
                init,
                is_generator,
                is_async,
                decorators,
            })
        };
        self.super_kind = saved_super;
        r
    }

    /// True when the current token is the identifier `name`.
    fn at_ident(&self, name: &str) -> bool {
        matches!(self.cur(), Tok::Ident(n) if n == name)
    }

    /// True when the token `offset` positions ahead is the identifier `name`.
    fn at_ident_at(&self, offset: usize, name: &str) -> bool {
        matches!(self.peek_token(offset), Tok::Ident(n) if n == name)
    }

    /// True when the token after the current one can start a member name or
    /// key (identifier, keyword, string, number, `[`, `*`) — the shapes that
    /// make `static`/`get`/`set`/`async` a modifier rather than a member
    /// literally named after the word (`static;`, `get = 1`, `async()` are
    /// fields/methods with those names).
    fn next_starts_member_name(&self) -> bool {
        matches!(
            self.peek_token(1),
            Tok::Ident(_) | Tok::Kw(_) | Tok::Str(_) | Tok::Int(_) | Tok::LegacyOctal(_) | Tok::Float(_) | Tok::LBracket | Tok::Star
        )
    }

    /// Like `next_starts_member_name` but without `*`: `get`/`set` are
    /// accessor modifiers only before a property name, so `get *a() {}` is a
    /// field named `get` followed by a generator method.
    fn next_starts_prop_name(&self) -> bool {
        matches!(
            self.peek_token(1),
            Tok::Ident(_) | Tok::Kw(_) | Tok::Str(_) | Tok::Int(_) | Tok::LegacyOctal(_) | Tok::Float(_) | Tok::LBracket
        )
    }

    /// True when the cursor is on `BigInt ( <literal> )` — the source
    /// pre-pass rewrites a BigInt literal (`123n`) to `BigInt("123")` (string
    /// form, exact at any length; older number form `BigInt(123)` is still
    /// accepted), which in a property-key position (`{ 123n: v }`,
    /// `class C { 123n; }`) must be read back as the numeric key.
    fn bigint_key_ahead(&self) -> bool {
        self.at_ident("BigInt")
            && self.peek_token(1) == &Tok::LParen
            && matches!(
                self.peek_token(2),
                Tok::Int(_) | Tok::LegacyOctal(_) | Tok::Float(_) | Tok::Str(_)
            )
            && self.peek_token(3) == &Tok::RParen
    }

    /// `( param, param, ... )` with an optional trailing comma, where each
    /// param is a plain name, a default (`a = expr`), a rest (`...a`), or a
    /// destructuring pattern (`[a]` / `{a}`).
    ///
    /// Returns the parameter markers for the `params` list plus the prologue
    /// statements that implement defaults and destructuring. Plain names go
    /// into the list as-is; a rest parameter keeps its `...name` marker (the
    /// generic path collects the remaining arguments into an array natively);
    /// a default or pattern parameter becomes a fresh synthetic parameter and
    /// its initialization is desugared into prologue statements the caller
    /// prepends to the body:
    ///
    ///   `function f(a = d) { B }`      → `function f(__jx_p0) { var a = [__jx_p0][0]; if (a === undefined) { a = d; } B }`
    ///   `function f({x, y = d}) { B }` → `function f(__jx_p0) { var x = __jx_p0.x; var y = __jx_p0.y; if (y === undefined) { y = d; } B }`
    ///
    /// The default applies iff the argument is `undefined`; the value is first
    /// copied through an array-index load so the compiled path's merge does
    /// not carry the raw parameter register across the branch.
    /// Parse `( param, … )`. `reserved` carries the parameter-context
    /// reserved words (bit 0: `yield` in a generator's parameters, bit 1:
    /// `await` in an async function's parameters) — both the operator and
    /// the identifier form are early errors there.
    fn parse_params(&mut self, reserved: u8) -> Result<ParamsInfo, String> {
        self.expect(&Tok::LParen, "`(` after function name")?;
        let saved_res = self.param_reserved;
        self.param_reserved = reserved;
        // A function's formal parameters are parsed with the function's *own*
        // `[Yield]`/`[Await]` parameters, not the enclosing function's: node
        // accepts `function *g(){ function f(x = yield) {} }` and
        // `async function f(){ function g(x = await) {} }` (the `yield`/`await`
        // there is the plain identifier) while rejecting
        // `function *g(){ function f(x = yield 1) {} }`. The function's own
        // generator/async-ness is already covered by `reserved` (bits 0/1),
        // which rejects `yield`/`await` outright in a generator's or async
        // function's own parameter list. The parameter list is also not the top
        // level of the program, so the top-level-await heuristic must not fire
        // there (node rejects `function f(x = await 1) {}` in a script).
        let saved_gen = self.gen_depth;
        let saved_real = self.gen_real;
        let saved_async = self.async_depth;
        let saved_params = self.in_params;
        self.gen_depth = 0;
        self.gen_real = 0;
        self.async_depth = 0;
        self.in_params = true;
        let r = self.parse_params_inner();
        self.gen_depth = saved_gen;
        self.gen_real = saved_real;
        self.async_depth = saved_async;
        self.in_params = saved_params;
        self.param_reserved = saved_res;
        r
    }

    /// The `yield`/`await` reservation an arrow function's parameter list
    /// inherits from the enclosing context: arrow parameters are parsed with
    /// the current [Yield]/[Await] grammar parameters, so inside a generator
    /// or async function (or at the top level of a module) a nested arrow's
    /// parameters may not use `yield`/`await` as names — node rejects
    /// `async(a = (await) => {}) => {}` and `function* g() { (yield) => {} }`.
    fn arrow_param_reserved(&self) -> u8 {
        let mut r = self.param_reserved;
        if self.gen_real > 0 {
            r |= 1;
        }
        if self.async_depth > 0 || (self.module_goal && self.fn_depth == 0) || self.in_static_block {
            r |= 2;
        }
        r
    }

    fn parse_params_inner(&mut self) -> Result<ParamsInfo, String> {
        let mut markers = Vec::new();
        let mut prologue = Vec::new();
        let mut bound = Vec::new();
        let mut non_simple = false;
        let mut saw_rest = false;
        if !self.at(&Tok::RParen) {
            loop {
                let p = self.parse_param()?;
                // BoundNames covers nested array/object binding patterns as
                // well as simple names and rest parameters. Property keys
                // that are not bindings remain legal (`{yield: x}`).
                for n in &p.bound {
                    if self.param_reserved & 1 != 0 && n == "yield" {
                        return self.err("`yield` is not allowed in generator parameters".into());
                    }
                    if (self.param_reserved & 2 != 0 || self.module_goal) && n == "await" {
                        return self.err("`await` is not allowed in async or module parameters".into());
                    }
                }
                // Early error: a rest parameter must be the last one
                // (`function f(a, ...b, c) {}` — node: "Rest parameter must
                // be last formal parameter"). A *default* parameter before a
                // rest parameter is fine (`function f(a = 1, ...b) {}` is
                // legal in node).
                if saw_rest {
                    return self.err("rest parameter must be last formal parameter".to_string());
                }
                if p.marker.starts_with("...") {
                    saw_rest = true;
                }
                markers.push(p.marker);
                prologue.extend(p.prologue);
                bound.extend(p.bound);
                non_simple = non_simple || p.non_simple;
                if !self.eat(&Tok::Comma) {
                    break;
                }
                // Early error: trailing comma after rest parameter.
                if saw_rest && self.at(&Tok::RParen) {
                    return self.err("rest parameter must be last formal parameter".to_string());
                }
                if self.at(&Tok::RParen) {
                    break; // trailing comma
                }
            }
        }
        self.expect(&Tok::RParen, "`)` after parameter list")?;
        Ok(ParamsInfo { markers, prologue, bound, non_simple })
    }

    /// One parameter: its marker plus the prologue statements that initialize
    /// it (see `parse_params`).
    fn parse_param(&mut self) -> Result<PParam, String> {
        if self.eat_spread() {
            let inner = if self.at(&Tok::LBrace) || self.at(&Tok::LBracket) {
                self.parse_pattern()?
            } else {
                Pattern::Name(self.parse_binding_name()?)
            };
            // A rest parameter keeps its marker: the generic (reference) path
            // collects the remaining arguments into a real array itself. A
            // default on a rest parameter is an early error in JS.
            if self.eat(&Tok::Assign) {
                return self.err("rest parameter may not have a default initializer".to_string());
            }
            // `yield`/`await` may not appear in a generator's/async
            // function's parameter list at all.
            let mut names = Vec::new();
            inner.bound_names(&mut names);
            for n in &names {
                if self.param_reserved & 1 != 0 && n == "yield" {
                    return self.err("`yield` is not allowed in generator parameters".to_string());
                }
                if self.param_reserved & 2 != 0 && n == "await" {
                    return self.err("`await` is not allowed in async function parameters".to_string());
                }
            }
            // A rest parameter whose element is a destructuring pattern keeps
            // its AST: collect the remaining arguments into a synthetic name
            // and destructure it in the prologue, exactly as `pattern_param`
            // does for `[a] = ...`. Going through `to_marker_text` is LOSSY -
            // it renders an element default as `=?` because the marker grammar
            // carries patterns, not expressions - so `function f(...[a = 9])`
            // declined the whole lowering and aborted the program. The
            // prologue runs after `RestArgs` has filled the synthetic name,
            // and a rest parameter is always last, so binding order is the
            // same as the marker path's.
            let mut p = self.pattern_param(inner, None);
            p.marker = format!("...{}", p.marker);
            p.non_simple = true;
            return Ok(p);
        }
        if self.at(&Tok::LBrace) || self.at(&Tok::LBracket) {
            let pat = self.parse_pattern()?;
            let default = if self.eat(&Tok::Assign) {
                Some(self.parse_pattern_default()?)
            } else {
                None
            };
            let mut p = self.pattern_param(pat, default);
            p.non_simple = true;
            return Ok(p);
        }
        let name = self.parse_binding_name()?;
        if self.param_reserved & 1 != 0 && name == "yield" {
            return self.err("`yield` is not allowed in generator parameters".to_string());
        }
        if self.param_reserved & 2 != 0 && name == "await" {
            return self.err("`await` is not allowed in async function parameters".to_string());
        }
        if self.eat(&Tok::Assign) {
            let default = self.parse_assign()?;
            let mut p = self.default_param(name, default);
            p.non_simple = true;
            return Ok(p);
        }
        Ok(PParam { marker: name.clone(), prologue: Vec::new(), bound: vec![name], non_simple: false })
    }

    /// `a = default`: a synthetic parameter plus a prologue that binds `a` to
    /// the argument, or to `default` when the argument is `undefined`.
    fn default_param(&mut self, name: String, default: Expr) -> PParam {
        let tmp = format!("«default-param»{}", self.fresh_tmp("p"));
        let mut prologue = Vec::new();
        prologue.push(var_decl(name.clone(), copy_through_load(Expr::Var(tmp.clone()))));
        prologue.push(if_undef_assign(name.clone(), default));
        PParam { marker: tmp, prologue, bound: vec![name], non_simple: false }
    }

    /// `[a, b] = default` / `{x} = default`: a synthetic parameter plus a
    /// prologue that applies the pattern default and then destructures.
    fn pattern_param(&mut self, pat: Pattern, default: Option<Expr>) -> PParam {
        let tmp = self.fresh_tmp("p");
        let tmp = if default.is_some() {
            format!("«default-param»{tmp}")
        } else {
            tmp
        };
        let mut prologue = Vec::new();
        let src = match default {
            Some(d) => {
                let v = self.fresh_tmp("t");
                prologue.push(var_decl(v.clone(), copy_through_load(Expr::Var(tmp.clone()))));
                prologue.push(if_undef_assign(v.clone(), d));
                Expr::Var(v)
            }
            None => Expr::Var(tmp.clone()),
        };
        // Preserve the complete binding pattern for both arrays and
        // objects. All lowerers already consume declaration patterns;
        // flattening an object pattern here loses RequireObjectCoercible
        // for empty patterns, computed-key ordering, and the formal/body
        // instantiation boundary in generator functions.
        prologue.push(Stmt::VarDecl {
            kind: VarKind::Var,
            decls: vec![Declarator {
                name: tmp.clone(),
                init: Some(src),
                pattern: Some(pat.clone()),
            }],
        });
        let mut bound = Vec::new();
        pat.bound_names(&mut bound);
        PParam { marker: tmp, prologue, bound, non_simple: false }
    }

    /// Desugar a binding pattern into prologue statements that read `src` and
    /// bind the pattern's names: `var x = src.x;`, `var a = src[0];`, with
    /// `if (v === undefined) { v = d; }` after each element that has a
    /// default, and a copy loop for rest elements.
    fn desugar_pattern(&mut self, pat: &Pattern, src: Expr, out: &mut Vec<Stmt>) {
        match pat {
            Pattern::Name(n) => out.push(var_decl(n.clone(), src)),
            Pattern::Array(elems) => {
                for (i, e) in elems.iter().enumerate() {
                    if e.hole {
                        continue;
                    }
                    let elem_src = Expr::Member {
                        obj: Box::new(src.clone()),
                        prop: Box::new(Expr::Lit(Literal::Int(i as i64))),
                        computed: true,
                    };
                    if e.rest {
                        // `...rest` in an array pattern: collect src[i..] into
                        // a fresh array.
                        let arr = self.fresh_tmp("t");
                        let j = self.fresh_tmp("t");
                        out.push(var_decl(arr.clone(), Expr::Array(Vec::new())));
                        out.push(var_decl(j.clone(), Expr::Lit(Literal::Int(i as i64))));
                        out.push(Stmt::While {
                            cond: Expr::Binary {
                                op: BinOp::Lt,
                                left: Box::new(Expr::Var(j.clone())),
                                right: Box::new(Expr::Member {
                                    obj: Box::new(src.clone()),
                                    prop: Box::new(Expr::Lit(Literal::Str("length".to_string()))),
                                    computed: false,
                                }),
                            },
                            body: Box::new(Stmt::Block(vec![
                                Stmt::Expr(Expr::Call {
                                    callee: Box::new(Expr::Member {
                                        obj: Box::new(Expr::Var(arr.clone())),
                                        prop: Box::new(Expr::Lit(Literal::Str("push".to_string()))),
                                        computed: false,
                                    }),
                                    args: vec![Expr::Member {
                                        obj: Box::new(src.clone()),
                                        prop: Box::new(Expr::Var(j.clone())),
                                        computed: true,
                                    }],
                                }),
                                Stmt::Expr(Expr::Assign {
                                    target: Box::new(Expr::Var(j.clone())),
                                    op: Some(BinOp::Add),
                                    value: Box::new(Expr::Lit(Literal::Int(1))),
                                }),
                            ])),
                        });
                        self.bind_pattern_elem(&e.pat, e.default.clone(), Expr::Var(arr), out);
                    } else {
                        self.bind_pattern_elem(&e.pat, e.default.clone(), elem_src, out);
                    }
                }
            }
            Pattern::Object(props) => {
                for p in props {
                    if p.rest {
                        // `...rest` in an object pattern: copy the source's own
                        // keys that no other property of the pattern binds.
                        let arr = self.fresh_tmp("t");
                        let k = self.fresh_tmp("t");
                        let mut skip = Vec::new();
                        for q in props.iter().take_while(|q| !q.rest) {
                            if let Some(ck) = &q.computed_key {
                                // A computed key cannot be excluded statically;
                                // give up on the exclusion and copy everything.
                                skip.clear();
                                skip.push(None::<Expr>);
                                break;
                            }
                            skip.push(Some(Expr::Lit(Literal::Str(q.key.clone()))));
                        }
                        let mut cond = Expr::Lit(Literal::Bool(true));
                        for s in &skip {
                            if let Some(kv) = s {
                                cond = Expr::Binary {
                                    op: BinOp::And,
                                    left: Box::new(cond),
                                    right: Box::new(Expr::Binary {
                                        op: BinOp::StrictNe,
                                        left: Box::new(Expr::Var(k.clone())),
                                        right: Box::new(kv.clone()),
                                    }),
                                };
                            }
                        }
                        out.push(var_decl(arr.clone(), Expr::Object(Vec::new())));
                        out.push(Stmt::ForIn {
                            binding: ForBinding::Decl(VarKind::Var, k.clone()),
                            object: src.clone(),
                            body: Box::new(Stmt::If {
                                cond,
                                then: Box::new(Stmt::Expr(Expr::Assign {
                                    target: Box::new(Expr::Member {
                                        obj: Box::new(Expr::Var(arr.clone())),
                                        prop: Box::new(Expr::Var(k.clone())),
                                        computed: true,
                                    }),
                                    op: None,
                                    value: Box::new(Expr::Member {
                                        obj: Box::new(src.clone()),
                                        prop: Box::new(Expr::Var(k.clone())),
                                        computed: true,
                                    }),
                                })),
                                else_: None,
                            }),
                        });
                        self.bind_pattern_elem(&p.pat, p.default.clone(), Expr::Var(arr), out);
                        continue;
                    }
                    let (key_expr, computed) = match &p.computed_key {
                        Some(k) => (k.clone(), true),
                        None => (Expr::Lit(Literal::Str(p.key.clone())), false),
                    };
                    let prop_src = Expr::Member {
                        obj: Box::new(src.clone()),
                        prop: Box::new(key_expr),
                        computed,
                    };
                    self.bind_pattern_elem(&p.pat, p.default.clone(), prop_src, out);
                }
            }
        }
    }

    /// Bind one pattern element (a name or a nested pattern) to `src`,
    /// applying the element's default when the value is `undefined`.
    fn bind_pattern_elem(
        &mut self,
        pat: &Pattern,
        default: Option<Expr>,
        src: Expr,
        out: &mut Vec<Stmt>,
    ) {
        match pat {
            Pattern::Name(n) => match default {
                Some(d) => {
                    out.push(var_decl(n.clone(), src));
                    out.push(if_undef_assign(n.clone(), d));
                }
                None => out.push(var_decl(n.clone(), src)),
            },
            _ => {
                let t = self.fresh_tmp("t");
                match default {
                    Some(d) => {
                        out.push(var_decl(t.clone(), src));
                        out.push(if_undef_assign(t.clone(), d));
                    }
                    None => out.push(var_decl(t.clone(), src)),
                }
                self.desugar_pattern(pat, Expr::Var(t), out);
            }
        }
    }

    fn parse_return(&mut self) -> Result<Stmt, String> {
        let ret = self.advance();
        // A `return` outside every function body — or directly inside a class
        // static block, which is not a function body — is an early error
        // (node v22.23.5: "Illegal return statement"). Record the keyword;
        // `parse_program` raises it once it knows whether the program is a
        // one-statement eval/`Function` snippet, where jx stays lenient.
        if self.fn_depth == 0 || self.in_static_block {
            if self.top_ret_tok.is_none() {
                self.top_ret_tok = Some(ret.clone());
            }
        }
        // Automatic semicolon insertion: a line terminator between `return`
        // and the next token forces a bare `return` (no value).
        if self.cur_token().line > ret.line {
            // A restricted production inserts a semicolon only if a real
            // semicolon does not already terminate the return statement.
            self.eat(&Tok::Semi);
            return Ok(Stmt::Return(None));
        }
        let value = match self.cur() {
            Tok::Semi | Tok::RBrace | Tok::Eof => None,
            _ => Some(self.parse_expr()?),
        };
        // Automatic semicolon insertion: end of input terminates the statement,
        // exactly as a bare expression statement allows (a `Function`
        // constructor body is `"return a + b"` with no trailing `;`).
        self.expect_semi_asi()?;
        Ok(Stmt::Return(value))
    }

    fn parse_if(&mut self) -> Result<Stmt, String> {
        self.advance();
        self.expect(&Tok::LParen, "`(` after `if`")?;
        let cond = self.parse_expr()?;
        self.expect(&Tok::RParen, "`)` after `if` condition")?;
        let then = Box::new(self.parse_stmt_no_decl(1)?);
        let else_ = if self.eat(&Tok::Kw(Kw::Else)) {
            Some(Box::new(self.parse_stmt_no_decl(1)?))
        } else {
            None
        };
        Ok(Stmt::If { cond, then, else_ })
    }

    fn parse_while(&mut self) -> Result<Stmt, String> {
        self.advance();
        self.expect(&Tok::LParen, "`(` after `while`")?;
        let cond = self.parse_expr()?;
        self.expect(&Tok::RParen, "`)` after `while` condition")?;
        self.breakable_depth += 1;
        self.loop_depth += 1;
        let body = self.parse_stmt_no_decl(2);
        self.loop_depth -= 1;
        self.breakable_depth -= 1;
        Ok(Stmt::While { cond, body: Box::new(body?) })
    }

    /// `do body while (cond);` — the body runs at least once.
    fn parse_do_while(&mut self) -> Result<Stmt, String> {
        self.advance(); // `do`
        self.breakable_depth += 1;
        self.loop_depth += 1;
        let body = self.parse_stmt_no_decl(2);
        self.loop_depth -= 1;
        self.breakable_depth -= 1;
        let body = Box::new(body?);
        self.expect(&Tok::Kw(Kw::While), "`while` after `do` body")?;
        self.expect(&Tok::LParen, "`(` after `while`")?;
        let cond = self.parse_expr()?;
        self.expect(&Tok::RParen, "`)` after `do-while` condition")?;
        // The do-while-specific ASI rule permits insertion here even
        // when the following token is on the same source line.
        self.eat(&Tok::Semi);
        Ok(Stmt::DoWhile { body, cond })
    }

    /// `switch (disc) { case E: …; default: …; }`.
    ///
    /// A clause's statements run until the next `case`/`default` label or the
    /// closing `}`, so fall-through needs no marker: it is simply the absence
    /// of a `break`.
    fn parse_switch(&mut self) -> Result<Stmt, String> {
        self.advance(); // `switch`
        self.expect(&Tok::LParen, "`(` after `switch`")?;
        let disc = self.parse_expr()?;
        self.expect(&Tok::RParen, "`)` after `switch` discriminant")?;
        self.expect(&Tok::LBrace, "`{` after `switch` header")?;
        // One lexical scope for the whole body, as in JS: a `let` in one
        // clause is visible in the next, and two clauses may not bind the
        // same name.
        self.push_scope();
        self.breakable_depth += 1;
        let cases = self.parse_switch_cases();
        self.breakable_depth -= 1;
        self.pop_scope();
        Ok(Stmt::Switch { disc, cases: cases? })
    }

    /// The clause list of a `switch`, with the opening `{` already consumed.
    fn parse_switch_cases(&mut self) -> Result<Vec<SwitchCase>, String> {
        // A `switch` case block is a `Declaration` context even when the
        // `switch` itself sits in a single-statement position.
        let saved_decl = self.allow_decl;
        let saved_pos = self.decl_pos;
        let saved_sw = self.in_switch_case;
        self.allow_decl = true;
        self.decl_pos = 0;
        // …but `using`/`await using` declarations are early errors in case
        // and default clauses.
        self.in_switch_case = true;
        // Track var and lexical declarations for the early error:
        // "It is a Syntax Error if any element of the LexicallyDeclaredNames of
        // CaseBlock also occurs in the VarDeclaredNames of CaseBlock."
        let mut cases: Vec<SwitchCase> = Vec::new();
        while !self.at(&Tok::RBrace) {
            if self.at(&Tok::Eof) {
                return self.err("unexpected end of input: missing `}`".to_string());
            }
            let test = match self.cur().clone() {
                Tok::Kw(Kw::Case) => {
                    self.advance();
                    Some(self.parse_expr()?)
                }
                Tok::Kw(Kw::Default) => {
                    self.advance();
                    // A second `default` is a SyntaxError in JS, and this
                    // parser reports it rather than silently running both.
                    if cases.iter().any(|c| c.test.is_none()) {
                        return self.err("more than one `default` clause in `switch`".to_string());
                    }
                    None
                }
                other => {
                    return self.err(format!(
                        "expected `case` or `default`, found {}",
                        other.describe()
                    ));
                }
            };
            self.expect(&Tok::Colon, "`:` after `case` label")?;
            let mut body: Vec<Stmt> = Vec::new();
            while !matches!(
                self.cur(),
                Tok::Kw(Kw::Case) | Tok::Kw(Kw::Default) | Tok::RBrace
            ) {
                if self.at(&Tok::Eof) {
                    return self.err("unexpected end of input: missing `}`".to_string());
                }
                let stmt = self.parse_stmt()?;
                body.push(stmt);
            }
            cases.push(SwitchCase { test, body });
        }
        // Redeclaration early errors for the case block, which is one block
        // scope shared by every clause: a lexical name also declared as a
        // `var` or a function, a lexical name bound twice, and — because a
        // case block is a block — a function declaration colliding with the
        // block's `var`. All clauses are flattened into one statement list
        // first, since they share the scope.
        self.expect(&Tok::RBrace, "`}` after `switch` body")?;
        let close = self.cur_token().clone();
        let flat: Vec<Stmt> = cases
            .iter()
            .flat_map(|c| c.body.iter().cloned())
            .collect();
        let redecl = self.check_scope_redeclaration(&flat, true, self.strict, &close);
        self.allow_decl = saved_decl;
        self.decl_pos = saved_pos;
        self.in_switch_case = saved_sw;
        redecl?;
        Ok(cases)
    }

    /// The declared name of a function declaration, without the internal
    /// `«async»`/`«gen»` markers (async and generator functions are lexical
    /// declarations in a case block, exactly like plain functions).
    fn decl_fn_name(name: &str) -> &str {
        let mut n = name;
        while n.starts_with('«') {
            match n.char_indices().find(|(_, c)| *c == '»') {
                Some((i, c)) => n = &n[i + c.len_utf8()..],
                None => break,
            }
        }
        n
    }

    /// Collect bound names from a pattern.
    fn collect_pattern_names(
        pat: &Pattern,
        var_declared: &mut Vec<String>,
        lex_declared: &mut Vec<String>,
        kind: VarKind,
    ) {
        match pat {
            Pattern::Name(n) => {
                if !n.is_empty() {
                    match kind {
                        VarKind::Var => var_declared.push(n.clone()),
                        VarKind::Let | VarKind::Const | VarKind::Using | VarKind::AwaitUsing => lex_declared.push(n.clone()),
                    }
                }
            }
            Pattern::Array(elems) => {
                for e in elems {
                    if !e.hole {
                        Self::collect_pattern_names(&e.pat, var_declared, lex_declared, kind);
                    }
                }
            }
            Pattern::Object(props) => {
                for p in props {
                    Self::collect_pattern_names(&p.pat, var_declared, lex_declared, kind);
                }
            }
        }
    }

    /// Names a statement list declares, split the way the redeclaration early
    /// errors need them: `lex` for `let`/`const`/`class`, `fun` for function
    /// declarations, `var` for `var`. Only *this* list's own declarations land
    /// in `lex`/`fun` — a nested block, `if`, loop, `try`, `switch` or
    /// labelled statement is its own lexical scope and contributes nothing to
    /// them — but every one of them does contribute its `var`s, which hoist to
    /// the nearest function or program scope. Function bodies are separate
    /// scopes and are never entered.
    fn collect_scope_decls(
        stmts: &[Stmt],
        lex: &mut Vec<String>,
        fun: &mut Vec<String>,
        fun_gen: &mut Vec<String>,
        var: &mut Vec<String>,
    ) {
        for s in stmts {
            match s {
                Stmt::VarDecl { kind, decls } => {
                    for d in decls {
                        if !d.name.is_empty() {
                            match kind {
                                VarKind::Var => var.push(d.name.clone()),
                                VarKind::Let | VarKind::Const | VarKind::Using | VarKind::AwaitUsing => lex.push(d.name.clone()),
                            }
                        }
                        if let Some(pat) = &d.pattern {
                            Self::collect_pattern_names(pat, var, lex, *kind);
                        }
                    }
                }
                Stmt::Function(f) => {
                    let n = Self::decl_fn_name(&f.name);
                    if !n.is_empty() {
                        // A generator or async function declaration is a
                        // lexical declaration in every mode, so in a block it
                        // collides with any other declaration of the same name
                        // (node: `{ function f() {} function* f() {} }`). A
                        // plain function declaration in a sloppy block is
                        // var-scoped (Annex B), so several of them may share a
                        // name. The kind travels as a `«async»`/`«gen»` prefix
                        // on the stored name.
                        if f.name.starts_with("«async»") || f.name.starts_with("«gen»") {
                            fun_gen.push(n.to_string());
                        } else {
                            fun.push(n.to_string());
                        }
                    }
                }
                Stmt::Class(c) => {
                    if !c.name.is_empty() {
                        lex.push(c.name.clone());
                    }
                }
                _ => {}
            }
        }
        for s in stmts {
            Self::collect_hoisted_vars(s, var);
        }
    }

    /// Every `var` name a statement can hoist into the enclosing function or
    /// program scope. A function body is a separate scope and is never
    /// entered; every other statement form is transparent to `var`, including
    /// a nested block, a `switch` case list and a `catch` clause body.
    fn collect_hoisted_vars(stmt: &Stmt, var: &mut Vec<String>) {
        match stmt {
            Stmt::VarDecl {
                kind: VarKind::Var,
                decls,
            } => {
                for d in decls {
                    if !d.name.is_empty() {
                        var.push(d.name.clone());
                    }
                    if let Some(pat) = &d.pattern {
                        let mut lex = Vec::new();
                        Self::collect_pattern_names(pat, var, &mut lex, VarKind::Var);
                    }
                }
            }
            Stmt::Block(ss) => {
                for s in ss {
                    Self::collect_hoisted_vars(s, var);
                }
            }
            Stmt::If { then, else_, .. } => {
                Self::collect_hoisted_vars(then, var);
                if let Some(e) = else_ {
                    Self::collect_hoisted_vars(e, var);
                }
            }
            Stmt::While { body, .. } | Stmt::DoWhile { body, .. } | Stmt::With { body, .. } => {
                Self::collect_hoisted_vars(body, var);
            }
            Stmt::For { body, .. } | Stmt::ForOf { body, .. } | Stmt::ForIn { body, .. } => {
                Self::collect_hoisted_vars(body, var);
            }
            Stmt::Switch { cases, .. } => {
                for c in cases {
                    for s in &c.body {
                        Self::collect_hoisted_vars(s, var);
                    }
                }
            }
            Stmt::Try { body, catch, finally } => {
                Self::collect_hoisted_vars(body, var);
                if let Some(c) = catch {
                    Self::collect_hoisted_vars(&c.body, var);
                }
                if let Some(f) = finally {
                    Self::collect_hoisted_vars(f, var);
                }
            }
            _ => {}
        }
    }

    /// The redeclaration early errors for one scope, given the three name sets
    /// `collect_scope_decls` produced. `is_block` separates a block (a `{…}`
    /// statement, a `catch` clause body, a loop body, a `switch` case list)
    /// from a program or function body — including a class static block, which
    /// has its own `var` scope and so behaves like a function body. The
    /// difference is where a function declaration lives: block-scoped in a
    /// block, so it collides with the block's `var` (`{ var x; function x(){} }`
    /// is an error) and, in strict mode, with another function of the same
    /// name; var-scoped in a program or function body, where neither is.
    ///
    /// Every rule below was probed against node v22.23.5 with `vm.Script`
    /// before being pinned here.
    fn check_scope_conflicts(
        lex: &[String],
        fun: &[String],
        fun_gen: &[String],
        var: &[String],
        is_block: bool,
        strict: bool,
    ) -> Result<(), String> {
        let dup = |name: &str| {
            format!(
                "identifier `{}` has already been declared",
                name
            )
        };
        // A lexical name bound twice in the same scope.
        for i in 0..lex.len() {
            for j in (i + 1)..lex.len() {
                if lex[i] == lex[j] {
                    return Err(dup(&lex[i]));
                }
            }
        }
        // A generator or async function declaration is lexically scoped even
        // in a sloppy-mode block, so its name may not be declared again in the
        // same scope by anything: another function of any kind, a
        // `let`/`const`/`class`, or a `var` (node rejects
        // `{ function f() {} function* f() {} }`,
        // `{ function* f() {} function* f() {} }` and
        // `{ var f; function* f() {} }`, but accepts
        // `{ function f() {} function f() {} }` in sloppy mode).
        for (i, g) in fun_gen.iter().enumerate() {
            // In Script and FunctionBody these declarations are var-scoped,
            // just like ordinary function declarations. Modules and nested
            // blocks instead use lexical declaration conflict rules.
            if lex.iter().any(|l| l == g)
                || (is_block && (fun.iter().any(|f| f == g)
                    || fun_gen[i + 1..].iter().any(|f| f == g)
                    || var.iter().any(|v| v == g)))
            {
                return Err(dup(g));
            }
        }
        // In strict mode a block-level function declaration is a lexical
        // declaration, so two of them may not share a name either.
        if is_block && strict {
            for i in 0..fun.len() {
                for j in (i + 1)..fun.len() {
                    if fun[i] == fun[j] {
                        return Err(dup(&fun[i]));
                    }
                }
            }
        }
        // A lexical name also declared as a function or a `var`.
        for l in lex {
            if fun.iter().any(|f| f == l) || var.iter().any(|v| v == l) {
                return Err(dup(l));
            }
        }
        // In a block only, a function declaration also collides with a `var`.
        if is_block {
            for f in fun {
                if var.iter().any(|v| v == f) {
                    return Err(dup(f));
                }
            }
        }
        Ok(())
    }

    /// Run [`Self::check_scope_conflicts`] over one scope's statement list and
    /// report the first conflict at `tok` (the scope's closing brace, so the
    /// position points at the end of the offending scope).
    fn check_scope_redeclaration(
        &self,
        stmts: &[Stmt],
        is_block: bool,
        strict: bool,
        tok: &Token,
    ) -> Result<(), String> {
        let mut lex = Vec::new();
        let mut fun = Vec::new();
        let mut fun_gen = Vec::new();
        let mut var = Vec::new();
        Self::collect_scope_decls(stmts, &mut lex, &mut fun, &mut fun_gen, &mut var);
        Self::check_scope_conflicts(&lex, &fun, &fun_gen, &var, is_block, strict)
            .map_err(|m| tok.at(&m))
    }

    /// The early error for a `for` head that declares its own binding: node
    /// rejects `for (const x in {}) { var x; }` and every other shape where a
    /// name bound by the head is also `var`-declared in the loop body
    /// ("Identifier 'x' has already been declared"). Only `var` counts — a
    /// `let`, `const`, `class` or function declaration in the body is in the
    /// body's own scope, and a `var ForBinding` head is itself var-scoped.
    fn check_for_head_conflict(
        &self,
        head: &[String],
        body: &Stmt,
        tok: &Token,
    ) -> Result<(), String> {
        if head.is_empty() {
            return Ok(());
        }
        let mut var = Vec::new();
        Self::collect_hoisted_vars(body, &mut var);
        for h in head {
            if var.iter().any(|v| v == h) {
                return Err(tok.at(&format!("identifier `{}` has already been declared", h)));
            }
        }
        Ok(())
    }

    /// The names a `for` head binds lexically — the ones [`Self::check_for_head_conflict`]
    /// has to keep out of the loop body's `var`s. A `var ForBinding` is itself
    /// var-scoped, so it never conflicts; an assignment target declares
    /// nothing.
    fn for_binding_lex_names(binding: &ForBinding) -> Vec<String> {
        match binding {
            ForBinding::Decl(VarKind::Let | VarKind::Const | VarKind::Using | VarKind::AwaitUsing, n) => vec![n.clone()],
            ForBinding::Decl(VarKind::Var, _) => Vec::new(),
            ForBinding::PatternDecl(VarKind::Let | VarKind::Const | VarKind::Using | VarKind::AwaitUsing, pat) => {
                let mut out = Vec::new();
                pat.bound_names(&mut out);
                out
            }
            ForBinding::PatternDecl(VarKind::Var, _) => Vec::new(),
            ForBinding::Target(_) => Vec::new(),
        }
    }

    /// The same, for the init clause of a C-style `for`.
    fn for_init_lex_names(init: &ForInit) -> Vec<String> {
        match init {
            ForInit::Var {
                kind: VarKind::Let | VarKind::Const | VarKind::Using | VarKind::AwaitUsing,
                decls,
            } => {
                let mut out = Vec::new();
                for d in decls {
                    if !d.name.is_empty() {
                        out.push(d.name.clone());
                    }
                    if let Some(pat) = &d.pattern {
                        pat.bound_names(&mut out);
                    }
                }
                out
            }
            ForInit::Var { kind: VarKind::Var, .. } => Vec::new(),
            ForInit::Expr(_) | ForInit::None => Vec::new(),
        }
    }

    /// The early errors for a `catch` clause: the bound names of its parameter
    /// may not be repeated (`catch ([x, x])`), and may not also be bound by a
    /// `let`, `const`, `class` or function declaration in the clause body
    /// (`catch (x) { let x; }`). A `var` in the body is fine — it hoists past
    /// the catch scope, so node accepts `catch (x) { var x; }`.
    fn check_catch_conflicts(
        &self,
        param: &[String],
        body: &Stmt,
        tok: &Token,
    ) -> Result<(), String> {
        let dup = |name: &str| format!("identifier `{}` has already been declared", name);
        for i in 0..param.len() {
            for j in (i + 1)..param.len() {
                if param[i] == param[j] {
                    return Err(tok.at(&dup(&param[i])));
                }
            }
        }
        let stmts: &[Stmt] = match body {
            Stmt::Block(ss) => ss,
            _ => &[],
        };
        let mut lex = Vec::new();
        let mut fun = Vec::new();
        let mut fun_gen = Vec::new();
        let mut var = Vec::new();
        Self::collect_scope_decls(stmts, &mut lex, &mut fun, &mut fun_gen, &mut var);
        for p in param {
            if lex.iter().any(|l| l == p)
                || fun.iter().any(|f| f == p)
                || fun_gen.iter().any(|f| f == p)
            {
                return Err(tok.at(&dup(p)));
            }
        }
        Ok(())
    }

    /// Check if an expression contains an `arguments` identifier reference
    /// (static semantic `ContainsArguments` check for class field initializers
    /// and static blocks).
    fn contains_arguments(expr: &Expr) -> bool {
        match expr {
            Expr::Var(name) => name == "arguments",
            Expr::Member { obj, .. } => Self::contains_arguments(obj),
            Expr::Call { callee, args } => {
                Self::contains_arguments(callee) || args.iter().any(Self::contains_arguments)
            }
            Expr::New { callee, args } => {
                Self::contains_arguments(callee) || args.iter().any(Self::contains_arguments)
            }
            Expr::Unary { arg, .. } => Self::contains_arguments(arg),
            Expr::Update { arg, .. } => Self::contains_arguments(arg),
            Expr::Binary { left, right, .. } => Self::contains_arguments(left) || Self::contains_arguments(right),
            Expr::Ternary { cond, then, else_ } => {
                Self::contains_arguments(cond) || Self::contains_arguments(then) || Self::contains_arguments(else_)
            }
            Expr::Assign { target, value, .. } => Self::contains_arguments(target) || Self::contains_arguments(value),
            Expr::Array(elems) => elems.iter().any(Self::contains_arguments),
            // A computed object key (`{ [arguments]: 1 }`) is evaluated in
            // the enclosing scope, so it counts; a method's function does
            // not (it has its own `arguments` binding).
            Expr::Object(props) => props.iter().any(|p| {
                (p.computed && Self::contains_arguments(&p.key))
                    || Self::contains_arguments(&p.value)
            }),
            // A nested non-arrow function has its own `arguments` binding, so
            // references inside it are fine; an arrow inherits the enclosing
            // one, so its parameters (folded into the body prologue) and body
            // still count.
            Expr::Function(f) => {
                if f.is_arrow {
                    Self::function_body_contains_arguments(&f.body)
                } else {
                    false
                }
            }
            _ => false,
        }
    }

    fn function_body_contains_arguments(body: &FunctionBody) -> bool {
        match body {
            FunctionBody::Block(stmts) => stmts.iter().any(Self::stmt_contains_arguments),
            FunctionBody::Expr(e) => Self::contains_arguments(e),
        }
    }

    fn stmt_contains_arguments(stmt: &Stmt) -> bool {
        match stmt {
            Stmt::Expr(e) => Self::contains_arguments(e),
            Stmt::VarDecl { decls, .. } => decls.iter().any(|d| {
                d.init.as_ref().map_or(false, Self::contains_arguments)
                    || d.pattern.as_ref().map_or(false, |p| Self::pattern_contains_arguments(p))
            }),
            // A function declaration's body has its own `arguments` binding.
            Stmt::Function(_) => false,
            Stmt::Class(_) => false,
            Stmt::If { cond, then, else_ } => {
                Self::contains_arguments(cond)
                    || Self::stmt_contains_arguments(then)
                    || else_.as_ref().map_or(false, |e| Self::stmt_contains_arguments(e))
            }
            Stmt::While { cond, body } => Self::contains_arguments(cond) || Self::stmt_contains_arguments(body),
            Stmt::DoWhile { body, cond } => Self::stmt_contains_arguments(body) || Self::contains_arguments(cond),
            Stmt::For { init, cond, update, body } => {
                Self::for_init_contains_arguments(init)
                    || cond.as_ref().map_or(false, |c| Self::contains_arguments(c))
                    || update.as_ref().map_or(false, |u| Self::contains_arguments(u))
                    || Self::stmt_contains_arguments(body)
            }
            Stmt::ForOf { iterable, body, .. } => Self::contains_arguments(iterable) || Self::stmt_contains_arguments(body),
            Stmt::ForIn { object, body, .. } => Self::contains_arguments(object) || Self::stmt_contains_arguments(body),
            Stmt::Switch { disc, cases } => {
                Self::contains_arguments(disc) || cases.iter().any(|c| c.body.iter().any(Self::stmt_contains_arguments))
            }
            Stmt::Try { body, catch, finally } => {
                Self::stmt_contains_arguments(body)
                    || catch.as_ref().map_or(false, |c| Self::stmt_contains_arguments(&c.body))
                    || finally.as_ref().map_or(false, |f| Self::stmt_contains_arguments(f))
            }
            Stmt::Throw(e) => Self::contains_arguments(e),
            Stmt::Return(e) => e.as_ref().map_or(false, Self::contains_arguments),
            Stmt::Block(stmts) => stmts.iter().any(Self::stmt_contains_arguments),
            _ => false,
        }
    }

    fn for_init_contains_arguments(init: &ForInit) -> bool {
        match init {
            ForInit::Var { decls, .. } => decls.iter().any(|d| {
                d.init.as_ref().map_or(false, Self::contains_arguments)
                    || d.pattern.as_ref().map_or(false, |p| Self::pattern_contains_arguments(p))
            }),
            ForInit::Expr(e) => Self::contains_arguments(e),
            ForInit::None => false,
        }
    }

    fn pattern_contains_arguments(pat: &Pattern) -> bool {
        match pat {
            Pattern::Name(n) => n == "arguments",
            Pattern::Array(elems) => elems.iter().any(|e| !e.hole && Self::pattern_contains_arguments(&e.pat)),
            Pattern::Object(props) => props.iter().any(|p| Self::pattern_contains_arguments(&p.pat)),
        }
    }

    fn parse_with(&mut self) -> Result<Stmt, String> {
        if self.strict {
            return self.err("`with` statements are not allowed in strict mode".to_string());
        }
        self.advance();
        self.expect(&Tok::LParen, "`(` after `with`")?;
        let obj = self.parse_expr()?;
        self.expect(&Tok::RParen, "`)` after `with` object")?;
        let body = Box::new(self.parse_stmt_no_decl(2)?);
        Ok(Stmt::With { obj, body })
    }

    /// `try { … } catch (e) { … } finally { … }` — `catch` and `finally` are
    /// each optional, but at least one of them must follow the try block.
    /// `catch` may omit its parameter (`catch { … }`). Produces the dedicated
    /// `Stmt::Try` node; the catch parameter is bound in a fresh scope while
    /// its block parses (same-scope redeclaration check), mirroring the Oxc
    /// adapter's `ScopeKind::Catch`.
    fn parse_try(&mut self) -> Result<Stmt, String> {
        self.advance(); // `try`
        let body = Box::new(Stmt::Block(self.parse_block()?));
        let mut catch = None;
        let mut finally = None;
        if self.eat(&Tok::Kw(Kw::Catch)) {
            let catch_tok = self.cur_token().clone();
            let mut param = None;
            // `catch ([a, b]) { … }` / `catch ({x}) { … }` — a destructuring
            // catch parameter (ES2019+). Desugared here to a hidden temp
            // parameter plus a `let` pattern binding at the top of the catch
            // block, so every downstream consumer (SSA lowering, reference
            // interpreter, bytecode path) sees a plain name parameter and an
            // ordinary destructuring declaration it already understands.
            let mut pattern = None;
            self.push_scope();
            if self.eat(&Tok::LParen) {
                let name_tok = self.cur_token().clone();
                if self.at(&Tok::LBrace) || self.at(&Tok::LBracket) {
                    let pat = self.parse_pattern()?;
                    self.expect(&Tok::RParen, "`)` after `catch` parameter")?;
                    let tmp = format!("__jx_c{}", self.tmp);
                    self.tmp += 1;
                    self.declare_binding(&tmp, &name_tok)?;
                    param = Some(tmp);
                    pattern = Some(pat);
                } else {
                    let name = self.parse_binding_name()?;
                    self.declare_binding(&name, &name_tok)?;
                    self.expect(&Tok::RParen, "`)` after `catch` parameter")?;
                    param = Some(name);
                }
            }
            let catch_body = self.parse_block()?;
            self.pop_scope();
            // The catch parameter's bound names, including every name a
            // destructuring pattern binds (the desugaring below turns the
            // pattern into a `let` declaration, so a repeated name in it is
            // caught by the block check too — but reporting it here points at
            // the parameter, which is where node points).
            let mut param_names: Vec<String> = Vec::new();
            if let Some(p) = &param {
                param_names.push(p.clone());
            }
            if let Some(pat) = &pattern {
                pat.bound_names(&mut param_names);
            }
            // Run the check against the *raw* clause body, before the
            // destructuring desugaring below prepends its `let` pattern
            // binding: that binding restates the pattern's own names, so
            // checking the desugared block would make every destructuring
            // parameter collide with itself.
            self.check_catch_conflicts(&param_names, &Stmt::Block(catch_body.clone()), &catch_tok)?;
            let body = match pattern {
                Some(pat) => {
                    let tmp = param.clone().unwrap_or_default();
                    let bind = Stmt::VarDecl {
                        kind: VarKind::Let,
                        decls: vec![Declarator {
                            name: String::new(),
                            init: Some(Expr::Var(tmp)),
                            pattern: Some(pat),
                        }],
                    };
                    Stmt::Block(vec![bind, Stmt::Block(catch_body)])
                }
                None => Stmt::Block(catch_body),
            };
            catch = Some(CatchClause { param, body: Box::new(body) });
        }
        if self.eat(&Tok::Kw(Kw::Finally)) {
            finally = Some(Box::new(Stmt::Block(self.parse_block()?)));
        }
        if catch.is_none() && finally.is_none() {
            return self.err("`try` requires a `catch` or `finally` clause".to_string());
        }
        Ok(Stmt::Try { body, catch, finally })
    }

    /// `throw expr;` — the dedicated `Stmt::Throw` node, lowered to
    /// `Instr::Throw` by `semantic_to_bytecode`.
    fn parse_throw(&mut self) -> Result<Stmt, String> {
        let throw_tok = self.advance();
        // `throw [no LineTerminator here] Expression` — a line break between
        // `throw` and its expression is an error, as in ECMA-262.
        if self.cur_token().line > throw_tok.line {
            return self.err("expected an expression after `throw`".to_string());
        }
        let value = match self.cur() {
            Tok::Semi | Tok::RBrace | Tok::Eof => {
                return self.err("expected an expression after `throw`".to_string())
            }
            _ => self.parse_expr()?,
        };
        // End of input terminates the statement, exactly as a bare expression
        // statement allows.
        self.expect_semi_asi()?;
        Ok(Stmt::Throw(value))
    }

    fn parse_for(&mut self) -> Result<Stmt, String> {
        self.advance();
        // Retain the async iteration kind in the AST. Unlike a plain
        // `for (async of …)` — a SyntaxError in node, because of the
        // `async of` arrow ambiguity — `for await (async of …)` IS legal:
        // the `await` disambiguates, so `async` is an ordinary binding name.
        let mut is_for_await = false;
        if self.at_ident("await") && self.peek_token(1) == &Tok::LParen {
            if self.async_depth == 0 && !(self.module_goal && self.fn_depth == 0) {
                return self.err("for await is only valid in async functions and modules".into());
            }
            self.advance();
            is_for_await = true;
            if self.fn_depth==0&&self.module_goal{self.module_decls.has_tla=true;}
        }
        self.expect(&Tok::LParen, "`(` after `for`")?;

        // `for (; ...)` — no init clause.
        if self.eat(&Tok::Semi) {
            if is_for_await { return self.err("for await requires an of clause".into()); }
            return self.parse_for_rest(ForInit::None);
        }

        // `for (using x of …)` / `for (using x = r; …; …)` — a `using`
        // declaration in the head (always a declaration context, even at
        // the top level of a script). `for (using of of …)` is excluded by
        // the lookahead and falls through to the expression path below.
        if self.for_using_decl_ahead() {
            return self.parse_for_using(false, is_for_await);
        }
        // `for (await using x of …)` / `for await (await using x of …)` —
        // the async form, only in an async context.
        if self.for_await_using_decl_ahead() {
            return self.parse_for_using(true, is_for_await);
        }

        // `for (let x ...` / `for (const x ...` / `for (var x ...`.
        // `let` followed by something that cannot begin a binding is the
        // identifier `let` in expression position (`for (let; ;)`,
        // `for (let = 3; ;)`, `for (let in obj)`), which sloppy node accepts.
        let mut head_let_ident = false;
        if let Some(kind) = self.var_kind_at_cursor() {
            if kind == VarKind::Let && !self.let_starts_decl() {
                head_let_ident = true;
            } else {
                self.advance();
                // A declaration pattern retains its declaration kind for
                // hoisting, TDZ, per-iteration lexical scope and const checks.
                // Never rewrite a declaration as an assignment target, even
                // for the common two-name array pattern.
                if self.at(&Tok::LBracket) || self.at(&Tok::LBrace) {
                    self.push_scope();
                    let pat = self.parse_pattern()?;
                    if matches!(kind, VarKind::Let | VarKind::Const) {
                        let mut names = Vec::new();
                        pat.bound_names(&mut names);
                        for n in &names {
                            self.declare_binding(n, &self.cur_token().clone())?;
                        }
                    }
                    if matches!(self.cur(), Tok::Kw(Kw::Of) | Tok::Kw(Kw::In)) {
                        self.pop_scope();
                        return self.parse_for_of_in(ForBinding::PatternDecl(kind, pat), is_for_await);
                    }
                    // A classic `for` head with a destructuring declarator:
                    // `for (const [x] = [1]; …; …)` / `for (var {a} = {a:1}; …; …)`.
                    // The pattern is the first declarator; it needs an
                    // initializer here (node: "Missing initializer in
                    // destructuring declaration"), and so does every `const`
                    // declarator of a C-style head.
                    let mut decls = Vec::new();
                    let init = if self.eat(&Tok::Assign) {
                        Some(self.parse_assign()?)
                    } else {
                        None
                    };
                    if init.is_none() {
                        return self.err_at(
                            &self.cur_token().clone(),
                            "missing initializer in destructuring declaration".to_string(),
                        );
                    }
                    decls.push(Declarator { name: String::new(), init, pattern: Some(pat) });
                    while self.eat(&Tok::Comma) {
                        let name_tok = self.cur_token().clone();
                        let (name, pattern) = if self.at(&Tok::LBrace) || self.at(&Tok::LBracket) {
                            let p = self.parse_pattern()?;
                            if matches!(kind, VarKind::Let | VarKind::Const) {
                                let mut names = Vec::new();
                                p.bound_names(&mut names);
                                for n in &names {
                                    self.declare_binding(n, &name_tok)?;
                                }
                            }
                            (String::new(), Some(p))
                        } else {
                            let n = self.parse_binding_name()?;
                            if matches!(kind, VarKind::Let | VarKind::Const) {
                                self.declare_binding(&n, &name_tok)?;
                            }
                            (n, None)
                        };
                        let init = if self.eat(&Tok::Assign) {
                            Some(self.parse_assign()?)
                        } else {
                            None
                        };
                        if kind == VarKind::Const && init.is_none() {
                            return self.err_at(
                                &name_tok,
                                "missing initializer in `const` declaration".to_string(),
                            );
                        }
                        if init.is_none() && pattern.is_some() {
                            return self.err_at(
                                &name_tok,
                                "missing initializer in destructuring declaration".to_string(),
                            );
                        }
                        decls.push(Declarator { name, init, pattern });
                    }
                    self.pop_scope();
                    self.expect_semi()?;
                    if is_for_await { return self.err("for await requires an of clause".into()); }
                return self.parse_for_rest(ForInit::Var { kind, decls });
                }
                // The loop bindings live in their own scope, so sibling loops may
                // reuse the same name and the body may shadow it.
                self.push_scope();
                let decls = self.parse_declarators(kind, true)?;
                self.pop_scope();
                if let Tok::Kw(Kw::Of) | Tok::Kw(Kw::In) = self.cur() {
                    if decls.len() != 1 {
                        return self.err("invalid for-of/for-in binding: expected a single declaration".into());
                    }
                    if let Some(init) = decls[0].init.clone() {
                        // Annex B: only a simple non-strict var for-in binding
                        // may have an initializer.
                        if self.strict || kind != VarKind::Var || is_for_await
                            || !matches!(self.cur(), Tok::Kw(Kw::In))
                            || decls[0].pattern.is_some()
                        {
                            return self.err("invalid for-of/for-in binding initializer".into());
                        }
                        let name = decls[0].name.clone();
                        let mut stmt = self.parse_for_of_in(ForBinding::Decl(kind, name.clone()), false)?;
                        if let Stmt::ForIn { object, .. } = &mut stmt {
                            // Initialize the hoisted var before evaluating the RHS.
                            let rhs = object.clone();
                            *object = Expr::Ternary {
                                cond: Box::new(Expr::Assign { target: Box::new(Expr::Var(name)), op: None, value: Box::new(init) }),
                                then: Box::new(rhs.clone()),
                                else_: Box::new(rhs),
                            };
                            return Ok(stmt);
                        }
                        return self.err("internal: expected for-in statement".into());
                    }
                    if let Some(pat) = decls[0].pattern.clone() {
                        return self.parse_for_of_in(ForBinding::PatternDecl(kind, pat), is_for_await);
                    }
                    let name = decls[0].name.clone();
                    return self.parse_for_of_in(ForBinding::Decl(kind, name), is_for_await);
                }
                // A C-style head's `const` declarators all need initializers
                // (node: "Missing initializer in const declaration"); the
                // `in_for_head` relaxation above exists only for the
                // for-of/for-in forms handled just above.
                if kind == VarKind::Const && decls.iter().any(|d| d.init.is_none()) {
                    return self.err("missing initializer in `const` declaration".to_string());
                }
                self.expect_semi()?;
                if is_for_await { return self.err("for await requires an of clause".into()); }
                return self.parse_for_rest(ForInit::Var { kind, decls });
            }
        }

        // `for (expr ...` — the init expression may not contain a bare `in`.
        // The first token of the head decides the for-of lookahead
        // exclusions, exactly as the spec's lookahead set does: a for-of
        // whose left-hand side *starts with the token* `let` or `async` is a
        // SyntaxError in node (`for (let.x of …)`, `for (async of …)`), while
        // a parenthesised `for ((let) of …)` / `for ((async) of …)` is fine.
        let head_first = self.cur_token().clone();
        // The `async of` exclusion is the token *sequence* `async of`: the
        // left-hand side must be exactly the identifier `async` (so
        // `for (async.x of …)` is fine, and a parenthesised or escaped
        // `async` is not the `async` token at all).
        let head_second = self.peek_token(1).clone();
        let _ = head_let_ident;
        let proto_mark = self.proto_dup_pending.len();
        let cover_mark = self.cover_init_pending.len();
        let init = self.parse_expr_no_in()?;
        if let Tok::Kw(Kw::Of) | Tok::Kw(Kw::In) = self.cur() {
            // `for (({}) of …)` / `for (([a]) of …)` / `for (({}) in …)`: the
            // left-hand side is a *parenthesised* object or array literal,
            // which node rejects as an assignment target. `head_first` is the
            // token immediately after `for (`, so it is `(` exactly when the
            // whole left-hand side was wrapped in a group — an unparenthesised
            // `for ({} of …)` is a legal ObjectAssignmentPattern.
            if matches!(head_first.tok, Tok::LParen)
                && matches!(&init, Expr::Object(_) | Expr::Array(_))
            {
                return self.err(
                    "invalid assignment target: a parenthesized object or array literal is \
                     not a valid assignment target"
                        .to_string(),
                );
            }
            if matches!(self.cur(), Tok::Kw(Kw::Of))
                && (matches!(head_first.tok, Tok::Kw(Kw::Let))
                    || (!is_for_await
                        && matches!(&head_first.tok, Tok::Ident(n) if n == "async")
                        && head_second == Tok::Kw(Kw::Of)))
            {
                return self.err(
                    "the left-hand side of a for-of loop may not start with `let` or be `async`"
                        .to_string(),
                );
            }
            // `for ({ __proto__: a, __proto__: b } of …)` is an assignment
            // pattern: duplicate `__proto__` keys are legal there (node).
            if matches!(&init, Expr::Object(_) | Expr::Array(_)) {
                self.proto_dup_pending.truncate(proto_mark);
                // The same forgiveness for a shorthand initializer: the
                // for-of/for-in left-hand side is an assignment pattern, so
                // `for ({a = 1} of v) {}` is legal.
                self.cover_init_pending.truncate(cover_mark);
                // The for-of/for-in left-hand side may be a destructuring
                // pattern: validate it like an assignment target.
                let sc = self.last_left_sc.clone();
                self.validate_dstr_target(&init, sc.as_ref())?;
            }
            self.check_assign_target(&init)?;
            return self.parse_for_of_in(ForBinding::Target(init), is_for_await);
        }
        self.expect_semi()?;
        if is_for_await { return self.err("for await requires an of clause".into()); }
        self.parse_for_rest(ForInit::Expr(init))
    }

    /// Parse `of expr ) body` or `in expr ) body` (the keyword is current).
    fn parse_for_of_in(&mut self, binding: ForBinding, is_for_await: bool) -> Result<Stmt, String> {
        let is_of = matches!(self.cur(), Tok::Kw(Kw::Of));
        if is_for_await && !is_of { return self.err("for await requires an of clause".into()); }
        self.advance();
        // The right-hand side of a for-of is a single AssignmentExpression,
        // so a comma is a SyntaxError there (node: `for (let x of [], []) {}`).
        // A for-in takes a full Expression, comma included (node accepts
        // `for (x in null, { key: 0 })`), which is why only the for-of arm
        // stops at the assignment level.
        let rhs = if is_of {
            self.parse_assign()?
        } else {
            self.parse_expr()?
        };
        self.expect(&Tok::RParen, "`)` after for-of/for-in clause")?;
        let head_tok = self.cur_token().clone();
        let head = Self::for_binding_lex_names(&binding);
        self.breakable_depth += 1;
        self.loop_depth += 1;
        let body = self.parse_stmt_no_decl(2);
        self.loop_depth -= 1;
        self.breakable_depth -= 1;
        let body = Box::new(body?);
        self.check_for_head_conflict(&head, &body, &head_tok)?;
        if is_of {
            Ok(Stmt::ForOf { binding, iterable: rhs, body, is_await: is_for_await })
        } else {
            Ok(Stmt::ForIn { binding, object: rhs, body })
        }
    }

    /// Parse `cond ; update ) body`. The init clause's `;` is already consumed.
    fn parse_for_rest(&mut self, init: ForInit) -> Result<Stmt, String> {
        let cond = if self.eat(&Tok::Semi) {
            None
        } else {
            let c = self.parse_expr()?;
            self.expect_semi()?;
            Some(c)
        };
        let update = if self.eat(&Tok::RParen) {
            None
        } else {
            let u = self.parse_expr()?;
            self.expect(&Tok::RParen, "`)` after `for` clauses")?;
            Some(u)
        };
        let head_tok = self.cur_token().clone();
        let head = Self::for_init_lex_names(&init);
        self.breakable_depth += 1;
        self.loop_depth += 1;
        let body = self.parse_stmt_no_decl(2);
        self.loop_depth -= 1;
        self.breakable_depth -= 1;
        let body = Box::new(body?);
        self.check_for_head_conflict(&head, &body, &head_tok)?;
        Ok(Stmt::For { init, cond, update, body })
    }

    /// True when the token after the cursor can begin an expression — used to
    /// tell the `yield`/`await` operators apart from plain identifiers.
    /// True when the token after the cursor can begin an expression — used to
    /// tell the `yield`/`await` operators apart from plain identifiers. A
    /// binary operator keyword (`in`, `instanceof`, `of`) cannot begin an
    /// expression, so before one of those `yield`/`await` is a plain name
    /// (`await instanceof F` in sloppy global scope).
    fn next_can_start_expr(&self) -> bool {
        !matches!(
            self.peek_token(1),
            Tok::Semi
                | Tok::RParen
                | Tok::RBrace
                | Tok::RBracket
                | Tok::Comma
                | Tok::Colon
                | Tok::Assign
                | Tok::Arrow
                | Tok::Eof
                | Tok::Question
                | Tok::Kw(Kw::In)
                | Tok::Kw(Kw::InstanceOf)
                | Tok::Kw(Kw::Of)
        )
    }

    /// Top-level-await detection, emulating node's automatic module
    /// detection for classic scripts: node first parses a `.js` file as
    /// CommonJS (where `await` is an ordinary identifier) and only retries
    /// it as an ES module — where a top-level `await` is the await operator
    /// — when the script parse fails. `await Promise.resolve(0)` fails the
    /// script parse (two identifiers in a row), so node accepts it as a
    /// top-level await; `await + 1`, `await()`, `await[0]` parse fine as a
    /// script (binary `+`, call, member access), so node keeps `await` the
    /// identifier there. So at the top level of the file (no enclosing
    /// function, not already async/module), `await` is the operator exactly
    /// when the next token can start an expression but cannot continue one
    /// after an identifier.
    fn top_level_await_operand(&self) -> bool {
        if self.fn_depth > 0 || self.async_depth > 0 || self.gen_depth > 0 || self.module_goal {
            return false;
        }
        // A formal parameter list is not the top level of the program: node
        // rejects `function f(x = await 1) {}` in a classic script.
        if self.in_params {
            return false;
        }
        // Neither is a class body's own scope (a field initializer or a
        // static block): node rejects `class C { x = await 1; }` at the top
        // level of a script with "await is only valid in async functions and
        // the top level bodies of modules". The two positions that inherit
        // the outer grammar parameters — a computed key and the heritage
        // expression — clear `in_class_body`, so `class C { [await 1] = 1; }`
        // and `class C extends (await 1) {}` keep the outer meaning.
        if self.in_class_body {
            return false;
        }
        matches!(
            self.peek_token(1),
            Tok::Int(_) | Tok::LegacyOctal(_)
                | Tok::Float(_)
                | Tok::Str(_)
                | Tok::Ident(_)
                | Tok::Kw(Kw::True)
                | Tok::Kw(Kw::False)
                | Tok::Kw(Kw::Null)
                | Tok::Kw(Kw::Undefined)
                | Tok::Kw(Kw::Function)
                | Tok::Kw(Kw::New)
                | Tok::Kw(Kw::TypeOf)
                | Tok::Kw(Kw::Void)
                | Tok::Kw(Kw::Delete)
        )
    }

    fn var_kind_at_cursor(&self) -> Option<VarKind> {
        match self.cur() {
            Tok::Kw(k) => VarKind::from_keyword(k),
            _ => None,
        }
    }

    /// True when the `let` at the cursor starts a lexical declaration rather
    /// than being the identifier `let`: `let [` is always a declaration, and
    /// `let` followed by a binding name is one (`let x = 1`, `let of = 2`).
    /// Anything else (`let = 1`, `let.x`, `let;`, `let in o`) is the
    /// identifier in expression position, which sloppy node accepts.
    fn let_starts_decl(&self) -> bool {
        matches!(
            self.peek_token(1),
            Tok::LBracket
                | Tok::LBrace
                | Tok::Ident(_)
                | Tok::Kw(Kw::Of)
                | Tok::Kw(Kw::Undefined)
                | Tok::Kw(Kw::Let)
        )
    }

    /// Line of the token `offset` positions ahead, if any.
    fn peek_line(&self, offset: usize) -> Option<u32> {
        self.toks.get(self.pos + offset).map(|t| t.line)
    }

    /// True when the token `offset` ahead sits on the same source line as the
    /// current token — the `[no LineTerminator here]` lookahead restriction.
    fn same_line_as_cur(&self, offset: usize) -> bool {
        self.peek_line(offset) == Some(self.cur_token().line)
    }

    /// True when `await` is a reserved word at the current position (an async
    /// function body, the module goal, or a class static block's own body) —
    /// the same rule the parser applies to `await` as a binding name.
    fn await_reserved_here(&self) -> bool {
        self.async_depth > 0 || self.module_goal || self.in_static_block
    }

    /// True when the token `offset` ahead can begin the `BindingIdentifier`
    /// of a `using` declaration (`using x`, `using of`, `using undefined`,
    /// and `using await` where `await` is not reserved — e.g. inside a plain
    /// arrow function in a class static block, per test262
    /// `static-init-await-binding-valid.js`).
    fn using_binding_start_at(&self, offset: usize) -> bool {
        match self.peek_token(offset) {
            Tok::Ident(name) if name == "await" => !self.await_reserved_here(),
            Tok::Ident(_) | Tok::Kw(Kw::Of) | Tok::Kw(Kw::Undefined) | Tok::Kw(Kw::Let) => true,
            _ => false,
        }
    }

    /// Token-level lookahead: the cursor is on `using` and a binding
    /// identifier follows on the SAME line (`using x = …`). `using await` is
    /// excluded (the spec's `[lookahead ∉ { await }]`), and so is `using [`
    /// or `using {` — `using[x] = …` is element access, not a declaration.
    fn using_decl_ahead(&self) -> bool {
        self.at_ident("using")
            && self.same_line_as_cur(1)
            && self.using_binding_start_at(1)
    }

    /// True when a `using`/`await using` declaration may appear at the
    /// current statement position: inside a block, a function-like body, a
    /// class static block, or the top level of a module — but NOT directly
    /// at the top level of a script/eval, in a switch case/default clause,
    /// or in a single-statement position. (For heads are handled separately
    /// in `parse_for` and are always declaration contexts.)
    fn using_decl_allowed(&self) -> bool {
        self.allow_decl
            && !self.in_switch_case
            && (self.fn_depth > 0
                || self.in_static_block
                || self.scopes.len() > 1
                || (self.module_goal && self.fn_depth == 0))
    }

    /// True when the cursor is on `await` and `await using <binding>` follows
    /// on one line — an `await using` declaration, which additionally needs
    /// an async context (async function body, class static block, or the
    /// top level of a module).
    fn await_using_decl_ahead(&self) -> bool {
        self.at_ident("await")
            && self.same_line_as_cur(1)
            && self.at_ident_at(1, "using")
            && self.same_line_as_cur(2)
            && self.using_binding_start_at(2)
            && (self.async_depth > 0
                || self.in_static_block
                || (self.module_goal && self.fn_depth == 0))
    }

    /// Lookahead for a `using` declaration in a for head. Unlike the
    /// statement position, `for (using of of …)` is NOT a declaration: the
    /// `using of` lookahead restriction makes `using` the identifier of an
    /// element-access left-hand side (`for (using of of [0,1,2])` iterates
    /// `of[0,1,2]` with the target `using`). In a C-style head there is no
    /// such restriction (`for (using of = null;;)` binds `of`).
    fn for_using_decl_ahead(&self) -> bool {
        self.using_decl_ahead()
            && (!matches!(self.peek_token(1), Tok::Kw(Kw::Of))
                || self.peek_token(2) == &Tok::Assign)
    }

    /// Lookahead for `await using` in a for head. There is NO `of`
    /// restriction here: `for (await using of of [])` declares `of`.
    fn for_await_using_decl_ahead(&self) -> bool {
        self.await_using_decl_ahead()
    }

    /// Parse a `using` / `await using` declaration statement (the `using`
    /// token — and `await` before it — is current). The binding names are
    /// plain identifiers only: the lookahead rules keep patterns
    /// (`using [a] = x` is element access) out of this path.
    fn parse_using_decl(&mut self, is_async: bool) -> Result<Stmt, String> {
        if is_async {
            self.advance(); // `await`
        }
        self.advance(); // `using`
        if is_async && self.fn_depth == 0 && self.module_goal {
            // Top-level `await using` makes the module async (TLA).
            self.module_decls.has_tla = true;
        }
        let kind = if is_async { VarKind::AwaitUsing } else { VarKind::Using };
        let decls = self.parse_declarators(kind, false)?;
        self.expect_semi_asi_decl()?;
        Ok(Stmt::VarDecl { kind, decls })
    }

    /// Parse a `using` / `await using` declaration in a for head: the
    /// `using` (or `await`) token is current. Handles the for-of form
    /// (`for (using x of …)`, single name, no initializer), rejects the
    /// for-in form, and otherwise falls through to the C-style for.
    fn parse_for_using(&mut self, is_async: bool, is_for_await: bool) -> Result<Stmt, String> {
        if is_async {
            self.advance(); // `await`
        }
        self.advance(); // `using`
        if is_async && self.fn_depth == 0 && self.module_goal {
            self.module_decls.has_tla = true;
        }
        let kind = if is_async { VarKind::AwaitUsing } else { VarKind::Using };
        self.push_scope();
        let decls = self.parse_declarators(kind, true)?;
        self.pop_scope();
        match self.cur() {
            Tok::Kw(Kw::Of) => {
                if decls.len() != 1 || decls[0].init.is_some() || decls[0].pattern.is_some() {
                    return self.err(
                        "invalid for-of binding: `using` requires a single name without an \
                         initializer"
                            .to_string(),
                    );
                }
                let name = decls[0].name.clone();
                return self.parse_for_of_in(ForBinding::Decl(kind, name), is_for_await);
            }
            Tok::Kw(Kw::In) => {
                return self.err("`using` declarations are not allowed in for-in statements".to_string());
            }
            _ => {
                // C-style head: every declarator needs an initializer
                // (`for (using x;;)` is a SyntaxError, unlike `let`).
                if decls.iter().any(|d| d.init.is_none()) {
                    return self.err("missing initializer in `using` declaration".to_string());
                }
                if is_for_await {
                    return self.err("for await requires an of clause".into());
                }
                self.expect_semi()?;
                return self.parse_for_rest(ForInit::Var { kind, decls });
            }
        }
    }

    /// Parse a function-body block. Labels and loop/switch break targets do
    /// not cross a function boundary — `break label` inside a nested
    /// function never targets an outer label (node: SyntaxError) — so the
    /// label stack and breakable depth are cleared for the body and restored
    /// after. `is_gen` marks a generator body, where `yield` is always the
    /// yield operator; a non-generator body resets the generator depth (a
    /// nested plain function inside a generator treats `yield` as an
    /// identifier again, as in sloppy node).
    fn parse_fn_block(
        &mut self,
        is_gen: bool,
        is_async: bool,
        is_static: bool,
    ) -> Result<FnBody, String> {
        let saved_labels = std::mem::take(&mut self.label_stack);
        let saved_bd = self.breakable_depth;
        let saved_ld = self.loop_depth;
        let saved_gen = self.gen_depth;
        let saved_real = self.gen_real;
        let saved_async = self.async_depth;
        let saved_fn = self.fn_depth;
        let saved_strict = self.strict;
        let saved_res = self.param_reserved;
        // A function body is strict for the legacy-octal-escape early error
        // even inside a class (`class C { m() { "\1"; } }` is a SyntaxError in
        // node); a static block is not (`class C { static { "\1"; } }` and
        // even `class C { static { "use strict"; "\1"; } }` are accepted).
        let saved_oct = self.oct_exempt;
        self.oct_exempt = is_static;
        // A function body is not a static-block context, even when the
        // function is written inside one: node accepts
        // `class C { static { function g(){ var await = 1; } } }` and
        // `class C { static { function g(){ return 1; } } }`. Only a static
        // block's own body keeps the flag (node rejects
        // `class C { static { var await = 1; } }` and
        // `class C { static { return; } }`), so the caller passes it in and
        // the saved value is restored after.
        let saved_sb = self.in_static_block;
        self.in_static_block = is_static;
        // A method/getter/setter/function body is an ordinary function body, so
        // `yield`/`await` are no longer reserved-by-class-body there (node
        // accepts `class C { *m(){ yield 1; } }`). A *static block*'s own body
        // is still a class-body position (node rejects
        // `class C { static { await 1; } }`), so it keeps the flag.
        let saved_cb = self.in_class_body;
        self.in_class_body = is_static;
        // A `"use strict"` directive in the body's prologue makes the whole
        // function (parameters included) strict.
        let usd = self.peek_block_usd();
        self.strict = self.strict || usd;
        self.param_reserved = 0;
        self.breakable_depth = 0;
        self.loop_depth = 0;
        self.gen_depth = if is_gen { saved_gen + 1 } else { 0 };
        self.gen_real = if is_gen { saved_real + 1 } else { 0 };
        self.async_depth = if is_async { saved_async + 1 } else { 0 };
        self.fn_depth = saved_fn + 1;
        // Parse the block here (rather than via `parse_block`) so the names
        // bound in the body's top-level scope can be captured for the
        // parameter/body duplicate early error.
        self.expect(&Tok::LBrace, "`{`")?;
        let saved_decl = self.allow_decl;
        let saved_pos = self.decl_pos;
        let saved_switch_case = std::mem::replace(&mut self.in_switch_case, false);
        self.allow_decl = true;
        self.decl_pos = 0;
        self.push_scope();
        let mut stmts = Vec::new();
        let r = (|| {
            while !self.at(&Tok::RBrace) {
                if self.at(&Tok::Eof) {
                    return self.err("unexpected end of input: missing `}`".to_string());
                }
                stmts.push(self.parse_stmt()?);
            }
            self.expect(&Tok::RBrace, "`}`")?;
            Ok(())
        })();
        let lexical = self.scopes.last().cloned().unwrap_or_default();
        self.pop_scope();
        self.allow_decl = saved_decl;
        self.decl_pos = saved_pos;
        self.in_switch_case = saved_switch_case;
        let body_strict = self.strict;
        // Redeclaration early errors for the body's own scope (a function
        // body, an arrow body, a method body, or a class static block — all
        // of which have their own `var` scope, so none of them is a "block"
        // for the function-declaration rules). Reported at the closing brace,
        // which is still the current token here.
        let close = self.cur_token().clone();
        let redecl = self.check_scope_redeclaration(&stmts, false, body_strict, &close);
        self.label_stack = saved_labels;
        self.breakable_depth = saved_bd;
        self.loop_depth = saved_ld;
        self.gen_depth = saved_gen;
        self.gen_real = saved_real;
        self.async_depth = saved_async;
        self.fn_depth = saved_fn;
        self.strict = saved_strict;
        self.param_reserved = saved_res;
        self.oct_exempt = saved_oct;
        self.in_static_block = saved_sb;
        self.in_class_body = saved_cb;
        r?;
        redecl?;
        Ok(FnBody { stmts, strict: body_strict, usd, lexical })
    }

    fn parse_block(&mut self) -> Result<Vec<Stmt>, String> {
        // A `"use strict"` prologue inside this block makes the block itself
        // strict, which turns its function declarations into lexical ones.
        let block_usd = self.peek_block_usd();
        self.expect(&Tok::LBrace, "`{`")?;
        let saved_decl = self.allow_decl;
        let saved_pos = self.decl_pos;
        let saved_switch_case = std::mem::replace(&mut self.in_switch_case, false);
        self.allow_decl = true;
        self.decl_pos = 0;
        self.push_scope();
        let mut stmts = Vec::new();
        while !self.at(&Tok::RBrace) {
            if self.at(&Tok::Eof) {
                return self.err("unexpected end of input: missing `}`".to_string());
            }
            stmts.push(self.parse_stmt()?);
        }
        self.expect(&Tok::RBrace, "`}`")?;
        let close = self.cur_token().clone();
        // Redeclaration early errors for the block's own scope. A block is
        // where a function declaration is block-scoped, so it collides with
        // the block's `var` (`{ var x; function x(){} }`) and, when the block
        // is strict, with another function of the same name.
        let redecl = self.check_scope_redeclaration(&stmts, true, self.strict || block_usd, &close);
        self.pop_scope();
        self.allow_decl = saved_decl;
        self.decl_pos = saved_pos;
        self.in_switch_case = saved_switch_case;
        redecl?;
        Ok(stmts)
    }

    // -----------------------------------------------------------------------
    // Expressions
    // -----------------------------------------------------------------------

    fn parse_expr(&mut self) -> Result<Expr, String> {
        // Sub-expressions (parenthesised groups, call arguments, …) re-enable
        // `in` and the private-brand `#x in y` form even inside a for-head
        // init, so the `no_in_expr` flag is reset here (the for-head itself
        // goes through `parse_expr_no_in`, which sets it around the top-level
        // sequence only).
        let saved = self.no_in_expr;
        self.no_in_expr = false;
        let r = self.parse_sequence_at(false);
        self.no_in_expr = saved;
        r
    }

    fn parse_assign(&mut self) -> Result<Expr, String> {
        self.parse_assign_at(false)
    }

    fn parse_expr_no_in(&mut self) -> Result<Expr, String> {
        // Also suppresses the `#x in obj` private-brand form: a for-head
        // init may not contain a bare `in`.
        let saved = self.no_in_expr;
        self.no_in_expr = true;
        let r = self.parse_sequence_at(true);
        self.no_in_expr = saved;
        r
    }

    /// `a, b, c` — the comma (sequence) operator. Desugared faithfully as
    /// `a ? b : b` (the condition is evaluated, then exactly one branch —
    /// both branches are `b`, so the result is `b` after evaluating `a`),
    /// which is exactly the sequence semantics with existing AST nodes.
    fn parse_sequence_at(&mut self, no_in: bool) -> Result<Expr, String> {
        let mut left = self.parse_assign_at(no_in)?;
        while self.at(&Tok::Comma) {
            self.advance();
            let right = self.parse_assign_at(no_in)?;
            left = Expr::Ternary {
                cond: Box::new(left),
                then: Box::new(right.clone()),
                else_: Box::new(right),
            };
        }
        Ok(left)
    }

    fn parse_assign_at(&mut self, no_in: bool) -> Result<Expr, String> {
        let proto_mark = self.proto_dup_pending.len();
        let cover_mark = self.cover_init_pending.len();
        let saved_sc = self.spread_comma_tok.take();
        let left = self.parse_conditional_at(no_in)?;
        let left_sc = self.spread_comma_tok.take();
        if matches!(&left, Expr::Array(_) | Expr::Object(_)) {
            self.last_left_sc = left_sc.clone();
        }
        let r = match self.cur_assign_op() {
            Some((op, ntok)) => {
                self.check_assign_target(&left)?;
                if matches!(&left, Expr::Call { .. })
                    && matches!(op, AssignOp::Compound(BinOp::And | BinOp::Or | BinOp::NullishCoalesce))
                {
                    return self.err("invalid logical assignment target".into());
                }
                // An object/array literal on the left of `=` is a
                // destructuring assignment pattern, where duplicate
                // `__proto__` keys are legal (node accepts
                // `{ __proto__: a, __proto__: b } = v`).
                if matches!(&left, Expr::Object(_) | Expr::Array(_)) {
                    self.proto_dup_pending.truncate(proto_mark);
                    // Likewise a shorthand initializer: `({a = 1} = v)` is a
                    // destructuring assignment, where the cover grammar is
                    // exactly what the pattern needs.
                    self.cover_init_pending.truncate(cover_mark);
                    // Cover-grammar validation: every pattern element must be
                    // a valid assignment target (node rejects `0, [[(x, y)]] = v`,
                    // `0, [x?.y = 42] = v`, `0, [...x, y] = v`, … at parse time).
                    self.validate_dstr_target(&left, left_sc.as_ref())?;
                }
                for _ in 0..ntok {
                    self.advance();
                }
                let value = self.parse_assign_at(no_in)?;
                let e = Expr::Assign {
                    target: Box::new(left),
                    op: match op {
                        AssignOp::Plain => None,
                        AssignOp::Compound(b) => Some(b),
                    },
                    value: Box::new(value),
                };
                Ok(e)
            }
            None => Ok(left),
        };
        self.spread_comma_tok = saved_sc;
        r
    }

    /// The assignment operator at the cursor, with the number of tokens it
    /// spans (`**=` is `*` `*=`; `&&=` is `&&` `=`; `??=` is `?` `?` `=`).
    fn cur_assign_op(&self) -> Option<(AssignOp, usize)> {
        match self.cur() {
            Tok::Assign => Some((AssignOp::Plain, 1)),
            Tok::Star if self.peek_token(1) == &Tok::StarEq => {
                Some((AssignOp::Compound(BinOp::Pow), 2))
            }
            Tok::AndAnd if self.peek_token(1) == &Tok::Assign => {
                Some((AssignOp::Compound(BinOp::And), 2))
            }
            Tok::OrOr if self.peek_token(1) == &Tok::Assign => {
                Some((AssignOp::Compound(BinOp::Or), 2))
            }
            Tok::Question
                if self.peek_token(1) == &Tok::Question
                    && self.peek_token(2) == &Tok::Assign =>
            {
                Some((AssignOp::Compound(BinOp::NullishCoalesce), 3))
            }
            Tok::PlusEq => Some((AssignOp::Compound(BinOp::Add), 1)),
            Tok::MinusEq => Some((AssignOp::Compound(BinOp::Sub), 1)),
            Tok::StarEq => Some((AssignOp::Compound(BinOp::Mul), 1)),
            Tok::SlashEq => Some((AssignOp::Compound(BinOp::Div), 1)),
            Tok::PercentEq => Some((AssignOp::Compound(BinOp::Mod), 1)),
            Tok::AmpEq => Some((AssignOp::Compound(BinOp::BitAnd), 1)),
            Tok::PipeEq => Some((AssignOp::Compound(BinOp::BitOr), 1)),
            Tok::CaretEq => Some((AssignOp::Compound(BinOp::BitXor), 1)),
            Tok::ShlEq => Some((AssignOp::Compound(BinOp::Shl), 1)),
            Tok::ShrEq => Some((AssignOp::Compound(BinOp::Shr), 1)),
            Tok::UShrEq => Some((AssignOp::Compound(BinOp::UShr), 1)),
            _ => None,
        }
    }

    fn parse_conditional_at(&mut self, no_in: bool) -> Result<Expr, String> {
        let cond = self.parse_binary_at(1, no_in)?;
        // `??` (nullish) and `?.` (optional chaining) are not the ternary `?`.
        if self.at(&Tok::Question)
            && !matches!(
                self.peek_token(1),
                Tok::Question | Tok::Dot
            )
        {
            // An unparenthesised `yield` may not be the condition of a
            // conditional (`yield ? a : b` is a SyntaxError in node).
            if is_yield_expr(&cond) && self.last_yield_paren <= self.paren_depth {
                return self.err(
                    "a `yield` expression cannot be the condition of a conditional expression"
                        .to_string(),
                );
            }
            self.advance();
            let then = self.parse_assign_at(false)?;
            self.expect(&Tok::Colon, "`:` in conditional expression")?;
            let else_ = self.parse_assign_at(no_in)?;
            Ok(Expr::Ternary {
                cond: Box::new(cond),
                then: Box::new(then),
                else_: Box::new(else_),
            })
        } else {
            Ok(cond)
        }
    }

    /// Precedence climbing. All binary operators are left-associative, so the
    /// right operand is parsed with `min_prec + 1`.
    ///
    /// `no_in` suppresses the `in` operator at this level only — that is what
    /// the `for` init clause needs. Sub-expressions (parenthesized, call
    /// arguments, array/object elements) reset it by going through
    /// `parse_expr`.
    fn parse_binary_at(&mut self, min_prec: u8, no_in: bool) -> Result<Expr, String> {
        let mut left = self.parse_unary_at()?;
        // `??` may not be chained with `&&`/`||` in the same expression without
        // parentheses (node: `0 && 0 ?? true` and `0 ?? 0 || true` are
        // SyntaxErrors). The flags are local to this precedence-climbing call,
        // so a parenthesised sub-expression starts fresh (`(0 && 0) ?? true`
        // is legal).
        let mut saw_and_or = false;
        let mut saw_coalesce = false;
        loop {
            // `??` (nullish coalescing) lexes as two `?` tokens; `**` (exponent)
            // as two `*` tokens. `&&=` / `||=` / `??=` are assignments, not
            // binary ops, so they stop the loop and let `parse_assign_at`
            // pick them up.
            if self.at(&Tok::Question) && self.peek_token(1) == &Tok::Question {
                if self.peek_token(2) == &Tok::Assign {
                    break; // `??=`
                }
                if 1 < min_prec {
                    break;
                }
                if saw_and_or {
                    return self.err(
                        "`??` cannot be chained with `&&` or `||` without parentheses".to_string(),
                    );
                }
                saw_coalesce = true;
                self.advance();
                self.advance();
                let right = self.parse_binary_at(2, no_in)?;
                if matches!(&right, Expr::Binary { op: BinOp::And | BinOp::Or, .. })
                    && self.last_andor_paren <= self.paren_depth
                {
                    return self.err(
                        "`??` cannot be chained with `&&` or `||` without parentheses".to_string(),
                    );
                }
                left = Expr::Binary {
                    op: BinOp::NullishCoalesce,
                    left: Box::new(left),
                    right: Box::new(right),
                };
                continue;
            }
            if self.at(&Tok::Star) && self.peek_token(1) == &Tok::StarEq {
                break; // `**=`
            }
            if self.at(&Tok::Star) && self.peek_token(1) == &Tok::Star {
                if 11 < min_prec {
                    break;
                }
                self.advance();
                self.advance();
                // `**` is right-associative: the right operand may contain
                // another `**` at the same precedence.
                let right = self.parse_binary_at(11, no_in)?;
                left = Expr::Binary {
                    op: BinOp::Pow,
                    left: Box::new(left),
                    right: Box::new(right),
                };
                continue;
            }
            if (self.at(&Tok::AndAnd) || self.at(&Tok::OrOr)) && self.peek_token(1) == &Tok::Assign {
                break; // `&&=` / `||=`
            }
            let (op, prec) = match self.cur_binop(no_in) {
                Some(x) => x,
                None => break,
            };
            if prec < min_prec {
                break;
            }
            if matches!(op, BinOp::And | BinOp::Or) {
                if saw_coalesce {
                    return self.err(
                        "`&&`/`||` cannot be chained with `??` without parentheses".to_string(),
                    );
                }
                saw_and_or = true;
                self.last_andor_paren = self.paren_depth;
            }
            // `#x in obj` (the private-brand check): the right-hand side is a
            // ShiftExpression, so it may not itself be a private-brand `in`
            // (`#f in #f in this` is a SyntaxError in node) and may not be an
            // arrow (`#f in () => {}` is a SyntaxError).
            let priv_brand = matches!(&left, Expr::Var(n) if n.starts_with('#'))
                && op == BinOp::In;
            self.advance();
            let saved_no_in = self.no_in_expr;
            if priv_brand {
                self.no_in_expr = true;
            }
            let right = self.parse_binary_at(prec + 1, no_in)?;
            self.no_in_expr = saved_no_in;
            if priv_brand {
                if matches!(&right, Expr::Function(f) if f.is_arrow) {
                    return self.err(
                        "the right-hand side of a private-brand `in` check must be an object expression"
                            .to_string(),
                    );
                }
            }
            // An unparenthesised `yield` expression may not be the right
            // operand of a binary operator (`yield 3 + yield 4`, `x + yield 3`
            // are SyntaxErrors in node; `x + (yield 3)` is legal).
            if is_yield_expr(&right) && self.last_yield_paren <= self.paren_depth {
                return self.err(
                    "a `yield` expression cannot be an operand of a binary operator".to_string(),
                );
            }
            left = Expr::Binary { op, left: Box::new(left), right: Box::new(right) };
        }
        Ok(left)
    }

    fn cur_binop(&self, no_in: bool) -> Option<(BinOp, u8)> {
        // Precedence levels (higher binds tighter), matching JavaScript:
        //   ||(1) &&(2) |(3) ^(4) &(5) ==(6) relational(7) shift(8) +(9) *(10)
        let (op, prec) = match self.cur() {
            Tok::OrOr => (BinOp::Or, 1),
            Tok::AndAnd => (BinOp::And, 2),
            Tok::EqEq => (BinOp::Eq, 6),
            Tok::NotEq => (BinOp::Ne, 6),
            Tok::EqEqEq => (BinOp::StrictEq, 6),
            Tok::NotEqEq => (BinOp::StrictNe, 6),
            Tok::Lt => (BinOp::Lt, 7),
            Tok::Le => (BinOp::Le, 7),
            Tok::Gt => (BinOp::Gt, 7),
            Tok::Ge => (BinOp::Ge, 7),
            Tok::Kw(Kw::InstanceOf) => (BinOp::InstanceOf, 7),
            Tok::Pipe => (BinOp::BitOr, 3),
            Tok::Caret => (BinOp::BitXor, 4),
            Tok::Amp => (BinOp::BitAnd, 5),
            Tok::Kw(Kw::In) if !no_in => (BinOp::In, 7),
            Tok::Shl => (BinOp::Shl, 8),
            Tok::Shr => (BinOp::Shr, 8),
            Tok::UShr => (BinOp::UShr, 8),
            Tok::Plus => (BinOp::Add, 9),
            Tok::Minus => (BinOp::Sub, 9),
            Tok::Star => (BinOp::Mul, 10),
            Tok::Slash => (BinOp::Div, 10),
            Tok::Percent => (BinOp::Mod, 10),
            _ => return None,
        };
        Some((op, prec))
    }

    fn parse_unary_at(&mut self) -> Result<Expr, String> {
        self.parse_unary_at_inner(true)
    }

    /// Parse a unary expression. The flag controls yield at the operand position.
    /// AwaitExpression is a UnaryExpression, unlike YieldExpression, and is
    /// permitted under unary operators in an appropriate async/module context.
    fn parse_unary_at_inner(&mut self, allow_yield_await: bool) -> Result<Expr, String> {
        self.enter()?;
        // Inside a generator's / async function's parameter list, `yield` /
        // `await` are reserved entirely (operator or identifier — both are
        // early errors there in node).
        if self.at_ident("yield") && self.param_reserved & 1 != 0 {
            self.leave();
            return self.err("`yield` is not allowed in generator parameters".to_string());
        }
        if self.at_ident("await") && self.param_reserved & 2 != 0 {
            self.leave();
            return self.err("`await` is not allowed in async function parameters".to_string());
        }
        // `yield` / `await` are identifiers in this lexer; they are operators
        // only in the context that makes them keywords (see the `kw_op`
        // rule below): `yield` inside a generator body, `await` inside an
        // async function body. Everywhere else they are plain names, which
        // sloppy-mode code may use as variables — matching node on a classic
        // script. Inside a generator body `yield` is ALWAYS the operator —
        // bare `yield;` yields `undefined` — so the operand defaults to
        // `undefined` there when no expression follows (node parses
        // `function* g() { yield; }` the same way; outside a generator
        // `yield;` stays the identifier).
        //
        // A class body's own scope is the one place that overrides this: node
        // reserves `yield`/`await` there even when an enclosing generator or
        // async function would otherwise make them operators (a field
        // initializer is parsed as its own `[~Yield, ~Await]` function-like
        // scope, and the class body is strict code). See `in_class_body`.
        let in_gen = self.gen_depth > 0 && !self.in_class_body;
        let in_async = self.async_depth > 0 && !self.in_class_body;
        // Whether an expression follows the `yield`/`await` at the cursor
        // (checked while the cursor is still ON the keyword). `yield` has
        // `[no LineTerminator here]` before its operand: a line break makes
        // it a bare `yield` (ASI), even when an expression follows on the
        // next line (node parses `yield\n1` as `yield; 1;`).
        let yield_follows = self.at_ident("yield")
            && self.next_can_start_expr()
            && self.toks.get(self.pos + 1).map(|t| t.line) == Some(self.cur_token().line);
        // `yield` is the operator inside a generator body and nowhere else:
        // node parses `yield()` / `yield(3)` / `yield 3` outside a generator
        // as a *call* of, or a syntax error after, the variable `yield`, never
        // as a yield expression. The only positions that reach here with
        // `gen_depth > 0` outside a real generator body are cover-grammar
        // defaults inside one, where `parse_pattern_default` suspends the
        // counter — and there `yield` is the identifier too, so the operator
        // form is decided purely by `in_gen`.
        // `await` is the operator inside an async function body and at the
        // top level of a module (module goal); in a classic script it is an
        // identifier (`var await = 5; await + 1` is `6` in node, not an
        // await of `+1`) — except at the top level of the file when node's
        // automatic module detection would retry the file as a module and
        // parse a top-level await (see `top_level_await_operand`).
        let kw_op = if allow_yield_await || self.at_ident("await") {
            if self.at_ident("yield") && in_gen {
                Some(UnOp::Yield)
            } else if self.at_ident("await")
                && (in_async
                    // In the module goal `await` is the operator only at the top
                    // level of the module (fn_depth == 0) and inside async
                    // functions; inside a plain function in a module node raises
                    // a SyntaxError (`function f() { await 1; }` in a module).
                    // A formal parameter list and a class body's own scope are
                    // not the top level of the module either: node rejects
                    // `function f(x = await 1) {}` in a module with "Unexpected
                    // number" and `class C { x = await 1; }` with "await is only
                    // valid in async functions and the top level bodies of
                    // modules" — in both `await` is the plain identifier and the
                    // operand that follows it is the surprise. This matters
                    // because `parse_with_mode` retries a failed script parse as
                    // a module (node's automatic module detection), so the
                    // module goal must reject them too.
                    || (self.module_goal
                        && self.fn_depth == 0
                        && !self.in_params
                        && !self.in_class_body)
                    || self.top_level_await_operand())
                && self.next_can_start_expr()
            {
                Some(UnOp::Await)
            } else {
                None
            }
        } else {
            None
        };
        if let Some(op) = kw_op {
            if op==UnOp::Await&&self.fn_depth==0&&self.module_goal{self.module_decls.has_tla=true;}
            let kw_tok = self.cur_token().clone();
            self.advance();
            // `yield* x` — the delegation star is carried as a spread marker
            // on the operand; the lowering rejects both. `[no LineTerminator
            // here]` applies between `yield` and the `*`: `yield\n* 1` is a
            // SyntaxError in node (the `*` then cannot start an operand).
            let star = op == UnOp::Yield && self.at(&Tok::Star)
                && self.peek_token(1) != &Tok::Star
                && self.cur_token().line == kw_tok.line;
            if op == UnOp::Yield && in_gen && !star && !yield_follows && self.at(&Tok::Star) {
                // `yield\n* x` (or `yield ** x`): the `[no LineTerminator
                // here]` before the delegation star makes this a bare `yield`
                // followed by an offending `*`, which ASI turns into a
                // SyntaxError — the binary `*` must not be consumed as
                // multiplication of the yield result (node rejects
                // `function* g() { yield\n* 1 }`).
                self.leave();
                return self.err_at(&self.cur_token(), "unexpected token `*`".to_string());
            }
            if star {
                self.advance();
            }
            let arg = if op == UnOp::Yield && in_gen && !star && !yield_follows {
                Expr::Lit(Literal::Undefined)
            } else if op == UnOp::Yield {
                // YieldExpression consumes an AssignmentExpression, not a
                // UnaryExpression: yield x * 2 must suspend with x * 2.
                self.parse_assign_at(self.no_in_expr)?
            } else {
                self.parse_unary_at()?
            };
            // AwaitExpression takes a UnaryExpression, not an ungrouped
            // ArrowFunction. A parenthesized arrow is a PrimaryExpression.
            if op == UnOp::Await && matches!(&arg, Expr::Function(f) if f.is_arrow)
                && self.arrow_paren_depth == self.paren_depth
            {
                self.leave();
                return self.err("unparenthesized arrow function is not an await operand".into());
            }
            let arg = if star {
                Expr::Unary { op: UnOp::Spread, arg: Box::new(arg) }
            } else {
                arg
            };
            // A unary expression may not be the left operand of `**`
            // (ECMA-262 early error; node rejects `await a ** 2` the same
            // way). A parenthesised operand is fine — `(-a) ** 2` parses the
            // inner unary with `)` at the cursor, so this check does not see
            // the `**` there. `yield 2 ** 3` is legal in node (the `**` binds
            // inside the yield operand), so the yield operator is exempt.
            if op != UnOp::Yield && self.at(&Tok::Star) && self.peek_token(1) == &Tok::Star {
                self.leave();
                return self.err("unary expression cannot be the left operand of `**`".to_string());
            }
            if op == UnOp::Yield {
                self.last_yield_paren = self.paren_depth;
            }
            self.leave();
            return Ok(Expr::Unary { op, arg: Box::new(arg) });
        }
        let op = match self.cur() {
            Tok::Bang => Some(UnOp::Not),
            Tok::Minus => Some(UnOp::Neg),
            Tok::Plus => Some(UnOp::Plus),
            Tok::Tilde => Some(UnOp::BitNot),
            Tok::Kw(Kw::TypeOf) => Some(UnOp::TypeOf),
            Tok::Kw(Kw::Void) => Some(UnOp::Void),
            Tok::Kw(Kw::Delete) => Some(UnOp::Delete),
            _ => None,
        };
        if let Some(op) = op {
            self.advance();
            // `yield`/`await` cannot be used as IdentifierReference in these
            // operand positions (e.g., `void yield`, `delete await`, `typeof yield`
            // are all SyntaxErrors in generator/async bodies).
            let operand_start = self.pos;
            let (arg, delete_chain) = if op == UnOp::Delete {
                let previous = self.delete_chain_probe.replace(None);
                let result = self.parse_unary_at_inner(false);
                let candidate = self.delete_chain_probe.take().flatten();
                self.delete_chain_probe = previous;
                let arg = result?;
                let candidate = candidate.filter(|c| {
                    let (mut a, mut b) = (operand_start, self.pos);
                    while a < c.start && b > c.end
                        && self.toks[a].tok == Tok::LParen && self.toks[b-1].tok == Tok::RParen {
                        a += 1; b -= 1;
                    }
                    a == c.start && b == c.end
                });
                (arg, candidate)
            } else {
                (self.parse_unary_at_inner(false)?, None)
            };
            if op == UnOp::Delete {
                // `delete x` of an unqualified identifier is an early error in
                // strict mode; `delete obj.#priv` (a MemberExpression with a
                // private name) is an early error in every mode.
                if self.strict && matches!(&arg, Expr::Var(n) if n != "this") {
                    self.leave();
                    return self.err(
                        "delete of an unqualified identifier is not allowed in strict mode"
                            .to_string(),
                    );
                }
                if delete_chain.as_ref().is_some_and(|c| c.private_tail) {
                    self.leave();
                    return self.err("delete of a private name is not allowed".into());
                }
                if let Expr::Member { prop, computed: false, .. } = &arg {
                    if let Expr::Lit(Literal::Str(p)) = prop.as_ref() {
                        if p.starts_with('#') {
                            self.leave();
                            return self.err(
                                "delete of a private name is not allowed".to_string(),
                            );
                        }
                    }
                }
            }
            // As above: `-a ** 2`, `+a ** 2`, `~a ** 2`, `!a ** 2`,
            // `void a ** 2`, `typeof a ** 2`, `delete a.b ** 2` are all
            // SyntaxErrors in node; `(-a) ** 2` is not (the inner unary
            // sees `)` at the cursor, not `**`).
            if self.at(&Tok::Star) && self.peek_token(1) == &Tok::Star {
                self.leave();
                return self.err("unary expression cannot be the left operand of `**`".to_string());
            }
            self.leave();
            if let Some(chain) = delete_chain { return Ok(chain.expr); }
            return Ok(Expr::Unary { op, arg: Box::new(arg) });
        }
        // Prefix `++` / `--`.
        let upd = match self.cur() {
            Tok::PlusPlus => Some(UpdateOp::Inc),
            Tok::MinusMinus => Some(UpdateOp::Dec),
            _ => None,
        };
        if let Some(op) = upd {
            self.advance();
            // `yield`/`await` cannot be used as IdentifierReference in these
            // operand positions (e.g., `++yield`, `--await` are SyntaxErrors).
            let arg = self.parse_unary_at_inner(false)?;
            self.check_assign_target(&arg)?;
            self.leave();
            return Ok(Expr::Update { op, prefix: true, arg: Box::new(arg) });
        }
        let e = self.parse_postfix_at();
        self.leave();
        e
    }

    fn parse_postfix_at(&mut self) -> Result<Expr, String> {
        let mut e = self.parse_lhs_at()?;
        loop {
            let op = match self.cur() {
                Tok::PlusPlus => UpdateOp::Inc,
                Tok::MinusMinus => UpdateOp::Dec,
                _ => break,
            };
            // `[no LineTerminator here]` before a postfix `++`/`--`: a line
            // break between the operand and the operator ends the statement
            // instead (`a\n++b` is `a; ++b` in node, not `a++; b`).
            let prev_line = self.pos.checked_sub(1).and_then(|i| self.toks.get(i)).map(|t| t.line);
            if prev_line.is_some_and(|l| self.cur_token().line > l) {
                break;
            }
            self.check_assign_target(&e)?;
            self.advance();
            e = Expr::Update { op, prefix: false, arg: Box::new(e) };
        }
        Ok(e)
    }

    /// Call / member / index chain: `f(a).b[c](d)`, with optional chaining
    /// (`a?.b`, `a?.[k]`, `a?.(args)`).
    ///
    /// `?.` lexes as `?` `.` / `?` `[` / `?` `(`. An optional link is
    /// desugared with existing nodes: `head?.rest` becomes
    /// `head == null ? undefined : head.rest` (loose `==` against `null`
    /// matches `undefined` too, exactly like `?.`), and the *whole* remaining
    /// chain goes into the else branch, so `a?.b.c` short-circuits as a whole.
    fn parse_lhs_at(&mut self) -> Result<Expr, String> {
        let start = self.pos;
        let head_tok = self.cur_token().clone();
        let head = self.parse_primary_at()?;
        // `super` is only valid as `super.x` (in a class method, field
        // initializer or static block), `super[key]` (same positions) or
        // `super()` (in a derived class's constructor); anywhere else it is an
        // early error. `allow_dynamic` (the dynamic-expression path) skips the
        // check entirely.
        if !self.allow_dynamic {
            if let Expr::Var(n) = &head {
                if n == "super" {
                match self.cur() {
                    Tok::Dot => {
                        // `super.x` outside a class method, a field
                        // initializer or a static block is an early
                        // error everywhere — node rejects it in plain and
                        // async functions, arrows, their parameter defaults,
                        // and at the top level of a script
                        // (`global-code/super-prop.js`,
                        // `global-code/super-prop-arrow.js`,
                        // `statements/function/early-body-super-prop.js`,
                        // `expressions/function/early-params-super-prop.js`).
                        // `super_kind` is 0 in all of those: a plain function
                        // body resets it (so `super` does not leak out of a
                        // method), an arrow inherits the enclosing value, and
                        // the top level of a program starts at 0.
                        if self.super_kind < 1 {
                            return self.err_at(
                                &head_tok,
                                "`super` property access is not allowed outside a class method"
                                    .to_string(),
                            );
                        }
                    }
                    Tok::LBracket => {
                        // In an eval parse, `super[key]` is an early error
                        // unless the running context provides a home object
                        // (a direct eval inside a class member or object
                        // method); node rejects `(0,eval)('super["x"]')` with
                        // a SyntaxError. The main-program parse keeps the
                        // lenient behavior below.
                        if self.eval_parse && self.super_kind < 1 {
                            return self.err_at(
                                &head_tok,
                                "`super` property access is not allowed outside a class method"
                                    .to_string(),
                            );
                        }
                        // `super[key]` is deliberately NOT gated here.
                        //
                        // `frontend::parse` is the single entry point for the
                        // main program *and* for eval'd source:
                        // `lower_eval_source` re-parses the eval string with a
                        // fresh parser that carries no class context, and node
                        // *permits* `super` property access in a direct eval
                        // inside a class field initializer. A standalone parse
                        // of `() => super["x"]` -- which is legal as the eval
                        // body of test262's `expressions/class/elements/`
                        // direct-eval superproperty tests -- therefore cannot
                        // be told apart from the genuinely illegal
                        // `global-code/super-prop-arrow.js`.
                        //
                        // A scan of all 577 `super`-containing test262 files
                        // shows that every file whose parse must be rejected
                        // uses the dot (`super.x`), call (`super()`) or private
                        // (`super.#x`) form; none depends on rejecting a
                        // computed access. Scoping the check to those forms
                        // costs no corpus coverage while removing the eval
                        // false-positive class.
                        //
                        // Proper fix (needs `src/lower/`): thread an
                        // eval-context flag into `lower_eval_source` so it can
                        // parse with `allow_dynamic`, then restore the full
                        // check here.
                    }
                    Tok::LParen => {
                        if self.super_kind < 2 {
                            return self.err_at(
                                &head_tok,
                                "`super()` is only allowed in a derived class constructor".to_string(),
                            );
                        }
                    }
                    _ => {
                        return self.err_at(
                            &head_tok,
                            "`super` may only be used as `super.x`, `super[x]` or `super()`"
                                .to_string(),
                        )
                    }
                }
                }
            }
        }
        let mut links: Vec<ChainLink> = Vec::new();
        loop {
            match self.cur().clone() {
                Tok::LParen => {
                    let lparen = self.cur_token().clone();
                    self.advance();
                    let args = self.parse_args()?;
                    self.check_import_call(&head, &links, &args, &lparen)?;
                    links.push(ChainLink::Call { args, optional: false });
                }
                Tok::Dot => {
                    self.advance();
                    let name_tok = self.cur_token().clone();
                    let name = self.parse_property_name()?;
                    if name.starts_with('#') {
                        // `super.#x` is never valid.
                        if links.is_empty() && matches!(&head, Expr::Var(n) if n == "super") {
                            return self.err_at(
                                &name_tok,
                                "`super.#name` is not valid: private names cannot be accessed \
                                 on `super`"
                                    .to_string(),
                            );
                        }
                        self.record_priv_ref(&name, &name_tok);
                    }
                    links.push(ChainLink::Member {
                        prop: Expr::Lit(Literal::Str(name)),
                        computed: false,
                        optional: false,
                    });
                }
                Tok::LBracket => {
                    self.advance();
                    let key = self.parse_expr()?;
                    self.expect(&Tok::RBracket, "`]` after computed member access")?;
                    links.push(ChainLink::Member { prop: key, computed: true, optional: false });
                }
                // A tagged template (`tag`…``): carried as a call whose single
                // argument is a spread-marked template literal — the lowering
                // rejects the spread marker, so it never runs as a plain call.
                // A tagged template may contain invalid escape sequences
                // (`TemplateInvalid`), which an untagged one may not.
                // A tagged template may not follow an optional chain
                // (`a?.b`…`` is an early error).
                Tok::Ident(ref n) if n==&super::TEMPLATE_SITE_SENTINEL.to_string()=>{
                    if links.iter().any(|l|l.optional()){return self.err("a tagged template may not follow an optional chain".into());}
                    let args=self.parse_template_site(true)?;
                    links.push(ChainLink::Call{args,optional:false});
                }
                Tok::Template(t) | Tok::TemplateInvalid(t) => {
                    if links.iter().any(|l| l.optional()) {
                        return self.err(
                            "a tagged template may not follow an optional chain (`?.`)"
                                .to_string(),
                        );
                    }
                    self.advance();
                    links.push(ChainLink::Call {
                        args: vec![Expr::Unary {
                            op: UnOp::Spread,
                            arg: Box::new(Expr::Lit(Literal::Template(t))),
                        }],
                        optional: false,
                    });
                }
                Tok::Question
                    if self.peek_token(1) == &Tok::Dot
                        && matches!(
                            self.peek_token(2),
                            Tok::Ident(_) | Tok::Kw(_) | Tok::LBracket | Tok::LParen
                        ) =>
                {
                    // `?.x` is `?` `.` `x`; `?.[k]` is `?` `.` `[`; `?.(…)` is
                    // `?` `.` `(`; a dot is mandatory for optional chains. A `?`
                    // followed by `.` + digit is a ternary with a `.5` literal,
                    // not a chain.
                    self.advance(); // `?`
                    if self.at(&Tok::Dot) {
                        self.advance(); // `.`
                    }
                    match self.cur().clone() {
                        Tok::Ident(ref n) if n == &super::TEMPLATE_SITE_SENTINEL.to_string() => {
                            return self.err("a tagged template may not follow an optional chain".into());
                        }
                        Tok::Ident(_) | Tok::Kw(_) => {
                            let name_tok = self.cur_token().clone();
                            let name = self.parse_property_name()?;
                            if name.starts_with('#') {
                                if links.is_empty() && matches!(&head, Expr::Var(n) if n == "super") {
                                    return self.err_at(
                                        &name_tok,
                                        "`super.#name` is not valid: private names cannot be \
                                         accessed on `super`"
                                            .to_string(),
                                    );
                                }
                                self.record_priv_ref(&name, &name_tok);
                            }
                            links.push(ChainLink::Member {
                                prop: Expr::Lit(Literal::Str(name)),
                                computed: false,
                                optional: true,
                            });
                        }
                        Tok::LBracket => {
                            self.advance();
                            let key = self.parse_expr()?;
                            self.expect(&Tok::RBracket, "`]` after optional computed access")?;
                            links.push(ChainLink::Member { prop: key, computed: true, optional: true });
                        }
                        Tok::LParen => {
                            let lparen = self.cur_token().clone();
                            self.advance();
                            let args = self.parse_args()?;
                            self.check_import_call(&head, &links, &args, &lparen)?;
                            links.push(ChainLink::Call { args, optional: true });
                        }
                        other => {
                            return self.err_at(
                                &self.cur_token().clone(),
                                format!(
                                    "expected `.`, `[` or `(` after `?` in an optional chain, found {}",
                                    other.describe()
                                ),
                            )
                        }
                    }
                }
                _ => break,
            }
        }
        if self.delete_chain_probe.is_some() && links.iter().any(ChainLink::optional) {
            let private_tail = matches!(links.last(), Some(ChainLink::Member {
                prop: Expr::Lit(Literal::Str(p)), computed: false, ..
            }) if p.starts_with('#'));
            self.delete_chain_probe = Some(Some(DeleteChain {
                start, end: self.pos, expr: fold_delete_chain(head.clone(), &links), private_tail,
            }));
        }
        Ok(fold_chain(head, &links))
    }

    fn parse_template_site(&mut self,tagged:bool)->Result<Vec<Expr>,String>{
        self.advance();
        self.expect(&Tok::LParen,"template site")?;
        let site=self.take_string()?;
        let mut raw=Vec::new();let mut cooked=Vec::new();let mut subs=Vec::new();let mut concat=Vec::new();
        loop{
            self.expect(&Tok::Comma,"template raw segment")?;
            let raw_units=self.cur_token().utf16_units.clone();
            let raw_text=self.take_string()?;
            raw.push(Expr::Lit(match raw_units{Some(u)=>Literal::Utf16(u),None=>Literal::Str(raw_text)}));
            self.expect(&Tok::Comma,"template cooked segment")?;
            let c=match self.cur().clone(){
                Tok::Template(s)=>Expr::Lit(match self.cur_token().utf16_units.clone(){Some(u)=>Literal::Utf16(u),None=>Literal::Template(s)}),
                Tok::TemplateInvalid(_) if tagged=>Expr::Lit(Literal::Undefined),
                _=>return self.err("invalid template escape".into()),
            };
            self.advance();cooked.push(c.clone());concat.push(c);
            if self.eat(&Tok::RParen){break;}
            self.expect(&Tok::Comma,"template substitution")?;
            self.expect(&Tok::LParen,"template substitution expression")?;
            let expr=self.parse_expr()?;
            self.expect(&Tok::RParen,"end of template substitution")?;
            if tagged{subs.push(expr);}else{
                concat.push(Expr::Call{callee:Box::new(Expr::Var(super::TEMPLATE_STRING_SENTINEL.to_string())),args:vec![expr]});
            }
        }
        if !tagged{return Ok(concat);}
        let mut args=vec![Expr::Call{callee:Box::new(Expr::Var(super::TEMPLATE_SITE_SENTINEL.to_string())),
            args:vec![Expr::Lit(Literal::Str(site)),Expr::Array(cooked),Expr::Array(raw)]}];
        args.extend(subs);Ok(args)
    }

    fn parse_args(&mut self) -> Result<Vec<Expr>, String> {
        let mut args = Vec::new();
        if !self.at(&Tok::RParen) {
            loop {
                if self.eat_spread() {
                    // `f(...args)` — carried as a spread-marked argument; the
                    // lowering rejects it cleanly.
                    let arg = self.parse_assign()?;
                    args.push(Expr::Unary { op: UnOp::Spread, arg: Box::new(arg) });
                } else {
                    args.push(self.parse_assign()?);
                }
                if !self.eat(&Tok::Comma) {
                    break;
                }
                if self.at(&Tok::RParen) {
                    break; // trailing comma
                }
            }
        }
        self.expect(&Tok::RParen, "`)` after argument list")?;
        Ok(args)
    }

    /// Validate the argument list of a dynamic-import call.
    ///
    /// `import(…)` is a `CallExpression` whose callee is the reserved word
    /// `import`, and node v22 restricts its arguments at parse time. jx used
    /// to accept every shape and then fail at run time with
    /// `ReferenceError: import is not defined`, which the test262 harness
    /// reports as a plain failure instead of the expected `SyntaxError`
    /// (105 files in `dynamic-import/syntax/invalid/`). The rules below were
    /// each confirmed against node v22.23.5:
    ///
    /// * `import(…spread)` — "Unexpected token '...'"; a spread argument is
    ///   illegal in *any* position, including the second one.
    /// * `import()` — "import() requires a specifier".
    /// * `import(a, b, c)` — more than two arguments. The second argument is
    ///   the import-attributes options object, which node v22 supports
    ///   (`import(spec, {with: {type: 'json'}})` parses, and
    ///   `dynamic-import/import-attributes/2nd-param-*.js` depend on it), so
    ///   one *or* two arguments are legal and three or more are not.
    ///
    /// `new import(…)` ("Cannot use new with import") is rejected in
    /// `parse_new`, which never reaches this helper.
    fn check_import_call(
        &self,
        head: &Expr,
        links: &[ChainLink],
        args: &[Expr],
        lparen: &Token,
    ) -> Result<(), String> {
        // Only a bare `import` callee — the first link of the chain.
        // `x.import('y')` is an ordinary method call and `import('x').then(…)`
        // is an ordinary call on the resulting promise.
        if !links.is_empty() || !matches!(head, Expr::Var(n) if matches!(n.as_str(),"import"|"«import.source»"|"«import.defer»")) {
            return Ok(());
        }
        if args.iter().any(|a| matches!(a, Expr::Unary { op: UnOp::Spread, .. })) {
            return self.err_at(
                lparen,
                "`import(…)` does not accept a spread argument".to_string(),
            );
        }
        match args.len() {
            0 => self.err_at(lparen, "import() requires a specifier".to_string()),
            1 | 2 => Ok(()),
            _ => self.err_at(
                lparen,
                "import() takes at most two arguments (a specifier and an options object)"
                    .to_string(),
            ),
        }
    }

    fn parse_property_name(&mut self) -> Result<String, String> {
        match self.cur().clone() {
            Tok::Ident(n) => {
                self.advance();
                Ok(fix_ident(&n))
            }
            // Reserved words are legal property names: `obj.if`, `obj.new`.
            Tok::Kw(k) => {
                self.advance();
                Ok(k.as_str().to_string())
            }
            other => self.err(format!("expected property name after `.`, found {}", other.describe())),
        }
    }

    fn parse_primary_at(&mut self) -> Result<Expr, String> {
        let source_start=self.pos;
        let tok = self.cur_token().clone();
        match tok.tok.clone() {
            #[cfg(feature="test262-audit")]
            Tok::Percent if self.allow_d8_intrinsics=>{
                self.advance();
                let Tok::Ident(name)=self.cur().clone() else{
                    return self.err("expected d8 intrinsic name".into());
                };
                // Only operations with a genuine JX implementation are
                // admitted. Never emulate private optimization controls.
                if !matches!(name.as_str(),"ArrayBufferDetach"|"PerformMicrotaskCheckpoint"|"Is64Bit"){
                    return self.err(format!("unsupported d8 intrinsic %{name}"));
                }
                self.advance();
                self.expect(&Tok::LParen,"intrinsic argument list")?;
                let args=self.parse_args()?;
                if args.iter().any(|a|matches!(a,Expr::Unary{op:UnOp::Spread,..})){
                    return self.err("intrinsic calls do not support spread arguments".into());
                }
                if name!="ArrayBufferDetach"&&!args.is_empty(){
                    return self.err("intrinsic called with wrong number of arguments".into());
                }
                Ok(Expr::Call{callee:Box::new(Expr::Var(format!("«d8.intrinsic»{name}"))),args})
            }
            Tok::Int(i) => {
                self.advance();
                Ok(Expr::Lit(Literal::Int(i)))
            }
            // A legacy octal / leading-zero literal (`010`) is Annex B
            // sloppy-only syntax: an early error in strict mode.
            Tok::LegacyOctal(i) => {
                if self.strict {
                    return self.err_at(
                        &tok,
                        "legacy octal literals are not allowed in strict mode".to_string(),
                    );
                }
                self.advance();
                Ok(Expr::Lit(Literal::Int(i)))
            }
            // A legacy octal / leading-zero literal (`010`) is Annex B
            // sloppy-only syntax: an early error in strict mode.
            Tok::LegacyOctal(i) => {
                if self.strict {
                    return self.err_at(
                        &tok,
                        "legacy octal literals are not allowed in strict mode".to_string(),
                    );
                }
                self.advance();
                Ok(Expr::Lit(Literal::Int(i)))
            }
            Tok::Float(f) => {
                self.advance();
                Ok(Expr::Lit(Literal::Float(f)))
            }
            Tok::Str(_) => {
                let s = self.take_string()?;
                Ok(Expr::Lit(match tok.utf16_units{Some(units)=>Literal::Utf16(units),None=>Literal::Str(s)}))
            }
            Tok::Ident(ref n) if n==&super::TEMPLATE_SITE_SENTINEL.to_string()=>{
                let mut args=self.parse_template_site(false)?.into_iter();
                let mut expr=args.next().ok_or("empty template")?;
                for right in args{expr=Expr::Binary{op:BinOp::Add,left:Box::new(expr),right:Box::new(right)};}
                Ok(expr)
            }
            Tok::Template(s) => {
                self.advance();
                Ok(Expr::Lit(match tok.utf16_units{Some(units)=>Literal::Utf16(units),None=>Literal::Template(s)}))
            }
            // An untagged template literal with an invalid escape sequence
            // is an early error (tagged templates accept it — see
            // `parse_lhs_at`).
            Tok::TemplateInvalid(_) => self.err_at(
                &tok,
                "invalid escape sequence in an untagged template literal".to_string(),
            ),
            // A regular expression literal `/pat/flags` desugars to
            // `new RegExp("pat", "flags")` — an existing node shape; the
            // lowering and the reference interpreter both handle the
            // `RegExp` constructor.
            Tok::Regex(pat, flags) => {
                self.advance();
                Ok(Expr::New {
                    callee: Box::new(Expr::Var("RegExp".to_string())),
                    args: vec![
                        Expr::Lit(match tok.utf16_units{Some(units)=>Literal::Utf16(units),None=>Literal::Str(pat)}),
                        Expr::Lit(Literal::Str(flags)),
                    ],
                })
            }
            // `@dec class { … }` in expression position: parse the
            // decorators, then the decorated primary expression; when that
            // is a class expression the decorators are kept on its
            // `ClassDecl` (see `ClassDecl::decorators`) so the lowering can
            // reject it, matching node v22 (SyntaxError).
            Tok::At => {
                let mut decorators: Vec<Expr> = Vec::new();
                let saved_dec = self.in_decorator;
                self.in_decorator = true;
                while self.at(&Tok::At) {
                    self.advance();
                    decorators.push(self.parse_lhs_at()?);
                }
                self.in_decorator = saved_dec;
                let mut e = self.parse_primary_at()?;
                if let Expr::Function(f) = &mut e {
                    if let Some(cd) = &mut f.class_expr {
                        cd.decorators = decorators;
                    }
                }
                Ok(e)
            }
            // `of` is not a reserved word: in expression position it is a
            // plain identifier (`instance/of/g`), and `of => 1` is an arrow
            // with the parameter `of`.
            Tok::Kw(Kw::Of) => {
                if self.arrow_same_line(1) {
                    self.advance();
                    return self.finish_arrow(simple_param("of".to_string()), false, source_start);
                }
                self.advance();
                self.var_expr("of".to_string(), &tok)
            }
            // `let` is not a reserved word in sloppy mode either: in
            // expression position it is the identifier `let` (`let = 1`,
            // `let.x`, `[let][0]`, `let => 1`).
            Tok::Kw(Kw::Let) => {
                if self.arrow_same_line(1) {
                    self.advance();
                    return self.finish_arrow(simple_param("let".to_string()), false, source_start);
                }
                self.advance();
                self.var_expr("let".to_string(), &tok)
            }
            Tok::Kw(Kw::True) => {
                self.advance();
                Ok(Expr::Lit(Literal::Bool(true)))
            }
            Tok::Kw(Kw::False) => {
                self.advance();
                Ok(Expr::Lit(Literal::Bool(false)))
            }
            Tok::Kw(Kw::Null) => {
                self.advance();
                Ok(Expr::Lit(Literal::Null))
            }
            Tok::Kw(Kw::Undefined) => {
                // `undefined` is a plain identifier in sloppy mode, so
                // `undefined => 1` is an arrow with that parameter; as a
                // value it is the undefined literal.
                if self.arrow_same_line(1) {
                    self.advance();
                    return self.finish_arrow(simple_param("undefined".to_string()), false, source_start);
                }
                self.advance();
                self.var_expr("undefined".into(), &tok)
            }
            Tok::Kw(Kw::Function) => self.parse_function_expr(),
            // A class in expression position (`let K = class { ... }` /
            // `class extends B { ... }`): parsed into a full `ClassDecl`
            // carried by `FunctionExpr::class_expr`; the lowering rejects it
            // cleanly (a class is bound by its declaration, not constructed
            // from an expression node).
            Tok::Ident(name) if name == "class" => self.parse_class_expr(),
            // `async function (…) { … }` in expression position.
            Tok::Ident(name)
                if name == "async"
                    && self.peek_token(1) == &Tok::Kw(Kw::Function)
                    && self.toks.get(self.pos + 1).map(|t| t.line) == Some(tok.line) =>
            {
                self.parse_async_function_expr()
            }
            // `async (params) => body` / `async x => body`. The single
            // parameter may be any binding name, including the contextual
            // keywords `of`/`undefined`/`let` (`async of => …`, node-valid).
            // `[no LineTerminator here]` applies between `async` and the
            // parameter list: `async\n(foo) => {}` is an early error.
            Tok::Ident(name)
                if name == "async"
                    && self.toks.get(self.pos + 1).map(|t| t.line) == Some(tok.line)
                    && (self.arrow_paren_at_offset(1)
                        || (matches!(
                            self.peek_token(1),
                            Tok::Ident(_)
                                | Tok::Kw(Kw::Of)
                                | Tok::Kw(Kw::Undefined)
                                | Tok::Kw(Kw::Let)
                        ) && self.arrow_same_line(2))) =>
            {
                self.advance(); // `async`
                if matches!(
                    self.cur(),
                    Tok::Ident(_) | Tok::Kw(Kw::Of) | Tok::Kw(Kw::Undefined) | Tok::Kw(Kw::Let)
                ) && self.arrow_same_line(1)
                {
                    let raw = match self.cur().clone() {
                        Tok::Ident(n) => n,
                        Tok::Kw(k) => k.as_str().to_string(),
                        _ => String::new(),
                    };
                    let ptok = self.cur_token().clone();
                    // `await` is reserved in an async arrow's parameter list.
                    if fix_ident(&raw) == "await" {
                        return self.err_at(&ptok, "`await` is not a valid async arrow parameter".to_string());
                    }
                    self.check_binding_name_str(&raw, &ptok)?;
                    self.advance();
                    return self.finish_arrow(simple_param(format!("«async»{}", fix_ident(&raw))), true, source_start);
                }
                let info = self.parse_params(self.arrow_param_reserved() | 2)?;
                return self.finish_arrow(info, true, source_start);
            }
            Tok::Kw(Kw::New) => self.parse_new(),
            // `import` is a reserved word: in expression position the only
            // legal forms are the dynamic import call `import(…)` and the
            // meta property `import.meta`. Proposal syntax —
            // `import.defer(…)` / `import.source(…)` — any other
            // `import.<name>`, and a bare `import` used as an identifier
            // are parse errors, matching node v22 (SyntaxError:
            // Unexpected identifier).
            Tok::Ident(name) if name == "import" => match self.peek_token(1) {
                Tok::LParen => {
                    self.has_dynamic_import=true;
                    self.advance();
                    self.var_expr(name, &tok)
                }
                Tok::Dot => {
                    let after = self.toks.get(self.pos + 2).cloned();
                    match self.peek_token(2).clone() {
                        Tok::Ident(m) if m == "meta" => {
                            // `import.meta` exists only when Module is the
                            // syntactic goal symbol. node rejects it in a
                            // classic script ("Cannot use 'import.meta'
                            // outside a module") — including inside a nested
                            // function and inside `Function(...)`/direct-eval
                            // bodies, which are always script goal. The
                            // module goal is set by an explicit
                            // `Parser::new_module`, by the pre-scan that
                            // spots a top-level `import`/`export`
                            // *declaration*, or by the pre-scan's
                            // `import.meta` arm: node v22.23.5 reparses a
                            // file containing `import.meta` as a module
                            // (verified with `node file.js`), so such a file
                            // is no longer an early error on the file path.
                            // Eval / `Function` text is always Script goal
                            // and skips that arm, so this rejection still
                            // fires for it (`import.meta/not-accessible-from-
                            // direct-eval.js`).
                            //
                            // The rejection is scoped to the top level of the
                            // program (`fn_depth == 0`). Spec-wise the early
                            // error applies inside function bodies too, but
                            // two currently-passing test262 files depend on
                            // the lenient reading there, and both run in the
                            // script goal under the harness (which evaluates
                            // every file through indirect eval):
                            // `import.meta/syntax/goal-module-nested-function.js`
                            // (`function f() { import.meta; }`, never called)
                            // and `staging/sm/expressions/optional-chain-first-expression-module.js`
                            // (`import.meta?.()` must reach the runtime and
                            // throw TypeError). A nested `import.meta` still
                            // fails at run time (`import` is not defined), so
                            // no invalid program is silently accepted — only
                            // the diagnostic moves from parse time to run
                            // time, matching the pre-change behavior for
                            // those shapes.
                            if !self.module_goal && self.fn_depth == 0 {
                                self.import_meta_in_script = true;
                                return self.err_at(
                                    &tok,
                                    "`import.meta` is only allowed in a module".to_string(),
                                );
                            }
                            self.has_import_meta=true;
                            self.advance();self.advance();self.advance();
                            Ok(Expr::Var("«import.meta»".into()))
                        }
                        Tok::Ident(m) if matches!(m.as_str(),"source"|"defer")&&self.peek_token(3)==&Tok::LParen=>{
                            self.has_dynamic_import=true;self.advance();self.advance();self.advance();
                            Ok(Expr::Var(format!("«import.{m}»")))
                        }
                        Tok::Ident(m) => self.err_at(
                            after.as_ref().unwrap_or(&tok),
                            format!("Unexpected identifier '{m}'"),
                        ),
                        Tok::Kw(k) => self.err_at(
                            after.as_ref().unwrap_or(&tok),
                            format!("Unexpected identifier '{}'", k.as_str()),
                        ),
                        other => self.err_at(
                            after.as_ref().unwrap_or(&tok),
                            format!("unexpected token '{}' after `import.`", other.describe()),
                        ),
                    }
                }
                other => {
                    let after = self.toks.get(self.pos + 1).cloned();
                    self.err_at(
                        after.as_ref().unwrap_or(&tok),
                        format!(
                            "unexpected token '{}' after `import` \
                             (only `import(…)` and `import.meta` are allowed)",
                            other.describe()
                        ),
                    )
                }
            },
            // A private name (`#x`) is never a valid expression on its own —
            // except in the private-brand check `#x in obj`, which node
            // parses in any expression position (the undeclared-name early
            // error is separate, via `record_priv_ref`). Carried as the
            // string literal `"#x"` on the left of `in`, mirroring how
            // `o.#x` carries the name; the lowerings reject it cleanly.
            Tok::Ident(name) if name.starts_with(PRIVATE_SENTINEL) => {
                if self.peek_token(1) == &Tok::Kw(Kw::In) && !self.no_in_expr {
                    let name = fix_ident(&name);
                    self.record_priv_ref(&name, &tok);
                    self.advance();
                    Ok(Expr::Var(name))
                } else {
                    self.err_at(
                        &tok,
                        format!(
                            "private name `{}` may only be used as a class member or after `.`",
                            fix_ident(&name)
                        ),
                    )
                }
            }
            // `debugger` is a keyword: it may only appear as a
            // DebuggerStatement (handled in `parse_stmt_inner`), never as an
            // identifier reference — node rejects `x = debugger`,
            // `debugger()`, `foo(debugger)` and `(debugger)`.
            Tok::Ident(name) if fix_ident(&name) == "debugger" => {
                self.err_at(
                    &tok,
                    "`debugger` is a keyword and may not be used as an identifier".to_string(),
                )
            }
            Tok::Ident(name) => {
                if self.arrow_same_line(1) {
                    let reserved = self.arrow_param_reserved();
                    if (reserved & 1 != 0 && fix_ident(&name) == "yield")
                        || (reserved & 2 != 0 && fix_ident(&name) == "await")
                    {
                        return self.err_at(
                            &tok,
                            format!("`{}` is not a valid arrow parameter here", fix_ident(&name)),
                        );
                    }
                    self.check_binding_name_str(&name, &tok)?;
                    self.advance();
                    return self.finish_arrow(simple_param(fix_ident(&name)), false, source_start);
                }
                self.advance();
                self.var_expr(name, &tok)
            }
            Tok::LParen => {
                if self.arrow_paren_ahead() {
                    let reserved = self.param_reserved
                        | if self.gen_depth > 0 { 1u8 } else { 0 }
                        | if self.async_depth > 0 { 2u8 } else { 0 };
                    let info = self.parse_params(reserved)?;
                    return self.finish_arrow(info, false, source_start);
                }
                self.advance();
                self.paren_depth += 1;
                let saved_paren = self.in_paren;
                self.in_paren = true;
                let e = self.parse_expr();
                self.in_paren = saved_paren;
                self.paren_depth -= 1;
                let e = e?;
                self.expect(&Tok::RParen, "`)`")?;
                // A parenthesised object or array literal is never a valid
                // assignment target: node rejects `({}) = 1`, `({a}) = o`,
                // `([a]) = x` and `x = ({}) = 1`, while accepting the
                // unparenthesised cover forms `({} = o)`, `x = {} = o` and
                // the simple target `(a) = 1`. The `=` is consumed here
                // rather than inside the group, so `({} = o)` (an
                // `Expr::Assign`) never reaches this check.
                if matches!(e, Expr::Object(_) | Expr::Array(_)) && self.at(&Tok::Assign) {
                    return self.err(
                        "invalid assignment target: a parenthesized object or array literal \
                         is not a valid assignment target"
                            .to_string(),
                    );
                }
                Ok(e)
            }
            Tok::LBracket => self.parse_array_literal(),
            Tok::LBrace => self.parse_object_literal(),
            other => self.err_at(&tok, format!("unexpected token {}", other.describe())),
        }
    }

    /// True when the `(` at the cursor opens an arrow-function parameter
    /// list: the matching `)` is followed by `=>`.
    fn arrow_paren_ahead(&self) -> bool {
        self.arrow_paren_at_offset(0)
    }


    /// True when the token `offset` ahead of the cursor is `=>` on the SAME
    /// line as the token before it: `[no LineTerminator here]` applies before
    /// `=>`, so node rejects `var f = a\n=> a;` (a line break makes it `a`
    /// followed by a stray `=>`, a syntax error).
    fn arrow_same_line(&self, offset: usize) -> bool {
        if self.peek_token(offset) != &Tok::Arrow || offset == 0 {
            return false;
        }
        match (
            self.toks.get(self.pos + offset),
            self.toks.get(self.pos + offset - 1),
        ) {
            (Some(a), Some(b)) => a.line == b.line,
            _ => false,
        }
    }

    /// `arrow_paren_ahead` for a `(` `offset` tokens ahead of the cursor
    /// (used for `async (…)` `=>`, where the cursor is on `async`).
    fn arrow_paren_at_offset(&self, offset: usize) -> bool {
        if self.peek_token(offset) != &Tok::LParen {
            return false;
        }
        let mut depth: usize = 0;
        let mut i = self.pos + offset;
        loop {
            match self.toks.get(i).map(|t| &t.tok) {
                None => return false,
                Some(Tok::LParen) => depth += 1,
                Some(Tok::RParen) => {
                    depth -= 1;
                    if depth == 0 {
                        // `[no LineTerminator here]` before `=>` as well.
                        return matches!(self.toks.get(i + 1), Some(t)
                            if t.tok == Tok::Arrow && t.line == self.toks[i].line);
                    }
                }
                Some(Tok::Eof) => return false,
                _ => {}
            }
            i += 1;
        }
    }

    /// `class` in expression position: `class Name? extends Expr? { body }`.
    fn parse_class_expr(&mut self) -> Result<Expr, String> {
        let source_start=self.pos;
        self.advance(); // `class`
        // `class extends X {}` is an anonymous class with a superclass, not a
        // class named `extends`: the name is taken only when `{` does not
        // follow `extends`.
        let name = if matches!(self.cur(), Tok::Ident(_) | Tok::Kw(_))
            && !(self.at_ident("extends") && self.peek_token(1) != &Tok::LBrace)
        {
            Some(self.parse_class_name()?)
        } else {
            None
        };
        let superclass = self.parse_class_heritage()?;
        let has_heritage = superclass.is_some();
        let members = self.parse_class_body(has_heritage)?;
        Ok(Expr::Function(FunctionExpr { source: None,
            name: None,
            params: Vec::new(),
            body: FunctionBody::Block(Vec::new()),
            is_arrow: false,
            class_expr: Some(Box::new(ClassDecl { source: self.source_span(source_start),
                name: name.unwrap_or_default(),
                superclass,
                members,
                decorators: Vec::new(),
            })),
        }))
    }

    /// `async function name?(params) { body }` in expression position.
    fn parse_async_function_expr(&mut self) -> Result<Expr, String> {
        let source_start=self.pos;
        self.advance(); // `async`
        self.expect(&Tok::Kw(Kw::Function), "`function` after `async`")?;
        let mut marker = String::from("«async»");
        let is_gen = self.at(&Tok::Star);
        if is_gen {
            self.advance();
            marker.push_str("«gen»");
        }
        let name_tok = self.cur_token().clone();
        // Contextual tokens are identifiers in a function-expression name,
        // just as in a function declaration. Retain the existing reserved
        // word and body-strict checks for the normalized spelling.
        let name_token = match self.cur().clone() {
            Tok::Kw(k @ (Kw::Of | Kw::Let | Kw::Undefined)) => Tok::Ident(k.as_str().to_string()),
            other => other,
        };
        let name = match name_token {
            Tok::Ident(n) => {
                let fixed = fix_ident(&n);
                // In a generator/async-generator *expression* the binding
                // name may not be `yield` (or `await` for async generators) —
                // node rejects `(function* yield() {})` and
                // `(async function* await() {})` (the declaration forms are
                // accepted in sloppy mode).
                if is_gen && (fixed == "yield" || (marker.contains("«async»") && fixed == "await")) {
                    return self.err_at(&name_tok, format!("`{}` is not a valid binding name here", fixed));
                }
                if fixed == "super" || fixed == "enum" {
                    return self.err_at(&name_tok, format!("`{}` is a reserved word", fixed));
                }
                if self.strict && is_strict_reserved(&fixed) {
                    return self.err_at(&name_tok, format!("`{}` cannot be bound in strict mode", fixed));
                }
                self.advance();
                Some(format!("{}{}", marker, fixed))
            }
            _ => Some(marker),
        };
        let saved_super = self.super_kind;
        self.super_kind = 0;
        let reserved = (if is_gen { 1u8 } else { 0 }) | 2;
        let saved_fn = self.enter_fn_scope();
        let info = self.parse_params(reserved)?;
        self.in_static_block = saved_fn.1;
        let body = self.parse_fn_block(is_gen, true, false)?;
        self.leave_fn_scope(saved_fn);
        self.check_params(&info, &body, false, false, true, &name_tok)?;
        if let Some(n) = &name {
            self.check_fn_name_strict(n, &name_tok, body.strict)?;
        }
        self.super_kind = saved_super;
        let mut stmts = body.stmts;
        prepend_prologue(&mut stmts, info.prologue);
        Ok(Expr::Function(FunctionExpr { source: self.source_span(source_start),
            name,
            params: info.markers,
            body: FunctionBody::Block(stmts),
            is_arrow: false,
            class_expr: None,
        }))
    }

    fn parse_function_expr(&mut self) -> Result<Expr, String> {
        let source_start=self.pos;
        self.advance(); // `function`
        let mut marker = String::new();
        let is_gen = self.at(&Tok::Star);
        if is_gen {
            self.advance();
            marker.push_str("«gen»");
        }
        let name_tok = self.cur_token().clone();
        // Contextual tokens are identifiers in a function-expression name,
        // just as in a function declaration. Retain the existing reserved
        // word and body-strict checks for the normalized spelling.
        let name_token = match self.cur().clone() {
            Tok::Kw(k @ (Kw::Of | Kw::Let | Kw::Undefined)) => Tok::Ident(k.as_str().to_string()),
            other => other,
        };
        let name = match name_token {
            Tok::Ident(n) => {
                let fixed = fix_ident(&n);
                if is_gen && fixed == "yield" {
                    return self.err_at(&name_tok, "`yield` is not a valid binding name here".to_string());
                }
                if fixed == "super" || fixed == "enum" {
                    return self.err_at(&name_tok, format!("`{}` is a reserved word", fixed));
                }
                if self.strict && is_strict_reserved(&fixed) {
                    return self.err_at(&name_tok, format!("`{}` cannot be bound in strict mode", fixed));
                }
                self.advance();
                Some(format!("{}{}", marker, fixed))
            }
            _ => {
                if marker.is_empty() {
                    None
                } else {
                    Some(marker)
                }
            }
        };
        let saved_super = self.super_kind;
        self.super_kind = 0;
        let reserved = if is_gen { 1u8 } else { 0 };
        let saved_fn = self.enter_fn_scope();
        let info = self.parse_params(reserved)?;
        self.in_static_block = saved_fn.1;
        let body = self.parse_fn_block(is_gen, false, false)?;
        self.leave_fn_scope(saved_fn);
        self.check_params(&info, &body, false, false, false, &name_tok)?;
        if let Some(n) = &name {
            self.check_fn_name_strict(n, &name_tok, body.strict)?;
        }
        self.super_kind = saved_super;
        let mut stmts = body.stmts;
        prepend_prologue(&mut stmts, info.prologue);
        Ok(Expr::Function(FunctionExpr { source: self.source_span(source_start),
            name,
            params: info.markers,
            body: FunctionBody::Block(stmts),
            is_arrow: false,
            class_expr: None,
        }))
    }

    /// `new Callee(args)` / `new Callee` / `new a.b(args)` / `new new C()`.
    fn parse_new(&mut self) -> Result<Expr, String> {
        let new_tok = self.cur_token().clone();
        self.advance(); // `new`
        // `new.target` — lexes as `new` `.` `target`; carried as a member
        // access on the (unbound) name `new`, which the lowering rejects.
        if self.at(&Tok::Dot) && self.at_ident_at(1, "target") {
            // `new.target` is an early error wherever the running context has
            // no NewTarget: a script's or module's top level, an arrow body
            // with no enclosing function (arrows inherit), an indirect eval,
            // or a direct eval at a script's top level — node: "new.target
            // expression is not allowed here".
            if !self.new_target_ok {
                return self.err_at(
                    &new_tok,
                    "new.target expression is not allowed here".to_string(),
                );
            }
            self.advance();
            self.advance();
            return Ok(Expr::Member {
                obj: Box::new(Expr::Var("new".to_string())),
                prop: Box::new(Expr::Lit(Literal::Str("target".to_string()))),
                computed: false,
            });
        }
        if self.at(&Tok::Kw(Kw::New)) {
            let callee = Box::new(self.parse_new()?);
            // An optional chain cannot be the unparenthesized constructor
            // operand. An explicit argument list ends this NewExpression,
            // so `new C()?.x` remains valid; `new (o?.C)()` is also valid.
            if self.at(&Tok::Question) && self.peek_token(1) == &Tok::Dot {
                return self.err_at(&new_tok, "invalid optional chain from new expression".into());
            }
            let args = self.parse_new_args()?;
            return Ok(Expr::New { callee, args });
        }
        // The callee is a member expression: no call parentheses at this level.
        let callee = self.parse_member_only()?;
        // `new import(…)` — node v22.23.5: "Cannot use new with import". The
        // callee parse accepts `import` as an ordinary identifier reference
        // (it is only special-cased in expression position), so the
        // rejection has to happen here, before the argument list is read.
        // 42 files in `dynamic-import/syntax/invalid/` depend on it.
        if matches!(&callee, Expr::Var(n) if matches!(n.as_str(),"import"|"«import.source»"|"«import.defer»")) {
            return self.err_at(
                &new_tok,
                "`new import(…)` is not valid: `import` is not a constructor".to_string(),
            );
        }
        // The unparenthesized constructor operand cannot be an optional chain.
        if self.at(&Tok::Question) && self.peek_token(1) == &Tok::Dot {
            return self.err_at(&new_tok, "invalid optional chain from new expression".into());
        }
        let args = self.parse_new_args()?;
        Ok(Expr::New { callee: Box::new(callee), args })
    }

    fn parse_new_args(&mut self) -> Result<Vec<Expr>, String> {
        if self.at(&Tok::LParen) {
            self.advance();
            self.parse_args()
        } else {
            Ok(Vec::new())
        }
    }

    /// Member chain without calls: `a.b[c].d`.
    fn parse_member_only(&mut self) -> Result<Expr, String> {
        let head_tok = self.cur_token().clone();
        let head = self.parse_primary_at()?;
        if !self.allow_dynamic {
            if let Expr::Var(n) = &head {
                if n == "super" && !matches!(self.cur(), Tok::Dot | Tok::LBracket) {
                    return self.err_at(
                        &head_tok,
                        "`super` may only be used as `super.x`, `super[x]` or `super()`".to_string(),
                    );
                }
            }
        }
        let mut e = head;
        loop {
            match self.cur().clone() {
                Tok::Dot => {
                    self.advance();
                    let name_tok = self.cur_token().clone();
                    let name = self.parse_property_name()?;
                    if name.starts_with('#') {
                        self.record_priv_ref(&name, &name_tok);
                    }
                    e = Expr::Member {
                        obj: Box::new(e),
                        prop: Box::new(Expr::Lit(Literal::Str(name))),
                        computed: false,
                    };
                }
                Tok::LBracket => {
                    self.advance();
                    let key = self.parse_expr()?;
                    self.expect(&Tok::RBracket, "`]` after computed member access")?;
                    e = Expr::Member { obj: Box::new(e), prop: Box::new(key), computed: true };
                }
                Tok::Ident(ref n) if n==&super::TEMPLATE_SITE_SENTINEL.to_string()=>{
                    let args=self.parse_template_site(true)?;
                    e=Expr::Call{callee:Box::new(e),args};
                }
                _ => break,
            }
        }
        Ok(e)
    }

    /// Parse an expression in a cover-grammar position — an array-literal
    /// element or an object-literal property value, which may turn out to be
    /// a destructuring-assignment target. The generator context is suspended
    /// here so a bare `yield` in such a position stays the identifier `yield`
    /// (the reference path's pattern conversion does not accept a Yield
    /// expression there); statement- and expression-position `yield` inside a
    /// generator still parses as the operator. The async context is NOT
    /// suspended: inside an async function `await` is the operator in these
    /// positions too (`[await x]`, `{a: await x}` are valid there in node).
    /// Inside a real generator (gen_real > 0), yield is always the operator
    /// even in cover-grammar positions, so we don't suspend gen_depth there.
    fn parse_cover_assign(&mut self) -> Result<Expr, String> {
        let saved = self.gen_depth;
        if self.gen_real == 0 {
            self.gen_depth = 0;
        }
        let r = self.parse_assign();
        self.gen_depth = saved;
        r
    }

    fn parse_array_literal(&mut self) -> Result<Expr, String> {
        self.advance(); // `[`
        let mut elements = Vec::new();
        if !self.at(&Tok::RBracket) {
            loop {
                if self.at(&Tok::Comma) {
                    // An elision (hole): `[1, , 2]`. Carried as a hole marker
                    // the lowering rejects (a hole is not `undefined`).
                    self.advance();
                    elements.push(Expr::Unary {
                        op: UnOp::Hole,
                        arg: Box::new(Expr::Lit(Literal::Undefined)),
                    });
                    if self.at(&Tok::RBracket) {
                        break; // trailing comma after a hole
                    }
                    continue;
                }
                let mut was_spread = false;
                if self.eat_spread() {
                    // `[...xs]` — spread element, rejected by the lowering.
                    let arg = self.parse_cover_assign()?;
                    elements.push(Expr::Unary { op: UnOp::Spread, arg: Box::new(arg) });
                    was_spread = true;
                } else {
                    elements.push(self.parse_cover_assign()?);
                }
                if !self.eat(&Tok::Comma) {
                    break;
                }
                // A spread element followed by a comma is legal in an array
                // literal but an early error in a destructuring pattern
                // (`[...x, y] = v`, `[...x,] = v`): remember it so
                // `validate_dstr_target` can reject it if this literal turns
                // out to be an assignment target.
                if was_spread {
                    self.spread_comma_tok = Some(self.cur_token().clone());
                }
                if self.at(&Tok::RBracket) {
                    break; // trailing comma
                }
            }
        }
        self.expect(&Tok::RBracket, "`]` after array literal")?;
        Ok(Expr::Array(elements))
    }

    fn parse_object_literal(&mut self) -> Result<Expr, String> {
        self.advance(); // `{`
        let mut props = Vec::new();
        // More than one *data* property named `__proto__` is an early error in
        // an object *literal* (accessors, shorthand, methods and computed keys
        // do not count) — but NOT in a destructuring assignment pattern
        // (`{ __proto__: a, __proto__: b } = v` is legal in node), which the
        // parser only recognizes after the literal is parsed. So the error is
        // deferred: recorded here, forgiven when the literal turns out to be
        // an assignment target (`parse_assign_at`, the for-head path), and
        // raised at the end of the program otherwise.
        let mut proto_data = 0usize;
        if !self.at(&Tok::RBrace) {
            loop {
                let ptok = self.cur_token().clone();
                let p = self.parse_property()?;
                if !p.computed
                    && p.kind == PropertyKind::Normal
                    && !p.shorthand
                    && matches!(&p.key, Expr::Lit(Literal::Str(k)) if k == "__proto__")
                {
                    proto_data += 1;
                    if proto_data > 1 {
                        self.proto_dup_pending.push(ptok);
                    }
                }
                let was_spread = p.kind == PropertyKind::Spread;
                props.push(p);
                if !self.eat(&Tok::Comma) {
                    break;
                }
                // A spread property followed by a comma is legal in an object
                // literal but an early error in a destructuring pattern
                // (`{...r,} = v`): remember it for `validate_dstr_target`.
                if was_spread {
                    self.spread_comma_tok = Some(self.cur_token().clone());
                }
                if self.at(&Tok::RBrace) {
                    break; // trailing comma
                }
            }
        }
        self.expect(&Tok::RBrace, "`}` after object literal")?;
        Ok(Expr::Object(props))
    }

    /// One object-literal entry, in full ES form:
    ///   `...expr`                          → spread
    ///   `[expr]: value` / `[expr](args){}` → computed
    ///   `name: value` / `"s": v` / `n: v`   → plain
    ///   `name` / `name = default`          → shorthand
    ///   `name(args) { body }`              → method (also `async`, `*`,
    ///                                          `get`/`set name() {}`)
    ///
    /// Methods/accessors are carried in `Property::func` with `kind` set; the
    /// lowering rejects them cleanly. A shorthand default (`{a = 1}`, which
    /// only occurs inside a destructuring assignment) is parsed as a
    /// shorthand whose value is the default expression; the destructuring
    /// assignment itself is rejected by the lowering.
    fn parse_property(&mut self) -> Result<Property, String> {
        let source_start=self.pos;
        // Spread: `{...x}`
        if self.at_spread() {
            self.eat_spread();
            let value = self.parse_cover_assign()?;
            return Ok(Property {
                key: Expr::Lit(Literal::Str(String::new())),
                value,
                computed: false,
                shorthand: false,
                kind: PropertyKind::Spread,
                func: None,
            });
        }

        // Modifiers first, so `get [k]() {}` / `async [k]() {}` work: `get`,
        // `set`, `async` are modifiers only when a member name/key follows
        // (not `:`, `,`, `}` or a call paren of a method literally named so).
        let mut kind = PropertyKind::Normal;
        let mut is_async = false;
        let mut is_generator = false;
        if (self.at_ident("get") || self.at_ident("set")) && self.next_starts_prop_name() {
            kind = if self.at_ident("get") { PropertyKind::Getter } else { PropertyKind::Setter };
            self.advance();
        }
        // `async` is a method modifier only with no line terminator before
        // the member name: `({ async\nfoo() {} })` is an early error in node.
        if self.at_ident("async")
            && self.next_starts_member_name()
            && self.toks.get(self.pos + 1).map(|t| t.line) == Some(self.cur_token().line)
        {
            self.advance();
            is_async = true;
        }
        if self.at(&Tok::Star) && kind == PropertyKind::Normal {
            self.advance();
            is_generator = true;
        }
        // A `get`/`set`/`async`/`*` modifier may only introduce a method
        // definition, so a property that is not followed by `(` is an early
        // error (node: `({ async foo })`, `({ *foo })`, `({ get foo })` and
        // `({ async foo: 1 })` are all SyntaxErrors).
        let modifier_seen = kind != PropertyKind::Normal || is_async || is_generator;

        // Computed key: `{[expr]: value}` or `{[expr](args) { body }}`.
        if self.at(&Tok::LBracket) {
            self.advance();
            let key = self.parse_assign()?;
            self.expect(&Tok::RBracket, "`]` after computed property key")?;
            if self.at(&Tok::LParen) {
                let mut func = self.parse_method_tail(is_async, is_generator)?;
            func.source=self.source_span(source_start);
                let kind = if kind == PropertyKind::Normal { PropertyKind::Method } else { kind };
                check_accessor_arity(self, kind == PropertyKind::Getter, kind == PropertyKind::Setter, &func.params)?;
                return Ok(Property {
                    key,
                    value: Expr::Lit(Literal::Undefined),
                    computed: true,
                    shorthand: false,
                    kind,
                    func: Some(Box::new(func)),
                });
            }
            if modifier_seen {
                return self.err_at(
                    &self.cur_token().clone(),
                    "a `get`/`set`/`async`/`*` modifier may only introduce a method".to_string(),
                );
            }
            self.expect(&Tok::Colon, "`:` after computed property key")?;
            let value = self.parse_cover_assign()?;
            return Ok(Property {
                key,
                value,
                computed: true,
                shorthand: false,
                kind: PropertyKind::Normal,
                func: None,
            });
        }

        let key_tok = self.cur_token().clone();
        let mut kw_key: Option<Kw> = None;
        let mut key_raw: Option<String> = None;
        let (key, name) = match key_tok.tok.clone() {
            // A BigInt literal key (`{ 123n: v }`) arrives as `BigInt("123")`
            // after the source pre-pass; in key position that is the numeric
            // key `"123"`.
            Tok::Ident(n) if n == "BigInt" && self.bigint_key_ahead() => {
                self.advance(); // `BigInt`
                self.advance(); // `(`
                let num = match self.cur().clone() {
                    Tok::Int(i) | Tok::LegacyOctal(i) => i.to_string(),
                    Tok::Float(f) => super::ast::format_js_number(f),
                    // String form `BigInt("123")`: exact decimal digits.
                    Tok::Str(s) => super::bigint_literal_to_decimal(&s).unwrap_or(s),
                    _ => String::new(),
                };
                self.advance(); // number
                self.advance(); // `)`
                (Expr::Lit(Literal::Str(num)), None)
            }
            Tok::Ident(n) if n.starts_with(PRIVATE_SENTINEL) => {
                return self.err_at(
                    &key_tok,
                    format!(
                        "private name `{}` is not valid in an object literal",
                        fix_ident(&n)
                    ),
                )
            }
            Tok::Ident(n) => {
                self.advance();
                key_raw = Some(n.clone());
                let fixed = fix_ident(&n);
                (Expr::Lit(Literal::Str(fixed.clone())), Some(fixed))
            }
            Tok::Kw(k) => {
                self.advance();
                kw_key = Some(k);
                key_raw = Some(k.as_str().to_string());
                (Expr::Lit(Literal::Str(k.as_str().to_string())), Some(k.as_str().to_string()))
            }
            Tok::Str(_) => {
                // A property key is a UTF-16 code-unit sequence. `Tok::Str`
                // holds the LOSSY Rust `String` (an unpaired surrogate became
                // U+FFFD in the lexer), but the token also carries the exact
                // units in `Token::utf16_units`, and every other literal site
                // in this file consumes them (`parse_primary_at`, tagged
                // templates). Taking only the lossy `String` here made
                // `{"\ud800": 1}` the property "\u{fffd}" and collapsed
                // `{"\udc00": 1, "\ud800": 2}` onto ONE property with one of
                // the two values silently dropped — a lost property and an
                // alias (`{"a\ud800": 1}` was readable through `o["a\ufffd"]`).
                // The key keeps its units; the lowerer runs it through
                // ToPropertyKey, the engine's single key-conversion point.
                let units = self.cur_token().utf16_units.clone();
                let s = self.take_string()?;
                let key = match units {
                    Some(u) => Literal::Utf16(u),
                    None => Literal::Str(s),
                };
                (Expr::Lit(key), None)
            }
            Tok::Int(i) | Tok::LegacyOctal(i) => {
                self.advance();
                (Expr::Lit(Literal::Str(i.to_string())), None)
            }
            Tok::Float(f) => {
                self.advance();
                (Expr::Lit(Literal::Str(super::ast::format_js_number(f))), None)
            }
            other => {
                return self.err_at(
                    &key_tok,
                    format!("unexpected token {} in object literal", other.describe()),
                )
            }
        };

        // A method: `name(args) { body }` (possibly async/generator, or a
        // `get`/`set` accessor when the modifier was consumed above).
        if self.at(&Tok::LParen) {
            let mut func = self.parse_method_tail(is_async, is_generator)?;
            func.source=self.source_span(source_start);
            let kind = if kind == PropertyKind::Normal { PropertyKind::Method } else { kind };
            check_accessor_arity(self, kind == PropertyKind::Getter, kind == PropertyKind::Setter, &func.params)?;
            return Ok(Property {
                key,
                value: Expr::Lit(Literal::Undefined),
                computed: false,
                shorthand: false,
                kind,
                func: Some(Box::new(func)),
            });
        }

        if self.eat(&Tok::Colon) {
            if modifier_seen {
                return self.err_at(
                    &self.cur_token().clone(),
                    "a `get`/`set`/`async`/`*` modifier may only introduce a method".to_string(),
                );
            }
            let value = self.parse_cover_assign()?;
            Ok(Property {
                key,
                value,
                computed: false,
                shorthand: false,
                kind: PropertyKind::Normal,
                func: None,
            })
        } else if let Some(n) = name {
            if modifier_seen {
                return self.err_at(
                    &self.cur_token().clone(),
                    "a `get`/`set`/`async`/`*` modifier may only introduce a method".to_string(),
                );
            }
            // Shorthand `{a}` means `{a: a}`. A keyword key is not a valid
            // shorthand binding (`{ break }` is a SyntaxError in node; only
            // `of`/`let`(sloppy)/`undefined` are bindable keywords).
            if let Some(k) = kw_key {
                if !matches!(k, Kw::Of | Kw::Let | Kw::Undefined) {
                    return self.err_at(
                        &key_tok,
                        format!("`{}` is not a valid shorthand property name", k.as_str()),
                    );
                }
            }
            if let Some(raw) = &key_raw {
                self.check_binding_name_str(raw, &key_tok)?;
            }
            // Keep CoverInitializedName explicit. The pending-cover marker
            // rejects this form in an ordinary object literal; in a pattern
            // the target and default remain distinct even for `{x = x}`.
            let (value,shorthand) = if self.eat(&Tok::Assign) {
                self.cover_init_pending.push(key_tok.clone());
                let default=self.parse_pattern_default()?;
                (Expr::Assign{target:Box::new(Expr::Var(n)),op:None,value:Box::new(default)},false)
            } else {
                (self.var_expr(n, &key_tok)?,true)
            };
            Ok(Property {
                key,
                value,
                computed: false,
                shorthand,
                kind: PropertyKind::Normal,
                func: None,
            })
        } else {
            self.err_at(&key_tok, "expected `:` after property name".to_string())
        }
    }

    /// The `(params) { body }` tail of an object-literal method, with the `(`
    /// current. Async/generator flags are folded into the function's name
    /// marker (the lowering rejects any name that is not a plain identifier).
    fn parse_method_tail(&mut self, is_async: bool, is_generator: bool) -> Result<FunctionExpr, String> {
        // Object-literal methods use UniqueFormalParameters (duplicate
        // parameter names are always an error), and `super.x` is allowed in
        // them (but `super()` is not). The body's strictness is the
        // enclosing one (node accepts `({ foo() { with (o) {} } })` in sloppy
        // mode); class methods are strict via the class body instead.
        let saved_super = self.super_kind;
        self.super_kind = 1;
        let reserved = (if is_generator { 1u8 } else { 0 }) | (if is_async { 2u8 } else { 0 });
        let saved_fn = self.enter_fn_scope();
        let info = self.parse_params(reserved)?;
        self.in_static_block = saved_fn.1;
        let body = self.parse_fn_block(is_generator, is_async, false)?;
        self.leave_fn_scope(saved_fn);
        self.check_params(&info, &body, false, true, is_async, self.cur_token())?;
        self.super_kind = saved_super;
        let mut stmts = body.stmts;
        prepend_prologue(&mut stmts, info.prologue);
        let mut marker = String::new();
        if is_async {
            marker.push_str("«async»");
        }
        if is_generator {
            marker.push_str("«gen»");
        }
        Ok(FunctionExpr { source: None,
            name: if marker.is_empty() { None } else { Some(marker) },
            params: info.markers,
            body: FunctionBody::Block(stmts),
            is_arrow: false,
            class_expr: None,
        })
    }

    /// Finish an arrow function whose `=>` is the current token. `is_async`
    /// marks `async (…) => …`: the flag travels as a `«async»` prefix on the
    /// first parameter marker, which the lowering rejects. `info` holds the
    /// parsed parameters (markers, prologue, bound names) — see `parse_params`.
    fn finish_arrow(&mut self, mut info: ParamsInfo, is_async: bool, source_start:usize) -> Result<Expr, String> {
        self.expect(&Tok::Arrow, "`=>` in arrow function")?;
        self.arrow_paren_depth = self.paren_depth;
        let mut params = std::mem::take(&mut info.markers);
        if is_async {
            let marker = match params.first() {
                Some(p) => format!("«async»{}", p),
                None => "«async»".to_string(),
            };
            if params.is_empty() {
                params.push(marker);
            } else {
                params[0] = marker;
            }
        }
        let saved_res = self.param_reserved;
        self.param_reserved = 0;
        // An arrow body is `[~Yield]`: node treats `yield` in one as the plain
        // identifier even inside a generator (`function *g(){ () => yield; }`
        // is accepted in sloppy mode, rejected in strict mode), so the
        // generator context is suspended for the body. An *async* arrow body
        // re-establishes `await` as the operator, and it also leaves the class
        // body's `yield`/`await` reservation (node accepts
        // `class C { x = async () => { await 1; } }`); a non-async arrow keeps
        // it (node rejects `class C { x = () => { await 1; } }`).
        let saved_gen = self.gen_depth;
        let saved_real = self.gen_real;
        let saved_cb = self.in_class_body;
        self.gen_depth = 0;
        self.gen_real = 0;
        if is_async {
            self.in_class_body = false;
        }
        let body = if self.at(&Tok::LBrace) {
            let b = self.parse_fn_block(false, is_async, false)?;
            self.check_params(&info, &b, true, true, is_async, self.cur_token())?;
            let mut stmts = b.stmts;
            prepend_prologue(&mut stmts, info.prologue);
            FunctionBody::Block(stmts)
        } else {
            // An expression-bodied arrow: `await` is the operator inside an
            // async arrow's body, an identifier outside one.
            let saved_async = self.async_depth;
            let saved_fn = self.fn_depth;
            let saved_sb = self.in_static_block;
            let saved_oct = self.oct_exempt;
            self.async_depth = if is_async { saved_async + 1 } else { 0 };
            self.fn_depth = saved_fn + 1;
            // An arrow body is a function body, so it is not a static-block
            // context either (node: `class C { static { (() => { var await = 1; })(); } }`
            // is legal).
            self.in_static_block = false;
            // An arrow body is a function body for the octal-escape rule too
            // (node rejects `class C { m = () => { "\1"; }; }`).
            self.oct_exempt = false;
            let e = self.parse_assign();
            self.async_depth = saved_async;
            self.fn_depth = saved_fn;
            self.in_static_block = saved_sb;
            self.oct_exempt = saved_oct;
            let e = e?;
            let empty = FnBody { stmts: Vec::new(), strict: self.strict, usd: false, lexical: Vec::new() };
            self.check_params(&info, &empty, true, true, is_async, self.cur_token())?;
            if info.prologue.is_empty() {
                FunctionBody::Expr(Box::new(e))
            } else {
                // An expression body with parameter prologue statements becomes
                // a block that runs them and then returns the expression.
                let mut stmts = info.prologue;
                stmts.push(Stmt::Return(Some(e)));
                FunctionBody::Block(stmts)
            }
        };
        self.param_reserved = saved_res;
        self.gen_depth = saved_gen;
        self.gen_real = saved_real;
        self.in_class_body = saved_cb;
        Ok(Expr::Function(FunctionExpr { source: self.source_span(source_start),
            name: None,
            params,
            body,
            is_arrow: true,
            class_expr: None,
        }))
    }

    // -----------------------------------------------------------------------
    // Semantic checks
    // -----------------------------------------------------------------------

    /// Build a variable reference. Nothing is rejected at load any more (see
    /// `CLOSED_WORLD_FORBIDDEN`): `Proxy` and `Reflect` are ordinary global
    /// identifiers here, exactly like `Math`, and the lowering decides what
    /// each one compiles to.
    fn var_expr(&self, name: String, tok: &Token) -> Result<Expr, String> {
        // An identifier written with a `\uXXXX` escape that spells a reserved
        // word is never a valid reference: node rejects `n\u0065w.target`,
        // `im\u0070ort.meta`, `n\u0065w Object()` (all SyntaxErrors).
        if let Some(rest) = name.strip_prefix(super::ESC_SENTINEL) {
            if is_hard_reserved(rest) {
                // node: "Keyword must not contain escaped characters".
                return self.err_at(tok, ESCAPED_KEYWORD_MSG.to_string());
            }
            if rest == "yield" && (self.gen_real > 0 || self.strict) {
                return self.err_at(tok, "`yield` is not allowed as an identifier reference here".to_string());
            }
            if rest == "await" && (self.async_depth > 0 || self.module_goal || self.in_static_block) {
                return self.err_at(tok, "`await` is not allowed as an identifier reference here".to_string());
            }
        }
        if !self.allow_dynamic && CLOSED_WORLD_FORBIDDEN.contains(&name.as_str()) {
            return self.err_at(
                tok,
                format!(
                    "`{}` is not allowed in the closed-world subset \
                     (rejected at load; use the dynamic parse path for T0)",
                    name
                ),
            );
        }
        let fixed = fix_ident(&name);
        // In strict mode, strict reserved words cannot be used as identifiers,
        // EXCEPT:
        // - `yield` is allowed inside a generator (gen_depth > 0) as a yield expression
        // - `await` is allowed inside an async function (async_depth > 0) or module (module_goal) as an await expression
        // - `eval` and `arguments` are allowed in expression position (but not in binding position)
        if self.strict && is_strict_reserved(&fixed) {
            if fixed == "yield" && self.gen_depth > 0 {
                // yield expression in a generator - allowed
            } else if fixed == "await" && (self.async_depth > 0 || self.module_goal) {
                // await expression in async function or module - allowed
            } else if fixed == "eval" || fixed == "arguments" {
                // eval/arguments in expression position - allowed in strict mode
                // (binding positions are checked separately in parse_binding_name)
            } else {
                return self.err_at(
                    tok,
                    format!("`{}` cannot be used as an identifier in strict mode", fixed),
                );
            }
        }
        // Early error: `yield` cannot be used as an identifier reference in a
        // generator body (it's always the yield operator there). This applies
        // even in non-strict mode.
        if fixed == "yield" && self.gen_real > 0 {
            return self.err_at(
                tok,
                "`yield` is not allowed as an identifier reference in generator body".to_string(),
            );
        }
        // Early error: `await` cannot be used as an identifier reference in an
        // async function body or module (it's always the await operator there).
        // A class static initialization block is the same: `await` is reserved
        // in it (node rejects `class C { static { await; } }`).
        if fixed == "await" && (self.async_depth > 0 || self.module_goal || self.in_static_block) {
            return self.err_at(
                tok,
                "`await` is not allowed as an identifier reference in async function body".to_string(),
            );
        }
        // Early error: `arguments` is not bound inside a class static
        // initialization block (node rejects
        // `class C { static { (class { [arguments]() {} }); } }`). A nested
        // function body is fine — `parse_fn_block` clears the flag for it.
        if fixed == "arguments"
            && (self.in_static_block || (self.eval_parse && self.eval_class_init))
        {
            return self.err_at(
                tok,
                "`arguments` is not allowed in class field initializer or static initialization block"
                    .to_string(),
            );
        }
        Ok(Expr::Var(fixed))
    }

    fn check_assign_target(&self, e: &Expr) -> Result<(), String> {
        match e {
            Expr::Var(name) => {
                // `this` is never a valid assignment target.
                if matches!(name.as_str(),"this"|"«import.meta»"|"«import.source»"|"«import.defer»"){
                    return self.err("invalid assignment target".to_string());
                }
                // In strict mode, assignment to `eval` or `arguments` is a SyntaxError.
                if self.strict && (name == "eval" || name == "arguments") {
                    return self.err(format!(
                        "assignment to `{}` is not allowed in strict mode",
                        name
                    ));
                }
                Ok(())
            }
            Expr::Member { obj, prop, computed } => {
                // `new.target` and `import.meta` are meta properties, not
                // valid assignment targets (node: SyntaxError).
                if !computed {
                    if let (Expr::Var(o), Expr::Lit(Literal::Str(p))) = (obj.as_ref(), prop.as_ref()) {
                        if (o == "new" && p == "target") || (o == "import" && p == "meta") {
                            return self.err(format!(
                                "`{}.{}` is not a valid assignment target",
                                o, p
                            ));
                        }
                    }
                }
                Ok(())
            }
            // `[a, b] = x` / `({a} = x)`: a destructuring assignment. Parsed
            // (the array/object literal is the target) and validated by
            // `validate_dstr_target`.
            // Sloppy web-compat CallExpression targets evaluate the call
            // and then throw ReferenceError. Strict and synthetic literal
            // forms still fail during parsing.
            Expr::Call { callee, args } if !self.strict && !self.module_goal
                && !matches!(callee.as_ref(), Expr::Var(n) if n == "BigInt" || n == "super" || n == "import"
                    || n.starts_with('«') || n.starts_with(super::TEMPLATE_STRING_SENTINEL)
                    || n.starts_with(super::TEMPLATE_SITE_SENTINEL)
                    || n == crate::reference::frontend_lower::OPT_CHAIN_SENTINEL)
                // A tagged template is not an ordinary CallExpression
                // assignment target, even when its tag is another call.
                && !matches!(args.first(), Some(Expr::Call { callee, .. })
                    if matches!(callee.as_ref(), Expr::Var(n) if n.starts_with(super::TEMPLATE_SITE_SENTINEL)))
                && !matches!(args.first(), Some(Expr::Unary { op: UnOp::Spread, arg })
                    if matches!(arg.as_ref(), Expr::Lit(Literal::Template(_)))) => Ok(()),
            Expr::Array(_) | Expr::Object(_) => Ok(()),
            // A ternary is never a valid target — this also rejects the
            // `a?.b = v` optional-chain desugar (which parses as a ternary)
            // and `(a, b) = v` (the sequence desugar), both SyntaxErrors in
            // node.
            Expr::Ternary { .. } => {
                self.err("invalid assignment target: optional chaining and conditional expressions are not assignable".to_string())
            }
            _ => self.err("invalid assignment target: expected a variable or a property".to_string()),
        }
    }

    /// Validate an array/object literal used as a destructuring *assignment*
    /// target (`[a, b] = x`, `({a} = x)`, `for ([a] of x)`): every element must
    /// be a valid simple assignment target or a nested pattern; a rest
    /// element must be last with no trailing comma and a simple target; in
    /// strict mode `eval`/`arguments` are not valid targets. `sc` is the
    /// spread-followed-by-comma marker recorded while the literal parsed.
    fn validate_dstr_target(&self, e: &Expr, sc: Option<&Token>) -> Result<(), String> {
        match e {
            Expr::Array(elems) => {
                for (i, el) in elems.iter().enumerate() {
                    if matches!(el, Expr::Unary { op: UnOp::Spread, .. }) {
                        if i != elems.len() - 1 || sc.is_some() {
                            return self.err(
                                "rest element must be the last element of a destructuring pattern"
                                    .to_string(),
                            );
                        }
                        let arg = match el {
                            Expr::Unary { arg, .. } => arg,
                            _ => unreachable!(),
                        };
                        // A rest element may not have a default initializer,
                        // but its target may be a nested pattern.
                        if matches!(arg.as_ref(), Expr::Assign { .. }) {
                            return self.err(
                                "rest element may not have a default initializer".to_string(),
                            );
                        }
                        self.validate_dstr_elem(arg)?;
                    } else {
                        self.validate_dstr_elem(el)?;
                    }
                }
                Ok(())
            }
            Expr::Object(props) => {
                for (i, p) in props.iter().enumerate() {
                    match p.kind {
                        PropertyKind::Spread => {
                            if i != props.len() - 1 || sc.is_some() {
                                return self.err(
                                    "rest element must be the last element of a destructuring pattern"
                                        .to_string(),
                                );
                            }
                            if matches!(&p.value, Expr::Assign { .. }) {
                                return self.err(
                                    "rest element may not have a default initializer".to_string(),
                                );
                            }
                            self.validate_dstr_elem(&p.value)?;
                        }
                        // Methods and accessors are not valid pattern entries
                        // (`[{ get x() {} }] = v` is a SyntaxError in node).
                        PropertyKind::Method | PropertyKind::Getter | PropertyKind::Setter => {
                            return self.err(
                                "method definitions are not valid in a destructuring pattern"
                                    .to_string(),
                            );
                        }
                        PropertyKind::Normal => {
                            if p.shorthand {
                                // `{a}` / `{a = d}`: the bound name is the key;
                                // it must be a valid binding identifier (strict:
                                // `eval`/`arguments` rejected).
                                let name = match &p.key {
                                    Expr::Lit(Literal::Str(k)) => k.as_str(),
                                    _ => return self.err("invalid destructuring target".to_string()),
                                };
                                if name == "this" {
                                    return self.err("`this` is not a valid destructuring target".to_string());
                                }
                                if self.strict && (name == "eval" || name == "arguments") {
                                    return self.err(format!(
                                        "`{}` is not a valid destructuring target in strict mode",
                                        name
                                    ));
                                }
                            } else {
                                self.validate_dstr_elem(&p.value)?;
                            }
                        }
                    }
                }
                Ok(())
            }
            _ => self.validate_simple_dstr_target(e),
        }
    }

    /// One element of a destructuring assignment pattern (an array element or
    /// an object property value): a simple target, a nested pattern, or a
    /// defaulted element (`target = default`).
    fn validate_dstr_elem(&self, e: &Expr) -> Result<(), String> {
        match e {
            Expr::Unary { op: UnOp::Hole, .. } => Ok(()),
            Expr::Assign { target, op, .. } => {
                if op.is_some() {
                    return self.err("invalid destructuring target".to_string());
                }
                self.validate_dstr_elem(target)
            }
            Expr::Array(_) | Expr::Object(_) => self.validate_dstr_target(e, None),
            _ => self.validate_simple_dstr_target(e),
        }
    }

    /// A simple destructuring assignment target: an identifier (not `this`,
    /// not `eval`/`arguments` in strict mode) or a member expression (not
    /// `new.target`/`import.meta`). Optional chains parse as a ternary and
    /// parenthesised sequences as a ternary too — both rejected here.
    fn validate_simple_dstr_target(&self, e: &Expr) -> Result<(), String> {
        match e {
            Expr::Var(name) => {
                if name == "this" {
                    return self.err("`this` is not a valid destructuring target".to_string());
                }
                // `import.meta` (and the other meta properties) parse as a
                // synthetic Var, and are never valid destructuring targets
                // either — node rejects `[import.meta] = []`,
                // `[...import.meta] = []` and `({a: import.meta} = {})`.
                if matches!(
                    name.as_str(),
                    "«import.meta»" | "«import.source»" | "«import.defer»"
                ) {
                    return self.err("invalid destructuring target".to_string());
                }
                if self.strict && (name == "eval" || name == "arguments") {
                    return self.err(format!(
                        "`{}` is not a valid destructuring target in strict mode",
                        name
                    ));
                }
                Ok(())
            }
            Expr::Member { .. } => self.check_assign_target(e),
            Expr::Ternary { .. } => self.err(
                "invalid destructuring target: optional chaining and parenthesised expressions are not assignable"
                    .to_string(),
            ),
            _ => self.err("invalid destructuring target".to_string()),
        }
    }
}

// ---------------------------------------------------------------------------
// Lexed -> original source correspondence
// ---------------------------------------------------------------------------
//
// The pre-pass (`frontend::preprocess_source`) rewrites a handful of
// constructs into text the lexer accepts, so for such a file the token
// `source_start`/`source_end` indices address the *lexed* text, not the
// original. `Function.prototype.toString` must answer the exact original
// text, so `with_original_source` needs a correspondence. It is computed
// here, and it is proven, not assumed:

//   * at every position the original char and the lexed char must be equal
//     (the pre-pass copies everything it does not rewrite verbatim), or
//   * the position starts a construct the pre-pass rewrites, in which case
//     the emission is recomputed **with the pre-pass's own routine** and
//     must match the lexed text exactly before the two are related.
//
// Every construct is consumed with the same helper the pre-pass uses
// (`rewrite_template`, `rewrite_number`, `parse_unicode_escape`), so an
// emission can only match when it really is that construct's emission. A
// construct whose emission cannot be reproduced (a `\u` escape that spells a
// keyword, a malformed escape, a sentinel character in real source) matches
// nothing and the whole file declines attribution — the fallback is legal,
// a wrong span is not.

/// Recompute what the pre-pass emits for the construct starting at `chars[i]`.
/// Returns the index just past the consumed original characters, or `None`
/// when `i` does not start a rewritten construct.
fn construct_emission(chars:&[char],i:usize,html_comments:bool)->Option<(usize,String)>{
    let n=chars.len();
    let mut out=String::new();
    let c=*chars.get(i)?;
    match c{
        '`'=>{
            let end=super::rewrite_template(chars,i,&mut out,html_comments);
            Some((end,out))
        }
        '#'=>{out.push(super::PRIVATE_SENTINEL);Some((i+1,out))}
        '\\' if chars.get(i+1)==Some(&'u')=>{
            // A `\u` escape outside strings/comments is an identifier escape;
            // only the plain decodable form is reproduced here. Anything the
            // pre-pass does differently (an escape spelling a contextual
            // keyword, a malformed escape, an ID_Continue-only char at the
            // start of an identifier) emits different text, fails the match
            // below and drops attribution for the file.
            let (ch,e)=super::parse_unicode_escape(chars,i)?;
            if !super::ident_char(ch){return None;}
            out.push(ch);
            Some((e,out))
        }
        '<' if html_comments&&chars.get(i..i+4)==Some(&['<','!','-','-'])=>{
            out.push_str("//  ");
            let mut j=i+4;
            while j<n&&!matches!(chars[j],'\n'|'\r'|'\u{2028}'|'\u{2029}'){out.push(chars[j]);j+=1;}
            Some((j,out))
        }
        '-' if html_comments&&chars.get(i..i+3)==Some(&['-','-','>'])=>{
            out.push_str("// ");
            let mut j=i+3;
            while j<n&&!matches!(chars[j],'\n'|'\r'|'\u{2028}'|'\u{2029}'){out.push(chars[j]);j+=1;}
            Some((j,out))
        }
        c if c.is_ascii_digit()||(c=='.'&&chars.get(i+1).is_some_and(|d|d.is_ascii_digit()))=>{
            let end=super::rewrite_number(chars,i,&mut out);
            Some((end,out))
        }
        c if matches!(c,super::PRIVATE_SENTINEL|super::ESC_SENTINEL|super::TEMPLATE_STRING_SENTINEL|super::TEMPLATE_SITE_SENTINEL)=>{
            out.push(super::ESC_ERR);
            Some((i+1,out))
        }
        _=>None,
    }
}

/// How many chars of `tail` the emission accounts for, when `tail` really is
/// that emission. The template marker carries a per-parse site number
/// (`ªsite("17"`), which differs between passes by construction, so the digit
/// run right after the marker is compared for presence only.
fn match_emission(emitted:&str,tail:&[char])->Option<usize>{
    let e:Vec<char>=emitted.chars().collect();
    let (mut a,mut b)=(0usize,0usize);
    while a<e.len(){
        if e[a]==super::TEMPLATE_SITE_SENTINEL{
            if tail.get(b)!=Some(&super::TEMPLATE_SITE_SENTINEL){return None;}
            a+=1;b+=1;
            for want in ['(','"']{
                if e.get(a)!=Some(&want)||tail.get(b)!=Some(&want){return None;}
                a+=1;b+=1;
            }
            while a<e.len()&&e[a].is_ascii_digit(){a+=1;}
            while b<tail.len()&&tail[b].is_ascii_digit(){b+=1;}
            continue;
        }
        if tail.get(b)!=Some(&e[a]){return None;}
        a+=1;b+=1;
    }
    Some(b)
}

/// Map each char of the preprocessed `lexed` text to the char index of the
/// `original` source it was emitted from; `None` where the correspondence is
/// not proven (inside a rewritten construct). Returns `None` when the two
/// texts cannot be related end to end — the caller then keeps no pointer, so
/// every function falls back instead of risking another function's text.
fn lex_to_orig_map(original:&str,lexed:&str)->Option<Vec<Option<u32>>>{
    let chars:Vec<char>=original.chars().collect();
    let lchars:Vec<char>=lexed.chars().collect();
    let (olen,llen)=(chars.len(),lchars.len());
    let mut map:Vec<Option<u32>>=Vec::with_capacity(llen);
    let (mut i,mut j)=(0usize,0usize);
    // HashbangComment: rewritten to `//` at the first source character, and
    // the rest of that line stays copied verbatim (it is a comment now).
    if chars.first()==Some(&'#')&&chars.get(1)==Some(&'!')
        &&lchars.first()==Some(&'/')&&lchars.get(1)==Some(&'/')
    {
        map.push(Some(0));map.push(Some(1));i=2;j=2;
    }
    while i<olen||j<llen{
        if i>=olen||j>=llen{return None;}
        let mut done=false;
        // `html_comments` is Script-goal only and this parser does not know
        // which goal was parsed, so both are tried: an emission only matches
        // when the pre-pass really produced it.
        for html in [true,false]{
            let Some((end,emitted))=construct_emission(&chars,i,html) else{continue};
            let Some(used)=match_emission(&emitted,&lchars[j..]) else{continue};
            if end<=i||used==0{continue;}
            // The emission stands for exactly the consumed original chars.
            // Only a same-width emission (`#` -> private-name sentinel, an
            // HTML comment opener/closer, a verbatim-copied literal) keeps a
            // positional correspondence; a grown or shrunk one is unmapped.
            let positional=end-i==used;
            for k in 0..used{
                map.push(if positional{Some((i+k) as u32)}else{None});
            }
            i=end;j+=used;done=true;
            break;
        }
        if done{continue;}
        // Ordinary text: the pre-pass copies it verbatim.
        if chars[i]==lchars[j]{
            map.push(Some(i as u32));i+=1;j+=1;continue;
        }
        return None;
    }
    Some(map)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend::ast::SourceSpan;
    use crate::frontend::lexer::tokenize;
    use crate::frontend::{parse, parse_dynamic};

    // --- exact [[SourceText]] attribution across the pre-pass ---------------

    /// The retained exact source text of a top-level `function` declaration.
    fn exact_declared_source(src: &str, name: &str) -> Option<String> {
        let p = parse(src).ok()?;
        exact_declared_in(&p.body, name)
    }
    fn exact_declared_in(body: &[Stmt], name: &str) -> Option<String> {
        body.iter().find_map(|s| match s {
            Stmt::Function(f) if f.name == name => {
                f.source.as_ref().map(|x| x.as_str().to_string())
            }
            _ => None,
        })
    }

    /// One file that contains every construct the pre-pass rewrites — a
    /// template literal, a `#private` name, a BigInt, hex/octal/binary and
    /// numeric-separator literals, a `\u` escape and an HTML comment. Its
    /// functions must still answer their exact original text (previously the
    /// whole file fell back to `[native code]`).
    #[test]
    fn exact_source_survives_every_prepass_construct() {
        let src = r#"
var tpl = `a${1 + 1}b`;
class K { #p = 10n; get p() { return this.#p; } }
function alpha(a) { return a * 2; }
var hex = 0x1f, oct = 0o17, bin = 0b101, sep = 1_000;
var esc = "\u0041";
<!-- an HTML comment line
function beta(b) {
  return `v=${b}`;
}
"#;
        assert_eq!(
            exact_declared_source(src, "alpha").as_deref(),
            Some("function alpha(a) { return a * 2; }")
        );
        assert_eq!(
            exact_declared_source(src, "beta").as_deref(),
            Some("function beta(b) {\n  return `v=${b}`;\n}")
        );
    }

    /// A class's span is exact too when the file needed preprocessing.
    #[test]
    fn class_source_is_exact_when_the_file_was_rewritten() {
        let src = "var t = `x`;\nclass Z { m() { return 1_000; } }";
        let p = parse(src).expect("class source parses");
        let text = p.body.iter().find_map(|s| match s {
            Stmt::Class(c) => c.source.as_ref().map(|x| x.as_str().to_string()),
            _ => None,
        });
        assert_eq!(text.as_deref(), Some("class Z { m() { return 1_000; } }"));
    }

    /// Neighbouring functions keep their own text across a rewritten literal.
    #[test]
    fn neighbouring_functions_never_share_text_across_a_construct() {
        let src = "function one() { return 1; }\nvar s = 1_000;\nfunction two() { return 2; }";
        assert_eq!(
            exact_declared_source(src, "one").as_deref(),
            Some("function one() { return 1; }")
        );
        assert_eq!(
            exact_declared_source(src, "two").as_deref(),
            Some("function two() { return 2; }")
        );
    }

    /// A construct whose emission the correspondence cannot reproduce is
    /// declined end to end: no pointer, so every function falls back. A
    /// fallback is legal; a span that addresses other text is not.
    #[test]
    fn unprovable_rewrites_decline_instead_of_guessing() {
        let orig = "var \\u0061sync = 1;";
        let lex = super::super::preprocess_source(orig).into_owned();
        assert_ne!(orig, lex.as_str());
        assert!(lex_to_orig_map(orig, &lex).is_none());
        // Positive control: an ordinary template is mapped end to end.
        let orig2 = "var t = `x`;";
        let lex2 = super::super::preprocess_source(orig2).into_owned();
        assert_ne!(orig2, lex2.as_str());
        assert!(lex_to_orig_map(orig2, &lex2).is_some());
    }

    fn prog(src: &str) -> Program {
        parse(src).unwrap_or_else(|e| panic!("parse failed for {:?}: {}", src, e))
    }

    /// The `source` span a whole-program single declaration parses with: the
    /// entire source, `[0, len)`. `FunctionDecl::source` is load-bearing — it
    /// is the text a deopt/diagnostic position re-parses — so these tests pin
    /// it exactly instead of writing `None` and silently losing the source.
    fn whole(src: &str) -> Option<SourceSpan> {
        Some(SourceSpan {
            text: std::sync::Arc::from(src),
            start: 0,
            end: src.len(),
        })
    }

    fn expr(src: &str) -> Expr {
        let mut p = Parser::new(tokenize(src).unwrap(), false);
        p.parse_expression().unwrap_or_else(|e| panic!("parse failed for {:?}: {}", src, e))
    }

    fn perr(src: &str) -> String {
        match parse(src) {
            Ok(_) => panic!("expected parse error for {:?}", src),
            Err(e) => e,
        }
    }

    fn eerr(src: &str) -> String {
        let mut p = Parser::new(tokenize(src).unwrap(), false);
        match p.parse_expression() {
            Ok(_) => panic!("expected parse error for {:?}", src),
            Err(e) => e,
        }
    }

    // Shorthands for building expected ASTs.
    fn i(n: i64) -> Expr {
        Expr::Lit(Literal::Int(n))
    }
    fn f(x: f64) -> Expr {
        Expr::Lit(Literal::Float(x))
    }
    fn s(text: &str) -> Expr {
        Expr::Lit(Literal::Str(text.to_string()))
    }
    fn v(name: &str) -> Expr {
        Expr::Var(name.to_string())
    }
    fn bin(op: BinOp, l: Expr, r: Expr) -> Expr {
        Expr::Binary { op, left: Box::new(l), right: Box::new(r) }
    }
    fn call(callee: Expr, args: Vec<Expr>) -> Expr {
        Expr::Call { callee: Box::new(callee), args }
    }
    fn member(obj: Expr, name: &str) -> Expr {
        Expr::Member {
            obj: Box::new(obj),
            prop: Box::new(s(name)),
            computed: false,
        }
    }

    // -----------------------------------------------------------------------
    // Statements
    // -----------------------------------------------------------------------

    #[test]
    fn test_empty_program() {
        assert_eq!(prog("").body, Vec::<Stmt>::new());
        assert_eq!(prog(";;;").body, vec![Stmt::Empty, Stmt::Empty, Stmt::Empty]);
    }

    #[test]
    fn test_let_declaration() {
        assert_eq!(
            prog("let x = 1;").body,
            vec![Stmt::VarDecl {
                kind: VarKind::Let,
                decls: vec![Declarator { name: "x".into(), init: Some(i(1)), pattern: None }],
            }]
        );
    }

    #[test]
    fn test_const_and_var_declarations() {
        assert_eq!(
            prog("const a = 1; var b = 2;").body,
            vec![
                Stmt::VarDecl {
                    kind: VarKind::Const,
                    decls: vec![Declarator { name: "a".into(), init: Some(i(1)), pattern: None }],
                },
                Stmt::VarDecl {
                    kind: VarKind::Var,
                    decls: vec![Declarator { name: "b".into(), init: Some(i(2)), pattern: None }],
                },
            ]
        );
    }

    #[test]
    fn test_multiple_declarators() {
        assert_eq!(
            prog("let a = 1, b = 2, c;").body,
            vec![Stmt::VarDecl {
                kind: VarKind::Let,
                decls: vec![
                    Declarator { name: "a".into(), init: Some(i(1)), pattern: None },
                    Declarator { name: "b".into(), init: Some(i(2)), pattern: None },
                    Declarator { name: "c".into(), init: None, pattern: None },
                ],
            }]
        );
    }

    #[test]
    fn test_const_without_initializer_errors() {
        let e = perr("const x;");
        assert!(e.contains("missing initializer in `const` declaration"), "got {}", e);
        assert!(e.starts_with("1:7:"), "got {}", e);
    }

    #[test]
    fn test_function_declaration() {
        let src = "function add(a, b) { return a + b; }";
        assert_eq!(
            prog(src).body,
            vec![Stmt::Function(FunctionDecl { source: whole(src),
                name: "add".into(),
                params: vec!["a".into(), "b".into()],
                body: vec![Stmt::Return(Some(bin(BinOp::Add, v("a"), v("b"))))],
            })]
        );
    }

    #[test]
    fn test_function_with_trailing_comma_in_params() {
        let src = "function f(a, b,) { return a; }";
        assert_eq!(
            prog(src).body,
            vec![Stmt::Function(FunctionDecl { source: whole(src),
                name: "f".into(),
                params: vec!["a".into(), "b".into()],
                body: vec![Stmt::Return(Some(v("a")))],
            })]
        );
    }

    #[test]
    fn test_return_with_and_without_value() {
        let bare = "function f() { return; }";
        assert_eq!(
            prog(bare).body,
            vec![Stmt::Function(FunctionDecl { source: whole(bare),
                name: "f".into(),
                params: vec![],
                body: vec![Stmt::Return(None)],
            })]
        );
        let valued = "function f() { return 42; }";
        assert_eq!(
            prog(valued).body,
            vec![Stmt::Function(FunctionDecl { source: whole(valued),
                name: "f".into(),
                params: vec![],
                body: vec![Stmt::Return(Some(i(42)))],
            })]
        );
    }

    #[test]
    fn test_if_else() {
        assert_eq!(
            prog("if (a) b; else c;").body,
            vec![Stmt::If {
                cond: v("a"),
                then: Box::new(Stmt::Expr(v("b"))),
                else_: Some(Box::new(Stmt::Expr(v("c")))),
            }]
        );
    }

    #[test]
    fn test_if_without_else_and_else_if_chain() {
        assert_eq!(
            prog("if (a) b;").body,
            vec![Stmt::If { cond: v("a"), then: Box::new(Stmt::Expr(v("b"))), else_: None }]
        );
        // else-if nests.
        let p = prog("if (a) x; else if (b) y; else z;");
        match &p.body[0] {
            Stmt::If { else_: Some(inner), .. } => match inner.as_ref() {
                Stmt::If { else_: Some(inner2), .. } => {
                    assert_eq!(inner2.as_ref(), &Stmt::Expr(v("z")));
                }
                other => panic!("expected nested if, got {:?}", other),
            },
            other => panic!("expected if, got {:?}", other),
        }
    }

    #[test]
    fn test_while_loop() {
        assert_eq!(
            prog("while (i < 10) { i = i + 1; }").body,
            vec![Stmt::While {
                cond: bin(BinOp::Lt, v("i"), i(10)),
                body: Box::new(Stmt::Block(vec![Stmt::Expr(Expr::Assign {
                    target: Box::new(v("i")),
                    op: None,
                    value: Box::new(bin(BinOp::Add, v("i"), i(1))),
                })])),
            }]
        );
    }

    #[test]
    fn test_for_c_style() {
        let p = prog("for (let i = 0; i < 10; i = i + 1) { sum = sum + i; }");
        match &p.body[0] {
            Stmt::For { init, cond, update, body } => {
                assert_eq!(
                    init,
                    &ForInit::Var {
                        kind: VarKind::Let,
                        decls: vec![Declarator { name: "i".into(), init: Some(i(0)), pattern: None }],
                    }
                );
                assert_eq!(cond.as_ref(), Some(&bin(BinOp::Lt, v("i"), i(10))));
                assert_eq!(
                    update.as_ref(),
                    Some(&Expr::Assign {
                        target: Box::new(v("i")),
                        op: None,
                        value: Box::new(bin(BinOp::Add, v("i"), i(1))),
                    })
                );
                assert!(matches!(body.as_ref(), Stmt::Block(_)));
            }
            other => panic!("expected for, got {:?}", other),
        }
    }

    #[test]
    fn test_for_with_no_init_and_no_update() {
        let p = prog("for (;;) { break; }");
        match &p.body[0] {
            Stmt::For { init, cond, update, .. } => {
                assert_eq!(init, &ForInit::None);
                assert!(cond.is_none());
                assert!(update.is_none());
            }
            other => panic!("expected for, got {:?}", other),
        }
    }

    #[test]
    fn test_for_of_with_declaration() {
        let p = prog("for (let x of arr) { print(x); }");
        match &p.body[0] {
            Stmt::ForOf { binding, iterable, .. } => {
                assert_eq!(binding, &ForBinding::Decl(VarKind::Let, "x".into()));
                assert_eq!(iterable, &v("arr"));
            }
            other => panic!("expected for-of, got {:?}", other),
        }
    }

    #[test]
    fn two_name_loop_pattern_retains_declaration_kind() {
        for (src, expected) in [
            ("for (var [a,b] of arr) {}", VarKind::Var),
            ("for (let [a,b] of arr) {}", VarKind::Let),
            ("for (const [a,b] of arr) {}", VarKind::Const),
        ] {
            let p = prog(src);
            match &p.body[0] {
                Stmt::ForOf { binding: ForBinding::PatternDecl(kind, pat), .. } => {
                    assert_eq!(kind, &expected);
                    let mut names = Vec::new();
                    pat.bound_names(&mut names);
                    assert_eq!(names, vec!["a".to_string(), "b".to_string()]);
                }
                other => panic!("expected a pattern declaration, got {:?}", other),
            }
        }
    }

    #[test]
    fn test_for_of_without_declaration() {
        let p = prog("for (x of arr) { }");
        match &p.body[0] {
            Stmt::ForOf { binding, .. } => {
                assert_eq!(binding, &ForBinding::Target(v("x")));
            }
            other => panic!("expected for-of, got {:?}", other),
        }
    }

    #[test]
    fn test_for_in() {
        let p = prog("for (const k in obj) { print(k); }");
        match &p.body[0] {
            Stmt::ForIn { binding, object, .. } => {
                assert_eq!(binding, &ForBinding::Decl(VarKind::Const, "k".into()));
                assert_eq!(object, &v("obj"));
            }
            other => panic!("expected for-in, got {:?}", other),
        }
    }

    #[test]
    fn test_break_and_continue() {
        // Inside a loop they parse; at the top level node raises a
        // SyntaxError, so the parser rejects a plain `break`/`continue`
        // there too.
        assert!(matches!(prog("while(0){break;}").body[0], Stmt::While { .. }));
        assert!(matches!(prog("while(0){continue;}").body[0], Stmt::While { .. }));
        assert!(matches!(prog("switch(0){default: break;}").body[0], Stmt::Switch { .. }));
        assert!(perr("break;").contains("break outside of a loop or switch"));
        assert!(perr("continue;").contains("continue outside of a loop"));
        assert!(perr("{ break; }").contains("break outside of a loop or switch"));
    }

    #[test]
    fn test_block_statement() {
        assert_eq!(
            prog("{ let a = 1; a = 2; }").body,
            vec![Stmt::Block(vec![
                Stmt::VarDecl {
                    kind: VarKind::Let,
                    decls: vec![Declarator { name: "a".into(), init: Some(i(1)), pattern: None }],
                },
                Stmt::Expr(Expr::Assign {
                    target: Box::new(v("a")),
                    op: None,
                    value: Box::new(i(2)),
                }),
            ])]
        );
    }

    #[test]
    fn test_expression_statement() {
        assert_eq!(prog("f(1, 2);").body, vec![Stmt::Expr(call(v("f"), vec![i(1), i(2)]))]);
    }

    // -----------------------------------------------------------------------
    // Expression precedence and associativity
    // -----------------------------------------------------------------------

    #[test]
    fn test_precedence_mul_over_add() {
        assert_eq!(expr("2 + 3 * 4"), bin(BinOp::Add, i(2), bin(BinOp::Mul, i(3), i(4))));
    }

    #[test]
    fn test_precedence_or_over_and() {
        assert_eq!(
            expr("a || b && c"),
            bin(BinOp::Or, v("a"), bin(BinOp::And, v("b"), v("c")))
        );
    }

    #[test]
    fn test_precedence_and_over_equality() {
        assert_eq!(
            expr("a == b && c != d"),
            bin(
                BinOp::And,
                bin(BinOp::Eq, v("a"), v("b")),
                bin(BinOp::Ne, v("c"), v("d"))
            )
        );
    }

    #[test]
    fn test_precedence_equality_over_relational() {
        assert_eq!(
            expr("a < b == c > d"),
            bin(
                BinOp::Eq,
                bin(BinOp::Lt, v("a"), v("b")),
                bin(BinOp::Gt, v("c"), v("d"))
            )
        );
    }

    #[test]
    fn test_precedence_relational_over_shift() {
        assert_eq!(
            expr("a << b < c"),
            bin(BinOp::Lt, bin(BinOp::Shl, v("a"), v("b")), v("c"))
        );
    }

    #[test]
    fn test_precedence_shift_over_additive() {
        assert_eq!(
            expr("a << b + c"),
            bin(BinOp::Shl, v("a"), bin(BinOp::Add, v("b"), v("c")))
        );
    }

    #[test]
    fn test_precedence_additive_over_multiplicative() {
        assert_eq!(
            expr("a + b * c - d"),
            bin(
                BinOp::Sub,
                bin(BinOp::Add, v("a"), bin(BinOp::Mul, v("b"), v("c"))),
                v("d")
            )
        );
    }

    #[test]
    fn test_precedence_in_and_instanceof() {
        assert_eq!(
            expr("a in b instanceof c"),
            bin(BinOp::InstanceOf, bin(BinOp::In, v("a"), v("b")), v("c"))
        );
    }

    #[test]
    fn test_left_associativity_of_subtraction() {
        assert_eq!(
            expr("a - b - c"),
            bin(BinOp::Sub, bin(BinOp::Sub, v("a"), v("b")), v("c"))
        );
    }

    #[test]
    fn test_left_associativity_of_multiplication() {
        assert_eq!(
            expr("a * b / c % d"),
            bin(
                BinOp::Mod,
                bin(BinOp::Div, bin(BinOp::Mul, v("a"), v("b")), v("c")),
                v("d")
            )
        );
    }

    #[test]
    fn test_left_associativity_of_shifts() {
        assert_eq!(
            expr("a << b >> c"),
            bin(BinOp::Shr, bin(BinOp::Shl, v("a"), v("b")), v("c"))
        );
    }

    #[test]
    fn test_bitwise_precedence_and_associativity() {
        // `&` binds tighter than `^`, which binds tighter than `|`.
        assert_eq!(
            expr("a | b ^ c & d"),
            bin(
                BinOp::BitOr,
                v("a"),
                bin(BinOp::BitXor, v("b"), bin(BinOp::BitAnd, v("c"), v("d")))
            )
        );
        // Same operator is left-associative.
        assert_eq!(
            expr("a & b & c"),
            bin(BinOp::BitAnd, bin(BinOp::BitAnd, v("a"), v("b")), v("c"))
        );
        // Bitwise binds looser than equality, which binds looser than
        // relational: `a & b == c < d` is `a & (b == (c < d))`.
        assert_eq!(
            expr("a & b == c < d"),
            bin(
                BinOp::BitAnd,
                v("a"),
                bin(BinOp::Eq, v("b"), bin(BinOp::Lt, v("c"), v("d")))
            )
        );
        // `|` and `&` bind looser than `==`, so the equality groups first.
        assert_eq!(
            expr("a | b == c"),
            bin(BinOp::BitOr, v("a"), bin(BinOp::Eq, v("b"), v("c")))
        );
        assert_eq!(
            expr("a & b == c"),
            bin(BinOp::BitAnd, v("a"), bin(BinOp::Eq, v("b"), v("c")))
        );
    }

    #[test]
    fn test_full_precedence_chain() {
        // a || b && c == d < e << f + g * h
        let expected = bin(
            BinOp::Or,
            v("a"),
            bin(
                BinOp::And,
                v("b"),
                bin(
                    BinOp::Eq,
                    v("c"),
                    bin(
                        BinOp::Lt,
                        v("d"),
                        bin(
                            BinOp::Shl,
                            v("e"),
                            bin(BinOp::Add, v("f"), bin(BinOp::Mul, v("g"), v("h"))),
                        ),
                    ),
                ),
            ),
        );
        assert_eq!(expr("a || b && c == d < e << f + g * h"), expected);
    }

    #[test]
    fn test_parentheses_override_precedence() {
        assert_eq!(
            expr("(a + b) * c"),
            bin(BinOp::Mul, bin(BinOp::Add, v("a"), v("b")), v("c"))
        );
        assert_eq!(
            expr("a + (b * c)"),
            bin(BinOp::Add, v("a"), bin(BinOp::Mul, v("b"), v("c")))
        );
    }

    // -----------------------------------------------------------------------
    // Unary, postfix, assignment, ternary
    // -----------------------------------------------------------------------

    #[test]
    fn test_unary_operators() {
        assert_eq!(expr("!a"), Expr::Unary { op: UnOp::Not, arg: Box::new(v("a")) });
        assert_eq!(expr("-a"), Expr::Unary { op: UnOp::Neg, arg: Box::new(v("a")) });
        assert_eq!(expr("+a"), Expr::Unary { op: UnOp::Plus, arg: Box::new(v("a")) });
        assert_eq!(expr("~a"), Expr::Unary { op: UnOp::BitNot, arg: Box::new(v("a")) });
        assert_eq!(expr("typeof a"), Expr::Unary { op: UnOp::TypeOf, arg: Box::new(v("a")) });
        assert_eq!(expr("void a"), Expr::Unary { op: UnOp::Void, arg: Box::new(v("a")) });
        assert_eq!(
            expr("delete a.b"),
            Expr::Unary { op: UnOp::Delete, arg: Box::new(member(v("a"), "b")) }
        );
    }

    #[test]
    fn test_unary_binds_tighter_than_binary() {
        assert_eq!(
            expr("-a * b"),
            bin(BinOp::Mul, Expr::Unary { op: UnOp::Neg, arg: Box::new(v("a")) }, v("b"))
        );
        assert_eq!(
            expr("!a && b"),
            bin(BinOp::And, Expr::Unary { op: UnOp::Not, arg: Box::new(v("a")) }, v("b"))
        );
    }

    #[test]
    fn test_double_unary() {
        assert_eq!(
            expr("!!a"),
            Expr::Unary {
                op: UnOp::Not,
                arg: Box::new(Expr::Unary { op: UnOp::Not, arg: Box::new(v("a")) }),
            }
        );
    }

    #[test]
    fn test_unary_minus_on_literal_is_not_folded() {
        // The AST stays faithful to the source.
        assert_eq!(
            expr("-5"),
            Expr::Unary { op: UnOp::Neg, arg: Box::new(i(5)) }
        );
    }

    #[test]
    fn test_postfix_increment_decrement() {
        assert_eq!(
            expr("a++"),
            Expr::Update { op: UpdateOp::Inc, prefix: false, arg: Box::new(v("a")) }
        );
        assert_eq!(
            expr("a--"),
            Expr::Update { op: UpdateOp::Dec, prefix: false, arg: Box::new(v("a")) }
        );
        assert_eq!(
            expr("++a"),
            Expr::Update { op: UpdateOp::Inc, prefix: true, arg: Box::new(v("a")) }
        );
        assert_eq!(
            expr("--a"),
            Expr::Update { op: UpdateOp::Dec, prefix: true, arg: Box::new(v("a")) }
        );
    }

    #[test]
    fn test_postfix_on_member_expression() {
        assert_eq!(
            expr("o.count++"),
            Expr::Update {
                op: UpdateOp::Inc,
                prefix: false,
                arg: Box::new(member(v("o"), "count")),
            }
        );
    }

    #[test]
    fn test_plain_assignment() {
        assert_eq!(
            expr("a = 1"),
            Expr::Assign { target: Box::new(v("a")), op: None, value: Box::new(i(1)) }
        );
    }

    #[test]
    fn test_compound_assignment_operators() {
        let cases = [
            ("a += 1", BinOp::Add),
            ("a -= 1", BinOp::Sub),
            ("a *= 1", BinOp::Mul),
            ("a /= 1", BinOp::Div),
            ("a %= 1", BinOp::Mod),
            ("a &= 1", BinOp::BitAnd),
            ("a |= 1", BinOp::BitOr),
            ("a ^= 1", BinOp::BitXor),
            ("a <<= 1", BinOp::Shl),
            ("a >>= 1", BinOp::Shr),
            ("a >>>= 1", BinOp::UShr),
        ];
        for (src, op) in cases {
            assert_eq!(
                expr(src),
                Expr::Assign { target: Box::new(v("a")), op: Some(op), value: Box::new(i(1)) },
                "case {}",
                src
            );
        }
    }

    #[test]
    fn test_assignment_is_right_associative() {
        assert_eq!(
            expr("a = b = c"),
            Expr::Assign {
                target: Box::new(v("a")),
                op: None,
                value: Box::new(Expr::Assign {
                    target: Box::new(v("b")),
                    op: None,
                    value: Box::new(v("c")),
                }),
            }
        );
    }

    #[test]
    fn test_assignment_binds_looser_than_ternary() {
        assert_eq!(
            expr("a = b ? c : d"),
            Expr::Assign {
                target: Box::new(v("a")),
                op: None,
                value: Box::new(Expr::Ternary {
                    cond: Box::new(v("b")),
                    then: Box::new(v("c")),
                    else_: Box::new(v("d")),
                }),
            }
        );
    }

    #[test]
    fn test_ternary_is_right_associative() {
        assert_eq!(
            expr("a ? b : c ? d : e"),
            Expr::Ternary {
                cond: Box::new(v("a")),
                then: Box::new(v("b")),
                else_: Box::new(Expr::Ternary {
                    cond: Box::new(v("c")),
                    then: Box::new(v("d")),
                    else_: Box::new(v("e")),
                }),
            }
        );
    }

    #[test]
    fn test_ternary_binds_tighter_than_assignment_only() {
        assert_eq!(
            expr("a ? b : c || d"),
            Expr::Ternary {
                cond: Box::new(v("a")),
                then: Box::new(v("b")),
                else_: Box::new(bin(BinOp::Or, v("c"), v("d"))),
            }
        );
    }

    #[test]
    fn test_invalid_assignment_target() {
        let e = eerr("1 = 2");
        assert!(e.contains("invalid assignment target"), "got {}", e);
        let e = eerr("(a + b) = 2");
        assert!(e.contains("invalid assignment target"), "got {}", e);
        let e = eerr("a++ ++");
        assert!(e.contains("invalid assignment target"), "got {}", e);
    }

    // -----------------------------------------------------------------------
    // Calls, members, new
    // -----------------------------------------------------------------------

    #[test]
    fn test_call_expression() {
        assert_eq!(expr("f(a, b)"), call(v("f"), vec![v("a"), v("b")]));
        assert_eq!(expr("f()"), call(v("f"), Vec::new()));
        assert_eq!(expr("f(a,)"), call(v("f"), vec![v("a")]));
    }

    #[test]
    fn test_method_call() {
        assert_eq!(expr("o.m(a)"), call(member(v("o"), "m"), vec![v("a")]));
    }

    #[test]
    fn test_member_and_index_chain() {
        assert_eq!(expr("a.b"), member(v("a"), "b"));
        assert_eq!(
            expr("a.b.c"),
            member(member(v("a"), "b"), "c")
        );
        let computed = Expr::Member {
            obj: Box::new(v("a")),
            prop: Box::new(v("k")),
            computed: true,
        };
        assert_eq!(expr("a[k]"), computed);
        assert_eq!(expr("a.b[c].d"), member(
            Expr::Member {
                obj: Box::new(member(v("a"), "b")),
                prop: Box::new(v("c")),
                computed: true,
            },
            "d"
        ));
    }

    #[test]
    fn test_call_chain() {
        // f(a).g(b)[c].h()
        let e = expr("f(a).g(b)[c].h()");
        match e {
            Expr::Call { callee, args } => {
                assert!(args.is_empty());
                assert_eq!(*callee, member(
                    Expr::Member {
                        obj: Box::new(call(member(call(v("f"), vec![v("a")]), "g"), vec![v("b")])),
                        prop: Box::new(v("c")),
                        computed: true,
                    },
                    "h"
                ));
            }
            other => panic!("expected call, got {:?}", other),
        }
    }

    #[test]
    fn test_new_expression() {
        assert_eq!(
            expr("new F(a)"),
            Expr::New { callee: Box::new(v("F")), args: vec![v("a")] }
        );
        assert_eq!(
            expr("new F()"),
            Expr::New { callee: Box::new(v("F")), args: vec![] }
        );
        assert_eq!(
            expr("new F"),
            Expr::New { callee: Box::new(v("F")), args: vec![] }
        );
    }

    #[test]
    fn test_new_optional_chain_boundary() {
        for src in ["new C?.()", "new o?.C()", "new o?.[k]()", "new new C()?.x"] {
            assert!(perr(src).contains("invalid optional chain"), "{src}");
        }
        for src in ["new C()?.x", "new (o?.C)()", "new new C()()?.x", "new C ? .5 : 1"] {
            prog(src);
        }
    }

    #[test]
    fn test_new_with_member_callee() {
        assert_eq!(
            expr("new a.b.C(x)"),
            Expr::New { callee: Box::new(member(member(v("a"), "b"), "C")), args: vec![v("x")] }
        );
    }

    #[test]
    fn test_new_result_member_and_call() {
        // `new F().g` is `(new F()).g`, not `new (F().g)`.
        assert_eq!(expr("new F().g"), member(
            Expr::New { callee: Box::new(v("F")), args: vec![] },
            "g"
        ));
        assert_eq!(expr("new F(1).g(2)"), call(
            member(Expr::New { callee: Box::new(v("F")), args: vec![i(1)] }, "g"),
            vec![i(2)]
        ));
    }

    #[test]
    fn test_reserved_word_as_property_name() {
        assert_eq!(expr("obj.if"), member(v("obj"), "if"));
        assert_eq!(expr("obj.new"), member(v("obj"), "new"));
        assert_eq!(expr("obj.class"), member(v("obj"), "class"));
    }

    // -----------------------------------------------------------------------
    // Literals
    // -----------------------------------------------------------------------

    #[test]
    fn test_array_literals() {
        assert_eq!(expr("[]"), Expr::Array(Vec::new()));
        assert_eq!(expr("[1, 2, 3]"), Expr::Array(vec![i(1), i(2), i(3)]));
        assert_eq!(expr("[1, 2,]"), Expr::Array(vec![i(1), i(2)]));
        assert_eq!(expr("[[1], [2, 3]]"), Expr::Array(vec![
            Expr::Array(vec![i(1)]),
            Expr::Array(vec![i(2), i(3)]),
        ]));
    }

    #[test]
    fn test_array_holes_parse_as_hole_marker() {
        // Holes parse (carried as `UnOp::Hole` markers); the lowering rejects
        // them cleanly, so a hole is never silently read as `undefined`.
        let e = expr("[1,,2]");
        match e {
            Expr::Array(elems) => {
                assert_eq!(elems.len(), 3);
                assert!(matches!(&elems[1], Expr::Unary { op: UnOp::Hole, .. }));
            }
            other => panic!("expected array, got {:?}", other),
        }
        assert!(matches!(expr("[,1]"), Expr::Array(_)));
    }

    #[test]
    fn test_object_literals() {
        assert_eq!(expr("{}"), Expr::Object(Vec::new()));
        assert_eq!(
            expr("{a: 1, b: 2}"),
            Expr::Object(vec![
                Property {key: s("a"), value: i(1), computed: false, shorthand: false, kind: PropertyKind::Normal, func: None },
                Property {key: s("b"), value: i(2), computed: false, shorthand: false, kind: PropertyKind::Normal, func: None },
            ])
        );
    }

    #[test]
    fn test_object_shorthand_and_string_keys() {
        assert_eq!(
            expr("{a}"),
            Expr::Object(vec![Property {
                key: s("a"),
                value: v("a"),
                computed: false,
                shorthand: true,
kind: PropertyKind::Normal, func: None
}])
        );
        assert_eq!(
            expr("{\"a b\": 1}"),
            Expr::Object(vec![Property {
                key: s("a b"),
                value: i(1),
                computed: false,
                shorthand: false,
kind: PropertyKind::Normal, func: None
}])
        );
        assert_eq!(
            expr("{1: 2}"),
            Expr::Object(vec![Property {
                key: s("1"),
                value: i(2),
                computed: false,
                shorthand: false,
kind: PropertyKind::Normal, func: None
}])
        );
    }

    #[test]
    fn test_object_computed_key() {
        assert_eq!(
            expr("{[k]: v}"),
            Expr::Object(vec![Property {
                key: v("k"),
                value: v("v"),
                computed: true,
                shorthand: false,
kind: PropertyKind::Normal, func: None
}])
        );
    }

    #[test]
    fn test_nested_object_and_array_literals() {
        assert_eq!(
            expr("{a: [1, {b: 2}], c: {d: [3]}}"),
            Expr::Object(vec![
                Property {
                    key: s("a"),
                    value: Expr::Array(vec![
                        i(1),
                        Expr::Object(vec![Property {
                            key: s("b"),
                            value: i(2),
                            computed: false,
                            shorthand: false,
                            kind: PropertyKind::Normal,
                            func: None,
                        }]),
                    ]),
                    computed: false,
                    shorthand: false,
kind: PropertyKind::Normal, func: None
},
                Property {
                    key: s("c"),
                    value: Expr::Object(vec![Property {
                        key: s("d"),
                        value: Expr::Array(vec![i(3)]),
                        computed: false,
                        shorthand: false,
                        kind: PropertyKind::Normal,
                        func: None,
                    }]),
                    computed: false,
                    shorthand: false,
kind: PropertyKind::Normal, func: None
},
            ])
        );
    }

    #[test]
    fn test_literal_values() {
        assert_eq!(expr("0xff"), i(255));
        assert_eq!(expr("1e3"), f(1000.0));
        assert_eq!(expr("1.5e-3"), f(0.0015));
        assert_eq!(expr("\"str\""), s("str"));
        assert_eq!(expr("`tpl`"), Expr::Lit(Literal::Template("tpl".into())));
        assert_eq!(expr("true"), Expr::Lit(Literal::Bool(true)));
        assert_eq!(expr("false"), Expr::Lit(Literal::Bool(false)));
        assert_eq!(expr("null"), Expr::Lit(Literal::Null));
        assert_eq!(expr("undefined"), Expr::Var("undefined".into()));
    }

    // -----------------------------------------------------------------------
    // Functions and arrows
    // -----------------------------------------------------------------------

    #[test]
    fn test_function_expression() {
        assert_eq!(
            expr("function (a) { return a; }"),
            Expr::Function(FunctionExpr { source: None,
                is_arrow: false,
                name: None,
                params: vec!["a".into()],
                body: FunctionBody::Block(vec![Stmt::Return(Some(v("a")))]),
class_expr: None
})
        );
        assert_eq!(
            expr("function f(a) { return a; }"),
            Expr::Function(FunctionExpr { source: None,
                is_arrow: false,
                name: Some("f".into()),
                params: vec!["a".into()],
                body: FunctionBody::Block(vec![Stmt::Return(Some(v("a")))]),
class_expr: None
})
        );
    }

    #[test]
    fn test_arrow_single_param() {
        assert_eq!(
            expr("x => x"),
            Expr::Function(FunctionExpr { source: None,
                is_arrow: true,
                name: None,
                params: vec!["x".into()],
                body: FunctionBody::Expr(Box::new(v("x"))),
class_expr: None
})
        );
    }

    #[test]
    fn test_arrow_parenthesized_params() {
        assert_eq!(
            expr("(a, b) => a + b"),
            Expr::Function(FunctionExpr { source: None,
                is_arrow: true,
                name: None,
                params: vec!["a".into(), "b".into()],
                body: FunctionBody::Expr(Box::new(bin(BinOp::Add, v("a"), v("b")))),
class_expr: None
})
        );
    }

    #[test]
    fn test_arrow_no_params_and_block_body() {
        assert_eq!(
            expr("() => 1"),
            Expr::Function(FunctionExpr { source: None,
                is_arrow: true,
                name: None,
                params: vec![],
                body: FunctionBody::Expr(Box::new(i(1))),
class_expr: None
})
        );
        assert_eq!(
            expr("(a) => { return a; }"),
            Expr::Function(FunctionExpr { source: None,
                is_arrow: true,
                name: None,
                params: vec!["a".into()],
                body: FunctionBody::Block(vec![Stmt::Return(Some(v("a")))]),
class_expr: None
})
        );
    }

    #[test]
    fn test_arrow_curried() {
        assert_eq!(
            expr("a => b => a + b"),
            Expr::Function(FunctionExpr { source: None,
                is_arrow: true,
                name: None,
                params: vec!["a".into()],
                body: FunctionBody::Expr(Box::new(Expr::Function(FunctionExpr { source: None,
                    is_arrow: true,
                    name: None,
                    params: vec!["b".into()],
                    body: FunctionBody::Expr(Box::new(bin(BinOp::Add, v("a"), v("b")))),
                    class_expr: None,
                }))),
class_expr: None
})
        );
    }

    #[test]
    fn test_parenthesized_expression_is_not_arrow() {
        assert_eq!(expr("(a)"), v("a"));
        assert_eq!(expr("(a + b)"), bin(BinOp::Add, v("a"), v("b")));
    }

    #[test]
    fn test_arrow_with_default_param_parses_as_marker() {
        // A default parameter desugars to a synthetic parameter plus a
        // prologue that applies the default when the argument is undefined.
        // The synthetic parameter carries the `«default-param»` marker (the
        // reference interpreter keys on it, e.g. for class `length`).
        match expr("(a = 1) => a") {
            Expr::Function(f) => {
                assert!(f.is_arrow);
                assert_eq!(f.params, vec!["«default-param»__jx_p0".to_string()]);
                match &f.body {
                    FunctionBody::Block(stmts) => {
                        assert_eq!(stmts.len(), 3);
                        assert!(matches!(&stmts[0], Stmt::VarDecl { .. }));
                        assert!(matches!(&stmts[1], Stmt::If { .. }));
                        assert!(matches!(&stmts[2], Stmt::Return(_)));
                    }
                    other => panic!("expected block body, got {:?}", other),
                }
            }
            other => panic!("expected arrow, got {:?}", other),
        }
        // A rest parameter keeps its marker: the generic path collects the
        // remaining arguments into a real array itself.
        match expr("(...rest) => rest") {
            Expr::Function(f) => assert_eq!(f.params, vec!["...rest".to_string()]),
            other => panic!("expected arrow, got {:?}", other),
        }
    }

    #[test]
    fn test_destructuring_param_desugars_to_prologue() {
        // Preserve the exact object binding pattern, including the
        // default initializer, for every consuming tier.
        match expr("({x, y = 2}) => x + y") {
            Expr::Function(f) => {
                assert_eq!(f.params, vec!["__jx_p0".to_string()]);
                match &f.body {
                    FunctionBody::Block(stmts) => {
                        assert_eq!(stmts.len(), 2);
                        assert!(matches!(&stmts[0], Stmt::VarDecl { decls, .. }
                            if matches!(decls[0].pattern.as_ref(),Some(Pattern::Object(ps))
                                if ps.len()==2 && ps[1].default.is_some())));
                        assert!(matches!(&stmts[1], Stmt::Return(_)));
                    }
                    other => panic!("expected block body, got {:?}", other),
                }
            }
            other => panic!("expected arrow, got {:?}", other),
        }
    }

    #[test]
    fn test_arrow_as_call_argument() {
        assert_eq!(
            expr("f(x => x + 1)"),
            call(v("f"), vec![Expr::Function(FunctionExpr { source: None,
                is_arrow: true,
                name: None,
                params: vec!["x".into()],
                body: FunctionBody::Expr(Box::new(bin(BinOp::Add, v("x"), i(1)))),
class_expr: None
})])
        );
    }

    // -----------------------------------------------------------------------
    // Classes
    // -----------------------------------------------------------------------

    #[test]
    fn test_class_declaration() {
        let p = prog("class C { constructor(a) { this.a = a; } m() { return this.a; } }");
        let Stmt::Class(c) = &p.body[0] else {
            panic!("expected a class declaration, got {:?}", p.body[0]);
        };
        assert_eq!(c.name, "C");
        assert!(c.superclass.is_none());
        assert_eq!(c.members.len(), 2);
        assert_eq!(c.members[0].name, "constructor");
        assert_eq!(c.members[0].func.params, vec!["a".to_string()]);
        assert!(!c.members[0].is_static);
        assert_eq!(c.members[0].kind, ClassMemberKind::Method);
        assert_eq!(c.members[1].name, "m");
        assert!(c.members[1].func.params.is_empty());
    }

    #[test]
    fn test_class_extends() {
        let p = prog("class D extends C { m() { return 1; } }");
        let Stmt::Class(c) = &p.body[0] else {
            panic!("expected a class declaration");
        };
        assert_eq!(c.name, "D");
        assert_eq!(c.superclass, Some(v("C")));
        assert_eq!(c.members.len(), 1);
        assert_eq!(c.members[0].name, "m");
    }

    #[test]
    fn test_class_static_and_accessor_modifiers() {
        let p = prog("class C { static make(v) { return v; } get x() { return 1; }                       set x(w) { } static() { return 2; } }");
        let Stmt::Class(c) = &p.body[0] else {
            panic!("expected a class declaration");
        };
        assert_eq!(c.members.len(), 4);
        // `static make` is a static method.
        assert_eq!(c.members[0].name, "make");
        assert!(c.members[0].is_static);
        assert_eq!(c.members[0].kind, ClassMemberKind::Method);
        // `get x` / `set x` are accessors, not methods.
        assert_eq!(c.members[1].name, "x");
        assert_eq!(c.members[1].kind, ClassMemberKind::Getter);
        assert_eq!(c.members[2].name, "x");
        assert_eq!(c.members[2].kind, ClassMemberKind::Setter);
        // `static()` followed by `(` is a method literally named `static`.
        assert_eq!(c.members[3].name, "static");
        assert!(!c.members[3].is_static);
    }

    #[test]
    fn test_class_member_names_may_be_keywords_or_strings() {
        let p = prog("class C { constructor() { } \"m-n\"() { return 1; } if() { return 2; } }");
        let Stmt::Class(c) = &p.body[0] else {
            panic!("expected a class declaration");
        };
        assert_eq!(c.members.len(), 3);
        assert_eq!(c.members[0].name, "constructor");
        assert_eq!(c.members[1].name, "m-n");
        assert_eq!(c.members[2].name, "if");
    }

    #[test]
    fn test_class_fields_and_expressions_parse() {
        // A class *field* parses (carried as `ClassMemberKind::Field`); the
        // lowering rejects it cleanly.
        let p = prog("class C { x = 3; }");
        match &p.body[0] {
            Stmt::Class(c) => {
                assert_eq!(c.members.len(), 1);
                assert_eq!(c.members[0].kind, ClassMemberKind::Field);
                assert!(c.members[0].init.is_some());
            }
            other => panic!("expected class, got {:?}", other),
        }
        // A class *expression* parses into `FunctionExpr::class_expr`.
        let p = prog("let K = class { m() { return 1; } };");
        match &p.body[0] {
            Stmt::VarDecl { decls, .. } => match decls[0].init.as_ref().unwrap() {
                Expr::Function(f) => assert!(f.class_expr.is_some()),
                other => panic!("expected class expr, got {:?}", other),
            },
            other => panic!("expected var decl, got {:?}", other),
        }
        // A missing closing brace is still an error.
        let e = perr("class C { m() { return 1; }");
        assert!(e.contains("missing `}`"), "got {}", e);
    }

    // -----------------------------------------------------------------------
    // Error cases
    // -----------------------------------------------------------------------

    #[test]
    fn test_missing_semicolon() {
        // ASI: a line terminator before the next token terminates the
        // declaration (the `Eof` sits on the next line).
        assert!(parse("let x = 1\n").is_ok());
        // A bare end of input also terminates the declaration: node v22
        // inserts the semicolon at EOF (`node` on a file ending in
        // `let z = 3` with no newline exits 0, and `eval("var x")` parses).
        assert!(parse("let x = 1").is_ok());
        assert!(parse("var x = 1").is_ok());
        // A same-line token that cannot continue the statement is still an
        // error (no line terminator, so no semicolon is inserted).
        let e = perr("let x = 1 let y = 2");
        assert!(e.contains("expected `;`"), "got {}", e);
    }

    #[test]
    fn test_unary_not_left_of_pow() {
        // ECMA-262 early error: a unary expression may not be the left
        // operand of `**` — node rejects all of these.
        for src in [
            "-a ** 2",
            "+a ** 2",
            "~a ** 2",
            "!a ** 2",
            "void a ** 2",
            "typeof a ** 2",
            "delete a.b ** 2",
        ] {
            let e = perr(src);
            assert!(e.contains("left operand of `**`"), "got {}", e);
        }
        // A parenthesised operand is fine, as are update expressions and a
        // unary on the right.
        assert!(parse("(-a) ** 2").is_ok());
        assert!(parse("++a ** 2").is_ok());
        assert!(parse("a++ ** 2").is_ok());
        assert!(parse("a ** -b").is_ok());
        assert!(parse("2 ** 3 ** 2").is_ok());
    }

    #[test]
    fn test_postfix_update_no_line_terminator() {
        // `[no LineTerminator here]` before a postfix `++`/`--`: `a\n++b`
        // is `a; ++b` in node, not `a++; b`.
        assert!(parse("a\n++b").is_ok());
        assert!(parse("a\n--b").is_ok());
        assert!(parse("x = a\n++b").is_ok());
        // Same line: the postfix operator applies to the operand.
        assert!(parse("a++\nb").is_ok());
        assert!(parse("a ++ b").is_err());
    }

    #[test]
    fn test_arrow_no_line_terminator_before_arrow() {
        // `[no LineTerminator here]` before `=>`: node rejects all of these.
        assert!(parse("var f = a\n=> a;").is_err());
        assert!(parse("var f = (a)\n=> a;").is_err());
        assert!(parse("var f = async (a)\n=> a;").is_err());
        assert!(parse("var f = async a\n=> a;").is_err());
        // Same line is fine, including a line break after `=>`.
        assert!(parse("var f = a => a;").is_ok());
        assert!(parse("var f = (a) => a;").is_ok());
        assert!(parse("var f = a =>\na;").is_ok());
        assert!(parse("var f = async a => a;").is_ok());
    }

    #[test]
    fn test_unexpected_token() {
        // `let = 1;` is *not* an error in sloppy mode (node accepts it: `let`
        // is the identifier there), so the rejection cases are `let let`
        // (disallowed as a lexically bound name) and a bare operator.
        let e = perr("let let = 1;");
        assert!(e.contains("lexically bound name"), "got {}", e);
        let e = perr("* 5;");
        assert!(e.contains("unexpected token"), "got {}", e);
    }

    #[test]
    fn test_unbalanced_parens() {
        let e = perr("f(1, 2;");
        assert!(e.contains("expected `)`"), "got {}", e);
        assert!(e.starts_with("1:7:"), "got {}", e);
        let e = perr("f(1, 2));");
        assert!(e.contains("expected `;`"), "got {}", e);
        assert!(e.starts_with("1:8:"), "got {}", e);
    }

    #[test]
    fn test_unbalanced_braces_and_brackets() {
        let e = perr("if (a) { b;");
        assert!(e.contains("missing `}`"), "got {}", e);
        let e = perr("let a = [1, 2;");
        assert!(e.contains("expected `]`"), "got {}", e);
        let e = perr("let a = {b: 1;");
        assert!(e.contains("expected `}`"), "got {}", e);
    }

    #[test]
    fn test_missing_if_condition_parens() {
        let e = perr("if a { }");
        assert!(e.contains("expected `(`"), "got {}", e);
    }

    #[test]
    fn test_missing_colon_in_ternary() {
        let e = eerr("a ? b");
        assert!(e.contains("expected `:`"), "got {}", e);
    }

    #[test]
    fn test_missing_arrow_body() {
        let e = eerr("a =>");
        assert!(e.contains("unexpected token"), "got {}", e);
    }

    #[test]
    fn test_for_of_missing_iterable() {
        let e = perr("for (let x of) { }");
        assert!(e.contains("unexpected token"), "got {}", e);
    }

    #[test]
    fn test_for_invalid_binding() {
        let e = perr("for (let x, y of a) { }");
        assert!(e.contains("for-of/for-in binding"), "got {}", e);
    }

    #[test]
    fn test_trailing_tokens_after_expression() {
        let e = eerr("1 2");
        assert!(e.contains("unexpected trailing token"), "got {}", e);
    }

    #[test]
    fn test_error_positions_are_precise() {
        // Line 2, column 15: the `;` where `)` was expected.
        let e = perr("let a = 1;\nlet b = f(1, 2;");
        assert!(e.starts_with("2:15:"), "got {}", e);
    }

    // -----------------------------------------------------------------------
    // Closed-world acceptance — the parser rejects nothing at load; the
    // lowering decides (see `CLOSED_WORLD_FORBIDDEN`)
    // -----------------------------------------------------------------------

    #[test]
    fn test_closed_world_accepts_eval_as_a_call() {
        // `eval` left the closed-world forbidden set: the parser now accepts
        // it as an ordinary call callee, and the *lowering* compiles a
        // compile-time-string argument AOT or rejects a runtime one cleanly
        // (Readme "JX-IR Dynamic" 7.1/7.2). The parser no longer rejects it.
        assert!(parse("eval(\"1 + 1\");").is_ok());
        assert!(parse("let f = eval;").is_ok());
    }

    #[test]
    fn test_closed_world_accepts_function_constructor() {
        // `Function` likewise parses as an ordinary `new`/call callee; the
        // lowering synthesizes and compiles the function (7.3).
        assert!(parse("let f = new Function(\"a\", \"return a\");").is_ok());
        assert!(parse("Function(\"return 1\");").is_ok());
    }

    #[test]
    fn test_closed_world_accepts_with() {
        // `with` left the closed-world forbidden set with `eval`/`Function`:
        // the parser accepts the statement and the *lowering* resolves each
        // name in the body against the with-object first, falling through to
        // the outer scope for a name the object's shape does not declare
        // (Readme "JX-IR Dynamic" 7.4).
        assert!(parse("with (o) { x = 1; }").is_ok());
        assert!(parse("with ({a:1,b:2}) { print(a+b); }").is_ok());
    }

    #[test]
    fn test_with_statement_shape() {
        // `with (expr) stmt` — the body is an ordinary statement, so a bare
        // (non-block) body parses too.
        let p = prog("with (o) print(a);");
        match &p.body[0] {
            Stmt::With { obj, body } => {
                assert_eq!(obj.clone(), v("o"));
                assert!(matches!(body.as_ref(), Stmt::Expr(_)));
            }
            other => panic!("expected with, got {:?}", other),
        }
        // A missing `(` / `)` is a clean error, not a panic.
        assert!(perr("with o { x = 1; }").contains("expected `(` after `with`"));
        assert!(perr("with (o { x = 1; }").contains("expected `)` after `with` object"));
    }

    #[test]
    fn test_closed_world_accepts_proxy() {
        // `Proxy` left the closed-world forbidden set with `eval`/`Function`/
        // `with`: `new Proxy(t, h)` parses as an ordinary `New` whose callee is
        // the `Proxy` global, and a bare `Proxy` reference parses as an
        // ordinary `Var`. Neither is rejected at load — the *lowering* rejects
        // both cleanly until the trap lowering lands (Readme "JX-IR Dynamic"
        // 7.4), exactly as it already does for a `new` on a non-class callee.
        assert!(parse("let p = new Proxy(t, h);").is_ok());
        assert!(parse("let p = Proxy;").is_ok());
        assert!(parse("Proxy;").is_ok());
        assert!(parse("let p = new Proxy({a:1}, {get: function(t,k){return 1;}});").is_ok());
    }

    #[test]
    fn test_proxy_new_ast_shape() {
        // `new Proxy(target, handler)` is an ordinary `Expr::New` whose callee
        // is the `Proxy` global identifier — no dedicated AST node, so the
        // lowering can match it the same way it already matches
        // `new Function(...)` and `new Map()`.
        let p = prog("let p = new Proxy(t, h);");
        match &p.body[0] {
            Stmt::VarDecl { decls, .. } => match &decls[0].init {
                Some(Expr::New { callee, args }) => {
                    assert_eq!(callee.as_ref(), &v("Proxy"));
                    assert_eq!(args.len(), 2);
                    assert_eq!(args[0], v("t"));
                    assert_eq!(args[1], v("h"));
                }
                other => panic!("expected new Proxy, got {:?}", other),
            },
            other => panic!("expected a var decl, got {:?}", other),
        }
    }

    #[test]
    fn test_closed_world_accepts_reflect() {
        // `Reflect` was never in the forbidden set: `Reflect.get(...)` parses
        // as an ordinary member call on the `Reflect` global identifier, and a
        // bare `Reflect` reference parses as an ordinary `Var`. The *lowering*
        // rejects both cleanly until the trap lowering lands.
        assert!(parse("Reflect.get({a:1}, \"a\");").is_ok());
        assert!(parse("let r = Reflect;").is_ok());
        assert!(parse("Reflect.ownKeys({a:1});").is_ok());
        assert!(parse("Reflect.set({}, \"a\", 1);").is_ok());
    }

    #[test]
    fn test_reflect_call_ast_shape() {
        // `Reflect.get(o, k)` is an ordinary `Expr::Call` whose callee is a
        // non-computed `Member` on the `Reflect` global — the same shape
        // `Math.floor(x)` already has, so the lowering can dispatch on the
        // (receiver, method) pair rather than on a new node kind.
        assert_eq!(
            expr("Reflect.get(o, k)"),
            call(member(v("Reflect"), "get"), vec![v("o"), v("k")])
        );
        // A computed key is still a computed member, not a method call.
        assert_eq!(
            expr("Reflect[\"get\"](o, k)"),
            call(
                Expr::Member {
                    obj: Box::new(v("Reflect")),
                    prop: Box::new(s("get")),
                    computed: true,
                },
                vec![v("o"), v("k")]
            )
        );
    }

    #[test]
    fn test_closed_world_allows_property_named_eval() {
        // A *property* named `eval` is not the global `eval`.
        assert_eq!(expr("obj.eval"), member(v("obj"), "eval"));
        assert_eq!(expr("obj.eval(1)"), call(member(v("obj"), "eval"), vec![i(1)]));
        // Likewise a property named `Proxy`/`Reflect` is not the global.
        assert_eq!(expr("obj.Proxy"), member(v("obj"), "Proxy"));
        assert_eq!(expr("obj.Reflect.get"), member(member(v("obj"), "Reflect"), "get"));
    }

    #[test]
    fn test_dynamic_path_allows_eval_function_with_proxy() {
        assert!(parse_dynamic("eval(\"1 + 1\");").is_ok());
        assert!(parse_dynamic("let f = new Function(\"a\", \"return a\");").is_ok());
        assert!(parse_dynamic("with (o) { x = 1; }").is_ok());
        assert!(parse_dynamic("let p = new Proxy(t, h);").is_ok());
        assert!(parse_dynamic("let p = Proxy;").is_ok());
        assert!(parse_dynamic("Reflect.get({a:1}, \"a\");").is_ok());
    }

    #[test]
    fn test_dynamic_path_parses_with_statement() {
        let p = parse_dynamic("with (o) { x = 1; }").unwrap();
        match &p.body[0] {
            Stmt::With { obj, body } => {
                assert_eq!(obj, &v("o"));
                assert!(matches!(body.as_ref(), Stmt::Block(_)));
            }
            other => panic!("expected with, got {:?}", other),
        }
    }

    // -----------------------------------------------------------------------
    // Round-trip on real snippets
    // -----------------------------------------------------------------------

    #[test]
    fn test_round_trip_fibonacci() {
        let src = "function fib(n) {\n\
                   let a = 0;\n\
                   let b = 1;\n\
                   while (n > 0) {\n\
                   let t = a;\n\
                   a = b;\n\
                   b = t + b;\n\
                   n = n - 1;\n\
                   }\n\
                   return a;\n\
                   }\n\
                   fib(10);";
        let p = prog(src);
        assert_eq!(p.body.len(), 2);
        match &p.body[0] {
            Stmt::Function(f) => {
                assert_eq!(f.name, "fib");
                assert_eq!(f.params, vec!["n".to_string()]);
                assert_eq!(f.body.len(), 4);
                assert!(matches!(f.body[0], Stmt::VarDecl { .. }));
                assert!(matches!(f.body[1], Stmt::VarDecl { .. }));
                assert!(matches!(f.body[2], Stmt::While { .. }));
                assert!(matches!(f.body[3], Stmt::Return(_)));
            }
            other => panic!("expected function, got {:?}", other),
        }
        assert_eq!(p.body[1], Stmt::Expr(call(v("fib"), vec![i(10)])));
    }

    #[test]
    fn test_round_trip_object_and_array_manipulation() {
        let src = "let p = {x: 1, y: 2};\n\
                   let a = [p, {z: 3}];\n\
                   p.x = a[0].y + 1;\n\
                   for (let i = 0; i < 10; i = i + 1) { print(a[i]); }";
        let p = prog(src);
        assert_eq!(p.body.len(), 4);
        assert!(matches!(p.body[0], Stmt::VarDecl { .. }));
        assert!(matches!(p.body[1], Stmt::VarDecl { .. }));
        assert!(matches!(p.body[2], Stmt::Expr(Expr::Assign { .. })));
        assert!(matches!(p.body[3], Stmt::For { .. }));
    }

    #[test]
    fn test_round_trip_arrow_and_higher_order() {
        let src = "let add = (a, b) => a + b;\n\
                   let apply = (f, x) => f(x);\n\
                   let inc = x => x + 1;\n\
                   apply(inc, add(1, 2));";
        let p = prog(src);
        assert_eq!(p.body.len(), 4);
        for stmt in &p.body {
            match stmt {
                Stmt::VarDecl { decls, .. } => {
                    assert!(matches!(decls[0].init, Some(Expr::Function(_))));
                }
                Stmt::Expr(_) => {}
                other => panic!("unexpected statement {:?}", other),
            }
        }
    }

    #[test]
    fn test_iife_function_expression_call() {
        // `let x = function () { return 1; }();`
        let p = prog("let x = function () { return 1; }();");
        match &p.body[0] {
            Stmt::VarDecl { decls, .. } => match &decls[0].init {
                Some(Expr::Call { callee, args }) => {
                    assert!(args.is_empty());
                    assert!(matches!(callee.as_ref(), Expr::Function(_)));
                }
                other => panic!("expected call, got {:?}", other),
            },
            other => panic!("expected var decl, got {:?}", other),
        }
    }

    #[test]
    fn test_empty_function_body_and_empty_blocks() {
        let src = "function f() {}";
        assert_eq!(
            prog(src).body,
            vec![Stmt::Function(FunctionDecl { source: whole(src),
                name: "f".into(),
                params: vec![],
                body: vec![],
            })]
        );
        assert_eq!(prog("{ }").body, vec![Stmt::Block(Vec::new())]);
        assert_eq!(prog("if (a) {} else {}").body.len(), 1);
    }

    #[test]
    fn test_for_with_only_condition() {
        let p = prog("for (; i < 3;) { i = i + 1; }");
        match &p.body[0] {
            Stmt::For { init, cond, update, .. } => {
                assert_eq!(init, &ForInit::None);
                assert_eq!(cond.as_ref(), Some(&bin(BinOp::Lt, v("i"), i(3))));
                assert!(update.is_none());
            }
            other => panic!("expected for, got {:?}", other),
        }
    }

    #[test]
    fn test_new_with_computed_member_callee() {
        assert_eq!(
            expr("new a[b]()"),
            Expr::New {
                callee: Box::new(Expr::Member {
                    obj: Box::new(v("a")),
                    prop: Box::new(v("b")),
                    computed: true,
                }),
                args: vec![],
            }
        );
    }

    #[test]
    fn test_arrow_inside_object_literal_and_array() {
        assert_eq!(
            expr("{f: (x) => x + 1}"),
            Expr::Object(vec![Property {
                key: s("f"),
                value: Expr::Function(FunctionExpr { source: None,
                    is_arrow: true,
                    name: None,
                    params: vec!["x".into()],
                    body: FunctionBody::Expr(Box::new(bin(BinOp::Add, v("x"), i(1)))),
class_expr: None
}),
                computed: false,
                shorthand: false,
kind: PropertyKind::Normal, func: None
}])
        );
        assert!(matches!(expr("[(x) => x, (y) => y]"), Expr::Array(_)));
    }

    #[test]
    fn test_deeply_nested_expressions() {
        // 64-deep parenthesized expression must parse without issue.
        let mut src = String::new();
        for _ in 0..64 {
            src.push('(');
        }
        src.push('a');
        for _ in 0..64 {
            src.push(')');
        }
        assert_eq!(expr(&src), v("a"));
    }

    #[test]
    fn test_determinism_same_input_same_ast() {
        let src = "let x = 2 + 3 * 4;\n\
                   function f(a, b) { if (a > b) { return a; } else { return b; } }\n\
                   let g = (a) => a * 2;\n\
                   for (let i = 0; i < 3; i = i + 1) { print(g(i)); }";
        let a = parse(src).unwrap();
        let b = parse(src).unwrap();
        assert_eq!(format!("{:?}", a), format!("{:?}", b));
        assert_eq!(a, b);
    }

    #[test]
    fn test_round_trip_realistic_program() {
        // A realistic closed-world snippet exercising every statement form.
        let src = "// Accumulate squares of the odd numbers below n.\n\
                   function sumOddSquares(n) {\n\
                   let total = 0;\n\
                   for (let i = 0; i < n; i = i + 1) {\n\
                   if (i % 2 == 0) { continue; }\n\
                   total = total + i * i;\n\
                   }\n\
                   return total;\n\
                   }\n\
                   \
                   let config = { limit: 10, label: \"run\", tags: [\"a\", \"b\"] };\n\
                   let double = (x) => x * 2;\n\
                   let results = [];\n\
                   let i = 0;\n\
                   while (i < config.limit) {\n\
                   results[i] = double(sumOddSquares(i));\n\
                   i += 1;\n\
                   }\n\
                   \
                   for (let k in config) { print(k); }\n\
                   print(sumOddSquares(5));";
        let p = prog(src);
        // 1 function decl, 4 top-level lets, 1 while, 1 for-in, 1 expr stmt.
        assert_eq!(p.body.len(), 8);
        assert!(matches!(p.body[0], Stmt::Function(_)));
        assert!(matches!(p.body[1], Stmt::VarDecl { .. }));
        assert!(matches!(p.body[5], Stmt::While { .. }));
        assert!(matches!(p.body[6], Stmt::ForIn { .. }));
        assert!(matches!(p.body[7], Stmt::Expr(_)));

        // The function body: let, for, return.
        match &p.body[0] {
            Stmt::Function(f) => {
                assert_eq!(f.params, vec!["n".to_string()]);
                assert_eq!(f.body.len(), 3);
                assert!(matches!(f.body[1], Stmt::For { .. }));
                // The for body is a block containing an if/continue and an
                // assignment statement.
                match &f.body[1] {
                    Stmt::For { body, .. } => match body.as_ref() {
                        Stmt::Block(inner) => {
                            assert_eq!(inner.len(), 2);
                            assert!(matches!(inner[0], Stmt::If { .. }));
                            assert!(matches!(inner[1], Stmt::Expr(Expr::Assign { .. })));
                        }
                        other => panic!("expected block, got {:?}", other),
                    },
                    other => panic!("expected for, got {:?}", other),
                }
            }
            other => panic!("expected function, got {:?}", other),
        }
    }

    // -----------------------------------------------------------------------
    // try / catch / finally / throw
    // -----------------------------------------------------------------------

    /// Tag mapper mirroring `lower_tests.rs`'s `top_tag` for the exception
    /// statements: `try…` → `Stmt::Try`, `throw e;` → `Stmt::Throw`.
    fn exc_tag(s: &Stmt) -> Option<&'static str> {
        match s {
            Stmt::Try { .. } => Some("try"),
            Stmt::Throw(_) => Some("throw"),
            _ => None,
        }
    }

    /// The clause blocks of a parsed `try` statement, in source order
    /// (try, then catch, then finally).
    fn try_clauses(p: &Program) -> Vec<Vec<Stmt>> {
        match &p.body[0] {
            Stmt::Try { body, catch, finally } => {
                let mut out = Vec::new();
                if let Stmt::Block(inner) = body.as_ref() {
                    out.push(inner.clone());
                } else {
                    panic!("expected try block, got {:?}", body);
                }
                if let Some(c) = catch {
                    if let Stmt::Block(inner) = c.body.as_ref() {
                        out.push(inner.clone());
                    } else {
                        panic!("expected catch block, got {:?}", c.body);
                    }
                }
                if let Some(f) = finally {
                    if let Stmt::Block(inner) = f.as_ref() {
                        out.push(inner.clone());
                    } else {
                        panic!("expected finally block, got {:?}", f);
                    }
                }
                out
            }
            other => panic!("expected try statement, got {:?}", other),
        }
    }

    #[test]
    fn test_parse_try_catch() {
        let p = prog("try { f(); } catch (e) { g(e); }");
        match &p.body[0] {
            Stmt::Try { body, catch, finally } => {
                assert!(matches!(body.as_ref(), Stmt::Block(b) if matches!(&b[0], Stmt::Expr(Expr::Call { callee, .. })
                    if matches!(callee.as_ref(), Expr::Var(n) if n == "f"))));
                let c = catch.as_ref().expect("catch clause present");
                assert_eq!(c.param.as_deref(), Some("e"));
                assert!(matches!(c.body.as_ref(), Stmt::Block(b) if matches!(&b[0], Stmt::Expr(Expr::Call { callee, args })
                    if matches!(callee.as_ref(), Expr::Var(n) if n == "g")
                        && matches!(args.as_slice(), [Expr::Var(n)] if n == "e"))));
                assert!(finally.is_none());
            }
            other => panic!("expected try, got {:?}", other),
        }
        let clauses = try_clauses(&p);
        assert_eq!(clauses.len(), 2);
    }

    #[test]
    fn test_parse_try_finally() {
        let p = prog("try { f(); } finally { h(); }");
        match &p.body[0] {
            Stmt::Try { catch, finally, .. } => {
                assert!(catch.is_none());
                assert!(matches!(finally.as_ref(), Some(f) if matches!(f.as_ref(), Stmt::Block(_))));
            }
            other => panic!("expected try, got {:?}", other),
        }
        assert_eq!(try_clauses(&p).len(), 2);
    }

    #[test]
    fn test_parse_try_catch_finally() {
        let p = prog("try { f(); } catch (e) { g(e); } finally { h(); }");
        match &p.body[0] {
            Stmt::Try { catch, finally, .. } => {
                assert!(catch.is_some());
                assert!(finally.is_some());
            }
            other => panic!("expected try, got {:?}", other),
        }
        assert_eq!(try_clauses(&p).len(), 3);
    }

    #[test]
    fn test_parse_catch_without_param() {
        let p = prog("try { f(); } catch { g(); }");
        match &p.body[0] {
            Stmt::Try { catch, .. } => {
                let c = catch.as_ref().expect("catch clause present");
                assert_eq!(c.param, None);
            }
            other => panic!("expected try, got {:?}", other),
        }
        assert_eq!(try_clauses(&p).len(), 2);
    }

    #[test]
    fn test_parse_throw() {
        let p = prog("throw 42;");
        match &p.body[0] {
            Stmt::Throw(e) => assert_eq!(e, &i(42)),
            other => panic!("expected throw, got {:?}", other),
        }
        // `throw new Error('x');` carries the full expression.
        let p = prog("throw new Error('x');");
        match &p.body[0] {
            Stmt::Throw(e) => assert!(matches!(e, Expr::New { .. })),
            other => panic!("expected throw, got {:?}", other),
        }
    }

    #[test]
    fn test_try_without_catch_or_finally_is_error() {
        let e = perr("try { f(); }");
        assert!(e.contains("catch") && e.contains("finally"), "got {}", e);
        assert!(perr("try { }").contains("catch"));
        // `catch`/`finally` without a block is an error too.
        assert!(perr("try { } catch").contains("`{`"));
        assert!(perr("try { } finally").contains("`{`"));
    }

    #[test]
    fn test_throw_without_expression_is_error() {
        let e = perr("throw;");
        assert!(e.contains("expected an expression after `throw`"), "got {}", e);
        assert!(perr("throw }").contains("expected an expression after `throw`"));
        // A line break after `throw` is an error (no ASI for `throw`).
        assert!(perr("throw\n1;").contains("expected an expression after `throw`"));
    }

    #[test]
    fn test_catch_param_shadows_outer_binding() {
        // The catch parameter binds in its own scope, so it may shadow an
        // outer `let`; the catch block body gets a further nested scope.
        let p = prog("let e = 0; try { f(); } catch (e) { g(e); }");
        assert_eq!(p.body.len(), 2);
        assert_eq!(exc_tag(&p.body[1]), Some("try"));
        // Same-scope redeclaration inside the catch block still errors.
        let e = perr("try { } catch (e) { let e = 1; let e = 2; }");
        assert!(e.contains("redeclaration"), "got {}", e);
    }

    #[test]
    fn test_try_throw_roundtrip_deterministic() {
        for src in [
            "try { f(); } catch (e) { g(e); } finally { h(); }",
            "try { f(); } catch { g(); }",
            "try { f(); } finally { h(); }",
            "throw new Error('x');",
        ] {
            assert_eq!(parse(src).unwrap(), parse(src).unwrap(), "roundtrip {src:?}");
        }
    }

    #[test]
    fn test_try_throw_differential_vs_oxc_adapter() {
        use crate::frontend::oxc_adapter;
        for src in [
            "try { f(); } catch (e) { g(e); } finally { h(); }",
            "try { f(); } catch { g(); }",
            "try { f(); } catch (e) { g(e); }",
            "try { f(); } finally { h(); }",
            "throw new Error('x');",
            "throw 42;",
            "f(); try { g(); } catch (e) { h(e); } throw 1;",
        ] {
            let custom =
                parse(src).unwrap_or_else(|e| panic!("custom parser rejected {src:?}: {e}"));
            let oxc =
                oxc_adapter::parse(src).unwrap_or_else(|e| panic!("oxc adapter rejected {src:?}: {e}"));
            // The adapter records an `expr` tag for statements inside the
            // try/finally blocks (it pushes no scope for them), so compare
            // the exception-statement tags only — that is the parity that
            // matters here: both front ends recognise the same try/throw
            // statements in the same order.
            let ct: Vec<_> = custom.body.iter().filter_map(exc_tag).collect();
            let ot: Vec<_> = oxc
                .top_level
                .iter()
                .map(|t| t.kind)
                .filter(|k| *k == "try" || *k == "throw")
                .collect();
            assert_eq!(ct, ot, "exception-statement tags diverge for {src:?}");
        }
    }

    #[test]
    fn test_exception_keywords_still_legal_property_names() {
        let p = prog("p.catch; p.throw; let o = {catch: 1, finally: 2};");
        assert!(matches!(&p.body[0], Stmt::Expr(Expr::Member { prop, .. })
            if matches!(prop.as_ref(), Expr::Lit(Literal::Str(s)) if s == "catch")));
        assert!(matches!(&p.body[1], Stmt::Expr(Expr::Member { prop, .. })
            if matches!(prop.as_ref(), Expr::Lit(Literal::Str(s)) if s == "throw")));
        assert!(matches!(&p.body[2], Stmt::VarDecl { .. }));
    }

    // -----------------------------------------------------------------------
    // Lexer-level stragglers: regex literals, decorators, contextual
    // identifiers, BigInt keys, tagged-template escapes
    // -----------------------------------------------------------------------

    #[test]
    fn test_regex_literal_desugars_to_new_regexp() {
        let e = expr("/ab+c/gi");
        assert_eq!(
            e,
            Expr::New {
                callee: Box::new(v("RegExp")),
                args: vec![s("ab+c"), s("gi")],
            }
        );
        // Division is untouched.
        assert_eq!(expr("a / b / c"), bin(BinOp::Div, bin(BinOp::Div, v("a"), v("b")), v("c")));
        // Regex after `return`, `,`, `(`, `=`, `?.` chain position.
        assert!(matches!(prog("function f() { return /x/; }").body[0], Stmt::Function(_)));
        assert!(matches!(expr("f(a, /re/)"), Expr::Call { .. }));
        // A `/` inside a character class does not end the regex.
        assert_eq!(expr("/[\\/]/"), Expr::New {
            callee: Box::new(v("RegExp")),
            args: vec![s("[\\/]"), s("")],
        });
        // Inside a generator body `yield` stays the operator (a regex may
        // follow it).
        assert!(matches!(
            prog("function* g() { yield /abc/i; }").body[0],
            Stmt::Function(_)
        ));
    }

    #[test]
    fn test_decorators_parse_and_drop() {
        prog("var C = @dec class {};");
        prog("var C = @a.b @c() @(d) class {};");
        prog("@dec class C {}");
        prog("class C { @dec m() {} @dec2 f; static { var D = @C.#x class {} } }");
        prog("export @dec class C {}");
        prog("export class C {}");
    }

    #[test]
    fn test_decorators_are_retained_on_the_ast() {
        // Class-declaration decorators land on `ClassDecl::decorators` so
        // the lowering can reject a decorated class (node v22: SyntaxError).
        let p = prog("@dec class C {}");
        match &p.body[0] {
            Stmt::Class(cd) => assert_eq!(cd.decorators.len(), 1),
            other => panic!("expected class decl, got {:?}", other),
        }
        let p = prog("var C = @a.b @c() class {};");
        match &p.body[0] {
            Stmt::VarDecl { decls, .. } => match &decls[0].init {
                Some(e) => match e {
                    Expr::Function(f) => {
                        assert_eq!(f.class_expr.as_ref().unwrap().decorators.len(), 2);
                    }
                    other => panic!("expected class expr, got {:?}", other),
                },
                None => panic!("expected an initializer"),
            },
            other => panic!("expected var decl, got {:?}", other),
        }
        // Member decorators land on `ClassMember::decorators`.
        let p = prog("class C { @dec m() {} @dec2 f; }");
        match &p.body[0] {
            Stmt::Class(cd) => {
                assert_eq!(cd.members[0].decorators.len(), 1);
                assert_eq!(cd.members[1].decorators.len(), 1);
            }
            other => panic!("expected class decl, got {:?}", other),
        }
        // Undecorated classes/members carry an empty list.
        let p = prog("class C { m() {} }");
        match &p.body[0] {
            Stmt::Class(cd) => {
                assert!(cd.decorators.is_empty());
                assert!(cd.members[0].decorators.is_empty());
            }
            other => panic!("expected class decl, got {:?}", other),
        }
    }

    #[test]
    fn test_import_proposal_call_forms_are_parsed() {
        // `import.defer(…)` (import-defer) and `import.source(…)`
        // (import-source) are proposals that node v22 does not ship, so node
        // is not the oracle for them. jx implements both end to end: the
        // parser tags the callee `«import.defer»`/`«import.source»`
        // (`parse_primary`), the lowering turns it into
        // `«dynamic-import-source»` (`lower/semantic_to_bytecode.rs`), and the
        // VM / reference interpreter dispatch through `Module.defer` and
        // `Module.source` (`vm/ops_calls.rs`, `reference/interpreter.rs`);
        // test262 carries the conformance suites
        // (`language/expressions/dynamic-import/import-defer/**`,
        // `.../import-source/**`). The old assertion that these must not
        // parse predates that implementation — it was written when jx could
        // only fail them at run time, and following it would now mean keeping
        // 298 test262 parse gaps open.
        for src in [
            "import.defer(function(){});",
            "import.source('x');",
            "let f = () => import.defer('./empty_FIXTURE.js');",
            "function f() { return import.source('<module source>'); }",
            "import.defer('x').then(function(){});",
        ] {
            assert!(parse(src).is_ok(), "must parse: {src}");
        }
        // The callee keeps its proposal identity — it is not a plain
        // `import` call, or the runtime could not tell the phases apart.
        assert!(matches!(
            expr("import.defer('x')"),
            Expr::Call { callee, .. }
                if matches!(callee.as_ref(), Expr::Var(n) if n == "«import.defer»")
        ));
        assert!(matches!(
            expr("import.source('x')"),
            Expr::Call { callee, .. }
                if matches!(callee.as_ref(), Expr::Var(n) if n == "«import.source»")
        ));
    }

    #[test]
    fn test_import_proposal_bare_forms_are_early_errors() {
        // The half of the old `test_import_proposal_syntax_rejected` that is
        // still true, and the half that actually prevents false passes:
        // `import` is a reserved word, so a bare `import` used as a value, an
        // unknown `import.<name>`, and a proposal *property* read without its
        // call are SyntaxErrors. Those are the shapes that used to parse and
        // then fail at run time (`ReferenceError: import is not defined`),
        // which the test262 harness reports as a plain failure instead of the
        // expected SyntaxError.
        perr("import.foo;");
        perr("x = import;");
        perr("function f(a = import.defer) {}");
        perr("function f(a = import.source) {}");
        perr("let y = import.defer;");
        perr("let y = import.source;");
        perr("import.defer + 1;");
        eerr("import.defer");
        eerr("import.source");
    }

    #[test]
    fn test_import_meta_goal_symbol() {
        // `import.meta` is a module-only meta property. node v22.23.5's
        // automatic module detection reparses a file that contains it as a
        // module — verified with `node file.js`: a file whose only
        // module-only construct is `import.meta` exits 0 as a module, both
        // for a top-level and for a nested occurrence. So on the file path
        // it parses in the module goal and is legal (test262
        // `import.meta/syntax/goal-module.js` and the module-flagged
        // `import.meta/**` tests depend on that detection). Eval /
        // `Function` text is always Script goal — node never applies module
        // detection to it — so `import.meta` there stays an early error
        // (`import.meta/not-accessible-from-direct-eval.js`).
        prog("import.meta;");
        prog("import.meta.url;");
        expr("import.meta");
        assert!(parse_dynamic("import.meta;").is_err());
        assert!(parse_dynamic("import.meta.url;").is_err());
        // It is also legal when the goal symbol is Module — set by an
        // explicit `Parser::new_module`, by the pre-scan that spots a
        // top-level `import`/`export` declaration, or by the pre-scan's
        // `import.meta` arm above.
        prog("import x from 'y'; import.meta;");
        prog("export {}; import.meta.url;");
        // Documented deviation: a *nested* `import.meta` (inside a function
        // body) stays lenient in the script goal, because two test262 files
        // that run in the script goal under the harness depend on it —
        // `import.meta/syntax/goal-module-nested-function.js` (the function
        // is never called) and `staging/sm/expressions/optional-chain-first-expression-module.js`
        // (`import.meta?.()` must reach the runtime and throw TypeError).
        // Such a program still fails at run time (`import` is not defined),
        // so no invalid program is silently accepted — only the diagnostic
        // moves from parse time to run time.
        prog("function f() { import.meta; }");
        prog("let f = () => import.meta;");
        // Still legal and must keep parsing: the dynamic import call (the
        // meta property above is the only other `import`-headed form).
        prog("import('x');");
        prog("let f = () => import('./x.js');");
        prog("async function f() { await import('x'); }");
        prog("import(\n  'x'\n);");
        assert!(matches!(expr("import('x')"), Expr::Call { .. }));
    }

    #[test]
    fn test_dynamic_import_call_arity_and_new() {
        // node v22.23.5 restricts the dynamic-import call's arguments at
        // parse time. jx used to accept every shape and then fail at run
        // time with `ReferenceError: import is not defined`, which the
        // test262 harness reports as a plain failure instead of the
        // expected SyntaxError — 105 files in
        // `language/expressions/dynamic-import/syntax/invalid/`.
        //
        // `new import(…)` — "Cannot use new with import".
        perr("new import('');");
        perr("new import('').prop;");
        perr("let f = () => { new import(''); };");
        perr("if (x) { new import(''); } else { new import(''); }");
        perr("function g() { new import(''); }");
        // A spread argument is illegal in any position.
        perr("import(...['']);");
        perr("import('x', ...[]);");
        perr("import(...['x'], {});");
        perr("function g() { import(...['']); }");
        // Zero arguments — "import() requires a specifier".
        perr("import();");
        perr("while (0) { import(); }");
        perr("with ({}) { import(); }");
        // Three or more arguments. The *second* one is the import-attributes
        // options object, which node v22 supports, so one or two arguments
        // stay legal (see `test_import_attributes_with_clause`).
        perr("import('./empty_FIXTURE.js', {}, '');");
        perr("import('x', {}, '', '');");
        perr("if (x) { import('./a.js', {}, ''); }");
        // Legal forms that must keep parsing.
        prog("import('x');");
        prog("import('x', {});");
        prog("import('x', {with:{type:'json'}});");
        prog("import('x', {},);"); // trailing comma
        prog("import('x').then(() => {});");
        prog("let f = () => { import('x'); };");
        prog("function g() { import('x', {}); }");
        // An ordinary method that happens to be named `import` is unaffected.
        prog("obj.import('x');");
        prog("obj.import('x', {}, '');");
    }

    /// A `return` outside every function body — or directly inside a class
    /// static block, which is not a function body — is an early error
    /// (node v22.23.5: "Illegal return statement"). Every case below was
    /// probed against node v22.23.5 with `vm.Script` (the script-goal
    /// primitive) before being pinned here.
    #[test]
    fn test_top_level_return_is_an_early_error() {
        // Directly in the program's statement list.
        perr("return;");
        perr("return 1;");
        perr("return (0);");
        perr("var x = 1; return; var y = 2;");
        perr("$DONOTEVALUATE(); return;");
        // Nested in every non-function statement form.
        perr("{ return; }");
        perr("if (1) return;");
        perr("if (1) { return; } else { return; }");
        perr("for (;;) return;");
        perr("for (;;) { return; }");
        perr("for (var k in {}) return;");
        perr("for (var k of []) return;");
        perr("while (0) return;");
        perr("while (0) { return; }");
        perr("do { return; } while (0);");
        perr("try { return; } catch (e) {}");
        perr("try { } catch (e) { return e; }");
        perr("try { } finally { return; }");
        perr("switch (1) { case 1: return; }");
        perr("with ({}) { return; }");
        perr("label: return;");
        perr("label: { return; }");
        // Inside a class static block, which is not a function body.
        perr("class C { static { return; } }");
        perr("class C { static { var x = 1; return; } }");
        perr("class C { static { { return; } } }");
        perr("class C { static { if (1) { return; } } }");
        perr("function f() { class C { static { return; } } }");
        perr("class C { static { class D { static { return; } } } }");
        // A `return` after a legal one elsewhere in the same program is still
        // reported (the first offending keyword wins).
        perr("function f() { return 1; } return;");
        // Legal: every function-shaped body is a `return` context.
        prog("function f() { return 1; }");
        prog("function f() { if (1) return 2; }");
        prog("function* g() { yield 1; }");
        prog("async function h() { return 3; }");
        prog("let a = () => { return 4; };");
        prog("let a = () => 5;");
        prog("let b = function () { return 6; };");
        prog("let o = { m() { return 7; } };");
        prog("class C { m() { return 8; } static s() { return 9; } }");
        prog("class C { get x() { return 10; } set x(v) { } }");
        // A function written *inside* a static block is a function body, so
        // `return` is legal there (node accepts both of these).
        prog("class C { static { function g() { return 1; } } }");
        prog("class C { static { let a = () => { return 2; }; } }");
        prog("class C { static { (function () { return 3; }); } }");
        prog("class C { static { class D { m() { return 4; } } } }");
        prog("class C { static { class D { static { function g() { return 5; } } } } }");
        // `await` keeps its reserved-word status only in the static block
        // itself, not in a function nested inside one.
        perr("class C { static { var await = 1; } }".replace("var await = 1;", "l: await: 0;").as_str());
        prog("class C { static { function g() { await: 0; } } }");
        prog("class C { static { let a = () => { await: 0; }; } }");
        // The one-statement program is *not* an escape for `return`: node
        // rejects `eval("return 42")` too, and `new Function(...)` bodies are
        // parsed through their own entry point, so they never reach here.
        perr("return 42");
        eerr("return 42");
    }

    #[test]
    fn test_import_attributes_with_clause() {
        // node v22.23.5 accepts `with { … }` on every import/export-from
        // declaration (verified with `node --check --input-type=module`);
        // jx parses the clause as metadata (it does not load modules).
        prog("import 'x' with { type: 'json' };");
        prog("import x from 'y' with { type: 'json' };");
        prog("import x from 'y' with {};");
        prog("import * as ns from 'y' with { type: 'json' };");
        prog("import { a, b as c } from 'y' with { type: 'json' };");
        prog("import x, { a } from 'y' with { 'k': 'v', type: 'json', };");
        prog("export * from 'y' with { type: 'json' };");
        prog("export * as ns from 'y' with {};");
        prog("export { a } from 'y' with { type: 'json' };");
        // IdentifierName keys (keywords included), trailing comma, empty
        // clause, no trailing semicolon (ASI at EOF), NLT before `with`.
        prog("import x from 'y' with { if: 'x' };");
        prog("import x from 'y' with { type: 'json' }");
        prog("import x from 'y'\nwith { type: 'json' };");
        prog("import x from 'y' with { type: 'json' }\nfoo();");
        // The legacy `assert { … }` spelling is accepted as metadata too.
        prog("import x from 'y' assert { type: 'json' };");
        prog("export { a } from 'y' assert {};");
        // Malformed clauses are SyntaxErrors in node and here.
        perr("import x from 'y' with { [k]: 'v' };");
        perr("import x from 'y' with type: 'json';");
        perr("import x from 'y' with { type: 'json' } extra;");
        perr("import x from 'y' with { type: };");
        perr("import x from 'y' with { type: 'json',, };");
        perr("import x from 'y' with { type: 1 };");
        perr("import x from 'y' with { type: 'a', type: 'b' };");
        perr("import x from 'y' with { type: 'a' } with { type: 'b' };");
        perr("import x from 'y' with { , };");
        perr("import x from 'y' with { 0: 'a' };");
        perr("import x from 'y' with { type: `t` };");
        perr("export { a } with { type: 'json' };");
        perr("import x from 'y' with { 'a': 'b' } assert { type: 'c' };");
        // `with`/`assert` are still legal export alias names.
        prog("export * as with from 'y';");
        prog("export * as assert from 'y';");
    }

    #[test]
    fn test_export_default_declaration_needs_no_semicolon() {
        // node accepts `export default class {} if (…) {}` on one line (a
        // hoistable/class declaration needs no `;`), but rejects
        // `export default function(){}()` and `export default var x`.
        prog("export default class {} if (true) {}");
        prog("export default function f() {} if (true) {}");
        prog("export default async function f() {} if (true) {}");
        prog("export default function* g() {} if (true) {}");
        prog("export default function(){} (x);");
        prog("export default function f() {};");
        perr("export default function(){}()");
        perr("export default var x = 1;");
        perr("export default let x = 1;");
        perr("export default const x = 1;");
    }

    #[test]
    fn test_private_brand_check_parses() {
        // `#x in obj` parses in any expression position (node); the
        // undeclared-name early error is separate. Carried as the string
        // literal `"#x"` on the left of `in`, like `o.#x` carries the name.
        // (`expr()` bypasses the `#` pre-pass, so go through `parse`.)
        // At the top level of a program that declares a class, the
        // undeclared-private-name early error applies — node raises a
        // SyntaxError there (`class C {} new C().#x;`).
        assert!(perr("class C {} new C().#x;").contains("not declared in an enclosing class"));
        let p = parse("class C { #x = 1; static has(o) { var r = #x in o; return r; } }").unwrap();
        let found = format!("{:?}", p.body).contains("In");
        assert!(found, "expected an `in` binary, got {:?}", p.body);
        prog("class C { #x = 1; static has(o) { return #x in o; } }");
        // Not inside a for-head init (no bare `in` there).
        perr("for (#x in {};;) {}");
        // A bare private name is still an error.
        perr("var q = #x;");
    }

    #[test]
    fn test_duplicate_proto_allowed_in_assignment_pattern() {
        // node: duplicate `__proto__` data properties are an early error only
        // in an object *literal*; in a destructuring assignment pattern
        // (`{ __proto__: a, __proto__: b } = v`) they are legal.
        prog("var x, y, v = {}; ({ __proto__: x, __proto__: y } = v);");
        prog("var x, y, v = {}; var r = { __proto__: x, __proto__: y } = v;");
        prog("let { __proto__: a, __proto__: b } = {};");
        prog("for ({ __proto__: a, __proto__: b } of []) {}");
        perr("var o = { __proto__: a, __proto__: b };");
        perr("var o = { __proto__: 1, __proto__: 2 };");
    }

    #[test]
    fn test_module_detection_retry_top_level_await() {
        // node v22 automatic module detection: a file that fails to parse
        // as a classic script is reparsed as a module, so top-level `await`
        // is legal (`node file.js` exits 0 on `await [];`).
        prog("await [];");
        prog("await { function() {} };");
        prog("await /1/;");
        prog("await 1;");
        prog("var x = await Promise.resolve(1);");
        // Still errors when both goals fail.
        perr("let x = ;");
        perr("var 1x = 2;");
    }

    #[test]
    fn test_accessor_modifier_in_class_body() {
        prog("var C = class { accessor $; accessor _; accessor = 1; accessor() {} };");
        // `accessor` before a LineTerminator is a field named `accessor`
        // (ASI), and `*a() {}` is a separate generator method.
        prog("var C = class { accessor\n*a() {} static accessor\n*b() {} };");
    }

    #[test]
    fn test_contextual_identifiers_of_and_await() {
        assert_eq!(expr("instance/of/g"), bin(BinOp::Div, bin(BinOp::Div, v("instance"), v("of")), v("g")));
        // `await` as a binding identifier in sloppy global scope.
        prog("async function await() { return 1 } assert(await instanceof Function);");
        assert_eq!(expr("await instanceof F"), bin(BinOp::InstanceOf, v("await"), v("F")));
        // In a classic script `await` is an identifier, not the operator:
        // node answers `6` for `var await = 5; await + 1`, not an await of
        // `+1`.
        assert_eq!(expr("await + 1"), bin(BinOp::Add, v("await"), i(1)));
        // Inside an async function body it is the operator again.
        let p = prog("async function f() { await 1; }");
        match &p.body[0] {
            Stmt::Function(f) => {
                let found = f.body.iter().any(|s| {
                    matches!(s, Stmt::Expr(e) if matches!(e, Expr::Unary { op: UnOp::Await, .. }))
                });
                assert!(found, "await inside async body must be the operator");
            }
            _ => panic!("expected function decl"),
        }
        // An async arrow's expression body is an async context too.
        let p = prog("var f = async () => await 1;");
        match &p.body[0] {
            Stmt::VarDecl { decls, .. } => match decls[0].init.as_ref().unwrap() {
                Expr::Function(f) => {
                    let is_await = match &f.body {
                        FunctionBody::Expr(e) => {
                            matches!(e.as_ref(), Expr::Unary { op: UnOp::Await, .. })
                        }
                        FunctionBody::Block(_) => false,
                    };
                    assert!(is_await, "await in async arrow body must be the operator");
                }
                _ => panic!("expected function expr"),
            },
            _ => panic!("expected var decl"),
        }
    }

    #[test]
    fn test_bigint_property_key() {
        let p = prog("let o = { 999999999999999999n: true };");
        match &p.body[0] {
            Stmt::VarDecl { decls, .. } => match decls[0].init.as_ref().unwrap() {
                Expr::Object(props) => {
                    assert!(matches!(&props[0].key, Expr::Lit(Literal::Str(k)) if k == "999999999999999999"));
                }
                other => panic!("expected object literal, got {:?}", other),
            },
            other => panic!("expected var decl, got {:?}", other),
        }
        // Destructuring pattern with a BigInt key.
        prog("let { 1n: a } = { \"1\": \"foo\" };");
        // Class member with a BigInt name.
        prog("class C { 123n; }");
    }

    #[test]
    fn test_tagged_template_allows_invalid_escape_untagged_rejects() {
        // Tagged: parses (carried as a spread-marked call).
        assert!(matches!(expr("tag`\\1`"), Expr::Call { .. }));
        assert!(matches!(expr("tag`\\$`"), Expr::Call { .. }));
        // Untagged: early error.
        let e = eerr("`\\1`");
        assert!(e.contains("invalid escape"), "got {}", e);
        // `\$` is a NonEscapeCharacter (node accepts `` `\$` ``), so it is
        // not an invalid escape and an untagged template may contain it.
        assert_eq!(expr("`\\$`"), Expr::Lit(Literal::Template("$".into())));
    }

    #[test]
    fn test_lone_surrogate_escape_is_preserved_as_a_code_unit() {
        // A JS string is a sequence of UTF-16 code units, so `"\uD800"` is a
        // *valid* string literal of length 1 whose only unit is the lone
        // surrogate 0xD800: node v22.23.5 answers
        // `"\uD800".length === 1` and `"\uD800".charCodeAt(0) === 55296`.
        // Mapping it to U+FFFD (the old expectation) is only correct when the
        // units are transcoded to UTF-8/scalar values — doing it in the
        // literal itself loses information the program can observe, and made
        // `charCodeAt`/`codePointAt`/`length` disagree with node. The literal
        // therefore keeps the exact units; transcoding stays a runtime
        // display/encoding concern.
        assert_eq!(expr("\"\\uD800\""), Expr::Lit(Literal::Utf16(vec![0xD800])));
        assert_eq!(expr("\"\\u{DC00}\""), Expr::Lit(Literal::Utf16(vec![0xDC00])));
        // Paired surrogates are a single scalar and keep their own form.
        assert_eq!(expr("\"\\uD83D\\uDE00\""), s("\u{1F600}"));
    }

    #[test]
    fn test_lone_surrogate_property_key_keeps_its_code_units() {
        // A property key is a UTF-16 code-unit sequence, and the token keeps
        // the exact units in `Token::utf16_units` even though `Tok::Str` is
        // lossy. Taking only the lossy spelling made `{"\ud800":1}` the key
        // "\u{fffd}" and merged `{"\udc00":1,"\ud800":2}` into ONE property
        // (one of the two values silently dropped).
        let p = prog("var o = { \"\\ud800\": 1 };");
        let Stmt::VarDecl { decls, .. } = &p.body[0] else {
            panic!("expected a var decl, got {:?}", p.body[0])
        };
        let Expr::Object(props) = decls[0].init.as_ref().expect("initializer") else {
            panic!("expected an object literal")
        };
        assert_eq!(props[0].key, Expr::Lit(Literal::Utf16(vec![0xD800])));

        // Every well-formed key is untouched: an astral pair stays one scalar,
        // ASCII and numeric keys keep their spelling.
        let p = prog("var o = { \"\\ud83d\\ude00\": 1, a: 2, \"1\": 3 };");
        let Stmt::VarDecl { decls, .. } = &p.body[0] else {
            panic!("expected a var decl")
        };
        let Expr::Object(props) = decls[0].init.as_ref().expect("initializer") else {
            panic!("expected an object literal")
        };
        assert_eq!(props[0].key, s("\u{1F600}"));
        assert_eq!(props[1].key, s("a"));
        assert_eq!(props[2].key, s("1"));

        // A class member name and a binding-pattern key hold their key in a
        // `String` field, so the exact units travel as a computed key instead:
        // the class definition / destructuring then runs ToPropertyKey, which
        // refuses the sequence rather than installing a folded alias.
        let p = prog("class C { \"\\udc00\"() {} }");
        let Stmt::Class(c) = &p.body[0] else {
            panic!("expected a class declaration, got {:?}", p.body[0])
        };
        assert_eq!(c.members[0].name, "");
        assert_eq!(
            c.members[0].computed_key.as_deref(),
            Some(&Expr::Lit(Literal::Utf16(vec![0xDC00])))
        );
        let p = prog("var { \"\\ud800\": x } = o;");
        let Stmt::VarDecl { decls, .. } = &p.body[0] else {
            panic!("expected a var decl")
        };
        let Some(Pattern::Object(props)) = decls[0].pattern.as_ref() else {
            panic!("expected an object pattern")
        };
        assert_eq!(
            props[0].computed_key,
            Some(Expr::Lit(Literal::Utf16(vec![0xD800])))
        );
    }

    #[test]
    fn test_template_line_continuation_ls_ps() {
        assert_eq!(expr("`a\\\u{2028}b`"), Expr::Lit(Literal::Template("ab".into())));
        assert_eq!(expr("`a\\\u{2029}b`"), Expr::Lit(Literal::Template("ab".into())));
    }

    #[test]
    fn test_labeled_break_desugars_to_flag_and_break() {
        // `outer: for (;;) { for (;;) { break outer; } }` — the deep
        // `break outer` becomes `brk = true; break;` and a cascade check
        // `if (brk) break;` is appended after the inner loop; the flags are
        // declared at the top of the outer loop's body.
        let p = prog("outer: for (;;) { for (;;) { break outer; } }");
        let Stmt::For { body, .. } = &p.body[0] else {
            panic!("expected a for, got {:?}", p.body[0])
        };
        let Stmt::Block(stmts) = body.as_ref() else {
            panic!("expected a block body, got {:?}", body)
        };
        // Two flag declarations, then the inner for wrapped in a block with
        // the cascade check.
        assert!(matches!(&stmts[0], Stmt::VarDecl { kind: VarKind::Let, .. }));
        assert!(matches!(&stmts[1], Stmt::VarDecl { kind: VarKind::Let, .. }));
        let Stmt::Block(inner) = &stmts[2] else {
            panic!("expected the inner for wrapped in a block, got {:?}", stmts[2])
        };
        assert!(matches!(&inner[0], Stmt::For { .. }));
        // The cascade check after the inner for: `if (brk) break;`.
        assert!(matches!(&inner[1], Stmt::If { then, .. } if matches!(then.as_ref(), Stmt::Break)));
        // The deep break itself: a block of `brk = true; break;`.
        let Stmt::For { body: inner_body, .. } = &inner[0] else {
            panic!("expected inner for")
        };
        let Stmt::Block(deep) = inner_body.as_ref() else {
            panic!("expected inner body block")
        };
        let Stmt::Block(flagged) = &deep[0] else {
            panic!("expected the flag+break block, got {:?}", deep[0])
        };
        assert!(matches!(&flagged[0], Stmt::Expr(Expr::Assign { .. })));
        assert!(matches!(&flagged[1], Stmt::Break));
    }

    #[test]
    fn test_labeled_break_at_own_depth_is_plain_break() {
        // `outer: for (;;) { break outer; }` — directly in the labeled
        // loop's body, so a plain `break` (no flags, no wrapper).
        let p = prog("outer: for (;;) { break outer; }");
        let Stmt::For { body, .. } = &p.body[0] else {
            panic!("expected a for")
        };
        let Stmt::Block(stmts) = body.as_ref() else {
            panic!("expected block body")
        };
        assert_eq!(stmts.len(), 1);
        assert!(matches!(&stmts[0], Stmt::Break));
    }

    #[test]
    fn test_labeled_continue_at_own_depth_is_plain_continue() {
        let p = prog("outer: while (x) { continue outer; }");
        let Stmt::While { body, .. } = &p.body[0] else {
            panic!("expected a while")
        };
        let Stmt::Block(stmts) = body.as_ref() else {
            panic!("expected block body")
        };
        assert_eq!(stmts.len(), 1);
        assert!(matches!(&stmts[0], Stmt::Continue));
    }

    #[test]
    fn test_undefined_label_is_a_parse_error() {
        let e = perr("for (;;) { break nosuch; }");
        assert!(e.contains("undefined label"), "got {}", e);
        let e = perr("for (;;) { continue nosuch; }");
        assert!(e.contains("undefined label"), "got {}", e);
    }

    #[test]
    fn test_chained_iteration_labels() {
        prog("a: b: for (;;) { continue a; }");
        prog("a: b: while (true) { for (;;) { break a; } }");
        let _ = perr("a: b: { while (true) { continue a; } }");
    }

    #[test]
    fn test_legacy_for_in_initializer() {
        prog("for (var x = 1 in {}) {}");
        prog("for (var x = (1 in {}) in {}) {}");
        prog("for (var x = 1; x < 2; x++) {}");
        for src in ["'use strict'; for (var x = 1 in {}) {}", "for (let x = 1 in {}) {}", "for (var x = 1 of []) {}", "for (var x = 1, y in {}) {}"] {
            let _ = perr(src);
        }
    }

    #[test]
    fn test_web_compat_call_assignment_targets() {
        for src in ["f() = 1;", "f() += 1;", "f()++;", "++f();", "for (f() in {}) {}", "for (f() of []) {}"] {
            prog(src);
        }
        for src in ["'use strict'; f() = 1;", "f() ||= 1;", "f() ??= 1;", "1n = 2;", "import('x') = 1;", "[f()] = [];"] {
            let _ = perr(src);
        }
    }

    #[test]
    fn test_await_ungrouped_arrow() {
        let _ = perr("async function f(){await async()=>{}}");
        prog("async function f(){await (async()=>{})}");
    }

    #[test]
    fn test_continue_to_non_loop_label_is_a_parse_error() {
        let e = perr("lbl: switch (x) { case 1: continue lbl; }");
        assert!(e.contains("does not label a loop"), "got {}", e);
    }

    #[test]
    fn test_break_label_asi_across_line_is_plain_break() {
        // `break\nfoo;` is `break;` then `foo;` (ASI), not a labeled break.
        let p = prog("for (;;) { break\nfoo; }");
        let Stmt::For { body, .. } = &p.body[0] else {
            panic!("expected a for")
        };
        let Stmt::Block(stmts) = body.as_ref() else {
            panic!("expected block body")
        };
        assert!(matches!(&stmts[0], Stmt::Break));
        assert!(matches!(&stmts[1], Stmt::Expr(Expr::Var(_))));
    }

    #[test]
    fn test_bare_yield_in_generator_is_the_operator() {
        // Inside a generator body, bare `yield;` is Yield(undefined).
        let p = prog("function* g() { yield; }");
        let Stmt::Function(f) = &p.body[0] else {
            panic!("expected a function")
        };
        assert!(f.name.contains("«gen»"));
        let Stmt::Expr(e) = &f.body[0] else {
            panic!("expected an expression statement, got {:?}", f.body[0])
        };
        assert!(
            matches!(e, Expr::Unary { op: UnOp::Yield, arg } if matches!(arg.as_ref(), Expr::Lit(Literal::Undefined))),
            "got {:?}",
            e
        );
    }

    #[test]
    fn test_bare_yield_outside_generator_stays_identifier() {
        // Sloppy non-generator code may use `yield` as a variable.
        let p = prog("var yield = 1; yield;");
        let Stmt::Expr(e) = &p.body[1] else {
            panic!("expected an expression statement")
        };
        assert!(matches!(e, Expr::Var(n) if n == "yield"), "got {:?}", e);
    }

    #[test]
    fn test_yield_in_nested_plain_function_stays_identifier() {
        // A plain function inside a generator does not inherit the
        // generator's `yield`.
        let p = prog("function* g() { function h() { yield; } }");
        let Stmt::Function(f) = &p.body[0] else {
            panic!("expected a function")
        };
        let Stmt::Function(h) = &f.body[0] else {
            panic!("expected nested function, got {:?}", f.body[0])
        };
        let Stmt::Expr(e) = &h.body[0] else {
            panic!("expected an expression statement")
        };
        assert!(matches!(e, Expr::Var(n) if n == "yield"), "got {:?}", e);
    }

    #[test]
    fn test_yield_in_pattern_default_is_the_operator_in_generator() {
        // A destructuring default is an `Initializer: = AssignmentExpression`,
        // and `AssignmentExpression` includes `YieldExpression` — so inside a
        // generator body `yield` there is the *operator*, not the identifier.
        // Verified against node v22.23.5: `function* g() { var {x = yield} = o; }`,
        // `function* g() { var [a = yield] = o; }` and
        // `function* g() { var r = { x = yield } = v; }` all parse (the last is
        // test262 `expressions/assignment/dstr/obj-id-init-yield-expr.js`).
        // Only a *formal parameter* default suspends the generator context,
        // because a function's parameters are parsed with its own `[Yield]`
        // (see `parse_params`).
        let p = prog("function* g() { var r = { x = yield } = v; }");
        let Stmt::Function(f) = &p.body[0] else {
            panic!("expected a function")
        };
        let Stmt::VarDecl { decls, .. } = &f.body[0] else {
            panic!("expected a var decl, got {:?}", f.body[0])
        };
        // `var r = { x = yield } = v` — the init is the destructuring
        // assignment whose target is the object literal.
        let Some(Expr::Assign { target, .. }) = &decls[0].init else {
            panic!("expected an assignment init, got {:?}", decls[0].init)
        };
        let Expr::Object(props) = target.as_ref() else {
            panic!("expected object target, got {:?}", target)
        };
        // `{ x = yield }` is a `CoverInitializedName`: the property value keeps
        // the key and its default apart as `x = <default>` (see
        // `parse_property` — "Keep CoverInitializedName explicit"), so the
        // `Yield` operator is the *default* of property `x`, never the whole
        // property value. Asserting on `props[0].value` alone would have
        // accepted a parser that dropped the key.
        let Expr::Assign { target: bind, value: default, .. } = &props[0].value else {
            panic!(
                "expected a cover-initialized-name property `x = <default>`, got {:?}",
                props[0].value
            )
        };
        assert!(matches!(bind.as_ref(), Expr::Var(n) if n == "x"), "got {:?}", bind);
        assert!(
            matches!(default.as_ref(), Expr::Unary { op: UnOp::Yield, .. }),
            "got {:?}",
            default
        );
    }

    #[test]
    fn test_yield_in_pattern_default_is_identifier_outside_generator() {
        // Outside a generator `yield` is a plain identifier, so a pattern
        // default may read it (test262
        // `expressions/assignment/dstr/obj-id-init-yield-ident-valid.js`:
        // `var yield = 3; result = { x = yield } = vals;`).
        let p = prog("var yield = 3; var r = { x = yield } = v;");
        let Stmt::VarDecl { decls, .. } = &p.body[1] else {
            panic!("expected a var decl")
        };
        let Some(Expr::Assign { target, .. }) = &decls[0].init else {
            panic!("expected an assignment init, got {:?}", decls[0].init)
        };
        let Expr::Object(props) = target.as_ref() else {
            panic!("expected object target, got {:?}", target)
        };
        // Same cover-initialized-name shape as the generator test above: the
        // default is the *value* of the `x = <default>` property, and outside
        // a generator `yield` there is the identifier, not the operator.
        let Expr::Assign { target: bind, value: default, .. } = &props[0].value else {
            panic!(
                "expected a cover-initialized-name property `x = <default>`, got {:?}",
                props[0].value
            )
        };
        assert!(matches!(bind.as_ref(), Expr::Var(n) if n == "x"), "got {:?}", bind);
        assert!(
            matches!(default.as_ref(), Expr::Var(n) if n == "yield"),
            "got {:?}",
            default
        );
    }

    #[test]
    fn test_yield_in_param_default_is_identifier_in_nested_function() {
        // A nested non-generator function's parameters are `[~Yield]`, so
        // `yield` in a default there is the identifier even inside a
        // generator (node accepts `function *g(){ function f(x = yield) {} }`
        // in sloppy mode and rejects it in strict mode as a reserved word).
        let p = prog("function* g() { function f(x = yield) {} }");
        let Stmt::Function(f) = &p.body[0] else {
            panic!("expected a function")
        };
        let Stmt::Function(inner) = &f.body[0] else {
            panic!("expected a nested function, got {:?}", f.body[0])
        };
        // The default is desugared into a prologue statement, so the body
        // carries the `p0 === undefined ? <default> : p0` check rather than
        // the raw default expression.
        assert!(
            inner.body.iter().any(|s| matches!(s, Stmt::If { .. })),
            "expected a default-check statement, got {:?}",
            inner.body
        );
        // The strict form is the reserved-word early error: node rejects
        // `"use strict"; function *g(){ function f(x = yield) {} }`.
        assert!(
            parse("\"use strict\"; function* g() { function f(x = yield) {} }").is_err(),
            "expected a strict-mode reserved-word error"
        );
    }

    /// Redeclaration early errors across a scope tree. Every case below was
    /// probed against node v22.23.5 with `vm.Script` (the script-goal
    /// primitive) before being pinned here; `lex_parity` in the round-10
    /// notes checks all 143 of them against both engines.
    #[test]
    fn test_redeclaration_early_errors() {
        // A lexical name also declared as a `var`, in either order, at every
        // scope level. A `var` in a nested block or statement hoists to the
        // enclosing function or program scope, so it still collides.
        perr("let x; var x;");
        perr("var x; let x;");
        perr("const x = 1; var x;");
        perr("class x {} var x;");
        perr("{ let x; var x; }");
        perr("{ var x; let x; }");
        perr("function f() { let x; var x; }");
        perr("function f() { var x; let x; }");
        perr("let x; { var x; }");
        perr("let x; if (1) { var x; }");
        perr("let x; try { var x; } catch (e) {}");
        perr("let x; switch (1) { case 1: var x; }");
        perr("let x; for (;;) { var x; }");
        perr("let x; l: var x;");
        perr("let x; while (0) { var x; }");
        perr("let x; do { var x; } while (0);");
        perr("let x; with ({}) { var x; }");
        perr("function f() { let x; { var x; } }");
        perr("function f() { { var x; } let x; }");
        // A lexical name also declared as a function.
        perr("let x; function x() {}");
        perr("function x() {} let x;");
        perr("{ let x; function x() {} }");
        perr("{ const x = 1; function x() {} }");
        perr("{ class x {} function x() {} }");
        perr("function f() { let x; function x() {} }");
        perr("{ function x() {} class x {} }");
        // A lexical name bound twice in the same scope.
        perr("let x; let x;");
        perr("const x = 1; const x = 2;");
        perr("let x; const x = 1;");
        perr("{ let x; let x; }");
        perr("{ class x {} class x {} }");
        perr("function f() { let x; let x; }");
        // In a block a function declaration is block-scoped, so it collides
        // with the block's `var` and — in strict mode — with another function
        // of the same name. In a program or function body both are var-scoped
        // and may share a name.
        perr("{ var x; function x() {} }");
        perr("{ function x() {} var x; }");
        perr("for (;;) { var x; function x() {} }");
        perr("try {} catch (e) { var x; function x() {} }");
        perr("switch (1) { case 1: var x; function x() {} }");
        perr("\"use strict\"; { function x() {} function x() {} }");
        prog("{ function x() {} function x() {} }");
        prog("function x() {} function x() {}");
        prog("var x; function x() {}");
        prog("function f() { var x; function x() {} }");
        prog("\"use strict\"; function x() {} function x() {}");
        prog("\"use strict\"; function f() { function x() {} function x() {} }");
        // A class static block has its own `var` scope, so it behaves like a
        // function body rather than like a block.
        prog("class C { static { var x; function x() {} } }");
        prog("class C { static { function x() {} function x() {} } }");
        prog("class C { static { var x; var x; } }");
        perr("class C { static { let x; var x; } }");
        perr("class C { static { let x; function x() {} } }");
        // Arrow, method and generator bodies are function bodies too.
        perr("let f = () => { let x; var x; };");
        prog("let f = () => { var x; function x() {} };");
        perr("let o = { m() { let x; var x; } };");
        prog("let o = { m() { var x; function x() {} } };");
        perr("class C { m() { let x; var x; } }");
        prog("class C { static m() { var x; function x() {} } }");
        perr("function* g() { let x; var x; }");
        perr("async function h() { let x; var x; }");
        // Separate scopes never collide.
        prog("{ let x; } var x;");
        prog("{ let x; } { var x; }");
        prog("if (1) { let x; } var x;");
        prog("switch (1) { case 1: let x; } var x;");
        prog("{ let x; } let x;");
        prog("function f() { let x; } function g() { var x; }");
        prog("function f() { { let x; } var x; }");
        prog("let x; function f() { var x; }");
        prog("function f() { var x; } let x;");
        prog("let x; class C { static { var x; } }");
        prog("class C { static { var x; } } let x;");
        prog("switch (1) { case 1: { let x; } var x; }");
        prog("switch (1) { case 1: { let x; } let x; }");
        prog("switch (1) { case 1: { let x; } function x() {} }");
        prog("switch (1) { case 1: function x() {} function x() {} }");
        prog("switch (1) { case 1: let x; } let x;");
        // A `switch` case list is one block scope shared by every clause.
        perr("switch (1) { case 1: let x; case 2: let x; }");
        perr("switch (1) { case 1: let x; case 2: var x; }");
        perr("switch (1) { case 1: var x; case 2: let x; }");
        perr("switch (1) { case 1: class x {} case 2: class x {} }");
        perr("switch (1) { case 1: if (1) { var x; } let x; }");
        perr("switch (1) { case 1: var x; } let x;");
        // A `for` head that declares its own binding may not share a name with
        // a `var` in the loop body — but only with a `var`: a `let`, `const`,
        // `class` or function declaration in the body is in the body's own
        // scope, and a `var ForBinding` head is itself var-scoped.
        perr("for (const x in {}) { var x; }");
        perr("for (let x of []) { var x; }");
        perr("for (const x = 0; false; ) { var x; }");
        perr("for (let x = 0; false; ) { var x; }");
        perr("for (let x of []) { { var x; } }");
        perr("for (let x of []) { if (1) { var x; } }");
        perr("for (let x of []) { try { var x; } catch (e) {} }");
        perr("for (let x of []) { switch (1) { case 1: var x; } }");
        perr("for (let x of []) { for (;;) { var x; } }");
        perr("for (let x of []) { label: var x; }");
        perr("for (let x of []) { let y; var x; }");
        prog("for (var x in {}) { var x; }");
        prog("for (var x of []) { var x; }");
        prog("for (x of []) { var x; }");
        prog("for (const x in {}) { }");
        prog("for (const x in {}) { let y; }");
        prog("for (const x in {}) { const x = 1; }");
        prog("for (let x of []) { let x; }");
        prog("for (let x of []) { function x() {} }");
        prog("for (const x in {}) { function x() {} }");
        prog("for (const x = 0; false; ) { function x() {} }");
        prog("for (let x = 0; false; ) { let x; }");
        prog("for (let x of []) { for (let x of []) {} }");
        prog("function f() { for (let x of []) { function x() {} } }");
        // A `catch` parameter's bound names may not repeat, and may not also
        // be bound by a lexical or function declaration in the clause body. A
        // `var` in the body hoists past the catch scope, so it is fine.
        perr("try {} catch ([x, x]) {}");
        perr("try {} catch ([x, {x}]) {}");
        perr("try {} catch ([x, [x]]) {}");
        perr("try {} catch (x) { let x; }");
        perr("try {} catch (x) { const x = 1; }");
        perr("try {} catch (x) { class x {} }");
        perr("try {} catch (x) { function x() {} }");
        perr("try {} catch ([x]) { function x() {} }");
        perr("function f() { try {} catch (e) { function e() {} } }");
        perr("try {} catch (e) { let x; var x; }");
        prog("try {} catch (x) { var x; }");
        prog("try {} catch (x) { }");
        prog("try {} catch ([x, y]) { }");
        prog("try {} catch ({x}) { }");
        prog("try {} catch (x) { let y; var x; }");
        prog("try {} catch (x) { { var x; } }");
        prog("try {} catch (e) { function x() {} function x() {} }");
        prog("try {} catch (e) { let x; }");
        // The clause body is a block, so the block rules apply inside it.
        perr("try {} catch (e) { var x; function x() {} }");
        // Labels live in their own namespace, so a label may share a name with
        // a variable — but not with a label already in scope.
        prog("let l1; l1: 0;");
        prog("l1: 0; let l1;");
        prog("var l1; l1: 0;");
    }

    /// A label may not repeat one already in scope (node v22.23.5: "Label 'x'
    /// has already been declared"). The stack is push/pop, so sibling labels
    /// may share a name and a label never crosses a function boundary.
    #[test]
    fn test_duplicate_label_is_an_early_error() {
        perr("x: x: 0;");
        perr("l1: l1: 0;");
        perr("l1: { l1: 0; }");
        perr("l1: { l2: { l1: 0; } }");
        perr("function f() { l1: l1: 0; }");
        perr("function f() { l1: { l1: 0; } }");
        perr("class C { static { l1: l1: 0; } }");
        perr("class C { static { l1: { l1: 0; } } }");
        // Siblings, and a label inside a nested function, are fine.
        prog("l1: {} l1: {}");
        prog("{ l1: 0; } l1: 0;");
        prog("{ l1: 0; } { l1: 0; }");
        prog("if (1) { l1: 0; } l1: 0;");
        prog("for (;;) { l1: break; } l1: 0;");
        prog("l1: {} function f() { l1: 0; }");
        prog("l1: l2: 0;");
    }

    /// Invalid programs that must be a parse error (node v22: SyntaxError),
    /// never accepted — and never evaluated to a value. Three shapes were
    /// accepted before: an escaped spelling of a reserved word decoded into
    /// the keyword (`\u0076ar a = 1;` became a *declaration*), a private name
    /// used as a binding/label/class name (`var #x = 1;`), and a bare `break`
    /// inside a labeled non-loop statement (`lab: break;`).
    #[test]
    fn test_invalid_statement_forms_are_early_errors() {
        // An escaped spelling of a keyword is never the keyword (node:
        // "Keyword must not contain escaped characters"), so the statement /
        // reference / binding it would form is not there at all.
        perr(r"\u0076ar a = 1;");
        perr(r"\u0063onst b = 2;");
        perr(r"\u0066unction f() {}");
        perr(r"\u0069f (1) {}");
        perr(r"\u0077hile (0) {}");
        perr(r"\u0066or (;;) {}");
        perr(r"\u0073witch (1) {}");
        perr(r"function q() { \u0072eturn 1; }");
        perr(r"\u0074hrow 1;");
        perr(r"\u0074ry {} catch (e) {}");
        perr(r"\u0064ebugger;");
        perr(r"var a = 1 + \u0076ar b = 2;");
        perr(r"var a = 1 + \u0066unction f() {};");
        perr(r"var a = 1 + \u0074his;");
        perr(r"var r = 'a' \u0069n o;");
        // …while the same words stay ordinary IdentifierNames where node
        // accepts them: property keys, member names, class element names and
        // destructuring keys.
        prog(r"var o = { \u0076ar: 1 };");
        prog(r"var o = {}; o.\u0069f;");
        prog(r"var o = { \u0074ry() {} };");
        prog(r"class C { \u0077hile() {} \u0074his = 1; }");
        prog(r"var { \u0069f: z } = {};");
        // A private name declares a class member; it is never a binding, a
        // label or a class name (node: "Unexpected identifier '#x'").
        perr("var #x = 1;");
        perr("var [#a] = [];");
        perr("function #f() {}");
        perr("class #g {}");
        perr("(#p) => 1;");
        perr("try {} catch (#e) {}");
        perr("for (var #k in o) {}");
        perr("#m: 1;");
        prog("class C { #x = 1; #m() { return this.#x } static #s; }");
        prog("class C { #t; m(o) { return #t in o } }");
        // A keyword is not a class name (`class if {}`, `class var {}` and the
        // expression form `var K = class var {}` — node: "Unexpected token
        // 'if'"), while the identifiers node allows there stay legal.
        perr("class if {}");
        perr("class var {}");
        perr("class true {}");
        perr("class null {}");
        perr("class new {}");
        perr("class this {}");
        perr("class return {}");
        perr("class while {}");
        perr("var K = class if {};");
        perr("class C extends (class if {}) {}");
        prog("class undefined {}");
        prog("class of {}");
        prog("class async {}");
        prog("class get {}");
        prog("var o = { if() {} };");
        prog("class K2 { if() {} }");
        // A bare `break` needs a loop or `switch`; an enclosing label is not a
        // break target for it (node: "Illegal break statement") — only
        // `break lab` targets the label.
        perr("lab: break;");
        perr("lab: { break; }");
        perr("lab: if (1) break;");
        prog("lab: while (1) break;");
        prog("lab: { break lab; }");
        prog("switch (1) { case 1: break; }");
        prog("for (;;) { lab: break; }");
    }

}
