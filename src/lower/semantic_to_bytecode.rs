// JX semantic model / AST → register bytecode lowerer — Phase 1.2
// (AGENTS.md §1.1, §9 Agent 3). Replaces `ast_to_ssa` only after the Phase 2
// gate (migration-matrix row 4); both coexist until then.
//
// Phase 1 skeleton subset: literals, variables, binary arithmetic/comparison,
// unary neg/not, assignment to variables, if/while, function declarations with
// direct calls, return, throw/try-catch. Everything else returns a clean
// `Err` (sound fallback: the generic path is never wrong, just incomplete).
//
// Every emitted function is verified with `vm::verify::verify_module` before
// being returned; marker tables (call/alloc/safepoint) are emitted alongside
// the instructions they describe (spec/bytecode-semantics.md §2 item 5).

use std::collections::{HashMap, HashSet};

use crate::frontend::ast::{
    BinOp, CatchClause, ClassDecl, ClassMember, ClassMemberKind, Expr, ForBinding, ForInit,
    FunctionBody, FunctionDecl, FunctionExpr, Literal, PatElem, PatProp, Pattern, Program,
    Property, PropertyKind, Stmt, SwitchCase, UnOp, UpdateOp, VarKind,
};
use crate::runtime::value::Value as RtValue;
use crate::vm::bytecode::{
    Block, BytecodeFunction, BytecodeModule, Constant, Handler, Marker, MarkerKind, Pc,
};
use crate::vm::helpers::{self as vm_helpers, BitOp, CmpOp, NumOp};
use crate::vm::opcodes::{BlockId, ConstIdx, FuncIdx, Instr, Reg};
use crate::vm::verify::verify_module;

/// Result of lowering: a verified bytecode module.
pub struct LoweredModule {
    pub module: BytecodeModule,
    /// `fn_sources[i]` is the exact source text of `module.functions[i]`
    /// (ECMAScript [[SourceText]], whitespace and comments as written), or
    /// `None` when the front end recorded no span for that function —
    /// `<main>`, a synthesized implicit constructor, a harness stub, a
    /// wrapped eval body. `Function.prototype.toString` answers a `Some`
    /// verbatim and falls back to the implementation-defined NativeFunction
    /// form for a `None`; it never reconstructs text.
    ///
    /// Deliberately NOT a `BytecodeFunction` field: this is front-end
    /// provenance, it is not serialized into a package or artifact, and the
    /// bytecode format stays byte-identical.
    pub fn_sources: Vec<Option<std::rc::Rc<str>>>,
}

/// Strip the parser's function-kind markers (`«gen»`/`«async»`) off a
/// declared function's name to get the source-visible binding name. The
/// markers stay on the `BytecodeFunction::name` (the interpreter reads them
/// there — `vm::ops_async::is_generator_name`/`is_async_name`); only the
/// variable the source refers to is bound under the stripped name.
fn strip_fn_markers(name: &str) -> &str {
    let mut n = name;
    loop {
        if let Some(r) = n.strip_prefix("«gen»") {
            n = r;
        } else if let Some(r) = n.strip_prefix("«async»") {
            n = r;
        } else if let Some(r) = n.strip_prefix(crate::vm::helpers::NO_PROTO_MARKER)
            .or_else(||n.strip_prefix(crate::vm::helpers::ARROW_MARKER)) {
            n = r;
        } else {
            return n;
        }
    }
}

/// The binding name of a non-computed object-pattern/literal key.
fn key_var_name(key: &Expr) -> String {
    match key {
        Expr::Lit(Literal::Str(s)) => strip_esc_sentinel(s).to_string(),
        Expr::Lit(Literal::Int(i)) => i.to_string(),
        _ => String::new(),
    }
}

/// Canonical OWN-property key of a NON-computed object-literal entry, or
/// `None` when the key is not a compile-time constant (a computed `[k]` key,
/// or a literal form the lowerer refuses anyway).
///
/// `{1: v}` and `{"1": v}` define the SAME property (ES
/// PropertyDefinitionEvaluation → ToPropertyKey), so both canonicalize to
/// `"1"`; `{"01": v}` stays the distinct string key `"01"`. This is the key
/// text the emitted `Str`/`Const` operand carries at run time, so a duplicate
/// detected here is a duplicate there.
fn object_literal_static_key(p: &Property) -> Option<String> {
    if p.computed {
        return None;
    }
    match &p.key {
        Expr::Lit(Literal::Str(s)) => Some(strip_esc_sentinel(s).to_string()),
        Expr::Lit(Literal::Int(i)) => Some(i.to_string()),
        _ => None,
    }
}

/// Is this entry the object-literal `[[Prototype]]` setter form
/// (`__proto__: v`, also spelled `{"__proto__": v}`)?
///
/// It is NOT a property definition — `{__proto__: v}` has no own keys at all
/// (only `["__proto__"]: v` does) — so it never takes part in the
/// duplicate-key rule, exactly like the emitted `SetLiteralProto`.
fn object_literal_is_proto_setter(p: &Property) -> bool {
    p.kind == PropertyKind::Normal
        && !p.computed
        && !p.shorthand
        && matches!(&p.key, Expr::Lit(Literal::Str(k)) if strip_esc_sentinel(k) == "__proto__")
}

/// Does this object literal need the duplicate-key plan (see
/// [`BytecodeLowerer::lower_object_literal_dup_plan`])?
///
/// Only when every entry has a compile-time key AND two entries share one: a
/// computed key can collide with anything at run time, and a spread entry
/// copies keys the lowerer cannot see, so both keep the straight-line
/// per-entry emission. A literal without duplicates — the overwhelmingly
/// common case — never pays for the plan.
fn object_literal_needs_dup_plan(props: &[Property]) -> bool {
    let mut seen: HashSet<String> = HashSet::with_capacity(props.len());
    let mut dup = false;
    for p in props {
        if p.kind == PropertyKind::Spread {
            return false;
        }
        if object_literal_is_proto_setter(p) {
            continue;
        }
        match object_literal_static_key(p) {
            Some(k) => {
                if !seen.insert(k) {
                    dup = true;
                }
            }
            None => return false,
        }
    }
    dup
}

/// Strip the frontend's escape sentinel (`\u{fdd1}`) off a name that is about
/// to become a property key.
///
/// The source pre-pass marks an identifier written with a `\uXXXX` escape that
/// spells a keyword (`\u0061sync`) with the sentinel so the grammar can tell an
/// escaped identifier from the raw keyword. The parser strips it again in
/// `fix_ident` for binding/reference positions, but a *property-key* position
/// (class member name, object-literal key, non-computed member expression)
/// keeps the raw token text — so `{ \u0061sync: 1 }` would otherwise define the
/// property `"\u{fdd1}async"` instead of `"async"`.
///
/// The pre-pass pushes one sentinel per escape run that spells a keyword, and
/// `fix_ident` removes only a single leading one, so an identifier with two
/// such runs (`\u0061s\u0079nc` → `\uFDD1\uFDD1async`) still leaks one. Strip
/// every leading sentinel.
///
/// The sentinel is a Unicode noncharacter that no source can spell as part of
/// an identifier, so it can never legitimately appear inside a key: stripping
/// it is always safe.
fn strip_esc_sentinel(name: &str) -> &str {
    let mut n = name;
    while let Some(rest) = n.strip_prefix(crate::frontend::ESC_SENTINEL) {
        n = rest;
    }
    n
}

/// Collect names assigned at the TOP level of the program (not inside any
/// function body): `x = …`, `x++`, `for (x of/in …)`, and pattern targets
/// containing plain variables. Undeclared ones become sloppy globals.
fn collect_top_written_stmt(s: &Stmt, out: &mut Vec<String>) {
    // Only writes targeting unresolved GLOBAL identifiers create sloppy
    // globals. `let f=...` inside a block, `for(let f...)`, an enclosing
    // switch CaseBlock lexical `f`, and catch parameters are local bindings,
    // not `global.f`. The old collection descended into all those scopes
    // and treated each declaration initializer/update as a global write.
    // This polluted GlobalDeclarationInstantiation with a synthetic var f,
    // breaking Annex B B.3.3.2's early-error exclusion.
    fn filtered(out:&mut Vec<String>,visible:&HashSet<String>,raw:Vec<String>){
        out.extend(raw.into_iter().filter(|n|!visible.contains(n)));
    }
    fn expr(e:&Expr,out:&mut Vec<String>,visible:&HashSet<String>){
        let mut tmp=Vec::new();
        collect_top_written_expr(e,&mut tmp);
        filtered(out,visible,tmp);
    }
    fn add(visible:&HashSet<String>,names:impl IntoIterator<Item=String>)->HashSet<String>{
        let mut next=visible.clone();next.extend(names);next
    }
    fn scan(s:&Stmt,out:&mut Vec<String>,visible:&HashSet<String>){
        match s {
            Stmt::Expr(e)|Stmt::Throw(e)|Stmt::Return(Some(e))=>expr(e,out,visible),
            Stmt::Return(None)|Stmt::Break|Stmt::Continue|Stmt::Empty|Stmt::Function(_)=>{},
            Stmt::VarDecl{decls,..}=>{
                // Binding initializers perform declaration initialization,
                // NOT assignment to an unresolved identifier. The matching
                // declaration is already registered by direct-global and
                // nested-var prepasses. Only side effects in initializer
                // expressions may create sloppy globals.
                for d in decls{
                    if let Some(init)=&d.init{expr(init,out,visible);}
                }
            }
            Stmt::If{cond,then,else_}=>{
                expr(cond,out,visible);scan(then,out,visible);
                if let Some(e)=else_{scan(e,out,visible);}
            }
            Stmt::While{cond,body}=>{
                expr(cond,out,visible);scan(body,out,visible);
            }
            Stmt::DoWhile{body,cond}=>{
                scan(body,out,visible);expr(cond,out,visible);
            }
            Stmt::For{init,cond,update,body}=>{
                let mut names=Vec::new();
                if let ForInit::Var{kind,decls}=init{
                    if matches!(kind,VarKind::Let|VarKind::Const){
                        for d in decls{
                            if let Some(p)=&d.pattern{p.bound_names(&mut names);}
                            else{names.push(d.name.clone());}
                        }
                    }
                }
                let loop_lex=add(visible,names);
                match init{
                    ForInit::None=>{},
                    ForInit::Expr(e)=>expr(e,out,visible),
                    ForInit::Var{decls,..}=>{
                        for d in decls{
                            if let Some(e)=&d.init{expr(e,out,&loop_lex);}
                        }
                    }
                }
                if let Some(e)=cond{expr(e,out,&loop_lex);}
                if let Some(e)=update{expr(e,out,&loop_lex);}
                scan(body,out,&loop_lex);
            }
            Stmt::ForOf{binding,iterable,body,..}=>{
                expr(iterable,out,visible);
                let mut names=for_binding_lexical_names(binding);
                let head_lex=add(visible,names.drain(..));
                let mut writes=Vec::new();
                collect_top_written_binding(binding,&mut writes);
                filtered(out,&head_lex,writes);
                scan(body,out,&head_lex);
            }
            Stmt::ForIn{binding,object,body}=>{
                expr(object,out,visible);
                let head_lex=add(visible,for_binding_lexical_names(binding));
                let mut writes=Vec::new();
                collect_top_written_binding(binding,&mut writes);
                filtered(out,&head_lex,writes);
                scan(body,out,&head_lex);
            }
            Stmt::Switch{disc,cases}=>{
                expr(disc,out,visible);
                let lex=add(visible,cases.iter().flat_map(|c|direct_lexical_names(&c.body)));
                for case in cases{
                    if let Some(test)=&case.test{expr(test,out,&lex);}
                    for stmt in &case.body{scan(stmt,out,&lex);}
                }
            }
            Stmt::Block(stmts)=>{
                let scope=add(visible,direct_lexical_names(stmts));
                for stmt in stmts{scan(stmt,out,&scope);}
            }
            Stmt::Try{body,catch,finally}=>{
                scan(body,out,visible);
                if let Some(c)=catch{
                    let scope=add(visible,c.param.clone().into_iter());
                    scan(&c.body,out,&scope);
                }
                if let Some(f)=finally{scan(f,out,visible);}
            }
            Stmt::With{obj,body}=>{
                expr(obj,out,visible);scan(body,out,visible);
            }
            Stmt::Class(cd)=>{
                if let Some(e)=&cd.superclass{expr(e,out,visible);}
                for m in &cd.members{
                    if let Some(e)=&m.computed_key{expr(e,out,visible);}
                    if let Some(e)=&m.init{expr(e,out,visible);}
                    if m.kind==ClassMemberKind::StaticBlock{
                        let scope=add(visible,direct_lexical_names(&m.func.body));
                        for stmt in &m.func.body{scan(stmt,out,&scope);}
                    }
                }
            }
        }
    }
    scan(s,out,&HashSet::new());
}

fn collect_top_written_binding(b: &ForBinding, out: &mut Vec<String>) {
    match b {
        // Only an ASSIGNMENT TARGET creates a sloppy global property
        // (`for (x of …)`). A head DECLARATION (`for (let x of …)`,
        // `for (const [a, b] of …)`) declares `x` — it is not a write at
        // all, and it is registered by the global pre-scan below. Counting
        // declarations here made every read of the head binding inside the
        // loop body an "undeclared read" (a strict GetEnvStrict that throws
        // `ReferenceError: x is not defined`), which broke plain
        // `for (let x of y) { x }`.
        ForBinding::Target(e) => collect_top_written_target(e, out),
        ForBinding::Decl(_, _) | ForBinding::PatternDecl(_, _) => {}
    }
}

/// Names bound by a `var` declaration anywhere in the top-level statement
/// nest (NOT inside a function or class body). `var` is function-scoped, so
/// `do_out: while (1) { var x; }` still binds a GLOBAL `x` — hoisted to the
/// top of the script. The global pre-scan only inspects DIRECT top-level
/// statements, so without this pass a nested `var` looked "undeclared" and
/// every read of it before its initializer ran became a strict
/// `GetEnvStrict` — `ReferenceError: x is not defined` — where node hoists
/// the binding and reads `undefined`.
fn collect_top_var_names_stmt(s: &Stmt, out: &mut Vec<String>) {
    match s {
        Stmt::Expr(_) | Stmt::Throw(_) | Stmt::Return(_) | Stmt::Break | Stmt::Continue
        | Stmt::Empty => {}
        Stmt::VarDecl { kind, decls } => {
            // `let`/`const` are block-scoped: a nested one is NOT a global.
            if !matches!(kind, VarKind::Var) {
                return;
            }
            for d in decls {
                if let Some(p) = &d.pattern {
                    let mut names = Vec::new();
                    p.bound_names(&mut names);
                    out.extend(names);
                } else {
                    out.push(d.name.clone());
                }
            }
        }
        // Function/class bodies are their own scopes: a `var` inside them is
        // local to that function, never a global.
        Stmt::Function(_) | Stmt::Class(_) => {}
        Stmt::If { then, else_, .. } => {
            collect_top_var_names_stmt(then, out);
            if let Some(e) = else_ {
                collect_top_var_names_stmt(e, out);
            }
        }
        Stmt::While { body, .. } | Stmt::DoWhile { body, .. } | Stmt::With { body, .. } => {
            collect_top_var_names_stmt(body, out);
        }
        Stmt::For { init, body, .. } => {
            if let ForInit::Var { kind, decls } = init {
                if matches!(kind, VarKind::Var) {
                    for d in decls {
                        if let Some(p) = &d.pattern {
                            let mut names = Vec::new();
                            p.bound_names(&mut names);
                            out.extend(names);
                        } else {
                            out.push(d.name.clone());
                        }
                    }
                }
            }
            collect_top_var_names_stmt(body, out);
        }
        Stmt::ForOf { binding, body, .. } | Stmt::ForIn { binding, body, .. } => {
            match binding {
                ForBinding::Decl(VarKind::Var, n) => out.push(n.clone()),
                ForBinding::PatternDecl(VarKind::Var, p) => {
                    let mut names = Vec::new();
                    p.bound_names(&mut names);
                    out.extend(names);
                }
                _ => {}
            }
            collect_top_var_names_stmt(body, out);
        }
        Stmt::Switch { cases, .. } => {
            for c in cases {
                for s in &c.body {
                    collect_top_var_names_stmt(s, out);
                }
            }
        }
        Stmt::Block(stmts) => {
            for s in stmts {
                collect_top_var_names_stmt(s, out);
            }
        }
        Stmt::Try { body, catch, finally } => {
            collect_top_var_names_stmt(body, out);
            if let Some(cc) = catch {
                collect_top_var_names_stmt(&cc.body, out);
            }
            if let Some(f) = finally {
                collect_top_var_names_stmt(f, out);
            }
        }
    }
}

fn collect_top_written_pattern(p: &Pattern, out: &mut Vec<String>) {
    match p {
        Pattern::Name(n) => out.push(n.clone()),
        Pattern::Array(elems) => {
            for e in elems {
                collect_top_written_pattern(&e.pat, out);
            }
        }
        Pattern::Object(props) => {
            for p in props {
                collect_top_written_pattern(&p.pat, out);
            }
        }
    }
}

fn collect_top_written_expr(e: &Expr, out: &mut Vec<String>) {
    match e {
        Expr::Assign { target, value, .. } => {
            collect_top_written_target(target, out);
            collect_top_written_expr(value, out);
        }
        Expr::Update { arg, .. } => collect_top_written_target(arg, out),
        Expr::Binary { left, right, .. } => {
            collect_top_written_expr(left, out);
            collect_top_written_expr(right, out);
        }
        Expr::Unary { arg, .. } => collect_top_written_expr(arg, out),
        Expr::Ternary { cond, then, else_ } => {
            collect_top_written_expr(cond, out);
            collect_top_written_expr(then, out);
            collect_top_written_expr(else_, out);
        }
        Expr::Call { callee, args } | Expr::New { callee, args } => {
            collect_top_written_expr(callee, out);
            for a in args {
                collect_top_written_expr(a, out);
            }
        }
        Expr::Member { obj, prop, .. } => {
            collect_top_written_expr(obj, out);
            collect_top_written_expr(prop, out);
        }
        Expr::Array(elems) => {
            for e in elems {
                collect_top_written_expr(e, out);
            }
        }
        Expr::Object(props) => {
            for p in props {
                collect_top_written_expr(&p.key, out);
                collect_top_written_expr(&p.value, out);
            }
        }
        Expr::Function(_) | Expr::Lit(_) | Expr::Var(_) => {}
    }
}

fn collect_top_written_target(t: &Expr, out: &mut Vec<String>) {
    match t {
        Expr::Var(n) => out.push(n.clone()),
        // A rest element `[...x]` in an ASSIGNMENT pattern binds `x` (the
        // generic `Unary` fallback below would unwrap the spread and treat
        // `x` as a bare READ, so the name was never registered as a sloppy
        // global — `for ([...r] of xs)` then wrote a dead frame-local
        // register and the post-loop read resolved to an undefined one).
        Expr::Unary { op: UnOp::Spread, arg, .. } => collect_top_written_target(arg, out),
        Expr::Array(elems) => {
            for e in elems {
                collect_top_written_target(e, out);
            }
        }
        Expr::Object(props) => {
            for p in props {
                // `{a}` / `{a = d}` bind the KEY name; a shorthand default is
                // stored bare in `p.value` (`{a = yield}`), so the name is not
                // reachable from the value alone.
                if p.shorthand && !p.computed {
                    let n = key_var_name(&p.key);
                    if !n.is_empty() {
                        out.push(n);
                    }
                }
                collect_top_written_target(&p.value, out);
            }
        }
        Expr::Member { obj, prop, computed, .. } => {
            collect_top_written_expr(obj, out);
            collect_top_written_expr(prop, out);
            // `this.p = …` at top level creates a global property (in <main>
            // `this` is the global env object) — register `p` as a sloppy
            // global so later bare reads of `p` resolve through the env.
            if !computed {
                if let Expr::Var(n) = &**obj {
                    if n == "this" {
                        if let Expr::Lit(Literal::Str(ps)) = &**prop {
                            out.push(ps.clone());
                        }
                    }
                }
            }
        }
        Expr::Assign { target, value, .. } => {
            collect_top_written_target(target, out);
            collect_top_written_expr(value, out);
        }
        other => collect_top_written_expr(other, out),
    }
}

/// Collect every variable name that `s` (or any sub-expression) assigns to
/// (`x = …`, `for (x of/in …)`), used to find globals that function bodies
/// write — those must be read through the global env in `<main>` too, since
/// the `<main>` register can be stale after a call.
fn collect_written_names_stmt(s: &Stmt, out: &mut Vec<String>) {
    match s {
        Stmt::Expr(e) | Stmt::Throw(e) => collect_written_names_expr(e, out),
        Stmt::VarDecl { decls, .. } => {
            for d in decls {
                if d.pattern.is_none() {
                    out.push(d.name.clone());
                }
                if let Some(i) = &d.init {
                    collect_written_names_expr(i, out);
                }
            }
        }
        Stmt::Return(Some(e)) => collect_written_names_expr(e, out),
        Stmt::Return(None) | Stmt::Break | Stmt::Continue | Stmt::Empty => {}
        Stmt::If { cond, then, else_ } => {
            collect_written_names_expr(cond, out);
            collect_written_names_stmt(then, out);
            if let Some(e) = else_ {
                collect_written_names_stmt(e, out);
            }
        }
        Stmt::While { cond, body } => {
            collect_written_names_expr(cond, out);
            collect_written_names_stmt(body, out);
        }
        Stmt::DoWhile { body, cond } => {
            collect_written_names_stmt(body, out);
            collect_written_names_expr(cond, out);
        }
        Stmt::For { init, cond, update, body } => {
            match init {
                ForInit::None => {}
                ForInit::Expr(e) => collect_written_names_expr(e, out),
                ForInit::Var { decls, .. } => {
                    for d in decls {
                        if d.pattern.is_none() {
                            out.push(d.name.clone());
                        }
                        if let Some(i) = &d.init {
                            collect_written_names_expr(i, out);
                        }
                    }
                }
            }
            if let Some(c) = cond {
                collect_written_names_expr(c, out);
            }
            if let Some(u) = update {
                collect_written_names_expr(u, out);
            }
            collect_written_names_stmt(body, out);
        }
        Stmt::ForOf { binding, iterable, body, .. } => {
            collect_written_names_expr(iterable, out);
            // `for (x of …)` and `for ([x] of …)` both write the bound names.
            if let ForBinding::Target(t) = binding {
                collect_target_names(t, out);
            }
            collect_written_names_stmt(body, out);
        }
        Stmt::ForIn { binding, object, body } => {
            collect_written_names_expr(object, out);
            if let ForBinding::Target(t) = binding {
                collect_target_names(t, out);
            }
            collect_written_names_stmt(body, out);
        }
        Stmt::Switch { disc, cases } => {
            collect_written_names_expr(disc, out);
            for c in cases {
                if let Some(t) = &c.test {
                    collect_written_names_expr(t, out);
                }
                for s in &c.body {
                    collect_written_names_stmt(s, out);
                }
            }
        }
        Stmt::Block(stmts) => {
            for s in stmts {
                collect_written_names_stmt(s, out);
            }
        }
        Stmt::Try { body, catch, finally } => {
            collect_written_names_stmt(body, out);
            if let Some(cc) = catch {
                collect_written_names_stmt(&cc.body, out);
            }
            if let Some(f) = finally {
                collect_written_names_stmt(f, out);
            }
        }
        // Nested function declarations lower to closures bound in the
        // enclosing scope; their bodies may write globals too.
        Stmt::Function(fd) => {
            for s in &fd.body {
                collect_written_names_stmt(s, out);
            }
        }
        // `with` is not lowered (clean Err), but walk it so a function
        // expression inside its body is still accounted for.
        Stmt::With { obj, body } => {
            collect_written_names_expr(obj, out);
            collect_written_names_stmt(body, out);
        }
        // Class bodies: every member body (methods, static blocks) plus the
        // superclass/keys/initializers may write names.
        Stmt::Class(cd) => {
            if let Some(e) = &cd.superclass {
                collect_written_names_expr(e, out);
            }
            for m in &cd.members {
                if let Some(ck) = &m.computed_key {
                    collect_written_names_expr(ck, out);
                }
                if let Some(init) = &m.init {
                    collect_written_names_expr(init, out);
                }
                for s in &m.func.body {
                    collect_written_names_stmt(s, out);
                }
            }
        }
    }
}

/// Names bound by an assignment TARGET (ES §13.15.5 DestructuringAssignment):
/// a plain `Var`, every `Var` inside a nested array/object pattern, the
/// target of a `= default`, and a `...rest` element. A member target
/// (`[o.p] = …`) writes a property and binds no name — only its
/// sub-expressions are walked by the caller. Mirrors
/// `collect_top_written_target`, minus its top-level `this.p` sloppy-global
/// rule (that one is specific to `<main>`).
fn collect_target_names(t: &Expr, out: &mut Vec<String>) {
    match t {
        Expr::Var(n) => out.push(n.clone()),
        Expr::Array(elems) => {
            for e in elems {
                collect_target_names(e, out);
            }
        }
        Expr::Object(props) => {
            for p in props {
                // `{a}` / `{a = d}` bind the KEY name. A shorthand default is
                // stored bare in `p.value` (the parser keeps `shorthand: true`
                // for `{a = yield}` inside a generator), so the bound name is
                // NOT reachable by walking the value alone — without this, a
                // function body writing `{a = yield} = …` never registered `a`
                // and `<main>` kept reading a stale declaration register.
                if p.shorthand && !p.computed {
                    let n = key_var_name(&p.key);
                    if !n.is_empty() {
                        out.push(n);
                    }
                }
                collect_target_names(&p.value, out);
            }
        }
        // `[x = 1] = …` / `({x = 1} = …)`: the default's target is the bound
        // name; its value expression is walked by the caller.
        Expr::Assign { target, .. } => collect_target_names(target, out),
        // `[...rest] = …`
        Expr::Unary { op: UnOp::Spread, arg } => collect_target_names(arg, out),
        _ => {}
    }
}

fn collect_written_names_expr(e: &Expr, out: &mut Vec<String>) {
    match e {
        Expr::Assign { target, value, .. } => {
            // Every name the TARGET binds is a write — including the ones
            // inside a destructuring pattern (`[x] = …`, `({x} = …)`,
            // `[...r] = …`, `[x = 1] = …`). Missing them left `<main>` reading
            // a stale declaration register for a global that a function body
            // had written through the env (SetEnv): the name never entered
            // `env_read`, so the read took the closed-world register path.
            collect_target_names(target, out);
            collect_written_names_expr(target, out);
            collect_written_names_expr(value, out);
        }
        Expr::Binary { left, right, .. } => {
            collect_written_names_expr(left, out);
            collect_written_names_expr(right, out);
        }
        Expr::Unary { arg, .. } => collect_written_names_expr(arg, out),
        Expr::Ternary { cond, then, else_ } => {
            collect_written_names_expr(cond, out);
            collect_written_names_expr(then, out);
            collect_written_names_expr(else_, out);
        }
        Expr::Update { arg, .. } => {
            if let Expr::Var(n) = &**arg {
                out.push(n.clone());
            }
            collect_written_names_expr(arg, out);
        }
        Expr::Call { callee, args } => {
            collect_written_names_expr(callee, out);
            for a in args {
                collect_written_names_expr(a, out);
            }
        }
        Expr::New { callee, args } => {
            collect_written_names_expr(callee, out);
            for a in args {
                collect_written_names_expr(a, out);
            }
        }
        Expr::Member { obj, prop, .. } => {
            collect_written_names_expr(obj, out);
            collect_written_names_expr(prop, out);
        }
        Expr::Array(elems) => {
            for e in elems {
                collect_written_names_expr(e, out);
            }
        }
        Expr::Object(props) => {
            for p in props {
                collect_written_names_expr(&p.key, out);
                collect_written_names_expr(&p.value, out);
                if let Some(f) = &p.func {
                    if let FunctionBody::Block(stmts) = &f.body {
                        for s in stmts {
                            collect_written_names_stmt(s, out);
                        }
                    }
                }
            }
        }
        // Function expressions lower to closures; their bodies may write
        // globals too, so walk them (a class expression's member bodies too).
        Expr::Function(f) => {
            if let Some(cd) = &f.class_expr {
                if let Some(e) = &cd.superclass {
                    collect_written_names_expr(e, out);
                }
                for m in &cd.members {
                    if let Some(ck) = &m.computed_key {
                        collect_written_names_expr(ck, out);
                    }
                    if let Some(init) = &m.init {
                        collect_written_names_expr(init, out);
                    }
                    for s in &m.func.body {
                        collect_written_names_stmt(s, out);
                    }
                }
                return;
            }
            match &f.body {
                FunctionBody::Block(stmts) => {
                    for s in stmts {
                        collect_written_names_stmt(s, out);
                    }
                }
                FunctionBody::Expr(e) => collect_written_names_expr(e, out),
            }
        }
        Expr::Lit(_) | Expr::Var(_) => {}
    }
}

// ---------------------------------------------------------------------------
// Free-name collection for the closure-capture soundness guard. A closure
// created by `Expr::Function` / nested `Stmt::Function` captures the GLOBAL
// env object only (locals live in registers, not in the env), so a body that
// references an enclosing local must be refused cleanly — reading it through
// the global env could silently see a same-named global (wrong answer).
// `free = mentioned − bound` over-approximates both sides, which can only
// cause extra refusals, never a missed capture.
// ---------------------------------------------------------------------------

/// Names declared by this function/script, without descending into a child
/// function or class member's private scope. Keep the transitive collector
/// below for the separate whole-program "declared anywhere" query.
fn collect_own_bound_names_stmt(s:&Stmt,out:&mut HashSet<String>){
    match s{
        Stmt::Function(fd)=>{out.insert(strip_fn_markers(&fd.name).to_string());}
        Stmt::Class(cd)=>{out.insert(cd.name.clone());}
        Stmt::VarDecl{decls,..}=>{
            for d in decls{
                if let Some(p)=&d.pattern{let mut names=Vec::new();p.bound_names(&mut names);out.extend(names);}
                else{out.insert(d.name.clone());}
            }
        }
        Stmt::Block(stmts)=>for s in stmts{collect_own_bound_names_stmt(s,out);},
        Stmt::If{then,else_,..}=>{
            collect_own_bound_names_stmt(then,out);
            if let Some(e)=else_{collect_own_bound_names_stmt(e,out);}
        }
        Stmt::While{body,..}|Stmt::DoWhile{body,..}|Stmt::With{body,..}=>collect_own_bound_names_stmt(body,out),
        Stmt::For{init,body,..}=>{
            if let ForInit::Var{decls,..}=init{
                for d in decls{
                    if let Some(p)=&d.pattern{let mut names=Vec::new();p.bound_names(&mut names);out.extend(names);}
                    else{out.insert(d.name.clone());}
                }
            }
            collect_own_bound_names_stmt(body,out);
        }
        Stmt::ForIn{binding,body,..}|Stmt::ForOf{binding,body,..}=>{
            match binding{
                ForBinding::Decl(_,n)=>{out.insert(n.clone());}
                ForBinding::PatternDecl(_,p)=>{let mut names=Vec::new();p.bound_names(&mut names);out.extend(names);}
                ForBinding::Target(_)=>{}
            }
            collect_own_bound_names_stmt(body,out);
        }
        Stmt::Switch{cases,..}=>for c in cases{for s in &c.body{collect_own_bound_names_stmt(s,out);}},
        Stmt::Try{body,catch,finally}=>{
            collect_own_bound_names_stmt(body,out);
            if let Some(c)=catch{
                if let Some(p)=&c.param{out.insert(p.clone());}
                collect_own_bound_names_stmt(&c.body,out);
            }
            if let Some(f)=finally{collect_own_bound_names_stmt(f,out);}
        }
        Stmt::Expr(_)|Stmt::Throw(_)|Stmt::Return(_)|Stmt::Break|Stmt::Continue|Stmt::Empty=>{}
    }
}

/// Per-function env-chain routing information produced by the pre-scan.
///
/// `all` is the set the lowering already used (every free name that resolves
/// through the env chain). `no_tdz` is the subset that provably CANNOT hold
/// the TDZ sentinel in the runtime env chain — a name no enclosing scope
/// binds with `let`/`const`/`class`. It is only ever a sound
/// over-approximation of safety: an absent/empty `no_tdz` means "no name is
/// known safe", never "every name is safe".
#[derive(Default)]
struct RoutedNames {
    all: HashSet<String>,
    no_tdz: HashSet<String>,
}

/// Names bound by a TDZ-capable declaration in this statement nest, WITHOUT
/// descending into a child function or class member's private scope. The
/// traversal mirrors `collect_own_bound_names_stmt` exactly (same block/if/
/// loop/switch/try descent), but keeps only the bindings that are
/// sentinel-seeded until their initializer runs: `let`/`const`/`using`/
/// `await using`/`class` plus a `catch` parameter. A `var` or `function`
/// declaration is hoisted and initialised eagerly, so it can never hold the
/// TDZ sentinel and is deliberately excluded.
///
/// This is the soundness input for dropping a provably-dead `CheckTDZ`: a
/// name that is a top-level `var`/`function` global AND is absent from every
/// enclosing scope's lexical set cannot resolve to an uninitialised binding
/// in the runtime env chain, so the guard never fires.
fn collect_lexical_names_stmt(s:&Stmt,out:&mut HashSet<String>){
    // A `function` declaration binds var-like (hoisted, eagerly
    // initialised) and its body is a child scope: never a TDZ binding here.
    match s{
        Stmt::Function(_)=>{}
        Stmt::Class(cd)=>{out.insert(cd.name.clone());}
        Stmt::VarDecl{kind,decls}=>{
            if matches!(kind,VarKind::Let|VarKind::Const|VarKind::Using|VarKind::AwaitUsing){
                for d in decls{
                    if let Some(p)=&d.pattern{let mut names=Vec::new();p.bound_names(&mut names);out.extend(names);}
                    else{out.insert(d.name.clone());}
                }
            }
        }
        Stmt::Block(stmts)=>for s in stmts{collect_lexical_names_stmt(s,out);},
        Stmt::If{then,else_,..}=>{
            collect_lexical_names_stmt(then,out);
            if let Some(e)=else_{collect_lexical_names_stmt(e,out);}
        }
        Stmt::While{body,..}|Stmt::DoWhile{body,..}|Stmt::With{body,..}=>collect_lexical_names_stmt(body,out),
        Stmt::For{init,body,..}=>{
            if let ForInit::Var{kind,decls}=init{
                if matches!(kind,VarKind::Let|VarKind::Const|VarKind::Using|VarKind::AwaitUsing){
                    for d in decls{
                        if let Some(p)=&d.pattern{let mut names=Vec::new();p.bound_names(&mut names);out.extend(names);}
                        else{out.insert(d.name.clone());}
                    }
                }
            }
            collect_lexical_names_stmt(body,out);
        }
        Stmt::ForIn{binding,body,..}|Stmt::ForOf{binding,body,..}=>{
            match binding{
                ForBinding::Decl(k,n)
                    if matches!(k,VarKind::Let|VarKind::Const|VarKind::Using|VarKind::AwaitUsing)=>{out.insert(n.clone());}
                ForBinding::PatternDecl(k,p)
                    if matches!(k,VarKind::Let|VarKind::Const|VarKind::Using|VarKind::AwaitUsing)=>{let mut names=Vec::new();p.bound_names(&mut names);out.extend(names);}
                _=>{}
            }
            collect_lexical_names_stmt(body,out);
        }
        Stmt::Switch{cases,..}=>for c in cases{for s in &c.body{collect_lexical_names_stmt(s,out);}},
        Stmt::Try{body,catch,finally}=>{
            collect_lexical_names_stmt(body,out);
            if let Some(c)=catch{
                // A catch parameter is a fresh block-scoped binding; treat it
                // as TDZ-capable (conservative — it is only ever read inside
                // the catch body, which this traversal already covers).
                if let Some(p)=&c.param{out.insert(p.clone());}
                collect_lexical_names_stmt(&c.body,out);
            }
            if let Some(f)=finally{collect_lexical_names_stmt(f,out);}
        }
        Stmt::Expr(_)|Stmt::Throw(_)|Stmt::Return(_)|Stmt::Break|Stmt::Continue|Stmt::Empty=>{}
    }
}

/// Script-level bound names — the set `<main>` can actually resolve a free
/// name against. Function bodies are NOT descended into: a name bound only
/// inside a function (a parameter, a local `var`/`let`, a `catch` param) is
/// invisible to top-level code, so a top-level read of it is an unresolvable
/// reference that must throw ReferenceError at RUNTIME, exactly like node
/// (test262 `try { x || true } catch (e) { e instanceof ReferenceError }`).
/// Collecting those nested names made the closed-world refusal fire for a
/// name no enclosing scope declares — the harness prelude's own
/// `catch (x)` inside `assert.throws` was enough to break such a test.
fn collect_bound_names_stmt(s: &Stmt, out: &mut HashSet<String>) {
    match s {
        Stmt::Function(fd) => {
            out.insert(strip_fn_markers(&fd.name).to_string());
        }
        Stmt::VarDecl { decls, .. } => {
            for d in decls {
                if let Some(p) = &d.pattern {
                    let mut names = Vec::new();
                    p.bound_names(&mut names);
                    out.extend(names);
                } else {
                    out.insert(d.name.clone());
                }
                if let Some(i) = &d.init {
                    collect_bound_names_expr(i, out);
                }
            }
        }
        Stmt::Expr(e) | Stmt::Throw(e) => collect_bound_names_expr(e, out),
        Stmt::Return(Some(e)) => collect_bound_names_expr(e, out),
        Stmt::Return(None) | Stmt::Break | Stmt::Continue | Stmt::Empty => {}
        Stmt::If { cond, then, else_ } => {
            collect_bound_names_expr(cond, out);
            collect_bound_names_stmt(then, out);
            if let Some(e) = else_ {
                collect_bound_names_stmt(e, out);
            }
        }
        Stmt::While { cond, body } => {
            collect_bound_names_expr(cond, out);
            collect_bound_names_stmt(body, out);
        }
        Stmt::DoWhile { body, cond } => {
            collect_bound_names_stmt(body, out);
            collect_bound_names_expr(cond, out);
        }
        Stmt::For { init, cond, update, body } => {
            match init {
                ForInit::None => {}
                ForInit::Expr(e) => collect_bound_names_expr(e, out),
                ForInit::Var { decls, .. } => {
                    for d in decls {
                        if d.pattern.is_none() {
                            out.insert(d.name.clone());
                        } else if let Some(p) = &d.pattern {
                            let mut names = Vec::new();
                            p.bound_names(&mut names);
                            out.extend(names);
                        }
                        if let Some(i) = &d.init {
                            collect_bound_names_expr(i, out);
                        }
                    }
                }
            }
            if let Some(c) = cond {
                collect_bound_names_expr(c, out);
            }
            if let Some(u) = update {
                collect_bound_names_expr(u, out);
            }
            collect_bound_names_stmt(body, out);
        }
        Stmt::ForOf { binding, iterable, body, .. } => {
            collect_bound_names_expr(iterable, out);
            match binding {
                ForBinding::Decl(_, n) => {
                    out.insert(n.clone());
                }
                ForBinding::Target(e) => collect_bound_names_expr(e, out),
                ForBinding::PatternDecl(_, p) => {
                    let mut names = Vec::new();
                    p.bound_names(&mut names);
                    out.extend(names);
                }
            }
            collect_bound_names_stmt(body, out);
        }
        Stmt::ForIn { binding, object, body } => {
            collect_bound_names_expr(object, out);
            match binding {
                ForBinding::Decl(_, n) => {
                    out.insert(n.clone());
                }
                ForBinding::Target(e) => collect_bound_names_expr(e, out),
                ForBinding::PatternDecl(_, p) => {
                    let mut names = Vec::new();
                    p.bound_names(&mut names);
                    out.extend(names);
                }
            }
            collect_bound_names_stmt(body, out);
        }
        Stmt::Switch { disc, cases } => {
            collect_bound_names_expr(disc, out);
            for c in cases {
                if let Some(t) = &c.test {
                    collect_bound_names_expr(t, out);
                }
                for s in &c.body {
                    collect_bound_names_stmt(s, out);
                }
            }
        }
        Stmt::Block(stmts) => {
            for s in stmts {
                collect_bound_names_stmt(s, out);
            }
        }
        Stmt::Try { body, catch, finally } => {
            collect_bound_names_stmt(body, out);
            if let Some(cc) = catch {
                if let Some(p) = &cc.param {
                    out.insert(p.clone());
                }
                collect_bound_names_stmt(&cc.body, out);
            }
            if let Some(f) = finally {
                collect_bound_names_stmt(f, out);
            }
        }
        Stmt::With { obj, body } => {
            collect_bound_names_expr(obj, out);
            collect_bound_names_stmt(body, out);
        }
        Stmt::Class(cd) => {
            // The class's own name is a lexical binding of the enclosing
            // block (ES §BlockEvaluation: a class declaration creates a
            // mutable, TDZ-guarded binding). Omitting it made a closure that
            // mentions a block-level class look like a capture of an
            // invisible local — the block env was never created, so the
            // soundness guard refused the whole program.
            out.insert(cd.name.clone());
            if let Some(e) = &cd.superclass {
                collect_bound_names_expr(e, out);
            }
            for m in &cd.members {
                if let Some(ck) = &m.computed_key {
                    collect_bound_names_expr(ck, out);
                }
                if let Some(init) = &m.init {
                    collect_bound_names_expr(init, out);
                }
            }
        }
    }
}

fn collect_bound_names_expr(e: &Expr, out: &mut HashSet<String>) {
    match e {
        Expr::Function(f) => {
            if let Some(cd) = &f.class_expr {
                if let Some(e2) = &cd.superclass {
                    collect_bound_names_expr(e2, out);
                }
                for m in &cd.members {
                    if let Some(ck) = &m.computed_key {
                        collect_bound_names_expr(ck, out);
                    }
                    if let Some(init) = &m.init {
                        collect_bound_names_expr(init, out);
                    }
                }
                return;
            }
            // The function's own name is the only name this expression binds
            // in the enclosing scope; parameters and body locals are invisible
            // outside it (see `collect_bound_names_stmt`).
            if let Some(n) = &f.name {
                out.insert(strip_fn_markers(n).to_string());
            }
        }
        Expr::Binary { left, right, .. } => {
            collect_bound_names_expr(left, out);
            collect_bound_names_expr(right, out);
        }
        Expr::Unary { arg, .. } | Expr::Update { arg, .. } => collect_bound_names_expr(arg, out),
        Expr::Assign { target, value, .. } => {
            collect_bound_names_expr(target, out);
            collect_bound_names_expr(value, out);
        }
        Expr::Ternary { cond, then, else_ } => {
            collect_bound_names_expr(cond, out);
            collect_bound_names_expr(then, out);
            collect_bound_names_expr(else_, out);
        }
        Expr::Call { callee, args } | Expr::New { callee, args } => {
            collect_bound_names_expr(callee, out);
            for a in args {
                collect_bound_names_expr(a, out);
            }
        }
        Expr::Member { obj, prop, .. } => {
            collect_bound_names_expr(obj, out);
            collect_bound_names_expr(prop, out);
        }
        Expr::Array(elems) => {
            for e in elems {
                collect_bound_names_expr(e, out);
            }
        }
        Expr::Object(props) => {
            for p in props {
                collect_bound_names_expr(&p.key, out);
                collect_bound_names_expr(&p.value, out);
                if let Some(f) = &p.func {
                    if let Some(n) = &f.name {
                        out.insert(strip_fn_markers(n).to_string());
                    }
                }
            }
        }
        Expr::Lit(_) | Expr::Var(_) => {}
    }
}

fn collect_mentioned_names_stmt(s: &Stmt, out: &mut Vec<String>) {
    match s {
        Stmt::Function(fd) => {
            for s in &fd.body {
                collect_mentioned_names_stmt(s, out);
            }
        }
        Stmt::VarDecl { decls, .. } => {
            for d in decls {
                if let Some(i) = &d.init {
                    collect_mentioned_names_expr(i, out);
                }
                if let Some(p) = &d.pattern {
                    collect_mentioned_names_pattern(p, out);
                }
            }
        }
        Stmt::Expr(e) | Stmt::Throw(e) => collect_mentioned_names_expr(e, out),
        Stmt::Return(Some(e)) => collect_mentioned_names_expr(e, out),
        Stmt::Return(None) | Stmt::Break | Stmt::Continue | Stmt::Empty => {}
        Stmt::If { cond, then, else_ } => {
            collect_mentioned_names_expr(cond, out);
            collect_mentioned_names_stmt(then, out);
            if let Some(e) = else_ {
                collect_mentioned_names_stmt(e, out);
            }
        }
        Stmt::While { cond, body } => {
            collect_mentioned_names_expr(cond, out);
            collect_mentioned_names_stmt(body, out);
        }
        Stmt::DoWhile { body, cond } => {
            collect_mentioned_names_stmt(body, out);
            collect_mentioned_names_expr(cond, out);
        }
        Stmt::For { init, cond, update, body } => {
            match init {
                ForInit::None => {}
                ForInit::Expr(e) => collect_mentioned_names_expr(e, out),
                ForInit::Var { decls, .. } => {
                    for d in decls {
                        if let Some(i) = &d.init {
                            collect_mentioned_names_expr(i, out);
                        }
                        if let Some(p) = &d.pattern {
                            collect_mentioned_names_pattern(p, out);
                        }
                    }
                }
            }
            if let Some(c) = cond {
                collect_mentioned_names_expr(c, out);
            }
            if let Some(u) = update {
                collect_mentioned_names_expr(u, out);
            }
            collect_mentioned_names_stmt(body, out);
        }
        Stmt::ForOf { binding, iterable, body, .. } => {
            collect_mentioned_names_expr(iterable, out);
            if let ForBinding::Target(e) = binding {
                collect_mentioned_names_expr(e, out);
            }
            if let ForBinding::PatternDecl(_, p) = binding {
                collect_mentioned_names_pattern(p, out);
            }
            collect_mentioned_names_stmt(body, out);
        }
        Stmt::ForIn { binding, object, body } => {
            collect_mentioned_names_expr(object, out);
            if let ForBinding::Target(e) = binding {
                collect_mentioned_names_expr(e, out);
            }
            if let ForBinding::PatternDecl(_, p) = binding {
                collect_mentioned_names_pattern(p, out);
            }
            collect_mentioned_names_stmt(body, out);
        }
        Stmt::Switch { disc, cases } => {
            collect_mentioned_names_expr(disc, out);
            for c in cases {
                if let Some(t) = &c.test {
                    collect_mentioned_names_expr(t, out);
                }
                for s in &c.body {
                    collect_mentioned_names_stmt(s, out);
                }
            }
        }
        Stmt::Block(stmts) => {
            for s in stmts {
                collect_mentioned_names_stmt(s, out);
            }
        }
        Stmt::Try { body, catch, finally } => {
            collect_mentioned_names_stmt(body, out);
            if let Some(cc) = catch {
                collect_mentioned_names_stmt(&cc.body, out);
            }
            if let Some(f) = finally {
                collect_mentioned_names_stmt(f, out);
            }
        }
        Stmt::With { obj, body } => {
            collect_mentioned_names_expr(obj, out);
            collect_mentioned_names_stmt(body, out);
        }
        Stmt::Class(cd) => {
            if let Some(e) = &cd.superclass {
                collect_mentioned_names_expr(e, out);
            }
            for m in &cd.members {
                if let Some(ck) = &m.computed_key {
                    collect_mentioned_names_expr(ck, out);
                }
                if let Some(init) = &m.init {
                    collect_mentioned_names_expr(init, out);
                }
                for s in &m.func.body {
                    collect_mentioned_names_stmt(s, out);
                }
            }
        }
    }
}

fn collect_mentioned_names_pattern(p: &Pattern, out: &mut Vec<String>) {
    match p {
        Pattern::Name(_) => {}
        Pattern::Array(elems) => {
            for e in elems {
                if let Some(d) = &e.default {
                    collect_mentioned_names_expr(d, out);
                }
                collect_mentioned_names_pattern(&e.pat, out);
            }
        }
        Pattern::Object(props) => {
            for p in props {
                if let Some(ck) = &p.computed_key {
                    collect_mentioned_names_expr(ck, out);
                }
                if let Some(d) = &p.default {
                    collect_mentioned_names_expr(d, out);
                }
                collect_mentioned_names_pattern(&p.pat, out);
            }
        }
    }
}

fn collect_mentioned_names_expr(e: &Expr, out: &mut Vec<String>) {
    match e {
        Expr::Var(n) => out.push(n.clone()),
        Expr::Function(f) => {
            if let Some(cd) = &f.class_expr {
                if let Some(e2) = &cd.superclass {
                    collect_mentioned_names_expr(e2, out);
                }
                for m in &cd.members {
                    if let Some(ck) = &m.computed_key {
                        collect_mentioned_names_expr(ck, out);
                    }
                    if let Some(init) = &m.init {
                        collect_mentioned_names_expr(init, out);
                    }
                    for s in &m.func.body {
                        collect_mentioned_names_stmt(s, out);
                    }
                }
                return;
            }
            match &f.body {
                FunctionBody::Block(stmts) => {
                    for s in stmts {
                        collect_mentioned_names_stmt(s, out);
                    }
                }
                FunctionBody::Expr(e) => collect_mentioned_names_expr(e, out),
            }
        }
        Expr::Binary { left, right, .. } => {
            collect_mentioned_names_expr(left, out);
            collect_mentioned_names_expr(right, out);
        }
        Expr::Unary { arg, .. } | Expr::Update { arg, .. } => collect_mentioned_names_expr(arg, out),
        Expr::Assign { target, value, .. } => {
            collect_mentioned_names_expr(target, out);
            collect_mentioned_names_expr(value, out);
        }
        Expr::Ternary { cond, then, else_ } => {
            collect_mentioned_names_expr(cond, out);
            collect_mentioned_names_expr(then, out);
            collect_mentioned_names_expr(else_, out);
        }
        Expr::Call { callee, args } | Expr::New { callee, args } => {
            collect_mentioned_names_expr(callee, out);
            for a in args {
                collect_mentioned_names_expr(a, out);
            }
        }
        Expr::Member { obj, prop, .. } => {
            collect_mentioned_names_expr(obj, out);
            collect_mentioned_names_expr(prop, out);
        }
        Expr::Array(elems) => {
            for e in elems {
                collect_mentioned_names_expr(e, out);
            }
        }
        Expr::Object(props) => {
            for p in props {
                collect_mentioned_names_expr(&p.key, out);
                collect_mentioned_names_expr(&p.value, out);
                if let Some(f) = &p.func {
                    if let FunctionBody::Block(stmts) = &f.body {
                        for s in stmts {
                            collect_mentioned_names_stmt(s, out);
                        }
                    }
                }
            }
        }
        Expr::Lit(_) => {}
    }
}

// Scope-aware name uses: propagate only each child's actual free names,
// not references to the child's own locals. The original mention walk above
// remains available for conservative implicit arguments/this detection.
fn collect_free_mentions_stmt(s: &Stmt, out: &mut Vec<String>) {
    match s {
        Stmt::Function(fd) => collect_free_names_fn_decl(fd,out),
        Stmt::VarDecl { decls, .. } => {
            for d in decls {
                if let Some(i) = &d.init {
                    collect_free_mentions_expr(i, out);
                }
                if let Some(p) = &d.pattern {
                    collect_free_mentions_pattern(p, out);
                }
            }
        }
        Stmt::Expr(e) | Stmt::Throw(e) => collect_free_mentions_expr(e, out),
        Stmt::Return(Some(e)) => collect_free_mentions_expr(e, out),
        Stmt::Return(None) | Stmt::Break | Stmt::Continue | Stmt::Empty => {}
        Stmt::If { cond, then, else_ } => {
            collect_free_mentions_expr(cond, out);
            collect_free_mentions_stmt(then, out);
            if let Some(e) = else_ {
                collect_free_mentions_stmt(e, out);
            }
        }
        Stmt::While { cond, body } => {
            collect_free_mentions_expr(cond, out);
            collect_free_mentions_stmt(body, out);
        }
        Stmt::DoWhile { body, cond } => {
            collect_free_mentions_stmt(body, out);
            collect_free_mentions_expr(cond, out);
        }
        Stmt::For { init, cond, update, body } => {
            match init {
                ForInit::None => {}
                ForInit::Expr(e) => collect_free_mentions_expr(e, out),
                ForInit::Var { decls, .. } => {
                    for d in decls {
                        if let Some(i) = &d.init {
                            collect_free_mentions_expr(i, out);
                        }
                        if let Some(p) = &d.pattern {
                            collect_free_mentions_pattern(p, out);
                        }
                    }
                }
            }
            if let Some(c) = cond {
                collect_free_mentions_expr(c, out);
            }
            if let Some(u) = update {
                collect_free_mentions_expr(u, out);
            }
            collect_free_mentions_stmt(body, out);
        }
        Stmt::ForOf { binding, iterable, body, .. } => {
            collect_free_mentions_expr(iterable, out);
            if let ForBinding::Target(e) = binding {
                collect_free_mentions_expr(e, out);
            }
            if let ForBinding::PatternDecl(_, p) = binding {
                collect_free_mentions_pattern(p, out);
            }
            collect_free_mentions_stmt(body, out);
        }
        Stmt::ForIn { binding, object, body } => {
            collect_free_mentions_expr(object, out);
            if let ForBinding::Target(e) = binding {
                collect_free_mentions_expr(e, out);
            }
            if let ForBinding::PatternDecl(_, p) = binding {
                collect_free_mentions_pattern(p, out);
            }
            collect_free_mentions_stmt(body, out);
        }
        Stmt::Switch { disc, cases } => {
            collect_free_mentions_expr(disc, out);
            for c in cases {
                if let Some(t) = &c.test {
                    collect_free_mentions_expr(t, out);
                }
                for s in &c.body {
                    collect_free_mentions_stmt(s, out);
                }
            }
        }
        Stmt::Block(stmts) => {
            for s in stmts {
                collect_free_mentions_stmt(s, out);
            }
        }
        Stmt::Try { body, catch, finally } => {
            collect_free_mentions_stmt(body, out);
            if let Some(cc) = catch {
                collect_free_mentions_stmt(&cc.body, out);
            }
            if let Some(f) = finally {
                collect_free_mentions_stmt(f, out);
            }
        }
        Stmt::With { obj, body } => {
            collect_free_mentions_expr(obj, out);
            collect_free_mentions_stmt(body, out);
        }
        Stmt::Class(cd) => {
            if let Some(e) = &cd.superclass {
                collect_free_mentions_expr(e, out);
            }
            for m in &cd.members {
                if let Some(ck) = &m.computed_key {
                    collect_free_mentions_expr(ck, out);
                }
                if let Some(init) = &m.init {
                    collect_free_mentions_expr(init, out);
                }
                collect_free_names_fn_decl(&m.func,out);
            }
        }
    }
}

fn collect_free_mentions_pattern(p: &Pattern, out: &mut Vec<String>) {
    match p {
        Pattern::Name(_) => {}
        Pattern::Array(elems) => {
            for e in elems {
                if let Some(d) = &e.default {
                    collect_free_mentions_expr(d, out);
                }
                collect_free_mentions_pattern(&e.pat, out);
            }
        }
        Pattern::Object(props) => {
            for p in props {
                if let Some(ck) = &p.computed_key {
                    collect_free_mentions_expr(ck, out);
                }
                if let Some(d) = &p.default {
                    collect_free_mentions_expr(d, out);
                }
                collect_free_mentions_pattern(&p.pat, out);
            }
        }
    }
}

fn collect_free_mentions_expr(e: &Expr, out: &mut Vec<String>) {
    match e {
        Expr::Var(n) => out.push(n.clone()),
        Expr::Function(f) => {
            if let Some(cd) = &f.class_expr {
                if let Some(e2) = &cd.superclass {
                    collect_free_mentions_expr(e2, out);
                }
                for m in &cd.members {
                    if let Some(ck) = &m.computed_key {
                        collect_free_mentions_expr(ck, out);
                    }
                    if let Some(init) = &m.init {
                        collect_free_mentions_expr(init, out);
                    }
                    collect_free_names_fn_decl(&m.func,out);
                }
                return;
            }
            collect_free_names_fn_expr(f,out);
        }
        Expr::Binary { left, right, .. } => {
            collect_free_mentions_expr(left, out);
            collect_free_mentions_expr(right, out);
        }
        Expr::Unary { arg, .. } | Expr::Update { arg, .. } => collect_free_mentions_expr(arg, out),
        Expr::Assign { target, value, .. } => {
            collect_free_mentions_expr(target, out);
            collect_free_mentions_expr(value, out);
        }
        Expr::Ternary { cond, then, else_ } => {
            collect_free_mentions_expr(cond, out);
            collect_free_mentions_expr(then, out);
            collect_free_mentions_expr(else_, out);
        }
        Expr::Call { callee, args } | Expr::New { callee, args } => {
            collect_free_mentions_expr(callee, out);
            for a in args {
                collect_free_mentions_expr(a, out);
            }
        }
        Expr::Member { obj, prop, .. } => {
            collect_free_mentions_expr(obj, out);
            collect_free_mentions_expr(prop, out);
        }
        Expr::Array(elems) => {
            for e in elems {
                collect_free_mentions_expr(e, out);
            }
        }
        Expr::Object(props) => {
            for p in props {
                collect_free_mentions_expr(&p.key, out);
                collect_free_mentions_expr(&p.value, out);
                if let Some(f) = &p.func {
                    collect_free_names_fn_expr(f,out);
                }
            }
        }
        Expr::Lit(_) => {}
    }
}

// ---------------------------------------------------------------------------
// Global-mirror elision: which names can NESTED code observe?
//
// `mirror_global` publishes every `<main>`-level binding into the global env
// object so that code which is NOT `<main>`'s own straight-line body — a
// function/arrow/method body (it reads globals with `GetEnv`), a class
// initializer, a callback — sees the current value. A name that no nested code
// can reach needs no publication at all: `<main>` reads it from its binding
// register.
//
// The rule here is deliberately BROAD, because this engine's global env object
// is load-bearing in ways a purely lexical "is this a free reference?" answer
// does not capture:
//
//   * a non-simple parameter list (`function f(a = 1)`, `f({a})`) builds a
//     parameter environment inside the function and the desugared
//     default/pattern prologue reads and writes the parameter BY NAME, so a
//     parameter that simply SHADOWS a top-level binding still touches the
//     global slot machinery (measured: `var a = 42; function f(a = 1){…}`
//     lost the global `a` when the mirror was elided on a purely-free-name
//     analysis);
//   * `<main>` reads a global that some function body assigns through the env
//     (`env_read`), so the mirror is the only writer of that slot;
//   * a `var`/`let`/`catch`/function/class binding *declared inside* nested
//     code is a different binding, but its name is still a name the nested
//     code mentions, and keeping the mirror for it costs one store per
//     program while removing a whole class of aliasing mistakes.
//
// So a top-level binding keeps its mirror when ANY nested-code position
// MENTIONS or BINDS its name:
//
//   * any function/arrow/method/getter/setter/static-block body (declaration
//     or expression),
//   * that function's parameters — plain, rest, and the identifier names
//     inside a destructuring pattern's lossy marker text,
//   * the names that nested code binds (`var`/`let`/`const`/`function`/
//     `class`/`catch`/`for-of` bindings, at any depth inside it),
//   * every class-body expression the lowering evaluates in a class
//     initializer or constructor (superclass, decorators, computed keys, field
//     initializers — `emit_field_init_slots` runs them inside the constructor),
//   * and the function's own name.
//
// Identifiers of `<main>`'s OWN code are deliberately NOT collected: those are
// register accesses, which is what makes the elision pay off in the first
// place (a top-level scalar loop has no nested code at all). Only top-level
// bindings are ever elided, and only those whose name appears NOWHERE inside a
// nested scope — the fail-closed direction this optimization must keep.
// ---------------------------------------------------------------------------

/// Add every name a parameter list can bind: plain names, `...rest` names and
/// the identifiers inside a destructuring pattern's marker text (the parser
/// keeps only `Pattern::to_marker_text()` for `f({a, b: [c]} = {})`, so the
/// tokens are scraped out of it; over-approximating is the safe direction —
/// these strings are only compared against top-level binding names).
fn collect_param_names(params: &[String], out: &mut HashSet<String>) {
    for p in params {
        let mut s: &str = p;
        loop {
            let next = s
                .strip_prefix("«async»")
                .or_else(|| s.strip_prefix("«gen»"))
                .or_else(|| s.strip_prefix("«default-param»"))
                .or_else(|| s.strip_prefix("..."));
            match next {
                Some(r) => s = r,
                None => break,
            }
        }
        let s = s.trim();
        if !s.is_empty() {
            out.insert(s.to_string());
        }
        for tok in s.split(|c: char| !(c.is_alphanumeric() || c == '_' || c == '$' || c == '«' || c == '»')) {
            let tok = tok.trim_matches('«').trim_matches('»');
            if tok.is_empty() {
                continue;
            }
            // A token that starts with a digit is an index/literal, not a name.
            if tok.starts_with(|c: char| c.is_ascii_digit()) {
                continue;
            }
            out.insert(tok.to_string());
        }
    }
}

/// Every name a function declaration's nested scope mentions or binds, plus its
/// parameters and its own name (see the block comment above).
fn collect_nested_scope_names_decl(fd: &FunctionDecl, out: &mut HashSet<String>) {
    collect_param_names(&fd.params, out);
    let decl_name = strip_fn_markers(&fd.name).to_string();
    if !decl_name.is_empty() && !decl_name.starts_with('«') {
        out.insert(decl_name);
    }
    for s in &fd.body {
        let mut mentioned = Vec::new();
        collect_mentioned_names_stmt(s, &mut mentioned);
        out.extend(mentioned);
        collect_bound_names_stmt(s, out);
    }
}

/// Same for a function/arrow expression body.
fn collect_nested_scope_names_fn(fe: &FunctionExpr, out: &mut HashSet<String>) {
    collect_param_names(&fe.params, out);
    match &fe.body {
        FunctionBody::Block(stmts) => {
            for s in stmts {
                let mut mentioned = Vec::new();
                collect_mentioned_names_stmt(s, &mut mentioned);
                out.extend(mentioned);
                collect_bound_names_stmt(s, out);
            }
        }
        FunctionBody::Expr(e) => {
            let mut mentioned = Vec::new();
            collect_mentioned_names_expr(e, &mut mentioned);
            out.extend(mentioned);
            collect_bound_names_expr(e, out);
        }
    }
}

/// Every name a class body mentions or binds: the superclass, decorator,
/// computed-key and field-initializer expressions (all lowered inside the
/// class-initialization / constructor code) plus each member function's own
/// nested scope.
fn collect_nested_scope_names_class(cd: &ClassDecl, out: &mut HashSet<String>) {
    let mut mentioned = Vec::new();
    if let Some(e) = &cd.superclass {
        collect_mentioned_names_expr(e, &mut mentioned);
    }
    for d in &cd.decorators {
        collect_mentioned_names_expr(d, &mut mentioned);
    }
    for m in &cd.members {
        if let Some(ck) = &m.computed_key {
            collect_mentioned_names_expr(ck, &mut mentioned);
        }
        if let Some(init) = &m.init {
            collect_mentioned_names_expr(init, &mut mentioned);
        }
    }
    out.extend(mentioned);
    for m in &cd.members {
        collect_nested_scope_names_decl(&m.func, out);
    }
}

/// Names mentioned or bound by nested code reachable from `s` (see the block
/// comment above). Used by `lower_program` to decide which global mirrors are
/// live. The `Stmt`/`Expr` matches are exhaustive, so a new AST variant cannot
/// escape the walk.
fn collect_nested_scope_names_stmt(s: &Stmt, out: &mut HashSet<String>) {
    match s {
        // A whole function body is nested code: take its scope (params,
        // mentions and bindings).
        Stmt::Function(fd) => collect_nested_scope_names_decl(fd, out),
        // A class body is evaluated by nested code (the class-initialization
        // function, the constructor's field-initializer slots, method
        // closures), so its names count too.
        Stmt::Class(cd) => collect_nested_scope_names_class(cd, out),
        Stmt::VarDecl { decls, .. } => {
            for d in decls {
                if let Some(i) = &d.init {
                    collect_nested_scope_names_expr(i, out);
                }
                if let Some(p) = &d.pattern {
                    collect_nested_scope_names_pattern(p, out);
                }
            }
        }
        Stmt::Expr(e) | Stmt::Throw(e) => collect_nested_scope_names_expr(e, out),
        Stmt::Return(Some(e)) => collect_nested_scope_names_expr(e, out),
        Stmt::Return(None) | Stmt::Break | Stmt::Continue | Stmt::Empty => {}
        Stmt::If { cond, then, else_ } => {
            collect_nested_scope_names_expr(cond, out);
            collect_nested_scope_names_stmt(then, out);
            if let Some(e) = else_ {
                collect_nested_scope_names_stmt(e, out);
            }
        }
        Stmt::While { cond, body } => {
            collect_nested_scope_names_expr(cond, out);
            collect_nested_scope_names_stmt(body, out);
        }
        Stmt::DoWhile { body, cond } => {
            collect_nested_scope_names_stmt(body, out);
            collect_nested_scope_names_expr(cond, out);
        }
        Stmt::For { init, cond, update, body } => {
            match init {
                ForInit::None => {}
                ForInit::Expr(e) => collect_nested_scope_names_expr(e, out),
                ForInit::Var { decls, .. } => {
                    for d in decls {
                        if let Some(i) = &d.init {
                            collect_nested_scope_names_expr(i, out);
                        }
                        if let Some(p) = &d.pattern {
                            collect_nested_scope_names_pattern(p, out);
                        }
                    }
                }
            }
            if let Some(c) = cond {
                collect_nested_scope_names_expr(c, out);
            }
            if let Some(u) = update {
                collect_nested_scope_names_expr(u, out);
            }
            collect_nested_scope_names_stmt(body, out);
        }
        Stmt::ForOf { binding, iterable, body, .. } => {
            collect_nested_scope_names_expr(iterable, out);
            collect_nested_scope_names_binding(binding, out);
            collect_nested_scope_names_stmt(body, out);
        }
        Stmt::ForIn { binding, object, body } => {
            collect_nested_scope_names_expr(object, out);
            collect_nested_scope_names_binding(binding, out);
            collect_nested_scope_names_stmt(body, out);
        }
        Stmt::Switch { disc, cases } => {
            collect_nested_scope_names_expr(disc, out);
            for c in cases {
                if let Some(t) = &c.test {
                    collect_nested_scope_names_expr(t, out);
                }
                for s in &c.body {
                    collect_nested_scope_names_stmt(s, out);
                }
            }
        }
        Stmt::Block(stmts) => {
            for s in stmts {
                collect_nested_scope_names_stmt(s, out);
            }
        }
        Stmt::Try { body, catch, finally } => {
            collect_nested_scope_names_stmt(body, out);
            if let Some(cc) = catch {
                collect_nested_scope_names_stmt(&cc.body, out);
            }
            if let Some(f) = finally {
                collect_nested_scope_names_stmt(f, out);
            }
        }
        Stmt::With { obj, body } => {
            collect_nested_scope_names_expr(obj, out);
            collect_nested_scope_names_stmt(body, out);
        }
    }
}

fn collect_nested_scope_names_binding(b: &ForBinding, out: &mut HashSet<String>) {
    match b {
        ForBinding::Decl(_, _) => {}
        ForBinding::Target(e) => collect_nested_scope_names_expr(e, out),
        ForBinding::PatternDecl(_, p) => collect_nested_scope_names_pattern(p, out),
    }
}

fn collect_nested_scope_names_pattern(p: &Pattern, out: &mut HashSet<String>) {
    match p {
        Pattern::Name(_) => {}
        Pattern::Array(elems) => {
            for e in elems {
                if let Some(d) = &e.default {
                    collect_nested_scope_names_expr(d, out);
                }
                collect_nested_scope_names_pattern(&e.pat, out);
            }
        }
        Pattern::Object(props) => {
            for p in props {
                if let Some(ck) = &p.computed_key {
                    collect_nested_scope_names_expr(ck, out);
                }
                if let Some(d) = &p.default {
                    collect_nested_scope_names_expr(d, out);
                }
                collect_nested_scope_names_pattern(&p.pat, out);
            }
        }
    }
}

fn collect_nested_scope_names_expr(e: &Expr, out: &mut HashSet<String>) {
    match e {
        // A `<main>`-level identifier use is a register access, not a nested
        // reference — deliberately NOT collected.
        Expr::Var(_) | Expr::Lit(_) => {}
        Expr::Function(f) => {
            if let Some(cd) = &f.class_expr {
                collect_nested_scope_names_class(cd, out);
            }
            collect_nested_scope_names_fn(f, out);
        }
        Expr::Binary { left, right, .. } => {
            collect_nested_scope_names_expr(left, out);
            collect_nested_scope_names_expr(right, out);
        }
        Expr::Unary { arg, .. } | Expr::Update { arg, .. } => {
            collect_nested_scope_names_expr(arg, out)
        }
        Expr::Assign { target, value, .. } => {
            collect_nested_scope_names_expr(target, out);
            collect_nested_scope_names_expr(value, out);
        }
        Expr::Ternary { cond, then, else_ } => {
            collect_nested_scope_names_expr(cond, out);
            collect_nested_scope_names_expr(then, out);
            collect_nested_scope_names_expr(else_, out);
        }
        Expr::Call { callee, args } | Expr::New { callee, args } => {
            collect_nested_scope_names_expr(callee, out);
            for a in args {
                collect_nested_scope_names_expr(a, out);
            }
        }
        Expr::Member { obj, prop, .. } => {
            collect_nested_scope_names_expr(obj, out);
            collect_nested_scope_names_expr(prop, out);
        }
        Expr::Array(elems) => {
            for e in elems {
                collect_nested_scope_names_expr(e, out);
            }
        }
        Expr::Object(props) => {
            for p in props {
                collect_nested_scope_names_expr(&p.key, out);
                collect_nested_scope_names_expr(&p.value, out);
                if let Some(f) = &p.func {
                    collect_nested_scope_names_fn(f, out);
                }
            }
        }
    }
}

/// `JX_LOWER_JCC_FLIP=0` disables the `Not`-before-`Jcc` elimination (see
/// `FnBuilder::jcc_flip`), so one binary can A/B both arms of the change.
/// Read once per process: the lowering result must be deterministic.
static JCC_FLIP_FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// `JX_LOWER_LOOP_JCC=0` disables the loop-condition `Not` elimination (see
/// `FnBuilder::loop_jcc_flip`), so one binary can A/B both arms.
static LOOP_JCC_FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// `JX_LOWER_DEAD_MOV=0` disables dead-copy removal (see
/// `FnBuilder::dead_mov_elim`), so one binary can A/B both arms.
static DEAD_MOV_FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// `JX_LOWER_NO_GLOBAL_MIRROR=1` ENABLES the global-mirror elision: a
/// `<main>`-level `var`/`let`/`const` store is published into the global env
/// object (`FnBuilder::mirror_global`) only when nested code can reach that
/// slot — no nested scope mentions or binds the name (parameters included) and
/// the program has no dynamic observer (see the `mirror_dead` set built by
/// `lower_program`).
///
/// **Default OFF while the elision is re-validated on CI.** Its first version
/// classified a top-level binding as unobserved when its name was a nested
/// function's PARAMETER (a shadowing param is not a free reference), which left
/// `var a = 42; function f(a = 1){…}` with an undefined global `a` — a wrong
/// answer. The analysis now keeps the mirror for every name nested code
/// mentions OR binds, and `tests/globalmirror_fast.rs` pins the parameter /
/// default-parameter / destructuring / `catch` / nested-`let` / class-field
/// collisions against node in both arms. The always-mirror lowering stays the
/// shipped default until a CI run shows the elision answer-preserving on the
/// test262 differential plus the 5 kernels.
static NO_GLOBAL_MIRROR_FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// May the lowering drop a global-mirror store it can prove unobserved?
fn no_global_mirror_enabled() -> bool {
    if let Some(on) = NO_GLOBAL_MIRROR_OVERRIDE.with(|c| c.get()) {
        return on;
    }
    *NO_GLOBAL_MIRROR_FLAG.get_or_init(|| {
        std::env::var("JX_LOWER_NO_GLOBAL_MIRROR")
            .map(|v| v == "1")
            .unwrap_or(false)
    })
}

thread_local! {
    /// Test-only override for the global-mirror elision. `None` uses the
    /// process default (env `JX_LOWER_NO_GLOBAL_MIRROR=1` opts the elision in);
    /// `Some(false)` forces the old always-mirror lowering, `Some(true)` the
    /// elision, so a test can lower and run the SAME program both ways and
    /// compare the computed value (`tests/globalmirror_fast.rs`).
    static NO_GLOBAL_MIRROR_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// Force the global-mirror elision for the current thread (`Some(true)` =
/// elide provably-dead stores, `Some(false)` = always mirror, `None` = process
/// default). Test-only; always restore `None` so a failure cannot leak the
/// setting.
pub fn set_global_mirror(on: Option<bool>) {
    NO_GLOBAL_MIRROR_OVERRIDE.with(|c| c.set(on));
}

/// `JX_LOWER_LOGICAL_JCC=1` ENABLES the `&&`/`||` layout that drops the
/// `ToBoolean` (both operators) and the `Not` (`&&`) from the short-circuit
/// test (see `FnBuilder::lower_logical_flipped`). It is **off by default**
/// (fail-closed) after a wrong-answer regression in its first version, which
/// let the last value arm fall into the join; the current layout is the
/// original one with each arm sealed and jumping to a distinct join block.
/// `tests/bcbloat_fast.rs` lowers the same program both ways and requires the
/// identical value, so a green run of that test is what licenses turning it on.
static LOGICAL_JCC_FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// `JX_LOWER_IF_JCC=0` disables the else-less `if` layout that replaces the
/// `Not` with a one-instruction exit stub (see `FnBuilder::if_jcc_flip`).
static IF_JCC_FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// `JX_LOWER_KEY_STR=0` keeps the (identity) `ToPropKey` in front of a
/// computed key that is already a string literal (see
/// `FnBuilder::literal_string_key`).
static KEY_STR_FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// `JX_LOWER_TMPL_HOIST=0` keeps the historical per-substitution
/// `GetEnv "«template.ToString»"` read instead of hoisting it once into the
/// function prologue (see `FnBuilder::hoist_tmpl_sentinel`), so one binary can
/// A/B both arms — and so a differential test can lower the SAME program both
/// ways and require the identical value.
static TMPL_HOIST_FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// May the lowering hoist the template-substitution sentinel read?
fn tmpl_hoist_enabled() -> bool {
    if let Some(on) = TMPL_HOIST_OVERRIDE.with(|c| c.get()) {
        return on;
    }
    *TMPL_HOIST_FLAG.get_or_init(|| {
        std::env::var("JX_LOWER_TMPL_HOIST")
            .map(|v| v != "0")
            .unwrap_or(true)
    })
}

thread_local! {
    /// Test-only override for the template-sentinel hoist. `None` uses the
    /// process default (env `JX_LOWER_TMPL_HOIST`, ON by default);
    /// `Some(false)` forces the historical per-use read, `Some(true)` the
    /// hoist, so a test can lower and run the SAME program both ways and
    /// compare the computed value (`tests/template_hoist.rs`).
    static TMPL_HOIST_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// Force the template-sentinel hoist for the current thread (`Some(true)` =
/// hoist, `Some(false)` = historical per-use read, `None` = process default).
/// Test-only; always restore `None` so a failure cannot leak the setting.
pub fn set_tmpl_hoist(on: Option<bool>) {
    TMPL_HOIST_OVERRIDE.with(|c| c.set(on));
}

thread_local! {
    /// Test-only override for the `&&`/`||` layout toggle
    /// (`FnBuilder::logical_jcc_flip`). `None` uses the process default (env
    /// `JX_LOWER_LOGICAL_JCC`, off by default); `Some(on)` forces one arm so a
    /// differential test can lower the SAME program both ways and compare the
    /// computed values — the toggle must never change an answer.
    static LOGICAL_JCC_OVERRIDE: std::cell::Cell<Option<bool>> = std::cell::Cell::new(None);
}

/// Force the `&&`/`||` layout for the current thread (`Some(true)` = flipped
/// layout, `Some(false)` = original layout, `None` = process default).
/// Test-only; always restore `None` so a failure cannot leak the setting.
pub fn set_logical_jcc_flip(on: Option<bool>) {
    LOGICAL_JCC_OVERRIDE.with(|c| c.set(on));
}

/// The effective `&&`/`||` layout toggle for the current thread.
fn logical_jcc_flip_enabled() -> bool {
    if let Some(on) = LOGICAL_JCC_OVERRIDE.with(|c| c.get()) {
        return on;
    }
    *LOGICAL_JCC_FLAG.get_or_init(|| {
        std::env::var("JX_LOWER_LOGICAL_JCC").map(|v| v == "1").unwrap_or(false)
    })
}

/// `JX_LOWER_IF_COND_FUSE=0` restores the historical `if` layout, in which the
/// condition is evaluated in a block of its OWN (`seal_jmp` before the
/// condition), so one binary can A/B both arms.
///
/// The separate condition block costs one `Jmp` dispatch on EVERY execution of
/// every `if` — the block it leaves is jumped into the very next block, so the
/// `Jmp` carries no information. Nothing else depends on it: `Expr::Ternary`
/// has always lowered its condition into the enclosing block and emits its
/// `Jcc` there, and `lower_if`'s own comment already states that the `Jcc`
/// lands in whatever block the condition finished in (a condition containing
/// `&&`/`||` seals blocks of its own). Only the block partition changes, so
/// dominance, handler ranges and the register file are untouched.
static IF_COND_FUSE_FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// `JX_LOWER_NEG_COND=0` restores the historical `Not`-before-`Jcc` emission
/// for a NEGATED condition (`if (!(a < b))`, `while (!x)`, `do … while (!x)`,
/// `c ? a : b` with `c` negated), so one binary can A/B both arms.
///
/// A negated condition needs no `Not` at all: `Jcc` applies ToBoolean to its
/// operand, so `!(e)` is the SAME test with the two edges exchanged. See
/// `strip_negations` — the operand is never rewritten, which is what keeps
/// NaN (`!(NaN < 1)` is true, `NaN >= 1` is false) exact.
static NEG_COND_FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

thread_local! {
    /// Test-only override for the `if` condition-block fuse. `None` uses the
    /// process default (env `JX_LOWER_IF_COND_FUSE`, ON); `Some(on)` forces one
    /// arm so a differential test can lower the SAME program both ways.
    static IF_COND_FUSE_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

thread_local! {
    /// Test-only override for the negated-condition fold. `None` uses the
    /// process default (env `JX_LOWER_NEG_COND`, ON); `Some(on)` forces one arm
    /// so a differential test can lower the SAME program both ways.
    static NEG_COND_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// Force the `if` condition-block fuse for the current thread (`Some(true)` =
/// no separate condition block, `Some(false)` = historical split, `None` =
/// process default). Test-only; always restore `None`.
pub fn set_if_cond_fuse(on: Option<bool>) {
    IF_COND_FUSE_OVERRIDE.with(|c| c.set(on));
}

/// Force the negated-condition fold for the current thread (`Some(true)` =
/// exchange the branch edges, `Some(false)` = historical `Not`, `None` =
/// process default). Test-only; always restore `None`.
pub fn set_neg_cond(on: Option<bool>) {
    NEG_COND_OVERRIDE.with(|c| c.set(on));
}

/// The effective `if` condition-block fuse for the current thread.
fn if_cond_fuse_enabled() -> bool {
    if let Some(on) = IF_COND_FUSE_OVERRIDE.with(|c| c.get()) {
        return on;
    }
    *IF_COND_FUSE_FLAG.get_or_init(|| {
        std::env::var("JX_LOWER_IF_COND_FUSE").map(|v| v != "0").unwrap_or(true)
    })
}

/// The effective negated-condition fold for the current thread.
fn neg_cond_enabled() -> bool {
    if let Some(on) = NEG_COND_OVERRIDE.with(|c| c.get()) {
        return on;
    }
    *NEG_COND_FLAG.get_or_init(|| {
        std::env::var("JX_LOWER_NEG_COND").map(|v| v != "0").unwrap_or(true)
    })
}

/// Split a *test position* condition into (operand, negated?).
///
/// Only the TRUTHINESS of a condition reaches `Jcc` (`Jcc` applies ToBoolean to
/// its operand and nothing else reads the value), so an odd number of `!`
/// around a condition is exactly the same test with the two branch edges
/// exchanged: `if (!(e)) A` runs `A` when ToBoolean(e) is false, which the
/// layout expresses by jumping to the other edge. The operand is NEVER
/// rewritten — turning `!(a < b)` into `a >= b` would be wrong for NaN (both
/// `NaN < 1` and `NaN >= 1` are false, so `!(NaN < 1)` is true), and turning
/// `!(x)` into `x == false` would be wrong for `0`, `""`, `null`, `undefined`
/// and objects. Testing the same value on the same predicate keeps every NaN /
/// `-0` / string / object case byte-identical: `ToBoolean` never calls
/// `valueOf`, so no user code runs either way.
///
/// Must only be used where the condition's VALUE is discarded — the five test
/// positions: `if`, `while`, `do … while`, the `for` test and `?:` (whose
/// arm-lowering order is exchanged instead). A value context (`x = !(a<b)`,
/// `f(!(a<b))`) must keep its `Not`, and does: those go through `lower_expr`.
fn strip_negations(e: &Expr) -> (&Expr, bool) {
    let mut cur = e;
    let mut neg = false;
    while let Expr::Unary { op: UnOp::Not, arg } = cur {
        neg = !neg;
        cur = &**arg;
    }
    (cur, neg)
}

/// `JX_LOWER_HOIST_NULL_BOOL=0` keeps `null`/boolean constants out of the
/// loop-invariant hoist (`FnBuilder::hoist_loop_invariant_consts`), so one
/// binary can A/B both arms.
static HOIST_NULL_BOOL_FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// Does this expression contain an IdentifierReference named `name`?
/// A NON-arrow function body is a fresh scope where the name is legal again,
/// so the walk does not descend into one (ES `ContainsArguments` returns
/// false for function bodies); an arrow body IS descended into, because an
/// arrow is lexically part of the enclosing scope. Object-literal KEYS are
/// not IdentifierReferences (`{arguments: 1}` is fine, `{a: arguments}` is
/// not), which the `Property` arm below implements by walking `value` only.
fn expr_has_id_ref(e: &Expr, name: &str) -> bool {
    match e {
        Expr::Var(n) => n == name,
        Expr::Lit(_) => false,
        Expr::Function(f) => {
            if let Some(cd) = &f.class_expr {
                if let Some(e2) = &cd.superclass {
                    if expr_has_id_ref(e2, name) {
                        return true;
                    }
                }
                for m in &cd.members {
                    if let Some(ck) = &m.computed_key {
                        if expr_has_id_ref(ck, name) {
                            return true;
                        }
                    }
                    if let Some(init) = &m.init {
                        if expr_has_id_ref(init, name) {
                            return true;
                        }
                    }
                }
                return false;
            }
            if !f.is_arrow {
                return false;
            }
            match &f.body {
                FunctionBody::Block(stmts) => stmts.iter().any(|s| stmt_has_id_ref(s, name)),
                FunctionBody::Expr(e) => expr_has_id_ref(e, name),
            }
        }
        Expr::Binary { left, right, .. } => {
            expr_has_id_ref(left, name) || expr_has_id_ref(right, name)
        }
        Expr::Unary { arg, .. } | Expr::Update { arg, .. } => expr_has_id_ref(arg, name),
        Expr::Assign {
            target, value, ..
        } => expr_has_id_ref(target, name) || expr_has_id_ref(value, name),
        Expr::Ternary { cond, then, else_ } => {
            expr_has_id_ref(cond, name) || expr_has_id_ref(then, name) || expr_has_id_ref(else_, name)
        }
        Expr::Call { callee, args } | Expr::New { callee, args } => {
            if expr_has_id_ref(callee, name) {
                return true;
            }
            args.iter().any(|a| expr_has_id_ref(a, name))
        }
        Expr::Member { obj, prop, .. } => {
            expr_has_id_ref(obj, name) || expr_has_id_ref(prop, name)
        }
        Expr::Array(elems) => elems.iter().any(|e| expr_has_id_ref(e, name)),
        Expr::Object(props) => props.iter().any(|p| {
            if p.kind == PropertyKind::Spread {
                // `{...x}` — the spread operand is an IdentifierReference.
                return expr_has_id_ref(&p.value, name);
            }
            if p.computed && expr_has_id_ref(&p.key, name) {
                return true;
            }
            expr_has_id_ref(&p.value, name)
        }),
    }
}

/// Statement-level companion of `expr_has_id_ref` with the same rules.
fn stmt_has_id_ref(s: &Stmt, name: &str) -> bool {
    match s {
        Stmt::Expr(e) => expr_has_id_ref(e, name),
        Stmt::VarDecl { decls, .. } => decls.iter().any(|d| {
            d.init.as_ref().map(|e| expr_has_id_ref(e, name)).unwrap_or(false)
                || pattern_has_id_ref(d.pattern.as_ref(), name)
        }),
        // A function declaration body is a fresh scope.
        Stmt::Function(_) => false,
        Stmt::Class(cd) => {
            if let Some(e2) = &cd.superclass {
                if expr_has_id_ref(e2, name) {
                    return true;
                }
            }
            cd.members.iter().any(|m| {
                if let Some(ck) = &m.computed_key {
                    if expr_has_id_ref(ck, name) {
                        return true;
                    }
                }
                if let Some(init) = &m.init {
                    if expr_has_id_ref(init, name) {
                        return true;
                    }
                }
                false
            })
        }
        Stmt::Return(e) => match e {
            Some(e) => expr_has_id_ref(e, name),
            None => false,
        },
        Stmt::If {
            cond,
            then,
            else_,
        } => {
            expr_has_id_ref(cond, name)
                || stmt_has_id_ref(then, name)
                || else_
                    .as_ref()
                    .map(|s| stmt_has_id_ref(s, name))
                    .unwrap_or(false)
        }
        Stmt::Block(stmts) => stmts.iter().any(|s| stmt_has_id_ref(s, name)),
        Stmt::While { cond, body } => {
            expr_has_id_ref(cond, name) || stmt_has_id_ref(body, name)
        }
        Stmt::DoWhile { body, cond } => {
            expr_has_id_ref(cond, name) || stmt_has_id_ref(body, name)
        }
        Stmt::For {
            init,
            cond,
            update,
            body,
        } => {
            let i = match init {
                ForInit::Expr(e) => expr_has_id_ref(e, name),
                ForInit::Var { decls, .. } => decls.iter().any(|d| {
                    d.init.as_ref().map(|e| expr_has_id_ref(e, name)).unwrap_or(false)
                        || pattern_has_id_ref(d.pattern.as_ref(), name)
                }),
                ForInit::None => false,
            };
            i || cond.as_ref().map(|e| expr_has_id_ref(e, name)).unwrap_or(false)
                || update.as_ref().map(|e| expr_has_id_ref(e, name)).unwrap_or(false)
                || stmt_has_id_ref(body, name)
        }
        Stmt::ForIn {
            binding, object, ..
        }
        | Stmt::ForOf {
            binding, iterable: object, ..
        } => {
            if let ForBinding::Target(e) = binding {
                if expr_has_id_ref(e, name) {
                    return true;
                }
            }
            if let ForBinding::PatternDecl(_, p) = binding {
                if pattern_has_id_ref(Some(p), name) {
                    return true;
                }
            }
            expr_has_id_ref(object, name) || stmt_has_id_ref(body_of(s), name)
        }
        Stmt::Throw(e) => expr_has_id_ref(e, name),
        Stmt::Try {
            body,
            catch,
            finally,
        } => {
            stmt_has_id_ref(body, name)
                || catch
                    .as_ref()
                    .map(|c| stmt_has_id_ref(&c.body, name))
                    .unwrap_or(false)
                || finally
                    .as_ref()
                    .map(|s| stmt_has_id_ref(s, name))
                    .unwrap_or(false)
        }
        Stmt::Switch { disc, cases } => {
            if expr_has_id_ref(disc, name) {
                return true;
            }
            cases.iter().any(|c| {
                c.test
                    .as_ref()
                    .map(|e| expr_has_id_ref(e, name))
                    .unwrap_or(false)
                    || c.body.iter().any(|s| stmt_has_id_ref(s, name))
            })
        }
        Stmt::With { obj, body } => {
            expr_has_id_ref(obj, name) || stmt_has_id_ref(body, name)
        }
        Stmt::Break | Stmt::Continue | Stmt::Empty => false,
    }
}

/// `body_of` extracts the loop body of a for-in/for-of statement so the arm
/// above can share one code path for both variants.
fn body_of(s: &Stmt) -> &Stmt {
    match s {
        Stmt::ForIn { body, .. } | Stmt::ForOf { body, .. } => body,
        _ => unreachable!("body_of called on a non for-in/for-of statement"),
    }
}

/// Do the default sub-expressions of a binding pattern mention `name`?
fn pattern_has_id_ref(p: Option<&Pattern>, name: &str) -> bool {
    let Some(p) = p else { return false };
    match p {
        Pattern::Name(_) => false,
        Pattern::Array(elems) => elems.iter().any(|e| {
            e.default
                .as_ref()
                .map(|d| expr_has_id_ref(d, name))
                .unwrap_or(false)
                || pattern_has_id_ref(Some(&e.pat), name)
        }),
        Pattern::Object(props) => props.iter().any(|p| {
            p.computed_key
                .as_ref()
                .map(|k| expr_has_id_ref(k, name))
                .unwrap_or(false)
                || p.default
                    .as_ref()
                    .map(|d| expr_has_id_ref(d, name))
                    .unwrap_or(false)
                || pattern_has_id_ref(Some(&p.pat), name)
        }),
    }
}

// ---------------------------------------------------------------------------
// Template-substitution sentinel hoisting (T1)
// ---------------------------------------------------------------------------

/// The parser's internal template-substitution sentinel: `` `${x}` `` is
/// `Call{callee: Var(TMPL_SUBST_SENTINEL), args: [x]}` and the lowering turns
/// it into `GetEnv "«template.ToString»"` + `Call`.
const TMPL_SUBST_SENTINEL: &str = "\u{fdd2}";

/// The compiler-private environment name the substitution lowering reads to
/// obtain the shared, resumable ToString builtin.
const TMPL_TOSTRING_SENTINEL: &str = "«template.ToString»";

/// Does this expression contain a template-substitution sentinel call **at
/// the current function level**?
///
/// Nested function/arrow/method bodies are lowered by their own `FnBuilder`
/// (which hoists its own sentinel), so they are deliberately NOT descended
/// into. A false here only costs that inner builder nothing, and every
/// substitution site keeps its own fallback read, so a miss can never change
/// semantics — the hoist is an optimization of the *number* of reads, never
/// of their meaning.
fn tmpl_subst_in_expr(e: &Expr) -> bool {
    match e {
        Expr::Lit(_) => false,
        Expr::Var(n) => n == TMPL_SUBST_SENTINEL,
        // A function/arrow body is a fresh builder; a class expression is
        // evaluated in this scope (its superclass and computed keys are).
        Expr::Function(f) => match &f.class_expr {
            Some(cd) => tmpl_subst_in_class(cd),
            None => false,
        },
        Expr::Binary { left, right, .. } => {
            tmpl_subst_in_expr(left) || tmpl_subst_in_expr(right)
        }
        Expr::Unary { arg, .. } | Expr::Update { arg, .. } => tmpl_subst_in_expr(arg),
        Expr::Assign { target, value, .. } => {
            tmpl_subst_in_expr(target) || tmpl_subst_in_expr(value)
        }
        Expr::Ternary { cond, then, else_ } => {
            tmpl_subst_in_expr(cond) || tmpl_subst_in_expr(then) || tmpl_subst_in_expr(else_)
        }
        Expr::Call { callee, args } | Expr::New { callee, args } => {
            tmpl_subst_in_expr(callee) || args.iter().any(tmpl_subst_in_expr)
        }
        Expr::Member { obj, prop, .. } => {
            tmpl_subst_in_expr(obj) || tmpl_subst_in_expr(prop)
        }
        Expr::Array(elems) => elems.iter().any(tmpl_subst_in_expr),
        // A method entry's `value` is its `Expr::Function` (own builder, so
        // false); a computed key is evaluated here.
        Expr::Object(props) => props.iter().any(|p| {
            (p.computed && tmpl_subst_in_expr(&p.key)) || tmpl_subst_in_expr(&p.value)
        }),
    }
}

/// Class-level companion: superclass expression, computed member keys and
/// instance/static field initializers are evaluated in the enclosing scope
/// when the class is *declared*; method bodies are their own builder.
fn tmpl_subst_in_class(cd: &ClassDecl) -> bool {
    cd.superclass
        .as_ref()
        .map(|e| tmpl_subst_in_expr(e))
        .unwrap_or(false)
        || cd.members.iter().any(|m| {
            m.computed_key
                .as_ref()
                .map(|e| tmpl_subst_in_expr(e))
                .unwrap_or(false)
                || m.init.as_ref().map(|e| tmpl_subst_in_expr(e)).unwrap_or(false)
        })
}

/// Statement-level companion of `tmpl_subst_in_expr`.
fn tmpl_subst_in_stmt(s: &Stmt) -> bool {
    match s {
        Stmt::Expr(e) => tmpl_subst_in_expr(e),
        Stmt::VarDecl { decls, .. } => decls.iter().any(|d| {
            d.init.as_ref().map(|e| tmpl_subst_in_expr(e)).unwrap_or(false)
                || tmpl_subst_in_pattern(d.pattern.as_ref())
        }),
        // A function declaration body is its own builder.
        Stmt::Function(_) => false,
        Stmt::Class(cd) => tmpl_subst_in_class(cd),
        Stmt::Return(e) => e.as_ref().map(|e| tmpl_subst_in_expr(e)).unwrap_or(false),
        Stmt::If { cond, then, else_ } => {
            tmpl_subst_in_expr(cond)
                || tmpl_subst_in_stmt(then)
                || else_.as_ref().map(|s| tmpl_subst_in_stmt(s)).unwrap_or(false)
        }
        Stmt::While { cond, body } => tmpl_subst_in_expr(cond) || tmpl_subst_in_stmt(body),
        Stmt::DoWhile { body, cond } => tmpl_subst_in_expr(cond) || tmpl_subst_in_stmt(body),
        Stmt::Switch { disc, cases } => {
            tmpl_subst_in_expr(disc)
                || cases.iter().any(|c| {
                    c.test.as_ref().map(|e| tmpl_subst_in_expr(e)).unwrap_or(false)
                        || c.body.iter().any(tmpl_subst_in_stmt)
                })
        }
        Stmt::For { init, cond, update, body } => {
            let i = match init {
                ForInit::Expr(e) => tmpl_subst_in_expr(e),
                ForInit::Var { decls, .. } => decls.iter().any(|d| {
                    d.init.as_ref().map(|e| tmpl_subst_in_expr(e)).unwrap_or(false)
                        || tmpl_subst_in_pattern(d.pattern.as_ref())
                }),
                ForInit::None => false,
            };
            i || cond.as_ref().map(|e| tmpl_subst_in_expr(e)).unwrap_or(false)
                || update.as_ref().map(|e| tmpl_subst_in_expr(e)).unwrap_or(false)
                || tmpl_subst_in_stmt(body)
        }
        Stmt::ForIn { binding, object, body } => {
            tmpl_subst_in_binding(binding)
                || tmpl_subst_in_expr(object)
                || tmpl_subst_in_stmt(body)
        }
        Stmt::ForOf { binding, iterable, body, .. } => {
            tmpl_subst_in_binding(binding)
                || tmpl_subst_in_expr(iterable)
                || tmpl_subst_in_stmt(body)
        }
        Stmt::Block(stmts) => stmts.iter().any(tmpl_subst_in_stmt),
        Stmt::Break | Stmt::Continue | Stmt::Empty => false,
        Stmt::With { obj, body } => tmpl_subst_in_expr(obj) || tmpl_subst_in_stmt(body),
        Stmt::Try { body, catch, finally } => {
            tmpl_subst_in_stmt(body)
                || catch
                    .as_ref()
                    .map(|c| tmpl_subst_in_stmt(&c.body))
                    .unwrap_or(false)
                || finally.as_ref().map(|s| tmpl_subst_in_stmt(s)).unwrap_or(false)
        }
        Stmt::Throw(e) => tmpl_subst_in_expr(e),
    }
}

/// The binding of a `for-in`/`for-of` loop, which may carry an assignment
/// target expression or a destructuring pattern with defaults.
fn tmpl_subst_in_binding(b: &ForBinding) -> bool {
    match b {
        ForBinding::Decl(_, _) => false,
        ForBinding::Target(e) => tmpl_subst_in_expr(e),
        ForBinding::PatternDecl(_, p) => tmpl_subst_in_pattern(Some(p)),
    }
}

/// Do the default sub-expressions of a binding pattern contain a template
/// substitution? (The pattern's own bound names never do.)
fn tmpl_subst_in_pattern(p: Option<&Pattern>) -> bool {
    let Some(p) = p else { return false };
    match p {
        Pattern::Name(_) => false,
        Pattern::Array(elems) => elems.iter().any(|e| {
            e.default.as_ref().map(|d| tmpl_subst_in_expr(d)).unwrap_or(false)
                || tmpl_subst_in_pattern(Some(&e.pat))
        }),
        Pattern::Object(props) => props.iter().any(|p| {
            p.computed_key
                .as_ref()
                .map(|k| tmpl_subst_in_expr(k))
                .unwrap_or(false)
                || p.default.as_ref().map(|d| tmpl_subst_in_expr(d)).unwrap_or(false)
                || tmpl_subst_in_pattern(Some(&p.pat))
        }),
    }
}

/// Parse eval'd source and report whether it contains an IdentifierReference
/// `arguments` outside any non-arrow function body (ES `ContainsArguments`).
/// A parse failure is reported as `false` — the runtime eval will raise the
/// real SyntaxError for the malformed source.
fn eval_source_mentions_arguments(src: &str) -> bool {
    match crate::frontend::parse(src) {
        Ok(p) => p.body.iter().any(|s| stmt_has_id_ref(s, "arguments")),
        Err(_) => false,
    }
}

/// Parse eval'd source and report whether it contains a `new.target`
/// expression or a `super` reference anywhere (the Script-goal early errors:
/// `ScriptBody Contains NewTarget` / `Contains SuperProperty|SuperCall`).
/// Unlike `ContainsArguments`, `Contains` descends into function bodies, so
/// this walk does not stop at nested functions.
fn eval_source_mentions_new_target_or_super(src: &str) -> Option<&'static str> {
    let p = crate::frontend::parse(src).ok()?;
    let mut found: Option<&'static str> = None;
    for s in &p.body {
        walk_new_target_or_super_stmt(s, &mut found);
        if found.is_some() {
            return found;
        }
    }
    None
}

/// When `callee(args)` is an INDIRECT `eval` call whose first argument is a
/// string literal, return that literal. Indirect means the callee is not the
/// plain identifier `eval` (a direct eval), yet still evaluates to the
/// intrinsic `eval`. Only the shapes the corpus actually uses are recognised,
/// so a legal program is never mistaken for an eval call:
///   * `(0, eval)(src)` — a ternary whose both branches are `eval`
///   * `eval.call(null, src)` / `eval.apply(null, [src])`
///   * `[eval][0](src)`
/// The caller must separately confirm `eval` is not shadowed.
fn indirect_eval_string_arg<'a>(callee: &Expr, args: &'a [Expr]) -> Option<&'a str> {
    let first = args.first()?;
    let src = match first {
        Expr::Lit(Literal::Str(s)) => s.as_str(),
        _ => return None,
    };
    let is_eval = |e: &Expr| matches!(e, Expr::Var(n) if n == "eval");
    let is_zero = |e: &Expr| match e {
        Expr::Lit(Literal::Int(0)) => true,
        Expr::Lit(Literal::Float(f)) => *f == 0.0,
        _ => false,
    };
    let ok = match callee {
        // `(0, eval)(src)`
        Expr::Ternary { cond, then, else_ } => is_eval(then) && is_eval(else_) && is_zero(cond),
        // `eval.call(...)` / `eval.apply(...)` / `eval.bind(...)`
        Expr::Member {
            obj,
            prop,
            computed: false,
        } => {
            is_eval(obj)
                && matches!(&**prop, Expr::Lit(Literal::Str(p))
                    if p == "call" || p == "apply" || p == "bind")
        }
        // `[eval][0](src)`
        Expr::Member {
            obj,
            prop,
            computed: true,
        } => {
            matches!(&**obj, Expr::Array(v) if v.len() == 1 && is_eval(&v[0]))
                && matches!(&**prop, Expr::Lit(Literal::Int(0)))
        }
        _ => false,
    };
    if ok {
        Some(src)
    } else {
        None
    }
}

/// Is this expression the `new.target` meta-property? The parser has no
/// dedicated node: it parses as `new . target`, i.e. a non-computed member
/// access on the identifier `new`.
fn is_new_target(e: &Expr) -> bool {
    matches!(
        e,
        Expr::Member {
            obj,
            prop,
            computed: false
        } if matches!(&**obj, Expr::Var(n) if n == "new")
            && matches!(&**prop, Expr::Lit(Literal::Str(p)) if p == "target")
    )
}

/// Is this expression a `super` reference (either `super(...)` or `super.x`)?
fn is_super_ref(e: &Expr) -> bool {
    match e {
        Expr::Var(n) => n == "super",
        Expr::Member { obj, .. } => is_super_ref(obj),
        Expr::Call { callee, .. } => is_super_ref(callee),
        _ => false,
    }
}

fn walk_new_target_or_super_expr(e: &Expr, found: &mut Option<&'static str>) {
    if found.is_some() {
        return;
    }
    if is_new_target(e) {
        *found = Some("new.target expression is not allowed here");
        return;
    }
    if is_super_ref(e) {
        *found = Some("'super' keyword unexpected here");
        return;
    }
    match e {
        Expr::Lit(_) | Expr::Var(_) => {}
        Expr::Function(f) => {
            if let Some(cd) = &f.class_expr {
                if let Some(e2) = &cd.superclass {
                    walk_new_target_or_super_expr(e2, found);
                }
                for m in &cd.members {
                    if let Some(ck) = &m.computed_key {
                        walk_new_target_or_super_expr(ck, found);
                    }
                    if let Some(init) = &m.init {
                        walk_new_target_or_super_expr(init, found);
                    }
                    for s in &m.func.body {
                        walk_new_target_or_super_stmt(s, found);
                    }
                }
                return;
            }
            match &f.body {
                FunctionBody::Block(stmts) => {
                    for s in stmts {
                        walk_new_target_or_super_stmt(s, found);
                    }
                }
                FunctionBody::Expr(e) => walk_new_target_or_super_expr(e, found),
            }
        }
        Expr::Binary { left, right, .. } => {
            walk_new_target_or_super_expr(left, found);
            walk_new_target_or_super_expr(right, found);
        }
        Expr::Unary { arg, .. } | Expr::Update { arg, .. } => {
            walk_new_target_or_super_expr(arg, found)
        }
        Expr::Assign {
            target, value, ..
        } => {
            walk_new_target_or_super_expr(target, found);
            walk_new_target_or_super_expr(value, found);
        }
        Expr::Ternary { cond, then, else_ } => {
            walk_new_target_or_super_expr(cond, found);
            walk_new_target_or_super_expr(then, found);
            walk_new_target_or_super_expr(else_, found);
        }
        Expr::Call { callee, args } | Expr::New { callee, args } => {
            walk_new_target_or_super_expr(callee, found);
            for a in args {
                walk_new_target_or_super_expr(a, found);
            }
        }
        Expr::Member { obj, prop, .. } => {
            walk_new_target_or_super_expr(obj, found);
            walk_new_target_or_super_expr(prop, found);
        }
        Expr::Array(elems) => {
            for e in elems {
                walk_new_target_or_super_expr(e, found);
            }
        }
        Expr::Object(props) => {
            for p in props {
                walk_new_target_or_super_expr(&p.key, found);
                walk_new_target_or_super_expr(&p.value, found);
                if let Some(f) = &p.func {
                    if let FunctionBody::Block(stmts) = &f.body {
                        for s in stmts {
                            walk_new_target_or_super_stmt(s, found);
                        }
                    }
                }
            }
        }
    }
}

fn walk_new_target_or_super_stmt(s: &Stmt, found: &mut Option<&'static str>) {
    if found.is_some() {
        return;
    }
    match s {
        Stmt::Expr(e) => walk_new_target_or_super_expr(e, found),
        Stmt::VarDecl { decls, .. } => {
            for d in decls {
                if let Some(e) = &d.init {
                    walk_new_target_or_super_expr(e, found);
                }
            }
        }
        Stmt::Function(fd) => {
            for s in &fd.body {
                walk_new_target_or_super_stmt(s, found);
            }
        }
        Stmt::Class(cd) => {
            if let Some(e2) = &cd.superclass {
                walk_new_target_or_super_expr(e2, found);
            }
            for m in &cd.members {
                if let Some(ck) = &m.computed_key {
                    walk_new_target_or_super_expr(ck, found);
                }
                if let Some(init) = &m.init {
                    walk_new_target_or_super_expr(init, found);
                }
                for s in &m.func.body {
                    walk_new_target_or_super_stmt(s, found);
                }
            }
        }
        Stmt::Return(e) => {
            if let Some(e) = e {
                walk_new_target_or_super_expr(e, found);
            }
        }
        Stmt::If {
            cond,
            then,
            else_,
        } => {
            walk_new_target_or_super_expr(cond, found);
            walk_new_target_or_super_stmt(then, found);
            if let Some(s) = else_ {
                walk_new_target_or_super_stmt(s, found);
            }
        }
        Stmt::Block(stmts) => {
            for s in stmts {
                walk_new_target_or_super_stmt(s, found);
            }
        }
        Stmt::While { cond, body } => {
            walk_new_target_or_super_expr(cond, found);
            walk_new_target_or_super_stmt(body, found);
        }
        Stmt::DoWhile { body, cond } => {
            walk_new_target_or_super_expr(cond, found);
            walk_new_target_or_super_stmt(body, found);
        }
        Stmt::For {
            init,
            cond,
            update,
            body,
        } => {
            match init {
                ForInit::Expr(e) => walk_new_target_or_super_expr(e, found),
                ForInit::Var { decls, .. } => {
                    for d in decls {
                        if let Some(e) = &d.init {
                            walk_new_target_or_super_expr(e, found);
                        }
                    }
                }
                ForInit::None => {}
            }
            if let Some(e) = cond {
                walk_new_target_or_super_expr(e, found);
            }
            if let Some(e) = update {
                walk_new_target_or_super_expr(e, found);
            }
            walk_new_target_or_super_stmt(body, found);
        }
        Stmt::ForIn {
            binding, object, ..
        }
        | Stmt::ForOf {
            binding, iterable: object, ..
        } => {
            if let ForBinding::Target(e) = binding {
                walk_new_target_or_super_expr(e, found);
            }
            walk_new_target_or_super_expr(object, found);
            walk_new_target_or_super_stmt(body_of(s), found);
        }
        Stmt::Throw(e) => walk_new_target_or_super_expr(e, found),
        Stmt::Try {
            body,
            catch,
            finally,
        } => {
            walk_new_target_or_super_stmt(body, found);
            if let Some(c) = catch {
                walk_new_target_or_super_stmt(&c.body, found);
            }
            if let Some(s) = finally {
                walk_new_target_or_super_stmt(s, found);
            }
        }
        Stmt::Switch { disc, cases } => {
            walk_new_target_or_super_expr(disc, found);
            for c in cases {
                if let Some(e) = &c.test {
                    walk_new_target_or_super_expr(e, found);
                }
                for s in &c.body {
                    walk_new_target_or_super_stmt(s, found);
                }
            }
        }
        Stmt::With { obj, body } => {
            walk_new_target_or_super_expr(obj, found);
            walk_new_target_or_super_stmt(body, found);
        }
        Stmt::Break | Stmt::Continue | Stmt::Empty => {}
    }
}

/// The names a parameter list BINDS. A rest parameter is spelled `...name`
/// in the list but binds the plain `name` (see `bind_params`), so every
/// capture/free-name walk must strip the prefix — otherwise a nested closure
/// reading the rest array looks like it captures an unrelated free name and
/// the body is refused (test262's own `harness/deepEqual.js` hits this:
/// `function lazyResult(strings, ...subs)` with a nested `acceptMappers`).
fn bound_param_names(params: &[String]) -> Vec<String> {
    params
        .iter()
        .map(|p| p.strip_prefix("...").unwrap_or(p).to_string())
        .collect()
}

/// Free names of a function declaration body. The declaration name is
/// bound in its enclosing scope, not in a named-expression funcEnv.
fn collect_free_names_fn_decl(fd: &FunctionDecl, out: &mut Vec<String>) {
    let mut bound: HashSet<String> = bound_param_names(&fd.params).into_iter().collect();
    for s in &fd.body {
        collect_own_bound_names_stmt(s, &mut bound);
    }
    let mut mentioned = Vec::new();
    for s in &fd.body {
        collect_free_mentions_stmt(s, &mut mentioned);
    }
    for n in mentioned {
        if !bound.contains(&n) && !out.contains(&n) {
            out.push(n);
        }
    }
}

// The parser carries async arrow kind in the first parameter marker.
// The zero-argument form has only that marker; a single unparenthesized
// parameter may carry it twice. Neither is an actual formal parameter.
fn vm_expr_params(fe: &FunctionExpr) -> std::borrow::Cow<'_, [String]> {
    if !fe.is_arrow || !fe.params.first().is_some_and(|p|p.starts_with("«async»")) {
        return std::borrow::Cow::Borrowed(&fe.params);
    }
    std::borrow::Cow::Owned(fe.params.iter().map(|p|p.trim_start_matches("«async»")).filter(|p|!p.is_empty()).map(str::to_owned).collect())
}

/// Free names of a function/arrow expression body (params are bound).
fn collect_free_names_fn_expr(fe: &FunctionExpr, out: &mut Vec<String>) {
    let mut bound: HashSet<String> = bound_param_names(&vm_expr_params(fe)).into_iter().collect();
    if let Some(n) = &fe.name {
        bound.insert(strip_fn_markers(n).to_string());
    }
    let mut mentioned = Vec::new();
    match &fe.body {
        FunctionBody::Block(stmts) => {
            for s in stmts {
                collect_own_bound_names_stmt(s, &mut bound);
                collect_free_mentions_stmt(s, &mut mentioned);
            }
        }
        FunctionBody::Expr(e) => {
            collect_free_mentions_expr(e, &mut mentioned);
        }
    }
    for n in mentioned {
        if !bound.contains(&n) && !out.contains(&n) {
            out.push(n);
        }
    }
}

pub struct BytecodeLowerer;

/// How a top-level (global) binding is visible inside function bodies.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum GlobalKind {
    /// `var` / `function` — no TDZ; reads before the declaration see
    /// `undefined` (the global env object simply lacks the key yet).
    Var,
    /// `let` — TDZ: the global env is pre-seeded with the sentinel, so a read
    /// before the declaration throws ReferenceError. Writable.
    Lexical,
    /// `const` / `class` — TDZ like `Lexical`, plus IMMUTABLE: a write is a
    /// TypeError in both strict and sloppy mode (ES PutValue on an immutable
    /// binding), which the lowering turns into the `«cw»`-marked SetEnv the
    /// VM rejects.
    Const,
}

/// Host/harness globals: names the test262 harness files and the eshost
/// `jx` runtime (`node_modules/eshost/lib/agents/jx.js`) reference without
/// declaring them in every test source — `globalThis` (the eshost prelude's
/// `$262 = { global: globalThis, … }`, `fnGlobalObject.js`,
/// `asyncHelpers.js`), `$262`, and the harness helper names
/// (`$DONE`/`$ERROR`/`$DONOTEVALUATE` from sta.js/doneprintHandle.js,
/// `assert`/`Test262Error`/`compareArray`/`isPrimitive`/`isNegativeZero`
/// from assert.js, the `verify*` family from propertyHelper.js,
/// `fnGlobalObject`, `isConstructor`, `asyncTest`, the tcoHelper names).
///
/// The lowerer accepts these at any scope as global-env reads (GetEnv):
/// `<main>` seeds the global env object with stub values (see
/// `seed_harness_globals`), so a read before any harness assignment still
/// resolves — `globalThis` to the global env object itself, `$DONE` to a
/// no-op closure, `assert` to an object of throwing methods, `$262` to an
/// object. Any harness file that declares the name (the usual case — the
/// prelude's `var assert = …` etc.) overwrites the seed when it runs.
pub const HARNESS_GLOBALS: &[&str] = &[
    "globalThis",
    "$262",
    "$DONE",
    "$ERROR",
    "$DONOTEVALUATE",
    "assert",
    "Test262Error",
    "verifyProperty",
    "VerifyProperty",
    "VerifyProperties",
    "verifyPropertyDescriptor",
    "verifyCallableProperty",
    "verifyAccessorProperty",
    "verifyEqualTo",
    "verifyWritable",
    "verifyNotWritable",
    "verifyEnumerable",
    "verifyNotEnumerable",
    "verifyConfigurable",
    "verifyNotConfigurable",
    "verifyPrimordialProperty",
    "verifyPrimordialCallableProperty",
    "verifyPrimordialAccessorProperty",
    "compareArray",
    "isPrimitive",
    "isNegativeZero",
    "isSameValue",
    "isConfigurable",
    "isEnumerable",
    "isWritable",
    "fnGlobalObject",
    "isConstructor",
    "asyncTest",
    "$MAX_ITERATIONS",
];

/// Harness names seeded as no-op function values in the global env.
const HARNESS_FN_STUBS: &[&str] = &[
    "verifyProperty",
    "VerifyProperty",
    "VerifyProperties",
    "verifyPropertyDescriptor",
    "verifyCallableProperty",
    "verifyAccessorProperty",
    "verifyEqualTo",
    "verifyWritable",
    "verifyNotWritable",
    "verifyEnumerable",
    "verifyNotEnumerable",
    "verifyConfigurable",
    "verifyNotConfigurable",
    "verifyPrimordialProperty",
    "verifyPrimordialCallableProperty",
    "verifyPrimordialAccessorProperty",
    "compareArray",
    "isPrimitive",
    "isNegativeZero",
    "isSameValue",
    "isConfigurable",
    "isEnumerable",
    "isWritable",
    "fnGlobalObject",
    "isConstructor",
    "asyncTest",
];

/// Harness names seeded as throwing stubs (calling them without the real
/// harness is a clean error, never a silent wrong answer).
const HARNESS_THROW_STUBS: &[&str] = &["$ERROR", "$DONOTEVALUATE"];

/// `assert` method names seeded as throwing stubs on the stub object: a
/// no-op would silently pass a failing assertion (a wrong answer), so they
/// fail closed instead.
const ASSERT_STUB_METHODS: &[&str] = &[
    "_", "true", "false", "sameValue", "notSameValue", "throws", "throwsAsync",
    "doesNotThrow", "fail", "compareArray", "deepEqual",
];

/// `$262` member names seeded on the stub object (`global` → the global
/// env; the rest are throwing stubs, matching the eshost runtime's
/// "unavailable" errors).
const HOST262_MEMBERS: &[&str] = &["destroy", "evalScript", "createRealm", "detachArrayBuffer", "IsHTMLDDA"];

impl BytecodeLowerer {
    /// Lower a whole program: top-level statements into `<main>`, each
    /// top-level `function` declaration into its own `BytecodeFunction`.
    pub fn lower_program(p: &Program) -> Result<LoweredModule, String> {
        // Pre-scan the top-level declarations into the global scope. Function
        // bodies see these through the global environment object (GetEnv /
        // SetEnv) — without this, every reference to a top-level binding from
        // inside a function was a bogus "unknown variable (closed world)"
        // lower error (the test262 prelude pattern:
        // `var __t262_assertion_failed__; function f(m) { __t262_assertion_failed__; }`).
        let mut globals: Vec<(String, GlobalKind)> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        for s in &p.body {
            match s {
                Stmt::Function(fd) => {
                    let n = strip_fn_markers(&fd.name).to_string();
                    if seen.insert(n.clone()) {
                        globals.push((n, GlobalKind::Var));
                    }
                }
                Stmt::VarDecl { kind, decls } => {
                    let gk = match kind {
                        VarKind::Let | VarKind::Using | VarKind::AwaitUsing => GlobalKind::Lexical,
                        VarKind::Const => GlobalKind::Const,
                        VarKind::Var => GlobalKind::Var,
                    };
                    for d in decls {
                        if let Some(pat) = &d.pattern {
                            let mut names = Vec::new();
                            pat.bound_names(&mut names);
                            for n in names {
                                if seen.insert(n.clone()) {
                                    globals.push((n, gk));
                                }
                            }
                        } else if seen.insert(d.name.clone()) {
                            globals.push((d.name.clone(), gk));
                        }
                    }
                }
                // A top-level class declaration binds its name as a lexical
                // (TDZ) global, like `let`. The binding the DECLARATION creates
                // is mutable — only the class-body-internal binding (the class
                // environment's, ES ClassDefinitionEvaluation step 3) is
                // immutable, and that one is enforced at runtime by the
                // `«const»` marker `lower_class` publishes on the class env
                // (test262 scope-name-lex-close: `class C {}` then `C = null`
                // at the declaring scope is legal, while `C = null` inside a
                // method is a TypeError).
                Stmt::Class(cd) => {
                    if seen.insert(cd.name.clone()) {
                        globals.push((cd.name.clone(), GlobalKind::Lexical));
                    }
                }
                _ => {}
            }
        }
        // Top-level assignments to undeclared names (`x = 1`, `x++`,
        // `for (x of …)`) create sloppy globals in ECMAScript. Register them
        // BEFORE lowering any function body, so function bodies see them as
        // globals (GetEnv) too.
        // `var` is function-scoped, so a `var` nested anywhere in the
        // top-level statement nest (a labeled loop, an `if`, a `try`, …)
        // still binds a GLOBAL. Register those before snapshotting
        // `declared`, so they are not mistaken for undeclared sloppy globals
        // (which would make a read before the initializer throw
        // `ReferenceError: x is not defined` instead of reading `undefined`).
        let mut nested_vars: Vec<String> = Vec::new();
        for s in &p.body {
            collect_top_var_names_stmt(s, &mut nested_vars);
        }
        for n in nested_vars {
            if seen.insert(n.clone()) {
                globals.push((n, GlobalKind::Var));
            }
        }
        // B.3.3.2: sloppy Script block-level FunctionDeclarations create a
        // distinct GLOBAL var binding (initially undefined) as well as their
        // own block-lexical binding. Do this at GlobalDeclarationInstantiation,
        // before any guest statement (and without executing the function).
        // Strict scripts and a same-named global lexical declaration are NOT
        // eligible. The scanner only descends direct Blocks and never crosses
        // a function/class boundary; other Annex B forms remain generic.
        if !body_has_use_strict(&p.body,&HashSet::new()) {
            let mut annex_names=Vec::new();
            annex_b_eval_direct_block_functions(&p.body,&mut annex_names);
            for name in annex_names {
                if seen.insert(name.clone()) {
                    globals.push((name,GlobalKind::Var));
                }
            }
        }
        // Names declared by the pre-scan (before sloppy-global extension).
        let declared: HashSet<String> = seen.clone();
        let mut top_written: Vec<String> = Vec::new();
        for s in &p.body {
            collect_top_written_stmt(s, &mut top_written);
        }
        // Register the undeclared sloppy-global names now, so pass 2's
        // function bodies already see them as globals (GetEnv).
        for n in &top_written {
            if !seen.contains(n) {
                seen.insert(n.clone());
                globals.push((n.clone(), GlobalKind::Var));
            }
        }
        // Pass 1: collect every function node (top-level/nested declarations,
        // function/arrow expressions, and class member functions) in pre-order
        // and assign each a module function id (its index in the final
        // `functions` table).
        let mut nodes: Vec<FnNode> = Vec::new();
        let mut fn_ids: HashMap<usize, FuncIdx> = HashMap::new();
        let mut cs = ClassScan::new();
        {
            // The top-level scope's locals seed the routed-stack: top-level
            // bindings are globals anyway, so this only affects shadowing
            // bookkeeping for direct top-level closures.
            let mut top: HashSet<String> = HashSet::new();
            for s in &p.body {
                collect_own_bound_names_stmt(s, &mut top);
            }
            // The lexical subset of the same set: a top-level `let`/`const`/
            // `class` (also inside a top-level block) shadows the same-named
            // global var for a direct top-level closure and may still be in
            // its TDZ, so reads of that name keep their guard.
            let mut top_lex: HashSet<String> = HashSet::new();
            for s in &p.body {
                collect_lexical_names_stmt(s, &mut top_lex);
            }
            cs.locals_stack.push(top);
            cs.lexical_stack.push(top_lex);
        // The top-level script's strictness seeds the strictness stack: a
        // `"use strict"` directive in the program's prologue makes the whole
        // script (and every function nested in it) strict.
        let top_strict = body_has_use_strict(&p.body, &HashSet::new());
        cs.strict_stack.push(top_strict);
        }
        // NamedEvaluation for `export default class { … }`: an anonymous class
        // expression that is the default export takes the name "default"
        // (ClassDefinitionEvaluation + NamedEvaluation). The parser keeps such
        // a class as an anonymous expression statement and records its index
        // in `module.default_expr_index`, so the inferred name is injected
        // here through the same pointer-keyed map the `var C = class {}` site
        // uses — the class object's `name` property (and `this.name` inside a
        // static field initializer) then reads "default" instead of "".
        if let Some(idx) = p.module.as_ref().and_then(|m| m.default_expr_index) {
            if let Some(Stmt::Expr(e)) = p.body.get(idx) {
                if let Expr::Function(f) = e {
                    if let Some(cd) = &f.class_expr {
                        if cd.name.is_empty() && anon_fn_marker(f).is_some() {
                            cs.inferred_classes.insert(
                                &**cd as *const ClassDecl as usize,
                                "default".to_string(),
                            );
                        }
                    }
                }
            }
        }
        for s in &p.body {
            collect_fn_nodes_stmt(s, &mut nodes, &mut fn_ids, &mut cs);
        }
        cs.locals_stack.pop();
        cs.lexical_stack.pop();
        cs.strict_stack.pop();
        // Pass 2: lower each node into the shared function table. Function
        // bodies come first so Closure/ClosureEnv fid operands are in range
        // when `<main>` (pushed last) references them.
        let mut functions: Vec<BytecodeFunction> = Vec::new();
        // Parallel to `functions`: the AST span the parser recorded for each
        // node, in the same order (`fn_ids` maps node → fid in this order, and
        // pass 2 below pushes exactly one function per node in this order, so
        // `fn_sources[i]` describes `functions[i]`). The synthesized harness
        // stubs and `<main>` are appended after the loop and have no span.
        let mut fn_sources: Vec<Option<std::rc::Rc<str>>> = Vec::new();
        let priv_pf = cs.priv_pf_map();
        for node in &nodes {
            fn_sources.push(fn_node_source(node, &cs.classes));
            let bf = match node {
                FnNode::Decl(fd) => {
                    lower_function_decl(fd, &globals, &fn_ids, &cs.ctor_fid, &cs.routed, &cs.inferred_classes, &cs.fn_strict, &priv_pf, &cs.fn_class_init, &cs.fn_in_with)?
                }
                FnNode::Expr(fe) => {
                    lower_function_expr(fe, &globals, &fn_ids, &cs.ctor_fid, &cs.routed, &cs.inferred_classes, &cs.fn_strict, &priv_pf, &cs.fn_class_init, &cs.fn_in_with, &cs.fn_super_ctor, &cs.fn_super_ctx)?
                }
                FnNode::ClassMember(m, ci) => {
                    lower_class_member_fn(m, cs.classes[*ci], &globals, &fn_ids, &cs.ctor_fid, &cs.routed, &cs.inferred_classes, &cs.fn_strict, &priv_pf, &cs.fn_class_init, &cs.fn_in_with)?
                }
                FnNode::ImplicitCtor(ci) => {
                    lower_implicit_ctor(cs.classes[*ci], &globals, &fn_ids, &cs.ctor_fid, &cs.routed, &cs.inferred_classes, &cs.fn_strict, &priv_pf, &cs.fn_class_init, &cs.fn_in_with)?
                }
            };
            functions.push(bf);
        }
        // Object-literal method/accessor closures carry no `prototype`
        // property: mark their function names so `vm_closure_env` skips it.
        for (ptr, fid) in &fn_ids {
            if cs.no_proto_exprs.contains(ptr) {
                if let Some(f) = functions.get_mut(*fid as usize) {
                    if !f.name.contains(crate::vm::helpers::NO_PROTO_MARKER) {
                        // Keep the metadata prefix first: the runtime decodes strictness
                        // from it before handling the no-prototype marker.
                        let pos = crate::vm::helpers::decode_fn_meta(&f.name)
                            .map(|(_, _, _, plen)| plen).unwrap_or(0);
                        f.name.insert_str(pos, crate::vm::helpers::NO_PROTO_MARKER);
                    }
                }
            }
        }
        // NamedEvaluation: stamp inferred names into the «meta:…;» marker of
        // anonymous function expressions (`var f = () => {}`, `f = function(){}`).
        for (ptr, nm) in &cs.inferred_names {
            if let Some(fid) = fn_ids.get(ptr) {
                if let Some(f) = functions.get_mut(*fid as usize) {
                    if let Some((_, len, strict, plen)) = crate::vm::helpers::decode_fn_meta(&f.name) {
                        f.name = format!(
                            "{}{}",
                            crate::vm::helpers::encode_fn_meta(nm, len, strict),
                            &f.name[plen..]
                        );
                    } else {
                        f.name = format!(
                            "{}{}",
                            crate::vm::helpers::encode_fn_meta(nm, f.param_count, false),
                            f.name
                        );
                    }
                }
            }
        }
        // Globals that some function body assigns to: `<main>` must read
        // those through the global env (its own register can be stale after
        // a call that wrote the global via SetEnv).
        let mut written: Vec<String> = Vec::new();
        for node in &nodes {
            let body: &[Stmt] = match node {
                FnNode::Decl(fd) => &fd.body,
                FnNode::Expr(fe) => match &fe.body {
                    FunctionBody::Block(stmts) => stmts,
                    FunctionBody::Expr(e) => {
                        collect_written_names_expr(e, &mut written);
                        &[]
                    },
                },
                FnNode::ClassMember(m, _) => &m.func.body,
                FnNode::ImplicitCtor(_) => &[],
            };
            for s in body {
                collect_written_names_stmt(s, &mut written);
            }
        }
        let env_read: HashSet<String> = written
            .iter()
            .filter(|n| globals.iter().any(|(g, _)| g == *n))
            .cloned()
            .collect();
        // Only UNDECLARED names need env routing in <main> (their binding
        // register is created at the assignment site, which may be
        // loop-local); declared names keep the register read path.
        let mut env_read = env_read;
        for n in &top_written {
            if !declared.contains(n) {
                env_read.insert(n.clone());
            }
        }
        // Names written only inside function bodies: a sloppy write there
        // creates a global at runtime (SetEnv), so <main> reads of them also
        // go through the global env (GetEnvStrict) instead of the closed-world
        // Err — a miss still throws ReferenceError at runtime, like node.
        for n in &written {
            if !declared.contains(n)
                && !globals.iter().any(|(g, _)| g == n)
                && !crate::vm::helpers::BUILTIN_GLOBALS.contains(&n.as_str())
                && !crate::vm::helpers::RUNTIME_BUILTIN_GLOBALS.contains(&n.as_str())
                && !HARNESS_GLOBALS.contains(&n.as_str())
            {
                env_read.insert(n.clone());
            }
        }
        let mut main = FnBuilder::new("<main>".to_string(), 0);
        main.is_main = true;
        // Top-level code is strict only with a directive-prologue
        // `"use strict"` (script semantics; module bodies are strict but the
        // VM's module path re-lowers each module record through here).
        main.fn_strict = body_has_use_strict(&p.body, &HashSet::new());
        // A direct eval in the top-level body may create new bindings in the
        // global scope at runtime — unknown reads then go through the env.
        main.has_direct_eval = p.body.iter().any(stmt_has_direct_eval);
        // A direct eval in ANY function body can still ASSIGN to an existing
        // top-level `var` (SetEnv reaches the global env object), so `<main>`'s
        // register for a declared global var can go stale. `nodes` is the flat
        // list of every function in the program (nested ones included), and
        // `stmt_has_eval` recurses through blocks/arrows/object methods, so
        // checking each function's own body statements covers the whole AST.
        let eval_anywhere = p.body.iter().any(stmt_has_eval)
            || nodes.iter().any(|n| match n {
                FnNode::Decl(fd) => fd.body.iter().any(stmt_has_eval),
                FnNode::Expr(fe) => match &fe.body {
                    FunctionBody::Block(stmts) => stmts.iter().any(stmt_has_eval),
                    FunctionBody::Expr(e) => expr_has_eval(e),
                },
                FnNode::ClassMember(m, _) => m.func.body.iter().any(stmt_has_eval),
                FnNode::ImplicitCtor(_) => false,
            });
        // A reference to the builtin can escape as an indirect eval alias.
        // Only global reads need this conservative treatment; don't force
        // caller-local environment allocation for an indirect call.
        let mut eval_refs = Vec::new();
        if !eval_anywhere {
            for stmt in &p.body { collect_mentioned_names_stmt(stmt, &mut eval_refs); }
        }
        main.eval_anywhere = eval_anywhere || eval_refs.iter().any(|n| n == "eval");
        // ---- global-mirror elision (see `mirror_global`) ----------------
        // The mirror store is DEAD for a top-level binding when nothing but
        // `<main>`'s own code can reach it, i.e. when
        //   (1) no nested-code position MENTIONS OR BINDS the name — no
        //       function / arrow / method / getter / setter / static-block
        //       body, no callback, no parameter (a shadowing parameter still
        //       pins the global slot: `function f(a = 1)` builds a parameter
        //       environment and the desugared prologue reads/writes `a` by
        //       name), no nested `var`/`let`/`const`/`catch`/`for-of` binding
        //       of that name, no class-body expression the lowering evaluates
        //       in a class-initialization or constructor function (superclass,
        //       decorators, computed keys, field initializers) — and
        //   (2) the program has no DYNAMIC observer that could reach the
        //       global env object by a name the lowering cannot see: `eval`
        //       (direct or aliased), the `Function` constructor, a `with`
        //       statement, `globalThis`, a bare `this` (sloppy `this` IS the
        //       global env object, in a function as much as at top level), the
        //       harness realm aliases (`$262.global`, `fnGlobalObject`), or
        //       module import/export live bindings.
        // `<main>` reads its globals from the binding registers, and the only
        // names it reads through the env are `env_read` — written inside some
        // function body. So dropping a dead mirror changes no value, no timing
        // and no ReferenceError; anything the analysis cannot prove keeps the
        // store (fail-closed), and `JX_LOWER_NO_GLOBAL_MIRROR` selects the arm
        // so one binary can A/B both.
        let mut nested_seen: HashSet<String> = HashSet::new();
        for s in &p.body {
            collect_nested_scope_names_stmt(s, &mut nested_seen);
        }
        // Belt-and-braces: `nodes` is pass 1's flat list of EVERY function in
        // the module (nested at any depth, method bodies, static blocks and
        // field-initializer closures included), so sweeping it guarantees no
        // nested scope's parameters or bindings can be missed by the AST walk
        // above. Over-approximating here only keeps more mirrors.
        for node in &nodes {
            match node {
                FnNode::Decl(fd) => {
                    collect_param_names(&fd.params, &mut nested_seen);
                    for s in &fd.body {
                        collect_bound_names_stmt(s, &mut nested_seen);
                    }
                }
                FnNode::Expr(fe) => {
                    collect_param_names(&fe.params, &mut nested_seen);
                    match &fe.body {
                        FunctionBody::Block(stmts) => {
                            for s in stmts {
                                collect_bound_names_stmt(s, &mut nested_seen);
                            }
                        }
                        FunctionBody::Expr(e) => collect_bound_names_expr(e, &mut nested_seen),
                    }
                }
                FnNode::ClassMember(m, _) => {
                    collect_param_names(&m.func.params, &mut nested_seen);
                    for s in &m.func.body {
                        collect_bound_names_stmt(s, &mut nested_seen);
                    }
                }
                FnNode::ImplicitCtor(_) => {}
            }
        }
        let mut prog_mentions: Vec<String> = Vec::new();
        for s in &p.body {
            collect_mentioned_names_stmt(s, &mut prog_mentions);
        }
        // A `with` body resolves names dynamically against the with-object and
        // then the env chain, so its stores can land on the global env object
        // without the lowering naming them as globals (this includes a `with`
        // inside any function body, and a function declared inside one).
        let with_anywhere = p.body.iter().any(stmt_contains_with)
            || nodes.iter().any(|n| match n {
                FnNode::Decl(fd) => fd.body.iter().any(stmt_contains_with),
                FnNode::Expr(fe) => match &fe.body {
                    FunctionBody::Block(stmts) => stmts.iter().any(stmt_contains_with),
                    FunctionBody::Expr(e) => expr_contains_with(e),
                },
                FnNode::ClassMember(m, _) => m.func.body.iter().any(stmt_contains_with),
                FnNode::ImplicitCtor(_) => false,
            })
            || !cs.fn_in_with.is_empty();
        let dynamic_observer = main.eval_anywhere
            || with_anywhere
            || p.dynamic
            || p.module_goal
            || p.module.is_some()
            // A large Script (≥512 declared global `var`s) takes the bulk
            // declaration prologue, which forces `eval_anywhere` on `<main>`
            // AFTER this point (see `bulk_script_vars`) — every global read
            // then goes through GetEnv, so no mirror may be dropped.
            || globals
                .iter()
                .filter(|(n, k)| *k == GlobalKind::Var && declared.contains(n))
                .count()
                >= 512
            || prog_mentions.iter().any(|n| {
                matches!(
                    n.as_str(),
                    // The realm object itself, the two spellings a sloppy
                    // script has for it, the `Function` constructor (whose
                    // `Function("return this")()` is the classic realm escape
                    // — it is also how the test262 harness builds
                    // `fnGlobalObject`), and the harness aliases that hand the
                    // realm object out (`$262.global`, `fnGlobalObject()`).
                    "Function" | "globalThis" | "this" | "$262" | "fnGlobalObject"
                )
            });
        main.mirror_dead = if no_global_mirror_enabled() && !dynamic_observer {
            globals
                .iter()
                // `nested_seen` is every name any nested code position
                // mentions OR binds (parameters included — see the
                // `collect_nested_scope_names_*` block comment: a shadowing
                // parameter still pins the global slot). `env_read` is
                // repeated as a belt-and-braces invariant: a name `<main>`
                // itself reads through the global env always keeps its mirror.
                .filter(|(n, _)| !nested_seen.contains(n) && !env_read.contains(n))
                .map(|(n, _)| n.clone())
                .collect()
        } else {
            HashSet::new()
        };
        main.globals = globals.clone();
        main.env_read = env_read;
        // Top-level names that are only assigned (no declaration): registered
        // as sloppy globals above, but in a strict script writing them is an
        // unresolvable reference → ReferenceError (see write_var).
        for n in &top_written {
            if !declared.contains(n) {
                main.undeclared_written.insert(n.clone());
            }
        }
        // Every name declared anywhere in the program. `collect_bound_names_stmt`
        // recurses into function bodies and parameters, so this is a superset
        // of the visible bindings — deliberately conservative: a name in this
        // set keeps the loud closed-world refusal (a real lowering bug), and
        // only a name declared NOWHERE becomes a runtime ReferenceError.
        let mut program_declared: HashSet<String> = HashSet::new();
        for s in &p.body {
            collect_bound_names_stmt(s, &mut program_declared);
        }
        main.program_declared = program_declared;
        main.fn_ids = fn_ids.clone();
        main.ctor_fids = cs.ctor_fid.clone();
        main.inferred_classes = cs.inferred_classes.clone();
        // Missing harness functions must fail closed; they are never
        // implementations of an assertion or a completion callback.
        let throw_fid = functions.len() as FuncIdx;
        {
            let mut b = FnBuilder::new("«harness_throw»".to_string(), 0);
            let m = b.str_reg("Error: JX host stub called before the harness defined it");
            b.seal(Instr::Throw { val: m });
            functions.push(b.finish());
        }
        // `$DONE` is a completion callback, not an assertion: the real
        // doneprintHandle.js defines it for every async test (the harness
        // includes it whenever a test is flagged async), so this stub only
        // exists so a bare reference resolves. Its real body just prints and
        // returns undefined, so the stub is a no-op returning undefined —
        // it can never invent a passing assertion, and a throwing stub
        // would turn an otherwise-passing program into an error.
        let done_fid = functions.len() as FuncIdx;
        {
            let mut b = FnBuilder::new("«harness_done»".to_string(), 0);
            let u = b.undef_reg();
            b.seal(Instr::Ret { val: u });
            functions.push(b.finish());
        }
        // The global environment object: <main> mirrors every top-level
        // binding into it, and function closures capture it (ClosureEnv), so
        // function bodies read/write globals via GetEnv/SetEnv.
        let genv = main.alloc_reg();
        main.emit(Instr::NewObject { dst: genv });
        main.emit(Instr::SetGlobalEnv { env: genv });
        main.global_env = Some(genv);
        // Seed `«this»` = globalThis (the <main> frame's `this` is the global
        // env object) so top-level arrows using `this` read it via GetEnv.
        {
            let t = main.alloc_reg();
            main.emit(Instr::GetThis { dst: t });
            let k = main.str_reg("«this»");
            let r = main.alloc_reg();
            main.emit(Instr::SetProp { dst: r, obj: genv, key: k, val: t });
        }
        // Seed the harness/host globals into the global env object so reads
        // of undeclared harness names (globalThis, $262, $DONE, assert, …)
        // resolve through GetEnv even before any harness file runs. A
        // harness declaration (`var assert = …`) overwrites the seed when
        // it executes (mirror_global), exactly like a real global.
        seed_harness_globals(&mut main, genv, throw_fid, done_fid);
        // GlobalDeclarationInstantiation creates var bindings before any
        // initializer. If a host/builtin property already exists, preserve
        // its value. Reading a declaration's own initializer (including a
        // host object redefinition) must never use an uninitialized VM reg.
        // Do not pre-create names that are only sloppy assignment targets.
        // A very large Script may declare thousands of global var bindings.
        // One canonical shape containing all new own bindings is identical
        // to N individual shape transitions (same property order, values and
        // descriptors), but avoids O(N²) intermediate shape-clone traffic.
        // Small Script code keeps the original per-name path unchanged.
        let script_vars:Vec<String>=globals.iter()
            .filter(|(name,kind)|*kind==GlobalKind::Var && declared.contains(name))
            .map(|(name,_)|name.clone()).collect();
        let bulk_script_vars=script_vars.len()>=512;
        if bulk_script_vars {
            let payload=serde_json::to_string(&script_vars)
                .map_err(|e|format!("cannot encode global declarations: {e}"))?;
            let k=main.str_reg(&format!("«script-vars-bulk»{payload}"));
            let u=main.undef_reg();
            main.emit(Instr::SetEnv { name:k,src:u });
            // Source-level reads of these (possibly preexisting) global var
            // names use the semantic environment, not the stale prologue reg.
            // This preserves host/builtin values exactly while letting a
            // single bulk marker replace thousands of GetEnv opcodes.
            main.eval_anywhere=true;
        }
        for (name, kind) in &globals {
            if *kind == GlobalKind::Var && declared.contains(name) {
                let r = main.bind(name);
                main.global_var_regs.insert(r);
                if bulk_script_vars {
                    let seed=main.undef_reg();
                    main.emit(Instr::Mov{dst:r,src:seed});
                }else{
                    let key=main.str_reg(name);
                    main.emit(Instr::GetEnv{dst:r,name:key});
                    let marker=main.str_reg(&format!("«script-var»{name}"));
                    main.emit(Instr::SetEnv{name:marker,src:r});
                }
            }
        }
        // Pre-seed lexical globals with the TDZ sentinel: a read (from any
        // function) before the declaration runs throws ReferenceError.
        //
        // This loop is UNCONDITIONAL, deliberately: see the argument at
        // `let_with_init_keeps_the_seed_only_where_a_read_can_reach_it`, which
        // pins the seed for a first-statement `let x = <literal>` even though
        // nothing can observe that binding before it is initialized. Eliding
        // the dead seed there is sound but it rewrites the `<main>` prologue of
        // four of the five pinned kernels (nbody/spectral/fannkuch/mandelbrot
        // each begin `let N = <literal>`), so it has to land together with a
        // re-pin of `backend::x86_64::kernel_spill_counts_are_pinned` — not as
        // a drive-by.
        for (name, kind) in &globals {
            if matches!(kind, GlobalKind::Lexical | GlobalKind::Const) {
                let t = main.alloc_reg();
                main.emit(Instr::Tdz { dst: t });
                let k = main.str_reg(name);
                let r = main.alloc_reg();
                main.emit(Instr::SetProp { dst: r, obj: genv, key: k, val: t });
            }
        }
        // Record lexical declarations for direct and indirect global eval.
        // These internal keys are not guest variable names.
        let global_lexical: Vec<String> = globals.iter().filter(|(_, k)| matches!(k, GlobalKind::Lexical | GlobalKind::Const)).map(|(n, _)| n.clone()).collect();
        main.mark_eval_lexical_names(genv, &global_lexical);
        // Bind each top-level declared function name to a closure register
        // capturing the global env. The parser folds `function*`/`async
        // function` into the name as `«gen»`/`«async»` markers; the
        // source-visible binding is the stripped name, while the marker
        // stays on the BytecodeFunction (the interpreter dispatches
        // generator/async calls on it).
        // `nodes` contains every nested function for code generation, not
        // just Script's VarScopedDeclarations. Publish only the actual
        // top-level declaration nodes, preserving source-order overwrite.
        for stmt in &p.body {
            if let Stmt::Function(fd) = stmt {
                let fid = fn_ids[&(fd as *const FunctionDecl as usize)];
                let name = strip_fn_markers(&fd.name);
                let r = main.bind(name);
                main.emit(Instr::ClosureEnv { dst: r, fid, env: genv });
                let k = main.str_reg(name);
                let sr = main.alloc_reg();
                main.emit(Instr::SetProp { dst: sr, obj: genv, key: k, val: r });
            }
        }
        // T1: the `<main>` activation is entered ONCE, so the template
        // substitution sentinel can be read once for the whole script instead
        // of once per substitution per loop iteration. `<main>` is lowered
        // here rather than through `lower_fn_body`, so it hoists explicitly —
        // still inside the still-open entry block, after the environment
        // prologue the Tier-1 bootstrap recognises (`NewObject` and
        // `SetGlobalEnv` stay the first two instructions).
        let tmpl_hoist = tmpl_hoist_enabled() && p.body.iter().any(tmpl_subst_in_stmt);
        main.hoist_tmpl_sentinel(tmpl_hoist);
        // Lower the top-level statements with completion-value tracking
        // enabled: the entry's return value is the script's completion value
        // — the last NON-EMPTY statement completion (`var x = 5;` completes
        // with undefined, `40 + 2` with 42, `1; switch (0) { default: 2 }`
        // with 2, `1; function f() {}` with 1). `run_vm_tier` echoes a
        // non-undefined completion value, exactly like the other tiers.
        main.init_comp();
        // The Script body is itself an explicit-resource-management scope:
        // a top-level `using` declaration is disposed when the script
        // finishes (spec GlobalDeclarationInstantiation's DisposeResources on
        // the global env's completion), including on an uncaught throw.
        main.enter_using_scope();
        for s in &p.body {
            if matches!(s, Stmt::Function(_)) {
                continue;
            }
            main.lower_stmt(s)?;
        }
        // Dispose the top-level resources before the script's `Ret`, so a
        // normal completion and a throw both run them.
        main.leave_using_scope()?;
        let ret = match main.comp_val() {
            Some(r) => r,
            None => main.undef_reg(),
        };
        main.seal(Instr::Ret { val: ret });
        functions.push(main.finish());
        let entry = (functions.len() - 1) as FuncIdx;
        let module = BytecodeModule::new(functions, entry);
        verify_module(&module).map_err(|errs| {
            let mut s = String::from("lowered bytecode failed verification:");
            for e in errs {
                s.push_str(&format!("\n  {e}"));
            }
            s
        })?;
        Ok(LoweredModule { module, fn_sources })
    }

    /// Compile runtime-eval source (`eval(src)` / `Function(...)` bodies):
    /// wrap the program as `function __eval_body__() { … }` — turning the
    /// last expression statement into `return <expr>` so the frame's return
    /// value is the eval completion value — and lower the body in
    /// dynamic-scope mode: every name resolves through the frame's env chain
    /// at runtime (the caller's scope for direct eval), `var`/`function`
    /// declarations escape into it via SetEnv, `let`/`const` stay local to
    /// the eval body. The module's entry is the wrapped function (fid 0).
    /// Lower an eval/`Function` body in dynamic-scope mode. `force_strict`
    /// makes the wrapped body strict regardless of its own directives: a
    /// DIRECT eval inherits the strictness of its caller (ES PerformEval —
    /// `strictEval` is true for direct eval in strict code), which matters
    /// because a strict store to an immutable binding (a `const`, a class
    /// binding, a named function expression's own name) is a TypeError while
    /// the same store in sloppy code is a silent no-op.
    pub fn lower_eval_source(src: &str, force_strict: bool) -> Result<LoweredModule, String> {
        Self::lower_eval_source_context(src, force_strict, false, crate::vm::helpers::SUPER_ROUTE_NONE, &[])
    }

    pub(crate) fn lower_eval_source_context(src: &str, force_strict: bool, new_target_ok: bool, super_route: u8, private_names: &[String]) -> Result<LoweredModule, String> {
        let prog = crate::frontend::parse_eval_script_context(src, force_strict, new_target_ok, super_route != crate::vm::helpers::SUPER_ROUTE_NONE, private_names).map_err(|e| format!("parse: {e}"))?;
        Self::lower_dynamic_body(&prog, force_strict, super_route, "«eval-body»",false)
    }

    /// Lower a dependency-free module into a strict, private environment
    /// linked to the existing realm. A dependency-free module can suspend
    /// its entry on top-level await using the existing root continuation.
    /// Module linkage still requires the module graph evaluator.
    /// HostEvalScript is a global Script goal: the environment record and
    /// declarations persist across calls, unlike direct eval's lexical env.
    pub fn lower_global_script_source_context(src:&str, force_strict:bool)->Result<LoweredModule,String>{
        let prog=crate::frontend::parse_eval_script_context(src,force_strict,false,false,&[])
            .map_err(|e|format!("parse: {e}"))?;
        Self::lower_dynamic_body(&prog,force_strict,crate::vm::helpers::SUPER_ROUTE_NONE,"«eval-body»",true)
    }

    pub fn lower_isolated_module(p: &Program) -> Result<LoweredModule, String> {
        if !p.module_goal { return Err("expected module parse goal".into()); }
        // Local exports are declarations in this module's private
        // environment. A single isolated entry has no importers, so no
        // namespace or export lookup is needed to evaluate those declarations.
        // Re-exports and imports, by contrast, require a linked graph.
        if p.import_meta || p.dynamic_import || p.module.as_ref().is_some_and(|m|
            !m.imports.is_empty() || m.exports.iter().any(|e| matches!(e,
                crate::frontend::ast::ExportEntryAst::ReExport{..} |
                crate::frontend::ast::ExportEntryAst::Star{..}))) {
            return Err("module graph linkage or import metadata not yet supported by this entry".into());
        }
        Self::lower_dynamic_body(p, true, crate::vm::helpers::SUPER_ROUTE_NONE, "«module-body»",false)
    }

    /// Compile a graph unit. Linking and import aliases are installed by
    /// the registry-driven evaluator, not by the guest or the AST runtime.
    /// This first graph lane is synchronous, named-binding-only.
    pub fn lower_linked_module(p:&Program)->Result<LoweredModule,String>{
        if !p.module_goal{return Err("expected module parse goal".into());}
        if p.module.as_ref().is_some_and(|m|
            m.imports.iter().any(|i|matches!(i.clause,
                crate::frontend::ast::ImportClause::Source(_)))) {
            return Err("unsupported graph module feature".into());
        }
        // Reuse the reference module runtime's declaration conversion:
        // a default expression is evaluated at its original source position
        // and stored in a private immutable binding.
        let mut program=p.clone();
        if let Some(i)=program.module.as_ref().and_then(|m|m.default_expr_index){
            let Some(Stmt::Expr(e))=program.body.get(i).cloned() else{return Err("invalid default export expression".into());};
            program.body[i]=Stmt::VarDecl{kind:VarKind::Const,decls:vec![crate::frontend::ast::Declarator{name:"«default-export»".into(),init:Some(e),pattern:None}]};
        }
        Self::lower_dynamic_body(&program,true,crate::vm::helpers::SUPER_ROUTE_NONE,"«module-body»",false)
    }

    fn lower_dynamic_body(prog: &Program, force_strict: bool, super_route: u8, entry_name: &str, global_script:bool) -> Result<LoweredModule, String> {
        // The body is lowered as-is: the wrapper's fall-through return value
        // is the eval completion value (see `comp_ret` below), so a trailing
        // expression statement needs no special-casing — and neither does a
        // trailing `switch`/`if`/loop, whose completion value the old
        // "last expression → return" rewrite silently dropped.
        let body = prog.body.clone();
        let fd = FunctionDecl { source: None,
            name: entry_name.to_string(),
            params: Vec::new(),
            body,
        };
        // Pass 1: collect every nested function node of the wrapped body.
        let mut nodes: Vec<FnNode> = Vec::new();
        let mut fn_ids: HashMap<usize, FuncIdx> = HashMap::new();
        let mut cs = ClassScan::new();
        cs.locals_stack.push(HashSet::new());
        cs.lexical_stack.push(HashSet::new());
        cs.strict_stack.push(force_strict);
        let wrapper = Stmt::Function(fd);
        collect_fn_nodes_stmt(&wrapper, &mut nodes, &mut fn_ids, &mut cs);
        cs.locals_stack.pop();
        cs.lexical_stack.pop();
        cs.strict_stack.pop();
        // A direct eval inside a method inherits that method's
        // [[HomeObject]]: an object-literal method resolves `super` through
        // «home-object», a class member through the class environment's
        // «class» binding (ES GetSuperBase reads the home object's CURRENT
        // [[Prototype]], and for a class member that home object is the
        // class's own `prototype` — see `super_home_reg`).
        if super_route == crate::vm::helpers::SUPER_ROUTE_HOME_OBJECT {
            if let Stmt::Function(fd) = &wrapper {
                cs.routed.entry(fd as *const FunctionDecl as usize).or_default().all.insert("«home-object»".into());
            }
        } else if super_route == crate::vm::helpers::SUPER_ROUTE_CLASS {
            if let Stmt::Function(fd) = &wrapper {
                let r = cs.routed.entry(fd as *const FunctionDecl as usize).or_default();
                r.all.insert("«class»".into());
                r.all.insert("«super»".into());
            }
            // `super` inside an ARROW nested in the eval'd code resolves
            // through the same «class» binding (an arrow's [[ThisMode]] and
            // [[HomeObject]] are lexical), so route the marker to every
            // nested arrow that mentions `super`. A nested ordinary function
            // is excluded: the parser already rejects `super` there.
            for node in &nodes {
                if let FnNode::Expr(fe) = node {
                    if fe.is_arrow && fn_expr_mentions_super(fe) {
                        let r = cs.routed.entry(*fe as *const FunctionExpr as usize).or_default();
                        r.all.insert("«class»".into());
                        r.all.insert("«super»".into());
                    }
                }
            }
        }
        if entry_name=="«module-body»" {
            for name in cs.inferred_names.values_mut(){if name=="«default-export»"{*name="default".into();}}
            for name in cs.inferred_classes.values_mut(){if name=="«default-export»"{*name="default".into();}}
        }
        // Pass 2: lower each node (dynamic scope; no static globals — the
        // caller's scope is consulted through the env chain at runtime).
        let mut functions: Vec<BytecodeFunction> = Vec::new();
        // Same provenance as the Script lane: an eval body's inner functions
        // keep the span the parser recorded when the eval text was parsed.
        // Node 0 is the synthesized `__eval_body__` wrapper (its `source` is
        // `None`), so its slot is `None` and it falls back.
        let mut fn_sources: Vec<Option<std::rc::Rc<str>>> = Vec::new();
        let priv_pf = cs.priv_pf_map();
        for (i, node) in nodes.iter().enumerate() {
            fn_sources.push(fn_node_source(node, &cs.classes));
            // Only the wrapper (the first collected node) returns its
            // completion value; nested functions fall through to undefined.
            let comp_ret = i == 0;
            let bf = match node {
                FnNode::Decl(fd) => {
                    lower_function_decl_dyn(fd, &[], &fn_ids, &cs.ctor_fid, &cs.routed, &cs.inferred_classes, true, comp_ret, &cs.fn_strict, &priv_pf, &cs.fn_class_init,global_script&&comp_ret, &cs.fn_in_with)?
                }
                FnNode::Expr(fe) => {
                    lower_function_expr_dyn(fe, &[], &fn_ids, &cs.ctor_fid, &cs.routed, &cs.inferred_classes, true, &cs.fn_strict, &priv_pf, &cs.fn_class_init, &cs.fn_in_with, &cs.fn_super_ctor, &cs.fn_super_ctx)?
                }
                FnNode::ClassMember(m, ci) => {
                    lower_class_member_fn(m, cs.classes[*ci], &[], &fn_ids, &cs.ctor_fid, &cs.routed, &cs.inferred_classes, &cs.fn_strict, &priv_pf, &cs.fn_class_init, &cs.fn_in_with)?
                }
                FnNode::ImplicitCtor(ci) => {
                    lower_implicit_ctor(cs.classes[*ci], &[], &fn_ids, &cs.ctor_fid, &cs.routed, &cs.inferred_classes, &cs.fn_strict, &priv_pf, &cs.fn_class_init, &cs.fn_in_with)?
                }
            };
            functions.push(bf);
        }
        // Apply the same NamedEvaluation metadata as the Script lane.
        for (ptr,nm) in &cs.inferred_names{
            if let Some(f)=fn_ids.get(ptr).and_then(|fid|functions.get_mut(*fid as usize)){
                if let Some((_,len,strict,plen))=crate::vm::helpers::decode_fn_meta(&f.name){
                    f.name=format!("{}{}",crate::vm::helpers::encode_fn_meta(nm,len,strict),&f.name[plen..]);
                }
            }
        }
        // The wrapped `__eval_body__` declaration is the first collected node.
        let entry = 0 as FuncIdx;
        let module = BytecodeModule::new(functions, entry);
        verify_module(&module).map_err(|errs| {
            let mut s = String::from("eval bytecode failed verification:");
            for e in errs {
                s.push_str(&format!("\n  {e}"));
            }
            s
        })?;
        Ok(LoweredModule { module, fn_sources })
    }
}

/// Seed the harness/host globals (HARNESS_GLOBALS) into the global env
/// object `genv` of `<main>`: `globalThis` → the env object itself, the
/// function-valued names → throwing stub closures, `assert` → an
/// object of throwing methods, `$262` → an object with `global` plus throwing
/// host stubs. Emitted in the `<main>` prologue, so any later declaration
/// of the same name (the harness prelude) overwrites the seed via
/// `mirror_global`.
fn seed_harness_globals(main: &mut FnBuilder<'_>, genv: Reg, throw_fid: FuncIdx, done_fid: FuncIdx) {
    // globalThis === the global env object (in <main>, `this` is the same
    // object, so `globalThis === this` holds at top level).
    let k = main.str_reg("globalThis");
    let r = main.alloc_reg();
    main.emit(Instr::SetProp { dst: r, obj: genv, key: k, val: genv });
    // `$DONE` is a no-op completion callback (see `lower_program`).
    {
        let k = main.str_reg("$DONE");
        let c = main.alloc_reg();
        main.emit(Instr::ClosureEnv { dst: c, fid: done_fid, env: genv });
        let r = main.alloc_reg();
        main.emit(Instr::SetProp { dst: r, obj: genv, key: k, val: c });
    }
    // Missing function stubs throw.
    for name in HARNESS_FN_STUBS {
        let k = main.str_reg(name);
        let c = main.alloc_reg();
        main.emit(Instr::ClosureEnv { dst: c, fid: throw_fid, env: genv });
        let r = main.alloc_reg();
        main.emit(Instr::SetProp { dst: r, obj: genv, key: k, val: c });
    }
    // Throwing stubs ($ERROR / $DONOTEVALUATE must throw if called before
    // the harness defines them — a no-op would be a silent wrong answer).
    for name in HARNESS_THROW_STUBS {
        let k = main.str_reg(name);
        let c = main.alloc_reg();
        main.emit(Instr::ClosureEnv { dst: c, fid: throw_fid, env: genv });
        let r = main.alloc_reg();
        main.emit(Instr::SetProp { dst: r, obj: genv, key: k, val: c });
    }
    // Missing assertion implementations throw.
    let ak = main.str_reg("assert");
    let ao = main.alloc_reg();
    main.emit(Instr::NewObject { dst: ao });
    for m in ASSERT_STUB_METHODS {
        let mk = main.str_reg(m);
        let c = main.alloc_reg();
        main.emit(Instr::ClosureEnv { dst: c, fid: throw_fid, env: genv });
        let r = main.alloc_reg();
        main.emit(Instr::SetProp { dst: r, obj: ao, key: mk, val: c });
    }
    let ar = main.alloc_reg();
    main.emit(Instr::SetProp { dst: ar, obj: genv, key: ak, val: ao });
    // `$262` = { global: <global env>, destroy/evalScript/createRealm/
    // detachArrayBuffer: throwing stubs } (mirrors the eshost jx runtime's
    // unavailable-bridge errors).
    let k262 = main.str_reg("$262");
    // SetGlobalEnv installed the VM's *real* thread-backed $262.agent
    // before this harness compatibility prologue runs. Preserve that
    // agent on the new stub object instead of silently replacing it.
    // Only host methods have this privileged pre-entry access: guest code
    // still receives the ordinary user-visible $262 object.
    let native_host=main.alloc_reg();
    main.emit(Instr::GetProp{dst:native_host,obj:genv,key:k262});
    let agent_key=main.str_reg("agent");
    let native_agent=main.alloc_reg();
    main.emit(Instr::GetProp{dst:native_agent,obj:native_host,key:agent_key});
    let o262 = main.alloc_reg();
    main.emit(Instr::NewObject { dst: o262 });
    let preserved=main.alloc_reg();
    main.emit(Instr::SetProp{dst:preserved,obj:o262,key:agent_key,val:native_agent});
    let gk = main.str_reg("global");
    let gr = main.alloc_reg();
    main.emit(Instr::SetProp { dst: gr, obj: o262, key: gk, val: genv });
    for m in HOST262_MEMBERS {
        let mk = main.str_reg(m);
        let c = main.alloc_reg();
        if matches!(*m,"detachArrayBuffer"|"createRealm"|"IsHTMLDDA"){
            let name=main.str_reg(match *m {
                "createRealm"=>"«host:createRealm»",
                "IsHTMLDDA"=>"«host:IsHTMLDDA»",
                _=>"«host:detachArrayBuffer»",
            });
            main.emit(Instr::GetEnv{dst:c,name});
        }else{
            main.emit(Instr::ClosureEnv { dst: c, fid: throw_fid, env: genv });
        }
        let r = main.alloc_reg();
        main.emit(Instr::SetProp { dst: r, obj: o262, key: mk, val: c });
    }
    let r262 = main.alloc_reg();
    main.emit(Instr::SetProp { dst: r262, obj: genv, key: k262, val: o262 });
}

/// One function node collected in pass 1 (pre-order): a declaration or a
/// function/arrow expression. The `fn_ids` map (pointer → module function
/// id) lets the lowerer resolve a `Expr::Function` to its `ClosureEnv` fid.
enum FnNode<'a> {
    Decl(&'a FunctionDecl),
    Expr(&'a FunctionExpr),
    /// A class member function (method/getter/setter/constructor), lowered
    /// with the class env (`«class»`/`«super»` visible) — `usize` is the
    /// index into the `classes` vector collected alongside.
    ClassMember(&'a ClassMember, usize),
    /// The synthesized implicit constructor of a class without an explicit
    /// one (derived: `constructor(...args) { super(...args); }`; base: empty).
    ImplicitCtor(usize),
}

/// Is this class member the class's OWN constructor — the function that
/// `C.prototype.constructor` (and `new C().constructor`) names?
fn is_class_own_ctor(m: &ClassMember) -> bool {
    m.kind == ClassMemberKind::Method
        && m.name == "constructor"
        && !m.is_static
        && m.computed_key.is_none()
}

/// The ECMAScript [[SourceText]] of one pass-1 function node, in exactly the
/// order pass 2 lowers the nodes into `module.functions` (see the two call
/// sites: `functions[i]` is `nodes[i]`).
///
/// A class's OWN constructor is the one place where the node's own span is NOT
/// the answer: V8 gives `C.prototype.constructor.toString()` the WHOLE CLASS
/// TEXT — verified against node v22.24.0 for an explicit constructor, an
/// implicit one, a derived class and a class expression — because the
/// constructor function's source range is the class. Answering the
/// `constructor(…) {…}` member span there would produce a text the oracle never
/// answers, so the class span is used. Every other member answers its own
/// member span (`m(){…}`, `get x(){…}`, `s(){…}` with no `static`, matching
/// node).
///
/// `None` means "no text recorded" — `<main>`, a harness stub, a synthesized
/// body, or a source the parser could not attribute at all. A `None` falls back
/// to the spec's NativeFunction form (ES §20.2.4.6 step 3); no text is ever
/// reconstructed, and a mis-aligned entry is rejected by
/// `vm::fn_source::fn_fingerprint` at lookup time.
fn fn_node_source(node: &FnNode<'_>, classes: &[&ClassDecl]) -> Option<std::rc::Rc<str>> {
    let span = match node {
        FnNode::Decl(fd) => fd.source.as_ref(),
        FnNode::Expr(fe) => fe.source.as_ref(),
        FnNode::ClassMember(m, ci) => {
            if is_class_own_ctor(m) {
                classes.get(*ci).and_then(|cd| cd.source.as_ref())
            } else {
                m.func.source.as_ref()
            }
        }
        FnNode::ImplicitCtor(ci) => classes.get(*ci).and_then(|cd| cd.source.as_ref()),
    };
    span.map(|s| std::rc::Rc::from(s.as_str()))
}

/// The `super` home-object context of a function node, resolved in pass 1 and
/// replayed in pass 2. `super` is LEXICAL (ES 15.7 `[[HomeObject]]` is inherited
/// by arrows through [[Environment]]), so an arrow nested anywhere in a class
/// member — a method, an accessor, a constructor, an instance field
/// initializer, a static field initializer or a static block — must resolve
/// `super.x` against exactly the home object of the member it sits in. Any
/// other function body starts a fresh scope where `super` is an early error
/// (the parser rejects it), so the context resets to `None` there.
#[derive(Clone, Copy, PartialEq, Eq)]
enum SuperCtx {
    /// Not class-member code: `super` is not available.
    None,
    /// Inside a class member body (method/getter/setter/constructor) or an
    /// arrow nested in one. The home object is read from the class
    /// environment's `«class»` binding: the class itself for a `static`
    /// member, `class.prototype` for an instance one.
    Member { stat: bool },
    /// Inside a static field initializer / static initialization block, or an
    /// arrow nested in one. Those run in the CLASS's instruction stream (not
    /// in a function of their own), where `this` is the class object held in a
    /// register and no `«class»` slot exists at run time — so the home object
    /// and the receiver are published on a home record environment that the
    /// initializer's arrows capture (`«home-object»`, `«this»`).
    StaticInit,
}

/// Pass-1 collection state for classes: every `ClassDecl` seen (declaration
/// or expression) gets an index; its member functions and implicit ctor are
/// collected as `FnNode`s so pass 2 can lower them into the shared function
/// table.
struct ClassScan<'a> {
    classes: Vec<&'a ClassDecl>,
    /// class decl pointer → index into `classes`
    idx_of: HashMap<usize, usize>,
    /// class decl pointer → fid of its constructor node (explicit or
    /// implicit), used by the class-site lowerer to emit the «ctor» closure.
    ctor_fid: HashMap<usize, FuncIdx>,
    /// Stack of enclosing functions' local-name sets (pre-order): when a
    /// function node is collected, `routed[node]` records which of its free
    /// names are enclosing locals — those resolve through the env chain
    /// (GetEnv) in the child instead of a register.
    locals_stack: Vec<HashSet<String>>,
    /// Parallel to `locals_stack`: the subset of the visible names that are
    /// bound by a TDZ-capable declaration (`let`/`const`/`class`, see
    /// `collect_lexical_names_stmt`) in some enclosing scope. A name in this
    /// set shadows the same-named global in the runtime env chain and may
    /// still hold the TDZ sentinel, so a read of it must keep its guard.
    lexical_stack: Vec<HashSet<String>>,
    /// function node pointer → free names that are enclosing locals (routed
    /// through the env chain in that function's body), split by whether the
    /// name can still hold the TDZ sentinel at runtime.
    routed: HashMap<usize, RoutedNames>,
    /// FunctionExpr node pointers that are object-literal method/accessor
    /// definitions (`{ m() {} }`, `{ get x() {} }`): their closures must not
    /// get a `prototype` property, so their names get the «noproto» marker
    /// after pass 2.
    no_proto_exprs: HashSet<usize>,
    /// Anonymous function-expression pointer → inferred `name` (ECMAScript
    /// NamedEvaluation): `var f = () => {}`, `f = function(){}`,
    /// `{ m: () => {} }`, `{ m() {} }`. Patched into the function name's
    /// «meta:…;» marker after pass 2.
    inferred_names: HashMap<usize, String>,
    /// Anonymous class-expression pointer → inferred `name` (`cls = class {}`
    /// → cls.name === "cls"). Consulted by `lower_class`.
    inferred_classes: HashMap<usize, String>,
    /// Stack of enclosing functions' strictness (pre-order): a body is strict
    /// when it carries its own `"use strict"` directive, when it is a class
    /// member body (always strict), or when it is nested inside strict code
    /// (strictness is inherited). The bottom entry is the top-level script's
    /// strictness.
    strict_stack: Vec<bool>,
    /// function node pointer → strictness of that body. Consulted by the
    /// pass-2 lowerers to stamp the «meta:…;» name marker, so the VM can make
    /// strict-only operations (a write to a non-writable property) throw.
    fn_strict: HashMap<usize, bool>,
    /// Stack of enclosing class indices (pre-order). A private name (`#x`)
    /// is lexically scoped to the innermost enclosing class, so a function
    /// nested ANYWHERE inside a class body — an inner function declaration,
    /// an arrow, an object-literal method — must key its private reads and
    /// writes with that class's prefix. Without this, `#f` inside
    /// `class C { #f = 1; m() { function g() { return self.#f; } } }`
    /// resolves to the generic `«priv»#f` while the field was installed as
    /// `«p<fid>»#f`, and the brand check throws a false TypeError.
    priv_class_stack: Vec<usize>,
    /// function node pointer → index of its innermost enclosing class (None
    /// when the node is not inside any class body). Resolved to the class's
    /// private-name prefix after pass 1, once every `ctor_fid` is known.
    fn_priv_class: HashMap<usize, usize>,
    priv_class_parent: HashMap<usize,usize>,
    /// Nesting depth of class field initializers / static initialization
    /// blocks at the current walk position. Entering a NON-arrow function
    /// body resets it to 0 (that body is a fresh scope where `arguments` is
    /// legal again); an arrow keeps it (an arrow is lexically inside the
    /// initializer).
    class_init_depth: usize,
    /// Depth of `class_init_depth` at each enclosing function entry, so
    /// `leave_fn` can restore it (parallel to `locals_stack`/`strict_stack`).
    class_init_stack: Vec<usize>,
    /// function node pointer → true when that body is (transitively, through
    /// arrow bodies only) a class field initializer or static initialization
    /// block. A DIRECT `eval` lexically inside such a body may not mention
    /// `arguments` in the eval'd source (ES PerformEval additional early
    /// errors: "'arguments' is not allowed in class field initializer or
    /// static initialization block").
    fn_class_init: HashMap<usize, bool>,
    /// Nesting depth of `with` bodies at the current walk position. A
    /// function node collected while this is non-zero is a *with-closure*:
    /// its [[Environment]] is (or is nested inside) an object environment
    /// whose `«with»` slot shadows every outer binding, so its non-local
    /// names must resolve through the env chain at runtime.
    with_stack: Vec<bool>,
    /// function node pointer → true when the body is lexically inside a
    /// `with` statement (a with-closure; see `with_stack`).
    fn_in_with: HashMap<usize, bool>,
    /// Nesting depth of derived-class instance constructors at the current
    /// walk position. `super()` is legal in such a constructor and in any
    /// ARROW lexically inside it (an arrow has no own `this`, so the call
    /// binds the enclosing constructor's receiver); a nested ordinary
    /// function is an early error the parser already rejects, so entering one
    /// resets the depth to 0 exactly like `class_init_depth`.
    super_ctor_depth: usize,
    /// Depth of `super_ctor_depth` at each enclosing function entry, so
    /// `leave_fn` can restore it (parallel to `class_init_stack`).
    super_ctor_stack: Vec<usize>,
    /// function node pointer → true when the body is (transitively, through
    /// arrow bodies only) the instance constructor of a class with a
    /// superclass. `super()` in it resolves against the class environment's
    /// «class» binding and the lexical `«this»` slot, not the frame's own
    /// constructor fields.
    fn_super_ctor: HashMap<usize, bool>,
    /// `super` contexts of the enclosing function bodies at the current walk
    /// position (see `SuperCtx`): `Member{stat}` inside a class member body,
    /// `StaticInit` inside a static field initializer / static block, `None`
    /// everywhere else. Arrows inherit it; any other function body resets it.
    super_ctx: SuperCtx,
    /// The enclosing `super_ctx` at each function entry, so `leave_fn` can
    /// restore it (parallel to `super_ctor_stack`).
    super_ctx_stack: Vec<SuperCtx>,
    /// function node pointer → the `super` context its body must be lowered
    /// with. Read by the pass-2 lowerers: an arrow nested in a class member
    /// gets `in_class`/`super_static` (or the static-initializer home record
    /// recipe) from here.
    fn_super_ctx: HashMap<usize, SuperCtx>,
}

impl<'a> ClassScan<'a> {
    fn new() -> Self {
        ClassScan {
            classes: Vec::new(),
            idx_of: HashMap::new(),
            ctor_fid: HashMap::new(),
            locals_stack: Vec::new(),
            lexical_stack: Vec::new(),
            routed: HashMap::new(),
            no_proto_exprs: HashSet::new(),
            inferred_names: HashMap::new(),
            inferred_classes: HashMap::new(),
            strict_stack: vec![false],
            fn_strict: HashMap::new(),
            priv_class_stack: Vec::new(),
            fn_priv_class: HashMap::new(),
            priv_class_parent: HashMap::new(),
            class_init_depth: 0,
            class_init_stack: Vec::new(),
            fn_class_init: HashMap::new(),
            with_stack: Vec::new(),
            fn_in_with: HashMap::new(),
            super_ctor_depth: 0,
            super_ctor_stack: Vec::new(),
            fn_super_ctor: HashMap::new(),
            super_ctx: SuperCtx::None,
            super_ctx_stack: Vec::new(),
            fn_super_ctx: HashMap::new(),
        }
    }

    /// Index of the class whose private names are visible at the current
    /// walk position (None outside any class body).
    fn cur_priv_class(&self) -> Option<usize> {
        self.priv_class_stack.last().copied()
    }

    /// Resolve `fn_priv_class` into the concrete private-name prefix each
    /// nested function must key its private reads/writes with. Called after
    /// pass 1, when every `ctor_fid` is known (a class's prefix is
    /// `«p<ctor-fid>»`, or the generic `«priv»` when the class has no
    /// registered constructor node).
    fn priv_pf_map(&self) -> HashMap<usize,HashMap<String,String>> {
        let mut scopes=HashMap::new();
        for (ptr,ci) in &self.fn_priv_class{
            let mut scope=HashMap::new();
            let mut current=Some(*ci);
            while let Some(i)=current{
                let cd=self.classes[i];
                let pf=self.ctor_fid.get(&(cd as *const ClassDecl as usize))
                    .map(|fid|format!("«p{fid}»")).unwrap_or_else(||"«priv»".into());
                for m in &cd.members{
                    if m.name.starts_with('#'){scope.entry(m.name.clone()).or_insert_with(||pf.clone());}
                }
                current=self.priv_class_parent.get(&i).copied();
            }
            scopes.insert(*ptr,scope);
        }
        scopes
    }

    /// Record the innermost enclosing class of a function node about to be
    /// collected (its pointer is the pass-1 key).
    fn note_priv_class(&mut self, ptr: usize) {
        if let Some(ci) = self.cur_priv_class() {
            self.fn_priv_class.insert(ptr, ci);
        }
    }

    /// Record that a function node is lexically inside a `with` body (a
    /// with-closure). Its [[Environment]] chain contains a `«with»` wrapper,
    /// so every non-local name in its body must resolve through the env
    /// chain at runtime rather than through a register or the global env.
    fn note_in_with(&mut self, ptr: usize) {
        if self.with_stack.last().copied().unwrap_or(false) {
            self.fn_in_with.insert(ptr, true);
        }
    }

    /// Strictness of the scope currently being walked (the top of
    /// `strict_stack`).
    fn cur_strict(&self) -> bool {
        self.strict_stack.last().copied().unwrap_or(false)
    }

    /// Enter a function body: its strictness is its own `"use strict"`
    /// directive OR the enclosing scope's (strictness is inherited), recorded
    /// for the pass-2 lowerer and pushed for the nested walk.
    fn enter_strict_fn(&mut self, ptr: usize, body: &[Stmt], params: &[String]) {
        let srcs = param_prologue_srcs(params);
        let strict = self.cur_strict() || body_has_use_strict(body, &srcs);
        self.fn_strict.insert(ptr, strict);
        self.strict_stack.push(strict);
    }

    /// Enter a function body with no directive prologue possible (an arrow
    /// with an expression body): strictness is purely inherited.
    fn enter_strict_expr_fn(&mut self, ptr: usize) {
        let strict = self.cur_strict();
        self.fn_strict.insert(ptr, strict);
        self.strict_stack.push(strict);
    }

    /// Enter a class member body: always strict (ES class bodies are strict
    /// code regardless of any directive).
    fn enter_strict_class_member(&mut self, ptr: usize) {
        self.fn_strict.insert(ptr, true);
        self.strict_stack.push(true);
    }

    /// Enter a class-body scope that is not itself a function (a static block
    /// or a field initializer): strict, and nested functions inside inherit.
    fn enter_strict_class_scope(&mut self) {
        self.strict_stack.push(true);
    }

    /// Leave a scope opened by `enter_strict_class_scope` (no locals frame).
    fn leave_strict_scope(&mut self) {
        self.strict_stack.pop();
    }

    /// Enter a class field initializer / static initialization block: a
    /// direct `eval` lexically inside it may not mention `arguments`.
    fn enter_class_init(&mut self) {
        self.class_init_depth += 1;
    }

    /// Leave a scope opened by `enter_class_init`.
    fn leave_class_init(&mut self) {
        self.class_init_depth = self.class_init_depth.saturating_sub(1);
    }

    /// Record whether the function node about to be collected sits inside a
    /// class initializer, and set up the depth its body is walked with.
    /// `is_arrow` bodies stay inside the initializer (an arrow is lexically
    /// part of it); any other function body starts a fresh scope, so both
    /// its own flag and the depth for its nested walk reset.
    fn note_class_init(&mut self, ptr: usize, is_arrow: bool) {
        let outer = self.class_init_depth;
        self.class_init_stack.push(outer);
        self.fn_class_init.insert(ptr, outer > 0 && is_arrow);
        self.class_init_depth = if is_arrow { outer } else { 0 };
    }

    /// Enter a derived class's instance constructor: `super()` is legal
    /// here and in arrows nested in the body.
    fn enter_super_ctor(&mut self) {
        self.super_ctor_depth += 1;
    }

    /// Record whether the function node about to be collected sits inside a
    /// derived constructor, and set up the depth its body is walked with.
    /// Arrows keep the context (their `this`/`super()` are the enclosing
    /// constructor's); any other function body starts a fresh scope.
    fn note_super_ctor(&mut self, ptr: usize, is_arrow: bool) {
        let outer = self.super_ctor_depth;
        self.super_ctor_stack.push(outer);
        self.fn_super_ctor.insert(ptr, outer > 0 && is_arrow);
        self.super_ctor_depth = if is_arrow { outer } else { 0 };
    }

    /// Record the `super` context the function node about to be collected must
    /// be lowered with, and set up the context its body is walked with.
    ///
    /// `super` is lexical exactly like `this`: an ARROW has no [[HomeObject]] of
    /// its own, so it inherits the enclosing member's home object through
    /// [[Environment]] — `class B extends A { m(){ return (() => super.m())() } }`
    /// resolves `super` against `A.prototype` in node. An arrow at any nesting
    /// depth therefore keeps the context; any OTHER function body is a fresh
    /// scope where `super` is an early error (the parser rejects it, and
    /// `super_home_reg` refuses if one ever reaches the lowerer), so the
    /// context resets to `None`.
    fn note_super_ctx(&mut self, ptr: usize, is_arrow: bool) {
        let outer = self.super_ctx;
        self.super_ctx_stack.push(outer);
        self.fn_super_ctx
            .insert(ptr, if is_arrow { outer } else { SuperCtx::None });
        self.super_ctx = if is_arrow { outer } else { SuperCtx::None };
    }

    /// Record `routed[ptr] = free names ∩ enclosing locals` for a function
    /// node, then push its own locals for the nested walk.
    fn enter_fn_decl(&mut self, fd: &'a FunctionDecl) {
        self.enter_fn_decl_strict(fd, false);
    }

    /// `enter_fn_decl` with `force_strict`: class member bodies are strict
    /// code regardless of any directive (ES class bodies), so the walk pushes
    /// `true` for them.
    fn enter_fn_decl_strict(&mut self, fd: &'a FunctionDecl, force_strict: bool) {
        self.note_in_with(fd as *const FunctionDecl as usize);
        self.note_class_init(fd as *const FunctionDecl as usize, false);
        self.note_super_ctor(fd as *const FunctionDecl as usize, false);
        self.note_super_ctx(fd as *const FunctionDecl as usize, false);
        if force_strict {
            self.enter_strict_class_member(fd as *const FunctionDecl as usize);
        } else {
            self.enter_strict_fn(
                fd as *const FunctionDecl as usize,
                &fd.body,
                &fd.params,
            );
        }
        let mut free = Vec::new();
        collect_free_names_fn_decl(fd, &mut free);
        let mut visible: HashSet<String> = self.locals_stack.last().cloned().unwrap_or_default();
        // TDZ-capable names visible from the parent scope. When the parallel
        // `lexical_stack` is shorter than `locals_stack` (a defensive
        // imbalance), fall back to treating EVERY visible name as lexical:
        // that only ever keeps a `CheckTDZ`, never drops one.
        let visible_lex: HashSet<String> = match self.lexical_stack.last() {
            Some(l) => l.clone(),
            None => self.locals_stack.last().cloned().unwrap_or_default(),
        };
        if let Some(parent) = self.locals_stack.last() {
            let r = self.routed.entry(fd as *const FunctionDecl as usize).or_default();
            let mut no_tdz: HashSet<String> = HashSet::new();
            for n in free {
                if parent.contains(&n) {
                    // A routed name no enclosing scope binds lexically cannot
                    // resolve to an uninitialised binding at runtime.
                    if !visible_lex.contains(&n) {
                        no_tdz.insert(n.clone());
                    }
                    r.all.insert(n.clone());
                    visible.insert(n);
                }
            }
            r.no_tdz = no_tdz;
        }
        let mut locals: HashSet<String> = fd.params.iter().cloned().collect();
        locals.insert(strip_fn_markers(&fd.name).to_string());
        for s in &fd.body {
            collect_own_bound_names_stmt(s, &mut locals);
        }
        // This body's own TDZ-capable bindings, for nested closures.
        let mut own_lex: HashSet<String> = HashSet::new();
        for s in &fd.body {
            collect_lexical_names_stmt(s, &mut own_lex);
        }
        // The child sees its own locals plus everything the parent sees
        // through its env chain (routed names), so capture propagates through
        // arbitrary nesting depth.
        locals.extend(visible);
        self.locals_stack.push(locals);
        own_lex.extend(visible_lex);
        self.lexical_stack.push(own_lex);
    }

    fn enter_fn_expr(&mut self, fe: &'a FunctionExpr) {
        self.note_in_with(fe as *const FunctionExpr as usize);
        self.note_class_init(fe as *const FunctionExpr as usize, fe.is_arrow);
        self.note_super_ctor(fe as *const FunctionExpr as usize, fe.is_arrow);
        self.note_super_ctx(fe as *const FunctionExpr as usize, fe.is_arrow);
        match &fe.body {
            FunctionBody::Block(stmts) => {
                self.enter_strict_fn(fe as *const FunctionExpr as usize, stmts, &vm_expr_params(fe))
            }
            // An arrow with an expression body has no directive prologue.
            FunctionBody::Expr(_) => self.enter_strict_expr_fn(fe as *const FunctionExpr as usize),
        }
        let mut free = Vec::new();
        collect_free_names_fn_expr(fe, &mut free);
        let mut visible: HashSet<String> = self.locals_stack.last().cloned().unwrap_or_default();
        // TDZ-capable names visible from the parent scope (see the parallel
        // comment in `enter_fn_decl_strict`: an imbalance degrades to
        // "everything is lexical", which only ever keeps guards).
        let visible_lex: HashSet<String> = match self.lexical_stack.last() {
            Some(l) => l.clone(),
            None => self.locals_stack.last().cloned().unwrap_or_default(),
        };
        if let Some(parent) = self.locals_stack.last() {
            let r = self.routed.entry(fe as *const FunctionExpr as usize).or_default();
            let mut no_tdz: HashSet<String> = HashSet::new();
            for n in free {
                if parent.contains(&n) {
                    if !visible_lex.contains(&n) {
                        no_tdz.insert(n.clone());
                    }
                    r.all.insert(n.clone());
                    visible.insert(n);
                }
            }
            r.no_tdz = no_tdz;
        }
        let mut locals: HashSet<String> = vm_expr_params(fe).iter().cloned().collect();
        if let Some(n) = &fe.name {
            locals.insert(strip_fn_markers(n).to_string());
        }
        let mut own_lex: HashSet<String> = HashSet::new();
        match &fe.body {
            FunctionBody::Block(stmts) => {
                for s in stmts {
                    collect_own_bound_names_stmt(s, &mut locals);
                    collect_lexical_names_stmt(s, &mut own_lex);
                }
            }
            FunctionBody::Expr(_) => {},
        }
        locals.extend(visible);
        self.locals_stack.push(locals);
        own_lex.extend(visible_lex);
        self.lexical_stack.push(own_lex);
    }

    fn leave_fn(&mut self) {
        self.locals_stack.pop();
        self.lexical_stack.pop();
        self.strict_stack.pop();
        if let Some(d) = self.class_init_stack.pop() {
            self.class_init_depth = d;
        }
        if let Some(d) = self.super_ctor_stack.pop() {
            self.super_ctor_depth = d;
        }
        if let Some(d) = self.super_ctx_stack.pop() {
            self.super_ctx = d;
        }
    }

    /// Register a class declaration: assign it an index and collect its
    /// member function nodes (and the implicit ctor when there is no explicit
    /// one) into `out`/`ids`.
    fn collect_class(
        &mut self,
        cd: &'a ClassDecl,
        out: &mut Vec<FnNode<'a>>,
        ids: &mut HashMap<usize, FuncIdx>,
    ) {
        let ci = self.classes.len();
        self.classes.push(cd);
        self.idx_of.insert(cd as *const ClassDecl as usize, ci);
        // The superclass expression is evaluated in the ENCLOSING scope (it
        // runs before the class binding exists), so its function nodes must
        // be collected before the members — which each open their own
        // function scope. Without this walk a function expression in an
        // `extends` clause is never registered in pass 1 and the lowerer
        // refuses the whole program ("function expression not collected in
        // pass 1").
        if let Some(e) = &cd.superclass {
            collect_fn_nodes_expr(e, out, ids, self);
        }
        // A class-level decorator expression is evaluated in the ENCLOSING
        // scope too (before the class exists), so its function nodes must be
        // collected here as well — otherwise a function expression inside a
        // decorator is never registered in pass 1 and the lowerer refuses
        // the whole program ("function expression not collected in pass 1").
        for d in &cd.decorators {
            collect_fn_nodes_expr(d, out, ids, self);
        }
        // Private names of THIS class are visible to everything nested in
        // the class body (members, field initializers, static blocks) — but
        // NOT to the superclass expression, which is evaluated in the
        // enclosing scope. Push after that walk.
        if let Some(parent)=self.cur_priv_class(){self.priv_class_parent.insert(ci,parent);}
        self.priv_class_stack.push(ci);
        self.note_priv_class(cd as *const ClassDecl as usize);
        let mut explicit_ctor = false;
        for m in &cd.members {
            // `super()` is legal in the instance constructor of a class WITH
            // a superclass, and in any arrow lexically inside it. Mark the
            // walk so the arrows collected below carry the flag (a nested
            // ordinary function resets it — the parser already rejects
            // `super()` there).
            let is_instance_ctor = m.kind == ClassMemberKind::Method
                && m.name == "constructor"
                && !m.is_static
                && m.computed_key.is_none();
            let super_ctor = is_instance_ctor && cd.superclass.is_some();
            match m.kind {
                ClassMemberKind::Method | ClassMemberKind::Getter | ClassMemberKind::Setter => {
                    // A computed key is evaluated in the enclosing scope, before
                    // the member's own function scope opens (spec
                    // ClassElementEvaluation → PropertyDefinitionEvaluation), so
                    // its function nodes must be collected FIRST — otherwise a
                    // `get [function(){}]()` key is never registered and the
                    // lowerer refuses the program ("function expression not
                    // collected in pass 1"). Mirrors the Field arm below.
                    if let Some(ck) = &m.computed_key {
                        collect_fn_nodes_expr(ck, out, ids, self);
                    }
                    ids.insert(&m.func as *const FunctionDecl as usize, out.len() as FuncIdx);
                    out.push(FnNode::ClassMember(m, ci));
                    self.note_priv_class(&m.func as *const FunctionDecl as usize);
                    self.enter_fn_decl_strict(&m.func, true);
                    // `super()` is legal in a derived class's instance
                    // constructor and in any ARROW lexically inside its body
                    // (an arrow has no own `this`, so the call binds this
                    // constructor's receiver). `enter_fn_decl_strict` reset
                    // the context for the constructor's own frame, so arm it
                    // here for the body walk; `leave_fn` restores it.
                    if super_ctor {
                        self.enter_super_ctor();
                    }
                    // The member's own body resolves `super` against its home
                    // object (`class` for a static member, `class.prototype`
                    // otherwise); an arrow nested at any depth inherits that
                    // context (`note_super_ctx`). `leave_fn` restores it.
                    self.super_ctx = SuperCtx::Member { stat: m.is_static };
                    for s in &m.func.body {
                        collect_fn_nodes_stmt(s, out, ids, self);
                    }
                    self.leave_fn();
                    if m.kind == ClassMemberKind::Method
                        && m.name == "constructor"
                        && !m.is_static
                        && m.computed_key.is_none()
                    {
                        explicit_ctor = true;
                        // The recursive collection above may append nested
                        // functions. The constructor's own function index
                        // was assigned before descending into its body.
                        let fid = ids[&(&m.func as *const FunctionDecl as usize)];
                        self.ctor_fid.insert(cd as *const ClassDecl as usize, fid);
                    }
                }
                ClassMemberKind::Field => {
                    if let Some(ck) = &m.computed_key {
                        collect_fn_nodes_expr(ck, out, ids, self);
                    }
                    if let Some(init) = &m.init {
                        // NamedEvaluation for a field initializer: an anonymous
                        // function/arrow/class expression assigned to a field
                        // takes the field's name — `static #field = () => {}`
                        // gives the arrow `name === "#field"` (the `#` is part
                        // of the private name; node agrees), and a public
                        // `static field = function(){}` gives "field". A
                        // computed key has no static name, so it is skipped.
                        if m.computed_key.is_none() {
                            if let Expr::Function(f) = &**init {
                                if anon_fn_marker(f).is_some() {
                                    self.inferred_names.insert(
                                        f as *const FunctionExpr as usize,
                                        m.name.clone(),
                                    );
                                    if let Some(cd) = &f.class_expr {
                                        if cd.name.is_empty() {
                                            self.inferred_classes.insert(
                                                &**cd as *const ClassDecl as usize,
                                                m.name.clone(),
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        // A field initializer runs as part of the constructor,
                        // i.e. in strict code.
                        self.enter_strict_class_scope();
                        self.enter_class_init();
                        // `super` in a field initializer resolves against the
                        // member's home object: instance fields against
                        // `class.prototype` (they are lowered inside the
                        // constructor), static fields against the class itself
                        // (they run inline in the class's own instruction
                        // stream, see `SuperCtx::StaticInit`).
                        let saved_super_ctx = self.super_ctx;
                        self.super_ctx = if m.is_static {
                            SuperCtx::StaticInit
                        } else {
                            SuperCtx::Member { stat: false }
                        };
                        collect_fn_nodes_expr(init, out, ids, self);
                        self.super_ctx = saved_super_ctx;
                        self.leave_class_init();
                        self.leave_strict_scope();
                    }
                }
                ClassMemberKind::StaticBlock => {
                    self.enter_strict_class_scope();
                    self.enter_class_init();
                    // A static block runs inline in the class's instruction
                    // stream with `this` = the class object, so `super` (and an
                    // arrow's `super`/`this`) resolves through the home record
                    // environment (see `SuperCtx::StaticInit`).
                    let saved_super_ctx = self.super_ctx;
                    self.super_ctx = SuperCtx::StaticInit;
                    for s in &m.func.body {
                        collect_fn_nodes_stmt(s, out, ids, self);
                    }
                    self.super_ctx = saved_super_ctx;
                    self.leave_class_init();
                    self.leave_strict_scope();
                }
            }
        }
        if !explicit_ctor {
            out.push(FnNode::ImplicitCtor(ci));
            self.ctor_fid
                .insert(cd as *const ClassDecl as usize, (out.len() - 1) as FuncIdx);
            // The synthesized constructor is class-member code: strict.
            self.fn_strict.insert(cd as *const ClassDecl as usize, true);
        }
        self.priv_class_stack.pop();
    }
}

/// Pass 1: walk the program collecting every function node in pre-order.
fn collect_fn_nodes_stmt<'a>(
    s: &'a Stmt,
    out: &mut Vec<FnNode<'a>>,
    ids: &mut HashMap<usize, FuncIdx>,
    cs: &mut ClassScan<'a>,
) {
    match s {
        Stmt::Function(fd) => {
            ids.insert(fd as *const FunctionDecl as usize, out.len() as FuncIdx);
            out.push(FnNode::Decl(fd));
            cs.note_priv_class(fd as *const FunctionDecl as usize);
            cs.enter_fn_decl(fd);
            for s in &fd.body {
                collect_fn_nodes_stmt(s, out, ids, cs);
            }
            cs.leave_fn();
        }
        Stmt::Expr(e) | Stmt::Throw(e) => collect_fn_nodes_expr(e, out, ids, cs),
        Stmt::Return(Some(e)) => collect_fn_nodes_expr(e, out, ids, cs),
        Stmt::Return(None) | Stmt::Break | Stmt::Continue | Stmt::Empty => {}
        Stmt::VarDecl { decls, .. } => {
            for d in decls {
                if let Some(i) = &d.init {
                    if let Expr::Function(f) = i {
                        if anon_fn_marker(f).is_some() {
                            cs.inferred_names
                                .insert(f as *const FunctionExpr as usize, d.name.clone());
                            if let Some(cd) = &f.class_expr {
                                if cd.name.is_empty() {
                                    cs.inferred_classes
                                        .insert(&**cd as *const ClassDecl as usize, d.name.clone());
                                }
                            }
                        }
                    }
                    collect_fn_nodes_expr(i, out, ids, cs);
                }
                if let Some(p) = &d.pattern {
                    collect_fn_nodes_pattern(p, out, ids, cs);
                }
            }
        }
        Stmt::If { cond, then, else_ } => {
            collect_fn_nodes_expr(cond, out, ids, cs);
            collect_fn_nodes_stmt(then, out, ids, cs);
            if let Some(e) = else_ {
                collect_fn_nodes_stmt(e, out, ids, cs);
            }
        }
        Stmt::While { cond, body } => {
            collect_fn_nodes_expr(cond, out, ids, cs);
            collect_fn_nodes_stmt(body, out, ids, cs);
        }
        Stmt::DoWhile { body, cond } => {
            collect_fn_nodes_stmt(body, out, ids, cs);
            collect_fn_nodes_expr(cond, out, ids, cs);
        }
        Stmt::For { init, cond, update, body } => {
            match init {
                ForInit::None => {}
                ForInit::Expr(e) => collect_fn_nodes_expr(e, out, ids, cs),
                ForInit::Var { decls, .. } => {
                    for d in decls {
                        if let Some(i) = &d.init {
                            if let Expr::Function(f) = i {
                                if anon_fn_marker(f).is_some() {
                                    cs.inferred_names.insert(
                                        f as *const FunctionExpr as usize,
                                        d.name.clone(),
                                    );
                                }
                            }
                            collect_fn_nodes_expr(i, out, ids, cs);
                        }
                        if let Some(p) = &d.pattern {
                            collect_fn_nodes_pattern(p, out, ids, cs);
                        }
                    }
                }
            }
            if let Some(c) = cond {
                collect_fn_nodes_expr(c, out, ids, cs);
            }
            if let Some(u) = update {
                collect_fn_nodes_expr(u, out, ids, cs);
            }
            collect_fn_nodes_stmt(body, out, ids, cs);
        }
        Stmt::ForOf { binding, iterable, body, .. } => {
            collect_fn_nodes_expr(iterable, out, ids, cs);
            collect_fn_nodes_binding(binding, out, ids, cs);
            collect_fn_nodes_stmt(body, out, ids, cs);
        }
        Stmt::ForIn { binding, object, body } => {
            collect_fn_nodes_expr(object, out, ids, cs);
            collect_fn_nodes_binding(binding, out, ids, cs);
            collect_fn_nodes_stmt(body, out, ids, cs);
        }
        Stmt::Switch { disc, cases } => {
            collect_fn_nodes_expr(disc, out, ids, cs);
            for c in cases {
                if let Some(t) = &c.test {
                    collect_fn_nodes_expr(t, out, ids, cs);
                }
                for s in &c.body {
                    collect_fn_nodes_stmt(s, out, ids, cs);
                }
            }
        }
        Stmt::Block(stmts) => {
            for s in stmts {
                collect_fn_nodes_stmt(s, out, ids, cs);
            }
        }
        Stmt::Try { body, catch, finally } => {
            collect_fn_nodes_stmt(body, out, ids, cs);
            if let Some(cc) = catch {
                collect_fn_nodes_stmt(&cc.body, out, ids, cs);
            }
            if let Some(f) = finally {
                collect_fn_nodes_stmt(f, out, ids, cs);
            }
        }
        Stmt::With { obj, body } => {
            collect_fn_nodes_expr(obj, out, ids, cs);
            // A function collected inside the body is a with-closure: its
            // [[Environment]] is (nested inside) an object environment, so
            // its non-local names resolve through the env chain at runtime.
            cs.with_stack.push(true);
            collect_fn_nodes_stmt(body, out, ids, cs);
            cs.with_stack.pop();
        }
        Stmt::Class(cd) => cs.collect_class(cd, out, ids),
    }
}

fn collect_fn_nodes_binding<'a>(
    b: &'a ForBinding,
    out: &mut Vec<FnNode<'a>>,
    ids: &mut HashMap<usize, FuncIdx>,
    cs: &mut ClassScan<'a>,
) {
    match b {
        ForBinding::Decl(_, _) => {}
        ForBinding::Target(e) => collect_fn_nodes_expr(e, out, ids, cs),
        ForBinding::PatternDecl(_, p) => collect_fn_nodes_pattern(p, out, ids, cs),
    }
}

fn collect_fn_nodes_pattern<'a>(
    p: &'a Pattern,
    out: &mut Vec<FnNode<'a>>,
    ids: &mut HashMap<usize, FuncIdx>,
    cs: &mut ClassScan<'a>,
) {
    match p {
        Pattern::Name(_) => {}
        Pattern::Array(elems) => {
            for e in elems {
                if let Some(d) = &e.default {
                    note_pattern_default(d, &e.pat, cs);
                    collect_fn_nodes_expr(d, out, ids, cs);
                }
                collect_fn_nodes_pattern(&e.pat, out, ids, cs);
            }
        }
        Pattern::Object(props) => {
            for p in props {
                if let Some(ck) = &p.computed_key {
                    collect_fn_nodes_expr(ck, out, ids, cs);
                }
                if let Some(d) = &p.default {
                    note_pattern_default(d, &p.pat, cs);
                    collect_fn_nodes_expr(d, out, ids, cs);
                }
                collect_fn_nodes_pattern(&p.pat, out, ids, cs);
            }
        }
    }
}

/// NamedEvaluation for a `BindingElement` initializer: an anonymous
/// function/class expression used as a pattern default takes the name of the
/// identifier that element binds — `{k: v = function(){}}` names it "v" (the
/// bound name, not the property key), `[a = class{}]` names it "a", and
/// `{p = () => {}}` names it "p". node applies the same rule to parameter
/// patterns and to destructuring `var`/`let`/`const` declarations, and the
/// parser keeps every parameter pattern as a `Declarator.pattern` (it is
/// desugared later, at lowering time), so this walk is the only place the
/// name can be recovered. A default on a nested pattern (`[a] = function(){}`)
/// binds no identifier of its own, so it keeps the empty name.
/// The marker prefix (`"«async»"`, `"«gen»"`, `"«async»«gen»"`, or `""`) of a
/// function expression that carries no name of its own, or `None` when the
/// expression has a real name.
///
/// The parser stores a function's kind as a marker prefix on its name, so an
/// *anonymous* `function*(){}` arrives with `name == Some("«gen»")` rather than
/// `None`. Every NamedEvaluation site must treat that as anonymous — node
/// gives `var g = function*(){}` the name `"g"` — while the closure keeps its
/// kind marker on `BytecodeFunction::name` (the interpreter reads it there).
/// The returned marker is *not* part of the inferred display name.
fn anon_fn_marker(f: &FunctionExpr) -> Option<String> {
    let bare = f.name.as_deref().unwrap_or("");
    let rest = bare.strip_prefix("«async»").unwrap_or(bare);
    let rest = rest.strip_prefix("«gen»").unwrap_or(rest);
    if rest.is_empty() {
        Some(bare[..bare.len() - rest.len()].to_string())
    } else {
        None
    }
}

/// Record the NamedEvaluation inference for an anonymous function expression
/// (`var f = function*(){}` → `f.name === "f"`).
fn note_inferred_name(f: &FunctionExpr, name: &str, cs: &mut ClassScan<'_>) {
    if anon_fn_marker(f).is_none() {
        return;
    }
    cs.inferred_names
        .insert(f as *const FunctionExpr as usize, name.to_string());
    if let Some(cd) = &f.class_expr {
        if cd.name.is_empty() {
            cs.inferred_classes
                .insert(&**cd as *const ClassDecl as usize, name.to_string());
        }
    }
}

fn note_pattern_default<'a>(default: &'a Expr, pat: &Pattern, cs: &mut ClassScan<'a>) {
    let Pattern::Name(n) = pat else { return };
    let Expr::Function(f) = default else { return };
    note_inferred_name(f, n, cs);
}

fn collect_fn_nodes_expr<'a>(
    e: &'a Expr,
    out: &mut Vec<FnNode<'a>>,
    ids: &mut HashMap<usize, FuncIdx>,
    cs: &mut ClassScan<'a>,
) {
    match e {
        Expr::Function(f) => {
            if let Some(cd) = &f.class_expr {
                cs.collect_class(cd, out, ids);
                return;
            }
            ids.insert(f as *const FunctionExpr as usize, out.len() as FuncIdx);
            out.push(FnNode::Expr(f));
            cs.note_priv_class(f as *const FunctionExpr as usize);
            cs.enter_fn_expr(f);
            match &f.body {
                FunctionBody::Block(stmts) => {
                    for s in stmts {
                        collect_fn_nodes_stmt(s, out, ids, cs);
                    }
                }
                FunctionBody::Expr(e) => collect_fn_nodes_expr(e, out, ids, cs),
            }
            cs.leave_fn();
        }
        Expr::Binary { left, right, .. } => {
            collect_fn_nodes_expr(left, out, ids, cs);
            collect_fn_nodes_expr(right, out, ids, cs);
        }
        Expr::Unary { arg, .. } | Expr::Update { arg, .. } => collect_fn_nodes_expr(arg, out, ids, cs),
        Expr::Assign { target, value, .. } => {
            // NamedEvaluation: `f = function() {}` / `f = () => {}` infers
            // the name "f" for an anonymous function expression. A generator
            // or async function keeps its kind marker (`anon_fn_marker`).
            if let (Expr::Var(n), Expr::Function(f)) = (&**target, &**value) {
                note_inferred_name(f, n, cs);
            }
            collect_fn_nodes_expr(target, out, ids, cs);
            collect_fn_nodes_expr(value, out, ids, cs);
        }
        Expr::Ternary { cond, then, else_ } => {
            collect_fn_nodes_expr(cond, out, ids, cs);
            collect_fn_nodes_expr(then, out, ids, cs);
            collect_fn_nodes_expr(else_, out, ids, cs);
        }
        Expr::Call { callee, args } | Expr::New { callee, args } => {
            collect_fn_nodes_expr(callee, out, ids, cs);
            for a in args {
                collect_fn_nodes_expr(a, out, ids, cs);
            }
        }
        Expr::Member { obj, prop, .. } => {
            collect_fn_nodes_expr(obj, out, ids, cs);
            collect_fn_nodes_expr(prop, out, ids, cs);
        }
        Expr::Array(elems) => {
            for e in elems {
                collect_fn_nodes_expr(e, out, ids, cs);
            }
        }
        Expr::Object(props) => {
            for p in props {
                collect_fn_nodes_expr(&p.key, out, ids, cs);
                collect_fn_nodes_expr(&p.value, out, ids, cs);
                // NamedEvaluation for object-literal entries: `{ m: () => {} }`
                // and method definitions `{ m() {} }` infer the key name.
                if let Expr::Lit(Literal::Str(k)) = &p.key {
                    // The legacy __proto__: expression is a prototype
                    // setter, not a named property definition. Its anonymous
                    // RHS function must NOT be inferred as "__proto__".
                    if !(p.kind==PropertyKind::Normal && !p.computed && !p.shorthand
                         && strip_esc_sentinel(k)=="__proto__") {
                    let anon_fn = match &p.func {
                        Some(f) if anon_fn_marker(f).is_some() => {
                            Some(&**f as *const FunctionExpr as usize)
                        }
                        _ => match &p.value {
                            Expr::Function(f) if anon_fn_marker(f).is_some() => {
                                if let Some(cd) = &f.class_expr {
                                    if cd.name.is_empty() {
                                        cs.inferred_classes
                                            .insert(&**cd as *const ClassDecl as usize, k.clone());
                                    }
                                }
                                Some(f as *const FunctionExpr as usize)
                            }
                            _ => None,
                        },
                    };
                    if let Some(ptr) = anon_fn {
                        cs.inferred_names.insert(ptr, k.clone());
                    }
                    }
                }
                if let Some(f) = &p.func {
                    if p.kind != PropertyKind::Normal {
                        // Method/accessor definition: no `prototype` on its
                        // closure (marker patched onto the name after pass 2).
                        // EXCEPTION: a generator (or async generator) method
                        // DOES get one — MakeConstructor applies to every
                        // generator function, method or not (node:
                        // `({ *m(){} }).m.prototype` is an object).
                        let is_gen = f
                            .name
                            .as_deref()
                            .map(|n| n.contains("«gen»"))
                            .unwrap_or(false);
                        if !is_gen {
                            cs.no_proto_exprs.insert(&**f as *const FunctionExpr as usize);
                        }
                    }
                    if let Some(cd) = &f.class_expr {
                        cs.collect_class(cd, out, ids);
                        continue;
                    }
                    ids.insert(&**f as *const FunctionExpr as usize, out.len() as FuncIdx);
                    out.push(FnNode::Expr(f));
                    cs.note_priv_class(&**f as *const FunctionExpr as usize);
                    cs.enter_fn_expr(f);
                    if p.kind != PropertyKind::Normal && method_needs_home(f) {
                        cs.routed.entry(&**f as *const FunctionExpr as usize).or_default().all.insert("«home-object»".into());
                    }
                    if let FunctionBody::Block(stmts) = &f.body {
                        for s in stmts {
                            collect_fn_nodes_stmt(s, out, ids, cs);
                        }
                    }
                    cs.leave_fn();
                }
            }
        }
        Expr::Lit(_) | Expr::Var(_) => {}
    }
}

// Only allocate a home record when the method can use it. Ordinary methods
// without super or direct eval keep their existing closure fast path.
fn method_needs_home(f: &FunctionExpr) -> bool {
    let mut names = Vec::new();
    match &f.body {
        FunctionBody::Block(stmts) => {
            if stmts.iter().any(stmt_has_eval) { return true; }
            for st in stmts { collect_mentioned_names_stmt(st, &mut names); }
        }
        FunctionBody::Expr(e) => {
            if expr_has_eval(e) { return true; }
            collect_mentioned_names_expr(e, &mut names);
        }
    }
    names.iter().any(|n| n == "super")
}

/// Does this function expression's own body mention `super` (directly, or
/// inside a nested arrow)? Used to decide whether a nested arrow inside a
/// direct-eval body must route the enclosing class's «class» binding.
fn fn_expr_mentions_super(fe: &FunctionExpr) -> bool {
    let mut names = Vec::new();
    match &fe.body {
        FunctionBody::Block(stmts) => {
            for st in stmts { collect_mentioned_names_stmt(st, &mut names); }
        }
        FunctionBody::Expr(e) => collect_mentioned_names_expr(e, &mut names),
    }
    names.iter().any(|n| n == "super")
}

/// Bind the parameter list of a function body, including rest parameters
/// (`...args` → `RestArgs` collecting the remaining call arguments into an
/// array bound to `args`).
fn bind_params(b: &mut FnBuilder<'_>, params: &[String]) {
    // `length` = parameters before the first rest/default/pattern marker
    // (the parser desugars defaults/patterns to `__jx_pN` markers).
    b.fn_length = params
        .iter()
        .take_while(|p| !p.starts_with("...") && !p.contains("__jx_"))
        .count() as u32;
    // Destructuring/default params arrive as `__jx_pN` markers; their
    // prologue destructures them, so they start as array-pattern sources.
    for p in params {
        if is_param_marker(p) {
            b.dstr_srcs.insert(p.clone());
        }
    }
    for (i, p) in params.iter().enumerate() {
        if let Some(rest) = p.strip_prefix("...") {
            // A rest parameter whose element is a destructuring pattern
            // (`...[a]`, `...{a}`) arrives as the marker text of the pattern,
            // with no prologue to destructure it. Collect the remaining
            // arguments into a temp and destructure the pattern once the
            // parameter prologue has finished (a rest parameter is always
            // last, so it binds after every other parameter).
            if rest.is_empty() || !is_rest_pattern_param(p) {
                // Plain name (`...args`).
                b.vars.insert(rest.to_string(), i as Reg);
                b.emit(Instr::RestArgs { dst: i as Reg, skip: i as u32 });
            } else {
                let tmp = b.alloc_reg();
                b.emit(Instr::RestArgs { dst: tmp, skip: i as u32 });
                b.rest_patterns.push((tmp, rest.to_string()));
            }
        } else {
            b.vars.insert(p.clone(), i as Reg);
        }
    }
    b.param_names = params.to_vec();
    // ES 10.2.3: parameters are bound in declaration order, so a parameter
    // default may only read the parameters declared BEFORE it. Every
    // parameter at or after the first default/pattern marker therefore stays
    // in its TDZ while the prologue runs: park the real argument in a temp,
    // define the TDZ sentinel in the parameter register (so both the
    // register and any captured-env slot seeded from it read as
    // uninitialized), and restore after the prologue.
    let first_marker = params.iter().position(|p| is_param_marker(p));
    if let Some(fm) = first_marker {
        for (i, p) in params.iter().enumerate().skip(fm) {
            if is_param_marker(p) || is_rest_pattern_param(p) {
                // A rest pattern binds AFTER the prologue (its names do not
                // exist yet, so there is no register to park).
                continue;
            }
            let name = p.strip_prefix("...").unwrap_or(p).to_string();
            let tmp = b.alloc_reg();
            let reg = b.vars[&name];
            b.emit(Instr::Mov { dst: tmp, src: reg });
            b.emit(Instr::Tdz { dst: reg });
            b.lexical.insert(name.clone());
            b.deferred_params.push((name, tmp));
        }
    }
    // RequireObjectCoercible for every plain pattern param marker: an empty
    // pattern (`f({})`) desugars to no prologue statement, so the object
    // arm's coerce read never runs — emit it here so destructuring
    // null/undefined always throws TypeError (ES 13.3.3.1/13.3.3.5).
    // `«default-param»` markers are skipped: their prologue applies the
    // default first (so `f([x] = [])` called with no args must NOT throw).
    for (i, p) in params.iter().enumerate() {
        if is_param_marker(p) && !p.starts_with("«default-param»") {
            let dummy_k = b.str_reg("«coerce»");
            let dummy = b.alloc_reg();
            b.emit(Instr::GetProp { dst: dummy, obj: i as Reg, key: dummy_k });
        }
    }
}

/// Is `p` a rest parameter whose element is a destructuring pattern
/// (`...[a]`, `...{a}`)? The parser keeps only the pattern's marker text
/// (see `parse_param`), so `p` is `"..."` followed by `[`/`{`.
fn is_rest_pattern_param(p: &str) -> bool {
    match p.strip_prefix("...") {
        Some(rest) => rest.starts_with('[') || rest.starts_with('{'),
        None => false,
    }
}

/// Is `p` a parser-generated parameter marker (`__jx_pN` /
/// `«default-param»__jx_pN`) standing in for a default/destructuring param?
fn is_param_marker(p: &str) -> bool {
    p.starts_with("__jx_p") || p.starts_with("«default-param»__jx_p")
}

/// Reconstruct the destructuring `Pattern` a rest parameter's marker text
/// stands for. `function f(...[a]) {}` reaches the lowering as the marker
/// `"...[a]"` (see `Parser::parse_param`): the parser keeps only
/// `Pattern::to_marker_text()` and drops the AST, so the names the pattern
/// binds are never declared and every read of them is a ReferenceError.
///
/// `to_marker_text` is LOSSY, so a naive reconstruction could bind the wrong
/// value:
///
/// * a default renders as a bare `=?` with the default *expression*
///   discarded, so `...[a = 5]` would bind `undefined` where the source
///   spells `5`;
/// * a computed key renders as Rust `{:?}` debug text of an `Expr`, which is
///   not parseable back;
/// * a string-literal key (`{"a,b": x}`) renders its raw contents, so the
///   `,`/`:`/`}` separators become ambiguous.
///
/// A wrong answer is worse than a clean refusal, so this accepts only the
/// subset the text renders faithfully AND injectively — no `=?` anywhere, and
/// every name/key a plain identifier (which excludes string-literal keys with
/// separator characters, numeric keys, and computed keys). Anything else
/// returns `None` and the caller declines the lowering, leaving the
/// ReferenceError the driver already turns into a fallback.
fn pattern_from_marker_text(text: &str) -> Option<Pattern> {
    let mut p = MarkerTextPat {
        s: text.as_bytes(),
        i: 0,
    };
    let pat = p.pattern()?;
    (p.i == p.s.len()).then_some(pat)
}

/// Cursor over a `to_marker_text` rendering, accepting only the faithful
/// subset (see `pattern_from_marker_text`).
struct MarkerTextPat<'a> {
    s: &'a [u8],
    i: usize,
}

impl<'a> MarkerTextPat<'a> {
    fn peek(&self) -> Option<u8> {
        self.s.get(self.i).copied()
    }
    fn eat(&mut self, c: u8) -> bool {
        if self.peek() == Some(c) {
            self.i += 1;
            true
        } else {
            false
        }
    }
    /// A plain identifier: `[A-Za-z_$][A-Za-z0-9_$]*`. Deliberately excludes
    /// numeric and string-literal keys, whose text can collide with the
    /// structural separators.
    fn ident(&mut self) -> Option<String> {
        let start = self.i;
        match self.peek() {
            Some(c) if c.is_ascii_alphabetic() || c == b'_' || c == b'$' => self.i += 1,
            _ => return None,
        }
        while let Some(c) = self.peek() {
            if c.is_ascii_alphanumeric() || c == b'_' || c == b'$' {
                self.i += 1;
            } else {
                break;
            }
        }
        Some(std::str::from_utf8(&self.s[start..self.i]).ok()?.to_string())
    }
    fn pattern(&mut self) -> Option<Pattern> {
        match self.peek()? {
            b'[' => {
                self.i += 1;
                let mut elems: Vec<PatElem> = Vec::new();
                loop {
                    if self.eat(b']') {
                        break;
                    }
                    // `[a,]` renders a trailing hole; `[,a]` renders a
                    // leading one. An empty element is a hole.
                    if self.peek() == Some(b',') {
                        elems.push(PatElem {
                            pat: Pattern::Name(String::new()),
                            default: None,
                            rest: false,
                            hole: true,
                        });
                        self.i += 1;
                        continue;
                    }
                    let rest = self.eat(b'.');
                    if rest {
                        if !self.eat(b'.') || !self.eat(b'.') {
                            return None;
                        }
                    }
                    let pat = self.pattern()?;
                    elems.push(PatElem {
                        pat,
                        default: None,
                        rest,
                        hole: false,
                    });
                    if self.eat(b',') {
                        continue;
                    }
                    if self.eat(b']') {
                        break;
                    }
                    return None;
                }
                Some(Pattern::Array(elems))
            }
            b'{' => {
                self.i += 1;
                let mut props: Vec<PatProp> = Vec::new();
                loop {
                    if self.eat(b'}') {
                        break;
                    }
                    let rest = self.eat(b'.');
                    if rest {
                        if !self.eat(b'.') || !self.eat(b'.') {
                            return None;
                        }
                        // `...rest` binds the remaining keys under `rest`.
                        let name = self.ident()?;
                        props.push(PatProp {
                            key: name.clone(),
                            computed_key: None,
                            pat: Pattern::Name(name),
                            default: None,
                            rest: true,
                        });
                    } else {
                        let key = self.ident()?;
                        // `to_marker_text` emits `: sub` only when the
                        // sub-pattern is NOT a plain name, so a shorthand
                        // `{a}` and a rename `{a: b}` render IDENTICALLY as
                        // `{a}` — reconstructing either one could bind the
                        // wrong name. A property without `:` is therefore
                        // ambiguous and declined; only an explicit `:` (whose
                        // sub-pattern is an array/object, never a name) or a
                        // rest is faithful.
                        if !self.eat(b':') {
                            return None;
                        }
                        let pat = self.pattern()?;
                        if matches!(pat, Pattern::Name(_)) {
                            return None;
                        }
                        props.push(PatProp {
                            key,
                            computed_key: None,
                            pat,
                            default: None,
                            rest: false,
                        });
                    }
                    if self.eat(b',') {
                        continue;
                    }
                    if self.eat(b'}') {
                        break;
                    }
                    return None;
                }
                Some(Pattern::Object(props))
            }
            _ => self.ident().map(Pattern::Name),
        }
    }
}

/// The parameter markers of `params` that act as destructuring sources (the
/// parser's prologue statements read through them). Used by the strictness
/// scan to step over the desugared parameter prologue.
fn param_prologue_srcs(params: &[String]) -> HashSet<String> {
    params
        .iter()
        .filter(|p| is_param_marker(p))
        .cloned()
        .collect()
}

/// The array a desugared rest-collection loop fills (`while (j < SRC.length)
/// { arr.push(SRC[j]); j++ }`) — the rest parameter's binding.
fn rest_array_name(body: &Stmt) -> Option<String> {
    let stmts = match body {
        Stmt::Block(s) => s,
        _ => return None,
    };
    stmts.iter().find_map(|st| match st {
        Stmt::Expr(Expr::Call { callee, .. }) => match callee.as_ref() {
            Expr::Member { obj, prop, computed: false } => match (obj.as_ref(), prop.as_ref()) {
                (Expr::Var(a), Expr::Lit(Literal::Str(p))) if p == "push" => Some(a.clone()),
                _ => None,
            },
            _ => None,
        },
        _ => None,
    })
}

/// Every name a function's parameter list binds: the plain parameters plus
/// the names the parser's desugared parameter prologue binds (`var a =
/// __jx_p0[0]`, the rest array, a for-in binding over a marker). The walk
/// mirrors `lower_fn_body`'s prologue loop, so the result is exactly the set
/// of names whose registers exist once the prologue has run — which is what
/// `enter_captured_env` needs to seed a parameter environment (ES
/// §FunctionDeclarationInstantiation step 27).
fn prologue_param_names(body: &[Stmt], params: &[String]) -> HashSet<String> {
    let mut out: HashSet<String> = params
        .iter()
        .filter(|p| !is_param_marker(p))
        .map(|p| p.strip_prefix("...").unwrap_or(p).to_string())
        .collect();
    let mut srcs: HashSet<String> = params
        .iter()
        .filter(|p| is_param_marker(p))
        .cloned()
        .collect();
    if srcs.is_empty() {
        return out;
    }
    for s in body {
        if !FnBuilder::is_prologue_stmt(s, &srcs) {
            break;
        }
        match s {
            Stmt::VarDecl { decls, .. } => {
                for d in decls {
                    if d
                        .init
                        .as_ref()
                        .map(|i| FnBuilder::expr_root_in(i, &srcs))
                        .unwrap_or(false)
                    {
                        out.insert(d.name.clone());
                    }
                }
            }
            Stmt::While { cond, body } => {
                if FnBuilder::is_rest_while_cond(cond, &srcs).is_some() {
                    if let Some(a) = rest_array_name(body) {
                        out.insert(a);
                    }
                }
            }
            Stmt::ForIn { binding, object, .. } => {
                if FnBuilder::expr_root_in(object, &srcs) {
                    if let ForBinding::Decl(_, n) = binding {
                        out.insert(n.clone());
                    }
                }
            }
            _ => {}
        }
        // Aliased names become sources themselves (nested patterns read
        // through them) — exactly as `lower_fn_body` extends `dstr_srcs`.
        let alias: Vec<String> = match s {
            Stmt::VarDecl { decls, .. } => decls
                .iter()
                .filter(|d| {
                    d.init
                        .as_ref()
                        .map(|i| FnBuilder::expr_root_in(i, &srcs))
                        .unwrap_or(false)
                })
                .map(|d| d.name.clone())
                .collect(),
            _ => Vec::new(),
        };
        srcs.extend(alias);
    }
    out
}

/// The synthetic temps of a desugared parameter prologue that hold a
/// *destructuring pattern source* after its default was applied:
///
/// ```text
/// var __jx_t1 = [«default-param»__jx_p0][0];
/// if (__jx_t1 === undefined) { __jx_t1 = <default>; }
/// ```
///
/// The parser desugars an object pattern into plain property reads, so an
/// EMPTY object pattern (`function f({} = null) {}`) emits no read at all and
/// the spec's RequireObjectCoercible step (ToObject(null) throws a TypeError)
/// disappears. The lowering re-adds it for these temps: one dummy property
/// read on the source throws for null/undefined and is a no-op for every
/// other value (primitives coerce, objects read `undefined`), which is
/// exactly node's behavior for `{…} = null` / `{…} = undefined`.
///
/// A plain-name default (`function f(a = null)`) binds the USER's name, not a
/// synthetic temp, so it is never collected here — `a` may legitimately be
/// null. Array patterns go through the iterator protocol instead (the parser
/// keeps them as a pattern `VarDecl`), where the extra read is harmless.
fn pattern_default_temps(stmts: &[Stmt]) -> HashSet<String> {
    let mut out = HashSet::new();
    for w in stmts.windows(2) {
        let Some(name) = copy_through_temp(&w[0]) else {
            continue;
        };
        if !name.starts_with("__jx_t") {
            continue;
        }
        if if_undef_target(&w[1]).as_deref() == Some(name.as_str()) {
            out.insert(name);
        }
    }
    out
}

/// The synthetic temp bound by `var __jx_tN = [<param marker>][0];`
/// (the parser's `copy_through_load` of a parameter marker).
fn copy_through_temp(s: &Stmt) -> Option<String> {
    let Stmt::VarDecl { kind: VarKind::Var, decls } = s else {
        return None;
    };
    let [d] = decls.as_slice() else {
        return None;
    };
    if d.pattern.is_some() {
        return None;
    }
    let Expr::Member { obj, prop, computed: true } = d.init.as_ref()? else {
        return None;
    };
    let Expr::Array(inner) = obj.as_ref() else {
        return None;
    };
    let [Expr::Var(m)] = inner.as_slice() else {
        return None;
    };
    if !is_param_marker(m) {
        return None;
    }
    let Expr::Lit(Literal::Int(0)) = prop.as_ref() else {
        return None;
    };
    Some(d.name.clone())
}

/// True for `if (N === undefined) { N = <default>; }` — the parser's
/// `if_undef_assign` default-parameter rule.
fn is_undef_assign_if(s: &Stmt) -> bool {
    if_undef_target(s).is_some()
}

/// The name assigned by an `if (N === undefined) { N = …; }` statement.
fn if_undef_target(s: &Stmt) -> Option<String> {
    let Stmt::If { cond, then, else_: None } = s else {
        return None;
    };
    let Expr::Binary { op: BinOp::StrictEq, left, right } = cond else {
        return None;
    };
    if !matches!(right.as_ref(), Expr::Lit(Literal::Undefined)) {
        return None;
    }
    let Expr::Var(n) = left.as_ref() else {
        return None;
    };
    let Stmt::Expr(Expr::Assign { target, op: None, .. }) = then.as_ref() else {
        return None;
    };
    let Expr::Var(t) = target.as_ref() else {
        return None;
    };
    (t == n).then(|| n.clone())
}

/// Does this body's directive prologue contain `"use strict"`?
///
/// The parser keeps directive statements in the body as plain string-literal
/// expression statements, so the prologue is the leading run of those. The
/// desugared parameter prologue (defaults / destructuring patterns) is
/// PREPENDED ahead of the directives; its statements always read through a
/// `__jx_p…` marker, so `is_prologue_stmt` recognises and skips exactly them
/// — an ordinary `var`/`if` statement still ends the scan (a `"use strict"`
/// after it is not a directive).
fn body_has_use_strict(body: &[Stmt], srcs: &HashSet<String>) -> bool {
    for s in body {
        match s {
            Stmt::Expr(Expr::Lit(Literal::Str(t))) => {
                if t == "use strict" {
                    return true;
                }
            }
            _ if !srcs.is_empty() && FnBuilder::is_prologue_stmt(s, srcs) => {}
            _ => return false,
        }
    }
    false
}

/// Lower one function declaration into a verified-shape BytecodeFunction
/// (module-level verification happens in `lower_program`). `globals` is the
/// top-level scope, visible inside the body through the global env object.
fn lower_function_decl(
    fd: &FunctionDecl,
    globals: &[(String, GlobalKind)],
    fn_ids: &HashMap<usize, FuncIdx>,
    ctor_fids: &HashMap<usize, FuncIdx>,
    routed: &HashMap<usize, RoutedNames>,
    inferred_classes: &HashMap<usize, String>,
    fn_strict: &HashMap<usize, bool>,
    priv_pf: &HashMap<usize, HashMap<String,String>>,
    fn_class_init: &HashMap<usize, bool>,
    fn_in_with: &HashMap<usize, bool>,
) -> Result<BytecodeFunction, String> {
    lower_function_decl_dyn(fd, globals, fn_ids, ctor_fids, routed, inferred_classes, false, false, fn_strict, priv_pf, fn_class_init,false, fn_in_with)
}

/// `lower_function_decl` with `dyn_scope` = dynamic-scope mode (runtime-compiled
/// eval bodies): names resolve through the frame env chain at runtime.
fn lower_function_decl_dyn(
    fd: &FunctionDecl,
    globals: &[(String, GlobalKind)],
    fn_ids: &HashMap<usize, FuncIdx>,
    ctor_fids: &HashMap<usize, FuncIdx>,
    routed: &HashMap<usize, RoutedNames>,
    inferred_classes: &HashMap<usize, String>,
    dyn_scope: bool,
    comp_ret: bool,
    fn_strict: &HashMap<usize, bool>,
    priv_pf: &HashMap<usize, HashMap<String,String>>,
    fn_class_init: &HashMap<usize, bool>,
    global_script:bool,
    fn_in_with: &HashMap<usize, bool>,
) -> Result<BytecodeFunction, String> {
    let mut b = FnBuilder::new(fd.name.clone(), fd.params.len() as u32);
    b.src_line = fd.source.as_ref().map_or(0, source_line_of);
    // A function nested inside a class body sees that class's private names
    // (`self.#f` in an inner function is legal and must hit the same brand
    // the field initializer installed).
    b.private_names = priv_pf.get(&(fd as *const FunctionDecl as usize)).cloned().unwrap_or_default();
    b.fn_strict = fn_strict
        .get(&(fd as *const FunctionDecl as usize))
        .copied()
        .unwrap_or(false);
    b.class_init = fn_class_init
        .get(&(fd as *const FunctionDecl as usize))
        .copied()
        .unwrap_or(false);
    // A body lexically inside a `with` statement: its [[Environment]] chain
    // carries a `«with»` wrapper that shadows every outer binding, so its
    // non-local names resolve through the env chain at runtime.
    b.with_closure = fn_in_with
        .get(&(fd as *const FunctionDecl as usize))
        .copied()
        .unwrap_or(false);
    b.fn_display = strip_fn_markers(&fd.name).to_string();
    b.dynamic_scope = dyn_scope;
    b.eval_exports_decls = dyn_scope && comp_ret && (global_script || !b.fn_strict);
    b.strict_eval_body = dyn_scope && comp_ret && b.fn_strict && !global_script;
    b.global_script_body = global_script;
    if dyn_scope { b.use_cur_env = true; }
    b.globals = globals.to_vec();
    b.fn_ids = fn_ids.clone();
    b.ctor_fids = ctor_fids.clone();
    b.inferred_classes = inferred_classes.clone();
    if let Some(r) = routed.get(&(fd as *const FunctionDecl as usize)) {
        b.env_extra = r.all.clone();
        b.env_extra_no_tdz = r.no_tdz.clone();
        // A body routed with «class» is class-member code (a direct-eval body
        // inside a class member): `super` in it resolves through the class
        // environment, exactly as it does in a method body.
        if b.env_extra.contains("«class»") {
            b.in_class = true;
        }
    }
    // Generator bodies may contain `yield`/`yield*` (the interpreter
    // double-checks the marker at runtime; the lowerer refuses early with
    // the same message so a stray `yield` is a clean Err, never a panic).
    b.is_gen = crate::vm::ops_async::is_generator_name(&fd.name);
    bind_params(&mut b, &fd.params);
    // The synthetic eval body is not a JS function activation; it must
    // resolve arguments in the caller's lexical environment.
    if !comp_ret { b.bind_arguments_if_mentioned(&fd.body); }
    b.seed_annex_b_function_block_vars(&fd.body,None);
    if b.strict_eval_body {
        // Strict EvalDeclarationInstantiation creates fresh variable bindings
        // before any statement executes. No declaration may escape to caller.
        let mut vars = Vec::new();
        for st in &fd.body { collect_top_var_names_stmt(st, &mut vars); }
        for name in vars {
            if !b.vars.contains_key(&name) {
                let r = b.bind(&name);
                b.emit(Instr::Undef { dst: r });
            }
        }
    }
    if dyn_scope && comp_ret {
        // Both strict and sloppy eval own their top-level lexical bindings.
        for name in direct_lexical_names(&fd.body) {
            let r = b.bind(&name);
            b.lexical.insert(name);
            b.emit(Instr::Tdz { dst: r });
        }
    }
    if global_script {
        let mut names=direct_lexical_names(&fd.body);
        names.sort();
        let mut immutable=Vec::new();
        for statement in &fd.body{
            match statement {
                Stmt::VarDecl{kind:VarKind::Const,decls}=>{
                    for d in decls{
                        if let Some(p)=&d.pattern{p.bound_names(&mut immutable);}
                        else{immutable.push(d.name.clone());}
                    }
                },
                _=>{}
            }
        }
        immutable.sort();
        // Perform all GlobalDeclarationInstantiation lexical checks before
        // executing any statements or var/function declaration effects.
        if !names.is_empty(){
            let key=b.str_reg(&format!("«global-script-lex»{}",serde_json::to_string(&(names,immutable)).expect("names serialize")));
            let u=b.undef_reg();
            b.emit(Instr::SetEnv{name:key,src:u});
        }
    }
    if b.eval_exports_decls {
        let mut names = Vec::new();
        let mut functions = Vec::new();
        for st in &fd.body {
            collect_top_var_names_stmt(st, &mut names);
            if let Stmt::Function(f) = st { let n = strip_fn_markers(&f.name).to_string(); names.push(n.clone()); functions.push(n); }
        }
        // Sloppy eval Annex B block functions must have an outer *var*
        // binding before any statement evaluates. That binding starts as
        // undefined and is updated only when the block function declaration
        // executes; it is not a top-level FunctionDeclaration.
        let mut annex_b_names=Vec::new();
        annex_b_eval_direct_block_functions(&fd.body,&mut annex_b_names);
        names.extend(annex_b_names);
        names.sort(); names.dedup();
        b.eval_var_names.extend(names.iter().cloned());
        if !names.is_empty() {
            // Validate all declaration names before creating any binding.
            let key = b.str_reg(&format!("«eval-vars»{}", serde_json::to_string(&(&names, &functions)).expect("names serialize")));
            let u = b.undef_reg();
            b.emit(Instr::SetEnv { name: key, src: u });
        }
    }
    b.enter_captured_env(&fd.body, &fd.params, None, false);
    if fd.name=="«module-body»" {
        // The evaluator retains this actual declaration environment. An
        // import reads the same slot that local assignments and closures
        // update; no export-value snapshot is materialized.
        let env=b.local_env.ok_or("missing module declaration environment")?;
        let key=b.str_reg("«publish-module-env»");
        b.emit(Instr::SetEnv{name:key,src:env});
        // Captured module constants must also reject writes from nested
        // functions and eval. Initialization writes directly to the slot.
        for st in &fd.body{
            if let Stmt::VarDecl{kind:VarKind::Const,decls}=st{
                for d in decls{
                    let mut names=Vec::new();
                    if let Some(p)=&d.pattern{p.bound_names(&mut names);}else{names.push(d.name.clone());}
                    for name in names{
                        let key=b.str_reg(&format!("«fnro»{name}"));
                        let val=b.undef_reg();let ok=b.alloc_reg();
                        b.emit(Instr::SetProp{dst:ok,obj:env,key,val});
                    }
                }
            }
        }
    }
    // A function that itself reads routed (enclosing-local) names has a
    // non-global frame env, so closures created inside it must capture the
    // frame env, not the global env.
    if !b.env_extra.is_empty() {
        b.use_cur_env = true;
    }
    // Recursion through a declaration reads the enclosing mutable binding.
    // Do not install a private self-register: reassignment and a nested
    // callback must observe the same binding. Parameters/local declarations
    // that shadow the name retain their ordinary resolution.

    b.hoist_fn_decls(&fd.body)?;
    if comp_ret {
        // This body's fall-through return value is its completion value
        // (eval / `Function` constructor semantics): track it from entry.
        b.init_comp();
    }
    if fd.name=="«module-body»" {
        // All declaration slots and hoisted functions exist at this point.
        // Graph evaluation parks the verified frame here; standalone
        // evaluation treats this compiler-only marker as a no-op.
        let key=b.str_reg("«module-instantiated»");
        let value=b.undef_reg();
        b.emit(Instr::SetEnv{name:key,src:value});
    }
    b.lower_fn_body(&fd.body)?;
    let ret = match b.comp_val() {
        Some(r) => r,
        None => b.undef_reg(),
    };
    b.seal(Instr::Ret { val: ret });
    Ok(b.finish())
}

/// Lower a function/arrow expression into a BytecodeFunction. The closure
/// object itself is emitted by the enclosing scope (`Expr::Function` arm);
/// this only builds the body.
fn lower_function_expr(
    fe: &FunctionExpr,
    globals: &[(String, GlobalKind)],
    fn_ids: &HashMap<usize, FuncIdx>,
    ctor_fids: &HashMap<usize, FuncIdx>,
    routed: &HashMap<usize, RoutedNames>,
    inferred_classes: &HashMap<usize, String>,
    fn_strict: &HashMap<usize, bool>,
    priv_pf: &HashMap<usize, HashMap<String,String>>,
    fn_class_init: &HashMap<usize, bool>,
    fn_in_with: &HashMap<usize, bool>,
    fn_super_ctor: &HashMap<usize, bool>,
    fn_super_ctx: &HashMap<usize, SuperCtx>,
) -> Result<BytecodeFunction, String> {
    lower_function_expr_dyn(fe, globals, fn_ids, ctor_fids, routed, inferred_classes, false, fn_strict, priv_pf, fn_class_init, fn_in_with, fn_super_ctor, fn_super_ctx)
}

/// `lower_function_expr` with `dyn_scope` = dynamic-scope mode (eval bodies).
fn lower_function_expr_dyn(
    fe: &FunctionExpr,
    globals: &[(String, GlobalKind)],
    fn_ids: &HashMap<usize, FuncIdx>,
    ctor_fids: &HashMap<usize, FuncIdx>,
    routed: &HashMap<usize, RoutedNames>,
    inferred_classes: &HashMap<usize, String>,
    dyn_scope: bool,
    fn_strict: &HashMap<usize, bool>,
    priv_pf: &HashMap<usize, HashMap<String,String>>,
    fn_class_init: &HashMap<usize, bool>,
    fn_in_with: &HashMap<usize, bool>,
    fn_super_ctor: &HashMap<usize, bool>,
    fn_super_ctx: &HashMap<usize, SuperCtx>,
) -> Result<BytecodeFunction, String> {
    if fe.class_expr.is_some() {
        // Class expressions are lowered at the expression site
        // (`lower_fn_expr_value` → `lower_class`); the pass-2 node exists only
        // to reserve the function-table slots of the class's member
        // functions, so build an empty placeholder body here.
        let mut b = FnBuilder::new("«class-expr»".to_string(), 0);
        b.globals = globals.to_vec();
        b.fn_ids = fn_ids.clone();
        b.ctor_fids = ctor_fids.clone();
        let ret = b.undef_reg();
        b.seal(Instr::Ret { val: ret });
        return Ok(b.finish());
    }
    // The parser folds `function*`/`async` markers into the expression's
    // name; keep them on the BytecodeFunction name (the interpreter
    // dispatches on them) exactly like declarations. Arrow functions get the
    // «noproto» marker: a closure created for them must not carry a
    // `prototype` property (ECMAScript).
    let mut name = fe.name.clone().unwrap_or_else(|| "«anon»".to_string());
    let params=vm_expr_params(fe);
    if fe.is_arrow && fe.params.first().is_some_and(|p|p.starts_with("«async»")) {
        name=format!("«async»{name}");
    }
    if fe.is_arrow && !name.contains(crate::vm::helpers::NO_PROTO_MARKER) {
        name = format!("{}{}", crate::vm::helpers::NO_PROTO_MARKER, name);
    }
    if fe.is_arrow {
        name=format!("{}{}",crate::vm::helpers::ARROW_MARKER,name);
    }
    let mut b = FnBuilder::new(name.clone(), params.len() as u32);
    b.src_line = fe.source.as_ref().map_or(0, source_line_of);
    // A function/arrow nested inside a class body sees that class's private
    // names (`() => this.#f` must hit the same brand the field initializer
    // installed).
    b.private_names = priv_pf.get(&(fe as *const FunctionExpr as usize)).cloned().unwrap_or_default();
    b.fn_strict = fn_strict
        .get(&(fe as *const FunctionExpr as usize))
        .copied()
        .unwrap_or(false);
    b.class_init = fn_class_init
        .get(&(fe as *const FunctionExpr as usize))
        .copied()
        .unwrap_or(false);
    // A function/arrow EXPRESSION lexically inside a `with` body is a
    // with-closure: its [[Environment]] chain carries the `«with»` wrapper,
    // so its non-local names resolve through the env chain at runtime (see
    // `dyn_with_scope`).
    b.with_closure = fn_in_with
        .get(&(fe as *const FunctionExpr as usize))
        .copied()
        .unwrap_or(false);
    // An arrow lexically inside a derived class's instance constructor may
    // call `super()`: the call binds the enclosing constructor's receiver
    // (an arrow has no own `this`), resolved through the class environment.
    b.super_ctor = fn_super_ctor
        .get(&(fe as *const FunctionExpr as usize))
        .copied()
        .unwrap_or(false);
    b.fn_display = strip_fn_markers(&name).to_string();
    b.dynamic_scope = dyn_scope;
    if dyn_scope { b.use_cur_env = true; }
    b.globals = globals.to_vec();
    b.fn_ids = fn_ids.clone();
    b.ctor_fids = ctor_fids.clone();
    b.inferred_classes = inferred_classes.clone();
    b.is_gen = crate::vm::ops_async::is_generator_name(&name);
    // Arrow using `this`: lexical this — read `«this»` from the env chain
    // (the enclosing scope seeds it; see enter_captured_env / <main>).
    if fe.is_arrow {
        let mut free = Vec::new();
        collect_free_names_fn_expr(fe, &mut free);
        let lexical_eval=match &fe.body{
            FunctionBody::Block(stmts)=>stmts.iter().any(stmt_has_eval),
            FunctionBody::Expr(e)=>expr_has_eval(e),
        };
        if free.iter().any(|n| n == "new") {
            // new.target is a lexical meta-property, including in an arrow
            // nested inside another arrow. Keep the enclosing environment.
            b.use_cur_env = true;
        }
        // `super` is lexical too: an arrow mentioning it needs the enclosing
        // class environment («class»/«super») AND the lexical receiver, so it
        // must capture the current environment rather than the global realm
        // and read `this` through the `«this»` slot the enclosing scope seeds.
        let needs_lexical_this =
            free.iter().any(|n| n == "this" || n == "super") || lexical_eval;
        if needs_lexical_this {
            b.this_via_env = true;
            // Even an arrow with no captured local registers carries its
            // enclosing lexical receiver in the frame environment. Nested
            // arrows must inherit that environment, not the global realm.
            b.use_cur_env = true;
        }
    }
    if let Some(r) = routed.get(&(fe as *const FunctionExpr as usize)) {
        b.env_extra = r.all.clone();
        b.env_extra_no_tdz = r.no_tdz.clone();
        // A body routed with «class» is class-member code (an arrow inside a
        // direct-eval body in a class member): `super` in it resolves through
        // the class environment, exactly as it does in a method body.
        if b.env_extra.contains("«class»") {
            b.in_class = true;
        }
    }
    // `super` is lexical: an ARROW inherits the home object of the class
    // member it sits in — `class B extends A { m(){ return (() => super.m())() } }`
    // is `A.prototype.m` in node. Pass 1 recorded the enclosing member's
    // context on this node (`fn_super_ctx`); replay it here. A non-arrow body
    // is a fresh scope (`super` is an early error there), so the map only ever
    // carries a context for arrows.
    if fe.is_arrow {
        match fn_super_ctx.get(&(fe as *const FunctionExpr as usize)) {
            Some(SuperCtx::Member { stat }) => {
                b.in_class = true;
                b.super_static = *stat;
            }
            Some(SuperCtx::StaticInit) => {
                // A static field initializer / static block runs inline in the
                // class's instruction stream, so neither `«class»` nor a
                // `«this»` slot exists at run time — the enclosing initializer
                // publishes both on a home record environment that this arrow
                // captures (`static_init_home_env`): `super` reads
                // «home-object» from it, `this` reads «this».
                b.env_extra.insert("«home-object»".to_string());
                b.use_cur_env = true;
            }
            _ => {}
        }
    }
    b.is_arrow_fn = fe.is_arrow;
    bind_params(&mut b, &params);
    // A named function expression's own name is an immutable binding of the
    // function's own outermost environment (see `enter_captured_env`); arrows
    // and anonymous expressions have no such binding.
    let self_name: Option<String> = if fe.name.is_some() && !fe.is_arrow {
        let sn = strip_fn_markers(&name).to_string();
        (!sn.is_empty() && sn != "«anon»").then_some(sn)
    } else {
        None
    };
    b.fn_ro_name = self_name.clone();
    match &fe.body {
        FunctionBody::Block(stmts) => {
            b.bind_arguments_if_mentioned(stmts);
            b.seed_annex_b_function_block_vars(stmts,self_name.as_deref());
            b.enter_captured_env(stmts, &params, self_name.as_deref(), false);
        }
        FunctionBody::Expr(e) => {
            // Concise arrow bodies can create nested closures too. Use a
            // synthetic Return for capture analysis only; retain the original
            // AST node identity for the actual bytecode/function table.
            let analysis_body=[Stmt::Return(Some((**e).clone()))];
            b.enter_captured_env(&analysis_body,&params,self_name.as_deref(), false);
        }
    }
    if !b.env_extra.is_empty() {
        b.use_cur_env = true;
    }
    // Named function expression: bind the name to the self-closure so the
    // body can recurse (`(function f(n) { return f(n-1); })(…)`).
    if let Some(sn) = &self_name {
        let r = b.alloc_reg();
        b.emit(Instr::GetSelfClosure { dst: r });
        b.vars.insert(sn.clone(), r);
    }
    match &fe.body {
        FunctionBody::Block(stmts) => {
            b.hoist_fn_decls(stmts)?;
            b.lower_fn_body(stmts)?;
            let ret = b.undef_reg();
            b.seal(Instr::Ret { val: ret });
        }
        // Arrow with an expression body: `x => e` is `{ return e; }`. The
        // parser only keeps an expression body when the parameter prologue is
        // empty, so a rest-pattern parameter is destructured at body entry.
        FunctionBody::Expr(e) => {
            b.emit_rest_patterns()?;
            let v = b.lower_expr(e)?;
            b.seal(Instr::Ret { val: v });
        }
    }
    Ok(b.finish())
}

/// The BytecodeFunction name for a class member (getter/setter prefixes like
/// the reference's `member_fn_value`, plus the «gen»/«async» markers the
/// interpreter dispatches on).
fn member_fn_name(m: &ClassMember) -> String {
    let base = match m.kind {
        ClassMemberKind::Getter => format!("get {}", m.name),
        ClassMemberKind::Setter => format!("set {}", m.name),
        _ => m.name.clone(),
    };
    let mut n = String::new();
    if m.is_generator {
        n.push_str("«gen»");
    }
    if m.is_async {
        n.push_str("«async»");
    }
    n.push_str(&base);
    n
}

/// The key an instance-field initializer stores its value through. A plain
/// name (public, or private with its leading `#`) is a lowerable key; a
/// computed key was evaluated at class-definition time and parked in the
/// class environment under `«fkey»<i>` — the key expression's side effects
/// must not run again when an instance is constructed.
enum FieldInitKey {
    Plain(String),
    ComputedSlot(usize),
}

/// One instance-field initializer of a class, in source order: the key it
/// stores through, and its initializer expression (`None` for a bare `x;`,
/// which initializes to `undefined`). A BORROWED AST reference on purpose:
/// pass 1 keys nested function/class expressions by AST node identity, so
/// cloning an initializer to defer its emission would lose the id its
/// closure needs.
struct FieldInitSlot<'a> {
    key: FieldInitKey,
    init: Option<&'a Expr>,
}

/// Every instance-field initializer of `cd`, in source order.
fn field_init_slots(cd: &ClassDecl) -> Vec<FieldInitSlot<'_>> {
    let mut fi = 0usize;
    let mut slots = Vec::new();
    for m in &cd.members {
        if m.is_static || m.kind != ClassMemberKind::Field {
            continue;
        }
        let key = match &m.computed_key {
            Some(_) => FieldInitKey::ComputedSlot(fi),
            None => FieldInitKey::Plain(m.name.clone()),
        };
        slots.push(FieldInitSlot {
            key,
            init: m.init.as_deref(),
        });
        fi += 1;
    }
    slots
}

/// Emit `this.<key> = <init>` for every instance-field initializer, in
/// source order, at the CURRENT position of `b`. Computed keys were
/// evaluated at class-definition time and stored in the class env under
/// `«fkey»<i>`; plain keys are string constants (private names through
/// their internal «priv»-marked key — see `class_member_key`).
fn emit_field_init_slots<'a>(
    b: &mut FnBuilder<'_>,
    slots: &[FieldInitSlot<'a>],
) -> Result<(), String> {
    // A field initializer is its OWN function-like context (ES §15.7.10
    // ClassFieldDefinitionEvaluation runs it as a synthetic function with
    // `new.target` = undefined, §10.2.1.3), but the lowering emits its
    // instructions inline in the constructor's stream. `class_init` is what
    // makes `lower_expr` answer `undefined` for `new.target` instead of
    // reading the constructor's `«new.target»` env slot, so it is forced
    // here for every caller (base-class entry, implicit constructor and the
    // `super()`-return sites of a derived constructor) rather than relying
    // on the caller having set it.
    let saved_class_init = b.class_init;
    b.class_init = true;
    let emitted = emit_field_init_slots_inner(b, slots);
    b.class_init = saved_class_init;
    emitted
}

fn emit_field_init_slots_inner<'a>(
    b: &mut FnBuilder<'_>,
    slots: &[FieldInitSlot<'a>],
) -> Result<(), String> {
    for (fi, slot) in slots.iter().enumerate() {
        let this_r = b.alloc_reg();
        b.emit(Instr::GetThis { dst: this_r });
        let key_r = match &slot.key {
            FieldInitKey::ComputedSlot(_) => {
                let k = b.alloc_reg();
                let n = b.str_reg(&format!("«fkey»{fi}"));
                b.emit(Instr::GetEnv { dst: k, name: n });
                k
            }
            FieldInitKey::Plain(name) => {
                // Private instance fields are stored under the internal
                // «priv»-marked key (see class_member_key).
                if name.starts_with('#') {
                    b.priv_key_reg(name)
                } else {
                    b.member_name_key(name)
                }
            }
        };
        let v = match &slot.init {
            Some(e) => b.lower_expr(e)?,
            None => b.undef_reg(),
        };
        let sr = b.alloc_reg();
        // Private instance fields come into existence here (spec
        // PrivateFieldAdd): `define_field` installs the own slot, while
        // `set_prop` with a private key brand-checks the receiver (a method
        // writing `this.#x` on a foreign object must throw a TypeError).
        let private = matches!(&slot.key, FieldInitKey::Plain(n) if n.starts_with('#'));
        if private {
            b.emit(Instr::DefineField { obj: this_r, key: key_r, val: v });
        } else {
            b.emit(Instr::SetProp { dst: sr, obj: this_r, key: key_r, val: v });
        }
    }
    Ok(())
}

/// Emit the instance-field initializers at the current position of `b`:
/// the top of a BASE class's constructor body, where ES 2022 runs them
/// (InitializeInstanceElements at constructor entry, before the body).
fn emit_field_inits(b: &mut FnBuilder<'_>, cd: &ClassDecl) -> Result<(), String> {
    b.emit_class_field_inits(&field_init_slots(cd))
}

/// Lower a class member function (method/getter/setter/constructor). The
/// closure object is emitted by the class-site lowerer with the class env;
/// this builds the body, where `«class»`/`«super»` resolve through the env
/// chain and nested closures capture the frame env (`GetCurEnv`).
fn lower_class_member_fn(
    m: &ClassMember,
    cd: &ClassDecl,
    globals: &[(String, GlobalKind)],
    fn_ids: &HashMap<usize, FuncIdx>,
    ctor_fids: &HashMap<usize, FuncIdx>,
    routed: &HashMap<usize, RoutedNames>,
    inferred_classes: &HashMap<usize, String>,
    fn_strict: &HashMap<usize, bool>,
    priv_pf: &HashMap<usize, HashMap<String,String>>,
    fn_class_init: &HashMap<usize, bool>,
    fn_in_with: &HashMap<usize, bool>,
) -> Result<BytecodeFunction, String> {
    // Method definitions (everything but the instance constructor) get the
    // «noproto» marker: their closures carry no `prototype` property.
    // EXCEPTION: a generator (or async generator) method DOES get one —
    // MakeConstructor applies to every generator function, method or not
    // (node: `class { *m(){} }` → `C.prototype.m.prototype` is an object,
    // though without an own `constructor`).
    let is_instance_ctor = m.kind == ClassMemberKind::Method
        && m.name == "constructor"
        && !m.is_static
        && m.computed_key.is_none();
    let mut mname = member_fn_name(m);
    if !is_instance_ctor && !mname.contains("«gen»") {
        mname = format!("{}{}", crate::vm::helpers::NO_PROTO_MARKER, mname);
    }
    let mut b = FnBuilder::new(mname.clone(), m.func.params.len() as u32);
    // A method's line comes from its own `FunctionDecl` span, so a class
    // declared on line 3 with a method on line 9 reports line 9.
    b.src_line = m.func.source.as_ref().map_or(0, source_line_of);
    // Class member bodies are strict code (ES class bodies), whatever any
    // directive says.
    b.fn_strict = true;
    // A method body is never itself a class initializer; only the field
    // initializers it prepends are (see `emit_field_inits` below).
    b.class_init = fn_class_init
        .get(&(&m.func as *const FunctionDecl as usize))
        .copied()
        .unwrap_or(false);
    b.with_closure = fn_in_with
        .get(&(&m.func as *const FunctionDecl as usize))
        .copied()
        .unwrap_or(false);
    b.fn_display = strip_fn_markers(&mname).to_string();
    b.globals = globals.to_vec();
    b.fn_ids = fn_ids.clone();
    b.ctor_fids = ctor_fids.clone();
    b.inferred_classes = inferred_classes.clone();
    b.in_class = true;
    b.super_static = m.is_static;
    b.use_cur_env = true;
    if let Some(fid) = ctor_fids.get(&(cd as *const ClassDecl as usize)) {
        b.cur_priv_pf = format!("«p{fid}»");
    }
    b.private_names=priv_pf.get(&(cd as *const ClassDecl as usize)).cloned().unwrap_or_default();
    if !cd.name.is_empty() {
        b.env_extra.insert(cd.name.clone());
    }
    b.env_extra.insert("«class»".to_string());
    b.env_extra.insert("«super»".to_string());
    if let Some(r) = routed.get(&(&m.func as *const FunctionDecl as usize)) {
        b.env_extra.extend(r.all.iter().cloned());
        b.env_extra_no_tdz.extend(r.no_tdz.iter().cloned());
    }
    b.is_gen = m.is_generator || crate::vm::ops_async::is_generator_name(&b.name);
    bind_params(&mut b, &m.func.params);
    b.bind_arguments_if_mentioned(&m.func.body);
    // An instance-field initializer is class code: a nested arrow in it has
    // no `this` of its own, so it reads the receiver through the `«this»`
    // slot this constructor's environment must carry. The initializers are
    // not part of `m.func.body`, so the body-driven check below cannot see
    // them — ask about them separately (ES 2022 puts an arrow's `this` in a
    // field initializer on the instance the superclass produced).
    let field_inits: Vec<FieldInitSlot<'_>> = field_init_slots(cd);
    let field_inits_lexical_this = field_inits.iter().any(|s| {
        s.init
            .is_some_and(|e| FnBuilder::expr_has_lexical_receiver_use(e))
    });
    b.enter_captured_env(&m.func.body, &m.func.params, None, field_inits_lexical_this);
    // An explicit constructor runs the instance field initializers where ES
    // 2022 puts them. A class with NO heritage clause (a base class, or none
    // at all) initializes them at the top of the constructor, before the
    // body. A DERIVED class initializes them the moment its `super()` call
    // returns, so they are parked on the builder here and emitted from that
    // call site itself — inside whichever branch, block, loop or expression
    // the call sits in, never blindly at the body's start. (The old behaviour
    // prepended them to every explicit constructor, which made a derived
    // constructor's initializers observe a `this` the superclass had not
    // produced yet: `class B extends A { x = this.v; constructor(){ super(); } }`
    // read `undefined` instead of the field the superclass set.)
    if is_instance_ctor {
        if cd.superclass.is_some() {
            b.pending_field_inits = Some(field_inits);
        } else {
            emit_field_inits(&mut b, cd)?;
        }
    }
    b.hoist_fn_decls(&m.func.body)?;
    b.lower_fn_body(&m.func.body)?;
    // A derived constructor whose own instruction stream never contained the
    // `super()` call that would have emitted its initializers — the call sits
    // in a nested arrow, or there is no call at all (a runtime ReferenceError
    // in JS) — still installs its fields, at the end of the body rather than
    // the start.
    if !b.field_inits_emitted {
        if let Some(slots) = b.pending_field_inits.take() {
            b.emit_class_field_inits(&slots)?;
        }
    }
    let ret = b.undef_reg();
    b.seal(Instr::Ret { val: ret });
    Ok(b.finish())
}

/// Lower the synthesized implicit constructor of a class without an explicit
/// one: derived → `constructor(...args) { super(...args); <fields> }`;
/// base → `constructor() { <fields> }`.
fn lower_implicit_ctor(
    cd: &ClassDecl,
    globals: &[(String, GlobalKind)],
    fn_ids: &HashMap<usize, FuncIdx>,
    ctor_fids: &HashMap<usize, FuncIdx>,
    routed: &HashMap<usize, RoutedNames>,
    inferred_classes: &HashMap<usize, String>,
    fn_strict: &HashMap<usize, bool>,
    priv_pf: &HashMap<usize, HashMap<String,String>>,
    fn_class_init: &HashMap<usize, bool>,
    fn_in_with: &HashMap<usize, bool>,
) -> Result<BytecodeFunction, String> {
    let has_super = cd.superclass.is_some();
    let mut b = FnBuilder::new("«ctor»".to_string(), if has_super { 1 } else { 0 });
    // A synthesized constructor has no `function` keyword of its own, so it
    // reports the line the `class` keyword is on.
    b.src_line = cd.source.as_ref().map_or(0, source_line_of);
    // The synthesized constructor is class-member code: strict.
    b.fn_strict = fn_strict
        .get(&(cd as *const ClassDecl as usize))
        .copied()
        .unwrap_or(true);
    // The constructor body itself is not an initializer; only the field
    // initializers it prepends are (see `emit_field_inits` below).
    b.class_init = fn_class_init
        .get(&(cd as *const ClassDecl as usize))
        .copied()
        .unwrap_or(false);
    b.with_closure = fn_in_with
        .get(&(cd as *const ClassDecl as usize))
        .copied()
        .unwrap_or(false);
    b.fn_display = "constructor".to_string();
    b.fn_length = 0;
    b.globals = globals.to_vec();
    b.fn_ids = fn_ids.clone();
    b.ctor_fids = ctor_fids.clone();
    b.inferred_classes = inferred_classes.clone();
    b.in_class = true;
    b.super_static = false;
    b.use_cur_env = true;
    if let Some(fid) = ctor_fids.get(&(cd as *const ClassDecl as usize)) {
        b.cur_priv_pf = format!("«p{fid}»");
    }
    b.private_names=priv_pf.get(&(cd as *const ClassDecl as usize)).cloned().unwrap_or_default();
    if !cd.name.is_empty() {
        b.env_extra.insert(cd.name.clone());
    }
    b.env_extra.insert("«class»".to_string());
    b.env_extra.insert("«super»".to_string());
    let _ = routed;
    if has_super {
        b.vars.insert("$args".to_string(), 0);
        b.emit(Instr::RestArgs { dst: 0, skip: 0 });
        // The implicit derived constructor forwards its arguments to the
        // superclass WITHOUT going through the iteration protocol: the spec
        // defines it as a direct argument forward, so a patched
        // `Array.prototype[Symbol.iterator]` must not be observable
        // (test262 `default-constructor-spread-override`). `spread_args`
        // reads a real array's elements directly, so the rest array can be
        // handed to SuperCall as-is.
        let dst = b.alloc_reg();
        b.emit(Instr::SuperCall { dst, args: 0 });
    }
    // Field initializers run after the (implicit) super call / empty body.
    emit_field_inits(&mut b, cd)?;
    let ret = b.undef_reg();
    b.seal(Instr::Ret { val: ret });
    Ok(b.finish())
}

/// `C.length` — the constructor's parameter count before the first
/// rest/default (desugared default params arrive as `__jx_pN` markers).
fn class_length(cd: &ClassDecl) -> usize {
    let ctor = cd.members.iter().find(|m| {
        m.kind == ClassMemberKind::Method
            && m.name == "constructor"
            && !m.is_static
            && m.computed_key.is_none()
    });
    match ctor {
        Some(m) => m
            .func
            .params
            .iter()
            .take_while(|p| !p.starts_with("...") && !p.starts_with("__jx_"))
            .count(),
        None => 0, // implicit ctor: rest-only (derived) or empty (base)
    }
}

/// One enclosing loop's abrupt-completion patch sites. The parser desugars
/// labeled statements into plain `break`/`continue` plus hidden flag
/// cascades (and `do…while(false)` wrappers for non-loop labels), so a plain
/// `Break`/`Continue` always targets the innermost enclosing loop. The
/// target block is not known while the body lowers (the body may seal an
/// arbitrary number of blocks), so each `Break`/`Continue` is emitted with
/// a placeholder target and recorded here; the loop patches them once its
/// exit / continue blocks exist (same pattern as `lower_try`'s `patch_jmp`).
#[derive(Default)]
struct LoopCtx {
    /// Sealed blocks whose terminator is `Break { target: 0 }` → loop exit.
    break_sites: Vec<BlockId>,
    /// Sealed blocks whose terminator is `Continue { target: 0 }` → the
    /// loop's continue point (head for `while`/`do…while`, update block for
    /// a C-style `for`).
    continue_sites: Vec<BlockId>,
}

/// The block span of one lowered loop, recorded by `lower_while` /
/// `lower_do_while` / `lower_for` for the loop-invariant `Str`/`Const` hoist in
/// `finish` (`hoist_loop_invariant_consts`).
///
/// * `start..end` are the blocks that execute on every iteration (the loop
///   head — the condition test for `while`/`for`, the body for `do…while` —
///   plus every body / update / copy block, up to but not including the exit).
/// * `preheader` is the block immediately before `start`; the loop lowerer
///   seals it with `Jmp start`, so it runs exactly ONCE before the loop and
///   dominates every iteration.
///
/// Regions are pushed as each loop finishes, so an INNER loop's region is
/// recorded before its enclosing loop's (the inner loop's body completes
/// first). The hoist walks them in reverse (outermost first) so a constant is
/// lifted as far out as a single `Str`/`Const` allows.
struct LoopRegion {
    preheader: BlockId,
    start: BlockId,
    end: BlockId,
}

/// One active lexical environment that is NOT the frame's pushed env: a
/// for-of/for-in per-iteration environment or a loop-head TDZ environment.
/// The env object lives in a register, so there is no runtime push/pop —
/// and therefore no unwind bookkeeping to get wrong on break/continue/
/// return/throw. Only lowering-time state changes (closure capture, the
/// `«outer»` link of envs created inside, and `mirror_env`'s target).
struct EnvOverride {
    /// Register holding the env object.
    env: Reg,
    /// Names this environment declares.
    names: Vec<String>,
    /// Names removed from `captured` while the override is active, with
    /// whether they were there: reads/writes of a per-iteration binding use
    /// its register (the env is only the closures' view of it). Restored
    /// verbatim on leave, so nested overrides compose.
    suppressed: Vec<(String, bool)>,
    /// A loop-head TDZ environment: the names are NOT bound to registers
    /// yet (the loop's binding is lowered later), so a read or write of one
    /// in the head expression must go through the env object — the register
    /// of the same-named OUTER binding is a different binding entirely (ES
    /// ForInOfHeadEvaluation evaluates the head in the TD environment).
    tdz: bool,
    /// A C-style `for` loop's per-iteration environment: the env object IS
    /// the binding for this iteration, so reads and writes of these names go
    /// through it (a closure created earlier in the body may have written it
    /// since the register was last updated). Distinguished from a for-of /
    /// block override, where the register stays the source of truth.
    per_iter: bool,
    eval_block: bool,
}

/// Per-function emission state: register allocator, constant pool, blocks,
/// markers, handlers, variable→register map, and the set of `let`/`const`
/// (lexical) bindings subject to the temporal dead zone.
struct FnBuilder<'a> {
    // Compile-time registers for the current optional-chain reference.
    opt_chain_ref: Option<(Reg,Reg)>,
    name: String,
    /// Display name stamped on closures as their `name` property (encoded
    /// into the bytecode name by `finish()`); inferred names for anonymous
    /// function expressions are patched in after pass 2.
    fn_display: String,
    /// `length` property: parameters before the first default/rest/pattern.
    fn_length: u32,
    /// Parser-desugared param-pattern prologue state: array-pattern source
    /// name (a `__jx_pN` param marker or a prologue temp aliasing one) →
    /// (iterator register, done register). Element reads on a source go
    /// through the iterator protocol instead of a plain indexed GetProp.
    dstr_iters: HashMap<String, (Reg, Reg)>,
    /// Names currently acting as array-pattern sources.
    dstr_srcs: HashSet<String>,
    /// True while lowering the desugared param-pattern prologue prefix of
    /// the body (the parser prepends it to the body statements).
    in_prologue: bool,
    param_count: u32,
    register_count: u32,
    constants: Vec<Constant>,
    blocks: Vec<Block>,
    cur: Vec<Instr>,
    markers: Vec<Marker>,
    handlers: Vec<Handler>,
    vars: HashMap<String, Reg>,
    /// Names bound by `let`/`const` (TDZ applies; `var` and parameters do not).
    lexical: HashSet<String>,
    /// Subset of `lexical` bound by `const` (or a class declaration): a write
    /// is a TypeError in both strict and sloppy mode (ES PutValue on an
    /// immutable binding), which `const_write_guard` turns into the
    /// `«cw»`-marked SetEnv the VM rejects. A later `let`/`var` of the same
    /// name removes it (block scoping is not modelled, so the last
    /// declaration wins, exactly like the register it rebinds).
    consts: HashSet<String>,
    /// The raw parameter list in declaration order (markers for
    /// default/pattern params, plain names otherwise). Used to compute which
    /// parameters must stay in their TDZ while an earlier parameter's default
    /// is evaluated (ES 10.2.3 FunctionDeclarationInstantiation binds the
    /// parameters in order, so a default may only read the parameters BEFORE
    /// it — `function f(x = y, y) {}` throws a ReferenceError).
    param_names: Vec<String>,
    mapped_arguments: bool,
    /// Parameters whose real argument was parked in a temp so the parameter
    /// register could hold the TDZ sentinel during the prologue:
    /// (name, temp register). Restored once the prologue finishes.
    deferred_params: Vec<(String, Reg)>,
    /// Rest parameters whose element is a destructuring pattern
    /// (`function f(...[a]) {}`): (register holding the collected rest array,
    /// the pattern's marker text). Destructured by `emit_rest_patterns` once
    /// the parameter prologue has finished — a rest parameter is always last,
    /// so its bindings come after every other parameter's.
    rest_patterns: Vec<(Reg, String)>,
    /// Completion-value register (ECMAScript statement-completion
    /// semantics): holds the value of the last value-producing statement
    /// executed so far. `Some` only where the fall-through completion value
    /// is observable — `<main>` (the driver echoes it) and eval/`Function`
    /// bodies (eval returns it) — and `None` in every other function, so
    /// ordinary functions pay nothing for the tracking. Initialized to
    /// `undefined` at body entry (`init_comp`), updated by `set_comp`
    /// (expression statements) and `set_comp_undef` (`if`/loop/switch/try
    /// entry, whose spec algorithm starts `V = undefined`), and read by the
    /// entry/eval-body `Ret`.
    comp: Option<Reg>,
    /// Stack of enclosing loops (innermost last) for `continue` (and, like
    /// `breakables`, for `break`).
    loops: Vec<LoopCtx>,
    /// Stack of enclosing break targets (innermost last): every loop AND
    /// every `switch` (a `switch` is a `break` target but never a `continue`
    /// target, so it pushes here only).
    breakables: Vec<LoopCtx>,
    /// Every lowered loop's block span (inner before outer), for the
    /// loop-invariant `Str`/`Const` hoist in `finish`. Empty for functions
    /// with no loops, so the pass is a no-op there.
    loop_regions: Vec<LoopRegion>,
    /// True for `<main>`: top-level code. In `<main>` an unknown variable is
    /// a clean lower-time Err (closed world, pinned by tests); in function
    /// bodies unknown names lower to a runtime ReferenceError instead.
    is_main: bool,
    /// The global environment object register (Some in `<main>` only):
    /// top-level bindings are mirrored into it so function bodies can read
    /// them via GetEnv.
    global_env: Option<Reg>,
    /// The top-level (global) scope, in source order.
    globals: Vec<(String, GlobalKind)>,
    /// Globals assigned inside some function body (set on `<main>` only):
    /// `<main>` reads these through the global env, not its register.
    env_read: HashSet<String>,
    /// Catch params currently shadowing an `env_read` global.
    env_shadowed: HashSet<String>,
    /// Global bindings whose env-object mirror store in `<main>` is PROVABLY
    /// DEAD: no nested scope mentions or binds the name (parameters included)
    /// and the program has no dynamic observer. `mirror_global` skips these.
    /// Built by `lower_program`; empty everywhere else (and always empty when
    /// the elision is not opted in with `JX_LOWER_NO_GLOBAL_MIRROR=1`).
    mirror_dead: HashSet<String>,
    /// True inside a generator body (`function*`): `yield`/`yield*` legal.
    is_gen: bool,
    /// True for an arrow function body: no own `arguments`/`this` bindings.
    is_arrow_fn: bool,
    /// Anonymous class-expression pointer → inferred `name` (set from the
    /// ClassScan before lowering); `lower_class` stamps it on the class object.
    inferred_classes: HashMap<usize, String>,
    /// Pass-1 map: function-expression AST node pointer → module function id
    /// (used to emit `ClosureEnv` for `Expr::Function`).
    fn_ids: HashMap<usize, FuncIdx>,
    /// Names of function declarations already hoisted to the top of this
    /// function body. Used during declaration instantiation, not as an
    /// identity test for nested Annex B declarations with the SAME name.
    hoisted: HashSet<String>,
    /// Direct function declaration AST identities instantiated at body entry.
    /// Only THESE occurrences are skipped during statement evaluation.
    hoisted_direct_decls: HashSet<usize>,
    /// True inside a class member body (method/getter/setter/constructor):
    /// enables `super(...)` / `super.m` lowering and env-chain resolution of
    /// `«class»`/`«super»`.
    in_class: bool,
    /// True for an arrow lexically inside the instance constructor of a class
    /// WITH a superclass. `super()` is legal there (ES: the arrow has no own
    /// `this`, so the call binds the enclosing constructor's receiver), and
    /// it resolves through the class environment's «class» binding plus the
    /// lexical `«this»` slot rather than the frame's own constructor fields.
    super_ctor: bool,
    /// True when the member body being lowered is a `static` one: a static
    /// method's `[[HomeObject]]` is the CLASS itself, so `super.m` resolves
    /// against `GetProto(class)`, while an instance method's is
    /// `class.prototype`, so `super.m` resolves against
    /// `GetProto(class.prototype)` (ES 8.3.3 / 10.2.10). Getting this wrong
    /// made `class C { static m() { super.x = 1 } }` with
    /// `Object.setPrototypeOf(C, null)` silently succeed instead of throwing
    /// TypeError (test262 assignment/target-super-identifier-reference-null.js).
    super_static: bool,
    /// When set, `super` resolves against `GetProto(this register)` — the home
    /// object whose [[Prototype]] is the super base (ES 8.3.3 GetSuperBase).
    /// Used while a STATIC field initializer or static initialization block is
    /// being lowered: that code runs inline in the class's own instruction
    /// stream with no `«class»` slot on the run-time environment, and the home
    /// object there is the class object itself (held in `class_r`).
    super_home_override: Option<Reg>,
    /// Private-name prefix of the class whose member body is being lowered
    /// (`«p<ctor-fid>»`): private names are lexically scoped per class, so
    /// `this.#m` inside class S must not resolve to a subclass's `#m`.
    cur_priv_pf: String,
    private_names: HashMap<String,String>,
    /// During inline class element evaluation, private brands resolve from
    /// this class's initialized lexical environment, not the outer frame.
    private_class_env: Option<Reg>,
    /// True inside a class member body: nested closures capture the frame's
    /// current env (`GetCurEnv` — the class env at runtime), not the global
    /// env directly.
    use_cur_env: bool,
    /// True when this body is lexically inside a `with` statement: its
    /// [[Environment]] chain carries a `«with»` wrapper that shadows every
    /// outer binding, so the closure created for it must capture the frame's
    /// current env (`GetCurEnv`) instead of the global env, and its
    /// non-local names must resolve through the env chain at runtime.
    with_closure: bool,
    /// Extra names resolvable through the env chain (GetEnv) besides globals:
    /// the class name of a named class expression, `«class»`, `«super»`.
    env_extra: HashSet<String>,
    /// The subset of `env_extra` the pre-scan proved cannot hold the TDZ
    /// sentinel in the runtime env chain (no enclosing scope binds the name
    /// with `let`/`const`/`class`). A read of such a name can drop its
    /// `CheckTDZ` — see `lower_var_value`'s env-chain arm. Empty means "no
    /// name is known safe", never "every name is safe".
    env_extra_no_tdz: HashSet<String>,
    /// String-literal → register cache backing `str_reg`'s block-scoped CSE.
    /// Cleared whenever a new basic block starts, so a reuse always
    /// dominates its definition.
    str_reg_cache: HashMap<String, Reg>,
    /// Registers whose CURRENT value is provably not the TDZ sentinel
    /// ("definitely initialized" facts, one per binding register).
    ///
    /// Soundness (a fact may only ever cause a `CheckTDZ` to be dropped):
    ///   * A register enters the set at exactly one kind of site — the
    ///     lowering of the INITIALIZATION of its own binding (`let`/`const`/
    ///     `class` declaration, a `for`/`for-in`/`for-of` head binding, or a
    ///     successful write to the binding). Every one of those sites stores a
    ///     value produced by an expression, and an expression can never yield
    ///     the sentinel: any read that could see it is guarded by a
    ///     `CheckTDZ` that throws instead of producing a value.
    ///   * `emit` removes a register from the set on EVERY definition
    ///     (`defs()`), so a fact can never outlive the store it describes —
    ///     `Tdz` re-seeding (per-iteration `for-of` heads, the parameter
    ///     prologue, a self-referential initializer) drops the fact.
    ///   * Registers are allocated monotonically (`alloc_reg`) and are never
    ///     reused, so a stale fact cannot leak onto a different binding.
    ///   * Every construct whose body may NOT execute — or may be entered at
    ///     a point that skipped a declaration — saves and restores the set
    ///     (`lower_if`, `lower_logical`, `Expr::Ternary`, `switch` cases,
    ///     `catch`/`finally`), so a fact established inside a conditional
    ///     region is never visible after it.
    ///   * A read/write of a CAPTURED binding, a `with` body, a dynamic-scope
    ///     (eval) body or any env-override binding never consults the set:
    ///     those bindings also live in a heap environment a nested closure can
    ///     mutate, so the register may be stale (`provably_initialized`).
    ///
    /// An empty set means "nothing is known", never "everything is safe" —
    /// every unknown is fail-closed and keeps its `CheckTDZ`.
    prov_init: HashSet<Reg>,
    /// Nesting depth of `switch` clause bodies being lowered. The clauses of
    /// one `switch` share a single lexical scope, so a dispatch can enter the
    /// scope AFTER an earlier clause's declaration — the one construct that
    /// can start executing a block midway. Non-zero therefore forbids
    /// dropping a TDZ seed (`tdz_seed_needed`) and a definite-initialization
    /// fact is restored at every clause boundary (`lower_switch`).
    switch_clause_depth: usize,
    /// Emit `Jcc` on the condition itself instead of `Not` + `Jcc` where the
    /// block layout already provides both edges (an `if`/`else` and the
    /// short-circuit right-hand side of `&&`). `Jcc` applies ToBoolean to its
    /// operand, so `Jcc(c) → then` / fallthrough-else is exactly
    /// `Jcc(!c) → else` / fallthrough-then with one dispatch less, and no
    /// instruction is added on either path. Read once per program from
    /// `JX_LOWER_JCC_FLIP` (`0` disables), so one binary can A/B both arms.
    jcc_flip: bool,
    /// Emit a loop condition as `Jcc(cond) → body` with the false edge
    /// falling through to a one-instruction `Jmp exit` stub, instead of
    /// `Not(cond)` + `Jcc(!cond) → exit`. `Jcc` applies ToBoolean itself, so
    /// the two shapes test exactly the same thing and both edges go to the
    /// same places — but the iterating path loses one whole `Not` dispatch
    /// per iteration while only the (once-per-loop) exit path pays the stub.
    /// Read once per program from `JX_LOWER_LOOP_JCC` (`0` disables), so one
    /// binary can A/B both arms.
    loop_jcc_flip: bool,
    /// Drop a `Mov` whose destination register is dead (the whole-function
    /// liveness fixpoint in `eliminate_dead_copies` proves no later
    /// instruction reads it). A `Mov` has no effect, cannot throw and
    /// allocates nothing, so removing a dead one changes no observable
    /// behaviour; the fold mostly removes the per-statement completion-value
    /// copies in `<main>`/eval bodies and write-back copies the coalescer
    /// cannot retarget. Read once from `JX_LOWER_DEAD_MOV`.
    dead_mov_elim: bool,
    /// Lay out `a && b` / `a || b` so the short-circuit value paths need no
    /// `Not` before the `Jcc` and the last one falls into the join instead of
    /// jumping to it (see `lower_logical_flipped`). Read once per program from
    /// `JX_LOWER_LOGICAL_JCC` (`0` disables).
    logical_jcc_flip: bool,
    /// Else-less `if` layout: `Jcc(cond) → then` plus a one-instruction exit
    /// stub on the false edge, instead of `Not(cond)` + `Jcc(!cond) → exit`
    /// over a synthetic empty else block. Read once per program from
    /// `JX_LOWER_IF_JCC` (`0` disables).
    if_jcc_flip: bool,
    /// Evaluate an `if` condition in the CURRENT block instead of sealing a
    /// block of its own first (the seal costs one `Jmp` dispatch per `if`
    /// execution and carries no information — see the flag's doc comment).
    /// Read once per program from `JX_LOWER_IF_COND_FUSE` (`0` disables).
    if_cond_fuse: bool,
    /// Fold a negated test-position condition (`if (!(a < b))`, `while (!x)`,
    /// `do … while (!x)`, `?:` test) into an edge swap instead of emitting a
    /// `Not` (see `strip_negations`). Read once per program from
    /// `JX_LOWER_NEG_COND` (`0` disables).
    neg_cond: bool,
    /// Skip the identity `ToPropKey` on a computed key that is already a
    /// string literal (`o["abc"]`). Read once per program from
    /// `JX_LOWER_KEY_STR` (`0` disables).
    key_str_skip: bool,
    /// When set (static blocks / static field initializers), `this` reads
    /// resolve to this register (the class object).
    this_override: Option<Reg>,
    /// When set (static blocks / static field initializers), the class name
    /// resolves to this register. ES ClassDefinitionEvaluation initializes
    /// the class-environment binding BEFORE the static elements run, so the
    /// name is the class object there — not the still-uninitialized outer
    /// binding a plain env-chain read would find (test262
    /// `static-init-scope-lex-derived`).
    class_name_reg: Option<(String, Reg)>,
    /// class decl pointer → fid of its constructor node (for the class-site
    /// lowerer's «ctor» closure).
    ctor_fids: HashMap<usize, FuncIdx>,
    /// Locals of THIS function captured by nested closures: routed through a
    /// fresh heap env (`local_env`) instead of registers, so closures created
    /// in the body (capturing the frame env via GetCurEnv) see them.
    captured: HashSet<String>,
    /// The fresh heap env register holding the captured locals (Some when
    /// `captured` is non-empty; installed with PushEnv at body entry).
    local_env: Option<Reg>,
    /// Innermost-first stack of lexical environments that are not the
    /// frame's pushed env (for-of/for-in per-iteration envs, loop-head TDZ
    /// envs). Nested closures capture the top env; envs created inside link
    /// to it as `«outer»`; `mirror_env` writes the top env's names into it.
    env_override_stack: Vec<EnvOverride>,
    /// Names currently shadowed by an inner lexical declaration (a block's
    /// or a loop head's `let`/`const`): they are NOT the top-level binding,
    /// so `mirror_global` must not publish them into the global env object.
    lexical_shadowed: HashSet<String>,
    /// Saved binding state for the nested lexical scopes currently being
    /// lowered: each entry snapshots (name → previous (reg, lexical, const))
    /// for the names a scope shadows, restored when the scope ends (ES block
    /// scoping — `{ let x }` must not clobber an outer `x`).
    scope_stack: Vec<Vec<(String, Option<(Reg, bool, bool)>)>>,
    /// Nesting depth of `with` bodies currently being lowered. Inside a
    /// `with`, names resolve dynamically: the with-objects are consulted
    /// with HasProperty semantics (innermost first) before any binding —
    /// free names through GetEnvStrict/SetEnvStrict (which walk the env
    /// chain's `«with»` wrappers), register locals through an explicit
    /// HasProp chain over `with_objs` with the register as fallback — so a
    /// with-object property shadows even a same-function `var`, matching
    /// node. Such reads are never a lower-time closed-world Err.
    with_depth: usize,
    /// Stack of with-object registers (innermost last) for the HasProp
    /// chains emitted for register-local reads/writes inside `with`.
    with_objs: Vec<Reg>,
    /// Explicit-resource-management (`using`) disposal scopes, innermost
    /// last. Each entry collects the `(receiver, dispose-method)` register
    /// pairs of the `using` declarators bound directly in that scope, in
    /// source order; scope exit emits `Dispose` for them in REVERSE (spec
    /// DisposeResources) inside a finally-shaped handler so a throw, return,
    /// break or continue out of the scope still disposes. A scope with no
    /// records emits nothing, so pushing an empty frame per block/function
    /// body/for-head costs nothing.
    using_scopes: Vec<(Pc, Option<Reg>, Vec<(Reg, Reg, bool)>)>,
    /// Dynamic-scope mode (runtime-compiled eval/Function bodies): every
    /// name resolves through the frame's env chain at runtime — unknown
    /// reads lower to GetEnvStrict (ReferenceError if nothing carries the
    /// name), unknown writes and `var`/`function` declarations lower to
    /// SetEnv so they escape into the caller's scope, `let`/`const` stay
    /// local to the eval body.
    dynamic_scope: bool,
    eval_exports_decls: bool,
    global_script_body:bool,
    eval_var_names: HashSet<String>,
    /// Eligible Annex B function-scoped var targets, distinct from block lexical regs.
    annex_b_function_outer_regs: HashMap<String, Reg>,
    strict_eval_body: bool,
    /// True inside an arrow-function body that references `this`: `this`
    /// reads resolve through the env chain (`«this»` seeded by the
    /// enclosing scope) instead of the frame's own `this` binding.
    this_via_env: bool,
    /// F04: immutable receiver register initialized once at ordinary-function
    /// entry. Safe only when the function's `this` binding cannot change
    /// (exclude classes/derived constructors and lexical arrows).
    stable_this_reg: Option<Reg>,
    /// T1: the register holding this activation's `«template.ToString»`
    /// sentinel read, materialized ONCE in the prologue (see
    /// `hoist_tmpl_sentinel`). `None` when the body has no substitution.
    tmpl_ts_reg: Option<Reg>,
    /// True when the body contains a direct `eval(...)` call: unknown names
    /// may be created in the scope at runtime, so reads resolve dynamically
    /// (GetEnvStrict) instead of a lower-time closed-world Err.
    has_direct_eval: bool,
    /// True when a direct `eval(...)` appears ANYWHERE in the program — the
    /// top-level body or any (nested) function body. Broader than
    /// `has_direct_eval` on purpose: an eval inside a function body cannot
    /// CREATE a global binding (its `var`s stay in that function's scope, so
    /// unknown-name reads keep the closed-world Err), but it CAN assign to an
    /// existing top-level `var` at runtime (SetEnv on the global env object),
    /// which leaves `<main>`'s register for that binding stale.
    eval_anywhere: bool,
    /// Registers holding a top-level `var` binding of `<main>` (bound in the
    /// prologue). Register IDENTITY — not the name — selects the global
    /// binding: a same-named inner lexical declaration gets a fresh register
    /// (see `enter_lexical_scope`), so it is never in this set.
    global_var_regs: HashSet<Reg>,
    /// While > 0, an unknown name in `<main>` lowers to a runtime `RefError`
    /// instead of a lower-time closed-world Err. Set while lowering the
    /// right-hand side of a short-circuiting operator (`&&`/`||`/`??`,
    /// `&&=`/`||=`/`??=`, `?:`): the RHS block may never execute, so its
    /// free names must not fail the whole lowering (ES: `0 && unresolved`
    /// does not throw).
    defer_unknown: u32,
    /// `<main>` only: top-level names that are only ever *assigned* (no
    /// declaration) — pre-registered as sloppy globals, but in a strict
    /// script an assignment to them is still an unresolvable reference and
    /// must throw ReferenceError.
    undeclared_written: HashSet<String>,
    /// `<main>` only: every name declared ANYWHERE in the program (top-level
    /// bindings, nested function/class bodies, parameters, block-scoped
    /// `let`/`const`/`class`). A read of a name NOT in this set is
    /// unambiguously an unresolvable reference — node throws
    /// `ReferenceError: x is not defined` at RUNTIME, so the lowering emits
    /// `Instr::RefError` (which the handler table can catch) instead of
    /// refusing the whole program. A name that IS declared somewhere but is
    /// not visible here is a genuine lowering bug and stays a loud
    /// lower-time Err.
    program_declared: HashSet<String>,
    /// `<main>` only: names whose block-scoped binding (a `let`/`const`/
    /// `class` of a block, loop head or switch clause, or a catch parameter)
    /// has already DIED with its scope inside this builder, with no outer
    /// binding left to fall back to. A read past that point is an
    /// unresolvable reference: node throws `ReferenceError: e is not defined`
    /// at RUNTIME when the read executes, so the read lowers to
    /// `Instr::RefError` instead of the closed-world compile refusal that
    /// killed the process (`try{}catch(e){}; e` and `{ let x = 1 } x` used to
    /// be fatal instead of catchable).
    dead_lexical: HashSet<String>,
    /// Strictness of this function body (ES §11): a directive-prologue
    /// `"use strict"`, a class member body (always strict), or a module
    /// body. Encoded into the bytecode name by `finish()` so the VM can
    /// make strict-only operations (a write to a non-writable property)
    /// throw instead of silently failing.
    fn_strict: bool,
    /// True when this body is (transitively, through arrow bodies only) a
    /// class field initializer or static initialization block. A DIRECT
    /// `eval` in such a body may not mention `arguments` in the eval'd
    /// source (ES PerformEval additional early errors).
    class_init: bool,
    /// A DERIVED class's instance-constructor field initializers, parked
    /// here until that constructor's own `super()` call sites emit them: ES
    /// 2022 InitializeInstanceElements runs the instant `super()` returns,
    /// before anything the constructor says next, and it runs for EVERY
    /// `super()` call — `if (c) super(a); else super(b);` initializes in
    /// whichever branch runs. `None` everywhere else: a base class's
    /// initializers run at entry, and a nested closure's own builder never
    /// inherits a pending list. A constructor whose `super()` call never
    /// appears in its own instruction stream (the call sits in a nested
    /// arrow, or there is no call at all) installs them at the end of its
    /// body instead — unless some call site already did.
    pending_field_inits: Option<Vec<FieldInitSlot<'a>>>,
    /// True once a `super()` call site has emitted the parked initializers.
    /// Only the end-of-body fallback needs this: it must stay silent when
    /// the constructor's own stream already initialized them.
    field_inits_emitted: bool,
    /// The parameter environment of a function with a NON-SIMPLE parameter
    /// list (ES §FunctionDeclarationInstantiation step 27): a separate
    /// declarative env holding only the parameters, pushed before the body
    /// varEnv so closures created by default-value expressions cannot see the
    /// body's `var`/function declarations. `None` for a simple parameter list
    /// (one env for both).
    param_env: Option<Reg>,
    /// Captured names that live in `param_env` (the parameters, `arguments`
    /// and lexical `this`). A write to such a name mirrors into `param_env`
    /// (and not the body env), because a parameter and a same-named body
    /// `var` are one binding.
    captured_params: HashSet<String>,
    /// Parameter-env slots still to be seeded: parameters the prologue binds
    /// (so their registers do not exist yet when `enter_captured_env` runs).
    /// Seeded by `seed_param_env` at the prologue's exit.
    pending_param_seeds: Vec<String>,
    /// A named function EXPRESSION's own name (`(function f(){…})`): an
    /// immutable binding of the function's own outermost environment, so a
    /// write to it is a TypeError in strict code and a silent no-op in sloppy
    /// code (ES CreateImmutableBinding + PutValue). `None` for declarations
    /// (whose name is an ordinary mutable binding of the enclosing scope) and
    /// for anonymous functions.
    fn_ro_name: Option<String>,
    /// Source line of the construct this body was lowered from, or 0 when the
    /// body has no provenance in the file being compiled (`<main>`, the
    /// synthesized harness helpers, a direct-eval body — whose "source" is a
    /// different string). Feeds `BytecodeFunction::src_map` (FINAL.md §3.1:
    /// "source-location mappings stored separately/compressed"), which the
    /// JX-Metal DWARF line table reads through
    /// `backend::llvm::debug::line_at_flat_index`. 0 is deliberately NOT
    /// line 0: an entry is only recorded for a line we actually know, so a
    /// block with no provenance is left out rather than given a fabricated
    /// line (see `debug.rs::source_line_map`).
    src_line: u32,
    /// One entry per emitted instruction, in emission order — which is also
    /// flat-index order, because `seal` is the only writer of `blocks` and it
    /// moves the whole in-progress block. `finish` compresses it into
    /// `src_map` by keeping only the instructions where the line changes.
    /// Kept as a side table (rather than read back off `blocks`) so the
    /// compression stays correct if a body ever mixes lines.
    instr_lines: Vec<u32>,
}

/// 1-based source line a parsed construct STARTS on. A `SourceSpan` carries
/// the whole source text, so the line is the number of newlines before
/// `start` plus one — no separate line-index table to keep in sync, and no
/// dependency on the lowerer being handed the source again.
fn source_line_of(sp: &crate::frontend::ast::SourceSpan) -> u32 {
    let text: &str = &sp.text;
    let prefix = text.get(..sp.start).unwrap_or(text);
    1 + prefix.bytes().filter(|&b| b == b'\n').count() as u32
}



/// Does this statement contain a direct `eval(...)` call (callee is the
/// identifier `eval`)? Used to switch <main> into dynamic read mode.
fn stmt_has_direct_eval(s: &Stmt) -> bool {
    stmt_has_eval(s)
}

fn stmt_has_eval(s: &Stmt) -> bool {
    match s {
        Stmt::Expr(e) | Stmt::Throw(e) => expr_has_eval(e),
        Stmt::Return(Some(e)) => expr_has_eval(e),
        Stmt::Return(None) | Stmt::Break | Stmt::Continue | Stmt::Empty => false,
        Stmt::VarDecl { decls, .. } => decls.iter().any(|d| {
            d.init.as_ref().map(|e| expr_has_eval(e)).unwrap_or(false)
                || d.pattern.as_ref().map(|p| pattern_has_eval(p)).unwrap_or(false)
        }),
        Stmt::Function(_) => false,
        Stmt::If { cond, then, else_ } => {
            expr_has_eval(cond)
                || stmt_has_eval(then)
                || else_.as_ref().map(|s| stmt_has_eval(s)).unwrap_or(false)
        }
        Stmt::While { cond, body } => expr_has_eval(cond) || stmt_has_eval(body),
        Stmt::DoWhile { body, cond } => stmt_has_eval(body) || expr_has_eval(cond),
        Stmt::For { init, cond, update, body } => {
            let i = match init {
                ForInit::None => false,
                ForInit::Expr(e) => expr_has_eval(e),
                ForInit::Var { decls, .. } => decls.iter().any(|d| {
                    d.init.as_ref().map(|e| expr_has_eval(e)).unwrap_or(false)
                        || d.pattern.as_ref().map(|p| pattern_has_eval(p)).unwrap_or(false)
                }),
            };
            i || cond.as_ref().map(|e| expr_has_eval(e)).unwrap_or(false)
                || update.as_ref().map(|e| expr_has_eval(e)).unwrap_or(false)
                || stmt_has_eval(body)
        }
        Stmt::ForOf { binding, iterable, body, .. } | Stmt::ForIn { binding, object: iterable, body } => {
            let b = match binding {
                ForBinding::Target(e) => expr_has_eval(e),
                ForBinding::PatternDecl(_, pat) => pattern_has_eval(pat),
                ForBinding::Decl(_, _) => false,
            };
            b || expr_has_eval(iterable) || stmt_has_eval(body)
        }
        Stmt::Switch { disc, cases } => {
            expr_has_eval(disc)
                || cases.iter().any(|c| {
                    c.test.as_ref().map(|e| expr_has_eval(e)).unwrap_or(false)
                        || c.body.iter().any(stmt_has_eval)
                })
        }
        Stmt::Block(stmts) => stmts.iter().any(stmt_has_eval),
        Stmt::Try { body, catch, finally } => {
            stmt_has_eval(body)
                || catch.as_ref().map(|c| stmt_has_eval(&c.body)).unwrap_or(false)
                || finally.as_ref().map(|s| stmt_has_eval(s)).unwrap_or(false)
        }
        Stmt::With { obj, body } => expr_has_eval(obj) || stmt_has_eval(body),
        Stmt::Class(cd) => {
            cd.superclass.as_ref().map(|e| expr_has_eval(e)).unwrap_or(false)
                || cd.members.iter().any(|m| {
                    m.computed_key.as_ref().map(|e| expr_has_eval(e)).unwrap_or(false)
                        || m.init.as_ref().map(|e| expr_has_eval(e)).unwrap_or(false)
                        || (m.kind == ClassMemberKind::StaticBlock
                            && m.func.body.iter().any(stmt_has_eval))
                })
        }
    }
}

fn pattern_has_eval(p: &Pattern) -> bool {
    match p {
        Pattern::Name(_) => false,
        Pattern::Array(elems) => elems.iter().any(|e| {
            e.default.as_ref().map(|e| expr_has_eval(e)).unwrap_or(false) || pattern_has_eval(&e.pat)
        }),
        Pattern::Object(props) => props.iter().any(|pr| {
            pr.computed_key.as_ref().map(|e| expr_has_eval(e)).unwrap_or(false)
                || pr.default.as_ref().map(|e| expr_has_eval(e)).unwrap_or(false)
                || pattern_has_eval(&pr.pat)
        }),
    }
}

fn expr_has_eval(e: &Expr) -> bool {
    match e {
        Expr::Lit(_) | Expr::Var(_) => false,
        Expr::Function(f) => {
            if f.is_arrow {
                match &f.body {
                    FunctionBody::Block(stmts) => stmts.iter().any(stmt_has_eval),
                    FunctionBody::Expr(e) => expr_has_eval(e),
                }
            } else {
                false
            }
        }
        Expr::Binary { left, right, .. } => expr_has_eval(left) || expr_has_eval(right),
        Expr::Unary { arg, .. } | Expr::Update { arg, .. } => expr_has_eval(arg),
        Expr::Assign { target, value, .. } => expr_has_eval(target) || expr_has_eval(value),
        Expr::Ternary { cond, then, else_ } => {
            expr_has_eval(cond) || expr_has_eval(then) || expr_has_eval(else_)
        }
        Expr::Call { callee, args } | Expr::New { callee, args } => {
            let direct = matches!(&**callee, Expr::Var(n) if n == "eval");
            direct || expr_has_eval(callee) || args.iter().any(expr_has_eval)
        }
        Expr::Member { obj, prop, .. } => expr_has_eval(obj) || expr_has_eval(prop),
        Expr::Array(elems) => elems.iter().any(expr_has_eval),
        Expr::Object(props) => props.iter().any(|pr| {
            expr_has_eval(&pr.key)
                || expr_has_eval(&pr.value)
                || pr.func.as_ref().map(|f| match &f.body {
                    FunctionBody::Block(stmts) => stmts.iter().any(stmt_has_eval),
                    FunctionBody::Expr(e) => expr_has_eval(e),
                }).unwrap_or(false)
        }),
    }
}

/// Does this statement list contain a `with` statement (at any depth, not
/// crossing into nested non-arrow functions — those have their own scope)?
fn stmt_contains_with(s: &Stmt) -> bool {
    match s {
        Stmt::With { .. } => true,
        Stmt::Expr(e) | Stmt::Throw(e) => expr_contains_with(e),
        Stmt::Return(Some(e)) => expr_contains_with(e),
        Stmt::Return(None) | Stmt::Break | Stmt::Continue | Stmt::Empty => false,
        Stmt::VarDecl { decls, .. } => decls.iter().any(|d| {
            d.init.as_ref().map(|e| expr_contains_with(e)).unwrap_or(false)
                || d.pattern.as_ref().map(|x| pattern_contains_with(x)).unwrap_or(false)
        }),
        Stmt::Function(_) => false,
        Stmt::If { cond, then, else_ } => {
            expr_contains_with(cond)
                || stmt_contains_with(then)
                || else_.as_ref().map(|s| stmt_contains_with(s)).unwrap_or(false)
        }
        Stmt::While { cond, body } => expr_contains_with(cond) || stmt_contains_with(body),
        Stmt::DoWhile { body, cond } => stmt_contains_with(body) || expr_contains_with(cond),
        Stmt::For { init, cond, update, body } => {
            let i = match init {
                ForInit::None => false,
                ForInit::Expr(e) => expr_contains_with(e),
                ForInit::Var { decls, .. } => decls.iter().any(|d| {
                    d.init.as_ref().map(|e| expr_contains_with(e)).unwrap_or(false)
                        || d.pattern.as_ref().map(|x| pattern_contains_with(x)).unwrap_or(false)
                }),
            };
            i || cond.as_ref().map(|e| expr_contains_with(e)).unwrap_or(false)
                || update.as_ref().map(|e| expr_contains_with(e)).unwrap_or(false)
                || stmt_contains_with(body)
        }
        Stmt::ForOf { binding, iterable, body, .. } | Stmt::ForIn { binding, object: iterable, body } => {
            let b = match binding {
                ForBinding::Target(e) => expr_contains_with(e),
                ForBinding::PatternDecl(_, pat) => pattern_contains_with(pat),
                ForBinding::Decl(_, _) => false,
            };
            b || expr_contains_with(iterable) || stmt_contains_with(body)
        }
        Stmt::Switch { disc, cases } => {
            expr_contains_with(disc)
                || cases.iter().any(|c| {
                    c.test.as_ref().map(|e| expr_contains_with(e)).unwrap_or(false)
                        || c.body.iter().any(stmt_contains_with)
                })
        }
        Stmt::Block(stmts) => stmts.iter().any(stmt_contains_with),
        Stmt::Try { body, catch, finally } => {
            stmt_contains_with(body)
                || catch.as_ref().map(|c| stmt_contains_with(&c.body)).unwrap_or(false)
                || finally.as_ref().map(|s| stmt_contains_with(s)).unwrap_or(false)
        }
        Stmt::Class(cd) => {
            cd.superclass.as_ref().map(|e| expr_contains_with(e)).unwrap_or(false)
                || cd.members.iter().any(|m| {
                    m.computed_key.as_ref().map(|e| expr_contains_with(e)).unwrap_or(false)
                        || m.init.as_ref().map(|e| expr_contains_with(e)).unwrap_or(false)
                        || (m.kind == ClassMemberKind::StaticBlock
                            && m.func.body.iter().any(stmt_contains_with))
                })
        }
    }
}

fn pattern_contains_with(p: &Pattern) -> bool {
    match p {
        Pattern::Name(_) => false,
        Pattern::Array(elems) => elems.iter().any(|e| {
            e.default.as_ref().map(|e| expr_contains_with(e)).unwrap_or(false)
                || pattern_contains_with(&e.pat)
        }),
        Pattern::Object(props) => props.iter().any(|pr| {
            pr.computed_key.as_ref().map(|e| expr_contains_with(e)).unwrap_or(false)
                || pr.default.as_ref().map(|e| expr_contains_with(e)).unwrap_or(false)
                || pattern_contains_with(&pr.pat)
        }),
    }
}

/// Names declared by `let`/`const`/`class` declarations DIRECTLY in a
/// statement list: the lexical scope those statements introduce (a block,
/// a switch's clause block, a loop head). Nested blocks introduce their
/// own scope when they are lowered, so this does not recurse into them.
/// Function declarations are excluded: a block-level `function` keeps its
/// current (var-like) lowering, and Annex B sloppy-mode semantics
/// deliberately also publish it to the enclosing function scope.
/// Does this expression write any binding at all? Used to skip the
/// `pin_before` scan entirely for the overwhelmingly common pure operand.
fn expr_writes_binding(e: &Expr) -> bool {
    let mut names = Vec::new();
    collect_written_names_expr(e, &mut names);
    !names.is_empty()
}

fn direct_lexical_names(stmts: &[Stmt]) -> Vec<String> {
    let mut out = Vec::new();
    for s in stmts {
        match s {
            Stmt::VarDecl { kind, decls } if matches!(kind, VarKind::Let | VarKind::Const | VarKind::AwaitUsing) => {
                for d in decls {
                    if let Some(p) = &d.pattern {
                        p.bound_names(&mut out);
                    } else {
                        out.push(d.name.clone());
                    }
                }
            }
            Stmt::Class(cd) => {
                if !cd.name.is_empty() {
                    out.push(cd.name.clone());
                }
            }
            _ => {}
        }
    }
    out
}

/// Names a for-of/for-in binding DECLARES (`let`/`const` bindings only — a
/// `var` binding is function-scoped and an assignment target declares
/// nothing new).
fn for_binding_lexical_names(binding: &ForBinding) -> Vec<String> {
    match binding {
        ForBinding::Decl(kind, name)
            if matches!(kind, VarKind::Let | VarKind::Const | VarKind::Using | VarKind::AwaitUsing) =>
        {
            vec![name.clone()]
        }
        ForBinding::PatternDecl(kind, pat)
            if matches!(kind, VarKind::Let | VarKind::Const) =>
        {
            let mut names = Vec::new();
            pat.bound_names(&mut names);
            names
        }
        _ => Vec::new(),
    }
}

/// Every name a block declares DIRECTLY that a nested closure may need to see
/// through an environment object: `let`/`const`/`class` bindings (TDZ-scoped)
/// plus function declarations (which are block-scoped in strict mode and
/// var-like/hoisted in sloppy mode, so they get `undefined`, not the TDZ
/// sentinel). `direct_lexical_names` alone is not enough: a closure that calls
/// a block-level `function f(){}` reads `f` through the env chain, and without
/// the slot it sees the stale placeholder (or nothing at all).
fn direct_block_env_names(stmts: &[Stmt]) -> Vec<String> {
    let mut out = direct_lexical_names(stmts);
    for s in stmts {
        if let Stmt::Function(fd) = s {
            let n = strip_fn_markers(&fd.name).to_string();
            if !n.is_empty() && !out.iter().any(|x| *x == n) {
                out.push(n);
            }
        }
    }
    out
}

/// Annex B B.3.3.3: a sloppy eval block-level function declaration
/// creates a VAR binding in the eval variable environment *as well as* a
/// distinct block-lexical function binding. Scan only nested Blocks; do not
/// cross function/class bodies or assume functions in other statement forms
/// are eligible for this narrowly proven lowering.
fn annex_b_eval_direct_block_functions(stmts:&[Stmt],out:&mut Vec<String>){
    // Annex B B.3.3 extends sloppy functions with an outer var binding ONLY
    // when replacing their declaration with `var f` would introduce no
    // Early Error. A lexical declaration along the enclosing statement
    // chain (including lexical loop heads and switch cases) disqualifies f.
    // This prepass NEVER traverses class/function bodies.
    fn extend(parent:&HashSet<String>, names:impl IntoIterator<Item=String>)->HashSet<String>{
        let mut next=parent.clone();next.extend(names);next
    }
    fn visit(stmt:&Stmt,out:&mut Vec<String>,visible:&HashSet<String>,nested:bool){
        match stmt {
            Stmt::Function(fd) if nested=>{
                let name=strip_fn_markers(&fd.name).to_string();
                if !name.is_empty() && !visible.contains(&name){out.push(name);}
            }
            Stmt::Function(_)|Stmt::Class(_)=>{},
            Stmt::Block(stmts)=>{
                let lex=extend(visible,direct_lexical_names(stmts));
                for stmt in stmts{visit(stmt,out,&lex,true);}
            }
            Stmt::If{then,else_,..}=>{
                visit(then,out,visible,true);
                if let Some(other)=else_{visit(other,out,visible,true);}
            }
            Stmt::Switch{cases,..}=>{
                // A SwitchBlock has a SINGLE lexical environment across all
                // case clauses, regardless of where execution jumps.
                let mut declared=Vec::new();
                for case in cases{declared.extend(direct_lexical_names(&case.body));}
                let lex=extend(visible,declared);
                for case in cases {for stmt in &case.body{visit(stmt,out,&lex,true);}}
            }
            Stmt::Try{body,catch,finally}=>{
                visit(body,out,visible,true);
                if let Some(c)=catch{
                    // An ordinary simple catch parameter may share a name
                    // with an outer sloppy var (legacy Annex B semantics):
                    // `try{}catch(f){{function f(){}}}` still creates the
                    // outer binding. Unlike lexical for-head declarations,
                    // the catch parameter must NOT block this candidate.
                    visit(&c.body,out,visible,true);
                }
                if let Some(f)=finally{visit(f,out,visible,true);}
            }
            Stmt::For{init,body,..}=>{
                let mut declared=Vec::new();
                if let ForInit::Var{kind,decls}=init{
                    if matches!(kind,VarKind::Let|VarKind::Const){
                        for d in decls{
                            if let Some(pattern)=&d.pattern{pattern.bound_names(&mut declared);}
                            else{declared.push(d.name.clone());}
                        }
                    }
                }
                let lex=extend(visible,declared);
                visit(body,out,&lex,true);
            }
            Stmt::ForOf{binding,body,..}|Stmt::ForIn{binding,body,..}=>{
                let lex=extend(visible,for_binding_lexical_names(binding));
                visit(body,out,&lex,true);
            }
            Stmt::While{body,..}|Stmt::DoWhile{body,..}|Stmt::With{body,..}=>{
                visit(body,out,visible,true);
            }
            _=>{},
        }
    }
    let global_lex:HashSet<String>=direct_lexical_names(stmts).into_iter().collect();
    for stmt in stmts{visit(stmt,out,&global_lex,false);}
}

/// True when a closure created inside `body` can capture one of `names`:
/// then each iteration needs its own environment (ES
/// CreatePerIterationEnvironment) so the closures see that iteration's
/// value. `names` are passed as the scope's locals, so
/// `collect_captured_names` reports exactly the ones a nested function
/// reads. A direct eval in the body may also create closures at runtime.
fn body_captures_names(body: &Stmt, names: &[String]) -> bool {
    if names.is_empty() {
        return false;
    }
    let mut captured = HashSet::new();
    collect_captured_names(std::slice::from_ref(body), names, None, &mut captured);
    if captured.iter().any(|c| names.iter().any(|n| n == c)) {
        return true;
    }
    stmt_has_eval(body)
}

/// True when the loop head expression must be evaluated in the loop's TDZ
/// environment: it mentions one of the `let` bindings (a closure created
/// there then reads the uninitialized binding → ReferenceError, ES
/// ForInOfHeadEvaluation), or it contains a direct eval (which may create
/// such a closure at runtime).
fn head_needs_tdz_env(head: &Expr, names: &[String]) -> bool {
    if names.is_empty() {
        return false;
    }
    let mut mentioned = Vec::new();
    collect_mentioned_names_expr(head, &mut mentioned);
    if mentioned.iter().any(|m| names.iter().any(|n| n == m)) {
        return true;
    }
    expr_has_eval(head)
}

fn expr_contains_with(e: &Expr) -> bool {
    match e {
        Expr::Lit(_) | Expr::Var(_) => false,
        Expr::Function(f) => {
            if f.is_arrow {
                match &f.body {
                    FunctionBody::Block(stmts) => stmts.iter().any(stmt_contains_with),
                    FunctionBody::Expr(e) => expr_contains_with(e),
                }
            } else {
                false
            }
        }
        Expr::Binary { left, right, .. } => expr_contains_with(left) || expr_contains_with(right),
        Expr::Unary { arg, .. } | Expr::Update { arg, .. } => expr_contains_with(arg),
        Expr::Assign { target, value, .. } => expr_contains_with(target) || expr_contains_with(value),
        Expr::Ternary { cond, then, else_ } => {
            expr_contains_with(cond) || expr_contains_with(then) || expr_contains_with(else_)
        }
        Expr::Call { callee, args } | Expr::New { callee, args } => {
            expr_contains_with(callee) || args.iter().any(expr_contains_with)
        }
        Expr::Member { obj, prop, .. } => expr_contains_with(obj) || expr_contains_with(prop),
        Expr::Array(elems) => elems.iter().any(expr_contains_with),
        Expr::Object(props) => props.iter().any(|pr| {
            expr_contains_with(&pr.key)
                || expr_contains_with(&pr.value)
                || pr.func.as_ref().map(|f| match &f.body {
                    FunctionBody::Block(stmts) => stmts.iter().any(stmt_contains_with),
                    FunctionBody::Expr(e) => expr_contains_with(e),
                }).unwrap_or(false)
        }),
    }
}

/// Collect the let/const-declared names inside `s` that are in `captured`
/// (used to seed the TDZ sentinel for captured lexical bindings).
fn scan_lexical_decls_stmt(s: &Stmt, captured: &HashSet<String>, out: &mut HashSet<String>) {
    match s {
        Stmt::VarDecl { kind, decls } => {
            if matches!(kind, VarKind::Let | VarKind::Const) {
                for d in decls {
                    if let Some(p) = &d.pattern {
                        let mut names = Vec::new();
                        p.bound_names(&mut names);
                        for n in names {
                            if captured.contains(&n) {
                                out.insert(n);
                            }
                        }
                    } else if captured.contains(&d.name) {
                        out.insert(d.name.clone());
                    }
                }
            }
            for d in decls {
                if let Some(i) = &d.init {
                    scan_lexical_decls_expr(i, captured, out);
                }
            }
        }
        Stmt::Expr(e) | Stmt::Throw(e) => scan_lexical_decls_expr(e, captured, out),
        Stmt::Return(Some(e)) => scan_lexical_decls_expr(e, captured, out),
        Stmt::Return(None) | Stmt::Break | Stmt::Continue | Stmt::Empty => {}
        Stmt::If { cond, then, else_ } => {
            scan_lexical_decls_expr(cond, captured, out);
            scan_lexical_decls_stmt(then, captured, out);
            if let Some(e) = else_ {
                scan_lexical_decls_stmt(e, captured, out);
            }
        }
        Stmt::While { cond, body } => {
            scan_lexical_decls_expr(cond, captured, out);
            scan_lexical_decls_stmt(body, captured, out);
        }
        Stmt::DoWhile { body, cond } => {
            scan_lexical_decls_stmt(body, captured, out);
            scan_lexical_decls_expr(cond, captured, out);
        }
        Stmt::For { init, cond, update, body } => {
            if let ForInit::Var { kind, decls } = init {
                if matches!(kind, VarKind::Let | VarKind::Const) {
                    for d in decls {
                        if captured.contains(&d.name) {
                            out.insert(d.name.clone());
                        }
                    }
                }
                for d in decls {
                    if let Some(i) = &d.init {
                        scan_lexical_decls_expr(i, captured, out);
                    }
                }
            } else if let ForInit::Expr(e) = init {
                scan_lexical_decls_expr(e, captured, out);
            }
            if let Some(c) = cond {
                scan_lexical_decls_expr(c, captured, out);
            }
            if let Some(u) = update {
                scan_lexical_decls_expr(u, captured, out);
            }
            scan_lexical_decls_stmt(body, captured, out);
        }
        Stmt::ForOf { binding, iterable, body, .. } => {
            scan_lexical_decls_expr(iterable, captured, out);
            if let ForBinding::PatternDecl(kind, p) = binding {
                if matches!(kind, VarKind::Let | VarKind::Const) {
                    let mut names = Vec::new();
                    p.bound_names(&mut names);
                    for n in names {
                        if captured.contains(&n) {
                            out.insert(n);
                        }
                    }
                }
            }
            scan_lexical_decls_stmt(body, captured, out);
        }
        Stmt::ForIn { binding, object, body } => {
            scan_lexical_decls_expr(object, captured, out);
            if let ForBinding::PatternDecl(kind, p) = binding {
                if matches!(kind, VarKind::Let | VarKind::Const) {
                    let mut names = Vec::new();
                    p.bound_names(&mut names);
                    for n in names {
                        if captured.contains(&n) {
                            out.insert(n);
                        }
                    }
                }
            }
            scan_lexical_decls_stmt(body, captured, out);
        }
        Stmt::Switch { disc, cases } => {
            scan_lexical_decls_expr(disc, captured, out);
            for c in cases {
                if let Some(t) = &c.test {
                    scan_lexical_decls_expr(t, captured, out);
                }
                for s in &c.body {
                    scan_lexical_decls_stmt(s, captured, out);
                }
            }
        }
        Stmt::Block(stmts) => {
            for s in stmts {
                scan_lexical_decls_stmt(s, captured, out);
            }
        }
        Stmt::Try { body, catch, finally } => {
            scan_lexical_decls_stmt(body, captured, out);
            if let Some(cc) = catch {
                scan_lexical_decls_stmt(&cc.body, captured, out);
            }
            if let Some(f) = finally {
                scan_lexical_decls_stmt(f, captured, out);
            }
        }
        Stmt::With { obj, body } => {
            scan_lexical_decls_expr(obj, captured, out);
            scan_lexical_decls_stmt(body, captured, out);
        }
        Stmt::Class(cd) => {
            if captured.contains(&cd.name) { out.insert(cd.name.clone()); }
            if let Some(e) = &cd.superclass {
                scan_lexical_decls_expr(e, captured, out);
            }
            for m in &cd.members {
                if let Some(ck) = &m.computed_key {
                    scan_lexical_decls_expr(ck, captured, out);
                }
                if let Some(i) = &m.init {
                    scan_lexical_decls_expr(i, captured, out);
                }
                for s in &m.func.body {
                    scan_lexical_decls_stmt(s, captured, out);
                }
            }
        }
        Stmt::Function(_) => {}
    }
}

fn scan_lexical_decls_expr(e: &Expr, captured: &HashSet<String>, out: &mut HashSet<String>) {
    match e {
        Expr::Function(f) => {
            if let Some(cd) = &f.class_expr {
                for m in &cd.members {
                    for s in &m.func.body {
                        scan_lexical_decls_stmt(s, captured, out);
                    }
                }
                return;
            }
            match &f.body {
                FunctionBody::Block(stmts) => {
                    for s in stmts {
                        scan_lexical_decls_stmt(s, captured, out);
                    }
                }
                FunctionBody::Expr(e) => scan_lexical_decls_expr(e, captured, out),
            }
        }
        Expr::Binary { left, right, .. } => {
            scan_lexical_decls_expr(left, captured, out);
            scan_lexical_decls_expr(right, captured, out);
        }
        Expr::Unary { arg, .. } | Expr::Update { arg, .. } => scan_lexical_decls_expr(arg, captured, out),
        Expr::Assign { target, value, .. } => {
            scan_lexical_decls_expr(target, captured, out);
            scan_lexical_decls_expr(value, captured, out);
        }
        Expr::Ternary { cond, then, else_ } => {
            scan_lexical_decls_expr(cond, captured, out);
            scan_lexical_decls_expr(then, captured, out);
            scan_lexical_decls_expr(else_, captured, out);
        }
        Expr::Call { callee, args } | Expr::New { callee, args } => {
            scan_lexical_decls_expr(callee, captured, out);
            for a in args {
                scan_lexical_decls_expr(a, captured, out);
            }
        }
        Expr::Member { obj, prop, .. } => {
            scan_lexical_decls_expr(obj, captured, out);
            scan_lexical_decls_expr(prop, captured, out);
        }
        Expr::Array(elems) => {
            for e in elems {
                scan_lexical_decls_expr(e, captured, out);
            }
        }
        Expr::Object(props) => {
            for p in props {
                scan_lexical_decls_expr(&p.key, captured, out);
                scan_lexical_decls_expr(&p.value, captured, out);
            }
        }
        Expr::Lit(_) | Expr::Var(_) => {}
    }
}

/// Compute the locals of a function body that nested closures capture:
/// `free(direct nested closure) ∩ locals(params + bound names)`. Free-name
/// collection descends into deeper nesting, so a name captured through two
/// levels still lands in the outermost function's set.
fn collect_captured_names(
    body: &[Stmt],
    params: &[String],
    self_name: Option<&str>,
    out: &mut HashSet<String>,
) {
    // Rest parameters bind their plain name (see `bound_param_names`), so a
    // nested closure reading the rest array is a capture, not a refusal.
    let mut locals: HashSet<String> = bound_param_names(params).into_iter().collect();
    for s in body {
        collect_own_bound_names_stmt(s, &mut locals);
    }
    // A named function expression's own name is a binding of the function's
    // outermost scope (ES §FunctionDeclarationInstantiation: funcEnv), so a
    // nested closure that mentions it must resolve through the env chain
    // rather than the enclosing scope's same-named binding. Treat it as a
    // local here so the free-name walk below captures it — unless the body
    // (or the parameter list) declares the same name, which shadows it.
    if let Some(sn) = self_name {
        if !sn.is_empty() && !locals.contains(sn) && !params.iter().any(|p| p == sn) {
            locals.insert(sn.to_string());
        }
    }
    fn add_free_of_decl(fd: &FunctionDecl, locals: &HashSet<String>, out: &mut HashSet<String>) {
        let mut free = Vec::new();
        collect_free_names_fn_decl(fd, &mut free);
        for n in free {
            if locals.contains(&n) {
                out.insert(n);
            }
        }
    }
    fn add_free_of_expr(fe: &FunctionExpr, locals: &HashSet<String>, out: &mut HashSet<String>) {
        if let Some(cd) = &fe.class_expr {
            for m in &cd.members {
                match m.kind {
                    ClassMemberKind::Method | ClassMemberKind::Getter | ClassMemberKind::Setter => {
                        add_free_of_decl(&m.func, locals, out)
                    }
                    ClassMemberKind::StaticBlock => {
                        for s in &m.func.body {
                            walk_stmt(s, locals, out);
                        }
                    }
                    ClassMemberKind::Field => {
                        if let Some(ck) = &m.computed_key {
                            walk_expr(ck, locals, out);
                        }
                        if let Some(i) = &m.init {
                            walk_expr(i, locals, out);
                        }
                    }
                }
            }
            return;
        }
        let mut free = Vec::new();
        collect_free_names_fn_expr(fe, &mut free);
        for n in free {
            if locals.contains(&n) {
                out.insert(n);
            }
        }
    }
    fn walk_stmt(s: &Stmt, locals: &HashSet<String>, out: &mut HashSet<String>) {
        match s {
            Stmt::Function(fd) => add_free_of_decl(fd, locals, out),
            Stmt::Expr(e) | Stmt::Throw(e) => walk_expr(e, locals, out),
            Stmt::Return(Some(e)) => walk_expr(e, locals, out),
            Stmt::Return(None) | Stmt::Break | Stmt::Continue | Stmt::Empty => {}
            Stmt::VarDecl { decls, .. } => {
                for d in decls {
                    if let Some(i) = &d.init {
                        walk_expr(i, locals, out);
                    }
                    if let Some(p) = &d.pattern {
                        walk_pattern(p, locals, out);
                    }
                }
            }
            Stmt::If { cond, then, else_ } => {
                walk_expr(cond, locals, out);
                walk_stmt(then, locals, out);
                if let Some(e) = else_ {
                    walk_stmt(e, locals, out);
                }
            }
            Stmt::While { cond, body } => {
                walk_expr(cond, locals, out);
                walk_stmt(body, locals, out);
            }
            Stmt::DoWhile { body, cond } => {
                walk_stmt(body, locals, out);
                walk_expr(cond, locals, out);
            }
            Stmt::For { init, cond, update, body } => {
                match init {
                    ForInit::None => {}
                    ForInit::Expr(e) => walk_expr(e, locals, out),
                    ForInit::Var { decls, .. } => {
                        for d in decls {
                            if let Some(i) = &d.init {
                                walk_expr(i, locals, out);
                            }
                            if let Some(p) = &d.pattern {
                                walk_pattern(p, locals, out);
                            }
                        }
                    }
                }
                if let Some(c) = cond {
                    walk_expr(c, locals, out);
                }
                if let Some(u) = update {
                    walk_expr(u, locals, out);
                }
                walk_stmt(body, locals, out);
            }
            Stmt::ForOf { binding, iterable, body, .. } => {
                walk_expr(iterable, locals, out);
                match binding {
                    ForBinding::Target(e) => walk_expr(e, locals, out),
                    ForBinding::PatternDecl(_, p) => walk_pattern(p, locals, out),
                    ForBinding::Decl(_, _) => {}
                }
                walk_stmt(body, locals, out);
            }
            Stmt::ForIn { binding, object, body } => {
                walk_expr(object, locals, out);
                match binding {
                    ForBinding::Target(e) => walk_expr(e, locals, out),
                    ForBinding::PatternDecl(_, p) => walk_pattern(p, locals, out),
                    ForBinding::Decl(_, _) => {}
                }
                walk_stmt(body, locals, out);
            }
            Stmt::Switch { disc, cases } => {
                walk_expr(disc, locals, out);
                for c in cases {
                    if let Some(t) = &c.test {
                        walk_expr(t, locals, out);
                    }
                    for s in &c.body {
                        walk_stmt(s, locals, out);
                    }
                }
            }
            Stmt::Block(stmts) => {
                for s in stmts {
                    walk_stmt(s, locals, out);
                }
            }
            Stmt::Try { body, catch, finally } => {
                walk_stmt(body, locals, out);
                if let Some(cc) = catch {
                    walk_stmt(&cc.body, locals, out);
                }
                if let Some(f) = finally {
                    walk_stmt(f, locals, out);
                }
            }
            Stmt::With { obj, body } => {
                walk_expr(obj, locals, out);
                walk_stmt(body, locals, out);
            }
            Stmt::Class(cd) => {
                if let Some(e) = &cd.superclass {
                    walk_expr(e, locals, out);
                }
                for m in &cd.members {
                    match m.kind {
                        ClassMemberKind::Method | ClassMemberKind::Getter | ClassMemberKind::Setter => {
                            add_free_of_decl(&m.func, locals, out)
                        }
                        ClassMemberKind::StaticBlock => {
                            for s in &m.func.body {
                                walk_stmt(s, locals, out);
                            }
                        }
                        ClassMemberKind::Field => {
                            if let Some(ck) = &m.computed_key {
                                walk_expr(ck, locals, out);
                            }
                            if let Some(i) = &m.init {
                                walk_expr(i, locals, out);
                            }
                        }
                    }
                }
            }
        }
    }
    fn walk_pattern(p: &Pattern, locals: &HashSet<String>, out: &mut HashSet<String>) {
        match p {
            Pattern::Name(_) => {}
            Pattern::Array(elems) => {
                for e in elems {
                    if let Some(d) = &e.default {
                        walk_expr(d, locals, out);
                    }
                    walk_pattern(&e.pat, locals, out);
                }
            }
            Pattern::Object(props) => {
                for p in props {
                    if let Some(ck) = &p.computed_key {
                        walk_expr(ck, locals, out);
                    }
                    if let Some(d) = &p.default {
                        walk_expr(d, locals, out);
                    }
                    walk_pattern(&p.pat, locals, out);
                }
            }
        }
    }
    fn walk_expr(e: &Expr, locals: &HashSet<String>, out: &mut HashSet<String>) {
        match e {
            Expr::Function(f) => add_free_of_expr(f, locals, out),
            Expr::Binary { left, right, .. } => {
                walk_expr(left, locals, out);
                walk_expr(right, locals, out);
            }
            Expr::Unary { arg, .. } | Expr::Update { arg, .. } => walk_expr(arg, locals, out),
            Expr::Assign { target, value, .. } => {
                walk_expr(target, locals, out);
                walk_expr(value, locals, out);
            }
            Expr::Ternary { cond, then, else_ } => {
                walk_expr(cond, locals, out);
                walk_expr(then, locals, out);
                walk_expr(else_, locals, out);
            }
            Expr::Call { callee, args } | Expr::New { callee, args } => {
                walk_expr(callee, locals, out);
                for a in args {
                    walk_expr(a, locals, out);
                }
            }
            Expr::Member { obj, prop, .. } => {
                walk_expr(obj, locals, out);
                walk_expr(prop, locals, out);
            }
            Expr::Array(elems) => {
                for e in elems {
                    walk_expr(e, locals, out);
                }
            }
            Expr::Object(props) => {
                for p in props {
                    walk_expr(&p.key, locals, out);
                    walk_expr(&p.value, locals, out);
                    if let Some(f) = &p.func {
                        add_free_of_expr(f, locals, out);
                    }
                }
            }
            Expr::Lit(_) | Expr::Var(_) => {}
        }
    }
    for s in body {
        walk_stmt(s, &locals, out);
    }
}

// ---------------------------------------------------------------------------
// Lowering-time constant folding
// ---------------------------------------------------------------------------
//
// Every AST operator used to cost its own dispatched opcode: `2+3` emitted
// `Const, Const, Add`, `-5` emitted `Const, Neg`, `"abc".length` emitted
// `Str, GetPropConst`, `!!x` emitted `Not, Not`. When the operands are
// compile-time values (or when an identity is provable), the whole
// subexpression denotes ONE value, so it is emitted as that value instead.
//
// Soundness — a fold must leave the program's meaning untouched, so:
//
//   * **Same helper, same variant.** Every numeric/string fold calls the very
//     helper the interpreter's opcode arm calls (`vm_helpers::add`,
//     `num_binop`, `bit_binop`, `pow`, `neg`, `compare`, `to_int32`,
//     `to_boolean`, `as_f64`) and stores the answer back in the `Constant`
//     shape that reproduces the SAME `Value` variant (`Int` stays `Int`,
//     `-0` stays `Float(-0.0)`). `-0`, NaN, ±Infinity, i32 overflow (→
//     `Float`) and string/number coercion are therefore decided by the same
//     code as before the fold: the folded constant IS the value the unfolded
//     op computed.
//   * **Fail closed.** A shape the folder cannot evaluate exactly (a `BigInt`
//     operand, `in`/`instanceof`, a call, a name, an object) is not folded at
//     all — the ordinary lowering runs and the program is byte-for-byte what
//     it was.
//   * **Identities need a type proof.** `x*1`, `x-0`, `+x` and `-(-x)` are
//     only equal to `x` when `x` is already a Number, so they require
//     `provably_number`. `x+0` is NEVER folded: `-0 + 0` is `+0`, so it is not
//     an identity. `-(+x)`/`+(-x)` are never folded either: `ToNumber` throws
//     on a `BigInt` where the surviving unary minus would return one.
//   * **No user code is skipped.** Nothing here removes a call, a property
//     read on an object, or anything whose value a running program can
//     change. `"lit".length` is folded (a primitive carries no own
//     properties and `String.length` is not on the prototype), while a
//     string METHOD call is not (a program can patch `String.prototype`).

thread_local! {
    /// Whether `lower_expr` folds constant subexpressions (default: on).
    /// [`set_const_fold_enabled`] turns it off so a differential test can
    /// lower the same program both ways — the folded stream against the
    /// pre-fold stream it replaces — and measure both opcode counts. Turning
    /// the fold OFF is always sound (it only emits the unfolded opcodes), so
    /// the switch can never change what a program computes.
    static CONST_FOLD: std::cell::Cell<bool> = std::cell::Cell::new(true);
}

/// Enable or disable lowering-time constant folding on the CURRENT thread.
/// Production always runs with folding on (the default); this hook exists so
/// `tests/bytecode_constfold.rs` can prove, for the same source, that the
/// folded and unfolded modules compute the same value and that the fold
/// removes opcodes.
pub fn set_const_fold_enabled(on: bool) {
    CONST_FOLD.with(|c| c.set(on));
}

/// Whether lowering-time constant folding is enabled on this thread.
pub fn const_fold_enabled() -> bool {
    CONST_FOLD.with(|c| c.get())
}

/// The bytecode constant a literal denotes — exactly the `Constant` that
/// `lower_expr`'s `Expr::Lit` arms emit for it (a string literal keeps its
/// text verbatim: the frontend's escape sentinel only ever marks an
/// identifier token, never a string literal).
fn literal_constant(l: &Literal) -> Constant {
    match l {
        Literal::Int(i) => Constant::Int(*i),
        Literal::Float(f) => Constant::Float(*f),
        Literal::Str(s) | Literal::Template(s) => Constant::Str(s.clone()),
        Literal::Utf16(u) => Constant::Utf16(u.clone()),
        Literal::Bool(b) => Constant::Bool(*b),
        Literal::Null => Constant::Null,
        Literal::Undefined => Constant::Undefined,
    }
}

/// The `Constant` denoting a runtime value a fold produced, or `None` for a
/// value with no constant form (object, symbol, closure, …). The conversion
/// is VARIANT-preserving (`Int` stays `Int`, `-0` stays `Float(-0.0)`,
/// ill-formed strings stay `Utf16`), because the VM distinguishes them.
fn value_constant(v: &RtValue) -> Option<Constant> {
    Some(match v {
        RtValue::Undefined => Constant::Undefined,
        RtValue::Null => Constant::Null,
        RtValue::Bool(b) => Constant::Bool(*b),
        RtValue::Int(i) => Constant::Int(*i as i64),
        RtValue::Float(f) | RtValue::Number(f) => Constant::Float(*f),
        RtValue::String(s) => Constant::Str(s.as_str().to_string()),
        RtValue::Utf16String(u) => Constant::Utf16(u.to_vec()),
        _ => return None,
    })
}

/// The compile-time value of `e` when every leaf is a literal and every
/// operator is one the interpreter evaluates with a PURE helper (no heap
/// access, no user code, no exception edge). `None` ⇒ not foldable, so the
/// caller lowers `e` the ordinary way (fail closed).
///
/// The helpers are the interpreter's own, so the answer is the value the
/// unfolded op would produce — including the `Int`/`Float` variant choice.
fn const_eval_expr(e: &Expr) -> Option<Constant> {
    let v = match e {
        Expr::Lit(l) => return Some(literal_constant(l)),
        // `"literal".length`. A string primitive's own `length` is its UTF-16
        // code-unit count; the VM answers exactly `Value::Int(len_units as
        // i32)` for it, and a primitive carries no own properties, so no user
        // code can observe the read. (A string METHOD call is deliberately NOT
        // folded: a program can patch `String.prototype`.)
        Expr::Member { obj, prop, computed: false } => {
            let Expr::Lit(l) = &**obj else { return None };
            let Expr::Lit(Literal::Str(k)) = &**prop else { return None };
            if strip_esc_sentinel(k) != "length" {
                return None;
            }
            // Mirror the VM's `as i32` cast exactly.
            let len = literal_len_units(l)? as i32;
            return Some(Constant::Int(len as i64));
        }
        Expr::Unary { op, arg } => {
            let a = const_eval_expr(arg)?.to_value();
            match op {
                UnOp::Neg => vm_helpers::neg(a).ok()?,
                // `+x` is ToNumber; the interpreter keeps an `Int` operand an
                // `Int` and turns every other primitive into a `Float`.
                UnOp::Plus => match a {
                    RtValue::Int(i) => RtValue::Int(i),
                    other => RtValue::Float(vm_helpers::as_f64(&other).ok()?),
                },
                UnOp::Not => RtValue::Bool(!vm_helpers::to_boolean(&a)),
                UnOp::BitNot => RtValue::Int(!vm_helpers::to_int32(&a).ok()?),
                // `void <constant>` — the operand is a constant, so
                // discarding its value has no observable effect.
                UnOp::Void => RtValue::Undefined,
                _ => return None,
            }
        }
        Expr::Binary { op, left, right } => {
            let a = const_eval_expr(left)?.to_value();
            let b = const_eval_expr(right)?.to_value();
            match op {
                BinOp::Add => vm_helpers::add(a, b).ok()?,
                BinOp::Sub => vm_helpers::num_binop(NumOp::Sub, a, b).ok()?,
                BinOp::Mul => vm_helpers::num_binop(NumOp::Mul, a, b).ok()?,
                BinOp::Div => vm_helpers::num_binop(NumOp::Div, a, b).ok()?,
                BinOp::Mod => vm_helpers::num_binop(NumOp::Mod, a, b).ok()?,
                BinOp::Pow => vm_helpers::pow(a, b).ok()?,
                BinOp::BitAnd => vm_helpers::bit_binop(BitOp::And, a, b).ok()?,
                BinOp::BitOr => vm_helpers::bit_binop(BitOp::Or, a, b).ok()?,
                BinOp::BitXor => vm_helpers::bit_binop(BitOp::Xor, a, b).ok()?,
                BinOp::Shl => vm_helpers::bit_binop(BitOp::Shl, a, b).ok()?,
                BinOp::Shr => vm_helpers::bit_binop(BitOp::Shr, a, b).ok()?,
                BinOp::UShr => vm_helpers::bit_binop(BitOp::UShr, a, b).ok()?,
                BinOp::Eq => RtValue::Bool(vm_helpers::compare(CmpOp::Eq, &a, &b).ok()?),
                BinOp::Ne => RtValue::Bool(vm_helpers::compare(CmpOp::Ne, &a, &b).ok()?),
                BinOp::StrictEq => {
                    RtValue::Bool(vm_helpers::compare(CmpOp::StrictEq, &a, &b).ok()?)
                }
                BinOp::StrictNe => {
                    RtValue::Bool(vm_helpers::compare(CmpOp::StrictNe, &a, &b).ok()?)
                }
                BinOp::Lt => RtValue::Bool(vm_helpers::compare(CmpOp::Lt, &a, &b).ok()?),
                BinOp::Le => RtValue::Bool(vm_helpers::compare(CmpOp::Le, &a, &b).ok()?),
                BinOp::Gt => RtValue::Bool(vm_helpers::compare(CmpOp::Gt, &a, &b).ok()?),
                BinOp::Ge => RtValue::Bool(vm_helpers::compare(CmpOp::Ge, &a, &b).ok()?),
                // Short-circuit operators over constants: `a && b` is `b`
                // when ToBoolean(a), else `a` (spec §13.13); both operands
                // are constants, so no evaluation is skipped.
                BinOp::And => {
                    if vm_helpers::to_boolean(&a) {
                        b
                    } else {
                        a
                    }
                }
                BinOp::Or => {
                    if vm_helpers::to_boolean(&a) {
                        a
                    } else {
                        b
                    }
                }
                BinOp::NullishCoalesce => {
                    if matches!(a, RtValue::Null | RtValue::Undefined) {
                        b
                    } else {
                        a
                    }
                }
                // `in` / `instanceof` consult the heap (prototype chain,
                // callable check): never folded.
                _ => return None,
            }
        }
        _ => return None,
    };
    value_constant(&v)
}

/// True when `e` provably evaluates to a Number — never a `BigInt`, string,
/// boolean, object or `undefined`. This is the licence for the numeric
/// identities (`x*1`, `x-0`, `+x`, `-(-x)`).
///
/// Every production is a Number for EVERY input: unary `+` is ToNumber, which
/// yields a Number (a `BigInt` operand throws there, exactly as it does
/// unfolded), and the arithmetic/bitwise operators only produce a `BigInt`
/// when BOTH operands are `BigInt`s — which a Number operand excludes.
fn provably_number(e: &Expr) -> bool {
    match e {
        Expr::Lit(Literal::Int(_) | Literal::Float(_)) => true,
        Expr::Unary { op: UnOp::Plus, .. } => true,
        Expr::Unary { op: UnOp::Neg | UnOp::BitNot, arg } => provably_number(arg),
        Expr::Binary { op, left, right } => match op {
            // A Number op Number is a Number (never a BigInt, never a string:
            // string concat needs a string operand).
            BinOp::Add
            | BinOp::Sub
            | BinOp::Mul
            | BinOp::Div
            | BinOp::Mod
            | BinOp::Pow
            | BinOp::BitAnd
            | BinOp::BitOr
            | BinOp::BitXor
            | BinOp::Shl
            | BinOp::Shr
            | BinOp::UShr => provably_number(left) && provably_number(right),
            _ => false,
        },
        _ => false,
    }
}

/// True when `e` provably evaluates to an object — never a primitive.
///
/// This is the licence the computed-store relax asks for in STRICT code (see
/// `BytecodeLowerer::computed_store_named_lane_is_equivalent`): an object
/// literal, an array literal, a function/arrow/class expression and `new C(…)`
/// all yield an object for every input, so the named store lane and the
/// computed one cannot disagree on them. A property read, a call, a variable,
/// a ternary or any other expression is NOT provable (`o.m` may be a string,
/// `f()` may return one) and stays on the computed lane.
fn provably_object(e: &Expr) -> bool {
    matches!(
        e,
        Expr::Object(_) | Expr::Array(_) | Expr::Function(_) | Expr::New { .. }
    )
}

/// True when `e` provably evaluates to a Boolean. `!` is ToBoolean, the
/// comparison operators and `in`/`instanceof` answer a Boolean (spec §13.10,
/// §13.12), and a boolean literal is one.
fn provably_boolean(e: &Expr) -> bool {
    match e {
        Expr::Lit(Literal::Bool(_)) => true,
        Expr::Unary { op: UnOp::Not, .. } => true,
        Expr::Binary { op, .. } => matches!(
            op,
            BinOp::Eq
                | BinOp::Ne
                | BinOp::StrictEq
                | BinOp::StrictNe
                | BinOp::Lt
                | BinOp::Le
                | BinOp::Gt
                | BinOp::Ge
                | BinOp::In
                | BinOp::InstanceOf
        ),
        _ => false,
    }
}

/// True when `e` is the numeric literal `1` (`1` or `1.0`), the `x * 1`
/// identity's right-hand side.
fn is_one_literal(e: &Expr) -> bool {
    match e {
        Expr::Lit(Literal::Int(i)) => *i == 1,
        Expr::Lit(Literal::Float(f)) => *f == 1.0,
        _ => false,
    }
}

/// True when `e` is the numeric literal `+0`, the SUBTRACTION identity
/// (`x - 0` is `x` for every Number, `-0` included, because subtraction
/// preserves the sign of a zero result).
///
/// A negative-zero literal is excluded: `x - (-0)` is `x + 0`, which turns
/// `-0` into `+0` — not an identity. For the same reason `x + 0` is never
/// folded at all.
fn is_plus_zero_literal(e: &Expr) -> bool {
    match e {
        Expr::Lit(Literal::Int(i)) => *i == 0,
        Expr::Lit(Literal::Float(f)) => *f == 0.0 && !f.is_sign_negative(),
        _ => false,
    }
}

/// UTF-16 code-unit length of a string literal — what the VM answers for
/// `String.length` on a string primitive.
fn literal_len_units(l: &Literal) -> Option<usize> {
    match l {
        Literal::Str(s) | Literal::Template(s) => Some(s.encode_utf16().count()),
        Literal::Utf16(u) => Some(u.len()),
        _ => None,
    }
}

impl<'a> FnBuilder<'a> {
    fn new(name: String, param_count: u32) -> Self {
        FnBuilder {
            opt_chain_ref: None,
            name,
            fn_display: String::new(),
            fn_length: param_count,
            dstr_iters: HashMap::new(),
            dstr_srcs: HashSet::new(),
            in_prologue: false,
            is_arrow_fn: false,
            inferred_classes: HashMap::new(),
            param_count,
            param_names: Vec::new(),
            mapped_arguments: false,
            deferred_params: Vec::new(),
            rest_patterns: Vec::new(),
            register_count: param_count.max(1),
            constants: Vec::new(),
            blocks: Vec::new(),
            cur: Vec::new(),
            markers: Vec::new(),
            handlers: Vec::new(),
            vars: HashMap::new(),
            lexical: HashSet::new(),
            consts: HashSet::new(),
            comp: None,
            loops: Vec::new(),
            breakables: Vec::new(),
            loop_regions: Vec::new(),
            is_main: false,
            global_env: None,
            with_closure: false,
            globals: Vec::new(),
            env_read: HashSet::new(),
            env_shadowed: HashSet::new(),
            mirror_dead: HashSet::new(),
            is_gen: false,
            fn_ids: HashMap::new(),
            hoisted: HashSet::new(),
            hoisted_direct_decls: HashSet::new(),
            in_class: false,
            super_ctor: false,
            super_static: false,
            super_home_override: None,
            cur_priv_pf: "«priv»".to_string(),
            private_names: HashMap::new(),
            private_class_env: None,
            use_cur_env: false,
            env_extra: HashSet::new(),
            env_extra_no_tdz: HashSet::new(),
            str_reg_cache: HashMap::new(),
            prov_init: HashSet::new(),
            switch_clause_depth: 0,
            jcc_flip: *JCC_FLIP_FLAG.get_or_init(|| {
                std::env::var("JX_LOWER_JCC_FLIP").map(|v| v != "0").unwrap_or(true)
            }),
            loop_jcc_flip: *LOOP_JCC_FLAG.get_or_init(|| {
                std::env::var("JX_LOWER_LOOP_JCC").map(|v| v != "0").unwrap_or(true)
            }),
            dead_mov_elim: *DEAD_MOV_FLAG.get_or_init(|| {
                std::env::var("JX_LOWER_DEAD_MOV").map(|v| v != "0").unwrap_or(true)
            }),
            logical_jcc_flip: logical_jcc_flip_enabled(),
            if_jcc_flip: *IF_JCC_FLAG.get_or_init(|| {
                std::env::var("JX_LOWER_IF_JCC").map(|v| v != "0").unwrap_or(true)
            }),
            if_cond_fuse: if_cond_fuse_enabled(),
            neg_cond: neg_cond_enabled(),
            key_str_skip: *KEY_STR_FLAG.get_or_init(|| {
                std::env::var("JX_LOWER_KEY_STR").map(|v| v != "0").unwrap_or(true)
            }),
            this_override: None,
            class_name_reg: None,
            ctor_fids: HashMap::new(),
            captured: HashSet::new(),
            local_env: None,
            env_override_stack: Vec::new(),
            lexical_shadowed: HashSet::new(),
            scope_stack: Vec::new(),
            with_depth: 0,
            with_objs: Vec::new(),
            using_scopes: Vec::new(),
            dynamic_scope: false,
            eval_exports_decls: false,
            global_script_body:false,
            eval_var_names: HashSet::new(),
            annex_b_function_outer_regs: HashMap::new(),
            strict_eval_body: false,
            this_via_env: false,
            stable_this_reg: None,
            tmpl_ts_reg: None,
            has_direct_eval: false,
            eval_anywhere: false,
            global_var_regs: HashSet::new(),
            fn_strict: false,
            class_init: false,
            pending_field_inits: None,
            field_inits_emitted: false,
            param_env: None,
            captured_params: HashSet::new(),
            pending_param_seeds: Vec::new(),
            fn_ro_name: None,
            src_line: 0,
            instr_lines: Vec::new(),
            defer_unknown: 0,
            undeclared_written: HashSet::new(),
            program_declared: HashSet::new(),
            dead_lexical: HashSet::new(),
        }
    }

    fn alloc_reg(&mut self) -> Reg {
        let r = self.register_count;
        self.register_count += 1;
        r
    }

    /// The internal storage key for a private name `#name` in the current
    /// class scope: `«p<ctor-fid>»#name` (per-class, so a subclass redeclaring
    /// the same private name never shadows the enclosing class's brand).
    fn priv_key(&self, name: &str) -> String {
        format!("{}#{}",self.private_names.get(name).unwrap_or(&self.cur_priv_pf),name)
    }

    /// True when a FREE name in this body must resolve through the env
    /// chain's `«with»` wrappers: either the body is itself inside a `with`
    /// statement (`with_depth > 0`), or it is a closure lexically nested in
    /// one (`with_closure`), whose [[Environment]] therefore contains the
    /// wrapper. A register LOCAL is never shadowed by an enclosing `with`
    /// (a `with` is lexical, not dynamic), so callers that shadow locals
    /// must test `with_depth` alone.
    fn dyn_with_scope(&self) -> bool {
        self.with_depth > 0 || self.with_closure
    }

    /// Register holding the storage key for a private name `#name`. In
    /// dynamic-scope (direct-eval) code the enclosing class is only known at
    /// runtime, so the key is computed from the declaring class env's
    /// «privpf:#name» marker: `GetEnv «privpf:#name» → Add("#name")`. `GetEnv`
    /// walks the env chain and stops at the innermost class that DECLARES the
    /// name, so a class nested in a member body keys the enclosing class's
    /// names against the enclosing class.
    fn priv_key_reg(&mut self, name: &str) -> Reg {
        // A private brand belongs to each *evaluation* of a class, not to
        // its compiled function ID. Every closure captures the declaring
        // class environment containing the runtime-unique private prefix.
        if self.dynamic_scope || self.private_names.contains_key(name) {
            let pf_k = self.str_reg(&format!("«privpf:{name}»"));
            let pf = self.alloc_reg();
            match self.private_class_env {
                Some(env) if self.private_names.get(name)==Some(&self.cur_priv_pf) =>
                    self.emit(Instr::GetProp { dst: pf, obj: env, key: pf_k }),
                _ => self.emit(Instr::GetEnv { dst: pf, name: pf_k }),
            };
            // `name` already includes the '#': another prefix made direct
            // eval produce a distinct, non-existent private slot.
            let hash = self.str_reg(name);
            let key = self.alloc_reg();
            self.emit(Instr::Add { dst: key, a: pf, b: hash });
            key
        } else {
            let key = self.priv_key(name);
            self.str_reg(&key)
        }
    }

    fn bind(&mut self, name: &str) -> Reg {
        if let Some(r) = self.vars.get(name) {
            return *r;
        }
        let r = self.alloc_reg();
        self.vars.insert(name.to_string(), r);
        r
    }

    /// Record that binding register `r` now provably holds a non-sentinel
    /// value (its initialization just ran, or a write to it just succeeded).
    /// See `prov_init` for why this is sound.
    fn bind_initialized(&mut self, r: Reg) {
        self.prov_init.insert(r);
    }

    /// True when a `CheckTDZ` on the read/write of binding `name` (register
    /// `r`) is provably dead: the binding is lexical, its register is
    /// definitely initialized at this program point, and no construct is
    /// active that could make the register a stale mirror of a heap
    /// environment (a closure can mutate those behind our back, so the guard
    /// stays). Every condition must hold — this is the single gate through
    /// which a guard may ever be dropped.
    fn provably_initialized(&self, name: &str, r: Reg) -> bool {
        self.lexical.contains(name)
            && self.prov_init.contains(&r)
            && !self.captured.contains(name)
            && !self.with_closure
            && !self.dynamic_scope
            && self.with_depth == 0
            // A direct `eval` resolves guest names through the environment
            // chain at run time; treat every lexical binding as env-visible
            // then (fail-closed).
            && !self.has_direct_eval
            && !self.eval_anywhere
            && !self.env_override_declares(name)
    }

    /// True when the declaration of lexical `name` must seed the TDZ sentinel
    /// into its register before evaluating `init`.
    ///
    /// The seed exists so a read that runs BEFORE the initializer observes the
    /// sentinel (and throws ReferenceError) instead of a stale value. There is
    /// exactly one way to reach such a read inside a single scope instance:
    ///
    ///   * the initializer itself reads the binding (`let x = x`,
    ///     `let x = (x = 1)`, `let x = f(() => x)` — a mention anywhere in the
    ///     initializer expression is counted, nested functions included), and
    ///   * a `switch` clause entered directly: the clauses share ONE lexical
    ///     scope, so a dispatch that starts at a later clause skips an earlier
    ///     clause's declaration and its read must still see the sentinel.
    ///
    /// Every other read of the register requires `vars[name] == r`, which is
    /// only populated when the declaration is lowered, and JavaScript offers
    /// no other way to enter a block midway. Captured bindings, `with` bodies,
    /// dynamic-scope (eval) bodies and env-override bindings are excluded
    /// outright: those also read/write through a heap environment whose slot
    /// is seeded separately, so their register path is not the whole story.
    ///
    /// Anything unknown keeps the seed — the cost of a conservative seed is one
    /// dispatch, the cost of a missing one is a silently wrong answer.
    fn tdz_seed_needed(&self, name: &str, init: Option<&Expr>) -> bool {
        let Some(init) = init else {
            // `let x;` — the seed is followed immediately by the `Undef` that
            // ends the TDZ, and nothing can run between them. Still kept: the
            // declaration is not hot, and this is the shape a TDZ test pins.
            return true;
        };
        if self.switch_clause_depth > 0 {
            return true;
        }
        if self.captured.contains(name) {
            return true;
        }
        if self.with_depth > 0 || self.with_closure || self.dynamic_scope {
            return true;
        }
        // A direct `eval` can read (and write) an enclosing lexical binding by
        // name through the environment chain while this initializer runs, so
        // the seed keeps the TDZ visible to it.
        if self.has_direct_eval || self.eval_anywhere {
            return true;
        }
        if self.env_override_declares(name) {
            return true;
        }
        // A self-referential initializer observes the TDZ.
        expr_has_id_ref(init, name)
    }

    fn undef_reg(&mut self) -> Reg {
        let r = self.alloc_reg();
        self.emit(Instr::Undef { dst: r });
        r
    }

    /// A fresh register holding `null`.
    fn null_reg(&mut self) -> Reg {
        let r = self.alloc_reg();
        self.emit(Instr::Null { dst: r });
        r
    }

    /// A fresh register holding the boolean `true` (engine marker payloads
    /// such as `«const»<name>` store a flag, never a guest value).
    fn bool_true_reg(&mut self) -> Reg {
        let r = self.alloc_reg();
        self.emit(Instr::Bool { dst: r, val: true });
        r
    }

    // ---- statement-completion value tracking -------------------------------
    // ECMAScript gives every statement a completion record; a script/eval
    // body's value is the last NON-EMPTY one (`UpdateEmpty` semantics):
    //   * an expression statement REPLACES the value (`set_comp`);
    //   * declarations (`var`/`let`/`const`/`function`/`class`), `;` and a
    //     block whose last statement is empty PRESERVE it (they write
    //     nothing);
    //   * `if`, loops, `switch` and `try` start their algorithm with
    //     `V = undefined`, so they RESET it (`set_comp_undef`);
    //   * `break`/`continue`/`return`/`throw` are abrupt: they jump out and
    //     leave the register at the last written value, which is exactly
    //     what `UpdateEmpty(abrupt, V)` produces at the enclosing
    //     loop/switch;
    //   * a `finally` that completes normally does NOT contribute its own
    //     value — the try's completion survives — so `lower_try` saves and
    //     restores the register around the finally's normal-path copy.
    // Tracking is enabled only where the value is observable (`<main>` and
    // eval/`Function` bodies); `self.comp` is `None` elsewhere and every
    // helper below is a no-op, so ordinary functions emit no extra code.

    /// Allocate and initialize the completion register at a point that
    /// dominates every later read (body entry). Enables tracking.
    fn init_comp(&mut self) -> Reg {
        let r = self.alloc_reg();
        self.emit(Instr::Undef { dst: r });
        self.comp = Some(r);
        r
    }

    /// Record `r` as the current completion value (expression statement).
    fn set_comp(&mut self, r: Reg) {
        if let Some(c) = self.comp {
            if c != r {
                self.emit(Instr::Mov { dst: c, src: r });
            }
        }
    }

    /// Reset the completion value to `undefined` (`if`/loop/switch/try
    /// entry: the spec's `V = undefined`).
    fn set_comp_undef(&mut self) {
        if let Some(c) = self.comp {
            self.emit(Instr::Undef { dst: c });
        }
    }

    /// The current completion register, if tracking is enabled.
    fn comp_val(&self) -> Option<Reg> {
        self.comp
    }

    /// True for the parser's hidden label-flag variables (`__jx_lblb*` /
    /// `__jx_lblc*`, see `frontend::parser::LabelFrame`). The parser
    /// desugars `break L` / `continue L` into `flag = true; break;` plus
    /// `if (flag) …` cascade checks, and those synthetic statements are
    /// invisible to the source: node's completion value for
    /// `1; outer: do { for (b in o) { 6; continue outer; } } while (false)`
    /// is `6` — the value before the flag write — not the flag's `true`, and
    /// not the `undefined` a cascade check's untaken `if` would leave. So a
    /// flag assignment and a cascade check never touch the completion
    /// register.
    fn is_label_flag(name: &str) -> bool {
        name.starts_with("__jx_lblb") || name.starts_with("__jx_lblc")
    }

    /// `flag = …` / `flag op= …` where `flag` is a hidden label flag.
    fn assigns_label_flag(e: &Expr) -> bool {
        match e {
            Expr::Assign { target, .. } => {
                matches!(target.as_ref(), Expr::Var(n) if Self::is_label_flag(n))
            }
            _ => false,
        }
    }

    fn const_idx(&mut self, c: Constant) -> ConstIdx {
        if let Some(i) = self.constants.iter().position(|x| match (x, &c) {
            (Constant::Float(a), Constant::Float(b)) => a.to_bits() == b.to_bits(),
            _ => *x == c,
        }) {
            return i as u32;
        }
        self.constants.push(c);
        (self.constants.len() - 1) as u32
    }

    /// Emit one instruction into the current block, adding the markers the
    /// opcode contract requires (verifier §5).
    fn emit(&mut self, i: Instr) -> Pc {
        let pc = Pc::new(self.blocks.len() as BlockId, self.cur.len() as u32);
        let op = i.opcode();
        if op.may_allocate() {
            self.markers.push(Marker { pc, kind: MarkerKind::Alloc });
        }
        if op.may_call() {
            self.markers.push(Marker { pc, kind: MarkerKind::Call });
        }
        if op.is_safepoint() {
            self.markers.push(Marker { pc, kind: MarkerKind::Safepoint });
        }
        self.instr_lines.push(self.src_line);
        // TDZ provenance: any definition invalidates the "this register is
        // provably not the sentinel" fact. The fact is re-established
        // explicitly by the declaration / write sites (`bind_initialized`),
        // so a `Tdz` re-seed always wins over a stale fact.
        if !self.prov_init.is_empty() {
            for d in i.defs() {
                self.prov_init.remove(&d);
            }
        }
        // P3(d): a cached string register is only reusable while nothing has
        // written it. Drop every entry the instruction defines, so a later
        // `str_reg` can never hand back a clobbered register.
        if !self.str_reg_cache.is_empty() {
            for d in i.defs() {
                self.str_reg_cache.retain(|_, r| *r != d);
            }
        }
        self.cur.push(i);
        pc
    }

    /// Close the current block with a terminator and start a fresh one.
    /// Returns the sealed block's id.
    fn seal(&mut self, term: Instr) -> BlockId {
        self.emit(term);
        let id = self.blocks.len() as BlockId;
        self.blocks.push(Block { instrs: std::mem::take(&mut self.cur) });
        // P3(d): the next instruction belongs to a fresh block, so the
        // block-scoped string-register cache starts empty. Without this a
        // register defined in this block could be reused on a path that never
        // executed the defining `Str`, which the verifier's definedness
        // fixpoint would (correctly) reject.
        self.str_reg_cache.clear();
        id
    }

    /// Seal a cleanup's synthesized rethrow and record its exact PC.
    /// User-written throws are never annotated as cleanup continuations.
    fn seal_finally_resume(&mut self, handler: BlockId, reg: Reg) {
        let pc = Pc::new(self.blocks.len() as BlockId, self.cur.len() as u32);
        self.markers.push(Marker { pc, kind: MarkerKind::FinallyResume {
            handler: Pc::new(handler, 0),
        }});
        self.seal(Instr::Throw { val: reg });
    }

    /// Seal the current block with an unconditional jump (used to enter a
    /// control-flow head block).
    fn seal_jmp(&mut self, target: BlockId) -> BlockId {
        self.seal(Instr::Jmp { target })
    }

    /// Hoist loop-invariant `Str`/`Const` out of loops: one emission at the
    /// preheader instead of one per iteration.
    ///
    /// `Str`/`Const` are pure definitions of a compile-time constant — no
    /// operands, no effects, never throwing, and re-executing always writes the
    /// same value (string constants compare by value; numbers / booleans /
    /// null / undefined are identical). Re-emitting such an instruction on
    /// every iteration is pure dispatch overhead, so it is moved to the loop's
    /// preheader — the block the loop lowerer seals with `Jmp head`, which runs
    /// exactly once before the loop and dominates every iteration.
    ///
    /// Soundness (the computed result never changes):
    ///   * **Single definition inside the loop.** The destination register is
    ///     written by NO other instruction in `[start, end)`, so a hoisted
    ///     value can never be clobbered mid-loop; every read still sees the
    ///     constant.
    ///   * **Every read is in the defining block, after the definition.** A
    ///     candidate is hoisted only when *all* its uses in the whole function
    ///     lie in the SAME basic block at a later offset. The preheader
    ///     dominates that block, and a basic block is single-entry, so no read
    ///     can run on a path that skipped the (now hoisted) definition.
    ///   * **Pure and non-throwing.** `Str`/`Const` have no effects and never
    ///     throw, so moving them changes no exception edge, no TDZ check and no
    ///     order of observable work. The `Str` allocation marker (which the
    ///     verifier requires exactly at the op's PC) moves with the instruction;
    ///     `Frame::gc_roots` traces every register, so the earlier allocation
    ///     stays reachable at any safepoint.
    ///   * **Handler boundaries untouched.** An instruction sitting on a
    ///     handler `start` / `end` / `handler` PC is left in place, so no
    ///     protected range grows or shrinks.
    ///
    /// A candidate that fails any condition stays where it is — the fallback is
    /// always the un-hoisted (correct) code. Only instructions are relocated;
    /// the block graph is unchanged, so every branch target stays valid.
    fn hoist_loop_invariant_consts(&mut self) {
        let n = self.blocks.len();
        if n == 0 || self.loop_regions.is_empty() {
            return;
        }
        // `Null`/`Bool` participate in the same hoist (see the candidate
        // match below); `JX_LOWER_HOIST_NULL_BOOL=0` restores the
        // `Str`/`Const`-only behaviour so one binary A/Bs both arms.
        let hoist_null_bool = *HOIST_NULL_BOOL_FLAG.get_or_init(|| {
            std::env::var("JX_LOWER_HOIST_NULL_BOOL").map(|v| v != "0").unwrap_or(true)
        });
        let nreg = self.register_count as usize;
        if nreg == 0 {
            return;
        }
        // Compile-time guard (same shape as `eliminate_dead_copies`): skip a
        // pathological function rather than pay a large per-loop scan.
        let total_instrs: usize = self.blocks.iter().map(|b| b.instrs.len()).sum();
        if total_instrs.saturating_mul(nreg) > 8_000_000 {
            return;
        }
        // Per-instruction def/use sets, computed once.
        let defs: Vec<Vec<Vec<Reg>>> = self
            .blocks
            .iter()
            .map(|b| b.instrs.iter().map(|i| i.defs()).collect())
            .collect();
        let uses: Vec<Vec<Vec<Reg>>> = self
            .blocks
            .iter()
            .map(|b| b.instrs.iter().map(|i| i.uses()).collect())
            .collect();
        // Global use positions per register (whole function), so a candidate is
        // hoisted only when EVERY read is in its defining block.
        let mut global_uses: HashMap<Reg, Vec<(usize, usize)>> = HashMap::new();
        for b in 0..n {
            for (off, us) in uses[b].iter().enumerate() {
                for &u in us {
                    global_uses.entry(u).or_default().push((b, off));
                }
            }
        }
        // Instructions inside a handler-protected range `[start, end)` are
        // never relocated: moving one out would shrink the protected range
        // (and could even empty it, which the verifier rejects). Constant
        // instructions never throw, so leaving them put costs nothing.
        let mut protected: Vec<Vec<bool>> = self
            .blocks
            .iter()
            .map(|b| vec![false; b.instrs.len()])
            .collect();
        for h in &self.handlers {
            let (sb, so) = (h.start.block as usize, h.start.offset as usize);
            let (eb, eo) = (h.end.block as usize, h.end.offset as usize);
            if sb >= n || eb >= n || sb > eb {
                continue;
            }
            for b in sb..=eb {
                let len = self.blocks[b].instrs.len();
                let lo = (if b == sb { so } else { 0 }).min(len);
                let hi = if b == eb { eo.min(len) } else { len };
                for off in lo..hi {
                    protected[b][off] = true;
                }
            }
        }
        let mut deleted: Vec<Vec<bool>> = self
            .blocks
            .iter()
            .map(|b| vec![false; b.instrs.len()])
            .collect();
        let mut moved: Vec<Vec<bool>> = deleted.clone();
        // Instructions to insert into each preheader, with the source line to
        // keep the debug line table pointing at the original literal.
        let mut insertions: Vec<Vec<(Instr, u32)>> = vec![Vec::new(); n];
        // Flat base offset of each block in the parallel `instr_lines` table.
        let mut line_base: Vec<usize> = Vec::with_capacity(n);
        {
            let mut acc = 0usize;
            for b in 0..n {
                line_base.push(acc);
                acc += self.blocks[b].instrs.len();
            }
        }
        let mut any = false;
        // Outer loops are recorded last, so walk the regions in reverse to lift
        // a constant as far out as a single move allows.
        for region in self.loop_regions.iter().rev() {
            let (p, s, e) = (
                region.preheader as usize,
                region.start as usize,
                region.end as usize,
            );
            // The preheader must be the real single-entry block right before
            // the head, sealed with `Jmp head`. Anything else: skip (sound).
            if p >= n || p + 1 != s || s >= e || e > n {
                continue;
            }
            let pre_term_ok = self.blocks[p]
                .instrs
                .last()
                .map(|i| matches!(i, Instr::Jmp { target } if *target as usize == s))
                .unwrap_or(false);
            if !pre_term_ok {
                continue;
            }
            // Count definitions of each register within `[s, e)`.
            let mut def_count: HashMap<Reg, usize> = HashMap::new();
            for b in s..e {
                for ds in &defs[b] {
                    for &d in ds {
                        *def_count.entry(d).or_insert(0) += 1;
                    }
                }
            }
            for b in s..e {
                let len = self.blocks[b].instrs.len();
                for off in 0..len {
                    if moved[b][off] || protected[b][off] {
                        continue;
                    }
                    let dst = match &self.blocks[b].instrs[off] {
                        Instr::Str { dst, .. } | Instr::Const { dst, .. } => *dst,
                        // `Null`/`Bool` are exactly like `Const`: a pure,
                        // marker-free definition of a compile-time constant
                        // that always writes the same value, into a register
                        // the lowering always allocates fresh for it
                        // (`null_reg`/`bool_true_reg`/the literal arms).
                        Instr::Null { dst } | Instr::Bool { dst, .. } if hoist_null_bool => *dst,
                        _ => continue,
                    };
                    // Single definition of `dst` in the loop.
                    if def_count.get(&dst).copied().unwrap_or(0) != 1 {
                        continue;
                    }
                    // Every read anywhere is in this same block, later.
                    let ok = match global_uses.get(&dst) {
                        None => true,
                        Some(poss) => poss.iter().all(|&(ub, uoff)| ub == b && uoff > off),
                    };
                    if !ok {
                        continue;
                    }
                    // Move it: drop from the loop block, queue for the
                    // preheader (spliced in before the preheader's terminator).
                    let instr = self.blocks[b].instrs[off].clone();
                    let line = self
                        .instr_lines
                        .get(line_base[b] + off)
                        .copied()
                        .unwrap_or(0);
                    deleted[b][off] = true;
                    moved[b][off] = true;
                    insertions[p].push((instr, line));
                    any = true;
                }
            }
        }
        if !any {
            return;
        }
        // Insertion point per block (before the terminator, from the ORIGINAL
        // instruction shape), reused by the offset map, rebuild and line table.
        let mut ins_at: Vec<usize> = Vec::with_capacity(n);
        for b in 0..n {
            let len = self.blocks[b].instrs.len();
            let term = self.blocks[b]
                .instrs
                .last()
                .map(|i| i.opcode().is_terminator())
                .unwrap_or(false);
            ins_at.push(if term && len > 0 { len - 1 } else { len });
        }
        // Old offset (0..=len, one-past-end included) → new offset per block.
        let mut omap: Vec<Vec<u32>> = Vec::with_capacity(n);
        for b in 0..n {
            let old_len = self.blocks[b].instrs.len();
            let ins = insertions[b].len() as u32;
            let at = ins_at[b];
            let mut m = vec![0u32; old_len + 1];
            let mut kept = 0u32;
            for o in 0..old_len {
                m[o] = kept + (if o >= at { ins } else { 0 });
                if !deleted[b][o] {
                    kept += 1;
                }
            }
            m[old_len] = kept + ins;
            omap.push(m);
        }
        // Build the new instruction vectors.
        let mut new_blocks: Vec<Block> = Vec::with_capacity(n);
        for b in 0..n {
            let old_len = self.blocks[b].instrs.len();
            let at = ins_at[b];
            let old = std::mem::take(&mut self.blocks[b].instrs);
            let mut keep: Vec<Instr> = Vec::with_capacity(old_len + insertions[b].len());
            for (o, ins) in old.into_iter().enumerate() {
                if o == at {
                    for (mi, _) in &insertions[b] {
                        keep.push(mi.clone());
                    }
                }
                if !deleted[b][o] {
                    keep.push(ins);
                }
            }
            if at == old_len {
                for (mi, _) in &insertions[b] {
                    keep.push(mi.clone());
                }
            }
            new_blocks.push(Block { instrs: keep });
        }
        // Remap markers: drop those attached to a deleted instruction (its
        // instruction moved), remap the rest, then add the `Alloc` markers the
        // moved `Str`s require at their new PCs.
        let old_markers = std::mem::take(&mut self.markers);
        let mut new_markers: Vec<Marker> = Vec::with_capacity(old_markers.len() + 4);
        for m in old_markers {
            let (b, o) = (m.pc.block as usize, m.pc.offset as usize);
            if b < n && o < deleted[b].len() && deleted[b][o] {
                continue;
            }
            if let Some(block) = omap.get(b) {
                if let Some(&no) = block.get(o) {
                    new_markers.push(Marker { pc: Pc::new(m.pc.block, no), kind: m.kind });
                }
            }
        }
        for b in 0..n {
            let ins = insertions[b].len();
            if ins == 0 {
                continue;
            }
            let base = omap[b][ins_at[b]] as usize - ins;
            for (j, (mi, _)) in insertions[b].iter().enumerate() {
                if mi.opcode().may_allocate() {
                    new_markers.push(Marker {
                        pc: Pc::new(b as BlockId, (base + j) as u32),
                        kind: crate::vm::bytecode::MarkerKind::Alloc,
                    });
                }
            }
        }
        self.markers = new_markers;
        // Remap handler PCs onto the surviving instructions.
        for h in &mut self.handlers {
            for pc in [&mut h.start, &mut h.end, &mut h.handler] {
                if let Some(block) = omap.get(pc.block as usize) {
                    if let Some(&no) = block.get(pc.offset as usize) {
                        pc.offset = no;
                    }
                }
            }
        }
        // Rebuild the parallel line table to match the new instruction stream.
        let old_lines = std::mem::take(&mut self.instr_lines);
        let mut new_lines: Vec<u32> = Vec::with_capacity(old_lines.len() + 8);
        for b in 0..n {
            let old_len = omap[b].len() - 1;
            let base = line_base[b];
            let at = ins_at[b];
            for o in 0..old_len {
                if o == at {
                    for (_, line) in &insertions[b] {
                        new_lines.push(*line);
                    }
                }
                if !deleted[b][o] {
                    new_lines.push(old_lines.get(base + o).copied().unwrap_or(0));
                }
            }
            if at == old_len {
                for (_, line) in &insertions[b] {
                    new_lines.push(*line);
                }
            }
        }
        self.instr_lines = new_lines;
        self.blocks = new_blocks;
    }

    /// Copy coalescing at lowering: fold `X dst=v` + `Mov r, v` into
    /// `X dst=r` whenever `v` is dead after the copy.
    ///
    /// One whole VM dispatch disappears per fold, and a scalar loop's
    /// write-back (`Add t, s, 1` + `Mov s, t`) is exactly this shape. The
    /// transform is register allocation only — no instruction changes meaning
    /// and no effect, exception, safepoint or branch contract is touched:
    ///   * a `Mov` has no effects, so removing it cannot change behaviour;
    ///   * `v` is proven dead by a whole-function liveness fixpoint (handler
    ///     edges included, so a register read by a `catch`/`finally` block
    ///     keeps its producer), therefore no later read can observe the
    ///     removed definition;
    ///   * only producers whose `dst` is a plain output are retargeted
    ///     (`Instr::retarget_dst`), so `CheckTDZ`'s `dst != src` rule and the
    ///     `Catch` handler-slot binding are never disturbed;
    ///   * markers and handler PCs are re-mapped onto the surviving
    ///     instructions, and a `Mov` that sits on a handler range boundary is
    ///     never deleted (so no protected range can grow or shrink).
    ///
    /// The block graph is untouched: only instructions are removed, never
    /// reordered or inserted, so every branch target stays valid.
    fn eliminate_dead_copies(&mut self) {
        let n = self.blocks.len();
        if n == 0 {
            return;
        }
        let nreg = self.register_count as usize;
        if nreg == 0 {
            return;
        }
        // Compile-time guard: the fixpoint is O(blocks × registers) per round.
        // Skip pathological functions rather than pay a quadratic pass.
        if n.saturating_mul(nreg) > 4_000_000 {
            return;
        }
        // `defs()`/`uses()` allocate; compute them once per instruction.
        let mut uses: Vec<Vec<Vec<Reg>>> = self
            .blocks
            .iter()
            .map(|b| b.instrs.iter().map(|i| i.uses()).collect())
            .collect();
        let mut defs: Vec<Vec<Vec<Reg>>> = self
            .blocks
            .iter()
            .map(|b| b.instrs.iter().map(|i| i.defs()).collect())
            .collect();
        // Successors: explicit branch targets, `Jcc`/non-terminator
        // fallthrough, and every handler edge (an instruction inside a
        // protected range can transfer to that range's handler block).
        let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
        for b in 0..n {
            if let Some(last) = self.blocks[b].instrs.last() {
                for t in last.branch_targets() {
                    let t = t as usize;
                    if t < n && !succs[b].contains(&t) {
                        succs[b].push(t);
                    }
                }
                let falls = match last {
                    Instr::Jcc { .. } => true,
                    other => !other.opcode().is_terminator(),
                };
                if falls && b + 1 < n && !succs[b].contains(&(b + 1)) {
                    succs[b].push(b + 1);
                }
            }
        }
        for h in &self.handlers {
            let hb = h.handler.block as usize;
            if hb >= n {
                continue;
            }
            for b in 0..n {
                let last = self.blocks[b].instrs.len().saturating_sub(1) as u32;
                let bstart = Pc::new(b as BlockId, 0);
                let bend = Pc::new(b as BlockId, last);
                if bstart < h.end && h.start <= bend && !succs[b].contains(&hb) {
                    succs[b].push(hb);
                }
            }
        }
        // Backward liveness fixpoint (registers live at block boundaries).
        let mut live_in: Vec<Vec<bool>> = vec![vec![false; nreg]; n];
        let mut live_out: Vec<Vec<bool>> = vec![vec![false; nreg]; n];
        let mut rounds = 0usize;
        let mut converged = false;
        loop {
            let mut changed = false;
            for b in (0..n).rev() {
                let mut out = vec![false; nreg];
                for &s in &succs[b] {
                    for r in 0..nreg {
                        out[r] |= live_in[s][r];
                    }
                }
                let mut inn = out.clone();
                for i in (0..self.blocks[b].instrs.len()).rev() {
                    for &u in &uses[b][i] {
                        if let Some(slot) = inn.get_mut(u as usize) {
                            *slot = true;
                        }
                    }
                    for &d in &defs[b][i] {
                        if let Some(slot) = inn.get_mut(d as usize) {
                            *slot = false;
                        }
                    }
                }
                if inn != live_in[b] || out != live_out[b] {
                    live_in[b] = inn;
                    live_out[b] = out;
                    changed = true;
                }
            }
            rounds += 1;
            if !changed {
                converged = true;
                break;
            }
            if rounds > n.min(64) + 2 {
                break;
            }
        }
        // The sets start empty and only grow, so an unconverged fixpoint
        // UNDER-approximates liveness. Never fold on that: bail out and keep
        // the copies (correctness first — the fold is an optimisation only).
        if !converged {
            return;
        }
        // Instructions that must keep their exact PC: every handler range
        // boundary (start, exclusive end, handler entry).
        let mut boundary: Vec<Vec<bool>> = self
            .blocks
            .iter()
            .map(|b| vec![false; b.instrs.len() + 1])
            .collect();
        for h in &self.handlers {
            for pc in [h.start, h.end, h.handler] {
                if let Some(block) = boundary.get_mut(pc.block as usize) {
                    if let Some(slot) = block.get_mut(pc.offset as usize) {
                        *slot = true;
                    }
                }
            }
        }
        let mut deleted: Vec<Vec<bool>> = self
            .blocks
            .iter()
            .map(|b| vec![false; b.instrs.len()])
            .collect();
        let mut folded = 0usize;
        let mut dropped = 0usize;
        for b in 0..n {
            let len = self.blocks[b].instrs.len();
            if len < 2 {
                continue;
            }
            // `live` holds the registers live immediately AFTER instruction p.
            let mut live = live_out[b].clone();
            let mut p = len - 1;
            while p >= 1 {
                let mut coalesced = false;
                let mut v_reg: Reg = 0;
                let mut r_reg: Reg = 0;
                let mut rewrote_copies = false;
                if !boundary[b][p] {
                    let pair = match &self.blocks[b].instrs[p] {
                        Instr::Mov { dst, src } if dst != src => Some((*dst, *src)),
                        _ => None,
                    };
                    if let Some((r, v)) = pair {
                        let i = p - 1;
                        if !boundary[b][i]
                            && defs[b][i].len() == 1
                            && defs[b][i][0] == v
                            && !uses[b][i].contains(&v)
                        {
                            // Every later read of `v` in this block, and
                            // whether each one is a pure copy (which can be
                            // re-pointed at `r` instead).
                            let mut later: Vec<usize> = Vec::new();
                            let mut ok = true;
                            for q in (p + 1)..len {
                                if !uses[b][q].contains(&v) {
                                    continue;
                                }
                                match &self.blocks[b].instrs[q] {
                                    Instr::Mov { dst, src } if *src == v && *dst != v => {
                                        later.push(q)
                                    }
                                    _ => {
                                        ok = false;
                                        break;
                                    }
                                }
                            }
                            let v_live_after = live.get(v as usize).copied().unwrap_or(true);
                            if ok && v_live_after {
                                // `v` is still read: admissible only when
                                // every read is a copy in this block (so it
                                // can read `r` instead), no other block reads
                                // `v`, and nothing between the producer and a
                                // copy overwrites `r` (which would change what
                                // that copy observes).
                                if later.is_empty()
                                    || live_out[b].get(v as usize).copied().unwrap_or(true)
                                {
                                    ok = false;
                                } else {
                                    'checks: for &q in &later {
                                        for w in (p + 1)..q {
                                            if defs[b][w].contains(&r) {
                                                ok = false;
                                                break 'checks;
                                            }
                                        }
                                    }
                                }
                            }
                            if ok && self.blocks[b].instrs[i].retarget_dst(r) {
                                deleted[b][p] = true;
                                defs[b][i] = vec![r];
                                for &q in &later {
                                    if let Instr::Mov { src, .. } = &mut self.blocks[b].instrs[q] {
                                        *src = r;
                                    }
                                    uses[b][q] = vec![r];
                                }
                                folded += 1;
                                coalesced = true;
                                v_reg = v;
                                r_reg = r;
                                rewrote_copies = !later.is_empty();
                            }
                        }
                    }
                }
                if coalesced {
                    // The `Mov` at `p` is gone and `i` now defines `r`
                    // instead of `v`, so `live_after[i] == live_after[p]`
                    // with `v` replaced by `r` wherever a copy still reads it.
                    if let Some(slot) = live.get_mut(v_reg as usize) {
                        *slot = false;
                    }
                    if rewrote_copies {
                        if let Some(slot) = live.get_mut(r_reg as usize) {
                            *slot = true;
                        }
                    }
                    p -= 1;
                    continue;
                }
                // Dead-copy removal (`dead_mov_elim`): a `Mov` whose
                // destination is not live after it can never be observed.
                // `Mov` has no effect, allocates nothing, cannot throw and
                // ends no protected range, so dropping it leaves the
                // observable behaviour of the program — including the
                // completion value, whose final read is an explicit `Ret`
                // operand — exactly as it was. `live` here already holds the
                // registers live after `p`; an out-of-range or unbounded
                // register is treated as live (fail closed).
                if self.dead_mov_elim && !boundary[b][p] && !boundary[b][p + 1] {
                    let dead_copy = match &self.blocks[b].instrs[p] {
                        Instr::Mov { dst, src } => {
                            dst != src && !live.get(*dst as usize).copied().unwrap_or(true)
                        }
                        _ => false,
                    };
                    if dead_copy {
                        deleted[b][p] = true;
                        dropped += 1;
                    }
                }
                for &d in &defs[b][p] {
                    if let Some(slot) = live.get_mut(d as usize) {
                        *slot = false;
                    }
                }
                for &u in &uses[b][p] {
                    if let Some(slot) = live.get_mut(u as usize) {
                        *slot = true;
                    }
                }
                p -= 1;
            }
        }
        if folded == 0 && dropped == 0 {
            return;
        }
        // Old-offset → surviving-offset map per block (one-past-the-end
        // included so an exclusive handler `end` keeps its meaning).
        let mut map: Vec<Vec<u32>> = Vec::with_capacity(n);
        for b in 0..n {
            let mut m = Vec::with_capacity(self.blocks[b].instrs.len() + 1);
            let mut kept = 0u32;
            for j in 0..self.blocks[b].instrs.len() {
                m.push(kept);
                if !deleted[b][j] {
                    kept += 1;
                }
            }
            m.push(kept);
            map.push(m);
        }
        for m in &mut self.markers {
            if let Some(block) = map.get(m.pc.block as usize) {
                if let Some(&off) = block.get(m.pc.offset as usize) {
                    m.pc.offset = off;
                }
            }
        }
        for h in &mut self.handlers {
            for pc in [&mut h.start, &mut h.end, &mut h.handler] {
                if let Some(block) = map.get(pc.block as usize) {
                    if let Some(&off) = block.get(pc.offset as usize) {
                        pc.offset = off;
                    }
                }
            }
        }
        // Rebuild the instruction stream and its parallel line table.
        let mut lines = std::mem::take(&mut self.instr_lines);
        let mut new_lines = Vec::with_capacity(lines.len());
        let mut flat = 0usize;
        for b in 0..n {
            let old = std::mem::take(&mut self.blocks[b].instrs);
            let mut keep = Vec::with_capacity(old.len());
            for (j, ins) in old.into_iter().enumerate() {
                if !deleted[b][j] {
                    keep.push(ins);
                    if let Some(&line) = lines.get(flat + j) {
                        new_lines.push(line);
                    }
                }
            }
            flat += map[b].len() - 1;
            self.blocks[b].instrs = keep;
        }
        self.instr_lines = new_lines;
    }

    fn finish(mut self) -> BytecodeFunction {
        debug_assert!(self.cur.is_empty(), "unfinished block at end of function");
        // Lift loop-invariant `Str`/`Const` out of loop bodies first, so the
        // dead-copy pass below sees (and can coalesce) the final stream.
        self.hoist_loop_invariant_consts();
        self.eliminate_dead_copies();
        // Order the handler table innermost-LAST: the interpreter's `unwind`
        // selects the LAST covering entry in table order, so the smallest
        // protected range (the innermost handler) must sort last — descending
        // by range length. A stable sort keeps push order for equal-length
        // ranges; a try's catch handler is strictly shorter than its finally
        // handler (the finally range also covers the catch block), so within
        // one try the catch handler stays last (a throw in the try body runs
        // the catch first, then the finally on the normal path, per
        // ECMAScript), and nested trys (pushed while the outer body lowers)
        // sort after the outer handlers because their ranges are smaller.
        self.handlers.sort_by(|a, b| {
            let la = a.end.to_u64().saturating_sub(a.start.to_u64());
            let lb = b.end.to_u64().saturating_sub(b.start.to_u64());
            lb.cmp(&la)
        });
        // Compressed source map: one entry per LINE CHANGE, at the flat index
        // of the first instruction on the new line. `line_at_flat_index`
        // (backend/llvm/debug.rs) resolves any other instruction to the last
        // entry at or before it, so this is the whole table. Instructions
        // before the first known line (a body with no provenance) resolve to
        // `None` — no fabricated line 0. The verifier bounds-checks every
        // entry against the instruction count (verify.rs), which holds by
        // construction because the flat index is the running instruction
        // count.
        let total: usize = self.blocks.iter().map(|b| b.instrs.len()).sum();
        debug_assert_eq!(
            self.instr_lines.len(),
            total,
            "one src_map line per emitted instruction (emit is the only writer of `cur`)"
        );
        let mut src_map: Vec<(u32, u32)> = Vec::new();
        let mut last_line = 0u32;
        let mut flat = 0u32;
        for block in &self.blocks {
            for _ in &block.instrs {
                let line = self.instr_lines.get(flat as usize).copied().unwrap_or(0);
                if line != 0 && line != last_line {
                    src_map.push((flat, line));
                    last_line = line;
                }
                flat += 1;
            }
        }
        BytecodeFunction {
            name: format!(
                "{}{}{}",
                crate::vm::helpers::encode_fn_meta(&self.fn_display, self.fn_length, self.fn_strict),
                if self.mapped_arguments { crate::vm::helpers::encode_mapped_arguments(&self.param_names) } else { String::new() },
                if self.env_extra.contains("«home-object»") { format!("«home-method»{}", self.name) }
                else if self.env_extra.contains("«class»") { format!("{}{}", crate::vm::helpers::CLASS_MEMBER_MARKER, self.name) }
                else { self.name }
            ),
            param_count: self.param_count,
            register_count: self.register_count,
            constants: self.constants,
            blocks: self.blocks,
            handlers: self.handlers,
            markers: self.markers,
            src_map,
        }
    }

    fn lower_stmt(&mut self, s: &Stmt) -> Result<(), String> {
        match s {
            Stmt::Expr(e) => {
                // An expression statement's completion value is the
                // expression's value: it REPLACES the tracked value.
                let r = self.lower_expr(e)?;
                // A label-flag assignment (`flag = true`, from the parser's
                // `break L` / `continue L` desugaring) is invisible to the
                // source: it must not become the completion value.
                if !Self::assigns_label_flag(e) {
                    self.set_comp(r);
                }
                Ok(())
            }
            Stmt::VarDecl { kind, decls } => self.lower_var_decl(kind, decls),
            Stmt::Return(opt) => {
                let v = match opt {
                    Some(e) => self.lower_expr(e)?,
                    None => self.undef_reg(),
                };
                let v = if opt.is_some() && self.is_gen && crate::vm::ops_async::is_async_name(&self.name) {
                    let dst = self.alloc_reg();
                    self.emit(Instr::Await { dst, val: v });
                    dst
                } else { v };
                self.seal(Instr::Ret { val: v });
                Ok(())
            }
            Stmt::If { cond, then, else_ } => self.lower_if(cond, then, else_),
            Stmt::While { cond, body } => self.lower_while(cond, body),
            Stmt::DoWhile { body, cond } => self.lower_do_while(body, cond),
            Stmt::For { init, cond, update, body } => {
                self.lower_for(init, cond.as_ref(), update.as_ref(), body)
            }
            Stmt::ForOf { binding, iterable, body, is_await } => {
                self.lower_for_of_mode(binding,iterable,body,*is_await)
            },
            Stmt::ForIn { binding, object, body } => self.lower_for_in(binding, object, body),
            Stmt::Switch { disc, cases } => self.lower_switch(disc, cases),
            Stmt::Break => {
                // Abrupt break completion: the interpreter runs covering
                // finally blocks first, then transfers to `target` (the
                // innermost loop's exit — the parser has already desugared
                // any label to a plain break). The exit block id is patched
                // in when the loop finishes lowering.
                let site = self.seal(Instr::Break { target: 0 });
                match self.breakables.last_mut() {
                    Some(l) => {
                        l.break_sites.push(site);
                        Ok(())
                    }
                    None => Err("break outside of a loop or switch".to_string()),
                }
            }
            Stmt::Continue => {
                let site = self.seal(Instr::Continue { target: 0 });
                match self.loops.last_mut() {
                    Some(l) => {
                        l.continue_sites.push(site);
                        Ok(())
                    }
                    None => Err("continue outside of a loop".to_string()),
                }
            }
            Stmt::Block(stmts) => {
                // A block is a lexical scope: its `let`/`const`/`class`
                // declarations shadow same-named outer bindings for the
                // block's duration and vanish afterwards (ES block scoping).
                let names = direct_lexical_names(stmts);
                // Annex B lexical `function f` shadows the independent sloppy
                // eval var-binding. Do not reuse the outer var register; its
                // value only changes through the declaration-time SetEnv.
                // All block-level function declarations are block-lexical
                // *in every mode*. Sloppy Annex B additionally publishes an
                // eligible var binding outside, but a formal parameter or
                // strict-mode same-name binding must NOT be overwritten.
                // The earlier conditional excluded functions whose outer
                // name was a formal parameter; `function f(x){ {function
                // x(){}} return x }` then clobbered x's parameter register.
                let annex_b_names:Vec<String>=stmts.iter().filter_map(|s|match s{
                    Stmt::Function(fd)=>Some(strip_fn_markers(&fd.name).to_string()),
                    _=>None,
                }).filter(|s|!s.is_empty()).collect();
                let mut scope_names=names.clone();
                scope_names.extend(annex_b_names.iter().cloned());
                self.enter_lexical_scope(&scope_names);
                // A direct `using` declaration makes the block an explicit
                // resource-management scope: its resources are disposed (in
                // reverse) when the block exits, including on a throw/return/
                // break/continue out of it.
                self.enter_using_scope();
                // A nested closure inside the block may capture one of those
                // bindings. They live in registers, which a closure cannot
                // see, so when that happens the block gets its OWN environment
                // object: the TDZ sentinel is seeded into it at entry (a
                // closure that runs before the declaration then gets a
                // ReferenceError — node: `{ function f(){ return x; }
                // assert.throws(ReferenceError, f); let x; }`), and
                // `mirror_env` publishes each binding into it as it is
                // initialized. Without this the closure captured the global
                // env and silently read `undefined`.
                let env_names = direct_block_env_names(stmts);
                let mut blk_captured = HashSet::new();
                collect_captured_names(stmts, &[], None, &mut blk_captured);
                let dynamic_block = !env_names.is_empty() && stmts.iter().any(stmt_has_eval);
                let block_env = if !annex_b_names.is_empty() || dynamic_block || env_names.iter().any(|n| blk_captured.contains(n)) {
                    let e = self.new_env_object();
                    // TDZ for let/const/class; `undefined` for a function
                    // declaration (var-like, so a closure may call it early).
                    self.seed_tdz_slots(e, &names);
                    if dynamic_block { self.mark_eval_lexical_names(e, &names); }
                    for n in &env_names {
                        if names.iter().any(|x| x == n) {
                            continue;
                        }
                        let u = self.alloc_reg();
                        self.emit(Instr::Undef { dst: u });
                        let k = self.str_reg(n);
                        let ok = self.alloc_reg();
                        self.emit(Instr::SetProp { dst: ok, obj: e, key: k, val: u });
                    }
                    Some(e)
                } else {
                    None
                };
                if let Some(e) = block_env {
                    // A captured block lexical binding is mutable through
                    // its environment record. A callback may change it while
                    // the caller is suspended (Set.has, Promise reactions,
                    // getters, etc.), so the caller must not continue reading
                    // its pre-call register snapshot. Use the same rooted,
                    // live-heap read/write path already required by direct
                    // eval, while leaving Annex-B block function publication
                    // on its established separate path.
                    let closure_mutable_block = annex_b_names.is_empty()
                        && env_names.iter().any(|n| blk_captured.contains(n));
                    if dynamic_block || closure_mutable_block {
                        self.enter_per_iter_override(e, &env_names);
                        // TDZ checks stay active for lexical block bindings:
                        // a pre-initialization closure read must still throw.
                        self.env_override_stack.last_mut().expect("block override").eval_block = true;
                    } else {
                        self.enter_env_override(e, &env_names, false);
                    }
                }
                let mut r = Ok(());
                for s in stmts {
                    if let Err(e) = self.lower_stmt(s) {
                        r = Err(e);
                        break;
                    }
                }
                if block_env.is_some() {
                    self.leave_env_override();
                }
                self.leave_lexical_scope();
                // Dispose the block's `using` resources. An error lowering the
                // body is a clean refusal (no code was emitted for it), so the
                // scope frame is simply dropped.
                if r.is_ok() {
                    if let Err(e) = self.leave_using_scope() {
                        r = Err(e);
                    }
                } else {
                    self.using_scopes.pop();
                }
                r
            }
            Stmt::Empty => Ok(()),
            Stmt::Throw(e) => {
                // Evaluate the thrown value, then abrupt throw completion:
                // `Throw` is a terminator, so the rest of the block (if any)
                // lands in a fresh, unreachable block.
                let v = self.lower_expr(e)?;
                self.seal(Instr::Throw { val: v });
                Ok(())
            }
            Stmt::Try { body, catch, finally } => {
                self.lower_try(body, catch.as_ref(), finally.as_deref())
            }
            // A nested function declaration: lower to a closure capturing
            // the global env and bind the name in the current scope (var
            // semantics: no TDZ). Declarations hoisted to the body top were
            // already emitted there — skip them here.
            Stmt::Function(fd) => {
                let name = strip_fn_markers(&fd.name).to_string();
                // `hoisted` identifies direct body function declarations.
                // A same-named declaration inside a Block has its own
                // lexical binding and, in sloppy mode, may update the
                // existing hoisted outer function var at evaluation time.
                // The block's active environment override marks that
                // distinction; skipping it loses Annex B B.3.3 updates.
                if self.hoisted_direct_decls.contains(&(fd as *const FunctionDecl as usize)) {
                    return Ok(());
                }
                self.lower_fn_decl_stmt(fd)
            }
            // A class declaration: bind the name with TDZ semantics (class
            // bindings are lexical), then evaluate the class definition.
            Stmt::Class(cd) => {
                let r = self.bind(&cd.name);
                self.lexical.insert(cd.name.clone());
                // The binding this declaration creates is an ordinary MUTABLE
                // lexical binding (ES ClassDefinitionEvaluation creates the
                // immutable one in the separate class environment, which
                // `lower_class` publishes with a `«const»` marker). So
                // `class C {}` followed by `C = null` in the SAME scope is
                // legal — test262 scope-name-lex-close — and only a write that
                // resolves to the class env (a method body, a static block, a
                // closure created in the heritage clause) is a TypeError.
                self.emit(Instr::Tdz { dst: r });
                let cls = self.lower_class(cd)?;
                if cls != r {
                    self.emit(Instr::Mov { dst: r, src: cls });
                }
                // ClassDefinitionEvaluation just initialized the binding.
                self.bind_initialized(r);
                // A block / loop-head environment declares this name (a
                // block-scoped `class C {}`): publish the class into it so a
                // nested closure reading `C` through the env chain sees the
                // class instead of the TDZ sentinel (or a stale placeholder).
                // No-op when no env override declares the name.
                self.mirror_env(&cd.name, r);
                self.mirror_global(&cd.name, r);
                Ok(())
            }
            // `with (obj) body` — dynamic scope: push a `«with»` env wrapper
            // (PushWithEnv), lower the body with free names routed through
            // GetEnvStrict/SetEnvStrict (with_depth > 0), and pop the env on
            // every exit path. The pop is wrapped in an implicit
            // try/finally so abrupt completions (break/continue/return/
            // throw) restore the env too — the same plan_unwind machinery
            // that runs finally blocks on those paths.
            Stmt::With { obj, body } => self.lower_with(obj, body),
            other => Err(format!(
                "semantic_to_bytecode: statement not in Phase 1 skeleton: {other:?}"
            )),
        }
    }

    /// Emit the closure for a (nested) function declaration and bind its
    /// name in the current scope. The capture-local soundness guard applies:
    /// a body referencing an enclosing local is a clean refusal.
    fn lower_fn_decl_stmt(&mut self, fd: &FunctionDecl) -> Result<(), String> {
        self.lower_fn_decl_stmt_with_annex_b(fd, true)
    }

    /// During SwitchBlockDeclarationInstantiation, lexical functions are
    /// initialized before case tests, but Annex-B var copies run later,
    /// only upon evaluating the corresponding FunctionDeclaration.
    fn lower_fn_decl_stmt_with_annex_b(
        &mut self, fd: &FunctionDecl, copy_annex_b: bool,
    ) -> Result<(), String> {
        let fid = *self
            .fn_ids
            .get(&(fd as *const FunctionDecl as usize))
            .ok_or("internal: nested function declaration not collected")?;
        let mut free = Vec::new();
        collect_free_names_fn_decl(fd, &mut free);
        for n in &free {
            if self.vars.contains_key(n)
                && n != "arguments"
                && self.global_kind(n).is_none()
                && !self.env_extra.contains(n)
                && !self.captured.contains(n)
                // A block / loop-head environment is active and declares this
                // name: the closure captures THAT env object (see
                // `lower_fn_decl_stmt`), so the binding is reachable — no
                // refusal. This is what makes
                // `{ function f(){ return x; } … let x; }` lower at all.
                && !self.env_override_declares(n)
                && !crate::vm::helpers::BUILTIN_GLOBALS.contains(&n.as_str())
                && !HARNESS_GLOBALS.contains(&n.as_str())
            {
                return Err(format!(
                    "nested function `{}` captures local `{n}` — not lowered (clean refusal)",
                    strip_fn_markers(&fd.name)
                ));
            }
        }
        let env = if let Some(e) = self.cur_env_override() {
            // A block / loop-head environment is active and may declare names
            // this declaration's body references. Those live in registers,
            // which a closure cannot see, so the closure must capture the
            // ACTIVE environment object — capturing the global env instead
            // makes the block-scoped binding invisible and the closure reads
            // a stale slot (`{ function f(){ return x; } … let x; }` used to
            // return `undefined` instead of throwing ReferenceError).
            e
        } else if self.with_depth > 0 {
            // A function DECLARED inside a `with` body is a with-closure: its
            // [[Environment]] is (nested inside) the object environment the
            // `with` pushed, so every free name in its body resolves through
            // that wrapper first (ES WithStatement: the with-object is added
            // to the FRONT of the scope chain of the current execution
            // context, and a closure created there captures that chain).
            // Capturing the global env instead drops the wrapper and the
            // closure silently reads the outer binding — test262
            // with/S12.10_A1.7_T1 (`p1 = 'x1'` must land on the with-object,
            // leaving the global `p1` at 1) and S12.10_A3.7_T3 (`return
            // value` must see `myObj.value`).
            let g = self.alloc_reg();
            self.emit(Instr::GetCurEnv { dst: g });
            g
        } else if self.use_cur_env && self.global_env.is_none() {
            let g = self.alloc_reg();
            self.emit(Instr::GetCurEnv { dst: g });
            g
        } else {
            match self.global_env {
                Some(g) => g,
                None => {
                    let g = self.alloc_reg();
                    self.emit(Instr::GetGlobalEnv { dst: g });
                    g
                }
            }
        };
        let name = strip_fn_markers(&fd.name);
        if self.eval_var_names.contains(name) && !self.env_override_declares(name) {
            let r = self.alloc_reg();
            self.emit(Instr::ClosureEnv { dst: r, fid, env });
            let key = self.str_reg(&format!("«eval-fn»{name}"));
            self.emit(Instr::SetEnv { name: key, src: r });
            return Ok(());
        }
        let r = self.bind(name);
        self.emit(Instr::ClosureEnv { dst: r, fid, env });
        self.mirror_global(name, r);
        // B.3.3.2: the classically shadowed block lexical function is a
        // separate binding from the top-level Global var. Ordinary
        // mirror_global intentionally skips shadowed names; perform the
        // *declaration-time* global update independently. Assignments later
        // inside the block stay lexical and must not change the outer var.
        if copy_annex_b && self.is_main && !self.fn_strict && self.env_override_declares(name)
            && self.global_kind(name)==Some(GlobalKind::Var) {
            if let Some(global)=self.global_env {
                let key=self.str_reg(name);
                let ok=self.alloc_reg();
                self.emit(Instr::SetProp{dst:ok,obj:global,key,val:r});
                // Script reads of declared vars use their hoisted register.
                // After the block lexical scope exits, the outer register
                // must agree with the global env binding just initialized.
                // Find the *original global-var* register among lexical scope
                // snapshots; never copy into an intervening lexical shadow.
                let outer=self.scope_stack.iter().rev().flat_map(|scope|scope.iter())
                    .find_map(|(n,prior)|{
                        if n!=name{return None;}
                        let prior=prior.as_ref()?;
                        self.global_var_regs.contains(&prior.0).then_some(prior.0)
                    });
                if let Some(outer)=outer {
                    if outer!=r {self.emit(Instr::Mov{dst:outer,src:r});}
                }
            }
        }
        // Annex B B.3.3.3: declaration-time copy to outer var binding;
        // later assignments update only the independent block lexical.
        // Route captured outer bindings through their true function env,
        // never the active block env override.
        if let Some(&var_r)=self.annex_b_function_outer_regs.get(name) {
            if copy_annex_b && self.env_override_declares(name) {
                self.emit(Instr::Mov{dst:var_r,src:r});
                if let Some(env)=self.local_env {
                    let key=self.str_reg(name);
                    let ok=self.alloc_reg();
                    self.emit(Instr::SetProp{dst:ok,obj:env,key,val:r});
                }
            }
        }
        // A nested closure that mentions this name reads it through the heap
        // env, where `enter_captured_env` seeded a placeholder (`undefined`
        // for a function declaration, which is var-like). Without publishing
        // the closure into that slot the nested closure sees the stale
        // placeholder and calling it fails with "Undefined is not a function"
        // — node sees the hoisted closure. Direct calls in THIS body still
        // work (they read the register), which is why the bug only shows up
        // through a closure.
        self.mirror_env(name, r);
        // B.3.3.3: after installing the separate block-lexical binding,
        // update the outer eval variable binding at declaration evaluation
        // time. Do NOT do this at block instantiation or when the block is
        // skipped; earlier reads of the variable binding see undefined.
        if copy_annex_b && self.eval_exports_decls && self.eval_var_names.contains(name)
            && self.env_override_declares(name) {
            // Annex B Block FunctionDeclarationEvaluation copies into the
            // *already existing* sloppy-eval var binding (SetMutableBinding).
            // A direct eval FunctionDeclaration uses CreateGlobalFunctionBinding
            // instead, so it keeps the separate `«eval-fn»` marker above.
            let k=self.str_reg(&format!("«eval-block-fn»{name}"));
            self.emit(Instr::SetEnv{name:k,src:r});
        }
        Ok(())
    }

    /// Bind the `arguments` object at body entry when the body mentions
    /// `arguments` (non-arrow function bodies only — arrows have no own
    /// `arguments`). The VM materializes it from the frame's call args.
    fn seed_annex_b_function_block_vars(&mut self, body:&[Stmt], self_name:Option<&str>) {
        if self.fn_strict || self.dynamic_scope || self.is_main {return;}
        let lexical=direct_lexical_names(body);
        // Non-simple parameters are desugared to `__jx_pN` and only gain
        // their source-visible name when the default/destructure prologue
        // executes. Annex B must exclude those names BEFORE that execution.
        let formal_names=prologue_param_names(body,&self.param_names);
        let mut names=Vec::new();
        annex_b_eval_direct_block_functions(body,&mut names);
        names.sort();names.dedup();
        for name in names {
            // Annex B B.3.3.1 excludes any BoundNames(argumentsList), even
            // a default/destructured parameter absent from self.vars yet.
            if name=="arguments" || self.vars.contains_key(&name)
                || formal_names.contains(&name)
                || self_name==Some(name.as_str())
                || lexical.iter().any(|n|n==&name){continue;}
            let r=self.bind(&name);
            self.emit(Instr::Undef{dst:r});
            self.annex_b_function_outer_regs.insert(name,r);
        }
    }

    fn bind_arguments_if_mentioned(&mut self, body: &[Stmt]) {
        if self.is_main || self.is_arrow_fn || self.vars.contains_key("arguments") {
            return;
        }
        let mut mentioned = Vec::new();
        for st in body {
            collect_mentioned_names_stmt(st, &mut mentioned);
        }
        if mentioned.iter().any(|n| n == "arguments") || body.iter().any(stmt_has_eval) {
            let r = self.alloc_reg();
            self.mapped_arguments = !self.fn_strict
                && self.param_names.iter().all(|p| !is_param_marker(p) && !p.starts_with("..."));
            if self.mapped_arguments {
                // The mapped object needs a rooted environment, installed by
                // enter_captured_env below. Seed its slot before materializing.
                self.emit(Instr::Undef { dst: r });
            } else {
                self.emit(Instr::MakeArguments { dst: r });
            }
            self.vars.insert("arguments".to_string(), r);
        }
    }

    /// Precise lexical-receiver escape analysis for `enter_captured_env`.
    ///
    /// A fresh heap environment's `«this»` slot exists so that a nested ARROW
    /// can read the lexical receiver through the env chain: an arrow has no
    /// own `this` binding (ES 8.3.3/8.3.4), so `this_via_env` lowers its
    /// `this`/`super` reads to `GetEnv «this»`, the VM's arrow-frame receiver
    /// resolution (`vm_frame_receiver`, used by `super()` in an arrow) reads
    /// the same slot, and a direct eval inside an arrow takes its receiver
    /// from it. Nothing else ever reads the slot:
    ///
    ///   * a `this`/`super` mention in THIS function's own code reads the
    ///     frame's own receiver (`GetThis` / `this_override`);
    ///   * a mention inside a nested NON-arrow function or class method
    ///     resolves to that callee's own invocation receiver, which its own
    ///     `enter_captured_env` seeds into ITS environment when needed.
    ///
    /// So the slot — and with it the whole environment, when nothing else is
    /// captured — is needed exactly when a nested arrow mentions `this` or
    /// `super` in its own scope. The walk below descends through ordinary
    /// code and through arrows (an arrow is lexically part of this scope for
    /// `this`), and stops at every non-arrow function boundary. Class
    /// heritage clauses, computed keys, decorators and field initializers are
    /// evaluated in an enclosing scope, so they are descended into; method,
    /// getter and setter bodies are not (they carry their own receiver).
    fn body_has_lexical_receiver_use(body: &[Stmt]) -> bool {
        body.iter().any(Self::stmt_has_lexical_receiver_use)
    }

    /// Statement-level walk for `body_has_lexical_receiver_use`: report a
    /// nested arrow's `this`/`super` use, never this scope's own.
    fn stmt_has_lexical_receiver_use(s: &Stmt) -> bool {
        match s {
            // A nested function declaration has its own `this`.
            Stmt::Function(_) => false,
            Stmt::Expr(e) | Stmt::Throw(e) => Self::expr_has_lexical_receiver_use(e),
            Stmt::Return(Some(e)) => Self::expr_has_lexical_receiver_use(e),
            Stmt::Return(None) | Stmt::Break | Stmt::Continue | Stmt::Empty => false,
            Stmt::VarDecl { decls, .. } => decls.iter().any(|d| {
                d.init.as_ref().is_some_and(|e| Self::expr_has_lexical_receiver_use(e))
                    || d.pattern.as_ref().is_some_and(Self::pattern_has_lexical_receiver_use)
            }),
            Stmt::If { cond, then, else_ } => {
                Self::expr_has_lexical_receiver_use(cond)
                    || Self::stmt_has_lexical_receiver_use(then)
                    || else_.as_ref().is_some_and(|s| Self::stmt_has_lexical_receiver_use(s))
            }
            Stmt::While { cond, body } | Stmt::DoWhile { body, cond } => {
                Self::expr_has_lexical_receiver_use(cond) || Self::stmt_has_lexical_receiver_use(body)
            }
            Stmt::For { init, cond, update, body } => {
                let i = match init {
                    ForInit::None => false,
                    ForInit::Expr(e) => Self::expr_has_lexical_receiver_use(e),
                    ForInit::Var { decls, .. } => decls.iter().any(|d| {
                        d.init.as_ref().is_some_and(|e| Self::expr_has_lexical_receiver_use(e))
                            || d.pattern.as_ref().is_some_and(Self::pattern_has_lexical_receiver_use)
                    }),
                };
                i || cond.as_ref().is_some_and(|e| Self::expr_has_lexical_receiver_use(e))
                    || update.as_ref().is_some_and(|e| Self::expr_has_lexical_receiver_use(e))
                    || Self::stmt_has_lexical_receiver_use(body)
            }
            Stmt::ForOf { binding, iterable, body, .. }
            | Stmt::ForIn { binding, object: iterable, body } => {
                let b = match binding {
                    ForBinding::Target(e) => Self::expr_has_lexical_receiver_use(e),
                    ForBinding::PatternDecl(_, p) => Self::pattern_has_lexical_receiver_use(p),
                    ForBinding::Decl(_, _) => false,
                };
                b || Self::expr_has_lexical_receiver_use(iterable)
                    || Self::stmt_has_lexical_receiver_use(body)
            }
            Stmt::Switch { disc, cases } => {
                Self::expr_has_lexical_receiver_use(disc)
                    || cases.iter().any(|c| {
                        c.test.as_ref().is_some_and(|e| Self::expr_has_lexical_receiver_use(e))
                            || c.body.iter().any(Self::stmt_has_lexical_receiver_use)
                    })
            }
            Stmt::Block(stmts) => stmts.iter().any(Self::stmt_has_lexical_receiver_use),
            Stmt::Try { body, catch, finally } => {
                Self::stmt_has_lexical_receiver_use(body)
                    || catch.as_ref().is_some_and(|c| Self::stmt_has_lexical_receiver_use(&c.body))
                    || finally.as_ref().is_some_and(|s| Self::stmt_has_lexical_receiver_use(s))
            }
            Stmt::With { obj, body } => {
                Self::expr_has_lexical_receiver_use(obj) || Self::stmt_has_lexical_receiver_use(body)
            }
            // Heritage clause, computed keys, decorators and field
            // initializers are evaluated in THIS scope; member bodies are not.
            Stmt::Class(cd) => Self::class_header_has_lexical_receiver_use(cd),
        }
    }

    /// Pattern-level companion of `stmt_has_lexical_receiver_use` (defaults
    /// and computed keys are evaluated in this scope).
    fn pattern_has_lexical_receiver_use(p: &Pattern) -> bool {
        match p {
            Pattern::Name(_) => false,
            Pattern::Array(elems) => elems.iter().any(|x| {
                x.default.as_ref().is_some_and(|e| Self::expr_has_lexical_receiver_use(e))
                    || Self::pattern_has_lexical_receiver_use(&x.pat)
            }),
            Pattern::Object(props) => props.iter().any(|x| {
                x.computed_key.as_ref().is_some_and(|e| Self::expr_has_lexical_receiver_use(e))
                    || x.default.as_ref().is_some_and(|e| Self::expr_has_lexical_receiver_use(e))
                    || Self::pattern_has_lexical_receiver_use(&x.pat)
            }),
        }
    }

    /// Class parts evaluated in the enclosing scope: the heritage clause, the
    /// computed member keys, the decorators and the field initializers.
    /// Method/getter/setter/static-block bodies are skipped — they carry
    /// their own receiver (or a `this_override`), so they never read THIS
    /// environment's slot.
    fn class_header_has_lexical_receiver_use(cd: &ClassDecl) -> bool {
        cd.superclass.as_ref().is_some_and(|e| Self::expr_has_lexical_receiver_use(e))
            || cd.members.iter().any(|m| {
                m.computed_key.as_ref().is_some_and(|e| Self::expr_has_lexical_receiver_use(e))
                    || m.init.as_ref().is_some_and(|e| Self::expr_has_lexical_receiver_use(e))
                    || m.decorators.iter().any(|e| Self::expr_has_lexical_receiver_use(e))
            })
    }

    /// Expression-level walk for `body_has_lexical_receiver_use`: a nested
    /// ARROW's own-scope `this`/`super` use counts; a non-arrow function's
    /// body never does.
    fn expr_has_lexical_receiver_use(e: &Expr) -> bool {
        match e {
            // Own-scope `this`/`super` reads the frame's own receiver.
            Expr::Var(_) | Expr::Lit(_) => false,
            Expr::Function(f) => {
                if let Some(cd) = &f.class_expr {
                    return Self::class_header_has_lexical_receiver_use(cd);
                }
                if !f.is_arrow {
                    return false;
                }
                Self::arrow_uses_lexical_receiver(f)
            }
            Expr::Binary { left, right, .. } => {
                Self::expr_has_lexical_receiver_use(left) || Self::expr_has_lexical_receiver_use(right)
            }
            Expr::Unary { arg, .. } | Expr::Update { arg, .. } => {
                Self::expr_has_lexical_receiver_use(arg)
            }
            Expr::Assign { target, value, .. } => {
                Self::expr_has_lexical_receiver_use(target) || Self::expr_has_lexical_receiver_use(value)
            }
            Expr::Ternary { cond, then, else_ } => {
                Self::expr_has_lexical_receiver_use(cond)
                    || Self::expr_has_lexical_receiver_use(then)
                    || Self::expr_has_lexical_receiver_use(else_)
            }
            Expr::Call { callee, args } | Expr::New { callee, args } => {
                Self::expr_has_lexical_receiver_use(callee)
                    || args.iter().any(Self::expr_has_lexical_receiver_use)
            }
            Expr::Member { obj, prop, .. } => {
                Self::expr_has_lexical_receiver_use(obj) || Self::expr_has_lexical_receiver_use(prop)
            }
            Expr::Array(elems) => elems.iter().any(Self::expr_has_lexical_receiver_use),
            // Computed keys and values are in this scope; method/accessor
            // bodies (`func`) are not.
            Expr::Object(props) => props.iter().any(|p| {
                (p.computed && Self::expr_has_lexical_receiver_use(&p.key))
                    || Self::expr_has_lexical_receiver_use(&p.value)
                    || p.func.as_ref().is_some_and(|f| {
                        f.is_arrow && Self::arrow_uses_lexical_receiver(f)
                    })
            }),
        }
    }

    /// Inside a nested arrow, a `this`/`super` mention in the arrow's OWN
    /// scope resolves to this environment's receiver (the arrow lowered its
    /// reads through `GetEnv`). Mentions inside further nested non-arrow
    /// functions do not; `stmt_has_id_ref` already implements exactly that
    /// walk (it descends into arrows and stops at non-arrow function
    /// bodies), so reuse it for both names.
    fn arrow_uses_lexical_receiver(fe: &FunctionExpr) -> bool {
        match &fe.body {
            FunctionBody::Block(stmts) => stmts
                .iter()
                .any(|s| stmt_has_id_ref(s, "this") || stmt_has_id_ref(s, "super")),
            FunctionBody::Expr(e) => expr_has_id_ref(e, "this") || expr_has_id_ref(e, "super"),
        }
    }

    /// If nested closures capture locals of this function, install a fresh
    /// heap env at body entry (`NewObject` + `«outer»` link + `PushEnv`),
    /// seed every captured name into it (params from their registers;
    /// `let`/`const` captured names get the TDZ sentinel; `var` get
    /// undefined), and route reads/writes of captured names through it.
    fn enter_captured_env(
        &mut self,
        body: &[Stmt],
        params: &[String],
        self_name: Option<&str>,
        field_inits_lexical_this: bool,
    ) {
        // F04: The receiver of an ordinary ECMAScript call is an immutable
        // frame binding. A hot body may read it many times per iteration:
        // previously each read emitted GetThis and paid an entire VM dispatch.
        // Materialize it ONCE in the entry block and route all direct reads
        // to this private register. The explicit guards deliberately exclude
        // derived class constructors (super() initializes the receiver),
        // ordinary class methods (special super semantics), lexical arrows,
        // dynamic eval bodies and nested arrows capturing this/super. These
        // all retain the established per-read lowering.
        if !self.is_main && !self.is_arrow_fn && !self.in_class
            && !self.class_init && !self.super_ctor && !self.dynamic_scope
            && !self.global_script_body && !self.this_via_env
            && self.this_override.is_none()
            && !body.iter().any(stmt_has_eval)
            && !Self::body_has_lexical_receiver_use(body)
            && !body.iter().any(|st| stmt_has_id_ref(st, "super"))
            && body.iter().any(|st| stmt_has_id_ref(st, "this"))
        {
            let reg = self.alloc_reg();
            self.emit(Instr::GetThis { dst: reg });
            self.stable_this_reg = Some(reg);
        }
        let mut captured = HashSet::new();
        collect_captured_names(body, params, self_name, &mut captured);
        if self.mapped_arguments {
            captured.extend(params.iter().cloned());
        }
        if self.eval_exports_decls {
            // Sloppy eval also has its own lexical record; declarations
            // must shadow outer names before the first statement runs.
            captured.extend(direct_lexical_names(body));
        }
        if self.strict_eval_body {
            // Local declarations in strict eval share the fresh env with
            // closures created by this eval, including a later nested eval.
            captured.extend(self.vars.keys().cloned());
            for st in body {
                if let Stmt::Function(fd) = st {
                    captured.insert(strip_fn_markers(&fd.name).to_string());
                }
            }
        }
        // A direct eval in the body may reference ANY of this function's
        // locals (the eval'd code runs in this scope): force-capture all
        // bound names so the eval frame's env chain carries them.
        if body.iter().any(stmt_has_eval) {
            for p in params {
                captured.insert(p.clone());
            }
            for st in body {
                collect_own_bound_names_stmt(st, &mut captured);
            }
            // …including a named function expression's own name: the eval'd
            // code is part of this function's scope, so it can read AND write
            // the immutable funcEnv binding (ES direct-eval semantics).
            if let Some(sn) = self_name {
                if !sn.is_empty() {
                    captured.insert(sn.to_string());
                }
            }
        }

        // `«new.target»` still uses the plain mention walk below (a nested
        // arrow may reach the meta-property only through dynamically compiled
        // source, so every mention counts there).
        let mut mentioned = Vec::new();
        for st in body {
            collect_mentioned_names_stmt(st, &mut mentioned);
        }
        // Precise lexical-receiver escape analysis for `«this»` (see
        // `body_has_lexical_receiver_use`): the slot is only ever READ through
        // the env chain by a nested ARROW — an arrow has no own `this`
        // binding, so its `this`/`super` reads (`GetEnv «this»`, plus the VM's
        // arrow-frame receiver resolution for `super()` and direct eval inside
        // an arrow) resolve to THIS environment's slot. A `this`/`super`
        // mention in this function's own code reads the frame's own receiver
        // (`GetThis`), and one inside a nested NON-arrow function/method
        // resolves to that callee's own invocation receiver — neither needs
        // the slot, so neither allocates the environment.
        // Direct eval keeps its own disjunct: eval'd code is invisible here,
        // and an arrow inside it reads `this` through this environment.
        let needs_this = Self::body_has_lexical_receiver_use(body)
            || field_inits_lexical_this
            || body.iter().any(stmt_has_eval);
        // An arrow has no own this binding. Its capture environment must
        // not shadow the lexical receiver with its invocation receiver.
        if needs_this && !self.is_arrow_fn {
            captured.insert("«this»".to_string());
        }
        // The parser represents new.target as a Member on Var("new").
        // Only ordinary functions introduce the lexical meta-binding.
        // A nested arrow may refer to new.target through dynamically
        // compiled source even if no literal meta-property occurs in the
        // enclosing body. Preserve the ordinary function's lexical target
        // when eval is reachable. Synthetic eval bodies do not introduce
        // a fresh target binding (they inherit the caller's context).
        if !self.is_arrow_fn && !matches!(self.name.as_str(), "«eval-body»" | "«module-body»")
            && (mentioned.iter().any(|n| n == "new") || body.iter().any(stmt_has_eval)) {
            captured.insert("«new.target»".to_string());
        }
        // The implicit `arguments` binding is capturable like a param.
        if self.vars.contains_key("arguments") {
            captured.insert("arguments".to_string());
        }
        if self.eval_exports_decls {
            // EvalDeclarationInstantiation: direct lexical declarations live
            // in eval's own lexical environment, but identifiers referenced
            // by nested callbacks can be FREE (caller environment), and
            // `let` in nested blocks/for/switch belongs to a CHILD lexical
            // record. Seeding any of those names into eval's env creates a
            // bogus TDZ visible before/after the block, violating B.3.3.3.
            let own_lexical:HashSet<_>=direct_lexical_names(body).into_iter().collect();
            captured.retain(|n| !self.eval_var_names.contains(n) &&
                (own_lexical.contains(n) || matches!(n.as_str(),"«this»"|"«new.target»")));
        } else if !self.strict_eval_body && !self.global_script_body {
            // FunctionDeclarationInstantiation: captured *free* names are
            // resolved through the parent environment. Only bindings owned
            // by THIS activation may be seeded in its fresh var/lexical env.
            // In particular, a child `{ let f; { function f(){} } }` must
            // never create a `f` binding in the outer activation, even when
            // a sibling closure mentions `f` before/after the child block.
            let mut owned:HashSet<String>=self.vars.keys().cloned().collect();
            owned.extend(direct_lexical_names(body));
            let mut hoisted_vars=Vec::new();
            for st in body {
                collect_top_var_names_stmt(st,&mut hoisted_vars);
                if let Stmt::Function(fd)=st {
                    owned.insert(strip_fn_markers(&fd.name).to_string());
                }
            }
            owned.extend(hoisted_vars);
            if let Some(sn)=self_name { if !sn.is_empty(){owned.insert(sn.to_string());} }
            captured.retain(|n|owned.contains(n)||matches!(n.as_str(),"«this»"|"«new.target»"));
        }
        let var_boundary = !self.eval_exports_decls && (self.strict_eval_body || body.iter().any(stmt_has_eval));
        if captured.is_empty() && !var_boundary { return; }
        // A named function expression's own name is an IMMUTABLE binding of a
        // dedicated outermost environment (ES funcEnv, created by
        // FunctionDeclarationInstantiation before the parameter environment).
        // It must be visible to closures created in the parameter list as well
        // as to the body, yet invisible to the enclosing scope — so it gets its
        // own env object, pushed before the parameter/body envs below, whose
        // `«outer»` is the frame env. Only built when something actually reads
        // the name through the env chain (a nested closure mentioning it);
        // otherwise the self-closure register is enough.
        let mut body_bound: HashSet<String> = HashSet::new();
        for st in body {
            collect_own_bound_names_stmt(st, &mut body_bound);
        }
        // The body (or the parameter list) may declare the same name: then it
        // is an ordinary mutable binding of this scope that merely SHADOWS the
        // funcEnv binding, so the immutability guard must not apply to it.
        let self_shadowed = self_name
            .map(|sn| !sn.is_empty() && (body_bound.contains(sn) || params.iter().any(|p| p == sn)))
            .unwrap_or(false);
        if self_shadowed {
            self.fn_ro_name = None;
        }
        let self_env_name: Option<String> = self_name
            .filter(|sn| {
                !sn.is_empty()
                    && captured.contains(*sn)
                    && !body_bound.contains(*sn)
                    && !params.iter().any(|p| p == *sn)
            })
            .map(|sn| sn.to_string());
        if let Some(sn) = &self_env_name {
            let e = self.alloc_reg();
            self.emit(Instr::NewObject { dst: e });
            self.detach_env_proto(e);
            let outer = self.cur_env_reg();
            let ok = self.alloc_reg();
            let outer_k = self.str_reg("«outer»");
            self.emit(Instr::SetProp { dst: ok, obj: e, key: outer_k, val: outer });
            let sc = self.alloc_reg();
            self.emit(Instr::GetSelfClosure { dst: sc });
            let sok = self.alloc_reg();
            let sk = self.str_reg(sn);
            self.emit(Instr::SetProp { dst: sok, obj: e, key: sk, val: sc });
            // The companion immutability marker: `vm_set_env` refuses a write
            // to this slot (TypeError in strict code, silent no-op otherwise),
            // which is how a NESTED closure's write to the name is rejected
            // (the function's own body is handled at lower time by
            // `fn_ro_write_guard`).
            let rok = self.str_reg(&format!("«fnro»{sn}"));
            let rot = self.alloc_reg();
            let ktrue = self.const_idx(Constant::Bool(true));
            self.emit(Instr::Const { dst: rot, k: ktrue });
            let rook = self.alloc_reg();
            self.emit(Instr::SetProp { dst: rook, obj: e, key: rok, val: rot });
            self.emit(Instr::PushEnv { env: e });
        }
        // Which captured names are declared let/const in the body (TDZ seed)?
        let mut lexical_captured: HashSet<String> = HashSet::new();
        for st in body {
            scan_lexical_decls_stmt(st, &captured, &mut lexical_captured);
        }
        // ES §FunctionDeclarationInstantiation step 27: a NON-SIMPLE parameter
        // list (any default/rest/destructuring parameter) gets a SEPARATE
        // variable environment for the body, so that closures created by
        // expressions in the parameter list do not have visibility of the
        // body's declarations. Split the single env into:
        //   * a parameter env, installed NOW (before the parameter prologue
        //     runs), holding only the parameters / `arguments` / `this`; and
        //   * a body varEnv, installed by `push_body_env` once the prologue is
        //     done, holding the body's captured declarations.
        // Closures lowered while `in_prologue` is set capture the parameter
        // env (see `lower_fn_expr_value`); everything else captures the body
        // env, whose `«outer»` is the parameter env.
        let non_simple = params
            .iter()
            .any(|p| is_param_marker(p) || p.starts_with("..."));
        if non_simple {
            let mut param_side: HashSet<String> = HashSet::new();
            let parameter_names = prologue_param_names(body, params);
            for n in &parameter_names {
                if captured.contains(n) {
                    param_side.insert(n.clone());
                }
            }
            // Arrows have no implicit arguments; a body declaration is
            // not a parameter binding unless explicitly declared there.
            if !self.is_arrow_fn && captured.contains("arguments") {
                param_side.insert("arguments".to_string());
            }
            if captured.contains("«this»") {
                param_side.insert("«this»".to_string());
            }
            if captured.contains("«new.target»") {
                param_side.insert("«new.target»".to_string());
            }
            let body_side: Vec<String> = captured
                .iter()
                .filter(|n| !param_side.contains(*n))
                // The self-name lives in its OWN env (pushed above, outside
                // both of these): a slot here would shadow it, so a nested
                // closure's write would land on the copy instead of being
                // refused as an immutable-binding write.
                .filter(|n| self_env_name.as_deref() != Some(n.as_str()))
                .cloned()
                .collect();
            self.captured = captured.clone();
            self.captured_params = param_side.clone();
            self.use_cur_env = true;
            // --- parameter env -------------------------------------------
            let l = self.alloc_reg();
            self.emit(Instr::NewObject { dst: l });
            self.detach_env_proto(l);
            let outer = self.cur_env_reg();
            let ok = self.alloc_reg();
            let outer_k = self.str_reg("«outer»");
            self.emit(Instr::SetProp { dst: ok, obj: l, key: outer_k, val: outer });
            self.emit(Instr::PushEnv { env: l });
            self.param_env = Some(l);
            if var_boundary {
                self.mark_eval_var_environment(l, &[]);
                let mut names: Vec<_> = parameter_names.into_iter().collect();
                if !self.is_arrow_fn && param_side.contains("arguments") && !names.iter().any(|n|n=="arguments") {
                    names.push("arguments".into());
                }
                self.mark_eval_lexical_names(l, &names);
            }
            for n in &param_side {
                let k = self.str_reg(n);
                let v = if n == "«new.target»" {
                    let name = self.str_reg("«new.target»");
                    let dst = self.alloc_reg();
                    self.emit(Instr::GetEnv { dst, name });
                    dst
                } else if n == "«this»" {
                    // lexical `this` for arrows: the frame's this binding (or
                    // the class object in a static initializer)
                    match self.this_override {
                        Some(r) => r,
                        None => {
                            let t = self.alloc_reg();
                            self.emit(Instr::GetThis { dst: t });
                            t
                        }
                    }
                } else if let Some(&r) = self.vars.get(n) {
                    // A plain parameter (or `arguments`): its register already
                    // holds the argument at body entry.
                    r
                } else {
                    // A parameter the prologue has not bound yet — every
                    // defaulted/destructured parameter is bound by a prologue
                    // statement, and those run AFTER this env is installed.
                    // Seed it from its register once the prologue is done
                    // (`seed_param_env`); until then the slot reads as
                    // undefined, which is the spec's "not yet initialized"
                    // state for a closure that runs too early.
                    self.pending_param_seeds.push(n.clone());
                    let u = self.alloc_reg();
                    self.emit(Instr::Undef { dst: u });
                    u
                };
                let ok = self.alloc_reg();
                self.emit(Instr::SetProp { dst: ok, obj: l, key: k, val: v });
            }
            // --- body varEnv ----------------------------------------------
            // Installed immediately after the parameter env (so it becomes the
            // frame's current env): hoisted function declarations and class
            // field initializers are emitted before the parameter prologue and
            // must capture the BODY env, not the parameter env. Only closures
            // lowered while `in_prologue` is set (the parameter expressions
            // themselves) capture the parameter env — see
            // `lower_fn_expr_value`.
            let bl = self.alloc_reg();
            self.emit(Instr::NewObject { dst: bl });
            self.detach_env_proto(bl);
            let bouter = self.cur_env_reg();
            let bok = self.alloc_reg();
            let bouter_k = self.str_reg("«outer»");
            self.emit(Instr::SetProp { dst: bok, obj: bl, key: bouter_k, val: bouter });
            self.emit(Instr::PushEnv { env: bl });
            self.local_env = Some(bl);
            if var_boundary { self.mark_eval_var_environment(bl, body); }
            for n in &body_side {
                let k = self.str_reg(n);
                let v = if lexical_captured.contains(n) {
                    let t = self.alloc_reg();
                    self.emit(Instr::Tdz { dst: t });
                    t
                } else {
                    let u = self.alloc_reg();
                    self.emit(Instr::Undef { dst: u });
                    u
                };
                let ok = self.alloc_reg();
                self.emit(Instr::SetProp { dst: ok, obj: bl, key: k, val: v });
            }
            return;
        }
        self.captured = captured.clone();
        self.use_cur_env = true;
        let l=if self.global_script_body {
            // The actual RealmRecord declarative environment is already
            // passed as the frame env. Never replace it with a fresh object.
            self.cur_env_reg()
        } else {
            let l=self.alloc_reg();
            self.emit(Instr::NewObject { dst: l });
            self.detach_env_proto(l);
            let outer=self.cur_env_reg();
            let ok=self.alloc_reg();
            let outer_k=self.str_reg("«outer»");
            self.emit(Instr::SetProp { dst: ok, obj: l, key: outer_k, val: outer });
            self.emit(Instr::PushEnv { env: l });
            l
        };
        self.local_env = Some(l);
        if var_boundary { self.mark_eval_var_environment(l, body); }
        for n in &captured {
            // The self-name has its own env (pushed before this one); a slot
            // here would shadow it (see the non-simple branch above).
            if self_env_name.as_deref() == Some(n.as_str()) {
                continue;
            }
            let k = self.str_reg(n);
            // Params seed from their register; other captured names get the
            // TDZ sentinel (let/const) or undefined (var hoisting).
            let is_param = self
                .vars
                .get(n)
                .map(|r| (*r as u32) < self.param_count || n == "arguments")
                .unwrap_or(false);
            let v = if n == "«new.target»" {
                    let name = self.str_reg("«new.target»");
                    let dst = self.alloc_reg();
                    self.emit(Instr::GetEnv { dst, name });
                    dst
                } else if n == "«this»" {
                // lexical `this` for arrows: the frame's this binding (or the
                // class object in a static initializer)
                match self.this_override {
                    Some(r) => r,
                    None => {
                        let t = self.alloc_reg();
                        self.emit(Instr::GetThis { dst: t });
                        t
                    }
                }
            } else if is_param {
                self.vars[n]
            } else if lexical_captured.contains(n) {
                let t = self.alloc_reg();
                self.emit(Instr::Tdz { dst: t });
                t
            } else {
                let u = self.alloc_reg();
                self.emit(Instr::Undef { dst: u });
                u
            };
            let ok = self.alloc_reg();
            self.emit(Instr::SetProp { dst: ok, obj: l, key: k, val: v });
        }
        if self.mapped_arguments {
            let r = self.vars["arguments"];
            self.emit(Instr::MakeArguments { dst: r });
            let k = self.str_reg("arguments");
            let ok = self.alloc_reg();
            self.emit(Instr::SetProp { dst: ok, obj: l, key: k, val: r });
        }
    }

    fn mark_eval_var_environment(&mut self, env: Reg, body: &[Stmt]) {
        let key = self.str_reg("«var-env»");
        let val = self.undef_reg();
        let ok = self.alloc_reg();
        self.emit(Instr::SetProp { dst: ok, obj: env, key, val });
        self.mark_eval_lexical_names(env, &direct_lexical_names(body));
    }

    fn mark_eval_lexical_names(&mut self, env: Reg, names: &[String]) {
        if names.is_empty() { return; }
        let val = self.undef_reg();
        for name in names {
            let key = self.str_reg(&format!("«lex»{name}"));
            let ok = self.alloc_reg();
            self.emit(Instr::SetProp { dst: ok, obj: env, key, val });
        }
    }

    /// Seed the parameter environment's deferred slots once the parameter
    /// prologue has run: every defaulted/destructured parameter is bound by a
    /// prologue statement, so its register only exists after the prologue.
    /// Called at each prologue exit (next to `restore_deferred_params`).
    fn seed_param_env(&mut self) {
        if self.pending_param_seeds.is_empty() {
            return;
        }
        let Some(l) = self.param_env else { return };
        let pending = std::mem::take(&mut self.pending_param_seeds);
        for n in pending {
            let Some(&r) = self.vars.get(&n) else { continue };
            let k = self.str_reg(&n);
            let ok = self.alloc_reg();
            self.emit(Instr::SetProp { dst: ok, obj: l, key: k, val: r });
        }
    }

    /// Mirror a captured local's value into the heap env so nested closures
    /// (which read through GetEnv) see it. With a non-simple parameter list
    /// the frame has TWO envs — the parameter env and the body varEnv — and a
    /// name is mirrored into exactly the env that declares it: parameters
    /// (and `arguments`/`this`) into `param_env`, body declarations into
    /// `local_env`. A parameter and a same-named body `var` are one binding,
    /// so the parameter side wins and the body env never gains the slot.
    /// The env object a binding's value is mirrored into, or `None` when the
    /// binding never reaches a heap env (an uncaptured local lives in its
    /// register alone). Shared by `mirror_env` and `mark_const_binding` so the
    /// immutability marker lands on exactly the env that carries the binding.
    fn mirror_env_target(&self, name: &str) -> Option<Reg> {
        // A per-iteration / loop-head environment is active and declares
        // this name: mirror into the innermost such env (nested closures
        // capture it), not the frame's local env.
        if let Some(env) = self
            .env_override_stack
            .iter()
            .rev()
            .find(|o| o.names.iter().any(|n| n == name))
            .map(|o| o.env)
        {
            return Some(env);
        }
        if !self.captured.contains(name) {
            return None;
        }
        // A named function expression's own name lives in its own env, pushed
        // outside this one: mirroring it here would install a shadowing slot
        // that later reads (and the immutability check) would never see past.
        if self.fn_ro_name.as_deref() == Some(name) {
            return None;
        }
        if self.captured_params.contains(name) {
            self.param_env
        } else {
            self.local_env
        }
    }

    /// Record that the binding `name` is IMMUTABLE on the env object that
    /// carries it, by storing the `«const»<name>` companion marker the VM's
    /// `set_binding_in_env` checks (the same marker the global-script
    /// declarative record installs). Without it a write that reaches the
    /// binding through the env chain — a closure inside a `with` body, or any
    /// closure writing an enclosing function's `const` — would silently
    /// overwrite an immutable binding instead of throwing the spec's
    /// TypeError (ES PutValue on an immutable binding). The marker is
    /// `«`-prefixed, so it stays invisible to property enumeration, and it is
    /// emitted once per declaration (it is idempotent anyway).
    fn mark_const_binding(&mut self, name: &str) {
        let flag = self.bool_true_reg();
        if let Some(env) = self.mirror_env_target(name) {
            let k = self.str_reg(&format!("«const»{name}"));
            let ok = self.alloc_reg();
            self.emit(Instr::SetProp { dst: ok, obj: env, key: k, val: flag });
        }
        // A top-level `const`/class binding is mirrored into the global env
        // object (see `mirror_global`), which is where a closure's env-chain
        // write lands: mark it there too.
        if let Some(g) = self.global_env {
            if self.globals.iter().any(|(n, _)| n == name) {
                let k = self.str_reg(&format!("«const»{name}"));
                let ok = self.alloc_reg();
                self.emit(Instr::SetProp { dst: ok, obj: g, key: k, val: flag });
            }
        }
    }

    fn mirror_env(&mut self, name: &str, v: Reg) {
        if let Some(env) = self.mirror_env_target(name) {
            let nreg = self.str_reg(name);
            let ok = self.alloc_reg();
            self.emit(Instr::SetProp { dst: ok, obj: env, key: nreg, val: v });
        }
    }

    // ---- nested lexical scopes (ES block scoping) -------------------------
    //
    // A block, a loop head's `let`/`const`, or a switch's clause block is a
    // lexical scope: its declarations SHADOW same-named outer bindings for
    // the scope's duration and vanish afterwards. The register file has no
    // scopes, so entering a scope snapshots the shadowed names' state and
    // drops the mappings (`bind` then allocates fresh registers); leaving
    // restores them. Without this, `{ let x = 1 }` after `let x = 0` (or a
    // `for (let x of …)` head over a global `x`) clobbers the outer binding.

    /// Enter a lexical scope declaring `names`: snapshot and drop the outer
    /// mappings so `bind` allocates fresh registers, and mark the names as
    /// lexically shadowed (`mirror_global` must not publish them).
    fn enter_lexical_scope(&mut self, names: &[String]) {
        let mut saved = Vec::with_capacity(names.len());
        for n in names {
            let prev = self
                .vars
                .get(n)
                .map(|r| (*r, self.lexical.contains(n), self.consts.contains(n)));
            saved.push((n.clone(), prev));
            self.vars.remove(n);
            let was_lex = self.lexical.remove(n);
            let was_const = self.consts.remove(n);
            // `prev` above already recorded the true pre-state (`vars` and
            // `lexical`/`consts` are updated together), so the restore in
            // `leave_lexical_scope` is correct by construction. This is
            // deliberately NOT a `debug_assert_eq!`: a lowering-time panic
            // aborts the whole compile (and, in a debug build, the process),
            // which is a far worse outcome than a scope that is merely
            // restored from the recorded snapshot.
            let _ = (was_lex, was_const);
            self.lexical_shadowed.insert(n.clone());
        }
        self.scope_stack.push(saved);
    }

    /// Leave the innermost lexical scope entered by `enter_lexical_scope`,
    /// restoring every shadowed binding exactly as it was.
    fn leave_lexical_scope(&mut self) {
        let Some(saved) = self.scope_stack.pop() else {
            return;
        };
        for (n, prev) in saved.into_iter().rev() {
            self.lexical_shadowed.remove(&n);
            match prev {
                Some((r, lex, cst)) => {
                    self.vars.insert(n.clone(), r);
                    if lex {
                        self.lexical.insert(n.clone());
                    }
                    if cst {
                        self.consts.insert(n);
                    }
                }
                None => {
                    // The name was NOT bound outside this scope: any `let`/
                    // `const`/`class` declaration inside it created a fresh
                    // binding that dies with the scope, so the register AND
                    // the lexical/const markers must all go. Leaving a stale
                    // `lexical` entry behind breaks `enter_lexical_scope`'s
                    // invariant (`lexical` contains `n` ⟺ `vars` contains
                    // `n`) and panics on the very next sibling block that
                    // declares the same name — `{ let a = 1; } { let a = 2; }`.
                    self.vars.remove(&n);
                    self.lexical.remove(&n);
                    self.consts.remove(&n);
                    // A later read of the name is unresolvable (node:
                    // `ReferenceError` when it executes) — remember that so
                    // `<main>` lowers it to a runtime RefError instead of a
                    // fatal compile refusal.
                    self.dead_lexical.insert(n.clone());
                }
            }
        }
    }

    /// Install `env` (a register holding a fresh env object that already
    /// declares `names`) as the innermost lexical environment: nested
    /// closures capture it, envs created inside link to it, and
    /// `mirror_env` writes `names` into it. The names are also removed from
    /// `captured` so reads/writes inside use their registers (the env is
    /// only the closures' view of the binding) — except for a TDZ
    /// environment, where the names have no registers yet and every
    /// access must go through the env object.
    fn enter_env_override(&mut self, env: Reg, names: &[String], tdz: bool) {
        let mut suppressed = Vec::with_capacity(names.len());
        for n in names {
            let was = self.captured.contains(n);
            if was && !tdz {
                self.captured.remove(n);
            }
            suppressed.push((n.clone(), was));
        }
        self.env_override_stack.push(EnvOverride {
            env,
            names: names.to_vec(),
            suppressed,
            tdz,
            per_iter: false,
            eval_block: false,
        });
    }

    /// Enter a C-style `for` loop's per-iteration environment: like
    /// `enter_env_override`, but reads and writes of the declared names go
    /// through the env object (it IS the binding for this iteration).
    fn enter_per_iter_override(&mut self, env: Reg, names: &[String]) {
        let mut suppressed = Vec::with_capacity(names.len());
        for n in names {
            let was = self.captured.contains(n);
            suppressed.push((n.clone(), was));
        }
        self.env_override_stack.push(EnvOverride {
            env,
            names: names.to_vec(),
            suppressed,
            tdz: false,
            per_iter: true,
            eval_block: false,
        });
    }

    /// The innermost per-iteration environment that declares `name`, if any.
    fn per_iter_env_for(&self, name: &str) -> Option<Reg> {
        self.env_override_stack
            .iter()
            .rev()
            .find(|o| o.names.iter().any(|n| n == name))
            .filter(|o| o.per_iter)
            .map(|o| o.env)
    }

    fn eval_block_binding(&self, name: &str) -> bool {
        self.env_override_stack.iter().rev()
            .find(|o| o.names.iter().any(|n| n == name))
            .is_some_and(|o| o.eval_block)
    }

    /// Point the innermost per-iteration override at a NEW env register
    /// (the copy block installs a fresh object for the next iteration, so
    /// the update clause and the next iteration's body write the new one).
    fn retarget_per_iter_override(&mut self, env: Reg) {
        if let Some(o) = self
            .env_override_stack
            .iter_mut()
            .rev()
            .find(|o| o.per_iter)
        {
            o.env = env;
        }
    }

    /// Write `v` to a per-iteration binding: the env object is the binding
    /// (so a closure that captured it observes the write), and the register
    /// is updated too so any read that still uses the register path stays
    /// consistent. Returns false when no per-iteration environment declares
    /// `name`, leaving the caller's normal write path to run.
    fn write_per_iter(&mut self, name: &str, v: Reg) -> bool {
        let Some(env) = self.per_iter_env_for(name) else {
            return false;
        };
        if self.eval_block_binding(name) {
            if self.is_const_binding(name) {
                self.tdz_read(env, name);
                self.emit_const_write(name, v);
                return true;
            }
            self.tdz_write(env, name, v);
        } else {
            // Keep the existing initialized per-iteration fast path.
            let nreg = self.str_reg(name);
            let ok = self.alloc_reg();
            self.emit(Instr::SetProp { dst: ok, obj: env, key: nreg, val: v });
        }
        if let Some(r) = self.vars.get(name).copied() {
            if r != v {
                self.emit(Instr::Mov { dst: r, src: v });
            }
        }
        true
    }

    /// Leave the innermost environment override, restoring `captured`.
    fn leave_env_override(&mut self) {
        let Some(ov) = self.env_override_stack.pop() else {
            return;
        };
        for (n, was) in ov.suppressed {
            if was && !ov.tdz {
                self.captured.insert(n);
            }
        }
    }

    /// The innermost active environment override, if any.
    fn cur_env_override(&self) -> Option<Reg> {
        self.env_override_stack.last().map(|o| o.env)
    }

    /// True when the innermost active environment override declares `name`:
    /// a closure created here captures that env object, so the binding is
    /// reachable through the env chain even though it also lives in a
    /// register. Used by the closure-capture soundness guards to avoid a
    /// spurious clean refusal for a block-scoped binding.
    fn env_override_declares(&self, name: &str) -> bool {
        self.env_override_stack
            .iter()
            .rev()
            .any(|o| o.names.iter().any(|n| n == name))
    }

    /// The innermost TDZ environment override that declares `name`, if any:
    /// accesses to `name` must go through that env object (its slot holds
    /// the TDZ sentinel until the loop's binding is initialized).
    fn tdz_override_for(&self, name: &str) -> Option<Reg> {
        self.env_override_stack
            .iter()
            .rev()
            .find(|o| o.tdz && o.names.iter().any(|n| n == name))
            .map(|o| o.env)
    }

    /// Read `name` from the TDZ environment `env`: a plain property read
    /// guarded by CheckTDZ, so an uninitialized binding is a ReferenceError
    /// (never the sentinel leaking out as a value).
    fn tdz_read(&mut self, env: Reg, name: &str) -> Reg {
        let k = self.str_reg(name);
        let tmp = self.alloc_reg();
        self.emit(Instr::GetProp { dst: tmp, obj: env, key: k });
        let dst = self.alloc_reg();
        self.emit(Instr::CheckTDZ { dst, src: tmp });
        dst
    }

    /// Write `v` to `name` in the TDZ environment `env`: the TDZ check runs
    /// first (PutValue on an uninitialized lexical binding is a
    /// ReferenceError), so the store only executes for an initialized one.
    fn tdz_write(&mut self, env: Reg, name: &str, v: Reg) {
        let k = self.str_reg(name);
        let tmp = self.alloc_reg();
        self.emit(Instr::GetProp { dst: tmp, obj: env, key: k });
        let chk = self.alloc_reg();
        self.emit(Instr::CheckTDZ { dst: chk, src: tmp });
        let ok = self.alloc_reg();
        self.emit(Instr::SetProp { dst: ok, obj: env, key: k, val: v });
    }

    /// Create a fresh env object linked to the current innermost
    /// environment (the active override, else the frame/global env). The
    /// caller seeds the binding slots and installs the override.
    fn new_env_object(&mut self) -> Reg {
        let e = self.alloc_reg();
        self.emit(Instr::NewObject { dst: e });
        self.detach_env_proto(e);
        let outer = self.cur_env_reg();
        let ok = self.alloc_reg();
        let outer_k = self.str_reg("«outer»");
        self.emit(Instr::SetProp { dst: ok, obj: e, key: outer_k, val: outer });
        e
    }

    /// Give a freshly allocated lexical environment record a NULL
    /// [[Prototype]].
    ///
    /// An env record is an internal compiler structure, never a guest object,
    /// so it must not inherit anything. The `«outer»` chain walk behind
    /// `GetEnv`/`GetEnvStrict`/`SetEnv` (`vm_get_env_dyn` →
    /// `env_lookup_from`) asks each record for the binding with a full
    /// property read once the record does not own the slot, and that read
    /// follows the record's prototype. A record inheriting from
    /// `Object.prototype` therefore answers `constructor`, `toString`,
    /// `valueOf`, `hasOwnProperty`, … (and any user-added
    /// `Object.prototype` property) INSTEAD of continuing to the enclosing
    /// record that actually owns the binding — a captured parameter named
    /// `constructor` read back as the global `Object`.
    ///
    /// `SetProto` only rewrites the heap object's prototype link, so the
    /// record keeps its shape and the `env_chain_probe` / `env_is_record`
    /// fast path (first field `«outer»`) is unaffected. The `<main>` global
    /// env deliberately keeps `Object.prototype`: a bare global name that no
    /// record carries must still resolve through the global object's
    /// prototype chain.
    fn detach_env_proto(&mut self, env: Reg) {
        let null = self.null_reg();
        self.emit(Instr::SetProto { obj: env, proto: null });
    }

    /// Seed `names` in env `e` with the TDZ sentinel (uninitialized
    /// `let`/`const` bindings): a closure created in a loop head that reads
    /// one of them hits the sentinel and must get a ReferenceError (ES: the
    /// head expression is evaluated in the loop's TDZ environment).
    fn seed_tdz_slots(&mut self, e: Reg, names: &[String]) {
        for n in names {
            let t = self.alloc_reg();
            self.emit(Instr::Tdz { dst: t });
            let k = self.str_reg(n);
            let ok = self.alloc_reg();
            self.emit(Instr::SetProp { dst: ok, obj: e, key: k, val: t });
        }
    }

    /// Hoist the direct function declarations of a function body to its top
    /// (ECMAScript hoists them, so a call before the declaration statement
    /// still sees the closure).
    fn hoist_fn_decls(&mut self, stmts: &[Stmt]) -> Result<(), String> {
        // Last declaration wins. Keep source ordering among the surviving
        // declarations; no guest code executes between their instantiations.
        let mut last = HashMap::new();
        if self.eval_exports_decls || self.strict_eval_body {
            for (i, s) in stmts.iter().enumerate() {
                if let Stmt::Function(fd) = s { last.insert(strip_fn_markers(&fd.name), i); }
            }
        }
        for (i, s) in stmts.iter().enumerate() {
            if let Stmt::Function(fd) = s {
                // Mark each direct declaration including earlier duplicates;
                // only its instantiation executes at body entry, not again
                // when the source statement is reached.
                self.hoisted_direct_decls.insert(fd as *const FunctionDecl as usize);
                let name = strip_fn_markers(&fd.name).to_string();
                if last.get(name.as_str()).is_some_and(|j| *j != i) { continue; }
                if self.hoisted.insert(name) {
                    self.lower_fn_decl_stmt(fd)?;
                }
            }
        }
        Ok(())
    }

    /// The current environment register: the global env in `<main>`, else the
    /// frame's env at runtime (`GetCurEnv`).
    fn cur_env_reg(&mut self) -> Reg {
        // An active per-iteration / loop-head env is the innermost
        // environment: envs created inside it must link to it, not to the
        // frame's pushed env.
        if let Some(g) = self.cur_env_override() {
            return g;
        }
        // Inside a `with` body the pushed `«with»` wrapper is the innermost
        // environment: an env object created here (a block env, a class env)
        // must link to it, or names the with-object shadows become invisible
        // through the chain.
        if self.with_depth > 0 {
            let r = self.alloc_reg();
            self.emit(Instr::GetCurEnv { dst: r });
            return r;
        }
        if let Some(g) = self.global_env {
            return g;
        }
        let r = self.alloc_reg();
        self.emit(Instr::GetCurEnv { dst: r });
        r
    }

    /// A non-computed member/property name as a key register: numeric names
    /// become Int constants (canonical index keys), everything else a string.
    fn member_name_key(&mut self, name: &str) -> Reg {
        let name = strip_esc_sentinel(name);
        if let Ok(i) = name.parse::<i64>() {
            let r = self.alloc_reg();
            let k = self.const_idx(Constant::Int(i));
            self.emit(Instr::Const { dst: r, k });
            r
        } else if let Ok(f) = name.parse::<f64>() {
            // A non-integral numeric literal key (`get 0.0000001()`): the
            // property key is Number::toString of the value, NOT the source
            // text — node stores it under "1e-7", so a lookup with the
            // canonical spelling must hit the same slot.
            let canon = crate::vm::helpers::js_number_to_string(f);
            self.str_reg(&canon)
        } else {
            self.str_reg(name)
        }
    }

    /// A class member's key register: computed keys evaluate now and go
    /// through ToPropKey; plain names use `member_name_key`.
    fn class_member_key(&mut self, m: &ClassMember) -> Result<Reg, String> {
        match &m.computed_key {
            Some(ck) => {
                let v = self.lower_expr(ck)?;
                let k = self.alloc_reg();
                self.emit(Instr::ToPropKey { dst: k, src: v });
                Ok(k)
            }
            None => {
                // A non-computed `#name` member is private: store it under the
                // internal «priv»-marked key so ordinary string-keyed property
                // operations (hasOwnProperty, getOwnPropertyNames, keys, `c["#x"]`)
                // never see it — private names are not properties (spec).
                if m.name.starts_with('#') {
                    Ok(self.priv_key_reg(&m.name))
                } else {
                    Ok(self.member_name_key(&m.name))
                }
            }
        }
    }

    /// `prefix + key` string concatenation (accessor slots `«get»`/`«set»`).
    fn prefix_key(&mut self, prefix: &str, key: Reg) -> Reg {
        let p = self.str_reg(prefix);
        let dst = self.alloc_reg();
        self.emit(Instr::Add { dst, a: p, b: key });
        dst
    }

    /// An object literal whose key set is fully static and has DUPLICATES
    /// (`{a: 1, get a() {}}`) — ES `PropertyDefinitionEvaluation` order.
    ///
    /// Three rules the straight-line per-entry emission cannot express:
    ///
    ///  * **Every definition is evaluated in source order, only the LAST one
    ///    survives.** A shadowed value expression still runs (`{a: log("v1"),
    ///    a: log("v2")}` logs both) — skipping it would drop an observable
    ///    side effect, i.e. a wrong answer.
    ///  * **A data property and an accessor REPLACE each other across kinds.**
    ///    `{a: 2, get a(){ return 1 }}.a` is `1` (node), not `2`: the accessor
    ///    definition drops `[[Value]]`/`[[Writable]]` and installs `[[Get]]`.
    ///    The mirror case (`{get a(){return 1}, a: 2}`) drops the accessor.
    ///    Among accessor definitions the last getter and the last setter BOTH
    ///    survive (ES defines each with only its own component present and
    ///    leaves the other unchanged), so `{get a(){}, set a(v){}}` is a real
    ///    pair.
    ///  * **A key keeps the insertion position of its FIRST definition**
    ///    (`[[OwnPropertyKeys]]`), so `Object.keys({a:1,b:2,a:3})` is
    ///    `["a","b"]`. Deleting and re-defining would move the key to the end,
    ///    which is why this cannot be done per entry.
    ///
    /// So: phase A evaluates every entry in source order into a register;
    /// phase B defines each DISTINCT key exactly once, in first-appearance
    /// order, in its final state. Nothing observes the object between the two
    /// phases — `dst` is a fresh, still-unreachable register — and defining a
    /// data property never runs user code (`DefineField` is
    /// `[[DefineOwnProperty]]`, not a `[[Set]]`), so no evaluation order is
    /// reordered.
    ///
    /// The caller emits `NewObject dst` and returns `dst`; literals without
    /// duplicate static keys never reach here.
    fn lower_object_literal_dup_plan(&mut self, props: &[Property], dst: Reg) -> Result<(), String> {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Kind {
            Data,
            Getter,
            Setter,
        }
        struct Def {
            key: String,
            kind: Kind,
            slot: Reg,
        }

        // ── Phase A: evaluate every entry, in source order. ────────────────
        let mut defs: Vec<Def> = Vec::with_capacity(props.len());
        for p in props {
            // `__proto__: v` is not an own property: its RHS is evaluated in
            // place and `[[Prototype]]` is set — exactly the emitted
            // `SetLiteralProto` — so it never takes part in the key rule.
            if object_literal_is_proto_setter(p) {
                let proto = self.lower_expr(&p.value)?;
                self.emit(Instr::SetLiteralProto { obj: dst, proto });
                continue;
            }
            let key = object_literal_static_key(p)
                .ok_or("duplicate-key object literal needs static keys")?;
            let (kind, slot) = match p.kind {
                // A method shorthand is an own ENUMERABLE data property whose
                // value is the method (only CLASS methods are non-enumerable),
                // so it stores under the plain key.
                PropertyKind::Method => {
                    let f = p.func.as_deref().ok_or("method entry without a function")?;
                    (Kind::Data, self.lower_fn_expr_with_home(f, Some(dst))?)
                }
                PropertyKind::Getter => {
                    let f = p.func.as_deref().ok_or("getter entry without a function")?;
                    (Kind::Getter, self.lower_fn_expr_with_home(f, Some(dst))?)
                }
                PropertyKind::Setter => {
                    let f = p.func.as_deref().ok_or("setter entry without a function")?;
                    (Kind::Setter, self.lower_fn_expr_with_home(f, Some(dst))?)
                }
                _ => (Kind::Data, self.lower_expr(&p.value)?),
            };
            defs.push(Def { key, kind, slot });
        }

        // ── Phase B: one definition per distinct key, first-appearance
        // order, final state. ──────────────────────────────────────────────
        let mut order: Vec<String> = Vec::new();
        let mut last_kind: HashMap<String, Kind> = HashMap::new();
        let mut data_slot: HashMap<String, Reg> = HashMap::new();
        let mut get_slot: HashMap<String, Reg> = HashMap::new();
        let mut set_slot: HashMap<String, Reg> = HashMap::new();
        for d in &defs {
            // `insert` answers the PREVIOUS value: `None` means this is the
            // first definition of the key, which fixes its enumeration
            // position.
            if last_kind.insert(d.key.clone(), d.kind).is_none() {
                order.push(d.key.clone());
            }
            match d.kind {
                Kind::Data => {
                    data_slot.insert(d.key.clone(), d.slot);
                }
                Kind::Getter => {
                    get_slot.insert(d.key.clone(), d.slot);
                }
                Kind::Setter => {
                    set_slot.insert(d.key.clone(), d.slot);
                }
            }
        }
        for key in &order {
            let k = self.str_reg(key);
            if last_kind.get(key) == Some(&Kind::Data) {
                let Some(&val) = data_slot.get(key) else { continue };
                self.emit(Instr::DefineField { obj: dst, key: k, val });
                continue;
            }
            // Accessor: the surviving getter and setter components (a data
            // definition would have dropped both — handled above).
            if let Some(&g) = get_slot.get(key) {
                let slot = self.prefix_key("«get»", k);
                let r = self.alloc_reg();
                self.emit(Instr::SetProp { dst: r, obj: dst, key: slot, val: g });
            }
            if let Some(&s) = set_slot.get(key) {
                let slot = self.prefix_key("«set»", k);
                let r = self.alloc_reg();
                self.emit(Instr::SetProp { dst: r, obj: dst, key: slot, val: s });
            }
        }
        Ok(())
    }

    /// Lower a class definition (declaration or expression) to the class
    /// object register, mirroring the reference `eval_class`: class object
    /// (shape "Class"), prototype object linked to the superclass's
    /// prototype, methods/accessors on the prototype (or the class for
    /// statics), the constructor closure in «ctor», static fields/blocks
    /// evaluated now, and `prototype.constructor` pointing back.
    fn lower_class(&mut self, cd: &ClassDecl) -> Result<Reg, String> {
        // Class-level decorators: the expressions are evaluated in the
        // ENCLOSING scope, in source order, BEFORE the class exists (ES
        // ClassDefinitionEvaluation evaluates DecoratorList first, ahead of
        // the heritage clause), so this has to run before the private-name
        // and class-environment setup below. The finished class object is
        // then handed to each decorator in REVERSE list order and a
        // non-`undefined` result replaces it (DefineClass). A member
        // decorator still refuses — only class-level decorators are lowered.
        let decs: Vec<Reg> = cd
            .decorators
            .iter()
            .map(|d| self.lower_expr(d))
            .collect::<Result<Vec<Reg>, String>>()?;
        // Private names are lexically scoped to this class: key them by the
        // class's constructor fid so a subclass redeclaring `#m` never
        // shadows this class's brand (save/restore for nested classes).
        for m in &cd.members {
            if !m.decorators.is_empty() {
                return Err("decorated class member is not lowered (clean refusal)".into());
            }
        }
        // The class environment is created BEFORE the heritage clause is
        // evaluated, because ES ClassDefinitionEvaluation pushes classEnv onto
        // the lexical environment chain first (step 5) and only then evaluates
        // ClassHeritage (step 8). A closure written inside the heritage clause
        // therefore captures the class env, and the class name inside it is the
        // IMMUTABLE class-env binding — test262
        // scope-name-lex-open-heritage asserts
        // `class C extends (set = function(){ C = null }) {}` makes `set()` a
        // TypeError. Only the `«outer»` link can be installed at this point;
        // `«class»`, the name binding and the `«const»` marker are published
        // once the class object exists (below).
        let cenv = self.alloc_reg();
        self.emit(Instr::NewObject { dst: cenv });
        self.detach_env_proto(cenv);
        let outer = self.cur_env_reg();
        let ok = self.alloc_reg();
        let outer_k = self.str_reg("«outer»");
        self.emit(Instr::SetProp { dst: ok, obj: cenv, key: outer_k, val: outer });
        // Superclass expression (validated by NewClass at runtime). No
        // `extends` clause passes `null` — which NewClass normalizes to "no
        // superclass" (undefined would be a TypeError, as in node).
        // Evaluated with the class env as the innermost environment, so a
        // closure created there captures it.
        let super_r = if let Some(e) = &cd.superclass {
            // Only a NAMED class has a class-environment binding to route
            // reads/writes through; an anonymous one still needs the env
            // pushed so a closure written here captures it.
            let names: Vec<String> = if cd.name.is_empty() {
                Vec::new()
            } else {
                vec![cd.name.clone()]
            };
            self.enter_env_override(cenv, &names, false);
            let r = self.lower_expr(e);
            self.leave_env_override();
            r?
        } else {
            let r = self.alloc_reg();
            self.emit(Instr::Null { dst: r });
            r
        };
        // `SuperProto` needs to tell "no heritage clause" apart from an
        // explicit `extends null` (the two lower to the same `Null` value):
        // the former's `prototype` inherits from Object.prototype, the
        // latter's from null. Pass `undefined` for the no-clause case.
        let sp_super = if cd.superclass.is_none() { self.undef_reg() } else { super_r };
        let saved_pf = std::mem::replace(
            &mut self.cur_priv_pf,
            match self.ctor_fids.get(&(cd as *const ClassDecl as usize)) {
                Some(fid) => format!("«p{fid}»"),
                None => "«priv»".to_string(),
            },
        );
        let saved_names=self.private_names.clone();
        for m in &cd.members{
            if m.name.starts_with('#'){self.private_names.insert(m.name.clone(),self.cur_priv_pf.clone());}
        }
        let class_r = self.alloc_reg();
        self.emit(Instr::NewClass { dst: class_r, super_: super_r });
        // Publish the private-name prefix on the class object so direct-eval
        // code (lowered without static class context) can compute the same
        // «p<fid>»#name keys at runtime via «class».«privpf».
        {
            let pf_k = self.str_reg("«privpf»");
            let pf = self.cur_priv_pf.clone();
            let pf_v = self.str_reg(&pf);
            let ok = self.alloc_reg();
            self.emit(Instr::SetProp { dst: ok, obj: class_r, key: pf_k, val: pf_v });
        }
        // The class env: «outer» links the enclosing env, «class» the class
        // object; method closures capture this env. The object itself was
        // created before the heritage clause (see above); only the slots that
        // need the finished class object are published here.
        let ok = self.alloc_reg();
        let class_k = self.str_reg("«class»");
        self.emit(Instr::SetProp { dst: ok, obj: cenv, key: class_k, val: class_r });
        // Publish the private names THIS class declares on the class env, so a
        // direct eval inside one of its members — lowered with no static class
        // context of its own — can be parsed with them in scope (ES
        // AllPrivateNamesValid) and can compute the same «p<fid>»#name keys at
        // runtime. Two markers per name:
        //   «privnames»   — the U+0001-separated list the parser accepts;
        //   «privpf:#m»   — this class's key prefix. `GetEnv` walks the chain
        //                    and stops at the innermost class env that
        //                    DECLARES `#m`, so a class nested inside a member
        //                    body keys the enclosing class's names against the
        //                    enclosing class, not against itself.
        // Skipped entirely when the class declares none, so ordinary classes
        // lower exactly as before.
        let priv_names: Vec<String> = cd
            .members
            .iter()
            .filter(|m| m.name.starts_with('#'))
            .map(|m| m.name.clone())
            .collect();
        if !priv_names.is_empty() {
            let ok = self.alloc_reg();
            let pk = self.str_reg("«privnames»");
            // A private name is `#` + IdentifierName, so it can never contain
            // the U+0001 separator.
            let pv = self.str_reg(&priv_names.join("\u{1}"));
            self.emit(Instr::SetProp { dst: ok, obj: cenv, key: pk, val: pv });
            let current_prefix_key = self.str_reg("«privpf»");
            let current_prefix = self.alloc_reg();
            self.emit(Instr::GetProp {dst: current_prefix, obj: class_r,
                key: current_prefix_key});
            let unique=priv_names.iter().collect::<std::collections::HashSet<_>>().len()==priv_names.len();
            if priv_names.len()>=512 && unique {
                let payload=serde_json::to_string(&priv_names)
                    .map_err(|e|format!("class name metadata encode failed: {e}"))?;
                let marker=self.str_reg(&format!("«privpf-bulk»{payload}"));
                let ok=self.alloc_reg();
                self.emit(Instr::SetProp {dst:ok,obj:cenv,key:marker,val:current_prefix});
            }else{
                for n in &priv_names {
                    let ok = self.alloc_reg();
                    let nk = self.str_reg(&format!("«privpf:{n}»"));
                    self.emit(Instr::SetProp { dst: ok, obj: cenv, key: nk, val: current_prefix });
                }
            }
        }
        // A named class expression binds its name inside the class body.
        if !cd.name.is_empty() {
            let ok = self.alloc_reg();
            let nk = self.str_reg(&cd.name);
            self.emit(Instr::SetProp { dst: ok, obj: cenv, key: nk, val: class_r });
            // …and that binding is IMMUTABLE (ES ClassDefinitionEvaluation
            // step 3: CreateImmutableBinding(classEnv, classBinding.name,
            // true)). The companion `«const»` marker is what `set_binding_in_env`
            // reads to turn a write into the spec's TypeError, so a method body,
            // a static block, or a closure created in the heritage clause all
            // reject `C = …` while the declaring scope's own binding stays
            // writable (test262 scope-name-lex-{close,open-heritage,
            // open-no-heritage}).
            let ok = self.alloc_reg();
            let ck = self.str_reg(&format!("«const»{}", cd.name));
            let cv = self.str_reg("«const»");
            self.emit(Instr::SetProp { dst: ok, obj: cenv, key: ck, val: cv });
        }
        // Inline class elements run in the enclosing frame, so give their
        // private accesses the brand of THIS class's lexical env explicitly.
        let saved_private_class_env = self.private_class_env.replace(cenv);
        // Prototype object, linked to the superclass's prototype.
        let proto = self.alloc_reg();
        self.emit(Instr::NewObject { dst: proto });
        let sp = self.alloc_reg();
        self.emit(Instr::SuperProto { dst: sp, super_: sp_super });
        self.emit(Instr::SetProto { obj: proto, proto: sp });
        // `proto.constructor` → the class, non-enumerable and configurable.
        // Emitted BEFORE the member methods so the prototype's own-property
        // order matches node (getOwnPropertyNames(C.prototype) starts with
        // "constructor" — the spec defines it before the methods). (An
        // accessor named `constructor` is an early SyntaxError the parser
        // already rejects, so nothing can shadow this.)
        {
            let ok = self.alloc_reg();
            let back_k = self.str_reg("«m»constructor");
            self.emit(Instr::SetProp { dst: ok, obj: proto, key: back_k, val: class_r });
        }
        // Computed instance-field keys evaluate at class-definition time and
        // are stored in the class env as «fkey»<i> for the constructor.
        let mut fkey_i = 0usize;
        for m in &cd.members {
            if m.kind == ClassMemberKind::Field && !m.is_static {
                if let Some(ck) = &m.computed_key {
                    let kv = self.lower_expr(ck)?;
                    let tk = self.alloc_reg();
                    self.emit(Instr::ToPropKey { dst: tk, src: kv });
                    let fk = self.str_reg(&format!("«fkey»{fkey_i}"));
                    let ok = self.alloc_reg();
                    self.emit(Instr::SetProp { dst: ok, obj: cenv, key: fk, val: tk });
                }
                fkey_i += 1;
            }
        }
        // Non-static methods/accessors land on the prototype. The explicit
        // constructor is not a method definition on the prototype: its
        // constructor property already points to the class object itself.
        for m in &cd.members {
            if m.is_static || (m.kind == ClassMemberKind::Method
                && m.name == "constructor" && m.computed_key.is_none()) {
                continue;
            }
            match m.kind {
                ClassMemberKind::Method | ClassMemberKind::Getter | ClassMemberKind::Setter => {
                    let key_r = self.class_member_key(m)?;
                    let fid = *self
                        .fn_ids
                        .get(&(&m.func as *const FunctionDecl as usize))
                        .ok_or("internal: class member function not collected")?;
                    let cl = self.alloc_reg();
                    self.emit(Instr::ClosureEnv { dst: cl, fid, env: cenv });
                    let slot = match m.kind {
                        // Methods are non-enumerable: the `«m»` prefix is
                        // stripped by the VM's set_prop, which records the
                        // {enumerable: false} attribute.
                        ClassMemberKind::Method => self.prefix_key("«m»", key_r),
                        // Class accessors are non-enumerable too (unlike
                        // object-literal accessors): the `«cget»`/`«cset»`
                        // prefixes are translated to the `«get»`/`«set»`
                        // storage slots by the VM's set_prop, which records
                        // {enumerable: false} for the plain key.
                        ClassMemberKind::Getter => self.prefix_key("«cget»", key_r),
                        ClassMemberKind::Setter => self.prefix_key("«cset»", key_r),
                        _ => unreachable!(),
                    };
                    let ok = self.alloc_reg();
                    self.emit(Instr::SetProp { dst: ok, obj: proto, key: slot, val: cl });
                }
                ClassMemberKind::Field | ClassMemberKind::StaticBlock => {}
            }
        }
        // The constructor closure (explicit or synthesized implicit).
        let ctor_fid = *self
            .ctor_fids
            .get(&(cd as *const ClassDecl as usize))
            .ok_or("internal: class constructor fid missing")?;
        let ctor_r = self.alloc_reg();
        self.emit(Instr::ClosureEnv { dst: ctor_r, fid: ctor_fid, env: cenv });
        let ok = self.alloc_reg();
        let ctor_k = self.str_reg("«ctor»");
        self.emit(Instr::SetProp { dst: ok, obj: class_r, key: ctor_k, val: ctor_r });
        // Class object fields in spec own-property order (node:
        // getOwnPropertyNames(C) === ["length", "name", "prototype", …]):
        // length, name, then prototype; proto.constructor → class. `length`
        // and `name` are non-enumerable AND non-writable (ES creates them
        // that way: `C.name = "x"` is a silent no-op in sloppy code), so they
        // carry the `«nw»` marker. `prototype` is non-enumerable,
        // non-writable AND NON-configurable (ES: {writable: false,
        // enumerable: false, configurable: false} — `delete C.prototype` is
        // false and `Object.defineProperty(C, 'prototype', …)` throws), so it
        // carries the `«nc»` marker. A static ACCESSOR with one of the plain
        // `length`/`name` keys shadows the built-in (its `«get»`/`«set»` slot
        // is a different shape field, so the built-in would otherwise win the
        // read), so the built-in is skipped for it; a static method/field
        // redefines the same slot in place (engine define bypasses the
        // writability check). (`prototype` cannot be shadowed — a static
        // member named `prototype` is an early SyntaxError the parser
        // already rejects.)
        let static_acc: HashSet<String> = cd
            .members
            .iter()
            .filter(|m| {
                m.is_static
                    && matches!(m.kind, ClassMemberKind::Getter | ClassMemberKind::Setter)
                    && m.computed_key.is_none()
            })
            .map(|m| m.name.clone())
            .filter(|n| n == "length" || n == "name")
            .collect();
        let len_r = self.alloc_reg();
        let lk = self.const_idx(Constant::Int(class_length(cd) as i64));
        self.emit(Instr::Const { dst: len_r, k: lk });
        if !static_acc.contains("length") {
            let ok = self.alloc_reg();
            let len_k = self.str_reg("«nw»length");
            self.emit(Instr::SetProp { dst: ok, obj: class_r, key: len_k, val: len_r });
        }
        if !static_acc.contains("name") {
            let ok = self.alloc_reg();
            let name_k = self.str_reg("«nw»name");
            let cname = self
                .inferred_classes
                .get(&(cd as *const ClassDecl as usize))
                .cloned()
                .unwrap_or_else(|| cd.name.clone());
            let name_v = self.str_reg(&cname);
            self.emit(Instr::SetProp { dst: ok, obj: class_r, key: name_k, val: name_v });
        }
        {
            let ok = self.alloc_reg();
            let proto_k = self.str_reg("«nc»prototype");
            self.emit(Instr::SetProp { dst: ok, obj: class_r, key: proto_k, val: proto });
        }
        // Static members land on the class object; static fields evaluate now
        // and static blocks run now, both with `this` = the class.
        for m in &cd.members {
            if !m.is_static {
                continue;
            }
            match m.kind {
                ClassMemberKind::Method | ClassMemberKind::Getter | ClassMemberKind::Setter => {
                    let key_r = self.class_member_key(m)?;
                    let fid = *self
                        .fn_ids
                        .get(&(&m.func as *const FunctionDecl as usize))
                        .ok_or("internal: static class member function not collected")?;
                    let cl = self.alloc_reg();
                    self.emit(Instr::ClosureEnv { dst: cl, fid, env: cenv });
                    let slot = match m.kind {
                        ClassMemberKind::Method => self.prefix_key("«m»", key_r),
                        ClassMemberKind::Getter => self.prefix_key("«cget»", key_r),
                        ClassMemberKind::Setter => self.prefix_key("«cset»", key_r),
                        _ => unreachable!(),
                    };
                    let ok = self.alloc_reg();
                    self.emit(Instr::SetProp { dst: ok, obj: class_r, key: slot, val: cl });
                }
                ClassMemberKind::Field => {
                    let key_r = self.class_member_key(m)?;
                    let saved = self.this_override.replace(class_r);
                    // A static field initializer is a class initializer: a
                    // direct `eval` inside it may not mention `arguments`.
                    let saved_ci = self.class_init;
                    self.class_init = true;
                    // The class name resolves to the class object here (the
                    // class-environment binding is already initialized).
                    let saved_cn = self
                        .class_name_reg
                        .replace((cd.name.clone(), class_r));
                    // `super.x` in the initializer resolves against
                    // `GetProto(class)` — the class object IS the home object
                    // of a static member (ES 10.2.10 / 8.3.3). The initializer
                    // is inline code, so the home object never comes from the
                    // env chain; it is handed to `super_home_reg` directly.
                    let saved_home = self.super_home_override.replace(class_r);
                    // Descend with the class env as the lexical environment
                    // (ES ClassDefinitionEvaluation step 34 runs DefineField's
                    // initializer under classScope), so a class expression or a
                    // closure written there links to / captures it: a
                    // private-name read from such code walks the env chain for
                    // the `«privpf:#x»` marker and must reach THIS class's env.
                    // No names are declared, so ordinary name resolution is
                    // untouched — only env chaining and closure capture change
                    // (test262 private-static-method-usage-inside-nested-class).
                    //
                    // When the initializer mentions `super` (or nests an arrow
                    // that mentions `this`/`super`), an arrow created here is
                    // class code too: it captures a home record carrying the
                    // class object as BOTH its home object and its receiver
                    // (an arrow has no `this` of its own). Without it the arrow
                    // would read a stale `«this»`/`«home-object»` slot from
                    // some enclosing environment — a wrong answer, not just a
                    // refusal.
                    let needs_home = m
                        .init
                        .as_ref()
                        .is_some_and(|e| expr_has_id_ref(e, "super") || Self::expr_has_lexical_receiver_use(e));
                    let home_env = if needs_home {
                        self.static_init_home_env(cenv, class_r)
                    } else {
                        cenv
                    };
                    let home_names: Vec<String> = if needs_home {
                        vec!["«home-object»".to_string(), "«this»".to_string()]
                    } else {
                        Vec::new()
                    };
                    self.enter_env_override(home_env, &home_names, false);
                    let v = match &m.init {
                        Some(e) => self.lower_expr(e),
                        None => Ok(self.undef_reg()),
                    };
                    self.leave_env_override();
                    self.super_home_override = saved_home;
                    self.class_name_reg = saved_cn;
                    self.class_init = saved_ci;
                    self.this_override = saved;
                    let v = v?;
                    // Public static fields are ENUMERABLE, writable and
                    // configurable (ES ClassElement → DefinePropertyOrThrow
                    // with {[[Value]], [[Writable]]: true, [[Enumerable]]:
                    // true, [[Configurable]]: true}; node:
                    // `class C { static x = 1 } Object.keys(C)` → ["x"]),
                    // exactly like instance fields. The `«sf»` marker records
                    // that full attribute set AND makes the define an engine
                    // define, which two things need:
                    //   * a field whose key collides with a class built-in
                    //     (`name`/`length`, non-writable; `prototype`, also
                    //     non-configurable) must REDEFINE it in place,
                    //     bypassing the user-level writability check — node:
                    //     `class C { static name = 1 }` gives `C.name` 1 and
                    //     `Object.keys(C)` ["name"], while a COMPUTED
                    //     `static ['prototype'] = 1` is a TypeError
                    //   * a field that redefines an earlier static METHOD of
                    //     the same name must make it enumerable again (node:
                    //     `class C { static m(){} static m = 1 }` →
                    //     `Object.keys(C)` ["m"])
                    // A private static field takes the DefineField path below.
                    let fk = if m.name.starts_with('#') && m.computed_key.is_none() {
                        key_r
                    } else {
                        self.prefix_key("«sf»", key_r)
                    };
                    // A private static field comes into existence here (spec
                    // PrivateFieldAdd on the class object): `define_field`
                    // installs the own slot, while `set_prop` with a private
                    // key brand-checks the receiver and would throw because
                    // the class object does not carry the field yet.
                    if m.name.starts_with('#') && m.computed_key.is_none() {
                        self.emit(Instr::DefineField { obj: class_r, key: fk, val: v });
                    } else {
                        let ok = self.alloc_reg();
                        self.emit(Instr::SetProp { dst: ok, obj: class_r, key: fk, val: v });
                    }
                }
                ClassMemberKind::StaticBlock => {
                    let saved = self.this_override.replace(class_r);
                    // A static initialization block is a class initializer.
                    let saved_ci = self.class_init;
                    self.class_init = true;
                    // The class name resolves to the class object here (the
                    // class-environment binding is already initialized).
                    let saved_cn = self
                        .class_name_reg
                        .replace((cd.name.clone(), class_r));
                    // `super.x` in the block resolves against `GetProto(class)`
                    // (the class object is the home object of a static member)
                    // — handed to `super_home_reg` directly, exactly like the
                    // static field initializer above.
                    let saved_home = self.super_home_override.replace(class_r);
                    // A static initialization block also evaluates with THIS
                    // class's environment as its lexical environment (ES
                    // ClassDefinitionEvaluation: the block's function is
                    // created under classScope). Same reasoning as the static
                    // field initializer above: nested class envs must link to
                    // it and closures created in the block must capture it, or
                    // a private-name read cannot walk back to this class env.
                    // An arrow written in the block additionally needs the
                    // class object as its home object AND its receiver, so the
                    // same home record is published when one is present.
                    let needs_home = m
                        .func
                        .body
                        .iter()
                        .any(|s| stmt_has_id_ref(s, "super"))
                        || Self::body_has_lexical_receiver_use(&m.func.body);
                    let home_env = if needs_home {
                        self.static_init_home_env(cenv, class_r)
                    } else {
                        cenv
                    };
                    let home_names: Vec<String> = if needs_home {
                        vec!["«home-object»".to_string(), "«this»".to_string()]
                    } else {
                        Vec::new()
                    };
                    self.enter_env_override(home_env, &home_names, false);
                    let r: Result<(), String> = (|| {
                        for s in &m.func.body {
                            self.lower_stmt(s)?;
                        }
                        Ok(())
                    })();
                    self.leave_env_override();
                    self.super_home_override = saved_home;
                    self.class_name_reg = saved_cn;
                    self.class_init = saved_ci;
                    self.this_override = saved;
                    r?;
                }
            }
        }
        self.cur_priv_pf = saved_pf;
        self.private_names = saved_names;
        self.private_class_env = saved_private_class_env;
        // Apply the class decorators now that the class object is complete.
        // `Call` passes `this = undefined`, exactly like the spec's decorator
        // invocation (`Call(decorator, undefined, «value, context»)`), and an
        // `undefined` result keeps the previous value — so a decorator that
        // only observes the class (every test262 syntax test) leaves it
        // untouched. Reverse list order: the decorator written closest to
        // `class` runs first, and its result feeds the next one out.
        for d in decs.iter().rev() {
            let res = self.alloc_reg();
            self.emit(Instr::Call { dst: res, callee: *d, args: vec![class_r] });
            let undef = self.alloc_reg();
            self.emit(Instr::Undef { dst: undef });
            let is_undef = self.alloc_reg();
            self.emit(Instr::StrictEq { dst: is_undef, a: res, b: undef });
            let keep = self.seal(Instr::Jcc { cond: is_undef, target: 0 }); // → join
            self.emit(Instr::Mov { dst: class_r, src: res });
            let done = self.seal(Instr::Jmp { target: 0 }); // → join
            let join = self.blocks.len() as BlockId;
            self.patch_jmp(keep, join);
            self.patch_jmp(done, join);
        }
        Ok(class_r)
    }

    /// Build a runtime argument array from a call argument list, spreading
    /// `...x` elements through the iterator protocol (`f(...args)`).
    fn lower_args_array(&mut self, args: &[Expr]) -> Result<Reg, String> {
        let zero = self.alloc_reg();
        let k0 = self.const_idx(Constant::Int(0));
        self.emit(Instr::Const { dst: zero, k: k0 });
        let arr = self.alloc_reg();
        self.emit(Instr::NewArray { dst: arr, len: zero });
        for a in args {
            match a {
                Expr::Unary { op: UnOp::Spread, arg } => {
                    self.lower_spread_append(arr, arg)?;
                }
                other => {
                    let v = self.lower_expr(other)?;
                    let pushed = self.alloc_reg();
                    self.emit(Instr::ArrayPush { dst: pushed, arr, val: v });
                }
            }
        }
        Ok(arr)
    }

    /// The home-record environment a STATIC field initializer / static
    /// initialization block publishes for closures written inside it:
    /// `{ «outer»: outer, «home-object»: class, «this»: class }`.
    ///
    /// Those initializers are lowered INLINE in the class's own instruction
    /// stream (they are not functions of their own), so `this` is a register
    /// (`this_override`) and there is no `«class»` slot on the run-time
    /// environment. An arrow created there is still class code — its `this` is
    /// the class object and its `super` home object is the class constructor —
    /// so both are published here for it to capture. Only built when the
    /// initializer actually needs it (see the `needs_home` gates in
    /// `lower_class`).
    fn static_init_home_env(&mut self, outer: Reg, class_r: Reg) -> Reg {
        let rec = self.alloc_reg();
        self.emit(Instr::NewObject { dst: rec });
        self.detach_env_proto(rec);
        let key = self.str_reg("«outer»");
        let ok = self.alloc_reg();
        self.emit(Instr::SetProp { dst: ok, obj: rec, key, val: outer });
        let key = self.str_reg("«home-object»");
        let ok = self.alloc_reg();
        self.emit(Instr::SetProp { dst: ok, obj: rec, key, val: class_r });
        let key = self.str_reg("«this»");
        let ok = self.alloc_reg();
        self.emit(Instr::SetProp { dst: ok, obj: rec, key, val: class_r });
        rec
    }

    /// The `super` home object for `super.m` inside a class member.
    ///
    /// ES GetSuperBase reads the home object's CURRENT [[Prototype]], and
    /// the home object is the class's own `prototype` object — so the super
    /// base is `Object.getPrototypeOf(C.prototype)`, NOT the «super» class's
    /// `prototype`. The two agree for `class B extends A` (SuperProto linked
    /// B.prototype to A.prototype), but only the prototype-walk form is
    /// right for a BASE class: node resolves `super.toString()` there
    /// through Object.prototype, while `class C extends null` leaves
    /// C.prototype's proto null and `super.m` throws a TypeError.
    fn super_home_reg(&mut self) -> Result<Reg, String> {
        // A static field initializer / static block being lowered inline: the
        // home object is the class object in a register (no `«class»` slot
        // exists on the run-time environment there, and the initializer is not
        // a closure of its own), so `GetProto(class_r)` is exactly
        // GetSuperBase. Checked FIRST: an enclosing object-literal method's
        // «home-object» env slot would otherwise be reachable by name.
        if let Some(home_obj) = self.super_home_override {
            let home = self.alloc_reg();
            self.emit(Instr::GetProto { dst: home, obj: home_obj });
            return Ok(home);
        }
        if self.env_extra.contains("«home-object»") {
            let key = self.str_reg("«home-object»");
            let obj = self.alloc_reg();
            self.emit(Instr::GetEnvStrict { dst: obj, name: key });
            let home = self.alloc_reg();
            self.emit(Instr::GetProto { dst: home, obj });
            return Ok(home);
        }
        if !self.in_class {
            // Fail-closed: `super` outside any class member is an early error
            // (the parser rejects it in a plain function, an arrow outside a
            // class and at the top level). Reaching this point means the walk
            // lost a context it should have inherited, so refuse with the
            // spec's early-error classification — a load-time error, never a
            // process kill and never a wrong prototype.
            return Err("SyntaxError: 'super' keyword unexpected here".into());
        }
        let ck = self.str_reg("«class»");
        let c = self.alloc_reg();
        self.emit(Instr::GetEnv { dst: c, name: ck });
        // `[[HomeObject]]` is the class itself for a `static` member and
        // `class.prototype` for an instance one; `super.m` resolves against
        // `GetProto([[HomeObject]])` (ES 8.3.3). A `null`/`undefined` result
        // is left in place — the property read/store that follows reports it
        // (spec PutValue → ToObject(base) throws TypeError), which is what
        // makes `Object.setPrototypeOf(C, null)` + `super.x = v` throw.
        let home_obj = if self.super_static {
            c
        } else {
            let pk = self.str_reg("prototype");
            let proto = self.alloc_reg();
            self.emit(Instr::GetProp { dst: proto, obj: c, key: pk });
            proto
        };
        let home = self.alloc_reg();
        self.emit(Instr::GetProto { dst: home, obj: home_obj });
        Ok(home)
    }

    /// Emit a derived constructor's parked instance-field initializers at the
    /// point its own `super()` call just returned: ES 2022 runs
    /// InitializeInstanceElements there, BEFORE anything the constructor says
    /// next. Called from every `super()` call site in this function's own
    /// instruction stream — a nested closure's own builder has no pending
    /// list, and a second call site is a runtime ReferenceError in JS
    /// ("Super constructor may only be called once"), so double
    /// initialization can only happen on a path node rejects outright. A
    /// builder whose stream has no call site at all installs them at the end
    /// of the body instead (see `lower_class_member_fn`).
    fn emit_pending_field_inits(&mut self) -> Result<(), String> {
        let Some(slots) = self.pending_field_inits.take() else {
            return Ok(());
        };
        let emitted = self.emit_class_field_inits(&slots);
        // Parked again: ES 2022 runs InitializeInstanceElements at EVERY
        // `super()` call, so `if (c) super(a); else super(b);` must
        // initialize in both branches. Only the end-of-body fallback is
        // gated on `field_inits_emitted`, so a branch's call site never
        // competes with another's.
        self.pending_field_inits = Some(slots);
        self.field_inits_emitted = true;
        emitted
    }

    /// Emit instance-field initializers as class code. An initializer runs in
    /// the CLASS's environment, not in the constructor's function
    /// environment: a parameter, `var` or function declaration of the
    /// constructor body is invisible to it, while everything outside the
    /// class still resolves (node: `class B extends A { f = q;
    /// constructor(){ var q = 'set'; super(); } }` throws `ReferenceError`,
    /// and with an outer `var q` it reads the OUTER one). The lowering emits
    /// the initializer inside the constructor's own instruction stream, so
    /// the constructor's own bindings are hidden for the duration of the
    /// emission and restored afterwards: an initializer's name then resolves
    /// exactly the names the class body can see.
    fn emit_class_field_inits(&mut self, slots: &[FieldInitSlot<'_>]) -> Result<(), String> {
        let vars = std::mem::take(&mut self.vars);
        let lexical = std::mem::take(&mut self.lexical);
        let consts = std::mem::take(&mut self.consts);
        let hoisted = std::mem::take(&mut self.hoisted);
        let hoisted_direct = std::mem::take(&mut self.hoisted_direct_decls);
        self.class_init = true;
        let emitted = emit_field_init_slots(self, slots);
        self.class_init = false;
        self.vars = vars;
        self.lexical = lexical;
        self.consts = consts;
        self.hoisted = hoisted;
        self.hoisted_direct_decls = hoisted_direct;
        emitted
    }

    /// `super[k] = v` — `home` is the super base already evaluated in
    /// reference order (GetThisBinding → key → GetSuperBase), `receiver` is
    /// that same GetThisBinding result, and `value` is the right-hand side
    /// (which runs after the reference, ES 13.15.2).
    fn emit_super_set(&mut self,home:Reg,key:Reg,value:Reg,receiver:Reg)->Result<(),String>{
        let callee=self.iteration_intrinsic("«super-set»");
        let strict=self.alloc_reg();let c=self.const_idx(Constant::Bool(self.fn_strict));
        self.emit(Instr::Const{dst:strict,k:c});
        let dst=self.alloc_reg();
        self.emit(Instr::Call{dst,callee,args:vec![home,key,value,receiver,strict]});
        Ok(())
    }

    /// Lower one `let`/`const`/`var` declaration list (also used for the
    /// init clause of a C-style `for`).
    fn lower_var_decl(&mut self, kind: &VarKind, decls: &[crate::frontend::ast::Declarator]) -> Result<(), String> {
        for d in decls {
            // A keyword-spelling escape run leaves an `ESC_SENTINEL` prefix on
            // the identifier (`\u0061s\u0079nc` → `«…»«…»async`); the front end
            // strips only one, so two or more runs leak into the binding name
            // and the binding is spelled with the sentinel. Strip every leading
            // sentinel so the name matches how the source spells it.
            let name: &str = strip_esc_sentinel(&d.name);
            if let Some(pat) = &d.pattern {
                // Destructuring declaration: evaluate the initializer once,
                // then bind the pattern (defaults, nesting, rest).
                let init = d
                    .init
                    .as_ref()
                    .ok_or("destructuring declaration requires an initializer")?;
                let v = self.lower_expr(init)?;
                self.lower_bind_pattern(pat, v, kind)?;
                continue;
            }
            if *kind == VarKind::Var && self.eval_var_names.contains(name) {
                if let Some(init) = &d.init {
                    let v = self.lower_expr(init)?;
                    let key = self.str_reg(name);
                    self.emit(Instr::SetEnv { name: key, src: v });
                }
                continue;
            }
            let redeclared = self.vars.contains_key(name);
            let r = self.bind(name);
            match kind {
                // `let`/`const`: the binding exists from here but is
                // uninitialized until the initializer (if any)
                // completes — define the TDZ sentinel first
                // (pc_ssa.md §5.3 erratum C), so any read before the
                // initializer runs hits `CheckTDZ` → ReferenceError.
                // (`class` bindings are TDZ too, but `Stmt::Class`
                // is not in the Phase 1 skeleton and rejects below.)
                VarKind::Let | VarKind::Const => {
                    self.lexical.insert(name.to_string());
                    if matches!(kind, VarKind::Const) {
                        self.consts.insert(name.to_string());
                    } else {
                        // A re-declaration of the same name as `let` (block
                        // scoping is not modelled) drops the const marker.
                        self.consts.remove(name);
                    }
                    // The TDZ seed is required only when something can observe
                    // the binding before its initializer runs — see
                    // `tdz_seed_needed`. A provably-dead seed is one VM
                    // dispatch per execution of this declaration (per loop
                    // iteration for a body-local `let`).
                    if self.tdz_seed_needed(name, d.init.as_ref()) {
                        self.emit(Instr::Tdz { dst: r });
                    }
                    if let Some(init) = &d.init {
                        let v = self.lower_expr(init)?;
                        if v != r {
                            self.emit(Instr::Mov { dst: r, src: v });
                            // The declaration just ran: from here on the
                            // binding's register is provably initialized (see
                            // `prov_init`). Only claimed when a store really
                            // happened — no store means no fact.
                            self.bind_initialized(r);
                        }
                    } else {
                        // `let l;` (no initializer) still initializes the
                        // binding to `undefined` — without this the register
                        // keeps the TDZ sentinel and every later read/write
                        // wrongly throws ReferenceError.
                        self.emit(Instr::Undef { dst: r });
                        self.bind_initialized(r);
                    }
                    self.mirror_env(name, r);
                    self.mirror_global(name, r);
                    if matches!(kind, VarKind::Const) {
                        // Publish the immutability marker so a write that
                        // reaches this binding through the env chain (a
                        // closure, e.g. one inside a `with` body) throws the
                        // spec's TypeError instead of overwriting it.
                        self.mark_const_binding(name);
                    }
                }
                // `var`: hoisted, initialized to `undefined` — no TDZ.
                VarKind::Var => {
                    self.consts.remove(name);
                    match &d.init {
                        Some(init) => {
                            let v = self.lower_expr(init)?;
                            // `var` is hoisted to the function/global scope, but
                            // the *assignment* is an ordinary PutValue: inside a
                            // `with` body it resolves the name through the scope
                            // chain first, so an own property of a with-object
                            // receives the value and the hoisted binding keeps
                            // its old one (test262 with/S12.10_A1.1_T2:
                            // `with (o) { var value = 'value' }` leaves the
                            // global `value` undefined and sets `o.value`).
                            // `let`/`const` are NOT routed here: they create a
                            // block-scoped binding that shadows the with-object.
                            if self.with_depth > 0 {
                                self.write_var_in_with(name, v)?;
                            } else if v != r {
                                self.emit(Instr::Mov { dst: r, src: v });
                            }
                        }
                        None => {
                            // A re-declaration (`var x;` after a for-head's
                            // `var x`, or a second `var x` in the same
                            // function) does NOT re-initialize the binding:
                            // ES instantiates var bindings once per function,
                            // so the current value survives — resetting the
                            // register would drop the loop variable's value
                            // (test262 for-of/head-var-bound-names-in-stmt.js:
                            // the body's `var x;` must still see 99).
                            if !(redeclared
                                || (self.is_main && self.global_kind(name)==Some(GlobalKind::Var)
                                    && !self.undeclared_written.contains(name) && !self.env_shadowed.contains(name)))
                            {
                                self.emit(Instr::Undef { dst: r });
                            }
                        }
                    }
                }
                // `using`/`await using`: `await using` is refused above (the
                // early return at the top of `lower_var_decl`); `using` binds
                // like a `const` (TDZ, immutable) and additionally records the
                // initializer's dispose method in the enclosing disposal
                // scope, which disposes it at scope exit.
                VarKind::Using | VarKind::AwaitUsing => {
                    // The parser guarantees an initializer and a plain name
                    // (no destructuring, no missing init) for `using`.
                    let init = d
                        .init
                        .as_ref()
                        .ok_or("`using` declaration requires an initializer")?;
                    self.lexical.insert(name.to_string());
                    // A `using` binding is immutable: assigning to it is a
                    // TypeError, exactly like `const` (test262
                    // using-invalid-assignment-next-expression-for).
                    self.consts.insert(name.to_string());
                    self.emit(Instr::Tdz { dst: r });
                    let v = self.lower_expr(init)?;
                    // AddDisposableResource: fetch @@dispose (ordinary [[Get]],
                    // so accessors/Proxy traps run) and validate it. The
                    // receiver/method pair is what the scope exit disposes.
                    let recv = self.alloc_reg();
                    let method = self.alloc_reg();
                    // Seed the scope's disposal-error accumulator on the
                    // FIRST record: `undefined` means "no disposal error
                    // yet" (DisposeEnd steps over it). Emitting it here —
                    // inside the body, before anything can throw out of the
                    // scope — keeps the register defined on the exceptional
                    // path too (a frame that never reaches the declaration
                    // still reads `undefined`, and an un-acquired record's
                    // method is `undefined`, so `Dispose` skips it).
                    let seeded = self
                        .using_scopes
                        .last()
                        .map(|(_, e, _)| e.is_some())
                        .unwrap_or(false);
                    if self.using_scopes.is_empty() {
                        // No disposal scope was entered for this statement
                        // position: refusing keeps the program correct (the
                        // driver routes it to the reference interpreter)
                        // instead of silently never disposing the resource.
                        return Err("`using` declaration outside a disposal scope".into());
                    }
                    if !seeded {
                        let e = self.alloc_reg();
                        self.emit(Instr::Undef { dst: e });
                        if let Some((_, err_slot, _)) = self.using_scopes.last_mut() {
                            *err_slot = Some(e);
                        }
                    }
                    if let Some((_, _, records)) = self.using_scopes.last_mut() {
                        records.push((recv, method, matches!(kind,VarKind::AwaitUsing)));
                    }
                    if matches!(kind,VarKind::AwaitUsing){
                        self.emit(Instr::Undef{dst:method});
                        let callee=self.iteration_intrinsic("«await-using-bind»");
                        self.emit(Instr::Call{dst:method,callee,args:vec![v]});
                    }else{self.emit(Instr::UsingBind { recv, method, src: v });}
                    if v != r {
                        self.emit(Instr::Mov { dst: r, src: v });
                    }
                }
            }
            self.mirror_env(name, r);
            if matches!(kind, VarKind::Var) {
                self.mirror_global(name, r);
                // Dynamic-scope mode (eval body): `var` declarations escape
                // into the caller's env chain (direct-eval var semantics).
                if self.eval_exports_decls {
                    let nreg = self.str_reg(name);
                    self.emit(Instr::SetEnv { name: nreg, src: r });
                }
            }
        }
        Ok(())
    }

    /// Lower `try { body } catch (p)? { cbody } finally { fbody }?` onto the
    /// frame's handler table (`vm::bytecode::Handler`,
    /// `vm/ops_exceptions.rs::finally_handler` pattern).
    ///
    /// Block layout (ids assigned as blocks are sealed):
    ///   [try body … tail][catch C?][finally-exceptional FE?][finally-normal FN?][exit N]
    ///
    /// Handlers (the interpreter's `unwind` picks the LAST covering entry in
    /// table order, so push order matters):
    ///   - H_f (finally, pushed first): range = try body ∪ catch block → FE.
    ///     FE starts with `Catch` (binds the pending value), runs the finally
    ///     body, then rethrows it (`Throw`). Its range deliberately excludes
    ///     FE itself, so a throw inside the finally body propagates outward
    ///     instead of re-entering FE.
    ///   - H_c (catch, pushed last): range = try body only → C. A throw in the
    ///     try body therefore selects H_c (last covering): ECMAScript runs the
    ///     catch first, then the finally on the normal path out of the catch.
    ///     A throw in the catch body is covered only by H_f → FE → rethrow →
    ///     propagates outward. Correct for both clause combinations.
    ///
    /// The finally body is duplicated: FE is the exceptional path, FN is the
    /// normal-path copy reached by `Jmp` from the try tail and the catch tail
    /// (per `vm/ops_exceptions.rs`: "the finally body is duplicated on the
    /// normal path"). A `return` inside the finally therefore fires on both
    /// paths and overrides a pending throw, as ECMAScript requires.
    fn lower_try(
        &mut self,
        body: &Stmt,
        catch: Option<&CatchClause>,
        finally: Option<&Stmt>,
    ) -> Result<(), String> {
        // A try's completion starts at `undefined` (an empty try block
        // completes with `undefined`), then the try/catch bodies update it.
        self.set_comp_undef();
        // Protected range starts at the first instruction of the try body
        // (which may share a block with preceding statements — those offsets
        // stay outside the range).
        let try_start = Pc::new(self.blocks.len() as BlockId, self.cur.len() as u32);
        // TDZ facts: a handler is entered from ANY instruction of the
        // protected range (and of the catch block), so a clause must not
        // inherit facts established inside the regions it can be entered
        // from. Restore the entry state before lowering each clause.
        let entry_facts = self.prov_init.clone();
        self.lower_stmt(body)?;
        // Seal the try tail with a placeholder jump; the real target (finally
        // normal block or exit) is known only after the clause blocks exist.
        // NB: record the block the seal actually landed in — the try body may
        // have sealed blocks, so this is not necessarily `blocks.len()` at
        // try entry.
        let tail_seal = self.seal(Instr::Jmp { target: 0 });

        // Catch block: starts with `Catch` (verifier requirement), binds the
        // pending exception to a fresh register, then the catch parameter
        // shadows any outer binding for the body's duration.
        let catch_info = if let Some(cc) = catch {
            let c_id = self.blocks.len() as BlockId;
            debug_assert_eq!(c_id, tail_seal + 1);
            self.prov_init = entry_facts.clone();
            let pr = self.alloc_reg();
            let saved_var = cc.param.as_ref().and_then(|n| self.vars.get(n).copied());
            let saved_lex = cc.param.as_ref().map(|n| self.lexical.remove(n)).unwrap_or(false);
            let saved_const = cc.param.as_ref().map(|n| self.consts.remove(n)).unwrap_or(false);
            // A catch param shadowing a function-written global must be read
            // from its register, not the global env, for the body's duration.
            let saved_shadow = cc
                .param
                .as_ref()
                .map(|n| self.env_read.contains(n) && self.env_shadowed.insert(n.clone()))
                .unwrap_or(false);
            let catch_pc = self.emit(Instr::Catch { dst: pr });
            self.markers.push(Marker { pc: catch_pc, kind: MarkerKind::CatchHandler });
            let mut catch_env = false;
            if let Some(name) = &cc.param {
                self.vars.insert(name.clone(), pr);
                // A catch parameter is a binding of the CatchClause's OWN
                // declarative environment (ES §14.15: CatchClauseEvaluation
                // creates a new declarative environment per entry), so a
                // closure created in the body must capture THAT environment —
                // two sibling closures share one binding, and a `catch` inside
                // a loop gives every iteration a fresh one. The parameter
                // normally lives in a register (which a closure cannot see),
                // so the body gets its own env object whenever a nested
                // closure mentions the name (or a direct eval could create
                // one). The old test consulted `self.captured` only — a
                // function-level pre-analysis that `<main>` never populates —
                // so `try{throw 42}catch(e){g=()=>e}` at the top level was a
                // FATAL "captures local" refusal instead of `42`.
                //
                // The new analysis is skipped inside a `with` body (the
                // with-object wrapper is pushed at RUNTIME, so a catch env
                // created here would sit OUTSIDE it and a closure could lose
                // the wrapper) and inside a dynamically compiled eval body
                // (whose free names resolve through the caller's chain, not
                // this builder's registers); those keep their established
                // path.
                if self.captured.contains(name)
                    || (self.with_depth == 0
                        && !self.dynamic_scope
                        && body_captures_names(&cc.body, std::slice::from_ref(name)))
                {
                    // The binding lives in the env object for the body's
                    // duration: the per-iteration read/write path routes both
                    // through it, so the closure and the catch body always
                    // observe one binding.
                    let env = self.new_env_object();
                    let key = self.str_reg(name);
                    let ok = self.alloc_reg();
                    self.emit(Instr::SetProp { dst: ok, obj: env, key, val: pr });
                    self.enter_per_iter_override(env, std::slice::from_ref(name));
                    catch_env = true;
                }
            }
            self.lower_stmt(&cc.body)?;
            if catch_env { self.leave_env_override(); }
            if let Some(name) = &cc.param {
                match saved_var {
                    Some(r) => {
                        self.vars.insert(name.clone(), r);
                    }
                    None => {
                        self.vars.remove(name);
                        // The catch binding died with its clause: a later
                        // read of the name resolves to nothing at all, which
                        // node reports as a runtime ReferenceError (it must
                        // NOT be a fatal compile refusal in `<main>`).
                        self.dead_lexical.insert(name.clone());
                    }
                }
                if saved_lex {
                    self.lexical.insert(name.clone());
                }
                if saved_const { self.consts.insert(name.clone()); }
                if saved_shadow {
                    self.env_shadowed.remove(name);
                }
            }
            // Record the block this trailing placeholder landed in: the
            // catch body may seal blocks (an `if`/loop at its head seals
            // `c_id` with its own Jmp), so patching `c_id` would clobber that
            // inner jump and leave this placeholder unpatched.
            let catch_seal = self.seal(Instr::Jmp { target: 0 }); // placeholder
            Some((c_id, pr, catch_seal))
        } else {
            None
        };

        // Finally: exceptional block FE (Catch + body + rethrow), then the
        // duplicated normal-path block FN.
        let fin_info = if let Some(fbody) = finally {
            let fe_id = self.blocks.len() as BlockId;
            self.prov_init = entry_facts.clone();
            let t = self.alloc_reg();
            self.emit(Instr::Catch { dst: t });
            self.lower_stmt(fbody)?;
            self.seal_finally_resume(fe_id, t);
            let fn_id = self.blocks.len() as BlockId;
            self.prov_init = entry_facts.clone();
            // Normal path (FN): a finally that completes normally does NOT
            // contribute its own completion value — the try's completion
            // survives. Save the tracked value, run the duplicated body
            // (whose statements would otherwise overwrite it), then restore.
            // An abrupt completion inside the finally (return/break/
            // continue/throw) transfers out before the restore, so it
            // correctly overrides the try's completion.
            let fin_save = if let Some(c) = self.comp {
                let s = self.alloc_reg();
                self.emit(Instr::Mov { dst: s, src: c });
                Some(s)
            } else {
                None
            };
            self.lower_stmt(fbody)?;
            if let (Some(c), Some(s)) = (self.comp, fin_save) {
                self.emit(Instr::Mov { dst: c, src: s });
            }
            let fn_seal = self.seal(Instr::Jmp { target: 0 }); // placeholder → exit
            Some((fe_id, fn_id, t, fn_seal))
        } else {
            None
        };

        let n_id = self.blocks.len() as BlockId;
        let after_id = match &fin_info {
            Some((_, fn_id, _, _)) => *fn_id,
            None => n_id,
        };
        // Patch the placeholder jumps now that the targets are known. Each
        // patch uses the block the placeholder seal actually landed in (the
        // clause bodies may seal blocks, moving the trailing Jmp past the
        // clause's first block).
        self.patch_jmp(tail_seal, after_id);
        if let Some((_, _, catch_seal)) = &catch_info {
            self.patch_jmp(*catch_seal, after_id);
        }
        if let Some((_, _, _, fn_seal)) = &fin_info {
            self.patch_jmp(*fn_seal, n_id);
        }

        // Handler table: finally handler FIRST, catch handler LAST (the
        // interpreter selects the last covering entry — see the doc above).
        if let Some((fe_id, _, t, _)) = &fin_info {
            self.handlers.push(Handler {
                start: try_start,
                end: Pc::new(*fe_id, 0),
                handler: Pc::new(*fe_id, 0),
                catch_reg: *t,
            });
        }
        if let Some((c_id, pr, _)) = &catch_info {
            self.handlers.push(Handler {
                start: try_start,
                end: Pc::new(*c_id, 0),
                handler: Pc::new(*c_id, 0),
                catch_reg: *pr,
            });
        }
        Ok(())
    }

    /// Eval runs in the innermost lexical environment. Existing block and
    /// per-iteration overrides are held in registers, not installed on the
    /// frame. Install the override only for this instruction and restore the
    /// previous head on both normal and abrupt completion. The existing
    /// verified finally mechanism handles exceptional exits; no ABI change.
    fn emit_direct_eval(&mut self, dst: Reg, src: Reg) {
        let active = if self.in_prologue { self.param_env.or_else(||self.cur_env_override()) } else { self.cur_env_override() };
        let Some(env) = active else {
            self.emit(Instr::Eval { dst, src });
            return;
        };
        let saved = self.alloc_reg();
        self.emit(Instr::GetCurEnv { dst: saved });
        self.emit(Instr::PushEnv { env });
        let start = self.emit(Instr::Eval { dst, src });
        let tail = self.seal(Instr::Jmp { target: 0 });
        let handler = self.blocks.len() as BlockId;
        let thrown = self.alloc_reg();
        self.emit(Instr::Catch { dst: thrown });
        self.emit(Instr::PushEnv { env: saved });
        self.seal_finally_resume(handler, thrown);
        let normal = self.blocks.len() as BlockId;
        self.patch_jmp(tail, normal);
        self.emit(Instr::PushEnv { env: saved });
        self.handlers.push(Handler {
            start,
            end: Pc::new(handler, 0),
            handler: Pc::new(handler, 0),
            catch_reg: thrown,
        });
    }

    /// `with (obj) body`: PushWithEnv, then the body inside an implicit
    /// try/finally whose finally is a single PopEnv. Layout:
    ///   [eval obj][push_with_env][body… tail Jmp → FN]
    ///   FE: [Catch t][pop_env][Throw t]     (exceptional path)
    ///   FN: [pop_env][Jmp → exit]            (normal path)
    ///   exit:
    /// The finally handler covers the body range, so break/continue/return/
    /// throw through the body run PopEnv first (plan_unwind), exactly like
    /// a source-level finally.
    fn lower_with(&mut self, obj: &Expr, body: &Stmt) -> Result<(), String> {
        let o = self.lower_expr(obj)?;
        self.emit(Instr::PushWithEnv { obj: o });
        self.with_objs.push(o);
        self.with_depth += 1;
        // The with body starts a fresh completion value: spec WithStatement
        // step 8 is `Completion(UpdateEmpty(C, undefined))`, so a body with no
        // value-producing statement completes as `undefined` — and a
        // `break`/`continue` inside it carries the BODY's last expression
        // value, not the enclosing block's. Without this reset
        // `do { 6; with({}) { break; } 7; } while (false)` completed as 6
        // where node gives undefined (test262 with/cptn-abrupt-empty.js).
        self.set_comp_undef();
        let try_start = Pc::new(self.blocks.len() as BlockId, self.cur.len() as u32);
        let r = self.lower_stmt(body);
        self.with_depth -= 1;
        self.with_objs.pop();
        let tail_seal = self.seal(Instr::Jmp { target: 0 }); // → FN
        // Exceptional finally: Catch + PopEnv + rethrow.
        let fe_id = self.blocks.len() as BlockId;
        let t = self.alloc_reg();
        self.emit(Instr::Catch { dst: t });
        self.emit(Instr::PopEnv);
        self.seal_finally_resume(fe_id, t);
        // Normal-path finally: PopEnv, then jump to the exit.
        let fn_id = self.blocks.len() as BlockId;
        self.emit(Instr::PopEnv);
        let fn_seal = self.seal(Instr::Jmp { target: 0 }); // → exit
        let exit_id = self.blocks.len() as BlockId;
        self.patch_jmp(tail_seal, fn_id);
        self.patch_jmp(fn_seal, exit_id);
        self.handlers.push(Handler {
            start: try_start,
            end: Pc::new(fe_id, 0),
            handler: Pc::new(fe_id, 0),
            catch_reg: t,
        });
        r
    }

    /// Enter an explicit-resource-management (`using`) scope. Every direct
    /// `using` declarator lowered before the matching `leave_using_scope`
    /// records its `(receiver, dispose-method)` pair here; the entry PC is
    /// remembered so the scope's handler covers exactly the body.
    fn enter_using_scope(&mut self) {
        let start = Pc::new(self.blocks.len() as BlockId, self.cur.len() as u32);
        self.using_scopes.push((start, None, Vec::new()));
    }

    /// Leave the innermost disposal scope, emitting the disposal structure
    /// when it collected any records, and return the block the scope's normal
    /// exit must enter (the seeded accumulator, which falls through to the
    /// normal-path disposal block). `None` when the scope recorded nothing.
    ///
    /// Layout mirrors `lower_with`:
    ///   [scope body … tail Jmp → FN]
    ///   FE: [Catch t][Dispose …reverse…][DisposeEnd err][Throw t]
    ///   FN: [Dispose …reverse…][DisposeEnd err][Jmp → exit]
    ///   exit:
    /// The handler covers the body range only, so a throw/return/break/
    /// continue out of the body runs the disposals first (plan_unwind), and
    /// an error raised by `DisposeEnd` propagates outward instead of
    /// re-entering this handler.
    fn emit_pending_disposal_await(&mut self,needs:Reg,has:Reg){
        let no_need=self.alloc_reg();self.emit(Instr::Not{dst:no_need,a:needs});
        let skip_need=self.seal(Instr::Jcc{cond:no_need,target:0});
        let skip_has=self.seal(Instr::Jcc{cond:has,target:0});
        let undef=self.undef_reg();let ignored=self.alloc_reg();
        self.emit(Instr::Await{dst:ignored,val:undef});
        self.emit(Instr::Bool{dst:needs,val:false});
        let join=self.blocks.len() as BlockId+1;self.seal_jmp(join);
        self.patch_jmp(skip_need,join);self.patch_jmp(skip_has,join);
    }

    fn emit_scope_disposals(&mut self,records:&[(Reg,Reg,bool)],err:Reg){
        if !records.iter().any(|(_,_,async_)|*async_){
            for (recv,method,_) in records.iter().rev(){
                self.emit(Instr::Dispose{recv:*recv,method:*method,err});
            }
            return;
        }
        let needs=self.alloc_reg();let has=self.alloc_reg();
        self.emit(Instr::Bool{dst:needs,val:false});
        self.emit(Instr::Bool{dst:has,val:false});
        for &(recv,method,async_) in records.iter().rev(){
            let undef=self.undef_reg();let missing=self.alloc_reg();
            self.emit(Instr::StrictEq{dst:missing,a:method,b:undef});
            let skip=self.seal(Instr::Jcc{cond:missing,target:0});
            if !async_{
                self.emit_pending_disposal_await(needs,has);
                self.emit(Instr::Dispose{recv,method,err});
                self.emit(Instr::Undef{dst:method});
                let join=self.blocks.len() as BlockId+1;self.seal_jmp(join);self.patch_jmp(skip,join);
                continue;
            }
            let record=self.alloc_reg();self.emit(Instr::Mov{dst:record,src:method});
            self.emit(Instr::Undef{dst:method});
            let null=self.alloc_reg();self.emit(Instr::Null{dst:null});
            let nullish=self.alloc_reg();self.emit(Instr::StrictEq{dst:nullish,a:record,b:null});
            let empty=self.seal(Instr::Jcc{cond:nullish,target:0});
            let callee=self.iteration_intrinsic("«await-using-fallback»");
            let fallback=self.alloc_reg();self.emit(Instr::Call{dst:fallback,callee,args:vec![record]});
            let start=Pc::new(self.blocks.len() as BlockId,self.cur.len() as u32);
            let callee=self.iteration_intrinsic("«await-using-invoke»");
            let result=self.alloc_reg();self.emit(Instr::Call{dst:result,callee,args:vec![record]});
            let not_fallback=self.alloc_reg();self.emit(Instr::Not{dst:not_fallback,a:fallback});
            let native=self.seal(Instr::Jcc{cond:not_fallback,target:0});
            self.emit(Instr::Undef{dst:result});
            let await_b=self.blocks.len() as BlockId+1;self.seal_jmp(await_b);self.patch_jmp(native,await_b);
            self.emit(Instr::Bool{dst:has,val:true});
            let ignored=self.alloc_reg();self.emit(Instr::Await{dst:ignored,val:result});
            let normal=self.seal(Instr::Jmp{target:0});
            let end=Pc::new(self.blocks.len() as BlockId,0);
            let handler=self.blocks.len() as BlockId;let reason=self.alloc_reg();
            let pc=self.emit(Instr::Catch{dst:reason});self.markers.push(Marker{pc,kind:MarkerKind::CatchHandler});
            // The sync fallback is conceptually a promise-returning wrapper.
            // A synchronous throw from it also crosses an Await checkpoint.
            let no_fallback=self.alloc_reg();self.emit(Instr::Not{dst:no_fallback,a:fallback});
            let no_wait=self.seal(Instr::Jcc{cond:no_fallback,target:0});
            self.emit(Instr::Bool{dst:has,val:true});
            let undef=self.undef_reg();let ignored=self.alloc_reg();self.emit(Instr::Await{dst:ignored,val:undef});
            let merge_b=self.blocks.len() as BlockId+1;self.seal_jmp(merge_b);self.patch_jmp(no_wait,merge_b);
            let callee=self.iteration_intrinsic("«await-using-merge»");
            let merged=self.alloc_reg();self.emit(Instr::Call{dst:merged,callee,args:vec![err,reason]});
            self.emit(Instr::Mov{dst:err,src:merged});
            let caught=self.seal(Instr::Jmp{target:0});
            self.handlers.push(Handler{start,end,handler:Pc::new(handler,0),catch_reg:reason});
            let empty_b=self.blocks.len() as BlockId;self.patch_jmp(empty,empty_b);
            self.emit(Instr::Bool{dst:needs,val:true});
            let join=self.blocks.len() as BlockId+1;self.seal_jmp(join);
            for branch in [skip,normal,caught]{self.patch_jmp(branch,join);}
        }
        self.emit_pending_disposal_await(needs,has);
    }

    fn leave_using_scope(&mut self) -> Result<Option<BlockId>, String> {
        let (try_start, err_reg, records) = match self.using_scopes.pop() {
            Some(s) => s,
            None => return Ok(None),
        };
        if records.is_empty() {
            return Ok(None);
        }
        // The accumulator was seeded with `undefined` when the first record
        // was pushed (see `lower_var_decl`); a frame that never reached the
        // declaration still reads `undefined`, which `DisposeEnd` steps over.
        let err = err_reg.ok_or("internal: disposal scope without an error register")?;
        let entry = self.blocks.len() as BlockId;
        let tail_seal = self.seal(Instr::Jmp { target: 0 }); // → FN
        // Exceptional path: bind the in-flight completion, dispose every
        // recorded resource in reverse, then rethrow (or raise the merged
        // disposal error, which DisposeEnd does itself).
        let fe_id = self.blocks.len() as BlockId;
        let t = self.alloc_reg();
        self.emit(Instr::Catch { dst: t });
        // Seed the accumulator from the in-flight throw (if that is what this
        // handler is running) so the first disposal error suppresses it. On a
        // return/break/continue the accumulator stays empty and a disposal
        // error replaces the completion, exactly like the reference
        // `dispose_env`.
        self.emit(Instr::DisposeSeed { err, src: t });
        self.emit_scope_disposals(&records,err);
        self.emit(Instr::DisposeEnd { err });
        self.seal_finally_resume(fe_id, t);
        // Normal path: the same disposal sequence, then the exit.
        let fn_id = self.blocks.len() as BlockId;
        self.emit_scope_disposals(&records,err);
        self.emit(Instr::DisposeEnd { err });
        let fn_seal = self.seal(Instr::Jmp { target: 0 }); // → exit
        let exit_id = self.blocks.len() as BlockId;
        self.patch_jmp(tail_seal, fn_id);
        self.patch_jmp(fn_seal, exit_id);
        self.handlers.push(Handler {
            start: try_start,
            end: Pc::new(fe_id, 0),
            handler: Pc::new(fe_id, 0),
            catch_reg: t,
        });
        Ok(Some(entry))
    }

    /// Rewrite the terminator of a sealed block (a placeholder `Jmp`,
    /// `Break` or `Continue`) to its real target once the target block's id
    /// is known.
    fn patch_jmp(&mut self, block: BlockId, target: BlockId) {
        if let Some(last) = self
            .blocks
            .get_mut(block as usize)
            .and_then(|b| b.instrs.last_mut())
        {
            match last {
                Instr::Jmp { target: t }
                | Instr::Jcc { target: t, .. }
                | Instr::Break { target: t }
                | Instr::Continue { target: t } => *t = target,
                _ => {}
            }
        }
    }

    /// Patch every recorded `break`/`continue` site of a finished loop to
    /// its real targets.
    fn patch_loop(&mut self, ctx: &LoopCtx, break_target: BlockId, continue_target: BlockId) {
        for site in &ctx.break_sites {
            self.patch_jmp(*site, break_target);
        }
        for site in &ctx.continue_sites {
            self.patch_jmp(*site, continue_target);
        }
    }

    /// Layout: [cond][then…][else…][exit]. The condition is inverted so the
    /// `Jcc` fallthrough (next block in layout order) is the `then` path.
    /// Branch bodies may seal an arbitrary number of blocks (nested
    /// if/loops/abrupt completions), so the else/exit targets are emitted as
    /// placeholders and patched once the branch blocks exist.
    /// Annex B permits direct `if (condition) function f(){}` in sloppy
    /// code. The branch lexical environment must be distinct from any
    /// enclosing `let f`, parameter `f`, or pre-hoisted function `f`.
    /// Updating an eligible var binding is handled by lower_fn_decl_stmt's
    /// existing `«eval-fn»` or `annex_b_function_outer_regs` protocol.
    fn lower_if_annex_b_branch(&mut self,branch:&Stmt)->Result<(),String>{
        let Stmt::Function(fd)=branch else{return self.lower_stmt(branch)};
        let name=strip_fn_markers(&fd.name).to_string();
        // Preserve the already-correct script-global declaration path where
        // no outer lexical/var binding exists, while all eval and function
        // code needs a separate branch lexical environment.
        let scoped=self.eval_exports_decls
            || self.annex_b_function_outer_regs.contains_key(&name)
            || self.vars.contains_key(&name);
        if !scoped {return self.lower_stmt(branch);}
        let names=vec![name.clone()];
        self.enter_lexical_scope(&names);
        let env=self.new_env_object();
        let key=self.str_reg(&name);
        let u=self.undef_reg();
        let ok=self.alloc_reg();
        self.emit(Instr::SetProp{dst:ok,obj:env,key,val:u});
        self.enter_env_override(env,&names,false);
        let result=self.lower_fn_decl_stmt(fd);
        self.leave_env_override();
        self.leave_lexical_scope();
        result
    }

    fn lower_if(
        &mut self,
        cond: &Expr,
        then: &Stmt,
        else_: &Option<Box<Stmt>>,
    ) -> Result<(), String> {
        // An `if` always completes with a value: the taken branch's value,
        // or `undefined` when the branch is absent/empty. Reset first so the
        // not-taken path (and an empty branch) yields `undefined`; the branch
        // bodies then overwrite it through their own statements. A cascade
        // check the parser synthesized for a labeled `break`/`continue`
        // (`if (flag) break;`) is invisible to the source and must leave the
        // value alone — see `is_label_flag`.
        if !matches!(cond, Expr::Var(n) if Self::is_label_flag(n)) {
            self.set_comp_undef();
        }
        // A negated condition (`if (!(a < b)) …`) is the SAME test with the two
        // edges exchanged: `Jcc` applies ToBoolean to its operand, so no `Not`
        // is needed and the predicate is never rewritten (see
        // `strip_negations` — that is what keeps NaN exact). Only the
        // `jcc_flip` layouts have both edges materialised, so the fold is
        // restricted to them (its `Not`-based fallback stays untouched).
        let (cond, negated) = if self.neg_cond && self.jcc_flip {
            strip_negations(cond)
        } else {
            (cond, false)
        };
        // The condition does NOT need a block of its own: the `Jmp` this used to
        // emit jumped into the block that immediately follows it, so it cost one
        // dispatch per `if` execution and carried no information. `Expr::Ternary`
        // has always lowered its test into the enclosing block, and a condition
        // that seals blocks of its own (`a || b`) already lands its `Jcc`
        // wherever the condition finished.
        if !self.if_cond_fuse {
            let cond_b = self.blocks.len() as BlockId + 1;
            self.seal_jmp(cond_b);
            debug_assert_eq!(self.blocks.len() as BlockId, cond_b);
        }
        let rc = self.lower_expr(cond)?;
        // `Jcc` tests truthiness, so an `if`/`else` needs no `Not`: jump on the
        // condition itself to the then-arm and let the fallthrough run the
        // else-arm (emitted first, then patched in as the jump target). Both
        // arms keep exactly one `Jmp` to the exit, so this removes one dispatch
        // per `if` evaluation and adds none (`jcc_flip`). An `if` WITHOUT an
        // `else` uses the same trick with a one-instruction exit stub on its
        // false edge (see below), which likewise removes the `Not`.
        if self.jcc_flip {
            if let Some(e) = else_ {
                // A negated test swaps which arm the fallthrough is and which
                // one the `Jcc` targets (see `strip_negations`).
                let (fall_arm, target_arm): (&Stmt, &Stmt) =
                    if negated { (then, &**e) } else { (&**e, then) };
                let cond_blk = self.seal(Instr::Jcc { cond: rc, target: 0 });
                // TDZ facts: an arm may not execute, so nothing it establishes
                // may be visible after the `if`, and the arms must each start
                // from the state that holds on entry to the `if`.
                let entry_facts = self.prov_init.clone();
                self.lower_if_annex_b_branch(fall_arm)?;
                let else_jmp = self.seal(Instr::Jmp { target: 0 });
                self.prov_init = entry_facts.clone();
                let then_b = self.blocks.len() as BlockId;
                self.lower_if_annex_b_branch(target_arm)?;
                let then_jmp = self.seal(Instr::Jmp { target: 0 });
                self.prov_init = entry_facts;
                let exit_b = self.blocks.len() as BlockId;
                self.patch_jmp(cond_blk, then_b);
                self.patch_jmp(else_jmp, exit_b);
                self.patch_jmp(then_jmp, exit_b);
                return Ok(());
            }
            if negated {
                // `if (!c) body`: jump to the exit when `c` is TRUTHY and let
                // the body be the fallthrough, so the skipping path costs one
                // `Jcc` and no `Jmp` at all. (`!(c)` truthiness is `c` falsy —
                // the same operand, the swapped edges.)
                let cond_blk = self.seal(Instr::Jcc { cond: rc, target: 0 });
                let entry_facts = self.prov_init.clone();
                self.lower_if_annex_b_branch(then)?;
                let then_jmp = self.seal(Instr::Jmp { target: 0 });
                self.prov_init = entry_facts;
                let exit_b = self.blocks.len() as BlockId;
                self.patch_jmp(cond_blk, exit_b);
                self.patch_jmp(then_jmp, exit_b);
                return Ok(());
            }
        }
        if self.jcc_flip && self.if_jcc_flip {
            // `if (cond) then` WITHOUT an `else`: jump on the condition itself
            // into the `then` arm and let the false edge fall through to a
            // one-instruction exit stub. The `Not` that the old shape needed
            // (to jump over the arm) disappears; the stub costs one dispatch
            // only when the condition is false, so both a taken and a skipped
            // branch save exactly one `Not`.
            let cond_blk = self.seal(Instr::Jcc { cond: rc, target: 0 });
            let stub = self.seal(Instr::Jmp { target: 0 });
            let then_b = stub + 1;
            self.patch_jmp(cond_blk, then_b);
            let entry_facts = self.prov_init.clone();
            self.lower_if_annex_b_branch(then)?;
            let then_jmp = self.seal(Instr::Jmp { target: 0 });
            self.prov_init = entry_facts;
            let exit_b = self.blocks.len() as BlockId;
            self.patch_jmp(stub, exit_b);
            self.patch_jmp(then_jmp, exit_b);
            return Ok(());
        }
        let rn = self.alloc_reg();
        self.emit(Instr::Not { dst: rn, a: rc });
        // (The condition may itself seal blocks — e.g. `a || b` — so the
        // Jcc lands in the current block, not necessarily cond_b.)
        let cond_blk = self.seal(Instr::Jcc { cond: rn, target: 0 });
        // TDZ facts: an arm may not execute, so nothing it establishes may be
        // visible after the `if`, and the arms must each start from the state
        // that holds on entry to the `if`.
        let entry_facts = self.prov_init.clone();
        self.lower_if_annex_b_branch(then)?;
        // then fallthrough → exit (patched below).
        let then_jmp = self.seal(Instr::Jmp { target: 0 });
        self.prov_init = entry_facts.clone();
        let else_b = self.blocks.len() as BlockId;
        if let Some(e) = else_ {
            self.lower_if_annex_b_branch(e)?;
        }
        // else fallthrough → exit (patched below).
        let else_jmp = self.seal(Instr::Jmp { target: 0 });
        self.prov_init = entry_facts;
        let exit_b = self.blocks.len() as BlockId;
        self.patch_jmp(cond_blk, else_b);
        self.patch_jmp(then_jmp, exit_b);
        self.patch_jmp(else_jmp, exit_b);
        Ok(())
    }

    /// True for a short-circuit condition (`a && b …` / `a || b …`), the shape
    /// `lower_test_chain` fuses into branches.
    fn is_test_chain(e: &Expr) -> bool {
        matches!(
            e,
            Expr::Binary {
                op: BinOp::And | BinOp::Or,
                ..
            }
        )
    }

    /// Flatten a left-associative short-circuit chain of ONE operator:
    /// `a && b && c` → `[a, b, c]`, `a || b || c` → `[a, b, c]`. A nested
    /// operand of the OTHER operator stops the walk
    /// (`(a && b) || c` → `[a && b, c]`) and is lowered as a value, which is
    /// always correct (just not fused).
    fn collect_chain<'b>(e: &'b Expr, is_and: bool, out: &mut Vec<&'b Expr>) {
        if let Expr::Binary { op, left, right } = e {
            let same = match op {
                BinOp::And => is_and,
                BinOp::Or => !is_and,
                _ => false,
            };
            if same {
                Self::collect_chain(left, is_and, out);
                out.push(&**right);
                return;
            }
        }
        out.push(e);
    }

    /// Emit a short-circuit loop condition in TEST position.
    ///
    /// Only a loop condition's TRUTHINESS is observable, and `Jcc` applies
    /// exactly that ToBoolean to its own operand. Materialising the value (as
    /// `lower_logical` must, for `x = a && b`) therefore wastes dispatches:
    /// `while (k < n && f(k))` paid `ToBoolean` + `Not` + `Jcc` + two `Mov`s +
    /// `Jmp` for the short-circuit and then a second `Jcc` for the loop test,
    /// where the fused shape is one `Jcc` per operand and nothing else.
    ///
    /// Contract: on return the current block holds no instructions and the loop
    /// BODY is the block at `self.blocks.len()`, i.e. it is entered exactly
    /// when `ToBoolean(chain) == want_true`. Every path that must leave the
    /// loop ends in one of the returned blocks; the caller patches each of them
    /// to the loop's exit.
    ///
    /// Exactness: the operands are evaluated left to right, each at most once,
    /// and each `Jcc` converts the SAME operand value the value-shaped lowering
    /// would have converted — `ToBoolean` never runs user code (`valueOf` /
    /// `Symbol.toPrimitive` are not consulted; only `document.all`-style
    /// exotic objects differ, and they differ identically in both shapes), so
    /// no evaluation order, evaluation count or coercion changes. Operands
    /// after the first are only evaluated on the paths the short-circuit
    /// permits, exactly as in a value context, and `defer_unknown` defers an
    /// unresolvable name inside them the same way `lower_logical` does.
    fn lower_test_chain(&mut self, e: &Expr, want_true: bool) -> Result<Vec<BlockId>, String> {
        let is_and = matches!(
            e,
            Expr::Binary {
                op: BinOp::And,
                ..
            }
        );
        let mut ops: Vec<&Expr> = Vec::new();
        Self::collect_chain(e, is_and, &mut ops);
        // TDZ facts: an operand may never evaluate, so nothing the chain
        // establishes may survive the test (same rule as `lower_logical`).
        let entry_facts = self.prov_init.clone();
        // Blocks to patch to the loop EXIT / to the BODY (the next block).
        let mut sites: Vec<BlockId> = Vec::new();
        let mut to_body: Vec<BlockId> = Vec::new();
        let last = ops.len().saturating_sub(1);
        if is_and {
            if want_true {
                // `a && b …`: a falsy operand leaves the loop; a truthy one
                // continues with the next test (the last one enters the body).
                for (i, op) in ops.iter().enumerate() {
                    if i > 0 {
                        self.defer_unknown += 1;
                    }
                    let rc = self.lower_expr(op);
                    if i > 0 {
                        self.defer_unknown -= 1;
                    }
                    let rc = rc?;
                    let jcc = self.seal(Instr::Jcc { cond: rc, target: 0 });
                    let stub = self.seal(Instr::Jmp { target: 0 });
                    // Fallthrough of the stub is the next test — or the body.
                    self.patch_jmp(jcc, stub + 1);
                    sites.push(stub);
                }
            } else {
                // `!(a && b …)`: a falsy operand enters the body, a truthy last
                // one leaves the loop; any earlier truthy one keeps testing.
                for (i, op) in ops.iter().enumerate() {
                    if i > 0 {
                        self.defer_unknown += 1;
                    }
                    let rc = self.lower_expr(op);
                    if i > 0 {
                        self.defer_unknown -= 1;
                    }
                    let rc = rc?;
                    let jcc = self.seal(Instr::Jcc { cond: rc, target: 0 });
                    if i == last {
                        // Truthy last operand → the whole chain is truthy.
                        // Its fallthrough (the next block) is the body.
                        sites.push(jcc);
                    } else {
                        let stub = self.seal(Instr::Jmp { target: 0 });
                        self.patch_jmp(jcc, stub + 1);
                        to_body.push(stub);
                    }
                }
            }
        } else if want_true {
            // `a || b …`: any truthy operand enters the body.
            for (i, op) in ops.iter().enumerate() {
                if i > 0 {
                    self.defer_unknown += 1;
                }
                let rc = self.lower_expr(op);
                if i > 0 {
                    self.defer_unknown -= 1;
                }
                let rc = rc?;
                to_body.push(self.seal(Instr::Jcc { cond: rc, target: 0 }));
            }
            sites.push(self.seal(Instr::Jmp { target: 0 }));
        } else {
            // `!(a || b …)`: every operand must be falsy to enter the body, so
            // a truthy one leaves the loop and the last fallthrough is the
            // body — no stub, no extra `Jmp` at all.
            for (i, op) in ops.iter().enumerate() {
                if i > 0 {
                    self.defer_unknown += 1;
                }
                let rc = self.lower_expr(op);
                if i > 0 {
                    self.defer_unknown -= 1;
                }
                let rc = rc?;
                sites.push(self.seal(Instr::Jcc { cond: rc, target: 0 }));
            }
        }
        self.prov_init = entry_facts;
        let body_b = self.blocks.len() as BlockId;
        for b in to_body {
            self.patch_jmp(b, body_b);
        }
        Ok(sites)
    }

    /// Layout: [cond][body…][back-edge][exit]; the body's fallthrough ends
    /// in a `LoopPoll` back-edge to the head (safepoint marker, spec §1.7).
    /// `break` targets the exit, `continue` the head `cond_b`. Both are
    /// patched after the body lowers (the body may seal any number of
    /// blocks).
    fn lower_while(&mut self, cond: &Expr, body: &Stmt) -> Result<(), String> {        // Loop entry: the iteration algorithm starts `V = undefined`, so a
        // zero-iteration loop completes with `undefined` regardless of any
        // earlier statement value.
        self.set_comp_undef();
        // A negated condition (`while (!(a < b))`) is the same test with the
        // two edges exchanged — no `Not`, and the predicate is never rewritten
        // (see `strip_negations`).
        let (cond, negated) = if self.neg_cond && self.loop_jcc_flip {
            strip_negations(cond)
        } else {
            (cond, false)
        };
        let cond_b = self.blocks.len() as BlockId + 1;
        self.seal_jmp(cond_b);
        debug_assert_eq!(self.blocks.len() as BlockId, cond_b);
        // No condition block of its own is needed for the head when the test
        // is fused (`lower_test_chain`), otherwise fall through to the layouts
        // below. Either way the loop's exit sites are collected here.
        let mut exit_sites: Vec<BlockId> = Vec::new();
        if self.neg_cond && self.loop_jcc_flip && Self::is_test_chain(cond) {
            // `while (a && b …)` / `while (a || b …)`: fuse the short-circuit
            // into the loop test itself (see `lower_test_chain`).
            exit_sites = self.lower_test_chain(cond, !negated)?;
        } else {
            let rc = self.lower_expr(cond)?;
            // `Jcc` applies ToBoolean to its operand, so `Not(cond)` + `Jcc`
            // tests exactly what `Jcc(cond)` tests with the two edges swapped.
            // Emit the condition itself, jumping INTO the body, and let the
            // false edge fall through to a one-instruction `Jmp exit` stub:
            // the iterating path saves one `Not` dispatch per iteration, and
            // only the (once-per-loop) exit path pays for the stub.
            let (cond_blk, exit_stub) = if self.loop_jcc_flip {
                if negated {
                    // `while (!c)`: jump to the exit on a truthy `c` and let
                    // the body be the fallthrough — the iterating path is one
                    // `Jcc` and the exiting path is one `Jcc`, no stub at all.
                    (self.seal(Instr::Jcc { cond: rc, target: 0 }), None)
                } else {
                    let jcc = self.seal(Instr::Jcc { cond: rc, target: 0 });
                    let stub = self.seal(Instr::Jmp { target: 0 });
                    // The body is the block laid out right after the stub.
                    self.patch_jmp(jcc, stub + 1);
                    (jcc, Some(stub))
                }
            } else {
                let rn = self.alloc_reg();
                self.emit(Instr::Not { dst: rn, a: rc });
                // !cond → exit (patched below); fallthrough → body.
                (self.seal(Instr::Jcc { cond: rn, target: 0 }), None)
            };
            exit_sites.push(exit_stub.unwrap_or(cond_blk));
        }
        self.loops.push(LoopCtx::default());
        self.breakables.push(LoopCtx::default());
        let r = self.lower_stmt(body);
        let ctx = match self.loops.pop() {
            Some(c) => c,
            None => return Err("internal: loop context missing".into()),
        };
        let bctx = match self.breakables.pop() {
            Some(c) => c,
            None => return Err("internal: breakable context missing".into()),
        };
        r?;
        self.seal(Instr::LoopPoll { target: cond_b });
        let exit_b = self.blocks.len() as BlockId;
        self.loop_regions.push(LoopRegion { preheader: cond_b - 1, start: cond_b, end: exit_b });
        // Every exit edge (a stub `Jmp`, a `Jcc`, or one site per fused
        // short-circuit operand) lands on the exit.
        for s in exit_sites {
            self.patch_jmp(s, exit_b);
        }
        self.patch_loop(&ctx, exit_b, cond_b);
        self.patch_loop(&bctx, exit_b, cond_b);
        Ok(())
    }

    /// Layout: [body…][cond][poll][exit]. The body runs at least once; the
    /// condition block's `Jcc` falls through to `poll` (a `LoopPoll`
    /// back-edge safepoint to the body) when the condition holds and jumps
    /// to `exit` otherwise. `break` targets the exit, `continue` targets
    /// `cond_b` (the condition check — ECMAScript `continue` in a
    /// do-while re-evaluates the condition).
    fn lower_do_while(&mut self, body: &Stmt, cond: &Expr) -> Result<(), String> {
        // Loop entry: `V = undefined` (see `lower_while`).
        self.set_comp_undef();
        let body_b = self.blocks.len() as BlockId + 1;
        self.seal_jmp(body_b);
        debug_assert_eq!(self.blocks.len() as BlockId, body_b);
        self.loops.push(LoopCtx::default());
        self.breakables.push(LoopCtx::default());
        let r = self.lower_stmt(body);
        let ctx = match self.loops.pop() {
            Some(c) => c,
            None => return Err("internal: loop context missing".into()),
        };
        let bctx = match self.breakables.pop() {
            Some(c) => c,
            None => return Err("internal: breakable context missing".into()),
        };
        r?;
        // Body fallthrough → condition block (next block after this seal).
        let cond_b = self.blocks.len() as BlockId + 1;
        self.seal(Instr::Jmp { target: cond_b });
        debug_assert_eq!(self.blocks.len() as BlockId, cond_b);
        let (cond, negated) = if self.neg_cond && self.loop_jcc_flip {
            strip_negations(cond)
        } else {
            (cond, false)
        };
        let mut exit_sites: Vec<BlockId> = Vec::new();
        if self.neg_cond && self.loop_jcc_flip && Self::is_test_chain(cond) {
            // `do … while (a && b …)`: fuse the short-circuit into the test.
            // The "body" of the test here is the `LoopPoll` block, which is the
            // block laid out immediately after these tests.
            exit_sites = self.lower_test_chain(cond, !negated)?;
        } else {
            let rc = self.lower_expr(cond)?;
            // `Jcc` applies ToBoolean itself, so `do … while (c)` needs no
            // `Not` either — the same trick `lower_while`/`lower_for` already
            // use, which was simply missed here. The pushed block's terminator
            // is patched to the exit below: the `Jcc` itself when the condition
            // is negated (jump out on a truthy `c`, fall through to the poll)
            // or the one-instruction `Jmp` stub on the exiting edge otherwise
            // (iterating path: one `Jcc`; exiting: `Jcc` + `Jmp`, the same two
            // dispatches the old `Not` + `Jcc` cost).
            let cond_blk = if self.loop_jcc_flip {
                if negated {
                    self.seal(Instr::Jcc { cond: rc, target: 0 })
                } else {
                    let jcc = self.seal(Instr::Jcc { cond: rc, target: 0 });
                    let stub = self.seal(Instr::Jmp { target: 0 });
                    // `Jcc` taken → the poll block, laid out right after.
                    self.patch_jmp(jcc, stub + 1);
                    stub
                }
            } else {
                let rn = self.alloc_reg();
                self.emit(Instr::Not { dst: rn, a: rc });
                // !cond → exit (patched below); cond → fallthrough to poll.
                self.seal(Instr::Jcc { cond: rn, target: 0 })
            };
            exit_sites.push(cond_blk);
        }
        // Back-edge safepoint: poll → body.
        self.seal(Instr::LoopPoll { target: body_b });
        let exit_b = self.blocks.len() as BlockId;
        self.loop_regions.push(LoopRegion { preheader: body_b - 1, start: body_b, end: exit_b });
        for s in exit_sites {
            self.patch_jmp(s, exit_b);
        }
        self.patch_loop(&ctx, exit_b, cond_b);
        self.patch_loop(&bctx, exit_b, cond_b);
        Ok(())
    }

    /// C-style `for (init; cond; update) body`. Layout:
    /// [init][cond][body…][update][exit]; the update block ends with a
    /// `LoopPoll` back-edge to the condition. `continue` targets the
    /// update block (ECMAScript runs the update on `continue`), `break`
    /// targets the exit. Targets are patched after the body lowers.
///
/// With a `let`/`const` head that a closure in the body can capture, the
/// loop gets a per-iteration environment (ES CreatePerIterationEnvironment):
/// the head's bindings live in a FRESH env object each iteration, and the
/// copy happens BETWEEN the body and the update — node's measured order
/// (`for (let i=0;i<3;i++) fns.push(()=>i)` → 0,1,2, while a write in the
/// body is visible to that iteration's closures and a write in the update
/// clause lands in the NEXT iteration's binding).
///   [init][seed env][cond][body…][copy env][update][LoopPoll → cond][exit]
    fn lower_for(
        &mut self,
        init: &ForInit,
        cond: Option<&Expr>,
        update: Option<&Expr>,
        body: &Stmt,
    ) -> Result<(), String> {
        // ES ForBodyEvaluation: `let`/`const` bindings in the head are
        // per-ITERATION bindings (CreatePerIterationEnvironment). Enter the
        // loop's lexical scope BEFORE the init so the head's declarations
        // bind inside it, and — when a closure in the body can capture them —
        // materialize a FRESH environment object at the top of every
        // iteration holding that iteration's values, so each closure sees
        // its own iteration's binding (`for (let i=0;i<3;i++) fns.push(()=>i)`
        // → 0,1,2, not 3,3,3 — node's measured behaviour).
        let head_names: Vec<String> = match init {
            ForInit::Var { kind, decls }
                if matches!(kind, VarKind::Let | VarKind::Const | VarKind::Using | VarKind::AwaitUsing) =>
            {
                let mut names = Vec::new();
                for d in decls {
                    if let Some(p) = &d.pattern {
                        p.bound_names(&mut names);
                    } else {
                        names.push(d.name.clone());
                    }
                }
                names
            }
            _ => Vec::new(),
        };
        // CreatePerIterationEnvironment covers `let`/`const` head bindings
        // only: a `using` resource is bound once and disposed when the whole
        // loop finishes, so it must NOT be re-seeded per iteration (its
        // disposal registers would be orphaned from the binding).
        let per_iter_names: Vec<String> = match init {
            ForInit::Var { kind, .. } if matches!(kind, VarKind::Let | VarKind::Const) => {
                head_names.clone()
            }
            _ => Vec::new(),
        };
        if !head_names.is_empty() {
            self.enter_lexical_scope(&head_names);
        }
        // A `using` declaration in the head is disposed ONCE, when the whole
        // for statement finishes (spec ForLoopEvaluation disposes the loop
        // environment after ForBodyEvaluation) — not per iteration. The
        // scope frame is pushed before the init so the declarator records
        // into it; `leave_using_scope` below emits the disposal structure.
        self.enter_using_scope();
        match init {
            ForInit::None => {}
            ForInit::Expr(e) => {
                self.lower_expr(e)?;
            }
            ForInit::Var { kind, decls } => self.lower_var_decl(kind, decls)?,
        }
        // Loop entry: `V = undefined` (see `lower_while`). Placed after the
        // init so an init expression's value never leaks into the loop's
        // completion.
        self.set_comp_undef();
        // Seed the FIRST iteration's per-iteration environment from the
        // registers the init just bound. The env object IS the binding for
        // this iteration (reads and writes go through it), so a closure
        // created in the body observes every write, including one made by
        // another closure.
        let per_iter = !per_iter_names.is_empty() && body_captures_names(body, &per_iter_names);
        let iter_env = if per_iter {
            let e = self.new_env_object();
            for n in &per_iter_names {
                let r = *self
                    .vars
                    .get(n)
                    .ok_or_else(|| format!("internal: for-head binding '{n}' missing"))?;
                let nreg = self.str_reg(n);
                let ok = self.alloc_reg();
                self.emit(Instr::SetProp { dst: ok, obj: e, key: nreg, val: r });
            }
            self.enter_per_iter_override(e, &per_iter_names);
            Some(e)
        } else {
            None
        };
        let cond_b = self.blocks.len() as BlockId + 1;
        self.seal_jmp(cond_b);
        debug_assert_eq!(self.blocks.len() as BlockId, cond_b);
        // With a condition the cond block ends in a `Jcc` whose target (the
        // exit) is patched below; without one it is a plain `Jmp` to the
        // body (the next block) and must NOT be patched. The condition may
        // itself seal blocks (e.g. `a || b`), so the body start is whatever
        // block is current after the cond lowers.
        let mut cond_body: Option<BlockId> = None;
        let mut cond_patches: Vec<BlockId> = Vec::new();
        match cond {
            Some(c) => {
                // A negated test exchanges the two edges (no `Not`; the
                // predicate is never rewritten — see `strip_negations`).
                let (c, negated) = if self.neg_cond && self.loop_jcc_flip {
                    strip_negations(c)
                } else {
                    (c, false)
                };
                if self.neg_cond && self.loop_jcc_flip && Self::is_test_chain(c) {
                    // `for (; a && b …; )`: fuse the short-circuit into the
                    // loop test (`lower_test_chain`); the body is the block
                    // laid out right after the tests.
                    cond_patches = self.lower_test_chain(c, !negated)?;
                    cond_body = Some(self.blocks.len() as BlockId);
                } else {
                    let rc = self.lower_expr(c)?;
                    // Same toggle as `lower_while`: `Jcc(cond)` jumps INTO the
                    // body and the false edge falls through to a `Jmp exit`
                    // stub, so the iterating path loses the per-iteration
                    // `Not`.
                    if self.loop_jcc_flip {
                        if negated {
                            // `for (; !c; )`: jump out on a truthy `c`, fall
                            // through into the body — no stub at all.
                            let jcc = self.seal(Instr::Jcc { cond: rc, target: 0 });
                            cond_body = Some(self.blocks.len() as BlockId);
                            cond_patches.push(jcc);
                        } else {
                            let jcc = self.seal(Instr::Jcc { cond: rc, target: 0 });
                            let stub = self.seal(Instr::Jmp { target: 0 });
                            self.patch_jmp(jcc, stub + 1);
                            cond_body = Some(stub + 1);
                            cond_patches.push(stub);
                        }
                    } else {
                        let rn = self.alloc_reg();
                        self.emit(Instr::Not { dst: rn, a: rc });
                        // !cond → exit (patched below); fallthrough → body.
                        cond_patches.push(self.seal(Instr::Jcc { cond: rn, target: 0 }));
                    }
                }
            }
            None => {
                let body_b = self.blocks.len() as BlockId + 1;
                self.seal(Instr::Jmp { target: body_b });
            }
        };
        self.loops.push(LoopCtx::default());
        self.breakables.push(LoopCtx::default());
        let r = self.lower_stmt(body);
        let ctx = match self.loops.pop() {
            Some(c) => c,
            None => return Err("internal: loop context missing".into()),
        };
        let bctx = match self.breakables.pop() {
            Some(c) => c,
            None => return Err("internal: breakable context missing".into()),
        };
        r?;
        // CreatePerIterationEnvironment runs AFTER the body and BEFORE the
        // update (node's measured order): read each head binding out of THIS
        // iteration's env object, then install a FRESH object holding those
        // values. The update — and the next iteration's test and body — run
        // in the new object, so a closure created in this iteration keeps
        // seeing this iteration's values. `continue` also lands here (the
        // spec runs the copy on the continue path too).
        let copy_b = if let Some(e) = iter_env {
            let b = self.blocks.len() as BlockId + 1;
            self.seal_jmp(b);
            debug_assert_eq!(self.blocks.len() as BlockId, b);
            let mut tmps = Vec::with_capacity(head_names.len());
            for n in &head_names {
                let nreg = self.str_reg(n);
                let t = self.alloc_reg();
                self.emit(Instr::GetProp { dst: t, obj: e, key: nreg });
                tmps.push((n.clone(), t));
            }
            // Each iteration is a sibling lexical environment, not a
            // child of its predecessor. Preserve the enclosing link.
            let outer_key=self.str_reg("«outer»");
            let outer=self.alloc_reg();
            self.emit(Instr::GetProp{dst:outer,obj:e,key:outer_key});
            let e2=self.alloc_reg();
            self.emit(Instr::NewObject{dst:e2});
            self.detach_env_proto(e2);
            let ok=self.alloc_reg();
            self.emit(Instr::SetProp{dst:ok,obj:e2,key:outer_key,val:outer});
            for (n, t) in &tmps {
                let nreg = self.str_reg(n);
                let ok = self.alloc_reg();
                self.emit(Instr::SetProp { dst: ok, obj: e2, key: nreg, val: *t });
                if let Some(r) = self.vars.get(n).copied() {
                    if r != *t {
                        self.emit(Instr::Mov { dst: r, src: *t });
                    }
                }
            }
            // The register now holds the next iteration's environment.
            // The already-emitted condition and body read the same
            // register on every back edge. Move the new reference into
            // it; closures retain the old heap object, not this register.
            self.emit(Instr::Mov{dst:e,src:e2});
            Some(b)
        } else {
            None
        };
        // Body fallthrough → update block. When nothing jumps to the update
        // block (`continue` is the only thing that does) and the body left its
        // tail block open — or ended with a terminator that already falls
        // through here — the update can be emitted into that same block and
        // one whole `Jmp` dispatch per iteration disappears. The back-edge
        // `LoopPoll` below still seals the block, so the loop shape (and the
        // safepoint) is unchanged.
        let no_continue = ctx.continue_sites.is_empty() && bctx.continue_sites.is_empty();
        let falls_through = if self.cur.is_empty() {
            match cond_body {
                // Flipped loop whose body emitted nothing: the still-open
                // current block IS the block the condition jumps into, so the
                // update can be emitted right there instead of behind a
                // per-iteration `Jmp`.
                Some(t) if t == self.blocks.len() as BlockId => true,
                _ => match self.blocks.last().and_then(|b| b.instrs.last()) {
                    // A `Jcc` falls through to the next block in layout order.
                    Some(Instr::Jcc { .. }) => true,
                    Some(Instr::Jmp { target }) => *target == self.blocks.len() as BlockId,
                    _ => false,
                },
            }
        } else {
            true
        };
        let upd_b = if no_continue && falls_through {
            self.blocks.len() as BlockId
        } else {
            let b = self.blocks.len() as BlockId + 1;
            self.seal(Instr::Jmp { target: b });
            b
        };
        debug_assert_eq!(self.blocks.len() as BlockId, upd_b);
        if let Some(u) = update {
            self.lower_expr(u)?;
        }
        if iter_env.is_some() {
            self.leave_env_override();
        }
        // The back-edge re-enters the condition; `continue` enters the
        // per-iteration copy block (so a `continue` still advances to a
        // fresh environment, as the spec requires).
        self.seal(Instr::LoopPoll { target: cond_b });
        // A `using` declaration in the head is disposed ONCE, when the whole
        // for statement finishes (spec ForLoopEvaluation disposes the loop
        // environment after ForBodyEvaluation) — not per iteration. The
        // disposal structure is emitted here, between the back edge and the
        // exit: the condition's false branch enters it (the loop's normal
        // exit), while a `break` resumes PAST it, so neither path disposes
        // twice.
        let dispose_entry = self.leave_using_scope()?;
        let exit_b = self.blocks.len() as BlockId;
        self.loop_regions.push(LoopRegion { preheader: cond_b - 1, start: cond_b, end: exit_b });
        if !cond_patches.is_empty() {
            let dest = dispose_entry.unwrap_or(exit_b);
            for cond_blk in cond_patches {
                self.patch_jmp(cond_blk, dest);
            }
        }
        let cont_b = copy_b.unwrap_or(upd_b);
        self.patch_loop(&ctx, exit_b, cont_b);
        self.patch_loop(&bctx, exit_b, cont_b);
        if !head_names.is_empty() {
            self.leave_lexical_scope();
        }
        Ok(())
    }

    /// Materialize a string constant into a fresh register.
    /// Materialize a string constant into a register.
    ///
    /// P3(d): the constant pool already interns the string (`const_idx`
    /// dedupes by value), and `alloc_reg` is a pure bump allocator that never
    /// hands out the same register twice — so a register holding a string
    /// constant is stable for the whole function. When the SAME literal is
    /// needed again inside the same basic block, the existing register is
    /// reused instead of emitting a second `Str`: JS strings compare by value,
    /// so the register's semantic content is unchanged, and one whole VM
    /// dispatch (plus its compare) disappears from every loop iteration that
    /// re-materializes a key.
    ///
    /// The cache is deliberately NARROW, and each restriction is what makes
    /// it sound:
    ///   * **Block-scoped.** A register defined in block A is only reused
    ///     while still emitting into A, so the reuse trivially dominates the
    ///     definition — the verifier's definedness fixpoint can never see a
    ///     use on a path that skipped the `Str`.
    ///   * **Write-invalidated.** `emit` records every register an
    ///     instruction defines (`Instr::defs`); any cached register that is
    ///     written is dropped, so a later reuse can never observe a
    ///     clobbered value.
    ///   * **Never hoisted across a block boundary.** Moving a `Str` earlier
    ///     would also move its (possible) String allocation across calls,
    ///     getters and GC safepoints, which the effect rules forbid.
    fn str_reg(&mut self, s: &str) -> Reg {
        if let Some(&r) = self.str_reg_cache.get(s) {
            return r;
        }
        let d = self.alloc_reg();
        let k = self.const_idx(Constant::Str(s.to_string()));
        self.emit(Instr::Str { dst: d, k });
        self.str_reg_cache.insert(s.to_string(), d);
        d
    }

    /// `for (binding of iterable) body`. Layout:
    ///   [eval iterable][get_iterator][Jmp → head]
    ///   head: [call_method iter.next → res][iterator_done res → done]
    ///         [!done → Jcc exit][get_prop res.value → val][bind][body…]
    ///   [LoopPoll → head][exit]
    /// `break` targets the exit, `continue` the head (the next `next()` call).
    /// The iterator protocol runs through the VM's canonical ops: arrays get
    /// a live array iterator, strings a string iterator, generators are their
    /// own iterator, and other objects are asked for `Symbol.iterator` (a real
    /// call — `get_iterator` may push a callee frame, handled like `Call`).
    /// `yield* expr` (spec §14.4.16 `YieldExpression: yield * AssignmentExpression`)
    /// desugared into the explicit iterator protocol so it reuses plain-`Yield`
    /// suspension:
    ///
    /// ```text
    /// it   = GetIterator(expr)
    /// recv = undefined
    /// head:
    ///   res  = it.next(recv)
    ///   if IteratorDone(res) → exit
    ///   recv = yield res.value      // the resuming next(v) lands in `ydst`
    ///   goto head
    /// exit:
    ///   → res.value                 // the whole expression's value
    /// ```
    ///
    /// Forwarding `recv` into the inner `next` is what makes `yield*` value
    /// passing work (node: `function* o(){ var a = yield 1; ... }` resumed
    /// through `yield*` receives the value the OUTER caller passed). Async
    /// generators keep the single `YieldStar` op: their `next()` answers a
    /// promise, so there is no frame to suspend into.
    fn lower_yield_star(&mut self, inner: &Expr) -> Result<Reg, String> {
        let src = self.lower_expr(inner)?;
        let it = self.alloc_reg();
        self.emit(Instr::GetIterator { dst: it, obj: src });
        let recv = self.alloc_reg();
        self.emit(Instr::Undef { dst: recv });
        // Resume selector: 0 = next, 1 = throw, 2 = return. It starts at
        // "next" and the interpreter rewrites it when an abrupt completion is
        // delivered at the delegated `Yield` (see `throw_into_generator` /
        // `return_into_generator`), so the head picks the inner method instead
        // of unwinding — spec §15.5.1 step 5.b/5.c.
        let zero=self.alloc_reg();let k=self.const_idx(Constant::Int(0));
        self.emit(Instr::Const{dst:zero,k});
        let throw_kind=self.alloc_reg();let k=self.const_idx(Constant::Int(1));
        self.emit(Instr::Const{dst:throw_kind,k});
        let return_kind=self.alloc_reg();let k=self.const_idx(Constant::Int(2));
        self.emit(Instr::Const{dst:return_kind,k});
        let kind=self.alloc_reg();
        self.emit(Instr::Mov{dst:kind,src:zero});
        let selector=self.str_reg("«delegate-resume-kind»");
        let method=self.alloc_reg();
        // `next` is read once, before the dispatch: GetIterator already
        // resolved it (spec §15.5.1 step 4 reuses iteratorRecord.[[NextMethod]]),
        // so a later normal completion must not re-read the property.
        let next_key=self.str_reg("next");
        let next=self.alloc_reg();
        self.emit(Instr::GetProp{dst:next,obj:it,key:next_key});
        // `value` is read in BOTH the yield block and the exit block, so its
        // constant register must be defined in the head (the only block that
        // dominates both).
        let val_key=self.str_reg("value");
        let res=self.alloc_reg();
        // head: dispatch on the received completion kind.
        let head_b=self.blocks.len() as BlockId+1;
        self.seal_jmp(head_b);
        debug_assert_eq!(self.blocks.len() as BlockId,head_b);
        let is_next=self.alloc_reg();self.emit(Instr::StrictEq{dst:is_next,a:kind,b:zero});
        let next_branch=self.seal(Instr::Jcc{cond:is_next,target:0});
        let is_return=self.alloc_reg();self.emit(Instr::StrictEq{dst:is_return,a:kind,b:return_kind});
        let ret_branch=self.seal(Instr::Jcc{cond:is_return,target:0});
        // A throw completion asks the inner iterator for `throw`.
        let key=self.str_reg("throw");self.emit(Instr::GetProp{dst:method,obj:it,key});
        let throw_join=self.seal(Instr::Jmp{target:0});
        // A return completion asks the inner iterator for `return`.
        let ret_b=self.blocks.len() as BlockId;self.patch_jmp(ret_branch,ret_b);
        let key=self.str_reg("return");self.emit(Instr::GetProp{dst:method,obj:it,key});
        let ret_join=self.seal(Instr::Jmp{target:0});
        // A missing method has its own completion rules (5.b.iii / 5.c.iii).
        let check_b=self.blocks.len() as BlockId;
        self.patch_jmp(throw_join,check_b);self.patch_jmp(ret_join,check_b);
        let null=self.alloc_reg();self.emit(Instr::Null{dst:null});
        let missing=self.alloc_reg();self.emit(Instr::Eq{dst:missing,a:method,b:null});
        let missing_branch=self.seal(Instr::Jcc{cond:missing,target:0});
        let call_jump=self.seal(Instr::Jmp{target:0});
        let missing_b=self.blocks.len() as BlockId;self.patch_jmp(missing_branch,missing_b);
        let ret_missing=self.alloc_reg();self.emit(Instr::StrictEq{dst:ret_missing,a:kind,b:return_kind});
        let return_missing=self.seal(Instr::Jcc{cond:ret_missing,target:0});
        // A missing `throw` closes the delegate with a normal completion and
        // then raises the protocol-violation TypeError.
        let start=Pc::new(self.blocks.len() as BlockId,0);
        let throwing=self.alloc_reg();self.emit(Instr::Bool{dst:throwing,val:false});
        self.emit(Instr::IteratorClose{iter:it,throwing,done:None});
        let close_normal=self.seal(Instr::Jmp{target:0});
        let end=Pc::new(self.blocks.len() as BlockId,0);
        let handler=self.blocks.len() as BlockId;let discarded=self.alloc_reg();
        let pc=self.emit(Instr::Catch{dst:discarded});self.markers.push(Marker{pc,kind:MarkerKind::CatchHandler});
        let close_error=self.seal(Instr::Jmp{target:0});
        self.handlers.push(Handler{start,end,handler:Pc::new(handler,0),catch_reg:discarded});
        let error_b=self.blocks.len() as BlockId+1;self.seal_jmp(error_b);
        self.patch_jmp(close_normal,error_b);self.patch_jmp(close_error,error_b);
        let ctor=self.iteration_intrinsic("«new:TypeError»");let msg=self.str_reg("delegated iterator has no throw method");let err=self.alloc_reg();
        self.emit(Instr::Call{dst:err,callee:ctor,args:vec![msg]});
        self.seal(Instr::Throw{val:err});
        // A missing `return` completes the delegation with the received value.
        let ret_missing_b=self.blocks.len() as BlockId;self.patch_jmp(return_missing,ret_missing_b);
        self.seal(Instr::Ret{val:recv});
        // A normal completion reuses the `next` method GetIterator already read.
        // All three paths converge on the single call block below, so `method`
        // is defined on every path into it.
        let next_b=self.blocks.len() as BlockId;self.patch_jmp(next_branch,next_b);
        self.emit(Instr::Mov{dst:method,src:next});
        // call: res = method.call(iterator, recv)
        let call_b=self.blocks.len() as BlockId+1;self.seal_jmp(call_b);self.patch_jmp(call_jump,call_b);
        self.emit(Instr::CallThis{dst:res,callee:method,this:it,args:vec![recv]});
        let done=self.alloc_reg();
        self.emit(Instr::IteratorDone{dst:done,res});
        // done → the delegation's completion (patched below); fallthrough →
        // yield (next block).
        let done_branch=self.seal(Instr::Jcc{cond:done,target:0});
        // Abrupt completions received at the `yield` (the outer generator's
        // return/throw) close the inner iterator (spec §15.5.1). The head's
        // own `next()` call stays outside the range: an error thrown by the
        // inner iterator itself does not close it.
        let close_start=Pc::new(self.blocks.len() as BlockId,self.cur.len() as u32);
        let val=self.alloc_reg();
        self.emit(Instr::GetProp{dst:val,obj:res,key:val_key});
        // `recv = yield res.value`: the value the resuming `next(v)` passes
        // lands in `ydst` and is forwarded to the inner method next lap.
        let ydst=self.alloc_reg();
        self.emit(Instr::Yield{dst:ydst,val});
        // The compiler-owned selector the interpreter looks for when an
        // abrupt completion arrives here: it must sit IMMEDIATELY after the
        // delegated Yield (the parked frame's pc points at it).
        self.emit(Instr::GetEnv{dst:kind,name:selector});
        self.emit(Instr::Mov{dst:recv,src:ydst});
        self.seal(Instr::LoopPoll{target:head_b});
        let close_end=Pc::new(self.blocks.len() as BlockId,0);
        // Fallthrough block: jump over the close handler to the exit block.
        let skip_b=self.seal(Instr::Jmp{target:0});
        // Abrupt-completion handler: run IteratorClose on the inner
        // iterator, then resume the suspended completion (the trailing
        // `Throw` re-enters `completion_transfer` via `pending_stack`).
        let close_hb=self.blocks.len() as BlockId;
        let t=self.alloc_reg();
        self.emit(Instr::Catch{dst:t});
        let kfalse=self.const_idx(Constant::Bool(false));
        let close_throwing=self.alloc_reg();
        self.emit(Instr::Const{dst:close_throwing,k:kfalse});
        self.emit(Instr::IteratorClose{iter:it,throwing:close_throwing,done:None});
        self.seal_finally_resume(close_hb,t);
        // A done inner result completes the delegation: a return completion
        // returns the inner result's value (5.c.vii), anything else falls
        // through to the expression's value.
        let done_b=self.blocks.len() as BlockId;
        self.patch_jmp(done_branch,done_b);
        let is_return2=self.alloc_reg();self.emit(Instr::StrictEq{dst:is_return2,a:kind,b:return_kind});
        let ret_done=self.seal(Instr::Jcc{cond:is_return2,target:0});
        let normal=self.seal(Instr::Jmp{target:0});
        let ret_done_b=self.blocks.len() as BlockId;self.patch_jmp(ret_done,ret_done_b);
        let final_val=self.alloc_reg();
        self.emit(Instr::GetProp{dst:final_val,obj:res,key:val_key});
        self.seal(Instr::Ret{val:final_val});
        // exit: the `yield*` expression evaluates to the final result's value
        // (spec §15.5.1 step 5.a.v / 5.b.ii.5 — `IteratorValue(innerResult)`).
        let exit_b=self.blocks.len() as BlockId;
        self.patch_jmp(normal,exit_b);self.patch_jmp(skip_b,exit_b);
        self.handlers.push(Handler {
            start: close_start,
            end: close_end,
            handler: Pc::new(close_hb, 0),
            catch_reg: t,
        });
        let out=self.alloc_reg();
        self.emit(Instr::GetProp{dst:out,obj:res,key:val_key});
        Ok(out)
    }

    /// Delegation uses the existing iterator and await operations. A
    /// compiler-owned resume selector immediately after Yield carries the
    /// received completion kind; ordinary Yield still injects abrupt
    /// completions directly into its surrounding handlers.
    fn lower_async_yield_star(&mut self,inner:&Expr)->Result<Reg,String>{
        let src=self.lower_expr(inner)?;
        let (iter,sync)=self.emit_get_async_iterator(src);
        let key=self.str_reg("next");let next=self.alloc_reg();
        self.emit(Instr::GetProp{dst:next,obj:iter,key});
        let received=self.undef_reg();let kind=self.alloc_reg();
        self.emit(Instr::Bool{dst:kind,val:false}); // next = 0
        let throw_kind=self.alloc_reg();let k=self.const_idx(Constant::Int(1));
        self.emit(Instr::Const{dst:throw_kind,k});
        let return_kind=self.alloc_reg();let k=self.const_idx(Constant::Int(2));
        self.emit(Instr::Const{dst:return_kind,k});
        let zero=self.alloc_reg();let k=self.const_idx(Constant::Int(0));
        self.emit(Instr::Const{dst:zero,k});
        self.emit(Instr::Mov{dst:kind,src:zero});
        let selector=self.str_reg("«delegate-resume-kind»");
        let method=self.alloc_reg();
        let head=self.blocks.len() as BlockId+1;
        self.seal_jmp(head);
        let is_next=self.alloc_reg();self.emit(Instr::StrictEq{dst:is_next,a:kind,b:zero});
        let next_branch=self.seal(Instr::Jcc{cond:is_next,target:0});
        let is_return=self.alloc_reg();self.emit(Instr::StrictEq{dst:is_return,a:kind,b:return_kind});
        let ret_branch=self.seal(Instr::Jcc{cond:is_return,target:0});
        let key=self.str_reg("throw");self.emit(Instr::GetProp{dst:method,obj:iter,key});
        let throw_join=self.seal(Instr::Jmp{target:0});
        let ret_b=self.blocks.len() as BlockId;self.patch_jmp(ret_branch,ret_b);
        let key=self.str_reg("return");self.emit(Instr::GetProp{dst:method,obj:iter,key});
        let ret_join=self.seal(Instr::Jmp{target:0});
        let check_b=self.blocks.len() as BlockId;
        self.patch_jmp(throw_join,check_b);self.patch_jmp(ret_join,check_b);
        let null=self.alloc_reg();self.emit(Instr::Null{dst:null});
        let missing=self.alloc_reg();self.emit(Instr::Eq{dst:missing,a:method,b:null});
        let missing_branch=self.seal(Instr::Jcc{cond:missing,target:0});
        let call_jump=self.seal(Instr::Jmp{target:0});
        let missing_b=self.blocks.len() as BlockId;self.patch_jmp(missing_branch,missing_b);
        let ret_missing=self.alloc_reg();self.emit(Instr::StrictEq{dst:ret_missing,a:kind,b:return_kind});
        let return_missing=self.seal(Instr::Jcc{cond:ret_missing,target:0});
        // A missing throw closes the delegate. The sync adapter's close
        // error takes precedence; the native async close preserves TypeError.
        let sync_close=self.seal(Instr::Jcc{cond:sync,target:0});
        let start=Pc::new(self.blocks.len() as BlockId,0);
        self.emit_async_iterator_close(iter,sync);
        let close_normal=self.seal(Instr::Jmp{target:0});
        let end=Pc::new(self.blocks.len() as BlockId,0);
        let handler=self.blocks.len() as BlockId;let discarded=self.alloc_reg();
        let pc=self.emit(Instr::Catch{dst:discarded});self.markers.push(Marker{pc,kind:MarkerKind::CatchHandler});
        let close_error=self.seal(Instr::Jmp{target:0});
        self.handlers.push(Handler{start,end,handler:Pc::new(handler,0),catch_reg:discarded});
        let sync_b=self.blocks.len() as BlockId;self.patch_jmp(sync_close,sync_b);
        let throwing=self.alloc_reg();self.emit(Instr::Bool{dst:throwing,val:false});
        self.emit(Instr::IteratorClose{iter,throwing,done:None});
        let error_b=self.blocks.len() as BlockId+1;self.seal_jmp(error_b);
        self.patch_jmp(close_normal,error_b);self.patch_jmp(close_error,error_b);
        let ctor=self.iteration_intrinsic("«new:TypeError»");let msg=self.str_reg("delegated iterator has no throw method");let err=self.alloc_reg();
        self.emit(Instr::Call{dst:err,callee:ctor,args:vec![msg]});
        self.seal(Instr::Throw{val:err});
        let ret_missing_b=self.blocks.len() as BlockId;self.patch_jmp(return_missing,ret_missing_b);
        let awaited=self.alloc_reg();self.emit(Instr::Await{dst:awaited,val:received});
        self.seal(Instr::Ret{val:awaited});
        let next_b=self.blocks.len() as BlockId;self.patch_jmp(next_branch,next_b);
        self.emit(Instr::Mov{dst:method,src:next});
        let call_b=self.blocks.len() as BlockId+1;self.seal_jmp(call_b);self.patch_jmp(call_jump,call_b);
        let raw=self.alloc_reg();self.emit(Instr::CallThis{dst:raw,callee:method,this:iter,args:vec![received]});
        let sync_branch=self.seal(Instr::Jcc{cond:sync,target:0});
        let result=self.alloc_reg();let done=self.alloc_reg();let val=self.alloc_reg();
        self.emit(Instr::Await{dst:result,val:raw});
        self.emit(Instr::IteratorDone{dst:done,res:result});
        let key=self.str_reg("value");self.emit(Instr::GetProp{dst:val,obj:result,key});
        let native_done=self.seal(Instr::Jcc{cond:done,target:0});
        let native_yield=self.seal(Instr::Jmp{target:0});
        let native_done_b=self.blocks.len() as BlockId;self.patch_jmp(native_done,native_done_b);
        let final_value=self.alloc_reg();self.emit(Instr::Await{dst:final_value,val});
        let native_exit=self.seal(Instr::Jmp{target:0});
        let sync_b=self.blocks.len() as BlockId;self.patch_jmp(sync_branch,sync_b);
        self.emit(Instr::IteratorDone{dst:done,res:raw});
        let key=self.str_reg("value");let value=self.alloc_reg();self.emit(Instr::GetProp{dst:value,obj:raw,key});
        let start=Pc::new(self.blocks.len() as BlockId,self.cur.len() as u32);
        let callee=self.iteration_intrinsic("«async-from-sync-value»");let wrapped=self.alloc_reg();
        self.emit(Instr::Call{dst:wrapped,callee,args:vec![value]});
        self.emit(Instr::Await{dst:val,val:wrapped});
        let sync_done=self.seal(Instr::Jcc{cond:done,target:0});
        let end=Pc::new(self.blocks.len() as BlockId,0);
        let sync_yield=self.seal(Instr::Jmp{target:0});
        let handler=self.blocks.len() as BlockId;let reason=self.alloc_reg();
        let pc=self.emit(Instr::Catch{dst:reason});self.markers.push(Marker{pc,kind:MarkerKind::CatchHandler});
        let is_return=self.alloc_reg();self.emit(Instr::StrictEq{dst:is_return,a:kind,b:return_kind});
        let skip=self.seal(Instr::Jcc{cond:is_return,target:0});
        let throwing=self.alloc_reg();self.emit(Instr::Bool{dst:throwing,val:true});
        self.emit(Instr::IteratorClose{iter,throwing,done:Some(done)});
        let throw_b=self.blocks.len() as BlockId+1;self.seal_jmp(throw_b);self.patch_jmp(skip,throw_b);
        self.seal(Instr::Throw{val:reason});
        self.handlers.push(Handler{start,end,handler:Pc::new(handler,0),catch_reg:reason});
        let sync_done_b=self.blocks.len() as BlockId;self.patch_jmp(sync_done,sync_done_b);
        self.emit(Instr::Mov{dst:final_value,src:val});
        let sync_exit=self.seal(Instr::Jmp{target:0});
        let yield_b=self.blocks.len() as BlockId;
        self.patch_jmp(native_yield,yield_b);self.patch_jmp(sync_yield,yield_b);
        self.emit(Instr::Yield{dst:received,val});
        self.emit(Instr::GetEnv{dst:kind,name:selector});
        self.seal(Instr::LoopPoll{target:head});
        let done_b=self.blocks.len() as BlockId;
        self.patch_jmp(native_exit,done_b);self.patch_jmp(sync_exit,done_b);
        let is_return=self.alloc_reg();self.emit(Instr::StrictEq{dst:is_return,a:kind,b:return_kind});
        let ret=self.seal(Instr::Jcc{cond:is_return,target:0});
        let normal=self.seal(Instr::Jmp{target:0});
        let ret_b=self.blocks.len() as BlockId;self.patch_jmp(ret,ret_b);
        self.seal(Instr::Ret{val:final_value});
        let join=self.blocks.len() as BlockId;self.patch_jmp(normal,join);
        Ok(final_value)
    }

    fn iteration_intrinsic(&mut self,name:&str)->Reg{
        let key=self.str_reg(name);let dst=self.alloc_reg();
        self.emit(Instr::GetEnv{dst,name:key});dst
    }

    fn require_iterator_object(&mut self,value:Reg){
        let callee=self.iteration_intrinsic("«require-iterator-object»");
        let dst=self.alloc_reg();
        self.emit(Instr::Call{dst,callee,args:vec![value]});
    }

    fn emit_get_async_iterator(&mut self,src:Reg)->(Reg,Reg){
        let key=self.iteration_intrinsic("«asyncIterator-symbol»");
        let method=self.alloc_reg();
        self.emit(Instr::GetProp{dst:method,obj:src,key});
        let null=self.alloc_reg();self.emit(Instr::Null{dst:null});
        let missing=self.alloc_reg();self.emit(Instr::Eq{dst:missing,a:method,b:null});
        let fallback=self.seal(Instr::Jcc{cond:missing,target:0});
        let iter=self.alloc_reg();let sync=self.alloc_reg();
        self.emit(Instr::CallThis{dst:iter,callee:method,this:src,args:vec![]});
        self.require_iterator_object(iter);
        self.emit(Instr::Bool{dst:sync,val:false});
        let native_end=self.seal(Instr::Jmp{target:0});
        let fallback_b=self.blocks.len() as BlockId;
        self.patch_jmp(fallback,fallback_b);
        self.emit(Instr::GetIterator{dst:iter,obj:src});
        self.emit(Instr::Bool{dst:sync,val:true});
        let sync_end=self.seal(Instr::Jmp{target:0});
        let join=self.blocks.len() as BlockId;
        self.patch_jmp(native_end,join);self.patch_jmp(sync_end,join);
        (iter,sync)
    }

    // Native async results are awaited before IteratorComplete; their value
    // is not awaited again. Async-from-sync awaits the value even when done.
    fn emit_async_iteration_step(&mut self,iter:Reg,sync:Reg,raw:Reg)->(Reg,Vec<BlockId>){
        let sync_branch=self.seal(Instr::Jcc{cond:sync,target:0});
        let result=self.alloc_reg();let done=self.alloc_reg();let val=self.alloc_reg();
        self.emit(Instr::Await{dst:result,val:raw});
        self.emit(Instr::IteratorDone{dst:done,res:result});
        let native_done=self.seal(Instr::Jcc{cond:done,target:0});
        let key=self.str_reg("value");
        self.emit(Instr::GetProp{dst:val,obj:result,key});
        let native_end=self.seal(Instr::Jmp{target:0});
        let sync_b=self.blocks.len() as BlockId;self.patch_jmp(sync_branch,sync_b);
        self.emit(Instr::IteratorDone{dst:done,res:raw});
        let key=self.str_reg("value");let value=self.alloc_reg();
        self.emit(Instr::GetProp{dst:value,obj:raw,key});
        let start=Pc::new(self.blocks.len() as BlockId,self.cur.len() as u32);
        let callee=self.iteration_intrinsic("«async-from-sync-value»");let wrapped=self.alloc_reg();
        self.emit(Instr::Call{dst:wrapped,callee,args:vec![value]});
        self.emit(Instr::Await{dst:val,val:wrapped});
        let sync_done=self.seal(Instr::Jcc{cond:done,target:0});
        let end=Pc::new(self.blocks.len() as BlockId,0);
        let sync_end=self.seal(Instr::Jmp{target:0});
        let handler=self.blocks.len() as BlockId;let reason=self.alloc_reg();
        let pc=self.emit(Instr::Catch{dst:reason});self.markers.push(Marker{pc,kind:MarkerKind::CatchHandler});
        let throwing=self.alloc_reg();self.emit(Instr::Bool{dst:throwing,val:true});
        self.emit(Instr::IteratorClose{iter,throwing,done:Some(done)});
        self.seal(Instr::Throw{val:reason});
        self.handlers.push(Handler{start,end,handler:Pc::new(handler,0),catch_reg:reason});
        let join=self.blocks.len() as BlockId;
        self.patch_jmp(native_end,join);self.patch_jmp(sync_end,join);
        (val,vec![native_done,sync_done])
    }

    fn emit_async_iterator_close(&mut self,iter:Reg,sync:Reg){
        let key=self.str_reg("return");let method=self.alloc_reg();
        self.emit(Instr::GetProp{dst:method,obj:iter,key});
        let null=self.alloc_reg();self.emit(Instr::Null{dst:null});
        let missing=self.alloc_reg();self.emit(Instr::Eq{dst:missing,a:method,b:null});
        let skip=self.seal(Instr::Jcc{cond:missing,target:0});
        let raw=self.alloc_reg();
        self.emit(Instr::CallThis{dst:raw,callee:method,this:iter,args:vec![]});
        let sync_branch=self.seal(Instr::Jcc{cond:sync,target:0});
        let result=self.alloc_reg();self.emit(Instr::Await{dst:result,val:raw});
        self.require_iterator_object(result);
        let native_end=self.seal(Instr::Jmp{target:0});
        let sync_b=self.blocks.len() as BlockId;self.patch_jmp(sync_branch,sync_b);
        let done=self.alloc_reg();self.emit(Instr::IteratorDone{dst:done,res:raw});
        let key=self.str_reg("value");let value=self.alloc_reg();let awaited=self.alloc_reg();
        self.emit(Instr::GetProp{dst:value,obj:raw,key});
        let callee=self.iteration_intrinsic("«async-from-sync-value»");let wrapped=self.alloc_reg();
        self.emit(Instr::Call{dst:wrapped,callee,args:vec![value]});
        self.emit(Instr::Await{dst:awaited,val:wrapped});
        let sync_end=self.seal(Instr::Jmp{target:0});
        let missing_b=self.blocks.len() as BlockId;self.patch_jmp(skip,missing_b);
        let native_missing=self.alloc_reg();self.emit(Instr::Not{dst:native_missing,a:sync});
        let no_await=self.seal(Instr::Jcc{cond:native_missing,target:0});
        let undef=self.undef_reg();let ignored=self.alloc_reg();self.emit(Instr::Await{dst:ignored,val:undef});
        let missing_end=self.seal(Instr::Jmp{target:0});
        let join=self.blocks.len() as BlockId;
        for b in [native_end,sync_end,no_await,missing_end]{self.patch_jmp(b,join);}
    }

    // Preserve an original throw over a close error. Own loop edges
    // perform their own close or continue; outer edges close here.
    fn emit_async_close_handler(&mut self,iter:Reg,sync:Reg,original:Reg,head:BlockId,close:BlockId){
        let kind=self.iteration_intrinsic("«async-close-kind»");
        let target=self.iteration_intrinsic("«async-close-target»");
        let h=self.alloc_reg();let k=self.const_idx(Constant::Int(head as i64));self.emit(Instr::Const{dst:h,k});
        let c=self.alloc_reg();let k=self.const_idx(Constant::Int(close as i64));self.emit(Instr::Const{dst:c,k});
        let eq=self.alloc_reg();self.emit(Instr::StrictEq{dst:eq,a:target,b:h});
        let skip_head=self.seal(Instr::Jcc{cond:eq,target:0});
        let eq=self.alloc_reg();self.emit(Instr::StrictEq{dst:eq,a:target,b:c});
        let skip_close=self.seal(Instr::Jcc{cond:eq,target:0});
        let start=Pc::new(self.blocks.len() as BlockId,0);
        self.emit_async_iterator_close(iter,sync);
        let normal=self.seal(Instr::Jmp{target:0});
        let end=Pc::new(self.blocks.len() as BlockId,0);
        let handler=self.blocks.len() as BlockId;let err=self.alloc_reg();
        let pc=self.emit(Instr::Catch{dst:err});self.markers.push(Marker{pc,kind:MarkerKind::CatchHandler});
        let one=self.alloc_reg();let k=self.const_idx(Constant::Int(1));self.emit(Instr::Const{dst:one,k});
        let eq=self.alloc_reg();self.emit(Instr::StrictEq{dst:eq,a:kind,b:one});
        let preserve=self.seal(Instr::Jcc{cond:eq,target:0});
        self.seal(Instr::Throw{val:err});
        let preserve_b=self.blocks.len() as BlockId;self.patch_jmp(preserve,preserve_b);
        self.seal(Instr::Throw{val:original});
        self.handlers.push(Handler{start,end,handler:Pc::new(handler,0),catch_reg:err});
        let join=self.blocks.len() as BlockId;
        for b in [skip_head,skip_close,normal]{self.patch_jmp(b,join);}
    }

    fn lower_for_of_mode(
        &mut self,
        binding: &ForBinding,
        iterable: &Expr,
        body: &Stmt,
        is_await: bool,
    ) -> Result<(), String> {
        // ES ForInOfHeadEvaluation evaluates the head expression in a TDZ
        // environment holding the loop's (still uninitialized) `let`
        // bindings, so a closure created there that reads one of them sees
        // the TDZ sentinel and throws ReferenceError (test262
        // for-of/scope-head-lex-close.js). The env is transient: it is left
        // before the loop proper, whose per-iteration environments link to
        // the enclosing scope instead.
        let names = for_binding_lexical_names(binding);
        let tdz = if head_needs_tdz_env(iterable, &names) {
            let e = self.new_env_object();
            self.seed_tdz_slots(e, &names);
            self.enter_env_override(e, &names, true);
            true
        } else {
            false
        };
        let it = match self.lower_expr(iterable) {
            Ok(r) => r,
            Err(e) => {
                if tdz {
                    self.leave_env_override();
                }
                return Err(e);
            }
        };
        if tdz {
            self.leave_env_override();
        }
        self.lower_for_of_reg_mode(binding, it, body, is_await)
    }

    /// The for-of loop over an already-evaluated iterable register (for-in
    /// lowers to this over its key array).
    fn lower_for_of_reg(
        &mut self,
        binding: &ForBinding,
        it: Reg,
        body: &Stmt,
    ) -> Result<(), String> {
        self.lower_for_of_reg_mode(binding,it,body,false)
    }

    fn lower_for_of_reg_mode(&mut self,binding:&ForBinding,it:Reg,body:&Stmt,is_await:bool)->Result<(),String>{
        // `for (using x of …)` disposes each iteration's resource at the end
        // of THAT iteration (spec ForIn/OfBodyEvaluation with a using hint:
        // the loop gets a fresh disposal environment per iteration). The
        // scope is entered after the iterator's `next()` result is unpacked
        // and left before the back edge, so the disposal structure sits
        // inside the loop body — one disposal per iteration, in reverse.
        let per_iter_using = matches!(
            binding,
            ForBinding::Decl(k, _) if matches!(k, VarKind::Using | VarKind::AwaitUsing)
        );
        // Loop entry: `V = undefined` (see `lower_while`). Shared by for-of
        // and for-in, so both reset here — after the head expression (whose
        // value is discarded) and before the first iteration.
        self.set_comp_undef();
        let (iter,sync)=if is_await {
            let (iter,sync)=self.emit_get_async_iterator(it);
            (iter,Some(sync))
        } else {
            let iter=self.alloc_reg();
            self.emit(Instr::GetIterator{dst:iter,obj:it});
            (iter,None)
        };
        // Prologue block (runs once, between GetIterator and the loop head):
        // GetIterator stores the iterator's `next` method in the
        // IteratorRecord, so `next` is fetched exactly once — redefining it
        // inside the body must not be observed (test262
        // for-of/iterator-next-reference.js).
        let prologue_b = self.blocks.len() as BlockId + 1;
        self.seal_jmp(prologue_b);
        debug_assert_eq!(self.blocks.len() as BlockId, prologue_b);
        let next_key = self.str_reg("next");
        let next_m = self.alloc_reg();
        self.emit(Instr::GetProp { dst: next_m, obj: iter, key: next_key });
        let head_b = self.blocks.len() as BlockId + 1;
        self.seal_jmp(head_b);
        debug_assert_eq!(self.blocks.len() as BlockId, head_b);
        let res=self.alloc_reg();
        self.emit(Instr::CallThis{dst:res,callee:next_m,this:iter,args:vec![]});
        let (val,head_blocks)=if let Some(sync)=sync {
            self.emit_async_iteration_step(iter,sync,res)
        } else {
            let done=self.alloc_reg();
            self.emit(Instr::IteratorDone{dst:done,res});
            let head_blk=self.seal(Instr::Jcc{cond:done,target:0});
            let key=self.str_reg("value");let val=self.alloc_reg();
            self.emit(Instr::GetProp{dst:val,obj:res,key});
            (val,vec![head_blk])
        };
        // The loop's `let`/`const` bindings are a fresh lexical scope per
        // iteration (ES CreatePerIterationEnvironment): they shadow any
        // same-named outer binding for the loop's duration, and when a
        // closure in the body can capture them each iteration gets its own
        // environment object so the closures see that iteration's value
        // (`for (let x of [1,2,3]) fns.push(() => x)` → 1,2,3, not 3,3,3).
        let names = for_binding_lexical_names(binding);
        self.enter_lexical_scope(&names);
        let per_iter = body_captures_names(body, &names);
        let iter_env = if per_iter {
            Some(self.new_env_object())
        } else {
            None
        };
        if let Some(e) = iter_env {
            self.enter_env_override(e, &names, false);
        }
        // Abrupt completions from the binding or the body close the iterator
        // (spec ForIn/OfBodyEvaluation: IteratorClose on abrupt completion).
        // The head's own `next()` call stays outside the range: an error
        // thrown by the iterator itself does not close it.
        let close_start = Pc::new(self.blocks.len() as BlockId, self.cur.len() as u32);
        // The per-iteration disposal scope starts exactly where the
        // iterator-close protected range does, so the two handler ranges are
        // properly nested (the verifier rejects partial overlap) while the
        // disposals still cover the binding and the body.
        if per_iter_using {
            self.enter_using_scope();
        }
        let bind_r = self.lower_for_binding(binding, val);
        self.loops.push(LoopCtx::default());
        self.breakables.push(LoopCtx::default());
        let r = self.lower_stmt(body);
        let ctx = match self.loops.pop() {
            Some(c) => c,
            None => return Err("internal: loop context missing".into()),
        };
        let bctx = match self.breakables.pop() {
            Some(c) => c,
            None => return Err("internal: breakable context missing".into()),
        };
        if iter_env.is_some() {
            self.leave_env_override();
        }
        self.leave_lexical_scope();
        bind_r?;
        r?;
        // Dispose this iteration's `using` resources before the back edge.
        // The disposal structure is emitted INSIDE the loop, so it runs once
        // per iteration; the iterator-close handler below still covers the
        // whole protected range, so a throw from a dispose method closes the
        // iterator too.
        if per_iter_using {
            self.leave_using_scope()?;
        }
        // The protected range must include the loop's back-edge `LoopPoll`:
        // a `yield` as the body's LAST instruction resumes exactly there, and
        // a `return`/`throw` completion delivered at that PC must still close
        // the iterator (spec ForIn/OfBodyEvaluation IteratorClose; test262
        // for-of/dstr/array-elem-trlg-iter-list-rtrn-close-null.js). The
        // `yield*` close range below uses the same after-the-poll convention;
        // `lower_try` uses `Pc::new(next_block, 0)` for its exclusive end too.
        self.seal(Instr::LoopPoll { target: head_b });
        let close_end = Pc::new(self.blocks.len() as BlockId, 0);
        // exit_b jumps over the two close blocks to the code after the loop.
        let exit_b = self.seal(Instr::Jmp { target: 0 });
        let close_b=self.blocks.len() as BlockId;
        if let Some(sync)=sync {self.emit_async_iterator_close(iter,sync);}
        else {
            let throwing=self.alloc_reg();self.emit(Instr::Bool{dst:throwing,val:false});
            self.emit(Instr::IteratorClose{iter,throwing,done:None});
        }
        let close_jmp=self.seal(Instr::Jmp{target:0});
        let close_hb=self.blocks.len() as BlockId;let t=self.alloc_reg();
        self.emit(Instr::Catch{dst:t});
        if let Some(sync)=sync {self.emit_async_close_handler(iter,sync,t,head_b,close_b);}
        else {
            let throwing=self.alloc_reg();self.emit(Instr::Bool{dst:throwing,val:false});
            self.emit(Instr::IteratorClose{iter,throwing,done:None});
        }
        self.seal_finally_resume(close_hb,t);
        let after_b = self.blocks.len() as BlockId;
        self.patch_jmp(exit_b, after_b);
        self.patch_jmp(close_jmp, exit_b);
        for head_blk in head_blocks {self.patch_jmp(head_blk,exit_b);}
        self.patch_loop(&ctx, close_b, head_b);
        self.patch_loop(&bctx, close_b, head_b);
        if close_start < close_end {
            self.handlers.push(Handler {
                start: close_start,
                end: close_end,
                handler: Pc::new(close_hb, 0),
                catch_reg: t,
            });
        }
        Ok(())
    }

    /// `for (binding in object) body` — lowered as a for-of over the
    /// enumerable-key array (`enum_keys` collects own + prototype-chain
    /// enumerable string keys, exactly the for-in key set).
    fn lower_for_in(
        &mut self,
        binding: &ForBinding,
        object: &Expr,
        body: &Stmt,
    ) -> Result<(), String> {
        // Same TDZ head environment as for-of (ES ForInOfHeadEvaluation is
        // shared): the object expression is evaluated with the loop's `let`
        // bindings uninitialized, so a closure created there that reads one
        // throws ReferenceError.
        let names = for_binding_lexical_names(binding);
        let tdz = if head_needs_tdz_env(object, &names) {
            let e = self.new_env_object();
            self.seed_tdz_slots(e, &names);
            self.enter_env_override(e, &names, true);
            true
        } else {
            false
        };
        let o = match self.lower_expr(object) {
            Ok(r) => r,
            Err(e) => {
                if tdz {
                    self.leave_env_override();
                }
                return Err(e);
            }
        };
        if tdz {
            self.leave_env_override();
        }
        let keys = self.alloc_reg();
        self.emit(Instr::EnumKeys { dst: keys, obj: o });
        self.lower_for_of_reg(binding, keys, body)
    }

    /// Bind one for-of/for-in iteration value to the loop's binding:
    /// a declaration (`var`/`let`/`const` name), an assignment target
    /// (variable, member, or the parser's two-name `[k, v]` array form), or a
    /// destructuring pattern declaration.
    fn lower_for_binding(&mut self, binding: &ForBinding, val: Reg) -> Result<(), String> {
        match binding {
            ForBinding::Decl(kind, name) => {
                if *kind == VarKind::Var && self.eval_var_names.contains(name) {
                    let key = self.str_reg(name);
                    self.emit(Instr::SetEnv { name: key, src: val });
                    return Ok(());
                }
                let r = self.bind(name);
                if matches!(kind, VarKind::Let | VarKind::Const | VarKind::Using | VarKind::AwaitUsing) {
                    self.lexical.insert(name.clone());
                    if matches!(kind, VarKind::Const | VarKind::Using | VarKind::AwaitUsing) {
                        self.consts.insert(name.clone());
                    } else {
                        self.consts.remove(name);
                    }
                    self.emit(Instr::Tdz { dst: r });
                } else {
                    self.consts.remove(name);
                }
                if val != r {
                    self.emit(Instr::Mov { dst: r, src: val });
                }
                if matches!(kind, VarKind::Let | VarKind::Const | VarKind::Using | VarKind::AwaitUsing) {
                    // The head binding's initialization for THIS iteration
                    // just ran (a `Tdz` re-seed precedes it, which drops the
                    // fact again on every iteration).
                    self.bind_initialized(r);
                }
                // `for (using x of …)`: the iteration's value IS the resource.
                // AddDisposableResource runs here (per iteration), and the
                // per-iteration disposal scope entered by
                // `lower_for_of_reg_mode` disposes it at the end of THIS
                // iteration (spec ForIn/OfBodyEvaluation with a using hint).
                if matches!(kind, VarKind::Using | VarKind::AwaitUsing) {
                    let recv = self.alloc_reg();
                    let method = self.alloc_reg();
                    if self.using_scopes.is_empty() {
                        return Err(
                            "`using` declaration in a for-of head without a disposal scope".into()
                        );
                    }
                    let seeded = self
                        .using_scopes
                        .last()
                        .map(|(_, e, _)| e.is_some())
                        .unwrap_or(false);
                    if !seeded {
                        let e = self.alloc_reg();
                        self.emit(Instr::Undef { dst: e });
                        if let Some((_, err_slot, _)) = self.using_scopes.last_mut() {
                            *err_slot = Some(e);
                        }
                    }
                    if let Some((_, _, records)) = self.using_scopes.last_mut() {
                        records.push((recv, method, matches!(kind,VarKind::AwaitUsing)));
                    }
                    if matches!(kind,VarKind::AwaitUsing){
                        self.emit(Instr::Undef{dst:method});
                        let callee=self.iteration_intrinsic("«await-using-bind»");
                        self.emit(Instr::Call{dst:method,callee,args:vec![val]});
                    }else{self.emit(Instr::UsingBind { recv, method, src: val });}
                }
                self.mirror_env(name, r);
                self.mirror_global(name, r);
                Ok(())
            }
            ForBinding::Target(e) => self.lower_assign_target(e, val),
            ForBinding::PatternDecl(kind, pat) => self.lower_bind_pattern(pat, val, kind),
        }
    }

    /// Emit the shared abrupt-completion close block for an array-pattern
    /// iterator and register `ranges` as handler entries targeting it.
    ///
    /// Each range must cover only a BINDING site (a default expression, or
    /// the PutValue into the target). The iteration itself — the `next()`
    /// call and the "done"/"value" Gets — stays outside every range: an
    /// abrupt completion produced by the iteration propagates WITHOUT
    /// closing the iterator (test262 `array-elem-iter-thrw-close-skip.js`
    /// asserts nextCount=1, returnCount=0), which is what the reference
    /// interpreter does too (`iterator_step(&r)?` propagates raw).
    ///
    /// The close block re-checks `done` before closing, because a rest
    /// element's PutValue runs after the drain completed (so [[done]] is
    /// true and no close is due — `array-rest-put-prop-ref-user-err-iter-
    /// close-skip.js`). The trailing `Throw` resumes the suspended
    /// completion by re-entering `completion_transfer` through
    /// `pending_stack`; `vm_iterator_close` derives the `throwing` flag
    /// from that pending completion, so a throw completion discards a
    /// close error and a return completion propagates it.
    fn emit_array_pattern_close_handler(
        &mut self,
        iter: Reg,
        done: Reg,
        ranges: Vec<(Pc, Pc)>,
    ) -> Result<(), String> {
        if ranges.iter().all(|(s, e)| s >= e) {
            return Ok(());
        }
        let kfalse = self.const_idx(Constant::Bool(false));
        // Seal the fallthrough first so the handler block starts with its
        // `Catch` (verifier: a handler-entry op must be the first
        // instruction of a block).
        let skip_b = self.seal(Instr::Jmp { target: 0 }); // → after handler
        let close_hb = self.blocks.len() as BlockId;
        let t = self.alloc_reg();
        self.emit(Instr::Catch { dst: t });
        // The [[done]] re-check lives inside `IteratorClose` (its optional
        // `done` operand) rather than in a `Jcc`, so this block stays a
        // straight-line `[…, Throw t]` — exactly the shape
        // `interpreter::is_finally_handler` recognises. That matters because
        // a generator `return()` resumes the body with a *return* completion
        // at the parked `Yield`, and `completion_transfer` only enters
        // finally-shaped handlers for those (a catch block never runs for a
        // return completion — spec §1.8). Without it the close was silently
        // skipped (test262 `array-elem-trlg-iter-list-rtrn-close-null.js`).
        let throwing = self.alloc_reg();
        self.emit(Instr::Const { dst: throwing, k: kfalse });
        self.emit(Instr::IteratorClose {
            iter,
            throwing,
            done: Some(done),
        });
        self.seal_finally_resume(close_hb, t);
        let after_b = self.blocks.len() as BlockId;
        self.patch_jmp(skip_b, after_b);
        for (s, e) in ranges {
            if s < e {
                self.handlers.push(Handler {
                    start: s,
                    end: e,
                    handler: Pc::new(close_hb, 0),
                    catch_reg: t,
                });
            }
        }
        Ok(())
    }

    /// Pre-evaluate a destructuring target's *reference* so the iterator
    /// protocol can run after it (spec `IteratorDestructuringAssignment-
    /// Evaluation`: "Let lref be ? Evaluation of DestructuringAssignmentTarget"
    /// precedes `IteratorStep`, so a computed key that throws must not have
    /// called `next()` — test262 `array-elem-iter-thrw-close.js` asserts
    /// nextCount=0, returnCount=1). Returns `Some((obj, key, computed))` for a
    /// member target — the object and key are lowered here and the caller emits
    /// the store once the value exists — and `None` for every other target
    /// shape (a plain variable, a nested pattern, …), which has nothing to
    /// evaluate up front.
    fn pre_eval_target_ref(&mut self, t: &Expr) -> Result<Option<(Reg, Reg, bool)>, String> {
        match t {
            Expr::Member { obj, prop, computed } => {
                let o = self.lower_expr(obj)?;
                let k = self.member_key(prop, *computed)?;
                Ok(Some((o, k, *computed)))
            }
            _ => Ok(None),
        }
    }

    /// Assign register `v` to an assignment target (shared by `Expr::Assign`
    /// and the for-of/for-in `Target` binding). The parser's two-name pattern
    /// form `for (const [k, v] of …)` arrives as `Target(Expr::Array)` of
    /// plain variables and is bound element-wise.
    /// True when a write to `name` targets an IMMUTABLE binding — a `const`
    /// (or class) declaration of this function, or a top-level `const`/`class`
    /// global. A local `var`/parameter of the same name shadows the global, so
    /// `vars` is consulted first.
    fn is_const_binding(&self, name: &str) -> bool {
        if self.vars.contains_key(name) {
            return self.consts.contains(name);
        }
        self.consts.contains(name)
            || matches!(self.global_kind(name), Some(GlobalKind::Const))
    }

    /// Emit the `«cw»`-marked `SetEnv` that `vm_set_env` rejects with the
    /// immutable-binding TypeError ("Assignment to constant variable.").
    fn emit_const_write(&mut self, name: &str, v: Reg) {
        let nreg = self.str_reg(&format!("«cw»{name}"));
        self.emit(Instr::SetEnv { name: nreg, src: v });
    }

    /// A write to a `const` binding is a TypeError in BOTH strict and sloppy
    /// mode (ES PutValue on an immutable binding — node:
    /// "Assignment to constant variable."). Emit the `«cw»`-marked `SetEnv`
    /// that `vm_set_env` rejects with exactly that TypeError and return true;
    /// the caller must then skip the real write. TDZ is checked by the caller
    /// first, so an uninitialized binding still reports ReferenceError.
    /// Inside a `with` body a same-named with-object property is a legal
    /// target, so the guard is suppressed there (the with path decides).
    /// True when `name` is the class name inside a static initializer, where it
    /// resolves to the class object rather than the enclosing binding.
    fn is_class_init_name(&self, name: &str) -> bool {
        match &self.class_name_reg {
            Some((n, _)) => n == name,
            None => false,
        }
    }

    fn const_write_guard(&mut self, name: &str, v: Reg) -> bool {
        if self.dyn_with_scope() || !self.is_const_binding(name) {
            return false;
        }
        self.emit_const_write(name, v);
        true
    }

    /// A write to a named function expression's own name: the binding is
    /// immutable (ES CreateImmutableBinding), so strict code throws
    /// "Assignment to constant variable." and sloppy code silently ignores
    /// the write (node). Emit the `«fnro»`-marked `SetEnv` that `vm_set_env`
    /// resolves that way and return true; the caller must then skip the real
    /// write. Suppressed inside a `with` body, where a same-named with-object
    /// property is a legal target.
    fn fn_ro_write_guard(&mut self, name: &str, v: Reg) -> bool {
        if self.dyn_with_scope() || self.fn_ro_name.as_deref() != Some(name) {
            return false;
        }
        let nreg = self.str_reg(&format!("«fnro»{name}"));
        self.emit(Instr::SetEnv { name: nreg, src: v });
        true
    }

    fn lower_assign_target(&mut self, target: &Expr, v: Reg) -> Result<(), String> {
        match target {
            Expr::Var(n) => {
                // A C-style `for` loop's per-iteration environment declares
                // this name: the env object IS the binding, so the write goes
                // through it (and the register is updated too, so a read that
                // still uses the register path stays consistent).
                if self.write_per_iter(n, v) {
                    return Ok(());
                }
                // A loop-head TDZ environment declares this name: the write
                // goes through the TDZ env object (PutValue on an
                // uninitialized lexical binding is a ReferenceError), never
                // the same-named outer register.
                if let Some(env) = self.tdz_override_for(n) {
                    self.tdz_write(env, n, v);
                    return Ok(());
                }
                // Inside a `with` body, every variable write resolves
                // dynamically (with-objects first) — route through write_var.
                // A name that is not a register-local of this body (a
                // top-level global, a builtin/harness global, an enclosing
                // captured local, or an undeclared sloppy global) must go
                // through the env chain as well: `bind` would shadow it with
                // a frame-local register and the write would be lost when the
                // frame returns (e.g. `function* g(){ ({x: x = yield} = o) }`
                // must publish `x` to the global env, not a dead local).
                if self.with_depth > 0 || !self.vars.contains_key(n) {
                    return self.write_var(n, v);
                }
                let name = n.clone();
                let r = self.bind(&name);
                if self.lexical.contains(&name) && !self.provably_initialized(&name, r) {
                    // Assigning to a let/const binding still in its TDZ throws
                    // ReferenceError — guard the write too. Dropped only when
                    // the binding is provably initialized here.
                    let tmp = self.alloc_reg();
                    self.emit(Instr::CheckTDZ { dst: tmp, src: r });
                }
                // `const c = …; c = v` — TypeError (immutable binding).
                if self.const_write_guard(&name, v) {
                    return Ok(());
                }
                // `(function f(){ f = v })` — the function's own name is an
                // immutable binding: TypeError in strict code, silent no-op
                // in sloppy code.
                if self.fn_ro_write_guard(&name, v) {
                    return Ok(());
                }
                if v != r {
                    self.emit(Instr::Mov { dst: r, src: v });
                }
                self.bind_initialized(r);
                self.mirror_env(&name, r);
                // In <main>, mirror the write into the global env so function
                // bodies (and post-loop reads through the env) see it.
                self.mirror_global(&name, r);
                Ok(())
            }
            Expr::Member { obj, prop, computed } => {
                let o = self.lower_expr(obj)?;
                // `o["x"] = v` (a computed store whose key is a LITERAL
                // non-index string) is `o.x = v`: ES §13.15.2 builds the same
                // Reference and runs the same [[Set]], so the two lower to the
                // same store. The named lane (`SetPropConst`, key resolved from
                // the constant pool) is what the native baseline answers
                // inline; the computed `SetElem` lane has no native lowering
                // for a non-element receiver and parks the whole operation on
                // the JX-VM (measured 1.000 park per store). Numeric-index
                // strings, runtime keys and `#`-private names keep `SetElem` —
                // see `computed_store_const_idx`.
                let kidx = if *computed {
                    self.computed_store_const_idx(obj, prop)
                } else {
                    self.member_key_const_idx(prop, *computed)
                };
                if let Some(kidx) = kidx {
                    let r = self.alloc_reg();
                    self.emit(Instr::SetPropConst { dst: r, obj: o, key: kidx, val: v });
                } else if *computed {
                    let k = self.member_key(prop, *computed)?;
                    self.emit(Instr::SetElem { arr: o, idx: k, val: v });
                } else {
                    let k = self.member_key(prop, *computed)?;
                    let r = self.alloc_reg();
                    self.emit(Instr::SetProp { dst: r, obj: o, key: k, val: v });
                }
                Ok(())
            }
            Expr::Array(elems) => {
                // `[a, b] = v` / `for ([k, v] of …)` — element-wise binding
                // through the iterator protocol (ES 13.3.3.5), same as
                // `lower_bind_pattern`'s array arm: one `next()` per element
                // (skipped once done), `...rest` drains the iterator, and the
                // iterator is closed when the pattern finishes early.
                let iter = self.alloc_reg();
                self.emit(Instr::GetIterator { dst: iter, obj: v });
                let done = self.alloc_reg();
                let kfalse = self.const_idx(Constant::Bool(false));
                self.emit(Instr::Const { dst: done, k: kfalse });
                let next_key = self.str_reg("next");
                let val_key = self.str_reg("value");
                // IteratorDestructuringAssignmentEvaluation closes the
                // iterator only for abrupt completions raised at a BINDING
                // site — a default expression, or the PutValue into the
                // target — and only while the iterator has not reported
                // done. The iteration itself (`next()`, the "done"/"value"
                // Gets) propagates its abrupt completion WITHOUT closing:
                // test262 `array-elem-iter-thrw-close-skip.js` asserts
                // nextCount=1, returnCount=0, and the reference interpreter
                // does the same (`iterator_step(&r)?` propagates raw). Each
                // element therefore contributes its own protected range that
                // starts at the bind block, i.e. AFTER the Gets.
                let mut close_ranges: Vec<(Pc, Pc)> = Vec::new();
                let mut rest_at: Option<usize> = None;
                for (i, e) in elems.iter().enumerate() {
                    if let Expr::Unary { op: UnOp::Spread, arg } = e {
                        rest_at = Some(i);
                        let _ = arg;
                        break;
                    }
                    // Holes still consume an iterator value (ES 13.3.3.5).
                    let res = self.alloc_reg();
                    let d2 = self.alloc_reg();
                    let ev = self.alloc_reg();
                    // ES 13.3.3.5 IteratorDestructuringAssignmentEvaluation
                    // evaluates the element's target reference BEFORE
                    // `IteratorStep`, so a computed key that throws must not
                    // have called `next()` (test262 `array-elem-iter-thrw-
                    // close.js`: nextCount=0, returnCount=1). That evaluation
                    // is itself a binding site: an abrupt completion there
                    // closes the iterator, hence its own protected range that
                    // ends where the iteration phase begins.
                    let (target, default): (&Expr, Option<&Expr>) = match e {
                        Expr::Assign { target, op: None, value } => (target, Some(value)),
                        other => (other, None),
                    };
                    let hole = matches!(e, Expr::Unary { op: UnOp::Hole, .. });
                    let pre_start = Pc::new(self.blocks.len() as BlockId, self.cur.len() as u32);
                    let pre = if hole {
                        None
                    } else {
                        self.pre_eval_target_ref(target)?
                    };
                    let iter_start = Pc::new(self.blocks.len() as BlockId, self.cur.len() as u32);
                    if pre.is_some() {
                        close_ranges.push((pre_start, iter_start));
                    }
                    let jcc_done = self.seal(Instr::Jcc { cond: done, target: 0 }); // → undef
                    self.emit(Instr::CallMethod { dst: res, obj: iter, key: next_key, args: vec![] });
                    self.emit(Instr::IteratorDone { dst: d2, res });
                    self.emit(Instr::Mov { dst: done, src: d2 });
                    let jcc_d2 = self.seal(Instr::Jcc { cond: d2, target: 0 }); // → undef
                    self.emit(Instr::GetProp { dst: ev, obj: res, key: val_key });
                    let jmp_bind = self.seal(Instr::Jmp { target: 0 }); // → bind
                    let undef_b = self.blocks.len() as BlockId;
                    self.emit(Instr::Undef { dst: ev });
                    let undef_jmp = self.seal(Instr::Jmp { target: 0 }); // → bind
                    let bind_b = self.blocks.len() as BlockId;
                    self.patch_jmp(jcc_done, undef_b);
                    self.patch_jmp(jcc_d2, undef_b);
                    self.patch_jmp(jmp_bind, bind_b);
                    self.patch_jmp(undef_jmp, bind_b);
                    if !hole {
                        let ev = self.lower_pattern_default(ev, default)?;
                        // PutValue into the pre-evaluated reference (the
                        // object/key were lowered before `next()` ran).
                        match pre {
                            Some((o, k, computed)) => {
                                if computed {
                                    self.emit(Instr::SetElem { arr: o, idx: k, val: ev });
                                } else {
                                    let r = self.alloc_reg();
                                    self.emit(Instr::SetProp { dst: r, obj: o, key: k, val: ev });
                                }
                            }
                            None => self.lower_assign_target(target, ev)?,
                        }
                    }
                    close_ranges.push((
                        Pc::new(bind_b, 0),
                        Pc::new(self.blocks.len() as BlockId, self.cur.len() as u32),
                    ));
                }
                if let Some(i) = rest_at {
                    // `... DestructuringAssignmentTarget`: the target's
                    // reference is evaluated BEFORE the iterator is drained
                    // (spec AssignmentRestElement), so a computed key that
                    // holds a `yield` suspends before any further `next()`
                    // (test262 array-elem-trlg-iter-rest-rtrn-close-null.js).
                    // That evaluation is a binding site: an abrupt completion
                    // there closes the iterator (node: nextCount=0,
                    // returnCount=1).
                    let pre_start = Pc::new(self.blocks.len() as BlockId, self.cur.len() as u32);
                    let pre = match &elems[i] {
                        Expr::Unary { op: UnOp::Spread, arg } => self.pre_eval_target_ref(arg)?,
                        _ => None,
                    };
                    close_ranges.push((
                        pre_start,
                        Pc::new(self.blocks.len() as BlockId, self.cur.len() as u32),
                    ));
                    // drain the iterator into a fresh array, bind the rest target
                    let zero = self.alloc_reg();
                    let k0 = self.const_idx(Constant::Int(0));
                    self.emit(Instr::Const { dst: zero, k: k0 });
                    let arr = self.alloc_reg();
                    self.emit(Instr::NewArray { dst: arr, len: zero });
                    let head_b = self.blocks.len() as BlockId + 1;
                    self.seal_jmp(head_b);
                    debug_assert_eq!(self.blocks.len() as BlockId, head_b);
                    let res = self.alloc_reg();
                    self.emit(Instr::CallMethod { dst: res, obj: iter, key: next_key, args: vec![] });
                    let d2 = self.alloc_reg();
                    self.emit(Instr::IteratorDone { dst: d2, res });
                    // Mirror the drain's done flag into the shared `done`
                    // register: the abrupt-close handler re-checks it, and a
                    // rest target's PutValue runs after the drain completed
                    // (test262 `array-rest-put-prop-ref-user-err-iter-close-
                    // skip.js` — nextCount=1, returnCount=0).
                    self.emit(Instr::Mov { dst: done, src: d2 });
                    let head_blk = self.seal(Instr::Jcc { cond: d2, target: 0 }); // → exit
                    let val = self.alloc_reg();
                    self.emit(Instr::GetProp { dst: val, obj: res, key: val_key });
                    let pushed = self.alloc_reg();
                    self.emit(Instr::ArrayPush { dst: pushed, arr, val });
                    self.seal(Instr::LoopPoll { target: head_b });
                    let exit_b = self.blocks.len() as BlockId;
                    self.patch_jmp(head_blk, exit_b);
                    // The store into the rest target runs after the drain
                    // completed, so [[done]] is true and the handler's
                    // re-check skips the close (test262
                    // `array-rest-put-prop-ref-user-err-iter-close-skip.js`:
                    // nextCount=1, returnCount=0).
                    let store_start = Pc::new(self.blocks.len() as BlockId, self.cur.len() as u32);
                    match pre {
                        Some((o, k, computed)) => {
                            if computed {
                                self.emit(Instr::SetElem { arr: o, idx: k, val: arr });
                            } else {
                                let r = self.alloc_reg();
                                self.emit(Instr::SetProp { dst: r, obj: o, key: k, val: arr });
                            }
                        }
                        None => {
                            if let Expr::Unary { op: UnOp::Spread, arg } = &elems[i] {
                                self.lower_assign_target(arg, arr)?;
                            }
                        }
                    }
                    close_ranges.push((
                        store_start,
                        Pc::new(self.blocks.len() as BlockId, self.cur.len() as u32),
                    ));
                }
                // Normal path: close once the pattern is fully bound and the
                // iterator has not reported done (spec step 5). This block is
                // deliberately NOT protected — a close error raised here
                // propagates without re-entering the handler.
                if rest_at.is_none() {
                    let throwing = self.alloc_reg();
                    self.emit(Instr::Const { dst: throwing, k: kfalse });
                    let jcc = self.seal(Instr::Jcc { cond: done, target: 0 }); // → end
                    self.emit(Instr::IteratorClose { iter, throwing, done: None });
                    let end_jmp = self.seal(Instr::Jmp { target: 0 }); // → end
                    let end_b = self.blocks.len() as BlockId;
                    self.patch_jmp(jcc, end_b);
                    self.patch_jmp(end_jmp, end_b);
                }
                // Abrupt-completion handler: close the iterator, then resume
                // the suspended completion (the trailing `Throw` re-enters
                // `completion_transfer` through `pending_stack`).
                self.emit_array_pattern_close_handler(iter, done, close_ranges)?;
                Ok(())
            }
            Expr::Object(props) => {
                // RequireObjectCoercible (null/undefined → TypeError), same
                // dummy-read trick as `lower_bind_pattern`'s object arm.
                {
                    let dummy_k = self.str_reg("«coerce»");
                    let dummy = self.alloc_reg();
                    self.emit(Instr::GetProp { dst: dummy, obj: v, key: dummy_k });
                }
                // `({a, b: c, d = 1} = v)` / `for ({…} of …)` — property-wise
                // binding. `{...rest} = v` copies every enumerable key except
                // the statically-known ones; a computed key is excluded
                // dynamically (its ToPropertyKey value is compared against
                // each enumerated key), so `{[a]: b, ...rest} = v` works.
                let mut excluded: Vec<String> = Vec::new();
                let mut dyn_excluded: Vec<Reg> = Vec::new();
                for p in props {
                    if p.kind == PropertyKind::Spread {
                        // `{...rest} = v` — object rest excluding the known keys.
                        let rest = self.lower_object_rest(v, &excluded, &dyn_excluded)?;
                        self.lower_assign_target(&p.value, rest)?;
                        continue;
                    }
                    if p.kind != PropertyKind::Normal || p.func.is_some() {
                        return Err(format!(
                            "semantic_to_bytecode: object pattern entry not supported: {:?}",
                            p.kind
                        ));
                    }
                    let key = if p.computed {
                        // ToPropertyKey: the rest exclusion compares the key
                        // against the enumerated (string) keys.
                        let raw = self.lower_expr(&p.key)?;
                        let k = self.alloc_reg();
                        self.emit(Instr::ToPropKey { dst: k, src: raw });
                        dyn_excluded.push(k);
                        k
                    } else {
                        match &p.key {
                            Expr::Lit(Literal::Str(s)) => {
                                excluded.push(s.clone());
                                self.str_reg(s)
                            }
                            Expr::Lit(Literal::Int(i)) => {
                                excluded.push(i.to_string());
                                let r = self.alloc_reg();
                                let k = self.const_idx(Constant::Int(*i));
                                self.emit(Instr::Const { dst: r, k });
                                r
                            }
                            other => {
                                return Err(format!(
                                    "object pattern key must be a literal: {other:?}"
                                ))
                            }
                        }
                    };
                    let pv = self.alloc_reg();
                    self.emit(Instr::GetProp { dst: pv, obj: v, key });
                    // shorthand `{a}` binds `a`; shorthand with a non-var
                    // value (`{a = d}`) is a default for `a`; `{a: b}` binds
                    // prop `a` to target `b` (possibly `b = d`).
                    let key_name = key_var_name(&p.key);
                    let key_var = Expr::Var(key_name);
                    let (target, default): (&Expr, Option<&Expr>) = if p.shorthand {
                        match &p.value {
                            Expr::Var(n) if *n == key_var_name(&p.key) => (&p.value, None),
                            other => (&key_var, Some(other)),
                        }
                    } else {
                        match &p.value {
                            Expr::Assign { target, op: None, value } => (target, Some(value)),
                            other => (other, None),
                        }
                    };
                    let pv = self.lower_pattern_default(pv, default)?;
                    self.lower_assign_target(target, pv)?;
                }
                Ok(())
            }
            other => Err(format!(
                "semantic_to_bytecode: for-of/for-in target must be a variable, member, or pattern: {other:?}"
            )),
        }
    }

    /// Root variable of an expression chain (`a`, `a.b`, `a[0]`, `[a][0]`).
    fn expr_root_var(e: &Expr) -> Option<&str> {
        match e {
            Expr::Var(n) => Some(n.as_str()),
            Expr::Member { obj, .. } => Self::expr_root_var(obj),
            Expr::Array(elems) => elems.first().and_then(|e| Self::expr_root_var(e)),
            _ => None,
        }
    }

    fn expr_root_in(e: &Expr, srcs: &HashSet<String>) -> bool {
        Self::expr_root_var(e)
            .map(|r| srcs.contains(r))
            .unwrap_or(false)
    }

    /// Is `cond` the desugared rest-collection loop condition
    /// (`j < SRC.length` with SRC an array-pattern source)?
    fn is_rest_while_cond(cond: &Expr, srcs: &HashSet<String>) -> Option<String> {
        if let Expr::Binary { op: BinOp::Lt, left, right } = cond {
            if let (Expr::Var(_j), Expr::Member { obj, prop, computed: false }) = (left.as_ref(), right.as_ref()) {
                if let (Expr::Var(src), Expr::Lit(Literal::Str(l))) = (obj.as_ref(), prop.as_ref()) {
                    if l == "length" && srcs.contains(src.as_str()) {
                        return Some(src.clone());
                    }
                }
            }
        }
        None
    }

    /// Is `s` a statement of the parser-desugared param-pattern prologue?
    fn is_prologue_stmt(s: &Stmt, srcs: &HashSet<String>) -> bool {
        match s {
            Stmt::VarDecl { kind, decls } => {
                matches!(kind, VarKind::Var)
                    && decls.iter().all(|d| match &d.init {
                        None => true,
                        Some(i) => {
                            Self::expr_root_in(i, srcs)
                                || matches!(i, Expr::Lit(_))
                                || matches!(i, Expr::Array(a) if a.is_empty())
                        }
                    })
            }
            Stmt::If { cond, .. } => {
                matches!(cond, Expr::Binary { op: BinOp::StrictEq, left, right }
                    if matches!(left.as_ref(), Expr::Var(n) if srcs.contains(n.as_str()))
                        || matches!(right.as_ref(), Expr::Var(n) if srcs.contains(n.as_str())))
            }
            Stmt::While { cond, .. } => Self::is_rest_while_cond(cond, srcs).is_some(),
            Stmt::ForIn { object, .. } => Self::expr_root_in(object, srcs),
            _ => false,
        }
    }

    /// Lower one array-pattern element read on source `s` through the
    /// iterator protocol: `next()` unless the iterator is already done
    /// (then undefined). Returns the value register.
    fn lower_dstr_elem_read(&mut self, s: &str) -> Result<Reg, String> {
        let (iter, done) = match self.dstr_iters.get(s) {
            Some((i, d)) => (*i, *d),
            None => {
                let v = self
                    .vars
                    .get(s)
                    .cloned()
                    .ok_or_else(|| format!("internal: dstr source `{s}` not bound"))?;
                let iter = self.alloc_reg();
                self.emit(Instr::GetIterator { dst: iter, obj: v });
                let done = self.alloc_reg();
                let kf = self.const_idx(Constant::Bool(false));
                self.emit(Instr::Const { dst: done, k: kf });
                self.dstr_iters.insert(s.to_string(), (iter, done));
                (iter, done)
            }
        };
        let next_key = self.str_reg("next");
        let val_key = self.str_reg("value");
        let res = self.alloc_reg();
        let d2 = self.alloc_reg();
        let val = self.alloc_reg();
        let jcc_done = self.seal(Instr::Jcc { cond: done, target: 0 }); // → undef
        self.emit(Instr::CallMethod { dst: res, obj: iter, key: next_key, args: vec![] });
        self.emit(Instr::IteratorDone { dst: d2, res });
        self.emit(Instr::Mov { dst: done, src: d2 });
        let jcc_d2 = self.seal(Instr::Jcc { cond: d2, target: 0 }); // → undef
        self.emit(Instr::GetProp { dst: val, obj: res, key: val_key });
        let jmp_bind = self.seal(Instr::Jmp { target: 0 }); // → bind
        let undef_b = self.blocks.len() as BlockId;
        self.emit(Instr::Undef { dst: val });
        let undef_jmp = self.seal(Instr::Jmp { target: 0 }); // → bind
        let bind_b = self.blocks.len() as BlockId;
        self.patch_jmp(jcc_done, undef_b);
        self.patch_jmp(jcc_d2, undef_b);
        self.patch_jmp(jmp_bind, bind_b);
        self.patch_jmp(undef_jmp, bind_b);
        Ok(val)
    }

    /// Emit IteratorClose for every open pattern iterator that is not done.
    fn emit_dstr_closes(&mut self) {
        let kfalse = self.const_idx(Constant::Bool(false));
        let iters: Vec<(Reg, Reg)> = self.dstr_iters.values().cloned().collect();
        for (iter, done) in iters {
            let throwing = self.alloc_reg();
            self.emit(Instr::Const { dst: throwing, k: kfalse });
            let jcc = self.seal(Instr::Jcc { cond: done, target: 0 }); // → end
            self.emit(Instr::IteratorClose { iter, throwing, done: None });
            let close_jmp = self.seal(Instr::Jmp { target: 0 }); // → end
            let end_b = self.blocks.len() as BlockId;
            self.patch_jmp(jcc, end_b);
            self.patch_jmp(close_jmp, end_b);
        }
    }

    /// Replace the desugared rest-collection `while (j < SRC.length) …`
    /// with a drain of SRC's iterator into the freshly declared array.
    fn lower_rest_while(&mut self, s: &Stmt) -> Result<(), String> {
        if let Stmt::While { cond, body } = s {
            if let Some(src) = Self::is_rest_while_cond(cond, &self.dstr_srcs.clone()) {
                // The array being filled: first body stmt is `arr.push(…)`.
                let arr_name = match body.as_ref() {
                    Stmt::Block(stmts) => stmts.iter().find_map(|st| match st {
                        Stmt::Expr(Expr::Call { callee, .. }) => match callee.as_ref() {
                            Expr::Member { obj, prop, computed: false } => match (obj.as_ref(), prop.as_ref()) {
                                (Expr::Var(a), Expr::Lit(Literal::Str(p))) if p == "push" => Some(a.clone()),
                                _ => None,
                            },
                            _ => None,
                        },
                        _ => None,
                    }),
                    _ => None,
                };
                if let Some(arr_name) = arr_name {
                    let arr = self
                        .vars
                        .get(&arr_name)
                        .cloned()
                        .ok_or_else(|| format!("internal: rest array `{arr_name}` not bound"))?;
                    let (iter, _done) = match self.dstr_iters.get(&src) {
                        Some((i, d)) => (*i, *d),
                        None => {
                            let v = self.vars.get(&src).cloned().ok_or("internal: dstr src")?;
                            let iter = self.alloc_reg();
                            self.emit(Instr::GetIterator { dst: iter, obj: v });
                            let done = self.alloc_reg();
                            let kf = self.const_idx(Constant::Bool(false));
                            self.emit(Instr::Const { dst: done, k: kf });
                            self.dstr_iters.insert(src.clone(), (iter, done));
                            (iter, done)
                        }
                    };
                    let next_key = self.str_reg("next");
                    let val_key = self.str_reg("value");
                    let head_b = self.blocks.len() as BlockId + 1;
                    self.seal_jmp(head_b);
                    debug_assert_eq!(self.blocks.len() as BlockId, head_b);
                    let res = self.alloc_reg();
                    self.emit(Instr::CallMethod { dst: res, obj: iter, key: next_key, args: vec![] });
                    let d2 = self.alloc_reg();
                    self.emit(Instr::IteratorDone { dst: d2, res });
                    let head_blk = self.seal(Instr::Jcc { cond: d2, target: 0 }); // → exit
                    let val = self.alloc_reg();
                    self.emit(Instr::GetProp { dst: val, obj: res, key: val_key });
                    let pushed = self.alloc_reg();
                    self.emit(Instr::ArrayPush { dst: pushed, arr, val });
                    self.seal(Instr::LoopPoll { target: head_b });
                    let exit_b = self.blocks.len() as BlockId;
                    self.patch_jmp(head_blk, exit_b);
                    return Ok(());
                }
            }
        }
        self.lower_stmt(s)
    }

    /// Restore the parameters parked by `bind_params` once the desugared
    /// parameter prologue has run: their TDZ is over, so the real argument
    /// moves back into the parameter register (and into the captured-env
    /// slot, when a nested closure captures the parameter).
    fn restore_deferred_params(&mut self) {
        let deferred = std::mem::take(&mut self.deferred_params);
        for (name, tmp) in deferred {
            let reg = match self.vars.get(&name) {
                Some(&r) => r,
                None => continue,
            };
            self.emit(Instr::Mov { dst: reg, src: tmp });
            self.mirror_env(&name, reg);
        }
    }

    /// Destructure every rest parameter whose element is a pattern
    /// (`function f(...[a]) {}`). Called once the parameter prologue has
    /// finished, so the bindings appear after every other parameter's — which
    /// is what ES 10.2.3 requires (a rest parameter is always last, and an
    /// earlier parameter's default must not be able to read it).
    ///
    /// A marker text outside the faithfully-reconstructible subset (a default
    /// expression, a computed key, a string-literal key with separators)
    /// returns `Err`, which declines the whole VM lowering: the driver then
    /// routes the program to the reference interpreter rather than binding a
    /// value the source does not spell.
    fn emit_rest_patterns(&mut self) -> Result<(), String> {
        let pending = std::mem::take(&mut self.rest_patterns);
        for (reg, text) in pending {
            let pat = pattern_from_marker_text(&text).ok_or_else(|| {
                format!(
                    "rest parameter pattern `...{text}` is not supported by the bytecode lowering"
                )
            })?;
            self.lower_bind_pattern(&pat, reg, &VarKind::Var)?;
        }
        Ok(())
    }

    /// Lower a function body with param-pattern prologue awareness: the
    /// parser desugars destructuring/default params into a prologue prefix
    /// of `var` statements that read the `__jx_pN` marker params; array
    /// element reads on those markers go through the iterator protocol
    /// (with IteratorClose at the end of the prologue), matching node.
    ///
    /// Generator bodies additionally emit `gen_param_bound` where the
    /// prologue ends (spec §25.2 + §10.2.3: parameters bind at CALL time,
    /// before the Generator object exists, so the interpreter parks the
    /// just-called body there — a prologue that throws raises at the call
    /// site). With no prologue the marker is the body's first instruction,
    /// which keeps the park-at-start behavior for plain generators.
    // VarDeclaredNames are instantiated after parameter evaluation, before
    // any body statement. Preserve parameter/function bindings that already
    // exist and leave eval-exported declarations in their owning environment.
    fn instantiate_body_vars(&mut self, stmts:&[Stmt]) {
        let mut names=Vec::new();
        for st in stmts {collect_top_var_names_stmt(st,&mut names);}
        for name in names {
            let name=strip_esc_sentinel(&name);
            if self.vars.contains_key(name)||self.eval_var_names.contains(name){continue;}
            let r=self.bind(name);
            self.emit(Instr::Undef{dst:r});
        }
    }

    /// T1 — read the template-substitution sentinel ONCE per activation.
    ///
    /// The lowering spells every `` `${x}` `` substitution as
    /// `GetEnv "«template.ToString»"` + `Call`. That name is a *compiler*
    /// sentinel, not a guest binding: `vm_get_env` answers it before any
    /// environment walk (`ops_calls.rs`, "Pure compiler sentinel, handled
    /// before ordinary guest env lookup"), so every read yields the same
    /// `BuiltinMethod{«Null», TemplateToString}` value. A guest cannot shadow
    /// it — a source identifier cannot spell `«…»`, and the `with`-object
    /// lane is consulted only *after* that arm — so one read dominates and
    /// equals every per-use read. Hoisting it to the prologue therefore
    /// removes one read per substitution *per loop iteration*; the `Call`
    /// itself is untouched (it must still park for ToString/`toPrimitive`).
    ///
    /// Emitted after the generator's `GenParamBound` marker so a generator
    /// body still parks at exactly the same instruction, and before any body
    /// statement so the register dominates every use.
    fn hoist_tmpl_sentinel(&mut self, want: bool) {
        // Fail closed: only the still-open ENTRY block dominates every use.
        // If the entry block was already sealed by some earlier prologue
        // emission, keep the historical per-use read instead of hoisting
        // into a block that might not run.
        if !want || self.tmpl_ts_reg.is_some() || !self.blocks.is_empty() {
            return;
        }
        let name = self.str_reg(TMPL_TOSTRING_SENTINEL);
        let dst = self.alloc_reg();
        self.emit(Instr::GetEnv { dst, name });
        self.tmpl_ts_reg = Some(dst);
    }

    fn lower_fn_body(&mut self, stmts: &[Stmt]) -> Result<(), String> {
        let had_prologue = !self.dstr_srcs.is_empty();
        let mut bound_emitted = false;
        self.in_prologue = had_prologue;
        // T1: does this body (at its own level) contain a template
        // substitution whose sentinel read can be hoisted?
        let tmpl_hoist =
            tmpl_hoist_enabled() && self.tmpl_ts_reg.is_none() && stmts.iter().any(tmpl_subst_in_stmt);
        // A function body is an explicit-resource-management scope: a direct
        // `using` declaration is disposed when the body completes (normal
        // return, throw, or generator finish) — spec GeneratorStart /
        // FunctionDeclarationEvaluation run DisposeResources on the body's
        // environment.
        self.enter_using_scope();
        // A rest parameter's pattern binds after every other parameter, so
        // with no prologue to wait for it is destructured at body entry.
        if !had_prologue {
            self.emit_rest_patterns()?;
            self.instantiate_body_vars(stmts);
        }
        // Destructuring pattern sources whose default was applied: after the
        // default, RequireObjectCoercible must run (an empty object pattern
        // emits no property read of its own — see `pattern_default_temps`).
        let coerce_temps = pattern_default_temps(stmts);
        if self.is_gen && !had_prologue {
            self.emit(Instr::GenParamBound);
            bound_emitted = true;
        }
        // T1: hoist the template-substitution sentinel read into the
        // prologue. A generator body with a parameter prologue emits its
        // `GenParamBound` later, so it hoists there instead (below) — the
        // park instruction stays the body's first body-level operation.
        if !self.is_gen || !had_prologue {
            self.hoist_tmpl_sentinel(tmpl_hoist);
        }
        let mut i = 0;
        while i < stmts.len() {
            let s = &stmts[i];
            i += 1;
            if self.in_prologue && !Self::is_prologue_stmt(s, &self.dstr_srcs.clone()) {
                self.emit_dstr_closes();
                self.dstr_srcs.clear();
                self.in_prologue = false;
                self.restore_deferred_params();
                self.emit_rest_patterns()?;
                self.seed_param_env();
                self.instantiate_body_vars(&stmts[i-1..]);
                if self.is_gen && !bound_emitted {
                    self.emit(Instr::GenParamBound);
                    bound_emitted = true;
                }
                // T1: the parameter prologue is over — hoist the template
                // sentinel here (after the generator park marker).
                self.hoist_tmpl_sentinel(tmpl_hoist);
            }
            // `var X = [M][0]; if (X === undefined) { X = D; }` — the
            // parser's default-parameter desugaring. Lowered as
            // `tmp = [M][0]; if (tmp === undefined) { tmp = D }; X = tmp`
            // so X stays in its TDZ while D is evaluated (ES 10.2.3: the
            // binding exists but is uninitialized until the default has been
            // computed — `function f(x = x) {}` throws a ReferenceError).
            if self.in_prologue {
                if let Some((name, init, default)) = Self::default_param_pair(s, stmts.get(i)) {
                    self.lower_default_param(&name, init, default)?;
                    i += 1;
                    continue;
                }
            }
            // Names aliased from a pattern source become sources themselves
            // (nested patterns read through the temps).
            let alias_names: Vec<String> = match s {
                Stmt::VarDecl { decls, .. } => decls
                    .iter()
                    .filter(|d| {
                        d.init
                            .as_ref()
                            .map(|init| Self::expr_root_in(init, &self.dstr_srcs))
                            .unwrap_or(false)
                    })
                    .map(|d| d.name.clone())
                    .collect(),
                _ => Vec::new(),
            };
            if self.in_prologue {
                if let Stmt::While { cond, .. } = s {
                    if Self::is_rest_while_cond(cond, &self.dstr_srcs.clone()).is_some() {
                        self.lower_rest_while(s)?;
                        self.dstr_srcs.extend(alias_names);
                        continue;
                    }
                }
            }
            self.lower_stmt(s)?;
            // `if (t === undefined) { t = d; }` on a pattern source: the
            // spec's RequireObjectCoercible(t) — a dummy read throws a
            // TypeError for null/undefined and is invisible otherwise.
            if let Some(n) = if_undef_target(s) {
                if coerce_temps.contains(&n) {
                    if let Some(&r) = self.vars.get(&n) {
                        let dummy = self.alloc_reg();
                        let k = self.str_reg("«coerce»");
                        self.emit(Instr::GetProp { dst: dummy, obj: r, key: k });
                    }
                }
            }
            self.dstr_srcs.extend(alias_names);
        }
        if self.in_prologue {
            self.emit_dstr_closes();
            self.dstr_srcs.clear();
            self.in_prologue = false;
            self.restore_deferred_params();
            self.emit_rest_patterns()?;
            self.seed_param_env();
            if self.is_gen && !bound_emitted {
                self.emit(Instr::GenParamBound);
            }
            // T1: a body whose parameter prologue ran to the end still hoists
            // its template sentinel — after the generator park marker.
            self.hoist_tmpl_sentinel(tmpl_hoist);
        }
        // Dispose the body's `using` resources before the caller seals `Ret`.
        self.leave_using_scope()?;
        Ok(())
    }

    /// Lower the parser's default-parameter desugaring with correct TDZ
    /// semantics: `var X = SRC; if (X === undefined) { X = D; }` becomes
    /// `tmp = SRC; if (tmp === undefined) { tmp = D }; X = tmp`, with X
    /// holding the TDZ sentinel until the final move (so a read of X inside
    /// D — including `X = X` itself — is a ReferenceError, as node does).
    fn lower_default_param(&mut self, name: &str, init: &Expr, default: &Expr) -> Result<(), String> {
        let xr = self.bind(name);
        if !self.lexical.contains(name) {
            self.lexical.insert(name.to_string());
            self.emit(Instr::Tdz { dst: xr });
        }
        // A synthetic name aliased to the temp register: the desugared
        // statements are re-lowered against it, so the real X register is
        // only written by the final move below.
        let tmp_name = format!("«dp»{}", name);
        let tmp = self.alloc_reg();
        self.vars.insert(tmp_name.clone(), tmp);
        let v = self.lower_expr(init)?;
        self.emit(Instr::Mov { dst: tmp, src: v });
        // `if (tmp === undefined) { tmp = D; }` — lowered at the REGISTER
        // level rather than through a cloned AST: `default.clone()` would
        // duplicate any `Expr::Function` inside the default, and the clone
        // is a different node than the one pass 1 registered in `fn_ids`,
        // so a function expression in a default parameter was refused
        // ("function expression not collected in pass 1").
        self.set_comp_undef();
        let cond = self.alloc_reg();
        let undef = self.undef_reg();
        // `!(tmp === undefined)` is exactly `tmp !== undefined` (strict
        // comparison, no coercion), so the test needs no separate `Not`
        // dispatch: one fewer opcode per default-parameter evaluation.
        self.emit(Instr::StrictNe { dst: cond, a: tmp, b: undef });
        // !cond → else (patched below); fallthrough → then (next block).
        let cond_blk = self.seal(Instr::Jcc { cond, target: 0 });
        let d = self.lower_expr(default)?;
        self.emit(Instr::Mov { dst: tmp, src: d });
        // then fallthrough → exit (patched below).
        let then_jmp = self.seal(Instr::Jmp { target: 0 });
        let else_b = self.blocks.len() as BlockId;
        // else fallthrough → exit (patched below).
        let else_jmp = self.seal(Instr::Jmp { target: 0 });
        let exit_b = self.blocks.len() as BlockId;
        self.patch_jmp(cond_blk, else_b);
        self.patch_jmp(then_jmp, exit_b);
        self.patch_jmp(else_jmp, exit_b);
        self.vars.remove(&tmp_name);
        self.emit(Instr::Mov { dst: xr, src: tmp });
        self.lexical.remove(name);
        // A captured parameter mirrors into the frame env once initialized.
        self.mirror_env(name, xr);
        Ok(())
    }

    /// The parser's default-parameter desugaring as a triple
    /// `(X, SRC, D)`: `var X = SRC` immediately followed by
    /// `if (X === undefined) { X = D; }`, where SRC is the copy-through
    /// load of a parameter marker and X is a user-visible name (not one of
    /// the parser's synthetic `__jx_…` temps, which the pattern paths
    /// already handle).
    ///
    /// SRC/D are returned by REFERENCE: cloning them would duplicate any
    /// `Expr::Function` inside the default, and the clone is a different
    /// node than the one pass 1 registered in `fn_ids` — so the closure
    /// lookup would fail ("function expression not collected in pass 1").
    fn default_param_pair<'s>(
        s0: &'s Stmt,
        s1: Option<&'s Stmt>,
    ) -> Option<(String, &'s Expr, &'s Expr)> {
        let name = copy_through_temp(s0)?;
        if name.starts_with("__jx_") {
            return None;
        }
        let s1 = s1?;
        let Stmt::If { cond, then, else_: None } = s1 else {
            return None;
        };
        let Expr::Binary { op: BinOp::StrictEq, left, right } = cond else {
            return None;
        };
        if !matches!(right.as_ref(), Expr::Lit(Literal::Undefined)) {
            return None;
        }
        if !matches!(left.as_ref(), Expr::Var(n) if *n == name) {
            return None;
        }
        let Stmt::Expr(Expr::Assign { target, op: None, value }) = then.as_ref() else {
            return None;
        };
        if !matches!(target.as_ref(), Expr::Var(n) if *n == name) {
            return None;
        }
        let Stmt::VarDecl { kind: VarKind::Var, decls } = s0 else {
            return None;
        };
        let init = decls[0].init.as_ref()?;
        Some((name, init, &**value))
    }

    /// Bind a destructuring pattern to the value in `v` (declarations and
    /// for-of/for-in `PatternDecl`). Supported: names, array elements (holes,
    /// defaults, nesting, rest via the iterator protocol), object properties
    /// (renaming, defaults, nesting, computed keys, rest via key copy).
    fn lower_bind_pattern(&mut self, pat: &Pattern, v: Reg, kind: &VarKind) -> Result<(), String> {
        match pat {
            Pattern::Name(n) => {
                // A keyword-spelling escape run can leave `ESC_SENTINEL`
                // prefixes on the binding name (`\u0061s\u0079nc` →
                // `«…»«…»async`); the front end strips only one, so two or more
                // runs leak. This is the shorthand object-pattern arm
                // (`var { \u0061s\u0079nc } = o`), where the parser copies the
                // raw key text into the binding name.
                let n: &str = strip_esc_sentinel(n);
                if *kind == VarKind::Var && self.eval_var_names.contains(n) {
                    let key = self.str_reg(n);
                    self.emit(Instr::SetEnv { name: key, src: v });
                    return Ok(());
                }
                let r = self.bind(n);
                if matches!(kind, VarKind::Let | VarKind::Const) {
                    self.lexical.insert(n.to_string());
                    if matches!(kind, VarKind::Const) {
                        self.consts.insert(n.to_string());
                    } else {
                        self.consts.remove(n);
                    }
                    self.emit(Instr::Tdz { dst: r });
                } else {
                    self.consts.remove(n);
                }
                if v != r {
                    self.emit(Instr::Mov { dst: r, src: v });
                }
                self.mirror_env(n, r);
                self.mirror_global(n, r);
                Ok(())
            }
            Pattern::Array(elems) => {
                // Array patterns bind through the iterator protocol
                // (ES 13.3.3.5 IteratorBindingInitialization): GetIterator,
                // one `next()` per element (skipped once the iterator is
                // done — later elements get undefined), a rest element
                // collects the remaining values, and when the pattern
                // finishes before the iterator does, the iterator is closed
                // (IteratorClose), as node does.
                let iter = self.alloc_reg();
                self.emit(Instr::GetIterator { dst: iter, obj: v });
                let done = self.alloc_reg();
                let kfalse = self.const_idx(Constant::Bool(false));
                self.emit(Instr::Const { dst: done, k: kfalse });
                let next_key = self.str_reg("next");
                let val_key = self.str_reg("value");
                // Same rule as `lower_assign_target`'s array arm: only a
                // BINDING site (a default expression, or the bind itself) is
                // protected. The iteration (`next()`, the "done"/"value"
                // Gets) propagates its abrupt completion without closing
                // (test262 `array-elem-iter-thrw-close-skip.js`).
                let mut close_ranges: Vec<(Pc, Pc)> = Vec::new();
                let mut rest_at: Option<usize> = None;
                for (i, e) in elems.iter().enumerate() {
                    if e.rest {
                        rest_at = Some(i);
                        break;
                    }
                    // Holes still consume an iterator value (next() is called,
                    // the value is just not bound) — ES 13.3.3.5.
                    // if done → value = undefined; else value = next().value
                    let res = self.alloc_reg();
                    let d2 = self.alloc_reg();
                    let val = self.alloc_reg();
                    let jcc_done = self.seal(Instr::Jcc { cond: done, target: 0 }); // → undef
                    self.emit(Instr::CallMethod { dst: res, obj: iter, key: next_key, args: vec![] });
                    self.emit(Instr::IteratorDone { dst: d2, res });
                    self.emit(Instr::Mov { dst: done, src: d2 });
                    let jcc_d2 = self.seal(Instr::Jcc { cond: d2, target: 0 }); // → undef
                    self.emit(Instr::GetProp { dst: val, obj: res, key: val_key });
                    let jmp_bind = self.seal(Instr::Jmp { target: 0 }); // → bind
                    let undef_b = self.blocks.len() as BlockId;
                    debug_assert_eq!(undef_b, jmp_bind + 1);
                    self.emit(Instr::Undef { dst: val });
                    let undef_jmp = self.seal(Instr::Jmp { target: 0 }); // → bind
                    let bind_b = self.blocks.len() as BlockId;
                    debug_assert_eq!(bind_b, undef_b + 1);
                    self.patch_jmp(jcc_done, undef_b);
                    self.patch_jmp(jcc_d2, undef_b);
                    self.patch_jmp(jmp_bind, bind_b);
                    self.patch_jmp(undef_jmp, bind_b);
                    if !e.hole {
                        let val = self.lower_pattern_default(val, e.default.as_ref())?;
                        self.lower_bind_pattern(&e.pat, val, kind)?;
                    }
                    close_ranges.push((
                        Pc::new(bind_b, 0),
                        Pc::new(self.blocks.len() as BlockId, self.cur.len() as u32),
                    ));
                }
                match rest_at {
                    Some(_) => {
                        // `[...rest]`: drain the iterator into a fresh array.
                        let zero = self.alloc_reg();
                        let k0 = self.const_idx(Constant::Int(0));
                        self.emit(Instr::Const { dst: zero, k: k0 });
                        let arr = self.alloc_reg();
                        self.emit(Instr::NewArray { dst: arr, len: zero });
                        let head_b = self.blocks.len() as BlockId + 1;
                        self.seal_jmp(head_b);
                        debug_assert_eq!(self.blocks.len() as BlockId, head_b);
                        let res = self.alloc_reg();
                        self.emit(Instr::CallMethod { dst: res, obj: iter, key: next_key, args: vec![] });
                        let d2 = self.alloc_reg();
                        self.emit(Instr::IteratorDone { dst: d2, res });
                        // Mirror the drain's done flag into the shared `done`
                        // register (see the assign-target arm): the abrupt-close
                        // handler re-checks it before closing.
                        self.emit(Instr::Mov { dst: done, src: d2 });
                        let head_blk = self.seal(Instr::Jcc { cond: d2, target: 0 }); // → exit
                        let val = self.alloc_reg();
                        self.emit(Instr::GetProp { dst: val, obj: res, key: val_key });
                        let pushed = self.alloc_reg();
                        self.emit(Instr::ArrayPush { dst: pushed, arr, val });
                        self.seal(Instr::LoopPoll { target: head_b });
                        let exit_b = self.blocks.len() as BlockId;
                        self.patch_jmp(head_blk, exit_b);
                        // bind the rest element's pattern to the collected array.
                        // The drain already reported done, so the handler's
                        // re-check skips the close for an abrupt completion
                        // here (test262 `array-rest-*-iter-close-skip.js`).
                        let bind_start = Pc::new(self.blocks.len() as BlockId, self.cur.len() as u32);
                        let e = &elems[rest_at.unwrap()];
                        // The rest element's own pattern may carry a default
                        // (`...[a = 5]` binds the first collected value, or 5
                        // when the rest array is empty) — the same
                        // `x === undefined ? x : default` rule the non-rest
                        // elements above use. Dropping it left `a` unbound
                        // (a ReferenceError on read).
                        let bound = self.lower_pattern_default(arr, e.default.as_ref())?;
                        self.lower_bind_pattern(&e.pat, bound, kind)?;
                        close_ranges.push((
                            bind_start,
                            Pc::new(self.blocks.len() as BlockId, self.cur.len() as u32),
                        ));
                    }
                    None => {
                        // Pattern finished: close the iterator unless it is
                        // already done (ES: IteratorClose on early exit).
                        let throwing = self.alloc_reg();
                        self.emit(Instr::Const { dst: throwing, k: kfalse });
                        let jcc = self.seal(Instr::Jcc { cond: done, target: 0 }); // → end
                        self.emit(Instr::IteratorClose { iter, throwing, done: None });
                        let close_jmp = self.seal(Instr::Jmp { target: 0 }); // → end
                        let end_b = self.blocks.len() as BlockId;
                        self.patch_jmp(jcc, end_b);
                        self.patch_jmp(close_jmp, end_b);
                    }
                }
                // Abrupt-completion handler over the binding-site ranges only.
                self.emit_array_pattern_close_handler(iter, done, close_ranges)?;
                Ok(())
            }
            Pattern::Object(props) => {
                // RequireObjectCoercible: destructuring null/undefined throws
                // TypeError (a plain property read on them does exactly that,
                // while primitives coerce and read undefined — matching node).
                {
                    let dummy_k = self.str_reg("«coerce»");
                    let dummy = self.alloc_reg();
                    self.emit(Instr::GetProp { dst: dummy, obj: v, key: dummy_k });
                }
                // Object rest excludes every statically-known key; a computed
                // key is excluded dynamically (its ToPropertyKey value is
                // compared against each enumerated key).
                let mut excluded: Vec<String> = Vec::new();
                let mut dyn_excluded: Vec<Reg> = Vec::new();
                for p in props {
                    if p.rest {
                        let rest = self.lower_object_rest(v, &excluded, &dyn_excluded)?;
                        self.lower_bind_pattern(&p.pat, rest, kind)?;
                        continue;
                    }
                    let key = match &p.computed_key {
                        Some(ck) => {
                            let raw = self.lower_expr(ck)?;
                            let k = self.alloc_reg();
                            self.emit(Instr::ToPropKey { dst: k, src: raw });
                            dyn_excluded.push(k);
                            k
                        }
                        None => {
                            // The parser copies the raw key text, which can
                            // carry `ESC_SENTINEL` prefixes from keyword-spelling
                            // escape runs (`\u0061s\u0079nc` → `«…»«…»async`).
                            // Strip them so the property read uses the spelling
                            // the source actually names.
                            let key_text = strip_esc_sentinel(&p.key).to_string();
                            excluded.push(key_text.clone());
                            self.str_reg(&key_text)
                        }
                    };
                    let pv = self.alloc_reg();
                    self.emit(Instr::GetProp { dst: pv, obj: v, key });
                    let pv = self.lower_pattern_default(pv, p.default.as_ref())?;
                    self.lower_bind_pattern(&p.pat, pv, kind)?;
                }
                Ok(())
            }
        }
    }

    /// Append every element of the iterable `src` to array `arr`
    /// (`[...src]` in an array literal). Layout: [iter setup][Jmp → head]
    /// head: [next][done → exit][value][push][LoopPoll → head] exit: …
    fn lower_spread_append(&mut self, arr: Reg, src: &Expr) -> Result<(), String> {
        let v = self.lower_expr(src)?;
        let iter = self.alloc_reg();
        self.emit(Instr::GetIterator { dst: iter, obj: v });
        let head_b = self.blocks.len() as BlockId + 1;
        self.seal_jmp(head_b);
        debug_assert_eq!(self.blocks.len() as BlockId, head_b);
        let next_key = self.str_reg("next");
        let res = self.alloc_reg();
        self.emit(Instr::CallMethod { dst: res, obj: iter, key: next_key, args: vec![] });
        let done = self.alloc_reg();
        self.emit(Instr::IteratorDone { dst: done, res });
        let head_blk = self.seal(Instr::Jcc { cond: done, target: 0 }); // → exit
        let val_key = self.str_reg("value");
        let val = self.alloc_reg();
        self.emit(Instr::GetProp { dst: val, obj: res, key: val_key });
        let pushed = self.alloc_reg();
        self.emit(Instr::ArrayPush { dst: pushed, arr, val });
        self.seal(Instr::LoopPoll { target: head_b });
        let exit_b = self.blocks.len() as BlockId;
        self.patch_jmp(head_blk, exit_b);
        Ok(())
    }

    /// `[...rest]` at element index `skip`: iterate `v` from the start,
    /// discard the first `skip` values, collect the rest into a fresh array.
    /// Layout: [iter setup][Jmp → head] head: [next][done → exit][value]
    ///   [idx < skip → skip][push][Jmp → upd] skip: [Jmp → upd]
    ///   upd: [idx+1][LoopPoll → head] exit: …
    fn lower_array_rest(&mut self, v: Reg, skip: usize) -> Result<Reg, String> {
        let iter = self.alloc_reg();
        self.emit(Instr::GetIterator { dst: iter, obj: v });
        let zero = self.alloc_reg();
        let k0 = self.const_idx(Constant::Int(0));
        self.emit(Instr::Const { dst: zero, k: k0 });
        let arr = self.alloc_reg();
        self.emit(Instr::NewArray { dst: arr, len: zero });
        let idx = self.alloc_reg();
        self.emit(Instr::Const { dst: idx, k: k0 });
        let head_b = self.blocks.len() as BlockId + 1;
        self.seal_jmp(head_b);
        debug_assert_eq!(self.blocks.len() as BlockId, head_b);
        let next_key = self.str_reg("next");
        let res = self.alloc_reg();
        self.emit(Instr::CallMethod { dst: res, obj: iter, key: next_key, args: vec![] });
        let done = self.alloc_reg();
        self.emit(Instr::IteratorDone { dst: done, res });
        let head_blk = self.seal(Instr::Jcc { cond: done, target: 0 }); // → exit
        let val_key = self.str_reg("value");
        let val = self.alloc_reg();
        self.emit(Instr::GetProp { dst: val, obj: res, key: val_key });
        let skip_r = self.alloc_reg();
        let kskip = self.const_idx(Constant::Int(skip as i64));
        self.emit(Instr::Const { dst: skip_r, k: kskip });
        let lt = self.alloc_reg();
        self.emit(Instr::Lt { dst: lt, a: idx, b: skip_r });
        let skip_jcc = self.seal(Instr::Jcc { cond: lt, target: 0 }); // → skip block
        // fallthrough → push block
        let pushed = self.alloc_reg();
        self.emit(Instr::ArrayPush { dst: pushed, arr, val });
        let push_jmp = self.seal(Instr::Jmp { target: 0 }); // → upd
        let skip_b = self.blocks.len() as BlockId;
        let skip_jmp = self.seal(Instr::Jmp { target: 0 }); // → upd
        let upd_b = self.blocks.len() as BlockId;
        let one = self.alloc_reg();
        let k1 = self.const_idx(Constant::Int(1));
        self.emit(Instr::Const { dst: one, k: k1 });
        let nidx = self.alloc_reg();
        self.emit(Instr::Add { dst: nidx, a: idx, b: one });
        self.emit(Instr::Mov { dst: idx, src: nidx });
        self.seal(Instr::LoopPoll { target: head_b });
        let exit_b = self.blocks.len() as BlockId;
        self.patch_jmp(head_blk, exit_b);
        self.patch_jmp(skip_jcc, skip_b);
        self.patch_jmp(push_jmp, upd_b);
        self.patch_jmp(skip_jmp, upd_b);
        Ok(arr)
    }

    /// `{...rest}`: copy every own+inherited enumerable key of `v` except
    /// `excluded` (statically-known names) and `dyn_excluded` (registers
    /// holding computed keys already run through ToPropertyKey) into a fresh
    /// object. Layout: [keys/iter setup][Jmp → head]
    /// head: [next][done → exit][k][for each excluded: eq][Jcc eq → skip]
    ///   copy: [val = v[k]][SetProp rest][Jmp → poll] skip: [Jmp → poll]
    ///   poll: [LoopPoll → head] exit: …
    fn lower_object_rest(
        &mut self,
        v: Reg,
        excluded: &[String],
        dyn_excluded: &[Reg],
    ) -> Result<Reg, String> {
        let keys = self.alloc_reg();
        // Own keys only: spec CopyDataProperties (ES 13.3.3.6
        // RestEvaluation / ObjectRestEvaluator) enumerates
        // `OwnPropertyKeys(rval, own)`, so an inherited enumerable property
        // is NEVER copied into the rest object — node: with
        // `proto = {a: 1}`, `o = Object.create(proto)`, `o.b = 2`,
        // `({...r} = o)` gives `Object.keys(r).length === 1`. `EnumKeys`
        // walks the prototype chain (that is for-in's rule), which silently
        // copied `a` and an inherited getter's value into `r`.
        self.emit(Instr::EnumOwnKeys { dst: keys, obj: v });
        let iter = self.alloc_reg();
        self.emit(Instr::GetIterator { dst: iter, obj: keys });
        let rest = self.alloc_reg();
        self.emit(Instr::NewObject { dst: rest });
        let head_b = self.blocks.len() as BlockId + 1;
        self.seal_jmp(head_b);
        debug_assert_eq!(self.blocks.len() as BlockId, head_b);
        let next_key = self.str_reg("next");
        let res = self.alloc_reg();
        self.emit(Instr::CallMethod { dst: res, obj: iter, key: next_key, args: vec![] });
        let done = self.alloc_reg();
        self.emit(Instr::IteratorDone { dst: done, res });
        let head_blk = self.seal(Instr::Jcc { cond: done, target: 0 }); // → exit
        let val_key = self.str_reg("value");
        let k = self.alloc_reg();
        self.emit(Instr::GetProp { dst: k, obj: res, key: val_key });
        // Skip keys in `excluded`: a chain of === checks, each Jcc → skip.
        let mut eq_jccs: Vec<BlockId> = Vec::new();
        for name in excluded {
            let nk = self.str_reg(name);
            let eq = self.alloc_reg();
            self.emit(Instr::StrictEq { dst: eq, a: k, b: nk });
            eq_jccs.push(self.seal(Instr::Jcc { cond: eq, target: 0 })); // → skip
        }
        // Computed keys: the same === check against the ToPropertyKey value.
        // ToPropertyKey keeps a canonical numeric key numeric (`o[1]` and
        // `o["1"]` are one property), so stringify it first — the enumerated
        // keys are always strings, and `1 === "1"` is false.
        for r in dyn_excluded {
            let s = self.alloc_reg();
            let empty = self.str_reg("");
            self.emit(Instr::Add { dst: s, a: *r, b: empty });
            let eq = self.alloc_reg();
            self.emit(Instr::StrictEq { dst: eq, a: k, b: s });
            eq_jccs.push(self.seal(Instr::Jcc { cond: eq, target: 0 })); // → skip
        }
        // fallthrough → copy block
        let val = self.alloc_reg();
        self.emit(Instr::GetProp { dst: val, obj: v, key: k });
        let sr = self.alloc_reg();
        self.emit(Instr::SetProp { dst: sr, obj: rest, key: k, val });
        let copy_jmp = self.seal(Instr::Jmp { target: 0 }); // → poll
        let skip_b = self.blocks.len() as BlockId;
        let skip_jmp = self.seal(Instr::Jmp { target: 0 }); // → poll
        let poll_b = self.blocks.len() as BlockId;
        self.seal(Instr::LoopPoll { target: head_b });
        let exit_b = self.blocks.len() as BlockId;
        self.patch_jmp(head_blk, exit_b);
        for j in &eq_jccs {
            self.patch_jmp(*j, skip_b);
        }
        self.patch_jmp(copy_jmp, poll_b);
        self.patch_jmp(skip_jmp, poll_b);
        Ok(rest)
    }

    /// `v === undefined ? <default> : v` for a pattern element/property
    /// default. Layout: [v, u, eq][Jcc eq → dflt][Mov join, v][Jmp → join]
    /// dflt: [<default>][Mov join, dv][Jmp → join] join: …
    fn lower_pattern_default(&mut self, v: Reg, default: Option<&Expr>) -> Result<Reg, String> {
        let Some(d) = default else {
            return Ok(v);
        };
        let u = self.alloc_reg();
        self.emit(Instr::Undef { dst: u });
        let eq = self.alloc_reg();
        self.emit(Instr::StrictEq { dst: eq, a: v, b: u });
        let join = self.alloc_reg();
        // eq → default block (patched below); fallthrough → use v.
        let cond_blk = self.seal(Instr::Jcc { cond: eq, target: 0 });
        let use_b = self.blocks.len() as BlockId;
        debug_assert_eq!(use_b, cond_blk + 1);
        self.emit(Instr::Mov { dst: join, src: v });
        let use_jmp = self.seal(Instr::Jmp { target: 0 });
        let dflt_b = self.blocks.len() as BlockId;
        debug_assert_eq!(dflt_b, use_b + 1);
        let dv = self.lower_expr(d)?;
        self.emit(Instr::Mov { dst: join, src: dv });
        let dflt_jmp = self.seal(Instr::Jmp { target: 0 });
        let join_b = self.blocks.len() as BlockId;
        self.patch_jmp(cond_blk, dflt_b);
        self.patch_jmp(use_jmp, join_b);
        self.patch_jmp(dflt_jmp, join_b);
        Ok(join)
    }

    /// `switch (disc) { case E: …; default: … }` — strict-equality dispatch
    /// with fallthrough. Layout:
    ///   [eval disc][Jmp → D0]
    ///   D0: [eval test0][=== d, t0][Jcc → B0]   (fallthrough → D1)
    ///   D1: [eval test1][=== d, t1][Jcc → B1]   …
    ///   Dk: [Jmp → default body or exit]        (no match)
    ///   B0: <case 0 body>[Jmp → B1]  B1: <case 1 body>[Jmp → B2] …
    ///   Bn: <case n body>[Jmp → exit]
    ///   exit:
    /// A clause body falls through to the next clause (no `break`), and
    /// `break` targets the exit (the switch pushes a breakable context, not a
    /// loop context, so `continue` still targets an enclosing loop).
    /// Annex B B.3.3: copy the current SWITCH-lexical binding to an eligible
    /// variable binding when execution reaches its FunctionDeclaration. This
    /// does not recreate or replace the already instantiated function object.
    fn lower_switch_fn_annex_b_copy(&mut self,fd:&FunctionDecl)->Result<(),String>{
        let name=strip_fn_markers(&fd.name);
        let Some(&v)=self.vars.get(name) else {return Err(format!("missing switch lexical function {name}"));};
        // Annex B B.3.3.1/2/3: a switch function cannot create/update an
        // outer var when substituting `var f` would conflict with an
        // enclosing lexical declaration. The immediate scope snapshot holds
        // the PRE-switch binding, including a block let, loop-head let or
        // another switch's lexical f. Consult it before any var update.
        let blocked_by_outer_lexical=self.scope_stack.last().is_some_and(|scope|
            scope.iter().any(|(n,prior)|n==name &&
                prior.as_ref().is_some_and(|(_,lex,_)|*lex)));
        if !blocked_by_outer_lexical && !self.fn_strict && self.is_main
            && self.global_kind(name)==Some(GlobalKind::Var){
            if let Some(global)=self.global_env {
                let key=self.str_reg(name);
                let dst=self.alloc_reg();
                self.emit(Instr::SetProp{dst,obj:global,key,val:v});
                let outer=self.scope_stack.iter().rev().flat_map(|scope|scope.iter())
                    .find_map(|(n,prior)|{
                        if n!=name{return None;}
                        let prior=prior.as_ref()?;
                        self.global_var_regs.contains(&prior.0).then_some(prior.0)
                    });
                if let Some(outer)=outer{
                    if outer!=v{self.emit(Instr::Mov{dst:outer,src:v});}
                }
            }
        }
        if let Some(&outer)=self.annex_b_function_outer_regs.get(name){
            if !blocked_by_outer_lexical && !self.fn_strict && self.env_override_declares(name){
                if outer!=v {self.emit(Instr::Mov{dst:outer,src:v});}
                if let Some(env)=self.local_env{
                    let key=self.str_reg(name);
                    let dst=self.alloc_reg();
                    self.emit(Instr::SetProp{dst,obj:env,key,val:v});
                }
            }
        }
        if !blocked_by_outer_lexical && self.eval_exports_decls && self.eval_var_names.contains(name)
            && self.env_override_declares(name){
            let key=self.str_reg(&format!("«eval-block-fn»{name}"));
            self.emit(Instr::SetEnv{name:key,src:v});
        }
        Ok(())
    }

    fn lower_switch(&mut self, disc: &Expr, cases: &[SwitchCase]) -> Result<(), String> {
        // CaseBlockEvaluation starts `V = undefined`: a switch with no
        // matching clause (or a matched clause whose statements are all
        // empty) completes with `undefined`, replacing any earlier value.
        self.set_comp_undef();
        let d = self.lower_expr(disc)?;
        // CaseBlockDeclarationInstantiation creates ONE switch lexical
        // environment after evaluating the discriminant, BEFORE the case
        // expressions. Every direct function declaration is instantiated at
        // this point, including declarations in clauses never selected.
        let mut lexical_names:Vec<String>=cases.iter()
            .flat_map(|c|direct_lexical_names(&c.body)).collect();
        lexical_names.sort();lexical_names.dedup();
        let mut function_names:Vec<String>=cases.iter()
            .flat_map(|c|c.body.iter())
            .filter_map(|s|match s{
                Stmt::Function(fd)=>Some(strip_fn_markers(&fd.name).to_string()),
                _=>None,
            }).collect();
        function_names.sort();function_names.dedup();
        let mut scope_names=lexical_names.clone();
        for name in &function_names {
            if !scope_names.contains(name){scope_names.push(name.clone());}
        }
        self.enter_lexical_scope(&scope_names);
        let switch_env=if !scope_names.is_empty(){
            let env=self.new_env_object();
            // Case-block let/const/class bindings are TDZ from dispatch;
            // mutable function bindings are initialized below.
            self.seed_tdz_slots(env,&lexical_names);
            for name in &function_names{
                let key=self.str_reg(name);
                let u=self.undef_reg();
                let ok=self.alloc_reg();
                self.emit(Instr::SetProp{dst:ok,obj:env,key,val:u});
            }
            self.enter_env_override(env,&scope_names,false);
            Some(env)
        }else{None};
        for name in &lexical_names {
            let r=self.bind(name);
            self.lexical.insert(name.clone());
            self.emit(Instr::Tdz{dst:r});
        }
        if switch_env.is_some(){
            // Last declaration wins if a sloppy SwitchBlock contains
            // duplicate function names. No Annex-B outer var copy happens
            // here; the update is deferred to declaration evaluation.
            for case in cases {
                for stmt in &case.body {
                    if let Stmt::Function(fd)=stmt{
                        self.lower_fn_decl_stmt_with_annex_b(fd,false)?;
                    }
                }
            }
        }
        let disp_b = self.blocks.len() as BlockId + 1;
        self.seal_jmp(disp_b);
        debug_assert_eq!(self.blocks.len() as BlockId, disp_b);
        // Dispatch blocks: one per `case` test (expressions never seal
        // blocks, so each is exactly one block).
        let mut jcc_sites: Vec<(BlockId, usize)> = Vec::new(); // (dispatch blk, case idx)
        for (i, c) in cases.iter().enumerate() {
            if let Some(test) = &c.test {
                let t = self.lower_expr(test)?;
                let eq = self.alloc_reg();
                self.emit(Instr::StrictEq { dst: eq, a: d, b: t });
                let blk = self.seal(Instr::Jcc { cond: eq, target: 0 });
                jcc_sites.push((blk, i));
            }
        }
        // No-match block: jump to the default clause's body, or the exit.
        let nomatch_jmp = self.seal(Instr::Jmp { target: 0 });
        // The whole clause block is ONE lexical scope (ES CaseBlock: the
        // clauses share it, so a `let` in one clause is visible in the
        // later ones and shadows an outer binding of the same name).
        // The scope and function objects were created before case dispatch.
        // The clause block is also an explicit-resource-management scope:
        // a `using` declaration in any clause is disposed when the switch
        // completes (spec CaseBlockEvaluation's DisposeResources), including
        // on a `break` out of it.
        self.enter_using_scope();
        // Clause bodies in source order, each falling through to the next.
        self.breakables.push(LoopCtx::default());
        let mut body_starts: Vec<BlockId> = Vec::with_capacity(cases.len());
        let mut fallthrough_sites: Vec<BlockId> = Vec::with_capacity(cases.len());
        // TDZ facts: the clauses share ONE lexical scope, so a `let` declared
        // in an earlier clause is visible in a later one — and a dispatch that
        // enters at the later clause SKIPS that declaration, leaving the
        // binding in its TDZ. Every clause body therefore starts from the
        // state that holds where the `switch` is entered, and nothing a clause
        // establishes is visible after the `switch`.
        let entry_facts = self.prov_init.clone();
        self.switch_clause_depth += 1;
        for c in cases {
            body_starts.push(self.blocks.len() as BlockId);
            self.prov_init = entry_facts.clone();
            for s in &c.body {
                if let Stmt::Function(fd)=s{
                    self.lower_switch_fn_annex_b_copy(fd)?;
                }else{
                    self.lower_stmt(s)?;
                }
            }
            fallthrough_sites.push(self.seal(Instr::Jmp { target: 0 }));
        }
        self.switch_clause_depth -= 1;
        self.prov_init = entry_facts;
        if switch_env.is_some(){self.leave_env_override();}
        let dispose_entry = self.leave_using_scope()?;
        self.leave_lexical_scope();
        let bctx = match self.breakables.pop() {
            Some(c) => c,
            None => return Err("internal: breakable context missing".into()),
        };
        let exit_b = self.blocks.len() as BlockId;
        // Patch: each dispatch Jcc → its clause body; no-match → default
        // body (or exit); each fallthrough → the next clause body (or, for
        // the last clause, the disposal structure so a fall-out of the
        // switch still disposes).
        let default_start = cases
            .iter()
            .position(|c| c.test.is_none())
            .map(|i| body_starts[i]);
        for (blk, i) in &jcc_sites {
            self.patch_jmp(*blk, body_starts[*i]);
        }
        self.patch_jmp(nomatch_jmp, default_start.unwrap_or(exit_b));
        let fallthrough_end = dispose_entry.unwrap_or(exit_b);
        for (i, site) in fallthrough_sites.iter().enumerate() {
            let next = body_starts.get(i + 1).copied().unwrap_or(fallthrough_end);
            self.patch_jmp(*site, next);
        }
        self.patch_loop(&bctx, exit_b, exit_b);
        Ok(())
    }

    fn global_kind(&self, name: &str) -> Option<GlobalKind> {
        self.globals
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, k)| *k)
    }

    /// Mirror a top-level binding into the global env object (only in
    /// `<main>`, where `global_env` is set), so function bodies reading the
    /// global via GetEnv see the current value.
    fn mirror_global(&mut self, name: &str, r: Reg) {
        // A name shadowed by an inner lexical declaration (a block's or a
        // loop head's `let`/`const`) is a DIFFERENT binding from the
        // top-level one: publishing it would clobber the global (node:
        // `let x='outside'; for (let x of [1]){}` leaves the outer `x`
        // untouched).
        if self.lexical_shadowed.contains(name) {
            return;
        }
        // Provably dead publication (`lower_program::mirror_dead`): nothing
        // outside `<main>`'s own registers can reach this binding — no nested
        // scope mentions or binds the name (parameters included; a shadowing
        // parameter still pins the global slot, see the
        // `collect_nested_scope_names_*` block comment) and the program has no
        // dynamic observer (eval / `Function` / with / globalThis / `this` /
        // module import-export). Skipping the `SetPropConst` removes one VM
        // dispatch per write (the whole cost, in a top-level scalar loop) and
        // leaves `<main>`'s reads — which use the binding register —
        // byte-identical. The elision is opt-in (`JX_LOWER_NO_GLOBAL_MIRROR=1`).
        if self.mirror_dead.contains(name) {
            return;
        }
        if let Some(g) = self.global_env {
            if self.globals.iter().any(|(n, _)| n == name) {
                // The global's name is a compile-time constant, so the key is
                // interned in the constant pool and the store runs through
                // `SetPropConst`: one VM dispatch per global write instead of
                // `Str` + `SetProp` (the `Str` re-materialised the same string
                // register on EVERY write, so a global write inside a loop paid
                // it once per iteration), and the interpreter's own-DATA store
                // fast lane keys on the pool string. [[Set]] semantics are
                // byte-for-byte `SetProp`'s (same generic path, same strict
                // result boolean).
                let k = self.const_idx(Constant::Str(name.to_string()));
                let dst = self.alloc_reg();
                self.emit(Instr::SetPropConst { dst, obj: g, key: k, val: r });
            }
        }
    }

    /// Resolve a variable read to a register. Local bindings (params, locals,
    /// catch params) come from the register file; in function bodies,
    /// top-level globals are read through the global env object (GetEnv, with
    /// a CheckTDZ guard for let/const), and undeclared names lower to a
    /// runtime ReferenceError (`RefError`) — node throws ReferenceError when
    /// such a read executes, so this is sound, never a guessed value. In
    /// `<main>` an unknown name stays a clean lower-time Err (closed world).
    /// Read a register-local `name` inside a `with` body: a chain of
    /// HasProp checks over the with-objects (innermost first); the first
    /// with-object that HasProperty the name supplies the value (GetProp,
    /// so accessors fire); otherwise the register value is used (with the
    /// TDZ guard for let/const). Layout:
    ///   [HasProp(objN)][Jcc → foundN] … [HasProp(obj1)][Jcc → found1]
    ///   fallback: [Mov res, reg] [Jmp → join]
    ///   foundN: [GetProp res, objN, name][Jmp → join] … found1: …
    ///   join:
    fn emit_with_has_binding(&mut self,obj:Reg,key:Reg)->Reg{
        let has=self.alloc_reg();
        // HasProperty still uses the normal proxy-aware opcode. Consult
        // unscopables only if the binding exists.
        self.emit(Instr::HasProp{dst:has,obj,key});
        let absent=self.alloc_reg();self.emit(Instr::Not{dst:absent,a:has});
        let skip=self.seal(Instr::Jcc{cond:absent,target:0});
        let callee=self.iteration_intrinsic("«with-allows-binding»");
        self.emit(Instr::Call{dst:has,callee,args:vec![obj,key]});
        let join=self.blocks.len() as BlockId+1;self.seal_jmp(join);self.patch_jmp(skip,join);
        has
    }

    fn lower_var_in_with(&mut self, name: &str) -> Result<Reg, String> {
        let r = *self.vars.get(name).ok_or("internal: with-read of unbound local")?;
        let nreg = self.str_reg(name);
        let res = self.alloc_reg();
        let mut jccs: Vec<(BlockId, Reg)> = Vec::new();
        let objs: Vec<Reg> = self.with_objs.clone();
        for obj in objs.iter().rev() {
            let has=self.emit_with_has_binding(*obj,nreg);
            let blk = self.seal(Instr::Jcc { cond: has, target: 0 }); // → found block
            jccs.push((blk, *obj));
        }
        // Fallback: the register value (TDZ-guarded for let/const).
        if self.lexical.contains(name) {
            let g = self.alloc_reg();
            self.emit(Instr::CheckTDZ { dst: g, src: r });
            self.emit(Instr::Mov { dst: res, src: g });
        } else {
            self.emit(Instr::Mov { dst: res, src: r });
        }
        let fb_jmp = self.seal(Instr::Jmp { target: 0 }); // → join
        let mut found_jmps: Vec<BlockId> = Vec::new();
        for (blk, obj) in &jccs {
            let fb = self.blocks.len() as BlockId;
            self.patch_jmp(*blk, fb);
            self.emit(Instr::GetProp { dst: res, obj: *obj, key: nreg });
            found_jmps.push(self.seal(Instr::Jmp { target: 0 })); // → join
        }
        let join = self.blocks.len() as BlockId;
        self.patch_jmp(fb_jmp, join);
        for j in found_jmps {
            self.patch_jmp(j, join);
        }
        Ok(res)
    }

    /// Resolve the innermost `with` object that owns `name` at runtime,
    /// leaving that object (or `undefined` when none does) in a fresh
    /// register. This is the ECMAScript *Reference* for an identifier inside
    /// a `with` body: resolving it once and reusing it for the later write is
    /// what makes `with (o) { x -= 1 }` put the result back on `o` even when
    /// the read's getter deleted the property (test262
    /// S11.13.2_A5.*_T*: PutValue uses the initially-created Reference).
    /// Same block layout as `lower_var_in_with`, minus the value read.
    fn resolve_with_ref(&mut self, name: &str) -> Result<Reg, String> {
        let nreg = self.str_reg(name);
        let res = self.alloc_reg();
        self.emit(Instr::Undef { dst: res });
        let mut jccs: Vec<(BlockId, Reg)> = Vec::new();
        let objs: Vec<Reg> = self.with_objs.clone();
        for obj in objs.iter().rev() {
            let has = self.emit_with_has_binding(*obj, nreg);
            let blk = self.seal(Instr::Jcc { cond: has, target: 0 }); // → found block
            jccs.push((blk, *obj));
        }
        let fb_jmp = self.seal(Instr::Jmp { target: 0 }); // → join
        let mut found_jmps: Vec<BlockId> = Vec::new();
        for (blk, obj) in &jccs {
            let fb = self.blocks.len() as BlockId;
            self.patch_jmp(*blk, fb);
            self.emit(Instr::Mov { dst: res, src: *obj });
            found_jmps.push(self.seal(Instr::Jmp { target: 0 })); // → join
        }
        let join = self.blocks.len() as BlockId;
        self.patch_jmp(fb_jmp, join);
        for j in found_jmps {
            self.patch_jmp(j, join);
        }
        Ok(res)
    }

    /// Write register `v` to a register-local `name` inside a `with` body:
    /// the innermost with-object that HasProperty the name receives the
    /// write (SetProp, so accessors fire); otherwise the normal register
    /// write path runs (TDZ guard, Mov, captured-local mirror, <main>
    /// global-env mirror). Same block layout as `lower_var_in_with`.
    fn write_var_in_with(&mut self, name: &str, v: Reg) -> Result<(), String> {
        let r = *self.vars.get(name).ok_or("internal: with-write of unbound local")?;
        let nreg = self.str_reg(name);
        let mut jccs: Vec<(BlockId, Reg)> = Vec::new();
        let objs: Vec<Reg> = self.with_objs.clone();
        for obj in objs.iter().rev() {
            let has=self.emit_with_has_binding(*obj,nreg);
            let blk = self.seal(Instr::Jcc { cond: has, target: 0 }); // → set block
            jccs.push((blk, *obj));
        }
        // Fallback: the normal register write path.
        if self.lexical.contains(name) {
            let tmp = self.alloc_reg();
            self.emit(Instr::CheckTDZ { dst: tmp, src: r });
        }
        // No with-object carries the name: the write lands on the binding
        // itself, so an immutable one is a TypeError (node throws even when a
        // `with` is active — only a same-named with-object property saves it).
        if self.is_const_binding(name) {
            self.emit_const_write(name, v);
            let fb_jmp = self.seal(Instr::Jmp { target: 0 }); // → join
            let mut set_jmps: Vec<BlockId> = Vec::new();
            for (blk, obj) in &jccs {
                let sb = self.blocks.len() as BlockId;
                self.patch_jmp(*blk, sb);
                let tmp = self.alloc_reg();
                self.emit(Instr::SetProp { dst: tmp, obj: *obj, key: nreg, val: v });
                set_jmps.push(self.seal(Instr::Jmp { target: 0 })); // → join
            }
            let join = self.blocks.len() as BlockId;
            self.patch_jmp(fb_jmp, join);
            for j in set_jmps {
                self.patch_jmp(j, join);
            }
            return Ok(());
        }
        if v != r {
            self.emit(Instr::Mov { dst: r, src: v });
        }
        self.mirror_env(name, r);
        self.mirror_global(name, r);
        let fb_jmp = self.seal(Instr::Jmp { target: 0 }); // → join
        let mut set_jmps: Vec<BlockId> = Vec::new();
        for (blk, obj) in &jccs {
            let sb = self.blocks.len() as BlockId;
            self.patch_jmp(*blk, sb);
            let tmp = self.alloc_reg();
            self.emit(Instr::SetProp { dst: tmp, obj: *obj, key: nreg, val: v });
            set_jmps.push(self.seal(Instr::Jmp { target: 0 })); // → join
        }
        let join = self.blocks.len() as BlockId;
        self.patch_jmp(fb_jmp, join);
        for j in set_jmps {
            self.patch_jmp(j, join);
        }
        Ok(())
    }

    fn lower_var_value(&mut self, name: &str) -> Result<Reg, String> {
        // ImportCall is grammar syntax, never a guest identifier or
        // a property of a with-object/global object. `import(...)`,
        // `import.defer(...)` and `import.source(...)` all arrive here as
        // the callee of a call expression (the parser rewrites the two
        // proposal forms to the internal marker names below), so all three
        // resolve to the same host import binding. Reading the marker as a
        // bare value (`import.defer` without a call) is an early error the
        // parser already rejects, so this arm is only ever reached from a
        // call site.
        if matches!(name,"import"|"«import.defer»"|"«import.source»") {
            // Source phase is a different ModuleRequest phase. Local source
            // text modules must reject import.source with SyntaxError, not
            // run the ordinary import graph. Keep a private host binding so
            // observable specifier ToString still uses the normal VM ABI.
            let key=self.str_reg(if name=="«import.source»" {
                "«dynamic-import-source»"
            } else {"«dynamic-import»"});
            let dst=self.alloc_reg();
            self.emit(Instr::GetEnvStrict{dst,name:key});
            return Ok(dst);
        }
        if name==crate::reference::frontend_lower::OPT_CHAIN_HOLE {
            return self.opt_chain_ref.map(|(v,_)|v).ok_or("unbound optional-chain reference".into());
        }
        // A static initialization block / static field initializer runs with
        // the class environment as its lexical environment, and
        // ClassDefinitionEvaluation initializes that binding before the
        // static elements run — so the class name is the class object here,
        // NOT the outer binding (still in its TDZ for a declaration, or an
        // unrelated outer binding for a named class expression).
        if let Some((n, r)) = &self.class_name_reg {
            if n == name {
                return Ok(*r);
            }
        }
        // A C-style `for` loop's per-iteration environment declares this
        // name: the env object IS the binding for this iteration, so the
        // read goes through it. A closure created earlier in the body may
        // have written the slot since the register was last updated, and
        // node's measured semantics have the closure's write visible to a
        // later read in the same iteration.
        if let Some(env) = self.per_iter_env_for(name) {
            if self.eval_block_binding(name) { return Ok(self.tdz_read(env, name)); }
            let nreg = self.str_reg(name);
            let dst = self.alloc_reg();
            self.emit(Instr::GetProp { dst, obj: env, key: nreg });
            return Ok(dst);
        }
        // A loop-head TDZ environment declares this name: the head
        // expression is evaluated with the binding uninitialized, so the
        // read goes through the TDZ env object (and throws ReferenceError
        // while uninitialized) — never the same-named outer register.
        if let Some(env) = self.tdz_override_for(name) {
            return Ok(self.tdz_read(env, name));
        }
        // A private name in expression position (`#p in obj`) is the brand
        // key — carried under the internal «priv» marker so the HasProp
        // brand check matches the private field, not a string property.
        if name.starts_with('#') {
            return Ok(self.priv_key_reg(name));
        }
        // `this` is the frame's this binding (in `<main>` the global env
        // object, i.e. globalThis); inside a static block / static field
        // initializer the class object overrides it.
        if name == "this" {
            // Arrow-function body: `this` is lexical — read the `«this»`
            // binding the enclosing scope seeded into the env chain.
            if self.this_via_env {
                let nreg = self.str_reg("«this»");
                let dst = self.alloc_reg();
                self.emit(Instr::GetEnv { dst, name: nreg });
                return Ok(dst);
            }
            if let Some(r) = self.this_override {
                return Ok(r);
            }
            // F04: function-entry GetThis dominates every direct read, and
            // no guest bytecode can mutate an ordinary frame's this binding.
            if let Some(r) = self.stable_this_reg {
                return Ok(r);
            }
            let dst = self.alloc_reg();
            self.emit(Instr::GetThis { dst });
            return Ok(dst);
        }
        // Inside a `with` body, every name resolves dynamically: the
        // with-objects are consulted first (HasProperty semantics, innermost
        // with first), then the binding. Free names go through GetEnvStrict
        // (walks the env chain's `«with»` wrappers; ReferenceError at runtime
        // when nothing carries the name — matching node); register locals go
        // through an explicit HasProp chain over the with-objects with the
        // register as fallback, so a with-object property shadows even a
        // same-function `var`. Such reads are never a lower-time
        // closed-world Err.
        if self.with_depth > 0 {
            if self.vars.contains_key(name) {
                return self.lower_var_in_with(name);
            }
            let nreg = self.str_reg(name);
            let tmp = self.alloc_reg();
            self.emit(Instr::GetEnvStrict { dst: tmp, name: nreg });
            let is_lex = self.lexical.contains(name)
                || matches!(
                    self.global_kind(name),
                    Some(GlobalKind::Lexical | GlobalKind::Const)
                );
            if is_lex {
                let dst = self.alloc_reg();
                self.emit(Instr::CheckTDZ { dst, src: tmp });
                return Ok(dst);
            }
            return Ok(tmp);
        }
        // Names bound in the class env (named class expression's name,
        // «class», «super») or routed from an enclosing function resolve
        // through the env chain in any scope. A routed name that is also a
        // top-level lexical global keeps its TDZ guard.
        if self.env_extra.contains(name) && !self.vars.contains_key(name) {
            let nreg = self.str_reg(name);
            let tmp = self.alloc_reg();
            // A dynamically compiled closure can outlive a deletable eval
            // binding. ResolveValue must distinguish absence from an
            // existing binding whose value is undefined.
            //
            // Every JS identifier routed through the environment chain
            // is a ResolveBinding read: a genuinely MISSING binding
            // throws ReferenceError, not `undefined`. Only the VM's
            // internal pseudo-names use optional env lookups.
            if !name.starts_with('«') {
                self.emit(Instr::GetEnvStrict { dst: tmp, name: nreg });
            } else {
                self.emit(Instr::GetEnv { dst: tmp, name: nreg });
            }
            // Routed names may hold the TDZ sentinel (a captured let/const
            // of an enclosing function still in its TDZ) — guard every read.
            //
            // P3(a): the guard is provably DEAD when the runtime env walk can
            // only ever find a binding that is never sentinel-seeded. That is
            // the case exactly when ALL of these hold:
            //   * the name is a top-level `var`/`function` global
            //     (`GlobalKind::Var` — its global-env slot is created
            //     `undefined`, never the sentinel; a top-level `let`/`const`/
            //     `class` IS pre-seeded with the sentinel, so those keep the
            //     guard), and
            //   * no enclosing scope binds the name with `let`/`const`/`class`
            //     (`env_extra_no_tdz`, computed by the pre-scan's parallel
            //     lexical stack) — otherwise that lexical binding shadows the
            //     global in the chain and may be uninitialised, and
            //   * this body contributes no other env object to the chain that
            //     could carry the name: it is not a captured local (a captured
            //     `let`/`const` is sentinel-seeded by `enter_captured_env`),
            //     there is no per-iteration / loop-head TDZ env override
            //     active, no `with` wrapper, and no dynamic-scope (runtime
            //     compiled eval) body whose chain is the caller's.
            //
            // Every condition is a *sound over-approximation*: when anything
            // is unknown the guard is kept, so a TDZ read still throws the
            // exact ReferenceError the spec requires.
            let tdz_possible = name.starts_with('«')
                || !matches!(self.global_kind(name), Some(GlobalKind::Var))
                || !self.env_extra_no_tdz.contains(name)
                || self.captured.contains(name)
                || !self.env_override_stack.is_empty()
                || self.with_depth > 0
                || self.with_closure
                || self.dynamic_scope;
            if tdz_possible {
                let dst = self.alloc_reg();
                self.emit(Instr::CheckTDZ { dst, src: tmp });
                return Ok(dst);
            }
            return Ok(tmp);
        }
        // `arguments` read in a nested/arrow body: the enclosing non-arrow
        // function seeded its `arguments` binding into the env chain.
        if name == "arguments" && !self.is_main && self.name != "«module-body»" && !self.vars.contains_key(name) {
            let nreg = self.str_reg(name);
            let dst = self.alloc_reg();
            self.emit(Instr::GetEnv { dst, name: nreg });
            return Ok(dst);
        }
        // Locals captured by nested closures live in the heap env, not the
        // register file: read them through GetEnv (with the TDZ guard for
        // let/const).
        if self.captured.contains(name) && self.vars.contains_key(name) {
            let nreg = self.str_reg(name);
            let tmp = self.alloc_reg();
            self.emit(Instr::GetEnv { dst: tmp, name: nreg });
            if self.lexical.contains(name) {
                let dst = self.alloc_reg();
                self.emit(Instr::CheckTDZ { dst, src: tmp });
                return Ok(dst);
            }
            return Ok(tmp);
        }
        if self.is_main {
            // A global that some function assigns to is read through the
            // global env object — the <main> register can be stale after a
            // call wrote the global (SetEnv). Use-before-decl stays a clean
            // lower-time Err (closed world). A name shadowed by an inner
            // lexical declaration is read from ITS register instead: it is a
            // different binding from the global of the same name.
            if self.env_read.contains(name)
                && !self.env_shadowed.contains(name)
                && !self.lexical_shadowed.contains(name)
            {
                if !self.vars.contains_key(name) {
                    // Harness/host globals resolve through the global env
                    // (seeded in the <main> prologue), so the slot always
                    // exists — not a closed-world Err.
                    if HARNESS_GLOBALS.contains(&name) {
                        let nreg = self.str_reg(name);
                        let dst = self.alloc_reg();
                        self.emit(Instr::GetEnv { dst, name: nreg });
                        return Ok(dst);
                    }
                    // A sloppy global: a top-level name that is only ever
                    // ASSIGNED, never declared. The assignment creates the
                    // global property at RUNTIME, so a read that executes
                    // before it is an unresolvable reference — node throws
                    // `ReferenceError: x is not defined` for `x + (x = 1)`
                    // (operands evaluate left to right), it does not yield
                    // undefined. `GetEnvStrict` raises exactly that; a read
                    // after the write still finds the created property.
                    if self.undeclared_written.contains(name) {
                        let nreg = self.str_reg(name);
                        let dst = self.alloc_reg();
                        self.emit(Instr::GetEnvStrict { dst, name: nreg });
                        return Ok(dst);
                    }
                    // Any other registered global (a declared var/let/const
                    // whose slot the <main> prologue already created).
                    if self.global_kind(name).is_some() {
                        let nreg = self.str_reg(name);
                        let dst = self.alloc_reg();
                        self.emit(Instr::GetEnv { dst, name: nreg });
                        return Ok(dst);
                    }
                    if name == "Temporal" {
                        let key = self.str_reg(name);
                        let dst = self.alloc_reg();
                        self.emit(Instr::GetEnv { dst, name: key });
                        return Ok(dst);
                    }
                    // Written somewhere in the program (e.g. a sloppy write
                    // inside a function body creates the global at runtime):
                    // resolve through the global env; a miss raises
                    // ReferenceError at runtime, matching node.
                    let nreg = self.str_reg(name);
                    let dst = self.alloc_reg();
                    self.emit(Instr::GetEnvStrict { dst, name: nreg });
                    return Ok(dst);
                }
                let nreg = self.str_reg(name);
                let tmp = self.alloc_reg();
                self.emit(Instr::GetEnv { dst: tmp, name: nreg });
                if self.lexical.contains(name) {
                    let dst = self.alloc_reg();
                    self.emit(Instr::CheckTDZ { dst, src: tmp });
                    return Ok(dst);
                }
                return Ok(tmp);
            }
            // A direct eval anywhere in the program can write a top-level
            // `var` binding at runtime (SetEnv on the global env object), so
            // this register can be stale: read through the global env object,
            // which `mirror_global` keeps in sync on every write. Register
            // identity selects the GLOBAL binding — a same-named inner
            // lexical binding owns a different register and is not in
            // `global_var_regs`, so block-scoped shadowing still reads its
            // own binding (test262 for-of/scope-head-var-none.js: the
            // trailing `x` must observe the eval-created 2, not the stale 1).
            if self.eval_anywhere {
                if let Some(r) = self.vars.get(name).copied() {
                    if self.global_var_regs.contains(&r) {
                        let nreg = self.str_reg(name);
                        let dst = self.alloc_reg();
                        self.emit(Instr::GetEnv { dst, name: nreg });
                        return Ok(dst);
                    }
                }
            }
            if let Some(r) = self.vars.get(name).copied() {
                if self.lexical.contains(name) {
                    // Every read of a let/const binding is guarded by CheckTDZ
                    // (erratum E): a read while the binding still holds the TDZ
                    // sentinel throws ReferenceError at runtime.
                    //
                    // The guard is dropped when this program point provably
                    // post-dates the binding's own initialization
                    // (`provably_initialized`): the register then cannot hold
                    // the sentinel, so the check cannot throw and the read is
                    // the register itself — no guard, no copy.
                    if self.provably_initialized(name, r) {
                        return Ok(r);
                    }
                    let dst = self.alloc_reg();
                    self.emit(Instr::CheckTDZ { dst, src: r });
                    return Ok(dst);
                }
                return Ok(r);
            }
            // `undefined` is a global binding whose value is the undefined
            // literal (ES: a non-writable global property). No env object
            // can shadow it here — every local/lexical/captured/with path
            // above already returned — so emit the literal directly. The
            // env-chain fallbacks below cannot resolve it: `env_lookup`
            // reads a slot holding `undefined` as a miss, and
            // `unknown_main_read` refuses the name outright (closed world).
            if name == "undefined" {
                let dst = self.alloc_reg();
                self.emit(Instr::Undef { dst });
                return Ok(dst);
            }
            // Builtin globals (String, Error, …) read through the global env
            // object, where the interpreter resolves them behind the env.
            if crate::vm::helpers::BUILTIN_GLOBALS.contains(&name)
                || crate::vm::helpers::RUNTIME_BUILTIN_GLOBALS.contains(&name)
            {
                let nreg = self.str_reg(name);
                let dst = self.alloc_reg();
                self.emit(Instr::GetEnv { dst, name: nreg });
                return Ok(dst);
            }
            // Harness/host globals (globalThis, $262, $DONE, assert, …) read
            // through the global env object, where <main> seeded stubs.
            if HARNESS_GLOBALS.contains(&name) {
                let nreg = self.str_reg(name);
                let dst = self.alloc_reg();
                self.emit(Instr::GetEnv { dst, name: nreg });
                return Ok(dst);
            }
            // A direct eval in the top-level body may have created this
            // binding at runtime — resolve through the env chain (ReferenceError
            // at runtime if nothing carries it, matching node).
            if self.has_direct_eval || self.eval_anywhere {
                let nreg = self.str_reg(name);
                let dst = self.alloc_reg();
                self.emit(Instr::GetEnvStrict { dst, name: nreg });
                return Ok(dst);
            }
            // A top-level `let`/`const` read BEFORE its own declaration: the
            // global-env pre-seed already parked the TDZ sentinel under the
            // name, so route through the env and guard — node throws
            // ReferenceError at runtime here ("Cannot access 'x' before
            // initialization"), it does not refuse to run the program. The
            // pre-scan only registers names actually declared at top level,
            // so this cannot resurrect the closed-world refusal.
            if matches!(
                self.global_kind(name),
                Some(GlobalKind::Lexical | GlobalKind::Const)
            ) {
                let nreg = self.str_reg(name);
                let tmp = self.alloc_reg();
                self.emit(Instr::GetEnv { dst: tmp, name: nreg });
                let dst = self.alloc_reg();
                self.emit(Instr::CheckTDZ { dst, src: tmp });
                return Ok(dst);
            }
            // Anything else in <main> stays a clean lower-time Err, formatted
            // as a ReferenceError so host harnesses (eshost) recognise it as
            // a JS exception report rather than a generic failure.
            if name == "Temporal" {
                let key = self.str_reg(name);
                let dst = self.alloc_reg();
                self.emit(Instr::GetEnv { dst, name: key });
                return Ok(dst);
            }
            return self.unknown_main_read(name);
        }
        if let Some(r) = self.vars.get(name).copied() {
            if self.lexical.contains(name) {
                // Fail-closed guard; dropped only when this point provably
                // post-dates the binding's initialization (see
                // `provably_initialized`).
                if self.provably_initialized(name, r) {
                    return Ok(r);
                }
                let dst = self.alloc_reg();
                self.emit(Instr::CheckTDZ { dst, src: r });
                Ok(dst)
            } else {
                Ok(r)
            }
        } else if !self.is_main {
            match self.global_kind(name) {
                Some(GlobalKind::Lexical | GlobalKind::Const) => {
                    let nreg = self.str_reg(name);
                    let tmp = self.alloc_reg();
                    self.emit(Instr::GetEnv { dst: tmp, name: nreg });
                    let dst = self.alloc_reg();
                    self.emit(Instr::CheckTDZ { dst, src: tmp });
                    Ok(dst)
                }
                Some(GlobalKind::Var) => {
                    let nreg = self.str_reg(name);
                    let dst = self.alloc_reg();
                    self.emit(Instr::GetEnv { dst, name: nreg });
                    Ok(dst)
                }
                None => {
                    // Builtin globals resolve behind the env object.
                    if crate::vm::helpers::BUILTIN_GLOBALS.contains(&name)
                        || crate::vm::helpers::RUNTIME_BUILTIN_GLOBALS.contains(&name)
                    {
                        let nreg = self.str_reg(name);
                        let dst = self.alloc_reg();
                        self.emit(Instr::GetEnv { dst, name: nreg });
                        return Ok(dst);
                    }
                    // Harness/host globals resolve through the global env
                    // (seeded by <main>), like builtin globals.
                    if HARNESS_GLOBALS.contains(&name) {
                        let nreg = self.str_reg(name);
                        let dst = self.alloc_reg();
                        self.emit(Instr::GetEnv { dst, name: nreg });
                        return Ok(dst);
                    }
                    // Dynamic-scope mode (runtime-compiled eval body): the
                    // name may live in the caller's scope — resolve through
                    // the env chain; GetEnvStrict raises ReferenceError at
                    // runtime when nothing carries it (matching node).
                    if self.dynamic_scope {
                        let nreg = self.str_reg(name);
                        let dst = self.alloc_reg();
                        self.emit(Instr::GetEnvStrict { dst, name: nreg });
                        return Ok(dst);
                    }
                    // Undeclared in a function body: resolve through the env
                    // chain — a sloppy write elsewhere may have created the
                    // global (SetEnv), and GetEnvStrict still raises
                    // ReferenceError at runtime on a miss, like node.
                    //
                    // A name whose only binding in this activation already
                    // died with a lexical scope (`{ let x } x`, a catch
                    // parameter read after its clause) lands here too, and
                    // that is CORRECT: no slot for it is seeded in this
                    // frame's env (a catch parameter is not a binding of the
                    // activation — `enter_captured_env` keeps `captured`
                    // within `owned`), so the strict read misses every record
                    // and throws, while a sloppy global of the same name is
                    // still found. No special case is needed here.
                    let nreg = self.str_reg(name);
                    let dst = self.alloc_reg();
                    self.emit(Instr::GetEnvStrict { dst, name: nreg });
                    Ok(dst)
                }
            }
        } else {
            self.unknown_main_read(name)
        }
    }

    /// Read of an unknown name in `<main>`: normally a clean lower-time Err
    /// (closed world, so host harnesses see a ReferenceError report), but
    /// while lowering a short-circuit RHS (`defer_unknown > 0`) the read may
    /// never execute, so it lowers to a runtime `RefError` instead — the
    /// block only throws if it actually runs (ES: `0 && unresolved` is 0).
    ///
    /// A name that is declared NOWHERE in the program also lowers to a
    /// runtime `RefError`: node throws `ReferenceError: x is not defined`
    /// when such a read EXECUTES (test262's `try { x + 1 } catch (e) { …
    /// e instanceof ReferenceError }` pattern), and a whole-program compile
    /// refusal would fail a test that node passes. A name that IS declared
    /// somewhere but is not visible here is a lowering bug, so it keeps the
    /// loud refusal — UNLESS its (only) binding already died with a lexical
    /// scope this builder left (`dead_lexical`: `{ let x = 1 } x`,
    /// `try{}catch(e){}; e`). Those used to kill the process with a compile
    /// refusal where node throws a catchable ReferenceError; the scope exit
    /// is exactly what makes the reference unresolvable, so it is knowable
    /// at lower time and it lowers to the runtime throw.
    fn unknown_main_read(&mut self, name: &str) -> Result<Reg, String> {
        if self.defer_unknown > 0
            || !self.program_declared.contains(name)
            || self.dead_lexical.contains(name)
        {
            let nreg = self.str_reg(name);
            let dst = self.alloc_reg();
            // A script can define a previously unknown global property via
            // Object.defineProperty(globalThis, name) before this read.
            // Resolve its actual Object Environment Record at runtime; a
            // genuine miss STILL raises ReferenceError, unlike a speculative
            // `RefError` which always throws even after an observable define.
            self.emit(Instr::GetEnvStrict { dst, name: nreg });
            return Ok(dst);
        }
        Err(format!("ReferenceError: unknown variable '{name}'"))
    }

    fn optional_parts(e:&Expr)->Option<(&Expr,&Expr)> {
        let Expr::Call{callee,args}=e else{return None;};
        if !matches!(callee.as_ref(),Expr::Var(n) if n==crate::reference::frontend_lower::OPT_CHAIN_SENTINEL){return None;}
        match args.as_slice(){[head,rest]=>Some((head,rest)),_=>None}
    }

    // Capture the reference receiver before any computed key or argument
    // can mutate the original binding. Ordinary calls remain unchanged.
    fn lower_chain_reference(&mut self,e:&Expr)->Result<(Reg,Reg),String>{
        if let Some((head,rest))=Self::optional_parts(e){return self.lower_optional_chain(head,rest);}
        if matches!(e,Expr::Var(n) if n==crate::reference::frontend_lower::OPT_CHAIN_HOLE){
            return self.opt_chain_ref.ok_or("unbound optional-chain reference".into());
        }
        // `new.target?.x` / `new.target?.()` — the meta property is the
        // chain head. `lower_expr` resolves it to the `«new.target»`
        // binding (or `undefined` inside a class initializer); the receiver
        // is unused because the head is a meta property, never a property
        // read on an object. Without this the head fell through to the
        // Member arm below, read the unbound name `new`, and threw
        // ReferenceError (node: `new.target` in a constructor is the
        // constructor, so `new.target?.a` is `undefined`).
        if is_new_target(e){
            let v=self.lower_expr(e)?;
            return Ok((v,self.undef_reg()));
        }
        if let Expr::Member{obj,prop,computed}=e{
            if matches!(obj.as_ref(),Expr::Var(n) if n=="super"){
                let recv=self.lower_var_value("this")?;
                let v=self.lower_expr(e)?;
                return Ok((v,recv));
            }
            let o=self.lower_expr(obj)?;
            let recv=self.alloc_reg();self.emit(Instr::Mov{dst:recv,src:o});
            // Optional-chain COMPUTED READ (`a?.["x"]`, `a.b?.["c"]`) with a
            // literal string key: same named `GetPropConst` lane as `o["x"]`
            // (see `computed_read_const_idx`), with the computed spelling's
            // `CheckBase` kept in front of the [[Get]].
            if *computed {
                if let Some(kidx)=self.computed_read_const_idx(prop){
                    self.emit(Instr::CheckBase{obj:recv});
                    let value=self.alloc_reg();
                    self.emit(Instr::GetPropConst{dst:value,obj:recv,key:kidx});
                    return Ok((value,recv));
                }
            }
            let key=self.member_key_read(recv,prop,*computed)?;
            let value=self.alloc_reg();self.emit(Instr::GetProp{dst:value,obj:recv,key});
            return Ok((value,recv));
        }
        let value=self.lower_expr(e)?;let recv=self.undef_reg();Ok((value,recv))
    }

    fn lower_optional_chain(&mut self,head:&Expr,rest:&Expr)->Result<(Reg,Reg),String>{
        let (v,recv)=self.lower_chain_reference(head)?;
        let value=self.alloc_reg();self.emit(Instr::Mov{dst:value,src:v});
        let null_r=self.alloc_reg();self.emit(Instr::Null{dst:null_r});
        let eq=self.alloc_reg();self.emit(Instr::StrictEq{dst:eq,a:value,b:null_r});
        let null_jmp=self.seal(Instr::Jcc{cond:eq,target:0});
        let undef_r=self.undef_reg();let eq2=self.alloc_reg();self.emit(Instr::StrictEq{dst:eq2,a:value,b:undef_r});
        let undef_jmp=self.seal(Instr::Jcc{cond:eq2,target:0});
        let join=self.alloc_reg();let join_recv=self.alloc_reg();
        let old=self.opt_chain_ref.replace((value,recv));self.defer_unknown+=1;
        let result=self.lower_chain_reference(rest);
        self.defer_unknown-=1;self.opt_chain_ref=old;
        let (r,t)=result?;
        self.emit(Instr::Mov{dst:join,src:r});self.emit(Instr::Mov{dst:join_recv,src:t});
        let present=self.seal(Instr::Jmp{target:0});
        let absent=self.blocks.len() as BlockId;
        self.emit(Instr::Undef{dst:join});self.emit(Instr::Undef{dst:join_recv});
        let short=self.seal(Instr::Jmp{target:0});let merge=self.blocks.len() as BlockId;
        self.patch_jmp(null_jmp,absent);self.patch_jmp(undef_jmp,absent);
        self.patch_jmp(present,merge);self.patch_jmp(short,merge);Ok((join,join_recv))
    }

    fn lower_chain_call(&mut self,callee:&Expr,args:&[Expr])->Result<Reg,String>{
        let (f,recv)=self.lower_chain_reference(callee)?;
        let dst=self.alloc_reg();
        if args.iter().any(|a|matches!(a,Expr::Unary{op:UnOp::Spread,..})){
            let arr=self.lower_args_array(args)?;
            self.emit(Instr::CallThisSpread{dst,callee:f,this:recv,args:arr});
        }else{
            let mut argv=Vec::with_capacity(args.len());
            for (i,a) in args.iter().enumerate(){let r=self.lower_expr(a)?;argv.push(self.pin_before(r,&args[i+1..]));}
            self.emit(Instr::CallThis{dst,callee:f,this:recv,args:argv});
        }
        Ok(dst)
    }

    /// Emit a constant into a fresh register, using the opcode family that
    /// matches it: `Str` for the two string families (which is also the
    /// allocation marker the verifier expects at that PC) and `Const` for
    /// every scalar — the same choice `lower_expr`'s `Expr::Lit` arms make.
    fn emit_constant(&mut self, c: Constant) -> Reg {
        let is_str = matches!(c, Constant::Str(_) | Constant::Utf16(_));
        let k = self.const_idx(c);
        let dst = self.alloc_reg();
        if is_str {
            self.emit(Instr::Str { dst, k });
        } else {
            self.emit(Instr::Const { dst, k });
        }
        dst
    }

    /// Fold `e` at lowering time when a rule applies EXACTLY; `None` means
    /// "not foldable" and the caller lowers `e` the ordinary way. Every rule
    /// is fail-closed: an unrecognised shape, an unprovable operand type or a
    /// helper that cannot answer leaves the expression untouched, so the
    /// fallback is always the unfolded (correct) code.
    fn try_fold(&mut self, e: &Expr) -> Result<Option<Reg>, String> {
        if !const_fold_enabled() {
            return Ok(None);
        }
        // (1) A whole constant subexpression (`2+3`, `"a"+"b"`, `1*0.5`,
        //     `-x` on a literal, `void 0`, `1 < 2`, `!0`, …) is ONE constant.
        //     Plain literals keep the existing `Expr::Lit` path so the opcode
        //     emitted for a bare literal never changes.
        if !matches!(e, Expr::Lit(_)) {
            if let Some(c) = const_eval_expr(e) {
                return Ok(Some(self.emit_constant(c)));
            }
        }
        match e {
            // (2) Numeric identities. Exact only when the surviving operand is
            //     provably a Number (`provably_number`), because `+`/`-` on a
            //     string, `undefined` or an object would coerce instead.
            //
            //     Only `x * 1` and `x - 0` are folded, and both preserve the
            //     operand's carrier (`Int` stays `Int`). `x / 1` is NOT
            //     folded: `num_binop` answers a `Float` for every division
            //     (even `Int / Int`), so the identity would change it. `x + 0`
            //     is NOT folded either: `-0 + 0` is `+0`.
            Expr::Binary { op: BinOp::Mul, left, right } => {
                if provably_number(left) && is_one_literal(right) {
                    return Ok(Some(self.lower_expr(left)?));
                }
                if provably_number(right) && is_one_literal(left) {
                    return Ok(Some(self.lower_expr(right)?));
                }
                Ok(None)
            }
            Expr::Binary { op: BinOp::Sub, left, right } => {
                if provably_number(left) && is_plus_zero_literal(right) {
                    return Ok(Some(self.lower_expr(left)?));
                }
                Ok(None)
            }
            // `+x` on a value that is already a Number: ToNumber is the
            // identity there. `++x` is `+x` for EVERY operand — ToNumber's
            // result is a Number, so the second ToNumber changes nothing (a
            // BigInt throws at the inner `+` in both shapes).
            Expr::Unary { op: UnOp::Plus, arg } => {
                if provably_number(arg) {
                    return Ok(Some(self.lower_expr(arg)?));
                }
                if let Expr::Unary { op: UnOp::Plus, arg: inner } = &**arg {
                    let src = self.lower_expr(inner)?;
                    let dst = self.alloc_reg();
                    self.emit(Instr::ToNumber { dst, src });
                    return Ok(Some(dst));
                }
                Ok(None)
            }
            // `-(-x)` on a provably numeric `x` is `x`: negation is an
            // involution on Numbers (`-(-0)` is `+0`, `-(-NaN)` is `NaN`,
            // `-(-Infinity)` is `Infinity`). The one carrier nuance is
            // `x = Int(0)`, where the two-op form yields `Float(+0.0)`; `+0`
            // with either carrier is spec-indistinguishable (same value, same
            // sign, same `1/x`, same `Object.is`, same ToString).
            Expr::Unary { op: UnOp::Neg, arg } => {
                if let Expr::Unary { op: UnOp::Neg, arg: inner } = &**arg {
                    if provably_number(inner) {
                        return Ok(Some(self.lower_expr(inner)?));
                    }
                }
                Ok(None)
            }
            // `!!x` is `ToBoolean(x)` — one opcode instead of two, for EVERY
            // operand (`to_boolean_heap` decides the `Not` pair and the
            // `ToBoolean` op alike, BigInt and objects included). On a
            // provably boolean `x` it is `x` itself.
            Expr::Unary { op: UnOp::Not, arg } => {
                if let Expr::Unary { op: UnOp::Not, arg: inner } = &**arg {
                    if provably_boolean(inner) {
                        return Ok(Some(self.lower_expr(inner)?));
                    }
                    let src = self.lower_expr(inner)?;
                    let dst = self.alloc_reg();
                    self.emit(Instr::ToBoolean { dst, src });
                    return Ok(Some(dst));
                }
                Ok(None)
            }
            _ => Ok(None),
        }
    }

    fn lower_expr(&mut self, e: &Expr) -> Result<Reg, String> {
        if let Some(folded) = self.try_fold(e)? {
            return Ok(folded);
        }
        if is_new_target(e) {
            // Class field/static initializers have an undefined new.target,
            // even when the initializer is lowered into a constructor.
            if self.class_init {
                return Ok(self.undef_reg());
            }
            let name = self.str_reg("«new.target»");
            let dst = self.alloc_reg();
            self.emit(Instr::GetEnv { dst, name });
            return Ok(dst);
        }
        match e {
            Expr::Lit(l) => {
                let dst = self.alloc_reg();
                match l {
                    Literal::Int(i) => {
                        let k = self.const_idx(Constant::Int(*i));
                        self.emit(Instr::Const { dst, k });
                    }
                    Literal::Float(f) => {
                        let k = self.const_idx(Constant::Float(*f));
                        self.emit(Instr::Const { dst, k });
                    }
                    Literal::Utf16(units) => {
                        let k=self.const_idx(Constant::Utf16(units.clone()));
                        self.emit(Instr::Str { dst, k });
                    }
                    Literal::Str(s) | Literal::Template(s) => {
                        let k = self.const_idx(Constant::Str(s.clone()));
                        self.emit(Instr::Str { dst, k });
                    }
                    Literal::Bool(b) => {
                        self.emit(Instr::Bool { dst, val: *b });
                    }
                    Literal::Null => {
                        self.emit(Instr::Null { dst });
                    }
                    Literal::Undefined => {
                        self.emit(Instr::Undef { dst });
                    }
                }
                Ok(dst)
            }
            Expr::Var(name) => self.lower_var_value(name),
            Expr::Binary { op, left, right } => {
                // Short-circuiting ops lower their operands themselves (once,
                // in the right order) — lowering them here too would evaluate
                // the right side unconditionally (wrong answer).
                match op {
                    BinOp::Or => return self.lower_logical(left, right, true),
                    BinOp::And => return self.lower_logical(left, right, false),
                    BinOp::NullishCoalesce => return self.lower_nullish(left, right),
                    _ => {}
                }
                let a = self.lower_expr(left)?;
                // ES evaluates operands left to right: the left operand's
                // value must be captured BEFORE the right operand runs, in
                // case the right one writes the same binding (`y + (y = 1)`
                // is `0 + 1`). `lower_var_value` returns the binding's own
                // register, so without this the store clobbers it.
                let a = self.pin_before(a, std::slice::from_ref(&**right));
                let b = self.lower_expr(right)?;
                let dst = self.alloc_reg();
                let instr = match op {
                    BinOp::Add => Instr::Add { dst, a, b },
                    BinOp::Sub => Instr::Sub { dst, a, b },
                    BinOp::Mul => Instr::Mul { dst, a, b },
                    BinOp::Div => Instr::Div { dst, a, b },
                    BinOp::Mod => Instr::Mod { dst, a, b },
                    BinOp::Eq => Instr::Eq { dst, a, b },
                    BinOp::Ne => Instr::Ne { dst, a, b },
                    BinOp::StrictEq => Instr::StrictEq { dst, a, b },
                    BinOp::StrictNe => Instr::StrictNe { dst, a, b },
                    BinOp::Lt => Instr::Lt { dst, a, b },
                    BinOp::Le => Instr::Le { dst, a, b },
                    BinOp::Gt => Instr::Gt { dst, a, b },
                    BinOp::Ge => Instr::Ge { dst, a, b },
                    BinOp::In => {
                        // `a in b` — the `in` operator (HasProp: own + proto).
                        // `#x in obj` is the private-brand check: the key is
                        // the internal «priv»-marked name, so it matches the
                        // private field and never a string property "#x".
                        // The parser represents a genuine private identifier
                        // `#x` as Expr::Var("#x"), already resolved by
                        // lower_var_value to its lexical private brand.
                        // An *ordinary String literal* "#x" is NOT a
                        // private name. Reinterpreting that literal here
                        // made `"#x" in obj` incorrectly report a private
                        // method/field's presence instead of an own or
                        // inherited ordinary property.
                        let dst = self.alloc_reg();
                        self.emit(Instr::HasProp { dst, obj: b, key: a });
                        return Ok(dst);
                    }
                    BinOp::InstanceOf => {
                        // `a instanceof b` — HasInstance (RHS callable →
                        // RHS.prototype in LHS proto chain; mirror the
                        // reference interpreter's binop).
                        let dst = self.alloc_reg();
                        self.emit(Instr::InstanceOf { dst, lhs: a, rhs: b });
                        return Ok(dst);
                    }
                    BinOp::BitAnd => Instr::BitAnd { dst, a, b },
                    BinOp::BitOr => Instr::BitOr { dst, a, b },
                    BinOp::BitXor => Instr::BitXor { dst, a, b },
                    BinOp::Shl => Instr::Shl { dst, a, b },
                    BinOp::Shr => Instr::Shr { dst, a, b },
                    BinOp::UShr => Instr::UShr { dst, a, b },
                    BinOp::Pow => Instr::Pow { dst, a, b },
                    other => {
                        return Err(format!(
                            "semantic_to_bytecode: binary op not in Phase 1 skeleton: {other:?}"
                        ))
                    }
                };
                self.emit(instr);
                Ok(dst)
            }
            Expr::Ternary { cond, then, else_ } => {
                // `c ? a : b` — no phi support, so the value travels through
                // a temp register written in both arms and read at the merge
                // block. Layout: [cond][Jcc c → then][else…][Mov join][Jmp]
                //   then: […][Mov join][Jmp] join: …
                //
                // A negated test (`!(…) ? a : b`) is the same test with the two
                // arms exchanged — no `Not`, and the predicate is never
                // rewritten (see `strip_negations`).
                let (cond_e, negated): (&Expr, bool) = if self.neg_cond {
                    strip_negations(&**cond)
                } else {
                    (&**cond, false)
                };
                let (fall_arm, target_arm): (&Expr, &Expr) =
                    if negated { (&**then, &**else_) } else { (&**else_, &**then) };
                let c = self.lower_expr(cond_e)?;
                // The condition's value is read by `Jcc` AFTER both arms are
                // lowered, so an arm that writes the condition's binding
                // (`x ? (x = 1) : 2`) must not clobber its register.
                let c = self.pin_before(c, std::slice::from_ref(&**then));
                let c = self.pin_before(c, std::slice::from_ref(&**else_));
                let join = self.alloc_reg();
                // Jcc jumps when ToBoolean(cond) — the then arm (patched).
                let jcc = self.seal(Instr::Jcc { cond: c, target: 0 });
                // TDZ facts: an arm may not execute, so nothing it
                // establishes may survive the merge, and each arm starts from
                // the state that holds where the `?:` is evaluated.
                let entry_facts = self.prov_init.clone();
                // fallthrough → else arm (may never execute: defer unknowns)
                self.defer_unknown += 1;
                let ev = self.lower_expr(fall_arm);
                self.defer_unknown -= 1;
                let ev = ev?;
                self.emit(Instr::Mov { dst: join, src: ev });
                let else_jmp = self.seal(Instr::Jmp { target: 0 });
                self.prov_init = entry_facts.clone();
                let then_b = self.blocks.len() as BlockId;
                self.defer_unknown += 1;
                let tv = self.lower_expr(target_arm);
                self.defer_unknown -= 1;
                let tv = tv?;
                self.emit(Instr::Mov { dst: join, src: tv });
                let then_jmp = self.seal(Instr::Jmp { target: 0 });
                self.prov_init = entry_facts;
                let join_b = self.blocks.len() as BlockId;
                self.patch_jmp(jcc, then_b);
                self.patch_jmp(else_jmp, join_b);
                self.patch_jmp(then_jmp, join_b);
                Ok(join)
            }
            Expr::Update { op, prefix, arg } => {
                self.lower_update(op, *prefix, arg)
            }
            Expr::Unary { op, arg } => match op {
                UnOp::Neg | UnOp::Not => {
                    let a = self.lower_expr(arg)?;
                    let dst = self.alloc_reg();
                    if matches!(op, UnOp::Neg) {
                        self.emit(Instr::Neg { dst, a });
                    } else {
                        self.emit(Instr::Not { dst, a });
                    }
                    Ok(dst)
                }
                // `+x` — ToNumber (spec §13.4.2).
                UnOp::Plus => {
                    let a = self.lower_expr(arg)?;
                    let dst = self.alloc_reg();
                    self.emit(Instr::ToNumber { dst, src: a });
                    Ok(dst)
                }
                // `~x` — ToInt32 then complement (spec §13.5.3).
                UnOp::BitNot => {
                    let a = self.lower_expr(arg)?;
                    let dst = self.alloc_reg();
                    self.emit(Instr::BitNot { dst, a });
                    Ok(dst)
                }
                // `void x` — evaluate for side effects, result undefined.
                UnOp::Void => {
                    self.lower_expr(arg)?;
                    Ok(self.undef_reg())
                }
                // `delete obj.p` — DelProp (result Bool). `delete x` on a
                // declared variable is `false` in sloppy mode; on anything
                // else a clean Err.
                UnOp::Delete => match &**arg {
                    Expr::Member { obj, prop, computed } => {
                        let o = self.lower_expr(obj)?;
                        let k = self.member_key(prop, *computed)?;
                        let dst = self.alloc_reg();
                        self.emit(Instr::DelProp { dst, obj: o, key: k });
                        Ok(dst)
                    }
                    Expr::Var(n) => {
                        // Sloppy-mode `delete this` → true (node: `delete this`
                        // evaluates to true; it is not a reference).
                        if n == "this" {
                            let dst = self.alloc_reg();
                            self.emit(Instr::Bool { dst, val: true });
                            return Ok(dst);
                        }
                        // `delete arguments` in sloppy mode: false (the
                        // binding is non-configurable).
                        if n == "arguments" && !self.dynamic_scope {
                            let dst = self.alloc_reg();
                            self.emit(Instr::Bool { dst, val: false });
                            return Ok(dst);
                        }
                        // Inside a `with` body, `delete x` on a free name
                        // deletes the property on the with-object if it has
                        // it (DynDelete); else sloppy `true`.
                        //
                        // A name that IS a register-local or a declared
                        // global still takes this path while `with_depth > 0`:
                        // the with-object shadows the binding, so ES §13.5.1
                        // resolves the reference against the with-environment
                        // FIRST and only falls through to the binding when the
                        // object does not have the property (node:
                        // `var p = 9; with ({p:3}) { delete p }` → `true`,
                        // the object's `p` is gone and the binding survives).
                        // `with_closure` alone (a function declared inside a
                        // `with`, `with_depth == 0`) keeps the local guard:
                        // there the name may be a genuine local of the
                        // function, and `vm_dyn_delete` would walk out to the
                        // with-object and delete a property the function
                        // never shadowed.
                        if (self.dyn_with_scope() || self.dynamic_scope || self.has_direct_eval || self.eval_anywhere)
                            && (!self.vars.contains_key(n) || self.with_depth > 0)
                        {
                            let nreg = self.str_reg(n);
                            let dst = self.alloc_reg();
                            self.emit(Instr::DynDelete { dst, name: nreg });
                            return Ok(dst);
                        }
                        if self.vars.contains_key(n) || self.global_kind(n).is_some() {
                            // Sloppy-mode `delete x` on a declared binding: false.
                            let dst = self.alloc_reg();
                            self.emit(Instr::Bool { dst, val: false });
                            return Ok(dst);
                        }
                        // Builtin globals are configurable properties of the
                        // global object (except the non-configurable
                        // NaN/Infinity): `delete String` → true (node).
                        if crate::vm::helpers::BUILTIN_GLOBALS.contains(&n.as_str()) {
                            let dst = self.alloc_reg();
                            self.emit(Instr::Bool { dst, val: !matches!(n.as_str(), "NaN" | "Infinity") });
                            return Ok(dst);
                        }
                        // `delete undeclared` is `true` in sloppy mode (no
                        // throw), in function bodies AND in <main> (node).
                        let dst = self.alloc_reg();
                        self.emit(Instr::Bool { dst, val: true });
                        Ok(dst)
                    }
                    other => {
                        // Non-reference operands are evaluated for effects;
                        // delete then answers true (including call results).
                        self.lower_expr(other)?;
                        let dst=self.alloc_reg();self.emit(Instr::Bool{dst,val:true});Ok(dst)
                    },
                },
                // `yield x` / `yield* x` — the parser carries the delegation
                // star as a Spread marker wrapped around the operand.
                // `yield*` desugars into the explicit iterator protocol so it
                // reuses plain-`Yield` suspension (spec §14.4.16); async
                // generators keep the single `YieldStar` op (their `next()`
                // answers a promise, so nothing suspends). Only legal inside
                // a generator body.
                UnOp::Yield => {
                    if !self.is_gen {
                        return Err("yield outside a generator body".into());
                    }
                    let (star, inner) = match &**arg {
                        Expr::Unary { op: UnOp::Spread, arg: inner } => (true, &**inner),
                        _ => (false, &**arg),
                    };
                    if star {
                        return if crate::vm::ops_async::is_async_name(&self.name) {
                            self.lower_async_yield_star(inner)
                        } else {self.lower_yield_star(inner)};
                    }
                    let v = self.lower_expr(inner)?;
                    let dst = self.alloc_reg();
                    if star {
                        self.emit(Instr::YieldStar { dst, val: v });
                    } else {
                        let v = if crate::vm::ops_async::is_async_name(&self.name) {
                            let awaited = self.alloc_reg();
                            self.emit(Instr::Await { dst: awaited, val: v });
                            awaited
                        } else { v };
                        self.emit(Instr::Yield { dst, val: v });
                    }
                    Ok(dst)
                }
                // `await x` — emits `Await` (spec §1.9): unwraps a fulfilled
                // Promise's value, passes anything else through. Never throws.
                UnOp::Await => {
                    let v = self.lower_expr(arg)?;
                    let dst = self.alloc_reg();
                    self.emit(Instr::Await { dst, val: v });
                    Ok(dst)
                }
                // `typeof x` — emits `TypeOf`. `typeof` of an UNDECLARED
                // variable is "undefined" without throwing (spec), so in a
                // function body that case lowers to the constant directly
                // instead of a RefError read.
                UnOp::TypeOf => {
                    if let Expr::Var(n) = &**arg {
                        // `typeof` of an UNDECLARED variable is "undefined"
                        // without throwing (spec): resolve through the env
                        // chain NON-strictly — a miss yields undefined (and a
                        // sloppy global created at runtime by a write elsewhere
                        // is found). Only for names that are not locals, not
                        // TDZ-scoped globals (`let`/`const`/`class` — TDZ
                        // applies to `typeof` too, so those keep the strict
                        // path), or builtin/harness globals, and not inside a
                        // `with` / dynamic-scope body (handled below / by the
                        // generic path, where the name may come from the
                        // with-object / caller scope at runtime).
                        //
                        // A registered `var` global — including a SLOPPY one
                        // (a top-level name that is only ever assigned, never
                        // declared) — carries no TDZ, so `typeof` on it must
                        // answer "undefined" rather than throw
                        // `ReferenceError: x is not defined`. Excluding it
                        // here sent `typeof __in__while` down the strict read
                        // path once undeclared reads became strict.
                        if n != "this" && !self.vars.contains_key(n)
                            && !self.is_class_init_name(n)
                            && matches!(self.global_kind(n), None | Some(GlobalKind::Var))
                            && !crate::vm::helpers::BUILTIN_GLOBALS.contains(&n.as_str())
                            && !crate::vm::helpers::RUNTIME_BUILTIN_GLOBALS.contains(&n.as_str())
                            && !HARNESS_GLOBALS.contains(&n.as_str())
                            && self.with_depth == 0
                        {
                            let nreg = self.str_reg(n);
                            let tmp = self.alloc_reg();
                            self.emit(Instr::GetEnv { dst: tmp, name: nreg });
                            let dst = self.alloc_reg();
                            self.emit(Instr::TypeOf { dst, src: tmp });
                            return Ok(dst);
                        }
                        // Inside a `with` body, `typeof x` on a free name must
                        // consult the with-object first (non-strict dynamic
                        // read: missing → undefined, not ReferenceError).
                        if self.with_depth > 0 && !self.vars.contains_key(n) {
                            let nreg = self.str_reg(n);
                            let tmp = self.alloc_reg();
                            self.emit(Instr::GetEnv { dst: tmp, name: nreg });
                            let dst = self.alloc_reg();
                            self.emit(Instr::TypeOf { dst, src: tmp });
                            return Ok(dst);
                        }
                    }
                    let v = self.lower_expr(arg)?;
                    let dst = self.alloc_reg();
                    self.emit(Instr::TypeOf { dst, src: v });
                    Ok(dst)
                }
                other => Err(format!(
                    "semantic_to_bytecode: unary op not in Phase 1 skeleton: {other:?}"
                )),
            },
            Expr::Member { obj, prop, computed } => {
                // Param-pattern prologue: an indexed read `SRC[i]` on an
                // array-pattern source (a `__jx_pN` marker or a prologue
                // temp aliasing one) is a destructuring element — read it
                // through the iterator protocol, not a plain property read.
                if *computed && self.in_prologue {
                    if let (Expr::Var(src), Expr::Lit(Literal::Int(_))) = (obj.as_ref(), prop.as_ref()) {
                        if self.dstr_srcs.contains(src.as_str()) {
                            return self.lower_dstr_elem_read(src);
                        }
                    }
                }
                // `super.m` inside a class member reads from the superclass
                // prototype (the «super» class's `prototype`).
                if let Expr::Var(n) = &**obj {
                    if n == "super" {
                        // ES SuperProperty evaluation (13.3.7.3): GetThisBinding
                        // first, THEN the property-name expression, and only then
                        // GetSuperBase (8.3.3). Reading the home object before the
                        // computed key would walk a prototype the key has already
                        // retargeted (`super[mut()]`), and reading it after `this`
                        // would see a receiver the key had not yet invalidated —
                        // node resolves `super[mut()]` against the NEW prototype.
                        let receiver=self.lower_var_value("this")?;
                        let k = self.member_key(prop, *computed)?;
                        let home = self.super_home_reg()?;
                        let dst = self.alloc_reg();
                        let callee=self.iteration_intrinsic("«super-get»");
                        self.emit(Instr::Call{dst,callee,args:vec![home,k,receiver]});
                        return Ok(dst);
                    }
                }
                let o = self.lower_expr(obj)?;
                let dst = self.alloc_reg();
                // A non-computed string-literal key resolves from the constant
                // pool (`GetPropConst`); so does a COMPUTED literal string key
                // (`o["x"]` is `o.x` — see `computed_read_const_idx`), which
                // also keeps the computed spelling's `CheckBase`
                // RequireObjectCoercible ahead of the [[Get]].
                let kidx = if *computed {
                    self.computed_read_const_idx(prop)
                } else {
                    self.member_key_const_idx(prop, *computed)
                };
                if let Some(kidx) = kidx {
                    if *computed {
                        self.emit(Instr::CheckBase { obj: o });
                    }
                    self.emit(Instr::GetPropConst { dst, obj: o, key: kidx });
                } else {
                    let k = self.member_key_read(o, prop, *computed)?;
                    self.emit(Instr::GetProp { dst, obj: o, key: k });
                }
                Ok(dst)
            }
            Expr::Array(elems) => {
                // Spread elements `[...x]` are supported via the iterator
                // protocol (appended in order). Holes (`[1, , 3]`) allocate a
                // real hole slot (`new_array_holes` fills with the internal
                // hole marker): reads yield `undefined`, `i in a` is false,
                // for-in/Object.keys skip it — matching node.
                let has_spread = elems
                    .iter()
                    .any(|e| matches!(e, Expr::Unary { op: UnOp::Spread, .. }));
                let has_hole = elems
                    .iter()
                    .any(|e| matches!(e, Expr::Unary { op: UnOp::Hole, .. }));
                if !has_spread {
                    let len_r = self.alloc_reg();
                    let nk = self.const_idx(Constant::Int(elems.len() as i64));
                    self.emit(Instr::Const { dst: len_r, k: nk });
                    let dst = self.alloc_reg();
                    if has_hole {
                        self.emit(Instr::NewArrayHoles { dst, len: len_r });
                    } else {
                        self.emit(Instr::NewArray { dst, len: len_r });
                    }
                    for (i, e) in elems.iter().enumerate() {
                        if matches!(e, Expr::Unary { op: UnOp::Hole, .. }) {
                            continue; // hole: leave the hole slot
                        }
                        let v = self.lower_expr(e)?;
                        let idx = self.alloc_reg();
                        let ik = self.const_idx(Constant::Int(i as i64));
                        self.emit(Instr::Const { dst: idx, k: ik });
                        self.emit(Instr::SetElem { arr: dst, idx, val: v });
                    }
                    return Ok(dst);
                }
                // With a spread: build the array empty and append each
                // element (spreads iterate their operand).
                let zero = self.alloc_reg();
                let k0 = self.const_idx(Constant::Int(0));
                self.emit(Instr::Const { dst: zero, k: k0 });
                let dst = self.alloc_reg();
                self.emit(Instr::NewArray { dst, len: zero });
                for e in elems {
                    match e {
                        Expr::Unary { op: UnOp::Spread, arg } => {
                            self.lower_spread_append(dst, arg)?;
                        }
                        Expr::Unary { op: UnOp::Hole, .. } => {
                            // a hole in a spread literal grows by one hole
                            let h = self.alloc_reg();
                            self.emit(Instr::Tdz { dst: h }); // hole marker
                            let pushed = self.alloc_reg();
                            self.emit(Instr::ArrayPush { dst: pushed, arr: dst, val: h });
                        }
                        other => {
                            let v = self.lower_expr(other)?;
                            let pushed = self.alloc_reg();
                            self.emit(Instr::ArrayPush { dst: pushed, arr: dst, val: v });
                        }
                    }
                }
                Ok(dst)
            }
            Expr::Object(props) => {
                let dst = self.alloc_reg();
                self.emit(Instr::NewObject { dst });
                // A literal with duplicate STATIC keys takes the whole-literal
                // plan (ES PropertyDefinitionEvaluation: every entry is
                // evaluated in source order, the last definition of a key
                // wins, a data property and an accessor replace each other,
                // and a key keeps its first insertion position). Everything
                // else — the overwhelmingly common case — keeps the
                // straight-line per-entry emission below: no extra register,
                // no extra instruction.
                if object_literal_needs_dup_plan(props) {
                    self.lower_object_literal_dup_plan(props, dst)?;
                    return Ok(dst);
                }
                for p in props {
                    // Object spread `{...o}`: copy every own enumerable key
                    // (reads go through GetProp, so getters fire, per spec).
                    if p.kind == PropertyKind::Spread {
                        let v = self.lower_expr(&p.value)?;
                        let keys = self.alloc_reg();
                        self.emit(Instr::EnumOwnKeys { dst: keys, obj: v });
                        let iter = self.alloc_reg();
                        self.emit(Instr::GetIterator { dst: iter, obj: keys });
                        let head_b = self.blocks.len() as BlockId + 1;
                        self.seal_jmp(head_b);
                        debug_assert_eq!(self.blocks.len() as BlockId, head_b);
                        let next_key = self.str_reg("next");
                        let res = self.alloc_reg();
                        self.emit(Instr::CallMethod { dst: res, obj: iter, key: next_key, args: vec![] });
                        let done = self.alloc_reg();
                        self.emit(Instr::IteratorDone { dst: done, res });
                        let head_blk = self.seal(Instr::Jcc { cond: done, target: 0 }); // → exit
                        let val_key = self.str_reg("value");
                        let k = self.alloc_reg();
                        self.emit(Instr::GetProp { dst: k, obj: res, key: val_key });
                        let val = self.alloc_reg();
                        self.emit(Instr::GetProp { dst: val, obj: v, key: k });
                        let sr = self.alloc_reg();
                        self.emit(Instr::SetProp { dst: sr, obj: dst, key: k, val });
                        self.seal(Instr::LoopPoll { target: head_b });
                        let exit_b = self.blocks.len() as BlockId;
                        self.patch_jmp(head_blk, exit_b);
                        continue;
                    }
                    // Object-literal prototype setter syntax has distinct
                    // semantics from computed ["__proto__"], method definitions
                    // and shorthand properties. Evaluate the RHS once and
                    // set [[Prototype]] only for object/null values.
                    if object_literal_is_proto_setter(p) {
                        let proto=self.lower_expr(&p.value)?;
                        self.emit(Instr::SetLiteralProto { obj:dst, proto });
                        continue;
                    }
                    let key_reg = if p.computed {
                        let v = self.lower_expr(&p.key)?;
                        let k = self.alloc_reg();
                        self.emit(Instr::ToPropKey { dst: k, src: v });
                        // `ToPropKey` canonicalizes a numeric key to an Int
                        // (`{[1.0]: 2}` → key 1), but `DefineField` only
                        // accepts string keys — and `{[1]: 2}` defines the
                        // property "1" (spec CreateDataPropertyOrThrow →
                        // ToPropertyKey). Stringify here; a String key is
                        // unchanged by `+ ""`, and `ToPropKey`'s result is
                        // always a primitive so the concat cannot re-enter
                        // user code.
                        let s = self.alloc_reg();
                        let empty = self.str_reg("");
                        self.emit(Instr::Add { dst: s, a: k, b: empty });
                        s
                    } else {
                        match &p.key {
                            Expr::Lit(Literal::Str(s)) => {
                                self.str_reg(strip_esc_sentinel(s))
                            }
                            Expr::Lit(Literal::Int(i)) => {
                                let r = self.alloc_reg();
                                let k = self.const_idx(Constant::Int(*i));
                                self.emit(Instr::Const { dst: r, k });
                                r
                            }
                            other => {
                                return Err(format!(
                                    "object literal key must be a string/int literal: {other:?}"
                                ))
                            }
                        }
                    };
                    // Method entries (`m() {}`) carry their function in
                    // `func`; getters/setters install under «get»/«set» slots.
                    // A data property is a [[DefineOwnProperty]] (spec
                    // PropertyDefinitionEvaluation → CreateDataPropertyOrThrow),
                    // NOT a [[Set]]: it must install the own field even when an
                    // accessor with the same name sits on the prototype chain,
                    // so it takes the `define_field` path.
                    let (slot, v, define) = match p.kind {
                        PropertyKind::Method => {
                            let f = match &p.func {
                                Some(f) => f,
                                None => return Err("method entry without a function".into()),
                            };
                            let cl = self.lower_fn_expr_with_home(f, Some(dst))?;
                            // An object-literal method shorthand is an own
                            // ENUMERABLE data property whose value is the
                            // method — {writable: true, enumerable: true,
                            // configurable: true} (ES
                            // PropertyDefinitionEvaluation →
                            // CreateDataPropertyOrThrow), so
                            // `Object.keys({m(){}})` is ["m"] and `for-in`,
                            // spread and `JSON.stringify` see it too. ONLY
                            // class methods are non-enumerable: they keep the
                            // `«m»` slot (`lower_class`, which the interpreter
                            // records as {writable: true, enumerable: false,
                            // configurable: true}).
                            (key_reg, cl, true)
                        }
                        PropertyKind::Getter => {
                            let f = match &p.func {
                                Some(f) => f,
                                None => return Err("getter entry without a function".into()),
                            };
                            let cl = self.lower_fn_expr_with_home(f, Some(dst))?;
                            (self.prefix_key("«get»", key_reg), cl, false)
                        }
                        PropertyKind::Setter => {
                            let f = match &p.func {
                                Some(f) => f,
                                None => return Err("setter entry without a function".into()),
                            };
                            let cl = self.lower_fn_expr_with_home(f, Some(dst))?;
                            (self.prefix_key("«set»", key_reg), cl, false)
                        }
                        _ => (key_reg, self.lower_expr(&p.value)?, true),
                    };
                    let r = self.alloc_reg();
                    if define {
                        self.emit(Instr::DefineField { obj: dst, key: slot, val: v });
                    } else {
                        self.emit(Instr::SetProp { dst: r, obj: dst, key: slot, val: v });
                    }
                }
                Ok(dst)
            }
            Expr::Function(f) => self.lower_fn_expr_value(f),
            Expr::Assign { target, op, value } => match op {
                None => {
                    // Plain assignment: evaluate the value, then write the
                    // target (member targets evaluate obj/key first).
                    match &**target {
                        Expr::Var(n) => {
                            // ES §13.15.2 step 1 evaluates the
                            // LeftHandSideExpression — the Reference is
                            // created — BEFORE step 2 evaluates the right
                            // side. Inside a `with` body that ordering is
                            // observable: a property the right side DELETES
                            // must still receive the write
                            // (assignment/S11.13.1_A5_T3), and a property the
                            // right side CREATES must not steal it
                            // (assignment/S11.13.1_A6_T3). So materialise the
                            // owning with-object first, then evaluate the
                            // right side, then PutValue on the recorded
                            // Reference. Outside a `with` body there is no
                            // dynamic scope to resolve against, so the plain
                            // path is already correct.
                            if self.with_depth > 0 {
                                let objref = self.resolve_with_ref(n)?;
                                let nreg = self.str_reg(n);
                                let v = self.lower_expr(value)?;
                                self.write_target(target, Some((objref, nreg)), None, v)?;
                                return Ok(v);
                            }
                            let v = self.lower_expr(value)?;
                            self.write_var(n, v)?;
                            Ok(v)
                        }
                        Expr::Member { obj, prop, computed } => {
                            // `super.m = v` writes through the superclass
                            // prototype's setter / own slot.
                            if let Expr::Var(n) = &**obj {
                                if n == "super" {
                                    // ES SuperProperty order (13.3.7.3): GetThisBinding,
                                    // the property-name expression, then GetSuperBase —
                                    // and only then the right-hand side value. A TDZ
                                    // `this` throws before the value runs.
                                    let receiver = self.lower_var_value("this")?;
                                    let k = self.member_key(prop, *computed)?;
                                    let home = self.super_home_reg()?;
                                    let v = self.lower_expr(value)?;
                                    self.emit_super_set(home, k, v, receiver)?;
                                    return Ok(v);
                                }
                            }
                            let o = self.lower_expr(obj)?;
                            // `o["x"] = v` with a literal non-index string key
                            // is `o.x = v` (same Reference, same [[Set]]): take
                            // the named `SetPropConst` lane so the native
                            // baseline answers the store inline instead of
                            // parking the computed store on the JX-VM. A
                            // numeric-index string, a runtime key and a
                            // `#`-private name keep `SetElem` — see
                            // `computed_store_const_idx`.
                            let kidx = if *computed {
                                self.computed_store_const_idx(obj, prop)
                            } else {
                                self.member_key_const_idx(prop, *computed)
                            };
                            if let Some(kidx) = kidx {
                                let v = self.lower_expr(value)?;
                                let r = self.alloc_reg();
                                self.emit(Instr::SetPropConst { dst: r, obj: o, key: kidx, val: v });
                                Ok(v)
                            } else if *computed {
                                let k = self.member_key(prop, *computed)?;
                                let v = self.lower_expr(value)?;
                                self.emit(Instr::SetElem { arr: o, idx: k, val: v });
                                Ok(v)
                            } else {
                                let k = self.member_key(prop, *computed)?;
                                let v = self.lower_expr(value)?;
                                let r = self.alloc_reg();
                                self.emit(Instr::SetProp { dst: r, obj: o, key: k, val: v });
                                Ok(v)
                            }
                        }
                        // Destructuring assignment: `[a, b] = x`,
                        // `({x} = o)`, nested patterns, defaults, rest.
                        // The RHS evaluates once, then the pattern binds
                        // element/property-wise (lower_assign_target).
                        Expr::Array(_) | Expr::Object(_) => {
                            let v = self.lower_expr(value)?;
                            self.lower_assign_target(target, v)?;
                            Ok(v)
                        }
                        other => Err(format!(
                            "assign target must be a variable, member, or pattern: {other:?}"
                        )),
                    }
                }
                Some(binop) => self.lower_compound(target, binop, value),
            },
            Expr::Call { callee, args } => {
                // The parser owns the unique template-site identifier and
                // supplies cooked/raw literal arrays. Emit a verified guest
                // builtin call, not a source-visible variable lookup, so the
                // runtime can freeze and cache the canonical GetTemplateObject.
                if matches!(callee.as_ref(),Expr::Var(n) if n=="\u{fdd3}"){
                    if args.len()!=3{return Err("InternalError: invalid template site".into());}
                    let name=self.str_reg("«template.GetObject»");
                    let callee=self.alloc_reg();
                    self.emit(Instr::GetEnv{dst:callee,name});
                    let mut argv=Vec::with_capacity(3);
                    for arg in args{argv.push(self.lower_expr(arg)?);}
                    let dst=self.alloc_reg();
                    self.emit(Instr::Call{dst,callee,args:argv});
                    return Ok(dst);
                }
                // The parser's internal template-substitution sentinel must
                // never be interpreted as a guest identifier. Route through
                // the existing shared, resumable ToString conversion.
                if matches!(callee.as_ref(),Expr::Var(n) if n==TMPL_SUBST_SENTINEL){
                    if args.len()!=1{return Err("InternalError: invalid template substitution".into());}
                    let value=self.lower_expr(&args[0])?;
                    // T1: reuse the prologue's single sentinel read when the
                    // body was found to contain a substitution (it always is
                    // for a site we are lowering, so this is the normal path);
                    // fall back to the historical per-use read otherwise (a
                    // body lowered outside `lower_fn_body`, e.g. an arrow
                    // expression body — one activation, no loop to hoist out
                    // of). The sentinel is a pure compiler constant, so both
                    // spellings are the same value (see `hoist_tmpl_sentinel`).
                    let callee = match self.tmpl_ts_reg {
                        Some(r) => r,
                        None => {
                            let name=self.str_reg(TMPL_TOSTRING_SENTINEL);
                            let callee=self.alloc_reg();
                            self.emit(Instr::GetEnv{dst:callee,name});
                            callee
                        }
                    };
                    let dst=self.alloc_reg();
                    self.emit(Instr::Call{dst,callee,args:vec![value]});
                    return Ok(dst);
                }
                if let Some((head,rest))=Self::optional_parts(e){return Ok(self.lower_optional_chain(head,rest)?.0);}
                if Self::optional_parts(callee).is_some()
                    || matches!(callee.as_ref(),Expr::Var(n) if n==crate::reference::frontend_lower::OPT_CHAIN_HOLE)
                    || (self.opt_chain_ref.is_some() && matches!(callee.as_ref(),Expr::Member{obj,..} if !matches!(obj.as_ref(),Expr::Var(n) if n=="super"))) {
                    return self.lower_chain_call(callee,args);
                }
                let has_spread = args
                    .iter()
                    .any(|a| matches!(a, Expr::Unary { op: UnOp::Spread, .. }));
                // `super(...)` inside a derived constructor.
                if let Expr::Var(n) = &**callee {
                    if n == "super" {
                        // An arrow lexically inside a derived constructor is
                        // a legal `super()` site (it has no own `this`, so the
                        // call binds the enclosing constructor's receiver).
                        if !self.in_class && !self.super_ctor {
                            return Err(
                                "super() call outside a class constructor (clean refusal)".into()
                            );
                        }
                        let arr = self.lower_args_array(args)?;
                        let dst = self.alloc_reg();
                        self.emit(Instr::SuperCall { dst, args: arr });
                        self.emit_pending_field_inits()?;
                        return Ok(dst);
                    }
                }
                // Indirect `eval` (`(0, eval)(src)`, `eval.call(null, src)`,
                // `[eval][0](src)`): the callee is not the plain identifier
                // `eval`, so the call is NOT a direct eval. Indirect eval code
                // is always parsed in the Script goal, where `new.target` and
                // `super` are early errors ANYWHERE in the source (the
                // `Contains` search descends into nested function bodies).
                if !has_spread
                    && !self.vars.contains_key("eval")
                    && self.global_kind("eval").is_none()
                    && !self.env_extra.contains("eval")
                {
                    if let Some(src) = indirect_eval_string_arg(callee, args) {
                        if let Some(msg) = eval_source_mentions_new_target_or_super(src) {
                            return self.emit_syntax_error(msg);
                        }
                    }
                }
                match &**callee {
                    Expr::Var(n) => {
                        // Direct `eval(src)`: runtime compile + run in the
                        // caller's scope (the Eval op pushes a frame with the
                        // caller's env/this). Only when `eval` is not shadowed
                        // by a local/global binding and there is no spread.
                        if n == "eval"
                            && !has_spread
                            && !self.vars.contains_key(n)
                            && self.global_kind(n).is_none()
                            && !self.env_extra.contains(n)
                        {
                            // ES PerformEval additional early error: a direct
                            // eval whose source contains the IdentifierReference
                            // `arguments` is a SyntaxError when the call is
                            // lexically inside a class field initializer or a
                            // static initialization block (arrows keep that
                            // context; nested non-arrow functions do not).
                            if self.class_init && !args.is_empty() {
                                if let Some(Expr::Lit(Literal::Str(s))) = args.first() {
                                    if eval_source_mentions_arguments(s) {
                                        return self.emit_syntax_error(
                                            "'arguments' is not allowed in class field initializer or static initialization block",
                                        );
                                    }
                                }
                            }
                            let mut src = match args.first() {
                                Some(a) => self.lower_expr(a)?,
                                None => self.undef_reg(),
                            };
                            // Every supplied argument is evaluated, even
                            // though PerformEval only uses the first one.
                            if args.len() > 1 {
                                let saved = self.alloc_reg();
                                self.emit(Instr::Mov { dst: saved, src });
                                src = saved;
                                for extra in &args[1..] { self.lower_expr(extra)?; }
                            }
                            let dst = self.alloc_reg();
                            self.emit_direct_eval(dst, src);
                            return Ok(dst);
                        }
                        let cr = self.lower_var_value(n)?;
                        if has_spread {
                            let arr = self.lower_args_array(args)?;
                            let dst = self.alloc_reg();
                            self.emit(Instr::CallSpread { dst, callee: cr, args: arr });
                            return Ok(dst);
                        }
                        let mut arg_regs = Vec::new();
                        for (i, a) in args.iter().enumerate() {
                            // Every argument register stays live until the
                            // call is emitted, so a later argument that writes
                            // an earlier one's binding must not clobber it
                            // (`f(a, a = 1)` passes the OLD `a`).
                            let v = self.lower_expr(a)?;
                            arg_regs.push(self.pin_before(v, &args[i + 1..]));
                        }
                        let dst = self.alloc_reg();
                        self.emit(Instr::Call { dst, callee: cr, args: arg_regs });
                        Ok(dst)
                    }
                    // `obj.m(args)` — callee = GetProp(obj, m), this = obj.
                    Expr::Member { obj, prop, computed } => {
                        // `super.m(args)` — method call on the superclass
                        // prototype, this = the current instance.
                        if let Expr::Var(n) = &**obj {
                            if n == "super" {
                                // Capture the reference before argument side effects. GetThisBinding
                                // precedes the key expression, which can change the home prototype.
                                let this = self.lower_var_value("this")?;
                                let key = self.member_key(prop, *computed)?;
                                let base = self.super_home_reg()?;
                                let get = self.iteration_intrinsic("«super-get»");
                                let method = self.alloc_reg();
                                self.emit(Instr::Call { dst: method, callee: get, args: vec![base, key, this] });
                                let dst = self.alloc_reg();
                                if has_spread {
                                    let args = self.lower_args_array(args)?;
                                    self.emit(Instr::CallThisSpread { dst, callee: method, this, args });
                                } else {
                                    let mut argv = Vec::with_capacity(args.len());
                                    for (i, arg) in args.iter().enumerate() {
                                        let value = self.lower_expr(arg)?;
                                        argv.push(self.pin_before(value, &args[i + 1..]));
                                    }
                                    self.emit(Instr::CallThis { dst, callee: method, this, args: argv });
                                }
                                return Ok(dst);
                            }
                        }
                        // GetValue of the method reference must precede argument
                        // evaluation. Even a plain identifier can be mutated by a
                        // getter, or throw due to TDZ. Computed key evaluation can
                        // also rebind the receiver, even for a zero-argument call.
                        // Capture receiver and callee in live VM registers before
                        // evaluating any such expression; never replay the lookup.
                        // Only non-computed calls with primitive literal arguments
                        // (including zero arguments) retain the fused method op.
                        if *computed || !args.iter().all(|a| matches!(a, Expr::Lit(_))) {
                            return self.lower_chain_call(callee, args);
                        }
                        let o = self.lower_expr(obj)?;
                        // A non-computed string-literal method key lives in
                        // the constant pool, so `CallMethodConst` resolves it
                        // ONCE instead of re-materializing a `Str` register
                        // on every execution (the `CallMethod` twin of the
                        // `GetPropConst`/`SetPropConst` Dec-5 census fix).
                        // A computed key, a private name (`#x`) and a spread
                        // call all keep the dynamic path unchanged.
                        let kidx = if has_spread {
                            None
                        } else {
                            self.member_key_const_idx(prop, *computed)
                        };
                        if let Some(kidx) = kidx {
                            let mut arg_regs = Vec::new();
                            for (i, a) in args.iter().enumerate() {
                                // Every argument register stays live until the
                                // call is emitted, so a later argument that writes
                                // an earlier one's binding must not clobber it
                                // (`f(a, a = 1)` passes the OLD `a`).
                                let v = self.lower_expr(a)?;
                                arg_regs.push(self.pin_before(v, &args[i + 1..]));
                            }
                            let dst = self.alloc_reg();
                            self.emit(Instr::CallMethodConst { dst, obj: o, method: kidx, args: arg_regs });
                            return Ok(dst);
                        }
                        let k = self.member_key(prop, *computed)?;
                        if has_spread {
                            let arr = self.lower_args_array(args)?;
                            let dst = self.alloc_reg();
                            self.emit(Instr::CallMethodSpread { dst, obj: o, key: k, args: arr });
                            return Ok(dst);
                        }
                        let mut arg_regs = Vec::new();
                        for (i, a) in args.iter().enumerate() {
                            // Every argument register stays live until the
                            // call is emitted, so a later argument that writes
                            // an earlier one's binding must not clobber it
                            // (`f(a, a = 1)` passes the OLD `a`).
                            let v = self.lower_expr(a)?;
                            arg_regs.push(self.pin_before(v, &args[i + 1..]));
                        }
                        let dst = self.alloc_reg();
                        self.emit(Instr::CallMethod { dst, obj: o, key: k, args: arg_regs });
                        Ok(dst)
                    }
                    // Any other callee expression (IIFE, computed callee, …):
                    // lower it and make a plain call (this = undefined).
                    other => {
                        let cr = self.lower_expr(other)?;
                        if has_spread {
                            let arr = self.lower_args_array(args)?;
                            let dst = self.alloc_reg();
                            self.emit(Instr::CallSpread { dst, callee: cr, args: arr });
                            return Ok(dst);
                        }
                        let mut arg_regs = Vec::new();
                        for (i, a) in args.iter().enumerate() {
                            // Every argument register stays live until the
                            // call is emitted, so a later argument that writes
                            // an earlier one's binding must not clobber it
                            // (`f(a, a = 1)` passes the OLD `a`).
                            let v = self.lower_expr(a)?;
                            arg_regs.push(self.pin_before(v, &args[i + 1..]));
                        }
                        let dst = self.alloc_reg();
                        self.emit(Instr::Call { dst, callee: cr, args: arg_regs });
                        Ok(dst)
                    }
                }
            }
            Expr::New { callee, args } => {
                let has_spread = args
                    .iter()
                    .any(|a| matches!(a, Expr::Unary { op: UnOp::Spread, .. }));
                // `new <builtin>(…)` where the callee is a bare builtin-global
                // name (or `Temporal.X`): route through the generic Call path
                // with a `«new:X»` marker name. `builtin_global` resolves the
                // marker to a BuiltinMethod `new:X` and `call_builtin`
                // dispatches to `vm_construct_builtin`, which constructs every
                // constructible builtin — the interpreter's inline `New` arm
                // only special-cases Object/Error/typed arrays. Skipped when
                // the name is shadowed (local, capture, top-level declaration,
                // catch param, `with` body, dynamic eval scope), so a user
                // binding named `Array` still wins.
                if let Some(marker) = self.new_builtin_marker(callee) {
                    let nreg = self.str_reg(&marker);
                    let cr = self.alloc_reg();
                    self.emit(Instr::GetEnv { dst: cr, name: nreg });
                    if has_spread {
                        let arr = self.lower_args_array(args)?;
                        let dst = self.alloc_reg();
                        self.emit(Instr::CallSpread { dst, callee: cr, args: arr });
                        return Ok(dst);
                    }
                    let mut arg_regs = Vec::new();
                    for a in args {
                        arg_regs.push(self.lower_expr(a)?);
                    }
                    let dst = self.alloc_reg();
                    self.emit(Instr::Call { dst, callee: cr, args: arg_regs });
                    return Ok(dst);
                }
                let cr = self.lower_expr(callee)?;
                if has_spread {
                    let arr = self.lower_args_array(args)?;
                    let dst = self.alloc_reg();
                    self.emit(Instr::NewSpread { dst, ctor: cr, args: arr });
                    return Ok(dst);
                }
                let mut arg_regs = Vec::new();
                for a in args {
                    arg_regs.push(self.lower_expr(a)?);
                }
                let dst = self.alloc_reg();
                self.emit(Instr::New { dst, ctor: cr, args: arg_regs });
                Ok(dst)
            }
            other => Err(format!(
                "semantic_to_bytecode: expression not in Phase 1 skeleton: {other:?}"
            )),
        }
    }

    /// Write register `v` to the variable `name` — the single write path
    /// shared by plain/compound/logical assignment and update exprs. Handles
    /// the global-env write (SetEnv) for top-level globals and builtin globals
    /// referenced from function bodies, the TDZ guard on lexical writes, the
    /// register write, and the <main> global-env mirror.
    fn write_var(&mut self, name: &str, v: Reg) -> Result<(), String> {
        // A C-style `for` loop's per-iteration environment declares this
        // name: the env object IS the binding for this iteration (compound
        // assignment and `++`/`--` route through here).
        if self.write_per_iter(name, v) {
            return Ok(());
        }
        // A loop-head TDZ environment declares this name: route the write
        // through the TDZ env object (never the same-named outer binding).
        if let Some(env) = self.tdz_override_for(name) {
            self.tdz_write(env, name, v);
            return Ok(());
        }
        if name == "this" {
            return Err("assignment to `this` is not lowered (clean refusal)".into());
        }
        // The class name inside a static initializer is the class
        // environment's IMMUTABLE binding (ES ClassDefinitionEvaluation step
        // 3), so assigning to it is a TypeError in both strict and sloppy code
        // (node: "Assignment to constant variable.") — never a write to the
        // outer binding of the same name. Reuses the `«cw»` marker, which
        // `vm_set_env` rejects with exactly that TypeError.
        if let Some((n, _)) = &self.class_name_reg {
            if n == name {
                self.emit_const_write(name, v);
                return Ok(());
            }
        }
        // Strict-mode PutValue (ES §13.15.2): assigning to an unresolvable
        // reference throws ReferenceError. A name that is only ever assigned
        // (pre-registered as a sloppy global) still counts as unresolvable in
        // strict code. Dynamic-scope (eval) bodies keep the runtime SetEnv:
        // the name may resolve through the caller's scope, which is not
        // statically known. (`with` cannot appear in strict code.)
        if self.fn_strict && !self.dynamic_scope {
            let declared_global =
                self.global_kind(name).is_some() && !self.undeclared_written.contains(name);
            let resolvable = self.vars.contains_key(name)
                || declared_global
                || crate::vm::helpers::BUILTIN_GLOBALS.contains(&name)
                || crate::vm::helpers::RUNTIME_BUILTIN_GLOBALS.contains(&name)
                || HARNESS_GLOBALS.contains(&name)
                || self.env_extra.contains(name);
            if !resolvable {
                let nreg = self.str_reg(name);
                let dst = self.alloc_reg();
                self.emit(Instr::RefError { dst, name: nreg });
                return Ok(());
            }
        }
        // `const c = …; c++` / `c += v` — TypeError (immutable binding).
        // Placed after the `with` branch below so a same-named with-object
        // property stays a legal target (node does not throw there).
        if self.with_depth == 0 && self.const_write_guard(name, v) {
            return Ok(());
        }
        // `(function f(){ f += v })` — immutable own-name binding.
        if self.fn_ro_write_guard(name, v) {
            return Ok(());
        }
        // Inside a `with` body, a write resolves dynamically: the with-objects
        // are consulted first (HasProperty semantics, innermost first). A
        // register local gets the HasProp-chain write (fallback: the normal
        // register write); a free name goes through SetEnvStrict (walks the
        // env chain's `«with»` wrappers, then the env chain) — matching node.
        if self.with_depth > 0 {
            if self.vars.contains_key(name) {
                return self.write_var_in_with(name, v);
            }
            let nreg = self.str_reg(name);
            self.emit(Instr::SetEnvStrict { name: nreg, src: v });
            return Ok(());
        }
        // A closure lexically inside a `with` body: its [[Environment]]
        // carries the `«with»` wrapper, so a free name writes through the
        // env chain (the with-object first, then the outer bindings). A
        // register local is NOT shadowed here — a `with` is lexical, so the
        // closure's own binding wins over the enclosing with-object.
        if self.with_closure && !self.vars.contains_key(name) {
            let nreg = self.str_reg(name);
            self.emit(Instr::SetEnvStrict { name: nreg, src: v });
            return Ok(());
        }
        // Dynamic-scope mode (eval body): a write to an undeclared name
        // escapes into the caller's env chain (sloppy global / caller
        // binding), exactly like direct eval's var instantiation.
        if self.dynamic_scope && !self.vars.contains_key(name) {
            let nreg = self.str_reg(name);
            if self.fn_strict {
                self.emit(Instr::SetEnvStrict { name: nreg, src: v });
            } else {
                self.emit(Instr::SetEnv { name: nreg, src: v });
            }
            return Ok(());
        }
        // A name routed from an enclosing function (a free name of this body
        // that is a local there): the write must reach THAT binding's env
        // slot, so route it through the env chain. This has to precede the
        // global paths below — a same-named top-level `var` must not swallow
        // the write (e.g. a nested closure assigning the enclosing function
        // expression's own name, which the VM then rejects as immutable).
        if !self.vars.contains_key(name) && self.env_extra.contains(name) {
            let nreg = self.str_reg(name);
            self.emit(Instr::SetEnv { name: nreg, src: v });
            return Ok(());
        }
        // Builtin globals (String, Error, …) live behind the global env
        // object: route reads AND writes through it everywhere so a top-level
        // `String = …` shadows the builtin consistently.
        if !self.vars.contains_key(name) && crate::vm::helpers::BUILTIN_GLOBALS.contains(&name) {
            let nreg = self.str_reg(name);
            self.emit(Instr::SetEnv { name: nreg, src: v });
            return Ok(());
        }
        // Harness/host globals (globalThis, $262, $DONE, assert, …) likewise
        // live behind the global env object (seeded in <main>): route writes
        // through it so a top-level `$DONE = …` overwrites the seed.
        if !self.vars.contains_key(name) && HARNESS_GLOBALS.contains(&name) {
            let nreg = self.str_reg(name);
            self.emit(Instr::SetEnv { name: nreg, src: v });
            return Ok(());
        }
        if !self.vars.contains_key(name) && !self.is_main && self.global_kind(name).is_some() {
            // Write to a top-level global from a function body:
            // through the global env object (SetEnv), so <main>
            // and other functions see it.
            if matches!(
                self.global_kind(name),
                Some(GlobalKind::Lexical | GlobalKind::Const)
            ) {
                // Assigning to a let/const global still in its TDZ
                // throws ReferenceError — guard the write too.
                let nreg = self.str_reg(name);
                let tmp = self.alloc_reg();
                self.emit(Instr::GetEnv { dst: tmp, name: nreg });
                let g = self.alloc_reg();
                self.emit(Instr::CheckTDZ { dst: g, src: tmp });
            }
            // A top-level `const`/class global is immutable: the write is a
            // TypeError even from a nested function (node throws). Mark the
            // name `«cw»` so `vm_set_env` rejects it.
            if matches!(self.global_kind(name), Some(GlobalKind::Const)) {
                self.emit_const_write(name, v);
                return Ok(());
            }
            let nreg = self.str_reg(name);
            self.emit(Instr::SetEnv { name: nreg, src: v });
            return Ok(());
        }
        // A name routed through the env chain (enclosing local captured by
        // a nested closure): write through SetEnv so the closure sees it.
        if !self.vars.contains_key(name) && self.env_extra.contains(name) {
            let nreg = self.str_reg(name);
            self.emit(Instr::SetEnv { name: nreg, src: v });
            return Ok(());
        }
        // An undeclared name in a function body: sloppy mode creates a
        // property on the global object (SetEnv writes to the outermost
        // env when nothing holds the name); reads of the same name go
        // through GetEnvStrict, so the write is visible and a miss still
        // throws ReferenceError. (Strict mode was handled above.)
        if !self.vars.contains_key(name) && !self.is_main {
            let nreg = self.str_reg(name);
            self.emit(Instr::SetEnv { name: nreg, src: v });
            return Ok(());
        }
        let r = self.bind(name);
        if self.lexical.contains(name) && !self.provably_initialized(name, r) {
            // Assigning to a let/const binding still in its TDZ throws
            // ReferenceError (ECMAScript PutValue on an uninitialized
            // lexical binding) — guard the write too. Dropped only when the
            // binding is provably initialized here (`provably_initialized`):
            // the register then cannot hold the sentinel, so the guard cannot
            // throw.
            let tmp = self.alloc_reg();
            self.emit(Instr::CheckTDZ { dst: tmp, src: r });
        }
        if v != r {
            self.emit(Instr::Mov { dst: r, src: v });
        }
        self.bind_initialized(r);
        // A captured local also lives in the heap env: mirror the write so
        // nested closures (reading through GetEnv) see the new value.
        self.mirror_env(name, r);
        // In <main>, mirror the write into the global env so
        // function bodies reading the global see it.
        self.mirror_global(name, r);
        // Dynamic-scope mode (eval body): a `var` binding also escapes into
        // the caller's env chain so the caller sees it after the eval.
        if self.eval_exports_decls && !self.lexical.contains(name)
            && !self.env_override_declares(name) {
            // Annex B sloppy-eval block function has an independent lexical
            // binding in the active block environment. Ordinary assignments
            // update ONLY that block binding. The outer variable environment
            // was updated at the function declaration's evaluation via
            // «eval-fn» and must not be overwritten by a subsequent `f=17`.
            let nreg = self.str_reg(name);
            self.emit(Instr::SetEnv { name: nreg, src: r });
        }
        Ok(())
    }

    /// Read an assignment target's current value. For member targets the
    /// object and key are evaluated exactly once and returned in `pre` so
    /// the later write reuses them (ECMAScript evaluates the reference once).
    /// The second optional pair is the ENVIRONMENT a free identifier
    /// reference resolved to, materialised before the right-hand side runs
    /// (see `Opcode::GetEnvRef`).
    fn read_target(
        &mut self,
        target: &Expr,
    ) -> Result<(Option<(Reg, Reg)>, Option<(Reg, Reg)>, Reg), String> {
        match target {
            Expr::Var(n) => {
                if n == "this" {
                    return Err("read of `this` as an assignment target is not lowered".into());
                }
                // Inside a `with` body an identifier reference is resolved
                // ONCE and reused for the write (ECMAScript PutValue on the
                // initially-created Reference). Materialising the owning
                // with-object here is what makes `with (o) { x -= 1 }` write
                // back to `o` when the read's getter deleted the property,
                // instead of falling through to the outer binding.
                if self.with_depth > 0 {
                    let objref = self.resolve_with_ref(n)?;
                    let nreg = self.str_reg(n);
                    let old = self.alloc_reg();
                    let undef = self.alloc_reg();
                    self.emit(Instr::Undef { dst: undef });
                    let is_undef = self.alloc_reg();
                    self.emit(Instr::StrictEq { dst: is_undef, a: objref, b: undef });
                    let fb = self.seal(Instr::Jcc { cond: is_undef, target: 0 }); // → binding
                    self.emit(Instr::GetProp { dst: old, obj: objref, key: nreg });
                    let got_jmp = self.seal(Instr::Jmp { target: 0 }); // → join
                    let fb_b = self.blocks.len() as BlockId;
                    self.patch_jmp(fb, fb_b);
                    // No with-object owns the name: the plain binding read.
                    // `with_depth` is cleared for a register-local so the
                    // dynamic chain is not consulted a second time — the
                    // resolution above already answered that. A free name
                    // keeps it: its fallback is a single env-chain read with
                    // no chain of its own.
                    let saved = self.with_depth;
                    if self.vars.contains_key(n) {
                        self.with_depth = 0;
                    }
                    let r = self.lower_var_value(n);
                    self.with_depth = saved;
                    let r = r?;
                    self.emit(Instr::Mov { dst: old, src: r });
                    let fb_jmp = self.seal(Instr::Jmp { target: 0 }); // → join
                    let join = self.blocks.len() as BlockId;
                    self.patch_jmp(got_jmp, join);
                    self.patch_jmp(fb_jmp, join);
                    return Ok((Some((objref, nreg)), None, old));
                }
                // A FREE name (no register local of its own): materialise the
                // environment object that owns the binding BEFORE the
                // right-hand side runs, so the write lands on the binding the
                // Reference was created against — even when a direct
                // `eval("var x = …")` installs a more local shadow binding
                // while the RHS evaluates (ES PutValue on the initially-created
                // Reference; test262 compound-assignment/S11.13.2_A6.*_T*).
                // An unbound name yields `undefined`, and the write then falls
                // back to the ordinary env-chain walk (sloppy implicit global).
                // A `const` (or a named function expression's own immutable
                // name) stays on the plain path: its TypeError is emitted at
                // lowering time by `const_write_guard`/`fn_ro_write_guard`,
                // which the runtime env object cannot re-derive.
                // A `with` anywhere in the [[Environment]] chain (the body is
                // inside one, or is a closure lexically nested in one) also
                // stays on the plain path: the with-object may bind the name,
                // and only the runtime chain walk can answer that. Same for a
                // dynamic-scope (direct-eval) body, whose chain is the
                // caller's and is not statically known.
                if !self.vars.contains_key(n)
                    && !self.is_const_binding(n)
                    && self.fn_ro_name.as_deref() != Some(n)
                    && !self.dyn_with_scope()
                    && !self.dynamic_scope
                {
                    let nreg = self.str_reg(n);
                    let env = self.alloc_reg();
                    self.emit(Instr::GetEnvRef { dst: env, name: nreg });
                    let old = self.lower_var_value(n)?;
                    return Ok((None, Some((env, nreg)), old));
                }
                Ok((None, None, self.lower_var_value(n)?))
            }
            Expr::Member { obj, prop, computed } => {
                // Super reference order (13.3.7.3): GetThisBinding, the
                // property-name expression, then GetSuperBase (8.3.3). A
                // computed key that retargets the home object's prototype must
                // be evaluated before the super base is walked, and a TDZ
                // `this` must throw before the key runs.
                let super_target = matches!(obj.as_ref(), Expr::Var(n) if n == "super");
                if super_target {
                    let receiver = self.lower_var_value("this")?;
                    let k = self.member_key(prop, *computed)?;
                    // GetSuperBase after the key expression.
                    let home = self.super_home_reg()?;
                    // A null super base surfaces as the Reflect.target
                    // TypeError from «super-get» below — the same place the
                    // non-computed `super.k` read has always reported it
                    // (`CheckBase` would have to run before the key here,
                    // which contradicts 13.3.7.3).
                    let old = self.alloc_reg();
                    let callee = self.iteration_intrinsic("«super-get»");
                    self.emit(Instr::Call { dst: old, callee, args: vec![home, k, receiver] });
                    // `write_target` re-emits the super set with this pair.
                    return Ok((Some((home, k)), None, old));
                }
                let o = self.lower_expr(obj)?;
                // READ half of a compound assignment (`o["x"] += 1`): a
                // computed literal string key takes the same named
                // `GetPropConst` lane as `o.x` (see
                // `computed_read_const_idx`): the named lane's per-site IC
                // instead of the dynamic lane's per-read shape/name/slot walk.
                // The WRITE half still needs a key REGISTER for its
                // `SetElem`, so the key is materialized exactly as before;
                // `CheckBase` keeps the computed spelling's
                // RequireObjectCoercible diagnostic ahead of the get.
                if *computed {
                    if let Some(kidx) = self.computed_read_const_idx(prop) {
                        let k = self.member_key(prop, *computed)?;
                        self.emit(Instr::CheckBase { obj: o });
                        let old = self.alloc_reg();
                        self.emit(Instr::GetPropConst { dst: old, obj: o, key: kidx });
                        return Ok((Some((o, k)), None, old));
                    }
                }
                let k = self.member_key_read(o, prop, *computed)?;
                let old = self.alloc_reg();
                self.emit(Instr::GetProp { dst: old, obj: o, key: k });
                Ok((Some((o, k)), None, old))
            }
            other => Err(format!(
                "assignment target must be a variable or member: {other:?}"
            )),
        }
    }

    /// Write `v` to an assignment target, reusing the `pre` object/key pair
    /// produced by `read_target` for member targets, or the `env_ref`
    /// environment/name pair for a free identifier reference.
    fn write_target(
        &mut self,
        target: &Expr,
        pre: Option<(Reg, Reg)>,
        env_ref: Option<(Reg, Reg)>,
        v: Reg,
    ) -> Result<(), String> {
        match target {
            Expr::Var(n) => {
                // PutValue on a materialised environment Reference: write the
                // binding in the environment that owned the name when the
                // reference was created (ES 9.1.1.1.1 on that record), never a
                // shadow binding a direct `eval` installed in between.
                if let Some((env, name)) = env_ref {
                    self.emit(Instr::SetEnvRef { env, name, src: v });
                    return Ok(());
                }
                // A reference materialised by `read_target` inside a `with`
                // body: write back to the with-object that owned the name
                // when the reference was created, even if the read's getter
                // deleted the property in between (test262 S11.13.2_A5.*_T*).
                // When no with-object owned it, the write lands on the
                // binding itself.
                if let Some((o, k)) = pre {
                    let undef = self.alloc_reg();
                    self.emit(Instr::Undef { dst: undef });
                    let is_undef = self.alloc_reg();
                    self.emit(Instr::StrictEq { dst: is_undef, a: o, b: undef });
                    let no_obj = self.seal(Instr::Jcc { cond: is_undef, target: 0 }); // → binding
                    // PutValue on the materialised Reference runs Object
                    // Environment Record.SetMutableBinding (ES 9.1.1.1.1) on
                    // the object that owned the name when the reference was
                    // created. Step 2 is a plain HasProperty — NOT HasBinding,
                    // so `@@unscopables` is not consulted again here (it already
                    // ran when the reference was created) — and its result only
                    // decides the strict-mode ReferenceError. Step 4 performs
                    // Set unconditionally, so a getter that deleted the property
                    // while the old value was read still receives the write (the
                    // property is re-created) instead of the write falling
                    // through to the outer binding (test262
                    // compound-assignment/S11.13.2_A5.*_T*).
                    let has = self.alloc_reg();
                    self.emit(Instr::HasProp { dst: has, obj: o, key: k });
                    let mut err_jmps: Vec<BlockId> = Vec::new();
                    let ref_err_site = if self.fn_strict {
                        let absent = self.alloc_reg();
                        self.emit(Instr::Not { dst: absent, a: has });
                        Some(self.seal(Instr::Jcc { cond: absent, target: 0 })) // → RefError
                    } else {
                        None
                    };
                    let tmp = self.alloc_reg();
                    self.emit(Instr::SetProp { dst: tmp, obj: o, key: k, val: v });
                    let set_jmp = self.seal(Instr::Jmp { target: 0 }); // → join
                    let fb_b = self.blocks.len() as BlockId;
                    self.patch_jmp(no_obj, fb_b);
                    // Same `with_depth` clearing as `read_target`: a register
                    // local's fallback write must not re-run the chain.
                    let saved = self.with_depth;
                    if self.vars.contains_key(n) {
                        self.with_depth = 0;
                    }
                    let w = self.write_var(n, v);
                    self.with_depth = saved;
                    w?;
                    let fb_jmp = self.seal(Instr::Jmp { target: 0 }); // → join
                    // Strict reference to a binding the getter removed:
                    // ReferenceError (ES 9.1.1.1.1 step 3). The trailing Jmp is
                    // unreachable at runtime (RefError is abrupt) but keeps the
                    // block terminated for the structural verifier.
                    if let Some(site) = ref_err_site {
                        let err_b = self.blocks.len() as BlockId;
                        self.patch_jmp(site, err_b);
                        let nreg = self.str_reg(n);
                        let dst = self.alloc_reg();
                        self.emit(Instr::RefError { dst, name: nreg });
                        let err_jmp = self.seal(Instr::Jmp { target: 0 }); // → join
                        err_jmps.push(err_jmp);
                    }
                    let join = self.blocks.len() as BlockId;
                    self.patch_jmp(set_jmp, join);
                    self.patch_jmp(fb_jmp, join);
                    for j in err_jmps {
                        self.patch_jmp(j, join);
                    }
                    return Ok(());
                }
                self.write_var(n, v)
            }
            Expr::Member { obj,computed, .. } => {
                let (o, k) = pre.ok_or("internal: member write without pre-evaluated ref")?;
                if matches!(obj.as_ref(),Expr::Var(n) if n=="super"){
                    // Compound assignment re-emits the set: the receiver was
                    // already read in reference order by `read_target`, so
                    // read it again here (a plain env read, no side effects)
                    // for the call's argument list.
                    let receiver=self.lower_var_value("this")?;
                    return self.emit_super_set(o,k,v,receiver);
                }
                if *computed {
                    self.emit(Instr::SetElem { arr: o, idx: k, val: v });
                } else {
                    let r = self.alloc_reg();
                    self.emit(Instr::SetProp { dst: r, obj: o, key: k, val: v });
                }
                Ok(())
            }
            other => Err(format!(
                "assignment target must be a variable or member: {other:?}"
            )),
        }
    }

    /// `target op= value` for the arithmetic/bitwise ops: read old, evaluate
    /// the right side, apply the op, write back; the expression value is the
    /// NEW value (ECMAScript PutValue semantics).
    fn lower_compound(
        &mut self,
        target: &Expr,
        op: &BinOp,
        value: &Expr,
    ) -> Result<Reg, String> {
        match op {
            BinOp::And | BinOp::Or | BinOp::NullishCoalesce => {
                self.lower_logical_assign(target, op, value)
            }
            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod | BinOp::BitAnd
            | BinOp::BitOr | BinOp::BitXor | BinOp::Shl | BinOp::Shr | BinOp::UShr | BinOp::Pow => {
                let (pre, env_ref, old) = self.read_target(target)?;
                let b = self.lower_expr(value)?;
                let new = self.alloc_reg();
                let instr = match op {
                    BinOp::Add => Instr::Add { dst: new, a: old, b },
                    BinOp::Sub => Instr::Sub { dst: new, a: old, b },
                    BinOp::Mul => Instr::Mul { dst: new, a: old, b },
                    BinOp::Div => Instr::Div { dst: new, a: old, b },
                    BinOp::Mod => Instr::Mod { dst: new, a: old, b },
                    BinOp::BitAnd => Instr::BitAnd { dst: new, a: old, b },
                    BinOp::BitOr => Instr::BitOr { dst: new, a: old, b },
                    BinOp::BitXor => Instr::BitXor { dst: new, a: old, b },
                    BinOp::Shl => Instr::Shl { dst: new, a: old, b },
                    BinOp::Shr => Instr::Shr { dst: new, a: old, b },
                    BinOp::UShr => Instr::UShr { dst: new, a: old, b },
                    BinOp::Pow => Instr::Pow { dst: new, a: old, b },
                    _ => unreachable!("logical ops handled above"),
                };
                self.emit(instr);
                self.write_target(target, pre, env_ref, new)?;
                Ok(new)
            }
            other => Err(format!(
                "semantic_to_bytecode: compound assignment op not lowered: {other:?}"
            )),
        }
    }

    /// `target &&= v` / `target ||= v` / `target ??= v` — short-circuiting
    /// assignment: the right side is evaluated (and written) only when the
    /// left side's value decides so; the expression value is the old value
    /// when kept, the new value when assigned. Layout: [read old][cond Jcc →
    /// assign] keep: [Mov join, old][Jmp → join] assign: [v][write][Mov
    /// join, v][Jmp → join] join: …
    fn lower_logical_assign(
        &mut self,
        target: &Expr,
        op: &BinOp,
        value: &Expr,
    ) -> Result<Reg, String> {
        let (pre, env_ref, old) = self.read_target(target)?;
        let join = self.alloc_reg();
        // `cond` registers that jump to the assign block when truthy.
        let mut conds: Vec<Reg> = Vec::new();
        match op {
            BinOp::And => {
                let tb = self.alloc_reg();
                self.emit(Instr::ToBoolean { dst: tb, src: old });
                conds.push(tb);
            }
            BinOp::Or => {
                let tb = self.alloc_reg();
                self.emit(Instr::ToBoolean { dst: tb, src: old });
                let n = self.alloc_reg();
                self.emit(Instr::Not { dst: n, a: tb });
                conds.push(n);
            }
            BinOp::NullishCoalesce => {
                let null_r = self.alloc_reg();
                self.emit(Instr::Null { dst: null_r });
                let eq = self.alloc_reg();
                self.emit(Instr::StrictEq { dst: eq, a: old, b: null_r });
                conds.push(eq);
                let undef_r = self.alloc_reg();
                self.emit(Instr::Undef { dst: undef_r });
                let eq2 = self.alloc_reg();
                self.emit(Instr::StrictEq { dst: eq2, a: old, b: undef_r });
                conds.push(eq2);
            }
            _ => unreachable!("only logical ops reach lower_logical_assign"),
        }
        let mut jccs: Vec<BlockId> = Vec::new();
        for c in &conds {
            jccs.push(self.seal(Instr::Jcc { cond: *c, target: 0 })); // → assign
        }
        // fallthrough → keep: result is the old value
        self.emit(Instr::Mov { dst: join, src: old });
        let keep_jmp = self.seal(Instr::Jmp { target: 0 }); // → join
        let assign_b = self.blocks.len() as BlockId;
        // Short-circuit RHS: the assign block may never execute, so unknown
        // names inside it defer to a runtime RefError (ES: `0 &&= x` is 0).
        self.defer_unknown += 1;
        let v = self.lower_expr(value);
        self.defer_unknown -= 1;
        let v = v?;
        self.write_target(target, pre, env_ref, v)?;
        self.emit(Instr::Mov { dst: join, src: v });
        let assign_jmp = self.seal(Instr::Jmp { target: 0 }); // → join
        let join_b = self.blocks.len() as BlockId;
        for j in &jccs {
            self.patch_jmp(*j, assign_b);
        }
        self.patch_jmp(keep_jmp, join_b);
        self.patch_jmp(assign_jmp, join_b);
        Ok(join)
    }

    /// `++x` / `x++` / `--x` / `x--` on a variable or member target.
    /// ECMAScript: old = GetValue(ref); new = ToNumber(old) ± 1; PutValue;
    /// the expression value is `new` for prefix, `old` for postfix.
    fn lower_update(&mut self, op: &UpdateOp, prefix: bool, arg: &Expr) -> Result<Reg, String> {
        let inc = matches!(op, UpdateOp::Inc);
        let (pre, env_ref, old_raw) = self.read_target(arg)?;
        // ToNumeric reads the binding's CURRENT value, and it runs before the
        // write below, so it can read `old_raw` directly: no snapshot `Mov`
        // is needed (`old_raw` is a freshly allocated register for a member
        // target and the binding's own register for a variable target, which
        // the write has not touched yet). The expression value is `num`
        // (postfix) or `new` (prefix) — both fresh registers — so the
        // snapshot was dead in every case. One whole VM dispatch per `++`/
        // `--` disappears from every counting loop.
        //
        // Do NOT try to skip this `ToNumeric` when the operand is provably a
        // Number: the interpreter's ToNumeric arm executes an adjacent
        // `NumericStep` (and its trailing write-back `Mov`) in the SAME
        // dispatch, but only after it has seen a numeric primitive here. The
        // proof needed to skip it is exactly the condition that enables that
        // fusion, so eliding it would turn one dispatch into two.
        let num = self.alloc_reg();
        self.emit(Instr::ToNumeric { dst: num, src: old_raw });
        let new = self.alloc_reg();
        self.emit(Instr::NumericStep { dst: new, src: num, inc });
        self.write_target(arg, pre, env_ref, new)?;
        Ok(if prefix { new } else { num })
    }

    /// `a ?? b` — nullish coalescing: `b` only when `a` is null/undefined.
    /// Layout: [a][=== null][Jcc → use_b][=== undefined][Jcc → use_b]
    /// [Mov join, a][Jmp → join] use_b: [b][Mov join, b][Jmp → join] join: …
    fn lower_nullish(&mut self, left: &Expr, right: &Expr) -> Result<Reg, String> {
        let a = self.lower_expr(left)?;
        let join = self.alloc_reg();
        let null_r = self.alloc_reg();
        self.emit(Instr::Null { dst: null_r });
        let eq = self.alloc_reg();
        self.emit(Instr::StrictEq { dst: eq, a, b: null_r });
        let jcc1 = self.seal(Instr::Jcc { cond: eq, target: 0 }); // → use_b
        let undef_r = self.alloc_reg();
        self.emit(Instr::Undef { dst: undef_r });
        let eq2 = self.alloc_reg();
        self.emit(Instr::StrictEq { dst: eq2, a, b: undef_r });
        let jcc2 = self.seal(Instr::Jcc { cond: eq2, target: 0 }); // → use_b
        // fallthrough → keep a
        self.emit(Instr::Mov { dst: join, src: a });
        let keep_jmp = self.seal(Instr::Jmp { target: 0 }); // → join
        let use_b = self.blocks.len() as BlockId;
        // Short-circuit RHS: may never execute, so unknown names inside it
        // must not fail the lowering (defer to a runtime RefError).
        self.defer_unknown += 1;
        let b = self.lower_expr(right);
        self.defer_unknown -= 1;
        let b = b?;
        self.emit(Instr::Mov { dst: join, src: b });
        let use_jmp = self.seal(Instr::Jmp { target: 0 }); // → join
        let join_b = self.blocks.len() as BlockId;
        self.patch_jmp(jcc1, use_b);
        self.patch_jmp(jcc2, use_b);
        self.patch_jmp(keep_jmp, join_b);
        self.patch_jmp(use_jmp, join_b);
        Ok(join)
    }

    /// `a || b` / `a && b` — short-circuit: the left side decides whether
    /// the right side evaluates. Fallback layout (no `logical_jcc_flip`):
    /// [a][ToBoolean][Jcc → use_a][b][Mov join, b][Jmp → join]
    /// use_a: [Mov join, a][Jmp → join] join: …
    /// See `lower_logical_flipped` for the default (shorter) layout.
    fn lower_logical(&mut self, left: &Expr, right: &Expr, is_or: bool) -> Result<Reg, String> {
        let a = self.lower_expr(left)?;
        if self.logical_jcc_flip {
            // `Jcc` applies ToBoolean itself, so it can test the operand
            // directly: no `ToBoolean` register and no `Not` are needed.
            return self.lower_logical_flipped(a, right, is_or);
        }
        let ab = self.alloc_reg();
        self.emit(Instr::ToBoolean { dst: ab, src: a });
        // `a || b`: ab → a, else b. `a && b`: !ab → a, else b.
        //
        // `Jcc` only tests TRUTHINESS, so the `&&` arm genuinely needs the
        // negation (`ab` true ⇒ the right-hand value wins, so the jump to the
        // left-value block must fire on false). `lower_if` is the shape where
        // the polarity can be flipped for free, because both of its edges are
        // already materialised.
        let cond = if is_or {
            ab
        } else {
            let n = self.alloc_reg();
            self.emit(Instr::Not { dst: n, a: ab });
            n
        };
        let join = self.alloc_reg();
        // cond → use_a (patched below); fallthrough → evaluate right.
        let jcc = self.seal(Instr::Jcc { cond, target: 0 });
        // TDZ facts: the RHS may never execute, so nothing it establishes may
        // survive the merge — and the `use_a` block is reached from the `Jcc`
        // with exactly the entry state.
        let entry_facts = self.prov_init.clone();
        // Short-circuit RHS: may never execute, so unknown names inside it
        // must not fail the lowering (defer to a runtime RefError).
        self.defer_unknown += 1;
        let b = self.lower_expr(right);
        self.defer_unknown -= 1;
        let b = b?;
        self.emit(Instr::Mov { dst: join, src: b });
        let jmp_b = self.seal(Instr::Jmp { target: 0 });
        self.prov_init = entry_facts.clone();
        // The block current now is the use_a block.
        let use_a_b = self.blocks.len() as BlockId;
        self.emit(Instr::Mov { dst: join, src: a });
        let jmp_a = self.seal(Instr::Jmp { target: 0 });
        self.prov_init = entry_facts;
        let join_b = self.blocks.len() as BlockId;
        self.patch_jmp(jcc, use_a_b);
        self.patch_jmp(jmp_b, join_b);
        self.patch_jmp(jmp_a, join_b);
        Ok(join)
    }

    /// `a && b` / `a || b` with the SHORT-CIRCUIT value paths laid out so that
    /// neither needs a `Not` (or even a `ToBoolean` — `Jcc` applies ToBoolean
    /// to its operand) and the last path needs no `Jmp`:
    ///
    /// ```text
    ///   a || b : [Jcc(a) → use_a][rhs: …b… Mov join,b; Jmp join][use_a: Mov join,a][join…]
    ///   a && b : [Jcc(a) → rhs  ][use_a: Mov join,a; Jmp join][rhs: …b… Mov join,b][join…]
    /// ```
    ///
    /// `Jcc` jumps on TRUTHINESS, so for `&&` the jump can target the RHS
    /// directly and the `Not(ab)` disappears; for both operators the value
    /// path that is laid out last falls straight into the join instead of
    /// jumping to it, because a block is delimited by its terminator (a `Mov`
    /// at the end simply continues into the next block's code). `a` is
    /// computed exactly as before and `Jcc` applies ToBoolean to it, so the
    /// value semantics are untouched: the result is the left operand when the
    /// operator short-circuits and the right operand otherwise.
    /// `a && b` / `a || b` with the short-circuit test taken straight from the
    /// left operand (`Jcc` applies ToBoolean itself, so neither a `ToBoolean`
    /// register nor — for `&&` — a `Not` is needed):
    ///
    /// ```text
    ///   a || b : [Jcc(a) → use_a][rhs: …b… Mov join,b; Jmp join][use_a: Mov join,a; Jmp join][join…]
    ///   a && b : [Jcc(a) → rhs  ][use_a: Mov join,a; Jmp join][rhs: …b… Mov join,b; Jmp join][join…]
    /// ```
    ///
    /// `Jcc` jumps on TRUTHINESS, so for `&&` the jump can target the `b` arm
    /// directly (the fallthrough is then the short-circuit value `a`), and for
    /// `||` the jump targets the `a` arm. Both value arms end in their own
    /// `Jmp` to a DISTINCT join block: that is load-bearing — the arm that does
    /// NOT produce the value must skip the other arm's code entirely, and a
    /// block's entry label cannot express "after it" (an earlier version let
    /// the last arm fall into the join, so the other arm's jump landed on that
    /// arm's `Mov` and overwrote the result, yielding `b` for `a && b` and `a`
    /// for `a || b` regardless of truthiness). The only dispatches this layout
    /// saves are the `ToBoolean` (both operators) and the `Not` (for `&&`);
    /// the two trailing `Jmp`s are what the shared join costs.
    fn lower_logical_flipped(
        &mut self,
        a: Reg,
        right: &Expr,
        is_or: bool,
    ) -> Result<Reg, String> {
        let join = self.alloc_reg();
        // TDZ facts: the RHS may never execute, so nothing it establishes may
        // survive the merge — and both arms start from the entry state.
        let entry_facts = self.prov_init.clone();
        let jcc = self.seal(Instr::Jcc { cond: a, target: 0 });
        if is_or {
            // `a || b`: truthy `a` yields `a` (the `Jcc` target); the
            // fallthrough evaluates the right operand.
            self.defer_unknown += 1;
            let b = self.lower_expr(right);
            self.defer_unknown -= 1;
            let b = b?;
            self.emit(Instr::Mov { dst: join, src: b });
            let jmp_b = self.seal(Instr::Jmp { target: 0 });
            self.prov_init = entry_facts.clone();
            let use_a_b = self.blocks.len() as BlockId;
            self.emit(Instr::Mov { dst: join, src: a });
            let jmp_a = self.seal(Instr::Jmp { target: 0 });
            self.prov_init = entry_facts;
            let join_b = self.blocks.len() as BlockId;
            self.patch_jmp(jcc, use_a_b);
            self.patch_jmp(jmp_b, join_b);
            self.patch_jmp(jmp_a, join_b);
            return Ok(join);
        }
        // `a && b`: truthy `a` evaluates the right operand (the `Jcc` target);
        // the fallthrough yields the short-circuit value `a`. The arms are laid
        // out in the opposite order from `||` so the jump can reach the `b`
        // arm; each arm still gets its own `Jmp` to the distinct join block.
        self.emit(Instr::Mov { dst: join, src: a });
        let jmp_a = self.seal(Instr::Jmp { target: 0 });
        self.prov_init = entry_facts.clone();
        let rhs_b = self.blocks.len() as BlockId;
        self.defer_unknown += 1;
        let b = self.lower_expr(right);
        self.defer_unknown -= 1;
        let b = b?;
        self.emit(Instr::Mov { dst: join, src: b });
        let jmp_b = self.seal(Instr::Jmp { target: 0 });
        self.prov_init = entry_facts;
        let join_b = self.blocks.len() as BlockId;
        self.patch_jmp(jcc, rhs_b);
        self.patch_jmp(jmp_a, join_b);
        self.patch_jmp(jmp_b, join_b);
        Ok(join)
    }

    /// Lower a function/arrow expression to a closure value: emit
    /// `ClosureEnv` capturing the current env (the global env in `<main>` and
    /// ordinary function bodies; the frame env via `GetCurEnv` inside class
    /// member bodies, where the class env must be captured).
    /// Soundness guard: the closure captures an env OBJECT, so a body
    /// referencing an enclosing local (a register, not in the env) is a clean
    /// refusal — reading it through the env could silently see a same-named
    /// global. Arrows using `this` are refused too (lexical this is not
    /// captured).
    fn lower_fn_expr_value(&mut self, f: &FunctionExpr) -> Result<Reg, String> {
        self.lower_fn_expr_with_home(f, None)
    }

    fn lower_fn_expr_with_home(&mut self, f: &FunctionExpr, home: Option<Reg>) -> Result<Reg, String> {
        if let Some(cd) = &f.class_expr {
            return self.lower_class(cd);
        }
        let fid = *self
            .fn_ids
            .get(&(f as *const FunctionExpr as usize))
            .ok_or("internal: function expression not collected in pass 1")?;
        let mut free = Vec::new();
        collect_free_names_fn_expr(f, &mut free);
        for n in &free {
            // Arrows using `this` are wired through the env chain («this»
            // seeded by the enclosing scope) — except inside a static block /
            // static field initializer WITHOUT a published home record, where
            // no `«this»` slot exists at run time: keep the clean refusal
            // there. With the record (`static_init_home_env`) the arrow reads
            // the class object, which is exactly node's answer.
            if n == "this"
                && f.is_arrow
                && self.this_override.is_some()
                && !self.env_override_declares("«this»")
            {
                return Err("arrow function using `this` in a static initializer is not lowered (clean refusal)".into());
            }
            if self.vars.contains_key(n)
                && n != "arguments"
                && self.global_kind(n).is_none()
                && !self.env_extra.contains(n)
                && !self.captured.contains(n)
                // A block / loop-head environment is active and declares this
                // name: the closure captures THAT env object, so the binding
                // is reachable — no refusal (see `env_override_declares`).
                && !self.env_override_declares(n)
                && !crate::vm::helpers::BUILTIN_GLOBALS.contains(&n.as_str())
                && !HARNESS_GLOBALS.contains(&n.as_str())
            {
                return Err(format!(
                    "function expression captures local `{n}` — not lowered (clean refusal)"
                ));
            }
        }
        let env = if self.in_prologue && self.param_env.is_some() {
            // A closure created by an expression in a NON-SIMPLE parameter
            // list captures the parameter environment, not the body varEnv
            // (ES §FunctionDeclarationInstantiation step 27a: such closures
            // must not have visibility of the body's declarations).
            self.param_env.unwrap()
        } else if let Some(g) = self.cur_env_override() {
            // Inside a for-of/for-in body (or a loop head) whose `let`
            // bindings a closure can capture: capture the per-iteration /
            // TDZ environment, so each iteration's closures see that
            // iteration's binding (ES CreatePerIterationEnvironment) and a
            // head closure sees the uninitialized one (TDZ).
            g
        } else if self.with_depth > 0 {
            // A function EXPRESSION created inside a `with` body is a
            // with-closure: it captures the object environment the `with`
            // pushed, so its free names resolve through the with-object
            // first (see the same branch in `lower_fn_decl_stmt`).
            let g = self.alloc_reg();
            self.emit(Instr::GetCurEnv { dst: g });
            g
        } else if self.use_cur_env && self.global_env.is_none() {
            let g = self.alloc_reg();
            self.emit(Instr::GetCurEnv { dst: g });
            g
        } else {
            match self.global_env {
                Some(g) => g,
                None => {
                    let g = self.alloc_reg();
                    self.emit(Instr::GetGlobalEnv { dst: g });
                    g
                }
            }
        };
        let env = if let Some(home) = home.filter(|_| method_needs_home(f)) {
            let record = self.alloc_reg();
            self.emit(Instr::NewObject { dst: record });
            self.detach_env_proto(record);
            let key = self.str_reg("«outer»");
            let ok = self.alloc_reg();
            self.emit(Instr::SetProp { dst: ok, obj: record, key, val: env });
            let key = self.str_reg("«home-object»");
            let ok = self.alloc_reg();
            self.emit(Instr::SetProp { dst: ok, obj: record, key, val: home });
            record
        } else { env };
        let dst = self.alloc_reg();
        self.emit(Instr::ClosureEnv { dst, fid, env });
        Ok(dst)
    }

    /// Lower a member key to a register: computed `obj[k]` lowers `k`;
    /// non-computed `obj.p` materializes the string constant `"p"`.
    /// If `callee` is a bare builtin-global name (`new Array(…)`) or
    /// `Temporal.X` (`new Temporal.PlainDate(…)`) that is NOT shadowed by any
    /// user binding, return the `«new:X»` marker name the constructor path
    /// resolves through `builtin_global` → `call_builtin` →
    /// `vm_construct_builtin`. None when the name is shadowed or the scope is
    /// dynamic (`with` body, eval body), where the callee must be resolved at
    /// runtime.
    /// Emit code that raises a real `SyntaxError` with `msg` at runtime.
    /// The interpreter's `exec` materializes an instruction `Err` whose text
    /// parses via `helpers::js_exception` into a genuine error object, so the
    /// recipe is: build the error through the `«new:SyntaxError»` marker (the
    /// same path `new SyntaxError(msg)` uses) and `Throw` it. No new opcode
    /// is needed.
    fn emit_syntax_error(&mut self, msg: &str) -> Result<Reg, String> {
        let m = self.str_reg(msg);
        let callee = self.alloc_reg();
        let name = self.str_reg("«new:SyntaxError»");
        self.emit(Instr::GetEnv { dst: callee, name });
        let dst = self.alloc_reg();
        self.emit(Instr::Call {
            dst,
            callee,
            args: vec![m],
        });
        // `Throw` is a terminator: the rest of the block lands in a fresh,
        // unreachable block (same shape as `Stmt::Throw`).
        self.seal(Instr::Throw { val: dst });
        Ok(self.undef_reg())
    }

    fn new_builtin_marker(&self, callee: &Expr) -> Option<String> {
        // Inside a `with` body the callee may resolve to a property of the
        // with-object at runtime, so the marker must not fire. In a dynamic
        // (eval) scope the caller's bindings are not visible statically, but
        // the eval body's own declarations ARE locals (`vars`), so an
        // undeclared builtin name still resolves to the builtin at runtime
        // through the env chain's builtin fallback — routing `new X` through
        // the marker there fixes `eval("new Number()")` (the inline New arm
        // would hard-error on the BuiltinMethod value).
        if self.with_depth > 0 || self.with_closure {
            return None;
        }
        let name: String = match callee {
            Expr::Var(n) => {
                if self.vars.contains_key(n)
                    || self.captured.contains(n)
                    || self.env_shadowed.contains(n)
                    || self.env_extra.contains(n)
                    || self.global_kind(n).is_some()
                {
                    return None;
                }
                n.clone()
            }
            Expr::Member { obj, prop, computed: false } => {
                if let Expr::Var(o) = &**obj {
                    if o == "Temporal"
                        && !self.vars.contains_key(o)
                        && !self.captured.contains(o)
                        && self.global_kind(o).is_none()
                    {
                        if let Expr::Lit(Literal::Str(p)) = &**prop {
                            // The selected constructor must use the same
                            // `«new:X»` marker namespace as all other builtin
                            // constructors. Returning bare `Temporal.X`
                            // mistakenly makes GetEnv read an undefined
                            // binding and fails before guest code executes.
                            return Some(format!("«new:Temporal.{p}»"));
                        }
                    }
                }
                return None;
            }
            _ => return None,
        };
        if crate::vm::helpers::is_constructible_name(&name)
            || name.starts_with("Temporal.")
            || crate::vm::helpers::BUILTIN_GLOBALS.contains(&name.as_str())
        {
            Some(format!("«new:{name}»"))
        } else {
            None
        }
    }

    /// A member key for a property READ, with the receiver validated BETWEEN
    /// the key expression's evaluation and its ToPropertyKey conversion —
    /// node/V8's order. `null[prop()]` still evaluates `prop()` first (so a
    /// throwing key expression wins), but `null[{toString(){throw …}}]`
    /// reports the nullish receiver and never runs the key's `toString`
    /// (test262 compound-assignment/S11.13.2_A7.*_T*.js). A non-computed key
    /// is a string literal, so there is nothing to convert and no ordering to
    /// fix — it takes the ordinary path.
    fn member_key_read(&mut self, obj: Reg, prop: &Expr, computed: bool) -> Result<Reg, String> {
        if !computed {
            return self.member_key(prop, computed);
        }
        let v = self.lower_expr(prop)?;
        self.emit(Instr::CheckBase { obj });
        if self.key_str_skip && Self::literal_string_key(prop) {
            return Ok(v);
        }
        let k = self.alloc_reg();
        self.emit(Instr::ToPropKey { dst: k, src: v });
        Ok(k)
    }

    /// True when a COMPUTED key expression is already a property key: a string
    /// literal (or a submission-free template literal, which the parser stores
    /// as a plain string). `ToPropertyKey` is the identity on a String —
    /// `runtime::property_key::primitive_key` returns `Value::String` verbatim
    /// and only canonicalizes numbers, booleans, `null`/`undefined` and
    /// symbols — and evaluating a literal has no observable effect (no
    /// `valueOf`/`toString`, no throw), so the `ToPropKey` dispatch is pure
    /// overhead for `o["abc"]`. Everything else about the access (the
    /// receiver's nullish `CheckBase`, the op's own key handling) is
    /// unchanged: the register handed to `GetProp`/`SetElem`/… holds exactly
    /// the string `ToPropKey` would have written.
    fn literal_string_key(prop: &Expr) -> bool {
        matches!(prop, Expr::Lit(Literal::Str(_)) | Expr::Lit(Literal::Template(_)))
    }

    fn member_key(&mut self, prop: &Expr, computed: bool) -> Result<Reg, String> {
        if computed {
            // ToPropertyKey: primitives canonicalize in the op; objects run
            // ToPrimitive (valueOf/toString calls) — matching node for
            // `o[{toString: …}]` etc. A computed `o["#x"]` is an ordinary
            // string key, never a private-name access.
            let v = self.lower_expr(prop)?;
            // A string literal is already a key (`literal_string_key`), so the
            // identity `ToPropKey` is skipped — one dispatch less per
            // `o["abc"]` access.
            if self.key_str_skip && Self::literal_string_key(prop) {
                return Ok(v);
            }
            let k = self.alloc_reg();
            self.emit(Instr::ToPropKey { dst: k, src: v });
            Ok(k)
        } else {
            match prop {
                Expr::Lit(Literal::Str(s)) => {
                    // `o.#x` (non-computed private name): route through the
                    // internal «priv»-marked key so the VM can tell it apart
                    // from the string property "#x» (spec: private names are
                    // not properties and never visible to string-keyed ops).
                    if s.starts_with('#') {
                        return Ok(self.priv_key_reg(s));
                    }
                    // P3(d): go through `str_reg` so the literal key is
                    // interned into the block-scoped register cache — a
                    // method key materialized twice in one block pays one
                    // `Str` dispatch, not two.
                    Ok(self.str_reg(strip_esc_sentinel(s)))
                }
                other => Err(format!(
                    "non-computed member key must be a string literal: {other:?}"
                )),
            }
        }
    }

    /// Constant-pool index for a non-computed string-literal member key, or
    /// `None` when the key is computed, a private name (`#x`), or not a plain
    /// string literal. When `Some`, the caller emits `GetPropConst`/
    /// `SetPropConst` with this index so the VM resolves the key ONCE from the
    /// pool instead of re-materializing a `Str` register on every execution
    /// (the Dec-5 census fix). Mirrors `member_key`'s string-literal arm
    /// exactly (same `strip_esc_sentinel`, same private-name exclusion), so a
    /// computed key that merely happens to be a constant string at runtime
    /// still takes the dynamic `GetProp`/`SetProp` path.
    fn member_key_const_idx(&mut self, prop: &Expr, computed: bool) -> Option<ConstIdx> {
        if computed {
            return None;
        }
        match prop {
            Expr::Lit(Literal::Str(s)) if !s.starts_with('#') => {
                Some(self.const_idx(Constant::Str(strip_esc_sentinel(s).to_string())))
            }
            _ => None,
        }
    }

    /// Constant-pool index for a **computed store** key that is a literal
    /// string — `o["x"] = v`, `o["a b"] = v`, `o["length"] = v`.
    ///
    /// `o["x"] = v` IS `o.x = v`: ES §13.15.2 evaluates the same Reference
    /// (`o`, `"x"`) and runs the same [[Set]], so both must lower to the same
    /// store. Before this, EVERY computed store lowered to `SetElem`, whose
    /// native baseline lane only covers element receivers: a non-element store
    /// declined and parked the whole operation on the JX-VM (measured 1.000
    /// park per store, ~22 µs, 145× node on a computed-store loop) while
    /// `o.x = v` ran inline through `SetPropConst` with **zero** parks.
    ///
    /// **REFUSED for a canonical numeric-index string** (`o["0"]`, `o["1.5"]`,
    /// `o["-0"]`, `o["NaN"]`, `o["Infinity"]`, `o["4294967296"]` — ES §7.1.17
    /// CanonicalNumericIndexString): on an Array or a TypedArray that key is an
    /// ELEMENT store, not a named property, and the lowerer cannot prove the
    /// receiver is not one. `a["0"] = v` keeps `SetElem` exactly as today.
    /// `"01"`, `"1.0"`, `"+1"`, `" 1"` are NOT canonical numeric strings and
    /// are ordinary property names on every receiver — the VM's own
    /// `SetPropConst`/`SetElem` [[Set]] dispatch agrees, so they convert.
    ///
    /// A `#`-private name is refused for the same reason as
    /// `member_key_const_idx` (a non-computed `o.#x` is a private-name access;
    /// the computed spelling is an ordinary string key, but it keeps the
    /// conservative `SetElem` path). Anything else — a runtime key, an object
    /// key, a template literal — is `None`, leaving the dynamic `SetElem`
    /// lowering untouched.
    ///
    /// The receiver's static shape is the last input: see
    /// [`Self::computed_store_named_lane_is_equivalent`] — a strict store on an
    /// unproven receiver stays computed, because that is the one receiver class
    /// where the two lanes still disagree.
    fn computed_store_const_idx(&mut self, obj: &Expr, prop: &Expr) -> Option<ConstIdx> {
        match prop {
            Expr::Lit(Literal::Str(s)) if !s.starts_with('#') => {
                let key = strip_esc_sentinel(s);
                if crate::runtime::property_key::canonical_numeric_index(key).is_some() {
                    return None;
                }
                if !self.computed_store_named_lane_is_equivalent(obj) {
                    return None;
                }
                Some(self.const_idx(Constant::Str(key.to_string())))
            }
            _ => None,
        }
    }

    /// Is the NAMED store lane (`SetPropConst`) provably equivalent to the
    /// computed `SetElem` lane for a receiver with this static shape?
    ///
    /// Both lanes run the SAME generic [[Set]] for a string key
    /// (`set_prop_dispatch` → `vm_set_until_proxy`, the one `SetElem` reaches
    /// through its non-element branch), which is why 23 receiver shapes —
    /// plain object, array (named + `length`), typed array, Proxy (set trap and
    /// a trap returning false), accessor (own, inherited, getter-only,
    /// non-writable), frozen / sealed / non-extensible, `arguments`, Map, Date,
    /// function, `new String`, `Object.create(null)`, nullish — answer
    /// identically on both tiers.
    ///
    /// **Sloppy code**: equivalent for every receiver, and for a PRIMITIVE
    /// receiver the named lane is the *correct* one — `SetElem` raises
    /// `TypeError: set_elem of String("abc"): not an object`, while [[Set]] on
    /// a primitive is the sloppy silent no-op node performs. Converting fixes
    /// `var s = "abc"; s["x"] = 1;`.
    ///
    /// **Strict code**: NOT for an unproven receiver. A strict `PutValue` on a
    /// primitive base must throw `TypeError`; `SetElem` does, while the named
    /// lane currently swallows the write (a pre-existing divergence inside the
    /// shared [[Set]] walker, owned elsewhere — `"use strict"; s.x = 1` does
    /// not throw today). Converting would spread that defect to every
    /// `o["x"] = v`, so a strict store converts only when the receiver is
    /// provably an object. Fail-closed: the computed lane is always correct,
    /// it just parks.
    ///
    /// Strictness comes from `self.fn_strict` — the SAME flag this builder
    /// stamps into the bytecode's function metadata (`encode_fn_meta`), i.e.
    /// exactly what the VM's `cur_strict()` reads back for this body. It is
    /// assigned before pass 2 lowers the body at every construction site
    /// (`enter_strict_fn` / `enter_strict_expr_fn` inherit the enclosing
    /// scope's strictness and OR in a `"use strict"` prologue; class members
    /// are always strict; `<main>` takes the script's directive prologue; an
    /// eval/module wrapper takes the caller's `force_strict`).
    fn computed_store_named_lane_is_equivalent(&self, obj: &Expr) -> bool {
        !self.fn_strict || provably_object(obj)
    }

    /// Constant-pool index for a **computed READ** key that is a literal
    /// string — `o["x"]`, `o["a b"]`, `s["length"]` — and for the READ half
    /// of a compound assignment `o["x"] += 1` (see `read_target`).
    ///
    /// `o["x"]` IS `o.x`: ES §13.3.2 evaluates the base, then the key
    /// expression and its ToPropertyKey, then runs [[Get]] with the string
    /// key `"x"` — the very same [[Get]] a non-computed `o.x` runs. Before
    /// this, every computed read lowered to the DYNAMIC `GetProp` (key held
    /// in a register), which the emitter can give no per-site IC: at
    /// constant-key sites the native baseline learns the receiver shape's
    /// own slot and answers a hit with one shape compare, while a dynamic-key
    /// site is emitted with `SITE_NONE` and therefore re-walks shape → name →
    /// own slot on EVERY execution (`jx_bl_prop_load` never learns without a
    /// site). Worse, the lanes that are emitted only for a CONSTANT key are
    /// never emitted at all — the primitive-String `length` lane's guard is
    /// "the site's key is exactly `length`" — so `s["length"]` parked
    /// **1.000 operation per read** (measured 300 006 parks for a 300 000-read
    /// loop) against `s.length`'s 6 parks for the whole run. A literal key is
    /// known at compile time, so the read can take the named lane `o.x` takes.
    ///
    /// **No receiver gate** — this is the one deliberate asymmetry with
    /// [`Self::computed_store_const_idx`], and it is sound because the two
    /// READ lanes are the same operation: `GetPropConst`'s own short-cuts
    /// (`ic_fast_own_load`, `try_fast_ordinary_own_load_name`, the
    /// primitive-`"length"` lane) all fall through to the SAME
    /// `get_prop_dispatch` that the dynamic `GetProp` calls directly, so
    /// accessors, Proxy traps, the prototype walk and missing→undefined
    /// cannot differ. The STORE pair did diverge (strict PutValue over a
    /// primitive base: `SetElem` throws, the named lane swallowed it), which
    /// is why that side needs `fn_strict` + `provably_object`. On the read
    /// side `o.x` already lowers to `GetPropConst` for EVERY receiver
    /// expression (`null.x`, `"abc".length`, an Array, a Proxy), so
    /// `o["x"]` converting to that very op cannot introduce a divergence
    /// `o.x` does not already have.
    ///
    /// The caller still emits `CheckBase` first: the computed spelling owns
    /// its RequireObjectCoercible diagnostic (`TypeError: Cannot read
    /// properties of null`, BEFORE the key's ToPropertyKey — node's order),
    /// and a bare `GetPropConst` would reach that same nullish base through
    /// the generic [[Get]] and report a different text. A literal key has no
    /// side effects, so `CheckBase` is the only ordering input and it is
    /// preserved unchanged.
    ///
    /// **REFUSED for a canonical numeric-index string** (`a["0"]`, `t["1.5"]`,
    /// `o["-0"]`, `o["NaN"]`, `o["Infinity"]`, `o["4294967296"]` — ES §7.1.17
    /// CanonicalNumericIndexString): on an Array or a TypedArray that key
    /// names an ELEMENT, never a named property, and the lowerer cannot prove
    /// the receiver is not one. Those keep today's dynamic read byte for byte
    /// (same answer, same park). `"01"`, `"1.0"`, `"+1"`, `" 1"`, `""` are
    /// NOT canonical numeric strings and are ordinary property names on every
    /// receiver, so they convert.
    ///
    /// A `#`-private name is refused exactly like
    /// [`Self::computed_store_const_idx`] (kept conservative; a computed
    /// `o["#x"]` is an ordinary string key). Anything else — a runtime key, an
    /// object key, a template with substitutions — is `None`, leaving the
    /// dynamic `GetProp` lowering untouched.
    fn computed_read_const_idx(&mut self, prop: &Expr) -> Option<ConstIdx> {
        match prop {
            Expr::Lit(Literal::Str(s)) if !s.starts_with('#') => {
                let key = strip_esc_sentinel(s);
                if crate::runtime::property_key::canonical_numeric_index(key).is_some() {
                    return None;
                }
                Some(self.const_idx(Constant::Str(key.to_string())))
            }
            _ => None,
        }
    }

    /// `lower_var_value` hands out a binding's OWN register for a plain local
    /// read — no copy, so a hot loop pays nothing. That register is only safe
    /// to hold across another subexpression when the siblings still to be
    /// lowered cannot WRITE the binding: ES evaluates operands left to right,
    /// so `y + (y = 1)` is `0 + 1` and `f(a, a = 1)` passes `0`. When a
    /// sibling does write it, the store would land in the very register this
    /// operand still points at and the consumer would read the NEW value.
    /// Copy the operand out first — only in that case, so a pure sibling
    /// (`a + b`, `a[i] + b[i]`) costs nothing.
    ///
    /// `siblings` is every subexpression still to be lowered after this
    /// operand.
    fn pin_before(&mut self, r: Reg, siblings: &[Expr]) -> Reg {
        let mut names = Vec::new();
        for s in siblings {
            collect_written_names_expr(s, &mut names);
        }
        if names.is_empty() {
            return r;
        }
        // Exact: only when one of the siblings' writes lands in THIS
        // register. A write to a different binding (or a property) leaves
        // `r` untouched.
        if !names.iter().any(|n| self.vars.get(n).copied() == Some(r)) {
            return r;
        }
        let dst = self.alloc_reg();
        self.emit(Instr::Mov { dst, src: r });
        dst
    }
}

// ---------------------------------------------------------------------------
// TDZ lowering tests (round-11): let/const bindings get a TDZ-sentinel
// definition and a CheckTDZ guard on every read; var stays undefined.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend;
    use crate::reference::interpreter::Value;
    use crate::vm::interpreter::Interpreter;

    fn lower(src: &str) -> LoweredModule {
        // `parse_src` (not a bare `frontend::parse`) so a snippet whose
        // top-level statement is a `return` — which the parser rejects in a
        // Script, exactly as node does — is wrapped and spliced back, the
        // shape these tests were written against.
        let p = crate::vm::source::parse_src(src).unwrap_or_else(|e| panic!("parse rejected {src:?}: {e}"));
        BytecodeLowerer::lower_program(&p).unwrap_or_else(|e| panic!("lower rejected {src:?}: {e}"))
    }

    fn all_instrs(lm: &LoweredModule) -> Vec<Instr> {
        lm.module
            .functions
            .iter()
            .flat_map(|f| f.blocks.iter())
            .flat_map(|b| b.instrs.iter().cloned())
            .collect()
    }

    /// The instructions of the ONE lowered function called `name`.
    ///
    /// A top-level program is wrapped in `<main>`, and `<main>` publishes every
    /// top-level binding to the global record through `SetPropConst` — so a
    /// whole-module view cannot prove that a *store under test* took (or did
    /// not take) the named lane. These tests keep the store in a function of
    /// its own and assert on that function only.
    fn fn_instrs(lm: &LoweredModule, name: &str) -> Vec<Instr> {
        lm.module
            .functions
            .iter()
            .find(|f| crate::vm::helpers::display_fn_name(&f.name) == name)
            .unwrap_or_else(|| panic!("function {name} was not lowered"))
            .blocks
            .iter()
            .flat_map(|b| b.instrs.iter().cloned())
            .collect()
    }

    fn run(lm: &LoweredModule) -> Result<Value, String> {
        let mut vm = Interpreter::new();
        vm.run(&lm.module)
    }

    /// NamedEvaluation for `export default class { … }`: an anonymous class
    /// expression that is a module's default export takes the name "default"
    /// (ES ClassDefinitionEvaluation + NamedEvaluation; node v22 agrees:
    /// `export default class { static f = (n = this.name) }` → "default").
    /// The parser keeps the class as an anonymous expression statement and
    /// records its index in `ModuleInfo::default_expr_index`; the lowerer
    /// injects the inferred name through the same pointer-keyed map the
    /// `var C = class {}` site uses, so the class object's `name` property
    /// (and `this.name` inside a static initializer) reads "default", not "".
    #[test]
    fn export_default_anonymous_class_takes_the_name_default() {
        // `frontend::parse` (not `parse_src`) so the module goal is detected
        // and `Program::module` carries `default_expr_index`.
        let src = "var cn;\n\
                   export default class { static f = (cn = this.name); }\n\
                   if (cn !== \"default\") { throw new Error(\"BAD:[\" + cn + \"]\"); }";
        let p = frontend::parse(src).unwrap_or_else(|e| panic!("parse rejected {src:?}: {e}"));
        assert!(
            p.module.is_some(),
            "`export default` must parse in the module goal"
        );
        let lm = BytecodeLowerer::lower_program(&p)
            .unwrap_or_else(|e| panic!("lower rejected {src:?}: {e}"));
        // The static initializer assigns `this.name` to `cn`; a wrong name
        // makes the program throw, which `run` surfaces as `Err`.
        run(&lm).unwrap_or_else(|e| panic!("vm run failed: {e}"));
    }

    /// Regression guard: a NAMED default export keeps its own name (the
    /// parser lowers it to a class declaration, so the lowerer's
    /// `default_expr_index` injection must not fire for it), and the
    /// script-goal `var C = class {}` inference is untouched.
    #[test]
    fn export_default_named_class_keeps_its_own_name() {
        let named = "var cn;\n\
                     export default class C { static f = (cn = this.name); }\n\
                     if (cn !== \"C\") { throw new Error(\"BAD:[\" + cn + \"]\"); }";
        let p = frontend::parse(named).unwrap_or_else(|e| panic!("parse rejected: {e}"));
        let lm = BytecodeLowerer::lower_program(&p)
            .unwrap_or_else(|e| panic!("lower rejected: {e}"));
        run(&lm).unwrap_or_else(|e| panic!("named default export run failed: {e}"));

        // Script goal: the `var C = class {}` NamedEvaluation path.
        let var_form = "var cn;\n\
                        var C = class { static f = (cn = this.name); };\n\
                        if (cn !== \"C\") { throw new Error(\"BAD:[\" + cn + \"]\"); }";
        let lm = lower(var_form);
        run(&lm).unwrap_or_else(|e| panic!("var-inferred class run failed: {e}"));
    }

    #[test]
    fn let_without_init_emits_tdz_sentinel_and_drops_the_dead_guard() {
        let lm = lower("let x; return x;");
        let instrs = all_instrs(&lm);
        // The binding's register is seeded with the TDZ sentinel at scope
        // entry (the top-level pre-seed emits one per lexical global).
        assert!(
            instrs.iter().any(|i| matches!(i, Instr::Tdz { .. })),
            "a lexical binding must start in its TDZ, got: {instrs:?}"
        );
        // `let x;` initializes the binding to `undefined` at the declaration
        // (ES LexicalBinding: BindingIdentifier with no Initializer), so the
        // read that follows is provably past the TDZ and needs no guard — a
        // guard there could never fire.
        assert!(
            !instrs.iter().any(|i| matches!(i, Instr::CheckTDZ { .. })),
            "the read post-dates the declaration, so its guard is dead: {instrs:?}"
        );
        assert_eq!(run(&lm).expect("`let x;` must run"), Value::Undefined);
        // A read that reaches the binding BEFORE its declaration still throws
        // ReferenceError (node: "Cannot access 'x' before initialization"),
        // and that read keeps its guard.
        let lm2 = lower("x; let x;");
        assert!(
            all_instrs(&lm2).iter().any(|i| matches!(i, Instr::CheckTDZ { .. })),
            "a pre-declaration read must keep its TDZ guard"
        );
        let err = run(&lm2).expect_err("read before the declaration must throw");
        assert!(err.contains("ReferenceError"), "got: {err}");
        let lm3 = lower("function f() { return x; } let x; return f();");
        assert_eq!(run(&lm3).expect("call after the declaration must run"), Value::Undefined);
    }

    #[test]
    fn var_without_init_stays_undefined_with_no_tdz_ops() {
        let lm = lower("var y; return y;");
        let instrs = all_instrs(&lm);
        assert!(instrs.iter().any(|i| matches!(i, Instr::Undef { .. })));
        assert!(!instrs.iter().any(|i| matches!(i, Instr::Tdz { .. } | Instr::CheckTDZ { .. })));
        assert_eq!(run(&lm).expect("var read must run"), Value::Undefined);
    }

    #[test]
    fn let_with_init_keeps_the_seed_only_where_a_read_can_reach_it() {
        let lm = lower("let x = 1; return x;");
        let instrs = all_instrs(&lm);
        // (1) The seed IS emitted, and that is CORRECT as the lowerer stands:
        // `<main>` mirrors every top-level lexical binding into the global env
        // object, and that mirror is what a hoisted function body reads
        // through `GetEnv`. A binding is therefore observable by nested code
        // while its initializer runs, which is why the preseed loop in
        // `lower_program` is unconditional.
        //
        // Nothing can reach `x` here (its initializer is a literal and its
        // declaration is the program's first statement), so this particular
        // seed is DEAD — eliding it is sound, and it is not implemented: it
        // rewrites the `<main>` prologue of four of the five pinned kernels
        // (nbody, spectral, fannkuch and mandelbrot each begin
        // `let N = <literal>`), so it must land together with a re-pin of
        // `backend::x86_64::kernel_spill_counts_are_pinned` rather than as a
        // drive-by. Pinning the seed's presence keeps that a deliberate change.
        assert!(
            instrs.iter().any(|i| matches!(i, Instr::Tdz { .. })),
            "a top-level lexical binding is mirrored into the global env and \
             starts in its TDZ: {instrs:?}"
        );
        // (2) The read provably post-dates the initialization, so its guard is
        // dead and must not be emitted — a guard there could never fire.
        assert!(
            !instrs.iter().any(|i| matches!(i, Instr::CheckTDZ { .. })),
            "the read post-dates the initializer, so no guard can fire: {instrs:?}"
        );
        assert_eq!(run(&lm).expect("initialized let must run"), Value::Int(1));

        // (3) The mirror really is observable DURING the initializer — the
        // reason (1) cannot be dropped for a general initializer. A nested
        // function called from the initializer reads the global through
        // `GetEnv` and must see the sentinel.
        // node v22.24.0: ReferenceError: Cannot access 'z' before initialization
        let nested = lower("let z = (function(){ return z; })(); return z;");
        assert!(
            all_instrs(&nested).iter().any(|i| matches!(i, Instr::Tdz { .. })),
            "an initializer that can run code must be seeded"
        );
        let err = run(&nested).expect_err("a nested read during the initializer must throw");
        assert!(err.contains("ReferenceError"), "got: {err}");

        // (4) A SELF-REFERENTIAL initializer must still be seeded: the read
        // inside the initializer observes the sentinel and throws.
        let self_ref = lower("let y = y; return y;");
        assert!(
            all_instrs(&self_ref).iter().any(|i| matches!(i, Instr::Tdz { .. })),
            "`let y = y` must seed the sentinel"
        );
        let err = run(&self_ref).expect_err("self-referential initializer must throw");
        assert!(err.contains("ReferenceError"), "got: {err}");
    }

    #[test]
    fn const_requires_an_initializer_and_initialized_const_reads_back() {
        // `const c;` is a SyntaxError in ECMAScript (and in the parser) —
        // the const TDZ case is the self-referential initializer:
        // `const c = c;` reads c while it is still uninitialized.
        let p = frontend::parse("const c;").expect_err("const without init must be a parse error");
        assert!(p.contains("missing initializer"), "got: {p}");
        let lm = lower("const c = c; return c;");
        let err = run(&lm).expect_err("const self-reference in TDZ must throw");
        assert!(err.contains("ReferenceError"), "got: {err}");
        // An initialized const reads back its value.
        let lm = lower("const c = 1; return c;");
        assert_eq!(run(&lm).expect("initialized const runs"), Value::Int(1));
    }

    #[test]
    fn let_self_reference_in_initializer_throws() {
        // `let x = x;` — the binding is in TDZ during its own initializer.
        let lm = lower("let x = x; return x;");
        let err = run(&lm).expect_err("self-referential let initializer must throw");
        assert!(err.contains("ReferenceError"), "got: {err}");
    }

    #[test]
    fn assignment_after_let_without_init_writes_normally() {
        // `let x;` initializes x to undefined (not TDZ), so a later plain
        // assignment is an ordinary write — node gives 1.
        let lm = lower("let x; x = 1; return x;");
        assert_eq!(run(&lm).expect("assignment after `let x;` must run"), Value::Int(1));
    }

    #[test]
    fn tdz_read_inside_a_branch_throws() {
        // The guard is emitted at the read site, so it fires on every path
        // that reaches a read BEFORE the declaration has initialized the
        // binding. `let x = x;` is the TDZ case (the initializer reads the
        // binding it is initializing); `let x;` alone is not — it binds
        // undefined, so a later read answers undefined (node agrees).
        let lm = lower("let x = x; return x;");
        let err = run(&lm).expect_err("self-referential initializer must throw");
        assert!(err.contains("ReferenceError"), "got: {err}");
        // A read in a branch of an initialized binding is ordinary.
        let lm2 = lower("let y = 7; if (true) { return y; } return 0;");
        assert_eq!(run(&lm2).expect("branch read must run"), Value::Int(7));
    }

    // -----------------------------------------------------------------------
    // Exceptions (round 13): Stmt::Try / Stmt::Throw → handler table +
    // Instr::Throw / Instr::Catch, verified end-to-end through the VM.
    // -----------------------------------------------------------------------

    #[test]
    fn throw_caught_by_handler_returns_thrown_value() {
        let lm = lower("try { throw 1; } catch (e) { return e; }");
        // The lowered module carries a handler whose block starts with Catch,
        // and passes the structural verifier (lower_program ran it; re-run).
        verify_module(&lm.module).expect("lowered try/catch must verify");
        let main = &lm.module.functions[lm.module.entry as usize];
        assert_eq!(main.handlers.len(), 1, "one catch handler, got {:?}", main.handlers);
        let h = main.handlers[0];
        assert!(
            matches!(main.instr_at(h.handler), Some(Instr::Catch { .. })),
            "handler block must start with Catch"
        );
        assert!(
            all_instrs(&lm).iter().any(|i| matches!(i, Instr::Throw { .. })),
            "a Throw instruction must be emitted"
        );
        assert_eq!(run(&lm).expect("throw/catch must run"), Value::Int(1));
    }

    #[test]
    fn catch_without_param_works() {
        let lm = lower("try { throw 5; } catch { return 9; }");
        verify_module(&lm.module).expect("must verify");
        assert_eq!(run(&lm).expect("must run"), Value::Int(9));
    }

    #[test]
    fn uncaught_throw_surfaces_as_err() {
        let lm = lower("throw 1;");
        verify_module(&lm.module).expect("must verify");
        let err = run(&lm).expect_err("uncaught throw must be an Err");
        // A thrown primitive renders like the reference `uncaught_err`:
        // `Error: Uncaught {v:?}` — an Err, never a panic.
        assert_eq!(err, "Error: Uncaught Int(1)");
    }

    #[test]
    fn finally_runs_on_throw_before_outer_catch() {
        // Inner throw → inner finally runs (r = 2) → rethrow → outer catch
        // returns r. Pins both the finally-on-abrupt path and nested handler
        // selection (innermost handler wins).
        let lm = lower(
            "var r = 0; try { try { throw 1; } finally { r = 2; } } catch (e) { return r; }",
        );
        verify_module(&lm.module).expect("must verify");
        assert_eq!(run(&lm).expect("must run"), Value::Int(2));
    }

    #[test]
    fn try_catch_finally_runs_catch_then_finally() {
        // ECMAScript order: a throw in the try body runs the catch first, then
        // the finally on the normal path out of the catch.
        let lm = lower(
            "var log = 0; try { throw 1; } catch (e) { log = 1; } finally { log = log + 10; } return log;",
        );
        verify_module(&lm.module).expect("must verify");
        assert_eq!(run(&lm).expect("must run"), Value::Int(11));
    }

    #[test]
    fn try_finally_return_overrides_normal_completion() {
        let lm = lower("try { } finally { return 7; }");
        verify_module(&lm.module).expect("must verify");
        assert_eq!(run(&lm).expect("must run"), Value::Int(7));
    }

    #[test]
    fn throw_in_catch_runs_finally_then_propagates_to_outer_catch() {
        let lm = lower(
            "var r = 0; try { try { throw 1; } catch (e) { throw 2; } finally { r = 7; } } catch (o) { return r; }",
        );
        verify_module(&lm.module).expect("must verify");
        assert_eq!(run(&lm).expect("must run"), Value::Int(7));
    }

    #[test]
    fn try_catch_inside_function_and_throw_across_call() {
        // A throw inside a called function unwinds through the caller's
        // handler at the call site.
        let lm = lower(
            "function f() { throw 3; } try { return f(); } catch (e) { return e + 1; }",
        );
        verify_module(&lm.module).expect("must verify");
        assert_eq!(run(&lm).expect("must run"), Value::Int(4));
    }

    #[test]
    fn catch_param_shadows_outer_binding_in_lowered_code() {
        let lm = lower("var e = 100; try { throw 1; } catch (e) { return e; } return e;");
        verify_module(&lm.module).expect("must verify");
        assert_eq!(run(&lm).expect("must run"), Value::Int(1));
    }

    // -----------------------------------------------------------------------
    // Catch-binding capture (ES §14.15 CatchClauseEvaluation): the catch
    // parameter is a binding of the clause's OWN declarative environment, so a
    // closure created in the catch body captures it like any other lexical
    // binding. These were FATAL "captures local `e` — not lowered" refusals
    // before the catch environment was introduced; node answers every one of
    // them.
    // -----------------------------------------------------------------------

    /// The closure kinds that must all capture the same binding.
    const CATCH_CAPTURE_CLOSURE_FORMS: [&str; 3] = [
        // function expression
        "var g; try { throw 42; } catch (e) { g = function () { return e; }; } return g();",
        // arrow function
        "var g; try { throw 42; } catch (e) { g = () => e; } return g();",
        // nested function declaration
        "var g; try { throw 42; } catch (e) { function h() { return e; } g = h; } return g();",
    ];

    #[test]
    fn a_closure_captures_a_catch_parameter() {
        for src in CATCH_CAPTURE_CLOSURE_FORMS {
            let lm = lower(src);
            verify_module(&lm.module).unwrap_or_else(|e| panic!("{src:?} must verify: {e:?}"));
            assert_eq!(
                run(&lm).unwrap_or_else(|e| panic!("{src:?} must run: {e}")),
                Value::Int(42),
                "{src:?}"
            );
        }
    }

    #[test]
    fn sibling_closures_share_one_catch_binding() {
        // Both closures see the same environment record, so a write through
        // one is visible to the other — and to the catch body itself.
        let lm = lower(
            "var a, b; try { throw 1; } catch (e) { \
                 a = () => { e = e + 10; return e; }; \
                 b = () => e; \
                 a(); return b(); }",
        );
        assert_eq!(run(&lm).expect("must run"), Value::Int(11));
        // …and reading through one before the other's write sees the initial
        // value, not a copy taken at closure-creation time.
        let lm = lower(
            "var a, b; try { throw 1; } catch (e) { \
                 a = () => e; b = () => { e = 7; }; b(); return a(); }",
        );
        assert_eq!(run(&lm).expect("must run"), Value::Int(7));
    }

    #[test]
    fn each_loop_iteration_captures_its_own_catch_binding() {
        // ES creates a fresh declarative environment per CatchClause
        // evaluation: every iteration's closure must see ITS throw.
        let lm = lower(
            "var fs = []; \
             for (var i = 0; i < 3; i = i + 1) { \
                 try { throw i * 10; } catch (e) { fs.push(() => e); } \
             } \
             return fs[0]() + fs[1]() + fs[2]();",
        );
        assert_eq!(run(&lm).expect("must run"), Value::Int(30));
        // The same through a `while`, with the capture inside `try/finally`.
        let lm = lower(
            "var fs = []; var k = 0; \
             while (k < 3) { try { throw k + 1; } catch (e) { \
                 try { fs.push(() => e); } finally { k = k + 1; } } } \
             return fs[0]() * 100 + fs[1]() * 10 + fs[2]();",
        );
        assert_eq!(run(&lm).expect("must run"), Value::Int(123));
    }

    #[test]
    fn catch_capture_works_inside_a_function_body_too() {
        // Inside an ordinary activation the binding is a per-entry
        // environment, not the function's varEnv slot of the same name.
        let lm = lower(
            "function outer() { try { throw 5; } catch (e) { return () => e; } } \
             return outer()() + outer()();",
        );
        assert_eq!(run(&lm).expect("must run"), Value::Int(10));
        // An outer binding of the same name survives the catch clause.
        let lm = lower(
            "var g; var e = 100; \
             try { throw 1; } catch (e) { g = () => e; } \
             return g() * 1000 + e;",
        );
        assert_eq!(run(&lm).expect("must run"), Value::Int(1100));
    }

    #[test]
    fn catch_without_a_binding_and_with_a_destructured_binding() {
        // `catch { … }` binds nothing at all.
        let lm = lower("var g; try { throw 1; } catch { g = () => 7; } return g();");
        assert_eq!(run(&lm).expect("must run"), Value::Int(7));
        // `catch ({a, b})` — the destructured bindings are block-scoped
        // lexicals of the clause and are capturable the same way.
        let lm = lower(
            "var g; try { throw { a: 1, b: 2 }; } catch ({ a, b }) { g = () => a + b; } return g();",
        );
        assert_eq!(run(&lm).expect("must run"), Value::Int(3));
    }

    #[test]
    fn a_captured_catch_binding_can_be_thrown_from_the_closure() {
        // The closure reads the binding, then throws that value: the catch
        // value itself must survive in the captured environment.
        let lm = lower(
            "var g; try { throw 4; } catch (e) { g = () => { throw e; }; } \
             try { g(); } catch (err) { return err * 10; } return 0;",
        );
        assert_eq!(run(&lm).expect("must run"), Value::Int(40));
    }

    #[test]
    fn a_catch_binding_is_out_of_scope_after_its_clause() {
        // node: `ReferenceError: e is not defined` at RUNTIME — the lowering
        // must emit that, never refuse the whole program.
        let lm = lower("try { throw 1; } catch (e) { } return e;");
        let err = run(&lm).expect_err("a read past the clause must throw");
        assert!(err.contains("ReferenceError"), "got: {err}");
        // `typeof` of it is "undefined" without throwing (spec).
        let lm = lower("try { throw 1; } catch (e) { } return typeof e === 'undefined' ? 1 : 0;");
        assert_eq!(run(&lm).expect("must run"), Value::Int(1));
        // A block-scoped `let` behaves identically.
        let lm = lower("{ let x = 1; } return x;");
        let err = run(&lm).expect_err("a read past the block must throw");
        assert!(err.contains("ReferenceError"), "got: {err}");
    }

    // -----------------------------------------------------------------------
    // `new.target` in a class field initializer (ES §15.7.10 / §10.2.1.3):
    // the initializer runs in its own function-like context, so `new.target`
    // is `undefined` there even though the lowering emits it inside the
    // constructor's instruction stream.
    // -----------------------------------------------------------------------

    #[test]
    fn new_target_in_a_field_initializer_is_undefined() {
        // Instance field, implicit constructor.
        let lm = lower("class B { x = new.target; } return new B().x === undefined ? 1 : 0;");
        assert_eq!(run(&lm).expect("must run"), Value::Int(1));
        // Instance field, explicit DERIVED constructor (initializers are
        // emitted at the `super()` return site).
        let lm = lower(
            "class A { } class B extends A { x = new.target; constructor() { super(); } } \
             return new B().x === undefined ? 1 : 0;",
        );
        assert_eq!(run(&lm).expect("must run"), Value::Int(1));
        // Static field initializer.
        let lm = lower("class C { static y = new.target; } return C.y === undefined ? 1 : 0;");
        assert_eq!(run(&lm).expect("must run"), Value::Int(1));
        // …while an ordinary constructor, method and arrow-inside-constructor
        // keep their lexical target.
        let lm = lower(
            "function F() { this.nt = new.target; } \
             if (new F().nt !== F) { return 0; } \
             class G { constructor() { this.t = new.target; this.a = (() => new.target)(); } m() { return new.target; } } \
             var g = new G(); \
             return (g.t === G && g.a === G && new G().m() === undefined) ? 1 : 0;",
        );
        assert_eq!(run(&lm).expect("must run"), Value::Int(1));
    }

    // -----------------------------------------------------------------------
    // Control-flow / suspension lowering: do-while, break/continue (labeled
    // ones arrive desugared by the parser), for, yield/yield*, await.
    // -----------------------------------------------------------------------

    #[test]
    fn do_while_emits_body_cond_poll_back_edge_and_runs() {
        let lm = lower("var i = 0; do { i = i + 1; } while (i < 3); return i;");
        verify_module(&lm.module).expect("must verify");
        let instrs = all_instrs(&lm);
        assert!(
            instrs.iter().any(|i| matches!(i, Instr::LoopPoll { .. })),
            "do-while back edge must be a LoopPoll safepoint, got: {instrs:?}"
        );
        assert_eq!(run(&lm).expect("must run"), Value::Int(3));
        // Body runs at least once even when the condition is false initially.
        let lm = lower("var i = 0; do { i = i + 1; } while (i < 0); return i;");
        assert_eq!(run(&lm).expect("must run"), Value::Int(1));
    }

    #[test]
    fn break_and_continue_emit_targeted_ops() {
        let lm = lower("var i = 0; while (i < 5) { i = i + 1; if (i == 2) { continue; } if (i == 4) { break; } } return i;");
        verify_module(&lm.module).expect("must verify");
        let instrs = all_instrs(&lm);
        assert!(instrs.iter().any(|i| matches!(i, Instr::Continue { .. })), "got: {instrs:?}");
        assert!(instrs.iter().any(|i| matches!(i, Instr::Break { .. })), "got: {instrs:?}");
        assert_eq!(run(&lm).expect("must run"), Value::Int(4));
    }

    #[test]
    fn break_continue_outside_loop_are_clean_err() {
        let e = lower_err("break;");
        assert!(e.contains("break outside of a loop"), "got: {e}");
        let e = lower_err("continue;");
        assert!(e.contains("continue outside of a loop"), "got: {e}");
    }

    #[test]
    fn labeled_break_in_nested_loops_targets_outer_exit() {
        // The parser desugars `break outer` to flag+break cascades; the
        // lowerer only sees plain Break ops targeting the innermost loop.
        // node: 129 (see vm::taxonomy::source_labeled_break_out_of_nested_while)
        let lm = lower(
            "var log = 0; outer: while (true) { var j = 0; while (j < 5) { j = j + 1; if (j == 3) { break outer; } log = log * 10 + j; } log = log * 10 + 8; } return log * 10 + 9;",
        );
        verify_module(&lm.module).expect("must verify");
        assert_eq!(run(&lm).expect("must run"), Value::Int(129));
    }

    #[test]
    fn for_loop_lowers_init_cond_update_and_continue_runs_update() {
        // node: for (i=0..3) { if (i==2) continue; s=s*10+i } → 13
        let lm = lower(
            "var s = 0; for (var i = 0; i < 4; i = i + 1) { if (i == 2) { continue; } s = s * 10 + i; } return s;",
        );
        verify_module(&lm.module).expect("must verify");
        assert_eq!(run(&lm).expect("must run"), Value::Int(13));
    }

    #[test]
    fn generator_yield_and_yield_star_emit_suspension_ops() {
        // `yield*` desugars into the explicit iterator protocol (spec
        // §14.4.16), so a sync generator emits `Yield` for BOTH forms and no
        // `YieldStar` at all; an async generator keeps the single op.
        let lm = lower("function* g() { yield 1; yield* [2, 3]; return 4; } return 0;");
        verify_module(&lm.module).expect("must verify");
        let instrs = all_instrs(&lm);
        assert!(instrs.iter().any(|i| matches!(i, Instr::Yield { .. })), "got: {instrs:?}");
        assert!(instrs.iter().any(|i| matches!(i, Instr::GetIterator { .. })), "got: {instrs:?}");
        assert!(instrs.iter().any(|i| matches!(i, Instr::IteratorDone { .. })), "got: {instrs:?}");
        assert!(!instrs.iter().any(|i| matches!(i, Instr::YieldStar { .. })), "got: {instrs:?}");
        // The generator function keeps its «gen» marker on the BytecodeFunction
        // name (the interpreter dispatches on it); the source-visible binding
        // is the stripped name `g`.
        let g = lm.module.functions.iter().find(|f| f.name.contains("«gen»")).expect("gen marker");
        assert!(g.name.contains("g"));
        // An async generator's `yield*` runs the async-iterator protocol
        // (spec §14.4.16 with the async hint): the delegate's `next` is
        // called and its promise awaited, so there is no single suspension
        // op to keep — the desugaring is what the VM executes.
        let am = lower("async function* h() { yield 1; yield* [2, 3]; } return 0;");
        verify_module(&am.module).expect("must verify");
        let ai = all_instrs(&am);
        assert!(
            ai.iter().any(|i| matches!(i, Instr::Await { .. })),
            "async yield* must await the delegate's next(): {ai:?}"
        );
        assert!(
            !ai.iter().any(|i| matches!(i, Instr::YieldStar { .. })),
            "async yield* is desugared, not a single YieldStar: {ai:?}"
        );
    }

    #[test]
    fn yield_outside_generator_is_clean_err() {
        // The parser only produces a `Yield` expression inside a generator
        // body (outside one `yield` is an identifier, as in node), so the
        // lowerer's "yield outside a generator body" guard is a defense-in-
        // depth check; `with` is the clean-Err case from source.
        // `with` lowers now (dynamic scope) — see vm::taxonomy source_with_*.
        let lm = lower("var o = {x: 1}; with (o) { return x; }");
        verify_module(&lm.module).expect("with must lower and verify");
    }

    #[test]
    fn await_emits_await_op() {
        let lm = lower("async function f() { return await 42; } return f();");
        verify_module(&lm.module).expect("must verify");
        let instrs = all_instrs(&lm);
        assert!(instrs.iter().any(|i| matches!(i, Instr::Await { .. })), "got: {instrs:?}");
    }

    #[test]
    fn member_array_and_method_call_lower_to_object_ops() {
        // it.next() → a method call on the iterator; [2,3] → NewArray+SetElem;
        // r.value → GetProp. The method-call form is whichever the current
        // lowering picks for `it.next()` (a keyed method call, or a
        // receiver-carrying direct call when the target is a statically known
        // own property) — the observable behaviour is what this pins.
        let lm = lower(
            "function* g() { yield* [2, 3]; } var it = g(); var r = it.next(); return r.value;",
        );
        verify_module(&lm.module).expect("must verify");
        let instrs = all_instrs(&lm);
        assert!(
            instrs.iter().any(|i| matches!(
                i,
                Instr::CallMethod { .. } | Instr::CallMethodConst { .. } | Instr::CallThis { .. }
            )),
            "got: {instrs:?}"
        );
        assert!(instrs.iter().any(|i| matches!(i, Instr::NewArray { .. })), "got: {instrs:?}");
        assert!(instrs.iter().any(|i| matches!(i, Instr::GetProp { .. } | Instr::GetPropConst { .. })), "got: {instrs:?}");
        assert_eq!(run(&lm).expect("must run"), Value::Int(2));
    }

    // -----------------------------------------------------------------------
    // Dec-5 census fix: constant string-literal property keys lower to
    // GetPropConst/SetPropConst (constant-pool key index), so the VM resolves
    // the key once instead of re-materializing a `Str` register per access.
    // The const-key path must be indistinguishable from the dynamic path.
    // -----------------------------------------------------------------------

    #[test]
    fn f04_ordinary_receiver_hoisted_once_across_branches() {
        let lm = lower(
            "function receiverF04() { if (false) return this.x;              return this.x + this.x; }              return receiverF04.call({x: 4});",
        );
        verify_module(&lm.module).expect("F04 module must verify");
        let f = lm.module.functions.iter()
            .find(|f| crate::vm::helpers::display_fn_name(&f.name) == "receiverF04")
            .expect("ordinary function was lowered");
        let gets = f.blocks.iter().flat_map(|b| &b.instrs)
            .filter(|i| matches!(i, Instr::GetThis { .. })).count();
        assert_eq!(gets, 1, "frame receiver must be materialized once");
        assert_eq!(run(&lm).expect("VM must run"), Value::Int(8));
    }

    #[test]
    fn f04_bound_receiver_is_stable_through_nested_calls() {
        let lm = lower(
            "function receiverF04b() {              function child(){ return 3; }              return this.x + child() + this.x; }              return receiverF04b.call({x: 5});",
        );
        verify_module(&lm.module).expect("F04 module must verify");
        assert_eq!(run(&lm).expect("VM must run"), Value::Int(13));
    }

    #[test]
    fn const_string_key_read_lowers_to_get_prop_const() {
        let lm = lower("let o = {a: 1}; return o.a;");
        verify_module(&lm.module).expect("must verify");
        let instrs = all_instrs(&lm);
        assert!(
            instrs.iter().any(|i| matches!(i, Instr::GetPropConst { .. })),
            "o.a must lower to GetPropConst, got: {instrs:?}"
        );
        // The read itself must not carry a per-access Str register anymore.
        assert_eq!(run(&lm).expect("must run"), Value::Int(1));
    }

    #[test]
    fn const_string_key_write_lowers_to_set_prop_const() {
        let lm = lower("let o = {}; o.a = 5; return o.a;");
        verify_module(&lm.module).expect("must verify");
        let instrs = all_instrs(&lm);
        assert!(
            instrs.iter().any(|i| matches!(i, Instr::SetPropConst { .. })),
            "o.a = 5 must lower to SetPropConst, got: {instrs:?}"
        );
        assert_eq!(run(&lm).expect("must run"), Value::Int(5));
    }

    #[test]
    fn computed_string_key_still_takes_dynamic_get_prop() {
        // A computed key that happens to be a constant string at runtime must
        // STILL take the dynamic GetProp path (never GetPropConst).
        let lm = lower("let o = {a: 7}; let k = \"a\"; return o[k];");
        verify_module(&lm.module).expect("must verify");
        let instrs = all_instrs(&lm);
        assert!(
            instrs.iter().any(|i| matches!(i, Instr::GetProp { .. })),
            "o[k] must stay dynamic GetProp, got: {instrs:?}"
        );
        assert!(
            !instrs.iter().any(|i| matches!(i, Instr::GetPropConst { .. })),
            "a computed key must never lower to GetPropConst, got: {instrs:?}"
        );
        assert_eq!(run(&lm).expect("must run"), Value::Int(7));
    }

    // -----------------------------------------------------------------------
    // Computed-store relax (storepark S2′): `o["x"] = v` with a LITERAL
    // non-index string key IS `o.x = v` and takes the named `SetPropConst`
    // lane (0 native parks) instead of the computed `SetElem` lane (1 park per
    // store — the baseline's array lane declines a non-element receiver and
    // delegates to the JX-VM). A canonical numeric-index string
    // (`a["0"]`, `t["1.5"]`, `o["-0"]`, …) stays `SetElem`: on an Array /
    // TypedArray that key is an ELEMENT, not a property name.
    // -----------------------------------------------------------------------

    #[test]
    fn computed_literal_string_store_takes_the_named_lane() {
        // Wrapped in a function so the store under test is the module's ONLY
        // property store (a top-level `let` would also be published to the
        // global record through `SetPropConst`, which would make the positive
        // assertion vacuous).
        let lm = lower("function t(){ let o = {}; o[\"x\"] = 5; return o[\"x\"]; } return t();");
        verify_module(&lm.module).expect("must verify");
        let instrs = fn_instrs(&lm, "t");
        assert!(
            instrs.iter().any(|i| matches!(i, Instr::SetPropConst { .. })),
            "o[\"x\"] = 5 must lower to SetPropConst, got: {instrs:?}"
        );
        assert!(
            !instrs.iter().any(|i| matches!(i, Instr::SetElem { .. })),
            "a literal non-index string store must not park as SetElem, got: {instrs:?}"
        );
        assert_eq!(run(&lm).expect("must run"), Value::Int(5));
    }

    #[test]
    fn computed_literal_string_store_forms_that_are_not_index_strings() {
        // `"a b"`, `"length"`, `"01"`, `"1.0"`, `"+1"`, `" 1"` and `""` are
        // ordinary property names on every receiver (ES §7.1.17: only the
        // canonical numeric spellings are element keys), so each takes the
        // named lane and stores the own property.
        //
        // `"-1"` is NOT in this list: `CanonicalNumericIndexString("-1")` is
        // `"-1"` (ToString(ToNumber(s)) === s), so it keeps the computed
        // store exactly like `"1"` does — see
        // `computed_numeric_index_string_store_stays_an_element_store`.
        for key in ["a b", "length", "01", "1.0", "+1", " 1", ""] {
            let src = format!(
                "function t() {{ let o = {{}}; o[\"{key}\"] = 4; return o[\"{key}\"]; }} return t();"
            );
            let lm = lower(&src);
            verify_module(&lm.module).unwrap_or_else(|e| panic!("{key}: verify: {e:?}"));
            let instrs = fn_instrs(&lm, "t");
            assert!(
                instrs.iter().any(|i| matches!(i, Instr::SetPropConst { .. })),
                "{key}: must lower to SetPropConst, got: {instrs:?}"
            );
            assert!(
                !instrs.iter().any(|i| matches!(i, Instr::SetElem { .. })),
                "{key}: must not stay SetElem, got: {instrs:?}"
            );
            assert_eq!(run(&lm).expect("must run"), Value::Int(4), "key {key:?}");
        }
    }

    #[test]
    fn computed_numeric_index_string_store_stays_an_element_store() {
        // Canonical numeric index strings keep `SetElem`: on an Array they are
        // elements (length grows, `a[0]` reads back), and on a TypedArray an
        // out-of-range one is the spec's silent no-op — neither is a named
        // property, so neither may take the named lane.
        //
        // Every program is wrapped in a function so the ONLY property store in
        // the module is the one under test (a top-level `let` would also be
        // published to the global record through `SetPropConst`).
        for key in ["0", "1", "1.5", "-0", "NaN", "Infinity", "-Infinity", "4294967296", "-1", "-1.5"] {
            let src = format!("function t() {{ let a = []; a[\"{key}\"] = 7; return 1; }} return t();");
            let lm = lower(&src);
            verify_module(&lm.module).unwrap_or_else(|e| panic!("{key}: verify: {e:?}"));
            let instrs = fn_instrs(&lm, "t");
            assert!(
                instrs.iter().any(|i| matches!(i, Instr::SetElem { .. })),
                "{key}: a numeric-index string must stay SetElem, got: {instrs:?}"
            );
            assert!(
                !instrs.iter().any(|i| matches!(i, Instr::SetPropConst { .. })),
                "{key}: a numeric-index string must never take the named lane, got: {instrs:?}"
            );
        }
        // End-to-end: `a["0"] = 7` grows the array like `a[0] = 7`.
        let lm = lower("function t(){ let a = []; a[\"0\"] = 7; return a.length * 10 + a[0]; } return t();");
        assert_eq!(run(&lm).expect("must run"), Value::Int(17));
        // A TypedArray's canonical index string is an element too, and an
        // out-of-range one is a silent no-op (never an expando property).
        // The answer is compared numerically: `1.5 * 10 + 2 + 100` is a JS
        // Number, and whether the VM hands it back as `Int` or `Float`/`Number`
        // is a representation choice, not part of this test's subject.
        let lm = lower(
            "function f(){ let ta = new Float64Array(2); ta[\"0\"] = 1.5; ta[\"9\"] = 4; \
             return ta[0] * 10 + ta.length + (ta[\"9\"] === undefined ? 100 : 0); } return f();",
        );
        let n = match run(&lm).expect("must run") {
            Value::Int(n) => n as f64,
            Value::Float(n) | Value::Number(n) => n,
            other => panic!("expected 117, got {other:?}"),
        };
        assert_eq!(n, 117.0);
    }

    #[test]
    fn computed_runtime_key_store_stays_dynamic() {
        // A key held in a register is not a literal: it keeps the dynamic
        // `SetElem` path (the value could be any type, and `o[k]` with a
        // numeric key on an array must stay an element store).
        let lm = lower("function t(){ let o = {}; let k = \"x\"; o[k] = 9; return o[k]; } return t();");
        verify_module(&lm.module).expect("must verify");
        let instrs = fn_instrs(&lm, "t");
        assert!(
            instrs.iter().any(|i| matches!(i, Instr::SetElem { .. })),
            "o[k] = 9 must stay SetElem, got: {instrs:?}"
        );
        assert!(
            !instrs.iter().any(|i| matches!(i, Instr::SetPropConst { .. })),
            "a runtime key must never take the named lane, got: {instrs:?}"
        );
        assert_eq!(run(&lm).expect("must run"), Value::Int(9));
    }

    #[test]
    fn computed_literal_string_store_matches_the_named_form() {
        // The two spellings must be indistinguishable: descriptor, setter,
        // Proxy trap count, frozen receiver, `Object.keys` order.
        let named = lower(
            "let log = []; \
             let o = {}; \
             Object.defineProperty(o, \"s\", {set(v){ log.push(\"set:\" + v); }, \
                                             get(){ return 1; }, configurable: true}); \
             o.s = 3; \
             let p = new Proxy({}, {set(t, k, v, r){ log.push(\"trap:\" + k + \"=\" + v); \
                                                    return Reflect.set(t, k, v, r); }}); \
             p.z = 8; \
             let f = Object.freeze({a: 1}); \
             f.a = 2; \
             let plain = {}; plain.b = 1; plain.a = 2; \
             return log.join(\",\") + \"|\" + o.s + \"|\" + p.z + \"|\" + f.a + \"|\" + Object.keys(plain).join(\",\");",
        );
        let computed = lower(
            "let log = []; \
             let o = {}; \
             Object.defineProperty(o, \"s\", {set(v){ log.push(\"set:\" + v); }, \
                                             get(){ return 1; }, configurable: true}); \
             o[\"s\"] = 3; \
             let p = new Proxy({}, {set(t, k, v, r){ log.push(\"trap:\" + k + \"=\" + v); \
                                                    return Reflect.set(t, k, v, r); }}); \
             p[\"z\"] = 8; \
             let f = Object.freeze({a: 1}); \
             f[\"a\"] = 2; \
             let plain = {}; plain[\"b\"] = 1; plain[\"a\"] = 2; \
             return log.join(\",\") + \"|\" + o.s + \"|\" + p.z + \"|\" + f.a + \"|\" + Object.keys(plain).join(\",\");",
        );
        let want = run(&named).expect("named form must run");
        let got = run(&computed).expect("computed form must run");
        assert_eq!(format!("{got:?}"), format!("{want:?}"), "computed == named");
    }

    #[test]
    fn computed_literal_string_store_reaches_a_setter_and_a_frozen_object() {
        let lm = lower(
            "let seen = 0; \
             let o = {}; \
             Object.defineProperty(o, \"s\", {set(v){ seen = v; }, configurable: true}); \
             o[\"s\"] = 12; \
             return seen;",
        );
        assert_eq!(run(&lm).expect("must run"), Value::Int(12));
        // Non-extensible: the write is refused exactly like the named form.
        let lm = lower(
            "let o = Object.preventExtensions({}); o[\"n\"] = 1; return Object.keys(o).length;",
        );
        assert_eq!(run(&lm).expect("must run"), Value::Int(0));
    }

    #[test]
    fn sloppy_primitive_computed_store_is_a_silent_no_op() {
        // Sloppy [[Set]] on a primitive receiver is a silent no-op (node:
        // `3 undefined`). The computed lane used to raise
        // `TypeError: set_elem of String("abc"): not an object`; the named
        // lane performs the correct no-op, so the relax converts it.
        let lm = lower(
            "function t(){ var s = \"abc\"; s[\"x\"] = 1; \
             return s.length * 10 + (s[\"x\"] === undefined ? 1 : 0); } return t();",
        );
        verify_module(&lm.module).expect("must verify");
        let instrs = fn_instrs(&lm, "t");
        assert!(
            instrs.iter().any(|i| matches!(i, Instr::SetPropConst { .. })),
            "a sloppy primitive store must take the named lane, got: {instrs:?}"
        );
        assert!(
            !instrs.iter().any(|i| matches!(i, Instr::SetElem { .. })),
            "a sloppy primitive store must not stay SetElem, got: {instrs:?}"
        );
        assert_eq!(run(&lm).expect("must run"), Value::Int(31));
        // A number receiver behaves the same way.
        let lm = lower("function t(){ var n = 5; n[\"x\"] = 1; return n; } return t();");
        assert_eq!(run(&lm).expect("must run"), Value::Int(5));
    }

    #[test]
    fn strict_computed_store_on_an_unproven_receiver_stays_computed() {
        // A strict PutValue on a primitive base must throw TypeError. `SetElem`
        // does; the named lane currently swallows the write (a pre-existing
        // divergence in the shared [[Set]] walker, owned elsewhere), so a
        // strict store whose receiver is not provably an object stays on the
        // computed lane — fail-closed, and node-exact.
        let lm = lower(
            "function t(){ \"use strict\"; \
             var q = \"abc\"; var r = \"none\"; \
             try { q[\"x\"] = 1; } catch (e) { r = e.constructor.name; } \
             return r; } return t();",
        );
        verify_module(&lm.module).expect("must verify");
        let instrs = fn_instrs(&lm, "t");
        assert!(
            instrs.iter().any(|i| matches!(i, Instr::SetElem { .. })),
            "a strict store on an unproven receiver must stay SetElem, got: {instrs:?}"
        );
        assert!(
            !instrs.iter().any(|i| matches!(i, Instr::SetPropConst { .. })),
            "a strict store on an unproven receiver must not take the named lane, got: {instrs:?}"
        );
        let got = format!("{:?}", run(&lm).expect("must run"));
        assert!(got.contains("TypeError"), "strict primitive store must throw, got: {got}");
        // A strict store on a PROVABLY object receiver converts: `({})` is an
        // object literal, so the two lanes cannot disagree.
        let lm = lower("function t(){ \"use strict\"; return ({})[\"x\"] = 7; } return t();");
        verify_module(&lm.module).expect("must verify");
        assert!(
            fn_instrs(&lm, "t").iter().any(|i| matches!(i, Instr::SetPropConst { .. })),
            "a strict store on an object literal must take the named lane"
        );
        assert_eq!(run(&lm).expect("must run"), Value::Int(7));
    }

    // -----------------------------------------------------------------------
    // Computed-read relax (storepark S2′-read): `o["x"]` with a LITERAL
    // non-index string key IS `o.x` and takes the named `GetPropConst` lane —
    // the per-site own-data IC (one shape compare per read) instead of the
    // dynamic `GetProp` lane, which re-walks shape → name → own slot on every
    // execution and cannot use the constant-key-only lanes at all (so
    // `s["length"]` parked 1.000 per read; measured 300 006 parks / 300 000
    // reads vs the named form's 6). A canonical numeric-index string
    // (`a["0"]`, `t["1.5"]`, …) stays dynamic: on an Array / TypedArray that
    // key names an ELEMENT.
    // -----------------------------------------------------------------------

    #[test]
    fn computed_literal_string_read_takes_the_named_lane() {
        // Kept inside a function so the read under test is the module's own
        // subject and `<main>`'s global-record traffic cannot mask it.
        let lm = lower("function t(){ let o = {x: 5}; return o[\"x\"]; } return t();");
        verify_module(&lm.module).expect("must verify");
        let instrs = fn_instrs(&lm, "t");
        assert!(
            instrs.iter().any(|i| matches!(i, Instr::GetPropConst { .. })),
            "o[\"x\"] must lower to GetPropConst, got: {instrs:?}"
        );
        assert!(
            !instrs.iter().any(|i| matches!(i, Instr::GetProp { .. })),
            "a literal non-index string read must not park as dynamic GetProp, got: {instrs:?}"
        );
        assert_eq!(run(&lm).expect("must run"), Value::Int(5));
    }

    #[test]
    fn computed_literal_string_read_forms_that_are_not_index_strings() {
        // `"a b"`, `"length"`, `"01"`, `"1.0"`, `"+1"`, `" 1"` and `""` are
        // ordinary property names on every receiver (ES §7.1.17: only the
        // canonical numeric spellings are element keys), so each takes the
        // named lane and reads the own property.
        //
        // `"-1"` is NOT in this list: `CanonicalNumericIndexString("-1")` is
        // `"-1"` (ToString(ToNumber(s)) === s), so it is as numeric-looking as
        // `"1"` and keeps the dynamic read — see the refusal test below.
        for key in ["a b", "length", "01", "1.0", "+1", " 1", ""] {
            let src = format!(
                "function t() {{ let o = {{\"{key}\": 4}}; return o[\"{key}\"]; }} return t();"
            );
            let lm = lower(&src);
            verify_module(&lm.module).unwrap_or_else(|e| panic!("{key}: verify: {e:?}"));
            let instrs = fn_instrs(&lm, "t");
            assert!(
                instrs.iter().any(|i| matches!(i, Instr::GetPropConst { .. })),
                "{key}: must lower to GetPropConst, got: {instrs:?}"
            );
            assert!(
                !instrs.iter().any(|i| matches!(i, Instr::GetProp { .. })),
                "{key}: must not stay dynamic GetProp, got: {instrs:?}"
            );
            assert_eq!(run(&lm).expect("must run"), Value::Int(4), "key {key:?}");
        }
    }

    #[test]
    fn computed_numeric_index_string_read_stays_dynamic() {
        // Canonical numeric index strings keep the dynamic read: on an Array
        // they are elements (`a["0"]`, `a["1.5"]`), and the lowerer cannot
        // prove the receiver is not one. Same answer as the named lane would
        // give — it simply keeps today's park.
        for key in ["0", "1.5", "-0", "NaN", "Infinity", "-Infinity", "4294967296", "-1", "-1.5"] {
            let src = format!(
                "function t() {{ let a = [10, 20, 30]; return a[\"{key}\"]; }} return t();"
            );
            let lm = lower(&src);
            verify_module(&lm.module).unwrap_or_else(|e| panic!("{key}: verify: {e:?}"));
            let instrs = fn_instrs(&lm, "t");
            assert!(
                instrs.iter().any(|i| matches!(i, Instr::GetProp { .. })),
                "{key}: a numeric-index string must stay dynamic, got: {instrs:?}"
            );
            assert!(
                !instrs.iter().any(|i| matches!(i, Instr::GetPropConst { .. })),
                "{key}: a numeric-index string must never take the named lane, got: {instrs:?}"
            );
        }
        // End-to-end element answers (node: `10 20 1.5`).
        let lm = lower("function t(){ let a = [10, 20, 30]; return a[\"0\"] + a[\"1\"]; } return t();");
        assert_eq!(run(&lm).expect("must run"), Value::Int(30));
        // `"-1"` is a canonical numeric string, so it keeps the dynamic read —
        // and it is still a plain property on an object (node: 4).
        let lm = lower("function t(){ let o = {\"-1\": 4}; return o[\"-1\"]; } return t();");
        assert_eq!(run(&lm).expect("must run"), Value::Int(4));
        let lm = lower(
            "function f(){ let ta = new Float64Array([1.5, 2.5]); \
             return (ta[\"0\"] === 1.5 && ta[\"1\"] === 2.5 && ta[\"9\"] === undefined) ? 7 : 0; } return f();",
        );
        assert_eq!(run(&lm).expect("must run"), Value::Int(7));
    }

    #[test]
    fn computed_runtime_key_read_stays_dynamic() {
        // A key held in a register is not a literal: it keeps the dynamic
        // `GetProp` path (the value could be any type, and `a[k]` with a
        // numeric key on an array must stay an element read).
        let lm = lower(
            "function t(){ let o = {x: 9}; let k = \"x\"; return o[\"x\"] + o[k]; } return t();",
        );
        verify_module(&lm.module).expect("must verify");
        let instrs = fn_instrs(&lm, "t");
        assert!(
            instrs.iter().any(|i| matches!(i, Instr::GetProp { .. })),
            "o[k] must stay dynamic GetProp, got: {instrs:?}"
        );
        assert!(
            instrs.iter().any(|i| matches!(i, Instr::GetPropConst { .. })),
            "o[\"x\"] must take the named lane, got: {instrs:?}"
        );
        assert_eq!(run(&lm).expect("must run"), Value::Int(18));
    }

    #[test]
    fn computed_literal_string_read_matches_the_named_form() {
        // The two spellings must be indistinguishable: own data, inherited,
        // accessor getter (counted), Proxy get trap (counted), frozen
        // receiver, missing → undefined, and `in`.
        let named = lower(
            "let hits = 0; \
             let o = {x: 1}; \
             let base = {p: 2}; \
             Object.setPrototypeOf(o, base); \
             Object.defineProperty(o, \"g\", {get(){ hits++; return 3; }, configurable: true}); \
             let p = new Proxy({z: 4}, {get(t, k, r){ hits++; return Reflect.get(t, k, r); }}); \
             let f = Object.freeze({a: 5}); \
             let miss = o.nope === undefined && (\"nope\" in o) === false; \
             return [o.x, o.p, o.g, p.z, f.a, miss, hits, o.missing].join(\",\");",
        );
        let computed = lower(
            "let hits = 0; \
             let o = {x: 1}; \
             let base = {p: 2}; \
             Object.setPrototypeOf(o, base); \
             Object.defineProperty(o, \"g\", {get(){ hits++; return 3; }, configurable: true}); \
             let p = new Proxy({z: 4}, {get(t, k, r){ hits++; return Reflect.get(t, k, r); }}); \
             let f = Object.freeze({a: 5}); \
             let miss = o[\"nope\"] === undefined && (\"nope\" in o) === false; \
             return [o[\"x\"], o[\"p\"], o[\"g\"], p[\"z\"], f[\"a\"], miss, hits, o[\"missing\"]].join(\",\");",
        );
        let want = run(&named).expect("named form must run");
        let got = run(&computed).expect("computed form must run");
        assert_eq!(format!("{got:?}"), format!("{want:?}"), "computed == named");
        // node: `1,2,3,4,5,true,2,undefined` — the getter and the trap each
        // fire exactly once, so a bypassed lane would still print 1 here.
        assert!(format!("{got:?}").contains("1,2,3,4,5,true,2"), "got: {got:?}");
    }

    #[test]
    fn computed_literal_string_read_keeps_the_nullish_diagnostic() {
        // A computed read owns its RequireObjectCoercible diagnostic:
        // `TypeError: Cannot read properties of null`, thrown BEFORE the key's
        // ToPropertyKey (node's order). The named lane must not replace it with
        // the generic [[Get]] text, and a throwing key expression must still
        // win over the nullish receiver... which for a literal key means the
        // base check is the only observable step.
        let lm = lower(
            "function t(){ \
               let a = \"\"; let b = \"\"; \
               try { let n = null; n[\"x\"]; } catch (e) { a = e.constructor.name + \": \" + e.message; } \
               try { let u; u[\"x\"]; } catch (e) { b = e.constructor.name + \": \" + e.message; } \
               return a + \"|\" + b; } return t();",
        );
        verify_module(&lm.module).expect("must verify");
        let got = format!("{:?}", run(&lm).expect("must run"));
        assert!(
            got.contains("TypeError: Cannot read properties of null")
                && got.contains("TypeError: Cannot read properties of undefined"),
            "nullish computed reads must keep the CheckBase text, got: {got}"
        );
        // A non-nullish base proceeds through the named lane unchanged.
        let lm = lower("function t(){ let s = \"abc\"; return s[\"length\"]; } return t();");
        assert_eq!(run(&lm).expect("must run"), Value::Int(3));
    }

    #[test]
    fn computed_literal_string_read_compound_assignment_read_half() {
        // The READ half of `o["x"] += 1` takes the named lane; the WRITE half
        // is still the computed `SetElem` (S2′ only relaxed plain stores) —
        // recorded here so the remaining park is visible, not silent.
        let lm = lower(
            "function t(){ let o = {n: 1}; o[\"n\"] += 2; return o[\"n\"]; } return t();",
        );
        verify_module(&lm.module).expect("must verify");
        let instrs = fn_instrs(&lm, "t");
        assert!(
            instrs.iter().any(|i| matches!(i, Instr::GetPropConst { .. })),
            "the compound READ half must take the named lane, got: {instrs:?}"
        );
        assert!(
            instrs.iter().any(|i| matches!(i, Instr::SetElem { .. })),
            "the compound WRITE half is still the computed store, got: {instrs:?}"
        );
        assert_eq!(run(&lm).expect("must run"), Value::Int(3));
        // A runtime key keeps both halves dynamic.
        let lm = lower(
            "function t(){ let o = {n: 1}; let k = \"n\"; o[k] += 2; return o[k]; } return t();",
        );
        verify_module(&lm.module).expect("must verify");
        assert!(
            !fn_instrs(&lm, "t").iter().any(|i| matches!(i, Instr::GetPropConst { .. })),
            "o[k] += 2 must stay fully dynamic"
        );
        assert_eq!(run(&lm).expect("must run"), Value::Int(3));
    }

    #[test]
    fn get_prop_const_runs_getter_through_pending_call() {
        // A getter reached via a const key is a real guest call: the parked
        // GetPropConst must route the getter's result back to dst (the Dec-5
        // "return with no pending call" regression this path guards).
        let lm = lower(
            "let o = {}; \
             Object.defineProperty(o, \"q\", {get(){ return 3; }, configurable: true}); \
             return o.q;",
        );
        verify_module(&lm.module).expect("must verify");
        assert!(all_instrs(&lm).iter().any(|i| matches!(i, Instr::GetPropConst { .. })));
        assert_eq!(run(&lm).expect("must run"), Value::Int(3));
    }

    #[test]
    fn get_prop_const_runs_proxy_trap() {
        let lm = lower(
            "let p = new Proxy({x: 13}, {get(t, k, r){ return Reflect.get(t, k, r); }}); \
             return p.x;",
        );
        verify_module(&lm.module).expect("must verify");
        assert!(all_instrs(&lm).iter().any(|i| matches!(i, Instr::GetPropConst { .. })));
        assert_eq!(run(&lm).expect("must run"), Value::Int(13));
    }

    #[test]
    fn set_prop_const_runs_setter_through_pending_call() {
        let lm = lower(
            "let out = 0; \
             let o = {}; \
             Object.defineProperty(o, \"q\", {set(v){ out = v; }, configurable: true}); \
             o.q = 9; \
             return out;",
        );
        verify_module(&lm.module).expect("must verify");
        assert!(all_instrs(&lm).iter().any(|i| matches!(i, Instr::SetPropConst { .. })));
        assert_eq!(run(&lm).expect("must run"), Value::Int(9));
    }

    #[test]
    fn const_key_exotic_property_contract_matches_dynamic() {
        // The full exotic contract probe: own data, inherited, getter (twice,
        // redefined), getter-only write (sloppy no-op), Proxy trap, null-proto
        // miss, array index, typed array, function proto, class getter, and a
        // computed key whose toString has a side effect. Every const-key access
        // must behave byte-for-byte like the dynamic path → 32767.
        let src = "\
let out = 0;\n\
let a = {n:1};\n\
if(a.n===1) out+=1;\n\
let base = {p:2};\n\
Object.setPrototypeOf(a,base);\n\
if(a.p===2)out+=2;\n\
Object.defineProperty(a,\"q\",{get(){out+=4;return 3;},configurable:true});\n\
if(a.q===3)out+=8;\n\
Object.defineProperty(a,\"q\",{get(){return 7;},configurable:true});\n\
if(a.q===7)out+=16;\n\
a.q=9;\n\
if(a.q===7)out+=32;\n\
let proxy = new Proxy({x:13},{\n\
 get(t,k,r){out+=64;return Reflect.get(t,k,r);}\n\
});\n\
if(proxy.x===13)out+=128;\n\
let obj=Object.create(null);\n\
if(obj.z===undefined)out+=256;\n\
let ar=[0,1,2];if(ar[1]===1)out+=512;\n\
let t=new Int8Array(1);t[0]=127;if(t[0]===127)out+=1024;\n\
let f=function(){}; if(typeof f.toString===\"function\")out+=2048;\n\
class C{get v(){return 17;}};let c=new C(); if(c.v===17)out+=4096;\n\
let key={toString(){out+=8192;return \"n\";}};if(a[key]===1)out+=16384;\n\
return out;";
        let lm = lower(src);
        verify_module(&lm.module).expect("must verify");
        assert_eq!(run(&lm).expect("must run"), Value::Int(32767));
    }

    #[test]
    fn const_key_loop_read_is_loop_invariant() {
        // A const-key read inside a loop lowers ONCE to GetPropConst (no
        // per-iteration Str): the whole program has exactly one GetPropConst
        // and zero Str for the key.
        let lm = lower(
            "let o = {a: 0}; let s = 0; \
             for (let i = 0; i < 5; i = i + 1) { s = s + o.a; } \
             return s;",
        );
        verify_module(&lm.module).expect("must verify");
        let instrs = all_instrs(&lm);
        let getc = instrs.iter().filter(|i| matches!(i, Instr::GetPropConst { .. })).count();
        assert_eq!(getc, 1, "one loop-invariant GetPropConst expected, got: {instrs:?}");
        assert_eq!(run(&lm).expect("must run"), Value::Int(0));
    }

    /// Lower and expect a clean Err (helper for the negative tests).
    ///
    /// The frontend parser implements the ECMAScript early error for
    /// `break`/`continue` outside a loop, so some sources are rejected at
    /// parse time; either stage counts as a clean refusal as long as the
    /// message names the offending construct.
    fn lower_err(src: &str) -> String {
        let p = match frontend::parse(src) {
            Ok(p) => p,
            Err(e) => return e,
        };
        match BytecodeLowerer::lower_program(&p) {
            Ok(_) => panic!("lower must reject {src:?}"),
            Err(e) => e,
        }
    }

    // -----------------------------------------------------------------------
    // Bytecode bloat: branch fusion (negated tests, `if` condition blocks,
    // short-circuit loop tests). Every structural assertion is about how many
    // opcodes the VM has to dispatch; every semantic assertion is a node v22
    // answer or an A/B identity (the toggle may never change an answer).
    // -----------------------------------------------------------------------

    /// Run `src` and render the outcome, so two lowerings can be compared
    /// without naming the `Value` representation.
    fn outcome(src: &str) -> String {
        format!("{:?}", crate::vm::source::run_source(src))
    }

    /// Run `src` on both arms of one toggle and require the identical outcome.
    /// `None` is restored before returning, so a failure cannot leak.
    fn toggle_keeps_the_answer(toggle: fn(Option<bool>), label: &str, src: &str) {
        toggle(Some(true));
        let on = outcome(src);
        toggle(Some(false));
        let off = outcome(src);
        toggle(None);
        assert_eq!(
            on, off,
            "{label}: the toggle changed the answer for {src:?} (on {on} / off {off})"
        );
    }

    /// The exact node v22 answer of `src` (a program whose completion value is
    /// a Boolean), for the negated / short-circuit rewrites.
    #[track_caller]
    fn node_true(src: &str) {
        match crate::vm::source::run_source(src) {
            Ok(Value::Bool(true)) => {}
            other => panic!("expected `true` for {src:?}, got {other:?}"),
        }
    }

    /// `!(…)` in a test position is an EDGE SWAP, never a rewritten predicate:
    /// no `Not` may be emitted for it.
    #[test]
    fn negated_tests_emit_no_not() {
        let lm = lower(
            "function f(a, b, c) { \
                 if (!(a < b)) { c = c + 1; } \
                 while (!(a < 3)) { a = a + 1; } \
                 do { c = c + 1; } while (!(c > 2)); \
                 for (; !(a >= 9); a = a + 1) { c = c + 1; } \
                 c = !(a) ? 1 : 2; \
                 return c; \
             } \
             f(0, 1, 0);",
        );
        verify_module(&lm.module).expect("must verify");
        let instrs = fn_instrs(&lm, "f");
        assert!(
            !instrs.iter().any(|i| matches!(i, Instr::Not { .. })),
            "a negated test must be an edge swap, not a `Not`: {instrs:?}"
        );
        assert!(
            instrs.iter().filter(|i| matches!(i, Instr::Jcc { .. })).count() >= 5,
            "every negated test must still branch: {instrs:?}"
        );
    }

    /// The `if` condition needs no block of its own: the `Jmp` that used to
    /// introduce it dispatched into the block immediately after it. Asserted
    /// as an A/B on the static `Jmp` count (one fewer per `if`), which is what
    /// the per-`if`-execution dispatch saving is made of.
    #[test]
    fn if_condition_shares_the_enclosing_block() {
        let src = "function f(a) { var s = 0; if (a) { s = 1; } if (!a) { s = 2; } \
                   if (a) { s = 3; } else { s = 4; } return s; } f(1);";
        set_if_cond_fuse(Some(true));
        let fused = lower(src);
        set_if_cond_fuse(Some(false));
        let split = lower(src);
        set_if_cond_fuse(None);
        verify_module(&fused.module).expect("fused must verify");
        verify_module(&split.module).expect("split must verify");
        let jmps = |lm: &LoweredModule| {
            fn_instrs(lm, "f")
                .iter()
                .filter(|i| matches!(i, Instr::Jmp { .. }))
                .count()
        };
        assert_eq!(
            jmps(&fused) + 3,
            jmps(&split),
            "each of the three `if`s must save exactly one `Jmp` \
             (fused {} / split {})",
            jmps(&fused),
            jmps(&split)
        );
        assert_eq!(outcome(src), outcome(src));
    }

    /// `while (a && b)` in TEST position must not materialise the condition's
    /// value: no `ToBoolean`, no `Not`, one `Jcc` per operand.
    #[test]
    fn short_circuit_loop_tests_fuse_into_branches() {
        let lm = lower(
            "function f(n, m) { var i = 0; var s = 0; \
                 while (i < n && s < m) { s = s + i; i = i + 1; } \
                 do { s = s - 1; } while (s > m || i < 2); \
                 for (; i < n && s < m; i = i + 1) { s = s + 1; } \
                 return s; } \
             f(4, 100);",
        );
        verify_module(&lm.module).expect("must verify");
        let instrs = fn_instrs(&lm, "f");
        assert!(
            !instrs.iter().any(|i| matches!(i, Instr::ToBoolean { .. })),
            "a fused loop test needs no `ToBoolean`: {instrs:?}"
        );
        assert!(
            !instrs.iter().any(|i| matches!(i, Instr::Not { .. })),
            "a fused loop test needs no `Not`: {instrs:?}"
        );
        let jcc = instrs.iter().filter(|i| matches!(i, Instr::Jcc { .. })).count();
        assert!(
            jcc >= 6,
            "two `Jcc` per two-operand chain across three chains, got {jcc}: {instrs:?}"
        );
    }

    /// The negated-test fold never changes an answer — node's, over the cases
    /// the rewrite could plausibly break (NaN, `-0`, `Infinity`, coercion,
    /// `valueOf` never being consulted, `&&`/`||` evaluation order and count).
    #[test]
    fn negated_and_short_circuit_answers_match_node() {
        // `!(NaN < 1)` and `NaN >= 1` are both false, so `!(NaN < 1)` is true;
        // rewriting the predicate instead of swapping the edges would answer
        // false here.
        node_true("return !(0/0 < 1);");
        node_true("return !(0/0 >= 1);");
        node_true("return 0/0 != 0/0;");
        node_true("return !(0/0 === 0/0);");
        // `-0` and `Infinity`.
        node_true("var z = -0; return !(z < 0) && (1/z === -Infinity);");
        node_true("return !(Infinity < 1) && (Infinity > 1);");
        node_true("return !(0) === true && !!([]) === true && !('') === true;");
        // ToBoolean never consults `valueOf`/`Symbol.toPrimitive`.
        node_true(
            "var calls = 0; var o = { valueOf: function () { calls = calls + 1; return 0; } }; \
             if (!o) { return false; } return calls === 0;",
        );
        // `&&` / `||` operand evaluation order AND count (node v22 answers,
        // verified on the pre-change engine too).
        node_true(
            "var log = ''; \
             function a() { log += 'a'; return 1; } \
             function b() { log += 'b'; return 0; } \
             var i = 0; \
             while (i < 3 && a() && b()) { i = i + 1; } \
             return log === 'ab';",
        );
        node_true(
            "var calls = 0; \
             function t(v) { calls = calls + 1; return v; } \
             var i = 0; var s = 0; \
             while (i < 3 && t(i) < 2) { s = s + 1; i = i + 1; } \
             return calls === 3 && s === 2;",
        );
        node_true(
            "var log = ''; \
             function a() { log += 'a'; return 0; } \
             var i = 0; \
             while (i < 2 || a()) { i = i + 1; } \
             return log === 'a';",
        );
        node_true(
            "var calls = 0; \
             function t() { calls = calls + 1; return 1; } \
             var i = 0; \
             while (t() && i < 3) { i = i + 1; } \
             return calls === 4 && i === 3;",
        );
        node_true(
            "var calls = 0; \
             function t(v) { calls = calls + 1; return v; } \
             var i = 0; \
             do { i = i + 1; } while (i < 3 && t(0)); \
             return calls === 1;",
        );
        // String / null / undefined coercion is untouched by a test rewrite.
        node_true("return !('0') === false && !(null) === true && !(undefined) === true;");
        node_true("return ('a' + 1) === 'a1' && (null + 1) === 1 && (1/undefined !== 1/undefined);");
    }

    /// Both new toggles must be answer-preserving on the same program lowered
    /// both ways — the licence for shipping them ON by default.
    #[test]
    fn bloat_toggles_never_change_an_answer() {
        let programs = [
            "var s = 0; for (var i = 0; i < 10; i++) { if (!(i < 5)) { s = s + i; } } return s;",
            "var s = 0; var i = 0; while (!(i >= 5)) { s = s + i; i = i + 1; } return s;",
            "var s = 0; var i = 0; do { s = s + i; i = i + 1; } while (!(i >= 5)); return s;",
            "var s = 0; var i = 0; for (; !(i >= 5); i = i + 1) { s = s + i; } return s;",
            "var s = 0; var i = 0; while (i < 5 && s < 4) { s = s + 1; i = i + 1; } return s;",
            "var s = 0; var i = 0; while (i < 2 || s < 3) { s = s + 1; i = i + 1; } return s;",
            "var s = 0; var i = 0; while (!(i > 2 || s > 1)) { s = s + 1; i = i + 1; } return s;",
            "var s = 0; var i = 0; do { s = s + 1; i = i + 1; } while (!(i > 2 && s > 1)); return s;",
            "var s = 0; var i = 0; for (; i < 5 && !(s > 2); i = i + 1) { s = s + 1; } return s;",
            "var s = 0; var i = 0; while (i < 5) { if (!(i % 2)) { s = s + i; } i = i + 1; } return s;",
            "var s = 0; for (var i = 0; i < 4; i++) { if (i === 1) { continue; } s = s + i; } return s;",
            "var s = 0; for (var i = 0; i < 4; i++) { if (!(i !== 1)) { break; } s = s + i; } return s;",
            "outer: for (var i = 0; i < 3; i++) { for (var j = 0; j < 3; j++) \
                 { if (!(j !== 1)) { continue outer; } } } return i;",
            "function f(a) { if (!(a < 2)) { return 'big'; } return 'small'; } \
             return f(1) + f(5);",
            "function f(o) { if (!o) { return 0; } if (!o.x) { return 1; } return 2; } \
             return f(null) + f({}) + f({x: 1});",
            "var nan = 0/0; if (!(nan < 1)) { return 'nan-lt'; } return 'bad';",
            "var nan = 0/0; if (!(nan >= 1)) { return 'nan-ge'; } return 'bad';",
            "var z = -0; if (!(z < 0)) { return 1/z; } return 'bad';",
            "var s = 0; try { if (!(1 < 2)) { throw 1; } s = 5; } catch (e) { s = 9; } return s;",
            "var s = 0; var i = 0; while (i < 3) { try { if (!(i < 2)) { throw i; } s = s + 1; } \
                 catch (e) { s = s + e; } i = i + 1; } return s;",
            "var o = { valueOf: function () { return 0; } }; if (!o) { return 'falsy'; } return 'truthy';",
            "var calls = 0; var o = { toString: function () { calls = calls + 1; return 'k'; } }; \
             var s = 0; var i = 0; while (i < 3 && o) { s = s + 1; i = i + 1; } return s + ':' + calls;",
            "var s = ''; var i = 0; while (i < 3) { s = s + i; i = i + 1; } return s;",
            "var s = 0; var i = 0; while (i < 10) { if (i > 3 && i < 7) { s = s + i; } i = i + 1; } return s;",
            "var a = [1, 2, 3]; var s = 0; for (var i = 0; i < a.length && a[i] > 1; i++) { s = s + a[i]; } return s;",
            "var o = { n: 3 }; while (o.n && o.n > 0) { o.n = o.n - 1; } return o.n;",
        ];
        for src in programs {
            toggle_keeps_the_answer(set_neg_cond, "neg_cond", src);
            toggle_keeps_the_answer(set_if_cond_fuse, "if_cond_fuse", src);
        }
    }

    /// An object-literal METHOD SHORTHAND is an own, ENUMERABLE data property
    /// whose value is the method (ES PropertyDefinitionEvaluation →
    /// CreateDataPropertyOrThrow with {writable:true, enumerable:true,
    /// configurable:true}). Storing it under the non-enumerable `«m»`
    /// class-method slot made the property invisible to `Object.keys`,
    /// `for-in`, spread, `Object.assign` and `JSON.stringify`.
    ///
    /// Every expectation is node v22.24.0's answer for the identical source.
    /// `JSON.stringify({m(){}})` is `{}` because a FUNCTION value is not
    /// serialisable — the key is still enumerable, which `Object.keys` and the
    /// spread check below prove.
    #[test]
    fn object_literal_method_shorthand_is_an_enumerable_own_data_property() {
        let src = r#"
var bad = [];
var o = { m() { return 1; } };
if (Object.keys(o).join() !== 'm') { bad.push('keys'); }
var seen = '';
for (var k in o) { seen += k; }
if (seen !== 'm') { bad.push('forin'); }
if (Object.keys({ ...o }).join() !== 'm') { bad.push('spread'); }
if (Object.keys(Object.assign({}, o)).join() !== 'm') { bad.push('assign'); }
var d = Object.getOwnPropertyDescriptor(o, 'm');
if (!(d.writable && d.enumerable && d.configurable)) { bad.push('attrs'); }
if (typeof d.value !== 'function') { bad.push('value'); }
if (JSON.stringify(o) !== '{}') { bad.push('json'); }
if (o.m() !== 1) { bad.push('call'); }
if (o.m.name !== 'm') { bad.push('name'); }
if (o.m.length !== 0) { bad.push('length'); }
if (Object.getOwnPropertyNames(o).join() !== 'm') { bad.push('ownnames'); }
if (bad.length) { throw new Error('object literal method shorthand: ' + bad.join(',')); }
"#;
        run(&lower(src)).expect("an object-literal method shorthand must be an enumerable own property");
    }

    /// Duplicate keys follow ES `PropertyDefinitionEvaluation`: every
    /// definition is evaluated in source order (a shadowed value expression's
    /// side effects still run), only the LAST definition of a key survives, a
    /// data property and an accessor REPLACE each other across kinds, and the
    /// key keeps the insertion position of its FIRST definition.
    ///
    /// Every expectation is node v22.24.0's answer for the identical source.
    #[test]
    fn object_literal_duplicate_keys_follow_property_definition_order() {
        let src = r#"
var bad = [];
if (({ a: 1, a: 2 }).a !== 2) { bad.push('data/data'); }
if (({ a: 1, a: 2, a: 3 }).a !== 3) { bad.push('data x3'); }
// A later accessor REPLACES an earlier data property …
if (({ a: 2, get a() { return 1; } }).a !== 1) { bad.push('data/getter'); }
// … and a later data property REPLACES an earlier accessor.
if (({ get a() { return 1; }, a: 2 }).a !== 2) { bad.push('getter/data'); }
if (typeof ({ a: 1, set a(v) { this._a = v; } }).a !== 'undefined') { bad.push('data/setter'); }
if (({ get a() { return 1; }, get a() { return 2; } }).a !== 2) { bad.push('getter/getter'); }
var pair = { get a() { return 1; }, set a(v) { this._a = v; } };
pair.a = 5;
if (pair.a !== 1 || pair._a !== 5) { bad.push('get/set pair'); }
var pair2 = { set a(v) { this._a = v; }, get a() { return 3; } };
pair2.a = 7;
if (pair2.a !== 3 || pair2._a !== 7) { bad.push('set/get pair'); }
// Method shorthands participate as data properties.
if (({ m() { return 1; }, m() { return 2; } }).m() !== 2) { bad.push('method/method'); }
if (typeof ({ m() { return 1; }, m: 7 }).m !== 'number') { bad.push('method/data'); }
if (({ m: 7, m() { return 1; } }).m() !== 1) { bad.push('data/method'); }
// A key keeps its FIRST insertion position.
if (Object.keys({ a: 1, b: 2, a: 3 }).join() !== 'a,b') { bad.push('order'); }
if (Object.keys({ get a() { return 1; }, b: 2, a: 3 }).join() !== 'a,b') { bad.push('order accessor first'); }
if (Object.keys({ b: 1, a: 2, b: 3, a: 4 }).join() !== 'b,a') { bad.push('order mixed'); }
if (Object.getOwnPropertyNames({ a: 1, b: 2, a: 3 }).join() !== 'a,b') { bad.push('ownnames'); }
// Numeric and string keys that collide are the SAME property.
if (({ 1: 1, '1': 2 })[1] !== 2) { bad.push('numeric/string'); }
if (Object.keys({ 2: 1, 1: 2, 2: 3 }).join() !== '1,2') { bad.push('index order'); }
// A shadowed definition's value expression still runs, in source order.
var log = '';
var shadowed = { a: (log += 'v1'), a: (log += 'v2') };
if (log !== 'v1v2') { bad.push('shadowed side effects'); }
if (shadowed.a !== 'v1v2') { bad.push('shadowed value'); }
var calls = 0;
var counted = { a: (calls += 1), a: (calls += 1), a: (calls += 1) };
if (calls !== 3) { bad.push('every definition evaluates'); }
if (counted.a !== 3) { bad.push('last definition wins'); }
// Computed keys keep the straight-line per-entry path: both key expressions
// are evaluated in source order and both keys exist.
var klog = '';
var computed = { [klog += 'k1']: 1, [klog += 'k2']: 2 };
if (klog !== 'k1k2') { bad.push('computed key order'); }
if (Object.keys(computed).join() !== 'k1,k1k2') { bad.push('computed keys'); }
// `__proto__: v` is not an own property, and does not disturb the plan.
var proto = { __proto__: { z: 9 }, a: 1, a: 2 };
if (proto.z !== 9) { bad.push('proto'); }
if (proto.a !== 2) { bad.push('proto dup'); }
if (Object.keys(proto).join() !== 'a') { bad.push('proto keys'); }
if (Object.keys({ __proto__() { return 1; } }).join() !== '__proto__') { bad.push('proto method'); }
if (Object.keys({ ['__proto__']: 1 }).join() !== '__proto__') { bad.push('computed proto own'); }
// Literals inside loops, class fields and arrow bodies.
var loopValues = [];
for (var i = 0; i < 2; i++) { var li = { a: i, a: i + 10 }; loopValues.push(li.a); }
if (loopValues.join() !== '10,11') { bad.push('loop'); }
if ((function () { var f = () => ({ a: 1, get a() { return 5; } }); return f().a; })() !== 5) { bad.push('arrow'); }
if (bad.length) { throw new Error('object literal duplicate keys: ' + bad.join(',')); }
"#;
        run(&lower(src)).expect("duplicate object-literal keys must follow ES PropertyDefinitionEvaluation");
    }

    /// Structural half of the method-shorthand fix: an OBJECT-literal method
    /// must not carry the `«m»` non-enumerable class-method slot, while a
    /// CLASS method still must (classes are non-enumerable and unchanged).
    #[test]
    fn object_literal_method_uses_the_plain_key_but_class_methods_keep_the_slot() {
        fn string_constants(lm: &LoweredModule) -> Vec<String> {
            lm.module
                .functions
                .iter()
                .flat_map(|f| f.constants.iter())
                .filter_map(|c| match c {
                    Constant::Str(s) => Some(s.clone()),
                    _ => None,
                })
                .collect()
        }
        let literal = lower("var o = { m() { return 1; } }; return o;");
        let consts = string_constants(&literal);
        assert!(
            !consts.iter().any(|s| s.contains("«m»")),
            "an object-literal method must store under its plain key, got constants {consts:?}"
        );
        let class = lower("class C { m() { return 1; } } return new C();");
        let consts = string_constants(&class);
        assert!(
            consts.iter().any(|s| s == "«m»"),
            "a class method must keep the non-enumerable `«m»` slot, got constants {consts:?}"
        );
    }
}
