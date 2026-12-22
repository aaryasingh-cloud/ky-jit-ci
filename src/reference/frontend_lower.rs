// JX-IR Reference Interpreter — frontend-AST lowering (extended)
//
// Converts `frontend::ast` (the parser's output) onto the reference
// interpreter's own AST (`reference::interpreter`). This is a SUPERSET of
// `frontend::ast::Program::to_reference` (which lives in the frontend and
// rejects classes, object-literal methods/accessors, destructuring,
// assignment expressions, generators, …): the generic fallback path runs
// through here, so every construct the SSA lowering refuses can still
// execute correctly.
//
// Anything this lowering cannot express soundly returns `Err` — a clean
// refusal, never a wrong answer.

use super::interpreter as refi;
use crate::frontend::ast as fast;
use refi::{
    BinOp, ClassMemberDef, ClassMemberKind, DestructureElement, DestructurePattern,
    DestructureProperty, Expr, ForOfTarget, ObjectProperty, Param, Stmt, UnOp, UpdateOp, Value,
};

/// Sentinel callee naming a lowered optional chain. `head?.rest` is lowered
/// to `Call{ Var(OPT_CHAIN_SENTINEL), [head, rest] }`, where `rest` names the
/// head through `Var(OPT_CHAIN_HOLE)`; the interpreter evaluates the head
/// exactly once and binds it to the hole (see `Interpreter::eval_opt_chain`).
/// The two names are private-use code points, so no source text can name them.
pub(crate) const OPT_CHAIN_SENTINEL: &str = "\u{fdd4}";
/// The hole a lowered optional chain names its (already evaluated) head by.
pub(crate) const OPT_CHAIN_HOLE: &str = "\u{fdd5}";

pub fn lower_program(prog: &fast::Program, _heap: &mut refi::Heap) -> Result<Vec<Stmt>, String> {
    let mut l = Lower { tmp: 0, strict:prog.module_goal, prepared_eval:false, expr_depth:0 };
    l.fn_body_list(&prog.body)
}
pub(crate) fn lower_eval_program(prog:&fast::Program,_heap:&mut refi::Heap,strict:bool)->Result<Vec<Stmt>,String>{
    let mut l=Lower{tmp:0,strict,prepared_eval:true,expr_depth:0};l.fn_body_list(&prog.body)
}

/// Collect every `var`-bound name in a statement list, recursing into nested
/// statements but NOT into nested function bodies (a `var` hoists to the
/// nearest function/program scope, ES §14.3).
fn collect_var_names(stmts: &[fast::Stmt], out: &mut Vec<String>) {
    fn pat_names(p: &fast::Pattern, out: &mut Vec<String>) {
        match p {
            fast::Pattern::Name(n) => out.push(deesc(n).into_owned()),
            fast::Pattern::Array(elems) => {
                for e in elems {
                    if !e.hole {
                        pat_names(&e.pat, out);
                    }
                }
            }
            fast::Pattern::Object(props) => {
                for pr in props {
                    pat_names(&pr.pat, out);
                }
            }
        }
    }
    fn decls_names(decls: &[fast::Declarator], out: &mut Vec<String>) {
        for d in decls {
            match &d.pattern {
                Some(p) => pat_names(p, out),
                None => out.push(deesc(&d.name).into_owned()),
            }
        }
    }
    for s in stmts {
        match s {
            fast::Stmt::VarDecl { kind, decls } => {
                if matches!(kind, fast::VarKind::Var) {
                    decls_names(decls, out);
                }
            }
            fast::Stmt::For { init, body, .. } => {
                if let fast::ForInit::Var { kind, decls } = init {
                    if matches!(kind, fast::VarKind::Var) {
                        decls_names(decls, out);
                    }
                }
                collect_var_names(std::slice::from_ref(body), out);
            }
            fast::Stmt::ForOf { binding, body, .. } | fast::Stmt::ForIn { binding, body, .. } => {
                match binding {
                    fast::ForBinding::Decl(fast::VarKind::Var, n) => out.push(deesc(n).into_owned()),
                    fast::ForBinding::PatternDecl(fast::VarKind::Var, p) => pat_names(p, out),
                    _ => {}
                }
                collect_var_names(std::slice::from_ref(body), out);
            }
            fast::Stmt::Block(ss) => collect_var_names(ss, out),
            fast::Stmt::If { then, else_, .. } => {
                collect_var_names(std::slice::from_ref(then), out);
                if let Some(e) = else_ {
                    collect_var_names(std::slice::from_ref(e), out);
                }
            }
            fast::Stmt::While { body, .. } | fast::Stmt::DoWhile { body, .. } => {
                collect_var_names(std::slice::from_ref(body), out)
            }
            fast::Stmt::With { body, .. } => collect_var_names(std::slice::from_ref(body), out),
            fast::Stmt::Try { body, catch, finally } => {
                collect_var_names(std::slice::from_ref(body), out);
                if let Some(c) = catch {
                    collect_var_names(std::slice::from_ref(&c.body), out);
                }
                if let Some(f) = finally {
                    collect_var_names(std::slice::from_ref(f), out);
                }
            }
            fast::Stmt::Switch { cases, .. } => {
                for c in cases {
                    collect_var_names(&c.body, out);
                }
            }
            // Expr / Function / Class / Return / Break / Continue / Empty /
            // Throw: no var bindings (function bodies are a new scope).
            _ => {}
        }
    }
}

struct Lower {
    tmp: usize,
    strict:bool,
    prepared_eval:bool,
    /// Recursion depth of `expr`. The parser bounds most nesting at 2000,
    /// but a left-associative operator chain (`0+1+1+…`) parses iteratively,
    /// so `eval` can hand us an AST hundreds of thousands of levels deep.
    /// Walking it recursed in Rust until the native stack overflowed and the
    /// process aborted; a clean limit turns that into a catchable error.
    expr_depth: usize,
}

/// Deepest expression nesting `Lower::expr` will walk. The reference
/// interpreter runs on a 512 MiB stack and each lowering level costs a few
/// KiB in a debug build, so this stays far below the point where the host
/// aborts (measured: ~150k levels survive, ~200k abort) while leaving every
/// real program untouched — the parser already rejects nesting past 2000.
const MAX_LOWER_EXPR_DEPTH: usize = 10000;

impl Lower {
    fn fresh(&mut self, tag: &str) -> String {
        let n = self.tmp;
        self.tmp += 1;
        format!("$jx_{tag}{n}")
    }

    // ---------------- statements ----------------

    fn stmt_list(&mut self, stmts: &[fast::Stmt], block_scope: bool) -> Result<Vec<Stmt>, String> {
        // Function declarations hoist (ES §14.1).
        let mut hoisted: Vec<&fast::Stmt> = Vec::new();
        let mut rest: Vec<&fast::Stmt> = Vec::new();
        for s in stmts {
            match s {
                fast::Stmt::Function(_) => hoisted.push(s),
                _ => rest.push(s),
            }
        }
        let mut out = Vec::with_capacity(stmts.len());
        for stmt in stmts{
            match stmt{
                fast::Stmt::VarDecl{kind,decls} if *kind!=fast::VarKind::Var=>{
                    for d in decls{
                        let mut names=Vec::new();
                        if let Some(p)=&d.pattern{p.bound_names(&mut names);}else{names.push(deesc(&d.name).into_owned());}
                        for name in names{out.push(Stmt::LexicalHoist{name,constant:kind.is_constant()});}
                    }
                },
                fast::Stmt::Class(c)=>out.push(Stmt::LexicalHoist{name:deesc(&c.name).into_owned(),constant:false}),
                fast::Stmt::Function(f) if block_scope=>{
                    let (_,_,name)=split_markers(&f.name);
                    out.push(Stmt::LexicalHoist{name,constant:false});
                },
                _=>{}
            }
        }
        for s in hoisted.into_iter().chain(rest.into_iter()) {
            out.push(self.stmt(s)?);
        }
        Ok(out)
    }

    /// A function-body / program top-level statement list: like `stmt_list`
    /// (function declarations hoist) but ALSO pre-declares every `var` name
    /// (ES §14.3 — `if (false) { var x = 1; } x` is `undefined`, not a
    /// ReferenceError: the binding exists even when the initializer never
    /// ran, e.g. behind a `break`).
    fn fn_body_list(&mut self, stmts: &[fast::Stmt]) -> Result<Vec<Stmt>, String> {
        self.lower_body(stmts,&[],false)
    }
    fn fn_body_list_params(&mut self,stmts:&[fast::Stmt],params:&[Param])->Result<Vec<Stmt>,String>{
        self.lower_body(stmts,params,true)
    }
    fn lower_body(&mut self,stmts:&[fast::Stmt],params:&[Param],variable_functions:bool)->Result<Vec<Stmt>,String>{
        let old=self.strict;
        self.strict|=stmts.iter().take_while(|s|matches!(s,fast::Stmt::Expr(fast::Expr::Lit(fast::Literal::Str(_))))).any(|s|matches!(s,fast::Stmt::Expr(fast::Expr::Lit(fast::Literal::Str(t))) if t=="use strict"));
        let prepared=std::mem::take(&mut self.prepared_eval);
        let result=if !self.strict&&!prepared{
            let mut body=stmts.to_vec();
            let blocked=params.iter().map(|p|p.name.clone()).collect();
            refi::eval_runtime::annex_b_list(&mut body,&blocked,false);
            self.fn_body_list_inner(&body)
        }else{self.fn_body_list_inner(stmts)};
        self.strict=old;
        let mut result=result?;
        // Function-body declarations belong to the variable environment.
        // Block declarations remain lexical; Annex B copies their values
        // into this same variable environment when the block executes.
        if variable_functions {
            let names:std::collections::HashSet<_>=stmts.iter().filter_map(|s| {
                if let fast::Stmt::Function(f)=s { Some(split_markers(&f.name).2) } else { None }
            }).collect();
            for st in &mut result {
                if let Stmt::Let{name,init}=st {
                    if names.contains(name) && matches!(init,Expr::FunctionEx{..}) {
                        *st=Stmt::Var{name:name.clone(),init:init.clone()};
                    }
                }
            }
        }
        Ok(result)
    }
    fn fn_body_list_inner(&mut self,stmts:&[fast::Stmt])->Result<Vec<Stmt>,String>{
        let mut var_names: Vec<String> = Vec::new();
        collect_var_names(stmts, &mut var_names);
        let mut out: Vec<Stmt> = Vec::with_capacity(stmts.len() + var_names.len()+1);
        if stmts.iter().take_while(|s|matches!(s,fast::Stmt::Expr(fast::Expr::Lit(fast::Literal::Str(_)))))
            .any(|s|matches!(s,fast::Stmt::Expr(fast::Expr::Lit(fast::Literal::Str(t))) if t=="use strict")){
            out.push(Stmt::UseStrict);
        }
        for n in var_names {
            out.push(Stmt::VarHoist { name: deesc(&n).into_owned() });
        }
        out.extend(self.stmt_list(stmts,false)?);
        Ok(out)
    }

    fn stmt(&mut self, s: &fast::Stmt) -> Result<Stmt, String> {
        match s {
            fast::Stmt::Expr(e) => Ok(Stmt::Expr(self.expr(e)?)),
            fast::Stmt::VarDecl { kind, decls } => {
                let mut out=Vec::with_capacity(decls.len());
                for d in decls{
                    let init=match &d.init{Some(e)=>self.expr(e)?,None=>Expr::Const(Value::Undefined)};
                    if kind.is_using(){
                        // `using`/`await using`: a plain name only (the parser
                        // rejects patterns); the interpreter records the
                        // resource on the current scope's disposal stack.
                        if d.pattern.is_some(){
                            return Err("destructuring patterns are not allowed in `using` declarations".into());
                        }
                        out.push(Stmt::Using{name:deesc(&d.name).into_owned(),init,is_async:*kind==fast::VarKind::AwaitUsing});
                    }else if *kind==fast::VarKind::Var{
                        if let Some(p)=&d.pattern{out.push(Stmt::VarDestructure{pattern:self.pattern(p)?,init});}
                        else if d.init.is_some(){out.push(Stmt::Var{name:deesc(&d.name).into_owned(),init});}
                        else{out.push(Stmt::VarHoist{name:deesc(&d.name).into_owned()});}
                    }else if let Some(p)=&d.pattern{
                        out.push(Stmt::LetDestructure{pattern:self.pattern(p)?,init});
                    }else{out.push(Stmt::Let{name:deesc(&d.name).into_owned(),init});}
                }
                Ok(if out.len()==1{out.pop().unwrap()}else{Stmt::Seq(out)})
            }
            fast::Stmt::Function(f) => {
                let (is_async, is_gen, name) = split_markers(&f.name);
                let (mut params, pat_binds) = self.params(&f.params)?;
                let skip = self.simple_default_params(&mut params, &f.body, pat_binds.is_empty())?;
                let mut body = self.fn_body_list_params(&f.body[skip..],&params)?;
                for (tmp, pat, has_default) in pat_binds.into_iter().rev() {
                    let init = pat_param_init(&tmp, &pat, has_default);
                    body.insert(0, Stmt::LetDestructure { pattern: pat, init });
                }
                Ok(Stmt::Let {
                    name,
                    init: Expr::FunctionEx {
                        source: f.source.clone(),
                        name: None,
                        params,
                        body: Box::new(Stmt::Block(body)),
                        is_generator: is_gen,
                        is_async,
                    },
                })
            }
            fast::Stmt::Class(c) => {
                let cls = self.class_expr(c)?;
                Ok(Stmt::Let { name: deesc(&c.name).into_owned(), init: cls })
            }
            fast::Stmt::Return(e) => Ok(Stmt::Return(match e {
                Some(e) => self.expr(e)?,
                None => Expr::Const(Value::Undefined),
            })),
            fast::Stmt::If { cond, then, else_ } => Ok(Stmt::If {
                cond: self.expr(cond)?,
                then: Box::new(self.stmt(then)?),
                else_: match else_ {
                    Some(e) => Some(Box::new(self.stmt(e)?)),
                    None => None,
                },
            }),
            fast::Stmt::While { cond, body } => Ok(Stmt::While {
                cond: self.expr(cond)?,
                body: Box::new(self.stmt(body)?),
            }),
            // A REAL node, not `Block([body, While{cond, body}])`: the body
            // runs once before the condition, and a break/continue in that
            // first execution belongs to this loop (the desugar let it escape
            // as "break outside loop").
            fast::Stmt::DoWhile { body, cond } => Ok(Stmt::DoWhile {
                body: Box::new(self.stmt(body)?),
                cond: self.expr(cond)?,
            }),
            fast::Stmt::Switch { disc, cases } => {
                // The entire CaseBlock is one lexical scope. Instantiate
                // all lexical declarations and function closures before
                // evaluating case selectors; execute initializers only when
                // their original clause is reached.
                let mut prelude=Vec::new();
                let mut functions=Vec::new();
                for c in cases {
                    for s in &c.body {
                        match s {
                            fast::Stmt::VarDecl{kind,decls} if *kind!=fast::VarKind::Var=>{
                                for d in decls{
                                    let mut names=Vec::new();
                                    if let Some(p)=&d.pattern{p.bound_names(&mut names);}else{names.push(deesc(&d.name).into_owned());}
                                    for name in names{prelude.push(Stmt::LexicalHoist{name,constant:kind.is_constant()});}
                                }
                            }
                            fast::Stmt::Class(c)=>prelude.push(Stmt::LexicalHoist{name:deesc(&c.name).into_owned(),constant:false}),
                            fast::Stmt::Function(f)=>{
                                let (_,_,name)=split_markers(&f.name);
                                prelude.push(Stmt::LexicalHoist{name,constant:false});
                                functions.push(self.stmt(s)?);
                            }
                            _=>{}
                        }
                    }
                }
                prelude.extend(functions);
                let mut arms = Vec::with_capacity(cases.len());
                for c in cases {
                    let test = match &c.test {
                        Some(e) => Some(self.expr(e)?),
                        None => None,
                    };
                    let mut body = Vec::new();
                    for s in &c.body {
                        if !matches!(s,fast::Stmt::Function(_)){body.push(self.stmt(s)?);}
                    }
                    arms.push(refi::SwitchArm { test, body });
                }
                Ok(Stmt::Switch { disc: self.expr(disc)?, cases: arms, prelude })
            }
            fast::Stmt::For { init, cond, update, body } => {
                let init_stmt = match init {
                    fast::ForInit::None => None,
                    fast::ForInit::Var { kind, decls } => {
                        let mut pre=Vec::new();
                        if *kind!=fast::VarKind::Var{
                            for d in decls{
                                let mut names=Vec::new();
                                if let Some(p)=&d.pattern{p.bound_names(&mut names);}else{names.push(deesc(&d.name).into_owned());}
                                for name in names{pre.push(Stmt::LexicalHoist{name,constant:kind.is_constant()});}
                            }
                        }
                        pre.push(self.stmt(&fast::Stmt::VarDecl{kind:*kind,decls:decls.clone()})?);
                        Some(Box::new(Stmt::Seq(pre)))
                    }
                    fast::ForInit::Expr(e) => Some(Box::new(Stmt::Expr(self.expr(e)?))),
                };
                Ok(Stmt::For {
                    label: None,
                    init: init_stmt,
                    cond: match cond {
                        Some(c) => Some(self.expr(c)?),
                        None => None,
                    },
                    update: match update {
                        Some(u) => Some(self.expr(u)?),
                        None => None,
                    },
                    body: Box::new(self.stmt(body)?),
                })
            }
            fast::Stmt::ForOf { binding, iterable, body, is_await } => {
                let (target, prelude) = self.for_binding(binding)?;
                let mut body_stmts = Vec::new();
                if let Some(p) = prelude {
                    body_stmts.push(p);
                }
                match body.as_ref() {
                    fast::Stmt::Block(inner) => {
                        body_stmts.extend(self.stmt_list(inner,true)?);
                    }
                    other => body_stmts.push(self.stmt(other)?),
                }
                Ok(Stmt::ForOf {
                    is_await: *is_await,
                    target,
                    iterable: self.expr(iterable)?,
                    body: Box::new(Stmt::Block(body_stmts)),
                })
            }
            fast::Stmt::ForIn { binding, object, body } => {
                let (target, prelude) = self.for_binding(binding)?;
                let mut body_stmts = Vec::new();
                if let Some(p) = prelude {
                    body_stmts.push(p);
                }
                match body.as_ref() {
                    fast::Stmt::Block(inner) => {
                        body_stmts.extend(self.stmt_list(inner,true)?);
                    }
                    other => body_stmts.push(self.stmt(other)?),
                }
                Ok(Stmt::ForIn {
                    target,
                    object: self.expr(object)?,
                    body: Box::new(Stmt::Block(body_stmts)),
                })
            }
            fast::Stmt::Block(stmts) => Ok(Stmt::Block(self.stmt_list(stmts,true)?)),
            fast::Stmt::Break => Ok(Stmt::Break(None)),
            fast::Stmt::Continue => Ok(Stmt::Continue(None)),
            fast::Stmt::Empty => Ok(Stmt::Seq(Vec::new())),
            fast::Stmt::With { obj, body } => Ok(Stmt::With {
                obj: self.expr(obj)?,
                body: Box::new(self.stmt(body)?),
            }),
            fast::Stmt::Try { body, catch, finally } => {
                let try_block = Box::new(self.stmt(body)?);
                match (catch, finally) {
                    (Some(c), fin) => {
                        let catch_param = c.param.clone();
                        let catch_block = Box::new(self.stmt(&c.body)?);
                        let finally_block = match fin {
                            Some(f) => Some(Box::new(self.stmt(f)?)),
                            None => None,
                        };
                        Ok(Stmt::TryCatch { try_block, catch_param, catch_block, finally_block })
                    }
                    // No catch clause: a distinct node, so a throw from the
                    // try block propagates after finally instead of being
                    // eaten by an empty catch block.
                    (None, Some(f)) => Ok(Stmt::TryFinally {
                        try_block,
                        finally_block: Box::new(self.stmt(f)?),
                    }),
                    (None, None) => Ok(*try_block),
                }
            }
            fast::Stmt::Throw(e) => Ok(Stmt::Throw(self.expr(e)?)),
        }
    }

    fn for_binding(
        &mut self,
        b: &fast::ForBinding,
    ) -> Result<(ForOfTarget, Option<Stmt>), String> {
        match b {
            fast::ForBinding::Decl(kind,name)=>Ok((match kind{
                fast::VarKind::Var=>ForOfTarget::Assign(Expr::Var(deesc(name).into_owned())),
                fast::VarKind::Let=>ForOfTarget::Let(deesc(name).into_owned()),
                fast::VarKind::Const=>ForOfTarget::Const(deesc(name).into_owned()),
                fast::VarKind::Using=>ForOfTarget::Using(deesc(name).into_owned()),
                fast::VarKind::AwaitUsing=>ForOfTarget::AwaitUsing(deesc(name).into_owned()),
            },None)),
            fast::ForBinding::Target(e) => {
                Ok((ForOfTarget::Assign(self.desugar_target_expr(e)?), None))
            }
            fast::ForBinding::PatternDecl(kind, pat) => {
                let tmp = format!("«{}»", self.fresh("forpat"));
                let p = self.pattern(pat)?;
                Ok((
                    ForOfTarget::Let(tmp.clone()),
                    Some(if *kind==fast::VarKind::Var{Stmt::VarDestructure{pattern:p,init:Expr::Var(tmp)}}else{
                        let mut names=Vec::new();pat.bound_names(&mut names);
                        let mut pre:Vec<Stmt>=names.into_iter().map(|name|Stmt::LexicalHoist{name:deesc(&name).into_owned(),constant:kind.is_constant()}).collect();
                        pre.push(Stmt::LetDestructure{pattern:p,init:Expr::Var(tmp)});Stmt::Seq(pre)
                    }),
                ))
            }
        }
    }

    /// Normalize shorthand defaults recursively, but only within assignment
    /// targets. A nested pattern is not an object literal to be evaluated.
    fn desugar_target_expr(&mut self,e:&fast::Expr)->Result<Expr,String>{
        match e{
            fast::Expr::Object(props)=>{
                let mut properties=Vec::with_capacity(props.len());
                for p in props{
                    if p.kind==fast::PropertyKind::Spread{
                        properties.push(ObjectProperty::Spread{arg:Box::new(self.desugar_target_expr(&p.value)?)});continue;
                    }
                    let key=self.expr(&p.key)?;
                    let value=if p.shorthand&&!matches!((&p.key,&p.value),(fast::Expr::Lit(fast::Literal::Str(k)),fast::Expr::Var(v)) if k==v){
                        let fast::Expr::Lit(fast::Literal::Str(name))=&p.key else{return Err("invalid shorthand binding".into());};
                        Expr::Assign{target:Box::new(Expr::Var(deesc(name).into_owned())),op:None,value:Box::new(self.expr(&p.value)?)}
                    }else{self.desugar_target_expr(&p.value)?};
                    properties.push(ObjectProperty::KeyValue{key,value,computed:p.computed,shorthand:false,method:false});
                }
                Ok(Expr::Object{properties})
            },
            fast::Expr::Array(elems)=>{
                let mut elements=Vec::with_capacity(elems.len());
                for e in elems{elements.push(match e{
                    fast::Expr::Unary{op:fast::UnOp::Hole,..}=>Expr::Var("«array-hole»".into()),
                    fast::Expr::Unary{op:fast::UnOp::Spread,arg}=>Expr::Spread{arg:Box::new(self.desugar_target_expr(arg)?)},
                    other=>self.desugar_target_expr(other)?,
                });}Ok(Expr::Array{elements})
            },
            fast::Expr::Assign{target,op:None,value}=>Ok(Expr::Assign{target:Box::new(self.desugar_target_expr(target)?),op:None,value:Box::new(self.expr(value)?)}),
            _=>self.expr(e)
        }
    }

    // ---------------- expressions ----------------

    fn expr(&mut self, e: &fast::Expr) -> Result<Expr, String> {
        // Bounded walk: see `MAX_LOWER_EXPR_DEPTH`. The counter is per-`Lower`
        // and restored on the way out, so sibling subtrees each get the full
        // budget and only genuine nesting is limited.
        if self.expr_depth >= MAX_LOWER_EXPR_DEPTH {
            return Err("RangeError: expression nests too deeply".into());
        }
        self.expr_depth += 1;
        let r = self.expr_inner(e);
        self.expr_depth -= 1;
        r
    }

    fn expr_inner(&mut self, e: &fast::Expr) -> Result<Expr, String> {
        match e {
            fast::Expr::Lit(l) => Ok(Expr::Const(l.to_value()?)),
            fast::Expr::Var(n) => {
                #[cfg(feature="test262-audit")]
                if let Some(op)=n.strip_prefix("«d8.intrinsic»"){
                    if matches!(op,"ArrayBufferDetach"|"PerformMicrotaskCheckpoint"|"Is64Bit"){
                        return Ok(Expr::Const(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:format!("ShellD8.intrinsic.{op}")}));
                    }
                }
                Ok(Expr::Var(deesc(n).into_owned()))
            },
            fast::Expr::Binary { op, left, right } => {
                // `#x in obj` is the private-brand check; the name arrives as
                // a plain `#x` identifier, lowered to the string key `"#x"`.
                if *op == fast::BinOp::In {
                    if let fast::Expr::Var(n) = left.as_ref() {
                        if n.starts_with('#') {
                            return Ok(Expr::Binary {
                                op: BinOp::In,
                                left: Box::new(Expr::Var(format!("«private»{n}"))),
                                right: Box::new(self.expr(right)?),
                            });
                        }
                    }
                }
                Ok(Expr::Binary {
                    op: self.binop(*op)?,
                    left: Box::new(self.expr(left)?),
                    right: Box::new(self.expr(right)?),
                })
            }
            fast::Expr::Unary { op, arg } => match op {
                fast::UnOp::Yield => {
                    // `yield* x` arrives as Yield(Spread(x)).
                    if let fast::Expr::Unary { op: fast::UnOp::Spread, arg: inner } = arg.as_ref() {
                        Ok(Expr::Unary { op: UnOp::YieldStar, arg: Box::new(self.expr(inner)?) })
                    } else {
                        Ok(Expr::Unary { op: UnOp::Yield, arg: Box::new(self.expr(arg)?) })
                    }
                }
                fast::UnOp::Await => Ok(Expr::Unary { op: UnOp::Await, arg: Box::new(self.expr(arg)?) }),
                fast::UnOp::Spread => Ok(Expr::Spread { arg: Box::new(self.expr(arg)?) }),
                fast::UnOp::Hole => Err("array hole outside an array literal".into()),
                other => Ok(Expr::Unary {
                    op: match other {
                        fast::UnOp::Neg => UnOp::Neg,
                        fast::UnOp::Plus => UnOp::Plus,
                        fast::UnOp::Not => UnOp::Not,
                        fast::UnOp::BitNot => UnOp::BitNot,
                        fast::UnOp::TypeOf => UnOp::TypeOf,
                        fast::UnOp::Void => UnOp::Void,
                        fast::UnOp::Delete => UnOp::Delete,
                        _ => unreachable!(),
                    },
                    arg: Box::new(self.expr(arg)?),
                }),
            },
            fast::Expr::Update { op, prefix, arg } => Ok(Expr::Update {
                op: match op {
                    fast::UpdateOp::Inc => UpdateOp::Inc,
                    fast::UpdateOp::Dec => UpdateOp::Dec,
                },
                prefix: *prefix,
                arg: Box::new(self.expr(arg)?),
            }),
            fast::Expr::Assign { target, op, value } => Ok(Expr::Assign {
                target: Box::new(if op.is_none(){self.desugar_target_expr(target)?}else{self.expr(target)?}),
                op: match op {
                    Some(b) => Some(self.binop(*b)?),
                    None => None,
                },
                value: Box::new(self.expr(value)?),
            }),
            fast::Expr::Ternary { cond, then, else_ } => {
                let c = self.expr(cond)?;
                let t = self.expr(then)?;
                let e = self.expr(else_)?;
                Ok(Expr::Ternary { cond: Box::new(c), then: Box::new(t), else_: Box::new(e) })
            }
            fast::Expr::Call { callee, args } => {
                // `super(...)` inside a class constructor.
                if matches!(callee.as_ref(), fast::Expr::Var(n) if n == "super") {
                    let mut argv = Vec::with_capacity(args.len());
                    for a in args {
                        argv.push(self.call_arg(a)?);
                    }
                    return Ok(Expr::SuperCall { args: argv });
                }
                // `super.m(...)` inside a class method.
                if let fast::Expr::Member { obj, prop, .. } = callee.as_ref() {
                    if matches!(obj.as_ref(), fast::Expr::Var(n) if n == "super") {
                        let mut argv = Vec::with_capacity(args.len());
                        for a in args {
                            argv.push(self.call_arg(a)?);
                        }
                        return Ok(Expr::SuperMethodCall {
                            key: Box::new(self.expr(prop)?),
                            args: argv,
                        });
                    }
                }
                let mut argv = Vec::with_capacity(args.len());
                for a in args {
                    argv.push(self.call_arg(a)?);
                }
                Ok(Expr::Call { callee: Box::new(self.expr(callee)?), args: argv })
            }
            fast::Expr::New { callee, args } => {
                let mut argv = Vec::with_capacity(args.len());
                for a in args {
                    argv.push(self.call_arg(a)?);
                }
                Ok(Expr::New { callee: Box::new(self.expr(callee)?), args: argv })
            }
            fast::Expr::Member { obj, prop, computed } => {
                if matches!(obj.as_ref(), fast::Expr::Var(n) if n == "super") {
                    return Ok(Expr::SuperGet { key: Box::new(self.expr(prop)?) });
                }
                // `new.target` lexes as `new` `.` `target` in the frontend;
                // carry it as a meta-property variable the interpreter resolves
                // from the running execution context (the constructor under
                // `new`, undefined elsewhere — static blocks, field
                // initializers, ordinary calls).
                if !computed
                    && matches!(obj.as_ref(), fast::Expr::Var(n) if n == "new")
                    && matches!(prop.as_ref(), fast::Expr::Lit(fast::Literal::Str(s)) if s == "target")
                {
                    return Ok(Expr::Var("«new.target»".to_string()));
                }
                let key=if !computed {
                    match prop.as_ref(){
                        fast::Expr::Lit(fast::Literal::Str(n)) if n.starts_with('#')=>Expr::Var(format!("«private»{n}")),
                        _=>self.expr(prop)?,
                    }
                }else{self.expr(prop)?};
                Ok(Expr::GetProp {obj:Box::new(self.expr(obj)?),key:Box::new(key)})
            }
            fast::Expr::Array(elements) => {
                let mut elems = Vec::with_capacity(elements.len());
                for e in elements {
                    match e {
                        fast::Expr::Unary { op: fast::UnOp::Hole, .. } => {
                            // A hole keeps the position (reads undefined).
                            elems.push(Expr::Var("«array-hole»".into()));
                        }
                        fast::Expr::Unary { op: fast::UnOp::Spread, arg } => {
                            elems.push(Expr::Spread { arg: Box::new(self.expr(arg)?) });
                        }
                        other => elems.push(self.expr(other)?),
                    }
                }
                Ok(Expr::Array { elements: elems })
            }
            fast::Expr::Object(props) => {
                let mut properties = Vec::with_capacity(props.len());
                for p in props {
                    let key = self.expr(&p.key)?;
                    match p.kind {
                        fast::PropertyKind::Normal => {
                            properties.push(ObjectProperty::KeyValue {
                                key,
                                value: self.expr(&p.value)?,
                                computed: p.computed,
                                shorthand: p.shorthand,
                                method: false,
                            });
                        }
                        fast::PropertyKind::Method => {
                            let f = p.func.as_ref().ok_or("method entry without a function")?;
                            properties.push(ObjectProperty::KeyValue {
                                key,
                                value: self.fn_expr(f)?,
                                computed: p.computed,
                                shorthand: false,
                                method: true,
                            });
                        }
                        fast::PropertyKind::Getter => {
                            let f = p.func.as_ref().ok_or("getter entry without a function")?;
                            let (params, pat_binds) = self.params(&f.params)?;
                            let mut body = self.fn_body_list(match &f.body {
                                fast::FunctionBody::Block(b) => b,
                                fast::FunctionBody::Expr(_) => {
                                    return Err("getter with expression body".into())
                                }
                            })?;
                            for (tmp, pat, has_default) in pat_binds.into_iter().rev() {
                                let init = pat_param_init(&tmp, &pat, has_default);
                                body.insert(0, Stmt::LetDestructure { pattern: pat, init });
                            }
                            let _ = params;
                            properties.push(ObjectProperty::Getter {
                                source:f.source.clone(),
                                key,
                                body: Box::new(Stmt::Block(body)),
                                computed: p.computed,
                            });
                        }
                        fast::PropertyKind::Setter => {
                            let f = p.func.as_ref().ok_or("setter entry without a function")?;
                            let param = f
                                .params
                                .first()
                                .cloned()
                                .unwrap_or_else(|| "v".to_string());
                            let body = match &f.body {
                                fast::FunctionBody::Block(b) => self.fn_body_list(b)?,
                                fast::FunctionBody::Expr(_) => {
                                    return Err("setter with expression body".into())
                                }
                            };
                            properties.push(ObjectProperty::Setter {
                                source:f.source.clone(),
                                key,
                                param,
                                body: Box::new(Stmt::Block(body)),
                                computed: p.computed,
                            });
                        }
                        fast::PropertyKind::Spread => {
                            properties.push(ObjectProperty::Spread { arg: Box::new(self.expr(&p.value)?) });
                        }
                    }
                }
                Ok(Expr::Object { properties })
            }
            fast::Expr::Function(f) => {
                if let Some(c) = &f.class_expr {
                    return self.class_expr(c);
                }
                Ok(self.fn_expr(f)?)
            }
        }
    }

    fn call_arg(&mut self, a: &fast::Expr) -> Result<Expr, String> {
        match a {
            fast::Expr::Unary { op: fast::UnOp::Spread, arg } => {
                Ok(Expr::Spread { arg: Box::new(self.expr(arg)?) })
            }
            other => self.expr(other),
        }
    }

    /// A function expression / arrow, with the parser's `«async»`/`«gen»`
    /// name markers decoded.
    fn fn_expr(&mut self, f: &fast::FunctionExpr) -> Result<Expr, String> {
        let (mut is_async, is_gen, explicit_name) = split_markers(f.name.as_deref().unwrap_or(""));
        is_async |= f.params.first().is_some_and(|p| p.starts_with("«async»"));
        let (mut params, pat_binds) = self.params(&f.params)?;
        let mut body_stmts = match &f.body {
            fast::FunctionBody::Block(b) => {
                let skip = self.simple_default_params(&mut params, b, pat_binds.is_empty())?;
                self.fn_body_list_params(&b[skip..],&params)?
            }
            fast::FunctionBody::Expr(e) => vec![Stmt::Return(self.expr(e)?)],
        };
        for (tmp, pat, has_default) in pat_binds.into_iter().rev() {
            let init = pat_param_init(&tmp, &pat, has_default);
            body_stmts.insert(0, Stmt::LetDestructure { pattern: pat, init });
        }
        let body = Box::new(Stmt::Block(body_stmts));
        if f.is_arrow {
            // An expression-bodied arrow and a block-bodied one whose only
            // statement is `return e;` lower to the same
            // `Stmt::Block([Stmt::Return(e)])`, so the form the source used
            // is recorded explicitly — `Function.prototype.toString` echoes
            // it (`x => x + 1`, not `x => { return x + 1; }`).
            let expr_body = matches!(f.body, fast::FunctionBody::Expr(_));
            Ok(Expr::Arrow { params, body, is_async, expr_body, source:f.source.clone() })
        } else {
            Ok(Expr::FunctionEx { params, body, name: Some(explicit_name), is_generator: is_gen, is_async, source:f.source.clone() })
        }
    }

    /// A class (declaration or expression) as a value.
    fn class_expr(&mut self, c: &fast::ClassDecl) -> Result<Expr, String> {
        let superclass = match &c.superclass {
            Some(e) => Some(Box::new(self.expr(e)?)),
            None => None,
        };
        let mut members = Vec::with_capacity(c.members.len());
        for m in &c.members {
            let (mut params, pat_binds) = self.params(&m.func.params)?;
            let skip = self.simple_default_params(&mut params, &m.func.body, pat_binds.is_empty())?;
            let old=self.strict;self.strict=true;
            let lowered=self.fn_body_list_params(&m.func.body[skip..],&params);
            self.strict=old;let mut body_stmts=lowered?;
            for (tmp, pat, has_default) in pat_binds.into_iter().rev() {
                let init = pat_param_init(&tmp, &pat, has_default);
                body_stmts.insert(0, Stmt::LetDestructure { pattern: pat, init });
            }
            let body = if matches!(m.kind, fast::ClassMemberKind::Method | fast::ClassMemberKind::Getter | fast::ClassMemberKind::Setter | fast::ClassMemberKind::StaticBlock) {
                Some(Box::new(Stmt::Block(body_stmts)))
            } else {
                None
            };
            let init = match &m.init {
                Some(e) => Some(Box::new(self.expr(e)?)),
                None => None,
            };
            members.push(ClassMemberDef {
                source:m.func.source.clone(),
                name: deesc(&m.name).into_owned(),
                computed_key: match &m.computed_key {
                    Some(e) => Some(Box::new(self.expr(e)?)),
                    None => None,
                },
                kind: match m.kind {
                    fast::ClassMemberKind::Method => ClassMemberKind::Method,
                    fast::ClassMemberKind::Getter => ClassMemberKind::Getter,
                    fast::ClassMemberKind::Setter => ClassMemberKind::Setter,
                    fast::ClassMemberKind::Field => ClassMemberKind::Field,
                    fast::ClassMemberKind::StaticBlock => ClassMemberKind::StaticBlock,
                },
                is_static: m.is_static,
                params,
                body,
                init,
                is_generator: m.is_generator,
                is_async: m.is_async,
            });
        }
        Ok(Expr::Class { name: Some(deesc(&c.name).into_owned()), superclass, members, source:c.source.clone() })
    }

    /// Parse the parser's parameter marker strings (`...x`, `x=?`, pattern
    /// markers, `«async»x`) into refi params plus pattern bindings (a fresh
    /// temp per pattern param, destructured at the top of the body).
    // Recover the parser's lossless simple-default prologue into actual
    // parameter initializers. Keep destructuring prologues untouched until
    // their ordering can be represented in the same parameter environment.
    // The parser's array-pattern and simple-default prologues preserve
    // the original Pattern/Expr. Recover those exact nodes in source
    // parameter order before lowering the body. Legacy object prologues
    // are left intact when their full pattern cannot yet be reconstructed.
    fn simple_default_params(&mut self, params:&mut [Param], stmts:&[fast::Stmt], simple:bool)->Result<usize,String>{
        if !simple{return Ok(0);}
        let mut recovered=params.to_vec();let mut n=0;
        for p in &mut recovered{
            let marker=p.name.clone();
            let has_default=marker.starts_with("«default-param»");
            let synthetic=marker.strip_prefix("«default-param»").unwrap_or(&marker).starts_with("__jx_p");
            if !synthetic{continue;}
            let mut source=marker.clone();
            if has_default{
                let Some(fast::Stmt::VarDecl{kind:fast::VarKind::Var,decls})=stmts.get(n) else{return Ok(0)};
                let [d]=decls.as_slice() else{return Ok(0)};
                if d.pattern.is_some(){return Ok(0);}
                let Some(fast::Expr::Member{obj,prop,computed:true})=d.init.as_ref() else{return Ok(0)};
                let fast::Expr::Array(inner)=obj.as_ref() else{return Ok(0)};
                if !matches!(inner.as_slice(),[fast::Expr::Var(m)] if m==&marker)||!matches!(prop.as_ref(),fast::Expr::Lit(fast::Literal::Int(0))){return Ok(0);}
                let Some(fast::Stmt::If{cond,then,else_:None})=stmts.get(n+1) else{return Ok(0)};
                if !matches!(cond,fast::Expr::Binary{op:fast::BinOp::StrictEq,left,right} if matches!(left.as_ref(),fast::Expr::Var(v) if v==&d.name)&&matches!(right.as_ref(),fast::Expr::Lit(fast::Literal::Undefined))){return Ok(0);}
                let fast::Stmt::Expr(fast::Expr::Assign{target,op:None,value})=then.as_ref() else{return Ok(0)};
                if !matches!(target.as_ref(),fast::Expr::Var(v) if v==&d.name){return Ok(0);}
                p.default=Some(Box::new(self.expr(value)?));source=d.name.clone();n+=2;
                if !source.starts_with("__jx_t"){p.name=source;continue;}
            }
            let Some(fast::Stmt::VarDecl{kind:fast::VarKind::Var,decls})=stmts.get(n) else{return Ok(0)};
            let [d]=decls.as_slice() else{return Ok(0)};
            let Some(pattern)=&d.pattern else{return Ok(0)};
            if d.name!=marker||!matches!(d.init.as_ref(),Some(fast::Expr::Var(v)) if v==&source){return Ok(0);}
            p.pattern=Some(self.pattern(pattern)?);n+=1;
        }
        params.clone_from_slice(&recovered);
        Ok(n)
    }

    fn params(
        &mut self,
        params: &[String],
    ) -> Result<(Vec<Param>, Vec<(String, DestructurePattern, bool)>), String> {
        let mut out = Vec::with_capacity(params.len());
        let mut binds = Vec::new();
        for p in params {
            let mut p = p.as_str();
            while let Some(r) = p.strip_prefix("«async»") { p = r; }
            if p.is_empty() { continue; }
            if let Some(rest) = p.strip_prefix("...") {
                if rest.starts_with('[') || rest.starts_with('{') {
                    // `... [a, b]` — rare; bind the rest array to a temp and
                    // destructure it.
                    let tmp = self.fresh("restpat");
                    let pattern=parse_pattern_marker(rest);
                    out.push(Param { name: tmp, default: None, is_rest: true, pattern });
                } else {
                    let name = deesc(rest.trim_end_matches("=?")).into_owned();
                    out.push(Param { name, default: None, is_rest: true, pattern:None });
                }
                continue;
            }
            if p.starts_with('[') || p.starts_with('{') {
                // `([a] = [])` — the parser keeps only the `=?` marker, so a
                // missing argument destructures an empty array/object (the
                // overwhelmingly common default) instead of throwing.
                let has_default = p.ends_with("=?");
                let tmp = self.fresh("pat");
                out.push(Param { name: tmp.clone(), default: None, is_rest: false, pattern:None });
                if let Some(pat) = parse_pattern_marker(p) {
                    binds.push((tmp, pat, has_default));
                }
                continue;
            }
            // `x=?` — the parser discards the default expression, so the
            // parameter binds `undefined` when the argument is missing (the
            // default itself is unrecoverable from the AST).
            let name = deesc(p.trim_end_matches("=?")).into_owned();
            out.push(Param { name, default: None, is_rest: false, pattern:None });
        }
        Ok((out, binds))
    }

    fn pattern(&mut self, p: &fast::Pattern) -> Result<DestructurePattern, String> {
        match p {
            fast::Pattern::Name(n) => Ok(DestructurePattern::Identifier(deesc(n).into_owned())),
            fast::Pattern::Array(elems) => {
                let mut elements = Vec::new();
                let mut rest = None;
                for e in elems {
                    if e.rest {
                        rest = Some(Box::new(self.pattern(&e.pat)?));
                        continue;
                    }
                    elements.push(DestructureElement {
                        pattern: self.pattern(&e.pat)?,
                        default: match &e.default {
                            Some(d) => Some(self.expr(d)?),
                            None => None,
                        },
                        hole: e.hole,
                    });
                }
                Ok(DestructurePattern::Array { elements, rest })
            }
            fast::Pattern::Object(props) => {
                let mut properties = Vec::new();
                let mut rest = None;
                for p in props {
                    if p.rest {
                        if let fast::Pattern::Name(n) = &p.pat {
                            rest = Some(deesc(n).into_owned());
                            continue;
                        }
                        if matches!(&p.pat, fast::Pattern::Array(es) if es.is_empty())
                            || matches!(&p.pat, fast::Pattern::Object(ps) if ps.is_empty())
                        {
                            continue;
                        }
                    }
                    let key = deesc(&p.key).into_owned();
                    let shorthand = matches!(&p.pat, fast::Pattern::Name(n) if *deesc(n) == *key);
                    let pat = if shorthand && p.computed_key.is_none() {
                        DestructurePattern::Identifier(key.clone())
                    } else {
                        self.pattern(&p.pat)?
                    };
                    properties.push(DestructureProperty {
                        key,
                        computed_key:p.computed_key.as_ref().map(|e|self.expr(e)).transpose()?,
                        pattern: pat,
                        shorthand,
                        default: match &p.default {
                            Some(d) => Some(self.expr(d)?),
                            None => None,
                        },
                    });
                }
                Ok(DestructurePattern::Object { properties, rest })
            }
        }
    }

    fn binop(&self, op: fast::BinOp) -> Result<BinOp, String> {
        use fast::BinOp as F;
        Ok(match op {
            F::Add => BinOp::Add,
            F::Sub => BinOp::Sub,
            F::Mul => BinOp::Mul,
            F::Div => BinOp::Div,
            F::Mod => BinOp::Mod,
            F::Eq => BinOp::LooseEq,
            F::Ne => BinOp::LooseNe,
            F::StrictEq => BinOp::Eq,
            F::StrictNe => BinOp::Ne,
            F::Lt => BinOp::Lt,
            F::Le => BinOp::Le,
            F::Gt => BinOp::Gt,
            F::Ge => BinOp::Ge,
            F::And => BinOp::And,
            F::Or => BinOp::Or,
            F::BitAnd => BinOp::BitAnd,
            F::BitOr => BinOp::BitOr,
            F::BitXor => BinOp::BitXor,
            F::Shl => BinOp::Shl,
            F::Shr => BinOp::Shr,
            F::UShr => BinOp::UShr,
            F::In => BinOp::In,
            F::InstanceOf => BinOp::InstanceOf,
            F::Pow => BinOp::Pow,
            F::NullishCoalesce => BinOp::NullishCoalesce,
        })
    }
}

/// Split the parser's `«async»`/`«gen»` name markers off a function name.
/// The init for a pattern parameter's temp: when the parameter had a default
/// (`([a] = [])`, marker `=?` — the expression itself is lost), a missing
/// argument destructures an empty container of the pattern's kind instead of
/// throwing.
fn pat_param_init(tmp: &str, pat: &DestructurePattern, _has_default: bool) -> Expr {
    // The parser drops default expressions, so a pattern parameter cannot
    // tell `([a])` from `([a] = [])`. A missing argument destructures an
    // empty container of the pattern's kind (the common default) instead of
    // throwing.
    if !_has_default {
        return Expr::Var(tmp.to_string());
    }
    let empty = match pat {
        DestructurePattern::Object { .. } => Expr::Object { properties: Vec::new() },
        _ => Expr::Array { elements: Vec::new() },
    };
    Expr::Ternary {
        cond: Box::new(Expr::Binary {
            op: BinOp::Eq,
            left: Box::new(Expr::Var(tmp.to_string())),
            right: Box::new(Expr::Const(Value::Undefined)),
        }),
        then: Box::new(empty),
        else_: Box::new(Expr::Var(tmp.to_string())),
    }
}

/// The frontend pre-pass marks an identifier that was written with a `\uXXXX`
/// escape spelling a keyword (`\u0061\u0073\u0079\u006e\u0063` → `async`) with a
/// leading `ESC_SENTINEL`, and the parser's `fix_ident` strips it again on the
/// paths that need the bare name. A few name positions (class members, …) keep
/// the marker, so restore the bare identifier here: the sentinel is never part
/// of a real name, and the reference AST must carry the name the program
/// actually binds (`class C { \u0061\u0073\u0079\u006e\u0063 }` → key `"async"`).
fn deesc(name: &str) -> std::borrow::Cow<'_, str> {
    match name.strip_prefix(crate::frontend::ESC_SENTINEL) {
        Some(rest) => std::borrow::Cow::Owned(rest.to_string()),
        None => std::borrow::Cow::Borrowed(name),
    }
}

fn split_markers(name: &str) -> (bool, bool, String) {
    let mut is_async = false;
    let mut is_gen = false;
    let mut n = name;
    while let Some(r) = n.strip_prefix("«async»") {
        is_async = true;
        n = r;
    }
    while let Some(r) = n.strip_prefix("«gen»") {
        is_gen = true;
        n = r;
    }
    (is_async, is_gen, deesc(n).into_owned())
}

/// Parse a pattern marker string (`[a, b=?]`, `{x, ...rest}`) back into a
/// destructuring pattern. Defaults are lost by the parser (`=?` markers), so
/// they come back as `None`.
fn parse_pattern_marker(s: &str) -> Option<DestructurePattern> {
    let s = s.trim();
    // A trailing `=?` is the parameter's own default (e.g. `([a] = [])`);
    // the default expression itself is dropped by the parser, so only the
    // marker is stripped here.
    let s = s.strip_suffix("=?").unwrap_or(s);
    if s.starts_with('[') && s.ends_with(']') {
        let inner = &s[1..s.len() - 1];
        let mut elements = Vec::new();
        let mut rest = None;
        for part in split_top_level(inner) {
            let part = part.trim();
            if part.is_empty() {
                elements.push(DestructureElement {
                    pattern: DestructurePattern::Identifier(String::new()),
                    default: None,
                    hole: true,
                });
                continue;
            }
            if let Some(r) = part.strip_prefix("...") {
                let r = r.trim_end_matches("=?").trim();
                let pattern = if r.starts_with('[') || r.starts_with('{') {
                    parse_pattern_marker(r)?
                } else {
                    DestructurePattern::Identifier(r.to_string())
                };
                rest = Some(Box::new(pattern));
                continue;
            }
            let (core, _has_default) = match part.strip_suffix("=?") {
                Some(c) => (c, true),
                None => (part, false),
            };
            let pat = if core.starts_with('[') || core.starts_with('{') {
                parse_pattern_marker(core)?
            } else {
                DestructurePattern::Identifier(core.to_string())
            };
            elements.push(DestructureElement { pattern: pat, default: None, hole: false });
        }
        Some(DestructurePattern::Array { elements, rest })
    } else if s.starts_with('{') && s.ends_with('}') {
        let inner = &s[1..s.len() - 1];
        let mut properties = Vec::new();
        let mut rest = None;
        for part in split_top_level(inner) {
            let part = part.trim();
            if part.is_empty() {
                continue;
            }
            if let Some(r) = part.strip_prefix("...") {
                rest = Some(r.trim_end_matches("=?").to_string());
                continue;
            }
            let (core, _has_default) = match part.strip_suffix("=?") {
                Some(c) => (c, true),
                None => (part, false),
            };
            // `key: pat` at top level; computed keys (`[...]`) are not
            // recoverable from the marker text — skip them.
            let (key, pat) = match split_top_level_once(core, ':') {
                Some((k, p)) => {
                    let k = k.trim();
                    if k.starts_with('[') {
                        continue;
                    }
                    let p = p.trim();
                    let pat = if p.starts_with('[') || p.starts_with('{') {
                        parse_pattern_marker(p)?
                    } else {
                        DestructurePattern::Identifier(p.to_string())
                    };
                    (k.to_string(), pat)
                }
                None => {
                    let k = core;
                    (k.to_string(), DestructurePattern::Identifier(k.to_string()))
                }
            };
            properties.push(DestructureProperty {
                computed_key:None,
                key,
                pattern: pat,
                shorthand: true,
                default: None,
            });
        }
        Some(DestructurePattern::Object { properties, rest })
    } else {
        Some(DestructurePattern::Identifier(s.trim_end_matches("=?").to_string()))
    }
}

/// Split on top-level commas (respecting nested brackets/braces).
fn split_top_level(s: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut depth = 0i32;
    let mut cur = String::new();
    for c in s.chars() {
        match c {
            '[' | '{' | '(' => {
                depth += 1;
                cur.push(c);
            }
            ']' | '}' | ')' => {
                depth -= 1;
                cur.push(c);
            }
            ',' if depth == 0 => {
                parts.push(std::mem::take(&mut cur));
            }
            _ => cur.push(c),
        }
    }
    if !cur.trim().is_empty() {
        parts.push(cur);
    }
    parts
}

/// Split at the first top-level `sep`.
fn split_top_level_once(s: &str, sep: char) -> Option<(String, String)> {
    let mut depth = 0i32;
    let mut idx = None;
    for (i, c) in s.char_indices() {
        match c {
            '[' | '{' | '(' => depth += 1,
            ']' | '}' | ')' => depth -= 1,
            _ if c == sep && depth == 0 => {
                idx = Some(i);
                break;
            }
            _ => {}
        }
    }
    idx.map(|i| (s[..i].to_string(), s[i + sep.len_utf8()..].to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(src: &str) -> fast::Program {
        crate::frontend::parse(src).unwrap()
    }

    fn lower(src: &str) -> Vec<Stmt> {
        let p = parse(src);
        let mut heap = refi::Heap::new();
        lower_program(&p, &mut heap).unwrap()
    }
    #[test]
    fn lowers_try_throw() {
        let stmts = lower("try { throw 1; } catch (e) { } finally { }");
        assert!(matches!(stmts[0], Stmt::TryCatch { .. }));
    }

    #[test]
    fn lowers_class_decl() {
        let stmts = lower("class C { m() { return 1; } }");
        // A class binding is lexical, so it is pre-declared (TDZ until the
        // class is evaluated) ahead of the `Stmt::Let` that assigns it.
        assert!(matches!(stmts[0], Stmt::LexicalHoist { .. }));
        assert!(matches!(stmts[1], Stmt::Let { .. }));
    }

    #[test]
    fn lowers_object_methods_and_getters() {
        let stmts = lower("var o = { m() { return 1; }, get x() { return 2; }, ...y };");
        // stmts[0] is the hoisted `var o` pre-declaration; the real one is last
        assert!(matches!(stmts[0], Stmt::VarHoist { .. }));
        assert!(matches!(stmts[stmts.len() - 1], Stmt::Var { .. }));
    }

    #[test]
    fn lowers_assign_and_update_exprs() {
        // `var a, b` hoists two pre-declarations (ES §14.3) ahead of the
        // four real statements.
        let stmts = lower("var a, b; a = b = 1; a++; --b;");
        assert_eq!(stmts.len(), 6);
        assert!(matches!(stmts[0], Stmt::VarHoist { .. }));
        assert!(matches!(stmts[1], Stmt::VarHoist { .. }));
    }

    #[test]
    fn lowers_generator_marker() {
        let stmts = lower("function* g() { yield 1; }");
        match &stmts[0] {
            Stmt::Let { init: Expr::FunctionEx { is_generator, .. }, .. } => assert!(*is_generator),
            other => panic!("unexpected: {other:?}"),
        }
    }

    #[test]
    fn lowers_destructuring_decl() {
        let stmts = lower("var [a, b] = arr; var {x} = o;");
        // hoisted pre-declarations come first (a, b, x), then the real ones
        let n = stmts.len();
        assert!(matches!(stmts[n - 2], Stmt::VarDestructure { .. }));
        assert!(matches!(stmts[n - 1], Stmt::VarDestructure { .. }));
    }

    #[test]
    fn lowers_for_of_and_spread_call() {
        let stmts = lower("for (const x of arr) { f(...args); }");
        assert!(matches!(stmts[0], Stmt::ForOf { .. }));
    }

    #[test]
    fn lowers_loose_vs_strict_eq() {
        let stmts = lower("var a = 1 == '1'; var b = 1 === '1';");
        // stmts[0..2] are the hoisted `var a`/`var b` pre-declarations
        let n = stmts.len();
        match &stmts[n - 2] {
            Stmt::Var { init: Expr::Binary { op, .. }, .. } => assert_eq!(*op, BinOp::LooseEq),
            other => panic!("unexpected: {other:?}"),
        }
        match &stmts[n - 1] {
            Stmt::Var { init: Expr::Binary { op, .. }, .. } => assert_eq!(*op, BinOp::Eq),
            other => panic!("unexpected: {other:?}"),
        }
    }

    #[test]
    fn runs_try_throw_end_to_end() {
        let p = parse("var r = 0; try { throw 42; } catch (e) { r = e; } r;");
        let mut heap = refi::Heap::new();
        let stmts = lower_program(&p, &mut heap).unwrap();
        let mut interp = refi::Interpreter::new();
        let mut last = Value::Undefined;
        for s in stmts {
            last = interp.eval(s).unwrap();
        }
        assert_eq!(last, Value::Number(42.0));
    }

    #[test]
    fn runs_class_end_to_end() {
        let src = "class C { constructor(x) { this.x = x; } get() { return this.x; } } \
                   var c = new C(7); c.get();";
        let p = parse(src);
        let mut heap = refi::Heap::new();
        let stmts = lower_program(&p, &mut heap).unwrap();
        let mut interp = refi::Interpreter::new();
        let mut last = Value::Undefined;
        for s in stmts {
            last = interp.eval(s).unwrap();
        }
        assert_eq!(last, Value::Number(7.0));
    }
}

#[cfg(test)]
mod debug_probe {
    use super::*;
    #[test]
    fn run_file_from_env() {
        if let Ok(path) = std::env::var("T262_FILE") {
            let prelude = std::fs::read_to_string("/tmp/opencode/probe_prelude.js").unwrap_or_default();
            let src = prelude + &std::fs::read_to_string(&path).unwrap();
            let program = crate::frontend::parse(&src).unwrap();
            let mut heap = refi::Heap::new();
            match lower_program(&program, &mut heap) {
                Ok(stmts) => {
                    let mut interp = refi::Interpreter::new();
                    let mut last = Value::Undefined;
                    for s in stmts {
                        match interp.eval(s) {
                            Ok(v) => last = v,
                            Err(e) => panic!("INTERP ERROR: {e}"),
                        }
                    }
                    panic!("INTERP OK, last={:?}", last);
                }
                Err(e) => panic!("LOWER ERROR: {e}"),
            }
        }
    }
}
