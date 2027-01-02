// JX-IR — Oxc parser adapter (Phase 1.1; AGENTS.md §1.1 / §9 Agent 2).
//
// Oxc (snapshot 0.156.0) supplies syntax parsing and AST allocation only.
// This module translates the Oxc AST into the JX-owned semantic model
// (`semantic.rs`) — it never lowers to bytecode and never leaks Oxc types
// past this module's public API. The existing `parser.rs`/`ast.rs` stay fully
// functional alongside (migration matrix: deletion only after the Phase 1
// parity gate).
//
// Entry points:
//   parse(source)            — unambiguous mode: module syntax makes it a
//                              module, otherwise script (so both `with` and
//                              import/export parse-accept, per the declared
//                              subset JX-ES-2025.1).
//   parse_module/parse_script — explicit module / script modes.
//
// Errors are `Err("line:col: message")`, matching the existing frontend's
// error shape. Constructs outside the declared subset (dynamic `import()`,
// `import.meta`, JSX, `using` declarations, decorators) produce a clean
// `Err` — never a panic, never a silent approximation (invariant 14).
// `Proxy`/`Reflect` are ordinary calls/new-expressions here: parse-accept,
// lowering decides later (feature matrix §2).
//
// Exceptions (round 13): `ast.rs` now has dedicated `Stmt::Try`/`Stmt::Throw`
// nodes, but this adapter's public output type is `SemanticProgram`
// (`semantic.rs`), which has no statement AST at all — it records top-level
// statement *tags* plus a scope/binding tree. REPORTED MISMATCH: the adapter
// cannot carry `ast::Stmt::Try` without changing its public output type, so it
// maps try/throw as closely as the semantic model allows: a `"try"`/`"throw"`
// `StmtSummary` tag in `top_level`, and for the catch clause a
// `ScopeKind::Catch` scope with the parameter bound as
// `BindingKind::CatchParam` (see `stmt_rest`, `Statement::TryStatement` /
// `Statement::ThrowStatement` below). The bytecode lowerer consumes
// `ast::Program` (custom parser), not `SemanticProgram`, so no lowering path
// is affected; the Phase 1 parity gate compares the tags, which is what the
// test at the bottom of this file pins.

use oxc_allocator::Allocator;
use oxc_ast::ast::{
    ArrowFunctionBody, BindingPattern, ChainElement, Declaration, Expression, ForStatementInit,
    ForStatementLeft, ImportDeclarationSpecifier, ModuleExportName, ObjectPropertyKind,
    SimpleAssignmentTarget, Statement, VariableDeclarationKind,
};
use oxc_parser::Parser;
use oxc_span::{SourceType, Span};

use super::semantic::{
    Binding, BindingKind, Closure, ExportDecl, ImportDecl, JxSpan, ModuleRecord, Scope,
    ScopeKind, SemanticProgram, SourceKind, StmtSummary,
};

/// Parse with unambiguous module detection (declared subset default).
pub fn parse(source: &str) -> Result<SemanticProgram, String> {
    parse_with_source_type(source, SourceType::unambiguous())
}

/// Parse as an ES module (strict mode, top-level await allowed).
pub fn parse_module(source: &str) -> Result<SemanticProgram, String> {
    parse_with_source_type(source, SourceType::mjs())
}

/// Parse as a classic script (sloppy mode, `with` allowed).
pub fn parse_script(source: &str) -> Result<SemanticProgram, String> {
    parse_with_source_type(source, SourceType::script())
}

/// Parse with an explicit source type and translate to the JX semantic model.
pub fn parse_with_source_type(source: &str, source_type: SourceType) -> Result<SemanticProgram, String> {
    let allocator = Allocator::default();
    let ret = Parser::new(&allocator, source, source_type).parse();
    if !ret.diagnostics.is_empty() {
        let d = &ret.diagnostics[0];
        let offset = d.labels.first().map(|l| l.offset()).unwrap_or(0);
        let (line, column) = line_col(source, offset);
        return Err(format!("{}:{}: {}", line, column, d.message));
    }
    let program = &ret.program;
    let source_kind = if program.source_type.is_module() {
        SourceKind::Module
    } else {
        SourceKind::Script
    };
    let mut b = Builder {
        source,
        line_starts: build_line_starts(source),
        ascii: source.is_ascii(),
        prog: SemanticProgram::new(source_kind),
        scope: 0,
    };
    for stmt in &program.body {
        b.stmt(stmt)?;
    }
    Ok(b.prog)
}

/// 1-based (line, column) of a byte offset. Pure function of `source`.
fn line_col(source: &str, offset: u32) -> (u32, u32) {
    let mut line = 1u32;
    let mut col = 1u32;
    for (i, ch) in source.char_indices() {
        if i as u32 >= offset {
            break;
        }
        if ch == '\n' {
            line += 1;
            col = 1;
        } else {
            col += 1;
        }
    }
    (line, col)
}

/// Byte offset of the start of every line in `source` (line 1 at 0). One pass,
/// so per-node span construction is a binary search instead of an O(offset)
/// rescan of the whole prefix.
fn build_line_starts(source: &str) -> Vec<u32> {
    let mut starts = Vec::with_capacity(1 + source.len() / 32);
    starts.push(0u32);
    for (i, b) in source.bytes().enumerate() {
        if b == b'\n' {
            starts.push((i + 1) as u32);
        }
    }
    starts
}

/// Stateful translator: walks the Oxc AST in source order, building the
/// JX semantic model. `scope` is the current scope-arena index.
struct Builder<'a> {
    source: &'a str,
    prog: SemanticProgram,
    scope: usize,
    /// Byte offset at which each line starts (line 1 starts at 0). Built once
    /// so `span` is a binary search, not an O(offset) rescan of the source per
    /// AST node (which made compile O(functions^2)).
    line_starts: Vec<u32>,
    /// `source.is_ascii()` — when true the column is `offset - line_start`
    /// (bytes == chars), otherwise it falls back to a char count to stay exact.
    ascii: bool,
}

impl<'a> Builder<'a> {
    fn span(&self, s: Span) -> JxSpan {
        let ls = &self.line_starts;
        let idx = ls.partition_point(|&st| st <= s.start).saturating_sub(1);
        let line = idx as u32 + 1;
        let column = if self.ascii {
            s.start - ls[idx] + 1
        } else {
            self.source[ls[idx] as usize..s.start as usize].chars().count() as u32 + 1
        };
        JxSpan::new(s.start, s.end, line, column)
    }

    fn push_scope(&mut self, kind: ScopeKind) -> usize {
        let parent = self.scope;
        let idx = self.prog.scopes.len();
        self.prog.scopes.push(Scope {
            kind,
            parent: Some(parent),
            bindings: Vec::new(),
            children: Vec::new(),
        });
        self.prog.scopes[parent].children.push(idx);
        self.scope = idx;
        idx
    }

    fn pop_scope(&mut self) {
        self.scope = self.prog.scopes[self.scope].parent.unwrap_or(0);
    }

    fn bind(&mut self, name: &str, kind: BindingKind, span: Span) {
        let span = self.span(span);
        self.prog.scopes[self.scope].bindings.push(Binding {
            name: name.to_string(),
            kind,
            span,
        });
    }

    /// Record a top-level statement tag (only when at program scope).
    fn top(&mut self, kind: &'static str, span: Span) {
        if self.scope == 0 {
            let span = self.span(span);
            self.prog.top_level.push(StmtSummary { kind, span });
        }
    }

    fn module(&mut self) -> &mut ModuleRecord {
        self.prog.module.get_or_insert_with(ModuleRecord::default)
    }

    fn stmt(&mut self, s: &Statement) -> Result<(), String> {
        match s {
            Statement::BlockStatement(b) => {
                self.top("block", b.span);
                self.push_scope(ScopeKind::Block);
                for st in &b.body {
                    self.stmt(st)?;
                }
                self.pop_scope();
            }
            Statement::VariableDeclaration(_)
            | Statement::FunctionDeclaration(_)
            | Statement::ClassDeclaration(_) => {
                if let Some(d) = s.as_declaration() {
                    self.decl(d)?;
                }
            }
            Statement::ExpressionStatement(e) => {
                self.top("expr", e.span);
                self.expr(&e.expression)?;
            }
            Statement::IfStatement(s) => {
                self.top("if", s.span);
                self.expr(&s.test)?;
                self.stmt(&s.consequent)?;
                if let Some(alt) = &s.alternate {
                    self.stmt(alt)?;
                }
            }
            Statement::WhileStatement(s) => {
                self.top("while", s.span);
                self.expr(&s.test)?;
                self.stmt(&s.body)?;
            }
            Statement::DoWhileStatement(s) => {
                self.top("do-while", s.span);
                self.stmt(&s.body)?;
                self.expr(&s.test)?;
            }
            Statement::ForStatement(s) => {
                self.top("for", s.span);
                self.push_scope(ScopeKind::For);
                if let Some(init) = &s.init {
                    match init {
                        ForStatementInit::VariableDeclaration(d) => self.decl_var(d)?,
                        other => {
                            if let Some(e) = other.as_expression() {
                                self.expr(e)?;
                            }
                        }
                    }
                }
                if let Some(t) = &s.test {
                    self.expr(t)?;
                }
                if let Some(u) = &s.update {
                    self.expr(u)?;
                }
                self.stmt(&s.body)?;
                self.pop_scope();
            }
            _ => self.stmt_rest(s)?,
        }
        Ok(())
    }

    fn stmt_rest(&mut self, s: &Statement) -> Result<(), String> {
        match s {
            Statement::ForInStatement(s) => {
                self.top("for-in", s.span);
                self.push_scope(ScopeKind::For);
                self.for_left(&s.left)?;
                self.expr(&s.right)?;
                self.stmt(&s.body)?;
                self.pop_scope();
            }
            Statement::ForOfStatement(s) => {
                self.top("for-of", s.span);
                self.push_scope(ScopeKind::For);
                self.for_left(&s.left)?;
                self.expr(&s.right)?;
                self.stmt(&s.body)?;
                self.pop_scope();
            }
            Statement::SwitchStatement(s) => {
                self.top("switch", s.span);
                self.expr(&s.discriminant)?;
                for case in &s.cases {
                    if let Some(t) = &case.test {
                        self.expr(t)?;
                    }
                    for st in &case.consequent {
                        self.stmt(st)?;
                    }
                }
            }
            Statement::TryStatement(s) => {
                self.top("try", s.span);
                for st in &s.block.body {
                    self.stmt(st)?;
                }
                if let Some(h) = &s.handler {
                    self.push_scope(ScopeKind::Catch);
                    if let Some(p) = &h.param {
                        self.bind_pattern(&p.pattern, BindingKind::CatchParam)?;
                    }
                    for st in &h.body.body {
                        self.stmt(st)?;
                    }
                    self.pop_scope();
                }
                if let Some(f) = &s.finalizer {
                    for st in &f.body {
                        self.stmt(st)?;
                    }
                }
            }
            Statement::ReturnStatement(s) => {
                self.top("return", s.span);
                if let Some(a) = &s.argument {
                    self.expr(a)?;
                }
            }
            Statement::ThrowStatement(s) => {
                self.top("throw", s.span);
                self.expr(&s.argument)?;
            }
            Statement::LabeledStatement(s) => {
                self.stmt(&s.body)?;
            }
            Statement::WithStatement(s) => {
                self.top("with", s.span);
                self.expr(&s.object)?;
                self.push_scope(ScopeKind::With);
                self.stmt(&s.body)?;
                self.pop_scope();
            }
            Statement::BreakStatement(b) => self.top("break", b.span),
            Statement::ContinueStatement(c) => self.top("continue", c.span),
            Statement::EmptyStatement(_) | Statement::DebuggerStatement(_) => {}
            Statement::ImportDeclaration(d) => {
                self.top("import", d.span);
                let mut specs = Vec::new();
                if let Some(list) = &d.specifiers {
                    for sp in list {
                        let local = match sp {
                            ImportDeclarationSpecifier::ImportSpecifier(s) => &s.local,
                            ImportDeclarationSpecifier::ImportDefaultSpecifier(s) => &s.local,
                            ImportDeclarationSpecifier::ImportNamespaceSpecifier(s) => &s.local,
                        };
                        let name = local.name.as_str();
                        self.bind(name, BindingKind::Import, local.span);
                        specs.push(name.to_string());
                    }
                }
                let span = self.span(d.span);
                let source = d.source.value.as_str().map(str::to_string).unwrap_or_default();
                self.module().imports.push(ImportDecl { source, specifiers: specs, span });
            }
            _ => self.stmt_module(s)?,
        }
        Ok(())
    }

    /// Export declarations (module declarations other than `import`).
    fn stmt_module(&mut self, s: &Statement) -> Result<(), String> {
        match s {
            Statement::ExportNamedDeclaration(e) => {
                self.top("export", e.span);
                for sp in &e.specifiers {
                    let span = self.span(sp.span);
                    self.module().exports.push(ExportDecl {
                        name: Some(export_name(&sp.exported)),
                        local: Some(export_name(&sp.local)),
                        span,
                    });
                }
            }
            Statement::ExportAllDeclaration(e) => {
                self.top("export-all", e.span);
                let span = self.span(e.span);
                self.module().exports.push(ExportDecl {
                    name: e.exported.as_ref().map(export_name),
                    local: None,
                    span,
                });
            }
            Statement::ExportDefaultDeclaration(e) => {
                self.top("export-default", e.span);
                let span = self.span(e.span);
                self.module().exports.push(ExportDecl {
                    name: Some("default".to_string()),
                    local: None,
                    span,
                });
                match &e.declaration {
                    oxc_ast::ast::ExportDefaultDeclarationKind::FunctionDeclaration(f) => {
                        self.function_parts(f.id.as_ref(), &f.params, f.body.as_deref(), f.span, false, f.r#async, f.generator)?;
                    }
                    oxc_ast::ast::ExportDefaultDeclarationKind::ClassDeclaration(c) => {
                        self.class(c)?;
                    }
                    other => {
                        if let Some(ex) = other.as_expression() {
                            self.expr(ex)?;
                        }
                    }
                }
            }
            Statement::ExportDeclaration(e) => {
                self.top("export", e.span);
                for name in decl_names(&e.declaration) {
                    let span = self.span(e.span);
                    self.module().exports.push(ExportDecl {
                        name: Some(name.clone()),
                        local: Some(name),
                        span,
                    });
                }
                self.decl(&e.declaration)?;
            }
            _ => {}
        }
        Ok(())
    }

    fn decl(&mut self, d: &Declaration) -> Result<(), String> {
        match d {
            Declaration::VariableDeclaration(v) => self.decl_var(v),
            Declaration::FunctionDeclaration(f) => {
                let span = f.span;
                if let Some(id) = &f.id {
                    self.bind(id.name.as_str(), BindingKind::Function, id.span);
                }
                self.top("function", span);
                self.function_parts(f.id.as_ref(), &f.params, f.body.as_deref(), span, false, f.r#async, f.generator)
            }
            Declaration::ClassDeclaration(c) => {
                if let Some(id) = &c.id {
                    self.bind(id.name.as_str(), BindingKind::Class, id.span);
                }
                self.top("class", c.span);
                self.class(c)
            }
            _ => Err("TypeScript declaration is outside JX-ES-2025.1".to_string()),
        }
    }

    fn decl_var(&mut self, v: &oxc_ast::ast::VariableDeclaration) -> Result<(), String> {
        let kind = match v.kind {
            VariableDeclarationKind::Var => BindingKind::Var,
            VariableDeclarationKind::Let => BindingKind::Let,
            VariableDeclarationKind::Const => BindingKind::Const,
            _ => return Err("`using` declaration is outside JX-ES-2025.1".to_string()),
        };
        self.top("var", v.span);
        for d in &v.declarations {
            self.bind_pattern(&d.id, kind)?;
            if let Some(init) = &d.init {
                self.expr(init)?;
            }
        }
        Ok(())
    }

    fn for_left(&mut self, left: &ForStatementLeft) -> Result<(), String> {
        match left {
            ForStatementLeft::VariableDeclaration(v) => self.decl_var(v),
            _ => Ok(()), // assignment-target left sides bind nothing
        }
    }

    /// Bind every name introduced by a (possibly destructuring) pattern.
    fn bind_pattern(&mut self, p: &BindingPattern, kind: BindingKind) -> Result<(), String> {
        match p {
            BindingPattern::BindingIdentifier(id) => {
                self.bind(id.name.as_str(), kind, id.span);
            }
            BindingPattern::ArrayPattern(a) => {
                for el in &a.elements {
                    if let Some(el) = el {
                        self.bind_pattern(el, kind)?;
                    }
                }
                if let Some(rest) = &a.rest {
                    self.bind_pattern(&rest.argument, kind)?;
                }
            }
            BindingPattern::ObjectPattern(o) => {
                for prop in &o.properties {
                    self.bind_pattern(&prop.value, kind)?;
                }
                if let Some(rest) = &o.rest {
                    self.bind_pattern(&rest.argument, kind)?;
                }
            }
            BindingPattern::AssignmentPattern(a) => {
                self.bind_pattern(&a.left, kind)?;
                self.expr(&a.right)?;
            }
        }
        Ok(())
    }

    /// Translate a function (declaration, expression, method, default
    /// export). Creates the function scope, binds params, records a Closure.
    fn function_parts(
        &mut self,
        id: Option<&oxc_ast::ast::BindingIdentifier>,
        params: &oxc_ast::ast::FormalParameters,
        body: Option<&oxc_ast::ast::FunctionBody>,
        span: Span,
        is_arrow: bool,
        is_async: bool,
        is_generator: bool,
    ) -> Result<(), String> {
        let name = id.map(|i| i.name.as_str().to_string());
        self.push_scope(ScopeKind::Function);
        let mut names = Vec::new();
        for p in &params.items {
            collect_pattern_names(&p.pattern, &mut names);
            self.bind_pattern(&p.pattern, BindingKind::Param)?;
        }
        if let Some(rest) = &params.rest {
            collect_pattern_names(&rest.rest.argument, &mut names);
            self.bind_pattern(&rest.rest.argument, BindingKind::Param)?;
        }
        let scope = self.scope;
        let span = self.span(span);
        self.prog.closures.push(Closure {
            name,
            params: names,
            scope,
            span,
            is_arrow,
            is_async,
            is_generator,
        });
        if let Some(body) = body {
            for st in &body.statements {
                self.stmt(st)?;
            }
        }
        self.pop_scope();
        Ok(())
    }

    /// Translate a class: bind its name, walk superclass and members.
    fn class(&mut self, c: &oxc_ast::ast::Class) -> Result<(), String> {
        if !c.decorators.is_empty() {
            return Err("decorators are outside JX-ES-2025.1".to_string());
        }
        if let Some(h) = &c.heritage {
            self.expr(&h.expression)?;
        }
        for el in &c.body.body {
            use oxc_ast::ast::ClassElement;
            match el {
                ClassElement::MethodDefinition(m) => {
                    self.function_parts(
                        None,
                        &m.value.params,
                        m.value.body.as_deref(),
                        m.span,
                        false,
                        m.value.r#async,
                        m.value.generator,
                    )?;
                }
                ClassElement::PropertyDefinition(p) => {
                    if let Some(v) = &p.value {
                        self.expr(v)?;
                    }
                }
                ClassElement::StaticBlock(b) => {
                    for st in &b.body {
                        self.stmt(st)?;
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }
}

/// Names introduced by a pattern, in source order (for Closure::params).
fn collect_pattern_names(p: &BindingPattern, out: &mut Vec<String>) {
    match p {
        BindingPattern::BindingIdentifier(id) => out.push(id.name.as_str().to_string()),
        BindingPattern::ArrayPattern(a) => {
            for el in &a.elements {
                if let Some(el) = el {
                    collect_pattern_names(el, out);
                }
            }
            if let Some(rest) = &a.rest {
                collect_pattern_names(&rest.argument, out);
            }
        }
        BindingPattern::ObjectPattern(o) => {
            for prop in &o.properties {
                collect_pattern_names(&prop.value, out);
            }
            if let Some(rest) = &o.rest {
                collect_pattern_names(&rest.argument, out);
            }
        }
        BindingPattern::AssignmentPattern(a) => collect_pattern_names(&a.left, out),
    }
}

fn export_name(n: &ModuleExportName) -> String {
    match n {
        ModuleExportName::IdentifierName(i) => i.name.as_str().to_string(),
        ModuleExportName::IdentifierReference(r) => r.name.as_str().to_string(),
        ModuleExportName::StringLiteral(s) => {
            s.value.as_str().map(str::to_string).unwrap_or_default()
        }
    }
}

/// Local names declared by `export <declaration>` (for the module record).
fn decl_names(d: &Declaration) -> Vec<String> {
    match d {
        Declaration::VariableDeclaration(v) => {
            let mut out = Vec::new();
            for dec in &v.declarations {
                collect_pattern_names(&dec.id, &mut out);
            }
            out
        }
        Declaration::FunctionDeclaration(f) => f
            .id
            .as_ref()
            .map(|i| vec![i.name.as_str().to_string()])
            .unwrap_or_default(),
        Declaration::ClassDeclaration(c) => c
            .id
            .as_ref()
            .map(|i| vec![i.name.as_str().to_string()])
            .unwrap_or_default(),
        _ => Vec::new(),
    }
}

impl<'a> Builder<'a> {
    /// Walk an expression: find nested closures/classes, reject constructs
    /// outside the declared subset. Structural detail beyond that lands in
    /// the Phase 1.2 bytecode lowerer, not here.
    fn expr(&mut self, e: &Expression) -> Result<(), String> {
        match e {
            Expression::FunctionExpression(f) => self.function_parts(
                f.id.as_ref(),
                &f.params,
                f.body.as_deref(),
                f.span,
                false,
                f.r#async,
                f.generator,
            ),
            Expression::ArrowFunctionExpression(a) => {
                self.function_parts(None, &a.params, None, a.span, true, a.r#async, false)?;
                match &a.body {
                    ArrowFunctionBody::FunctionBody(b) => {
                        for st in &b.statements {
                            self.stmt(st)?;
                        }
                    }
                    other => {
                        if let Some(ex) = other.as_expression() {
                            self.expr(ex)?;
                        }
                    }
                }
                Ok(())
            }
            Expression::ClassExpression(c) => self.class(c),
            Expression::CallExpression(c) => {
                self.expr(&c.callee)?;
                for a in &c.arguments {
                    self.expr_arg(a)?;
                }
                Ok(())
            }
            Expression::NewExpression(n) => {
                self.expr(&n.callee)?;
                for a in &n.arguments {
                    self.expr_arg(a)?;
                }
                Ok(())
            }
            Expression::BinaryExpression(b) => {
                self.expr(&b.left)?;
                self.expr(&b.right)
            }
            Expression::LogicalExpression(l) => {
                self.expr(&l.left)?;
                self.expr(&l.right)
            }
            Expression::UnaryExpression(u) => self.expr(&u.argument),
            Expression::UpdateExpression(u) => self.assign_target(&u.argument),
            Expression::AssignmentExpression(a) => self.expr(&a.right),
            Expression::ConditionalExpression(c) => {
                self.expr(&c.test)?;
                self.expr(&c.consequent)?;
                self.expr(&c.alternate)
            }
            Expression::SequenceExpression(s) => {
                for e in &s.expressions {
                    self.expr(e)?;
                }
                Ok(())
            }
            Expression::TemplateLiteral(t) => {
                for e in &t.expressions {
                    self.expr(e)?;
                }
                Ok(())
            }
            _ => self.expr_rest(e),
        }
    }

    fn expr_arg(&mut self, a: &oxc_ast::ast::Argument) -> Result<(), String> {
        use oxc_ast::ast::Argument;
        match a {
            Argument::SpreadElement(s) => self.expr(&s.argument),
            other => other
                .as_expression()
                .map(|e| self.expr(e))
                .unwrap_or(Ok(())),
        }
    }

    /// Walk an assignment target (member expressions may contain calls).
    fn assign_target(&mut self, t: &SimpleAssignmentTarget) -> Result<(), String> {
        match t {
            SimpleAssignmentTarget::StaticMemberExpression(m) => self.expr(&m.object),
            SimpleAssignmentTarget::ComputedMemberExpression(m) => {
                self.expr(&m.object)?;
                self.expr(&m.expression)
            }
            SimpleAssignmentTarget::PrivateFieldExpression(m) => self.expr(&m.object),
            _ => Ok(()),
        }
    }

    fn expr_rest(&mut self, e: &Expression) -> Result<(), String> {
        use oxc_ast::ast::ArrayExpressionElement;
        match e {
            Expression::StaticMemberExpression(m) => self.expr(&m.object),
            Expression::ComputedMemberExpression(m) => {
                self.expr(&m.object)?;
                self.expr(&m.expression)
            }
            Expression::PrivateFieldExpression(m) => self.expr(&m.object),
            Expression::ArrayExpression(a) => {
                for el in &a.elements {
                    match el {
                        ArrayExpressionElement::SpreadElement(s) => self.expr(&s.argument)?,
                        other => {
                            if let Some(ex) = other.as_expression() {
                                self.expr(ex)?;
                            }
                        }
                    }
                }
                Ok(())
            }
            Expression::ObjectExpression(o) => {
                for p in &o.properties {
                    match p {
                        ObjectPropertyKind::ObjectProperty(op) => self.expr(&op.value)?,
                        ObjectPropertyKind::SpreadProperty(sp) => self.expr(&sp.argument)?,
                    }
                }
                Ok(())
            }
            Expression::ParenthesizedExpression(p) => self.expr(&p.expression),
            Expression::ChainExpression(c) => match &c.expression {
                ChainElement::CallExpression(call) => {
                    self.expr(&call.callee)?;
                    for a in &call.arguments {
                        self.expr_arg(a)?;
                    }
                    Ok(())
                }
                ChainElement::StaticMemberExpression(m) => self.expr(&m.object),
                ChainElement::ComputedMemberExpression(m) => {
                    self.expr(&m.object)?;
                    self.expr(&m.expression)
                }
                ChainElement::PrivateFieldExpression(m) => self.expr(&m.object),
                _ => Ok(()),
            },
            Expression::AwaitExpression(a) => self.expr(&a.argument),
            Expression::YieldExpression(y) => {
                if let Some(a) = &y.argument {
                    self.expr(a)?;
                }
                Ok(())
            }
            Expression::TaggedTemplateExpression(t) => {
                self.expr(&t.tag)?;
                for e in &t.quasi.expressions {
                    self.expr(e)?;
                }
                Ok(())
            }
            // Clean rejections: outside the declared subset JX-ES-2025.1.
            Expression::ImportExpression(_) => {
                Err("dynamic import() is outside JX-ES-2025.1".to_string())
            }
            Expression::ImportMeta(_) => Err("import.meta is outside JX-ES-2025.1".to_string()),
            Expression::NewTarget(_) => Err("new.target is outside JX-ES-2025.1".to_string()),
            Expression::JSXElement(_) | Expression::JSXFragment(_) => {
                Err("JSX is outside JX-ES-2025.1".to_string())
            }
            _ => Ok(()), // literals, identifiers, this, super, meta props: no walk needed
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend::semantic::{BindingKind, ScopeKind};

    /// Round 13: try/throw map onto the semantic model as `"try"`/`"throw"`
    /// top-level tags plus a `ScopeKind::Catch` scope binding the catch
    /// parameter as `BindingKind::CatchParam` — the closest representation
    /// `SemanticProgram` can carry without a public API change (the bytecode
    /// lowerer consumes `ast::Program`, not `SemanticProgram`).
    #[test]
    fn try_throw_map_to_semantic_tags_and_catch_scope() {
        let p = parse("try { f(); } catch (e) { g(e); } finally { h(); } throw 1;")
            .expect("declared-subset try/throw must parse");
        // Inner statements also record tags at program scope; the exception
        // statements are the "try"/"throw" ones, in source order.
        let tags: Vec<&str> = p
            .top_level
            .iter()
            .map(|t| t.kind)
            .filter(|k| *k == "try" || *k == "throw")
            .collect();
        assert_eq!(tags, vec!["try", "throw"], "exception tags, got {tags:?}");
        // The catch clause pushed a Catch scope binding `e` as CatchParam.
        let catch_scopes: Vec<&Scope> = p
            .scopes
            .iter()
            .filter(|s| s.kind == ScopeKind::Catch)
            .collect();
        assert_eq!(catch_scopes.len(), 1, "exactly one Catch scope, got {}", catch_scopes.len());
        let names: Vec<(&str, BindingKind)> = catch_scopes[0]
            .bindings
            .iter()
            .map(|b| (b.name.as_str(), b.kind))
            .collect();
        assert_eq!(names, vec![("e", BindingKind::CatchParam)]);
    }

    #[test]
    fn catch_without_param_pushes_empty_catch_scope() {
        let p = parse("try { f(); } catch { g(); }").expect("optional catch binding must parse");
        let catch_scopes: Vec<&Scope> = p
            .scopes
            .iter()
            .filter(|s| s.kind == ScopeKind::Catch)
            .collect();
        assert_eq!(catch_scopes.len(), 1);
        assert!(catch_scopes[0].bindings.is_empty());
    }
}
