// JX-IR — JX-owned semantic model (Phase 1.1; AGENTS.md §1.1 / §9 Agent 2).
//
// This module is the permanent, JX-owned representation that the Oxc adapter
// (`oxc_adapter.rs`) translates into. Per the migration matrix (AGENTS.md §2)
// the custom AST `ast.rs` *evolves into* this model — so no Oxc type may
// appear in this module's public API: everything here is plain owned Rust
// data plus `JxSpan`, and the bytecode lowerer (`src/lower/`) will consume
// `SemanticProgram`, never an Oxc AST.
//
// Scope is an arena (`Vec<Scope>`, index 0 = program scope) so closures can
// point at their defining scope by index. Everything is built in source
// order — no hashing, no unordered iteration — so `summary()` is a pure
// function of the source text (determinism rule, AGENTS.md §4.3).

/// Byte span plus 1-based line/column. JX-owned replacement for `oxc_span::Span`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JxSpan {
    pub start: u32,
    pub end: u32,
    pub line: u32,
    pub column: u32,
}

impl JxSpan {
    pub fn new(start: u32, end: u32, line: u32, column: u32) -> Self {
        Self { start, end, line, column }
    }
}

/// Script vs module, mirroring the source type the adapter parsed with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceKind {
    Script,
    Module,
}

/// How a name was bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BindingKind {
    Var,
    Let,
    Const,
    Function,
    Class,
    Param,
    Import,
    CatchParam,
}

/// One binding in a scope.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Binding {
    pub name: String,
    pub kind: BindingKind,
    pub span: JxSpan,
}

/// What a scope corresponds to in the source.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScopeKind {
    Program,
    Function,
    Block,
    For,
    Catch,
    With,
}

/// A lexical scope. `parent`/`children` are indices into `SemanticProgram::scopes`.
#[derive(Debug, Clone)]
pub struct Scope {
    pub kind: ScopeKind,
    pub parent: Option<usize>,
    pub bindings: Vec<Binding>,
    pub children: Vec<usize>,
}

/// A function/arrow/method seen during translation. `scope` is the index of
/// the function's own scope in `SemanticProgram::scopes`.
#[derive(Debug, Clone)]
pub struct Closure {
    pub name: Option<String>,
    pub params: Vec<String>,
    pub scope: usize,
    pub span: JxSpan,
    pub is_arrow: bool,
    pub is_async: bool,
    pub is_generator: bool,
}

/// One `import ... from "source"` declaration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportDecl {
    pub source: String,
    pub specifiers: Vec<String>,
    pub span: JxSpan,
}

/// One export. `name` is the exported name (`"default"` for default exports),
/// `local` the local binding when it is a named re-export.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportDecl {
    pub name: Option<String>,
    pub local: Option<String>,
    pub span: JxSpan,
}

/// Module record (FINAL.md §4.5): imports/exports only — linking and
/// evaluation order land in Phase 2 `vm/modules.rs`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModuleRecord {
    pub imports: Vec<ImportDecl>,
    pub exports: Vec<ExportDecl>,
}

/// One-line structural tag for a top-level statement, used by differential
/// tests to compare structure without coupling to the old AST types.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StmtSummary {
    pub kind: &'static str,
    pub span: JxSpan,
}

/// The JX semantic model of one parsed program. This — not an Oxc AST — is
/// what `src/lower/semantic_to_bytecode.rs` will consume in Phase 1.2.
#[derive(Debug, Clone)]
pub struct SemanticProgram {
    pub source_kind: SourceKind,
    /// Scope arena; index 0 is always the program scope.
    pub scopes: Vec<Scope>,
    pub closures: Vec<Closure>,
    pub module: Option<ModuleRecord>,
    pub top_level: Vec<StmtSummary>,
}

impl SemanticProgram {
    pub fn new(source_kind: SourceKind) -> Self {
        Self {
            source_kind,
            scopes: vec![Scope {
                kind: ScopeKind::Program,
                parent: None,
                bindings: Vec::new(),
                children: Vec::new(),
            }],
            closures: Vec::new(),
            module: None,
            top_level: Vec::new(),
        }
    }

    /// Deterministic structural summary (source order, no hashing) used by
    /// the differential tests in `tests/oxc_adapter.rs`.
    pub fn summary(&self) -> Vec<String> {
        let mut out = Vec::new();
        for s in &self.top_level {
            out.push(format!("stmt:{}", s.kind));
        }
        for b in &self.scopes[0].bindings {
            out.push(format!("bind:{:?}:{}", b.kind, b.name));
        }
        for c in &self.closures {
            out.push(format!(
                "closure:{}:{}({})",
                c.name.as_deref().unwrap_or("<anon>"),
                if c.is_arrow { "arrow" } else { "fn" },
                c.params.join(",")
            ));
        }
        if let Some(m) = &self.module {
            for i in &m.imports {
                out.push(format!("import:{}:[{}]", i.source, i.specifiers.join(",")));
            }
            for e in &m.exports {
                out.push(format!(
                    "export:{}:{}",
                    e.name.as_deref().unwrap_or("*"),
                    e.local.as_deref().unwrap_or("")
                ));
            }
        }
        out
    }
}
