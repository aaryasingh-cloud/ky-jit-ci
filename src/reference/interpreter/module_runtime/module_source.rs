//! Module-specific source helpers for the file-backed module loader.
//!
//! The frontend parser validates import-attribute clauses (`with { … }`) and
//! module declarations but keeps only the semantic import/export table in the
//! AST; the raw clause text is not carried into `ModuleInfo`. The module loader
//! is the host side of module resolution, and the host resolve/load hooks
//! receive the *attributes* of each module request (ES2025 sec-host-load-
//! imported-module / import attributes). This helper reconstructs, from the
//! module's own source text, the ordered list of module requests with their
//! attribute clauses, so the loader can (a) evaluate dependencies in source
//! order (the spec's ModuleRequests list is source-ordered) and (b) dispatch
//! on the `type` attribute (json/text/bytes modules).
//!
//! The scanner only runs on source the parser already accepted, so it can be
//! lenient: it mirrors the declaration grammar the parser enforces.
use crate::frontend::lexer::{tokenize, Tok, Token};
use std::path::{Component, Path, PathBuf};

/// One top-level module request (`import … from "s" with {…}` /
/// `export … from "s" with {…}` / `import "s" with {…}`) in source order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ModuleRequest {
    pub specifier: String,
    pub attrs: Vec<(String, String)>,
}

/// Lexically normalize `p`: make it absolute (against the process cwd when
/// relative) and resolve `.`/`..` components *without* touching the
/// filesystem. Module identity in ES is by resolved URL string, and URL
/// resolution never resolves symlinks — using `canonicalize()` here would
/// give a symlinked fixture and the real entry file two different module
/// records when a fixture re-imports the entry by name.
pub(super) fn normalize_path(p: &Path) -> PathBuf {
    let abs = if p.is_absolute() {
        p.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("/"))
            .join(p)
    };
    let mut out = PathBuf::new();
    for c in abs.components() {
        match c {
            Component::RootDir => out.push("/"),
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            Component::Normal(s) => out.push(s),
            Component::Prefix(_) => {}
        }
    }
    if out.as_os_str().is_empty() {
        out.push("/");
    }
    out
}

fn tok_at(toks: &[Token], i: usize) -> Option<&Tok> {
    toks.get(i).map(|t| &t.tok)
}

/// Scan forward from `start` (just after `import`) for the module specifier
/// string at bracket depth 0, stopping at the declaration's `;`. Returns the
/// specifier and the index just past it.
fn scan_specifier(toks: &[Token], start: usize) -> Option<(String, usize)> {
    let mut depth = 0i32;
    let mut i = start;
    while i < toks.len() {
        match tok_at(toks, i) {
            Some(Tok::LParen) | Some(Tok::LBrace) | Some(Tok::LBracket) => depth += 1,
            Some(Tok::RParen) | Some(Tok::RBrace) | Some(Tok::RBracket) => depth -= 1,
            Some(Tok::Semi) if depth <= 0 => return None,
            Some(Tok::Eof) => return None,
            Some(Tok::Str(s)) if depth == 0 => return Some((s.clone(), i + 1)),
            _ => {}
        }
        i += 1;
    }
    None
}

/// If an import-attribute clause (`with { … }` / `assert { … }`) starts at
/// `i`, parse it and return (attributes, index just past the closing `}`).
fn scan_attrs(toks: &[Token], i: usize) -> (Vec<(String, String)>, usize) {
    // `with` lexes as a keyword token, the legacy `assert` as an identifier.
    let kw = match tok_at(toks, i) {
        Some(Tok::Kw(crate::frontend::lexer::Kw::With)) => true,
        Some(Tok::Ident(n)) if n == "assert" => true,
        _ => false,
    };
    if !kw || !matches!(tok_at(toks, i + 1), Some(Tok::LBrace)) {
        return (Vec::new(), i);
    }
    let mut attrs = Vec::new();
    let mut j = i + 2;
    loop {
        let key = match tok_at(toks, j) {
            Some(Tok::Ident(n)) => Some(n.clone()),
            Some(Tok::Kw(k)) => Some(k.as_str().to_string()),
            Some(Tok::Str(s)) => Some(s.clone()),
            _ => None,
        };
        let Some(key) = key else { return (attrs, j) };
        if !matches!(tok_at(toks, j + 1), Some(Tok::Colon)) {
            return (attrs, j);
        }
        let Some(Tok::Str(v)) = tok_at(toks, j + 2) else {
            return (attrs, j);
        };
        attrs.push((key, v.clone()));
        j += 3;
        match tok_at(toks, j) {
            Some(Tok::Comma) => j += 1,
            Some(Tok::RBrace) => return (attrs, j + 1),
            _ => return (attrs, j),
        }
    }
}

/// Scan a module's source for its top-level module requests, in source order,
/// each with its import-attribute clause. `import(` / `import.meta` are not
/// declarations; `export` without `from` has no request.
pub(super) fn scan_module_requests(source: &str) -> Result<Vec<ModuleRequest>, String> {
    let toks = tokenize(source)?;
    let mut out = Vec::new();
    let mut i = 0;
    while i < toks.len() {
        let is_import_decl = matches!(tok_at(&toks, i), Some(Tok::Ident(n)) if n == "import")
            && !matches!(
                tok_at(&toks, i + 1),
                Some(Tok::LParen) | Some(Tok::Dot)
            );
        let is_export = matches!(tok_at(&toks, i), Some(Tok::Ident(n)) if n == "export");
        if is_import_decl {
            if let Some((spec, next)) = scan_specifier(&toks, i + 1) {
                let (attrs, end) = scan_attrs(&toks, next);
                out.push(ModuleRequest { specifier: spec, attrs });
                i = end.max(i + 1);
                continue;
            }
            i += 1;
        } else if is_export {
            // Find `from "spec"` within this declaration (depth 0, before `;`).
            let mut depth = 0i32;
            let mut j = i + 1;
            let mut found: Option<(String, usize)> = None;
            while j < toks.len() {
                match tok_at(&toks, j) {
                    Some(Tok::LParen) | Some(Tok::LBrace) | Some(Tok::LBracket) => depth += 1,
                    Some(Tok::RParen) | Some(Tok::RBrace) | Some(Tok::RBracket) => depth -= 1,
                    Some(Tok::Semi) if depth <= 0 => break,
                    Some(Tok::Eof) => break,
                    Some(Tok::Ident(n)) if n == "from" && depth == 0 => {
                        if let Some(Tok::Str(s)) = tok_at(&toks, j + 1) {
                            found = Some((s.clone(), j + 2));
                        }
                        break;
                    }
                    _ => {}
                }
                j += 1;
            }
            if let Some((spec, next)) = found {
                let (attrs, end) = scan_attrs(&toks, next);
                out.push(ModuleRequest { specifier: spec, attrs });
                i = end.max(i + 1);
                continue;
            }
            i += 1;
        } else {
            i += 1;
        }
    }
    Ok(out)
}

/// The `type` attribute value, if present.
pub(super) fn attr_type(attrs: &[(String, String)]) -> Option<&str> {
    attrs
        .iter()
        .find(|(k, _)| k == "type")
        .map(|(_, v)| v.as_str())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn specs(src: &str) -> Vec<(String, Vec<(String, String)>)> {
        scan_module_requests(src)
            .unwrap()
            .into_iter()
            .map(|r| (r.specifier, r.attrs))
            .collect()
    }

    #[test]
    fn scans_imports_and_exports_in_order() {
        let s = r#"
            import a from './a.js';
            export { x } from './b.js' with { type: 'json' };
            import './c.js' with { type: "text" };
            export * as ns from './d.js';
            import defer * as dn from './e.js' with { type: 'bytes', other: 'v' };
            const s = "import fake from 'no.js'";
            import('./dyn.js');
            export default 1;
        "#;
        let v = specs(s);
        assert_eq!(v.len(), 5);
        assert_eq!(v[0].0, "./a.js");
        assert_eq!(v[1].0, "./b.js");
        assert_eq!(v[1].1, vec![("type".to_string(), "json".to_string())]);
        assert_eq!(v[2].0, "./c.js");
        assert_eq!(v[2].1, vec![("type".to_string(), "text".to_string())]);
        assert_eq!(v[3].0, "./d.js");
        assert_eq!(v[4].0, "./e.js");
        assert_eq!(v[4].1.len(), 2);
    }

    #[test]
    fn normalizes_lexically_without_fs() {
        let p = normalize_path(Path::new("/a/b/../c/./d.js"));
        assert_eq!(p, PathBuf::from("/a/c/d.js"));
        let p = normalize_path(Path::new("x/../y.js"));
        assert!(p.is_absolute());
        assert!(p.ends_with("y.js"));
    }
}
