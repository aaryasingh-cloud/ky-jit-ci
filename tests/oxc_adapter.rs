//! Differential tests: Oxc adapter (`frontend::oxc_adapter`) vs the existing
//! frontend parser (`frontend::parse`) on the declared subset JX-ES-2025.1
//! (spec/feature-matrix.md). Phase 1 parity gate, AGENTS.md §1.1 / §9 Agent 2.
//!
//! Two snippet groups:
//! - PARITY: accepted by BOTH parsers (the existing parser's current syntax
//!   coverage). Asserts accept/reject agreement plus semantic-model sanity.
//! - DECLARED_ONLY: in the declared subset but beyond the existing parser's
//!   syntax today (modules, try/catch/finally, async/await, generators,
//!   throw). The adapter MUST parse-accept these; the old parser may reject.
//! - REJECTED: malformed source; both must reject, adapter error is
//!   "line:col: message".
//! - OUT_OF_SUBSET: adapter must produce a clean Err (never a panic).

use jx_ir::frontend::{self, oxc_adapter, BindingKind, SourceKind};

/// Accepted by both the existing parser and the Oxc adapter.
const PARITY: &[&str] = &[
    "let x = 2 + 3 * 4; x;",
    "var a = 1; let b = 2; const c = 3; a + b + c;",
    "function fact(n) { if (n <= 1) { return 1; } return n * fact(n - 1); } fact(5);",
    "let add = function(a, b) { return a + b; }; add(20, 22);",
    "let double = (x) => x * 2; double(21);",
    "let g = 1; function f() { let g = 2; return g; } f() + g;",
    "for (let [k, v] of pairs) { print(k); }",
    "class Point { constructor(x, y) { this.x = x; this.y = y; } dist() { return this.x; } }",
    "let p = new Point(1, 2); p.dist();",
    "let t = `hello`; t;",
    "let s = 0; for (let i = 0; i < 5; i = i + 1) { s = s + i; } s;",
    "for (const k of obj) { print(k); }",
    "for (let k in o) { print(k); }",
    "let r = 0; while (r < 3) { r = r + 1; } r;",
    "if (x) { y(); } else { z(); }",
    "switch (x) { case 1: f(); break; default: g(); }",
    "do { x = x - 1; } while (x > 0);",
    "with (o) { x = 1; }",
    "eval(\"1\");",
    "let p = new Proxy(t, h);",
    "Reflect.get({a: 1}, \"a\");",
    "let o = {x: 1, y: [2, 3]}; o.x + o.y[1];",
    "let arr = [10, 20, 30]; arr[0] + arr[2];",
];

/// Declared subset the adapter must parse-accept (old parser may reject).
const DECLARED_ONLY: &[&str] = &[
    "import def, { a as b, c } from './m.js';",
    "import * as ns from './n.js'; ns.x;",
    "export const e = 1;",
    "export { b as d };",
    "export default function () { return 1; }",
    "export default class {}",
    "export * from './all.js';",
    "try { f(); } catch (e) { g(e); } finally { h(); }",
    "try { f(); } catch { g(); }",
    "throw new Error('x');",
    "async function af() { await p; }",
    "let af = async (x) => await x;",
    "function* gen() { yield 1; yield 2; }",
    "let t = `a${b}c${d}e`;",
    "label: for (;;) { break label; }",
    "let {a, b: c, ...rest} = o; let [x, , y] = arr; a + c + x + y;",
    "let [x, y] = arr; x + y;",
];

/// Malformed source: both parsers must reject.
const REJECTED: &[&str] = &[
    "let x = ;",
    "function f( {",
    "let 1x = 2;",
    "class {",
    "if (x { }",
    "let x = \"abc",
];

/// Outside the declared subset: adapter must return a clean Err.
const OUT_OF_SUBSET: &[&str] = &[
    "import('x');",
    "import.meta;",
    "let x = <div/>;",
    "using res = getRes();",
    "@dec class C {}",
];

#[test]
fn parity_accept_both_parsers() {
    for src in PARITY {
        assert!(frontend::parse(src).is_ok(), "existing parser rejected {:?}", src);
        let p = oxc_adapter::parse(src)
            .unwrap_or_else(|e| panic!("oxc adapter rejected {:?}: {}", src, e));
        assert!(!p.top_level.is_empty(), "no top-level summary for {:?}", src);
    }
}

#[test]
fn declared_subset_parse_accept() {
    for src in DECLARED_ONLY {
        let p = oxc_adapter::parse(src)
            .unwrap_or_else(|e| panic!("adapter rejected declared-subset {:?}: {}", src, e));
        assert!(!p.top_level.is_empty(), "no top-level summary for {:?}", src);
    }
}

#[test]
fn rejected_by_both_with_line_col_error() {
    for src in REJECTED {
        assert!(frontend::parse(src).is_err(), "existing parser accepted {:?}", src);
        let e = oxc_adapter::parse(src).unwrap_err();
        let mut parts = e.splitn(3, ':');
        let line = parts.next().unwrap_or("");
        let col = parts.next().unwrap_or("");
        assert!(
            line.chars().all(|c| c.is_ascii_digit()) && !line.is_empty(),
            "error for {:?} lacks line number: {:?}",
            src,
            e
        );
        assert!(
            col.chars().all(|c| c.is_ascii_digit()) && !col.is_empty(),
            "error for {:?} lacks column: {:?}",
            src,
            e
        );
        assert!(parts.next().map(|m| !m.trim().is_empty()).unwrap_or(false));
    }
}

#[test]
fn out_of_subset_clean_err_no_panic() {
    for src in OUT_OF_SUBSET {
        match oxc_adapter::parse(src) {
            Err(e) => assert!(!e.is_empty(), "empty error for {:?}", src),
            Ok(_) => panic!("adapter accepted out-of-subset {:?}", src),
        }
    }
}

#[test]
fn determinism_same_source_same_model() {
    for src in PARITY.iter().chain(DECLARED_ONLY.iter()) {
        let a = oxc_adapter::parse(src).unwrap();
        let b = oxc_adapter::parse(src).unwrap();
        assert_eq!(a.summary(), b.summary(), "non-deterministic summary for {:?}", src);
        assert_eq!(format!("{:?}", a), format!("{:?}", b));
    }
}

#[test]
fn bindings_and_kinds_at_program_scope() {
    let p = oxc_adapter::parse(
        "var z; let x = 1; const y = 2; function f(a, b) { let c = a + b; return c; }",
    )
    .unwrap();
    let names: Vec<(&str, BindingKind)> = p.scopes[0]
        .bindings
        .iter()
        .map(|b| (b.name.as_str(), b.kind))
        .collect();
    assert_eq!(
        names,
        vec![
            ("z", BindingKind::Var),
            ("x", BindingKind::Let),
            ("y", BindingKind::Const),
            ("f", BindingKind::Function),
        ]
    );
    assert_eq!(p.closures.len(), 1);
    assert_eq!(p.closures[0].name.as_deref(), Some("f"));
    assert_eq!(p.closures[0].params, vec!["a".to_string(), "b".to_string()]);
    // The function body scope holds `c` and is a child of the program scope.
    let fscope = p.closures[0].scope;
    assert_eq!(p.scopes[fscope].kind, jx_ir::frontend::ScopeKind::Function);
    assert_eq!(p.scopes[fscope].parent, Some(0));
    assert!(p.scopes[0].children.contains(&fscope));
    assert!(p
        .scopes[fscope]
        .bindings
        .iter()
        .any(|b| b.name == "c" && b.kind == BindingKind::Let));
}

#[test]
fn closures_arrows_and_named_exprs() {
    let p = oxc_adapter::parse("let g = (x) => x * 2; let h = function named(n) { return n; };")
        .unwrap();
    assert_eq!(p.closures.len(), 2);
    assert!(p.closures[0].is_arrow);
    assert_eq!(p.closures[0].params, vec!["x".to_string()]);
    assert!(!p.closures[1].is_arrow);
    assert_eq!(p.closures[1].name.as_deref(), Some("named"));
}

#[test]
fn destructuring_binds_all_names() {
    let p = oxc_adapter::parse("let {a, b: c, ...rest} = o; let [x, , y] = arr;").unwrap();
    let names: Vec<&str> = p.scopes[0].bindings.iter().map(|b| b.name.as_str()).collect();
    assert_eq!(names, vec!["a", "c", "rest", "x", "y"]);
    assert!(p.scopes[0].bindings.iter().all(|b| b.kind == BindingKind::Let));
}

#[test]
fn module_record_imports_exports() {
    let src = "import def, { a as b, c } from './m.js';\n\
               import * as ns from './n.js';\n\
               export const e = 1;\n\
               export { b as d };\n\
               export default function () { return 1; }";
    let p = oxc_adapter::parse(src).unwrap();
    assert_eq!(p.source_kind, SourceKind::Module);
    let m = p.module.as_ref().expect("module record");
    assert_eq!(m.imports.len(), 2);
    assert_eq!(m.imports[0].source, "./m.js");
    assert_eq!(m.imports[0].specifiers, vec!["def", "b", "c"]);
    assert_eq!(m.imports[1].specifiers, vec!["ns"]);
    let exports: Vec<&str> = m.exports.iter().map(|e| e.name.as_deref().unwrap()).collect();
    assert!(exports.contains(&"e"));
    assert!(exports.contains(&"d"));
    assert!(exports.contains(&"default"));
    // Imports bind names in the program scope.
    let names: Vec<&str> = p.scopes[0].bindings.iter().map(|b| b.name.as_str()).collect();
    for n in ["def", "b", "c", "ns", "e"] {
        assert!(names.contains(&n), "missing import/export binding {}", n);
    }
}

#[test]
fn try_catch_creates_catch_scope() {
    let p = oxc_adapter::parse("try { f(); } catch (e) { g(e); } finally { h(); }").unwrap();
    let catch = p
        .scopes
        .iter()
        .find(|s| s.kind == jx_ir::frontend::ScopeKind::Catch)
        .expect("catch scope");
    assert_eq!(catch.bindings.len(), 1);
    assert_eq!(catch.bindings[0].name, "e");
    assert_eq!(catch.bindings[0].kind, BindingKind::CatchParam);
}

#[test]
fn for_of_creates_for_scope_with_binding() {
    let p = oxc_adapter::parse("for (const k of obj) { let v = k; }").unwrap();
    let fs = p
        .scopes
        .iter()
        .find(|s| s.kind == jx_ir::frontend::ScopeKind::For)
        .expect("for scope");
    assert_eq!(fs.bindings[0].name, "k");
    assert_eq!(fs.bindings[0].kind, BindingKind::Const);
}

#[test]
fn proxy_reflect_parse_accept_as_ordinary_calls() {
    let p = oxc_adapter::parse("let p = new Proxy(t, h); Reflect.get(o, 'k');").unwrap();
    let kinds: Vec<&str> = p.top_level.iter().map(|s| s.kind).collect();
    assert_eq!(kinds, vec!["var", "expr"]);
    assert!(p.closures.is_empty());
}

#[test]
fn async_and_generator_flags() {
    let p = oxc_adapter::parse("async function af() { await p; } function* gen() { yield 1; }")
        .unwrap();
    assert_eq!(p.closures.len(), 2);
    assert!(p.closures[0].is_async && !p.closures[0].is_generator);
    assert!(p.closures[1].is_generator && !p.closures[1].is_async);
}

#[test]
fn class_binds_name_and_methods_become_closures() {
    let p = oxc_adapter::parse("class C extends B { m(x) { return x; } }").unwrap();
    assert!(p
        .scopes[0]
        .bindings
        .iter()
        .any(|b| b.name == "C" && b.kind == BindingKind::Class));
    assert_eq!(p.closures.len(), 1);
    assert_eq!(p.closures[0].params, vec!["x".to_string()]);
}

#[test]
fn error_reports_line_and_column() {
    let e = oxc_adapter::parse("let a = 1;\n\n  b = ;").unwrap_err();
    assert!(e.starts_with("3:"), "expected line 3, got {:?}", e);
}
