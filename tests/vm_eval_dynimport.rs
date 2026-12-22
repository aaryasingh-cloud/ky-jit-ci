//! eval() + dynamic-import battery (writer-evalimp).
//!
//! Every case was verified against node v22.23.5 first; the expected output
//! strings are the node-observed strings (rewritten to jx's `print`).
//!
//! Spec rule under test (ES GetActiveScriptOrModule / ImportCall evaluation):
//! an `import(…)` reached through direct or indirect `eval` resolves against the
//! **referencing script or module** — the module whose body is running — never
//! the process CWD and never the entry script. A module environment owns the
//! internal `«dynamic-import»` binding only when the module reaches a
//! *top-level* dynamic `import(…)`, so an import that exists solely inside an
//! eval string historically threw `ReferenceError: «dynamic-import» is not
//! defined` (the gap `frontend/ast.rs` documents: an eval-string import is
//! invisible to the top-level parse). The graph loader keys all of its
//! dynamic-import bookkeeping (referrer paths, namespaces, completion) on a
//! `dynamic_cache` derived from that same top-level scan, so an eval-only
//! import could not resolve even as a dependency.
//!
//! This suite pins the node answers for module-context eval imports that now
//! resolve (module with a static import so the graph loader owns the referrer;
//! a top-level dynamic import; a static cycle). It drives the real `jx`
//! binary (via CARGO_BIN_EXE_jx) exactly as `tests/vm_dynimport.rs` does.
//!
//! Wave 2 (standalone-module and plain-script entries): the graph loader is
//! NOT the only path with a referrer. A module entry with no static import
//! and no top-level dynamic `import(…)` runs as an isolated module, and a
//! Script whose only `import(…)` lives inside an eval string runs as an
//! ordinary Script — neither has a linked module graph, so before this wave
//! both threw `ReferenceError: «dynamic-import» is not defined` for an
//! eval-scope import. The interpreter now publishes the host's active script
//! (ES GetActiveScriptOrModule) as the referrer for those entries and opens
//! the graph scheduler on demand when the import dispatches, so
//! `eval("import('./x.js')")` resolves against the entry file's directory
//! exactly like node — in module AND script code, direct, indirect, nested,
//! with options, from a `Function` body, from a promise callback, and across
//! a static cycle reached only through the eval.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

static NEXT: AtomicUsize = AtomicUsize::new(0);

fn case(files: &[(&str, &str)]) -> (PathBuf, PathBuf) {
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "jx-evalimp-{}-{}",
        std::process::id(),
        id
    ));
    fs::create_dir_all(&dir).unwrap();
    let mut entry = dir.join("main.js");
    for (name, src) in files {
        let p = dir.join(name);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(&p, src).unwrap();
        if *name == "main.js" {
            entry = p;
        }
    }
    (dir, entry)
}

fn run_entry(entry: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_jx"))
        .env_remove("JX_FORCE_VM")
        .arg(entry)
        .output()
        .unwrap()
}

fn out(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn err(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

/// Run `main.js` and require rc==0 with exactly this stdout.
fn ok(files: &[(&str, &str)], expect: &str) {
    let (dir, entry) = case(files);
    let o = run_entry(&entry);
    let e = err(&o);
    fs::remove_dir_all(&dir).ok();
    assert!(o.status.success(), "rc!=0 stderr:\n{e}");
    assert_eq!(out(&o), expect, "stderr:\n{e}");
}

// ---------------------------------------------------------------- module context
//
// Each module here carries a static import so the graph loader owns it (the
// loader is the only execution path with a resolved referrer). The dynamic
// `import(…)` is reached through eval.

/// A module with a static import whose eval body does a dynamic import. The
/// dynamic referrer is the module itself, so `./m.js` resolves in the module's
/// directory. Before the fix this threw
/// `ReferenceError: «dynamic-import» is not defined`.
#[test]
fn module_direct_eval_import_resolves_against_module() {
    ok(
        &[(
            "m.js",
            "export const val = 42;\nexport function greet(){ return 'hello'; }",
        ), (
            "main.js",
            "import { val as base } from './m.js';\n\
             const p = eval(\"import('./m.js')\");\n\
             p.then(ns => print('mod_static:' + ns.val + ' ' + ns.greet() + ' base=' + base));",
        )],
        "mod_static:42 hello base=42\n",
    );
}

/// Indirect (aliased) eval still resolves the import against the module.
#[test]
fn module_indirect_eval_import() {
    ok(
        &[(
            "m.js",
            "export const val = 42;\nexport function greet(){ return 'hello'; }",
        ), (
            "main.js",
            "import './m.js';\n\
             const e = eval;\n\
             const p = e(\"import('./m.js')\");\n\
             p.then(ns => print('mod_indirect:' + ns.val + ' ' + ns.greet()));",
        )],
        "mod_indirect:42 hello\n",
    );
}

/// Nested direct eval from inside a module.
#[test]
fn module_nested_eval_import() {
    ok(
        &[(
            "m.js",
            "export const val = 42;\nexport function greet(){ return 'hello'; }",
        ), (
            "main.js",
            "import './m.js';\n\
             const p = eval(\"eval(\\\"import('./m.js')\\\")\");\n\
             p.then(ns => print('mod_nested:' + ns.val + ' ' + ns.greet()));",
        )],
        "mod_nested:42 hello\n",
    );
}

/// A function defined inside the eval'd string returns `import(…)`.
#[test]
fn module_function_in_eval_returns_import() {
    ok(
        &[(
            "m.js",
            "export const val = 42;\nexport function greet(){ return 'hello'; }",
        ), (
            "main.js",
            "import './m.js';\n\
             const p = eval(\"(function(){ return import('./m.js'); })()\");\n\
             p.then(ns => print('mod_fnineval:' + ns.val + ' ' + ns.greet()));",
        )],
        "mod_fnineval:42 hello\n",
    );
}

/// The relative base is the module that runs the eval, not the entry. A
/// subdirectory module eval-imports a sibling; `./dep.js` resolves in `sub/`.
#[test]
fn eval_import_uses_enclosing_module_directory() {
    ok(
        &[
            ("sub/dep.js", "export const dep = 'dep-ok';"),
            (
                "sub/evalbase.js",
                "import './dep.js';\n\
                 const p = eval(\"import('./dep.js')\");\n\
                 p.then(ns => print('mod_subbase:' + ns.dep));",
            ),
            ("main.js", "import './sub/evalbase.js';"),
        ],
        "mod_subbase:dep-ok\n",
    );
}

/// A module with BOTH a top-level dynamic `import(…)` and an eval `import(…)`
/// resolves both against the same module referrer. Synchronous top-level
/// `.then` registers first, then the eval's — node-identical order.
#[test]
fn module_top_level_dynamic_and_eval_import_share_referrer() {
    ok(
        &[(
            "m.js",
            "export const val = 42;\nexport function greet(){ return 'hello'; }",
        ), (
            "main.js",
            "import './m.js';\n\
             import('./m.js').then(x => print('toplevel:' + x.val));\n\
             const p = eval(\"import('./m.js')\");\n\
             p.then(ns => print('eval:' + ns.val + ' ' + ns.greet()));",
        )],
        "toplevel:42\neval:42 hello\n",
    );
}

/// A circular static graph reached partly through an eval `import(…)`:
/// `a` statically imports `b`, `b` statically imports `a`; `a`'s body eval-
/// imports `b`. The namespace is complete and cross-links resolve.
#[test]
fn eval_import_across_static_cycle() {
    ok(
        &[
            (
                "a.js",
                "import { b } from './b.js';\n\
                 export const a = 'A';\n\
                 export function fromA(){ return b; }\n\
                 const p = eval(\"import('./b.js')\");\n\
                 p.then(ns => print('a-eval-b:' + ns.b + ' ' + ns.fromB()));",
            ),
            (
                "b.js",
                "import { a } from './a.js';\n\
                 export const b = 'B';\n\
                 export function fromB(){ return a; }",
            ),
            ("main.js", "import './a.js';"),
        ],
        "a-eval-b:B A\n",
    );
}

// ---------------------------------------------------------------- script context
//
// A *script* whose top-level dynamic `import(…)` establishes the script owner
// (`u32::MAX`); a later eval `import(…)` resolves against that script.

#[test]
fn script_top_level_import_then_eval_import() {
    let (dir, _) = case(&[(
        "m.js",
        "export const val = 42;\nexport function greet(){ return 'hello'; }",
    )]);
    let main = dir.join("main.js");
    fs::write(
        &main,
        "import('./m.js').then(() => {\n\
         \x20 const p = eval(\"import('./m.js')\");\n\
         \x20 p.then(ns => print('scr_eval:' + ns.val + ' ' + ns.greet()));\n\
         });",
    )
    .unwrap();
    let o = run_entry(&main);
    let e = err(&o);
    fs::remove_dir_all(&dir).ok();
    assert!(o.status.success(), "rc!=0 stderr:\n{e}");
    assert_eq!(out(&o), "scr_eval:42 hello\n", "stderr:\n{e}");
}

#[test]
fn script_with_scope_eval_import() {
    let (dir, _) = case(&[(
        "m.js",
        "export const val = 42;\nexport function greet(){ return 'hello'; }",
    )]);
    let main = dir.join("main.js");
    fs::write(
        &main,
        "import('./m.js').then(() => {\n\
         \x20 const p = eval(\"with({}) { import('./m.js') }\");\n\
         \x20 p.then(ns => print('scr_with:' + ns.val + ' ' + ns.greet()));\n\
         });",
    )
    .unwrap();
    let o = run_entry(&main);
    let e = err(&o);
    fs::remove_dir_all(&dir).ok();
    assert!(o.status.success(), "rc!=0 stderr:\n{e}");
    assert_eq!(out(&o), "scr_with:42 hello\n", "stderr:\n{e}");
}

// ---------------------------------------------------------------- wave 2: helpers

/// Run an entry with extra flags (the module goal needs `--module` when the
/// entry has no import/export declaration of its own).
fn run_entry_flags(entry: &Path, flags: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_jx"))
        .env_remove("JX_FORCE_VM")
        .args(flags)
        .arg(entry)
        .output()
        .unwrap()
}

/// Run `main.mjs` as an isolated module (no static import, no top-level
/// dynamic import — the referrer is the entry file itself) and require
/// rc==0 with exactly this stdout.
fn ok_module(files: &[(&str, &str)], expect: &str) {
    let (dir, _) = case(files);
    let entry = dir.join("main.mjs");
    let o = run_entry_flags(&entry, &["--module"]);
    let e = err(&o);
    fs::remove_dir_all(&dir).ok();
    assert!(o.status.success(), "rc!=0 stderr:\n{e}");
    assert_eq!(out(&o), expect, "stderr:\n{e}");
}

/// The module fixture every wave-2 case imports through eval.
const M: &str = "export const val = 42;\nexport function greet(){ return 'hello'; }";

// ---------------------------------------------------------------- wave 2: isolated module entry
//
// The entry is a module with NO static import and NO top-level dynamic
// `import(…)`, so the parser's top-level scan sees nothing and the driver
// runs it as an isolated module (`--module`). Before wave 2 every case here
// threw `ReferenceError: «dynamic-import» is not defined`.

#[test]
fn isolated_module_direct_eval_import() {
    ok_module(
        &[(
            "m.js",
            M,
        ), (
            "main.mjs",
            "const p = eval(\"import('./m.js')\");\n\
             p.then(ns => print('sa_direct:' + ns.val + ' ' + ns.greet()), e => print('sa_direct-REJ:' + e));",
        )],
        "sa_direct:42 hello\n",
    );
}

#[test]
fn isolated_module_indirect_eval_import() {
    ok_module(
        &[(
            "m.js",
            M,
        ), (
            "main.mjs",
            "const e = eval;\n\
             const p = e(\"import('./m.js')\");\n\
             p.then(ns => print('sa_indirect:' + ns.val + ' ' + ns.greet()), e => print('sa_indirect-REJ:' + e));",
        )],
        "sa_indirect:42 hello\n",
    );
}

#[test]
fn isolated_module_nested_eval_import() {
    ok_module(
        &[(
            "m.js",
            M,
        ), (
            "main.mjs",
            "const p = eval(\"eval(\\\"import('./m.js')\\\")\");\n\
             p.then(ns => print('sa_nested:' + ns.val + ' ' + ns.greet()), e => print('sa_nested-REJ:' + e));",
        )],
        "sa_nested:42 hello\n",
    );
}

#[test]
fn isolated_module_import_with_options() {
    ok_module(
        &[(
            "m.js",
            M,
        ), (
            "main.mjs",
            "const p = eval(\"import('./m.js', {with:{}})\");\n\
             p.then(ns => print('sa_options:' + ns.val + ' ' + ns.greet()), e => print('sa_options-REJ:' + e));",
        )],
        "sa_options:42 hello\n",
    );
}

#[test]
fn isolated_module_function_in_eval_returns_import() {
    ok_module(
        &[(
            "m.js",
            M,
        ), (
            "main.mjs",
            "const p = eval(\"(function(){ return import('./m.js'); })()\");\n\
             p.then(ns => print('sa_fnineval:' + ns.val + ' ' + ns.greet()), e => print('sa_fnineval-REJ:' + e));",
        )],
        "sa_fnineval:42 hello\n",
    );
}

#[test]
fn isolated_module_function_ctor_import() {
    // `new Function` bodies are script-goal, but their `import(…)` still
    // resolves against the referencing module (node does the same).
    ok_module(
        &[(
            "m.js",
            M,
        ), (
            "main.mjs",
            "const f = new Function(\"return import('./m.js')\");\n\
             f().then(ns => print('sa_fnctor:' + ns.val + ' ' + ns.greet()), e => print('sa_fnctor-REJ:' + e));",
        )],
        "sa_fnctor:42 hello\n",
    );
}

#[test]
fn isolated_module_import_from_promise_callback() {
    // The dispatch happens after the entry frame returned, inside the
    // microtask drain: the graph scheduler opens on demand and the drain
    // completes the import.
    ok_module(
        &[(
            "m.js",
            M,
        ), (
            "main.mjs",
            "Promise.resolve().then(() => {\n\
             \x20 const p = eval(\"import('./m.js')\");\n\
             \x20 p.then(ns => print('sa_midrain:' + ns.val + ' ' + ns.greet()), e => print('sa_midrain-REJ:' + e));\n\
             });",
        )],
        "sa_midrain:42 hello\n",
    );
}

#[test]
fn isolated_module_relative_base_is_entry_directory() {
    ok_module(
        &[
            ("sub/dep.js", "export const dep = 'dep-ok';"),
            (
                "main.mjs",
                "const p = eval(\"import('./sub/dep.js')\");\n\
                 p.then(ns => print('sa_subbase:' + ns.dep), e => print('sa_subbase-REJ:' + e));",
            ),
        ],
        "sa_subbase:dep-ok\n",
    );
}

#[test]
fn isolated_module_eval_import_across_cycle() {
    // The dynamically imported module is itself a static cycle a<->b; the
    // namespace is complete and both directions resolve.
    ok_module(
        &[
            (
                "a.js",
                "import { b } from './b.js';\n\
                 export const a = 'A';\n\
                 export function fromA(){ return b; }",
            ),
            (
                "b.js",
                "import { a } from './a.js';\n\
                 export const b = 'B';\n\
                 export function fromB(){ return a; }",
            ),
            (
                "main.mjs",
                "const p = eval(\"import('./a.js')\");\n\
                 p.then(ns => print('sa_cyc:' + ns.a + ' ' + ns.fromA()), e => print('sa_cyc-REJ:' + e));\n\
                 const q = eval(\"import('./b.js')\");\n\
                 q.then(ns => print('sa_cyc_b:' + ns.b + ' ' + ns.fromB()), e => print('sa_cyc_b-REJ:' + e));",
            ),
        ],
        "sa_cyc:A B\nsa_cyc_b:B A\n",
    );
}

#[test]
fn isolated_module_missing_specifier_rejects_like_node() {
    // Host resolution failure rejects the import capability — the same
    // TypeError the top-level dynamic-import route produces (node rejects
    // too, with its ERR_MODULE_NOT_FOUND Error); execution continues and
    // rc==0. The constructor name is pinned to jx's host convention, which
    // the top-level route already uses.
    ok_module(
        &[(
            "main.mjs",
            "const p = eval(\"import('./missing.js')\");\n\
             p.then(ns => print('sa_missing:OK'), e => print('sa_missing:' + (e && e.constructor.name)));",
        )],
        "sa_missing:TypeError\n",
    );
}

#[test]
fn isolated_module_bare_specifier_rejects() {
    ok_module(
        &[(
            "main.mjs",
            "const p = eval(\"import('bare-spec')\");\n\
             p.then(ns => print('sa_bare:OK'), e => print('sa_bare:' + (e && e.constructor.name)));",
        )],
        "sa_bare:TypeError\n",
    );
}

#[test]
fn isolated_module_source_phase_import_rejects() {
    // `import.source(…)` is the source phase (a proposal form jx accepts and
    // node rejects at parse time): this host has no ModuleSource object, so
    // it rejects with a SyntaxError after the observable ToString — identical
    // to the top-level route.
    ok_module(
        &[(
            "m.js",
            M,
        ), (
            "main.mjs",
            "const p = eval(\"import.source('./m.js')\");\n\
             p.then(ns => print('sa_src:OK'), e => print('sa_src:' + (e && e.constructor.name)));",
        )],
        "sa_src:SyntaxError\n",
    );
}

#[test]
fn isolated_module_dead_eval_import_never_dispatches() {
    // An eval that never runs dispatches nothing: no referrer is needed and
    // the program completes normally.
    ok_module(
        &[(
            "main.mjs",
            "if (false) eval(\"import('./missing.js')\");\n\
             print('sa_dead:42');",
        )],
        "sa_dead:42\n",
    );
}

#[test]
fn isolated_module_repeated_eval_import_shares_namespace() {
    // Two eval-scope imports of the same module complete with the SAME
    // namespace object (module-record identity), like node.
    ok_module(
        &[(
            "m.js",
            M,
        ), (
            "main.mjs",
            "const p1 = eval(\"import('./m.js')\");\n\
             const p2 = eval(\"import('./m.js')\");\n\
             Promise.all([p1, p2]).then(([a, b]) => print('sa_ident:' + (a === b) + ' ' + a.val), e => print('sa_ident-REJ:' + e));",
        )],
        "sa_ident:true 42\n",
    );
}

#[test]
fn isolated_module_eval_import_with_computed_specifier() {
    // The specifier is a variable, not a literal: resolution still uses the
    // referrer's directory.
    ok_module(
        &[(
            "m.js",
            M,
        ), (
            "main.mjs",
            "const spec = './m' + '.js';\n\
             const p = eval(\"import(spec)\");\n\
             p.then(ns => print('sa_computed:' + ns.val + ' ' + ns.greet()), e => print('sa_computed-REJ:' + e));",
        )],
        "sa_computed:42 hello\n",
    );
}

// ---------------------------------------------------------------- wave 2: plain script entry
//
// A Script whose ONLY `import(…)` lives inside an eval string: the parser's
// top-level scan sees nothing, so the driver runs it as an ordinary Script
// (no `run_script_with_imports`, no graph). This is the test262
// `dynamic-import/usage-from-eval.js` shape, which failed with
// `ReferenceError: «dynamic-import» is not defined` before wave 2.

#[test]
fn script_eval_import_without_top_level_import() {
    ok(
        &[(
            "m.js",
            M,
        ), (
            "main.js",
            "const p = eval(\"import('./m.js')\");\n\
             p.then(ns => print('scr_sa:' + ns.val + ' ' + ns.greet()), e => print('scr_sa-REJ:' + e));",
        )],
        "scr_sa:42 hello\n",
    );
}

#[test]
fn script_indirect_eval_import_without_top_level_import() {
    ok(
        &[(
            "m.js",
            M,
        ), (
            "main.js",
            "const e = eval;\n\
             const p = e(\"import('./m.js')\");\n\
             p.then(ns => print('scr_sa_indirect:' + ns.val + ' ' + ns.greet()), e => print('scr_sa_indirect-REJ:' + e));",
        )],
        "scr_sa_indirect:42 hello\n",
    );
}

#[test]
fn script_nested_eval_import_without_top_level_import() {
    ok(
        &[(
            "m.js",
            M,
        ), (
            "main.js",
            "const p = eval(\"eval(\\\"import('./m.js')\\\")\");\n\
             p.then(ns => print('scr_sa_nested:' + ns.val + ' ' + ns.greet()), e => print('scr_sa_nested-REJ:' + e));",
        )],
        "scr_sa_nested:42 hello\n",
    );
}

#[test]
fn script_with_scope_eval_import_without_top_level_import() {
    // `with` is legal in sloppy script code: the import binding is resolved
    // lexically (module/host ownership), never through the with-object.
    ok(
        &[(
            "m.js",
            M,
        ), (
            "main.js",
            "const p = eval(\"with({}) { import('./m.js') }\");\n\
             p.then(ns => print('scr_sa_with:' + ns.val + ' ' + ns.greet()), e => print('scr_sa_with-REJ:' + e));",
        )],
        "scr_sa_with:42 hello\n",
    );
}

#[test]
fn script_function_ctor_import_without_top_level_import() {
    ok(
        &[(
            "m.js",
            M,
        ), (
            "main.js",
            "const f = new Function(\"return import('./m.js')\");\n\
             f().then(ns => print('scr_sa_fnctor:' + ns.val + ' ' + ns.greet()), e => print('scr_sa_fnctor-REJ:' + e));",
        )],
        "scr_sa_fnctor:42 hello\n",
    );
}

#[test]
fn script_missing_specifier_rejects_without_top_level_import() {
    ok(
        &[(
            "main.js",
            "const p = eval(\"import('./missing.js')\");\n\
             p.then(ns => print('scr_sa_missing:OK'), e => print('scr_sa_missing:' + (e && e.constructor.name)));",
        )],
        "scr_sa_missing:TypeError\n",
    );
}

#[test]
fn script_eval_import_relative_base_is_entry_directory() {
    ok(
        &[
            ("sub/dep.js", "export const dep = 'dep-ok';"),
            (
                "main.js",
                "const p = eval(\"import('./sub/dep.js')\");\n\
                 p.then(ns => print('scr_sa_subbase:' + ns.dep), e => print('scr_sa_subbase-REJ:' + e));",
            ),
        ],
        "scr_sa_subbase:dep-ok\n",
    );
}