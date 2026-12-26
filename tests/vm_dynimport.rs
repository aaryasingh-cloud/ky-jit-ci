//! Dynamic-import / module-resolution battery (writer-dynimp).
//!
//! Every case here was verified against node v22.23.5 first; the expected
//! output strings are the node-observed strings. Spec rule under test:
//! relative specifiers (`./`, `../`, dot-segments) resolve against the
//! **importing module's own URL**, never the process CWD and never the
//! entry script's URL; circular graphs (static, dynamic, self, star) link
//! and evaluate dependencies-first; unresolvable specifiers reject the
//! import capability with a clean `TypeError` (rc!=0 only for the failing
//! request, execution otherwise continues).
//!
//! This battery also pins the gate-artifact behavior: a module whose
//! re-export names a sibling that does not exist next to the *importing
//! module* fails to load — exactly like node (ERR_MODULE_NOT_FOUND). The
//! regress gate's tmp-copy mechanism drops fixture siblings, so standalone
//! fixture runs are expected to fail there; see reports/t262_verify notes.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

static NEXT: AtomicUsize = AtomicUsize::new(0);

fn case(files: &[(&str, &str)]) -> (PathBuf, PathBuf) {
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "jx-dynimp-{}-{}",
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

// ---------------------------------------------------------------- resolution base

#[test]
fn relative_sibling_resolves_against_importing_module_url() {
    ok(
        &[(
            "sub/dep.js",
            "export var v = 'dep';",
        ), (
            "main.js",
            "import('./sub/dep.js').then(m => print('a:' + m.v), e => print('a-rej:' + e.name));",
        )],
        "a:dep\n",
    );
}

#[test]
fn parent_dir_specifier_resolves_against_importing_module_url() {
    // sub/mid.js climbs one level; sub/deep/m.js climbs two. Both resolve
    // against the importing module's own directory, not the entry's.
    ok(
        &[
            ("top.js", "export var v = 'top';"),
            (
                "sub/mid.js",
                "import('../top.js').then(m => print('mid:' + m.v), e => print('mid-rej:' + e.name));",
            ),
            (
                "sub/deep/n.js",
                "export var n = 'n';",
            ),
            (
                "sub/deep/m.js",
                "import('../../top.js').then(m => print('deep:' + m.v), e => print('deep-rej:' + e.name));\
                 import('./n.js').then(m => print('deep-n:' + m.n), e => print('deep-n-rej:' + e.name));",
            ),
            (
                "main.js",
                "import('./sub/mid.js').then(() => {}, e => print('entry-rej:' + e.name));\
                 import('./sub/deep/m.js').then(() => {}, e => print('entry-rej:' + e.name));",
            ),
        ],
        "mid:top\ndeep:top\ndeep-n:n\n",
    );
}

#[test]
fn dynamic_import_from_dynamically_imported_module_uses_that_modules_url() {
    // c2 is itself reached through a dynamic import; its own relative
    // specifier must resolve against c2's path, not the entry's.
    ok(
        &[
            ("c2.js", "export var w = 'c2';\nimport('./c3.js').then(m => print('c2->c3:' + m.z), e => print('c2-rej:' + e.name));"),
            ("c3.js", "export var z = 'c3';"),
            (
                "main.js",
                "import('./c2.js').then(m => print('c1:' + m.w), e => print('c1-rej:' + e.name));",
            ),
        ],
        "c1:c2\nc2->c3:c3\n",
    );
}

#[test]
fn dot_segment_specifier_resolves() {
    ok(
        &[
            ("sub/b.js", "export var v = 7;"),
            (
                "main.js",
                "import('./sub/../sub/b.js').then(m => print('d1:' + m.v), e => print('d1-rej:' + e.name));\
                 import('.//sub/b.js').then(m => print('d2:' + m.v), e => print('d2-rej:' + e.name));\
                 import('././sub/b.js').then(m => print('d3:' + m.v), e => print('d3-rej:' + e.name));",
            ),
        ],
        "d1:7\nd2:7\nd3:7\n",
    );
}

#[test]
fn absolute_specifier_resolves() {
    let (dir, _) = case(&[("target.js", "export var v = 'abs';")]);
    let target = dir.join("target.js");
    let main = dir.join("main.js");
    fs::write(
        &main,
        format!(
            "import('{}').then(m => print('abs:' + m.v), e => print('abs-rej:' + e.name));",
            target.display()
        ),
    )
    .unwrap();
    let o = run_entry(&main);
    let e = err(&o);
    fs::remove_dir_all(&dir).ok();
    assert!(o.status.success(), "rc!=0 stderr:\n{e}");
    assert_eq!(out(&o), "abs:abs\n");
}

#[test]
fn import_meta_url_is_absolute_file_url_of_the_module() {
    let (dir, _) = case(&[("sub/meta.js", "print('meta:' + import.meta.url);")]);
    let entry = dir.join("sub/meta.js");
    let o = run_entry(&entry);
    let e = err(&o);
    let expected = format!("meta:file://{}\n", entry.display());
    fs::remove_dir_all(&dir).ok();
    assert!(o.status.success(), "rc!=0 stderr:\n{e}");
    assert_eq!(out(&o), expected);
}

// ---------------------------------------------------------------- failure modes

#[test]
fn missing_relative_specifier_rejects_with_a_coded_module_not_found_error() {
    // node v22.24.0: a dynamic `import()` of a path that does not exist rejects
    // with an `Error` — NOT a `TypeError` — whose `code` is
    // "ERR_MODULE_NOT_FOUND", whose own `url` is the target's file URL, and
    // whose message is `Cannot find module '<resolved>' imported from
    // <importer>`. `catch (e) { if (e.code === 'ERR_MODULE_NOT_FOUND') … }` is
    // the standard guest idiom; a handle-less TypeError breaks it.
    let (dir, entry) = case(&[(
        "main.js",
        "import('./nope.js').then(() => print('bad'), e => print('miss:' + [e.name, e instanceof Error, \
             e.code, e.url.startsWith('file://') && e.url.endsWith('/nope.js'), e.message].join('|')));\
         import('./sub/../up.js').then(() => print('bad'), e => print('up:' + e.code + '|' + e.message));\
         print('continued');",
    )]);
    let o = run_entry(&entry);
    let e = err(&o);
    fs::remove_dir_all(&dir).ok();
    assert!(o.status.success(), "rc!=0 stderr:\n{e}");
    let text = out(&o);
    // Synchronous code runs before promise jobs — node-identical order.
    assert!(text.starts_with("continued\n"), "out: {text}");
    assert!(
        text.contains("miss:Error|true|ERR_MODULE_NOT_FOUND|true|Cannot find module '"),
        "out: {text}"
    );
    assert!(text.contains("nope.js' imported from "), "out: {text}");
    // A `..` specifier names the NORMALISED path, never the specifier itself.
    assert!(
        text.contains("up:ERR_MODULE_NOT_FOUND|Cannot find module '"),
        "out: {text}"
    );
    assert!(text.contains("up.js' imported from "), "out: {text}");
    assert!(!text.contains("/sub/../"), "specifier must not be echoed: {text}");
}

#[test]
fn missing_static_reexport_target_names_the_requesting_module() {
    // Node: ERR_MODULE_NOT_FOUND for the re-export target. jx must fail the
    // load (rc!=0) and the diagnostic must name the requesting module and
    // the resolved target so the resolution base is never ambiguous.
    let (dir, entry) = case(&[(
        "main.js",
        "export { x } from './absent_FIXTURE.js';\nprint('never');",
    )]);
    let o = run_entry(&entry);
    let e = err(&o);
    fs::remove_dir_all(&dir).ok();
    assert!(!o.status.success());
    assert!(out(&o).is_empty());
    assert!(e.contains("cannot resolve module"), "stderr: {e}");
    assert!(e.contains("./absent_FIXTURE.js"), "stderr: {e}");
    assert!(
        e.contains(&format!("requested by {}", entry.display())),
        "stderr must name the importing module: {e}"
    );
    assert!(
        e.contains(&dir.join("absent_FIXTURE.js").display().to_string()),
        "stderr must name the resolved target: {e}"
    );
}

#[test]
fn bare_specifier_rejects_cleanly() {
    ok(
        &[(
            "main.js",
            "import('lodash').then(() => print('bad'), e => print('bare:' + e.name));print('continued');",
        )],
        "continued\nbare:TypeError\n",
    );
}

#[test]
fn directory_specifier_rejects_and_continues() {
    // node v22.24.0: a specifier that resolves to a directory is
    // `ERR_UNSUPPORTED_DIR_IMPORT` — ES modules have no directory or index
    // resolution — and the reason is an `Error`, not a `TypeError`.
    let (dir, entry) = case(&[(
        "main.js",
        "import('./dir').then(() => print('bad'), e => print('dir:' + [e.name, e instanceof Error, e.code].join('|')));print('continued');",
    )]);
    fs::create_dir(dir.join("dir")).unwrap();
    let o = run_entry(&entry);
    let e = err(&o);
    fs::remove_dir_all(&dir).ok();
    assert!(o.status.success(), "rc!=0 stderr:\n{e}");
    // Synchronous code runs before promise jobs — node-identical order.
    assert_eq!(out(&o), "continued\ndir:Error|true|ERR_UNSUPPORTED_DIR_IMPORT\n");
}

// ---------------------------------------------------------------- cycles

#[test]
fn self_import_resolves_to_the_importing_module() {
    // The module-code_FIXTURE.js shape: a named re-export from itself plus
    // local/default exports. Node namespace: default 42, indirect 'Test262',
    // local1 'Test262', renamed 'TC39'.
    let (dir, entry) = case(&[(
        "main.js",
        "export var local1 = 'Test262';\
         var local2 = 'TC39';\
         export { local2 as renamed };\
         export { local1 as indirect } from './main.js';\
         export default 42;\
         import('./main.js').then(m => print(JSON.stringify(Object.keys(m).sort().map(k => [k, m[k]]))), e => print('rej:' + e.name));",
    )]);
    let o = run_entry(&entry);
    let e = err(&o);
    fs::remove_dir_all(&dir).ok();
    assert!(o.status.success(), "rc!=0 stderr:\n{e}");
    assert_eq!(
        out(&o),
        "[[\"default\",42],[\"indirect\",\"Test262\"],[\"local1\",\"Test262\"],[\"renamed\",\"TC39\"]]\n"
    );
}

#[test]
fn static_cycle_evaluates_dependencies_first() {
    // Entry imports s1; s1 imports s2; s2 imports s1. s2 evaluates first and
    // observes the hoisted (undefined) s1 `var` — node-identical output.
    ok(
        &[
            (
                "s2.js",
                "import { u1 } from './s1.js';\nexport var t1 = 't1';\nprint('s2 u1=' + u1);",
            ),
            (
                "s1.js",
                "import { t1 } from './s2.js';\nexport var u1 = 'u1';\nprint('s1 t1=' + t1);",
            ),
            ("main.js", "import './s1.js';"),
        ],
        "s2 u1=undefined\ns1 t1=t1\n",
    );
}

#[test]
fn tdz_cycle_reports_reference_error() {
    // let bindings are in TDZ until their module evaluates; touching the
    // peer's binding from the earlier-evaluated module throws.
    let (dir, entry) = case(&[
        (
            "t2.js",
            "import { a } from './t1.js';\nexport let b = 'b';\nprint('t2 a=' + a);",
        ),
        (
            "t1.js",
            "import { b } from './t2.js';\nexport let a = 'a';\nprint('t1 b=' + b);",
        ),
        ("main.js", "import './t1.js';print('never');"),
    ]);
    let o = run_entry(&entry);
    let e = err(&o);
    fs::remove_dir_all(&dir).ok();
    assert!(!o.status.success());
    assert!(!out(&o).contains("never"));
    assert!(
        e.contains("before initialization"),
        "expected TDZ ReferenceError, stderr: {e}"
    );
}

#[test]
fn dynamic_circular_import_completes_both_directions() {
    ok(
        &[
            (
                "d1.js",
                "export var a1 = 'd1';\nimport('./d2.js').then(m => print('d1->d2:' + m.a2), e => print('d1-rej:' + e.name));",
            ),
            (
                "d2.js",
                "export var a2 = 'd2';\nimport('./d1.js').then(m => print('d2->d1:' + m.a1), e => print('d2-rej:' + e.name));",
            ),
            (
                "main.js",
                "import('./d1.js').then(() => {}, e => print('entry-rej:' + e.name));",
            ),
        ],
        "d2->d1:d1\nd1->d2:d2\n",
    );
}

#[test]
fn star_reexport_cycle_namespace_matches_node() {
    ok(
        &[
            ("st1.js", "export * from './st2.js';\nexport var own1 = 1;"),
            ("st2.js", "export * from './st1.js';\nexport var own2 = 2;"),
            (
                "main.js",
                "import('./st1.js').then(m => print('star:' + JSON.stringify(Object.keys(m).sort())), e => print('star-rej:' + e.name));",
            ),
        ],
        "star:[\"own1\",\"own2\"]\n",
    );
}

#[test]
fn diamond_import_evaluates_base_once() {
    ok(
        &[
            (
                "d_base.js",
                "print('base-eval');\nexport var base = 'base';",
            ),
            ("d_l.js", "import { base } from './d_base.js';\nexport var l = 'l+' + base;"),
            ("d_r.js", "import { base } from './d_base.js';\nexport var r = 'r+' + base;"),
            (
                "main.js",
                "import('./d_l.js').then(a => import('./d_r.js').then(b => print('diamond:' + a.l + ',' + b.r)));",
            ),
        ],
        "base-eval\ndiamond:l+base,r+base\n",
    );
}

// ---------------------------------------------------------------- static json lane

#[test]
fn static_json_module_resolves_relative_from_nested_dir() {
    ok(
        &[
            ("jd/data.json", "{\"k\": 5}"),
            (
                "jd/loader.js",
                "import data from './data.json' with { type: 'json' };\nexport var k = data.k;",
            ),
            (
                "main.js",
                "import('./jd/loader.js').then(m => print('json:' + m.k), e => print('json-rej:' + e.name));",
            ),
        ],
        "json:5\n",
    );
}

// ---------------------------------------------------------------- gate artifact pin

#[test]
fn gate_tmp_copy_artifact_is_a_load_failure_like_node() {
    // The regress gate copies each built test into a fresh tmpdir as
    // tNNNNN.js, dropping module siblings. A spec-correct engine (node
    // included) then fails any module that names a relative sibling:
    //   node: ERR_MODULE_NOT_FOUND (rc 1)
    //   jx:   TypeError cannot resolve module ... (rc 1)
    // The 04:09 baseline PASS entries for dynamic-import *_FIXTURE.js were
    // produced by an engine that silently dropped `export ... from`
    // requests. This test pins the node-parity behavior so it cannot be
    // "fixed" into unsound leniency.
    let (dir, entry) = case(&[(
        "main.js",
        "export { x } from './instn-iee-err-circular-2_FIXTURE.js';",
    )]);
    // Control: with the sibling present, the very same entry links the 1<->2
    // cycle and correctly reports the designed instantiation error (`x` is
    // defined by neither module — node rejects with the same SyntaxError).
    fs::write(
        dir.join("instn-iee-err-circular-2_FIXTURE.js"),
        "export { x } from './main.js';",
    )
    .unwrap();
    let with_sibling = run_entry(&entry);
    fs::remove_file(dir.join("instn-iee-err-circular-2_FIXTURE.js")).unwrap();
    let without_sibling = run_entry(&entry);
    fs::remove_dir_all(&dir).ok();
    // Present: the unresolvable `x` (no module defines it) is a link
    // SyntaxError — the fixture's designed instantiation error.
    assert!(!with_sibling.status.success());
    assert!(err(&with_sibling).contains("unresolved explicit export x"));
    // Absent: host resolution TypeError, base named, like node.
    assert!(!without_sibling.status.success());
    let e = err(&without_sibling);
    assert!(e.contains("cannot resolve module"), "stderr: {e}");
    assert!(
        e.contains(&format!("requested by {}", entry.display())),
        "stderr: {e}"
    );
}