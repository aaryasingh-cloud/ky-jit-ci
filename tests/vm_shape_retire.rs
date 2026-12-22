// Regression tests for the shape-table reclamation that fixed the
// `language/identifiers/start-unicode-*` SIGABRTs.
//
// Root cause (2026-12-04): `Interpreter::shape_transition_add` derived one
// new `Shape` per added property, and every derived shape owned a full copy
// of `field_names`/`field_types`. An object that grows N properties therefore
// made `Heap::shapes` retain 1+2+…+N field entries — O(N²) memory. test262's
// `start-unicode-*` files each declare 4,300–8,300 global `var`s, so under the
// official harness's `ulimit -v 3000000` the process hit Rust's
// "memory allocation of N bytes failed" handler and aborted (SIGABRT), which
// AGENTS.md §5 lists as a hard-constraint violation.
//
// The fix reclaims a predecessor shape as soon as its last user moves on
// (`Heap::shape_has_other_user` + `Heap::retire_shape`), keeping the table at
// O(N). These tests pin both the end-to-end behaviour (a thousands-of-globals
// script runs and answers correctly) and the reclamation invariants.

use jx_ir::runtime::value::{Heap, ObjectRef, Value};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Locate the `jx` driver the same way `tests/dynamic.rs` does.
fn find_jx() -> Option<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(dir) = std::env::var("CARGO_TARGET_DIR") {
        if !dir.is_empty() {
            let d = PathBuf::from(dir);
            dirs.push(d.join("debug"));
            dirs.push(d);
        }
    }
    if let Ok(manifest) = std::env::var("CARGO_MANIFEST_DIR") {
        let m = PathBuf::from(manifest);
        dirs.push(m.join("target").join("debug"));
        dirs.push(m.join("target"));
    }
    dirs.push(PathBuf::from("target").join("debug"));
    for dir in &dirs {
        let p = dir.join("jx");
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

struct Run {
    code: Option<i32>,
    stdout: String,
    stderr: String,
}

fn spawn(jx: &Path, path: &Path) -> Run {
    let mut child = match Command::new(jx)
        .arg(path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            return Run {
                code: None,
                stdout: String::new(),
                stderr: format!("could not spawn jx: {e}"),
            }
        }
    };
    let mut out = String::new();
    let mut err = String::new();
    if let Some(s) = child.stdout.take() {
        use std::io::Read;
        let _ = std::io::BufReader::new(s).read_to_string(&mut out);
    }
    if let Some(s) = child.stderr.take() {
        use std::io::Read;
        let _ = std::io::BufReader::new(s).read_to_string(&mut err);
    }
    let code = child.wait().ok().and_then(|s| s.code());
    Run {
        code,
        stdout: out,
        stderr: err,
    }
}

fn run_jx(jx: &Path, src: &str) -> Run {
    let dir = std::env::temp_dir().join("jx_shape_retire");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!("sr_{}_{}.js", std::process::id(), n));
    if std::fs::write(&path, src).is_err() {
        return Run {
            code: None,
            stdout: String::new(),
            stderr: "could not write scratch file".into(),
        };
    }
    let run = spawn(jx, &path);
    let _ = std::fs::remove_file(&path);
    run
}

/// A script that declares thousands of globals and then runs real control
/// flow. Before the fix this aborted (SIGABRT / negative exit status) once the
/// retained shape field lists passed the harness address-space limit; the
/// declaration count here is in the same class as test262's start-unicode
/// files (4,300–8,300).
#[test]
fn many_global_var_declarations_do_not_abort() {
    let Some(jx) = find_jx() else {
        eprintln!("skipping: jx binary not found");
        return;
    };
    let n = 6000;
    let mut src = String::from("var seen = 0;\n");
    for i in 0..n {
        src.push_str(&format!("var g{i};\n"));
    }
    // A control-flow statement after the declarations is what makes the
    // declaration prologue a separate block, i.e. the shape that actually has
    // to be built at run time.
    src.push_str("for (var i = 0; i < 10; i++) { seen += i; }\n");
    src.push_str("print(seen);\n");
    src.push_str("print(g0 === undefined && g5999 === undefined);\n");

    let started = Instant::now();
    let run = run_jx(&jx, &src);
    let elapsed = started.elapsed();
    assert!(
        elapsed < Duration::from_secs(60),
        "many-globals script took too long: {elapsed:?}"
    );
    assert_eq!(
        run.code,
        Some(0),
        "many-globals script must exit cleanly (no SIGSEGV/SIGABRT); stderr: {}",
        run.stderr
    );
    assert_eq!(run.stdout.lines().next(), Some("45"), "loop sum");
    assert_eq!(run.stdout.lines().nth(1), Some("true"), "globals are undefined");
}

/// The same shape growth driven by lexical globals (`let`), which takes the
/// `SetProp` path rather than `«script-var»`.
#[test]
fn many_global_let_declarations_do_not_abort() {
    let Some(jx) = find_jx() else {
        eprintln!("skipping: jx binary not found");
        return;
    };
    let n = 6000;
    let mut src = String::from("\"use strict\";\nvar seen = 0;\n");
    for i in 0..n {
        src.push_str(&format!("let l{i};\n"));
    }
    src.push_str("for (var i = 0; i < 10; i++) { seen += i; }\n");
    src.push_str("print(seen);\n");
    let run = run_jx(&jx, &src);
    assert_eq!(
        run.code,
        Some(0),
        "many-let script must exit cleanly; stderr: {}",
        run.stderr
    );
    assert_eq!(run.stdout.lines().next(), Some("45"), "loop sum");
}

// ---------------------------------------------------------------------------
// Heap-level invariants for the reclamation itself.
// ---------------------------------------------------------------------------

fn base_shape(heap: &mut Heap) -> u32 {
    heap.create_shape(
        "Object".to_string(),
        Vec::new(),
        Vec::new(),
        0,
        jx_ir::ir::types::ElemKind::PackedObject,
    )
}

/// Total field entries retained across every shape in the table. This is the
/// quantity that used to grow as 1+2+…+N.
fn retained_field_entries(heap: &Heap) -> usize {
    (1..=heap.shape_count())
        .filter_map(|id| heap.get_shape(id as u32))
        .map(|s| s.field_names.len())
        .sum()
}

#[test]
fn retire_shape_releases_the_field_list_and_cannot_be_reused() {
    let mut heap = Heap::new();
    let s0 = base_shape(&mut heap);
    let s1 = heap.extend_shape(s0, "a");
    let s2 = heap.extend_shape(s1, "b");
    assert_eq!(retained_field_entries(&heap), 0 + 1 + 2);

    heap.retire_shape(s1);
    // The id slot survives (ids are dense and `get_shape` indexes by id) but
    // the storage is gone and the name can never dedup-match a real shape.
    let retired = heap.get_shape(s1).expect("retired id still resolvable");
    assert!(retired.field_names.is_empty());
    assert!(retired.field_types.is_empty());
    assert_ne!(retired.name, "Object");
    assert_eq!(retained_field_entries(&heap), 0 + 0 + 2);

    // A fresh shape with the same content must get a NEW id, never the
    // retired one.
    let fresh = heap.extend_shape(s0, "a");
    assert_ne!(fresh, s1);
    assert_eq!(heap.get_shape(fresh).unwrap().field_names, vec!["a".to_string()]);
    // Retiring twice is harmless.
    heap.retire_shape(s1);
    assert!(heap.get_shape(s1).unwrap().field_names.is_empty());
    // Out-of-range ids are ignored, never a panic.
    heap.retire_shape(0);
    heap.retire_shape(u32::MAX);
}

#[test]
fn shape_has_other_user_is_the_ground_truth_for_exclusivity() {
    let mut heap = Heap::new();
    let s0 = base_shape(&mut heap);
    let a = heap.allocate(s0, 0);
    let b = heap.allocate(s0, 0);
    assert!(
        heap.shape_has_other_user(s0, a),
        "b still carries s0, so s0 is not exclusive to a"
    );
    // Move b away: now s0 is exclusive to a.
    let s1 = heap.extend_shape(s0, "x");
    heap.transition_shape(b, s1, 1);
    assert!(
        !heap.shape_has_other_user(s0, a),
        "a is the only user of s0 once b has moved on"
    );
    // A second object arriving at s1 makes s1 non-exclusive to b.
    let c = heap.allocate(s1, 1);
    assert!(heap.shape_has_other_user(s1, b), "c also carries s1");
    assert!(heap.shape_has_other_user(s1, c), "b also carries s1");
    // An id nobody carries is exclusive to nothing.
    let unused = heap.extend_shape(s1, "y");
    assert!(!heap.shape_has_other_user(unused, a));
    // A released/invalid reference never panics.
    let _ = heap.shape_has_other_user(s0, ObjectRef(usize::MAX));
}

#[test]
fn growing_one_object_keeps_the_shape_table_linear() {
    // Drive the real transition path: one object, N sequential property
    // additions, applying exactly the reclamation policy
    // `shape_transition_add` uses. Before the fix the retained field entries
    // grew as 1+2+…+N.
    const RETIRE_MIN_FIELDS: usize = 32;
    const SCAN_LIMIT: usize = 65_536;
    let mut heap = Heap::new();
    let shape = base_shape(&mut heap);
    let obj = heap.allocate(shape, 0);
    let n = 400usize;
    for i in 0..n {
        let old = heap.get(obj).shape_id;
        let next = heap.extend_shape(old, &format!("p{i}"));
        heap.transition_shape(obj, next, 1);
        let worth = heap
            .get_shape(old)
            .is_some_and(|s| s.field_names.len() >= RETIRE_MIN_FIELDS);
        if worth
            && heap.object_count() <= SCAN_LIMIT
            && !heap.shape_has_other_user(old, obj)
        {
            heap.retire_shape(old);
        }
    }
    // The object itself must still see every field.
    assert_eq!(heap.get(obj).fields.len(), n);
    let final_shape = heap.get(obj).shape_id;
    assert_eq!(heap.get_shape(final_shape).unwrap().field_names.len(), n);
    // Without reclamation this would be n*(n+1)/2 = 80,200; with it the table
    // holds only the shapes that are still reachable: the short prefixes that
    // never reached the reclamation threshold plus the live final shape.
    let retained = retained_field_entries(&heap);
    let quadratic = n * (n + 1) / 2;
    assert!(
        retained <= n * 4,
        "retained field entries must stay linear, got {retained} for n={n}"
    );
    assert!(
        retained * 10 < quadratic,
        "reclamation must beat the quadratic baseline: {retained} vs {quadratic}"
    );
}

#[test]
fn a_shared_shape_is_never_retired() {
    // Two objects walking the same property sequence must both keep working:
    // the second one's arrival makes every shared predecessor non-exclusive,
    // so nothing is reclaimed out from under it.
    const RETIRE_MIN_FIELDS: usize = 32;
    let mut heap = Heap::new();
    let shape = base_shape(&mut heap);
    let a = heap.allocate(shape, 0);
    let b = heap.allocate(shape, 0);
    let n = 200usize;
    for i in 0..n {
        let name = format!("q{i}");
        for obj in [a, b] {
            let old = heap.get(obj).shape_id;
            let next = heap.extend_shape(old, &name);
            heap.transition_shape(obj, next, 1);
            let worth = heap
                .get_shape(old)
                .is_some_and(|s| s.field_names.len() >= RETIRE_MIN_FIELDS);
            if worth && !heap.shape_has_other_user(old, obj) {
                heap.retire_shape(old);
            }
        }
    }
    for obj in [a, b] {
        assert_eq!(heap.get(obj).fields.len(), n);
        let sid = heap.get(obj).shape_id;
        let names = &heap.get_shape(sid).unwrap().field_names;
        assert_eq!(names.len(), n);
        assert_eq!(names[0], "q0");
        assert_eq!(names[n - 1], format!("q{}", n - 1));
    }
}