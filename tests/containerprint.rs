//! Regression suite for printing a *container* whose element is a nested array
//! or object reached through a bounds-checked load, a variable, or an object
//! field — the §4 rule-7 nondeterminism family where such an element leaked a
//! raw, run-varying heap pointer.
//!
//! `print([a[0]])` on `let a=[[1,2],[3,4]]` printed a different large integer on
//! every run (node prints `[ [ 1, 2 ] ]`). The root cause was that a
//! bounds-checked element load types its merge-block result `JxValue` (the
//! honest join of the in-bounds object arm and the out-of-bounds `undefined`
//! sentinel), so the driver's object-print retyping could not prove the
//! container's element was an object and the backend recorded `PK_UNKNOWN` for
//! the slot — which `elem_kind_code(PackedObject)` renders as a raw integer.
//!
//! The fix threads the element kind on the *in-bounds* arm only: the backend's
//! `ensure_alloc_kinds` matches a store to its allocation by identity (so a
//! store that lands in a later block after a bounds check is still associated)
//! and, for a `JxValue` value, traces every path to an object load/allocation or
//! the `undefined` sentinel. The merge parameter itself stays `JxValue`, so the
//! out-of-bounds sentinel is never typed as an object; the renderer recognises
//! it by its misalignment and prints `undefined` instead of dereferencing it.
//!
//! Every expected string below was taken from node v22.23.3 running the
//! identical source. The binary is located via `CARGO_TARGET_DIR`; if it is
//! absent every test prints `SKIP` and returns.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const TIMEOUT: Duration = Duration::from_secs(10);
const POLL: Duration = Duration::from_millis(5);
const DET_RUNS: usize = 5;

#[derive(Debug)]
enum Outcome {
    Ok,
    Err(i32),
    Signal(i32),
    Hang,
}

struct Run {
    outcome: Outcome,
    stdout: String,
    stderr: String,
}

impl Run {
    fn out(&self) -> String {
        self.stdout
            .lines()
            .map(|l| l.trim_end())
            .collect::<Vec<_>>()
            .join(" ")
    }

    fn describe(&self) -> String {
        match &self.outcome {
            Outcome::Ok => format!("exited 0, printed `{}`", self.out()),
            Outcome::Err(c) => {
                let first = self.stderr.lines().next().unwrap_or("").trim().to_string();
                if first.is_empty() {
                    format!("exited {} (clean error)", c)
                } else {
                    format!("exited {}: {}", c, first)
                }
            }
            Outcome::Signal(s) => format!("killed by signal {} — CRASH", s),
            Outcome::Hang => "HANG: still running after 10s".to_string(),
        }
    }
}

fn find_binary() -> Option<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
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
    dirs.push(PathBuf::from("."));
    for dir in &dirs {
        for name in ["jx", "jx.exe"] {
            let p = dir.join(name);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

/// A per-call counter keeps scratch filenames distinct across the parallel
/// threads `cargo test` runs this binary's functions on (the documented
/// temp-file race: two cases with the same source hash to the same path).
fn run_jx(jx: &Path, src: &str) -> Run {
    let dir = std::env::temp_dir().join("jx_containerprint");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!(
        "cp_{}_{}_{}.js",
        std::process::id(),
        n,
        src.len() as u64 ^ fnv(src)
    ));
    if std::fs::write(&path, src).is_err() {
        return Run {
            outcome: Outcome::Err(-1),
            stdout: String::new(),
            stderr: "could not write scratch file".to_string(),
        };
    }
    let run = spawn(jx, &path);
    let _ = std::fs::remove_file(&path);
    run
}

fn fnv(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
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
                outcome: Outcome::Err(-1),
                stdout: String::new(),
                stderr: format!("could not spawn jx: {}", e),
            }
        }
    };
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let stdout = child
                    .stdout
                    .take()
                    .map(|mut s| {
                        use std::io::Read;
                        let mut b = String::new();
                        let _ = s.read_to_string(&mut b);
                        b
                    })
                    .unwrap_or_default();
                let stderr = child
                    .stderr
                    .take()
                    .map(|mut s| {
                        use std::io::Read;
                        let mut b = String::new();
                        let _ = s.read_to_string(&mut b);
                        b
                    })
                    .unwrap_or_default();
                use std::os::unix::process::ExitStatusExt;
                if let Some(sig) = status.signal() {
                    return Run { outcome: Outcome::Signal(sig), stdout, stderr };
                }
                return match status.code() {
                    Some(0) => Run { outcome: Outcome::Ok, stdout, stderr },
                    Some(c) => Run { outcome: Outcome::Err(c), stdout, stderr },
                    None => Run { outcome: Outcome::Err(-1), stdout, stderr },
                };
            }
            Ok(None) => {
                if start.elapsed() > TIMEOUT {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Run {
                        outcome: Outcome::Hang,
                        stdout: String::new(),
                        stderr: String::new(),
                    };
                }
                std::thread::sleep(POLL);
            }
            Err(e) => {
                return Run {
                    outcome: Outcome::Err(-1),
                    stdout: String::new(),
                    stderr: format!("wait failed: {}", e),
                }
            }
        }
    }
}

fn binary() -> Option<PathBuf> {
    let b = find_binary();
    if b.is_none() {
        println!("SKIP: jx binary not found");
    }
    b
}

/// Exit 0 printing exactly `want`, and never a bare pointer.
fn expect_obj(jx: &Path, name: &str, src: &str, want: &str) {
    let run = run_jx(jx, src);
    assert!(
        matches!(run.outcome, Outcome::Ok),
        "{}: expected exit 0 printing `{}`, got {}",
        name,
        want,
        run.describe()
    );
    assert_eq!(run.out(), want, "{}: wrong output for `{}`", name, src.replace('\n', " "));
    assert_no_pointer(name, &run);
}

/// No line of stdout may be a bare long decimal integer — a leaked heap pointer.
fn assert_no_pointer(name: &str, run: &Run) {
    for line in run.stdout.lines() {
        let t = line.trim();
        if t.len() >= 10 && t.bytes().all(|b| b.is_ascii_digit()) {
            assert!(
                false,
                "{}: printed a raw pointer `{}` (whole output `{}`)",
                name, t, run.out()
            );
        }
    }
}

/// Never killed by a signal and never a hang.
fn expect_no_crash(jx: &Path, name: &str, src: &str) {
    let run = run_jx(jx, src);
    assert!(
        !matches!(run.outcome, Outcome::Signal(_) | Outcome::Hang),
        "{}: must never signal or hang, got {}",
        name,
        run.describe()
    );
    assert_no_pointer(name, &run);
}

// ---------------------------------------------------------------------------
// The four fixed forms — node's exact `util.inspect` answer
// ---------------------------------------------------------------------------

#[test]
fn containerprint_fixed_forms() {
    let Some(jx) = binary() else { return };
    // 1. A nested-array element reached through a bounds-checked load.
    expect_obj(&jx, "elem_load", "let a=[[1,2],[3,4]]; print([a[0]]);", "[ [ 1, 2 ] ]");
    expect_obj(&jx, "elem_load_1", "let a=[[1,2],[3,4]]; print([a[1]]);", "[ [ 3, 4 ] ]");
    // 2. The same element bound to a variable first.
    expect_obj(&jx, "elem_var", "let a=[[1,2],[3,4]]; let y=a[0]; print([y]);", "[ [ 1, 2 ] ]");
    // 3. An array reached through an object field that holds a bounds-checked load.
    expect_obj(&jx, "elem_field_load", "let a=[[1,2],[3,4]]; let o={x:a[0]}; print([o.x]);", "[ [ 1, 2 ] ]");
    // 4. An array reached through an object field that holds an array literal.
    expect_obj(&jx, "elem_field_lit", "let o={x:[1,2]}; print([o.x]);", "[ [ 1, 2 ] ]");
    // An object element (not just an array) through a bounds-checked load.
    expect_obj(&jx, "obj_elem", "let a=[{v:1},{v:2}]; print([a[0]]);", "[ { v: 1 } ]");
    expect_obj(&jx, "obj_elem_1", "let a=[{v:1},{v:2}]; print([a[1]]);", "[ { v: 2 } ]");
    // A variable index: in-bounds reads the element, out-of-bounds reads
    // `undefined` — both matching node, because the load's own type is the
    // element type (the merge is not folded to a constant).
    expect_obj(&jx, "var_in_0", "function f(a,i){ print([a[i]]); } f([[1,2],[3,4]], 0);", "[ [ 1, 2 ] ]");
    expect_obj(&jx, "var_in_1", "function f(a,i){ print([a[i]]); } f([[1,2],[3,4]], 1);", "[ [ 3, 4 ] ]");
    expect_obj(&jx, "var_oob", "function f(a,i){ print([a[i]]); } f([[1,2],[3,4]], 5);", "[ undefined ]");
    // Two nested elements in one container.
    expect_obj(&jx, "two_nested", "let a=[[1,2],[3,4]]; print([a[0],a[1]]);", "[ [ 1, 2 ], [ 3, 4 ] ]");
}

// ---------------------------------------------------------------------------
// Determinism (§4 rule 7) — five byte-identical runs of every fixed form
// ---------------------------------------------------------------------------

#[test]
fn containerprint_deterministic() {
    let Some(jx) = binary() else { return };
    let cases = [
        ("d_elem_load", "let a=[[1,2],[3,4]]; print([a[0]]);"),
        ("d_elem_var", "let a=[[1,2],[3,4]]; let y=a[0]; print([y]);"),
        ("d_elem_field_load", "let a=[[1,2],[3,4]]; let o={x:a[0]}; print([o.x]);"),
        ("d_elem_field_lit", "let o={x:[1,2]}; print([o.x]);"),
        ("d_obj_elem", "let a=[{v:1},{v:2}]; print([a[0]]);"),
        ("d_var_oob", "function f(a,i){ print([a[i]]); } f([[1,2],[3,4]], 5);"),
    ];
    for (name, src) in cases {
        let first = run_jx(&jx, src);
        assert!(
            matches!(first.outcome, Outcome::Ok),
            "{}: expected exit 0, got {}",
            name,
            first.describe()
        );
        for i in 1..DET_RUNS {
            let again = run_jx(&jx, src);
            assert_eq!(
                first.stdout, again.stdout,
                "{}: run {} printed different stdout (`{}` vs `{}`)",
                name, i, first.out(), again.out()
            );
        }
        assert_no_pointer(name, &first);
    }
}

// ---------------------------------------------------------------------------
// No signal, no raw pointer, deterministic — the out-of-bounds / sentinel
// controls. A *constant* out-of-bounds index folds to the sentinel, which jx
// prints as the integer `1` (a deterministic clean value); node prints
// `undefined`. Both are acceptable per the task; neither may signal or leak a
// pointer. A *variable* out-of-bounds index matches node's `[ undefined ]`.
// ---------------------------------------------------------------------------

#[test]
fn containerprint_never_signals_or_hangs() {
    let Some(jx) = binary() else { return };
    // `print([undefined])` — the sentinel in a container — matches node exactly.
    expect_obj(&jx, "undef_elem", "print([undefined]);", "[ undefined ]");
    // The soundness trap: an out-of-bounds read must NOT be dereferenced as an
    // object. A constant index folds to the sentinel (jx prints `[ 1 ]`, a
    // deterministic clean value); a variable index prints `[ undefined ]`.
    let controls = [
        ("oob_const", "let a=[[1,2],[3,4]]; print([a[5]]);"),
        ("oob_var", "let a=[[1,2],[3,4]]; let i=5; print([a[i]]);"),
        ("oob_after_push", "let a=[1,2,3]; a.push(4); print([a[9]]);"),
        ("oob_mixed", "let a=[[1,2],[3,4]]; print([a[0], a[5]]);"),
    ];
    for (name, src) in controls {
        // Never a signal, never a hang, never a raw pointer.
        expect_no_crash(&jx, name, src);
        // And deterministic across five runs (the sentinel is a fixed value).
        let first = run_jx(&jx, src);
        for i in 1..DET_RUNS {
            let again = run_jx(&jx, src);
            assert_eq!(
                first.stdout, again.stdout,
                "{}: run {} printed different stdout (`{}` vs `{}`)",
                name, i, first.out(), again.out()
            );
        }
    }
}
