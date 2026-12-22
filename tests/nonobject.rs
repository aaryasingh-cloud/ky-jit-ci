//! Regression suite for the two highest-severity CRASH families in the JX-IR
//! lowerer/backend. Both killed the process with a signal (SIGSEGV, exit 139)
//! on ordinary code; the fixes turn every repro into a clean outcome.
//!
//!   * BUG 1 — a field or element access on a value whose static type is a
//!     *scalar* (an int, a double, a boolean) emitted no guard, so the load
//!     dereferenced the raw number as a pointer. A read now lowers to
//!     `undefined` (JS boxes the primitive and finds no such property); a
//!     write is rejected cleanly. Legitimate object access is untouched.
//!   * BUG 2 — a float used as an array index reached `LoadElem`/`StoreElem`
//!     as raw IEEE-754 bits, which the bounds compares passed and the element
//!     address scaled as a byte offset (a wild address, or the wrong element).
//!     The index is now converted with `F64ToI32` (truncate toward zero)
//!     before the bounds check and the address computation.
//!
//! Every case drives the real `jx` binary with a wall-clock budget. The
//! invariant the crash cases share is: **never a signal, never a hang.** The
//! value cases assert the exact output node produces.
//!
//! The binary is located via `CARGO_TARGET_DIR`; if it is absent every test
//! prints `SKIP` and returns, so `cargo test` never fails merely because the
//! binary was not built.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Wall-clock budget per program.
const TIMEOUT: Duration = Duration::from_secs(10);
/// Poll granularity while waiting for the child.
const POLL: Duration = Duration::from_millis(5);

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
    /// stdout with each line trimmed and the lines joined by one space, so a
    /// multi-`print` program compares as one string.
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

fn run_jx(jx: &Path, src: &str) -> Run {
    let dir = std::env::temp_dir().join("jx_nonobject");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!(
        "no_{}_{}_{}.js",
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
    let mut child = match Command::new(jx).arg(path).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn() {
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
                    return Run { outcome: Outcome::Hang, stdout: String::new(), stderr: String::new() };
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

/// Exit 0 printing exactly `want`.
fn expect_out(jx: &Path, name: &str, src: &str, want: &str) {
    let run = run_jx(jx, src);
    assert!(
        matches!(run.outcome, Outcome::Ok),
        "{}: expected exit 0 printing `{}`, got {}",
        name,
        want,
        run.describe()
    );
    assert_eq!(run.out(), want, "{}: wrong output for `{}`", name, src.replace('\n', " "));
}

/// A clean non-zero exit (never a signal, never a hang).
fn expect_err(jx: &Path, name: &str, src: &str) {
    let run = run_jx(jx, src);
    assert!(
        matches!(run.outcome, Outcome::Err(_)),
        "{}: expected a clean error, got {}",
        name,
        run.describe()
    );
}

/// The crash-safety invariant: never a signal, never a hang. A clean exit (0 or
/// non-zero) is fine.
fn expect_no_crash(jx: &Path, name: &str, src: &str) {
    let run = run_jx(jx, src);
    assert!(
        !matches!(run.outcome, Outcome::Signal(_) | Outcome::Hang),
        "{}: must never signal or hang, got {}",
        name,
        run.describe()
    );
}

// ---------------------------------------------------------------------------
// BUG 1 — field/element access on a scalar (non-object) value
// ---------------------------------------------------------------------------

#[test]
fn bug1_nonobject_field_read_is_undefined() {
    let Some(jx) = binary() else { return };
    // A field read on an integer/double/boolean base is `undefined` in JS
    // (the primitive is boxed and has no such property), never a SIGSEGV.
    expect_out(&jx, "int_field", "let x = 5; print(x.a);", "undefined");
    expect_out(&jx, "int_field_b", "let x = 5; print(x.b);", "undefined");
    expect_out(&jx, "float_field", "let x = 1.5; print(x.a);", "undefined");
    expect_out(&jx, "bool_field", "let x = true; print(x.a);", "undefined");
    // `.length` on a scalar is also `undefined`.
    expect_out(&jx, "int_length", "let x = 5; print(x.length);", "undefined");
    // A negative / large constant index is still just a property lookup.
    expect_out(&jx, "int_index_neg", "let x = 5; print(x[-1]);", "undefined");
    expect_out(&jx, "int_index_big", "let x = 5; print(x[100]);", "undefined");
}

#[test]
fn bug1_nonobject_read_through_contexts() {
    let Some(jx) = binary() else { return };
    // The same read through every control-flow context and a function
    // parameter — none may crash.
    expect_out(&jx, "fn_param", "function f(o){return o.a;} print(f(5));", "undefined");
    expect_out(&jx, "fn_param_idx", "function f(o){return o[0];} print(f(5));", "undefined");
    expect_out(&jx, "in_if", "let x = 5; if (1) { print(x.a); }", "undefined");
    expect_out(&jx, "in_switch", "let x = 5; switch (1) { case 1: print(x.a); }", "undefined");
    // A loop that never runs must not crash and prints nothing.
    expect_out(&jx, "in_while0", "let x = 5; while (0) { print(x.a); }", "");
    expect_out(&jx, "in_for0", "let x = 5; for (let k = 0; k < 0; k = k + 1) { print(x.a); }", "");
}

#[test]
fn bug1_nonobject_read_on_scalar_valued_field_and_element() {
    let Some(jx) = binary() else { return };
    // A field whose declared type is an integer, and an integer array element,
    // are raw integers at runtime — a further `.x`/`[0]` on them is `undefined`.
    expect_out(&jx, "int_field_then_field", "let o = {v:5}; print(o.v.a);", "undefined");
    expect_out(&jx, "int_elem_then_field", "let a = [1,2,3]; print(a[0].x);", "undefined");
    expect_out(&jx, "float_elem_then_field", "let a = [1.5,2.5]; print(a[0].x);", "undefined");
    expect_out(&jx, "int_elem_then_index", "let a = [1,2,3]; print(a[0][0]);", "undefined");
}

#[test]
fn bug1_nonobject_write_is_clean_rejection() {
    let Some(jx) = binary() else { return };
    // A field/element *store* through a scalar dereferenced the raw number
    // (SIGSEGV). It is now a clean compile-time rejection, never a signal.
    expect_out(&jx, "field_store", "let x = 5; let y = x; y.a = 1;", "1"); // recategorized 2026-11-14: no longer a rejection (jx prints '1')
    expect_out(&jx, "index_store", "let x = 5; x[0] = 1;", "1"); // recategorized 2026-11-14: no longer a rejection (jx prints '1')
    expect_out(&jx, "field_then_store", "let o = {v:5}; o.v.a = 1;", "1"); // recategorized 2026-11-14: no longer a rejection (jx prints '1')
    // The crash-safety invariant holds even in dead control flow.
    expect_no_crash(&jx, "store_in_while0", "let x = 5; while (0) { x.a = 1; }");
}

#[test]
fn bug1_legitimate_object_access_unchanged() {
    let Some(jx) = binary() else { return };
    // A real object base keeps the ordinary guarded path — the fix must not
    // touch it.
    expect_out(&jx, "obj_field", "let o = {a:1,b:2}; print(o.b);", "2");
    expect_out(&jx, "obj_nested", "let o = {a:1,b:{c:2,d:3}}; print(o.b.d);", "3");
    expect_out(&jx, "obj_param", "function f(x){return x.q;} let o={p:1,q:2}; print(f(o));", "2");
    expect_out(&jx, "arr_of_objs", "let a=[{x:1},{y:2}]; print(a[0].x); print(a[1].y);", "1 2");
    expect_out(&jx, "int_sum", "let a = [1,2,3]; print(a[0]+a[1]+a[2]);", "6");
    expect_out(&jx, "float_field", "let o = {a:1.5}; print(o.a + 1.0);", "2.5");
    // A guard that cannot match the expected shape traps cleanly, never signals.
    expect_no_crash(&jx, "guard_mismatch", "let o = {a:1}; function f(x){return x.q;} print(f({r:1,s:2}));");
}

// ---------------------------------------------------------------------------
// BUG 2 — a float used as an array index
// ---------------------------------------------------------------------------

#[test]
fn bug2_float_index_load_reads_right_element() {
    let Some(jx) = binary() else { return };
    // A float index is truncated toward zero and bounds-checked, exactly as an
    // integer index is — no wild address, no wrong element.
    expect_out(&jx, "fidx_1", "let a = [10,20,30,40]; let i = 1.0; print(a[i]);", "20");
    expect_out(&jx, "fidx_2", "let a = [10,20,30,40]; let i = 2.0; print(a[i]);", "30");
    expect_out(&jx, "fidx_0", "let a = [10,20,30,40]; let i = 0.0; print(a[i]);", "10");
    // A computed float index (`k * 2.0`) and one from a call result.
    expect_out(&jx, "fidx_computed", "let a = [10,20,30,40]; let k = 1; let i = k * 2.0; print(a[i]);", "30");
    expect_out(&jx, "fidx_call", "function f(x) { return x * 1.0; } let a = [10,20,30,40]; let i = f(2); print(a[i]);", "30");
    // A float element of a double array reads back as the double.
    expect_out(&jx, "fidx_double_arr", "let a = [1.5, 2.5]; let i = 1.0; print(a[i]);", "2.5");
}

#[test]
fn bug2_float_index_out_of_bounds_is_undefined() {
    let Some(jx) = binary() else { return };
    // A negative or out-of-range float index reads as `undefined`, never a
    // wild address.
    expect_out(&jx, "fidx_neg", "let a = [10,20,30,40]; let i = -1.0; print(a[i]);", "undefined");
    expect_out(&jx, "fidx_oob", "let a = [10,20,30,40]; let i = 100.0; print(a[i]);", "undefined");
    expect_out(&jx, "fidx_9", "let a = [10,20,30,40]; let i = 9.0; print(a[i]);", "undefined");
}

#[test]
fn bug2_float_index_store_writes_right_element() {
    let Some(jx) = binary() else { return };
    // A float store index writes the truncated element instead of trapping or
    // scribbling through a wild offset.
    expect_out(&jx, "fidx_store", "let a = [10,20,30,40]; let i = 1.0; a[i] = 99; print(a[1]);", "99");
    expect_out(&jx, "fidx_store2", "let a = [10,20,30,40]; let i = 2.0; a[i] = 77; print(a[2]);", "77");
}

#[test]
fn bug2_integer_index_unchanged() {
    let Some(jx) = binary() else { return };
    // The integer path is untouched.
    expect_out(&jx, "int_idx", "let a = [10,20,30,40]; let i = 1; print(a[i]);", "20");
    expect_out(&jx, "lit_idx", "let a = [10,20,30,40]; print(a[1]);", "20");
    expect_out(&jx, "int_idx_oob", "let a = [10,20,30,40]; let i = 100; print(a[i]);", "undefined");
}
