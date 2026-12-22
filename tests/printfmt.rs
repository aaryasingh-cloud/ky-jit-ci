//! Print-formatting differential suite — Bool/Null rendering vs node.
//!
//! node v22.23.3 is the oracle. Before this suite's fix, jx rendered every
//! Bool-typed `print` argument as `1`/`0` and every Null as `0`, because the
//! lowering routes them through the integer print path. The driver now rewrites
//! a Bool/Null-typed `print` into a branch that selects the literal `true`/
//! `false` (or `null`) and prints it through the string path, so these programs
//! match node byte-for-byte.
//!
//! Each case drives the real `jx` binary through `std::process::Command` with a
//! 10s wall-clock budget, exactly like `tests/crashes.rs`. The binary is located
//! via `CARGO_TARGET_DIR`; if it is absent every test prints `SKIP` and returns,
//! so `cargo test` never fails merely because the binary was not built.
//!
//! The expected strings are the values node prints for the identical source
//! (run with `var print=console.log;` prepended).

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

/// Compile and run `src`, writing it to a scratch file first.
fn run_jx(jx: &Path, src: &str) -> Run {
    let dir = std::env::temp_dir().join("jx_printfmt");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!(
        "pf_{}_{}_{}.js",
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

/// A tiny non-cryptographic hash, only to keep scratch filenames distinct.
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

/// Exit 0 printing exactly `want` (node's output for the same source).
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

// ---------------------------------------------------------------------------
// Literals: true / false / null / undefined
// ---------------------------------------------------------------------------

#[test]
fn printfmt_bool_null_literals() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "true", "print(true);", "true");
    expect_out(&jx, "false", "print(false);", "false");
    // `null` reaches print through a `let`; node prints `null`, jx printed `0`.
    expect_out(&jx, "null", "let x = null; print(x);", "null");
    // `undefined` already printed `undefined` before this change — keep it.
    expect_out(&jx, "undefined", "print(undefined);", "undefined");
    // A null literal straight into print, and a bool held in a variable.
    expect_out(&jx, "null_direct", "print(null);", "null");
    expect_out(&jx, "bool_var", "let b = true; print(b);", "true");
}

// ---------------------------------------------------------------------------
// Comparison / logical / typeof results (every boolean-valued expression)
// ---------------------------------------------------------------------------

#[test]
fn printfmt_comparison_results() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "lt", "print(1 < 2);", "true");
    expect_out(&jx, "gt", "print(3 > 4);", "false");
    expect_out(&jx, "streq", "print(\"abc\" === \"abc\");", "true");
    expect_out(&jx, "strne", "print(\"abc\" === \"xyz\");", "false");
    expect_out(&jx, "typeof", "print(typeof 1 === \"number\");", "true");
    expect_out(&jx, "eq", "print(5 == 5);", "true");
    expect_out(&jx, "ne", "print(5 != 5);", "false");
    // Logical operators that yield a boolean.
    expect_out(&jx, "and", "print(true && false);", "false");
    expect_out(&jx, "or", "print(false || true);", "true");
    expect_out(&jx, "not", "print(!false);", "true");
}

// ---------------------------------------------------------------------------
// Booleans through object fields (the shape's recorded field type is consulted)
// ---------------------------------------------------------------------------

#[test]
fn printfmt_object_fields() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "field_true", "let o = {a: true}; print(o.a);", "true");
    expect_out(&jx, "field_false", "let o = {a: false}; print(o.a);", "false");
    expect_out(&jx, "field_null", "let o = {a: null}; print(o.a);", "null");
    // A bool field alongside an int field: only the bool one is rewritten.
    expect_out(
        &jx,
        "field_mixed",
        "let o = {a: true, b: 7}; print(o.a); print(o.b);",
        "true 7",
    );
    // A bool stored into a field, then read back.
    expect_out(
        &jx,
        "field_nested",
        "let o = {a: 1 < 2}; print(o.a);",
        "true",
    );
}

// ---------------------------------------------------------------------------
// Booleans through function returns and parameters
// ---------------------------------------------------------------------------

#[test]
fn printfmt_function_returns_and_params() {
    let Some(jx) = binary() else { return };
    // A bool-returning function: the call result is traced to the return type.
    expect_out(
        &jx,
        "return_true",
        "function f() { return true; } print(f());",
        "true",
    );
    expect_out(
        &jx,
        "return_cmp",
        "function f(x) { return x > 0; } print(f(5));",
        "true",
    );
    // A bool parameter printed inside the callee.
    expect_out(
        &jx,
        "param_false",
        "function g(x) { print(x); } g(false);",
        "false",
    );
    expect_out(
        &jx,
        "param_true",
        "function g(x) { print(x); } g(true);",
        "true",
    );
}

// ---------------------------------------------------------------------------
// Booleans through a global slot and inside a loop
// ---------------------------------------------------------------------------

#[test]
fn printfmt_globals_and_loops() {
    let Some(jx) = binary() else { return };
    // An immutable global bool is constant-folded, so it prints as a literal.
    expect_out(&jx, "global_true", "let g = true; print(g);", "true");
    // A bool comparison inside a loop: no allocation is introduced, so a hot
    // loop behaves exactly as before.
    expect_out(
        &jx,
        "loop",
        "for (let i = 0; i < 5; i = i + 1) { print(i > 2); }",
        "false false false true true",
    );
    // A bool print nested inside an if inside a loop.
    expect_out(
        &jx,
        "loop_if",
        "for (let i = 0; i < 3; i = i + 1) { if (i === 1) { print(true); } else { print(false); } }",
        "false true false",
    );
}

// ---------------------------------------------------------------------------
// Known limitation (pinned so a future fix is noticed, not silently accepted)
// ---------------------------------------------------------------------------

#[test]
fn printfmt_array_elements() {
    let Some(jx) = binary() else { return };
    // A bool stored in an array element now prints as a bool, matching node —
    // fixed 2026-10-20. The lowering used to type the element `JxValue` (arrays
    // carry no per-element Bool type the driver can read, unlike object
    // shapes), so the element took the integer path and printed `1`/`0`.
    expect_out(
        &jx,
        "array_bool_elements",
        "let a = [true, false]; print(a[0]); print(a[1]);",
        "true false",
    );
}
