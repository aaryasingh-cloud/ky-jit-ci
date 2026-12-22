//! Regression suite for the three WRONG-ANSWER bugs fixed in the JX-IR
//! lowerer/driver, pinned against node v22.23.3.
//!
//! Each bug exited 0 and printed a value node would not. The fix makes every
//! case match node. These tests drive the real `jx` binary through
//! `std::process::Command` with a wall-clock budget and compare stdout exactly.
//!
//!   * BUG 1 — `undefined` in arithmetic. `let x = undefined; print(x + 1);`
//!     printed `2` (the internal `1` sentinel collided with the integer 1);
//!     node prints `NaN`. Arithmetic on an Undefined-typed operand now yields
//!     NaN, ordering comparisons yield `false`, and `undefined == 1` is
//!     `false`. `null + 1` stays `1` (node agrees — null coerces to 0).
//!   * BUG 2 — an out-of-bounds read through a member access.
//!     `let a = [[1,2]]; print(a[0][5]);` printed `1` (the inner array's
//!     length was not statically known, so the bounds-checked `undefined` arm
//!     never fired); node prints `undefined`.
//!   * BUG 3 — a bool held in an array element. `let a = [true,false];
//!     print(a[0]);` printed `1`; node prints `true`. The lowerer now types a
//!     boolean element load `Bool`, so the driver's Bool print rewrite renders
//!     `true`/`false`.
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

// ---------------------------------------------------------------------------
// Running the binary
// ---------------------------------------------------------------------------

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
    let dir = std::env::temp_dir().join("jx_wa_final");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!(
        "wa_{}_{}_{}.js",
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

// ---------------------------------------------------------------------------
// Assertions
// ---------------------------------------------------------------------------

fn binary() -> Option<PathBuf> {
    let b = find_binary();
    if b.is_none() {
        println!("SKIP: jx binary not found");
    }
    b
}

/// Exit 0 printing exactly `want` (node's answer, verified).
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

// ---------------------------------------------------------------------------
// BUG 1 — `undefined` in arithmetic is NaN; ordering is false; `== 1` is false
// ---------------------------------------------------------------------------

#[test]
fn bug1_undefined_arithmetic_is_nan() {
    let Some(jx) = binary() else { return };
    // Every arithmetic operator on an Undefined-typed operand yields NaN,
    // matching node's ToNumber(undefined) === NaN. `undefined` on either side.
    expect_out(&jx, "add", "let x=undefined; print(x+1);", "NaN");
    expect_out(&jx, "sub", "let x=undefined; print(x-1);", "NaN");
    expect_out(&jx, "mul", "let x=undefined; print(x*2);", "NaN");
    expect_out(&jx, "div", "let x=undefined; print(x/2);", "NaN");
    expect_out(&jx, "mod", "let x=undefined; print(x%2);", "NaN");
    // `undefined` on the left of the operator.
    expect_out(&jx, "radd", "let x=undefined; print(1+x);", "NaN");
    expect_out(&jx, "rsub", "let x=undefined; print(5-x);", "NaN");
    expect_out(&jx, "rmul", "let x=undefined; print(2*x);", "NaN");
    // A bare `undefined` literal, not just a `let`.
    expect_out(&jx, "lit", "print(undefined + 1);", "NaN");
    // NaN propagates through a further float op.
    expect_out(&jx, "chain", "let x=undefined; print((x+1)+1);", "NaN");
}

#[test]
fn bug1_null_arithmetic_unchanged() {
    let Some(jx) = binary() else { return };
    // `null` coerces to 0, so `null + 1` is 1 — node agrees, and this must not
    // be dragged into the NaN path by the undefined fix.
    expect_out(&jx, "null_add", "let x=null; print(x+1);", "1");
    expect_out(&jx, "null_sub", "let x=null; print(x-1);", "-1");
    expect_out(&jx, "null_mul", "let x=null; print(x*5);", "0");
}

#[test]
fn bug1_undefined_comparisons() {
    let Some(jx) = binary() else { return };
    // Ordering: every NaN comparison is false.
    expect_out(&jx, "lt", "let x=undefined; print(x<1);", "false");
    expect_out(&jx, "gt", "let x=undefined; print(x>1);", "false");
    expect_out(&jx, "le", "let x=undefined; print(x<=1);", "false");
    expect_out(&jx, "ge", "let x=undefined; print(x>=1);", "false");
    // Equality against a constant integer: `undefined` loosely equals only
    // `undefined`/`null`, never a number.
    expect_out(&jx, "eq_one", "let x=undefined; print(x==1);", "false");
    expect_out(&jx, "ne_one", "let x=undefined; print(x!=1);", "true");
    // `undefined == undefined` stays true (both carry the sentinel).
    expect_out(&jx, "eq_undef", "let x=undefined; print(x==undefined);", "true");
}

// ---------------------------------------------------------------------------
// BUG 2 — an out-of-bounds read through a member access is `undefined`
// ---------------------------------------------------------------------------

#[test]
fn bug2_nested_oob_read_is_undefined() {
    let Some(jx) = binary() else { return };
    // The reported repros: a read past the end of an *inner* array reached
    // through a member access. node prints `undefined`.
    expect_out(&jx, "inner_oob", "let a=[[1,2]]; print(a[0][5]);", "undefined");
    expect_out(&jx, "inner_oob_two", "let a=[[1,2],[3,4]]; print(a[1][5]);", "undefined");
    // The OOB read feeds arithmetic, which is then NaN (undefined + 1).
    expect_out(&jx, "inner_oob_add", "let a=[[1,2]]; print(a[0][5] + 1);", "NaN");
    // The same through a field.
    expect_out(&jx, "field_inner_oob", "let o={a:[[1,2]]}; print(o.a[0][5]);", "undefined");
    // A variable index into the inner array.
    expect_out(&jx, "var_inner_oob", "let a=[[1,2]]; let i=5; print(a[0][i]);", "undefined");
    // In-bounds inner reads are untouched.
    expect_out(&jx, "inner_in_bounds", "let a=[[1,2]]; print(a[0][0]); print(a[0][1]);", "1 2");
    // A flat out-of-bounds read still yields `undefined`.
    expect_out(&jx, "flat_oob", "let a=[1,2,3]; print(a[5]);", "undefined");
}

// ---------------------------------------------------------------------------
// BUG 3 — a bool held in an array element prints `true`/`false`
// ---------------------------------------------------------------------------

#[test]
fn bug3_bool_array_element_prints_bool() {
    let Some(jx) = binary() else { return };
    // The reported repro: a bool in an array element. node prints `true`/`false`.
    expect_out(&jx, "const_index", "let a=[true,false]; print(a[0]); print(a[1]);", "true false");
    // A variable index.
    expect_out(&jx, "var_index", "let a=[true,false]; let i=1; print(a[i]);", "false");
    // A bool array nested in an object field.
    expect_out(
        &jx,
        "obj_field",
        "let o={a:[true,false]}; print(o.a[0]); print(o.a[1]);",
        "true false",
    );
    // A bool array returned from a function.
    expect_out(
        &jx,
        "fn_return",
        "function f(){return [true,false];} let r=f(); print(r[0]); print(r[1]);",
        "true false",
    );
    // `print(a[0])` where `a` is a parameter.
    expect_out(
        &jx,
        "param",
        "function g(a){ print(a[0]); print(a[1]); } g([true,false]);",
        "true false",
    );
}

#[test]
fn bug3_int_array_elements_unchanged() {
    let Some(jx) = binary() else { return };
    // An integer array element must still print as an integer — the bool fix
    // must not widen a SMI element.
    expect_out(&jx, "ints", "let a=[10,20,30]; print(a[0]); print(a[2]);", "10 30");
    // A mixed array keeps its non-bool elements on the integer path.
    expect_out(&jx, "mixed", "let a=[true,7]; print(a[1]);", "7");
}

// ---------------------------------------------------------------------------
// The three bugs must never regress into a crash or a hang.
// ---------------------------------------------------------------------------

#[test]
fn wa_final_never_signals_or_hangs() {
    let Some(jx) = binary() else { return };
    for (name, src) in [
        ("b1", "let x=undefined; print(x+1);"),
        ("b1_cmp", "let x=undefined; print(x<=1);"),
        ("b2", "let a=[[1,2]]; print(a[0][5]);"),
        ("b2_add", "let a=[[1,2]]; print(a[0][5] + 1);"),
        ("b2_len", "let a=[[1,2]]; print(a[5].length);"),
        ("b3", "let a=[true,false]; print(a[0]);"),
    ] {
        let run = run_jx(&jx, src);
        assert!(
            !matches!(run.outcome, Outcome::Signal(_) | Outcome::Hang),
            "{}: must never signal or hang, got {}",
            name,
            run.describe()
        );
    }
    // `a[5].length` (outer OOB then `.length`) is a clean non-zero exit.
    expect_err(&jx, "b2_len_clean", "let a=[[1,2]]; print(a[5].length);");
}
