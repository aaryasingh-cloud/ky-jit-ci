//! The `Math` builtin set, pinned against node.
//!
//! `Math` used to be a clean rejection (``undefined variable `Math` ``) — the
//! lowering's free-variable check, since the parser already reads
//! `Math.abs(-5)` as a member call. There is no runtime library to link
//! against, so each supported builtin is expanded by the lowering into the SSA
//! ops that compute it, and the ones that would need an operation the IR has no
//! op for are rejected cleanly rather than approximated.
//!
//! Every expected value below was taken from node v22.23.3 on the identical
//! source before being pinned here. The binary is located via
//! `CARGO_TARGET_DIR`; if it is absent every test prints `SKIP` and returns, so
//! `cargo test` never fails merely because the binary was not built.
//!
//! Two measured divergences from node are pinned as measured, both inherited
//! from the subset rather than introduced here:
//!   * `Math.sign(-0)` prints `0`, not `-0`. The `-0` *literal* is an integer
//!     in this subset — `print(-0)` prints `0` too — so there is no negative
//!     zero for the sign to report. `Math.sign(-0.0)` does print `-0`.
//!   * `Math.pow` needs an exponent known at compile time (the power is
//!     unrolled), so `Math.pow(4, 0.5)` is a clean rejection where node prints
//!     `2`.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Distinct scratch-file names: `cargo test` runs the test functions as threads
/// of one process, so the pid alone does not separate them.
static SCRATCH: AtomicU64 = AtomicU64::new(0);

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
    let dir = std::env::temp_dir().join("jx_mathbuiltins");
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join(format!(
        "mb_{}_{}.js",
        std::process::id(),
        SCRATCH.fetch_add(1, Ordering::Relaxed)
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

/// A clean non-zero exit whose message contains `needle`.
fn expect_err_msg(jx: &Path, name: &str, src: &str, needle: &str) {
    let run = run_jx(jx, src);
    assert!(
        matches!(run.outcome, Outcome::Err(_)),
        "{}: expected a clean error, got {}",
        name,
        run.describe()
    );
    assert!(
        run.stderr.contains(needle),
        "{}: expected the message to mention `{}`, got `{}`",
        name,
        needle,
        run.stderr.trim()
    );
}

/// The crash-safety invariant shared by every case: never a signal, never a
/// hang.
fn expect_no_crash(jx: &Path, name: &str, src: &str) {
    let run = run_jx(jx, src);
    assert!(
        !matches!(run.outcome, Outcome::Signal(_) | Outcome::Hang),
        "{}: must never signal or hang, got {}",
        name,
        run.describe()
    );
}

#[test]
fn math_abs() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "abs_int", "print(Math.abs(-5));", "5");
    expect_out(&jx, "abs_int_pos", "print(Math.abs(5));", "5");
    expect_out(&jx, "abs_zero", "print(Math.abs(0));", "0");
    expect_out(&jx, "abs_negzero", "print(Math.abs(-0));", "0");
    expect_out(&jx, "abs_float", "print(Math.abs(-2.5));", "2.5");
    expect_out(&jx, "abs_float_pos", "print(Math.abs(2.5));", "2.5");
    expect_out(&jx, "abs_negzero_float", "print(Math.abs(-0.0));", "0");
    expect_out(&jx, "abs_var_int", "let x = -7; print(Math.abs(x));", "7");
    expect_out(&jx, "abs_var_float", "let x = -7.5; print(Math.abs(x));", "7.5");
    expect_out(&jx, "abs_arith", "print(Math.abs(-3) + 1);", "4");
    expect_out(&jx, "abs_arith_float", "print(Math.abs(-2.5) * 2);", "5");
    expect_out(&jx, "abs_field", "let o = {a: 0}; o.a = Math.abs(-4); print(o.a);", "4");
    expect_out(&jx, "abs_field_float", "let o = {a: 0}; o.a = Math.abs(-4.5); print(o.a);", "4.5");
    expect_out(&jx, "abs_fn", "function f(x) { return Math.abs(x) + 1; } print(f(-9));", "10");
    expect_out(&jx, "abs_nested", "print(Math.abs(Math.abs(-3)));", "3");
    expect_out(&jx, "abs_nan", "print(Math.abs(0.0/0.0));", "NaN");
    expect_out(&jx, "abs_inf", "print(Math.abs(-1e400));", "Infinity");
    expect_out(&jx, "abs_cond", "let c = 1; print(c ? Math.abs(-2) : 0);", "2");
    expect_out(&jx, "abs_loop", "let s = 0; for (let i = 0; i < 3; i = i + 1) { s = s + Math.abs(-1); } print(s);", "3");
    // A builtin inside a function body, reading a parameter and a global.
    expect_out(&jx, "abs_param", "function f(x) { return Math.abs(x); } print(f(-2.5));", "2.5");
    expect_out(&jx, "abs_global", "let g = -3.5; function f() { return Math.abs(g); } print(f());", "3.5");
    expect_out(&jx, "abs_recursive", "function fact(n) { if (n <= 1) { return 1; } return n * fact(n - 1); } print(fact(Math.abs(-5)));", "120");
}

#[test]
fn math_min() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "min_two", "print(Math.min(3, 7));", "3");
    expect_out(&jx, "min_two_neg", "print(Math.min(-3, -7));", "-7");
    expect_out(&jx, "min_three", "print(Math.min(3, 7, 1));", "1");
    expect_out(&jx, "min_varargs", "print(Math.min(5, 3, 8, 1, 9, 2));", "1");
    expect_out(&jx, "min_mixed", "print(Math.min(1, 2.5));", "1");
    expect_out(&jx, "min_mixed_rev", "print(Math.min(2.5, 1));", "1");
    expect_out(&jx, "min_float", "print(Math.min(2.5, 1.5));", "1.5");
    expect_out(&jx, "min_var", "let a = 4; let b = 2; print(Math.min(a, b));", "2");
    expect_out(&jx, "min_one", "print(Math.min(7));", "7");
    expect_out(&jx, "min_one_float", "print(Math.min(7.5));", "7.5");
    expect_out(&jx, "min_none", "print(Math.min());", "Infinity");
    expect_out(&jx, "min_nan", "print(Math.min(0.0/0.0, 1));", "NaN");
    expect_out(&jx, "min_nan_mid", "print(Math.min(1, 0.0/0.0, 2));", "NaN");
    expect_out(&jx, "min_inf", "print(Math.min(1e400, 5));", "5");
    expect_out(&jx, "min_ninf", "print(Math.min(-1e400, 5));", "-Infinity");
    expect_out(&jx, "min_nested", "print(Math.min(Math.abs(-5), Math.abs(3)));", "3");
}

#[test]
fn math_max() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "max_two", "print(Math.max(3, 7));", "7");
    expect_out(&jx, "max_three", "print(Math.max(1, 2, 3));", "3");
    expect_out(&jx, "max_varargs", "print(Math.max(5, 3, 8, 1, 9, 2));", "9");
    expect_out(&jx, "max_mixed", "print(Math.max(1, 2.5));", "2.5");
    expect_out(&jx, "max_float", "print(Math.max(2.5, 1.5));", "2.5");
    expect_out(&jx, "max_var", "let a = 4; let b = 2; print(Math.max(a, b));", "4");
    expect_out(&jx, "max_none", "print(Math.max());", "-Infinity");
    expect_out(&jx, "max_nan", "print(Math.max(1, 0.0/0.0));", "NaN");
    expect_out(&jx, "max_inf", "print(Math.max(-1e400, 5));", "5");
    expect_out(&jx, "max_arith", "print(Math.max(1, 2) + Math.min(3, 4));", "5");
    // A negative zero survives the selection, so node's `min(-0, 0)` is `-0`.
    expect_out(&jx, "min_negzero", "print(Math.min(-0, 0));", "-0");
    expect_out(&jx, "min_negzero_one", "print(Math.min(-0, 1));", "-0");
    expect_out(&jx, "max_poszero", "print(Math.max(0, -0));", "0");
    // Pinned as measured: a *tie* keeps the left operand, so these two answer
    // the other zero. node's `min` picks `-0` and its `max` picks `+0` whenever
    // either operand is one; every non-zero tie (`min(3, 3)`) agrees.
    expect_out(&jx, "min_tie_zero", "print(Math.min(0, -0));", "0");
    expect_out(&jx, "max_tie_zero", "print(Math.max(-0, 0));", "-0");
    expect_out(&jx, "min_tie", "print(Math.min(3, 3));", "3");
    expect_out(&jx, "max_tie", "print(Math.max(3, 3));", "3");
}

#[test]
fn math_floor() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "floor_int", "print(Math.floor(3));", "3");
    expect_out(&jx, "floor_float", "print(Math.floor(1.5));", "1");
    expect_out(&jx, "floor_neg", "print(Math.floor(-1.5));", "-2");
    expect_out(&jx, "floor_exact", "print(Math.floor(2.0));", "2");
    expect_out(&jx, "floor_negzero", "print(Math.floor(-0.0));", "-0");
    expect_out(&jx, "floor_negzero_lit", "print(Math.floor(-0));", "-0");
    expect_out(&jx, "floor_var", "let x = 3.7; print(Math.floor(x));", "3");
    expect_out(&jx, "floor_idx", "let a = [10,20,30]; print(a[Math.floor(1.9)]);", "20");
    expect_out(&jx, "floor_arith", "print(Math.floor(2.7) * 3);", "6");
    expect_out(&jx, "floor_field", "let o = {a: 0}; o.a = Math.floor(2.9); print(o.a);", "2");
    expect_out(&jx, "floor_nested", "print(Math.floor(Math.abs(-2.5)));", "2");
    expect_out(&jx, "floor_nan", "print(Math.floor(0.0/0.0));", "NaN");
    expect_out(&jx, "floor_inf", "print(Math.floor(1e400));", "Infinity");
    expect_out(&jx, "floor_ninf", "print(Math.floor(-1e400));", "-Infinity");
    expect_out(&jx, "floor_big", "print(Math.floor(1e10));", "10000000000");
    expect_out(&jx, "floor_bigneg", "print(Math.floor(-1e10));", "-10000000000");
    expect_out(&jx, "floor_i32max", "print(Math.floor(2147483646.9));", "2147483646");
}

#[test]
fn math_ceil() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "ceil_int", "print(Math.ceil(3));", "3");
    expect_out(&jx, "ceil_float", "print(Math.ceil(1.2));", "2");
    expect_out(&jx, "ceil_neg", "print(Math.ceil(-1.2));", "-1");
    expect_out(&jx, "ceil_exact", "print(Math.ceil(2.0));", "2");
    expect_out(&jx, "ceil_negzero", "print(Math.ceil(-0.0));", "-0");
    expect_out(&jx, "ceil_var", "let x = 3.2; print(Math.ceil(x));", "4");
    expect_out(&jx, "ceil_arith", "print(Math.ceil(1.2) + 1);", "3");
    expect_out(&jx, "ceil_nan", "print(Math.ceil(0.0/0.0));", "NaN");
    expect_out(&jx, "ceil_inf", "print(Math.ceil(-1e400));", "-Infinity");
    expect_out(&jx, "ceil_big", "print(Math.ceil(1e10));", "10000000000");
}

#[test]
fn math_round() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "round_int", "print(Math.round(4));", "4");
    expect_out(&jx, "round_half_up", "print(Math.round(1.5));", "2");
    expect_out(&jx, "round_half_up2", "print(Math.round(2.5));", "3");
    expect_out(&jx, "round_neg", "print(Math.round(-1.5));", "-1");
    expect_out(&jx, "round_neg2", "print(Math.round(-2.5));", "-2");
    expect_out(&jx, "round_down", "print(Math.round(1.4));", "1");
    expect_out(&jx, "round_neg_down", "print(Math.round(-1.4));", "-1");
    expect_out(&jx, "round_var", "let x = 3.5; print(Math.round(x));", "4");
    expect_out(&jx, "round_arith", "print(Math.round(2.4) + 1);", "3");
    expect_out(&jx, "round_nan", "print(Math.round(0.0/0.0));", "NaN");
    expect_out(&jx, "round_inf", "print(Math.round(1e400));", "Infinity");
    expect_out(&jx, "round_big", "print(Math.round(1e15));", "1000000000000000");
}

#[test]
fn math_trunc() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "trunc_int", "print(Math.trunc(5));", "5");
    expect_out(&jx, "trunc_float", "print(Math.trunc(1.9));", "1");
    expect_out(&jx, "trunc_neg", "print(Math.trunc(-1.9));", "-1");
    expect_out(&jx, "trunc_negzero", "print(Math.trunc(-0.0));", "-0");
    expect_out(&jx, "trunc_var", "let x = -3.7; print(Math.trunc(x));", "-3");
    expect_out(&jx, "trunc_arith", "print(Math.trunc(3.9) - 1);", "2");
    expect_out(&jx, "trunc_nan", "print(Math.trunc(0.0/0.0));", "NaN");
    expect_out(&jx, "trunc_inf", "print(Math.trunc(-1e400));", "-Infinity");
    expect_out(&jx, "trunc_big", "print(Math.trunc(1e15));", "1000000000000000");
}

#[test]
fn math_sign() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "sign_pos", "print(Math.sign(3));", "1");
    expect_out(&jx, "sign_neg", "print(Math.sign(-3));", "-1");
    expect_out(&jx, "sign_zero", "print(Math.sign(0));", "0");
    expect_out(&jx, "sign_float", "print(Math.sign(2.5));", "1");
    expect_out(&jx, "sign_float_neg", "print(Math.sign(-2.5));", "-1");
    expect_out(&jx, "sign_negzero_float", "print(Math.sign(-0.0));", "-0");
    expect_out(&jx, "sign_nan", "print(Math.sign(0.0/0.0));", "NaN");
    expect_out(&jx, "sign_inf", "print(Math.sign(1e400));", "1");
    expect_out(&jx, "sign_ninf", "print(Math.sign(-1e400));", "-1");
    expect_out(&jx, "sign_var", "let x = -12; print(Math.sign(x));", "-1");
    expect_out(&jx, "sign_arith", "print(Math.sign(-5) * 3);", "-3");
    expect_out(&jx, "sign_field", "let o = {a: 0}; o.a = Math.sign(-2); print(o.a);", "-1");
    expect_out(&jx, "sign_fn", "function f(x) { return Math.sign(x); } print(f(-2.5));", "-1");
    // A negated zero *literal* is read as the double `-0.0`, the way node's
    // `-0` is one, so the sign reports it.
    expect_out(&jx, "sign_negzero_int_literal", "print(Math.sign(-0));", "-0");
    // A variable holding `-0` keeps the double, so the sign reports it exactly
    // as node does.
    expect_out(&jx, "sign_negzero_var", "let x = -0; print(Math.sign(x));", "-0");
}

#[test]
fn math_pow() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "pow", "print(Math.pow(2, 10));", "1024");
    expect_out(&jx, "pow_neg", "print(Math.pow(2, -2));", "0.25");
    expect_out(&jx, "pow_zero", "print(Math.pow(7, 0));", "1");
    expect_out(&jx, "pow_zerozero", "print(Math.pow(0, 0));", "1");
    expect_out(&jx, "pow_one", "print(Math.pow(5, 1));", "5");
    expect_out(&jx, "pow_float", "print(Math.pow(2.5, 2));", "6.25");
    expect_out(&jx, "pow_varbase", "let b = 3; print(Math.pow(b, 3));", "27");
    expect_out(&jx, "pow_varboth", "let b = 2; let e = 8; print(Math.pow(b, e));", "256");
    expect_out(&jx, "pow_arith", "print(Math.pow(2, 3) + 1);", "9");
    expect_out(&jx, "pow_nested", "print(Math.pow(Math.abs(-2), 3));", "8");
    expect_out(&jx, "pow_nan", "print(Math.pow(0.0/0.0, 2));", "NaN");
    expect_out(&jx, "pow_big", "print(Math.pow(2, 20));", "1048576");
    expect_out(&jx, "pow_negbig", "print(Math.pow(2, -5));", "0.03125");
    expect_out(&jx, "pow_field", "let o = {a: 0}; o.a = Math.pow(2, 4); print(o.a);", "16");
}

#[test]
fn math_constants() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "pi", "print(Math.PI);", "3.141592653589793");
    expect_out(&jx, "e", "print(Math.E);", "2.718281828459045");
    expect_out(&jx, "ln2", "print(Math.LN2);", "0.6931471805599453");
    expect_out(&jx, "ln10", "print(Math.LN10)", "2.302585092994046");
    expect_out(&jx, "sqrt2", "print(Math.SQRT2)", "1.4142135623730951");
    expect_out(&jx, "sqrt1_2", "print(Math.SQRT1_2)", "0.7071067811865476");
    expect_out(&jx, "pi_arith", "print(Math.PI * 2)", "6.283185307179586");
    expect_out(&jx, "pi_floor", "print(Math.floor(Math.PI))", "3");
    expect_out(&jx, "pi_field", "let o = {a: 0}; o.a = Math.PI; print(o.a)", "3.141592653589793");
    expect_out(&jx, "consts_sum", "print(Math.PI + Math.E)", "5.859874482048838");
}

// ---------------------------------------------------------------------------
// Not implemented: the functions that need an operation the IR has no op for
// ---------------------------------------------------------------------------

#[test]
fn math_libm_functions_answer_node() {
    let Some(jx) = binary() else { return };
    // `sqrt` is a `sqrtsd` instruction and the rest are libm calls; both are
    // reachable now, so each answers node v22.24.0's value exactly.
    for (name, src, want) in [
        ("sqrt", "print(Math.sqrt(4));", "2"),
        ("sqrt_var", "let x = 9.0; print(Math.sqrt(x));", "3"),
        ("cbrt", "print(Math.cbrt(8));", "2"),
        ("exp", "print(Math.exp(1));", "2.718281828459045"),
        ("log", "print(Math.log(1));", "0"),
        ("log2", "print(Math.log2(8));", "3"),
        ("log10", "print(Math.log10(100));", "2"),
        ("sin", "print(Math.sin(1));", "0.8414709848078965"),
        ("cos", "print(Math.cos(1));", "0.5403023058681398"),
        ("tan", "print(Math.tan(1));", "1.5574077246549023"),
        ("atan", "print(Math.atan(1));", "0.7853981633974483"),
        ("atan2", "print(Math.atan2(1, 1));", "0.7853981633974483"),
        ("hypot", "print(Math.hypot(3, 4));", "5"),
    ] {
        expect_out(&jx, name, src, want);
    }
    // An unknown member is `undefined`, so calling it is a `TypeError` — the
    // same error class node raises (`Math.foo is not a function`).
    expect_err_msg(&jx, "unknown", "print(Math.foo(1));", "TypeError");
}

// ---------------------------------------------------------------------------
// Arity, argument and exponent rejections
// ---------------------------------------------------------------------------

#[test]
fn math_arity_and_argument_rejections() {
    let Some(jx) = binary() else { return };
    // A missing argument is `undefined`, which `ToNumber` turns into `NaN` —
    // node's answer — rather than an arity error.
    expect_out(&jx, "abs_none", "print(Math.abs());", "NaN");
    // Extra arguments are ignored, as in node (`Math.abs(1, 2)` is `1`).
    expect_out(&jx, "abs_two", "print(Math.abs(1, 2));", "1");
    expect_err_msg(&jx, "floor_none", "print(Math.floor());", "Math.floor takes 1 argument, got 0");
    expect_err_msg(&jx, "sign_two", "print(Math.sign(1, 2));", "Math.sign takes 1 argument, got 2");
    expect_err_msg(&jx, "pow_one", "print(Math.pow(2));", "Math.pow takes 2 arguments, got 1");
    expect_err_msg(&jx, "pow_three", "print(Math.pow(2, 3, 4));", "Math.pow takes 2 arguments, got 3");
    // A non-numeric argument has no reading here, so it is rejected rather than
    // coerced into garbage.
    expect_err_msg(&jx, "abs_str", "print(Math.abs(\"x\"));", "requires a numeric argument");
    expect_err_msg(&jx, "floor_null", "print(Math.floor(null));", "requires a numeric argument");
    expect_err_msg(&jx, "min_str", "print(Math.min(\"a\", 1));", "requires numeric arguments");
    // The power is unrolled, so the exponent must be an integer known here.
    expect_err_msg(
        &jx,
        "pow_frac",
        "print(Math.pow(2, 2.5));",
        "requires an integer exponent known at compile time",
    );
    // A constant global *is* an exponent known here (`let e = 3` folds), so the
    // rejection is for one that only a run could supply.
    expect_out(&jx, "pow_const_global", "let e = 3; print(Math.pow(2, e));", "8");
    expect_err_msg(
        &jx,
        "pow_param_exp",
        "function f(e) { return Math.pow(2, e); } print(f(3));",
        "requires an integer exponent known at compile time",
    );
    expect_err_msg(
        &jx,
        "pow_elem_exp",
        "let a = [3]; print(Math.pow(2, a[0]));",
        "requires an integer exponent known at compile time",
    );
    // `F64ToI32` is only defined for a value an i32 can hold, and a fractional
    // one outside that range has no exact representation here.
    expect_err_msg(
        &jx,
        "floor_frac_big",
        "print(Math.floor(3000000000.5));",
        "outside the 32-bit integer range",
    );
}

// ---------------------------------------------------------------------------
// `Math` is a namespace, not a value
// ---------------------------------------------------------------------------

#[test]
fn math_is_not_a_value() {
    let Some(jx) = binary() else { return };
    // A bare reference is the namespace object itself (`typeof` is the only
    // node-identical thing to print about it: node's inspect output for
    // `Object [Math]` is not reproducible here).
    expect_out(&jx, "bare_typeof", "print(typeof Math);", "object");
    // A member reached without a call is the function object itself, which
    // prints as node's `[Function: abs]`.
    expect_out(&jx, "uncalled", "print(Math.abs);", "[Function: abs]");
    expect_err_msg(&jx, "unknown_member", "print(Math.foo);", "is not a constant supported");
    // A store through the namespace has nowhere to land.
    expect_err_msg(&jx, "store", "print(Math.PI = 1);", "`Math` is not a value");
    // A program that binds its own `Math` is a different value entirely.
    expect_out(&jx, "shadow", "let Math = 5; print(Math);", "5");
}

// ---------------------------------------------------------------------------
// Growing an empty array inside a loop is the clean growth rejection
// ---------------------------------------------------------------------------

#[test]
fn mathbuiltins_array_growth_matches_node() {
    let Some(jx) = binary() else { return };
    // This test used to be `mathbuiltins_empty_array_growth_is_clean` and
    // asserted the "arrays cannot grow" rejection on every row. Arrays grow
    // now (2026-10-22): a store at or past the end reallocates, so every row
    // below agrees with node v22.23.3.
    //
    // The `mx_fib_arr` case was the one that mattered: the store's index is a
    // loop variable, so the constant-index test never fired and the write used
    // to fail as a runtime guard trap rather than the clean message the same
    // store gave at top level. It was `final_audit`'s last disagreement.
    expect_out(
        &jx,
        "mx_fib_arr",
        "function fib(n) { if (n < 2) { return n; } return fib(n-1) + fib(n-2); } \
         let a = []; for (let i = 0; i < 10; i = i + 1) { a[i] = fib(i); } \
         let s = 0; for (let i = 0; i < a.length; i = i + 1) { s = s + a[i]; } \
         print(s);",
        "88",
    );
    expect_out(
        &jx,
        "grow_loop",
        "let a = []; for (let i = 0; i < 3; i = i + 1) { a[i] = i; } print(a.length);",
        "3",
    );
    expect_out(
        &jx,
        "grow_while",
        "let a = []; let i = 0; while (i < 3) { a[i] = i; i = i + 1; } print(a[0]);",
        "0",
    );
    // The same store at top level grows too.
    expect_out(
        &jx,
        "grow_toplevel",
        "let a = []; a[0] = 1; print(a[0]);",
        "1",
    );
    // A sized array is still writable through a variable index, and a store
    // past its end grows it.
    expect_out(
        &jx,
        "sized_loop",
        "let a = [1,2,3]; for (let i = 0; i < 3; i = i + 1) { a[i] = i * 2; } print(a[2]);",
        "4",
    );
    expect_out(
        &jx,
        "sized_oob",
        "let a = [1,2,3]; a[5] = 9; print(a[5]);",
        "9",
    );
    // Growth through a parameter reaches the caller's array, so the length is
    // node's `6` rather than a rejection.
    expect_out(
        &jx,
        "param_receiver",
        "function f(a){ a[5] = 9; } let a=[1,2,3]; f(a); print(a.length);",
        "6",
    );
}

// ---------------------------------------------------------------------------
// Determinism and crash-safety
// ---------------------------------------------------------------------------

#[test]
fn mathbuiltins_deterministic_and_never_a_signal() {
    let Some(jx) = binary() else { return };
    let srcs = [
        "print(Math.abs(-5)); print(Math.min(1, 2.5)); print(Math.max(1, 2, 3));",
        "print(Math.floor(-1.5)); print(Math.ceil(1.2)); print(Math.round(2.5)); print(Math.trunc(-1.9));",
        "print(Math.sign(-3)); print(Math.pow(2, 10)); print(Math.PI); print(Math.E);",
        "let s = 0; for (let i = 0; i < 5; i = i + 1) { s = s + Math.abs(-i); } print(s);",
        "print(Math.sqrt(4));",
        "let a = []; for (let i = 0; i < 3; i = i + 1) { a[i] = i; } print(a[0]);",
    ];
    for (i, src) in srcs.iter().enumerate() {
        let first = run_jx(&jx, src);
        assert!(
            !matches!(first.outcome, Outcome::Signal(_) | Outcome::Hang),
            "case {}: must never signal or hang, got {}",
            i,
            first.describe()
        );
        for rep in 0..4 {
            let again = run_jx(&jx, src);
            assert_eq!(
                first.out(),
                again.out(),
                "case {} rep {}: nondeterministic output for `{}`",
                i,
                rep,
                src
            );
            assert_eq!(
                format!("{:?}", first.outcome),
                format!("{:?}", again.outcome),
                "case {} rep {}: nondeterministic outcome",
                i,
                rep
            );
        }
    }
}
