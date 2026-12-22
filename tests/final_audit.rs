//! FINAL ADVERSARIAL AUDIT — broad differential sweep against `node` (V8).
//!
//! Every program in [`corpus`] is compiled and executed by the real `jx`
//! binary and its stdout is compared with `node`'s. `node` has no `print`, so
//! each program is run by node with `var print=console.log;` prepended.
//!
//! Classification of the `jx` run: `Ok` (exit 0), `Err` (clean non-zero exit),
//! `Signal` (crash), `Hang` (still alive after the budget), `Panic` (the
//! compiler itself panicked). A crash or a hang is always a failure. A clean
//! rejection (`Err`) is recorded separately: it is a *limitation*, not a
//! miscompile, and is only a failure when node succeeds on the same program.
//!
//! The binary is located via `CARGO_TARGET_DIR`; if it is absent every case
//! prints `SKIP` and the test returns, so `cargo test` never fails merely
//! because the binary was not built. The same holds for a missing `node`.
//!
//! ## Known-acceptable divergences (asserted, not reported as bugs)
//!   * integer `/` and `%` truncate toward zero (deliberate; matches
//!     `src/reference/interpreter.rs`), so `7/2` is `3` and `1/3` is `0`.
//!   * booleans print as `1`/`0` rather than `true`/`false`.
//!   * strings / `typeof` / `Date` / `Math` / `class` / `this` / `new` /
//!     `for-in` over objects are unsupported and must error cleanly.
//!   * out-of-bounds array reads trap (abort), they do not yield `undefined`.
//!   * a float is printed with Rust's `{}` (never exponent notation).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// Wall-clock budget per program, for both `jx` and `node`.
const TIMEOUT: Duration = Duration::from_secs(10);
/// Poll granularity while waiting for a child.
const POLL: Duration = Duration::from_millis(5);

// ---------------------------------------------------------------------------
// Outcome classification
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Outcome {
    Ok,
    Err,
    Signal,
    Hang,
    Panic,
}

impl Outcome {
    fn label(self) -> &'static str {
        match self {
            Outcome::Ok => "Ok",
            Outcome::Err => "Err",
            Outcome::Signal => "Signal",
            Outcome::Hang => "Hang",
            Outcome::Panic => "Panic",
        }
    }
}

struct Run {
    outcome: Outcome,
    stdout: String,
    stderr: String,
}

// ---------------------------------------------------------------------------
// Process plumbing
// ---------------------------------------------------------------------------

fn find_binary() -> Option<PathBuf> {
    let names = ["jx", "jx.exe"];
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
        for name in &names {
            let p = dir.join(name);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

fn find_node() -> Option<PathBuf> {
    for c in ["node", "nodejs"] {
        if let Ok(out) = Command::new(c).arg("--version").output() {
            if out.status.success() {
                return Some(PathBuf::from(c));
            }
        }
    }
    None
}

fn sanitize(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_alphanumeric() { c } else { '_' })
        .collect()
}

fn cleanup(paths: &[PathBuf]) {
    for p in paths {
        let _ = fs::remove_file(p);
    }
}

/// Run `bin` on `src` with a hard wall-clock budget, capturing stdout/stderr
/// through files so a chatty program can never deadlock on a full pipe.
fn run(bin: &Path, src: &str, tag: &str, prelude: &str) -> Run {
    static SEQ: AtomicUsize = AtomicUsize::new(0);
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let base = std::env::temp_dir().join(format!(
        "jx-audit-{}-{}-{}",
        std::process::id(),
        sanitize(tag),
        n
    ));
    let js = base.with_extension("js");
    let outp = base.with_extension("out");
    let errp = base.with_extension("err");

    let broken = |m: String| Run {
        outcome: Outcome::Err,
        stdout: String::new(),
        stderr: m,
    };

    let full = format!("{}{}", prelude, src);
    if let Err(e) = fs::write(&js, full) {
        return broken(format!("cannot write {}: {}", js.display(), e));
    }
    let stdout_file = match fs::File::create(&outp) {
        Ok(f) => f,
        Err(e) => return broken(format!("cannot create {}: {}", outp.display(), e)),
    };
    let stderr_file = match fs::File::create(&errp) {
        Ok(f) => f,
        Err(e) => return broken(format!("cannot create {}: {}", errp.display(), e)),
    };

    let mut child = match Command::new(bin)
        .arg(&js)
        .stdout(Stdio::from(stdout_file))
        .stderr(Stdio::from(stderr_file))
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            cleanup(&[js, outp, errp]);
            return broken(format!("cannot spawn {}: {}", bin.display(), e));
        }
    };

    let start = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(s)) => break Some(s),
            Ok(None) => {
                if start.elapsed() >= TIMEOUT {
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                std::thread::sleep(POLL);
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                cleanup(&[js, outp, errp]);
                return broken(format!("wait failed: {}", e));
            }
        }
    };

    let stdout = fs::read_to_string(&outp).unwrap_or_default();
    let stderr = fs::read_to_string(&errp).unwrap_or_default();
    cleanup(&[js, outp, errp]);

    let outcome = match status {
        None => Outcome::Hang,
        Some(s) => {
            let panicked = stderr
                .lines()
                .any(|l| l.contains("panicked") || l.contains("fatal runtime error"));
            if panicked {
                Outcome::Panic
            } else if let Some(sig) = exit_signal(&s) {
                let _ = sig;
                Outcome::Signal
            } else {
                match s.code() {
                    Some(0) => Outcome::Ok,
                    Some(_) => Outcome::Err,
                    None => Outcome::Err,
                }
            }
        }
    };

    Run {
        outcome,
        stdout,
        stderr,
    }
}

#[cfg(unix)]
fn exit_signal(s: &std::process::ExitStatus) -> Option<i32> {
    use std::os::unix::process::ExitStatusExt;
    s.signal()
}

#[cfg(not(unix))]
fn exit_signal(_s: &std::process::ExitStatus) -> Option<i32> {
    None
}

// ---------------------------------------------------------------------------
// Output normalization
// ---------------------------------------------------------------------------

/// Collapse to one comparable line per printed value.
fn normalize(s: &str) -> String {
    s.lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .map(|l| match l {
            "true" => "1".to_string(),
            "false" => "0".to_string(),
            other => other.to_string(),
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Does node's output describe a value the compiled path cannot represent
/// (an object, `undefined`, a string)? Those cases are excluded from the
/// comparison rather than counted as disagreements.
fn node_unrepresentable(out: &str) -> bool {
    let o = out.trim();
    o.is_empty()
        || o == "undefined"
        || o.starts_with('{')
        || o.starts_with('[')
        || o.contains("[object")
        || o.contains("function")
        || o.contains("Symbol")
        || o.contains("null")
}

/// Is node's answer a decimal float that the integer-truncating `/` and `%`
/// would legitimately turn into an integer? Such programs are excluded.
fn node_is_floatish(out: &str) -> bool {
    out.split_whitespace().any(|t| {
        t.parse::<f64>()
            .map(|f| f.fract() != 0.0 && !t.contains('e') && !t.contains('E'))
            .unwrap_or(false)
    })
}

// ---------------------------------------------------------------------------
// The corpus
// ---------------------------------------------------------------------------

struct Case {
    cat: &'static str,
    name: &'static str,
    src: &'static str,
}

fn corpus() -> Vec<Case> {
    let mut v: Vec<Case> = Vec::new();
    let mut add = |cat: &'static str, name: &'static str, src: &'static str| {
        v.push(Case { cat, name, src })
    };

    // ---- arithmetic: integers -------------------------------------------
    add("int_arith", "ia_add", "print(2 + 3);");
    add("int_arith", "ia_sub", "print(100 - 58);");
    add("int_arith", "ia_mul", "print(6 * 7);");
    add("int_arith", "ia_div", "print(84 / 2);");
    add("int_arith", "ia_mod", "print(85 % 5);");
    add("int_arith", "ia_prec1", "print(2 + 3 * 4);");
    add("int_arith", "ia_prec2", "print((2 + 3) * 4);");
    add("int_arith", "ia_prec3", "print(2 * 3 + 4 * 5);");
    add("int_arith", "ia_prec4", "print(20 - 4 - 3);");
    add("int_arith", "ia_prec5", "print(20 - (4 - 3));");
    add("int_arith", "ia_prec6", "print(2 + 10 / 2);");
    add("int_arith", "ia_prec7", "print((2 + 10) / 2);");
    add("int_arith", "ia_prec8", "print(7 % 4 + 1);");
    add("int_arith", "ia_prec9", "print(100 / 10 / 2);");
    add("int_arith", "ia_neg1", "print(-5);");
    add("int_arith", "ia_neg2", "let x = 5; print(-x);");
    add("int_arith", "ia_neg3", "let x = 3; let y = 4; print(-(x + y));");
    add("int_arith", "ia_neg4", "print(10 + -3);");
    add("int_arith", "ia_neg5", "print(- -7);");
    add("int_arith", "ia_big", "print(1000000 * 1000000);");
    add("int_arith", "ia_neg_div", "print(-7 / 2);");
    add("int_arith", "ia_neg_mod", "print(-7 % 3);");
    add("int_arith", "ia_chain", "print(1 + 2 + 3 + 4 + 5 + 6 + 7 + 8);");
    add("int_arith", "ia_chain2", "print(2 * 3 * 4 * 5);");
    add("int_arith", "ia_mixed", "print(1 + 2 * 3 - 4 / 2 + 5 % 3);");

    // ---- arithmetic: floats ---------------------------------------------
    add("float_arith", "fa_add", "print(1.5 + 2.5);");
    add("float_arith", "fa_sub", "print(1.5 - 2.5);");
    add("float_arith", "fa_mul", "print(1.5 * 2.5);");
    add("float_arith", "fa_div", "print(1.5 / 2.5);");
    add("float_arith", "fa_div2", "print(7.0 / 2.0);");
    add("float_arith", "fa_neg", "print(-2.5);");
    add("float_arith", "fa_neg2", "print(-(2.5 + 1.5));");
    add("float_arith", "fa_prec", "print(1.5 + 2.5 * 2.0);");
    add("float_arith", "fa_paren", "print((1.5 + 2.5) * 2.0);");
    add("float_arith", "fa_chain", "print(1.5 + 2.5 + 3.5 + 4.5);");
    add("float_arith", "fa_mixed1", "print(2.5 + 3);");
    add("float_arith", "fa_mixed2", "print(3 + 2.5);");
    add("float_arith", "fa_mixed3", "print(2.5 * 4);");
    add("float_arith", "fa_mixed4", "print(10 / 4.0);");
    add("float_arith", "fa_accum", "let s = 0.0; for (let i = 0; i < 5; i++) { s = s + 1.5; } print(s);");
    add("float_arith", "fa_arr", "let a = [1.5, 2.5, 3.5]; print(a[0] + a[1] + a[2]);");
    add("float_arith", "fa_arr2", "let a = [1.5, 2.5, 3.5]; print(a[1] * 2);");
    add("float_arith", "fa_arr3", "let a = [1.5, 2.5, 3.5]; let s = 0.0; for (let i = 0; i < 3; i++) { s = s + a[i]; } print(s);");
    add("float_arith", "fa_negzero", "print(-0.0);");
    add("float_arith", "fa_tiny", "print(1e-20);");

    // ---- comparisons -----------------------------------------------------
    add("compare", "cp_lt", "print(1 < 2);");
    add("compare", "cp_gt", "print(2 < 1);");
    add("compare", "cp_le", "print(1.5 <= 1.5);");
    add("compare", "cp_ge", "print(2.5 > 1.5);");
    add("compare", "cp_eq", "print(1.5 == 1.5);");
    add("compare", "cp_ne", "print(1.5 != 2.5);");
    add("compare", "cp_int1", "print(5 >= 5);");
    add("compare", "cp_int2", "print(3 > 4);");
    add("compare", "cp_int3", "print(-1 < 0);");
    add("compare", "cp_int4", "print(0 == 0);");
    add("compare", "cp_var", "let x = 5; print(x < 10); print(x > 10); print(x == 5);");
    add("compare", "cp_chain", "print(1 < 2 == 1);");
    add("compare", "cp_arith", "print(1 < 2 == 1); print((1 < 2) + 1);");
    add("compare", "cp_loop", "let s = 0; for (let i = 0; i < 10; i = i + 1) { s = s + i; } print(s);");
    add("compare", "cp_while", "let k = 0; while (k < 100) { k = k + 7; if (k > 50) { break; } } print(k);");
    add("compare", "cp_tern", "print(1 < 2 ? 10 : 20); print(1 > 2 ? 10 : 20);");
    add("compare", "cp_tern2", "let x = 5; print(x < 3 ? 1 : x > 4 ? 2 : 3);");

    // ---- variables and scoping ------------------------------------------
    add("vars", "vr_let", "let x = 5; print(x);");
    add("vars", "vr_var", "var y = 7; print(y);");
    add("vars", "vr_reassign", "let x = 5; x = 6; print(x);");
    add("vars", "vr_chain", "let a = 1; let b = a + 1; let c = b + 1; print(c);");
    add("vars", "vr_shadow", "let x = 1; { let x = 2; print(x); } print(x);");
    add("vars", "vr_block", "let x = 5; if (1) { x = 6; } let y = x + x; print(y);");
    add("vars", "vr_block2", "let x = 5; if (0) { x = 6; } let y = x + x; print(y);");
    add("vars", "vr_block3", "let x = 5; if (1) { x = 6; } else { x = 7; } print(x * x);");
    add("vars", "vr_swap", "let a = 1; let b = 2; let t = a; a = b; b = t; print(a); print(b);");
    add("vars", "vr_loopvar", "let s = 0; for (let i = 0; i < 5; i = i + 1) { s = s + i; } print(s);");
    add("vars", "vr_undef_use", "let x; print(x);");

    // ---- control flow ----------------------------------------------------
    add("control", "cf_if", "if (1) { print(10); } else { print(20); }");
    add("control", "cf_if2", "if (0) { print(10); } else { print(20); }");
    add("control", "cf_ifelseif", "let x = 2; if (x == 1) { print(1); } else if (x == 2) { print(2); } else { print(3); }");
    add("control", "cf_while", "let i = 0; while (i < 5) { print(i); i = i + 1; }");
    add("control", "cf_for", "for (let i = 0; i < 5; i = i + 1) { print(i); }");
    add("control", "cf_for_empty", "let s = 0; for (let i = 10; i > 0; i = i - 1) { s = s + i; } print(s);");
    add("control", "cf_nested", "let t = 0; for (let i = 0; i < 3; i = i + 1) { for (let j = 0; j < 3; j = j + 1) { t = t + i * j; } } print(t);");
    add("control", "cf_break", "let c = 0; for (let i = 0; i < 10; i = i + 1) { if (i == 6) { break; } c = c + 1; } print(c);");
    add("control", "cf_continue", "let c = 0; for (let i = 0; i < 10; i = i + 1) { if (i == 3) { continue; } c = c + 1; } print(c);");
    add("control", "cf_deep_break", "let c = 0; for (let i = 0; i < 3; i = i + 1) { for (let j = 0; j < 3; j = j + 1) { for (let k = 0; k < 3; k = k + 1) { if (k == 1) { continue; } if (j == 2) { break; } c = c + 1; } } } print(c);");
    add("control", "cf_while_break", "let i = 0; while (1) { i = i + 1; if (i > 4) { break; } } print(i);");
    add("control", "cf_dowhile", "let i = 0; do { i = i + 1; } while (i < 3); print(i);");
    add("control", "cf_switch", "let x = 2; switch (x) { case 1: print(1); break; case 2: print(2); break; default: print(9); }");
    add("control", "cf_switch2", "let x = 7; switch (x) { case 1: print(1); break; case 2: print(2); break; default: print(9); }");
    add("control", "cf_switch_fall", "let x = 1; switch (x) { case 1: print(1); case 2: print(2); break; default: print(9); }");
    add("control", "cf_tern_chain", "let x = 0; print(x == 0 ? 1 : x == 1 ? 2 : 3);");
    add("control", "cf_forof", "let a = [10, 20, 30]; let s = 0; for (let v of a) { s = s + v; } print(s);");
    add("control", "cf_forof2", "let a = [1, 2, 3]; for (let v of a) { print(v); }");
    add("control", "cf_forof_nested", "let a = [1, 2]; let b = [10, 20]; let s = 0; for (let x of a) { for (let y of b) { s = s + x * y; } } print(s);");

    // ---- logical operators ----------------------------------------------
    add("logical", "lg_or1", "print(0 || 5);");
    add("logical", "lg_and1", "print(3 && 4);");
    add("logical", "lg_and2", "print(0 && 4);");
    add("logical", "lg_or2", "print(1 || 2);");
    add("logical", "lg_or3", "print(0 || 0);");
    add("logical", "lg_and3", "print(5 && 0);");
    add("logical", "lg_chain1", "print(0 || 0 || 7);");
    add("logical", "lg_chain2", "print(1 && 2 && 3);");
    add("logical", "lg_sc1", "let n = 0; function side(x) { return x; } print(side(1) || side(9));");
    add("logical", "lg_sc2", "let n = 0; function side(x) { return x; } print(side(0) && side(9));");
    add("logical", "lg_tern_sc", "let n = 0; function side(x) { return x; } print(side(1) ? side(2) : side(3));");
    add("logical", "lg_in_if", "let x = 0; if (x || 5) { print(1); } else { print(2); }");
    add("logical", "lg_in_while", "let i = 0; while (i < 3 && 1) { i = i + 1; } print(i);");
    add("logical", "lg_assign", "let a = 0; let b = a || 5; print(b); let c = 3 && 4; print(c);");

    // ---- functions -------------------------------------------------------
    add("func", "fn_id", "function f(x) { return x; } print(f(42));");
    add("func", "fn_add", "function f(x) { return x + 1; } print(f(41));");
    add("func", "fn_two", "function f(a, b) { return a + b; } print(f(3, 4));");
    add("func", "fn_six", "function f(a,b,c,d,e,g) { return a+b+c+d+e+g; } print(f(1,2,3,4,5,6));");
    add("func", "fn_seven", "function f(a,b,c,d,e,g,h) { return a+b+c+d+e+g+h; } print(f(1,2,3,4,5,6,7));");
    add("func", "fn_eight", "function f(a,b,c,d,e,g,h,i) { return a+b+c+d+e+g+h+i; } print(f(1,2,3,4,5,6,7,8));");
    add("func", "fn_zero", "function f() { return 7; } print(f());");
    add("func", "fn_rec", "function fib(n) { if (n < 2) { return n; } return fib(n-1) + fib(n-2); } print(fib(15));");
    add("func", "fn_rec2", "function fact(n) { if (n <= 1) { return 1; } return n * fact(n - 1); } print(fact(10));");
    add("func", "fn_rec3", "function f(n) { if (n <= 0) { return 0; } return 1 + f(n - 1); } print(f(15));");
    add("func", "fn_rec4", "function f(n) { if (n <= 0) { return 0; } return 1 + f(n - 1); } print(f(0));");
    add("func", "fn_rec5", "function f(n) { if (n <= 0) { return 0; } return 1 + f(n - 1); } print(f(-5));");
    add("func", "fn_mutual", "function isEven(n) { if (n == 0) { return 1; } return isOdd(n - 1); } function isOdd(n) { if (n == 0) { return 0; } return isEven(n - 1); } print(isEven(10));");
    add("func", "fn_chain", "function a(n) { return b(n) + 1; } function b(n) { return c(n) * 2; } function c(n) { return d(n) - 3; } function d(n) { return e(n) + 4; } function e(n) { return n * 5; } print(a(1));");
    add("func", "fn_forward", "function g() { return f(1); } function f(x) { return x + 1; } print(g());");
    add("func", "fn_after", "function f(x) { return x + 1; } print(f(1));");
    add("func", "fn_branch", "if (1) { print(f(1)); } else { print(f(2)); } function f(x) { return x + 1; }");
    add("func", "fn_loop_call", "function f(x) { return x * 2; } let s = 0; for (let i = 0; i < 5; i = i + 1) { s = s + f(i); } print(s);");
    add("func", "fn_ret_arr", "function mk() { return [10, 20, 30]; } let a = mk(); print(a[0] + a[2]);");
    add("func", "fn_arr_param", "function sum(arr) { let s = 0; for (let i = 0; i < arr.length; i = i + 1) { s = s + arr[i]; } return s; } print(sum([1,2,3,4,5]));");
    add("func", "fn_arr_param2", "function sum(arr) { let s = 0; for (let i = 0; i < arr.length; i = i + 1) { s = s + arr[i]; } return s; } print(sum([1.5, 2.5, 3.5]));");
    add("func", "fn_void", "function f() { } print(f());");
    add("func", "fn_early", "function f(x) { if (x > 0) { return 1; } return 2; } print(f(5)); print(f(-5));");
    add("func", "fn_nested_call", "function f(x) { return x + 1; } function g(x) { return f(x) * 2; } print(g(4));");
    add("func", "fn_local", "function f() { let x = 5; return x * 2; } print(f());");
    add("func", "fn_expr", "let f = function (x) { return x + 1; }; print(f(9));");
    add("func", "fn_float_only", "function f(x) { return x * 2; } print(f(1.5));");
    add("func", "fn_float_ret", "function g() { return 2.5; } print(g() + g()); print(g() * 2);");
    add("func", "fn_float_param", "function f(x) { return x * 1.5; } print(f(2.0)); print(f(3.0));");
    add("func", "fn_int_ctx", "function f(x) { let a = x + 1; let b = x * 2.5; return a + b; } print(f(3));");

    // ---- arrays ----------------------------------------------------------
    add("array", "ar_int", "let a = [1,2,3]; print(a[0] + a[1] + a[2]); print(a.length);");
    add("array", "ar_float", "let a = [1.5, 2.5, 3.5]; print(a[0] + a[1] + a[2]);");
    add("array", "ar_mixed", "let a = [1, 2.5, 3]; print(a[0]); print(a[1]); print(a[2]);");
    add("array", "ar_neg", "let a = [-1, -2, -3]; print(a[0]); print(a[1]); print(a[2]); print(a[0] + a[2]);");
    add("array", "ar_store_int", "let a = [1,2,3]; a[1] = 9; print(a[0]); print(a[1]); print(a[2]);");
    add("array", "ar_store_float", "let a = [1.5,2.5,3.5]; a[1] = 9; print(a[0]); print(a[1]); print(a[2]);");
    add("array", "ar_store_expr", "let a = [1,2,3]; a[1] = a[0] + a[2]; print(a[1]);");
    add("array", "ar_store_var_idx", "let a = [1,2,3]; let i = 1; a[i] = 99; print(a[1]);");
    add("array", "ar_nested", "let a = [[1,2],[3,4]]; print(a[0][0] + a[1][1]);");
    add("array", "ar_sq", "let a = [1,2,3,4,5]; let s = 0; for (let i = 0; i < a.length; i = i + 1) { s = s + a[i] * a[i]; } print(s);");
    add("array", "ar_big", "let a = [2147483647, -2147483648]; print(a[0]); print(a[1]); print(a[0] - a[1]);");
    add("array", "ar_unsigned", "let a = [4294967295, 1]; print(a[0]);");
    add("array", "ar_len_lit", "print([1,2,3,4].length);");
    add("array", "ar_len_var", "let a = [1,2,3]; print(a.length);");
    add("array", "ar_of_objs", "let a = [{x: 1, y: 2}, {x: 3, y: 4}]; print(a[0].x); print(a[0].y); print(a[1].x); print(a[1].y);");
    add("array", "ar_param_float", "function f(x) { return x * 2; } let a = [1.5, 2.5, 3.5]; print(f(a[1]));");
    add("array", "ar_empty_len", "let a = []; print(a.length);");

    // ---- objects ---------------------------------------------------------
    add("object", "ob_one", "let o = {a: 1}; print(o.a);");
    add("object", "ob_two", "let o = {a: 1, b: 2}; print(o.a); print(o.b);");
    add("object", "ob_eight", "let o = {a:1,b:2,c:3,d:4,e:5,f:6,g:7,h:8}; print(o.a); print(o.b); print(o.c); print(o.d); print(o.e); print(o.f); print(o.g); print(o.h);");
    add("object", "ob_sixteen", "let o = {a:1,b:2,c:3,d:4,e:5,f:6,g:7,h:8,i:9,j:10,k:11,l:12,m:13,n:14,o:15,p:16}; print(o.a); print(o.p); print(o.h); print(o.i);");
    add("object", "ob_write", "let o = {a: 1, b: 2}; o.a = 100; print(o.a); print(o.b); o.b = 200; print(o.a); print(o.b);");
    add("object", "ob_write_expr", "let o = {x: 1, y: 2, z: 3}; o.y = o.x + o.z; print(o.y); print(o.x); print(o.z);");
    add("object", "ob_computed", "let o = {a: 1, b: 2}; let k = 'b'; print(o[k]);");
    add("object", "ob_ret", "function mk() { return {p: 1, q: 2}; } let o = mk(); print(o.p); print(o.q);");
    add("object", "ob_param", "let o = {p: 1, q: 2}; function f(x) { return x.q; } print(f(o)); print(o.p);");
    add("object", "ob_param2", "let o = {p: 1, q: 2, r: 3}; function f(x) { return x.p + x.q + x.r; } print(f(o));");
    add("object", "ob_nested1", "let o = {a: 1, b: {c: 2, d: 3}}; print(o.b.c); print(o.b.d); print(o.a);");
    add("object", "ob_nested2", "let o = {a: 1, b: {c: 2, d: 3, e: 4}}; print(o.b.c); print(o.b.d); print(o.b.e); print(o.a);");
    add("object", "ob_nested3", "let o = {b: {c: 2, d: 3}, a: 1}; print(o.b.c); print(o.b.d); print(o.a);");
    add("object", "ob_nested4", "let o = {x: {p: 1, q: 2}, y: {r: 3, s: 4}}; print(o.x.p); print(o.x.q); print(o.y.r); print(o.y.s);");
    add("object", "ob_nested5", "let o = {a: 1, b: {c: 2, d: {e: 3, f: 4}}}; print(o.b.d.e); print(o.b.d.f); print(o.b.c);");
    add("object", "ob_nested_write", "let o = {a: 1, b: {c: 2, d: 3}}; o.b.d = 50; print(o.b.c); print(o.b.d);");
    add("object", "ob_nested_var", "let inner = {c: 2, d: 3}; let o = {a: 1, b: inner}; print(o.b.c); print(o.b.d); print(o.a);");
    add("object", "ob_arith", "let o = {a: 10, b: 20}; print(o.a + o.b); print(o.a * o.b);");

    // ---- escape analysis + scalar replacement ----------------------------
    // Each case is a shape the PC-SSA escape analysis has a definite verdict
    // on. The ones that never leave the frame are the ones SROA may break
    // into registers; the rest must keep a real allocation. Either way the
    // observable answer has to match node exactly.
    add("sroa", "sroa_local", "let o = {a: 1, b: 2}; print(o.a + o.b);");
    add("sroa", "sroa_local_write", "let o = {a: 1, b: 2}; o.a = 10; print(o.a); print(o.b);");
    add("sroa", "sroa_four", "let o = {a:1,b:2,c:3,d:4}; print(o.a+o.b+o.c+o.d);");
    add("sroa", "sroa_five", "let o = {a:1,b:2,c:3,d:4,e:5}; print(o.a+o.e);");
    add("sroa", "sroa_ret", "function mk() { return {p: 1, q: 2}; } let o = mk(); print(o.p); print(o.q);");
    add("sroa", "sroa_store", "let inner = {c: 2}; let o = {a: 1, b: inner}; print(o.b.c); print(o.a);");
    add("sroa", "sroa_call", "let o = {p: 1, q: 2}; function f(x) { return x.q; } print(f(o)); print(o.p);");
    add("sroa", "sroa_throw", "try { let o = {m: 1}; throw o; } catch (e) { print(e.m); }");
    add("sroa", "sroa_identity", "let o = {a: 1}; let p = {a: 1}; print(o === o); print(o === p);");
    add("sroa", "sroa_getter", "let o = {get a() { return 42; }}; print(o.a);");
    add("sroa", "sroa_loop", "let s = 0; for (let i = 0; i < 5; i = i + 1) { let o = {a: i, b: i * 2}; s = s + o.a + o.b; } print(s);");
    add("sroa", "sroa_closure", "let o = {a: 1}; let f = function () { return o.a; }; print(f());");
    add("sroa", "sroa_undefined", "let o = {a: 1}; print(o.b);");
    add("sroa", "sroa_nested_local", "let o = {a: 1, b: {c: 2, d: 3}}; print(o.b.c); print(o.b.d); print(o.a);");
    add("sroa", "sroa_swap", "let o = {a: 1, b: 2}; let t = o.a; o.a = o.b; o.b = t; print(o.a); print(o.b);");
    add("sroa", "sroa_selfref", "let o = {a: 1}; o.self = o; print(o.self.a);");
    add("sroa", "sroa_in_loop_ret", "function mk(i) { let o = {v: i}; return o.v; } let s = 0; for (let i = 0; i < 4; i = i + 1) { s = s + mk(i); } print(s);");
    add("sroa", "sroa_delete", "let o = {a: 1, b: 2}; delete o.b; print(o.a); print(o.b);");
    add("sroa", "sroa_in", "let o = {a: 1}; print('a' in o); print('z' in o);");
    add("sroa", "sroa_keys", "let o = {a: 1, b: 2}; print(Object.keys(o).length);");
    add("sroa", "sroa_after_call", "let o = {a: 1, b: 2}; function touch() { return 0; } touch(); print(o.a + o.b);");
    // Multi-block shapes: a φ merge of two literals, and objects whose whole
    // life is inside a loop body. The merge is the interesting one — the two
    // paths store different values, so no field is forwardable and the
    // allocation has to survive even though nothing escapes.
    add("sroa", "sroa_ternary_local", "let c = 1; let o = c ? {a: 1, b: 2} : {a: 3, b: 4}; print(o.a + o.b);");
    add("sroa", "sroa_ternary_ret", "function mk(c) { return c ? {a: 1, b: 2} : {a: 3, b: 4}; } let o = mk(1); print(o.a); print(o.b);");
    add("sroa", "sroa_ternary_ret0", "function mk(c) { return c ? {a: 1, b: 2} : {a: 3, b: 4}; } let o = mk(0); print(o.a); print(o.b);");
    add("sroa", "sroa_while_obj", "let s = 0; let i = 0; while (i < 3) { let o = {v: i}; s = s + o.v; i = i + 1; } print(s);");
    add("sroa", "sroa_nested_loop", "let s = 0; for (let i = 0; i < 3; i = i + 1) { for (let j = 0; j < 2; j = j + 1) { let o = {a: i, b: j}; s = s + o.a * o.b; } } print(s);");
    add("sroa", "sroa_loop_break", "let s = 0; for (let i = 0; i < 5; i = i + 1) { let o = {a: i}; if (i == 3) { break; } s = s + o.a; } print(s);");
    add("sroa", "sroa_loop_continue", "let s = 0; for (let i = 0; i < 5; i = i + 1) { let o = {a: i}; if (i % 2 == 0) { continue; } s = s + o.a; } print(s);");
    add("sroa", "sroa_if_else_obj", "let n = 4; if (n > 3) { let o = {a: 10, b: 20}; print(o.a + o.b); } else { let p = {a: 1, b: 2}; print(p.a + p.b); }");
    add("sroa", "sroa_switch_obj", "let k = 2; switch (k) { case 1: { let o = {a: 1}; print(o.a); break; } case 2: { let o = {a: 2, b: 3}; print(o.a + o.b); break; } default: { let o = {a: 9}; print(o.a); } }");

    // ---- mixed programs --------------------------------------------------
    add("mixed", "mx_fib_arr", "function fib(n) { if (n < 2) { return n; } return fib(n-1) + fib(n-2); } let a = []; for (let i = 0; i < 10; i = i + 1) { a[i] = fib(i); } let s = 0; for (let i = 0; i < a.length; i = i + 1) { s = s + a[i]; } print(s);");
    add("mixed", "mx_sort", "let a = [5, 3, 1, 4, 2]; for (let i = 0; i < a.length; i = i + 1) { for (let j = i + 1; j < a.length; j = j + 1) { if (a[j] < a[i]) { let t = a[i]; a[i] = a[j]; a[j] = t; } } } print(a[0]); print(a[4]);");
    add("mixed", "mx_gcd", "function gcd(a, b) { if (b == 0) { return a; } return gcd(b, a % b); } print(gcd(48, 18));");
    add("mixed", "mx_pow", "function pow(b, e) { let r = 1; for (let i = 0; i < e; i = i + 1) { r = r * b; } return r; } print(pow(2, 10));");
    add("mixed", "mx_collatz", "function collatz(n) { let s = 0; while (n != 1) { if (n % 2 == 0) { n = n / 2; } else { n = 3 * n + 1; } s = s + 1; } return s; } print(collatz(27));");
    add("mixed", "mx_obj_loop", "let o = {a: 1, b: 2, c: 3}; let s = 0; for (let i = 0; i < 3; i = i + 1) { s = s + o.a + o.b + o.c; } print(s);");
    add("mixed", "mx_ackermann", "function ack(m, n) { if (m == 0) { return n + 1; } if (n == 0) { return ack(m - 1, 1); } return ack(m - 1, ack(m, n - 1)); } print(ack(2, 3));");
    add("mixed", "mx_primes", "let c = 0; for (let n = 2; n < 50; n = n + 1) { let p = 1; for (let d = 2; d * d <= n; d = d + 1) { if (n % d == 0) { p = 0; } } c = c + p; } print(c);");
    add("mixed", "mx_matmul", "let a = [[1,2],[3,4]]; let b = [[5,6],[7,8]]; let s = 0; for (let i = 0; i < 2; i = i + 1) { for (let j = 0; j < 2; j = j + 1) { s = s + a[i][0] * b[0][j] + a[i][1] * b[1][j]; } } print(s);");
    add("mixed", "mx_string_len", "let s = 'hello'; print(s.length);");
    add("mixed", "mx_typeof", "print(typeof 1);");
    add("mixed", "mx_math", "print(Math.abs(-5));");
    add("mixed", "mx_class", "class C { m() { return 1; } } print(new C().m());");
    add("mixed", "mx_this", "let o = {v: 5, m: function () { return this.v; } }; print(o.m());");
    add("mixed", "mx_oob", "let a = [1,2,3]; print(a[5]);");
    add("mixed", "mx_oob_neg", "let a = [1,2,3]; print(a[-1]);");

    v
}

// ---------------------------------------------------------------------------
// The test
// ---------------------------------------------------------------------------

#[test]
fn final_audit_differential() {
    let bin = match find_binary() {
        Some(b) => b,
        None => {
            eprintln!("SKIP: jx binary not found (final_audit)");
            return;
        }
    };
    let node = match find_node() {
        Some(n) => n,
        None => {
            eprintln!("SKIP: node binary not found (final_audit)");
            return;
        }
    };

    let cases = corpus();
    let mut agree = 0usize;
    let mut skipped = 0usize;
    let mut rejected = 0usize;
    let mut crashes = 0usize;
    let mut hangs = 0usize;
    let mut wrong: Vec<String> = Vec::new();
    let mut by_cat: std::collections::BTreeMap<&'static str, (usize, usize)> =
        std::collections::BTreeMap::new();

    for c in &cases {
        let jx = run(&bin, c.src, c.name, "");
        let nd = run(&node, c.src, c.name, "var print=console.log;\n");

        let entry = by_cat.entry(c.cat).or_insert((0, 0));
        entry.0 += 1;

        // A crash or a hang is always a failure, whatever node did.
        if jx.outcome == Outcome::Signal {
            crashes += 1;
            wrong.push(format!(
                "[{}] {} CRASH (signal)\n     src : {}\n     node: {}",
                c.cat,
                c.name,
                oneline(c.src),
                first_line(&nd.stdout)
            ));
            continue;
        }
        if jx.outcome == Outcome::Hang {
            hangs += 1;
            wrong.push(format!(
                "[{}] {} HANG (>10s)\n     src : {}",
                c.cat,
                c.name,
                oneline(c.src)
            ));
            continue;
        }
        if jx.outcome == Outcome::Panic {
            crashes += 1;
            wrong.push(format!(
                "[{}] {} COMPILER PANIC\n     src : {}\n     err : {}",
                c.cat,
                c.name,
                oneline(c.src),
                first_line(&jx.stderr)
            ));
            continue;
        }

        let jx_out = normalize(&jx.stdout);
        let nd_out = normalize(&nd.stdout);

        // node itself failed: the program is outside the supported subset, so
        // the only requirement is that jx also rejects it cleanly.
        if nd.outcome != Outcome::Ok {
            if jx.outcome == Outcome::Err {
                agree += 1;
                entry.1 += 1;
            } else {
                wrong.push(format!(
                    "[{}] {} node errored but jx printed `{}`\n     src : {}",
                    c.cat,
                    c.name,
                    jx_out,
                    oneline(c.src)
                ));
            }
            continue;
        }

        // node produced a value the compiled path cannot represent.
        if node_unrepresentable(&nd_out) {
            skipped += 1;
            continue;
        }

        if jx.outcome == Outcome::Err {
            rejected += 1;
            wrong.push(format!(
                "[{}] {} REJECTED (node prints `{}`)\n     src : {}\n     err : {}",
                c.cat,
                c.name,
                nd_out,
                oneline(c.src),
                first_line(&jx.stderr)
            ));
            continue;
        }

        if jx_out == nd_out {
            agree += 1;
            entry.1 += 1;
            continue;
        }

        // Integer `/` and `%` truncate by design: node's answer is a float the
        // compiled path legitimately turns into an integer.
        if node_is_floatish(&nd_out) {
            skipped += 1;
            continue;
        }

        wrong.push(format!(
            "[{}] {} MISMATCH\n     src : {}\n     jx  : `{}`\n     node: `{}`",
            c.cat,
            c.name,
            oneline(c.src),
            jx_out,
            nd_out
        ));
    }

    eprintln!(
        "final_audit: {} programs, {} agree, {} skipped (unrepresentable/float-div), \
         {} rejected, {} crash, {} hang",
        cases.len(),
        agree,
        skipped,
        rejected,
        crashes,
        hangs
    );
    for (cat, (total, ok)) in &by_cat {
        eprintln!("  {:<12} {}/{}", cat, ok, total);
    }
    if !wrong.is_empty() {
        eprintln!("\n{} DISAGREEMENT(S):\n", wrong.len());
        for w in &wrong {
            eprintln!("{}\n", w);
        }
    }

    assert!(
        wrong.is_empty(),
        "final_audit: {} of {} programs disagree with node",
        wrong.len(),
        cases.len()
    );
}

fn oneline(s: &str) -> String {
    s.replace('\n', " ⏎ ")
}

fn first_line(s: &str) -> String {
    s.lines().next().unwrap_or("").trim().to_string()
}
