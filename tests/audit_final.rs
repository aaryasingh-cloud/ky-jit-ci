//! FINAL ADVERSARIAL AUDIT — a third differential corpus against `node` (V8).
//!
//! [`tests/final_audit.rs`](final_audit.rs) carries the first 187 programs and
//! [`tests/final_sweep.rs`](final_sweep.rs) another 198. This file adds 200+
//! more, concentrated on the areas the two earlier sweeps were thinnest on and
//! that the newest lowering changes touch directly:
//!
//!   * **merge/phi type unification** — every int/float initialiser ×
//!     int/float assignment combination across `if`/`else`, `while`, `for`,
//!     `do…while`, `switch` clauses, nested loops, three-way merges, deeply
//!     nested merges, and merges that feed an array index, an object field, a
//!     comparison, a call argument and a `return`. Includes the `i32::MIN` /
//!     `i32::MAX` integer edge into an `F64` join.
//!   * **per-field object types** — mixed int/float/string/object fields, every
//!     field read and written, two literals with identical names but a
//!     different int/float split, a float field passed to a function, stored in
//!     another object, put in an array, compared and printed, and a field whose
//!     value is a call result, a conditional or a merge.
//!   * **XMM register allocation** — 24–64 live float locals, loop-carried
//!     floats reassigned through temps, floats crossing calls, floats in nested
//!     loops and both `if` arms, mixed int/float chains, `-0.0`, denormals,
//!     `1e-20`, `DBL_MAX`, 50+ term expressions, and **7+ parameters** (the
//!     `emit_entry_params` stack-parameter path).
//!   * **crash-safety** — every way to make a guard fail: wrong shape, wrong
//!     element kind, out-of-bounds, a non-object where an object is expected,
//!     division/modulo by zero through every path, and a conditional in a
//!     container initialiser. None may produce a signal.
//!   * **strings** — through object fields, array elements, global slots,
//!     function params and returns, `for…in` keys and `||` operands.
//!
//! Three tables, because an audit has to say which failures are bugs and which
//! are documented limitations:
//!
//!   * [`corpus`] — must agree with `node`, or both must reject the program.
//!   * [`limitations`] — `jx` rejects cleanly (a non-zero exit, no crash) where
//!     `node` succeeds. These are missing features, not miscompiles.
//!   * [`open_bugs`] — `jx` produces a wrong answer, a crash, or a hang. Each
//!     entry is *asserted to still be broken*, so fixing one fails this test
//!     until the entry is removed. That keeps the list honest.
//!
//! A crash or a hang is always a failure, whatever `node` did. The binary is
//! located via `CARGO_TARGET_DIR`; if it (or `node`) is absent every case
//! prints `SKIP` and the test returns.
//!
//! ## Known-acceptable divergences (asserted, never reported as bugs)
//!   * integer `/` and `%` truncate toward zero (deliberate; matches
//!     `src/reference/interpreter.rs`).
//!   * division/modulo by zero is a clean error rather than `Infinity`/`NaN`.
//!   * booleans print as `1`/`0` rather than `true`/`false`.
//!   * `class`/`this`/`new`/`prototype`/`Math`/`Date`/`performance`/`console`/
//!     `eval`/`Function`/`Proxy`/`Reflect` are unsupported and error cleanly.
//!     `Proxy`/`Reflect` now *parse* (an ordinary `new` callee / member call on
//!     the global) and are rejected by the lowering until the trap lowering
//!     lands (Readme "JX-IR Dynamic" 7.4). `with`
//!     landed 2026-10-28 (Readme "JX-IR Dynamic" 7.4) and is pinned as the
//!     `with` category of `corpus()`; a `with` over a value whose shape the
//!     compiler cannot name is still a clean error.
//!   * array growth errors cleanly.
//!   * `switch` on a string discriminant errors cleanly.
//!   * `typeof` on a field load errors cleanly.
//!   * `for-of` over a string errors cleanly.
//!   * a `let` in one `case` clause is not visible in the next.
//!   * a function called with both int and float arguments is a clean rejection.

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
            } else if exit_signal(&s).is_some() {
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

/// Collapse to one comparable token per printed value. Numbers are compared
/// numerically so `1` and `1.0` agree; booleans are folded to `1`/`0`.
fn normalize(s: &str) -> String {
    s.lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .map(|l| match l {
            "true" => "1".to_string(),
            "false" => "0".to_string(),
            other => match other.parse::<f64>() {
                Ok(f) if f.is_finite() && f.fract() == 0.0 && f.abs() < 1e15 => {
                    format!("{}", f as i64)
                }
                _ => other.to_string(),
            },
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Does node's output describe a value the compiled path cannot represent?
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

/// Is this the deliberate integer-truncating `/` and `%`? Only when *every*
/// token of `jx`'s answer is the value of the matching token of `node`'s
/// truncated toward zero — a float that merely differs is a real mismatch.
fn is_truncation(jx_out: &str, nd_out: &str) -> bool {
    let jx_t: Vec<&str> = jx_out.split_whitespace().collect();
    let nd_t: Vec<&str> = nd_out.split_whitespace().collect();
    if jx_t.len() != nd_t.len() || jx_t.is_empty() {
        return false;
    }
    jx_t.iter().zip(nd_t.iter()).all(|(j, n)| {
        let nj = match n.parse::<f64>() {
            Ok(v) => v,
            Err(_) => return j == n,
        };
        if nj.fract() == 0.0 {
            return j == n;
        }
        match j.parse::<f64>() {
            Ok(vj) => vj == nj.trunc(),
            Err(_) => false,
        }
    })
}

// ---------------------------------------------------------------------------
// The tables
// ---------------------------------------------------------------------------

struct Case {
    cat: &'static str,
    name: &'static str,
    src: &'static str,
    /// Why this case is expected to diverge. Empty for `corpus`.
    note: &'static str,
}

fn corpus() -> Vec<Case> {
    let mut v: Vec<Case> = Vec::new();
    let mut add = |cat: &'static str, name: &'static str, src: &'static str| {
        v.push(Case { cat, name, src, note: "" })
    };

    // ---- merge/phi type unification: every int/float combination ----------
    // Each row is (initialiser, assignment) × (if, else, while, for, do-while,
    // switch). The join `I32 ⊔ F64 = F64` must convert the integer edge exactly
    // once, on the right edge.
    add("merge", "mg_if_ii", "let x = 1;\nif (1) { x = 2; } else { x = 3; }\nprint(x);");
    add("merge", "mg_if_if", "let x = 1;\nif (1) { x = 2.5; } else { x = 3; }\nprint(x);");
    add("merge", "mg_if_fi", "let x = 1.5;\nif (1) { x = 2; } else { x = 3; }\nprint(x);");
    add("merge", "mg_if_ff", "let x = 1.5;\nif (1) { x = 2.5; } else { x = 3.5; }\nprint(x);");
    add("merge", "mg_else_ii", "let x = 1;\nif (0) { x = 2; } else { x = 3; }\nprint(x);");
    add("merge", "mg_else_if", "let x = 1;\nif (0) { x = 2.5; } else { x = 3; }\nprint(x);");
    add("merge", "mg_else_fi", "let x = 1.5;\nif (0) { x = 2; } else { x = 3; }\nprint(x);");
    add("merge", "mg_else_ff", "let x = 1.5;\nif (0) { x = 2.5; } else { x = 3.5; }\nprint(x);");
    add("merge", "mg_while_ii", "let x = 1;\nlet i = 0;\nwhile (i < 3) { x = x + 2; i = i + 1; }\nprint(x);");
    add("merge", "mg_while_if", "let x = 1;\nlet i = 0;\nwhile (i < 3) { x = x + 0.5; i = i + 1; }\nprint(x);");
    add("merge", "mg_while_fi", "let x = 1.5;\nlet i = 0;\nwhile (i < 3) { x = x + 2; i = i + 1; }\nprint(x);");
    add("merge", "mg_while_ff", "let x = 1.5;\nlet i = 0;\nwhile (i < 3) { x = x + 0.25; i = i + 1; }\nprint(x);");
    add("merge", "mg_for_ii", "let x = 0;\nfor (let i = 0; i < 4; i = i + 1) { x = x + 10; }\nprint(x);");
    add("merge", "mg_for_if", "let x = 0;\nfor (let i = 0; i < 4; i = i + 1) { x = x + 0.5; }\nprint(x);");
    add("merge", "mg_for_fi", "let x = 0.5;\nfor (let i = 0; i < 4; i = i + 1) { x = x + 1; }\nprint(x);");
    add("merge", "mg_for_ff", "let x = 0.5;\nfor (let i = 0; i < 4; i = i + 1) { x = x + 0.125; }\nprint(x);");
    add("merge", "mg_dw_ii", "let x = 5;\nlet i = 0;\ndo { x = x + 1; i = i + 1; } while (i < 3);\nprint(x);");
    add("merge", "mg_dw_if", "let x = 5;\nlet i = 0;\ndo { x = x + 0.5; i = i + 1; } while (i < 3);\nprint(x);");
    add("merge", "mg_dw_fi", "let x = 5.5;\nlet i = 0;\ndo { x = x + 1; i = i + 1; } while (i < 3);\nprint(x);");
    add("merge", "mg_dw_ff", "let x = 5.5;\nlet i = 0;\ndo { x = x + 0.5; i = i + 1; } while (i < 3);\nprint(x);");
    add("merge", "mg_sw_ii", "let x = 1;\nlet s = 2;\nswitch (s) { case 1: x = 10; break; case 2: x = 20; break; default: x = 30; }\nprint(x);");
    add("merge", "mg_sw_if", "let x = 1;\nlet s = 2;\nswitch (s) { case 1: x = 10.5; break; case 2: x = 20; break; default: x = 30; }\nprint(x);");
    add("merge", "mg_sw_fi", "let x = 1.5;\nlet s = 2;\nswitch (s) { case 1: x = 10; break; case 2: x = 20; break; default: x = 30; }\nprint(x);");
    add("merge", "mg_sw_ff", "let x = 1.5;\nlet s = 2;\nswitch (s) { case 1: x = 10.25; break; case 2: x = 20.5; break; default: x = 30.75; }\nprint(x);");
    add("merge", "mg_sw_fall", "let x = 1;\nlet s = 2;\nswitch (s) { case 1: x = 10.5; case 2: x = x + 1; break; default: x = 30; }\nprint(x);");
    // A loop whose body conditionally assigns — the flagship idiom.
    add("merge", "mg_loop_cond", "let s = 0;\nfor (let i = 0; i < 6; i = i + 1) { if (i > 2) { s = s + 1.5; } else { s = s + 1; } }\nprint(s);");
    add("merge", "mg_loop_cond2", "let s = 0.0;\nfor (let i = 0; i < 6; i = i + 1) { if (i % 2 == 0) { s = s + 1; } else { s = s + 0.5; } }\nprint(s);");
    add("merge", "mg_loop_cond3", "let s = 0;\nlet i = 0;\nwhile (i < 8) { if (i < 4) { s = s + 1; } else { s = s + 0.25; } i = i + 1; }\nprint(s);");
    // Float accumulators with various initial values and increments.
    add("merge", "mg_acc_0_15", "let s = 0;\nfor (let i = 0; i < 10; i = i + 1) { s = s + 1.5; }\nprint(s);");
    add("merge", "mg_acc_0_neg", "let s = 0;\nfor (let i = 0; i < 10; i = i + 1) { s = s - 1.5; }\nprint(s);");
    add("merge", "mg_acc_1_15", "let s = 1;\nfor (let i = 0; i < 10; i = i + 1) { s = s + 1.5; }\nprint(s);");
    add("merge", "mg_acc_neg_15", "let s = -3;\nfor (let i = 0; i < 10; i = i + 1) { s = s + 1.5; }\nprint(s);");
    add("merge", "mg_acc_0_001", "let s = 0;\nfor (let i = 0; i < 1000; i = i + 1) { s = s + 0.001; }\nprint(s);");
    add("merge", "mg_acc_0_1e20", "let s = 0;\nfor (let i = 0; i < 5; i = i + 1) { s = s + 1e20; }\nprint(s);");
    add("merge", "mg_acc_big", "let s = 0;\nfor (let i = 0; i < 3; i = i + 1) { s = s + 1e308; }\nprint(s);");
    add("merge", "mg_acc_dw", "let s = 0;\nlet i = 0;\ndo { s = s + 0.5; i = i + 1; } while (i < 7);\nprint(s);");
    add("merge", "mg_acc_sw", "let s = 0;\nfor (let i = 0; i < 4; i = i + 1) { switch (i) { case 0: s = s + 1; break; case 1: s = s + 0.5; break; default: s = s + 2; } }\nprint(s);");
    // Int on one path, float on another, int again on a third.
    add("merge", "mg_three_a", "let x = 1;\nlet p = 2;\nif (p == 0) { x = 1; } else { if (p == 1) { x = 2.5; } else { x = 3; } }\nprint(x);");
    add("merge", "mg_three_b", "let x = 1;\nlet p = 1;\nif (p == 0) { x = 1; } else { if (p == 1) { x = 2.5; } else { x = 3; } }\nprint(x);");
    add("merge", "mg_three_c", "let x = 1;\nlet p = 5;\nif (p == 0) { x = 1; } else { if (p == 1) { x = 2.5; } else { x = 3; } }\nprint(x);");
    add("merge", "mg_three_loop", "let x = 0;\nfor (let i = 0; i < 9; i = i + 1) { if (i < 3) { x = x + 1; } else { if (i < 6) { x = x + 0.5; } else { x = x + 2; } } }\nprint(x);");
    // Merges inside function bodies, nested functions, and across calls.
    add("merge", "mg_in_fn", "function g(p) { let x = 1; if (p) { x = 2.5; } else { x = 3; } return x; }\nprint(g(1));\nprint(g(0));");
    add("merge", "mg_in_fn_loop", "function g(p) { let x = 1; for (let i = 0; i < 4; i = i + 1) { if (i % 2 == 0) { x = x + 1; } else { x = x + 0.5; } } return x; }\nprint(g(1));");
    add("merge", "mg_nested_fn", "function outer() { function inner(p) { let x = 1; if (p) { x = 2.5; } else { x = 3; } return x; } return inner(1) + inner(0); }\nprint(outer());");
    add("merge", "mg_call_arg", "function f(a) { return a * 2; }\nlet x = 1;\nif (1) { x = 2.5; } else { x = 3; }\nprint(f(x));");
    add("merge", "mg_call_arg2", "function f(a) { return a + 1; }\nlet x = 1;\nfor (let i = 0; i < 3; i = i + 1) { if (i == 1) { x = x + 0.5; } else { x = x + 1; } }\nprint(f(x));");
    add("merge", "mg_ret_merge", "function g(p) { let x = 1; if (p) { x = 2.5; } else { x = 3; } return x; }\nprint(g(1));\nprint(g(0));");
    add("merge", "mg_ret_loop", "function g() { let x = 0; for (let i = 0; i < 5; i = i + 1) { x = x + 0.5; } return x; }\nprint(g());");
    // Merges feeding a comparison.
    add("merge", "mg_cmp", "let x = 1;\nif (1) { x = 2.5; } else { x = 3; }\nprint(x > 2);");
    add("merge", "mg_cmp2", "let x = 1;\nif (1) { x = 2.5; } else { x = 3; }\nprint(x == 2.5);");
    add("merge", "mg_cmp3", "let x = 0;\nfor (let i = 0; i < 4; i = i + 1) { x = x + 0.5; }\nprint(x < 2.0);");
    // Deeply nested merges (5+ levels).
    add("merge", "mg_deep5", "let x = 1;\nlet p = 3;\nif (p>0){ if(p>1){ if(p>2){ if(p>3){ if(p>4){x=1.5;}else{x=2;} } else {x=3.5;} } else {x=4;} } else {x=5.5;} } else {x=6;}\nprint(x);");
    add("merge", "mg_deep6", "let x = 0;\nlet p = 5;\nif (p>0){ if(p>1){ if(p>2){ if(p>3){ if(p>4){ if(p>5){x=1.5;}else{x=2.5;} } else {x=3;} } else {x=4.5;} } else {x=5;} } else {x=6.5;} } else {x=7;}\nprint(x);");
    add("merge", "mg_deep_loop", "let x = 0;\nfor (let i = 0; i < 3; i = i + 1) { if (i==0){ if(1){ if(1){ if(1){ if(1){ x = x + 0.5; } } } } } else { x = x + 1; } }\nprint(x);");
    // The integer edge carrying i32::MIN / i32::MAX into an F64 join.
    add("merge", "mg_imin", "let x = 1;\nif (1) { x = -2147483648; } else { x = 1.5; }\nprint(x);");
    add("merge", "mg_imax", "let x = 1;\nif (1) { x = 2147483647; } else { x = 1.5; }\nprint(x);");
    add("merge", "mg_imin_loop", "let s = 0;\nfor (let i = 0; i < 3; i = i + 1) { if (i == 0) { s = -2147483648; } else { s = s + 1.5; } }\nprint(s);");
    add("merge", "mg_imax_loop", "let s = 0;\nfor (let i = 0; i < 3; i = i + 1) { if (i == 0) { s = 2147483647; } else { s = s + 0.5; } }\nprint(s);");
    add("merge", "mg_imin_max", "let x = 0;\nif (1) { x = -2147483648; } else { x = 2147483647; }\nprint(x + 0.0);");
    add("merge", "mg_imin_arith", "let x = 1;\nif (1) { x = -2147483648; } else { x = 1.5; }\nprint(x * 2.0);\nprint(x + 0.5);");
    // Nested loops with a merge in the inner one.
    add("merge", "mg_nest_inner", "let x = 0;\nfor (let i = 0; i < 3; i = i + 1) { for (let j = 0; j < 2; j = j + 1) { if (j == 0) { x = x + 1; } else { x = x + 0.5; } } }\nprint(x);");
    add("merge", "mg_nest_outer", "let x = 0;\nfor (let i = 0; i < 3; i = i + 1) { if (i == 1) { x = 2.5; } else { x = x + 1; } }\nprint(x);");

    // ---- per-field object types ------------------------------------------
    add("objtype", "ot_int_int", "let o = {a: 1, b: 2};\nprint(o.a);\nprint(o.b);\no.a = 5;\nprint(o.a);");
    add("objtype", "ot_float_float", "let o = {a: 1.5, b: 2.5};\nprint(o.a);\nprint(o.b);\no.a = 3.5;\nprint(o.a);");
    add("objtype", "ot_int_float", "let o = {a: 1, b: 2.5};\nprint(o.a);\nprint(o.b);\no.a = 7;\nprint(o.a);");
    add("objtype", "ot_float_int", "let o = {a: 1.5, b: 2};\nprint(o.a);\nprint(o.b);\no.b = 7;\nprint(o.b);");
    add("objtype", "ot_mixed3", "let o = {i: 1, f: 2.5, s: 3};\nprint(o.i);\nprint(o.f);\nprint(o.s);");
    add("objtype", "ot_str_field", "let o = {s: \"hello\", n: 1};\nprint(o.s);\nprint(o.n);");
    add("objtype", "ot_obj_field", "let o = {inner: {x: 1.5, y: 2}, n: 3};\nprint(o.inner.x);\nprint(o.inner.y);\nprint(o.n);");
    add("objtype", "ot_nested3", "let o = {a: {b: {c: 1.5, d: 2}}};\nprint(o.a.b.c);\nprint(o.a.b.d);");
    add("objtype", "ot_pass_fn", "let o = {a: 1.5, b: 2};\nfunction f(x) { return x * 2; }\nprint(f(o.a));");
    add("objtype", "ot_in_array", "let o = {a: 1.5, b: 2};\nlet arr = [o.a, 2.5];\nprint(arr[0]);\nprint(arr[1]);");
    add("objtype", "ot_compare", "let o = {a: 1.5, b: 2};\nprint(o.a > 1.0);\nprint(o.b > 1.0);");
    add("objtype", "ot_print", "let o = {a: 1.5, b: 2};\nprint(o.a);\nprint(o.b);");
    add("objtype", "ot_call_val", "function g() { return 2.5; }\nlet o = {a: g(), b: 1};\nprint(o.a);\nprint(o.b);");
    add("objtype", "ot_call_val_int", "function g() { return 2; }\nlet o = {a: g(), b: 1.5};\nprint(o.a);\nprint(o.b);");
    add("objtype", "ot_cond_val", "let o = {a: 1.5, b: 2};\no.a = 1 ? 3.5 : 4.5;\nprint(o.a);");
    add("objtype", "ot_cond_val_int", "let o = {a: 1, b: 2.5};\no.a = 1 ? 3 : 4;\nprint(o.a);");
    add("objtype", "ot_two_lit_a", "let p = {a: 1, b: 2};\nlet q = {a: 1.5, b: 2};\nprint(p.a);\nprint(q.a);");
    add("objtype", "ot_two_lit_b", "let p = {a: 1, b: 2};\nlet q = {a: 1.5, b: 2};\nprint(p.b);\nprint(q.b);");
    add("objtype", "ot_two_lit_write", "let p = {a: 1, b: 2};\nlet q = {a: 1.5, b: 2};\np.a = 9;\nq.a = 8.5;\nprint(p.a);\nprint(q.a);");
    add("objtype", "ot_arr_of_two", "let p = {a: 1, b: 2};\nlet q = {a: 1.5, b: 2};\nlet r = [p, q];\nprint(r[0].a);\nprint(r[1].a);");
    add("objtype", "ot_param_ret", "function mk() { return {p: 1.5, q: 2}; }\nlet o = mk();\nprint(o.p);\nprint(o.q);");
    add("objtype", "ot_param_ret2", "function mk() { return {p: 1, q: 2.5}; }\nlet o = mk();\nprint(o.p);\nprint(o.q);");
    add("objtype", "ot_write_read", "let o = {x: 1, y: 2, z: 3};\no.y = o.x + o.z;\nprint(o.y);\no.z = o.y * 2;\nprint(o.z);");
    add("objtype", "ot_arr_elem_write", "let a = [{x: 1, y: 2}, {x: 3, y: 4}];\na[0].x = 100;\nprint(a[0].x);\nprint(a[0].y);\nprint(a[1].x);");
    add("objtype", "ot_obj_in_loop", "let s = 0;\nfor (let i = 0; i < 3; i = i + 1) { let o = {a: i, b: i * 2}; s = s + o.a + o.b; }\nprint(s);");
    add("objtype", "ot_alias", "let o = {a: 1, b: 2};\nlet p = o;\np.a = 100;\nprint(o.a);\nprint(p.a);\nprint(o.b);");
    add("objtype", "ot_field_arr", "let o = {arr: [1, 2, 3], v: 5};\nprint(o.arr[1]);\nprint(o.v);\nprint(o.arr.length);");
    add("objtype", "ot_16_fields", "let o = {f0:0,f1:1,f2:2,f3:3,f4:4,f5:5,f6:6,f7:7,f8:8,f9:9,f10:10,f11:11,f12:12,f13:13,f14:14,f15:15};\nprint(o.f0);\nprint(o.f15);\nprint(o.f8);\no.f15 = 99;\nprint(o.f15);\nprint(o.f0);");
    add("objtype", "ot_float_in_arr_of_obj", "let a = [{v: 1.5}, {v: 2.5}];\nprint(a[0].v);\nprint(a[1].v);");
    add("objtype", "ot_obj_arr_loop", "let a = [{x: 1}, {x: 2}, {x: 3}];\nlet s = 0;\nfor (let i = 0; i < 3; i = i + 1) { s = s + a[i].x; }\nprint(s);");
    add("objtype", "ot_obj_arr_forof", "let a = [{x: 1}, {x: 2}, {x: 3}];\nlet s = 0;\nfor (let o of a) { s = s + o.x; }\nprint(s);");

    // ---- XMM register allocation -----------------------------------------
    // 24–64 live float locals: the pool is 14 wide, so these exhaust it and
    // force the GPR/spill fallback.
    let vals = ["0.5", "1.25", "-3.75", "2.0", "0.0", "1e-20", "1.5e10", "-0.0", "123.456"];
    for n in [24usize, 32, 40, 48, 56, 64] {
        let mut decls = String::new();
        for i in 0..n {
            decls.push_str(&format!("let v{} = {};\n", i, vals[i % vals.len()]));
        }
        let sum: Vec<String> = (0..n).map(|i| format!("v{}", i)).collect();
        let src = format!("{}print({});", decls, sum.join(" + "));
        let name = format!("xm_pool{}_sum", n);
        add("xmm", Box::leak(name.into_boxed_str()), Box::leak(src.into_boxed_str()));

        let mut body = decls.clone();
        body.push_str("let acc = 0.0;\nfor (let it = 0; it < 3; it = it + 1) {\n");
        for i in (0..n).step_by(3) {
            body.push_str(&format!("  v{} = v{} * 1.0000001 + 0.5;\n", i, i));
        }
        body.push_str(&format!("  acc = acc + v0 * v{};\n", n - 1));
        body.push_str("}\nprint(acc);\n");
        body.push_str(&format!("print({});", sum.join(" + ")));
        let name = format!("xm_pool{}_loop", n);
        add("xmm", Box::leak(name.into_boxed_str()), Box::leak(body.into_boxed_str()));
    }
    // Loop-carried floats reassigned through temps, and a genuine
    // parallel-move cycle on the back edge (a swap with no temp).
    add("xmm", "xm_carry_temp", "let a = 1.5; let b = 2.5;\nfor (let i = 0; i < 5; i = i + 1) { let t = a; a = b; b = t * 1.1 + 0.25; }\nprint(a);\nprint(b);");
    add("xmm", "xm_carry_notemp", "let a = 1.5; let b = 2.5;\nfor (let i = 0; i < 5; i = i + 1) { a = a + b; b = a - b; }\nprint(a);\nprint(b);");
    add("xmm", "xm_carry_3way", "let a = 1.5; let b = 2.5; let c = 3.5;\nfor (let i = 0; i < 4; i = i + 1) { let t = a; a = b; b = c; c = t + 0.5; }\nprint(a);\nprint(b);\nprint(c);");
    add("xmm", "xm_carry_cycle", "let a = 1.5; let b = 2.5;\nfor (let i = 0; i < 6; i = i + 1) { let t = a; a = b; b = t; }\nprint(a);\nprint(b);");
    // Floats crossing calls: an xmm home must never outlive a call.
    add("xmm", "xm_cross_call", "function f(x) { return x * 1.5; }\nlet a = 1.5;\nfor (let i = 0; i < 5; i = i + 1) { a = f(a) + 0.25; }\nprint(a);");
    add("xmm", "xm_cross_pool", "function side(x) { return x + 1.5; }\nlet a0=0.1,a1=0.2,a2=0.3,a3=0.4,a4=0.5,a5=0.6,a6=0.7,a7=0.8,a8=0.9,a9=1.1;let a10=1.2,a11=1.3,a12=1.4,a13=1.5,a14=1.6,a15=1.7,a16=1.8,a17=1.9,a18=2.1,a19=2.2;let a20=2.3,a21=2.4,a22=2.5,a23=2.6,a24=2.7,a25=2.8,a26=2.9,a27=3.1,a28=3.2,a29=3.3;let a30=3.4,a31=3.5;\nlet t = side(a0);\nprint(t);\nprint(a0+a1+a2+a3+a4+a5+a6+a7+a8+a9+a10+a11+a12+a13+a14+a15+a16+a17+a18+a19+a20+a21+a22+a23+a24+a25+a26+a27+a28+a29+a30+a31);");
    add("xmm", "xm_cross_loop", "function side(x) { return x + 1.5; }\nlet s = 0.0;\nfor (let i = 0; i < 3; i = i + 1) {\n  let b0=0.1*i,b1=0.2*i,b2=0.3*i,b3=0.4*i,b4=0.5*i,b5=0.6*i,b6=0.7*i,b7=0.8*i;\n  let r = side(b0)+side(b1)+side(b2);\n  s = s + r + b0+b1+b2+b3+b4+b5+b6+b7;\n}\nprint(s);");
    // Nested loops and both if arms.
    add("xmm", "xm_nested", "let s = 0.0;\nfor (let i = 0; i < 4; i = i + 1) {\n  for (let j = 0; j < 4; j = j + 1) {\n    let a = i*0.5, b = j*0.25, c = a*b, d = a+b, e = c-d;\n    s = s + a + b + c + d + e;\n  }\n}\nprint(s);");
    add("xmm", "xm_both_arms", "let s = 0.0;\nfor (let i = 0; i < 6; i = i + 1) {\n  let a = i*1.5, b = i*0.5, c = a-b, d = a+b, e = c*d;\n  if (i % 2 == 0) { s = s + a*2.0 + b*3.0 + c; } else { s = s + d*2.0 + e*3.0 + a; }\n}\nprint(s);");
    add("xmm", "xm_while_carry", "let zr = 0.0, zi = 0.0, cr = 0.35, ci = 0.28;\nlet n = 0;\nwhile (n < 30) {\n  let tr = zr*zr - zi*zi + cr;\n  zi = 2.0*zr*zi + ci;\n  zr = tr;\n  n = n + 1;\n}\nprint(zr);\nprint(zi);\nprint(n);");
    add("xmm", "xm_do_while", "let s = 0.0; let i = 0;\ndo { let a = i*0.5, b = a*a; s = s + a + b; i = i + 1; } while (i < 7);\nprint(s);");
    add("xmm", "xm_switch_float", "let s = 0.0;\nfor (let i = 0; i < 4; i = i + 1) {\n  switch (i) { case 0: s = s + 1.5; break; case 1: s = s + 2.5; case 2: s = s + 3.5; break; default: s = s + 4.5; }\n}\nprint(s);");
    // Mixed int/float chains.
    add("xmm", "xm_mixed_chain", "let a = 1; let b = a + 2.5; let c = b * 2; let d = c - 0.5; let e = d / 2.0;\nprint(a);\nprint(b);\nprint(c);\nprint(d);\nprint(e);");
    add("xmm", "xm_mixed_loop", "let s = 0.0; let t = 0;\nfor (let i = 0; i < 10; i = i + 1) {\n  let a = i * 1.5; let b = i * 2; s = s + a; t = t + b;\n}\nprint(s);\nprint(t);");
    add("xmm", "xm_int_then_float", "let x = 3; let y = x + 1; let z = y * 0.5; let w = z + 1; let v = w * 2.0;\nprint(x);\nprint(y);\nprint(z);\nprint(w);\nprint(v);");
    // Special float values.
    add("xmm", "xm_negzero", "print(-0.0);\nprint(0.0 - 0.0);\nprint(-1.0 * 0.0);");
    add("xmm", "xm_denormal", "let d = 5e-324;\nprint(d);\nprint(d * 0.5);\nprint(d + d);");
    add("xmm", "xm_tiny", "print(1e-20);\nprint(1e-20 * 1e-20);\nprint(1e-20 + 1.0);");
    add("xmm", "xm_dblmax", "let d = 1.7976931348623157e308;\nprint(d);\nprint(d * 10.0);\nprint(d / 2.0);");
    add("xmm", "xm_precision", "print(0.1 + 0.2);\nprint(1.0/3.0);\nprint(2.0/3.0);\nprint(1e16 + 1.0);");
    // 50+ term expressions.
    add("xmm", "xm_50_terms", "let a = 1.0000001;\nprint(a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a);");
    add("xmm", "xm_60_terms", "let a = 1.0000001;\nprint(a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a);");
    add("xmm", "xm_50_terms_loop", "let s = 0.0;\nfor (let i = 0; i < 3; i = i + 1) { s = s + 0.5+0.5+0.5+0.5+0.5+0.5+0.5+0.5+0.5+0.5+0.5+0.5+0.5+0.5+0.5+0.5+0.5+0.5+0.5+0.5+0.5+0.5+0.5+0.5+0.5+0.5+0.5+0.5+0.5+0.5+0.5+0.5+0.5+0.5+0.5+0.5+0.5+0.5+0.5+0.5+0.5+0.5+0.5+0.5+0.5+0.5+0.5+0.5+0.5+0.5; }\nprint(s);");
    // 7+ parameters. The uniform-boundary cases must be exact; the mixed
    // int/float stack-parameter cases are asserted broken in `open_bugs`.
    for n in 7usize..=12 {
        let ps: Vec<String> = (0..n).map(|i| format!("p{}", i)).collect();
        let args: Vec<String> = (0..n).map(|i| format!("{}.5", i)).collect();
        let src = format!(
            "function f({}) {{ return {}; }}\nprint(f({}));",
            ps.join(", "),
            ps.join(" + "),
            args.join(", ")
        );
        let name = format!("pm_{}f", n);
        add("params", Box::leak(name.into_boxed_str()), Box::leak(src.into_boxed_str()));

        let iargs: Vec<String> = (0..n).map(|i| format!("{}", i + 1)).collect();
        let src = format!(
            "function f({}) {{ return {}; }}\nprint(f({}));",
            ps.join(", "),
            ps.join(" + "),
            iargs.join(", ")
        );
        let name = format!("pm_{}i", n);
        add("params", Box::leak(name.into_boxed_str()), Box::leak(src.into_boxed_str()));
    }
    add("params", "pm_6f", "function f(a,b,c,d,e,g) { return a+b+c+d+e+g; }\nprint(f(1.5,2.5,3.5,4.5,5.5,6.5));");
    add("params", "pm_6i", "function f(a,b,c,d,e,g) { return a+b+c+d+e+g; }\nprint(f(1,2,3,4,5,6));");
    add("params", "pm_8f", "function f(a,b,c,d,e,g,h,i) { return a+b+c+d+e+g+h+i; }\nprint(f(1.5,2.5,3.5,4.5,5.5,6.5,7.5,8.5));");
    add("params", "pm_7f_arith", "function f(a,b,c,d,e,g,h) { return a*1.5 + b + c*2.0 + d + e + g + h*0.5; }\nprint(f(1.5,2.5,3.5,4.5,5.5,6.5,7.5));");
    add("params", "pm_7f_late", "function f(a,b,c,d,e,g,h) { let s=0.0; for(let i=0;i<3;i=i+1){ s=s+h*1.5; } return s + a + b + c + d + e + g; }\nprint(f(1.5,2.5,3.5,4.5,5.5,6.5,7.5));");
    add("params", "pm_11f", "function f(a,b,c,d,e,g,h,i,j,k,l) { return h+i+j+k+l; }\nprint(f(1,2,3,4,5,6,7.5,8.5,9.5,10.5,11.5));");

    // ---- crash-safety: guards that must fail cleanly ----------------------
    // Division/modulo by zero is a clean error rather than `Infinity`/`NaN`
    // (documented known-acceptable), so those cases live in `limitations`.
    // The rest must agree with node.
    // ---- strings ----------------------------------------------------------
    add("strings", "st_basic", "print(\"hello\");");
    add("strings", "st_field", "let o = {s: \"fieldstr\", n: 1};\nprint(o.s);\nprint(o.n);");
    add("strings", "st_field_write", "let o = {s: \"a\", n: 1};\no.s = \"written\";\nprint(o.s);");
    add("strings", "st_field_nested", "let o = {a: {s: \"deep\"}};\nprint(o.a.s);");
    add("strings", "st_field_fn", "function f(o) { return o.s; }\nlet o = {s: \"viafn\"};\nprint(f(o));");
    add("strings", "st_arr", "let a = [\"x\",\"y\",\"z\"];\nprint(a[0]);\nprint(a[1]);\nprint(a[2]);");
    add("strings", "st_arr_var", "let a = [\"p\",\"q\"];\nlet i = 1;\nprint(a[i]);");
    add("strings", "st_arr_loop", "let a = [\"l0\",\"l1\",\"l2\"];\nfor (let i = 0; i < 3; i = i + 1) { print(a[i]); }");
    add("strings", "st_arr_of_obj", "let a = [{s:\"e0\"},{s:\"e1\"}];\nprint(a[0].s);\nprint(a[1].s);");
    add("strings", "st_global", "let g = \"globalstr\";\nfunction f() { return g; }\nprint(f());");
    add("strings", "st_global_mut", "let g = \"m1\";\ng = \"m2\";\nprint(g);");
    add("strings", "st_param", "function f(s) { return s; }\nprint(f(\"param\"));");
    add("strings", "st_param_print", "function f(s) { print(s); }\nf(\"printed\");");
    add("strings", "st_ret", "function f() { return \"returned\"; }\nprint(f());");
    add("strings", "st_ret_chain", "function a() { return \"chain\"; }\nfunction b() { return a(); }\nprint(b());");
    add("strings", "st_ret_cond", "function f(i) { if (i) { return \"yes\"; } return \"no\"; }\nprint(f(1));\nprint(f(0));");
    add("strings", "st_ret_loop", "function f() { let s = \"\"; for (let i = 0; i < 2; i = i + 1) { s = \"loop\"; } return s; }\nprint(f());");
    add("strings", "st_forin", "let o = {a:1,b:2};\nfor (const k in o) print(k);");
    add("strings", "st_forin3", "let o = {x:1,y:2,z:3};\nfor (const k in o) print(k);");
    add("strings", "st_or_left", "print(\"left\" || \"right\");");
    add("strings", "st_or_num", "print(0 || 5);");
    add("strings", "st_or_num2", "print(5 || \"five\");");
    add("strings", "st_and", "print(\"a\" && \"b\");");
    add("strings", "st_and2", "print(0 && \"b\");");
    add("strings", "st_ternary", "print(1 ? \"t\" : \"f\");");
    add("strings", "st_ternary2", "print(0 ? \"t\" : \"f\");");
    add("strings", "st_typeof", "print(typeof \"str\");");
    add("strings", "st_typeof2", "let s = \"x\";\nprint(typeof s);");
    add("strings", "st_long", "print(\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\");");
    add("strings", "st_spaces", "print(\"  padded  \");");
    add("strings", "st_empty", "print(\"\");");
    add("strings", "st_mixed_obj", "let o = {i:1,s:\"str\",f:2.5};\nprint(o.i);\nprint(o.s);\nprint(o.f);");
    // String concatenation. A string is a pointer to NUL-terminated Latin-1
    // bytes, so `+` with a string operand is one call to a runtime helper that
    // allocates `len(a) + len(b) + 1` bytes and copies both runs in. Two
    // literals fold to a single `ConstString` and emit no call at all; the
    // rest take the runtime path. `ToString` of the non-string operand is the
    // same conversion the `print` path applies to a value of that type.
    add("strings", "st_cat_lit", "print(\"a\" + \"b\");");
    add("strings", "st_cat_lit3", "print(\"a\" + \"b\" + \"c\");");
    add("strings", "st_cat_empty", "print(\"\" + \"\");");
    add("strings", "st_cat_words", "print(\"hello\" + \" \" + \"world\");");
    add("strings", "st_cat_var", "let a = \"x\";\nlet b = \"y\";\nprint(a+b);");
    add("strings", "st_cat_lit_var", "let s = \"ab\";\nprint(s + \"cd\");");
    add("strings", "st_cat_num", "print(\"n=\" + 1);");
    add("strings", "st_cat_num_rev", "print(1 + \"n=\");");
    add("strings", "st_cat_float", "print(\"f=\" + 1.5);");
    add("strings", "st_cat_bool", "print(\"b=\" + true);");
    add("strings", "st_cat_null", "print(\"\" + null);");
    add("strings", "st_cat_undef", "print(\"\" + undefined);");
    add("strings", "st_cat_var_num", "let n = 5;\nprint(\"v=\" + n);");
    add("strings", "st_cat_var_float", "let f = 1.5;\nprint(\"v=\" + f);");
    add("strings", "st_cat_field", "let o = {s: \"f\"};\nprint(o.s + \"g\");");
    add("strings", "st_cat_field2", "let o = {a: \"x\", b: \"y\"};\nprint(o.a + o.b);");
    add("strings", "st_cat_field_store", "let o = {s: \"f\"};\no.s = o.s + \"2\";\nprint(o.s);");
    add("strings", "st_cat_arr", "let a = [\"x\",\"y\"];\nprint(a[0] + a[1]);");
    add("strings", "st_cat_arr_store", "let a = [\"x\"];\na[0] = a[0] + \"y\";\nprint(a[0]);");
    add("strings", "st_cat_ret", "function f(a,b) { return a+b; }\nprint(f(\"p\",\"q\"));");
    add("strings", "st_cat_param", "function greet(n) { return \"hi \" + n; }\nprint(greet(\"bob\"));");
    add("strings", "st_cat_param_int", "function f(x) { return x + \"!\"; }\nprint(f(5));");
    add("strings", "st_cat_ret_int", "function fib(n) { if (n < 2) { return n; } return fib(n-1) + fib(n-2); }\nprint(\"fib10=\" + fib(10));");
    add("strings", "st_cat_global", "let g = \"abc\";\nfunction rd() { return g + \"!\"; }\nprint(rd());");
    add("strings", "st_cat_compound", "let s = \"a\";\ns += \"b\";\nprint(s);");
    add("strings", "st_cat_loop", "let s = \"\";\nfor (let i = 0; i < 5; i = i + 1) { s = s + \"x\"; }\nprint(s);");
    add("strings", "st_cat_loop_num", "let s = \"\";\nfor (let i = 0; i < 5; i = i + 1) { s = s + i; }\nprint(s);");
    add("strings", "st_cat_loop_parts", "let p = \"\";\nfor (let i = 1; i <= 3; i = i + 1) { p = p + \"[\" + i + \"]\"; }\nprint(p);");
    add("strings", "st_cat_while", "let s = \"\";\nlet i = 0;\nwhile (i < 4) { s = s + \"ab\"; i = i + 1; }\nprint(s);");
    add("strings", "st_cat_exp", "print(\"e=\" + 1e21);");
    add("strings", "st_cat_small", "print(\"s=\" + 1e-7);");

    // ---- assorted control flow / arrays / functions ----------------------
    add("misc", "ms_switch_fall", "let s = 2; let r = 0;\nswitch (s) { case 1: r = 1; break; case 2: r = 2; case 3: r = r + 10; break; default: r = 99; }\nprint(r);");
    add("misc", "ms_switch_default", "let s = 0;\nfor (let i = 0; i < 5; i = i + 1) {\n  switch (i) { case 1: s = s + 1; break; case 3: s = s + 3; break; default: s = s + 100; }\n}\nprint(s);");
    add("misc", "ms_switch_nested", "let s = 0;\nfor (let i = 0; i < 3; i = i + 1) {\n  switch (i) {\n    case 0: switch (i + 1) { case 1: s = s + 1; break; default: s = s + 2; } break;\n    case 1: s = s + 10; break;\n    default: s = s + 100;\n  }\n}\nprint(s);");
    add("misc", "ms_break", "let s = 0;\nfor (let i = 0; i < 10; i = i + 1) { if (i == 4) { break; } s = s + i; }\nprint(s);");
    add("misc", "ms_continue", "let s = 0;\nfor (let i = 0; i < 6; i = i + 1) { if (i % 2 == 0) { continue; } s = s + i; }\nprint(s);");
    add("misc", "ms_dw_break", "let i = 0; let s = 0;\ndo { i = i + 1; if (i == 3) { break; } s = s + i; } while (i < 10);\nprint(s);\nprint(i);");
    add("misc", "ms_dw_continue", "let i = 0; let s = 0;\ndo { i = i + 1; if (i % 2 == 0) { continue; } s = s + i; } while (i < 8);\nprint(s);");
    add("misc", "ms_triple_loop", "let t = 0;\nfor (let i = 0; i < 3; i = i + 1) { for (let j = 0; j < 3; j = j + 1) { for (let k = 0; k < 3; k = k + 1) { t = t + i*j*k; } } }\nprint(t);");
    add("misc", "ms_forof", "let a = [10,20,30];\nlet s = 0;\nfor (const v of a) { s = s + v; }\nprint(s);");
    add("misc", "ms_forof_break", "let a = [1,2,3,4,5];\nlet s = 0;\nfor (let v of a) { if (v == 3) { break; } s = s + v; }\nprint(s);");
    add("misc", "ms_forof_nested", "let m = [[1,2],[3,4]];\nlet s = 0;\nfor (let r of m) { for (let v of r) { s = s + v; } }\nprint(s);");
    add("misc", "ms_forof_objs", "let a = [{x:1},{x:2},{x:3}];\nlet s = 0;\nfor (let o of a) { s = s + o.x; }\nprint(s);");
    add("misc", "ms_ar_basic", "let a = [1,2,3];\nprint(a[0]+a[1]+a[2]);\nprint(a.length);");
    add("misc", "ms_ar_dbl", "let a = [1.5,2.5,3.5];\nprint(a[0]+a[1]+a[2]);");
    add("misc", "ms_ar_nested", "let a = [[1,2],[3,4]];\nprint(a[0][1]);\nprint(a[1][0]);");
    add("misc", "ms_ar_neg", "let a = [-1,-2,-3];\nprint(a[0]+a[1]+a[2]);");
    add("misc", "ms_ar_smi2dbl", "let a = [1,2,3];\na[1] = 2.5;\nprint(a[0]);\nprint(a[1]);\nprint(a[2]);");
    add("misc", "ms_ar_dbl2smi", "let a = [1.5,2.5];\na[0] = 1;\nprint(a[0]);\nprint(a[1]);");
    add("misc", "ms_ar_loop", "let a = [0,0,0,0];\nfor (let i = 0; i < 4; i = i + 1) { a[i] = i*i; }\nprint(a[0]+a[1]+a[2]+a[3]);");
    add("misc", "ms_fn_rec", "function fib(n) { if (n < 2) { return n; } return fib(n-1) + fib(n-2); }\nprint(fib(15));");
    add("misc", "ms_fn_mutual", "function ev(n) { if (n == 0) { return 1; } return od(n-1); }\nfunction od(n) { if (n == 0) { return 0; } return ev(n-1); }\nprint(ev(10));");
    add("misc", "ms_fn_arrow", "let f = (x) => x*2;\nprint(f(21));");
    add("misc", "ms_fn_expr", "let f = function(x) { return x+1; };\nprint(f(41));");
    add("misc", "ms_fn_fwd", "print(later(5));\nfunction later(x) { return x*3; }");
    add("misc", "ms_fn_float", "function f(x) { return x*1.5; }\nprint(f(2.5));");
    add("misc", "ms_g_const", "const K = 42;\nfunction f() { return K; }\nprint(f());");
    add("misc", "ms_g_mut", "let m = 5;\nfunction f() { return m; }\nm = 7;\nprint(f());");
    add("misc", "ms_g_shadow", "let x = 1;\nfunction f() { let x = 2; return x; }\nprint(f());\nprint(x);");
    add("misc", "ms_g_arr", "let ga = [1,2,3];\nfunction touch(i, v) { ga[i] = v; }\nfunction get(i) { return ga[i]; }\ntouch(1, 99);\nprint(get(1));\nprint(get(0));\nprint(ga.length);");
    add("misc", "ms_g_float", "let gf = 1.5;\nfunction bump() { gf = gf * 2.0; }\nbump(); bump(); bump();\nprint(gf);");
    add("misc", "ms_tern", "let x = 1 ? 2.5 : 3.5;\nprint(x);");
    add("misc", "ms_andor", "print(1 && 2);\nprint(0 || 5);\nprint(1 && 0);");
    add("misc", "ms_typeof", "print(typeof 1);\nprint(typeof 1.5);\nprint(typeof \"s\");");
    add("misc", "ms_typeof_var", "let x = 5; print(typeof x); let y = 2.5; print(typeof y);");
    add("misc", "ms_i32bounds", "print(2147483647);\nprint(-2147483648);\nprint(2147483647 + 1);\nprint(-2147483648 - 1);");
    add("misc", "ms_deep_rec", "function f(n) { if (n <= 0) { return 0; } return f(n-1) + 1; }\nprint(f(100));");

    // ---- array growth -----------------------------------------------------
    // `a[i] = v` past the end and `a.push(v)` reallocate: a fresh `AllocArray`
    // at the new length, an SSA copy loop, the store, then a rebind of the
    // receiver. These three used to be `limitations()` entries (`lm_grow_loop`,
    // `lm_grow_loop2`, `lm_arr_method`) and now agree with node.
    add("grow", "gr_empty_loop", "let a = [];\nfor (let i = 0; i < 3; i = i + 1) { a[i] = i; }\nprint(a.length);\nprint(a[0]);\nprint(a[2]);");
    add("grow", "gr_one_loop", "let a = [1];\nfor (let i = 0; i < 5; i = i + 1) { a[i] = i; }\nprint(a.length);\nprint(a[4]);");
    add("grow", "gr_push", "let a = [1,2,3];\na.push(4);\nprint(a.length);\nprint(a[3]);");
    add("grow", "gr_push_empty", "let a = [];\na.push(7);\nprint(a[0]);\nprint(a.length);");
    add("grow", "gr_push_ret", "let a = [1,2,3];\nprint(a.push(4));\nprint(a.length);");
    add("grow", "gr_push_loop", "let a = [];\nfor (let i = 0; i < 5; i = i + 1) { a.push(i); }\nprint(a.length);\nprint(a[4]);");
    add("grow", "gr_push_float", "let a = [1];\na.push(2.5);\nprint(a[1]);");
    add("grow", "gr_push_str", "let a = [\"x\"];\na.push(\"y\");\nprint(a[1]);");
    add("grow", "gr_gap", "let a = [1,2,3];\na[5] = 9;\nprint(a.length);\nprint(a[5]);\nprint(a[3]);");
    add("grow", "gr_fib_arr", "function fib(n) { if (n < 2) { return n; } return fib(n-1) + fib(n-2); }\nlet a = [];\nfor (let i = 0; i < 10; i = i + 1) { a[i] = fib(i); }\nlet s = 0;\nfor (let i = 0; i < a.length; i = i + 1) { s = s + a[i]; }\nprint(s);");
    add("grow", "gr_while", "let a = [];\nlet i = 0;\nwhile (i < 4) { a[i] = i*i; i = i + 1; }\nprint(a.length);\nprint(a[3]);");
    add("grow", "gr_dw", "let a = [1];\nlet i = 0;\ndo { a[a.length] = i; i = i + 1; } while (i < 4);\nprint(a.length);");

    // ---- bitwise operators -----------------------------------------------
    // `&` `|` `^` `~` `<<` `>>` and `>>>` landed in the lowering and now agree
    // with node on integer operands — including a negative `>>` (arithmetic),
    // a `>>>` that yields a value above the 32-bit signed range, a double
    // operand truncated with ToInt32, and a bool operand. These used to be a
    // `limitations()` entry (`lm_bitand`, `print(6 & 3);`, "bitwise operators
    // are parsed but rejected by the lowering"); they now agree, so they are
    // pinned here as differential cases. Every expected value was taken from
    // node v22.23.3 on the identical source.
    add("bitwise", "bw_and", "print(6 & 3);");
    add("bitwise", "bw_or", "print(6 | 3);");
    add("bitwise", "bw_xor", "print(6 ^ 3);");
    add("bitwise", "bw_not", "print(~6);");
    add("bitwise", "bw_shl", "print(6 << 2);");
    add("bitwise", "bw_shr", "print(6 >> 1);");
    add("bitwise", "bw_shr_neg", "print(-8 >> 1);");
    add("bitwise", "bw_ushr", "print(-1 >>> 0);");
    add("bitwise", "bw_double", "print(5.5 & 3);");
    add("bitwise", "bw_bool", "print(true & 1);");
    add("bitwise", "bw_chain", "print(5 & 3 & 1);");
    add("bitwise", "bw_shl_chain", "print(1 << 3 << 1);");
    add("bitwise", "bw_var", "let a = 5;\nlet b = 3;\nprint(a & b);");
    add("bitwise", "bw_mask", "print(255 & 15);");
    add("bitwise", "bw_prec_add", "print(6 & 3 + 1);");
    add("bitwise", "bw_prec_add2", "print(1 + 6 & 3);");
    add("bitwise", "bw_prec_mul", "print(6 & 3 * 2);");
    add("bitwise", "bw_compound", "print((6 & 3) | (1 << 4));");
    add("bitwise", "bw_compound2", "print((6 & 3) ^ (5 | 2));");
    add("bitwise", "bw_bound", "let x = 6 & 3;\nprint(x);\nprint(x + 1);");

    // ---- `with` (Readme "JX-IR Dynamic" 7.4) ------------------------------
    // `with (obj) { body }` lowers to a shape-guarded field access per name the
    // object's shape declares, and to the ordinary outer-scope resolution for
    // every name it does not — so a read, a write and a fall-through all agree
    // with node, and a body with no matching field compiles as plain code.
    // These used to be a `limitations()` entry (`lm_with`, "with is rejected at
    // load"); they now agree, so they are pinned here as differential cases.
    // Every expected value was taken from node v22.23.3 on the identical
    // source.
    add("with", "wt_read", "with ({a:1,b:2}) { print(a+b); }");
    add("with", "wt_read_var", "let o = {a:1,b:2};\nwith (o) { print(a+b); }");
    add("with", "wt_read_param", "function f(o) { with (o) { print(a+b); } }\nf({a:1,b:2});");
    add("with", "wt_read_call", "function mk() { return {a:10,b:20}; }\nwith (mk()) { print(a+b); }");
    add("with", "wt_read_mixed", "with ({a:1,b:2,c:3}) { print(a*100+b*10+c); }");
    add("with", "wt_read_float", "with ({x:1.5,y:2.5}) { print(x+y); }");
    add("with", "wt_read_string", "with ({s:\"hi\"}) { print(s); }");
    add("with", "wt_fall_read", "let a = 7;\nwith ({b:2}) { print(a); }");
    add("with", "wt_fall_write", "let a = 7;\nwith ({b:2}) { a = 9; }\nprint(a);");
    add("with", "wt_fall_partial", "let a = 7;\nlet b = 8;\nwith ({a:1}) { print(a);\nprint(b); }");
    add("with", "wt_fall_empty", "let a = 7;\nwith ({}) { print(a); }");
    add("with", "wt_write", "with ({a:1}) { a = 5;\nprint(a); }");
    add("with", "wt_write_var", "let o = {a:1};\nwith (o) { a = 5; }\nprint(o.a);");
    add("with", "wt_write_two", "let o = {a:1,b:2};\nwith (o) { a = a + 10;\nb = b * 2; }\nprint(o.a);\nprint(o.b);");
    add("with", "wt_write_compound", "with ({a:1}) { a += 5;\nprint(a); }");
    add("with", "wt_write_postfix", "with ({a:1}) { print(a++);\nprint(a); }");
    add("with", "wt_write_float", "let o = {a:1};\nwith (o) { a = 2.5; }\nprint(o.a);");
    add("with", "wt_swap", "with ({a:1,b:2}) { let t = a;\na = b;\nb = t;\nprint(a);\nprint(b); }");
    add("with", "wt_opt_read", "let x = 1;\nwith ({y:2}) { print(x); }");
    add("with", "wt_opt_write", "let x = 1;\nwith ({y:2}) { x = 9; }\nprint(x);");
    add("with", "wt_opt_loop", "let s = 0;\nfor (let i = 0; i < 4; i = i + 1) { s = s + i; }\nwith ({y:2}) { print(s); }");
    add("with", "wt_opt_call", "function f(n) { return n * 2; }\nwith ({y:2}) { print(f(21)); }");
    add("with", "wt_nest_disjoint", "with ({a:1}) { with ({b:2}) { print(a+b); } }");
    add("with", "wt_nest_inner_wins", "with ({a:1}) { with ({a:2}) { print(a); } }");
    add("with", "wt_nest_three", "with ({a:1}) { with ({b:2}) { with ({c:3}) { print(a+b+c); } } }");
    add("with", "wt_nest_shadow", "with ({a:1}) { with ({b:2}) { let a = 3;\nprint(a); } }");
    add("with", "wt_nest_inner_obj", "with ({a:1}) { with ({x:a}) { print(x); } }");
    add("with", "wt_nest_write", "let o = {a:1};\nwith (o) { with ({b:2}) { a = 5; } }\nprint(o.a);");
    add("with", "wt_nest_outer_fall", "let a = 100;\nwith ({b:1}) { with ({c:2}) { print(a); } }");
    add("with", "wt_shadow_block", "with ({a:1}) { { let a = 3;\nprint(a); }\nprint(a); }");
    add("with", "wt_shadow_for", "with ({i:5}) { for (let i = 0; i < 3; i = i + 1) { print(i); } }");
    add("with", "wt_for_assign", "with ({a:1}) { for (a = 0; a < 3; a = a + 1) { }\nprint(a); }");
    add("with", "wt_in_loop", "let s = 0;\nfor (let i = 0; i < 3; i = i + 1) { with ({a:i}) { s = s + a; } }\nprint(s);");
    add("with", "wt_in_fn", "function g() { with ({a:1}) { print(a); } }\ng();\ng();");
    add("with", "wt_if", "with ({a:1}) { if (a === 1) { print(11); } else { print(22); } }");
    add("with", "wt_switch", "with ({a:1}) { switch (a) { case 1: print(10);\nbreak;\ndefault: print(20); } }");
    add("with", "wt_arith", "with ({a:2,b:3}) { print(a*b);\nprint(a-b); }");
    add("with", "wt_method", "with ({f:function(){return 1;}}) { print(f()); }");
    add("with", "wt_fn_no_field", "with ({a:1}) { function g() { return 5; }\nprint(g()+a); }");

    v
}

fn limitations() -> Vec<Case> {
    let mut v: Vec<Case> = Vec::new();
    let mut add = |cat: &'static str, name: &'static str, src: &'static str, note: &'static str| {
        v.push(Case { cat, name, src, note })
    };

    // `lm_grow_loop`, `lm_grow_loop2` and `lm_arr_method` moved out of
    // `limitations()` on 2026-10-22: arrays can now grow. `a[i] = v` past the
    // end and `a.push(v)` reallocate (a fresh `AllocArray` at the new length,
    // a copy loop, then the store) and rebind the receiver, so all three
    // programs agree with node. They are pinned in `corpus()` as the `grow`
    // category. What still rejects cleanly is growth through a receiver that
    // cannot be rebound — a parameter, an object field, an array element or an
    // alias — which `tests/arraygrow.rs` pins as a non-zero exit.
    // A `||`/`&&`/`?:` whose arms are a string and a number has no single
    // representation — the register would hold either a pointer or an integer
    // with nothing to tell them apart — so it is rejected rather than widened
    // to `JxValue`, where `print` would emit the pointer.
    // `lm_class` moved out of `limitations()` on 2026-10-21: `class`, `this`
    // and `new` are implemented (see `tests/classes.rs`), so this program now
    // prints `1`, agreeing with node.
    // `lm_eval` removed 2026-10-28: `eval`/`Function` landed (AOT-literal fast
    // path + T0-reachable Function); `print(eval("1"))` now prints `1`, matching
    // node. Pinned as a passing case in `tests/dynamic.rs`.
    // `lm_with` (`let o = {a: 1}; with (o) { print(a); }`, "with is rejected at
    // load") was removed the same day: `with` landed in the lowering (Readme
    // "JX-IR Dynamic" 7.4) and now agrees with node. Pinned as the `with`
    // category of `corpus()` and by `tests/dynamic.rs`.
    // What still rejects is a `with` over a value whose shape the compiler
    // cannot name — the lookup is a shape-guarded field access, so there is no
    // guard to emit for an unknown shape — plus the field-access limitations
    // the `with` path shares (truthiness and `typeof` on a field). All are
    // pinned in `tests/dynamic.rs::with_unsound_forms_are_clean_rejections`.
    // `lm_bitand` (`print(6 & 3);`, "bitwise operators are parsed but rejected
    // by the lowering") used to sit here. The bitwise operators landed in the
    // lowering and now agree with node (`print(6 & 3);` → `2`, and likewise
    // `|` `^` `~` `<<` `>>` `>>>`, a negative `>>`, a double operand and a bool
    // operand), so the entry moved to `corpus()` as the `bitwise` category and
    // is pinned there against node.
    // Division/modulo by zero is a clean error rather than `Infinity`/`NaN`.
    // Documented known-acceptable: jx must reject cleanly, never crash.
    add(
        "limits",
        "lm_div0_lit",
        "print(1/0);",
        "division by zero is a clean error rather than Infinity",
    );
    add(
        "limits",
        "lm_div0_var",
        "let z = 0;\nprint(1/z);",
        "division by zero is a clean error rather than Infinity",
    );
    add(
        "limits",
        "lm_div0_call",
        "function g() { return 0; }\nprint(1/g());",
        "division by zero is a clean error rather than Infinity",
    );
    add(
        "limits",
        "lm_div0_arr",
        "let a = [0,1,2];\nprint(1/a[0]);",
        "division by zero is a clean error rather than Infinity",
    );
    add(
        "limits",
        "lm_div0_field",
        "let o = {z: 0};\nprint(1/o.z);",
        "division by zero is a clean error rather than Infinity",
    );
    add(
        "limits",
        "lm_div0_nested",
        "let z = 0;\nprint(1/(z+0));",
        "division by zero is a clean error rather than Infinity",
    );
    add(
        "limits",
        "lm_div0_loop",
        "let z = 0;\nfor (let i = 0; i < 3; i = i + 1) { print(1/z); }",
        "division by zero is a clean error rather than Infinity",
    );
    add(
        "limits",
        "lm_div0_cond",
        "let z = 0;\nif (1) { print(1/z); } else { print(2); }",
        "division by zero is a clean error rather than Infinity",
    );
    add(
        "limits",
        "lm_div0_ternary",
        "let z = 0;\nprint(1 ? 1/z : 5);",
        "division by zero is a clean error rather than Infinity",
    );
    add(
        "limits",
        "lm_div0_param",
        "function f(n,d) { return n/d; }\nprint(f(1,0));",
        "division by zero is a clean error rather than Infinity",
    );
    add(
        "limits",
        "lm_mod0_lit",
        "print(1%0);",
        "modulo by zero is a clean error rather than NaN",
    );
    add(
        "limits",
        "lm_mod0_var",
        "let z = 0;\nprint(5%z);",
        "modulo by zero is a clean error rather than NaN",
    );
    add(
        "limits",
        "lm_mod0_call",
        "function g() { return 0; }\nprint(5%g());",
        "modulo by zero is a clean error rather than NaN",
    );
    add(
        "limits",
        "lm_mod0_arr",
        "let a = [0];\nprint(5%a[0]);",
        "modulo by zero is a clean error rather than NaN",
    );
    add(
        "limits",
        "lm_mod0_field",
        "let o = {z: 0};\nprint(5%o.z);",
        "modulo by zero is a clean error rather than NaN",
    );
    add(
        "limits",
        "lm_mod0_nested",
        "let z = 0;\nprint(5%(z*1));",
        "modulo by zero is a clean error rather than NaN",
    );
    add(
        "limits",
        "lm_proto_store",
        "function C() {}\nC.prototype.m = 1;",
        "a store through prototype is a clean rejection",
    );


    v
}

fn open_bugs() -> Vec<Case> {
    let mut v: Vec<Case> = Vec::new();
    let mut add = |cat: &'static str, name: &'static str, src: &'static str, note: &'static str| {
        v.push(Case { cat, name, src, note })
    };

    // ---- CRASHES: a non-object where an object is expected ---------------
    // The static type says `I32`, so no `GuardNotNull`/`GuardShape` is emitted
    // and the field/element load dereferences the raw integer.

    // ---- CRASHES: a float array index ------------------------------------
    // There is no F64->int conversion op, so the index is used raw: the
    // 32-bit bounds compares pass and `LoadElem` scales the IEEE-754 bits.

    // ---- WRONG ANSWERS: a float array index that happens to land on 0 -----

    // ---- WRONG ANSWERS: object field type conversion ---------------------
    // `Store` writes the value with the field's declared type but never
    // converts, so a double into an int field stores raw IEEE-754 bits.

    // ---- WRONG ANSWERS: shape lost at a merge point ----------------------
    // `make_block_live` carries the *pre-split* binding's shape, so a variable
    // assigned in both arms has no shape at the merge and `field_offset_of`
    // silently falls back to field 0 — for *every* field name.

    // ---- WRONG ANSWERS: wrong-shape object read --------------------------

    // ---- WRONG ANSWERS: 7+ parameters with a mixed int/float boundary ----
    // `emit_entry_params` materialises stack parameters (index >= 6) *before*
    // saving the argument registers, so a stack parameter whose home is an
    // ARG_REG clobbers that register's incoming value.
    //
    // The `ob_p7_*`/`ob_p8_mixed` entries that used to sit here now agree with
    // node (fixed in `backend/x86_64.rs`); only the recursive one survives, and
    // it is now a clean rejection rather than a corrupted register.

    // ---- WRONG ANSWERS: `||` / `?:` with a non-integer right operand -----
    // The join is `JxValue`, which is integer-by-default, so the string's
    // address is printed instead of its characters — and it differs per run.
    //
    // `ob_or_zero_str`, `ob_or_false_str`, `ob_or_empty_str` and
    // `ob_or_tern_str` now agree with node: the merge carries the join of its
    // arms (`Latin1String ⊔ Latin1String = Latin1String`), a statically-falsy
    // left operand selects the right arm outright, and a string's truthiness
    // is read from its text rather than from its (always non-null) pointer.
    // `ob_or_chain_str` survives below only as a *clean rejection* — its arms
    // are a number and a string, which have no single representation.

    // ---- WRONG ANSWERS: a float accumulator in a `for...of` loop ---------
    // `ob_forof_objs` and `ob_forof_nested` now agree with node. The cause was
    // not the body->update edge (that already used `edge_into`, and the merge
    // machinery was sound): a `PackedObject` array's elements load as
    // `JxValue`, which is integer-by-default, so `o.x` was typed `JxValue` and
    // `s + o.x` did integer arithmetic on the IEEE-754 bits. `lower_for_of`
    // now derives the element type from the elements' own static types
    // (`for_of_elem_ty`) and `lower_index_loop` binds the loop variable with
    // the element's shape, so a float field loads as `F64` and a nested
    // double array's elements do too. Pinned in `tests/forof.rs`.

    // ---- WRONG ANSWERS: string concatenation -----------------------------
    // `+` with a string operand used to emit a raw pointer (a rule-7
    // violation as well as a wrong answer). It is now a clean rejection —
    // there is no `StringConcat` op and no runtime allocation to build the
    // result in — so the cases live in `limitations()`.

    // ---- WRONG ANSWERS: string equality ---------------------------------
    // `ob_str_eq` (`"abc" === "abc"`) now folds to 1: two compile-time-known
    // strings are compared by their *text*, because `ConstString` gives each
    // literal its own address in the constant pool.

    v
}

fn oneline(s: &str) -> String {
    s.chars().take(160).collect()
}

fn first_line(s: &str) -> String {
    s.lines().next().unwrap_or("").chars().take(120).collect()
}

fn compare(bin: &Path, node: &Path, c: &Case) -> Option<String> {
    let jx = run(bin, c.src, c.name, "");
    let nd = run(node, c.src, c.name, "var print=console.log;\n");

    // A crash, a hang or a compiler panic is always a failure.
    if jx.outcome == Outcome::Signal {
        return Some(format!("CRASH (signal)\n     src : {}", oneline(c.src)));
    }
    if jx.outcome == Outcome::Hang {
        return Some(format!("HANG (>10s)\n     src : {}", oneline(c.src)));
    }
    if jx.outcome == Outcome::Panic {
        return Some(format!(
            "COMPILER PANIC\n     src : {}\n     err : {}",
            oneline(c.src),
            first_line(&jx.stderr)
        ));
    }

    // node itself failed: the program is outside the supported subset, so the
    // only requirement is that jx also rejects it cleanly.
    if nd.outcome != Outcome::Ok {
        return if jx.outcome == Outcome::Err {
            None
        } else {
            Some(format!(
                "node errored but jx printed `{}`\n     src : {}",
                normalize(&jx.stdout),
                oneline(c.src)
            ))
        };
    }

    let nd_out = normalize(&nd.stdout);
    if node_unrepresentable(&nd_out) {
        return None;
    }

    if jx.outcome == Outcome::Err {
        return Some(format!(
            "REJECTED (node prints `{}`)\n     src : {}\n     err : {}",
            nd_out,
            oneline(c.src),
            first_line(&jx.stderr)
        ));
    }

    let jx_out = normalize(&jx.stdout);
    if jx_out == nd_out {
        return None;
    }
    if is_truncation(&jx_out, &nd_out) {
        return None;
    }
    Some(format!(
        "MISMATCH\n     src : {}\n     jx  : `{}`\n     node: `{}`",
        oneline(c.src),
        jx_out,
        nd_out
    ))
}

/// Classify every case and report a per-category tally. Returns the list of
/// disagreements, which is empty when the table is fully satisfied.
fn sweep(bin: &Path, node: &Path, cases: &[Case], label: &str) -> Vec<String> {
    let mut by_cat: std::collections::BTreeMap<&'static str, (usize, usize)> =
        std::collections::BTreeMap::new();
    let mut wrong: Vec<String> = Vec::new();

    for c in cases {
        let entry = by_cat.entry(c.cat).or_insert((0, 0));
        entry.0 += 1;
        match compare(bin, node, c) {
            None => entry.1 += 1,
            Some(reason) => wrong.push(format!("[{}] {} {}", c.cat, c.name, reason)),
        }
    }

    eprintln!("{}: {} programs, {} agree", label, cases.len(), cases.len() - wrong.len());
    for (cat, (total, ok)) in &by_cat {
        eprintln!("  {:<12} {}/{}", cat, ok, total);
    }
    if !wrong.is_empty() {
        eprintln!("\n{} DISAGREEMENT(S):\n", wrong.len());
        for w in &wrong {
            eprintln!("{}\n", w);
        }
    }
    wrong
}

#[test]
fn audit_final_differential() {
    let bin = match find_binary() {
        Some(b) => b,
        None => {
            eprintln!("SKIP: jx binary not found (audit_final)");
            return;
        }
    };
    let node = match find_node() {
        Some(n) => n,
        None => {
            eprintln!("SKIP: node binary not found (audit_final)");
            return;
        }
    };

    let cases = corpus();
    let wrong = sweep(&bin, &node, &cases, "audit_final corpus");
    assert!(
        wrong.is_empty(),
        "audit_final: {} of {} programs disagree with node",
        wrong.len(),
        cases.len()
    );
}

#[test]
fn audit_final_limitations() {
    let bin = match find_binary() {
        Some(b) => b,
        None => {
            eprintln!("SKIP: jx binary not found (audit_final limitations)");
            return;
        }
    };
    let node = match find_node() {
        Some(n) => n,
        None => {
            eprintln!("SKIP: node binary not found (audit_final limitations)");
            return;
        }
    };

    let cases = limitations();
    let mut wrong: Vec<String> = Vec::new();
    for c in &cases {
        let jx = run(&bin, c.src, c.name, "");
        // A limitation must be a *clean* rejection: never a signal, never a
        // hang, never a panic, and never a silently wrong value.
        match jx.outcome {
            Outcome::Err => {}
            Outcome::Signal => wrong.push(format!(
                "[{}] {} CRASH (signal) — {}\n     src : {}",
                c.cat,
                c.name,
                c.note,
                oneline(c.src)
            )),
            Outcome::Hang => wrong.push(format!(
                "[{}] {} HANG — {}\n     src : {}",
                c.cat,
                c.name,
                c.note,
                oneline(c.src)
            )),
            Outcome::Panic => wrong.push(format!(
                "[{}] {} PANIC — {}\n     src : {}",
                c.cat,
                c.name,
                c.note,
                oneline(c.src)
            )),
            Outcome::Ok => {
                let nd = run(&node, c.src, c.name, "var print=console.log;\n");
                let jx_out = normalize(&jx.stdout);
                let nd_out = normalize(&nd.stdout);
                if jx_out == nd_out || is_truncation(&jx_out, &nd_out) {
                    wrong.push(format!(
                        "[{}] {} NOW SUCCEEDS and agrees — remove from limitations()\n     src : {}",
                        c.cat,
                        c.name,
                        oneline(c.src)
                    ));
                } else {
                    wrong.push(format!(
                        "[{}] {} SUCCEEDED with a wrong value `{}` (node `{}`) — {}\n     src : {}",
                        c.cat,
                        c.name,
                        jx_out,
                        nd_out,
                        c.note,
                        oneline(c.src)
                    ));
                }
            }
        }
    }

    eprintln!("audit_final limitations: {} cases, {} clean rejections", cases.len(), cases.len() - wrong.len());
    for w in &wrong {
        eprintln!("{}\n", w);
    }
    assert!(
        wrong.is_empty(),
        "audit_final limitations: {} of {} cases are not clean rejections",
        wrong.len(),
        cases.len()
    );
}

#[test]
fn audit_final_open_bugs() {
    let bin = match find_binary() {
        Some(b) => b,
        None => {
            eprintln!("SKIP: jx binary not found (audit_final open bugs)");
            return;
        }
    };
    let node = match find_node() {
        Some(n) => n,
        None => {
            eprintln!("SKIP: node binary not found (audit_final open bugs)");
            return;
        }
    };

    let cases = open_bugs();
    let mut fixed: Vec<String> = Vec::new();
    for c in &cases {
        match compare(&bin, &node, c) {
            // Still broken: expected.
            Some(_) => {}
            // Now agrees with node: the bug is fixed, drop the entry.
            None => fixed.push(format!("[{}] {} — {}", c.cat, c.name, c.note)),
        }
    }
    if !fixed.is_empty() {
        eprintln!("{} OPEN BUG(S) NOW FIXED — remove from open_bugs():", fixed.len());
        for f in &fixed {
            eprintln!("  {}", f);
        }
    }
    assert!(
        fixed.is_empty(),
        "audit_final open_bugs: {} entr{} now agree with node and must be removed",
        fixed.len(),
        if fixed.len() == 1 { "y" } else { "ies" }
    );
}
