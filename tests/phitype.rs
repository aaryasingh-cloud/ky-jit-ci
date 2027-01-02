//! Regression suite for the *type* a merge point gives the values arriving on
//! its edges.
//!
//! A variable initialised as an integer and reassigned to a double on one path
//! kept the integer type at the merge, so the double's raw IEEE-754 bits were
//! used as an integer:
//!
//! ```js
//! let x = 0; if (1) { x = 2.5; } print(x);   // was 4612811918334230528
//! let s = 0; for (let i=0;i<5;i=i+1) { s = s + 1.5; } print(s);  // was 4886674138783019008
//! ```
//!
//! Two root causes, one fix. `type_of_uncached` had no `Expr::Ternary` and no
//! `Expr::Assign` arm, so a conditional expression and an assignment
//! expression were both typed `JxValue` — integer-by-default in this subset —
//! and a double flowing through either was read back through `I32ToF64` as its
//! own bits. And a merge block's parameters were typed from the *pre-split*
//! binding rather than the join of its edges' types, so `I32 ⊔ F64` never
//! happened.
//!
//! The fix lands the join on `F64` (a double represents every i32 exactly, so
//! the merge picks one representation and the integer edge is converted on the
//! way in — what V8 does at a representation change) and inserts that
//! conversion. `JxValue` would not do: it is integer-by-default here, so
//! joining to it leaves the bug in place.
//!
//! Every case is `(name, js_source, expected)`. Expected values are the `node`
//! (V8) answers. The real `jx` binary is driven through
//! `std::process::Command` with a hard 10s wall-clock budget; a signal
//! (SIGILL/SIGSEGV/...) always fails. The binary is located via
//! `CARGO_TARGET_DIR`, and if it is absent every test prints `SKIP` and
//! returns, so `cargo test` never fails merely because the binary was not
//! built.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// Wall-clock budget per program — `timeout 10` semantics.
const TIMEOUT: Duration = Duration::from_secs(10);
/// Poll granularity while waiting for the child.
const POLL: Duration = Duration::from_millis(5);
/// Tolerance for [`Expect::Float`].
const EPS: f64 = 1e-9;

#[derive(Clone, Copy, Debug)]
enum Expect {
    /// stdout must be exactly this integer.
    Value(i64),
    /// stdout must be this float, printed as a decimal.
    Float(f64),
    /// stdout, lines joined by one space, must equal this string.
    Out(&'static str),
    /// A clean non-zero exit: no panic, no signal.
    Err,
}

impl Expect {
    fn describe(&self) -> String {
        match self {
            Expect::Value(v) => format!("integer {}", v),
            Expect::Float(f) => format!("float {}", f),
            Expect::Out(s) => format!("stdout `{}`", s),
            Expect::Err => "clean error (non-zero exit, no panic, no signal)".to_string(),
        }
    }
}

struct Case {
    name: &'static str,
    src: String,
    expect: Expect,
}

fn case(name: &'static str, src: &str, expect: Expect) -> Case {
    Case { name, src: src.to_string(), expect }
}

#[derive(Debug)]
enum Outcome {
    Ok,
    Err(i32),
    Signal(i32),
    Hang,
    Panic(String),
    Broken(String),
}

struct Run {
    outcome: Outcome,
    stdout: String,
    stderr: String,
}

impl Run {
    fn actual(&self) -> String {
        match &self.outcome {
            Outcome::Ok => {
                let out = normalize(&self.stdout);
                if out.is_empty() {
                    "exited 0, printed nothing".to_string()
                } else {
                    format!("exited 0, printed `{}`", out)
                }
            }
            Outcome::Err(code) => {
                let first = first_line(&self.stderr);
                if first.is_empty() {
                    format!("exited {} (clean error, no output)", code)
                } else {
                    format!("exited {}: {}", code, first)
                }
            }
            Outcome::Signal(sig) => format!(
                "killed by signal {}{} — CRASH, not a clean error",
                sig,
                signal_name(*sig)
            ),
            Outcome::Hang => "HANG: still running after 10s".to_string(),
            Outcome::Panic(m) => format!("compiler PANIC: {}", m),
            Outcome::Broken(m) => format!("harness error: {}", m),
        }
    }
}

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

fn run_jx(bin: &Path, src: &str, name: &str) -> Run {
    static SEQ: AtomicUsize = AtomicUsize::new(0);
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let base = std::env::temp_dir().join(format!(
        "jx-phitype-{}-{}-{}",
        std::process::id(),
        sanitize(name),
        n
    ));
    let js = base.with_extension("js");
    let outp = base.with_extension("out");
    let errp = base.with_extension("err");

    let broken = |m: String| Run {
        outcome: Outcome::Broken(m),
        stdout: String::new(),
        stderr: String::new(),
    };

    if let Err(e) = fs::write(&js, src) {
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
            cleanup(&js, &outp, &errp);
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
                cleanup(&js, &outp, &errp);
                return broken(format!("wait failed: {}", e));
            }
        }
    };

    let stdout = fs::read_to_string(&outp).unwrap_or_default();
    let stderr = fs::read_to_string(&errp).unwrap_or_default();
    cleanup(&js, &outp, &errp);

    let outcome = match status {
        None => Outcome::Hang,
        Some(s) => {
            if let Some(marker) = panic_marker(&stderr) {
                Outcome::Panic(marker)
            } else if let Some(sig) = exit_signal(&s) {
                Outcome::Signal(sig)
            } else {
                match s.code() {
                    Some(0) => Outcome::Ok,
                    Some(code) => Outcome::Err(code),
                    None => Outcome::Broken("exit status with neither code nor signal".into()),
                }
            }
        }
    };

    Run { outcome, stdout, stderr }
}

fn cleanup(js: &Path, outp: &Path, errp: &Path) {
    let _ = fs::remove_file(js);
    let _ = fs::remove_file(outp);
    let _ = fs::remove_file(errp);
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

fn signal_name(sig: i32) -> &'static str {
    match sig {
        4 => " (SIGILL)",
        6 => " (SIGABRT)",
        8 => " (SIGFPE)",
        11 => " (SIGSEGV)",
        _ => "",
    }
}

fn panic_marker(stderr: &str) -> Option<String> {
    for line in stderr.lines() {
        let l = line.trim();
        if l.contains("panicked") || l.contains("fatal runtime error") {
            return Some(l.to_string());
        }
    }
    None
}

fn sanitize(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_alphanumeric() { c } else { '_' })
        .collect()
}

fn normalize(s: &str) -> String {
    s.lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

fn first_line(s: &str) -> String {
    s.lines().next().unwrap_or("").trim().to_string()
}

fn close(got: f64, want: f64) -> bool {
    (got - want).abs() <= EPS.max(EPS * want.abs())
}

fn check(expect: &Expect, run: &Run) -> Result<(), String> {
    match expect {
        Expect::Value(want) => match &run.outcome {
            Outcome::Ok => {
                let got = normalize(&run.stdout);
                match got.parse::<i64>() {
                    Ok(v) if v == *want => Ok(()),
                    Ok(v) => Err(format!("printed `{}`, want integer {}", v, want)),
                    Err(_) => Err(format!(
                        "printed `{}` which is not an integer, want {}",
                        got, want
                    )),
                }
            }
            _ => Err(run.actual()),
        },
        // Strict on purpose: a double must print as a decimal. Accepting the
        // raw IEEE-754 bits here would let the original bug straight back in.
        Expect::Float(want) => match &run.outcome {
            Outcome::Ok => {
                let got = normalize(&run.stdout);
                match got.parse::<f64>() {
                    Ok(v) if close(v, *want) => Ok(()),
                    Ok(v) => Err(format!("printed `{}`, want float {}", v, want)),
                    Err(_) => Err(format!(
                        "printed `{}` which is not a decimal float, want {} \
                         (raw IEEE-754 bits are the bug this suite pins)",
                        got, want
                    )),
                }
            }
            _ => Err(run.actual()),
        },
        Expect::Out(want) => match &run.outcome {
            Outcome::Ok => {
                let got = normalize(&run.stdout);
                if got == *want {
                    Ok(())
                } else {
                    Err(format!("printed `{}`, want `{}`", got, want))
                }
            }
            _ => Err(run.actual()),
        },
        Expect::Err => match &run.outcome {
            Outcome::Err(_) => Ok(()),
            Outcome::Ok => Err(format!(
                "exited 0 (printed `{}`), want a clean error",
                normalize(&run.stdout)
            )),
            _ => Err(format!("{} — want a clean error", run.actual())),
        },
    }
}

fn run_group(group: &str, bin: &Path, cases: &[Case]) {
    let mut pass = 0usize;
    let mut failures: Vec<String> = Vec::new();

    for c in cases {
        let run = run_jx(bin, &c.src, c.name);
        match check(&c.expect, &run) {
            Ok(()) => pass += 1,
            Err(why) => failures.push(format!(
                "[{}] {}\n     program : {}\n     expected: {}\n     actual  : {}",
                group,
                c.name,
                oneline(&c.src),
                c.expect.describe(),
                why
            )),
        }
    }

    eprintln!("{}: {}/{} pass", group, pass, cases.len());

    if !failures.is_empty() {
        panic!(
            "group `{}`: {}/{} case(s) FAILED\n\n{}",
            group,
            failures.len(),
            cases.len(),
            failures.join("\n\n")
        );
    }
}

fn oneline(s: &str) -> String {
    let t: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if t.len() > 160 {
        format!("{}...", &t[..160])
    } else {
        t
    }
}

fn with_binary<F: FnOnce(&Path)>(group: &str, f: F) {
    match find_binary() {
        Some(bin) => f(&bin),
        None => {
            eprintln!("SKIP: jx binary not found (group `{}`)", group);
        }
    }
}

// ===========================================================================
// The reported repros — every one printed raw IEEE-754 bits before the fix.
// ===========================================================================

#[test]
fn phitype_merge_int_then_float() {
    with_binary("phitype_merge_int_then_float", |bin| {
        run_group(
            "phitype_merge_int_then_float",
            bin,
            &[
                case(
                    "if_then_only",
                    "let x = 0;\nif (1) { x = 2.5; }\nprint(x);",
                    Expect::Float(2.5),
                ),
                case(
                    "if_float_then_int",
                    "let x = 0.0;\nif (1) { x = 3; }\nprint(x);",
                    Expect::Value(3),
                ),
                case(
                    "if_else_both_float",
                    "let x = 0;\nif (1) { x = 2.5; } else { x = 1.5; }\nprint(x);",
                    Expect::Float(2.5),
                ),
                case(
                    "if_else_int_and_float",
                    "let x = 0;\nif (0) { x = 2.5; } else { x = 7; }\nprint(x);",
                    Expect::Value(7),
                ),
                case(
                    "two_vars_one_each_way",
                    "let a = 0; let b = 0.0;\nif (1) { a = 1.5; b = 2; }\nprint(a);\nprint(b);",
                    Expect::Out("1.5 2"),
                ),
                case(
                    "merge_then_arith",
                    "let x = 0;\nif (1) { x = 1.5; }\nprint(x + 1.0);\nprint(x * 2.0);",
                    Expect::Out("2.5 3"),
                ),
                case(
                    "nested_if_in_for",
                    "let x = 0;\nfor (let i = 0; i < 3; i = i + 1) { if (i == 1) { x = 2.5; } }\nprint(x);",
                    Expect::Float(2.5),
                ),
                case(
                    "fn_local_if",
                    "function f(c) { let x = 0; if (c) { x = 2.5; } return x; }\nprint(f(1));",
                    Expect::Float(2.5),
                ),
                case(
                    "fn_local_if_int_arm",
                    "function f(c) { let x = 0.0; if (c) { x = 4; } return x; }\nprint(f(1));",
                    Expect::Value(4),
                ),
            ],
        );
    });
}

#[test]
fn phitype_loop_accumulator() {
    with_binary("phitype_loop_accumulator", |bin| {
        run_group(
            "phitype_loop_accumulator",
            bin,
            &[
                case(
                    "for_accum",
                    "let s = 0;\nfor (let i = 0; i < 5; i = i + 1) { s = s + 1.5; }\nprint(s);",
                    Expect::Float(7.5),
                ),
                case(
                    "for_accum_three",
                    "let x = 0;\nfor (let i = 0; i < 3; i = i + 1) { x = x + 1.5; }\nprint(x);",
                    Expect::Float(4.5),
                ),
                case(
                    "while_accum",
                    "let x = 0;\nwhile (x < 3) { x = x + 0.5; }\nprint(x);",
                    Expect::Value(3),
                ),
                case(
                    "do_while_accum",
                    "let x = 0;\ndo { x = x + 0.5; } while (x < 2);\nprint(x);",
                    Expect::Value(2),
                ),
                case(
                    "for_float_start",
                    "let s = 0.0;\nfor (let i = 0; i < 4; i = i + 1) { s = s + 1; }\nprint(s);",
                    Expect::Value(4),
                ),
                case(
                    "loop_break_carries_float",
                    "let x = 0;\nfor (let i = 0; i < 5; i = i + 1) { x = x + 1.5; if (i == 1) { break; } }\nprint(x);",
                    Expect::Float(3.0),
                ),
                case(
                    "nested_loops",
                    "let s = 0;\nfor (let i = 0; i < 3; i = i + 1) { for (let j = 0; j < 2; j = j + 1) { s = s + 0.5; } }\nprint(s);",
                    Expect::Float(3.0),
                ),
                case(
                    "loop_continue",
                    "let s = 0;\nfor (let i = 0; i < 4; i = i + 1) { if (i == 1) { continue; } s = s + 1.5; }\nprint(s);",
                    Expect::Float(4.5),
                ),
                // The integer path must stay an integer: the join is only
                // widened when an edge really carries a double.
                case(
                    "int_accum_unchanged",
                    "let s = 0;\nfor (let i = 0; i < 10; i = i + 1) { s = s + i; }\nprint(s);",
                    Expect::Value(45),
                ),
            ],
        );
    });
}

#[test]
fn phitype_conditional_expression() {
    with_binary("phitype_conditional_expression", |bin| {
        run_group(
            "phitype_conditional_expression",
            bin,
            &[
                case(
                    "ternary_operand",
                    "let s = 2.0;\nprint(s + (1 == 1 ? 1.5 : 2.5));",
                    Expect::Float(3.5),
                ),
                case(
                    "ternary_operand_int_arms",
                    "let s = 2.0;\nprint(s + (1 == 2 ? 1 : 3));",
                    Expect::Float(5.0),
                ),
                case(
                    "ternary_return",
                    "function f(c) { return c ? 1.5 : 2.5; }\nprint(f(1));",
                    Expect::Float(1.5),
                ),
                case(
                    "ternary_return_other_arm",
                    "function f(c) { return c ? 1.5 : 2.5; }\nprint(f(0));",
                    Expect::Float(2.5),
                ),
                case(
                    "ternary_in_loop",
                    "let s = 0;\nfor (let i = 0; i < 3; i = i + 1) { s = s + (i == 1 ? 1.5 : 0.5); }\nprint(s);",
                    Expect::Float(2.5),
                ),
                case(
                    "assign_expr_value",
                    "let x = 0.0;\nprint((x = 2.5));",
                    Expect::Float(2.5),
                ),
                case(
                    "assign_expr_operand",
                    "let s = 1.0;\nprint(s + (t = 2.5));",
                    Expect::Float(3.5),
                ),
            ],
        );
    });
}

// ===========================================================================
// Baseline — these already worked and must keep working.
// ===========================================================================

#[test]
fn phitype_integer_merges_unchanged() {
    with_binary("phitype_integer_merges_unchanged", |bin| {
        run_group(
            "phitype_integer_merges_unchanged",
            bin,
            &[
                case(
                    "if_reassign_int",
                    "let x = 5;\nif (1) { x = 6; }\nprint(x + x);",
                    Expect::Value(12),
                ),
                case(
                    "if_else_int",
                    "let x = 5;\nif (0) { x = 6; } else { x = 7; }\nprint(x);",
                    Expect::Value(7),
                ),
                case(
                    "loop_int_accum",
                    "let s = 0;\nfor (let i = 0; i < 10; i = i + 1) { s = s + i; }\nprint(s);",
                    Expect::Value(45),
                ),
                case(
                    "while_int",
                    "let n = 0;\nwhile (n < 7) { n = n + 1; }\nprint(n);",
                    Expect::Value(7),
                ),
                case(
                    "switch_reassign",
                    "let x = 1;\nswitch (2) { case 1: x = 10; break; case 2: x = 20; break; default: x = 30; }\nprint(x);",
                    Expect::Value(20),
                ),
                case(
                    "switch_no_match",
                    "let x = 1;\nswitch (9) { case 1: x = 10; break; default: x = 30; }\nprint(x);",
                    Expect::Value(30),
                ),
                case(
                    "fib",
                    "function fib(n){if(n<2){return n;} return fib(n-1)+fib(n-2);}\nprint(fib(20));",
                    Expect::Value(6765),
                ),
                case(
                    "float_arith_plain",
                    "let a = 1.5; let b = 2.5;\nprint(a + b);",
                    Expect::Float(4.0),
                ),
                case(
                    "float_param",
                    "function f(x){return x*2.5;}\nprint(f(4));",
                    Expect::Float(10.0),
                ),
                case(
                    "array_mixed_elems",
                    "let a = [1,2.5,3];\nprint(a[0]+0.5);",
                    Expect::Float(1.5),
                ),
                case(
                    "array_store_float",
                    "let a = [1,2,3];\na[1]=2.5;\nprint(a[0]);\nprint(a[1]);\nprint(a[2]);",
                    Expect::Out("1 2.5 3"),
                ),
                case(
                    "for_of",
                    "let s = 0;\nfor (const v of [1,2,3]) { s = s + v; }\nprint(s);",
                    Expect::Value(6),
                ),
                case(
                    "ternary_int_arms",
                    "let x = 1 == 1 ? 5 : 6;\nprint(x);",
                    Expect::Value(5),
                ),
                case(
                    "logical_value",
                    "let a = 1; let b = 0;\nprint(a && b || 3);",
                    Expect::Value(3),
                ),
            ],
        );
    });
}

// ===========================================================================
// A boundary that genuinely mixes int and float answers the promoted value —
// node's answer, never a silent miscompile. Both sites below used to be clean
// rejections while a phi seeded with an int could not later carry a float.
// ===========================================================================

#[test]
fn phitype_mixed_boundary_answers_node() {
    with_binary("phitype_mixed_boundary_answers_node", |bin| {
        run_group(
            "phitype_mixed_boundary_answers_node",
            bin,
            &[
                case(
                    "call_with_int_and_float",
                    "function f(x) { return x + 1; }\nprint(f(1));\nprint(f(2.5));",
                    Expect::Out("2 3.5"),
                ),
                case(
                    "return_int_and_float",
                    "function f(c) { if (c) { return 1; } return 2.5; }\nprint(f(1));",
                    Expect::Out("1"),
                ),
            ],
        );
    });
}
