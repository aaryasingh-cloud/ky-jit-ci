//! Regression suite for F64 values that cross a function boundary.
//!
//! A floating-point value produced inside a function used to be corrupted on
//! the way out: a returned double printed as its raw IEEE-754 bits, and a
//! double *argument* was re-read through `I32ToF64` — an integer conversion of
//! its bits — so `f(1.1)` arrived as 4.6e18. Both came from the same root
//! cause: nothing typed what crosses a call boundary, so every parameter and
//! every call result was `JxValue`.
//!
//! Every case is `(name, js_source, expected)` where `expected` is one of
//! [`Expect::Value`] (exact integer), [`Expect::Float`] (a decimal float — the
//! backend must print a double *as* a double, not as its bits),
//! [`Expect::Out`], [`Expect::Err`] or [`Expect::Clean`].
//!
//! The real `jx` binary is driven through `std::process::Command` with a hard
//! 10s wall-clock budget; a signal (SIGILL/SIGSEGV/...) always fails. The
//! binary is located via `CARGO_TARGET_DIR`, and if it is absent every test
//! prints `SKIP` and returns, so `cargo test` never fails merely because the
//! binary was not built.
//!
//! Expected values are the `node` (V8) answers.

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
    ///
    /// No case in this file uses it any more — the last one was the stale
    /// "float `%` must error" case, which the `Op::F64Mod` hook turned into a
    /// value — but the harness keeps the outcome wired so a case that *must*
    /// fail can be written without re-deriving it.
    #[allow(dead_code)]
    Err,
    /// Exit 0 and nothing crashed or hung; the value is not pinned.
    Clean,
}

impl Expect {
    fn describe(&self) -> String {
        match self {
            Expect::Value(v) => format!("integer {}", v),
            Expect::Float(f) => format!("float {}", f),
            Expect::Out(s) => format!("stdout `{}`", s),
            Expect::Err => "clean error (non-zero exit, no panic, no signal)".to_string(),
            Expect::Clean => "clean run (exit 0, no crash, no hang)".to_string(),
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
        "jx-f64-{}-{}-{}",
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
        Expect::Clean => match &run.outcome {
            Outcome::Ok => Ok(()),
            _ => Err(run.actual()),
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
fn f64_returned_from_function_prints_as_float() {
    with_binary("f64_returned_from_function_prints_as_float", |bin| {
        run_group(
            "f64_returned_from_function_prints_as_float",
            bin,
            &[
                case(
                    "const_fold_no_params",
                    "function f(){return 2.5+4;} print(f());",
                    Expect::Float(6.5),
                ),
                case(
                    "local_float_let",
                    "function f(r){let d=2.5; return d;} print(f(4));",
                    Expect::Float(2.5),
                ),
                case(
                    "param_plus_float",
                    "function f(r){return r+2.5;} print(f(4));",
                    Expect::Float(6.5),
                ),
                case(
                    "param_minus_float",
                    "function f(r){return r-2.5;} print(f(4));",
                    Expect::Float(1.5),
                ),
                case(
                    "param_times_float",
                    "function f(r){return r*2.5;} print(f(4));",
                    Expect::Float(10.0),
                ),
                case(
                    "float_plus_param",
                    "function f(r){return 2.5+r;} print(f(4));",
                    Expect::Float(6.5),
                ),
                case(
                    "through_a_let",
                    "function f(r){let x=r; return x+2.5;} print(f(4));",
                    Expect::Float(6.5),
                ),
            ],
        );
    });
}

// ===========================================================================
// Baseline — these already worked and must keep working.
// ===========================================================================

#[test]
fn f64_baseline_unchanged() {
    with_binary("f64_baseline_unchanged", |bin| {
        run_group(
            "f64_baseline_unchanged",
            bin,
            &[
                case("main_int_times_float", "let r=3; return r*2.5;", Expect::Float(7.5)),
                case(
                    "main_int_times_float_var",
                    "let r=3; let d=2.5; return r*d;",
                    Expect::Float(7.5),
                ),
                case(
                    "main_float_add",
                    "let a=1.5; let b=2.5; return a+b;",
                    Expect::Float(4.0),
                ),
                // An integer return from a function still prints as an integer.
                case(
                    "int_return_from_function",
                    "function f(r){return r;} print(f(4));",
                    Expect::Value(4),
                ),
                case(
                    "int_return_ignores_local_float",
                    "function f(r){let d=2.5; return r;} print(f(4));",
                    Expect::Value(4),
                ),
            ],
        );
    });
}

// ===========================================================================
// A double ARGUMENT used to be re-read through `I32ToF64` — an integer
// conversion of its bits — so `f(1.1)` arrived as 4.6e18.
// ===========================================================================

#[test]
fn f64_argument_into_function() {
    with_binary("f64_argument_into_function", |bin| {
        run_group(
            "f64_argument_into_function",
            bin,
            &[
                case(
                    "literal_double_arg",
                    "function f(r){ return r*2.0; } print(f(1.1));",
                    Expect::Float(2.2),
                ),
                case(
                    "double_arg_through_var",
                    "let a=1.1; function f(r){ return r*2.0; } print(f(a));",
                    Expect::Float(2.2),
                ),
                case(
                    "double_arg_plus_float",
                    "function f(r){ return r+2.5; } print(f(1.1));",
                    Expect::Float(3.6),
                ),
                case(
                    "two_double_args",
                    "function f(a,b){ return a*b+1.5; } print(f(2.5,4.0));",
                    Expect::Float(11.5),
                ),
                // The value itself, not just how it prints: `<main>`'s F64
                // result is decoded by the driver, bypassing `print`.
                case(
                    "double_arg_value_round_trip",
                    "function f(r){ return r*2.0; } let q=f(1.1); return q*1.0;",
                    Expect::Float(2.2),
                ),
            ],
        );
    });
}

// ===========================================================================
// Doubles that live in locals, loops and branches inside a function.
// ===========================================================================

#[test]
fn f64_inside_function_body() {
    with_binary("f64_inside_function_body", |bin| {
        run_group(
            "f64_inside_function_body",
            bin,
            &[
                case(
                    "chain_of_float_locals",
                    "function f(r){ let x=r; let y=x*2.0; let z=y*3.0; return x+y+z; } print(f(1.1));",
                    Expect::Float(9.9),
                ),
                case(
                    "float_accumulator_while",
                    "function f(n){ let s=0.0; let i=0; while(i<n){ s = s + 1.5; i=i+1; } return s; } print(f(4));",
                    Expect::Float(6.0),
                ),
                case(
                    "float_accumulator_for",
                    "function f(n){ let s=0.0; for(let i=0;i<n;i=i+1){ s = s + 0.5; } return s; } print(f(4));",
                    Expect::Float(2.0),
                ),
                case(
                    "float_in_branches",
                    "function f(n){ let s=0.0; let i=0; while(i<n){ if(i==2){ s=s+10.5; } else { s=s+0.25; } i=i+1; } return s; } print(f(4));",
                    Expect::Float(11.25),
                ),
                case(
                    "mixed_div_and_mul",
                    "function f(x){ return x/2.0 + x*3.0 - 1.25; } print(f(10.0));",
                    Expect::Float(33.75),
                ),
            ],
        );
    });
}

// ===========================================================================
// The proofs must cross more than one call, and must survive a call made from
// inside a branch (where the callee arrives as a block parameter).
// ===========================================================================

#[test]
fn f64_across_nested_calls() {
    with_binary("f64_across_nested_calls", |bin| {
        run_group(
            "f64_across_nested_calls",
            bin,
            &[
                case(
                    "one_hop",
                    "function g(x){ return x*2.0; } function f(r){ return g(r)+1.5; } print(f(4.0));",
                    Expect::Float(9.5),
                ),
                case(
                    "two_hops",
                    "function h(x){return x+0.5;} function g(x){ return h(x)*2.0; } function f(r){ return g(r)+1.5; } print(f(4.0));",
                    Expect::Float(10.5),
                ),
                case(
                    "call_from_inside_a_branch",
                    "function inc(x){ return x*2.0; } function f(a){ if(a>0){ return inc(a); } return 0.0; } print(f(1.5));",
                    Expect::Float(3.0),
                ),
                // Both arms return, so the block after the `if` is dead. Its
                // `return undefined` must not widen the real F64 return type.
                case(
                    "both_arms_return_a_double",
                    "let arr=[1.5,2.5,3.5,4.5]; function pick(n,a){ if(n>2){ return a[3]; } else { return a[0]; } } print(pick(5,arr));",
                    Expect::Float(4.5),
                ),
                case(
                    "double_from_array_element_in_function",
                    "let arr=[1.5,2.5,3.5,4.5]; function total(a){ let s=0.0; for(let i=0;i<a.length;i=i+1){ s=s+a[i]; } return s; } print(total(arr));",
                    Expect::Float(12.0),
                ),
                case(
                    "recursive_caller_still_terminates",
                    "function f(n){ if(n<=0){return 0;} return f(n-1); } return f(5);",
                    Expect::Value(0),
                ),
                case(
                    "fib_with_float_result",
                    "function fib(n){ if(n<2){return n;} return fib(n-1)+fib(n-2); } function f(){ return fib(10)*1.5; } print(f());",
                    Expect::Float(82.5),
                ),
            ],
        );
    });
}

// ===========================================================================
// A parameter is not a constant. Carrying one call site's range proof into the
// callee used to fold `n - 1` to a literal, turning `fib` into an infinite
// recursion (stack overflow).
// ===========================================================================

#[test]
fn f64_param_is_not_a_constant() {
    with_binary("f64_param_is_not_a_constant", |bin| {
        run_group(
            "f64_param_is_not_a_constant",
            bin,
            &[
                case(
                    "recursive_fib_15",
                    "function fib(n) { if (n < 2) { return n; } else { return fib(n - 1) + fib(n - 2); } } return fib(15);",
                    Expect::Value(610),
                ),
                case(
                    "recursive_fib_20",
                    "function fib(n) { if (n < 2) { return n; } else { return fib(n - 1) + fib(n - 2); } } return fib(20);",
                    Expect::Value(6765),
                ),
                case(
                    "recursive_countdown",
                    "function f(n){ if(n<=0){return 0;} return f(n-1); } return f(50);",
                    Expect::Value(0),
                ),
                case(
                    "same_function_two_int_args",
                    "function f(x){ return x+1; } return f(5) + f(7);",
                    Expect::Value(14),
                ),
            ],
        );
    });
}

// ===========================================================================
// `%` on function parameters: the same missing boundary type made the lowering
// reject `a % b` outright, because the probe pass ran before the call sites
// had proved the parameters to be integers.
// ===========================================================================

#[test]
fn f64_mod_through_call() {
    with_binary("f64_mod_through_call", |bin| {
        run_group(
            "f64_mod_through_call",
            bin,
            &[
                case(
                    "mod_through_call",
                    "function m(a,b){return a%b;} print(m(10,3));",
                    Expect::Value(1),
                ),
                // A fractional operand is answered exactly, not rejected: the
                // lowering emits `Op::F64Mod` for a double `%` (the IEEE-754
                // remainder, truncated toward zero — JS `%` semantics), so the
                // native tier and the VM both agree with node. This case used
                // to assert a clean error, which went stale the day that hook
                // landed; it now pins the value node answers.
                case(
                    "mod_on_a_float_is_exact",
                    "let a=1.5; return a%2;",
                    Expect::Float(1.5),
                ),
                // The sign of the dividend is kept (`-7.5 % 2` is `-1.5`, not
                // `0.5`): a remainder that took the absolute value would pass
                // the case above and still be wrong.
                case(
                    "mod_negative_fractional_dividend",
                    "let a=-7.5; return a%2;",
                    Expect::Float(-1.5),
                ),
                // A fractional *divisor* on a whole dividend.
                case(
                    "mod_fractional_divisor",
                    "let a=5; let b=1.5; return a%b;",
                    Expect::Float(0.5),
                ),
                // Both operands fractional: the result is the exact double
                // node prints, not a rounded decimal.
                case(
                    "mod_both_fractional",
                    "let a=0.5; let b=0.1; return a%b;",
                    Expect::Float(0.09999999999999998),
                ),
                // A zero divisor is `NaN` (never a trap, never `Infinity`).
                case(
                    "mod_float_by_zero",
                    "let a=1.5; return a%0;",
                    Expect::Out("NaN"),
                ),
            ],
        );
    });
}
