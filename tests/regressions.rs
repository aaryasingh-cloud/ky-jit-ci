//! Regression suite for the JX-IR JavaScript compiler (`jx` binary).
//!
//! Every case is `(name, js_source, expected)` where `expected` is one of:
//!
//!   * [`Expect::Value`]  — the program must print exactly this integer,
//!   * [`Expect::Float`]  — the program must print this float,
//!   * [`Expect::Out`]   — the program's stdout (lines joined by one space)
//!                          must equal this string exactly (multi-`print`),
//!   * [`Expect::Err`]   — a clean non-zero exit (no panic, no signal),
//!   * [`Expect::Clean`] — exit 0, no crash / no hang (value not pinned),
//!   * [`Expect::AnyOf`] — any one of several accepted outcomes.
//!
//! The real `jx` binary is driven through `std::process::Command` with a hard
//! 10s wall-clock budget (`timeout 10` semantics): a program still running at
//! the deadline is killed and reported as `HANG`. A program killed by a signal
//! (SIGILL/SIGSEGV/SIGABRT/...) is reported as `Signal(n)` and always fails —
//! including for [`Expect::Err`], which demands a *clean* error. A Rust panic
//! or `fatal runtime error` in the compiler itself is reported as `Panic`.
//!
//! The binary is located via `CARGO_TARGET_DIR` (falling back to
//! `target/debug/jx`); if it does not exist every test prints
//! `SKIP: jx binary not found` and returns, so `cargo test` never fails merely
//! because the binary was not built.
//!
//! Expected values are the `node` (V8) answers — they are the CORRECT
//! behaviour, not a snapshot of what `jx` does today. Tests named
//! `inflight_*` pin bugs whose fixes are still in flight; they are expected to
//! be red until the fix lands and are deliberately NOT `#[ignore]`d.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// Wall-clock budget per program — `timeout 10` semantics.
const TIMEOUT: Duration = Duration::from_secs(10);
/// Poll granularity while waiting for the child.
const POLL: Duration = Duration::from_millis(5);
/// Absolute/relative tolerance for [`Expect::Float`].
const EPS: f64 = 1e-9;

// ---------------------------------------------------------------------------
// Expectations
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
enum Expect {
    /// stdout must be exactly this integer.
    Value(i64),
    /// stdout must be this float. Two print conventions are accepted: a
    /// decimal float (`1.5`) or the raw IEEE-754 bits of the float printed as
    /// an integer (`4609434218613702656`) — the backend has used both.
    Float(f64),
    /// stdout, with lines joined by a single space, must equal this string.
    Out(&'static str),
    /// A clean non-zero exit: no panic message, no signal.
    Err,
    /// Exit 0 and nothing crashed or hung; the printed value is not pinned.
    Clean,
    /// Any one of these outcomes is acceptable (used where the brief allows
    /// more than one correct shape, e.g. `Err` *or* the undefined sentinel).
    AnyOf(&'static [Expect]),
}

impl Expect {
    fn describe(&self) -> String {
        match self {
            Expect::Value(v) => format!("integer {}", v),
            Expect::Float(f) => format!("float {}", f),
            Expect::Out(s) => format!("stdout `{}`", s),
            Expect::Err => "clean error (non-zero exit, no panic, no signal)".to_string(),
            Expect::Clean => "clean run (exit 0, no crash, no hang)".to_string(),
            Expect::AnyOf(list) => {
                let parts: Vec<String> = list.iter().map(|e| e.describe()).collect();
                format!("any of [{}]", parts.join(" | "))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Cases
// ---------------------------------------------------------------------------

struct Case {
    name: &'static str,
    src: String,
    expect: Expect,
}

fn case(name: &'static str, src: &str, expect: Expect) -> Case {
    Case {
        name,
        src: src.to_string(),
        expect,
    }
}

// ---------------------------------------------------------------------------
// Running the binary
// ---------------------------------------------------------------------------

#[derive(Debug)]
enum Outcome {
    /// Exited 0.
    Ok,
    /// Exited non-zero without a panic marker and without a signal.
    Err(i32),
    /// Killed by a signal (4 = SIGILL, 6 = SIGABRT, 11 = SIGSEGV, ...).
    Signal(i32),
    /// Still alive at the deadline; killed by the harness.
    Hang,
    /// The compiler itself panicked / hit a fatal runtime error.
    Panic(String),
    /// The harness could not run the program at all.
    Broken(String),
}

struct Run {
    outcome: Outcome,
    stdout: String,
    stderr: String,
}

impl Run {
    /// One-line description of what actually happened.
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
            Outcome::Hang => "HANG: still running after 10s, killed by the harness".to_string(),
            Outcome::Panic(m) => format!("compiler PANIC: {}", m),
            Outcome::Broken(m) => format!("harness error: {}", m),
        }
    }

    /// Trailing stderr context, for the failure report.
    fn context(&self) -> String {
        let err = normalize(&self.stderr);
        if err.is_empty() {
            String::new()
        } else {
            format!("\n     stderr : {}", abbrev(&err, 200))
        }
    }
}

/// Locate the `jx` binary: `CARGO_TARGET_DIR` first, then the conventional
/// `target/debug/jx` relative to the manifest dir and the cwd.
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

/// Run one program under `jx` with a hard timeout.
fn run_jx(bin: &Path, src: &str, name: &str) -> Run {
    static SEQ: AtomicUsize = AtomicUsize::new(0);
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let base = std::env::temp_dir().join(format!(
        "jx-regr-{}-{}-{}",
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

    // Output goes to files, not pipes, so a chatty program can never deadlock
    // the harness against a full pipe buffer.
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

    Run {
        outcome,
        stdout,
        stderr,
    }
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
        9 => " (SIGKILL)",
        11 => " (SIGSEGV)",
        15 => " (SIGTERM)",
        _ => "",
    }
}

/// A Rust panic or a fatal runtime error inside the compiler is never an
/// acceptable outcome — not even for [`Expect::Err`].
fn panic_marker(stderr: &str) -> Option<String> {
    for line in stderr.lines() {
        let l = line.trim();
        if l.contains("panicked")
            || l.contains("fatal runtime error")
            || l.contains("stack overflow")
            || l.contains("abort")
        {
            return Some(abbrev(l, 160));
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Comparison
// ---------------------------------------------------------------------------

/// stdout with surrounding whitespace dropped and lines joined by one space.
fn normalize(s: &str) -> String {
    s.lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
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
        Expect::Float(want) => match &run.outcome {
            Outcome::Ok => {
                let got = normalize(&run.stdout);
                if let Ok(v) = got.parse::<f64>() {
                    if close(v, *want) {
                        return Ok(());
                    }
                    return Err(format!("printed `{}`, want float {}", got, want));
                }
                // The backend also prints an F64 result as its raw bits.
                if let Ok(bits) = got.parse::<i64>() {
                    let v = f64::from_bits(bits as u64);
                    if close(v, *want) {
                        return Ok(());
                    }
                    return Err(format!(
                        "printed `{}` (bits of {}), want float {}",
                        got, v, want
                    ));
                }
                Err(format!("printed `{}`, want float {}", got, want))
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
        Expect::AnyOf(list) => {
            let mut reasons: Vec<String> = Vec::new();
            for e in list.iter() {
                match check(e, run) {
                    Ok(()) => return Ok(()),
                    Err(r) => reasons.push(r),
                }
            }
            Err(format!(
                "no accepted outcome matched ({}): {}",
                list.len(),
                reasons.join(" ; ")
            ))
        }
    }
}

// ---------------------------------------------------------------------------
// Group runner
// ---------------------------------------------------------------------------

fn run_group(group: &str, bin: &Path, cases: &[Case]) {
    let mut pass = 0usize;
    let mut failures: Vec<String> = Vec::new();

    for c in cases {
        let run = run_jx(bin, &c.src, c.name);
        match check(&c.expect, &run) {
            Ok(()) => pass += 1,
            Err(why) => failures.push(format!(
                "[{}] {}\n     program : {}\n     expected: {}\n     actual  : {}{}",
                group,
                c.name,
                abbrev(&oneline(&c.src), 160),
                c.expect.describe(),
                why,
                run.context()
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

/// Every test goes through here so a missing binary skips instead of failing.
fn with_binary<F: FnOnce(&Path)>(group: &str, f: F) {
    match find_binary() {
        Some(bin) => f(&bin),
        None => {
            eprintln!("SKIP: jx binary not found (group `{}`)", group);
        }
    }
}

// ---------------------------------------------------------------------------
// Small string helpers
// ---------------------------------------------------------------------------

fn oneline(s: &str) -> String {
    s.replace('\n', "\\n").replace('\r', "")
}

fn abbrev(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    let head: String = s.chars().take(max).collect();
    format!("{}... ({} chars total)", head, s.chars().count())
}

fn first_line(s: &str) -> String {
    s.lines()
        .map(|l| l.trim())
        .find(|l| !l.is_empty())
        .unwrap_or("")
        .to_string()
}

fn sanitize(name: &str) -> String {
    name.chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect()
}

// ---------------------------------------------------------------------------
// Generated sources
// ---------------------------------------------------------------------------

/// A 20000-element array literal summed in a loop.
///
/// The elements come from a literal rather than `a[i] = i` growth because
/// storing past the end of an empty array is a separate, unpinned gap (it
/// traps today); this case pins only that a large array compiles, runs and
/// sums correctly.
fn large_array_src() -> String {
    const N: i64 = 20000;
    let mut src = String::with_capacity(N as usize * 6 + 96);
    src.push_str("let a=[");
    for i in 0..N {
        if i > 0 {
            src.push(',');
        }
        src.push_str(&i.to_string());
    }
    src.push_str("]; let s=0; for(let i=0;i<20000;i=i+1){s=s+a[i];} return s;");
    src
}

fn deep_parens(depth: usize) -> String {
    let mut s = String::with_capacity(depth * 2 + 1);
    for _ in 0..depth {
        s.push('(');
    }
    s.push('1');
    for _ in 0..depth {
        s.push(')');
    }
    s
}

// ===========================================================================
// BACKEND — already fixed; these must pass now
// ===========================================================================

#[test]
fn backend_signed_div_mod() {
    with_binary("backend_signed_div_mod", |bin| {
        run_group(
            "backend_signed_div_mod",
            bin,
            &[
                // `/` is IEEE-754 double division: node gives -2.3333333333333335
                // for 7 / -3, so these two can no longer be integer-pinned.
                case(
                    "neg_dividend_via_literal",
                    "let b=0-3;let a=7;return a/b;",
                    Expect::Out("-2.3333333333333335"),
                ),
                case(
                    "neg_dividend_via_unary",
                    "let a=0-7;let b=3;return a/b;",
                    Expect::Out("-2.3333333333333335"),
                ),
                case(
                    "neg_divisor_mod",
                    "let a=7;let b=0-3;return a%b;",
                    Expect::Value(1),
                ),
                case(
                    "neg_dividend_mod",
                    "let a=0-7;let b=3;return a%b;",
                    Expect::Value(-1),
                ),
                case(
                    "negated_dividend_div",
                    "let a=20;let b=6;return (0-a)/b;",
                    Expect::Out("-3.3333333333333335"),
                ),
            ],
        );
    });
}

#[test]
fn backend_div_mod() {
    with_binary("backend_div_mod", |bin| {
        run_group(
            "backend_div_mod",
            bin,
            &[
                // node: 100 / 7 === 14.285714285714286 (not integer 14).
                case("div_100_7", "let a=100;let b=7;return a/b;", Expect::Out("14.285714285714286")),
                case("mod_100_7", "let a=100;let b=7;return a%b;", Expect::Value(2)),
            ],
        );
    });
}

#[test]
fn backend_call_arity() {
    with_binary("backend_call_arity", |bin| {
        run_group(
            "backend_call_arity",
            bin,
            &[
                case(
                    "seven_params",
                    "function f(a,b,c,d,e,g,h){return a+b+c+d+e+g+h;} return f(1,2,3,4,5,6,7);",
                    Expect::Value(28),
                ),
                case(
                    "eight_params",
                    "function f(a,b,c,d,e,g,h,i){return a+b+c+d+e+g+h+i;} return f(1,2,3,4,5,6,7,8);",
                    Expect::Value(36),
                ),
            ],
        );
    });
}

#[test]
fn backend_array_indexing() {
    with_binary("backend_array_indexing", |bin| {
        let mut cases = vec![
            case(
                "store_at_variable_index",
                "let a=[10,20,30,40]; let i=2; let v=7; let junk={x:1}; a[i]=v; return a[2];",
                Expect::Value(7),
            ),
            case(
                "eight_locals_from_array",
                "let a=[11,22,33,44,55,66,77,88]; let z0=a[0];let z1=a[1];let z2=a[2];let z3=a[3];let z4=a[4];let z5=a[5];let z6=a[6]; return z0+z1+z2+z3+z4+z5+z6;",
                Expect::Value(308),
            ),
            case(
                "obj_array_and_call_mix",
                "function nop(x){return x;} let nums=[11,22,33,44,55,66,77,88]; let objs=[{p:0},{p:0}]; let v=7; nop(0); let z0=nums[0];let z1=nums[1];let z2=nums[2];let z3=nums[3];let z4=nums[4];let z5=nums[5]; let o=objs[0]; o.p=v; return z0+z1+z2+z3+z4+z5+o.p;",
                Expect::Value(238),
            ),
        ];
        cases.push(Case {
            name: "large_array_20000",
            src: large_array_src(),
            expect: Expect::Value(199990000),
        });
        run_group("backend_array_indexing", bin, &cases);
    });
}

// ===========================================================================
// LOWERING — already fixed; these must pass now
// ===========================================================================

#[test]
fn lowering_object_field_store() {
    with_binary("lowering_object_field_store", |bin| {
        run_group(
            "lowering_object_field_store",
            bin,
            &[
                case(
                    "store_second_field",
                    "let o={a:1,b:2,c:3}; o.b=20; return o.a;",
                    Expect::Value(1),
                ),
                case(
                    "store_third_field",
                    "let o={a:1,b:2,c:3}; o.c=30; return o.a+o.b*100+o.c;",
                    Expect::Value(231),
                ),
                case(
                    "store_all_fields",
                    "let o={a:1,b:2,c:3}; o.a=10; o.b=20; o.c=30; return o.a+o.b+o.c;",
                    Expect::Value(60),
                ),
            ],
        );
    });
}

#[test]
fn lowering_nested_object_literal() {
    with_binary("lowering_nested_object_literal", |bin| {
        run_group(
            "lowering_nested_object_literal",
            bin,
            &[
                case("one_level", "let o={a:{b:7}}; return o.a.b;", Expect::Value(7)),
                case(
                    "two_levels",
                    "let o={a:{b:{c:5}}}; return o.a.b.c;",
                    Expect::Value(5),
                ),
            ],
        );
    });
}

#[test]
fn lowering_float_negation() {
    with_binary("lowering_float_negation", |bin| {
        run_group(
            "lowering_float_negation",
            bin,
            &[
                case("neg_float", "let a=1.5; return -a;", Expect::Float(-1.5)),
                case("neg_int", "let a=5; return -a;", Expect::Value(-5)),
            ],
        );
    });
}

#[test]
fn lowering_function_calls() {
    with_binary("lowering_function_calls", |bin| {
        run_group(
            "lowering_function_calls",
            bin,
            &[
                case(
                    "call_of_two_calls",
                    "function g(){return 6;} function h(){return 7;} function f(){return g()*h();} return f();",
                    Expect::Value(42),
                ),
                case(
                    "param_times_call",
                    "function g(){return 6;} function f(n){return n*g();} return f(7);",
                    Expect::Value(42),
                ),
            ],
        );
    });
}

#[test]
fn lowering_recursion() {
    with_binary("lowering_recursion", |bin| {
        run_group(
            "lowering_recursion",
            bin,
            &[
                case(
                    "factorial_10",
                    "function fact(n){if(n<=1){return 1;} return n*fact(n-1);} return fact(10);",
                    Expect::Value(3628800),
                ),
                case(
                    "fib_20",
                    "function fib(n){if(n<2){return n;} return fib(n-1)+fib(n-2);} return fib(20);",
                    Expect::Value(6765),
                ),
                case(
                    "mutual_even_odd",
                    "function ev(n){if(n==0){return 1;} return od(n-1);} function od(n){if(n==0){return 0;} return ev(n-1);} return ev(10);",
                    Expect::Value(1),
                ),
            ],
        );
    });
}

#[test]
fn lowering_float_arithmetic() {
    with_binary("lowering_float_arithmetic", |bin| {
        run_group(
            "lowering_float_arithmetic",
            bin,
            &[case(
                "float_add",
                "let a=1.5; let b=2.5; return a+b;",
                Expect::Float(4.0),
            )],
        );
    });
}

// ===========================================================================
// LOWERING — IN FLIGHT (fixes still landing; red until they do)
// ===========================================================================

// IN FLIGHT: logical/ternary operands are not wired into the blocks that
// consume them — `&&`, `||` and `?:` inside a larger expression lose their
// value (and one shape hangs).
#[test]
fn inflight_logical_ternary_block_wiring() {
    with_binary("inflight_logical_ternary_block_wiring", |bin| {
        run_group(
            "inflight_logical_ternary_block_wiring",
            bin,
            &[
                case(
                    "and_in_add",
                    "let v=3+(1&&2); print(v);",
                    Expect::Value(5),
                ),
                case(
                    "ternary_in_add",
                    "let v=4+(1?2:3); print(v);",
                    Expect::Value(6),
                ),
                case(
                    "and_in_mul",
                    "let v=(1&&2)*(3&&4); print(v);",
                    Expect::Value(8),
                ),
                case(
                    "and_after_member",
                    "let o={x:7}; print(o.x+(1&&2));",
                    Expect::Value(9),
                ),
                case(
                    "and_as_call_arg",
                    "function f(a,b){return a+b;} print(f(1, 2&&3));",
                    Expect::Value(4),
                ),
                case(
                    "and_as_array_index",
                    // NOTE: `1&&2` evaluates to the *operand* 2 (JS `&&`
                    // returns the last operand when the first is truthy), so
                    // this is `a[2]` == 30. `node` prints 30 and the crate's
                    // own reference interpreter (`binop`'s `And` arm) agrees;
                    // pinning 20 here would assume a boolean `&&` and would
                    // stay red forever after a correct fix.
                    "let a=[10,20,30]; print(a[1&&2]);",
                    Expect::Value(30),
                ),
                case(
                    "loop_local_logical_ops",
                    "for(let w0=0;w0<2;w0=w0+1){let v1=(w0!=1);let v2=(w0&&1);} print(1);",
                    Expect::Value(1),
                ),
            ],
        );
    });
}

// IN FLIGHT: values live across an if-merge edge are not passed as block
// arguments, so `||`/`&&` results computed after a merge read the wrong slot.
#[test]
fn inflight_merge_edge_args() {
    with_binary("inflight_merge_edge_args", |bin| {
        run_group(
            "inflight_merge_edge_args",
            bin,
            &[case(
                "or_and_after_if_merge",
                "let m=5;let n=3;let r=0;if(1){r=1;} let aaa=m||n; let bbb=1&&m; print(bbb);print(aaa);print(m);print(n);print(r);",
                Expect::Out("5 5 5 3 1"),
            )],
        );
    });
}

// IN FLIGHT: an if/else whose both arms assign the same variable produces a
// merge range that does not cover the assigned value.
#[test]
fn inflight_if_merge_range() {
    with_binary("inflight_if_merge_range", |bin| {
        run_group(
            "inflight_if_merge_range",
            bin,
            &[case(
                "both_arms_assign",
                "let c=1;let x=5; if(c){x=100;}else{x=100;} let y=x+x; print(y);",
                Expect::Value(200),
            )],
        );
    });
}

// IN FLIGHT: `%` on float-typed (JxValue) operands is not gated to the integer
// path, so the result is float garbage instead of the integer remainder.
#[test]
fn inflight_mod_on_floats() {
    with_binary("inflight_mod_on_floats", |bin| {
        run_group(
            "inflight_mod_on_floats",
            bin,
            &[case(
                "mod_through_call",
                "function m(a,b){return a%b;} print(m(10,3));",
                Expect::Value(1),
            )],
        );
    });
}

// IN FLIGHT: comparisons with a float operand are miscompiled (always false).
#[test]
fn inflight_float_comparisons() {
    with_binary("inflight_float_comparisons", |bin| {
        run_group(
            "inflight_float_comparisons",
            bin,
            &[
                case("lt_float", "let x=1.5<2; print(x);", Expect::Out("true")),
                case("eq_int_float", "let x=1==1.0; print(x);", Expect::Out("true")),
                case("gt_float", "let x=2>1.5; print(x);", Expect::Out("true")),
            ],
        );
    });
}

// IN FLIGHT: a function that reads a global (closed-over) variable does not
// see the global's value.
#[test]
fn inflight_global_capture() {
    with_binary("inflight_global_capture", |bin| {
        run_group(
            "inflight_global_capture",
            bin,
            &[
                case(
                    "global_plus_param",
                    "let g=100; function h(x){return g+x;} print(h(1));",
                    Expect::Value(101),
                ),
                case(
                    "global_from_if",
                    "let g=100; function h(){if(1){return g;}return 0;} print(h());",
                    Expect::Value(100),
                ),
            ],
        );
    });
}

// IN FLIGHT: `for-of` does not iterate (the body never runs / the loop is not
// wired to the array's elements).
#[test]
fn inflight_for_of() {
    with_binary("inflight_for_of", |bin| {
        run_group(
            "inflight_for_of",
            bin,
            &[
                case(
                    "sum_over_array",
                    "let arr=[10,20,30]; let s=0; for(let x of arr){s=s+x;} print(s);",
                    Expect::Value(60),
                ),
                case("empty_array", "for(let x of []){}", Expect::Clean),
            ],
        );
    });
}

// IN FLIGHT: `for-in` over an object crashes instead of enumerating keys.
#[test]
fn inflight_for_in() {
    with_binary("inflight_for_in", |bin| {
        run_group(
            "inflight_for_in",
            bin,
            &[case(
                "count_keys",
                "let o={a:1,b:2}; let s=0; for(let k in o){s=s+1;} print(s);",
                Expect::Value(2),
            )],
        );
    });
}

// IN FLIGHT: a computed member access with a string key crashes.
#[test]
fn inflight_computed_member() {
    with_binary("inflight_computed_member", |bin| {
        run_group(
            "inflight_computed_member",
            bin,
            &[
                case(
                    "literal_string_key",
                    "let o={a:1}; print(o[\"a\"]);",
                    Expect::Value(1),
                ),
                case(
                    "variable_string_key",
                    "let o={a:1}; let k=\"a\"; print(o[k]);",
                    Expect::Value(1),
                ),
            ],
        );
    });
}

// IN FLIGHT: a `let` inside a loop body shadows the outer variable for the
// whole scope instead of only the block, so `break` leaks the inner value.
#[test]
fn inflight_break_continue_shadowing() {
    with_binary("inflight_break_continue_shadowing", |bin| {
        run_group(
            "inflight_break_continue_shadowing",
            bin,
            &[case(
                "inner_let_shadows_outer",
                "let x=7; for(let i=0;i<3;i=i+1){let x=100; break;} print(x);",
                Expect::Value(7),
            )],
        );
    });
}

// IN FLIGHT: an array with mixed int/float elements reads back with the wrong
// element kind, so the arithmetic produces garbage.
#[test]
fn inflight_mixed_int_float_array() {
    with_binary("inflight_mixed_int_float_array", |bin| {
        run_group(
            "inflight_mixed_int_float_array",
            bin,
            &[case(
                "int_plus_float_element",
                "let a=[1,2.5,3]; print(a[0]+0.5);",
                Expect::Float(1.5),
            )],
        );
    });
}

// IN FLIGHT: `.length` on a non-array object must not silently produce a
// number; node yields `undefined`, so a clean error is the accepted shape.
#[test]
fn inflight_length_on_non_array() {
    with_binary("inflight_length_on_non_array", |bin| {
        run_group(
            "inflight_length_on_non_array",
            bin,
            // node: a plain object has no `length`, so the read is `undefined`
            // (not an error). The old clean-error pin was the compiled lane's
            // missing dynamic get, not a language rule.
            &[case(
                "object_length",
                "let o={a:1,b:2}; print(o.length);",
                Expect::Out("undefined"),
            )],
        );
    });
}

// ===========================================================================
// PARSER — IN FLIGHT
// ===========================================================================

// Automatic semicolon insertion: `return` followed by a newline must NOT
// swallow the next line. node prints `undefined`, and so does jx now that ASI
// is implemented.
#[test]
fn parser_asi() {
    with_binary("parser_asi", |bin| {
        run_group(
            "parser_asi",
            bin,
            &[
                // ASI applies: `return` with no value on its line yields
                // `undefined` (node prints `undefined`).
                case(
                    "return_newline_asi",
                    "function f(){return\n5;} print(f());",
                    Expect::Out("undefined"),
                ),
                // A same-line `return` is untouched by ASI.
                case(
                    "return_same_line",
                    "function f(){return 5;} print(f());",
                    Expect::Value(5),
                ),
                // A top-level `return` with a value still yields that value.
                // node prints nothing for this program (it has no implicit
                // result printing); the pinned `1` is jx's program result.
                case("return_toplevel", "let x = 1; return x;", Expect::Value(1)),
            ],
        );
    });
}

// IN FLIGHT: `let` redeclaration in the same scope must be a SyntaxError.
#[test]
fn parser_redeclaration() {
    with_binary("parser_redeclaration", |bin| {
        run_group(
            "parser_redeclaration",
            bin,
            &[
                case(
                    "duplicate_let",
                    "let x=1; let x=2; print(x);",
                    Expect::Err,
                ),
                case(
                    "nested_block_shadow_is_legal",
                    "let x=1; {let x=2;} print(x);",
                    Expect::Value(1),
                ),
            ],
        );
    });
}

// IN FLIGHT: deeply nested parentheses. 1000-deep must still evaluate to 1;
// 100000-deep must fail cleanly — never a stack-overflow abort (signal 6) and
// never a hang.
#[test]
fn parser_deep_parens() {
    with_binary("parser_deep_parens", |bin| {
        let cases = vec![
            Case {
                name: "deep_parens_1000",
                src: deep_parens(1000),
                expect: Expect::Value(1),
            },
            Case {
                name: "deep_parens_100000",
                src: deep_parens(100000),
                expect: Expect::Err,
            },
        ];
        run_group("parser_deep_parens", bin, &cases);
    });
}

/// A left-deep `1 + 1 + … + 1` of `n` terms, printed.
///
/// `binary_type`/`emit_binop` re-query each operand through `is_f64`/`range_of`
/// (each a fresh `type_of` walk), so before `type_of` was memoised this cost
/// 2^n: ~27 terms already failed to compile. This pins that the type query is
/// memoised — a linear (or at worst polynomial) compile — by demanding the
/// right answer inside a generous wall-clock budget.
fn left_deep_sum(n: usize) -> String {
    let mut s = String::with_capacity(n * 2 + 16);
    s.push_str("print(");
    for i in 0..n {
        if i > 0 {
            s.push('+');
        }
        s.push('1');
    }
    s.push_str(");");
    s
}

#[test]
fn lower_type_query_is_linear() {
    with_binary("lower_type_query_is_linear", |bin| {
        // 300 terms is far past the ~27-term cliff the exponential hit; the
        // memoised lowering finishes in milliseconds. 5s is ~600x headroom on
        // a debug build yet still catches a return of the 2^n blow-up (which
        // would otherwise only surface as the harness's 10s `Hang`).
        const TERMS: usize = 300;
        const BUDGET: Duration = Duration::from_secs(5);

        // Standalone deep sum.
        let start = Instant::now();
        let run = run_jx(bin, &left_deep_sum(TERMS), "deep_sum_300");
        let elapsed = start.elapsed();
        match check(&Expect::Value(TERMS as i64), &run) {
            Ok(()) => {}
            Err(why) => panic!(
                "deep_sum_{}: {}\n{}",
                TERMS,
                why,
                run.context()
            ),
        }
        assert!(
            elapsed < BUDGET,
            "deep_sum_{} took {:?}, over the {:?} budget — the `type_of` \
             memoisation has regressed (exponential re-walk is back)",
            TERMS,
            elapsed,
            BUDGET
        );

        // The same deep sum inside a loop body: the reported 53s case. 25
        // terms over 3 iterations sums to 75.
        let loop_src = format!(
            "let s=0; for(let i=0;i<3;i=i+1){{ s = s + ({}); }} print(s);",
            left_deep_sum(25).trim_start_matches("print(").trim_end_matches(");")
        );
        let start = Instant::now();
        let run = run_jx(bin, &loop_src, "deep_sum_in_loop");
        let elapsed = start.elapsed();
        match check(&Expect::Value(75), &run) {
            Ok(()) => {}
            Err(why) => panic!("deep_sum_in_loop: {}\n{}", why, run.context()),
        }
        assert!(
            elapsed < BUDGET,
            "deep_sum_in_loop took {:?}, over the {:?} budget — the `type_of` \
             memoisation has regressed (exponential re-walk is back)",
            elapsed,
            BUDGET
        );
    });
}

// ===========================================================================
// BASELINE — already working; pinned so they cannot silently regress
// ===========================================================================

#[test]
fn baseline_arithmetic() {
    with_binary("baseline_arithmetic", |bin| {
        run_group(
            "baseline_arithmetic",
            bin,
            &[
                case("literal_return", "return 42;", Expect::Value(42)),
                case("precedence_mul", "return 1+2*3;", Expect::Value(7)),
                case("precedence_parens", "return (1+2)*3;", Expect::Value(9)),
                case("left_assoc_sub", "return 1-2-3;", Expect::Value(-4)),
            ],
        );
    });
}

#[test]
fn baseline_loops() {
    with_binary("baseline_loops", |bin| {
        run_group(
            "baseline_loops",
            bin,
            &[
                case(
                    "for_sum",
                    "let s=0; for(let i=0;i<10;i=i+1){s=s+i;} return s;",
                    Expect::Value(45),
                ),
                case(
                    "while_sum_of_squares",
                    "let s=0; let i=0; while(i<5){s=s+i*i; i=i+1;} return s;",
                    Expect::Value(30),
                ),
            ],
        );
    });
}

#[test]
fn baseline_arrays() {
    with_binary("baseline_arrays", |bin| {
        run_group(
            "baseline_arrays",
            bin,
            &[
                case(
                    "for_over_array",
                    "let a=[1,2,3,4,5]; let s=0; for(let i=0;i<5;i=i+1){s=s+a[i];} return s;",
                    Expect::Value(15),
                ),
                case(
                    "store_then_sum",
                    "let a=[10,20,30]; a[1]=99; return a[0]+a[1]+a[2];",
                    Expect::Value(139),
                ),
            ],
        );
    });
}

#[test]
fn baseline_objects() {
    with_binary("baseline_objects", |bin| {
        run_group(
            "baseline_objects",
            bin,
            &[case(
                "two_field_arith",
                "let o={x:1,y:2}; return o.x*10+o.y;",
                Expect::Value(12),
            )],
        );
    });
}

#[test]
fn baseline_recursion() {
    with_binary("baseline_recursion", |bin| {
        run_group(
            "baseline_recursion",
            bin,
            &[case(
                "fib_15",
                "function f(n){if(n<2){return n;} return f(n-1)+f(n-2);} return f(15);",
                Expect::Value(610),
            )],
        );
    });
}

#[test]
fn baseline_control_flow() {
    with_binary("baseline_control_flow", |bin| {
        run_group(
            "baseline_control_flow",
            bin,
            &[
                case(
                    "ternary",
                    "let x=5; let y = x>3 ? 10 : 20; return y;",
                    Expect::Value(10),
                ),
                case(
                    "logical_or",
                    "let a=1; let b=0; let c = a || b; return c;",
                    Expect::Value(1),
                ),
            ],
        );
    });
}

// ===========================================================================
// APPENDED — kernels owner (fannkuch + nbody)
//
// Signed I32 element loads (fixes the `bench/jx/nbody.js` SIGILL).
//
// Root cause: `X86Codegen::mem_size_for_type` (src/backend/x86_64.rs:2771)
// mapped `Type::I32` to `MemSize::Dword`, so `LoadElem` on a SMI array emitted
// a zero-extending `mov r32, [mem]`. Every negative element came back as its
// unsigned 32-bit counterpart (-2000 read back as 4294965296). The inflated
// value then tripped the overflow check on the next `CheckedI32Mul`, whose
// `jo` landed on the `ud2` trap stub — the SIGILL "core dump" nbody died with.
//
// Fix: `Type::I32` now maps to `MemSize::Qword`. Element/field slots are 8
// bytes wide and are always written with an 8-byte store (`Store`/`StoreElem`
// carry `Type::JxValue`), so reading the whole slot returns the correct
// two's-complement value. `Type::U32` keeps the 4-byte zero-extending load.
//
// Every expected value below is the `node` (V8) answer for the same program.
// ===========================================================================

#[test]
fn backend_signed_i32_elem_load() {
    with_binary("backend_signed_i32_elem_load", |bin| {
        run_group(
            "backend_signed_i32_elem_load",
            bin,
            &[
                case(
                    "negative_literal_element",
                    "let a=[0,-1]; return a[1];",
                    Expect::Value(-1),
                ),
                case(
                    "negative_literal_element_2000",
                    "let a=[0,1000,-2000]; return a[2];",
                    Expect::Value(-2000),
                ),
                case(
                    "negative_at_variable_index",
                    "let a=[0,1000,-2000]; let i=2; return a[i];",
                    Expect::Value(-2000),
                ),
                case(
                    "negative_stored_at_variable_index",
                    "let a=[0,0,0]; let i=1; a[i]=0-2000; return a[i];",
                    Expect::Value(-2000),
                ),
                case(
                    "negative_arith_across_elements",
                    "let a=[0,1000,-2000]; return a[1]-a[2];",
                    Expect::Value(3000),
                ),
                case(
                    "three_write_swap_at_computed_indices",
                    "let p=[2,1,0]; let a=0; let b=2; let t=p[a]; p[a]=p[b]; p[b]=t; return p[0]*100+p[1]*10+p[2];",
                    Expect::Value(12),
                ),
            ],
        );
    });
}

/// The nbody-shaped inner loop, integer-only (no division at all), which
/// SIGILLed before the fix: the zero-extended negative `dx` made
/// `dx*dx` overflow i32 and hit the `ud2` overflow-trap stub.
#[test]
fn kernels_nbody_integer_only() {
    with_binary("kernels_nbody_integer_only", |bin| {
        run_group(
            "kernels_nbody_integer_only",
            bin,
            &[
                case(
                    "velocity_accumulate_over_negative_positions",
                    "let px=[0,1000,-2000]; let vx=[0,0,0]; let s=0; \
                     while(s<1){ let i=0; while(i<3){ let j=0; while(j<3){ \
                     let dx=px[j]-px[i]; vx[i]=vx[i]+dx*dx; j=j+1; } i=i+1; } \
                     s=s+1; } return vx[0]+vx[1]+vx[2];",
                    Expect::Value(28000000),
                ),
                case(
                    "position_update_from_negative_velocity",
                    "let px=[0,1000,-2000]; let vx=[0-7000,0-28000,35000]; let k=0; \
                     while(k<3){ px[k]=px[k]+vx[k]; k=k+1; } return px[0]+px[1]+px[2];",
                    Expect::Value(-1000),
                ),
            ],
        );
    });
}

/// Reduced fannkuch (N=4, 24 permutations) — pins the permutation odometer,
/// the flip-counting inner loop and the three-write swap. jx and node agree on
/// this program; the checksum it produces is the port's own, not the V8
/// original's (see the report: `bench/jx/fannkuch.js` implements a different
// algorithm than `bench/fannkuch.js`).
#[test]
fn kernels_fannkuch_reduced() {
    with_binary("kernels_fannkuch_reduced", |bin| {
        run_group(
            "kernels_fannkuch_reduced",
            bin,
            &[case(
                "n4_checksum",
                "let N=4; let count=[0,0,0,0,0,0,0,0,0]; let perm=[0,0,0,0,0,0,0,0,0]; \
                 let maxflips=0; let checksum=0; let i=0; \
                 while(i<N){ count[i]=i; perm[i]=i; i=i+1; } \
                 let permcount=1; \
                 while(permcount<=24){ \
                   let flips=0; let p0=perm[0]; \
                   if(p0>0){ \
                     let p=[0,0,0,0,0,0,0,0,0]; let j=0; \
                     while(j<N){ p[j]=perm[j]; j=j+1; } \
                     while(p[0]>0){ \
                       let n=p[0]; let a=0; let b=n; \
                       while(a<b){ let t=p[a]; p[a]=p[b]; p[b]=t; a=a+1; b=b-1; } \
                       flips=flips+1; \
                     } \
                   } \
                   if(flips>maxflips){ maxflips=flips; } \
                   if(permcount%2==0){ checksum=checksum+flips; } else { checksum=checksum-flips; } \
                   let k=N-1; \
                   while(k>0 && count[k]>=k){ count[k]=0; k=k-1; } \
                   count[k]=count[k]+1; \
                   let first=perm[0]; let m=0; \
                   while(m<k){ perm[m]=perm[m+1]; m=m+1; } \
                   perm[k]=first; permcount=permcount+1; \
                 } \
                 return checksum;",
                Expect::Value(-13),
            )],
        );
    });
}

// ---------------------------------------------------------------------------
// Field-type tracking (BUG 1) and captured-global field offsets (BUG 2).
//
// BUG 1: a double stored in an object field was typed `JxValue` on load, so
// every consumer read its IEEE-754 bits as an integer. BUG 2: a captured
// global's member access carried `shape: None`, so `field_offset_of` fell back
// to offset 8 (field 0) for every field. The fix adds a per-field type table
// (`ShapeInfo::field_tys`) consulted by `lower_member`/`lower_assign`, and
// derives the captured global's shape from its slot type.
// ---------------------------------------------------------------------------

#[test]
fn fieldty_float_fields() {
    with_binary("fieldty_float_fields", |bin| {
        run_group(
            "fieldty_float_fields",
            bin,
            &[
                case("fl_load", "let o={x:0.1,y:2.5};print(o.x);", Expect::Float(0.1)),
                case("fl_add", "let o={x:0.1,y:2.5};print(o.x+o.y);", Expect::Float(2.6)),
                case("fl_store", "let o={x:0.1,y:2.5};o.x=3.5;print(o.x);", Expect::Float(3.5)),
                case("fl_add_lit", "let o={a:1.5};print(o.a+1.0);", Expect::Float(2.5)),
                case("fl_mul", "let o={a:1.5,b:2.5};print(o.a*o.b);", Expect::Float(3.75)),
                case("fl_store_zero", "let o={a:0.0};o.a=7.5;print(o.a);", Expect::Float(7.5)),
                case(
                    "fl_loop",
                    "let o={a:1.5};let s=0.0;for(let i=0;i<3;i=i+1){s=s+o.a;}print(s);",
                    Expect::Float(4.5),
                ),
                case(
                    "fl_ret",
                    "function mk(){return {v:2.5};}let o=mk();print(o.v);",
                    Expect::Float(2.5),
                ),
                case("fl_arrel", "let a=[{v:1.5}];print(a[0].v);", Expect::Float(1.5)),
                case(
                    "fl_callarg",
                    "let o={v:1.5};function g(x){return x+0.5;}print(g(o.v));",
                    Expect::Value(2),
                ),
                case(
                    "fl_copy",
                    "let o={x:0.1,y:2.5};let p={z:o.x};print(p.z);",
                    Expect::Float(0.1),
                ),
                case(
                    "fl_callmul",
                    "let o={x:0.1};function f(v){return v*2.0;}print(f(o.x));",
                    Expect::Float(0.2),
                ),
            ],
        );
    });
}

#[test]
fn fieldty_captured_global() {
    with_binary("fieldty_captured_global", |bin| {
        run_group(
            "fieldty_captured_global",
            bin,
            &[
                case(
                    "cg_read",
                    "let go={x:1,y:2,z:3};function rd(){return go.z;}print(go.y);print(rd());",
                    Expect::Out("2 3"),
                ),
                case(
                    "cg_write",
                    "let go={x:1,y:2,z:3};function sety(v){go.y=v;}sety(77);print(go.x);print(go.y);",
                    Expect::Out("1 77"),
                ),
                case(
                    "cg_write2",
                    "let go={a:1,b:2};function s(v){go.b=v;}s(50);print(go.a);print(go.b);",
                    Expect::Out("1 50"),
                ),
                case(
                    "cg_scalar",
                    "let g=100;function h(x){return g+x;}print(h(1));",
                    Expect::Value(101),
                ),
                case(
                    "cg_single",
                    "let go={x:1};function rd(){return go.x;}print(rd());",
                    Expect::Value(1),
                ),
                case(
                    "cg_nested",
                    "let go={a:1,b:{c:2,d:3}};function rd(){return go.b.d;}print(rd());",
                    Expect::Value(3),
                ),
                case(
                    "cg_counter",
                    "let n=0;function inc(x){n=n+1;return x;}print(inc(1));print(n);",
                    Expect::Out("1 1"),
                ),
            ],
        );
    });
}

#[test]
fn fieldty_object_shapes_keep() {
    with_binary("fieldty_object_shapes_keep", |bin| {
        run_group(
            "fieldty_object_shapes_keep",
            bin,
            &[
                case("keep_b", "let o={a:1,b:2,c:3};print(o.b);", Expect::Value(2)),
                case("keep_store", "let o={a:1,b:2,c:3};o.b=20;print(o.a);", Expect::Value(1)),
                case("keep_nested", "let o={a:{b:7}};print(o.a.b);", Expect::Value(7)),
                case(
                    "keep_param",
                    "function f(x){return x.q;}let o={p:1,q:2};print(f(o));",
                    Expect::Value(2),
                ),
                case(
                    "keep_arrobj",
                    "let a=[{x:1},{y:2}];print(a[0].x);print(a[1].y);",
                    Expect::Out("1 2"),
                ),
                case("keep_w", "let o={x:1,y:2,z:3,w:4};print(o.w);", Expect::Value(4)),
                case(
                    "keep_scalar_global",
                    "let g=5;function f(){return g;}print(f());g=100;print(f());",
                    Expect::Out("5 100"),
                ),
            ],
        );
    });
}
