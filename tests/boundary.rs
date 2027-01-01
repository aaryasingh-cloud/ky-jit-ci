//! Regression suite for the function-boundary int/float type-tracking bugs.
//!
//! Root cause: the boundary probe (`param_types_of` / `return_types`) joins
//! the argument (and return) types across call sites. `I32 ⊔ F64 = JxValue`,
//! and `JxValue` is integer-by-default in this subset, so a double arriving
//! at a `JxValue` parameter (or returned where an int is also returned) has
//! its IEEE-754 bits used as an integer — `f(2.5)` printed
//! `4612811918338230529` instead of `3.5`.
//!
//! Fix: a boundary that *mixes* integer and float cannot be represented
//! without a tagged value, so it is rejected with a clean `Err` (option c).
//! A *uniform* boundary is untouched: a function called with a float at every
//! site is typed `F64` and works, and a uniformly-float recursive function
//! converges to `F64` (the unprobed-callee seed is the lattice bottom, so
//! `F64 ⊔ Bot = F64` rather than the `F64 ⊔ JxValue = JxValue` that erased
//! the proof).
//!
//! Expected values are the `node` (V8) answers. The real `jx` binary is
//! driven through `std::process::Command` with a hard timeout; a signal
//! always fails. If the binary is absent every test prints `SKIP`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

const TIMEOUT: Duration = Duration::from_secs(10);
const POLL: Duration = Duration::from_millis(5);
const EPS: f64 = 1e-9;

#[derive(Clone, Copy, Debug)]
enum Expect {
    Value(i64),
    Float(f64),
    Out(&'static str),
    /// A clean non-zero exit: no panic, no signal (the mixed-boundary reject).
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
            Outcome::Ok => format!("exited 0, printed `{}`", normalize(&self.stdout)),
            Outcome::Err(code) => format!("exited {}: {}", code, first_line(&self.stderr)),
            Outcome::Signal(sig) => format!("killed by signal {} — CRASH, not a clean error", sig),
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
            dirs.push(PathBuf::from(&dir).join("debug"));
            dirs.push(PathBuf::from(dir));
        }
    }
    if let Ok(manifest) = std::env::var("CARGO_MANIFEST_DIR") {
        dirs.push(PathBuf::from(&manifest).join("target").join("debug"));
    }
    dirs.push(PathBuf::from("target").join("debug"));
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
        "jx-boundary-{}-{}-{}",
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
    s.chars().map(|c| if c.is_alphanumeric() { c } else { '_' }).collect()
}

fn normalize(s: &str) -> String {
    s.lines().map(|l| l.trim()).filter(|l| !l.is_empty()).collect::<Vec<_>>().join(" ")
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
            Outcome::Ok => match normalize(&run.stdout).parse::<i64>() {
                Ok(v) if v == *want => Ok(()),
                Ok(v) => Err(format!("printed `{}`, want integer {}", v, want)),
                Err(_) => Err(format!("printed `{}` which is not an integer, want {}", normalize(&run.stdout), want)),
            },
            _ => Err(run.actual()),
        },
        Expect::Float(want) => match &run.outcome {
            Outcome::Ok => match normalize(&run.stdout).parse::<f64>() {
                Ok(v) if close(v, *want) => Ok(()),
                Ok(v) => Err(format!("printed `{}`, want float {}", v, want)),
                Err(_) => Err(format!(
                    "printed `{}` which is not a decimal float, want {} \
                     (raw IEEE-754 bits are the bug this suite pins)",
                    normalize(&run.stdout),
                    want
                )),
            },
            _ => Err(run.actual()),
        },
        Expect::Out(want) => match &run.outcome {
            Outcome::Ok => {
                let got = normalize(&run.stdout);
                if got == *want { Ok(()) } else { Err(format!("printed `{}`, want `{}`", got, want)) }
            }
            _ => Err(run.actual()),
        },
        Expect::Err => match &run.outcome {
            Outcome::Err(_) => Ok(()),
            Outcome::Ok => Err(format!("exited 0 (printed `{}`), want a clean error", normalize(&run.stdout))),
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
                group, c.name, oneline(&c.src), c.expect.describe(), why
            )),
        }
    }
    eprintln!("{}: {}/{} pass", group, pass, cases.len());
    if !failures.is_empty() {
        panic!("group `{}`: {}/{} case(s) FAILED\n\n{}", group, failures.len(), cases.len(), failures.join("\n\n"));
    }
}

fn oneline(s: &str) -> String {
    let t: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if t.len() > 160 { format!("{}...", &t[..160]) } else { t }
}

fn with_binary<F: FnOnce(&Path)>(group: &str, f: F) {
    match find_binary() {
        Some(bin) => f(&bin),
        None => eprintln!("SKIP: jx binary not found (group `{}`)", group),
    }
}

// ===========================================================================
// The uniform boundary must keep working (pinned).
// ===========================================================================

#[test]
fn boundary_uniform_intact() {
    with_binary("boundary_uniform_intact", |bin| {
        run_group(
            "boundary_uniform_intact",
            bin,
            &[
                // Every site an integer.
                case("int_all_sites", "function f(x){return x+1;} print(f(1)); print(f(2)); print(f(3));", Expect::Out("2 3 4")),
                // Integer args, float result (`x*2.5`).
                case("int_arg_float_result", "function f(x){return x*2.5;} print(f(2)); print(f(4));", Expect::Out("5 10")),
                // Every site a float: typed F64, works.
                case("float_all_sites", "function g(x){return f(x);} function f(x){return x+1;} print(g(2.5));", Expect::Float(3.5)),
                // Uniformly-float recursion converges to F64 (the Bot-seed fix).
                case("float_recursion", "function h(n){if(n<1){return 1.5;} return h(n-1);} print(h(3));", Expect::Float(1.5)),
                // Integer recursion untouched.
                case("fib20", "function fib(n){if(n<2){return n;} return fib(n-1)+fib(n-2);} print(fib(20));", Expect::Value(6765)),
                case("add", "function add(a,b){return a+b;} print(add(3,4));", Expect::Value(7)),
            ],
        );
    });
}

// ===========================================================================
// A mixed int/float boundary answers the promoted value, as node does. These
// were clean rejections while the boundary proofs could not settle a site
// reached with both an int and a float; the answers below are node v22.24.0's.
// ===========================================================================

#[test]
fn boundary_mixed_numbers_answer_node() {
    with_binary("boundary_mixed_numbers_answer_node", |bin| {
        run_group(
            "boundary_mixed_numbers_answer_node",
            bin,
            &[
                // Parameter called with an int and a float: `x + 1` promotes to
                // the float form for the float call, as node does.
                case("param_mix_direct", "function f(x) { return x + 1; } print(f(1)); print(f(2.5));", Expect::Out("2 3.5")),
                // The float site inside a loop.
                case(
                    "param_mix_loop",
                    "function f(x) { return x + 1; } for (let i = 0; i < 3; i = i + 1) { print(f(i)); } print(f(2.5));",
                    Expect::Out("1 2 3 3.5"),
                ),
                // The float site in an else arm.
                case(
                    "param_mix_branch",
                    "function f(x) { return x + 1; } if (1) { print(f(1)); } else { print(f(2.5)); } print(f(2.5));",
                    Expect::Out("2 3.5"),
                ),
                // Returns that mix an integer and a float.
                case("return_mix", "function f(x) { if (x > 0) { return 1; } return 2.5; } print(f(-1));", Expect::Out("2.5")),
            ],
        );
    });
}

// ===========================================================================
// An all-integer recursion that uses `%` must NOT be mistaken for a mix: the
// `%` result is typed `F64` but lowered to an integer `I32Mod`.
// ===========================================================================

#[test]
fn boundary_mod_not_a_mix() {
    with_binary("boundary_mod_not_a_mix", |bin| {
        run_group(
            "boundary_mod_not_a_mix",
            bin,
            &[
                case("gcd", "function gcd(a, b) { if (b == 0) { return a; } return gcd(b, a % b); } print(gcd(48, 18));", Expect::Value(6)),
                case("gcd2", "function gcd(a, b) { if (b == 0) { return a; } return gcd(b, a % b); } print(gcd(1071, 462));", Expect::Value(21)),
            ],
        );
    });
}
