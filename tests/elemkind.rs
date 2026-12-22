//! Regression suite for the I32/F64 element-kind confusion on array elements.
//!
//! Root cause: an array's static element kind was fixed at literal-analysis
//! time (`array_elem_kind`), so `let vx = [0,0,0]` was typed `PackedSmi` and
//! `vx[i]` loaded with `ty: Type::I32`. Storing a *double* into that slot
//! wrote the raw f64 bits, but the next load still claimed `I32`, so
//! `emit_binop` coerced it with `I32ToF64` — an *integer→double conversion of
//! the bit pattern* — and `print` emitted the raw bits as an integer
//! (`1.5` printed as `4609434218613702656`).
//!
//! Fix (option b): a store of a double into a statically-SMI array performs
//! V8's SMI→DOUBLE element-kind transition, reboxing the *whole* array — the
//! binding's element kind is widened in place AND every existing element is
//! converted from a raw integer to an f64, so a later load of a *sibling*
//! reads a valid double rather than reinterpreting the integer bits as a
//! denormal. Symmetrically, an integer stored into an already-double array is
//! converted with `I32ToF64` first.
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
//!
//! The whole-array rebox is what makes a non-zero sibling correct after a
//! transition (`let a=[1,2,3]; a[1]=2.5; print(a[0])` is `1`, not `5e-324`);
//! see `elemkind_whole_array_rebox`. The straight-line case is handled
//! exactly; an element stored as an integer *before* a transition on a
//! different control-flow path is out of scope for the static rebox and would
//! need a path-sensitive analysis.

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
        "jx-elemkind-{}-{}-{}",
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
// The seven required repros. Before the fix, the two double-store cases
// printed raw IEEE-754 bits (4609434218613702656 for 1.5).
// ===========================================================================

#[test]
fn elemkind_required_repros() {
    with_binary("elemkind_required_repros", |bin| {
        run_group(
            "elemkind_required_repros",
            bin,
            &[
                // Pure-int array unchanged.
                case(
                    "pure_int_sum",
                    "let a = [1, 2, 3]; print(a[0] + a[1] + a[2]);",
                    Expect::Value(6),
                ),
                // Sign extension of a negative element (pinned by a sibling fix).
                case("negative_elem", "let a = [0, -1]; print(a[1]);", Expect::Value(-1)),
                // Mixed int/float literal already fixed.
                case(
                    "mixed_literal",
                    "let a = [1, 2.5, 3]; print(a[0] + 0.5);",
                    Expect::Float(1.5),
                ),
                // THE bug: a double stored into a SMI array, then read back.
                case(
                    "double_store_then_load",
                    "let vx = [0, 0, 0]; vx[0] = 1.5; print(vx[0]);",
                    Expect::Float(1.5),
                ),
                // THE bug, feeding a float op: the load must be an F64, not
                // coerced from its bits.
                case(
                    "double_store_then_add",
                    "let vx = [0, 0, 0]; vx[0] = 1.5; print(vx[0] + 0.5);",
                    Expect::Float(2.0),
                ),
                // Int store into an int array unchanged.
                case(
                    "int_store_into_int_array",
                    "let vx = [0, 0, 0]; vx[0] = 5; print(vx[0] + 1);",
                    Expect::Value(6),
                ),
                // Int store into a SMI array, other elements still int.
                case(
                    "int_store_sum",
                    "let a = [1,2,3]; a[1] = 99; print(a[0]+a[1]+a[2]);",
                    Expect::Value(103),
                ),
            ],
        );
    });
}

// ===========================================================================
// The symmetric direction and the transition interacting with later stores.
// ===========================================================================

#[test]
fn elemkind_transition_paths() {
    with_binary("elemkind_transition_paths", |bin| {
        run_group(
            "elemkind_transition_paths",
            bin,
            &[
                // An integer stored into an already-double array must be
                // converted (I32ToF64), or its bits read back as a denormal.
                case(
                    "int_store_into_double_array",
                    "let a = [1, 2.5, 3]; a[0] = 9; print(a[0]);",
                    Expect::Float(9.0),
                ),
                // Transition one element, then store an int into another:
                // the second store hits the double-kind conversion path.
                case(
                    "transition_then_int_store",
                    "let vx = [0,0,0]; vx[0] = 1.5; vx[1] = 5; print(vx[1]);",
                    Expect::Float(5.0),
                ),
                // A zero element's int bits equal 0.0, so reading it as F64
                // after a transition is correct.
                case(
                    "transition_then_read_zero",
                    "let vx = [0,0,0]; vx[0] = 1.5; print(vx[0] + vx[1]);",
                    Expect::Float(1.5),
                ),
                // Mixed literal with a later double store into a fresh slot.
                case(
                    "mixed_literal_double_store",
                    "let a = [1, 2.5, 3]; a[2] = 7.5; print(a[0] + a[1] + a[2]);",
                    Expect::Float(11.0),
                ),
                // A double stored, then read back through a subtraction.
                case(
                    "double_store_sub",
                    "let vx = [0, 0, 0]; vx[0] = 3.5; print(vx[0] - 0.5);",
                    Expect::Float(3.0),
                ),
            ],
        );
    });
}

// ===========================================================================
// Baseline — pure-integer array traffic must be untouched by the fix.
// ===========================================================================

#[test]
fn elemkind_int_baseline_unchanged() {
    with_binary("elemkind_int_baseline_unchanged", |bin| {
        run_group(
            "elemkind_int_baseline_unchanged",
            bin,
            &[
                case("sum3", "let a=[10,20,30]; print(a[0]+a[1]+a[2]);", Expect::Value(60)),
                case(
                    "store_then_sum",
                    "let a=[1,2,3,4]; a[2]=100; print(a[0]+a[1]+a[2]+a[3]);",
                    Expect::Value(107),
                ),
                case(
                    "accumulate_in_loop",
                    "let a=[0,0,0]; let i=0; while(i<3){a[i]=i*i; i=i+1;} print(a[0]+a[1]+a[2]);",
                    Expect::Value(5),
                ),
                case(
                    "negative_after_store",
                    "let a=[5,5,5]; a[1]=-7; print(a[0]+a[1]+a[2]);",
                    Expect::Value(3),
                ),
            ],
        );
    });
}

// ===========================================================================
// The whole-array SMI→DOUBLE rebox. Before option (b), a double store only
// retyped the binding, so a *sibling* element's raw integer was later read
// back as an IEEE-754 denormal (`[1,2,3]; a[1]=2.5; print(a[0])` gave
// `5e-324`, not `1`). The transition now converts every existing element.
// ===========================================================================

#[test]
fn elemkind_whole_array_rebox() {
    with_binary("elemkind_whole_array_rebox", |bin| {
        run_group(
            "elemkind_whole_array_rebox",
            bin,
            &[
                // THE regression: non-zero siblings survive the transition.
                case(
                    "nonzero_siblings",
                    "let a = [1, 2, 3]; a[1] = 2.5; print(a[0]); print(a[1]); print(a[2]);",
                    Expect::Out("1 2.5 3"),
                ),
                // The transitioned element and its siblings, all non-zero.
                case(
                    "nonzero_siblings_first",
                    "let a = [7, 8, 9]; a[2] = 1.5; print(a[0]); print(a[1]); print(a[2]);",
                    Expect::Out("7 8 1.5"),
                ),
                // A negative sibling is converted with sign extension.
                case(
                    "negative_sibling_after_transition",
                    "let a = [0, -1, 5]; a[0] = 2.5; print(a[1]); print(a[2]);",
                    Expect::Out("-1 5"),
                ),
                // Sibling read through arithmetic after the transition.
                case(
                    "nonzero_sibling_sum",
                    "let a = [1, 2, 3]; a[1] = 2.5; print(a[0] + a[2]);",
                    Expect::Float(4.0),
                ),
                // The `vx` shape with a non-zero sibling.
                case(
                    "vx_nonzero_sibling",
                    "let vx = [4, 5, 6]; vx[0] = 1.5; print(vx[0]); print(vx[1]); print(vx[2]);",
                    Expect::Out("1.5 5 6"),
                ),
                // A pure-int array is still a pure-int array (no transition).
                case(
                    "pure_int_sum_after_double_sibling_untouched",
                    "let a = [1, 2, 3]; print(a[0] + a[1] + a[2]);",
                    Expect::Value(6),
                ),
            ],
        );
    });
}
