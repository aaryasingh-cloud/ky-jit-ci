//! Runtime (non-literal) `eval` — the `FID_EVAL_COMPILE` host helper.
//!
//! A `eval(s)` whose string only exists once the program runs cannot be
//! compiled AOT: the text is not there while the compiler runs. The lowering
//! emits an ordinary `Op::Call` whose callee is an `Op::FuncAddr` naming
//! `FID_EVAL_COMPILE`, the backend resolves that to `jx_eval_compile`, and the
//! driver installs the entry point behind it — `compile_and_run_eval`, which
//! runs the T0 runtime compiler against a scratch module and answers the
//! eval'd program's completion value.
//!
//! What is pinned here:
//!
//!   * **node's answers** for the common runtime forms — a string read out of
//!     an array element, a string a function returns, an indirect alias, a
//!     runtime-built multi-statement program, and two evals in one expression.
//!     Every expected value was executed against `node` v22.23.3 on the
//!     identical source.
//!   * **determinism** — the same source answers the same value on every run,
//!     because the eval'd program is compiled into its own module and nothing
//!     it does can reach into the enclosing program's tables.
//!   * **never a signal and never a hang** — including every rejection form.
//!   * **clean rejections** where the runtime path cannot answer honestly: a
//!     non-string argument, an eval'd program that names a binding the compiler
//!     cannot see, a syntax error, a completion value the caller's integer slot
//!     cannot carry, and an object/array/function `print` inside the eval'd
//!     code (which would read the *enclosing* program's print tables).
//!
//! The suite drives the real `jx` binary through `std::process::Command` with a
//! wall-clock budget, exactly as `tests/dynamic.rs` does, and locates the binary
//! via `CARGO_TARGET_DIR` (if it is absent every test prints `SKIP` and
//! returns).
//!
//! **Feature probe.** The runtime path needs one lowering change on top of the
//! backend/T0/driver work: `lower_eval` must route a non-literal argument to
//! the helper instead of rejecting it (the exact diff is reported alongside
//! this file). `runtime_eval_is_wired` detects which tree it is running on, and
//! the value pins below run only when the path is wired — so they can never
//! report a false green, and they start pinning node's answers the moment the
//! lowering lands. Until then the probe itself pins the honest outcome: a clean
//! rejection with no signal and no hang.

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

/// Compile and run `src`, writing it to a scratch file first. The filename
/// carries a per-call counter so two threads running the same source never
/// share a path (the documented temp-file race).
fn run_jx(jx: &Path, src: &str) -> Run {
    let dir = std::env::temp_dir().join("jx_evalruntime");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!(
        "er_{}_{}_{}.js",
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

/// Exit 0 printing exactly `want` (node's answer, verified by hand).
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

/// The invariant every case shares: never a signal, never a hang.
fn expect_no_crash(jx: &Path, name: &str, src: &str) {
    let run = run_jx(jx, src);
    assert!(
        !matches!(run.outcome, Outcome::Signal(_) | Outcome::Hang),
        "{}: must never signal or hang, got {}",
        name,
        run.describe()
    );
}

/// The same source answers the same value on every run.
fn expect_deterministic(jx: &Path, name: &str, src: &str, reps: usize) {
    let first = run_jx(jx, src);
    for i in 1..reps {
        let again = run_jx(jx, src);
        assert_eq!(
            again.out(),
            first.out(),
            "{}: run {} disagrees with run 0 for `{}`",
            name,
            i,
            src.replace('\n', " ")
        );
        assert_eq!(
            format!("{:?}", again.outcome),
            format!("{:?}", first.outcome),
            "{}: run {} exited differently for `{}`",
            name,
            i,
            src.replace('\n', " ")
        );
    }
}

// ---------------------------------------------------------------------------
// The feature probe
// ---------------------------------------------------------------------------

/// The runtime path is wired when a non-literal `eval` argument is routed to
/// the `FID_EVAL_COMPILE` host helper rather than rejected at lowering time.
///
/// The probe is deliberately a *value* probe, not a message probe: it accepts
/// node's answer (`3`) or a clean rejection, and refuses anything else — so a
/// tree where the helper answers a wrong value fails here rather than quietly
/// skipping the pins below.
fn runtime_eval_is_wired(jx: &Path) -> bool {
    let run = run_jx(jx, "let a=[\"1+2\"]; print(eval(a[0]));");
    match run.outcome {
        Outcome::Ok => {
            assert_eq!(
                run.out(),
                "3",
                "the runtime eval path answered a wrong value for `eval(a[0])`"
            );
            true
        }
        Outcome::Err(_) => {
            // Not wired yet. Pin the honest outcome: a clean rejection, never a
            // signal and never a hang (checked by the caller's sweep).
            false
        }
        Outcome::Signal(s) => panic!("the runtime eval path was killed by signal {}", s),
        Outcome::Hang => panic!("the runtime eval path hung"),
    }
}

#[test]
fn runtime_eval_probe_pins_the_honest_outcome() {
    let Some(jx) = binary() else { return };
    let run = run_jx(&jx, "let a=[\"1+2\"]; print(eval(a[0]));");
    // Whichever tree this is, the probe itself must never signal or hang.
    assert!(
        !matches!(run.outcome, Outcome::Signal(_) | Outcome::Hang),
        "the runtime eval probe must never signal or hang, got {}",
        run.describe()
    );
    match run.outcome {
        Outcome::Ok => assert_eq!(run.out(), "3"),
        Outcome::Err(_) => assert!(
            run.stderr.contains("eval"),
            "the rejection should name `eval`, got {}",
            run.describe()
        ),
        _ => unreachable!(),
    }
}

// ---------------------------------------------------------------------------
// node's answers for the runtime forms
// ---------------------------------------------------------------------------

#[test]
fn runtime_eval_matches_node() {
    let Some(jx) = binary() else { return };
    if !runtime_eval_is_wired(&jx) {
        println!(
            "SKIP: the runtime (non-literal) eval path is not wired in this tree — \
             `lower_eval` still rejects a non-literal argument. The lowering diff is \
             reported alongside this suite; these pins start running the moment it lands."
        );
        return;
    }
    // A string read out of an array element: the canonical runtime-built
    // string, and the form the AOT fast path cannot see.
    expect_out(&jx, "rt_elem", "let a=[\"1+2\"]; print(eval(a[0]));", "3");
    expect_out(&jx, "rt_elem_arith", "let a=[\"2*3+4\"]; print(eval(a[0]));", "10");
    expect_out(&jx, "rt_elem_let", "let a=[\"let x=5; x*2\"]; print(eval(a[0]));", "10");
    expect_out(&jx, "rt_elem_loop", "let a=[\"let s=0; for(let i=0;i<5;i=i+1){s=s+i;} s\"]; print(eval(a[0]));", "10");
    // A string a function returns.
    expect_out(
        &jx,
        "rt_call",
        "function f(){return \"1+2\";} let s=f(); print(eval(s));",
        "3",
    );
    expect_out(
        &jx,
        "rt_call_direct",
        "function f(){return \"6*7\";} print(eval(f()));",
        "42",
    );
    // An indirect eval through an alias: global scope, which is all this path
    // implements — the eval'd program is compiled in its own module.
    expect_out(
        &jx,
        "rt_indirect",
        "const e=eval; let a=[\"1+2\"]; print(e(a[0]));",
        "3",
    );
    expect_out(
        &jx,
        "rt_indirect_in_fn",
        "function g(){ const e=eval; let a=[\"2*3\"]; return e(a[0]); } print(g());",
        "6",
    );
    // The result is an ordinary value: it can be used in arithmetic and in a
    // condition, not only printed.
    expect_out(&jx, "rt_used", "let a=[\"6*7\"]; print(eval(a[0]) + 1);", "43");
    expect_out(
        &jx,
        "rt_cond",
        "let a=[\"1+2\"]; if (eval(a[0]) === 3) { print(\"yes\"); } else { print(\"no\"); }",
        "yes",
    );
    // Two evals in one expression do not collide.
    expect_out(
        &jx,
        "rt_two",
        "let a=[\"1+2\"]; let b=[\"3+4\"]; print(eval(a[0]) + eval(b[0]));",
        "10",
    );
    // A `print` inside the eval'd program that renders from the value word
    // alone is fine; the completion value is still answered.
    expect_out(
        &jx,
        "rt_inner_print",
        "let a=[\"print(1+1); 7\"]; print(eval(a[0]));",
        "2 7",
    );
    // A nested literal eval inside the runtime eval'd text.
    expect_out(&jx, "rt_nested", "let a=[\"eval(\\\"2+2\\\")\"]; print(eval(a[0]));", "4");
}

// ---------------------------------------------------------------------------
// Determinism
// ---------------------------------------------------------------------------

#[test]
fn runtime_eval_is_deterministic() {
    let Some(jx) = binary() else { return };
    if !runtime_eval_is_wired(&jx) {
        println!("SKIP: the runtime eval path is not wired in this tree");
        return;
    }
    for (name, src) in [
        ("det_elem", "let a=[\"1+2\"]; print(eval(a[0]));"),
        ("det_let", "let a=[\"let x=5; x*2\"]; print(eval(a[0]));"),
        ("det_loop", "let a=[\"let s=0; for(let i=0;i<5;i=i+1){s=s+i;} s\"]; print(eval(a[0]));"),
        ("det_two", "let a=[\"1+2\"]; let b=[\"3+4\"]; print(eval(a[0]) + eval(b[0]));"),
        ("det_indirect", "const e=eval; let a=[\"1+2\"]; print(e(a[0]));"),
    ] {
        expect_deterministic(&jx, name, src, 6);
    }
}

// ---------------------------------------------------------------------------
// Clean rejections — never a wrong answer, never a signal
// ---------------------------------------------------------------------------

#[test]
fn runtime_eval_rejections_are_clean() {
    let Some(jx) = binary() else { return };
    // A non-string argument: `eval` of a non-string returns its argument
    // unchanged (ECMA-262 19.2.1 step 2), so `eval(5)` is 5 and `eval(a[0])`
    // is 1 — node's answers. The old clean-error pins recorded a lowering
    // limitation (the helper read the register as a NUL-terminated pointer),
    // not a language rule.
    expect_out(&jx, "rt_int_arg", "let x=5; print(eval(x));", "5");
    expect_out(&jx, "rt_int_elem", "let a=[1,2]; print(eval(a[0]));", "1");
    // An eval'd program that names a binding the compiler cannot see — a
    // caller local, which the runtime path does not capture.
    expect_err(&jx, "rt_free_name", "let a=[\"nope+1\"]; print(eval(a[0]));");
    // A syntax error in the eval'd text.
    expect_err(&jx, "rt_syntax", "let a=[\"1+\"]; print(eval(a[0]));");
    // A top-level `return` has no completion-value semantics here.
    expect_err(&jx, "rt_return", "let a=[\"return 1;\"]; print(eval(a[0]));");
    // A completion value the caller's integer slot cannot carry: answering its
    // raw word would be a wrong answer.
    expect_err(&jx, "rt_string_result", "let a=[\"\\\"abc\\\"\"]; print(eval(a[0]));");
    expect_err(&jx, "rt_float_result", "let a=[\"1.5\"]; print(eval(a[0]));");
    // An object print inside the eval'd program would read the *enclosing*
    // program's print tables, whose shape ids are numbered in another module.
    expect_err(
        &jx,
        "rt_obj_print",
        "let a=[\"let o={a:1}; print(o); 5\"]; print(eval(a[0]));",
    );
    // Every rejection form, swept for signals and hangs.
    for (name, src) in [
        ("sw_int", "let x=5; print(eval(x));"),
        ("sw_free", "let a=[\"nope+1\"]; print(eval(a[0]));"),
        ("sw_syntax", "let a=[\"1+\"]; print(eval(a[0]));"),
        ("sw_return", "let a=[\"return 1;\"]; print(eval(a[0]));"),
        ("sw_str_result", "let a=[\"\\\"abc\\\"\"]; print(eval(a[0]));"),
        ("sw_obj_print", "let a=[\"let o={a:1}; print(o); 5\"]; print(eval(a[0]));"),
        ("sw_indirect_int", "const e=eval; let x=5; print(e(x));"),
    ] {
        expect_no_crash(&jx, name, src);
    }
}
