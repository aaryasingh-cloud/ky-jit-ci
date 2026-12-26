//! Regression suite for `for...of` loops whose element is not a plain number.
//!
//! Two wrong answers used to live here, both in `lower_index_loop`
//! (`src/lower/ast_to_ssa.rs`):
//!
//!   * `ob_forof_objs` — `for (const o of [{x:1.5},{x:2.5}]) { s = s + o.x; }`
//!     printed `9222246136947933184` (node: `4`). A `PackedObject` array's
//!     elements load as `JxValue`, which is integer-by-default in this subset,
//!     so `o.x` was typed `JxValue` and `s + o.x` did *integer* arithmetic on
//!     the IEEE-754 bits.
//!   * `ob_forof_nested` — `for (const r of [[1.5,2.5],[3.5,4.5]]) { for (const
//!     q of r) { s = s + q; } }` trapped (node: `12`). The outer element `r`
//!     was typed `JxValue`, so the inner loop's element load took the
//!     integer path too.
//!
//! The plain-float case (`for (const q of [1.5,2.5,3.5])`) always worked: the
//! array's `PackedDouble` element kind already typed the element `F64`. The fix
//! derives the element type from the elements' *own* static types when the
//! element kind cannot express it (`lower_for_of` → `for_of_elem_ty`), and
//! binds the loop variable with the element's shape so a field load resolves
//! its field's type.
//!
//! Every case is `(name, js_source, expected)` where `expected` is one of
//! [`Expect::Value`] (exact integer), [`Expect::Float`] (a decimal float — the
//! backend must print a double *as* a double, never as its raw bits),
//! [`Expect::Out`] or [`Expect::Err`]. The real `jx` binary is driven through
//! `std::process::Command` with a hard 10s wall-clock budget; a signal
//! (SIGILL/SIGSEGV/...) always fails. The binary is located via
//! `CARGO_TARGET_DIR`, and if it is absent every test prints `SKIP` and
//! returns, so `cargo test` never fails merely because the binary was not
//! built.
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
        "jx-forof-{}-{}-{}",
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

// ---------------------------------------------------------------------------
// The two bugs this suite was written for
// ---------------------------------------------------------------------------

#[test]
fn forof_float_field_accumulator() {
    with_binary("forof_float_field_accumulator", |bin| {
        run_group(
            "forof_float_field_accumulator",
            bin,
            &[
                // `ob_forof_objs`: was `9222246136947933184`.
                case(
                    "objs_float_field",
                    "let a = [{x:1.5},{x:2.5}];\nlet s = 0;\nfor (const o of a) { s = s + o.x; }\nprint(s);",
                    Expect::Value(4),
                ),
                // `ob_forof_nested`: was `runtime trap 2 (a guard failed)`.
                case(
                    "nested_float",
                    "let m = [[1.5,2.5],[3.5,4.5]];\nlet s = 0;\nfor (const r of m) { for (const q of r) { s = s + q; } }\nprint(s);",
                    Expect::Value(12),
                ),
                // The element load carries the inner array's element kind, so
                // the inner loop's element is `F64` and not `JxValue`.
                case(
                    "nested_float_scaled",
                    "let m = [[1.5,2.5],[3.5,4.5]];\nlet s = 0;\nfor (const r of m) { for (const q of r) { s = s + q * 2.0; } }\nprint(s);",
                    Expect::Value(24),
                ),
                // An accumulator already declared a double.
                case(
                    "objs_float_field_f64_init",
                    "let a = [{x:1.5},{x:2.5}];\nlet s = 0.0;\nfor (const o of a) { s = s + o.x; }\nprint(s);",
                    Expect::Value(4),
                ),
                // A float field plus a float literal in one expression.
                case(
                    "objs_float_field_plus_lit",
                    "let a = [{x:1.5},{x:2.5}];\nlet s = 0;\nfor (const o of a) { s = s + o.x + 0.5; }\nprint(s);",
                    Expect::Value(5),
                ),
                // A `let` binding rather than `const`.
                case(
                    "objs_float_field_let",
                    "let a = [{x:1.5},{x:2.5}];\nlet s = 0;\nfor (let o of a) { s = s + o.x; }\nprint(s);",
                    Expect::Value(4),
                ),
                // A single element.
                case(
                    "objs_float_field_single",
                    "let a = [{x:1.5}];\nlet s = 0;\nfor (const o of a) { s = s + o.x; }\nprint(s);",
                    Expect::Float(1.5),
                ),
                // `continue` on a float field comparison.
                case(
                    "objs_float_field_continue",
                    "let a = [{x:1.5},{x:2.5}];\nlet s = 0;\nfor (const o of a) { if (o.x > 2.0) { continue; } s = s + o.x; }\nprint(s);",
                    Expect::Float(1.5),
                ),
                // `break` inside the inner loop.
                case(
                    "nested_float_break",
                    "let m = [[1.5,2.5],[3.5,4.5]];\nlet s = 0;\nfor (const r of m) { for (const q of r) { if (q > 3.0) { break; } s = s + q; } }\nprint(s);",
                    Expect::Value(4),
                ),
                // The same array iterated by two nested loops.
                case(
                    "objs_float_field_nested_same",
                    "let a = [{x:1.5},{x:2.5}];\nlet s = 0;\nfor (const o of a) { for (const p of a) { s = s + o.x; } }\nprint(s);",
                    Expect::Value(8),
                ),
                // A float field scaled by a float literal.
                case(
                    "objs_float_field_scaled",
                    "let a = [{x:1.5},{x:2.5}];\nlet s = 0;\nfor (const o of a) { s = s + o.x * 2.0; }\nprint(s);",
                    Expect::Value(8),
                ),
                // The element's shape rides on the loop variable, so the field
                // load is typed `F64` — a second accumulator sees it too.
                case(
                    "objs_float_field_two_accs",
                    "let a = [{x:1.5},{x:2.5}];\nlet t = 0;\nfor (const o of a) { t = t + o.x; }\nprint(t);\nprint(t * 2.0);",
                    Expect::Out("4 8"),
                ),
                // Printing the float field directly.
                case(
                    "objs_float_field_print",
                    "let a = [{x:1.5},{x:2.5}];\nfor (const o of a) { print(o.x); }",
                    Expect::Out("1.5 2.5"),
                ),
                case(
                    "nested_float_print",
                    "let m = [[1.5,2.5],[3.5,4.5]];\nfor (const r of m) { for (const q of r) { print(q); } }",
                    Expect::Out("1.5 2.5 3.5 4.5"),
                ),
                // The array is function-local, so its element types come from
                // the binding rather than the top-level side table.
                case(
                    "objs_float_field_local",
                    "function f() { let a = [{x:1.5},{x:2.5}]; let s = 0; for (const o of a) { s = s + o.x; } return s; }\nprint(f());",
                    Expect::Value(4),
                ),
                case(
                    "nested_float_local",
                    "function f() { let m = [[1.5,2.5],[3.5,4.5]]; let s = 0; for (const r of m) { for (const q of r) { s = s + q; } } return s; }\nprint(f());",
                    Expect::Value(12),
                ),
            ],
        );
    });
}

// ---------------------------------------------------------------------------
// The integer and object cases that must keep working
// ---------------------------------------------------------------------------

#[test]
fn forof_int_and_object_keep() {
    with_binary("forof_int_and_object_keep", |bin| {
        run_group(
            "forof_int_and_object_keep",
            bin,
            &[
                // The plain-float case that always worked: the array's
                // `PackedDouble` kind already typed the element `F64`.
                case(
                    "plain_float",
                    "let a = [1.5,2.5,3.5];\nlet s = 0;\nfor (const q of a) { s = s + q; }\nprint(s);",
                    Expect::Float(7.5),
                ),
                case(
                    "plain_int",
                    "let a = [1,2,3];\nlet s = 0;\nfor (const q of a) { s = s + q; }\nprint(s);",
                    Expect::Value(6),
                ),
                // Integer fields: the field is not a double, so the load stays
                // `JxValue` and the integer path is correct.
                case(
                    "objs_int_field",
                    "let a = [{x:1},{x:2}];\nlet s = 0;\nfor (const o of a) { s = s + o.x; }\nprint(s);",
                    Expect::Value(3),
                ),
                // Counting, not accumulating.
                case(
                    "objs_count",
                    "let a = [{x:1.5},{x:2.5}];\nlet n = 0;\nfor (const o of a) { n = n + 1; }\nprint(n);",
                    Expect::Value(2),
                ),
                case(
                    "nested_int",
                    "let m = [[1,2],[3,4]];\nlet s = 0;\nfor (const r of m) { for (const q of r) { s = s + q; } }\nprint(s);",
                    Expect::Value(10),
                ),
                case(
                    "nested_int_count",
                    "let a = [1,2];\nlet s = 0;\nfor (const x of a) { for (const y of a) { s = s + 1; } }\nprint(s);",
                    Expect::Value(4),
                ),
                case(
                    "nested_float_count",
                    "let m = [[1.5,2.5],[3.5,4.5]];\nlet n = 0;\nfor (const r of m) { for (const q of r) { n = n + 1; } }\nprint(n);",
                    Expect::Value(4),
                ),
                // `break` on a float comparison.
                case(
                    "plain_float_break",
                    "let a = [1.5,2.5,3.5];\nlet s = 0;\nfor (const q of a) { if (q > 2.0) { break; } s = s + q; }\nprint(s);",
                    Expect::Float(1.5),
                ),
                // Direct, non-loop access must be untouched.
                case(
                    "direct_float_sum",
                    "let a = [1.5,2.5];\nprint(a[0] + a[1]);",
                    Expect::Value(4),
                ),
                case(
                    "direct_float_field",
                    "let a = [{x:1.5}];\nprint(a[0].x);",
                    Expect::Float(1.5),
                ),
                case(
                    "direct_object_fields",
                    "let o = {a:1.5,b:2.5};\nprint(o.a + o.b);",
                    Expect::Value(4),
                ),
                // `.length` on the outer and on an inner array.
                case(
                    "lengths",
                    "let m = [[1.5,2.5],[3.5,4.5]];\nprint(m.length);\nprint(m[0].length);",
                    Expect::Out("2 2"),
                ),
                case(
                    "objs_length",
                    "let a = [{x:1.5},{x:2.5}];\nprint(a.length);",
                    Expect::Value(2),
                ),
                // An empty array iterates zero times.
                case(
                    "empty",
                    "let a = [];\nlet s = 0;\nfor (const q of a) { s = s + 1; }\nprint(s);",
                    Expect::Value(0),
                ),
                // A `PackedObject` array whose elements do not all share one
                // shape: the loop still runs the right number of times.
                case(
                    "divergent_shapes",
                    "let a = [{x:1.5},{y:2}];\nlet s = 0;\nfor (const o of a) { s = s + 1; }\nprint(s);",
                    Expect::Value(2),
                ),
                // A mixed array: no single element type, so the element stays
                // `JxValue` — which is what it is stored as.
                case(
                    "mixed_elems",
                    "let a = [1,\"two\",3.5];\nlet s = 0;\nfor (const q of a) { s = s + 1; }\nprint(s);",
                    Expect::Value(3),
                ),
                // A string iterates its characters, exactly as node does
                // (`a b c`). 2026-12-24: the string iterator landed, so the
                // old clean-rejection pin is replaced by node's answer.
                case(
                    "string_iterates",
                    "let s = \"abc\";\nfor (const c of s) { print(c); }",
                    Expect::Out("a b c"),
                ),
            ],
        );
    });
}
