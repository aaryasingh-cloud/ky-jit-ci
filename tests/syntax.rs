//! Regression suite for the three syntax features that were missing from the
//! front end: `switch`, `do … while`, and `typeof`.
//!
//! Expected values are the `node` (V8) answers. Booleans print as `true`/
//! `false`, matching node, so `print(typeof x === "number")` is pinned as the
//! stdout `true`.
//!
//! The real `jx` binary is driven through `std::process::Command` with a hard
//! timeout; a signal always fails, and so does a hang. If the binary is absent
//! every test prints `SKIP`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

const TIMEOUT: Duration = Duration::from_secs(10);
const POLL: Duration = Duration::from_millis(5);

#[derive(Clone, Copy, Debug)]
enum Expect {
    /// stdout must be exactly this integer.
    Value(i64),
    /// stdout, with lines joined by a single space, must equal this string.
    Out(&'static str),
    /// A clean non-zero exit: no panic, no signal.
    Err,
}

impl Expect {
    fn describe(&self) -> String {
        match self {
            Expect::Value(v) => format!("integer {}", v),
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
        "jx-syntax-{}-{}-{}",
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

fn check(expect: &Expect, run: &Run) -> Result<(), String> {
    match expect {
        Expect::Value(want) => match &run.outcome {
            Outcome::Ok => match normalize(&run.stdout).parse::<i64>() {
                Ok(v) if v == *want => Ok(()),
                Ok(v) => Err(format!("printed `{}`, want integer {}", v, want)),
                Err(_) => Err(format!(
                    "printed `{}` which is not an integer, want {}",
                    normalize(&run.stdout),
                    want
                )),
            },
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
            Outcome::Ok => {
                Err(format!("exited 0 (printed `{}`), want a clean error", normalize(&run.stdout)))
            }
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
    if t.len() > 160 { format!("{}...", &t[..160]) } else { t }
}

fn with_binary<F: FnOnce(&Path)>(group: &str, f: F) {
    match find_binary() {
        Some(bin) => f(&bin),
        None => eprintln!("SKIP: jx binary not found (group `{}`)", group),
    }
}

// ===========================================================================
// switch
// ===========================================================================

#[test]
fn syntax_switch() {
    with_binary("switch", |bin| {
        run_group(
            "switch",
            bin,
            &[
                case(
                    "match_second",
                    "let x = 2; switch (x) { case 1: print(1); break; case 2: print(2); break; default: print(9); }",
                    Expect::Value(2),
                ),
                case(
                    "default_when_no_match",
                    "let x = 5; switch (x) { case 1: print(1); break; default: print(9); }",
                    Expect::Value(9),
                ),
                // Fall-through: `case 1` has no `break`, so `case 2`'s body runs.
                case(
                    "fall_through",
                    "let x = 1; switch (x) { case 1: print(1); case 2: print(2); break; }",
                    Expect::Out("1 2"),
                ),
                // No matching case and no `default`: nothing happens.
                case(
                    "no_match_no_default",
                    "let x = 3; switch (x) { case 1: print(1); break; } print(0);",
                    Expect::Value(0),
                ),
                // `default` may appear anywhere, not only last.
                case(
                    "default_first",
                    "let x = 2; switch (x) { default: print(9); break; case 2: print(2); break; }",
                    Expect::Value(2),
                ),
                case(
                    "case_zero",
                    "let x = 0; switch (x) { case 0: print(10); break; case 1: print(11); break; }",
                    Expect::Value(10),
                ),
                case(
                    "accumulate",
                    "let s = 0; let x = 2; switch (x) { case 1: s = s + 1; break; case 2: s = s + 10; break; \
                     case 3: s = s + 100; break; } print(s);",
                    Expect::Value(10),
                ),
                // `break` exits the switch, not the enclosing loop.
                case(
                    "in_loop",
                    "let s = 0; for (let i = 0; i < 4; i = i + 1) { switch (i) { case 1: s = s + 1; break; \
                     case 3: s = s + 100; break; default: s = s + 1000; } } print(s);",
                    Expect::Value(2101),
                ),
                case(
                    "nested",
                    "let x = 1; let y = 2; switch (x) { case 1: switch (y) { case 2: print(12); break; } break; }",
                    Expect::Value(12),
                ),
                // The discriminant is evaluated once, and may be any expression.
                case(
                    "computed_disc",
                    "let a = [10, 20, 30]; let i = 1; switch (a[i]) { case 10: print(1); break; \
                     case 20: print(2); break; }",
                    Expect::Value(2),
                ),
                case(
                    "call_disc",
                    "function f(n) { return n * 2; } switch (f(3)) { case 6: print(6); break; default: print(0); }",
                    Expect::Value(6),
                ),
                // An empty body is legal.
                case("empty_body", "let x = 1; switch (x) { } print(7);", Expect::Value(7)),
                // A `default` alone, with no `case` at all.
                case("default_only", "let x = 1; switch (x) { default: print(7); }", Expect::Value(7)),
                // An empty clause body falls through to the next clause.
                case(
                    "empty_clause",
                    "let x = 1; switch (x) { case 1: case 2: print(2); break; }",
                    Expect::Value(2),
                ),
                // A float discriminant compares as a double.
                case(
                    "float_disc",
                    "let x = 1.5; switch (x) { case 1.5: print(1); break; case 2.5: print(2); break; }",
                    Expect::Value(1),
                ),
                // A `case` expression may itself be a call.
                case(
                    "call_case",
                    "function f(n) { return n + 1; } let x = 4; switch (x) { case f(3): print(1); break; \
                     case f(4): print(2); break; }",
                    Expect::Value(1),
                ),
                // `default` in the middle: a miss runs it and falls through.
                case(
                    "default_middle_miss",
                    "let x = 5; switch (x) { case 1: print(1); default: print(9); case 2: print(2); }",
                    Expect::Out("9 2"),
                ),
                case(
                    "default_middle_match",
                    "let x = 1; switch (x) { case 1: print(1); default: print(9); case 2: print(2); }",
                    Expect::Out("1 9 2"),
                ),
                // A `return` inside a clause leaves the function.
                case(
                    "return_in_case",
                    "function h(n) { switch (n) { case 1: return 10; case 2: return 20; default: return 30; } } \
                     print(h(2)); print(h(5));",
                    Expect::Out("20 30"),
                ),
                // A switch inside a for-of.
                case(
                    "in_for_of",
                    "let a = [1,2]; for (let v of a) { switch (v) { case 1: print(10); break; default: print(20); } }",
                    Expect::Out("10 20"),
                ),
                // `continue` inside a switch belongs to the enclosing loop.
                case(
                    "continue_targets_loop",
                    "let i = 0; while (i < 3) { i = i + 1; switch (i) { case 2: continue; } print(i); }",
                    Expect::Out("1 3"),
                ),
                // A `break` inside a nested loop breaks the loop, not the switch.
                case(
                    "nested_loop_break",
                    "let x = 1; switch (x) { case 1: for (let i = 0; i < 3; i = i + 1) { if (i == 1) { break; } \
                     print(i); } break; }",
                    Expect::Value(0),
                ),
        // A boolean discriminant compares as a boolean: `case true` matches
        // `true` and `case 1` would not (JS `===` is strict across types).
        case(
            "bool_disc_true",
            "let x = 7; let b = x > 5; switch (b) { case true: print(1); break; case false: print(0); break; }",
            Expect::Value(1),
        ),
        case(
            "bool_disc_false",
            "let x = 3; let b = x > 5; switch (b) { case true: print(1); break; case false: print(0); break; }",
            Expect::Value(0),
        ),
        // A boolean `case` against a numeric discriminant can never match, and
        // the lowering cannot say so from the raw register, so it is rejected
        // rather than answered from `0`/`1`.
        case(
            "bool_case_int_disc_rejected",
            "let x = 0; switch (x) { case true: print(1); break; default: print(0); }",
            Expect::Err,
        ),
        // A string discriminant cannot be compared (no string values).
        case(
            "string_disc_rejected",
            "let s = \"hi\"; switch (s) { case \"hi\": print(1); break; }",
            Expect::Err,
        ),
            ],
        );
    });
}

// ===========================================================================
// do … while
// ===========================================================================

#[test]
fn syntax_do_while() {
    with_binary("do_while", |bin| {
        run_group(
            "do_while",
            bin,
            &[
                case(
                    "runs_to_condition",
                    "let i = 0; do { i = i + 1; } while (i < 3); print(i);",
                    Expect::Value(3),
                ),
                // The body runs at least once even when the condition is false.
                case(
                    "body_runs_once",
                    "let i = 10; do { i = i + 1; } while (i < 3); print(i);",
                    Expect::Value(11),
                ),
                case(
                    "false_first",
                    "let i = 0; do { i = i + 1; } while (i < 0); print(i);",
                    Expect::Value(1),
                ),
                case(
                    "accumulate",
                    "let s = 0; let i = 0; do { s = s + i; i = i + 1; } while (i < 5); print(s);",
                    Expect::Value(10),
                ),
                case(
                    "break",
                    "let i = 0; do { i = i + 1; if (i == 2) { break; } } while (i < 10); print(i);",
                    Expect::Value(2),
                ),
                // `continue` jumps to the condition, so the rest of the body is
                // skipped for that iteration only.
                case(
                    "continue",
                    "let s = 0; let i = 0; do { i = i + 1; if (i == 2) { continue; } s = s + 10; } while (i < 4); \
                     print(s);",
                    Expect::Value(30),
                ),
                // Nested do-while.
                case(
                    "nested",
                    "let c = 0; let i = 0; do { let j = 0; do { c = c + 1; j = j + 1; } while (j < 3); \
                     i = i + 1; } while (i < 2); print(c);",
                    Expect::Value(6),
                ),
                // A do-while inside a for loop.
                case(
                    "in_for",
                    "let s = 0; for (let i = 0; i < 3; i = i + 1) { let j = 0; do { s = s + 1; j = j + 1; } \
                     while (j < 2); } print(s);",
                    Expect::Value(6),
                ),
                // `break` inside a nested loop leaves the loop, not the do-while.
                case(
                    "nested_loop_break",
                    "let i = 0; do { i = i + 1; for (let j = 0; j < 5; j = j + 1) { if (j == 1) { break; } \
                     print(j); } } while (i < 2); print(i);",
                    Expect::Out("0 0 2"),
                ),
        // A `return` inside the body leaves the function.
        case(
            "return_in_body",
            "function f() { let i = 0; do { i = i + 1; if (i == 3) { return i; } } while (i < 10); \
             return 0; } print(f());",
            Expect::Value(3),
        ),
        // A condition that introduces control flow of its own.
        case(
            "short_circuit_condition",
            "let i = 0; do { i = i + 1; } while (i < 5 && i != 3); print(i);",
            Expect::Value(3),
        ),
        // A switch inside a do-while body, with `break` in both.
        case(
            "switch_in_body",
            "let out = 0; for (let i = 0; i < 3; i = i + 1) { switch (i) { case 0: do { out = out + 1; } \
             while (out < 2); break; case 1: out = out + 10; break; default: out = out + 100; } } print(out);",
            Expect::Value(112),
        ),
            ],
        );
    });
}

// ===========================================================================
// typeof
// ===========================================================================

#[test]
fn syntax_typeof() {
    with_binary("typeof", |bin| {
        run_group(
            "typeof",
            bin,
            &[
                case("int_true", "let x = 5; print(typeof x === \"number\");", Expect::Out("true")),
                case("int_false", "let x = 5; print(typeof x === \"string\");", Expect::Out("false")),
                case("string", "let s = \"hi\"; print(typeof s === \"string\");", Expect::Out("true")),
                case("boolean", "let b = true; print(typeof b === \"boolean\");", Expect::Out("true")),
                case("literal_int", "print(typeof 5 === \"number\");", Expect::Out("true")),
                case("literal_float", "print(typeof 1.5 === \"number\");", Expect::Out("true")),
                case("function", "function f(){return 1;} print(typeof f === \"function\");", Expect::Out("true")),
                case("array", "let a = [1,2]; print(typeof a === \"object\");", Expect::Out("true")),
                case("object", "let o = {x:1}; print(typeof o === \"object\");", Expect::Out("true")),
                case("undefined", "let u = undefined; print(typeof u === \"undefined\");", Expect::Out("true")),
                // `typeof null` is `"object"` in JS.
                case("null", "let n = null; print(typeof n === \"object\");", Expect::Out("true")),
                // In a condition.
                case(
                    "in_if",
                    "let x = 5; if (typeof x === \"number\") { print(1); } else { print(0); }",
                    Expect::Value(1),
                ),
                case(
                    "negated",
                    "let x = 5; let r = 0; if (!(typeof x === \"string\")) { r = 1; } print(r);",
                    Expect::Value(1),
                ),
                // `!==` and `!=` are folded too.
                case(
                    "ne_operators",
                    "let x = 5; print(typeof x !== \"number\"); print(typeof x != \"number\"); \
                     print(typeof x == \"number\");",
                    Expect::Out("false false true"),
                ),
                // The literal may be on the left.
                case("literal_left", "let x = 5; print(\"number\" === typeof x);", Expect::Out("true")),
                // The operand is still evaluated: `typeof f()` must call `f`.
                case(
                    "call_operand_evaluated",
                    "function f(n) { print(n); return n * 2; } print(typeof f(3) === \"number\");",
                    Expect::Out("3 true"),
                ),
                // An array element's type comes from the element kind.
                case("elem", "let a = [1,2]; print(typeof a[0] === \"number\");", Expect::Out("true")),
                // A parameter typed by its call sites.
                case(
                    "param_from_call_site",
                    "function g(v) { return typeof v === \"number\"; } print(g(5));",
                    Expect::Out("true"),
                ),
                // A call result typed by the callee's return.
                case(
                    "call_result",
                    "function f(n) { return n * 2; } print(typeof f(3) === \"number\");",
                    Expect::Out("true"),
                ),
                // A bare `typeof` lowers to the name string, so `print` writes
                // its bytes rather than the pointer sitting in the register.
                case("bare", "let x = 5; print(typeof x);", Expect::Out("number")),
                case("bare_literal", "print(typeof 1);", Expect::Out("number")),
                case("bare_string", "print(typeof \"s\");", Expect::Out("string")),
                case("bare_stored", "let t = typeof 1.5; print(t);", Expect::Out("number")),
                // A type the boundary proofs cannot resolve is still a clean
                // error, never a guess.
                case(
                    "bare_unknown_rejected",
                    "let o = {x: 1}; print(typeof o.x);",
                    Expect::Err,
                ),
                // A type the boundary proofs never settle is rejected, not
                // guessed.
                case(
                    "unknown_rejected",
                    "function g(v) { return typeof v === \"number\"; } print(g(\"s\")); print(g(1));",
                    Expect::Err,
                ),
            ],
        );
    });
}
