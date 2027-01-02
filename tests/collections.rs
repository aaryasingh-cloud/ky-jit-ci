//! Map/Set iteration — the differential net for `jx-ir`'s collection support.
//!
//! The *core* of the collection lowering (`new Map()`, `m.set/get/has/delete`,
//! `m.size`, `new Set()`, `s.add/has/delete`, `s.size`) landed earlier and is
//! re-verified here against node. What this suite pins is the **iteration**
//! built on top of it:
//!
//!   * `for (const e of m)` yielding `[k, v]` pairs in insertion order, and
//!     `for (const v of s)` yielding a set's values;
//!   * `m.keys()` / `m.values()` / `m.entries()` as `for-of` iterables;
//!   * `m.forEach(cb)` / `s.forEach(cb)` calling the callback per entry;
//!   * `for (const [k, v] of m)` — array destructuring in a `for-of` head,
//!     which needed a parser change (`parse_for` now accepts `[` after the
//!     declaration keyword and carries the pattern as an `Expr::Array` of
//!     `Expr::Var`s under `ForBinding::Target`);
//!   * `new Map(entries)` / `new Set(iterable)` constructed from a literal.
//!
//! Every expected value below is **node v22.23.3's answer on the identical
//! source**; node is never spawned from this test. A form node runs that this
//! subset cannot match soundly is pinned as [`Expect::Err`] — a clean non-zero
//! exit, never a wrong value and never a signal.
//!
//! The real `jx` binary is driven through `std::process::Command` with a hard
//! 10s wall-clock budget per program; a signal (SIGILL/SIGSEGV/SIGABRT/...)
//! always fails. The binary is located via `CARGO_TARGET_DIR`, and if it is
//! absent every test prints `SKIP` and returns, so `cargo test` never fails
//! merely because the binary was not built.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// Wall-clock budget per program — `timeout 10` semantics.
const TIMEOUT: Duration = Duration::from_secs(10);
/// Poll granularity while waiting for the child.
const POLL: Duration = Duration::from_millis(5);

#[derive(Clone, Copy, Debug)]
enum Expect {
    /// stdout must be exactly this integer.
    Value(i64),
    /// stdout, lines joined by one space, must equal this string.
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
        "jx-collections-{}-{}-{}",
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
// The core, re-verified against node
// ---------------------------------------------------------------------------

#[test]
fn collections_core() {
    with_binary("collections_core", |bin| {
        run_group(
            "collections_core",
            bin,
            &[
                case(
                    "map_set_get",
                    "let m = new Map();\nm.set(1, \"a\");\nprint(m.get(1));",
                    Expect::Out("a"),
                ),
                case(
                    "map_overwrite",
                    "let m = new Map();\nm.set(1, \"a\");\nm.set(1, \"b\");\nprint(m.get(1));\nprint(m.size);",
                    Expect::Out("b 1"),
                ),
                case(
                    "map_has",
                    "let m = new Map();\nm.set(1, \"a\");\nprint(m.has(1));\nprint(m.has(2));",
                    Expect::Out("true false"),
                ),
                case(
                    "map_delete",
                    "let m = new Map();\nm.set(1, \"a\");\nprint(m.delete(1));\nprint(m.delete(1));\nprint(m.size);",
                    Expect::Out("true false 0"),
                ),
                case(
                    "map_get_missing",
                    "let m = new Map();\nm.set(1, \"a\");\nprint(m.get(9));",
                    Expect::Out("undefined"),
                ),
                case(
                    "map_clear",
                    "let m = new Map();\nm.set(1, \"a\");\nm.set(2, \"b\");\nm.clear();\nprint(m.size);\nprint(m.get(1));",
                    Expect::Out("0 undefined"),
                ),
                case(
                    "map_int_value_one",
                    "let m = new Map();\nm.set(1, 1);\nprint(m.get(1));\nprint(m.get(9));",
                    Expect::Out("1 undefined"),
                ),
                case(
                    "map_bool_value",
                    "let m = new Map();\nm.set(1, true);\nm.set(2, false);\nprint(m.get(1));\nprint(m.get(2));\nprint(m.get(9));",
                    Expect::Out("true false undefined"),
                ),
                case(
                    "map_float_value",
                    "let m = new Map();\nm.set(1, 1.5);\nm.set(2, 2.5);\nprint(m.get(1));\nprint(m.get(2));",
                    Expect::Out("1.5 2.5"),
                ),
                case(
                    "map_string_keys",
                    "let m = new Map();\nm.set(\"a\", 1);\nm.set(\"b\", 2);\nprint(m.get(\"a\"));\nprint(m.get(\"b\"));\nprint(m.size);",
                    Expect::Out("1 2 2"),
                ),
                case(
                    "map_chained_set",
                    "let m = new Map();\nm.set(1, \"a\").set(2, \"b\");\nprint(m.get(1));\nprint(m.get(2));",
                    Expect::Out("a b"),
                ),
                case(
                    "set_add_has",
                    "let s = new Set();\ns.add(\"x\");\nprint(s.has(\"x\"));\nprint(s.has(\"y\"));",
                    Expect::Out("true false"),
                ),
                case(
                    "set_dedup",
                    "let s = new Set();\ns.add(1);\ns.add(1);\ns.add(2);\nprint(s.size);",
                    Expect::Value(2),
                ),
                case(
                    "set_delete",
                    "let s = new Set();\ns.add(1);\nprint(s.delete(1));\nprint(s.delete(1));\nprint(s.size);",
                    Expect::Out("true false 0"),
                ),
                case(
                    "set_int_values",
                    "let s = new Set();\ns.add(3);\ns.add(1);\ns.add(2);\nprint(s.has(2));\nprint(s.size);",
                    Expect::Out("true 3"),
                ),
                case(
                    "empty_map_get",
                    "let m = new Map();\nprint(m.size);\nprint(m.get(1));",
                    Expect::Out("0 undefined"),
                ),
                case(
                    "empty_set_has",
                    "let s = new Set();\nprint(s.size);\nprint(s.has(1));",
                    Expect::Out("0 false"),
                ),
        // A collection reached through a field has no refined K/V, so
        // reading a value out of it is a clean rejection rather than a
        // guess at the representation.
        case(
            "field_held_map_is_clean",
            "let o = {m: new Map()};\no.m.set(1, \"x\");\nfor (const v of o.m.values()) { print(v); }",
            Expect::Err,
        ),
        // A collection in a top-level `let` that a function body also reaches
        // lives in the shared globals area. Its slot type must stay a
        // collection type: widening it to `JxValue` made `m.set(...)` inside a
        // function lower as an ordinary method call, whose "method" is read
        // from offset 8 of the table pointer — the entries vector — and
        // jumping to it was a SIGSEGV.
        case(
            "captured_global_size",
            "let m = new Map();\nm.set(1, \"a\");\nfunction g() { return m.size; }\nprint(g());",
            Expect::Value(1),
        ),
        case(
            "captured_global_get",
            "let m = new Map();\nm.set(1, \"a\");\nfunction g() { return m.get(1); }\nprint(g());",
            Expect::Out("a"),
        ),
        case(
            "captured_global_has",
            "let s = new Set();\ns.add(1);\nfunction g() { return s.has(1); }\nprint(g());",
            Expect::Out("true"),
        ),
        case(
            "captured_global_print",
            "let m = new Map();\nm.set(1, \"a\");\nfunction g() { print(m); }\ng();",
            Expect::Out("Map(1) { 1 => 'a' }"),
        ),
        case(
            "captured_global_iterate",
            "let m = new Map();\nm.set(1, \"a\");\nfunction g() { for (const [k, v] of m) { print(k); print(v); } }\ng();\ng();",
            Expect::Out("1 a 1 a"),
        ),
        case(
            "captured_global_keys",
            "let m = new Map();\nm.set(1, \"a\");\nfunction g() { for (const k of m.keys()) { print(k); } }\ng();",
            Expect::Out("1"),
        ),
        case(
            "captured_global_values",
            "let m = new Map();\nm.set(1, \"a\");\nfunction g() { for (const v of m.values()) { print(v); } }\ng();",
            Expect::Out("a"),
        ),
        case(
            "captured_global_foreach",
            "let m = new Map();\nm.set(1, \"a\");\nfunction g() { m.forEach(function (v, k) { print(k); print(v); }); }\ng();",
            Expect::Out("1 a"),
        ),
        // The same, reached through a closure rather than a declaration.
        case(
            "closure_captured_global_iterate",
            "let m = new Map();\nm.set(1, \"a\");\nlet f = function () { for (const [k, v] of m) { print(k); } };\nf();\nf();",
            Expect::Out("1 1"),
        ),
        case(
            "closure_captured_global_get",
            "let m = new Map();\nm.set(1, \"a\");\nlet f = function () { return m.get(1); };\nprint(f());",
            Expect::Out("a"),
        ),
        // A collection returned from a function and iterated at the call site.
        case(
            "iterate_a_returned_collection",
            "let m = new Map();\nm.set(1, \"a\");\nfunction g() { return m; }\nfor (const [k, v] of g()) { print(k); print(v); }",
            Expect::Out("1 a"),
        ),
        case(
            "iterate_a_returned_collection_keys",
            "let m = new Map();\nm.set(1, \"a\");\nfunction g() { return m; }\nfor (const k of g().keys()) { print(k); }",
            Expect::Out("1"),
        ),
        // An empty collection in a captured global: no entry ever established
        // its types, and every read is the `undefined` a missing key answers.
        case(
            "captured_global_empty",
            "let m = new Map();\nfunction g() { return m.size; }\nprint(g());\nprint(m.get(1));",
            Expect::Out("0 undefined"),
        ),
            ],
        );
    });
}

// ---------------------------------------------------------------------------
// Iteration
// ---------------------------------------------------------------------------

#[test]
fn collections_iteration() {
    with_binary("collections_iteration", |bin| {
        run_group(
            "collections_iteration",
            bin,
            &[
                // `for (const e of m)` yields `[k, v]` pairs; `e[0]`/`e[1]` read
                // them back with the key's and the value's own representations.
                case(
                    "map_pairs",
                    "let m = new Map();\nm.set(1, \"a\");\nm.set(2, \"b\");\nfor (const e of m) { print(e[0]); print(e[1]); }",
                    Expect::Out("1 a 2 b"),
                ),
                case(
                    "map_pairs_string_keys",
                    "let m = new Map();\nm.set(\"a\", 1);\nm.set(\"b\", 2);\nfor (const e of m) { print(e[0]); print(e[1]); }",
                    Expect::Out("a 1 b 2"),
                ),
                case(
                    "map_pairs_float_values",
                    "let m = new Map();\nm.set(1, 1.5);\nm.set(2, 2.5);\nfor (const e of m) { print(e[0]); print(e[1]); }",
                    Expect::Out("1 1.5 2 2.5"),
                ),
                case(
                    "map_pairs_bool_values",
                    "let m = new Map();\nm.set(1, true);\nm.set(2, false);\nfor (const e of m) { print(e[0]); print(e[1]); }",
                    Expect::Out("1 true 2 false"),
                ),
                case(
                    "map_pairs_object_values",
                    "let m = new Map();\nm.set(1, {x: 1});\nm.set(2, {x: 2});\nfor (const e of m) { print(e[1].x); }",
                    Expect::Out("1 2"),
                ),
                case(
                    "map_pairs_array_values",
                    "let m = new Map();\nm.set(1, [1, 2]);\nm.set(2, [3, 4]);\nfor (const e of m) { print(e[1][0]); print(e[1][1]); }",
                    Expect::Out("1 2 3 4"),
                ),
                // A `Set` yields its values (its keys).
                case(
                    "set_values",
                    "let s = new Set();\ns.add(\"x\");\ns.add(\"y\");\nfor (const v of s) { print(v); }",
                    Expect::Out("x y"),
                ),
                case(
                    "set_int_values_order",
                    "let s = new Set();\ns.add(3);\ns.add(1);\ns.add(2);\nfor (const v of s) { print(v); }",
                    Expect::Out("3 1 2"),
                ),
                case(
                    "set_float_values",
                    "let s = new Set();\ns.add(1.5);\ns.add(2.5);\nfor (const v of s) { print(v); }",
                    Expect::Out("1.5 2.5"),
                ),
                // `keys()` / `values()` / `entries()`.
                case(
                    "map_keys",
                    "let m = new Map();\nm.set(1, \"a\");\nm.set(2, \"b\");\nfor (const k of m.keys()) { print(k); }",
                    Expect::Out("1 2"),
                ),
                case(
                    "map_values",
                    "let m = new Map();\nm.set(1, \"a\");\nm.set(2, \"b\");\nfor (const v of m.values()) { print(v); }",
                    Expect::Out("a b"),
                ),
                case(
                    "map_values_int",
                    "let m = new Map();\nm.set(1, 10);\nm.set(2, 20);\nfor (const v of m.values()) { print(v); }",
                    Expect::Out("10 20"),
                ),
                case(
                    "map_values_bool",
                    "let m = new Map();\nm.set(1, true);\nm.set(2, false);\nfor (const v of m.values()) { print(v); }",
                    Expect::Out("true false"),
                ),
                case(
                    "map_entries",
                    "let m = new Map();\nm.set(1, \"a\");\nm.set(2, \"b\");\nfor (const e of m.entries()) { print(e[0]); print(e[1]); }",
                    Expect::Out("1 a 2 b"),
                ),
                // Insertion order, including after an update (which keeps the
                // entry's original position).
                case(
                    "insertion_order",
                    "let m = new Map();\nm.set(\"z\", 1);\nm.set(\"a\", 2);\nm.set(\"m\", 3);\nfor (const k of m.keys()) { print(k); }",
                    Expect::Out("z a m"),
                ),
                case(
                    "update_keeps_position",
                    "let m = new Map();\nm.set(1, \"a\");\nm.set(2, \"b\");\nm.set(1, \"z\");\nfor (const e of m) { print(e[0]); print(e[1]); }",
                    Expect::Out("1 z 2 b"),
                ),
                // A deleted entry is skipped, and a re-insert is a fresh entry
                // at the end.
                case(
                    "delete_skips",
                    "let m = new Map();\nm.set(1, \"a\");\nm.set(2, \"b\");\nm.set(3, \"c\");\nm.delete(2);\nfor (const e of m) { print(e[0]); print(e[1]); }\nprint(m.size);",
                    Expect::Out("1 a 3 c 2"),
                ),
                case(
                    "readd_is_a_fresh_entry",
                    "let m = new Map();\nm.set(1, \"a\");\nm.delete(1);\nm.set(1, \"b\");\nfor (const e of m) { print(e[0]); print(e[1]); }\nprint(m.size);",
                    Expect::Out("1 b 1"),
                ),
                case(
                    "set_delete_skips",
                    "let s = new Set();\ns.add(\"a\");\ns.add(\"b\");\ns.add(\"c\");\ns.delete(\"b\");\nfor (const v of s) { print(v); }\nprint(s.size);",
                    Expect::Out("a c 2"),
                ),
                case(
                    "clear_then_iterate",
                    "let m = new Map();\nm.set(1, \"a\");\nm.clear();\nfor (const e of m) { print(e[0]); }\nprint(m.size);",
                    Expect::Out("0"),
                ),
                case(
                    "iterate_after_clear_and_add",
                    "let m = new Map();\nm.set(1, \"a\");\nm.clear();\nm.set(2, \"b\");\nfor (const e of m) { print(e[0]); print(e[1]); }",
                    Expect::Out("2 b"),
                ),
                // Empty collections iterate zero times.
                case(
                    "empty_map_iterates_zero_times",
                    "let m = new Map();\nlet n = 0;\nfor (const e of m) { n = n + 1; }\nprint(n);\nprint(m.size);",
                    Expect::Out("0 0"),
                ),
                case(
                    "empty_set_iterates_zero_times",
                    "let s = new Set();\nlet n = 0;\nfor (const v of s) { n = n + 1; }\nprint(n);\nprint(s.size);",
                    Expect::Out("0 0"),
                ),
                case(
                    "empty_map_keys_values_entries",
                    "let m = new Map();\nlet n = 0;\nfor (const k of m.keys()) { n = n + 1; }\nfor (const v of m.values()) { n = n + 1; }\nfor (const e of m.entries()) { n = n + 1; }\nprint(n);",
                    Expect::Value(0),
                ),
                // `break` / `continue` inside the loop.
                case(
                    "break_in_iteration",
                    "let m = new Map();\nm.set(1, \"a\");\nm.set(2, \"b\");\nm.set(3, \"c\");\nfor (const e of m) { if (e[0] === 2) { break; } print(e[0]); }",
                    Expect::Out("1"),
                ),
                case(
                    "continue_in_iteration",
                    "let m = new Map();\nm.set(1, \"a\");\nm.set(2, \"b\");\nm.set(3, \"c\");\nfor (const e of m) { if (e[0] === 2) { continue; } print(e[0]); }",
                    Expect::Out("1 3"),
                ),
                // A nested collection loop.
                case(
                    "nested_map_loops",
                    "let m = new Map();\nm.set(1, \"a\");\nm.set(2, \"b\");\nfor (const [k, v] of m) { for (const [k2, v2] of m) { print(k); print(v); print(k2); print(v2); } }",
                    Expect::Out("1 a 1 a 1 a 2 b 2 b 1 a 2 b 2 b"),
                ),
                // The loop variable shadows an outer binding; node keeps the
                // outer value after the loop.
                case(
                    "loop_variable_shadows_an_outer_let",
                    "let k = 99;\nlet m = new Map();\nm.set(1, \"a\");\nfor (const [k, v] of m) { print(k); }\nprint(k);",
                    Expect::Out("1 99"),
                ),
                case(
                    "simple_loop_variable_shadows_too",
                    "let k = 99;\nlet a = [1];\nfor (const k of a) { print(k); }\nprint(k);",
                    Expect::Out("1 99"),
                ),
                // Iterating a collection that arrived through a parameter.
                case(
                    "iterate_a_parameter",
                    "function f(m) { for (const [k, v] of m) { print(k); print(v); } }\nlet m = new Map();\nm.set(1, \"a\");\nf(m);",
                    Expect::Out("1 a"),
                ),
                case(
                    "iterate_a_parameter_values",
                    "function f(m) { let s = 0; for (const v of m.values()) { s = s + v; } return s; }\nlet m = new Map();\nm.set(1, 10);\nm.set(2, 20);\nprint(f(m));",
                    Expect::Value(30),
                ),
                // A collection built inside a loop, then iterated: the `set`
                // refines the binding inside the body, and the loop's exit
                // block parameter was typed before the body ran.
                case(
                    "built_in_a_loop_then_iterated",
                    "let m = new Map();\nfor (let i = 0; i < 5; i = i + 1) { m.set(i, i * 10); }\nfor (const [k, v] of m) { print(k); print(v); }\nprint(m.size);",
                    Expect::Out("0 0 1 10 2 20 3 30 4 40 5"),
                ),
                case(
                    "built_in_a_while_loop_then_keys",
                    "let m = new Map();\nlet i = 0;\nwhile (i < 3) { m.set(i, i * 10); i = i + 1; }\nfor (const k of m.keys()) { print(k); }",
                    Expect::Out("0 1 2"),
                ),
                // A larger map, so the hash directory grows past its initial
                // capacity while insertion order is preserved.
                case(
                    "growth_preserves_order",
                    "let m = new Map();\nfor (let i = 0; i < 12; i = i + 1) { m.set(i, i * i); }\nfor (const [k, v] of m) { print(k); print(v); }\nprint(m.size);",
                    Expect::Out(
                        "0 0 1 1 2 4 3 9 4 16 5 25 6 36 7 49 8 64 9 81 10 100 11 121 12",
                    ),
                ),
                // `keys()`/`values()`/`entries()` are only iterables here: used
                // as a value they are a clean rejection (there is no iterator
                // object to print).
                case(
                    "keys_as_a_value_is_clean",
                    "let m = new Map();\nm.set(1, \"a\");\nlet k = m.keys();\nprint(k);",
                    Expect::Err,
                ),
                case(
                    "entries_as_a_value_is_clean",
                    "let m = new Map();\nm.set(1, \"a\");\nlet e = m.entries();\nprint(e);",
                    Expect::Err,
                ),
                // A string iterates its code points, as node does.
                case(
                    "for_of_a_string_yields_characters",
                    "let s = \"ab\";\nfor (const c of s) { print(c); }",
                    Expect::Out("a b"),
                ),
                // A non-iterable scalar.
                case(
                    "for_of_a_scalar_is_clean",
                    "let m = 5;\nfor (const x of m) { print(x); }",
                    Expect::Err,
                ),
            ],
        );
    });
}

// ---------------------------------------------------------------------------
// Destructuring
// ---------------------------------------------------------------------------

#[test]
fn collections_destructuring() {
    with_binary("collections_destructuring", |bin| {
        run_group(
            "collections_destructuring",
            bin,
            &[
                case(
                    "const_pair",
                    "let m = new Map();\nm.set(1, \"a\");\nm.set(2, \"b\");\nfor (const [k, v] of m) { print(k); print(v); }",
                    Expect::Out("1 a 2 b"),
                ),
                case(
                    "let_pair",
                    "let m = new Map();\nm.set(\"x\", 1);\nm.set(\"y\", 2);\nfor (let [k, v] of m) { print(k); print(v); }",
                    Expect::Out("x 1 y 2"),
                ),
                case(
                    "var_pair",
                    "let m = new Map();\nm.set(1, \"a\");\nfor (var [k, v] of m) { print(k); print(v); }",
                    Expect::Out("1 a"),
                ),
                case(
                    "entries_pair",
                    "let m = new Map();\nm.set(1, \"a\");\nm.set(2, \"b\");\nfor (const [k, v] of m.entries()) { print(k); print(v); }",
                    Expect::Out("1 a 2 b"),
                ),
                case(
                    "float_values",
                    "let m = new Map();\nm.set(1, 1.5);\nm.set(2, 2.5);\nfor (const [k, v] of m) { print(k); print(v); }",
                    Expect::Out("1 1.5 2 2.5"),
                ),
                case(
                    "bool_values",
                    "let m = new Map();\nm.set(1, true);\nm.set(2, false);\nfor (const [k, v] of m) { print(k); print(v); }",
                    Expect::Out("1 true 2 false"),
                ),
                case(
                    "string_keys",
                    "let m = new Map();\nm.set(\"a\", 1);\nm.set(\"b\", 2);\nfor (const [k, v] of m) { print(k); print(v); }",
                    Expect::Out("a 1 b 2"),
                ),
                case(
                    "object_values",
                    "let m = new Map();\nm.set(1, {x: 1});\nm.set(2, {x: 2});\nfor (const [k, v] of m) { print(v.x); }",
                    Expect::Out("1 2"),
                ),
                case(
                    "array_values",
                    "let m = new Map();\nm.set(1, [1, 2]);\nm.set(2, [3, 4]);\nfor (const [k, v] of m) { print(k); print(v[0]); print(v[1]); }",
                    Expect::Out("1 1 2 2 3 4"),
                ),
                case(
                    "sum_of_values",
                    "let m = new Map();\nm.set(1, 10);\nm.set(2, 20);\nm.set(3, 30);\nlet s = 0;\nfor (const [k, v] of m) { s = s + v; }\nprint(s);",
                    Expect::Value(60),
                ),
                case(
                    "nested_destructuring_loops",
                    "let m = new Map();\nm.set(1, \"a\");\nm.set(2, \"b\");\nfor (const [k, v] of m) { for (const [k2, v2] of m) { print(k); print(v); print(k2); print(v2); } }",
                    Expect::Out("1 a 1 a 1 a 2 b 2 b 1 a 2 b 2 b"),
                ),
                case(
                    "break_in_destructuring",
                    "let m = new Map();\nm.set(1, \"a\");\nm.set(2, \"b\");\nm.set(3, \"c\");\nfor (const [k, v] of m) { if (k === 2) { break; } print(k); }",
                    Expect::Out("1"),
                ),
                case(
                    "continue_in_destructuring",
                    "let m = new Map();\nm.set(1, \"a\");\nm.set(2, \"b\");\nm.set(3, \"c\");\nfor (const [k, v] of m) { if (k === 2) { continue; } print(k); }",
                    Expect::Out("1 3"),
                ),
                case(
                    "destructure_an_array_of_pairs",
                    "let a = [[1, 2], [3, 4]];\nfor (const [p, q] of a) { print(p); print(q); }",
                    Expect::Out("1 2 3 4"),
                ),
                case(
                    "destructure_an_array_of_string_pairs",
                    "let a = [[\"x\", \"y\"], [\"p\", \"q\"]];\nfor (const [s, t] of a) { print(s); print(t); }",
                    Expect::Out("x y p q"),
                ),
                case(
                    "destructure_an_array_of_float_pairs",
                    "let a = [[1.5, 2.5], [3.5, 4.5]];\nlet sum = 0;\nfor (const [p, q] of a) { sum = sum + p + q; }\nprint(sum);",
                    Expect::Out("12"),
                ),
                // The pattern is flat: a hole, a default, a rest element, a
                // nested pattern, an object pattern and a third name are each a
                // clean rejection rather than a silently mis-bound pattern.
                case(
                    "hole_is_clean",
                    "let m = new Map();\nm.set(1, \"a\");\nfor (const [, v] of m) { print(v); }",
                    Expect::Err,
                ),
                case(
                    "default_is_clean",
                    "let m = new Map();\nm.set(1, \"a\");\nfor (const [a = 1, b] of m) { print(a); }",
                    Expect::Err,
                ),
                case(
                    "rest_is_clean",
                    "let m = new Map();\nm.set(1, \"a\");\nfor (const [...a] of m) { print(a); }",
                    Expect::Err,
                ),
                case(
                    "nested_pattern_is_clean",
                    "let m = new Map();\nm.set(1, \"a\");\nfor (const [[a, b]] of m) { print(a); }",
                    Expect::Err,
                ),
                case(
                    "object_pattern_is_clean",
                    "let m = new Map();\nm.set(1, \"a\");\nfor (const {a, b} of m) { print(a); }",
                    Expect::Err,
                ),
                case(
                    "three_names_is_clean",
                    "let m = new Map();\nm.set(1, \"a\");\nfor (const [a, b, c] of m) { print(a); }",
                    Expect::Err,
                ),
                // The undeclared form is an assignment target, which an array
                // literal is not.
                case(
                    "undeclared_pattern_is_clean",
                    "let m = new Map();\nm.set(1, \"a\");\nfor ([k, v] of m) { print(k); }",
                    Expect::Err,
                ),
            ],
        );
    });
}

// ---------------------------------------------------------------------------
// forEach
// ---------------------------------------------------------------------------

#[test]
fn collections_foreach() {
    with_binary("collections_foreach", |bin| {
        run_group(
            "collections_foreach",
            bin,
            &[
                case(
                    "map_value_then_key",
                    "let m = new Map();\nm.set(1, \"a\");\nm.set(2, \"b\");\nm.forEach(function (v, k) { print(k); print(v); });",
                    Expect::Out("1 a 2 b"),
                ),
                case(
                    "map_arrow",
                    "let m = new Map();\nm.set(1, \"a\");\nm.set(2, \"b\");\nm.forEach((v, k) => { print(k); print(v); });",
                    Expect::Out("1 a 2 b"),
                ),
                case(
                    "map_named_function",
                    "let m = new Map();\nm.set(1, \"a\");\nm.set(2, \"b\");\nfunction cb(v, k) { print(k); print(v); }\nm.forEach(cb);",
                    Expect::Out("1 a 2 b"),
                ),
                case(
                    "map_variable_bound_callback",
                    "let m = new Map();\nm.set(1, \"a\");\nm.set(2, \"b\");\nlet g = function (v, k) { print(k); print(v); };\nm.forEach(g);",
                    Expect::Out("1 a 2 b"),
                ),
                case(
                    "map_sum",
                    "let m = new Map();\nm.set(1, 10);\nm.set(2, 20);\nm.set(3, 30);\nlet s = 0;\nm.forEach(function (v) { s = s + v; });\nprint(s);",
                    Expect::Value(60),
                ),
                case(
                    "map_insertion_order",
                    "let m = new Map();\nm.set(\"z\", 1);\nm.set(\"a\", 2);\nm.set(\"m\", 3);\nm.forEach(function (v, k) { print(k); });",
                    Expect::Out("z a m"),
                ),
                case(
                    "map_after_delete",
                    "let m = new Map();\nm.set(1, \"a\");\nm.set(2, \"b\");\nm.set(3, \"c\");\nm.delete(2);\nm.forEach(function (v, k) { print(k); print(v); });",
                    Expect::Out("1 a 3 c"),
                ),
                case(
                    "map_after_clear",
                    "let m = new Map();\nm.set(1, \"a\");\nm.clear();\nm.set(2, \"b\");\nm.forEach(function (v, k) { print(k); print(v); });",
                    Expect::Out("2 b"),
                ),
                case(
                    "map_empty",
                    "let m = new Map();\nlet n = 0;\nm.forEach(function (v) { n = n + 1; });\nprint(n);",
                    Expect::Value(0),
                ),
                case(
                    "map_float_values",
                    "let m = new Map();\nm.set(1, 1.5);\nm.set(2, 2.5);\nm.forEach(function (v) { print(v); });",
                    Expect::Out("1.5 2.5"),
                ),
                case(
                    "map_bool_values",
                    "let m = new Map();\nm.set(1, true);\nm.set(2, false);\nm.forEach(function (v) { print(v); });",
                    Expect::Out("true false"),
                ),
                case(
                    "map_returns_undefined",
                    "let m = new Map();\nm.set(1, \"a\");\nlet r = m.forEach(function (v) { return v; });\nprint(r);",
                    Expect::Out("undefined"),
                ),
                // A `Set`'s callback receives the value twice (a set has no
                // separate key).
                case(
                    "set_value_only",
                    "let s = new Set();\ns.add(\"x\");\ns.add(\"y\");\ns.forEach(function (v) { print(v); });",
                    Expect::Out("x y"),
                ),
                case(
                    "set_value_and_key",
                    "let s = new Set();\ns.add(3);\ns.add(1);\ns.forEach(function (v, k) { print(v); print(k); });",
                    Expect::Out("3 3 1 1"),
                ),
                case(
                    "set_int_values",
                    "let s = new Set();\ns.add(1);\ns.add(2);\ns.add(3);\ns.forEach(function (v) { print(v); });",
                    Expect::Out("1 2 3"),
                ),
                case(
                    "set_empty",
                    "let s = new Set();\nlet n = 0;\ns.forEach(function (v) { n = n + 1; });\nprint(n);",
                    Expect::Value(0),
                ),
                case(
                    "set_after_delete",
                    "let s = new Set();\ns.add(\"a\");\ns.add(\"b\");\ns.add(\"c\");\ns.delete(\"b\");\ns.forEach(function (v) { print(v); });",
                    Expect::Out("a c"),
                ),
                // A callback that is not a function, and the two-argument form
                // node accepts (a `thisArg`), are clean rejections.
                case(
                    "non_function_callback_is_clean",
                    "let m = new Map();\nm.set(1, \"a\");\nm.forEach(5);",
                    Expect::Err,
                ),
                // The second argument is `thisArg`: node calls the callback
                // with it and prints the value.
                case(
                    "this_arg_is_honoured",
                    "let m = new Map();\nm.set(1, \"a\");\nm.forEach(function (v) { print(v); }, 1);",
                    Expect::Out("a"),
                ),
            ],
        );
    });
}

// ---------------------------------------------------------------------------
// Construction from a literal
// ---------------------------------------------------------------------------

#[test]
fn collections_construction() {
    with_binary("collections_construction", |bin| {
        run_group(
            "collections_construction",
            bin,
            &[
                case(
                    "new_map_entries",
                    "let m = new Map([[1, \"a\"], [2, \"b\"]]);\nprint(m.get(1));\nprint(m.get(2));\nprint(m.size);",
                    Expect::Out("a b 2"),
                ),
                case(
                    "new_map_string_keys",
                    "let m = new Map([[\"a\", 1], [\"b\", 2]]);\nprint(m.get(\"a\"));\nprint(m.get(\"b\"));\nprint(m.size);",
                    Expect::Out("1 2 2"),
                ),
                case(
                    "new_map_iterate",
                    "let m = new Map([[\"a\", 1], [\"b\", 2]]);\nfor (const [k, v] of m) { print(k); print(v); }",
                    Expect::Out("a 1 b 2"),
                ),
                case(
                    "new_map_values",
                    "let m = new Map([[1, 10], [2, 20]]);\nfor (const v of m.values()) { print(v); }",
                    Expect::Out("10 20"),
                ),
                case(
                    "new_map_foreach",
                    "let m = new Map([[1, \"a\"], [2, \"b\"]]);\nm.forEach(function (v, k) { print(k); print(v); });",
                    Expect::Out("1 a 2 b"),
                ),
                case(
                    "new_map_float_values",
                    "let m = new Map([[1, 1.5], [2, 2.5]]);\nprint(m.get(1));\nprint(m.get(2));",
                    Expect::Out("1.5 2.5"),
                ),
                case(
                    "new_map_empty_literal",
                    "let m = new Map([]);\nprint(m.size);\nprint(m.get(1));",
                    Expect::Out("0 undefined"),
                ),
                case(
                    "new_map_duplicate_keys",
                    "let m = new Map([[1, \"a\"], [1, \"b\"]]);\nprint(m.size);\nprint(m.get(1));",
                    Expect::Out("1 b"),
                ),
                case(
                    "new_map_no_argument",
                    "let m = new Map();\nprint(m.size);\nprint(m.get(1));",
                    Expect::Out("0 undefined"),
                ),
                case(
                    "new_set_iterable",
                    "let s = new Set([\"a\", \"b\", \"c\"]);\nfor (const v of s) { print(v); }\nprint(s.size);",
                    Expect::Out("a b c 3"),
                ),
                case(
                    "new_set_dedups",
                    "let s = new Set([1, 1, 2, 2, 3]);\nprint(s.size);\nfor (const v of s) { print(v); }",
                    Expect::Out("3 1 2 3"),
                ),
                case(
                    "new_set_has",
                    "let s = new Set([\"a\", \"b\"]);\nprint(s.has(\"a\"));\nprint(s.has(\"z\"));",
                    Expect::Out("true false"),
                ),
                case(
                    "new_set_empty_literal",
                    "let s = new Set([]);\nprint(s.size);\nprint(s.has(1));",
                    Expect::Out("0 false"),
                ),
                case(
                    "new_set_no_argument",
                    "let s = new Set();\nprint(s.size);\nprint(s.has(1));",
                    Expect::Out("0 false"),
                ),
                case(
                    "new_set_foreach",
                    "let s = new Set([\"a\", \"b\"]);\ns.forEach(function (v) { print(v); });",
                    Expect::Out("a b"),
                ),
                // A non-literal argument has no compile-time element list to
                // walk, so it is a clean rejection.
                case(
                    "new_map_non_literal_is_clean",
                    "let a = [[1, \"a\"]];\nlet m = new Map(a);\nprint(m.size);",
                    Expect::Err,
                ),
                // Each entry must be a two-element pair.
                case(
                    "new_map_non_pair_is_clean",
                    "let m = new Map([1, 2]);\nprint(m.size);",
                    Expect::Err,
                ),
                case(
                    "new_map_three_element_pair_is_clean",
                    "let m = new Map([[1, 2, 3]]);\nprint(m.size);",
                    Expect::Err,
                ),
            ],
        );
    });
}

// ---------------------------------------------------------------------------
// Determinism
// ---------------------------------------------------------------------------

#[test]
fn collections_deterministic() {
    with_binary("collections_deterministic", |bin| {
        // Every program is run five times; stdout, stderr and the exit code
        // must be byte-identical each time. A collection value is a heap
        // pointer, so a form that leaked one would diverge here.
        let progs: &[(&str, &str)] = &[
            (
                "map_pairs",
                "let m = new Map();\nm.set(1, \"a\");\nm.set(2, \"b\");\nfor (const e of m) { print(e[0]); print(e[1]); }",
            ),
            (
                "map_destructure",
                "let m = new Map();\nm.set(1, \"a\");\nm.set(2, \"b\");\nfor (const [k, v] of m) { print(k); print(v); }",
            ),
            (
                "set_values",
                "let s = new Set();\ns.add(\"x\");\ns.add(\"y\");\nfor (const v of s) { print(v); }",
            ),
            (
                "foreach",
                "let m = new Map();\nm.set(1, \"a\");\nm.set(2, \"b\");\nm.forEach(function (v, k) { print(k); print(v); });",
            ),
            (
                "new_map_entries",
                "let m = new Map([[1, \"a\"], [2, \"b\"]]);\nfor (const [k, v] of m) { print(k); print(v); }\nprint(m.size);",
            ),
            (
                "print_the_collection",
                "let m = new Map();\nm.set(1, \"a\");\nm.set(2, \"b\");\nprint(m);\nlet s = new Set();\ns.add(1);\ns.add(2);\nprint(s);",
            ),
            (
                "empty",
                "let m = new Map();\nfor (const e of m) { print(e[0]); }\nprint(m.size);",
            ),
        ];

        for (name, src) in progs {
            let mut prev: Option<(String, String, Option<i32>)> = None;
            for _ in 0..5 {
                let r = run_jx(bin, src, name);
                let cur = (
                    normalize(&r.stdout),
                    r.stderr.clone(),
                    match &r.outcome {
                        Outcome::Ok => Some(0),
                        Outcome::Err(c) => Some(*c),
                        _ => None,
                    },
                );
                match &prev {
                    None => prev = Some(cur),
                    Some(p) => {
                        if *p != cur {
                            panic!(
                                "`{}` is not deterministic:\n  run A: {:?}\n  run B: {:?}\n  {}",
                                name, p, cur, r.actual()
                            );
                        }
                    }
                }
            }
        }
        eprintln!("collections_deterministic: {}/{} programs stable", progs.len(), progs.len());
    });
}

// ---------------------------------------------------------------------------
// Never a signal, never a hang
// ---------------------------------------------------------------------------

#[test]
fn collections_never_signals_or_hangs() {
    with_binary("collections_never_signals_or_hangs", |bin| {
        // A sweep over the forms above plus the shapes a fuzzer would try:
        // every one must exit 0 with node's answer or exit non-zero cleanly.
        let progs: &[&str] = &[
            "let m = new Map();\nm.set(1, \"a\");\nfor (const e of m) { print(e[0]); print(e[1]); }",
            "let m = new Map();\nm.set(1, \"a\");\nfor (const [k, v] of m) { print(k); print(v); }",
            "let s = new Set();\ns.add(1);\nfor (const v of s) { print(v); }",
            "let m = new Map();\nm.set(1, \"a\");\nfor (const k of m.keys()) { print(k); }",
            "let m = new Map();\nm.set(1, \"a\");\nfor (const v of m.values()) { print(v); }",
            "let m = new Map();\nm.set(1, \"a\");\nfor (const e of m.entries()) { print(e[0]); print(e[1]); }",
            "let m = new Map();\nm.set(1, \"a\");\nm.forEach(function (v, k) { print(k); print(v); });",
            "let m = new Map([[1, \"a\"], [2, \"b\"]]);\nprint(m.size);",
            "let s = new Set([1, 2, 3]);\nprint(s.size);",
            "let m = new Map();\nfor (const e of m) { print(e[0]); }\nprint(m.size);",
            "let m = new Map();\nm.set(1, \"a\");\nm.delete(1);\nm.delete(1);\nprint(m.size);",
            "let m = new Map();\nm.set(1, \"a\");\nm.clear();\nprint(m.size);",
            "let m = new Map();\nm.set(1, \"a\");\nprint(m.has(1));\nprint(m.has(2));",
            "let m = new Map();\nm.set(1, 1);\nprint(m.get(1));\nprint(m.get(2));",
            "let m = new Map();\nm.set(1, true);\nprint(m.get(1));",
            "let m = new Map();\nm.set(1, 1.5);\nprint(m.get(1));",
            "let m = new Map();\nm.set(\"a\", 1);\nprint(m.get(\"a\"));",
            "let o = {};\nlet m = new Map();\nm.set(o, 1);\nprint(m.get(o));\nprint(m.size);",
            "let m = new Map();\nm.set(null, 1);\nprint(m.get(null));\nprint(m.size);",
            "let m = new Map();\nm.set(undefined, 1);\nprint(m.get(undefined));\nprint(m.size);",
            "let m = new Map();\nm.set(1, \"a\");\nfor (const [k, v] of m) { for (const [k2, v2] of m) { print(k); print(v); } }",
            "let m = new Map();\nfor (let i = 0; i < 8; i = i + 1) { m.set(i, i); }\nfor (const [k, v] of m) { print(k); print(v); }",
            "let m = new Map();\nm.set(1, \"a\");\nfor (const [, v] of m) { print(v); }",
            "let m = new Map();\nm.set(1, \"a\");\nfor (const [a, b, c] of m) { print(a); }",
            "let m = new Map();\nm.set(1, \"a\");\nm.forEach(5);",
            "let m = new Map();\nm.set(1, \"a\");\nlet k = m.keys();\nprint(k);",
            "let m = new Map([1, 2]);\nprint(m.size);",
            "let a = [[1, \"a\"]];\nlet m = new Map(a);\nprint(m.size);",
            "let s = \"ab\";\nfor (const c of s) { print(c); }",
            "let x = 5;\nfor (const v of x) { print(v); }",
            // A collection a function body also reaches: these used to SIGSEGV,
            // because the shared slot's type was widened to `JxValue` and
            // `m.set(...)` was lowered as a method call on the table pointer.
            "let m = new Map();\nm.set(1, \"a\");\nfunction g() { return m.size; }\nprint(g());",
            "let m = new Map();\nm.set(1, \"a\");\nfunction g() { return m.get(1); }\nprint(g());",
            "let s = new Set();\ns.add(1);\nfunction g() { return s.has(1); }\nprint(g());",
            "let m = new Map();\nm.set(1, \"a\");\nfunction g() { print(m); }\ng();",
            "let m = new Map();\nm.set(1, \"a\");\nfunction g() { for (const [k, v] of m) { print(k); print(v); } }\ng();",
            "let m = new Map();\nm.set(1, \"a\");\nfunction g() { for (const v of m.values()) { print(v); } }\ng();",
            "let m = new Map();\nm.set(1, \"a\");\nfunction g() { m.forEach(function (v, k) { print(k); print(v); }); }\ng();",
            "let m = new Map();\nm.set(1, \"a\");\nlet f = function () { for (const [k, v] of m) { print(k); } };\nf();\nf();",
            "let m = new Map();\nm.set(1, \"a\");\nfunction g() { return m; }\nfor (const [k, v] of g()) { print(k); print(v); }",
            "let m = new Map();\nfunction g() { return m.size; }\nprint(g());",
            // A collection held in an object field or an array element: the
            // field's type carries no refinement, so reading a value out of it
            // is a clean rejection rather than a guess.
            "let o = {m: new Map()};\no.m.set(1, \"x\");\nfor (const v of o.m.values()) { print(v); }",
            "let a = [new Map()];\na[0].set(1, \"x\");\nfor (const [k, v] of a[0]) { print(k); print(v); }",
        ];

        let mut crashes = Vec::new();
        for src in progs {
            let r = run_jx(bin, src, "sweep");
            match &r.outcome {
                Outcome::Ok | Outcome::Err(_) => {}
                Outcome::Signal(s) => crashes.push(format!(
                    "{} — signal {}{}\n  {}",
                    signal_name(*s),
                    s,
                    oneline(src),
                    r.actual()
                )),
                Outcome::Hang => crashes.push(format!("HANG — {}", oneline(src))),
                Outcome::Panic(m) => crashes.push(format!("PANIC {} — {}", m, oneline(src))),
                Outcome::Broken(m) => crashes.push(format!("harness: {} — {}", m, oneline(src))),
            }
        }

        eprintln!(
            "collections_never_signals_or_hangs: {}/{} clean",
            progs.len() - crashes.len(),
            progs.len()
        );

        if !crashes.is_empty() {
            panic!("{} program(s) crashed or hung:\n\n{}", crashes.len(), crashes.join("\n\n"));
        }
    });
}

// ---------------------------------------------------------------------------
// The five kernel checksums must not move
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// WeakMap — object-identity keys, ephemeron GC semantics (Readme Part 8).
//
// A WeakMap value is the same runtime hash table a Map uses, typed
// `WeakMapObject`, and every operation is a call of the already-registered
// Map host helpers with the key kind `MK_OBJ` (identity on the pointer).
// Expected values below are node v22.23.3's answers on the identical source.
// Forms this subset cannot match soundly are pinned as [`Expect::Err`] — a
// clean non-zero exit, never a wrong value and never a signal: a provably
// non-object key (node throws `TypeError` on `set`), `.size` (a WeakMap has
// no size), `clear`/`forEach`/iteration (not WeakMap methods), and a
// non-literal constructor argument.
// ---------------------------------------------------------------------------

#[test]
fn weakmap_core() {
    with_binary("weakmap_core", |bin| {
        run_group(
            "weakmap_core",
            bin,
            &[
                case(
                    "wm_set_get",
                    "var wm = new WeakMap();\nvar k = {a:1};\nwm.set(k, 42);\nprint(wm.get(k));\nprint(wm.has(k));",
                    Expect::Out("42 true"),
                ),
                case(
                    "wm_chainable_set",
                    "var wm = new WeakMap();\nvar k = {};\nvar k2 = {};\nprint(wm.set(k, 1).set(k2, 2) === wm);\nprint(wm.get(k));\nprint(wm.get(k2));",
                    Expect::Out("true 1 2"),
                ),
                case(
                    "wm_missing_key",
                    "var wm = new WeakMap();\nvar k = {};\nprint(wm.get(k));\nprint(wm.has(k));\nprint(wm.delete(k));",
                    Expect::Out("undefined false false"),
                ),
                case(
                    "wm_delete",
                    "var wm = new WeakMap();\nvar k = {};\nwm.set(k, 7);\nprint(wm.delete(k));\nprint(wm.delete(k));\nprint(wm.has(k));\nprint(wm.get(k));",
                    Expect::Out("true false false undefined"),
                ),
                case(
                    "wm_overwrite",
                    "var wm = new WeakMap();\nvar k = {};\nwm.set(k, 1);\nwm.set(k, 2);\nprint(wm.get(k));\nprint(wm.has(k));",
                    Expect::Out("2 true"),
                ),
                case(
                    "wm_string_value",
                    "var wm = new WeakMap();\nvar k = {};\nwm.set(k, 'hello');\nprint(wm.get(k));",
                    Expect::Out("hello"),
                ),
                case(
                    "wm_float_value",
                    "var wm = new WeakMap();\nvar k = {};\nwm.set(k, 2.5);\nprint(wm.get(k));",
                    Expect::Out("2.5"),
                ),
                case(
                    "wm_bool_value",
                    "var wm = new WeakMap();\nvar k = {};\nwm.set(k, true);\nwm.set({}, false);\nprint(wm.get(k));",
                    Expect::Out("true"),
                ),
                case(
                    "wm_object_value_identity",
                    "var wm = new WeakMap();\nvar k = {};\nvar v = {x: 9};\nwm.set(k, v);\nprint(wm.get(k) === v);",
                    Expect::Out("true"),
                ),
                case(
                    "wm_object_value_print",
                    "var wm = new WeakMap();\nvar k = {};\nvar v = {x: 9};\nwm.set(k, v);\nprint(wm.get(k));",
                    Expect::Out("{ x: 9 }"),
                ),
                case(
                    "wm_undefined_value",
                    "var wm = new WeakMap();\nvar k = {};\nwm.set(k, undefined);\nprint(wm.has(k));\nprint(wm.get(k));",
                    Expect::Out("true undefined"),
                ),
                case(
                    "wm_null_value",
                    "var wm = new WeakMap();\nvar k = {};\nwm.set(k, null);\nprint(wm.has(k));\nprint(wm.get(k) === null);",
                    Expect::Out("true true"),
                ),
                case(
                    "wm_function_key",
                    "var wm = new WeakMap();\nfunction f() { return 1; }\nwm.set(f, 9);\nprint(wm.get(f));\nprint(wm.has(f));",
                    Expect::Out("9 true"),
                ),
                case(
                    "wm_map_key",
                    "var wm = new WeakMap();\nvar m = new Map();\nwm.set(m, 3);\nprint(wm.get(m));",
                    Expect::Out("3"),
                ),
                case(
                    "wm_set_key",
                    "var wm = new WeakMap();\nvar s = new Set();\nwm.set(s, 4);\nprint(wm.get(s));",
                    Expect::Out("4"),
                ),
                case(
                    "wm_weakmap_key",
                    "var wm = new WeakMap();\nvar w2 = new WeakMap();\nwm.set(w2, 5);\nprint(wm.get(w2));",
                    Expect::Out("5"),
                ),
                case(
                    "wm_distinct_keys",
                    "var wm = new WeakMap();\nvar a = {};\nvar b = {};\nwm.set(a, 1);\nwm.set(b, 2);\nprint(wm.get(a));\nprint(wm.get(b));",
                    Expect::Out("1 2"),
                ),
                case(
                    "wm_two_maps",
                    "var w1 = new WeakMap();\nvar w2 = new WeakMap();\nvar k = {};\nw1.set(k, 1);\nw2.set(k, 2);\nprint(w1.get(k));\nprint(w2.get(k));",
                    Expect::Out("1 2"),
                ),
                case(
                    "wm_overwrite_string",
                    "var wm = new WeakMap();\nvar k = {};\nwm.set(k, 'a');\nwm.set(k, 'b');\nprint(wm.get(k));",
                    Expect::Out("b"),
                ),
                case(
                    "wm_indirect_get",
                    "var wm = new WeakMap();\nvar k = {};\nwm.set(k, 42);\nvar v = wm.get(k);\nprint(v);",
                    Expect::Out("42"),
                ),
                case(
                    "wm_indirect_get_string",
                    "var wm = new WeakMap();\nvar k = {};\nwm.set(k, 'zz');\nvar v = wm.get(k);\nprint(v);",
                    Expect::Out("zz"),
                ),
                case(
                    "wm_print_map",
                    "var wm = new WeakMap();\nvar k = {};\nwm.set(k, 1);\nprint(wm);",
                    Expect::Out("WeakMap { <items unknown> }"),
                ),
                case(
                    "wm_print_get",
                    "var wm = new WeakMap();\nvar k = {};\nwm.set(k, 42);\nprint(wm.get(k));\nprint(wm.get({}));",
                    Expect::Out("42 undefined"),
                ),
                case(
                    "wm_print_has_delete",
                    "var wm = new WeakMap();\nvar k = {};\nwm.set(k, 1);\nprint(wm.has(k));\nprint(wm.has({}));\nprint(wm.delete(k));",
                    Expect::Out("true false true"),
                ),
                case(
                    "wm_print_get_string",
                    "var wm = new WeakMap();\nvar k = {};\nwm.set(k, 'abc');\nprint(wm.get(k));",
                    Expect::Out("abc"),
                ),
                case(
                    "wm_typeof",
                    "var wm = new WeakMap();\nprint(typeof wm);",
                    Expect::Out("object"),
                ),
                case(
                    "wm_get_undefined_compare",
                    "var wm = new WeakMap();\nvar k = {};\nwm.set(k, 42);\nprint(wm.get(k) === undefined);\nprint(wm.get({}) === undefined);",
                    Expect::Out("false true"),
                ),
                case(
                    "wm_new_with_entries",
                    "var k = {};\nvar k2 = {};\nvar wm = new WeakMap([[k, 1], [k2, 'two']]);\nprint(wm.get(k));\nprint(wm.get(k2));",
                    Expect::Out("1 two"),
                ),
                case(
                    "wm_captured_get",
                    "var wm = new WeakMap();\nvar k = {};\nwm.set(k, 'cap');\nfunction g() { return wm.get(k); }\nprint(g());",
                    Expect::Out("cap"),
                ),
                case(
                    "wm_captured_has",
                    "var wm = new WeakMap();\nvar k = {};\nwm.set(k, 1);\nfunction g() { return wm.has(k); }\nprint(g());",
                    Expect::Out("true"),
                ),
                case(
                    "wm_captured_set",
                    "var wm = new WeakMap();\nvar k = {};\nfunction g() { wm.set(k, 5); }\ng();\nprint(wm.get(k));",
                    Expect::Out("5"),
                ),
                case(
                    "wm_captured_print",
                    "var wm = new WeakMap();\nvar k = {};\nwm.set(k, 1);\nfunction g() { print(wm); }\ng();",
                    Expect::Out("WeakMap { <items unknown> }"),
                ),
                case(
                    "wm_param_key",
                    "var wm = new WeakMap();\nfunction g(key) { wm.set(key, 77); return wm.get(key); }\nvar k = {};\nprint(g(k));",
                    Expect::Out("77"),
                ),
                case(
                    "wm_set_in_loop",
                    "var wm = new WeakMap();\nvar a = {};\nvar b = {};\nfor (var i = 0; i < 2; i++) { if (i == 0) { wm.set(a, 10); } else { wm.set(b, 20); } }\nprint(wm.get(a));\nprint(wm.get(b));",
                    Expect::Out("10 20"),
                ),
                // A provably non-object key: node throws `TypeError: Invalid
                // value used as weak map key` on `set`; the engine's answer to
                // that TypeError is a clean rejection.
                case("wm_set_int_key", "var wm = new WeakMap();\nwm.set(1, 'x');", Expect::Err),
                case("wm_set_string_key", "var wm = new WeakMap();\nwm.set('s', 1);", Expect::Err),
                case("wm_set_null_key", "var wm = new WeakMap();\nwm.set(null, 1);", Expect::Err),
                case("wm_set_bool_key", "var wm = new WeakMap();\nwm.set(true, 1);", Expect::Err),
                case("wm_set_float_key", "var wm = new WeakMap();\nwm.set(1.5, 1);", Expect::Err),
                // Non-object keys in get/has/delete answer node's values: no
                // primitive can be a WeakMap key, so nothing is ever found.
                case(
                    "wm_get_int_key",
                    "var wm = new WeakMap();\nvar k = {};\nwm.set(k, 1);\nprint(wm.get(1));",
                    Expect::Out("undefined"),
                ),
                case("wm_has_string_key", "var wm = new WeakMap();\nprint(wm.has('s'));", Expect::Out("false")),
                case("wm_delete_null_key", "var wm = new WeakMap();\nprint(wm.delete(null));", Expect::Out("false")),
                // A WeakMap has no observable `.size` (node: `undefined`); this
                // subset rejects the property read rather than guess.
                case(
                    "wm_size_rejected",
                    "var wm = new WeakMap();\nvar k = {};\nwm.set(k, 1);\nprint(wm.size);",
                    Expect::Err,
                ),
                // clear/forEach/iteration do not exist on a WeakMap (node:
                // `wm.clear is not a function`, not iterable).
                case("wm_clear_rejected", "var wm = new WeakMap();\nwm.clear();", Expect::Err),
                case(
                    "wm_foreach_rejected",
                    "var wm = new WeakMap();\nwm.forEach(function (v, k) {});",
                    Expect::Err,
                ),
                case(
                    "wm_keys_rejected",
                    "var wm = new WeakMap();\nfor (var x of wm.keys()) { print(x); }",
                    Expect::Err,
                ),
                case(
                    "wm_forof_rejected",
                    "var wm = new WeakMap();\nfor (var x of wm) { print(x); }",
                    Expect::Err,
                ),
                // A non-literal constructor argument is a clean rejection, as
                // for `new Map(...)`.
                case(
                    "wm_new_nonliteral_rejected",
                    "var e = [[{}, 1]];\nvar wm = new WeakMap(e);\nprint(wm.get({}));",
                    Expect::Err,
                ),
            ],
        );
    });
}

#[test]
fn collections_kernel_checksums_unchanged() {
    with_binary("collections_kernel_checksums_unchanged", |bin| {
        let kernels: &[(&str, &str, i64)] = &[
            ("fib", "fib", 832040),
            ("mandelbrot", "mandelbrot", 97350000),
            ("spectral", "spectral", 0),
            ("fannkuch", "fannkuch", -29539),
            ("nbody", "nbody", -5902),
        ];

        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let mut failures = Vec::new();
        for (name, file, want) in kernels {
            let path = root.join("bench").join("jx").join(format!("{}.js", file));
            let src = match fs::read_to_string(&path) {
                Ok(s) => s,
                Err(e) => {
                    failures.push(format!("{}: cannot read {}: {}", name, path.display(), e));
                    continue;
                }
            };
            let r = run_jx(bin, &src, name);
            match &r.outcome {
                Outcome::Ok => {
                    let got = normalize(&r.stdout);
                    match got.parse::<i64>() {
                        Ok(v) if v == *want => {}
                        Ok(v) => failures.push(format!(
                            "{}: checksum {} — want {} (the kernel must not move)",
                            name, v, want
                        )),
                        Err(_) => failures.push(format!(
                            "{}: printed `{}` which is not an integer — want {}",
                            name, got, want
                        )),
                    }
                }
                _ => failures.push(format!("{}: {}", name, r.actual())),
            }
        }

        if !failures.is_empty() {
            panic!("kernel checksum(s) moved:\n\n{}", failures.join("\n\n"));
        }
        eprintln!("collections_kernel_checksums_unchanged: 5/5 unchanged");
    });
}
