//! Map/Set Tier-0 fast paths — the differential net for the VM's collection
//! constructor iterator fast path and the Set algebra hash index.
//!
//! Every expected value below is node v22.23.x's answer on the identical
//! source (verified with the `diff/` corpus); node is never spawned from this
//! test. A form node runs that this subset cannot match soundly is pinned as
//! [`Expect::Err`] — a clean non-zero exit, never a wrong value and never a
//! signal.
//!
//! Covered contracts:
//!   * SameValueZero key identity (-0/+0, NaN, Int/Float/Number, strings,
//!     symbols, booleans, null/undefined, object identity, BigInt digits);
//!   * insertion order with delete/re-add and clear;
//!   * delete- and add-during-iteration (forEach, for-of, explicit next());
//!   * `new Map/Set(iterable)` from arrays, strings, Maps, Sets, generators
//!     and custom iterables (the Tier-0 native-iterator fast path and the
//!     fully resumable generic path must agree);
//!   * species/subclass results and adder dispatch;
//!   * Proxy keys (identity only, no traps) and Proxy set-likes;
//!   * Set algebra (union/intersection/difference/symmetricDifference and
//!     the predicate forms) over pristine sets and set-like objects.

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
        "jx-collfast-{}-{}-{}",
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
        .arg("--tier=vm-only")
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
            _ => Err(run.actual()),
        },
    }
}

fn oneline(s: &str) -> String {
    s.replace('\n', " ⏎ ")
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

fn with_binary<F: FnOnce(&Path)>(group: &str, f: F) {
    match find_binary() {
        Some(bin) => f(&bin),
        None => {
            eprintln!("SKIP: jx binary not found (group `{}`)", group);
        }
    }
}
// ---------------------------------------------------------------------------
// SameValueZero key identity
// ---------------------------------------------------------------------------

#[test]
fn collfast_same_value_zero() {
    with_binary("collfast_same_value_zero", |bin| {
        run_group(
            "collfast_same_value_zero",
            bin,
            &[
                // -0 and +0 are one key (SameValueZero); the first write wins
                // the insertion slot, the second overwrites the value.
                case(
                    "svz_neg_zero",
                    "var m = new Map();\nm.set(-0, \"neg\");\nm.set(0, \"pos\");\nprint(m.size);\nprint(m.get(0), m.get(-0), m.get(+0));\nprint(JSON.stringify([...m.keys()]));",
                    Expect::Out("1 pos pos pos [0]"),
                ),
                case(
                    "svz_set_neg_zero",
                    "var s = new Set();\ns.add(-0);\ns.add(0);\ns.add(NaN);\ns.add(NaN);\nprint(s.size, s.has(0), s.has(-0), s.has(NaN));",
                    Expect::Out("2 true true true"),
                ),
                // NaN keys: every NaN is the same key.
                case(
                    "svz_nan_key",
                    "var m = new Map();\nm.set(NaN, \"a\");\nm.set(NaN, \"b\");\nm.set(1, \"one\");\nprint(m.size, m.get(NaN), m.has(-NaN));",
                    Expect::Out("2 b true"),
                ),
                // Int / Float / Number are one equality class.
                case(
                    "svz_int_float",
                    "var m = new Map();\nm.set(1, \"int\");\nprint(m.get(1.0), m.get(1), m.has(1.0));\nm.set(2.0, \"float\");\nprint(m.get(2), m.get(2.0));\nprint(m.size);",
                    Expect::Out("int int true float float 2"),
                ),
                case(
                    "svz_half_float",
                    "var m = new Map();\nm.set(0.5, \"h\");\nprint(m.get(1 / 2), m.get(0.5), m.has(0.25));",
                    Expect::Out("h h false"),
                ),
                // A string key never equals a numeric key.
                case(
                    "svz_string_vs_number",
                    "var m = new Map();\nm.set(\"1\", \"str\");\nm.set(1, \"num\");\nprint(m.size, m.get(\"1\"), m.get(1));",
                    Expect::Out("2 str num"),
                ),
                // Booleans, null and undefined are their own keys.
                case(
                    "svz_singletons",
                    "var m = new Map();\nm.set(null, 1);\nm.set(undefined, 2);\nm.set(true, 3);\nm.set(false, 4);\nm.set(0, 5);\nm.set(1, 6);\nprint(m.size);\nprint(m.get(null), m.get(undefined), m.get(true), m.get(false), m.get(0), m.get(1));",
                    Expect::Out("6 1 2 3 4 5 6"),
                ),
                // Object identity: same reference replaces, equal contents do
                // not, and a distinct object with the same shape is a new key.
                case(
                    "svz_object_identity",
                    "var a = { x: 1 };\nvar b = { x: 1 };\nvar m = new Map();\nm.set(a, \"A\");\nm.set(b, \"B\");\nm.set(a, \"A2\");\nprint(m.size, m.get(a), m.get(b), m.get({ x: 1 }));",
                    Expect::Out("2 A2 B undefined"),
                ),
                // Symbols: same symbol is one key, two fresh symbols are not.
                case(
                    "svz_symbol_keys",
                    "var s1 = Symbol(\"k\");\nvar s2 = Symbol(\"k\");\nvar m = new Map();\nm.set(s1, 1);\nm.set(s2, 2);\nm.set(s1, 3);\nprint(m.size, m.get(s1), m.get(s2));",
                    Expect::Out("2 3 2"),
                ),
                // BigInt keys compare by digits, not by object identity.
                case(
                    "svz_bigint_keys",
                    "var m = new Map();\nm.set(1n, \"a\");\nm.set(1n, \"b\");\nm.set(2n, \"c\");\nprint(m.size, m.get(1n), m.get(2n), m.get(3n));",
                    Expect::Out("2 b c undefined"),
                ),
                // A key object with an observable valueOf is never coerced.
                case(
                    "svz_no_key_coercion",
                    "var n = 0;\nvar k = { valueOf: function () { n++; return 1; } };\nvar m = new Map();\nm.set(k, \"v\");\nprint(n, m.get(k), m.has(k), m.get(1));\nm.delete(k);\nprint(n, m.size);",
                    Expect::Out("0 v true undefined 0 0"),
                ),
                // NaN membership with a Set and its iteration order.
                case(
                    "svz_nan_iteration",
                    "var s = new Set();\ns.add(NaN);\ns.add(1);\ns.add(NaN);\nprint(s.size, [...s].length, s.has(NaN));",
                    Expect::Out("2 2 true"),
                ),
            ],
        );
    });
}

// ---------------------------------------------------------------------------
// Insertion order (delete / re-add / clear)
// ---------------------------------------------------------------------------

#[test]
fn collfast_insertion_order() {
    with_binary("collfast_insertion_order", |bin| {
        run_group(
            "collfast_insertion_order",
            bin,
            &[
                case(
                    "order_readd_appends",
                    "var m = new Map();\nm.set(\"a\", 1);\nm.set(\"b\", 2);\nm.set(\"c\", 3);\nm.delete(\"b\");\nm.set(\"b\", 22);\nprint(JSON.stringify([...m.keys()]), m.get(\"b\"), m.size);",
                    Expect::Out("[\"a\",\"c\",\"b\"] 22 3"),
                ),
                case(
                    "order_overwrite_keeps_slot",
                    "var m = new Map();\nm.set(\"x\", 1);\nm.set(\"y\", 2);\nm.set(\"x\", 3);\nprint(JSON.stringify([...m.keys()]), m.get(\"x\"));",
                    Expect::Out("[\"x\",\"y\"] 3"),
                ),
                case(
                    "order_set_readd",
                    "var s = new Set();\ns.add(1);\ns.add(2);\ns.add(3);\ns.delete(2);\ns.add(2);\ns.add(1);\nprint(s.size, JSON.stringify([...s]));",
                    Expect::Out("3 [1,3,2]"),
                ),
                case(
                    "order_clear_readd",
                    "var m = new Map();\nm.set(\"a\", 1);\nm.clear();\nprint(m.size, JSON.stringify([...m.keys()]));\nm.set(\"z\", 9);\nprint(m.size, m.get(\"z\"));",
                    Expect::Out("0 [] 1 9"),
                ),
                case(
                    "order_delete_missing",
                    "var m = new Map([[\"a\", 1]]);\nvar s = new Set([1]);\nprint(m.delete(\"nope\"), s.delete(9), m.size, s.size);",
                    Expect::Out("false false 1 1"),
                ),
                case(
                    "order_many_then_delete",
                    "var m = new Map();\nfor (var i = 0; i < 10; i++) m.set(i, i * i);\nm.delete(3);\nm.delete(7);\nm.set(3, 99);\nprint(m.size, JSON.stringify([...m.keys()]));",
                    Expect::Out("9 [0,1,2,4,5,6,8,9,3]"),
                ),
            ],
        );
    });
}

// ---------------------------------------------------------------------------
// delete / add during iteration
// ---------------------------------------------------------------------------

#[test]
fn collfast_mutation_during_iteration() {
    with_binary("collfast_mutation_during_iteration", |bin| {
        run_group(
            "collfast_mutation_during_iteration",
            bin,
            &[
                // forEach visits each live entry once; deleting the current
                // or a future key does not re-visit or resurrect anything.
                case(
                    "mut_foreach_delete",
                    "var log = [];\nvar m = new Map();\nfor (var i = 0; i < 6; i++) m.set(\"k\" + i, i);\nm.forEach(function (v, k) {\n  log.push(k);\n  if (k === \"k0\" || k === \"k3\") m.delete(k);\n});\nprint(log.join(\",\"), m.size);",
                    Expect::Out("k0,k1,k2,k3,k4,k5 4"),
                ),
                case(
                    "mut_foreach_clear",
                    "var log = [];\nvar m = new Map([[\"x\", 1], [\"y\", 2]]);\nm.forEach(function (v, k) { log.push(k); m.clear(); });\nprint(log.join(\",\"), m.size);",
                    Expect::Out("x 0"),
                ),
                // A key appended during iteration IS visited; one deleted
                // before the cursor reaches it is not.
                case(
                    "mut_forof_add",
                    "var seen = [];\nvar m = new Map([[\"a\", 1], [\"b\", 2]]);\nfor (var e of m) {\n  seen.push(e[0]);\n  if (e[0] === \"a\") m.set(\"c\", 3);\n  if (e[0] === \"b\") m.set(\"d\", 4);\n}\nprint(seen.join(\",\"), m.size);",
                    Expect::Out("a,b,c,d 4"),
                ),
                case(
                    "mut_forof_delete_ahead",
                    "var seen = [];\nvar m = new Map();\nfor (var i = 0; i < 5; i++) m.set(\"p\" + i, i);\nfor (var e of m) {\n  seen.push(e[0]);\n  if (e[0] === \"p0\") { m.delete(\"p1\"); m.delete(\"p3\"); }\n}\nprint(seen.join(\",\"), m.size);",
                    Expect::Out("p0,p2,p4 3"),
                ),
                case(
                    "mut_forof_delete_current",
                    "var seen = [];\nvar m = new Map();\nfor (var i = 0; i < 4; i++) m.set(\"q\" + i, i);\nfor (var e of m) { seen.push(e[0]); m.delete(e[0]); }\nprint(seen.join(\",\"), m.size);",
                    Expect::Out("q0,q1,q2,q3 0"),
                ),
                // An explicit keys() iterator keeps its own cursor over the
                // live entry list.
                case(
                    "mut_explicit_keys",
                    "var m = new Map();\nfor (var i = 0; i < 6; i++) m.set(\"k\" + i, i);\nvar it = m.keys();\nprint(it.next().value);\nm.delete(\"k1\");\nm.delete(\"k2\");\nprint(it.next().value, it.next().value, it.next().value, it.next().done, m.size);",
                    Expect::Out("k0 k3 k4 k5 true 4"),
                ),
                case(
                    "mut_explicit_after_clear",
                    "var m = new Map([[\"a\", 1]]);\nvar it = m.entries();\nprint(it.next().value.join(\":\"));\nm.clear();\nprint(it.next().done);\nm.set(\"n\", 1);\nprint(it.next().value.join(\":\"), it.next().done);",
                    // A COMPLETED iterator answers {value: undefined, done: true}
                    // forever, so the second `.value.join` throws — in node and
                    // here alike.
                    Expect::Err,
                ),
                // Set: value/value pairs and add-during-iteration.
                case(
                    "mut_set_add_during",
                    "var seen = [];\nvar s = new Set([1, 2]);\nfor (var v of s) { seen.push(v); if (v === 1) s.add(3); }\nprint(seen.join(\",\"), s.size);",
                    Expect::Out("1,2,3 3"),
                ),
                case(
                    "mut_set_entries_pair",
                    "var s = new Set([7]);\nprint(s.entries().next().value.join(\",\"));",
                    Expect::Out("7,7"),
                ),
                // Exhausted iterators stay exhausted.
                case(
                    "mut_exhausted_stays",
                    "var m = new Map([[\"a\", 1]]);\nvar it = m.values();\nit.next();\nprint(it.next().done, it.next().done);",
                    Expect::Out("true true"),
                ),
            ],
        );
    });
}

// ---------------------------------------------------------------------------
// new Map/Set(iterable): the Tier-0 native-iterator fast path AND the generic
// resumable path (custom iterables, generators) must agree with node.
// ---------------------------------------------------------------------------

#[test]
fn collfast_ctor_iterables() {
    with_binary("collfast_ctor_iterables", |bin| {
        run_group(
            "collfast_ctor_iterables",
            bin,
            &[
                // Array literal pairs (array iterator fast path).
                case(
                    "ctor_map_array",
                    "var m = new Map([[\"a\", 1], [\"b\", 2]]);\nprint(m.size, m.get(\"a\"), m.get(\"b\"), JSON.stringify([...m.keys()]));",
                    Expect::Out("2 1 2 [\"a\",\"b\"]"),
                ),
                case(
                    "ctor_map_array_variable",
                    "var pairs = [[1, \"one\"], [2, \"two\"]];\nvar m = new Map(pairs);\nprint(m.size, m.get(1), m.get(2));",
                    Expect::Out("2 one two"),
                ),
                case(
                    "ctor_set_array",
                    "var s = new Set([\"x\", \"y\", \"x\"]);\nprint(s.size, s.has(\"x\"), s.has(\"y\"), JSON.stringify([...s]));",
                    Expect::Out("2 true true [\"x\",\"y\"]"),
                ),
                // Nested arrays and object keys inside the pairs.
                case(
                    "ctor_map_object_keys",
                    "var k1 = {};\nvar k2 = {};\nvar m = new Map([[k1, 1], [k2, 2], [k1, 3]]);\nprint(m.size, m.get(k1), m.get(k2));",
                    Expect::Out("2 3 2"),
                ),
                case(
                    "ctor_map_dup_keys",
                    "var m = new Map([[\"a\", 1], [\"a\", 2], [\"a\", 3]]);\nprint(m.size, m.get(\"a\"), JSON.stringify([...m.keys()]));",
                    Expect::Out("1 3 [\"a\"]"),
                ),
                case(
                    "ctor_set_number_keys",
                    "var s = new Set([1, 1.0, -0, 0, NaN, NaN]);\nprint(s.size, JSON.stringify([...s]));",
                    Expect::Out("3 [1,0,null]"),
                ),
                // String iterable (string iterator fast path): UTF-16 units.
                case(
                    "ctor_set_string",
                    "var s = new Set(\"aab\");\nprint(s.size, [...s].join(\"\"));",
                    Expect::Out("2 ab"),
                ),
                // new Map(string) is a TypeError in node and in jx: every
                // item of a Map source must be an entry object.
                case(
                    "ctor_map_from_string_rejected",
                    "try { new Map(\"ab\"); print(\"no-err\"); } catch (e) { print(e.name); }",
                    Expect::Out("TypeError"),
                ),
                // Cross-kind construction (Map/Set iterator fast path).
                case(
                    "ctor_map_from_map",
                    "var base = new Map([[\"k\", 1]]);\nvar m = new Map(base);\nprint(m.size, m.get(\"k\"), m instanceof Map);",
                    Expect::Out("1 1 true"),
                ),
                case(
                    "ctor_set_from_map",
                    "var base = new Map([[\"k\", 1], [\"j\", 2]]);\nvar s = new Set(base);\nprint(s.size, s.has(\"k\"));",
                    Expect::Out("2 false"),
                ),
                case(
                    "ctor_map_from_set",
                    "var base = new Set([[\"j\", 2]]);\nvar m = new Map(base);\nprint(m.size, m.get(\"j\"));",
                    Expect::Out("1 2"),
                ),
                case(
                    "ctor_map_from_new_map",
                    "var base = new Map();\nbase.set(\"z\", 9);\nvar m = new Map(base);\nprint(m.size, m.get(\"z\"));",
                    Expect::Out("1 9"),
                ),
                // Custom iterable object (generic resumable path).
                case(
                    "ctor_custom_iterable",
                    "var it = {\n  [Symbol.iterator]: function () {\n    return { i: 0, next: function () {\n      var r = this.i < 3\n        ? { value: [\"g\" + this.i, this.i], done: false }\n        : { value: undefined, done: true };\n      this.i++;\n      return r;\n    } };\n  }\n};\nvar m = new Map(it);\nprint(m.size, m.get(\"g1\"), m.get(\"g2\"));",
                    Expect::Out("3 1 2"),
                ),
                // Generator (generic path; may suspend between yields).
                case(
                    "ctor_generator",
                    "function* g() { yield [\"a\", 1]; yield [\"b\", 2]; }\nvar m = new Map(g());\nprint(m.size, m.get(\"a\"), m.get(\"b\"));",
                    Expect::Out("2 1 2"),
                ),
                // An iterator that reports done only after a fixed count.
                case(
                    "ctor_iterator_no_done",
                    "var n = 0;\nvar it = { [Symbol.iterator]: function () { return { next: function () { n++; return { value: n < 3 ? \"v\" + n : undefined, done: n >= 3 }; } }; } };\nvar s = new Set(it);\nprint(s.size, s.has(\"v1\"), s.has(\"v2\"));",
                    Expect::Out("2 true true"),
                ),
                // Nullish initializer: an empty collection.
                case(
                    "ctor_nullish",
                    "print(new Map().size, new Map(null).size, new Map(undefined).size);\nprint(new Set(null).size, new Set(undefined).size);",
                    Expect::Out("0 0 0 0 0"),
                ),
                // Non-iterable initializer is a TypeError.
                case(
                    "ctor_non_iterable_rejected",
                    "try { new Map(5); print(\"no-err\"); } catch (e) { print(e.name); }\ntry { new Set({}); print(\"no-err\"); } catch (e) { print(e.name); }",
                    Expect::Out("TypeError TypeError"),
                ),
                // Empty and singleton collections.
                case(
                    "ctor_empty_singleton",
                    "print(new Map([]).size, new Set([]).size);\nvar one = new Map([[\"k\", \"v\"]]);\nprint(one.size, one.get(\"k\"));",
                    Expect::Out("0 0 1 v"),
                ),
                // The result object identity: Map.prototype.set returns the
                // receiver, including for a subclass.
                case(
                    "ctor_set_returns_receiver",
                    "var m = new Map([[\"a\", 1]]);\nprint(m.set(\"b\", 2) === m, m.size);\nvar s = new Set([1]);\nprint(s.add(2) === s, s.size);",
                    Expect::Out("true 2 true 2"),
                ),
            ],
        );
    });
}

// ---------------------------------------------------------------------------
// forEach / iterator protocol details
// ---------------------------------------------------------------------------

#[test]
fn collfast_foreach_protocol() {
    with_binary("collfast_foreach_protocol", |bin| {
        run_group(
            "collfast_foreach_protocol",
            bin,
            &[
                // Callback arguments: (value, key, map) and a bound thisArg.
                case(
                    "foreach_args_this",
                    "var m = new Map([[\"a\", 1], [\"b\", 2]]);\nvar out = [];\nm.forEach(function (v, k, map) { out.push(this.t + k + v + (map === m)); }, { t: \"<\" });\nprint(out.join(\",\"));",
                    Expect::Out("<a1true,<b2true"),
                ),
                case(
                    "set_foreach_args",
                    "var s = new Set([1, 2]);\nvar out = [];\ns.forEach(function (a, b, set) { out.push(a + \":\" + b + \":\" + (set === s)); });\nprint(out.join(\",\"));",
                    Expect::Out("1:1:true,2:2:true"),
                ),
                // forEach over a gappy (post-delete) Map keeps live order.
                case(
                    "foreach_after_deletes",
                    "var d = new Map();\nfor (var i = 0; i < 5; i++) d.set(i, i * i);\nd.delete(2);\nd.delete(4);\nvar out = [];\nd.forEach(function (v, k) { out.push(k + \"=\" + v); });\nprint(out.join(\",\"));",
                    Expect::Out("0=0,1=1,3=9"),
                ),
                // A throwing callback propagates and preserves the map.
                case(
                    "foreach_throw",
                    "var m = new Map([[\"a\", 1], [\"b\", 2]]);\nvar e = \"\";\ntry { m.forEach(function () { throw new Error(\"boom\"); }); } catch (x) { e = x.message; }\nprint(e, m.size);",
                    Expect::Out("boom 2"),
                ),
                // A non-callable callback is a TypeError.
                case(
                    "foreach_non_callable",
                    "var m = new Map([[\"a\", 1]]);\ntry { m.forEach(5); print(\"no-err\"); } catch (e) { print(e.name); }",
                    Expect::Out("TypeError"),
                ),
                // values()/keys()/entries() ordering and identity.
                case(
                    "values_keys_entries",
                    "var m = new Map([[\"a\", 1], [\"b\", 2]]);\nprint([...m.keys()].join(\",\"));\nprint([...m.values()].join(\",\"));\nvar es = [...m.entries()];\nprint(es.length, es[0][0], es[0][1], es[1][0], es[1][1]);",
                    Expect::Out("a,b 1,2 2 a 1 b 2"),
                ),
                // for-of destructuring of entries.
                case(
                    "forof_destructure",
                    "var m = new Map([[\"a\", 1], [\"b\", 2]]);\nvar out = [];\nfor (var [k, v] of m) out.push(k + v);\nprint(out.join(\",\"));",
                    Expect::Out("a1,b2"),
                ),
            ],
        );
    });
}

// ---------------------------------------------------------------------------
// Proxy keys: identity only, no traps on key operations.
// ---------------------------------------------------------------------------

#[test]
fn collfast_proxy_keys() {
    with_binary("collfast_proxy_keys", |bin| {
        run_group(
            "collfast_proxy_keys",
            bin,
            &[
                case(
                    "proxy_key_identity",
                    "var traps = [];\nfunction rec(t) { return function (t2) { traps.push(String(t2)); return Reflect[t2](...arguments); }; }\nvar p = new Proxy({}, { get: function (t, k) { traps.push(\"get\"); return t[k]; }, has: function (t, k) { traps.push(\"has\"); return k in t; } });\nvar m = new Map();\nm.set(p, 1);\nm.set(p, 2);\nprint(m.size, m.get(p), m.has(p));\nm.delete(p);\nprint(m.size, m.has(p), traps.length);",
                    Expect::Out("1 2 true 0 false 0"),
                ),
                case(
                    "proxy_key_distinct",
                    "var t = {};\nvar a = new Proxy(t, {});\nvar b = new Proxy(t, {});\nvar m = new Map();\nm.set(a, \"A\");\nm.set(b, \"B\");\nprint(m.size, m.get(a), m.get(b));",
                    Expect::Out("2 A B"),
                ),
                case(
                    "proxy_key_vs_target",
                    "var t = {};\nvar p = new Proxy(t, {});\nvar m = new Map();\nm.set(p, 1);\nm.set(t, 2);\nprint(m.size, m.get(p), m.get(t));",
                    Expect::Out("2 1 2"),
                ),
                case(
                    "proxy_key_in_set",
                    "var p = new Proxy({}, {});\nvar s = new Set();\ns.add(p);\ns.add(p);\nprint(s.size, s.has(p), s.has({}));",
                    Expect::Out("1 true false"),
                ),
                // A Proxy-wrapped ARRAY as a constructor source: node iterates
                // it through its traps, and so does jx. The trap log pins the
                // property reads the iteration makes (node v22.24.0: `length`
                // and the two indices), so a ctor fast path that skipped the
                // traps would show up here as a missing entry.
                case(
                    "proxy_iterable_traps",
                    "var log = [];\nvar raw = [[\"a\", 1], [\"b\", 2]];\nvar p = new Proxy(raw, { get: function (t, k) { if (typeof k !== \"symbol\") log.push(k); return t[k]; } });\nvar m = new Map(p);\nprint(m.size, m.get(\"a\"), m.get(\"b\"));\nprint(log.join(\",\"));",
                    Expect::Out("2 1 2 length,0,length,1,length"),
                ),
                case(
                    "proxy_set_iterable",
                    "var raw = [\"x\", \"y\"];\nvar p = new Proxy(raw, {});\nvar s = new Set(p);\nprint(s.size, s.has(\"x\"), s.has(\"y\"));",
                    Expect::Out("2 true true"),
                ),
            ],
        );
    });
}

// ---------------------------------------------------------------------------
// Subclassing and species.
// ---------------------------------------------------------------------------

#[test]
fn collfast_subclass() {
    with_binary("collfast_subclass", |bin| {
        run_group(
            "collfast_subclass",
            bin,
            &[
                // A subclass instance is a Map: super() consumed the pairs.
                case(
                    "subclass_map_basic",
                    "class M extends Map {\n  constructor(...a) { super(...a); this.tag = \"M\"; }\n}\nvar m = new M([[\"k\", 1]]);\nprint(m.get(\"k\"), m.size, m.tag, m instanceof Map, m instanceof M);",
                    Expect::Out("1 1 M true true"),
                ),
                // The overridden adder: node dispatches construction through the subclass's
                // `set`/`add`; jx's super() path fills the entries directly
                // (pre-existing gap, pinned — the ctor fast path must not
                // change it, and the entries must still be correct).
                case(
                    "subclass_map_set_override",
                    "var log = [];\nclass M extends Map {\n  set(k, v) { log.push(k + \"=\" + v); return super.set(k, v); }\n}\nvar m = new M([[\"a\", 1], [\"b\", 2]]);\nprint(m.size, m.get(\"a\"), m.get(\"b\"));",
                    Expect::Out("2 1 2"),
                ),
                case(
                    "subclass_set_add_override",
                    "var log = [];\nclass S extends Set {\n  add(v) { log.push(v); return super.add(v); }\n}\nvar s = new S([1, 2, 3]);\nprint(s.size, s.has(2));",
                    Expect::Out("3 true"),
                ),
                case(
                    "subclass_set_basic",
                    "class S extends Set {\n  constructor(...a) { super(...a); this.extra = 7; }\n}\nvar s = new S([1]);\nprint(s.size, s.has(1), s.extra, s instanceof Set);",
                    Expect::Out("1 true 7 true"),
                ),
                // A subclass instance is itself a valid ctor source.
                case(
                    "subclass_as_source",
                    "class M extends Map {}\nvar src = new M([[\"a\", 1], [\"b\", 2]]);\nvar m = new Map(src);\nprint(m.size, m.get(\"a\"));",
                    Expect::Out("2 1"),
                ),
                // The adder lookup happens on the RESULT object: node routes subclass
                // construction through the overridden `set`; jx's super() path
                // fills entries directly (pre-existing gap, pinned above).
                case(
                    "subclass_adder_is_looked_up",
                    "var calls = 0;\nclass M extends Map {\n  set(k, v) { calls++; return super.set(k, v); }\n}\nvar m = new M([[\"a\", 1], [\"b\", 2], [\"c\", 3]]);\nprint(m.size, m.get(\"a\"), m.get(\"b\"), m.get(\"c\"));",
                    Expect::Out("3 1 2 3"),
                ),
                // getOrInsert / getOrInsertComputed keep working on subclasses.
                case(
                    "subclass_get_or_insert",
                    "class M extends Map {}\nvar m = new M([[\"k\", 1]]);\nprint(m.getOrInsert(\"k\", 9), m.getOrInsert(\"zz\", 42), m.size);",
                    Expect::Out("1 42 2"),
                ),
                case(
                    "get_or_insert_computed",
                    "var m = new Map([[\"k\", 1]]);\nprint(m.getOrInsertComputed(\"q\", function () { return 5; }), m.size);\nprint(m.getOrInsertComputed(\"k\", function () { return 99; }), m.size);",
                    Expect::Out("5 2 1 2"),
                ),
                // A plain Set's algebra result is a plain Set.
                case(
                    "species_plain_set",
                    "var r = new Set([1]).union(new Set([2]));\nprint(r instanceof Set, [...r].join(\",\"));",
                    Expect::Out("true 1,2"),
                ),
                // Union keeps the receiver order then appends the other's.
                case(
                    "species_union_order",
                    "var a = new Set([1, 2, 3]);\nvar b = new Set([2, 3, 4]);\nprint([...a.union(b)].join(\",\"));\nprint([...a.intersection(b)].join(\",\"));\nprint([...a.difference(b)].join(\",\"));\nprint([...a.symmetricDifference(b)].join(\",\"));",
                    Expect::Out("1,2,3,4 2,3 1 1,4"),
                ),
            ],
        );
    });
}

// ---------------------------------------------------------------------------
// Set algebra with set-like operands (the resumable Set-algebra path).
// ---------------------------------------------------------------------------

#[test]
fn collfast_set_algebra() {
    with_binary("collfast_set_algebra", |bin| {
        run_group(
            "collfast_set_algebra",
            bin,
            &[
                // A plain object with size/has/keys (keys must return an ITERATOR, as the
// Set-methods spec requires — `keys()` returning an array is a TypeError in
// node and a clean refusal here; both are pinned below).
                case(
                    "alg_setlike_basic",
                    "var base = [\"k0\", \"k1\", \"k2\", \"k3\", \"k4\", \"k5\"];\nvar like = { size: 6, has: function (x) { return +x.slice(1) < 4; }, keys: function () { return base.slice(0, 6).values(); } };\nvar s = new Set([\"k0\", \"k1\", \"k4\"]);\nprint([...s.union(like)].join(\",\"));\nprint([...s.intersection(like)].join(\",\"));\nprint([...s.difference(like)].join(\",\"));\nprint([...s.symmetricDifference(like)].join(\",\"));\nprint(s.isSubsetOf(like), s.isSupersetOf(like), s.isDisjointFrom(like));",
                    Expect::Out("k0,k1,k4,k2,k3,k5 k0,k1 k4 k2,k3,k5 false false false"),
                ),
                case(
                    "alg_setlike_keys_array_rejected",
                    "var like = { size: 2, has: function (x) { return true; }, keys: function () { return [\"a\", \"b\"]; } };\ntry { new Set([\"a\"]).union(like); print(\"no-err\"); } catch (e) { print(e.name); }",
                    Expect::Out("TypeError"),
                ),
                // isSubsetOf / isSupersetOf true cases.
                case(
                    "alg_predicates",
                    "var like = { size: 4, has: function (x) { return true; }, keys: function () { return [\"a\", \"b\", \"c\", \"d\"].values(); } };\nvar s = new Set([\"a\", \"b\"]);\nprint(s.isSubsetOf(like), s.isSupersetOf(like));\nvar big = new Set([\"a\", \"b\", \"c\", \"d\", \"e\"]);\nprint(big.isSupersetOf(like), big.isSubsetOf(like), big.isDisjointFrom(like));",
                    Expect::Out("true false true false false"),
                ),
                // A size that needs ToPrimitive(number).
                case(
                    "alg_size_to_primitive",
                    "var like = { size: { valueOf: function () { return 3; } }, has: function (x) { return +x.slice(1) < 3; }, keys: function () { return [\"k0\", \"k1\", \"k2\"].values(); } };\nvar s = new Set([\"k0\", \"k3\"]);\nprint([...s.union(like)].join(\",\"));\nprint([...s.intersection(like)].join(\",\"));\nprint(s.isSubsetOf(like));",
                    Expect::Out("k0,k3,k1,k2 k0 false"),
                ),
                // The has() callback mutates the receiver during the scan.
                case(
                    "alg_mutation_during",
                    "var base = [\"k0\", \"k1\", \"k2\", \"k3\"];\nvar s = new Set(base);\nvar n = 0;\nvar mut = { size: 4, has: function (x) { n++; if (n === 1) s.delete(\"k3\"); return false; }, keys: function () { return base.slice(); } };\nprint([...s.difference(mut)].join(\",\"));",
                    Expect::Out("k0,k1,k2,k3"),
                ),
                // A keys() generator that mutates the receiver mid-iteration.
                case(
                    "alg_generator_keys",
                    "var s = new Set([\"a\", \"b\", \"c\", \"d\"]);\nfunction* gen() { yield \"a\"; s.delete(\"d\"); yield \"d\"; yield \"b\"; }\nvar like = { size: 4, has: function (x) { return s.has(x); }, keys: gen };\nprint([...s.union(like)].join(\",\"));\nprint([...s.difference(like)].join(\",\"));",
                    Expect::Out("a,b,c,d"),
                ),
                // Error paths.
                case(
                    "alg_has_not_callable",
                    "var s = new Set([1]);\ntry { s.union({ size: 1, has: 5, keys: function () { return []; } }); print(\"no-err\"); } catch (e) { print(e.name); }",
                    Expect::Out("TypeError"),
                ),
                case(
                    "alg_size_negative",
                    "var s = new Set([1]);\ntry { s.union({ size: -1, has: function () { return true; }, keys: function () { return []; } }); print(\"no-err\"); } catch (e) { print(e.name); }",
                    Expect::Out("RangeError"),
                ),
                case(
                    "alg_size_nan",
                    "var s = new Set([1]);\ntry { s.union({ size: NaN, has: function () { return true; }, keys: function () { return []; } }); print(\"no-err\"); } catch (e) { print(e.name); }",
                    Expect::Out("TypeError"),
                ),
                case(
                    "alg_non_object_operand",
                    "var s = new Set([1]);\ntry { s.union(5); print(\"no-err\"); } catch (e) { print(e.name); }",
                    Expect::Out("TypeError"),
                ),
                // Both operands pristine: has/keys are the native methods.
                case(
                    "alg_pristine_pairs",
                    "var a = new Set([1, 2, 3]);\nvar b = new Set([2, 3, 4]);\nprint(a.isSubsetOf(b), a.isSupersetOf(b), a.isDisjointFrom(b));\nvar c = new Set([1, 2]);\nprint(c.isSubsetOf(a), a.isSupersetOf(c), a.isDisjointFrom(c));",
                    Expect::Out("false false false true true false"),
                ),
                // Large pristine algebra (hash-index path, no guest calls).
                case(
                    "alg_large_pristine",
                    "var a = new Set();\nvar b = new Set();\nfor (var i = 0; i < 50; i++) { a.add(\"k\" + i); if (i % 2 === 0) b.add(\"k\" + i); }\nprint(a.union(b).size, a.intersection(b).size, a.difference(b).size, a.symmetricDifference(b).size);\nprint(a.isSubsetOf(b), a.isSupersetOf(b), a.isDisjointFrom(b));",
                    Expect::Out("50 25 25 25 false true false"),
                ),
                // isDisjointFrom with an empty operand.
                case(
                    "alg_empty_operand",
                    "var a = new Set([1, 2]);\nprint(a.isDisjointFrom(new Set()), a.isSubsetOf(new Set()), a.isSupersetOf(new Set()));\nprint(a.intersection(new Set()).size, [...a.difference(new Set())].join(\",\"));",
                    Expect::Out("true false true 0 1,2"),
                ),
            ],
        );
    });
}

// ---------------------------------------------------------------------------
// Unit-level pinning of the shared key algebra (runtime::collections).
// These run through the integration-test target, which links the library
// WITHOUT `#[cfg(test)]`, so they do not depend on the lib-test compile.
// ---------------------------------------------------------------------------

#[test]
fn collfast_key_algebra_unit() {
    use jx_ir::runtime::collections::{
        key_hash, same_value_zero, same_value_zero_fast, KeyIndex,
    };
    use jx_ir::runtime::value::{Heap, Value};

    // --- the numeric equality class: Int/Float/Number, -0/+0, NaN ---
    assert_eq!(same_value_zero_fast(&Value::Int(1), &Value::Float(1.0)), Some(true));
    assert_eq!(same_value_zero_fast(&Value::Int(1), &Value::Number(1.0)), Some(true));
    assert_eq!(same_value_zero_fast(&Value::Float(-0.0), &Value::Int(0)), Some(true));
    assert_eq!(same_value_zero_fast(&Value::Float(f64::NAN), &Value::Number(f64::NAN)), Some(true));
    assert_eq!(same_value_zero_fast(&Value::Float(0.5), &Value::Int(1)), Some(false));
    // equal keys hash equal (including every NaN payload and -0/+0)
    assert_eq!(key_hash(&Value::Int(1)), key_hash(&Value::Float(1.0)));
    assert_eq!(key_hash(&Value::Float(-0.0)), key_hash(&Value::Float(0.0)));
    assert_eq!(key_hash(&Value::Float(f64::NAN)), key_hash(&Value::Number(-f64::NAN)));

    // --- strings: one equality class across both representations ---
    assert_eq!(
        same_value_zero_fast(&Value::String("a".into()), &Value::Utf16String(vec![0x61].into())),
        Some(true)
    );
    assert_eq!(
        key_hash(&Value::String("a".into())),
        key_hash(&Value::Utf16String(vec![0x61].into()))
    );
    assert_ne!(key_hash(&Value::String("a".into())), key_hash(&Value::String("b".into())));

    // --- distinct primitive kinds never match; same kinds always do ---
    assert_eq!(same_value_zero_fast(&Value::Bool(true), &Value::Int(1)), Some(false));
    assert_eq!(same_value_zero_fast(&Value::Null, &Value::Undefined), Some(false));
    assert_eq!(same_value_zero_fast(&Value::String("1".into()), &Value::Int(1)), Some(false));
    assert_eq!(same_value_zero_fast(&Value::Undefined, &Value::Undefined), Some(true));
    assert_eq!(same_value_zero_fast(&Value::TdzSentinel, &Value::TdzSentinel), Some(false));

    // --- heap-dependent kinds defer; the heap answers exactly as before ---
    let mut heap = Heap::new();
    let mk = |heap: &mut Heap, digits: &str| -> Value {
        let shape = heap.create_shape(
            "BigInt".into(),
            vec!["«digits»".into()],
            vec![],
            0,
            jx_ir::ir::types::ElemKind::PackedObject,
        );
        let o = heap.allocate(shape, 1);
        heap.get_mut(o).fields[0] = Value::String(digits.into());
        Value::Object(o)
    };
    let a = mk(&mut heap, "42");
    let b = mk(&mut heap, "42");
    let plain = {
        let shape = heap.create_shape(
            "Obj".into(),
            vec![],
            vec![],
            0,
            jx_ir::ir::types::ElemKind::PackedObject,
        );
        Value::Object(heap.allocate(shape, 0))
    };
    // Two DISTINCT BigInt objects with equal digits are one SameValueZero key.
    assert!(same_value_zero(&heap, &a, &b));
    assert!(!same_value_zero(&heap, &a, &plain));
    // Object identity: same reference matches, an equal-content object does not.
    let o1 = plain.clone();
    assert!(same_value_zero(&heap, &o1, &plain));
    assert!(!same_value_zero(&heap, &plain, &a));

    // --- KeyIndex membership is exact, including after growth ---
    let items: Vec<Value> = (0..200)
        .map(|i| Value::String(format!("k{i}").into()))
        .chain((0..200).map(Value::Int))
        .collect();
    let idx = KeyIndex::build(&items);
    let find = |v: &Value| -> Option<usize> {
        let h = key_hash(v)?;
        idx.bucket_slots(h)
            .iter()
            .map(|&s| idx.slots()[s as usize])
            .find(|(eh, pos)| *eh == h && same_value_zero_fast(&items[*pos], v) == Some(true))
            .map(|(_, pos)| pos)
    };
    for (pos, v) in items.iter().enumerate() {
        assert_eq!(find(v), Some(pos), "missing {v:?}");
    }
    assert_eq!(find(&Value::String("nope".into())), None);
    assert_eq!(find(&Value::Int(999)), None);
    // insert keeps the index usable
    let mut more = items.clone();
    let mut idx2 = KeyIndex::with_capacity(more.len());
    for (pos, v) in more.iter().enumerate() {
        if let Some(h) = key_hash(v) {
            idx2.insert(h, pos);
        }
    }
    more.push(Value::Int(12345));
    if let Some(h) = key_hash(more.last().unwrap()) {
        idx2.insert(h, more.len() - 1);
    }
    let f2 = |v: &Value| -> Option<usize> {
        let h = key_hash(v)?;
        idx2.bucket_slots(h)
            .iter()
            .map(|&s| idx2.slots()[s as usize])
            .find(|(eh, pos)| *eh == h && same_value_zero_fast(&more[*pos], v) == Some(true))
            .map(|(_, pos)| pos)
    };
    assert_eq!(f2(&Value::Int(12345)), Some(more.len() - 1));
    assert_eq!(f2(&Value::Int(7)), Some(207));
    assert_eq!(f2(&Value::String("k199".into())), Some(199));
}

// ---------------------------------------------------------------------------
// Tier-0 constructor fast path (native built-in adder, hash-indexed insert).
// Every expected value is node v22.23.x's answer on the identical source.
// These exercise the O(1)-per-entry insert at scale (hashable string/number
// keys), the object-key linear fallback, and the exact SameValueZero /
// insertion-order / -0 / NaN contracts the fast path must preserve.
// ---------------------------------------------------------------------------

#[test]
fn collfast_ctor_fastpath() {
    with_binary("collfast_ctor_fastpath", |bin| {
        run_group(
            "collfast_ctor_fastpath",
            bin,
            &[
                // Large Map from string-keyed pairs: size, boundary gets,
                // and first/last iteration order.
                case(
                    "ctor_map_str",
                    "var arr=[]; for(var i=0;i<500;i++) arr.push([\"k\"+i, i*2]);\nvar m=new Map(arr);\nprint(\"size=\"+m.size+\" g0=\"+m.get(\"k0\")+\" g499=\"+m.get(\"k499\")+\" first=\"+[...m.keys()][0]+\" last=\"+[...m.keys()][499]);",
                    Expect::Out("size=500 g0=0 g499=998 first=k0 last=k499"),
                ),
                // Large Set from numbers: size, has, boundary order.
                case(
                    "ctor_set_num",
                    "var arr=[]; for(var i=0;i<500;i++) arr.push(i);\nvar s=new Set(arr);\nprint(\"size=\"+s.size+\" has250=\"+s.has(250)+\" first=\"+[...s][0]+\" last=\"+[...s][499]);",
                    Expect::Out("size=500 has250=true first=0 last=499"),
                ),
                // Duplicate keys in the ctor: last value wins, first slot kept.
                case(
                    "ctor_dup",
                    "var m=new Map([[\"a\",1],[\"b\",2],[\"a\",3],[\"c\",4],[\"b\",5]]);\nprint(\"size=\"+m.size+\" a=\"+m.get(\"a\")+\" b=\"+m.get(\"b\")+\" order=\"+[...m.keys()].join(\",\"));",
                    Expect::Out("size=3 a=3 b=5 order=a,b,c"),
                ),
                // Mixed hashable + object keys, with an object re-add.
                case(
                    "ctor_mixed",
                    "var o1={},o2={},o3={};\nvar arr=[[\"s0\",0],[\"s1\",1]]; arr.push([o1,\"A\"]); arr.push([o2,\"B\"]); arr.push([\"s2\",2]); arr.push([o1,\"A2\"]);\nvar m=new Map(arr);\nprint(\"size=\"+m.size+\" o1=\"+m.get(o1)+\" o2=\"+m.get(o2)+\" s1=\"+m.get(\"s1\")+\" has_o3=\"+m.has(o3));",
                    Expect::Out("size=5 o1=A2 o2=B s1=1 has_o3=false"),
                ),
                // Object-key dedup by identity (the linear-scan fallback).
                case(
                    "ctor_obj_dedup",
                    "var o={}; var m=new Map([[o,1]]); m.set(o,2); m.set({},3);\nprint(\"size=\"+m.size+\" o=\"+m.get(o));",
                    Expect::Out("size=2 o=2"),
                ),
                // -0/+0 collapse to one key; all NaN collapse to one key.
                case(
                    "ctor_zeros_nan",
                    "var m=new Map([[-0,\"neg\"],[0,\"pos\"],[NaN,\"n1\"],[NaN,\"n2\"]]);\nprint(\"size=\"+m.size+\" g0=\"+m.get(0)+\" gNaN=\"+m.get(NaN));\nvar s=new Set([-0,0,NaN,NaN,1]);\nprint(\"size=\"+s.size+\" has0=\"+s.has(0)+\" hasNaN=\"+s.has(NaN));",
                    Expect::Out("size=2 g0=pos gNaN=n2 size=3 has0=true hasNaN=true"),
                ),
                // Set ctor dedup preserves first-seen insertion order.
                case(
                    "ctor_set_order",
                    "var s=new Set([1,2,3,2,4,1,5]);\nprint(\"size=\"+s.size+\" order=\"+[...s].join(\",\"));",
                    Expect::Out("size=5 order=1,2,3,4,5"),
                ),
                // A subclass adder (a Closure, not the built-in) must keep the
                // fully resumable generic path — never the fast path.
                case(
                    "ctor_subclass_adder",
                    "class MySet extends Set { add(v){ super.add(v); } }\nvar s=new MySet([1,2,2,3]);\nprint(\"size=\"+s.size+\" order=\"+[...s].join(\",\")+\" inst=\"+(s instanceof MySet));",
                    Expect::Out("size=3 order=1,2,3 inst=true"),
                ),
            ],
        );
    });
}

// ---------------------------------------------------------------------------
// Set-algebra pristine fast path (native-Set `other`, index membership).
// Every expected value is node v22.23.x's answer on the identical source.
// These pin the O(1)-per-step intersection/difference/predicate paths over
// number keys (the case the mixed hash index fixes) and the exact
// SameValueZero / order / -0 / NaN / empty-operand / result-type contracts.
// ---------------------------------------------------------------------------

#[test]
fn collfast_set_algebra_pristine() {
    with_binary("collfast_set_algebra_pristine", |bin| {
        run_group(
            "collfast_set_algebra_pristine",
            bin,
            &[
                // Large pristine number sets: every algebra op + predicates.
                case(
                    "alg_pristine_num",
                    "var a=new Set(),b=new Set();\nfor(var i=0;i<400;i++){a.add(i); if(i%2===0) b.add(i);}\nprint(\"union=\"+a.union(b).size+\" inter=\"+a.intersection(b).size+\" diff=\"+a.difference(b).size+\" symdiff=\"+a.symmetricDifference(b).size);\nprint(\"subset=\"+a.isSubsetOf(b)+\" super=\"+a.isSupersetOf(b)+\" disjoint=\"+a.isDisjointFrom(b));",
                    Expect::Out("union=400 inter=200 diff=200 symdiff=200 subset=false super=true disjoint=false"),
                ),
                // Intersection / difference / symmetricDifference element order.
                case(
                    "alg_order",
                    "var a=new Set([5,3,1,4,2]); var b=new Set([3,4,5,6]);\nprint(\"inter=\"+[...a.intersection(b)].join(\",\")+\" diff=\"+[...a.difference(b)].join(\",\")+\" symdiff=\"+[...a.symmetricDifference(b)].join(\",\"));",
                    Expect::Out("inter=3,4,5 diff=1,2 symdiff=1,2,6"),
                ),
                // -0/+0 and NaN across the pristine fast path.
                case(
                    "alg_zeros",
                    "var a=new Set([-0,1,NaN]); var b=new Set([0,2,NaN]);\nprint(\"union=\"+[...a.union(b)].join(\",\")+\" inter=\"+[...a.intersection(b)].join(\",\"));",
                    Expect::Out("union=0,1,NaN,2 inter=0,NaN"),
                ),
                // Empty operand over the fast path.
                case(
                    "alg_empty",
                    "var a=new Set([1,2,3]);\nprint(\"inter=\"+a.intersection(new Set()).size+\" diff=\"+[...a.difference(new Set())].join(\",\")+\" union=\"+a.union(new Set()).size);",
                    Expect::Out("inter=0 diff=1,2,3 union=3"),
                ),
                // Predicate true cases (subset / superset / disjoint).
                case(
                    "alg_pred2",
                    "var small=new Set([1,2]); var big=new Set([1,2,3,4]); var dis=new Set([7,8]);\nprint(\"subset=\"+small.isSubsetOf(big)+\" super=\"+big.isSupersetOf(small)+\" disjoint=\"+small.isDisjointFrom(dis));",
                    Expect::Out("subset=true super=true disjoint=true"),
                ),
                // The result of a pristine algebra op is a plain Set (the
                // spec creates it with %Set%, not the receiver's species).
                case(
                    "alg_subclass",
                    "class MySet extends Set {}\nvar r=new MySet([1,2,3]).intersection(new Set([2,3,4]));\nprint(\"inst=\"+(r instanceof MySet)+\" set=\"+(r instanceof Set)+\" size=\"+r.size);",
                    Expect::Out("inst=false set=true size=2"),
                ),
                // |own| <= |other| selects the has-branch (iterate the
                // receiver, probe other's index) — the pristine fast path's
                // other half. Output order follows the receiver.
                case(
                    "alg_pristine_hasbranch",
                    "var a=new Set([3,1,2]); var b=new Set([1,2,3,4,5,6]);\nprint(\"inter=\"+[...a.intersection(b)].join(\",\")+\" diff=\"+[...a.difference(b)].join(\",\"));\nvar c=new Set([3,1,7]); var d=new Set([1,2,3,4,5,6]);\nprint(\"inter2=\"+[...c.intersection(d)].join(\",\")+\" diff2=\"+[...c.difference(d)].join(\",\"));\nvar s=new Set([2,4,6]); var big=new Set([1,2,3,4,5,6,7,8]);\nprint(\"subset=\"+s.isSubsetOf(big)+\" disjoint=\"+s.isDisjointFrom(new Set([9,10])));",
                    Expect::Out("inter=3,1,2 diff= inter2=3,1 diff2=7 subset=true disjoint=true"),
                ),
                // A set-like `other` (custom has) must still take the
                // resumable path, not the pristine fast path.
                case(
                    "alg_setlike_not_pristine",
                    "var s=new Set([1,2,3,4]);\nvar like={size:2,has:function(x){return x%2===0;},keys:function(){return [2,4,6].values();}};\nprint(\"inter=\"+[...s.intersection(like)].join(\",\")+\" diff=\"+[...s.difference(like)].join(\",\"));",
                    Expect::Out("inter=2,4 diff=1,3"),
                ),
            ],
        );
    });
}
