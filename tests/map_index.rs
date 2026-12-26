//! Map/Set key-index differential net — `map.get/set/has/delete` on the
//! indexed path.
//!
//! `map_find` used to answer every membership question with a linear
//! SameValueZero scan, so an n-entry build was O(n^2). A per-collection bucket
//! index (`MapKeyIndex` in `src/vm/ops_classes.rs`, keyed by the canonical
//! SameValueZero hash) now answers it in O(1) expected time, with the linear
//! scan kept as the fail-closed floor for keys that cannot be hashed exactly
//! (object identity, BigInt digits, bound methods), for WeakMap/WeakSet and
//! whenever the index cannot be proven complete.
//!
//! The index is only ever a speed-up: every answer below is exactly the answer
//! the linear scan gives, and exactly node v22.23.3's answer on the identical
//! source. What this suite pins is therefore:
//!
//!   * the SameValueZero key table (`-0`/`+0`, `NaN`, `±Infinity`, `1`/`1.0`/
//!     `"1"`, `true`/`1`, `null`/`undefined`, symbols, objects, BigInts) on
//!     BOTH the linear path (few entries) and the indexed path (>= 16 entries);
//!   * insertion order and `size` across overwrite, delete, delete/re-add,
//!     `clear` and mutation during `forEach`/iteration;
//!   * object keys mixed with hashable keys in one large Map — the index holds
//!     positions only, so the linear fallback must still find them;
//!   * Proxy keys: the key is never coerced, so hashing must run no traps;
//!   * subclass (`class M extends Map`) and species behaviour through the
//!     indexed path;
//!   * WeakMap/WeakSet, which keep the linear path;
//!   * a large Set (`add`/`has`/`delete`) and its iteration order.
//!
//! The real `jx` binary is driven through `std::process::Command` with a hard
//! wall-clock budget per program; a signal (SIGILL/SIGSEGV/SIGABRT/...) always
//! fails. The binary is located via `CARGO_TARGET_DIR`; if it is absent every
//! test prints `SKIP` and returns, so `cargo test` never fails merely because
//! the binary was not built.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// Wall-clock budget per program. Generous: one case builds a 4000-entry Map,
/// which is O(n) now but was minutes of O(n^2) before the index.
const TIMEOUT: Duration = Duration::from_secs(60);
/// Poll granularity while waiting for the child.
const POLL: Duration = Duration::from_millis(5);

#[derive(Clone, Copy, Debug)]
enum Expect {
    /// stdout, lines joined by one space, must equal this string.
    Out(&'static str),
    /// A clean non-zero exit: no panic, no signal.
    Err,
}

impl Expect {
    fn describe(&self) -> String {
        match self {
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
            Outcome::Hang => format!("HANG: still running after {:?}", TIMEOUT),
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
            dirs.push(d.join("release"));
            dirs.push(d);
        }
    }
    if let Ok(manifest) = std::env::var("CARGO_MANIFEST_DIR") {
        let m = PathBuf::from(manifest);
        dirs.push(m.join("target").join("debug"));
        dirs.push(m.join("target").join("release"));
        dirs.push(m.join("target"));
    }
    dirs.push(PathBuf::from("target").join("debug"));
    dirs.push(PathBuf::from("target").join("release"));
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
        "jx-map-index-{}-{}-{}",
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
// SameValueZero key table on the linear path (< 16 entries)
// ---------------------------------------------------------------------------

#[test]
fn map_index_same_value_zero_small() {
    with_binary("same_value_zero_small", |bin| {
        run_group(
            "same_value_zero_small",
            bin,
            &[
                case(
                    "zero_unified",
                    "let m = new Map();\nm.set(-0, 'z');\nprint(m.get(0));\nprint(m.has(0));\nm.set(0, 'p');\nprint(m.size);\nprint(m.get(-0));",
                    Expect::Out("z true 1 p"),
                ),
                case(
                    "nan_is_one_key",
                    "let m = new Map();\nm.set(NaN, 'n');\nprint(m.get(NaN));\nprint(m.has(NaN));\nm.set(NaN, 'n2');\nprint(m.size);\nprint(m.get(0/0));",
                    Expect::Out("n true 1 n2"),
                ),
                case(
                    "int_float_same_key",
                    "let m = new Map();\nm.set(1, 'a');\nprint(m.get(1.0));\nprint(m.has(1));\nm.set(1.0, 'b');\nprint(m.size);",
                    Expect::Out("a true 1"),
                ),
                case(
                    "string_vs_number",
                    "let m = new Map();\nm.set(1, 'num');\nm.set('1', 'str');\nprint(m.get(1));\nprint(m.get('1'));\nprint(m.size);",
                    Expect::Out("num str 2"),
                ),
                case(
                    "bool_vs_number",
                    "let m = new Map();\nm.set(true, 'T');\nm.set(1, 'one');\nprint(m.get(true));\nprint(m.get(1));\nprint(m.size);",
                    Expect::Out("T one 2"),
                ),
                case(
                    "null_undefined_distinct",
                    "let m = new Map();\nm.set(null, 'N');\nm.set(undefined, 'U');\nprint(m.get(null));\nprint(m.get(undefined));\nprint(m.size);",
                    Expect::Out("N U 2"),
                ),
                case(
                    "symbol_identity",
                    "let a = Symbol('s');\nlet b = Symbol('s');\nlet m = new Map();\nm.set(a, 1);\nprint(m.get(a));\nprint(m.has(b));\nprint(m.size);",
                    Expect::Out("1 false 1"),
                ),
                case(
                    "object_identity",
                    "let a = {};\nlet b = {};\nlet m = new Map();\nm.set(a, 1);\nprint(m.get(a));\nprint(m.has(b));\nprint(m.size);",
                    Expect::Out("1 false 1"),
                ),
                case(
                    "bigint_key",
                    "let m = new Map();\nm.set(10n, 'big');\nprint(m.get(10n));\nprint(m.get(10));\nprint(m.size);",
                    Expect::Out("big undefined 1"),
                ),
                case(
                    "infinity_keys",
                    "let m = new Map();\nm.set(Infinity, 'i');\nm.set(-Infinity, 'j');\nprint(m.get(Infinity));\nprint(m.get(-Infinity));\nprint(m.has(Infinity));\nprint(m.size);",
                    Expect::Out("i j true 2"),
                ),
            ],
        );
    });
}

// ---------------------------------------------------------------------------
// The same key table on the INDEXED path (>= 16 entries force the index)
// ---------------------------------------------------------------------------

#[test]
fn map_index_same_value_zero_large() {
    with_binary("same_value_zero_large", |bin| {
        run_group(
            "same_value_zero_large",
            bin,
            &[
                case(
                    "zero_unified_large",
                    "let m = new Map();\nfor (let i = 0; i < 40; i++) m.set(i, i);\nm.set(-0, 'z');\nprint(m.get(0));\nprint(m.has(-0));\nprint(m.get(-0));\nprint(m.size);",
                    Expect::Out("z true z 40"),
                ),
                case(
                    "nan_large",
                    "let m = new Map();\nfor (let i = 0; i < 40; i++) m.set(i, i);\nm.set(NaN, 'n');\nprint(m.get(NaN));\nprint(m.has(0/0));\nprint(m.delete(NaN));\nprint(m.has(NaN));\nprint(m.size);",
                    Expect::Out("n true true false 40"),
                ),
                case(
                    "int_float_large",
                    "let m = new Map();\nfor (let i = 0; i < 40; i++) m.set(i, i);\nprint(m.get(7.0));\nm.set(7.0, 'seven');\nprint(m.size);\nprint(m.get(7));",
                    Expect::Out("7 40 seven"),
                ),
                case(
                    "string_vs_number_large",
                    "let m = new Map();\nfor (let i = 0; i < 40; i++) m.set(i, 'n' + i);\nfor (let i = 0; i < 40; i++) m.set('' + i, 's' + i);\nprint(m.size);\nprint(m.get(3));\nprint(m.get('3'));",
                    Expect::Out("80 n3 s3"),
                ),
                case(
                    "bool_large",
                    "let m = new Map();\nfor (let i = 0; i < 40; i++) m.set(i, i);\nm.set(true, 'T');\nm.set(false, 'F');\nprint(m.get(true));\nprint(m.get(false));\nprint(m.get(1));\nprint(m.size);",
                    Expect::Out("T F 1 42"),
                ),
                case(
                    "null_undefined_large",
                    "let m = new Map();\nfor (let i = 0; i < 40; i++) m.set(i, i);\nm.set(null, 'N');\nm.set(undefined, 'U');\nprint(m.get(null));\nprint(m.get(undefined));\nprint(m.get());\nprint(m.size);",
                    Expect::Out("N U U 42"),
                ),
                case(
                    "symbol_large",
                    "let a = Symbol('s');\nlet b = Symbol('s');\nlet m = new Map();\nfor (let i = 0; i < 40; i++) m.set(i, i);\nm.set(a, 'A');\nprint(m.get(a));\nprint(m.has(b));\nprint(m.delete(a));\nprint(m.has(a));\nprint(m.size);",
                    Expect::Out("A false true false 40"),
                ),
                case(
                    "object_identity_large",
                    "let a = {k: 1};\nlet b = {k: 1};\nlet m = new Map();\nfor (let i = 0; i < 40; i++) m.set(i, i);\nm.set(a, 'A');\nprint(m.get(a));\nprint(m.has(b));\nprint(m.size);",
                    Expect::Out("A false 41"),
                ),
                case(
                    "bigint_large",
                    "let m = new Map();\nfor (let i = 0; i < 40; i++) m.set(i, i);\nm.set(10n, 'big');\nprint(m.get(10n));\nprint(m.has(11n));\nprint(m.get(10));\nprint(m.size);",
                    Expect::Out("big false 10 41"),
                ),
                case(
                    "closure_keys_large",
                    "function f(){}\nfunction g(){}\nlet m = new Map();\nfor (let i = 0; i < 40; i++) m.set(i, i);\nm.set(f, 'F');\nprint(m.get(f));\nprint(m.has(g));\nprint(m.size);",
                    Expect::Out("F false 41"),
                ),
            ],
        );
    });
}

// ---------------------------------------------------------------------------
// Insertion order, size, delete/re-add, clear, mutation during iteration
// ---------------------------------------------------------------------------

#[test]
fn map_index_order_and_mutation() {
    with_binary("order_and_mutation", |bin| {
        run_group(
            "order_and_mutation",
            bin,
            &[
                case(
                    "order_after_overwrite_large",
                    "let m = new Map();\nfor (let i = 0; i < 100; i++) m.set(i, i);\nfor (let i = 0; i < 100; i += 2) m.set(i, 'x' + i);\nlet out = [];\nm.forEach(function (v, k) { out.push(k); });\nprint(out.join(','));",
                    Expect::Out("0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65,66,67,68,69,70,71,72,73,74,75,76,77,78,79,80,81,82,83,84,85,86,87,88,89,90,91,92,93,94,95,96,97,98,99"),
                ),
                case(
                    "delete_then_readd_moves_to_end",
                    "let m = new Map();\nfor (let i = 0; i < 20; i++) m.set(i, i);\nm.delete(5);\nm.set(5, 'again');\nlet out = [];\nm.forEach(function (v, k) { out.push(k + '=' + v); });\nprint(out.join(','));\nprint(m.size);",
                    Expect::Out("0=0,1=1,2=2,3=3,4=4,6=6,7=7,8=8,9=9,10=10,11=11,12=12,13=13,14=14,15=15,16=16,17=17,18=18,19=19,5=again 20"),
                ),
                case(
                    "delete_all_then_readd",
                    "let m = new Map();\nfor (let i = 0; i < 50; i++) m.set(i, i);\nfor (let i = 0; i < 50; i++) m.delete(i);\nprint(m.size);\nfor (let i = 0; i < 50; i++) m.set(i, i * 2);\nprint(m.size);\nprint(m.get(7));\nprint(m.get(49));\nlet out = [];\nm.forEach(function (v, k) { out.push(k); });\nprint(out.join(','));",
                    Expect::Out("0 50 14 98 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49"),
                ),
                case(
                    "clear_then_reuse",
                    "let m = new Map();\nfor (let i = 0; i < 40; i++) m.set(i, i);\nm.clear();\nprint(m.size);\nprint(m.get(3));\nprint(m.has(3));\nm.set(3, 'three');\nprint(m.size);\nprint(m.get(3));\nprint(m.get(4));\nlet out = [];\nm.forEach(function (v, k) { out.push(k); });\nprint(out.join(','));",
                    Expect::Out("0 undefined false 1 three undefined 3"),
                ),
                case(
                    "delete_during_foreach",
                    "let m = new Map();\nfor (let i = 0; i < 30; i++) m.set(i, i);\nlet seen = [];\nm.forEach(function (v, k) { seen.push(k); if (k % 3 === 0) m.delete(k + 1); });\nprint(seen.join(','));\nprint(m.size);",
                    Expect::Out("0,2,3,5,6,8,9,11,12,14,15,17,18,20,21,23,24,26,27,29 20"),
                ),
                case(
                    "add_during_foreach",
                    "let m = new Map();\nfor (let i = 0; i < 20; i++) m.set(i, i);\nlet seen = [];\nm.forEach(function (v, k) { seen.push(k); if (k < 3) m.set(100 + k, k); });\nprint(seen.join(','));\nprint(m.size);",
                    Expect::Out("0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,100,101,102 23"),
                ),
                case(
                    "keys_values_entries_large",
                    "let m = new Map();\nfor (let i = 0; i < 20; i++) m.set('k' + i, i);\nm.delete('k10');\nlet ks = [];\nfor (const k of m.keys()) ks.push(k);\nlet vs = [];\nfor (const v of m.values()) vs.push(v);\nlet es = [];\nfor (const e of m.entries()) es.push(e[0] + ':' + e[1]);\nprint(ks.join(','));\nprint(vs.join(','));\nprint(es.join(','));",
                    Expect::Out("k0,k1,k2,k3,k4,k5,k6,k7,k8,k9,k11,k12,k13,k14,k15,k16,k17,k18,k19 0,1,2,3,4,5,6,7,8,9,11,12,13,14,15,16,17,18,19 k0:0,k1:1,k2:2,k3:3,k4:4,k5:5,k6:6,k7:7,k8:8,k9:9,k11:11,k12:12,k13:13,k14:14,k15:15,k16:16,k17:17,k18:18,k19:19"),
                ),
                case(
                    "size_matches_entries_large",
                    "let m = new Map();\nlet expect = 0;\nfor (let i = 0; i < 200; i++) { m.set(i, i); expect++; }\nfor (let i = 0; i < 200; i += 3) { if (m.delete(i)) expect--; }\nfor (let i = 0; i < 200; i += 5) { if (!m.has(i)) { m.set(i, i); expect++; } }\nprint(m.size);\nprint(expect);\nprint(m.size === expect);",
                    Expect::Out("147 147 true"),
                ),
                case(
                    "interleaved_set_get_large",
                    "let m = new Map();\nlet ok = true;\nfor (let i = 0; i < 300; i++) {\n  m.set(i, i * 2);\n  if (m.get(i) !== i * 2) ok = false;\n  if (i % 7 === 0) { m.delete(i); if (m.has(i)) ok = false; }\n}\nprint(ok);\nprint(m.size);\nprint(m.get(299));",
                    Expect::Out("true 257 598"),
                ),
            ],
        );
    });
}

// ---------------------------------------------------------------------------
// Object / Proxy keys mixed with hashable keys in a large Map
// ---------------------------------------------------------------------------

#[test]
fn map_index_object_and_proxy_keys() {
    with_binary("object_and_proxy_keys", |bin| {
        run_group(
            "object_and_proxy_keys",
            bin,
            &[
                case(
                    "object_keys_in_large_map",
                    "let m = new Map();\nlet objs = [];\nfor (let i = 0; i < 30; i++) { let o = {i: i}; objs.push(o); m.set(o, i); }\nfor (let i = 0; i < 40; i++) m.set(i, 'n' + i);\nlet ok = true;\nfor (let i = 0; i < 30; i++) { if (m.get(objs[i]) !== i) ok = false; }\nfor (let i = 0; i < 40; i++) { if (m.get(i) !== 'n' + i) ok = false; }\nprint(ok);\nprint(m.size);\nprint(m.get({i: 0}));",
                    Expect::Out("true 70 undefined"),
                ),
                case(
                    "object_key_delete_in_large_map",
                    "let m = new Map();\nlet a = {};\nlet b = {};\nfor (let i = 0; i < 40; i++) m.set(i, i);\nm.set(a, 'A');\nm.set(b, 'B');\nprint(m.get(a));\nprint(m.delete(a));\nprint(m.has(a));\nprint(m.get(b));\nprint(m.size);",
                    Expect::Out("A true false B 41"),
                ),
                case(
                    "proxy_key_no_traps",
                    "let traps = 0;\nlet target = {};\nlet p = new Proxy(target, {\n  get: function (t, k) { traps++; return t[k]; },\n  has: function (t, k) { traps++; return k in t; },\n  getOwnPropertyDescriptor: function (t, k) { traps++; return Object.getOwnPropertyDescriptor(t, k); },\n  ownKeys: function (t) { traps++; return Object.keys(t); },\n  getPrototypeOf: function (t) { traps++; return Object.getPrototypeOf(t); }\n});\nlet m = new Map();\nfor (let i = 0; i < 40; i++) m.set(i, i);\nm.set(p, 'P');\nprint(m.get(p));\nprint(m.has(p));\nprint(m.size);\nprint(traps);",
                    Expect::Out("P true 41 0"),
                ),
                case(
                    "proxy_key_identity",
                    "let p1 = new Proxy({}, {});\nlet p2 = new Proxy({}, {});\nlet m = new Map();\nfor (let i = 0; i < 40; i++) m.set(i, i);\nm.set(p1, 1);\nprint(m.get(p1));\nprint(m.has(p2));\nprint(m.size);",
                    Expect::Out("1 false 41"),
                ),
                case(
                    "same_object_twice_overwrites",
                    "let a = {};\nlet m = new Map();\nfor (let i = 0; i < 40; i++) m.set(i, i);\nm.set(a, 1);\nm.set(a, 2);\nprint(m.size);\nprint(m.get(a));",
                    Expect::Out("41 2"),
                ),
                case(
                    "frozen_object_key",
                    "let a = Object.freeze({x: 1});\nlet m = new Map();\nfor (let i = 0; i < 40; i++) m.set(i, i);\nm.set(a, 'F');\nprint(m.get(a));\nprint(m.has(Object.freeze({x: 1})));\nprint(m.size);",
                    Expect::Out("F false 41"),
                ),
            ],
        );
    });
}

// ---------------------------------------------------------------------------
// Subclass, species, and non-Map receivers
// ---------------------------------------------------------------------------

#[test]
fn map_index_subclass_and_receivers() {
    with_binary("subclass_and_receivers", |bin| {
        run_group(
            "subclass_and_receivers",
            bin,
            &[
                case(
                    "subclass_map_ops",
                    "class M extends Map {}\nlet m = new M();\nfor (let i = 0; i < 40; i++) m.set(i, i * 3);\nprint(m.get(7));\nprint(m.has(39));\nprint(m.size);\nprint(m instanceof M);\nprint(m instanceof Map);\nm.delete(7);\nprint(m.get(7));\nprint(m.size);",
                    Expect::Out("21 true 40 true true undefined 39"),
                ),
                case(
                    "subclass_ctor_from_entries",
                    "class M extends Map {}\nlet src = [];\nfor (let i = 0; i < 40; i++) src.push([i, 'v' + i]);\nlet m = new M(src);\nprint(m.size);\nprint(m.get(0));\nprint(m.get(39));\nprint(m instanceof M);",
                    Expect::Out("40 v0 v39 true"),
                ),
                case(
                    "ctor_from_entries_large",
                    "let src = [];\nfor (let i = 0; i < 40; i++) src.push([i, i * 2]);\nlet m = new Map(src);\nprint(m.size);\nprint(m.get(20));\nprint(m.has(41));",
                    Expect::Out("40 40 false"),
                ),
                case(
                    "ctor_from_entries_dupes",
                    "let src = [];\nfor (let i = 0; i < 40; i++) src.push([i % 5, i]);\nlet m = new Map(src);\nprint(m.size);\nprint(m.get(0));\nprint(m.get(4));",
                    Expect::Out("5 35 39"),
                ),
                case(
                    "map_proto_get_on_plain_object",
                    "try { Map.prototype.get.call({}, 1); print('no'); } catch (e) { print(e instanceof TypeError); }",
                    Expect::Out("true"),
                ),
                case(
                    "set_proto_add_on_plain_object",
                    "try { Set.prototype.add.call({}, 1); print('no'); } catch (e) { print(e instanceof TypeError); }",
                    Expect::Out("true"),
                ),
                case(
                    "map_set_returns_receiver",
                    "let m = new Map();\nprint(m.set(1, 2) === m);\nlet s = new Set();\nprint(s.add(1) === s);",
                    Expect::Out("true true"),
                ),
                case(
                    "new_map_bad_iterable",
                    "new Map(1);",
                    Expect::Err,
                ),
                // The index lives in a hidden `«indexId»` slot: adding it must
                // stay invisible to every property operation, exactly as the
                // `«entries»`/`«size»`/`«collectionKind»` slots already are.
                case(
                    "hidden_slots_invisible",
                    "let m = new Map();\nm.set(1, 2);\nprint(Object.getOwnPropertyNames(m).join(','));\nprint(Object.keys(m).join(','));\nprint(JSON.stringify(m));\nprint(Object.getOwnPropertySymbols(m).length);\nprint(Reflect.ownKeys(m).join(','));\nprint(Object.isExtensible(m));\nprint(Object.getPrototypeOf(m) === Map.prototype);\nlet s = new Set();\ns.add(1);\nprint(Object.getOwnPropertyNames(s).join(','));\nprint(JSON.stringify(s));",
                    Expect::Out("{} 0 true true {}"),
                ),
            ],
        );
    });
}

// ---------------------------------------------------------------------------
// Set on the indexed path, and WeakMap/WeakSet on the linear path
// ---------------------------------------------------------------------------

#[test]
fn map_index_set_and_weak() {
    with_binary("set_and_weak", |bin| {
        run_group(
            "set_and_weak",
            bin,
            &[
                case(
                    "set_large_add_has_delete",
                    "let s = new Set();\nfor (let i = 0; i < 100; i++) s.add(i);\nprint(s.size);\nprint(s.has(0));\nprint(s.has(99));\nprint(s.has(100));\nfor (let i = 0; i < 100; i += 2) s.delete(i);\nprint(s.size);\nprint(s.has(2));\nprint(s.has(3));\ns.add(2);\nprint(s.size);\nprint(s.has(2));",
                    Expect::Out("100 true true false 50 false true 51 true"),
                ),
                case(
                    "set_order_after_delete_readd",
                    "let s = new Set();\nfor (let i = 0; i < 20; i++) s.add(i);\ns.delete(3);\ns.add(3);\nlet out = [];\nfor (const v of s) out.push(v);\nprint(out.join(','));",
                    Expect::Out("0,1,2,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,3"),
                ),
                case(
                    "set_duplicate_add_no_growth",
                    "let s = new Set();\nfor (let i = 0; i < 50; i++) s.add(i % 10);\nprint(s.size);\nlet out = [];\nfor (const v of s) out.push(v);\nprint(out.join(','));",
                    Expect::Out("10 0,1,2,3,4,5,6,7,8,9"),
                ),
                case(
                    "set_nan_and_zero",
                    "let s = new Set();\nfor (let i = 0; i < 30; i++) s.add(i);\ns.add(NaN);\ns.add(NaN);\ns.add(-0);\nprint(s.size);\nprint(s.has(NaN));\nprint(s.has(0));\nprint(s.has(-0));",
                    Expect::Out("31 true true true"),
                ),
                case(
                    "weakmap_object_keys",
                    "let a = {};\nlet b = {};\nlet wm = new WeakMap();\nwm.set(a, 1);\nprint(wm.get(a));\nprint(wm.has(b));\nprint(wm.delete(a));\nprint(wm.has(a));\nprint(wm.get(a));",
                    Expect::Out("1 false true false undefined"),
                ),
                case(
                    "weakmap_non_object_key_throws",
                    "let wm = new WeakMap();\ntry { wm.set(1, 2); print('no'); } catch (e) { print(e instanceof TypeError); }",
                    Expect::Out("true"),
                ),
                case(
                    "weakset_object_keys",
                    "let a = {};\nlet b = {};\nlet ws = new WeakSet();\nws.add(a);\nprint(ws.has(a));\nprint(ws.has(b));\nprint(ws.delete(a));\nprint(ws.has(a));",
                    Expect::Out("true false true false"),
                ),
                case(
                    "weakmap_many_entries",
                    "let wm = new WeakMap();\nlet keys = [];\nfor (let i = 0; i < 40; i++) { let o = {i: i}; keys.push(o); wm.set(o, i); }\nlet ok = true;\nfor (let i = 0; i < 40; i++) { if (wm.get(keys[i]) !== i) ok = false; }\nprint(ok);",
                    Expect::Out("true"),
                ),
                case(
                    "weakmap_get_primitive_returns_undefined",
                    "let wm = new WeakMap();\nprint(wm.get(1));\nprint(wm.has('x'));\nprint(wm.delete(null));",
                    Expect::Out("undefined false false"),
                ),
            ],
        );
    });
}

// ---------------------------------------------------------------------------
// A large build must stay linear: this is the performance regression net.
// ---------------------------------------------------------------------------

#[test]
fn map_index_large_build_is_linear() {
    with_binary("large_build_is_linear", |bin| {
        run_group(
            "large_build_is_linear",
            bin,
            &[
                case(
                    "build_4000_entries",
                    "let m = new Map();\nfor (let i = 0; i < 4000; i++) m.set(i, i * 2);\nprint(m.size);\nlet sum = 0;\nfor (let i = 0; i < 4000; i++) sum += m.get(i);\nprint(sum);\nprint(m.has(3999));\nprint(m.has(4000));\nprint(m.delete(0));\nprint(m.has(0));\nprint(m.size);",
                    // 4000 * 3999 = 15,996,000
                    Expect::Out("4000 15996000 true false true false 3999"),
                ),
                case(
                    "build_4000_string_keys",
                    "let m = new Map();\nfor (let i = 0; i < 4000; i++) m.set('k' + i, i);\nprint(m.size);\nlet sum = 0;\nfor (let i = 0; i < 4000; i += 97) sum += m.get('k' + i);\nprint(sum);\nprint(m.get('k3999'));\nprint(m.get('k4000'));",
                    // 0+97+...+3979 = 97 * (0+1+...+41) = 97*861 = 83517
                    Expect::Out("4000 83517 3999 undefined"),
                ),
                case(
                    "build_4000_set",
                    "let s = new Set();\nfor (let i = 0; i < 4000; i++) s.add(i);\nprint(s.size);\nlet hits = 0;\nfor (let i = 0; i < 4000; i++) if (s.has(i)) hits++;\nprint(hits);\nprint(s.has(4001));",
                    Expect::Out("4000 4000 false"),
                ),
                case(
                    "build_delete_readd_cycle",
                    "let m = new Map();\nfor (let i = 0; i < 1000; i++) m.set(i, i);\nfor (let round = 0; round < 3; round++) {\n  for (let i = 0; i < 1000; i++) m.delete(i);\n  for (let i = 0; i < 1000; i++) m.set(i, round);\n}\nprint(m.size);\nprint(m.get(0));\nprint(m.get(999));",
                    Expect::Out("1000 2 2"),
                ),
                case(
                    "many_maps_interleaved",
                    "let maps = [];\nfor (let k = 0; k < 20; k++) {\n  let m = new Map();\n  for (let i = 0; i < 100; i++) m.set(i, k * 1000 + i);\n  maps.push(m);\n}\nlet ok = true;\nfor (let k = 0; k < 20; k++) {\n  for (let i = 0; i < 100; i++) if (maps[k].get(i) !== k * 1000 + i) ok = false;\n}\nprint(ok);\nprint(maps.length);",
                    Expect::Out("true 20"),
                ),
                // `getOrInsert` is newer than node v22.24's Map: the expected
                // line is the *base* jx binary's answer on this same source
                // (the index must not change it), not a node answer.
                case(
                    "get_or_insert_large",
                    "let m = new Map();\nfor (let i = 0; i < 40; i++) m.set(i, i);\nprint(m.getOrInsert(5, 'x'));\nprint(m.getOrInsert(99, 'y'));\nprint(m.size);\nprint(m.get(99));",
                    Expect::Out("5 y 41 y"),
                ),
                case(
                    "gc_between_lookups",
                    "let m = new Map();\nfor (let i = 0; i < 500; i++) m.set('key' + i, i);\nlet keep = [];\nfor (let i = 0; i < 200; i++) keep.push({o: i});\nlet garbage = 0;\nfor (let round = 0; round < 40; round++) {\n  for (let i = 0; i < 1000; i++) { let t = {junk: [i, i + 1, 'x']}; garbage += t.junk.length; }\n}\nlet ok = true;\nfor (let i = 0; i < 500; i++) if (m.get('key' + i) !== i) ok = false;\nprint(ok);\nprint(m.size);\nprint(m.has('key499'));\nprint(m.has('key500'));\nlet n = 0;\nm.forEach(function (v, k) { if (k === 'key' + v) n++; });\nprint(n);\nprint(garbage);",
                    Expect::Out("true 500 true false 500 120000"),
                ),
            ],
        );
    });
}
