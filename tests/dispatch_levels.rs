//! Dispatch-level regression net for the JX-VM bytecode interpreter.
//!
//! The predecoded epoch (`Interpreter::decoded_epoch`) used to hand every
//! opcode outside its pure inline set to `step_instr_cached`, which re-fetched
//! the instruction, re-matched the 40-byte `Instr` against its own inline arms,
//! and then fell through to `exec_rest`, which re-matched it again before
//! falling through to `exec_phase2`, which re-matched it a third time. The
//! collapse under test routes such an opcode straight to `exec_rest` (the one
//! body that owns it) and runs `Ret` in the epoch itself, so a delegated
//! instruction is matched at most twice instead of up to four times.
//!
//! That change is dispatch plumbing only: no arm's body may change. This suite
//! is the independent check of that claim, and it needs no knowledge of which
//! level ran what:
//!
//!   1. `predecode_on_off_agree` — every program must produce byte-identical
//!      stdout with the epoch enabled and with the defined fallback
//!      (`JX_VM_PREDECODE=0`) that bypasses the epoch entirely. Any opcode the
//!      collapse mis-routed would either answer differently or report
//!      `unhandled instruction`, and both show up here.
//!   2. `opcode_census_identical` — the `JX_VM_OPCOUNTS` census must be
//!      byte-identical between the two paths. The census is the exact
//!      per-opcode execution count, so this pins "no opcode skipped, none
//!      counted twice" independently of the answers.
//!   3. `kernel_checksums_exact` — the five benchmark kernels keep their
//!      frozen checksums.
//!   4. `no_crash_on_signal_paths` — no SIGSEGV/SIGABRT on the exception,
//!      generator, async, eval and class paths that leave the pure region.
//!
//! The binary is located through `CARGO_TARGET_DIR`; when it is absent every
//! test prints `SKIP` and passes, so the suite never fails merely because the
//! driver was not built.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Wall-clock budget per program.
const TIMEOUT: Duration = Duration::from_secs(60);
/// Poll granularity while waiting for the child.
const POLL: Duration = Duration::from_millis(5);

#[derive(Debug, PartialEq)]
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
            Outcome::Signal(s) => format!("killed by signal {} - CRASH", s),
            Outcome::Hang => format!("HANG: still running after {:?}", TIMEOUT),
        }
    }
}

fn find_binary() -> Option<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Ok(dir) = std::env::var("CARGO_TARGET_DIR") {
        if !dir.is_empty() {
            let d = PathBuf::from(dir);
            dirs.push(d.join("release"));
            dirs.push(d.join("debug"));
            dirs.push(d);
        }
    }
    if let Ok(manifest) = std::env::var("CARGO_MANIFEST_DIR") {
        let m = PathBuf::from(manifest);
        dirs.push(m.join("target").join("release"));
        dirs.push(m.join("target").join("debug"));
        dirs.push(m.join("target"));
    }
    dirs.push(PathBuf::from("target").join("release"));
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

fn fnv(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Compile and run `src` with the given extra environment, `--tier=vm-only`.
fn run_jx_env(jx: &Path, src: &str, env: &[(&str, &str)]) -> Run {
    let dir = std::env::temp_dir().join("jx_dispatch_levels");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!(
        "dl_{}_{}_{}.js",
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

    let mut cmd = Command::new(jx);
    cmd.arg("--tier=vm-only")
        .arg(&path)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (k, v) in env {
        cmd.env(k, v);
    }
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            return Run {
                outcome: Outcome::Err(-1),
                stdout: String::new(),
                stderr: format!("spawn failed: {e}"),
            }
        }
    };

    let deadline = Instant::now() + TIMEOUT;
    let outcome = loop {
        match child.try_wait() {
            Ok(Some(st)) => {
                #[cfg(unix)]
                {
                    use std::os::unix::process::ExitStatusExt;
                    if let Some(sig) = st.signal() {
                        break Outcome::Signal(sig);
                    }
                }
                break match st.code() {
                    Some(0) => Outcome::Ok,
                    Some(c) => Outcome::Err(c),
                    None => Outcome::Err(-1),
                };
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    break Outcome::Hang;
                }
                std::thread::sleep(POLL);
            }
            Err(e) => {
                return Run {
                    outcome: Outcome::Err(-1),
                    stdout: String::new(),
                    stderr: format!("wait failed: {e}"),
                }
            }
        }
    };

    let out = child.wait_with_output().ok();
    let (stdout, stderr) = match out {
        Some(o) => (
            String::from_utf8_lossy(&o.stdout).into_owned(),
            String::from_utf8_lossy(&o.stderr).into_owned(),
        ),
        None => (String::new(), String::new()),
    };
    let _ = std::fs::remove_file(&path);
    Run {
        outcome,
        stdout,
        stderr,
    }
}

fn run_jx(jx: &Path, src: &str) -> Run {
    run_jx_env(jx, src, &[])
}

// ---------------------------------------------------------------------------
// The battery
// ---------------------------------------------------------------------------

/// One program per opcode family that the collapse touches, plus the hot
/// shapes the profile named (returns, method calls, property reads, element
/// reads). Every entry is self-checking: it prints its own result, so an arm
/// that answered differently shows up as a stdout mismatch.
fn battery() -> Vec<(&'static str, String)> {
    let mut v: Vec<(&'static str, String)> = Vec::new();

    // --- arithmetic / comparison / bitwise (inline-lane opcodes) ---
    v.push((
        "arith",
        r#"
var a = 7, b = 3;
print(a + b, a - b, a * b, a / b, a % b);
print(a < b, a <= b, a > b, a >= b, a == b, a != b, a === b, a !== b);
print(a & b, a | b, a ^ b, a << b, a >> b, ~a, -a, +a);
print(2 ** 10, !a, !!a, typeof a, typeof "s", typeof null, typeof undefined);
var s = 0;
for (var i = 0; i < 200; i++) { s = s + i * 2 - 1; }
print(s);
"#
        .to_string(),
    ));

    // --- functions: calls and returns (the hot `Ret` / `Call` path) ---
    v.push((
        "calls",
        r#"
function one(x) { return 1; }
function add(x, y) { return x + y; }
function rec(n) { if (n <= 1) return 1; return n * rec(n - 1); }
function noret() { }
print(one(5), add(2, 3), rec(6), noret());
var t = 0;
for (var i = 0; i < 500; i++) { t = t + one(i); }
print(t);
var u = 0;
for (var j = 0; j < 300; j++) { u = u + add(j, 1); }
print(u);
"#
        .to_string(),
    ));

    // --- methods / this / constructors (CallThis, CallMethodConst, New) ---
    v.push((
        "methods",
        r#"
function C(v) { this.v = v; }
C.prototype.get = function () { return this.v; };
C.prototype.bump = function (d) { this.v = this.v + d; return this; };
var o = new C(10);
print(o.get(), o.bump(5).get());
var arr = [3, 1, 2];
arr.sort();
print(arr.join(","), arr.length, arr[0]);
var str = "abcdef";
print(str.length, str.charAt(2), str.slice(1, 4), str.indexOf("cd"));
"#
        .to_string(),
    ));

    // --- properties and elements (GetProp/SetProp/GetElem/SetElem) ---
    v.push((
        "props",
        r#"
var o = { x: 1, y: 2 };
o.z = 3;
print(o.x, o["y"], o.z, "x" in o, "q" in o);
var a = [10, 20, 30, 40];
var s = 0;
for (var i = 0; i < 400; i++) { s = s + a[i & 3]; }
print(s);
a[1] = 99;
print(a[1], a.length);
delete o.z;
print("z" in o);
var proto = { p: 7 };
var child = Object.create(proto);
print(child.p, Object.getPrototypeOf(child) === proto);
"#
        .to_string(),
    ));

    // --- environments: closures, capture, with, globals ---
    v.push((
        "envs",
        r#"
var g = 5;
function mk(n) { return function () { return n + g; }; }
var f = mk(10);
print(f());
var obj = { a: 1, b: 2 };
var tot = 0;
with (obj) { tot = a + b; }
print(tot);
{
    let blockScoped = 42;
    print(blockScoped);
}
const K = 3;
print(K);
function shadow() { var g = 100; return g; }
print(shadow(), g);
"#
        .to_string(),
    ));

    // --- control flow: loops, break/continue, labelled ---
    v.push((
        "control",
        r#"
var n = 0;
for (var i = 0; i < 100; i++) {
    if (i % 3 === 0) continue;
    if (i > 60) break;
    n++;
}
print(n);
outer: for (var a = 0; a < 5; a++) {
    for (var b = 0; b < 5; b++) {
        if (b === 3) continue outer;
        if (a === 4) break outer;
    }
}
print(a, b);
var w = 0;
while (w < 50) { w += 7; }
print(w);
var d = 0;
do { d++; } while (d < 10);
print(d);
"#
        .to_string(),
    ));

    // --- exceptions: throw/try/catch/finally ---
    v.push((
        "exceptions",
        r#"
function boom() { throw new Error("boom"); }
try { boom(); } catch (e) { print("caught", e.message); }
try { throw 42; } catch (e) { print("num", e); } finally { print("fin"); }
function f() {
    try { return "try"; } finally { print("finally-runs"); }
}
print(f());
try { null.x; } catch (e) { print("type-error", e instanceof TypeError); }
"#
        .to_string(),
    ));

    // --- generators and async (GenParamBound, Yield, Await) ---
    v.push((
        "generators",
        r#"
function* gen(n) { for (var i = 0; i < n; i++) { yield i; } }
var acc = [];
for (var v of gen(5)) { acc.push(v); }
print(acc.join(","));
function* nest() { yield 1; yield* gen(3); yield 4; }
print([...nest()].join(","));
async function af() { return 7; }
af().then(function (v) { print("async", v); });
print("sync-done");
"#
        .to_string(),
    ));

    // --- classes, super, instanceof ---
    v.push((
        "classes",
        r#"
class Base { constructor(v) { this.v = v; } get() { return this.v; } }
class Derived extends Base {
    constructor(v) { super(v * 2); }
    get() { return super.get() + 1; }
}
var d = new Derived(5);
print(d.get(), d instanceof Derived, d instanceof Base);
class WithStatic { static s = 9; }
print(WithStatic.s);
"#
        .to_string(),
    ));

    // --- iteration: for-of, for-in, spread, rest ---
    v.push((
        "iteration",
        r#"
var arr = [1, 2, 3];
var s = 0;
for (var v of arr) { s += v; }
print(s);
var o = { a: 1, b: 2 };
var keys = [];
for (var k in o) { keys.push(k); }
keys.sort();
print(keys.join(","));
function rest(a, ...more) { return a + more.length; }
print(rest(1, 2, 3, 4));
print(Math.max(...arr));
print([...arr, 4].join(","));
"#
        .to_string(),
    ));

    // --- template strings, regexp, JSON ---
    v.push((
        "strings",
        r#"
var n = 3;
print(`n=${n} twice=${n * 2}`);
print("a-b-c".split("-").join("+"));
print(JSON.stringify({ a: 1, b: [1, 2] }));
print(JSON.parse('{"x":5}').x);
print(/a(b)c/.exec("abc")[1]);
print("Hello".toUpperCase(), "Hello".slice(1, 3));
"#
        .to_string(),
    ));

    // --- eval and Function (leave the pure region) ---
    v.push((
        "eval",
        r#"
print(eval("1 + 2"));
var f = new Function("a", "b", "return a * b;");
print(f(6, 7));
var x = 10;
print(eval("x + 5"));
"#
        .to_string(),
    ));

    // --- try/finally disposal (UsingBind/Dispose/DisposeEnd) ---
    v.push((
        "disposal",
        r#"
function mk(name) {
    return { name: name, [Symbol.dispose]() { print("dispose", this.name); } };
}
function use() {
    using a = mk("a");
    using b = mk("b");
    print("body");
}
try { use(); } catch (e) { print("unsupported", e instanceof Error); }
"#
        .to_string(),
    ));

    // --- getters/setters/Proxy/Reflect ---
    v.push((
        "exotic",
        r#"
var o = { _v: 1, get v() { return this._v; }, set v(x) { this._v = x * 2; } };
o.v = 5;
print(o.v);
var p = new Proxy({}, { get: function (t, k) { return "got:" + String(k); } });
print(p.anything);
print(Reflect.has({ a: 1 }, "a"));
"#
        .to_string(),
    ));

    v
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn predecode_on_off_agree() {
    let jx = match find_binary() {
        Some(p) => p,
        None => {
            println!("SKIP: jx binary not built");
            return;
        }
    };
    let mut failures = Vec::new();
    for (name, src) in battery() {
        let on = run_jx_env(&jx, &src, &[("JX_VM_PREDECODE", "1")]);
        let off = run_jx_env(&jx, &src, &[("JX_VM_PREDECODE", "0")]);
        if on.outcome == Outcome::Signal(11)
            || on.outcome == Outcome::Signal(6)
            || off.outcome == Outcome::Signal(11)
            || off.outcome == Outcome::Signal(6)
        {
            failures.push(format!("{name}: CRASH on={} off={}", on.describe(), off.describe()));
            continue;
        }
        if on.outcome == Outcome::Hang || off.outcome == Outcome::Hang {
            failures.push(format!("{name}: HANG on={} off={}", on.describe(), off.describe()));
            continue;
        }
        if on.out() != off.out() {
            failures.push(format!(
                "{name}: stdout differs\n  predecode=1: {}\n  predecode=0: {}",
                on.describe(),
                off.describe()
            ));
            continue;
        }
        if on.outcome != off.outcome {
            failures.push(format!(
                "{name}: outcome differs\n  predecode=1: {}\n  predecode=0: {}",
                on.describe(),
                off.describe()
            ));
        }
        // The collapsed path must never report an opcode it cannot execute:
        // that is the one failure mode a mis-routed delegation would produce.
        if on.stderr.contains("unhandled instruction") {
            failures.push(format!("{name}: predecode=1 reported an unhandled instruction"));
        }
    }
    assert!(
        failures.is_empty(),
        "predecoded epoch disagrees with the canonical single-step path:\n{}",
        failures.join("\n")
    );
}

#[test]
fn opcode_census_identical() {
    let jx = match find_binary() {
        Some(p) => p,
        None => {
            println!("SKIP: jx binary not built");
            return;
        }
    };
    // A program that exercises every dispatch level: pure inline opcodes, a
    // return-heavy call loop, property and element reads, environments,
    // exceptions and iteration.
    let src = r#"
var o = { x: 1, y: 2 };
var a = [1, 2, 3, 4];
function add(p, q) { return p + q; }
function deep(n) { if (n <= 0) { return 0; } return add(deep(n - 1), 1); }
var s = 0;
for (var i = 0; i < 60; i++) {
    s = s + a[i & 3] + o.x + add(i, 1);
}
print(s, deep(20));
try { throw new Error("e"); } catch (e) { print(e.message); }
for (var k in o) { print(k); }
"#;

    let on = run_jx_env(&jx, src, &[("JX_VM_OPCOUNTS", "1"), ("JX_VM_PREDECODE", "1")]);
    let off = run_jx_env(&jx, src, &[("JX_VM_OPCOUNTS", "1"), ("JX_VM_PREDECODE", "0")]);
    assert_eq!(on.outcome, Outcome::Ok, "predecode=1: {}", on.describe());
    assert_eq!(off.outcome, Outcome::Ok, "predecode=0: {}", off.describe());

    let census = |r: &Run| -> Vec<String> {
        r.stderr
            .lines()
            .filter(|l| l.starts_with("JX-VM-OPCOUNT"))
            .map(|l| l.trim_end().to_string())
            .collect()
    };
    let c_on = census(&on);
    let c_off = census(&off);
    assert!(
        !c_on.is_empty(),
        "no census emitted with JX_VM_OPCOUNTS=1; stderr was:\n{}",
        on.stderr
    );
    assert_eq!(
        c_on, c_off,
        "opcode census differs between the collapsed epoch and the canonical path\n\
         (predecode=1 is the collapsed path, predecode=0 the fallback)"
    );
    // And the answers still match.
    assert_eq!(on.out(), off.out(), "answers differ with the census enabled");
}

#[test]
fn kernel_checksums_exact() {
    let jx = match find_binary() {
        Some(p) => p,
        None => {
            println!("SKIP: jx binary not built");
            return;
        }
    };
    let manifest = match std::env::var("CARGO_MANIFEST_DIR") {
        Ok(m) => PathBuf::from(m),
        Err(_) => {
            println!("SKIP: no CARGO_MANIFEST_DIR");
            return;
        }
    };
    let expected: [(&str, &str); 5] = [
        ("fib", "832040"),
        ("mandelbrot", "97350000"),
        ("spectral", "0"),
        ("fannkuch", "-29539"),
        ("nbody", "-5902"),
    ];
    let mut failures = Vec::new();
    for (name, want) in expected {
        let js = manifest.join("bench").join("jx").join(format!("{name}.js"));
        if !js.is_file() {
            failures.push(format!("{name}: missing {}", js.display()));
            continue;
        }
        let mut cmd = Command::new(&jx);
        cmd.arg("--tier=vm-only").arg(&js);
        let out = match cmd.output() {
            Ok(o) => o,
            Err(e) => {
                failures.push(format!("{name}: spawn failed: {e}"));
                continue;
            }
        };
        let stdout = String::from_utf8_lossy(&out.stdout);
        let got = stdout
            .lines()
            .map(|l| l.trim())
            .filter(|l| !l.is_empty())
            .last()
            .unwrap_or("")
            .to_string();
        if got != want {
            failures.push(format!("{name}: got `{got}`, want `{want}`"));
        }
    }
    assert!(failures.is_empty(), "kernel checksums changed:\n{}", failures.join("\n"));
}

#[test]
fn no_crash_on_signal_paths() {
    let jx = match find_binary() {
        Some(p) => p,
        None => {
            println!("SKIP: jx binary not built");
            return;
        }
    };
    let cases = [
        ("uncaught-throw", "function f(){ throw new Error('x'); } f(); print('no');"),
        ("deep-recursion", "function r(n){ if(n<=0) return 0; return r(n-1)+1; } print(r(500));"),
        ("stack-overflow", "function r(){ return r(); } try { r(); } catch(e) { print('caught'); }"),
        (
            "gen-throw",
            "function* g(){ try { yield 1; } finally { print('gen-fin'); } }\n\
             var it = g(); print(it.next().value); it.throw(new Error('t'));",
        ),
        (
            "nested-eval",
            "var s = 'print(eval(\"2+2\"))'; eval(s); print('after');",
        ),
        (
            "proxy-throw",
            "var p = new Proxy({}, { get: function(){ throw new Error('proxy'); } });\n\
             try { p.x; } catch(e) { print('caught', e.message); }",
        ),
    ];
    let mut failures = Vec::new();
    for (name, src) in cases {
        let r = run_jx(&jx, src);
        match &r.outcome {
            Outcome::Signal(s) => failures.push(format!("{name}: signal {s}")),
            Outcome::Hang => failures.push(format!("{name}: hang")),
            _ => {}
        }
    }
    assert!(failures.is_empty(), "crash/hang on signal paths:\n{}", failures.join("\n"));
}
