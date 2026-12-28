//! Register-file recycle: end-to-end differential matrix.
//!
//! The call path now fills a recycled register file by writing each slot
//! exactly once (parameters first, then the Undefined tail) instead of
//! cloning the receiver/arguments through a stack temporary and dropping
//! them again, and the pooled buffer is reused across calls. None of that
//! may change what a program observes — every expectation below is the
//! **node (V8)** answer for the same source, not a snapshot of jx.
//!
//! The cases that matter most for safety are the ones where a `Value` that
//! lives in a callee register file stays observable *after* the call has
//! returned and other calls have recycled register buffers:
//!
//! * `generator_observes_register_after_resume` / `generator_register_survives_call_churn`
//!   — a generator resumes and reads a register written before the `yield`;
//! * `arguments_object_survives_call_churn` — the arguments exotic keeps its
//!   own copies while unrelated calls churn through the register pool;
//! * `rest_is_independent` — the retained argument list and the parameter
//!   register must be independent owners.
//!
//! A program killed by a signal fails; a program still running at the
//! deadline fails; a clean non-zero exit fails. If the `jx` binary is not
//! present every test prints `SKIP` and returns, so `cargo test` never fails
//! merely because the binary was not built.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Wall-clock budget per program (the heaviest case makes 22k calls).
const TIMEOUT: Duration = Duration::from_secs(60);
const POLL: Duration = Duration::from_millis(5);

#[derive(Debug)]
enum Outcome { Ok, Err(i32), Signal(i32), Hang }

struct Run { outcome: Outcome, stdout: String, stderr: String }

impl Run {
    fn out(&self) -> String {
        self.stdout.lines().map(|l| l.trim_end()).collect::<Vec<_>>().join(" ")
    }
    fn describe(&self) -> String {
        match &self.outcome {
            Outcome::Ok => format!("exited 0, printed `{}`", self.out()),
            Outcome::Err(c) => {
                let first = self.stderr.lines().next().unwrap_or("").trim().to_string();
                if first.is_empty() { format!("exited {} (clean error)", c) }
                else { format!("exited {}: {}", c, first) }
            }
            Outcome::Signal(s) => format!("killed by signal {} — CRASH", s),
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
            if p.is_file() { return Some(p); }
        }
    }
    None
}

fn fnv(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.as_bytes() { h ^= *b as u64; h = h.wrapping_mul(0x0000_0100_0000_01b3); }
    h
}

fn run_jx(jx: &Path, src: &str) -> Run {
    let dir = std::env::temp_dir().join("jx_regrecycle_fast");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!("r_{}_{}_{}.js", std::process::id(), n, fnv(src)));
    if std::fs::write(&path, src).is_err() {
        return Run { outcome: Outcome::Err(-1), stdout: String::new(),
                     stderr: "could not write scratch file".to_string() };
    }
    let run = spawn(jx, &path);
    let _ = std::fs::remove_file(&path);
    run
}

fn spawn(jx: &Path, path: &Path) -> Run {
    let mut child = match Command::new(jx).arg(path)
        .stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()
    {
        Ok(c) => c,
        Err(e) => return Run { outcome: Outcome::Err(-1), stdout: String::new(),
                              stderr: format!("could not spawn jx: {}", e) },
    };
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                use std::io::Read;
                let mut stdout = String::new();
                if let Some(mut s) = child.stdout.take() { let _ = s.read_to_string(&mut stdout); }
                let mut stderr = String::new();
                if let Some(mut s) = child.stderr.take() { let _ = s.read_to_string(&mut stderr); }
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
                    return Run { outcome: Outcome::Hang, stdout: String::new(), stderr: String::new() };
                }
                std::thread::sleep(POLL);
            }
            Err(e) => return Run { outcome: Outcome::Err(-1), stdout: String::new(),
                                 stderr: format!("wait failed: {}", e) },
        }
    }
}

/// Every call form the register-file recycle touches, with the node answer.
const CASES: &[(&str, &str, &str)] = &[
    // ---- plain_call ----
    ("plain_call",
     r#"
function add(a, b) { return a + b; }
var s = 0;
for (var i = 0; i < 5; i++) { s = add(s, i); }
print(add(2, 3) + ":" + s);
"#,
     "5:10"),
    // ---- method_call_this ----
    ("method_call_this",
     r#"
var o = { v: 10, get: function () { return this.v; } };
function callIt(f) { return f(); }
print(o.get() + ":" + callIt(function () { return this === undefined; }));
"#,
     "10:false"),
    // ---- constructor_this ----
    ("constructor_this",
     r#"
function Point(x, y) { this.x = x; this.y = y; }
Point.prototype.sum = function () { return this.x + this.y; };
var p = new Point(3, 4);
print(p.sum() + ":" + (p instanceof Point));
"#,
     "7:true"),
    // ---- call_apply_bind ----
    ("call_apply_bind",
     r#"
function f(a, b) { return this.base + a + b; }
var recv = { base: 100 };
print(f.call(recv, 1, 2) + ":" + f.apply(recv, [3, 4]) + ":" + f.bind(recv, 5)(6));
"#,
     "103:107:111"),
    // ---- arguments_mapped ----
    ("arguments_mapped",
     r#"
function f(a) { arguments[0] = 9; return a; }
print(f(1));
"#,
     "9"),
    // ---- arguments_unmapped_strict ----
    ("arguments_unmapped_strict",
     r#"
function g(a) { "use strict"; arguments[0] = 9; return a; }
print(g(1));
"#,
     "1"),
    // ---- rest_is_independent ----
    ("rest_is_independent",
     r#"
function f(a) { var rest = [].slice.call(arguments, 1); a = "changed"; return rest[0] + "|" + a; }
var s = "orig";
print(f(s, s) + ":" + s);
"#,
     "orig|changed:orig"),
    // ---- rest_param ----
    ("rest_param",
     r#"
function r(a, ...xs) { return a + ":" + xs.join(","); }
print(r(1, 2, 3) + ":" + r(1));
"#,
     "1:2,3:1:"),
    // ---- spread_call ----
    ("spread_call",
     r#"
function s3(a, b, c) { return a + b + c; }
var arr = [1, 2, 3];
print(s3(...arr) + ":" + Math.max(...arr));
"#,
     "6:3"),
    // ---- generator_observes_register_after_resume ----
    ("generator_observes_register_after_resume",
     r#"
function* g() {
  var a = "alpha";
  var s = yield a;
  var b = a + "/" + s;
  var t = yield b;
  return b + "/" + t + "/" + a;
}
var it = g();
var r1 = it.next();
var r2 = it.next("beta");
var r3 = it.next("gamma");
print(r1.value + ":" + r2.value + ":" + r3.value + ":" + r3.done);
"#,
     "alpha:alpha/beta:alpha/beta/gamma/alpha:true"),
    // ---- generator_chain_strings ----
    ("generator_chain_strings",
     r#"
function* str(i) { yield "s" + i; return "r" + i; }
function drive() {
  var out = [];
  for (var i = 0; i < 4; i++) {
    var it = str(i);
    out.push(it.next().value);
    out.push(it.next().value);
  }
  return out.join(",");
}
print(drive());
"#,
     "s0,r0,s1,r1,s2,r2,s3,r3"),
    // ---- closure_captures ----
    ("closure_captures",
     r#"
var fs = [];
for (var i = 0; i < 3; i++) {
  (function (k) { fs.push(function () { return k; }); })(i);
}
var out = [];
for (var j = 0; j < fs.length; j++) { out.push(fs[j]()); }
print(out.join(","));
"#,
     "0,1,2"),
    // ---- throw_through_call ----
    ("throw_through_call",
     r#"
function inner(x) { if (x) { throw new Error("boom" + x); } return "ok"; }
function middle(x) { return inner(x); }
function outer(x) { try { return middle(x); } catch (e) { return "caught:" + e.message; } }
print(outer(0) + ":" + outer(7));
"#,
     "ok:caught:boom7"),
    // ---- recursion ----
    ("recursion",
     r#"
function fib(n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }
function fact(n) { return n <= 1 ? 1 : n * fact(n - 1); }
print(fib(12) + ":" + fact(6));
"#,
     "144:720"),
    // ---- this_binding_matrix ----
    ("this_binding_matrix",
     r#"
function sloppy() { return typeof this; }
function strict() { "use strict"; return typeof this; }
var prim = "x";
print(sloppy() + ":" + strict() + ":" + strict.call(prim) + ":" + sloppy.call(prim));
"#,
     "object:undefined:string:object"),
    // ---- string_receiver_builtin ----
    ("string_receiver_builtin",
     r#"
function up(s) { return s.toUpperCase(); }
print(up("abc") + ":" + "abc".length);
"#,
     "ABC:3"),
    // ---- many_calls_strings ----
    ("many_calls_strings",
     // `r##"…"##`: the JS below contains `"#`, which would close an `r#"…"`
     // raw string early (E0765/parse errors at this point).
     r##"
function tag(a, b) { return a + "#" + b; }
var acc = 0;
for (var i = 0; i < 20000; i++) { acc += tag("a" + (i & 3), "b" + (i & 7)).length; }
print(acc);
"##,
     "100000"),
    // ---- call_after_call_keeps_arguments ----
    ("call_after_call_keeps_arguments",
     r#"
function outer(n) {
  var keep = [];
  for (var i = 0; i < n; i++) {
    keep.push((function (x, y) { return [x, y, arguments.length]; })("v" + i, i));
  }
  return keep.length + ":" + keep[0].join("/") + ":" + keep[n - 1].join("/");
}
print(outer(3));
"#,
     "3:v0/0/2:v2/2/2"),
    // ---- nested_calls_gc_stress ----
    ("nested_calls_gc_stress",
     r#"
function mk(i) { return { id: "id" + i, next: null }; }
function link(a, b) { b.next = a; return b; }
var head = null;
for (var i = 0; i < 2000; i++) { head = link(head, mk(i)); }
var count = 0;
var p = head;
while (p !== null) { count++; p = p.next; }
print(count + ":" + head.id);
"#,
     "2000:id1999"),
    // ---- generator_register_survives_call_churn ----
    ("generator_register_survives_call_churn",
     r#"
function* keeper() {
  var a = "keep-me-" + 1;
  yield a;
  var b = a;
  return b + "|" + a.length;
}
function churn(n) {
  var s = "";
  for (var i = 0; i < n; i++) { s = ("x" + i).slice(0, 2); }
  return s;
}
var it = keeper();
it.next();
churn(5000);
print(it.next().value);
"#,
     "keep-me-1|9"),
    // ---- arguments_object_survives_call_churn ----
    ("arguments_object_survives_call_churn",
     r#"
function makeArgs() {
  var out;
  (function () { out = arguments; })("s1", "s2");
  return out;
}
var a = makeArgs();
for (var i = 0; i < 5000; i++) { (function (x) { return x; })("junk" + i); }
print(a[0] + ":" + a[1] + ":" + a.length);
"#,
     "s1:s2:2"),
];

#[test]
fn call_matrix_matches_node() {
    let Some(jx) = find_binary() else {
        println!("SKIP: no `jx` binary (build it with `cargo build --bin jx`)");
        return;
    };
    let mut failures: Vec<String> = Vec::new();
    for (name, src, want) in CASES {
        let run = run_jx(&jx, src);
        let got = run.out();
        if !matches!(run.outcome, Outcome::Ok) || got != *want {
            failures.push(format!("{name}: expected `{want}`, got {} — source:\n{src}", run.describe()));
        }
    }
    assert!(failures.is_empty(), "{} of {} cases disagree with node:\n\n{}",
            failures.len(), CASES.len(), failures.join("\n\n"));
}

/// The same program run twice must agree: a recycled register buffer may
/// never carry a value from the previous call (that would show up as
/// nondeterminism, and as a wrong answer when the stale value is a `Value`
/// that no longer owns what it claims to).
#[test]
fn repeated_runs_are_deterministic() {
    let Some(jx) = find_binary() else {
        println!("SKIP: no `jx` binary (build it with `cargo build --bin jx`)");
        return;
    };
    for (name, src, want) in CASES {
        let first = run_jx(&jx, src).out();
        let second = run_jx(&jx, src).out();
        assert_eq!(first, second, "{name}: nondeterministic output");
        assert_eq!(first, *want, "{name}: disagrees with node");
    }
}
