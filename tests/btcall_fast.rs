//! Regression suite for **calling a builtin value** — the extracted-method
//! pattern `const f = Math.max; f(a, b)` (and `const f = [].push; f.call(a, x)`).
//!
//! # Why this file exists
//!
//! A measured report claimed that calling a builtin *value* was ~1000x slower
//! than calling the same builtin through a property (`Math.max(a, b)`), and
//! that the cost was Shape-clone churn on the `Value::BuiltinMethod` callee
//! path. Profiling the current binary did **not** reproduce that inside the
//! VM: with `--tier=vm-only` an extracted builtin call costs the same as a
//! plain guest-closure call (1.3-1.8 us) and the property form is, if
//! anything, the slower of the two. What the profile *did* show is the
//! driver's granular Tier-1 fallback (`JX-GRANULAR-FALLBACK ... ->
//! per-function native (verified bytecode)`) serialising every bytecode
//! operation through `vm_op_inner`, which is 6-45x slower than the interpreter
//! on exactly these workloads and applies to the property form as well. That
//! is a driver/baseline problem, not an interpreter one.
//!
//! What is left here is the part that *is* this crate's business and must
//! never regress: the **semantics** of an extracted builtin, plus a cheap
//! relative guard that fails if the extracted call ever becomes
//! pathologically slower than the property call again.
//!
//! # How it is checked
//!
//! Every case is run through the real `jx` binary **and** through `node` (the
//! oracle) on identical source, and only the outcomes are compared. Expected
//! values are never copied out of `jx`'s own output. The comparison line is
//! `label = <value>` for a normal completion and `label ! <ErrorName>` for a
//! throw, so engine-specific error *messages* do not matter but "threw" versus
//! "returned" and the error *class* do.
//!
//! The `this` binding is the subtle trap this file is built around: an
//! extracted prototype method has no receiver, so it must behave exactly as
//! the specification says — `const f = String.prototype.toUpperCase; f()` is a
//! TypeError (nullish receiver), `f.call("ab")` is `"AB"`, and
//! `const p = [].push; p(1)` is a TypeError rather than a write to some
//! invented receiver. A fast path that quietly substituted the method's
//! original holder as `this` would pass a timing test and fail every one of
//! these cases, which is the point.
//!
//! Coverage: `Math.*`, `Array.prototype.*` and `String.prototype.*` extracted
//! into locals, `.call`/`.apply`/`bind`, spread arguments, bare (receiverless)
//! calls that must throw, a frozen receiver that must throw, callbacks passed
//! as builtin values (`[1,-2,3].map(abs)`), and extracted builtins reached
//! through an array element, an object field, a comma expression, a ternary, a
//! closure capture, a class method, and a recursive function.
//!
//! Both execution lanes are compared: the default (hybrid) lane and
//! `--tier=vm-only` (the verified bytecode VM alone). A third test pins the
//! fail-closed behaviour of `--tier=metal-only`, which must refuse an
//! extracted builtin with a clean non-zero exit rather than crash or guess.
//!
//! The binary is located via `CARGO_TARGET_DIR` (then `target/debug`); `node`
//! on `PATH`. Either missing prints `SKIP` and returns, so a checkout without
//! a built binary or without node never fails on infrastructure.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Wall-clock budget per program; the suite is 73 tiny cases.
const TIMEOUT: Duration = Duration::from_secs(60);
/// Poll granularity while waiting for a child.
const POLL: Duration = Duration::from_millis(5);

/// Shared prelude. `errName` reaches the error class without depending on the
/// message, and is written so a weird thrown value cannot itself throw.
const PRELUDE: &str = r#"// Written with explicit branches and NO `&&` / `||`: the name of a thrown
// value must not depend on logical-operator short-circuiting, which this
// suite is not here to test (and which the VM lane currently gets wrong for
// falsy left operands — see STATUS.md section 6).
function errName(e){
  if (e === null) { return "null"; }
  if (e === undefined) { return "undefined"; }
  var t = typeof e;
  if (t === "object") {
    var c = e.constructor;
    if (c) { var nm = c.name; if (nm) { return nm; } }
    return t;
  }
  return t;
}
function t(label, f){ try { print(label + " = " + f()); } catch (e) { print(label + " ! " + errName(e)); } }
"#;

/// The extracted-builtin forms every engine must agree on.
///
/// These are declared once, at the top of the program, so a call can never be
/// mistaken for a fresh property read.
const DECLS: &str = r#"const max = Math.max;
const min = Math.min;
const floor = Math.floor;
const abs = Math.abs;
const sqrt = Math.sqrt;
const pow = Math.pow;
const round = Math.round;
const push = [].push;
const slice = Array.prototype.slice;
const join = Array.prototype.join;
const indexOf = Array.prototype.indexOf;
const map = Array.prototype.map;
const filter = Array.prototype.filter;
const toUpper = String.prototype.toUpperCase;
const toLower = String.prototype.toLowerCase;
const strSlice = String.prototype.slice;
const charAt = String.prototype.charAt;
const concat = Array.prototype.concat;
const stringify = JSON.stringify;
const parseIntel = parseInt;
const isInteger = Number.isInteger;
const isArray = Array.isArray;
const fromCharCode = String.fromCharCode;
const keys = Object.keys;
const flat = Array.prototype.flat;
const toStr = Object.prototype.toString;
const hasOwn = Object.prototype.hasOwnProperty;
const splice = Array.prototype.splice;
const sort = Array.prototype.sort;
const rev = Array.prototype.reverse;
const A = Array;
const O = Object;
const S = String;
const N = Number;
const B = Boolean;
const gt = Date.prototype.getTime;
const reduce = Array.prototype.reduce;
"#;

/// (label, body) — the body is spliced into `t(label, function () { body })`.
const CASES: &[(&str, &str)] = &[
    ("max.ext 2", "return max(3, 9);"),
    ("max.ext 3", "return max(3, 9, 4);"),
    ("max.ext 1", "return max(3);"),
    ("max.ext 0", "return max();"),
    ("max.ext float", "return max(1.25, 1.5);"),
    ("max.ext neg", "return max(-3, -9);"),
    ("max.prop float", "return Math.max(2.5, 2.25);"),
    ("min.ext", "return min(4, 2, 8);"),
    ("floor.ext", "return floor(3.87);"),
    ("floor.ext neg", "return floor(-3.2);"),
    ("abs.ext", "return abs(-4.5);"),
    ("sqrt.ext", "return sqrt(16);"),
    ("pow.ext", "return pow(2, 10);"),
    ("round.ext", "return round(2.5);"),
    ("max.ext spread", "const a = [1, 9, 3]; return max(...a);"),
    ("max.ext apply", "return max.apply(null, [7, 8]);"),
    ("max.ext call", "return max.call(null, 4, 6);"),
    ("max.ext bind", "const b = max.bind(null, 100); return b(5, 200);"),
    ("max.ext typeof", "return typeof max;"),
    ("max.ext length", "return max.length;"),
    ("max.ext new throws", "return new max(1, 2);"),
    ("push.call", "const a = [1]; const r = push.call(a, 2, 3); return r + \"/\" + a.join(\",\");"),
    ("push.apply", "const a = [1]; push.apply(a, [4, 5]); return a.join(\",\");"),
    ("push.bare throws", "return push(1, 2);"),
    ("push.call.prim throws", "const a = 5; return push.call(a, 1);"),
    ("push.call.frozen throws", "const a = Object.freeze([1]); return push.call(a, 2);"),
    ("slice.call", "return slice.call([1, 2, 3, 4], 1, 3).join(\",\");"),
    ("slice.call.stringview", "return slice.call(\"abcdef\", 2, 4).join(\",\");"),
    ("join.call", "return join.call([1, 2, 3], \"-\");"),
    ("indexOf.call", "return indexOf.call([1, 2, 3], 2);"),
    ("indexOf.call.miss", "return indexOf.call([1, 2, 3], 99);"),
    ("map.call", "return map.call([1, 2, 3], function(x){ return x * 2; }).join(\",\");"),
    ("filter.call", "return filter.call([1, 2, 3, 4], function(x){ return x % 2 === 0; }).join(\",\");"),
    ("flat.call", "return flat.call([1, [2, [3]]], 2).join(\",\");"),
    ("concat.call", "return concat.call([1], [2], [3]).join(\",\");"),
    ("toUpper.call", "return toUpper.call(\"ab\");"),
    ("toLower.call", "return toLower.call(\"AB\");"),
    ("strSlice.call", "return strSlice.call(\"hello\", 1, 3);"),
    ("charAt.call", "return charAt.call(\"xyz\", 2);"),
    ("toUpper.bare throws", "return toUpper();"),
    ("toUpper.call.number", "return toUpper.call(5);"),
    ("stringify.ext", "return stringify({ a: 1, b: [2, 3] });"),
    ("parseInt.ext", "return parseIntel(\"ff\", 16);"),
    ("isInteger.ext", "return isInteger(3);"),
    ("isInteger.ext false", "return isInteger(3.5);"),
    ("isArray.ext", "return isArray([1]);"),
    ("fromCharCode.ext", "return fromCharCode(65, 66);"),
    ("keys.ext", "return keys({ a: 1, b: 2 }).join(\",\");"),
    ("ext.in.array", "const a = [max]; return a[0](2, 7);"),
    ("ext.in.object", "const o = { m: max }; return o.m(2, 7);"),
    ("ext.comma", "return (0, max)(2, 7);"),
    ("ext.ternary", "const f = 1 ? max : min; return f(2, 7);"),
    ("ext.closure.capture", "const f = function(){ return max(8, 3); }; return f();"),
    ("ext.arg.callback", "return [1, -2, 3].map(abs).join(\",\");"),
    ("ext.reassign", "let f = max; f = min; return f(2, 7);"),
    ("ext.class.method", "class C { m() { const f = max; return f(1, 2); } } return new C().m();"),
    ("ext.recursive", "function go(n) { const f = max; if (n <= 1) { return f(n, 0); } return f(n, go(n - 1)); } return go(5);"),
    ("ext.this.class", "class C { constructor() { this.v = 7; } get(){ const f = map; return f.call([1], function(x){ return x + 1; }).join(\",\"); } } return new C().get();"),
    ("ext.loop", "let s = 0; for (let i = 0; i < 5; i++) { s += max(i, 2); } return s;"),
    ("ext.strict.bare", "\"use strict\"; return toUpper();"),
    ("push.in.object", "const o = { push: push }; return o.push(9);"),
    ("objToString.call", "return toStr.call([1]);"),
    ("hasOwn.call", "return hasOwn.call({ a: 1 }, \"a\");"),
    ("splice.call", "const a = [1,2,3]; splice.call(a, 1, 1); return a.join(\",\");"),
    ("sort.call", "const a = [3,1,2]; sort.call(a); return a.join(\",\");"),
    ("reverse.call", "const a = [1,2]; rev.call(a); return a.join(\",\");"),
    ("Array.ctor.value", "return A(1, 2).length;"),
    ("Object.ctor.value", "return typeof O();"),
    ("String.ctor.value", "return S(12);"),
    ("Number.ctor.value", "return N(\"7\") + 1;"),
    ("Boolean.ctor.value", "return B(0);"),
    ("Date.ctor.method.ext", "const d = new Date(0); return gt.call(d);"),
    ("reduce.call", "return reduce.call([1,2,3], function(a, b){ return a + b; });"),
];

/// The differential program, identical for both engines.
fn program() -> String {
    let mut s = String::from(PRELUDE);
    s.push_str(DECLS);
    for (label, body) in CASES {
        s.push_str(&format!("t(\"{}\", function () {{ {} }});\n", label, body));
    }
    s
}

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
    fn out(&self) -> String {
        self.stdout
            .lines()
            .map(|l| l.trim_end())
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn describe(&self) -> String {
        match &self.outcome {
            Outcome::Ok => "exited 0".to_string(),
            Outcome::Err(c) => {
                let first = self.stderr.lines().next().unwrap_or("").trim().to_string();
                if first.is_empty() {
                    format!("exited {} (clean error)", c)
                } else {
                    format!("exited {}: {}", c, first)
                }
            }
            Outcome::Signal(s) => format!("killed by signal {} - CRASH", s),
            Outcome::Hang => "HANG: still running".to_string(),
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

fn find_node() -> Option<PathBuf> {
    for d in std::env::var("PATH").unwrap_or_default().split(':') {
        if d.is_empty() {
            continue;
        }
        let p = PathBuf::from(d).join("node");
        if p.is_file() {
            return Some(p);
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

/// Write `src` to a per-call-unique scratch file and run `bin` on it.
fn run_source(bin: &Path, src: &str, tag: &str, extra: &[&str]) -> Run {
    let dir = std::env::temp_dir().join("jx_btcall");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!(
        "{}_{}_{}_{}.js",
        tag,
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
    let run = spawn(bin, &path, extra);
    let _ = std::fs::remove_file(&path);
    run
}

fn spawn(bin: &Path, path: &Path, extra: &[&str]) -> Run {
    let mut cmd = Command::new(bin);
    for a in extra {
        cmd.arg(a);
    }
    cmd.arg(path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            return Run {
                outcome: Outcome::Err(-1),
                stdout: String::new(),
                stderr: format!("could not spawn: {}", e),
            }
        }
    };
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                use std::io::Read;
                let mut out = String::new();
                if let Some(mut s) = child.stdout.take() {
                    let mut b = Vec::new();
                    let _ = s.read_to_end(&mut b);
                    out = String::from_utf8_lossy(&b).into_owned();
                }
                let mut err = String::new();
                if let Some(mut s) = child.stderr.take() {
                    let mut b = Vec::new();
                    let _ = s.read_to_end(&mut b);
                    err = String::from_utf8_lossy(&b).into_owned();
                }
                let outcome = match status.code() {
                    Some(0) => Outcome::Ok,
                    Some(c) => Outcome::Err(c),
                    None => {
                        #[cfg(unix)]
                        {
                            use std::os::unix::process::ExitStatusExt;
                            Outcome::Signal(status.signal().unwrap_or(0))
                        }
                        #[cfg(not(unix))]
                        {
                            Outcome::Signal(0)
                        }
                    }
                };
                return Run {
                    outcome,
                    stdout: out,
                    stderr: err,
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

/// Compare one lane against node on the identical source.
fn differential(jx: &Path, node: &Path, extra: &[&str], lane: &str) {
    let src = program();
    let jx_run = run_source(jx, &src, "jx", extra);
    // node has no `print`; the shim is the only difference between the two
    // programs, so a divergence can never be blamed on the harness.
    let node_src = format!("var print = console.log;\n{}", src);
    let node_run = run_source(node, &node_src, "node", &[]);

    assert!(
        matches!(&node_run.outcome, Outcome::Ok),
        "[{}] the oracle itself failed: {} (fix the harness, not jx)",
        lane,
        node_run.describe()
    );
    assert!(
        !matches!(&jx_run.outcome, Outcome::Signal(_) | Outcome::Hang),
        "[{}] jx must never crash or hang on an extracted builtin: {}",
        lane,
        jx_run.describe()
    );
    assert!(
        matches!(&jx_run.outcome, Outcome::Ok),
        "[{}] jx failed on a program node runs: {}",
        lane,
        jx_run.describe()
    );
    assert_eq!(
        node_run.out(),
        jx_run.out(),
        "[{}] extracted-builtin outcomes diverged from node",
        lane
    );
    // Guard against a silently truncated run: one line per case.
    assert_eq!(
        CASES.len(),
        jx_run.out().lines().count(),
        "[{}] expected one result line per case",
        lane
    );
}

#[test]
fn extracted_builtin_calls_match_node_in_the_default_lane() {
    let (Some(jx), Some(node)) = (find_binary(), find_node()) else {
        println!("SKIP: jx binary or node not found");
        return;
    };
    differential(&jx, &node, &[], "default");
}

#[test]
fn extracted_builtin_calls_match_node_in_the_vm_lane() {
    let (Some(jx), Some(node)) = (find_binary(), find_node()) else {
        println!("SKIP: jx binary or node not found");
        return;
    };
    differential(&jx, &node, &["--tier=vm-only"], "vm-only");
}

/// `--tier=metal-only` has no fallback by definition, so it must refuse the
/// program *before* guest entry — a clean non-zero exit with a diagnostic, the
/// same answer it gives any other unsupported operation. Never a signal, never
/// a guessed answer, never a hang.
#[test]
fn metal_only_refuses_extracted_builtins_fail_closed() {
    let Some(jx) = find_binary() else {
        println!("SKIP: jx binary not found");
        return;
    };
    let src = "const max = Math.max;\nprint(max(1, 2));\n";
    let run = run_source(&jx, src, "metal", &["--tier=metal-only"]);
    assert!(
        !matches!(&run.outcome, Outcome::Signal(_) | Outcome::Hang),
        "metal-only must decline cleanly, not crash: {}",
        run.describe()
    );
    match &run.outcome {
        Outcome::Err(code) => {
            assert_ne!(*code, 0);
            // Any build may answer this differently (a VM-only build may not
            // even have the tier); what is forbidden is a silent or wrong
            // answer, so require a diagnostic on stderr rather than a
            // particular wording.
            assert!(
                !run.stderr.trim().is_empty(),
                "a refused program must say why (exit {}): {:?}",
                code,
                run.stderr
            );
            assert!(
                run.out().trim().is_empty(),
                "a refused program must not print a result: {:?}",
                run.out()
            );
        }
        // An engine that learns to run this natively must print the right
        // answer rather than the diagnostic — accept that too, but never a
        // wrong or empty result.
        Outcome::Ok => assert_eq!(run.out().trim(), "2"),
        _ => unreachable!(),
    }
}

/// The performance guard: an extracted builtin call must not become
/// pathologically slower than the property form.
///
/// This is deliberately a *ratio*, not an absolute time, so it is meaningful on
/// a busy CI box: both arms run in the same process, interleaved, and each is
/// the minimum of five timed repetitions. Measured on the reference binary in
/// the VM lane, both arms are 1.3-1.9 us per call (ratio ~1.0); the regression
/// this guards against was reported at ~150 us per call against <0.1 us, i.e. a
/// ratio in the thousands. A 4x band leaves ample room for noise while still
/// catching an order-of-magnitude cliff. `--tier=vm-only` is used so the
/// driver's Tier-1/granular heuristics cannot move the number underneath.
#[test]
fn extracted_call_is_not_pathologically_slower_than_a_property_call() {
    let Some(jx) = find_binary() else {
        println!("SKIP: jx binary not found");
        return;
    };
    const N: u32 = 3000;
    let src = format!(
        r#"const N = {};
const max = Math.max;
function P() {{ let s = 0; for (let i = 0; i < N; i++) {{ s += Math.max(i, 1); }} return s; }}
function E() {{ let s = 0; for (let i = 0; i < N; i++) {{ s += max(i, 1); }} return s; }}
function best(f) {{ let m = -1; for (let k = 0; k < 5; k++) {{ const t0 = Date.now(); f(); const t1 = Date.now(); if (m < 0 || t1 - t0 < m) {{ m = t1 - t0; }} }} return m; }}
const p = best(P);
const e = best(E);
print(p + " " + e);
"#,
        N
    );
    let run = run_source(&jx, &src, "perf", &["--tier=vm-only"]);
    assert!(
        matches!(&run.outcome, Outcome::Ok),
        "perf probe failed: {}",
        run.describe()
    );
    let line = run.out();
    let mut it = line.split_whitespace();
    let p: u64 = it.next().expect("prop arm").parse().expect("prop ms");
    let e: u64 = it.next().expect("extr arm").parse().expect("extr ms");
    // The clock has 1 ms granularity: give both arms a 20 ms floor so a fast,
    // sub-millisecond measurement cannot turn rounding into a ratio failure.
    let p_eff = p.max(20);
    let e_eff = e.max(20);
    assert!(
        e_eff <= p_eff * 4,
        "extracted builtin call is {}x the property form (prop {} ms, extr {} ms, {} iterations)",
        e_eff as f64 / p_eff as f64,
        p,
        e,
        N
    );
}
