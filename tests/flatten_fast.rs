//! Differential pins for the FLATTENED `decoded_epoch` dispatch loop.
//!
//! `Interpreter::decoded_epoch` is the VM's hot dispatch loop. This change is a
//! **code-layout change only**: the rarely-dispatched (cold) opcode arms were
//! moved out of the loop body into `#[inline(never)]` helpers, and the
//! instruction executor the loop delegates to (`step_instr_cached`) stopped
//! being inlined at its 17 delegation sites. The point is I-cache density: the
//! function was 198 KB of machine code (`nm --size-sort`: 0x30585) against a
//! ~19 KB executed working set.
//!
//! Outlined arms, and what each test below drives:
//!
//! * `Undef` / `Null` / `Bool` / `Tdz`   — literal definitions;
//! * `CheckTDZ`                          — a captured per-iteration `let`;
//! * `GetThis` / `GetSelfClosure` /
//!   `GetCurEnv`                         — `this`, a named function expression,
//!                                          and the current environment;
//! * `ToBoolean`                         — `!!x`;
//! * `TypeOf`                            — `typeof x`;
//! * `Neg` / `ToNumber`                  — `-x`, `+x`, `-"3"`, `-obj`, `+obj`;
//! * `GenParamBound`                     — a generator with a default parameter.
//!
//! Nothing in the cold path is allowed to drift: every program's stdout below is
//! the `node` v22.24.0 answer for the identical source (run with `print` bound to
//! `console.log(args.join(' '))`), and every opcode's *census* count must be
//! unchanged — a mis-outlined arm that runs with different guards, helpers,
//! order, PC advance or error text would change either the output or the census.
//!
//! Each program runs under `--tier=vm-only` so the bytecode VM — not a native
//! tier — answers it. If the `jx` binary is absent every test prints `SKIP` and
//! returns.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Wall-clock budget per program. Every case is a few thousand iterations
/// except the smoke program, which is ~1 s on the VM tier.
const TIMEOUT: Duration = Duration::from_secs(120);
/// Poll granularity while waiting for the child.
const POLL: Duration = Duration::from_millis(5);

#[derive(Debug, PartialEq, Eq)]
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
            Outcome::Ok => format!("exited 0, printed `{}`", self.out().replace('\n', " | ")),
            Outcome::Err(c) => {
                // Skip the tier/census chatter: the useful line is the engine's
                // own error message.
                let first = self
                    .stderr
                    .lines()
                    .map(|l| l.trim())
                    .find(|l| {
                        !l.is_empty()
                            && !l.starts_with("JX-TIER")
                            && !l.starts_with("JX-VM-OPCOUNT")
                    })
                    .unwrap_or("")
                    .to_string();
                if first.is_empty() {
                    format!("exited {} (clean error)", c)
                } else {
                    format!("exited {}: {}", c, first)
                }
            }
            Outcome::Signal(s) => format!("killed by signal {} — CRASH", s),
            Outcome::Hang => format!("HANG: still running after {:?}", TIMEOUT),
        }
    }

    /// The `JX_VM_OPCOUNT <name> <count>` census, as a name → count map.
    fn census(&self) -> BTreeMap<String, u64> {
        let mut out = BTreeMap::new();
        for line in self.stderr.lines() {
            let mut it = line.split_whitespace();
            if it.next() != Some("JX-VM-OPCOUNT") {
                continue;
            }
            if let (Some(name), Some(n)) = (it.next(), it.next()) {
                if let Ok(n) = n.parse::<u64>() {
                    out.insert(name.to_string(), n);
                }
            }
        }
        out
    }
}

fn binary() -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(p) = option_env!("CARGO_BIN_EXE_jx") {
        candidates.push(PathBuf::from(p));
    }
    if let Ok(dir) = std::env::var("CARGO_TARGET_DIR") {
        if !dir.is_empty() {
            candidates.push(PathBuf::from(&dir).join("debug").join("jx"));
            candidates.push(PathBuf::from(&dir).join("release").join("jx"));
        }
    }
    if let Ok(m) = std::env::var("CARGO_MANIFEST_DIR") {
        candidates.push(PathBuf::from(&m).join("target").join("debug").join("jx"));
        candidates.push(PathBuf::from(&m).join("target").join("release").join("jx"));
    }
    candidates.push(PathBuf::from("target/debug/jx"));
    candidates.push(PathBuf::from("target/release/jx"));
    for p in candidates {
        if p.is_file() {
            return Some(p);
        }
    }
    println!("SKIP: jx binary not found");
    None
}

/// Run `src` under the VM path with extra environment variables.
///
/// The scratch file name carries the test name, the pid AND a per-process
/// counter, so two tests in the same process never share a path.
fn run_js_env(jx: &Path, name: &str, src: &str, env: &[(&str, &str)]) -> Run {
    let dir = std::env::temp_dir().join("jx_flatten_fast");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let safe: String = name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    let path = dir.join(format!("ff_{}_{}_{}.js", std::process::id(), n, safe));
    if std::fs::write(&path, src).is_err() {
        return Run {
            outcome: Outcome::Err(-1),
            stdout: String::new(),
            stderr: "could not write scratch file".to_string(),
        };
    }
    let run = spawn(jx, &path, env);
    let _ = std::fs::remove_file(&path);
    run
}

fn run_js(jx: &Path, name: &str, src: &str) -> Run {
    run_js_env(jx, name, src, &[])
}

fn spawn(jx: &Path, path: &Path, env: &[(&str, &str)]) -> Run {
    let mut cmd = Command::new(jx);
    cmd.arg("--tier=vm-only").arg(path);
    for (k, v) in env {
        cmd.env(k, v);
    }
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = match cmd.spawn() {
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
                use std::io::Read;
                use std::os::unix::process::ExitStatusExt;
                let mut stdout = String::new();
                let mut stderr = String::new();
                if let Some(mut s) = child.stdout.take() {
                    let _ = s.read_to_string(&mut stdout);
                }
                if let Some(mut s) = child.stderr.take() {
                    let _ = s.read_to_string(&mut stderr);
                }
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

/// Assert `src` exits 0 and prints exactly `want` (node v22.24.0's answer).
fn check(jx: &Path, name: &str, src: &str, want: &str) {
    let run = run_js(jx, name, src);
    assert_eq!(
        run.outcome,
        Outcome::Ok,
        "{}: {}\n  source:\n{}\n  stderr:\n{}",
        name,
        run.describe(),
        src,
        run.stderr
    );
    assert_eq!(
        run.out(),
        want,
        "{}: stdout drifted from the node-exact answer\n  got: {}\n want: {}",
        name,
        run.out(),
        want
    );
}

// ---------------------------------------------------------------------------
// 1. The scalar cold arms: Neg, ToNumber, ToBoolean, TypeOf, literals,
//    GetThis, GetSelfClosure, GetCurEnv.
// ---------------------------------------------------------------------------

const CARVED_SCALARS: &str = r#"
function noenv() { return function () { return 1; }; }
var f = function g(n) { return n ? g(n - 1) + 1 : 0; };
var x = 5;
var y = -x;
var s = "3";
var n = +s;
var inc = 1; inc++;
var t = 0;
while (t < 2) { t++; }
var truth = [!!1, !!0, !!"", !!"a", !![], !!null, !!undefined];
var types = [typeof x, typeof s, typeof noenv, typeof null, typeof undefined, typeof true];
var u;
var nl = null;
var bo = false;
print(f(3), noenv()(), y, n, inc, t, truth.join(","), types.join(","), String(u), String(nl), String(bo));
"#;

#[test]
fn carved_scalar_arms_are_node_exact() {
    let Some(jx) = binary() else { return };
    check(
        &jx,
        "carved_scalars",
        CARVED_SCALARS,
        "3 1 -5 3 2 2 true,false,false,true,true,false,false \
         number,string,function,object,undefined,boolean undefined null false",
    );
}

// ---------------------------------------------------------------------------
// 2. CheckTDZ (a captured per-iteration `let`), throw/catch/finally ordering,
//    and the ReferenceError an uninitialized binding raises.
// ---------------------------------------------------------------------------

const TDZ_AND_CONTROL: &str = r#"
var log = [];
function tdz() {
  try { (function () { let a = b; let b = 1; })(); return "no throw"; }
  catch (e) { return "TDZ:" + e.name; }
}
log.push(tdz());
function capture() {
  var fns = [];
  for (let i = 0; i < 3; i++) { fns.push(function () { return i; }); }
  return fns.map(function (g) { return g(); }).join(",");
}
log.push(capture());
function order() {
  var r = [];
  try { r.push("t"); throw new Error("boom"); }
  catch (e) { r.push("c:" + e.message); }
  finally { r.push("f"); }
  r.push("after");
  return r.join("|");
}
log.push(order());
function thrower() { throw new TypeError("nope"); }
function walk() {
  try { thrower(); } catch (e) { return e.name + "/" + e.message; }
  finally { log.push("fin2"); }
}
log.push(walk());
print(log.join(" ; "));
"#;

#[test]
fn check_tdz_and_exception_paths_are_node_exact() {
    let Some(jx) = binary() else { return };
    check(
        &jx,
        "tdz_control",
        TDZ_AND_CONTROL,
        "TDZ:ReferenceError ; 0,1,2 ; t|c:boom|f|after ; fin2 ; TypeError/nope",
    );
}

// ---------------------------------------------------------------------------
// 3. BigInt arithmetic — the shapes the `Neg` arm delegates on (a BigInt
//    negation allocates a VM-heap object and must leave the pure batch).
// ---------------------------------------------------------------------------

const BIGINT: &str = r#"
var a = 10n;
var b = -a;
var c = a + 5n;
var d = 7n * 3n;
var e = a > 5n;
var f = typeof a;
var g = [b, c, d, e, f].join(",");
var h;
try { h = a + 1; } catch (err) { h = err.name; }
var i = -5n;
print(g, String(h), String(i), typeof i);
"#;

#[test]
fn bigint_arithmetic_is_node_exact() {
    let Some(jx) = binary() else { return };
    check(&jx, "bigint", BIGINT, "-10,15,21,true,bigint TypeError -5 bigint");
}

// ---------------------------------------------------------------------------
// 4. Generators: the park marker arm (`GenParamBound`) plus yields and
//    delegation.
// ---------------------------------------------------------------------------

const GENERATORS: &str = r#"
function* counter(a = 1) { yield a; yield a + 1; yield typeof a; }
var out = [];
for (var v of counter()) { out.push(String(v)); }
for (var w of counter(10)) { out.push(String(w)); }
var g = counter(3);
out.push(String(g.next().value), String(g.next().value), String(g.next().value), String(g.next().done));
function* nested() { yield* counter(7); }
for (var z of nested()) { out.push("n" + z); }
print(out.join(","));
"#;

#[test]
fn generator_park_and_yields_are_node_exact() {
    let Some(jx) = binary() else { return };
    check(
        &jx,
        "generators",
        GENERATORS,
        "1,2,number,10,11,number,3,4,number,true,n7,n8,nnumber",
    );
}

// ---------------------------------------------------------------------------
// 5. Dynamic scope: `with`, direct `eval`, the `Function` constructor and the
//    current-environment read (`GetCurEnv`).
// ---------------------------------------------------------------------------

const DYNAMIC_SCOPE: &str = r#"
var out = [];
var obj = { a: 2, b: 3 };
with (obj) { out.push(a + b); }
out.push(eval("1+2"));
out.push(Function("x", "return x*2")(21));
var s = "40";
out.push(eval("s") + 2);
function scoped() { var local = 5; return eval("local + 1"); }
out.push(scoped());
var dyn = new Function("return typeof 1");
out.push(dyn());
print(out.join(","));
"#;

#[test]
fn eval_with_and_function_constructor_are_node_exact() {
    let Some(jx) = binary() else { return };
    check(&jx, "dynamic_scope", DYNAMIC_SCOPE, "5,3,42,402,6,number");
}

// ---------------------------------------------------------------------------
// 6. Async: the suspension/reaction ordering around `await`.
// ---------------------------------------------------------------------------

const ASYNC: &str = r#"
var log = [];
async function one() { log.push("one-start"); var v = await 1; log.push("one:" + v); return v + 1; }
async function two() { log.push("two-start"); var v = await one(); log.push("two:" + v); return v; }
two().then(function (r) { log.push("then:" + r); print(log.join(",")); });
log.push("sync-end");
"#;

#[test]
fn async_await_ordering_is_node_exact() {
    let Some(jx) = binary() else { return };
    check(
        &jx,
        "async_await",
        ASYNC,
        "two-start,one-start,sync-end,one:1,two:2,then:2",
    );
}

// ---------------------------------------------------------------------------
// 7. Exotic properties: Proxy get/set, a prototype accessor, a frozen store,
//    and the object-operand shapes of `Neg`/`ToNumber` (both delegate to the
//    canonical arm, i.e. `step_instr_cached` is now called instead of inlined).
// ---------------------------------------------------------------------------

const EXOTIC_PROPS: &str = r#"
var out = [];
var target = { x: 1 };
var p = new Proxy(target, {
  get: function (t, k) { return k === "x" ? t[k] * 10 : t[k]; },
  set: function (t, k, v) { t[k] = v + 1; return true; }
});
out.push(typeof p, String(p.x));
p.y = 5;
out.push(String(target.y));
var proto = { get g() { return 42; } };
var child = Object.create(proto);
out.push(String(child.g), typeof child.g);
var frozen = Object.freeze({ z: 1 });
try { "use strict"; frozen.z = 2; } catch (e) { out.push(e.name); }
out.push(String(frozen.z));
var boxed = { valueOf: function () { return 7; } };
out.push(String(-boxed), String(+boxed), String(boxed * 2));
out.push(String(-"3"), String(+"4"));
print(out.join(","));
"#;

#[test]
fn exotic_property_shapes_are_node_exact() {
    let Some(jx) = binary() else { return };
    check(
        &jx,
        "exotic_props",
        EXOTIC_PROPS,
        "object,10,6,42,number,1,-7,7,14,-3,4",
    );
}

// ---------------------------------------------------------------------------
// 8. Normal-program smoke: recursion, allocation, dense reads and field
//    reads — the hot arms must be untouched by the layout change.
// ---------------------------------------------------------------------------

const SMOKE: &str = r#"
function fib(n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }
function Point(x, y) { this.x = x; this.y = y; }
function run() {
  var pts = [];
  for (var i = 0; i < 200; i++) pts[i] = new Point(i, i + 1);
  var s = 0;
  for (var r = 0; r < 400; r++) {
    for (var j = 0; j < pts.length; j++) { s += pts[j].x - pts[j].y; }
  }
  var arr = [];
  for (var k = 0; k < 2000; k++) arr[k] = k % 13;
  var t = 0;
  for (var m = 0; m < 200; m++) { for (var n = 0; n < arr.length; n++) { t += arr[n]; } }
  return [s, t];
}
var f = fib(20);
var rt = run();
print(f, rt[0], rt[1]);
"#;

#[test]
fn normal_program_smoke_is_node_exact() {
    let Some(jx) = binary() else { return };
    check(&jx, "smoke", SMOKE, "6765 -80000 2397800");
}

// ---------------------------------------------------------------------------
// 9. Census identity.
//
// The outlined arms must dispatch exactly as often as the inline ones did: one
// census increment per executed instruction, no double count and no skipped
// opcode. This pins both the run-to-run determinism and the fact that every
// carved opcode really is reached through its outlined body in these programs.
//
// Each program runs on its OWN: a concatenation would share top-level `var`s
// through the global object, so one case's globals (`a`, `g`, `out`) would feed
// the next case's code and a failure would say nothing about the dispatch loop.
// ---------------------------------------------------------------------------

/// The programs the census/flag tests walk. Every one of them is also pinned
/// byte-for-byte against node above.
const PROGRAMS: [(&str, &str); 5] = [
    ("scalars", CARVED_SCALARS),
    ("tdz", TDZ_AND_CONTROL),
    ("bigint", BIGINT),
    ("generators", GENERATORS),
    ("exotic", EXOTIC_PROPS),
];

#[test]
fn carved_opcode_census_is_deterministic_and_complete() {
    let Some(jx) = binary() else { return };
    let env = [("JX_VM_OPCOUNTS", "1")];
    let mut seen: BTreeMap<String, u64> = BTreeMap::new();

    for (name, src) in PROGRAMS {
        let a = run_js_env(&jx, &format!("census_a_{name}"), src, &env);
        let b = run_js_env(&jx, &format!("census_b_{name}"), src, &env);
        assert_eq!(a.outcome, Outcome::Ok, "{name} census run: {}", a.describe());
        assert_eq!(b.outcome, Outcome::Ok, "{name} census run: {}", b.describe());
        assert_eq!(a.out(), b.out(), "{name}: stdout is not deterministic");

        let ca = a.census();
        let cb = b.census();
        assert!(!ca.is_empty(), "{name}: no opcode census was produced");
        assert_eq!(ca, cb, "{name}: the opcode census is not deterministic");
        for (op, n) in ca {
            *seen.entry(op).or_insert(0) += n;
        }
    }

    // Every arm this change outlined, except `Closure` (which the bytecode
    // lowerer never emits — it lowers closures to `ClosureEnv`), must be
    // dispatched at least once by the programs above: that is what proves the
    // outlined body actually ran.
    for op in [
        "Undef",
        "Null",
        "Bool",
        "Tdz",
        "CheckTDZ",
        "GetThis",
        "GetSelfClosure",
        "GetCurEnv",
        "ToBoolean",
        "TypeOf",
        "Neg",
        "ToNumber",
        "GenParamBound",
    ] {
        match seen.get(op) {
            Some(n) => assert!(*n > 0, "{op} was dispatched {n} times, expected > 0"),
            None => panic!("{op} never appeared in the census: program set is not exercising it"),
        }
    }
}

// ---------------------------------------------------------------------------
// 10. The layout change must not depend on the diagnostic lane switches.
//
// `JX_VM_EPOCH_LANES` and `JX_VM_EPOCH_LANES2` select the pure scalar lanes
// inside `decoded_epoch`. Turning them off routes those opcodes through the
// canonical (`step_instr_cached`) path. Either way each program must print the
// identical answer and dispatch the identical instruction count — this is the
// guard that the outlining did not accidentally move work ACROSS that boundary.
// Per program, not concatenated: see the note on `PROGRAMS`.
// ---------------------------------------------------------------------------

#[test]
fn lane_switches_do_not_change_cold_arm_results() {
    let Some(jx) = binary() else { return };
    let variants: [&[(&str, &str)]; 4] = [
        &[],
        &[("JX_VM_EPOCH_LANES", "0")],
        &[("JX_VM_EPOCH_LANES2", "0")],
        &[("JX_VM_EPOCH_LANES", "0"), ("JX_VM_EPOCH_LANES2", "0")],
    ];
    for (name, src) in PROGRAMS {
        let mut want_out: Option<String> = None;
        let mut want_census: Option<BTreeMap<String, u64>> = None;
        for (i, env) in variants.iter().enumerate() {
            let mut env: Vec<(&str, &str)> = env.to_vec();
            env.push(("JX_VM_OPCOUNTS", "1"));
            let run = run_js_env(&jx, &format!("lanes_{name}_{i}"), src, &env);
            assert_eq!(run.outcome, Outcome::Ok, "{name} variant {i}: {}", run.describe());
            let census = run.census();
            match (&want_out, &want_census) {
                (None, _) => {
                    want_out = Some(run.out());
                    want_census = Some(census);
                }
                (Some(w), Some(wc)) => {
                    assert_eq!(
                        &run.out(),
                        w,
                        "{name} variant {i}: stdout changed with the lane flags"
                    );
                    assert_eq!(
                        &census, wc,
                        "{name} variant {i}: opcode census changed with the lane flags"
                    );
                }
                _ => unreachable!(),
            }
        }
    }
}
