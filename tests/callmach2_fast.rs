//! Call machinery, part 2: the specialised register-call frame push.
//!
//! `Interpreter::prepare_register_call` — the frame push behind the native
//! `jx_bl_register_call` helper and the VM's own `Call`/`CallThis` lane — has
//! two bodies selected by `JX_CALLMACH2`:
//!
//! * **ON (default)** — `prepare_register_frame`: arguments are read straight
//!   from the caller's register file (no argument `Vec` is ever built or
//!   cloned), the callee-independent `new`/`super`/`call`/`apply` plumbing does
//!   not exist, only the two call flags the lane reads are loaded from the
//!   per-`fid` cache, and a sloppy receiver's global-object binding is a handle
//!   copy instead of an outlined `Value::clone`.
//! * **OFF** — the generic `prepare_guest_frame` the lane used before.
//!
//! The two must be the SAME function semantically. These tests drive real
//! programs through every tier and both arms and require:
//!
//! 1. identical stdout, exit status and stderr on both arms (one binary,
//!    flag-gated A/B), and
//! 2. the node v22.24 answer for the frozen expectations below.
//!
//! Expected output was captured once from node v22.24.0 and frozen; the
//! programs are chosen to cover exactly what a frame push decides: `this`
//! binding (strict/sloppy, primitive boxing, method receivers), the
//! `arguments` object (mapped/unmapped, rest, holes, arity edges), argument
//! retention across generator suspension, `new.target`, exceptions and the
//! depth limit, and `super()`/derived-constructor frames.

use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const RUN_TIMEOUT: Duration = Duration::from_secs(240);

/// node has no `print`.
const PREAMBLE: &str =
    "if (typeof print === \"undefined\") { globalThis.print = (...a) => console.log(a.join(\" \")); }\n";

/// The `arguments` object and arity edges.
const ARGUMENTS: &str = r#"
function m1(a, b) { return arguments.length + "," + a + "," + b + "," + arguments[0] + "," + arguments[1] + "," + arguments[2]; }
print(m1(1, 2));
print(m1(1, 2, 3));
print(m1(1));
print(m1());
function m2(a) { arguments[0] = 9; return a; }
print(m2(1));
function m3(a) { a = 7; return arguments[0]; }
print(m3(1));
"use strict";
function s1(a) { arguments[0] = 9; return a; }
print(s1(1));
function rest(a, ...r) { return a + "," + r.length + "," + r.join(",") + "," + arguments.length; }
print(rest(1, 2, 3, 4));
print(rest(1));
function spread(a, b, c) { return a + "-" + b + "-" + c; }
var xs = [1, 2, 3];
print(spread(...xs), spread(...[4, 5]));
function nested(a) { function inner() { return arguments.length; } return inner(a, a); }
print(nested(5));
function calleeArgs() { return arguments.length; }
print(calleeArgs.apply(null, [1, 2, 3, 4, 5]));
print(calleeArgs.call(null, 1, 2));
"#;
const ARGUMENTS_EXPECTED: &str = "\
2,1,2,1,2,undefined
3,1,2,1,2,3
1,1,undefined,1,undefined,undefined
0,undefined,undefined,undefined,undefined,undefined
9
7
9
1,3,2,3,4,4
1,0,,1
1-2-3 4-5-undefined
2
5
2
";

/// Generator suspension: the frame (register file AND the retained argument
/// list) stays alive across `yield`, and the values read after a resume must
/// be the ones the call supplied — including after the heap churned.
const GENERATOR: &str = r#"
function* g1(a, b) {
  var local = a + b;
  yield local;
  var after = arguments[0] + arguments[1] + arguments.length;
  yield after;
  return local + after;
}
var it = g1(10, 20, 30);
print(it.next().value, it.next().value, it.next().value, it.next().done);
function* g2() { var i = 0; while (true) { yield i; i = i + 1; } }
var g = g2(), acc = [];
for (var k = 0; k < 5; k++) acc.push(g.next().value);
print(acc.join(","));
function* g3(obj) { yield obj.tag; for (var i = 0; i < 50; i++) { var junk = { i: i, s: "x" + i }; } yield obj.tag + obj.i; }
var o = { tag: "T", i: 7 };
var g3i = g3(o);
print(g3i.next().value, g3i.next().value);
function* pair(n) { var t = n; yield t; t = t + n; yield t; return t * 2; }
var p1 = pair(3), p2 = pair(100);
print(p1.next().value, p2.next().value, p1.next().value, p2.next().value, p1.next().value, p2.next().value);
function drive(gen, n) { var out = []; for (var i = 0; i < n; i++) out.push(gen.next().value); return out.join("|"); }
print(drive(g2(), 3));
function* g4() { try { yield 1; } catch (e) { yield "caught:" + e; } return "end"; }
var q = g4();
print(q.next().value, q.throw("boom").value, q.next().value);
function* inner() { yield "i1"; yield "i2"; }
function* outer(a) { yield "o" + a; yield* inner(); yield "o" + (a + 1); }
print(Array.from(outer(1)).join(","));
"#;
const GENERATOR_EXPECTED: &str = "\
30 33 63 true
0,1,2,3,4
T T7
3 100 6 200 12 400
0|1|2
1 caught:boom end
o1,i1,i2,o2
";

/// `[[Construct]]`, `super()`, the derived-constructor `this` rule, receiver
/// binding on every call shape, a callee that arrives from a getter, and
/// bound/arrow functions.
const CONSTRUCT_AND_THIS: &str = r#"
function C(a) { this.a = a; }
var c = new C(1);
print(c.a, c instanceof C);
function plain(a) { return a * 2; }
print(plain(3));
class A { constructor(x) { this.x = x; } m() { return "A" + this.x; } }
class B extends A {
  constructor(x, y) { super(x); this.y = y; }
  m() { return "B" + super.m() + this.y; }
}
var b = new B(1, 2);
print(b.x, b.y, b.m(), b instanceof A, b instanceof B);
function R1() { this.z = 1; return { z: 9 }; }
function R2() { this.z = 1; return 5; }
print(new R1().z, new R2().z);
function sl() { return typeof this; }
function st() { "use strict"; return typeof this; }
print(sl(), st(), sl.call(5), st.call(5), sl.call(undefined), st.call(undefined));
var host = { v: 42, sl: sl, st: st };
print(host.sl(), host.st());
var g = { get m() { return function (d) { return "getter" + d; }; } };
print(g.m(1));
function keepArgs(a) { return this.v + ":" + arguments.length + ":" + a; }
print(keepArgs.call({ v: "V" }, 1, 2, 3));
function sum(a, b) { return this.k + a + b; }
var bound = sum.bind({ k: 10 }, 1);
print(bound(2));
var arrow = (x) => x * 3;
print(arrow(4), [1, 2, 3].map(arrow).join(","));
"#;
const CONSTRUCT_AND_THIS_EXPECTED: &str = "\
1 true
6
1 2 BA12 true true
9 1
object undefined object number object undefined
object object
getter1
V:3:1
13
12 3,6,9
";

/// Exceptions across call frames, `finally` ordering, a generator body that
/// throws, and the depth limit's own `RangeError`.
const EXCEPTIONS: &str = r#"
function leaf(n) { if (n === 0) throw new Error("bottom"); return leaf(n - 1); }
function mid(n) { try { return leaf(n); } finally { print("finally", n); } }
try { mid(3); } catch (e) { print("caught", e.message); }
function early(a) { throw "E" + a; }
try { early(1); } catch (e) { print("caught2", e); }
function override() { try { throw 1; } finally { return 2; } }
print(override());
function* gt() { yield 1; throw new Error("gen"); }
var gi = gt();
print(gi.next().value);
try { gi.next(); } catch (e) { print("gen caught", e.message); }
function depth(n) { return n === 0 ? 0 : 1 + depth(n - 1); }
print("depth", depth(1000));
function forever(n) { return forever(n + 1); }
try { forever(0); } catch (e) { print("limit", e instanceof RangeError); }
function ar(a, b, c) { return [a, b, c].map(function (v) { return String(v); }).join("|"); }
print(ar(), ar(1), ar(1, 2), ar(1, 2, 3), ar(1, 2, 3, 4), ar(undefined, undefined, undefined));
print(ar.apply(null, [7]), ar.apply(null, []));
var counter = { n: 0, bump(k) { this.n += k; return this.n; } };
print(counter.bump(1), counter.bump(2), counter.bump(3));
function fact(n) { return n <= 1 ? 1 : n * fact(n - 1); }
print(fact(10));
"#;
const EXCEPTIONS_EXPECTED: &str = "\
finally 3
caught bottom
caught2 E1
2
1
gen caught gen
depth 1000
limit true
undefined|undefined|undefined 1|undefined|undefined 1|2|undefined 1|2|3 1|2|3 undefined|undefined|undefined
7|undefined|undefined undefined|undefined|undefined
1 3 6
3628800
";

/// `new.target` is read off the pushed frame. NOTE: the native tiers answer
/// `undefined` for it (a pre-existing gap in the native lane's `new` handling,
/// independent of this lane — `new` never takes the register path). This case
/// therefore pins (a) both `JX_CALLMACH2` arms to the SAME answer and (b) the
/// VM tier to node's answer; it does not assert the native answer, so fixing
/// that gap will not break this test.
const NEW_TARGET: &str = r#"
function C(a) { this.nt = (new.target === C); this.a = a; }
var c = new C(1);
print(c.nt, c.a);
"#;
const NEW_TARGET_EXPECTED: &str = "true 1\n";

struct Case {
    name: &'static str,
    src: &'static str,
    expected: &'static str,
}

const CASES: &[Case] = &[
    Case { name: "arguments", src: ARGUMENTS, expected: ARGUMENTS_EXPECTED },
    Case { name: "generator_resume", src: GENERATOR, expected: GENERATOR_EXPECTED },
    Case { name: "construct_this", src: CONSTRUCT_AND_THIS, expected: CONSTRUCT_AND_THIS_EXPECTED },
    Case { name: "exceptions", src: EXCEPTIONS, expected: EXCEPTIONS_EXPECTED },
];

struct Run {
    code: Option<i32>,
    signal: Option<i32>,
    stdout: String,
    stderr: String,
}

fn jx() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_jx"))
}

/// Strip the driver's advisory `JX-*` status lines (tier banners, granular
/// fallback notices); they are diagnostics, not program output.
fn program_stdout(raw: &str) -> String {
    raw.lines()
        .filter(|l| !l.starts_with("JX-"))
        .map(|l| format!("{l}\n"))
        .collect()
}

fn run(tier: &str, path: &Path, env: &[(&str, &str)]) -> Run {
    let mut cmd = Command::new(jx());
    // `default` means "pass no tier flag at all": the CLI's `CliTier::parse`
    // (src/bin/jx.rs) accepts only hybrid / metal-only / legacy-native-only /
    // vm-only / reference-only, so `--tier=default` was rejected outright with
    // "jx: invalid --tier" and every case in this suite failed on the flag
    // rather than on call machinery. The label stays `default` for reporting.
    if tier != "default" {
        cmd.arg(format!("--tier={tier}"));
    }
    cmd.arg(path)
        .env_remove("JX_FORCE_VM")
        .env_remove("JX_TIER2")
        .env_remove("JX_VM_CALLFAST")
        .env_remove("JX_CALLMACH2")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (k, v) in env {
        cmd.env(k, v);
    }
    let mut child = cmd.spawn().expect("spawn jx");
    let deadline = Instant::now() + RUN_TIMEOUT;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => assert!(
                Instant::now() < deadline,
                "{} under --tier={tier} did not finish within {RUN_TIMEOUT:?}",
                path.display()
            ),
            Err(e) => panic!("waiting on jx: {e}"),
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    let out = child.wait_with_output().expect("collect jx output");
    Run {
        code: out.status.code(),
        signal: out.status.signal(),
        stdout: program_stdout(&String::from_utf8_lossy(&out.stdout)),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

fn assert_no_crash(name: &str, arm: &str, r: &Run) {
    assert!(
        r.signal.is_none(),
        "{name} on {arm} died by signal {:?} (stderr: {})",
        r.signal,
        r.stderr
    );
    assert_ne!(r.code, Some(139), "{name} on {arm} segfaulted");
    assert_ne!(r.code, Some(132), "{name} on {arm} took an illegal instruction");
    assert_ne!(r.code, Some(134), "{name} on {arm} aborted");
    assert_eq!(
        r.code,
        Some(0),
        "{name} on {arm} exited rc={:?} (stderr: {})",
        r.code,
        r.stderr
    );
}

fn assert_exact(name: &str, arm: &str, r: &Run, expected: &str) {
    assert_no_crash(name, arm, r);
    assert_eq!(r.stdout, expected, "{name} on {arm} produced the wrong output");
}

static SCRATCH_SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn write_program(src: &str) -> PathBuf {
    let seq = SCRATCH_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("jx-callmach2-{}-{seq}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    let path = dir.join("program.js");
    std::fs::write(&path, format!("{PREAMBLE}{src}")).expect("write program");
    path
}

/// Every case, every tier, both arms: identical output, and node's answer.
///
/// `JX_BASELINE_NATIVE=1` is the per-function native (Tier-1) unit — the one
/// whose `jx_bl_register_call` helper drives `prepare_register_call` on every
/// guest call — so the tier matrix covers the native lane as well as the VM's.
#[test]
fn both_arms_and_every_tier_answer_node() {
    for case in CASES {
        let path = write_program(case.src);
        for (tier, extra) in [
            ("default", Vec::new()),
            ("vm-only", Vec::new()),
            ("default", vec![("JX_BASELINE_NATIVE", "1")]),
        ] {
            let tier_label = format!("{tier}{extra:?}");
            let mut fast_env = extra.clone();
            fast_env.push(("JX_CALLMACH2", "1"));
            let mut slow_env = extra;
            slow_env.push(("JX_CALLMACH2", "0"));
            let fast = run(tier, &path, &fast_env);
            let label = format!("{tier_label}/callmach2");
            assert_exact(case.name, &label, &fast, case.expected);
            let slow = run(tier, &path, &slow_env);
            let label = format!("{tier_label}/generic");
            assert_exact(case.name, &label, &slow, case.expected);
            assert_eq!(
                fast.stdout, slow.stdout,
                "{} on {tier_label}: the specialised lane and the generic lane disagree",
                case.name
            );
            assert_eq!(
                fast.code, slow.code,
                "{} on {tier_label}: exit status differs between lanes",
                case.name
            );
        }
    }
}

/// `new.target` rides the same frame push. Both arms must agree on every tier,
/// and the VM tier must answer node's value. The native tiers' own answer is
/// not asserted here (see the comment on `NEW_TARGET`).
#[test]
fn new_target_agrees_between_arms() {
    let path = write_program(NEW_TARGET);
    for (tier, extra) in [
        ("default", Vec::new()),
        ("vm-only", Vec::new()),
        ("default", vec![("JX_BASELINE_NATIVE", "1")]),
    ] {
        let mut arm_env = extra.clone();
        arm_env.push(("JX_CALLMACH2", "1"));
        let fast = run(tier, &path, &arm_env);
        assert_no_crash("new_target", &format!("{tier}/callmach2"), &fast);
        let mut arm_env = extra;
        arm_env.push(("JX_CALLMACH2", "0"));
        let slow = run(tier, &path, &arm_env);
        assert_no_crash("new_target", &format!("{tier}/generic"), &slow);
        assert_eq!(
            fast.stdout, slow.stdout,
            "new_target on {tier}: the two call-machinery lanes disagree"
        );
        if tier == "vm-only" {
            assert_eq!(fast.stdout, NEW_TARGET_EXPECTED, "vm-only must answer node's new.target");
        }
    }
}

/// A call-heavy loop through every shape the register lane serves, run on the
/// native tier where `jx_bl_register_call` drives it: the answer must be the
/// arithmetic one, on both arms (a wrong frame — a dropped argument, a stale
/// register, a lost receiver — shows up as a wrong number, not a crash).
#[test]
fn call_heavy_loop_is_identical_on_both_arms() {
    let src = r#"
function add3(a, b, c) { return a + b + c; }
function Counter(s) { this.n = s; }
Counter.prototype.bump = function (d) { this.n = this.n + d; return this.n; };
Counter.prototype.get = function () { return this.n; };
var cs = [new Counter(0), new Counter(1), new Counter(2), new Counter(3)];
var s = 0;
for (var r = 0; r < 20000; r++) {
  var c = cs[r & 3];
  s = s + c.bump(1) + c.get() + add3(r, 1, 2);
}
print("loop=" + s);
"#;
    // node v22.24.0's answer for the program above, frozen.
    let expected = "loop=300130000\n";
    let path = write_program(src);
    for (tier, extra) in [
        ("default", Vec::new()),
        ("default", vec![("JX_BASELINE_NATIVE", "1")]),
    ] {
        let mut arm_env = extra.clone();
        arm_env.push(("JX_CALLMACH2", "1"));
        let fast = run(tier, &path, &arm_env);
        let mut arm_env = extra;
        arm_env.push(("JX_CALLMACH2", "0"));
        let slow = run(tier, &path, &arm_env);
        assert_exact("call_heavy", &format!("{tier}/callmach2"), &fast, expected);
        assert_exact("call_heavy", &format!("{tier}/generic"), &slow, expected);
    }
}
