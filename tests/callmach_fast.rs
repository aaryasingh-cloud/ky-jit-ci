//! Call-machinery return path: the plain-return lane vs the canonical
//! `completion_transfer` → `pop_return` chain.
//!
//! `Interpreter::return_completion` fast-forwards the ORDINARY `Ret` (no
//! covering finally, no constructor/reaction/generator state on the frame)
//! straight to the four steps the canonical chain performs for it: pop the
//! frame, truncate the suspended-completion stack, deliver the value through
//! `finish_call`, recycle the finished frame's buffers. Everything else —
//! try/finally, class constructors, promise and import continuations,
//! generator/async adoption, `super()` — keeps the canonical path.
//!
//! `JX_VM_CALLFAST=0` restores the canonical chain for every return, so ONE
//! binary carries both arms. These tests pin both arms to node v22's answer:
//! the lane is a fast-forward, never an alternative semantics.
//!
//! Expected stdout is node v22's answer for the same program, captured once
//! and frozen; each program prints exactly what node prints.

use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

const RUN_TIMEOUT: Duration = Duration::from_secs(240);

/// (a shared preamble: node has no `print`).
const PREAMBLE: &str =
    "if (typeof print === \"undefined\") { globalThis.print = (...a) => console.log(a.join(\" \")); }\n";

/// Receiver binding, `call`/`apply`/`bind`, `bind` + `new`, and the
/// receiver-observing method forms.
const THIS_BINDING: &str = r#"
function sloppy(){ return typeof this; }
"use strict";
function strict(){ return typeof this; }
print(sloppy.call(5), strict.call(5));
print(sloppy.call(null), strict.call(null));
print(sloppy.call(undefined), strict.call(undefined));
print(sloppy.call("s"), sloppy.call(true));
function tag(a,b,c){ return this.name + ":" + [a,b,c].join("-") + ":" + arguments.length; }
const ctx = {name:"ctx"};
print(tag.call(ctx, 1, 2));
print(tag.apply(ctx, [3, 4, 5]));
print(tag.apply(ctx, null));
const bound = tag.bind(ctx, "x");
print(bound("y"));
print(bound("y","z","w"));
function Point(x,y){ this.x=x; this.y=y; }
Point.prototype.sum=function(){ return this.x+this.y; };
const BoundPoint = Point.bind({x:100,y:100}, 7);
const bp = new BoundPoint(2);
print(bp.x, bp.y, bp.sum(), bp instanceof Point);
const obj = { m(){ return this === obj; }, tag:"T" };
print(obj.m(), (obj.m)(), (0, obj.m)());
"#;

const THIS_BINDING_EXPECTED: &str = "\
object object
object object
object object
object object
ctx:1-2-:2
ctx:3-4-5:3
ctx:--:0
ctx:x-y-:2
ctx:x-y-z:4
7 2 9 true
true true false
";

/// `arguments`: mapped (sloppy) vs unmapped (strict), rest, defaults, spread,
/// surplus arguments, per-invocation identity, and one object per frame.
const ARGUMENTS: &str = r#"
function mapped(a, b){
  arguments[0] = 99;
  arguments[1] = 88;
  return a + "," + b + "," + arguments.length;
}
print(mapped(1,2));
function unmapped(a, b){
  "use strict";
  arguments[0] = 99;
  return a + "," + arguments[0] + "," + arguments.length;
}
print(unmapped(1,2));
function rest(...xs){ return xs.length + ":" + xs.join("+"); }
print(rest(1,2,3), rest());
function defaults(a, b = a + 1, c = b + 1){ return a + "," + b + "," + c; }
print(defaults(1), defaults(1,5), defaults(1, undefined, 9));
function spread(a,b,c){ return [a,b,c].join("/"); }
const arr = [4,5,6];
print(spread(...arr), spread(0, ...arr.slice(1)));
function extra(a){ return arguments.length + ":" + arguments[2]; }
print(extra(1,2,3,4));
function ident(){ return arguments === arguments; }
print(ident(1,2));
function outer(x){ return inner(x, x+1); }
function inner(a,b){ return a + "-" + b + "-" + arguments.length; }
print(outer(10));
"#;

const ARGUMENTS_EXPECTED: &str = "\
99,88,2
1,99,2
3:1+2+3 0:
1,2,3 1,5,6 1,2,9
4/5/6 0/5/6
4:3
true
10-11-2
";

/// Constructors: base, derived with `super`, derived returning an object,
/// derived returning a primitive (TypeError), and the base primitive-return
/// rule. The `ctor_this`/`ctor_class` frame state keeps these on the
/// canonical path, which is exactly what this case pins.
const CONSTRUCT: &str = r#"
function Base(v){ this.v=v; }
Base.prototype.get=function(){ return this.v; };
print(new Base(5).get());
class A { constructor(x){ this.x = x; } who(){ return "A:" + this.x; } }
class B extends A {
  constructor(x){ super(x*2); this.y = x; }
  who(){ return "B:" + this.x + ":" + this.y + ":" + super.who(); }
}
const b = new B(3);
print(b.who(), b instanceof A, b instanceof B);
class C extends A {
  constructor(){ super(1); return { replaced:true }; }
}
print(new C().replaced, new C() instanceof C);
class D extends A { constructor(){ super(1); return 5; } }
try { new D(); print("no-throw"); } catch(e){ print("ctor:" + e.constructor.name); }
function BaseObj(){ this.own = 1; return { other: 2 }; }
print(new BaseObj().other, "own" in new BaseObj());
function BasePrim(){ this.own = 1; return 7; }
print(new BasePrim().own);
"#;

const CONSTRUCT_EXPECTED: &str = "\
5
B:6:3:A:6 true true
true false
ctor:TypeError
2 false
1
";

/// Generators, `yield*`, `next(v)` binding, and async/await ordering: the
/// suspended-body return path and the promise job queue must stay intact.
const GEN_ASYNC: &str = r#"
function* gen(n){
  for(let i=0;i<n;i++) yield i;
  return "done" + n;
}
const g = gen(3);
print(g.next().value, g.next().value, g.next().value);
const last = g.next();
print(last.value, last.done);
function* outerGen(){
  const inner = gen(2);
  yield* inner;
  yield "tail";
}
print([...outerGen()].join(","));
function* empty(){ return 7; }
const e = empty();
print(typeof e.next, e.next().value, e.next().done);
function* echo(){ const a = yield 1; const b = yield a + 1; return a + b; }
const ec = echo();
ec.next();
print(ec.next(10).value);
print(ec.next(20).value);
const log = [];
async function add(a,b){ return a+b; }
async function run(){
  log.push("start");
  const v = await add(2,3);
  log.push("got:"+v);
  return v;
}
run().then(v => { print("async:"+v); print(log.join(",")); });
log.push("sync");
"#;

const GEN_ASYNC_EXPECTED: &str = "\
0 1 2
done3 true
0,1,tail
function 7 true
11
30
async:5
start,sync,got:5
";

/// Exceptions through calls: finally on the return path (innermost first),
/// throw across frames, override/swallow in `finally`, thrown-object
/// identity, and unwinding out of a builtin callback.
const THROW: &str = r#"
function withFinally(flag){
  try {
    if (flag) return "ret";
    throw new Error("boom");
  } finally {
    print("fin:" + flag);
  }
}
print(withFinally(true));
try { withFinally(false); } catch(e){ print("caught:" + e.message); }
function nested(){
  try {
    try { return "inner"; } finally { print("f1"); }
  } finally { print("f2"); }
}
print(nested());
function override(){ try { return 1; } finally { return 2; } }
print(override());
function swallow(){ try { throw new Error("x"); } finally { return "swallowed"; } }
print(swallow());
function a(){ return b(); }
function b(){ try { return c(); } finally { print("b-fin"); } }
function c(){ throw new TypeError("deep"); }
try { a(); } catch(e){ print("deep:" + e.constructor.name + ":" + e.message); }
const marker = { id: 7 };
function thrower(){ throw marker; }
try { thrower(); } catch(e){ print(e === marker, e.id); }
const out = [];
try {
  [1,2,3].forEach(function(n){ if (n === 2) throw new RangeError("at:" + n); out.push(n); });
  print("unreached");
} catch(e){ print("forEach:" + e.message + ":" + out.join(",")); }
"#;

const THROW_EXPECTED: &str = "\
fin:true
ret
fin:false
caught:boom
f1
f2
inner
2
swallowed
b-fin
deep:TypeError:deep
true 7
forEach:at:2:1
";

/// Closures capturing environments and recursion: every return must restore
/// the caller's environment and leave its registers intact.
const CLOSURES: &str = r#"
function counter(start){
  let c = start;
  return function step(by){ c += (by === undefined ? 1 : by); return c; };
}
const c1 = counter(0), c2 = counter(100);
print(c1(), c1(5), c2(), c1(), c2(10));
function fib(n){ return n < 2 ? n : fib(n-1) + fib(n-2); }
print(fib(20));
function ack(m,n){ if (m === 0) return n+1; if (n === 0) return ack(m-1,1); return ack(m-1, ack(m,n-1)); }
print(ack(2,5), ack(3,3));
function even(n){ return n === 0 ? true : odd(n-1); }
function odd(n){ return n === 0 ? false : even(n-1); }
print(even(10), odd(10));
const fact = function f(n){ return n <= 1 ? 1 : n * f(n-1); };
print(fact(10));
function sum(n){ if (n === 0) return 0; const o = { n }; return o.n + sum(n-1); }
print(sum(2000));
"#;

const CLOSURES_EXPECTED: &str = "\
1 6 101 7 111
6765
13 61
true false
3628800
2001000
";

/// Call-site continuations that `finish_call` owns and the lane therefore
/// relies on: a getter-produced method callee (`pending_mcall`), and the
/// iterator protocol on a `return` inside `for-of` (`pending_iter_proto`,
/// IteratorClose), including nested calls.
const CALL_CONTINUATIONS: &str = r#"
const g = { get m(){ return function(x){ return "g:"+this.tag+":"+x; }; }, tag:"T" };
print(g.m(5));
function firstOf(iter){ for (const v of iter) { if (v > 1) return v; } return -1; }
print(firstOf([1,2,3]));
const log=[];
const it = { [Symbol.iterator](){ let i=0; return { next(){ return {value:++i, done:i>3}; }, return(){ log.push("closed"); return {done:true}; } }; } };
print(firstOf(it), log.join(","));
function take(){ return [...it].length; }
print(take());
function nested(){ const a = firstOf([1,2,3]); const b = firstOf([4,5,6]); return a + b; }
print(nested());
"#;

const CALL_CONTINUATIONS_EXPECTED: &str = "\
g:T:5
2
2 closed
3
6
";

/// A plain callee returning while the CALLER frame holds a suspended
/// completion (it is running a covering `finally`): the callee's own frame
/// carries no suspension, and the caller's must survive the callee's return
/// and the `pending_stack` sync it performs.
const SUSPENDED_CALLER: &str = r#"
function f(x){ return x * 2; }
function g(){
  try { throw new Error("keep"); }
  finally { print("fin", f(3), f(4)); }
}
try { g(); } catch(e){ print("outer:" + e.message); }
function h(){
  let acc = 0;
  try { throw { tag: "t" }; }
  finally { acc += f(1) + f(2); }
  return acc;
}
try { h(); } catch(e){ print("outer2:" + e.tag); }
function inner(){ try { return f(10); } finally { print("inner-fin", f(1)); } }
function outer(){ try { return inner(); } finally { print("outer-fin", f(2)); } }
print(outer());
function chain(n){ return n === 0 ? 0 : n + chain(n - 1); }
function k(){ try { throw 1; } finally { print("k-fin", chain(5)); } }
try { k(); } catch(e){ print("k-caught:" + e); }
"#;

const SUSPENDED_CALLER_EXPECTED: &str = "\
fin 6 8
outer:keep
outer2:t
inner-fin 2
outer-fin 4
20
k-fin 15
k-caught:1
";

/// A hot loop that mixes the plain lane (leaf `id`) with frames the lane must/// decline (`try`/`catch` bodies, generator bodies, class constructors), so
/// the two paths interleave within one call stack. The printed sum is node's.
const MIXED_LOOP: &str = r#"
function id(x){ return x; }
function guarded(x){ try { if (x < 0) throw new Error("neg"); return x * 2; } catch(e){ return -1; } }
function* g(x){ yield x; return x + 1; }
class Acc { constructor(){ this.v = 0; } add(n){ this.v += n; return this.v; } }
const acc = new Acc();
let s = 0;
for (let i = 0; i < 2000; i++) {
  s += id(i) + guarded(i);
  if (i % 500 === 0) s += guarded(-1);
  if (i % 1000 === 0) { const it = g(i); s += it.next().value; }
  s += acc.add(1) % 7;
}
print(s);
print(acc.v);
"#;

const MIXED_LOOP_EXPECTED: &str = "\
6003996
2000
";

struct Case {
    name: &'static str,
    src: &'static str,
    expected: &'static str,
}

const CASES: &[Case] = &[
    Case { name: "this_binding", src: THIS_BINDING, expected: THIS_BINDING_EXPECTED },
    Case { name: "arguments", src: ARGUMENTS, expected: ARGUMENTS_EXPECTED },
    Case { name: "construct", src: CONSTRUCT, expected: CONSTRUCT_EXPECTED },
    Case { name: "gen_async", src: GEN_ASYNC, expected: GEN_ASYNC_EXPECTED },
    Case { name: "throw", src: THROW, expected: THROW_EXPECTED },
    Case { name: "closures", src: CLOSURES, expected: CLOSURES_EXPECTED },
    Case { name: "mixed_loop", src: MIXED_LOOP, expected: MIXED_LOOP_EXPECTED },
    Case { name: "call_continuations", src: CALL_CONTINUATIONS,
           expected: CALL_CONTINUATIONS_EXPECTED },
    Case { name: "suspended_caller", src: SUSPENDED_CALLER,
           expected: SUSPENDED_CALLER_EXPECTED },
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
    cmd.arg(format!("--tier={tier}"))
        .arg(path)
        .env_remove("JX_FORCE_VM")
        .env_remove("JX_TIER2")
        .env_remove("JX_VM_CALLFAST")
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

fn assert_exact(name: &str, arm: &str, r: &Run, expected: &str) {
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
    assert_eq!(r.stdout, expected, "{name} on {arm} produced the wrong output");
}

static SCRATCH_SEQ: AtomicUsize = AtomicUsize::new(0);

fn scratch_dir() -> PathBuf {
    let seq = SCRATCH_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("jx-callmach-fast-{}-{seq}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    dir
}

fn write_case(dir: &Path, name: &str, src: &str) -> PathBuf {
    let path = dir.join(format!("{name}.js"));
    std::fs::write(&path, format!("{PREAMBLE}{src}")).expect("write scratch program");
    path
}

/// The plain-return lane ON (the default): every case is node's answer.
#[test]
fn plain_return_lane_matches_node() {
    let dir = scratch_dir();
    for case in CASES {
        let path = write_case(&dir, case.name, case.src);
        let r = run("vm-only", &path, &[("JX_VM_CALLFAST", "1")]);
        assert_exact(case.name, "vm-only/callfast", &r, case.expected);
        let _ = std::fs::remove_file(&path);
    }
}

/// The canonical chain (`JX_VM_CALLFAST=0`) answers exactly the same: the
/// lane is a fast-forward, so disabling it may only cost time.
#[test]
fn canonical_chain_matches_node() {
    let dir = scratch_dir();
    for case in CASES {
        let path = write_case(&dir, case.name, case.src);
        let r = run("vm-only", &path, &[("JX_VM_CALLFAST", "0")]);
        assert_exact(case.name, "vm-only/canonical", &r, case.expected);
        let _ = std::fs::remove_file(&path);
    }
}

/// The two arms must be byte-identical to each other on every case, on the
/// hybrid tier as well (where per-function native code and the interpreter
/// interleave).
#[test]
fn both_arms_and_both_tiers_agree() {
    let dir = scratch_dir();
    for case in CASES {
        let path = write_case(&dir, case.name, case.src);
        for tier in ["vm-only", "hybrid"] {
            let fast = run(tier, &path, &[("JX_VM_CALLFAST", "1")]);
            let slow = run(tier, &path, &[("JX_VM_CALLFAST", "0")]);
            assert_exact(case.name, &format!("{tier}/callfast"), &fast, case.expected);
            assert_exact(case.name, &format!("{tier}/canonical"), &slow, case.expected);
            assert_eq!(
                fast.stdout, slow.stdout,
                "{case_name} on {tier}: the plain-return lane changed program output",
                case_name = case.name
            );
        }
        let _ = std::fs::remove_file(&path);
    }
}

/// Repeated calls in one loop keep the per-frame state exact: the frame that
/// is recycled must not leak a register, an `arguments` binding or a
/// suspended-completion slot into the next call. 20k calls each see exactly
/// their own argument.
#[test]
fn recycled_frames_do_not_leak_state() {
    let dir = scratch_dir();
    let src = r#"
let bad = 0;
function look(a, b){
  if (arguments.length !== 2) bad++;
  if (arguments[0] !== a) bad++;
  a = "rewritten";
  if (arguments[1] !== b) bad++;
  return arguments.length;
}
let total = 0;
for (let i = 0; i < 20000; i++) total += look(i, i + 1);
print(total, bad);
function deep(n){ return n === 0 ? 0 : 1 + deep(n - 1); }
let d = 0;
for (let i = 0; i < 200; i++) d += deep(20);
print(d);
"#;
    let path = write_case(&dir, "frame_reuse", src);
    let fast = run("vm-only", &path, &[("JX_VM_CALLFAST", "1")]);
    let slow = run("vm-only", &path, &[("JX_VM_CALLFAST", "0")]);
    // 20000 calls, `bad` must stay 0 (mapped arguments make `a = "rewritten"`
    // visible through arguments[0], but arguments[1] and the length do not
    // change — so the only check that may fire is none of them).
    let expected = "40000 0\n4000\n";
    assert_exact("frame_reuse", "vm-only/callfast", &fast, expected);
    assert_exact("frame_reuse", "vm-only/canonical", &slow, expected);
    let _ = std::fs::remove_file(&path);
}
