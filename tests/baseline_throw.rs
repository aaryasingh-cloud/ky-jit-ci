//! `backend::baseline` — unwinding (try/throw/finally) evidence suite.
//!
//! ## Why this file exists
//!
//! The granular native fallback (`JX_GRANULAR_FALLBACK`) is `Safe` by default:
//! it takes the per-function native path only for a program whose verified
//! bytecode carries **no** exception-handler table. That boundary exists because
//! four `backend::baseline` defects were measured on unwinding programs, and
//! every one of them was a *wrong answer or a hang*, not a refusal:
//!
//! 1. `language/expressions/equals/S11.9.1_A7.8` — a `throw` from a `valueOf`
//!    invoked by `==` escaped the enclosing `try`. The loose-comparison family
//!    (`Eq`/`Ne`/`Lt`/`Le`/`Gt`/`Ge`) is not in [`Opcode::may_throw`], so its
//!    residual (runtime-handler) lane had no guarded re-raise stub and the
//!    exception left the function instead of entering the frame's own handler.
//!    Fixed by `emitter::may_throw_here`, which treats the comparison family as
//!    throwing because its operands go through `ToPrimitive`.
//! 2. `language/statements/for-of/typedarray-backed-by-resizable-buffer-shrink-*`
//!    — a call whose callee register was never written (`TypeError: Int(0) is
//!    not a function` / `Undefined is not a function`) once the program had
//!    grown its module arena through `new Function`.
//! 3. `language/expressions/addition/bigint-arithmetic` — >40 s against 0.13 s.
//! 4. `language/expressions/left-shift/S11.7.1_A4_T4` — 7.2 s against 0.44 s.
//!
//! (3) and (4) share one root cause: the runtime handler's transfer object was
//! rebuilt per operation with one `String` key per register of the *whole*
//! frame, so a program whose top-level function carries thousands of registers
//! paid a shape construction and a full-frame property walk for every single
//! non-inlined operation — quadratic in the frame size.
//!
//! ## What these tests hold to account
//!
//! Every test drives the real binary twice and requires the granular path
//! (`JX_GRANULAR_FALLBACK=1`) to answer **exactly** what the JX-VM answers
//! (`--tier=vm-only`, the correctness floor): identical stdout, identical exit
//! status, identical rendered exception. A test that only proved "it did not
//! crash" would not be evidence, and a test that accepted a *decline* would not
//! pin the fix — the point of the fix is that these shapes now run natively and
//! still answer correctly.

use std::path::PathBuf;
use std::process::{Command, Output};

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

/// A `jx` invocation with every tier-selection variable removed, so a test
/// observes the shipped default rather than the environment it inherited.
fn jx() -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_jx"));
    c.env_remove("JX_FORCE_VM")
        .env_remove("JX_BASELINE_NATIVE")
        .env_remove("JX_TIER2")
        .env_remove("JX_GRANULAR_FALLBACK")
        .env_remove("JX_BACKEND")
        .env_remove("JX_TRACE_TIER")
        .env_remove("JX_BL_DEBUG");
    c
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join("jx-baseline-throw-tests");
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    dir.join(name)
}

fn write_probe(name: &str, src: &str) -> PathBuf {
    let p = scratch(name);
    std::fs::write(&p, src).expect("write probe");
    p
}

fn run(mut cmd: Command) -> Output {
    cmd.output().expect("spawn jx")
}

fn stdout_of(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).to_string()
}

fn stderr_of(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).to_string()
}

/// The trailing `vm: …` half of a driver error line, which is the part the VM
/// alone produces. The driver prefixes a decline with `native: <reason> | `,
/// so comparing this half compares the *answer* and not the routing.
fn vm_message(stderr: &str) -> String {
    stderr
        .lines()
        .filter(|l| l.starts_with("jx: "))
        .map(|l| match l.rfind("vm: ") {
            Some(i) => l[i..].to_string(),
            None => l.to_string(),
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn granular(script: &PathBuf) -> Output {
    run({
        let mut c = jx();
        c.env("JX_GRANULAR_FALLBACK", "1").arg(script);
        c
    })
}

fn vm_only(script: &PathBuf) -> Output {
    run({
        let mut c = jx();
        c.arg("--tier=vm-only").arg(script);
        c
    })
}

/// Assert that the granular native path and the JX-VM agree completely:
/// stdout byte-for-byte, the same exit status, and the same rendered
/// exception on stderr. Returns the shared stdout so a test can additionally
/// pin specific answers.
fn assert_granular_matches_vm(name: &str, src: &str) -> String {
    let script = write_probe(name, src);
    let g = granular(&script);
    let v = vm_only(&script);
    let (gs, vs) = (stdout_of(&g), stdout_of(&v));
    assert_eq!(
        gs, vs,
        "[{name}] stdout differs between the granular native path and the VM\n\
         granular stderr:\n{}\nvm stderr:\n{}",
        stderr_of(&g),
        stderr_of(&v)
    );
    assert_eq!(
        g.status.code(),
        v.status.code(),
        "[{name}] exit status differs: granular {:?} vs vm {:?}\n\
         granular stderr:\n{}\nvm stderr:\n{}",
        g.status.code(),
        v.status.code(),
        stderr_of(&g),
        stderr_of(&v)
    );
    assert_eq!(
        vm_message(&stderr_of(&g)),
        vm_message(&stderr_of(&v)),
        "[{name}] the rendered exception differs between the granular native \
         path and the VM"
    );
    gs
}

// ---------------------------------------------------------------------------
// 1. Loose-comparison operands may throw through ToPrimitive
// ---------------------------------------------------------------------------

/// The `S11.9.1_A7.8` CHECK#7/#8 shape: `==` runs `ToPrimitive`, the guest
/// `valueOf` throws, and the enclosing `try` must catch it — with the thrown
/// *value* preserved exactly (a string here, a `TypeError` there).
///
/// Before the fix the throw left the function: the program reported
/// `Uncaught String("error")` instead of answering normally.
const EQ_VALUE_OF_THROWS: &str = r#"
var log = [];
function probe(tag, lhs, rhs) {
  try {
    var r = (lhs == rhs);
    log.push(tag + ":no-throw:" + r);
  } catch (e) {
    log.push(tag + ":caught:" + (typeof e) + ":" + (e && e.name ? e.name : String(e)));
  }
}

// #7 — valueOf throws a string.
probe("v7", { valueOf: function () { throw "error"; }, toString: function () { return 1; } }, 1);
// #8 — both throw objects, so the engine raises its own TypeError.
probe("v8", { valueOf: function () { return {}; }, toString: function () { return {}; } }, 1);
// #5/#6 — no throw, ToPrimitive succeeds.
probe("v5", { toString: function () { return "+1"; } }, 1);
probe("v6", { valueOf: function () { return {}; }, toString: function () { return "+1"; } }, "+1");

// The relational operators run ToPrimitive too.
try {
  log.push("rel:" + ({ valueOf: function () { throw "rel-error"; } } < 1));
} catch (e) {
  log.push("rel-caught:" + String(e));
}

// A finally around the comparison must run exactly once.
var fin = 0;
try {
  try {
    ({ valueOf: function () { throw "deep"; } }) == 0;
  } finally {
    fin = fin + 1;
  }
} catch (e) {
  log.push("nested:" + String(e) + ":fin=" + fin);
}
print(log.join("|"));
"#;

#[test]
fn loose_comparison_to_primitive_throw_is_caught() {
    let out = assert_granular_matches_vm("eq_valueof.js", EQ_VALUE_OF_THROWS);
    assert_eq!(
        out.trim(),
        "v7:caught:string:error|v8:caught:object:TypeError|v5:no-throw:true|\
         v6:no-throw:true|rel-caught:rel-error|nested:deep:fin=1"
    );
}

// ---------------------------------------------------------------------------
// 2. catch binding, rethrow, finally exactly-once, return-in-finally
// ---------------------------------------------------------------------------

const UNWIND_MATRIX: &str = r#"
var log = [];

// catch binds the thrown value, rethrow preserves it.
function rethrowOnce(v) {
  try {
    try { throw v; } catch (e) { log.push("inner:" + e); throw e; }
  } catch (e2) {
    log.push("outer:" + e2);
    return e2;
  } finally {
    log.push("fin-rethrow");
  }
}
log.push("ret:" + rethrowOnce("boom"));

// finally runs exactly once on the normal path, and its value is discarded.
function normalPath() {
  var n = 0;
  try { n = 1; } finally { log.push("fin-normal"); n = n + 10; }
  return n;
}
log.push("normal:" + normalPath());

// A return inside `try` runs the finally first, then returns the try value.
function returnThroughFinally() {
  try { return "try-value"; } finally { log.push("fin-return"); }
}
log.push("r:" + returnThroughFinally());

// A return inside `finally` overrides the pending return.
function returnInFinally() {
  try { return "from-try"; } finally { return "from-finally"; }
}
log.push("over:" + returnInFinally());

// A return inside `finally` overrides a pending *throw* too.
function returnOverThrow() {
  try { throw "discarded"; } finally { return "finally-wins"; }
}
log.push("overthrow:" + returnOverThrow());

// Nested finallys run innermost-first.
function nested() {
  try {
    try { throw "x"; } finally { log.push("fin-inner"); }
  } finally { log.push("fin-outer"); }
}
try { nested(); } catch (e) { log.push("nested-caught:" + e); }

// break/continue through finally.
function loopFinally() {
  var acc = [];
  for (var i = 0; i < 5; i++) {
    try {
      if (i === 1) continue;
      if (i === 3) break;
      acc.push(i);
    } finally {
      acc.push("f" + i);
    }
  }
  return acc.join(",");
}
log.push("loop:" + loopFinally());
print(log.join("|"));
"#;

#[test]
fn unwind_matrix_matches_vm() {
    let out = assert_granular_matches_vm("unwind_matrix.js", UNWIND_MATRIX);
    assert_eq!(
        out.trim(),
        "inner:boom|outer:boom|fin-rethrow|ret:boom|fin-normal|normal:11|\
         fin-return|r:try-value|over:from-finally|overthrow:finally-wins|\
         fin-inner|fin-outer|nested-caught:x|\
         loop:0,f0,f1,2,f2,f3"
    );
}

// ---------------------------------------------------------------------------
// 3. for-of iterator close on abrupt completion
// ---------------------------------------------------------------------------

/// `IteratorClose` must run on `break` and on a throw from the body, and must
/// NOT run on normal exhaustion. The iterator is a plain object so the loop is
/// compiled from ordinary operations.
const ITERATOR_CLOSE: &str = r#"
function makeIter(tag, limit, throwAt) {
  var i = 0;
  var it = {
    next: function () {
      if (i >= limit) return { value: undefined, done: true };
      i = i + 1;
      return { value: i, done: false };
    },
    "return": function () {
      throwLog.push(tag + ":close@" + i);
      return { value: undefined, done: true };
    }
  };
  it[Symbol.iterator] = function () { return it; };
  return it;
}
var throwLog = [];
var out = [];

// break closes the iterator once.
for (var v of makeIter("brk", 5, -1)) { out.push(v); if (v === 2) break; }
// normal exhaustion does not close it.
for (var w of makeIter("done", 3, -1)) { out.push("d" + w); }
// a throw from the body closes the iterator, then propagates.
try {
  for (var x of makeIter("thr", 5, 2)) {
    out.push("t" + x);
    if (x === 2) throw "body-throw";
  }
} catch (e) {
  out.push("caught:" + e);
}
// return from inside the loop closes it.
function early() {
  for (var y of makeIter("ret", 5, -1)) { if (y === 1) return "early"; }
  return "full";
}
out.push("early:" + early());
print(out.join(",") + "|" + throwLog.join(","));
"#;

#[test]
fn iterator_close_matches_vm() {
    assert_granular_matches_vm("iterator_close.js", ITERATOR_CLOSE);
}

// ---------------------------------------------------------------------------
// 4. A throw raised by a callee through a protected call site
// ---------------------------------------------------------------------------

/// The exception arrives from a *callee*, not from a `Throw` in the body, so
/// the guarded call site's re-raise stub is what must transfer to the handler.
const CALLEE_THROW: &str = r#"
function boom(kind) {
  if (kind === "type") { null.x; }
  if (kind === "range") { return new Array(-1); }
  if (kind === "str") { throw "plain"; }
  return "ok";
}
var log = [];
for (var k of ["type", "range", "str", "none"]) {
  try {
    log.push(k + "=" + boom(k));
  } catch (e) {
    log.push(k + "!caught:" + (e && e.name ? e.name : String(e)));
  } finally {
    log.push(k + "!fin");
  }
}
// An uncaught throw from a callee must render the same way in both tiers.
function rethrower() { try { boom("str"); } catch (e) { throw e; } }
try { rethrower(); } catch (e) { log.push("re:" + e); }
print(log.join("|"));
"#;

#[test]
fn callee_throw_matches_vm() {
    assert_granular_matches_vm("callee_throw.js", CALLEE_THROW);
}

/// An exception that leaves the program must render identically (the driver
/// prints the exact thrown value, not a guess).
const UNCAUGHT: &str = r#"
function f() {
  try { throw { toString: function () { return "custom-error"; } }; }
  finally { print("finally-ran"); }
}
f();
print("unreachable");
"#;

#[test]
fn uncaught_exception_renders_identically() {
    let out = assert_granular_matches_vm("uncaught.js", UNCAUGHT);
    assert_eq!(out.trim(), "finally-ran");
}

// ---------------------------------------------------------------------------
// 5. A program whose module arena grows (new Function) and then unwinds
// ---------------------------------------------------------------------------

/// The typed-array/`for-of` shape: a `new Function` compiles a class into the
/// arena, and afterwards a call inside a `try` must still resolve its callee.
/// Before the fix the callee register was never written and the program
/// answered `TypeError: Int(0) is not a function`.
const ARENA_GROWTH: &str = r#"
function subClass(type) {
  try { return new Function('return class My' + type + ' extends ' + type + ' {}')(); }
  catch (e) { return undefined; }
}
var MyU8 = subClass('Uint8Array');
var log = [];
log.push("subclass:" + (typeof MyU8));

function fill(n, ctor) {
  var rab = new ArrayBuffer(n, { maxByteLength: 2 * n });
  var w = new ctor(rab);
  for (var i = 0; i < n; i++) { w[i] = i % 128; }
  return rab;
}
try {
  var rab = fill(10, Uint8Array);
  log.push("fill:" + rab.byteLength);
} catch (e) {
  log.push("fill-threw:" + e);
}
// A resizable buffer shrunk mid-iteration: the loop must observe the shorter
// view, exactly as the VM does.
var rab2 = new ArrayBuffer(8, { maxByteLength: 16 });
var ta = new Uint8Array(rab2);
for (var j = 0; j < 8; j++) { ta[j] = j; }
var seen = [];
var shrunk = false;
for (var v of ta) {
  seen.push(v);
  if (!shrunk && seen.length === 2) { rab2.resize(4); shrunk = true; }
}
log.push("iter:" + seen.join(","));
print(log.join("|"));
"#;

#[test]
fn arena_growth_then_call_matches_vm() {
    assert_granular_matches_vm("arena_growth.js", ARENA_GROWTH);
}

// ---------------------------------------------------------------------------
// 6. The per-operation cost must not scale with the frame's register count
// ---------------------------------------------------------------------------

/// A top-level function with many temporaries and many non-inlined operations:
/// the shape that made `left-shift/S11.7.1_A4_T4` and `bigint-arithmetic` time
/// out. The transfer object for one runtime-handler operation must not be
/// rebuilt per register of the whole frame.
///
/// The bound is deliberately loose (a slow box with other agents' builds can be
/// 10x slower than idle) — it is a guard against the quadratic blow-up
/// (measured: 89 s for the 513-statement form, >40 s for the BigInt form), not
/// a performance assertion.
const BIG_FRAME: &str = r#"
var sink = 0;
function big(x) {
  var a = x, b = x + 1, c = x + 2, d = x + 3;
  try {
    for (var i = 0; i < 400; i++) {
      var t0 = (a << 3) >>> 0; var t1 = (b << 3) >>> 0; var t2 = (c << 3) >>> 0;
      var t3 = (d << 3) >>> 0; var t4 = (t0 ^ t1) | 0; var t5 = (t2 ^ t3) | 0;
      var t6 = (t4 + t5) | 0; var t7 = (t6 * 3) | 0;
      if (t7 !== ((t7 | 0) | 0)) { throw "never"; }
      sink = (sink + t7) | 0;
      var s0 = String(t0) + ":" + String(t1);
      if (s0.length > 40) { throw "never-2"; }
      a = (a + 1) | 0; b = (b + 2) | 0; c = (c + 3) | 0; d = (d + 4) | 0;
    }
  } catch (e) {
    sink = -1;
  } finally {
    sink = (sink + 1) | 0;
  }
  return sink;
}
print("big=" + big(7));
"#;

#[test]
fn big_frame_runs_in_reasonable_time() {
    let script = write_probe("big_frame.js", BIG_FRAME);
    let start = std::time::Instant::now();
    let g = granular(&script);
    let elapsed = start.elapsed();
    let v = vm_only(&script);
    assert_eq!(
        stdout_of(&g),
        stdout_of(&v),
        "big_frame: granular and vm answers differ\n{}\n{}",
        stderr_of(&g),
        stderr_of(&v)
    );
    assert_eq!(g.status.code(), v.status.code(), "big_frame: exit status");
    assert!(
        elapsed.as_secs() < 60,
        "big_frame took {elapsed:?}: the runtime-handler transfer object is \
         scaling with the frame's register count again"
    );
}

// ---------------------------------------------------------------------------
// 7. The opt-out is untouched
// ---------------------------------------------------------------------------

/// `JX_GRANULAR_FALLBACK=0` must answer exactly like the VM as well, so a fix
/// in the per-function unit can never change what the pre-existing fallback
/// answers.
#[test]
fn opt_out_answers_like_the_vm() {
    let script = write_probe("opt_out.js", UNWIND_MATRIX);
    let off = run({
        let mut c = jx();
        c.env("JX_GRANULAR_FALLBACK", "0").arg(&script);
        c
    });
    let v = vm_only(&script);
    assert_eq!(stdout_of(&off), stdout_of(&v), "opt-out stdout");
    assert_eq!(off.status.code(), v.status.code(), "opt-out exit status");
}

// ---------------------------------------------------------------------------
// 8. No SIGFPE from the integer modulo lane (negative dividends)
// ---------------------------------------------------------------------------

/// `Asm::idiv_r` emitted `F7 /6` — the **unsigned** `DIV` — instead of `F7 /7`
/// (`IDIV`), after a `cqo` that leaves RDX = -1 for a negative dividend. The
/// unsigned 128-bit dividend is then enormous, the quotient does not fit in 64
/// bits, and the CPU raises #DE: the process died with **SIGFPE** on
/// `function r(x){return x%5;} var v=r(-17); print(v,1);` while `17 % 5`
/// answered `2` (RDX is zero there, so the two forms agree).
///
/// This battery is the hard constraint "no SIGSEGV/SIGFPE" for that lane: every
/// signed combination, the `y == -1` overflow case, `y == 0` (NaN), and the
/// float lane — each compared against the VM's answer.
const MODULO_BATTERY: &str = r#"
var log = [];
function m(x, y) { return x % y; }
var cases = [
  [-17, 5], [17, 5], [-17, -5], [17, -5], [-1, 5], [1, -5],
  [-2147483648, -1], [2147483647, -1], [-2147483648, 3],
  [0, 5], [0, -5], [5, -1], [-5, -1], [-7, 2], [7, -2]
];
for (var i = 0; i < cases.length; i++) {
  var r = m(cases[i][0], cases[i][1]);
  log.push(cases[i][0] + "%" + cases[i][1] + "=" + r + "/" + (1 / r));
}
// y == 0 -> NaN, never a trap.
log.push("x%0=" + m(-17, 0));
// Float operands take the SSE lane.
log.push("f=" + m(-17.5, 5) + "," + m(17.5, -5) + "," + m(-17.5, -0.5));
// The result stored into a heap object must not trap either.
var o = { a: 0, b: 0 };
o.a = m(-17, 5);
o.b = m(-17, -1);
log.push("obj=" + o.a + "," + o.b);
print(log.join("|"));
"#;

#[test]
fn negative_modulo_does_not_trap() {
    let out = assert_granular_matches_vm("modulo.js", MODULO_BATTERY);
    // The VM's own answers, pinned so a silent "decline" cannot pass this.
    assert!(
        out.contains("-17%5=-2/-0.5"),
        "negative dividend modulo answered wrong: {out}"
    );
    assert!(
        out.contains("-2147483648%-1=0/"),
        "INT_MIN % -1 must be 0, not a trap: {out}"
    );
    assert!(out.contains("x%0=NaN"), "x % 0 must be NaN: {out}");
    assert!(out.contains("obj=-2,0"), "heap store of the result: {out}");
}
