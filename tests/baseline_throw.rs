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

// ---------------------------------------------------------------------------
// 9. A caught throw must survive a *compacting* collection
// ---------------------------------------------------------------------------
//
// The runtime handler runs one parked operation on the JX-VM through a
// **transfer object** published on the global record. A collection inside that
// sub-run *compacts* the semantic heap at this container's default budget
// (`JX-GC: … arena 4096->106 compacted=1`, once per cycle), and a compaction
// renumbers every live object: an `ObjectRef` held in the helper's Rust locals
// then names a different object — or none, once the arena is shorter than the
// index. The synthetic catch-all handler publishes a thrown operation *on the
// transfer object*, so with a stale index that marker could not be read back,
// the `Throw` was taken for a completed operation (an op with no `dst` answers
// ST_OK), and the exception was **silently dropped**: the activation ran the
// next instruction and the callee appeared to return.
//
// Measured before the fix (8-line reproducer, no strings, no user allocation):
// `thrown=4000 caught=3999`, exactly one lost catch per compaction, at round
// 397 of 400 — and three over 2 000 rounds, matching the three compactions the
// GC log reports for that run. The old battery could not see it: its largest
// throw loop was `i < 400`, an order of magnitude below the ~4 000-throw loss
// point.
//
// Every test below therefore (a) crosses at least one compaction boundary, and
// (b) turns the demote latch **off** (`JX_NATIVE_DEMOTE=0`), because the latch
// hands part of the hot body to the interpreter mid-run
// (`JX-GRANULAR-STATS: … demoted=2`), so *which* parks run natively — and
// therefore which compaction lands inside one — depends on when it fires. The
// same defect has been observed as `NaN`, as `466341`, and as the right number
// for that reason; a test that lets the latch run is not deterministic about
// what it measured.

/// Forced per-function native execution that **stays** native for the whole
/// run.
fn granular_native(script: &PathBuf) -> Output {
    run({
        let mut c = jx();
        c.env("JX_GRANULAR_FALLBACK", "1")
            .env("JX_NATIVE_DEMOTE", "0")
            .env("JX_TRACE_TIER", "1")
            .arg(script);
        c
    })
}

/// The value of one `name=<digits>` field in the driver's `JX-GRANULAR-STATS`
/// line, or `None` when the line is absent.
fn stat_value(stderr: &str, name: &str) -> Option<u64> {
    let i = stderr.find(name)?;
    let rest = &stderr[i + name.len()..];
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        return None;
    }
    digits.parse().ok()
}

/// `granular_native` vs the JX-VM, requiring (1) the native tier to have
/// answered the program — a fall back to the interpreter would make the
/// comparison vacuous — (2) the demote latch not to have fired, and (3) the two
/// answers to be identical in stdout, exit status and rendered exception.
/// Returns the shared stdout.
fn assert_native_matches_vm(name: &str, src: &str) -> String {
    let script = write_probe(name, src);
    let g = granular_native(&script);
    let v = vm_only(&script);
    let ge = stderr_of(&g);
    let ve = stderr_of(&v);
    let gs = stdout_of(&g);
    let vs = stdout_of(&v);
    assert!(
        ge.contains("JX-TIER: tier1"),
        "[{name}] the program did not run on the per-function native tier, so \
         this test does not exercise the native unwinder\nstderr:\n{ge}"
    );
    assert_eq!(
        stat_value(&ge, "demoted="),
        Some(0),
        "[{name}] the demote latch fired despite JX_NATIVE_DEMOTE=0, so the \
         interpreter may have answered part of the run\nstderr:\n{ge}"
    );
    assert!(
        stat_value(&ge, "native_calls=").unwrap_or(0) > 0,
        "[{name}] no native call was taken (native_calls=0)\nstderr:\n{ge}"
    );
    assert_eq!(
        gs, vs,
        "[{name}] stdout differs between the per-function native path (latch \
         off) and the VM\nnative stderr:\n{ge}\nvm stderr:\n{ve}"
    );
    assert_eq!(
        g.status.code(),
        v.status.code(),
        "[{name}] exit status differs: native {:?} vs vm {:?}\n\
         native stderr:\n{ge}\nvm stderr:\n{ve}",
        g.status.code(),
        v.status.code()
    );
    assert_eq!(
        vm_message(&ge),
        vm_message(&ve),
        "[{name}] the rendered exception differs between the native path and \
         the VM"
    );
    gs
}

/// One catch per iteration, ten per outer round: 20 000 caught throws over
/// 2 000 rounds, i.e. three compaction cycles. `thrown` is counted *inside* the
/// callee immediately before its `throw`, so `thrown == caught` is the
/// invariant a lost catch breaks — and a lost catch cannot be confused with a
/// throw that never happened.
const THROW_ACROSS_COMPACTIONS: &str = r#"
function mayThrow(i) { if ((i & 1) === 0) { thrown = thrown + 1; throw (i % 10); } return 0; }
var thrown = 0, caught = 0, sum = 0;
for (var r = 0; r < 2000; r = r + 1) {
  for (var i = 0; i < 20; i = i + 1) {
    try { mayThrow(i + r); } catch (e) { caught = caught + 1; sum = sum + e; }
  }
}
print("thrown=" + thrown + " caught=" + caught + " sum=" + sum);
"#;

#[test]
fn caught_throw_survives_compaction() {
    let out = assert_native_matches_vm("compaction_throw.js", THROW_ACROSS_COMPACTIONS);
    assert_eq!(
        out.trim(),
        "thrown=20000 caught=20000 sum=80000",
        "a caught throw was lost (or gained) across a compaction: {out}"
    );
}

/// A `finally` on the path plus a rethrow, all in a **handler-bearing body that
/// is compiled natively** (`mid` owns the `try`/`catch`/`finally`). The throw
/// crosses two parks (the callee's `throw` and the rethrow's) each round.
const FINALLY_RETHROW_ACROSS_COMPACTIONS: &str = r#"
function leaf(i) { if ((i & 1) === 0) { throw (i % 7); } return i; }
function mid(i) {
  try { return leaf(i); }
  catch (e) { throw (e + 100); }
  finally { fin = fin + 1; }
}
var fin = 0, caught = 0, sum = 0;
for (var r = 0; r < 2000; r = r + 1) {
  for (var i = 0; i < 20; i = i + 1) {
    try { mid(i + r); } catch (e) { caught = caught + 1; sum = sum + e; }
  }
}
print("caught=" + caught + " fin=" + fin + " sum=" + sum);
"#;

#[test]
fn finally_and_rethrow_survive_compaction() {
    let out = assert_native_matches_vm("compaction_finally.js", FINALLY_RETHROW_ACROSS_COMPACTIONS);
    assert_eq!(
        out.trim(),
        "caught=20000 fin=40000 sum=2060005",
        "a rethrow through a finally was lost or re-run across a compaction: {out}"
    );
}

/// The loss point swept: the first compaction lands at ~4 096 parks, so 7 000
/// and 8 000 iterations are *below* it (they must agree anyway — this pins the
/// boundary rather than assuming it), while 12 000 and 20 000 are past it.
fn sweep_source(n: usize) -> String {
    format!(
        r#"
function boom(i) {{ if ((i % 3) === 0) {{ thrown = thrown + 1; throw i; }} return i; }}
var N = {n}, thrown = 0, caught = 0, sum = 0;
for (var i = 0; i < N; i = i + 1) {{
  try {{ boom(i); }} catch (e) {{ caught = caught + 1; sum = sum + e; }}
}}
print("n=" + N + " thrown=" + thrown + " caught=" + caught + " equal=" + (thrown === caught) + " sum=" + sum);
"#
    )
}

#[test]
fn caught_equals_thrown_sweep() {
    // One assertion per size, so a size-dependent loss is located instead of
    // averaged away. 7 000 -> 2 334 throws, 8 000 -> 2 667 (both below the first
    // compaction), 12 000 -> 4 000 and 20 000 -> 6 667 throws (past it).
    for n in [7000usize, 8000, 12000, 20000] {
        let name = format!("sweep_{n}.js");
        let src = sweep_source(n);
        let out = assert_native_matches_vm(&name, &src);
        assert!(
            out.contains("equal=true"),
            "[{name}] caught != thrown, so a throw was lost: {out}"
        );
    }
}

/// A throw out of a **native helper** (`JSON.parse`, `Array(-1)`, a nullish
/// read, and a plain throw) inside a loop past 10 000 iterations: the exception
/// is raised by the VM inside the park, not by a `Throw` in the compiled body.
const HELPER_THROW_ACROSS_COMPACTIONS: &str = r#"
function helper(kind, k) {
  if (kind === 0) { return JSON.parse("{bad"); }
  if (kind === 1) { return new Array(-1); }
  if (kind === 2) { var o = null; return o.x; }
  throw "plain" + k;
}
var caught = 0, types = "";
for (var i = 0; i < 12000; i = i + 1) {
  try { helper(i % 4, i); } catch (e) { caught = caught + 1; types = types + (e && e.name ? e.name : "str"); }
}
print("caught=" + caught + " len=" + types.length + " tail=" + types.substring(types.length - 9));
"#;

#[test]
fn helper_throw_survives_compaction() {
    let out = assert_native_matches_vm("compaction_helper.js", HELPER_THROW_ACROSS_COMPACTIONS);
    assert_eq!(
        out.trim(),
        "caught=12000 len=99000 tail=eErrorstr",
        "a throw raised by a native helper was lost across a compaction: {out}"
    );
}

/// The `str_length` lane at scale: 20 000 caught `Error`s whose `message` is
/// read back through `e.message.length`, plus the running checksum. `lens` is
/// the aggregate the lane answers, so a single wrong length moves it and a lost
/// catch moves `caught`.
const STR_LENGTH_AT_SCALE: &str = r#"
function boom(i) { if ((i & 1) === 0) { throw new Error("bad" + (i % 10)); } return i; }
var acc = 0, caught = 0, lens = 0;
for (var r = 0; r < 2000; r = r + 1) {
  for (var i = 0; i < 20; i = i + 1) {
    try { acc = (acc + boom(i + r)) % 1000003; }
    catch (e) { caught = caught + 1; lens = lens + e.message.length; acc = (acc + e.message.length) % 1000003; }
  }
}
print("acc=" + acc + " caught=" + caught + " lens=" + lens);
"#;

#[test]
fn string_length_aggregate_at_scale() {
    let out = assert_native_matches_vm("strlen_scale.js", STR_LENGTH_AT_SCALE);
    assert_eq!(
        out.trim(),
        "acc=259940 caught=20000 lens=80000",
        "the primitive-string length lane (or the catch count) answered wrong \
         at scale: {out}"
    );
}

/// A handler that lives in a **closure**, called 20 000 times: the caught
/// binding and the closure's own state must survive every compaction the parks
/// trigger, and the second call after the loop pins that the closure is still
/// the same one.
const CLOSURE_HANDLER_AT_SCALE: &str = r#"
function makeCounter() {
  var n = 0;
  return function (i) {
    try { if ((i & 1) === 0) { throw i; } n = n + 1; }
    catch (e) { n = (n + e + 1000) % 1000003; }
    return n;
  };
}
var c = makeCounter(), k = 0;
for (var i = 0; i < 20000; i = i + 1) { k = c(i); }
print("k=" + k + " n=" + c(2));
"#;

#[test]
fn closure_handler_survives_compaction() {
    let out = assert_native_matches_vm("compaction_closure.js", CLOSURE_HANDLER_AT_SCALE);
    assert_eq!(
        out.trim(),
        "k=999673 n=672",
        "a closure-resident handler answered wrong across a compaction: {out}"
    );
}

// ---------------------------------------------------------------------------
// 10. The in-tree throw/catch differential (tests/diff/throw_park_diff.js)
// ---------------------------------------------------------------------------

/// `tests/diff/throw_park_diff.js` owns its expected values (one `ok`/`FAIL`
/// line per assertion, 160+ of them), so it needs no second engine on the box:
/// run it on the per-function native path and on the JX-VM, require the two
/// outputs to be identical, and require zero `FAIL` lines.
///
/// It covers the breadth the single probes above cannot — the caught value's
/// shape, nesting, rethrow, `finally` on every abrupt completion, optional and
/// per-iteration catch bindings, throws one/three/five frames deep, a `try` in
/// a loop past 10 000 iterations, builtins that throw with `instanceof`,
/// `gen.throw()`/`finally` on `gen.return()`, class methods and a throwing
/// getter, a closure-resident handler, and 60 size-parameterised cases — and it
/// includes the 20 000-catch compaction loop, which is what makes it fail on the
/// defect this section exists for.
#[test]
fn throw_park_differential_matches_vm() {
    let script =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/diff/throw_park_diff.js");
    assert!(script.exists(), "missing {}", script.display());
    let src = std::fs::read_to_string(&script).expect("read throw_park_diff.js");
    let out = assert_native_matches_vm("throw_park_diff.js", &src);
    let fails = out
        .lines()
        .filter(|l| l.starts_with("FAIL "))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(fails.is_empty(), "the differential reported failures:\n{fails}");
    let last = out.lines().last().unwrap_or("");
    assert!(
        last.starts_with("ASSERTIONS ") && last.ends_with("FAILURES 0"),
        "the differential did not reach its summary line: {last:?}"
    );
    let count: usize = last
        .trim_start_matches("ASSERTIONS ")
        .split_whitespace()
        .next()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    assert!(
        count >= 150,
        "the differential shrank to {count} assertions; the release evidence needs 150+"
    );
}
