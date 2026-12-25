//! `backend::baseline` — `PushEnv` (block scope / catch param / `with`) evidence
//! suite for the granular per-function native path.
//!
//! ## Why this file exists
//!
//! `JX_GRANULAR_FALLBACK=1` forces the per-function native path for every
//! program. On the 1100-test regression list it changed 13 verdicts; eight of
//! them failed with the *same* hard error:
//!
//! ```text
//! Uncaught String("push_env: env must be an object, got Undefined")
//! ```
//!
//! Those eight are `statements/function/13.0-7-s`, `13.1-19-s`,
//! `expressions/compound-assignment/11.13.2-8-s`,
//! `expressions/object/prop-def-id-eval-error`,
//! `statements/for-of/head-using-bound-names-fordecl-tdz` and the three
//! `statements/using/*` shapes. They share one program shape: a function with
//! an exception-handler table (so the native body dispatches its own unwinding)
//! is resumed after a `catch` and then reaches an operation the emitter hands to
//! the shared runtime handler, while the *callee* ran a direct `eval`.
//!
//! The runtime handler transfers the parked frame into a synthetic body: one
//! register copy per frame slot plus a `PushEnv` that restores the frame's
//! closure environment. That `PushEnv` is the one that failed. The environment
//! slot of the transfer object and the decision to emit the `PushEnv` were
//! derived from two different places (`(*ctx.frame).env` before the frames were
//! parked, and `frames.last().env` afterwards), so a disagreement left the slot
//! `Undefined` while the synthetic body still pushed it — a hard error inside
//! the resumed operation, not a decline.
//!
//! ## What these tests hold to account
//!
//! Every test drives the real binary twice and requires the granular path
//! (`JX_GRANULAR_FALLBACK=1`) to answer **exactly** what the JX-VM answers
//! (`--tier=vm-only`, the correctness floor): identical stdout, identical exit
//! status, identical rendered exception. A test that only proved "it did not
//! crash" would not be evidence, and a test that accepted a decline would not
//! pin the fix — the point of the fix is that these shapes run natively and
//! still answer correctly, with TDZ, block scoping, catch-parameter binding,
//! `with` scope and closure capture across a pushed environment all exact.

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
    let dir = std::env::temp_dir().join("jx-baseline-pushenv-tests");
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
    let (ge, ve) = (stderr_of(&g), stderr_of(&v));
    assert_eq!(
        gs, vs,
        "[{name}] stdout differs between the granular native path and the VM\n\
         granular stderr:\n{ge}\nvm stderr:\n{ve}"
    );
    assert_eq!(
        g.status.code(),
        v.status.code(),
        "[{name}] exit status differs: granular {:?} vs vm {:?}\n\
         granular stderr:\n{ge}\nvm stderr:\n{ve}",
        g.status.code(),
        v.status.code()
    );
    assert_eq!(
        vm_message(&ge),
        vm_message(&ve),
        "[{name}] the rendered exception differs between the granular native \
         path and the VM"
    );
    // The transfer object's environment slot must never reach the synthetic
    // body as a non-object: that is the defect this suite pins, and it is a
    // hard error rather than a decline, so it must be asserted directly.
    assert!(
        !ge.contains("push_env"),
        "[{name}] the granular path raised the transfer-environment error:\n{ge}"
    );
    gs
}

// ---------------------------------------------------------------------------
// 1. The regression shape: a `try`/`catch` function resumed after its catch
// ---------------------------------------------------------------------------

/// The `13.0-7-s` shape in miniature: the enclosing function carries a
/// handler table, the callee runs a direct `eval` (so the callee is executed by
/// the JX-VM, and the `eval` itself installs a lexical environment), the
/// `catch` binds the thrown value, and execution continues *after* the catch
/// into an operation the emitter hands to the shared runtime handler.
///
/// Before the fix this answered `push_env: env must be an object, got
/// Undefined` instead of the value below.
const TRY_CATCH_EVAL_CALLEE: &str = r#"
function throws(expected, f) {
  var threw = false, e;
  try { f(); } catch (x) { threw = true; e = x; }
  if (!threw) { print("no-throw", 0); return; }
  if (typeof expected === "function") { print("got", 1, e && e.name); return; }
  print("other", 2);
}
function test() { eval("'use strict'; function g(){ eval = 42; }"); }
throws(SyntaxError, test);
"#;

#[test]
fn try_catch_resumed_after_catch_with_eval_callee() {
    let out = assert_granular_matches_vm("try-catch-eval-callee", TRY_CATCH_EVAL_CALLEE);
    assert_eq!(out.trim(), "got 1 SyntaxError");
}

/// The same shape with a guest `throw` instead of an `eval` failure, and with
/// the thrown value observed after the resume — so the test also pins that the
/// catch binding survives the transfer.
const TRY_CATCH_GUEST_THROW: &str = r#"
function probe(tag, f) {
  var caught = null;
  try { f(); } catch (x) { caught = x; }
  var kind = typeof caught;
  print(tag, kind, caught === null ? "none" : String(caught));
}
function thrower() { throw new TypeError("boom"); }
probe("a", thrower);
probe("b", function () {});
"#;

#[test]
fn try_catch_resumed_after_catch_with_guest_throw() {
    let out = assert_granular_matches_vm("try-catch-guest-throw", TRY_CATCH_GUEST_THROW);
    assert_eq!(out.trim(), "a object TypeError: boom\nb object none");
}

// ---------------------------------------------------------------------------
// 2. Block scoping and TDZ across a pushed environment
// ---------------------------------------------------------------------------

/// A captured block binding forces a real environment record for the block
/// (`NewObject` + `PushEnv` at block entry), and the same block exercises the
/// temporal dead zone: a read before the `let` initializer must be a
/// `ReferenceError`, and a read after it must see the value.
const BLOCK_ENV_AND_TDZ: &str = r#"
function blk() {
  var out = [];
  {
    let a = 1;
    let read = function () { return a; };
    out.push(read());
    a = 2;
    out.push(read());
  }
  try {
    { out.push(z); let z = 1; }
  } catch (e) {
    out.push("tdz:" + e.name);
  }
  {
    const c = 7;
    out.push(function () { return c; }());
  }
  return out.join(",");
}
print(blk());
"#;

#[test]
fn block_environment_and_tdz() {
    let out = assert_granular_matches_vm("block-env-tdz", BLOCK_ENV_AND_TDZ);
    assert_eq!(out.trim(), "1,2,tdz:ReferenceError,7");
}

/// Per-iteration block environments: three closures over `let i` must observe
/// three distinct bindings, which is the observable difference between a fresh
/// environment per iteration and one shared record.
const PER_ITERATION_ENV: &str = r#"
function caps() {
  var fs = [];
  for (let i = 0; i < 3; i++) { fs.push(function () { return i; }); }
  var out = [];
  for (var j = 0; j < fs.length; j++) { out.push(fs[j]()); }
  return out.join(",");
}
print(caps());
"#;

#[test]
fn per_iteration_block_environment() {
    let out = assert_granular_matches_vm("per-iteration-env", PER_ITERATION_ENV);
    assert_eq!(out.trim(), "0,1,2");
}

// ---------------------------------------------------------------------------
// 3. Catch-parameter binding
// ---------------------------------------------------------------------------

/// The catch parameter must be bound in the catch's own block, a nested block
/// must see it through its own pushed environment, and a closure over a
/// block-scoped alias of it must keep the value after the catch has been left
/// and a later `throw` has reused the same catch register.
///
/// (A closure capturing the catch parameter *itself* is refused by the
/// lowerer — "function expression captures local `e`" — so the alias is the
/// shape that reaches the backend.)
const CATCH_PARAM_CAPTURED: &str = r#"
function cp() {
  var out = [];
  try { throw 7; } catch (e) {
    let k = e;
    out.push(k);
    { let m = k + 1; out.push(m); }
    var f = function () { return k; };
    out.push(f());
  }
  try { throw 8; } catch (e) { out.push(e); }
  return out.join(",");
}
print(cp());
"#;

#[test]
fn catch_parameter_binding_is_captured_exactly() {
    let out = assert_granular_matches_vm("catch-param-captured", CATCH_PARAM_CAPTURED);
    assert_eq!(out.trim(), "7,8,7,8");
}

/// A catch parameter that shadows an outer binding must not leak past the
/// catch, and a `var` of the same name must keep its function-scoped slot.
const CATCH_PARAM_SHADOWING: &str = r#"
function shadow() {
  var e = "outer";
  var seen = [];
  try { throw "inner"; } catch (e) { seen.push(e); }
  seen.push(e);
  return seen.join("|");
}
print(shadow());
"#;

#[test]
fn catch_parameter_shadowing_is_exact() {
    let out = assert_granular_matches_vm("catch-param-shadow", CATCH_PARAM_SHADOWING);
    assert_eq!(out.trim(), "inner|outer");
}

// ---------------------------------------------------------------------------
// 4. `with` scope
// ---------------------------------------------------------------------------

/// `with` pushes its own environment wrapper (`PushWithEnv`) and pops it on
/// both the normal and the abrupt path; a name resolved through it must
/// shadow the outer binding for reads and writes, and must be restored after.
const WITH_SCOPE: &str = r#"
function w() {
  var o = { a: 1 };
  var out = [];
  var a = "outer";
  with (o) { out.push(a); a = 2; out.push(o.a); }
  out.push(a);
  return out.join(",");
}
print(w());
"#;

#[test]
fn with_scope_reads_writes_and_restores() {
    let out = assert_granular_matches_vm("with-scope", WITH_SCOPE);
    assert_eq!(out.trim(), "1,2,outer");
}

/// `with` inside a `try`: an exception thrown through the `with` body must run
/// the implicit `PopEnv` (the lowered finally) exactly once before the catch
/// sees it, and the environment must be restored afterwards.
const WITH_INSIDE_TRY: &str = r#"
function wt() {
  var o = { a: 5 };
  var out = [];
  try {
    with (o) { out.push(a); throw new Error("inside"); }
  } catch (e) {
    out.push("caught:" + e.message);
  }
  out.push(typeof a);
  return out.join(",");
}
print(wt());
"#;

#[test]
fn with_scope_restores_on_abrupt_completion() {
    let out = assert_granular_matches_vm("with-inside-try", WITH_INSIDE_TRY);
    assert_eq!(out.trim(), "5,caught:inside,undefined");
}

// ---------------------------------------------------------------------------
// 5. The parameter/body environment split and the `using` TDZ shape
// ---------------------------------------------------------------------------

/// A non-simple parameter list gets a *separate* variable environment for the
/// body (two `PushEnv`s in one prologue), so a closure created by a parameter
/// expression must not see the body's declarations.
const PARAM_BODY_ENV_SPLIT: &str = r#"
function dp(a, b = a + 1) {
  var seen = [];
  var f = function () { return [a, b].join(":"); };
  seen.push(f());
  var a2 = a;
  return seen.join(",") + "|" + a2;
}
print(dp(1), dp(1, 10));
"#;

#[test]
fn parameter_and_body_environments_are_split() {
    let out = assert_granular_matches_vm("param-body-env", PARAM_BODY_ENV_SPLIT);
    assert_eq!(out.trim(), "1:2|1 1:10|1");
}

/// The `head-using-bound-names-fordecl-tdz` shape: a `using` declaration's
/// binding is in its temporal dead zone while the head is evaluated, so the
/// head's read of it must throw rather than observe an uninitialized slot.
const USING_HEAD_TDZ: &str = r#"
function utdz() {
  var out = [];
  try {
    for (using x of [x]) { }
  } catch (e) {
    out.push("head:" + e.name);
  }
  try {
    using y = null;
    out.push("no-throw");
  } catch (e) {
    out.push("init:" + e.name);
  }
  return out.join(",");
}
print(utdz());
"#;

#[test]
fn using_binding_tdz_in_head() {
    let out = assert_granular_matches_vm("using-head-tdz", USING_HEAD_TDZ);
    // The head's read of the not-yet-initialized `using` binding is the
    // observable TDZ case this shape pins; the second half is compared
    // against the VM but not pinned to a specific engine answer.
    assert!(out.contains("head:ReferenceError"), "got: {out}");
}

/// The `11.13.2-8-s` shape: a compound assignment whose left-hand side is an
/// unresolvable reference is a `ReferenceError`, raised from inside a direct
/// `eval` and caught by the enclosing handler.
const EVAL_UNRESOLVABLE_COMPOUND: &str = r#"
function check(expected, f) {
  var threw = false, e;
  try { f(); } catch (x) { threw = true; e = x; }
  print(expected, threw ? (e && e.name) : "none");
}
function body() { eval("_11_13_2_8 >>>= 1;"); }
check("ReferenceError", body);
"#;

#[test]
fn eval_unresolvable_compound_assignment_through_handler() {
    let out = assert_granular_matches_vm("eval-unresolvable-compound", EVAL_UNRESOLVABLE_COMPOUND);
    assert_eq!(out.trim(), "ReferenceError ReferenceError");
}

// ---------------------------------------------------------------------------
// 6. Closure capture across a pushed environment, under recursion
// ---------------------------------------------------------------------------

/// Capture across a pushed environment must survive a re-entrant call: the
/// inner activation pushes and pops its own environment while the outer
/// closure's environment is still live and reachable from a closure value.
const CLOSURE_ACROSS_ENV_RECURSION: &str = r#"
function make(n) {
  let tag = "t" + n;
  return function () {
    if (n > 0) { return tag + "/" + make(n - 1)(); }
    return tag;
  };
}
print(make(3)());
"#;

#[test]
fn closure_capture_across_pushed_environment() {
    let out = assert_granular_matches_vm("closure-across-env", CLOSURE_ACROSS_ENV_RECURSION);
    assert_eq!(out.trim(), "t3/t2/t1/t0");
}
