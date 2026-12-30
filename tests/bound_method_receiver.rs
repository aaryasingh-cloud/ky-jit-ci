//! `Value::BuiltinMethod` receivers — evidence suite.
//!
//! ## Why this file exists
//!
//! A `Value` can carry a heap reference inside another variant:
//!
//! ```text
//! Value::Object(ObjectRef)                                  // the obvious one
//! Value::BuiltinMethod { receiver: Box<Value::Object(_)>, .. } // the nested one
//! ```
//!
//! `o.hasOwnProperty`, `arr.push`, `o.toString` and — the observable one —
//! the `resolve`/`reject` of `Promise.withResolvers()` are all builtin-method
//! values whose `receiver` is a live object. `backend::baseline`'s park takes
//! the native frames **out** of the interpreter, so the collector cannot see
//! them: it pins their value slots by hand and re-resolves them afterwards. A
//! walker that pins only slots whose value *is* `Value::Object` therefore
//! leaves every nested receiver (a) collectible and (b) holding a stale index
//! after a compaction — a use-after-free and a wrong answer, not a decline.
//!
//! The measured symptom, on the granular-native path with the demote latch
//! off (`JX_GRANULAR_FALLBACK=1 JX_NATIVE_DEMOTE=0`):
//!
//! ```text
//! var res = Promise.withResolvers().resolve;   // receiver = the promise cell
//! churn(2500);                                 // forces a compacting collection
//! res(42);                                     // -> "invalid Promise resolving cell"
//! ```
//!
//! The VM (`--tier=vm-only`) answers `none` (no error), and so does node.
//!
//! ## What these tests hold to account
//!
//! * the whole bound-receiver differential (`tests/diff/bound_receiver_diff.js`)
//!   answers exactly what the JX-VM answers, on both tiers, with zero `FAIL`
//!   lines and at least 60 assertions;
//! * the native arm really is native (`JX-TIER: tier1`, `demoted=0`,
//!   `native_calls>0`), so a test cannot pass by silently falling back;
//! * the heap really compacts during the differential (`JX_GC_STATS=1` reports
//!   `compacted=1`), so the relocation under test actually happened;
//! * the resolving cell — the one nested receiver whose use is observable —
//!   survives, both when its promise is kept (a missed *remap*) and when it is
//!   reachable only through the bound method (a missed *pin*).

use std::path::PathBuf;
use std::process::{Command, Output};

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

/// A `jx` invocation with every tier-selection variable removed, so a test
/// observes the tier it asks for rather than the environment it inherited.
fn jx() -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_jx"));
    c.env_remove("JX_FORCE_VM")
        .env_remove("JX_BASELINE_NATIVE")
        .env_remove("JX_TIER2")
        .env_remove("JX_GRANULAR_FALLBACK")
        .env_remove("JX_NATIVE_DEMOTE")
        .env_remove("JX_BACKEND")
        .env_remove("JX_TRACE_TIER")
        .env_remove("JX_GC_STATS")
        .env_remove("JX_BL_DEBUG");
    c
}

fn run(c: &mut Command) -> Output {
    c.output().expect("spawn jx")
}

fn stdout_of(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).to_string()
}

fn stderr_of(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).to_string()
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join("jx-bound-receiver-tests");
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    dir.join(name)
}

fn write_probe(name: &str, src: &str) -> PathBuf {
    let p = scratch(name);
    std::fs::write(&p, src).expect("write probe");
    p
}

/// The granular native path, with the runtime demote latch **off**: with the
/// latch on, a park-heavy frame is handed to the JX-VM, which would hide the
/// defect this suite exists to pin.
fn granular_native(script: &PathBuf) -> Output {
    let mut c = jx();
    c.env("JX_GRANULAR_FALLBACK", "1")
        .env("JX_NATIVE_DEMOTE", "0")
        .env("JX_TRACE_TIER", "1");
    run(c.arg(script))
}

fn vm_only(script: &PathBuf) -> Output {
    let mut c = jx();
    run(c.arg("--tier=vm-only").arg(script))
}

fn differential_script() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/diff/bound_receiver_diff.js")
}

fn assertions_in(stdout: &str) -> usize {
    stdout.lines().filter(|l| l.starts_with("ok ")).count()
}

/// `native_calls=N` out of the granular statistics line.
fn native_calls(stderr: &str) -> Option<u64> {
    let line = stderr.lines().find(|l| l.contains("JX-GRANULAR-STATS"))?;
    line.split_whitespace()
        .find_map(|f| f.strip_prefix("native_calls="))
        .and_then(|v| v.parse().ok())
}

// ---------------------------------------------------------------------------
// 1. the differential, on both tiers
// ---------------------------------------------------------------------------

#[test]
fn bound_receiver_differential_matches_vm() {
    let script = differential_script();
    assert!(script.exists(), "missing differential: {}", script.display());
    let native = granular_native(&script);
    let vm = vm_only(&script);
    let (ns, vs) = (stdout_of(&native), stdout_of(&vm));
    assert_eq!(
        ns, vs,
        "stdout differs between the granular native path and the VM\n\
         native stderr:\n{}\nvm stderr:\n{}",
        stderr_of(&native),
        stderr_of(&vm)
    );
    assert_eq!(
        native.status.code(),
        Some(0),
        "the native arm must answer normally, stderr:\n{}",
        stderr_of(&native)
    );
    assert!(
        !ns.contains("FAIL"),
        "the differential reported failures:\n{}",
        ns.lines().filter(|l| l.starts_with("FAIL")).collect::<Vec<_>>().join("\n")
    );
    assert!(ns.contains("fails=0"), "the differential must end with fails=0:\n{}", ns.lines().last().unwrap_or(""));
    let assertions = assertions_in(&ns);
    assert!(assertions >= 60, "only {assertions} assertions ran, need >= 60");
    // The answers are the engine's own claim; the *routing* is checked too, so
    // a pass by falling back to the interpreter is not evidence.
    let err = stderr_of(&native);
    assert!(err.contains("JX-TIER: tier1"), "the native arm must stay on tier1, stderr:\n{err}");
    assert!(err.contains("demoted=0"), "no body may be demoted on this path, stderr:\n{err}");
    let calls = native_calls(&err).expect("the granular statistics line must be present");
    assert!(calls > 0, "the native arm made no native calls, so it proved nothing");
}

// ---------------------------------------------------------------------------
// 2. the heap really compacts during the differential
// ---------------------------------------------------------------------------

#[test]
fn the_differential_forces_a_compaction() {
    let script = differential_script();
    let mut c = jx();
    c.env("JX_GRANULAR_FALLBACK", "1")
        .env("JX_NATIVE_DEMOTE", "0")
        .env("JX_GC_STATS", "1");
    let out = run(c.arg(&script));
    let err = stderr_of(&out);
    assert!(
        err.contains("JX-GC: #"),
        "the differential must collect at all, stderr:\n{err}"
    );
    assert!(
        err.contains("compacted=1"),
        "the differential must *relocate* (a collection that does not compact \
         cannot expose a stale index), stderr:\n{err}"
    );
    let compactions = err.matches("compacted=1").count();
    assert!(
        compactions >= 2,
        "one relocation is not a differential: {compactions} compactions"
    );
}

// ---------------------------------------------------------------------------
// 3. the resolving cell — the observable nested receiver
// ---------------------------------------------------------------------------

/// `resolve`/`reject` from `Promise.withResolvers()` are the nested receivers
/// whose use is observable: `PromiseInternal.resolve` consumes the *stored*
/// receiver, so a stale index settles the wrong cell and the engine raises
/// `invalid Promise resolving cell` where the spec says nothing at all.
const PROMISE_CELL: &str = r#"
function churn(k) {
  var acc = 0;
  for (var i = 0; i < k; i = i + 1) {
    var o = { a: i, b: i + 1, c: "s" + i };
    acc = acc + o.a;
  }
  return acc;
}

// (a) the capability's promise is kept, so the cell must be *followed*.
var kept = Promise.withResolvers();
var keptResolve = kept.resolve;
churn(2500);
var keptErr = "none";
try { keptResolve(42); } catch (e) { keptErr = String(e); }
kept.promise.catch(function () {});

// (b) nothing but the bound method holds the cell, so it must be *pinned*.
var only = Promise.withResolvers().resolve;
churn(2500);
var onlyErr = "none";
try { only(42); } catch (e) { onlyErr = String(e); }

print("kept=" + keptErr + " only=" + onlyErr);
"#;

#[test]
fn a_resolving_cell_survives_a_compacting_collection() {
    let script = write_probe("promise_cell.js", PROMISE_CELL);
    let native = granular_native(&script);
    let vm = vm_only(&script);
    let (ns, vs) = (stdout_of(&native), stdout_of(&vm));
    assert_eq!(
        ns.trim(),
        "kept=none only=none",
        "the resolving cell did not survive; native stderr:\n{}",
        stderr_of(&native)
    );
    assert_eq!(ns, vs, "the native path and the VM disagree on the resolving cell");
    assert_eq!(native.status.code(), Some(0), "native stderr:\n{}", stderr_of(&native));
    let err = stderr_of(&native);
    assert!(err.contains("JX-TIER: tier1"), "not native, stderr:\n{err}");
    assert!(err.contains("demoted=0"), "demoted, stderr:\n{err}");
}

/// The same program must be *exercising* a compaction, not merely answering.
#[test]
fn the_resolving_cell_test_compacts() {
    let script = write_probe("promise_cell_stats.js", PROMISE_CELL);
    let mut c = jx();
    c.env("JX_GRANULAR_FALLBACK", "1")
        .env("JX_NATIVE_DEMOTE", "0")
        .env("JX_GC_STATS", "1");
    let out = run(c.arg(&script));
    let err = stderr_of(&out);
    assert!(err.contains("compacted=1"), "no relocation happened, stderr:\n{err}");
    assert_eq!(stdout_of(&out).trim(), "kept=none only=none");
}
