//! Granular native fallback — evidence suite.
//!
//! ## The bug this pins
//!
//! A whole-program native decline used to cost the *whole program* its native
//! code: one unprovable read — a property read through a receiver the proofs
//! place at a `null`/`undefined` sentinel, which the SSA element path does not
//! model because JS throws a `TypeError` there — sent every function in the
//! program to the interpreter. Measured on `bench/richards_small.js`
//! (richards-50k) that granularity bug alone is ~2x: 10.5 s on the interpreter
//! against 5.3 s when the same program is allowed to run per-function native.
//!
//! ## The fix these tests hold to account
//!
//! A decline still happens (it is correct — the read throws, and the SSA
//! element path must not pretend it answers `undefined`), but it now falls back
//! to the **granular per-function native path** instead of the interpreter: the
//! verified bytecode is compiled function by function, a function the emitter
//! refuses is executed by the JX-VM at call time, and an operation the emitter
//! does not inline is executed by the JX-VM on the live frame. Nothing is
//! admitted that the verifier did not accept, so a per-function decline answers
//! exactly what the VM answers.
//!
//! Every test therefore compares the granular path against the VM
//! (`--tier=vm-only`), which is the correctness floor: identical stdout,
//! identical exit status, and the identical `TypeError` text. A test that only
//! proved "it did not crash" would not be evidence.
//!
//! `JX_GRANULAR_FALLBACK=0` restores the pre-existing interpreter fallback, and
//! `=1` forces the granular path for every program. The **default** policy is
//! `Safe`: the granular path is taken only for a program whose verified
//! bytecode carries no exception handler table, because unwinding is the path
//! the per-function unit hands back to the JX-VM per operation — and the one
//! where the 1100-test regression list measured divergence. The
//! `handler_table_...` test pins that boundary; the `granular_off_...` tests pin
//! that the opt-out is byte-identical.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

/// A `jx` invocation with every tier-selection variable removed, so the test
/// observes the shipped default rather than the environment it inherited.
fn jx() -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_jx"));
    c.env_remove("JX_FORCE_VM")
        .env_remove("JX_BASELINE_NATIVE")
        .env_remove("JX_TIER2")
        .env_remove("JX_GRANULAR_FALLBACK")
        .env_remove("JX_BACKEND")
        .env_remove("JX_TRACE_TIER");
    c
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join("jx-granular-fallback-tests");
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

fn vm_only(script: &Path) -> Output {
    run({
        let mut c = jx();
        c.arg("--tier=vm-only").arg(script);
        c
    })
}

fn default_tier(script: &Path) -> Output {
    run({
        let mut c = jx();
        c.arg(script);
        c
    })
}

/// The one unprovable read: `nullish` is a `null` constant, so the proofs place
/// the call's argument at a nullish sentinel and the element read through it is
/// a `TypeError` the SSA element path refuses. Everything else in the probe is
/// ordinary compilable code — two more functions and two hot loops — so a
/// whole-program decline is exactly the granularity bug.
const PROBE_COMPLETES: &str = r#"
var nullish = null;
function readThrough(o) { return o.x; }

function work(n) {
  var s = 0;
  for (var i = 0; i < n; i++) { s = (s + i * 3 - (i & 7)) | 0; }
  return s;
}

function classify(v) {
  if (v < 0) return "neg";
  if (v === 0) return "zero";
  return "pos";
}

print("work=" + work(200000));
print("classify=" + classify(-5) + "," + classify(0) + "," + classify(7));

// The unprovable read is *reachable in the IR* (so the lowering refuses it)
// but never executed at run time, so this program has a completion value and
// the two tiers can be compared on their whole output.
var guard = (1 / 3) > 1;
if (guard) { print(readThrough(nullish)); }
print("done");
"#;

/// The same unprovable read, executed: the program's own output up to that
/// point must survive, and the throw must be the exact `TypeError` node throws.
const PROBE_THROWS: &str = r#"
var nullish = null;
function readThrough(o) { return o.x; }
var s = 0;
for (var i = 0; i < 20000; i++) { s = (s + i * 3 - (i & 7)) | 0; }
print("before=" + s);
print(readThrough(nullish));
print("unreachable");
"#;

// ---------------------------------------------------------------------------
// 1. The decline still happens — and it is now per-function, not per-program
// ---------------------------------------------------------------------------

#[test]
fn one_unprovable_read_falls_back_per_function_not_per_program() {
    let script = write_probe("completes.js", PROBE_COMPLETES);
    let granular = run({
        let mut c = jx();
        c.env("JX_TRACE_TIER", "1").arg(&script);
        c
    });
    let trace = stderr_of(&granular);
    assert!(
        trace.contains("JX-NATIVE-DECLINED"),
        "the whole-program native path must still refuse the nullish read; trace:\n{trace}"
    );
    assert!(
        trace.contains("JX-GRANULAR-FALLBACK"),
        "the decline must route to the granular per-function path; trace:\n{trace}"
    );
    assert!(
        !trace.contains("JX-GRANULAR-SKIP"),
        "a handler-free program must not be skipped; trace:\n{trace}"
    );
    assert!(
        trace.contains("JX-TIER: tier1"),
        "the granular path is the per-function native tier; trace:\n{trace}"
    );
    assert!(
        !trace.contains("JX-TIER: vm\n") && !trace.ends_with("JX-TIER: vm"),
        "the program must NOT land on the plain interpreter; trace:\n{trace}"
    );
}

/// The default boundary is a soundness boundary: a program that carries an
/// exception handler table keeps the interpreter, because unwinding is the path
/// the per-function unit hands back to the JX-VM per operation.
#[test]
fn handler_table_program_keeps_the_interpreter_by_default() {
    let script = write_probe(
        "handlers.js",
        r#"
var nullish = null;
function readThrough(o) { return o.x; }
function guarded() {
  try { throw "boom"; } catch (e) { return "caught:" + e; }
}
print(guarded());
var guard = (1 / 3) > 1;
if (guard) { print(readThrough(nullish)); }
print("done");
"#,
    );
    let out = run({
        let mut c = jx();
        c.env("JX_TRACE_TIER", "1").arg(&script);
        c
    });
    let trace = stderr_of(&out);
    assert!(
        trace.contains("JX-GRANULAR-SKIP"),
        "a handler-carrying program must be skipped by the default policy; trace:\n{trace}"
    );
    assert!(
        !trace.contains("JX-TIER: tier1"),
        "no per-function native unit for a handler-carrying program; trace:\n{trace}"
    );
    assert_eq!(stdout_of(&out), stdout_of(&vm_only(&script)));
    // The explicit opt-in still takes it, and still answers exactly.
    let forced = run({
        let mut c = jx();
        c.env("JX_GRANULAR_FALLBACK", "1").arg(&script);
        c
    });
    assert_eq!(stdout_of(&forced), stdout_of(&vm_only(&script)));
}

/// Direct evidence of per-function granularity: the granular unit reports how
/// many functions it compiled and how many it left to the VM. A program whose
/// *only* unprovable construct is one read must still compile the rest.
#[test]
fn granular_unit_compiles_the_functions_it_can() {
    let script = write_probe("stats.js", PROBE_COMPLETES);
    let out = run({
        let mut c = jx();
        c.env("JX_TRACE_TIER", "1").arg(&script);
        c
    });
    let trace = stderr_of(&out);
    let line = trace
        .lines()
        .find(|l| l.starts_with("JX-GRANULAR-STATS:"))
        .unwrap_or_else(|| panic!("no granular stats line in trace:\n{trace}"));
    let field = |name: &str| -> u64 {
        line.split_whitespace()
            .find_map(|t| t.strip_prefix(name))
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or_else(|| panic!("`{name}` missing from `{line}`"))
    };
    let compiled = field("functions_compiled=");
    let declined = field("functions_declined=");
    assert!(
        compiled >= 1,
        "at least one function must keep its native body: `{line}`"
    );
    assert!(
        compiled + declined >= 2,
        "the unit must have seen the program's functions, not just one: `{line}`"
    );
    assert_eq!(
        stdout_of(&out),
        stdout_of(&vm_only(&script)),
        "the granular run must answer exactly what the VM answers"
    );
}

// ---------------------------------------------------------------------------
// 2. Correctness: the VM is the floor, byte for byte
// ---------------------------------------------------------------------------

#[test]
fn granular_output_is_identical_to_the_vm() {
    let script = write_probe("identical.js", PROBE_COMPLETES);
    let granular = default_tier(&script);
    let vm = vm_only(&script);
    assert_eq!(
        stdout_of(&granular),
        stdout_of(&vm),
        "granular fallback must print exactly what the VM prints"
    );
    assert_eq!(granular.status.code(), vm.status.code());
    assert!(
        stderr_of(&granular).is_empty(),
        "a completing program must not diagnose: {}",
        stderr_of(&granular)
    );
}

#[test]
fn nullish_read_still_throws_the_exact_type_error() {
    let script = write_probe("throws.js", PROBE_THROWS);
    let granular = default_tier(&script);
    let vm = vm_only(&script);
    // The output produced before the throw survives: the granular run did not
    // restart the program, and it did not swallow the work already done.
    assert_eq!(stdout_of(&granular), stdout_of(&vm));
    assert_eq!(
        stdout_of(&granular).trim(),
        "before=599900000",
        "everything before the throwing read must have run"
    );
    assert_eq!(
        granular.status.code(),
        vm.status.code(),
        "the uncaught TypeError must produce the same exit status"
    );
    let msg = vm_message(&stderr_of(&granular));
    assert_eq!(
        msg,
        vm_message(&stderr_of(&vm)),
        "the thrown value must be the exact TypeError the VM throws"
    );
    assert!(
        msg.contains("TypeError") && msg.contains("null"),
        "the message must name the TypeError and the nullish receiver: {msg}"
    );
    assert!(
        !stdout_of(&granular).contains("unreachable"),
        "statements after the throw must not run"
    );
}

// ---------------------------------------------------------------------------
// 3. The opt-out is byte-identical to the pre-existing fallback
// ---------------------------------------------------------------------------

#[test]
fn granular_off_is_byte_identical_to_the_interpreter_fallback() {
    let script = write_probe("optout.js", PROBE_COMPLETES);
    let off = run({
        let mut c = jx();
        c.env("JX_GRANULAR_FALLBACK", "0")
            .env("JX_TRACE_TIER", "1")
            .arg(&script);
        c
    });
    let trace = stderr_of(&off);
    assert!(
        !trace.contains("JX-GRANULAR-FALLBACK") && !trace.contains("JX-GRANULAR-STATS"),
        "the opt-out must not consult the granular path; trace:\n{trace}"
    );
    assert!(
        trace.contains("JX-TIER: vm"),
        "the opt-out is the pre-existing interpreter fallback; trace:\n{trace}"
    );
    // Same answers either way — the granular path is an optimisation of the
    // VM, never a different semantics.
    assert_eq!(stdout_of(&off), stdout_of(&vm_only(&script)));
    assert_eq!(stdout_of(&off), stdout_of(&default_tier(&script)));
}

#[test]
fn granular_off_throws_the_same_type_error() {
    let script = write_probe("optout_throws.js", PROBE_THROWS);
    let off = run({
        let mut c = jx();
        c.env("JX_GRANULAR_FALLBACK", "0").arg(&script);
        c
    });
    let vm = vm_only(&script);
    assert_eq!(stdout_of(&off), stdout_of(&vm));
    assert_eq!(off.status.code(), vm.status.code());
    assert_eq!(vm_message(&stderr_of(&off)), vm_message(&stderr_of(&vm)));
}

// ---------------------------------------------------------------------------
// 4. Programs that DO compile keep their existing native route
// ---------------------------------------------------------------------------

/// The fallback must not shadow the whole-program native path: a program the
/// SSA lowering accepts still runs on the Metal/legacy tier, and the granular
/// machinery is never consulted (`JX_BASELINE_NATIVE=1` keeps meaning what it
/// meant).
#[test]
fn compilable_program_keeps_its_whole_program_native_route() {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let fib = manifest.join("bench/jx/fib.js");
    if !fib.is_file() {
        eprintln!("SKIP: {} not present", fib.display());
        return;
    }
    let out = run({
        let mut c = jx();
        c.env("JX_TRACE_TIER", "1").arg(&fib);
        c
    });
    let trace = stderr_of(&out);
    assert!(
        !trace.contains("JX-GRANULAR-FALLBACK"),
        "a compilable program must not take the fallback; trace:\n{trace}"
    );
    assert!(
        trace.contains("JX-TIER: compiled"),
        "a compilable program must stay on the native tier; trace:\n{trace}"
    );
    assert_eq!(stdout_of(&out).trim(), "832040", "fib checksum must not move");
}
