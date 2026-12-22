//! Native-lane correctness for property/element reads through a nullish
//! (`null`/`undefined`) receiver.
//!
//! ## The defect
//!
//! `null[0]`, `undefined[0]`, `null.x`, `undefined.x`, … must throw a
//! `TypeError` ("Cannot read properties of null (reading '0')"). The JX-VM
//! throws exactly; the legacy-native SSA lowering did not — it answered
//! `undefined` (rc=0) where node throws:
//!
//! ```js
//! print(null[0]);                              // node: TypeError, native: undefined
//! print(undefined[0]);                         // node: TypeError, native: undefined
//! function g(b){return b[0];} print(g(null));  // node: TypeError, native: undefined
//! var a=[null]; a[0].x;                        // node: TypeError, native: undefined
//! ```
//!
//! **Root cause.** `lower_member`'s scalar-receiver rule folds a receiver the
//! static type proves scalar to `undefined`, on the grounds that "JS boxes the
//! primitive and finds nothing". `ty_is_scalar` classifies the two nullish
//! sentinels (`Type::Null`/`Type::Undefined`) as scalar, so a nullish receiver
//! took that rule and emitted `undefined`. That is right for a number or a
//! boolean (`(5)[0]` is `undefined`) and wrong for the sentinels: reading any
//! property through `null`/`undefined` throws, it does not box.
//!
//! **Fix.** Inside the scalar rule, a receiver `receiver_is_nullish` proves is
//! a nullish sentinel — the literal, a nullish-typed variable/parameter, a
//! nullish element, or a nullish field — declines instead of folding to
//! `undefined`, so the JX-VM throws the exact `TypeError`. `expr_is_scalar`
//! still catches the nullish receiver (that is what stops it falling through
//! to a dereferencing load below), so the split happens inside the rule rather
//! than by removing the sentinels from the scalar set.
//!
//! **Soundness.** After the fix the element path is reachable only for a
//! receiver the proofs settled on `ArrayObject(_)` (astfix's refusal) or a
//! non-nullish scalar; a nullish receiver declines before entry, so no guest
//! code dereferences a sentinel as a pointer and no read answers a value where
//! node throws. A precise decline beats a wrong answer (AGENTS.md rule 3).
//!
//! Optional chaining (`null?.[0]`, `null?.x`) must *not* throw — it answers
//! `undefined`. It is rewritten to a sentinel call and declines in `lower_call`
//! before `lower_member`, so it is unaffected by this change; it is pinned here
//! so the fix cannot regress it.
//!
//! The `hybrid`/`metal-only` lanes lower through a separate bytecode→PC-SSA
//! path (not `ast_to_ssa.rs`), so the legacy-native fix does not reach them;
//! the throw cases are therefore checked on `vm-only` and `legacy-native-only`
//! only. The answer cases (optional chaining, non-nullish scalars, in-bounds
//! reads) are additionally checked on the default lane, which is correct there.

use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::Command;

struct Run {
    code: Option<i32>,
    /// The signal that killed the process, when one did. `code` is `None` for
    /// a signal death, so a crash is invisible to any check that only reads
    /// `code`.
    signal: Option<i32>,
    stdout: String,
    stderr: String,
}

const RUN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(240);

/// The lanes the legacy-native fix owns and the reference-correct VM lane.
/// `hybrid`/`metal-only` are excluded from the throw cases: they lower through
/// a separate bytecode→PC-SSA path, and their trivial top-level `null[0]`
/// residual is out of this change's ownership (see the module docs).
const THROW_TIERS: &[&str] = &["vm-only", "legacy-native-only"];

/// The answer cases are correct on every lane, so the default (Metal) lane is
/// checked too — a guard that the fix does not disturb the native scalar path.
const ANSWER_TIERS: &[&str] = &["vm-only", "legacy-native-only", "default"];

/// One program: its name and its source. node's answer is computed live (with
/// the `print` prelude the harness uses) rather than hard-coded, so the oracle
/// cannot drift from the node build under test.
struct Case {
    name: &'static str,
    src: &'static str,
}

fn jx() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_jx"))
}

fn node() -> &'static str {
    "node"
}

fn run(tier: &str, path: &Path) -> Run {
    let mut child = Command::new(jx())
        .arg(format!("--tier={tier}"))
        .arg(path)
        .env_remove("JX_FORCE_VM")
        .env_remove("JX_TIER2")
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn jx");
    let deadline = std::time::Instant::now() + RUN_TIMEOUT;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => {
                assert!(
                    std::time::Instant::now() < deadline,
                    "{} under --tier={tier} did not finish within {RUN_TIMEOUT:?}",
                    path.display()
                );
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            Err(e) => panic!("waiting on jx: {e}"),
        }
    }
    let out = child.wait_with_output().expect("collect jx output");
    Run {
        code: out.status.code(),
        signal: out.status.signal(),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

/// The default lane — no `--tier` flag — which is what a bare `jx prog.js`
/// takes (the Metal dispatcher with a JX-VM fallback).
fn run_default(path: &Path) -> Run {
    let mut child = Command::new(jx())
        .arg(path)
        .env_remove("JX_FORCE_VM")
        .env_remove("JX_TIER2")
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn jx");
    let deadline = std::time::Instant::now() + RUN_TIMEOUT;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => {
                assert!(
                    std::time::Instant::now() < deadline,
                    "{} on the default lane did not finish within {RUN_TIMEOUT:?}",
                    path.display()
                );
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            Err(e) => panic!("waiting on jx: {e}"),
        }
    }
    let out = child.wait_with_output().expect("collect jx output");
    Run {
        code: out.status.code(),
        signal: out.status.signal(),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

/// node's answer for `src`, with `print` defined the way the harness does.
/// Returns the captured stdout and whether node exited successfully.
fn node_answer(src: &str, tag: u32) -> (String, bool) {
    let dir = std::env::temp_dir().join(format!("jx-null-idx-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    let path: PathBuf = dir.join(format!("n_{tag}.js"));
    std::fs::write(
        &path,
        format!(
            "globalThis.print = function () {{ console.log.apply(console, arguments); }};\n{src}"
        ),
    )
    .expect("write scratch program");
    let out = Command::new(node())
        .arg(&path)
        .output()
        .expect("run node");
    let _ = std::fs::remove_file(&path);
    (
        String::from_utf8_lossy(&out.stdout).into_owned(),
        out.status.success(),
    )
}

fn run_src(tier: &str, src: &str, tag: u32) -> Run {
    let dir = std::env::temp_dir().join(format!("jx-null-idx-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    let path: PathBuf = dir.join(format!("s_{tag}.js"));
    std::fs::write(&path, src).expect("write scratch program");
    let r = if tier == "default" {
        run_default(&path)
    } else {
        run(tier, &path)
    };
    let _ = std::fs::remove_file(&path);
    r
}

/// What a lane may answer: node's value, or a clean decline — and a decline is
/// the answer only when it is clean (a non-zero exit, nothing printed, no
/// signal). When node throws, the lane must not answer a value and must not
/// succeed. A crash is never acceptable, and neither is a wrong value.
fn assert_answers_or_declines(name: &str, tier: &str, r: &Run, node: &str, node_ok: bool) {
    if !node_ok {
        assert_eq!(
            r.stdout, "",
            "{name} on {tier} answered a value where node throws (stderr: {})",
            r.stderr
        );
        assert!(
            r.code != Some(0) || r.signal.is_some(),
            "{name} on {tier} succeeded where node throws (stdout: {:?})",
            r.stdout
        );
        assert!(
            r.signal.is_none(),
            "{name} on {tier} died by signal {:?}",
            r.signal
        );
        return;
    }
    let declined = r.code != Some(0);
    if declined {
        assert!(
            r.signal.is_none(),
            "{name} on {tier} died by signal {:?} (stderr: {})",
            r.signal,
            r.stderr
        );
        assert_eq!(
            r.stdout, "",
            "{name} on {tier} printed output and then declined"
        );
        return;
    }
    assert_eq!(
        r.stdout, node,
        "{name} on {tier} does not answer node's value (stderr: {})",
        r.stderr
    );
}

/// A program node rejects: every lane must decline cleanly or throw — never
/// answer a value, never succeed, never crash.
fn check_throw(c: &Case, tag: u32) {
    let (node, node_ok) = node_answer(c.src, tag);
    assert!(
        !node_ok,
        "{}: node was expected to throw, but answered {:?}",
        c.name, node
    );
    for tier in THROW_TIERS {
        let r = run_src(tier, c.src, tag);
        assert_answers_or_declines(c.name, tier, &r, &node, node_ok);
    }
}

/// A program node accepts: every lane must answer node's value or decline
/// cleanly — never a wrong value, never a crash.
fn check_answer(c: &Case, tag: u32) {
    let (node, node_ok) = node_answer(c.src, tag);
    assert!(
        node_ok,
        "{}: node was expected to succeed, but threw {:?}",
        c.name, node
    );
    for tier in ANSWER_TIERS {
        let r = run_src(tier, c.src, tag);
        assert_answers_or_declines(c.name, tier, &r, &node, node_ok);
    }
}

// ---------------------------------------------------------------------------
// 1. The defect — a nullish receiver must throw, not answer `undefined`.
//    Each program throws before any output in node, so a lane that answers a
//    value (the pre-fix `undefined`) is caught by `assert_answers_or_declines`.
// ---------------------------------------------------------------------------

#[test]
fn null_index_throws() {
    check_throw(&Case { name: "null_index", src: "print(null[0]);\n" }, 1);
}

#[test]
fn undefined_index_throws() {
    check_throw(&Case { name: "undef_index", src: "print(undefined[0]);\n" }, 2);
}

#[test]
fn null_named_property_throws() {
    check_throw(&Case { name: "null_named", src: "print(null.x);\n" }, 3);
}

#[test]
fn undefined_named_property_throws() {
    check_throw(&Case { name: "undef_named", src: "print(undefined.x);\n" }, 4);
}

#[test]
fn void_zero_index_throws() {
    check_throw(&Case { name: "void_index", src: "print((void 0)[0]);\n" }, 5);
}

#[test]
fn null_string_key_throws() {
    check_throw(&Case { name: "null_strkey", src: "print(null[\"x\"]);\n" }, 6);
}

#[test]
fn undefined_string_key_throws() {
    check_throw(&Case { name: "undef_strkey", src: "print(undefined[\"y\"]);\n" }, 7);
}

#[test]
fn variable_bound_to_null_index_throws() {
    check_throw(&Case { name: "var_null_index", src: "var n=null; print(n[0]);\n" }, 8);
}

#[test]
fn uninitialised_variable_index_throws() {
    check_throw(&Case { name: "var_undef_index", src: "var u; print(u[0]);\n" }, 9);
}

#[test]
fn variable_bound_to_null_named_throws() {
    check_throw(&Case { name: "var_null_named", src: "var n=null; print(n.x);\n" }, 10);
}

#[test]
fn parameter_passed_null_index_throws() {
    check_throw(
        &Case { name: "param_null_index", src: "function g(b){return b[0];} print(g(null));\n" },
        11,
    );
}

#[test]
fn parameter_passed_undefined_index_throws() {
    check_throw(
        &Case { name: "param_undef_index", src: "function g(b){return b[0];} print(g(undefined));\n" },
        12,
    );
}

#[test]
fn parameter_passed_null_named_throws() {
    check_throw(
        &Case { name: "param_null_named", src: "function g(b){return b.x;} print(g(null));\n" },
        13,
    );
}

#[test]
fn computed_key_on_null_throws() {
    check_throw(&Case { name: "computed_null", src: "var k=\"0\"; print(null[k]);\n" }, 14);
}

#[test]
fn nested_index_on_null_throws() {
    check_throw(&Case { name: "nested_null", src: "print(null[0][0]);\n" }, 15);
}

#[test]
fn nullish_element_named_read_throws() {
    // A receiver that is a *nullish element* of an array: `elem_is_nullish`
    // proves `a[0]` is `null`, and `null.x` throws.
    check_throw(&Case { name: "elem_null_named", src: "var a=[null]; print(a[0].x);\n" }, 16);
}

#[test]
fn nullish_element_index_read_throws() {
    check_throw(&Case { name: "elem_null_index", src: "var a=[null]; print(a[0][0]);\n" }, 17);
}

#[test]
fn undefined_element_named_read_throws() {
    check_throw(
        &Case { name: "elem_undef_named", src: "var a=[null,undefined]; print(a[1].y);\n" },
        18,
    );
}

// ---------------------------------------------------------------------------
// 2. Optional chaining must NOT throw — it answers `undefined`. Pinned so the
//    nullish-receiver decline cannot swallow the short-circuit form.
// ---------------------------------------------------------------------------

#[test]
fn optional_index_on_null_answers_undefined() {
    check_answer(&Case { name: "opt_null_index", src: "print(null?.[0]);\n" }, 20);
}

#[test]
fn optional_index_on_undefined_answers_undefined() {
    check_answer(&Case { name: "opt_undef_index", src: "print(undefined?.[0]);\n" }, 21);
}

#[test]
fn optional_named_on_null_answers_undefined() {
    check_answer(&Case { name: "opt_null_named", src: "print(null?.x);\n" }, 22);
}

#[test]
fn optional_named_on_undefined_answers_undefined() {
    check_answer(&Case { name: "opt_undef_named", src: "print(undefined?.x);\n" }, 23);
}

#[test]
fn optional_index_on_nullish_variable_answers_undefined() {
    check_answer(&Case { name: "opt_var", src: "var n=null; print(n?.[0]);\n" }, 24);
}

#[test]
fn nested_optional_chain_on_null_answers_undefined() {
    check_answer(&Case { name: "opt_nested", src: "print(null?.[0]?.x);\n" }, 25);
}

#[test]
fn optional_chain_over_a_real_object_answers_the_field() {
    // The complement: a present object answers through the chain, so the
    // short-circuit is not over-eager.
    check_answer(&Case { name: "opt_present", src: "var o={a:{b:2}}; print(o?.a?.b);\n" }, 26);
}

// ---------------------------------------------------------------------------
// 3. Regression guards — the fix must not over-decline. A non-nullish scalar
//    still boxes to `undefined`; an in-bounds read still answers its value on
//    the native lane (this is what keeps the numeric kernels native).
// ---------------------------------------------------------------------------

#[test]
fn number_index_still_answers_undefined() {
    check_answer(&Case { name: "num_index", src: "print((5)[0]);\n" }, 30);
}

#[test]
fn number_named_property_still_answers_undefined() {
    check_answer(&Case { name: "num_named", src: "print((5).x);\n" }, 31);
}

#[test]
fn boolean_named_property_still_answers_undefined() {
    check_answer(&Case { name: "bool_named", src: "print((true).x);\n" }, 32);
}

#[test]
fn string_index_still_answers_the_character() {
    check_answer(&Case { name: "str_index", src: "print(\"abc\"[0]);\n" }, 33);
}

#[test]
fn in_bounds_read_still_answers_the_value() {
    check_answer(&Case { name: "in_bounds", src: "var a=[1,2,3]; print(a[0]);\n" }, 34);
}

#[test]
fn parameter_array_in_bounds_read_stays_native() {
    // The kernel shape: a parameter proven an array keeps the fast element
    // path and answers the value — the nullish decline must not take it.
    check_answer(
        &Case { name: "param_arr", src: "function g(b){return b[0];} print(g([10,20]));\n" },
        35,
    );
}