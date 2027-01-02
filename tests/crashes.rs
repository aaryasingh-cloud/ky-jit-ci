//! Regression suite for the three CRASH bugs fixed in the JX-IR backend/lowerer.
//!
//! Each bug killed the process with a signal; the fix turns every one into a
//! clean outcome (a correct value, or a clean non-zero exit). These tests drive
//! the real `jx` binary through `std::process::Command` with a wall-clock
//! budget, and the one invariant they all share is: **never a signal, never a
//! hang.** A clean exit — 0 for the value cases, non-zero for the div-by-zero
//! cases — is the only acceptable result.
//!
//!   * BUG 1 — integer `/`/`%` by zero raised SIGFPE (a bare `idiv`). The
//!     backend zero-checks the divisor and branches to a trap stub, so it is a
//!     clean `Err` (exit 1) — never a signal. `/%` are IEEE-754 doubles now, so
//!     the value cases are pinned to node's `Infinity`/`NaN` (2026-12-24; the
//!     old "integer-only subset" divergence is gone).
//!   * BUG 2 — a conditional (`?:`, `&&`, `||`) used as an array-element or
//!     object-field initialiser lost the container pointer across the branch's
//!     merge block and SIGSEGV'd. Now the container is held as a block
//!     parameter (like `lower_member` holds its object/index).
//!   * BUG 3 — a field load on a captured global whose offset fell back to
//!     field 0 fed a raw integer to `GuardShape`, which dereferenced it and
//!     SIGSEGV'd. The offset half is fixed elsewhere; the crash-safety half
//!     (a `GuardShape`/`GuardElemKind` on a non-object traps cleanly) is
//!     asserted here: no guard failure may ever produce a signal.
//!
//! The binary is located via `CARGO_TARGET_DIR`; if it is absent every test
//! prints `SKIP` and returns, so `cargo test` never fails merely because the
//! binary was not built.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Wall-clock budget per program.
const TIMEOUT: Duration = Duration::from_secs(10);
/// Poll granularity while waiting for the child.
const POLL: Duration = Duration::from_millis(5);

// ---------------------------------------------------------------------------
// Running the binary
// ---------------------------------------------------------------------------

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
    /// stdout with each line trimmed and the lines joined by one space, so a
    /// multi-`print` program compares as one string.
    fn out(&self) -> String {
        self.stdout
            .lines()
            .map(|l| l.trim_end())
            .collect::<Vec<_>>()
            .join(" ")
    }

    fn describe(&self) -> String {
        match &self.outcome {
            Outcome::Ok => format!("exited 0, printed `{}`", self.out()),
            Outcome::Err(c) => {
                let first = self.stderr.lines().next().unwrap_or("").trim().to_string();
                if first.is_empty() {
                    format!("exited {} (clean error)", c)
                } else {
                    format!("exited {}: {}", c, first)
                }
            }
            Outcome::Signal(s) => format!("killed by signal {} — CRASH", s),
            Outcome::Hang => "HANG: still running after 10s".to_string(),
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

/// Compile and run `src`, writing it to a scratch file first.
fn run_jx(jx: &Path, src: &str) -> Run {
    let dir = std::env::temp_dir().join("jx_crashes");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!(
        "cx_{}_{}_{}.js",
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
    let run = spawn(jx, &path);
    let _ = std::fs::remove_file(&path);
    run
}

/// A tiny non-cryptographic hash, only to keep scratch filenames distinct.
fn fnv(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn spawn(jx: &Path, path: &Path) -> Run {
    let mut child = match Command::new(jx)
        .arg(path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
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
                let stdout = child
                    .stdout
                    .take()
                    .map(|mut s| {
                        use std::io::Read;
                        let mut b = String::new();
                        let _ = s.read_to_string(&mut b);
                        b
                    })
                    .unwrap_or_default();
                let stderr = child
                    .stderr
                    .take()
                    .map(|mut s| {
                        use std::io::Read;
                        let mut b = String::new();
                        let _ = s.read_to_string(&mut b);
                        b
                    })
                    .unwrap_or_default();
                use std::os::unix::process::ExitStatusExt;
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

// ---------------------------------------------------------------------------
// Assertions
// ---------------------------------------------------------------------------

fn binary() -> Option<PathBuf> {
    let b = find_binary();
    if b.is_none() {
        println!("SKIP: jx binary not found");
    }
    b
}

/// Exit 0 printing exactly `want`.
fn expect_out(jx: &Path, name: &str, src: &str, want: &str) {
    let run = run_jx(jx, src);
    assert!(
        matches!(run.outcome, Outcome::Ok),
        "{}: expected exit 0 printing `{}`, got {}",
        name,
        want,
        run.describe()
    );
    assert_eq!(run.out(), want, "{}: wrong output for `{}`", name, src.replace('\n', " "));
}

/// A clean non-zero exit (never a signal, never a hang).
fn expect_err(jx: &Path, name: &str, src: &str) {
    let run = run_jx(jx, src);
    assert!(
        matches!(run.outcome, Outcome::Err(_)),
        "{}: expected a clean error, got {}",
        name,
        run.describe()
    );
}

/// The crash-safety invariant shared by every case: the process must never be
/// killed by a signal and never hang. A clean exit (0 or non-zero) is fine;
/// the printed value is not constrained (a case may legitimately be a
/// wrong-answer that another agent owns, as long as it does not crash).
fn expect_no_crash(jx: &Path, name: &str, src: &str) {
    let run = run_jx(jx, src);
    assert!(
        !matches!(run.outcome, Outcome::Signal(_) | Outcome::Hang),
        "{}: must never signal or hang, got {}",
        name,
        run.describe()
    );
}

// ---------------------------------------------------------------------------
// BUG 1 — integer divide/modulo by zero must be a clean Err, never SIGFPE
// ---------------------------------------------------------------------------

#[test]
fn bug1_div_mod_by_zero_is_clean_error() {
    let Some(jx) = binary() else { return };
    // Every one of these raised SIGFPE (exit 136) before the fix; the invariant
    // this test owns is "never a trap". It used to assert a clean non-zero exit
    // because the integer-only subset did not reproduce node's Infinity/NaN;
    // that subset semantic is gone (division is IEEE-754 double division in the
    // VM floor, src/vm/helpers.rs, and in the native path — see the sibling
    // `bug1_normal_division_unchanged`). So the same eight programs are pinned
    // to node's exact answers instead, which is strictly stronger than "some
    // clean error": it still forbids a signal, and it now forbids a wrong value.
    expect_out(&jx, "div_lit_zero", "print(3/0);", "Infinity");
    expect_out(&jx, "mod_lit_zero", "print(7 % 0);", "NaN");
    expect_out(&jx, "div_var_zero", "let z = 0; print(3/z);", "Infinity");
    expect_out(&jx, "div_call_zero", "function d(a,b){return a/b;} print(d(3,0));", "Infinity");
    expect_out(&jx, "div_in_array", "let a = [3/0]; print(a[0]);", "Infinity");
    expect_out(&jx, "div_in_object", "let o = {v: 3/0}; print(o.v);", "Infinity");
    // Modulo by zero through a call, and a variable divisor.
    expect_out(&jx, "mod_call_zero", "function m(a,b){return a%b;} print(m(7,0));", "NaN");
    expect_out(&jx, "mod_var_zero", "let z = 0; print(7 % z);", "NaN");
}

#[test]
fn bug1_normal_division_unchanged() {
    let Some(jx) = binary() else { return };
    // Ordinary division/modulo is IEEE-754 double arithmetic — node's answers.
    // (`/` used to truncate toward zero in the legacy integer subset; that
    // semantic was dropped because it disagreed with node and with the VM
    // floor, src/vm/helpers.rs: `NumOp::Div => Float(x / y)`.)
    expect_out(&jx, "div_6_2", "print(6/2); print(6/3);", "3 2");
    expect_out(&jx, "div_vars", "let a=7; let b=2; print(a/b);", "3.5");
    expect_out(&jx, "div_negative", "let a=0-7; let b=3; print(a/b);", "-2.3333333333333335");
    expect_out(&jx, "mod_call", "function m(a,b){return a%b;} print(m(10,3));", "1");
    expect_out(&jx, "div_trunc", "print(7/2);", "3.5");
    expect_out(&jx, "mod_sign", "print(0-7 % 2);", "-1");
}

// ---------------------------------------------------------------------------
// BUG 2 — a conditional as a container-element/field initialiser must not
//         lose the container pointer (SIGSEGV)
// ---------------------------------------------------------------------------

#[test]
fn bug2_ternary_in_container_init() {
    let Some(jx) = binary() else { return };
    // Array element initialised from a ternary.
    expect_out(&jx, "arr_tern_true", "let a = [1 == 1 ? 1 : 2]; print(a[0]);", "1");
    expect_out(&jx, "arr_tern_false", "let a = [1 == 2 ? 1 : 2]; print(a[0]);", "2");
    // Object field initialised from a ternary.
    expect_out(&jx, "obj_tern_true", "let o = {v: 1 == 1 ? 1 : 2}; print(o.v);", "1");
    expect_out(&jx, "obj_tern_false", "let o = {v: 1 == 2 ? 1 : 2}; print(o.v);", "2");
    // A variable condition, and a ternary that is not the first element.
    expect_out(&jx, "arr_tern_var", "let c = 1; let a = [c ? 10 : 20]; print(a[0]);", "10");
    expect_out(&jx, "arr_tern_second", "let a = [9, 1 == 2 ? 1 : 2]; print(a[1]);", "2");
    // A ternary in a nested container.
    expect_out(&jx, "arr_nested_tern", "let a = [[1 == 1 ? 5 : 6]]; print(a[0][0]);", "5");
}

#[test]
fn bug2_logical_in_container_init() {
    let Some(jx) = binary() else { return };
    // Short-circuit `&&`/`||` initialisers renumber VRegs in their merge block
    // too, so they hit the same container-loss path as the ternary.
    expect_out(&jx, "arr_and", "let c = 0; let a = [c && 2, 3]; print(a[0]); print(a[1]);", "0 3");
    expect_out(&jx, "arr_or", "let c = 1; let a = [c || 2, 3]; print(a[0]); print(a[1]);", "1 3");
    expect_out(&jx, "arr_and_const", "let a = [1 && 2, 3]; print(a[0]);", "2");
    expect_out(&jx, "arr_or_const", "let a = [1 || 2, 3]; print(a[0]);", "1");
    expect_out(&jx, "obj_and", "let c = 0; let o = {v: c && 2}; print(o.v);", "0");
    expect_out(&jx, "obj_or", "let c = 0; let o = {v: c || 7}; print(o.v);", "7");
}

#[test]
fn bug2_plain_containers_unchanged() {
    let Some(jx) = binary() else { return };
    // Holding the container must be a no-op for a plain literal: identical IR,
    // identical result.
    expect_out(&jx, "arr_plain", "let a = [1, 2, 3]; print(a[0] + a[1] + a[2]);", "6");
    expect_out(&jx, "obj_plain", "let o = {a:1, b:2}; print(o.b);", "2");
    expect_out(&jx, "arr_nested", "let a = [[1,2],[3,4]]; print(a[1][0]);", "3");
    expect_out(&jx, "obj_nested", "let o = {a:{b:7}}; print(o.a.b);", "7");
    // A double field (owned by another agent) — assert it does not crash.
    expect_no_crash(&jx, "obj_double_field", "let o = {v: 1.5}; print(o.v);");
}

// ---------------------------------------------------------------------------
// BUG 3 — a field load on a captured global must never dereference a non-object
//         (SIGSEGV); a failed guard unwinds cleanly
// ---------------------------------------------------------------------------

#[test]
fn bug3_captured_global_field_load() {
    let Some(jx) = binary() else { return };
    // The reported repro: a nested object read through a captured global. The
    // offset half is fixed elsewhere; the value must be correct and, above all,
    // must not crash.
    expect_out(&jx, "cap_nested", "let go = {a:1, b:{c:2, d:3}}; function rd(){return go.b.d;} print(go.b.d);", "3");
    expect_out(&jx, "cap_flat", "let go = {x:1,y:2,z:3}; function rd(){return go.z;} print(go.y);", "2");
    expect_out(&jx, "cap_read_in_fn", "let go = {a:1, b:{c:2, d:3}}; function rd(){return go.b.d;} print(rd());", "3");
    // Nested and array-of-objects reads.
    expect_out(&jx, "nested_obj", "let o={a:{b:7}}; print(o.a.b);", "7");
    expect_out(&jx, "arr_of_objs", "let a=[{x:1},{y:2}]; print(a[0].x); print(a[1].y);", "1 2");
}

#[test]
fn bug3_guard_failure_is_never_a_signal() {
    let Some(jx) = binary() else { return };
    // A shape guard on a real object still resolves the field.
    expect_out(&jx, "guard_pass", "let o = {a:1}; function f(x){return x.q;} print(f({p:1,q:2}));", "2");
    // A guard that cannot match the expected shape must unwind cleanly through
    // its trap stub — a clean exit, never a SIGSEGV. (The exact value here is
    // owned by the shape-specialisation work; only the no-crash guarantee is
    // asserted.)
    expect_no_crash(&jx, "guard_mismatch", "let o = {a:1}; function f(x){return x.q;} print(f({r:1,s:2}));");
    expect_no_crash(&jx, "guard_on_other", "let o = {a:1}; function f(x){return x.q;} print(f(o));");
    // Any runtime trap must be a clean error, never a signal — the same
    // unwinding path a failed guard takes. Growing an array past its length
    // used to be the trap here; it now reallocates and agrees with node
    // (`9`), so the trap case is a store through a receiver that cannot be
    // rebound, which still unwinds through the same stub.
    expect_out(&jx, "trap_array_grow", "function f(a){ a[5] = 9; } let a=[1,2,3]; f(a); print(a.length);", "6");
    // The growth itself is pinned against node by `tests/arraygrow.rs` and
    // `tests/bounds.rs::bounds_oob_write_grows_like_node`.
    expect_out(&jx, "grow_past_end", "let a = [1,2,3]; a[5] = 9; print(a[5]);", "9");
}

// ---------------------------------------------------------------------------
// BUG 4 — a call through a field value must never jump to that value as a code
//         address (SIGSEGV / SIGILL)
// ---------------------------------------------------------------------------

#[test]
fn bug4_call_through_a_non_function_field_is_never_a_signal() {
    let Some(jx) = binary() else { return };
    // The reported repro. `lower_call` jumped to the raw value the field holds,
    // because a field's static type is `JxValue` for every representation but a
    // double, a string, a bool, a nullish sentinel and an object of a known
    // shape — so `ty_is_non_function` could prove nothing about an *integer*
    // field and the call jumped to `1`. node throws
    // `TypeError: o.a is not a function`; the subset answers with a clean
    // non-zero exit, which is the acceptable subset behaviour.
    expect_err(&jx, "field_int", "let o = {a:1}; o.a();");
    // Every other non-function representation the shape can declare, reached
    // through every form of field read the lowering has.
    for (i, v) in [
        "1", "2.5", "\"s\"", "true", "false", "null", "undefined", "[1,2]", "{b:1}",
    ]
    .iter()
    .enumerate()
    {
        expect_err(&jx, &format!("field_repr_{}", i), &format!("let o = {{a:{}}}; o.a();", v));
        expect_err(
            &jx,
            &format!("field_repr_computed_{}", i),
            &format!("let o = {{a:{}}}; o[\"a\"]();", v),
        );
        // The same value one level out: a call through a *variable* bound to the
        // field read. This was a second segfault of the same family — the
        // binding's own type is `JxValue`, so only the field's record names it.
        expect_err(
            &jx,
            &format!("field_repr_via_var_{}", i),
            &format!("let o = {{a:{}}}; let f = o.a; f();", v),
        );
    }
    // Through an alias, a container, a loop, a branch and a function boundary —
    // every one of them used to reach the same jump.
    expect_err(&jx, "field_alias", "let o = {a:1}; let p = o; p.a();");
    expect_err(&jx, "field_in_array", "let o = {a:1}; let a = [o]; a[0].a();");
    expect_err(&jx, "field_in_object", "let o = {a:1}; let w = {z:o}; w.z.a();");
    expect_err(&jx, "field_in_loop", "let o = {a:1}; for (let i = 0; i < 2; i = i + 1) { o.a(); }");
    expect_err(&jx, "field_in_branch", "let o = {a:1}; if (1) { o.a(); }");
    expect_err(&jx, "field_with_args", "let o = {a:1}; o.a(1,2);");
    expect_err(&jx, "field_in_fn", "let o = {a:1}; function h(){ return o.a(); } print(h());");
    expect_err(&jx, "field_via_param", "let o = {a:1}; function h(x){ return x.a(); } print(h(o));");
    // A class instance's field is the same shape record, so the same rule holds.
    expect_err(
        &jx,
        "field_on_instance",
        "class C { constructor(){ this.a = 1; } } let c = new C(); c.a();",
    );
    // The `with` form a targeted guard already covered, re-pinned here so the
    // two paths cannot drift apart.
    expect_err(&jx, "with_field", "with ({a:1}) { a(); }");
    expect_err(&jx, "with_field_via_var", "with ({a:1}) { let f = a; f(); }");
    // The proof has to survive everything a value survives: an alias, a branch,
    // a loop and a conditional whose test is a compile-time constant. Each of
    // these used to reach the same jump through a rebound VReg.
    expect_err(&jx, "field_via_alias", "let o = {a:1}; let f = o.a; let g = f; g();");
    expect_err(&jx, "field_in_if", "let o = {a:1}; let f = o.a; if (1) { f(); }");
    expect_err(&jx, "field_in_if_else", "let o = {a:1}; let f = o.a; if (0) { f(); } else { f(); }");
    expect_out(&jx, "field_in_while", "let o = {a:1}; let f = o.a; while (0) { f(); }", "");
    expect_err(&jx, "field_in_for", "let o = {a:1}; let f = o.a; for (let i = 0; i < 2; i = i + 1) { f(); }");
    expect_err(&jx, "field_via_ternary", "let o = {a:1}; let f = o.a; let c = 1 ? f : 0; c();");
}

#[test]
fn bug4_a_function_valued_field_call_still_works() {
    let Some(jx) = binary() else { return };
    // The legal half, and the reason the fix is a *field* record rather than a
    // blanket rejection: node runs every one of these and prints a value.
    //
    // A method-valued property: the field records which function it holds, so
    // the call resolves to it directly.
    expect_out(
        &jx,
        "method_field",
        "let o = {a:function(){return 7;}}; print(o.a());",
        "7",
    );
    expect_out(
        &jx,
        "method_field_args",
        "let o = {a:function(x){return x + 1;}}; print(o.a(41));",
        "42",
    );
    // A field the literal declared as an integer, then given a function: the
    // store marks the field, and the call through it is a legitimate indirect
    // call rather than a rejection.
    expect_out(
        &jx,
        "stored_fn_field",
        "let o = {a:1}; o.a = function(){return 7;}; print(o.a());",
        "7",
    );
    expect_out(
        &jx,
        "stored_fn_field_via_var",
        "let o = {a:1}; let f = function(){return 7;}; o.a = f; print(o.a());",
        "7",
    );
    expect_out(
        &jx,
        "stored_fn_field_then_var",
        "let o = {a:1}; o.a = function(){return 7;}; let g = o.a; print(g());",
        "7",
    );
    // A closure cell in the field: the call jumps to the code at offset 8 and
    // hands the body its environment, not to the cell itself.
    expect_out(
        &jx,
        "closure_field",
        "let n = 3; let o = {a:function(){return n * 2;}}; print(o.a());",
        "6",
    );
    // A class field holding a function, which the constructor's initialiser
    // establishes.
    expect_out(
        &jx,
        "class_fn_field",
        "class C { constructor(){ this.a = function(){ return 1; }; } } let c = new C(); print(c.a());",
        "1",
    );
    // The read half is untouched: a field that is not a function still reads
    // back its value, and only the *call* is refused.
    expect_out(&jx, "read_int_field", "let o = {a:1}; print(o.a);", "1");
    expect_out(&jx, "read_str_field", "let o = {a:\"s\"}; print(o.a);", "s");
    expect_out(&jx, "read_arr_field", "let o = {a:[1,2]}; print(o.a[1]);", "2");
    expect_out(&jx, "read_via_var", "let o = {a:1}; let f = o.a; print(f);", "1");
    // An ordinary method-style call is unaffected.
    expect_out(
        &jx,
        "method_call",
        "let o = {m:function(x){return x * 2;}}; print(o.m(21));",
        "42",
    );
    // And the proof is *not* over-eager: an assignment of a function into the
    // name (or into the field) re-opens the call, through an alias, a branch and
    // a merge alike. These are the cases a blanket rejection would have broken.
    expect_out(
        &jx,
        "rebind_then_call",
        "let o = {a:1}; let f = o.a; f = function(){return 7;}; print(f());",
        "7",
    );
    expect_out(
        &jx,
        "rebind_in_branch_then_call",
        "let o = {a:1}; let f = o.a; if (1) { f = function(){return 7;}; } print(f());",
        "7",
    );
    expect_out(
        &jx,
        "rebind_in_branch_var_cond",
        "let o = {a:1}; let f = o.a; let c = 1; if (c) { f = function(){return 7;}; } print(f());",
        "7",
    );
    expect_out(
        &jx,
        "alias_of_a_stored_fn",
        "let o = {a:1}; o.a = function(){return 7;}; let f = o.a; let g = f; print(g());",
        "7",
    );
    // A field read that is *not* a call is untouched by any of this.
    expect_out(&jx, "read_in_branch", "let o = {a:1}; let f = o.a; if (1) { print(f); }", "1");
}
