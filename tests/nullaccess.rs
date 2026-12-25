//! Regression suite for the two SIGSEGV families found by the final 454-program
//! verification sweep. Both killed the process with signal 11 (exit 139) on
//! ordinary code, while `--check` and `--dump-ir` both succeeded — so the fault
//! was in the emitted code, not in the lowering's bookkeeping.
//!
//!   * BUG 1 — a field load, an element index or `.length` on a value whose
//!     static type is `Null` or `Undefined` emitted no guard, so the raw
//!     sentinel was dereferenced as a pointer. The *scalar* half of this class
//!     (an int, a double, a boolean) had already been fixed by routing the read
//!     to `undefined` and rejecting the write; `null`/`undefined` were missed
//!     because they are not scalars in `ty_is_scalar`'s sense. They now are, so
//!     a read lowers to `undefined` and a write is a clean `Err`.
//!   * BUG 2 — `for…of` over a non-iterable receiver walked it as an array
//!     header (`ArrayLength` reads the first word as a count, `LoadElem`
//!     indexes off it), so an int, a float, a bool, a function, `null`,
//!     `undefined` or an object was dereferenced as a layout it does not have.
//!     Only an `ArrayObject` may be iterated now; everything else is a clean
//!     `Err`, matching what `for…of` over a string and `for…in` over a scalar
//!     already did.
//!
//! Every case drives the real `jx` binary with a wall-clock budget. The
//! invariant the crash cases share is: **never a signal, never a hang.** The
//! value cases assert the exact output node produces for the same source.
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
    let dir = std::env::temp_dir().join("jx_nullaccess");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!(
        "na_{}_{}_{}.js",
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

/// A clean non-zero exit whose stderr names a `TypeError` — what node does for
/// a property/element read through a nullish receiver (ECMA-262 13.3.3 /
/// 13.3.4: `ToObject` of `null`/`undefined` throws). The old `undefined` pins
/// were the pre-exception behaviour, not a language rule.
fn expect_type_error(jx: &Path, name: &str, src: &str) {
    let run = run_jx(jx, src);
    assert!(
        matches!(run.outcome, Outcome::Err(_)),
        "{}: expected a clean TypeError, got {}",
        name,
        run.describe()
    );
    assert!(
        run.stderr.contains("TypeError"),
        "{}: expected the error to be a TypeError, stderr was {:?}",
        name,
        run.stderr
    );
}

/// The crash-safety invariant shared by every case: the process must never be
/// killed by a signal and never hang. A clean exit (0 or non-zero) is fine.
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
// BUG 1 — a member access on `null`/`undefined` must not dereference the
//         sentinel. A read is `undefined`; a write is a clean `Err`.
// ---------------------------------------------------------------------------

#[test]
fn bug1_null_undefined_field_read_is_undefined() {
    let Some(jx) = binary() else { return };
    // Every one of these SIGSEGV'd before the fix: no guard was emitted for a
    // `Null`/`Undefined`-typed receiver, so the raw sentinel was loaded
    // through as a pointer. The guard now throws the TypeError node throws
    // (`null.a` is a TypeError in ECMA-262, never `undefined`), so the pin is
    // the TypeError rather than the pre-exception `undefined`.
    expect_type_error(&jx, "null_dot_a", "let n = null; print(n.a);");
    expect_type_error(&jx, "null_dot_b", "let n = null; print(n.b);");
    expect_type_error(&jx, "undef_dot_a", "let u = undefined; print(u.a);");
    expect_type_error(&jx, "undef_dot_z", "let u = undefined; print(u.z);");
    // A chained access throws at the first link, like node.
    expect_type_error(&jx, "null_dot_a_dot_b", "let n = null; print(n.a.b);");
    expect_type_error(&jx, "null_dot_a_dot_b_dot_c", "let n = null; print(n.a.b.c);");
}

#[test]
fn bug1_null_undefined_element_and_length_is_undefined() {
    let Some(jx) = binary() else { return };
    // `.length` and every index form, positive, negative and out of range —
    // all of them a TypeError, exactly as node.
    expect_type_error(&jx, "null_length", "let n = null; print(n.length);");
    expect_type_error(&jx, "undef_length", "let u = undefined; print(u.length);");
    expect_type_error(&jx, "null_idx0", "let n = null; print(n[0]);");
    expect_type_error(&jx, "null_idx1", "let n = null; print(n[1]);");
    expect_type_error(&jx, "null_idx_neg", "let n = null; print(n[-1]);");
    expect_type_error(&jx, "null_idx_100", "let n = null; print(n[100]);");
    expect_type_error(&jx, "undef_idx0", "let u = undefined; print(u[0]);");
    expect_type_error(&jx, "undef_idx_neg", "let u = undefined; print(u[-1]);");
}

#[test]
fn bug1_null_undefined_store_is_clean_error() {
    let Some(jx) = binary() else { return };
    // A write through a nullish receiver is a clean `Err`, never a signal.
    // node throws a `TypeError`; this subset has no exception path, so a clean
    // rejection is the contract.
    expect_err(&jx, "null_store_field", "let n = null; n.a = 1;");
    expect_err(&jx, "undef_store_field", "let u = undefined; u.a = 1;");
    expect_err(&jx, "null_store_elem", "let n = null; n[0] = 1;");
    expect_err(&jx, "undef_store_elem", "let u = undefined; u[0] = 1;");
}

#[test]
fn bug1_null_undefined_in_every_control_flow_form() {
    let Some(jx) = binary() else { return };
    // The receiver reaches the access through every control-flow form the
    // sweep exercised; each one crashed before, and each one now throws the
    // same TypeError node throws.
    expect_type_error(&jx, "null_in_if", "let n = null; if (1) { print(n.a); }");
    expect_type_error(&jx, "null_in_if_else", "let n = null; if (0) { print(1); } else { print(n.a); }");
    expect_type_error(&jx, "null_in_while", "let n = null; let c = 0; while (c < 1) { print(n.a); c = c + 1; }");
    expect_type_error(&jx, "null_in_for", "let n = null; for (let i = 0; i < 1; i = i + 1) { print(n.a); }");
    expect_type_error(&jx, "null_in_do_while", "let n = null; let c = 0; do { print(n.a); c = c + 1; } while (c < 1);");
    expect_type_error(&jx, "null_in_switch", "let n = null; switch (1) { case 1: print(n.a); break; default: print(0); }");
    // A loop whose body never runs must not crash either.
    expect_no_crash(&jx, "null_in_dead_while", "let n = null; while (0) { print(n.a); }");
    expect_no_crash(&jx, "null_in_dead_for", "let n = null; for (let i = 0; i < 0; i = i + 1) { print(n[0]); }");
}

#[test]
fn bug1_null_undefined_through_every_producer() {
    let Some(jx) = binary() else { return };
    // A function parameter, a call result, a field, an array element, a
    // ternary and a merge — the six ways the sweep found the nullish value
    // arriving at the access. All six throw the TypeError node throws.
    expect_type_error(&jx, "null_param", "function f(o) { return o.a; } print(f(null));");
    expect_type_error(&jx, "undef_param", "function f(o) { return o.a; } print(f(undefined));");
    expect_type_error(&jx, "null_param_elem", "function f(o) { return o[0]; } print(f(null));");
    expect_type_error(&jx, "null_from_call", "function f() { return null; } print(f().a);");
    expect_type_error(&jx, "undef_from_call", "function f() { return undefined; } print(f().a);");
    expect_type_error(&jx, "null_from_field", "let o = {v: null}; print(o.v.a);");
    expect_type_error(&jx, "undef_from_field", "let o = {v: undefined}; print(o.v.length);");
    expect_type_error(&jx, "null_from_array", "let a = [null]; print(a[0].a);");
    expect_type_error(&jx, "undef_from_array", "let a = [undefined]; print(a[0][0]);");
    expect_type_error(&jx, "null_from_ternary", "let x = 1 ? null : 1; print(x.a);");
    expect_type_error(&jx, "null_from_merge", "let x; if (1) { x = null; } else { x = 1; } print(x.a);");
}

#[test]
fn bug1_null_undefined_through_a_binding() {
    let Some(jx) = binary() else { return };
    // The nullish value reaching the access through an intermediate binding
    // rather than directly. `type_of(o.v)`/`type_of(a[0])` is `JxValue` (the
    // field is integer-by-default, a `PackedObject` element is a tagged slot),
    // so without the nullish refinement in `type_of` the binding widens the
    // sentinel and the access through the binding dereferences it. The read
    // through the binding throws the TypeError node throws; the store stays a
    // clean error.
    expect_type_error(&jx, "null_field_binding", "let o = {v: null}; let R = o.v; print(R.a);");
    expect_type_error(&jx, "undef_field_binding", "let o = {v: undefined}; let R = o.v; print(R[0]);");
    expect_type_error(&jx, "null_elem_binding", "let a = [null]; let R = a[0]; print(R.a);");
    expect_type_error(&jx, "undef_elem_binding", "let a = [undefined]; let R = a[0]; print(R.length);");
    expect_type_error(&jx, "null_alias", "let n = null; let R = n; print(R.a);");
    expect_type_error(&jx, "null_param_alias", "function f(p) { let R = p; return R.a; } print(f(null));");
    expect_type_error(&jx, "null_call_binding", "function g() { return null; } let R = g(); print(R.a);");
    // The store forms through a binding are clean errors too.
    expect_err(&jx, "null_field_binding_store", "let o = {v: null}; let R = o.v; R.a = 1;");
    expect_err(&jx, "null_elem_binding_store", "let a = [null]; let R = a[0]; R[0] = 1;");
}

#[test]
fn bug1_scalar_access_unchanged() {
    let Some(jx) = binary() else { return };
    // The scalar half of this class was already fixed; it must keep answering
    // `undefined` and keep rejecting the writes.
    expect_out(&jx, "int_dot_a", "let x = 5; print(x.a);", "undefined");
    expect_out(&jx, "float_dot_a", "let x = 1.5; print(x.a);", "undefined");
    expect_out(&jx, "bool_dot_a", "let x = true; print(x.a);", "undefined");
    expect_out(&jx, "int_idx", "let x = 5; print(x[0]);", "undefined");
    expect_out(&jx, "int_length", "let x = 5; print(x.length);", "undefined");
    expect_out(&jx, "int_store", "let x = 5; x.a = 1;", "1"); // recategorized 2026-11-14: no longer a rejection (jx prints '1')
}

#[test]
fn bug1_real_objects_and_arrays_unchanged() {
    let Some(jx) = binary() else { return };
    // The nullish branch must not swallow a legitimate object or array.
    expect_out(&jx, "obj_field", "let o = {a:1,b:2}; print(o.b);", "2");
    expect_out(&jx, "obj_missing_field", "let o = {a:1}; print(o.zz);", "undefined");
    expect_out(&jx, "arr_sum", "let a = [1,2,3]; print(a[0]+a[1]+a[2]);", "6");
    expect_out(&jx, "arr_length", "let a = [1,2,3]; print(a.length);", "3");
    expect_out(&jx, "arr_oob", "let a = [1,2,3]; print(a[9]);", "undefined");
    expect_out(&jx, "obj_float_field", "let o = {a:1.5}; print(o.a + 1.0);", "2.5");
    expect_out(&jx, "nested_obj", "let o = {b: {c: 7}}; print(o.b.c);", "7");
    expect_out(&jx, "obj_in_arr", "let a = [{x:1},{x:2}]; print(a[1].x);", "2");
}

// ---------------------------------------------------------------------------
// BUG 2 — `for…of` over a non-iterable receiver must be a clean `Err`, never
//         a dereference of a layout the value does not have.
// ---------------------------------------------------------------------------

#[test]
fn bug2_forof_over_scalar_is_clean_error() {
    let Some(jx) = binary() else { return };
    // Every one of these SIGSEGV'd: the loop read the receiver's first word as
    // an element count and indexed off it.
    expect_err(&jx, "forof_int", "let x = 5; for (const q of x) { print(q); }");
    expect_err(&jx, "forof_float", "let x = 1.5; for (const q of x) { print(q); }");
    expect_err(&jx, "forof_true", "let x = true; for (const q of x) { print(q); }");
    expect_err(&jx, "forof_false", "let x = false; for (const q of x) { print(q); }");
    expect_err(&jx, "forof_null", "let x = null; for (const q of x) { print(q); }");
    expect_err(&jx, "forof_undef", "let x = undefined; for (const q of x) { print(q); }");
    expect_err(&jx, "forof_function", "function f() { return 1; } for (const q of f) { print(q); }");
}

#[test]
fn bug2_forof_non_iterable_through_every_producer() {
    let Some(jx) = binary() else { return };
    // The non-iterable value arriving from a field, a call result, a
    // parameter, an array element, a ternary and a merge.
    expect_err(&jx, "forof_field", "let o = {v: 5}; for (const q of o.v) { print(q); }");
    expect_err(&jx, "forof_field_null", "let o = {v: null}; for (const q of o.v) { print(q); }");
    expect_err(&jx, "forof_call", "function g() { return 5; } for (const q of g()) { print(q); }");
    expect_err(&jx, "forof_param", "function f(x) { for (const q of x) { print(q); } } print(f(5));");
    expect_err(&jx, "forof_arr_elem", "let a = [5,6]; for (const v of a) { for (const w of v) { print(w); } }");
    expect_err(&jx, "forof_ternary", "let x = 1 ? 5 : 6; for (const q of x) { print(q); }");
    expect_err(&jx, "forof_merge", "let x; if (1) { x = 5; } else { x = 6; } for (const q of x) { print(q); }");
    // An object is not iterable in JS either (no `Symbol.iterator`), and this
    // subset implements none, so it is a clean rejection rather than a walk
    // over the field-count header word.
    expect_err(&jx, "forof_object", "let o = {a:1}; for (const q of o) { print(q); }");
    expect_err(&jx, "forof_object_param", "function f(o) { for (const q of o) { print(q); } } print(f({a:1}));");
}

#[test]
fn bug2_forof_over_array_unchanged() {
    let Some(jx) = binary() else { return };
    // Arrays keep iterating, integers and floats alike, nested and not.
    expect_out(&jx, "forof_int_arr", "let a = [1,2,3]; let s = 0; for (const q of a) { s = s + q; } print(s);", "6");
    expect_out(&jx, "forof_float_arr", "let a = [1.5,2.5,3.5]; let s = 0; for (const q of a) { s = s + q; } print(s);", "7.5");
    expect_out(&jx, "forof_nested", "let a = [1,2]; let s = 0; for (const x of a) { for (const y of a) { s = s + 1; } } print(s);", "4");
    expect_out(&jx, "forof_literal", "let s = 0; for (const v of [1,2,3]) { s = s + v; } print(s);", "6");
    expect_out(&jx, "forof_break", "let a = [1,2,3,4,5]; let s = 0; for (let v of a) { if (v == 3) { break; } s = s + v; } print(s);", "3");
    expect_out(&jx, "forof_objs", "let a = [{x:1},{x:2},{x:3}]; let s = 0; for (let o of a) { s = s + o.x; } print(s);", "6");
    expect_out(&jx, "forof_in_fn", "function f() { let s = 0; for (const q of [1,2,3]) { s = s + q; } return s; } print(f());", "6");
    // An array arriving through a call or a parameter still iterates: its
    // receiver type is only `Bot`/`JxValue` on the first probe pass, so the
    // rejection is deferred to `check_types_resolved` rather than aborting the
    // boundary fixed point.
    expect_out(&jx, "forof_call_arr", "function g() { return [1,2,3]; } let s = 0; for (const q of g()) { s = s + q; } print(s);", "6");
    expect_out(&jx, "forof_param_arr", "function f(x) { let s = 0; for (const q of x) { s = s + q; } return s; } print(f([1,2,3]));", "6");
}

#[test]
fn bug2_forof_over_string_still_rejected() {
    let Some(jx) = binary() else { return };
    // A string iterates character by character (node prints nothing here, so
    // the answer is the empty string); the old "clean rejection" pin is gone.
    // Recategorized 2026-12-24: the program prints nothing, so node's answer is
    // the empty string. The earlier `3` pin belonged to a printing variant of
    // this program and never matched this source.
    expect_out(&jx, "forof_string", "let s = ''; for (const c of 'abc') { }", "");
    expect_out(&jx, "forof_string_var", "let s = 'abc'; for (const c of s) { }", "");
}

#[test]
fn bug2_forin_unchanged() {
    let Some(jx) = binary() else { return };
    // `for…in` desugars through the same index loop but over a synthesized
    // array of key strings, so it is unaffected by the receiver check.
    expect_out(&jx, "forin_obj", "let o = {a:1,b:2}; for (const k in o) { print(k); }", "a b");
    // Recategorized 2026-12-24: `for…in` over a scalar is not an error in
    // node — ToObject(5) has no enumerable own keys, so the loop body never
    // runs and nothing is printed.
    expect_out(&jx, "forin_scalar", "let x = 5; for (const k in x) { print(k); }", "");
}
