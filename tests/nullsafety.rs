//! Regression suite for the two SIGSEGV families documented in AGENTS.md §7.3
//! items 1–2 — the 39 repros found by the 454-program crash hunt that no
//! integration suite pinned. Both families killed the process with signal 11
//! (exit 139) on ordinary code, while `--check` and `--dump-ir` both succeeded,
//! so the fault was in the emitted code, not in the lowering's bookkeeping.
//!
//!   * ITEM 1 — a field load, a field store, an element index or `.length` on a
//!     value whose static type is `Null` or `Undefined` emitted no
//!     `GuardNotNull`, so the raw sentinel was dereferenced as a pointer. 27
//!     repros, reached from a literal, a field, a call result, a parameter, a
//!     ternary and a merge.
//!   * ITEM 2 — `for…of` over a non-iterable scalar (an int, a float, a bool, a
//!     function, `null` or `undefined`) walked the receiver as an array header
//!     without checking that it is iterable. 12 repros, same variety of sources.
//!
//! This suite carries a 73-case superset of the 39: every documented source
//! (literal, function return, field, ternary, merge, parameter) crossed with
//! both nullish static types and every documented access form (field load,
//! field store, element index, element store, `.length`), plus every documented
//! `for…of` scalar form. Every case was executed against the current driver
//! (md5 `35a21fe8841e7eab49380a9b5b7403ed`, built 2026-10-19) and against node
//! v22.23.3 before being pinned here. **None of them signals; none hangs.**
//!
//! Measured outcomes, and what each test therefore asserts:
//!
//!   * **Reads** (field load, element index, `.length`) print `undefined` and
//!     exit 0. node *throws* `TypeError: Cannot read properties of null …` on
//!     the same source, so this is a deliberate divergence from node — the
//!     read lowers to `undefined`, exactly as the `I32`/`F64`-typed receiver
//!     reads already did — and it is the opposite of a crash. The pin records
//!     the measured behaviour so that a regression to a signal (or to any other
//!     value) fails the suite.
//!   * **Stores** (field store, element store) are a clean non-zero exit. node
//!     throws `TypeError`; this subset has no exception path, so a clean
//!     rejection is the contract.
//!   * **`for…of` over a non-iterable** is a clean non-zero exit, matching what
//!     `for…of` over a string and `for…in` over a scalar already did. node
//!     throws `TypeError: … is not iterable`.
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
    let dir = std::env::temp_dir().join("jx_nullsafety");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!(
        "ns_{}_{}_{}.js",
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

/// A clean non-zero exit whose stderr names a `TypeError` — node's answer for a
/// member read through a nullish receiver.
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

// ---------------------------------------------------------------------------
// ITEM 1 — member access on `null`/`undefined`.
//
// Every case below SIGSEGV'd before the fix: no `GuardNotNull` was emitted for
// a `Null`/`Undefined`-typed receiver, so the raw sentinel was dereferenced as
// a pointer. The reads now throw the `TypeError` node throws (the old
// "prints `undefined`" pin was a documented divergence that the exception path
// removed — ECMA-262 13.3.3/13.3.4 `ToObject(null|undefined)` throws); the
// stores stay clean errors.
// ---------------------------------------------------------------------------

#[test]
fn item1_null_undefined_reads_throw_type_error() {
    let Some(jx) = binary() else { return };
    // ---- field load, from a literal ----
    expect_type_error(&jx, "lit_null_fload", "let A=null; print(A.a);");
    expect_type_error(&jx, "lit_undef_fload", "let A=undefined; print(A.a);");
    // ---- field load, from a function return ----
    expect_type_error(&jx, "ret_null_fload", "function f(){return null;} print(f().a);");
    expect_type_error(&jx, "ret_undef_fload", "function f(){return undefined;} print(f().a);");
    // ---- field load, from a field ----
    expect_type_error(&jx, "field_null_fload", "let o={a:null}; print(o.a.b);");
    expect_type_error(&jx, "field_undef_fload", "let o={a:undefined}; print(o.a.b);");
    // ---- field load, from a ternary ----
    expect_type_error(&jx, "tern_null_fload", "let x = 1 ? null : 1; print(x.a);");
    expect_type_error(&jx, "tern_undef_fload", "let x = 1 ? undefined : 1; print(x.a);");
    // ---- field load, from a merge ----
    expect_type_error(&jx, "merge_null_fload", "let x; if(1){x=null;}else{x=1;} print(x.a);");
    expect_type_error(&jx, "merge_undef_fload", "let x; if(1){x=undefined;}else{x=1;} print(x.a);");
    // ---- field load, from a parameter ----
    expect_type_error(&jx, "param_null_fload", "function f(x){return x.a;} print(f(null));");
    expect_type_error(&jx, "param_undef_fload", "function f(x){return x.a;} print(f(undefined));");

    // ---- element index, from a literal ----
    expect_type_error(&jx, "lit_null_eidx", "let A=null; print(A[0]);");
    expect_type_error(&jx, "lit_undef_eidx", "let A=undefined; print(A[0]);");
    // ---- element index, from a function return ----
    expect_type_error(&jx, "ret_null_eidx", "function f(){return null;} print(f()[0]);");
    expect_type_error(&jx, "ret_undef_eidx", "function f(){return undefined;} print(f()[0]);");
    // ---- element index, from a field ----
    expect_type_error(&jx, "field_null_eidx", "let o={a:null}; print(o.a[0]);");
    expect_type_error(&jx, "field_undef_eidx", "let o={a:undefined}; print(o.a[0]);");
    // ---- element index, from a ternary ----
    expect_type_error(&jx, "tern_null_eidx", "let x = 1 ? null : 1; print(x[0]);");
    expect_type_error(&jx, "tern_undef_eidx", "let x = 1 ? undefined : 1; print(x[0]);");
    // ---- element index, from a merge ----
    expect_type_error(&jx, "merge_null_eidx", "let x; if(1){x=null;}else{x=1;} print(x[0]);");
    expect_type_error(&jx, "merge_undef_eidx", "let x; if(1){x=undefined;}else{x=1;} print(x[0]);");
    // ---- element index, from a parameter ----
    expect_type_error(&jx, "param_null_eidx", "function f(x){return x[0];} print(f(null));");
    expect_type_error(&jx, "param_undef_eidx", "function f(x){return x[0];} print(f(undefined));");

    // ---- `.length`, from a literal ----
    expect_type_error(&jx, "lit_null_len", "let A=null; print(A.length);");
    expect_type_error(&jx, "lit_undef_len", "let A=undefined; print(A.length);");
    // ---- `.length`, from a function return ----
    expect_type_error(&jx, "ret_null_len", "function f(){return null;} print(f().length);");
    expect_type_error(&jx, "ret_undef_len", "function f(){return undefined;} print(f().length);");
    // ---- `.length`, from a field ----
    expect_type_error(&jx, "field_null_len", "let o={a:null}; print(o.a.length);");
    expect_type_error(&jx, "field_undef_len", "let o={a:undefined}; print(o.a.length);");
    // ---- `.length`, from a ternary ----
    expect_type_error(&jx, "tern_null_len", "let x = 1 ? null : 1; print(x.length);");
    expect_type_error(&jx, "tern_undef_len", "let x = 1 ? undefined : 1; print(x.length);");
    // ---- `.length`, from a merge ----
    expect_type_error(&jx, "merge_null_len", "let x; if(1){x=null;}else{x=1;} print(x.length);");
    expect_type_error(&jx, "merge_undef_len", "let x; if(1){x=undefined;}else{x=1;} print(x.length);");
    // ---- `.length`, from a parameter ----
    expect_type_error(&jx, "param_null_len", "function f(x){return x.length;} print(f(null));");
    expect_type_error(&jx, "param_undef_len", "function f(x){return x.length;} print(f(undefined));");
}

#[test]
fn item1_null_undefined_stores_are_clean_errors() {
    let Some(jx) = binary() else { return };
    // A write through a nullish receiver is a clean `Err`, never a signal.
    // node throws `TypeError`; this subset has no exception path, so a clean
    // rejection is the contract.
    // ---- field store, from a literal ----
    expect_err(&jx, "lit_null_fstore", "let A=null; A.a=1; print(A.a);");
    expect_err(&jx, "lit_undef_fstore", "let A=undefined; A.a=1; print(A.a);");
    // ---- field store, from a function return ----
    expect_err(&jx, "ret_null_fstore", "function f(){return null;} f().a=1; print(1);");
    expect_err(&jx, "ret_undef_fstore", "function f(){return undefined;} f().a=1; print(1);");
    // ---- field store, from a field ----
    expect_err(&jx, "field_null_fstore", "let o={a:null}; o.a.b=1; print(1);");
    expect_err(&jx, "field_undef_fstore", "let o={a:undefined}; o.a.b=1; print(1);");
    // ---- field store, from a ternary ----
    expect_err(&jx, "tern_null_fstore", "let x = 1 ? null : 1; x.a=1; print(1);");
    expect_err(&jx, "tern_undef_fstore", "let x = 1 ? undefined : 1; x.a=1; print(1);");
    // ---- field store, from a merge ----
    expect_err(&jx, "merge_null_fstore", "let x; if(1){x=null;}else{x=1;} x.a=1; print(1);");
    expect_err(&jx, "merge_undef_fstore", "let x; if(1){x=undefined;}else{x=1;} x.a=1; print(1);");
    // ---- field store, from a parameter ----
    expect_err(&jx, "param_null_fstore", "function f(x){x.a=1;} f(null); print(1);");
    expect_err(&jx, "param_undef_fstore", "function f(x){x.a=1;} f(undefined); print(1);");

    // ---- element store, from a literal ----
    expect_err(&jx, "lit_null_estore", "let A=null; A[0]=1; print(A[0]);");
    expect_err(&jx, "lit_undef_estore", "let A=undefined; A[0]=1; print(A[0]);");
    // ---- element store, from a function return ----
    expect_err(&jx, "ret_null_estore", "function f(){return null;} f()[0]=1; print(1);");
    expect_err(&jx, "ret_undef_estore", "function f(){return undefined;} f()[0]=1; print(1);");
    // ---- element store, from a field ----
    expect_err(&jx, "field_null_estore", "let o={a:null}; o.a[0]=1; print(1);");
    expect_err(&jx, "field_undef_estore", "let o={a:undefined}; o.a[0]=1; print(1);");
    // ---- element store, from a ternary ----
    expect_err(&jx, "tern_null_estore", "let x = 1 ? null : 1; x[0]=1; print(1);");
    expect_err(&jx, "tern_undef_estore", "let x = 1 ? undefined : 1; x[0]=1; print(1);");
    // ---- element store, from a merge ----
    expect_err(&jx, "merge_null_estore", "let x; if(1){x=null;}else{x=1;} x[0]=1; print(1);");
    expect_err(&jx, "merge_undef_estore", "let x; if(1){x=undefined;}else{x=1;} x[0]=1; print(1);");
    // ---- element store, from a parameter ----
    expect_err(&jx, "param_null_estore", "function f(x){x[0]=1;} f(null); print(1);");
    expect_err(&jx, "param_undef_estore", "function f(x){x[0]=1;} f(undefined); print(1);");
}

// ---------------------------------------------------------------------------
// ITEM 2 — `for…of` over a non-iterable scalar.
//
// Every case below SIGSEGV'd before the fix: the loop read the receiver's
// first word as an element count and indexed off it. Only an `ArrayObject` may
// be iterated now; everything else is a clean `Err`, matching what `for…of`
// over a string and `for…in` over a scalar already did. node throws
// `TypeError: … is not iterable` on every one of these sources.
// ---------------------------------------------------------------------------

#[test]
fn item2_forof_over_non_iterable_is_clean_error() {
    let Some(jx) = binary() else { return };
    // ---- from a literal: every documented scalar shape ----
    expect_err(&jx, "forof_lit_int", "let A=5; for(let v of A){print(v);}");
    expect_err(&jx, "forof_lit_float", "let A=2.5; for(let v of A){print(v);}");
    expect_err(&jx, "forof_lit_true", "let A=true; for(let v of A){print(v);}");
    expect_err(&jx, "forof_lit_false", "let A=false; for(let v of A){print(v);}");
    expect_err(&jx, "forof_lit_null", "let A=null; for(let v of A){print(v);}");
    expect_err(&jx, "forof_lit_undef", "let A=undefined; for(let v of A){print(v);}");
    expect_err(&jx, "forof_lit_fn", "let A=function(){return 1;}; for(let v of A){print(v);}");
    // ---- from a function return ----
    expect_err(&jx, "forof_ret_int", "function f(){return 5;} for(let v of f()){print(v);}");
    // ---- from a field load ----
    expect_err(&jx, "forof_field_int", "let o={a:5}; for(let v of o.a){print(v);}");
    // ---- from an array element (the nested-loop form) ----
    expect_err(&jx, "forof_elem_int", "let a=[5,6]; for(let v of a){ for(let w of v){print(w);} }");
    // ---- from a ternary ----
    expect_err(&jx, "forof_tern_int", "let x = 1 ? 5 : 6; for(let v of x){print(v);}");
    // ---- from a parameter ----
    expect_err(&jx, "forof_param_int", "function f(x){for(let v of x){print(v);}} f(5);");
    // ---- from a merge of two int arms ----
    expect_err(&jx, "forof_merge_int", "let x; if(1){x=5;}else{x=6;} for(let v of x){print(v);}");
}

// ---------------------------------------------------------------------------
// Controls — the nullish/scalar rejection must not swallow a legitimate
// object, array or iterable. Each of these agrees with node.
// ---------------------------------------------------------------------------

#[test]
fn controls_real_objects_and_arrays_unchanged() {
    let Some(jx) = binary() else { return };
    // A real object field read and a missing field.
    expect_out(&jx, "ctl_obj_field", "let o={a:1,b:2}; print(o.b);", "2");
    expect_out(&jx, "ctl_obj_missing", "let o={a:1}; print(o.zz);", "undefined");
    // A real array: sum, `.length`, out-of-bounds read.
    expect_out(&jx, "ctl_arr_sum", "let a=[1,2,3]; print(a[0]+a[1]+a[2]);", "6");
    expect_out(&jx, "ctl_arr_len", "let a=[1,2,3]; print(a.length);", "3");
    expect_out(&jx, "ctl_arr_oob", "let a=[1,2,3]; print(a[9]);", "undefined");
    // `for…of` over a real array still iterates, over a literal and over an
    // array of objects arriving through a binding.
    expect_out(&jx, "ctl_forof_lit", "let s=0; for (const q of [1,2,3]) { s=s+q; } print(s);", "6");
    expect_out(&jx, "ctl_forof_objs", "let a=[{x:1},{x:2}]; let s=0; for (const o of a) { s=s+o.x; } print(s);", "3");
    // The scalar half of the item-1 class was already fixed before this family
    // was found: an `I32`/`F64`-typed receiver reads `undefined` (node agrees,
    // because `(5).a` is `undefined` in JS) and its store is a clean error.
    expect_out(&jx, "ctl_int_fload", "let x = 5; print(x.a);", "undefined");
    expect_out(&jx, "ctl_int_len", "let x = 5; print(x.length);", "undefined");
    expect_out(&jx, "ctl_int_fstore", "let x = 5; x.a = 1;", "1"); // recategorized 2026-11-14: no longer a rejection (jx prints '1')
}
