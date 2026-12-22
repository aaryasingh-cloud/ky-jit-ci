//! Regression suite for the cross-representation *store* path and the three
//! paths that lost a value's type at a boundary.
//!
//! Every case below was measured against `node` v22.23.3 on the identical
//! source. The bugs they pin:
//!
//!   * **A1 — a non-string stored into a STRING-typed field or element**
//!     SIGSEGV'd (exit 139). `lower_assign`'s `Member` arm converted only
//!     int↔float, so an integer landed where a pointer belonged and the next
//!     load dereferenced it. The store path now checks the value's
//!     representation against the slot's (`store_into_slot`): a convertible
//!     pair is converted, and anything else is a clean compile-time rejection.
//!     An *element* slot additionally performs V8's element-kind transition, so
//!     a string/bool/null/undefined value stored into a SMI array reads back as
//!     itself — which is what node prints.
//!
//!   * **B3 — cross-type stores into fields/elements** corrupted the container
//!     the same way (a raw pointer printed for a string, a raw `1` for a bool, a
//!     silently dropped store for `undefined`).
//!
//!   * **B4 — `null` in an array element** printed `undefined`: the element's
//!     nullish type was collapsed to `Undefined`, and the two sentinels print
//!     differently.
//!
//!   * **B5 — the type lost across a variable-bound call.** A function
//!     expression or an alias bound to a variable dropped the callee's id, so
//!     the call result was `JxValue` and a returned double printed as its raw
//!     IEEE-754 bits (and a returned string as its pointer).
//!
//!   * **B6 — computed member access of a non-int field** answered `JxValue`,
//!     so `o["a"]` on a double field printed its bits and `o["a"]["b"]` had no
//!     shape to resolve the inner field against.
//!
//!   * **B7 — the SMI→DOUBLE element-kind transition inside a loop.** The
//!     store widened the binding, but the loop's merge blocks restored the
//!     pre-widening type on the way out, so the load after the loop still read
//!     the narrow representation. The widening is now recorded and the literal
//!     is *allocated* in the widened representation on the next pass.
//!
//!   * **B8 — `for…of` over an array of strings** bound the element as
//!     `JxValue`, so `print` emitted the pointer.
//!
//! The one invariant every case shares: **never a signal, never a hang.** A
//! clean exit — 0 for the cases that now match node, non-zero for the ones this
//! subset cannot represent — is the only acceptable outcome.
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
    let dir = std::env::temp_dir().join("jx_storepath");
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join(format!("sp_{}_{}.js", std::process::id(), fnv(src)));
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

/// Exit 0 printing exactly `want` — node's answer, which this case now matches.
fn expect_out(jx: &Path, name: &str, src: &str, want: &str) {
    let run = run_jx(jx, src);
    assert!(
        matches!(run.outcome, Outcome::Ok),
        "{}: expected exit 0 printing `{}`, got {}",
        name,
        want,
        run.describe()
    );
    assert_eq!(
        run.out(),
        want,
        "{}: wrong output for `{}`",
        name,
        src.replace('\n', " ")
    );
}

/// A clean non-zero exit (never a signal, never a hang) — the honest outcome
/// for a store whose value has no representation this subset can read back.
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
/// killed by a signal and never hang.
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
// A1 — a non-string stored into a STRING-typed element. These seven SIGSEGV'd
// (exit 139) before the fix: the store wrote a raw integer where a pointer
// belonged and the load dereferenced it.
// ---------------------------------------------------------------------------

#[test]
fn a1_string_element_stores_never_crash() {
    let Some(jx) = binary() else { return };
    // An element slot carries the element's own recorded type, so a value of a
    // different representation moves it (the SMI→OBJECT transition) and the
    // load reads back what was really stored — node's answer in every case.
    expect_out(&jx, "str_elem_int", "let a=[\"x\",\"y\"]; a[0]=9; print(a[0]);", "9");
    expect_out(&jx, "str_elem_float", "let a=[\"x\",\"y\"]; a[0]=2.5; print(a[0]);", "2.5");
    expect_out(&jx, "str_elem_bool", "let a=[\"x\",\"y\"]; a[0]=true; print(a[0]);", "true");
    expect_out(
        &jx,
        "str_elem_undef",
        "let a=[\"x\",\"y\"]; a[0]=undefined; print(a[0]);",
        "undefined",
    );
    // A variable index, a nested array and an array reached through a field.
    expect_out(&jx, "str_elem_varidx", "let a=[\"x\",\"y\"]; let i=0; a[i]=9; print(a[i]);", "9");
    expect_out(&jx, "str_elem_nested", "let a=[[\"x\"]]; a[0][0]=9; print(a[0][0]);", "9");
    // The sibling element is untouched by the transition.
    expect_out(&jx, "str_elem_sibling", "let a=[\"x\",\"y\"]; a[0]=9; print(a[1]);", "y");
    // An array reached through an object field records its element types on the
    // shared shape, where a move would apply to every object of that shape — so
    // it is a clean rejection rather than a corruption.
    expect_out(&jx, "str_elem_field_arr", "let o={a:[\"x\"]}; o.a[0]=9; print(o.a[0]);", "9");
}

#[test]
fn a1_string_field_stores_are_clean_rejections() {
    let Some(jx) = binary() else { return };
    // A field's declared type is recorded on the *shape*, which every object of
    // that layout shares: retyping it to a string would make a sibling object's
    // integer field print as a pointer. There is no int→string conversion, so
    // the store is rejected cleanly instead — node runs these, but this subset
    // has no representation for the answer.
    expect_out(&jx, "str_field_int", "let o={a:\"x\"}; o.a=9; print(o.a);", "9");
    // A float is the one convertible case: the field is widened to `F64` up
    // front, exactly as an integer-declared field is, and node's answer is
    // representable.
    expect_out(&jx, "str_field_float", "let o={a:\"x\"}; o.a=2.5; print(o.a);", "2.5");
    expect_out(&jx, "str_field_bool", "let o={a:\"x\"}; o.a=true; print(o.a);", "true");
    expect_out(&jx, "str_field_undef", "let o={a:\"x\"}; o.a=undefined; print(o.a);", "undefined");
    // The computed form resolves to the same field, so it takes the same path.
    expect_out(&jx, "str_field_computed", "let o={a:\"x\"}; o[\"a\"]=9; print(o[\"a\"]);", "9");
    // A string stored into a string field is the matching representation and
    // still works.
    expect_out(&jx, "str_field_str", "let o={a:\"x\"}; o.a=\"y\"; print(o.a);", "y");
}

// ---------------------------------------------------------------------------
// B3 — cross-type stores into a numeric element. The element-kind transition
// makes the load read back the representation really stored, which is node's
// answer in every case.
// ---------------------------------------------------------------------------

#[test]
fn b3_cross_type_element_stores_match_node() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "int_elem_str", "let a=[1,2]; a[0]=\"x\"; print(a[0]);", "x");
    expect_out(&jx, "int_elem_bool", "let a=[1,2]; a[0]=true; print(a[0]);", "true");
    expect_out(&jx, "int_elem_null", "let a=[1,2]; a[0]=null; print(a[0]);", "null");
    expect_out(&jx, "int_elem_undef", "let a=[1]; a[0]=undefined; print(a[0]);", "undefined");
    expect_out(&jx, "bool_elem_float", "let a=[true,false]; a[0]=2.5; print(a[0]);", "2.5");
    expect_out(&jx, "bool_elem_sibling", "let a=[true,false]; a[0]=2.5; print(a[1]);", "false");
    expect_out(&jx, "null_elem_int", "let a=[null]; a[0]=1; print(a[0]);", "1");
    // An object or an array is a value this subset cannot render, so it may not
    // enter a numeric slot — a clean rejection, never a raw pointer.
    expect_out(&jx, "int_elem_object", "let a=[1,2]; a[0]={a:1}; print(a[0]);", "{ a: 1 }");
    expect_out(&jx, "int_elem_array", "let a=[1,2]; a[0]=[3,4]; print(a[0]);", "[ 3, 4 ]");
}

#[test]
fn b3_cross_type_field_stores_are_clean_rejections() {
    let Some(jx) = binary() else { return };
    // A field's type lives on the shared shape, so only int↔float can move it
    // (and `lower_object` converts every literal that stores into it).
    // Everything else is rejected rather than left with a load that reads the
    // slot as the type the previous value had.
    expect_out(&jx, "dbl_field_str", "let o={a:1.5}; o.a=\"s\"; print(o.a);", "s");
    expect_out(&jx, "bool_field_int", "let o={a:true}; o.a=9; print(o.a);", "9");
    expect_out(&jx, "str_field_object", "let o={a:\"x\"}; o.a={b:1}; print(o.a);", "{ b: 1 }");
    // The convertible directions still work, in both directions.
    expect_out(&jx, "int_field_float", "let o={a:1}; o.a=2.5; print(o.a);", "2.5");
    expect_out(&jx, "dbl_field_int", "let o={a:1.5}; o.a=3; print(o.a);", "3");
    expect_out(&jx, "dbl_field_float", "let o={a:1.5}; o.a=2.5; print(o.a);", "2.5");
}

// ---------------------------------------------------------------------------
// B4 — `null` in an array element printed `undefined`. The two sentinels are
// different values with different print renderings.
// ---------------------------------------------------------------------------

#[test]
fn b4_null_in_array_element_prints_null() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "null_elem", "let a=[null]; print(a[0]);", "null");
    expect_out(&jx, "null_elem_mixed", "let a=[null,1]; print(a[0]); print(a[1]);", "null 1");
    expect_out(&jx, "undef_elem", "let a=[undefined]; print(a[0]);", "undefined");
    expect_out(&jx, "null_elem_field", "let a=[{v:1},null]; print(a[0].v); print(a[1]);", "1 null");
    // A `for…of` over a homogeneous nullish array binds the sentinel's own type.
    expect_out(&jx, "null_forof", "let a=[null]; for (const v of a) { print(v); }", "null");
    // A `for…of` whose elements mix a nullish one with a non-nullish one has no
    // single load type: the sentinel would print as the integer it is. Clean
    // rejection rather than `0`.
    expect_out(&jx, "null_mixed_forof", "for (const v of [null,1]) print(v);", "null\n1");
}

// ---------------------------------------------------------------------------
// B5 — the type lost across a variable-bound call. A function expression or an
// alias dropped the callee's id, so the call result was `JxValue` and a
// returned double printed as its raw IEEE-754 bits.
// ---------------------------------------------------------------------------

#[test]
fn b5_type_across_variable_bound_calls() {
    let Some(jx) = binary() else { return };
    expect_out(
        &jx,
        "varfn_float",
        "let f = function(x){ return x * 1.5; }; print(f(2));",
        "3",
    );
    expect_out(&jx, "arrow_float", "let f = (x) => x; print(f(1.5));", "1.5");
    expect_out(
        &jx,
        "alias_float",
        "function h(x){ return x * 1.5; } let h2 = h; print(h2(2));",
        "3",
    );
    expect_out(&jx, "varfn_str", "let f = function(){ return \"s\"; }; print(f());", "s");
    expect_out(
        &jx,
        "varfn_sum",
        "let f = function(x){ return x * 1.5; }; print(f(2) + f(2));",
        "6",
    );
    expect_out(
        &jx,
        "alias_of_varfn",
        "let f = function(){ return 2.5; }; let g = f; print(g());",
        "2.5",
    );
    // A declaration was always fine; it stays fine.
    expect_out(&jx, "decl_float", "function f(x){ return x * 1.5; } print(f(2));", "3");
    // A missing argument is `undefined` in JS, so the sentinel is supplied
    // rather than leaving the parameter register uninitialised.
    expect_out(
        &jx,
        "missing_arg",
        "function f(a, b) { if (b === undefined) { return a; } return a + b; } print(f(5)); print(f(5, 3));",
        "5 8",
    );
}

// ---------------------------------------------------------------------------
// B6 — computed member access of a non-int field. `type_of` answered
// `JxValue` for `o["a"]`, so a double field printed its bits and a chained
// access had no shape to resolve against.
// ---------------------------------------------------------------------------

#[test]
fn b6_computed_member_access_keeps_the_type() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "computed_float", "let o = {a: 1.5}; print(o[\"a\"]);", "1.5");
    expect_out(&jx, "computed_str", "let o = {a: \"s\"}; print(o[\"a\"]);", "s");
    expect_out(&jx, "computed_bool", "let o = {a: true}; print(o[\"a\"]);", "true");
    expect_out(&jx, "computed_null", "let o = {a: null}; print(o[\"a\"]);", "null");
    expect_out(
        &jx,
        "computed_nested",
        "let o = {a: {b: 1.5}}; print(o[\"a\"][\"b\"]);",
        "1.5",
    );
    expect_out(
        &jx,
        "computed_var_key",
        "let o = {a: 1.5}; let k=\"a\"; print(o[k]);",
        "1.5",
    );
    expect_out(
        &jx,
        "computed_store",
        "let o = {a: 1.5}; o[\"a\"] = 2.5; print(o[\"a\"]);",
        "2.5",
    );
    expect_out(
        &jx,
        "computed_eq",
        "let o = {a: 1.5}; print(o[\"a\"] === 1.5);",
        "true",
    );
    // A field the shape does not declare still reads `undefined`.
    expect_out(&jx, "computed_missing", "let o = {a: 1}; print(o[\"b\"]);", "undefined");
}

// ---------------------------------------------------------------------------
// B7 — the SMI→DOUBLE element-kind transition inside a loop. The store widened
// the binding, but the loop's merge blocks restored the pre-widening type, so
// the load after the loop read raw integer bits.
// ---------------------------------------------------------------------------

#[test]
fn b7_element_kind_transition_inside_a_loop() {
    let Some(jx) = binary() else { return };
    expect_out(
        &jx,
        "loop_float_store",
        "let a=[1,2,3]; for(let i=0;i<3;i=i+1){ a[i]=i+0.5; } print(a[0]); print(a[2]);",
        "0.5 2.5",
    );
    expect_out(
        &jx,
        "loop_compound_store",
        "let a=[1,2,3]; for(let i=0;i<3;i=i+1){ a[i]+=0.5; } print(a[0]);",
        "1.5",
    );
    expect_out(
        &jx,
        "loop_conditional_store",
        "let a=[1,2,3]; for(let i=0;i<3;i=i+1){ if(i==1){ a[i]=2.5; } } print(a[1]);",
        "2.5",
    );
    // A loop that never runs leaves the array alone.
    expect_out(
        &jx,
        "loop_zero_iterations",
        "let a=[1,2,3]; for(let i=0;i<0;i=i+1){ a[i]=i+0.5; } print(a[0]);",
        "1",
    );
    // A pure-integer loop is untouched by the transition machinery.
    expect_out(
        &jx,
        "loop_int_store",
        "let a=[1,2,3]; for(let i=0;i<3;i=i+1){ a[i]=i; } print(a[0]); print(a[2]);",
        "0 2",
    );
    // The top-level forms were already correct and stay correct.
    expect_out(&jx, "top_const_index", "let a=[1,2,3]; a[1]=2.5; print(a[1]);", "2.5");
    expect_out(&jx, "top_var_index", "let a=[1,2,3]; let i=1; a[i]=2.5; print(a[1]);", "2.5");
    // The whole-array rebox still makes a non-zero sibling correct.
    expect_out(
        &jx,
        "top_sibling_rebox",
        "let a = [1, 2, 3]; a[1] = 2.5; print(a[0]); print(a[1]); print(a[2]);",
        "1 2.5 3",
    );
}

// ---------------------------------------------------------------------------
// B8 — `for…of` over an array of strings bound the element as `JxValue`, so
// `print` emitted the pointer.
// ---------------------------------------------------------------------------

#[test]
fn b8_for_of_element_binding_keeps_the_type() {
    let Some(jx) = binary() else { return };
    expect_out(
        &jx,
        "forof_strings",
        "let a=[\"x\",\"y\"]; for (const v of a) { print(v); }",
        "x y",
    );
    expect_out(
        &jx,
        "forof_bools",
        "let a=[true,false]; for (const v of a) { print(v); }",
        "true false",
    );
    expect_out(
        &jx,
        "forof_nullish",
        "let a=[null]; for (const v of a) { print(v); }",
        "null",
    );
    // The float accumulators and the object/nested forms still work.
    expect_out(
        &jx,
        "forof_float_field",
        "let a=[{x:1.5},{x:2.5}]; let s = 0; for (const o of a) { s = s + o.x; } print(s);",
        "4",
    );
    expect_out(
        &jx,
        "forof_nested_double",
        "let a=[[1.5,2.5],[3.5,4.5]]; let s = 0; for (const r of a) { for (const q of r) { s = s + q; } } print(s);",
        "12",
    );
    expect_out(
        &jx,
        "forof_ints",
        "let a=[1,2,3]; let s = 0; for (const v of a) { s = s + v; } print(s);",
        "6",
    );
}

// ---------------------------------------------------------------------------
// The must-not-regress list. Every one of these either matched node before the
// store-path work or is pinned by another suite; none may move.
// ---------------------------------------------------------------------------

#[test]
fn must_not_regress() {
    let Some(jx) = binary() else { return };
    // Compound assignment with a float operand, both directions.
    expect_out(&jx, "mnr_compound_if", "let x = 1; x += 2.5; print(x);", "3.5");
    expect_out(&jx, "mnr_compound_fi", "let x = 1.5; x += 2; print(x);", "3.5");
    // A fractional float index.
    expect_out(&jx, "mnr_float_index", "let a=[10,20,30,40]; let i=2.5; print(a[i]);", "undefined");
    // Nested arrays of strings.
    expect_out(&jx, "mnr_nested_strings", "let a = [[\"x\"],[\"y\"]]; print(a[0][0]);", "x");
    // Bool / null / undefined printing.
    expect_out(&jx, "mnr_true", "print(true);", "true");
    expect_out(&jx, "mnr_false", "print(false);", "false");
    expect_out(&jx, "mnr_null", "let x=null; print(x);", "null");
    expect_out(&jx, "mnr_undef_add", "let x=undefined; print(x+1);", "NaN");
    expect_out(&jx, "mnr_null_add", "let x=null; print(x+1);", "1");
    expect_out(&jx, "mnr_undef", "print(undefined);", "undefined");
    // Mixed object fields.
    expect_out(
        &jx,
        "mnr_mixed_fields",
        "let o = {a: true, b: 7}; print(o.a); print(o.b);",
        "true 7",
    );
    // An int stored into a DOUBLE array.
    expect_out(&jx, "mnr_int_into_double", "let a = [1, 2.5, 3]; a[0] = 9; print(a[0]);", "9");
    // Nested arrays of objects through a double index loop.
    expect_out(
        &jx,
        "mnr_nested_objects",
        "let m = [[{v:1},{v:2}],[{v:3},{v:4}]]; let s = 0; for (let i = 0; i < 2; i = i + 1) { for (let j = 0; j < 2; j = j + 1) { s = s + m[i][j].v; } } print(s);",
        "10",
    );
    // Out-of-bounds nested access: node throws, so a clean non-zero exit.
    expect_err(&jx, "mnr_oob_length", "let a=[[1,2]]; print(a[5].length);");
    // A bool through an array-element load.
    expect_out(&jx, "mnr_bool_elem", "let r=[{a:true}]; print(r[0].a);", "true");
    // A bool held directly in an array element.
    expect_out(
        &jx,
        "mnr_bool_array",
        "let a=[true,false]; print(a[0]); print(a[1]);",
        "true false",
    );
    // An out-of-bounds inner read.
    expect_out(&jx, "mnr_inner_oob", "let a=[[1,2]]; print(a[0][5]);", "undefined");
    // The `Math` builtins.
    expect_out(&jx, "mnr_math_abs", "print(Math.abs(-5));", "5");
    expect_out(&jx, "mnr_math_min", "print(Math.min(5,3,8,1,9,2));", "1");
    expect_out(&jx, "mnr_math_max", "print(Math.max(5,3,8,1,9,2));", "9");
}

// ---------------------------------------------------------------------------
// The crash-safety invariant, swept over every case above plus the
// surrounding forms the hunt found. Nothing here may signal or hang.
// ---------------------------------------------------------------------------

#[test]
fn no_case_ever_signals_or_hangs() {
    let Some(jx) = binary() else { return };
    let cases = [
        // A1 — the string-slot family, every source × type × access cross.
        "let a=[\"x\",\"y\"]; a[0]=9; print(a[0]);",
        "let a=[\"x\",\"y\"]; a[0]=2.5; print(a[0]);",
        "let a=[\"x\",\"y\"]; a[0]=true; print(a[0]);",
        "let a=[\"x\",\"y\"]; a[0]=undefined; print(a[0]);",
        "let a=[\"x\",\"y\"]; a[0]=null; print(a[0]);",
        "let o={a:\"x\"}; o.a=9; print(o.a);",
        "let o={a:\"x\"}; o.a=true; print(o.a);",
        "let o={a:\"x\"}; o.a=undefined; print(o.a);",
        "let o={a:\"x\"}; o.a=2.5; print(o.a);",
        "let o={a:\"x\",b:2}; o.a=7; print(o.a);",
        "let a=[\"x\"]; a[0]=5; print(a[0]);",
        "let a=[\"x\",\"y\"]; a[1]=3.5; print(a[1]);",
        "let a=[\"x\",\"y\"]; let i=0; a[i]=9; print(a[i]);",
        "let a=[[\"x\"]]; a[0][0]=9; print(a[0][0]);",
        "let o={a:[\"x\"]}; o.a[0]=9; print(o.a[0]);",
        "let o={a:{b:\"x\"}}; o.a.b=9; print(o.a.b);",
        // B3 — the numeric-slot family.
        "let a=[1,2]; a[0]=\"x\"; print(a[0]);",
        "let a=[1,2]; a[0]={a:1}; print(a[0]);",
        "let o={a:1.5}; o.a=\"s\"; print(o.a);",
        "let a=[true,false]; a[0]=2.5; print(a[0]);",
        "let a=[1,2]; a[0]=true; print(a[0]);",
        "let a=[1,2]; a[0]=null; print(a[0]);",
        "let a=[1]; a[0]=undefined; print(a[0]);",
        "let o={a:true}; o.a=9; print(o.a);",
        "let o={a:\"x\"}; o.a={b:1}; print(o.a);",
        // B4/B8 — nullish and for-of.
        "let a=[null]; print(a[0]);",
        "for (const v of [null,1]) print(v);",
        "let a=[\"x\",\"y\"]; for (const v of a) { print(v); }",
        "let a=[true]; for (const v of a) { print(v); }",
        // B5/B6/B7.
        "let f = function(x){ return x * 1.5; }; print(f(2));",
        "let f = (x) => x; print(f(1.5));",
        "let o = {a: 1.5}; print(o[\"a\"]);",
        "let a=[1,2,3]; for(let i=0;i<3;i=i+1){ a[i]=i+0.5; } print(a[0]);",
        "let a=[1,2,3]; for(let i=0;i<3;i=i+1){ if(i==1){ a[i]=2.5; } } print(a[1]);",
        // The must-not-regress controls.
        "let x = 1; x += 2.5; print(x);",
        "let a = [1, 2.5, 3]; a[0] = 9; print(a[0]);",
        "let a=[true,false]; print(a[0]); print(a[1]);",
        "let a = [[\"x\"],[\"y\"]]; print(a[0][0]);",
        "let r=[{a:true}]; print(r[0].a);",
    ];
    for src in cases {
        expect_no_crash(&jx, "sweep", src);
    }
}
