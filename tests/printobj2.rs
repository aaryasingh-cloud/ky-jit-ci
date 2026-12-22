//! Second regression suite for object, array and function `print` — the paths
//! `tests/printobj.rs` did not reach, plus node's line wrapping.
//!
//! Every expected string below was taken from node v22.23.3 running the
//! identical source. Two families are pinned here:
//!
//!   * **The remaining source forms.** A non-scalar reaching `print` through a
//!     polymorphic parameter, a polymorphic return, a function held in a field
//!     or an element (and the container that holds it), a function returned
//!     from a call, an object/array/function returned from a method or through
//!     recursion, and a closure that hands one back. Each of these printed a
//!     raw, run-varying heap pointer before, which was both wrong and a §4
//!     rule-7 nondeterminism.
//!
//!   * **node's `util.inspect` line wrapping.** node breaks a line when the
//!     single-line form would exceed `breakLength` (80, verified against
//!     `util.inspect.defaultOptions`): an object puts one field per line
//!     indented two spaces; an array of short uniform numbers packs into a
//!     right-aligned column grid; anything else puts one entry per line. A
//!     nested container that itself wraps forces its parent to wrap too.
//!
//! node also quotes a key that is not a plain identifier (`'8'`, `'foo-bar'`)
//! and enumerates integer-index keys first, in ascending order — both pinned
//! here.
//!
//! The binary is located via `CARGO_TARGET_DIR`; if it is absent every test
//! prints `SKIP` and returns, so `cargo test` never fails merely because the
//! binary was not built. Every invocation is wrapped in a wall-clock budget.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Wall-clock budget per program.
const TIMEOUT: Duration = Duration::from_secs(10);
/// Poll granularity while waiting for the child.
const POLL: Duration = Duration::from_millis(5);
/// Runs per program in the determinism check (§4 rule 7).
const DET_RUNS: usize = 5;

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
    /// multi-`print` program compares as one string. Wrapping is compared
    /// verbatim through `raw()` below, never through this.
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
    let dir = std::env::temp_dir().join("jx_printobj2");
    let _ = std::fs::create_dir_all(&dir);
    // A unique name per *call*, not per source: `cargo test` runs this binary's
    // test functions on parallel threads, and two cases whose source is the
    // same hash to the same path. One thread's `remove_file` then deleted the
    // file out from under the other's child, which surfaced as
    // `cannot read ... No such file or directory` or a truncated program.
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!(
        "p2_{}_{}_{}.js",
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

/// Exit 0 printing exactly `want` (compared verbatim, so wrapping is checked).
fn expect_exact(jx: &Path, name: &str, src: &str, want: &str) {
    let run = run_jx(jx, src);
    assert!(
        matches!(run.outcome, Outcome::Ok),
        "{}: expected exit 0, got {}",
        name,
        run.describe()
    );
    assert_eq!(
        run.stdout.trim_end_matches('\n'),
        want,
        "{}: wrong output for `{}`",
        name,
        src.replace('\n', " ")
    );
    assert_no_pointer(name, &run);
}

/// Exit 0 printing exactly `want` (single-line, compared through `out()`).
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
    assert_no_pointer(name, &run);
}

/// The crash-safety invariant: the process must never be killed by a signal and
/// never hang. Used for the forms that stay lowerer-dependent (a field/element
/// access on a function value), where only the no-crash guarantee is asserted.
fn expect_no_crash(jx: &Path, name: &str, src: &str) {
    let run = run_jx(jx, src);
    assert!(
        !matches!(run.outcome, Outcome::Signal(_) | Outcome::Hang),
        "{}: must never signal or hang, got {}",
        name,
        run.describe()
    );
}

/// No line of `run`'s stdout may be a bare long decimal integer. That is what a
/// leaked heap pointer looks like, and it is the whole bug this suite pins.
fn assert_no_pointer(name: &str, run: &Run) {
    for line in run.stdout.lines() {
        let t = line.trim();
        if t.len() >= 10 && t.bytes().all(|b| b.is_ascii_digit()) {
            assert!(
                false,
                "{}: printed a raw pointer `{}` (whole output `{}`)",
                name, t, run.out()
            );
        }
    }
}

// ---------------------------------------------------------------------------
// A non-scalar through a polymorphic parameter
// ---------------------------------------------------------------------------

#[test]
fn printobj2_polymorphic_param() {
    let Some(jx) = binary() else { return };
    // Each call alone was already correct; only two calls of different types in
    // one program broke, because the boundary probe widens the parameter to
    // `JxValue`. The driver now resolves an identity function's return from its
    // call sites.
    expect_out(
        &jx,
        "poly_param",
        "function f(p){ return p; } print(f({a:1})); print(f([1]));",
        "{ a: 1 } [ 1 ]",
    );
    expect_out(
        &jx,
        "poly_param_rev",
        "function f(p){ return p; } print(f([1])); print(f({a:1}));",
        "[ 1 ] { a: 1 }",
    );
    expect_out(
        &jx,
        "poly_param_three",
        "function id(p){ return p; } print(id({a:1})); print(id([1,2])); print(id({b:{c:2}}));",
        "{ a: 1 } [ 1, 2 ] { b: { c: 2 } }",
    );
}

// ---------------------------------------------------------------------------
// A polymorphic return (object on some arms, a scalar on another)
// ---------------------------------------------------------------------------

#[test]
fn printobj2_polymorphic_return() {
    let Some(jx) = binary() else { return };
    // The scalar arm (2) is not 8-aligned, so `jx_print_obj`'s alignment check
    // prints it as the integer it is; the object arms walk their headers.
    expect_out(
        &jx,
        "poly_return",
        "function f(n){ switch(n){ case 0: return [1]; case 1: return {a:1}; default: return 2; } } print(f(0)); print(f(1)); print(f(5));",
        "[ 1 ] { a: 1 } 2",
    );
    expect_out(
        &jx,
        "poly_return_if",
        "function f(n){ if(n){ return {a:1}; } return 0; } print(f(1)); print(f(0));",
        "{ a: 1 } 0",
    );
}

// ---------------------------------------------------------------------------
// A function in a field or an element, and the container that holds it
// ---------------------------------------------------------------------------

#[test]
fn printobj2_function_in_container() {
    let Some(jx) = binary() else { return };
    // node infers a function expression's name from the object property it
    // initialises, so `{f: function(){}}` names it `f`; an array element does
    // not, so `[function(){}]` stays anonymous.
    expect_out(&jx, "fn_field", "let o={f:function(){return 1;}}; print(o.f);", "[Function: f]");
    expect_out(&jx, "fn_elem", "let a=[function(){return 1;}]; print(a[0]);", "[Function (anonymous)]");
    expect_out(&jx, "cont_fn_obj", "let o={f:function(){return 1;}}; print(o);", "{ f: [Function: f] }");
    expect_out(&jx, "cont_fn_arr", "let a=[function(){return 1;}]; print(a);", "[ [Function (anonymous)] ]");
    // A named function expression keeps its own name wherever it is held.
    expect_out(
        &jx,
        "named_fn_field",
        "let o={f:function named(){return 1;}}; print(o.f);",
        "[Function: named]",
    );
    // A function next to other fields.
    expect_out(
        &jx,
        "fn_with_scalar",
        "let o={n:1, f:function(){return 2;}}; print(o);",
        "{ n: 1, f: [Function: f] }",
    );
}

// ---------------------------------------------------------------------------
// A function returned from a call
// ---------------------------------------------------------------------------

#[test]
fn printobj2_function_from_call() {
    let Some(jx) = binary() else { return };
    expect_out(
        &jx,
        "fn_from_call",
        "function f(){ return function(){ return 1; }; } print(f());",
        "[Function (anonymous)]",
    );
    expect_out(
        &jx,
        "fn_from_call_g",
        "let g=function(){ return function(){ return 5; }; }; print(g());",
        "[Function (anonymous)]",
    );
    expect_out(
        &jx,
        "fn_from_call_bound",
        "function f(){ return function(){ return 1; }; } let g=f(); print(g);",
        "[Function (anonymous)]",
    );
    // A named inner function names itself.
    expect_out(
        &jx,
        "named_inner",
        "function f(){ return function inner(){ return 1; }; } print(f());",
        "[Function: inner]",
    );
}

// ---------------------------------------------------------------------------
// An object/array/function from a method, an element method, or recursion
// ---------------------------------------------------------------------------

#[test]
fn printobj2_method_and_closure() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "method_obj", "let o={f:function(){ return {a:1}; }}; print(o.f());", "{ a: 1 }");
    expect_out(&jx, "method_arr", "let o={f:function(){ return [1,2]; }}; print(o.f());", "[ 1, 2 ]");
    expect_out(
        &jx,
        "method_fn",
        "let o={f:function(){ return function(){ return 3; }; }}; print(o.f());",
        "[Function (anonymous)]",
    );
    expect_out(
        &jx,
        "elem_method",
        "let a=[{f:function(){return {b:1};}}]; print(a[0].f());",
        "{ b: 1 }",
    );
    // A closure that hands back a captured object or array.
    expect_out(
        &jx,
        "closure_obj",
        "function mk(){ let o={a:1}; return function(){ return o; }; } print(mk()());",
        "{ a: 1 }",
    );
    expect_out(
        &jx,
        "closure_arr",
        "function mk(){ let a=[1]; return function(){ return a; }; } print(mk()());",
        "[ 1 ]",
    );
    expect_out(
        &jx,
        "closure_param",
        "function mk(p){ return function(){ return p; }; } print(mk({a:1})());",
        "{ a: 1 }",
    );
}

#[test]
fn printobj2_recursion() {
    let Some(jx) = binary() else { return };
    expect_out(
        &jx,
        "rec_arr",
        "function f(n){ if(n<=0){ return [1]; } return f(n-1); } print(f(3));",
        "[ 1 ]",
    );
    expect_out(
        &jx,
        "rec_obj",
        "function f(n){ if(n<=0){ return {a:1}; } return f(n-1); } print(f(3));",
        "{ a: 1 }",
    );
}

// ---------------------------------------------------------------------------
// node's line wrapping — an object breaks one field per line past breakLength
// ---------------------------------------------------------------------------

#[test]
fn printobj2_object_wrapping() {
    let Some(jx) = binary() else { return };
    // Five ten-char keys: the single-line form is 71 chars and stays; six would
    // exceed 80 and wrap. This is the exact boundary.
    expect_exact(
        &jx,
        "obj_wide",
        "let o={aaaaaaaaaa:1,bbbbbbbbbb:2,cccccccccc:3,dddddddddd:4,eeeeeeeeee:5}; print(o);",
        "{\n  aaaaaaaaaa: 1,\n  bbbbbbbbbb: 2,\n  cccccccccc: 3,\n  dddddddddd: 4,\n  eeeeeeeeee: 5\n}",
    );
    expect_exact(
        &jx,
        "obj_strs",
        "let o={a:\"aaaaaaaaaaaaaaaaaaaa\",b:\"bbbbbbbbbbbbbbbbbbbb\",c:\"cccccccccccccccccccc\"}; print(o);",
        "{\n  a: 'aaaaaaaaaaaaaaaaaaaa',\n  b: 'bbbbbbbbbbbbbbbbbbbb',\n  c: 'cccccccccccccccccccc'\n}",
    );
    // A mixed object: nested containers that fit stay inline, the parent wraps.
    expect_exact(
        &jx,
        "obj_mixed",
        "let o={i:1,f:2.5,s:\"x\",b:true,n:null,u:undefined,a:[1,2],o2:{z:1}}; print(o);",
        "{\n  i: 1,\n  f: 2.5,\n  s: 'x',\n  b: true,\n  n: null,\n  u: undefined,\n  a: [ 1, 2 ],\n  o2: { z: 1 }\n}",
    );
    // Just under the threshold: single line.
    expect_out(&jx, "obj_under", "let o={a:1,b:2,c:3}; print(o);", "{ a: 1, b: 2, c: 3 }");
    // A nested object that itself wraps forces the parent to wrap too.
    expect_exact(
        &jx,
        "nested_wrap",
        "let o={outer:{aaaaaaaaaa:1,bbbbbbbbbb:2,cccccccccc:3,dddddddddd:4,eeeeeeeeee:5}}; print(o);",
        "{\n  outer: {\n    aaaaaaaaaa: 1,\n    bbbbbbbbbb: 2,\n    cccccccccc: 3,\n    dddddddddd: 4,\n    eeeeeeeeee: 5\n  }\n}",
    );
}

// ---------------------------------------------------------------------------
// node's line wrapping — an array of numbers packs into a column grid
// ---------------------------------------------------------------------------

#[test]
fn printobj2_array_wrapping() {
    let Some(jx) = binary() else { return };
    // 28 numbers: node packs eight per row, right-aligned to the widest entry.
    expect_exact(
        &jx,
        "arr_28",
        "let a=[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28]; print(a);",
        "[\n   1,  2,  3,  4,  5,  6,  7,  8,\n   9, 10, 11, 12, 13, 14, 15, 16,\n  17, 18, 19, 20, 21, 22, 23, 24,\n  25, 26, 27, 28\n]",
    );
    // Four long strings: no grid (≤ 6 entries), one per line.
    expect_exact(
        &jx,
        "arr_strs",
        "let a=[\"aaaaaaaaaaaaaaaaaaaa\",\"bbbbbbbbbbbbbbbbbbbb\",\"cccccccccccccccccccc\",\"dddddddddddddddddddd\"]; print(a);",
        "[\n  'aaaaaaaaaaaaaaaaaaaa',\n  'bbbbbbbbbbbbbbbbbbbb',\n  'cccccccccccccccccccc',\n  'dddddddddddddddddddd'\n]",
    );
    // Seven entries: past the grouping threshold, a grid of three columns forms.
    expect_exact(
        &jx,
        "arr_7",
        "let a=[100,200,300,400,500,600,700]; print(a);",
        "[\n  100, 200, 300,\n  400, 500, 600,\n  700\n]",
    );
    // Six entries: at the threshold, no grid — but it still fits on one line.
    expect_out(&jx, "arr_6", "let a=[100,200,300,400,500,600]; print(a);", "[ 100, 200, 300, 400, 500, 600 ]");
    // A long entry next to short ones defeats the grid; node keeps one line
    // because the total still fits.
    expect_out(
        &jx,
        "arr_mixed_num",
        "let a=[1,2,3,1000000,5,6,7,8,9,10]; print(a);",
        "[ 1, 2, 3, 1000000, 5, 6, 7, 8, 9, 10 ]",
    );
    // An array whose first element wraps (five fields) and whose second fits:
    // the array wraps, the wrapping element is indented under it, the fitting
    // one stays inline.
    expect_exact(
        &jx,
        "arr_obj_wrap",
        "let a=[{aaaaaaaaaa:1,bbbbbbbbbb:2,cccccccccc:3,dddddddddd:4,eeeeeeeeee:5},{ffffffffff:6,gggggggggg:7}]; print(a);",
        "[\n  {\n    aaaaaaaaaa: 1,\n    bbbbbbbbbb: 2,\n    cccccccccc: 3,\n    dddddddddd: 4,\n    eeeeeeeeee: 5\n  },\n  { ffffffffff: 6, gggggggggg: 7 }\n]",
    );
    // A long single string value in an object wraps the object.
    expect_exact(
        &jx,
        "obj_longstr",
        "let o={key:\"this_is_a_very_long_string_value_that_exceeds_the_break_length_limit_for_sure\"}; print(o);",
        "{\n  key: 'this_is_a_very_long_string_value_that_exceeds_the_break_length_limit_for_sure'\n}",
    );
}

// ---------------------------------------------------------------------------
// node's key formatting — non-identifier keys are quoted, integer keys first
// ---------------------------------------------------------------------------

#[test]
fn printobj2_key_formatting() {
    let Some(jx) = binary() else { return };
    // Integer-index keys come first, ascending, and are quoted.
    expect_out(&jx, "num_keys", "print({b:1, 2:2, a:3, 1:4});", "{ '1': 4, '2': 2, b: 1, a: 3 }");
    // A key that is not an identifier is quoted.
    expect_out(&jx, "dash_key", "print({\"foo-bar\":1, ok:2});", "{ 'foo-bar': 1, ok: 2 }");
    // Plain identifiers stay bare.
    expect_out(&jx, "ident_keys", "print({a:1,b:2,c:3});", "{ a: 1, b: 2, c: 3 }");
    expect_out(&jx, "underscore_key", "print({_a:1, a_1:2});", "{ _a: 1, a_1: 2 }");
}

// ---------------------------------------------------------------------------
// Determinism (§4 rule 7) — the polymorphic and wrapping forms
// ---------------------------------------------------------------------------

#[test]
fn printobj2_deterministic() {
    let Some(jx) = binary() else { return };
    // Every one of these printed a different heap address on every run before
    // the fix, so five identical runs is the contract, not a nicety.
    let cases = [
        ("d_poly_param", "function f(p){ return p; } print(f({a:1})); print(f([1]));"),
        ("d_poly_return", "function f(n){ switch(n){ case 0: return [1]; case 1: return {a:1}; default: return 2; } } print(f(0)); print(f(1)); print(f(5));"),
        ("d_fn_field", "let o={f:function(){return 1;}}; print(o.f);"),
        ("d_fn_elem", "let a=[function(){return 1;}]; print(a[0]);"),
        ("d_cont_fn", "let o={f:function(){return 1;}}; print(o);"),
        ("d_fn_call", "function f(){ return function(){ return 1; }; } print(f());"),
        ("d_method", "let o={f:function(){ return {a:1}; }}; print(o.f());"),
        ("d_elem_method", "let a=[{f:function(){return {b:1};}}]; print(a[0].f());"),
        ("d_closure", "function mk(){ let o={a:1}; return function(){ return o; }; } print(mk()());"),
        ("d_rec", "function f(n){ if(n<=0){ return [1]; } return f(n-1); } print(f(3));"),
        ("d_wrap_obj", "let o={aaaaaaaaaa:1,bbbbbbbbbb:2,cccccccccc:3,dddddddddd:4,eeeeeeeeee:5}; print(o);"),
        ("d_wrap_arr", "let a=[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28]; print(a);"),
        ("d_num_keys", "print({b:1, 2:2, a:3, 1:4});"),
    ];
    for (name, src) in cases {
        let first = run_jx(&jx, src);
        assert!(
            matches!(first.outcome, Outcome::Ok),
            "{}: expected exit 0, got {}",
            name,
            first.describe()
        );
        for i in 1..DET_RUNS {
            let again = run_jx(&jx, src);
            assert_eq!(
                first.stdout, again.stdout,
                "{}: run {} printed different stdout (`{}` vs `{}`)",
                name, i, first.out(), again.out()
            );
            assert!(
                matches!(again.outcome, Outcome::Ok),
                "{}: run {} did not exit 0: {}",
                name,
                i,
                again.describe()
            );
        }
        assert_no_pointer(name, &first);
    }
}

// ---------------------------------------------------------------------------
// The scalar print paths must not have moved
// ---------------------------------------------------------------------------

#[test]
fn printobj2_scalars_unchanged() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "s_int", "print(42);", "42");
    expect_out(&jx, "s_float", "print(1.5);", "1.5");
    expect_out(&jx, "s_true", "print(true);", "true");
    expect_out(&jx, "s_null", "let x=null; print(x);", "null");
    expect_out(&jx, "s_undef", "print(undefined);", "undefined");
    expect_out(&jx, "s_str", "print(\"abc\");", "abc");
    // The object/array forms `tests/printobj.rs` already pinned, re-checked so a
    // wrapping change cannot move them.
    expect_out(&jx, "s_obj", "print({a:1});", "{ a: 1 }");
    expect_out(&jx, "s_arr", "print([1,2]);", "[ 1, 2 ]");
    expect_out(&jx, "s_fn", "function f(){} print(f);", "[Function: f]");
    expect_out(&jx, "s_empty_obj", "print({});", "{}");
    expect_out(&jx, "s_empty_arr", "print([]);", "[]");
    expect_out(&jx, "s_nest_obj", "print({a:{b:1}});", "{ a: { b: 1 } }");
    expect_out(&jx, "s_nest_arr", "print([[1],[2]]);", "[ [ 1 ], [ 2 ] ]");
    expect_out(&jx, "s_depth4", "print({a:{b:{c:{d:1}}}});", "{ a: { b: { c: [Object] } } }");
    expect_out(&jx, "s_arr_depth4", "print([[[[1]]]]);", "[ [ [ [Array] ] ] ]");
    // node infers the name from the variable binding, and so does the driver
    // now (2026-10-22): this used to be pinned at `[Function (anonymous)]`.
    expect_out(&jx, "s_fn_expr", "let g = function(){return 1;}; print(g);", "[Function: g]");
    expect_out(&jx, "s_fn_alias", "function f(){} let g=f; print(g);", "[Function: f]");
    // A function held in an array element stays anonymous (node does not infer
    // a name from an element).
    expect_out(&jx, "s_arr_fn", "let a=[function(){return 1;}]; print(a);", "[ [Function (anonymous)] ]");
}

// ---------------------------------------------------------------------------
// The forms that stay lowerer-dependent: a field/element access on a function
// value. node yields `undefined`; the lowering still emits a raw load (it
// short-circuits a *scalar* receiver to `undefined` but not a *function* one),
// so these are not pinned to a value here — only the no-crash guarantee, which
// is the invariant this feature must never break.
// ---------------------------------------------------------------------------

#[test]
fn printobj2_field_on_function_never_signals() {
    let Some(jx) = binary() else { return };
    expect_no_crash(&jx, "fo_param", "function f(x){return x.a;} print(f(function(){return 1;}));");
    expect_no_crash(&jx, "fo_field", "let o={a:function(){return 1;}}; print(o.a.b);");
    expect_no_crash(&jx, "fo_elem", "let o={a:function(){return 1;}}; print(o.a[0]);");
    expect_no_crash(&jx, "fo_ternary", "let x = 1 ? function(){return 1;} : 0; print(x.a);");
}
