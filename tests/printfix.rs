//! Regression suite for the driver-side PRINT/RENDERING residue fixes
//! (`src/bin/jx.rs`), pinned against node v22.23.3.
//!
//! Three residues were fixed in the driver (the print builtins live in the
//! backend, which this suite's fixes do not touch):
//!
//!   * **Bug 1 — a bool/`null`/`undefined` captured from a GLOBAL through a
//!     function printed the integer sentinel.** `let g=true; function
//!     f(){return g;} print(f());` printed `1` where node prints `true`. The
//!     lowerer types a global's slot `JxValue` (its `slot_type` collapses
//!     Bool/Null/Undefined), so the load a function reads carries no scalar
//!     type and neither the backend nor the driver's Bool/Null rewrite could
//!     classify it. The driver now traces what was *stored* into the global
//!     slot (`global_store_kind`) and extends the rewrite to `undefined`.
//!
//!   * **Bug 2 — a function expression or arrow bound to a variable printed
//!     `[Function (anonymous)]`.** node infers the name from the binding
//!     (`let g = function(){}` → `[Function: g]`). The driver now replays the
//!     lowerer's function-queue order over the AST (`inferred_var_names`) to
//!     recover that name; a *named* expression, an object field and a function
//!     passed as an argument are unaffected.
//!
//!   * **Bug 3 — unbounded recursion printed a spurious value to stdout before
//!     its clean trap.** `function f() { return f(); } print(f());` printed
//!     `1` then exited 1; node prints nothing and exits 1. **This one is NOT
//!     fixed here** — the correct fix is in the backend (see the Bug 3 test's
//!     comment), so it is pinned as a measured limitation.
//!
//! The binary is located via `CARGO_TARGET_DIR`; if it is absent every test
//! prints `SKIP` and returns, so `cargo test` never fails merely because the
//! binary was not built.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Wall-clock budget per program.
const TIMEOUT: Duration = Duration::from_secs(10);
/// Poll granularity while waiting for the child.
const POLL: Duration = Duration::from_millis(5);
/// Runs per program in the determinism check (§4 rule 7).
const DET_RUNS: usize = 5;

/// A per-invocation counter so two tests that happen to compile the *same*
/// source (a Bug-1 case and its determinism twin, say) never share a scratch
/// filename — cargo runs the tests in parallel threads of one process, so the
/// pid alone does not distinguish them.
static SCRATCH_COUNTER: AtomicU64 = AtomicU64::new(0);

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

/// Compile and run `src`, writing it to a scratch file in a UNIQUE temp dir
/// first (`jx_printfix`, so it never collides with another suite's scratch).
fn run_jx(jx: &Path, src: &str) -> Run {
    let dir = std::env::temp_dir().join("jx_printfix");
    let _ = std::fs::create_dir_all(&dir);
    let n = SCRATCH_COUNTER.fetch_add(1, Ordering::Relaxed);
    let path = dir.join(format!(
        "pf_{}_{}_{}.js",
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

/// No line of `run`'s stdout may be a bare long decimal integer. That is what a
/// leaked heap pointer looks like (§4 rule 7 forbids it).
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

/// Exit 0 printing exactly `want`, and never a bare pointer.
fn expect_obj(jx: &Path, name: &str, src: &str, want: &str) {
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

// ---------------------------------------------------------------------------
// Bug 1 — a bool/null/undefined captured from a GLOBAL through a function
// ---------------------------------------------------------------------------

#[test]
fn printfix_bug1_global_capture_direct() {
    let Some(jx) = binary() else { return };
    // node: true / null / undefined. Was: 1 / 0 / 1 (the integer sentinel).
    expect_out(&jx, "g_bool", "let g=true; function f(){return g;} print(f());", "true");
    expect_out(&jx, "g_null", "let g=null; function f(){return g;} print(f());", "null");
    expect_out(
        &jx,
        "g_undef",
        "let g=undefined; function f(){return g;} print(f());",
        "undefined",
    );
    // A false global, and a global read straight into `print` inside a function.
    expect_out(&jx, "g_false", "let g=false; function f(){return g;} print(f());", "false");
    expect_out(&jx, "g_print", "let g=true; function f(){ print(g); } f();", "true");
}

#[test]
fn printfix_bug1_global_capture_closure() {
    let Some(jx) = binary() else { return };
    // The same residue through a closure over a global: `outer` returns the
    // inner function's address directly (it captures only a global, so it needs
    // no env cell), and the inner reads the global. node: true / null /
    // undefined. Was: 1 / 0 / 1.
    expect_out(
        &jx,
        "cg_bool",
        "let g=true; function outer(){ return function(){ return g; }; } print(outer()());",
        "true",
    );
    expect_out(
        &jx,
        "cg_null",
        "let g=null; function outer(){ return function(){ return g; }; } print(outer()());",
        "null",
    );
    expect_out(
        &jx,
        "cg_undef",
        "let g=undefined; function outer(){ return function(){ return g; }; } print(outer()());",
        "undefined",
    );
}

#[test]
fn printfix_bug1_capture_regressions() {
    let Some(jx) = binary() else { return };
    // Closures over a LOCAL and a PARAMETER already printed node's answer
    // (their cell fields keep the scalar type); the global fix must not disturb
    // them.
    expect_out(
        &jx,
        "cl_bool",
        "function outer(){ let l=true; return function(){ return l; }; } print(outer()());",
        "true",
    );
    expect_out(
        &jx,
        "cl_null",
        "function outer(){ let l=null; return function(){ return l; }; } print(outer()());",
        "null",
    );
    expect_out(
        &jx,
        "cl_undef",
        "function outer(){ let l=undefined; return function(){ return l; }; } print(outer()());",
        "undefined",
    );
    expect_out(
        &jx,
        "cp_bool",
        "function outer(p){ return function(){ return p; }; } print(outer(true)());",
        "true",
    );
    expect_out(
        &jx,
        "cp_null",
        "function outer(p){ return function(){ return p; }; } print(outer(null)());",
        "null",
    );
    expect_out(
        &jx,
        "cp_undef",
        "function outer(p){ return function(){ return p; }; } print(outer(undefined)());",
        "undefined",
    );
    // The direct, field, array-element and call-result paths were already
    // fixed; pin them so the global fix cannot regress them.
    expect_out(&jx, "d_true", "print(true);", "true");
    expect_out(&jx, "d_null", "print(null);", "null");
    expect_out(&jx, "d_undef", "print(undefined);", "undefined");
    expect_out(&jx, "f_true", "let o={a:true}; print(o.a);", "true");
    expect_out(&jx, "f_null", "let o={a:null}; print(o.a);", "null");
    expect_out(&jx, "e_true", "let a=[true,false]; print(a[0]); print(a[1]);", "true false");
    expect_out(&jx, "c_true", "function f(){return true;} print(f());", "true");
    expect_out(&jx, "c_null", "function f(){return null;} print(f());", "null");
    expect_out(&jx, "c_undef", "function f(){return undefined;} print(f());", "undefined");
}

// ---------------------------------------------------------------------------
// Bug 2 — a function expression / arrow bound to a variable is named
// ---------------------------------------------------------------------------

#[test]
fn printfix_bug2_function_name_from_variable() {
    let Some(jx) = binary() else { return };
    // node infers the name from the binding. Was: [Function (anonymous)].
    expect_obj(&jx, "fn_expr", "let g = function(){}; print(g);", "[Function: g]");
    expect_obj(&jx, "fn_arrow", "let g = () => {}; print(g);", "[Function: g]");
    expect_obj(&jx, "fn_arrow_params", "let g = (x) => {}; print(g);", "[Function: g]");
    // A named expression keeps its own name (already worked).
    expect_obj(&jx, "fn_named", "let g = function named(){}; print(g);", "[Function: named]");
    // The name sticks to the function, not the alias.
    expect_obj(&jx, "fn_alias", "let g = function(){}; let h = g; print(h);", "[Function: g]");
    // Bound to a variable inside a function body.
    expect_obj(
        &jx,
        "fn_in_body",
        "function f(){ let g = function(){}; return g; } print(f());",
        "[Function: g]",
    );
    expect_obj(
        &jx,
        "fn_arrow_in_body",
        "function f(){ let g = () => {}; return g; } print(f());",
        "[Function: g]",
    );
    // Two anonymous functions keep their own names (the queue-order replay).
    expect_obj(
        &jx,
        "fn_two",
        "let a = function(){}; let b = function(){}; print(a); print(b);",
        "[Function: a] [Function: b]",
    );
}

#[test]
fn printfix_bug2_function_name_regressions() {
    let Some(jx) = binary() else { return };
    // A function passed as an argument, held in an array element, or reached
    // through a field is NOT named after a variable — it stays anonymous (or
    // takes the field name), exactly as node does.
    expect_obj(&jx, "fn_arg", "print(function(){});", "[Function (anonymous)]");
    expect_obj(&jx, "fn_elem", "let a=[function(){}]; print(a[0]);", "[Function (anonymous)]");
    expect_obj(&jx, "fn_field", "let o={f:function(){}}; print(o.f);", "[Function: f]");
    // A declaration (and its alias) is named after the declaration.
    expect_obj(&jx, "fn_decl", "function f(){} print(f);", "[Function: f]");
    expect_obj(&jx, "fn_decl_alias", "function f(){} let g=f; print(g);", "[Function: f]");
    // A closure returning a variable-bound function names it after the binding.
    expect_obj(
        &jx,
        "fn_closure_ret",
        "function outer(){ let l=function(){}; return function(){ return l; }; } print(outer()());",
        "[Function: l]",
    );
}

/// The Bool/Null/Undefined print rewrite splits its block and threads the
/// values a following statement still uses through a fresh continuation. A
/// threaded function must keep a *function* type there, or the backend's print
/// path renders its code address as a raw pointer. These pin that a function
/// printed *after* a rewritten scalar print is still named (and never leaks a
/// pointer), while a call after it still resolves.
#[test]
fn printfix_threading_after_scalar_print() {
    let Some(jx) = binary() else { return };
    expect_obj(&jx, "th_bool_then_fn", "print(true); function f(){} print(f);", "true [Function: f]");
    expect_obj(&jx, "th_null_then_fn", "print(null); function f(){} print(f);", "null [Function: f]");
    expect_obj(
        &jx,
        "th_cmp_then_fn",
        "let cb = function(x){ return x > 0; }; print(cb(5)); print(cb);",
        "true [Function: cb]",
    );
    expect_obj(
        &jx,
        "th_null_call_then_fn",
        "let x = null; function id(v){ return v; } print(id(x)); print(id);",
        "null [Function: id]",
    );
    // A call after the rewritten scalar print still resolves through the
    // defining op (the retyped parameter is not consulted there).
    expect_out(&jx, "th_bool_then_call", "print(true); function f(){return 7;} print(f());", "true 7");
    expect_out(&jx, "th_cmp_then_call", "print(1<2); function f(){return 7;} print(f());", "true 7");
}

// ---------------------------------------------------------------------------
// Bug 3 — unbounded recursion's spurious stdout (NOT fixed here; backend)
// ---------------------------------------------------------------------------

#[test]
fn printfix_bug3_unbounded_recursion() {
    let Some(jx) = binary() else { return };
    // node prints nothing and exits 1. jx prints a spurious `1` to stdout
    // first, then exits 1 with `runtime trap 1073741826 (a guard failed)`.
    //
    // ROOT CAUSE (backend, not editable here): the stack-overflow trap stub
    // (`emit_trap_stubs` in `src/backend/x86_64.rs`) records the trap id, sets
    // `rax = 1` (the undefined sentinel) and unwinds ONE frame via
    // `exit_function`. For `function f(){ return f(); }` that makes the whole
    // recursion unwind naturally — each `f` returns the sentinel — and `<main>`
    // then CONTINUES executing, so `print(f())` prints the sentinel `1` (and
    // any statement after it runs too: `print(f()); print("after")` prints
    // `1\nafter`). The clean fix is for the stack-overflow trap to abort the
    // whole computation (unwind every frame back to `main.call_i64()`), so no
    // code after the trap runs. A driver-side "discard stdout on trap" cannot
    // do this correctly: it would also discard the valid output of a program
    // that prints and then traps without printing the trapped value (e.g.
    // `print("a"); function f(){return f();} f();` correctly prints `a` today).
    //
    // The trap itself is correct and must stay a clean exit-1 with no signal,
    // so that half is pinned; the spurious stdout is pinned as measured.
    let run = run_jx(&jx, "function f() { return f(); } print(f());");
    assert!(
        matches!(run.outcome, Outcome::Err(1)),
        "b3: expected a clean exit 1 (no signal, no hang), got {}",
        run.describe()
    );
    assert_eq!(run.out(), "1", "b3: spurious stdout changed — see the comment");
    assert_no_pointer("b3", &run);
}

// ---------------------------------------------------------------------------
// Do-not-break regression pins (node-agreeing forms the fixes must preserve)
// ---------------------------------------------------------------------------

#[test]
fn printfix_regression_pins() {
    let Some(jx) = binary() else { return };
    // Object / array / function literals and node's util.inspect formatting.
    expect_obj(&jx, "r_obj", "print({a:1});", "{ a: 1 }");
    expect_obj(&jx, "r_arr", "print([1,2]);", "[ 1, 2 ]");
    expect_obj(&jx, "r_obj_empty", "print({});", "{}");
    expect_obj(&jx, "r_arr_empty", "print([]);", "[]");
    expect_obj(&jx, "r_fn_decl", "function f(){} print(f);", "[Function: f]");
    // Depth-2 cap.
    expect_obj(
        &jx,
        "r_depth",
        "print({a:{b:{c:{d:1}}}});",
        "{ a: { b: { c: [Object] } } }",
    );
    // Scalars and comparison results.
    expect_out(&jx, "r_scalars", "print(true); print(false); print(null); print(undefined);",
        "true false null undefined");
    expect_out(&jx, "r_cmp", "print(1<2); print(2===2); print(\"a\"===\"a\");", "true true true");
    // String rendering: raw at top level, single/double-quoted inside a container.
    expect_out(&jx, "r_str_top", "print(\"it's\");", "it's");
    expect_obj(&jx, "r_str_obj", "print({a:\"it's\"});", "{ a: \"it's\" }");
    expect_obj(&jx, "r_str_arr", "print([\"a\\\"b\"]);", "[ 'a\"b' ]");
    // V8 number formatting, including float -0.
    expect_out(&jx, "r_1e20", "print(1e20);", "100000000000000000000");
    expect_out(&jx, "r_float", "print(0.1+0.2);", "0.30000000000000004");
    expect_out(&jx, "r_neg_zero", "print(-0.0);", "-0");
    // Object/array/function print from every source form.
    expect_obj(&jx, "r_field", "let o={a:{b:1}}; print(o.a);", "{ b: 1 }");
    expect_obj(&jx, "r_elem", "let a=[{b:1}]; print(a[0]);", "{ b: 1 }");
    expect_obj(&jx, "r_computed", "let o={a:{b:1}}; print(o[\"a\"]);", "{ b: 1 }");
    expect_obj(&jx, "r_call", "function mk(){return {a:1};} print(mk());", "{ a: 1 }");
    expect_obj(&jx, "r_ternary", "let c=1; print(c ? {a:1} : {b:2});", "{ a: 1 }");
    expect_obj(&jx, "r_or", "print({a:1} || 7);", "{ a: 1 }");
    expect_obj(&jx, "r_param", "function p(x){print(x);} p({a:1});", "{ a: 1 }");
    expect_obj(&jx, "r_global", "let o={a:1}; function f(){ print(o); } f();", "{ a: 1 }");
    expect_obj(
        &jx,
        "r_shared_shape",
        "let o1={a:1}; let o2={a:\"s\"}; print(o1); print(o2);",
        "{ a: 1 } { a: 's' }",
    );
    // A value returned by an inner closure (every kind) prints node's answer.
    expect_obj(
        &jx,
        "r_cl_obj",
        "function outer(){ let l={a:1}; return function(){ return l; }; } print(outer()());",
        "{ a: 1 }",
    );
    expect_obj(
        &jx,
        "r_cl_arr",
        "function outer(){ let l=[1,2]; return function(){ return l; }; } print(outer()());",
        "[ 1, 2 ]",
    );
    expect_obj(
        &jx,
        "r_cl_fn",
        "function outer(){ let l=function(){}; return function(){ return l; }; } print(outer()());",
        "[Function: l]",
    );
}

// ---------------------------------------------------------------------------
// Determinism (§4 rule 7): five consecutive runs, byte-identical stdout
// ---------------------------------------------------------------------------

#[test]
fn printfix_deterministic() {
    let Some(jx) = binary() else { return };
    let cases = [
        // Bug 1 — global capture.
        ("d_g_bool", "let g=true; function f(){return g;} print(f());"),
        ("d_g_undef", "let g=undefined; function f(){return g;} print(f());"),
        (
            "d_cg_bool",
            "let g=true; function outer(){ return function(){ return g; }; } print(outer()());",
        ),
        // Bug 2 — function name from a variable.
        ("d_fn_expr", "let g = function(){}; print(g);"),
        ("d_fn_arrow", "let g = () => {}; print(g);"),
        ("d_fn_two", "let a = function(){}; let b = function(){}; print(a); print(b);"),
        // Do-not-break forms.
        ("d_obj", "print({a:1});"),
        ("d_fn_decl", "function f(){} print(f);"),
        ("d_cl_obj",
            "function outer(){ let l={a:1}; return function(){ return l; }; } print(outer()());"),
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
            assert_eq!(
                stable_stderr(&first), stable_stderr(&again),
                "{}: run {} printed different stderr",
                name, i
            );
            assert!(
                matches!(again.outcome, Outcome::Ok),
                "{}: run {} did not exit 0: {}",
                name, i, again.describe()
            );
        }
        assert_no_pointer(name, &first);
    }
}

/// stderr with every `DBG ` line dropped — a concurrent agent's in-flight edit
/// can emit one with a non-deterministic `HashMap` order, and that line is not
/// this feature's.
fn stable_stderr(run: &Run) -> String {
    run.stderr
        .lines()
        .filter(|l| !l.trim_start().starts_with("DBG "))
        .collect::<Vec<_>>()
        .join("\n")
}

// ---------------------------------------------------------------------------
// Nothing may crash or hang — the whole corpus, including Bug 3's trap
// ---------------------------------------------------------------------------

#[test]
fn printfix_never_signals_or_hangs() {
    let Some(jx) = binary() else { return };
    // Bug 1.
    expect_no_crash(&jx, "n_g_bool", "let g=true; function f(){return g;} print(f());");
    expect_no_crash(&jx, "n_g_null", "let g=null; function f(){return g;} print(f());");
    expect_no_crash(&jx, "n_g_undef", "let g=undefined; function f(){return g;} print(f());");
    expect_no_crash(
        &jx,
        "n_cg_bool",
        "let g=true; function outer(){ return function(){ return g; }; } print(outer()());",
    );
    // Bug 2.
    expect_no_crash(&jx, "n_fn_expr", "let g = function(){}; print(g);");
    expect_no_crash(&jx, "n_fn_arrow", "let g = () => {}; print(g);");
    expect_no_crash(&jx, "n_fn_two", "let a = function(){}; let b = function(){}; print(a); print(b);");
    // A function printed after a rewritten scalar print (the threading path).
    expect_no_crash(&jx, "n_th_bool_fn", "print(true); function f(){} print(f);");
    // Bug 3 — the trap must stay a clean exit-1 with no signal and no hang.
    expect_no_crash(&jx, "n_rec", "function f() { return f(); } print(f());");
    expect_no_crash(&jx, "n_rec_bounded", "function f(n){ return f(n+1); } print(f(0));");
    // Do-not-break forms next to the fixes.
    expect_no_crash(&jx, "n_obj", "print({a:1});");
    expect_no_crash(&jx, "n_fn_decl", "function f(){} print(f);");
    expect_no_crash(&jx, "n_cl_obj",
        "function outer(){ let l={a:1}; return function(){ return l; }; } print(outer()());");
}
