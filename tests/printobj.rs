//! Regression suite for object, array and function `print` (AGENTS.md §7.3 item
//! 29, the last family of raw-pointer leaks).
//!
//! The lowering routes a `print` whose argument is an object, an array or a
//! function through `Op::Print`, whose host side rendered the raw register as an
//! integer — so `print({a:1})` printed a heap address. That was both wrong and
//! *non-deterministic*: the address moved on every run, which §4 rule 7 forbids.
//! The backend now recognises those arguments and calls `jx_print_obj` /
//! `jx_print_func`, which walk the object's header and render it exactly the way
//! node's `console.log` does.
//!
//! Every expected string below was taken from node v22.23.3 running the
//! identical source. The formatting rules matched are:
//!
//!   * a non-empty object renders as `{ name: value, ... }` and a non-empty
//!     array as `[ value, ... ]` — one space inside each brace/bracket, `, `
//!     between entries, none after the last;
//!   * an empty object is `{}` and an empty array is `[]` (no inner spaces);
//!   * strings are single-quoted, switching to double quotes when the text
//!     contains a `'` and no `"`, with `\\`, the quote character and `\n`/`\r`/
//!     `\t` escaped;
//!   * numbers use V8's `Number.prototype.toString` (`1.5`, `1e+21`, `0.1`);
//!   * `null`, `undefined`, `true`, `false` render as their literals;
//!   * node's `util.inspect` depth cap of 2 applies: the top-level value plus
//!     two levels of nesting are rendered and anything deeper collapses to
//!     `[Object]` / `[Array]`;
//!   * a function renders as `[Function: name]`, or `[Function (anonymous)]`
//!     for one node cannot name.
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
///
/// The name carries a per-call counter as well as the source hash. The hash
/// alone is not enough: `cargo test` runs this binary's test functions on
/// parallel threads, and two cases whose *source* is the same (`obj_one` in
/// `printobj_object_literals` and `d_obj` in `printobj_deterministic` both run
/// `print({a:1});`) would hash to the same path. One thread's `remove_file`
/// then deleted the file out from under the other's child, which surfaced as
/// `cannot read ... No such file or directory`, an empty stdout, or — when the
/// write was truncated mid-flight — a partial program. The counter makes every
/// call in the process own its file, so no two threads can ever collide.
fn run_jx(jx: &Path, src: &str) -> Run {
    let dir = std::env::temp_dir().join("jx_printobj");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!(
        "po_{}_{}_{}.js",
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
// Object literals — node's `{ name: value, ... }` with one space inside
// ---------------------------------------------------------------------------

#[test]
fn printobj_object_literals() {
    let Some(jx) = binary() else { return };
    expect_obj(&jx, "obj_one", "print({a:1});", "{ a: 1 }");
    expect_obj(&jx, "obj_two", "print({a:1,b:2});", "{ a: 1, b: 2 }");
    expect_obj(&jx, "obj_three", "print({a:1,b:2,c:3});", "{ a: 1, b: 2, c: 3 }");
    expect_obj(&jx, "obj_empty", "print({});", "{}");
    // Every field type the lowering can prove.
    expect_obj(&jx, "obj_str", "print({a:\"s\"});", "{ a: 's' }");
    expect_obj(&jx, "obj_null", "print({a:null});", "{ a: null }");
    expect_obj(&jx, "obj_true", "print({a:true});", "{ a: true }");
    expect_obj(&jx, "obj_false", "print({a:false});", "{ a: false }");
    expect_obj(&jx, "obj_float", "print({a:1.5});", "{ a: 1.5 }");
    expect_obj(&jx, "obj_undef", "print({a:undefined});", "{ a: undefined }");
    expect_obj(&jx, "obj_mixed", "print({a:1,b:\"s\",c:null,d:true,e:1.5});",
        "{ a: 1, b: 's', c: null, d: true, e: 1.5 }");
    // V8 number formatting, not Rust's.
    expect_obj(&jx, "obj_small", "print({a:0.1});", "{ a: 0.1 }");
    expect_obj(&jx, "obj_exp", "print({a:1e21});", "{ a: 1e+21 }");
    // String quoting: single quotes, but double when the text has a `'`.
    expect_obj(&jx, "obj_quote", "print({a:\"it's\"});", "{ a: \"it's\" }");
    expect_obj(&jx, "obj_dquote", "print({a:\"a\\\"b\"});", "{ a: 'a\"b' }");
    expect_obj(&jx, "obj_escape", "print({a:\"a\\nb\"});", "{ a: 'a\\nb' }");
    // A field holding a container.
    expect_obj(&jx, "obj_arr_field", "print({a:[1,2]});", "{ a: [ 1, 2 ] }");
    expect_obj(&jx, "obj_empty_arr", "print({a:[]});", "{ a: [] }");
    expect_obj(&jx, "obj_obj_field", "print({a:{b:1}});", "{ a: { b: 1 } }");
}

#[test]
fn printobj_array_literals() {
    let Some(jx) = binary() else { return };
    expect_obj(&jx, "arr_empty", "print([]);", "[]");
    expect_obj(&jx, "arr_one", "print([1]);", "[ 1 ]");
    expect_obj(&jx, "arr_two", "print([1,2]);", "[ 1, 2 ]");
    expect_obj(&jx, "arr_three", "print([1,2,3]);", "[ 1, 2, 3 ]");
    expect_obj(&jx, "arr_str", "print([\"s\"]);", "[ 's' ]");
    expect_obj(&jx, "arr_null", "print([null]);", "[ null ]");
    expect_obj(&jx, "arr_undef", "print([undefined]);", "[ undefined ]");
    expect_obj(&jx, "arr_true", "print([true]);", "[ true ]");
    expect_obj(&jx, "arr_float", "print([1.5,2]);", "[ 1.5, 2 ]");
    expect_obj(&jx, "arr_mixed", "print([1,\"s\",null,true,1.5]);",
        "[ 1, 's', null, true, 1.5 ]");
    // A `PackedObject` array's elements: the element-kind word cannot tell a
    // string from an object, so the codes come from the literal's own stores.
    expect_obj(&jx, "arr_nested", "print([1,[2,3]]);", "[ 1, [ 2, 3 ] ]");
    expect_obj(&jx, "arr_of_arr", "print([[1],[2]]);", "[ [ 1 ], [ 2 ] ]");
    expect_obj(&jx, "arr_of_obj", "print([{}]);", "[ {} ]");
    expect_obj(&jx, "arr_of_strs", "print([[\"x\"],[\"y\"]]);", "[ [ 'x' ], [ 'y' ] ]");
    expect_obj(&jx, "arr_of_objs", "print([{b:1},{b:2}]);", "[ { b: 1 }, { b: 2 } ]");
    expect_obj(&jx, "arr_quote", "print([\"a\\\"b\"]);", "[ 'a\"b' ]");
    expect_obj(&jx, "arr_escape", "print([\"a\\nb\"]);", "[ 'a\\nb' ]");
}

// ---------------------------------------------------------------------------
// Nesting and node's depth cap of 2
// ---------------------------------------------------------------------------

#[test]
fn printobj_nesting_and_depth_cap() {
    let Some(jx) = binary() else { return };
    // Three levels of object render in full.
    expect_obj(&jx, "nest_obj3", "print({a:{b:{c:1}}});", "{ a: { b: { c: 1 } } }");
    // The fourth collapses, exactly as node's `util.inspect` does.
    expect_obj(&jx, "nest_obj4", "print({a:{b:{c:{d:1}}}});",
        "{ a: { b: { c: [Object] } } }");
    expect_obj(&jx, "nest_obj5", "print({a:{b:{c:{d:{e:1}}}}});",
        "{ a: { b: { c: [Object] } } }");
    // Arrays cap the same way: the fourth level down is already past the cap.
    expect_obj(&jx, "nest_arr3", "print([[[1]]]);", "[ [ [ 1 ] ] ]");
    expect_obj(&jx, "nest_arr4", "print([[[[1]]]]);", "[ [ [ [Array] ] ] ]");
    expect_obj(&jx, "nest_arr5", "print([[[[[1]]]]]);", "[ [ [ [Array] ] ] ]");
    // Mixed nesting: the cap counts every level, object or array alike.
    expect_obj(&jx, "nest_mixed", "print({a:[{b:[1]}]});", "{ a: [ { b: [Array] } ] }");
    expect_obj(&jx, "nest_mixed2", "print({a:{b:[1]}});", "{ a: { b: [ 1 ] } }");
    expect_obj(&jx, "nest_mixed3", "print([{b:[1]}]);", "[ { b: [ 1 ] } ]");
    expect_obj(&jx, "nest_mixed4", "print({a:[{b:{c:1}}]});", "{ a: [ { b: [Object] } ] }");
    // An object in an object in an array.
    expect_obj(&jx, "nest_arr_obj", "print([{a:{b:1}}]);", "[ { a: { b: 1 } } ]");
}

// ---------------------------------------------------------------------------
// Functions
// ---------------------------------------------------------------------------

#[test]
fn printobj_functions() {
    let Some(jx) = binary() else { return };
    expect_obj(&jx, "fn_decl", "function f(){} print(f);", "[Function: f]");
    expect_obj(&jx, "fn_anon_expr", "print(function(){});", "[Function (anonymous)]");
    expect_obj(&jx, "fn_alias", "function f(){} let g=f; print(g);", "[Function: f]");
    expect_obj(&jx, "fn_named_body", "function f(){ return 1; } print(f);", "[Function: f]");
    // node infers a function expression's name from the variable it is assigned
    // to (`[Function: g]`); the lowering names every expression `<anonymous>`
    // and does not, so jx prints node's anonymous form. Pinned as measured —
    // the leak is gone, only the inferred name is missing.
    // node infers the name from the variable binding, and so does the driver
    // now (2026-10-22): this used to be pinned at `[Function (anonymous)]`.
    expect_obj(&jx, "fn_expr_named", "let g = function(){return 1;}; print(g);",
        "[Function: g]");
}

// ---------------------------------------------------------------------------
// Every source form an object or array value can arrive from
// ---------------------------------------------------------------------------

#[test]
fn printobj_source_forms() {
    let Some(jx) = binary() else { return };
    // A variable bound to a literal.
    expect_obj(&jx, "src_var_obj", "let o={a:1}; print(o);", "{ a: 1 }");
    expect_obj(&jx, "src_var_arr", "let a=[1,2]; print(a);", "[ 1, 2 ]");
    // An object or array in a field.
    expect_obj(&jx, "src_field_obj", "let o={a:{b:1}}; print(o.a);", "{ b: 1 }");
    expect_obj(&jx, "src_field_arr", "let o={a:[1,2]}; print(o.a);", "[ 1, 2 ]");
    // An object or array in an array element.
    expect_obj(&jx, "src_elem_obj", "let a=[{b:1}]; print(a[0]);", "{ b: 1 }");
    expect_obj(&jx, "src_elem_arr", "let a=[[1,2]]; print(a[0]);", "[ 1, 2 ]");
    // A computed member access on an object.
    expect_obj(&jx, "src_computed", "let o={a:{b:1}}; print(o[\"a\"]);", "{ b: 1 }");
    // A call return.
    expect_obj(&jx, "src_call", "function mk(){return {a:1};} print(mk());", "{ a: 1 }");
    expect_obj(&jx, "src_call_arr", "function mk(){return [1,2];} print(mk());", "[ 1, 2 ]");
    // A ternary arm and a short-circuit arm.
    expect_obj(&jx, "src_ternary", "let c=1; print(c ? {a:1} : {b:2});", "{ a: 1 }");
    expect_obj(&jx, "src_or", "print({a:1} || 7);", "{ a: 1 }");
    // A parameter the boundary probe typed.
    expect_obj(&jx, "src_param", "function p(x){print(x);} p({a:1});", "{ a: 1 }");
    // A global read from inside a function.
    expect_obj(&jx, "src_global", "let o={a:1}; function f(){ print(o); } f();", "{ a: 1 }");
    // Two literals sharing one shape but holding different field types: the
    // rendering codes are per-allocation, so each prints its own.
    expect_obj(&jx, "src_shared_shape",
        "let o1={a:1}; let o2={a:\"s\"}; print(o1); print(o2);",
        "{ a: 1 } { a: 's' }");
    // A field store that widened the slot's representation.
    expect_obj(&jx, "src_widened", "let o={a:1}; o.a=2.5; print(o);", "{ a: 2.5 }");
}

// ---------------------------------------------------------------------------
// The scalar print paths must not have moved
// ---------------------------------------------------------------------------

#[test]
fn printobj_scalars_unchanged() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "s_int", "print(42);", "42");
    expect_out(&jx, "s_neg", "print(0-7);", "-7");
    expect_out(&jx, "s_float", "print(1.5);", "1.5");
    expect_out(&jx, "s_true", "print(true);", "true");
    expect_out(&jx, "s_false", "print(false);", "false");
    expect_out(&jx, "s_null", "let x=null; print(x);", "null");
    expect_out(&jx, "s_undef", "print(undefined);", "undefined");
    expect_out(&jx, "s_str", "print(\"hello\");", "hello");
    expect_out(&jx, "s_compound", "let x = 1; x += 2.5; print(x);", "3.5");
    expect_out(&jx, "s_compound_rev", "let x = 1.5; x += 2; print(x);", "3.5");
    expect_out(&jx, "s_frac_index", "let a=[10,20,30,40]; let i=2.5; print(a[i]);", "undefined");
    expect_out(&jx, "s_nested_str", "let a = [[\"x\"],[\"y\"]]; print(a[0][0]);", "x");
    expect_out(&jx, "s_obj_field", "let o = {a: true, b: 7}; print(o.a); print(o.b);", "true 7");
    expect_out(&jx, "s_arr_store", "let a = [1, 2.5, 3]; a[0] = 9; print(a[0]);", "9");
    expect_out(&jx, "s_arr_bool", "let a=[true,false]; print(a[0]); print(a[1]);", "true false");
    expect_out(&jx, "s_arr_null", "let a=[null]; print(a[0]);", "null");
    expect_out(&jx, "s_arr_str", "let a=[\"x\",\"y\"]; a[0]=9; print(a[0]);", "9");
    expect_out(&jx, "s_oob", "let a=[[1,2]]; print(a[0][5]);", "undefined");
    expect_out(&jx, "s_nested_objs",
        "let m = [[{v:1},{v:2}],[{v:3},{v:4}]]; let s = 0; for (let i = 0; i < 2; i = i + 1) { for (let j = 0; j < 2; j = j + 1) { s = s + m[i][j].v; } } print(s);",
        "10");
    expect_out(&jx, "s_call_float", "let f = function(x){ return x * 1.5; }; print(f(2));", "3");
    expect_out(&jx, "s_field_float", "let o = {a: 1.5}; print(o[\"a\"]);", "1.5");
    expect_out(&jx, "s_forof", "let a=[\"x\",\"y\"]; for (const v of a) { print(v); }", "x y");
    expect_out(&jx, "s_postfix", "let x=5; print(x++); print(x);", "5 6");
    expect_out(&jx, "s_math", "print(Math.abs(-5));", "5");
    expect_out(&jx, "s_undef_arith", "let x=undefined; print(x+1);", "NaN");
    // The kernel checksums, so an object-print change cannot move them.
    expect_out(&jx, "k_fib", &bench_src("fib.js"), "832040");
    expect_out(&jx, "k_mandelbrot", &bench_src("mandelbrot.js"), "97350000");
    expect_out(&jx, "k_spectral", &bench_src("spectral.js"), "0");
    expect_out(&jx, "k_fannkuch", &bench_src("fannkuch.js"), "-29539");
}

/// The source of a benchmark kernel, or a stub that prints nothing when `bench/`
/// is not present (the suite must still pass outside a full checkout).
fn bench_src(name: &str) -> String {
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Ok(m) = std::env::var("CARGO_MANIFEST_DIR") {
        dirs.push(PathBuf::from(m).join("bench").join("jx"));
    }
    dirs.push(PathBuf::from("bench/jx"));
    for d in &dirs {
        let p = d.join(name);
        if let Ok(s) = std::fs::read_to_string(&p) {
            return s;
        }
    }
    "print(0);".to_string()
}

// ---------------------------------------------------------------------------
// Determinism (§4 rule 7) — the bug this suite pins was non-deterministic
// ---------------------------------------------------------------------------

#[test]
fn printobj_deterministic() {
    let Some(jx) = binary() else { return };
    // Every one of these printed a different heap address on every run before
    // the fix, so five identical runs is the contract, not a nicety.
    let cases = [
        ("d_obj", "print({a:1});"),
        ("d_obj_many", "print({a:1,b:\"s\",c:null,d:true,e:1.5});"),
        ("d_arr", "print([1,2]);"),
        ("d_arr_obj", "print([{b:1},{b:2}]);"),
        ("d_nested", "print({a:{b:{c:1}}});"),
        ("d_nested_arr", "print([[[[[1]]]]]);"),
        ("d_fn", "function f(){} print(f);"),
        ("d_field", "let o={a:{b:1}}; print(o.a);"),
        ("d_elem", "let a=[{b:1}]; print(a[0]);"),
        ("d_call", "function mk(){return {a:1};} print(mk());"),
        ("d_global", "let o={a:1}; function f(){ print(o); } f();"),
        ("d_ternary", "let c=1; print(c ? {a:1} : {b:2});"),
        ("d_shared", "let o1={a:1}; let o2={a:\"s\"}; print(o1); print(o2);"),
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
            // stderr is compared with the driver's own `DBG ` debug lines
            // dropped: a concurrent agent's in-flight edit to the lowerer
            // emits one of those with a non-deterministic `HashMap` order, and
            // that line is theirs, not this feature's.
            assert_eq!(
                stable_stderr(&first), stable_stderr(&again),
                "{}: run {} printed different stderr",
                name, i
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

/// stderr with every `DBG ` line dropped — see the determinism test.
fn stable_stderr(run: &Run) -> String {
    run.stderr
        .lines()
        .filter(|l| !l.trim_start().starts_with("DBG "))
        .collect::<Vec<_>>()
        .join("\n")
}

// ---------------------------------------------------------------------------
// Nothing may crash or hang — including the forms that stay raw pointers
// ---------------------------------------------------------------------------

#[test]
fn printobj_never_signals_or_hangs() {
    let Some(jx) = binary() else { return };
    // An out-of-bounds element read reaches the print as `undefined` (the
    // sentinel 1), which is not a heap pointer: it must print as the integer it
    // is rather than dereference it.
    expect_no_crash(&jx, "oob_obj_elem", "let a=[{b:1}]; print(a[5]);");
    expect_no_crash(&jx, "oob_arr_elem", "let a=[[1,2]]; print(a[5]);");
    expect_no_crash(&jx, "oob_var_idx", "let a=[{b:1}]; let i=5; print(a[i]);");
    // A self-referential object is not constructible in this subset (`o.self=o`
    // is rejected: the shape declares no such field), and the depth cap stops
    // any recursion anyway — but neither may hang.
    expect_no_crash(&jx, "self_ref", "let o={}; o.self=o; print(o);");
    expect_no_crash(&jx, "deep_nest", "print({a:{b:{c:{d:{e:{f:1}}}}}});");
    // The documented clean rejections next to this feature.
    expect_err(&jx, "unbounded_recursion", "function f(n){ return f(n+1); } print(f(0));");
    expect_err(&jx, "oob_length", "let a=[[1,2]]; print(a[5].length);");
}
