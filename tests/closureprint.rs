//! Pins `print`'s rendering of a value a *closure* returns (§7.3 item 44).
//!
//! A value returned by an inner closure used to print through the wrong path:
//! a bool/`null`/`undefined` printed the integer sentinel and an
//! object/array/function printed a raw, run-varying heap pointer — a §4 rule-7
//! nondeterminism. The value itself was always correct (arithmetic, field and
//! element access on it worked); only `print` diverged. The fix resolves a
//! closure call's callee through the cell the factory returned, so the return
//! table and the Bool/Null rewrite see it exactly as a plain call.
//!
//! Every expected value below was taken from node v22.23.3 on the identical
//! source. The suite drives the real `jx` binary (located via
//! `CARGO_TARGET_DIR`) with a 10 s budget per program; if the binary is absent
//! every test prints `SKIP` and returns.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const TIMEOUT: Duration = Duration::from_secs(10);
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
    fn out(&self) -> String {
        self.stdout
            .lines()
            .map(|l| l.trim_end())
            .collect::<Vec<_>>()
            .join(" ")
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

fn fnv(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn run_jx(jx: &Path, src: &str) -> Run {
    let dir = std::env::temp_dir().join("jx_closureprint");
    let _ = std::fs::create_dir_all(&dir);
    // A unique name per *call*, not per source: `cargo test` runs this binary's
    // test functions on parallel threads, and two cases whose source is the
    // same hash to the same path. One thread's `remove_file` then deleted the
    // file out from under the other's child, which surfaced as
    // `cannot read ... No such file or directory` or a truncated program.
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!(
        "cp_{}_{}_{}.js",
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
                    return Run { outcome: Outcome::Hang, stdout: String::new(), stderr: String::new() };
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

fn binary() -> Option<PathBuf> {
    let b = find_binary();
    if b.is_none() {
        println!("SKIP: jx binary not found");
    }
    b
}

fn describe_outcome(o: &Outcome) -> String {
    match o {
        Outcome::Ok => "exit 0".to_string(),
        Outcome::Err(c) => format!("exit {}", c),
        Outcome::Signal(s) => format!("signal {}", s),
        Outcome::Hang => "hang".to_string(),
    }
}

fn expect_out(jx: &Path, name: &str, src: &str, want: &str) {
    let run = run_jx(jx, src);
    assert!(
        matches!(run.outcome, Outcome::Ok),
        "{}: expected exit 0 printing `{}`, got {} (stderr: {})",
        name,
        want,
        describe_outcome(&run.outcome),
        run.stderr.trim()
    );
    assert_eq!(run.out(), want, "{}: wrong output for `{}`", name, src.replace('\n', " "));
}

fn expect_no_crash(jx: &Path, name: &str, src: &str) {
    let run = run_jx(jx, src);
    assert!(
        !matches!(run.outcome, Outcome::Signal(_) | Outcome::Hang),
        "{}: must never signal or hang, got {}",
        name,
        describe_outcome(&run.outcome)
    );
}

fn expect_deterministic(jx: &Path, name: &str, src: &str, want: &str) {
    for i in 0..5 {
        let run = run_jx(jx, src);
        assert!(
            matches!(run.outcome, Outcome::Ok),
            "{}: run {} did not exit 0 (got {})",
            name,
            i,
            describe_outcome(&run.outcome)
        );
        assert_eq!(
            run.stdout,
            format!("{}\n", want),
            "{}: run {} diverged (want byte-identical `{}`)",
            name,
            i,
            want
        );
    }
}

// ---------------------------------------------------------------------------
// The fixed forms — a closure's return value renders as node does.
// ---------------------------------------------------------------------------

#[test]
fn closure_return_scalars_match_node() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "cl_bool_true", "function mk(a){ return function(){ return a; }; } let f=mk(true); print(f());", "true");
    expect_out(&jx, "cl_bool_false", "function mk(a){ return function(){ return a; }; } let f=mk(false); print(f());", "false");
    expect_out(&jx, "cl_null", "function mk(a){ return function(){ return a; }; } let f=mk(null); print(f());", "null");
    expect_out(&jx, "cl_undef", "function mk(a){ return function(){ return a; }; } let f=mk(undefined); print(f());", "undefined");
    expect_out(&jx, "cl_int", "function mk(x){ return function(){ return x; }; } print(mk(1)());", "1");
    expect_out(&jx, "cl_float", "function mk(x){ return function(){ return x; }; } print(mk(1.5)());", "1.5");
    expect_out(&jx, "cl_str", "function mk(x){ return function(){ return x; }; } print(mk(\"s\")());", "s");
}

#[test]
fn closure_return_object_array_match_node() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "cl_obj", "function mk(a){ return function(){ return a; }; } let f=mk({x:1}); print(f());", "{ x: 1 }");
    expect_out(&jx, "cl_arr", "function mk(a){ return function(){ return a; }; } let f=mk([1,2]); print(f());", "[ 1, 2 ]");
    expect_out(&jx, "cl_obj_empty", "function mk(a){ return function(){ return a; }; } let f=mk({}); print(f());", "{}");
    expect_out(&jx, "cl_arr_empty", "function mk(a){ return function(){ return a; }; } let f=mk([]); print(f());", "[]");
    expect_out(&jx, "cl_obj_nested", "function mk(a){ return function(){ return a; }; } let f=mk({a:{b:1}}); print(f());", "{ a: { b: 1 } }");
}

#[test]
fn closure_return_function_matches_node() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "cl_fn_anon", "function mk(a){ return function(){ return a; }; } let f=mk(function(){return 1;}); print(f());", "[Function (anonymous)]");
    expect_out(&jx, "cl_fn_named", "function mk(a){ return function(){ return a; }; } let f=mk(function inner(){return 1;}); print(f());", "[Function: inner]");
    expect_out(&jx, "cl_fn_decl", "function g(){return 1;} function mk(a){ return function(){ return a; }; } let f=mk(g); print(f());", "[Function: g]");
}

#[test]
fn closure_return_variants_match_node() {
    let Some(jx) = binary() else { return };
    // A closure over a local of an enclosing function (the reported repro).
    expect_out(&jx, "cl_nested_obj", "function outer(){ let l={a:1}; return function(){ return l; }; } print(outer()());", "{ a: 1 }");
    expect_out(&jx, "cl_nested_arr", "function outer(){ let l=[1,2]; return function(){ return l; }; } print(outer()());", "[ 1, 2 ]");
    // A closure over an enclosing parameter.
    expect_out(&jx, "cl_param_obj", "function mk(a){ return function(){ return a; }; } let f=mk({x:1}); print(f());", "{ x: 1 }");
    // A doubly-nested closure.
    expect_out(&jx, "cl_double_obj", "function mk(a){ return function(){ return function(){ return a; }; }; } print(mk({x:1})()());", "{ x: 1 }");
    // Arrow-function factory.
    expect_out(&jx, "cl_arrow_obj", "let mk = (a) => () => a; let f = mk({x:1}); print(f());", "{ x: 1 }");
    expect_out(&jx, "cl_arrow_bool", "let mk = (a) => () => a; let f = mk(true); print(f());", "true");
}

// ---------------------------------------------------------------------------
// Determinism — §4 rule 7. The object/array/function cases printed a raw,
// run-varying pointer before the fix; five runs must now be byte-identical.
// ---------------------------------------------------------------------------

#[test]
fn closure_return_object_is_deterministic() {
    let Some(jx) = binary() else { return };
    expect_deterministic(&jx, "det_obj", "function mk(a){ return function(){ return a; }; } let f=mk({x:1}); print(f());", "{ x: 1 }");
}

#[test]
fn closure_return_array_is_deterministic() {
    let Some(jx) = binary() else { return };
    expect_deterministic(&jx, "det_arr", "function mk(a){ return function(){ return a; }; } let f=mk([1,2]); print(f());", "[ 1, 2 ]");
}

#[test]
fn closure_return_function_is_deterministic() {
    let Some(jx) = binary() else { return };
    expect_deterministic(&jx, "det_fn", "function mk(a){ return function(){ return a; }; } let f=mk(function(){return 1;}); print(f());", "[Function (anonymous)]");
}

// ---------------------------------------------------------------------------
// Must not regress — the direct (non-closure) forms that already printed
// correctly, plus the value-correctness paths (field/element access on a
// closure's return) that were never broken.
// ---------------------------------------------------------------------------

#[test]
fn direct_forms_still_match_node() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "d_bool", "print(true);", "true");
    expect_out(&jx, "d_false", "print(false);", "false");
    expect_out(&jx, "d_null", "let x=null; print(x);", "null");
    expect_out(&jx, "d_undef", "print(undefined);", "undefined");
    expect_out(&jx, "d_obj", "print({a:1});", "{ a: 1 }");
    expect_out(&jx, "d_arr", "print([1,2]);", "[ 1, 2 ]");
    expect_out(&jx, "d_fn", "function f(){} print(f);", "[Function: f]");
    expect_out(&jx, "d_empty_obj", "print({});", "{}");
    expect_out(&jx, "d_empty_arr", "print([]);", "[]");
    expect_out(&jx, "d_nested_obj", "print({a:{b:1}});", "{ a: { b: 1 } }");
    expect_out(&jx, "d_nested_arr", "print([[1],[2]]);", "[ [ 1 ], [ 2 ] ]");
    expect_out(&jx, "d_obj_null", "print({a:null});", "{ a: null }");
    expect_out(&jx, "d_obj_bool", "print({a:true});", "{ a: true }");
    expect_out(&jx, "d_arr_str", "print([\"s\"]);", "[ 's' ]");
    expect_out(&jx, "d_str", "print(\"abc\");", "abc");
    expect_out(&jx, "d_arith", "print(1+1);", "2");
    expect_out(&jx, "d_float", "let x=1.5; print(x);", "1.5");
}

#[test]
fn non_closure_returns_still_match_node() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "p_obj", "function f(){return {a:1};} print(f());", "{ a: 1 }");
    expect_out(&jx, "p_iife", "print((function(){return {a:1};})());", "{ a: 1 }");
    expect_out(&jx, "p_fn", "function g(){return 1;} function f(){ return g; } print(f());", "[Function: g]");
    expect_out(&jx, "p_field", "let o={a:1}; print(o.a);", "1");
    expect_out(&jx, "p_elem", "let a=[1,2]; print(a[0]);", "1");
}

#[test]
fn closure_return_value_access_still_works() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "cl_field", "function mk(a){ return function(){ return a; }; } let f=mk({x:1}); print(f().x);", "1");
    expect_out(&jx, "cl_elem", "function mk(a){ return function(){ return a; }; } let f=mk([1,2]); print(f()[1]);", "2");
}

#[test]
fn closure_returns_never_signal_or_hang() {
    let Some(jx) = binary() else { return };
    let progs = [
        "function mk(a){ return function(){ return a; }; } let f=mk(true); print(f());",
        "function mk(a){ return function(){ return a; }; } let f=mk(null); print(f());",
        "function mk(a){ return function(){ return a; }; } let f=mk(undefined); print(f());",
        "function mk(a){ return function(){ return a; }; } let f=mk({x:1}); print(f());",
        "function mk(a){ return function(){ return a; }; } let f=mk([1,2]); print(f());",
        "function mk(a){ return function(){ return a; }; } let f=mk(function(){return 1;}); print(f());",
        "function outer(){ let l={a:1}; return function(){ return l; }; } print(outer()());",
    ];
    for (i, p) in progs.iter().enumerate() {
        expect_no_crash(&jx, &format!("safe_{}", i), p);
    }
}
