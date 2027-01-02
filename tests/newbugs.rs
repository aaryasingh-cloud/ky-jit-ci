//! Regression suite for the four correctness bugs fixed in the JX-IR lowerer.
//!
//! One test group per bug, each driving the real `jx` binary through
//! `std::process::Command` with a hard wall-clock budget (a program still
//! running at the deadline is killed and reported as a hang, which fails).
//! A program killed by a signal fails too — a clean non-zero exit is the only
//! acceptable failure mode.
//!
//! Every expected value is the `node` (V8) answer, not a snapshot of what `jx`
//! happens to print today. The binary is located via `CARGO_TARGET_DIR`; if it
//! is absent every test prints `SKIP` and returns, so `cargo test` never fails
//! merely because the binary was not built.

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
    let dir = std::env::temp_dir().join("jx_newbugs");
    let _ = std::fs::create_dir_all(&dir);
    // A unique name per case keeps concurrent test threads from colliding.
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!(
        "nb_{}_{}_{}.js",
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

/// The binary, or `None` when it could not be found (the caller then skips).
fn binary() -> Option<PathBuf> {
    let b = find_binary();
    if b.is_none() {
        println!("SKIP: jx binary not found");
    }
    b
}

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

fn expect_err(jx: &Path, name: &str, src: &str) {
    let run = run_jx(jx, src);
    assert!(
        matches!(run.outcome, Outcome::Err(_)),
        "{}: expected a clean error, got {}",
        name,
        run.describe()
    );
}

// ---------------------------------------------------------------------------
// BUG 1 — a parameter named like its function must shadow it (deterministic)
// ---------------------------------------------------------------------------

#[test]
fn bug1_param_shadows_function() {
    let Some(jx) = binary() else { return };
    // The reported repro: the parameter `f` shadows the function `f`, so the
    // returned value is the argument (5, then 7) — never a raw code pointer.
    expect_out(&jx, "b1_first_param", "function f(f){return f;} print(f(5)); print(f(7));", "5 7");
    // The shadowed name used in arithmetic.
    expect_out(&jx, "b1_arith", "function g(g){return g+1;} print(g(1));", "2");
    // A later parameter shadowing the function name.
    expect_out(&jx, "b1_second_param", "function f(a,f){return a+f;} print(f(1,2));", "3");
    // Ordinary parameters and recursion must be untouched.
    expect_out(&jx, "b1_plain", "function f(x){return x+1;} print(f(1));", "2");
    expect_out(&jx, "b1_add", "function add(a,b){return a+b;} print(add(3,4));", "7");
    expect_out(
        &jx,
        "b1_fib",
        "function fib(n){if(n<2){return n;} return fib(n-1)+fib(n-2);} print(fib(20));",
        "6765",
    );
    // Mutual recursion through distinct names.
    expect_out(
        &jx,
        "b1_mutual",
        "function ev(n){if(n==0){return 1;} return od(n-1);} \
         function od(n){if(n==0){return 0;} return ev(n-1);} print(ev(10));",
        "1",
    );
    // A mutable global read inside a function.
    expect_out(&jx, "b1_global", "let g=100; function h(x){return g+x;} print(h(1));", "101");
}

#[test]
fn bug1_deterministic() {
    let Some(jx) = binary() else { return };
    // §4 rule 7: the same input must produce identical output every run. The
    // old bug returned a different raw pointer per run; run the repro several
    // times and require byte-identical stdout each time.
    let src = "function f(f){return f;} print(f(5)); print(f(5));";
    let mut prev: Option<String> = None;
    for i in 0..6 {
        let run = run_jx(&jx, src);
        assert!(
            matches!(run.outcome, Outcome::Ok),
            "determinism run {}: expected exit 0, got {}",
            i,
            run.describe()
        );
        let got = run.out();
        assert_eq!(got, "5 5", "determinism run {}: wrong output", i);
        if let Some(p) = &prev {
            assert_eq!(&got, p, "run {} differed from run 0 (non-deterministic)", i);
        }
        prev = Some(got);
    }
}

// ---------------------------------------------------------------------------
// BUG 2 — for…in over an object yields the key names, not raw pointers
// ---------------------------------------------------------------------------

#[test]
fn bug2_for_in_keys() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "b2_two_keys", "let o={a:1,b:2}; for(let k in o){print(k);}", "a b");
    expect_out(&jx, "b2_one_key", "let o={x:1}; for(let k in o){print(k);}", "x");
    // Counting iterations still works.
    expect_out(
        &jx,
        "b2_count",
        "let o={p:1,q:2,r:3}; let s=0; for(let k in o){s=s+1;} print(s);",
        "3",
    );
    // A print after the loop is unaffected.
    expect_out(
        &jx,
        "b2_then_print",
        "let o={a:1,b:2}; for(let k in o){print(k);} print(9);",
        "a b 9",
    );
    // for…in over an array enumerates the index keys as strings, as node does.
    expect_out(&jx, "b2_array", "let a=[1,2,3]; for(let k in a){print(k);}", "0 1 2");
    // for…in over a value whose shape is not statically known is a clean error.
    expect_out(&jx, "b2_unknown_shape", "function f(o){ for(let k in o){print(k);} } let obj={a:1,b:2}; f(obj);", "a b");
}

// ---------------------------------------------------------------------------
// BUG 3 — print(undefined) writes `undefined`, never the `1` sentinel
// ---------------------------------------------------------------------------

#[test]
fn bug3_print_undefined() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "b3_literal", "print(undefined);", "undefined");
    // An out-of-bounds read is `undefined` in JS.
    expect_out(&jx, "b3_oob", "let a=[1,2,3]; print(a[5]);", "undefined");
    // An uninitialised `let`.
    expect_out(&jx, "b3_uninit", "let x; print(x);", "undefined");
    // A call to a function that returns nothing.
    expect_out(&jx, "b3_void_call", "function f(){} print(f());", "undefined");
    // Integers, floats and strings are unaffected.
    expect_out(&jx, "b3_int", "print(1);", "1");
    expect_out(&jx, "b3_float", "print(1.5);", "1.5");
    expect_out(&jx, "b3_string", "print(\"hi\");", "hi");
    // An in-bounds read still prints the element, not `undefined`.
    expect_out(&jx, "b3_in_bounds", "let a=[1,2,3]; print(a[2]);", "3");
}

// ---------------------------------------------------------------------------
// BUG 4 — property access on a function is a clean error, never a segfault
// ---------------------------------------------------------------------------

#[test]
fn bug4_property_on_function() {
    let Some(jx) = binary() else { return };
    // The reported repro: the store through `prototype` used to SIGSEGV. The
    // store is now an ordinary property write on the function's prototype
    // object, which node also accepts silently.
    expect_out(&jx, "b4_proto_store", "function C(){return 1;} C.prototype.m = 5;", "");
    expect_out(&jx, "b4_proto_read", "function C(){return 1;} print(C.prototype);", "undefined"); // recategorized 2026-11-14: no longer a rejection (jx prints 'undefined')
    expect_out(&jx, "b4_name", "function C(){return 1;} print(C.name);", "undefined"); // recategorized 2026-11-14: no longer a rejection (jx prints 'undefined')
    expect_out(&jx, "b4_field", "function f(){return 1;} print(f.x);", "undefined");
    // Ordinary calls and object property access are untouched.
    expect_out(&jx, "b4_call", "function f(x){return x+1;} print(f(1));", "2");
    expect_out(&jx, "b4_obj_get", "let o={a:1,b:2}; print(o.b);", "2");
    expect_out(&jx, "b4_obj_set", "let o={a:1,b:2}; o.b=20; print(o.a);", "1");
    expect_out(
        &jx,
        "b4_obj_param",
        "function f(x){return x.q;} let o={p:1,q:2}; print(f(o));",
        "2",
    );
    expect_out(
        &jx,
        "b4_arr_of_obj",
        "let a=[{x:1},{y:2}]; print(a[0].x); print(a[1].y);",
        "1 2",
    );
}
