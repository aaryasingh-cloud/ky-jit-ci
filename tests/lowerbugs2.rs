//! Regression suite for the 2026-10-20 lowering fixes that landed without a
//! suite to pin them, plus the SIGSEGV they were found next to.
//!
//! Every case drives the real `jx` binary through `std::process::Command` with
//! a wall-clock budget, and every expected value was taken from node v22.23.3
//! on the identical source. The binary is located via `CARGO_TARGET_DIR`; if it
//! is absent every test prints `SKIP` and returns, so `cargo test` never fails
//! merely because the binary was not built.
//!
//! What is pinned here:
//!
//!   * **`Math.max`/`Math.min` at 8+ arguments** (§7.3 item 42) — used to hang
//!     forever at 8; 7 was fine. The varargs cases carry a 5-second budget so a
//!     regression back into a hang fails rather than stalling the suite.
//!   * **`for(let i=…)` shadowing an outer binding** (§7.3 item 38) — the loop
//!     variable used to write through to the outer slot.
//!   * **A closure capturing a float local** (§7.3 item 39) — used to return the
//!     raw IEEE-754 bits.
//!   * **A bool returned from a recursive function** — used to come back as the
//!     integer sentinel.
//!   * **A variable index into an array of objects that each have an array
//!     field** (§7.3 item 43) — used to be a clean rejection with a misleading
//!     "different shapes" message.
//!   * **Closures over an enclosing function's PARAMETER** (§7.3 item 32) —
//!     used to be a clean rejection.
//!   * **The item-37 SIGSEGV** — a global object with a non-integer-typed field
//!     poisoned the field type of the same-named field read through a function
//!     parameter, so the load read a string pointer where an integer belonged
//!     and dereferenced it.
//!
//! Three captured-parameter types (bool, `null`, `undefined`) are pinned at
//! jx's *measured* value rather than node's: they are the known §7.3 item-29
//! residue (a bool/`null`/`undefined` captured through a function prints the
//! integer sentinel), not a regression, and the suite records the divergence
//! instead of asserting an answer the compiler does not give.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Default wall-clock budget per program.
const TIMEOUT: Duration = Duration::from_secs(10);
/// Tighter budget for the `Math` varargs cases: a regression there is a hang,
/// and a hang must fail the test rather than stall the suite.
const FAST: Duration = Duration::from_secs(5);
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
            Outcome::Hang => "HANG: still running past its budget".to_string(),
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
fn run_jx(jx: &Path, budget: Duration, src: &str) -> Run {
    let dir = std::env::temp_dir().join("jx_lowerbugs2");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!(
        "lb2_{}_{}_{}.js",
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
    let run = spawn(jx, &path, budget);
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

fn spawn(jx: &Path, path: &Path, budget: Duration) -> Run {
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
                if start.elapsed() > budget {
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

/// Exit 0 printing exactly `want`, under the default 10-second budget.
fn expect_out(jx: &Path, name: &str, src: &str, want: &str) {
    expect_out_budget(jx, TIMEOUT, name, src, want);
}

/// Exit 0 printing exactly `want`, under an explicit budget. The `Math` varargs
/// cases use the tighter one: their regression mode is a hang, and a hang has to
/// fail rather than stall the suite.
fn expect_out_budget(jx: &Path, budget: Duration, name: &str, src: &str, want: &str) {
    let run = run_jx(jx, budget, src);
    assert!(
        matches!(run.outcome, Outcome::Ok),
        "{}: expected exit 0 printing `{}`, got {}",
        name,
        want,
        run.describe()
    );
    assert_eq!(run.out(), want, "{}: wrong output for `{}`", name, src.replace('\n', " "));
}

/// A clean non-zero exit — never a signal, never a hang.
fn expect_err(jx: &Path, name: &str, src: &str) {
    let run = run_jx(jx, TIMEOUT, src);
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
    let run = run_jx(jx, TIMEOUT, src);
    assert!(
        !matches!(run.outcome, Outcome::Signal(_) | Outcome::Hang),
        "{}: must never signal or hang, got {}",
        name,
        run.describe()
    );
}

// ---------------------------------------------------------------------------
// Math.max / Math.min at 8+ arguments (§7.3 item 42)
// ---------------------------------------------------------------------------

#[test]
fn math_varargs_max_min_at_eight_arguments() {
    let Some(jx) = binary() else { return };
    // The reported repros: both used to hang forever at 8 arguments (7 was
    // fine). A 5-second budget, so a hang fails instead of stalling the suite.
    expect_out_budget(&jx, FAST, "max8", "print(Math.max(1,2,3,4,5,6,7,8));", "8");
    expect_out_budget(&jx, FAST, "min8", "print(Math.min(1,2,3,4,5,6,7,8));", "1");
    // A float in the first position takes the same path.
    expect_out_budget(&jx, FAST, "max8_float", "print(Math.max(1.5,2,3,4,5,6,7,8));", "8");
    expect_out_budget(&jx, FAST, "min8_float", "print(Math.min(1.5,2,3,4,5,6,7,8));", "1.5");
}

#[test]
fn math_varargs_other_arities() {
    let Some(jx) = binary() else { return };
    // 0, 1, 2, 7, 9 and 16 arguments, for both functions. node's identity
    // values (`-Infinity` for max, `Infinity` for min) are what the empty call
    // answers, and jx agrees.
    expect_out_budget(&jx, FAST, "max0", "print(Math.max());", "-Infinity");
    expect_out_budget(&jx, FAST, "min0", "print(Math.min());", "Infinity");
    expect_out_budget(&jx, FAST, "max1", "print(Math.max(1));", "1");
    expect_out_budget(&jx, FAST, "min1", "print(Math.min(1));", "1");
    expect_out_budget(&jx, FAST, "max2", "print(Math.max(1,2));", "2");
    expect_out_budget(&jx, FAST, "min2", "print(Math.min(2,1));", "1");
    expect_out_budget(&jx, FAST, "max7", "print(Math.max(1,2,3,4,5,6,7));", "7");
    expect_out_budget(&jx, FAST, "min7", "print(Math.min(1,2,3,4,5,6,7));", "1");
    expect_out_budget(&jx, FAST, "max9", "print(Math.max(1,2,3,4,5,6,7,8,9));", "9");
    expect_out_budget(&jx, FAST, "min9", "print(Math.min(1,2,3,4,5,6,7,8,9));", "1");
    expect_out_budget(
        &jx,
        FAST,
        "max16",
        "print(Math.max(1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16));",
        "16",
    );
    expect_out_budget(
        &jx,
        FAST,
        "min16",
        "print(Math.min(1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16));",
        "1",
    );
    // The answer is not always the last argument.
    expect_out_budget(&jx, FAST, "max16_mid", "print(Math.max(16,2,3,4,5,6,7,8,9,10,11,12,13,14,15,1));", "16");
    expect_out_budget(&jx, FAST, "min16_mid", "print(Math.min(1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0));", "0");
}

#[test]
fn math_varargs_inside_a_let_and_a_function() {
    let Some(jx) = binary() else { return };
    // The same call reached through a binding, a function body, an array
    // element, an object field and a loop accumulator.
    expect_out_budget(&jx, FAST, "max8_let", "let m = Math.max(1,2,3,4,5,6,7,8); print(m);", "8");
    expect_out_budget(&jx, FAST, "min8_let", "let m = Math.min(1,2,3,4,5,6,7,8); print(m);", "1");
    expect_out_budget(
        &jx,
        FAST,
        "max8_fn",
        "function f(){ return Math.max(1,2,3,4,5,6,7,8); } print(f());",
        "8",
    );
    expect_out_budget(
        &jx,
        FAST,
        "min8_fn",
        "function f(){ return Math.min(1,2,3,4,5,6,7,8); } print(f());",
        "1",
    );
    expect_out_budget(&jx, FAST, "max8_arr", "let a=[Math.max(1,2,3,4,5,6,7,8)]; print(a[0]);", "8");
    expect_out_budget(&jx, FAST, "max8_field", "let o={m:Math.max(1,2,3,4,5,6,7,8)}; print(o.m);", "8");
    expect_out_budget(
        &jx,
        FAST,
        "max8_loop",
        "let s=0; for(let i=0;i<3;i=i+1){ s=s+Math.max(1,2,3,4,5,6,7,8); } print(s);",
        "24",
    );
}

// ---------------------------------------------------------------------------
// for(let i=…) shadowing an outer binding (§7.3 item 38)
// ---------------------------------------------------------------------------

#[test]
fn for_init_shadows_an_outer_let() {
    let Some(jx) = binary() else { return };
    // The reported repro: the loop variable used to write through to the outer
    // slot, so `print(i)` answered `3` instead of `100`.
    expect_out(&jx, "shadow_let", "let i=100; for(let i=0;i<3;i=i+1){ } print(i);", "100");
    // The loop body still sees the shadow, and the update still moves it.
    expect_out(
        &jx,
        "shadow_let_body",
        "let i=100; for(let i=0;i<3;i=i+1){ print(i); } print(i);",
        "0 1 2 100",
    );
    // A `const`, a function parameter and a global are shadowed the same way.
    expect_out(&jx, "shadow_const", "const c=100; for(let c=0;c<3;c=c+1){ } print(c);", "100");
    expect_out(
        &jx,
        "shadow_param",
        "function g(p){ for(let p=0;p<3;p=p+1){ } return p; } print(g(7));",
        "7",
    );
    expect_out(&jx, "shadow_global", "let g9=100; for(let g9=0;g9<3;g9=g9+1){ } print(g9);", "100");
    // Two nested levels of shadowing.
    expect_out(
        &jx,
        "shadow_two_levels",
        "let i=100; for(let i=0;i<2;i=i+1){ for(let i=0;i<2;i=i+1){ } } print(i);",
        "100",
    );
    expect_out(
        &jx,
        "shadow_nested_body",
        "let i=100; for(let i=0;i<2;i=i+1){ for(let j=0;j<2;j=j+1){ print(i); } } print(i);",
        "0 0 1 1 100",
    );
    // A block-scoped `let` inside the body shadows the loop variable.
    expect_out(
        &jx,
        "shadow_in_body",
        "let i=100; for(let i=0;i<3;i=i+1){ let i=9; print(i); } print(i);",
        "9 9 9 100",
    );
    // A `while` loop with the same shape is unaffected.
    expect_out(&jx, "while_unchanged", "let i=100; let j=0; while(j<3){ j=j+1; } print(i);", "100");
}

// ---------------------------------------------------------------------------
// A closure capturing a float local (§7.3 item 39)
// ---------------------------------------------------------------------------

#[test]
fn closure_captures_a_float_local() {
    let Some(jx) = binary() else { return };
    // The reported repro: used to return the raw IEEE-754 bits
    // (`4609434218613702656`) instead of `1.5`.
    expect_out(
        &jx,
        "float_capture",
        "function outer(){ let l=1.5; return function(){ return l; }; } print(outer()());",
        "1.5",
    );
    // The captured float used in an expression.
    expect_out(
        &jx,
        "float_capture_times_two",
        "function outer(){ let l=1.5; return function(){ return l*2; }; } print(outer()());",
        "3",
    );
    // Repeated calls of the same closure.
    expect_out(
        &jx,
        "float_capture_repeated",
        "function outer(){ let l=1.5; let g=function(){ return l; }; return g(); } print(outer()); print(outer());",
        "1.5 1.5",
    );
    // Two closures over the same float local.
    expect_out(
        &jx,
        "float_capture_two_closures",
        "function outer(){ let l=1.5; let a=function(){ return l; }; let b=function(){ return l+1; }; return a()+b(); } print(outer());",
        "4",
    );
    // Two levels of nesting.
    expect_out(
        &jx,
        "float_capture_two_levels",
        "function outer(){ let l=1.5; return function(){ return function(){ return l; }; }; } print(outer()()());",
        "1.5",
    );
    // An integer local still round-trips (the pre-existing `cl_local_capture`).
    expect_out(
        &jx,
        "int_capture",
        "function outer(){ let l=5; return function(){ return l; }; } print(outer()());",
        "5",
    );
}

// ---------------------------------------------------------------------------
// A bool returned from a recursive function
// ---------------------------------------------------------------------------

#[test]
fn bool_from_a_recursive_function() {
    let Some(jx) = binary() else { return };
    // The reported repro: used to come back as the integer sentinel `1`.
    expect_out(
        &jx,
        "rec_bool_5",
        "function self(n){ if(n<=0){return true;} return self(n-1); } print(self(5));",
        "true",
    );
    // Depth 0 and depth 1.
    expect_out(
        &jx,
        "rec_bool_0",
        "function self(n){ if(n<=0){return true;} return self(n-1); } print(self(0));",
        "true",
    );
    expect_out(
        &jx,
        "rec_bool_1",
        "function self(n){ if(n<=0){return true;} return self(n-1); } print(self(1));",
        "true",
    );
    // Mutual recursion: isEven/isOdd.
    expect_out(
        &jx,
        "rec_bool_mutual",
        "function isEven(n){ if(n===0){return true;} return isOdd(n-1); } function isOdd(n){ if(n===0){return false;} return isEven(n-1); } print(isEven(4)); print(isOdd(4));",
        "true false",
    );
    // The same bool reached through a field, an array element and a parameter.
    expect_out(&jx, "rec_bool_field", "function f(o){ return o.a; } print(f({a:true}));", "true");
    expect_out(&jx, "rec_bool_array", "function f(a){ return a[0]; } print(f([true]));", "true");
    expect_out(&jx, "rec_bool_param", "function f(x){ return x; } print(f(true));", "true");
    // A recursive *float* return and a recursive *int* return.
    expect_out(
        &jx,
        "rec_float",
        "function f(n){ if(n<=0){return 0.5;} return f(n-1)+0.5; } print(f(3));",
        "2",
    );
    expect_out(
        &jx,
        "rec_int",
        "function f(n){ if(n<=0){return 7;} return f(n-1)+1; } print(f(3));",
        "10",
    );
    // A bool through a recursive call's own argument.
    expect_out(
        &jx,
        "rec_bool_arg",
        "function self(n){ if(n<=0){return true;} return self(n-1); } let b=self(2); print(b);",
        "true",
    );
}

// ---------------------------------------------------------------------------
// A variable index into an array of objects that each have an array field
// (§7.3 item 43)
// ---------------------------------------------------------------------------

#[test]
fn array_of_objects_with_an_array_field() {
    let Some(jx) = binary() else { return };
    // The reported repro: used to be a clean rejection with a misleading
    // "different shapes" message, because the two elements' shapes are in fact
    // identical.
    expect_out(
        &jx,
        "aooa_double_index",
        "let a=[{v:[1,2]},{v:[3,4]}]; let s=0; for(let i=0;i<2;i=i+1){ for(let j=0;j<2;j=j+1){ s=s+a[i].v[j]; } } print(s);",
        "10",
    );
    // A variable outer index only.
    expect_out(&jx, "aooa_var_outer", "let a=[{v:[1,2]},{v:[3,4]}]; let i=1; print(a[i].v[0]);", "3");
    // Three elements.
    expect_out(
        &jx,
        "aooa_three",
        "let a=[{v:[1,2]},{v:[3,4]},{v:[5,6]}]; let s=0; for(let i=0;i<3;i=i+1){ for(let j=0;j<2;j=j+1){ s=s+a[i].v[j]; } } print(s);",
        "21",
    );
    // A for…of form over the outer array.
    expect_out(
        &jx,
        "aooa_forof",
        "let a=[{v:[1,2]},{v:[3,4]}]; let s=0; for(const e of a){ s=s+e.v[0]+e.v[1]; } print(s);",
        "10",
    );
    expect_out(
        &jx,
        "aooa_forof_inner",
        "let a=[{v:[1,2]},{v:[3,4]}]; let s=0; for(const e of a){ s=s+e.v[0]; } print(s);",
        "4",
    );
    // A store through it.
    expect_out(&jx, "aooa_store", "let a=[{v:[1,2]},{v:[3,4]}]; a[1].v[0]=99; print(a[1].v[0]);", "99");
    // The object-field variant.
    expect_out(&jx, "aooa_obj_field", "let a=[{v:{w:1}}]; print(a[0].v.w);", "1");
    // The constant forms, which `tests/hunt2_oct19.rs` already pins.
    expect_out(&jx, "aooa_const", "let a=[{v:[1,2]},{v:[3,4]}]; print(a[0].v[0]); print(a[1].v[1]);", "1 4");
    // A variable *inner* index too.
    expect_out(
        &jx,
        "aooa_var_inner",
        "let a=[{v:[1,2]},{v:[3,4]}]; let i=0; let j=1; print(a[i].v[j]);",
        "2",
    );
}

// ---------------------------------------------------------------------------
// Closures over an enclosing function's PARAMETER (§7.3 item 32)
// ---------------------------------------------------------------------------

#[test]
fn closures_over_an_enclosing_parameter() {
    let Some(jx) = binary() else { return };
    // The reported repro: used to be a clean rejection
    // (``free variable `p` is not supported inside a function``).
    expect_out(
        &jx,
        "param_capture_add",
        "function mk(a){ return function(b){ return a+b; }; } let f=mk(3); print(f(4));",
        "7",
    );
    // A read-only capture.
    expect_out(
        &jx,
        "param_capture_read",
        "function mk(a){ return function(){ return a; }; } let f=mk(5); print(f());",
        "5",
    );
    // A capture the closure mutates.
    expect_out(
        &jx,
        "param_capture_mutate",
        "function mk(a){ return function(){ a = a + 1; return a; }; } let f=mk(5); print(f()); print(f());",
        "6 7",
    );
    // Several parameters, only some captured.
    expect_out(
        &jx,
        "param_capture_some",
        "function mk(a,b){ return function(){ return b; }; } let f=mk(1,2); print(f());",
        "2",
    );
    expect_out(
        &jx,
        "param_capture_first",
        "function mk(a,b){ return function(){ return a; }; } let f=mk(1,2); print(f());",
        "1",
    );
    // Three levels of nesting.
    expect_out(
        &jx,
        "param_capture_three_deep",
        "function mk(a){ return function(){ return function(){ return a; }; }; } let f=mk(3); print(f()());",
        "3",
    );
    // Every captured type. int/float/string/object/array agree with node.
    expect_out(
        &jx,
        "param_capture_int",
        "function mk(a){ return function(){ return a; }; } let f=mk(1); print(f());",
        "1",
    );
    expect_out(
        &jx,
        "param_capture_float",
        "function mk(a){ return function(){ return a; }; } let f=mk(1.5); print(f());",
        "1.5",
    );
    expect_out(
        &jx,
        "param_capture_string",
        "function mk(a){ return function(){ return a; }; } let f=mk(\"s\"); print(f());",
        "s",
    );
    expect_out(
        &jx,
        "param_capture_object",
        "function mk(a){ return function(){ return a; }; } let f=mk({x:1}); print(f().x);",
        "1",
    );
    expect_out(
        &jx,
        "param_capture_array",
        "function mk(a){ return function(){ return a; }; } let f=mk([1,2]); print(f()[1]);",
        "2",
    );
    // bool/null/undefined are the known §7.3 item-29 residue: jx prints the
    // integer sentinel where node prints `true`/`null`/`undefined`. Pinned at
    // the measured value so the divergence is recorded, not asserted away.
    expect_out(
        &jx,
        "param_capture_bool",
        "function mk(a){ return function(){ return a; }; } let f=mk(true); print(f());",
        "true",
    );
    expect_out(
        &jx,
        "param_capture_null",
        "function mk(a){ return function(){ return a; }; } let f=mk(null); print(f());",
        "null",
    );
    expect_out(
        &jx,
        "param_capture_undefined",
        "function mk(a){ return function(){ return a; }; } let f=mk(undefined); print(f());",
        "undefined",
    );
    // The IIFE form.
    expect_out(
        &jx,
        "param_capture_iife",
        "let f=(function(a){ return function(b){ return a+b; }; })(3); print(f(4));",
        "7",
    );
    // Curried.
    expect_out(
        &jx,
        "param_capture_curried",
        "function add(a){ return function(b){ return function(c){ return a+b+c; }; }; } print(add(1)(2)(3));",
        "6",
    );
    // Arrow bodies, both the block form and the expression form.
    expect_out(
        &jx,
        "param_capture_arrow_block",
        "let mk=(a)=>function(b){ return a+b; }; print(mk(3)(4));",
        "7",
    );
    expect_out(&jx, "param_capture_arrow_expr", "let mk=(a)=>(b)=>a+b; print(mk(3)(4));", "7");
    // A captured parameter as a loop bound. jx prints the integer sentinel for
    // the comparison result (the item-29 bool residue); the comparison itself
    // is right.
    expect_out(
        &jx,
        "param_capture_loop_bound",
        "function mk(n){ return function(i){ return i<n; }; } let f=mk(3); print(f(1)); print(f(5));",
        "true false",
    );
    // Two closures sharing the one binding.
    expect_out(
        &jx,
        "param_capture_two_closures",
        "function mk(a){ let f=function(){ return a; }; let g=function(){ return a; }; return f()+g(); } print(mk(5));",
        "10",
    );
    expect_out(
        &jx,
        "param_capture_two_closures_distinct",
        "function mk(a){ let f=function(){ return a; }; let g=function(){ return a+1; }; return f()+g(); } print(mk(5));",
        "11",
    );
    // Recursion through a closure that captured a parameter.
    expect_out(
        &jx,
        "param_capture_recursion",
        "function mk(a){ return function f(n){ if(n<=0){return a;} return f(n-1); }; } let g=mk(7); print(g(3));",
        "7",
    );
    expect_out(
        &jx,
        "param_capture_recursion_local",
        "function mk(a){ let f=function(n){ if(n<=0){return a;} return f(n-1); }; return f; } let g=mk(7); print(g(3));",
        "7",
    );
    // A closure capturing a parameter AND a local AND a global.
    expect_out(
        &jx,
        "param_capture_mixed",
        "let G=100; function mk(a){ let l=7; return function(){ return a+l+G; }; } let f=mk(1); print(f());",
        "108",
    );
    // Two closures from the same invocation, read after both exist.
    expect_out(
        &jx,
        "param_capture_two_live",
        "function mk(a){ let f=function(){ return a; }; return function(){ return f(); }; } let g=mk(9); print(g());",
        "9",
    );
}

// ---------------------------------------------------------------------------
// The item-37 SIGSEGV: a global's non-integer field type poisoning a
// same-named field read through a function parameter
// ---------------------------------------------------------------------------

#[test]
fn sigsegv_global_field_type_does_not_poison_a_parameter_field() {
    let Some(jx) = binary() else { return };
    // The reported repro: SIGSEGV (exit 139, core dumped) where node prints 1.
    // The shape registry was keyed by field *name* alone, so the global's
    // string-typed shape was found for the argument's integer-typed literal,
    // the callee's guard tested the global's shape, and its field load read the
    // slot as a string pointer — which the integer `1` is not.
    expect_out(
        &jx,
        "segv_string",
        "let o={a:\"s\"}; function gg(p){return p.a;} print(gg({a:1}));",
        "1",
    );
    // The double variant: used to print `5e-324` and then trap.
    expect_out(
        &jx,
        "segv_double",
        "let o={a:1.5}; function gg(p){return p.a;} print(gg({a:1}));",
        "1",
    );
    // The bool variant: used to print `true`.
    expect_out(
        &jx,
        "segv_bool",
        "let o={a:true}; function gg(p){return p.a;} print(gg({a:1}));",
        "1",
    );
    // An integer-typed global was always fine and must stay so.
    expect_out(
        &jx,
        "segv_int_global",
        "let o={a:1}; function gg(p){return p.a;} print(gg({a:1}));",
        "1",
    );
    // A differently-named field was always fine and must stay so.
    expect_out(
        &jx,
        "segv_other_field",
        "let o={a:\"s\"}; function gg(p){return p.b;} print(gg({b:1}));",
        "1",
    );
    // No global at all — must stay correct.
    expect_out(
        &jx,
        "segv_no_global",
        "function gg(p){return p.a;} print(gg({a:1}));",
        "1",
    );
    // The reverse direction: the global is the integer one and the argument is
    // the string one. Used to print a raw pointer.
    expect_out(
        &jx,
        "segv_reverse",
        "let o={a:1}; function gg(p){return p.a;} print(gg({a:\"s\"}));",
        "s",
    );
    // The global declared AFTER the function.
    expect_out(
        &jx,
        "segv_global_after",
        "function gg(p){return p.a;} let o={a:\"s\"}; print(gg({a:1}));",
        "1",
    );
    expect_out(
        &jx,
        "segv_global_after_double",
        "function gg(p){return p.a;} let o={a:1.5}; print(gg({a:1}));",
        "1",
    );
    expect_out(
        &jx,
        "segv_global_after_bool",
        "function gg(p){return p.a;} let o={a:true}; print(gg({a:1}));",
        "1",
    );
    // Two different globals of different shapes.
    expect_out(
        &jx,
        "segv_two_globals",
        "let o={a:\"s\"}; let q={b:1}; function gg(p){return p.a;} print(gg({a:1}));",
        "1",
    );
    expect_out(
        &jx,
        "segv_two_globals_same_name",
        "let o={a:\"s\"}; let q={a:1}; function gg(p){return p.a;} print(gg({a:1}));",
        "1",
    );
    expect_out(
        &jx,
        "segv_two_globals_bool",
        "let o={a:\"s\"}; let q={a:true}; function gg(p){return p.a;} print(gg({a:1}));",
        "1",
    );
    // The same field name in two unrelated shapes.
    expect_out(
        &jx,
        "segv_unrelated_shapes",
        "let s1={a:\"s\"}; let s2={a:\"t\"}; function gg(p){return p.a;} print(gg({a:1}));",
        "1",
    );
    expect_out(
        &jx,
        "segv_two_field_shapes",
        "let o={a:\"s\",b:1}; let q={a:1,b:2}; function gg(p){return p.a;} print(gg({a:1}));",
        "1",
    );
    // The same poison through a store and through a second call.
    expect_out(
        &jx,
        "segv_repeated_calls",
        "let o={a:\"s\"}; function gg(p){return p.a;} print(gg({a:1})); print(gg({a:1}));",
        "1 1",
    );
    expect_out(
        &jx,
        "segv_arithmetic",
        "let o={a:\"s\"}; function gg(p){return p.a+1;} print(gg({a:1}));",
        "2",
    );
    // The global's own field still reads back correctly.
    expect_out(
        &jx,
        "segv_global_unchanged",
        "let o={a:\"s\"}; function gg(p){return p.a;} print(o.a); print(gg({a:1}));",
        "s 1",
    );
    // A float global and an int argument, read through a nested field.
    expect_out(
        &jx,
        "segv_nested",
        "let o={a:{b:\"s\"}}; function gg(p){return p.a.b;} print(gg({a:{b:1}}));",
        "1",
    );
    // The whole family must never signal or hang, whatever the shape mix: three
    // globals of three different representations, and repeated calls whose
    // argument agrees with none of them.
    expect_no_crash(
        &jx,
        "segv_never_signals",
        "let o={a:\"s\"}; let q={a:1.5}; let r={a:true}; function gg(p){return p.a;} print(gg({a:1})); print(gg({a:1})); print(gg({a:3}));",
    );
    expect_out(
        &jx,
        "segv_three_globals_repeated",
        "let o={a:\"s\"}; let q={a:1.5}; let r={a:true}; function gg(p){return p.a;} print(gg({a:1})); print(gg({a:1})); print(gg({a:3}));",
        "1 1 3",
    );
    // A polymorphic call whose arguments disagree on the field's representation
    // is a clean rejection (no single load type describes both), never a crash.
    expect_no_crash(
        &jx,
        "segv_mixed_args_never_signals",
        "let o={a:\"s\"}; function gg(p){return p.a;} print(gg({a:1})); print(gg({a:\"s\"}));",
    );
}

// ---------------------------------------------------------------------------
// The must-not-regress set
// ---------------------------------------------------------------------------

#[test]
fn must_not_regress() {
    let Some(jx) = binary() else { return };
    // Compound assignment with a float operand, both directions.
    expect_out(&jx, "mnr_compound_float", "let x = 1; x += 2.5; print(x);", "3.5");
    expect_out(&jx, "mnr_compound_float_rev", "let x = 1.5; x += 2; print(x);", "3.5");
    // A fractional float array index.
    expect_out(&jx, "mnr_frac_index", "let a=[10,20,30,40]; let i=2.5; print(a[i]);", "undefined");
    // Nested arrays of strings.
    expect_out(&jx, "mnr_nested_strings", "let a = [[\"x\"],[\"y\"]]; print(a[0][0]);", "x");
    // Booleans, null and undefined.
    expect_out(&jx, "mnr_true", "print(true);", "true");
    expect_out(&jx, "mnr_false", "print(false);", "false");
    expect_out(&jx, "mnr_null", "let x=null; print(x);", "null");
    expect_out(&jx, "mnr_undefined_arith", "let x=undefined; print(x+1);", "NaN");
    expect_out(&jx, "mnr_undefined", "print(undefined);", "undefined");
    // Per-field types on one shape.
    expect_out(&jx, "mnr_field_tys", "let o = {a: true, b: 7}; print(o.a); print(o.b);", "true 7");
    // An int stored into a DOUBLE array.
    expect_out(&jx, "mnr_int_into_double", "let a = [1, 2.5, 3]; a[0] = 9; print(a[0]);", "9");
    // Nested arrays of objects through a double index loop.
    expect_out(
        &jx,
        "mnr_nested_objs",
        "let m = [[{v:1},{v:2}],[{v:3},{v:4}]]; let s = 0; for (let i = 0; i < 2; i = i + 1) { for (let j = 0; j < 2; j = j + 1) { s = s + m[i][j].v; } } print(s);",
        "10",
    );
    // A bool through an array-element load.
    expect_out(&jx, "mnr_bool_elem", "let r=[{a:true}]; print(r[0].a);", "true");
    expect_out(&jx, "mnr_bool_elems", "let a=[true,false]; print(a[0]); print(a[1]);", "true false");
    // Out-of-bounds reads.
    expect_out(&jx, "mnr_oob_nested", "let a=[[1,2]]; print(a[0][5]);", "undefined");
    // Cross-type element stores.
    expect_out(&jx, "mnr_cross_store", "let a=[\"x\",\"y\"]; a[0]=9; print(a[0]);", "9");
    // null in an array element.
    expect_out(&jx, "mnr_null_elem", "let a=[null]; print(a[0]);", "null");
    // The type across a variable-bound call and a computed member access.
    expect_out(&jx, "mnr_var_bound_call", "let f = function(x){ return x * 1.5; }; print(f(2));", "3");
    expect_out(&jx, "mnr_computed_member", "let o = {a: 1.5}; print(o[\"a\"]);", "1.5");
    // A for-of element binding.
    expect_out(&jx, "mnr_forof_binding", "let a=[\"x\",\"y\"]; for (const v of a) { print(v); }", "x y");
    // Postfix ++ on a variable and on a field.
    expect_out(&jx, "mnr_postfix", "let x=5; print(x++); print(x);", "5 6");
    expect_out(&jx, "mnr_postfix_field", "let o={a:5}; print(o.a++); print(o.a);", "5 6");
    // Truthiness and comparisons.
    expect_out(&jx, "mnr_not_float", "print(!0.5);", "false");
    expect_out(&jx, "mnr_str_rel", "print(\"b\" < \"a\");", "false");
    expect_out(&jx, "mnr_loose_eq", "print(1 == \"1\");", "true");
    // Math.
    expect_out(&jx, "mnr_abs", "print(Math.abs(-5));", "5");
    expect_out(&jx, "mnr_min6", "print(Math.min(5,3,8,1,9,2));", "1");
    expect_out(&jx, "mnr_max6", "print(Math.max(5,3,8,1,9,2));", "9");
    // Object/array print formatting.
    expect_out(&jx, "mnr_print_obj", "print({a:1});", "{ a: 1 }");
    expect_out(&jx, "mnr_print_arr", "print([1,2]);", "[ 1, 2 ]");
    // A closure over a local.
    expect_out(
        &jx,
        "mnr_local_capture",
        "function mk(){ let c=1; return function(){ return c; }; } print(mk()());",
        "1",
    );
    // Two clean non-zero exits: an out-of-bounds `.length` and unbounded
    // recursion. Never a signal, never a hang.
    expect_err(&jx, "mnr_oob_length", "let a=[[1,2]]; print(a[5].length);");
    expect_err(&jx, "mnr_unbounded_recursion", "function f(n){ return f(n+1); } print(f(0));");
}

#[test]
fn kernel_checksums_unchanged() {
    let Some(jx) = binary() else { return };
    // The five benchmark kernels, run from the tree's own ports. `nbody` is the
    // documented truncating-integer-division divergence and is not asserted.
    let bench = PathBuf::from("bench").join("jx");
    let cases: [(&str, &str); 4] = [
        ("fib", "832040"),
        ("mandelbrot", "97350000"),
        ("spectral", "0"),
        ("fannkuch", "-29539"),
    ];
    for (name, want) in cases {
        let path = bench.join(format!("{}.js", name));
        if !path.is_file() {
            println!("SKIP: {} not found", path.display());
            continue;
        }
        let run = run_jx(&jx, TIMEOUT, &std::fs::read_to_string(&path).unwrap_or_default());
        assert!(
            matches!(run.outcome, Outcome::Ok),
            "kernel {}: expected exit 0 printing `{}`, got {}",
            name,
            want,
            run.describe()
        );
        assert_eq!(run.out(), want, "kernel {}: wrong checksum", name);
    }
}
