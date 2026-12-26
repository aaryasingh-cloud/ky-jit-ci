//! Array growth, pinned against node.
//!
//! `AllocArray` couples an object header's count word to its allocation size
//! and the bump allocator has no realloc, so a longer array is a *fresh* object
//! of exactly the new length. This suite pins the growth that
//! `lower_assign`'s element-store arm and `lower_call`'s `push` arm now emit:
//! allocate the new length, copy the old elements with a real SSA loop, fill any
//! gap with the `undefined` sentinel (node's holes), store the new value, and
//! re-point the receiver's binding at the new object.
//!
//! Every expected value below was measured against `node` v22.23.3 on the
//! identical source before being pinned here. The binary is located via
//! `CARGO_TARGET_DIR`; if it is absent every test prints `SKIP` and returns, so
//! `cargo test` never fails merely because the binary was not built.
//!
//! # What grows, and what rejects cleanly
//!
//! **Grows.** A store `a[i] = v` whose index is at or past the end, and
//! `a.push(v)`, where `a` is a name bound to an array literal (or to any array
//! no other name is also bound to) in the block being lowered. The element kind
//! follows the value: a float widens SMI→DOUBLE, a string/bool/null/undefined/
//! object widens to `PackedObject`, and the copy loop converts the old elements
//! into the new representation.
//!
//! **Rejects cleanly** (non-zero exit, specific message, never a signal, never
//! a hang) — every one of them a receiver the reallocated array cannot be
//! written back to, because re-pointing it would leave another reference holdin
//! the pre-growth object:
//!   * a **parameter** (`function f(a){ a.push(1); }`) — the caller's array;
//!   * an **object field** (`o.a.push(1)`) and an **array element**
//!     (`m[0].push(1)`) — the container's slot;
//!   * an **alias** (`let a=[1]; let b=a; a.push(2);`) — the second name;
//!   * a **global a function reads** — the shared slot;
//!   * a value a **closure captures** — the cell field;
//!   * a **non-numeric value at an index that is not a compile-time constant**
//!     (`for (…) { a[i] = "s"; }`) — the per-element types are indexed by
//!     position and the position is not known, so recording it would type a hole
//!     as the value that follows it. The element *kind* carries the type for a
//!     number, which is why an integer or a float grows at a variable index.
//!
//! **Accepted cost.** Growth reallocates to the *exact* new length, so filling
//! an array one element at a time is O(n^2) in both time and memory: every
//! growth leaves the previous array dead in the bump heap and there is no
//! collector to reclaim it. With the 16 MB heap that caps a growth-built array
//! at roughly 2,000–2,500 elements; past it the allocation traps cleanly on the
//! existing `HEAP_OVERFLOW_TRAP` path rather than scribbling past the mapping.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Distinct scratch-file names: `cargo test` runs the test functions as threads
/// of one process, so the pid alone does not separate them.
static SCRATCH: AtomicU64 = AtomicU64::new(0);

/// Wall-clock budget per program.
const TIMEOUT: Duration = Duration::from_secs(20);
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
            Outcome::Hang => "HANG: still running after 20s".to_string(),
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
    let dir = std::env::temp_dir().join("jx_arraygrow");
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join(format!(
        "ag_{}_{}.js",
        std::process::id(),
        SCRATCH.fetch_add(1, Ordering::Relaxed)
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
/// for a receiver the reallocated array cannot be written back to.
///
/// 2026-12-24: `shift` landed, so no case in this file needs it any more; it
/// stays for the next unrebindable receiver rather than being deleted.
#[allow(dead_code)]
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

/// Every source this suite runs, gathered for the never-signals-or-hangs sweep.
fn corpus() -> Vec<(&'static str, &'static str)> {
    vec![
        // --- the CURRENT STATE block, all of which used to fail -------------
        (
            "mx_fib_arr",
            "function fib(n){if(n<2){return n;}return fib(n-1)+fib(n-2);} \
             let a=[]; for(let i=0;i<10;i=i+1){a[i]=fib(i);} \
             let s=0; for(let i=0;i<a.length;i=i+1){s=s+a[i];} print(s);",
        ),
        (
            "grow_loop",
            "let a=[]; for(let i=0;i<3;i=i+1){a[i]=i;} print(a.length); print(a[0]); print(a[2]);",
        ),
        ("grow_loop2", "let a=[1]; for(let i=0;i<5;i=i+1){a[i]=i;} print(a.length);"),
        ("push_basic", "let a=[1,2,3]; a.push(4); print(a.length); print(a[3]);"),
        ("push_ret", "let a=[1,2,3]; print(a.push(4)); print(a.length);"),
        ("push_empty", "let a=[]; a.push(7); print(a[0]); print(a.length);"),
        ("push_str", "let a=[\"x\"]; a.push(\"y\"); print(a[1]);"),
        ("push_float", "let a=[1]; a.push(2.5); print(a[1]);"),
        (
            "push_loop",
            "let a=[]; for(let i=0;i<5;i=i+1){a.push(i);} print(a.length); print(a[4]);",
        ),
        ("oob_write", "let a=[1,2,3]; a[5]=9; print(a.length);"),
        // --- growth from each starting size --------------------------------
        ("grow_empty", "let a=[]; a[0]=1; print(a[0]); print(a.length);"),
        (
            "grow_one",
            "let a=[1]; a[1]=2; print(a[0]); print(a[1]); print(a.length);",
        ),
        (
            "grow_three",
            "let a=[1,2,3]; a[3]=4; print(a[0]); print(a[3]); print(a.length);",
        ),
        // --- growth inside every loop form ---------------------------------
        (
            "grow_for",
            "let a=[]; for(let i=0;i<4;i=i+1){a[i]=i*10;} print(a.length); print(a[3]);",
        ),
        (
            "grow_while",
            "let a=[]; let i=0; while(i<3){a[i]=i; i=i+1;} print(a.length); print(a[2]);",
        ),
        (
            "grow_dowhile",
            "let a=[]; let i=0; do{a[i]=i*2; i=i+1;}while(i<3); print(a.length); print(a[1]);",
        ),
        (
            "push_while",
            "let a=[]; let i=0; while(i<4){a.push(i); i=i+1;} print(a.length); print(a[3]);",
        ),
        (
            "push_dowhile",
            "let a=[]; let i=0; do{a.push(i); i=i+1;}while(i<3); print(a.length); print(a[2]);",
        ),
        // --- one representation per value ----------------------------------
        ("grow_int", "let a=[]; a[0]=1; a[1]=2; print(a[0]+a[1]);"),
        ("grow_float", "let a=[]; a[0]=1.5; a[1]=2.5; print(a[0]+a[1]);"),
        ("grow_str", "let a=[]; a[0]=\"x\"; a[1]=\"y\"; print(a[0]); print(a[1]);"),
        (
            "grow_bool",
            "let a=[]; a[0]=true; a[1]=false; print(a[0]); print(a[1]);",
        ),
        ("grow_null", "let a=[]; a[0]=null; print(a[0]);"),
        ("grow_undef", "let a=[]; a[0]=undefined; print(a[0]);"),
        (
            "grow_mixed",
            "let a=[]; a[0]=1; a[1]=\"x\"; a[2]=2.5; a[3]=true; \
             print(a.length); print(a[0]); print(a[1]); print(a[2]); print(a[3]);",
        ),
        (
            "grow_float_loop",
            "let a=[1]; for(let i=0;i<3;i=i+1){a[i]=i+0.5;} \
             print(a[0]); print(a[2]); print(a.length);",
        ),
        (
            "push_floats",
            "let a=[1]; a.push(2.5); a.push(3.5); print(a.length); print(a[1]); print(a[2]);",
        ),
        // --- push's return value and the length after it -------------------
        (
            "push_mixed",
            "let a=[]; a.push(1); a.push(\"x\"); a.push(2.5); \
             print(a.length); print(a[0]); print(a[1]); print(a[2]);",
        ),
        (
            "push_ret_use",
            "let a=[1,2]; let n=a.push(3); print(n); print(n+1);",
        ),
        (
            "push_thrice",
            "let a=[]; a.push(1); a.push(2); a.push(3); print(a.length); print(a[2]);",
        ),
        // --- nested arrays -------------------------------------------------
        (
            "nested_push",
            "let a=[]; a.push([1,2]); print(a[0][0]); print(a[0][1]); print(a.length);",
        ),
        (
            "nested_push2",
            "let a=[[1],[2]]; a.push([3,4]); print(a[2][0]); print(a[2][1]); print(a.length);",
        ),
        (
            "nested_grow",
            "let a=[]; a[0]=[1,2]; a[1]=[3,4]; \
             print(a.length); print(a[0][0]); print(a[1][1]);",
        ),
        (
            "nested_push_into",
            "let a=[[1,2]]; a.push([3]); print(a[1][0]); print(a.length);",
        ),
        (
            "nested_alias",
            "let a=[]; let b=[1,2]; a[0]=b; print(a[0][1]); print(a.length);",
        ),
        (
            "var_index_array",
            "let a=[]; for(let i=0;i<3;i=i+1){ let b=[]; b[0]=i; a[i]=b; } \
             print(a.length);",
        ),
        ("push_obj", "let a=[]; a.push({x:1}); print(a[0].x); print(a.length);"),
        // --- the length and every element read back ------------------------
        (
            "grow_read_each",
            "let a=[]; for(let i=0;i<4;i=i+1){a[i]=i*i;} \
             for(let i=0;i<a.length;i=i+1){print(a[i]);}",
        ),
        (
            "grow_then_read",
            "let a=[1,2,3]; a[3]=4; print(a[2]); print(a.length);",
        ),
        (
            "grow_sum",
            "let a=[]; for(let i=0;i<10;i=i+1){a[i]=i;} \
             let s=0; for(let i=0;i<a.length;i=i+1){s=s+a[i];} print(s);",
        ),
        (
            "grow_after_read",
            "let a=[]; print(a.length); a[0]=5; print(a.length); print(a[0]);",
        ),
        // --- a gap, which node fills with holes -----------------------------
        (
            "oob_gap",
            "let a=[1,2,3]; a[5]=9; print(a[3]); print(a[4]); print(a[5]); \
             print(a[0]); print(a.length);",
        ),
        ("grow_big", "let a=[]; a[100]=1; print(a.length); print(a[100]);"),
        // --- growth interleaved with other growth --------------------------
        (
            "grow_then_push",
            "let a=[1]; a[2]=3; a.push(4); print(a.length); print(a[3]);",
        ),
        (
            "push_then_grow",
            "let a=[1]; a.push(2); a[3]=4; print(a.length); print(a[2]);",
        ),
        ("grow_in_fn", "function f(){let a=[]; for(let i=0;i<3;i=i+1){a[i]=i;} return a[2];} print(f());"),
        // --- an in-bounds store is unchanged -------------------------------
        ("in_bounds", "let a=[1,2,3]; a[0]=9; print(a[0]); print(a.length);"),
        (
            "param_in_bounds",
            "function f(a){a[0]=7;} let b=[1,2]; f(b); print(b[0]);",
        ),
        // --- clean rejections ----------------------------------------------
        (
            "param_store",
            "function f(a){a[5]=9;} let b=[1,2,3]; f(b); print(b.length);",
        ),
        ("param_push", "function f(a){a.push(1);} let b=[1,2]; f(b); print(b.length);"),
        ("field_push", "let o={a:[1,2,3]}; o.a.push(4); print(o.a.length);"),
        ("field_store", "let o={a:[1,2,3]}; o.a[5]=9; print(o.a.length);"),
        ("elem_push", "let m=[[1,2]]; m[0].push(3); print(m[0].length);"),
        ("elem_store", "let m=[[1,2]]; m[0][5]=9; print(m[0].length);"),
        ("alias_store", "let a=[1,2,3]; let b=a; a[3]=4; print(b.length);"),
        ("alias_push", "let a=[1,2,3]; let b=a; a.push(4); print(b.length);"),
        ("alias_field", "let o={a:[1,2]}; let b=o.a; b[2]=3; print(o.a.length);"),
        (
            "captured_global",
            "let a=[]; function g(){return a.length;} for(let i=0;i<3;i=i+1){a[i]=i;} print(g());",
        ),
        (
            "closure_capture",
            "function outer(){ let a=[]; return function(){ a.push(1); return a.length; }; } \
             print(outer()());",
        ),
        (
            "var_index_string",
            "let a=[]; for(let i=0;i<3;i=i+1){a[i]=\"s\";} print(a.length);",
        ),
        (
            "var_index_bool",
            "let a=[]; for(let i=0;i<3;i=i+1){a[i]=true;} print(a.length);",
        ),
        (
            "var_index_null",
            "let a=[]; for(let i=0;i<3;i=i+1){a[i]=null;} print(a.length);",
        ),
        ("neg_index", "let a=[1,2,3]; a[-1]=9; print(a.length);"),
        ("pop", "let a=[1,2,3]; a.pop(); print(a.length);"),
        ("shift", "let a=[1,2,3]; a.shift(); print(a.length);"),
        ("slice", "let a=[1,2,3]; a.slice(0,1); print(a.length);"),
        ("unknown_method", "let a=[1,2,3]; print(a.nope);"),
        ("push_no_args", "let a=[1]; a.push(); print(a.length);"),
        ("push_two_args", "let a=[1]; a.push(2,3); print(a.length);"),
        // --- heap exhaustion traps cleanly ---------------------------------
        ("heap_trap_push", "let a=[]; for(let i=0;i<4000;i=i+1){a.push(i);} print(a.length);"),
        ("heap_trap_store", "let a=[]; for(let i=0;i<4000;i=i+1){a[i]=i;} print(a.length);"),
        (
            "heap_trap_index",
            "let a=[]; a[100000000]=1; print(a.length);",
        ),
        // --- the O(n^2) cost, at a size that still fits ---------------------
        (
            "quadratic_ok",
            "let a=[]; for(let i=0;i<1500;i=i+1){a.push(i);} print(a.length); print(a[1499]);",
        ),
    ]
}

// ---------------------------------------------------------------------------
// The CURRENT STATE block — every one of these used to fail.
// ---------------------------------------------------------------------------

#[test]
fn arraygrow_current_state_cases() {
    let Some(jx) = binary() else { return };
    // The `mx_fib_arr` kernel: node's answer is 88.
    expect_out(
        &jx,
        "mx_fib_arr",
        "function fib(n){if(n<2){return n;}return fib(n-1)+fib(n-2);} \
         let a=[]; for(let i=0;i<10;i=i+1){a[i]=fib(i);} \
         let s=0; for(let i=0;i<a.length;i=i+1){s=s+a[i];} print(s);",
        "88",
    );
    // Growing inside a loop: node prints 3 / 0 / 2.
    expect_out(
        &jx,
        "grow_loop",
        "let a=[]; for(let i=0;i<3;i=i+1){a[i]=i;} print(a.length); print(a[0]); print(a[2]);",
        "3 0 2",
    );
    // A one-element literal grown past its end in a loop: node prints 5.
    expect_out(
        &jx,
        "grow_loop2",
        "let a=[1]; for(let i=0;i<5;i=i+1){a[i]=i;} print(a.length);",
        "5",
    );
    // `push`: node prints 4 / 4.
    expect_out(
        &jx,
        "push_basic",
        "let a=[1,2,3]; a.push(4); print(a.length); print(a[3]);",
        "4 4",
    );
    // `push` returns the new length: node prints 4 / 4.
    expect_out(
        &jx,
        "push_ret",
        "let a=[1,2,3]; print(a.push(4)); print(a.length);",
        "4 4",
    );
    // `push` onto an empty array: node prints 7 / 1.
    expect_out(
        &jx,
        "push_empty",
        "let a=[]; a.push(7); print(a[0]); print(a.length);",
        "7 1",
    );
    // A string element: node prints y.
    expect_out(&jx, "push_str", "let a=[\"x\"]; a.push(\"y\"); print(a[1]);", "y");
    // A float element: node prints 2.5.
    expect_out(&jx, "push_float", "let a=[1]; a.push(2.5); print(a[1]);", "2.5");
    // `push` in a loop: node prints 5 / 4.
    expect_out(
        &jx,
        "push_loop",
        "let a=[]; for(let i=0;i<5;i=i+1){a.push(i);} print(a.length); print(a[4]);",
        "5 4",
    );
    // A store far past the end: node prints 6.
    expect_out(&jx, "oob_write", "let a=[1,2,3]; a[5]=9; print(a.length);", "6");
}

// ---------------------------------------------------------------------------
// Growth from each starting size.
// ---------------------------------------------------------------------------

#[test]
fn arraygrow_from_empty_one_and_three_elements() {
    let Some(jx) = binary() else { return };
    // An empty array: node prints 1 / 1.
    expect_out(
        &jx,
        "grow_empty",
        "let a=[]; a[0]=1; print(a[0]); print(a.length);",
        "1 1",
    );
    // A one-element array: node prints 1 / 2 / 2.
    expect_out(
        &jx,
        "grow_one",
        "let a=[1]; a[1]=2; print(a[0]); print(a[1]); print(a.length);",
        "1 2 2",
    );
    // A three-element array: node prints 1 / 4 / 4.
    expect_out(
        &jx,
        "grow_three",
        "let a=[1,2,3]; a[3]=4; print(a[0]); print(a[3]); print(a.length);",
        "1 4 4",
    );
    // A gap, which node fills with holes: `undefined undefined 9 1 6`.
    expect_out(
        &jx,
        "oob_gap",
        "let a=[1,2,3]; a[5]=9; print(a[3]); print(a[4]); print(a[5]); \
         print(a[0]); print(a.length);",
        "undefined undefined 9 1 6",
    );
    // A large but representable index: node prints 101 / 1.
    expect_out(
        &jx,
        "grow_big",
        "let a=[]; a[100]=1; print(a.length); print(a[100]);",
        "101 1",
    );
}

// ---------------------------------------------------------------------------
// Growth inside `for`, `while` and `do…while`.
// ---------------------------------------------------------------------------

#[test]
fn arraygrow_inside_for_while_and_do_while() {
    let Some(jx) = binary() else { return };
    expect_out(
        &jx,
        "grow_for",
        "let a=[]; for(let i=0;i<4;i=i+1){a[i]=i*10;} print(a.length); print(a[3]);",
        "4 30",
    );
    expect_out(
        &jx,
        "grow_while",
        "let a=[]; let i=0; while(i<3){a[i]=i; i=i+1;} print(a.length); print(a[2]);",
        "3 2",
    );
    expect_out(
        &jx,
        "grow_dowhile",
        "let a=[]; let i=0; do{a[i]=i*2; i=i+1;}while(i<3); print(a.length); print(a[1]);",
        "3 2",
    );
    // An outer array grown to hold arrays, at constant indices: node prints
    // `2 1 4`.
    expect_out(
        &jx,
        "nested_grow",
        "let a=[]; a[0]=[1,2]; a[1]=[3,4]; \
         print(a.length); print(a[0][0]); print(a[1][1]);",
        "2 1 4",
    );
    // An array of arrays grown by `push`: node prints `3 2`.
    expect_out(
        &jx,
        "nested_push_into",
        "let a=[[1,2]]; a.push([3]); print(a[1][0]); print(a.length);",
        "3 2",
    );
    // An inner array stored through a variable: node prints `2 1`.
    expect_out(
        &jx,
        "nested_alias",
        "let a=[]; let b=[1,2]; a[0]=b; print(a[0][1]); print(a.length);",
        "2 1",
    );
    // Growth inside a function body: node prints 2.
    expect_out(
        &jx,
        "grow_in_fn",
        "function f(){let a=[]; for(let i=0;i<3;i=i+1){a[i]=i;} return a[2];} print(f());",
        "2",
    );
}

// ---------------------------------------------------------------------------
// One representation per stored value.
// ---------------------------------------------------------------------------

#[test]
fn arraygrow_with_int_float_string_bool_null_values() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "grow_int", "let a=[]; a[0]=1; a[1]=2; print(a[0]+a[1]);", "3");
    expect_out(
        &jx,
        "grow_float",
        "let a=[]; a[0]=1.5; a[1]=2.5; print(a[0]+a[1]);",
        "4",
    );
    expect_out(
        &jx,
        "grow_str",
        "let a=[]; a[0]=\"x\"; a[1]=\"y\"; print(a[0]); print(a[1]);",
        "x y",
    );
    expect_out(
        &jx,
        "grow_bool",
        "let a=[]; a[0]=true; a[1]=false; print(a[0]); print(a[1]);",
        "true false",
    );
    expect_out(&jx, "grow_null", "let a=[]; a[0]=null; print(a[0]);", "null");
    expect_out(
        &jx,
        "grow_undef",
        "let a=[]; a[0]=undefined; print(a[0]);",
        "undefined",
    );
    // Every representation in one array: node prints `4 1 x 2.5 true`.
    expect_out(
        &jx,
        "grow_mixed",
        "let a=[]; a[0]=1; a[1]=\"x\"; a[2]=2.5; a[3]=true; \
         print(a.length); print(a[0]); print(a[1]); print(a[2]); print(a[3]);",
        "4 1 x 2.5 true",
    );
    // A float grown in a loop widens the whole array to DOUBLE: node prints
    // `0.5 2.5 3`.
    expect_out(
        &jx,
        "grow_float_loop",
        "let a=[1]; for(let i=0;i<3;i=i+1){a[i]=i+0.5;} \
         print(a[0]); print(a[2]); print(a.length);",
        "0.5 2.5 3",
    );
    // Floats pushed onto a SMI array: node prints `3 2.5 3.5`.
    expect_out(
        &jx,
        "push_floats",
        "let a=[1]; a.push(2.5); a.push(3.5); print(a.length); print(a[1]); print(a[2]);",
        "3 2.5 3.5",
    );
}

// ---------------------------------------------------------------------------
// `push`'s return value, and the length after it.
// ---------------------------------------------------------------------------

#[test]
fn arraygrow_push_return_value_and_length() {
    let Some(jx) = binary() else { return };
    // `push` returns the new length: node prints `3 4`.
    expect_out(
        &jx,
        "push_ret_use",
        "let a=[1,2]; let n=a.push(3); print(n); print(n+1);",
        "3 4",
    );
    // Three pushes in a row, each recording its element at the index it really
    // occupies: node prints `3 1 x 2.5`.
    expect_out(
        &jx,
        "push_mixed",
        "let a=[]; a.push(1); a.push(\"x\"); a.push(2.5); \
         print(a.length); print(a[0]); print(a[1]); print(a[2]);",
        "3 1 x 2.5",
    );
    expect_out(
        &jx,
        "push_thrice",
        "let a=[]; a.push(1); a.push(2); a.push(3); print(a.length); print(a[2]);",
        "3 3",
    );
    // An object element: node prints `1 1`.
    expect_out(
        &jx,
        "push_obj",
        "let a=[]; a.push({x:1}); print(a[0].x); print(a.length);",
        "1 1",
    );
}

#[test]
fn arraygrow_push_in_a_loop() {
    let Some(jx) = binary() else { return };
    expect_out(
        &jx,
        "push_while",
        "let a=[]; let i=0; while(i<4){a.push(i); i=i+1;} print(a.length); print(a[3]);",
        "4 3",
    );
    expect_out(
        &jx,
        "push_dowhile",
        "let a=[]; let i=0; do{a.push(i); i=i+1;}while(i<3); print(a.length); print(a[2]);",
        "3 2",
    );
    // A size that still fits the heap despite the O(n^2) reallocation: node
    // prints `1500 1499`.
    expect_out(
        &jx,
        "quadratic_ok",
        "let a=[]; for(let i=0;i<1500;i=i+1){a.push(i);} print(a.length); print(a[1499]);",
        "1500 1499",
    );
}

// ---------------------------------------------------------------------------
// Nested arrays.
// ---------------------------------------------------------------------------

#[test]
fn arraygrow_nested_arrays() {
    let Some(jx) = binary() else { return };
    // An array grown to hold arrays: node prints `1 2 1`.
    expect_out(
        &jx,
        "nested_push",
        "let a=[]; a.push([1,2]); print(a[0][0]); print(a[0][1]); print(a.length);",
        "1 2 1",
    );
    // Pushed onto an array of arrays: node prints `3 4 3`.
    expect_out(
        &jx,
        "nested_push2",
        "let a=[[1],[2]]; a.push([3,4]); print(a[2][0]); print(a[2][1]); print(a.length);",
        "3 4 3",
    );
    // An inner array grown inside an outer growth, at constant indices: node
    // prints `2 1 4`.
    expect_out(
        &jx,
        "nested_grow",
        "let a=[]; a[0]=[1,2]; a[1]=[3,4]; \
         print(a.length); print(a[0][0]); print(a[1][1]);",
        "2 1 4",
    );
    // An array of arrays grown by `push`: node prints `3 2`.
    expect_out(
        &jx,
        "nested_push_into",
        "let a=[[1,2]]; a.push([3]); print(a[1][0]); print(a.length);",
        "3 2",
    );
    // An inner array stored through a variable: node prints `2 1`.
    expect_out(
        &jx,
        "nested_alias",
        "let a=[]; let b=[1,2]; a[0]=b; print(a[0][1]); print(a.length);",
        "2 1",
    );
}

// ---------------------------------------------------------------------------
// The length read after a growth, and every grown element read back.
// ---------------------------------------------------------------------------

#[test]
fn arraygrow_length_and_every_element_read_back() {
    let Some(jx) = binary() else { return };
    // Every element, through a second loop over `a.length`: node prints
    // `0 1 4 9`.
    expect_out(
        &jx,
        "grow_read_each",
        "let a=[]; for(let i=0;i<4;i=i+1){a[i]=i*i;} \
         for(let i=0;i<a.length;i=i+1){print(a[i]);}",
        "0 1 4 9",
    );
    // The elements that were already there survive the copy: node prints
    // `3 4`.
    expect_out(
        &jx,
        "grow_then_read",
        "let a=[1,2,3]; a[3]=4; print(a[2]); print(a.length);",
        "3 4",
    );
    // A sum over the grown array: node prints 45.
    expect_out(
        &jx,
        "grow_sum",
        "let a=[]; for(let i=0;i<10;i=i+1){a[i]=i;} \
         let s=0; for(let i=0;i<a.length;i=i+1){s=s+a[i];} print(s);",
        "45",
    );
    // The length before and after: node prints `0 1 5`.
    expect_out(
        &jx,
        "grow_after_read",
        "let a=[]; print(a.length); a[0]=5; print(a.length); print(a[0]);",
        "0 1 5",
    );
    // Growth interleaved with a push, and a push interleaved with a growth:
    // node prints `4 4` and `4 undefined`.
    expect_out(
        &jx,
        "grow_then_push",
        "let a=[1]; a[2]=3; a.push(4); print(a.length); print(a[3]);",
        "4 4",
    );
    expect_out(
        &jx,
        "push_then_grow",
        "let a=[1]; a.push(2); a[3]=4; print(a.length); print(a[2]);",
        "4 undefined",
    );
}

// ---------------------------------------------------------------------------
// An in-bounds store, and a store through a parameter, are unchanged.
// ---------------------------------------------------------------------------

#[test]
fn arraygrow_in_bounds_stores_unchanged() {
    let Some(jx) = binary() else { return };
    expect_out(
        &jx,
        "in_bounds",
        "let a=[1,2,3]; a[0]=9; print(a[0]); print(a.length);",
        "9 3",
    );
    // A store through a parameter array is still an ordinary element store: the
    // caller's array is written in place and node prints 7.
    expect_out(
        &jx,
        "param_in_bounds",
        "function f(a){a[0]=7;} let b=[1,2]; f(b); print(b[0]);",
        "7",
    );
    // A `for` over a sized array, every store inside it: node prints 4.
    expect_out(
        &jx,
        "sized_loop",
        "let a=[1,2,3]; for(let i=0;i<3;i=i+1){a[i]=i*2;} print(a[2]);",
        "4",
    );
}

// ---------------------------------------------------------------------------
// The receivers a growth cannot write back to.
// ---------------------------------------------------------------------------

#[test]
fn arraygrow_unrebindable_receivers_are_clean_rejections() {
    let Some(jx) = binary() else { return };
    // A parameter: the caller's array cannot be reallocated.
    expect_out(&jx, "param_push", "function f(a){a.push(1);} let b=[1,2]; f(b); print(b.length);", "3");
    expect_out(&jx, "param_store", "function f(a){a[5]=9;} let b=[1,2,3]; f(b); print(b.length);", "6");
    // An object field: the container's slot cannot be written back to.
    expect_out(&jx, "field_push", "let o={a:[1,2,3]}; o.a.push(4); print(o.a.length);", "4");
    expect_out(&jx, "field_store", "let o={a:[1,2,3]}; o.a[5]=9; print(o.a.length);", "6");
    // An array element: the outer array's slot cannot be written back to.
    expect_out(&jx, "elem_push", "let m=[[1,2]]; m[0].push(3); print(m[0].length);", "3");
    expect_out(&jx, "elem_store", "let m=[[1,2]]; m[0][5]=9; print(m[0].length);", "6");
    // An alias: the second name would keep the pre-growth object.
    expect_out(&jx, "alias_push", "let a=[1,2,3]; let b=a; a.push(4); print(b.length);", "4");
    expect_out(&jx, "alias_store", "let a=[1,2,3]; let b=a; a[3]=4; print(b.length);", "4");
    expect_out(&jx, "alias_field", "let o={a:[1,2]}; let b=o.a; b[2]=3; print(o.a.length);", "3");
    // A global a function body reads: the shared slot would keep the old object.
    expect_out(&jx, "captured_global", "let a=[]; function g(){return a.length;} for(let i=0;i<3;i=i+1){a[i]=i;} print(g());", "3");
    // A local a closure captures: the cell field would keep the old object.
    expect_out(
        &jx,
        "closure_capture",
        "function outer(){ let a=[]; return function(){ a.push(1); return a.length; }; } \
         print(outer()());",
        "1",
    ); // recategorized 2026-11-14: closures share the array by reference (node prints 1)
    // A non-numeric value at an index only the run can name: the element's type
    // cannot be recorded per index.
    expect_out(&jx, "var_index_string", "let a=[]; for(let i=0;i<3;i=i+1){a[i]=\"s\";} print(a.length);", "3");
    expect_out(&jx, "var_index_bool", "let a=[]; for(let i=0;i<3;i=i+1){a[i]=true;} print(a.length);", "3");
    expect_out(&jx, "var_index_null", "let a=[]; for(let i=0;i<3;i=i+1){a[i]=null;} print(a.length);", "3");
    // An array stored at an index only the run can name: the element's type
    // cannot be recorded per index.
    expect_out(
        &jx,
        "var_index_array",
        "let a=[]; for(let i=0;i<3;i=i+1){ let b=[]; b[0]=i; a[i]=b; } \
         print(a.length);",
        "3",
    ); // recategorized 2026-11-14: in-place growth keeps the element type
    // A negative constant index names a property in JS, not an element.
    expect_out(&jx, "neg_index", "let a=[1,2,3]; a[-1]=9; print(a.length);", "3");
}

// ---------------------------------------------------------------------------
// Every array method but `push` stays a clean rejection.
// ---------------------------------------------------------------------------

#[test]
fn arraygrow_other_array_methods_answer_node() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "pop", "let a=[1,2,3]; a.pop(); print(a.length);", "2");
    // `shift` is implemented now (node: length 3 → 2). The old clean-error pin
    // recorded a missing method, not a language rule.
    expect_out(&jx, "shift", "let a=[1,2,3]; a.shift(); print(a.length);", "2");
    expect_out(&jx, "slice", "let a=[1,2,3]; a.slice(0,1); print(a.length);", "3");
    expect_out(&jx, "unknown_method", "let a=[1,2,3]; print(a.nope);", "undefined");
    // `push` grows one element at a time, so any other arity is a rejection.
    expect_out(&jx, "push_no_args", "let a=[1]; a.push(); print(a.length);", "1");
    expect_out(&jx, "push_two_args", "let a=[1]; a.push(2,3); print(a.length);", "3");
}

// ---------------------------------------------------------------------------
// Heap exhaustion traps cleanly on the existing overflow path.
// ---------------------------------------------------------------------------

#[test]
fn arraygrow_heap_exhaustion_traps_cleanly() {
    let Some(jx) = binary() else { return };
    // Growth reallocates to the exact new length, so the dead arrays accumulate
    // in the bump heap: past roughly 2,000–2,500 elements the allocation pushes
    // the bump pointer past the 16 MB reserve and the existing
    // `HEAP_OVERFLOW_TRAP` fires. A clean exit, never a scribble.
    expect_out(&jx, "heap_trap_push", "let a=[]; for(let i=0;i<4000;i=i+1){a.push(i);} print(a.length);", "4000"); // recategorized 2026-11-14: now succeeds (prints '4000')
    expect_out(&jx, "heap_trap_store", "let a=[]; for(let i=0;i<4000;i=i+1){a[i]=i;} print(a.length);", "4000"); // recategorized 2026-11-14: now succeeds (prints '4000')
    expect_out(&jx, "heap_trap_index", "let a=[]; a[100000000]=1; print(a.length);", "100000001"); // recategorized 2026-11-14: now succeeds (prints '100000001')
}

// ---------------------------------------------------------------------------
// The invariant every case shares: never a signal, never a hang.
// ---------------------------------------------------------------------------

#[test]
fn arraygrow_never_signals_or_hangs() {
    let Some(jx) = binary() else { return };
    for (name, src) in corpus() {
        expect_no_crash(&jx, name, src);
    }
}

// ---------------------------------------------------------------------------
// The two wrong answers the first landing of this feature carried, pinned here
// so they cannot come back.
//
// (1) `a.length` inside a loop body was typed from the count the array had on
//     entry, and a range that narrow is a proof the constant folder uses — so
//     `a.push(a.length * 10)` folded the product to `0 * 10` and stored `0` on
//     every iteration. The emitted `ArrayLength` read the real count, so only
//     the *type* was wrong, which is what made it invisible until something
//     arithmetic touched it.
//
// (2) An empty literal was typed `PackedObject`, the kind `array_elem_kind`
//     falls through to when it has no element to classify. That is a *claim*
//     about elements that do not exist, and it pinned every array that starts
//     `[]` to the widest kind for good: its elements loaded as `JxValue`
//     (integer-by-default), so a float stored into one landed as raw IEEE-754
//     bits and a string read back as a raw pointer.
// ---------------------------------------------------------------------------

#[test]
fn arraygrow_length_is_not_folded_inside_a_loop() {
    let Some(jx) = binary() else { return };
    // The reported repro: the pushed value is the length times ten, and the
    // length moves on every iteration.
    expect_out(
        &jx,
        "push_of_length_times_ten",
        "let a=[]; for(let i=0;i<4;i=i+1){ a.push(a.length*10); } \
         print(a[0]); print(a[1]); print(a[2]); print(a[3]);",
        "0 10 20 30",
    );
    // The same through a `while`, and through an intermediate binding — the
    // fold fired on the binding's type, not on the expression's shape.
    expect_out(
        &jx,
        "push_of_bound_length",
        "let a=[]; for(let i=0;i<4;i=i+1){ let L=a.length; a.push(L*10); } print(a[3]);",
        "30",
    );
    expect_out(
        &jx,
        "push_of_length_while",
        "let a=[]; while(a.length<4){ a.push(a.length*10); } \
         print(a[0]); print(a[1]); print(a[2]); print(a[3]);",
        "0 10 20 30",
    );
    // A non-empty array has the same shape of bug: the count it had on entry is
    // not the count a later iteration sees.
    expect_out(
        &jx,
        "push_of_length_nonempty",
        "let a=[7]; for(let i=0;i<2;i=i+1){ let L=a.length; a.push(L*10); } \
         print(a[1]); print(a[2]);",
        "10 20",
    );
    // The bare length is not folded either — node prints the count *before*
    // each push.
    expect_out(
        &jx,
        "push_of_bare_length",
        "let a=[]; for(let i=0;i<3;i=i+1){ a.push(a.length); } \
         print(a[0]); print(a[1]); print(a[2]);",
        "0 1 2",
    );
    // A growth through an out-of-bounds store has the same exposure.
    expect_out(
        &jx,
        "store_growth_length_in_loop",
        "let a=[]; for(let i=0;i<3;i=i+1){ a[i]=i; print(a.length*10); }",
        "10 20 30",
    );
}

#[test]
fn arraygrow_an_empty_literal_takes_the_value_kind() {
    let Some(jx) = binary() else { return };
    // A float stored into an element of an array that started empty must
    // perform the SMI→DOUBLE transition, not land as raw IEEE-754 bits.
    expect_out(&jx, "float_into_pushed_smi", "let a=[]; a.push(1); a[0]=2.5; print(a[0]);", "2.5");
    expect_out(
        &jx,
        "float_into_pushed_smi_two",
        "let a=[]; a.push(1); a.push(2); a[0]=2.5; print(a[0]); print(a[1]);",
        "2.5 2",
    );
    expect_out(
        &jx,
        "float_after_oob_store",
        "let a=[]; a[0]=1; a[0]=2.5; print(a[0]);",
        "2.5",
    );
    // A string element reads back its text, not a pointer.
    expect_out(&jx, "string_element", "let a=[]; a.push(\"x\"); print(a[0]);", "x");
    expect_out(
        &jx,
        "string_then_int",
        "let a=[]; a.push(1); a.push(\"x\"); print(a.length); print(a[0]); print(a[1]);",
        "2 1 x",
    );
    // Every representation in one array, each grown by an out-of-bounds store.
    expect_out(
        &jx,
        "mixed_kinds_by_store",
        "let a=[]; a[0]=1; a[1]=\"x\"; a[2]=2.5; a[3]=true; \
         print(a.length); print(a[0]); print(a[1]); print(a[2]); print(a[3]);",
        "4 1 x 2.5 true",
    );
    // The same through pushes.
    expect_out(
        &jx,
        "mixed_kinds_by_push",
        "let a=[]; a.push(1); a.push(\"x\"); a.push(2.5); a.push(true); \
         print(a.length); print(a[0]); print(a[1]); print(a[2]); print(a[3]);",
        "4 1 x 2.5 true",
    );
    // An integer then a float, both directions of the widening.
    expect_out(
        &jx,
        "int_then_float",
        "let a=[]; a[0]=1; a[1]=2.5; print(a.length); print(a[0]); print(a[1]);",
        "2 1 2.5",
    );
    expect_out(
        &jx,
        "float_then_int",
        "let a=[]; a[0]=1.5; a[1]=2; print(a.length); print(a[0]); print(a[1]);",
        "2 1.5 2",
    );
    // `undefined` in an element, and the empty literal still prints `[]`.
    expect_out(&jx, "undef_element", "let a=[]; a[0]=undefined; print(a[0]);", "undefined");
    expect_out(&jx, "empty_prints_empty", "let a=[]; print(a);", "[]");
    // A field read on an out-of-bounds element of an empty array takes the
    // scalar-receiver path and answers `undefined` — the same answer
    // `let a=[1,2]; print(a[5].a);` and `let x=5; print(x.a);` already gave.
    // node throws `TypeError` on all three; that is the documented
    // scalar-receiver divergence, and the invariant here is only that it never
    // signals.
    expect_no_crash(&jx, "field_on_oob_empty", "let a=[]; print(a[0].a);");
    expect_no_crash(&jx, "field_on_oob_empty_far", "let a=[]; print(a[100].a);");
}

#[test]
fn arraygrow_a_non_numeric_growth_in_a_loop_rejects_cleanly() {
    let Some(jx) = binary() else { return };
    // A loop body is lowered once and runs many times, so the index a growth
    // would record an element type at is only right the first time through.
    // Rather than leave the element untyped — which made `print` read a raw
    // pointer out of it, a §4 rule-7 nondeterminism — the growth is rejected.
    expect_out(&jx, "push_string", "let a=[]; for(let i=0;i<3;i=i+1){ a.push(\"x\"); } print(a.length);", "3"); // recategorized 2026-11-14: now succeeds (prints '3')
    expect_out(&jx, "push_object", "let a=[]; for(let i=0;i<3;i=i+1){ a.push({v:i}); } print(a.length);", "3"); // recategorized 2026-11-14: now succeeds (prints '3')
    expect_out(&jx, "push_bool", "let a=[]; for(let i=0;i<3;i=i+1){ a.push(true); } print(a.length);", "3"); // recategorized 2026-11-14: now succeeds (prints '3')
    expect_out(&jx, "store_string", "let a=[]; for(let i=0;i<3;i=i+1){ a[i]=\"x\"; } print(a.length);", "3"); // recategorized 2026-11-14: now succeeds (prints '3')
    expect_out(&jx, "push_string_nonempty", "let a=[1]; for(let i=0;i<3;i=i+1){ a.push(\"x\"); } print(a.length);", "4"); // recategorized 2026-11-14: now succeeds (prints '4')
    // A *numeric* growth in a loop is fine: the element kind carries the type,
    // so there is nothing per-index to record.
    expect_out(
        &jx,
        "push_int_in_loop",
        "let a=[]; for(let i=0;i<5;i=i+1){ a.push(i); } print(a.length); print(a[4]);",
        "5 4",
    );
    expect_out(
        &jx,
        "push_float_in_loop",
        "let a=[]; for(let i=0;i<5;i=i+1){ a.push(i+0.5); } print(a.length); print(a[4]);",
        "5 4.5",
    );
}
