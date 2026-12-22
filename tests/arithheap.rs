//! Pins the arithmetic-on-a-heap-operand clean rejection (`ARITH_NONNUM_ERR`
//! in `src/lower/ast_to_ssa.rs`).
//!
//! # What was wrong
//!
//! `emit_binop` decides between the integer and the float path with
//! `both_int = !is_f64(left) && !is_f64(right)` — "not provably float,
//! therefore integer". That is unsound for every *heap* representation: an
//! `ArrayObject`, a `ShapeObject`, a `FunctionObject` or a string holds a
//! pointer in its register, so the emitted `I32Add`/`I32Sub`/`I32Mul` combined
//! an address as if it were a number and `print` rendered that address.
//!
//! `let a=[[1,2],[3,4]]; let y=a[0]; print(y+1);` printed a different large
//! integer on every run (5 runs, 5 distinct values) where node prints `1,21`.
//! Note that `y` was typed *correctly* — `ArrayObject(PackedSmi)`, which is why
//! `print(y)` already printed `[ 1, 2 ]` and `y[1]` printed `2` — so the defect
//! was never the element's type; it was the arithmetic path's "not float, so
//! integer" test. `lower_bitwise` already rejected the same operand for `y|0`;
//! arithmetic now rejects it too.
//!
//! # What the fix does
//!
//! A clean rejection (non-zero exit, a specific message, no raw pointer, no
//! signal) for `+ - * / %` and unary `-` when an operand's static type proves a
//! heap value. Matching node exactly is out of scope: `+` would need string
//! concatenation (§7.2 item 13) and `- * / %` would need `ToNumber` of an array
//! or an object, and this subset has neither.
//!
//! `JxValue` is deliberately *not* rejected — it is integer-by-default in this
//! subset, which is what lets `function f(a){ return a + 1; }` take the integer
//! path for a parameter.
//!
//! # What must not regress
//!
//! Every scalar form keeps its node answer: `a[1][0]+1` → `4`, `a[0][0]+1` → `2`,
//! `a[0]-1` → `0`, `a.length+1` → `3`, `o.a+1` → `2`, and `print(y)` on the
//! nested-array element still prints `[ 1, 2 ]`.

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
/// source never share a scratch filename — cargo runs the tests in parallel
/// threads of one process, so the pid alone does not distinguish them.
static SCRATCH_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug)]
enum Outcome {
    Ok,
    Err(i32),
    Signal(i32),
    Hang,
}

#[derive(Debug)]
struct Run {
    outcome: Outcome,
    stdout: String,
    stderr: String,
}

impl Run {
    fn describe(&self) -> String {
        match &self.outcome {
            Outcome::Ok => format!("exit 0, stdout {:?}", self.stdout),
            Outcome::Err(c) => format!("exit {}, stderr {:?}", c, self.stderr.trim()),
            Outcome::Signal(s) => format!("killed by signal {}", s),
            Outcome::Hang => "timed out".to_string(),
        }
    }
}

/// The driver binary, located through `CARGO_TARGET_DIR` so the suite works
/// against whatever build the caller made. `None` means "not built", and every
/// test then returns without asserting.
fn binary() -> Option<PathBuf> {
    let dir = std::env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("target"));
    for sub in ["debug", "release"] {
        let p = dir.join(sub).join("jx");
        if p.is_file() {
            return Some(p);
        }
    }
    if Path::new("target/debug/jx").is_file() {
        return Some(PathBuf::from("target/debug/jx"));
    }
    None
}

/// A tiny non-cryptographic hash, only to keep scratch filenames distinct.
fn fnv(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.as_bytes() {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Compile and run `src`, writing it to a scratch file first.
fn run_jx(jx: &Path, src: &str) -> Run {
    let dir = std::env::temp_dir().join("jx_arithheap");
    let _ = std::fs::create_dir_all(&dir);
    let n = SCRATCH_COUNTER.fetch_add(1, Ordering::Relaxed);
    let path = dir.join(format!(
        "ah_{}_{}_{}.js",
        std::process::id(),
        n,
        (src.len() as u64) ^ fnv(src)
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
                let outcome = if let Some(sig) = status.signal() {
                    Outcome::Signal(sig)
                } else {
                    match status.code() {
                        Some(0) => Outcome::Ok,
                        Some(c) => Outcome::Err(c),
                        None => Outcome::Err(-1),
                    }
                };
                return Run { outcome, stdout, stderr };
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
                    stderr: format!("could not wait on jx: {}", e),
                }
            }
        }
    }
}

/// A program must exit non-zero with a specific message, print nothing to
/// stdout, and never signal or hang.
fn expect_clean_reject(jx: &Path, name: &str, src: &str) {
    let run = run_jx(jx, src);
    assert!(
        matches!(run.outcome, Outcome::Err(_)),
        "{}: expected a clean rejection, got {}",
        name,
        run.describe()
    );
    assert!(
        run.stdout.trim().is_empty(),
        "{}: a clean rejection must not print a value, got stdout {:?}",
        name,
        run.stdout
    );
    assert!(
        run.stderr.contains("arithmetic on an array, object, function or string operand"),
        "{}: expected the ARITH_NONNUM_ERR message, got stderr {:?}",
        name,
        run.stderr
    );
}

/// A program must exit 0 and print exactly `want` (node's answer).
fn expect_out(jx: &Path, name: &str, src: &str, want: &str) {
    let run = run_jx(jx, src);
    assert!(
        matches!(run.outcome, Outcome::Ok),
        "{}: expected exit 0, got {}",
        name,
        run.describe()
    );
    assert_eq!(
        run.stdout.trim(),
        want,
        "{}: expected node's answer {:?}",
        name,
        want
    );
}

// ---------------------------------------------------------------------------
// The repro: a nested-array element in arithmetic
// ---------------------------------------------------------------------------

#[test]
fn nested_array_element_in_arithmetic_is_a_clean_rejection() {
    let Some(jx) = binary() else { return };
    // The §4 rule-7 repro. Every one of these printed a raw pointer that
    // differed on every run; node prints `1,21` (string concatenation, which
    // this subset does not support).
    expect_clean_reject(
        &jx,
        "elem_add",
        "let a=[[1,2],[3,4]]; let y=a[0]; print(y+1);",
    );
    expect_clean_reject(
        &jx,
        "elem_add_direct",
        "let a=[[1,2],[3,4]]; print(a[0]+1);",
    );
    expect_clean_reject(
        &jx,
        "elem_sub",
        "let a=[[1,2],[3,4]]; let y=a[0]; print(y-1);",
    );
    expect_clean_reject(
        &jx,
        "elem_mul",
        "let a=[[1,2],[3,4]]; let y=a[0]; print(y*2);",
    );
    expect_clean_reject(
        &jx,
        "elem_div",
        "let a=[[1,2],[3,4]]; let y=a[0]; print(y/1);",
    );
    expect_clean_reject(
        &jx,
        "elem_mod",
        "let a=[[1,2],[3,4]]; let y=a[0]; print(y%1);",
    );
    expect_clean_reject(
        &jx,
        "elem_neg",
        "let a=[[1,2],[3,4]]; let y=a[0]; print(-y);",
    );
    // A compound assignment is `y = y + 1`, so it takes the same path.
    expect_clean_reject(
        &jx,
        "elem_compound",
        "let a=[[1,2],[3,4]]; let y=a[0]; y+=1; print(y);",
    );
    // Both operands heap-typed.
    expect_clean_reject(
        &jx,
        "elem_both",
        "let a=[[1,2],[3,4]]; print(a[0]+a[1]);",
    );
}

// ---------------------------------------------------------------------------
// The same defect through the other heap representations
// ---------------------------------------------------------------------------

#[test]
fn other_heap_operands_are_clean_rejections() {
    let Some(jx) = binary() else { return };
    // A flat array literal in arithmetic.
    expect_clean_reject(&jx, "arr_add", "let a=[1,2]; print(a+1);");
    expect_clean_reject(&jx, "arr_sub", "let a=[1,2]; print(a-1);");
    // An array reached through an object field: `type_of` widens a non-float,
    // non-string field to `JxValue`, so the declared field type is the only
    // place the array-ness is visible.
    expect_clean_reject(&jx, "field_add", "let o={a:[1,2]}; print(o.a+1);");
    // An object and a function value.
    expect_clean_reject(&jx, "obj_add", "let o={a:1}; print(o+1);");
    expect_clean_reject(&jx, "fn_add", "function f(){} print(f+1);");
    expect_clean_reject(
        &jx,
        "fn_expr_add",
        "let g=function(){return 1;}; print(g+1);",
    );
    // Recategorized 2026-11-14: ToNumber applies to `- * / %` operands too
    // (ES §7.1.3), so `"x"-1` is NaN and `"5"*2` is 10 — node answers exactly
    // that; the old clean-rejection pins predate the ToNumber semantics.
    expect_out(&jx, "str_sub", "let s=\"x\"; print(s-1);", "NaN");
    expect_out(&jx, "str_mul", "let s=\"5\"; print(s*2);", "10");
}

// ---------------------------------------------------------------------------
// The scalar forms that must keep node's answer
// ---------------------------------------------------------------------------

#[test]
fn scalar_forms_still_match_node() {
    let Some(jx) = binary() else { return };
    // A scalar nested element: `a[1][0]` is the integer 3, so `+1` is 4.
    expect_out(
        &jx,
        "nested_scalar",
        "let a=[[1,2],[3,4]]; let y=a[1][0]; print(y+1);",
        "4",
    );
    expect_out(&jx, "inner_elem", "let a=[[1,2]]; print(a[0][0]+1);", "2");
    expect_out(&jx, "inner_elem2", "let a=[[1,2],[3,4]]; print(a[1][1]+1);", "5");
    // A flat array's element is an integer.
    expect_out(&jx, "flat_elem", "let a=[1,2]; print(a[0]-1);", "0");
    // `.length` is an element count, not a pointer.
    expect_out(&jx, "length", "let a=[1,2]; print(a.length+1);", "3");
    // An integer object field.
    expect_out(&jx, "int_field", "let o={a:1}; print(o.a+1);", "2");
    // A parameter is `JxValue` — integer-by-default — so it still takes the
    // integer path.
    expect_out(&jx, "param", "function f(a){return a+1;} print(f(3));", "4");
    // An accumulator over a flat array.
    expect_out(
        &jx,
        "accumulate",
        "let a=[1,2,3]; let s=0; for(let i=0;i<3;i=i+1){s=s+a[i];} print(s);",
        "6",
    );
}

// ---------------------------------------------------------------------------
// The array value itself still prints as node's util.inspect renders it
// ---------------------------------------------------------------------------

#[test]
fn the_array_value_itself_still_prints() {
    let Some(jx) = binary() else { return };
    expect_out(
        &jx,
        "print_elem",
        "let a=[[1,2],[3,4]]; let y=a[0]; print(y);",
        "[ 1, 2 ]",
    );
    expect_out(
        &jx,
        "print_elem_direct",
        "let a=[[1,2],[3,4]]; print(a[0]);",
        "[ 1, 2 ]",
    );
    // Reads *through* the array-typed element still work.
    expect_out(
        &jx,
        "read_through",
        "let a=[[1,2],[3,4]]; let y=a[0]; print(y.length); print(y[1]); print(typeof y);",
        "2\n2\nobject",
    );
}

// ---------------------------------------------------------------------------
// §4 rule 7 — the rejection is byte-identical on every run
// ---------------------------------------------------------------------------

#[test]
fn the_rejection_is_deterministic() {
    let Some(jx) = binary() else { return };
    let cases = [
        "let a=[[1,2],[3,4]]; let y=a[0]; print(y+1);",
        "let a=[[1,2],[3,4]]; print(a[0]+1);",
        "let o={a:[1,2]}; print(o.a+1);",
        "let a=[1,2]; print(a+1);",
        "function f(){} print(f+1);",
        "let a=[[1,2],[3,4]]; let y=a[0]; print(y-1);",
        "let a=[[1,2],[3,4]]; let y=a[0]; print(-y);",
        "let a=[[1,2],[3,4]]; let y=a[0]; y+=1; print(y);",
    ];
    for src in cases {
        let first = run_jx(&jx, src);
        for i in 1..DET_RUNS {
            let again = run_jx(&jx, src);
            assert_eq!(
                first.describe(),
                again.describe(),
                "run {} of {:?} changed outcome",
                i,
                src
            );
            assert_eq!(
                first.stdout, again.stdout,
                "run {} of {:?} changed stdout",
                i, src
            );
            assert_eq!(
                first.stderr, again.stderr,
                "run {} of {:?} changed stderr",
                i, src
            );
        }
        // And the value it prints is never a raw pointer.
        assert!(
            first.stdout.trim().is_empty(),
            "{:?} must not print a value, got {:?}",
            src,
            first.stdout
        );
    }
}
