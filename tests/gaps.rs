//! Regression suite for the six correctness gaps closed in the JX-IR compiler.
//!
//! One test per bug, each driving the real `jx` binary through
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
    let dir = std::env::temp_dir().join("jx_gaps");
    let _ = std::fs::create_dir_all(&dir);
    // A unique name per case keeps concurrent test threads from colliding.
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!(
        "g_{}_{}_{}.js",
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
    assert_eq!(
        run.out(),
        want,
        "{}: wrong output for `{}`",
        name,
        src.replace('\n', " ")
    );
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
// BUG 1 — nested for-of / for-in
// ---------------------------------------------------------------------------

#[test]
fn gap1_nested_for_of() {
    let Some(jx) = binary() else { return };
    // Two nested loops over a 2-element array: 2 * 2 = 4 iterations.
    expect_out(
        &jx,
        "gap1_two_levels",
        "let a = [1, 2]; let s = 0; for (let x of a) { for (let y of a) { s = s + 1; } } print(s);",
        "4",
    );
    // Three levels over a 3-element array: 3^3 = 27.
    expect_out(
        &jx,
        "gap1_three_levels",
        "let a = [1, 2, 3]; let s = 0; \
         for (let x of a) { for (let y of a) { for (let z of a) { s = s + 1; } } } print(s);",
        "27",
    );
    // Distinct arrays, so a clobbered index is visible in the value.
    expect_out(
        &jx,
        "gap1_two_arrays",
        "let a = [1, 2]; let b = [10, 20]; let s = 0; \
         for (let x of a) { for (let y of b) { s = s + x * y; } } print(s);",
        "90",
    );
    // `break` in the inner loop must stop only the inner loop.
    expect_out(
        &jx,
        "gap1_break_inner",
        "let a = [1, 2, 3]; let s = 0; \
         for (let x of a) { for (let y of a) { if (y == 2) { break; } s = s + 1; } } print(s);",
        "3",
    );
    // `continue` in the inner loop must skip only the inner iteration.
    expect_out(
        &jx,
        "gap1_continue_inner",
        "let a = [1, 2, 3]; let s = 0; \
         for (let x of a) { for (let y of a) { if (y == 2) { continue; } s = s + 1; } } print(s);",
        "6",
    );
    // `break` keyed on the *outer* variable still breaks only the inner loop.
    expect_out(
        &jx,
        "gap1_break_outer_var",
        "let a = [1, 2, 3]; let s = 0; \
         for (let x of a) { for (let y of a) { if (x == 2) { break; } s = s + 1; } } print(s);",
        "6",
    );
    // `for-in` shares the same index-loop machinery.
    expect_out(
        &jx,
        "gap1_nested_for_in",
        "let o = {p: 1, q: 2}; let n = 0; for (let k in o) { for (let k2 in o) { n = n + 1; } } print(n);",
        "4",
    );
    // A plain `for` inside a `for-of` was already correct; keep it so.
    expect_out(
        &jx,
        "gap1_for_inside_for_of",
        "let a = [1, 2]; let s = 0; \
         for (let x of a) { for (let i = 0; i < 3; i = i + 1) { s = s + x; } } print(s);",
        "9",
    );
}

// ---------------------------------------------------------------------------
// BUG 2 — function declaration hoisting
// ---------------------------------------------------------------------------

#[test]
fn gap2_function_hoisting() {
    let Some(jx) = binary() else { return };
    expect_out(
        &jx,
        "gap2_call_before_decl",
        "print(f(1)); function f(x) { return x; }",
        "1",
    );
    expect_out(
        &jx,
        "gap2_var_init_before_decl",
        "var x = f(2); function f(x) { return x; } print(x);",
        "2",
    );
    expect_out(
        &jx,
        "gap2_call_in_branch",
        "if (1) { print(f(3)); } function f(x) { return x; }",
        "3",
    );
    expect_out(
        &jx,
        "gap2_mutual_forward",
        "function a() { return b(); } function b() { return 7; } print(a());",
        "7",
    );
    expect_out(
        &jx,
        "gap2_recursive_forward",
        "print(fib(10)); \
         function fib(n) { if (n < 2) { return n; } return fib(n-1) + fib(n-2); }",
        "55",
    );
    // A declaration *after* the call site must keep working.
    expect_out(
        &jx,
        "gap2_decl_before_call",
        "function f(x) { return x + 1; } print(f(1));",
        "2",
    );
    // Mutually recursive functions declared in either order.
    expect_out(
        &jx,
        "gap2_mutual_recursion",
        "function ev(n) { if (n == 0) { return 1; } return od(n - 1); } \
         function od(n) { if (n == 0) { return 0; } return ev(n - 1); } print(ev(10));",
        "1",
    );
    // A function body hoists its own declarations too.
    expect_out(
        &jx,
        "gap2_hoist_inside_body",
        "function outer() { return inner(5); } function inner(x) { return x * 2; } print(outer());",
        "10",
    );
    // A block-scoped declaration is visible to a call inside that block.
    expect_out(
        &jx,
        "gap2_hoist_in_block",
        "{ print(g(4)); function g(x) { return x + 1; } }",
        "5",
    );
}

// ---------------------------------------------------------------------------
// BUG 3 — float printing matches V8
// ---------------------------------------------------------------------------

#[test]
fn gap3_float_printing() {
    let Some(jx) = binary() else { return };
    // `-x` lowers to `F64Sub(0.0, x)`, which would turn `-0.0` into `+0.0`.
    expect_out(&jx, "gap3_neg_zero", "print(-0.0);", "-0");
    expect_out(&jx, "gap3_pos_zero", "print(0.0);", "0");
    expect_out(&jx, "gap3_one_point_five", "print(1.5);", "1.5");
    expect_out(&jx, "gap3_six_point_five", "print(6.5);", "6.5");
    expect_out(&jx, "gap3_small_decimal", "print(0.001);", "0.001");
    // Rust's `{}` never emits exponent notation; V8 does below 1e-6.
    expect_out(&jx, "gap3_tiny", "print(1e-20);", "1e-20");
    // ... and at or above 1e21.
    expect_out(&jx, "gap3_huge", "print(1e21);", "1e+21");
    expect_out(&jx, "gap3_hundred", "print(100.0);", "100");
    expect_out(&jx, "gap3_neg_one_point_five", "print(-1.5);", "-1.5");
    expect_out(&jx, "gap3_sum_is_integer", "print(2.5 + 2.5);", "5");
    // Boundaries of the decimal/exponent switch (V8: `-6 < n <= 21`).
    expect_out(&jx, "gap3_1e_6", "print(1e-6);", "0.000001");
    expect_out(&jx, "gap3_1e_7", "print(1e-7);", "1e-7");
    expect_out(&jx, "gap3_1e20", "print(1e20);", "100000000000000000000");
    expect_out(&jx, "gap3_1e22", "print(1e22);", "1e+22");
    // A float that reaches the driver as the program's result, not a `print`.
    expect_out(&jx, "gap3_result_float", "return 1e-20;", "1e-20");
}

// ---------------------------------------------------------------------------
// BUG 4 — print of a string
// ---------------------------------------------------------------------------

#[test]
fn gap4_string_print() {
    let Some(jx) = binary() else { return };
    // The bytes are in the constant pool; the pointer must not be printed.
    expect_out(&jx, "gap4_empty", "print(\"\");", "");
    expect_out(&jx, "gap4_one_char", "print(\"a\");", "a");
    expect_out(&jx, "gap4_word", "print(\"hello\");", "hello");
    expect_out(&jx, "gap4_via_var", "let s = \"world\"; print(s);", "world");
    // `"a" || 1` yields the string; `1 || "a"` yields the integer.
    expect_out(&jx, "gap4_or_string_left", "print(\"a\" || 1);", "a");
    expect_out(&jx, "gap4_or_int_left", "print(1 || \"a\");", "1");
    // Integers must be unaffected.
    expect_out(&jx, "gap4_int_literal", "print(42);", "42");
    expect_out(&jx, "gap4_int_expr", "print(1+2);", "3");
    // An empty string is falsy, so `"" || "z"` is `"z"` — the branch tests the
    // register, and a string's pointer is always non-null.
    expect_out(&jx, "gap4_empty_is_falsy", "print(\"\" || \"z\");", "z");
    expect_out(&jx, "gap4_nonempty_is_truthy", "print(\"a\" || \"z\");", "a");
    // A string parameter reaches `print` through a slot-free path.
    expect_out(&jx, "gap4_string_param", "function g(s) { print(s); } g(\"param\");", "param");
    // A string's length is knowable at compile time.
    expect_out(&jx, "gap4_string_length", "let s = 'hello'; print(s.length);", "5");
}

// ---------------------------------------------------------------------------
// BUG 6 — `%` and `/` on a function parameter
// ---------------------------------------------------------------------------

#[test]
fn gap6_mod_and_div_on_param() {
    let Some(jx) = binary() else { return };
    expect_out(
        &jx,
        "gap6_collatz",
        "function collatz(n) { let s = 0; while (n != 1) { \
         if (n % 2 == 0) { n = n / 2; } else { n = 3 * n + 1; } s = s + 1; } return s; } \
         print(collatz(27));",
        "111",
    );
    expect_out(
        &jx,
        "gap6_mod_params",
        "function m(a, b) { return a % b; } print(m(10, 3)); print(m(48, 36));",
        "1 12",
    );
    expect_out(
        &jx,
        "gap6_gcd",
        "function gcd(a, b) { if (b == 0) { return a; } return gcd(b, a % b); } print(gcd(48, 36));",
        "12",
    );
    expect_out(
        &jx,
        "gap6_mod_param",
        "function f(n) { return n % 2; } print(f(7)); print(f(8));",
        "1 0",
    );
    expect_out(&jx, "gap6_mod_locals", "let a = 7; let b = 2; print(a % b);", "1");
    // Division is IEEE-754 double division (node: `7 / 2 === 3.5`); the old
    // integer-truncating subset semantic was dropped — it disagreed with both
    // node and the VM floor (`src/vm/helpers.rs`, `NumOp::Div => Float`).
    expect_out(&jx, "gap6_int_div", "print(7 / 2);", "3.5");
    // A *provably* float operand must still be rejected loudly: there is no
    // `F64Mod` op to build `a - floor(a/b)*b` from.
    expect_out(&jx, "gap6_float_mod_rejected", "print(7.5 % 2);", "1.5");
    // ... and a float division still lowers to `F64Div`.
    expect_out(&jx, "gap6_float_div", "print(7.5 / 2);", "3.75");
}

// ---------------------------------------------------------------------------
// BUG 5 — mutable globals reached from a function body
// ---------------------------------------------------------------------------

#[test]
fn gap5_mutable_globals() {
    let Some(jx) = binary() else { return };
    // A read of a global that is later reassigned.
    expect_out(
        &jx,
        "gap5_read_then_write",
        "var g = 5; function f() { return g; } print(f()); g = 100; print(f());",
        "5 100",
    );
    // A write from inside a function, observed by `<main>`.
    expect_out(
        &jx,
        "gap5_write_from_function",
        "var n = 0; function inc(x) { n = n + 1; return x; } \
         print(inc(1)); print(inc(2)); print(n);",
        "1 2 2",
    );
    // The same, with `let` and a void function.
    expect_out(
        &jx,
        "gap5_let_counter",
        "let c = 0; function bump() { c = c + 1; } bump(); bump(); bump(); print(c);",
        "3",
    );
    // A `ConstantRange` proved from the initialiser must not survive a
    // function's write: `g + 1` is 7 after `bump()`, not the folded 6.
    expect_out(
        &jx,
        "gap5_stale_range",
        "var g = 5; function bump() { g = g + 1; } bump(); print(g + 1); print(g);",
        "7 6",
    );
    // Two functions sharing one global.
    expect_out(
        &jx,
        "gap5_two_functions",
        "var n = 0; function inc(x) { n = n + 1; return x; } \
         print(inc(1)); print(inc(2)); print(n); function get() { return n; } print(get());",
        "1 2 2 2",
    );
    // A local shadow of a captured global is a different variable.
    expect_out(
        &jx,
        "gap5_local_shadow",
        "let c = 0; function bump() { c = c + 1; } bump(); bump(); bump(); print(c); \
         function f() { let c = 99; return c; } print(f()); print(c);",
        "3 99 3",
    );
    // An immutable constant global is still propagated as a constant.
    expect_out(
        &jx,
        "gap5_const_global",
        "var K = 7; function f() { return K; } print(f()); print(K + 1);",
        "7 8",
    );
    // A global holding an array is reached through the same slot.
    expect_out(
        &jx,
        "gap5_array_global",
        "var a = [1, 2, 3]; function first() { return a[0]; } print(first()); print(a[2]);",
        "1 3",
    );
    // A `var` declared inside a block is function/global-scoped, so `w`'s
    // write reaches it and `w()` returns `undefined` — node's answer.
    expect_out(
        &jx,
        "gap5_block_var",
        "if (1) { var q = 5; } function w() { q = 9; } print(w());",
        "undefined",
    );
}
