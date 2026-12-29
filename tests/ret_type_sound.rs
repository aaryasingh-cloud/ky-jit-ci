//! The general return-type / parameter-type fixed point must never let a value
//! cross a function boundary in a representation the other side does not read.
//!
//! The regression these tests pin (`src/lower/ast_to_ssa.rs`):
//!
//! ```text
//! function f(x, n){ if (n <= 0) return x; return f(x, n-1); }
//! print(f(-2.5, 2));      // native: -4610560118520545280   vm: -2.5
//! ```
//!
//! `-4610560118520545280` is the raw IEEE-754 bit pattern of `-2.5` read as a
//! signed 64-bit integer. `param_types` is the join of every call site's
//! argument type, and the recursive call passes the parameter itself — which is
//! still the integer-by-default `JxValue` on the pass that first types it — so
//! the join settles at `JxValue` instead of climbing to the `F64` the outer
//! call site proves. The callee then reads the double's bits as an integer, its
//! return type says "integer", and the caller prints the bits. The same shape
//! breaks a string or an object parameter (a pointer printed as a number) and a
//! float return joined with a non-float one (`F64 ⊔ JxValue` is `JxValue`).
//!
//! The fix is the one the `Math` lane already uses (`math_result_ty` /
//! `same_math_repr`): the settled proof must agree with the representation that
//! actually crosses the boundary, and a disagreement is a clean decline to the
//! bytecode VM — never a different answer. Every expectation below was taken
//! from the same binary's `--tier=vm-only` run (the bytecode VM is the
//! correctness floor) and agrees with node v22.24.0 running the identical
//! source. The binary is located via `CARGO_TARGET_DIR`; when it is absent
//! every test prints `SKIP` and returns, so `cargo test` never fails merely
//! because the binary was not built.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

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

    /// True when the native lowering refused this program and the driver fell
    /// back (the per-function or whole-unit decline it prints on stderr).
    fn declined(&self) -> bool {
        self.stderr.contains("JX-NATIVE-DECLINED")
            || self.stderr.contains("JX-GRANULAR-FALLBACK")
            || self.stderr.contains("fallback:")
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

fn binary() -> Option<PathBuf> {
    let b = find_binary();
    if b.is_none() {
        println!("SKIP: jx binary not found");
    }
    b
}

/// Compile and run `src` on `tier` (`None` = the driver's default tier),
/// writing it to a scratch file first.
fn run(jx: &Path, src: &str, tier: Option<&str>) -> Run {
    run_with(jx, src, tier, false)
}

/// As `run`, with the driver's tier trace (`JX_TRACE_TIER=1`) enabled, so a
/// native decline is visible on stderr. The trace goes to stderr only; stdout
/// stays the program's own output.
fn run_traced(jx: &Path, src: &str) -> Run {
    run_with(jx, src, None, true)
}

fn run_with(jx: &Path, src: &str, tier: Option<&str>, trace: bool) -> Run {
    let dir = std::env::temp_dir().join("jx_ret_type_sound");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!(
        "rt_{}_{}_{}.js",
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
    let run = spawn(jx, &path, tier, trace);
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

fn spawn(jx: &Path, path: &Path, tier: Option<&str>, trace: bool) -> Run {
    let mut cmd = Command::new(jx);
    if let Some(t) = tier {
        cmd.arg(format!("--tier={}", t));
    }
    if trace {
        cmd.env("JX_TRACE_TIER", "1");
    }
    let mut child = match cmd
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
                let read = |s: Option<std::process::ChildStdout>| {
                    s.map(|mut s| {
                        use std::io::Read;
                        let mut b = String::new();
                        let _ = s.read_to_string(&mut b);
                        b
                    })
                    .unwrap_or_default()
                };
                let stdout = read(child.stdout.take());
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

/// Exit 0 printing exactly `want` on one tier.
fn expect_tier(jx: &Path, tier: Option<&str>, name: &str, src: &str, want: &str) {
    let run = run(jx, src, tier);
    assert!(
        matches!(run.outcome, Outcome::Ok),
        "{} [tier {}]: expected exit 0 printing `{}`, got {}",
        name,
        tier.unwrap_or("default"),
        want,
        run.describe()
    );
    assert_eq!(
        run.out(),
        want,
        "{} [tier {}]: wrong output for `{}`",
        name,
        tier.unwrap_or("default"),
        src.replace('\n', " ")
    );
}

/// The reference: the bytecode VM, which is the correctness floor.
fn expect_vm(jx: &Path, name: &str, src: &str, want: &str) {
    expect_tier(jx, Some("vm-only"), name, src, want);
}

/// Every tier that must produce the exact JS answer: the default (hybrid)
/// driver, an explicit hybrid, and the bytecode VM. `metal-only` and
/// `legacy-native-only` may decline a program they cannot represent — that is
/// a clean non-zero exit — but when they do run it, the answer must still be
/// exact, and no tier may ever signal or hang.
fn expect_every_tier(jx: &Path, name: &str, src: &str, want: &str) {
    for tier in [None, Some("hybrid"), Some("vm-only")] {
        expect_tier(jx, tier, name, src, want);
    }
    for tier in ["metal-only", "legacy-native-only"] {
        let run = run(jx, src, Some(tier));
        match &run.outcome {
            Outcome::Ok => assert_eq!(
                run.out(),
                want,
                "{} [tier {}]: ran but answered wrongly for `{}`",
                name,
                tier,
                src.replace('\n', " ")
            ),
            // A clean decline: the driver reports why and exits non-zero.
            Outcome::Err(_) => {}
            Outcome::Signal(_) | Outcome::Hang => {
                panic!("{} [tier {}]: {}", name, tier, run.describe())
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The regression: a recursive parameter carries its own representation
// ---------------------------------------------------------------------------

#[test]
fn recursive_return_of_a_parameter_is_the_number_not_its_bits() {
    let Some(jx) = binary() else { return };
    // The exact program from the report.
    let src = "function f(x, n){ if (n <= 0) return x; return f(x, n-1); }\n\
               print(f(-2.5, 2));";
    expect_vm(&jx, "ret_param_rec", src, "-2.5");
    expect_every_tier(&jx, "ret_param_rec", src, "-2.5");

    // The same value produced by arithmetic, and through a binding rather than
    // straight into `print`, so the call-site type is consulted twice.
    let src = "function f(x, n){ if (n <= 0) return x * 1.0; return f(x, n-1); }\n\
               var y = f(-2.5, 2);\n\
               print(y);";
    expect_vm(&jx, "ret_param_rec_mul", src, "-2.5");
    expect_every_tier(&jx, "ret_param_rec_mul", src, "-2.5");

    // The parameter is used arithmetically inside the callee, where reading the
    // double's bits as an integer produced a third, unrelated number.
    let src = "function f(x, n){ if (n <= 0) return x * 2; return f(x, n-1); }\n\
               print(f(-2.5, 2));";
    expect_vm(&jx, "ret_param_rec_arith", src, "-5");
    expect_every_tier(&jx, "ret_param_rec_arith", src, "-5");

    // An accumulator: the recursive result is added to the parameter.
    let src = "function sum(x, n){ if (n <= 0) return 0.0; return x + sum(x, n-1); }\n\
               print(sum(1.5, 4));";
    expect_vm(&jx, "ret_param_rec_sum", src, "6");
    expect_every_tier(&jx, "ret_param_rec_sum", src, "6");

    // Deep recursion, so the type reaches the caller through many frames.
    let src = "function f(x, n){ if (n <= 0) return x; return f(x, n-1); }\n\
               print(f(-2.5, 100));";
    expect_vm(&jx, "ret_param_rec_deep", src, "-2.5");
    expect_every_tier(&jx, "ret_param_rec_deep", src, "-2.5");

    // The value arrives from an array element and from a field, both of which
    // are doubles in their own right.
    let src = "var a = [-2.5, 1.5];\n\
               function f(x, n){ if (n <= 0) return x; return f(x, n-1); }\n\
               print(f(a[0], 2)); print(f(a[1], 1));";
    expect_vm(&jx, "ret_param_rec_elem", src, "-2.5 1.5");
    expect_every_tier(&jx, "ret_param_rec_elem", src, "-2.5 1.5");

    let src = "var o = {v: -3.5};\n\
               function f(x, n){ if (n <= 0) return x; return f(x, n-1); }\n\
               print(f(o.v, 2));";
    expect_vm(&jx, "ret_param_rec_field", src, "-3.5");
    expect_every_tier(&jx, "ret_param_rec_field", src, "-3.5");
}

#[test]
fn recursive_return_battery_is_exact_on_every_tier() {
    let Some(jx) = binary() else { return };
    // int, float, mixed, NaN, -0, string, object, mutual recursion.
    let cases: &[(&str, &str, &str)] = &[
        (
            "battery_int",
            "function f(x, n){ if (n <= 0) return x; return f(x, n-1); }\n\
             print(f(3, 2)); print(f(-7, 1));",
            "3 -7",
        ),
        (
            "battery_float",
            "function f(x, n){ if (n <= 0) return x; return f(x, n-1); }\n\
             print(f(-2.5, 2)); print(f(1.5, 3));",
            "-2.5 1.5",
        ),
        (
            "battery_mixed_sites",
            "function f(x){ return x; }\n\
             print(f(3)); print(f(-2.5));",
            "3 -2.5",
        ),
        (
            "battery_nan",
            "function f(x, n){ if (n <= 0) return x; return f(x, n-1); }\n\
             print(f(0/0, 2));",
            "NaN",
        ),
        (
            // `1/x` rather than `x`, so `-0` is observed as a sign rather than
            // through the driver's float formatting.
            "battery_neg_zero",
            "function f(x, n){ if (n <= 0) return x; return f(x, n-1); }\n\
             print(1/f(-0, 1)); print(1/f(0, 1));",
            "-Infinity Infinity",
        ),
        (
            "battery_infinities",
            "function f(x, n){ if (n <= 0) return x; return f(x, n-1); }\n\
             print(f(1/0, 1)); print(f(0/0, 1));",
            "Infinity NaN",
        ),
        (
            "battery_string_return",
            "function f(n){ if (n <= 0) return \"done\"; return f(n-1); }\n\
             print(f(2));",
            "done",
        ),
        (
            "battery_object_return",
            "function f(n){ if (n <= 0) return {a: 1}; return f(n-1); }\n\
             print(f(2).a);",
            "1",
        ),
        (
            "battery_mutual",
            "function g(x, n){ if (n <= 0) return x; return f(x, n-1); }\n\
             function f(x, n){ if (n <= 0) return x; return g(x, n-1); }\n\
             print(f(-2.5, 2));",
            "-2.5",
        ),
        (
            "battery_deep",
            "function f(x, n){ if (n <= 0) return x; return f(x, n-1); }\n\
             print(f(-2.5, 100));",
            "-2.5",
        ),
        (
            // A float bound inside the callee, never passed in: this shape
            // already typed correctly and must keep compiling natively.
            "battery_local_float",
            "function f(n){ if (n <= 0) { let v = -2.5; return v; } return f(n-1); }\n\
             print(f(2));",
            "-2.5",
        ),
        (
            "battery_bool_null",
            "function f(x, n){ if (n <= 0) return x; return f(x, n-1); }\n\
             print(f(true, 1)); print(f(null, 1));",
            "true null",
        ),
    ];
    for &(name, src, want) in cases {
        expect_vm(&jx, name, src, want);
        expect_every_tier(&jx, name, src, want);
    }
}

// ---------------------------------------------------------------------------
// The return side: a float joined with a non-float return
// ---------------------------------------------------------------------------

#[test]
fn a_float_return_joined_with_a_non_float_return_is_never_the_bits() {
    let Some(jx) = binary() else { return };
    // `F64 ⊔ ShapeObject` is `JxValue`, which the caller prints as an integer.
    let src = "function g(x){ if (x) return -2.5; return {a: 1}; }\n\
               print(g(1));";
    expect_vm(&jx, "ret_mix_object", src, "-2.5");
    expect_every_tier(&jx, "ret_mix_object", src, "-2.5");

    // A conditional float return with the implicit `undefined` completion on
    // the other path: the sentinel used to be printed as `5e-324`.
    let src = "function h(x){ if (x) return -2.5; }\n\
               print(h(1)); print(h(0));";
    expect_vm(&jx, "ret_mix_undefined", src, "-2.5 undefined");
    expect_every_tier(&jx, "ret_mix_undefined", src, "-2.5 undefined");

    // A string return joined with a scalar one is the same class, and was
    // already rejected; keep it pinned so the guard cannot regress.
    let src = "function f(x){ if (x) return \"s\"; return 1; }\n\
               print(f(1)); print(f(0));";
    expect_vm(&jx, "ret_mix_string", src, "s 1");
    expect_every_tier(&jx, "ret_mix_string", src, "s 1");

    // An integer return joined with an integer return is uniform: the result
    // must stay exact and must keep compiling natively.
    let src = "function f(x){ if (x > 0) return 1; return -1; }\n\
               print(f(1)); print(f(0));";
    expect_vm(&jx, "ret_uniform_int", src, "1 -1");
    expect_every_tier(&jx, "ret_uniform_int", src, "1 -1");
}

// ---------------------------------------------------------------------------
// The fix must not over-decline: integer recursion keeps its native code
// ---------------------------------------------------------------------------

#[test]
fn integer_recursion_still_compiles_natively() {
    let Some(jx) = binary() else { return };
    // The kernel shape. Nothing here involves a non-integer representation, so
    // the boundary check must leave it alone — the pinned-set/perf contract
    // depends on these compiling.
    for (name, src) in [
        (
            "int_rec",
            "function f(x, n){ if (n <= 0) return x; return f(x, n-1); }\n\
             print(f(3, 2)); print(f(3, 2) + 1);",
        ),
        (
            "fib_shape",
            "function fib(n){ if (n < 2) { return n; } return fib(n-1) + fib(n-2); }\n\
             print(fib(12));",
        ),
        (
            "float_loop",
            "let s = 0.0;\n\
             for (let i = 0; i < 10; i = i + 1) { s = s + i * 1.5; }\n\
             print(s);",
        ),
    ] {
        // Traced, so a decline (if any) shows up on stderr rather than
        // passing silently.
        let run = run_traced(&jx, src);
        assert!(
            matches!(run.outcome, Outcome::Ok),
            "{}: expected exit 0, got {}",
            name,
            run.describe()
        );
        assert!(
            !run.declined(),
            "{}: an all-integer (or all-double) program must not decline; stderr `{}`",
            name,
            run.stderr.trim()
        );
    }
    // The exact answers, so a decline cannot hide a wrong one.
    let src = "function fib(n){ if (n < 2) { return n; } return fib(n-1) + fib(n-2); }\n\
               print(fib(20));";
    expect_every_tier(&jx, "fib20", src, "6765");
}
