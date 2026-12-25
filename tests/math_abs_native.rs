//! `Math.abs` (and the rest of the `Math` lane that lowers the same way) must
//! answer the exact JS number on the native tier, not the IEEE-754 bit pattern
//! of the answer.
//!
//! The regression these tests pin: a `Math` builtin is *expanded* during
//! lowering, and the expansion picks an integer arm or a double arm from the
//! argument's static type. A parameter reached through a recursive call is the
//! case that used to be mis-typed — the argument join of `F64` with the
//! recursive `JxValue` settles on `JxValue`, which the integer arm accepted
//! even though the register holds a double at run time:
//!
//! ```text
//! function f(x, n){ if (n <= 0) return Math.abs(x); return f(x, n-1); }
//! print(f(-5, 2));      // native: 4617315517961601024   vm: 5
//! ```
//!
//! `4617315517961601024` is the bit pattern of `5.0`. The negation arm negated
//! *as a double* (it has to, so that `-0` keeps its sign) while the result was
//! typed and printed as an integer, so the bits leaked out as the "answer".
//! The fix declines the whole lane for an argument whose representation is not
//! statically known, and cross-checks the lowering's own result type against
//! the type the call site publishes to consumers; either disagreement is a
//! clean fallback to the bytecode VM, never a wrong answer.
//!
//! Every expected value below was taken from the same binary's
//! `--tier=vm-only` run (the bytecode VM is the reference) and agrees with node
//! v22.23.3 running the identical source. The binary is located via
//! `CARGO_TARGET_DIR`; when it is absent every test prints `SKIP` and returns,
//! so `cargo test` never fails merely because the binary was not built.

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
    let dir = std::env::temp_dir().join("jx_math_abs_native");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!(
        "ma_{}_{}_{}.js",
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
    let run = spawn(jx, &path, tier);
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

fn spawn(jx: &Path, path: &Path, tier: Option<&str>) -> Run {
    let mut cmd = Command::new(jx);
    if let Some(t) = tier {
        cmd.arg(format!("--tier={}", t));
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
// The regression
// ---------------------------------------------------------------------------

#[test]
fn abs_on_a_parameter_is_the_number_not_its_bits() {
    let Some(jx) = binary() else { return };
    // The exact program from the report. The recursive call makes the
    // parameter's static type the join of `F64` and `JxValue`, and the native
    // tier used to expand `Math.abs` through its integer arm and print the
    // double's bits.
    let src = "function f(x, n){ if (n <= 0) return Math.abs(x); return f(x, n-1); }\n\
               print(f(-5, 2));";
    expect_vm(&jx, "abs_param_rec_int", src, "5");
    expect_every_tier(&jx, "abs_param_rec_int", src, "5");

    let src = "function f(x, n){ if (n <= 0) return Math.abs(x); return f(x, n-1); }\n\
               print(f(-2.5, 2));";
    expect_vm(&jx, "abs_param_rec_float", src, "2.5");
    expect_every_tier(&jx, "abs_param_rec_float", src, "2.5");

    // Both signs, and the result through a binding rather than straight into
    // `print`, so the call-site type is consulted in a second place too.
    let src = "function f(x, n){ if (n <= 0) return Math.abs(x); return f(x, n-1); }\n\
               var a = f(-5, 2);\n\
               var b = f(5, 2);\n\
               print(a, b, f(-3.5, 1), f(3.5, 1));";
    expect_vm(&jx, "abs_param_rec_both", src, "5 5 3.5 3.5");
    expect_every_tier(&jx, "abs_param_rec_both", src, "5 5 3.5 3.5");
}

#[test]
fn abs_of_a_computed_integer_is_the_number_not_its_bits() {
    let Some(jx) = binary() else { return };
    // The shapes the `final_net2` suite exercises. Every operand here is a
    // *non-constant* integer — a parameter, a loop expression, a field, an
    // array element — which is exactly what the integer arm used to mishandle:
    // `-x` was lowered as a double (an i32 cannot carry `-0`), so the negated
    // arm was `F64` while the other arm was an integer and the raw bits won.
    let cases: &[(&str, &str, &str)] = &[
        ("param_one", "function f(x){ return Math.abs(x); } print(f(-7));", "7"),
        (
            "param_two",
            "function f(x){ return Math.abs(x); } print(f(-3)); print(f(3));",
            "3 3",
        ),
        (
            "loop",
            "let s=0; for(let i=0;i<5;i=i+1){ s=s+Math.abs(i-2); } print(s);",
            "6",
        ),
        (
            "loop2",
            "let s=0; for(let i=0;i<4;i=i+1){ s=s+Math.abs(i-1); } print(s);",
            "4",
        ),
        ("field", "let o={v:-9}; print(Math.abs(o.v));", "9"),
        ("elem", "var a=[-4]; print(Math.abs(a[0]));", "4"),
        (
            "class_field",
            "class A { constructor(){ this.n=-5; } } class B extends A { } \
             let b=new B(); print(Math.abs(b.n));",
            "5",
        ),
    ];
    for &(name, src, want) in cases {
        expect_vm(&jx, name, src, want);
        expect_every_tier(&jx, name, src, want);
    }
}

#[test]
fn abs_battery_is_exact_on_every_tier() {
    let Some(jx) = binary() else { return };
    let src = "print(Math.abs(-5), Math.abs(5), Math.abs(-0), Math.abs(NaN), \
               Math.abs(-Infinity), Math.abs(3.5), Math.abs(-3.5));";
    expect_vm(&jx, "abs_battery", src, "5 5 0 NaN Infinity 3.5 3.5");
    expect_every_tier(&jx, "abs_battery", src, "5 5 0 NaN Infinity 3.5 3.5");
}

#[test]
fn abs_of_negative_zero_is_positive_zero() {
    let Some(jx) = binary() else { return };
    // `Math.abs(-0)` is `+0`, so `1 / Math.abs(-0)` is `Infinity`, not `-Infinity`.
    let src = "print(Math.abs(-0)); print(1/Math.abs(-0));";
    expect_vm(&jx, "abs_neg_zero", src, "0 Infinity");
    expect_every_tier(&jx, "abs_neg_zero", src, "0 Infinity");
}

#[test]
fn abs_coerces_its_argument_like_node() {
    let Some(jx) = binary() else { return };
    let src = "print(Math.abs(\"7\"), Math.abs(\"-2.5\"), Math.abs(true), \
               Math.abs(false), Math.abs(null), Math.abs(undefined), Math.abs());";
    expect_vm(&jx, "abs_coercions", src, "7 2.5 1 0 0 NaN NaN");
    expect_every_tier(&jx, "abs_coercions", src, "7 2.5 1 0 0 NaN NaN");
}

#[test]
fn abs_of_a_bigint_throws_a_type_error() {
    let Some(jx) = binary() else { return };
    let src = "try { print(Math.abs(10n)); } catch (e) { print(\"THROW \" + e.constructor.name); }";
    expect_vm(&jx, "abs_bigint", src, "THROW TypeError");
    expect_every_tier(&jx, "abs_bigint", src, "THROW TypeError");
}

// ---------------------------------------------------------------------------
// The rest of the lane lowers the same way — same bug class, same guard
// ---------------------------------------------------------------------------

#[test]
fn sign_battery_is_exact_on_every_tier() {
    let Some(jx) = binary() else { return };
    let src = "print(Math.sign(-5), Math.sign(5), Math.sign(-0), Math.sign(NaN), \
               Math.sign(-3.5), Math.sign(-Infinity), Math.sign(0), Math.sign(\"3\"));";
    // node v22.24.0 prints `-0` for `Math.sign(-0)` (console.log keeps the
    // sign); `String(-0)` is "0", so the old pin recorded ToString output.
    // tests/final_net.rs (t1_wa_math_sign_neg0, hunt_178) and
    // tests/final_net2.rs (m_sign_neg0) already pin `-0`.
    expect_vm(&jx, "sign_battery", src, "-1 1 -0 NaN -1 -1 0 1");
    expect_every_tier(&jx, "sign_battery", src, "-1 1 -0 NaN -1 -1 0 1");

    // Through the recursive parameter, where the argument is untyped.
    let src = "function f(x, n){ if (n <= 0) return Math.sign(x); return f(x, n-1); }\n\
               print(f(-2.5, 2), f(2.5, 2), f(0, 1), f(NaN, 1));";
    expect_vm(&jx, "sign_param_rec", src, "-1 1 0 NaN");
    expect_every_tier(&jx, "sign_param_rec", src, "-1 1 0 NaN");
}

#[test]
fn min_max_rounding_and_pow_are_exact_on_every_tier() {
    let Some(jx) = binary() else { return };
    let src = "print(Math.min(-2.5, -1), Math.max(-2.5, -1), Math.floor(-2.5), \
               Math.ceil(-2.5), Math.round(-2.5), Math.trunc(-2.5), Math.pow(-2.5, 2));";
    expect_vm(&jx, "lane_direct", src, "-2.5 -1 -3 -2 -2 -2 6.25");
    expect_every_tier(&jx, "lane_direct", src, "-2.5 -1 -3 -2 -2 -2 6.25");

    // The same calls on the untyped recursive parameter.
    let src = "function mn(x, n){ if (n <= 0) return Math.min(x, -1); return mn(x, n-1); }\n\
               function mx(x, n){ if (n <= 0) return Math.max(x, -1); return mx(x, n-1); }\n\
               function fl(x, n){ if (n <= 0) return Math.floor(x); return fl(x, n-1); }\n\
               function ce(x, n){ if (n <= 0) return Math.ceil(x); return ce(x, n-1); }\n\
               function ro(x, n){ if (n <= 0) return Math.round(x); return ro(x, n-1); }\n\
               function tr(x, n){ if (n <= 0) return Math.trunc(x); return tr(x, n-1); }\n\
               function pw(x, n){ if (n <= 0) return Math.pow(x, 2); return pw(x, n-1); }\n\
               print(mn(-2.5,2), mx(-2.5,2), fl(-2.5,2), ce(-2.5,2), ro(-2.5,2), \
               tr(-2.5,2), pw(-2.5,2));";
    expect_vm(&jx, "lane_param_rec", src, "-2.5 -1 -3 -2 -2 -2 6.25");
    expect_every_tier(&jx, "lane_param_rec", src, "-2.5 -1 -3 -2 -2 -2 6.25");
}

// ---------------------------------------------------------------------------
// The invariants the whole tier split rests on
// ---------------------------------------------------------------------------

#[test]
fn no_tier_ever_prints_a_float_bit_pattern() {
    let Some(jx) = binary() else { return };
    // The bit patterns the native tier used to print: 5.0, 3.0, -2.5, plus the
    // value the recursive shape leaked.
    const BITS: [&str; 4] = [
        "4617315517961601024",  // 5.0
        "4613937818241073152",  // 3.0
        "-4610560118520545280", // -2.5
        "4886403396673732608",  // the recursive shape's observed leak
    ];
    let src = "function f(x, n){ if (n <= 0) return Math.abs(x); return f(x, n-1); }\n\
               function s(x, n){ if (n <= 0) return Math.sign(x); return s(x, n-1); }\n\
               function m(x, n){ if (n <= 0) return Math.min(x, -1); return m(x, n-1); }\n\
               print(f(-5, 2), f(5, 2), f(-2.5, 2), f(2.5, 2), s(-2.5, 2), m(-2.5, 2));";
    for tier in [None, Some("hybrid"), Some("vm-only"), Some("metal-only"), Some("legacy-native-only")] {
        let run = run(&jx, src, tier);
        let label = tier.unwrap_or("default");
        match &run.outcome {
            Outcome::Ok => {
                for b in BITS {
                    assert!(
                        !run.stdout.contains(b),
                        "[tier {}]: printed the float bit pattern {} — {}",
                        label,
                        b,
                        run.describe()
                    );
                }
                assert_eq!(
                    run.out(),
                    "5 5 2.5 2.5 -1 -2.5",
                    "[tier {}]: wrong answer for `{}`",
                    label,
                    src.replace('\n', " ")
                );
            }
            Outcome::Err(_) => {}
            Outcome::Signal(_) | Outcome::Hang => {
                panic!("[tier {}]: {}", label, run.describe())
            }
        }
    }
}

#[test]
fn default_tier_is_byte_identical_to_the_vm_and_deterministic() {
    let Some(jx) = binary() else { return };
    let src = "function f(x, n){ if (n <= 0) return Math.abs(x); return f(x, n-1); }\n\
               function s(x, n){ if (n <= 0) return Math.sign(x); return s(x, n-1); }\n\
               print(f(-5, 2), f(-2.5, 2), f(0, 1), f(NaN, 1), f(-Infinity, 1));\n\
               print(s(-5, 2), s(-0, 1), s(NaN, 1));\n\
               print(Math.abs(-0), 1/Math.abs(-0), Math.abs(\"7\"), Math.abs(true));\n\
               print(Math.min(-2.5, -1), Math.floor(-2.5), Math.round(-2.5), Math.pow(-2.5, 2));";
    let vm = run(&jx, src, Some("vm-only"));
    assert!(matches!(vm.outcome, Outcome::Ok), "vm-only: {}", vm.describe());
    let default = run(&jx, src, None);
    assert!(matches!(default.outcome, Outcome::Ok), "default: {}", default.describe());
    assert_eq!(
        default.stdout,
        vm.stdout,
        "the default tier must print exactly what the bytecode VM prints"
    );
    // Deterministic: the same program, the same tier, the same bytes.
    let again = run(&jx, src, None);
    assert!(matches!(again.outcome, Outcome::Ok), "default rerun: {}", again.describe());
    assert_eq!(again.stdout, default.stdout, "the default tier is not deterministic");
}
