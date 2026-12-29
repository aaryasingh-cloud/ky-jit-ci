//! ECMAScript `%` on doubles — the exact truncated remainder, on every tier.
//!
//! `%` with a double operand needs the IEEE-754 *truncated* remainder, which is
//! C `fmod`: the result takes the dividend's sign, `|result| < |divisor|`, a
//! zero divisor or an infinite dividend answers NaN, an infinite divisor
//! answers the dividend, and the value is exact. The textbook expansion
//! `a - trunc(a/b)*b` is not that value — the quotient is rounded, so the
//! product does not cancel — and it disagrees with node on roughly half of all
//! fractional divisors.
//!
//! Every expected line below was taken from **node v22.24.0** on the identical
//! source (node is never spawned from this suite). The cases are chosen to
//! cover what a `%` implementation gets wrong when it is not `fmod`:
//! fractional divisors, negative divisors, both zeros, both infinities, NaN,
//! the largest and smallest finite doubles, a quotient too large to complete in
//! one `fprem`, and a dividend whose remainder is a *signed* zero.
//!
//! The suite drives the real `jx` binary on every tier, so it holds whichever
//! way the program is executed: a tier that declines the double remainder and
//! falls back to the verified VM, or a tier that compiles it natively (the x87
//! `fprem` sequence). It is a *value* gate, not a code-path gate — the codegen
//! itself is pinned by `backend::x86_64`'s `test_execute_f64_mod_*` unit tests.
//!
//! The binary is located via `CARGO_TARGET_DIR`; when it is absent every test
//! prints `SKIP` and returns, so `cargo test` never fails merely because the
//! binary was not built.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Wall-clock budget per program.
const TIMEOUT: Duration = Duration::from_secs(30);
/// Poll granularity while waiting for the child.
const POLL: Duration = Duration::from_millis(5);

/// The tiers this suite exercises, in the order they are reported.
///
/// `default` means "no `--tier` flag", i.e. whatever the driver picks — the
/// one that matters for a user.
const TIERS: [&str; 4] = ["default", "hybrid", "vm-only", "reference-only"];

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

/// What a run produced. A signal is a failure of the hard constraint ("no
/// SIGSEGV/SIGABRT"), never an acceptable outcome.
struct Run {
    signal: Option<i32>,
    code: Option<i32>,
    stdout: String,
    stderr: String,
    hang: bool,
}

impl Run {
    /// stdout with each line trimmed and the lines joined by one space.
    fn out(&self) -> String {
        self.stdout
            .lines()
            .map(|l| l.trim_end())
            .collect::<Vec<_>>()
            .join(" ")
    }

    fn describe(&self) -> String {
        if self.hang {
            return format!("HANG: still running after {}s", TIMEOUT.as_secs());
        }
        if let Some(sig) = self.signal {
            return format!("killed by signal {sig} — CRASH");
        }
        let first = self.stderr.lines().next().unwrap_or("").trim().to_string();
        format!("exited {:?} ({}), printed `{}`", self.code, first, self.out())
    }
}

fn run_tier(jx: &Path, src: &str, tier: &str) -> Run {
    let dir = std::env::temp_dir().join("jx_float_mod_tiers");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!("fm_{}_{}_{}.js", std::process::id(), n, src.len()));
    if std::fs::write(&path, src).is_err() {
        return Run {
            signal: None,
            code: Some(-1),
            stdout: String::new(),
            stderr: "could not write scratch file".to_string(),
            hang: false,
        };
    }

    let mut cmd = Command::new(jx);
    if tier != "default" {
        cmd.arg(format!("--tier={tier}"));
    }
    cmd.arg(&path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            let _ = std::fs::remove_file(&path);
            return Run {
                signal: None,
                code: Some(-1),
                stdout: String::new(),
                stderr: format!("could not spawn jx: {e}"),
                hang: false,
            };
        }
    };

    let start = Instant::now();
    let run = loop {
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
                break Run {
                    signal: status.signal(),
                    code: status.code(),
                    stdout,
                    stderr,
                    hang: false,
                };
            }
            Ok(None) => {
                if start.elapsed() > TIMEOUT {
                    let _ = child.kill();
                    let _ = child.wait();
                    break Run {
                        signal: None,
                        code: None,
                        stdout: String::new(),
                        stderr: String::new(),
                        hang: true,
                    };
                }
                std::thread::sleep(POLL);
            }
            Err(e) => {
                break Run {
                    signal: None,
                    code: Some(-1),
                    stdout: String::new(),
                    stderr: format!("wait failed: {e}"),
                    hang: false,
                };
            }
        }
    };
    let _ = std::fs::remove_file(&path);
    run
}

/// Run `src` on every tier and require each tier to print exactly `want`
/// (one expected line per printed line, in order).
fn assert_every_tier(jx: &Path, name: &str, src: &str, want: &str) {
    for tier in TIERS {
        let run = run_tier(jx, src, tier);
        assert!(
            run.signal.is_none(),
            "{name} [{tier}]: {}", run.describe()
        );
        assert!(!run.hang, "{name} [{tier}]: {}", run.describe());
        assert_eq!(
            run.out(),
            want,
            "{name} [{tier}]: wrong answer — {}",
            run.describe()
        );
    }
}

/// The broad battery: forty node-verified answers, one per `print`.
///
/// `r(a, b)` prints `1 / (a % b)` so a *signed* zero is observable as
/// `Infinity` against `-Infinity` — this binary prints `-0` as `0`, and the
/// sign of a zero remainder is the part of `%` a naive implementation loses.
const BATTERY: &str = r#"
function m(a, b) { return a % b; }
function r(a, b) { return 1 / m(a, b); }
print(m(7.5, 2));
print(m(-7.5, 2));
print(m(17, 5));
print(m(-17, 5));
print(m(5, -3));
print(m(-5, -3));
print(m(3.5, -2));
print(m(-3.5, 2));
print(m(0.5, 0.1));
print(m(123.456, 7.89));
print(m(1e21, 1e-21));
print(m(1e-308, 1e-310));
print(m(1e300, 1e-300));
print(m(1e300, 3));
print(m(1e308, 3));
print(m(1.7976931348623157e308, 2));
print(m(2.2250738585072014e-308, 3));
print(m(0.5, 7));
print(m(-0.5, 7));
print(m(1e-300, 7));
print(m(5, 0));
print(m(5, -0));
print(m(-5, 0));
print(m(0, 0));
print(m(Infinity, 2));
print(m(-Infinity, 3));
print(m(5, Infinity));
print(m(-5, Infinity));
print(m(3, -Infinity));
print(r(4, 2));
print(r(-4, 2));
print(r(-0, 5));
print(r(0, 5));
print(m(9007199254740993, 2));
print(m(1234.5678, 0.001));
print(m(6.02e23, 7.3));
print(m(-1e-15, 1e-16));
print(m(2, 0.7));
print(m(99.99, 33.33));
print(r(-99.99, 33.33));
"#;

/// node v22.24.0 on `BATTERY`, verbatim.
const BATTERY_WANT: &str = "1.5 -1.5 2 -2 2 -2 1.5 -1.5 0.09999999999999998 5.106000000000008 \
9.968709530800707e-22 3e-323 4.891554850853602e-301 0 2 0 2.2250738585072014e-308 0.5 \
-0.5 1e-300 NaN NaN NaN NaN NaN NaN 5 -5 3 Infinity -Infinity -Infinity Infinity 0 \
0.0008000000000081336 2.711218504086398 -9.860761315262648e-32 0.6000000000000001 0 \
-Infinity";

#[test]
fn float_mod_battery_matches_node_on_every_tier() {
    let Some(jx) = find_binary() else {
        eprintln!("SKIP: jx binary not found");
        return;
    };
    assert_every_tier(&jx, "float-% battery", BATTERY, BATTERY_WANT);
}

/// A double remainder inside a loop, with the divisor a *value* rather than a
/// literal — the shape a kernel takes (`n % 2` after `n` has become a double, a
/// float accumulator modulo a float step).
const LOOP: &str = r#"
function f(n) { var s = 0; var i = 0; while (i < n) { s = s + (i * 1.5) % 2; i = i + 1; } return s; }
function g(a, b, n) { var s = 0; var i = 0; while (i < n) { s = s + (a * i) % b; i = i + 1; } return s; }
function h(n) { var s = 0; var i = 1; while (i <= n) { s = s + (n % i); i = i + 1; } return s; }
print(f(10));
print(g(1.5, 0.7, 10));
print(h(7));
"#;

#[test]
fn float_mod_in_a_loop_matches_node_on_every_tier() {
    let Some(jx) = find_binary() else {
        eprintln!("SKIP: jx binary not found");
        return;
    };
    // node v22.24.0: 7.5, 2.400000000000004, 8
    assert_every_tier(&jx, "float-% loop", LOOP, "7.5 2.400000000000004 8");
}

/// Non-numeric operands must stay *fail-closed*: `%` coerces its operands with
/// `ToNumber`, which runs user code for an object, so a tier may only take the
/// fast lane when both operands are already numbers. The `valueOf` counter
/// proves the coercion still ran (and, with the remainder, that the answer came
/// from the coerced value rather than the object's pointer).
const TO_NUMBER: &str = r#"
var log = "";
var o = { valueOf: function () { log = log + "v"; return 7; } };
print(o % 2);
print(log);
print("7" % 2);
print("7.5" % 2);
print(true % 2);
print(null % 3);
"#;

#[test]
fn float_mod_non_numeric_operands_stay_fail_closed() {
    let Some(jx) = find_binary() else {
        eprintln!("SKIP: jx binary not found");
        return;
    };
    // node v22.24.0: 1, v, 1, 1.5, 1, 0
    assert_every_tier(&jx, "float-% ToNumber", TO_NUMBER, "1 v 1 1.5 1 0");
}

/// The reported gap, as one program: a double remainder must answer on the
/// default tier instead of failing. `n` is `27` (an integer) until the first
/// `n / 2`, after which every `n % 2` is a *double* remainder — the Collatz
/// shape the `e2e::test_e2e_numeric_kernels` case uses.
const COLLATZ: &str = r#"
function steps(n) { var s = 0; while (n > 1) { if (n % 2 == 0) { n = n / 2; } else { n = 3 * n + 1; } s = s + 1; } return s; }
print(steps(27));
print(steps(97));
print(steps(871));
"#;

#[test]
fn double_remainder_answers_in_a_collatz_loop() {
    let Some(jx) = find_binary() else {
        eprintln!("SKIP: jx binary not found");
        return;
    };
    // node v22.24.0: 111, 118, 178
    assert_every_tier(&jx, "collatz", COLLATZ, "111 118 178");
}
