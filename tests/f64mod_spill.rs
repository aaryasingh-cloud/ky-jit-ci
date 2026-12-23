//! The exact double remainder (`Op::F64Mod`) **under register pressure**.
//!
//! `%` on doubles is the IEEE-754 truncated remainder — C `fmod` — and the
//! backend answers it with the x87 `fprem` sequence (SSE has no remainder
//! instruction, and `a - trunc(a/b)*b` disagrees with node on roughly half of
//! all fractional divisors). The sequence cannot read an xmm register, so both
//! operands are first materialized into scratch registers and then into scratch
//! stack slots; an operand the register allocator had to **spill** reaches that
//! materialization from an `rbp`-relative slot instead of a register.
//!
//! That spill path is what this suite exercises end to end: the programs below
//! keep far more doubles alive across the `%` than the fourteen xmm plus twelve
//! general-purpose homes can hold, in loops and straight-line code, and the
//! answers must still be bit-exact. The codegen itself (including a white-box
//! proof that the operands really were spilled) is pinned by
//! `backend::x86_64`'s `test_execute_f64_mod_*` unit tests; this file is the
//! driver-level value gate.
//!
//! Every expected line was taken from **node v22.24.0** on the identical source
//! (node is never spawned here). The binary is located via `CARGO_TARGET_DIR`;
//! when it is absent every test prints `SKIP` and returns.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Wall-clock budget per program.
const TIMEOUT: Duration = Duration::from_secs(60);
/// Poll granularity while waiting for the child.
const POLL: Duration = Duration::from_millis(5);

/// The tiers this suite exercises. `default` means "no `--tier` flag".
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
    let dir = std::env::temp_dir().join("jx_f64mod_spill");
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
                let read = |s: Option<std::process::ChildStdout>| {
                    let mut b = String::new();
                    if let Some(mut s) = s {
                        use std::io::Read;
                        let _ = s.read_to_string(&mut b);
                    }
                    b
                };
                let read_err = |s: Option<std::process::ChildStderr>| {
                    let mut b = String::new();
                    if let Some(mut s) = s {
                        use std::io::Read;
                        let _ = s.read_to_string(&mut b);
                    }
                    b
                };
                let stdout = read(child.stdout.take());
                let stderr = read_err(child.stderr.take());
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

/// Run `src` on every tier and require each tier to print exactly `want`.
fn assert_every_tier(jx: &Path, name: &str, src: &str, want: &str) {
    for tier in TIERS {
        let run = run_tier(jx, src, tier);
        assert!(run.signal.is_none(), "{name} [{tier}]: {}", run.describe());
        assert!(!run.hang, "{name} [{tier}]: {}", run.describe());
        assert_eq!(
            run.out(),
            want,
            "{name} [{tier}]: wrong answer — {}",
            run.describe()
        );
    }
}

/// The reported battery: `7.5%2`, `-7.5%2`, `1e300%3`, `5%0`, `0.0/0.0`, `-4%2`,
/// `1e308%3`, `1e-308%1e-310`, twice more the slow shapes (a huge quotient, a
/// fractional divisor) plus the infinities.
///
/// `print` in this engine takes exactly one argument, so each value gets its
/// own line instead of one comma-separated `print(...)`. Two cases go through
/// `1 / m(a, b)` because a zero remainder carries the **dividend's** sign and
/// `-0` versus `+0` is the one part of `%` a naive implementation loses: this
/// binary's VM prints `-0` as `0`, so the reciprocal is what makes the sign
/// observable without depending on a tier's formatting.
const BATTERY: &str = r#"
function m(a, b) { return a % b; }
function r(a, b) { return 1 / m(a, b); }
print(m(7.5, 2));
print(m(-7.5, 2));
print(m(1e300, 3));
print(m(5, 0));
print(0.0 / 0.0);
print(r(-4, 2));
print(m(1e308, 3));
print(m(1e-308, 1e-310));
print(r(4, 2));
print(r(-0, 5));
print(m(123.456, 7.89));
print(m(0.5, 0.1));
print(m(5, Infinity));
print(m(Infinity, 2));
"#;

/// node v22.24.0 on `BATTERY`, verbatim.
const BATTERY_WANT: &str = "1.5 -1.5 0 NaN NaN -Infinity 2 3e-323 Infinity -Infinity \
5.106000000000008 0.09999999999999998 5 NaN";

/// The remainder inside a loop, with both operands *changing* every iteration
/// (`a += 0.5`, `b -= 0.25`), so the values are live across the `%` and the
/// allocator has to keep more than one of them alive at a time. Both the `while`
/// and the `for`/compound-assignment spellings are covered, because they reach
/// the lowerer through different paths.
const LOOP: &str = r#"
function f(a, b, n) { var s = 0; var i = 0; while (i < n) { s = s + (a % b); a = a + 0.5; b = b - 0.25; i = i + 1; } return s; }
function f2(a, b, n) { var s = 0; for (var i = 0; i < n; i = i + 1) { s += a % b; a += 0.5; b -= 0.25; } return s; }
print(f(1.5, 12.0, 10));
print(f(-3.25, 9.75, 25));
print(f(1e300, 3, 5));
print(f2(1.5, 12.0, 10));
print(f2(-3.25, 9.75, 25));
print(f2(0.5, 0.1, 8));
"#;

/// A loop that deliberately exceeds the register file: twelve doubles derived
/// from `a` stay live across **six** remainders per iteration, plus `s`, `a`,
/// `b`, `i`. Fourteen xmm registers plus twelve general-purpose homes cannot
/// hold them, so operands of the remainders are read back out of spill slots on
/// every iteration — and the answer must not move.
const PRESSURE: &str = r#"
function g(a, b, n) {
  var s = 0;
  var i = 0;
  var p1 = a + 1;
  var p2 = a + 2;
  var p3 = a + 3;
  var p4 = a + 4;
  var p5 = a + 5;
  var p6 = a + 6;
  var p7 = a + 7;
  var p8 = a + 8;
  var p9 = a + 9;
  var p10 = a + 10;
  var p11 = a + 11;
  var p12 = a + 12;
  while (i < n) {
    s = s + (a % b) + (p1 % p2) + (p3 % p4) + (p5 % p6) + (p7 % p8) + (p9 % p10) + (p11 % p12);
    a = a + 0.5;
    b = b + 0.25;
    i = i + 1;
  }
  return s;
}
print(g(1.5, 2.0, 10));
print(g(7.25, 0.3, 20));
print(g(-1.5, 0.7, 7));
"#;

#[test]
fn double_remainder_battery_matches_node_under_pressure() {
    let Some(jx) = find_binary() else {
        eprintln!("SKIP: jx binary not found");
        return;
    };
    assert_every_tier(&jx, "f64mod battery", BATTERY, BATTERY_WANT);
}

#[test]
fn double_remainder_in_a_loop_matches_node() {
    let Some(jx) = find_binary() else {
        eprintln!("SKIP: jx binary not found");
        return;
    };
    // node v22.24.0: 37.5, 29.5, 1.5, 37.5, 29.5, 3.3500000000000005
    assert_every_tier(
        &jx,
        "f64mod loop",
        LOOP,
        "37.5 29.5 1.5 37.5 29.5 3.3500000000000005",
    );
}

#[test]
fn double_remainder_with_more_live_values_than_registers() {
    let Some(jx) = find_binary() else {
        eprintln!("SKIP: jx binary not found");
        return;
    };
    // node v22.24.0: 460.5, 1614.749999999999, 194.85
    assert_every_tier(
        &jx,
        "f64mod spill pressure",
        PRESSURE,
        "460.5 1614.749999999999 194.85",
    );
}
