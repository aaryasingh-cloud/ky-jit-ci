//! `%` on a divisor the static ranges cannot pin down — the runtime-guarded
//! integer lane (`lower::ast_to_ssa::lower_mod_guarded`).
//!
//! A `%` whose divisor is not provably non-zero and not `-1` used to be
//! *refused* by the lowering (routing the whole program to the VM). It is now
//! lowered to a branchless runtime guard:
//!
//! ```text
//! d      = b + (b == 0) + 2*(b == -1)   // never 0, never -1 → idiv cannot trap
//! r      = a % d                        // exact truncated remainder
//! signed = (double) r * (1 - 2*(r == 0 && a < 0))   // -0 for a negative dividend
//! result = signed * ((1 - z) / (1 - z))             // 1, or 0/0 = NaN for b == 0
//! ```
//!
//! Every expected value here is the `node` (V8) answer, never a snapshot of
//! what `jx` happens to print. The binary is located via `CARGO_TARGET_DIR`;
//! when it is absent the test prints `SKIP` and returns, so `cargo test` never
//! fails merely because the binary was not built.
//!
//! The `-0` cases are checked two ways. `1 / r` is `-Infinity` on *every* tier
//! (the value is the same negative zero everywhere), so those lines are
//! tier-independent. The `-0` *text* is checked on the compiled tier only:
//! `backend::x86_64::format_f64_v8` renders it like `console.log`, while the
//! VM's `print` goes through `ryu_js` (`String(-0) === "0"`) — a pre-existing
//! difference that has nothing to do with `%` (`function f(){return -0.0;}` on
//! `--tier=vm-only` prints `0` too).

use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const TIMEOUT: Duration = Duration::from_secs(20);

fn find_binary() -> Option<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Ok(dir) = std::env::var("CARGO_TARGET_DIR") {
        if !dir.is_empty() {
            let d = PathBuf::from(dir);
            dirs.push(d.join("debug"));
            dirs.push(d.join("release"));
            dirs.push(d);
        }
    }
    if let Ok(manifest) = std::env::var("CARGO_MANIFEST_DIR") {
        let m = PathBuf::from(manifest);
        dirs.push(m.join("target").join("debug"));
        dirs.push(m.join("target").join("release"));
    }
    dirs.push(PathBuf::from("target").join("debug"));
    dirs.push(PathBuf::from("target").join("release"));
    for dir in &dirs {
        let p = dir.join("jx");
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

/// Run `src` with `--tier=<tier>` (`tier == ""` means no flag: the default
/// dispatch, which is the compiled legacy path when it can take the unit),
/// returning stdout as one line per `print`.
fn run(jx: &PathBuf, tier: &str, src: &str) -> String {
    let dir = std::env::temp_dir().join("jx_mod_runtime");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!("m_{}_{}.js", std::process::id(), n));
    std::fs::write(&path, src).expect("scratch file");
    let mut cmd = Command::new(jx);
    if !tier.is_empty() {
        cmd.arg(format!("--tier={tier}"));
    }
    let mut child = cmd
        .arg(&path)
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn jx");
    let start = Instant::now();
    let mut out = String::new();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                use std::io::Read;
                if let Some(mut s) = child.stdout.take() {
                    let _ = s.read_to_string(&mut out);
                }
                let _ = std::fs::remove_file(&path);
                use std::os::unix::process::ExitStatusExt;
                assert!(
                    status.signal().is_none(),
                    "killed by signal {:?} for `{}`",
                    status.signal(),
                    src
                );
                assert!(status.code() == Some(0), "exit {:?} for `{}`", status.code(), src);
                // Drop the driver's stderr-style diagnostics that never reach
                // stdout, and the pin metric line some tiers print on stdout.
                return out
                    .lines()
                    .map(|l| l.trim_end())
                    .filter(|l| !l.is_empty() && !l.starts_with('<') && !l.trim_start().starts_with("JX-") && !l.trim_start().starts_with("jx:"))
                    .collect::<Vec<_>>()
                    .join("\n");
            }
            Ok(None) if start.elapsed() > TIMEOUT => {
                let _ = child.kill();
                let _ = child.wait();
                panic!("HANG after {:?} for `{}`", TIMEOUT, src);
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(5)),
            Err(e) => panic!("wait failed: {e}"),
        }
    }
}

/// The guarded lane must answer exactly what node answers, on the compiled
/// tiers — including the `-0` text, which the native printer renders like
/// `console.log`.
#[test]
fn guarded_modulo_answers_node_on_the_compiled_tier() {
    let Some(jx) = find_binary() else {
        println!("SKIP: jx binary not found");
        return;
    };
    let src = r#"
function f(a, b) { return a % b; }
print(f(7, 3));
print(f(-7, 3));
print(f(7, 0));
print(f(7, -1));
print(f(-2147483648, -1));
print(f(-4, 2));
print(f(-5, 5));
print(f(-2147483648, 3));
print(f(2147483647, -1));
print(f(7, -3));
print(f(0, 5));
print(f(0, 0));
print(f(-17, 5));
"#;
    // node v22: `console.log(f(a,b))` for each line, in order.
    let want = "1\n-1\nNaN\n0\n-0\n-0\n-0\n-2\n0\n1\n0\nNaN\n-2";
    assert_eq!(run(&jx, "hybrid", src), want, "hybrid tier");
    assert_eq!(run(&jx, "", src), want, "default tier");
}

/// The same answers seen through their sign: `1 / r` distinguishes `-0` from
/// `0` and is identical on every tier, so this also pins the VM lane.
#[test]
fn guarded_modulo_signs_match_on_every_tier() {
    let Some(jx) = find_binary() else {
        println!("SKIP: jx binary not found");
        return;
    };
    let src = r#"
function f(a, b) { return a % b; }
print(1 / f(-4, 2));
print(1 / f(-2147483648, -1));
print(1 / f(7, -1));
print(1 / f(0, 5));
print(1 / f(-7, 3));
print(f(7, 0));
"#;
    // node: -Infinity, -Infinity, Infinity, Infinity, -0.3333333333333333, NaN
    let want = "-Infinity\n-Infinity\nInfinity\nInfinity\n-0.3333333333333333\nNaN";
    for tier in ["hybrid", "vm-only", "default"] {
        assert_eq!(run(&jx, tier, src), want, "tier {tier}");
    }
}

/// `%` as a live loop divisor, an array index, a heap field and a compound
/// assignment — the shapes the guarded lane exists for.
#[test]
fn guarded_modulo_flows_through_loops_indices_and_fields() {
    let Some(jx) = find_binary() else {
        println!("SKIP: jx binary not found");
        return;
    };
    let src = r#"
function f(a, b) { return a % b; }
var arr = [10, 20, 30, 40];
var s = 0;
for (var i = 0; i < 8; i = i + 1) { s = s + arr[i % 3]; }
print(s);
var t = 0;
for (var j = 0; j < 10; j = j + 1) { if (j % 3 == 0) { t = t + j; } }
print(t);
var o = { a: 0, b: 0 };
o.a = f(-17, 5);
o.b = f(-17, -1);
print(o.a);
print(1 / o.b);
function c(x, y) { x %= y; return x; }
print(c(17, 5));
print(c(-17, 5));
print(c(7, 0));
"#;
    // node: 150, 18, -2, -Infinity, 2, -2, NaN
    let want = "150\n18\n-2\n-Infinity\n2\n-2\nNaN";
    assert_eq!(run(&jx, "hybrid", src), want, "hybrid tier");
}

/// A double operand still declines to the VM (there is no `F64Mod` op), and
/// the VM's answers are the node answers — never a wrong answer.
#[test]
fn float_modulo_still_declines_to_the_vm_and_is_correct() {
    let Some(jx) = find_binary() else {
        println!("SKIP: jx binary not found");
        return;
    };
    let src = r#"
function g(a, b) { return a % b; }
print(g(7.5, 2));
print(g(-7.5, 2));
print(g(7.5, 0));
print(g(0.5, 7));
print(g(-17.5, 5));
"#;
    // node: 1.5, -1.5, NaN, 0.5, -2.5
    let want = "1.5\n-1.5\nNaN\n0.5\n-2.5";
    for tier in ["hybrid", "vm-only", "default"] {
        assert_eq!(run(&jx, tier, src), want, "tier {tier}");
    }
}
