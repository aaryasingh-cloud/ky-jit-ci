//! Tier-parity regression for a global counter that a *function* increments.
//!
//! The bug this pins: `<main>` is lowered before the function bodies, so a
//! numeric global whose initialiser was a compile-time constant was still
//! treated as that constant when `<main>` (or another body) folded a read of it
//! — even though a called function had already overwritten the shared slot.
//! The default (native) tier then answered `0` where every other tier and node
//! answered `6`:
//!
//! ```js
//! var total = 0;
//! function bump() { total = total + 1; }
//! for (var i = 0; i < 6; i++) bump();
//! print(String(total));   // node: 6 — was 0 on the default tier
//! ```
//!
//! The folds that reached the stale constant were `String(x)` and the template
//! literal (`const_num`), `new Array(n)` (array length) and a computed property
//! key (`o[K]`), so all four shapes are pinned here.
//!
//! Every expected value below was taken from node v22.23.3 on the identical
//! source (node is never spawned from this suite). The binary is located via
//! `CARGO_TARGET_DIR`; if it is absent every test prints `SKIP` and returns, so
//! `cargo test` never fails merely because the binary was not built.
//!
//! `--tier=legacy-native-only` and `--tier=metal-only` are *declining* tiers:
//! a clean non-zero exit (the lowering refusing the program) is accepted, but a
//! wrong number never is.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Wall-clock budget per program.
const TIMEOUT: Duration = Duration::from_secs(30);
/// Poll granularity while waiting for the child.
const POLL: Duration = Duration::from_millis(5);

/// Tiers that must answer the exact node value.
const STRICT_TIERS: [&str; 4] = ["", "--tier=hybrid", "--tier=vm-only", "--tier=reference-only"];
/// Tiers allowed to decline the program cleanly, but never to answer wrongly.
const DECLINE_TIERS: [&str; 2] = ["--tier=legacy-native-only", "--tier=metal-only"];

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
                let first = self
                    .stderr
                    .lines()
                    .map(|l| l.trim())
                    .find(|l| !l.is_empty())
                    .unwrap_or("");
                if first.is_empty() {
                    format!("exited {} (clean error)", c)
                } else {
                    format!("exited {}: {}", c, first)
                }
            }
            Outcome::Signal(s) => format!("killed by signal {} - CRASH", s),
            Outcome::Hang => "HANG: still running after 30s".to_string(),
        }
    }
}

fn fnv(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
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

type Case = (&'static str, &'static str, &'static str);

/// Run `src` on `tier` ("" for the default tier).
fn run_tier(jx: &Path, tier: &str, src: &str) -> Run {
    let dir = std::env::temp_dir().join("jx_global_increment_tiers");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!(
        "gi_{}_{}_{}.js",
        std::process::id(),
        n,
        src.len() as u64 ^ fnv(src) ^ fnv(tier)
    ));
    if std::fs::write(&path, src).is_err() {
        return Run {
            outcome: Outcome::Err(-1),
            stdout: String::new(),
            stderr: "could not write scratch file".to_string(),
        };
    }
    let mut cmd = Command::new(jx);
    if !tier.is_empty() {
        cmd.arg(tier);
    }
    let mut child = match cmd
        .arg(&path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            let _ = std::fs::remove_file(&path);
            return Run {
                outcome: Outcome::Err(-1),
                stdout: String::new(),
                stderr: format!("could not spawn jx: {}", e),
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
                if let Some(sig) = status.signal() {
                    break Run { outcome: Outcome::Signal(sig), stdout, stderr };
                }
                break match status.code() {
                    Some(0) => Run { outcome: Outcome::Ok, stdout, stderr },
                    Some(c) => Run { outcome: Outcome::Err(c), stdout, stderr },
                    None => Run { outcome: Outcome::Err(-1), stdout, stderr },
                };
            }
            Ok(None) => {
                if start.elapsed() > TIMEOUT {
                    let _ = child.kill();
                    break Run {
                        outcome: Outcome::Hang,
                        stdout: String::new(),
                        stderr: String::new(),
                    };
                }
                std::thread::sleep(POLL);
            }
            Err(e) => {
                break Run {
                    outcome: Outcome::Err(-1),
                    stdout: String::new(),
                    stderr: format!("wait failed: {}", e),
                }
            }
        }
    };
    let _ = std::fs::remove_file(&path);
    run
}

/// A tier that must reproduce node's answer exactly.
fn expect_exact(jx: &Path, tier: &str, name: &str, src: &str, want: &str) {
    let run = run_tier(jx, tier, src);
    let label = if tier.is_empty() { "default" } else { tier };
    assert!(
        matches!(run.outcome, Outcome::Ok),
        "{} [{}]: expected exit 0 printing `{}`, got {}",
        name,
        label,
        want,
        run.describe()
    );
    assert_eq!(run.out(), want, "{} [{}]: wrong answer", name, label);
}

/// A tier that may decline cleanly — never a wrong number, a signal or a hang.
fn expect_exact_or_clean_decline(jx: &Path, tier: &str, name: &str, src: &str, want: &str) {
    let run = run_tier(jx, tier, src);
    let label = if tier.is_empty() { "default" } else { tier };
    assert!(
        !matches!(run.outcome, Outcome::Signal(_) | Outcome::Hang),
        "{} [{}]: must never signal or hang, got {}",
        name,
        label,
        run.describe()
    );
    match run.outcome {
        Outcome::Ok => assert_eq!(run.out(), want, "{} [{}]: wrong answer", name, label),
        // A clean refusal is always acceptable: the generic path stays the
        // correctness floor. What must never happen is a different *value*.
        Outcome::Err(_) => {}
        Outcome::Signal(_) | Outcome::Hang => unreachable!(),
    }
}

/// `(name, source, node v22.23.3 output)` — every value below is node's.
const CASES: &[Case] = &[
    (
        "for_add_1",
        r#"var total = 0;
for (var i = 0; i < 1; i++) total = total + 1;
print("" + total);
"#,
        "1",
    ),
    (
        "for_add_str_1",
        r#"var total = 0;
for (var i = 0; i < 1; i++) total = total + 1;
print(String(total));
"#,
        "1",
    ),
    (
        "for_add_tpl_1",
        r#"var total = 0;
for (var i = 0; i < 1; i++) total = total + 1;
print(`${total}`);
"#,
        "1",
    ),
    (
        "for_call_str_1",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 1; i++) bump();
print(String(total));
"#,
        "1",
    ),
    (
        "straight_str_1",
        r#"var total = 0;
function bump() { total = total + 1; }
bump();
print(String(total));
"#,
        "1",
    ),
    (
        "pluseq_1",
        r#"var total = 0;
for (var i = 0; i < 1; i++) total += 1;
print(String(total));
"#,
        "1",
    ),
    (
        "plusplus_1",
        r#"var total = 0;
for (var i = 0; i < 1; i++) total++;
print(String(total));
"#,
        "1",
    ),
    (
        "preplus_1",
        r#"var total = 0;
for (var i = 0; i < 1; i++) ++total;
print(String(total));
"#,
        "1",
    ),
    (
        "loop_in_fn_1",
        r#"var total = 0;
function run() { for (var i = 0; i < 1; i++) total = total + 1; }
run();
print(String(total));
"#,
        "1",
    ),
    (
        "read_in_fn_1",
        r#"var total = 0;
function bump() { total = total + 1; }
function show() { return String(total); }
for (var i = 0; i < 1; i++) bump();
print(show());
"#,
        "1",
    ),
    (
        "tpl_in_fn_1",
        r#"var total = 0;
function bump() { total = total + 1; }
function show() { return `${total}`; }
for (var i = 0; i < 1; i++) bump();
print(show());
"#,
        "1",
    ),
    (
        "closure_1",
        r#"var total = 0;
var bump = function () { total = total + 1; };
for (var i = 0; i < 1; i++) bump();
print(String(total));
"#,
        "1",
    ),
    (
        "method_1",
        r#"var total = 0;
var o = { m: function () { total = total + 1; } };
for (var i = 0; i < 1; i++) o.m();
print(String(total));
"#,
        "1",
    ),
    (
        "while_1",
        r#"var total = 0;
var i = 0;
while (i < 1) { total = total + 1; i = i + 1; }
print(String(total));
"#,
        "1",
    ),
    (
        "dowhile_1",
        r#"var total = 0;
var i = 0;
do { total = total + 1; i = i + 1; } while (i < 1);
print(String(total));
"#,
        "1",
    ),
    (
        "trycatch_1",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 1; i++) { try { bump(); } catch (e) { } }
print(String(total));
"#,
        "1",
    ),
    (
        "cond_1",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 2; i++) { if (i < 1) bump(); }
print(String(total));
"#,
        "1",
    ),
    (
        "for_add_2",
        r#"var total = 0;
for (var i = 0; i < 2; i++) total = total + 1;
print("" + total);
"#,
        "2",
    ),
    (
        "for_add_str_2",
        r#"var total = 0;
for (var i = 0; i < 2; i++) total = total + 1;
print(String(total));
"#,
        "2",
    ),
    (
        "for_add_tpl_2",
        r#"var total = 0;
for (var i = 0; i < 2; i++) total = total + 1;
print(`${total}`);
"#,
        "2",
    ),
    (
        "for_call_str_2",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 2; i++) bump();
print(String(total));
"#,
        "2",
    ),
    (
        "straight_str_2",
        r#"var total = 0;
function bump() { total = total + 1; }
bump();
bump();
print(String(total));
"#,
        "2",
    ),
    (
        "pluseq_2",
        r#"var total = 0;
for (var i = 0; i < 2; i++) total += 1;
print(String(total));
"#,
        "2",
    ),
    (
        "plusplus_2",
        r#"var total = 0;
for (var i = 0; i < 2; i++) total++;
print(String(total));
"#,
        "2",
    ),
    (
        "preplus_2",
        r#"var total = 0;
for (var i = 0; i < 2; i++) ++total;
print(String(total));
"#,
        "2",
    ),
    (
        "loop_in_fn_2",
        r#"var total = 0;
function run() { for (var i = 0; i < 2; i++) total = total + 1; }
run();
print(String(total));
"#,
        "2",
    ),
    (
        "read_in_fn_2",
        r#"var total = 0;
function bump() { total = total + 1; }
function show() { return String(total); }
for (var i = 0; i < 2; i++) bump();
print(show());
"#,
        "2",
    ),
    (
        "tpl_in_fn_2",
        r#"var total = 0;
function bump() { total = total + 1; }
function show() { return `${total}`; }
for (var i = 0; i < 2; i++) bump();
print(show());
"#,
        "2",
    ),
    (
        "closure_2",
        r#"var total = 0;
var bump = function () { total = total + 1; };
for (var i = 0; i < 2; i++) bump();
print(String(total));
"#,
        "2",
    ),
    (
        "method_2",
        r#"var total = 0;
var o = { m: function () { total = total + 1; } };
for (var i = 0; i < 2; i++) o.m();
print(String(total));
"#,
        "2",
    ),
    (
        "while_2",
        r#"var total = 0;
var i = 0;
while (i < 2) { total = total + 1; i = i + 1; }
print(String(total));
"#,
        "2",
    ),
    (
        "dowhile_2",
        r#"var total = 0;
var i = 0;
do { total = total + 1; i = i + 1; } while (i < 2);
print(String(total));
"#,
        "2",
    ),
    (
        "trycatch_2",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 2; i++) { try { bump(); } catch (e) { } }
print(String(total));
"#,
        "2",
    ),
    (
        "cond_2",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 4; i++) { if (i < 2) bump(); }
print(String(total));
"#,
        "2",
    ),
    (
        "nested_2",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 1; i++) for (var j = 0; j < 2; j++) bump();
print(String(total));
"#,
        "2",
    ),
    (
        "foreach_2",
        r#"var total = 0;
var a = [];
for (var i = 0; i < 2; i++) a.push(i);
a.forEach(function () { total = total + 1; });
print(String(total));
"#,
        "2",
    ),
    (
        "for_add_3",
        r#"var total = 0;
for (var i = 0; i < 3; i++) total = total + 1;
print("" + total);
"#,
        "3",
    ),
    (
        "for_add_str_3",
        r#"var total = 0;
for (var i = 0; i < 3; i++) total = total + 1;
print(String(total));
"#,
        "3",
    ),
    (
        "for_add_tpl_3",
        r#"var total = 0;
for (var i = 0; i < 3; i++) total = total + 1;
print(`${total}`);
"#,
        "3",
    ),
    (
        "for_call_str_3",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 3; i++) bump();
print(String(total));
"#,
        "3",
    ),
    (
        "straight_str_3",
        r#"var total = 0;
function bump() { total = total + 1; }
bump();
bump();
bump();
print(String(total));
"#,
        "3",
    ),
    (
        "pluseq_3",
        r#"var total = 0;
for (var i = 0; i < 3; i++) total += 1;
print(String(total));
"#,
        "3",
    ),
    (
        "plusplus_3",
        r#"var total = 0;
for (var i = 0; i < 3; i++) total++;
print(String(total));
"#,
        "3",
    ),
    (
        "preplus_3",
        r#"var total = 0;
for (var i = 0; i < 3; i++) ++total;
print(String(total));
"#,
        "3",
    ),
    (
        "loop_in_fn_3",
        r#"var total = 0;
function run() { for (var i = 0; i < 3; i++) total = total + 1; }
run();
print(String(total));
"#,
        "3",
    ),
    (
        "read_in_fn_3",
        r#"var total = 0;
function bump() { total = total + 1; }
function show() { return String(total); }
for (var i = 0; i < 3; i++) bump();
print(show());
"#,
        "3",
    ),
    (
        "tpl_in_fn_3",
        r#"var total = 0;
function bump() { total = total + 1; }
function show() { return `${total}`; }
for (var i = 0; i < 3; i++) bump();
print(show());
"#,
        "3",
    ),
    (
        "closure_3",
        r#"var total = 0;
var bump = function () { total = total + 1; };
for (var i = 0; i < 3; i++) bump();
print(String(total));
"#,
        "3",
    ),
    (
        "method_3",
        r#"var total = 0;
var o = { m: function () { total = total + 1; } };
for (var i = 0; i < 3; i++) o.m();
print(String(total));
"#,
        "3",
    ),
    (
        "while_3",
        r#"var total = 0;
var i = 0;
while (i < 3) { total = total + 1; i = i + 1; }
print(String(total));
"#,
        "3",
    ),
    (
        "dowhile_3",
        r#"var total = 0;
var i = 0;
do { total = total + 1; i = i + 1; } while (i < 3);
print(String(total));
"#,
        "3",
    ),
    (
        "trycatch_3",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 3; i++) { try { bump(); } catch (e) { } }
print(String(total));
"#,
        "3",
    ),
    (
        "cond_3",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 6; i++) { if (i < 3) bump(); }
print(String(total));
"#,
        "3",
    ),
    (
        "for_add_4",
        r#"var total = 0;
for (var i = 0; i < 4; i++) total = total + 1;
print("" + total);
"#,
        "4",
    ),
    (
        "for_add_str_4",
        r#"var total = 0;
for (var i = 0; i < 4; i++) total = total + 1;
print(String(total));
"#,
        "4",
    ),
    (
        "for_add_tpl_4",
        r#"var total = 0;
for (var i = 0; i < 4; i++) total = total + 1;
print(`${total}`);
"#,
        "4",
    ),
    (
        "for_call_str_4",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 4; i++) bump();
print(String(total));
"#,
        "4",
    ),
    (
        "straight_str_4",
        r#"var total = 0;
function bump() { total = total + 1; }
bump();
bump();
bump();
bump();
print(String(total));
"#,
        "4",
    ),
    (
        "pluseq_4",
        r#"var total = 0;
for (var i = 0; i < 4; i++) total += 1;
print(String(total));
"#,
        "4",
    ),
    (
        "plusplus_4",
        r#"var total = 0;
for (var i = 0; i < 4; i++) total++;
print(String(total));
"#,
        "4",
    ),
    (
        "preplus_4",
        r#"var total = 0;
for (var i = 0; i < 4; i++) ++total;
print(String(total));
"#,
        "4",
    ),
    (
        "loop_in_fn_4",
        r#"var total = 0;
function run() { for (var i = 0; i < 4; i++) total = total + 1; }
run();
print(String(total));
"#,
        "4",
    ),
    (
        "read_in_fn_4",
        r#"var total = 0;
function bump() { total = total + 1; }
function show() { return String(total); }
for (var i = 0; i < 4; i++) bump();
print(show());
"#,
        "4",
    ),
    (
        "tpl_in_fn_4",
        r#"var total = 0;
function bump() { total = total + 1; }
function show() { return `${total}`; }
for (var i = 0; i < 4; i++) bump();
print(show());
"#,
        "4",
    ),
    (
        "closure_4",
        r#"var total = 0;
var bump = function () { total = total + 1; };
for (var i = 0; i < 4; i++) bump();
print(String(total));
"#,
        "4",
    ),
    (
        "method_4",
        r#"var total = 0;
var o = { m: function () { total = total + 1; } };
for (var i = 0; i < 4; i++) o.m();
print(String(total));
"#,
        "4",
    ),
    (
        "while_4",
        r#"var total = 0;
var i = 0;
while (i < 4) { total = total + 1; i = i + 1; }
print(String(total));
"#,
        "4",
    ),
    (
        "dowhile_4",
        r#"var total = 0;
var i = 0;
do { total = total + 1; i = i + 1; } while (i < 4);
print(String(total));
"#,
        "4",
    ),
    (
        "trycatch_4",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 4; i++) { try { bump(); } catch (e) { } }
print(String(total));
"#,
        "4",
    ),
    (
        "cond_4",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 8; i++) { if (i < 4) bump(); }
print(String(total));
"#,
        "4",
    ),
    (
        "nested_4",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 2; i++) for (var j = 0; j < 2; j++) bump();
print(String(total));
"#,
        "4",
    ),
    (
        "foreach_4",
        r#"var total = 0;
var a = [];
for (var i = 0; i < 4; i++) a.push(i);
a.forEach(function () { total = total + 1; });
print(String(total));
"#,
        "4",
    ),
    (
        "for_add_5",
        r#"var total = 0;
for (var i = 0; i < 5; i++) total = total + 1;
print("" + total);
"#,
        "5",
    ),
    (
        "for_add_str_5",
        r#"var total = 0;
for (var i = 0; i < 5; i++) total = total + 1;
print(String(total));
"#,
        "5",
    ),
    (
        "for_add_tpl_5",
        r#"var total = 0;
for (var i = 0; i < 5; i++) total = total + 1;
print(`${total}`);
"#,
        "5",
    ),
    (
        "for_call_str_5",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 5; i++) bump();
print(String(total));
"#,
        "5",
    ),
    (
        "straight_str_5",
        r#"var total = 0;
function bump() { total = total + 1; }
bump();
bump();
bump();
bump();
bump();
print(String(total));
"#,
        "5",
    ),
    (
        "pluseq_5",
        r#"var total = 0;
for (var i = 0; i < 5; i++) total += 1;
print(String(total));
"#,
        "5",
    ),
    (
        "plusplus_5",
        r#"var total = 0;
for (var i = 0; i < 5; i++) total++;
print(String(total));
"#,
        "5",
    ),
    (
        "preplus_5",
        r#"var total = 0;
for (var i = 0; i < 5; i++) ++total;
print(String(total));
"#,
        "5",
    ),
    (
        "loop_in_fn_5",
        r#"var total = 0;
function run() { for (var i = 0; i < 5; i++) total = total + 1; }
run();
print(String(total));
"#,
        "5",
    ),
    (
        "read_in_fn_5",
        r#"var total = 0;
function bump() { total = total + 1; }
function show() { return String(total); }
for (var i = 0; i < 5; i++) bump();
print(show());
"#,
        "5",
    ),
    (
        "tpl_in_fn_5",
        r#"var total = 0;
function bump() { total = total + 1; }
function show() { return `${total}`; }
for (var i = 0; i < 5; i++) bump();
print(show());
"#,
        "5",
    ),
    (
        "closure_5",
        r#"var total = 0;
var bump = function () { total = total + 1; };
for (var i = 0; i < 5; i++) bump();
print(String(total));
"#,
        "5",
    ),
    (
        "method_5",
        r#"var total = 0;
var o = { m: function () { total = total + 1; } };
for (var i = 0; i < 5; i++) o.m();
print(String(total));
"#,
        "5",
    ),
    (
        "while_5",
        r#"var total = 0;
var i = 0;
while (i < 5) { total = total + 1; i = i + 1; }
print(String(total));
"#,
        "5",
    ),
    (
        "dowhile_5",
        r#"var total = 0;
var i = 0;
do { total = total + 1; i = i + 1; } while (i < 5);
print(String(total));
"#,
        "5",
    ),
    (
        "trycatch_5",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 5; i++) { try { bump(); } catch (e) { } }
print(String(total));
"#,
        "5",
    ),
    (
        "cond_5",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 10; i++) { if (i < 5) bump(); }
print(String(total));
"#,
        "5",
    ),
    (
        "for_add_6",
        r#"var total = 0;
for (var i = 0; i < 6; i++) total = total + 1;
print("" + total);
"#,
        "6",
    ),
    (
        "for_add_str_6",
        r#"var total = 0;
for (var i = 0; i < 6; i++) total = total + 1;
print(String(total));
"#,
        "6",
    ),
    (
        "for_add_tpl_6",
        r#"var total = 0;
for (var i = 0; i < 6; i++) total = total + 1;
print(`${total}`);
"#,
        "6",
    ),
    (
        "for_call_str_6",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 6; i++) bump();
print(String(total));
"#,
        "6",
    ),
    (
        "straight_str_6",
        r#"var total = 0;
function bump() { total = total + 1; }
bump();
bump();
bump();
bump();
bump();
bump();
print(String(total));
"#,
        "6",
    ),
    (
        "pluseq_6",
        r#"var total = 0;
for (var i = 0; i < 6; i++) total += 1;
print(String(total));
"#,
        "6",
    ),
    (
        "plusplus_6",
        r#"var total = 0;
for (var i = 0; i < 6; i++) total++;
print(String(total));
"#,
        "6",
    ),
    (
        "preplus_6",
        r#"var total = 0;
for (var i = 0; i < 6; i++) ++total;
print(String(total));
"#,
        "6",
    ),
    (
        "loop_in_fn_6",
        r#"var total = 0;
function run() { for (var i = 0; i < 6; i++) total = total + 1; }
run();
print(String(total));
"#,
        "6",
    ),
    (
        "read_in_fn_6",
        r#"var total = 0;
function bump() { total = total + 1; }
function show() { return String(total); }
for (var i = 0; i < 6; i++) bump();
print(show());
"#,
        "6",
    ),
    (
        "tpl_in_fn_6",
        r#"var total = 0;
function bump() { total = total + 1; }
function show() { return `${total}`; }
for (var i = 0; i < 6; i++) bump();
print(show());
"#,
        "6",
    ),
    (
        "closure_6",
        r#"var total = 0;
var bump = function () { total = total + 1; };
for (var i = 0; i < 6; i++) bump();
print(String(total));
"#,
        "6",
    ),
    (
        "method_6",
        r#"var total = 0;
var o = { m: function () { total = total + 1; } };
for (var i = 0; i < 6; i++) o.m();
print(String(total));
"#,
        "6",
    ),
    (
        "while_6",
        r#"var total = 0;
var i = 0;
while (i < 6) { total = total + 1; i = i + 1; }
print(String(total));
"#,
        "6",
    ),
    (
        "dowhile_6",
        r#"var total = 0;
var i = 0;
do { total = total + 1; i = i + 1; } while (i < 6);
print(String(total));
"#,
        "6",
    ),
    (
        "trycatch_6",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 6; i++) { try { bump(); } catch (e) { } }
print(String(total));
"#,
        "6",
    ),
    (
        "cond_6",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 12; i++) { if (i < 6) bump(); }
print(String(total));
"#,
        "6",
    ),
    (
        "nested_6",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 3; i++) for (var j = 0; j < 2; j++) bump();
print(String(total));
"#,
        "6",
    ),
    (
        "foreach_6",
        r#"var total = 0;
var a = [];
for (var i = 0; i < 6; i++) a.push(i);
a.forEach(function () { total = total + 1; });
print(String(total));
"#,
        "6",
    ),
    (
        "for_add_7",
        r#"var total = 0;
for (var i = 0; i < 7; i++) total = total + 1;
print("" + total);
"#,
        "7",
    ),
    (
        "for_add_str_7",
        r#"var total = 0;
for (var i = 0; i < 7; i++) total = total + 1;
print(String(total));
"#,
        "7",
    ),
    (
        "for_add_tpl_7",
        r#"var total = 0;
for (var i = 0; i < 7; i++) total = total + 1;
print(`${total}`);
"#,
        "7",
    ),
    (
        "for_call_str_7",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 7; i++) bump();
print(String(total));
"#,
        "7",
    ),
    (
        "straight_str_7",
        r#"var total = 0;
function bump() { total = total + 1; }
bump();
bump();
bump();
bump();
bump();
bump();
bump();
print(String(total));
"#,
        "7",
    ),
    (
        "pluseq_7",
        r#"var total = 0;
for (var i = 0; i < 7; i++) total += 1;
print(String(total));
"#,
        "7",
    ),
    (
        "plusplus_7",
        r#"var total = 0;
for (var i = 0; i < 7; i++) total++;
print(String(total));
"#,
        "7",
    ),
    (
        "preplus_7",
        r#"var total = 0;
for (var i = 0; i < 7; i++) ++total;
print(String(total));
"#,
        "7",
    ),
    (
        "loop_in_fn_7",
        r#"var total = 0;
function run() { for (var i = 0; i < 7; i++) total = total + 1; }
run();
print(String(total));
"#,
        "7",
    ),
    (
        "read_in_fn_7",
        r#"var total = 0;
function bump() { total = total + 1; }
function show() { return String(total); }
for (var i = 0; i < 7; i++) bump();
print(show());
"#,
        "7",
    ),
    (
        "tpl_in_fn_7",
        r#"var total = 0;
function bump() { total = total + 1; }
function show() { return `${total}`; }
for (var i = 0; i < 7; i++) bump();
print(show());
"#,
        "7",
    ),
    (
        "closure_7",
        r#"var total = 0;
var bump = function () { total = total + 1; };
for (var i = 0; i < 7; i++) bump();
print(String(total));
"#,
        "7",
    ),
    (
        "method_7",
        r#"var total = 0;
var o = { m: function () { total = total + 1; } };
for (var i = 0; i < 7; i++) o.m();
print(String(total));
"#,
        "7",
    ),
    (
        "while_7",
        r#"var total = 0;
var i = 0;
while (i < 7) { total = total + 1; i = i + 1; }
print(String(total));
"#,
        "7",
    ),
    (
        "dowhile_7",
        r#"var total = 0;
var i = 0;
do { total = total + 1; i = i + 1; } while (i < 7);
print(String(total));
"#,
        "7",
    ),
    (
        "trycatch_7",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 7; i++) { try { bump(); } catch (e) { } }
print(String(total));
"#,
        "7",
    ),
    (
        "cond_7",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 14; i++) { if (i < 7) bump(); }
print(String(total));
"#,
        "7",
    ),
    (
        "for_add_8",
        r#"var total = 0;
for (var i = 0; i < 8; i++) total = total + 1;
print("" + total);
"#,
        "8",
    ),
    (
        "for_add_str_8",
        r#"var total = 0;
for (var i = 0; i < 8; i++) total = total + 1;
print(String(total));
"#,
        "8",
    ),
    (
        "for_add_tpl_8",
        r#"var total = 0;
for (var i = 0; i < 8; i++) total = total + 1;
print(`${total}`);
"#,
        "8",
    ),
    (
        "for_call_str_8",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 8; i++) bump();
print(String(total));
"#,
        "8",
    ),
    (
        "straight_str_8",
        r#"var total = 0;
function bump() { total = total + 1; }
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
print(String(total));
"#,
        "8",
    ),
    (
        "pluseq_8",
        r#"var total = 0;
for (var i = 0; i < 8; i++) total += 1;
print(String(total));
"#,
        "8",
    ),
    (
        "plusplus_8",
        r#"var total = 0;
for (var i = 0; i < 8; i++) total++;
print(String(total));
"#,
        "8",
    ),
    (
        "preplus_8",
        r#"var total = 0;
for (var i = 0; i < 8; i++) ++total;
print(String(total));
"#,
        "8",
    ),
    (
        "loop_in_fn_8",
        r#"var total = 0;
function run() { for (var i = 0; i < 8; i++) total = total + 1; }
run();
print(String(total));
"#,
        "8",
    ),
    (
        "read_in_fn_8",
        r#"var total = 0;
function bump() { total = total + 1; }
function show() { return String(total); }
for (var i = 0; i < 8; i++) bump();
print(show());
"#,
        "8",
    ),
    (
        "tpl_in_fn_8",
        r#"var total = 0;
function bump() { total = total + 1; }
function show() { return `${total}`; }
for (var i = 0; i < 8; i++) bump();
print(show());
"#,
        "8",
    ),
    (
        "closure_8",
        r#"var total = 0;
var bump = function () { total = total + 1; };
for (var i = 0; i < 8; i++) bump();
print(String(total));
"#,
        "8",
    ),
    (
        "method_8",
        r#"var total = 0;
var o = { m: function () { total = total + 1; } };
for (var i = 0; i < 8; i++) o.m();
print(String(total));
"#,
        "8",
    ),
    (
        "while_8",
        r#"var total = 0;
var i = 0;
while (i < 8) { total = total + 1; i = i + 1; }
print(String(total));
"#,
        "8",
    ),
    (
        "dowhile_8",
        r#"var total = 0;
var i = 0;
do { total = total + 1; i = i + 1; } while (i < 8);
print(String(total));
"#,
        "8",
    ),
    (
        "trycatch_8",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 8; i++) { try { bump(); } catch (e) { } }
print(String(total));
"#,
        "8",
    ),
    (
        "cond_8",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 16; i++) { if (i < 8) bump(); }
print(String(total));
"#,
        "8",
    ),
    (
        "nested_8",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 4; i++) for (var j = 0; j < 2; j++) bump();
print(String(total));
"#,
        "8",
    ),
    (
        "foreach_8",
        r#"var total = 0;
var a = [];
for (var i = 0; i < 8; i++) a.push(i);
a.forEach(function () { total = total + 1; });
print(String(total));
"#,
        "8",
    ),
    (
        "for_add_10",
        r#"var total = 0;
for (var i = 0; i < 10; i++) total = total + 1;
print("" + total);
"#,
        "10",
    ),
    (
        "for_add_str_10",
        r#"var total = 0;
for (var i = 0; i < 10; i++) total = total + 1;
print(String(total));
"#,
        "10",
    ),
    (
        "for_add_tpl_10",
        r#"var total = 0;
for (var i = 0; i < 10; i++) total = total + 1;
print(`${total}`);
"#,
        "10",
    ),
    (
        "for_call_str_10",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 10; i++) bump();
print(String(total));
"#,
        "10",
    ),
    (
        "straight_str_10",
        r#"var total = 0;
function bump() { total = total + 1; }
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
print(String(total));
"#,
        "10",
    ),
    (
        "pluseq_10",
        r#"var total = 0;
for (var i = 0; i < 10; i++) total += 1;
print(String(total));
"#,
        "10",
    ),
    (
        "plusplus_10",
        r#"var total = 0;
for (var i = 0; i < 10; i++) total++;
print(String(total));
"#,
        "10",
    ),
    (
        "preplus_10",
        r#"var total = 0;
for (var i = 0; i < 10; i++) ++total;
print(String(total));
"#,
        "10",
    ),
    (
        "loop_in_fn_10",
        r#"var total = 0;
function run() { for (var i = 0; i < 10; i++) total = total + 1; }
run();
print(String(total));
"#,
        "10",
    ),
    (
        "read_in_fn_10",
        r#"var total = 0;
function bump() { total = total + 1; }
function show() { return String(total); }
for (var i = 0; i < 10; i++) bump();
print(show());
"#,
        "10",
    ),
    (
        "tpl_in_fn_10",
        r#"var total = 0;
function bump() { total = total + 1; }
function show() { return `${total}`; }
for (var i = 0; i < 10; i++) bump();
print(show());
"#,
        "10",
    ),
    (
        "closure_10",
        r#"var total = 0;
var bump = function () { total = total + 1; };
for (var i = 0; i < 10; i++) bump();
print(String(total));
"#,
        "10",
    ),
    (
        "method_10",
        r#"var total = 0;
var o = { m: function () { total = total + 1; } };
for (var i = 0; i < 10; i++) o.m();
print(String(total));
"#,
        "10",
    ),
    (
        "while_10",
        r#"var total = 0;
var i = 0;
while (i < 10) { total = total + 1; i = i + 1; }
print(String(total));
"#,
        "10",
    ),
    (
        "dowhile_10",
        r#"var total = 0;
var i = 0;
do { total = total + 1; i = i + 1; } while (i < 10);
print(String(total));
"#,
        "10",
    ),
    (
        "trycatch_10",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 10; i++) { try { bump(); } catch (e) { } }
print(String(total));
"#,
        "10",
    ),
    (
        "cond_10",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 20; i++) { if (i < 10) bump(); }
print(String(total));
"#,
        "10",
    ),
    (
        "nested_10",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 5; i++) for (var j = 0; j < 2; j++) bump();
print(String(total));
"#,
        "10",
    ),
    (
        "foreach_10",
        r#"var total = 0;
var a = [];
for (var i = 0; i < 10; i++) a.push(i);
a.forEach(function () { total = total + 1; });
print(String(total));
"#,
        "10",
    ),
    (
        "for_add_12",
        r#"var total = 0;
for (var i = 0; i < 12; i++) total = total + 1;
print("" + total);
"#,
        "12",
    ),
    (
        "for_add_str_12",
        r#"var total = 0;
for (var i = 0; i < 12; i++) total = total + 1;
print(String(total));
"#,
        "12",
    ),
    (
        "for_add_tpl_12",
        r#"var total = 0;
for (var i = 0; i < 12; i++) total = total + 1;
print(`${total}`);
"#,
        "12",
    ),
    (
        "for_call_str_12",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 12; i++) bump();
print(String(total));
"#,
        "12",
    ),
    (
        "straight_str_12",
        r#"var total = 0;
function bump() { total = total + 1; }
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
print(String(total));
"#,
        "12",
    ),
    (
        "pluseq_12",
        r#"var total = 0;
for (var i = 0; i < 12; i++) total += 1;
print(String(total));
"#,
        "12",
    ),
    (
        "plusplus_12",
        r#"var total = 0;
for (var i = 0; i < 12; i++) total++;
print(String(total));
"#,
        "12",
    ),
    (
        "preplus_12",
        r#"var total = 0;
for (var i = 0; i < 12; i++) ++total;
print(String(total));
"#,
        "12",
    ),
    (
        "loop_in_fn_12",
        r#"var total = 0;
function run() { for (var i = 0; i < 12; i++) total = total + 1; }
run();
print(String(total));
"#,
        "12",
    ),
    (
        "read_in_fn_12",
        r#"var total = 0;
function bump() { total = total + 1; }
function show() { return String(total); }
for (var i = 0; i < 12; i++) bump();
print(show());
"#,
        "12",
    ),
    (
        "tpl_in_fn_12",
        r#"var total = 0;
function bump() { total = total + 1; }
function show() { return `${total}`; }
for (var i = 0; i < 12; i++) bump();
print(show());
"#,
        "12",
    ),
    (
        "closure_12",
        r#"var total = 0;
var bump = function () { total = total + 1; };
for (var i = 0; i < 12; i++) bump();
print(String(total));
"#,
        "12",
    ),
    (
        "method_12",
        r#"var total = 0;
var o = { m: function () { total = total + 1; } };
for (var i = 0; i < 12; i++) o.m();
print(String(total));
"#,
        "12",
    ),
    (
        "while_12",
        r#"var total = 0;
var i = 0;
while (i < 12) { total = total + 1; i = i + 1; }
print(String(total));
"#,
        "12",
    ),
    (
        "dowhile_12",
        r#"var total = 0;
var i = 0;
do { total = total + 1; i = i + 1; } while (i < 12);
print(String(total));
"#,
        "12",
    ),
    (
        "trycatch_12",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 12; i++) { try { bump(); } catch (e) { } }
print(String(total));
"#,
        "12",
    ),
    (
        "cond_12",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 24; i++) { if (i < 12) bump(); }
print(String(total));
"#,
        "12",
    ),
    (
        "nested_12",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 6; i++) for (var j = 0; j < 2; j++) bump();
print(String(total));
"#,
        "12",
    ),
    (
        "foreach_12",
        r#"var total = 0;
var a = [];
for (var i = 0; i < 12; i++) a.push(i);
a.forEach(function () { total = total + 1; });
print(String(total));
"#,
        "12",
    ),
    (
        "for_add_16",
        r#"var total = 0;
for (var i = 0; i < 16; i++) total = total + 1;
print("" + total);
"#,
        "16",
    ),
    (
        "for_add_str_16",
        r#"var total = 0;
for (var i = 0; i < 16; i++) total = total + 1;
print(String(total));
"#,
        "16",
    ),
    (
        "for_add_tpl_16",
        r#"var total = 0;
for (var i = 0; i < 16; i++) total = total + 1;
print(`${total}`);
"#,
        "16",
    ),
    (
        "for_call_str_16",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 16; i++) bump();
print(String(total));
"#,
        "16",
    ),
    (
        "straight_str_16",
        r#"var total = 0;
function bump() { total = total + 1; }
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
print(String(total));
"#,
        "16",
    ),
    (
        "pluseq_16",
        r#"var total = 0;
for (var i = 0; i < 16; i++) total += 1;
print(String(total));
"#,
        "16",
    ),
    (
        "plusplus_16",
        r#"var total = 0;
for (var i = 0; i < 16; i++) total++;
print(String(total));
"#,
        "16",
    ),
    (
        "preplus_16",
        r#"var total = 0;
for (var i = 0; i < 16; i++) ++total;
print(String(total));
"#,
        "16",
    ),
    (
        "loop_in_fn_16",
        r#"var total = 0;
function run() { for (var i = 0; i < 16; i++) total = total + 1; }
run();
print(String(total));
"#,
        "16",
    ),
    (
        "read_in_fn_16",
        r#"var total = 0;
function bump() { total = total + 1; }
function show() { return String(total); }
for (var i = 0; i < 16; i++) bump();
print(show());
"#,
        "16",
    ),
    (
        "tpl_in_fn_16",
        r#"var total = 0;
function bump() { total = total + 1; }
function show() { return `${total}`; }
for (var i = 0; i < 16; i++) bump();
print(show());
"#,
        "16",
    ),
    (
        "closure_16",
        r#"var total = 0;
var bump = function () { total = total + 1; };
for (var i = 0; i < 16; i++) bump();
print(String(total));
"#,
        "16",
    ),
    (
        "method_16",
        r#"var total = 0;
var o = { m: function () { total = total + 1; } };
for (var i = 0; i < 16; i++) o.m();
print(String(total));
"#,
        "16",
    ),
    (
        "while_16",
        r#"var total = 0;
var i = 0;
while (i < 16) { total = total + 1; i = i + 1; }
print(String(total));
"#,
        "16",
    ),
    (
        "dowhile_16",
        r#"var total = 0;
var i = 0;
do { total = total + 1; i = i + 1; } while (i < 16);
print(String(total));
"#,
        "16",
    ),
    (
        "trycatch_16",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 16; i++) { try { bump(); } catch (e) { } }
print(String(total));
"#,
        "16",
    ),
    (
        "cond_16",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 32; i++) { if (i < 16) bump(); }
print(String(total));
"#,
        "16",
    ),
    (
        "nested_16",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 8; i++) for (var j = 0; j < 2; j++) bump();
print(String(total));
"#,
        "16",
    ),
    (
        "foreach_16",
        r#"var total = 0;
var a = [];
for (var i = 0; i < 16; i++) a.push(i);
a.forEach(function () { total = total + 1; });
print(String(total));
"#,
        "16",
    ),
    (
        "for_add_20",
        r#"var total = 0;
for (var i = 0; i < 20; i++) total = total + 1;
print("" + total);
"#,
        "20",
    ),
    (
        "for_add_str_20",
        r#"var total = 0;
for (var i = 0; i < 20; i++) total = total + 1;
print(String(total));
"#,
        "20",
    ),
    (
        "for_add_tpl_20",
        r#"var total = 0;
for (var i = 0; i < 20; i++) total = total + 1;
print(`${total}`);
"#,
        "20",
    ),
    (
        "for_call_str_20",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 20; i++) bump();
print(String(total));
"#,
        "20",
    ),
    (
        "straight_str_20",
        r#"var total = 0;
function bump() { total = total + 1; }
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
print(String(total));
"#,
        "20",
    ),
    (
        "pluseq_20",
        r#"var total = 0;
for (var i = 0; i < 20; i++) total += 1;
print(String(total));
"#,
        "20",
    ),
    (
        "plusplus_20",
        r#"var total = 0;
for (var i = 0; i < 20; i++) total++;
print(String(total));
"#,
        "20",
    ),
    (
        "preplus_20",
        r#"var total = 0;
for (var i = 0; i < 20; i++) ++total;
print(String(total));
"#,
        "20",
    ),
    (
        "loop_in_fn_20",
        r#"var total = 0;
function run() { for (var i = 0; i < 20; i++) total = total + 1; }
run();
print(String(total));
"#,
        "20",
    ),
    (
        "read_in_fn_20",
        r#"var total = 0;
function bump() { total = total + 1; }
function show() { return String(total); }
for (var i = 0; i < 20; i++) bump();
print(show());
"#,
        "20",
    ),
    (
        "tpl_in_fn_20",
        r#"var total = 0;
function bump() { total = total + 1; }
function show() { return `${total}`; }
for (var i = 0; i < 20; i++) bump();
print(show());
"#,
        "20",
    ),
    (
        "closure_20",
        r#"var total = 0;
var bump = function () { total = total + 1; };
for (var i = 0; i < 20; i++) bump();
print(String(total));
"#,
        "20",
    ),
    (
        "method_20",
        r#"var total = 0;
var o = { m: function () { total = total + 1; } };
for (var i = 0; i < 20; i++) o.m();
print(String(total));
"#,
        "20",
    ),
    (
        "while_20",
        r#"var total = 0;
var i = 0;
while (i < 20) { total = total + 1; i = i + 1; }
print(String(total));
"#,
        "20",
    ),
    (
        "dowhile_20",
        r#"var total = 0;
var i = 0;
do { total = total + 1; i = i + 1; } while (i < 20);
print(String(total));
"#,
        "20",
    ),
    (
        "trycatch_20",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 20; i++) { try { bump(); } catch (e) { } }
print(String(total));
"#,
        "20",
    ),
    (
        "cond_20",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 40; i++) { if (i < 20) bump(); }
print(String(total));
"#,
        "20",
    ),
    (
        "nested_20",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 10; i++) for (var j = 0; j < 2; j++) bump();
print(String(total));
"#,
        "20",
    ),
    (
        "foreach_20",
        r#"var total = 0;
var a = [];
for (var i = 0; i < 20; i++) a.push(i);
a.forEach(function () { total = total + 1; });
print(String(total));
"#,
        "20",
    ),
    (
        "calib_zero_then_six_str",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 6; i++) bump();
print(String(total));
"#,
        "6",
    ),
    (
        "calib_five_then_six_str",
        r#"var total = 5;
function bump() { total = total + 1; }
for (var i = 0; i < 6; i++) bump();
print(String(total));
"#,
        "11",
    ),
    (
        "calib_five_then_six_cat",
        r#"var total = 5;
function bump() { total = total + 1; }
for (var i = 0; i < 6; i++) bump();
print("" + total);
"#,
        "11",
    ),
    (
        "new_array_length",
        r#"var K = 2;
function setK() { K = 5; }
setK();
var a = new Array(K);
print("" + a.length);
"#,
        "5",
    ),
    (
        "prop_key_const_global",
        r#"var K = 2;
function setK() { K = 5; }
setK();
var o = { "2": "two", "5": "five" };
print(o[K]);
"#,
        "five",
    ),
    (
        "string_global_grow",
        r#"var s = "";
function add() { s = s + "x"; }
for (var i = 0; i < 6; i++) add();
print(String(s) + ":" + s.length);
"#,
        "xxxxxx:6",
    ),
    (
        "two_reads",
        r#"var n = 0;
function g() { n = n + 1; }
for (var i = 0; i < 6; i++) g();
print(String(n) + String(n));
"#,
        "66",
    ),
    (
        "float_global",
        r#"var t = 0;
function bump() { t = t + 0.5; }
for (var i = 0; i < 6; i++) bump();
print(String(t));
"#,
        "3",
    ),
    (
        "widen_then_str",
        r#"var t = 0;
function bump() { t = t + 1; }
for (var i = 0; i < 6; i++) bump();
t = t + 0.5;
print(String(t));
"#,
        "6.5",
    ),
    (
        "neg_zero_global",
        r#"var z = 0;
function bump() { z = z + 1; }
bump();
z = z - 1;
print(String(z) + ":" + (1 / z));
"#,
        "0:Infinity",
    ),
    (
        "reported_five_instead_of_six",
        r#"var total = 5;
function bump() { total = total + 1; }
bump();
print(String(total));
"#,
        "6",
    ),
    (
        "reported_five_instead_of_six_cat",
        r#"var total = 5;
function bump() { total = total + 1; }
bump();
print("" + total);
"#,
        "6",
    ),
    (
        "reported_five_instead_of_six_tpl",
        r#"var total = 5;
function bump() { total = total + 1; }
bump();
print(`${total}`);
"#,
        "6",
    ),
    (
        "init0_calls1",
        r#"var total = 0;
function bump() { total = total + 1; }
bump();
print(String(total));
"#,
        "1",
    ),
    (
        "init0_loop1",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 1; i++) bump();
print(String(total));
"#,
        "1",
    ),
    (
        "init0_calls2",
        r#"var total = 0;
function bump() { total = total + 1; }
bump();
bump();
print(String(total));
"#,
        "2",
    ),
    (
        "init0_loop2",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 2; i++) bump();
print(String(total));
"#,
        "2",
    ),
    (
        "init0_calls6",
        r#"var total = 0;
function bump() { total = total + 1; }
bump();
bump();
bump();
bump();
bump();
bump();
print(String(total));
"#,
        "6",
    ),
    (
        "init0_loop6",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 6; i++) bump();
print(String(total));
"#,
        "6",
    ),
    (
        "init0_calls10",
        r#"var total = 0;
function bump() { total = total + 1; }
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
print(String(total));
"#,
        "10",
    ),
    (
        "init0_loop10",
        r#"var total = 0;
function bump() { total = total + 1; }
for (var i = 0; i < 10; i++) bump();
print(String(total));
"#,
        "10",
    ),
    (
        "init1_calls1",
        r#"var total = 1;
function bump() { total = total + 1; }
bump();
print(String(total));
"#,
        "2",
    ),
    (
        "init1_loop1",
        r#"var total = 1;
function bump() { total = total + 1; }
for (var i = 0; i < 1; i++) bump();
print(String(total));
"#,
        "2",
    ),
    (
        "init1_calls2",
        r#"var total = 1;
function bump() { total = total + 1; }
bump();
bump();
print(String(total));
"#,
        "3",
    ),
    (
        "init1_loop2",
        r#"var total = 1;
function bump() { total = total + 1; }
for (var i = 0; i < 2; i++) bump();
print(String(total));
"#,
        "3",
    ),
    (
        "init1_calls6",
        r#"var total = 1;
function bump() { total = total + 1; }
bump();
bump();
bump();
bump();
bump();
bump();
print(String(total));
"#,
        "7",
    ),
    (
        "init1_loop6",
        r#"var total = 1;
function bump() { total = total + 1; }
for (var i = 0; i < 6; i++) bump();
print(String(total));
"#,
        "7",
    ),
    (
        "init1_calls10",
        r#"var total = 1;
function bump() { total = total + 1; }
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
print(String(total));
"#,
        "11",
    ),
    (
        "init1_loop10",
        r#"var total = 1;
function bump() { total = total + 1; }
for (var i = 0; i < 10; i++) bump();
print(String(total));
"#,
        "11",
    ),
    (
        "init2_calls1",
        r#"var total = 2;
function bump() { total = total + 1; }
bump();
print(String(total));
"#,
        "3",
    ),
    (
        "init2_loop1",
        r#"var total = 2;
function bump() { total = total + 1; }
for (var i = 0; i < 1; i++) bump();
print(String(total));
"#,
        "3",
    ),
    (
        "init2_calls2",
        r#"var total = 2;
function bump() { total = total + 1; }
bump();
bump();
print(String(total));
"#,
        "4",
    ),
    (
        "init2_loop2",
        r#"var total = 2;
function bump() { total = total + 1; }
for (var i = 0; i < 2; i++) bump();
print(String(total));
"#,
        "4",
    ),
    (
        "init2_calls6",
        r#"var total = 2;
function bump() { total = total + 1; }
bump();
bump();
bump();
bump();
bump();
bump();
print(String(total));
"#,
        "8",
    ),
    (
        "init2_loop6",
        r#"var total = 2;
function bump() { total = total + 1; }
for (var i = 0; i < 6; i++) bump();
print(String(total));
"#,
        "8",
    ),
    (
        "init2_calls10",
        r#"var total = 2;
function bump() { total = total + 1; }
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
print(String(total));
"#,
        "12",
    ),
    (
        "init2_loop10",
        r#"var total = 2;
function bump() { total = total + 1; }
for (var i = 0; i < 10; i++) bump();
print(String(total));
"#,
        "12",
    ),
    (
        "init5_calls1",
        r#"var total = 5;
function bump() { total = total + 1; }
bump();
print(String(total));
"#,
        "6",
    ),
    (
        "init5_loop1",
        r#"var total = 5;
function bump() { total = total + 1; }
for (var i = 0; i < 1; i++) bump();
print(String(total));
"#,
        "6",
    ),
    (
        "init5_calls2",
        r#"var total = 5;
function bump() { total = total + 1; }
bump();
bump();
print(String(total));
"#,
        "7",
    ),
    (
        "init5_loop2",
        r#"var total = 5;
function bump() { total = total + 1; }
for (var i = 0; i < 2; i++) bump();
print(String(total));
"#,
        "7",
    ),
    (
        "init5_calls6",
        r#"var total = 5;
function bump() { total = total + 1; }
bump();
bump();
bump();
bump();
bump();
bump();
print(String(total));
"#,
        "11",
    ),
    (
        "init5_loop6",
        r#"var total = 5;
function bump() { total = total + 1; }
for (var i = 0; i < 6; i++) bump();
print(String(total));
"#,
        "11",
    ),
    (
        "init5_calls10",
        r#"var total = 5;
function bump() { total = total + 1; }
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
print(String(total));
"#,
        "15",
    ),
    (
        "init5_loop10",
        r#"var total = 5;
function bump() { total = total + 1; }
for (var i = 0; i < 10; i++) bump();
print(String(total));
"#,
        "15",
    ),
    (
        "init9_calls1",
        r#"var total = 9;
function bump() { total = total + 1; }
bump();
print(String(total));
"#,
        "10",
    ),
    (
        "init9_loop1",
        r#"var total = 9;
function bump() { total = total + 1; }
for (var i = 0; i < 1; i++) bump();
print(String(total));
"#,
        "10",
    ),
    (
        "init9_calls2",
        r#"var total = 9;
function bump() { total = total + 1; }
bump();
bump();
print(String(total));
"#,
        "11",
    ),
    (
        "init9_loop2",
        r#"var total = 9;
function bump() { total = total + 1; }
for (var i = 0; i < 2; i++) bump();
print(String(total));
"#,
        "11",
    ),
    (
        "init9_calls6",
        r#"var total = 9;
function bump() { total = total + 1; }
bump();
bump();
bump();
bump();
bump();
bump();
print(String(total));
"#,
        "15",
    ),
    (
        "init9_loop6",
        r#"var total = 9;
function bump() { total = total + 1; }
for (var i = 0; i < 6; i++) bump();
print(String(total));
"#,
        "15",
    ),
    (
        "init9_calls10",
        r#"var total = 9;
function bump() { total = total + 1; }
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
print(String(total));
"#,
        "19",
    ),
    (
        "init9_loop10",
        r#"var total = 9;
function bump() { total = total + 1; }
for (var i = 0; i < 10; i++) bump();
print(String(total));
"#,
        "19",
    ),
    (
        "init42_calls1",
        r#"var total = 42;
function bump() { total = total + 1; }
bump();
print(String(total));
"#,
        "43",
    ),
    (
        "init42_loop1",
        r#"var total = 42;
function bump() { total = total + 1; }
for (var i = 0; i < 1; i++) bump();
print(String(total));
"#,
        "43",
    ),
    (
        "init42_calls2",
        r#"var total = 42;
function bump() { total = total + 1; }
bump();
bump();
print(String(total));
"#,
        "44",
    ),
    (
        "init42_loop2",
        r#"var total = 42;
function bump() { total = total + 1; }
for (var i = 0; i < 2; i++) bump();
print(String(total));
"#,
        "44",
    ),
    (
        "init42_calls6",
        r#"var total = 42;
function bump() { total = total + 1; }
bump();
bump();
bump();
bump();
bump();
bump();
print(String(total));
"#,
        "48",
    ),
    (
        "init42_loop6",
        r#"var total = 42;
function bump() { total = total + 1; }
for (var i = 0; i < 6; i++) bump();
print(String(total));
"#,
        "48",
    ),
    (
        "init42_calls10",
        r#"var total = 42;
function bump() { total = total + 1; }
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
bump();
print(String(total));
"#,
        "52",
    ),
    (
        "init42_loop10",
        r#"var total = 42;
function bump() { total = total + 1; }
for (var i = 0; i < 10; i++) bump();
print(String(total));
"#,
        "52",
    ),
];

/// Every case answers node's value on every strict tier.
#[test]
fn global_increment_battery_matches_node_on_every_strict_tier() {
    let Some(jx) = binary() else { return };
    let mut checked = 0usize;
    for &(name, src, want) in CASES {
        for tier in STRICT_TIERS {
            expect_exact(&jx, tier, name, src, want);
            checked += 1;
        }
    }
    println!("{} tier comparisons", checked);
    assert!(checked >= 4 * 200, "battery must stay broad: {} comparisons", checked);
}

/// The native-only shapes behind the finding, on the declining tiers: a clean
/// refusal is fine, a wrong number is not.
#[test]
fn stale_global_constant_shapes_never_answer_wrongly_on_declining_tiers() {
    let Some(jx) = binary() else { return };
    for &(name, src, want) in CASES {
        let interesting = name.starts_with("calib_")
            || name.starts_with("reported_")
            || name.starts_with("init")
            || name.starts_with("new_array_length")
            || name.starts_with("prop_key_")
            || name.starts_with("string_global_")
            || name.starts_with("two_reads")
            || name.starts_with("float_global")
            || name.starts_with("widen_then_str")
            || name.starts_with("neg_zero_global");
        if !interesting {
            continue;
        }
        for tier in DECLINE_TIERS {
            expect_exact_or_clean_decline(&jx, tier, name, src, want);
        }
    }
}

/// The exact shape from the finding, spelled out: six calls to a function that
/// increments a global, then a `String()` read of it.
#[test]
fn six_global_increments_in_a_function_answer_six() {
    let Some(jx) = binary() else { return };
    let src = "var total = 0;\n\
               function bump() { total = total + 1; }\n\
               for (var i = 0; i < 6; i++) bump();\n\
               print(String(total));\n";
    for tier in STRICT_TIERS {
        expect_exact(&jx, tier, "six-increments", src, "6");
    }
    for tier in DECLINE_TIERS {
        expect_exact_or_clean_decline(&jx, tier, "six-increments", src, "6");
    }
}

/// A global initialised to a non-zero constant: the stale fold answered `5`
/// where the six increments make `11`.
#[test]
fn stale_fold_from_a_non_zero_initialiser() {
    let Some(jx) = binary() else { return };
    for src in [
        "var total = 5;\nfunction bump() { total = total + 1; }\nfor (var i = 0; i < 6; i++) bump();\nprint(String(total));\n",
        "var total = 5;\nfunction bump() { total = total + 1; }\nfor (var i = 0; i < 6; i++) bump();\nprint(`${total}`);\n",
        "var total = 5;\nfunction bump() { total = total + 1; }\nfor (var i = 0; i < 6; i++) bump();\nprint(\"\" + total);\n",
    ] {
        for tier in STRICT_TIERS {
            expect_exact(&jx, tier, "init-five", src, "11");
        }
        for tier in DECLINE_TIERS {
            expect_exact_or_clean_decline(&jx, tier, "init-five", src, "11");
        }
    }
}

/// `new Array(K)` on a global a function wrote sized the array from the
/// initialiser: the length must follow the slot.
#[test]
fn array_length_and_property_key_follow_the_written_global() {
    let Some(jx) = binary() else { return };
    let len = "var K = 2;\nfunction setK() { K = 5; }\nsetK();\nvar a = new Array(K);\nprint(\"\" + a.length);\n";
    let key = "var K = 2;\nfunction setK() { K = 5; }\nsetK();\nvar o = { \"2\": \"two\", \"5\": \"five\" };\nprint(o[K]);\n";
    for tier in STRICT_TIERS {
        expect_exact(&jx, tier, "new-array-length", len, "5");
        expect_exact(&jx, tier, "prop-key", key, "five");
    }
}

/// The finding exactly as reported: a global initialised to `5`, one call that
/// increments it, then a string read. node answers `6`; the stale fold answered
/// `5` (the initialiser) on the default tier while `--tier=vm-only` was exact.
#[test]
fn reported_five_instead_of_six() {
    let Some(jx) = binary() else { return };
    for src in [
        "var total = 5;\nfunction bump() { total = total + 1; }\nbump();\nprint(String(total));\n",
        "var total = 5;\nfunction bump() { total = total + 1; }\nbump();\nprint(`${total}`);\n",
    ] {
        for tier in STRICT_TIERS {
            expect_exact(&jx, tier, "reported-5-for-6", src, "6");
        }
        for tier in DECLINE_TIERS {
            expect_exact_or_clean_decline(&jx, tier, "reported-5-for-6", src, "6");
        }
    }
}
