//! Array holes: gap growth, hole rendering, and hole reads, pinned against
//! node v22.24.0.
//!
//! A dense numeric array has no slot that means "absent": the only correct
//! answers for a growth gap are node's own (`[ 1, <2 empty items>, 2 ]` for the
//! inspect form, `[1,null,null,2]` for JSON, and `undefined` for a read). This
//! suite pins that contract on **both** the verified-bytecode tier
//! (`--tier=vm-only`) and the default (hybrid) tier of whatever `jx` binary
//! `cargo` built. Every expected string below was measured against node
//! v22.24.0 on the identical source before being pinned here.
//!
//! The binary is located via `CARGO_TARGET_DIR` / `CARGO_MANIFEST_DIR`; when it
//! is absent each test prints `SKIP` and returns, so `cargo test` never fails
//! merely because the binary was not built.
//!
//! # Known, still-open native answers (documented, `#[ignore]`d here)
//!
//! Two wrong answers survive on the `legacy-x86_64` native tier and are *not*
//! this file's to fix (they need `src/lower/ast_to_ssa.rs`): a hole read typed
//! as a packed numeric element (`a[i] !== undefined` is always true), and
//! `new Array(n)` whose hole slots are zero-filled at allocation. The
//! `#[ignore]`d cases at the bottom of this file pin node's answers so the fix
//! can flip them on.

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
    /// stdout with each line's trailing whitespace trimmed and the lines joined
    /// by one space, so a multi-`print` program compares as one string.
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

/// Compile and run `src` under the tier named by `tier` (`None` = the binary's
/// default), writing it to a scratch file first.
fn run_jx(jx: &Path, src: &str, tier: Option<&str>) -> Run {
    let dir = std::env::temp_dir().join("jx_lane_holes");
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join(format!(
        "holes_{}_{}.js",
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
    let run = spawn(jx, &path, tier);
    let _ = std::fs::remove_file(&path);
    run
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

fn binary() -> Option<PathBuf> {
    let b = find_binary();
    if b.is_none() {
        println!("SKIP: jx binary not found");
    }
    b
}

/// Both tiers this suite holds to node's answer: the verified-bytecode tier and
/// the binary's default (hybrid) tier.
const TIERS: [Option<&str>; 2] = [Some("vm-only"), None];

fn tier_name(tier: Option<&str>) -> &'static str {
    match tier {
        Some("vm-only") => "vm-only",
        _ => "default",
    }
}

/// Exit 0 printing exactly `want` on `tier`.
fn expect_out(jx: &Path, tier: Option<&str>, name: &str, src: &str, want: &str) {
    let run = run_jx(jx, src, tier);
    assert!(
        matches!(run.outcome, Outcome::Ok),
        "{} [{}]: expected exit 0 printing `{}`, got {}",
        name,
        tier_name(tier),
        want,
        run.describe()
    );
    assert_eq!(
        run.out(),
        want,
        "{} [{}]: wrong output for `{}`",
        name,
        tier_name(tier),
        src.replace('\n', " ")
    );
}

// ---------------------------------------------------------------------------
// node's exact answers for a `var a=[1]; a[k]=2` gap growth, as one joined line
// ---------------------------------------------------------------------------

/// The inspect form, the length, the JSON form, and `a[1] === undefined`.
fn gap_expected(k: usize) -> String {
    let inspect = if k == 1 {
        "[ 1, 2 ]".to_string()
    } else if k == 2 {
        "[ 1, <1 empty item>, 2 ]".to_string()
    } else {
        format!("[ 1, <{} empty items>, 2 ]", k - 1)
    };
    let len = k + 1;
    let json = if k == 1 {
        "[1,2]".to_string()
    } else {
        format!("[1,{}2]", "null,".repeat(k - 1))
    };
    let hole_is_undefined = if k == 1 { "false" } else { "true" };
    format!("{} {} {} {}", inspect, len, json, hole_is_undefined)
}

#[test]
fn lane_holes_gap_store_renders_empty_items() {
    let Some(jx) = binary() else { return };
    for tier in TIERS {
        expect_out(
            &jx,
            tier,
            "gap_one",
            "var a=[1]; a[3]=2; print(a);",
            "[ 1, <2 empty items>, 2 ]",
        );
        expect_out(
            &jx,
            tier,
            "gap_two",
            "var a=[1,2]; a[5]=9; print(a); print(a.length);",
            "[ 1, 2, <3 empty items>, 9 ] 6",
        );
    }
}

#[test]
fn lane_holes_json_renders_nulls() {
    let Some(jx) = binary() else { return };
    for tier in TIERS {
        expect_out(
            &jx,
            tier,
            "json_gap",
            "var a=[1]; a[3]=2; print(JSON.stringify(a)); \
             var b=[1,2]; b[5]=9; print(JSON.stringify(b));",
            "[1,null,null,2] [1,2,null,null,null,9]",
        );
    }
}

#[test]
fn lane_holes_gap_property_many_indices() {
    let Some(jx) = binary() else { return };
    for k in [1usize, 2, 3, 5, 8, 13] {
        let src = format!(
            "var a=[1]; a[{}]=2; print(a); print(a.length); \
             print(JSON.stringify(a)); print(a[1]===undefined);",
            k
        );
        let want = gap_expected(k);
        for tier in TIERS {
            expect_out(&jx, tier, &format!("gap_k{}", k), &src, &want);
        }
    }
}

#[test]
fn lane_holes_growth_never_yields_a_wrong_length() {
    let Some(jx) = binary() else { return };
    let src = "var a=[]; for(var i=0;i<100;i++) a.push(i*2); \
               print(a.length); print(a[99]); print(a[50]); print(a[0]);";
    for tier in TIERS {
        expect_out(&jx, tier, "push_growth", src, "100 198 100 0");
    }
}

#[test]
fn lane_holes_never_signal_or_hang() {
    let Some(jx) = binary() else { return };
    let sources = [
        "var a=[1]; a[3]=2; print(a);",
        "var a=[1,2]; a[5]=9; print(a); print(a.length);",
        "var a=new Array(3); print(a.length);",
        "var a=[]; a[100]=1; print(a.length); print(a[0]);",
        "var a=[1,2,3]; a.shift(); a.length=3; print(a);",
        "var a=[1,,3]; print(a); print(JSON.stringify(a));",
    ];
    for (i, src) in sources.iter().enumerate() {
        for tier in TIERS {
            let run = run_jx(&jx, src, tier);
            assert!(
                !matches!(run.outcome, Outcome::Signal(_) | Outcome::Hang),
                "case {} [{}]: must never signal or hang, got {}",
                i,
                tier_name(tier),
                run.describe()
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Known-open native answers: pinned to node, ignored until ast_to_ssa.rs fixes
// the typed hole element read / the `new Array(n)` hole fill.
// ---------------------------------------------------------------------------

#[test]
#[ignore = "needs src/lower/ast_to_ssa.rs: a hole read is typed as a packed numeric element"]
fn lane_holes_known_native_typed_hole_read() {
    let Some(jx) = binary() else { return };
    // node: three defined elements (1, 2, 9); the three holes are undefined.
    let src = "var a=[1,2]; a[5]=9; var n=0; \
               for(var i=0;i<a.length;i++) if(a[i]!==undefined) n++; print(n);";
    for tier in TIERS {
        expect_out(&jx, tier, "typed_hole_read", src, "3");
    }
}

#[test]
#[ignore = "needs src/lower/ast_to_ssa.rs: new Array(n) must allocate holes, not zeroes"]
fn lane_holes_known_native_new_array_holes() {
    let Some(jx) = binary() else { return };
    let src = "var a=new Array(3); print(a[0]); print(a); print(a[1]===undefined);";
    for tier in TIERS {
        expect_out(&jx, tier, "new_array_holes", src, "undefined [ <3 empty items> ] true");
    }
}
