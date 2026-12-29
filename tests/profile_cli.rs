//! The `--profile` CLI path — the end-to-end version of the pinned-set
//! weight model's PROFILE mode.
//!
//! `compute_pinned_set` already takes an `Option<&Profile>` and, in profile
//! mode, scales each pin by the profile's measured entry count for the
//! enclosing function (`t1_speculative::estimate_execution_weight`). What was
//! missing was a way to *load* a profile on the command line. `--profile
//! <path>` closes that: it reads a profile written by
//! `pgo::drift::persistence::save_profile`, converts it to the runtime
//! `Profile`, and hands it to `compute_pinned_set`, so the compass becomes
//! profile-driven.
//!
//! Three things are pinned here:
//!
//! 1. **The weighting scales by the entry counts** — a profile recording `N`
//!    entries for `<main>` multiplies `<main>`'s weighted pins by `N` while
//!    leaving the raw pin count and the program's stdout untouched.
//! 2. **Without the flag, nothing changes** — stdout is byte-identical with and
//!    without `--profile`, and the default (profile-free) weighting is the
//!    static structural estimate.
//! 3. **A bad path is a clean error**, never a wrong answer or a crash.
//!
//! The binary is located the way every other suite here does it, and every
//! case that needs it prints `SKIP` rather than failing when it is absent.
//! Scratch files carry a per-call counter in the name (AGENTS.md §12).

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use jx_ir::pgo::drift::{persistence, SerializedProfile};

/// Wall-clock budget per program.
const TIMEOUT: Duration = Duration::from_secs(30);
/// Poll granularity while waiting for the child.
const POLL: Duration = Duration::from_millis(5);

/// Distinct scratch-file names, per call.
static SCRATCH: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------
// Programs
// ---------------------------------------------------------------------------

/// Object field loads: the lowerer emits a `GuardShape` per access, and there
/// is no loop, so every pin's static weight is exactly `1.0 + 0*10 = 1`. That
/// makes the profile scaling a clean multiple of the entry count.
const OBJ_SRC: &str = "let o = {a: 1, b: 2.5};\nprint(o.a);\nprint(o.b);\n";

/// A `for…of` whose body carries a `GuardBounds` at depth 1, so the static
/// weight is `1.0 + 1*10 = 11` — a second, non-unit structural weight to
/// confirm the profile multiplies the *whole* static estimate, not just a flat
/// 1. (A counted `for (i=0;i<4;…)` discharges its bounds check and pins
/// nothing, so it cannot exercise the loop factor.)
const LOOP_SRC: &str =
    "let a = [1, 2, 3, 4];\nlet s = 0;\nfor (const v of a) { s = s + v; }\nprint(s);\n";

// ---------------------------------------------------------------------------
// Running the binary
// ---------------------------------------------------------------------------

struct Run {
    code: Option<i32>,
    signal: Option<i32>,
    stdout: String,
    stderr: String,
}

impl Run {
    fn describe(&self) -> String {
        match (self.code, self.signal) {
            (Some(0), _) => format!("exited 0, printed `{}`", self.stdout.trim_end()),
            (Some(c), _) => format!("exited {}", c),
            (None, Some(s)) => format!("killed by signal {} — CRASH", s),
            _ => "no exit status".to_string(),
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

/// A fresh scratch path with the given suffix.
fn scratch(suffix: &str) -> PathBuf {
    let dir = std::env::temp_dir().join("jx_profilecli");
    let _ = std::fs::create_dir_all(&dir);
    dir.join(format!(
        "pc_{}_{}.{}",
        std::process::id(),
        SCRATCH.fetch_add(1, Ordering::Relaxed),
        suffix
    ))
}

/// Write `src` to a scratch `.js` file and return its path.
fn write_src(src: &str) -> PathBuf {
    let path = scratch("js");
    std::fs::write(&path, src).expect("write scratch source");
    path
}

/// Write a PGO profile recording `entries` (a `(FId, count)` list) to a scratch
/// file, using the module's own serialization, and return its path.
fn write_profile(entries: &[(u32, u64)]) -> PathBuf {
    let path = scratch("bin");
    let profile = SerializedProfile {
        timestamp: 0,
        trap_counts: Vec::new(),
        call_site_feedback: Vec::new(),
        block_counts: Vec::new(),
        osr_counts: Vec::new(),
        function_entries: entries.iter().map(|(f, c)| (*f, *c)).collect(),
    };
    persistence::save_profile(&profile, &path).expect("save profile");
    path
}

/// Run `jx [--profile p] prog.js`.
/// `--pins` is what asks the driver for the pinned-set report: it is a
/// diagnostic and the default run must keep stderr empty (node parity), so
/// every assertion in this file that reads a metric line must request it.
fn run_jx(jx: &Path, prog: &Path, profile: Option<&Path>) -> Run {
    let mut cmd = Command::new(jx);
    if let Some(p) = profile {
        cmd.arg("--profile").arg(p);
    }
    cmd.arg("--pins");
    cmd.arg(prog).stdout(Stdio::piped()).stderr(Stdio::piped());
    spawn(&mut cmd)
}

/// The same program with no flags at all: the default run.
fn run_jx_default(jx: &Path, prog: &Path) -> Run {
    let mut cmd = Command::new(jx);
    cmd.arg(prog).stdout(Stdio::piped()).stderr(Stdio::piped());
    spawn(&mut cmd)
}

fn spawn(cmd: &mut Command) -> Run {
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            return Run {
                code: Some(-1),
                signal: None,
                stdout: String::new(),
                stderr: format!("could not spawn jx: {}", e),
            }
        }
    };
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let stdout = read_pipe(child.stdout.take());
                let stderr = read_pipe(child.stderr.take());
                use std::os::unix::process::ExitStatusExt;
                return Run {
                    code: status.code(),
                    signal: status.signal(),
                    stdout,
                    stderr,
                };
            }
            Ok(None) => {
                if start.elapsed() > TIMEOUT {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Run {
                        code: None,
                        signal: None,
                        stdout: String::new(),
                        stderr: String::new(),
                    };
                }
                std::thread::sleep(POLL);
            }
            Err(e) => {
                return Run {
                    code: Some(-1),
                    signal: None,
                    stdout: String::new(),
                    stderr: format!("wait failed: {}", e),
                }
            }
        }
    }
}

fn read_pipe(pipe: Option<impl std::io::Read>) -> String {
    let mut b = String::new();
    if let Some(mut p) = pipe {
        let _ = p.read_to_string(&mut b);
    }
    b
}

// ---------------------------------------------------------------------------
// The metric line
// ---------------------------------------------------------------------------

/// One parsed `fn_name: hot_path_pins = N (W)` line.
struct PinLine {
    name: String,
    pins: u32,
    weighted: f64,
}

fn parse_pin_line(line: &str) -> Option<PinLine> {
    let (name, rest) = line.split_once(": hot_path_pins = ")?;
    if name.is_empty() || name.contains(' ') {
        return None;
    }
    let (n, w) = rest.split_once(" (")?;
    let w = w.strip_suffix(')')?;
    Some(PinLine {
        name: name.to_string(),
        pins: n.parse().ok()?,
        weighted: w.parse().ok()?,
    })
}

fn pin_lines(stderr: &str) -> Vec<PinLine> {
    stderr
        .lines()
        .filter(|l| l.contains("hot_path_pins"))
        .map(|l| parse_pin_line(l).unwrap_or_else(|| panic!("malformed metric line: `{}`", l)))
        .collect()
}

/// The `<main>` metric line, or a panic naming the report.
fn main_line(stderr: &str) -> PinLine {
    pin_lines(stderr)
        .into_iter()
        .find(|l| l.name == "<main>")
        .unwrap_or_else(|| panic!("no `<main>` metric line in `{}`", stderr))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// A profile recording `N` entries for `<main>` multiplies `<main>`'s weighted
/// pins by `N`, leaves the raw pin count unchanged, and does not touch stdout.
/// This is the end-to-end form of the profile-mode unit test: the same scaling,
/// reached through the CLI's `--profile` flag and the module's own
/// serialization.
#[test]
fn the_profile_scales_the_weighted_pins_by_the_entry_count() {
    let Some(jx) = binary() else { return };

    for &entries in &[3u64, 7, 50] {
        let prog = write_src(OBJ_SRC);
        let prof = write_profile(&[(1, entries)]); // FId(1) is `<main>`.

        let plain = run_jx(&jx, &prog, None);
        let profiled = run_jx(&jx, &prog, Some(&prof));

        for run in [&plain, &profiled] {
            assert!(run.signal.is_none(), "must never signal: {}", run.describe());
            assert_eq!(run.code, Some(0), "expected exit 0: {}", run.describe());
        }
        // The profile never changes a program's output.
        assert_eq!(
            plain.stdout, profiled.stdout,
            "the profile changed stdout at entries={}",
            entries
        );
        assert_eq!(plain.stdout, "1\n2.5\n", "stdout must be the program's output");

        let base = main_line(&plain.stderr);
        let scaled = main_line(&profiled.stderr);
        assert!(base.pins >= 1, "the object program pins its GuardShape sites");
        // The raw pin count is a compile-time fact: the profile cannot move it.
        assert_eq!(
            base.pins, scaled.pins,
            "the profile changed the raw pin count at entries={}",
            entries
        );
        // The weighted count scales by exactly the entry count. The static
        // weight here is 1.0 per pin (no loop), so `scaled == entries * base`.
        let want = base.weighted * entries as f64;
        assert!(
            (scaled.weighted - want).abs() < 1e-6,
            "weighted pins did not scale by {}: base {} -> {} (want {})",
            entries,
            base.weighted,
            scaled.weighted,
            want
        );
        let _ = std::fs::remove_file(&prog);
        let _ = std::fs::remove_file(&prof);
    }
}

/// The same scaling holds when the static weight is not 1: a loop body's
/// `GuardBounds` at depth 1 has static weight 11, and the profile multiplies
/// that whole estimate by the entry count.
#[test]
fn the_profile_scales_a_looped_program_too() {
    let Some(jx) = binary() else { return };

    let prog = write_src(LOOP_SRC);
    let prof = write_profile(&[(1, 5)]);

    let plain = run_jx(&jx, &prog, None);
    let profiled = run_jx(&jx, &prog, Some(&prof));

    assert_eq!(plain.code, Some(0), "plain: {}", plain.describe());
    assert_eq!(profiled.code, Some(0), "profiled: {}", profiled.describe());
    assert_eq!(plain.stdout, profiled.stdout, "the profile changed stdout");
    assert_eq!(plain.stdout, "10\n", "stdout must be the program's output (1+2+3+4)");

    let base = main_line(&plain.stderr);
    let scaled = main_line(&profiled.stderr);
    assert_eq!(base.pins, scaled.pins, "the profile changed the raw pin count");
    assert!(
        base.weighted > base.pins as f64,
        "a pin inside a loop outweighs its raw count (static weight > 1)"
    );
    let want = base.weighted * 5.0;
    assert!(
        (scaled.weighted - want).abs() < 1e-6,
        "weighted pins did not scale by 5: base {} -> {} (want {})",
        base.weighted,
        scaled.weighted,
        want
    );
    let _ = std::fs::remove_file(&prog);
    let _ = std::fs::remove_file(&prof);
}

/// Without `--profile`, the compile is byte-identical to before: stdout is the
/// program's output and the weighting is the static structural estimate (the
/// default path the pins suites pin).
#[test]
fn without_the_profile_the_output_is_byte_identical() {
    let Some(jx) = binary() else { return };

    for src in [OBJ_SRC, LOOP_SRC] {
        let prog = write_src(src);
        // The DEFAULT run (no `--pins`, no `--profile`) writes nothing to
        // stderr: the metric is a diagnostic and a program's stderr must match
        // node's (empty), which AGENTS.md §5.2 requires of every host line.
        let plain = run_jx_default(&jx, &prog);
        assert!(plain.signal.is_none(), "must never signal: {}", plain.describe());
        assert_eq!(plain.code, Some(0), "expected exit 0: {}", plain.describe());
        assert!(
            plain.stderr.trim().is_empty(),
            "a default run must not write to stderr, got `{}`",
            plain.stderr
        );
        // `--pins` is what reports the metric, and stderr then carries metric
        // lines only.
        let run = run_jx(&jx, &prog, None);
        assert!(run.signal.is_none(), "must never signal: {}", run.describe());
        assert_eq!(run.code, Some(0), "expected exit 0: {}", run.describe());
        assert_eq!(run.stdout, plain.stdout, "--pins must not change stdout");
        let lines = pin_lines(&run.stderr);
        assert!(!lines.is_empty(), "`--pins` reports the metric");
        for l in run.stderr.lines().filter(|l| !l.trim().is_empty()) {
            assert!(
                l.contains("hot_path_pins"),
                "stderr must carry only metric lines, got `{}`",
                l
            );
        }
        let _ = std::fs::remove_file(&prog);
    }
}

/// A profile path that does not exist (or is not a profile) is a clean non-zero
/// exit with a message — never a wrong answer, never a crash.
#[test]
fn a_missing_profile_file_is_a_clean_error() {
    let Some(jx) = binary() else { return };

    let prog = write_src(OBJ_SRC);
    let missing = scratch("nope");
    let _ = std::fs::remove_file(&missing); // ensure it is absent
    let run = run_jx(&jx, &prog, Some(&missing));
    assert!(run.signal.is_none(), "a bad profile must not signal: {}", run.describe());
    assert_eq!(run.code, Some(2), "a bad profile path is a usage error: {}", run.describe());
    assert!(
        run.stderr.contains("profile"),
        "the error should name the profile: `{}`",
        run.stderr.trim()
    );
    let _ = std::fs::remove_file(&prog);
}
