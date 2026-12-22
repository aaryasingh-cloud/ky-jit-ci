//! The Metal admission probe must be cheap.
//!
//! The probe (the interval solver in `src/bin/jx/llvm_entry.rs`) runs before the
//! native path is chosen. When it *declines* a program, the program then runs on
//! the legacy x86-64 emitter anyway — so a probe that spends most of the run on a
//! loop bound it can never settle is pure dead work. Before the fix, the default
//! (`Hybrid`) tier paid 21.9 s of probe time on `fannkuch` against 0.08 s of
//! legacy-native execution: 99.6 % of the run was the probe.
//!
//! This test pins the two things that fix must preserve:
//!
//! 1. **The answer does not change.** The five pinned kernels keep their frozen
//!    checksums, and the same programs that admitted Metal before still admit it
//!    (`fib`, `mandelbrot`, `spectral`) while the same programs that declined it
//!    still decline (`fannkuch`, `nbody`). A faster probe may only ever *decline*
//!    sooner; it may never admit a unit the slow probe refused, and it may not
//!    turn an admission into a decline.
//! 2. **The cost collapses.** On the previously-dominated kernels the default
//!    tier runs within a small multiple of `--tier=legacy-native-only`, instead
//!    of ~200x slower. The bound is deliberately loose — this is a regression
//!    tripwire for "the probe is burning the whole budget again", not a
//!    benchmark.
//!
//! Timing thresholds are generous because CI machines are noisy and this test
//! runs beside the rest of the suite. The pre-fix gap was two orders of
//! magnitude, so a 4x-plus-slack bound still catches a regression while never
//! flaking on a busy machine.

#![cfg(feature = "llvm-backend")]

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// The five pinned kernels and their frozen checksums (BASELINE.md §5.1).
const KERNELS: &[(&str, &str)] = &[
    ("fib", "832040"),
    ("mandelbrot", "97350000"),
    ("spectral", "0"),
    ("fannkuch", "-29539"),
    ("nbody", "-5902"),
];

fn jx() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_jx"))
}

fn kernel_path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("bench/jx/{name}.js"))
}

struct Run {
    code: Option<i32>,
    stdout: String,
    stderr: String,
    wall: Duration,
}

/// A runaway must fail the test, not wedge the suite.
const RUN_TIMEOUT: Duration = Duration::from_secs(240);

fn run(tier: &str, path: &Path) -> Run {
    let start = Instant::now();
    let mut child = Command::new(jx())
        .arg(format!("--tier={tier}"))
        .arg(path)
        .env_remove("JX_FORCE_VM")
        .env_remove("JX_IVDBG")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn jx");
    let deadline = start + RUN_TIMEOUT;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => {
                assert!(
                    Instant::now() < deadline,
                    "{} under --tier={tier} did not finish within {RUN_TIMEOUT:?}",
                    path.display()
                );
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(e) => panic!("waiting on jx: {e}"),
        }
    }
    let out = child.wait_with_output().expect("collect jx output");
    Run {
        code: out.status.code(),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        wall: start.elapsed(),
    }
}

/// The scalar value a kernel prints, or `None` when it did not exit cleanly.
fn printed_value(r: &Run) -> Option<String> {
    if r.code != Some(0) {
        return None;
    }
    // The driver echoes the program's own output. A kernel may print a
    // diagnostic line (the pin census) before its value; the value is the last
    // non-empty line, exactly as `tests/final_net.rs` reads it.
    r.stdout.lines().rev().find(|l| !l.trim().is_empty()).map(|l| l.trim().to_string())
}

/// Whether the program ran on the LLVM/Metal path, from the tier trace.
fn ran_metal(r: &Run) -> bool {
    r.stderr.contains("JX-BACKEND: llvm21-metal")
}

/// Whether the probe declined the program (and it fell back).
fn probe_declined(r: &Run) -> bool {
    r.stderr.contains("JX-METAL-DECLINED") || r.stderr.contains("JX-ALIGNED-RECEIVER: declined")
}

fn run_traced(tier: &str, name: &str) -> Run {
    // `JX_TRACE_TIER` turns on the route trace on stderr.
    let path = kernel_path(name);
    let mut child = Command::new(jx())
        .arg(format!("--tier={tier}"))
        .arg(&path)
        .env("JX_TRACE_TIER", "1")
        .env_remove("JX_FORCE_VM")
        .env_remove("JX_IVDBG")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn jx");
    let start = Instant::now();
    let deadline = start + RUN_TIMEOUT;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => {
                assert!(
                    Instant::now() < deadline,
                    "{name} under --tier={tier} did not finish within {RUN_TIMEOUT:?}"
                );
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(e) => panic!("waiting on jx: {e}"),
        }
    }
    let out = child.wait_with_output().expect("collect jx output");
    Run {
        code: out.status.code(),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        wall: start.elapsed(),
    }
}

#[test]
fn kernel_checksums_are_exact() {
    for (name, want) in KERNELS {
        let r = run("hybrid", &kernel_path(name));
        assert_eq!(
            printed_value(&r).as_deref(),
            Some(*want),
            "{name}: wrong value under the default tier; stderr:\n{}",
            r.stderr
        );
    }
}

#[test]
fn admission_set_is_unchanged() {
    // These three admit Metal, and did before the probe was made cheap. A
    // faster decline must not lose them.
    for name in ["fib", "mandelbrot", "spectral"] {
        let r = run_traced("hybrid", name);
        assert_eq!(r.code, Some(0), "{name} must exit cleanly; stderr:\n{}", r.stderr);
        assert!(
            ran_metal(&r),
            "{name} admitted Metal before the probe-cost fix and must still admit it; stderr:\n{}",
            r.stderr
        );
    }
    // These two decline the native bridge and run on the legacy emitter. A
    // faster probe may decline them sooner, but must not change the verdict.
    for name in ["fannkuch", "nbody"] {
        let r = run_traced("hybrid", name);
        assert_eq!(r.code, Some(0), "{name} must exit cleanly; stderr:\n{}", r.stderr);
        assert!(
            probe_declined(&r),
            "{name} declined Metal before the probe-cost fix and must still decline it; stderr:\n{}",
            r.stderr
        );
        assert!(
            !ran_metal(&r),
            "{name} must not be admitted to Metal; stderr:\n{}",
            r.stderr
        );
    }
}

/// The probe must not dominate a declined kernel's run.
///
/// The pre-fix numbers were fannkuch 21.9 s vs 0.08 s legacy and nbody 5.9 s vs
/// 0.05 s — the probe was the run. After the fix the default tier is close to
/// legacy. `mandelbrot` is the admitted case: its probe is real work (it does
/// admit), so it only has to stay in the same ballpark as before rather than
/// collapse to legacy.
#[test]
fn probe_cost_does_not_dominate_declined_kernels() {
    // The two kernels whose probe used to be ~99 % of the run.
    for name in ["fannkuch", "nbody"] {
        let legacy = min_wall("legacy-native-only", name, 3);
        let hybrid = min_wall("hybrid", name, 3);
        // Generous: allow 4x the legacy run plus two seconds of fixed overhead.
        // The pre-fix ratio was ~270x on fannkuch, so this still catches it.
        let budget = legacy * 4 + Duration::from_secs(2);
        assert!(
            hybrid <= budget,
            "{name}: default tier took {hybrid:?}, legacy-native-only {legacy:?} \
             (budget {budget:?}) — the Metal probe is dominating the run again"
        );
    }
    // The admitted kernel: the probe is legitimate work here, so only require
    // that it did not regress to the old multi-second creep.
    let mandelbrot = min_wall("hybrid", "mandelbrot", 3);
    assert!(
        mandelbrot <= Duration::from_secs(6),
        "mandelbrot: default tier took {mandelbrot:?}, expected a sub-second probe"
    );
}

/// The minimum wall time of `reps` runs — a noisy machine can only make a run
/// slower, so the minimum is the most stable estimate of the real cost.
fn min_wall(tier: &str, name: &str, reps: usize) -> Duration {
    let path = kernel_path(name);
    let mut best: Option<Duration> = None;
    for _ in 0..reps {
        let r = run(tier, &path);
        assert_eq!(r.code, Some(0), "{name} under --tier={tier} failed:\n{}", r.stderr);
        best = Some(best.map_or(r.wall, |b| b.min(r.wall)));
    }
    best.expect("at least one run")
}
