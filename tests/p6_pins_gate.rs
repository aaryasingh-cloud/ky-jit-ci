//! CI gate P6 — the pinned-set ratchet (AGENTS.md §0.2, Readme.md §0.2).
//!
//! The pinned-set metric is only *evaluable* if a regression in it fails the
//! build. This suite compiles the five benchmark kernels and asserts every
//! function's pin counts stay at or below the ceilings recorded here — today's
//! measured values. Any future increase (a new `Guard*`, a new
//! failed-devirtualization `CallIC`, a deeper loop) fails the gate; that is
//! what turns the metric from "reportable" into "evaluable".
//!
//! The ceilings are compile-time facts, not timings. `compute_pinned_set`
//! counts `Op::Guard*` and failed-devirtualization `Call`/`TailCall` sites in
//! the lowered IR and weights them structurally (`1.0 + loop_depth*10`; the
//! AOT driver attaches no PGO profile, so the weight is the static estimate —
//! see `t1_speculative::estimate_execution_weight`). The numbers are therefore
//! deterministic and independent of machine load. Each kernel is compiled
//! three times and the three stderr reports must be byte-identical before the
//! ratchet is applied — the determinism the gate's soundness rests on, checked
//! in the same run rather than taken on trust.
//!
//! Measured 2026-10-23 against the debug `jx` built from this tree. Re-measure
//! and re-pin when a change *legitimately* moves a number; never lower a
//! ceiling to make a regression pass.
//!
//! The binary is located via `CARGO_TARGET_DIR`/`CARGO_MANIFEST_DIR`; if it is
//! absent every case prints `SKIP` and returns, so `cargo test` never fails
//! merely because the binary was not built.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Wall-clock budget per compile+run. Generous: the kernels are fast, but the
/// box is shared and under load, and a hang must be reported, not raced.
const TIMEOUT: Duration = Duration::from_secs(60);
/// Poll granularity while waiting for the child.
const POLL: Duration = Duration::from_millis(5);

// ---------------------------------------------------------------------------
// The ratchet ceilings
// ---------------------------------------------------------------------------

/// One kernel's ratchet ceiling: the file stem under `bench/jx/`, and the
/// `(function name, max unweighted pins, max weighted pins)` per function.
struct Ceiling {
    kernel: &'static str,
    fns: &'static [(&'static str, u32, f64)],
}

/// Today's measured ceilings, pinned as the ratchet (unweighted / weighted):
/// `fib` `<main>` 0/0 and `fib` 0/0 · `mandelbrot` `<main>` 0/0 ·
/// `spectral` `<main>` 2/42 · `fannkuch` `<main>` 9/169 · `nbody` `<main>` 6/156.
const CEILINGS: &[Ceiling] = &[
    Ceiling { kernel: "fib", fns: &[("<main>", 0, 0.0), ("fib", 0, 0.0)] },
    Ceiling { kernel: "mandelbrot", fns: &[("<main>", 0, 0.0)] },
    Ceiling { kernel: "spectral", fns: &[("<main>", 2, 42.0)] },
    Ceiling { kernel: "fannkuch", fns: &[("<main>", 9, 169.0)] },
    Ceiling { kernel: "nbody", fns: &[("<main>", 6, 156.0)] },
];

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

/// Locate `bench/jx/<stem>.js` relative to the crate root (or the cwd).
fn find_kernel(stem: &str) -> Option<PathBuf> {
    let rel = format!("bench/jx/{}.js", stem);
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(m) = std::env::var("CARGO_MANIFEST_DIR") {
        candidates.push(PathBuf::from(m).join(&rel));
    }
    candidates.push(PathBuf::from(&rel));
    candidates.into_iter().find(|p| p.is_file())
}

/// Compile and run the kernel at `path`. The metric prints by default, so no
/// flag is passed.
/// `--pins` asks for the pinned-set report; the default run keeps stderr empty
/// (node parity), so the gate has to request the metric it ratchets on.
fn run_jx(jx: &Path, path: &Path) -> Run {
    let mut cmd = Command::new(jx);
    cmd.arg("--pins");
    cmd.arg(path).stdout(Stdio::piped()).stderr(Stdio::piped());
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
                return Run { code: status.code(), signal: status.signal(), stdout, stderr };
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

/// Parse a metric line. `None` for anything that is not exactly
/// `name: hot_path_pins = N (W)`, with `name` non-empty and free of spaces.
fn parse_pin_line(line: &str) -> Option<PinLine> {
    let (name, rest) = line.split_once(": hot_path_pins = ")?;
    if name.is_empty() || name.contains(' ') {
        return None;
    }
    let (n, w) = rest.split_once(" (")?;
    let w = w.strip_suffix(')')?;
    let pins: u32 = n.parse().ok()?;
    let weighted: f64 = w.parse().ok()?;
    Some(PinLine { name: name.to_string(), pins, weighted })
}

/// Every metric line on stderr. A line that mentions the metric but does not
/// parse is a failure, not a line to skip.
fn pin_lines(stderr: &str) -> Vec<PinLine> {
    stderr
        .lines()
        .filter(|l| l.contains("hot_path_pins"))
        .map(|l| parse_pin_line(l).unwrap_or_else(|| panic!("malformed metric line: `{}`", l)))
        .collect()
}

// ---------------------------------------------------------------------------
// The gate
// ---------------------------------------------------------------------------

#[test]
fn p6_pinned_set_ratchet() {
    let Some(jx) = binary() else { return };
    for c in CEILINGS {
        let Some(path) = find_kernel(c.kernel) else {
            println!("SKIP: bench/jx/{}.js not found", c.kernel);
            continue;
        };

        // Determinism first: three compiles must report byte-identically. Pin
        // counts are compile-time facts, so a divergence is a real defect (a
        // nondeterministic compile), not machine noise.
        let mut reports: Vec<String> = Vec::with_capacity(3);
        for run_no in 0..3 {
            let run = run_jx(&jx, &path);
            assert!(
                run.signal.is_none(),
                "{}: must never signal: {}",
                c.kernel,
                run.describe()
            );
            assert_eq!(
                run.code,
                Some(0),
                "{}: expected exit 0 on run {}, got {}",
                c.kernel,
                run_no + 1,
                run.describe()
            );
            reports.push(run.stderr);
        }
        assert_eq!(
            reports[0], reports[1],
            "{}: pins report is not deterministic (run 1 vs run 2)",
            c.kernel
        );
        assert_eq!(
            reports[1], reports[2],
            "{}: pins report is not deterministic (run 2 vs run 3)",
            c.kernel
        );

        let lines = pin_lines(&reports[0]);

        // Per-function ratchet: each named function's unweighted and weighted
        // counts must stay at or below the ceiling.
        for (name, max_pins, max_weighted) in c.fns {
            let l = lines
                .iter()
                .find(|l| &l.name == name)
                .unwrap_or_else(|| {
                    panic!(
                        "{}: no metric line for `{}` in report `{}`",
                        c.kernel, name, reports[0]
                    )
                });
            assert!(
                l.pins <= *max_pins,
                "{}: {}: unweighted pins {} exceed the ceiling {} — a pin regression (gate P6)",
                c.kernel,
                name,
                l.pins,
                max_pins
            );
            assert!(
                l.weighted <= *max_weighted,
                "{}: {}: weighted pins {} exceed the ceiling {} — a pin regression (gate P6)",
                c.kernel,
                name,
                l.weighted,
                max_weighted
            );
        }

        // Kernel-total ratchet: catches a *new* function that pins something
        // the per-function table does not name (the sum can only grow).
        let total_weighted: f64 = lines.iter().map(|l| l.weighted).sum();
        let ceiling_total: f64 = c.fns.iter().map(|(_, _, w)| *w).sum();
        assert!(
            total_weighted <= ceiling_total,
            "{}: total weighted pins {} exceed the ceiling {} — a pin regression (gate P6)",
            c.kernel,
            total_weighted,
            ceiling_total
        );
    }
}
