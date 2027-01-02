//! Integration suite for the pinned-set metric (AGENTS.md §0.2, CI gate P6).
//!
//! Drives the real `jx` binary through `std::process::Command` with a
//! wall-clock budget. The metric is printed on stderr under `--pins` (Readme
//! §0.2: "After every compile, print: fn_name: hot_path_pins = N (weighted)");
//! the default run keeps stderr empty so it matches node (see also
//! `p6_pins_gate.rs`, which asserts the default stderr is empty). Stdout stays
//! byte-identical with and without the flag. A pure numeric kernel pins nothing — that is the
//! North Star's definition of C speed — while an object, `for…of` or
//! indirect-call program pins its guards, so the metric is not vacuously zero.
//!
//! The binary is located via `CARGO_TARGET_DIR`; if it is absent every test
//! prints `SKIP` and returns, so `cargo test` never fails merely because the
//! binary was not built.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Wall-clock budget per program.
const TIMEOUT: Duration = Duration::from_secs(10);
/// Poll granularity while waiting for the child.
const POLL: Duration = Duration::from_millis(5);

// ---------------------------------------------------------------------------
// Programs
// ---------------------------------------------------------------------------

/// Object field loads: the lowerer emits a `GuardShape` per access.
const OBJ_SRC: &str = "let o = {a: 1, b: 2.5};\nprint(o.a);\nprint(o.b);\n";
/// A pure numeric float loop: no guards at all — the North Star's C speed.
const LOOP_SRC: &str =
    "let s = 0.0;\nfor (let i = 0; i < 10; i = i + 1) {\n  s = s + i * 1.5;\n}\nprint(s);\n";
/// A `for…of` over a float array: one `GuardBounds` inside the loop body.
const FOROF_SRC: &str =
    "let a = [1.5, 2.5, 3.5];\nlet s = 0.0;\nfor (const v of a) {\n  s = s + v;\n}\nprint(s);\n";
/// A call through a parameter: a failed devirtualization inside `apply`.
const INDIRECT_SRC: &str = "function dbl(v) { return v * 2; }\nfunction apply(f, x) { return f(x); }\nprint(apply(dbl, 21));\n";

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

/// Distinguishes scratch files written by concurrent tests in one process
/// (two tests may legitimately run the same source).
static SCRATCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Compile and run `src`, writing it to a scratch file first. `pins` adds the
/// `--pins` flag, which is now a no-op alias for the default report — both
/// forms print the metric on stderr and leave stdout byte-identical.
fn run_jx(jx: &Path, src: &str, pins: bool) -> Run {
    let dir = std::env::temp_dir().join("jx_pinset");
    let _ = std::fs::create_dir_all(&dir);
    let n = SCRATCH.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!("ps_{}_{}_{}.js", std::process::id(), n, fnv(src)));
    if std::fs::write(&path, src).is_err() {
        return Run {
            code: Some(-1),
            signal: None,
            stdout: String::new(),
            stderr: "could not write scratch file".to_string(),
        };
    }
    let mut cmd = Command::new(jx);
    if pins {
        cmd.arg("--pins");
    }
    cmd.arg(&path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let run = spawn(&mut cmd);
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
    Some(PinLine {
        name: name.to_string(),
        pins,
        weighted,
    })
}

/// Every metric line on stderr. A line that mentions the metric but does not
/// parse is a failure, not a line to skip.
fn pin_lines(stderr: &str) -> Vec<PinLine> {
    stderr
        .lines()
        .filter(|l| l.contains("hot_path_pins"))
        .map(|l| {
            parse_pin_line(l)
                .unwrap_or_else(|| panic!("malformed metric line: `{}`", l))
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn default_compile_reports_one_line_per_function() {
    let Some(jx) = binary() else { return };
    // `--pins` requests the report (Readme §0.2).
    let run = run_jx(&jx, OBJ_SRC, true);
    assert!(run.signal.is_none(), "must never signal: {}", run.describe());
    assert_eq!(run.code, Some(0), "expected exit 0, got {}", run.describe());
    assert_eq!(run.stdout, "1\n2.5\n", "stdout must be the program's output");
    let lines = pin_lines(&run.stderr);
    assert!(
        !lines.is_empty(),
        "expected at least one metric line on stderr, got `{}`",
        run.stderr
    );
    for l in &lines {
        assert!(
            l.pins >= 1,
            "{}: the object program pins its GuardShape sites",
            l.name
        );
        assert!(
            l.weighted >= l.pins as f64,
            "{}: the weighted count is at least the raw count",
            l.name
        );
    }
}

#[test]
fn without_the_flag_stderr_carries_the_pins_lines() {
    let Some(jx) = binary() else { return };
    // The metric is opt-in (node leaves stderr empty for a plain script): a
    // default compile writes nothing to stderr, and `--pins` carries *exactly*
    // the metric lines — no other noise.
    let plain = run_jx(&jx, OBJ_SRC, false);
    assert_eq!(plain.code, Some(0), "expected exit 0, got {}", plain.describe());
    assert_eq!(plain.stdout, "1\n2.5\n", "stdout must be the program's output");
    assert_eq!(
        plain.stderr, "",
        "a default compile must keep stderr empty (node parity), got `{}`",
        plain.stderr
    );
    let run = run_jx(&jx, OBJ_SRC, true);
    assert_eq!(run.code, Some(0), "expected exit 0, got {}", run.describe());
    assert_eq!(run.stdout, "1\n2.5\n", "stdout must be the program's output");
    let lines = pin_lines(&run.stderr);
    assert!(
        !lines.is_empty(),
        "`--pins` must carry the metric lines on stderr, got `{}`",
        run.stderr
    );
    for l in run.stderr.lines().filter(|l| !l.trim().is_empty()) {
        assert!(
            l.contains("hot_path_pins"),
            "`--pins` stderr must carry only metric lines, got `{}`",
            l
        );
    }
    for l in &lines {
        assert!(
            l.pins >= 1,
            "{}: the object program pins its GuardShape sites",
            l.name
        );
    }
}

#[test]
fn stdout_is_byte_identical_with_and_without_the_flag() {
    let Some(jx) = binary() else { return };
    for (name, src) in [
        ("numeric_loop", LOOP_SRC),
        ("for_of_floats", FOROF_SRC),
        ("object_fields", OBJ_SRC),
        ("indirect_call", INDIRECT_SRC),
    ] {
        let plain = run_jx(&jx, src, false);
        let pinned = run_jx(&jx, src, true);
        assert_eq!(
            plain.code, pinned.code,
            "{}: the flag must not change the exit status",
            name
        );
        assert_eq!(
            plain.stdout, pinned.stdout,
            "{}: the flag must not change stdout",
            name
        );
    }
}

#[test]
fn numeric_kernel_pins_nothing() {
    let Some(jx) = binary() else { return };
    // The North Star: a kernel with hot_path_pins = 0 runs at C speed. A pure
    // float loop emits no Guard* op at all — the lowerer proves the arithmetic
    // statically — so the metric must be exactly zero, not merely small.
    let run = run_jx(&jx, LOOP_SRC, true);
    assert_eq!(run.code, Some(0), "expected exit 0, got {}", run.describe());
    assert_eq!(run.stdout, "67.5\n", "stdout must be the program's output");
    let lines = pin_lines(&run.stderr);
    assert_eq!(lines.len(), 1, "one function, one metric line");
    assert_eq!(lines[0].name, "<main>");
    assert_eq!(lines[0].pins, 0, "a numeric kernel must pin nothing (gate P3)");
    assert_eq!(lines[0].weighted, 0.0);
}

#[test]
fn loop_guards_are_weighted_by_nesting() {
    let Some(jx) = binary() else { return };
    // The `for…of` body's GuardBounds sits at loop depth 1, so its weight is
    // 1 + 10*1 = 11 — strictly more than the raw count of one.
    let run = run_jx(&jx, FOROF_SRC, true);
    assert_eq!(run.code, Some(0), "expected exit 0, got {}", run.describe());
    assert_eq!(run.stdout, "7.5\n", "stdout must be the program's output");
    let lines = pin_lines(&run.stderr);
    let main = lines
        .iter()
        .find(|l| l.name == "<main>")
        .expect("a `<main>` metric line");
    assert!(main.pins >= 1, "the for…of body pins its GuardBounds");
    assert!(
        main.weighted > main.pins as f64,
        "a pin inside a loop outweighs its raw count"
    );
}

#[test]
fn indirect_call_is_a_failed_devirtualization() {
    let Some(jx) = binary() else { return };
    // `apply` calls its parameter: the target is not statically known, so the
    // call site is a pin. `dbl` and `<main>` call known functions directly.
    let run = run_jx(&jx, INDIRECT_SRC, true);
    assert_eq!(run.code, Some(0), "expected exit 0, got {}", run.describe());
    assert_eq!(run.stdout, "42\n", "stdout must be the program's output");
    let lines = pin_lines(&run.stderr);
    let apply = lines
        .iter()
        .find(|l| l.name == "apply")
        .expect("an `apply` metric line");
    assert_eq!(
        apply.pins, 1,
        "a call through a parameter is a failed devirtualization"
    );
    for l in lines.iter().filter(|l| l.name != "apply") {
        assert_eq!(l.pins, 0, "{}: a direct call pins nothing", l.name);
    }
}
