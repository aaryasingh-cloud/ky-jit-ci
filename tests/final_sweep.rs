//! FINAL VERIFICATION SWEEP — a second differential corpus against `node` (V8).
//!
//! [`tests/final_audit.rs`](final_audit.rs) carries the first 187 programs.
//! This file adds 198 more, concentrated on the areas the final audit was
//! thinnest on: xmm register pressure (24+ live float locals), floats that
//! cross a call boundary, loop-carried floats reassigned through a temp,
//! mutable globals driven through the shared globals area, object shape
//! propagation, `switch`/`do…while`/`for…of`/`for…in` nesting, and `typeof`.
//!
//! Three tables, because a verification sweep has to say which failures are
//! bugs and which are documented limitations:
//!
//!   * [`corpus`] — must agree with `node`, or both must reject the program.
//!   * [`limitations`] — `jx` rejects cleanly (a non-zero exit, no crash) where
//!     `node` succeeds. These are missing features, not miscompiles.
//!   * [`open_bugs`] — `jx` produces a wrong answer, a crash, or a hang. Each
//!     entry is *asserted to still be broken*, so fixing one fails this test
//!     until the entry is removed. That keeps the list honest.
//!
//! A crash or a hang is always a failure, whatever `node` did. The binary is
//! located via `CARGO_TARGET_DIR`; if it (or `node`) is absent every case
//! prints `SKIP` and the test returns.
//!
//! ## Known-acceptable divergences (asserted, never reported as bugs)
//!   * integer `/` and `%` truncate toward zero (deliberate; matches
//!     `src/reference/interpreter.rs`).
//!   * booleans print as `1`/`0` rather than `true`/`false`.
//!   * `class`/`this`/`new`/`prototype`/`Math`/`Date`/`performance`/`console`/
//!     `eval`/`Function`/`with`/`Proxy`/`Reflect` are unsupported and error
//!     cleanly. `Proxy`/`Reflect` parse and are rejected by the lowering.
//!   * array growth errors cleanly.
//!   * `switch` on a string discriminant errors cleanly.
//!   * `typeof` on a field load errors cleanly.
//!   * a `let` in one `case` clause is not visible in the next.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// Wall-clock budget per program, for both `jx` and `node`.
const TIMEOUT: Duration = Duration::from_secs(10);
/// Poll granularity while waiting for a child.
const POLL: Duration = Duration::from_millis(5);

// ---------------------------------------------------------------------------
// Outcome classification
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Outcome {
    Ok,
    Err,
    Signal,
    Hang,
    Panic,
}

impl Outcome {
    fn label(self) -> &'static str {
        match self {
            Outcome::Ok => "Ok",
            Outcome::Err => "Err",
            Outcome::Signal => "Signal",
            Outcome::Hang => "Hang",
            Outcome::Panic => "Panic",
        }
    }
}

struct Run {
    outcome: Outcome,
    stdout: String,
    stderr: String,
}

// ---------------------------------------------------------------------------
// Process plumbing
// ---------------------------------------------------------------------------

fn find_binary() -> Option<PathBuf> {
    let names = ["jx", "jx.exe"];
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
        for name in &names {
            let p = dir.join(name);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

fn find_node() -> Option<PathBuf> {
    for c in ["node", "nodejs"] {
        if let Ok(out) = Command::new(c).arg("--version").output() {
            if out.status.success() {
                return Some(PathBuf::from(c));
            }
        }
    }
    None
}

fn sanitize(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_alphanumeric() { c } else { '_' })
        .collect()
}

fn cleanup(paths: &[PathBuf]) {
    for p in paths {
        let _ = fs::remove_file(p);
    }
}

/// Run `bin` on `src` with a hard wall-clock budget, capturing stdout/stderr
/// through files so a chatty program can never deadlock on a full pipe.
fn run(bin: &Path, src: &str, tag: &str, prelude: &str) -> Run {
    static SEQ: AtomicUsize = AtomicUsize::new(0);
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let base = std::env::temp_dir().join(format!(
        "jx-sweep-{}-{}-{}",
        std::process::id(),
        sanitize(tag),
        n
    ));
    let js = base.with_extension("js");
    let outp = base.with_extension("out");
    let errp = base.with_extension("err");

    let broken = |m: String| Run {
        outcome: Outcome::Err,
        stdout: String::new(),
        stderr: m,
    };

    let full = format!("{}{}", prelude, src);
    if let Err(e) = fs::write(&js, full) {
        return broken(format!("cannot write {}: {}", js.display(), e));
    }
    let stdout_file = match fs::File::create(&outp) {
        Ok(f) => f,
        Err(e) => return broken(format!("cannot create {}: {}", outp.display(), e)),
    };
    let stderr_file = match fs::File::create(&errp) {
        Ok(f) => f,
        Err(e) => return broken(format!("cannot create {}: {}", errp.display(), e)),
    };

    let mut child = match Command::new(bin)
        .arg(&js)
        .stdout(Stdio::from(stdout_file))
        .stderr(Stdio::from(stderr_file))
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            cleanup(&[js, outp, errp]);
            return broken(format!("cannot spawn {}: {}", bin.display(), e));
        }
    };

    let start = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(s)) => break Some(s),
            Ok(None) => {
                if start.elapsed() >= TIMEOUT {
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                std::thread::sleep(POLL);
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                cleanup(&[js, outp, errp]);
                return broken(format!("wait failed: {}", e));
            }
        }
    };

    let stdout = fs::read_to_string(&outp).unwrap_or_default();
    let stderr = fs::read_to_string(&errp).unwrap_or_default();
    cleanup(&[js, outp, errp]);

    let outcome = match status {
        None => Outcome::Hang,
        Some(s) => {
            let panicked = stderr
                .lines()
                .any(|l| l.contains("panicked") || l.contains("fatal runtime error"));
            if panicked {
                Outcome::Panic
            } else if exit_signal(&s).is_some() {
                Outcome::Signal
            } else {
                match s.code() {
                    Some(0) => Outcome::Ok,
                    Some(_) => Outcome::Err,
                    None => Outcome::Err,
                }
            }
        }
    };

    Run {
        outcome,
        stdout,
        stderr,
    }
}

#[cfg(unix)]
fn exit_signal(s: &std::process::ExitStatus) -> Option<i32> {
    use std::os::unix::process::ExitStatusExt;
    s.signal()
}

#[cfg(not(unix))]
fn exit_signal(_s: &std::process::ExitStatus) -> Option<i32> {
    None
}

// ---------------------------------------------------------------------------
// Output normalization
// ---------------------------------------------------------------------------

/// Collapse to one comparable token per printed value. Numbers are compared
/// numerically so `1` and `1.0` agree; booleans are folded to `1`/`0`.
fn normalize(s: &str) -> String {
    s.lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .map(|l| match l {
            "true" => "1".to_string(),
            "false" => "0".to_string(),
            other => match other.parse::<f64>() {
                Ok(f) if f.is_finite() && f.fract() == 0.0 && f.abs() < 1e15 => {
                    format!("{}", f as i64)
                }
                _ => other.to_string(),
            },
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Does node's output describe a value the compiled path cannot represent?
fn node_unrepresentable(out: &str) -> bool {
    let o = out.trim();
    o.is_empty()
        || o == "undefined"
        || o.starts_with('{')
        || o.starts_with('[')
        || o.contains("[object")
        || o.contains("function")
        || o.contains("Symbol")
        || o.contains("null")
}

/// Is this the deliberate integer-truncating `/` and `%`? Only when *every*
/// token of `jx`'s answer is the value of the matching token of `node`'s
/// truncated toward zero — a float that merely differs is a real mismatch.
fn is_truncation(jx_out: &str, nd_out: &str) -> bool {
    let jx_t: Vec<&str> = jx_out.split_whitespace().collect();
    let nd_t: Vec<&str> = nd_out.split_whitespace().collect();
    if jx_t.len() != nd_t.len() || jx_t.is_empty() {
        return false;
    }
    jx_t.iter().zip(nd_t.iter()).all(|(j, n)| {
        let nj = match n.parse::<f64>() {
            Ok(v) => v,
            Err(_) => return j == n,
        };
        if nj.fract() == 0.0 {
            return j == n;
        }
        match j.parse::<f64>() {
            Ok(vj) => vj == nj.trunc(),
            Err(_) => false,
        }
    })
}

// ---------------------------------------------------------------------------
// The tables
// ---------------------------------------------------------------------------

struct Case {
    cat: &'static str,
    name: &'static str,
    src: &'static str,
    /// Why this case is expected to diverge. Empty for `corpus`.
    note: &'static str,
}

fn corpus() -> Vec<Case> {
    let mut v: Vec<Case> = Vec::new();
    let mut add = |cat: &'static str, name: &'static str, src: &'static str| {
        v.push(Case { cat, name, src, note: "" })
    };

    add("xmm_pressure", "xp_24_sum", "let v0 = 0.5;\nlet v1 = 1.25;\nlet v2 = -3.75;\nlet v3 = 2.0;\nlet v4 = 0.0;\nlet v5 = 1e-20;\nlet v6 = 1.5e10;\nlet v7 = -0.0;\nlet v8 = 123.456;\nlet v9 = 0.5;\nlet v10 = 1.25;\nlet v11 = -3.75;\nlet v12 = 2.0;\nlet v13 = 0.0;\nlet v14 = 1e-20;\nlet v15 = 1.5e10;\nlet v16 = -0.0;\nlet v17 = 123.456;\nlet v18 = 0.5;\nlet v19 = 1.25;\nlet v20 = -3.75;\nlet v21 = 2.0;\nlet v22 = 0.0;\nlet v23 = 1e-20;\nprint(v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7 + v8 + v9 + v10 + v11 + v12 + v13 + v14 + v15 + v16 + v17 + v18 + v19 + v20 + v21 + v22 + v23);");
    add("xmm_pressure", "xp_24_loop", "let v0 = 0.5;\nlet v1 = 1.25;\nlet v2 = -3.75;\nlet v3 = 2.0;\nlet v4 = 0.0;\nlet v5 = 1e-20;\nlet v6 = 1.5e10;\nlet v7 = -0.0;\nlet v8 = 123.456;\nlet v9 = 0.5;\nlet v10 = 1.25;\nlet v11 = -3.75;\nlet v12 = 2.0;\nlet v13 = 0.0;\nlet v14 = 1e-20;\nlet v15 = 1.5e10;\nlet v16 = -0.0;\nlet v17 = 123.456;\nlet v18 = 0.5;\nlet v19 = 1.25;\nlet v20 = -3.75;\nlet v21 = 2.0;\nlet v22 = 0.0;\nlet v23 = 1e-20;\nlet acc = 0.0;\nfor (let it = 0; it < 3; it = it + 1) {\n  v0 = v0 * 1.0000001 + 0.5;\n  v3 = v3 * 1.0000001 + 0.5;\n  v6 = v6 * 1.0000001 + 0.5;\n  v9 = v9 * 1.0000001 + 0.5;\n  v12 = v12 * 1.0000001 + 0.5;\n  v15 = v15 * 1.0000001 + 0.5;\n  v18 = v18 * 1.0000001 + 0.5;\n  v21 = v21 * 1.0000001 + 0.5;\n  acc = acc + v0 * v23;\n}\nprint(acc);\nprint(v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7 + v8 + v9 + v10 + v11 + v12 + v13 + v14 + v15 + v16 + v17 + v18 + v19 + v20 + v21 + v22 + v23);");
    add("xmm_pressure", "xp_26_sum", "let v0 = 0.5;\nlet v1 = 1.25;\nlet v2 = -3.75;\nlet v3 = 2.0;\nlet v4 = 0.0;\nlet v5 = 1e-20;\nlet v6 = 1.5e10;\nlet v7 = -0.0;\nlet v8 = 123.456;\nlet v9 = 0.5;\nlet v10 = 1.25;\nlet v11 = -3.75;\nlet v12 = 2.0;\nlet v13 = 0.0;\nlet v14 = 1e-20;\nlet v15 = 1.5e10;\nlet v16 = -0.0;\nlet v17 = 123.456;\nlet v18 = 0.5;\nlet v19 = 1.25;\nlet v20 = -3.75;\nlet v21 = 2.0;\nlet v22 = 0.0;\nlet v23 = 1e-20;\nlet v24 = 1.5e10;\nlet v25 = -0.0;\nprint(v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7 + v8 + v9 + v10 + v11 + v12 + v13 + v14 + v15 + v16 + v17 + v18 + v19 + v20 + v21 + v22 + v23 + v24 + v25);");
    add("xmm_pressure", "xp_26_loop", "let v0 = 0.5;\nlet v1 = 1.25;\nlet v2 = -3.75;\nlet v3 = 2.0;\nlet v4 = 0.0;\nlet v5 = 1e-20;\nlet v6 = 1.5e10;\nlet v7 = -0.0;\nlet v8 = 123.456;\nlet v9 = 0.5;\nlet v10 = 1.25;\nlet v11 = -3.75;\nlet v12 = 2.0;\nlet v13 = 0.0;\nlet v14 = 1e-20;\nlet v15 = 1.5e10;\nlet v16 = -0.0;\nlet v17 = 123.456;\nlet v18 = 0.5;\nlet v19 = 1.25;\nlet v20 = -3.75;\nlet v21 = 2.0;\nlet v22 = 0.0;\nlet v23 = 1e-20;\nlet v24 = 1.5e10;\nlet v25 = -0.0;\nlet acc = 0.0;\nfor (let it = 0; it < 3; it = it + 1) {\n  v0 = v0 * 1.0000001 + 0.5;\n  v3 = v3 * 1.0000001 + 0.5;\n  v6 = v6 * 1.0000001 + 0.5;\n  v9 = v9 * 1.0000001 + 0.5;\n  v12 = v12 * 1.0000001 + 0.5;\n  v15 = v15 * 1.0000001 + 0.5;\n  v18 = v18 * 1.0000001 + 0.5;\n  v21 = v21 * 1.0000001 + 0.5;\n  v24 = v24 * 1.0000001 + 0.5;\n  acc = acc + v0 * v25;\n}\nprint(acc);\nprint(v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7 + v8 + v9 + v10 + v11 + v12 + v13 + v14 + v15 + v16 + v17 + v18 + v19 + v20 + v21 + v22 + v23 + v24 + v25);");
    add("xmm_pressure", "xp_28_sum", "let v0 = 0.5;\nlet v1 = 1.25;\nlet v2 = -3.75;\nlet v3 = 2.0;\nlet v4 = 0.0;\nlet v5 = 1e-20;\nlet v6 = 1.5e10;\nlet v7 = -0.0;\nlet v8 = 123.456;\nlet v9 = 0.5;\nlet v10 = 1.25;\nlet v11 = -3.75;\nlet v12 = 2.0;\nlet v13 = 0.0;\nlet v14 = 1e-20;\nlet v15 = 1.5e10;\nlet v16 = -0.0;\nlet v17 = 123.456;\nlet v18 = 0.5;\nlet v19 = 1.25;\nlet v20 = -3.75;\nlet v21 = 2.0;\nlet v22 = 0.0;\nlet v23 = 1e-20;\nlet v24 = 1.5e10;\nlet v25 = -0.0;\nlet v26 = 123.456;\nlet v27 = 0.5;\nprint(v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7 + v8 + v9 + v10 + v11 + v12 + v13 + v14 + v15 + v16 + v17 + v18 + v19 + v20 + v21 + v22 + v23 + v24 + v25 + v26 + v27);");
    add("xmm_pressure", "xp_28_loop", "let v0 = 0.5;\nlet v1 = 1.25;\nlet v2 = -3.75;\nlet v3 = 2.0;\nlet v4 = 0.0;\nlet v5 = 1e-20;\nlet v6 = 1.5e10;\nlet v7 = -0.0;\nlet v8 = 123.456;\nlet v9 = 0.5;\nlet v10 = 1.25;\nlet v11 = -3.75;\nlet v12 = 2.0;\nlet v13 = 0.0;\nlet v14 = 1e-20;\nlet v15 = 1.5e10;\nlet v16 = -0.0;\nlet v17 = 123.456;\nlet v18 = 0.5;\nlet v19 = 1.25;\nlet v20 = -3.75;\nlet v21 = 2.0;\nlet v22 = 0.0;\nlet v23 = 1e-20;\nlet v24 = 1.5e10;\nlet v25 = -0.0;\nlet v26 = 123.456;\nlet v27 = 0.5;\nlet acc = 0.0;\nfor (let it = 0; it < 3; it = it + 1) {\n  v0 = v0 * 1.0000001 + 0.5;\n  v3 = v3 * 1.0000001 + 0.5;\n  v6 = v6 * 1.0000001 + 0.5;\n  v9 = v9 * 1.0000001 + 0.5;\n  v12 = v12 * 1.0000001 + 0.5;\n  v15 = v15 * 1.0000001 + 0.5;\n  v18 = v18 * 1.0000001 + 0.5;\n  v21 = v21 * 1.0000001 + 0.5;\n  v24 = v24 * 1.0000001 + 0.5;\n  v27 = v27 * 1.0000001 + 0.5;\n  acc = acc + v0 * v27;\n}\nprint(acc);\nprint(v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7 + v8 + v9 + v10 + v11 + v12 + v13 + v14 + v15 + v16 + v17 + v18 + v19 + v20 + v21 + v22 + v23 + v24 + v25 + v26 + v27);");
    add("xmm_pressure", "xp_30_sum", "let v0 = 0.5;\nlet v1 = 1.25;\nlet v2 = -3.75;\nlet v3 = 2.0;\nlet v4 = 0.0;\nlet v5 = 1e-20;\nlet v6 = 1.5e10;\nlet v7 = -0.0;\nlet v8 = 123.456;\nlet v9 = 0.5;\nlet v10 = 1.25;\nlet v11 = -3.75;\nlet v12 = 2.0;\nlet v13 = 0.0;\nlet v14 = 1e-20;\nlet v15 = 1.5e10;\nlet v16 = -0.0;\nlet v17 = 123.456;\nlet v18 = 0.5;\nlet v19 = 1.25;\nlet v20 = -3.75;\nlet v21 = 2.0;\nlet v22 = 0.0;\nlet v23 = 1e-20;\nlet v24 = 1.5e10;\nlet v25 = -0.0;\nlet v26 = 123.456;\nlet v27 = 0.5;\nlet v28 = 1.25;\nlet v29 = -3.75;\nprint(v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7 + v8 + v9 + v10 + v11 + v12 + v13 + v14 + v15 + v16 + v17 + v18 + v19 + v20 + v21 + v22 + v23 + v24 + v25 + v26 + v27 + v28 + v29);");
    add("xmm_pressure", "xp_30_loop", "let v0 = 0.5;\nlet v1 = 1.25;\nlet v2 = -3.75;\nlet v3 = 2.0;\nlet v4 = 0.0;\nlet v5 = 1e-20;\nlet v6 = 1.5e10;\nlet v7 = -0.0;\nlet v8 = 123.456;\nlet v9 = 0.5;\nlet v10 = 1.25;\nlet v11 = -3.75;\nlet v12 = 2.0;\nlet v13 = 0.0;\nlet v14 = 1e-20;\nlet v15 = 1.5e10;\nlet v16 = -0.0;\nlet v17 = 123.456;\nlet v18 = 0.5;\nlet v19 = 1.25;\nlet v20 = -3.75;\nlet v21 = 2.0;\nlet v22 = 0.0;\nlet v23 = 1e-20;\nlet v24 = 1.5e10;\nlet v25 = -0.0;\nlet v26 = 123.456;\nlet v27 = 0.5;\nlet v28 = 1.25;\nlet v29 = -3.75;\nlet acc = 0.0;\nfor (let it = 0; it < 3; it = it + 1) {\n  v0 = v0 * 1.0000001 + 0.5;\n  v3 = v3 * 1.0000001 + 0.5;\n  v6 = v6 * 1.0000001 + 0.5;\n  v9 = v9 * 1.0000001 + 0.5;\n  v12 = v12 * 1.0000001 + 0.5;\n  v15 = v15 * 1.0000001 + 0.5;\n  v18 = v18 * 1.0000001 + 0.5;\n  v21 = v21 * 1.0000001 + 0.5;\n  v24 = v24 * 1.0000001 + 0.5;\n  v27 = v27 * 1.0000001 + 0.5;\n  acc = acc + v0 * v29;\n}\nprint(acc);\nprint(v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7 + v8 + v9 + v10 + v11 + v12 + v13 + v14 + v15 + v16 + v17 + v18 + v19 + v20 + v21 + v22 + v23 + v24 + v25 + v26 + v27 + v28 + v29);");
    add("xmm_pressure", "xp_32_sum", "let v0 = 0.5;\nlet v1 = 1.25;\nlet v2 = -3.75;\nlet v3 = 2.0;\nlet v4 = 0.0;\nlet v5 = 1e-20;\nlet v6 = 1.5e10;\nlet v7 = -0.0;\nlet v8 = 123.456;\nlet v9 = 0.5;\nlet v10 = 1.25;\nlet v11 = -3.75;\nlet v12 = 2.0;\nlet v13 = 0.0;\nlet v14 = 1e-20;\nlet v15 = 1.5e10;\nlet v16 = -0.0;\nlet v17 = 123.456;\nlet v18 = 0.5;\nlet v19 = 1.25;\nlet v20 = -3.75;\nlet v21 = 2.0;\nlet v22 = 0.0;\nlet v23 = 1e-20;\nlet v24 = 1.5e10;\nlet v25 = -0.0;\nlet v26 = 123.456;\nlet v27 = 0.5;\nlet v28 = 1.25;\nlet v29 = -3.75;\nlet v30 = 2.0;\nlet v31 = 0.0;\nprint(v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7 + v8 + v9 + v10 + v11 + v12 + v13 + v14 + v15 + v16 + v17 + v18 + v19 + v20 + v21 + v22 + v23 + v24 + v25 + v26 + v27 + v28 + v29 + v30 + v31);");
    add("xmm_pressure", "xp_32_loop", "let v0 = 0.5;\nlet v1 = 1.25;\nlet v2 = -3.75;\nlet v3 = 2.0;\nlet v4 = 0.0;\nlet v5 = 1e-20;\nlet v6 = 1.5e10;\nlet v7 = -0.0;\nlet v8 = 123.456;\nlet v9 = 0.5;\nlet v10 = 1.25;\nlet v11 = -3.75;\nlet v12 = 2.0;\nlet v13 = 0.0;\nlet v14 = 1e-20;\nlet v15 = 1.5e10;\nlet v16 = -0.0;\nlet v17 = 123.456;\nlet v18 = 0.5;\nlet v19 = 1.25;\nlet v20 = -3.75;\nlet v21 = 2.0;\nlet v22 = 0.0;\nlet v23 = 1e-20;\nlet v24 = 1.5e10;\nlet v25 = -0.0;\nlet v26 = 123.456;\nlet v27 = 0.5;\nlet v28 = 1.25;\nlet v29 = -3.75;\nlet v30 = 2.0;\nlet v31 = 0.0;\nlet acc = 0.0;\nfor (let it = 0; it < 3; it = it + 1) {\n  v0 = v0 * 1.0000001 + 0.5;\n  v4 = v4 * 1.0000001 + 0.5;\n  v8 = v8 * 1.0000001 + 0.5;\n  v12 = v12 * 1.0000001 + 0.5;\n  v16 = v16 * 1.0000001 + 0.5;\n  v20 = v20 * 1.0000001 + 0.5;\n  v24 = v24 * 1.0000001 + 0.5;\n  v28 = v28 * 1.0000001 + 0.5;\n  acc = acc + v0 * v31;\n}\nprint(acc);\nprint(v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7 + v8 + v9 + v10 + v11 + v12 + v13 + v14 + v15 + v16 + v17 + v18 + v19 + v20 + v21 + v22 + v23 + v24 + v25 + v26 + v27 + v28 + v29 + v30 + v31);");
    add("xmm_pressure", "xp_36_sum", "let v0 = 0.5;\nlet v1 = 1.25;\nlet v2 = -3.75;\nlet v3 = 2.0;\nlet v4 = 0.0;\nlet v5 = 1e-20;\nlet v6 = 1.5e10;\nlet v7 = -0.0;\nlet v8 = 123.456;\nlet v9 = 0.5;\nlet v10 = 1.25;\nlet v11 = -3.75;\nlet v12 = 2.0;\nlet v13 = 0.0;\nlet v14 = 1e-20;\nlet v15 = 1.5e10;\nlet v16 = -0.0;\nlet v17 = 123.456;\nlet v18 = 0.5;\nlet v19 = 1.25;\nlet v20 = -3.75;\nlet v21 = 2.0;\nlet v22 = 0.0;\nlet v23 = 1e-20;\nlet v24 = 1.5e10;\nlet v25 = -0.0;\nlet v26 = 123.456;\nlet v27 = 0.5;\nlet v28 = 1.25;\nlet v29 = -3.75;\nlet v30 = 2.0;\nlet v31 = 0.0;\nlet v32 = 1e-20;\nlet v33 = 1.5e10;\nlet v34 = -0.0;\nlet v35 = 123.456;\nprint(v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7 + v8 + v9 + v10 + v11 + v12 + v13 + v14 + v15 + v16 + v17 + v18 + v19 + v20 + v21 + v22 + v23 + v24 + v25 + v26 + v27 + v28 + v29 + v30 + v31 + v32 + v33 + v34 + v35);");
    add("xmm_pressure", "xp_36_loop", "let v0 = 0.5;\nlet v1 = 1.25;\nlet v2 = -3.75;\nlet v3 = 2.0;\nlet v4 = 0.0;\nlet v5 = 1e-20;\nlet v6 = 1.5e10;\nlet v7 = -0.0;\nlet v8 = 123.456;\nlet v9 = 0.5;\nlet v10 = 1.25;\nlet v11 = -3.75;\nlet v12 = 2.0;\nlet v13 = 0.0;\nlet v14 = 1e-20;\nlet v15 = 1.5e10;\nlet v16 = -0.0;\nlet v17 = 123.456;\nlet v18 = 0.5;\nlet v19 = 1.25;\nlet v20 = -3.75;\nlet v21 = 2.0;\nlet v22 = 0.0;\nlet v23 = 1e-20;\nlet v24 = 1.5e10;\nlet v25 = -0.0;\nlet v26 = 123.456;\nlet v27 = 0.5;\nlet v28 = 1.25;\nlet v29 = -3.75;\nlet v30 = 2.0;\nlet v31 = 0.0;\nlet v32 = 1e-20;\nlet v33 = 1.5e10;\nlet v34 = -0.0;\nlet v35 = 123.456;\nlet acc = 0.0;\nfor (let it = 0; it < 3; it = it + 1) {\n  v0 = v0 * 1.0000001 + 0.5;\n  v4 = v4 * 1.0000001 + 0.5;\n  v8 = v8 * 1.0000001 + 0.5;\n  v12 = v12 * 1.0000001 + 0.5;\n  v16 = v16 * 1.0000001 + 0.5;\n  v20 = v20 * 1.0000001 + 0.5;\n  v24 = v24 * 1.0000001 + 0.5;\n  v28 = v28 * 1.0000001 + 0.5;\n  v32 = v32 * 1.0000001 + 0.5;\n  acc = acc + v0 * v35;\n}\nprint(acc);\nprint(v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7 + v8 + v9 + v10 + v11 + v12 + v13 + v14 + v15 + v16 + v17 + v18 + v19 + v20 + v21 + v22 + v23 + v24 + v25 + v26 + v27 + v28 + v29 + v30 + v31 + v32 + v33 + v34 + v35);");
    add("xmm_pressure", "xp_40_sum", "let v0 = 0.5;\nlet v1 = 1.25;\nlet v2 = -3.75;\nlet v3 = 2.0;\nlet v4 = 0.0;\nlet v5 = 1e-20;\nlet v6 = 1.5e10;\nlet v7 = -0.0;\nlet v8 = 123.456;\nlet v9 = 0.5;\nlet v10 = 1.25;\nlet v11 = -3.75;\nlet v12 = 2.0;\nlet v13 = 0.0;\nlet v14 = 1e-20;\nlet v15 = 1.5e10;\nlet v16 = -0.0;\nlet v17 = 123.456;\nlet v18 = 0.5;\nlet v19 = 1.25;\nlet v20 = -3.75;\nlet v21 = 2.0;\nlet v22 = 0.0;\nlet v23 = 1e-20;\nlet v24 = 1.5e10;\nlet v25 = -0.0;\nlet v26 = 123.456;\nlet v27 = 0.5;\nlet v28 = 1.25;\nlet v29 = -3.75;\nlet v30 = 2.0;\nlet v31 = 0.0;\nlet v32 = 1e-20;\nlet v33 = 1.5e10;\nlet v34 = -0.0;\nlet v35 = 123.456;\nlet v36 = 0.5;\nlet v37 = 1.25;\nlet v38 = -3.75;\nlet v39 = 2.0;\nprint(v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7 + v8 + v9 + v10 + v11 + v12 + v13 + v14 + v15 + v16 + v17 + v18 + v19 + v20 + v21 + v22 + v23 + v24 + v25 + v26 + v27 + v28 + v29 + v30 + v31 + v32 + v33 + v34 + v35 + v36 + v37 + v38 + v39);");
    add("xmm_pressure", "xp_40_loop", "let v0 = 0.5;\nlet v1 = 1.25;\nlet v2 = -3.75;\nlet v3 = 2.0;\nlet v4 = 0.0;\nlet v5 = 1e-20;\nlet v6 = 1.5e10;\nlet v7 = -0.0;\nlet v8 = 123.456;\nlet v9 = 0.5;\nlet v10 = 1.25;\nlet v11 = -3.75;\nlet v12 = 2.0;\nlet v13 = 0.0;\nlet v14 = 1e-20;\nlet v15 = 1.5e10;\nlet v16 = -0.0;\nlet v17 = 123.456;\nlet v18 = 0.5;\nlet v19 = 1.25;\nlet v20 = -3.75;\nlet v21 = 2.0;\nlet v22 = 0.0;\nlet v23 = 1e-20;\nlet v24 = 1.5e10;\nlet v25 = -0.0;\nlet v26 = 123.456;\nlet v27 = 0.5;\nlet v28 = 1.25;\nlet v29 = -3.75;\nlet v30 = 2.0;\nlet v31 = 0.0;\nlet v32 = 1e-20;\nlet v33 = 1.5e10;\nlet v34 = -0.0;\nlet v35 = 123.456;\nlet v36 = 0.5;\nlet v37 = 1.25;\nlet v38 = -3.75;\nlet v39 = 2.0;\nlet acc = 0.0;\nfor (let it = 0; it < 3; it = it + 1) {\n  v0 = v0 * 1.0000001 + 0.5;\n  v5 = v5 * 1.0000001 + 0.5;\n  v10 = v10 * 1.0000001 + 0.5;\n  v15 = v15 * 1.0000001 + 0.5;\n  v20 = v20 * 1.0000001 + 0.5;\n  v25 = v25 * 1.0000001 + 0.5;\n  v30 = v30 * 1.0000001 + 0.5;\n  v35 = v35 * 1.0000001 + 0.5;\n  acc = acc + v0 * v39;\n}\nprint(acc);\nprint(v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7 + v8 + v9 + v10 + v11 + v12 + v13 + v14 + v15 + v16 + v17 + v18 + v19 + v20 + v21 + v22 + v23 + v24 + v25 + v26 + v27 + v28 + v29 + v30 + v31 + v32 + v33 + v34 + v35 + v36 + v37 + v38 + v39);");
    add("xmm_pressure", "xp_48_sum", "let v0 = 0.5;\nlet v1 = 1.25;\nlet v2 = -3.75;\nlet v3 = 2.0;\nlet v4 = 0.0;\nlet v5 = 1e-20;\nlet v6 = 1.5e10;\nlet v7 = -0.0;\nlet v8 = 123.456;\nlet v9 = 0.5;\nlet v10 = 1.25;\nlet v11 = -3.75;\nlet v12 = 2.0;\nlet v13 = 0.0;\nlet v14 = 1e-20;\nlet v15 = 1.5e10;\nlet v16 = -0.0;\nlet v17 = 123.456;\nlet v18 = 0.5;\nlet v19 = 1.25;\nlet v20 = -3.75;\nlet v21 = 2.0;\nlet v22 = 0.0;\nlet v23 = 1e-20;\nlet v24 = 1.5e10;\nlet v25 = -0.0;\nlet v26 = 123.456;\nlet v27 = 0.5;\nlet v28 = 1.25;\nlet v29 = -3.75;\nlet v30 = 2.0;\nlet v31 = 0.0;\nlet v32 = 1e-20;\nlet v33 = 1.5e10;\nlet v34 = -0.0;\nlet v35 = 123.456;\nlet v36 = 0.5;\nlet v37 = 1.25;\nlet v38 = -3.75;\nlet v39 = 2.0;\nlet v40 = 0.0;\nlet v41 = 1e-20;\nlet v42 = 1.5e10;\nlet v43 = -0.0;\nlet v44 = 123.456;\nlet v45 = 0.5;\nlet v46 = 1.25;\nlet v47 = -3.75;\nprint(v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7 + v8 + v9 + v10 + v11 + v12 + v13 + v14 + v15 + v16 + v17 + v18 + v19 + v20 + v21 + v22 + v23 + v24 + v25 + v26 + v27 + v28 + v29 + v30 + v31 + v32 + v33 + v34 + v35 + v36 + v37 + v38 + v39 + v40 + v41 + v42 + v43 + v44 + v45 + v46 + v47);");
    add("xmm_pressure", "xp_48_loop", "let v0 = 0.5;\nlet v1 = 1.25;\nlet v2 = -3.75;\nlet v3 = 2.0;\nlet v4 = 0.0;\nlet v5 = 1e-20;\nlet v6 = 1.5e10;\nlet v7 = -0.0;\nlet v8 = 123.456;\nlet v9 = 0.5;\nlet v10 = 1.25;\nlet v11 = -3.75;\nlet v12 = 2.0;\nlet v13 = 0.0;\nlet v14 = 1e-20;\nlet v15 = 1.5e10;\nlet v16 = -0.0;\nlet v17 = 123.456;\nlet v18 = 0.5;\nlet v19 = 1.25;\nlet v20 = -3.75;\nlet v21 = 2.0;\nlet v22 = 0.0;\nlet v23 = 1e-20;\nlet v24 = 1.5e10;\nlet v25 = -0.0;\nlet v26 = 123.456;\nlet v27 = 0.5;\nlet v28 = 1.25;\nlet v29 = -3.75;\nlet v30 = 2.0;\nlet v31 = 0.0;\nlet v32 = 1e-20;\nlet v33 = 1.5e10;\nlet v34 = -0.0;\nlet v35 = 123.456;\nlet v36 = 0.5;\nlet v37 = 1.25;\nlet v38 = -3.75;\nlet v39 = 2.0;\nlet v40 = 0.0;\nlet v41 = 1e-20;\nlet v42 = 1.5e10;\nlet v43 = -0.0;\nlet v44 = 123.456;\nlet v45 = 0.5;\nlet v46 = 1.25;\nlet v47 = -3.75;\nlet acc = 0.0;\nfor (let it = 0; it < 3; it = it + 1) {\n  v0 = v0 * 1.0000001 + 0.5;\n  v6 = v6 * 1.0000001 + 0.5;\n  v12 = v12 * 1.0000001 + 0.5;\n  v18 = v18 * 1.0000001 + 0.5;\n  v24 = v24 * 1.0000001 + 0.5;\n  v30 = v30 * 1.0000001 + 0.5;\n  v36 = v36 * 1.0000001 + 0.5;\n  v42 = v42 * 1.0000001 + 0.5;\n  acc = acc + v0 * v47;\n}\nprint(acc);\nprint(v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7 + v8 + v9 + v10 + v11 + v12 + v13 + v14 + v15 + v16 + v17 + v18 + v19 + v20 + v21 + v22 + v23 + v24 + v25 + v26 + v27 + v28 + v29 + v30 + v31 + v32 + v33 + v34 + v35 + v36 + v37 + v38 + v39 + v40 + v41 + v42 + v43 + v44 + v45 + v46 + v47);");
    add("xmm_pressure", "xp_64_sum", "let v0 = 0.5;\nlet v1 = 1.25;\nlet v2 = -3.75;\nlet v3 = 2.0;\nlet v4 = 0.0;\nlet v5 = 1e-20;\nlet v6 = 1.5e10;\nlet v7 = -0.0;\nlet v8 = 123.456;\nlet v9 = 0.5;\nlet v10 = 1.25;\nlet v11 = -3.75;\nlet v12 = 2.0;\nlet v13 = 0.0;\nlet v14 = 1e-20;\nlet v15 = 1.5e10;\nlet v16 = -0.0;\nlet v17 = 123.456;\nlet v18 = 0.5;\nlet v19 = 1.25;\nlet v20 = -3.75;\nlet v21 = 2.0;\nlet v22 = 0.0;\nlet v23 = 1e-20;\nlet v24 = 1.5e10;\nlet v25 = -0.0;\nlet v26 = 123.456;\nlet v27 = 0.5;\nlet v28 = 1.25;\nlet v29 = -3.75;\nlet v30 = 2.0;\nlet v31 = 0.0;\nlet v32 = 1e-20;\nlet v33 = 1.5e10;\nlet v34 = -0.0;\nlet v35 = 123.456;\nlet v36 = 0.5;\nlet v37 = 1.25;\nlet v38 = -3.75;\nlet v39 = 2.0;\nlet v40 = 0.0;\nlet v41 = 1e-20;\nlet v42 = 1.5e10;\nlet v43 = -0.0;\nlet v44 = 123.456;\nlet v45 = 0.5;\nlet v46 = 1.25;\nlet v47 = -3.75;\nlet v48 = 2.0;\nlet v49 = 0.0;\nlet v50 = 1e-20;\nlet v51 = 1.5e10;\nlet v52 = -0.0;\nlet v53 = 123.456;\nlet v54 = 0.5;\nlet v55 = 1.25;\nlet v56 = -3.75;\nlet v57 = 2.0;\nlet v58 = 0.0;\nlet v59 = 1e-20;\nlet v60 = 1.5e10;\nlet v61 = -0.0;\nlet v62 = 123.456;\nlet v63 = 0.5;\nprint(v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7 + v8 + v9 + v10 + v11 + v12 + v13 + v14 + v15 + v16 + v17 + v18 + v19 + v20 + v21 + v22 + v23 + v24 + v25 + v26 + v27 + v28 + v29 + v30 + v31 + v32 + v33 + v34 + v35 + v36 + v37 + v38 + v39 + v40 + v41 + v42 + v43 + v44 + v45 + v46 + v47 + v48 + v49 + v50 + v51 + v52 + v53 + v54 + v55 + v56 + v57 + v58 + v59 + v60 + v61 + v62 + v63);");
    add("xmm_pressure", "xp_64_loop", "let v0 = 0.5;\nlet v1 = 1.25;\nlet v2 = -3.75;\nlet v3 = 2.0;\nlet v4 = 0.0;\nlet v5 = 1e-20;\nlet v6 = 1.5e10;\nlet v7 = -0.0;\nlet v8 = 123.456;\nlet v9 = 0.5;\nlet v10 = 1.25;\nlet v11 = -3.75;\nlet v12 = 2.0;\nlet v13 = 0.0;\nlet v14 = 1e-20;\nlet v15 = 1.5e10;\nlet v16 = -0.0;\nlet v17 = 123.456;\nlet v18 = 0.5;\nlet v19 = 1.25;\nlet v20 = -3.75;\nlet v21 = 2.0;\nlet v22 = 0.0;\nlet v23 = 1e-20;\nlet v24 = 1.5e10;\nlet v25 = -0.0;\nlet v26 = 123.456;\nlet v27 = 0.5;\nlet v28 = 1.25;\nlet v29 = -3.75;\nlet v30 = 2.0;\nlet v31 = 0.0;\nlet v32 = 1e-20;\nlet v33 = 1.5e10;\nlet v34 = -0.0;\nlet v35 = 123.456;\nlet v36 = 0.5;\nlet v37 = 1.25;\nlet v38 = -3.75;\nlet v39 = 2.0;\nlet v40 = 0.0;\nlet v41 = 1e-20;\nlet v42 = 1.5e10;\nlet v43 = -0.0;\nlet v44 = 123.456;\nlet v45 = 0.5;\nlet v46 = 1.25;\nlet v47 = -3.75;\nlet v48 = 2.0;\nlet v49 = 0.0;\nlet v50 = 1e-20;\nlet v51 = 1.5e10;\nlet v52 = -0.0;\nlet v53 = 123.456;\nlet v54 = 0.5;\nlet v55 = 1.25;\nlet v56 = -3.75;\nlet v57 = 2.0;\nlet v58 = 0.0;\nlet v59 = 1e-20;\nlet v60 = 1.5e10;\nlet v61 = -0.0;\nlet v62 = 123.456;\nlet v63 = 0.5;\nlet acc = 0.0;\nfor (let it = 0; it < 3; it = it + 1) {\n  v0 = v0 * 1.0000001 + 0.5;\n  v8 = v8 * 1.0000001 + 0.5;\n  v16 = v16 * 1.0000001 + 0.5;\n  v24 = v24 * 1.0000001 + 0.5;\n  v32 = v32 * 1.0000001 + 0.5;\n  v40 = v40 * 1.0000001 + 0.5;\n  v48 = v48 * 1.0000001 + 0.5;\n  v56 = v56 * 1.0000001 + 0.5;\n  acc = acc + v0 * v63;\n}\nprint(acc);\nprint(v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7 + v8 + v9 + v10 + v11 + v12 + v13 + v14 + v15 + v16 + v17 + v18 + v19 + v20 + v21 + v22 + v23 + v24 + v25 + v26 + v27 + v28 + v29 + v30 + v31 + v32 + v33 + v34 + v35 + v36 + v37 + v38 + v39 + v40 + v41 + v42 + v43 + v44 + v45 + v46 + v47 + v48 + v49 + v50 + v51 + v52 + v53 + v54 + v55 + v56 + v57 + v58 + v59 + v60 + v61 + v62 + v63);");
    add("xmm_pressure", "xp_mandel", "let v0=0.1,v1=0.2,v2=0.3,v3=0.4,v4=0.5,v5=0.6,v6=0.7,v7=0.8,v8=0.9,v9=1.0;let v10=1.1,v11=1.2,v12=1.3,v13=1.4,v14=1.5,v15=1.6,v16=1.7,v17=1.8,v18=1.9,v19=2.0;let v20=2.1,v21=2.2,v22=2.3,v23=2.4,v24=2.5,v25=2.6,v26=2.7,v27=2.8,v28=2.9,v29=3.0;let v30=3.1,v31=3.2;\nlet zr=0.0, zi=0.0, cr=0.3, ci=0.2, acc=0.0;\nfor (let it=0; it<40; it=it+1) {\n  let tr = zr*zr - zi*zi + cr;\n  zi = 2.0*zr*zi + ci;\n  zr = tr;\n  acc = acc + zr*zi + v0+v5+v10+v15+v20+v25+v30;\n}\nprint(acc); print(zr); print(zi);\nprint(v0+v1+v2+v3+v4+v5+v6+v7+v8+v9+v10+v11+v12+v13+v14+v15+v16+v17+v18+v19+v20+v21+v22+v23+v24+v25+v26+v27+v28+v29+v30+v31);");
    add("xmm_pressure", "xp_pool_exact6", "let a=1.5,b=2.5,c=3.5,d=4.5,e=5.5,f=6.5,g=7.5,h=8.5;\nlet r = ((a*b)+(c*d))+((e*f)+(g*h));\nprint(r);\nprint(a+b+c+d+e+f+g+h);");
    add("xmm_pressure", "xp_pool_over", "let a=1.5,b=2.5,c=3.5,d=4.5,e=5.5,f=6.5,g=7.5,h=8.5,i=9.5,j=10.5;\nlet r = a*b+c*d+e*f+g*h+i*j + (a+b)*(c+d)*(e+f);\nprint(r);");
    add("xmm_call", "xc_live_across", "function side(x) { return x + 1.5; }\nlet a0=0.1,a1=0.2,a2=0.3,a3=0.4,a4=0.5,a5=0.6,a6=0.7,a7=0.8,a8=0.9,a9=1.1;let a10=1.2,a11=1.3,a12=1.4,a13=1.5,a14=1.6,a15=1.7,a16=1.8,a17=1.9,a18=2.1,a19=2.2;let a20=2.3,a21=2.4,a22=2.5,a23=2.6,a24=2.7,a25=2.8,a26=2.9,a27=3.1,a28=3.2,a29=3.3;let a30=3.4,a31=3.5;\nlet t = side(a0);\nprint(t);\nprint(a0+a1+a2+a3+a4+a5+a6+a7+a8+a9+a10+a11+a12+a13+a14+a15+a16+a17+a18+a19+a20+a21+a22+a23+a24+a25+a26+a27+a28+a29+a30+a31);");
    add("xmm_call", "xc_many_calls", "function side(x) { return x + 1.5; }\nlet a0=0.1,a1=0.2,a2=0.3,a3=0.4,a4=0.5,a5=0.6,a6=0.7,a7=0.8,a8=0.9,a9=1.1;let a10=1.2,a11=1.3,a12=1.4,a13=1.5,a14=1.6,a15=1.7,a16=1.8,a17=1.9,a18=2.1,a19=2.2;let a20=2.3,a21=2.4,a22=2.5,a23=2.6;\nlet s = side(a0)+side(a1)+side(a2)+side(a3)+side(a4)+side(a5);\nprint(s);\nprint(a0+a4+a8+a12+a16+a20);");
    add("xmm_call", "xc_loop_calls", "function side(x) { return x + 1.5; }\nlet s = 0.0;\nfor (let i = 0; i < 3; i = i + 1) {\n  let b0=0.1*i,b1=0.2*i,b2=0.3*i,b3=0.4*i,b4=0.5*i,b5=0.6*i,b6=0.7*i,b7=0.8*i;  let b8=0.9*i,b9=1.1*i,b10=1.2*i,b11=1.3*i,b12=1.4*i,b13=1.5*i,b14=1.6*i,b15=1.7*i;  let b16=1.8*i,b17=1.9*i,b18=2.1*i,b19=2.2*i,b20=2.3*i,b21=2.4*i,b22=2.5*i,b23=2.6*i;\n  let r = side(b0)+side(b1)+side(b2);\n  s = s + r + b0+b1+b2+b3+b4+b5+b6+b7+b8+b9+b10+b11+b12+b13+b14+b15+b16+b17+b18+b19+b20+b21+b22+b23;\n}\nprint(s);");
    add("xmm_call", "xc_float_returns", "function g() { return 2.5; }\nfunction h() { return g()*g(); }\nprint(g()); print(h()); print(g()+h());");
    add("xmm_flow", "xf_nested_loops", "let s = 0.0;\nfor (let i = 0; i < 4; i = i + 1) {\n  for (let j = 0; j < 4; j = j + 1) {\n    let a = i*0.5, b = j*0.25, c = a*b, d = a+b, e = c-d;\n    s = s + a + b + c + d + e;\n  }\n}\nprint(s);");
    add("xmm_flow", "xf_if_arms", "let s = 0.0;\nfor (let i = 0; i < 6; i = i + 1) {\n  let a = i*1.5, b = i*0.5, c = a-b, d = a+b, e = c*d;\n  if (i % 2 == 0) { s = s + a*2.0 + b*3.0 + c; } else { s = s + d*2.0 + e*3.0 + a; }\n}\nprint(s);");
    add("xmm_flow", "xf_while_carry", "let zr = 0.0, zi = 0.0, cr = 0.35, ci = 0.28;\nlet n = 0;\nwhile (n < 30) {\n  let tr = zr*zr - zi*zi + cr;\n  zi = 2.0*zr*zi + ci;\n  zr = tr;\n  n = n + 1;\n}\nprint(zr); print(zi); print(n);");
    add("xmm_flow", "xf_do_while", "let s = 0.0; let i = 0;\ndo { let a = i*0.5, b = a*a; s = s + a + b; i = i + 1; } while (i < 7);\nprint(s);");
    add("xmm_flow", "xf_switch_float", "let s = 0.0;\nfor (let i = 0; i < 4; i = i + 1) {\n  switch (i) { case 0: s = s + 1.5; break; case 1: s = s + 2.5; case 2: s = s + 3.5; break; default: s = s + 4.5; }\n}\nprint(s);");
    add("xmm_mixed", "xm_chain", "let a = 1; let b = a + 2.5; let c = b * 2; let d = c - 0.5; let e = d / 2.0;\nprint(a); print(b); print(c); print(d); print(e);");
    add("xmm_mixed", "xm_loop_mixed", "let s = 0.0; let t = 0;\nfor (let i = 0; i < 10; i = i + 1) {\n  let a = i * 1.5; let b = i * 2; s = s + a; t = t + b;\n}\nprint(s); print(t);");
    add("xmm_mixed", "xm_int_then_float", "let x = 3; let y = x + 1; let z = y * 0.5; let w = z + 1; let v = w * 2.0;\nprint(x); print(y); print(z); print(w); print(v);");
    add("xmm_mixed", "xm_overflow", "let a = 2147483647; let b = a + 1; let c = b * 2; let d = -2147483648; let e = d - 1;\nprint(a); print(b); print(c); print(d); print(e);");
    add("xmm_edges", "xe_negzero", "print(-0.0);\nprint(0.0 - 0.0);\nprint(-1.0 * 0.0);");
    add("xmm_edges", "xe_denormal", "let d = 5e-324;\nprint(d);\nprint(d * 0.5);\nprint(d + d);");
    add("xmm_edges", "xe_tiny", "print(1e-20);\nprint(1e-20 * 1e-20);\nprint(1e-20 + 1.0);");
    add("xmm_edges", "xe_dblmax", "let d = 1.7976931348623157e308;\nprint(d);\nprint(d * 10.0);\nprint(d / 2.0);");
    add("xmm_edges", "xe_i32bounds", "print(2147483647);\nprint(-2147483648);\nprint(2147483647 + 1);\nprint(-2147483648 - 1);\nprint(4294967296);");
    add("xmm_edges", "xe_nan", "print(0.0/0.0);\nlet x = 1e300;\nprint(x*x - x*x);");
    add("xmm_edges", "xe_inf", "print(1.0/0.0);\nprint(-1.0/0.0);\nprint(1e300 * 1e300);");
    add("xmm_edges", "xe_precision", "print(0.1 + 0.2);\nprint(1.0/3.0);\nprint(2.0/3.0);\nprint(1e16 + 1.0);");
    add("xmm_deep", "xd_50_terms", "let a = 1.0000001;\nprint(a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a);");
    add("xmm_deep", "xd_60_terms", "let a = 1.0000001;\nprint(a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a);");
    add("xmm_deep", "xd_nested_parens", "let b = 2.0;\nprint(((((((((((((((((((((((((((((((b+b)))))))))))))))))))))))))))))));");
    add("xmm_deep", "xd_mixed_ops", "let a = 1.5;\nprint((a*a)-(a*a)-(a*a)-(a*a)-(a*a)-(a*a)-(a*a)-(a*a)-(a*a)-(a*a)-(a*a)-(a*a)-(a*a)-(a*a)-(a*a)-(a*a)-(a*a)-(a*a)-(a*a)-(a*a));");
    add("globals", "gl_read_write_fns", "let g = 1;\nfunction rd() { return g; }\nfunction wr(v) { g = v; }\nprint(rd());\nwr(10);\nprint(rd());\nwr(rd() + 5);\nprint(rd());\nfor (let i = 0; i < 5; i = i + 1) { g = g + i; }\nprint(g);\nfunction wr2() { g = g * 2; }\nwr2(); wr2();\nprint(g);");
    add("globals", "gl_written_in_loop", "let g = 0;\nfor (let i = 0; i < 10; i = i + 1) { g = g + i * 2; }\nprint(g);\nlet j = 0;\nwhile (j < 5) { g = g - 1; j = j + 1; }\nprint(g);");
    add("globals", "gl_array_global", "let ga = [1,2,3];\nfunction touch(i, v) { ga[i] = v; }\nfunction get(i) { return ga[i]; }\ntouch(1, 99);\nprint(get(1));\nprint(get(0));\nprint(ga.length);\nlet s = 0;\nfor (let i = 0; i < ga.length; i = i + 1) { s = s + get(i); }\nprint(s);");
    add("globals", "gl_shadowed", "let g = 1;\nfunction f() { let g = 100; return g; }\nprint(f());\nprint(g);\n{ let g = 7; print(g); }\nprint(g);\nfunction h() { let g = 5; g = g + 1; return g; }\nprint(h()); print(g);");
    add("globals", "gl_before_after", "let g = 5;\nprint(g);\nfunction wr(v) { g = v; }\nwr(50);\nprint(g);\nwr(g * 2);\nprint(g);");
    add("globals", "gl_nested_fn", "let g = 1;\nfunction outer() { function inner() { g = g + 10; } inner(); inner(); }\nouter();\nprint(g);");
    add("globals", "gl_const_let_var", "var a = 1;\nlet b = 2;\nconst c = 3;\nprint(a); print(b); print(c);\na = 10; b = 20;\nprint(a); print(b); print(c);\nfunction w() { a = a + b + c; }\nw(); w();\nprint(a);");
    add("globals", "gl_many", "let g0=0,g1=1,g2=2,g3=3,g4=4,g5=5,g6=6,g7=7,g8=8,g9=9;let g10=10,g11=11,g12=12,g13=13,g14=14,g15=15,g16=16,g17=17,g18=18,g19=19;\nfunction s0(){g0=g0+1;}\nfunction s1(){g1=g1+2;}\nfunction s2(){g2=g2+3;}\nfunction s3(){g3=g3+4;}\nfunction s4(){g4=g4+5;}\nfunction s5(){g5=g5+6;}\nfunction s6(){g6=g6+7;}\nfunction s7(){g7=g7+8;}\nfunction s8(){g8=g8+9;}\nfunction s9(){g9=g9+10;}\nfunction s10(){g10=g10+11;}\nfunction s11(){g11=g11+12;}\nfunction s12(){g12=g12+13;}\nfunction s13(){g13=g13+14;}\nfunction s14(){g14=g14+15;}\nfunction s15(){g15=g15+16;}\nfunction s16(){g16=g16+17;}\nfunction s17(){g17=g17+18;}\nfunction s18(){g18=g18+19;}\nfunction s19(){g19=g19+20;}\ns0();\ns1();\ns2();\ns3();\ns4();\ns5();\ns6();\ns7();\ns8();\ns9();\ns10();\ns11();\ns12();\ns13();\ns14();\ns15();\ns16();\ns17();\ns18();\ns19();\nprint(g0);\nprint(g1);\nprint(g2);\nprint(g3);\nprint(g4);\nprint(g5);\nprint(g6);\nprint(g7);\nprint(g8);\nprint(g9);\nprint(g10);\nprint(g11);\nprint(g12);\nprint(g13);\nprint(g14);\nprint(g15);\nprint(g16);\nprint(g17);\nprint(g18);\nprint(g19);");
    add("globals", "gl_float_global", "let gf = 1.5;\nfunction bump() { gf = gf * 2.0; }\nbump(); bump(); bump();\nprint(gf);\nlet s = 0.0;\nfor (let i = 0; i < 4; i = i + 1) { gf = gf + 0.5; s = s + gf; }\nprint(gf); print(s);");
    add("globals", "gl_int_global_arith", "let g = 7;\nfunction f(x) { return g * x; }\nprint(f(3));\nprint(f(4));\ng = 100;\nprint(f(3));");
    add("globals", "gl_two_fns_race", "let g = 0;\nfunction inc() { g = g + 1; }\nfunction dec() { g = g - 1; }\nfor (let i = 0; i < 5; i = i + 1) { inc(); }\nfor (let i = 0; i < 2; i = i + 1) { dec(); }\nprint(g);");
    add("shapes", "sh_two_objs_same", "let a = {x:1,y:2}; let b = {x:3,y:4};\nfunction f(o) { return o.x + o.y; }\nprint(f(a)); print(f(b));\nlet arr = [a, b];\nprint(arr[0].x); print(arr[1].y);");
    add("shapes", "sh_two_objs_diff", "let c = {p:1,q:2}; let d = {p:3,r:4};\nfunction f(o) { return o.p; }\nprint(f(c)); print(f(d));\nprint(c.q); print(d.r);");
    add("shapes", "sh_nested4", "let o = {a:{b:{c:{d:42}}}};\nprint(o.a.b.c.d);\nlet p = o;\np.a.b.c.d = 7;\nprint(o.a.b.c.d);");
    add("shapes", "sh_16_fields", "let o = {f0:0,f1:1,f2:2,f3:3,f4:4,f5:5,f6:6,f7:7,f8:8,f9:9,f10:10,f11:11,f12:12,f13:13,f14:14,f15:15};\nprint(o.f0);print(o.f15);print(o.f8);print(o.f7);print(o.f9);\no.f15 = 99;\nprint(o.f15); print(o.f0);");
    add("shapes", "sh_1_field", "let o = {only: 5};\nprint(o.only);\no.only = 6;\nprint(o.only);");
    add("shapes", "sh_2_fields", "let o = {a: 1, b: 2};\nprint(o.a); print(o.b);\no.a = 10; o.b = 20;\nprint(o.a); print(o.b);");
    add("shapes", "sh_8_fields", "let o = {a:1,b:2,c:3,d:4,e:5,f:6,g:7,h:8};\nprint(o.a);print(o.b);print(o.c);print(o.d);print(o.e);print(o.f);print(o.g);print(o.h);");
    add("shapes", "sh_field_is_array", "let o = {arr: [1,2,3], v: 5};\nprint(o.arr[1]); print(o.v); print(o.arr.length);\no.arr[0] = 9;\nprint(o.arr[0]);");
    add("shapes", "sh_array_of_objs", "let a = [{x:1},{x:2}];\nprint(a[0].x); print(a[1].x);\nlet s = 0;\nfor (let i = 0; i < 2; i = i + 1) { s = s + a[i].x; }\nprint(s);");
    add("shapes", "sh_alias", "let o = {a: 1, b: 2};\nlet p = o;\np.a = 100;\nprint(o.a); print(p.a); print(o.b);");
    add("shapes", "sh_param_ret", "function mk() { return {p: 1, q: 2}; }\nlet o = mk();\nprint(o.p); print(o.q);\nfunction f(x) { return x.q; }\nprint(f(o));\nprint(o.p);");
    add("shapes", "sh_write_then_read", "let o = {x: 1, y: 2, z: 3};\no.y = o.x + o.z;\nprint(o.y); print(o.x); print(o.z);\no.z = o.y * 2;\nprint(o.z);");
    add("shapes", "sh_obj_in_loop", "let s = 0;\nfor (let i = 0; i < 3; i = i + 1) { let o = {a: i, b: i*2}; s = s + o.a + o.b; }\nprint(s);");
    add("shapes", "sh_deep_nest_mixed", "let o = {a: 1, b: {c: 2, d: {e: 3, f: 4}}};\nprint(o.b.d.e); print(o.b.d.f); print(o.b.c); print(o.a);");
    add("shapes", "sh_arr_elem_obj_write", "let a = [{x:1,y:2},{x:3,y:4}];\na[0].x = 100;\nprint(a[0].x); print(a[0].y); print(a[1].x);");
    add("flow_nest", "fn_switch_fall", "let s = 0;\nfor (let i = 0; i < 3; i = i + 1) {\n  switch (i) { case 0: s = s + 1; break; case 1: s = s + 10; case 2: s = s + 100; break; default: s = s + 1000; }\n}\nprint(s);");
    add("flow_nest", "fn_switch_default", "let s = 0;\nfor (let i = 0; i < 5; i = i + 1) {\n  switch (i) { case 1: s = s + 1; break; case 3: s = s + 3; break; default: s = s + 100; }\n}\nprint(s);");
    add("flow_nest", "fn_switch_in_switch", "let s = 0;\nfor (let i = 0; i < 3; i = i + 1) {\n  switch (i) {\n    case 0:\n      switch (i + 1) { case 1: s = s + 1; break; default: s = s + 2; }\n      break;\n    case 1: s = s + 10; break;\n    default: s = s + 100;\n  }\n}\nprint(s);");
    add("flow_nest", "fn_switch_in_while", "let i = 0; let s = 0;\nwhile (i < 4) {\n  switch (i % 2) { case 0: s = s + 2; break; case 1: s = s + 3; break; }\n  i = i + 1;\n}\nprint(s);");
    add("flow_nest", "fn_do_while_nested", "let s = 0; let i = 0;\ndo { do { s = s + 1; i = i + 1; } while (i < 3); } while (i < 5);\nprint(s);");
    add("flow_nest", "fn_do_while_break", "let i = 0; let s = 0;\ndo { i = i + 1; if (i == 3) { break; } s = s + i; } while (i < 10);\nprint(s); print(i);");
    add("flow_nest", "fn_do_while_continue", "let i = 0; let s = 0;\ndo { i = i + 1; if (i % 2 == 0) { continue; } s = s + i; } while (i < 8);\nprint(s);");
    add("flow_nest", "fn_forof_nested", "let a = [1,2,3]; let b = [10,20];\nlet s = 0;\nfor (let x of a) { for (let y of b) { if (x == 2) { continue; } s = s + x*y; } }\nprint(s);");
    add("flow_nest", "fn_forof_of_forof", "let m = [[1,2],[3,4]];\nlet s = 0;\nfor (let r of m) { for (let v of r) { s = s + v; } }\nprint(s);");
    add("flow_nest", "fn_forof_break", "let a = [1,2,3,4,5];\nlet s = 0;\nfor (let v of a) { if (v == 3) { break; } s = s + v; }\nprint(s);");
    add("flow_nest", "fn_forof_objs", "let a = [{x:1},{x:2},{x:3}];\nlet s = 0;\nfor (let o of a) { s = s + o.x; }\nprint(s);");
    add("flow_nest", "fn_forin_nested", "let o = {a:1,b:2,c:3};\nlet s = 0;\nfor (let k in o) { for (let j in o) { s = s + 1; } }\nprint(s);");
    add("flow_nest", "fn_forin_while", "let o = {a:1,b:2};\nlet s = 0; let n = 0;\nwhile (n < 2) { for (let k in o) { s = s + 1; } n = n + 1; }\nprint(s);");
    add("flow_nest", "fn_forin_break", "let o = {a:1,b:2,c:3};\nlet s = 0;\nfor (let k in o) { s = s + 1; if (s == 2) { break; } }\nprint(s);");
    add("flow_nest", "fn_triple_loop", "let t = 0;\nfor (let i = 0; i < 3; i = i + 1) { for (let j = 0; j < 3; j = j + 1) { for (let k = 0; k < 3; k = k + 1) { t = t + i*j*k; } } }\nprint(t);");
    add("flow_nest", "fn_loop_switch_break", "let s = 0;\nfor (let i = 0; i < 6; i = i + 1) {\n  switch (i) { case 2: break; case 4: continue; default: s = s + i; }\n}\nprint(s);");
    add("flow_nest", "fn_forof_in_switch", "let a = [1,2,3];\nlet s = 0;\nfor (let v of a) {\n  switch (v) { case 1: s = s + 10; break; default: s = s + 1; }\n}\nprint(s);");
    add("typeof", "ty_int", "print(typeof 1);");
    add("typeof", "ty_float", "print(typeof 1.5);");
    add("typeof", "ty_string", "print(typeof 'x');");
    add("typeof", "ty_bool", "print(typeof true); print(typeof false);");
    add("typeof", "ty_undef", "print(typeof undefined);");
    add("typeof", "ty_var", "let x = 5; print(typeof x); let y = 2.5; print(typeof y);");
    add("typeof", "ty_expr", "print(typeof (1 + 2)); print(typeof (1.5 * 2.0));");
    add("typeof", "ty_cmp", "print(typeof (1 < 2));");
    add("typeof", "ty_func", "function f() { return 1; } print(typeof f());");
    add("typeof", "ty_arr", "let a = [1,2,3]; print(typeof a[0]);");
    add("func2", "f2_rec_deep", "function fib(n) { if (n < 2) { return n; } return fib(n-1) + fib(n-2); }\nprint(fib(20));");
    add("func2", "f2_mutual", "function isEven(n) { if (n == 0) { return 1; } return isOdd(n - 1); }\nfunction isOdd(n) { if (n == 0) { return 0; } return isEven(n - 1); }\nprint(isEven(10)); print(isOdd(7));");
    add("func2", "f2_chain5", "function a(n) { return b(n) + 1; }\nfunction b(n) { return c(n) * 2; }\nfunction c(n) { return d(n) - 3; }\nfunction d(n) { return e(n) + 4; }\nfunction e(n) { return n * 5; }\nprint(a(1));");
    add("func2", "f2_arrow", "let f = (x) => x + 1;\nprint(f(41));\nlet g = (a, b) => a * b;\nprint(g(6, 7));");
    add("func2", "f2_hoisted_branch", "if (1) { print(f(1)); } else { print(f(2)); }\nfunction f(x) { return x + 1; }");
    add("func2", "f2_arr_param", "function sum(arr) { let s = 0; for (let i = 0; i < arr.length; i = i + 1) { s = s + arr[i]; } return s; }\nprint(sum([1,2,3,4,5]));");
    add("func2", "f2_obj_param", "let o = {p: 1, q: 2, r: 3};\nfunction f(x) { return x.p + x.q + x.r; }\nprint(f(o));");
    add("func2", "f2_local_shadow_param", "function f(x) { let x2 = x * 2; return x2 + 1; }\nprint(f(5));");
    add("func2", "f2_void", "function f() { }\nprint(f());");
    add("arr2", "a2_basic", "let a = [1,2,3];\nprint(a[0] + a[1] + a[2]); print(a.length);");
    add("arr2", "a2_store", "let a = [1,2,3];\na[1] = 9;\nprint(a[0]); print(a[1]); print(a[2]);");
    add("arr2", "a2_nested", "let a = [[1,2],[3,4]];\nprint(a[0][0] + a[1][1]);");
    add("arr2", "a2_neg_elems", "let a = [-1,-2,-3];\nprint(a[0]); print(a[1]); print(a[2]); print(a[0] + a[2]);");
    add("arr2", "a2_sort", "let a = [5,3,1,4,2];\nfor (let i = 0; i < a.length; i = i + 1) { for (let j = i + 1; j < a.length; j = j + 1) { if (a[j] < a[i]) { let t = a[i]; a[i] = a[j]; a[j] = t; } } }\nprint(a[0]); print(a[4]);");
    add("arr2", "a2_sum_sq", "let a = [1,2,3,4,5];\nlet s = 0;\nfor (let i = 0; i < a.length; i = i + 1) { s = s + a[i] * a[i]; }\nprint(s);");
    add("arr2", "a2_of_objs", "let a = [{x:1,y:2},{x:3,y:4}];\nprint(a[0].x); print(a[0].y); print(a[1].x); print(a[1].y);");
    add("arr2", "a2_float_elems", "let a = [1.5, 2.5, 3.5];\nprint(a[0] + a[1] + a[2]);\nlet s = 0.0;\nfor (let i = 0; i < a.length; i = i + 1) { s = s + a[i]; }\nprint(s);");
    add("kernels", "kn_gcd", "function gcd(a, b) { if (b == 0) { return a; } return gcd(b, a % b); }\nprint(gcd(48, 18)); print(gcd(1071, 462));");
    add("kernels", "kn_collatz", "function collatz(n) { let s = 0; while (n != 1) { if (n % 2 == 0) { n = n / 2; } else { n = 3 * n + 1; } s = s + 1; } return s; }\nprint(collatz(27));");
    add("kernels", "kn_primes", "let c = 0;\nfor (let n = 2; n < 50; n = n + 1) { let p = 1; for (let d = 2; d * d <= n; d = d + 1) { if (n % d == 0) { p = 0; } } c = c + p; }\nprint(c);");
    add("kernels", "kn_ackermann", "function ack(m, n) { if (m == 0) { return n + 1; } if (n == 0) { return ack(m - 1, 1); } return ack(m - 1, ack(m, n - 1)); }\nprint(ack(2, 3)); print(ack(3, 3));");
    add("kernels", "kn_matmul", "let a = [[1,2],[3,4]]; let b = [[5,6],[7,8]];\nlet s = 0;\nfor (let i = 0; i < 2; i = i + 1) { for (let j = 0; j < 2; j = j + 1) { s = s + a[i][0]*b[0][j] + a[i][1]*b[1][j]; } }\nprint(s);");
    add("kernels", "kn_pow", "function pow(b, e) { let r = 1; for (let i = 0; i < e; i = i + 1) { r = r * b; } return r; }\nprint(pow(2, 10)); print(pow(3, 5));");
    add("kernels", "kn_fannkuch_lite", "function fannkuch(n) {\n  let a = [0,0,0,0,0,0,0,0];\n  for (let i = 0; i < n; i = i + 1) { a[i] = i; }\n  let perm = 0;\n  for (let i = 0; i < n; i = i + 1) { perm = perm * n + a[i]; }\n  return perm;\n}\nprint(fannkuch(5)); print(fannkuch(8));");
    add("kernels", "kn_spectral_lite", "function evala(i, j) { return 1.0 / ((i + j) * (i + j + 1) / 2 + i + 1); }\nlet u = [0.0,0.0,0.0,0.0,0.0];\nfor (let i = 0; i < 5; i = i + 1) { for (let j = 0; j < 5; j = j + 1) { u[i] = u[i] + evala(i, j); } }\nlet s = 0.0;\nfor (let i = 0; i < 5; i = i + 1) { s = s + u[i]; }\nprint(s);");
    add("kernels", "kn_nbody_lite", "let vx = 0.0, vy = 0.0, vz = 0.0;\nlet x = 1.0, y = 2.0, z = 3.0;\nfor (let i = 0; i < 5; i = i + 1) {\n  let d = x*x + y*y + z*z;\n  let mag = 1.0 / d;\n  vx = vx + x * mag; vy = vy + y * mag; vz = vz + z * mag;\n  x = x + vx * 0.01; y = y + vy * 0.01; z = z + vz * 0.01;\n}\nprint(x); print(y); print(z); print(vx); print(vy); print(vz);");
    add("logic2", "l2_or_and", "print(0 || 5); print(3 && 4); print(0 && 4); print(1 || 2); print(0 || 0); print(5 && 0);\nprint(0 || 0 || 7); print(1 && 2 && 3);");
    add("logic2", "l2_short_circuit", "let n = 0;\nfunction side(x) { n = n + 1; return x; }\nprint(side(1) || side(9)); print(n);\nn = 0;\nprint(side(0) && side(9)); print(n);");
    add("logic2", "l2_tern", "print(1 < 2 ? 10 : 20); print(1 > 2 ? 10 : 20);\nlet x = 5;\nprint(x < 3 ? 1 : x > 4 ? 2 : 3);");
    add("logic2", "l2_cmp_float", "print(1.5 < 2.5); print(2.5 > 1.5); print(1.5 <= 1.5); print(1.5 == 1.5); print(1.5 != 2.5);\nprint(-0.0 == 0.0); print(0.1 + 0.2 == 0.3);");
    add("xmm_pressure", "xp_24_exact", "let v0 = 0.5;\nlet v1 = 1.25;\nlet v2 = -3.75;\nlet v3 = 2.0;\nlet v4 = 0.0;\nlet v5 = 1e-20;\nlet v6 = 1.5e10;\nlet v7 = -0.0;\nlet v8 = 123.456;\nlet v9 = 0.5;\nlet v10 = 1.25;\nlet v11 = -3.75;\nlet v12 = 2.0;\nlet v13 = 0.0;\nlet v14 = 1e-20;\nlet v15 = 1.5e10;\nlet v16 = -0.0;\nlet v17 = 123.456;\nlet v18 = 0.5;\nlet v19 = 1.25;\nlet v20 = -3.75;\nlet v21 = 2.0;\nlet v22 = 0.0;\nlet v23 = 1e-20;\nlet r = v0*v1 + v2*v3 + v4*v5 + v6*v7 + v8*v9 + v10*v11 + v12*v13 + v14*v15 + v16*v17 + v18*v19 + v20*v21 + v22*v23;\nprint(r);\nprint(v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7 + v8 + v9 + v10 + v11 + v12 + v13 + v14 + v15 + v16 + v17 + v18 + v19 + v20 + v21 + v22 + v23);");
    add("xmm_pressure", "xp_reassign_chain", "let v0 = 0.5;\nlet v1 = 1.25;\nlet v2 = -3.75;\nlet v3 = 2.0;\nlet v4 = 0.0;\nlet v5 = 1e-20;\nlet v6 = 1.5e10;\nlet v7 = -0.0;\nlet v8 = 123.456;\nlet v9 = 0.5;\nlet v10 = 1.25;\nlet v11 = -3.75;\nlet v12 = 2.0;\nlet v13 = 0.0;\nlet v14 = 1e-20;\nlet v15 = 1.5e10;\nlet v16 = -0.0;\nlet v17 = 123.456;\nlet v18 = 0.5;\nlet v19 = 1.25;\nlet v20 = -3.75;\nlet v21 = 2.0;\nlet v22 = 0.0;\nlet v23 = 1e-20;\nlet v24 = 1.5e10;\nlet v25 = -0.0;\nlet v26 = 123.456;\nlet v27 = 0.5;\nlet v28 = 1.25;\nlet v29 = -3.75;\nfor (let it = 0; it < 4; it = it + 1) {\n  let t0 = v0 + v1; v0 = t0 * 0.5 - v2;\n  let t3 = v3 + v4; v3 = t3 * 0.5 - v5;\n  let t6 = v6 + v7; v6 = t6 * 0.5 - v8;\n  let t9 = v9 + v10; v9 = t9 * 0.5 - v11;\n  let t12 = v12 + v13; v12 = t12 * 0.5 - v14;\n  let t15 = v15 + v16; v15 = t15 * 0.5 - v17;\n  let t18 = v18 + v19; v18 = t18 * 0.5 - v20;\n  let t21 = v21 + v22; v21 = t21 * 0.5 - v23;\n  let t24 = v24 + v25; v24 = t24 * 0.5 - v26;\n  let t27 = v27 + v28; v27 = t27 * 0.5 - v29;\n}\nprint(v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7 + v8 + v9 + v10 + v11 + v12 + v13 + v14 + v15 + v16 + v17 + v18 + v19 + v20 + v21 + v22 + v23 + v24 + v25 + v26 + v27 + v28 + v29);");
    add("xmm_pressure", "xp_call_then_use", "function id(x) { return x; }\nlet v0 = 0.5;\nlet v1 = 1.25;\nlet v2 = -3.75;\nlet v3 = 2.0;\nlet v4 = 0.0;\nlet v5 = 1e-20;\nlet v6 = 1.5e10;\nlet v7 = -0.0;\nlet v8 = 123.456;\nlet v9 = 0.5;\nlet v10 = 1.25;\nlet v11 = -3.75;\nlet v12 = 2.0;\nlet v13 = 0.0;\nlet v14 = 1e-20;\nlet v15 = 1.5e10;\nlet v16 = -0.0;\nlet v17 = 123.456;\nlet v18 = 0.5;\nlet v19 = 1.25;\nlet v20 = -3.75;\nlet v21 = 2.0;\nlet v22 = 0.0;\nlet v23 = 1e-20;\nlet v24 = 1.5e10;\nlet v25 = -0.0;\nlet v26 = 123.456;\nlet v27 = 0.5;\nlet a = id(v0);\nlet b = id(v1);\nlet c = id(v2);\nprint(a+b+c);\nprint(v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7 + v8 + v9 + v10 + v11 + v12 + v13 + v14 + v15 + v16 + v17 + v18 + v19 + v20 + v21 + v22 + v23 + v24 + v25 + v26 + v27);");
    add("xmm_pressure", "xp_if_else_24", "let v0 = 0.5;\nlet v1 = 1.25;\nlet v2 = -3.75;\nlet v3 = 2.0;\nlet v4 = 0.0;\nlet v5 = 1e-20;\nlet v6 = 1.5e10;\nlet v7 = -0.0;\nlet v8 = 123.456;\nlet v9 = 0.5;\nlet v10 = 1.25;\nlet v11 = -3.75;\nlet v12 = 2.0;\nlet v13 = 0.0;\nlet v14 = 1e-20;\nlet v15 = 1.5e10;\nlet v16 = -0.0;\nlet v17 = 123.456;\nlet v18 = 0.5;\nlet v19 = 1.25;\nlet v20 = -3.75;\nlet v21 = 2.0;\nlet v22 = 0.0;\nlet v23 = 1e-20;\nlet s = 0.0;\nif (v0 > 0.0) {\n  s = s + v0*v1 + v2*v3 + v4*v5;\n} else {\n  s = s - v6*v7 - v8*v9 - v10*v11;\n}\nif (v12 < 100.0) {\n  s = s + v12*v13 + v14*v15;\n} else {\n  s = s - v16*v17 - v18*v19;\n}\nprint(s);");
    add("xmm_pressure", "xp_nested_loop_24", "let v0 = 0.5;\nlet v1 = 1.25;\nlet v2 = -3.75;\nlet v3 = 2.0;\nlet v4 = 0.0;\nlet v5 = 1e-20;\nlet v6 = 1.5e10;\nlet v7 = -0.0;\nlet v8 = 123.456;\nlet v9 = 0.5;\nlet v10 = 1.25;\nlet v11 = -3.75;\nlet v12 = 2.0;\nlet v13 = 0.0;\nlet v14 = 1e-20;\nlet v15 = 1.5e10;\nlet v16 = -0.0;\nlet v17 = 123.456;\nlet v18 = 0.5;\nlet v19 = 1.25;\nlet v20 = -3.75;\nlet v21 = 2.0;\nlet v22 = 0.0;\nlet v23 = 1e-20;\nlet s = 0.0;\nfor (let i = 0; i < 3; i = i + 1) {\n  for (let j = 0; j < 3; j = j + 1) {\n    s = s + v0*v1 + v2*v3 + v4*v5 + v6*v7 + v8*v9 + v10*v11 + v12*v13 + v14*v15 + v16*v17 + v18*v19 + v20*v21 + v22*v23;\n  }\n}\nprint(s);");
    add("xmm_call", "xc_call_in_cond", "function big(x) { return x * 3.0; }\nlet v0 = 0.5;\nlet v1 = 1.25;\nlet v2 = -3.75;\nlet v3 = 2.0;\nlet v4 = 0.0;\nlet v5 = 1e-20;\nlet v6 = 1.5e10;\nlet v7 = -0.0;\nlet v8 = 123.456;\nlet v9 = 0.5;\nlet v10 = 1.25;\nlet v11 = -3.75;\nlet v12 = 2.0;\nlet v13 = 0.0;\nlet v14 = 1e-20;\nlet v15 = 1.5e10;\nlet v16 = -0.0;\nlet v17 = 123.456;\nlet v18 = 0.5;\nlet v19 = 1.25;\nlet v20 = -3.75;\nlet v21 = 2.0;\nlet v22 = 0.0;\nlet v23 = 1e-20;\nif (big(v0) > 1.0) { print(1); } else { print(2); }\nprint(v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7 + v8 + v9 + v10 + v11 + v12 + v13 + v14 + v15 + v16 + v17 + v18 + v19 + v20 + v21 + v22 + v23);");
    add("xmm_call", "xc_recursive_float", "function f(n) { if (n <= 0) { return 1.5; } return f(n - 1) * 1.0000001; }\nprint(f(20));");
    add("xmm_call", "xc_call_arg_from_loop", "function sq(x) { return x * x; }\nlet s = 0.0;\nfor (let i = 1; i < 8; i = i + 1) { let a = i * 0.5, b = i * 0.25; s = s + sq(a) + sq(b); }\nprint(s);");
    add("xmm_flow", "xf_logical_float", "let s = 0.0;\nfor (let i = 0; i < 6; i = i + 1) {\n  let a = i * 1.5, b = i * 0.5;\n  if (a > 3.0 && b < 3.0) { s = s + a; } else { s = s + b; }\n}\nprint(s);");
    add("xmm_flow", "xf_break_continue_float", "let s = 0.0;\nfor (let i = 0; i < 10; i = i + 1) {\n  if (i == 3) { continue; }\n  if (i == 8) { break; }\n  s = s + i * 0.5;\n}\nprint(s);");
    add("xmm_flow", "xf_while_float_acc", "let s = 0.0; let i = 0;\nwhile (i < 12) { let a = i * 0.25, b = a * a; s = s + a + b; i = i + 1; }\nprint(s);");
    add("xmm_mixed", "xm_int_float_phi_ok", "let s = 0.0;\nfor (let i = 0; i < 5; i = i + 1) { s = s + i; }\nprint(s);");
    add("xmm_mixed", "xm_float_int_phi_ok", "let s = 0.0;\nfor (let i = 0; i < 5; i = i + 1) { s = s + 1; }\nprint(s);");
    add("xmm_mixed", "xm_mul_int_float", "let a = 3; let b = 4; let c = a * b; let d = c * 0.5; let e = d + a;\nprint(a); print(b); print(c); print(d); print(e);");
    add("xmm_edges", "xe_neg_zero_arith", "let z = -0.0;\nprint(z + 0.0);\nprint(z * 1.0);\nprint(z - 0.0);\nprint(1.0 / z);");
    add("xmm_edges", "xe_denormal_arith", "let d = 5e-324;\nprint(d * 2.0);\nprint(d / 2.0);\nprint(d + d);\nprint(d - d);");
    add("xmm_edges", "xe_large_sum", "let s = 0.0;\nfor (let i = 0; i < 100; i = i + 1) { s = s + 1e15; }\nprint(s);");
    add("xmm_edges", "xe_small_sum", "let s = 1.0;\nfor (let i = 0; i < 100; i = i + 1) { s = s + 1e-15; }\nprint(s);");
    add("xmm_edges", "xe_int_wrap", "let a = 2000000000; let b = a + a; let c = b * 2; print(a); print(b); print(c);");
    add("xmm_deep", "xd_70_terms", "let a = 1.0000001;\nprint(a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a+a);");
    add("xmm_deep", "xd_alt_ops", "let a = 1.5;\nprint(a+-a+-a+-a+-a+-a+-a+-a+-a+-a+-a+-a+-a+-a+-a+-a+-a+-a+-a+-a+-a+-a+-a+-a+-a+-a+-a+-a+-a+-a+-a+-a+-a+-a+-a+-a+-a+-a+-a+-a);");
    add("globals", "gl_global_in_cond", "let g = 5;\nfunction f() { return g; }\nif (f() > 3) { print(1); } else { print(2); }\ng = 1;\nif (f() > 3) { print(1); } else { print(2); }");
    add("globals", "gl_global_loop_counter", "let total = 0;\nfunction add(n) { total = total + n; }\nfor (let i = 1; i <= 10; i = i + 1) { add(i); }\nprint(total);");
    add("globals", "gl_global_read_many", "let a = 1; let b = 2; let c = 3;\nfunction ra() { return a; }\nfunction rb() { return b; }\nfunction rc() { return c; }\nprint(ra() + rb() + rc());\na = 10;\nprint(ra() + rb() + rc());");
    add("globals", "gl_global_write_then_read_fn", "let g = 0;\nfunction wr() { g = 42; }\nfunction rd() { return g; }\nprint(rd());\nwr();\nprint(rd());");
    add("globals", "gl_shadow_in_loop", "let g = 1;\nfor (let i = 0; i < 3; i = i + 1) { let g = i * 10; print(g); }\nprint(g);");
    add("globals", "gl_const_global", "const K = 7;\nfunction f() { return K * 2; }\nprint(f());\nprint(K + 1);");
    add("globals", "gl_global_array_sum", "let a = [1,2,3,4,5];\nfunction total() { let s = 0; for (let i = 0; i < a.length; i = i + 1) { s = s + a[i]; } return s; }\nprint(total());\na[0] = 100;\nprint(total());");
    add("shapes", "sh_3_fields", "let o = {a: 1, b: 2, c: 3};\nprint(o.a); print(o.b); print(o.c);\no.b = 20;\nprint(o.a); print(o.b); print(o.c);");
    add("shapes", "sh_4_fields", "let o = {a: 1, b: 2, c: 3, d: 4};\nprint(o.a); print(o.b); print(o.c); print(o.d);\no.d = 40;\nprint(o.d); print(o.a);");
    add("shapes", "sh_identical_lists", "let a = {x: 1, y: 2}; let b = {x: 3, y: 4};\nlet arr = [a, b];\nlet s = 0;\nfor (let i = 0; i < 2; i = i + 1) { s = s + arr[i].x * arr[i].y; }\nprint(s);");
    add("shapes", "sh_nested_obj_param", "let inner = {c: 2, d: 3};\nlet o = {a: 1, b: inner};\nfunction f(x) { return x.b.c + x.b.d; }\nprint(f(o));\nprint(o.a);");
    add("shapes", "sh_write_in_loop", "let o = {a: 0, b: 0};\nfor (let i = 0; i < 5; i = i + 1) { o.a = o.a + i; o.b = o.b + i * 2; }\nprint(o.a); print(o.b);");
    add("shapes", "sh_obj_field_obj_write", "let o = {a: 1, b: {c: 2, d: 3}};\no.b.d = 50;\nprint(o.b.c); print(o.b.d); print(o.a);");
    add("shapes", "sh_arr_of_arr_of_obj", "let m = [[{v:1},{v:2}],[{v:3},{v:4}]];\nlet s = 0;\nfor (let i = 0; i < 2; i = i + 1) { for (let j = 0; j < 2; j = j + 1) { s = s + m[i][j].v; } }\nprint(s);");
    add("shapes", "sh_shape_guard_ok", "let a = {x: 1}; let b = {x: 2};\nfunction f(o) { return o.x * 10; }\nprint(f(a)); print(f(b));");
    add("flow_nest", "fn_switch_5_cases", "let s = 0;\nfor (let i = 0; i < 7; i = i + 1) {\n  switch (i) {\n    case 0: s = s + 1; break;\n    case 1: s = s + 2; break;\n    case 2: s = s + 4; break;\n    case 3: s = s + 8; break;\n    default: s = s + 16;\n  }\n}\nprint(s);");
    add("flow_nest", "fn_switch_negative", "let s = 0;\nfor (let i = -3; i < 3; i = i + 1) {\n  switch (i) { case -3: s = s + 1; break; case -2: s = s + 2; break; case -1: s = s + 4; break; default: s = s + 8; }\n}\nprint(s);");
    add("flow_nest", "fn_forin_count", "let o = {a: 1, b: 2, c: 3, d: 4};\nlet n = 0;\nfor (let k in o) { n = n + 1; }\nprint(n);");
    add("flow_nest", "fn_forof_float", "let a = [1.5, 2.5, 3.5];\nlet s = 0.0;\nfor (let v of a) { s = s + v; }\nprint(s);");
    add("flow_nest", "fn_forof_nested3", "let a = [1,2]; let b = [10,20]; let c = [100,200];\nlet s = 0;\nfor (let x of a) { for (let y of b) { for (let z of c) { s = s + x + y + z; } } }\nprint(s);");
    add("flow_nest", "fn_while_in_for", "let s = 0;\nfor (let i = 0; i < 3; i = i + 1) { let j = 0; while (j < 3) { s = s + 1; j = j + 1; } }\nprint(s);");
    add("flow_nest", "fn_for_in_while", "let s = 0; let n = 0;\nwhile (n < 3) { for (let i = 0; i < 3; i = i + 1) { s = s + i; } n = n + 1; }\nprint(s);");
    add("flow_nest", "fn_dowhile_in_for", "let s = 0;\nfor (let i = 0; i < 3; i = i + 1) { let j = 0; do { s = s + 1; j = j + 1; } while (j < 2); }\nprint(s);");
    add("flow_nest", "fn_switch_in_forof", "let a = [1,2,3,4];\nlet s = 0;\nfor (let v of a) {\n  switch (v % 2) { case 0: s = s + 10; break; case 1: s = s + 1; break; }\n}\nprint(s);");
    add("flow_nest", "fn_break_out_of_forof", "let a = [1,2,3,4,5];\nlet s = 0;\nfor (let v of a) { if (v > 3) { break; } s = s + v; }\nprint(s);");
    add("typeof", "ty_in_if", "if (typeof 1 == 'number') { print(1); } else { print(2); }");
    add("typeof", "ty_ternary", "let x = 1;\nprint(typeof x == 'number' ? 10 : 20);");
    add("typeof", "ty_loop", "let n = 0;\nfor (let i = 0; i < 3; i = i + 1) { if (typeof i == 'number') { n = n + 1; } }\nprint(n);");
    add("typeof", "ty_float_var", "let x = 2.5;\nprint(typeof x);\nlet y = 3;\nprint(typeof y);\nprint(typeof (x + y));");
    add("arr2", "a2_swap", "let a = [1,2,3];\nlet t = a[0]; a[0] = a[2]; a[2] = t;\nprint(a[0]); print(a[1]); print(a[2]);");
    add("arr2", "a2_index_expr", "let a = [10,20,30,40];\nlet i = 2;\nprint(a[i]);\nprint(a[i - 1]);\nprint(a[i * 1]);");
    add("arr2", "a2_len_in_cond", "let a = [1,2,3];\nif (a.length > 2) { print(1); } else { print(2); }");
    add("arr2", "a2_reverse", "let a = [1,2,3,4,5];\nfor (let i = 0; i < 2; i = i + 1) { let t = a[i]; a[i] = a[4 - i]; a[4 - i] = t; }\nprint(a[0]); print(a[1]); print(a[2]); print(a[3]); print(a[4]);");
    add("func2", "f2_eight_args", "function f(a,b,c,d,e,g,h,i) { return a-b+c-d+e-g+h-i; }\nprint(f(1,2,3,4,5,6,7,8));");
    add("func2", "f2_float_rec", "function f(n) { if (n <= 0) { return 0.5; } return f(n-1) + 0.25; }\nprint(f(10));");
    add("func2", "f2_nested_calls", "function a(x) { return x + 1; }\nfunction b(x) { return a(x) * 2; }\nfunction c(x) { return b(x) - 3; }\nprint(c(5));");
    add("func2", "f2_local_arr", "function f() { let a = [1,2,3]; let s = 0; for (let i = 0; i < a.length; i = i + 1) { s = s + a[i]; } return s; }\nprint(f());");
    add("func2", "f2_local_obj", "function f() { let o = {a: 1, b: 2}; return o.a + o.b; }\nprint(f());");
    add("kernels", "kn_pi_leibniz", "let s = 0.0;\nfor (let i = 0; i < 200; i = i + 1) { let d = 2*i + 1; if (i % 2 == 0) { s = s + 1.0/d; } else { s = s - 1.0/d; } }\nprint(s * 4.0);");
    add("kernels", "kn_newton_sqrt", "function f(x) { let g = x / 2.0; for (let i = 0; i < 30; i = i + 1) { g = (g + x / g) / 2.0; } return g; }\nprint(f(2.0)); print(f(16.0)); print(f(100.0));");
    add("kernels", "kn_sieve", "let n = 50;\nlet c = [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0];\nfor (let i = 2; i < n; i = i + 1) { if (c[i] == 0) { for (let j = i * i; j < n; j = j + i) { c[j] = 1; } } }\nlet p = 0;\nfor (let i = 2; i < n; i = i + 1) { if (c[i] == 0) { p = p + 1; } }\nprint(p);");
    add("kernels", "kn_bubble_sort", "let a = [5,3,8,1,9,2,7];\nlet n = 7;\nfor (let i = 0; i < n; i = i + 1) { for (let j = 0; j < n - 1; j = j + 1) { if (a[j] > a[j+1]) { let t = a[j]; a[j] = a[j+1]; a[j+1] = t; } } }\nfor (let i = 0; i < n; i = i + 1) { print(a[i]); }");
    add("kernels", "kn_matrix_trace", "let m = [[1,2,3],[4,5,6],[7,8,9]];\nlet s = 0;\nfor (let i = 0; i < 3; i = i + 1) { s = s + m[i][i]; }\nprint(s);");
    add("kernels", "kn_harmonic", "let s = 0.0;\nfor (let i = 1; i <= 50; i = i + 1) { s = s + 1.0 / i; }\nprint(s);");
    add("logic2", "l2_nested_logical", "let a = 1; let b = 0; let c = 3; let d = 0;\nprint(a && b || c && d);\nprint((a || b) && (c || d));\nprint(a || b && c);");
    add("logic2", "l2_cmp_chain", "let x = 5;\nprint(x > 0 && x < 10);\nprint(x < 0 || x > 10);\nprint(x == 5);\nprint(x != 5);");
    add("logic2", "l2_in_loop", "let n = 0;\nfor (let i = 0; i < 20; i = i + 1) { if (i % 3 == 0 && i % 5 == 0) { n = n + 1; } }\nprint(n);");
    add("xmm_call", "xc_float_ret_chain", "function a() { return 1.5; }\nfunction b() { return a() * 2.0; }\nfunction c() { return b() + a(); }\nprint(a()); print(b()); print(c());");
    // A merge point's parameter is the join of its edges' types, and
    // `I32 ⊔ F64` is `F64` (see `Type::join`), so an integer edge is converted
    // on the way in. These were the miscompiles that produced.
    add("phi_ty", "pt_if_int_then_float", "let x = 0;\nif (1) { x = 2.5; }\nprint(x);");
    add("phi_ty", "pt_if_float_then_int", "let x = 0.0;\nif (1) { x = 3; }\nprint(x);");
    add("phi_ty", "pt_if_both_float", "let x = 0;\nif (1) { x = 2.5; } else { x = 1.5; }\nprint(x);");
    add("phi_ty", "pt_loop_accum", "let s = 0;\nfor (let i = 0; i < 5; i = i + 1) { s = s + 1.5; }\nprint(s);");
    add("phi_ty", "pt_while_accum", "let x = 0;\nwhile (x < 3) { x = x + 0.5; }\nprint(x);");
    add("phi_ty", "pt_loop_nested_if", "let x = 0;\nfor (let i = 0; i < 3; i = i + 1) { if (i == 1) { x = 2.5; } }\nprint(x);");
    add("phi_ty", "pt_two_vars", "let a = 0; let b = 0.0;\nif (1) { a = 1.5; b = 2; }\nprint(a); print(b);");
    add("phi_ty", "pt_after_merge_arith", "let x = 0;\nif (1) { x = 1.5; }\nprint(x + 1.0);\nprint(x * 2.0);");
    add("phi_ty", "pt_fn_local", "function f(c) { let x = 0; if (c) { x = 2.5; } return x; }\nprint(f(1));");
    add("phi_ty", "pt_ternary_operand", "let s = 2.0;\nprint(s + (1 == 1 ? 1.5 : 2.5));");
    add("phi_ty", "pt_ternary_return", "function f(c) { return c ? 1.5 : 2.5; }\nprint(f(1));");
    add("phi_ty", "pt_ternary_loop", "let s = 0;\nfor (let i = 0; i < 3; i = i + 1) { s = s + (i == 1 ? 1.5 : 0.5); }\nprint(s);");
    add("phi_ty", "pt_assign_expr", "let x = 0.0;\nprint((x = 2.5));");
    v
}

/// `jx` rejects cleanly where `node` succeeds: a missing feature, not a bug.
fn limitations() -> Vec<Case> {
    let mut v: Vec<Case> = Vec::new();
    let mut add = |cat: &'static str, name: &'static str, src: &'static str, note: &'static str| {
        v.push(Case { cat, name, src, note })
    };

    add("xmm_call", "xc_mixed_args", "function f(a,b) { return a*2.0 + b; }\nprint(f(1.5, 3)); print(f(2, 4.5));", "a function called with both integer and float arguments for one parameter is rejected");
    add("shapes", "sh_obj_returned_from_fn", "function mk(a, b) { return {p: a, q: b}; }\nlet o = mk(3, 4);\nprint(o.p); print(o.q);\nlet arr = [mk(1,2), mk(5,6)];\nprint(arr[0].p); print(arr[1].q);", "field access on an element of an array of objects needs a statically-known element shape");
    add("flow_nest", "fn_switch_string_reject", "let x = 'a';\nswitch (x) { case 'a': print(1); break; default: print(2); }", "`switch` on a string discriminant is rejected");
    // Integer divide/modulo by zero: a clean error, never a SIGFPE. node prints
    // Infinity/NaN because its `/` is float; this subset's integer `/` truncates
    // and has no float path, so a zero divisor is a runtime error (the backend
    // zero-checks before `idiv` and traps). These moved here from `open_bugs`
    // once the SIGFPE crash was fixed — `limitations` still asserts they never
    // signal, so a regression back to a bare `idiv` fails this suite.
    add("int_div", "cr_int_div_zero", "print(3/0);", "an integer division by a literal zero is a clean error (node prints Infinity; this subset has no float division)");
    add("int_div", "cr_int_div_zero_var", "let z = 0;\nprint(3/z);", "an integer division by a variable holding zero is a clean error, not a SIGFPE");
    add("int_div", "cr_int_div_zero_call", "function f(a,b) { return a/b; }\nprint(f(3,0));", "an integer division by zero across a call is a clean error, not a SIGFPE");
    add("int_div", "cr_int_mod_zero", "print(7 % 0);", "an integer modulo by zero is a clean error (node prints NaN), not a SIGFPE");
    v
}

/// `jx` produces a wrong answer, a crash, or a hang. Each entry is asserted to
/// still be broken, so a fix fails this test until the entry is deleted.
fn open_bugs() -> Vec<Case> {
    let mut v: Vec<Case> = Vec::new();
    let mut add = |cat: &'static str, name: &'static str, src: &'static str, note: &'static str| {
        v.push(Case { cat, name, src, note })
    };

    // `st_forof_string` (`let s = ''; for (let c of 'abc') { s = s + c; }`) was
    // removed on 2027-01-01: for-of over a string yields its characters and
    // `+` concatenates them, so it prints `abc` exactly as node does.
    v
}

// ---------------------------------------------------------------------------
// The tests
// ---------------------------------------------------------------------------

fn oneline(s: &str) -> String {
    s.replace('\n', " \u{23ce} ")
}

fn first_line(s: &str) -> String {
    s.lines().next().unwrap_or("").trim().to_string()
}

/// Compare one program. Returns `None` when it agrees (or both reject it),
/// `Some(reason)` otherwise.
fn compare(bin: &Path, node: &Path, c: &Case) -> Option<String> {
    let jx = run(bin, c.src, c.name, "");
    let nd = run(node, c.src, c.name, "var print=console.log;\n");

    // A crash, a hang or a compiler panic is always a failure.
    if jx.outcome == Outcome::Signal {
        return Some(format!("CRASH (signal)\n     src : {}", oneline(c.src)));
    }
    if jx.outcome == Outcome::Hang {
        return Some(format!("HANG (>10s)\n     src : {}", oneline(c.src)));
    }
    if jx.outcome == Outcome::Panic {
        return Some(format!(
            "COMPILER PANIC\n     src : {}\n     err : {}",
            oneline(c.src),
            first_line(&jx.stderr)
        ));
    }

    // node itself failed: the program is outside the supported subset, so the
    // only requirement is that jx also rejects it cleanly.
    if nd.outcome != Outcome::Ok {
        return if jx.outcome == Outcome::Err {
            None
        } else {
            Some(format!(
                "node errored but jx printed `{}`\n     src : {}",
                normalize(&jx.stdout),
                oneline(c.src)
            ))
        };
    }

    let nd_out = normalize(&nd.stdout);
    if node_unrepresentable(&nd_out) {
        return None;
    }

    if jx.outcome == Outcome::Err {
        return Some(format!(
            "REJECTED (node prints `{}`)\n     src : {}\n     err : {}",
            nd_out,
            oneline(c.src),
            first_line(&jx.stderr)
        ));
    }

    let jx_out = normalize(&jx.stdout);
    if jx_out == nd_out {
        return None;
    }
    if is_truncation(&jx_out, &nd_out) {
        return None;
    }
    Some(format!(
        "MISMATCH\n     src : {}\n     jx  : `{}`\n     node: `{}`",
        oneline(c.src),
        jx_out,
        nd_out
    ))
}

#[test]
fn final_sweep_differential() {
    let bin = match find_binary() {
        Some(b) => b,
        None => {
            eprintln!("SKIP: jx binary not found (final_sweep)");
            return;
        }
    };
    let node = match find_node() {
        Some(n) => n,
        None => {
            eprintln!("SKIP: node binary not found (final_sweep)");
            return;
        }
    };

    let cases = corpus();
    let mut by_cat: std::collections::BTreeMap<&'static str, (usize, usize)> =
        std::collections::BTreeMap::new();
    let mut wrong: Vec<String> = Vec::new();

    for c in &cases {
        let entry = by_cat.entry(c.cat).or_insert((0, 0));
        entry.0 += 1;
        match compare(&bin, &node, c) {
            None => entry.1 += 1,
            Some(reason) => wrong.push(format!("[{}] {} {}", c.cat, c.name, reason)),
        }
    }

    eprintln!(
        "final_sweep: {} programs, {} agree",
        cases.len(),
        cases.len() - wrong.len()
    );
    for (cat, (total, ok)) in &by_cat {
        eprintln!("  {:<12} {}/{}", cat, ok, total);
    }
    if !wrong.is_empty() {
        eprintln!("\n{} DISAGREEMENT(S):\n", wrong.len());
        for w in &wrong {
            eprintln!("{}\n", w);
        }
    }

    assert!(
        wrong.is_empty(),
        "final_sweep: {} of {} programs disagree with node",
        wrong.len(),
        cases.len()
    );
}

/// Documented limitations: `jx` must reject these cleanly (never crash, never
/// silently print a wrong value) even though `node` runs them.
#[test]
fn final_sweep_limitations() {
    let bin = match find_binary() {
        Some(b) => b,
        None => {
            eprintln!("SKIP: jx binary not found (final_sweep limitations)");
            return;
        }
    };
    if find_node().is_none() {
        eprintln!("SKIP: node binary not found (final_sweep limitations)");
        return;
    }

    let cases = limitations();
    let mut bad: Vec<String> = Vec::new();
    for c in &cases {
        let jx = run(&bin, c.src, c.name, "");
        if jx.outcome == Outcome::Signal || jx.outcome == Outcome::Hang || jx.outcome == Outcome::Panic
        {
            bad.push(format!(
                "[{}] {} {} (must be a clean rejection)\n     note: {}",
                c.cat,
                c.name,
                jx.outcome.label(),
                c.note
            ));
            continue;
        }
        if jx.outcome == Outcome::Ok {
            // A clean rejection is the contract; succeeding is not a failure,
            // but it means the note is stale.
            eprintln!(
                "NOTE: [{}] {} now runs — the limitation note is stale: {}",
                c.cat, c.name, c.note
            );
        }
    }
    if !bad.is_empty() {
        for b in &bad {
            eprintln!("{}\n", b);
        }
    }
    assert!(
        bad.is_empty(),
        "final_sweep limitations: {} of {} are not clean rejections",
        bad.len(),
        cases.len()
    );
}

/// Open bugs. Each entry is asserted to *still* be broken, so fixing one fails
/// this test until the entry is removed — the list can never rot.
#[test]
fn final_sweep_open_bugs() {
    let bin = match find_binary() {
        Some(b) => b,
        None => {
            eprintln!("SKIP: jx binary not found (final_sweep open bugs)");
            return;
        }
    };
    let node = match find_node() {
        Some(n) => n,
        None => {
            eprintln!("SKIP: node binary not found (final_sweep open bugs)");
            return;
        }
    };

    let cases = open_bugs();
    let mut fixed: Vec<String> = Vec::new();
    for c in &cases {
        match compare(&bin, &node, c) {
            // Still broken: expected.
            Some(_) => {}
            // Now agrees with node: the bug is fixed, drop the entry.
            None => fixed.push(format!("[{}] {} — {}", c.cat, c.name, c.note)),
        }
    }
    if !fixed.is_empty() {
        eprintln!("{} OPEN BUG(S) NOW FIXED — remove from open_bugs():", fixed.len());
        for f in &fixed {
            eprintln!("  {}", f);
        }
    }
    assert!(
        fixed.is_empty(),
        "final_sweep open_bugs: {} entr{} now agree with node and must be removed",
        fixed.len(),
        if fixed.len() == 1 { "y" } else { "ies" }
    );
}
