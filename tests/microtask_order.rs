//! Microtask (promise job) ORDERING at the default tier.
//!
//! ES `HostEnqueuePromiseJob` ordering: a reaction queued by a script runs when
//! that script's job completes, never between two of its statements. The
//! default tier executes the program natively (Tier-1) and hands single
//! *parked operations* back to the JX-VM interpreter, so the VM's job
//! checkpoint must NOT fire when a parked operation returns — only the
//! driver's script boundary may drain the queue.
//!
//! Measured bug this pins (before the fix): `Promise.resolve().then(()=>print("job"));
//! print("sync");` printed `job, sync` on the default tier while `--tier=vm-only`
//! and node print `sync, job`. `mt9` below was a *wrong answer*: the queued
//! reaction ran mid-script and made a synchronously-visible variable change
//! before a later statement read it.
//!
//! Every expectation is node v22.24.0's output for the identical source (`print`
//! shimmed to `console.log`); the `--tier=vm-only` column is the second,
//! independent oracle. Node is never spawned from this suite.
//!
//! The binary is located via `CARGO_TARGET_DIR`; if it is absent every test
//! prints `SKIP` and returns, so `cargo test` never fails merely because the
//! binary was not built.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Wall-clock budget per program.
const TIMEOUT: Duration = Duration::from_secs(20);
/// Poll granularity while waiting for the child.
const POLL: Duration = Duration::from_millis(5);

struct Run {
    ok: bool,
    status: String,
    stdout: String,
    stderr: String,
}

impl Run {
    fn out(&self) -> String {
        self.stdout
            .lines()
            .map(|l| l.trim_end())
            .collect::<Vec<_>>()
            .join("\n")
    }
}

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
        dirs.push(m.join("target"));
    }
    dirs.push(PathBuf::from("target").join("debug"));
    dirs.push(PathBuf::from("target").join("release"));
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

fn run_jx(jx: &Path, flags: &[&str], src: &str) -> Run {
    let dir = std::env::temp_dir().join("jx_microtask_order");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!("mt_{}_{}.js", std::process::id(), n));
    if std::fs::write(&path, src).is_err() {
        return Run {
            ok: false,
            status: "could not write scratch file".into(),
            stdout: String::new(),
            stderr: String::new(),
        };
    }
    let mut cmd = Command::new(jx);
    for f in flags {
        cmd.arg(f);
    }
    cmd.arg(&path).stdout(Stdio::piped()).stderr(Stdio::piped());
    let spawned = cmd.spawn();
    let mut child = match spawned {
        Ok(c) => c,
        Err(e) => {
            let _ = std::fs::remove_file(&path);
            return Run {
                ok: false,
                status: format!("could not spawn jx: {e}"),
                stdout: String::new(),
                stderr: String::new(),
            };
        }
    };
    let start = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(s)) => break Some(s),
            Ok(None) => {
                if start.elapsed() > TIMEOUT {
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                std::thread::sleep(POLL);
            }
            Err(e) => {
                let _ = std::fs::remove_file(&path);
                return Run {
                    ok: false,
                    status: format!("wait failed: {e}"),
                    stdout: String::new(),
                    stderr: String::new(),
                };
            }
        }
    };
    let out = child.wait_with_output().ok();
    let _ = std::fs::remove_file(&path);
    match (status, out) {
        (Some(s), Some(o)) => Run {
            ok: s.success(),
            status: format!("{s}"),
            stdout: String::from_utf8_lossy(&o.stdout).to_string(),
            stderr: String::from_utf8_lossy(&o.stderr).to_string(),
        },
        (None, _) => Run {
            ok: false,
            status: "HANG: still running after 20s".into(),
            stdout: String::new(),
            stderr: String::new(),
        },
        (_, None) => Run {
            ok: false,
            status: "no output".into(),
            stdout: String::new(),
            stderr: String::new(),
        },
    }
}

/// `(name, source, node v22.24.0 stdout)`.
///
/// The expected column is the spec-correct answer, identical on node and on
/// `--tier=vm-only`; it is asserted on BOTH tiers, so a regression in either
/// direction is caught.
const CASES: &[(&str, &str, &str)] = &[
    (
        "one_then_then_sync_print",
        "Promise.resolve().then(()=>print(\"job\"));\nprint(\"sync\");\n",
        "sync\njob",
    ),
    (
        "two_thens_keep_queue_order",
        "Promise.resolve().then(()=>print(\"a\"));\nPromise.resolve().then(()=>print(\"b\"));\nprint(\"sync\");\n",
        "sync\na\nb",
    ),
    (
        "nested_then_queues_behind",
        "Promise.resolve().then(()=>{ print(\"a\"); Promise.resolve().then(()=>print(\"c\")); });\nprint(\"sync\");\n",
        "sync\na\nc",
    ),
    (
        "then_chain_then_then_then",
        "Promise.resolve().then(()=>print(\"1\")).then(()=>print(\"2\")).then(()=>print(\"3\"));\nprint(\"sync\");\n",
        "sync\n1\n2\n3",
    ),
    (
        "async_main_await",
        "async function main(){ print(\"before\"); await null; print(\"after\"); }\nmain();\nprint(\"sync\");\n",
        "before\nsync\nafter",
    ),
    (
        "promise_all_of_resolved",
        "Promise.all([Promise.resolve(1), Promise.resolve(2)]).then(v=>print(\"all-len\", v.length));\nprint(\"sync\");\n",
        "sync\nall-len 2",
    ),
    (
        "rejection_catch_runs_after_script",
        "Promise.reject(new Error(\"boom\")).catch(e=>print(\"caught:\"+e.message));\nprint(\"sync\");\n",
        "sync\ncaught:boom",
    ),
    (
        "nested_async_await_order",
        "async function a(){ print(\"a1\"); await null; print(\"a2\"); }\nasync function b(){ print(\"b1\"); await a(); print(\"b2\"); }\nb();\nprint(\"sync\");\n",
        "b1\na1\nsync\na2\nb2",
    ),
    (
        // The wrong-answer case: the queued reaction must not observe its own
        // effect before the script's later statements run.
        "job_must_not_mutate_before_later_statement",
        "var s = \"start\";\nPromise.resolve().then(()=>{ s = \"job\"; print(\"job saw\", s); });\nif (s !== \"start\") throw new Error(\"microtask ran mid-script: \" + s);\nprint(\"sync\", s);\n",
        "sync start\njob saw job",
    ),
    (
        "sync_try_catch_between_thens",
        "try { throw new Error(\"t\"); } catch (e) { print(\"caught-sync:\"+e.message); }\nPromise.resolve().then(()=>print(\"j1\"));\ntry { JSON.parse(\"{\"); } catch (e) { print(\"caught-sync2\"); }\nPromise.resolve().then(()=>print(\"j2\"));\nprint(\"sync\");\n",
        "caught-sync:t\ncaught-sync2\nsync\nj1\nj2",
    ),
];

#[test]
fn default_tier_microtask_order_matches_vm_and_node() {
    let Some(jx) = find_binary() else {
        println!("SKIP: jx binary not found (set CARGO_TARGET_DIR)");
        return;
    };
    let mut failures: Vec<String> = Vec::new();
    for (name, src, expected) in CASES {
        let vm = run_jx(&jx, &["--tier=vm-only"], src);
        if !vm.ok {
            failures.push(format!(
                "{name}: vm-only did not exit cleanly ({}): {}",
                vm.status,
                vm.stderr.lines().next().unwrap_or("")
            ));
            continue;
        }
        if vm.out() != *expected {
            failures.push(format!(
                "{name}: vm-only `{}` != node `{}`",
                vm.out().replace('\n', " | "),
                expected.replace('\n', " | ")
            ));
            continue;
        }
        let native = run_jx(&jx, &[], src);
        if !native.ok {
            failures.push(format!(
                "{name}: default tier did not exit cleanly ({}): {}",
                native.status,
                native.stderr.lines().next().unwrap_or("")
            ));
            continue;
        }
        if native.out() != *expected {
            failures.push(format!(
                "{name}: default tier `{}` != `{}` (vm-only/node)",
                native.out().replace('\n', " | "),
                expected.replace('\n', " | ")
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "microtask ordering diverged:\n{}",
        failures.join("\n")
    );
}
