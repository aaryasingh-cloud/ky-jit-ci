// GC soundness regressions for the semantic heap's sweep/compaction
// (Agent C, 2026-12-05).
//
// The semantic collector releases a DEAD record's native handle when it
// sweeps or relocates it. That is what lets the physical collector reclaim
// the payload and what keeps the handle table's high-water mark proportional
// to the live set instead of the allocation count — but it also means a mark
// that misses a reachable object now fails LOUD ("invalid or released object
// reference") instead of silently corrupting the heap. Agent D found exactly
// that on a cyclic graph: pairs a<->b with a cycle, every 4th `a` retained by
// a live array, under allocation pressure. These tests pin the behavior by
// driving the real binary, exactly as the repro did:
//
//   1. cyclic retention under pressure — the JS repro, reduced for the suite.
//   2. the budget's liveness guard — a live set above the old budget ceiling
//      used to pin the threshold at the ceiling while the arena sat AT the
//      ceiling, so every interpreter step collected and the mutator never
//      advanced (the workload never finished).

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Wall-clock budget per run. A livelocked collector must fail the test, not
/// hang the suite.
const TIMEOUT: Duration = Duration::from_secs(180);
const POLL: Duration = Duration::from_millis(50);

struct Run {
    code: Option<i32>,
    signal: Option<i32>,
    stdout: String,
    stderr: String,
    hang: bool,
}

fn describe(run: &Run) -> String {
    if run.hang {
        return "HANG: still running after the budget".to_string();
    }
    if let Some(sig) = run.signal {
        return format!("killed by signal {sig} — CRASH");
    }
    match run.code {
        Some(0) => format!("exited 0, printed `{}`", run.stdout.trim()),
        Some(c) => format!(
            "exited {}: {}",
            c,
            run.stderr.lines().next().unwrap_or("").trim()
        ),
        None => "no exit status".to_string(),
    }
}

/// Run `jx --tier=vm-only <scratch>`, capturing both streams.
fn run_jx(jx: &Path, src: &str) -> Run {
    let dir = std::env::temp_dir().join("jx_agentC_gc");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!("agentC_gc_{}_{}.js", std::process::id(), n));
    if std::fs::write(&path, src).is_err() {
        return Run {
            code: None,
            signal: None,
            stdout: String::new(),
            stderr: "could not write scratch file".to_string(),
            hang: false,
        };
    }
    let mut child = match Command::new(jx)
        .arg("--tier=vm-only")
        .arg(&path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            let _ = std::fs::remove_file(&path);
            return Run {
                code: None,
                signal: None,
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
                use std::io::Read;
                let mut stdout = String::new();
                let mut stderr = String::new();
                if let Some(mut s) = child.stdout.take() {
                    let _ = s.read_to_string(&mut stdout);
                }
                if let Some(mut s) = child.stderr.take() {
                    let _ = s.read_to_string(&mut stderr);
                }
                use std::os::unix::process::ExitStatusExt;
                break Run {
                    code: status.code(),
                    signal: status.signal(),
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
                        code: None,
                        signal: None,
                        stdout: String::new(),
                        stderr: String::new(),
                        hang: true,
                    };
                }
                std::thread::sleep(POLL);
            }
            Err(e) => {
                break Run {
                    code: None,
                    signal: None,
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
    for dir in &dirs {
        let p = dir.join("jx");
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

/// Agent D's use-after-free repro, reduced for the test suite: 500 cyclic
/// pairs, every 4th `a` retained, then 60 000 short-lived allocations to force
/// several collections over the retained cycles. The expected checksum is an
/// independent oracle: sum over retained i of (i + i+1) for i in 0,4,..,496.
#[test]
fn cyclic_retention_survives_collections_under_pressure() {
    let Some(jx) = find_binary() else {
        eprintln!("SKIP: no jx binary found (set CARGO_TARGET_DIR)");
        return;
    };
    let src = r#"
var keep = [];
for (var i = 0; i < 500; i++) {
  var a = { id: i };
  var b = { id: i + 1 };
  a.peer = b;
  b.peer = a;
  if ((i & 3) === 0) keep.push(a);
}
for (var i = 0; i < 60000; i++) { var t = { x: i }; }
var s = 0;
for (var i = 0; i < keep.length; i++) { s += keep[i].id + keep[i].peer.id; }
print("cyclic-regress " + keep.length + " " + s);
"#;
    let run = run_jx(&jx, src);
    assert!(!run.hang, "the cyclic workload must finish: {}", describe(&run));
    assert_eq!(run.signal, None, "no crash allowed: {}", describe(&run));
    assert_eq!(run.code, Some(0), "clean exit required: {}", describe(&run));
    assert!(
        run.stdout.contains("cyclic-regress 125 62125"),
        "cycle members reachable only through a live root must survive every \
         collection: {}",
        describe(&run)
    );
}

/// The budget's liveness guard: a live set above the budget ceiling must still
/// admit a batch of allocations between two collections. Before the guard the
/// threshold was pinned at the ceiling while the arena sat AT the ceiling, so
/// `collection_due()` was permanently true and the mutator never advanced.
#[test]
fn large_live_set_still_admits_an_allocation_batch() {
    let Some(jx) = find_binary() else {
        eprintln!("SKIP: no jx binary found (set CARGO_TARGET_DIR)");
        return;
    };
    let src = r#"
var keep = [];
for (var i = 0; i < 40000; i++) { keep.push({ id: i, peer: null }); }
for (var i = 0; i < keep.length; i++) { keep[i].peer = keep[(i + 1) % keep.length]; }
var sink = 0;
for (var j = 0; j < 200000; j++) { var o = { x: j, y: j + 1 }; sink += o.x; }
var s = 0;
for (var i = 0; i < keep.length; i++) { s = (s + keep[i].id) | 0; }
print("large-live " + keep.length + " " + s + " " + sink);
"#;
    let run = run_jx(&jx, src);
    assert!(!run.hang, "a large live set must not livelock: {}", describe(&run));
    assert_eq!(run.signal, None, "no crash allowed: {}", describe(&run));
    assert_eq!(run.code, Some(0), "clean exit required: {}", describe(&run));
    assert!(
        run.stdout.contains("large-live 40000 "),
        "the mutator must make progress with a live set above the budget \
         ceiling: {}",
        describe(&run)
    );
}