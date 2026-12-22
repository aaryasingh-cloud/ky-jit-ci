//! Regression suite for the **push-grown array returned from a function**
//! SIGSEGV on the default (hybrid) tier — `src/backend/x86_64.rs`'s handling of
//! a trap raised inside a callee.
//!
//! The bug this pins:
//!
//! ```js
//! function grow(n){ var a=[]; for(var i=0;i<n;i++) a.push(i); return a; }
//! var r=grow(3000); print(r.length);      // exit 139 (SIGSEGV) on the default tier
//! ```
//!
//! `a.push(i)` allocates a fresh backing store per element, so the legacy
//! x86-64 body's fixed 16 MiB bump heap is exhausted past ~2k elements and a
//! `HEAP_OVERFLOW_TRAP` fires **inside `grow`**. The trap stub recorded the id
//! and returned the `undefined` sentinel (`1`) to `grow`'s caller, which kept
//! running and dereferenced address `1` as an array (`mov 0x4(%rcx)` with
//! `rcx=1`) — a wild read, before the driver could observe the trap. The
//! `--tier=vm-only` lane answered the same program correctly.
//!
//! The fix: after every compiled call, `X86CodeGen` re-checks the recorded
//! trap and, if one fired, abandons the calling frame with the same
//! `undefined` sentinel, so a callee trap climbs the native stack to the driver
//! instead of the caller consuming the sentinel as a real value. The driver
//! then replays a generic-fallback trap on the verified bytecode VM (the
//! correctness floor) or reports it — never a signal, never a wrong answer.
//!
//! Every case is checked for two properties, independent of policy:
//!
//!  * **no crash / no hang** on *every* tier (a SIGSEGV here is the bug);
//!  * **the default (hybrid) tier agrees with `--tier=vm-only`**, the semantic
//!    floor, whenever the default tier answers at all. A clean decline
//!    (`--tier=legacy-native-only`, which asked for native and cannot replay)
//!    is permitted; a crash or a wrong number is not.
//!
//! The binary is located via `CARGO_BIN_EXE_jx` / `CARGO_TARGET_DIR` (falling
//! back to `target/`); when it is absent every test prints `SKIP` and returns,
//! so the suite never fails merely because the binary was not built. `node` is
//! located on `PATH` and a missing `node` skips only the differential half.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Wall-clock budget per program.
const TIMEOUT: Duration = Duration::from_secs(120);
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
                let first = self.stderr.lines().next().unwrap_or("").trim().to_string();
                if first.is_empty() {
                    format!("exited {} (clean error)", c)
                } else {
                    format!("exited {}: {}", c, first)
                }
            }
            Outcome::Signal(s) => format!("killed by signal {} — CRASH", s),
            Outcome::Hang => format!("HANG: still running after {}s", TIMEOUT.as_secs()),
        }
    }

    fn crashed(&self) -> bool {
        matches!(self.outcome, Outcome::Signal(_) | Outcome::Hang)
    }

    fn answered(&self) -> bool {
        matches!(self.outcome, Outcome::Ok)
    }
}

fn find_binary() -> Option<PathBuf> {
    if let Some(p) = option_env!("CARGO_BIN_EXE_jx") {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Some(p);
        }
    }
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Ok(dir) = std::env::var("CARGO_TARGET_DIR") {
        if !dir.is_empty() {
            let d = PathBuf::from(dir);
            dirs.push(d.join("debug"));
            dirs.push(d.clone());
            dirs.push(d.join("release"));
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

fn find_node() -> Option<PathBuf> {
    for d in std::env::var("PATH").unwrap_or_default().split(':') {
        if d.is_empty() {
            continue;
        }
        let p = PathBuf::from(d).join("node");
        if p.is_file() {
            return Some(p);
        }
    }
    None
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

fn scratch(tag: &str, src: &str) -> Option<PathBuf> {
    let dir = std::env::temp_dir().join("jx_grow_escape");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!(
        "{}_{}_{}_{}.js",
        tag,
        std::process::id(),
        n,
        src.len() as u64 ^ fnv(src)
    ));
    match std::fs::write(&path, src) {
        Ok(()) => Some(path),
        Err(_) => None,
    }
}

fn spawn(bin: &Path, path: &Path, args: &[&str]) -> Run {
    let mut cmd = Command::new(bin);
    cmd.args(args)
        .arg(path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            return Run {
                outcome: Outcome::Err(-1),
                stdout: String::new(),
                stderr: format!("could not spawn: {}", e),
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
                        let mut buf = String::new();
                        use std::io::Read;
                        let _ = s.read_to_string(&mut buf);
                        buf
                    })
                    .unwrap_or_default();
                let stderr = child
                    .stderr
                    .take()
                    .map(|mut s| {
                        let mut buf = String::new();
                        use std::io::Read;
                        let _ = s.read_to_string(&mut buf);
                        buf
                    })
                    .unwrap_or_default();
                use std::os::unix::process::ExitStatusExt;
                let outcome = match status.signal() {
                    Some(sig) => Outcome::Signal(sig),
                    None => match status.code() {
                        Some(0) => Outcome::Ok,
                        Some(c) => Outcome::Err(c),
                        None => Outcome::Err(-1),
                    },
                };
                return Run {
                    outcome,
                    stdout,
                    stderr,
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
                let _ = child.kill();
                let _ = child.wait();
                return Run {
                    outcome: Outcome::Err(-1),
                    stdout: String::new(),
                    stderr: format!("wait failed: {}", e),
                };
            }
        }
    }
}

/// Run `src` with `jx` under the given extra flags.
fn run_jx(jx: &Path, src: &str, args: &[&str]) -> Run {
    match scratch("c", src) {
        Some(p) => {
            let r = spawn(jx, &p, args);
            let _ = std::fs::remove_file(&p);
            r
        }
        None => Run {
            outcome: Outcome::Err(-1),
            stdout: String::new(),
            stderr: "could not write scratch file".to_string(),
        },
    }
}

/// Run `src` with node, prepending the `print` shim node does not have.
fn run_node(node: &Path, src: &str) -> Run {
    let shimmed = format!("var print=console.log;\n{}", src);
    match scratch("n", &shimmed) {
        Some(p) => {
            let r = spawn(node, &p, &[]);
            let _ = std::fs::remove_file(&p);
            r
        }
        None => Run {
            outcome: Outcome::Err(-1),
            stdout: String::new(),
            stderr: "could not write scratch file".to_string(),
        },
    }
}

/// Assert one program is never a crash on any tier, and that the default
/// (hybrid) tier either answers what `--tier=vm-only` answers or declines
/// cleanly — never a signal, never a wrong number.
fn check_no_crash_and_agree(name: &str, src: &str) {
    let Some(jx) = find_binary() else {
        println!("SKIP {name}: no jx binary (set CARGO_TARGET_DIR)");
        return;
    };

    // The semantic floor. It must answer, and it must never crash.
    let vm = run_jx(&jx, src, &["--tier=vm-only"]);
    assert!(
        !vm.crashed(),
        "{name}: jx --tier=vm-only {} — a valid program must never crash or hang\nsource:\n{src}",
        vm.describe()
    );
    assert!(
        vm.answered(),
        "{name}: jx --tier=vm-only {} — expected a normal completion\nsource:\n{src}",
        vm.describe()
    );

    // The reported lane. It must never crash; and when it answers, the answer
    // must equal the VM's.
    let hybrid = run_jx(&jx, src, &[]);
    assert!(
        !hybrid.crashed(),
        "{name}: jx (default tier) {} — a returned push-grown array must never \
         crash or hang (this is the reported SIGSEGV)\nsource:\n{src}",
        hybrid.describe()
    );
    if hybrid.answered() {
        assert_eq!(
            hybrid.out(),
            vm.out(),
            "{name}: default tier and vm tier disagree on an answered program\n  jx(default) = {}\n  jx(vm)      = {}\nsource:\n{src}",
            hybrid.out(),
            vm.out()
        );
    }

    // The native-only lane asked for native and cannot replay; a clean decline
    // is fine, a crash is not.
    let native = run_jx(&jx, src, &["--tier=legacy-native-only"]);
    assert!(
        !native.crashed(),
        "{name}: jx --tier=legacy-native-only {} — a native-only decline must be \
         clean, never a crash\nsource:\n{src}",
        native.describe()
    );

    // Differential against node when it is available: the VM answer is node's.
    if let Some(node) = find_node() {
        let want = run_node(&node, src);
        assert!(
            want.answered(),
            "{name}: node {} — the oracle must succeed; the case is malformed",
            want.describe()
        );
        assert_eq!(
            vm.out(),
            want.out(),
            "{name}: vm tier and node disagree\n  jx   = {}\n  node = {}\nsource:\n{src}",
            vm.out(),
            want.out()
        );
        if hybrid.answered() {
            assert_eq!(
                hybrid.out(),
                want.out(),
                "{name}: default tier and node disagree\n  jx   = {}\n  node = {}\nsource:\n{src}",
                hybrid.out(),
                want.out()
            );
        }
    } else {
        println!("SKIP {name}: differential half (no node on PATH)");
    }
}

/// The exact reported repro: return a push-grown array and read its length.
#[test]
fn grow_returned_array_length() {
    check_no_crash_and_agree(
        "grow_returned_array_length",
        "function grow(n){ var a=[]; for(var i=0;i<n;i++) a.push(i); return a; }\n\
         var r=grow(3000); print(r.length);\n",
    );
}

/// The reported threshold straddled: below it the native body answers, above it
/// used to SIGSEGV. Both must be clean and agree with the VM.
#[test]
fn grow_threshold_both_sides() {
    check_no_crash_and_agree(
        "grow_threshold_below",
        "function grow(n){ var a=[]; for(var i=0;i<n;i++) a.push(i); return a; }\n\
         var r=grow(1000); print(r.length);\n",
    );
    check_no_crash_and_agree(
        "grow_threshold_above",
        "function grow(n){ var a=[]; for(var i=0;i<n;i++) a.push(i); return a; }\n\
         var r=grow(2500); print(r.length);\n",
    );
}

/// The twin that returns the *length* rather than the array: the sentinel the
/// trap stub produces used to be printed verbatim (`1`).
#[test]
fn grow_returned_length() {
    check_no_crash_and_agree(
        "grow_returned_length",
        "function grow(n){ var a=[]; for(var i=0;i<n;i++) a.push(i); return a.length; }\n\
         print(grow(3000));\n",
    );
}

/// Store the returned array in an object, then read it back.
#[test]
fn grow_stored_in_object() {
    check_no_crash_and_agree(
        "grow_stored_in_object",
        "function grow(n){ var a=[]; for(var i=0;i<n;i++) a.push(i); return a; }\n\
         var o={}; o.arr=grow(3000); print(o.arr.length);\n",
    );
}

/// Return the grown array from a closure.
#[test]
fn grow_returned_from_closure() {
    check_no_crash_and_agree(
        "grow_returned_from_closure",
        "function grow(n){ var a=[]; for(var i=0;i<n;i++) a.push(i); return a; }\n\
         var make = function(){ return grow(3000); };\n\
         var a=make(); print(a.length);\n",
    );
}

/// Nested grow calls: the inner call traps and the outer must not consume it.
#[test]
fn grow_nested() {
    check_no_crash_and_agree(
        "grow_nested",
        "function grow(n){ var a=[]; for(var i=0;i<n;i++) a.push(i); return a; }\n\
         var r=grow(grow(3000).length); print(r.length);\n",
    );
}

/// Pass the grown array to a callback: the callback must see a real array, not
/// the sentinel.
#[test]
fn grow_passed_to_callback() {
    check_no_crash_and_agree(
        "grow_passed_to_callback",
        "function grow(n){ var a=[]; for(var i=0;i<n;i++) a.push(i); return a; }\n\
         function firstLen(arr){ return arr.length; }\n\
         print(firstLen(grow(3000)));\n",
    );
}

/// Sum a returned, grown array element-by-element (reads through the pointer).
#[test]
fn grow_summed_after_return() {
    check_no_crash_and_agree(
        "grow_summed_after_return",
        "function grow(n){ var a=[]; for(var i=0;i<n;i++) a.push(i); return a; }\n\
         var a=grow(3000); var s=0; for(var i=0;i<a.length;i++) s=s+a[i]; print(s);\n",
    );
}

/// Determinism: the same repro answers the same value on repeated runs, and
/// never crashes.
#[test]
fn grow_is_deterministic() {
    let Some(jx) = find_binary() else {
        println!("SKIP grow_is_deterministic: no jx binary (set CARGO_TARGET_DIR)");
        return;
    };
    let src = "function grow(n){ var a=[]; for(var i=0;i<n;i++) a.push(i); return a; }\n\
               var r=grow(3000); print(r.length);\n";
    let mut seen: Option<String> = None;
    for _ in 0..3 {
        let r = run_jx(&jx, src, &[]);
        assert!(
            !r.crashed(),
            "grow_is_deterministic: jx (default tier) {} — must never crash\nsource:\n{src}",
            r.describe()
        );
        if r.answered() {
            match &seen {
                Some(prev) => assert_eq!(
                    &r.out(),
                    prev,
                    "grow_is_deterministic: nondeterministic answer across runs"
                ),
                None => seen = Some(r.out()),
            }
        }
    }
}
