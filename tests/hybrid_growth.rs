//! Regression + differential suite for the **hybrid tier's heap-growth
//! decline** — `src/bin/jx.rs`'s trap handling for the legacy x86-64 body.
//!
//! The bug this pins: the hybrid tier admitted a perfectly ordinary
//! `push`-grown array, entered it natively, and then ran out of the body's
//! fixed 16 MiB bump heap (`HEAP_OVERFLOW_TRAP`, `0x4000_0000`). A `push`
//! allocates a fresh backing store per element, so the reserve is quadratic in
//! the element count and is gone past ~2.5k elements. The driver refused the
//! trap ("precise VM continuation unavailable; refusing replay after guest
//! execution") and exited 1 — while `--tier=vm-only` answered the same program
//! correctly. A valid program was declined.
//!
//! The rule the fix applies (and this suite enforces):
//!
//!  * a generic-fallback trap is, by contract, "the compiled path declined
//!    this program at run time", never a program error, so it must be
//!    ANSWERED — the hybrid tier replays the program on the verified bytecode
//!    VM, which is the correctness floor and exactly what `--tier=vm-only`
//!    runs;
//!  * the replay happens only when the native run emitted **zero bytes** to
//!    stdout, because that is the only observable channel of this closed-world
//!    in-memory CLI. A single emitted byte keeps the refusal, so an effect can
//!    never be doubled (see `growth_before_print_never_replays`);
//!  * a loop that does not grow the heap must stay native — the fix must not
//!    turn into "decline everything" (see `no_growth_loop_stays_native`).
//!
//! Every case is differential: the same source is run through `jx
//! --tier=vm-only`, through `jx` at the default (hybrid) tier, and through
//! `node` (v22.x, the oracle). No case carries a golden string — an expected
//! value copied out of `jx`'s own output would pin whatever the engine happens
//! to do today, including a wrong answer.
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
}

fn find_binary() -> Option<PathBuf> {
    // Cargo sets `CARGO_BIN_EXE_<name>` for integration tests and it names the
    // binary built from THIS tree, so the suite can never accidentally test a
    // stale `jx`. The directory scan below is the fallback for a build where
    // the bin target was not part of the test build.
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
    let dir = std::env::temp_dir().join("jx_hybrid_growth");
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

fn spawn(bin: &Path, path: &Path, args: &[&str], envs: &[(&str, &str)]) -> Run {
    let mut cmd = Command::new(bin);
    cmd.args(args)
        .arg(path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (k, v) in envs {
        cmd.env(k, v);
    }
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

/// Run `src` with `jx` under the given extra flags and environment.
fn run_jx_env(jx: &Path, src: &str, args: &[&str], envs: &[(&str, &str)]) -> Run {
    match scratch("c", src) {
        Some(p) => {
            let r = spawn(jx, &p, args, envs);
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

/// Run `src` with `jx` under the given extra flags.
fn run_jx(jx: &Path, src: &str, args: &[&str]) -> Run {
    run_jx_env(jx, src, args, &[])
}

/// Run `src` with node, prepending the `print` shim node does not have.
fn run_node(node: &Path, src: &str) -> Run {
    let shimmed = format!("var print=console.log;\n{}", src);
    match scratch("n", &shimmed) {
        Some(p) => {
            let r = spawn(node, &p, &[], &[]);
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

/// Assert one program is ANSWERED by every tier, and that every tier agrees
/// with `node`.
///
/// `--tier=vm-only` is the semantic floor: it must exit 0 and print what node
/// prints. The default (hybrid) tier is the lane this suite exists for — after
/// the fix it must *complete* on every case here, not decline. A decline is
/// exactly the bug: `jx` used to exit 1 on `growth_3000_forof` while the VM
/// answered `4498500`.
fn check_answered(name: &str, src: &str) {
    let Some(jx) = find_binary() else {
        println!("SKIP {name}: no jx binary (set CARGO_TARGET_DIR)");
        return;
    };
    let vm = run_jx(&jx, src, &["--tier=vm-only"]);
    assert!(
        !vm.crashed(),
        "{name}: jx --tier=vm-only {} — a heap-growth program must never crash or hang\nsource:\n{src}",
        vm.describe()
    );
    assert!(
        matches!(&vm.outcome, Outcome::Ok),
        "{name}: jx --tier=vm-only {} — expected a normal completion\nsource:\n{src}",
        vm.describe()
    );

    let hybrid = run_jx(&jx, src, &[]);
    assert!(
        !hybrid.crashed(),
        "{name}: jx (default tier) {} — a decline must be clean, never a crash\nsource:\n{src}",
        hybrid.describe()
    );
    assert!(
        matches!(&hybrid.outcome, Outcome::Ok),
        "{name}: jx (default tier) {} — the hybrid tier must ANSWER a valid \
         heap-growth program (it used to refuse the growth trap), never exit non-zero\nsource:\n{src}",
        hybrid.describe()
    );
    assert!(
        !hybrid.stderr.contains("refusing replay after guest execution"),
        "{name}: the hybrid tier still refuses the growth trap\nstderr:\n{}\nsource:\n{src}",
        hybrid.stderr.trim()
    );

    match find_node() {
        Some(node) => {
            let want = run_node(&node, src);
            assert!(
                matches!(&want.outcome, Outcome::Ok),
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
            assert_eq!(
                hybrid.out(),
                want.out(),
                "{name}: hybrid tier and node disagree\n  jx   = {}\n  node = {}\nsource:\n{src}",
                hybrid.out(),
                want.out()
            );
        }
        None => println!("SKIP {name}: differential half (no node on PATH)"),
    }
}

/// Assert a program that emits output *before* the growth trap is never
/// replayed: the effect is real, so the refusal stands, and the bytes already
/// produced appear exactly once.
fn check_refused_without_replay(name: &str, src: &str, first_line: &str) {
    let Some(jx) = find_binary() else {
        println!("SKIP {name}: no jx binary (set CARGO_TARGET_DIR)");
        return;
    };
    let hybrid = run_jx(&jx, src, &[]);
    assert!(
        !hybrid.crashed(),
        "{name}: jx (default tier) {} — a refusal must be clean, never a crash\nsource:\n{src}",
        hybrid.describe()
    );
    assert!(
        matches!(&hybrid.outcome, Outcome::Err(_)),
        "{name}: jx (default tier) {} — a program that printed before the trap must be \
         refused, not replayed\nsource:\n{src}",
        hybrid.describe()
    );
    assert!(
        hybrid.stderr.contains("refusing replay after guest execution"),
        "{name}: expected the pre-effect refusal, got `{}`\nsource:\n{src}",
        hybrid.stderr.trim()
    );
    // Exactly one occurrence: the pre-trap output is emitted once and the
    // program is never re-run behind it.
    let hits = hybrid
        .stdout
        .lines()
        .filter(|l| l.trim() == first_line)
        .count();
    assert_eq!(
        hits, 1,
        "{name}: the pre-trap print must appear exactly once (never doubled by a replay), \
         saw {hits}\nstdout:\n{}\nsource:\n{src}",
        hybrid.stdout
    );
}

/// Assert a loop that does not grow the heap keeps its native body — the fix
/// must not become "decline everything".
fn check_stays_native(name: &str, src: &str) {
    let Some(jx) = find_binary() else {
        println!("SKIP {name}: no jx binary (set CARGO_TARGET_DIR)");
        return;
    };
    let hybrid = run_jx_env(&jx, src, &[], &[("JX_TRACE_TIER", "1")]);
    assert!(
        !hybrid.crashed(),
        "{name}: jx (default tier) {} — must not crash\nsource:\n{src}",
        hybrid.describe()
    );
    assert!(
        matches!(&hybrid.outcome, Outcome::Ok),
        "{name}: jx (default tier) {} — expected a normal completion\nsource:\n{src}",
        hybrid.describe()
    );
    assert!(
        hybrid.stderr.contains("JX-TIER: compiled"),
        "{name}: a no-growth loop must keep its native body, but the tier trace says \
         otherwise\nstderr:\n{}\nsource:\n{src}",
        hybrid.stderr.trim()
    );
    assert!(
        !hybrid.stderr.contains("JX-TIER: vm"),
        "{name}: a no-growth loop must not be routed to the VM\nstderr:\n{}\nsource:\n{src}",
        hybrid.stderr.trim()
    );
    if let Some(node) = find_node() {
        let want = run_node(&node, src);
        assert!(
            matches!(&want.outcome, Outcome::Ok),
            "{name}: node {} — the oracle must succeed",
            want.describe()
        );
        assert_eq!(
            hybrid.out(),
            want.out(),
            "{name}: hybrid tier and node disagree\n  jx   = {}\n  node = {}\nsource:\n{src}",
            hybrid.out(),
            want.out()
        );
    }
}

/// Declare one `#[test]` per case, so a failure names the case.
macro_rules! answered_cases {
    ($( $name:ident => $src:expr ),* $(,)?) => {
        $(
            #[test]
            fn $name() { check_answered(stringify!($name), $src); }
        )*
    };
}

answered_cases! {
    // ── the reported bug, verbatim ────────────────────────────────────────
    growth_3000_forof => r#"
var a=[]; for(var i=0;i<3000;i++) a.push(i); var s=0; for(var x of a) s+=x; print(s);
"#,
    // Past any plausible reserve: 100k elements is 4·10¹⁰ bytes of quadratic
    // copying in the native bump heap, so the VM must answer it.
    growth_100k_forof => r#"
var a=[]; for(var i=0;i<100000;i++) a.push(i); var s=0; for(var x of a) s+=x; print(s);
"#,
    // Growth and iteration in the same loop, and the accumulator checked
    // against the array's own length.
    growth_inside_loop => r#"
var a=[]; var t=0;
for (var i=0;i<3000;i++) { a.push(i); t+=i; }
var s=0; for (var x of a) s+=x;
print(s+":"+t+":"+a.length);
"#,
    // Growth followed by a callback (`forEach` / `map`) over the grown array.
    growth_with_callback => r#"
var a=[]; for (var i=0;i<3000;i++) a.push(i);
var s=0; a.forEach(function(v){ s+=v; });
var m=a.map(function(v){ return v+1; });
print(s+":"+m[2999]);
"#,
    // Growth followed by an early `break` out of the for-of.
    growth_break => r#"
var a=[]; for (var i=0;i<3000;i++) a.push(i);
var s=0; for (var x of a) { s+=x; if (x===10) break; }
print(s);
"#,
    // Growth followed by an exception thrown and caught.
    growth_exception => r#"
var a=[]; for (var i=0;i<3000;i++) a.push(i);
var out="none";
try { var s=0; for (var x of a) { s+=x; if (x===2999) throw new Error("boom"); } out="no"; }
catch (e) { out="caught:"+e.message; }
print(out);
"#,
    // Growth by index assignment (`a[a.length]=v`) instead of `push`.
    growth_index_assign => r#"
var a=[]; for(var i=0;i<3000;i++) a[a.length]=i;
var s=0; for(var x of a) s+=x; print(s);
"#,
    // Two arrays grown in the same loop: twice the reserve.
    growth_two_arrays => r#"
var a=[],b=[]; for(var i=0;i<1500;i++){ a.push(i); b.push(i*2); }
var s=0; for(var x of a) s+=x; for(var y of b) s+=y; print(s);
"#,
    // A `while` loop grows exactly like a `for` loop.
    growth_while => r#"
var a=[], i=0; while(i<3000){ a.push(i); i++; }
var s=0; for(var x of a) s+=x; print(s);
"#,
    // Growth inside a *called* function: the trap is raised in the callee's
    // body and the answer is the VM's. (The array is returned as a length, not
    // as the array itself — returning the grown array is a separate,
    // pre-existing crash in the escape/stack-alloc path, reported in STATUS.)
    growth_in_called_function => r#"
function grow(n){ var a=[]; for(var i=0;i<n;i++) a.push(i); return a.length; }
print(grow(3000));
"#,
    // Non-numeric elements take the same growth path. This shape already
    // answers on the hybrid tier today; it is pinned so the fix cannot make it
    // worse.
    growth_string_elements => r#"
var a=[]; for (var i=0;i<3000;i++) a.push("s"+i);
print(a.length+":"+a[2999]+":"+(a.indexOf("s2999")>=0));
"#,
}

#[test]
fn growth_before_print_never_replays() {
    // `print` runs at i === 10, thousands of allocations before the reserve is
    // exhausted: a real effect has escaped, so the replay must NOT happen and
    // the bytes already produced must appear exactly once.
    check_refused_without_replay(
        "growth_before_print_never_replays",
        r#"
var a=[]; var s=0;
for (var i=0;i<3000;i++) { a.push(i); if (i===10) print("early"); }
for (var x of a) s+=x;
print(s);
"#,
        "early",
    );
}

#[test]
fn no_growth_loop_stays_native() {
    // No allocation in the loop, so nothing can exhaust the reserve: the body
    // must keep running natively and the fix must not decline it.
    check_stays_native(
        "no_growth_loop_stays_native",
        r#"
var a=[1,2,3,4,5]; var s=0; for (var i=0;i<200000;i++) s+=a[i%5];
print(s);
"#,
    );
}

#[test]
fn no_growth_loop_stays_native_with_constant_growth_bound() {
    // A *bounded* push loop (8 elements) stays far under the reserve, so the
    // hybrid tier must still answer it natively rather than decline it.
    check_stays_native(
        "no_growth_loop_stays_native_with_constant_growth_bound",
        r#"
var a=[]; for (var i=0;i<8;i++) a.push(i*3);
var s=0; for (var i=0;i<200000;i++) s+=a[i%8];
print(s);
"#,
    );
}
