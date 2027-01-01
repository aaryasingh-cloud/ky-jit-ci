//! Array-literal size limits, pinned against node.
//!
//! Three bugs, all reproduced 2026-10-25 on the driver of that day, all with
//! one root cause, all fixed by it:
//!
//! 1. **SIGSEGV at ~32764 total array-literal elements.** Four 8191-element
//!    f64 literals plus a map loop and a fold dumped core (exit 139), with the
//!    SPP bridge on and off alike.
//! 2. **A wrong answer at the same boundary.** The Task-3 map
//!    `d[i]=a[i]*b[i]+c[i]` over f64 arrays was wrong at every N ≥ 8191 (four
//!    literals of N): at N=10000 exactly one element was wrong, and at N=8191
//!    the bridge-on and bridge-off answers *disagreed with each other*.
//! 3. **A depth-2 nest that clean-trapped above ~11k elements/array.** The 2-D
//!    map `for(i){for(j){a[i*C+j]=b[i*C+j]+c[i*C+j];}}` ran at C=104 (10,816
//!    elements/array) and exited 1 with `runtime trap 1073741824 (a guard
//!    failed)` at C=106 (11,236).
//!
//! # Root cause — a 16-bit local-VReg field in the backend's GVReg encoding
//!
//! `src/backend/x86_64.rs` numbered every SSA value as
//! `gvreg = (block_index << 16) | local_vreg`, with `local_vreg` masked to 16
//! bits. `VReg` is a `u32` and a single block can therefore define more than
//! 65536 values — an array literal costs two VRegs per element (three when a
//! store widens the literal's element kind, because each element then also
//! needs an `I32ToF64`) — so a 32767-element literal already crosses 65536.
//! Past it, `VReg(v)` and `VReg(v & 0xFFFF)` in the same block shared one
//! GVReg: `analyze` built two live intervals for it, `interval_of` kept only
//! the last, and every read of the first was served from the second's home.
//!
//! That is a wrong answer when the home happens to hold something harmless, a
//! guard failure when it holds a value a guard rejects, and a SIGSEGV when it
//! holds a pointer the program never formed — which is why the three symptoms
//! looked like three bugs. The boundary is *total VRegs in one block*, not
//! total elements: 32766 elements of one int literal is 65535 VRegs and runs,
//! 32767 is 65537 and dies.
//!
//! # The fix
//!
//! The split is now 32/32 (`(block_index << 32) | local_vreg`), so a block can
//! define 2^32 values before any aliasing is possible. That is not a limit a
//! program reaches: the bump heap (16 MiB, guarded by `HEAP_OVERFLOW_TRAP`) and
//! the quadratic compile cost both bind long before the VReg space does, and
//! the heap guard still traps cleanly rather than scribbling past the mapping.
//!
//! Every expected value below was measured against `node` v22.23.3 on the
//! identical source before being pinned here. The binary is located via
//! `CARGO_TARGET_DIR`; if it is absent every test prints `SKIP` and returns, so
//! `cargo test` never fails merely because the binary was not built.
//!
//! The large cases are slow to *compile* — the lowering and the backend are
//! both quadratic in literal elements, roughly 2.3e-09 s per element squared,
//! so a 32767-element literal is ~2.4 s and a 40000-element one ~3.7 s. The
//! whole suite is ~45 s on an idle box.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Distinct scratch-file names: `cargo test` runs the test functions as threads
/// of one process, so the pid alone does not separate them.
static SCRATCH: AtomicU64 = AtomicU64::new(0);

/// Serializes the tests that flip `JX_SPP_OFF`: the flag is process-wide and
/// read per compile, so two tests that disagree about it cannot overlap.
static BRIDGE_LOCK: Mutex<()> = Mutex::new(());

/// Wall-clock budget per program. Generous, because a 40000-element literal
/// takes ~4 s to compile on an idle box and this one is shared with two other
/// agents.
const TIMEOUT: Duration = Duration::from_secs(120);
/// Poll granularity while waiting for the child.
const POLL: Duration = Duration::from_millis(10);

// ---------------------------------------------------------------------------
// Source generators
// ---------------------------------------------------------------------------

/// `[v(0), v(1), … v(n-1)]` — the literal body, with no spaces so the source
/// stays small enough to build inline.
fn lit(n: usize, v: impl Fn(usize) -> String) -> String {
    let mut s = String::with_capacity(n * 6);
    s.push('[');
    for i in 0..n {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&v(i));
    }
    s.push(']');
    s
}

/// One integer literal of `n` elements holding `0..n-1`, then four reads that
/// straddle the whole array. Two VRegs per element, so the largest VReg is
/// `2n + 3` — the shape that pins the 65536 boundary exactly.
fn one_int_literal(n: usize) -> String {
    format!(
        "let a={};print(a[0]);print(a[1]);print(a[{}]);print(a[{}]);",
        lit(n, |i| i.to_string()),
        n - 2,
        n - 1
    )
}

/// Four f64 literals of `n` elements (`a`, `b`, `c` doubles, `d` integers that
/// the map widens) plus the Task-3 map and a fold — the exact shape of the
/// 2026-10-25 repro. `d` being an *integer* literal is what costs three VRegs
/// per element instead of two, which is why this shape crosses the boundary at
/// a smaller `n` than a plain double literal does.
fn four_lit_map(n: usize) -> String {
    let f = |i: usize| format!("{}.5", i + 1);
    format!(
        "let a={a};let b={b};let c={c};let d={d};",
        a = lit(n, f),
        b = lit(n, f),
        c = lit(n, f),
        d = lit(n, |_| "0".to_string())
    ) + &format!(
        "for (let i=0;i<{n};i=i+1) {{ d[i]=a[i]*b[i]+c[i]; }} \
         let s=0.0; for (let i=0;i<{n};i=i+1) {{ s=s+d[i]; }} print(s);",
        n = n
    )
}

/// `k` literals of `n` f64 elements each, then one fold that reads all of them
/// — the total-elements-across-literals axis of the boundary.
fn k_lits_fold(k: usize, n: usize) -> String {
    let mut src = String::new();
    for j in 0..k {
        src.push_str(&format!("let a{}={};", j, lit(n, |i| format!("{}.5", i + 1))));
    }
    let terms: Vec<String> = (0..k).map(|j| format!("a{}[i]", j)).collect();
    src.push_str(&format!(
        "let s=0.0; for(let i=0;i<{n};i=i+1){{s=s+{t};}} print(s);",
        n = n,
        t = terms.join("+")
    ));
    src
}

/// The depth-2 nest: `a[i*C+j] = b[i*C+j] + c[i*C+j]` over three integer
/// literals of `C*C` elements. The shape that clean-trapped at C=106.
fn nest2d(c: usize) -> String {
    let n = c * c;
    format!(
        "let a={a};let b={b};let c={c};",
        a = lit(n, |_| "0".to_string()),
        b = lit(n, |i| i.to_string()),
        c = lit(n, |i| i.to_string())
    ) + &format!(
        "for (let i=0;i<{c};i=i+1) {{ for (let j=0;j<{c};j=j+1) \
         {{ a[i*{c}+j]=b[i*{c}+j]+c[i*{c}+j]; }} }} \
         let s=0; for (let i=0;i<{n};i=i+1) {{ s=s+a[i]; }} print(s);",
        c = c,
        n = n
    )
}

/// A literal that outgrows the 16 MiB bump heap through `push`. The heap guard
/// must trap cleanly; a SIGSEGV here is the bug this suite exists to catch.
fn heap_exhaustion() -> String {
    format!(
        "let a={}; for(let i=0;i<100000;i=i+1){{a.push(i);}} print(a.length);",
        lit(1000, |i| format!("{}.5", i + 1))
    )
}

// ---------------------------------------------------------------------------
// Running the binary
// ---------------------------------------------------------------------------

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
            Outcome::Hang => "HANG: still running after the budget".to_string(),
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

/// Compile and run `src`, writing it to a scratch file first.
fn run_jx(jx: &Path, src: &str) -> Run {
    run_jx_with(jx, src, &[])
}

/// Compile and run `src` with extra environment variables set on the child.
fn run_jx_with(jx: &Path, src: &str, env: &[(&str, &str)]) -> Run {
    let dir = std::env::temp_dir().join("jx_litlimit");
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join(format!(
        "ll_{}_{}.js",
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
    let run = spawn(jx, &path, env);
    let _ = std::fs::remove_file(&path);
    run
}

fn spawn(jx: &Path, path: &Path, env: &[(&str, &str)]) -> Run {
    // `JX_SPP_OFF` is removed from the child's environment rather than merely
    // left unset: the flag is process-wide in *this* process too, and a test
    // that flips it for an in-process compile must not be able to hand it to a
    // subprocess that is meant to be running with the bridge on.
    let mut cmd = Command::new(jx);
    cmd.arg(path)
        .env_remove("JX_SPP_OFF")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (k, v) in env {
        cmd.env(k, v);
    }
    let mut child = match cmd.spawn() {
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

// ---------------------------------------------------------------------------
// Assertions
// ---------------------------------------------------------------------------

fn binary() -> Option<PathBuf> {
    let b = find_binary();
    if b.is_none() {
        println!("SKIP: jx binary not found");
    }
    b
}

/// Exit 0 printing exactly `want` — node's answer, which this case now matches.
fn expect_out(jx: &Path, name: &str, src: &str, want: &str) {
    let run = run_jx(jx, src);
    assert!(
        matches!(run.outcome, Outcome::Ok),
        "{}: expected exit 0 printing `{}`, got {}",
        name,
        want,
        run.describe()
    );
    assert_eq!(run.out(), want, "{}: wrong output", name);
}

/// The crash-safety invariant shared by every case: the process must never be
/// killed by a signal and never hang.
fn expect_no_crash(jx: &Path, name: &str, src: &str) {
    let run = run_jx(jx, src);
    assert!(
        !matches!(run.outcome, Outcome::Signal(_) | Outcome::Hang),
        "{}: must never signal or hang, got {}",
        name,
        run.describe()
    );
}

// ---------------------------------------------------------------------------
// The boundary
// ---------------------------------------------------------------------------

/// The 16-bit local-VReg field, and the two sides of it.
///
/// A plain integer literal costs two VRegs per element, so the largest VReg of
/// `one_int_literal(n)` is `2n + 3`:
///
/// | n      | largest VReg | past 65536? | before the fix            |
/// |--------|--------------|-------------|---------------------------|
/// | 32766  | 65535        | no          | ran, correct              |
/// | 32767  | 65537        | **yes**     | SIGSEGV (exit 139)        |
/// | 32768  | 65539        | yes         | ran, `a[n-1]` printed `1` |
/// | 32769  | 65541        | yes         | ran, `a[0]` printed `n-1` |
///
/// 32767 is the first size that dies and 32768/32769 are the first sizes that
/// answer *wrong*, which is the same aliasing seen from two sides: at 32767 the
/// hijacked home holds a pointer, at 32768/32769 it holds a number.
#[test]
fn litlimit_the_vreg_boundary_is_gone() {
    let Some(jx) = binary() else { return };
    // Just below: the last size whose VRegs all fit in 16 bits.
    expect_out(&jx, "one_int_literal(32766)", &one_int_literal(32766), "0 1 32764 32765");
    // Just at: the first size that aliases. This one segfaulted.
    expect_out(&jx, "one_int_literal(32767)", &one_int_literal(32767), "0 1 32765 32766");
    // Just above: the first sizes that answered wrong.
    expect_out(&jx, "one_int_literal(32768)", &one_int_literal(32768), "0 1 32766 32767");
    expect_out(&jx, "one_int_literal(32769)", &one_int_literal(32769), "0 1 32767 32768");
    // Comfortably above: 40000 elements is 80003 VRegs, 22% past the old field.
    expect_out(&jx, "one_int_literal(40000)", &one_int_literal(40000), "0 1 39998 39999");
}

/// The original repro: four 8191-element literals (32764 total), a map and a
/// fold. This is the program that dumped core on 2026-10-25.
#[test]
fn litlimit_four_8191_literals_with_a_map_and_a_fold() {
    let Some(jx) = binary() else { return };
    expect_out(
        &jx,
        "four_lit_map(8191)",
        &four_lit_map(8191),
        "183285491711.25",
    );
}

/// The total-elements axis: 65532 elements across four literals of 16383. The
/// benchmark agent's sweep found this total segfaulting too, and it is the same
/// boundary seen from the other side — 16383 elements per literal is 49149
/// VRegs, but four of them in one block is 196599.
#[test]
fn litlimit_65532_total_elements_across_four_literals() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "k_lits_fold(4, 16383)", &k_lits_fold(4, 16383), "536870910");
}

/// Bug 2's measurement: the Task-3 map at N=10000, where exactly one element
/// was wrong before the fix.
#[test]
fn litlimit_the_task3_map_at_10000() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "four_lit_map(10000)", &four_lit_map(10000), "333483352500");
}

/// Bug 2's other half: at N=8191 the bridge-on and bridge-off answers
/// disagreed with each other. They must now agree with each other *and* with
/// node.
#[test]
fn litlimit_bridge_on_and_off_agree_at_the_boundary() {
    let Some(jx) = binary() else { return };
    let _serial = BRIDGE_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    for n in [8191usize, 10000] {
        let src = four_lit_map(n);
        let on = run_jx_with(&jx, &src, &[]);
        let off = run_jx_with(&jx, &src, &[("JX_SPP_OFF", "1")]);
        assert!(
            matches!(on.outcome, Outcome::Ok),
            "four_lit_map({}) with the bridge on: {}",
            n,
            on.describe()
        );
        assert!(
            matches!(off.outcome, Outcome::Ok),
            "four_lit_map({}) with the bridge off: {}",
            n,
            off.describe()
        );
        assert_eq!(
            on.out(),
            off.out(),
            "four_lit_map({}): bridge on and off disagree — one of them is wrong",
            n
        );
    }
}

/// Bug 3: the depth-2 nest at C=106, which exited 1 with
/// `runtime trap 1073741824 (a guard failed)` before the fix, with C=104 as
/// the control that always ran.
#[test]
fn litlimit_the_depth2_nest_above_11k_elements_per_array() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "nest2d(104)", &nest2d(104), "116975040");
    expect_out(&jx, "nest2d(106)", &nest2d(106), "126236460");
}

/// Small literals must be untouched: the boundary fix widens a numbering field
/// and changes nothing about how a literal is lowered, so every small-array
/// answer this suite can check cheaply still has to match node.
#[test]
fn litlimit_small_literals_are_unchanged() {
    let Some(jx) = binary() else { return };
    expect_out(&jx, "empty", "let a=[]; print(a.length);", "0");
    expect_out(&jx, "one", "let a=[7]; print(a[0]); print(a.length);", "7 1");
    expect_out(
        &jx,
        "ten_doubles",
        "let a=[1.5,2.5,3.5,4.5,5.5,6.5,7.5,8.5,9.5,10.5]; \
         let s=0.0; for(let i=0;i<10;i=i+1){s=s+a[i];} print(s);",
        "60",
    );
    expect_out(
        &jx,
        "int_literal_widened_by_a_store",
        "let a=[0,0,0,0]; for(let i=0;i<4;i=i+1){a[i]=i+0.5;} \
         let s=0.0; for(let i=0;i<4;i=i+1){s=s+a[i];} print(s);",
        "8",
    );
    expect_out(
        &jx,
        "nested_literal",
        "let a=[[1,2],[3,4]]; print(a[1][0]); print(a[0][1]);",
        "3 2",
    );
}

/// A 1000-double literal plus 100k `push`es either fits the heap (and then the
/// length is node's `101000`) or runs out of it (and then the trap is clean:
/// non-zero exit, a message, no SIGSEGV). Both are acceptable; a wild write is
/// not.
#[test]
fn litlimit_heap_exhaustion_stays_clean() {
    let Some(jx) = binary() else { return };
    let run = run_jx(&jx, &heap_exhaustion());
    match run.outcome {
        Outcome::Ok => assert_eq!(
            run.out(),
            "101000",
            "a completed run must print node's length"
        ),
        Outcome::Err(_) => assert!(
            !run.stderr.is_empty(),
            "a clean trap must say why it trapped"
        ),
        _ => panic!("heap exhaustion must not signal or hang, got {}", run.describe()),
    }
}

/// Every source this suite runs, gathered for the never-signals-or-hangs
/// sweep. The large ones are the point: a crash here is the bug, and it has to
/// be caught even when the expected value is not what is being asserted.
fn corpus() -> Vec<(&'static str, String)> {
    let mut v: Vec<(&'static str, String)> = vec![
        ("empty", "let a=[]; print(a.length);".to_string()),
        ("one", "let a=[7]; print(a[0]); print(a.length);".to_string()),
        ("heap", heap_exhaustion()),
    ];
    for n in [32766usize, 32767, 32768, 32769, 40000] {
        v.push(("one_int_literal", one_int_literal(n)));
    }
    for n in [8191usize, 10000] {
        v.push(("four_lit_map", four_lit_map(n)));
    }
    v.push(("k_lits_fold", k_lits_fold(4, 16383)));
    for c in [104usize, 106] {
        v.push(("nest2d", nest2d(c)));
    }
    v
}

#[test]
fn litlimit_never_signals_or_hangs() {
    let Some(jx) = binary() else { return };
    for (name, src) in corpus() {
        expect_no_crash(&jx, name, &src);
    }
}
