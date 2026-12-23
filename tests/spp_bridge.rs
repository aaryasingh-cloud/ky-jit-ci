//! Task 3 — the SPP bridge: what it certifies, what it refuses, and what the
//! fallback guarantee buys.
//!
//! The bridge turns a lowered JS loop into an `m0::ir::Loop`, runs UDDP's
//! decider in-process to produce certificates, and lets SPP's Layer 1
//! classify the result. Only a `Doall` classification whose lowered form the
//! emitter also accepts gets the threaded emission path; everything else is
//! emitted exactly as it always was.
//!
//! Five things are pinned here:
//!
//! 1. **Which shapes map, and which refuse** — one case per clause of the SPP
//!    freeze contract's accepted subset, and one per refusal.
//! 2. **The verdict pipeline end to end** — a `Doall` loop's parallel path
//!    agrees with the scalar path and with node; a `Sequential` loop stays
//!    scalar and the parallel helper is never called for it.
//! 3. **The fallback guarantee** — with the bridge off, a broad sample of
//!    programs the bridge *refuses* compiles to *byte-identical* machine code.
//!    A loop the bridge parallelizes is not in that sample and never was: its
//!    bridge-on bytes differ from its bridge-off ones by construction, and what
//!    is checkable instead is that both print the same thing and exit the same
//!    way. Depth-2 nests are the case that moved from the first set to the
//!    second, and both halves are pinned below.
//! 4. **The threaded path is correct** — the runtime helper's chunk split
//!    never changes an answer.
//! 5. **Depth-2 nests** — a certified-Doall two-level nest whose inner loop
//!    sweeps a whole row is planned as the flat 1-D map it is equivalent to,
//!    and the vectorizer takes it through the depth-1 path; every other
//!    certified-Doall nest parallelizes the *outer* IV and runs the inner loop
//!    scalar inside each outer iteration. A carried nest, an imperfect nest, a
//!    mixed-dimension access, a bilinear index and a third level all keep
//!    refusing.
//! 6. **Runtime-bounded maps over several bases** — a map whose trip count is
//!    not a compile-time constant keeps the same affine shape, and the plan
//!    carries a guard instead of a proof: one `InBounds` clause per base, at
//!    the strongest slack any access on that base uses, plus a `Disjoint`
//!    clause for every pair of bases that are merely *values* (two parameter
//!    slots may hold the same array). The clauses are checked at the call site
//!    and a failure transfers to the loop's own blocks, so a base that is too
//!    short, or two slots that alias, run the scalar code and still print
//!    node's answer. A constant length still resolves first and keeps the
//!    constant-bound path.
//!
//! The binary is located the way every other suite here does it, and every
//! case that needs it prints `SKIP` rather than failing when it is absent.
//! Scratch files carry a per-call counter in the name: `cargo test` runs a
//! binary's test functions as threads of one process, so the pid alone does
//! not separate them (AGENTS.md §12).
//!
//! The tests that touch `JX_SPP_OFF` — by flipping it, or by asking the bridge
//! a question in-process while another test might — hold one process-wide lock,
//! because the flag is read per compile and a concurrent test would otherwise
//! observe the other setting. `analyse` and `compile_bytes` take the lock
//! themselves, so a test that uses them must not also take it.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use jx_ir::frontend;
use jx_ir::lower::AstLowerer;
use jx_ir::region::Region;
use jx_ir::ssa::braun::Function;
use jx_ir::simd_available;

/// Parse a test program, tolerating a top-level `return` exactly as
/// `vm::source::parse_src` / `e2e::parse_program` do. The parser is strict (a
/// top-level `return` is an early SyntaxError in a Script; node rejects it
/// too), so a snippet carrying one is parsed inside a throwaway function and
/// the wrapper's body is spliced back to program level. Programs without a
/// top-level `return` parse verbatim, so this is byte-identical for them.
fn parse_prog(src: &str) -> Result<frontend::Program, String> {
    use frontend::Stmt;
    match frontend::parse(src) {
        Ok(p) => Ok(p),
        Err(e) if e.contains("Illegal return statement") => {
            let wrapped = format!("function __spp_bridge_wrapper__() {{ {} }}", src);
            let mut wp = frontend::parse(&wrapped)?;
            let Some(Stmt::Function(f)) = wp.body.pop() else {
                return Err("spp_bridge: wrapper function vanished".into());
            };
            wp.body = f.body;
            Ok(wp)
        }
        Err(e) => Err(e),
    }
}

/// Distinct scratch-file names, per call.
static SCRATCH: AtomicU64 = AtomicU64::new(0);

/// Wall-clock budget per program.
const TIMEOUT: Duration = Duration::from_secs(60);

/// Serializes the tests that flip `JX_SPP_OFF`: the flag is process-wide and
/// read per compile, so two of them must not overlap.
static BRIDGE_LOCK: Mutex<()> = Mutex::new(());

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
            Outcome::Hang => "HANG".to_string(),
        }
    }

    /// Did this run exit cleanly? The other half of "same answer" — a threaded
    /// path that trapped where the scalar one did not would still print the
    /// same bytes on the lines it managed before the trap.
    fn outcome_ok(&self) -> bool {
        matches!(self.outcome, Outcome::Ok)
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
    let dir = std::env::temp_dir().join("jx_sppbridge");
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join(format!(
        "sb_{}_{}.js",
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
    let run = spawn(jx, &path);
    let _ = std::fs::remove_file(&path);
    run
}

fn spawn(jx: &Path, path: &Path) -> Run {
    // `JX_SPP_OFF` is removed from the child's environment rather than merely
    // left unset: the flag is process-wide in *this* process too, and a test
    // that flips it for an in-process compile must not be able to hand it to a
    // subprocess that is meant to be running with the bridge on.
    let mut child = match Command::new(jx)
        .arg(path)
        .env_remove("JX_SPP_OFF")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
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
                std::thread::sleep(Duration::from_millis(5));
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

fn binary() -> Option<PathBuf> {
    let b = find_binary();
    if b.is_none() {
        println!("SKIP: jx binary not found");
    }
    b
}

// ---------------------------------------------------------------------------
// The bridge, in process
// ---------------------------------------------------------------------------

/// Lower `src` and hand the bridge every function it produced.
///
/// Takes `BRIDGE_LOCK`: `JX_SPP_OFF` is process-wide and read per compile, so a
/// concurrent `compile_bytes(_, true)` would otherwise flip the bridge off
/// underneath this and it would find no loops at all. Every test that asks the
/// bridge a question in-process goes through here, so the lock lives here
/// rather than in each of them.
fn analyse(src: &str) -> Vec<jx_ir::spp_bridge::AnalysedLoop> {
    let _serial = BRIDGE_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let program = frontend::parse(src).expect("parse");
    let mut region = Region::new();
    let lowered = AstLowerer::new(&mut region)
        .lower_program(&program)
        .expect("lower");
    let mut out = Vec::new();
    for f in &lowered.functions {
        out.extend(jx_ir::spp_bridge::analyse_function(f));
    }
    out
}

/// The one recognised loop of `src`, or a panic naming what the bridge saw.
fn one_loop(src: &str) -> jx_ir::spp_bridge::AnalysedLoop {
    let all = analyse(src);
    assert_eq!(
        all.len(),
        1,
        "expected exactly one recognised loop, got {} (JX_SPP_OFF={:?}): {:?}",
        all.len(),
        std::env::var_os("JX_SPP_OFF"),
        all.iter()
            .map(|a| format!("{:?} plan={}", a.verdict.kind, a.plan.is_some()))
            .collect::<Vec<_>>()
    );
    all.into_iter().next().unwrap()
}

/// The kinds of every recognised loop in `src`.
fn kinds(src: &str) -> Vec<String> {
    analyse(src)
        .iter()
        .map(|a| format!("{:?}", a.verdict.kind))
        .collect()
}

// ---------------------------------------------------------------------------
// 1. Which shapes map, and which refuse
// ---------------------------------------------------------------------------

/// A JS `for` loop maps when — and only when — it is in SPP's accepted affine
/// subset: one integer IV with a constant lower bound and a constant positive
/// step, a bound that is a constant or the length of a constant-length array,
/// and a body of array reads and writes with affine indices on
/// loop-invariant bases.
#[test]
fn bridge_maps_the_accepted_shapes() {
    // `b[i] = a[i]` — the plain copy.
    let a = one_loop("let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i]; } print(b[3]);");
    assert_eq!((a.shape.lo, a.shape.hi, a.shape.step), (0, 4, 1));
    assert_eq!(a.shape.accesses.len(), 2);
    assert_eq!(a.shape.accesses[0], "alloc0_1[1*i+0]");
    assert_eq!(a.shape.accesses[1], "alloc0_11[1*i+0]");

    // `b[i] = a[i+1]` — a constant part of the subscript folds into the
    // access's static byte offset, so the bridge has to add it back.
    let a = one_loop("let a=[1,2,3,4,5,6]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i+1]; } print(b[3]);");
    assert_eq!(a.shape.accesses[0], "alloc0_1[1*i+1]");

    // `b[i] = a[i*2]` — a stride.
    let a = one_loop("let a=[1,2,3,4,5,6,7,8]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i*2]; } print(b[3]);");
    assert_eq!(a.shape.accesses[0], "alloc0_1[2*i+0]");

    // `i <= 4` — an inclusive bound. The artifact IR keeps the comparison the
    // source spelled; the iteration space is its exclusive upper.
    let a = one_loop("let a=[1,2,3,4,5]; let b=[0,0,0,0,0]; for (let i=0;i<=4;i=i+1) { b[i]=a[i]; } print(b[4]);");
    assert_eq!((a.shape.lo, a.shape.hi, a.shape.step), (0, 5, 1));
    assert!(matches!(a.shape.bound_op, m0::ir::CmpOp::Le));

    // A bound held in a variable the constant folder can see through.
    let a = one_loop("let n=4; let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<n;i=i+1) { b[i]=a[i]; } print(b[3]);");
    assert_eq!(a.shape.hi, 4);

    // `a.length` where the length is itself a compile-time constant.
    let a = one_loop("let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<a.length;i=i+1) { b[i]=a[i]; } print(b[3]);");
    assert_eq!(a.shape.hi, 4);
}

/// Every shape outside the subset maps to nothing, and the backend emits the
/// scalar code it always did.
#[test]
fn bridge_refuses_everything_outside_the_subset() {
    // A carried dependence: SPP must say Sequential, not Doall.
    let a = one_loop("let a=[1,2,3,4,5]; for (let i=1;i<5;i=i+1) { a[i]=a[i-1]+1; } print(a[4]);");
    assert_eq!(format!("{:?}", a.verdict.kind), "Sequential");
    assert!(a.plan.is_none(), "a Sequential loop must not get a plan");

    // A reduction: no write, so the emitter refuses the body outright.
    let a = one_loop("let a=[1,2,3,4]; let s=0; for (let i=0;i<4;i=i+1) { s=s+a[i]; } print(s);");
    assert!(a.plan.is_none());

    // A constant-bound loop whose bases are parameters: a parameter's element
    // count is not a compile-time constant, so the in-bounds proof cannot be
    // made and the loop maps to nothing. (The runtime-bounded path below takes
    // this shape — it names the bases per slot and pays for the naming with
    // `Disjoint` clauses — but a *constant* bound has no guard to spend.)
    assert!(analyse("function f(a,b) { for (let i=0;i<4;i=i+1) { b[i]=a[i]; } return b[3]; } let a=[1,2,3,4]; let b=[0,0,0,0]; print(f(a,b));")
        .iter()
        .all(|a| a.plan.is_none()));

    // A call in the body.
    assert!(analyse("let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=g(a[i]); } print(b[3]); function g(x){return x*2;}")
        .iter()
        .all(|a| a.plan.is_none()));

    // A `print` in the body.
    assert!(analyse("let a=[1,2,3,4]; for (let i=0;i<4;i=i+1) { print(a[i]); }")
        .iter()
        .all(|a| a.plan.is_none()));

    // A `break` in the body.
    assert!(analyse("let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { if (a[i]==2) { break; } b[i]=a[i]; } print(b[3]);")
        .iter()
        .all(|a| a.plan.is_none()));

    // An array the loop grows: the growth arm rebinds the base, and a chunk
    // cannot reproduce that.
    assert!(analyse("let a=[]; for (let i=0;i<4;i=i+1) { a.push(i*2); } print(a[3]);")
        .iter()
        .all(|a| a.plan.is_none()));

    // A nest is no longer refused outright. The depth-1 recognizer still
    // refuses both levels (the inner IV is a value the outer loop carries, so
    // `b[i*2 + j]` is affine in two variables), but the depth-2 recognizer now
    // maps the whole nest — and a certified-Doall nest gets a real plan, so the
    // backend emits it as a threaded call. See the depth-2 tests below.
    let nested = analyse("let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<2;i=i+1) { for (let j=0;j<2;j=j+1) { b[i*2+j]=a[i*2+j]; } } print(b[3]);");
    assert_eq!(nested.len(), 1, "the nest is recognised as exactly one depth-2 loop");
    assert_eq!(nested[0].shape.depth, 2);
    assert_eq!(format!("{:?}", nested[0].verdict.kind), "Doall");
    assert!(
        nested[0].plan.is_some(),
        "a certified-Doall depth-2 nest gets a plan — the outer IV is chunked \\
         across the threads and each outer iteration runs the inner loop"
    );

    // A write whose index does not depend on the IV names the same location on
    // every iteration, and UDDP decides access *pairs* — an access is never
    // paired with itself, so nothing would notice.
    assert!(analyse("let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[0]=a[i]; } print(b[0]);")
        .iter()
        .all(|a| a.plan.is_none()));

    // A descending loop has a negative step, which `Loop::validate` refuses.
    assert!(analyse("let a=[1,2,3,4]; for (let i=3;i>=0;i=i-1) { a[i]=a[i]; } print(a[0]);").is_empty());
}

/// The obvious shapes never wake UDDP: a carried loop and a distinct-bases
/// copy are both decided by the pre-filter's local arithmetic (certs == 0,
/// basis `prefilter:…`), while a genuinely ambiguous shape still runs the
/// in-process decider (certs > 0, basis `uddp`) and SPP maps its certificates
/// to the same classification the fast path gives.
#[test]
fn the_prefilter_decides_the_obvious_shapes_and_uddp_the_rest() {
    let carried = one_loop("let a=[1,2,3,4,5]; for (let i=1;i<5;i=i+1) { a[i]=a[i-1]+1; } print(a[4]);");
    assert_eq!(format!("{:?}", carried.verdict.kind), "Sequential");
    assert_eq!(carried.verdict.certs, 0, "the odometer shape is decided locally");
    assert!(
        carried.verdict.basis.starts_with("prefilter:sequential:"),
        "basis: {}",
        carried.verdict.basis
    );

    let copy = one_loop("let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i]; } print(b[3]);");
    assert_eq!(format!("{:?}", copy.verdict.kind), "Doall");
    assert_eq!(copy.verdict.certs, 0, "distinct bases are independent by construction");
    assert!(
        copy.verdict.basis.starts_with("prefilter:doall:"),
        "basis: {}",
        copy.verdict.basis
    );
    // The catalog is SPP's own offer, filtered by its `kind_sound_for`: a
    // parallel kind appears only for a Doall classification.
    assert!(copy.verdict.offers_parallel());
    assert!(!carried.verdict.offers_parallel());

    // A shape the pre-filter cannot decide locally — same base, different IV
    // coefficients (`a[i]` against `a[2*i]`) — still wakes the decider, and
    // the decider still produces certificates.
    let ambiguous = one_loop(
        "let a=[0,1,2,3,4,5,6,7,8,9]; for (let i=0;i<5;i=i+1) { a[i]=a[2*i]+1; } print(a[4]);",
    );
    assert!(
        ambiguous.verdict.certs > 0,
        "the in-process decider produced no certificates for the ambiguous shape"
    );
    assert_eq!(ambiguous.verdict.basis, "uddp");
}

// ---------------------------------------------------------------------------
// 2. End to end: parallel, scalar, and node
// ---------------------------------------------------------------------------

/// The shim node needs to run the same source.
const NODE_SHIM: &str = "function print(x){console.log(x);}\n";

/// Run `src` under node, the ground truth every other suite here compares
/// against. `None` when node is not installed — an environment fact, not a
/// failure.
fn run_node(src: &str) -> Option<Run> {
    let dir = std::env::temp_dir().join("jx_sppbridge");
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join(format!(
        "sb_{}_{}.js",
        std::process::id(),
        SCRATCH.fetch_add(1, Ordering::Relaxed)
    ));
    if std::fs::write(&path, src).is_err() {
        return None;
    }
    let out = Command::new("node").arg(&path).output();
    let _ = std::fs::remove_file(&path);
    let out = match out {
        Ok(o) => o,
        Err(_) => return None,
    };
    Some(Run {
        outcome: if out.status.success() {
            Outcome::Ok
        } else {
            Outcome::Err(out.status.code().unwrap_or(-1))
        },
        stdout: String::from_utf8_lossy(&out.stdout).to_string(),
        stderr: String::from_utf8_lossy(&out.stderr).to_string(),
    })
}

/// Run `src` three ways — the threaded path, the scalar path, and node — and
/// require all three to agree.
fn agree(jx: &Path, name: &str, src: &str, want: &str) {
    let on = run_jx(jx, src);
    let off = run_jx_with(jx, src, &[("JX_SPP_OFF", "1")]);
    let node = run_node(&format!("{}{}", NODE_SHIM, src));

    for (label, run) in [("bridge on", &on), ("bridge off", &off)] {
        assert!(
            matches!(run.outcome, Outcome::Ok),
            "{}: {} did not exit 0: {}",
            name,
            label,
            run.describe()
        );
        assert_eq!(
            run.out(),
            want,
            "{}: {} printed the wrong thing for `{}`",
            name,
            label,
            src.replace('\n', " ")
        );
    }
    match node {
        Some(node) => assert_eq!(
            node.out(),
            want,
            "{}: node disagrees for `{}`",
            name,
            src.replace('\n', " ")
        ),
        None => eprintln!("{}: node not available, skipping the node comparison", name),
    }
}

fn run_jx_with(jx: &Path, src: &str, env: &[(&str, &str)]) -> Run {
    let dir = std::env::temp_dir().join("jx_sppbridge");
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join(format!(
        "sb_{}_{}.js",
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
    let mut cmd = Command::new(jx);
    cmd.arg(&path);
    for (k, v) in env {
        cmd.env(k, v);
    }
    let mut child = match cmd.stdout(Stdio::piped()).stderr(Stdio::piped()).spawn() {
        Ok(c) => c,
        Err(e) => {
            let _ = std::fs::remove_file(&path);
            return Run {
                outcome: Outcome::Err(-1),
                stdout: String::new(),
                stderr: format!("could not spawn jx: {}", e),
            };
        }
    };
    let start = Instant::now();
    loop {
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
                let _ = std::fs::remove_file(&path);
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
                    let _ = std::fs::remove_file(&path);
                    return Run {
                        outcome: Outcome::Hang,
                        stdout: String::new(),
                        stderr: String::new(),
                    };
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(e) => {
                let _ = std::fs::remove_file(&path);
                return Run {
                    outcome: Outcome::Err(-1),
                    stdout: String::new(),
                    stderr: format!("wait failed: {}", e),
                };
            }
        }
    }
}

/// A certified-Doall loop takes the threaded path and agrees with the scalar
/// path and with node.
#[test]
fn a_doall_loop_compiles_to_the_parallel_path_and_agrees() {
    let Some(jx) = binary() else { return };
    let _serial = BRIDGE_LOCK.lock().unwrap_or_else(|p| p.into_inner());

    // Array fill.
    agree(
        &jx,
        "fill",
        "let a=[1,2,3,4,5,6,7,8]; let b=[0,0,0,0,0,0,0,0]; for (let i=0;i<8;i=i+1) { b[i]=a[i]; } print(b[7]);",
        "8",
    );
    // Map with arithmetic on the read.
    agree(
        &jx,
        "map",
        "let a=[1,2,3,4,5,6,7,8]; let b=[0,0,0,0,0,0,0,0]; for (let i=0;i<8;i=i+1) { b[i]=a[i]*2+1; } print(b[7]);",
        "17",
    );
    // In place.
    agree(
        &jx,
        "self",
        "let a=[1,2,3,4,5,6,7,8]; for (let i=0;i<8;i=i+1) { a[i]=a[i]*2; } print(a[7]);",
        "16",
    );
    // A shifted read.
    agree(
        &jx,
        "offset",
        "let a=[1,2,3,4,5,6]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i+1]; } print(b[3]);",
        "5",
    );
    // A strided read.
    agree(
        &jx,
        "stride",
        "let a=[1,2,3,4,5,6,7,8]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i*2]; } print(b[3]);",
        "7",
    );
    // An inclusive bound.
    agree(
        &jx,
        "le",
        "let a=[1,2,3,4,5]; let b=[0,0,0,0,0]; for (let i=0;i<=4;i=i+1) { b[i]=a[i]; } print(b[4]);",
        "5",
    );
    // A bound read off `a.length`.
    agree(
        &jx,
        "lenbound",
        "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<a.length;i=i+1) { b[i]=a[i]; } print(b[3]);",
        "4",
    );
    // A body with a conditional in it.
    agree(
        &jx,
        "cond",
        "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { if (a[i]>2) { b[i]=a[i]; } else { b[i]=0; } } print(b[3]);",
        "4",
    );
    // Two arrays written in one body.
    agree(
        &jx,
        "twovars",
        "let a=[1,2,3,4]; let b=[0,0,0,0]; let c=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i]; c[i]=a[i]+b[i]; } print(c[3]);",
        "8",
    );
    // Floats.
    agree(
        &jx,
        "float",
        "let a=[1.5,2.5,3.5,4.5]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i]*2.0; } print(b[3]);",
        "9",
    );
    // A loop the bridge refuses still has to be right.
    agree(
        &jx,
        "carried",
        "let a=[1,2,3,4,5]; for (let i=1;i<5;i=i+1) { a[i]=a[i-1]+1; } print(a[4]);",
        "5",
    );
    agree(
        &jx,
        "reduce",
        "let a=[1,2,3,4]; let s=0; for (let i=0;i<4;i=i+1) { s=s+a[i]; } print(s);",
        "10",
    );
}

/// A `Sequential` loop stays scalar: the parallel helper is never called for
/// it. The helper's address is embedded as an absolute immediate in the
/// preheader's terminator, so its absence from the emitted bytes is the
/// assertion — and its presence is what the Doall case shows.
#[test]
fn a_sequential_loop_stays_scalar() {
    let Some(jx) = binary() else { return };

    // The verdict, in process.
    let a = one_loop("let a=[1,2,3,4,5]; for (let i=1;i<5;i=i+1) { a[i]=a[i-1]+1; } print(a[4]);");
    assert_eq!(format!("{:?}", a.verdict.kind), "Sequential");
    assert!(a.plan.is_none());

    // And the emitted code: with the bridge on, a Sequential program's
    // `<main>` must be byte-identical to the bridge-off build, which is the
    // same statement as "the helper is not called".
    let src = "let a=[1,2,3,4,5]; for (let i=1;i<5;i=i+1) { a[i]=a[i-1]+1; } print(a[4]);";
    let on = compile_bytes(src, false);
    let off = compile_bytes(src, true);
    assert_eq!(
        on, off,
        "a Sequential loop changed the emitted code — the parallel path must \\
         not be taken for it"
    );
}

/// Restores `JX_SPP_OFF` to what it was when this guard was built, on the way
/// out — including on the way out of a panic.
///
/// Without it, a compile that traps or asserts while the flag is flipped leaves
/// it flipped for the rest of the process, and every later test in the same
/// binary then sees a disabled bridge and finds no loops at all. That is a
/// harness failure wearing a compiler failure's clothes, and it is exactly what
/// the depth-2 tests' longer runtimes made visible.
struct BridgeFlagGuard {
    prev: Option<std::ffi::OsString>,
}

impl BridgeFlagGuard {
    fn set(bridge_off: bool) -> Self {
        let prev = std::env::var_os("JX_SPP_OFF");
        if bridge_off {
            std::env::set_var("JX_SPP_OFF", "1");
        } else {
            std::env::remove_var("JX_SPP_OFF");
        }
        BridgeFlagGuard { prev }
    }
}

impl Drop for BridgeFlagGuard {
    fn drop(&mut self) {
        match &self.prev {
            Some(v) => std::env::set_var("JX_SPP_OFF", v),
            None => std::env::remove_var("JX_SPP_OFF"),
        }
    }
}

/// Compile `src` in process and return the emitted bytes of every function,
/// in the order the lowerer produced them.
///
/// Done in process rather than through the driver's `JX_DUMP_BYTES` hook so the
/// comparison is of exactly what the backend produced, with nothing else in the
/// pipeline able to move.
fn compile_bytes(src: &str, bridge_off: bool) -> Vec<(String, Vec<u8>)> {
    compile_bytes_with(src, bridge_off, &[])
}

/// `compile_bytes`, with extra environment variables set for the compile.
///
/// The one that matters here is `JX_SPP_MIN_TRIP`: the backend's workload gate
/// keeps a loop whose iteration space is shorter than the threshold inline,
/// because an out-of-line body costs more than a short loop saves. A nest with
/// two outer iterations is far below the default 1024, so a probe that wants to
/// see the threaded path at all has to lower the threshold — and lowering it
/// explicitly, rather than picking a nest big enough to clear it, is what keeps
/// the probe about the *path* rather than about a tuning constant that moves.
fn compile_bytes_with(
    src: &str,
    bridge_off: bool,
    extra: &[(&str, &str)],
) -> Vec<(String, Vec<u8>)> {
    let _serial = BRIDGE_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let program = frontend::parse(src).expect("parse");
    let mut region = Region::new();
    let lowered = AstLowerer::new(&mut region)
        .lower_program(&program)
        .expect("lower");
    let _flag = BridgeFlagGuard::set(bridge_off);
    let saved: Vec<(String, Option<std::ffi::OsString>)> = extra
        .iter()
        .map(|(k, v)| {
            let prev = std::env::var_os(k);
            std::env::set_var(k, v);
            ((*k).to_string(), prev)
        })
        .collect();
    let mut out: Vec<(String, Vec<u8>)> = Vec::new();
    for f in &lowered.functions {
        let code = jx_ir::backend::x86_64::X86Codegen::new(&mut region, f).compile();
        out.push((f.name.clone(), code.code.clone()));
    }
    for (k, prev) in saved {
        match prev {
            Some(v) => std::env::set_var(&k, v),
            None => std::env::remove_var(&k),
        }
    }
    out
}

// ---------------------------------------------------------------------------
// 3. The fallback guarantee
// ---------------------------------------------------------------------------

/// A broad sample of existing programs compiles to byte-identical machine code
/// with the bridge on and with it off. These are programs the bridge does not
/// touch — which is the point: turning the engine on must not move a single
/// byte of code the engine has nothing to say about.
///
/// A certified-Doall loop is *not* in this set, and never was: a depth-1
/// `Doall` has always had a plan, so its bridge-on bytes have always differed
/// from its bridge-off ones. What is new is that a depth-2 `Doall` nest joins
/// it — the `nested-loops` sample that used to sit here moved out, and its
/// output equality is pinned by `the_fallback_guarantee_holds_for_output_too`
/// and by `a_depth2_doall_nest_agrees_with_node_and_with_the_bridge_off`. The
/// refusals — a carried nest, an imperfect nest, a mixed-dimension access, a
/// bilinear index, a third level — keep their byte identity, which is what
/// `a_depth2_carried_nest_keeps_its_byte_identity` pins directly.
#[test]
fn the_fallback_guarantee_is_byte_identical() {
    let Some(jx) = binary() else { return };

    let samples: &[(&str, &str)] = &[
        (
            "fib",
            "function fib(n) { if (n < 2) { return n; } return fib(n-1) + fib(n-2); } print(fib(20));",
        ),
        (
            "mandel-ish",
            "let x = 0; let y = 0; let n = 0; while (n < 200) { x = x + 1; if (x > 100) { x = 0; y = y + 1; } n = n + 1; } print(y);",
        ),
        (
            "string-build",
            "let s = 0; for (let i = 0; i < 50; i = i + 1) { s = s + i; } print(s);",
        ),
        (
            "object-fields",
            "let o = {a: 1, b: 2}; let t = 0; for (let i = 0; i < 10; i = i + 1) { t = t + o.a + o.b; } print(t);",
        ),
        (
            "array-of-objects",
            "let a = [{v: 1}, {v: 2}, {v: 3}]; let s = 0; for (const o of a) { s = s + o.v; } print(s);",
        ),
        (
            "carried-loop",
            "let a = [1,2,3,4,5]; for (let i = 1; i < 5; i = i + 1) { a[i] = a[i-1] + 1; } print(a[4]);",
        ),
        (
            "reduction",
            "let a = [1,2,3,4,5,6,7,8]; let s = 0; for (let i = 0; i < 8; i = i + 1) { s = s + a[i]; } print(s);",
        ),
        // Not `nested-loops`: a certified-Doall depth-2 nest now gets a real
        // threaded plan, so its bridge-on bytes legitimately differ from its
        // bridge-off ones. That is the win, not a regression — the byte-identity
        // guarantee is for what the bridge *refuses*, and a Doall nest is no
        // longer refused. Its output equality is pinned by
        // `the_fallback_guarantee_holds_for_output_too` and by
        // `a_depth2_doall_nest_agrees_with_node_and_with_the_bridge_off`.
        (
            "param-array",
            "function f(a, b) { for (let i = 0; i < 4; i = i + 1) { b[i] = a[i]; } return b[3]; } let a = [1,2,3,4]; let b = [0,0,0,0]; print(f(a, b));",
        ),
        (
            "while-and-break",
            "let a = [1,2,3,4]; let b = [0,0,0,0]; for (let i = 0; i < 4; i = i + 1) { if (a[i] == 2) { break; } b[i] = a[i]; } print(b[3]);",
        ),
    ];

    for (name, src) in samples {
        let on = compile_bytes(src, false);
        let off = compile_bytes(src, true);
        assert_eq!(
            on.len(),
            off.len(),
            "{}: the bridge changed how many functions were compiled",
            name
        );
        for ((n1, b1), (n2, b2)) in on.iter().zip(off.iter()) {
            assert_eq!(n1, n2, "{}: function names differ", name);
            assert_eq!(
                b1.len(),
                b2.len(),
                "{}: `{}` is {} bytes with the bridge on and {} with it off",
                name,
                n1,
                b1.len(),
                b2.len()
            );
            assert!(
                b1 == b2,
                "{}: `{}` is not byte-identical with the bridge on vs off",
                name,
                n1
            );
        }
    }
}

/// The same sample must also *run* to the same answer either way — a weaker
/// but unconditional statement, true even for a program the bridge does
/// parallelize. This is the guarantee a depth-2 Doall nest now falls under:
/// its bytes differ (the threaded call replaced the loop), so output equality
/// plus the exit code is what remains checkable, and it is checked here.
#[test]
fn the_fallback_guarantee_holds_for_output_too() {
    let Some(jx) = binary() else { return };
    let _serial = BRIDGE_LOCK.lock().unwrap_or_else(|p| p.into_inner());

    let samples: &[&str] = &[
        "function fib(n) { if (n < 2) { return n; } return fib(n-1) + fib(n-2); } print(fib(18));",
        "let a = [1,2,3,4,5,6,7,8]; let b = [0,0,0,0,0,0,0,0]; for (let i=0;i<8;i=i+1) { b[i]=a[i]*2+1; } let s = 0; for (let i=0;i<8;i=i+1) { s = s + b[i]; } print(s);",
        "let a = [1,2,3,4,5]; for (let i=1;i<5;i=i+1) { a[i]=a[i-1]+1; } print(a[4]);",
        "let a = [1,2,3,4]; let s = 0; for (let i=0;i<4;i=i+1) { s=s+a[i]; } print(s);",
        "let a = [1,2,3,4]; let b = [0,0,0,0]; for (let i=0;i<2;i=i+1) { for (let j=0;j<2;j=j+1) { b[i*2+j]=a[i*2+j]; } } print(b[3]);",
        "let o = {a: 1, b: 2}; let t = 0; for (let i = 0; i < 10; i = i + 1) { t = t + o.a + o.b; } print(t);",
        "let a = [{v: 1}, {v: 2}, {v: 3}]; let s = 0; for (const o of a) { s = s + o.v; } print(s);",
    ];

    for src in samples {
        let on = run_jx(&jx, src);
        let off = run_jx_with(&jx, src, &[("JX_SPP_OFF", "1")]);
        assert!(
            matches!(on.outcome, Outcome::Ok),
            "bridge on did not exit 0 for `{}`: {}",
            src.replace('\n', " "),
            on.describe()
        );
        assert_eq!(
            on.out(),
            off.out(),
            "the bridge changed the answer for `{}`",
            src.replace('\n', " ")
        );
        // And the exit code, which is the other half of "same answer": a
        // threaded path that trapped where the scalar one did not would still
        // print the same bytes on the lines it managed before the trap.
        assert_eq!(
            on.outcome_ok(),
            off.outcome_ok(),
            "the bridge changed the exit status for `{}`",
            src.replace('\n', " ")
        );
    }
}

// ---------------------------------------------------------------------------
// 4. The threaded path is correct
// ---------------------------------------------------------------------------

/// The runtime helper's chunk split is exhaustive and disjoint — checked
/// exhaustively rather than sampled, because that is the property the threaded
/// path's correctness rests on.
#[test]
fn the_chunk_split_is_exhaustive_and_disjoint() {
    for &step in &[1i64, 2, 3, 7] {
        for &lo in &[0i64, 1, 5] {
            for &hi in &[0i64, 1, 2, 5, 9, 17, 64, 100] {
                for &threads in &[1i64, 2, 3, 8, 64] {
                    let chunks = jx_ir::backend::x86_64::parallel_chunk_plan(lo, hi, step, threads);
                    // Disjoint, contiguous, and in order.
                    let mut cursor = lo;
                    for &(a, b) in &chunks {
                        assert!(a == cursor, "gap or overlap at {:?}", (lo, hi, step, threads));
                        assert!(b > a, "empty chunk at {:?}", (lo, hi, step, threads));
                        cursor = b;
                    }
                    // Exhaustive: the union is exactly the iteration space.
                    let trips = if hi > lo { (hi - lo + step - 1) / step } else { 0 };
                    assert_eq!(
                        (cursor - lo) / step,
                        trips,
                        "the split dropped or repeated iterations at {:?}",
                        (lo, hi, step, threads)
                    );
                    // At most one chunk per thread, and never more chunks than
                    // there are iterations.
                    assert!(chunks.len() as i64 <= threads.max(1));
                    assert!(chunks.len() as i64 <= trips.max(1) || trips == 0);
                }
            }
        }
    }
}

/// The threaded path is faster once there is enough work to pay for the
/// spawns. Reported, never asserted: this machine is shared, so a wall-clock
/// ratio measures the host as much as the split. Run with `--nocapture`.
#[test]
fn the_threaded_path_is_faster_once_there_is_work() {
    extern "sysv64" fn burn(chunk_lo: i64, chunk_hi: i64, param: *const u8) -> i64 {
        let scale = unsafe { *(param as *const i64) };
        let mut acc = 0i64;
        for i in chunk_lo..chunk_hi {
            let mut x = i.wrapping_mul(scale).wrapping_add(1);
            for _ in 0..200 {
                x = x.wrapping_mul(3).wrapping_add(1);
            }
            acc = acc.wrapping_add(x);
        }
        acc
    }
    let scale: i64 = 7;
    let param = &scale as *const i64 as *const u8;
    let threads = std::thread::available_parallelism()
        .map(|n| n.get() as i64)
        .unwrap_or(1);
    let load = std::fs::read_to_string("/proc/loadavg").unwrap_or_default();
    eprintln!("load average: {}", load.trim());
    eprintln!("available_parallelism: {}", threads);
    for &trips in &[1_000i64, 100_000, 1_000_000] {
        let t0 = std::time::Instant::now();
        let r1 = jx_ir::backend::x86_64::jxrt_parallel_for(
            burn as *const u8,
            0,
            trips,
            1,
            param,
            1,
        );
        let ms1 = t0.elapsed().as_secs_f64() * 1000.0;
        let t0 = std::time::Instant::now();
        let r8 = jx_ir::backend::x86_64::jxrt_parallel_for(
            burn as *const u8,
            0,
            trips,
            1,
            param,
            threads,
        );
        let ms8 = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "trips={:<9} 1 thread {:>8.3} ms   {} threads {:>8.3} ms   {:>5.2}x",
            trips,
            ms1,
            threads,
            ms8,
            if ms8 > 0.0 { ms1 / ms8 } else { 0.0 }
        );
        assert_eq!(r1, r8, "the split changed the answer at trips={}", trips);
    }
}

/// The bridge is disabled by `JX_SPP_OFF`, and that is the whole of the
/// fallback guarantee's testability.
///
/// This test flips the flag in-process, so it takes `BRIDGE_LOCK` like every
/// other test that does: the flag is process-wide and read per compile, and a
/// concurrent test would otherwise observe the "off" setting and find no loops
/// at all. It did not used to take the lock, and it passed by timing; the
/// depth-2 tests below made the window wide enough to lose that race.
#[test]
fn the_bridge_disable_flag_is_honoured() {
    let _serial = BRIDGE_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    assert!(jx_ir::spp_bridge::bridge_enabled() || std::env::var_os("JX_SPP_OFF").is_some());
    let program = frontend::parse(
        "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i]; } print(b[3]);",
    )
    .expect("parse");
    let mut region = Region::new();
    let lowered = AstLowerer::new(&mut region)
        .lower_program(&program)
        .expect("lower");
    let f: &Function = &lowered.functions[0];

    let with = jx_ir::spp_bridge::analyse_function(f);
    let _flag = BridgeFlagGuard::set(true);
    let without = jx_ir::spp_bridge::analyse_function(f);

    assert_eq!(without.len(), 0, "JX_SPP_OFF did not disable the bridge");
    assert_eq!(with.len(), 1, "the bridge found no loop with the flag clear");
    assert!(with[0].plan.is_some(), "the copy loop got no plan");
}

// ---------------------------------------------------------------------------
// 5. Depth-2 nests
// ---------------------------------------------------------------------------
//
// A simple two-level nest — `for (i) for (j) { a[i*N+j] = …; }` — where both
// levels are affine and every access is a 2-D element map. The verdict flows
// through the same pipeline (m0 decide → SPP → LoopKind), and a certified-Doall
// nest gets a real threaded plan: the *outer* IV is chunked across the threads
// and each outer-iteration invocation of the out-of-line body runs the full
// inner loop scalar. That is sound because the verdict is over the whole 2-D
// iteration space — no `(i1, j1)` depends on any `(i2, j2)`, so splitting on
// `i` alone changes nothing but the order.
//
// A Sequential nest, an imperfect nest, a mixed-dimension access, a bilinear
// index and a third level all keep refusing, and they keep their byte identity
// with the bridge off.

/// A 2-D Doall map certifies: UDDP finds no dependence, SPP says `Doall`, and
/// the verdict reaches the plumbing as a depth-2 plan that parallelises the
/// outer IV.
#[test]
fn a_depth2_doall_map_certifies() {
    // `a[i*2+j] = b[i*2+j] + c[i*2+j]` — three distinct bases, one 2-D map each.
    let src = "let a=[0,0,0,0]; let b=[1,2,3,4]; let c=[10,20,30,40]; \
               for (let i=0;i<2;i=i+1) { for (let j=0;j<2;j=j+1) { a[i*2+j]=b[i*2+j]+c[i*2+j]; } } \
               print(a[3]);";
    let a = one_loop(src);
    assert_eq!(a.shape.depth, 2, "the nest is recognised at depth 2");
    assert_eq!(format!("{:?}", a.verdict.kind), "Doall");
    // Three distinct `AllocArray` bases with identical per-base forms: the
    // pre-filter proves iteration-disjointness locally and never wakes the
    // decider (certs == 0, basis prefilter:doall).
    assert_eq!(a.verdict.certs, 0, "distinct bases are independent by construction");
    assert!(
        a.verdict.basis.starts_with("prefilter:doall:"),
        "basis: {}",
        a.verdict.basis
    );
    // The outer IV is what `lo`/`hi`/`step` report; the inner is in the accesses.
    assert_eq!((a.shape.lo, a.shape.hi, a.shape.step), (0, 2, 1));
    assert_eq!(a.shape.accesses.len(), 3, "one access per element map");
    for acc in &a.shape.accesses {
        assert!(
            acc.contains("*i+") && acc.contains("*j"),
            "`{}` is not a 2-D element map",
            acc
        );
    }
    // And the plan: a nest that sweeps whole rows is planned as the flat 1-D
    // map it is equivalent to, so the plan's own iteration space is the
    // *flattened* one — the whole nest's work, which is what the runtime
    // helper is handed and what the workload gate reads.
    let plan = a
        .plan
        .as_ref()
        .expect("a certified-Doall depth-2 nest gets a plan");
    assert_eq!(plan.depth, 2, "the plan says it is a depth-2 plan");
    let flat = plan
        .flat
        .as_ref()
        .expect("a whole-row nest is flattened");
    assert_eq!((plan.lo, plan.hi, plan.step), (0, 4, 1), "the flattened space");
    assert_eq!(plan.bound_value, 2, "the outer comparison names 2");
    assert_eq!(plan.iv_slot, 0, "the outer IV is the outer header's slot 0");
    // The flat body's header is the nest's inner header, and its parameter
    // block's slots line up with the original outer header's.
    assert_eq!(flat.iv_slot, 0, "the inner IV is the flat header's slot 0");
    assert_eq!(
        flat.invariant_slots,
        vec![1, 2, 3, 4],
        "every non-IV slot of the flat header, in slot order"
    );
    assert_eq!(
        flat.orig_slots,
        vec![0, 1, 2, 3],
        "the outer header's slot each one is read from"
    );
    // The inner loop is described, not chunked: its own bounds are the
    // constants the source spelled, and one outer iteration runs all of them.
    let inner = plan
        .inner
        .as_ref()
        .expect("a depth-2 plan carries the inner loop's descriptor");
    assert_eq!((inner.lo, inner.hi, inner.step), (0, 2, 1), "the inner IV's space");
    assert_eq!(inner.bound_value, 2);
    assert_eq!(inner.iv_slot, 0, "the inner IV is the inner header's slot 0");
    // Every inner block is one of the plan's blocks: the body is the outer
    // loop, and the inner loop is what one outer iteration runs.
    for b in &inner.loop_blocks {
        assert!(
            plan.loop_blocks.contains(b),
            "inner block {:?} is not part of the plan's loop blocks",
            b
        );
    }
    // The plan's blocks are the whole nest, outer-only blocks included — that
    // is what makes the out-of-line body the outer loop.
    assert!(
        plan.loop_blocks.len() > inner.loop_blocks.len(),
        "the plan must carry more than the inner loop: the outer update and \\
         the outer-only blocks are part of the body"
    );
}

/// A 2-D carried dependence — `a[i*N+j] = a[i*N+j-N] + 1`, i.e. `a[i][j]`
/// reads `a[i-1][j]` — classifies `Sequential` and stays scalar.
#[test]
fn a_depth2_carried_nest_classifies_sequential_and_stays_scalar() {
    let src = "let a=[0,0,0,0,0,0]; \
               for (let i=1;i<3;i=i+1) { for (let j=0;j<2;j=j+1) { a[i*2+j]=a[i*2+j-2]+1; } } \
               print(a[5]);";
    let a = one_loop(src);
    assert_eq!(a.shape.depth, 2);
    assert!(a.verdict.certs > 0, "the carried pair produced no certificates");
    assert_eq!(format!("{:?}", a.verdict.kind), "Sequential");
    assert!(a.plan.is_none(), "a Sequential nest must not get a plan");
    assert!(
        !a.verdict.offers_parallel(),
        "a Sequential nest offers no parallel kind"
    );
    // Both accesses are on the same base (the self-dependence), each a 2-D map.
    assert_eq!(a.shape.accesses.len(), 2);
}

/// Everything outside the two-level affine subset maps to nothing: an
/// imperfect nest (code in the outer body), a mixed-dimension access (a 1-D
/// write beside a 2-D read), and a non-affine (bilinear) index all refuse.
#[test]
fn depth2_refuses_imperfect_mixed_and_non_affine_nests() {
    // An imperfect nest: the outer body reads `a[i]` before the inner loop.
    assert!(
        analyse(
            "let a=[1,2,3,4]; let b=[0,0,0,0]; let c=[5,6,7,8]; let s=0; \
             for (let i=0;i<2;i=i+1) { s=s+a[i]; for (let j=0;j<2;j=j+1) { b[i*2+j]=c[i*2+j]; } } \
             print(s); print(b[3]);"
        )
        .is_empty(),
        "an imperfect nest must map to nothing"
    );

    // A mixed-dimension access: the write `a[i]` is 1-D beside the 2-D read.
    assert!(
        analyse(
            "let a=[0,0]; let b=[1,2,3,4]; \
             for (let i=0;i<2;i=i+1) { for (let j=0;j<2;j=j+1) { a[i]=b[i*2+j]; } } \
             print(a[1]);"
        )
        .is_empty(),
        "a mixed-dimension access must map to nothing"
    );

    // A non-affine index: `b[i*j]` is bilinear in the two IVs.
    assert!(
        analyse(
            "let a=[0,0,0,0]; let b=[1,2,3,4,5,6,7,8,9]; \
             for (let i=0;i<2;i=i+1) { for (let j=0;j<2;j=j+1) { a[i*2+j]=b[i*j]; } } \
             print(a[3]);"
        )
        .is_empty(),
        "a bilinear index must map to nothing"
    );

    // A three-level nest is outside the two-level subset.
    assert!(
        analyse(
            "let a=[0,0,0,0,0,0,0,0]; \
             for (let i=0;i<2;i=i+1) { for (let j=0;j<2;j=j+1) { for (let k=0;k<2;k=k+1) { a[i*4+j*2+k]=1; } } } \
             print(a[7]);"
        )
        .is_empty(),
        "a three-level nest must map to nothing"
    );
}

/// The fallback guarantee for a depth-2 nest.
///
/// This used to be a byte-identity check, on the grounds that a depth-2
/// verdict carried no plan and the backend emitted exactly the scalar code it
/// always did. That is no longer true: a certified-Doall nest gets a real
/// threaded plan, and when the backend consumes it the loop's blocks are gone
/// and a call to `jxrt_parallel_for` stands in for them. What is checkable
/// either way — and what the freeze contract actually promises for a loop the
/// engine parallelizes — is the *output* guarantee: the threaded path and the
/// scalar path print the same thing and exit the same way.
///
/// The bytes are deliberately *not* asserted here. Two independent things
/// decide them, and neither is this test's subject: the plan exists (pinned by
/// `a_depth2_doall_map_certifies`), and the backend's workload gate
/// (`JX_SPP_MIN_TRIP`, default 1024 outer trips) decides whether a plan that
/// clears the bridge is worth an out-of-line body — a two-iteration nest is
/// not, so at this size the bytes stay identical. Whether the path is taken at
/// all is `the_depth2_threaded_path_is_actually_taken`'s question, asked with
/// the gate lowered so the answer does not depend on a tuning constant.
#[test]
fn a_depth2_doall_nest_agrees_with_node_and_with_the_bridge_off() {
    let Some(jx) = binary() else { return };

    let src = "let a=[0,0,0,0]; let b=[1,2,3,4]; let c=[10,20,30,40]; \
               for (let i=0;i<2;i=i+1) { for (let j=0;j<2;j=j+1) { a[i*2+j]=b[i*2+j]+c[i*2+j]; } } \
               print(a[3]);";

    // Sanity: the bridge really does recognise it as a depth-2 Doall, and it
    // really does get a plan.
    let analysed = analyse(src);
    assert_eq!(analysed.len(), 1, "expected one recognised nest");
    assert_eq!(analysed[0].shape.depth, 2);
    assert_eq!(format!("{:?}", analysed[0].verdict.kind), "Doall");
    assert!(
        analysed[0].plan.is_some(),
        "a certified-Doall depth-2 nest gets a plan"
    );

    let threaded = run_jx(&jx, src);
    let scalar = run_jx_with(&jx, src, &[("JX_SPP_OFF", "1")]);
    for (label, run) in [("bridge on", &threaded), ("bridge off", &scalar)] {
        assert!(
            matches!(run.outcome, Outcome::Ok),
            "{} did not exit 0: {}",
            label,
            run.describe()
        );
        assert_eq!(run.out(), "44", "{} printed the wrong thing", label);
        assert!(run.outcome_ok(), "{} did not exit cleanly", label);
    }
    match run_node(&format!("{}{}", NODE_SHIM, src)) {
        Some(node) => {
            assert!(matches!(node.outcome, Outcome::Ok), "node failed: {}", node.describe());
            assert_eq!(node.out(), "44", "node disagrees");
        }
        None => eprintln!("node not available, skipping the node comparison"),
    }
}

/// A depth-2 carried nest keeps the byte-identity guarantee: it classifies
/// `Sequential`, gets no plan, and the backend emits exactly the scalar code it
/// always did.
#[test]
fn a_depth2_carried_nest_keeps_its_byte_identity() {
    let Some(jx) = binary() else { return };

    let src = "let a=[0,0,0,0,0,0]; \
               for (let i=1;i<3;i=i+1) { for (let j=0;j<2;j=j+1) { a[i*2+j]=a[i*2+j-2]+1; } } \
               print(a[5]);";

    // The verdict, in process: Sequential, no plan, no parallel kind offered.
    let analysed = analyse(src);
    assert_eq!(analysed.len(), 1, "expected one recognised nest");
    assert_eq!(analysed[0].shape.depth, 2);
    assert_eq!(format!("{:?}", analysed[0].verdict.kind), "Sequential");
    assert!(analysed[0].plan.is_none(), "a Sequential nest must not get a plan");
    assert!(
        !analysed[0].verdict.offers_parallel(),
        "a Sequential nest offers no parallel kind"
    );

    // And the emitted code: with the bridge on, this program's `<main>` must be
    // byte-identical to the bridge-off build, which is the same statement as
    // "the helper is not called".
    let on = compile_bytes(src, false);
    let off = compile_bytes(src, true);
    assert_eq!(on.len(), off.len(), "the bridge changed how many functions compiled");
    for ((n1, b1), (n2, b2)) in on.iter().zip(off.iter()) {
        assert_eq!(n1, n2, "function names differ");
        assert_eq!(b1.len(), b2.len(), "`{}` changed size with the bridge on vs off", n1);
        assert!(
            b1 == b2,
            "`{}` is not byte-identical with the bridge on vs off — a Sequential \\
             nest must degrade to scalar",
            n1
        );
    }
}

/// A depth-2 Doall nest and a depth-2 carried nest both run to node's answer,
/// with the bridge on and with it off.
#[test]
fn depth2_nests_agree_with_the_scalar_path_and_node() {
    let Some(jx) = binary() else { return };

    agree(
        &jx,
        "depth2-doall",
        "let a=[0,0,0,0]; let b=[1,2,3,4]; let c=[10,20,30,40]; \
         for (let i=0;i<2;i=i+1) { for (let j=0;j<2;j=j+1) { a[i*2+j]=b[i*2+j]+c[i*2+j]; } } \
         print(a[3]);",
        "44",
    );
    agree(
        &jx,
        "depth2-carried",
        "let a=[0,0,0,0,0,0]; \
         for (let i=1;i<3;i=i+1) { for (let j=0;j<2;j=j+1) { a[i*2+j]=a[i*2+j-2]+1; } } \
         print(a[5]);",
        "2",
    );
}

// ---------------------------------------------------------------------------
// 6. Depth-2 nests at scale, and the threaded path itself
// ---------------------------------------------------------------------------

/// The shape of the large depth-2 nest below: an outer width and an inner one.
///
/// The task this feature landed under asked for 512×512 — arrays of 262144
/// elements. **This host cannot build an array that large, and the limit is not
/// the bridge.** Two independent pre-existing ceilings sit in the way, both
/// measured with the bridge *off* so neither is this feature's doing:
///
/// * `push`-growth reallocates on every append and leaks the old array on the
///   16 MiB bump heap, so it traps somewhere between 2000 and 4000 elements.
/// * An array *literal* of more than about 12000 elements either segfaults the
///   backend or silently corrupts the array (`a.length` reads 378 for a
///   12288-element literal) — a large-data-pool bug that predates this work.
///   A 512×512 program's source is 4 MB and its entry block holds 786432
///   stores; it does not finish compiling in four minutes, with the bridge off
///   exactly as with it on.
///
/// A depth-2 Doall nest needs one element per `(i, j)` pair — the index map has
/// to be injective or two iterations would write one location and UDDP would
/// call it carried — so a square nest's width is the square root of the literal
/// ceiling: about 110. And a *square* nest that wide has only 110 outer trips,
/// which the backend's workload gate (`JX_SPP_MIN_TRIP`, default 1024) keeps
/// inline, so it would not demonstrate the threaded path even if it built.
///
/// So the nest below is deliberately skewed the other way: a long outer
/// dimension and a short inner one, which is the shape that actually exercises
/// what this feature does — the outer IV is the one the threads split, so it is
/// the one that has to be long. `OUTER × INNER` is 2048 × 4: 8192 elements,
/// comfortably inside the literal ceiling, and 2048 outer trips, comfortably
/// over the workload gate.
const DEPTH2_OUTER: usize = 2048;
const DEPTH2_INNER: usize = 4;

/// Build the large depth-2 Doall nest: `a[i*INNER+j] = b[i*INNER+j] +
/// c[i*INNER+j]` over an `OUTER × INNER` iteration space, followed by a
/// checksum reduction.
///
/// The trailing reduction is deliberate. It is the shape a real program has —
/// a kernel followed by the loop that folds its result — and it is also the
/// shape that used to make the depth-2 recognizer refuse the nest outright: a
/// loop *after* the nest is still dominated by the outer header, so it counted
/// as a second "direct" inner loop and `direct.len() != 1` refused everything.
/// The recognizer now requires a candidate to sit inside the outer loop's own
/// region, which is what containment actually means.
fn depth2_at_scale(outer: usize, inner: usize) -> String {
    let n = outer * inner;
    let mut src = String::with_capacity(n * 24);
    src.push_str(&format!("let a=[{}];\n", vec!["0"; n].join(",")));
    src.push_str(&format!(
        "let b=[{}];\n",
        (0..n).map(|i| (i + 1).to_string()).collect::<Vec<_>>().join(",")
    ));
    src.push_str(&format!(
        "let c=[{}];\n",
        (0..n).map(|i| ((i + 1) * 2).to_string()).collect::<Vec<_>>().join(",")
    ));
    src.push_str(&format!(
        "for (let i=0;i<{outer};i=i+1) {{ for (let j=0;j<{inner};j=j+1) {{ a[i*{inner}+j]=b[i*{inner}+j]+c[i*{inner}+j]; }} }}\n"
    ));
    src.push_str(&format!(
        "let s=0; for (let k=0;k<{n};k=k+1) {{ s=s+a[k]; }} print(s);\n"
    ));
    src
}

/// The node-side answer for [`depth2_at_scale`], computed here rather than
/// pinned as a literal so the constant cannot drift from the generator.
fn depth2_at_scale_answer(outer: usize, inner: usize) -> String {
    let n = (outer * inner) as u128;
    // `a[k] = (k+1) + 2(k+1) = 3(k+1)`, so the checksum is `3 * n * (n+1) / 2`.
    (3 * n * (n + 1) / 2).to_string()
}

/// A depth-2 Doall nest at scale agrees with node's answer *and* with the
/// bridge-off build, and the threaded path really is the one that runs.
#[test]
fn a_depth2_doall_nest_at_scale_agrees_with_node_and_the_scalar_path() {
    let Some(jx) = binary() else { return };

    let src = depth2_at_scale(DEPTH2_OUTER, DEPTH2_INNER);
    let want = depth2_at_scale_answer(DEPTH2_OUTER, DEPTH2_INNER);

    // The bridge really does certify this nest and really does plan it. This
    // nest sweeps whole rows, so the plan is the *flattened* one: its
    // iteration space is the whole nest's work (2048 x 4 = 8192 elements),
    // which is what the runtime helper splits and what the vector loop runs
    // over. The inner descriptor still names the inner loop as the source
    // spelled it.
    let analysed = analyse(&src);
    let nests: Vec<_> = analysed.iter().filter(|a| a.shape.depth == 2).collect();
    assert_eq!(nests.len(), 1, "expected exactly one recognised depth-2 nest");
    assert_eq!(format!("{:?}", nests[0].verdict.kind), "Doall");
    assert!(nests[0].plan.is_some(), "the nest got no plan");
    let plan = nests[0].plan.as_ref().unwrap();
    assert!(plan.flat.is_some(), "a whole-row nest is flattened");
    assert_eq!(
        (plan.lo, plan.hi, plan.step),
        (0, (DEPTH2_OUTER * DEPTH2_INNER) as i64, 1),
        "the plan's space is the flattened one"
    );
    let inner = plan.inner.as_ref().expect("the inner descriptor");
    assert_eq!(
        (inner.lo, inner.hi, inner.step),
        (0, DEPTH2_INNER as i64, 1),
        "the inner loop keeps its own bounds"
    );

    // And the backend really consumed it: the emitted code calls the helper.
    // This nest clears the workload gate on its own, so no knob is touched.
    let on = compile_bytes(&src, false);
    for (n1, b1) in on.iter() {
        assert!(
            calls_parallel_for(b1),
            "`{}` does not call `jxrt_parallel_for` — the depth-2 plan was not \
             consumed by the backend",
            n1
        );
    }

    // Three ways to run it: threaded, scalar, node. All three agree.
    let threaded = run_jx(&jx, &src);
    let scalar = run_jx_with(&jx, &src, &[("JX_SPP_OFF", "1")]);
    // And once more with the spawn threshold forced to zero, so the chunk split
    // actually runs on eight threads rather than on the calling thread. Below
    // `1 << 16` trips the helper runs the body inline — a performance choice,
    // never a soundness one — and 2048 outer trips is far below it.
    let split = run_jx_with(&jx, &src, &[("JX_SPP_SERIAL_TRIPS", "1")]);
    for (label, run) in [
        ("bridge on", &threaded),
        ("bridge off", &scalar),
        ("split across threads", &split),
    ] {
        assert!(
            matches!(run.outcome, Outcome::Ok),
            "{} did not exit 0: {}",
            label,
            run.describe()
        );
        assert_eq!(run.out(), want, "{} printed the wrong checksum", label);
    }
    match run_node(&format!("{}{}", NODE_SHIM, src)) {
        Some(node) => {
            assert!(matches!(node.outcome, Outcome::Ok), "node failed: {}", node.describe());
            assert_eq!(node.out(), want, "node disagrees");
        }
        None => eprintln!("node not available, skipping the node comparison"),
    }
}

/// Does `bytes` contain the call to `jxrt_parallel_for`?
///
/// `emit_parallel_call` builds the six sysv64 arguments and then makes an
/// indirect call through `rax`. The one sequence no other emitter produces is
/// `mov r8, rsp` — the parameter block's address — immediately followed by
/// `mov r9, <threads>`: `49 89 e0 49 c7 c1`. Searching for it is how this suite
/// says "the helper is called" without needing the helper's address, which is
/// an absolute immediate that changes on every run.
fn calls_parallel_for(bytes: &[u8]) -> bool {
    const SIG: [u8; 6] = [0x49, 0x89, 0xe0, 0x49, 0xc7, 0xc1];
    if bytes.len() < SIG.len() {
        return false;
    }
    bytes.windows(SIG.len()).any(|w| w == SIG)
}

/// The threaded depth-2 path is actually taken: the emitted code calls
/// `jxrt_parallel_for`, and the loop's own blocks are gone.
///
/// The verdict alone cannot show this — a plan the backend silently dropped
/// would look identical from the bridge's side — so this asks the bytes.
#[test]
fn the_depth2_threaded_path_is_actually_taken() {
    let Some(jx) = binary() else { return };

    // A Doall nest: the helper is called, and the code is not the scalar code.
    //
    // The workload gate is lowered to zero for this probe. It exists so a short
    // loop does not pay for an out-of-line body it cannot amortise, and a
    // two-iteration nest is the shortest there is — so with the default
    // threshold this nest stays inline and there is nothing to see. Lowering it
    // asks the question this test is actually about: given a plan the backend
    // is willing to act on, does the depth-2 path consume it?
    let doall = "let a=[0,0,0,0]; let b=[1,2,3,4]; let c=[10,20,30,40]; \
                 for (let i=0;i<2;i=i+1) { for (let j=0;j<2;j=j+1) { a[i*2+j]=b[i*2+j]+c[i*2+j]; } } \
                 print(a[3]);";
    let gate: [(&str, &str); 1] = [("JX_SPP_MIN_TRIP", "0")];
    let on = compile_bytes_with(doall, false, &gate);
    let off = compile_bytes_with(doall, true, &gate);
    assert_eq!(on.len(), off.len(), "the bridge changed how many functions compiled");
    for ((n1, b1), (n2, b2)) in on.iter().zip(off.iter()) {
        assert_eq!(n1, n2, "function names differ");
        assert!(
            calls_parallel_for(b1),
            "`{}` does not call `jxrt_parallel_for` — the depth-2 plan was not \\
             consumed by the backend",
            n1
        );
        assert!(
            !calls_parallel_for(b2),
            "`{}` calls `jxrt_parallel_for` with the bridge off — the fallback \\
             guarantee is broken",
            n1
        );
        assert!(b1 != b2, "`{}` is byte-identical with the bridge on vs off", n1);
    }

    // A carried nest: the helper is not called, and the code *is* the scalar
    // code. Same probe, opposite answer — which is what makes the first half
    // of this test mean something.
    let carried = "let a=[0,0,0,0,0,0]; \
                   for (let i=1;i<3;i=i+1) { for (let j=0;j<2;j=j+1) { a[i*2+j]=a[i*2+j-2]+1; } } \
                   print(a[5]);";
    let on = compile_bytes(carried, false);
    let off = compile_bytes(carried, true);
    for ((n1, b1), (n2, b2)) in on.iter().zip(off.iter()) {
        assert!(
            !calls_parallel_for(b1),
            "`{}` calls `jxrt_parallel_for` for a Sequential nest",
            n1
        );
        assert_eq!(b1, b2, "`{}` is not byte-identical with the bridge on vs off", n1);
    }

    // A depth-1 Doall loop still calls it too: the depth-2 path is the same
    // path, not a second one.
    let d1 = "let a=[1,2,3,4,5,6,7,8]; let b=[0,0,0,0,0,0,0,0]; \
              for (let i=0;i<8;i=i+1) { b[i]=a[i]*2+1; } print(b[7]);";
    let on = compile_bytes_with(d1, false, &gate);
    for (n1, b1) in on.iter() {
        assert!(
            calls_parallel_for(b1),
            "`{}` does not call `jxrt_parallel_for` — the depth-1 path regressed",
            n1
        );
    }
}

/// The vectorizer takes a depth-2 plan that flattens, and refuses one that
/// does not.
///
/// A nest whose inner loop sweeps a whole row is the flat 1-D map over the
/// same bases, and the bridge plans it that way (`plan.flat`), so the depth-1
/// vectorizer takes it: one code path, already pinned at every boundary trip
/// count. A nest whose inner loop stops short of the next row — or strides —
/// leaves a gap in the flat run, so it is *not* flattened and the vectorizer
/// refuses it outright. That refusal is what keeps the guarantee honest: a
/// gather is never guessed at, and such a nest keeps the threaded-scalar
/// depth-2 body it always had.
#[test]
fn the_vectorizer_takes_a_flattenable_depth2_plan_and_refuses_the_rest() {
    // This test uses integer arrays, which require AVX-512 for 64-bit packed
    // multiply (vpmullq). Skip on hosts without AVX-512.
    if !simd_available(false, 4) {
        println!("SKIP: integer vectorization requires AVX-512 (avx512vl + avx512dq)");
        return;
    }
    // This one asks the bridge's API directly rather than through
    // `analyse`, so it takes the lock itself.
    let _serial = BRIDGE_LOCK.lock().unwrap_or_else(|p| p.into_inner());

    /// Lower `src` and hand its first function to `body`.
    fn with_first(src: &str, body: impl FnOnce(&Function)) {
        let program = frontend::parse(src).expect("parse");
        let mut region = Region::new();
        let lowered = AstLowerer::new(&mut region)
            .lower_program(&program)
            .expect("lower");
        body(&lowered.functions[0]);
    }

    // A whole-row nest: the plan is flattened, and the vectorizer fires.
    with_first(
        "let a=[0,0,0,0]; let b=[1,2,3,4]; let c=[10,20,30,40]; \
         for (let i=0;i<2;i=i+1) { for (let j=0;j<2;j=j+1) { a[i*2+j]=b[i*2+j]+c[i*2+j]; } } \
         print(a[3]);",
        |f| {
            let plans = jx_ir::spp_bridge::plans_for(f);
            assert_eq!(plans.len(), 1, "expected one plan");
            assert_eq!(plans[0].depth, 2, "the plan is a depth-2 plan");
            assert!(plans[0].flat.is_some(), "the nest was not flattened");
            assert!(
                jx_ir::backend::x86_64::has_simd_loop(f),
                "the vectorizer refused a flattened depth-2 plan"
            );
        },
    );

    // A partial inner range: the flat run would have a gap, so the plan is not
    // flattened and the vectorizer refuses it.
    with_first(
        "let a=[0,0,0,0,0,0,0,0]; let b=[1,2,3,4,5,6,7,8]; \
         for (let i=0;i<2;i=i+1) { for (let j=0;j<3;j=j+1) { a[i*4+j]=b[i*4+j]; } } \
         print(a[7]);",
        |f| {
            let plans = jx_ir::spp_bridge::plans_for(f);
            assert_eq!(plans.len(), 1, "expected one plan");
            assert!(
                plans[0].flat.is_none(),
                "a partial inner range must not be flattened"
            );
            assert!(
                !jx_ir::backend::x86_64::has_simd_loop(f),
                "the vectorizer fired on a depth-2 plan it must refuse"
            );
        },
    );

    // A strided inner loop: `cj` of two is a gather.
    with_first(
        "let a=[0,0,0,0,0,0,0,0]; let b=[1,2,3,4,5,6,7,8]; \
         for (let i=0;i<2;i=i+1) { for (let j=0;j<4;j=j+2) { a[i*4+j]=b[i*4+j]; } } \
         print(a[6]);",
        |f| {
            let plans = jx_ir::spp_bridge::plans_for(f);
            assert_eq!(plans.len(), 1, "expected one plan");
            assert!(
                plans[0].flat.is_none(),
                "a strided inner loop must not be flattened"
            );
            assert!(
                !jx_ir::backend::x86_64::has_simd_loop(f),
                "the vectorizer fired on a strided depth-2 plan"
            );
        },
    );

    // The depth-1 shape still vectorizes, so the refusal is about depth and not
    // about a vectorizer that stopped working.
    let src1 = "let a=[1,2,3,4,5,6,7,8]; let b=[0,0,0,0,0,0,0,0]; \
                for (let i=0;i<8;i=i+1) { b[i]=a[i]*2+1; } print(b[7]);";
    let program = frontend::parse(src1).expect("parse");
    let mut region = Region::new();
    let lowered = AstLowerer::new(&mut region)
        .lower_program(&program)
        .expect("lower");
    let f1: &Function = &lowered.functions[0];
    assert!(
        jx_ir::backend::x86_64::has_simd_loop(f1),
        "the depth-1 element-wise map no longer vectorizes"
    );
}

/// Honesty about what a depth-2 nest is *not*.
///
/// `for (i) { for (j) { for (k) { c[i][j] += a[i][k] * b[k][j]; } } }` — a
/// matmul — is a three-level nest with a `k`-reduction: the accumulation reads
/// back what earlier iterations of the same `(i, j)` wrote, so it is carried
/// and SPP must say `Sequential`. It is outside the subset twice over (three
/// levels, and a reduction), and it must keep refusing. Pinned here so nobody
/// reads "depth-2 nests are parallel now" as "matmul is parallel now".
#[test]
fn a_matmul_is_a_three_level_nest_with_a_reduction_and_keeps_refusing() {
    // The reduction alone: `s = s + a[k]` has no write, so the emitter refuses
    // the body outright.
    assert!(
        analyse("let a=[1,2,3,4]; let s=0; for (let k=0;k<4;k=k+1) { s=s+a[k]; } print(s);")
            .iter()
            .all(|a| a.plan.is_none()),
        "a reduction must not get a plan"
    );
    // The three levels: outside the two-level subset, so nothing is recognised
    // at all.
    assert!(
        analyse(
            "let a=[0,0,0,0,0,0,0,0]; \
             for (let i=0;i<2;i=i+1) { for (let j=0;j<2;j=j+1) { for (let k=0;k<2;k=k+1) { a[i*4+j*2+k]=1; } } } \
             print(a[7]);"
        )
        .is_empty(),
        "a three-level nest must map to nothing"
    );
    // And the matmul shape itself: a carried accumulation over the innermost
    // IV. Nothing is recognised, so there is nothing to plan.
    assert!(
        analyse(
            "let a=[1,2,3,4]; let b=[1,2,3,4]; let c=[0,0,0,0]; \
             for (let i=0;i<2;i=i+1) { for (let j=0;j<2;j=j+1) { for (let k=0;k<2;k=k+1) { c[i*2+j]=c[i*2+j]+a[i*2+k]*b[k*2+j]; } } } \
             print(c[3]);"
        )
        .is_empty(),
        "a matmul is a three-level nest with a k-reduction — outside the subset"
    );
}

/// The threaded depth-2 path is faster once there is enough work to pay for the
/// spawns. Reported, never asserted: this machine is shared, so a wall-clock
/// ratio measures the host as much as the split. Run with `--nocapture`.
#[test]
fn the_depth2_threaded_path_is_faster_once_there_is_work() {
    let Some(jx) = binary() else { return };
    let _serial = BRIDGE_LOCK.lock().unwrap_or_else(|p| p.into_inner());

    let src = depth2_at_scale(DEPTH2_OUTER, DEPTH2_INNER);
    let want = depth2_at_scale_answer(DEPTH2_OUTER, DEPTH2_INNER);
    let load = std::fs::read_to_string("/proc/loadavg").unwrap_or_default();
    eprintln!("load average: {}", load.trim());
    eprintln!(
        "depth-2 nest: {} x {} = {} iterations, {} outer trips",
        DEPTH2_OUTER,
        DEPTH2_INNER,
        DEPTH2_OUTER * DEPTH2_INNER,
        DEPTH2_OUTER
    );
    // `JX_SPP_SERIAL_TRIPS` is the knob that decides whether the helper spawns:
    // below the threshold the body runs on the calling thread. Setting it to
    // zero forces the split, which is the only way to measure it on a loop this
    // small — the default threshold is `1 << 16` outer trips.
    for &(label, serial) in &[("inline", "1000000000"), ("split", "1")] {
        let env: [(&str, &str); 1] = [("JX_SPP_SERIAL_TRIPS", serial)];
        let mut best = f64::INFINITY;
        for _ in 0..3 {
            let run = run_jx_with(&jx, &src, &env);
            assert!(
                matches!(run.outcome, Outcome::Ok),
                "{} did not exit 0: {}",
                label,
                run.describe()
            );
            assert_eq!(run.out(), want, "{} printed the wrong checksum", label);
        }
        let t0 = Instant::now();
        let run = run_jx_with(&jx, &src, &env);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(run.out(), want, "{} printed the wrong checksum", label);
        best = best.min(ms);
        eprintln!("{}: {:>8.3} ms (best of the timed reps)", label, best);
    }
    eprintln!(
        "reported, never asserted: a shared host's load moves this ratio by \
         more than the split does"
    );
}

/// The nest shapes that are recognised and certified but must *not* be
/// flattened, and the answer they have to keep.
///
/// Flattening is sound only when the whole nest is one contiguous run over
/// row-major memory. A strided inner loop, a partial inner range, a row stride
/// that is not the inner trip count, a non-zero lower bound on either level,
/// and a step other than one all leave a gap in that run — so the plan keeps
/// the threaded-scalar depth-2 body it always had, and the vectorizer refuses
/// it. Every one of these still has to print node's answer with the bridge on
/// *and* with it off.
#[test]
fn a_depth2_nest_that_does_not_flatten_keeps_the_scalar_body_and_the_answer() {
    let Some(jx) = binary() else { return };
    let _serial = BRIDGE_LOCK.lock().unwrap_or_else(|p| p.into_inner());

    /// Lower `src`, and assert its one plan is a depth-2 plan that is *not*
    /// flattened and that the vectorizer refuses.
    fn refuses_to_flatten(src: &str) {
        let program = frontend::parse(src).expect("parse");
        let mut region = Region::new();
        let lowered = AstLowerer::new(&mut region)
            .lower_program(&program)
            .expect("lower");
        let plans = jx_ir::spp_bridge::plans_for(&lowered.functions[0]);
        assert_eq!(plans.len(), 1, "expected one plan for `{}`", src);
        assert_eq!(plans[0].depth, 2, "the plan is a depth-2 plan");
        assert!(
            plans[0].flat.is_none(),
            "`{}` was flattened — the flat run would have a gap in it",
            src
        );
        assert!(
            !jx_ir::backend::x86_64::has_simd_loop(&lowered.functions[0]),
            "the vectorizer fired on `{}`",
            src
        );
    }

    // A strided inner loop: `cj` of two is a gather.
    refuses_to_flatten(
        "let a=[0,0,0,0,0,0,0,0]; let b=[1,2,3,4,5,6,7,8]; \
         for (let i=0;i<2;i=i+1) { for (let j=0;j<4;j=j+2) { a[i*4+j]=b[i*4+j]; } } \
         print(a[6]);",
    );
    // A partial inner range: row `i` stops one short of where row `i+1` starts.
    refuses_to_flatten(
        "let a=[0,0,0,0,0,0,0,0]; let b=[1,2,3,4,5,6,7,8]; \
         for (let i=0;i<2;i=i+1) { for (let j=0;j<3;j=j+1) { a[i*4+j]=b[i*4+j]; } } \
         print(a[7]);",
    );
    // A row stride that is not the inner trip count.
    refuses_to_flatten(
        "let a=[0,0,0,0,0,0,0,0,0,0,0,0]; let b=[1,2,3,4,5,6,7,8,9,10,11,12]; \
         for (let i=0;i<2;i=i+1) { for (let j=0;j<4;j=j+1) { a[i*6+j]=b[i*6+j]; } } \
         print(a[7]);",
    );
    // An outer step other than one.
    refuses_to_flatten(
        "let a=[0,0,0,0,0,0,0,0]; let b=[1,2,3,4,5,6,7,8]; \
         for (let i=0;i<4;i=i+2) { for (let j=0;j<2;j=j+1) { a[i*2+j]=b[i*2+j]; } } \
         print(a[6]);",
    );

    // And each of them still prints node's answer, with the bridge on and off.
    for src in [
        "let a=[0,0,0,0,0,0,0,0]; let b=[1,2,3,4,5,6,7,8]; \
         for (let i=0;i<2;i=i+1) { for (let j=0;j<4;j=j+2) { a[i*4+j]=b[i*4+j]; } } \
         print(a[6]);",
        "let a=[0,0,0,0,0,0,0,0]; let b=[1,2,3,4,5,6,7,8]; \
         for (let i=0;i<2;i=i+1) { for (let j=0;j<3;j=j+1) { a[i*4+j]=b[i*4+j]; } } \
         print(a[7]);",
        "let a=[0,0,0,0,0,0,0,0,0,0,0,0]; let b=[1,2,3,4,5,6,7,8,9,10,11,12]; \
         for (let i=0;i<2;i=i+1) { for (let j=0;j<4;j=j+1) { a[i*6+j]=b[i*6+j]; } } \
         print(a[7]);",
        // A carried nest: `Sequential`, so there is no plan at all.
        "let a=[0,0,0,0,0,0]; \
         for (let i=1;i<3;i=i+1) { for (let j=0;j<2;j=j+1) { a[i*2+j]=a[i*2+j-2]+1; } } \
         print(a[5]);",
    ] {
        let on = run_jx(&jx, src);
        let off = run_jx_with(&jx, src, &[("JX_SPP_OFF", "1")]);
        for (label, run) in [("bridge on", &on), ("bridge off", &off)] {
            assert!(
                matches!(run.outcome, Outcome::Ok),
                "{} did not exit 0 for `{}`: {}",
                label,
                src.replace('\n', " "),
                run.describe()
            );
        }
        assert_eq!(
            on.out(),
            off.out(),
            "the bridge changed the answer for `{}`",
            src.replace('\n', " ")
        );
        match run_node(&format!("{}{}", NODE_SHIM, src)) {
            Some(node) => {
                assert!(
                    matches!(node.outcome, Outcome::Ok),
                    "node failed: {}",
                    node.describe()
                );
                assert_eq!(node.out(), on.out(), "node disagrees");
            }
            None => eprintln!("node not available, skipping the node comparison"),
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Runtime-bounded maps over several bases, and the guard that licenses them
// ---------------------------------------------------------------------------

/// The one plan `src` produces, across every function it lowers.
///
/// The region outlives the walk: the SSA's blocks live in the arena, so a plan
/// read after the region is dropped reads freed memory. Takes `BRIDGE_LOCK`
/// for the same reason `analyse` does — so a test that calls this must not
/// hold the lock itself, and must take it again around any `jx` it spawns.
fn plan_of(src: &str) -> jx_ir::spp_bridge::ParallelPlan {
    let _serial = BRIDGE_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let program = frontend::parse(src).expect("parse");
    let mut region = Region::new();
    let lowered = AstLowerer::new(&mut region)
        .lower_program(&program)
        .expect("lower");
    let mut plans: Vec<jx_ir::spp_bridge::ParallelPlan> = lowered
        .functions
        .iter()
        .flat_map(|f| jx_ir::spp_bridge::plans_for(f))
        .collect();
    assert_eq!(
        plans.len(),
        1,
        "expected exactly one plan for `{}`, got {}",
        src.replace('\n', " "),
        plans.len()
    );
    plans.pop().unwrap()
}

/// Whether the vectorizer takes one of `src`'s loops, asked in-process.
///
/// Takes `BRIDGE_LOCK`, exactly as [`plan_of`] does.
fn vectorizes(src: &str) -> bool {
    let _serial = BRIDGE_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let program = parse_prog(src).expect("parse");
    let mut region = Region::new();
    let lowered = AstLowerer::new(&mut region)
        .lower_program(&program)
        .expect("lower");
    lowered
        .functions
        .iter()
        .any(jx_ir::backend::x86_64::has_simd_loop)
}

/// The `InBounds` clauses of `plan`, as `(base_slot, slack, const_len)`.
fn in_bounds(plan: &jx_ir::spp_bridge::ParallelPlan) -> Vec<(usize, i64, Option<i64>)> {
    plan.guards
        .iter()
        .filter_map(|c| match c {
            jx_ir::spp_bridge::GuardClause::InBounds {
                base_slot,
                slack,
                const_len,
            } => Some((*base_slot, *slack, *const_len)),
            jx_ir::spp_bridge::GuardClause::Disjoint { .. } => None,
        })
        .collect()
}

/// The `Disjoint` clauses of `plan`, as ordered slot pairs.
fn disjoints(plan: &jx_ir::spp_bridge::ParallelPlan) -> Vec<(usize, usize)> {
    plan.guards
        .iter()
        .filter_map(|c| match c {
            jx_ir::spp_bridge::GuardClause::Disjoint { slot_a, slot_b } => Some((*slot_a, *slot_b)),
            jx_ir::spp_bridge::GuardClause::InBounds { .. } => None,
        })
        .collect()
}

/// The distinct base names the artifact IR's accesses touch, in first-seen
/// order. Read off the verdict's own loop rather than the shape report,
/// because the report's access strings are formatted for a human.
fn base_names(plan: &jx_ir::spp_bridge::ParallelPlan) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for a in &plan.verdict.m0_loop.body {
        if !out.contains(&a.base) {
            out.push(a.base.clone());
        }
    }
    out
}

/// A runtime-bounded map over several bases certifies, plans and vectorizes —
/// and the plan carries one `InBounds` clause per base plus a `Disjoint`
/// clause for every pair of bases that are only *values*.
#[test]
fn runtime_bounded_maps_over_several_bases_certify_and_vectorize() {
    // This test uses integer arrays, which require AVX-512 for 64-bit packed
    // multiply (vpmullq). Skip on hosts without AVX-512.
    if !simd_available(false, 4) {
        println!("SKIP: integer vectorization requires AVX-512 (avx512vl + avx512dq)");
        return;
    }
    // One base, in place: the shape the runtime-bounded path landed with.
    let one_src = "function f(a,n) { for (let i=0;i<n;i=i+1) { a[i]=a[i]+1; } } \
                   let a=[1,2,3,4,5,6,7,8]; f(a,8); print(a[7]);";
    let one = plan_of(one_src);
    assert!(one.rt_bound.is_some(), "the bound is a runtime value");
    assert_eq!(base_names(&one).len(), 1);
    assert_eq!(in_bounds(&one).len(), 1, "one clause for the one base");
    assert!(
        disjoints(&one).is_empty(),
        "a lone base has nothing to be disjoint from"
    );
    assert!(vectorizes(one_src));

    // Two bases, the plain copy.
    let two_src = "function f(a,b,n) { for (let i=0;i<n;i=i+1) { b[i]=a[i]; } } \
                   let a=[1,2,3,4,5,6,7,8]; let b=[0,0,0,0,0,0,0,0]; f(a,b,8); print(b[7]);";
    let two = plan_of(two_src);
    assert!(two.rt_bound.is_some());
    assert_eq!(base_names(&two).len(), 2);
    let ib = in_bounds(&two);
    assert_eq!(ib.len(), 2, "one clause per base");
    assert!(
        ib.iter().all(|&(_, _, l)| l.is_none()),
        "a parameter base's length is read at run time, not a compile-time constant"
    );
    assert_eq!(
        disjoints(&two),
        vec![(ib[0].0, ib[1].0)],
        "the two value bases need one aliasing clause"
    );
    assert!(vectorizes(two_src));

    // Three bases.
    let three_src = "function f(a,b,c,n) { for (let i=0;i<n;i=i+1) { c[i]=a[i]+b[i]; } } \
                     let a=[1,2,3,4,5,6,7,8]; let b=[1,2,3,4,5,6,7,8]; \
                     let c=[0,0,0,0,0,0,0,0]; f(a,b,c,8); print(c[7]);";
    let three = plan_of(three_src);
    assert!(three.rt_bound.is_some());
    assert_eq!(base_names(&three).len(), 3);
    let ib3 = in_bounds(&three);
    assert_eq!(ib3.len(), 3, "one clause per base");
    let slots: Vec<usize> = ib3.iter().map(|&(s, _, _)| s).collect();
    let mut want: Vec<(usize, usize)> = Vec::new();
    for i in 0..slots.len() {
        for j in i + 1..slots.len() {
            want.push((slots[i], slots[j]));
        }
    }
    assert_eq!(disjoints(&three), want, "every pair of value bases");
    assert!(vectorizes(three_src));

    // Four bases: the register plan's limit, and it still holds.
    let four_src = "function f(a,b,c,d,n) { for (let i=0;i<n;i=i+1) { d[i]=a[i]+b[i]+c[i]; } } \
                    let a=[1,2,3,4,5,6,7,8]; let b=[1,2,3,4,5,6,7,8]; \
                    let c=[1,2,3,4,5,6,7,8]; let d=[0,0,0,0,0,0,0,0]; f(a,b,c,d,8); print(d[7]);";
    let four = plan_of(four_src);
    assert!(four.rt_bound.is_some());
    assert_eq!(in_bounds(&four).len(), 4);
    assert_eq!(disjoints(&four).len(), 6, "four bases give six pairs");
    assert!(vectorizes(four_src));

    // The bound read off a base's own length, with a second base in the body.
    let alen_src = "function f(a,b) { for (let i=0;i<a.length;i=i+1) { b[i]=a[i]; } } \
                    let a=[1,2,3,4,5,6,7,8]; let b=[0,0,0,0,0,0,0,0]; f(a,b); print(b[7]);";
    let alen = plan_of(alen_src);
    assert!(
        matches!(
            alen.rt_bound,
            Some(jx_ir::spp_bridge::RuntimeBound {
                src: jx_ir::spp_bridge::BoundSrc::ArrayLen { .. },
                ..
            })
        ),
        "the bound is the element count of a base"
    );
    assert_eq!(in_bounds(&alen).len(), 2);
    assert_eq!(disjoints(&alen).len(), 1);
    assert!(vectorizes(alen_src));
}

/// A clause's slack is `adj + off` for the largest offset any access on that
/// base uses, so one clause covers every access on the base — and a base with
/// no offset at all gets a slack of zero.
#[test]
fn the_guard_slack_is_the_largest_offset_on_each_base() {
    // `b[i] = a[i+1]`: the read base carries the offset, the write base does not.
    let mut ib = in_bounds(&plan_of(
        "function f(a,b,n) { for (let i=0;i<n;i=i+1) { b[i]=a[i+1]; } } \
         let a=[1,2,3,4,5,6,7,8,9]; let b=[0,0,0,0,0,0,0,0]; f(a,b,8); print(b[7]);",
    ));
    ib.sort_unstable();
    assert_eq!(
        ib,
        vec![(ib[0].0, 1, None), (ib[1].0, 0, None)],
        "the read base's clause is one stronger than the write base's"
    );

    // `b[i+1] = a[i]`: the offset lands on the write base instead.
    let mut ib = in_bounds(&plan_of(
        "function f(a,b,n) { for (let i=0;i<n;i=i+1) { b[i+1]=a[i]; } } \
         let a=[1,2,3,4,5,6,7,8]; let b=[0,0,0,0,0,0,0,0,0]; f(a,b,8); print(b[7]);",
    ));
    ib.sort_unstable();
    assert_eq!(ib, vec![(ib[0].0, 0, None), (ib[1].0, 1, None)]);

    // Two offsets on two different bases, each carried by its own clause.
    let mut ib = in_bounds(&plan_of(
        "function f(a,b,n) { for (let i=0;i<n;i=i+1) { b[i+2]=a[i+1]; } } \
         let a=[1,2,3,4,5,6,7,8,9]; let b=[0,0,0,0,0,0,0,0,0,0]; f(a,b,8); print(b[8]);",
    ));
    ib.sort_unstable();
    assert_eq!(ib, vec![(ib[0].0, 1, None), (ib[1].0, 2, None)]);
}

/// A constant length resolves *first*: `i < a.length` over a literal array
/// keeps the constant-bound path, with its compile-time in-bounds proof and no
/// guard at all. Only a length that is not a compile-time constant falls to
/// the runtime guard.
#[test]
fn a_constant_length_bound_keeps_the_constant_bound_path() {
    let p = plan_of(
        "let a=[1,2,3,4,5,6,7,8]; let b=[0,0,0,0,0,0,0,0]; \
         for (let i=0;i<a.length;i=i+1) { b[i]=a[i]; } print(b[7]);",
    );
    assert!(
        p.rt_bound.is_none(),
        "a compile-time-constant length is not a runtime bound"
    );
    assert!(p.guards.is_empty(), "and needs no guard");
    assert_eq!(p.hi, 8, "the exclusive upper is the real one");

    // The same shape with a parameter array does fall to the guard.
    let q = plan_of(
        "function f(a,b) { for (let i=0;i<a.length;i=i+1) { b[i]=a[i]; } } \
         let a=[1,2,3,4,5,6,7,8]; let b=[0,0,0,0,0,0,0,0]; f(a,b); print(b[7]);",
    );
    assert!(q.rt_bound.is_some(), "a parameter's length is a runtime value");
    assert!(!q.guards.is_empty(), "and the guard stands in for the proof");
}

/// The guard is a real branch, not an assumption: a base shorter than the trip
/// count fails its `InBounds` clause, transfers to the loop's own blocks, and
/// still prints node's answer.
#[test]
fn the_guard_falls_back_to_scalar_when_a_base_is_too_short() {
    let Some(jx) = binary() else { return };
    let _serial = BRIDGE_LOCK.lock().unwrap_or_else(|p| p.into_inner());

    // The read base is the short one: the scalar arm reads `undefined` past its
    // end, which is what a vector batch would have had to reproduce. Only
    // in-bounds elements are printed, so node agrees.
    agree(
        &jx,
        "short read base",
        "function f(a,b,n) { for (let i=0;i<n;i=i+1) { b[i]=a[i]; } } \
         let a=[1,2,3,4]; let b=[0,0,0,0,0,0,0,0]; f(a,b,8); print(b[0]); print(b[3]);",
        "1 4",
    );

    // Three bases, one of them short.
    agree(
        &jx,
        "short base of three",
        "function f(a,b,c,n) { for (let i=0;i<n;i=i+1) { c[i]=a[i]+b[i]; } } \
         let a=[1,2,3,4,5,6,7,8]; let b=[1,2,3,4]; let c=[0,0,0,0,0,0,0,0]; \
         f(a,b,c,8); print(c[0]); print(c[3]);",
        "2 8",
    );

    // The write base is the short one, and it is a *local* array so the scalar
    // arm's growth is a real reallocation rather than a rejection. The clause
    // fires, the loop grows `b` to eight, and node agrees.
    agree(
        &jx,
        "short write base",
        "function f(a,n) { let b=[0,0,0,0]; for (let i=0;i<n;i=i+1) { b[i]=a[i]; } return b[7]; } \
         let a=[1,2,3,4,5,6,7,8]; print(f(a,8));",
        "8",
    );

    // The clause is exact, not merely sufficient: a base whose length is
    // exactly the trip count passes, and one element short fails.
    agree(
        &jx,
        "exact fit",
        "function f(a,b,n) { for (let i=0;i<n;i=i+1) { b[i]=a[i]; } } \
         let a=[1,2,3,4,5,6,7,8]; let b=[0,0,0,0,0,0,0,0]; f(a,b,8); print(b[7]);",
        "8",
    );
    agree(
        &jx,
        "one short",
        "function f(a,b,n) { for (let i=0;i<n;i=i+1) { b[i]=a[i]; } } \
         let a=[1,2,3,4,5,6,7]; let b=[0,0,0,0,0,0,0,0]; f(a,b,8); print(b[6]);",
        "7",
    );

    // And the case where the scalar arm's own answer diverges from node's: an
    // out-of-bounds *read* printed directly. The guard still fires and the
    // scalar arm still runs — what is asserted here is that the bridge changed
    // nothing, because the divergence is the pre-existing out-of-bounds-read
    // limitation and not anything the vector path introduced.
    let oob = "function f(a,b,n) { for (let i=0;i<n;i=i+1) { b[i]=a[i]; } } \
               let a=[1,2,3,4]; let b=[0,0,0,0,0,0,0,0]; f(a,b,8); print(b[3]); print(b[7]);";
    let on = run_jx(&jx, oob);
    let off = run_jx_with(&jx, oob, &[("JX_SPP_OFF", "1")]);
    assert_eq!(on.out(), off.out(), "the bridge changed the answer");
    assert_eq!(on.out(), "4 1", "the scalar arm's answer is the one it always gave");
}

/// Two slots may hold the same array while the artifact IR's base names claim
/// otherwise, so the guard carries `base_a != base_b` for every pair of value
/// bases — and a shape where the aliasing changes the answer must take the
/// scalar arm.
#[test]
fn the_guard_refuses_two_slots_holding_the_same_array() {
    let Some(jx) = binary() else { return };

    // `b[i] = a[i+1]` with `a` and `b` the same array is a shift: the scalar
    // loop moves one element at a time, so the answer depends on the order.
    // The `Disjoint` clause fires and the scalar arm runs.
    let shift = "function f(a,b,n) { for (let i=0;i<n;i=i+1) { b[i]=a[i+1]; } } \
                 let a=[1,2,3,4,5,6,7,8,9]; f(a,a,8); print(a[0]); print(a[7]);";
    assert_eq!(
        disjoints(&plan_of(shift)).len(),
        1,
        "the two value bases need the clause"
    );
    {
        let _serial = BRIDGE_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let on = run_jx(&jx, shift);
        let off = run_jx_with(&jx, shift, &[("JX_SPP_OFF", "1")]);
        for (label, run) in [("bridge on", &on), ("bridge off", &off)] {
            assert!(
                matches!(run.outcome, Outcome::Ok),
                "{} did not exit 0: {}",
                label,
                run.describe()
            );
        }
        assert_eq!(on.out(), off.out(), "the bridge changed the answer");
        match run_node(&format!("{}{}", NODE_SHIM, shift)) {
            Some(node) => assert_eq!(node.out(), on.out(), "node disagrees"),
            None => eprintln!("node not available, skipping the node comparison"),
        }
    }

    // A copy of an array onto itself is order-independent, so the vector body
    // and the scalar arm agree either way — but the clause is still there.
    let same = "function f(a,b,n) { for (let i=0;i<n;i=i+1) { b[i]=a[i]; } } \
                let a=[1,2,3,4,5,6,7,8]; f(a,a,8); print(a[0]); print(a[7]);";
    assert_eq!(disjoints(&plan_of(same)).len(), 1);
    {
        let _serial = BRIDGE_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        agree(&jx, "self copy", same, "1 8");
    }

    // Three bases with two of them the same array.
    let three = "function f(a,b,c,n) { for (let i=0;i<n;i=i+1) { c[i]=a[i]+b[i]; } } \
                 let a=[1,2,3,4,5,6,7,8]; let c=[0,0,0,0,0,0,0,0]; f(a,a,c,8); \
                 print(c[0]); print(c[7]);";
    assert_eq!(
        disjoints(&plan_of(three)).len(),
        3,
        "three pairs for three bases"
    );
    {
        let _serial = BRIDGE_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        agree(&jx, "aliased pair of three", three, "2 16");
    }
}

/// The multi-base runtime-bounded map agrees with the scalar path and with
/// node end to end.
#[test]
fn runtime_bounded_multi_base_maps_agree_with_node_and_the_scalar_path() {
    let Some(jx) = binary() else { return };
    let _serial = BRIDGE_LOCK.lock().unwrap_or_else(|p| p.into_inner());

    // Two arrays, runtime `n`.
    agree(
        &jx,
        "two bases",
        "function f(a,b,n) { for (let i=0;i<n;i=i+1) { b[i]=a[i]; } } \
         let a=[1,2,3,4,5,6,7,8]; let b=[0,0,0,0,0,0,0,0]; f(a,b,8); \
         print(b[0]); print(b[7]);",
        "1 8",
    );
    // Three arrays, runtime `n`.
    agree(
        &jx,
        "three bases",
        "function f(a,b,c,n) { for (let i=0;i<n;i=i+1) { c[i]=a[i]+b[i]; } } \
         let a=[1,2,3,4,5,6,7,8]; let b=[1,2,3,4,5,6,7,8]; let c=[0,0,0,0,0,0,0,0]; \
         f(a,b,c,8); print(c[0]); print(c[7]);",
        "2 16",
    );
    // The bound off a base's own length.
    agree(
        &jx,
        "length bound",
        "function f(a,b) { for (let i=0;i<a.length;i=i+1) { b[i]=a[i]; } } \
         let a=[1,2,3,4,5,6,7,8]; let b=[0,0,0,0,0,0,0,0]; f(a,b); \
         print(b[0]); print(b[7]);",
        "1 8",
    );
    // An offset on the read base.
    agree(
        &jx,
        "offset read",
        "function f(a,b,n) { for (let i=0;i<n;i=i+1) { b[i]=a[i+1]; } } \
         let a=[1,2,3,4,5,6,7,8,9]; let b=[0,0,0,0,0,0,0,0]; f(a,b,8); \
         print(b[0]); print(b[7]);",
        "2 9",
    );
    // An inclusive bound.
    agree(
        &jx,
        "inclusive bound",
        "function f(a,b,n) { for (let i=0;i<=n;i=i+1) { b[i]=a[i]; } } \
         let a=[1,2,3,4,5,6,7,8,9]; let b=[0,0,0,0,0,0,0,0,0]; f(a,b,8); \
         print(b[0]); print(b[8]);",
        "1 9",
    );
    // Floats over three bases.
    agree(
        &jx,
        "float three bases",
        "function f(a,b,c,n) { for (let i=0;i<n;i=i+1) { c[i]=a[i]+b[i]; } } \
         let a=[1.5,2.5,3.5,4.5,5.5,6.5,7.5,8.5]; let b=[0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5]; \
         let c=[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0]; f(a,b,c,8); print(c[0]); print(c[7]);",
        "2 9",
    );
    // A read-modify-write on one base beside a read of another.
    agree(
        &jx,
        "rmw plus read",
        "function f(a,b,n) { for (let i=0;i<n;i=i+1) { a[i]=a[i]+b[i]; } } \
         let a=[1,2,3,4,5,6,7,8]; let b=[1,1,1,1,1,1,1,1]; f(a,b,8); \
         print(a[0]); print(a[7]);",
        "2 9",
    );
}

/// Scalar operands broadcast when the compiler can see their value — as a
/// compile-time constant folded into the vector body, or as a loop-invariant
/// runtime value threaded through the parameter block and broadcast once
/// before the loop. Both are correct; both are vectorized.
#[test]
fn scalar_operands_broadcast_when_they_are_loop_invariant() {
    // This test uses integer arrays, which require AVX-512 for 64-bit packed
    // multiply (vpmullq). Skip on hosts without AVX-512.
    if !simd_available(false, 4) {
        println!("SKIP: integer vectorization requires AVX-512 (avx512vl + avx512dq)");
        return;
    }
    // A local constant: folded, so the map vectorizes.
    assert!(vectorizes(
        "function f(a,n) { let k=3; let c=5; for (let i=0;i<n;i=i+1) { a[i]=a[i]*k+c; } } \
         let a=[1,2,3,4,5,6,7,8]; f(a,8); print(a[7]);"
    ));
    // A global constant: the same.
    assert!(vectorizes(
        "let k=3; let c=5; function f(a,n) { for (let i=0;i<n;i=i+1) { a[i]=a[i]*k+c; } } \
         let a=[1,2,3,4,5,6,7,8]; f(a,8); print(a[7]);"
    ));
    // A parameter: a loop-invariant *runtime* value. The bridge has already
    // proved every non-IV header parameter crosses the back edge unchanged, so
    // the word the call site writes into the parameter block is the value the
    // scalar loop reads on every iteration — and the vector body broadcasts
    // exactly that word. The plan itself still exists, and still carries its
    // runtime bound and its guard.
    let p = plan_of(
        "function f(a,n,k,c) { for (let i=0;i<n;i=i+1) { a[i]=a[i]*k+c; } } \
         let a=[1,2,3,4,5,6,7,8]; f(a,8,3,5); print(a[7]);",
    );
    assert!(p.rt_bound.is_some(), "the loop is still runtime-bounded");
    assert!(!p.guards.is_empty(), "and still guarded");
    assert!(vectorizes(
        "function f(a,n,k,c) { for (let i=0;i<n;i=i+1) { a[i]=a[i]*k+c; } } \
         let a=[1,2,3,4,5,6,7,8]; f(a,8,3,5); print(a[7]);"
    ));
}

/// A loop-invariant runtime scalar is broadcast, and the answer is the scalar
/// one — the point of the broadcast is speed, never a different value.
///
/// The shapes here are the ones the constant path already took, with the
/// constant replaced by a parameter: a multiply and an add, a multiply alone,
/// an add alone, a float form, and a value the caller computed rather than
/// passed. Each is run three ways — the vectorized path, the scalar path and
/// node — over a trip count that is not a multiple of either vector width, so
/// the scalar tail runs too.
#[test]
fn a_parameter_scalar_broadcasts_and_agrees_three_ways() {
    let Some(jx) = binary() else { return };
    // No `BRIDGE_LOCK` here: `vectorizes` takes it itself, and the two
    // subprocess runs carry their own environment.

    // 17 trips: one past a multiple of eight and one past a multiple of four,
    // so the packed part and the scalar tail both run at either width.
    let n = 17;
    let a: Vec<String> = (1..=n).map(|i| (i * 7 - 40).to_string()).collect();
    let cases: Vec<(&str, String, String, i64)> = vec![
        (
            "mul and add",
            format!(
                "function f(a,n,k) {{ for (let i=0;i<n;i=i+1) {{ a[i]=a[i]*k+1; }} }} \
                 let a=[{}]; f(a,{},3); let s=0; for (let i=0;i<{};i=i+1) {{ s=s+a[i]; }} print(s);",
                a.join(","),
                n,
                n
            ),
            {
                let mut v: Vec<i64> = (1..=n as i64).map(|i| i * 7 - 40).collect();
                for _ in 0..1 {
                    for x in v.iter_mut() {
                        *x = *x * 3 + 1;
                    }
                }
                v.iter().sum::<i64>().to_string()
            },
            0,
        ),
        (
            "mul alone",
            format!(
                "function f(a,n,k) {{ for (let i=0;i<n;i=i+1) {{ a[i]=a[i]*k; }} }} \
                 let a=[{}]; f(a,{},7); let s=0; for (let i=0;i<{};i=i+1) {{ s=s+a[i]; }} print(s);",
                a.join(","),
                n,
                n
            ),
            {
                let v: Vec<i64> = (1..=n as i64).map(|i| (i * 7 - 40) * 7).collect();
                v.iter().sum::<i64>().to_string()
            },
            0,
        ),
        (
            "add alone",
            format!(
                "function f(a,n,k) {{ for (let i=0;i<n;i=i+1) {{ a[i]=a[i]+k; }} }} \
                 let a=[{}]; f(a,{},1000); let s=0; for (let i=0;i<{};i=i+1) {{ s=s+a[i]; }} print(s);",
                a.join(","),
                n,
                n
            ),
            {
                let v: Vec<i64> = (1..=n as i64).map(|i| i * 7 - 40 + 1000).collect();
                v.iter().sum::<i64>().to_string()
            },
            0,
        ),
        (
            "two parameters",
            format!(
                "function f(a,n,k,c) {{ for (let i=0;i<n;i=i+1) {{ a[i]=a[i]*k+c; }} }} \
                 let a=[{}]; f(a,{},3,5); let s=0; for (let i=0;i<{};i=i+1) {{ s=s+a[i]; }} print(s);",
                a.join(","),
                n,
                n
            ),
            {
                let v: Vec<i64> = (1..=n as i64).map(|i| (i * 7 - 40) * 3 + 5).collect();
                v.iter().sum::<i64>().to_string()
            },
            0,
        ),
    ];
    for (label, src, want, _) in cases {
        assert!(vectorizes(&src), "{}: expected the map to vectorize", label);
        let on = run_jx(&jx, &src);
        let off = run_jx_with(&jx, &src, &[("JX_SPP_OFF", "1")]);
        for (name, run) in [("vectorized", &on), ("scalar", &off)] {
            assert!(
                matches!(run.outcome, Outcome::Ok),
                "{}: the {} path did not exit 0: {}",
                label,
                name,
                run.describe()
            );
            assert_eq!(
                run.out(),
                want,
                "{}: the {} path printed the wrong thing",
                label,
                name
            );
        }
        match run_node(&format!("{}{}", NODE_SHIM, &src)) {
            Some(node) => assert_eq!(node.out(), want, "{}: node disagrees", label),
            None => eprintln!("{}: node not available, skipping", label),
        }
    }
}

/// A parameter scalar's *value* is what the vector loop broadcasts, not an
/// approximation of it: the same source run with several multipliers — zero,
/// one, negative, and one large enough that the safe-input range is tight —
/// prints the scalar path's answer every time. A multiplier whose range the
/// bounds test cannot admit sends the batch to the scalar re-run rather than
/// trapping, which is the whole reason the bounds are a *subset* of the truly
/// safe range.
#[test]
fn a_parameter_scalar_broadcasts_the_value_not_an_approximation() {
    let Some(jx) = binary() else { return };
    // No `BRIDGE_LOCK` here: `vectorizes` takes it itself, and the two
    // subprocess runs carry their own environment.

    let n = 24;
    let a: Vec<String> = (1..=n).map(|i| (i * 11 - 130).to_string()).collect();
    for k in ["0", "1", "-1", "3", "-7", "1024", "1048576"] {
        let src = format!(
            "function f(a,n,k) {{ for (let i=0;i<n;i=i+1) {{ a[i]=a[i]*k+1; }} }} \
             let a=[{}]; f(a,{},{}); let s=0; for (let i=0;i<{};i=i+1) {{ s=s+a[i]; }} print(s);",
            a.join(","),
            n,
            k,
            n
        );
        let k: i64 = k.parse().unwrap();
        let want: i64 = (1..=n as i64).map(|i| (i * 11 - 130) * k + 1).sum();
        assert!(vectorizes(&src), "k={}: expected the map to vectorize", k);
        let on = run_jx(&jx, &src);
        let off = run_jx_with(&jx, &src, &[("JX_SPP_OFF", "1")]);
        for (name, run) in [("vectorized", &on), ("scalar", &off)] {
            assert!(
                matches!(run.outcome, Outcome::Ok),
                "k={}: the {} path did not exit 0: {}",
                k,
                name,
                run.describe()
            );
            assert_eq!(
                run.out(),
                want.to_string(),
                "k={}: the {} path printed the wrong thing",
                k,
                name
            );
        }
    }
}

/// A parameter scalar is only broadcast when the guard already proves it
/// loop-invariant: a value the loop *redefines* is not one, and the loop keeps
/// its threaded-scalar body. The `a[0]` read inside the body is refused by the
/// access walk (its index is not unit-stride in the IV), so the shape never
/// reaches the broadcast at all.
#[test]
fn a_scalar_the_loop_redefines_is_not_broadcast() {
    assert!(!vectorizes(
        "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { let k=a[0]; b[i]=a[i]*k; } return b[3];"
    ));
    // A parameter base on the constant-bound path: the bridge refuses the loop
    // outright, so there is no plan to broadcast into.
    assert!(!vectorizes(
        "function f(a,b,k){ for(let i=0;i<4;i=i+1){ b[i]=a[i]*k; } return b[3]; } \
         let a=[1,2,3,4]; let b=[0,0,0,0]; return f(a,b,3);"
    ));
    // The induction variable is never a broadcast: it changes every iteration,
    // and `is_iv` refuses it before the slot is ever named.
    assert!(!vectorizes(
        "let a=[1,2,3,4]; let b=[0,0,0,0]; for(let i=0;i<4;i=i+1){ b[i]=a[i]+i; } return b[3];"
    ));
    // A scalar whose class is not the lanes': an integer parameter in a double
    // tree goes through an `I32ToF64`, which is not one of the three packed
    // ops, so the tree is refused before the broadcast is reached.
    assert!(!vectorizes(
        "let a=[1.5,2.5,3.5,4.5]; let b=[0.5,0.5,0.5,0.5]; let k=2; \
         for (let i=0;i<4;i=i+1) { b[i]=a[i]*k; } return b[3];"
    ));
}

/// A guarded plan's call site reads the bound back *after* the call, to give
/// the exit block the induction variable's real final value. That read has to
/// come out of the parameter block rather than out of the value's register
/// home: the guard's own reads of the bound are instructions the emitter adds
/// to the preheader, so they are invisible to the liveness analysis, and a
/// value whose interval ends before the call may be homed in a caller-saved
/// register that the call's argument setup overwrites. A zero-length base is
/// the shape that catches it — the guard passes with a bound of zero, the
/// helper returns without running the body, and the recomputed final value is
/// the only thing left that touches the bound.
#[test]
fn a_zero_length_base_does_not_dereference_a_clobbered_bound() {
    let Some(jx) = binary() else { return };

    // The bound read off `a.length` over an empty array: the loop runs zero
    // iterations, and the IV's final value is `max(lo, bound + adj)` = 0.
    let src = "let a=[]; let b=[]; function f(a,b) { for (let i=0;i<a.length;i=i+1) { b[i]=a[i]; } } \
               f(a,b); print(b[0]);";
    let p = plan_of(src);
    assert!(
        matches!(
            p.rt_bound,
            Some(jx_ir::spp_bridge::RuntimeBound {
                src: jx_ir::spp_bridge::BoundSrc::ArrayLen { .. },
                ..
            })
        ),
        "the bound is the element count of a base"
    );
    {
        let _serial = BRIDGE_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let on = run_jx(&jx, src);
        let off = run_jx_with(&jx, src, &[("JX_SPP_OFF", "1")]);
        for (label, run) in [("bridge on", &on), ("bridge off", &off)] {
            assert!(
                matches!(run.outcome, Outcome::Ok),
                "{} did not exit 0: {}",
                label,
                run.describe()
            );
        }
        assert_eq!(on.out(), off.out(), "the bridge changed the answer");
        assert_eq!(on.out(), "undefined", "the scalar arm's answer");
        match run_node(&format!("{}{}", NODE_SHIM, src)) {
            Some(node) => assert_eq!(node.out(), on.out(), "node disagrees"),
            None => eprintln!("node not available, skipping the node comparison"),
        }
    }

    // The same shape with a `Value` bound of zero, and with a non-empty base
    // whose length the guard has to read at run time.
    for src in [
        "let a=[]; let b=[]; let n=0; function f(a,b,n) { for (let i=0;i<n;i=i+1) { b[i]=a[i]; } } \
         f(a,b,n); print(b[0]);",
        "let a=[1,2,3,4,5,6,7,8]; let b=[0,0,0,0,0,0,0,0]; \
         function f(a,b) { for (let i=0;i<a.length;i=i+1) { b[i]=a[i]; } } f(a,b); print(b[7]);",
    ] {
        let _serial = BRIDGE_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let on = run_jx(&jx, src);
        let off = run_jx_with(&jx, src, &[("JX_SPP_OFF", "1")]);
        for (label, run) in [("bridge on", &on), ("bridge off", &off)] {
            assert!(
                matches!(run.outcome, Outcome::Ok),
                "{} did not exit 0 for `{}`: {}",
                label,
                src.replace('\n', " "),
                run.describe()
            );
        }
        assert_eq!(
            on.out(),
            off.out(),
            "the bridge changed the answer for `{}`",
            src.replace('\n', " ")
        );
    }
}
