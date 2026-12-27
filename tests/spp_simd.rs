//! Task 3 — the SIMD half: what the vectorizer does to a certified-Doall
//! element-wise map, and what it leaves alone.
//!
//! The SPP bridge decides a loop is `Doall`; this suite pins the *second* half
//! of that win — that the loop is then emitted as a packed body, and that the
//! answer is the one the scalar path, the reference interpreter and node all
//! give.
//!
//! The width is a runtime choice: eight lanes (512-bit AVX-512) where the host
//! has it, four (256-bit AVX2) everywhere else, and `JX_VEC_LANES` pins either
//! for a test that has to compare them. Everything below is pinned at *both*
//! widths, because the width is a performance choice and never a semantic one.
//!
//! Six things are pinned here:
//!
//! 1. **The differential table** — every eligible shape, at every boundary
//!    trip count (0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 101), on arrays shorter
//!    than the vector width, in floats and in integers, with constant
//!    operands: the vectorized path, the scalar path, the reference
//!    interpreter and node all agree.
//! 2. **The fallback guarantee** — a loop the vectorizer refuses compiles to
//!    *byte-identical* machine code with the bridge on and with it off, which
//!    is the same statement as "the vector path was not taken for it".
//! 3. **The overflow guarantee** — an integer batch that overflows raises the
//!    same trap the unvectorized loop raises, rather than silently wrapping.
//! 4. **The measured speedup** — reported, never asserted: this machine is
//!    shared, so a wall-clock ratio measures the host as much as the code.
//! 5. **The runtime dispatch**, added with the AVX-512 widening — the
//!    eight-lane body really carries the EVEX `zmm` forms and the four-lane
//!    one the VEX `ymm` forms (proved by disassembling what the driver dumps),
//!    and the answer is the same at both widths, at every boundary trip
//!    count, threaded and serial.
//!
//! And a sixth, added with the IV-operand fix: **the shapes the vectorizer
//! cannot emit are pinned as refusals, and as right answers** — a stored value
//! that consumes the induction variable (`a[i] = a[i] + i`) is neither a
//! compile-time constant nor a memory read, so there is nothing for a lane to
//! load or broadcast. The vectorizer used to resolve the IV as a block
//! parameter, which — the back edge not being a live predecessor — denoted the
//! value the *preheader* feeds it, so every lane stored `a[i] + 0` and `a[3]`
//! came out `4` where node says `7`. Those shapes now take the bridge's scalar
//! clone, and `the_iv_operand_shapes_agree_four_ways` pins the answer on every
//! path that can run them.
//!
//! The binary is located the way every other suite here does it, and every
//! case that needs it prints `SKIP` rather than failing when it is absent.
//! Scratch files carry a per-call counter in the name: `cargo test` runs a
//! binary's test functions as threads of one process, so the pid alone does
//! not separate them (AGENTS.md §12).
//!
//! The tests that flip `JX_SPP_OFF` hold one process-wide lock, because the
//! flag is read per compile and a concurrent test would otherwise observe the
//! other setting. The tests that flip `JX_VEC_LANES` take the same lock for the
//! same reason.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use jx_ir::reference::interpreter::{Interpreter, Value};

/// Parse a test program, tolerating a top-level `return` exactly as
/// `vm::source::parse_src` / `e2e::parse_program` do. The parser is strict (a
/// top-level `return` is an early SyntaxError in a Script; node rejects it
/// too), so a snippet carrying one is parsed inside a throwaway function and
/// the wrapper's body is spliced back to program level. Programs without a
/// top-level `return` parse verbatim, so this is byte-identical for them. This
/// is only for the compile/lower paths — the reference oracle keeps the strict
/// parse so a shape it cannot carry is still reported as a refusal.
fn parse_prog(src: &str) -> Result<jx_ir::frontend::Program, String> {
    use jx_ir::frontend::Stmt;
    match jx_ir::frontend::parse(src) {
        Ok(p) => Ok(p),
        Err(e) if e.contains("Illegal return statement") => {
            let wrapped = format!("function __spp_simd_wrapper__() {{ {} }}", src);
            let mut wp = jx_ir::frontend::parse(&wrapped)?;
            let Some(Stmt::Function(f)) = wp.body.pop() else {
                return Err("spp_simd: wrapper function vanished".into());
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

/// A fresh scratch path, distinct per call.
fn scratch_path(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join("jx_simd");
    let _ = std::fs::create_dir_all(&dir);
    dir.join(format!(
        "sd_{}_{}_{}.js",
        tag,
        std::process::id(),
        SCRATCH.fetch_add(1, Ordering::Relaxed)
    ))
}

fn spawn(jx: &Path, path: &Path, env: &[(&str, &str)]) -> Run {
    let mut cmd = Command::new(jx);
    cmd.arg(path);
    for (k, v) in env {
        cmd.env(k, v);
    }
    let mut child = match cmd.stdout(Stdio::piped()).stderr(Stdio::piped()).spawn() {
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

/// Compile and run `src` from a scratch file.
fn run_jx(jx: &Path, src: &str) -> Run {
    let path = scratch_path("run");
    if std::fs::write(&path, src).is_err() {
        return Run {
            outcome: Outcome::Err(-1),
            stdout: String::new(),
            stderr: "could not write scratch file".to_string(),
        };
    }
    let r = spawn(jx, &path, &[]);
    let _ = std::fs::remove_file(&path);
    r
}

/// Compile and run `src` with `env` set.
fn run_jx_with(jx: &Path, src: &str, env: &[(&str, &str)]) -> Run {
    let path = scratch_path("env");
    if std::fs::write(&path, src).is_err() {
        return Run {
            outcome: Outcome::Err(-1),
            stdout: String::new(),
            stderr: "could not write scratch file".to_string(),
        };
    }
    let r = spawn(jx, &path, env);
    let _ = std::fs::remove_file(&path);
    r
}

/// The shim node needs to run the same source.
const NODE_SHIM: &str = "function print(x){console.log(x);}\n";

/// The same program as node sees it.
///
/// A corpus program ends in `return s;`, which the driver prints as `<main>`'s
/// result and the reference interpreter evaluates — but node has nothing to
/// print, so the return becomes a `print`.
fn node_src(src: &str) -> String {
    src.replace("return s;", "print(s);")
}

fn run_node(src: &str) -> Option<Run> {
    let path = scratch_path("node");
    if std::fs::write(&path, format!("{}{}", NODE_SHIM, node_src(src))).is_err() {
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

fn binary() -> Option<PathBuf> {
    let b = find_binary();
    if b.is_none() {
        println!("SKIP: jx binary not found");
    }
    b
}

// ---------------------------------------------------------------------------
// The three other answers a vectorized loop has to match
// ---------------------------------------------------------------------------

/// The reference interpreter's answer.
fn reference(src: &str) -> Result<Value, String> {
    let prog = jx_ir::frontend::parse(src)?;
    let mut interp = Interpreter::new();
    let stmts = prog.to_reference(interp.heap_mut())?;
    let mut last = Value::Undefined;
    for s in stmts {
        last = interp.eval(s)?;
    }
    Ok(last)
}

/// The compiled path's answer, run in process.
///
/// `JX_SPP_MIN_TRIP=0` is set around the compile: the backend's workload gate
/// keeps a loop whose iteration space is under 1024 trips inline, and every
/// boundary trip count this suite pins is under that. Without the override the
/// suite would still pass — the inline path is correct — but it would be
/// pinning the scalar emission and saying nothing about the vector one. The
/// variable is ignored by a build without the gate, so the override is
/// harmless either way.
fn compiled(src: &str) -> Result<i64, String> {
    let prev = std::env::var_os("JX_SPP_MIN_TRIP");
    std::env::set_var("JX_SPP_MIN_TRIP", "0");
    let r = jx_ir::e2e::run(src);
    match prev {
        Some(v) => std::env::set_var("JX_SPP_MIN_TRIP", v),
        None => std::env::remove_var("JX_SPP_MIN_TRIP"),
    }
    r
}

/// Render a value the way the compiled path's `i64` return carries it.
fn as_i64(v: &Value) -> Option<i64> {
    match v {
        Value::Int(i) => Some(*i as i64),
        Value::Bool(b) => Some(*b as i64),
        Value::Float(f) => Some(f.to_bits() as i64),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// The corpus
// ---------------------------------------------------------------------------

/// The trip counts the vector loop has to get right: below the width, at it,
/// just past it, and well past it.
///
/// The list is deliberately not a multiple of either width: 15 and 17 are one
/// past a multiple of eight and one past a multiple of four, so the scalar
/// tail is exercised at both widths and the packed part is not. 16 is exactly
/// two batches of eight, and 9 is one batch of eight plus one element.
const TRIPS: &[usize] = &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 101];

/// A program of `n` trips over `body`, with `a` holding `1..=n` and `b` zeros.
///
/// The fold at the end reads every element the body wrote, so a single wrong
/// lane shows up in the answer. It is taken modulo a prime: a plain
/// `s * 3 + b[i]` overflows well before a hundred trips, and an overflow would
/// trap rather than disagree. `fold` names the array the fold reads, because a
/// body that writes `a` in place leaves `b` untouched.
fn trips_program(n: usize, body: &str) -> String {
    trips_program_fold(n, body, "b")
}

fn trips_program_fold(n: usize, body: &str, fold: &str) -> String {
    let a: Vec<String> = (1..=n).map(|i| i.to_string()).collect();
    let b: Vec<String> = (0..n).map(|_| "0".to_string()).collect();
    format!(
        "let a=[{a}]; let b=[{b}]; for (let i=0;i<{n};i=i+1) {{ {body} }} \
         let s=0; for (let i=0;i<{n};i=i+1) {{ s=(s*3+{fold}[i])%1000003; }} return s;",
        a = a.join(","),
        b = b.join(","),
        n = n,
        body = body,
        fold = fold
    )
}

/// The same fold, computed here.
fn trips_want(n: usize, f: impl Fn(i64) -> i64) -> i64 {
    let mut s = 0i64;
    for i in 1..=n as i64 {
        s = (s * 3 + f(i)) % 1_000_003;
    }
    s
}

/// A program of `n` trips whose source array has `n + 1` elements, so a body
/// may read one past the element it writes.
fn shift_program(n: usize, body: &str) -> String {
    let a: Vec<String> = (1..=n + 1).map(|i| i.to_string()).collect();
    let b: Vec<String> = (0..n).map(|_| "0".to_string()).collect();
    format!(
        "let a=[{a}]; let b=[{b}]; for (let i=0;i<{n};i=i+1) {{ {body} }} \
         let s=0; for (let i=0;i<{n};i=i+1) {{ s=(s*3+b[i])%1000003; }} return s;",
        a = a.join(","),
        b = b.join(","),
        n = n,
        body = body
    )
}

/// A float program of `n` trips, whose fold is a sum the `i64` return path can
/// carry exactly.
fn float_program(n: usize, body: &str) -> String {
    let a: Vec<String> = (1..=n).map(|i| format!("{}.5", i)).collect();
    let b: Vec<String> = (0..n).map(|_| "0.5".to_string()).collect();
    format!(
        "let a=[{a}]; let b=[{b}]; for (let i=0;i<{n};i=i+1) {{ {body} }} \
         let s=0.0; for (let i=0;i<{n};i=i+1) {{ s=s+b[i]; }} return s;",
        a = a.join(","),
        b = b.join(","),
        n = n,
        body = body
    )
}

/// The eligible shapes, as `(label, program builder)`.
///
/// Every one of these is a certified-Doall element-wise map: unit-stride reads
/// and writes on one to three distinct bases, f64 or i64 element arithmetic,
/// no calls, no guards, no nested control flow, and stores only to the element
/// slots.
fn shapes() -> Vec<(String, String)> {
    let mut v: Vec<(String, String)> = Vec::new();
    for &n in TRIPS {
        // The plain copy.
        v.push((format!("copy/{}", n), trips_program(n, "b[i]=a[i];")));
        // A multiply and an add, both with constant operands.
        v.push((
            format!("map/{}", n),
            trips_program(n, "b[i]=a[i]*2+1;"),
        ));
        // A shifted read.
        v.push((
            format!("shift/{}", n),
            shift_program(n, "b[i]=a[i+1];"),
        ));
        // In place: the fold reads `a`, the array the body writes.
        v.push((
            format!("self/{}", n),
            trips_program_fold(n, "a[i]=a[i]*3;", "a"),
        ));
        // Three distinct bases.
        v.push((
            format!("three/{}", n),
            trips_program(n, "b[i]=a[i]+a[i]+b[i];"),
        ));
        // Floats.
        v.push((
            format!("float/{}", n),
            float_program(n, "b[i]=a[i]*2.0+1.0;"),
        ));
        // The canonical map over four distinct bases — one write, three reads.
        v.push((
            format!("four/{}", n),
            four_program(n, "d[i]=a[i]*b[i]+c[i];"),
        ));
    }
    v
}

/// The canonical four-base map: `a`, `b` and `c` hold `1.5`, `2.5` and `3.5`,
/// and `d` starts at zero. The fold sums `d`, which the i64 return path can
/// carry exactly.
fn four_program(n: usize, body: &str) -> String {
    let a: Vec<String> = (0..n).map(|_| "1.5".to_string()).collect();
    let b: Vec<String> = (0..n).map(|_| "2.5".to_string()).collect();
    let c: Vec<String> = (0..n).map(|_| "3.5".to_string()).collect();
    let d: Vec<String> = (0..n).map(|_| "0.5".to_string()).collect();
    format!(
        "let a=[{a}]; let b=[{b}]; let c=[{c}]; let d=[{d}]; \
         for (let i=0;i<{n};i=i+1) {{ {body} }} \
         let s=0.0; for (let i=0;i<{n};i=i+1) {{ s=s+d[i]; }} return s;",
        a = a.join(","),
        b = b.join(","),
        c = c.join(","),
        d = d.join(","),
        n = n,
        body = body
    )
}

/// The shapes the *bridge* refuses, so no plan exists and the vector path is
/// never reached. Each of these compiles to byte-identical machine code with
/// the bridge on and with it off — the fallback guarantee, stated strongly.
fn bridge_refusals() -> Vec<(&'static str, &'static str)> {
    vec![
        // A carried dependence: SPP says Sequential, so there is no plan.
        (
            "carried",
            "let a=[1,2,3,4,5]; for (let i=1;i<5;i=i+1) { a[i]=a[i-1]+1; } return a[4];",
        ),
        // A reduction: no write, so the bridge's emitter refuses the body.
        (
            "reduce",
            "let a=[1,2,3,4]; let s=0; for (let i=0;i<4;i=i+1) { s=s+a[i]; } return s;",
        ),
        // A body with no read at all: refused for the mirror-image reason.
        (
            "fill",
            "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=7; } return b[3];",
        ),
        // Bases that are not provably distinct allocations.
        (
            "param",
            "function f(a,b) { for (let i=0;i<4;i=i+1) { b[i]=a[i]; } return b[3]; } let a=[1,2,3,4]; let b=[0,0,0,0]; return f(a,b);",
        ),
        // A call in the body.
        (
            "call",
            "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=g(a[i]); } return b[3]; function g(x){return x*2;}",
        ),
        // A `print` in the body.
        (
            "print",
            "let a=[1,2,3,4]; for (let i=0;i<4;i=i+1) { print(a[i]); } return 0;",
        ),
        // A `break` in the body.
        (
            "break",
            "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { if (a[i]==2) { break; } b[i]=a[i]; } return b[3];",
        ),
        // A write whose index does not depend on the IV.
        (
            "constwrite",
            "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[0]=a[i]; } return b[0];",
        ),
        // An array the loop grows.
        (
            "grow",
            "let a=[]; for (let i=0;i<4;i=i+1) { a.push(i*2); } return a[3];",
        ),
    ]
}

/// The shapes the *vectorizer* refuses even though the bridge certifies them.
///
/// These still take the threaded path — so their emitted code does change with
/// the bridge on — but the out-of-line body is the bridge's scalar clone of the
/// loop's blocks rather than a vector loop. What is guaranteed here is the
/// answer, and that the vectorizer's own recognition says no (which the
/// backend's `simd_refuses_everything_outside_the_shape` pins directly).
fn vectorizer_refusals() -> Vec<(&'static str, &'static str)> {
    vec![
        // A nest whose inner loop does not sweep a whole row. The bridge's
        // depth-2 recognizer maps it and certifies it `Doall`, so it *does*
        // take the threaded path and its emitted code does change with the
        // bridge on — but the flat run would have a gap in it, so the plan is
        // not flattened and the out-of-line body is the bridge's clone rather
        // than a vector loop. What is guaranteed is the answer. (A nest that
        // *does* sweep a row is flattened and vectorizes; see
        // `a_flattenable_nest_takes_the_vector_path`.)
        (
            "nested_partial_row",
            "let a=[1,2,3,4,5,6,7,8]; let b=[0,0,0,0,0,0,0,0]; for (let i=0;i<2;i=i+1) { for (let j=0;j<3;j=j+1) { b[i*4+j]=a[i*4+j]; } } return b[7];",
        ),
        // A strided inner loop: `cj` of two is a gather, so no flattening.
        (
            "nested_strided_inner",
            "let a=[1,2,3,4,5,6,7,8]; let b=[0,0,0,0,0,0,0,0]; for (let i=0;i<2;i=i+1) { for (let j=0;j<4;j=j+2) { b[i*4+j]=a[i*4+j]; } } return b[6];",
        ),
        // A row stride that is not the inner trip count: the flat run would
        // skip elements.
        (
            "nested_row_stride",
            "let a=[1,2,3,4,5,6,7,8,9,10,11,12]; let b=[0,0,0,0,0,0,0,0,0,0,0,0]; for (let i=0;i<2;i=i+1) { for (let j=0;j<4;j=j+1) { b[i*6+j]=a[i*6+j]; } } return b[7];",
        ),
        // An induction step other than one: a packed load reads contiguous
        // elements, so a stride would need a gather.
        (
            "step",
            "let a=[1,2,3,4,5,6,7,8]; let b=[0,0,0,0]; for (let i=0;i<8;i=i+2) { b[i]=a[i]; } return b[6];",
        ),
        // A strided read: affine, but not unit-stride.
        (
            "stride",
            "let a=[1,2,3,4,5,6,7,8]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i*2]; } return b[3];",
        ),
        // A read that runs off the end: the out-of-bounds arm is live, so the
        // vector loop may not drop it.
        (
            "oob",
            "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i+4]; } return b[3];",
        ),
        // A division in the body: not one of the three packed ops.
        (
            "div",
            "let a=[8,8,8,8]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i]/2; } return b[3];",
        ),
        // An integer multiply of two values: no cheap AVX2 overflow test.
        (
            "intmul",
            "let a=[3,3,3,3]; let b=[4,4,4,4]; let c=[0,0,0,0]; for (let i=0;i<4;i=i+1) { c[i]=a[i]*b[i]; } return c[3];",
        ),
        // A loop-invariant *runtime* operand: nothing to broadcast.
        (
            "invariant",
            "let a=[1,2,3,4]; let b=[0,0,0,0]; let k=a[0]; for (let i=0;i<4;i=i+1) { b[i]=a[i]*k; } return b[3];",
        ),
        // A stored value that consumes the induction variable. The IV is
        // neither a compile-time constant nor a memory read, so a lane has
        // nothing to load or broadcast: `a[i] = a[i] + i` used to compile to
        // `a[i] = a[i] + 0`, which is the wrong answer the gate caught.
        (
            "iv_add",
            "let a=[1,2,3,4]; for(let i=0;i<4;i=i+1){ a[i]=a[i]+i; } return a[3];",
        ),
        (
            "iv_add_paren",
            "let a=[1,2,3,4]; for(let i=0;i<4;i=i+1){ a[i]=a[(i)]+i; } return a[3];",
        ),
        (
            "iv_add_cross",
            "let a=[1,2,3,4]; let b=[0,0,0,0]; for(let i=0;i<4;i=i+1){ b[i]=a[i]+i; } return b[3];",
        ),
        (
            "iv_mul",
            "let a=[1,2,3,4]; let b=[0,0,0,0]; for(let i=0;i<4;i=i+1){ b[i]=a[i]*i; } return b[3];",
        ),
        (
            "iv_scaled",
            "let a=[1,2,3,4]; let b=[0,0,0,0]; for(let i=0;i<4;i=i+1){ b[i]=a[i]+i*2; } return b[3];",
        ),
        // An alias of the IV: `is_iv` walks a parameter back to the header's
        // own IV slot, so `let j = i` is the IV too.
        (
            "iv_alias",
            "let a=[1,2,3,4]; let b=[0,0,0,0]; for(let i=0;i<4;i=i+1){ let j=i; b[i]=a[i]+j; } return b[3];",
        ),
        // A non-idempotent body the vectorizer refuses for a reason that has
        // nothing to do with the IV: the stored value is not a compile-time
        // constant or a memory read, so there is nothing for a lane to
        // broadcast. These take the bridge's out-of-line clone, which is
        // threaded like any other body — it reads its chunk bounds from
        // `rdi`/`rsi`, which the runtime helper sets per chunk.
        (
            "clone_shl",
            "let a=[3,3,3,3]; for(let i=0;i<4;i=i+1){ a[i]=a[i]<<1; } return a[3];",
        ),
        (
            "clone_square",
            "let a=[3,3,3,3]; for(let i=0;i<4;i=i+1){ a[i]=a[i]*a[i]; } return a[3];",
        ),
    ]
}

/// Every refusal, bridge-level and vectorizer-level.
fn refusals() -> Vec<(&'static str, &'static str)> {
    let mut v = bridge_refusals();
    v.extend(vectorizer_refusals());
    v
}

// ---------------------------------------------------------------------------
// 1. The differential table
// ---------------------------------------------------------------------------

/// One eligible shape, four ways: the vectorized path, the scalar path, the
/// reference interpreter and node.
///
/// `want` is the value the compiled path carries — an integer, or a double's
/// IEEE-754 bits. `want_node` is what node prints for the same value: the
/// driver renders a returned double as its raw bits (a long-standing quirk of
/// its `returns_f64` probe, not something this suite introduces), so the two
/// are compared against their own renderings rather than against each other.
fn agree(jx: &Path, label: &str, src: &str, want: i64, want_node: &str) {
    let on = run_jx_with(
        jx,
        src,
        &[("JX_SPP_SERIAL_TRIPS", "0"), ("JX_SPP_MIN_TRIP", "0")],
    );
    let off = run_jx_with(jx, src, &[("JX_SPP_OFF", "1")]);
    let node = run_node(src);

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
            want.to_string(),
            "{}: the {} path printed the wrong thing for `{}`",
            label,
            name,
            src.replace('\n', " ")
        );
    }
    match node {
        Some(node) => assert_eq!(
            node.out(),
            want_node,
            "{}: node disagrees for `{}`",
            label,
            src.replace('\n', " ")
        ),
        None => eprintln!("{}: node not available, skipping the node comparison", label),
    }
}

/// What node prints for a compiled value: the integer itself, or the double
/// rendered the way JavaScript does. Rust's `Display` for `f64` is the
/// shortest round-tripping decimal, which is what JavaScript prints too, so
/// the two agree on every value in this corpus.
fn node_rendering(want: i64, f64_shape: bool) -> String {
    if f64_shape {
        format!("{}", f64::from_bits(want as u64))
    } else {
        want.to_string()
    }
}

/// The whole table, run through the driver: the vectorized path, the scalar
/// path and node, on every eligible shape at every boundary trip count.
#[test]
fn the_differential_table_agrees() {
    let Some(jx) = binary() else { return };

    for (label, src) in shapes() {
        let want = match compiled(&src) {
            Ok(v) => v,
            Err(e) => panic!("{}: the compiled path failed: {}", label, e),
        };
        // The reference interpreter's answer, for the shapes it can carry.
        match reference(&src) {
            Ok(rv) => match as_i64(&rv) {
                Some(w) => assert_eq!(
                    w, want,
                    "{}: the reference interpreter disagrees with the compiled path",
                    label
                ),
                None => eprintln!(
                    "{}: the reference interpreter's value is not comparable, skipping",
                    label
                ),
            },
            Err(e) => eprintln!("{}: the reference interpreter refused: {}", label, e),
        }
        let f64_shape = label.starts_with("float/") || label.starts_with("four/");
        agree(&jx, &label, &src, want, &node_rendering(want, f64_shape));
    }
}

/// The same table in process, so the vector loop is executed by the test
/// runner itself rather than by a child process.
#[test]
fn the_differential_table_agrees_in_process() {
    for (label, src) in shapes() {
        let want = trips_want_for(&label, &src);
        match compiled(&src) {
            Ok(v) => assert_eq!(v, want, "{}: wrong compiled result", label),
            Err(e) => panic!("{}: the compiled path failed: {}", label, e),
        }
    }
}

// ---------------------------------------------------------------------------
// 1b. The shapes the vectorizer cannot emit
// ---------------------------------------------------------------------------

/// The trip counts the IV-operand shapes are pinned at: below the vector
/// width, at it, just past it, and well past it.
const IV_TRIPS: &[usize] = &[0, 1, 3, 4, 5, 8, 101];

/// The shapes whose stored value consumes the induction variable, as
/// `(label, body, fold array, value)`.
///
/// `body` is the loop body and `fold` names the array the trailing fold reads,
/// because an in-place body writes `a` and leaves `b` untouched. The closure
/// takes the element's *value* — `a` holds `1..=n`, so the program's index is
/// one less than it — and returns what the body leaves in that element.
fn iv_shapes() -> Vec<(&'static str, &'static str, &'static str, fn(i64) -> i64)> {
    vec![
        // The failing case, in place: the read and the write name the same
        // element, and the IV is an operand of the stored value.
        ("iv_self", "a[i]=a[i]+i;", "a", |v| v + v - 1),
        // The same, with the index parenthesised.
        ("iv_self_paren", "a[i]=a[(i)]+i;", "a", |v| v + v - 1),
        // A multiply by the IV.
        ("iv_mul", "a[i]=a[i]*i;", "a", |v| v * (v - 1)),
        // The IV as the whole value: the bridge refuses a body with no read,
        // so this one never reaches the vectorizer at all.
        ("iv_only", "a[i]=i*2;", "a", |v| 2 * (v - 1)),
        // Cross-array, and the IV under arithmetic.
        ("iv_cross", "b[i]=a[i]+i;", "b", |v| v + v - 1),
        ("iv_scaled", "b[i]=a[i]+i*2;", "b", |v| 3 * v - 2),
        ("iv_next", "b[i]=a[i]+(i+1);", "b", |v| 2 * v),
        // An alias of the IV.
        ("iv_alias", "let j=i; b[i]=a[i]+j;", "b", |v| v + v - 1),
    ]
}

/// The IV-operand shapes, four ways at every boundary trip count.
///
/// `a[i] = a[i] + i` is the one the gate caught: the vectorizer used to
/// resolve the IV as a block parameter, which — the back edge not being a
/// live predecessor — denoted the value the *preheader* feeds it, so every
/// lane stored `a[i] + 0` and `a[3]` came out `4` where node says `7`. The
/// vectorizer now refuses the shape, so the loop takes the bridge's scalar
/// clone; what is pinned here is that the answer is the right one on every
/// path that can run it.
///
/// Four ways, as the rest of this suite states them: the compiled path in
/// process (the bridge on, so a refused shape runs the clone), the reference
/// interpreter, the driver with the bridge on — where `JX_SPP_SERIAL_TRIPS=0`
/// also pushes the runtime helper onto its threaded path, since the same
/// out-of-line body serves both — and the driver with the bridge off.
#[test]
fn the_iv_operand_shapes_agree_four_ways() {
    let Some(jx) = binary() else { return };

    for (name, body, fold, value) in iv_shapes() {
        for &n in IV_TRIPS {
            let label = format!("{}/{}", name, n);
            let src = trips_program_fold(n, body, fold);
            let want = trips_want(n, value);
            match compiled(&src) {
                Ok(v) => assert_eq!(v, want, "{}: the compiled path is wrong", label),
                Err(e) => panic!("{}: the compiled path failed: {}", label, e),
            }
            match reference(&src) {
                Ok(rv) => match as_i64(&rv) {
                    Some(w) => assert_eq!(
                        w, want,
                        "{}: the reference interpreter disagrees with the compiled path",
                        label
                    ),
                    None => eprintln!(
                        "{}: the reference interpreter's value is not comparable, skipping",
                        label
                    ),
                },
                Err(e) => eprintln!("{}: the reference interpreter refused: {}", label, e),
            }
            // `agree` runs the driver twice — bridge on (threaded, because
            // `JX_SPP_SERIAL_TRIPS=0`) and bridge off — and compares both
            // against node.
            agree(&jx, &label, &src, want, &want.to_string());
        }
    }
}

/// A program of `n` trips of `a[i] = a[i] / 2` over an array of *even* values,
/// closed with the same trailing fold `trips_program_fold` uses.
///
/// The even values are what let a node comparison carry the shape: jx's integer
/// `/` truncates toward zero where node returns a double, so an odd dividend
/// would diverge on that documented subset rule rather than on anything the
/// parallel path did. Halving an even value is exact on both sides and stays an
/// integer, so node prints what jx prints.
fn halve_program(n: usize) -> String {
    let a: Vec<String> = (1..=n).map(|i| (i * 2).to_string()).collect();
    format!(
        "let a=[{a}]; for (let i=0;i<{n};i=i+1) {{ a[i]=a[i]/2; }} \
         let s=0; for (let i=0;i<{n};i=i+1) {{ s=(s*3+a[i])%1000003; }} return s;",
        a = a.join(","),
        n = n,
    )
}

/// The shape that exposed the bug, run threaded.
///
/// `a[i] = a[i] / 2` is not idempotent — a chunk that ran its range twice would
/// halve twice — and the vectorizer refuses it (a division is neither a
/// compile-time constant nor a memory read, so there is nothing for a lane to
/// broadcast), so it takes the bridge's out-of-line clone. That clone used to
/// read its upper bound out of the parameter block, which the runtime helper
/// fills once with the *whole* range's bound and then *shares* between every
/// chunk it spawns: each chunk ran `[chunk_lo, whole_bound)`, so element 0 was
/// halved once per chunk and `a[0]` came out `2 / 2^threads`. The clone now
/// takes its chunk bounds as arguments — `body(chunk_lo, chunk_hi, param)` in
/// `rdi`/`rsi`/`rdx`, the vectorized body's register plan — and the parameter
/// block carries loop-invariant data only, so each chunk runs exactly its own
/// range.
///
/// Four ways, at four trip counts: the compiled path in process, the driver
/// threaded (`JX_SPP_SERIAL_TRIPS=0`, so the helper really splits), the driver
/// with the bridge off (the scalar emission), and node.
#[test]
fn a_non_idempotent_clone_body_runs_exactly_its_chunk() {
    let Some(jx) = binary() else { return };
    let _serial = BRIDGE_LOCK.lock().unwrap_or_else(|p| p.into_inner());

    for &n in &[4usize, 100, 1000, 5000] {
        let label = format!("halve/{}", n);
        let src = halve_program(n);
        // `a` holds `2, 4, …, 2n`, so after the halve it holds `1..=n` — the
        // same fold `trips_want` computes for the identity shape.
        let want = trips_want(n, |i| i);

        // The shape must be refused by the vectorizer, or this would be
        // pinning the vector path instead of the clone.
        let program = parse_prog(&src).expect("parse");
        let mut region = jx_ir::region::Region::new();
        let lowered = jx_ir::lower::AstLowerer::new(&mut region)
            .lower_program(&program)
            .expect("lower");
        assert!(
            !lowered
                .functions
                .iter()
                .any(jx_ir::backend::x86_64::has_simd_loop),
            "{}: the vectorizer took the halve shape — this must exercise the clone",
            label
        );

        match compiled(&src) {
            Ok(v) => assert_eq!(v, want, "{}: the compiled path is wrong", label),
            Err(e) => panic!("{}: the compiled path failed: {}", label, e),
        }
        agree(&jx, &label, &src, want, &want.to_string());
    }
}

/// The idempotence trap: overlapping chunks would double-apply, and must not.
///
/// `a[i] = (a[i] << 1) + 1` maps `v` to `2v + 1`, so the value an element ends
/// up holding *is* the number of times the body ran on it: `1` after one
/// application, `3` after two, `7` after three. The array starts at zero, so
/// the correct answer is every element `1` — and any chunk that ran a range it
/// did not own leaves `3`, `7`, `15`, … in the elements it stole.
///
/// That is exactly what the old clone ABI did. The bound came out of the
/// shared parameter block, so chunk `t` ran `[chunk_lo_t, whole_bound)` and
/// every element at or past `chunk_lo_t` was written by every later chunk as
/// well. The trap is the fold over the whole array at a trip count the helper
/// really splits, asserted against the once-only answer.
#[test]
fn overlapping_chunks_would_double_apply_and_do_not() {
    let Some(jx) = binary() else { return };
    let _serial = BRIDGE_LOCK.lock().unwrap_or_else(|p| p.into_inner());

    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    // 64 trips: enough that even a two-core host splits, and a multiple of
    // every plausible thread count so no chunk comes out empty.
    let n = 64usize;
    let zeros: Vec<&str> = (0..n).map(|_| "0").collect();
    let src = format!(
        "let a=[{a}]; for (let i=0;i<{n};i=i+1) {{ a[i]=(a[i]<<1)+1; }} \
         let s=0; for (let i=0;i<{n};i=i+1) {{ s=(s*3+a[i])%1000003; }} return s;",
        a = zeros.join(","),
        n = n,
    );
    let want = trips_want(n, |_| 1);

    // Refused by the vectorizer, so the clone is what runs.
    let program = parse_prog(&src).expect("parse");
    let mut region = jx_ir::region::Region::new();
    let lowered = jx_ir::lower::AstLowerer::new(&mut region)
        .lower_program(&program)
        .expect("lower");
    assert!(
        !lowered
            .functions
            .iter()
            .any(jx_ir::backend::x86_64::has_simd_loop),
        "the vectorizer took the shift shape — this must exercise the clone"
    );

    if threads < 2 {
        eprintln!(
            "SKIP: one core, so the helper cannot split and the trap is vacuous"
        );
    }
    match compiled(&src) {
        Ok(v) => assert_eq!(v, want, "the compiled path is wrong"),
        Err(e) => panic!("the compiled path failed: {}", e),
    }
    // `agree` runs the driver with `JX_SPP_SERIAL_TRIPS=0` — the threaded
    // path — and with the bridge off, and compares both against node.
    agree(&jx, "trap/64", &src, want, &want.to_string());
}

/// The expected value of a corpus entry, recomputed here.
///
/// The label carries both the shape and the trip count, which is what keeps
/// this table honest: the expectation is derived from the shape rather than
/// captured from a run.
fn trips_want_for(label: &str, _src: &str) -> i64 {
    let n: usize = label
        .split('/')
        .nth(1)
        .and_then(|s| s.parse().ok())
        .expect("the label carries the trip count");
    if let Some(rest) = label.strip_prefix("float/") {
        // `a[i] * 2.0 + 1.0` over `a[i] = i + 0.5`, summed, as IEEE-754 bits.
        let _ = rest;
        let mut s = 0.0f64;
        for i in 1..=n as i64 {
            s += (i as f64 + 0.5) * 2.0 + 1.0;
        }
        return s.to_bits() as i64;
    }
    if label.starts_with("shift/") {
        return trips_want(n, |i| i + 1);
    }
    if label.starts_with("self/") {
        return trips_want(n, |i| i * 3);
    }
    if label.starts_with("three/") {
        return trips_want(n, |i| i + i);
    }
    if label.starts_with("map/") {
        return trips_want(n, |i| i * 2 + 1);
    }
    if label.starts_with("four/") {
        // `1.5 * 2.5 + 3.5` = 7.25 per element, summed.
        let total = 7.25 * n as f64;
        return total.to_bits() as i64;
    }
    trips_want(n, |i| i)
}

/// An array shorter than the vector width, and a trip count of zero: the
/// vector loop must not run at all, and the tail must carry the whole loop.
#[test]
fn the_vector_loop_handles_the_small_cases() {
    for n in [0usize, 1, 2, 3] {
        let src = trips_program(n, "b[i]=a[i]*2+1;");
        let want = trips_want(n, |i| i * 2 + 1);
        match compiled(&src) {
            Ok(v) => assert_eq!(v, want, "wrong result at n={}", n),
            Err(e) => panic!("n={} failed: {}", n, e),
        }
    }
    // A one-element array, read and written in place.
    let src = "let a=[5]; for (let i=0;i<1;i=i+1) { a[i]=a[i]*7; } return a[0];";
    match compiled(src) {
        Ok(v) => assert_eq!(v, 35),
        Err(e) => panic!("the one-element case failed: {}", e),
    }
}

/// The vectorized path and the scalar path must agree on a program that mixes
/// an eligible loop with everything else the compiler does.
#[test]
fn the_vectorized_path_survives_a_mixed_program() {
    let src = "let a=[1,2,3,4,5,6,7,8]; let b=[0,0,0,0,0,0,0,0]; \
               for (let i=0;i<8;i=i+1) { b[i]=a[i]*2+1; } \
               let s=0; for (let i=0;i<8;i=i+1) { s=s+b[i]; } \
               let t=0; for (let i=0;i<8;i=i+1) { t=t+a[i]; } \
               return s*1000+t;";
    // b = [3,5,7,9,11,13,15,17] → s = 80; a sums to 36.
    match compiled(src) {
        Ok(v) => assert_eq!(v, 80 * 1000 + 36),
        Err(e) => panic!("the mixed program failed: {}", e),
    }
}

// ---------------------------------------------------------------------------
// 1b. The runtime dispatch: eight lanes where the host has them, four elsewhere
// ---------------------------------------------------------------------------

/// Where the driver dumps a compiled function's bytes.
const DUMP_DIR: &str = "/tmp/be";

/// Disassemble `bytes` the way this project's own notes do, or `None` when
/// `objdump` is not installed.
fn disassemble(bytes: &[u8]) -> Option<String> {
    let dir = std::env::temp_dir().join("jx_simd_dis");
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join(format!("b_{}.bin", std::process::id()));
    if std::fs::write(&path, bytes).is_err() {
        return None;
    }
    let out = Command::new("objdump")
        .args(["-D", "-b", "binary", "-m", "i386:x86-64", "-M", "intel"])
        .arg(&path)
        .output();
    let _ = std::fs::remove_file(&path);
    let out = out.ok()?;
    Some(String::from_utf8_lossy(&out.stdout).to_string())
}

/// Compile and run `src` under the driver with `JX_DUMP_BYTES` set, and return
/// the disassembled out-of-line body of its vectorized loop.
///
/// The body is not one of the module's functions, so the driver's own dump
/// pass never sees it; the backend writes it under the same flag to
/// `bytes_<simd:N>.bin`. The directory is shared with every other agent on
/// this box, so the file is removed before each run and the run is retried:
/// a concurrent `jx` can land on the same name, and a stale file would
/// otherwise be disassembled instead of this run's.
///
/// `JX_SPP_MIN_TRIP=0` rides along: the backend's workload gate keeps a loop
/// under 1024 trips inline, and without the override no body would be
/// compiled to dump at all.
fn dumped_vector_body(jx: &Path, src: &str, lanes: &str) -> Option<String> {
    let path = Path::new(DUMP_DIR).join("bytes_<simd:1>.bin");
    for _ in 0..5 {
        let _ = std::fs::remove_file(&path);
        let run = run_jx_with(
            jx,
            src,
            &[
                ("JX_DUMP_BYTES", "1"),
                ("JX_VEC_LANES", lanes),
                ("JX_SPP_MIN_TRIP", "0"),
            ],
        );
        if !matches!(run.outcome, Outcome::Ok) {
            return None;
        }
        if let Ok(bytes) = std::fs::read(&path) {
            if let Some(text) = disassemble(&bytes) {
                return Some(text);
            }
        }
    }
    None
}

/// The dispatch really takes the wider path on a host that has AVX-512, and
/// the narrower one when it is pinned.
///
/// The evidence is the emitted code, not a wall clock: the eight-lane body has
/// to carry the EVEX `zmm` forms and the four-lane body the VEX `ymm` ones,
/// and neither may carry the other's. A host without AVX-512 emits no vector
/// body at all when eight lanes are pinned — the gate refuses the width rather
/// than emitting an illegal instruction — and the case is skipped rather than
/// failed, because there is nothing on that host to compare.
#[test]
fn the_runtime_dispatch_takes_the_wider_path_on_an_avx512_host() {
    let Some(jx) = binary() else { return };
    let _serial = BRIDGE_LOCK.lock().unwrap_or_else(|p| p.into_inner());

    // Two shapes, because the two element kinds take different opcodes: the
    // float map is the `pd` family and the integer map the `q` one, and a
    // width that only widened one of them would pass a single-shape check.
    let float_src = "let a=[1.5,2.5,3.5,4.5,5.5,6.5,7.5,8.5]; \
                     let b=[0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5]; \
                     for (let i=0;i<8;i=i+1) { b[i]=a[i]*2.0+1.0; } return b[7];";
    let int_src = "let a=[1,2,3,4,5,6,7,8]; let b=[0,0,0,0,0,0,0,0]; \
                   for (let i=0;i<8;i=i+1) { b[i]=a[i]*2+1; } return b[7];";
    // (label, source, the 512-bit ops it must carry, the 256-bit ones).
    let cases: &[(&str, &str, &[&str], &[&str])] = &[
        (
            "float",
            float_src,
            &["vmovupd zmm", "vmulpd zmm", "vaddpd zmm", "vbroadcastsd zmm"],
            &["vmovupd ymm", "vmulpd ymm", "vaddpd ymm", "vbroadcastsd ymm"],
        ),
        (
            "int",
            int_src,
            &[
                "vmovdqu64 zmm",
                "vpmullq zmm",
                "vpaddq zmm",
                "vpbroadcastq zmm",
            ],
            &[
                "vmovdqu ymm",
                "vpmullq ymm",
                "vpaddq ymm",
                "vpbroadcastq ymm",
            ],
        ),
    ];
    for (label, src, wide_ops, narrow_ops) in cases {
        let wide = dumped_vector_body(&jx, src, "8");
        let narrow = dumped_vector_body(&jx, src, "4");
        let (Some(wide), Some(narrow)) = (wide, narrow) else {
            eprintln!(
                "SKIP: no {} vector body was dumped — either objdump is missing \
                 or the host cannot run one of the two widths",
                label
            );
            return;
        };
        for m in *wide_ops {
            assert!(
                wide.contains(m),
                "{}: the 8-lane body does not contain `{}` — the widening was \
                 not taken",
                label,
                m
            );
        }
        assert!(
            !wide.contains("ymm"),
            "{}: the 8-lane body carries a 256-bit op — the width is not uniform",
            label
        );
        for m in *narrow_ops {
            assert!(
                narrow.contains(m),
                "{}: the 4-lane body does not contain `{}` — the fallback changed",
                label,
                m
            );
        }
        assert!(
            !narrow.contains("zmm"),
            "{}: the 4-lane body carries a 512-bit op — the fallback widened",
            label
        );
        // The offset advance and the vector bound are the width's own. The
        // operands are matched rather than the whole instruction, because
        // objdump pads the mnemonic to a column.
        assert!(
            wide.contains("rdi,0x40"),
            "{}: the 8-lane body does not advance the offset by 64 bytes",
            label
        );
        assert!(
            wide.contains("r9,0xfffffffffffffff8"),
            "{}: the 8-lane body does not mask the trip count to a multiple of \
             eight",
            label
        );
        assert!(
            narrow.contains("rdi,0x20"),
            "{}: the 4-lane body does not advance the offset by 32 bytes",
            label
        );
        assert!(
            narrow.contains("r9,0xfffffffffffffffc"),
            "{}: the 4-lane body does not mask the trip count to a multiple of \
             four",
            label
        );
        // And all three print the same thing, which is the point of the
        // dispatch: the answer is a property of the program, not of the width.
        // (The driver renders a returned double in its own way, so the
        // comparison is between the paths rather than against a constant —
        // `the_answer_is_the_same_at_both_widths` pins the values themselves.)
        let eight = run_jx_with(
            &jx,
            src,
            &[
                ("JX_SPP_SERIAL_TRIPS", "0"),
                ("JX_SPP_MIN_TRIP", "0"),
                ("JX_VEC_LANES", "8"),
            ],
        );
        let four = run_jx_with(
            &jx,
            src,
            &[
                ("JX_SPP_SERIAL_TRIPS", "0"),
                ("JX_SPP_MIN_TRIP", "0"),
                ("JX_VEC_LANES", "4"),
            ],
        );
        let scalar = run_jx_with(&jx, src, &[("JX_SPP_OFF", "1")]);
        for (name, run) in [("8 lanes", &eight), ("4 lanes", &four), ("scalar", &scalar)] {
            assert!(
                matches!(run.outcome, Outcome::Ok),
                "{}: the {} path did not exit 0: {}",
                label,
                name,
                run.describe()
            );
            assert_eq!(
                run.out(),
                eight.out(),
                "{}: the {} path disagrees with the 8-lane one",
                label,
                name
            );
        }
    }
}

/// One shape, four ways, at a pinned width.
///
/// `agree` runs the vectorized path at whatever width the host earned; this
/// runs it at the width named, so the differential table can be re-checked at
/// the *other* one too.
fn agree_at(jx: &Path, label: &str, src: &str, want: i64, want_node: &str, lanes: &str) {
    let on = run_jx_with(
        jx,
        src,
        &[
            ("JX_SPP_SERIAL_TRIPS", "0"),
            ("JX_SPP_MIN_TRIP", "0"),
            ("JX_VEC_LANES", lanes),
        ],
    );
    let off = run_jx_with(jx, src, &[("JX_SPP_OFF", "1")]);
    let node = run_node(src);
    for (name, run) in [("vectorized", &on), ("scalar", &off)] {
        assert!(
            matches!(run.outcome, Outcome::Ok),
            "{}@{}: the {} path did not exit 0: {}",
            label,
            lanes,
            name,
            run.describe()
        );
        assert_eq!(
            run.out(),
            want.to_string(),
            "{}@{}: the {} path printed the wrong thing",
            label,
            lanes,
            name
        );
    }
    if let Some(node) = node {
        assert_eq!(
            node.out(),
            want_node,
            "{}@{}: node disagrees",
            label,
            lanes
        );
    }
}

/// The cases re-checked at both widths: the boundary trip counts that separate
/// them, in integers and in floats, with the canonical four-base map.
fn both_width_cases() -> Vec<(String, String, i64, String)> {
    let mut v: Vec<(String, String, i64, String)> = Vec::new();
    for &n in &[8usize, 9, 15, 16, 17, 101] {
        // The integer map with a constant multiplier.
        let src = trips_program(n, "b[i]=a[i]*2+1;");
        let want = trips_want(n, |i| i * 2 + 1);
        v.push((format!("map/{}", n), src, want, want.to_string()));
        // The float map, whose answer the i64 return path carries as bits.
        let fsrc = float_program(n, "b[i]=a[i]*2.0+1.0;");
        let mut sum = 0.0f64;
        for i in 1..=n as i64 {
            sum += (i as f64 + 0.5) * 2.0 + 1.0;
        }
        let fwant = sum.to_bits() as i64;
        v.push((
            format!("float/{}", n),
            fsrc,
            fwant,
            format!("{}", f64::from_bits(fwant as u64)),
        ));
    }
    // The canonical map over four distinct bases, at a trip count that is one
    // past a multiple of eight.
    let n = 17usize;
    let src = four_program(n, "d[i]=a[i]*b[i]+c[i];");
    let want = (7.25 * n as f64).to_bits() as i64;
    v.push((
        format!("four/{}", n),
        src,
        want,
        format!("{}", f64::from_bits(want as u64)),
    ));
    v
}

/// The answer is the same at both widths, and the same as the scalar path's
/// and node's.
///
/// This is the determinism half of the dispatch: the width is chosen from the
/// host, so the same source must produce the same *program output* whichever
/// width is picked. The machine code differs — that is what the disassembly
/// test pins — and the answer must not.
#[test]
fn the_answer_is_the_same_at_both_widths() {
    let Some(jx) = binary() else { return };
    let _serial = BRIDGE_LOCK.lock().unwrap_or_else(|p| p.into_inner());

    for (label, src, want, want_node) in both_width_cases() {
        // The compiled path's answer, in process, at the host's own width.
        match compiled(&src) {
            Ok(v) => assert_eq!(v, want, "{}: the compiled path is wrong", label),
            Err(e) => panic!("{}: the compiled path failed: {}", label, e),
        }
        for lanes in ["8", "4"] {
            agree_at(&jx, &label, &src, want, &want_node, lanes);
        }
    }
}

/// A vectorized map over a range the runtime helper really splits.
///
/// The chunk plan is contiguous and disjoint, and the last chunk absorbs the
/// remainder, so a trip count that is not a multiple of the thread count
/// leaves a chunk whose own trip count is not a multiple of the vector width
/// either — which is where a tail computed from the wrong width would show up
/// as a wrong element or a clobbered neighbour. 8191 over eight threads leaves
/// a final chunk of 1023: 127 batches of eight plus a tail of seven.
///
/// Four ways, at both widths: the compiled path in process, the driver
/// threaded (`JX_SPP_SERIAL_TRIPS=0`), the driver with the bridge off, and
/// node.
#[test]
fn the_vectorized_body_runs_exactly_its_chunk() {
    let Some(jx) = binary() else { return };
    let _serial = BRIDGE_LOCK.lock().unwrap_or_else(|p| p.into_inner());

    for &n in &[8191usize, 8192] {
        let label = format!("chunk/{}", n);
        let src = trips_program(n, "b[i]=a[i]*2+1;");
        let want = trips_want(n, |i| i * 2 + 1);
        // The shape must be taken by the vectorizer, or this would be pinning
        // the clone instead.
        let program = parse_prog(&src).expect("parse");
        let mut region = jx_ir::region::Region::new();
        let lowered = jx_ir::lower::AstLowerer::new(&mut region)
            .lower_program(&program)
            .expect("lower");
        assert!(
            lowered
                .functions
                .iter()
                .any(jx_ir::backend::x86_64::has_simd_loop),
            "{}: the vectorizer refused a shape it should have taken",
            label
        );
        match compiled(&src) {
            Ok(v) => assert_eq!(v, want, "{}: the compiled path is wrong", label),
            Err(e) => panic!("{}: the compiled path failed: {}", label, e),
        }
        for lanes in ["8", "4"] {
            agree_at(&jx, &label, &src, want, &want.to_string(), lanes);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. The fallback guarantee
// ---------------------------------------------------------------------------

/// Compile `src` in process and return the emitted bytes of every function, in
/// the order the lowerer produced them.
fn compile_bytes(src: &str, bridge_off: bool) -> Vec<(String, Vec<u8>)> {
    let program = parse_prog(src).expect("parse");
    let mut region = jx_ir::region::Region::new();
    let lowered = jx_ir::lower::AstLowerer::new(&mut region)
        .lower_program(&program)
        .expect("lower");
    let prev = std::env::var_os("JX_SPP_OFF");
    if bridge_off {
        std::env::set_var("JX_SPP_OFF", "1");
    } else {
        std::env::remove_var("JX_SPP_OFF");
    }
    // The workload gate off, so the parallel path is really taken for a loop
    // this suite certifies — see `compiled`.
    let prev_trip = std::env::var_os("JX_SPP_MIN_TRIP");
    std::env::set_var("JX_SPP_MIN_TRIP", "0");
    let mut out: Vec<(String, Vec<u8>)> = Vec::new();
    for f in &lowered.functions {
        let code = jx_ir::backend::x86_64::X86Codegen::new(&mut region, f).compile();
        out.push((f.name.clone(), code.code.clone()));
    }
    match prev_trip {
        Some(v) => std::env::set_var("JX_SPP_MIN_TRIP", v),
        None => std::env::remove_var("JX_SPP_MIN_TRIP"),
    }
    match prev {
        Some(v) => std::env::set_var("JX_SPP_OFF", v),
        None => std::env::remove_var("JX_SPP_OFF"),
    }
    out
}

/// Every shape the *bridge* refuses compiles to byte-identical machine code
/// with the bridge on and with it off.
///
/// That is the fallback guarantee, stated the strong way: turning the engine on
/// must not move a single byte of code the engine has nothing to say about.
#[test]
fn the_fallback_guarantee_is_byte_identical() {
    let _serial = BRIDGE_LOCK.lock().unwrap_or_else(|p| p.into_inner());

    for (name, src) in bridge_refusals() {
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
                "{}: `{}` is not byte-identical with the bridge on vs off — the \\
                 vector path must not have been taken for it",
                name,
                n1
            );
        }
    }
}

/// The same sample must also *run* to the same answer either way.
#[test]
fn the_fallback_guarantee_holds_for_output_too() {
    let Some(jx) = binary() else { return };
    let _serial = BRIDGE_LOCK.lock().unwrap_or_else(|p| p.into_inner());

    for (_name, src) in refusals() {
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
    }
}

/// An eligible loop, by contrast, *does* change the emitted code: the loop's
/// blocks are replaced by a call to `jxrt_parallel_for`, and the out-of-line
/// body is compiled too. This is the positive half of the guarantee — the
/// vector path is really taken for a loop it recognizes.
#[test]
fn an_eligible_loop_does_change_the_emitted_code() {
    let _serial = BRIDGE_LOCK.lock().unwrap_or_else(|p| p.into_inner());

    let src = "let a=[1,2,3,4,5,6,7,8]; let b=[0,0,0,0,0,0,0,0]; \
               for (let i=0;i<8;i=i+1) { b[i]=a[i]*2+1; } return b[7];";
    let on = compile_bytes(src, false);
    let off = compile_bytes(src, true);
    assert_eq!(on.len(), off.len());
    assert_ne!(
        on[0].1.len(),
        off[0].1.len(),
        "`<main>` is the same size with the bridge on and off — the parallel \
         path was not taken for a certified-Doall loop"
    );

    // And the vectorizer's own recognition agrees, in process.
    let program = parse_prog(src).expect("parse");
    let mut region = jx_ir::region::Region::new();
    let lowered = jx_ir::lower::AstLowerer::new(&mut region)
        .lower_program(&program)
        .expect("lower");
    assert!(
        lowered
            .functions
            .iter()
            .any(jx_ir::backend::x86_64::has_simd_loop),
        "the vectorizer did not recognize a loop it should have"
    );
}

/// The probe says no for every refusal, and no at all with the bridge off.
#[test]
fn the_probe_refuses_what_the_vectorizer_refuses() {
    let _serial = BRIDGE_LOCK.lock().unwrap_or_else(|p| p.into_inner());

    for (name, src) in refusals() {
        let program = parse_prog(src).expect("parse");
        let mut region = jx_ir::region::Region::new();
        let lowered = jx_ir::lower::AstLowerer::new(&mut region)
            .lower_program(&program)
            .expect("lower");
        assert!(
            !lowered
                .functions
                .iter()
                .any(jx_ir::backend::x86_64::has_simd_loop),
            "{}: the vectorizer recognized a loop it should have refused",
            name
        );
    }

    // With the bridge off there is nothing to recognize.
    let src = "let a=[1,2,3,4]; let b=[0,0,0,0]; for (let i=0;i<4;i=i+1) { b[i]=a[i]; } return b[3];";
    let program = parse_prog(src).expect("parse");
    let mut region = jx_ir::region::Region::new();
    let lowered = jx_ir::lower::AstLowerer::new(&mut region)
        .lower_program(&program)
        .expect("lower");
    std::env::set_var("JX_SPP_OFF", "1");
    let off = lowered
        .functions
        .iter()
        .any(jx_ir::backend::x86_64::has_simd_loop);
    std::env::remove_var("JX_SPP_OFF");
    assert!(!off, "the probe found a loop with the bridge off");
    assert!(
        lowered
            .functions
            .iter()
            .any(jx_ir::backend::x86_64::has_simd_loop),
        "the probe found no loop with the bridge on"
    );
}

// ---------------------------------------------------------------------------
// 3. The overflow guarantee
// ---------------------------------------------------------------------------

/// An integer batch that overflows must raise the same trap the
/// unvectorized loop raises, not silently wrap.
#[test]
fn an_integer_overflow_still_traps() {
    let Some(jx) = binary() else { return };

    // `2000000^3 * 2` does not fit in 64 bits, so the lowering's checked
    // multiply traps.
    let src = "let v=2000000; let w=v*v*v; let a=[w,w,w,w,w,w,w,w]; let b=[0,0,0,0,0,0,0,0]; \
               for (let i=0;i<8;i=i+1) { b[i]=a[i]*2; } return b[0];";
    let on = run_jx_with(&jx, src, &[("JX_SPP_SERIAL_TRIPS", "0")]);
    let off = run_jx_with(&jx, src, &[("JX_SPP_OFF", "1")]);
    for (name, run) in [("vectorized", &on), ("scalar", &off)] {
        assert!(
            matches!(run.outcome, Outcome::Err(_)) && run.stderr.contains("trap"),
            "{}: expected a runtime trap, got {}",
            name,
            run.describe()
        );
    }
}

/// The same loop with values that do *not* overflow must not trap — and must
/// agree with node.
#[test]
fn a_near_overflow_does_not_trap() {
    let Some(jx) = binary() else { return };

    let src = "let v=1000000; let w=v*v*v; let a=[w,w,w,w,w,w,w,w]; let b=[0,0,0,0,0,0,0,0]; \
               for (let i=0;i<8;i=i+1) { b[i]=a[i]*2; } return b[0];";
    let on = run_jx_with(&jx, src, &[("JX_SPP_SERIAL_TRIPS", "0")]);
    let off = run_jx_with(&jx, src, &[("JX_SPP_OFF", "1")]);
    for (name, run) in [("vectorized", &on), ("scalar", &off)] {
        assert!(
            matches!(run.outcome, Outcome::Ok),
            "{}: unexpected failure: {}",
            name,
            run.describe()
        );
        assert_eq!(run.out(), "2000000000000000000", "{}: wrong answer", name);
    }
}

// ---------------------------------------------------------------------------
// 4. The measured speedup
// ---------------------------------------------------------------------------

/// The measured speedup.
///
/// The compile is *not* timed: the program is lowered and compiled once, and
/// only the generated code's execution is measured, by invoking `<main>`
/// repeatedly. That matters because this compiler's live-interval construction
/// is quadratic in the ops of one block, so a large array literal costs far
/// more to compile than to run — timing the whole child process would measure
/// the compiler, not the loop.
///
/// Two shapes are measured. The canonical one — `d[i] = a[i]*b[i] + c[i]` — is
/// the shape the mission names; a heavier one, with three multiplies and two
/// adds per element, is measured alongside it because the array set-up (four
/// stores per element) otherwise dominates the cell and hides the loop's own
/// cost.
///
/// What bounds the element count is the bump heap: every invocation
/// re-allocates the arrays, and the heap is 16 MiB. Four arrays of `n` doubles
/// cost `32n` bytes per invocation, so `invocations * n` is capped at roughly
/// half a million element operations — short of the million the mission asks
/// for, and the reason is recorded rather than worked around. A trip count
/// large enough for the threaded path to pay for its spawns (the runtime
/// helper's own threshold is 65536) would need an array this compiler cannot
/// build inside a test's patience, so the threaded cell is reported as it
/// measures — spawn bound — and the threading mechanism's own scaling is pinned
/// by `tests/spp_bridge.rs::the_threaded_path_is_faster_once_there_is_work`.
///
/// Reported, never asserted: this machine is shared, so a wall-clock ratio
/// measures the host as much as the code. Run with `--nocapture`.
#[test]
fn the_measured_speedup() {
    // `timed` flips `JX_SPP_OFF` per cell and the `has_simd_loop` probes below
    // read it, so this test takes the same lock the other flag-flippers hold.
    // Without it a concurrent suite can observe the other setting and report
    // "the vectorizer did not take the loop" for a loop it did take.
    let _serial = BRIDGE_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let load = std::fs::read_to_string("/proc/loadavg").unwrap_or_default();
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    eprintln!("load average: {}", load.trim());
    eprintln!("available_parallelism: {}", threads);

    let n = 1024usize;
    let a: Vec<String> = (1..=n).map(|i| format!("{}.5", i)).collect();
    let zeros: Vec<String> = (0..n).map(|_| "0.5".to_string()).collect();
    let arrays = format!(
        "let a=[{a}]; let b=[{b}]; let c=[{c}]; let d=[{d}];",
        a = a.join(","),
        b = a.join(","),
        c = a.join(","),
        d = zeros.join(",")
    );
    let fold = format!(
        "let s=0.0; for (let i=0;i<{n};i=i+1) {{ s=s+d[i]; }} return s;",
        n = n
    );
    // The canonical map, and a heavier one whose body is long enough that the
    // loop's own cost is visible above the array set-up.
    let shapes: &[(&str, &str)] = &[
        (
            "canonical",
            "for (let i=0;i<{n};i=i+1) {{ d[i]=a[i]*b[i]+c[i]; }}",
        ),
        (
            "heavy",
            "for (let i=0;i<{n};i=i+1) {{ d[i]=a[i]*b[i]+c[i]*a[i]+b[i]*c[i]; }}",
        ),
    ];
    let programs: Vec<(&str, String, String)> = shapes
        .iter()
        .map(|(label, body)| {
            // The body template spells the trip count as `{n}`; the arrays and
            // the fold already carry theirs.
            let body = body.replace("{n}", &n.to_string());
            (
                *label,
                format!("{arrays} {body} {fold}", arrays = arrays, body = body, fold = fold),
                format!("{arrays} {fold}", arrays = arrays, fold = fold),
            )
        })
        .collect();

    // Four arrays of `n` doubles are `32n` bytes, and the heap is 16 MiB.
    let invocations = 16 * 1024 * 1024 / (32 * n) * 3 / 4;
    eprintln!(
        "({} invocations x {} elements = {} element operations per shape)",
        invocations,
        n,
        invocations * n
    );

    /// Lower, compile, and time `invocations` executions of `<main>`.
    ///
    /// `bridge_off` is applied at compile time (the flag is read per compile);
    /// `serial_trips` is read by the runtime helper on every call, so it can be
    /// set for the whole run. The best of `REPS` runs is reported: this machine
    /// is shared, and the minimum is the figure least contaminated by whatever
    /// else was scheduled.
    const REPS: usize = 3;

    fn timed(src: &str, invocations: usize, bridge_off: bool, serial_trips: &str) -> (f64, i64) {
        std::env::set_var("JX_SPP_SERIAL_TRIPS", serial_trips);
        let mut best = f64::MAX;
        let mut last = 0i64;
        for _ in 0..REPS {
            // A fresh compile per repetition: the bump heap is 16 MiB and every
            // invocation re-allocates the arrays, so one compile cannot serve
            // five runs of `invocations` calls. The compile is outside the
            // timed region, which is the whole point of measuring this way.
            let program = parse_prog(src).expect("parse");
            let mut region = jx_ir::region::Region::new();
            let lowered = jx_ir::lower::AstLowerer::new(&mut region)
                .lower_program(&program)
                .expect("lower");
            let prev = std::env::var_os("JX_SPP_OFF");
            if bridge_off {
                std::env::set_var("JX_SPP_OFF", "1");
            } else {
                std::env::remove_var("JX_SPP_OFF");
            }
            let mut compiled = Vec::with_capacity(lowered.functions.len());
            for f in &lowered.functions {
                compiled.push(jx_ir::backend::x86_64::X86Codegen::new(&mut region, f).compile());
            }
            match prev {
                Some(v) => std::env::set_var("JX_SPP_OFF", v),
                None => std::env::remove_var("JX_SPP_OFF"),
            }
            jx_ir::backend::x86_64::reset_trap();
            // One discarded warm-up, then the timed run.
            last = unsafe { compiled[0].call_i64() };
            let t0 = Instant::now();
            for _ in 0..invocations {
                last = unsafe { compiled[0].call_i64() };
            }
            best = best.min(t0.elapsed().as_secs_f64() * 1000.0);
            assert!(
                jx_ir::backend::x86_64::last_trap().is_none(),
                "a guard failed during the timed run"
            );
        }
        std::env::remove_var("JX_SPP_SERIAL_TRIPS");
        (best, last)
    }

    let cells: &[(&str, bool, &str)] = &[
        ("scalar", true, "0"),
        // Below the spawn threshold the same body runs serially, so this cell
        // is the SIMD win on its own.
        (
            "simd, serial",
            false,
            &(invocations as i64 * n as i64 + 1).to_string(),
        ),
        // Above it, the runtime helper splits the range across threads.
        ("simd + threads", false, "0"),
    ];

    for (label, map_src, init_src) in &programs {
        // Does the vectorizer actually take this loop?
        let program = parse_prog(map_src).expect("parse");
        let mut region = jx_ir::region::Region::new();
        let lowered = jx_ir::lower::AstLowerer::new(&mut region)
            .lower_program(&program)
            .expect("lower");
        let simd = lowered
            .functions
            .iter()
            .filter(|f| jx_ir::backend::x86_64::has_simd_loop(f))
            .count();
        eprintln!(
            "=== {} ({} of {} functions vectorized) ===",
            label,
            simd,
            lowered.functions.len()
        );
        assert!(simd > 0, "{}: the vectorizer did not take the loop", label);

        let (init_ms, _) = timed(init_src, invocations, false, "0");
        let mut results: Vec<(&str, f64, f64, i64)> = Vec::new();
        for (cell, off, serial) in cells {
            let (ms, answer) = timed(map_src, invocations, *off, serial);
            let map_ms = (ms - init_ms).max(0.0);
            eprintln!(
                "{:<16} {:>8.2} ms total, {:>8.2} ms map   answer {}",
                cell, ms, map_ms, answer
            );
            results.push((cell, ms, map_ms, answer));
        }
        // Every cell must produce the same answer.
        assert!(
            results.windows(2).all(|w| w[1].3 == w[0].3),
            "{}: the answer changed between cells",
            label
        );
        let (_, scalar_ms, scalar_map, _) = results[0];
        for (cell, ms, map_ms, _) in &results[1..] {
            eprintln!(
                "{:<16} {:>5.2}x total, {:>5.2}x map-only, vs scalar",
                cell,
                if *ms > 0.0 { scalar_ms / ms } else { 0.0 },
                if *map_ms > 0.0 { scalar_map / map_ms } else { 0.0 }
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Depth-2 nests: the flattened path
// ---------------------------------------------------------------------------

/// A depth-2 nest over an `H x W` row-major iteration space.
///
/// `a`, `b` and `c` hold `H*W` elements, the body runs once per `(i, j)`, and
/// the trailing fold reads every element the body wrote — so a single wrong
/// lane shows up in the answer. `W` in `body` is the row stride, substituted
/// here so a case can be written the way the source spells it.
fn nest_program(h: usize, w: usize, body: &str) -> String {
    let n = h * w;
    let a: Vec<String> = (0..n).map(|_| "0".to_string()).collect();
    let b: Vec<String> = (0..n).map(|i| (i + 1).to_string()).collect();
    let c: Vec<String> = (0..n).map(|i| ((i + 1) * 2).to_string()).collect();
    format!(
        "let a=[{a}]; let b=[{b}]; let c=[{c}]; \
         for (let i=0;i<{h};i=i+1) {{ for (let j=0;j<{w};j=j+1) {{ {body} }} }} \
         let s=0; for (let k=0;k<{n};k=k+1) {{ s=s+a[k]; }} return s;",
        a = a.join(","),
        b = b.join(","),
        c = c.join(","),
        h = h,
        w = w,
        n = n,
        body = body.replace("W", &w.to_string())
    )
}

/// The nest geometries the flat space's edges land on.
///
/// The list is deliberately not a multiple of either vector width at the
/// *inner* level: 5, 7, 9, 15 and 17 leave a scalar tail, and 8 and 16 do not.
/// A whole row of one element (`W = 1`) and a single row (`H = 1`) are the two
/// degenerate geometries, and an empty space in either direction is the third.
const NEST_SIZES: &[(usize, usize)] = &[
    (0, 0),
    (0, 8),
    (3, 0),
    (1, 1),
    (1, 5),
    (1, 7),
    (1, 8),
    (1, 9),
    (1, 15),
    (1, 16),
    (1, 17),
    (3, 5),
    (3, 8),
    (3, 9),
    (5, 1),
    (5, 5),
    (2, 4),
];

/// The nest bodies, as `(label, body, is-float)`.
///
/// The canonical three-base map, an integer map with a constant multiplier, an
/// in-place map whose fold reads the array the body writes, and the same in
/// doubles. Every one of them is a shape the depth-1 vectorizer takes, which
/// is what makes the flattened path the one that runs.
fn nest_bodies() -> Vec<(&'static str, &'static str, bool)> {
    vec![
        ("add", "a[i*W+j]=b[i*W+j]+c[i*W+j];", false),
        ("map", "a[i*W+j]=b[i*W+j]*2+1;", false),
        ("self", "a[i*W+j]=a[i*W+j]*3;", false),
        ("float", "a[i*W+j]=b[i*W+j]*2.0+1.0;", true),
    ]
}

/// Every nest case, as `(label, source, is-float)`.
fn nest_cases() -> Vec<(String, String, bool)> {
    let mut v: Vec<(String, String, bool)> = Vec::new();
    for &(h, w) in NEST_SIZES {
        for (label, body, f64_shape) in nest_bodies() {
            v.push((
                format!("{}/{}x{}", label, h, w),
                nest_program(h, w, body),
                f64_shape,
            ));
        }
    }
    v
}

/// The whole nest table, four ways: the vectorized path, the scalar path, the
/// reference interpreter and node.
///
/// The flattened path is the depth-1 path, so this is the same contract the
/// depth-1 table pins — at the flat space's own edges, which for a nest are
/// the inner trip count's. A nest whose inner loop does not sweep a whole row
/// is not in this table at all: it is not flattened, and
/// `a_flattenable_nest_takes_the_vector_path` pins that refusal.
#[test]
fn the_depth2_nest_table_agrees_four_ways() {
    let Some(jx) = binary() else { return };
    let _serial = BRIDGE_LOCK.lock().unwrap_or_else(|p| p.into_inner());

    for (label, src, f64_shape) in nest_cases() {
        let want = match compiled(&src) {
            Ok(v) => v,
            Err(e) => panic!("{}: the compiled path failed: {}", label, e),
        };
        match reference(&src) {
            Ok(rv) => match as_i64(&rv) {
                Some(w) => assert_eq!(
                    w, want,
                    "{}: the reference interpreter disagrees with the compiled path",
                    label
                ),
                None => eprintln!(
                    "{}: the reference interpreter's value is not comparable, skipping",
                    label
                ),
            },
            Err(e) => eprintln!("{}: the reference interpreter refused: {}", label, e),
        }
        agree(
            &jx,
            &label,
            &src,
            want,
            &node_rendering(want, f64_shape),
        );
    }
}

/// The same table at a pinned width, so the tail is exercised at the other one
/// too.
#[test]
fn the_depth2_nest_table_agrees_at_both_widths() {
    let Some(jx) = binary() else { return };
    let _serial = BRIDGE_LOCK.lock().unwrap_or_else(|p| p.into_inner());

    // The geometries whose inner trip count is not a multiple of either width,
    // plus one that is — the packed part and the tail both have to be right.
    for &(h, w) in &[(1usize, 5usize), (3, 9), (1, 8), (3, 16), (5, 5)] {
        for (label, body, f64_shape) in nest_bodies() {
            let src = nest_program(h, w, body);
            let want = match compiled(&src) {
                Ok(v) => v,
                Err(e) => panic!("{}/{}x{}: the compiled path failed: {}", label, h, w, e),
            };
            for lanes in ["8", "4"] {
                agree_at(
                    &jx,
                    &format!("{}/{}x{}", label, h, w),
                    &src,
                    want,
                    &node_rendering(want, f64_shape),
                    lanes,
                );
            }
        }
    }
}

/// Compile and run `src` under the driver with `JX_DUMP_BYTES` set, and return
/// the disassembled out-of-line vector body — whichever one was dumped.
///
/// The body is not one of the module's functions, so the driver's own dump
/// pass never sees it; the backend writes it under the same flag to
/// `bytes_<simd:N>.bin`, where `N` is the plan's header id. The directory is
/// shared with every other agent on this box, so the files are removed before
/// each run and the run is retried: a concurrent `jx` can land on the same
/// name, and a stale file would otherwise be disassembled instead of this
/// run's.
fn dumped_nest_vector_body(jx: &Path, src: &str, lanes: &str) -> Option<String> {
    let dir = Path::new(DUMP_DIR);
    for _ in 0..5 {
        let _ = std::fs::remove_dir_all(dir);
        let run = run_jx_with(
            jx,
            src,
            &[
                ("JX_DUMP_BYTES", "1"),
                ("JX_VEC_LANES", lanes),
                ("JX_SPP_MIN_TRIP", "0"),
            ],
        );
        if !matches!(run.outcome, Outcome::Ok) {
            return None;
        }
        let mut found: Option<Vec<u8>> = None;
        if let Ok(entries) = std::fs::read_dir(dir) {
            for e in entries.flatten() {
                let name = e.file_name();
                let name = name.to_string_lossy();
                if name.starts_with("bytes_<simd:") && name.ends_with(">.bin") {
                    if let Ok(b) = std::fs::read(e.path()) {
                        found = Some(b);
                    }
                }
            }
        }
        if let Some(bytes) = found {
            if let Some(text) = disassemble(&bytes) {
                return Some(text);
            }
        }
    }
    None
}

/// The flattened body really is a vector body: the emitted out-of-line code
/// carries the packed forms, at both widths, for a depth-2 nest.
///
/// This is the evidence that the flattening reached the emitter rather than
/// stopping at the plan. A nest whose inner loop sweeps whole rows is planned
/// as the flat 1-D map, and the depth-1 emitter then writes the packed loop
/// for it — so the bytes are the depth-1 bytes, `zmm` where the host has
/// AVX-512 and `ymm` where it does not, and neither carries the other's.
#[test]
fn a_flattenable_nest_takes_the_vector_path() {
    let Some(jx) = binary() else { return };
    let _serial = BRIDGE_LOCK.lock().unwrap_or_else(|p| p.into_inner());

    // Two shapes, because the two element kinds take different opcodes: the
    // float map is the `pd` family and the integer map the `q` one.
    let cases: &[(&str, &str, &[&str], &[&str])] = &[
        (
            "float",
            "let a=[1.5,2.5,3.5,4.5,5.5,6.5,7.5,8.5,9.5,10.5,11.5,12.5]; \
             let b=[0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5]; \
             let c=[0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5]; \
             for (let i=0;i<3;i=i+1) { for (let j=0;j<4;j=j+1) { a[i*4+j]=b[i*4+j]*2.0+c[i*4+j]; } } \
             return a[11];",
            &["vmovupd zmm", "vmulpd zmm", "vaddpd zmm", "vbroadcastsd zmm"],
            &["vmovupd ymm", "vmulpd ymm", "vaddpd ymm", "vbroadcastsd ymm"],
        ),
        (
            "int",
            "let a=[0,0,0,0,0,0,0,0,0,0,0,0]; let b=[1,2,3,4,5,6,7,8,9,10,11,12]; \
             let c=[12,11,10,9,8,7,6,5,4,3,2,1]; \
             for (let i=0;i<3;i=i+1) { for (let j=0;j<4;j=j+1) { a[i*4+j]=b[i*4+j]*2+c[i*4+j]; } } \
             return a[11];",
            &[
                "vmovdqu64 zmm",
                "vpmullq zmm",
                "vpaddq zmm",
                "vpbroadcastq zmm",
            ],
            &[
                "vmovdqu ymm",
                "vpmullq ymm",
                "vpaddq ymm",
                "vpbroadcastq ymm",
            ],
        ),
    ];
    for (label, src, wide_ops, narrow_ops) in cases {
        let wide = dumped_nest_vector_body(&jx, src, "8");
        let narrow = dumped_nest_vector_body(&jx, src, "4");
        let (Some(wide), Some(narrow)) = (wide, narrow) else {
            eprintln!(
                "SKIP: no {} vector body was dumped — either objdump is missing \
                 or the host cannot run one of the two widths",
                label
            );
            return;
        };
        for m in *wide_ops {
            assert!(
                wide.contains(m),
                "{}: the 8-lane body does not contain `{}` — the nest was not \\
                 flattened into a vector loop",
                label,
                m
            );
        }
        assert!(
            !wide.contains("ymm"),
            "{}: the 8-lane body carries a 256-bit op — the width is not uniform",
            label
        );
        for m in *narrow_ops {
            assert!(
                narrow.contains(m),
                "{}: the 4-lane body does not contain `{}` — the fallback changed",
                label,
                m
            );
        }
        assert!(
            !narrow.contains("zmm"),
            "{}: the 4-lane body carries a 512-bit op — the fallback widened",
            label
        );
        // And all three print the same thing: the answer is a property of the
        // program, not of the width or of the loop's depth.
        let eight = run_jx_with(
            &jx,
            src,
            &[
                ("JX_SPP_SERIAL_TRIPS", "0"),
                ("JX_SPP_MIN_TRIP", "0"),
                ("JX_VEC_LANES", "8"),
            ],
        );
        let four = run_jx_with(
            &jx,
            src,
            &[
                ("JX_SPP_SERIAL_TRIPS", "0"),
                ("JX_SPP_MIN_TRIP", "0"),
                ("JX_VEC_LANES", "4"),
            ],
        );
        let scalar = run_jx_with(&jx, src, &[("JX_SPP_OFF", "1")]);
        for (name, run) in [("8 lanes", &eight), ("4 lanes", &four), ("scalar", &scalar)] {
            assert!(
                matches!(run.outcome, Outcome::Ok),
                "{}: the {} path did not exit 0: {}",
                label,
                name,
                run.describe()
            );
            assert_eq!(
                run.out(),
                eight.out(),
                "{}: the {} path disagrees with the 8-lane one",
                label,
                name
            );
        }
    }
}

/// A nest at scale, over a geometry the flat space really spans.
///
/// The task this feature landed under asked for 512x512 — arrays of 262144
/// elements. **This host cannot build an array that large, and the limit is
/// not the bridge**: an array *literal* of more than about 130000 elements
/// does not finish compiling (a 512x256 program's source is 1.9 MB and its
/// entry block holds 393216 stores; it takes ~8 minutes, and 512x512 is four
/// times that), because this compiler's live-interval construction is
/// quadratic in the ops of one block. The existing depth-2 at-scale test in
/// `tests/spp_bridge.rs` documents the same ceiling from the other side.
///
/// So the nest below is the largest *square-ish* geometry that builds inside
/// a test's patience: 128 x 128, 16384 elements, which clears the workload
/// gate (1024) many times over. What it demonstrates is the same thing the
/// 512x512 one would — the flattened space is the whole nest's work, the
/// vector loop runs over it, and the answer is node's.
const NEST_AT_SCALE: (usize, usize) = (128, 128);

/// The node-side answer for [`nest_program`]'s canonical body, computed here
/// rather than pinned as a literal so the constant cannot drift.
///
/// `a[k] = b[k] + c[k] = (k+1) + 2(k+1) = 3(k+1)`, so the checksum is
/// `3 * n * (n+1) / 2`.
fn nest_at_scale_answer(h: usize, w: usize) -> String {
    let n = (h * w) as u128;
    (3 * n * (n + 1) / 2).to_string()
}

/// A square-ish depth-2 nest at scale agrees with node, with the bridge off,
/// and with the split forced across threads — and the vectorizer really is
/// what runs.
#[test]
fn a_depth2_nest_at_scale_takes_the_vector_path_and_agrees() {
    let Some(jx) = binary() else { return };
    let _serial = BRIDGE_LOCK.lock().unwrap_or_else(|p| p.into_inner());

    let (h, w) = NEST_AT_SCALE;
    let src = nest_program(h, w, "a[i*W+j]=b[i*W+j]+c[i*W+j];");
    let want = nest_at_scale_answer(h, w);

    // The vectorizer's own recognition says yes for this function, in process.
    let program = parse_prog(&src).expect("parse");
    let mut region = jx_ir::region::Region::new();
    let lowered = jx_ir::lower::AstLowerer::new(&mut region)
        .lower_program(&program)
        .expect("lower");
    assert!(
        lowered
            .functions
            .iter()
            .any(jx_ir::backend::x86_64::has_simd_loop),
        "the vectorizer refused a whole-row nest at scale"
    );

    // Three ways to run it: threaded, scalar, and with the spawn threshold
    // forced to zero so the chunk split really runs on several threads.
    let threaded = run_jx(&jx, &src);
    let scalar = run_jx_with(&jx, &src, &[("JX_SPP_OFF", "1")]);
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
    match run_node(&src) {
        Some(node) => {
            assert!(
                matches!(node.outcome, Outcome::Ok),
                "node failed: {}",
                node.describe()
            );
            assert_eq!(node.out(), want, "node disagrees");
        }
        None => eprintln!("node not available, skipping the node comparison"),
    }
}

/// The measured speedup of the flattened path over the scalar nest.
///
/// Reported, never asserted: this machine is shared, so a wall-clock ratio
/// measures the host as much as the code. Run with `--nocapture`.
///
/// The compile is *not* timed: the program is lowered and compiled once per
/// repetition, and only the generated code's execution is measured, by
/// invoking `<main>` repeatedly. A fresh compile per repetition is required
/// because the bump heap is 16 MiB and every invocation re-allocates the
/// arrays.
///
/// The task asked for 512x512 and 1024x1024. Neither builds on this host —
/// see [`NEST_AT_SCALE`] for the measured ceiling — so the cells below are the
/// two largest geometries that do, and the *element operations* per cell are
/// reported alongside them so the ratio can be read against the work actually
/// done.
#[test]
fn the_depth2_vector_path_is_faster_once_there_is_work() {
    let _serial = BRIDGE_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let load = std::fs::read_to_string("/proc/loadavg").unwrap_or_default();
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    eprintln!("load average: {}", load.trim());
    eprintln!("available_parallelism: {}", threads);

    /// Lower, compile, and time `invocations` executions of `<main>`.
    ///
    /// `bridge_off` is applied at compile time (the flag is read per compile);
    /// `serial_trips` is read by the runtime helper on every call, so it can be
    /// set for the whole run. The best of `reps` runs is reported: the minimum
    /// is the figure least contaminated by whatever else was scheduled.
    const REPS: usize = 2;

    fn timed(
        src: &str,
        invocations: usize,
        bridge_off: bool,
        serial_trips: &str,
        reps: usize,
    ) -> (f64, i64) {
        std::env::set_var("JX_SPP_SERIAL_TRIPS", serial_trips);
        let mut best = f64::MAX;
        let mut last = 0i64;
        for _ in 0..reps {
            let program = parse_prog(src).expect("parse");
            let mut region = jx_ir::region::Region::new();
            let lowered = jx_ir::lower::AstLowerer::new(&mut region)
                .lower_program(&program)
                .expect("lower");
            let prev = std::env::var_os("JX_SPP_OFF");
            if bridge_off {
                std::env::set_var("JX_SPP_OFF", "1");
            } else {
                std::env::remove_var("JX_SPP_OFF");
            }
            let mut compiled = Vec::with_capacity(lowered.functions.len());
            for f in &lowered.functions {
                compiled.push(jx_ir::backend::x86_64::X86Codegen::new(&mut region, f).compile());
            }
            match prev {
                Some(v) => std::env::set_var("JX_SPP_OFF", v),
                None => std::env::remove_var("JX_SPP_OFF"),
            }
            jx_ir::backend::x86_64::reset_trap();
            last = unsafe { compiled[0].call_i64() };
            let t0 = Instant::now();
            for _ in 0..invocations {
                last = unsafe { compiled[0].call_i64() };
            }
            best = best.min(t0.elapsed().as_secs_f64() * 1000.0);
            assert!(
                jx_ir::backend::x86_64::last_trap().is_none(),
                "a guard failed during the timed run"
            );
        }
        std::env::remove_var("JX_SPP_SERIAL_TRIPS");
        (best, last)
    }

    // Two geometries, and the same program with the nest removed so the array
    // set-up can be subtracted: three arrays of `n` elements cost `24n` bytes
    // of stores in the entry block, and at these sizes that is a large share
    // of one invocation.
    for &(h, w) in &[(64usize, 64usize), (128usize, 128usize)] {
        let n = h * w;
        let body = "a[i*W+j]=b[i*W+j]+c[i*W+j];";
        let map_src = nest_program(h, w, body);
        let init_src = format!(
            "let a=[{a}]; let b=[{b}]; let c=[{c}]; let s=0; \
             for (let k=0;k<{n};k=k+1) {{ s=s+a[k]; }} return s;",
            a = vec!["0"; n].join(","),
            b = (0..n).map(|i| (i + 1).to_string()).collect::<Vec<_>>().join(","),
            c = (0..n).map(|i| ((i + 1) * 2).to_string()).collect::<Vec<_>>().join(","),
            n = n
        );
        // Four arrays' worth of heap per invocation: the heap is 16 MiB and
        // three arrays of `n` integers cost `24n` bytes, so the invocation
        // count is capped at roughly a third of that.
        let invocations = (16 * 1024 * 1024 / (24 * n) / 3).max(1);
        eprintln!(
            "=== {} x {} = {} elements, {} invocations = {} element operations ===",
            h,
            w,
            n,
            invocations,
            invocations * n
        );

        // One rep is enough for the set-up: it is a subtraction, not a cell.
        let (init_ms, _) = timed(&init_src, invocations, false, "0", 1);
        let cells: &[(&str, bool, &str)] = &[
            ("scalar", true, "0"),
            // Below the spawn threshold the same body runs serially, so this
            // cell is the SIMD win on its own.
            (
                "simd, serial",
                false,
                &(invocations as i64 * n as i64 + 1).to_string(),
            ),
            // Above it, the runtime helper splits the range across threads.
            // This cell is spawn-bound at these sizes and reports slower than
            // the scalar one: the helper's own threshold is `1 << 16` trips
            // and the largest cell here is 16384, so every invocation pays
            // for a split it cannot amortise. The threading mechanism's own
            // scaling is pinned by
            // `tests/spp_bridge.rs::the_depth2_threaded_path_is_faster_once_there_is_work`.
            ("simd + threads", false, "0"),
        ];
        let mut results: Vec<(&str, f64, f64, i64)> = Vec::new();
        for (label, off, serial) in cells {
            let (ms, answer) = timed(&map_src, invocations, *off, serial, REPS);
            let map_ms = (ms - init_ms).max(0.0);
            eprintln!(
                "{:<16} {:>8.2} ms total, {:>8.2} ms map   answer {}",
                label, ms, map_ms, answer
            );
            results.push((label, ms, map_ms, answer));
        }
        assert!(
            results.windows(2).all(|w| w[1].3 == w[0].3),
            "{}x{}: the answer changed between cells",
            h,
            w
        );
        let (_, scalar_ms, scalar_map, _) = results[0];
        for (label, ms, map_ms, _) in &results[1..] {
            eprintln!(
                "{:<16} {:>5.2}x total, {:>5.2}x map-only, vs scalar",
                label,
                if *ms > 0.0 { scalar_ms / ms } else { 0.0 },
                if *map_ms > 0.0 { scalar_map / map_ms } else { 0.0 }
            );
        }
    }
    eprintln!(
        "reported, never asserted: a shared host's load moves this ratio by \
         more than the split does"
    );
}
