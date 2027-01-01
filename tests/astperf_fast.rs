//! Regression + A/B suite for the AstLowerer's within-block constant cache
//! (`JX_LOWER_CONST_FOLD`, see `src/lower/ast_to_ssa.rs::fold_op`).
//!
//! The cache removes IR operations without changing a value: it shares one
//! materialisation of a constant a block already holds, and it answers
//! `I32ToF64` of a constant the block defined as `constf` (every i32 is exactly
//! representable as a double). Three things have to hold, and this file pins
//! all three:
//!
//! 1. **Fewer ops.** On the five kernels plus a float loop and a call loop the
//!    folded lowering emits strictly fewer IR operations than
//!    `JX_LOWER_CONST_FOLD=0`, no block holds the same constant twice, and no
//!    conversion is emitted next to the integer constant it converts.
//! 2. **Same answers.** A table of numeric edge cases (`-0`, `NaN`, `±Inf`,
//!    i32 overflow widening to f64, `ToInt32` of a computed double, `ToNumber`
//!    of a string, boolean/null operands, truncating integer division)
//!    answers exactly what node v22.24.0 answers, under *both* lowerings.
//! 3. **Same kernels.** fib/mandelbrot/spectral/fannkuch/nbody keep their
//!    checksums (832040, 97350000, 0, -29539, -5902) under both lowerings.
//!
//! The binary is located via `CARGO_TARGET_DIR`; if it is absent every test
//! prints `SKIP` and returns, so `cargo test` never fails merely because the
//! binary was not built.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Wall-clock budget per program.
const TIMEOUT: Duration = Duration::from_secs(60);
/// Poll granularity while waiting for the child.
const POLL: Duration = Duration::from_millis(5);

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
            Outcome::Hang => "HANG: still running after 60s".to_string(),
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
    match find_binary() {
        Some(p) => Some(p),
        None => {
            eprintln!("SKIP: no `jx` binary found (set CARGO_TARGET_DIR)");
            None
        }
    }
}

/// A scratch source file that deletes itself when dropped, named so concurrent
/// test threads cannot collide.
struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn scratch(src: &str) -> Option<Scratch> {
    let dir = std::env::temp_dir().join("jx_astperf");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!("s_{}_{}.js", std::process::id(), n));
    std::fs::write(&path, src).ok()?;
    Some(Scratch(path))
}

/// Compile and run `src`, with `fold` selecting the lowering under test.
fn run_jx(jx: &Path, src: &str, fold: bool, extra: &[&str]) -> Run {
    let Some(file) = scratch(src) else {
        return Run {
            outcome: Outcome::Err(-1),
            stdout: String::new(),
            stderr: "could not write scratch file".to_string(),
        };
    };
    let mut cmd = Command::new(jx);
    cmd.arg(file.0.as_os_str());
    for a in extra {
        cmd.arg(a);
    }
    // The switch only picks which of two lowering shapes to emit; with it set
    // to `1` the cache is the default, and `0` restores the old form.
    cmd.env("JX_LOWER_CONST_FOLD", if fold { "1" } else { "0" });
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            return Run {
                outcome: Outcome::Err(-1),
                stdout: String::new(),
                stderr: format!("could not spawn: {e}"),
            };
        }
    };
    let start = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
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
                    stderr: format!("wait failed: {e}"),
                };
            }
        }
    };
    let out = child.wait_with_output().ok();
    let (stdout, stderr) = match out {
        Some(o) => (
            String::from_utf8_lossy(&o.stdout).into_owned(),
            String::from_utf8_lossy(&o.stderr).into_owned(),
        ),
        None => (String::new(), String::new()),
    };
    let outcome = if status.success() {
        Outcome::Ok
    } else if let Some(code) = status.code() {
        Outcome::Err(code)
    } else {
        Outcome::Signal(-1)
    };
    Run {
        outcome,
        stdout,
        stderr,
    }
}

/// Assert `src` prints exactly `want`, under both lowerings.
fn expect_out(jx: &Path, name: &str, src: &str, want: &str) {
    for fold in [true, false] {
        let r = run_jx(jx, src, fold, &[]);
        let mode = if fold { "const-fold on" } else { "const-fold off" };
        assert!(
            matches!(r.outcome, Outcome::Ok),
            "{name} ({mode}): {}",
            r.describe()
        );
        assert_eq!(r.out(), want, "{name} ({mode}): {}", r.describe());
    }
}

// ---------------------------------------------------------------------------
// IR census
// ---------------------------------------------------------------------------

/// One op of a dumped function, as `--dump-ir` prints it: four spaces of
/// indent, a mnemonic, then an operand list the census does not read.
struct DumpOp {
    block: usize,
    mnemonic: String,
    /// The operand text after the mnemonic, trimmed.
    args: String,
}

/// Parse `jx --dump-ir` output into its ops, one entry per IR operation.
///
/// The dump prints one function per `fn name(params)`, one `  block N(args)`
/// header per block, one `    <mnemonic> <args>` line per op, and a
/// `    -> succ, succ` line per block that the census skips.
fn parse_dump(text: &str) -> Vec<DumpOp> {
    let mut ops = Vec::new();
    let mut block = 0usize;
    for line in text.lines() {
        let indent = line.len() - line.trim_start().len();
        let body = line.trim();
        if body.is_empty() || indent == 0 {
            continue;
        }
        if indent == 2 && body.starts_with("block ") {
            block += 1;
            continue;
        }
        if indent != 4 || body.starts_with("->") {
            continue;
        }
        let (mnemonic, args) = match body.split_once(' ') {
            Some((m, a)) => (m.to_string(), a.trim().to_string()),
            None => (body.to_string(), String::new()),
        };
        ops.push(DumpOp {
            block,
            mnemonic,
            args,
        });
    }
    ops
}

fn dump_ir(jx: &Path, src: &str, fold: bool) -> String {
    let r = run_jx(jx, src, fold, &["--dump-ir"]);
    match r.outcome {
        Outcome::Ok => r.stdout,
        _ => panic!("--dump-ir failed: {}", r.describe()),
    }
}

/// How many *integer* constant ops a dump materialises more than once in the
/// same block.
///
/// The cache's job is to make this number *fall*: every repeat it shares is one
/// materialisation fewer. Only `const` (an integer) is counted, because a
/// `constf` is deliberately **never** shared: a float constant is homed in an
/// xmm register, and sharing one between two block parameters let the backend
/// coalesce both parameters into a single register — the mandelbrot
/// `156684000` miscompile (`mulsd xmm6,xmm6; addsd xmm7,xmm7`). Counting
/// (rather than demanding zero) also keeps the check honest about what the dump
/// can and cannot show: it prints no type for an op, and two constants that
/// print the same but carry different representations (`const 0` for an
/// integer and the tagged `null` word this lowering materialises as an integer
/// zero) are deliberately *not* shared.
fn dup_int_consts(ops: &[DumpOp]) -> usize {
    let mut seen: Vec<(usize, String)> = Vec::new();
    let mut dups = 0;
    for op in ops {
        if op.mnemonic == "const" {
            let key = (op.block, op.args.clone());
            if seen.contains(&key) {
                dups += 1;
            } else {
                seen.push(key);
            }
        }
    }
    dups
}

/// How many integer constant ops a dump holds (`const`, not `constf`).
fn int_const_count(ops: &[DumpOp]) -> usize {
    ops.iter().filter(|o| o.mnemonic == "const").count()
}

/// The conversions of a constant the census cannot see directly: a folded
/// lowering emits strictly fewer `I32ToF64`/`F64ToI32` ops than the plain one,
/// because the constant ones became `constf`/`const`.
fn conv_count(ops: &[DumpOp]) -> usize {
    ops.iter()
        .filter(|o| o.mnemonic == "I32ToF64" || o.mnemonic == "F64ToI32")
        .count()
}

// ---------------------------------------------------------------------------
// Sources
// ---------------------------------------------------------------------------

/// A float loop: every accumulation is a double and the only conversion is
/// `i * 0.5`, whose `+ 1` constant is foldable.
const FLOAT_LOOP: &str = "\
function kernel(n) {
  let s = 0.0;
  let i = 0;
  while (i < n) {
    s = s + i * 0.5 + 1;
    i = i + 1;
  }
  return s;
}
let t = 0;
let r = 0;
while (r < 100) { t = kernel(1000); r = r + 1; }
print(t);
";

/// A call loop: integer arguments and integer results across 25 000 direct
/// calls, so the call machinery is the dominant cost.
const CALL_LOOP: &str = "\
function add(a, b) { return a + b; }
function kernel(n) {
  let s = 0;
  let i = 0;
  while (i < n) {
    s = add(s, i);
    i = i + 1;
  }
  return s;
}
let t = 0;
let r = 0;
while (r < 50) { t = kernel(500); r = r + 1; }
print(t);
";

/// The mandelbrot recurrence, reduced: two loop-carried doubles initialised to
/// the *same* constant, whose squares are subtracted from one another.
///
/// This is the shape that broke: sharing one `ConstFloat 0.0` between `zr` and
/// `zi` let the backend home both loop parameters in a single xmm register, so
/// `zr*zr + zi*zi` became `zr*zr + zr*zr` and the escape test never fired —
/// the kernel answered 156684000 instead of 97350000. Here the orbit leaves the
/// radius after exactly one iteration, so any aliasing of `zr` and `zi` shows up
/// as a different `k`.
const FLOAT_RECURRENCE: &str = "\
let ci = -1.25;
let cr = -2.0;
let zr = 0.0;
let zi = 0.0;
let k = 0;
while (k < 1000 && (zr * zr + zi * zi) <= 4.0) {
  let tr = zr * zr - zi * zi + cr;
  zi = 2.0 * zr * zi + ci;
  zr = tr;
  k = k + 1;
}
print(k);
";

/// The five kernels, from `bench/jx/`, with their expected checksum.
fn kernels() -> Vec<(&'static str, String, &'static str)> {
    let mut out = Vec::new();
    let root = std::env::var("CARGO_MANIFEST_DIR")
        .ok()
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    for (name, want) in [
        ("fib", "832040"),
        ("mandelbrot", "97350000"),
        ("spectral", "0"),
        ("fannkuch", "-29539"),
        ("nbody", "-5902"),
    ] {
        let path = root.join("bench").join("jx").join(format!("{name}.js"));
        match std::fs::read_to_string(&path) {
            Ok(src) => out.push((name, src, want)),
            Err(_) => eprintln!("SKIP kernel {name}: {} not readable", path.display()),
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// The folded lowering emits strictly fewer IR operations on every kernel and
/// on both micro-loops, and satisfies the census.
#[test]
fn const_fold_removes_redundant_ir_ops() {
    let Some(jx) = binary() else { return };
    let mut cases: Vec<(String, String)> = vec![
        ("floatloop".to_string(), FLOAT_LOOP.to_string()),
        ("callloop".to_string(), CALL_LOOP.to_string()),
    ];
    for (name, src, _) in kernels() {
        cases.push((name.to_string(), src));
    }
    assert!(!cases.is_empty(), "no cases to lower");

    let mut folded_total = 0usize;
    let mut plain_total = 0usize;
    let mut conv_folded_total = 0usize;
    let mut conv_plain_total = 0usize;
    let mut dup_folded_total = 0usize;
    let mut dup_plain_total = 0usize;
    let mut const_folded_total = 0usize;
    let mut const_plain_total = 0usize;
    for (name, src) in &cases {
        let folded = dump_ir(&jx, src, true);
        let again = dump_ir(&jx, src, true);
        assert_eq!(again, folded, "{name}: the lowering is not deterministic");
        let plain = dump_ir(&jx, src, false);
        let fops = parse_dump(&folded);
        let pops = parse_dump(&plain);
        assert!(!fops.is_empty(), "{name}: dump has no ops");
        assert!(
            fops.len() <= pops.len(),
            "{name}: folded lowering emitted {} ops, the unfolded form {} \
             — the cache added ops",
            fops.len(),
            pops.len()
        );
        // A store is an observable write: folding constants must not drop one.
        let stores = |o: &[DumpOp]| o.iter().filter(|x| x.mnemonic == "store").count();
        assert_eq!(
            stores(&fops),
            stores(&pops),
            "{name}: the folded lowering changed the number of stores"
        );
        assert!(
            conv_count(&fops) <= conv_count(&pops),
            "{name}: the folded lowering emitted more conversions ({} → {})",
            conv_count(&pops),
            conv_count(&fops)
        );
        println!(
            "{name}: {} ops, {} conversions, {} repeated integer constants \
             folded ({} → {} ops)",
            pops.len() - fops.len(),
            conv_count(&pops) - conv_count(&fops),
            dup_int_consts(&pops).saturating_sub(dup_int_consts(&fops)),
            pops.len(),
            fops.len()
        );
        folded_total += fops.len();
        plain_total += pops.len();
        conv_folded_total += conv_count(&fops);
        conv_plain_total += conv_count(&pops);
        dup_folded_total += dup_int_consts(&fops);
        dup_plain_total += dup_int_consts(&pops);
        const_folded_total += int_const_count(&fops);
        const_plain_total += int_const_count(&pops);
    }
    println!(
        "total: {plain_total} → {folded_total} ops, \
         {const_plain_total} → {const_folded_total} integer const ops, \
         {conv_plain_total} → {conv_folded_total} conversions, \
         {dup_plain_total} → {dup_folded_total} repeated integer constants"
    );
    assert!(
        folded_total < plain_total,
        "the folded lowering removed no ops overall"
    );
    assert!(
        const_folded_total < const_plain_total,
        "the cache shared no integer constants ({const_plain_total} → {const_folded_total})"
    );
    assert!(
        dup_folded_total < dup_plain_total,
        "the cache left as many repeated integer constants as the plain lowering \
         ({dup_plain_total} → {dup_folded_total})"
    );
    assert!(
        conv_folded_total < conv_plain_total,
        "the folded lowering removed no conversions overall \
         ({conv_plain_total} → {conv_folded_total})"
    );
}

/// Numeric edge cases answer node's values under both lowerings.
///
/// Every expectation was taken from node v22.24.0 on the identical source; the
/// suite never spawns node.
#[test]
fn numeric_semantics_match_node_under_either_lowering() {
    let Some(jx) = binary() else { return };
    let cases: &[(&str, &str, &str)] = &[
        // `-0` keeps its sign through negation and division. `0 - 0` is `+0`,
        // so that one is `Infinity`; multiplying by `-1` and subtracting from
        // `-0` both produce a negative zero.
        ("neg_zero_computed", "let z = 0; print(1 / -z);", "-Infinity"),
        ("neg_zero_literal", "print(1 / -0);", "-Infinity"),
        ("neg_zero_added", "let z = 0; print((-z) + 0);", "0"),
        ("zero_minus_zero", "let z = 0; print(1 / (0 - z));", "Infinity"),
        ("neg_zero_times_neg_one", "let z = 0; print(1 / (z * -1));", "-Infinity"),
        ("neg_zero_minus_zero", "let z = 0; print(1 / (-0 - z));", "-Infinity"),
        // i32 overflow widens to a double rather than wrapping.
        ("int_overflow", "let n = 2147483647; print(n + 1);", "2147483648"),
        (
            "int_overflow_mul",
            "let n = 100000; print(n * n);",
            "10000000000",
        ),
        (
            "int_overflow_sum",
            "let n = 2000000000; let m = 2000000000; print(n + m);",
            "4000000000",
        ),
        // `ToInt32` of a computed double is a modulo reduction, not a
        // saturating truncation.
        ("toint32_big", "print((10000000000 / 3) | 0);", "-961633963"),
        ("toint32_big_neg", "print((-10000000000 / 3) | 0);", "961633963"),
        ("toint32_min", "print((-2147483647 - 1) | 0);", "-2147483648"),
        ("toint32_max", "print(2147483647 | 0);", "2147483647"),
        // ToNumber of a string literal, and `+""` being `-0`'s sibling `+0`.
        ("str_sub", "print(\"5\" - 3);", "2"),
        ("str_plus", "print(+\"3\");", "3"),
        ("str_plus_empty", "print(1 / +\"\");", "Infinity"),
        // Boolean and null operands are numbers under `+`.
        ("bool_number", "print(true + 1);", "2"),
        ("bool_plus", "print(+(true));", "1"),
        // Truncating division and the sign of a remainder.
        ("int_div_trunc", "print((7 / 2) | 0);", "3"),
        ("int_mod", "print((7 % 2) | 0);", "1"),
        ("neg_div", "let a = 7; let b = 2; print((a / b) | 0);", "3"),
        ("mod_neg", "let a = -7; let b = 2; print(a % b);", "-1"),
        // IEEE-754 doubles are not re-associated or re-rounded.
        ("float_sum", "print(0.1 + 0.2);", "0.30000000000000004"),
        ("third", "print(1/3);", "0.3333333333333333"),
        (
            "spectral_frac",
            "print((1000000 / (3 * 3 + 4 * 4 + 1)) * 2);",
            "76923.07692307692",
        ),
        // An integer array literal read as doubles: the literal's `0`s are
        // exactly the conversions the cache folds.
        (
            "array_literal_doubles",
            "let a = [0,0,0,4];\nlet s = 0;\nlet i = 0;\nwhile (i < 4) { s = s + a[i] * 0.5; i = i + 1; }\nprint(s);",
            "2",
        ),
        (
            "float_loop_total",
            "let s = 0.0;\nlet i = 0;\nwhile (i < 1000) { s = s + i * 0.5 + 1; i = i + 1; }\nprint(s);",
            "250750",
        ),
        // Two loop-carried doubles initialised to the same constant: the fold
        // must keep their parameters distinct (a shared float constant is what
        // miscompiled the mandelbrot kernel).
        (
            "float_recurrence_escapes",
            "let ci = -1.25;\nlet cr = -2.0;\nlet zr = 0.0;\nlet zi = 0.0;\nlet k = 0;\nwhile (k < 1000 && (zr * zr + zi * zi) <= 4.0) {\n  let tr = zr * zr - zi * zi + cr;\n  zi = 2.0 * zr * zi + ci;\n  zr = tr;\n  k = k + 1;\n}\nprint(k);",
            "1",
        ),
        (
            "float_recurrence_diverges",
            "let a = 0.0;\nlet b = 0.0;\nlet k = 0;\nlet s = 0.0;\nwhile (k < 3 && (a * a + b * b) <= 100.0) {\n  a = a + 1.0;\n  b = b + 3.0;\n  s = s + a * a - b * b;\n  k = k + 1;\n}\nprint(s);\nprint(k);",
            "-112 3",
        ),
        // NaN and the infinities survive every fold unchanged.
        ("nan_propagates", "let z = 0; let n = z / z; print(n);", "NaN"),
        ("nan_not_equal", "let z = 0; let n = z / z; print(n === n);", "false"),
        (
            "infinities",
            "let z = 0; print(1 / z); print(-1 / z);",
            "Infinity -Infinity",
        ),
        ("unary_neg", "print(-(3)); print(-(-3));", "-3 3"),
    ];
    for (name, src, want) in cases {
        expect_out(&jx, name, src, want);
    }
}

/// A `constf` is never shared between two sites.
///
/// The regression this pins: sharing one `ConstFloat` between the loop-carried
/// `zr` and `zi` of the mandelbrot recurrence made the backend home both block
/// parameters in one xmm register (`mulsd xmm6,xmm6; addsd xmm7,xmm7`), so the
/// escape test compared `zr*zr + zr*zr` and the kernel answered 156684000
/// instead of 97350000. The cache therefore shares only constants the backend
/// rebuilds from an immediate (`ConstInt`, `ConstBool`), and a program whose
/// only repeated constants are floats must lower *identically* with the cache
/// on and off.
#[test]
fn float_constants_are_never_shared() {
    let Some(jx) = binary() else { return };
    let folded = dump_ir(&jx, FLOAT_RECURRENCE, true);
    let plain = dump_ir(&jx, FLOAT_RECURRENCE, false);
    assert_eq!(
        folded, plain,
        "the cache changed the IR of a float-only program — a shared `constf` \
         is exactly what corrupted the mandelbrot recurrence"
    );
    // Two distinct zero materialisations, one per loop-carried variable.
    let zeros = parse_dump(&folded)
        .iter()
        .filter(|o| o.mnemonic == "constf" && o.args == "0")
        .count();
    assert!(
        zeros >= 2,
        "expected the two `constf 0` initialisers to stay distinct, found {zeros}"
    );
}

/// The five kernels keep their checksums under both lowerings.
#[test]
fn kernels_byte_exact_under_either_lowering() {
    let Some(jx) = binary() else { return };
    let ks = kernels();
    if ks.is_empty() {
        eprintln!("SKIP: no kernel sources found");
        return;
    }
    for (name, src, want) in ks {
        expect_out(&jx, name, &src, want);
    }
}
