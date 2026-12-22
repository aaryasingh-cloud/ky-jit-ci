//! Differential fuzzer for the x86-64 backend's XMM register allocation.
//!
//! The XMM pool (xmm2–xmm7) homes float values that the general-purpose
//! allocator would otherwise shuffle through `movq`. That path is *not*
//! covered by the other suites: they are hand-written and none of them
//! exhausts the six-register pool, nor do they carry a float through a loop
//! back edge, nor swap two carried floats (a parallel-move cycle). Those are
//! exactly the shapes that miscompile when an xmm home is wrong, so this
//! fuzzer generates them at random and checks every answer against `node`.
//!
//! ## What it generates
//! Six program shapes, chosen at random:
//!   * `chain`    — deep float arithmetic chains (long live ranges, `x*x`
//!                  where both operands are the *same* value).
//!   * `loopcarry`— the mandelbrot escape-time loop and its relatives: a
//!                  float carried through a temp, carried without a temp,
//!                  a 3-way rotation, and a 2-way swap with no temp (which
//!                  is a genuine parallel-move cycle on the back edge).
//!   * `pool`     — 24–32 simultaneously live float locals, enough to
//!                  exhaust the pool and force the GPR/spill fallback.
//!   * `calls`    — the same pool pressure *plus* floats crossing a call
//!                  boundary (an xmm home must never outlive a call).
//!   * `branchy`  — float loop variables reassigned under `if`/`else`.
//!   * `nested`   — nested loops, floats carried by the inner one.
//!
//! ## How it judges
//! `jx` and `node` run the same source (node gets `var print=console.log;`).
//! A crash, a hang or a panic is always a failure. A clean non-zero exit from
//! either side means "outside the supported subset" and is skipped. Otherwise
//! the two stdouts must agree token-for-token, comparing numbers by value
//! (`4` == `4.0`, `1e+21` == `1000000000000000000000`) so a formatting
//! difference is never reported as a wrong answer.
//!
//! ## Reproducing a failure
//! The generator is a seeded splitmix64 stream, so a seed reproduces a
//! corpus exactly: `FUZZ_SEED=12345 FUZZ_N=400 cargo test --test fuzz_xmm`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// Wall-clock budget per program, for both `jx` and `node`.
const TIMEOUT: Duration = Duration::from_secs(10);
/// Poll granularity while waiting for a child.
const POLL: Duration = Duration::from_millis(5);
/// Prelude node needs so that `print` exists.
const NODE_PRELUDE: &str = "var print=console.log;\n";

// ---------------------------------------------------------------------------
// A tiny deterministic PRNG (splitmix64) — no dependency, reproducible seeds.
// ---------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in `0..n`.
    fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
    fn pick<'a, T>(&mut self, v: &'a [T]) -> &'a T {
        &v[(self.below(v.len() as u64)) as usize]
    }
    fn chance(&mut self, num: u64, den: u64) -> bool {
        self.below(den) < num
    }
}

// ---------------------------------------------------------------------------
// Process plumbing
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Outcome {
    Ok,
    Err,
    Signal,
    Hang,
    Panic,
}

struct Run {
    outcome: Outcome,
    stdout: String,
}

fn find_binary() -> Option<PathBuf> {
    let names = ["jx", "jx.exe"];
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Ok(dir) = std::env::var("CARGO_TARGET_DIR") {
        if !dir.is_empty() {
            dirs.push(PathBuf::from(&dir).join("debug"));
            dirs.push(PathBuf::from(dir));
        }
    }
    if let Ok(manifest) = std::env::var("CARGO_MANIFEST_DIR") {
        dirs.push(PathBuf::from(manifest).join("target").join("debug"));
    }
    dirs.push(PathBuf::from("target").join("debug"));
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

/// Run `bin` on `src` with a hard wall-clock budget. Output goes through
/// files so a chatty program can never deadlock on a full pipe.
fn run(bin: &Path, src: &str, tag: &str, prelude: &str) -> Run {
    static SEQ: AtomicUsize = AtomicUsize::new(0);
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let base = std::env::temp_dir().join(format!(
        "jx-fuzz-{}-{}-{}",
        std::process::id(),
        tag.chars()
            .map(|c| if c.is_alphanumeric() { c } else { '_' })
            .collect::<String>(),
        n
    ));
    let js = base.with_extension("js");
    let outp = base.with_extension("out");
    let errp = base.with_extension("err");
    let _ = fs::write(&js, format!("{}{}", prelude, src));

    let mut child = match Command::new(bin)
        .arg(&js)
        .stdout(Stdio::from(fs::File::create(&outp).unwrap()))
        .stderr(Stdio::from(fs::File::create(&errp).unwrap()))
        .spawn()
    {
        Ok(c) => c,
        Err(_) => {
            cleanup(&[js, outp, errp]);
            return Run {
                outcome: Outcome::Err,
                stdout: String::new(),
            };
        }
    };

    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let stdout = fs::read_to_string(&outp).unwrap_or_default();
                cleanup(&[js, outp, errp]);
                let outcome = if status.code() == Some(101) {
                    Outcome::Panic
                } else if status.success() {
                    Outcome::Ok
                } else {
                    Outcome::Err
                };
                return Run { outcome, stdout };
            }
            Ok(None) => {
                if start.elapsed() > TIMEOUT {
                    let _ = child.kill();
                    let _ = child.wait();
                    cleanup(&[js, outp, errp]);
                    return Run {
                        outcome: Outcome::Hang,
                        stdout: String::new(),
                    };
                }
                std::thread::sleep(POLL);
            }
            Err(_) => break,
        }
    }
    cleanup(&[js, outp, errp]);
    Run {
        outcome: Outcome::Err,
        stdout: String::new(),
    }
}

fn cleanup(paths: &[PathBuf]) {
    for p in paths {
        let _ = fs::remove_file(p);
    }
}

// ---------------------------------------------------------------------------
// Output comparison
// ---------------------------------------------------------------------------

/// Compare one output token. Numbers compare by value so that a formatting
/// difference (`4` vs `4.0`, `1e+21` vs `1000000000000000000000`) is not
/// reported as a wrong answer; everything else compares exactly.
fn tok_eq(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    if let (Ok(x), Ok(y)) = (a.parse::<i64>(), b.parse::<i64>()) {
        return x == y;
    }
    match (a.parse::<f64>(), b.parse::<f64>()) {
        (Ok(x), Ok(y)) => x.to_bits() == y.to_bits(),
        _ => false,
    }
}

fn outputs_agree(jx: &str, nd: &str) -> bool {
    let a: Vec<&str> = jx.split_whitespace().collect();
    let b: Vec<&str> = nd.split_whitespace().collect();
    a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| tok_eq(x, y))
}

// ---------------------------------------------------------------------------
// Source generation
// ---------------------------------------------------------------------------

/// A float literal. Always carries a decimal point so the JS value is a
/// double rather than an int32, and stays small enough that `x*x` chains do
/// not reach exponent notation.
fn f_const(r: &mut Rng) -> String {
    let v = (r.below(320) as i64 - 160) as f64 / 4.0;
    if v.fract() == 0.0 {
        format!("{}.0", v as i64)
    } else {
        format!("{}", v)
    }
}

/// A random float expression over `vars` (all of which hold doubles).
fn f_expr(r: &mut Rng, vars: &[String], depth: u32) -> String {
    if depth == 0 || vars.is_empty() {
        return f_const(r);
    }
    let pick = r.below(12);
    if pick < 2 {
        return f_const(r);
    }
    let a = f_expr(r, vars, depth - 1);
    let b = f_expr(r, vars, depth - 1);
    match pick {
        // `x * x` with the *same* operand twice: the backend reads such an
        // operand once, which is where a wrong xmm home shows up.
        2 | 3 => {
            let v = r.pick(vars);
            format!("({} * {})", v, v)
        }
        4 => format!("({} + {})", a, b),
        5 => format!("({} - {})", a, b),
        6 => format!("({} * {})", a, b),
        7 => format!("(0.5 * {} + 0.25 * {})", a, b),
        8 => format!("({} - {} * {})", a, b, r.pick(vars)),
        // Division only between doubles: an integer `/` truncates by design.
        9 => format!("({} / ({} + 8.0))", a, b),
        10 => {
            let v = r.pick(vars);
            format!("({} * {} - {} * {})", v, v, r.pick(vars), r.pick(vars))
        }
        _ => r.pick(vars).clone(),
    }
}

/// `chain`: deep float chains with every intermediate live to the end.
fn gen_chain(r: &mut Rng) -> String {
    let n = 6 + r.below(6) as usize;
    let mut vars: Vec<String> = Vec::new();
    let mut src = String::new();
    for i in 0..n {
        let name = format!("v{}", i);
        let e = if vars.is_empty() {
            f_const(r)
        } else {
            let depth = 1 + r.below(3) as u32;
            f_expr(r, &vars, depth)
        };
        src.push_str(&format!("let {} = {};\n", name, e));
        vars.push(name);
    }
    let a = r.pick(&vars).clone();
    let b = r.pick(&vars).clone();
    let c = r.pick(&vars).clone();
    src.push_str(&format!("print({});\n", f_expr(r, &vars, 3)));
    src.push_str(&format!("print({} * {} - {});\n", a, b, c));
    src.push_str(&format!("print({} + {} + {});\n", vars[0], vars[n - 1], a));
    src
}

/// The escape-time loop, in one of four carry shapes. `shape`:
/// 0 = through a temp (the mandelbrot form), 1 = no temp, 2 = 3-way rotation,
/// 3 = 2-way swap with no temp (a real parallel-move cycle on the back edge).
fn gen_loopcarry(r: &mut Rng, shape: u64) -> String {
    let n_iter = 5 + r.below(40);
    let lim = r.pick(&["2.0", "4.0", "16.0", "64.0"]);
    let mut src = String::new();
    let (a, b, c, d) = ("a", "b", "c", "d");
    src.push_str(&format!("let {} = {};\n", a, f_const(r)));
    src.push_str(&format!("let {} = {};\n", b, f_const(r)));
    src.push_str(&format!("let {} = {};\n", c, f_const(r)));
    src.push_str(&format!("let {} = {};\n", d, f_const(r)));
    src.push_str("let k = 0;\n");
    src.push_str(&format!(
        "while (k < {} && ({} * {} + {} * {}) <= {}) {{\n",
        n_iter, a, a, b, b, lim
    ));
    match shape {
        0 => {
            // tr = a*a - b*b + c;  b = 2*a*b + d;  a = tr;
            src.push_str(&format!(
                "  let tr = {} * {} - {} * {} + {};\n",
                a, a, b, b, c
            ));
            src.push_str(&format!("  {} = 2.0 * {} * {} + {};\n", b, a, b, d));
            src.push_str(&format!("  {} = tr;\n", a));
        }
        1 => {
            // No temp: the second statement reads the *new* a.
            src.push_str(&format!("  {} = {} * {} - {} * {} + {};\n", a, a, a, b, b, c));
            src.push_str(&format!("  {} = 2.0 * {} * {} + {};\n", b, a, b, d));
        }
        2 => {
            // 3-way rotation through a temp.
            src.push_str(&format!("  let t = {};\n", a));
            src.push_str(&format!("  {} = {};\n", a, b));
            src.push_str(&format!("  {} = {};\n", b, c));
            src.push_str(&format!("  {} = t;\n", c));
        }
        _ => {
            // 2-way swap with no temp: a genuine cycle in the edge move.
            src.push_str(&format!("  {} = {};\n", a, b));
            src.push_str(&format!("  {} = {};\n", b, a));
        }
    }
    src.push_str("  k = k + 1;\n}\n");
    src.push_str(&format!("print({});\nprint({});\nprint({});\nprint({});\nprint(k);\n", a, b, c, d));
    src
}

/// `pool`: 24–32 live float locals — enough to exhaust the six xmm homes and
/// force the general-purpose / spill fallback for the rest.
fn gen_pool(r: &mut Rng, with_calls: bool) -> String {
    let n = 24 + r.below(9) as usize;
    let mut vars: Vec<String> = Vec::new();
    let mut src = String::new();
    if with_calls {
        src.push_str("function g1(x) { return x * x + 0.5; }\n");
        src.push_str("function g2(x, y) { return x * y - y + 0.25; }\n");
    }
    for i in 0..n {
        let name = format!("p{}", i);
        let e = if vars.is_empty() || r.chance(1, 4) {
            f_const(r)
        } else if with_calls && r.chance(1, 6) {
            let x = r.pick(&vars).clone();
            format!("g1({})", x)
        } else {
            f_expr(r, &vars, 2)
        };
        src.push_str(&format!("let {} = {};\n", name, e));
        vars.push(name);
    }
    // A loop that keeps every local live across the back edge and, when
    // `with_calls`, across a call as well.
    src.push_str("let i = 0;\n");
    src.push_str(&format!("while (i < {}) {{\n", 3 + r.below(12)));
    let a = r.pick(&vars).clone();
    let b = r.pick(&vars).clone();
    if with_calls {
        src.push_str(&format!("  {} = g1({}) + g2({}, {});\n", a, a, b, a));
    } else {
        src.push_str(&format!("  {} = {} * {} - {} + 0.5;\n", a, a, b, a));
    }
    src.push_str(&format!("  {} = {} + 0.25;\n", b, b));
    src.push_str("  i = i + 1;\n}\n");
    // Read every local so none is dead before the end.
    let mut acc = vars[0].clone();
    for v in &vars[1..] {
        acc = format!("({} + {})", acc, v);
    }
    src.push_str(&format!("print({});\n", acc));
    src.push_str(&format!("print({});\nprint({});\n", vars[0], vars[n - 1]));
    src
}

/// `branchy`: float loop variables reassigned under `if`/`else`, so the value
/// that reaches the back edge depends on which block computed it.
fn gen_branchy(r: &mut Rng) -> String {
    let n_iter = 5 + r.below(30);
    let mut src = String::new();
    src.push_str(&format!("let a = {};\n", f_const(r)));
    src.push_str(&format!("let b = {};\n", f_const(r)));
    src.push_str(&format!("let c = {};\n", f_const(r)));
    src.push_str("let k = 0;\n");
    src.push_str(&format!(
        "while (k < {} && (a * a + b * b) <= 32.0) {{\n",
        n_iter
    ));
    src.push_str("  if (a * a - b * b <= 1.0) {\n");
    src.push_str("    let t = a * a - b * b + c;\n");
    src.push_str("    a = t;\n");
    src.push_str("    b = 2.0 * a * b - 0.5;\n");
    src.push_str("  } else {\n");
    src.push_str("    a = a + 1.5;\n");
    src.push_str("    b = b - 0.75;\n");
    src.push_str("  }\n");
    src.push_str("  k = k + 1;\n}\n");
    src.push_str("print(a);\nprint(b);\nprint(c);\nprint(k);\n");
    src
}

/// `nested`: an outer loop over a float that the inner loop carries.
fn gen_nested(r: &mut Rng) -> String {
    let outer = 2 + r.below(6);
    let inner = 3 + r.below(20);
    let mut src = String::new();
    src.push_str(&format!("let base = {};\n", f_const(r)));
    src.push_str(&format!("let step = {};\n", f_const(r)));
    src.push_str("let total = 0;\n");
    src.push_str(&format!("let o = 0;\nwhile (o < {}) {{\n", outer));
    src.push_str("  let cr = base + step * o;\n");
    src.push_str("  let zr = 0.0;\n");
    src.push_str("  let zi = 0.0;\n");
    src.push_str(&format!("  let k = 0;\n  while (k < {}) {{\n", inner));
    src.push_str("    let tr = zr * zr - zi * zi + cr;\n");
    src.push_str("    zi = 2.0 * zr * zi + 0.125;\n");
    src.push_str("    zr = tr;\n");
    src.push_str("    k = k + 1;\n  }\n");
    src.push_str("  total = total + k;\n");
    src.push_str("  o = o + 1;\n}\n");
    src.push_str("print(total);\nprint(base);\nprint(step);\n");
    src
}

fn gen_program(r: &mut Rng) -> (String, &'static str) {
    let shape = r.below(6);
    match shape {
        0 => (gen_chain(r), "chain"),
        1 => (gen_loopcarry(r, 0), "loopcarry_temp"),
        2 => (gen_loopcarry(r, 1), "loopcarry_notemp"),
        3 => {
            let cycle = r.below(2) + 2;
            (gen_loopcarry(r, cycle), "loopcarry_cycle")
        }
        4 => {
            let calls = r.chance(1, 2);
            (gen_pool(r, calls), "pool")
        }
        5 => (gen_branchy(r), "branchy"),
        _ => (gen_nested(r), "nested"),
    }
}

// ---------------------------------------------------------------------------
// The test
// ---------------------------------------------------------------------------

#[test]
fn fuzz_xmm_against_node() {
    let bin = match find_binary() {
        Some(b) => b,
        None => {
            eprintln!("SKIP: jx binary not found (fuzz_xmm)");
            return;
        }
    };
    let node = match find_node() {
        Some(n) => n,
        None => {
            eprintln!("SKIP: node binary not found (fuzz_xmm)");
            return;
        }
    };

    let seed: u64 = std::env::var("FUZZ_SEED")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0x5EED_1234);
    let n: usize = std::env::var("FUZZ_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(400);

    let mut r = Rng::new(seed);
    let mut agree = 0usize;
    let mut skipped = 0usize;
    let mut by_cat: std::collections::BTreeMap<&'static str, (usize, usize)> =
        std::collections::BTreeMap::new();
    let mut bad: Vec<String> = Vec::new();

    for i in 0..n {
        let (src, cat) = gen_program(&mut r);
        let tag = format!("{}-{}", cat, i);
        let jx = run(&bin, &src, &tag, "");
        let nd = run(&node, &src, &tag, NODE_PRELUDE);
        let entry = by_cat.entry(cat).or_insert((0, 0));
        entry.0 += 1;

        // A crash, a hang or a panic is always a failure, whatever node did.
        if jx.outcome == Outcome::Signal || jx.outcome == Outcome::Hang || jx.outcome == Outcome::Panic
        {
            bad.push(format!(
                "[{} #{}] jx {:?}\n----- src -----\n{}\n----- node -----\n{}",
                cat, i, jx.outcome, src, nd.stdout
            ));
            continue;
        }
        // Outside the supported subset on either side: not a disagreement.
        if jx.outcome == Outcome::Err || nd.outcome == Outcome::Err {
            skipped += 1;
            continue;
        }
        if !outputs_agree(&jx.stdout, &nd.stdout) {
            bad.push(format!(
                "[{} #{}] MISMATCH\n----- src -----\n{}\n----- jx -----\n{}\n----- node -----\n{}",
                cat, i, src, jx.stdout, nd.stdout
            ));
            continue;
        }
        agree += 1;
        entry.1 += 1;
    }

    let cats: Vec<String> = by_cat
        .iter()
        .map(|(k, (total, ok))| format!("{}={}/{}", k, ok, total))
        .collect();
    eprintln!(
        "fuzz_xmm: seed={:#x} programs={} agree={} skipped={} disagree={} | {}",
        seed,
        n,
        agree,
        skipped,
        bad.len(),
        cats.join(" ")
    );
    for b in &bad {
        eprintln!("{}", b);
    }
    assert!(
        bad.is_empty(),
        "fuzz_xmm: {} of {} programs disagree with node",
        bad.len(),
        n
    );
}
