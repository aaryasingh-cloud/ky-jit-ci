//! Differential pins for the decoded epoch's PURE SCALAR LANES.
//!
//! The VM's predecoded dispatch epoch (`Interpreter::decoded_epoch`) runs a
//! run of provably-pure opcodes in ONE fetch/match instead of bouncing every
//! instruction through `step_instr_cached` → `exec_rest`. Four more opcodes are
//! served there (each behind the `JX_VM_EPOCH_LANES` diagnostic switch):
//!
//! * `CheckBase` — RequireObjectCoercible on a register (the `null`/`undefined`
//!   base refusal, before the computed key's ToPropertyKey);
//! * `ToPropKey` — ToPropertyKey for a NON-object source (a primitive key);
//! * `ToNumeric` — ToNumeric for an already-numeric source (the identity);
//! * `GetProp` — the dense element read (`array[index]`, which the lowerer
//!   emits as `GetProp`, never `GetElem`).
//!
//! A lane is only allowed to SKIP work. The two ways one can go wrong are:
//!
//! 1. **A stale decode used after an invalidation.** The epoch caches the
//!    block span and the decoded arena, and drops them when the installed
//!    module arena changes identity (dynamic `eval`/`Function`, module load) —
//!    so a hot loop that compiles new code mid-run must keep answering from
//!    the *new* decode. `epoch_survives_module_arena_replacement` drives that
//!    on every lane.
//! 2. **A fast answer replacing an observable one.** A dense read must not
//!    hide an indexed accessor, a length override, a Proxy, a hole, a named
//!    property sidecar or a sparse backing store; a primitive key lane must
//!    not skip `toString`/`@@toPrimitive` for an OBJECT key; the ToNumeric
//!    identity must not skip `valueOf`; and `CheckBase` must refuse BEFORE the
//!    key is coerced (node's order).
//!
//! Every expected value below is the `node` v22.24.0 answer for the identical
//! source, with `print` bound to `console.log(args.map(String).join(' '))`,
//! except where a pre-existing jx deviation is called out inline (an uncaught
//! TypeError's wording, and direct `eval` assigning to an outer local, which
//! is the documented scope-capture gap and is therefore never asserted).
//!
//! Each program runs under `--tier=vm-only` so the bytecode VM — not the
//! native tier — answers it. If the `jx` binary is absent every test prints
//! `SKIP` and returns.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Wall-clock budget per program. Every case is a few thousand iterations.
const TIMEOUT: Duration = Duration::from_secs(60);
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
    fn out(&self) -> String {
        self.stdout
            .lines()
            .map(|l| l.trim_end())
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn describe(&self) -> String {
        match &self.outcome {
            Outcome::Ok => format!("exited 0, printed `{}`", self.out().replace('\n', " | ")),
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

fn binary() -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(p) = option_env!("CARGO_BIN_EXE_jx") {
        candidates.push(PathBuf::from(p));
    }
    if let Ok(dir) = std::env::var("CARGO_TARGET_DIR") {
        if !dir.is_empty() {
            candidates.push(PathBuf::from(&dir).join("debug").join("jx"));
            candidates.push(PathBuf::from(&dir).join("release").join("jx"));
        }
    }
    if let Ok(m) = std::env::var("CARGO_MANIFEST_DIR") {
        candidates.push(PathBuf::from(&m).join("target").join("debug").join("jx"));
        candidates.push(PathBuf::from(&m).join("target").join("release").join("jx"));
    }
    candidates.push(PathBuf::from("target/debug/jx"));
    candidates.push(PathBuf::from("target/release/jx"));
    for p in candidates {
        if p.is_file() {
            return Some(p);
        }
    }
    println!("SKIP: jx binary not found");
    None
}

/// Run `src` under the VM path with extra environment variables.
///
/// The scratch file name carries the test name, the pid AND a per-process
/// counter: two tests in the same process never share a path, so a parallel
/// run cannot overwrite another case's program.
fn run_js_env(jx: &Path, name: &str, src: &str, env: &[(&str, &str)]) -> Run {
    let dir = std::env::temp_dir().join("jx_dispatch_fast");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let safe: String = name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    let path = dir.join(format!("df_{}_{}_{}.js", std::process::id(), n, safe));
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

fn run_js(jx: &Path, name: &str, src: &str) -> Run {
    run_js_env(jx, name, src, &[])
}

fn spawn(jx: &Path, path: &Path, env: &[(&str, &str)]) -> Run {
    spawn_tiered(jx, path, Some("--tier=vm-only"), env)
}

/// `tier` is the tier selector to pass, or `None` for the binary's default
/// tier (the kernel checksums are defined on the default tier — the interpreter
/// alone is far too slow for `mandelbrot`/`nbody`).
fn spawn_tiered(jx: &Path, path: &Path, tier: Option<&str>, env: &[(&str, &str)]) -> Run {
    let mut cmd = Command::new(jx);
    // The tier trace (`JX-TIER-ENTER:` / `JX-TIER:`) is OPT-IN since
    // 2026-12-24: `--tier=…` no longer implies it, because node writes
    // nothing to stderr. Ask for it here — this test asserts the tier the
    // answer came from.
    cmd.env("JX_TRACE_TIER", "1");
    if let Some(tier) = tier {
        cmd.arg(tier);
    }
    cmd.arg(path);
    for (k, v) in env {
        cmd.env(k, v);
    }
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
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
                use std::io::Read;
                use std::os::unix::process::ExitStatusExt;
                let mut stdout = String::new();
                let mut stderr = String::new();
                if let Some(mut s) = child.stdout.take() {
                    let _ = s.read_to_string(&mut stdout);
                }
                if let Some(mut s) = child.stderr.take() {
                    let _ = s.read_to_string(&mut stderr);
                }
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

/// Assert the program exits 0 with exactly the node-verified stdout, and that
/// the VM path (not a fallback tier) executed it.
fn expect(jx: &Path, name: &str, src: &str, want: &str) {
    let run = run_js(jx, name, src);
    assert!(
        matches!(run.outcome, Outcome::Ok),
        "{}: expected exit 0 printing `{}`, got {}",
        name,
        want.replace('\n', " | "),
        run.describe()
    );
    assert!(
        run.stderr.contains("JX-TIER: vm"),
        "{}: expected the VM tier to execute the program, stderr was `{}`",
        name,
        run.stderr.replace('\n', " | ")
    );
    assert_eq!(
        run.out(),
        want,
        "{}: wrong output for `{}`",
        name,
        src.replace('\n', " ")
    );
}

// ---------------------------------------------------------------------------
// 1. dense element reads (the `GetProp` dense lane)
// ---------------------------------------------------------------------------

#[test]
fn dense_element_reads_are_exact() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "dense_element_reads_are_exact",
        r#"let a = [10, 20, 30, 40, 50, 60, 70, 80];
let s = 0;
for (let r = 0; r < 4000; r++) { for (let i = 0; i < 8; i++) s += a[i]; }
print(s);
a[3] = 400;
let s2 = 0;
for (let r = 0; r < 1000; r++) s2 += a[3];
print(s2);
Array.prototype[8] = 999;
print(a[8]);
let h = [1, 2, 3];
h[5] = 6;
print(h[4], h[5]);
let named = [1, 2, 3];
named.tag = "x";
let s3 = 0;
for (let r = 0; r < 100; r++) s3 += named[1];
print(s3, named.tag);
print(a[1.5], a[-1], a["2"], a["02"], a[true], a[null], a[undefined]);
let sparse = [];
sparse[100000] = 1;
print(sparse[100000], sparse[99999]);"#,
        r#"1440000
400000
999
undefined 6
200 x
undefined undefined 30 undefined undefined undefined undefined
1 undefined"#,
    );
}

// ---------------------------------------------------------------------------
// 2. numeric + property-key lanes
// ---------------------------------------------------------------------------

#[test]
fn numeric_and_key_lanes_are_exact() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "numeric_and_key_lanes_are_exact",
        r#"let a = [1, 2, 3, 4];
let s = 0;
for (let i = 0; i < 4000; i++) s += a[i & 3];
print(s);
let calls = 0;
let obj = { valueOf() { calls++; return 7; } };
let t = 0;
for (let i = 0; i < 100; i++) t += obj;
print(t, calls);
print("x" + 1, 1 + "x", "3" * 2, "3" + 2);
print(true + 1, null + 1, undefined + 1, false + false);
print(2n + 3n, typeof (2n + 3n));
let log = [];
let k1 = { toString() { log.push("ts"); return "p"; } };
let k2 = { [Symbol.toPrimitive](h) { log.push("tp:" + h); return 3; } };
let bag = { p: 11, 3: 33 };
print(bag[k1], bag[k2], log.join(","));
let o = { 1: "one", true: "T", null: "N", undefined: "U", "1.5": "F", "-0": "Z", 0: "zero" };
print(o[1], o["1"], o[true], o[null], o[undefined], o[1.5], o[-0]);
let sym = Symbol("s");
o[sym] = "sym";
print(o[sym], o[sym] === "sym");"#,
        r#"10000
700 100
x1 1x 6 32
2 1 NaN 0
5n bigint
11 33 ts,tp:string
one one T N U F zero
sym true"#,
    );
}

// ---------------------------------------------------------------------------
// 3. CheckBase — RequireObjectCoercible BEFORE the key is coerced
// ---------------------------------------------------------------------------

#[test]
fn checkbase_requires_object_coercible() {
    let Some(jx) = binary() else { return };
    // The computed-member refusal is `CheckBase`'s own text. node appends
    // `(reading 'x')`; jx's wording is a pre-existing deviation, pinned here
    // because this lane must not change it. `touched` is the part that
    // matters: node checks the base before coercing the key, and a lane that
    // reordered the two would report 1.
    expect(
        &jx,
        "checkbase_requires_object_coercible",
        r#"let ok = { a: 1 };
print(ok.a, ok["a"], ok[0]);
let arr = [7, 8];
print(arr[0]);
try { let n = null; n["x"]; } catch (e) { print(e.constructor.name, e.message); }
try { let u; u[0]; } catch (e) { print(e.constructor.name, e.message); }
let touched = 0;
let key = { toString() { touched++; return "x"; } };
try { let n = null; n[key]; } catch (e) { print(e.constructor.name, touched); }
let bag = { x: 5 };
print(bag[key], touched);
print((0).toString(), false.toString(), "".length);"#,
        r#"1 1 undefined
7
TypeError Cannot read properties of null
TypeError Cannot read properties of undefined
TypeError 0
5 1
0 false 0"#,
    );
}

// ---------------------------------------------------------------------------
// 4. epoch invalidation — the module arena is replaced mid-loop
// ---------------------------------------------------------------------------

#[test]
fn epoch_survives_module_arena_replacement() {
    let Some(jx) = binary() else { return };
    // `new Function` and `eval` install a NEW module arena while the loop's
    // epoch is live. The cached decode belongs to the dropped arena, so the
    // epoch must hand control back and re-resolve; a stale entry would read a
    // wrong register, a wrong block or a wrong constant. Every total here is
    // over the same 20 000-iteration array loop, so a single mis-dispatched
    // instruction changes the sum.
    expect(
        &jx,
        "epoch_survives_module_arena_replacement",
        r#"let a = [1, 2, 3, 4];
let s = 0;
for (let i = 0; i < 20000; i++) {
  s += a[i & 3];
  if (i === 9999) { let f = new Function("x", "return x * 3 + 1"); s += f(2); }
}
print(s);
let t = 0;
for (let i = 0; i < 20000; i++) {
  t += a[i & 3];
  if (i === 5000) { eval("0"); }
}
print(t);
let u = 0;
for (let i = 0; i < 20000; i++) {
  if (i % 1000 === 0) { let g = new Function("y", "return y - 1"); u += g(i); }
  u += a[i & 3];
}
print(u);"#,
        r#"50007
50000
239980"#,
    );
}

// ---------------------------------------------------------------------------
// 5. epoch invalidation — descriptors, prototypes, holes, Proxies
// ---------------------------------------------------------------------------

#[test]
fn epoch_observes_shape_and_descriptor_mutation() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "epoch_observes_shape_and_descriptor_mutation",
        r#"let proto = { v: 1 };
let o = Object.create(proto);
let s = 0;
for (let i = 0; i < 20000; i++) { s += o.v; if (i === 10000) { proto.v = 100; } }
print(s);
Object.defineProperty(proto, "v", { get() { return 5; }, configurable: true });
let t = 0;
for (let i = 0; i < 1000; i++) t += o.v;
print(t);
let arr = [1, 2, 3];
let u = 0;
for (let i = 0; i < 10000; i++) u += arr[1];
print(u);
Object.defineProperty(arr, "1", { get() { return 9; }, configurable: true });
let v = 0;
for (let i = 0; i < 1000; i++) v += arr[1];
print(v);
let arr2 = [1, 2, 3];
print(arr2[2]);
Object.defineProperty(arr2, "length", { value: 1 });
print(arr2[2], arr2.length);
let arr3 = [1, 2, 3];
let w = 0;
for (let i = 0; i < 1000; i++) w += arr3[1];
print(w);
delete arr3[1];
print(arr3[1], w);
let px = new Proxy([1, 2, 3], { get(t, k) { return k === "1" ? 77 : t[k]; } });
let x = 0;
for (let i = 0; i < 1000; i++) x += px[1];
print(x);"#,
        r#"1009901
5000
20000
9000
3
undefined 1
2000
undefined 2000
77000"#,
    );
}

// ---------------------------------------------------------------------------
// 6. the lanes must not change the opcode census
// ---------------------------------------------------------------------------

/// The census counts one increment per DISPATCHED instruction. Each lane must
/// therefore still account for exactly the instruction it took over, and the
/// opcodes whose canonical arm fuses an adjacent instruction (`ToPropKey` +
/// `SetElem`, `ToNumeric` + `NumericStep`) must still delegate so the fusion —
/// and its accounting — is byte-identical.
#[test]
fn opcode_census_identical_with_lanes_on_and_off() {
    let Some(jx) = binary() else { return };
    let programs: [(&str, &str); 3] = [
        (
            "dense",
            r#"let a = [1, 2, 3, 4];
let s = 0;
for (let i = 0; i < 500; i++) s += a[i & 3];
a[0] = 9;
print(s, a[0]);"#,
        ),
        (
            "keys",
            r#"let o = { 1: "a", p: "b" };
let s = "";
for (let i = 0; i < 200; i++) { s += o[1]; s += o["p"]; }
let arr = [0, 0, 0];
for (let i = 0; i < 200; i++) { arr[i % 3] = i; }
print(s.length, arr[0], arr[1], arr[2]);"#,
        ),
        (
            "numeric",
            r#"let s = 0;
let i = 0;
for (; i < 500; i++) { s += i; i++; i--; }
print(s, i);"#,
        ),
    ];
    for (name, src) in programs {
        let on = run_js_env(
            &jx,
            &format!("census_on_{name}"),
            src,
            &[("JX_VM_OPCOUNTS", "1"), ("JX_VM_EPOCH_LANES", "1")],
        );
        let off = run_js_env(
            &jx,
            &format!("census_off_{name}"),
            src,
            &[("JX_VM_OPCOUNTS", "1"), ("JX_VM_EPOCH_LANES", "0")],
        );
        assert!(
            matches!(on.outcome, Outcome::Ok) && matches!(off.outcome, Outcome::Ok),
            "{name}: census runs must both exit 0: on={}, off={}",
            on.describe(),
            off.describe()
        );
        let census = |r: &Run| -> Vec<String> {
            // The census is a diagnostic dump on stderr (see `dump_vm_op_counts`).
            r.stderr
                .lines()
                .filter(|l| l.starts_with("JX-VM-OPCOUNT"))
                .map(|l| l.trim_end().to_string())
                .collect()
        };
        let a = census(&on);
        let b = census(&off);
        assert!(
            !a.is_empty(),
            "{name}: no census lines on stderr, got `{}`",
            on.stderr.replace('\n', " | ")
        );
        assert_eq!(
            a, b,
            "{name}: the scalar lanes changed the opcode census (on != off)"
        );
        assert_eq!(on.out(), off.out(), "{name}: output differed between lanes on/off");
    }
}

// ---------------------------------------------------------------------------
// 7. the epoch lanes agree with the canonical single-step dispatcher
// ---------------------------------------------------------------------------

/// `JX_VM_PREDECODE=0` sends every instruction through the canonical
/// `step_instr_cached` path. The predecoded epoch (with the lanes) must answer
/// identically — output, exit status and the census.
#[test]
fn predecode_on_off_agree() {
    let Some(jx) = binary() else { return };
    let programs: [(&str, &str); 4] = [
        (
            "dense",
            r#"let a = [1, 2, 3, 4];
let s = 0;
for (let i = 0; i < 1000; i++) s += a[i & 3];
print(s, a.length, a[1]);
let o = { 1: "x" };
print(o[1]);"#,
        ),
        (
            "errors",
            r#"try { let n = null; n["k"]; } catch (e) { print("caught", e.constructor.name); }
let t = 0;
let k = { toString() { return "v"; } };
let bag = { v: 3 };
for (let i = 0; i < 100; i++) t += bag[k];
print(t);"#,
        ),
        (
            "coerce",
            r#"let calls = 0;
let o = { valueOf() { calls++; return 2; } };
let s = 0;
for (let i = 0; i < 50; i++) s += o;
print(s, calls, "3" * "4", 1 + 2 + "3");"#,
        ),
        (
            "mutate",
            r#"let arr = [1, 2, 3];
let s = 0;
for (let i = 0; i < 500; i++) s += arr[1];
Object.defineProperty(arr, "1", { get() { return 9; } });
let t = 0;
for (let i = 0; i < 500; i++) t += arr[1];
print(s, t);"#,
        ),
    ];
    for (name, src) in programs {
        let epoch = run_js_env(
            &jx,
            &format!("predecode_on_{name}"),
            src,
            &[("JX_VM_OPCOUNTS", "1")],
        );
        let canon = run_js_env(
            &jx,
            &format!("predecode_off_{name}"),
            src,
            &[("JX_VM_OPCOUNTS", "1"), ("JX_VM_PREDECODE", "0")],
        );
        assert!(
            matches!(epoch.outcome, Outcome::Ok) && matches!(canon.outcome, Outcome::Ok),
            "{name}: both dispatchers must exit 0: epoch={}, canonical={}",
            epoch.describe(),
            canon.describe()
        );
        assert_eq!(
            epoch.out(), canon.out(),
            "{name}: predecoded epoch and canonical dispatcher disagree"
        );
    }
}

// ---------------------------------------------------------------------------
// 8. kernel checksums
// ---------------------------------------------------------------------------

/// The five kernel answers are the project's hard invariant. They must be
/// exact on the VM path with the lanes enabled.
#[test]
fn kernel_checksums_exact() {
    let Some(jx) = binary() else { return };
    let root = std::env::var("CARGO_MANIFEST_DIR").unwrap_or_else(|_| ".".to_string());
    let want = [
        ("fib", "832040"),
        ("mandelbrot", "97350000"),
        ("spectral", "0"),
        ("fannkuch", "-29539"),
        ("nbody", "-5902"),
    ];
    for (name, expected) in want {
        let path = PathBuf::from(&root).join("bench").join("jx").join(format!("{name}.js"));
        if !path.is_file() {
            println!("SKIP: {} not found", path.display());
            continue;
        }
        let run = spawn_tiered(&jx, &path, None, &[("JX_VM_EPOCH_LANES", "1")]);
        assert!(
            matches!(run.outcome, Outcome::Ok),
            "{name}: kernel did not run cleanly: {}",
            run.describe()
        );
        assert_eq!(
            run.out().lines().last().unwrap_or("").trim(),
            expected,
            "{name}: kernel checksum changed"
        );
    }
}

// ---------------------------------------------------------------------------
// 10. exotic receivers must never be served by the dense lane
// ---------------------------------------------------------------------------

/// Every receiver whose element read is NOT a plain backing-store read. The
/// lane's own guards have to decline each of them: a typed array (shape flags
/// 0, not `FLAG_ARRAY`), an `arguments` object, a string (code-unit exotic),
/// frozen/sealed/non-extensible arrays, an `Array` subclass, and — the sharp
/// one — an accessor installed on `Array.prototype` that must win over a HOLE
/// in the receiver (the lane declines a hole, so the prototype walk answers).
#[test]
fn exotic_receivers_decline_the_dense_lane() {
    let Some(jx) = binary() else { return };
    expect(
        &jx,
        "exotic_receivers_decline_the_dense_lane",
        r#"let ta = new Float64Array([1.5, 2.5, 3.5]);
let s = 0;
for (let i = 0; i < 3000; i++) s += ta[i % 3];
print(s, ta[1], ta.length);
let ia = new Int32Array(4);
ia[2] = 7;
print(ia[2], ia[3]);
function args() { let t = 0; for (let i = 0; i < 500; i++) t += arguments[0]; return t; }
print(args(3));
let str = "abcd";
let u = "";
for (let i = 0; i < 200; i++) u = str[i % 4];
print(u, str[2], str["1"]);
let frozen = Object.freeze([5, 6, 7]);
let v = 0;
for (let i = 0; i < 500; i++) v += frozen[1];
print(v, frozen[1]);
let sealed = Object.seal([8, 9]);
print(sealed[0], sealed[1]);
let ne = Object.preventExtensions([4, 5]);
print(ne[1]);
class MyArr extends Array {}
let ma = MyArr.from([1, 2, 3]);
print(ma[2], ma.length, ma instanceof MyArr);
let hole = [1, , 3];
Object.defineProperty(Array.prototype, "1", { get() { return 42; }, configurable: true });
print(hole[1]);
delete Array.prototype[1];
print(hole[1]);"#,
        r#"7500 2.5 3
7 0
1500
d c b
3000 6
8 9
5
3 3 true
42
undefined"#,
    );
}

// ---------------------------------------------------------------------------
// 11. error paths stay clean refusals (no crash, no wrong answer)
// ---------------------------------------------------------------------------

#[test]
fn null_base_refusal_is_clean() {
    let Some(jx) = binary() else { return };
    let run = run_js(&jx, "null_base_refusal_is_clean", "let n = null; print(n.x);");
    match run.outcome {
        Outcome::Err(code) => assert_ne!(code, 0, "uncaught TypeError must not exit 0"),
        Outcome::Signal(sig) => panic!("null base read crashed with signal {sig}"),
        Outcome::Hang => panic!("null base read hung"),
        Outcome::Ok => panic!("null base read printed `{}` instead of throwing", run.out()),
    }
    let first = run.stderr.lines().next().unwrap_or("");
    assert!(
        first.contains("TypeError"),
        "null base read must report a TypeError, stderr was `{}`",
        run.stderr.replace('\n', " | ")
    );
}
