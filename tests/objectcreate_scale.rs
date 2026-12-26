//! Deep `Object.create` chains: correctness pins + linear-scaling guard.
//!
//! A property read that misses the receiver's own fields walks the prototype
//! chain. The baseline (Tier-1) native lane that answers such a read
//! (`inherited_plain_data`, in `src/backend/baseline/mod.rs`) used to look at
//! **one** hop only, so any chain deeper than one link parked the frame on the
//! JX-VM for *every element read*. Parked operations are not free: each one
//! writes a transfer object into the global environment as
//! `baseline-frame` and deletes it again, and that delete+re-add rebuilds the
//! global record's shape descriptor — which, with the shape table's linear
//! interning in the loop, made a deep-chain read loop **quadratic** in its own
//! iteration count. Measured before the fix: a 10-level `Object.create` chain
//! read 50 000 times took 10.4 s (72 µs/iter at 5 k, 245 µs/iter at 80 k).
//!
//! Two things are pinned here:
//!
//! 1. **Exactness.** The lane now walks the whole chain, re-proving every hop
//!    on every execution. The cases below concentrate on what a multi-hop
//!    walk can get wrong: a shadowing own property in the middle of the
//!    chain, an accessor on a deeper hop (it must be *called*, with the
//!    receiver as `this`, not skipped), a Proxy anywhere in the chain, a
//!    synthesized `Object.prototype` method, descriptor flags, deletion and
//!    mutation of a prototype that the loop has already warmed up, a terminal
//!    miss (`undefined`), `Object.create(null)` roots, frozen prototypes,
//!    symbol keys, `in` / `hasOwnProperty`, and an intermediate array (an
//!    exotic hop, which must still answer through the VM).
//! 2. **Linear scaling.** The per-iteration cost of a deep-chain read loop
//!    must be flat in the iteration count. The test measures 20 k and 80 k
//!    iterations and requires the larger run to take no more than 6× the
//!    smaller one — 4× is the linear answer, 10× is what the quadratic park
//!    path cost. The margin absorbs a noisy CI box while still failing
//!    loudly on a return to O(n²).
//!
//! Every expected value in `expect` is the `node` (V8 v22.24.0) answer for the
//! identical source, verified on both jx tiers before being pinned here. If
//! the `jx` binary is not present every test prints `SKIP` and returns.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Wall-clock budget for a single correctness program.
const TIMEOUT: Duration = Duration::from_secs(30);
/// Poll granularity while waiting for a child.
const POLL: Duration = Duration::from_millis(5);

/// `print` in jx, `console.log` in node — without ever *declaring* `print`,
/// which would shadow jx's own global.
const PRELUDE: &str = "\
var OUT; \
if (typeof print === 'function') { OUT = print; } \
else { OUT = function(){ var a=[]; for (var i=0;i<arguments.length;i++) a.push(String(arguments[i])); console.log(a.join(' ')); }; }\n";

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
            Outcome::Hang => "HANG: still running after 30s".to_string(),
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
        }
    }
    if let Ok(m) = std::env::var("CARGO_MANIFEST_DIR") {
        candidates.push(PathBuf::from(m).join("target").join("debug").join("jx"));
    }
    candidates.push(PathBuf::from("target/debug/jx"));
    for p in candidates {
        if p.is_file() {
            return Some(p);
        }
    }
    println!("SKIP: jx binary not found");
    None
}

fn scratch(tag: &str, src: &str) -> Option<(PathBuf, PathBuf)> {
    let dir = std::env::temp_dir().join("jx_objectcreate_scale");
    let _ = std::fs::create_dir_all(&dir);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!("oc_{}_{}_{}.js", std::process::id(), n, tag));
    std::fs::write(&path, src).ok()?;
    Some((dir, path))
}

/// Run one program under the given tier argument (`None` = the default tier).
fn run_with(jx: &Path, tier: Option<&str>, tag: &str, src: &str) -> Run {
    let Some((_dir, path)) = scratch(tag, src) else {
        return Run {
            outcome: Outcome::Err(-1),
            stdout: String::new(),
            stderr: "could not write scratch file".to_string(),
        };
    };
    let mut cmd = Command::new(jx);
    // Tier trace is opt-in (JX_TRACE_TIER); `--tier=…` no longer implies it.
    cmd.env("JX_TRACE_TIER", "1");
    if let Some(t) = tier {
        cmd.arg(t);
    }
    cmd.arg(&path).stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = match cmd.spawn() {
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
                use std::os::unix::process::ExitStatusExt;
                let mut stdout = String::new();
                let mut stderr = String::new();
                if let Some(mut s) = child.stdout.take() {
                    let _ = s.read_to_string(&mut stdout);
                }
                if let Some(mut s) = child.stderr.take() {
                    let _ = s.read_to_string(&mut stderr);
                }
                let _ = std::fs::remove_file(&path);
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
                std::thread::sleep(POLL);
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

/// Assert one program answers `want` on the default tier under test and on
/// the bytecode VM, and never crashes or hangs.
fn expect(jx: &Path, name: &str, body: &str, want: &str) {
    let src = format!("{PRELUDE}{body}");
    let vm = run_with(jx, Some("--tier=vm-only"), name, &src);
    assert!(
        matches!(vm.outcome, Outcome::Ok),
        "{} [vm-only]: expected exit 0 printing `{}`, got {}",
        name,
        want.replace('\n', " | "),
        vm.describe()
    );
    assert!(
        vm.stderr.contains("JX-TIER: vm"),
        "{} [vm-only]: expected the bytecode VM to execute the program, stderr was `{}`",
        name,
        vm.stderr.replace('\n', " | ")
    );
    assert_eq!(vm.out(), want, "{} [vm-only]: node-exact output", name);

    // The default tier is the one that walks deep chains natively; whichever
    // tier answers, it must answer the same thing.
    let default = run_with(jx, None, name, &src);
    assert!(
        matches!(default.outcome, Outcome::Ok),
        "{} [default]: expected exit 0 printing `{}`, got {}",
        name,
        want.replace('\n', " | "),
        default.describe()
    );
    assert_eq!(default.out(), want, "{} [default]: node-exact output", name);
}

// ---------------------------------------------------------------------------
// Exactness
// ---------------------------------------------------------------------------

#[test]
fn deep_chain_reads_are_exact() {
    let Some(jx) = binary() else { return };

    // The reported workload: 10 levels of `Object.create`, 5000 reads.
    expect(
        &jx,
        "deep10_sum",
        "function chain(depth, leaf) { var o = leaf; for (var i=0;i<depth;i++) o = Object.create(o); return o; }\n\
         var o = chain(10, { value: 7 });\n\
         var sum = 0; for (var i=0;i<5000;i++) sum += o.value;\n\
         OUT(sum);\n",
        "35000",
    );

    // A mid-chain own property shadows the deeper one (walk order).
    expect(
        &jx,
        "shadow_mid",
        "var root = { v: 1 };\n\
         var mid = Object.create(root); mid.v = 2;\n\
         var o = Object.create(mid);\n\
         OUT(o.v, Object.prototype.hasOwnProperty.call(o, 'v'), o.hasOwnProperty('v'));\n",
        "2 false false",
    );

    // 20 hops, two keys.
    expect(
        &jx,
        "deep20",
        "var root = { a: 11, b: 22 };\n\
         var o = root; for (var i=0;i<20;i++) o = Object.create(o);\n\
         var s = 0; for (var i=0;i<3000;i++) { s += o.a + o.b; }\n\
         OUT(o.a, o.b, s);\n",
        "11 22 99000",
    );

    // `in` and `hasOwnProperty` keep own-vs-inherited distinct.
    expect(
        &jx,
        "in_and_hasown",
        "var root = { deep: 5 };\n\
         var o = root; for (var i=0;i<8;i++) o = Object.create(o);\n\
         OUT('deep' in o, o.hasOwnProperty('deep'), Object.prototype.hasOwnProperty.call(o,'deep'));\n\
         OUT('nope' in o, o.hasOwnProperty('nope'));\n",
        "true false false\nfalse false",
    );

    // Fields with mixed own/inherited placement, six levels down.
    expect(
        &jx,
        "nested_chain_props",
        "var root = { a: 1, b: 2, c: 3 };\n\
         var l1 = Object.create(root); l1.d = 4;\n\
         var l2 = Object.create(l1);\n\
         var l3 = Object.create(l2); l3.e = 5;\n\
         var s = 0; for (var i=0;i<2000;i++) s += l3.a + l3.b + l3.c + l3.d + l3.e;\n\
         OUT(s);\n",
        "30000",
    );

    // A warmed-up deep read must observe a later write to the holder.
    expect(
        &jx,
        "mutate_mid_loop",
        "var root = { v: 1 };\n\
         var o = root; for (var i=0;i<6;i++) o = Object.create(o);\n\
         var s = []; for (var i=0;i<2000;i++) { if (i === 1000) root.v = 99; s.push(o.v); }\n\
         OUT(s[0], s[999], s[1000], s[1999]);\n",
        "1 1 99 99",
    );

    // ... and a later delete, which is a terminal miss afterwards.
    expect(
        &jx,
        "delete_deep",
        "var root = { v: 4 };\n\
         var o = root; for (var i=0;i<5;i++) o = Object.create(o);\n\
         var s = []; for (var i=0;i<2000;i++) { if (i === 1000) delete root.v; s.push(o.v); }\n\
         OUT(s[0], s[1000], s[1999], 'v' in o);\n",
        "4 undefined undefined false",
    );

    // A getter five hops up is *called*, with the receiver as `this`.
    expect(
        &jx,
        "getter_deep",
        "var root = {}; Object.defineProperty(root, 'g', { get: function(){ return this.tag || 'root'; }, configurable: true });\n\
         var o = Object.create(Object.create(Object.create(root)));\n\
         o.tag = 'leaf';\n\
         var s = []; for (var i=0;i<2000;i++) s.push(o.g);\n\
         OUT(s[0], s[1999]);\n",
        "leaf leaf",
    );

    // An inherited getter-only accessor still owns the key: the later
    // `b.x = 'b'` is a sloppy-mode no-op, so every read of the deep receiver
    // must call the getter (with the receiver as `this`), not read a field.
    expect(
        &jx,
        "accessor_mid_shadow",
        "var a = {}; Object.defineProperty(a, 'x', { get: function(){ return 'a'; }, configurable: true });\n\
         var b = Object.create(a); b.x = 'b';\n\
         var o = Object.create(b);\n\
         var s=[]; for (var i=0;i<1000;i++) s.push(o.x);\n\
         OUT(s[0], s[999], Object.prototype.hasOwnProperty.call(b,'x'));\n",
        "a a false",
    );

    // A Proxy anywhere in the chain must run its trap (an exotic hop).
    expect(
        &jx,
        "proxy_deep",
        "var target = { v: 3 };\n\
         var hits = 0;\n\
         var p = new Proxy(target, { get: function(t,k,r){ if (k==='v') { hits++; } return t[k]; } });\n\
         var o = Object.create(Object.create(Object.create(Object.create(p))));\n\
         var s = 0; for (var i=0;i<500;i++) s += o.v;\n\
         OUT(s, hits);\n",
        "1500 500",
    );

    // Terminal miss on a deep chain: `undefined`, and not `in`.
    expect(
        &jx,
        "terminal_miss",
        "var root = Object.create(null);\n\
         var o = root; for (var i=0;i<10;i++) o = Object.create(o);\n\
         var s = 0; for (var i=0;i<2000;i++) { if (o.missing === undefined) s++; }\n\
         OUT(s, o.missing, 'missing' in o);\n",
        "2000 undefined false",
    );

    // Rewiring the receiver's prototype mid-loop.
    expect(
        &jx,
        "setproto_mid_loop",
        "var a = { v: 'A' }; var b = { v: 'B' };\n\
         var o = a; for (var i=0;i<4;i++) o = Object.create(o);\n\
         var s = []; for (var i=0;i<2000;i++) { if (i === 1000) Object.setPrototypeOf(o, b); s.push(o.v); }\n\
         OUT(s[0], s[999], s[1000], s[1999]);\n",
        "A A B B",
    );

    // A frozen prototype still answers its data field.
    expect(
        &jx,
        "frozen_proto",
        "var root = Object.freeze({ v: 8 });\n\
         var o = root; for (var i=0;i<6;i++) o = Object.create(o);\n\
         var s = 0; for (var i=0;i<1000;i++) s += o.v;\n\
         OUT(s, Object.isFrozen(root), o.v);\n",
        "8000 true 8",
    );

    // Symbol key reached through five hops.
    expect(
        &jx,
        "symbol_deep",
        "var sym = Symbol('s');\n\
         var root = {}; root[sym] = 'symval';\n\
         var o = root; for (var i=0;i<5;i++) o = Object.create(o);\n\
         var s = []; for (var i=0;i<1000;i++) s.push(o[sym]);\n\
         OUT(s[0], s[999]);\n",
        "symval symval",
    );

    // The synthesized Object.prototype methods must not be walked past, and
    // must not be shadowed by the walk either.
    expect(
        &jx,
        "hasown_builtin_deep",
        "var root = { v: 1 };\n\
         var o = root; for (var i=0;i<6;i++) o = Object.create(o);\n\
         OUT(typeof o.hasOwnProperty, typeof o.toString, typeof o.constructor, typeof o.valueOf);\n",
        "function function function function",
    );

    // A property installed on Object.prototype, then deleted, five hops down.
    expect(
        &jx,
        "objectproto_method",
        "Object.prototype.inh = 'fromObjectProto';\n\
         var o = Object.create(Object.create({}));\n\
         var s = []; for (var i=0;i<1000;i++) s.push(o.inh);\n\
         OUT(s[0], s[999], o.hasOwnProperty('inh'));\n\
         delete Object.prototype.inh;\n\
         OUT(o.inh);\n",
        "fromObjectProto fromObjectProto false\nundefined",
    );

    // A non-writable, non-enumerable data field is still a plain read.
    expect(
        &jx,
        "nonwritable_deep",
        "var root = {}; Object.defineProperty(root, 'ro', { value: 42, writable: false, enumerable: true, configurable: true });\n\
         var o = root; for (var i=0;i<7;i++) o = Object.create(o);\n\
         var s = []; for (var i=0;i<1000;i++) s.push(o.ro);\n\
         OUT(s[0], s[999]);\n",
        "42 42",
    );

    // A terminal miss that later becomes a hit (the receiver grows the field).
    expect(
        &jx,
        "deep_chain_after_grow",
        "var o = {}; for (var i=0;i<8;i++) { o = Object.create(o); }\n\
         var s = 0; for (var i=0;i<2000;i++) s += (o.value === undefined ? 1 : 0);\n\
         o.value = 5;\n\
         OUT(s, o.value);\n",
        "2000 5",
    );

    // An array in the chain is an exotic hop: `length` and elements answer
    // exactly as the VM does.
    expect(
        &jx,
        "array_proto_chain",
        "var arr = [1,2,3];\n\
         var o = Object.create(arr);\n\
         var s = 0; for (var i=0;i<1000;i++) s += (o[0] + o.length);\n\
         OUT(s, o.length, 1 in o);\n",
        "4000 3 true",
    );
}

// ---------------------------------------------------------------------------
// Linear scaling
// ---------------------------------------------------------------------------

/// The reported workload shape: a **function** whose loop variables live in
/// registers (`d2.js`'s `run(o, n)`), 10 levels of `Object.create`, `n` reads.
///
/// The loop must live in a function, not at top level: in a top-level loop
/// with a function-valued global in scope the enclosing bindings are resolved
/// through the environment record, so `sum` costs a VM op per iteration for
/// reasons that have nothing to do with the prototype walk, and the parks
/// would dominate the measurement of a fix that is about `o.value`.
fn deep_read_program(n: usize) -> String {
    format!(
        "var o = {{ value: 7 }};\n\
         for (var k=0;k<10;k++) o = Object.create(o);\n\
         function run(o, n) {{ var sum = 0; for (var i=0;i<n;i++) sum += o.value; return sum; }}\n\
         print(run(o, {n}));\n"
    )
}

/// Minimum of three wall-clock runs (user CPU is not available to a test
/// harness; the minimum of the wall clock is the closest robust proxy).
fn best_of_three(jx: &Path, tier: Option<&str>, tag: &str, src: &str) -> Duration {
    let mut best = Duration::from_secs(3600);
    for rep in 0..3 {
        let start = Instant::now();
        let run = run_with(jx, tier, &format!("{tag}{rep}"), src);
        let took = start.elapsed();
        assert!(
            matches!(run.outcome, Outcome::Ok),
            "{}: expected exit 0, got {}",
            tag,
            run.describe()
        );
        if took < best {
            best = took;
        }
    }
    best
}

/// The per-iteration cost of a deep-chain read loop must not grow with the
/// iteration count.
///
/// Before the fix every read parked on the VM (one `baseline-frame` add +
/// delete on the global record per iteration), so a 10-level chain read
/// 80 000 times took ~19.5 s against ~0.26 s for 5 000 — per-iteration cost
/// climbing from 53 µs to 244 µs (4.6× over 16× the work). After the fix the
/// release artifact holds ~1 µs/iter *flat* (measured at 5 k…200 k).
///
/// This harness runs whatever `jx` the test build produced, and CI builds it
/// with `--no-default-features` (unoptimised, no native backend), where the
/// absolute cost is ~80× higher and a small residual growth from elsewhere in
/// that build remains. So the assertion is on the *per-iteration* growth
/// between a small and a large run — the scale-free statement "the loop is
/// linear" — with a 3× tolerance: the fixed build measures 1.0–1.6×, the
/// quadratic park path measured 4.6×.
#[test]
fn deep_chain_reads_scale_linearly() {
    let Some(jx) = binary() else { return };
    let small = 5_000usize;
    let large = 80_000usize;
    let t_small = best_of_three(&jx, None, "scale_small", &deep_read_program(small));
    let t_large = best_of_three(&jx, None, "scale_large", &deep_read_program(large));
    let per_small = t_small.as_secs_f64() * 1e6 / small as f64;
    let per_large = t_large.as_secs_f64() * 1e6 / large as f64;
    let growth = per_large / per_small.max(1e-9);
    println!(
        "deep-chain reads: {small} iters {:?} ({per_small:.2} µs/iter), \
         {large} iters {:?} ({per_large:.2} µs/iter), per-iter growth {growth:.2}x \
         for {:.0}x the work",
        t_small,
        t_large,
        large as f64 / small as f64
    );
    assert!(
        growth <= 3.0,
        "deep-chain reads are not linear: {per_small:.2} µs/iter at {small} iterations but \
         {per_large:.2} µs/iter at {large} ({growth:.2}x growth) — the quadratic park path returned?"
    );
    // A generous absolute backstop for a machine that is simply very slow;
    // the ratio above is the real assertion.
    assert!(
        t_large < Duration::from_secs(120),
        "{large} deep-chain reads took {:?}",
        t_large
    );
}

/// The deep-chain read must be answered by the native lane, not by parking
/// the frame on the VM for every element.
///
/// `--tier=hybrid` is passed so the driver emits its tier trace (the granular
/// stats line is only printed in trace mode), and the park count is the
/// *deterministic* signal: it does not depend on how fast the machine is.
/// Measured on the release artifact for this exact program (2 000 reads):
/// depth 1 parks 15 times, depth 10 parked **2 060** times before the fix and
/// **60** after it — the parks are now the module prologue, and the walk depth
/// costs nothing.
#[test]
fn deep_chain_reads_do_not_park() {
    let Some(jx) = binary() else { return };
    let n = 2_000usize;
    let run = run_with(&jx, Some("--tier=hybrid"), "nopark", &deep_read_program(n));
    assert!(matches!(run.outcome, Outcome::Ok), "nopark: {}", run.describe());
    let Some(line) = run.stderr.lines().find(|l| l.contains("JX-GRANULAR-STATS")) else {
        // A build without the per-function native tier has no granular stats
        // at all; the timing test is the only guard there. Say so loudly.
        println!(
            "SKIP: no JX-GRANULAR-STATS from this build (no per-function native tier?):\n{}",
            run.stderr
        );
        return;
    };
    let vm_ops: usize = line
        .split_whitespace()
        .find_map(|f| f.strip_prefix("vm_op_calls="))
        .and_then(|v| v.parse().ok())
        .unwrap_or(usize::MAX);
    println!("deep-chain read loop: {n} iterations, {line}");
    assert!(
        vm_ops < n / 4,
        "the deep-chain reads still park on the VM: vm_op_calls={vm_ops} for {n} reads ({line})"
    );
}
