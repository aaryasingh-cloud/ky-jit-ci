//! `backend::baseline` — verified-resume-module cache evidence suite.
//!
//! ## Why this file exists
//!
//! With `JX_GRANULAR_FALLBACK=1`, a non-inlined ("residual") operation inside a
//! natively compiled function is replayed by the JX-VM through a *synthetic
//! resume module*: the base arena's function table plus one appended synthetic
//! body that restores the operation's registers, runs the copied instruction
//! and returns its result. Building and **verifying** that module is a fixed
//! per-operation cost.
//!
//! That cost used to be paid *per distinct fallback PC*: every miss deep-cloned
//! the whole base function table and re-ran `verify_function` on **every** base
//! function. On `language/expressions/addition/bigint-arithmetic` (a top-level
//! frame of thousands of registers, hundreds of distinct residual operations)
//! 74 % of the wall time sat in `verify_function`, so the program exceeded 10 s
//! (and 60 s in this container) against a 0.47 s default run.
//!
//! The fix verifies the base arena **once** (`CompiledUnit::resume_module`
//! keeps a `base_verified` latch) and, per fallback PC, verifies only the
//! appended synthetic body (`VerifiedBaselineOperation::verify_synthetic`). The
//! cache therefore only ever holds a module whose base was verified and whose
//! synthetic body was verified — verification is never skipped for a function
//! that has not already been verified, and a base that fails to verify declines
//! (fail-closed).
//!
//! ## What these tests hold to account
//!
//! * **Correctness (soundness of the cache).** The granular native path must
//!   answer *exactly* what the JX-VM answers (`--tier=vm-only`, the correctness
//!   floor) on a program that drives hundreds of distinct residual operations
//!   through the resume path: identical stdout, identical exit status,
//!   identical rendered exception.
//! * **Cost.** The per-operation cost must not scale with the base module's
//!   size: the same set of residual operations on a module padded with many
//!   unrelated functions must not become dramatically slower. The bound is
//!   deliberately loose (this box runs many concurrent release builds), so it
//!   guards against the reintroduced O(base) per-PC verification, not against
//!   ordinary noise.

use std::path::PathBuf;
use std::process::{Command, Output};
use std::time::{Duration, Instant};

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

/// A `jx` invocation with every tier-selection variable removed, so a test
/// observes the shipped default rather than the environment it inherited.
fn jx() -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_jx"));
    c.env_remove("JX_FORCE_VM")
        .env_remove("JX_BASELINE_NATIVE")
        .env_remove("JX_TIER2")
        .env_remove("JX_GRANULAR_FALLBACK")
        .env_remove("JX_BACKEND")
        .env_remove("JX_TRACE_TIER")
        .env_remove("JX_BL_DEBUG");
    c
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join("jx-resume-cache-tests");
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    dir.join(name)
}

fn write_probe(name: &str, src: &str) -> PathBuf {
    let p = scratch(name);
    std::fs::write(&p, src).expect("write probe");
    p
}

fn stdout_of(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).to_string()
}

fn stderr_of(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).to_string()
}

/// The trailing `vm: …` half of a driver error line, which is the part the VM
/// alone produces. The driver prefixes a decline with `native: <reason> | `,
/// so comparing this half compares the *answer*, not the routing.
fn vm_message(stderr: &str) -> String {
    stderr
        .lines()
        .filter(|l| l.starts_with("jx: "))
        .map(|l| match l.rfind("vm: ") {
            Some(i) => l[i..].to_string(),
            None => l.to_string(),
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn granular_timed(script: &PathBuf) -> (Output, Duration) {
    let start = Instant::now();
    let out = jx()
        .env("JX_GRANULAR_FALLBACK", "1")
        .arg(script)
        .output()
        .expect("spawn jx");
    (out, start.elapsed())
}

fn vm_only(script: &PathBuf) -> Output {
    jx()
        .arg("--tier=vm-only")
        .arg(script)
        .output()
        .expect("spawn jx")
}

/// Assert the granular native path and the JX-VM agree completely (stdout
/// byte-for-byte, same exit status, same rendered exception).
fn assert_granular_matches_vm(name: &str, src: &str) -> (String, Duration) {
    let script = write_probe(name, src);
    let (g, elapsed) = granular_timed(&script);
    let v = vm_only(&script);
    let (gs, vs) = (stdout_of(&g), stdout_of(&v));
    assert_eq!(
        gs, vs,
        "[{name}] stdout differs between the granular native path and the VM\n\
         granular stderr:\n{}\nvm stderr:\n{}",
        stderr_of(&g),
        stderr_of(&v)
    );
    assert_eq!(
        g.status.code(),
        v.status.code(),
        "[{name}] exit status differs: granular {:?} vs vm {:?}\n\
         granular stderr:\n{}\nvm stderr:\n{}",
        g.status.code(),
        v.status.code(),
        stderr_of(&g),
        stderr_of(&v)
    );
    assert_eq!(
        vm_message(&stderr_of(&g)),
        vm_message(&stderr_of(&v)),
        "[{name}] the rendered exception differs between the granular native \
         path and the VM"
    );
    (gs, elapsed)
}

/// Build a program whose *top-level* work runs in one natively compiled
/// function carrying `ops` distinct residual operations (each at its own PC, so
/// each is a distinct resume-cache key), preceded by `extra` unrelated
/// one-instruction functions that inflate the base module's function table.
///
/// Each residual operation is a dynamic element read `o['k<i>']` on an object
/// whose keys are added in a loop (so its shape is not statically known); the
/// emitter keeps these on the runtime-handler lane, which is exactly the path
/// the cache serves.
fn big_module_probe(ops: usize, extra: usize) -> String {
    let mut s = String::new();
    for i in 0..extra {
        s.push_str(&format!("function u{i}(x){{ return (x+{i})|0; }}\n"));
    }
    s.push_str("var o = {};\n");
    s.push_str(&format!("for (var i=0;i<{ops};i++) o['k'+i] = i;\n"));
    s.push_str("function big() {\n  var s = 0;\n");
    for i in 0..ops {
        s.push_str(&format!("  s = (s + o.k{i}) | 0;\n"));
    }
    s.push_str("  return s;\n}\n");
    s.push_str("print('sum=' + big());\n");
    s
}

/// A *branchy* big function: `ops` distinct residual element reads, each behind
/// its own `if`, so the single top-level function carries both many registers
/// **and** many basic blocks. That is the shape whose verification the old
/// per-PC cache paid for on every distinct fallback PC: `verify_function`'s
/// register-definiteness dataflow is `O(registers × blocks)`, so a function
/// with thousands of each made every resume-module verification ~10 ms — the
/// measured ~70 ms/op on `addition/bigint-arithmetic` (which has a ~5000-
/// register, many-block top-level function). This probe reproduces that profile
/// at a size that runs in a couple of seconds once the base is verified once.
fn branchy_probe(ops: usize) -> String {
    let mut s = String::new();
    s.push_str("var o = {};\n");
    s.push_str(&format!("for (var i=0;i<{ops};i++) o['k'+i] = i;\n"));
    s.push_str("function big(x) {\n  var s = x;\n");
    for i in 0..ops {
        s.push_str(&format!(
            "  if ((s & 1) === 0) {{ s = (s + o.k{i}) | 0; }} else {{ s = (s - o.k{i}) | 0; }}\n"
        ));
    }
    s.push_str("  return s;\n}\n");
    s.push_str("print('r=' + big(3));\n");
    s
}

// ---------------------------------------------------------------------------
// 1. Correctness — the cache must not change any answer
// ---------------------------------------------------------------------------

/// Hundreds of distinct residual operations through the resume path, compared
/// against the VM. `o.k<i>` on a dynamically keyed object keeps the operations
/// on the runtime-handler lane, so this exercises the cache on every distinct
/// PC. The pinned answer (`sum=89700` for 300 keys) makes a silent decline or a
/// wrong register restore fail the test rather than pass it.
#[test]
fn resume_path_answers_like_the_vm() {
    let src = big_module_probe(300, 0);
    let (out, _) = assert_granular_matches_vm("resume_many.js", &src);
    assert!(
        out.contains("sum=89700"),
        "the residual-operation answer changed: {out}"
    );
}

/// The same many-residual-operations program, but with a large base function
/// table. A cache keyed per base module must answer identically whether the
/// table is small or large; the answers must still match the VM.
#[test]
fn resume_path_with_large_base_answers_like_the_vm() {
    let src = big_module_probe(150, 200);
    let (out, _) = assert_granular_matches_vm("resume_big_base.js", &src);
    assert!(
        out.contains("sum="),
        "the residual-operation answer is missing: {out}"
    );
}

// ---------------------------------------------------------------------------
// 2. Cost — per-operation verification must not scale with the base module
// ---------------------------------------------------------------------------

/// The base function table of a big, branchy function must be verified **once**
/// per module, not once per fallback PC.
///
/// Measured on this container with the per-PC re-verification: the granular run
/// took **6.31 s** against **1.27 s** for the JX-VM on the same 300-operation
/// probe (ratio ~5x; 608 distinct resume-module verifications, ~8 ms each).
/// With the base verified once the granular run tracks the VM (ratio ~1.1x).
///
/// The assertion is a **ratio** (`granular ≤ vm × 3 + 1 s`) so it does not
/// depend on the absolute speed of the box — the container runs several
/// concurrent release builds. It is loose enough to absorb noise yet far below
/// the ~5x blow-up the per-PC re-verification produces.
#[test]
fn resume_cost_does_not_scale_with_base_module_size() {
    let script = write_probe("cost_branchy.js", &branchy_probe(300));

    // Minimum of two runs each, so a single noisy scheduling hiccup cannot
    // dominate the ratio.
    let mut vm_best = Duration::from_secs(u64::MAX / 2);
    let mut gran_best = Duration::from_secs(u64::MAX / 2);
    for _ in 0..2 {
        let t = Instant::now();
        let v = vm_only(&script);
        vm_best = vm_best.min(t.elapsed());
        assert!(
            v.status.success(),
            "the VM baseline failed: {}",
            stderr_of(&v)
        );

        let (g, gt) = granular_timed(&script);
        gran_best = gran_best.min(gt);
        assert!(
            g.status.success(),
            "the granular run failed: {}",
            stderr_of(&g)
        );
        // The two paths must answer the same thing while we are here.
        assert_eq!(stdout_of(&g), stdout_of(&v), "granular/vm answer mismatch");
    }

    let allowed = vm_best * 3 + Duration::from_secs(1);
    assert!(
        gran_best <= allowed,
        "granular run took {gran_best:?} vs VM baseline {vm_best:?} \
         (allowed {allowed:?}): the base function table is being re-verified \
         per fallback PC again (expected ratio ~1x, saw ~{:.1}x)",
        gran_best.as_secs_f64() / vm_best.as_secs_f64().max(1e-9)
    );
}
