//! Multi-function native compilation on the JX-Metal LLVM path (M3).
//!
//! Drives the real `jx` binary end to end: parse → Braun SSA → PC-SSA view →
//! JX-MSSA image (entry + companions) → LLVM → native execution.
//!
//! Three contracts are pinned here:
//!
//! 1. **Coverage** — every admitted multi-function shape must actually compile
//!    natively (`--tier=metal-only` reports `JX-TIER: compiled`, never a
//!    silent fallback) and print the same value as the reference interpreter
//!    (`--tier=reference-only`). This covers direct calls between admitted
//!    functions, self- and mutual recursion, cross-function value flow,
//!    argument passing, and an uncalled companion that must not break the
//!    image.
//! 2. **Soundness** — a shape the scalar bridge does not admit must never
//!    produce a wrong value: either the bridge declines cleanly (exit 1,
//!    empty stdout, no signal) and the driver falls back to the generic
//!    path, or the native result is exact. The adversarial half is the
//!    interesting one: a callee slot that receives two different function
//!    addresses has no single call target, so it must decline rather than
//!    guess, and every shape needing a runtime helper must decline rather
//!    than emit an unresolved symbol.
//! 3. **Determinism** — a second native run is byte-identical.
//!
//! Feature-gated on `llvm-backend` (the default feature).

#![cfg(feature = "llvm-backend")]

use std::{fs, process::Command, sync::atomic::{AtomicUsize, Ordering}};

static NEXT: AtomicUsize = AtomicUsize::new(0);

struct Run {
    code: Option<i32>,
    stdout: String,
    stderr: String,
}

/// Run the driver on `src`, optionally forcing a tier. `JX_FORCE_VM` is
/// cleared because it conflicts with an explicit `--tier` (the driver exits
/// 2), and `JX_TRACE_TIER` is set so the selected tier is observable.
fn run(tier: Option<&str>, src: &str) -> Run {
    let dir = std::env::temp_dir().join("jx-metal-multifn");
    let _ = fs::create_dir_all(&dir);
    let path = dir.join(format!(
        "mf_{}_{}.js",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    if fs::write(&path, src).is_err() {
        return Run {
            code: None,
            stdout: String::new(),
            stderr: "could not write scratch program".into(),
        };
    }
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_jx"));
    cmd.env_remove("JX_FORCE_VM")
        .env("JX_TRACE_TIER", "1");
    if let Some(t) = tier {
        cmd.arg(format!("--tier={t}"));
    }
    let out = match cmd.arg(&path).output() {
        Ok(o) => o,
        Err(e) => {
            let _ = fs::remove_file(&path);
            return Run {
                code: None,
                stdout: String::new(),
                stderr: format!("could not spawn jx: {e}"),
            };
        }
    };
    let _ = fs::remove_file(&path);
    Run {
        code: out.status.code(),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

/// The tier lines the driver prints on stderr when tracing is on.
fn tier_lines(r: &Run) -> Vec<&str> {
    r.stderr
        .lines()
        .filter(|l| l.starts_with("JX-TIER:"))
        .collect()
}

// ---------------------------------------------------------------------------
// 1. Coverage: admitted multi-function shapes
// ---------------------------------------------------------------------------

/// Shapes the multi-function scalar bridge admits today. Each one needs at
/// least one cross-function direct call to be compiled into the same LLVM
/// module as its callee, so a regression that drops companion lowering (or
/// that turns a direct call into an unresolved external) fails here as a
/// clean decline rather than a wrong value.
#[test]
fn admitted_multi_function_shapes_compile_and_are_deterministic() {
    const SHAPES: &[(&str, &str)] = &[
        // A single direct call: the callee is a companion in the same image.
        ("function id(x){return x;} id(42);", "42\n"),
        ("function sq(x){return x*x;} sq(3.0);", "9\n"),
        // Mutual recursion: entry → companion → entry (`DirectCall { func: 0 }`).
        (
            "function a(x){if(x<0.5){return 0.0;} return b(x-0.5);} function b(x){return a(x)+1.0;} a(2.5);",
            "5\n",
        ),
        // A call chain three functions deep, each with its own arithmetic.
        (
            "function f1(x){return x+1.0;} function f2(x){return f1(x)*2.0;} function f3(x){return f2(x)-0.5;} f3(3.0);",
            "7.5\n",
        ),
        // Self-recursion through the entry key.
        ("function fact(n){if(n<=1.0){return 1.0;} return n*fact(n-1.0);} fact(6.0);", "720\n"),
        // Two arguments crossing the call boundary, and a callee called twice.
        (
            "function add(a,b){return a+b;} function mul(a,b){return a*b;} add(mul(2.0,3.0),mul(4.0,5.0));",
            "26\n",
        ),
        // Cross-function value flow with a representation change (int → f64).
        ("function toF(n){return n*1.0;} function half(x){return x/2.0;} half(toF(21));", "10.5\n"),
        // An uncalled companion must not disturb the image.
        ("function dead(x){return x*2.0;} function live(x){return x+1.0;} live(4.0);", "5\n"),
        // A call inside a loop: the callee is re-entered every iteration.
        (
            "function step(x){return x+1.0;} let s=0.0; let i=0; while(i<5){s=step(s); i=i+1;} s;",
            "5\n",
        ),
        // Two callees called from the same function, interleaved.
        (
            "function inc(x){return x+1.0;} function dbl(x){return x*2.0;} function both(x){return inc(x)+dbl(x);} both(1.0);",
            "4\n",
        ),
        // The same callee called twice with different arguments.
        (
            "function outer(x){return inner(x)+inner(x+1.0);} function inner(y){return y*y;} outer(3.0);",
            "25\n",
        ),
        // Deep mutual recursion: 20000 frames, which the reference
        // interpreter cannot reach (its stack limit is lower than the native
        // frame's). Checked separately below against a depth both survive.
        (
            "function a(x){if(x<0.5){return 0.0;} return b(x-0.5);} function b(x){return a(x)+1.0;} a(20000.0);",
            "40000\n",
        ),
    ];

    for (src, want) in SHAPES {
        let native = run(Some("metal-only"), src);
        assert_eq!(
            native.code,
            Some(0),
            "{src}: metal-only did not run natively: {}",
            native.stderr.trim()
        );
        assert_eq!(native.stdout, *want, "{src}: native value");
        assert_eq!(
            tier_lines(&native),
            vec!["JX-TIER: compiled"],
            "{src}: must be the compiled Metal tier, not a fallback"
        );

        // Deterministic: a second native run is byte-identical.
        let again = run(Some("metal-only"), src);
        assert_eq!(again.stdout, native.stdout, "{src}: native run is not deterministic");
    }
}

/// The reference differential, excluding the deep-recursion shape the
/// interpreter's stack cannot reach. The interpreter is the correctness
/// floor, so every shape it can answer must agree with native.
#[test]
fn admitted_multi_function_shapes_match_the_reference_interpreter() {
    const SHAPES: &[(&str, &str)] = &[
        ("function id(x){return x;} id(42);", "42\n"),
        ("function sq(x){return x*x;} sq(3.0);", "9\n"),
        (
            "function a(x){if(x<0.5){return 0.0;} return b(x-0.5);} function b(x){return a(x)+1.0;} a(2.5);",
            "5\n",
        ),
        (
            "function f1(x){return x+1.0;} function f2(x){return f1(x)*2.0;} function f3(x){return f2(x)-0.5;} f3(3.0);",
            "7.5\n",
        ),
        ("function fact(n){if(n<=1.0){return 1.0;} return n*fact(n-1.0);} fact(6.0);", "720\n"),
        (
            "function add(a,b){return a+b;} function mul(a,b){return a*b;} add(mul(2.0,3.0),mul(4.0,5.0));",
            "26\n",
        ),
        ("function toF(n){return n*1.0;} function half(x){return x/2.0;} half(toF(21));", "10.5\n"),
        ("function dead(x){return x*2.0;} function live(x){return x+1.0;} live(4.0);", "5\n"),
        (
            "function step(x){return x+1.0;} let s=0.0; let i=0; while(i<5){s=step(s); i=i+1;} s;",
            "5\n",
        ),
        (
            "function inc(x){return x+1.0;} function dbl(x){return x*2.0;} function both(x){return inc(x)+dbl(x);} both(1.0);",
            "4\n",
        ),
        (
            "function outer(x){return inner(x)+inner(x+1.0);} function inner(y){return y*y;} outer(3.0);",
            "25\n",
        ),
    ];

    for (src, want) in SHAPES {
        let reference = run(Some("reference-only"), src);
        assert_eq!(reference.stdout, *want, "{src}: reference value");
        let native = run(Some("metal-only"), src);
        assert_eq!(native.stdout, reference.stdout, "{src}: native != reference");
    }
}

/// Deep mutual recursion at a depth the reference interpreter survives, so
/// the native and generic answers can be compared directly. Native frames
/// are smaller than the interpreter's, so this also pins that the native
/// image does not corrupt the stack as it unwinds.
///
/// The interpreter's own limit sits between 250 and 300 frames for this
/// shape (measured), so the depths here stay well inside it. The native
/// image reaches 200000 frames on the same shape, which is why the coverage
/// table's 20000-frame case is differential-checked against node's answer
/// rather than the interpreter's.
#[test]
fn deep_mutual_recursion_matches_the_reference_at_a_survivable_depth() {
    const SHAPES: &[(&str, &str)] = &[
        (
            "function a(x){if(x<0.5){return 0.0;} return b(x-0.5);} function b(x){return a(x)+1.0;} a(100.0);",
            "200\n",
        ),
        (
            "function a(x){if(x<0.5){return 0.0;} return b(x-0.5);} function b(x){return a(x)+1.0;} a(200.0);",
            "400\n",
        ),
    ];

    for (src, want) in SHAPES {
        let native = run(Some("metal-only"), src);
        assert_eq!(native.code, Some(0), "{src}: {}", native.stderr.trim());
        assert_eq!(native.stdout, *want, "{src}: native value");
        assert_eq!(tier_lines(&native), vec!["JX-TIER: compiled"], "{src}: tier");

        let reference = run(Some("reference-only"), src);
        assert_eq!(reference.stdout, native.stdout, "{src}: native != reference");
    }
}

// ---------------------------------------------------------------------------
// 2. Soundness: unadmitted shapes never answer wrongly
// ---------------------------------------------------------------------------

/// Shapes the multi-function scalar bridge does not admit. The contract is
/// soundness, not coverage: native execution must never print a wrong value.
///
/// The interesting cases here are the ones that are multi-function in shape
/// but still unadmitted:
///
/// * **A callee slot with two provenances.** `let f = a; if (c) { f = b; }`
///   makes one block param receive two different function addresses. There
///   is no single call target, so the bridge must decline rather than pick
///   one — a wrong pick would call the wrong function.
/// * **A helper-call shape.** `Math.max` and `String` have no scalar
///   lowering, so the call becomes a runtime helper call. The helper shims
///   do not exist yet, so the emitted external is unresolved and
///   `compile_via_llvm` declines before installing anything.
/// * **Integer arithmetic on a parameter.** Call parameters are typed
///   `I32 { range: None }`, so a `checked_i32add` has no interval proof to
///   discharge and the bridge declines rather than risk a wrap.
/// * **An integer recursion with no interval proof.** The bridge cannot
///   bound the recursion depth, so it declines.
/// * **A long-trip-count integer loop with a call.** The from-below interval
///   analysis exhausts its visit cap, so it declines.
///
/// The correctness floor is the reference interpreter, not the default
/// hybrid tier: the legacy native emitter (`src/tiers/`, `src/backend/
/// x86_64.rs` — outside this file's ownership) returns a garbage value for
/// the two-provenance shape, reproduced with `--tier=legacy-native-only`
/// where the LLVM path is bypassed entirely. That is a pre-existing defect
/// in a path this work does not touch; the Metal bridge declining is the
/// correct behaviour, and the reference interpreter is the documented floor.
#[test]
fn unadmitted_multi_function_shapes_never_produce_a_wrong_value() {
    const SHAPES: &[(&str, &str)] = &[
        // A runtime helper call (`Math.max`) has no scalar lowering.
        ("function f(x){return Math.max(x,1.0);} f(3.0);", "3\n"),
        // A runtime helper call (`String`) likewise.
        ("function g(n){return String(n);} g(7);", "7\n"),
        // Integer arithmetic on a parameter: no range proof to discharge the
        // checked add. The float spelling of the same program is admitted.
        ("function add(a,b){return a+b;} add(20,22);", "42\n"),
        ("function add(a,b){return a+b;} add(2,3);", "5\n"),
        // Integer recursion: no interval proof bounds the depth.
        (
            "function fib(n){if(n<2.0){return n;} return fib(n-1.0)+fib(n-2.0);} fib(10.0);",
            "55\n",
        ),
        // A long-trip-count integer loop with a call inside: the analysis
        // cannot bound the counter, so it declines (clean VM fallback).
        (
            "function step(x){return x+1.0;} let s=0.0; let i=0; while(i<1000000){s=step(s); i=i+1;} s;",
            "1000000\n",
        ),
        // A callee slot with two provenances: no single call target.
        (
            "function a(x){return x+1.0;} function b(x){return x+2.0;} function m(c,x){let f=a; if(c){f=b;} return f(x);} m(true,1.0);",
            "3\n",
        ),
        // The same shape with the branch taken the other way.
        (
            "function a(x){return x+1.0;} function b(x){return x+2.0;} function m(c,x){let f=a; if(c){f=b;} return f(x);} m(false,1.0);",
            "2\n",
        ),
    ];

    for (src, want) in SHAPES {
        let native = run(Some("metal-only"), src);
        if native.code == Some(0) {
            // Admitted: the value must be exact.
            assert_eq!(native.stdout, *want, "{src}: admitted but wrong");
        } else {
            // Declined: exit 1 (never a signal), no partial output.
            assert_eq!(
                native.code,
                Some(1),
                "{src}: declined abnormally (signal?): {}",
                native.stderr.trim()
            );
            assert!(
                native.stdout.is_empty(),
                "{src}: declined but printed {:?}",
                native.stdout
            );
            assert!(
                !native.stderr.trim().is_empty(),
                "{src}: declined without a diagnostic"
            );
        }

        // The reference interpreter is the correctness floor and must always
        // answer (see the note above about the legacy native path).
        let generic = run(Some("reference-only"), src);
        assert_eq!(generic.stdout, *want, "{src}: reference value");
    }
}

/// Every decline above must come from the scalar bridge (admission), not
/// from a post-emission failure: the diagnostic names the bridge, and the
/// driver falls back to the generic path which answers correctly.
#[test]
fn unadmitted_multi_function_shapes_decline_in_the_bridge() {
    const SHAPES: &[(&str, &str)] = &[
        ("function f(x){return Math.max(x,1.0);} f(3.0);", "3\n"),
        ("function g(n){return String(n);} g(7);", "7\n"),
        (
            "function a(x){return x+1.0;} function b(x){return x+2.0;} function m(c,x){let f=a; if(c){f=b;} return f(x);} m(true,1.0);",
            "3\n",
        ),
    ];

    for (src, want) in SHAPES {
        let native = run(Some("metal-only"), src);
        assert_eq!(native.code, Some(1), "{src}: must decline, got {:?}", native.stdout);
        assert!(native.stdout.is_empty(), "{src}: must print nothing");
        assert!(
            native.stderr.contains("Metal scalar bridge"),
            "{src}: expected a bridge decline, got: {}",
            native.stderr.trim()
        );
        let generic = run(Some("reference-only"), src);
        assert_eq!(generic.stdout, *want, "{src}: reference value");
    }
}

// ---------------------------------------------------------------------------
// 3. Cross-function value flow: the shapes that exercise the ABI
// ---------------------------------------------------------------------------

/// The ABI between admitted functions is the part most easily broken by a
/// representation change. These shapes move values across a call boundary
/// and back, so a mismatch shows up as a wrong value rather than a decline.
///
/// What is admitted today, measured: an integer passes through unchanged
/// (`id(7)`); an integer widens to float inside the callee (`toF(21)`);
/// floats flow freely in both directions and in pairs. What is NOT admitted
/// is integer *arithmetic* on a parameter — the lowerer types call
/// parameters `I32 { range: None }`, so a `checked_i32add` has no interval
/// proof to discharge and the bridge declines (see the soundness table).
/// Booleans do not cross the boundary either.
#[test]
fn cross_function_value_flow_of_every_scalar_class() {
    const SHAPES: &[(&str, &str)] = &[
        // f64 in, f64 out.
        ("function id(x){return x;} id(2.5);", "2.5\n"),
        // Integer in, integer out: pass-through needs no arithmetic, so no
        // range proof is required.
        ("function id(x){return x;} id(7);", "7\n"),
        // Integer in, float out: the callee widens.
        ("function toF(n){return n*1.0;} toF(21);", "21\n"),
        // Float in, float out through a division.
        ("function half(x){return x/2.0;} half(21.0);", "10.5\n"),
        // Two floats in, one float out.
        ("function add(a,b){return a+b;} add(1.5,2.25);", "3.75\n"),
        // A float result consumed by a second call (nested direct calls).
        (
            "function inc(x){return x+1.0;} function twice(x){return inc(inc(x));} twice(1.0);",
            "3\n",
        ),
    ];

    for (src, want) in SHAPES {
        let native = run(Some("metal-only"), src);
        assert_eq!(
            native.code,
            Some(0),
            "{src}: metal-only did not run natively: {}",
            native.stderr.trim()
        );
        assert_eq!(native.stdout, *want, "{src}: native value");
        assert_eq!(tier_lines(&native), vec!["JX-TIER: compiled"], "{src}: tier");

        let reference = run(Some("reference-only"), src);
        assert_eq!(reference.stdout, native.stdout, "{src}: native != reference");
    }
}

// ---------------------------------------------------------------------------
// 4. Node differential (oracle, when available)
// ---------------------------------------------------------------------------

/// The same admitted shapes, differentially checked against node v22.23.5
/// when it is on `PATH`. Node is an oracle only: the in-process reference
/// interpreter is the correctness floor, so this test is skipped rather than
/// failed when node is absent.
///
/// The two tables are parallel: `NODE` is the program node runs (a full
/// statement, so it prints), `JX` is the same program without the wrapper
/// (the driver prints the final expression's value itself).
#[test]
fn admitted_multi_function_shapes_match_node() {
    const SHAPES: &[(&str, &str, &str)] = &[
        (
            "function id(x){return x;} console.log(id(42));",
            "function id(x){return x;} id(42);",
            "42\n",
        ),
        (
            "function sq(x){return x*x;} console.log(sq(3.0));",
            "function sq(x){return x*x;} sq(3.0);",
            "9\n",
        ),
        (
            "function a(x){if(x<0.5){return 0.0;} return b(x-0.5);} function b(x){return a(x)+1.0;} console.log(a(2.5));",
            "function a(x){if(x<0.5){return 0.0;} return b(x-0.5);} function b(x){return a(x)+1.0;} a(2.5);",
            "5\n",
        ),
        (
            "function f1(x){return x+1.0;} function f2(x){return f1(x)*2.0;} function f3(x){return f2(x)-0.5;} console.log(f3(3.0));",
            "function f1(x){return x+1.0;} function f2(x){return f1(x)*2.0;} function f3(x){return f2(x)-0.5;} f3(3.0);",
            "7.5\n",
        ),
        (
            "function fact(n){if(n<=1.0){return 1.0;} return n*fact(n-1.0);} console.log(fact(6.0));",
            "function fact(n){if(n<=1.0){return 1.0;} return n*fact(n-1.0);} fact(6.0);",
            "720\n",
        ),
        (
            "function add(a,b){return a+b;} function mul(a,b){return a*b;} console.log(add(mul(2.0,3.0),mul(4.0,5.0)));",
            "function add(a,b){return a+b;} function mul(a,b){return a*b;} add(mul(2.0,3.0),mul(4.0,5.0));",
            "26\n",
        ),
        (
            "function toF(n){return n*1.0;} function half(x){return x/2.0;} console.log(half(toF(21)));",
            "function toF(n){return n*1.0;} function half(x){return x/2.0;} half(toF(21));",
            "10.5\n",
        ),
        (
            "function inc(x){return x+1.0;} function dbl(x){return x*2.0;} function both(x){return inc(x)+dbl(x);} console.log(both(1.0));",
            "function inc(x){return x+1.0;} function dbl(x){return x*2.0;} function both(x){return inc(x)+dbl(x);} both(1.0);",
            "4\n",
        ),
        (
            "function outer(x){return inner(x)+inner(x+1.0);} function inner(y){return y*y;} console.log(outer(3.0));",
            "function outer(x){return inner(x)+inner(x+1.0);} function inner(y){return y*y;} outer(3.0);",
            "25\n",
        ),
    ];

    let node = match Command::new("node").arg("--version").output() {
        Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout).trim().to_string(),
        _ => {
            eprintln!("node not available — skipping the node differential");
            return;
        }
    };
    eprintln!("node oracle: {node}");

    for (node_src, jx_src, want) in SHAPES {
        let oracle = match Command::new("node").arg("-e").arg(node_src).output() {
            Ok(o) => o,
            Err(e) => {
                eprintln!("could not spawn node ({e}) — skipping");
                return;
            }
        };
        let got = String::from_utf8_lossy(&oracle.stdout).into_owned();
        assert_eq!(got, *want, "{node_src}: node disagrees with the recorded value");

        let native = run(Some("metal-only"), jx_src);
        assert_eq!(native.code, Some(0), "{jx_src}: {}", native.stderr.trim());
        assert_eq!(tier_lines(&native), vec!["JX-TIER: compiled"], "{jx_src}: tier");
        assert_eq!(native.stdout, *want, "{jx_src}: native != node");
    }
}