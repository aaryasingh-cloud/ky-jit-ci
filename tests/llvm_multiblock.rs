//! Multi-block (control-flow) admission for the JX-Metal LLVM path.
//!
//! Drives the real `jx` binary end to end: parse → Braun SSA → PC-SSA view →
//! JX-MSSA → LLVM → native execution.
//!
//! Two contracts are pinned here:
//!
//! 1. **Coverage** — every admitted shape must actually compile natively
//!    (`--tier=metal-only` reports `JX-TIER: compiled`, never a silent
//!    fallback), print the same value as the reference interpreter
//!    (`--tier=reference-only`), and be deterministic across runs. The
//!    `want` column is node v22.23.5's answer, checked when the shape was
//!    added; the reference interpreter is the in-process oracle.
//! 2. **Soundness** — a shape the scalar bridge does not admit must never
//!    produce a wrong value: either the bridge declines cleanly (exit 1,
//!    empty stdout, no signal) and the driver falls back to the generic
//!    path, or the native result is exact. This is the adversarial half:
//!    loop-carried accumulators the interval analysis cannot bound, an
//!    overflowing checked add, an unmodelled op, and a `JxValue`-typed merge
//!    all have to decline rather than wrap.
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
    let dir = std::env::temp_dir().join("jx-metal-multiblock");
    let _ = fs::create_dir_all(&dir);
    let path = dir.join(format!(
        "mb_{}_{}.js",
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
// 1. Coverage: admitted multi-block shapes
// ---------------------------------------------------------------------------

/// Shapes the multi-block scalar bridge admits today: if/else merges, while
/// and do-while loops, nested control flow, sequential loops, float loops,
/// and the numeric edge cases (signed zero, NaN, Infinity) that C5 requires
/// to be exact. Every one must reach the compiled Metal tier.
#[test]
fn admitted_multi_block_shapes_compile_and_match_the_reference() {
    const SHAPES: &[(&str, &str)] = &[
        // if/else merges (φ at the join, values crossing block params).
        ("let a=1; let b=2; if(a<b){a=a+b;}else{a=a-b;} a;", "3\n"),
        ("let a=1; if(a>5){a=100;}else{a=2;} a;", "2\n"),
        ("let a=1; let b=2; let c=3; if(a<b){if(b<c){a=1;}else{a=2;}}else{a=3;} a;", "1\n"),
        ("let a=1; let b=0; if(a>b){b=1;}else{b=0;} b;", "1\n"),
        ("let x=1; if(x>0){x=10;} if(x>5){x=100;} x;", "100\n"),
        ("let x=5; let y=x; if(x>0){y=x*2;}else{y=0-x;} y;", "10\n"),
        // while loops (header φ, back edge, loop-carried counter).
        ("let i=0; while(i<5){i=i+1;} i;", "5\n"),
        ("let i=0; while(i<0){i=i+1;} i;", "0\n"),
        ("let i=0; while(i<3){i=i+1;} let j=0; while(j<4){j=j+1;} i*10+j;", "34\n"),
        // do-while (condition at the bottom, body always runs once).
        ("let i=0; do{i=i+1;}while(i<5); i;", "5\n"),
        ("let i=10; do{i=i-1;}while(i>5); i;", "5\n"),
        // nested control flow (if inside while, φ chain across merges).
        ("let i=0; let j=0; while(i<3){ if(j<2){j=j+1;}else{j=0;} i=i+1;} i+j;", "3\n"),
        ("let i=0; let j=0; while(i<4){ if(j<2){j=j+1;}else{j=0;} i=i+1;} i*10+j;", "41\n"),
        // float loops (f64 φ, unchecked f64 add, FCmp condition).
        ("let x=0.0; while(x<10.0){x=x+1.0;} x;", "10\n"),
        ("let i=0; let s=0.0; while(i<4){s=s+1.5; i=i+1;} s;", "6\n"),
        ("let n=3.0; let s=0.0; let i=0; while(i<3){s=s+n; i=i+1;} s;", "9\n"),
        ("let x=8.0; let i=0; while(i<3){x=x/2.0; i=i+1;} x;", "1\n"),
        // Long-trip-count loops the analysis still bounds. A float loop is
        // not range-analysed at all (f64 add is unchecked, the condition is
        // an FCmp), so a million iterations compile; the nested shape bounds
        // `j` by refinement, so a thousand outer iterations compile too.
        ("let x=0.0; while(x<1000000.0){x=x+1.0;} x;", "1000000\n"),
        (
            "let i=0; let j=0; while(i<1000){ if(j<500){j=j+1;}else{j=0;} i=i+1;} i*1000+j;",
            "1000499\n",
        ),
        // C5 numeric edges: signed zero, NaN, Infinity — exact, not wrapped.
        ("let x=0.0; let y=-1.0; x*y;", "-0\n"),
        ("-0.0;", "-0\n"),
        ("let x=0.0; let y=0.0; x-y;", "0\n"),
        ("0.0/0.0;", "NaN\n"),
        ("let x=1.0; let i=0; while(i<2){x=0.0/0.0; i=i+1;} x;", "NaN\n"),
        ("1.0/0.0;", "Infinity\n"),
        ("let a=2.0; let b=a*a*a*a; b;", "16\n"),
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

        // Differential: the reference interpreter is the correctness floor.
        let reference = run(Some("reference-only"), src);
        assert_eq!(reference.stdout, native.stdout, "{src}: native != reference");

        // Deterministic: a second native run is byte-identical.
        let again = run(Some("metal-only"), src);
        assert_eq!(again.stdout, native.stdout, "{src}: native run is not deterministic");
    }
}

// ---------------------------------------------------------------------------
// 2. Soundness: unadmitted shapes never answer wrongly
// ---------------------------------------------------------------------------

/// Shapes the scalar bridge does not admit. The contract is soundness, not
/// coverage: native execution must never print a wrong value. Today every
/// one of these declines (loop-carried accumulators the from-below interval
/// analysis cannot bound, an overflowing checked add, an unmodelled op, a
/// `JxValue`-typed merge, and shapes needing runtime calls); if a future
/// analysis admits one, the value must still be exact.
#[test]
fn unadmitted_shapes_never_produce_a_wrong_value() {
    const SHAPES: &[(&str, &str)] = &[
        // Loop-carried accumulators: the header equation has no finite
        // fixpoint from below, so the analysis declines.
        ("let s=0; for(let i=0;i<10;i=i+1){s=s+i;} s;", "45\n"),
        ("let s=0; let i=1; while(i<=10){s=s+i;i=i+1;} s;", "55\n"),
        // A long-trip-count *integer* counter: from below the header range
        // grows one step per analysis round, so a million iterations exhaust
        // the visit cap. Sound (clean VM fallback), just imprecise.
        ("let i=0; while(i<1000000){i=i+1;} i;", "1000000\n"),
        // Overflowing checked add: exact math, so the trap is a deopt
        // contract — the bridge must not wrap to a negative i32.
        ("let a=2000000000; let b=2000000000; a+b;", "4000000000\n"),
        ("let a=46341; let b=46341; a*b;", "2147488281\n"),
        // Unmodelled op (modulo) inside a loop.
        ("let i=0; let t=0; while(i<5){ if(i%2===0){t=t+10;}else{t=t+1;} i=i+1;} t;", "32\n"),
        // A merge typed `JxValue` by the lowerer has no scalar machine type.
        ("let a=5; let b = a<3 ? 10 : 20; b;", "20\n"),
        // Shapes that need runtime calls: the externals gate rejects any
        // emitted call to an undefined symbol, so these must decline.
        ("let s=\"a\"+\"b\"; s;", "ab\n"),
        ("let o={x:1}; o.x;", "1\n"),
        ("let a=[1,2,3]; a[1];", "2\n"),
        ("Math.sqrt(16.0);", "4\n"),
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

        // The generic path is the correctness floor and must always answer.
        let generic = run(None, src);
        assert_eq!(generic.stdout, *want, "{src}: generic fallback value");
    }
}

// ---------------------------------------------------------------------------
// 3. The externals gate is what makes the call-free subset safe
// ---------------------------------------------------------------------------

/// A program whose only non-scalar work is a runtime call must be declined
/// by the scalar bridge rather than emitted with an unresolved symbol: an
/// undefined symbol in the object produces a relocation with `shndx == 0`,
/// which `compile_via_llvm` rejects before any code is installed.
#[test]
fn shapes_needing_runtime_calls_decline_before_emission() {
    const SHAPES: &[(&str, &str)] = &[
        ("let s=\"a\"+\"b\"; s;", "ab\n"),
        ("let o={x:1}; o.x;", "1\n"),
        ("let a=[1,2,3]; a[1];", "2\n"),
    ];
    for (src, want) in SHAPES {
        let native = run(Some("metal-only"), src);
        assert_eq!(native.code, Some(1), "{src}: must decline, got {:?}", native.stdout);
        assert!(native.stdout.is_empty(), "{src}: must print nothing");
        // The decline names the offending SSA op, i.e. it happened in the
        // bridge (admission), not after emission.
        assert!(
            native.stderr.contains("Metal scalar bridge"),
            "{src}: expected a bridge decline, got: {}",
            native.stderr.trim()
        );
        let generic = run(None, src);
        assert_eq!(generic.stdout, *want, "{src}: generic fallback value");
    }
}