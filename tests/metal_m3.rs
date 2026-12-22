//! M3 gate — the five correctness obligations BASELINE.md attaches to "Native
//! Round Trip", plus the continuation transfer that carries them.
//!
//! BASELINE.md M3, evidence column:
//!
//! > Forced exits, callback mutation, exception propagation, moved roots,
//! > missing native variants → all correct.
//!
//! Each obligation is checked end to end against the real `jx` driver, in four
//! configurations: `--tier=metal-only` (the JX-Metal LLVM path and nothing
//! else), `--tier=vm-only` (JX-VM bytecode), `--tier=reference-only` (the AST
//! interpreter), and node v22.23.5 as an outside oracle. The three generic
//! tiers plus node are the correctness floor; the Metal tier must match them
//! exactly or refuse to run.
//!
//! ## What "Metal was really entered" means here
//!
//! `JX-TIER: compiled` alone is NOT sufficient evidence: the driver's
//! transitional x86-64 emitter prints the same line (`src/bin/jx.rs`,
//! `JX-BACKEND: legacy-x86_64`). Every admitted case below therefore asserts
//! `JX-BACKEND: llvm21-metal` — the line only the PC-SSA → JX-MSSA → LLVM
//! scalar bridge prints — and additionally asserts that no
//! `JX-TIER-ENTER: vm` line appears, so a silent VM fallback can never be
//! counted as a Metal success.
//!
//! ## Honest scope
//!
//! The scalar bridge admits a closed, call-free-of-side-effects numeric subset
//! plus proven-private ordinary objects. Within that subset most guards are
//! discharged by a compile-time proof (`Op::GuardBounds` is aliased to the
//! guarded value once the interval analysis proves `0 <= index < length`,
//! `Op::GuardShape` on a private object is a provable no-op), and every op
//! with no exact model declines the whole unit before native entry.
//!
//! One guard is now *admitted* rather than discharged: an `i32` add/sub/mul
//! whose interval analysis cannot prove the result stays inside `i32`. The
//! bridge emits contract C2's branchless in-range recipe over the exact `i64`
//! result and a `Guard` whose failure is a native exit — the full transfer
//! record (identity, state map, resume phase, roots) and a `jx_deopt_transfer`
//! that hands the continuation to the JX-VM at the exact bytecode PC.
//!
//! That path is **opt-in and off in the driver**, and this file pins why: the
//! driver unconditionally echoes `execute_native`'s return value, and a
//! transferred frame returns the verdict word rather than a JS result, so a
//! CLI guard failure would print `1` instead of the program's answer. The
//! driver therefore keeps the strict decline — exit 1, empty stdout, no signal,
//! a diagnostic that names the unproven overflow — and the guarded exit is
//! proven where a receiver is published: in-process, by
//! `src/bin/jx/llvm_entry.rs`'s `guarded_admission_tests` and by
//! `tests/llvm_exec.rs`'s `a_failing_guard_transfers_to_the_vm_at_the_exact_bytecode_pc`,
//! which assert the exact resume PC, the transferred operands, full JS
//! semantics and exactly-once execution.
//!
//! So for the forced-exit obligations this file pins the refusal contract and
//! a positive control showing the refusal is about the unproven operation, not
//! about the arithmetic around it. The rest of the in-process transfer
//! machinery — `JX_RT_FALLBACK` / `JX_RT_THROWN` helper edges, the C1 recheck,
//! the exact-PC V2 receiver, the forced-relocation moving-GC run — is covered
//! by `tests/llvm_callback.rs`, `tests/metal_continuation.rs` and the
//! `backend::metal_dispatch` unit tests, which build MSSA by hand because no
//! frontend program reaches them yet.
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

/// Scratch directory for the generated programs. Kept under the session temp
/// tree so nothing lands in the repository.
fn scratch_dir() -> std::path::PathBuf {
    std::env::temp_dir().join("opencode").join("metal-m3")
}

/// Run the driver on `src` with `--tier=<tier>`.
///
/// `JX_FORCE_VM` is cleared because it conflicts with an explicit `--tier`
/// (the driver exits 2), and `JX_TRACE_TIER` is set so the selected execution
/// path is observable on stderr.
fn run(tier: &str, src: &str) -> Run {
    let dir = scratch_dir();
    let _ = fs::create_dir_all(&dir);
    let path = dir.join(format!(
        "m3_{}_{}.js",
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
    cmd.env_remove("JX_FORCE_VM").env("JX_TRACE_TIER", "1");
    let out = cmd.arg(format!("--tier={tier}")).arg(&path).output();
    let _ = fs::remove_file(&path);
    match out {
        Ok(o) => Run {
            code: o.status.code(),
            stdout: String::from_utf8_lossy(&o.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&o.stderr).into_owned(),
        },
        Err(e) => Run {
            code: None,
            stdout: String::new(),
            stderr: format!("could not spawn jx: {e}"),
        },
    }
}

/// The execution-path lines the driver prints on stderr when tracing is on.
fn path_lines(r: &Run) -> Vec<&str> {
    r.stderr
        .lines()
        .filter(|l| {
            l.starts_with("JX-TIER") || l.starts_with("JX-BACKEND") || l.starts_with("JX-METAL-DECLINED")
        })
        .collect()
}

/// True when the run really executed on the JX-Metal LLVM path. The legacy
/// x86-64 emitter prints `JX-TIER: compiled` too, so the backend line is the
/// only honest witness.
fn on_llvm_metal(r: &Run) -> bool {
    r.stderr.contains("JX-BACKEND: llvm21-metal")
}

/// True when the native path refused the program *before any guest effect*:
/// a plain exit status (so: no SIGSEGV/SIGABRT), empty stdout (so: nothing ran,
/// therefore nothing to replay), and a diagnostic on stderr.
///
/// The diagnostic is matched loosely on purpose. A refusal can come from the
/// admission check ("Metal scalar bridge: …"), from the legacy lowering
/// ("declined before entry: fallback: …"), or from a build the LLVM verifier
/// rejects ("LLVM IR build failed …"). All three are the same contract — refuse
/// rather than emit — and the exit status plus the empty stdout are what make
/// it safe, not the wording.
fn refused_before_entry(r: &Run) -> bool {
    r.code == Some(1)
        && r.stdout.is_empty()
        && !r.stderr.trim().is_empty()
        && (r.stderr.contains("declined")
            || r.stderr.contains("fallback")
            || r.stderr.contains("Metal scalar bridge")
            || r.stderr.contains("build failed")
            || r.stderr.contains("verification failed"))
}

/// node's answer, or `None` when node is not on `PATH`. Node is an oracle
/// only; the in-process reference interpreter is the correctness floor, so a
/// missing node skips rather than fails.
fn node_stdout(src: &str) -> Option<String> {
    let probe = Command::new("node").arg("--version").output();
    if probe.is_err() {
        eprintln!("node not available — skipping the node differential");
        return None;
    }
    match Command::new("node").arg("-e").arg(src).output() {
        Ok(o) => Some(String::from_utf8_lossy(&o.stdout).into_owned()),
        Err(e) => {
            eprintln!("could not spawn node ({e}) — skipping the node differential");
            None
        }
    }
}

// ---------------------------------------------------------------------------
// The program table
// ---------------------------------------------------------------------------

/// What the Metal tier is expected to do with a program.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Metal {
    /// The bridge admits it: it must run on LLVM and print `want`.
    Admitted,
    /// The bridge refuses it before entry: exit 1, empty stdout, no signal.
    Refused,
}

struct Case {
    name: &'static str,
    /// The program `jx` runs. The driver prints the final expression's
    /// completion value itself, so there is no print wrapper.
    jx: &'static str,
    /// The same program for node, which has no bare-expression-statement
    /// completion and no `print`, so the value is wrapped in `console.log`.
    node: &'static str,
    want: &'static str,
    metal: Metal,
}

/// Every program this file checks, in M3-obligation order.
///
/// `want` is node v22.23.5's answer, recorded when the case was added; the
/// reference interpreter is re-checked against it on every run.
fn cases() -> Vec<Case> {
    vec![
        // -- 1. Forced exits -------------------------------------------------
        //
        // A guard the bridge cannot discharge, and a memory write with no
        // checked continuation. Each would need a mid-region exit, so each is
        // refused before entry rather than trapped out of.
        Case {
            name: "forced_exit_guard_on_published_object",
            jx: "function g(o){ return o.a; } function main(){ let o={a:1.5}; return g(o); } main();",
            node: "function g(o){ return o.a; } function main(){ let o={a:1.5}; return g(o); } console.log(main());",
            want: "1.5\n",
            metal: Metal::Refused,
        },
        Case {
            name: "forced_exit_array_element_store",
            jx: "let a=[1.5,2.5]; a[0]=9.5; a[0];",
            node: "let a=[1.5,2.5]; a[0]=9.5; console.log(a[0]);",
            want: "9.5\n",
            metal: Metal::Refused,
        },
        Case {
            name: "forced_exit_indirect_call_in_loop",
            jx: "let i=0; while(i<3){ print(i); i=i+1; } 0;",
            node: "let i=0; while(i<3){ console.log(i); i=i+1; } 0;",
            want: "0\n1\n2\n",
            metal: Metal::Refused,
        },
        // The guarded-exit pair. The accumulator's interval is the whole i32
        // range and the addend's is exactly 10^9, so no compile-time proof can
        // show the sum stays inside i32 — the one guard the bridge now admits
        // with a runtime check instead of discharging. The driver leaves that
        // admission off, so the program-level contract is still a refusal, and
        // the diagnostic names the unproven overflow rather than a generic
        // fallback.
        Case {
            name: "guarded_exit_overflow_not_proven",
            jx: "let s = 0; let n = 3; while (n > 0) { s = s + 1000000000; n = n - 1; } s;",
            node: "let s = 0; let n = 3; while (n > 0) { s = s + 1000000000; n = n - 1; } console.log(s);",
            want: "3000000000\n",
            metal: Metal::Refused,
        },
        // The control: the identical program with an addend small enough that
        // the interval analysis *can* prove every partial sum stays inside
        // i32. The guard is discharged, the loop really runs on LLVM, and the
        // answer is the sum of exactly three additions — so the refusal above
        // is about the unproven overflow, not about the loop around it.
        Case {
            name: "guarded_exit_control_in_range_addend",
            jx: "let s = 0; let n = 3; while (n > 0) { s = s + 100; n = n - 1; } s;",
            node: "let s = 0; let n = 3; while (n > 0) { s = s + 100; n = n - 1; } console.log(s);",
            want: "300\n",
            metal: Metal::Admitted,
        },
        // The positive control: the same object, the same field, the same
        // arithmetic — but the object is proven private, so the guard is
        // discharged and the unit really runs on LLVM. Two non-idempotent
        // stores to one field: a replayed or double-executed native prefix
        // would answer 4.5 (three increments) or 2.5 (one), never 3.5.
        Case {
            name: "forced_exit_control_private_object",
            jx: "function main(){ let o={a:1.5}; o.a=o.a+1.0; o.a=o.a+1.0; return o.a; } main();",
            node: "function main(){ let o={a:1.5}; o.a=o.a+1.0; o.a=o.a+1.0; return o.a; } console.log(main());",
            want: "3.5\n",
            metal: Metal::Admitted,
        },
        // -- 2. Callback mutation (C1) ---------------------------------------
        //
        // A native loop calling a native callee every iteration. The callee's
        // result must be taken fresh each time: reusing the first call's
        // answer would sum to 0 instead of 20.
        Case {
            name: "c1_callee_result_fresh_each_iteration",
            jx: "function d(x){ return x*2.0; } function main(){ let s=0.0; let i=0; while(i<5){ s=s+d(i); i=i+1; } return s; } main();",
            node: "function d(x){ return x*2.0; } function main(){ let s=0.0; let i=0; while(i<5){ s=s+d(i); i=i+1; } return s; } console.log(main());",
            want: "20\n",
            metal: Metal::Admitted,
        },
        // The two shapes that would let a callback invalidate an assumption
        // the caller already consumed: a mutable global, and an object
        // published to the callee. Both are refused, so the stale-read bug is
        // unreachable rather than merely untested.
        Case {
            name: "c1_mutable_global_across_call",
            jx: "let v=1.5; function bump(){ v=2.5; } function main(){ let s=v; bump(); return s+v; } main();",
            node: "let v=1.5; function bump(){ v=2.5; } function main(){ let s=v; bump(); return s+v; } console.log(main());",
            want: "4\n",
            metal: Metal::Refused,
        },
        Case {
            name: "c1_object_published_to_callee",
            jx: "function g(o){ o.a=9.5; } function main(){ let o={a:1.5}; g(o); return o.a; } main();",
            node: "function g(o){ o.a=9.5; } function main(){ let o={a:1.5}; g(o); return o.a; } console.log(main());",
            want: "9.5\n",
            metal: Metal::Refused,
        },
        // -- 3. Exception propagation ----------------------------------------
        //
        // `try`/`catch`/`finally`/`throw` lower to the VM handler table, so an
        // admitted native region can never throw today. The `finally` case is
        // the interesting one: its answer 11 is only right if the finally
        // block runs exactly once after the catch.
        Case {
            name: "exception_finally_runs_exactly_once",
            jx: "let n=0; try{ throw 1; }catch(e){ n=n+1; } finally { n=n+10; } n;",
            node: "let n=0; try{ throw 1; }catch(e){ n=n+1; } finally { n=n+10; } console.log(n);",
            want: "11\n",
            metal: Metal::Refused,
        },
        Case {
            name: "exception_catch_outside_native_region",
            jx: "let r=0; try{ throw 42; }catch(e){ r=e; } r;",
            node: "let r=0; try{ throw 42; }catch(e){ r=e; } console.log(r);",
            want: "42\n",
            metal: Metal::Refused,
        },
        // The control: the same early-exit control flow with no exception
        // involved does run on LLVM.
        Case {
            name: "exception_control_early_exit",
            jx: "function f(x){ if(x<0){ return 0.0; } return x+1.0; } f(-1.0);",
            node: "function f(x){ if(x<0){ return 0.0; } return x+1.0; } console.log(f(-1.0));",
            want: "0\n",
            metal: Metal::Admitted,
        },
        // -- 4. Moved roots --------------------------------------------------
        //
        // One native region that allocates N ordinary objects in the real
        // generational collector through `jx_rt_alloc_object`, roots each one
        // in the native scope, reads a fixed slot out of it, and releases the
        // root when the callee returns. A root the collector moved or
        // reclaimed under the running native frame would show up as a wrong
        // field value, so the exact sum is the check.
        Case {
            name: "moved_roots_allocating_loop",
            jx: "function mk(){ let o={a:1.5}; return o.a; } function main(){ let s=0.0; let i=0; while(i<2000){ s=s+mk(); i=i+1; } return s; } main();",
            node: "function mk(){ let o={a:1.5}; return o.a; } function main(){ let s=0.0; let i=0; while(i<2000){ s=s+mk(); i=i+1; } return s; } console.log(main());",
            want: "3000\n",
            metal: Metal::Admitted,
        },
        // The same, with a reference field: every iteration also goes through
        // `StoreRootReference`, which is the write-barrier point.
        Case {
            name: "moved_roots_reference_field_write_barrier",
            jx: "function mk(){ let o={a:1.5}; let p={b:o}; return p.b.a; } function main(){ let s=0.0; let i=0; while(i<500){ s=s+mk(); i=i+1; } return s; } main();",
            node: "function mk(){ let o={a:1.5}; let p={b:o}; return p.b.a; } function main(){ let s=0.0; let i=0; while(i<500){ s=s+mk(); i=i+1; } return s; } console.log(main());",
            want: "750\n",
            metal: Metal::Admitted,
        },
        // -- 5. Missing native variant ---------------------------------------
        //
        // `require_native_callees`: a native function may only call native
        // functions, so one unadmittable callee sends its callers with it,
        // transitively up to the entry. The second case shows the refusal is
        // per program, not per reachable function: `bad` is never called and
        // the unit still declines.
        Case {
            name: "missing_variant_called_callee",
            jx: "function bad(){ try{return 1;}catch(e){return 2;} } function f(x){return x+1;} f(bad());",
            node: "function bad(){ try{return 1;}catch(e){return 2;} } function f(x){return x+1;} console.log(f(bad()));",
            want: "2\n",
            metal: Metal::Refused,
        },
        Case {
            name: "missing_variant_uncalled_callee",
            jx: "function bad(){ try{return 1;}catch(e){return 2;} } function f(x){return x+1;} f(41);",
            node: "function bad(){ try{return 1;}catch(e){return 2;} } function f(x){return x+1;} console.log(f(41));",
            want: "42\n",
            metal: Metal::Refused,
        },
        // The control: the identical program with an admittable callee.
        Case {
            name: "missing_variant_control_native_callee",
            jx: "function good(){ return 1; } function f(x){return x+1;} f(good());",
            node: "function good(){ return 1; } function f(x){return x+1;} console.log(f(good()));",
            want: "2\n",
            metal: Metal::Admitted,
        },
        // -- 6. Deopt transfer -----------------------------------------------
        //
        // The native→host completion handoff, in both scalar representations
        // the ABI carries: a double through a reference field, and an int.
        Case {
            name: "transfer_native_completion_double",
            jx: "function main(){ let o={a:1.5}; let p={b:o}; return p.b.a; } main();",
            node: "function main(){ let o={a:1.5}; let p={b:o}; return p.b.a; } console.log(main());",
            want: "1.5\n",
            metal: Metal::Admitted,
        },
        Case {
            name: "transfer_native_completion_int",
            jx: "42;",
            node: "console.log(42);",
            want: "42\n",
            metal: Metal::Admitted,
        },
        // A private object handle live across a loop back edge. The object is
        // allocated and stored through runtime-helper calls in the entry
        // block, which the LLVM lowering splits into continuation blocks; the
        // loop header's φ for the handle must name the split block's TAIL as
        // its incoming predecessor. This used to fail closed with a verifier
        // error ("PHI node entries do not match predecessors"); the lowering
        // now tracks each block's tail, so the shape runs on Metal and answers
        // `1.5` (see `m3_deopt_transfer_object_across_loop_runs_on_metal`).
        Case {
            name: "transfer_object_handle_across_loop",
            jx: "function main(){ let o={a:1.5}; let i=0; while(i<10){ i=i+1; } return o.a; } main();",
            node: "function main(){ let o={a:1.5}; let i=0; while(i<10){ i=i+1; } return o.a; } console.log(main());",
            want: "1.5\n",
            metal: Metal::Admitted,
        },
    ]
}

fn case(name: &str) -> Case {
    cases()
        .into_iter()
        .find(|c| c.name == name)
        .unwrap_or_else(|| panic!("no such case: {name}"))
}

// ---------------------------------------------------------------------------
// Shared assertions
// ---------------------------------------------------------------------------

/// The correctness floor every case must clear: JX-VM bytecode, the reference
/// interpreter and node all produce exactly `want`.
fn assert_generic_floor(c: &Case) {
    let vm = run("vm-only", c.jx);
    assert_eq!(vm.code, Some(0), "{}: vm-only exited {:?}", c.name, vm.code);
    assert_eq!(vm.stdout, c.want, "{}: vm-only stdout", c.name);
    assert!(
        vm.stderr.contains("JX-TIER-ENTER: vm"),
        "{}: vm-only did not report the VM tier: {:?}",
        c.name,
        path_lines(&vm)
    );

    let reference = run("reference-only", c.jx);
    assert_eq!(
        reference.code,
        Some(0),
        "{}: reference-only exited {:?}",
        c.name,
        reference.code
    );
    assert_eq!(reference.stdout, c.want, "{}: reference-only stdout", c.name);
    assert!(
        reference.stderr.contains("JX-TIER-ENTER: interpreter"),
        "{}: reference-only did not report the interpreter tier: {:?}",
        c.name,
        path_lines(&reference)
    );

    if let Some(node) = node_stdout(c.node) {
        assert_eq!(node, c.want, "{}: node disagrees with the recorded value", c.name);
    }
}

/// The Metal tier admitted the program: it ran on LLVM, printed `want`, and
/// never silently fell back to the VM.
fn assert_metal_admitted(c: &Case) {
    let metal = run("metal-only", c.jx);
    assert_eq!(
        metal.code,
        Some(0),
        "{}: metal-only exited {:?} (stderr: {})",
        c.name,
        metal.code,
        metal.stderr
    );
    assert_eq!(metal.stdout, c.want, "{}: metal-only stdout", c.name);
    assert!(
        on_llvm_metal(&metal),
        "{}: metal-only did not run on the LLVM Metal backend: {:?}",
        c.name,
        path_lines(&metal)
    );
    assert!(
        !metal.stderr.contains("JX-TIER-ENTER: vm"),
        "{}: metal-only fell back to the VM and must not count as Metal: {:?}",
        c.name,
        path_lines(&metal)
    );
}

/// The Metal tier refused the program before any guest effect, and the driver
/// still finishes it correctly on another path.
fn assert_metal_refused(c: &Case) {
    let metal = run("metal-only", c.jx);
    assert!(
        refused_before_entry(&metal),
        "{}: metal-only did not refuse cleanly (code {:?}, stdout {:?}, stderr {})",
        c.name,
        metal.code,
        metal.stdout,
        metal.stderr
    );
    assert!(
        !on_llvm_metal(&metal),
        "{}: metal-only claims the LLVM backend while refusing: {:?}",
        c.name,
        path_lines(&metal)
    );
    // No signal: a plain exit status is the difference between "declined" and
    // "crashed".
    assert_eq!(metal.code, Some(1), "{}: expected a plain exit 1", c.name);

    // The program must still complete end to end. `--tier=hybrid` is the
    // production default, so this is the shape a real deployment sees.
    let hybrid = run("hybrid", c.jx);
    assert_eq!(hybrid.code, Some(0), "{}: hybrid exited {:?}", c.name, hybrid.code);
    assert_eq!(hybrid.stdout, c.want, "{}: hybrid stdout", c.name);
}

// ---------------------------------------------------------------------------
// 1. Forced exits
// ---------------------------------------------------------------------------

/// A guard the bridge cannot discharge, a memory write with no checked
/// continuation, and an indirect call inside a loop: each would need a
/// mid-region exit, so each is refused before entry — no guest effect, no
/// partial output, no signal — and the generic path still answers exactly.
#[test]
fn m3_forced_exit_is_refused_before_entry() {
    for name in [
        "forced_exit_guard_on_published_object",
        "forced_exit_array_element_store",
        "forced_exit_indirect_call_in_loop",
    ] {
        let c = case(name);
        assert_generic_floor(&c);
        assert_metal_refused(&c);
    }
}

/// The positive control, and the "exactly once" half of the obligation.
///
/// The private-object program really runs on LLVM and answers 3.5 — the value
/// exactly one execution of two non-idempotent field stores produces. A
/// replayed native prefix would answer 4.5 (three increments) or 2.5 (one).
///
/// The printing program is the effect-count witness: on the generic path its
/// three prints appear exactly once each, and on the refused Metal run nothing
/// appears at all, so there is no effect to double.
#[test]
fn m3_forced_exit_effects_run_exactly_once() {
    let control = case("forced_exit_control_private_object");
    assert_generic_floor(&control);
    assert_metal_admitted(&control);

    let printing = case("forced_exit_indirect_call_in_loop");
    for tier in ["vm-only", "reference-only"] {
        let r = run(tier, printing.jx);
        assert_eq!(r.code, Some(0), "{}: {tier} exited {:?}", printing.name, r.code);
        assert_eq!(
            r.stdout, printing.want,
            "{}: {tier} printed the loop effects more than once",
            printing.name
        );
        assert_eq!(
            r.stdout.lines().count(),
            3,
            "{}: {tier} effect count",
            printing.name
        );
    }
    let refused = run("metal-only", printing.jx);
    assert!(
        refused.stdout.is_empty(),
        "{}: a refused native run must produce no effects, got {:?}",
        printing.name,
        refused.stdout
    );
}

// ---------------------------------------------------------------------------
// 2. Callback mutation (C1)
// ---------------------------------------------------------------------------

/// The program-level face of the guarded exit (contract C2 / finding F1).
///
/// The bridge can now admit an `i32` add whose overflow it cannot disprove, by
/// emitting the branchless in-range recipe and a `Guard` whose failure is a
/// native exit that transfers to the VM. The driver leaves that admission off,
/// and this test pins both halves of why:
///
/// * the unproven program is refused before entry with a diagnostic that names
///   the overflow — not a generic fallback, so the refusal is about that guard
///   and nothing else;
/// * the same program with an in-range addend runs on LLVM and answers the sum
///   of exactly three additions.
///
/// The transfer itself is proven where a receiver is published: in-process, by
/// `src/bin/jx/llvm_entry.rs`'s `guarded_admission_tests` and
/// `tests/llvm_exec.rs`'s exact-PC test.
#[test]
fn m3_guarded_exit_is_declined_rather_than_trapped() {
    let declined = case("guarded_exit_overflow_not_proven");
    assert_generic_floor(&declined);
    assert_metal_refused(&declined);
    // The refusal must name the guard it could not discharge. A generic
    // "declined before entry" would also satisfy `assert_metal_refused`, but it
    // would not tell us the unproven overflow is what stopped the unit.
    let metal = run("metal-only", declined.jx);
    assert!(
        metal.stderr.contains("i32 overflow not proven"),
        "{}: the decline does not name the unproven overflow: {}",
        declined.name,
        metal.stderr
    );

    let control = case("guarded_exit_control_in_range_addend");
    assert_generic_floor(&control);
    assert_metal_admitted(&control);
}

/// A native loop whose body calls a native callee. The sum is 20 only if every
/// 0. This is the program-level face of the C1 recheck obligation.
#[test]
fn m3_callback_mutation_callee_result_is_fresh() {
    let c = case("c1_callee_result_fresh_each_iteration");
    assert_generic_floor(&c);
    assert_metal_admitted(&c);
}

/// The two shapes that would let a callback invalidate an assumption the
/// caller already consumed are refused, so the stale-read failure mode is
/// unreachable from a program rather than merely unobserved.
#[test]
fn m3_callback_mutation_cross_call_state_is_refused() {
    for name in ["c1_mutable_global_across_call", "c1_object_published_to_callee"] {
        let c = case(name);
        assert_generic_floor(&c);
        assert_metal_refused(&c);
    }
}

// ---------------------------------------------------------------------------
// 3. Exception propagation
// ---------------------------------------------------------------------------

/// A throw inside a region with the catch outside, and a `finally` that must
/// run exactly once. Neither is admittable today, so both are refused before
/// entry; the generic tiers and node carry the obligation, and the `finally`
/// answer 11 is only correct if the block ran once.
#[test]
fn m3_exception_propagation_is_refused_before_entry() {
    for name in [
        "exception_finally_runs_exactly_once",
        "exception_catch_outside_native_region",
    ] {
        let c = case(name);
        assert_generic_floor(&c);
        assert_metal_refused(&c);
    }
}

/// The control: the same early-exit control flow with no exception involved
/// does run on LLVM, which is what makes the refusal above attributable to the
/// handler table rather than to the branch structure.
#[test]
fn m3_exception_propagation_control_flow_runs_on_metal() {
    let c = case("exception_control_early_exit");
    assert_generic_floor(&c);
    assert_metal_admitted(&c);
}

// ---------------------------------------------------------------------------
// 4. Moved roots
// ---------------------------------------------------------------------------

/// One native region that allocates ordinary objects in the real generational
/// collector, roots each in the native scope, reads a fixed slot, and releases
/// the root on return. The exact sum is the check: a root the collector moved
/// or reclaimed under the live native frame would read back a wrong field.
///
/// The reference-field variant adds `StoreRootReference` — the write-barrier
/// point — on every iteration.
#[test]
fn m3_moved_roots_allocating_loop_is_exact() {
    for name in [
        "moved_roots_allocating_loop",
        "moved_roots_reference_field_write_barrier",
    ] {
        let c = case(name);
        assert_generic_floor(&c);
        assert_metal_admitted(&c);
    }
}

/// The same shape at 10× the allocation count, repeated: the answer must be
/// identical every time. Determinism is part of the hard constraints, and a
/// root-table or collector bug would show up as run-to-run variation long
/// before it showed up as a wrong constant.
#[test]
fn m3_moved_roots_gc_stress_is_deterministic() {
    const N: i64 = 20_000;
    let src = format!(
        "function mk(){{ let o={{a:1.5}}; return o.a; }} \
         function main(){{ let s=0.0; let i=0; while(i<{N}){{ s=s+mk(); i=i+1; }} return s; }} main();"
    );
    let node_src = format!(
        "function mk(){{ let o={{a:1.5}}; return o.a; }} \
         function main(){{ let s=0.0; let i=0; while(i<{N}){{ s=s+mk(); i=i+1; }} return s; }} console.log(main());"
    );
    let want = format!("{}\n", N as f64 * 1.5);

    let mut seen: Vec<String> = Vec::new();
    for _ in 0..3 {
        let metal = run("metal-only", &src);
        assert_eq!(metal.code, Some(0), "metal-only exited {:?}", metal.code);
        assert!(
            on_llvm_metal(&metal),
            "stress run did not reach the LLVM Metal backend: {:?}",
            path_lines(&metal)
        );
        seen.push(metal.stdout.clone());
    }
    assert!(
        seen.iter().all(|s| *s == want),
        "allocating loop is not deterministic: {seen:?} != {want:?}"
    );

    let vm = run("vm-only", &src);
    assert_eq!(vm.stdout, want, "vm-only disagrees on the stress shape");
    if let Some(node) = node_stdout(&node_src) {
        assert_eq!(node, want, "node disagrees on the stress shape");
    }
}

// ---------------------------------------------------------------------------
// 5. Missing native variant
// ---------------------------------------------------------------------------

/// One unadmittable callee sends its callers with it, transitively up to the
/// entry — and the refusal is per program, not per reachable function: the
/// never-called `bad` still declines the unit. The control shows the identical
/// program with an admittable callee really does run on LLVM.
#[test]
fn m3_missing_native_variant_declines_the_whole_program() {
    for name in ["missing_variant_called_callee", "missing_variant_uncalled_callee"] {
        let c = case(name);
        assert_generic_floor(&c);
        assert_metal_refused(&c);
    }
    let control = case("missing_variant_control_native_callee");
    assert_generic_floor(&control);
    assert_metal_admitted(&control);
}

// ---------------------------------------------------------------------------
// 6. Deopt transfer
// ---------------------------------------------------------------------------

/// The native→host completion handoff in both scalar representations the ABI
/// carries. This is the one transfer the CLI can exercise end to end: the
/// native region produces the value and the host renders it.
#[test]
fn m3_deopt_transfer_native_completion_handoff() {
    for name in ["transfer_native_completion_double", "transfer_native_completion_int"] {
        let c = case(name);
        assert_generic_floor(&c);
        assert_metal_admitted(&c);
    }
}

/// A private object handle live across a loop back edge. The entry block
/// allocates and stores the object through runtime-helper calls, which the
/// LLVM lowering splits into continuation blocks; the loop header's φ for the
/// handle must name the split block's TAIL as its incoming predecessor.
///
/// This used to be admitted but lower to invalid IR — the LLVM verifier
/// rejected the image ("PHI node entries do not match predecessors",
/// "Instruction does not dominate all uses" on the runtime-helper result) and
/// the driver turned that into a clean refusal. That was sound (no wrong
/// value, no signal, no partial output) but a real defect: admission and
/// lowering disagreed. The lowering now tracks each block's tail, so the shape
/// runs on Metal and answers `1.5`. Pinned here so the fix cannot regress into
/// either a wrong answer or a silent VM fallback.
#[test]
fn m3_deopt_transfer_object_across_loop_runs_on_metal() {
    let c = case("transfer_object_handle_across_loop");
    assert_generic_floor(&c);
    assert_metal_admitted(&c);

    // And the program still completes correctly end to end on the default
    // production path.
    let hybrid = run("hybrid", c.jx);
    assert_eq!(hybrid.code, Some(0), "hybrid exited {:?}", hybrid.code);
    assert_eq!(hybrid.stdout, c.want, "hybrid stdout");
}

// ---------------------------------------------------------------------------
// Whole-table audits
// ---------------------------------------------------------------------------

/// Every case in the table, in every tier, with the Metal expectation
/// enforced. This is the test that would catch a regression which silently
/// routed an admitted program through the VM, or a refusal that produced a
/// partial value.
#[test]
fn m3_tier_audit_every_case_in_every_tier() {
    for c in cases() {
        assert_generic_floor(&c);
        match c.metal {
            Metal::Admitted => assert_metal_admitted(&c),
            Metal::Refused => assert_metal_refused(&c),
        }
    }
}

/// No case may ever report `compiled` without the LLVM backend line, and no
/// case may report the VM tier while claiming Metal. A silent fallback is the
/// failure mode this whole file exists to exclude.
#[test]
fn m3_tier_audit_no_fallback_counted_as_metal() {
    for c in cases() {
        for tier in ["metal-only", "hybrid"] {
            let r = run(tier, c.jx);
            let claims_compiled = r.stderr.contains("JX-TIER: compiled");
            let really_metal = on_llvm_metal(&r);
            if claims_compiled {
                assert!(
                    really_metal || r.stderr.contains("JX-BACKEND: legacy-x86_64"),
                    "{}: {tier} claims `compiled` with no identifiable backend: {:?}",
                    c.name,
                    path_lines(&r)
                );
            }
            if really_metal {
                assert!(
                    !r.stderr.contains("JX-TIER-ENTER: vm"),
                    "{}: {tier} reports both Metal and the VM: {:?}",
                    c.name,
                    path_lines(&r)
                );
                assert_eq!(r.stdout, c.want, "{}: {tier} Metal stdout", c.name);
            }
        }
    }
}

/// The node differential over the whole table, asserted in one place so a new
/// case cannot be added without an oracle.
#[test]
fn m3_node_differential() {
    for c in cases() {
        if let Some(node) = node_stdout(c.node) {
            assert_eq!(node, c.want, "{}: node disagrees with the recorded value", c.name);
        }
        let vm = run("vm-only", c.jx);
        assert_eq!(vm.stdout, c.want, "{}: vm-only disagrees with node", c.name);
    }
}
// ---------------------------------------------------------------------------
// 6. Fact-producer admission
//
// The bridge's admission consumes the PC-SSA fact producers
// (`src/ir/pcssa/facts_producer.rs`): a `FactIndex` pre-pass runs the producer
// over each function and re-witnesses every fact it emits before trusting it.
// The wiring is *additional evidence only* — an established fact admits a
// shape the existing analyses declined, and a missing fact changes nothing.
//
// These tests pin both halves of that contract:
//
//   * every shape the fact set admits runs **exactly** on Metal, against the
//     VM, the reference interpreter and node — because a fact that admits a
//     program the generic path answers differently is an unsound fact, not a
//     missed optimization;
//   * every shape the fact set does not cover still declines cleanly, with no
//     guest effect and no signal, and the generic path still answers.
// ---------------------------------------------------------------------------

/// A shape the fact producers cover, with the value all four paths must print.
struct FactShape {
    name: &'static str,
    jx: &'static str,
    node: &'static str,
    want: &'static str,
}

/// The shapes whose admission the fact set establishes.
///
/// Grouped by what the producer proves: own-data reads and writes on a private
/// ordinary object (the `ShapeFact`/`OwnDataProperty` families), counted loops
/// (the `LoopBound` family, which publishes the induction variable's visited
/// interval), and the two mixed shapes that combine them.
///
/// `want` is node v22.23.5's answer, recorded when the table was added; the
/// reference interpreter is re-checked against it on every run, exactly as the
/// M3 table above is.
fn fact_shapes() -> Vec<FactShape> {
    vec![
        // -- own-data reads -------------------------------------------------
        FactShape {
            name: "fact_read_one_field",
            jx: "var o = {a: 41, b: 2}; print(o.a);",
            node: "var o = {a: 41, b: 2}; console.log(o.a);",
            want: "41\n",
        },
        FactShape {
            name: "fact_read_second_field",
            jx: "var o = {a: 41, b: 2}; print(o.b);",
            node: "var o = {a: 41, b: 2}; console.log(o.b);",
            want: "2\n",
        },
        FactShape {
            name: "fact_read_after_store",
            jx: "var o = {a: 0, b: 0}; o.a = 7; print(o.a);",
            node: "var o = {a: 0, b: 0}; o.a = 7; console.log(o.a);",
            want: "7\n",
        },
        FactShape {
            name: "fact_read_nested",
            jx: "var o = {v: 1, next: {c: 2}}; print(o.next.c);",
            node: "var o = {v: 1, next: {c: 2}}; console.log(o.next.c);",
            want: "2\n",
        },
        FactShape {
            name: "fact_read_float_field",
            jx: "var o = {x: 1.5, y: 2.5}; print(o.x + o.y);",
            node: "var o = {x: 1.5, y: 2.5}; console.log(o.x + o.y);",
            want: "4\n",
        },
        FactShape {
            name: "fact_read_four_fields",
            jx: "var o = {a: 1, b: 2, c: 3, d: 4}; print(o.d);",
            node: "var o = {a: 1, b: 2, c: 3, d: 4}; console.log(o.d);",
            want: "4\n",
        },
        // -- own-data writes ------------------------------------------------
        FactShape {
            name: "fact_store_one_field",
            jx: "var o = {a: 0, b: 0}; o.a = 5; print(o.a);",
            node: "var o = {a: 0, b: 0}; o.a = 5; console.log(o.a);",
            want: "5\n",
        },
        FactShape {
            name: "fact_store_twice",
            jx: "var o = {a: 0, b: 0}; o.a = 1; o.a = 2; print(o.a);",
            node: "var o = {a: 0, b: 0}; o.a = 1; o.a = 2; console.log(o.a);",
            want: "2\n",
        },
        FactShape {
            name: "fact_store_float",
            jx: "var o = {x: 0, y: 0}; o.x = 1.25; print(o.x);",
            node: "var o = {x: 0, y: 0}; o.x = 1.25; console.log(o.x);",
            want: "1.25\n",
        },
        FactShape {
            name: "fact_store_from_field",
            jx: "var o = {a: 3, b: 0}; o.b = o.a; print(o.b);",
            node: "var o = {a: 3, b: 0}; o.b = o.a; console.log(o.b);",
            want: "3\n",
        },
        FactShape {
            name: "fact_store_four",
            jx: "var o = {a: 0, b: 0, c: 0, d: 0}; o.d = 4; print(o.d);",
            node: "var o = {a: 0, b: 0, c: 0, d: 0}; o.d = 4; console.log(o.d);",
            want: "4\n",
        },
        // -- counted loops --------------------------------------------------
        FactShape {
            name: "fact_loop_sum_to_n",
            jx: "var s = 0; for (var i = 0; i < 10; i++) { s += i; } print(s);",
            node: "var s = 0; for (var i = 0; i < 10; i++) { s += i; } console.log(s);",
            want: "45\n",
        },
        FactShape {
            name: "fact_loop_count_down",
            jx: "var s = 0; for (var i = 10; i > 0; i--) { s += i; } print(s);",
            node: "var s = 0; for (var i = 10; i > 0; i--) { s += i; } console.log(s);",
            want: "55\n",
        },
        FactShape {
            name: "fact_loop_while",
            jx: "var i = 0; var s = 0; while (i < 10) { s += i; i++; } print(s);",
            node: "var i = 0; var s = 0; while (i < 10) { s += i; i++; } console.log(s);",
            want: "45\n",
        },
        FactShape {
            name: "fact_loop_nested",
            jx: "var s = 0; for (var i = 0; i < 5; i++) { for (var j = 0; j < 5; j++) { s += 1; } } print(s);",
            node: "var s = 0; for (var i = 0; i < 5; i++) { for (var j = 0; j < 5; j++) { s += 1; } } console.log(s);",
            want: "25\n",
        },
        FactShape {
            name: "fact_loop_step_two",
            jx: "var s = 0; for (var i = 0; i < 10; i += 2) { s += i; } print(s);",
            node: "var s = 0; for (var i = 0; i < 10; i += 2) { s += i; } console.log(s);",
            want: "20\n",
        },
        FactShape {
            name: "fact_loop_offset_start",
            jx: "var s = 0; for (var i = 3; i < 12; i++) { s += i; } print(s);",
            node: "var s = 0; for (var i = 3; i < 12; i++) { s += i; } console.log(s);",
            want: "63\n",
        },
        FactShape {
            name: "fact_loop_product",
            jx: "var p = 1; for (var i = 1; i <= 5; i++) { p *= i; } print(p);",
            node: "var p = 1; for (var i = 1; i <= 5; i++) { p *= i; } console.log(p);",
            want: "120\n",
        },
        FactShape {
            name: "fact_loop_le_guard",
            jx: "var s = 0; for (var i = 0; i <= 10; i++) { s += i; } print(s);",
            node: "var s = 0; for (var i = 0; i <= 10; i++) { s += i; } console.log(s);",
            want: "55\n",
        },
        FactShape {
            name: "fact_loop_mixed_arith",
            jx: "var s = 0; for (var i = 0; i < 8; i++) { s += i * 2 - 1; } print(s);",
            node: "var s = 0; for (var i = 0; i < 8; i++) { s += i * 2 - 1; } console.log(s);",
            want: "48\n",
        },
        FactShape {
            name: "fact_loop_accumulate_obj",
            jx: "var o = {a: 0, b: 0}; for (var i = 0; i < 6; i++) { o.a += i; } print(o.a);",
            node: "var o = {a: 0, b: 0}; for (var i = 0; i < 6; i++) { o.a += i; } console.log(o.a);",
            want: "15\n",
        },
        // A private stack buffer allocated inside the loop body and read once
        // per iteration. This used to sit in the *uncovered* table: an
        // allocation in a loop was not modelled as a private stack buffer, so
        // the bridge refused before entry. The stack-buffer protocol now
        // admits it, so it moved here — and an admission is only usable
        // evidence if the answer is still node's, which is exactly what this
        // table checks against all four paths.
        FactShape {
            name: "fact_loop_alloc_in_body",
            jx: "var s = 0; for (var i = 0; i < 3; i++) { var a = [1.5, 2.5]; s += a[0]; } print(s);",
            node: "var s = 0; for (var i = 0; i < 3; i++) { var a = [1.5, 2.5]; s += a[0]; } console.log(s);",
            want: "4.5\n",
        },
        // An element read from a private buffer at a constant index. This
        // used to sit in the *uncovered* table as "an index the analysis
        // cannot bound"; the stack-buffer protocol now proves the constant
        // index in bounds, so it moved here — and, exactly as above, an
        // admission is only usable evidence if the answer is still node's.
        FactShape {
            name: "fact_read_const_index",
            jx: "var a = [1.5, 2.5]; print(a[0]);",
            node: "var a = [1.5, 2.5]; console.log(a[0]);",
            want: "1.5\n",
        },
        // -- mixed ----------------------------------------------------------
        FactShape {
            name: "fact_mixed_arr_in_obj",
            jx: "var o = {v: 1.5, w: 2.5}; print(o.v * o.w);",
            node: "var o = {v: 1.5, w: 2.5}; console.log(o.v * o.w);",
            want: "3.75\n",
        },
        FactShape {
            name: "fact_mixed_swap",
            jx: "var o = {a: 1, b: 2}; var t = o.a; o.a = o.b; o.b = t; print(o.a);",
            node: "var o = {a: 1, b: 2}; var t = o.a; o.a = o.b; o.b = t; console.log(o.a);",
            want: "2\n",
        },
        FactShape {
            name: "fact_mixed_counter_obj",
            jx: "var o = {n: 0}; for (var i = 0; i < 7; i++) { o.n += 1; } print(o.n);",
            node: "var o = {n: 0}; for (var i = 0; i < 7; i++) { o.n += 1; } console.log(o.n);",
            want: "7\n",
        },
    ]
}

/// Every shape the fact set admits runs **exactly** on the Metal path.
///
/// This is the soundness half of the wiring. A fact is only usable evidence if
/// the program it admits answers what the generic path answers, so each shape
/// is checked against all four paths: JX-VM bytecode, the reference
/// interpreter, node, and the Metal tier itself. A disagreement is a defect in
/// the fact, not a missed optimization — and the fix is to stop trusting the
/// fact, never to change the expected value.
#[test]
fn fact_admitted_shapes_run_exactly_on_metal() {
    for s in fact_shapes() {
        // The generic floor first: if the floor is wrong there is nothing to
        // compare Metal against.
        for tier in ["vm-only", "reference-only"] {
            let r = run(tier, s.jx);
            assert_eq!(r.code, Some(0), "{}: {tier} exited {:?}", s.name, r.code);
            assert_eq!(r.stdout, s.want, "{}: {tier} stdout", s.name);
        }
        if let Some(node) = node_stdout(s.node) {
            assert_eq!(node, s.want, "{}: node disagrees with the recorded value", s.name);
        }

        // And the Metal path, which must have really run on LLVM.
        let metal = run("metal-only", s.jx);
        assert_eq!(
            metal.code,
            Some(0),
            "{}: metal-only exited {:?} (stderr: {})",
            s.name,
            metal.code,
            metal.stderr
        );
        assert_eq!(metal.stdout, s.want, "{}: metal-only stdout", s.name);
        assert!(
            on_llvm_metal(&metal),
            "{}: metal-only did not run on the LLVM Metal backend: {:?}",
            s.name,
            path_lines(&metal)
        );
        assert!(
            !metal.stderr.contains("JX-TIER-ENTER: vm"),
            "{}: metal-only fell back to the VM and must not count as Metal: {:?}",
            s.name,
            path_lines(&metal)
        );
    }
}

/// Every shape the fact set does **not** cover still declines cleanly.
///
/// The completeness half. The wiring is additional evidence only, so a shape
/// the producers fail closed on must behave exactly as it did before: refused
/// before entry, no guest effect, no signal, and the generic path still
/// answers. A shape that started being *admitted* here without a fact to
/// justify it would mean the wiring had quietly weakened an existing check.
///
/// Two shapes that used to sit here — an element read at a constant index,
/// and an allocation inside a loop body — are admitted by the
/// private-stack-buffer protocol now, so they moved **up** into
/// [`fact_shapes`], where the check is the stronger one: node, both generic
/// tiers, and the Metal tier really running on LLVM. A shape only belongs in
/// this table while the bridge still refuses it.
#[test]
fn fact_uncovered_shapes_still_decline_cleanly() {
    // One shape per remaining decline reason, so a change in any of them
    // surfaces here rather than only in the corpus measurement.
    let uncovered: Vec<(&str, &str, &str, &str)> = vec![
        // Three fields read through a value the producer cannot type.
        (
            "fact_uncovered_three_fields",
            "var o = {a: 1, b: 2, c: 3}; print(o.a + o.b + o.c);",
            "var o = {a: 1, b: 2, c: 3}; console.log(o.a + o.b + o.c);",
            "6\n",
        ),
        // A boolean field: the producer publishes `ValueType(Bool)` but the
        // bridge has no machine representation for it.
        (
            "fact_uncovered_bool_field",
            "var o = {a: true, b: false}; print(o.a);",
            "var o = {a: true, b: false}; console.log(o.a);",
            "true\n",
        ),
        // A store through a child handle.
        (
            "fact_uncovered_child_store",
            "var o = {v: {a: 0}}; o.v.a = 9; print(o.v.a);",
            "var o = {v: {a: 0}}; o.v.a = 9; console.log(o.v.a);",
            "9\n",
        ),
        // A loop bound that is a loaded field, not a constant: neither the
        // producer's `LoopBound` nor the trip-count analysis can bound it.
        (
            "fact_uncovered_loaded_bound",
            "var o = {n: 3}; var s = 0; for (var i = 0; i < o.n; i++) { s += 1.5; } print(s);",
            "var o = {n: 3}; var s = 0; for (var i = 0; i < o.n; i++) { s += 1.5; } console.log(s);",
            "4.5\n",
        ),
    ];
    for (name, jx, node, want) in uncovered {
        if let Some(n) = node_stdout(node) {
            assert_eq!(n, want, "{name}: node disagrees with the recorded value");
        }
        // The generic floor answers.
        for tier in ["vm-only", "reference-only", "hybrid"] {
            let r = run(tier, jx);
            assert_eq!(r.code, Some(0), "{name}: {tier} exited {:?}", r.code);
            assert_eq!(r.stdout, want, "{name}: {tier} stdout");
        }
        // And Metal refuses before entry — no guest effect, no signal.
        let metal = run("metal-only", jx);
        assert!(
            refused_before_entry(&metal),
            "{name}: metal-only did not refuse cleanly (code {:?}, stdout {:?}, stderr {})",
            metal.code,
            metal.stdout,
            metal.stderr
        );
        assert!(
            !on_llvm_metal(&metal),
            "{name}: metal-only claims the LLVM backend while refusing: {:?}",
            path_lines(&metal)
        );
    }
}

/// The five kernel checksums, re-run through the fact-wired admission.
///
/// The wiring is additional evidence only, so it must not move a kernel's
/// answer — and in particular it must not turn a kernel the bridge declines
/// into one it admits with a different value. `fib` and `mandelbrot` are
/// admitted; `spectral`, `fannkuch` and `nbody` stay declined for reasons the
/// fact set does not cover (see the module comment), and the driver still
/// answers them on the generic path.
#[test]
fn fact_kernel_checksums_are_unchanged() {
    const KERNELS: [(&str, &str); 5] = [
        ("fib", "832040"),
        ("mandelbrot", "97350000"),
        ("spectral", "0"),
        ("fannkuch", "-29539"),
        ("nbody", "-5902"),
    ];
    // Located from the crate root so the test does not depend on the caller's
    // working directory.
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    for (name, want) in KERNELS {
        let path = root.join("bench").join("jx").join(format!("{name}.js"));
        let src = fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {name}: {e}"));
        // The generic path is the correctness floor and must be exact.
        let vm = run("vm-only", &src);
        assert_eq!(vm.code, Some(0), "{name}: vm-only exited {:?}", vm.code);
        assert_eq!(vm.stdout.trim(), want, "{name}: vm-only stdout", );
        // Metal either runs it exactly or refuses it before entry.
        let metal = run("metal-only", &src);
        if on_llvm_metal(&metal) {
            assert_eq!(metal.stdout.trim(), want, "{name}: metal-only stdout");
            assert!(
                !metal.stderr.contains("JX-TIER-ENTER: vm"),
                "{name}: metal-only fell back to the VM: {:?}",
                path_lines(&metal)
            );
        } else {
            assert!(
                refused_before_entry(&metal),
                "{name}: metal-only neither ran nor refused cleanly (code {:?}, stderr {})",
                metal.code,
                metal.stderr
            );
        }
    }
}
