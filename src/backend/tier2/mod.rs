// JX-IR Tier-2 — feedback-native execution (four-tier plan, week 3-4)
//
// Tier-1 (`backend::baseline`) lowers *every* function of a verified module to
// machine code before the program runs. It is feedback-blind: it cannot tell a
// hot dispatch loop from a one-shot top-level statement, and it cannot tell a
// monomorphic call site from a megamorphic one.
//
// Tier-2 closes exactly that gap and nothing else:
//
//   1. **feedback-native classification** — `classify` reads the VM's own
//      execution feedback (`Interpreter::feedback_snapshot`, `ic::feedback`,
//      `ic::vm_ic` site tables — all read-only) and decides, with BOUNDED
//      thresholds, which functions are hot enough to earn native code and
//      which specializations their feedback can actually prove.
//   2. **emitter reuse** — `emit` never emits machine code itself. It calls
//      the Tier-1 baseline emitter (`backend::baseline`, read-only) for the
//      module and reports the plan's per-function evidence alongside the
//      emitter's own statistics. Nothing about codegen is duplicated here.
//   3. **guarded fallback** — every specialization is a *pin* plus the C2
//      guard recipe that licenses it (`ic::guard_recipes`, read-only). A pin
//      whose guard cannot be re-verified at admission time is dropped, and a
//      program with no admitted function declines to the JX-VM. A VM fallback
//      is NEVER counted as a Tier-2 success (`stats::Tier2Counters`).
//
// SOUNDNESS CONTRACT (BASELINE.md freeze rule, applied):
//   * Tier-2 emits no instruction and removes no guard. It decides *which*
//     verified code runs and records *what* the next emitter hook may
//     specialize, behind a recipe that already verifies.
//   * Everything is fail-closed: an unreadable probe, a stale callee, a
//     rejected recipe or an emitter error is a clean decline to Tier-1/VM,
//     never a guess, never a panic.
//   * The gate is `JX_TIER2` (unset = off = byte-identical behaviour). The
//     warmup probe is `JX_TIER2_WARMUP` (default on when the gate is on); with
//     it off, no function can be classified hot and every program declines.
//   * With the gate on, the guest program executes twice: once in a silenced
//     warmup probe that only reads feedback counters, once for real. That is
//     the same order a production tiering system uses (interpret first,
//     compile what got hot); it is measured and reported by `stats`.

pub mod census;
pub mod classify;
pub mod emit;
pub mod feedback;
pub mod plan;
pub mod probe;
pub mod stats;

#[cfg(test)]
mod tests;

use crate::runtime::value::Value;
use crate::vm::bytecode::BytecodeModule;
use crate::vm::interpreter::Interpreter;

pub use classify::{Admission, DeclineReason, HotProfile, Tier2Config};
pub use plan::{CallPin, PlanError, ShapePin, Tier2Plan};
pub use stats::{Tier2Counters, Tier2Stats};

/// Environment gate. Unset (the default) = Tier-2 is not consulted at all and
/// every execution path is byte-identical to a build without this module.
pub const ENV_FLAG: &str = "JX_TIER2";

/// Warmup probe gate. `JX_TIER2_WARMUP=0` disables the silenced feedback run;
/// with no feedback nothing classifies hot, so every program declines (the
/// defined fallback), which is the mode the fallback tests exercise.
pub const ENV_WARMUP: &str = "JX_TIER2_WARMUP";

/// Diagnostics gate for the one-line Tier-2 report on stderr. Off by default:
/// no `eprintln!` in this module is reachable without it.
pub const ENV_TRACE: &str = "JX_TIER2_TRACE";

/// Threshold overrides (both clamped to `classify::MAX_*` so a hostile
/// environment can never make classification unbounded or degenerate).
pub const ENV_MIN_ENTRIES: &str = "JX_TIER2_MIN_ENTRIES";
pub const ENV_MIN_BACKEDGES: &str = "JX_TIER2_MIN_BACKEDGES";

/// True when Tier-2 is requested by the environment.
pub fn is_enabled() -> bool {
    std::env::var_os(ENV_FLAG).is_some()
}

/// The resolved configuration: the shipped defaults, clamped by any
/// environment override. Pure, deterministic and cheap (called once per
/// program, never per instruction).
pub fn config() -> Tier2Config {
    Tier2Config::from_env()
}

/// The Tier-2 compilation and execution entry the driver calls.
///
/// Returns `Some((value, stats))` when a Tier-2-admitted native body ran the
/// program to completion, and `None` when Tier-2 declined — in which case the
/// caller runs the unchanged VM/Metal path. A decline is never an error: the
/// guest program has not executed at this point, so the fallback replays
/// nothing and duplicates nothing.
///
/// `vm` is the driver's own interpreter; the admitted native body runs the
/// program through it exactly as Tier-1 does, so completion echo, `printed`
/// and abrupt-completion handling stay on the driver's single path.
pub fn run_program(
    module: &BytecodeModule,
    vm: &mut Interpreter,
    trace: bool,
) -> Result<Option<(Value, Tier2Stats)>, String> {
    let cfg = config();

    // ---- 1. feedback ------------------------------------------------------
    // The silenced warmup run is the only source of dynamic evidence. Without
    // it nothing is hot, so every function declines and the program runs on
    // the unchanged generic path.
    let warm = if cfg.warmup {
        probe::warmup(module)
    } else {
        probe::ProbeResult::not_run()
    };
    if warm.ran {
        stats::note_probe(warm.nanos);
    }

    // ---- 2. classify + plan ----------------------------------------------
    let plan = plan::build_plan(module, &warm.snapshots, &cfg);

    // ---- 3. guard re-verification ----------------------------------------
    // Every pin is re-checked against the live module before any native
    // instruction can run. One mismatch declines the whole program: the
    // fallback is cheap and a wrong pin is not.
    if let Err(e) = plan.verify(module, &warm.snapshots) {
        stats::note_decline();
        stats::note_guard_failure();
        if trace {
            report_decline(&e);
        }
        return Ok(None);
    }

    // ---- 4. emitter reuse + execution ------------------------------------
    let outcome = match emit::compile(module, &plan) {
        Ok(outcome) => outcome,
        Err(reason) => {
            // An emitter refusal (unsupported Value layout, a shape the Tier-1
            // emitter cannot lower soundly) is a decline, not a guest error.
            stats::note_decline();
            if trace {
                report_line(&format!("JX-TIER2: decline reason=emitter:{reason}"));
            }
            return Ok(None);
        }
    };

    let mut t2stats = stats::Tier2Stats::from_plan(&plan, warm.ran, warm.nanos);
    match outcome {
        emit::EmitOutcome::Admitted { mut unit, baseline } => {
            stats::note_admission(plan.admitted.len());
            // Honest accounting: an admitted function the reused emitter could
            // not lower runs inside the unit's VM-call path, so it is reported
            // as exactly that and never folded into the admission count.
            let emitter_declined = plan
                .admitted
                .iter()
                .filter(|fid| !emit::installed(&unit, **fid))
                .count() as u32;
            let admitted_code_bytes = emit::admitted_code_bytes(&unit, &plan);
            t2stats.native = true;
            t2stats.baseline = Some(baseline);
            t2stats.emitter_declined = emitter_declined;
            t2stats.admitted_code_bytes = admitted_code_bytes;
            let value = unit.run_program(vm).map_err(|e| {
                // A runtime failure from the reused Tier-1 emitter is the
                // Tier-1 error, reported verbatim — Tier-2 did not change the
                // code that produced it.
                format!("tier2: {e}")
            })?;
            t2stats.native = true;
            t2stats.baseline = Some(baseline);
            stats::note_native_run();
            if trace {
                report_stats(&t2stats, &plan);
            }
            Ok(Some((value, t2stats)))
        }
        emit::EmitOutcome::Declined(reasons) => {
            stats::note_vm_fallback();
            if trace {
                for r in &reasons {
                    report_line(&format!("JX-TIER2: decline reason={r}"));
                }
            }
            Ok(None)
        }
    }
}

/// One diagnostics line. Gated: only reachable with `JX_TIER2_TRACE`.
fn report_line(text: &str) {
    eprintln!("{text}");
}

fn report_decline(e: &PlanError) {
    report_line(&format!("JX-TIER2: decline reason=guard:{e}"));
}

fn report_stats(s: &Tier2Stats, plan: &Tier2Plan) {
    report_line(&format!(
        "JX-TIER2: admitted=1 functions={} pins={} shape_pins={} unproven={} \
         warmup_ran={} warmup_ns={} tier1_code_bytes={} tier1_compile_ns={}",
        plan.admitted.len(),
        plan.call_pins.len(),
        plan.shape_pins.len(),
        plan.unproven_sites,
        s.warmup_ran,
        s.warmup_nanos,
        s.baseline.as_ref().map_or(0, |b| b.code_bytes),
        s.baseline.as_ref().map_or(0, |b| b.compile_nanos),
    ));
}