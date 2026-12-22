// JX-IR Tier-2 counters and statistics
//
// The A/B contract: a Tier-2 success is a Tier-2-ADMITTED native body that ran
// the program to completion. A decline is a Tier-1/VM execution that happens to
// have passed through the Tier-2 gate, and it is counted separately — it must
// never inflate a Tier-2 number, and a VM fallback must never look like a win.
//
// Process-wide (lock-free) so a long-lived host can aggregate across programs;
// per-call `Tier2Stats` so a single run can be reported exactly.

use std::sync::atomic::AtomicU64;

use crate::backend::baseline::BaselineStats;
use crate::backend::tier2::plan::Tier2Plan;

macro_rules! counters {
    ($($name:ident),* $(,)?) => {
        $(
            #[allow(non_upper_case_globals)]
            pub(crate) static $name: AtomicU64 = AtomicU64::new(0);
        )*
    };
}

counters!(
    C_PROBE_RUNS,
    C_PROBE_NANOS,
    C_ADMISSIONS,
    C_DECLINES,
    C_GUARD_FAILURES,
    C_VM_FALLBACKS,
    C_NATIVE_RUNS,
    C_PINS,
);

fn note(c: &AtomicU64) {
    c.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn note_probe(nanos: u64) {
    note(&C_PROBE_RUNS);
    C_PROBE_NANOS.fetch_add(nanos, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn note_admission(pins: usize) {
    note(&C_ADMISSIONS);
    C_PINS.fetch_add(pins as u64, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn note_decline() {
    note(&C_DECLINES);
}

pub(crate) fn note_guard_failure() {
    note(&C_GUARD_FAILURES);
}

/// A Tier-2 decline that falls back to the JX-VM. NEVER a Tier-2 success.
pub(crate) fn note_vm_fallback() {
    note(&C_VM_FALLBACKS);
}

pub(crate) fn note_native_run() {
    note(&C_NATIVE_RUNS);
}

/// The process-wide counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Tier2Counters {
    pub probe_runs: u64,
    pub probe_nanos: u64,
    pub admissions: u64,
    pub declines: u64,
    pub guard_failures: u64,
    pub vm_fallbacks: u64,
    pub native_runs: u64,
    pub pins: u64,
}

impl Tier2Counters {
    pub fn snapshot() -> Self {
        use std::sync::atomic::Ordering::Relaxed;
        Self {
            probe_runs: C_PROBE_RUNS.load(Relaxed),
            probe_nanos: C_PROBE_NANOS.load(Relaxed),
            admissions: C_ADMISSIONS.load(Relaxed),
            declines: C_DECLINES.load(Relaxed),
            guard_failures: C_GUARD_FAILURES.load(Relaxed),
            vm_fallbacks: C_VM_FALLBACKS.load(Relaxed),
            native_runs: C_NATIVE_RUNS.load(Relaxed),
            pins: C_PINS.load(Relaxed),
        }
    }

    /// True when every native execution in this process was Tier-2-admitted,
    /// i.e. no VM fallback was ever counted as a Tier-2 success.
    pub fn no_fallback_counted_as_success(&self) -> bool {
        self.native_runs <= self.admissions
    }
}

/// What one Tier-2 decision amounted to.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Tier2Stats {
    /// The plan admitted at least one function.
    pub admitted: bool,
    /// A Tier-2-admitted native body ran the program to completion. This is the
    /// ONLY field that means "Tier-2 succeeded".
    pub native: bool,
    /// The (silenced) warmup probe ran.
    pub warmup_ran: bool,
    pub warmup_nanos: u64,
    pub functions_admitted: u32,
    pub functions_declined: u32,
    pub call_pins: u32,
    pub shape_pins: u32,
    pub unproven_sites: u32,
    /// Admitted functions the reused Tier-1 emitter refused to lower. They run
    /// inside the unit's VM-call path, so they are reported, not counted.
    pub emitter_declined: u32,
    /// Machine-code bytes the admitted functions actually carry.
    pub admitted_code_bytes: usize,
    /// The reused Tier-1 emitter's own statistics, when it produced the unit.
    pub baseline: Option<BaselineStats>,
}

impl Tier2Stats {
    /// Summarize a plan plus the probe that produced it.
    pub fn from_plan(plan: &Tier2Plan, warmup_ran: bool, warmup_nanos: u64) -> Self {
        Self {
            admitted: plan.is_admitted(),
            native: false,
            warmup_ran,
            warmup_nanos,
            functions_admitted: plan.admitted.len() as u32,
            functions_declined: plan.declines.len() as u32,
            call_pins: plan.call_pins.len() as u32,
            shape_pins: plan.shape_pins.len() as u32,
            unproven_sites: plan.unproven_sites,
            emitter_declined: 0,
            admitted_code_bytes: 0,
            baseline: None,
        }
    }
}