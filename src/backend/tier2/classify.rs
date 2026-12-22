// JX-IR Tier-2 — the hotness classifier (bounded thresholds, fail-closed)
//
// The classifier answers exactly one question: has this function earned native
// code, and does its feedback license at least one specialization? Every input
// is bounded, every threshold is a clamped integer constant, and every "no" is
// a named decline reason. There is no floating-point score on the decision
// path and no environment value that can make a decision unbounded.

use crate::backend::tier2::census::SiteCensus;
use crate::backend::tier2::feedback::FunctionFeedback;
use crate::vm::bytecode::BytecodeFunction;

/// Body entries a function needs before it is a Tier-2 candidate.
///
/// The bar is on HEAT (entries + executed backedges), not entries alone: a
/// function entered once whose loop ran 20 000 iterations is exactly the kind
/// of body a feedback-native tier exists for, and a function entered 20 000
/// times with no loop at all is equally hot. Both clear this bound; neither is
/// a special case.
pub const DEFAULT_MIN_ENTRIES: u32 = 256;

/// Executed backedges a LOOPING function needs on top of its heat. A loop-free
/// function is not gated on this (it has no loop to heat); its entries carry
/// the decision.
pub const DEFAULT_MIN_BACKEDGES: u32 = 128;

/// Clamp on both thresholds: a hostile environment can lower them to 1 but
/// never raise them into unbounded territory.
pub const MAX_MIN_ENTRIES: u32 = 1_000_000;
pub const MAX_MIN_BACKEDGES: u32 = 1_000_000;

/// Minimum (hits + misses) a site needs before a pin is not a fluke.
pub const DEFAULT_PIN_MIN_HITS: u64 = 8;

/// The resolved Tier-2 configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tier2Config {
    pub min_entries: u32,
    pub min_backedges: u32,
    pub pin_min_hits: u64,
    /// Run the silenced warmup probe (the only source of dynamic feedback).
    pub warmup: bool,
    /// Emit the one-line diagnostics report.
    pub trace: bool,
}

impl Tier2Config {
    /// The shipped defaults: warmup on, no report line.
    pub fn defaults() -> Self {
        Self {
            min_entries: DEFAULT_MIN_ENTRIES,
            min_backedges: DEFAULT_MIN_BACKEDGES,
            pin_min_hits: DEFAULT_PIN_MIN_HITS,
            warmup: true,
            trace: false,
        }
    }

    /// Defaults clamped by the environment. `from_env` is total: every
    /// override is parsed into a clamped value, never a failure.
    pub fn from_env() -> Self {
        let mut cfg = Self::defaults();
        if let Some(v) = std::env::var_os(super::ENV_MIN_ENTRIES) {
            cfg.min_entries = clamp_u32(&v, DEFAULT_MIN_ENTRIES, MAX_MIN_ENTRIES);
        }
        if let Some(v) = std::env::var_os(super::ENV_MIN_BACKEDGES) {
            cfg.min_backedges = clamp_u32(&v, DEFAULT_MIN_BACKEDGES, MAX_MIN_BACKEDGES);
        }
        // `JX_TIER2_WARMUP=0` (or empty) disables the probe: with no dynamic
        // evidence nothing can be classified hot, so every program declines —
        // the mode the fallback tests exercise.
        cfg.warmup = match std::env::var_os(super::ENV_WARMUP) {
            Some(v) => v != "0" && !v.is_empty(),
            None => true,
        };
        cfg.trace = std::env::var_os(super::ENV_TRACE).is_some();
        cfg
    }
}

/// Parse a `u32` clamped into `[floor, ceiling]`; an unparsable value keeps the
/// shipped default (passed as `floor` here) rather than failing the run.
fn clamp_u32(value: &std::ffi::OsStr, default: u32, ceiling: u32) -> u32 {
    let text = value.to_string_lossy();
    match text.trim().parse::<u32>() {
        Ok(v) => v.clamp(default.min(ceiling), ceiling),
        Err(_) => default,
    }
}

/// Why a function is not a Tier-2 candidate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeclineReason {
    /// Never executed in the feedback run (cold, or the probe did not run).
    NotExecuted { fid: u32 },
    /// A generator/async body: the linear native shape cannot park and resume
    /// it, so the VM owns it (the same refusal the Tier-1 emitter makes).
    UnsupportedFunction { fid: u32, name: String },
    /// Heat below the threshold.
    Cold { fid: u32, heat: u64, min: u32 },
    /// A looping function whose loops never warmed up.
    NoLoopHeat { fid: u32, backedges: u32, min: u32 },
    /// Hot, but with nothing its feedback can license.
    NothingToSpecialize { fid: u32 },
}

impl DeclineReason {
    pub fn fid(&self) -> u32 {
        match self {
            DeclineReason::NotExecuted { fid }
            | DeclineReason::UnsupportedFunction { fid, .. }
            | DeclineReason::Cold { fid, .. }
            | DeclineReason::NoLoopHeat { fid, .. }
            | DeclineReason::NothingToSpecialize { fid } => *fid,
        }
    }

    /// A stable, machine-readable reason for reports and tests.
    pub fn tag(&self) -> &'static str {
        match self {
            DeclineReason::NotExecuted { .. } => "not-executed",
            DeclineReason::UnsupportedFunction { .. } => "unsupported-function",
            DeclineReason::Cold { .. } => "cold",
            DeclineReason::NoLoopHeat { .. } => "no-loop-heat",
            DeclineReason::NothingToSpecialize { .. } => "nothing-to-specialize",
        }
    }
}

/// What an admitted function's feedback actually proves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HotProfile {
    pub fid: u32,
    pub entries: u32,
    pub backedges_total: u32,
    pub max_backedge: u32,
    /// `entries + backedges_total` as a u64, the number the threshold is on.
    pub heat: u64,
    pub mono_sites: u32,
    pub poly_sites: u32,
    pub mega_sites: u32,
    /// Specialization opportunities the feedback or the structure licenses.
    pub opportunities: u32,
}

impl HotProfile {
    /// Bounded integer "how hot" measure for the report only.
    pub fn heat(&self) -> u64 {
        self.entries as u64 + self.backedges_total as u64
    }
}

/// The classification outcome for one function.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Admission {
    Admit(HotProfile),
    Decline(DeclineReason),
}

impl Admission {
    pub fn is_admit(&self) -> bool {
        matches!(self, Admission::Admit(_))
    }
}

/// True when the function body can be a linear native body at all. Generators
/// and async functions park and resume through VM continuation state, so they
/// are declined wholesale (the Tier-1 emitter makes the same refusal).
pub fn is_supported_function(func: &BytecodeFunction) -> bool {
    !crate::vm::helpers::has_gen_marker(&func.name)
        && !crate::vm::helpers::has_async_marker(&func.name)
}

/// Classify one function.
///
/// The order is deliberate: the cheapest, most decisive refusals first
/// (never executed, unsupported body), then the bounded hotness thresholds,
/// then the last question — is there anything to specialize? A hot function
/// with no licenseable opportunity is still a decline: Tier-2 exists to
/// specialize, not to re-run Tier-1 with extra bookkeeping.
pub fn classify(
    func: &BytecodeFunction,
    fb: &FunctionFeedback,
    census: &SiteCensus,
    cfg: &Tier2Config,
) -> Admission {
    let fid = fb.fid;
    if !is_supported_function(func) {
        return Admission::Decline(DeclineReason::UnsupportedFunction {
            fid,
            name: func.name.clone(),
        });
    }
    if !fb.executed() {
        return Admission::Decline(DeclineReason::NotExecuted { fid });
    }
    // HEAT = entries + executed backedges. One bound, two ways of earning it.
    let heat = fb.entries as u64 + fb.backedges_total as u64;
    if heat < cfg.min_entries as u64 {
        return Admission::Decline(DeclineReason::Cold {
            fid,
            heat,
            min: cfg.min_entries,
        });
    }
    let loops = if fb.loop_headers.is_empty() {
        census.loops
    } else {
        fb.loop_headers.len() as u32
    };
    if loops > 0 && fb.backedges_total < cfg.min_backedges {
        return Admission::Decline(DeclineReason::NoLoopHeat {
            fid,
            backedges: fb.backedges_total,
            min: cfg.min_backedges,
        });
    }
    let opportunities = opportunities(census, fb, cfg);
    if opportunities == 0 {
        return Admission::Decline(DeclineReason::NothingToSpecialize { fid });
    }
    Admission::Admit(HotProfile {
        fid,
        entries: fb.entries,
        backedges_total: fb.backedges_total,
        max_backedge: fb.max_backedge,
        heat,
        mono_sites: fb.mono_sites() as u32,
        poly_sites: fb.poly_sites() as u32,
        mega_sites: fb.mega_sites() as u32,
        opportunities,
    })
}

/// How many specializations this function's evidence licenses.
///
/// Three independent sources, all bounded:
///   * a monomorphic IC site with a cached direct callee (the strongest: the
///     shape guard already ran when the IC resolved it),
///   * a monomorphic IC site with one shape (a shape pin candidate),
///   * a call site the CODE can name (a constant method key, a uniquely-defined
///     `Closure`/`GetSelfClosure` receiver, or an environment read of a
///     function's own name) — the plan resolves it and the feedback run says
///     whether it was actually called.
fn opportunities(census: &SiteCensus, fb: &FunctionFeedback, cfg: &Tier2Config) -> u32 {
    let mut n: u32 = 0;
    for site in &fb.sites {
        if site.call_pin().is_some() {
            n = n.saturating_add(1);
        } else if site.shape_pin_ok(cfg.pin_min_hits) {
            n = n.saturating_add(1);
        }
    }
    n.saturating_add(census.nameable_sites().count() as u32)
}