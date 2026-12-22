// JX-IR Tier-2 — the specialization plan (pins + the guards that license them)
//
// A plan is the answer to "what may be specialized, and what proves it". Every
// entry is a PIN: a (function, site, callee-or-shape) pair with the C2 guard
// recipe that licenses it and the evidence that produced it. Nothing here is
// installed into codegen by this module — `emit` hands the plan to the Tier-1
// emitter and reports it; the emitter hook that consumes a pin to emit a direct
// call behind its guard is the documented next step (see STATUS.md).
//
// What the plan DOES enforce, immediately and soundly:
//
//   * `Tier2Plan::verify` re-derives every pin from the live module and the
//     feedback run it came from, before any native instruction can run. A
//     callee that no longer exists, a name that no longer resolves to exactly
//     that function, a code proof that no longer holds, a callee that never
//     executed, or a recipe the C2 checker rejects — each one declines the
//     whole program.
//   * Every recipe's terminal is a FALLBACK terminal (`HelperCall`), never a
//     direct-offset or direct-call terminal. A pin therefore licenses a
//     measurement, not a rewrite: this is finding F3 (a valid fact is not a
//     valid rewrite) enforced in the type of the data, not by convention.

use std::fmt;

use crate::backend::tier2::census::{
    census_function_in, source_name, CalleeHint, SiteCensus,
};
use crate::backend::tier2::classify::{classify, Admission, DeclineReason, Tier2Config};
use crate::backend::tier2::feedback::{from_vm_snapshot, SiteFeedback, SiteKind};
use crate::ic::guard_recipes::{GuardTerminal, HelperId, PropertyGuard, PropertyGuardRecipe};
use crate::ir::pcssa::ids::ValueId;
use crate::ssa::ShapeId;
use crate::vm::bytecode::BytecodeModule;
use crate::vm::interpreter::FeedbackSnapshot;

/// Bound on how many functions one plan inspects.
pub const MAX_PLAN_FUNCTIONS: usize = 4096;

/// The receiver register id a plan-level recipe refers to. Tier-2 does not
/// lower registers, so the recipe's receiver is the site's receiver slot,
/// named here and re-derived by the emitter hook that installs it.
pub const PLAN_RECEIVER: ValueId = ValueId(0);

/// Where a pin's evidence came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PinOrigin {
    /// The census: the code itself names the callee.
    Census,
    /// A site-IC table entry: a monomorphic site that resolved a direct callee
    /// through its own shape guard.
    IcSite,
}

/// What proves a call pin.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PinEvidence {
    /// The code proves the callee: the callee register has exactly one
    /// definition in the function and it is `Closure { fid }` or
    /// `GetSelfClosure`.
    ProvableDirectCall,
    /// Exactly one executed function in the module bears this site's name, so
    /// the callee is nameable without any runtime observation beyond the
    /// feedback run itself.
    UniqueExecutedCallee,
    /// The site-IC resolved a direct target at a monomorphic site after its
    /// shape guard passed.
    IcCallTarget { hits: u64 },
    /// Two independent evidence paths agree on the callee.
    Agreed { hits: u64 },
}

impl PinEvidence {
    /// A stable machine-readable tag.
    pub fn tag(&self) -> &'static str {
        match self {
            PinEvidence::ProvableDirectCall => "code-proved",
            PinEvidence::UniqueExecutedCallee => "unique-executed-callee",
            PinEvidence::IcCallTarget { .. } => "ic-call-target",
            PinEvidence::Agreed { .. } => "agreed",
        }
    }
}

/// One callee pin: at this call site of this function, the proved callee is
/// `callee`, and the recipe that licenses the (future) specialization is
/// `recipe`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CallPin {
    /// The function that contains the site.
    pub fid: u32,
    /// The call-site index inside that function (census order).
    pub site: u32,
    /// Flat instruction index of the site, for the emitter hook.
    pub flat: u32,
    /// Opcode, for diagnostics.
    pub opcode: &'static str,
    /// The name the callee was resolved through, when one exists.
    pub key: Option<String>,
    /// How the code names the callee (`CalleeHint::tag()`), for the report.
    pub hint_tag: &'static str,
    /// The pinned callee function index.
    pub callee: u32,
    pub evidence: PinEvidence,
    pub origin: PinOrigin,
    pub recipe: PropertyGuardRecipe,
}

/// One shape pin: this property site is monomorphic on `shape`, and the recipe
/// records the guard that licenses any future direct-offset terminal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShapePin {
    pub fid: u32,
    pub site: u32,
    pub shape: ShapeId,
    pub hits: u64,
    pub recipe: PropertyGuardRecipe,
}

impl ShapePin {
    /// True when this pin's site evidence is strong enough. A shape pin never
    /// carries a direct-offset terminal: the recipe's terminal is the generic
    /// helper, so the pin licenses a measurement only.
    pub fn is_guarded(&self) -> bool {
        !self.recipe.guards.is_empty()
    }
}

/// Why a plan is not installable. Every variant names a concrete defect; none
/// of them is "not optimized".
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlanError {
    UnknownFunction { fid: u32 },
    UnresolvedPin { fid: u32, site: u32, key: String },
    StaleCallee { fid: u32, site: u32, callee: u32 },
    CalleeNeverRan { fid: u32, site: u32, callee: u32 },
    SiteMoved { fid: u32, site: u32 },
    RecipeRejected { fid: u32, site: u32, reason: String },
}

impl fmt::Display for PlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PlanError::UnknownFunction { fid } => write!(f, "function {fid} is out of range"),
            PlanError::UnresolvedPin { fid, site, key } => write!(
                f,
                "call site {site} of function {fid}: key {key:?} no longer resolves to one callee"
            ),
            PlanError::StaleCallee { fid, site, callee } => write!(
                f,
                "call site {site} of function {fid}: pinned callee {callee} no longer matches the code"
            ),
            PlanError::CalleeNeverRan { fid, site, callee } => write!(
                f,
                "call site {site} of function {fid}: pinned callee {callee} never executed in the feedback run"
            ),
            PlanError::SiteMoved { fid, site } => write!(
                f,
                "call site {site} of function {fid} is no longer the same call instruction"
            ),
            PlanError::RecipeRejected { fid, site, reason } => {
                write!(f, "call site {site} of function {fid}: recipe rejected: {reason}")
            }
        }
    }
}

impl std::error::Error for PlanError {}

/// The whole plan for one module.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Tier2Plan {
    /// Functions the classifier admitted, ascending.
    pub admitted: Vec<u32>,
    /// Why every other function was declined.
    pub declines: Vec<DeclineReason>,
    pub call_pins: Vec<CallPin>,
    pub shape_pins: Vec<ShapePin>,
    /// Call sites whose callee the evidence could not name uniquely.
    pub unproven_sites: u32,
}

impl Tier2Plan {
    /// True when the plan installs at least one native body.
    pub fn is_admitted(&self) -> bool {
        !self.admitted.is_empty()
    }

    /// Re-derive every pin from the LIVE module and the feedback run it came
    /// from. The first defect declines the whole plan.
    ///
    /// This is the guard-fail exit: it exists so that a plan can never be
    /// installed against a module it was not derived from.
    pub fn verify(
        &self,
        module: &BytecodeModule,
        snaps: &[Option<FeedbackSnapshot>],
    ) -> Result<(), PlanError> {
        // Per-function census, re-derived rather than trusted.
        let mut censuses: Vec<Option<SiteCensus>> = Vec::with_capacity(self.admitted.len());
        for fid in &self.admitted {
            let func = module
                .functions
                .get(*fid as usize)
                .ok_or(PlanError::UnknownFunction { fid: *fid })?;
            censuses.push(Some(census_function_in(func, *fid)));
        }
        for pin in self.call_pins.iter() {
            let slot = self
                .admitted
                .iter()
                .position(|f| *f == pin.fid)
                .ok_or(PlanError::UnknownFunction { fid: pin.fid })?;
            let census = censuses
                .get(slot)
                .and_then(|c| c.as_ref())
                .ok_or(PlanError::UnknownFunction { fid: pin.fid })?;
            // 1. The site is still the same instruction at the same offset.
            let site = census
                .call_sites
                .get(pin.site as usize)
                .ok_or(PlanError::SiteMoved {
                    fid: pin.fid,
                    site: pin.site,
                })?;
            if site.flat != pin.flat || site.opcode != pin.opcode {
                return Err(PlanError::SiteMoved {
                    fid: pin.fid,
                    site: pin.site,
                });
            }
            // 2. The callee still matches what the code says.
            let proved = callee_of(&site.hint, pin.fid);
            let named = if site.hint.names_a_binding() {
                site.hint
                    .name()
                    .and_then(|key| unique_executed_callee(module, snaps, key, pin.fid))
            } else {
                None
            };
            // A pin the CODE named must still be named; a pin a site-IC resolved
            // on a property key is carried by that IC evidence (the re-supplied
            // table), and the code's silence is not a contradiction.
            let ic_named = pin.origin == PinOrigin::IcSite && site.hint.names_a_property();
            let resolved = proved.or(named);
            let matches = if ic_named {
                resolved.map_or(true, |c| c == pin.callee)
            } else {
                resolved == Some(pin.callee)
            };
            if !matches {
                return Err(PlanError::StaleCallee {
                    fid: pin.fid,
                    site: pin.site,
                    callee: pin.callee,
                });
            }
            // 3. A binding-derived pin must still resolve through exactly one
            //    executed function in the live module.
            let key = if site.hint.names_a_binding() {
                pin.key.as_deref()
            } else {
                None
            };
            if let Some(key) = key {
                let unique = unique_executed_callee(module, snaps, key, pin.fid);
                if unique != Some(pin.callee) {
                    return Err(PlanError::UnresolvedPin {
                        fid: pin.fid,
                        site: pin.site,
                        key: key.to_string(),
                    });
                }
            }
            // 4. The callee really ran.
            let ran = snaps
                .get(pin.callee as usize)
                .and_then(|s| s.as_ref())
                .is_some_and(|s| s.entries > 0);
            if !ran {
                return Err(PlanError::CalleeNeverRan {
                    fid: pin.fid,
                    site: pin.site,
                    callee: pin.callee,
                });
            }
            // 5. The recipe still passes the C2 structural check.
            pin.recipe
                .verify()
                .map_err(|reason| PlanError::RecipeRejected {
                    fid: pin.fid,
                    site: pin.site,
                    reason: reason.to_string(),
                })?;
        }
        for pin in &self.shape_pins {
            if !self.admitted.contains(&pin.fid) {
                return Err(PlanError::UnknownFunction { fid: pin.fid });
            }
            pin.recipe
                .verify()
                .map_err(|reason| PlanError::RecipeRejected {
                    fid: pin.fid,
                    site: pin.site,
                    reason: reason.to_string(),
                })?;
        }
        Ok(())
    }
}

/// Build the plan for `module` from the feedback snapshots of the warmup run.
///
/// Deterministic: functions are visited in index order and pins are appended in
/// (function, site) order, so the same run yields a byte-identical plan.
pub fn build_plan(
    module: &BytecodeModule,
    snaps: &[Option<FeedbackSnapshot>],
    cfg: &Tier2Config,
) -> Tier2Plan {
    build_plan_with_sites(module, snaps, &[], cfg)
}

/// [`build_plan`] with an optional per-function site-IC table, keyed by
/// function index. `sites[fid]` labels the IC sites of that function; a missing
/// entry means "no IC evidence" and the census path is the only pin source.
pub fn build_plan_with_sites(
    module: &BytecodeModule,
    snaps: &[Option<FeedbackSnapshot>],
    sites: &[(u32, Vec<SiteFeedback>)],
    cfg: &Tier2Config,
) -> Tier2Plan {
    let mut plan = Tier2Plan::default();
    let bound = module.functions.len().min(MAX_PLAN_FUNCTIONS);
    for fid in 0..bound {
        let Some(func) = module.functions.get(fid) else {
            continue;
        };
        let census = census_function_in(func, fid as u32);
        let fb = from_vm_snapshot(fid as u32, snaps.get(fid).and_then(|s| s.as_ref()));
        let ic = sites
            .iter()
            .find(|(f, _)| *f as usize == fid)
            .map(|(_, v)| v.as_slice())
            .unwrap_or(&[]);
        match classify(func, &fb, &census, cfg) {
            Admission::Admit(profile) => {
                plan.admitted.push(profile.fid);
                pin_function(&mut plan, fid as u32, &census, ic, snaps, module, cfg);
            }
            Admission::Decline(reason) => plan.declines.push(reason),
        }
    }
    plan
}

/// Pin every licenseable site of an admitted function.
fn pin_function(
    plan: &mut Tier2Plan,
    fid: u32,
    census: &SiteCensus,
    ic_sites: &[SiteFeedback],
    snaps: &[Option<FeedbackSnapshot>],
    module: &BytecodeModule,
    cfg: &Tier2Config,
) {
    for site in census.nameable_sites() {
        // The IC path: a monomorphic site-table entry that resolved a direct
        // callee for the SAME call site (`ic_sites` is aligned with the census
        // call-site numbering by the caller).
        let ic = ic_sites
            .get(site.site as usize)
            .filter(|s| s.kind == SiteKind::Call)
            .and_then(|s| s.call_pin());
        let hits = ic_sites
            .get(site.site as usize)
            .map_or(0, |s| s.hits.saturating_add(s.misses));

        // The code path: what the instruction stream proves, plus the
        // name-resolution path when the callee is a *binding* the code names.
        let proved = callee_of(&site.hint, fid);
        // A method key names a PROPERTY, not a binding: the module's function
        // census cannot answer it, so such a site is pinned only from the
        // site-IC's resolved target.
        let named = if site.hint.names_a_binding() {
            site.name().and_then(|key| unique_executed_callee(module, snaps, key, fid))
        } else {
            None
        };

        let (callee, evidence) = match (proved, named, ic) {
            // The code proves the callee and the IC agrees.
            (Some(target), _, Some(ic_target)) if ic_target.0 == target => {
                (target, PinEvidence::Agreed { hits })
            }
            // The code proves the callee.
            (Some(target), _, _) => (target, PinEvidence::ProvableDirectCall),
            // A named callee the module resolves uniquely, and the IC agrees.
            (None, Some(target), Some(ic_target)) if ic_target.0 == target => {
                (target, PinEvidence::Agreed { hits })
            }
            // A named callee the module resolves uniquely.
            (None, Some(target), _) => (target, PinEvidence::UniqueExecutedCallee),
            // The IC resolved a target the code cannot name: recorded against
            // the IC evidence alone.
            (None, None, Some(ic_target)) => (ic_target.0, PinEvidence::IcCallTarget { hits }),
            (None, None, None) => {
                plan.unproven_sites += 1;
                continue;
            }
        };
        // A pin's callee must have executed: a pin on a function the feedback
        // run never called would be a guess, not evidence.
        let ran = snaps
            .get(callee as usize)
            .and_then(|s| s.as_ref())
            .is_some_and(|s| s.entries > 0);
        if !ran {
            plan.unproven_sites += 1;
            continue;
        }
        let origin = origin_of(&evidence);
        plan.call_pins.push(CallPin {
            fid,
            site: site.site,
            flat: site.flat,
            opcode: site.opcode,
            key: site.name().map(str::to_string),
            hint_tag: site.hint.tag(),
            callee,
            evidence,
            origin,
            recipe: call_pin_recipe(site.site),
        });
    }
    for site in ic_sites {
        if site.kind == SiteKind::Property && site.shape_pin_ok(cfg.pin_min_hits) {
            if let Some(shape) = site.mono_shape() {
                plan.shape_pins.push(ShapePin {
                    fid,
                    site: site.site,
                    shape,
                    hits: site.hits.saturating_add(site.misses),
                    recipe: shape_pin_recipe(site.site, shape),
                });
            }
        }
    }
}

/// Which evidence path produced a pin: the census (what the code or the module
/// proves) or a site-IC entry (what a monomorphic IC resolved).
fn origin_of(evidence: &PinEvidence) -> PinOrigin {
    match evidence {
        PinEvidence::IcCallTarget { .. } | PinEvidence::Agreed { .. } => PinOrigin::IcSite,
        PinEvidence::ProvableDirectCall | PinEvidence::UniqueExecutedCallee => PinOrigin::Census,
    }
}

/// The callee a call site's hint proves outright (the code path), if any.
pub fn callee_of(hint: &CalleeHint, enclosing: u32) -> Option<u32> {
    match hint {
        CalleeHint::ClosureFid(fid) => Some(*fid),
        CalleeHint::SelfClosure => Some(enclosing),
        CalleeHint::MethodKey(_) | CalleeHint::EnvName(_) | CalleeHint::Unknown => None,
    }
}

/// The unique executed function that bears `key`, if exactly one exists.
///
/// "Executed" comes from the feedback run, so a callee the program never called
/// is never pinned — the pin would be a guess.
fn unique_executed_callee(
    module: &BytecodeModule,
    snaps: &[Option<FeedbackSnapshot>],
    key: &str,
    exclude: u32,
) -> Option<u32> {
    let mut found: Option<u32> = None;
    for (fid, func) in module.functions.iter().enumerate().take(MAX_PLAN_FUNCTIONS) {
        if source_name(&func.name) != key || fid as u32 == exclude {
            continue;
        }
        let executed = snaps
            .get(fid)
            .and_then(|s| s.as_ref())
            .is_some_and(|s| s.entries > 0);
        if !executed {
            continue;
        }
        if found.is_some() {
            return None; // two executed functions bear this key: not monomorphic
        }
        found = Some(fid as u32);
    }
    found
}

/// The recipe a callee pin is installed behind.
///
/// `NonNull` on the site receiver, then the generic `js.call` helper — the
/// always-correct terminal. A direct-call terminal requires a `CallTarget` fact
/// (a proven callee identity plus its arg/result summary) which Tier-2 does
/// not produce, so the pin never licenses one.
pub fn call_pin_recipe(site: u32) -> PropertyGuardRecipe {
    PropertyGuardRecipe {
        guards: vec![PropertyGuard::NonNull {
            receiver: PLAN_RECEIVER,
        }],
        terminal: GuardTerminal::HelperCall {
            helper: HelperId::Call,
        },
        deopt_continuation: site as u64,
    }
}

/// The recipe a shape pin is installed behind: `NonNull` + `ExactShape` on the
/// receiver, then the generic `js.get_property` helper.
///
/// The direct-offset terminal (`DirectOffsetLoad`/`DirectOffsetStore`) is
/// deliberately NOT used: it is only sound behind the full five-guard set
/// (`REQUIRED_DIRECT_GUARDS`), and a monomorphic IC site does not carry the
/// `OwnDataProperty`/`StableDescriptor`/`PrototypeDeps`/`NoUnknownCall` facts
/// that set needs. That is the documented next step, not an omission.
pub fn shape_pin_recipe(site: u32, shape: ShapeId) -> PropertyGuardRecipe {
    PropertyGuardRecipe {
        guards: vec![
            PropertyGuard::NonNull {
                receiver: PLAN_RECEIVER,
            },
            PropertyGuard::ExactShape {
                receiver: PLAN_RECEIVER,
                shape,
            },
        ],
        terminal: GuardTerminal::HelperCall {
            helper: HelperId::GetProperty,
        },
        deopt_continuation: site as u64,
    }
}