//! Validity checker — BASELINE Phase 4.2 (FINAL.md §6.1 validity rules).
//!
//! Checks that a [`Fact`] is *valid at a given instruction*: dominance, effect
//! preservation, world dependency (F6/C3), runtime precondition (C2), and GC
//! safety. This validates the **fact**; whether the fact licenses a particular
//! rewrite is the independent verifier's job (`src/verify/`, finding F3 — a
//! valid fact is not automatically a valid rewrite).
//!
//! Soundness rules (AGENTS.md §5): no producer claims are trusted; a missing
//! effect summary is treated as a fully-observable top effect; a missing
//! dominator/def-block entry fails closed (the fact is not dominated).
//!
//! DORADD Phase 1b — the effect-conflict step is *footprint-driven* for the
//! two families an explicit read/write footprint can decide: when the effect
//! at the use point carries a complete footprint and passes the producer's
//! admissibility gate, a write to a lease's data bytes no longer kills that
//! lease's `StableBacking`, and no memory write kills a witnessed `NoAlias`
//! (object identity is immutable in SSA). Overlapping regions, `Top`, an
//! unknown footprint and every family the footprint does not decide keep the
//! Phase-0 coarse rules — see [`effect_conflict`].

use super::core::FactFamily;
use super::grammar::Fact;
use crate::ir::pcssa::effects::{fact_observed_regions, FootprintRegion};
use crate::ir::pcssa::ids::{BlockId, InstId, ValueId};
use crate::ir::pcssa::{compute_dominators, dominates, AtomicOrdering, Cfg, EffectSummary, LocationSet};
use std::collections::{BTreeSet, HashMap};
use std::fmt;

/// Sentinel instruction meaning "no use point recorded": positional checks
/// (dominance, effects, GC) are skipped; world/precondition checks still run.
pub const NO_USE_POINT: InstId = InstId(u32::MAX);

/// Dominator tree over PC-SSA blocks — wraps the edge-aware immediate-
/// dominator map computed by `pcssa::verify_dominance::compute_dominators`.
#[derive(Debug, Clone, Default)]
pub struct DominatorTree {
    pub idom: HashMap<BlockId, BlockId>,
}

impl DominatorTree {
    pub fn new() -> Self {
        Self::default()
    }

    /// Wrap a precomputed immediate-dominator map (entry maps to itself).
    pub fn from_idom(idom: HashMap<BlockId, BlockId>) -> Self {
        Self { idom }
    }

    /// Compute the dominator tree of a PC-SSA CFG (entry = `BlockId(0)`).
    pub fn from_cfg(cfg: &Cfg) -> Self {
        Self { idom: compute_dominators(cfg) }
    }

    /// Does block `dom` dominate block `b`?
    pub fn dominates(&self, dom: BlockId, b: BlockId) -> bool {
        dominates(&self.idom, dom, b)
    }
}

/// Why a fact is not valid at a given instruction.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ValidityError {
    /// The fact's subject is not defined on every path to `inst`.
    NotDominated { fact: Fact, inst: InstId },
    /// The effect summary at `inst` conflicts with the fact (e.g. a
    /// re-entering instruction invalidates `StableBacking`).
    EffectConflict { fact: Fact, inst: InstId },
    /// The fact depends on a world match (F6/C3) that is not established —
    /// e.g. shape/prototype/call-target facts encode process-local identities.
    WorldDependency { fact: Fact },
    /// The fact requires a runtime precondition (C2 guard recipe) that has
    /// not been discharged — or the fact is malformed (empty range, non-
    /// power-of-two alignment, empty prototype chain).
    RuntimePrecondition { fact: Fact },
    /// A GC at `inst` can move the object, violating a raw-address fact.
    GcViolation { fact: Fact },
}

impl fmt::Display for ValidityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ValidityError::NotDominated { fact, inst } => {
                write!(f, "fact {:?} is not dominated at {:?}", fact, inst)
            }
            ValidityError::EffectConflict { fact, inst } => {
                write!(f, "fact {:?} conflicts with the effects at {:?}", fact, inst)
            }
            ValidityError::WorldDependency { fact } => {
                write!(f, "fact {:?} has an unmet world dependency (F6/C3)", fact)
            }
            ValidityError::RuntimePrecondition { fact } => {
                write!(f, "fact {:?} has an unmet runtime precondition (C2)", fact)
            }
            ValidityError::GcViolation { fact } => {
                write!(f, "fact {:?} is violated by a possible GC", fact)
            }
        }
    }
}

impl std::error::Error for ValidityError {}

/// The conservative "no effect information" summary: every may_* flag set,
/// reads/writes top. Used when an instruction has no registered effect
/// summary — fail closed (soundness first).
fn unknown_effect() -> EffectSummary {
    let mut e = EffectSummary::pure();
    e.reads = LocationSet::top();
    e.writes = LocationSet::top();
    e.may_call_user_code = true;
    e.may_call_host = true;
    e.may_reenter = true;
    e.may_throw = true;
    e.may_allocate = true;
    e.may_safepoint = true;
    e.may_suspend = true;
    e.may_access_shared_memory = true;
    e.atomic_ordering = Some(AtomicOrdering::SeqCst);
    e
}

/// Well-formedness of the fact payload itself (independent of position).
fn fact_well_formed(fact: &Fact) -> bool {
    match fact {
        Fact::IntRange(_, lo, hi) => lo <= hi,
        Fact::InBounds(_, lo, hi) => lo <= hi,
        Fact::Aligned(_, align) => *align != 0 && align.is_power_of_two(),
        Fact::PrototypeFact(_, chain) => !chain.is_empty(),
        _ => true,
    }
}

/// Does the effect summary at the use point conflict with the fact?
/// Mirrors the invalidation table of `pcssa::transform` (A8.3/A8.5): an
/// unknown or re-entering call invalidates alias/shape/backing/range facts.
///
/// DORADD Phase 1b — the footprint path. When the effect carries a
/// *complete* footprint and passes the producer's admissibility gate
/// ([`EffectSummary::footprint_admits_invalidation`]), the two families the
/// footprint relation decides ([`fact_observed_regions`]) are settled by
/// witnessed region arithmetic instead of the coarse flags: a write to a
/// lease's data bytes does not kill that lease's `StableBacking`, and no
/// write at all kills a witnessed `NoAlias`. Everything else — an unknown
/// footprint, a `Top` region, an observable / throwing / safepointing
/// effect, or a family the footprint does not decide — falls through to
/// the Phase-0 rules below, unchanged and fail-closed.
///
/// `no_alias` is the witnessed-disjointness source: without an admitted
/// `NoAlias` between two bases, a write through one overlaps every region
/// of the other, so a missing witness kills exactly as Phase 0 did.
fn effect_conflict(
    fact: &Fact,
    eff: &EffectSummary,
    no_alias: &dyn Fn(ValueId, ValueId) -> bool,
) -> bool {
    // ---- DORADD Phase 1b: footprint-driven invalidation ----
    if eff.footprint_admits_invalidation() {
        if let Some(regions) = fact_observed_regions(fact) {
            // The gate above has already excluded every Phase-0 kill
            // trigger for these families, so this answer can only confirm
            // or strengthen the coarse one — never weaken it.
            return eff.footprint.kills_any_region(&regions, no_alias);
        }
    }
    let reentry = eff.may_reenter || eff.may_suspend || eff.may_access_shared_memory;
    let unknown_call = eff.may_call_user_code || eff.may_call_host || eff.may_reenter;
    match fact {
        // A re-entering instruction can detach/resize the backing store.
        Fact::StableBacking(_) => reentry,
        // An unknown call can mutate state, breaking no-alias.
        Fact::NoAlias(..) => unknown_call,
        // A memory-dependent instruction contradicts the fact.
        Fact::MemoryDependenceFree(_) => !eff.reads.is_empty() || !eff.writes.is_empty(),
        // F1/C1: a callback return can consume a stale call-target assumption.
        Fact::CallTarget(..) => eff.may_call_user_code || eff.may_reenter,
        // Calls can capture or expose the value.
        Fact::NoEscape(_) | Fact::NoCapture(_) | Fact::IdentityPreserved(_) => {
            eff.may_call_user_code || eff.may_call_host
        }
        // Re-entry invalidates value-range proofs (cf. t1_numeric A8.5).
        Fact::ExactInteger(_) | Fact::IntRange(..) | Fact::InBounds(..) => reentry,
        // FP reassociation is only sound if no observable effect can run.
        Fact::FPReassoc(_) => eff.is_observable(),
        _ => false,
    }
}

/// Can a GC at the use point violate the fact? A raw-address fact (`Aligned`)
/// is violated by a moving GC unless the value is pinned (pinning is a
/// separate `GcPin` fact in the T1 layer; here we fail closed).
fn gc_violation(fact: &Fact, eff: &EffectSummary) -> bool {
    match fact {
        Fact::Aligned(..) => eff.may_gc(),
        _ => false,
    }
}

/// Validity checker for facts. Owns the dominator tree, the per-instruction
/// effect summaries, the positional maps (instruction→block, value→def
/// block, value→def instruction), and the world/precondition classifications.
pub struct ValidityChecker {
    pub dominators: DominatorTree,
    pub effects: HashMap<InstId, EffectSummary>,
    /// Block containing each instruction (for positional dominance checks).
    pub inst_blocks: HashMap<InstId, BlockId>,
    /// Block where each value is defined.
    pub value_blocks: HashMap<ValueId, BlockId>,
    /// Defining instruction of each value (the fact's natural use point).
    pub value_insts: HashMap<ValueId, InstId>,
    /// Families whose world dependency (F6/C3) is currently unmet. By
    /// default the shape/prototype/property/call-target families are world-
    /// dependent: they encode process-local identities and cannot be
    /// serialized into a package without a world match.
    pub world_deps: BTreeSet<FactFamily>,
    /// Families that still require a runtime precondition (C2 guard recipe).
    /// By default `NonNull` and `InBounds` need a runtime guard in the
    /// generic path unless discharged by a guard.
    pub runtime_preconditions: BTreeSet<FactFamily>,
    /// Admitted `NoAlias` pairs — the witnessed-disjointness source the
    /// DORADD Phase-1b footprint relation leans on. Empty by default: with
    /// no witness, two different SSA bases may denote one object, so a
    /// write through one overlaps every region of the other (fail closed,
    /// exactly as Phase 0). Keys are stored in sorted order, so admission
    /// order never matters.
    pub no_alias_witnesses: BTreeSet<(ValueId, ValueId)>,
}

impl ValidityChecker {
    pub fn new() -> Self {
        let mut world_deps = BTreeSet::new();
        world_deps.insert(FactFamily::Shape);
        world_deps.insert(FactFamily::OwnDataProperty);
        world_deps.insert(FactFamily::Prototype);
        world_deps.insert(FactFamily::CallTarget);
        let mut runtime_preconditions = BTreeSet::new();
        runtime_preconditions.insert(FactFamily::NonNull);
        runtime_preconditions.insert(FactFamily::InBounds);
        Self {
            dominators: DominatorTree::new(),
            effects: HashMap::new(),
            inst_blocks: HashMap::new(),
            value_blocks: HashMap::new(),
            value_insts: HashMap::new(),
            world_deps,
            runtime_preconditions,
            no_alias_witnesses: BTreeSet::new(),
        }
    }

    /// Replace the world-dependency set (e.g. empty once the package's world
    /// has been matched, C3).
    pub fn set_world_deps(&mut self, deps: BTreeSet<FactFamily>) -> &mut Self {
        self.world_deps = deps;
        self
    }

    /// Mark all world dependencies as matched.
    pub fn clear_world_deps(&mut self) -> &mut Self {
        self.world_deps.clear();
        self
    }

    /// Replace the runtime-precondition set.
    pub fn set_runtime_preconditions(&mut self, pre: BTreeSet<FactFamily>) -> &mut Self {
        self.runtime_preconditions = pre;
        self
    }

    /// Admit one witnessed `NoAlias` pair (sorted key, so `(a, b)` and
    /// `(b, a)` are the same witness). The footprint relation may lean on
    /// it; nothing else changes.
    pub fn admit_no_alias(&mut self, a: ValueId, b: ValueId) -> &mut Self {
        let key = if a <= b { (a, b) } else { (b, a) };
        self.no_alias_witnesses.insert(key);
        self
    }

    /// Is there an admitted `NoAlias` between `a` and `b`?
    pub fn no_alias_witnessed(&self, a: ValueId, b: ValueId) -> bool {
        let key = if a <= b { (a, b) } else { (b, a) };
        self.no_alias_witnesses.contains(&key)
    }

    /// Check one fact at one instruction. Check order: well-formedness,
    /// dominance, effect conflict, world dependency, runtime precondition, GC.
    pub fn check(&self, fact: &Fact, at_inst: InstId) -> Result<(), ValidityError> {
        // (0) The fact payload itself must be well-formed.
        if !fact_well_formed(fact) {
            return Err(ValidityError::RuntimePrecondition { fact: fact.clone() });
        }
        // Positional checks only make sense at a real use point.
        if at_inst != NO_USE_POINT {
            // (1) Dominance: every subject must be defined on all paths to at_inst.
            if !self.dominated(fact, at_inst) {
                return Err(ValidityError::NotDominated { fact: fact.clone(), inst: at_inst });
            }
            // (2) Effect conflict at the use point (missing summary = top effect).
            let eff = self.effects.get(&at_inst).cloned().unwrap_or_else(unknown_effect);
            if effect_conflict(fact, &eff, &|a, b| self.no_alias_witnessed(a, b)) {
                return Err(ValidityError::EffectConflict { fact: fact.clone(), inst: at_inst });
            }
            // (6) GC safety at the use point.
            if gc_violation(fact, &eff) {
                return Err(ValidityError::GcViolation { fact: fact.clone() });
            }
        }
        // (3) World dependency (F6/C3).
        if self.world_deps.contains(&fact.family()) {
            return Err(ValidityError::WorldDependency { fact: fact.clone() });
        }
        // (4) Runtime precondition (C2).
        if self.runtime_preconditions.contains(&fact.family()) {
            return Err(ValidityError::RuntimePrecondition { fact: fact.clone() });
        }
        Ok(())
    }

    /// Check a whole fact set at each fact's natural point (its subject
    /// instruction, or the defining instruction of its subject value).
    /// Aggregates all errors in input order (deterministic).
    pub fn check_all(&self, facts: &[Fact]) -> Result<(), Vec<ValidityError>> {
        let mut errors = Vec::new();
        for f in facts {
            let at = f
                .subject_inst()
                .or_else(|| f.subject_value().and_then(|v| self.value_insts.get(&v).copied()))
                .unwrap_or(NO_USE_POINT);
            if let Err(e) = self.check(f, at) {
                errors.push(e);
            }
        }
        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }

    /// Is `fact` dominated at `at_inst`? Fails closed when a positional map
    /// entry is missing.
    fn dominated(&self, fact: &Fact, at_inst: InstId) -> bool {
        let use_block = match self.inst_blocks.get(&at_inst) {
            Some(b) => *b,
            None => return false,
        };
        match fact {
            Fact::MemoryDependenceFree(i) | Fact::FPReassoc(i) => {
                match self.inst_blocks.get(i) {
                    Some(def_block) => self.dominators.dominates(*def_block, use_block),
                    None => false,
                }
            }
            Fact::NoAlias(a, b) => {
                self.value_dominates(*a, use_block) && self.value_dominates(*b, use_block)
            }
            f => match f.subject_value() {
                Some(v) => self.value_dominates(v, use_block),
                None => false,
            },
        }
    }

    fn value_dominates(&self, v: ValueId, use_block: BlockId) -> bool {
        match self.value_blocks.get(&v) {
            Some(def_block) => self.dominators.dominates(*def_block, use_block),
            None => false,
        }
    }
}

impl Default for ValidityChecker {
    fn default() -> Self {
        Self::new()
    }
}

/// Entry point: check one fact at one instruction with the given checker.
pub fn check_validity(
    checker: &ValidityChecker,
    fact: &Fact,
    at_inst: InstId,
) -> Result<(), ValidityError> {
    checker.check(fact, at_inst)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::facts::grammar::FuncId;
    use crate::ssa::braun::ShapeId;

    /// Chain CFG: 0 -> 1 -> 2 (idom: 0->0, 1->0, 2->1).
    fn chain_checker() -> ValidityChecker {
        let mut idom = HashMap::new();
        idom.insert(BlockId(0), BlockId(0));
        idom.insert(BlockId(1), BlockId(0));
        idom.insert(BlockId(2), BlockId(1));
        let mut c = ValidityChecker::new();
        c.dominators = DominatorTree::from_idom(idom);
        c
    }

    #[test]
    fn test_validity_checker_dominance() {
        let mut c = chain_checker();
        // Value 5 defined in entry block 0; use at InstId(10) in block 2.
        c.value_blocks.insert(ValueId(5), BlockId(0));
        c.value_insts.insert(ValueId(5), InstId(1));
        c.inst_blocks.insert(InstId(1), BlockId(0));
        c.effects.insert(InstId(1), EffectSummary::pure());
        c.inst_blocks.insert(InstId(10), BlockId(2));
        c.effects.insert(InstId(10), EffectSummary::pure());
        // ExactInteger is neither world-dependent nor runtime-preconditioned
        // by default, so a dominated fact with a pure effect is valid.
        let f = Fact::ExactInteger(ValueId(5));
        assert!(c.check(&f, InstId(10)).is_ok());
        assert!(check_validity(&c, &f, InstId(10)).is_ok());

        // Value 6 defined in block 2, used at InstId(9) in block 1: block 2
        // does NOT dominate block 1 -> NotDominated.
        c.value_blocks.insert(ValueId(6), BlockId(2));
        c.value_insts.insert(ValueId(6), InstId(11));
        c.inst_blocks.insert(InstId(11), BlockId(2));
        c.inst_blocks.insert(InstId(9), BlockId(1));
        c.effects.insert(InstId(9), EffectSummary::pure());
        let f2 = Fact::ExactInteger(ValueId(6));
        match c.check(&f2, InstId(9)) {
            Err(ValidityError::NotDominated { fact, inst }) => {
                assert_eq!(fact, f2);
                assert_eq!(inst, InstId(9));
            }
            other => panic!("expected NotDominated, got {:?}", other),
        }

        // Missing def-block entry fails closed (not dominated).
        let f3 = Fact::ExactInteger(ValueId(99));
        assert!(matches!(
            c.check(&f3, InstId(10)),
            Err(ValidityError::NotDominated { .. })
        ));

        // NoAlias requires BOTH subjects to dominate: value 8 is defined in
        // block 2, which does not dominate the use in block 1 (InstId(9)).
        c.value_blocks.insert(ValueId(7), BlockId(0));
        c.value_blocks.insert(ValueId(8), BlockId(2));
        let f4 = Fact::NoAlias(ValueId(7), ValueId(8));
        assert!(matches!(
            c.check(&f4, InstId(9)),
            Err(ValidityError::NotDominated { .. })
        ));
        // Both defs in block 0, use in block 2 -> dominated -> Ok.
        c.value_blocks.insert(ValueId(8), BlockId(0));
        assert!(c.check(&f4, InstId(10)).is_ok());

        // check_all aggregates at each fact's natural point.
        let ok_set = vec![Fact::ExactInteger(ValueId(5))];
        assert!(c.check_all(&ok_set).is_ok());
        let bad_set = vec![Fact::ExactInteger(ValueId(5)), Fact::ExactInteger(ValueId(6))];
        match c.check_all(&bad_set) {
            Err(errs) => assert_eq!(errs.len(), 1),
            Ok(()) => panic!("expected one aggregated error"),
        }
    }

    #[test]
    fn test_validity_checker_effects() {
        let mut c = chain_checker();
        c.value_blocks.insert(ValueId(1), BlockId(0));
        c.inst_blocks.insert(InstId(20), BlockId(1));

        // StableBacking at a re-entering instruction -> EffectConflict.
        let mut reenter = EffectSummary::pure();
        reenter.may_reenter = true;
        c.effects.insert(InstId(20), reenter);
        let f = Fact::StableBacking(ValueId(1));
        assert!(matches!(
            c.check(&f, InstId(20)),
            Err(ValidityError::EffectConflict { .. })
        ));

        // Pure effect -> no conflict -> Ok.
        c.effects.insert(InstId(20), EffectSummary::pure());
        assert!(c.check(&f, InstId(20)).is_ok());

        // NoAlias at an instruction that may call user code -> EffectConflict.
        let mut call = EffectSummary::pure();
        call.may_call_user_code = true;
        c.effects.insert(InstId(20), call);
        c.value_blocks.insert(ValueId(2), BlockId(0));
        let fa = Fact::NoAlias(ValueId(1), ValueId(2));
        assert!(matches!(
            c.check(&fa, InstId(20)),
            Err(ValidityError::EffectConflict { .. })
        ));

        // Missing effect summary fails closed (top effect) -> EffectConflict.
        c.effects.remove(&InstId(20));
        assert!(matches!(
            c.check(&f, InstId(20)),
            Err(ValidityError::EffectConflict { .. })
        ));

        // MemoryDependenceFree contradicted by a memory-writing instruction.
        c.inst_blocks.insert(InstId(30), BlockId(1));
        let mut w = EffectSummary::pure();
        w.writes.insert(crate::ir::pcssa::Location::Elements(ValueId(1)));
        c.effects.insert(InstId(30), w);
        let fm = Fact::MemoryDependenceFree(InstId(30));
        assert!(matches!(
            c.check(&fm, InstId(30)),
            Err(ValidityError::EffectConflict { .. })
        ));
        c.effects.insert(InstId(30), EffectSummary::pure());
        assert!(c.check(&fm, InstId(30)).is_ok());
    }

    #[test]
    fn test_validity_checker_world_deps() {
        let mut c = chain_checker();
        c.value_blocks.insert(ValueId(1), BlockId(0));
        c.inst_blocks.insert(InstId(40), BlockId(1));
        c.effects.insert(InstId(40), EffectSummary::pure());

        // CallTarget is world-dependent by default (F6/C3): process-local
        // identity cannot be assumed across a package boundary.
        let f = Fact::CallTarget(ValueId(1), FuncId(3));
        assert!(matches!(
            c.check(&f, InstId(40)),
            Err(ValidityError::WorldDependency { .. })
        ));
        // ShapeFact likewise.
        let fs = Fact::ShapeFact(ValueId(1), ShapeId(4));
        assert!(matches!(
            c.check(&fs, InstId(40)),
            Err(ValidityError::WorldDependency { .. })
        ));

        // Once the world is matched (C3), the same fact is valid: dominance
        // holds (block 0 dominates block 1) and the pure effect does not
        // conflict with CallTarget.
        c.clear_world_deps();
        assert!(c.check(&f, InstId(40)).is_ok());
        assert!(c.check(&fs, InstId(40)).is_ok());

        // Re-introducing a world dep on another family is reported.
        let mut deps = BTreeSet::new();
        deps.insert(FactFamily::StableBacking);
        c.set_world_deps(deps);
        let fb = Fact::StableBacking(ValueId(1));
        assert!(matches!(
            c.check(&fb, InstId(40)),
            Err(ValidityError::WorldDependency { .. })
        ));
    }

    #[test]
    fn test_validity_checker_runtime_precondition_and_gc() {
        let mut c = chain_checker();
        c.value_blocks.insert(ValueId(1), BlockId(0));
        c.inst_blocks.insert(InstId(50), BlockId(1));
        c.effects.insert(InstId(50), EffectSummary::pure());

        // NonNull is runtime-preconditioned by default (needs a C2 guard).
        let fnn = Fact::NonNull(ValueId(1));
        assert!(matches!(
            c.check(&fnn, InstId(50)),
            Err(ValidityError::RuntimePrecondition { .. })
        ));
        // Discharge the precondition -> valid.
        c.set_runtime_preconditions(BTreeSet::new());
        assert!(c.check(&fnn, InstId(50)).is_ok());

        // Malformed facts fail the precondition check: empty range, bad align.
        assert!(matches!(
            c.check(&Fact::IntRange(ValueId(1), 10, 5), InstId(50)),
            Err(ValidityError::RuntimePrecondition { .. })
        ));
        assert!(matches!(
            c.check(&Fact::Aligned(ValueId(1), 3), InstId(50)),
            Err(ValidityError::RuntimePrecondition { .. })
        ));
        assert!(matches!(
            c.check(&Fact::PrototypeFact(ValueId(1), vec![]), InstId(50)),
            Err(ValidityError::RuntimePrecondition { .. })
        ));

        // Aligned at an allocating instruction -> GC can move the object.
        let mut alloc = EffectSummary::pure();
        alloc.may_allocate = true;
        c.effects.insert(InstId(50), alloc);
        let fa = Fact::Aligned(ValueId(1), 8);
        assert!(matches!(
            c.check(&fa, InstId(50)),
            Err(ValidityError::GcViolation { .. })
        ));
        // Pure effect -> no GC violation.
        c.effects.insert(InstId(50), EffectSummary::pure());
        assert!(c.check(&fa, InstId(50)).is_ok());
    }

    // ---- DORADD Phase 1b: footprint-driven invalidation ----
    use crate::ir::pcssa::effects::{Footprint, FootprintRegion, LeaseInterval};

    /// A quiet summary (passes the producer's admissibility gate) carrying
    /// the given write regions as its computed footprint.
    fn quiet_with_writes(writes: Vec<FootprintRegion>) -> EffectSummary {
        let fp = Footprint::known(BTreeSet::new(), writes.into_iter().collect(), 7);
        EffectSummary::pure().with_footprint(fp)
    }

    fn lease(base: u32, start: u64, len: u64) -> FootprintRegion {
        FootprintRegion::Lease(LeaseInterval::new(ValueId(base), start, len).expect("no overflow"))
    }

    #[test]
    fn a_data_byte_write_does_not_kill_stable_backing() {
        // The admission win: a typed-array store writes the lease's data
        // bytes (and reads its metadata); `StableBacking` observes only the
        // metadata, and data bytes are proved disjoint from it.
        let mut c = chain_checker();
        c.value_blocks.insert(ValueId(1), BlockId(0));
        c.inst_blocks.insert(InstId(20), BlockId(1));
        // The store's footprint: it *writes* the lease's data bytes and
        // *reads* the lease metadata (a detach/resize between def and use
        // would invalidate the access).
        c.effects
            .insert(InstId(20), quiet_with_writes(vec![lease(1, 8, 8)]));
        let f = Fact::StableBacking(ValueId(1));
        assert!(c.check(&f, InstId(20)).is_ok());
        // The same write through a *different* base, with the witness.
        c.effects.insert(InstId(20), quiet_with_writes(vec![lease(2, 8, 8)]));
        c.admit_no_alias(ValueId(1), ValueId(2));
        assert!(c.check(&f, InstId(20)).is_ok());
    }

    #[test]
    fn an_overlapping_write_kills_stable_backing() {
        let mut c = chain_checker();
        c.value_blocks.insert(ValueId(1), BlockId(0));
        c.inst_blocks.insert(InstId(20), BlockId(1));
        let f = Fact::StableBacking(ValueId(1));
        // Every region shape that can destabilize a backing: the lease
        // metadata itself (a detach/resize/free), an element store (which
        // can grow), a property write (which can be a `length` write) and
        // a dynamic key (which covers every key and the element store).
        for w in [
            vec![FootprintRegion::LeaseMeta { base: ValueId(1) }],
            vec![FootprintRegion::Elems { base: ValueId(1), lo: 0, hi: 4 }],
            vec![FootprintRegion::PropsAll { base: ValueId(1) }],
            vec![FootprintRegion::Prop { base: ValueId(1), key: 3 }],
            // A different base with no witness: two SSA values may denote
            // one object, so the write overlaps the metadata region.
            vec![lease(2, 8, 8)],
            vec![FootprintRegion::Top],
        ] {
            c.effects.insert(InstId(20), quiet_with_writes(w.clone()));
            assert!(
                matches!(c.check(&f, InstId(20)), Err(ValidityError::EffectConflict { .. })),
                "write {:?} must kill StableBacking",
                w
            );
        }
    }

    #[test]
    fn a_missing_witness_kills_but_the_witness_saves_the_fact() {
        let mut c = chain_checker();
        c.value_blocks.insert(ValueId(1), BlockId(0));
        c.inst_blocks.insert(InstId(20), BlockId(1));
        let f = Fact::StableBacking(ValueId(1));
        c.effects.insert(InstId(20), quiet_with_writes(vec![lease(2, 8, 8)]));
        // No witness: fail closed.
        assert!(matches!(
            c.check(&f, InstId(20)),
            Err(ValidityError::EffectConflict { .. })
        ));
        // The admitted witness proves the bases distinct: the fact lives.
        c.admit_no_alias(ValueId(1), ValueId(2));
        assert!(c.check(&f, InstId(20)).is_ok());
        // A witness about a *third* value proves nothing about this pair.
        c.admit_no_alias(ValueId(1), ValueId(3));
        c.effects.insert(InstId(20), quiet_with_writes(vec![lease(2, 8, 8)]));
        assert!(c.check(&f, InstId(20)).is_ok());
        c.effects
            .insert(InstId(20), quiet_with_writes(vec![lease(4, 8, 8)]));
        assert!(matches!(
            c.check(&f, InstId(20)),
            Err(ValidityError::EffectConflict { .. })
        ));
    }

    #[test]
    fn no_write_kills_a_witnessed_no_alias() {
        // Object identity is immutable in SSA: a store through one base of a
        // witnessed non-alias pair cannot make the two values alias.
        let mut c = chain_checker();
        c.value_blocks.insert(ValueId(1), BlockId(0));
        c.value_blocks.insert(ValueId(2), BlockId(0));
        c.inst_blocks.insert(InstId(20), BlockId(1));
        c.admit_no_alias(ValueId(1), ValueId(2));
        let f = Fact::NoAlias(ValueId(1), ValueId(2));
        for w in [
            vec![lease(1, 0, 64)],
            vec![lease(2, 0, 64)],
            vec![FootprintRegion::Elems { base: ValueId(2), lo: 0, hi: 8 }],
            vec![FootprintRegion::PropsAll { base: ValueId(1) }],
            vec![FootprintRegion::Top],
        ] {
            c.effects.insert(InstId(20), quiet_with_writes(w.clone()));
            assert!(
                c.check(&f, InstId(20)).is_ok(),
                "write {:?} must not kill a witnessed NoAlias",
                w
            );
        }
    }

    #[test]
    fn an_unknown_footprint_keeps_the_phase0_no_alias_rule() {
        // Without a computed footprint the Phase-0 rule stands: an unknown
        // call can mutate state, breaking no-alias.
        let mut c = chain_checker();
        c.value_blocks.insert(ValueId(1), BlockId(0));
        c.value_blocks.insert(ValueId(2), BlockId(0));
        c.inst_blocks.insert(InstId(20), BlockId(1));
        c.admit_no_alias(ValueId(1), ValueId(2));
        let f = Fact::NoAlias(ValueId(1), ValueId(2));
        let mut call = EffectSummary::pure();
        call.may_call_user_code = true;
        c.effects.insert(InstId(20), call);
        assert!(matches!(
            c.check(&f, InstId(20)),
            Err(ValidityError::EffectConflict { .. })
        ));
        // A quiet effect with the *default* (unknown) footprint is the
        // pre-Phase-1b answer: no conflict.
        c.effects.insert(InstId(20), EffectSummary::pure());
        assert!(c.check(&f, InstId(20)).is_ok());
    }

    #[test]
    fn a_forged_footprint_cannot_buy_precision() {
        // A summary that claims a narrow footprint beside flags the
        // producer's gate refuses (re-entry, user code, a throw, a
        // safepoint, a coarse top write set) never reaches the footprint
        // path, so the Phase-0 rules decide — and where Phase 0 has a kill
        // trigger, the fact dies despite the narrow claim.
        let mut c = chain_checker();
        c.value_blocks.insert(ValueId(1), BlockId(0));
        c.value_blocks.insert(ValueId(2), BlockId(0));
        c.inst_blocks.insert(InstId(20), BlockId(1));
        c.admit_no_alias(ValueId(1), ValueId(2));
        let narrow = vec![lease(1, 8, 8)];
        let mut reenter = quiet_with_writes(narrow.clone());
        reenter.may_reenter = true;
        let mut user_code = quiet_with_writes(narrow.clone());
        user_code.may_call_user_code = true;
        let mut throws = quiet_with_writes(narrow.clone());
        throws.may_throw = true;
        let mut safepoint = quiet_with_writes(narrow.clone());
        safepoint.may_safepoint = true;
        let mut top = quiet_with_writes(narrow);
        top.writes = LocationSet::top();
        for poisoned in [&reenter, &user_code, &throws, &safepoint, &top] {
            assert!(
                !poisoned.footprint_admits_invalidation(),
                "a poisoned summary must not admit its footprint"
            );
        }
        // Re-entry is a Phase-0 kill trigger for both decided families.
        c.effects.insert(InstId(20), reenter);
        assert!(matches!(
            c.check(&Fact::StableBacking(ValueId(1)), InstId(20)),
            Err(ValidityError::EffectConflict { .. })
        ));
        assert!(matches!(
            c.check(&Fact::NoAlias(ValueId(1), ValueId(2)), InstId(20)),
            Err(ValidityError::EffectConflict { .. })
        ));
        // An unknown call is the Phase-0 kill trigger for `NoAlias`.
        c.effects.insert(InstId(20), user_code);
        assert!(matches!(
            c.check(&Fact::NoAlias(ValueId(1), ValueId(2)), InstId(20)),
            Err(ValidityError::EffectConflict { .. })
        ));
        // The same narrow footprint beside clean flags is admitted — which
        // is what makes the gate, not the region set, the defense.
        c.effects
            .insert(InstId(20), quiet_with_writes(vec![lease(1, 8, 8)]));
        assert!(c.check(&Fact::StableBacking(ValueId(1)), InstId(20)).is_ok());
        assert!(c.check(&Fact::NoAlias(ValueId(1), ValueId(2)), InstId(20)).is_ok());
    }

    #[test]
    fn the_footprint_path_never_weakens_memory_dependence_free() {
        // `MemoryDependenceFree` is not footprint-decidable: the effect at
        // the fact's own subject writing memory contradicts it, whatever
        // the footprint says.
        let mut c = chain_checker();
        c.inst_blocks.insert(InstId(30), BlockId(1));
        let mut writes = quiet_with_writes(vec![lease(1, 0, 8)]);
        writes.writes.insert(crate::ir::pcssa::Location::Elements(ValueId(1)));
        c.effects.insert(InstId(30), writes);
        let fm = Fact::MemoryDependenceFree(InstId(30));
        assert!(matches!(
            c.check(&fm, InstId(30)),
            Err(ValidityError::EffectConflict { .. })
        ));
        // A pure footprint keeps it valid.
        c.effects.insert(
            InstId(30),
            EffectSummary::pure().with_footprint(Footprint::pure(7)),
        );
        assert!(c.check(&fm, InstId(30)).is_ok());
    }

    #[test]
    fn a_missing_effect_summary_still_fails_closed() {
        // No summary at all is the top effect: the footprint path is not
        // taken and the Phase-0 rules kill.
        let mut c = chain_checker();
        c.value_blocks.insert(ValueId(1), BlockId(0));
        c.value_blocks.insert(ValueId(2), BlockId(0));
        c.inst_blocks.insert(InstId(20), BlockId(1));
        c.admit_no_alias(ValueId(1), ValueId(2));
        assert!(matches!(
            c.check(&Fact::StableBacking(ValueId(1)), InstId(20)),
            Err(ValidityError::EffectConflict { .. })
        ));
        assert!(matches!(
            c.check(&Fact::NoAlias(ValueId(1), ValueId(2)), InstId(20)),
            Err(ValidityError::EffectConflict { .. })
        ));
    }
}
