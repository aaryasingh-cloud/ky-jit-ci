//! T2 property pass driver over PC-SSA — BASELINE Phase 7.2 (FINAL.md §7 T2).
//!
//! The pass is the *producer* side of the T2 object/shape/property package: it
//! walks an admitted PC-SSA function, produces the T2 fact families through
//! [`crate::ir::pcssa::facts_producer::FactProducer`], builds one candidate
//! guard recipe per eligible `GetProp`/`SetProp` site, and classifies it into
//! exactly one of three outcomes:
//!
//! | Outcome | When | What is emitted |
//! |---------|------|-----------------|
//! | **Specialized** | full static proof (shape + own-data-property + prototype + non-null, all with `FactId`s) *and* the receiver's definition dominates the site over a region with no observable effect | the direct-offset recipe **with fact references attached** (C3 proof package) |
//! | **Guarded** | the registry knowledge needed to author a recipe exists, but the static proof does not | the same direct-offset recipe **standing on its runtime guards alone**, with **no** fact references |
//! | **Generic** | no recipe can be authored (dynamic key, unknown shape, getter/setter/proxy/dictionary-mode, no registered slot, malformed IR, budget exhausted) | nothing — the op stays `PcOp::GetProp`/`SetProp` |
//!
//! # Soundness disciplines
//!
//! * **Registry knowledge is the admission floor.** A recipe is authored only
//!   when the shape registry names the receiver's shape, a non-empty prototype
//!   chain, the accessed key among the receiver's *own data* properties, and a
//!   registered slot offset. This is how getters, setters, `Proxy` receivers
//!   and dictionary-mode objects fail closed: the model has no entry for them,
//!   so there is no recipe to emit.
//! * **A valid fact is not a valid rewrite (finding F3).** The producer never
//!   decides that its own rewrite is correct. It runs the structural gates
//!   (`PropertyGuardRecipe::verify`, `terminal_is_sound`) and the admission
//!   gate (`ic::guard_recipes::admit`), and it hands the before→after effect
//!   refinement to the [`IndependentVerifier`]. The independent replay of the
//!   approved rules lives in `tests/verify/t2.rs`.
//! * **A true fact can still refuse a rewrite (finding F3, integrity half).**
//!   `Object.freeze` leaves the shape fact *true* — the layout is unchanged —
//!   while making an own-data store one the spec does not perform. A store
//!   whose receiver the model registers as frozen is declined outright
//!   ([`T2RejectReason::FrozenReceiver`]) rather than specialized or guarded:
//!   the generic path owns the strict-throws / sloppy-fails-silently
//!   distinction. Loads, and stores to sealed or merely non-extensible
//!   receivers, are unaffected — see [`crate::ir::facts::grammar::ShapeIntegrity`].
//! * **Facts are only claimed where they are valid.** `ShapeFact`,
//!   `OwnDataProperty` and `PrototypeFact` are established at the receiver's
//!   *definition*. They survive to the property site only when the defining
//!   block dominates the site's block **and** no observable effect (call,
//!   reentry, suspend, shared-memory access) can run in between — see
//!   [`region_is_clean`]. A dirty region demotes the site to *Guarded*: the
//!   guards still protect the access, but no proof reference may be attached.
//! * **Never raw access without the full guard set.** Every emitted recipe is
//!   built through `PropertyGuardRecipe::property_load`/`property_store`, which
//!   carries all six C2 guards; `to_pcssa` folds the two descriptor guards into
//!   the single PC-SSA `GuardOwnProperty` and keeps `GuardNoReentry`. The
//!   builtin `GuardRecipe::property_load` is *not* used: it omits
//!   `GuardNoReentry` and is rejected by `verify::property_guards`.
//! * **Total coverage.** Every discovered site ends up in `applied` or in
//!   `rejected`; a site is never silently dropped
//!   ([`T2PassReport::covers_every_site`]).

use crate::ic::guard_recipes::{admit, GuardFact, PropertyGuardRecipe};
use crate::ir::facts::grammar::{Fact, FactId};
use crate::ir::facts::validity::DominatorTree;
use crate::ir::pcssa::cfg::Cfg;
use crate::ir::pcssa::effects::{EffectSummary, Location, PropertyKey};
use crate::ir::pcssa::facts_producer::{FactProducer, ObjectModel};
use crate::ir::pcssa::ids::{BlockId, InstId, ValueId};
use crate::ir::pcssa::ops::{PcOp, PcPropertyOp, PropertyOpMap};
use crate::ir::pcssa::transform::{
    validate_transformation, CorrectnessRoute, IndependentVerifier, Transform, TransformId,
    ValidationError,
};
use crate::ir::pcssa::value::ValueDefinition;
use crate::verify::PcssaFunction;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

/// One admitted PC-SSA function, in the shape the pass consumes.
///
/// The four CFG-shaped fields are the same pieces [`crate::opt::t1_pass`] and
/// [`crate::opt::t3_pass`] consume, so all three passes read one function
/// image. The T2-specific fields are:
///
/// * `model` — the shape-registry knowledge (`ObjectModel`) the fact producer
///   turns into `ShapeFact`/`OwnDataProperty`/`PrototypeFact`. Absent entries
///   fail closed: an object with no registered shape produces no `ShapeFact`
///   and therefore no specialized access.
/// * `key_map` — the caller's static-key resolution for the `ValueId` operand
///   of a `GetProp`/`SetProp`. PC-SSA has no key resolver of its own, so the
///   caller supplies it; a key it cannot resolve statically is `Dynamic` and
///   the site stays generic.
/// * `slot_offsets` — `(receiver, key)` → the registered field offset the
///   direct-offset terminal reads or writes.
/// * `fact_ids` — the C3 proof-package `FactId` of each fact, for facts
///   established outside this pass. Facts the producer establishes here carry
///   the producer's own ids; this map overrides them.
/// * `deopt_base` — base trap id; one site's continuation is
///   `deopt_base + inst` (C4 continuation link).
/// * `max_recipes` — the code-size budget, in emitted recipes. Past it the
///   pass stops specializing and leaves the remaining sites generic.
#[derive(Clone, Copy)]
pub struct T2Function<'a> {
    pub cfg: &'a Cfg,
    pub insts: &'a HashMap<InstId, PcOp>,
    pub inst_block: &'a HashMap<InstId, BlockId>,
    pub value_inst: &'a HashMap<ValueId, InstId>,
    pub effects: &'a HashMap<InstId, EffectSummary>,
    pub model: &'a ObjectModel,
    pub key_map: &'a BTreeMap<ValueId, PropertyKey>,
    /// `PropertyKey` is not `Ord`, so this is a `HashMap`; determinism comes
    /// from visiting sites in instruction order, not from map order.
    pub slot_offsets: &'a HashMap<(ValueId, PropertyKey), usize>,
    /// `Fact` is not `Ord`, so this is a `HashMap`; determinism comes from
    /// sorting the emitted references by `FactId`, not from map order.
    pub fact_ids: &'a HashMap<Fact, FactId>,
    pub deopt_base: u64,
    pub max_recipes: usize,
}

/// Which property op a site is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum T2SiteKind {
    Load,
    Store,
}

/// One rewrite candidate: the instruction, the op kind, and the values the
/// recipe's guards and terminal name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct T2Site {
    pub inst: InstId,
    pub kind: T2SiteKind,
    /// The receiver the guards run on and the terminal's base.
    pub receiver: ValueId,
    /// The `ValueId` operand holding the property key.
    pub key: ValueId,
    /// The stored value (`Store` only).
    pub value: Option<ValueId>,
}

/// Which of the three T2 outcomes a site received.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum T2Class {
    /// Direct-offset rewrite with fact references attached.
    Specialized,
    /// Direct-offset recipe standing on its runtime guards alone.
    Guarded,
    /// No recipe: the op stays generic.
    Generic,
}

impl T2Class {
    pub fn name(self) -> &'static str {
        match self {
            T2Class::Specialized => "specialized",
            T2Class::Guarded => "guarded",
            T2Class::Generic => "generic",
        }
    }
}

/// Why a candidate was not applied. Always specific — a fallback names the
/// missing knowledge, never "not optimized".
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum T2RejectReason {
    /// The op is not a property access this package covers.
    NoCandidate,
    /// The key operand has no static resolution.
    DynamicKey,
    /// The receiver has no registered shape (getter/setter/proxy/dictionary).
    NoRegisteredShape,
    /// The receiver has no registered (non-empty) prototype chain.
    NoProtoChain,
    /// The receiver is frozen (`Object.freeze`): an own-data store to it is
    /// not a store the spec performs, so no direct-offset write may be
    /// emitted for the site. It stays generic, which is the path that throws
    /// in strict mode and fails silently in sloppy mode (audit-parity REPORT
    /// §2.4, finding F3).
    FrozenReceiver,
    /// The key is not among the receiver's own data properties.
    KeyNotOwn,
    /// No registered slot offset for `(receiver, key)`.
    NoSlotOffset,
    /// The receiver has no defining instruction (a parameter or a φ).
    NoDefiningInst,
    /// The receiver's definition does not dominate the site: malformed IR, so
    /// the modeled shape may not even be this receiver.
    NotDominated,
    /// An observable effect can run between the definition and the site, so
    /// the region's facts are not valid at the site.
    RegionDirty,
    /// The recipe is missing proof facts; carries every missing one.
    MissingFacts(Vec<GuardFact>),
    /// The recipe is structurally malformed or its terminal is unsound.
    UnsoundRecipe(String),
    /// `apply_t2` refused (instruction absent from the effect map).
    ApplyFailed,
    /// The `IndependentVerifier` refused the effect refinement.
    VerifierRejected(ValidationError),
    /// The code-size budget is exhausted.
    BudgetExceeded,
}

/// One rejected candidate. The op stays generic (`PcOp::GetProp`/`SetProp`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct T2Rejection {
    pub inst: InstId,
    pub kind: T2SiteKind,
    pub reason: T2RejectReason,
}

/// One applied T2 rewrite.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum T2Transform {
    /// Direct-offset access licensed by a full static proof, with fact
    /// references attached for the C3 proof package.
    Specialized {
        inst: InstId,
        receiver: ValueId,
        key: PropertyKey,
        offset: usize,
        value: Option<ValueId>,
        recipe: PropertyGuardRecipe,
        /// The grammar facts the rewrite relies on, in canonical order.
        facts: Vec<Fact>,
    },
    /// Direct-offset access licensed by the emitted guards alone. No fact
    /// reference is attached: the static proof is absent or not valid at the
    /// site, and claiming one would be a lie (finding F3).
    Guarded {
        inst: InstId,
        receiver: ValueId,
        key: PropertyKey,
        offset: usize,
        value: Option<ValueId>,
        recipe: PropertyGuardRecipe,
    },
}

impl T2Transform {
    pub fn inst(&self) -> InstId {
        match self {
            T2Transform::Specialized { inst, .. } | T2Transform::Guarded { inst, .. } => *inst,
        }
    }

    pub fn class(&self) -> T2Class {
        match self {
            T2Transform::Specialized { .. } => T2Class::Specialized,
            T2Transform::Guarded { .. } => T2Class::Guarded,
        }
    }

    pub fn kind(&self) -> T2SiteKind {
        match self {
            T2Transform::Specialized { value, .. } | T2Transform::Guarded { value, .. } => {
                if value.is_some() {
                    T2SiteKind::Store
                } else {
                    T2SiteKind::Load
                }
            }
        }
    }

    pub fn receiver(&self) -> ValueId {
        match self {
            T2Transform::Specialized { receiver, .. } | T2Transform::Guarded { receiver, .. } => {
                *receiver
            }
        }
    }

    pub fn key(&self) -> PropertyKey {
        match self {
            T2Transform::Specialized { key, .. } | T2Transform::Guarded { key, .. } => *key,
        }
    }

    pub fn offset(&self) -> usize {
        match self {
            T2Transform::Specialized { offset, .. } | T2Transform::Guarded { offset, .. } => *offset,
        }
    }

    pub fn recipe(&self) -> &PropertyGuardRecipe {
        match self {
            T2Transform::Specialized { recipe, .. } | T2Transform::Guarded { recipe, .. } => recipe,
        }
    }

    /// The grammar facts this rewrite relies on. Empty for `Guarded`: a
    /// guarded recipe claims no proof, only its runtime guards.
    pub fn facts(&self) -> &[Fact] {
        match self {
            T2Transform::Specialized { facts, .. } => facts,
            T2Transform::Guarded { .. } => &[],
        }
    }

    /// The PC-SSA property op the backend lowers. `None` only when the recipe
    /// has no PC-SSA fast path, which the authoring constructors never produce
    /// for a direct-offset terminal.
    pub fn to_pc_property_op(&self) -> Option<PcPropertyOp> {
        let value = match self {
            T2Transform::Specialized { value, .. } | T2Transform::Guarded { value, .. } => *value,
        };
        self.recipe()
            .to_pc_property_op(self.inst(), self.receiver(), self.key(), value)
    }
}

impl Transform for T2Transform {
    fn id(&self) -> TransformId {
        // The instruction id is unique per site (one op per instruction), so it
        // is already a deterministic, collision-free transform identity.
        TransformId(self.inst().0)
    }

    fn correctness_route(&self) -> CorrectnessRoute {
        // Both outcomes stand on runtime guards that the independent replay
        // re-derives; `Specialized` additionally carries fact references the
        // replay re-checks against the IR. Neither is self-validated here.
        CorrectnessRoute::SoundIndependentValidation
    }
}

/// Measured-benefit counters. Every number is a deterministic property of the
/// pass run, so the admission gates can compare it across builds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct T2Stats {
    /// Property sites discovered.
    pub sites: u32,
    /// Direct-offset rewrites with fact references attached.
    pub specialized: u32,
    /// Direct-offset recipes standing on their guards alone.
    pub guarded: u32,
    /// Sites left generic.
    pub generic: u32,
    /// Sites left generic because the recipe budget was exhausted.
    pub budget_exhausted: u32,
    /// Fact references emitted into the proof package.
    pub fact_refs: u32,
    /// Relied-on facts with no `FactId` (the artifact must not claim them).
    pub unresolved_facts: u32,
}

/// The result of running the T2 pass over one function.
#[derive(Debug, Clone, Default)]
pub struct T2PassReport {
    /// Applied rewrites, in deterministic site order.
    pub applied: Vec<T2Transform>,
    /// Sites left generic, in the same order, each with its reason.
    pub rejected: Vec<T2Rejection>,
    /// C3 proof-package fact references per specialized instruction.
    pub fact_refs: BTreeMap<InstId, Vec<FactId>>,
    /// Grammar facts the specialized rewrites relied on.
    pub facts_used: HashSet<Fact>,
    /// Relied-on facts with no `FactId` — they cannot be serialized into a
    /// proof package, so the artifact must not claim them.
    pub unresolved_facts: HashSet<Fact>,
    /// The PC-SSA property ops the backend lowers, in instruction order.
    pub property_ops: PropertyOpMap,
    /// Effect map after every applied rewrite.
    pub effects_after: HashMap<InstId, EffectSummary>,
    /// Counters for the admission gates (measured benefit).
    pub stats: T2Stats,
}

impl T2PassReport {
    /// True when every discovered site is accounted for exactly once: applied
    /// or rejected. A `false` result means the pass silently dropped a site —
    /// a bug, and one the independent replay re-derives.
    pub fn covers_every_site(&self, sites: &[T2Site]) -> bool {
        let mut seen: BTreeSet<InstId> = BTreeSet::new();
        for t in &self.applied {
            if !seen.insert(t.inst()) {
                return false; // double-handled
            }
        }
        for r in &self.rejected {
            if !seen.insert(r.inst) {
                return false; // double-handled
            }
        }
        seen.len() == sites.len() && sites.iter().all(|s| seen.contains(&s.inst))
    }

    /// The applied rewrite for `inst`, if any.
    pub fn transform_for(&self, inst: InstId) -> Option<&T2Transform> {
        self.applied.iter().find(|t| t.inst() == inst)
    }
}

/// Build the read-only PC-SSA view the fact producer consumes from the raw
/// pieces the pass was handed.
///
/// The view carries exactly the instruction/block/value-definition image; φ
/// nodes are not reconstructed (the producer fails closed on φ-defined values,
/// which is the correct answer for a property receiver anyway).
fn pcssa_view(f: &T2Function) -> PcssaFunction {
    let mut view = PcssaFunction::new(BlockId(0));
    for raw in 0..f.cfg.block_count() {
        let block = BlockId(raw);
        view.blocks.insert(block, f.cfg.block(block).instructions.clone());
        if let Some(term) = &f.cfg.block(block).terminator {
            view.terminators.insert(block, term.clone());
        }
    }
    for (&inst, op) in f.insts {
        view.insts.insert(inst, op.clone());
    }
    for (&value, &inst) in f.value_inst {
        view.value_defs.insert(value, ValueDefinition::Instruction(inst));
    }
    view
}

/// The proven grammar-fact set, plus the `FactId` each one serializes under.
///
/// The producer's own ids are used for the facts it establishes in this
/// function; `f.fact_ids` overrides them (and supplies ids for facts
/// established elsewhere, e.g. in another unit's proof package).
fn build_t2_fact_set(f: &T2Function) -> (HashSet<Fact>, HashMap<Fact, FactId>) {
    let view = pcssa_view(f);
    let produced = FactProducer::new(&view, f.model.clone()).produce();
    let mut proven: HashSet<Fact> = HashSet::new();
    let mut ids: HashMap<Fact, FactId> = HashMap::new();
    for p in produced {
        proven.insert(p.fact.clone());
        ids.entry(p.fact).or_insert(p.id);
    }
    for (fact, id) in f.fact_ids {
        ids.insert(fact.clone(), *id);
    }
    (proven, ids)
}

/// Every T2-eligible op in `f`, in deterministic order (blocks by id,
/// instructions in block order).
pub fn discover_t2_sites(f: &T2Function) -> Vec<T2Site> {
    let mut sites = Vec::new();
    let mut blocks: Vec<BlockId> = (0..f.cfg.block_count()).map(BlockId).collect();
    blocks.sort_by_key(|b| b.0);
    for block in blocks {
        for &inst in &f.cfg.block(block).instructions {
            let Some(op) = f.insts.get(&inst) else { continue };
            let site = match op {
                PcOp::GetProp { obj, key } => Some(T2Site {
                    inst,
                    kind: T2SiteKind::Load,
                    receiver: *obj,
                    key: *key,
                    value: None,
                }),
                PcOp::SetProp { obj, key, val } => Some(T2Site {
                    inst,
                    kind: T2SiteKind::Store,
                    receiver: *obj,
                    key: *key,
                    value: Some(*val),
                }),
                _ => None,
            };
            if let Some(site) = site {
                sites.push(site);
            }
        }
    }
    sites.sort_by_key(|s| s.inst.0);
    sites
}

/// Every block that can reach `target` (including `target` itself).
fn blocks_reaching(cfg: &Cfg, target: BlockId) -> BTreeSet<BlockId> {
    let mut seen: BTreeSet<BlockId> = BTreeSet::new();
    seen.insert(target);
    let mut work = vec![target];
    while let Some(block) = work.pop() {
        for edge_id in cfg.predecessors(block) {
            let Some(edge) = cfg.edge(edge_id) else { continue };
            if seen.insert(edge.source) {
                work.push(edge.source);
            }
        }
    }
    seen
}

/// Position of `inst` inside its block's instruction list.
fn index_in_block(cfg: &Cfg, block: BlockId, inst: InstId) -> Option<usize> {
    cfg.block(block).instructions.iter().position(|&i| i == inst)
}

/// True when no observable effect can run between the receiver's definition
/// and the property site.
///
/// Soundness rule: given `def_block` dominates `site_block`, every instruction
/// on any def→site path lies in `dominates(def_block) ∩ reaching(site_block)`.
/// The check walks exactly those instructions — all of them in intermediate
/// blocks, only the ones *after* the definition in `def_block`, and only the
/// ones *before* the site in `site_block`. An instruction with
/// [`EffectSummary::is_observable`] effects (a call, a reentry, a suspend, a
/// shared-memory access) can invalidate the shape, descriptor or prototype
/// facts the region's proof relies on, so the region is dirty and those facts
/// may not be claimed at the site.
///
/// The check reads the effect map the pass is carrying forward, which starts
/// as the caller's input map and is refined — effects only ever *removed*, as
/// the independent refinement checker enforces — each time a site is
/// rewritten. That is what makes two adjacent accesses on the same receiver
/// (`o.x = 1; y = o.x;`) both specializable: the first rewrite's refined
/// summary is a direct field access, so it cannot invalidate the facts the
/// second one relies on. An instruction that was never rewritten keeps its
/// original summary, so an intervening call still dirties the region.
///
/// The replay re-derives the same map by applying the same rule in the same
/// instruction order, so the check stays independently reproducible.
fn region_is_clean(
    f: &T2Function,
    effects: &HashMap<InstId, EffectSummary>,
    dom: &DominatorTree,
    def_block: BlockId,
    def_inst: InstId,
    site_block: BlockId,
    site_inst: InstId,
) -> bool {
    let reaching = blocks_reaching(f.cfg, site_block);
    let def_pos = index_in_block(f.cfg, def_block, def_inst);
    let site_pos = index_in_block(f.cfg, site_block, site_inst);
    for block in &reaching {
        // Only blocks the definition dominates are on a def→site path.
        if !dom.dominates(def_block, *block) {
            continue;
        }
        let insts = &f.cfg.block(*block).instructions;
        // The instruction range of this block that lies on a def→site path:
        // everything in intermediate blocks, everything after the definition
        // in the defining block, everything before the site in the site
        // block, and — when both are the same block — strictly between them.
        // The definition and the site itself are never re-checked: the
        // definition establishes the facts and the site consumes them.
        let (lo, hi) = if *block == def_block && *block == site_block {
            (
                def_pos.map_or(0, |i| i + 1),
                site_pos.unwrap_or(insts.len()),
            )
        } else if *block == def_block {
            (def_pos.map_or(0, |i| i + 1), insts.len())
        } else if *block == site_block {
            (0, site_pos.unwrap_or(insts.len()))
        } else {
            (0, insts.len())
        };
        for &inst in insts.iter().skip(lo).take(hi.saturating_sub(lo)) {
            if let Some(e) = effects.get(&inst) {
                if e.is_observable() {
                    return false;
                }
            }
            // An instruction with no recorded effect is treated as observable:
            // the caller's effect map is the only evidence, and absence of
            // evidence is not evidence of absence.
            else {
                return false;
            }
        }
    }
    true
}

/// The recipe a site would emit, or the reason none can be authored.
///
/// This is the admission floor: without shape-registry knowledge there is no
/// recipe at all, which is how getters, setters, `Proxy` receivers and
/// dictionary-mode objects fail closed.
fn author_recipe(f: &T2Function, site: &T2Site) -> Result<PropertyGuardRecipe, T2RejectReason> {
    let Some(PropertyKey::Static(_)) = f.key_map.get(&site.key) else {
        return Err(T2RejectReason::DynamicKey);
    };
    let key = *f.key_map.get(&site.key).expect("checked above");
    // ---- the integrity gate (audit-parity REPORT §2.4) -------------------
    //
    // A store to a *frozen* object's own data property is not a store the
    // spec performs: strict mode throws a `TypeError`, sloppy mode fails
    // silently, and either way the field keeps its old value. Specializing
    // the site to a direct-offset write answers that question the wrong way
    // (the Metal probe printed `2` where the VM printed `1`), which is
    // finding F3 exactly: the shape fact is still *true* — freezing does not
    // change the shape — but it no longer licenses this rewrite.
    //
    // The site is therefore declined outright rather than demoted to
    // `Guarded`: a guarded recipe still emits the direct-offset store behind
    // its runtime guards, and nothing in the C2 guard set (NonNull /
    // ExactShape / PrototypeDeps / OwnDataProperty / StableDescriptor /
    // NoUnknownCall) observes writability, so the guarded route would honor
    // the frozen write too. Staying generic hands the site to the semantic
    // helper, which owns the strict/sloppy distinction.
    //
    // Loads are unaffected: reading a non-writable property is legal. Sealed
    // and merely non-extensible objects are unaffected too: seal leaves
    // existing writable data properties writable (`ShapeIntegrity::
    // allows_own_store`), so only the frozen state declines.
    if site.kind == T2SiteKind::Store && !f.model.integrity_of(&site.receiver).allows_own_store() {
        return Err(T2RejectReason::FrozenReceiver);
    }
    let Some(&shape) = f.model.shapes.get(&site.receiver) else {
        return Err(T2RejectReason::NoRegisteredShape);
    };
    let Some(chain) = f.model.proto_chains.get(&site.receiver) else {
        return Err(T2RejectReason::NoProtoChain);
    };
    if chain.is_empty() {
        return Err(T2RejectReason::NoProtoChain);
    }
    let own = f.model.own_props.get(&site.receiver);
    if !own.is_some_and(|keys| keys.contains(&key)) {
        return Err(T2RejectReason::KeyNotOwn);
    }
    let Some(&offset) = f.slot_offsets.get(&(site.receiver, key)) else {
        return Err(T2RejectReason::NoSlotOffset);
    };
    let deopt = f.deopt_base + site.inst.0 as u64;
    let recipe = match site.kind {
        T2SiteKind::Load => {
            PropertyGuardRecipe::property_load(site.receiver, shape, chain.clone(), key, offset, deopt)
        }
        T2SiteKind::Store => {
            let Some(value) = site.value else {
                return Err(T2RejectReason::NoCandidate);
            };
            PropertyGuardRecipe::property_store(
                site.receiver,
                shape,
                chain.clone(),
                key,
                offset,
                value,
                deopt,
            )
        }
    };
    // Producer-side structural gates. These are not a correctness claim: they
    // only refuse to emit a recipe the shared C2 vocabulary already declares
    // malformed or terminal-unsound (finding F3).
    if let Err(reason) = recipe.verify() {
        return Err(T2RejectReason::UnsoundRecipe(reason.to_string()));
    }
    if !recipe.terminal_is_sound() {
        return Err(T2RejectReason::UnsoundRecipe(
            "direct-offset terminal is not licensed by the guard set".to_string(),
        ));
    }
    Ok(recipe)
}

/// Classify one site: specialized, guarded, or generic.
///
/// `effects` is the effect map carried forward by the pass: the caller's
/// input map with every already-rewritten site's summary refined. It is what
/// the region check reads, so a rewrite never dirties the region of a later
/// site on the same receiver.
fn classify_site(
    f: &T2Function,
    site: &T2Site,
    proven: &HashSet<Fact>,
    dom: &DominatorTree,
    effects: &HashMap<InstId, EffectSummary>,
) -> Result<T2Transform, T2RejectReason> {
    let recipe = author_recipe(f, site)?;

    // ---- the static-proof route ------------------------------------------
    let specialized = (|| {
        let &def_inst = f.value_inst.get(&site.receiver).ok_or(T2RejectReason::NoDefiningInst)?;
        let def_block = *f
            .inst_block
            .get(&def_inst)
            .ok_or(T2RejectReason::NoDefiningInst)?;
        let site_block = *f
            .inst_block
            .get(&site.inst)
            .ok_or(T2RejectReason::NoCandidate)?;
        if !dom.dominates(def_block, site_block) {
            return Err(T2RejectReason::NotDominated);
        }
        if !region_is_clean(f, effects, dom, def_block, def_inst, site_block, site.inst) {
            return Err(T2RejectReason::RegionDirty);
        }
        let admission = admit(&recipe, proven);
        if !admission.is_admitted() {
            return Err(T2RejectReason::MissingFacts(admission.missing()));
        }
        Ok(())
    })();

    match specialized {
        Ok(()) => Ok(T2Transform::Specialized {
            inst: site.inst,
            receiver: site.receiver,
            key: *f.key_map.get(&site.key).expect("resolved in author_recipe"),
            offset: recipe_offset(&recipe),
            value: site.value,
            facts: proven_facts_for(&recipe, proven),
            recipe,
        }),
        // A missing or invalid static proof demotes to *Guarded*: the emitted
        // guards protect the access on their own, so no fact reference is
        // attached. `NotDominated` is the exception — it means the IR itself
        // is malformed, so nothing about the receiver may be assumed.
        Err(reason @ T2RejectReason::NotDominated) => Err(reason),
        Err(_) => Ok(T2Transform::Guarded {
            inst: site.inst,
            receiver: site.receiver,
            key: *f.key_map.get(&site.key).expect("resolved in author_recipe"),
            offset: recipe_offset(&recipe),
            value: site.value,
            recipe,
        }),
    }
}

/// The offset the recipe's direct-offset terminal names.
fn recipe_offset(recipe: &PropertyGuardRecipe) -> usize {
    match &recipe.terminal {
        crate::ic::guard_recipes::GuardTerminal::DirectOffsetLoad { offset, .. }
        | crate::ic::guard_recipes::GuardTerminal::DirectOffsetStore { offset, .. } => *offset,
        _ => 0,
    }
}

/// The grammar facts the recipe's guards depend on, in canonical order,
/// restricted to the ones actually proven.
fn proven_facts_for(recipe: &PropertyGuardRecipe, proven: &HashSet<Fact>) -> Vec<Fact> {
    let mut out: Vec<Fact> = Vec::new();
    for gf in recipe.required_facts() {
        if let Some(fact) = gf.to_grammar_fact() {
            if proven.contains(&fact) && !out.contains(&fact) {
                out.push(fact);
            }
        }
    }
    out
}

/// Apply one rewrite to the effect map: the property access becomes a pure
/// field read (load) or field read+write (store) at a fixed offset.
///
/// `None` when the instruction is absent from the effect map — the caller's
/// image is incomplete, which is a fallback, never a guess.
pub fn apply_t2(
    t: &T2Transform,
    effects: &HashMap<InstId, EffectSummary>,
) -> Option<HashMap<InstId, EffectSummary>> {
    let before = effects.get(&t.inst())?;
    let field = Location::Field(t.receiver(), key_u32(t.key()));
    let mut after = EffectSummary::pure();
    after.reads.insert(field);
    if t.kind() == T2SiteKind::Store {
        after.writes.insert(field);
    }
    // A store whose generic effects claim no write is a malformed input: the
    // refinement checker would (correctly) refuse to let the rewrite *add* a
    // write. Refuse here instead, so the site stays generic.
    if t.kind() == T2SiteKind::Store && before.writes.is_empty() {
        return None;
    }
    let mut out = effects.clone();
    out.insert(t.inst(), after);
    Some(out)
}

/// The static key payload, or `u32::MAX` for a dynamic key (never emitted:
/// dynamic keys are rejected before a recipe is authored).
fn key_u32(key: PropertyKey) -> u32 {
    match key {
        PropertyKey::Static(k) => k,
        PropertyKey::Dynamic => u32::MAX,
    }
}

/// Record the C3 proof-package references for one specialized rewrite.
fn record_fact_refs(
    report: &mut T2PassReport,
    t: &T2Transform,
    ids: &HashMap<Fact, FactId>,
) {
    let mut refs: Vec<FactId> = Vec::new();
    for fact in t.facts() {
        report.facts_used.insert(fact.clone());
        match ids.get(fact) {
            Some(id) => refs.push(*id),
            // A fact with no FactId cannot be serialized into the proof
            // package; the artifact must not claim it.
            None => {
                report.unresolved_facts.insert(fact.clone());
            }
        }
    }
    refs.sort_by_key(|id| id.0);
    refs.dedup();
    report.stats.fact_refs += refs.len() as u32;
    report.fact_refs.insert(t.inst(), refs);
}

/// Run the T2 property package over one admitted PC-SSA function.
///
/// Deterministic: sites are visited in instruction-id order, so the report's
/// vectors, the emitted property ops and the resulting effect map are
/// reproducible. The effect map is carried forward across sites — each
/// accepted rewrite refines its own entry — so the region check of a later
/// site sees the refined, not the generic, summary of an earlier one.
pub fn run_t2_pass(f: &T2Function, verifier: &mut IndependentVerifier) -> T2PassReport {
    let (proven, ids) = build_t2_fact_set(f);
    let sites = discover_t2_sites(f);
    let dom = DominatorTree::from_cfg(f.cfg);
    let mut report = T2PassReport::default();
    let mut current = f.effects.clone();
    report.stats.sites = sites.len() as u32;

    for site in &sites {
        // Code-size budget: past it the site stays generic, deterministically
        // in instruction order.
        if report.applied.len() >= f.max_recipes {
            report.stats.budget_exhausted += 1;
            report.stats.generic += 1;
            report.rejected.push(T2Rejection {
                inst: site.inst,
                kind: site.kind,
                reason: T2RejectReason::BudgetExceeded,
            });
            continue;
        }
        match classify_site(f, site, &proven, &dom, &current) {
            Ok(t) => {
                let after = match apply_t2(&t, &current) {
                    Some(after) => after,
                    None => {
                        report.stats.generic += 1;
                        report.rejected.push(T2Rejection {
                            inst: site.inst,
                            kind: site.kind,
                            reason: T2RejectReason::ApplyFailed,
                        });
                        continue;
                    }
                };
                match validate_transformation(verifier, &t, &current, &after, None) {
                    Ok(()) => {
                        match t.class() {
                            T2Class::Specialized => {
                                record_fact_refs(&mut report, &t, &ids);
                                report.stats.specialized += 1;
                            }
                            T2Class::Guarded => report.stats.guarded += 1,
                            T2Class::Generic => {}
                        }
                        if let Some(op) = t.to_pc_property_op() {
                            report.property_ops.insert(t.inst(), op);
                        }
                        report.applied.push(t);
                        current = after;
                    }
                    Err(reason) => {
                        report.stats.generic += 1;
                        report.rejected.push(T2Rejection {
                            inst: site.inst,
                            kind: site.kind,
                            reason: T2RejectReason::VerifierRejected(reason),
                        });
                    }
                }
            }
            Err(reason) => {
                report.stats.generic += 1;
                report.rejected.push(T2Rejection {
                    inst: site.inst,
                    kind: site.kind,
                    reason,
                });
            }
        }
    }

    report.effects_after = current;
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::pcssa::edge::{EdgeKind, EdgeOrigin};
    use crate::ir::pcssa::ops::PcConst;

    fn vid(n: u32) -> ValueId {
        ValueId(n)
    }
    fn iid(n: u32) -> InstId {
        InstId(n)
    }
    fn sid(n: u16) -> crate::ssa::ShapeId {
        crate::ssa::ShapeId(n)
    }

    /// The shape-registry knowledge one ordinary object with one own data
    /// property at static key 7, slot offset 16.
    fn model() -> ObjectModel {
        ObjectModel::new()
            .with_shape(vid(1), sid(42))
            .with_own_props(vid(1), vec![PropertyKey::Static(7)])
            .with_proto_chain(vid(1), vec![sid(42), sid(0)])
    }

    fn key_map() -> BTreeMap<ValueId, PropertyKey> {
        BTreeMap::from([(vid(2), PropertyKey::Static(7))])
    }

    fn slot_offsets() -> HashMap<(ValueId, PropertyKey), usize> {
        HashMap::from([((vid(1), PropertyKey::Static(7)), 16)])
    }

    /// One block: `obj = Alloc`, `x = GetProp(obj, #7)`, `Return(x)`.
    fn load_function() -> T2Pieces {
        let mut cfg = Cfg::new();
        let b0 = cfg.add_block();
        let mut insts: HashMap<InstId, PcOp> = HashMap::new();
        let mut inst_block = HashMap::new();
        let mut value_inst: HashMap<ValueId, InstId> = HashMap::new();
        insts.insert(iid(0), PcOp::Alloc { size: vid(9) });
        inst_block.insert(iid(0), b0);
        value_inst.insert(vid(1), iid(0));
        insts.insert(iid(1), PcOp::GetProp { obj: vid(1), key: vid(2) });
        inst_block.insert(iid(1), b0);
        value_inst.insert(vid(3), iid(1));
        insts.insert(iid(2), PcOp::Const { val: PcConst::Int(7) });
        inst_block.insert(iid(2), b0);
        value_inst.insert(vid(2), iid(2));
        insts.insert(iid(3), PcOp::Return { val: Some(vid(3)) });
        inst_block.insert(iid(3), b0);
        value_inst.insert(vid(4), iid(3));
        cfg.block_mut(b0).instructions.extend([iid(0), iid(1), iid(2), iid(3)]);
        T2Pieces { cfg, insts, inst_block, value_inst }
    }

    /// Generic (pre-transform) effects for a property load: the receiver may
    /// be a proxy, the key may name a getter, so it may call user code.
    fn generic_load_effects(insts: &HashMap<InstId, PcOp>) -> HashMap<InstId, EffectSummary> {
        let mut out = HashMap::new();
        for (&inst, op) in insts {
            let mut e = EffectSummary::pure();
            match op {
                PcOp::GetProp { obj, .. } => {
                    e.may_throw = true;
                    e.may_call_user_code = true;
                    e.may_reenter = true;
                    e.reads.insert(Location::AllFields(*obj));
                    e.writes.insert(Location::AllFields(*obj));
                }
                PcOp::SetProp { obj, .. } => {
                    e.may_throw = true;
                    e.may_call_user_code = true;
                    e.may_reenter = true;
                    e.reads.insert(Location::AllFields(*obj));
                    e.writes.insert(Location::AllFields(*obj));
                }
                _ => {}
            }
            out.insert(inst, e);
        }
        out
    }

    struct T2Pieces {
        cfg: Cfg,
        insts: HashMap<InstId, PcOp>,
        inst_block: HashMap<InstId, BlockId>,
        value_inst: HashMap<ValueId, InstId>,
    }

    fn run(
        pieces: &T2Pieces,
        model: &ObjectModel,
        key_map: &BTreeMap<ValueId, PropertyKey>,
        slots: &HashMap<(ValueId, PropertyKey), usize>,
        max_recipes: usize,
    ) -> T2PassReport {
        let effects = generic_load_effects(&pieces.insts);
        let fact_ids: HashMap<Fact, FactId> = HashMap::new();
        let f = T2Function {
            cfg: &pieces.cfg,
            insts: &pieces.insts,
            inst_block: &pieces.inst_block,
            value_inst: &pieces.value_inst,
            effects: &effects,
            model,
            key_map,
            slot_offsets: slots,
            fact_ids: &fact_ids,
            deopt_base: 1000,
            max_recipes,
        };
        let mut v = IndependentVerifier::new();
        run_t2_pass(&f, &mut v)
    }

    #[test]
    fn full_proof_specializes_with_fact_refs() {
        let pieces = load_function();
        let sites = {
            let effects = generic_load_effects(&pieces.insts);
            let fact_ids: HashMap<Fact, FactId> = HashMap::new();
            let f = T2Function {
                cfg: &pieces.cfg,
                insts: &pieces.insts,
                inst_block: &pieces.inst_block,
                value_inst: &pieces.value_inst,
                effects: &effects,
                model: &model(),
                key_map: &key_map(),
                slot_offsets: &slot_offsets(),
                fact_ids: &fact_ids,
                deopt_base: 1000,
                max_recipes: 8,
            };
            discover_t2_sites(&f)
        };
        assert_eq!(sites.len(), 1);
        assert_eq!(sites[0].kind, T2SiteKind::Load);

        let report = run(&pieces, &model(), &key_map(), &slot_offsets(), 8);
        assert_eq!(report.stats.specialized, 1);
        assert_eq!(report.stats.guarded, 0);
        assert_eq!(report.stats.generic, 0);
        assert!(report.covers_every_site(&sites));
        let t = &report.applied[0];
        assert_eq!(t.class(), T2Class::Specialized);
        assert_eq!(t.offset(), 16);
        // All four grammar facts are proven and referenced.
        assert_eq!(t.facts().len(), 4);
        assert!(t.facts().contains(&Fact::NonNull(vid(1))));
        assert!(t.facts().contains(&Fact::ShapeFact(vid(1), sid(42))));
        assert!(t.facts().contains(&Fact::OwnDataProperty(vid(1), PropertyKey::Static(7))));
        assert!(t.facts().contains(&Fact::PrototypeFact(vid(1), vec![sid(42), sid(0)])));
        // The recipe carries the full six-guard C2 set.
        assert!(t.recipe().missing_guards().is_empty());
        assert!(t.recipe().terminal_is_sound());
        // The projected PC-SSA recipe keeps GuardNoReentry.
        let pc = t.to_pc_property_op().expect("direct-offset terminal");
        assert!(pc
            .recipe()
            .guards
            .contains(&crate::ir::pcssa::ops::Guard::GuardNoReentry));
        // The effect refinement is a pure field read.
        let after = &report.effects_after[&iid(1)];
        assert!(!after.may_throw && !after.may_call_user_code && !after.may_reenter);
        assert!(after.reads.contains(&Location::Field(vid(1), 7)));
        assert!(after.writes.is_empty());
    }

    /// No registered prototype chain: there is no `GuardPrototypeIntact` to
    /// author, so there is no recipe at all — the site stays generic. This is
    /// the fail-closed half of the admission floor (a prototype getter must
    /// never be bypassed by a direct-offset read).
    #[test]
    fn missing_proto_chain_stays_generic() {
        let pieces = load_function();
        let m = ObjectModel::new()
            .with_shape(vid(1), sid(42))
            .with_own_props(vid(1), vec![PropertyKey::Static(7)]);
        let report = run(&pieces, &m, &key_map(), &slot_offsets(), 8);
        assert_eq!(report.stats.specialized, 0);
        assert_eq!(report.stats.guarded, 0);
        assert_eq!(report.stats.generic, 1);
        assert!(report.property_ops.is_empty());
        assert_eq!(report.rejected[0].reason, T2RejectReason::NoProtoChain);
    }

    /// A registered but *empty* prototype chain is the same fail-closed case:
    /// an empty dependency set cannot license a direct-offset access.
    #[test]
    fn empty_proto_chain_stays_generic() {
        let pieces = load_function();
        let m = ObjectModel::new()
            .with_shape(vid(1), sid(42))
            .with_own_props(vid(1), vec![PropertyKey::Static(7)])
            .with_proto_chain(vid(1), vec![]);
        let report = run(&pieces, &m, &key_map(), &slot_offsets(), 8);
        assert_eq!(report.stats.generic, 1);
        assert!(report.property_ops.is_empty());
        assert_eq!(report.rejected[0].reason, T2RejectReason::NoProtoChain);
    }

    #[test]
    fn dynamic_key_stays_generic() {
        let pieces = load_function();
        let keys = BTreeMap::from([(vid(2), PropertyKey::Dynamic)]);
        let report = run(&pieces, &model(), &keys, &slot_offsets(), 8);
        assert_eq!(report.stats.specialized, 0);
        assert_eq!(report.stats.guarded, 0);
        assert_eq!(report.stats.generic, 1);
        assert!(report.property_ops.is_empty());
        assert_eq!(
            report.rejected[0].reason,
            T2RejectReason::DynamicKey,
            "a dynamic key cannot pin a stable descriptor"
        );
    }

    /// A getter at the key: the model does not list it among the own data
    /// properties, so there is no recipe to author at all.
    #[test]
    fn getter_key_is_not_an_own_data_property() {
        let pieces = load_function();
        let m = ObjectModel::new()
            .with_shape(vid(1), sid(42))
            .with_own_props(vid(1), vec![])
            .with_proto_chain(vid(1), vec![sid(42), sid(0)]);
        let report = run(&pieces, &m, &key_map(), &slot_offsets(), 8);
        assert_eq!(report.stats.generic, 1);
        assert!(report.property_ops.is_empty());
        assert_eq!(report.rejected[0].reason, T2RejectReason::KeyNotOwn);
    }

    /// An unknown call between the allocation and the access: the region's
    /// facts are not valid at the site, so the site is guarded, never
    /// specialized, and no fact reference is attached.
    #[test]
    fn observable_region_demotes_to_guarded() {
        let mut pieces = load_function();
        // `unknown()` sits between the Alloc and the GetProp.
        pieces.insts.insert(iid(5), PcOp::Other);
        pieces.inst_block.insert(iid(5), BlockId(0));
        pieces.value_inst.insert(vid(5), iid(5));
        pieces.cfg.block_mut(BlockId(0)).instructions = vec![iid(0), iid(5), iid(1), iid(2), iid(3)];
        let mut effects = generic_load_effects(&pieces.insts);
        let mut call = EffectSummary::pure();
        call.may_call_user_code = true;
        call.may_reenter = true;
        call.reads = crate::ir::pcssa::effects::LocationSet::top();
        call.writes = crate::ir::pcssa::effects::LocationSet::top();
        effects.insert(iid(5), call);

        let fact_ids: HashMap<Fact, FactId> = HashMap::new();
        let f = T2Function {
            cfg: &pieces.cfg,
            insts: &pieces.insts,
            inst_block: &pieces.inst_block,
            value_inst: &pieces.value_inst,
            effects: &effects,
            model: &model(),
            key_map: &key_map(),
            slot_offsets: &slot_offsets(),
            fact_ids: &fact_ids,
            deopt_base: 1000,
            max_recipes: 8,
        };
        let mut v = IndependentVerifier::new();
        let report = run_t2_pass(&f, &mut v);
        assert_eq!(report.stats.specialized, 0);
        assert_eq!(report.stats.guarded, 1);
        let t = &report.applied[0];
        assert!(t.facts().is_empty());
        assert!(t.recipe().missing_guards().is_empty());
    }

    /// The definition does not dominate the site: malformed IR, so nothing
    /// about the receiver may be assumed — the site stays generic.
    #[test]
    fn non_dominating_definition_stays_generic() {
        let mut pieces = load_function();
        // Two blocks: the Alloc lives in b1, the GetProp in b0, and b0 does
        // not dominate b1's predecessor path back to b0.
        let b1 = pieces.cfg.add_block();
        pieces.cfg.block_mut(BlockId(0)).instructions = vec![iid(1), iid(2), iid(3)];
        pieces.cfg.block_mut(b1).instructions = vec![iid(0)];
        pieces.inst_block.insert(iid(0), b1);
        pieces
            .cfg
            .add_edge(BlockId(0), b1, EdgeKind::Normal, EdgeOrigin::BlockExit)
            .expect("edge");
        let report = run(&pieces, &model(), &key_map(), &slot_offsets(), 8);
        assert_eq!(report.stats.generic, 1);
        assert!(report.property_ops.is_empty());
        assert_eq!(report.rejected[0].reason, T2RejectReason::NotDominated);
    }

    /// The code-size budget binds deterministically in instruction order.
    #[test]
    fn budget_exhaustion_is_deterministic() {
        let mut pieces = load_function();
        // A second load site on the same receiver.
        pieces.insts.insert(iid(6), PcOp::GetProp { obj: vid(1), key: vid(2) });
        pieces.inst_block.insert(iid(6), BlockId(0));
        pieces.value_inst.insert(vid(7), iid(6));
        pieces.cfg.block_mut(BlockId(0)).instructions = vec![iid(0), iid(1), iid(6), iid(2), iid(3)];
        let report = run(&pieces, &model(), &key_map(), &slot_offsets(), 1);
        assert_eq!(report.stats.sites, 2);
        assert_eq!(report.applied.len(), 1);
        assert_eq!(report.applied[0].inst(), iid(1));
        assert_eq!(report.stats.budget_exhausted, 1);
        assert_eq!(report.rejected[0].inst, iid(6));
        assert_eq!(report.rejected[0].reason, T2RejectReason::BudgetExceeded);
    }

    /// A store whose generic effects claim no write is a malformed input: the
    /// refinement checker would refuse to let the rewrite *add* a write.
    #[test]
    fn store_without_generic_write_stays_generic() {
        let mut pieces = load_function();
        pieces.insts.insert(
            iid(1),
            PcOp::SetProp { obj: vid(1), key: vid(2), val: vid(8) },
        );
        let mut effects = generic_load_effects(&pieces.insts);
        let mut e = EffectSummary::pure();
        e.may_throw = true;
        e.may_call_user_code = true;
        e.reads.insert(Location::AllFields(vid(1)));
        effects.insert(iid(1), e); // no writes recorded
        let fact_ids: HashMap<Fact, FactId> = HashMap::new();
        let f = T2Function {
            cfg: &pieces.cfg,
            insts: &pieces.insts,
            inst_block: &pieces.inst_block,
            value_inst: &pieces.value_inst,
            effects: &effects,
            model: &model(),
            key_map: &key_map(),
            slot_offsets: &slot_offsets(),
            fact_ids: &fact_ids,
            deopt_base: 1000,
            max_recipes: 8,
        };
        let mut v = IndependentVerifier::new();
        let report = run_t2_pass(&f, &mut v);
        assert_eq!(report.stats.generic, 1);
        assert_eq!(report.rejected[0].reason, T2RejectReason::ApplyFailed);
    }

    /// A well-formed store specializes and refines to a field read+write.
    #[test]
    fn store_specializes_to_field_write() {
        let mut pieces = load_function();
        pieces.insts.insert(
            iid(1),
            PcOp::SetProp { obj: vid(1), key: vid(2), val: vid(8) },
        );
        let report = run(&pieces, &model(), &key_map(), &slot_offsets(), 8);
        assert_eq!(report.stats.specialized, 1);
        let t = &report.applied[0];
        assert_eq!(t.kind(), T2SiteKind::Store);
        let after = &report.effects_after[&iid(1)];
        assert!(after.reads.contains(&Location::Field(vid(1), 7)));
        assert!(after.writes.contains(&Location::Field(vid(1), 7)));
        assert!(!after.may_throw && !after.may_call_user_code);
    }

    /// A receiver with no defining instruction (a parameter) can still be
    /// guarded — the guards do not depend on the definition — but never
    /// specialized.
    #[test]
    fn parameter_receiver_is_guarded_not_specialized() {
        let mut pieces = load_function();
        pieces.value_inst.remove(&vid(1));
        let report = run(&pieces, &model(), &key_map(), &slot_offsets(), 8);
        assert_eq!(report.stats.specialized, 0);
        assert_eq!(report.stats.guarded, 1);
        assert!(report.applied[0].facts().is_empty());
    }

    /// Every site is accounted for exactly once.
    #[test]
    fn report_covers_every_site() {
        let pieces = load_function();
        let sites = {
            let effects = generic_load_effects(&pieces.insts);
            let fact_ids: HashMap<Fact, FactId> = HashMap::new();
            let f = T2Function {
                cfg: &pieces.cfg,
                insts: &pieces.insts,
                inst_block: &pieces.inst_block,
                value_inst: &pieces.value_inst,
                effects: &effects,
                model: &model(),
                key_map: &key_map(),
                slot_offsets: &slot_offsets(),
                fact_ids: &fact_ids,
                deopt_base: 1000,
                max_recipes: 8,
            };
            discover_t2_sites(&f)
        };
        let report = run(&pieces, &model(), &key_map(), &slot_offsets(), 8);
        assert!(report.covers_every_site(&sites));
        // A fabricated extra site must break coverage.
        let mut padded = sites.clone();
        padded.push(T2Site {
            inst: iid(99),
            kind: T2SiteKind::Load,
            receiver: vid(1),
            key: vid(2),
            value: None,
        });
        assert!(!report.covers_every_site(&padded));
    }
}