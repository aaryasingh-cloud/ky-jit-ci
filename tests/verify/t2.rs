//! Independent T2 property replay — BASELINE Phase 7.2 (FINAL.md §7 T2),
//! finding F3.
//!
//! The pass (`opt::t2_property`) is the *producer*: it proposes direct-offset
//! property rewrites. This file is the independent checker. It re-derives
//! every input the pass consumed — sites, facts, dominance, region
//! cleanliness, the expected three-way class — from the same raw IR pieces,
//! and then disposes of the pass's report:
//!
//! * **Witness cases** prove a proven rewrite survives the replay: the recipe
//!   carries the full C2 guard set, the projected PC-SSA recipe passes
//!   `verify::property_guards`, the fact references name facts the producer
//!   actually established, and the effect refinement only ever *removes*
//!   effects.
//! * **Adversarial cases** prove the things finding F3 is about: a getter is
//!   never optimized away, an observable region never claims a fact, a
//!   tampered recipe (direct-offset terminal without the full guard set) is
//!   rejected by the shared verifier, and a runtime that cannot deliver an
//!   invalidation trigger fails closed.
//!
//! Nothing here calls the pass's internal helpers: only its public entry
//! points, the shared C2 vocabulary, and the independent verifiers.

use jx_ir::ic::guard_recipes::{
    admit, pcssa_recipe_guard_kinds, pcssa_recipe_missing_guards, GuardTerminal, PropertyGuard,
    PropertyGuardKind, PropertyGuardRecipe, REQUIRED_PCSSA_DIRECT_GUARDS,
};
use jx_ir::ir::facts::grammar::{Fact, FactId, ShapeIntegrity};
use jx_ir::ir::facts::validity::DominatorTree;
use jx_ir::ir::guards::{
    InvalidationKey, InvalidationRegistry, InvalidationTrigger, proto_chain_hash,
};
use jx_ir::ir::pcssa::cfg::Cfg;
use jx_ir::ir::pcssa::effects::{EffectSummary, Location, PropertyKey};
use jx_ir::ir::pcssa::facts_producer::{FactProducer, ObjectModel};
use jx_ir::ir::pcssa::ids::{BlockId, InstId, ValueId};
use jx_ir::ir::pcssa::ops::{Guard, PcOp, PcPropertyOp};
use jx_ir::ir::pcssa::transform::IndependentVerifier;
use jx_ir::ir::pcssa::value::ValueDefinition;
use jx_ir::opt::t2_property::{
    run_t2_pass, T2Class, T2Function, T2PassReport, T2RejectReason, T2Site, T2SiteKind,
    T2Transform,
};
use jx_ir::verify::property_guards::{
    full_registry, verify_ic_recipe, verify_property_ops, verify_recipe, PropertyGuardError,
};
use jx_ir::verify::PcssaFunction;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

fn vid(n: u32) -> ValueId {
    ValueId(n)
}
fn iid(n: u32) -> InstId {
    InstId(n)
}
fn sid(n: u16) -> jx_ir::ssa::ShapeId {
    jx_ir::ssa::ShapeId(n)
}

/// The shape-registry knowledge the pass consumes: one ordinary object
/// (`vid(1)`) of shape 42 with one own data property at static key 7 (slot
/// offset 16) and prototype chain `[42, 0]`, plus the same registry knowledge
/// for the parameter receiver (`vid(15)`) — which has no *defining*
/// instruction, so it can be guarded but never specialized.
fn model() -> ObjectModel {
    ObjectModel::new()
        .with_shape(vid(1), sid(42))
        .with_own_props(vid(1), vec![PropertyKey::Static(7)])
        .with_proto_chain(vid(1), vec![sid(42), sid(0)])
        .with_shape(vid(15), sid(42))
        .with_own_props(vid(15), vec![PropertyKey::Static(7)])
        .with_proto_chain(vid(15), vec![sid(42), sid(0)])
}

/// The caller's static-key resolution.
fn key_map() -> BTreeMap<ValueId, PropertyKey> {
    BTreeMap::from([
        (vid(2), PropertyKey::Static(7)),
        (vid(13), PropertyKey::Dynamic),
        (vid(14), PropertyKey::Static(9)),
    ])
}

fn slot_offsets() -> HashMap<(ValueId, PropertyKey), usize> {
    HashMap::from([
        ((vid(1), PropertyKey::Static(7)), 16),
        ((vid(15), PropertyKey::Static(7)), 16),
    ])
}

/// The C3 proof-package ids for the four facts the pass establishes for
/// `vid(1)`. A fact with no id cannot be serialized, so the replay checks the
/// artifact never claims one.
fn fact_ids() -> HashMap<Fact, FactId> {
    HashMap::from([
        (Fact::NonNull(vid(1)), FactId(1)),
        (Fact::ShapeFact(vid(1), sid(42)), FactId(2)),
        (
            Fact::OwnDataProperty(vid(1), PropertyKey::Static(7)),
            FactId(3),
        ),
        (Fact::PrototypeFact(vid(1), vec![sid(42), sid(0)]), FactId(4)),
    ])
}

/// One function image, in the pieces the pass consumes.
struct Pieces {
    cfg: Cfg,
    insts: HashMap<InstId, PcOp>,
    inst_block: HashMap<InstId, BlockId>,
    value_inst: HashMap<ValueId, InstId>,
    effects: HashMap<InstId, EffectSummary>,
}

/// Generic (pre-transform) effects: a property access may throw and may call
/// user code, because the receiver may be a proxy and the key may name a
/// getter. That is the effect set a specialized rewrite refines away.
fn generic_effects(insts: &HashMap<InstId, PcOp>) -> HashMap<InstId, EffectSummary> {
    let mut out = HashMap::new();
    for (&inst, op) in insts {
        let mut e = EffectSummary::pure();
        match op {
            PcOp::GetProp { obj, .. } | PcOp::SetProp { obj, .. } => {
                e.may_throw = true;
                e.may_call_user_code = true;
                e.may_reenter = true;
                e.reads.insert(Location::AllFields(*obj));
                e.writes.insert(Location::AllFields(*obj));
            }
            PcOp::Other => {
                // An unknown call: observable, so it invalidates every fact
                // established before it.
                e.may_call_user_code = true;
                e.may_reenter = true;
                e.may_throw = true;
                e.reads = jx_ir::ir::pcssa::effects::LocationSet::top();
                e.writes = jx_ir::ir::pcssa::effects::LocationSet::top();
            }
            _ => {}
        }
        out.insert(inst, e);
    }
    out
}

/// The mixed function every end-to-end test runs:
///
/// | inst | op | expected |
/// |------|----|----------|
/// | 0 | `obj = Alloc` | defines the receiver |
/// | 1 | `x = GetProp(obj, #7)` | **specialized** (full static proof) |
/// | 2 | `SetProp(obj, #7, v8)` | **specialized** (store) |
/// | 3 | `y = GetProp(obj, dyn)` | generic — dynamic key |
/// | 4 | `z = GetProp(obj, #9)` | generic — `#9` is an accessor, not own data |
/// | 5 | `w = GetProp(p, #7)` | guarded — parameter receiver, no definition |
/// | 6 | `Return(x)` | |
fn mixed_pieces() -> Pieces {
    let mut cfg = Cfg::new();
    let b0 = cfg.add_block();
    let mut insts: HashMap<InstId, PcOp> = HashMap::new();
    let mut inst_block = HashMap::new();
    let mut value_inst: HashMap<ValueId, InstId> = HashMap::new();

    insts.insert(iid(0), PcOp::Alloc { size: vid(9) });
    value_inst.insert(vid(1), iid(0));
    insts.insert(iid(1), PcOp::GetProp { obj: vid(1), key: vid(2) });
    value_inst.insert(vid(3), iid(1));
    insts.insert(
        iid(2),
        PcOp::SetProp {
            obj: vid(1),
            key: vid(2),
            val: vid(8),
        },
    );
    insts.insert(iid(3), PcOp::GetProp { obj: vid(1), key: vid(13) });
    value_inst.insert(vid(10), iid(3));
    insts.insert(iid(4), PcOp::GetProp { obj: vid(1), key: vid(14) });
    value_inst.insert(vid(11), iid(4));
    insts.insert(iid(5), PcOp::GetProp { obj: vid(15), key: vid(2) });
    value_inst.insert(vid(12), iid(5));
    insts.insert(iid(6), PcOp::Return { val: Some(vid(3)) });
    value_inst.insert(vid(4), iid(6));
    for inst in [iid(0), iid(1), iid(2), iid(3), iid(4), iid(5), iid(6)] {
        inst_block.insert(inst, b0);
    }
    cfg.block_mut(b0)
        .instructions
        .extend([iid(0), iid(1), iid(2), iid(3), iid(4), iid(5), iid(6)]);

    let effects = generic_effects(&insts);
    Pieces {
        cfg,
        insts,
        inst_block,
        value_inst,
        effects,
    }
}

/// The pass view over one function image.
#[allow(clippy::too_many_arguments)]
fn view<'a>(
    pieces: &'a Pieces,
    model: &'a ObjectModel,
    keys: &'a BTreeMap<ValueId, PropertyKey>,
    slots: &'a HashMap<(ValueId, PropertyKey), usize>,
    ids: &'a HashMap<Fact, FactId>,
    max_recipes: usize,
) -> T2Function<'a> {
    T2Function {
        cfg: &pieces.cfg,
        insts: &pieces.insts,
        inst_block: &pieces.inst_block,
        value_inst: &pieces.value_inst,
        effects: &pieces.effects,
        model,
        key_map: keys,
        slot_offsets: slots,
        fact_ids: ids,
        deopt_base: 1000,
        max_recipes,
    }
}

fn run(
    pieces: &Pieces,
    model: &ObjectModel,
    keys: &BTreeMap<ValueId, PropertyKey>,
    slots: &HashMap<(ValueId, PropertyKey), usize>,
    ids: &HashMap<Fact, FactId>,
    max_recipes: usize,
) -> T2PassReport {
    let f = view(pieces, model, keys, slots, ids, max_recipes);
    let mut verifier = IndependentVerifier::new();
    run_t2_pass(&f, &mut verifier)
}

// ---------------------------------------------------------------------------
// The independent replay
// ---------------------------------------------------------------------------

/// Re-derives everything the pass consumed, from the same raw pieces, and
/// disposes of the pass's report against it.
struct T2Replay<'a> {
    pieces: &'a Pieces,
    model: &'a ObjectModel,
    keys: &'a BTreeMap<ValueId, PropertyKey>,
    slots: &'a HashMap<(ValueId, PropertyKey), usize>,
    ids: &'a HashMap<Fact, FactId>,
}

/// Position of `inst` in `insts`, or 0 when absent (a malformed image; the
/// replay then treats the whole block as scanned, which is conservative).
fn pos(insts: &[InstId], inst: InstId) -> usize {
    insts.iter().position(|&i| i == inst).unwrap_or(0)
}

impl T2Replay<'_> {
    /// Sites, re-derived by walking the CFG block by block.
    fn sites(&self) -> Vec<T2Site> {
        let mut out = Vec::new();
        for raw in 0..self.pieces.cfg.block_count() {
            let block = BlockId(raw);
            for &inst in &self.pieces.cfg.block(block).instructions {
                match self.pieces.insts.get(&inst) {
                    Some(PcOp::GetProp { obj, key }) => out.push(T2Site {
                        inst,
                        kind: T2SiteKind::Load,
                        receiver: *obj,
                        key: *key,
                        value: None,
                    }),
                    Some(PcOp::SetProp { obj, key, val }) => out.push(T2Site {
                        inst,
                        kind: T2SiteKind::Store,
                        receiver: *obj,
                        key: *key,
                        value: Some(*val),
                    }),
                    _ => {}
                }
            }
        }
        out.sort_by_key(|s| s.inst.0);
        out
    }

    /// The producer's fact set, re-derived by running the fact producer over a
    /// locally built read-only view.
    fn facts(&self) -> HashSet<Fact> {
        let mut f = PcssaFunction::new(BlockId(0));
        for raw in 0..self.pieces.cfg.block_count() {
            let block = BlockId(raw);
            f.blocks
                .insert(block, self.pieces.cfg.block(block).instructions.clone());
        }
        for (&inst, op) in &self.pieces.insts {
            f.insts.insert(inst, op.clone());
        }
        for (&value, &inst) in &self.pieces.value_inst {
            f.value_defs.insert(value, ValueDefinition::Instruction(inst));
        }
        FactProducer::new(&f, self.model.clone())
            .produce()
            .into_iter()
            .map(|p| p.fact)
            .collect()
    }

    /// Every block that can reach `target`, including `target`.
    fn reaching(&self, target: BlockId) -> BTreeSet<BlockId> {
        let mut seen = BTreeSet::new();
        seen.insert(target);
        let mut work = vec![target];
        while let Some(block) = work.pop() {
            for edge_id in self.pieces.cfg.predecessors(block) {
                if let Some(edge) = self.pieces.cfg.edge(edge_id) {
                    if seen.insert(edge.source) {
                        work.push(edge.source);
                    }
                }
            }
        }
        seen
    }

    /// The region scan, re-derived: no observable effect may run between the
    /// receiver's definition and the site.
    ///
    /// `carried` is the effect map the replay carries forward: the input map
    /// with every already-disposed rewrite's summary refined by the same rule
    /// the pass applies (effects only ever removed). The replay reproduces
    /// the pass's map exactly — same rule, same instruction order — so the
    /// expectation it derives is the pass's, arrived at independently.
    fn region_clean(
        &self,
        site: &T2Site,
        carried: &HashMap<InstId, EffectSummary>,
    ) -> bool {
        let dom = DominatorTree::from_cfg(&self.pieces.cfg);
        let Some(&def_inst) = self.pieces.value_inst.get(&site.receiver) else {
            return false;
        };
        let Some(&def_block) = self.pieces.inst_block.get(&def_inst) else {
            return false;
        };
        let Some(&site_block) = self.pieces.inst_block.get(&site.inst) else {
            return false;
        };
        if !dom.dominates(def_block, site_block) {
            return false;
        }
        for block in self.reaching(site_block) {
            if !dom.dominates(def_block, block) {
                continue;
            }
            let insts = &self.pieces.cfg.block(block).instructions;
            let from = if block == def_block {
                pos(insts, def_inst) + 1
            } else {
                0
            };
            let to = if block == site_block {
                pos(insts, site.inst)
            } else {
                insts.len()
            };
            for &inst in insts.get(from..to.max(from)).unwrap_or(&[]) {
                match carried.get(&inst) {
                    Some(e) if e.is_observable() => return false,
                    Some(_) => {}
                    // No recorded effect is not evidence of no effect.
                    None => return false,
                }
            }
        }
        true
    }

    /// The expected outcome for one site: `Ok(class)` when the pass may emit a
    /// recipe, `Err(reason)` when the site must stay generic.
    ///
    /// `carried` is the effect map carried forward by the replay, exactly as
    /// the pass carries it (see [`T2Replay::region_clean`]).
    fn expected(
        &self,
        site: &T2Site,
        carried: &HashMap<InstId, EffectSummary>,
    ) -> Result<T2Class, T2RejectReason> {
        let Some(PropertyKey::Static(_)) = self.keys.get(&site.key) else {
            return Err(T2RejectReason::DynamicKey);
        };
        let key = *self.keys.get(&site.key).expect("checked above");
        // The integrity gate, re-derived independently: a store to a frozen
        // receiver is not a store the spec performs, so the site must stay
        // generic with this exact reason (audit-parity REPORT §2.4, F3).
        // Sealed and merely non-extensible receivers still accept own-data
        // stores, so only the frozen state declines here.
        if site.kind == T2SiteKind::Store
            && !self.model.integrity_of(&site.receiver).allows_own_store()
        {
            return Err(T2RejectReason::FrozenReceiver);
        }
        let Some(&shape) = self.model.shapes.get(&site.receiver) else {
            return Err(T2RejectReason::NoRegisteredShape);
        };
        let Some(chain) = self.model.proto_chains.get(&site.receiver) else {
            return Err(T2RejectReason::NoProtoChain);
        };
        if chain.is_empty() {
            return Err(T2RejectReason::NoProtoChain);
        }
        let own = self.model.own_props.get(&site.receiver);
        if !own.is_some_and(|keys| keys.contains(&key)) {
            return Err(T2RejectReason::KeyNotOwn);
        }
        if self.slots.get(&(site.receiver, key)).is_none() {
            return Err(T2RejectReason::NoSlotOffset);
        }
        // The admission floor holds, so a recipe exists. Now the static proof.
        let recipe = match site.kind {
            T2SiteKind::Load => {
                PropertyGuardRecipe::property_load(site.receiver, shape, chain.clone(), key, 16, 0)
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
                    16,
                    value,
                    0,
                )
            }
        };
        let Some(&def_inst) = self.pieces.value_inst.get(&site.receiver) else {
            return Ok(T2Class::Guarded); // no definition ⇒ no static proof
        };
        let Some(&def_block) = self.pieces.inst_block.get(&def_inst) else {
            return Ok(T2Class::Guarded);
        };
        let Some(&site_block) = self.pieces.inst_block.get(&site.inst) else {
            return Err(T2RejectReason::NoCandidate);
        };
        let dom = DominatorTree::from_cfg(&self.pieces.cfg);
        if !dom.dominates(def_block, site_block) {
            // Malformed IR: nothing about the receiver may be assumed.
            return Err(T2RejectReason::NotDominated);
        }
        if !self.region_clean(site, carried) {
            return Ok(T2Class::Guarded);
        }
        if !admit(&recipe, &self.facts()).is_admitted() {
            return Ok(T2Class::Guarded);
        }
        Ok(T2Class::Specialized)
    }

    /// Dispose of one applied rewrite.
    ///
    /// Every check re-derives its expectation from the raw inputs: the recipe
    /// must be the canonical C2 recipe for *this* receiver, shape, chain, key
    /// and slot; the projected PC-SSA recipe must pass the independent
    /// property-guard verifier; a specialized rewrite may only reference facts
    /// the producer established and only ids the artifact can name; and the
    /// effect refinement may only remove effects, never add one.
    fn check_transform(&self, t: &T2Transform, report: &T2PassReport) -> Result<(), String> {
        let inst = t.inst();
        let receiver = t.receiver();
        let key = t.key();
        let shape = *self
            .model
            .shapes
            .get(&receiver)
            .ok_or_else(|| format!("{inst:?}: receiver has no registered shape"))?;
        let want_chain = self
            .model
            .proto_chains
            .get(&receiver)
            .cloned()
            .ok_or_else(|| format!("{inst:?}: receiver has no registered prototype chain"))?;
        let offset = *self
            .slots
            .get(&(receiver, key))
            .ok_or_else(|| format!("{inst:?}: no registered slot for the accessed key"))?;

        // ---- the recipe is the canonical C2 recipe for this site ----------
        let r = t.recipe();
        let kinds: Vec<PropertyGuardKind> = r.guards.iter().map(|g| g.kind()).collect();
        let want_kinds = [
            PropertyGuardKind::NonNull,
            PropertyGuardKind::ExactShape,
            PropertyGuardKind::PrototypeDeps,
            PropertyGuardKind::OwnDataProperty,
            PropertyGuardKind::StableDescriptor,
            PropertyGuardKind::NoUnknownCall,
        ];
        if kinds != want_kinds {
            return Err(format!("{inst:?}: guard set {kinds:?} is not the canonical C2 set"));
        }
        if r.guards[0].receiver() != Some(receiver) || r.guards[1].receiver() != Some(receiver) {
            return Err(format!("{inst:?}: cheap guards name another receiver"));
        }
        // The shape guard names the registered shape: a recipe for any other
        // shape would describe a slot layout this object does not have.
        if !matches!(
            r.guards[1],
            PropertyGuard::ExactShape { shape: s, .. } if s == shape
        ) {
            return Err(format!("{inst:?}: shape guard names another shape"));
        }
        if !matches!(
            r.guards[2],
            PropertyGuard::PrototypeDeps { chain_hash, ref chain, .. }
                if chain_hash == proto_chain_hash(&want_chain) && *chain == want_chain
        ) {
            return Err(format!(
                "{inst:?}: prototype dependency does not match the registered chain"
            ));
        }
        if r.guards[3].descriptor_key() != Some(match key {
            PropertyKey::Static(k) => k,
            PropertyKey::Dynamic => return Err(format!("{inst:?}: dynamic key reached a recipe")),
        }) {
            return Err(format!("{inst:?}: own-property guard names another key"));
        }
        let want_terminal = match t.kind() {
            T2SiteKind::Load => GuardTerminal::DirectOffsetLoad {
                base: receiver,
                offset,
            },
            T2SiteKind::Store => {
                let Some(value) = self
                    .sites()
                    .into_iter()
                    .find(|s| s.inst == inst)
                    .and_then(|s| s.value)
                else {
                    return Err(format!("{inst:?}: store site lost its value operand"));
                };
                GuardTerminal::DirectOffsetStore {
                    base: receiver,
                    offset,
                    value,
                }
            }
        };
        if r.terminal != want_terminal {
            return Err(format!("{inst:?}: terminal is not the registered direct offset"));
        }
        if r.deopt_continuation != 1000 + inst.0 as u64 {
            return Err(format!("{inst:?}: deopt continuation is not base + inst"));
        }
        if !r.terminal_is_sound() || !r.missing_guards().is_empty() {
            return Err(format!("{inst:?}: recipe is not terminal-sound"));
        }

        // ---- the independent verifiers dispose ---------------------------
        verify_ic_recipe(inst, r, &full_registry())
            .map_err(|e| format!("{inst:?}: IC recipe rejected: {e}"))?;
        let pc = t
            .to_pc_property_op()
            .ok_or_else(|| format!("{inst:?}: no PC-SSA fast path for a direct-offset terminal"))?;
        verify_recipe(inst, pc.recipe(), &full_registry())
            .map_err(|e| format!("{inst:?}: PC-SSA recipe rejected: {e}"))?;
        if !pcssa_recipe_missing_guards(pc.recipe()).is_empty() {
            return Err(format!("{inst:?}: PC-SSA recipe is missing required guards"));
        }
        let mut have: Vec<PropertyGuardKind> = pcssa_recipe_guard_kinds(pc.recipe());
        have.sort();
        let mut want: Vec<PropertyGuardKind> = REQUIRED_PCSSA_DIRECT_GUARDS.to_vec();
        want.sort();
        if have != want {
            return Err(format!("{inst:?}: PC-SSA guard set {have:?} is incomplete"));
        }
        // The reentry guard is what rules out a getter/setter/proxy running
        // between the guards and the terminal (finding F3).
        if !pc.recipe().guards.contains(&Guard::GuardNoReentry) {
            return Err(format!("{inst:?}: PC-SSA recipe dropped GuardNoReentry"));
        }
        if report.property_ops.get(&inst) != Some(&pc) {
            return Err(format!("{inst:?}: report's property op differs from the recipe's"));
        }

        // ---- facts and proof-package references --------------------------
        let produced = self.facts();
        match t.class() {
            T2Class::Specialized => {
                for fact in t.facts() {
                    if !produced.contains(fact) {
                        return Err(format!(
                            "{inst:?}: claims {fact:?}, which the producer did not establish"
                        ));
                    }
                    let Some(id) = self.ids.get(fact) else {
                        return Err(format!("{inst:?}: {fact:?} has no FactId to serialize"));
                    };
                    if !report.fact_refs.get(&inst).is_some_and(|r| r.contains(id)) {
                        return Err(format!("{inst:?}: FactId({}) is not referenced", id.0));
                    }
                }
                let refs = report
                    .fact_refs
                    .get(&inst)
                    .ok_or_else(|| format!("{inst:?}: specialized rewrite carries no fact refs"))?;
                let want: Vec<FactId> = {
                    let mut v: Vec<FactId> = t
                        .facts()
                        .iter()
                        .filter_map(|f| self.ids.get(f).copied())
                        .collect();
                    v.sort_by_key(|id| id.0);
                    v.dedup();
                    v
                };
                if *refs != want {
                    return Err(format!("{inst:?}: fact refs {refs:?} != {want:?}"));
                }
            }
            T2Class::Guarded => {
                if !t.facts().is_empty() {
                    return Err(format!("{inst:?}: guarded rewrite claims facts"));
                }
                if report.fact_refs.contains_key(&inst) {
                    return Err(format!("{inst:?}: guarded rewrite references facts"));
                }
            }
            T2Class::Generic => {}
        }

        // ---- effect refinement only removes effects ----------------------
        let before = self
            .pieces
            .effects
            .get(&inst)
            .ok_or_else(|| format!("{inst:?}: no generic effect summary"))?;
        let after = report
            .effects_after
            .get(&inst)
            .ok_or_else(|| format!("{inst:?}: no refined effect summary"))?;
        let field = Location::Field(receiver, match key {
            PropertyKey::Static(k) => k,
            PropertyKey::Dynamic => u32::MAX,
        });
        if after.may_throw || after.may_call_user_code || after.may_reenter || after.may_suspend {
            return Err(format!("{inst:?}: refinement kept an observable effect"));
        }
        if after.may_allocate || after.may_safepoint || after.may_access_shared_memory {
            return Err(format!("{inst:?}: refinement kept a runtime effect"));
        }
        if before.may_call_user_code && !after.may_call_user_code {
            // The getter/proxy path is gone — which is only licensed because
            // the guard set above rules it out.
        }
        let want_reads = {
            let mut s = jx_ir::ir::pcssa::effects::LocationSet::pure();
            s.insert(field);
            s
        };
        if after.reads != want_reads {
            return Err(format!("{inst:?}: refined reads are not the single field"));
        }
        match t.kind() {
            T2SiteKind::Load => {
                if !after.writes.is_empty() {
                    return Err(format!("{inst:?}: a load refinement writes"));
                }
            }
            T2SiteKind::Store => {
                let mut want = jx_ir::ir::pcssa::effects::LocationSet::pure();
                want.insert(field);
                if after.writes != want {
                    return Err(format!("{inst:?}: refined writes are not the single field"));
                }
            }
        }
        Ok(())
    }

    /// Dispose of a whole pass report: total coverage, the expected class at
    /// every site, and the per-transform checks above.
    fn check(&self, report: &T2PassReport) -> Result<(), String> {
        let sites = self.sites();
        // ---- total coverage, no double handling --------------------------
        let mut seen: BTreeSet<InstId> = BTreeSet::new();
        for t in &report.applied {
            if !seen.insert(t.inst()) {
                return Err(format!("{:?} was applied twice", t.inst()));
            }
        }
        for r in &report.rejected {
            if !seen.insert(r.inst) {
                return Err(format!("{:?} was handled twice", r.inst));
            }
        }
        if seen.len() != sites.len() || !sites.iter().all(|s| seen.contains(&s.inst)) {
            return Err("the pass did not account for every discovered site".to_string());
        }
        // ---- the expected class at every site ----------------------------
        // The replay carries the effect map forward exactly as the pass does:
        // the input map, with each accepted rewrite's entry refined by the
        // same rule. Walking the sites in instruction order reproduces the
        // map the pass's region checks read.
        let mut carried = self.pieces.effects.clone();
        let mut specialized = 0u32;
        let mut guarded = 0u32;
        let mut generic = 0u32;
        for site in &sites {
            match self.expected(site, &carried) {
                Ok(T2Class::Specialized) => {
                    let Some(t) = report.transform_for(site.inst) else {
                        return Err(format!("{:?}: expected specialized", site.inst));
                    };
                    if t.class() != T2Class::Specialized {
                        return Err(format!("{:?}: expected specialized", site.inst));
                    }
                    specialized += 1;
                    self.check_transform(t, report)?;
                    if let Some(after) = report.effects_after.get(&site.inst) {
                        carried.insert(site.inst, after.clone());
                    }
                }
                Ok(T2Class::Guarded) => {
                    let Some(t) = report.transform_for(site.inst) else {
                        return Err(format!("{:?}: expected guarded", site.inst));
                    };
                    if t.class() != T2Class::Guarded {
                        return Err(format!("{:?}: expected guarded", site.inst));
                    }
                    guarded += 1;
                    self.check_transform(t, report)?;
                    if let Some(after) = report.effects_after.get(&site.inst) {
                        carried.insert(site.inst, after.clone());
                    }
                }
                Ok(T2Class::Generic) => return Err("generic is not an expected class".into()),
                Err(reason) => {
                    let Some(r) = report.rejected.iter().find(|r| r.inst == site.inst) else {
                        return Err(format!("{:?}: expected generic ({reason:?})", site.inst));
                    };
                    if r.reason != reason {
                        return Err(format!(
                            "{:?}: rejected as {:?}, the replay expects {reason:?}",
                            site.inst, r.reason
                        ));
                    }
                    generic += 1;
                }
            }
        }
        if report.stats.specialized != specialized
            || report.stats.guarded != guarded
            || report.stats.generic != generic
            || report.stats.sites != sites.len() as u32
        {
            return Err(format!(
                "counts disagree: report {:?} vs replay ({specialized},{guarded},{generic})",
                report.stats
            ));
        }
        // ---- the property ops the backend lowers all verify ---------------
        let ops: Vec<PcPropertyOp> = report.property_ops.values().cloned().collect();
        verify_property_ops(&ops, &full_registry())
            .map_err(|e| format!("a property op the pass emitted was rejected: {e}"))?;
        if ops.len() != report.applied.len() {
            return Err("not every applied rewrite emitted a property op".to_string());
        }
        // ---- an artifact may only reference facts it can name -------------
        if !report.unresolved_facts.is_empty() {
            return Err(format!(
                "the artifact claims facts with no FactId: {:?}",
                report.unresolved_facts
            ));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Witness cases: a proven rewrite survives the independent replay
// ---------------------------------------------------------------------------

#[test]
fn mixed_function_survives_the_replay() {
    let pieces = mixed_pieces();
    let report = run(
        &pieces,
        &model(),
        &key_map(),
        &slot_offsets(),
        &fact_ids(),
        16,
    );
    let replay = T2Replay {
        pieces: &pieces,
        model: &model(),
        keys: &key_map(),
        slots: &slot_offsets(),
        ids: &fact_ids(),
    };
    replay.check(&report).expect("the replay disposes");

    // The measured three-way split, so the admission gates have a number.
    assert_eq!(report.stats.sites, 5);
    assert_eq!(report.stats.specialized, 2);
    assert_eq!(report.stats.guarded, 1);
    assert_eq!(report.stats.generic, 2);
    assert_eq!(report.stats.fact_refs, 8, "two sites × four facts");
    assert_eq!(report.facts_used.len(), 4);
    // The specialized sites are the load and the store on the allocated
    // receiver; the guarded one is the parameter receiver.
    assert_eq!(report.applied[0].inst(), iid(1));
    assert_eq!(report.applied[0].class(), T2Class::Specialized);
    assert_eq!(report.applied[1].inst(), iid(2));
    assert_eq!(report.applied[1].class(), T2Class::Specialized);
    assert_eq!(report.applied[2].inst(), iid(5));
    assert_eq!(report.applied[2].class(), T2Class::Guarded);
    // The deopt continuations are base + inst (C4).
    assert_eq!(report.applied[0].recipe().deopt_continuation, 1001);
    assert_eq!(report.applied[1].recipe().deopt_continuation, 1002);
}

#[test]
fn a_guarded_recipe_stands_on_its_guards_alone() {
    let pieces = mixed_pieces();
    let report = run(
        &pieces,
        &model(),
        &key_map(),
        &slot_offsets(),
        &fact_ids(),
        16,
    );
    let replay = T2Replay {
        pieces: &pieces,
        model: &model(),
        keys: &key_map(),
        slots: &slot_offsets(),
        ids: &fact_ids(),
    };
    replay.check(&report).expect("the replay disposes");

    let t = report.transform_for(iid(5)).expect("the parameter site");
    assert_eq!(t.class(), T2Class::Guarded);
    // No proof is claimed, but the access is still protected by the full C2
    // guard set — that is what makes a guarded rewrite sound.
    assert!(t.facts().is_empty());
    assert!(t.recipe().missing_guards().is_empty());
    assert!(t.recipe().terminal_is_sound());
    let pc = t.to_pc_property_op().expect("direct-offset terminal");
    assert!(pc
        .recipe()
        .guards
        .contains(&Guard::GuardNoReentry));
    // The store's value operand survives into the terminal.
    let store = report.transform_for(iid(2)).expect("the store site");
    assert_eq!(store.kind(), T2SiteKind::Store);
    assert!(matches!(
        store.recipe().terminal,
        GuardTerminal::DirectOffsetStore { value, .. } if value == vid(8)
    ));
}

#[test]
fn the_pass_is_deterministic() {
    let pieces = mixed_pieces();
    let a = run(&pieces, &model(), &key_map(), &slot_offsets(), &fact_ids(), 16);
    let b = run(&pieces, &model(), &key_map(), &slot_offsets(), &fact_ids(), 16);
    assert_eq!(a.stats, b.stats);
    assert_eq!(
        a.applied.iter().map(|t| t.inst()).collect::<Vec<_>>(),
        b.applied.iter().map(|t| t.inst()).collect::<Vec<_>>()
    );
    assert_eq!(a.property_ops, b.property_ops);
    assert_eq!(a.fact_refs, b.fact_refs);
    assert_eq!(
        a.rejected.iter().map(|r| r.inst).collect::<Vec<_>>(),
        b.rejected.iter().map(|r| r.inst).collect::<Vec<_>>()
    );
}

// ---------------------------------------------------------------------------
// Adversarial cases: the things finding F3 is about
// ---------------------------------------------------------------------------

/// A single-block function image built from an ordered instruction list.
fn single_block(
    order: &[InstId],
    insts: HashMap<InstId, PcOp>,
    value_inst: HashMap<ValueId, InstId>,
) -> Pieces {
    let mut cfg = Cfg::new();
    let b0 = cfg.add_block();
    let inst_block: HashMap<InstId, BlockId> = order.iter().map(|&i| (i, b0)).collect();
    cfg.block_mut(b0).instructions.extend_from_slice(order);
    let effects = generic_effects(&insts);
    Pieces {
        cfg,
        insts,
        inst_block,
        value_inst,
        effects,
    }
}

/// An unknown call between the receiver's definition and the property site.
///
/// The call can change the object's shape, delete the property, install a
/// getter or swap the prototype — every fact the static proof relies on. The
/// site must therefore be *guarded*, never specialized: the guards, not the
/// proof, protect the access.
#[test]
fn a_call_between_definition_and_site_demotes_to_guarded() {
    let insts: HashMap<InstId, PcOp> = HashMap::from([
        (iid(0), PcOp::Alloc { size: vid(9) }),
        (iid(1), PcOp::Other),
        (iid(2), PcOp::GetProp { obj: vid(1), key: vid(2) }),
        (iid(3), PcOp::Return { val: Some(vid(3)) }),
    ]);
    let value_inst: HashMap<ValueId, InstId> =
        HashMap::from([(vid(1), iid(0)), (vid(3), iid(2))]);
    let pieces = single_block(&[iid(0), iid(1), iid(2), iid(3)], insts, value_inst);

    let report = run(
        &pieces,
        &model(),
        &key_map(),
        &slot_offsets(),
        &fact_ids(),
        16,
    );
    let replay = T2Replay {
        pieces: &pieces,
        model: &model(),
        keys: &key_map(),
        slots: &slot_offsets(),
        ids: &fact_ids(),
    };
    replay.check(&report).expect("the replay disposes");

    let t = report.transform_for(iid(2)).expect("the site after the call");
    assert_eq!(t.class(), T2Class::Guarded);
    // No fact survives an intervening call, so none is claimed.
    assert!(t.facts().is_empty());
    assert!(!report.fact_refs.contains_key(&iid(2)));
    // But the access is still protected by the full C2 guard set — that is
    // what makes a guarded rewrite sound rather than a guess.
    assert!(t.recipe().missing_guards().is_empty());
    assert!(t.recipe().terminal_is_sound());
    let pc = t.to_pc_property_op().expect("direct-offset terminal");
    verify_recipe(iid(2), pc.recipe(), &full_registry()).expect("the guards verify");
    // The call itself keeps its own effects: the pass never silences an
    // instruction it did not rewrite.
    assert!(report.effects_after[&iid(1)].is_observable());
}

/// Finding F3, directly: a getter is never optimized away.
///
/// The receiver has full registry knowledge, the key is static, the region is
/// clean — everything a direct-offset rewrite would want. The only thing
/// missing is that the key names an accessor, not an own data property, so no
/// recipe may be authored. The site stays a generic `GetProp` and keeps the
/// effects that let the getter run.
#[test]
fn a_getter_is_never_optimized_away() {
    let insts: HashMap<InstId, PcOp> = HashMap::from([
        (iid(0), PcOp::Alloc { size: vid(9) }),
        (iid(1), PcOp::GetProp { obj: vid(1), key: vid(2) }),
        (iid(2), PcOp::GetProp { obj: vid(1), key: vid(14) }),
        (iid(3), PcOp::Return { val: Some(vid(3)) }),
    ]);
    let value_inst: HashMap<ValueId, InstId> =
        HashMap::from([(vid(1), iid(0)), (vid(3), iid(1)), (vid(11), iid(2))]);
    let pieces = single_block(&[iid(0), iid(1), iid(2), iid(3)], insts, value_inst);

    let report = run(
        &pieces,
        &model(),
        &key_map(),
        &slot_offsets(),
        &fact_ids(),
        16,
    );
    let replay = T2Replay {
        pieces: &pieces,
        model: &model(),
        keys: &key_map(),
        slots: &slot_offsets(),
        ids: &fact_ids(),
    };
    replay.check(&report).expect("the replay disposes");

    // The own-data site specializes; the accessor site does not.
    assert_eq!(report.transform_for(iid(1)).map(|t| t.class()), Some(T2Class::Specialized));
    let rejection = report
        .rejected
        .iter()
        .find(|r| r.inst == iid(2))
        .expect("the accessor site is rejected");
    assert_eq!(rejection.reason, T2RejectReason::KeyNotOwn);
    // No property op, no recipe, no fact: nothing that could delete the getter.
    assert!(!report.property_ops.contains_key(&iid(2)));
    assert!(!report.fact_refs.contains_key(&iid(2)));
    // And the generic effect summary survives untouched — the getter's call
    // to user code is still in the program's effect set.
    let after = &report.effects_after[&iid(2)];
    assert!(after.may_call_user_code, "the getter path is preserved");
    assert!(after.may_throw, "the getter may still throw");
}

/// `delete obj[k]` removes the own property, so the offset the recipe would
/// name no longer exists. The registry knowledge is what fails closed, and
/// the invalidation registry is what retracts a live specialization.
#[test]
fn a_deleted_property_leaves_no_recipe() {
    // The same function, but the property is gone from the registry: the
    // object transitioned to a shape without it.
    let deleted = ObjectModel::new()
        .with_shape(vid(1), sid(42))
        .with_own_props(vid(1), Vec::new())
        .with_proto_chain(vid(1), vec![sid(42), sid(0)]);
    let insts: HashMap<InstId, PcOp> = HashMap::from([
        (iid(0), PcOp::Alloc { size: vid(9) }),
        (iid(1), PcOp::GetProp { obj: vid(1), key: vid(2) }),
        (iid(2), PcOp::Return { val: Some(vid(3)) }),
    ]);
    let value_inst: HashMap<ValueId, InstId> = HashMap::from([(vid(1), iid(0)), (vid(3), iid(1))]);
    let pieces = single_block(&[iid(0), iid(1), iid(2)], insts, value_inst);

    let report = run(
        &pieces,
        &deleted,
        &key_map(),
        &slot_offsets(),
        &fact_ids(),
        16,
    );
    assert!(report.applied.is_empty());
    assert_eq!(report.rejected[0].reason, T2RejectReason::KeyNotOwn);
    assert_eq!(report.stats.generic, 1);
    // The generic effects survive: a delete makes the load a prototype
    // lookup that may run a getter.
    assert!(report.effects_after[&iid(1)].may_call_user_code);

    // A live specialization is retracted by the invalidation the runtime
    // delivers for the delete, and the registry must be able to deliver it.
    let registry = full_registry();
    for key in [
        InvalidationKey::Shape(sid(42)),
        InvalidationKey::Descriptor {
            shape: sid(42),
            key: 7,
        },
        InvalidationKey::PrototypeChain(sid(42)),
        InvalidationKey::NoUnknownCall,
    ] {
        assert!(registry.covers(&key), "{key:?} is not deliverable");
    }
    // A prototype swap is covered too — it is the other way the chain the
    // recipe depends on stops being the chain it checked.
    let mut proto = InvalidationRegistry::new();
    proto.register(InvalidationTrigger::ProtoMutation { shape: sid(42) });
    assert!(proto.covers(&InvalidationKey::PrototypeChain(sid(42))));
    assert!(!proto.covers(&InvalidationKey::Shape(sid(42))));
}

/// A shape transition moves the object to a shape whose slot layout the
/// recipe does not describe. The guard catches it at runtime; the invalidation
/// registry is what makes the guard's dependency retractable at all. A
/// runtime that cannot deliver the transition must fail closed.
#[test]
fn a_shape_transition_fails_closed_when_the_runtime_cannot_deliver_it() {
    let pieces = mixed_pieces();
    let report = run(
        &pieces,
        &model(),
        &key_map(),
        &slot_offsets(),
        &fact_ids(),
        16,
    );
    let t = report.transform_for(iid(1)).expect("the specialized load");

    // The full runtime admits the recipe.
    verify_ic_recipe(iid(1), t.recipe(), &full_registry()).expect("the full runtime admits it");

    // A runtime that only reports shape transitions cannot deliver the
    // prototype, descriptor or reentry invalidations this recipe depends on,
    // so the shared verifier refuses it rather than admitting an access
    // nothing would ever retract.
    let mut partial = InvalidationRegistry::new();
    partial.register(InvalidationTrigger::ShapeTransition { shape: sid(42) });
    let err = verify_ic_recipe(iid(1), t.recipe(), &partial)
        .expect_err("an under-registered runtime must fail closed");
    assert!(
        matches!(err, PropertyGuardError::UncoveredInvalidation { .. }),
        "got {err:?}"
    );
    // The same holds for the PC-SSA projection the backend lowers.
    let pc = t.to_pc_property_op().expect("direct-offset terminal");
    assert!(verify_recipe(iid(1), pc.recipe(), &partial).is_err());
}

/// A prototype mutation between the guard and the access is the F1 case: the
/// callback returns with a different world than the one the guards checked.
/// The region check refuses to claim any fact across it, and the guard set
/// carries the prototype dependency that makes the access retractable.
#[test]
fn a_prototype_mutation_between_guard_and_access_stays_guarded() {
    let insts: HashMap<InstId, PcOp> = HashMap::from([
        (iid(0), PcOp::Alloc { size: vid(9) }),
        (iid(1), PcOp::Other),
        (iid(2), PcOp::GetProp { obj: vid(1), key: vid(2) }),
        (iid(3), PcOp::Return { val: Some(vid(3)) }),
    ]);
    let value_inst: HashMap<ValueId, InstId> = HashMap::from([(vid(1), iid(0)), (vid(3), iid(2))]);
    let pieces = single_block(&[iid(0), iid(1), iid(2), iid(3)], insts, value_inst);

    let report = run(
        &pieces,
        &model(),
        &key_map(),
        &slot_offsets(),
        &fact_ids(),
        16,
    );
    let t = report.transform_for(iid(2)).expect("the site after the call");
    assert_eq!(t.class(), T2Class::Guarded);
    // The recipe still names the prototype dependency, so a mutation
    // invalidates the guarded entry instead of silently going stale.
    let keys = t.recipe().invalidation_keys();
    assert!(keys.contains(&InvalidationKey::PrototypeChain(sid(42))));
    assert!(keys.contains(&InvalidationKey::NoUnknownCall));
    assert!(full_registry().covers(&InvalidationKey::PrototypeChain(sid(42))));
}

/// A receiver the producer cannot witness — defined by an instruction that is
/// not an allocation, so no shape/own-property/prototype fact exists for it —
/// is guarded, never specialized, even though the registry describes it.
#[test]
fn an_unwitnessed_receiver_is_guarded_not_specialized() {
    // `t = GetProp(p, #7)` (p is a parameter), then `x = GetProp(t, #7)`.
    let insts: HashMap<InstId, PcOp> = HashMap::from([
        (iid(0), PcOp::GetProp { obj: vid(15), key: vid(2) }),
        (iid(1), PcOp::GetProp { obj: vid(16), key: vid(2) }),
        (iid(2), PcOp::Return { val: Some(vid(3)) }),
    ]);
    let value_inst: HashMap<ValueId, InstId> =
        HashMap::from([(vid(16), iid(0)), (vid(3), iid(1))]);
    let pieces = single_block(&[iid(0), iid(1), iid(2)], insts, value_inst);

    // Registry knowledge for the derived receiver, so a recipe can be
    // authored — but the producer establishes no fact for it.
    let m = ObjectModel::new()
        .with_shape(vid(16), sid(42))
        .with_own_props(vid(16), vec![PropertyKey::Static(7)])
        .with_proto_chain(vid(16), vec![sid(42), sid(0)]);
    let slots = HashMap::from([((vid(16), PropertyKey::Static(7)), 16)]);
    let report = run(&pieces, &m, &key_map(), &slots, &fact_ids(), 16);

    let replay = T2Replay {
        pieces: &pieces,
        model: &m,
        keys: &key_map(),
        slots: &slots,
        ids: &fact_ids(),
    };
    replay.check(&report).expect("the replay disposes");

    let t = report.transform_for(iid(1)).expect("the derived receiver site");
    assert_eq!(t.class(), T2Class::Guarded);
    assert!(t.facts().is_empty());
    assert!(!report.fact_refs.contains_key(&iid(1)));
    // The guards carry the whole weight of the access.
    assert!(t.recipe().missing_guards().is_empty());
}

/// The code-size budget is a hard admission gate: past it every site stays
/// generic, in a deterministic instruction order, and the report says so.
#[test]
fn the_budget_gate_is_deterministic_and_total() {
    let pieces = mixed_pieces();
    let a = run(&pieces, &model(), &key_map(), &slot_offsets(), &fact_ids(), 1);
    let b = run(&pieces, &model(), &key_map(), &slot_offsets(), &fact_ids(), 1);
    assert_eq!(a.stats, b.stats);
    assert_eq!(a.applied.len(), 1);
    assert_eq!(a.applied[0].inst(), iid(1));
    assert_eq!(a.stats.specialized, 1);
    assert_eq!(a.stats.budget_exhausted, 4);
    assert_eq!(a.stats.generic, 4);
    // Every budgeted-out site is accounted for, with the same reason.
    let budgeted: Vec<InstId> = a
        .rejected
        .iter()
        .filter(|r| r.reason == T2RejectReason::BudgetExceeded)
        .map(|r| r.inst)
        .collect();
    assert_eq!(budgeted, vec![iid(2), iid(3), iid(4), iid(5)]);
    let sites = T2Replay {
        pieces: &pieces,
        model: &model(),
        keys: &key_map(),
        slots: &slot_offsets(),
        ids: &fact_ids(),
    }
    .sites();
    assert!(a.covers_every_site(&sites));
}

/// A tampered recipe is rejected by the shared verifiers, and the pass never
/// emits one.
///
/// Each tamper is a way a "valid fact" could be turned into an invalid
/// rewrite (finding F3): a terminal the guards do not license, a guard
/// sequence that no longer covers the invalidation, a terminal aimed at
/// another object, and a PC-SSA projection that drops the reentry guard.
#[test]
fn a_tampered_recipe_is_rejected_by_the_shared_verifiers() {
    let pieces = mixed_pieces();
    let report = run(
        &pieces,
        &model(),
        &key_map(),
        &slot_offsets(),
        &fact_ids(),
        16,
    );
    let t = report.transform_for(iid(1)).expect("the specialized load");
    let good = t.recipe().clone();

    // 1. Drop the last guard: the terminal is no longer licensed.
    let mut dropped = good.clone();
    dropped.guards.pop();
    assert!(verify_ic_recipe(iid(1), &dropped, &full_registry()).is_err());
    assert!(!dropped.terminal_is_sound());

    // 2. Drop the shape guard: the layout the offset describes is unguarded.
    let mut no_shape = good.clone();
    no_shape.guards.remove(1);
    assert!(verify_ic_recipe(iid(1), &no_shape, &full_registry()).is_err());

    // 3. Aim the terminal at another object.
    let mut wrong_base = good.clone();
    wrong_base.terminal = match wrong_base.terminal {
        GuardTerminal::DirectOffsetLoad { offset, .. } => GuardTerminal::DirectOffsetLoad {
            base: vid(99),
            offset,
        },
        other => other,
    };
    let err = verify_ic_recipe(iid(1), &wrong_base, &full_registry())
        .expect_err("a terminal aimed elsewhere must be rejected");
    assert!(matches!(err, PropertyGuardError::MalformedRecipe { .. }), "got {err:?}");

    // 4. No guards at all, with a direct-offset terminal.
    let mut unguarded = good.clone();
    unguarded.guards.clear();
    let err = verify_ic_recipe(iid(1), &unguarded, &full_registry())
        .expect_err("an unguarded terminal must be rejected");
    assert!(matches!(err, PropertyGuardError::UnsoundTerminal { .. }), "got {err:?}");

    // 5. The PC-SSA projection must keep the reentry guard: without it a
    //    getter could run between the guards and the terminal.
    let mut pc = t.to_pc_property_op().expect("direct-offset terminal");
    if let PcPropertyOp::GetProperty { recipe, .. } = &mut pc {
        recipe
            .guards
            .retain(|g| !matches!(g, Guard::GuardNoReentry));
    }
    let err = verify_recipe(iid(1), pc.recipe(), &full_registry())
        .expect_err("a projection without the reentry guard must be rejected");
    assert!(matches!(err, PropertyGuardError::MissingGuard { .. }), "got {err:?}");

    // And nothing the pass emitted is tampered: every recipe in the report
    // is the canonical one and verifies against the full runtime.
    for op in report.property_ops.values() {
        verify_recipe(op.inst(), op.recipe(), &full_registry())
            .expect("an emitted property op verifies");
    }
    for applied in &report.applied {
        verify_ic_recipe(applied.inst(), applied.recipe(), &full_registry())
            .expect("an emitted recipe verifies");
        assert!(applied.recipe().terminal_is_sound());
        assert!(applied.recipe().missing_guards().is_empty());
    }
}
// ---------------------------------------------------------------------------
// Object integrity: frozen / sealed / non-extensible (audit-parity §2.4)
// ---------------------------------------------------------------------------

/// The audit probe, as a pass-level test:
/// `let o = Object.freeze({a:1}); o.a = 2; print(o.a);`
///
/// The VM prints `1` — the frozen store is not performed (strict: TypeError,
/// sloppy: silent failure) — and Metal printed `2` because the store was
/// specialized to a direct-offset write. The shape fact is still *true* after
/// the freeze (freezing does not change the layout), so this is finding F3
/// exactly: a valid fact that no longer licenses the rewrite.
///
/// The store site must come back rejected with `FrozenReceiver` — not
/// specialized, and not demoted to `Guarded`, because a guarded recipe still
/// emits the direct-offset store behind guards that never observe
/// writability. The load on the same frozen receiver is unaffected: reading a
/// non-writable property is legal.
#[test]
fn a_frozen_receiver_gets_no_direct_store_but_still_loads() {
    let pieces = mixed_pieces();
    let m = model().with_value_integrity(vid(1), ShapeIntegrity::FROZEN);
    let report = run(&pieces, &m, &key_map(), &slot_offsets(), &fact_ids(), 16);

    // The independent replay disposes of the whole report, including the new
    // rejection reason.
    let replay = T2Replay {
        pieces: &pieces,
        model: &m,
        keys: &key_map(),
        slots: &slot_offsets(),
        ids: &fact_ids(),
    };
    replay.check(&report).expect("the replay disposes");

    // The store (inst 2) is rejected outright: no transform, no property op.
    let rejection = report
        .rejected
        .iter()
        .find(|r| r.inst == iid(2))
        .expect("the frozen store is rejected");
    assert_eq!(rejection.reason, T2RejectReason::FrozenReceiver);
    assert_eq!(rejection.kind, T2SiteKind::Store);
    assert!(report.transform_for(iid(2)).is_none());
    assert!(!report.property_ops.contains_key(&iid(2)));
    assert!(!report.fact_refs.contains_key(&iid(2)));

    // The load (inst 1) on the very same frozen receiver still specializes:
    // a frozen object is still readable.
    let load = report.transform_for(iid(1)).expect("the load");
    assert_eq!(load.class(), T2Class::Specialized);
    assert_eq!(load.kind(), T2SiteKind::Load);

    // And the site is accounted for exactly once.
    let sites = replay.sites();
    assert!(report.covers_every_site(&sites));
    // The frozen store joins the generic sites; the parameter-receiver load
    // (inst 5) is still guarded, exactly as it is without the freeze.
    assert_eq!(report.stats.specialized, 1);
    assert_eq!(report.stats.guarded, 1);
    assert_eq!(report.stats.generic, 3);
}

/// Seal and `preventExtensions` are *not* freeze: both leave existing own
/// data properties writable, so an own-data store to a sealed or merely
/// non-extensible receiver is still spec-legal and still specializes.
/// Declining it would be a lost optimization, not a correctness win — the
/// distinction is the point of modeling three bits rather than one.
#[test]
fn sealed_and_non_extensible_receivers_still_store() {
    let pieces = mixed_pieces();
    for (name, integrity) in [
        ("sealed", ShapeIntegrity::SEALED),
        ("non-extensible", ShapeIntegrity::NON_EXTENSIBLE),
    ] {
        let m = model().with_value_integrity(vid(1), integrity);
        let report = run(&pieces, &m, &key_map(), &slot_offsets(), &fact_ids(), 16);
        let replay = T2Replay {
            pieces: &pieces,
            model: &m,
            keys: &key_map(),
            slots: &slot_offsets(),
            ids: &fact_ids(),
        };
        replay.check(&report).expect("the replay disposes");
        let store = report
            .transform_for(iid(2))
            .unwrap_or_else(|| panic!("{name}: the store still specializes"));
        assert_eq!(store.class(), T2Class::Specialized, "{name}");
        assert!(
            !report
                .rejected
                .iter()
                .any(|r| r.reason == T2RejectReason::FrozenReceiver),
            "{name}: no site is declined for integrity"
        );
    }
}

/// Integrity is per *value*, not per shape: two receivers sharing one shape
/// and one slot offset are declined or specialized by their own registered
/// state, so freezing one object does not silence the other's stores.
#[test]
fn integrity_is_per_value_not_per_shape() {
    let mut pieces = mixed_pieces();
    // A second allocation of the same shape (42), with its own store site.
    pieces.insts.insert(iid(7), PcOp::Alloc { size: vid(9) });
    pieces.value_inst.insert(vid(20), iid(7));
    pieces.insts.insert(
        iid(8),
        PcOp::SetProp {
            obj: vid(20),
            key: vid(2),
            val: vid(8),
        },
    );
    pieces.inst_block.insert(iid(7), BlockId(0));
    pieces.inst_block.insert(iid(8), BlockId(0));
    pieces.cfg.block_mut(BlockId(0)).instructions.extend([iid(7), iid(8)]);
    // The appended ops need effect summaries too: an instruction with no
    // recorded effect is treated as observable, which would dirty the region
    // for reasons that have nothing to do with integrity.
    for (inst, e) in generic_effects(&pieces.insts) {
        pieces.effects.entry(inst).or_insert(e);
    }
    let m = model()
        .with_shape(vid(20), sid(42))
        .with_own_props(vid(20), vec![PropertyKey::Static(7)])
        .with_proto_chain(vid(20), vec![sid(42), sid(0)])
        .with_value_integrity(vid(1), ShapeIntegrity::FROZEN);
    let mut slots = slot_offsets();
    slots.insert((vid(20), PropertyKey::Static(7)), 16);
    // The producer establishes the same four facts for the second receiver.
    let mut ids = fact_ids();
    ids.insert(Fact::NonNull(vid(20)), FactId(11));
    ids.insert(Fact::ShapeFact(vid(20), sid(42)), FactId(12));
    ids.insert(
        Fact::OwnDataProperty(vid(20), PropertyKey::Static(7)),
        FactId(13),
    );
    ids.insert(
        Fact::PrototypeFact(vid(20), vec![sid(42), sid(0)]),
        FactId(14),
    );
    let report = run(&pieces, &m, &key_map(), &slots, &ids, 16);
    let replay = T2Replay {
        pieces: &pieces,
        model: &m,
        keys: &key_map(),
        slots: &slots,
        ids: &ids,
    };
    replay.check(&report).expect("the replay disposes");

    // The frozen receiver's store is declined; the extensible twin's store
    // specializes — same shape, same offset, different value.
    assert_eq!(
        report
            .rejected
            .iter()
            .find(|r| r.inst == iid(2))
            .expect("the frozen store is rejected")
            .reason,
        T2RejectReason::FrozenReceiver
    );
    let twin = report
        .transform_for(iid(8))
        .expect("the extensible twin's store specializes");
    assert_eq!(twin.class(), T2Class::Specialized);
    assert_eq!(twin.receiver(), vid(20));
}

/// The integrity state is monotone: a value frozen on one path and merely
/// sealed on another is frozen wherever either could have run, and a later
/// registration can never *clear* a state an earlier one established (there
/// is no `Object.unfreeze`). The pass therefore never sees a frozen value as
/// extensible because a second, weaker claim arrived afterwards.
#[test]
fn a_weaker_later_registration_never_clears_a_frozen_state() {
    let m = ObjectModel::new()
        .with_value_integrity(vid(1), ShapeIntegrity::FROZEN)
        .with_value_integrity(vid(1), ShapeIntegrity::EXTENSIBLE)
        .with_value_integrity(vid(1), ShapeIntegrity::SEALED);
    assert!(m.integrity_of(&vid(1)).is_frozen());
    assert!(!m.integrity_of(&vid(1)).allows_own_store());

    // And the pass-level consequence: the store still declines.
    let pieces = mixed_pieces();
    let report = run(&pieces, &m, &key_map(), &slot_offsets(), &fact_ids(), 16);
    assert_eq!(
        report
            .rejected
            .iter()
            .find(|r| r.inst == iid(2))
            .expect("the frozen store is rejected")
            .reason,
        T2RejectReason::FrozenReceiver
    );
}

/// An accessor field on a frozen shape: `Object.freeze` leaves an accessor's
/// [[Set]] callable (it only makes the property non-configurable), so the
/// store must go through the generic path that performs the [[Set]] — never
/// a direct-offset write, which would either skip the setter or write a slot
/// the shape does not describe. The site stays generic because the key is
/// not an own *data* property, and the frozen state declines the data-key
/// store on the same receiver.
#[test]
fn an_accessor_field_on_a_frozen_shape_stays_generic() {
    let mut pieces = mixed_pieces();
    // A store through the accessor key (#9), on the frozen receiver.
    pieces.insts.insert(
        iid(9),
        PcOp::SetProp {
            obj: vid(1),
            key: vid(14),
            val: vid(8),
        },
    );
    pieces.inst_block.insert(iid(9), BlockId(0));
    pieces.cfg.block_mut(BlockId(0)).instructions.push(iid(9));
    for (inst, e) in generic_effects(&pieces.insts) {
        pieces.effects.entry(inst).or_insert(e);
    }

    let m = model().with_value_integrity(vid(1), ShapeIntegrity::FROZEN);
    let report = run(&pieces, &m, &key_map(), &slot_offsets(), &fact_ids(), 16);
    let replay = T2Replay {
        pieces: &pieces,
        model: &m,
        keys: &key_map(),
        slots: &slot_offsets(),
        ids: &fact_ids(),
    };
    replay.check(&report).expect("the replay disposes");

    // The accessor-key store is generic. The integrity gate runs first, so
    // the reason is `FrozenReceiver` rather than `KeyNotOwn` — either way
    // there is no direct-offset recipe for the site, and the generic path
    // performs the [[Set]] the spec still allows on a frozen accessor.
    let accessor = report
        .rejected
        .iter()
        .find(|r| r.inst == iid(9))
        .expect("the accessor store is rejected");
    assert_eq!(accessor.reason, T2RejectReason::FrozenReceiver);
    assert!(report.transform_for(iid(9)).is_none());
    // The data-key store on the same frozen receiver is declined for
    // integrity, and no property op was emitted for either site.
    assert_eq!(
        report
            .rejected
            .iter()
            .find(|r| r.inst == iid(2))
            .expect("the frozen data store is rejected")
            .reason,
        T2RejectReason::FrozenReceiver
    );
    assert!(!report.property_ops.contains_key(&iid(9)));
    assert!(!report.property_ops.contains_key(&iid(2)));
}
