//! PC-SSA guard hoisting — the **producer** (contract C).
//!
//! Contract C (BASELINE.md / GUARD_HOISTING_COVERAGE.md): *hoist loop guards
//! only with dominance / effect / alias / invalidation proof; preserve
//! observable iterations and exact numeric semantics. Use existing PC-SSA
//! facts and DORADD footprints; no speculative removal of effects.*
//!
//! This module is the **proposer** half of the producer → verifier pair that
//! mirrors `verify::spp::footprints_admit_reorder`: it identifies guards
//! whose check is loop-invariant and *proposes* moving them to the loop's
//! pre-header. It never decides anything — [`crate::verify::hoist`] re-derives
//! every clause independently and fails closed.
//!
//! # Hoisting is a MOVE, never a discharge
//!
//! A hoisted guard still executes **exactly once**, at the end of the
//! pre-header ([`apply_hoist`]). It is *not* marked discharged: the trap
//! table keeps its entry, the deopt bridge keeps its resume recipe, and the
//! C2 retry rule still re-evaluates it. The retired Braun-SSA
//! `ir::guards::GuardHoister` flipped `discharged = true` with no proof at
//! all (see the coverage audit §1.2); this module deliberately does not
//! touch that flag, that IR, or that tier.
//!
//! # Why the move is sound (the argument the verifier replays)
//!
//! Let `g` be a guard at instruction `i` inside the body of a loop with
//! header `h` and unique pre-header `p`.
//!
//! 1. **Dominance.** Every value `g` reads is defined in a block that
//!    dominates `p`, so `g`'s operands are available at `p`. PC-SSA value
//!    ids are function-global and dominance is real
//!    ([`crate::ir::pcssa::verify_dominance::compute_dominators`]), so this
//!    is an actual dominator query — not the `loop_depth` heuristic the
//!    retired hoister used.
//! 2. **Value invariance.** By (1) no operand of `g` is defined inside the
//!    loop, so no operand can change between iterations.
//! 3. **State invariance.** No instruction of the loop may write a location
//!    that may cover any subject `g` reads (coarse location rule, refined
//!    by the DORADD footprint relation and `NoAlias` witnesses), and no
//!    instruction may violate `g`'s effect barriers (user code, GC, throw).
//!    So the machine state `g` tests is the same at `p` and at `i`.
//! 4. **Same outcome.** By (2)+(3) `g`'s predicate has the same value at
//!    `p` as at `i` on *every* iteration. Therefore, if `g` fails it fails
//!    on iteration 1 as well, and hoisting it to `p` skips no observable
//!    iteration: the completion produced is the same one the un-hoisted
//!    loop produces, only reached without re-testing an invariant predicate
//!    `n` times.
//! 5. **No preempted effect.** No instruction that runs before `i` on
//!    iteration 1 may be observable / throwing / GC-ing, so an early trap
//!    cannot preempt an effect the original order would have performed.
//!
//! The producer here only *finds candidates*; every one of those clauses is
//! re-derived by the verifier. The producer is pure (it never mutates the
//! IR) and over-conservative by construction, exactly like `opt::bce`.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::ir::facts::grammar::Fact;
use crate::ir::guards::InvalidationKey;
use crate::ir::pcssa::block::Terminator;
use crate::ir::pcssa::effects::{EffectSummary, Location, LocationSet};
use crate::ir::pcssa::ids::{BlockId, InstId, ValueId};
use crate::ir::pcssa::ops::{Guard, PcOp, PropertyKey};
use crate::ir::types::{ElemKind, Type};
use crate::ssa::braun::ShapeId;
use crate::verify::PcssaFunction;

/// The guard inventory: instruction → the guards its recipe carries.
///
/// This is the shared producer/verifier input, exactly the role
/// `established: &HashMap<GrammarFactId, Fact>` plays for the SPP gate: the
/// *existence* of the recipe is IR structure both sides read, and the
/// verifier's job is to re-derive the **conditions** for moving it, never
/// to trust the proposer's claim that they hold.
pub type GuardInventory = BTreeMap<InstId, Vec<Guard>>;

/// One proposed hoist: move `guard` (a member of `inst`'s recipe) out of the
/// body of the loop headed by `header` to the end of `pre_header`.
///
/// `validated_epoch` is the world epoch the guard's recipe was validated
/// against (C1/C2 re-check point); the verifier refuses a stale stamp.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuardHoistProposal {
    /// The instruction whose recipe carries `guard`.
    pub inst: InstId,
    /// The guard to move.
    pub guard: Guard,
    /// The loop header the guard is hoisted out of.
    pub header: BlockId,
    /// The block the guard moves to (the loop's unique pre-header).
    pub pre_header: BlockId,
    /// The epoch this guard's recipe was validated at.
    pub validated_epoch: u32,
}

/// Where admitted hoists execute after [`apply_hoist`]: pre-header block →
/// the guards now checked there, in hoist order.
///
/// A hoisted guard appears here **once** and is removed from its body
/// instruction's recipe, so the total number of executions drops from `n`
/// (once per iteration) to `1` — the whole point of the transform — while
/// still being non-zero. Nothing is discharged.
pub type HoistedGuards = BTreeMap<BlockId, Vec<Guard>>;

/// A natural loop over the function view: a header, the blocks it dominates
/// that reach back to it, and the unique predecessor from outside.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoopInfo {
    /// The loop header (dominates every body block).
    pub header: BlockId,
    /// Header + body blocks.
    pub blocks: BTreeSet<BlockId>,
    /// Blocks whose terminator branches back to the header.
    pub latches: Vec<BlockId>,
    /// The unique predecessor of `header` from outside the loop, when there
    /// is exactly one. `None` means there is no single pre-header, so no
    /// guard may be hoisted out of this loop (fail closed).
    pub pre_header: Option<BlockId>,
}

/// The immediate-dominator map of a function view.
///
/// An independent iterative fixpoint over the view's terminators — the
/// producer never depends on the builder's own CFG bookkeeping, and the
/// verifier computes its own (see `crate::verify::hoist`), so the two can
/// never share a bug.
pub fn dominators_of(func: &PcssaFunction) -> HashMap<BlockId, BlockId> {
    let mut order: Vec<BlockId> = Vec::new();
    let mut seen: BTreeSet<BlockId> = BTreeSet::new();
    let mut stack = vec![func.entry];
    seen.insert(func.entry);
    while let Some(b) = stack.pop() {
        order.push(b);
        for s in successors_of(func, b) {
            if seen.insert(s) {
                stack.push(s);
            }
        }
    }
    let all: BTreeSet<BlockId> = order.iter().copied().collect();
    let mut dom: BTreeMap<BlockId, BTreeSet<BlockId>> = BTreeMap::new();
    for &b in &order {
        dom.insert(b, all.clone());
    }
    dom.insert(func.entry, BTreeSet::from([func.entry]));
    let mut changed = true;
    let mut rounds = 0usize;
    while changed && rounds <= order.len() + 2 {
        changed = false;
        rounds += 1;
        for &b in &order {
            if b == func.entry {
                continue;
            }
            let preds = predecessors_of(func, b);
            let mut new: Option<BTreeSet<BlockId>> = None;
            for p in preds {
                let Some(dp) = dom.get(&p) else { continue };
                new = Some(match new {
                    None => dp.clone(),
                    Some(acc) => acc.intersection(dp).copied().collect(),
                });
            }
            let mut new = match new {
                Some(n) => n,
                // Unreachable block: keep whatever it had (it dominates
                // nothing useful and is never a hoist target).
                None => continue,
            };
            new.insert(b);
            if dom.get(&b) != Some(&new) {
                dom.insert(b, new);
                changed = true;
            }
        }
    }
    // The immediate dominator of `b` is the strict dominator whose own
    // dominator set is the largest: it dominates every other strict
    // dominator, so its set is a superset of theirs. Ties cannot occur (a
    // block has exactly one idom); the first in BTreeMap order wins so the
    // result is deterministic even on a malformed image.
    let mut idom: HashMap<BlockId, BlockId> = HashMap::new();
    for (&b, set) in &dom {
        let mut best: Option<(usize, BlockId)> = None;
        for &d in set {
            if d == b {
                continue;
            }
            let size = dom.get(&d).map(BTreeSet::len).unwrap_or(0);
            let better = match best {
                None => true,
                Some((bs, _)) => size > bs,
            };
            if better {
                best = Some((size, d));
            }
        }
        if let Some((_, i)) = best {
            idom.insert(b, i);
        }
    }
    idom
}

/// Does `dom` dominate `b`, per an idom map? (Entry dominates itself and
/// everything reachable from it.)
fn dominates_via(idom: &HashMap<BlockId, BlockId>, dom: BlockId, b: BlockId) -> bool {
    if dom == b {
        return true;
    }
    let mut cur = b;
    let mut guard = 0usize;
    while let Some(next) = idom.get(&cur) {
        if *next == dom {
            return true;
        }
        if *next == cur || guard > 100_000 {
            return false;
        }
        cur = *next;
        guard += 1;
    }
    false
}

/// The successors of `b` from its terminator (the view has no edge list).
pub fn successors_of(func: &PcssaFunction, b: BlockId) -> Vec<BlockId> {
    match func.terminators.get(&b) {
        Some(t) => match t {
            Terminator::Jump { target } => vec![*target],
            Terminator::CondBranch { then, r#else, .. } => vec![*then, *r#else],
            Terminator::Switch { cases, default, .. } => {
                cases.iter().map(|(_, b)| *b).chain(std::iter::once(*default)).collect()
            }
            Terminator::TryEnter { body, catch, finally } => {
                let mut v = vec![*body, *catch];
                if let Some(f) = finally {
                    v.push(*f);
                }
                v
            }
            Terminator::Return { .. } | Terminator::Throw { .. } | Terminator::Unreachable => vec![],
        },
        None => vec![],
    }
}

/// The predecessors of `b` (linear scan over the view's terminators).
pub fn predecessors_of(func: &PcssaFunction, b: BlockId) -> Vec<BlockId> {
    func.blocks
        .keys()
        .copied()
        .filter(|&p| successors_of(func, p).contains(&b))
        .collect()
}

/// The block an instruction lives in.
pub fn inst_block_of(func: &PcssaFunction, inst: InstId) -> Option<BlockId> {
    func.blocks
        .iter()
        .find(|(_, insts)| insts.contains(&inst))
        .map(|(b, _)| *b)
}

/// The block a value is defined in. Instruction results live in their
/// defining instruction's block; parameters, constants and entry definitions
/// are available from function entry (so they dominate every block); φ
/// results live in their φ's block.
pub fn value_block_of(func: &PcssaFunction, v: ValueId) -> Option<BlockId> {
    if let Some(def) = func.value_defs.get(&v) {
        return match def {
            crate::ir::pcssa::value::ValueDefinition::Instruction(inst) => inst_block_of(func, *inst),
            _ => Some(func.entry),
        };
    }
    func.phis.values().flatten().find(|p| p.result == v).map(|p| p.block)
}

/// Discover the natural loops of `func` from `idom`.
///
/// A back edge is `(u → h)` with `h` dominating `u`; the body is `h` plus
/// every block that can reach `u` without passing through `h`. The
/// pre-header is the unique predecessor of `h` from outside the body — a
/// loop with zero or several outside predecessors has no single pre-header
/// and is reported with `pre_header: None` so no guard is hoisted out of it.
pub fn discover_loops(func: &PcssaFunction, idom: &HashMap<BlockId, BlockId>) -> Vec<LoopInfo> {
    let mut loops: Vec<LoopInfo> = Vec::new();
    let mut seen_headers: BTreeSet<BlockId> = BTreeSet::new();
    // Deterministic order: iterate blocks in the view's BTreeMap order.
    for (&u, _) in &func.blocks {
        for h in successors_of(func, u) {
            if !dominates_via(idom, h, u) {
                continue; // not a back edge
            }
            if !seen_headers.insert(h) {
                continue; // one entry per header (the first latch found)
            }
            // Body: h plus everything that reaches u without passing h.
            let mut body: BTreeSet<BlockId> = BTreeSet::from([h]);
            let mut stack = vec![u];
            body.insert(u);
            while let Some(b) = stack.pop() {
                for p in predecessors_of(func, b) {
                    if p != h && body.insert(p) {
                        stack.push(p);
                    }
                }
            }
            let latches: Vec<BlockId> = func
                .blocks
                .keys()
                .copied()
                .filter(|&b| body.contains(&b) && successors_of(func, b).contains(&h))
                .collect();
            let outside: Vec<BlockId> = predecessors_of(func, h)
                .into_iter()
                .filter(|p| !body.contains(p))
                .collect();
            let pre_header = if outside.len() == 1 { Some(outside[0]) } else { None };
            loops.push(LoopInfo { header: h, blocks: body, latches, pre_header });
        }
    }
    loops
}

/// Every value a guard reads (its operands). A guard with no operands
/// (`GuardNoReentry`) reads nothing and is trivially available everywhere.
pub fn guard_reads(g: &Guard) -> Vec<ValueId> {
    match *g {
        Guard::GuardShape { receiver, .. }
        | Guard::GuardArrayKind { receiver, .. }
        | Guard::GuardNotProxy { receiver }
        | Guard::GuardPrototypeIntact { receiver, .. }
        | Guard::GuardOwnProperty { receiver, .. } => vec![receiver],
        Guard::GuardBounds { index, length } => vec![index, length],
        Guard::GuardNotNull { ptr } | Guard::GuardGcSafe { ptr } => vec![ptr],
        Guard::GuardStableBacking { receiver, cached_ptr } => vec![receiver, cached_ptr],
        Guard::GuardNoReentry => vec![],
    }
}

/// The grammar/effect property key a guard's recipe key maps to. The two
/// `PropertyKey` enums are structurally identical; the fact grammar reads
/// the `effects` spelling.
pub fn grammar_key(key: PropertyKey) -> crate::ir::pcssa::effects::PropertyKey {
    match key {
        PropertyKey::Static(k) => crate::ir::pcssa::effects::PropertyKey::Static(k),
        PropertyKey::Dynamic => crate::ir::pcssa::effects::PropertyKey::Dynamic,
    }
}

/// What a guard's outcome depends on, at the granularity the invalidation
/// leg checks.
///
/// Each obligation is either a **named fact** (re-derived through the fact
/// set and the DORADD footprint relation) or a **direct obligation** stated
/// because no nameable fact expresses it (a prototype-chain guard carries a
/// hash, not the chain, so its dependency is stated as "nothing writes the
/// receiver").
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GuardObligation {
    /// A named fact that must survive every instruction of the loop.
    Fact(Fact),
    /// No loop instruction may write a location that may cover `subject`.
    NoWriteTo(ValueId),
    /// No loop instruction may run user/host code or re-enter.
    NoUserCode,
    /// No loop instruction may allocate or safepoint.
    NoGc,
}

/// The obligations a guard's outcome depends on.
pub fn guard_obligations(g: &Guard) -> Vec<GuardObligation> {
    match *g {
        Guard::GuardNotNull { ptr } => vec![GuardObligation::Fact(Fact::NonNull(ptr))],
        Guard::GuardShape { receiver, expected_shape } => vec![
            GuardObligation::Fact(Fact::NonNull(receiver)),
            GuardObligation::Fact(Fact::ShapeFact(receiver, expected_shape)),
        ],
        Guard::GuardArrayKind { receiver, expected_kind } => vec![
            GuardObligation::Fact(Fact::NonNull(receiver)),
            GuardObligation::Fact(Fact::ValueType(receiver, Type::ArrayObject(expected_kind))),
        ],
        // A bounds guard's operands are the index and the length; the index
        // is loop-varying in every real loop, so the dominance leg refuses
        // it — the obligations exist so the refusal names the right leg.
        Guard::GuardBounds { index, length } => vec![
            GuardObligation::Fact(Fact::ExactInteger(index)),
            GuardObligation::Fact(Fact::IntRange(length, 0, i64::MAX)),
        ],
        // Proxy-ness is an identity property: a value is a proxy or it is
        // not, and SSA identity is immutable. Only nullness is named.
        Guard::GuardNotProxy { receiver } => vec![GuardObligation::Fact(Fact::NonNull(receiver))],
        // A prototype-chain guard carries a chain *hash*, so the chain
        // itself cannot be re-derived from the guard; the obligation is
        // stated directly on the receiver.
        Guard::GuardPrototypeIntact { receiver, .. } => vec![
            GuardObligation::Fact(Fact::NonNull(receiver)),
            GuardObligation::NoWriteTo(receiver),
            GuardObligation::NoUserCode,
        ],
        Guard::GuardOwnProperty { receiver, key } => vec![
            GuardObligation::Fact(Fact::NonNull(receiver)),
            GuardObligation::Fact(Fact::OwnDataProperty(receiver, grammar_key(key))),
            GuardObligation::NoUserCode,
        ],
        Guard::GuardStableBacking { receiver, cached_ptr } => vec![
            GuardObligation::Fact(Fact::NonNull(receiver)),
            GuardObligation::Fact(Fact::StableBacking(receiver)),
            GuardObligation::Fact(Fact::Aligned(cached_ptr, 8)),
            // A detach/resize/free is user code; a GC can move the lease.
            GuardObligation::NoUserCode,
            GuardObligation::NoGc,
        ],
        Guard::GuardNoReentry => vec![GuardObligation::NoUserCode],
        Guard::GuardGcSafe { ptr } => vec![
            GuardObligation::Fact(Fact::NonNull(ptr)),
            GuardObligation::NoGc,
        ],
    }
}

/// The C2 invalidation keys a guard's recipe depends on. The verifier
/// checks every one against the runtime's
/// [`crate::ir::guards::InvalidationRegistry`] — an under-registered runtime
/// fails closed rather than admitting an access nothing would retract.
pub fn guard_invalidation_keys(g: &Guard) -> Vec<InvalidationKey> {
    match *g {
        // A shape guard reads the exact shape and the chain rooted at it.
        Guard::GuardShape { expected_shape, .. } => vec![
            InvalidationKey::Shape(expected_shape),
            InvalidationKey::PrototypeChain(expected_shape),
        ],
        // An element-kind guard reads the shape that carries the kind.
        Guard::GuardArrayKind { .. } => vec![InvalidationKey::NoUnknownCall],
        // A prototype-chain guard reads the chain rooted at the receiver's
        // shape; the shape itself is not named by the guard, so the chain
        // key is the only nameable one and the write barrier covers the rest.
        Guard::GuardPrototypeIntact { .. } => vec![InvalidationKey::NoUnknownCall],
        // An own-property guard reads the descriptor at a static key.
        Guard::GuardOwnProperty { key: PropertyKey::Static(_), .. } => {
            vec![InvalidationKey::NoUnknownCall]
        }
        // A dynamic key has no nameable descriptor: the verifier refuses it
        // outright, so no key is emitted here.
        Guard::GuardOwnProperty { key: PropertyKey::Dynamic, .. } => vec![],
        // Nullness, proxy-ness and backing stability are identity/lifetime
        // properties: no shape-keyed trigger names them, so the only
        // nameable dependency is the absence of unknown calls.
        Guard::GuardNotNull { .. }
        | Guard::GuardNotProxy { .. }
        | Guard::GuardStableBacking { .. }
        | Guard::GuardNoReentry
        | Guard::GuardGcSafe { .. } => vec![InvalidationKey::NoUnknownCall],
        // A bounds guard reads the length, which a shape transition can
        // change; the index operand makes it unhoistable anyway.
        Guard::GuardBounds { .. } => vec![InvalidationKey::NoUnknownCall],
    }
}

/// The shape a guard's recipe depends on, when it depends on one (the C1/C2
/// epoch re-check point: the verifier compares the proposal's
/// `validated_epoch` against the runtime's current epoch for this shape).
pub fn guard_shape(g: &Guard) -> Option<ShapeId> {
    match *g {
        Guard::GuardShape { expected_shape, .. } => Some(expected_shape),
        _ => None,
    }
}

/// The producer. Pure: it reads the function, the guard inventory and the
/// loop structure, and returns proposals. It mutates nothing and decides
/// nothing.
#[derive(Debug, Clone, Default)]
pub struct GuardHoister {
    /// World epoch the proposals are stamped with.
    pub epoch: u32,
}

impl GuardHoister {
    pub fn new(epoch: u32) -> Self {
        Self { epoch }
    }

    /// Propose a hoist for every guard that *looks* loop-invariant.
    ///
    /// The producer applies only the cheap, obviously-necessary filters
    /// (the instruction is in a loop body, the loop has a unique
    /// pre-header, and every operand is defined outside the loop). Every
    /// real proof clause — effects, alias, invalidation, footprints,
    /// registry coverage, epoch currency — is left to
    /// [`crate::verify::hoist::verify_guard_hoist`], which re-derives it.
    /// A candidate the producer emits and the verifier refuses is the
    /// normal, expected outcome; a candidate the producer *drops* is one
    /// that could never be admitted.
    pub fn propose(
        &self,
        func: &PcssaFunction,
        inventory: &GuardInventory,
    ) -> Vec<GuardHoistProposal> {
        let idom = dominators_of(func);
        let loops = discover_loops(func, &idom);
        let mut out: Vec<GuardHoistProposal> = Vec::new();
        for l in &loops {
            let Some(pre_header) = l.pre_header else { continue };
            for (&inst, guards) in inventory {
                // The guard's instruction must be a body instruction (not
                // the header: a header guard already runs once per loop
                // entry and hoisting it would change nothing).
                let Some(block) = inst_block_of(func, inst) else { continue };
                if !l.blocks.contains(&block) || block == l.header {
                    continue;
                }
                for guard in guards {
                    // Dominance pre-filter: every operand must be defined
                    // outside the loop (so it is available at the
                    // pre-header). This is the same query the verifier
                    // re-derives; doing it here only avoids proposing
                    // candidates that can never be admitted.
                    let operands_ok = guard_reads(guard).iter().all(|v| {
                        value_block_of(func, *v)
                            .is_some_and(|b| !l.blocks.contains(&b))
                    });
                    if !operands_ok {
                        continue;
                    }
                    out.push(GuardHoistProposal {
                        inst,
                        guard: *guard,
                        header: l.header,
                        pre_header,
                        validated_epoch: self.epoch,
                    });
                }
            }
        }
        // Deterministic order regardless of inventory iteration order.
        out.sort_by_key(|p| (p.inst.0, p.pre_header.0, p.header.0));
        out
    }
}

/// Apply admitted hoists to a function image.
///
/// The move is literal: each hoisted guard is **removed** from its body
/// instruction's recipe and **appended** to its pre-header's hoisted list,
/// so it executes exactly once, at the end of the pre-header. Nothing is
/// discharged, no trap entry is dropped, and no effect is removed — the
/// only thing that changes is *how many times* an invariant predicate is
/// tested.
///
/// `inventory` is consumed and returned in its post-move state so a caller
/// can re-run the producer over the new image (a second pass finds nothing:
/// the guards no longer live in a loop body).
pub fn apply_hoist(
    inventory: GuardInventory,
    proposals: &[GuardHoistProposal],
) -> (GuardInventory, HoistedGuards) {
    let mut inv = inventory;
    let mut hoisted: HoistedGuards = BTreeMap::new();
    for p in proposals {
        let entry = inv.entry(p.inst).or_default();
        if let Some(pos) = entry.iter().position(|g| *g == p.guard) {
            entry.remove(pos);
            if entry.is_empty() {
                inv.remove(&p.inst);
            }
            hoisted.entry(p.pre_header).or_default().push(p.guard);
        }
        // A proposal naming a guard the recipe does not carry is a forged
        // proposal: it moves nothing. (The verifier refuses it before this
        // point; this is the defence in depth.)
    }
    (inv, hoisted)
}

/// Total guard executions of `inventory` over `trip_count` iterations of
/// every loop, plus the hoisted ones (which run once each).
///
/// The measurement the transform is justified by: an admitted hoist turns
/// `trip_count` executions into `1`, and the count is never zero.
pub fn guard_execution_count(
    inventory: &GuardInventory,
    hoisted: &HoistedGuards,
    trip_count: u64,
) -> u64 {
    let in_body: u64 = inventory.values().map(|g| g.len() as u64).sum();
    let at_pre_header: u64 = hoisted.values().map(|g| g.len() as u64).sum();
    in_body.saturating_mul(trip_count) + at_pre_header
}

/// A per-guard-kind census of an inventory, for the corpus measurement.
pub fn inventory_census(inventory: &GuardInventory) -> BTreeMap<&'static str, u64> {
    let mut out: BTreeMap<&'static str, u64> = BTreeMap::new();
    for guards in inventory.values() {
        for g in guards {
            *out.entry(guard_kind_name(g)).or_insert(0) += 1;
        }
    }
    out
}

/// The stable name of a guard kind (measurement/reporting only).
pub fn guard_kind_name(g: &Guard) -> &'static str {
    match *g {
        Guard::GuardShape { .. } => "Shape",
        Guard::GuardArrayKind { .. } => "ArrayKind",
        Guard::GuardBounds { .. } => "Bounds",
        Guard::GuardNotNull { .. } => "NotNull",
        Guard::GuardNotProxy { .. } => "NotProxy",
        Guard::GuardPrototypeIntact { .. } => "PrototypeIntact",
        Guard::GuardOwnProperty { .. } => "OwnProperty",
        Guard::GuardStableBacking { .. } => "StableBacking",
        Guard::GuardNoReentry => "NoReentry",
        Guard::GuardGcSafe { .. } => "GcSafe",
    }
}

/// The element kind a `GuardArrayKind` names, for reporting.
pub fn guard_array_kind(g: &Guard) -> Option<ElemKind> {
    match *g {
        Guard::GuardArrayKind { expected_kind, .. } => Some(expected_kind),
        _ => None,
    }
}

/// The effect summary of `inst` from `effects`; a missing entry is the top
/// effect (fail closed), matching `verify::spp`'s convention.
pub fn effect_of(effects: &HashMap<InstId, EffectSummary>, inst: InstId) -> EffectSummary {
    effects.get(&inst).cloned().unwrap_or_else(top_effect)
}

/// The conservative "no effect information" summary — fail closed.
///
/// A missing entry in an effect table is read as this, so a producer that
/// forgot an instruction can only ever make the verifier stricter.
pub fn top_effect() -> EffectSummary {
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
    e
}

/// The generic effect of one PC-SSA op.
///
/// A deliberate mirror of `verify::spp`'s private `generic_effect`, published
/// here so a caller can build the effect table the hoister's verifier reads
/// without duplicating the op table in every test. It is the *unrefined*
/// effect: a typed-array access still looks like it may throw and may call
/// user code, and a caller that has proven otherwise must narrow the entry
/// itself (exactly as `verify::spp::refined_effect` does before the schedule
/// gate leans on it).
pub fn generic_effect_of(op: &PcOp) -> EffectSummary {
    let mut e = EffectSummary::pure();
    match op {
        PcOp::Const { .. } | PcOp::Param { .. } | PcOp::Phi { .. } | PcOp::TypedArrayKind { .. } => {}
        PcOp::Branch { .. } | PcOp::Jump { .. } | PcOp::Return { .. } => {}
        PcOp::Add { .. }
        | PcOp::Sub { .. }
        | PcOp::Mul { .. }
        | PcOp::Div { .. }
        | PcOp::Mod { .. }
        | PcOp::Neg { .. }
        | PcOp::Eq { .. }
        | PcOp::Ne { .. }
        | PcOp::Lt { .. }
        | PcOp::Le { .. }
        | PcOp::Gt { .. }
        | PcOp::Ge { .. } => {}
        // Checked variants trap on overflow.
        PcOp::CheckedAdd { .. } | PcOp::CheckedMul { .. } => e.may_throw = true,
        PcOp::Load { .. } => {
            e.reads.insert(Location::Top);
        }
        PcOp::Store { .. } => {
            e.reads.insert(Location::Top);
            e.writes.insert(Location::Top);
        }
        PcOp::Alloc { .. } | PcOp::AllocArray { .. } => e.may_allocate = true,
        PcOp::ArrayLength { .. } => {
            e.may_throw = true;
            e.may_call_user_code = true;
            e.reads.insert(Location::Top);
        }
        PcOp::LoadElem { arr, .. } => {
            e.may_throw = true;
            e.may_call_user_code = true;
            e.reads.insert(Location::Elements(*arr));
        }
        PcOp::StoreElem { arr, .. } => {
            e.may_throw = true;
            e.may_call_user_code = true;
            e.reads.insert(Location::Elements(*arr));
            e.writes.insert(Location::Elements(*arr));
        }
        PcOp::TypedArrayLoad { arr, .. } => {
            e.may_throw = true;
            e.may_call_user_code = true;
            e.reads.insert(Location::Elements(*arr));
        }
        PcOp::TypedArrayStore { arr, .. } => {
            e.may_throw = true;
            e.may_call_user_code = true;
            e.reads.insert(Location::Elements(*arr));
            e.writes.insert(Location::Elements(*arr));
        }
        PcOp::Call { .. } => {
            e.may_call_user_code = true;
            e.may_throw = true;
            e.reads = LocationSet::top();
            e.writes = LocationSet::top();
        }
        PcOp::GetProp { .. } | PcOp::SetProp { .. } => {
            e.may_call_user_code = true;
            e.may_throw = true;
            e.reads = LocationSet::top();
            e.writes = LocationSet::top();
        }
        PcOp::Throw { .. } => e.may_throw = true,
        PcOp::Other => {
            e.may_throw = true;
            e.may_call_user_code = true;
            e.reads = LocationSet::top();
            e.writes = LocationSet::top();
        }
    }
    e
}

/// The effect table of a whole function view (every instruction's generic
/// effect). A caller refines individual entries from proven facts before
/// handing the table to the verifier.
pub fn effect_table(func: &PcssaFunction) -> HashMap<InstId, EffectSummary> {
    func.insts
        .iter()
        .map(|(inst, op)| (*inst, generic_effect_of(op)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::pcssa::ops::{PcConst, PcOp};
    use crate::ir::pcssa::value::ValueDefinition;

    fn vid(n: u32) -> ValueId {
        ValueId(n)
    }

    /// A loop whose body reads a loop-invariant receiver through a guard:
    /// `for (i = 0; i < 8; i++) { g(o); s += a[i]; }`.
    fn guarded_loop() -> PcssaFunction {
        let mut f = PcssaFunction::new(BlockId(0));
        // entry: v1 = o (param), v2 = 0 (i), v3 = 8 (n), v4 = a
        f.blocks.insert(BlockId(0), vec![InstId(0), InstId(1), InstId(2), InstId(3)]);
        f.insts.insert(InstId(0), PcOp::Param { idx: 0 }); // v1: receiver
        f.insts.insert(InstId(1), PcOp::Const { val: PcConst::Int(0) }); // v2: i
        f.insts.insert(InstId(2), PcOp::Const { val: PcConst::Int(8) }); // v3: n
        f.insts.insert(InstId(3), PcOp::AllocArray { len: vid(3) }); // v4: a
        for (v, i) in [(1u32, 0u32), (2, 1), (3, 2), (4, 3)] {
            f.value_defs.insert(ValueId(v), ValueDefinition::Instruction(InstId(i)));
        }
        f.terminators.insert(BlockId(0), Terminator::Jump { target: BlockId(1) });
        // header: φ(i) at v5, cmp at v6
        f.blocks.insert(BlockId(1), vec![InstId(4)]);
        f.insts.insert(InstId(4), PcOp::Lt { a: vid(5), b: vid(3) });
        f.value_defs.insert(ValueId(6), ValueDefinition::Instruction(InstId(4)));
        f.terminators.insert(
            BlockId(1),
            Terminator::CondBranch { cond: vid(6), then: BlockId(2), r#else: BlockId(3) },
        );
        let mut phi = crate::ir::pcssa::block::Phi::new(crate::ir::pcssa::ids::PhiId(0), vid(5), BlockId(1));
        phi.operands.insert(crate::ir::pcssa::ids::EdgeId(0), vid(2));
        phi.operands.insert(crate::ir::pcssa::ids::EdgeId(1), vid(9));
        f.phis.insert(BlockId(1), vec![phi]);
        // body: guard site at InstId(5), load at InstId(6), add at InstId(7), iv at InstId(8)
        f.blocks.insert(BlockId(2), vec![InstId(5), InstId(6), InstId(7), InstId(8)]);
        f.insts.insert(InstId(6), PcOp::LoadElem { arr: vid(4), idx: vid(5) }); // v7
        f.insts.insert(InstId(7), PcOp::Add { a: vid(7), b: vid(7) }); // v8
        f.insts.insert(InstId(8), PcOp::Add { a: vid(5), b: vid(2) }); // v9 = i + 1
        for (v, i) in [(7u32, 6u32), (8, 7), (9, 8)] {
            f.value_defs.insert(ValueId(v), ValueDefinition::Instruction(InstId(i)));
        }
        f.terminators.insert(BlockId(2), Terminator::Jump { target: BlockId(1) });
        // exit
        f.blocks.insert(BlockId(3), vec![InstId(9)]);
        f.insts.insert(InstId(9), PcOp::Return { val: None });
        f.terminators.insert(BlockId(3), Terminator::Return { value: None });
        f
    }

    #[test]
    fn loop_discovery_finds_the_header_body_and_pre_header() {
        let f = guarded_loop();
        let idom = dominators_of(&f);
        let loops = discover_loops(&f, &idom);
        assert_eq!(loops.len(), 1);
        let l = &loops[0];
        assert_eq!(l.header, BlockId(1));
        assert_eq!(l.pre_header, Some(BlockId(0)));
        assert!(l.blocks.contains(&BlockId(1)) && l.blocks.contains(&BlockId(2)));
        assert!(!l.blocks.contains(&BlockId(0)), "the pre-header is outside the loop");
        assert!(!l.blocks.contains(&BlockId(3)), "the exit is outside the loop");
        assert_eq!(l.latches, vec![BlockId(2)]);
    }

    #[test]
    fn dominance_is_real_not_a_loop_depth_heuristic() {
        let f = guarded_loop();
        let idom = dominators_of(&f);
        // The receiver (v1) is defined in the entry block, which dominates
        // the pre-header — so it is hoistable.
        assert!(value_block_of(&f, vid(1)) == Some(BlockId(0)));
        // The induction variable (v5) is a header φ: it does NOT dominate
        // the pre-header, so a guard reading it can never be hoisted.
        assert_eq!(value_block_of(&f, vid(5)), Some(BlockId(1)));
        let dominates = |d: BlockId, b: BlockId| {
            let mut cur = b;
            while cur != d {
                match idom.get(&cur) {
                    Some(n) if *n != cur => cur = *n,
                    _ => return false,
                }
            }
            true
        };
        assert!(dominates(BlockId(0), BlockId(1)));
        assert!(!dominates(BlockId(1), BlockId(0)), "the header does not dominate the pre-header");
        let _ = idom;
    }

    #[test]
    fn the_producer_proposes_only_loop_invariant_guards() {
        let f = guarded_loop();
        let mut inv: GuardInventory = BTreeMap::new();
        // A shape guard on the loop-invariant receiver: hoistable.
        inv.insert(InstId(5), vec![Guard::GuardShape { receiver: vid(1), expected_shape: ShapeId(3) }]);
        // A bounds guard reading the induction variable: not hoistable.
        inv.insert(InstId(6), vec![Guard::GuardBounds { index: vid(5), length: vid(3) }]);

        let h = GuardHoister::new(1);
        let proposals = h.propose(&f, &inv);
        assert_eq!(proposals.len(), 1, "only the invariant guard is proposed");
        assert_eq!(proposals[0].inst, InstId(5));
        assert_eq!(proposals[0].guard, Guard::GuardShape { receiver: vid(1), expected_shape: ShapeId(3) });
        assert_eq!(proposals[0].pre_header, BlockId(0));
        assert_eq!(proposals[0].header, BlockId(1));
    }

    #[test]
    fn a_hoist_is_a_move_never_a_discharge() {
        let f = guarded_loop();
        let mut inv: GuardInventory = BTreeMap::new();
        inv.insert(InstId(5), vec![Guard::GuardNotNull { ptr: vid(1) }]);
        let h = GuardHoister::new(1);
        let proposals = h.propose(&f, &inv);
        assert_eq!(proposals.len(), 1);

        let (after, hoisted) = apply_hoist(inv, &proposals);
        // The guard left the body …
        assert!(!after.values().any(|g| g.contains(&Guard::GuardNotNull { ptr: vid(1) })));
        // … and runs exactly once at the pre-header.
        assert_eq!(hoisted[&BlockId(0)], vec![Guard::GuardNotNull { ptr: vid(1) }]);
        // 8 iterations: 8 executions before, 1 after — never zero.
        assert_eq!(guard_execution_count(&after, &hoisted, 8), 1);
    }

    #[test]
    fn a_forged_proposal_moves_nothing() {
        let mut inv: GuardInventory = BTreeMap::new();
        inv.insert(InstId(5), vec![Guard::GuardNotNull { ptr: vid(1) }]);
        let forged = GuardHoistProposal {
            inst: InstId(5),
            guard: Guard::GuardNoReentry, // not in the recipe
            header: BlockId(1),
            pre_header: BlockId(0),
            validated_epoch: 1,
        };
        let (after, hoisted) = apply_hoist(inv, &[forged]);
        assert_eq!(after[&InstId(5)], vec![Guard::GuardNotNull { ptr: vid(1) }]);
        assert!(hoisted.is_empty(), "a forged proposal is inert");
    }

    #[test]
    fn obligations_name_the_right_dependencies() {
        let g = Guard::GuardStableBacking { receiver: vid(1), cached_ptr: vid(2) };
        let obs = guard_obligations(&g);
        assert!(obs.contains(&GuardObligation::Fact(Fact::StableBacking(vid(1)))));
        assert!(obs.contains(&GuardObligation::NoGc));
        assert!(obs.contains(&GuardObligation::NoUserCode));
        assert!(guard_shape(&g).is_none(), "no shape, no epoch");

        let s = Guard::GuardShape { receiver: vid(1), expected_shape: ShapeId(7) };
        assert!(guard_obligations(&s).contains(&GuardObligation::Fact(Fact::ShapeFact(vid(1), ShapeId(7)))));
        assert_eq!(guard_shape(&s), Some(ShapeId(7)));
        assert!(guard_invalidation_keys(&s).contains(&InvalidationKey::Shape(ShapeId(7))));
    }
}