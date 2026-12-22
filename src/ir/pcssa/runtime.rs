//! PC-SSA runtime integration — pc_ssa.md Phase 9: stack maps, safepoints,
//! exception metadata, materialization, GC contract, continuations.
//!
//! This module is deliberately self-contained: it does NOT import
//! `super::effects` (built concurrently by another agent) and defines its own
//! local enums for anything it needs.
use super::builder::VarId;
use super::cfg::Cfg;
use super::edge::{EdgeKind, EdgeOrigin, TransferPhase};
use super::ids::{BlockId, EdgeId, InstId, ValueId};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize)]
pub enum SafepointKind {
    Allocation,
    Call,
    LoopBackedge,
    FunctionEntry,
    ExceptionalUnwind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct Safepoint {
    pub inst: InstId,
    pub block: BlockId,
    pub kind: SafepointKind,
}

#[derive(Debug, Clone, Default)]
pub struct SafepointSet {
    pub map: BTreeMap<InstId, Safepoint>,
}
impl SafepointSet {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn insert(&mut self, s: Safepoint) {
        self.map.insert(s.inst, s);
    }
    pub fn get(&self, i: InstId) -> Option<&Safepoint> {
        self.map.get(&i)
    }
    pub fn iter(&self) -> impl Iterator<Item = &Safepoint> {
        self.map.values()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize)]
pub enum SlotLocation {
    Register(u8),
    StackSlot(i32),
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize)]
pub struct Slot {
    pub value: ValueId,
    pub location: SlotLocation,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct StackMap {
    pub safepoint: InstId,
    pub live_refs: BTreeSet<Slot>,
}

/// Backward liveness: for each instruction, the set of values live-in at that
/// instruction (live immediately before it executes). Two passes: a
/// deterministic index-ordered fixpoint computing per-block live-in, then one
/// backward pass per block filling the per-instruction live-in map.
pub fn compute_liveness(
    block_order: &[BlockId],
    inst_uses: &HashMap<InstId, Vec<ValueId>>,
    inst_defs: &HashMap<InstId, ValueId>,
    block_insts: &HashMap<BlockId, Vec<InstId>>,
    block_succs: &HashMap<BlockId, Vec<BlockId>>,
) -> HashMap<InstId, BTreeSet<ValueId>> {
    // Pass 1: fixpoint on per-block live-in. `live_in[b]` = values live at the
    // entry of block b; live-out of b is the union of live-in over successors.
    let mut live_in: HashMap<BlockId, BTreeSet<ValueId>> = HashMap::new();
    for b in block_order {
        live_in.insert(*b, BTreeSet::new());
    }
    let mut changed = true;
    while changed {
        changed = false;
        for b in block_order.iter().rev() {
            let mut out = BTreeSet::new();
            if let Some(succs) = block_succs.get(b) {
                for s in succs {
                    if let Some(li) = live_in.get(s) {
                        out.extend(li.iter().copied());
                    }
                }
            }
            let insts = block_insts.get(b).cloned().unwrap_or_default();
            let mut live = out;
            for i in insts.iter().rev() {
                if let Some(d) = inst_defs.get(i) {
                    live.remove(d);
                }
                if let Some(us) = inst_uses.get(i) {
                    for u in us {
                        live.insert(*u);
                    }
                }
            }
            let entry = live_in.entry(*b).or_default();
            if *entry != live {
                *entry = live;
                changed = true;
            }
        }
    }
    // Pass 2: one backward pass per block recording per-instruction live-in.
    // Start from the block's live-out (union of successor live-ins).
    let mut result: HashMap<InstId, BTreeSet<ValueId>> = HashMap::new();
    for b in block_order {
        let mut live = BTreeSet::new();
        if let Some(succs) = block_succs.get(b) {
            for s in succs {
                if let Some(li) = live_in.get(s) {
                    live.extend(li.iter().copied());
                }
            }
        }
        let insts = block_insts.get(b).cloned().unwrap_or_default();
        for i in insts.iter().rev() {
            if let Some(d) = inst_defs.get(i) {
                live.remove(d);
            }
            if let Some(us) = inst_uses.get(i) {
                for u in us {
                    live.insert(*u);
                }
            }
            result.insert(*i, live.clone()); // live-in of inst i
        }
    }
    result
}

/// Stack map at a safepoint: the reference-typed values live at that point,
/// each mapped to its slot location.
pub fn stack_map_at(
    sp: &Safepoint,
    liveness: &HashMap<InstId, BTreeSet<ValueId>>,
    slot_of: &HashMap<ValueId, SlotLocation>,
) -> StackMap {
    let live = liveness.get(&sp.inst).cloned().unwrap_or_default();
    let live_refs = live
        .iter()
        .filter_map(|v| slot_of.get(v).map(|loc| Slot { value: *v, location: *loc }))
        .collect();
    StackMap { safepoint: sp.inst, live_refs }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExceptionHandler {
    pub try_body: BlockId,
    pub catch: Option<BlockId>,
    pub finally: Option<BlockId>,
    pub edge: EdgeId,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MetadataError {
    ExceptionalEdgeWithoutInstructionOrigin(EdgeId),
    ExceptionalEdgeToUnregisteredHandler(EdgeId),
    TryEnterWithoutMetadata(BlockId),
}

/// Verify that every `Exceptional` edge leaves from an instruction origin at
/// `ExceptionalCompletion` phase (CORRECTION A invariant) and targets a block
/// registered as a catch/finally handler.
pub fn verify_exception_metadata(cfg: &Cfg, handlers: &[ExceptionHandler]) -> Result<(), MetadataError> {
    let handler_targets: HashSet<BlockId> = handlers
        .iter()
        .flat_map(|h| [h.catch, h.finally].into_iter().flatten())
        .collect();
    for b in 0..cfg.block_count() {
        let bid = BlockId(b);
        for eid in cfg.successors(bid) {
            let e = cfg.edge(eid).ok_or(MetadataError::ExceptionalEdgeToUnregisteredHandler(eid))?;
            if e.kind == EdgeKind::Exceptional {
                match e.origin {
                    EdgeOrigin::Instruction { phase: TransferPhase::ExceptionalCompletion, .. } => {}
                    _ => return Err(MetadataError::ExceptionalEdgeWithoutInstructionOrigin(eid)),
                }
                if !handler_targets.contains(&e.target) {
                    return Err(MetadataError::ExceptionalEdgeToUnregisteredHandler(eid));
                }
            }
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize)]
pub struct VirtualObjId(pub u32);
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize)]
pub struct FieldId(pub u32);

/// World version identifier for dependency tracking.
/// Incremented on any mutation that may invalidate JIT assumptions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize)]
pub struct WorldId(pub u64);

impl WorldId {
    pub fn new() -> Self {
        WorldId(0)
    }
    pub fn next(&self) -> Self {
        WorldId(self.0 + 1)
    }
}

impl Default for WorldId {
    fn default() -> Self {
        Self::new()
    }
}

/// Materialization map at an observable boundary: how each virtual (escaped)
/// object is realized as fields at that point.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MaterializationMap {
    pub boundary: InstId,
    pub virtual_objects: BTreeMap<VirtualObjId, Vec<(FieldId, ValueId)>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DerivedPointer {
    pub base: ValueId,
    pub offset: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GcError {
    DerivedPointerAcrossSafepoint { ptr: DerivedPointer, safepoint: InstId },
}

/// GC contract: no derived pointer may be live across a MayGC safepoint
/// (AGENTS.md §4 rule 12). A derived pointer whose base is live at a safepoint
/// and which was computed at a different instruction is live across it.
pub fn verify_gc_contract(
    safepoints: &SafepointSet,
    liveness: &HashMap<InstId, BTreeSet<ValueId>>,
    derived: &HashMap<InstId, Vec<DerivedPointer>>,
) -> Result<(), GcError> {
    for sp in safepoints.iter() {
        let live = liveness.get(&sp.inst).cloned().unwrap_or_default();
        for (inst, ptrs) in derived {
            for p in ptrs {
                if live.contains(&p.base) && *inst != sp.inst {
                    return Err(GcError::DerivedPointerAcrossSafepoint {
                        ptr: p.clone(),
                        safepoint: sp.inst,
                    });
                }
            }
        }
    }
    Ok(())
}

/// A continuation: the full state needed to resume execution at a transfer
/// point (generic ↔ Metal boundary).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Continuation {
    pub phase: TransferPhase,
    pub pc_block: BlockId,
    pub live_values: BTreeSet<ValueId>,
    pub env: BTreeMap<VarId, ValueId>,
}

// `VarId` (builder.rs) does not derive serde and this file must not modify
// builder.rs, so Continuation's serde impls go through a wire form that maps
// VarId to its raw u32.
#[derive(serde::Serialize, serde::Deserialize)]
struct ContinuationWire {
    phase: TransferPhase,
    pc_block: BlockId,
    live_values: BTreeSet<ValueId>,
    env: Vec<(u32, ValueId)>,
}

impl Serialize for Continuation {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        ContinuationWire {
            phase: self.phase,
            pc_block: self.pc_block,
            live_values: self.live_values.clone(),
            env: self.env.iter().map(|(k, v)| (k.0, *v)).collect(),
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Continuation {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let w = ContinuationWire::deserialize(deserializer)?;
        Ok(Continuation {
            phase: w.phase,
            pc_block: w.pc_block,
            live_values: w.live_values,
            env: w.env.into_iter().map(|(k, v)| (VarId(k), v)).collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn v(i: u32) -> ValueId {
        ValueId(i)
    }
    #[test]
    fn liveness_simple_chain() {
        // block0: i0 defs v0, uses v1; i1 defs v1
        let mut uses = HashMap::new();
        uses.insert(InstId(0), vec![v(1)]);
        let mut defs = HashMap::new();
        defs.insert(InstId(0), v(0));
        defs.insert(InstId(1), v(1));
        let mut bi = HashMap::new();
        bi.insert(BlockId(0), vec![InstId(0), InstId(1)]);
        let mut bs = HashMap::new();
        bs.insert(BlockId(0), vec![]);
        let live = compute_liveness(&[BlockId(0)], &uses, &defs, &bi, &bs);
        assert!(live[&InstId(0)].contains(&v(1))); // v1 used by i0
        assert!(!live[&InstId(1)].contains(&v(1))); // v1 defined at i1, dead after
    }
    #[test]
    fn stack_map_contains_live_refs() {
        let sp = Safepoint { inst: InstId(0), block: BlockId(0), kind: SafepointKind::Allocation };
        let mut live = HashMap::new();
        let mut s = BTreeSet::new();
        s.insert(v(7));
        live.insert(InstId(0), s);
        let mut slot = HashMap::new();
        slot.insert(v(7), SlotLocation::Register(3));
        let sm = stack_map_at(&sp, &live, &slot);
        assert_eq!(sm.live_refs.len(), 1);
    }
    #[test]
    fn gc_contract_rejects_derived_across_safepoint() {
        let mut sps = SafepointSet::new();
        sps.insert(Safepoint { inst: InstId(5), block: BlockId(0), kind: SafepointKind::Allocation });
        let mut live = HashMap::new();
        let mut s = BTreeSet::new();
        s.insert(v(1));
        live.insert(InstId(5), s);
        let mut derived = HashMap::new();
        derived.insert(InstId(2), vec![DerivedPointer { base: v(1), offset: 8 }]);
        assert!(verify_gc_contract(&sps, &live, &derived).is_err());
    }
    #[test]
    fn gc_contract_ok_without_derived() {
        let mut sps = SafepointSet::new();
        sps.insert(Safepoint { inst: InstId(5), block: BlockId(0), kind: SafepointKind::Call });
        let live = HashMap::new();
        let derived = HashMap::new();
        assert!(verify_gc_contract(&sps, &live, &derived).is_ok());
    }
    #[test]
    fn continuation_serde_roundtrip() {
        let c = Continuation {
            phase: TransferPhase::AfterInstruction,
            pc_block: BlockId(2),
            live_values: [v(1), v(2)].into_iter().collect(),
            env: [(VarId(0), v(9))].into_iter().collect(),
        };
        let bytes = bincode::serialize(&c).unwrap();
        let back: Continuation = bincode::deserialize(&bytes).unwrap();
        assert_eq!(c, back);
    }
    #[test]
    fn safepoint_set_deterministic_order() {
        let mut s = SafepointSet::new();
        s.insert(Safepoint { inst: InstId(9), block: BlockId(0), kind: SafepointKind::Call });
        s.insert(Safepoint { inst: InstId(1), block: BlockId(0), kind: SafepointKind::Allocation });
        let order: Vec<u32> = s.iter().map(|p| p.inst.0).collect();
        assert_eq!(order, vec![1, 9]);
    }
}
