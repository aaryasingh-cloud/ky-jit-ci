//! MSSA D3: Stack Frame / Spill / Safepoints
//!
//! This module provides the frame layout computation for MSSA functions,
//! including spill slot assignment, safepoint emission, and frame size calculation.
//!
//! It is the **machine-state half of the C4 State Reconciliation contract**
//! (BASELINE.md F2): the logical state lives in PC-SSA, the backend decides
//! where each value actually ends up, and this module is the single place
//! that answers "where is value V right now?". Every answer is either a
//! concrete location or an explicit [`FrameBoundsError`] — never a guess,
//! because a guessed location is a corrupted GC root or a lost deopt value.

use crate::backend::mssa::{
    ContKind, ContinuationLink, FuncId, MBlockId, MFunction, MInstId, MOp, MType, MValueId,
    RegClass, Safepoint, SpillSlot, StateId, UnwindInfo,
};
use crate::ir::pcssa::ids::{InstId, ValueId};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// The machine-location vocabulary is owned by `mssa` (it is what
/// `Safepoint::live_values` speaks); this module re-exports it rather than
/// defining a second, subtly different shape.
pub use crate::backend::mssa::{LocKind, MachineLoc};

/// Bytes reserved below the spill area for callee-saved registers.
/// Two GPRs (frame pointer + a spill) on the x86-64 SysV-shaped frames the
/// LLVM backend emits.
pub const CALLEE_SAVED_BYTES: u32 = 16;


/// Liveness at one program point: every value live *into* an instruction,
/// each with the machine location the frame layout assigns it.
///
/// This is the single liveness definition shared by safepoint emission and by
/// the C4 exit state maps in [`super::continuation`], so a value can never be
/// live for one and dead for the other.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Liveness {
    /// Live values with their machine locations.
    pub values: Vec<(ValueId, MachineLoc)>,
    /// The subset of `values` the collector must trace (pointer-typed).
    pub gc_refs: Vec<ValueId>,
}

/// A frame-location that cannot be reconciled (C4 "missing-location
/// handling"). The packager must decline the transfer rather than emit a
/// stack map that points at the wrong slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FrameBoundsError {
    /// The value has no spill slot in this frame.
    NoSpillSlot { value: ValueId },
    /// A stack location outside `[-frame_size, 0)`.
    OutOfFrame { value: ValueId, offset: i32, frame_size: u32 },
    /// A register location that names no register class.
    MissingRegisterClass { value: ValueId },
    /// A GC reference the collector cannot trace from this location: a
    /// pointer in a register class that is not a GPR, or a pointer in a slot
    /// this frame does not own.
    InvalidRootCategory { value: ValueId },
    /// A register location whose class does not match the value's type.
    RegisterClassMismatch { value: ValueId, expected: RegClass, actual: RegClass },
    /// A stack location that names a slot this frame assigned to a *different*
    /// value. The offset can be perfectly in bounds — which is all
    /// [`Self::reconcile`] asks — and still point at bytes that hold something
    /// else, so the resumer would read the wrong value.
    WrongSpillSlot { value: ValueId, offset: i32, slot_end: u32 },
}

impl std::fmt::Display for FrameBoundsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FrameBoundsError::NoSpillSlot { value } => {
                write!(f, "value {} has no spill slot in this frame", value.0)
            }
            FrameBoundsError::OutOfFrame { value, offset, frame_size } => write!(
                f,
                "value {} at frame offset {} is outside the {}-byte frame",
                value.0, offset, frame_size
            ),
            FrameBoundsError::MissingRegisterClass { value } => {
                write!(f, "value {} has a register location with no register class", value.0)
            }
            FrameBoundsError::InvalidRootCategory { value } => write!(
                f,
                "value {} is a GC reference in a location the collector cannot trace",
                value.0
            ),
            FrameBoundsError::RegisterClassMismatch { value, expected, actual } => write!(
                f,
                "value {} wants register class {:?} but the location names {:?}",
                value.0, expected, actual
            ),
            FrameBoundsError::WrongSpillSlot { value, offset, slot_end } => write!(
                f,
                "value {} is placed at frame offset {}, which is not the end of its slot ({})",
                value.0, offset, slot_end
            ),
        }
    }
}

impl std::error::Error for FrameBoundsError {}

// ============================================================================
// Flow-sensitive liveness — the independent half of the C4 machine map
// ============================================================================

/// Backward must-liveness for one MSSA function.
///
/// [`FrameLayout::live_at`] answers "what is live here" from the block's own
/// definitions plus the parameters. That is enough for a single-block
/// function and *not* enough for a real one: a value defined in a dominating
/// block and used after a call is live at the call, and a machine map that
/// omits it hands the collector a frame with an untraced pointer, or the
/// deopt resumer a state with a missing value. Both are exactly the failure
/// C4 exists to prevent.
///
/// This is the independent computation of that set — a standard backward
/// must-analysis over the MSSA CFG, with φ operands attributed to the edge
/// that carries them (so a loop φ's incoming value is live at the end of the
/// back-edge source, not at the top of the loop). It reads only the
/// instructions: never `MFunction::safepoints`, never a `FrameLayout`. That
/// is what makes it usable as a *check* on what the frame layout recorded
/// rather than a restatement of it.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CompleteLiveness {
    /// Values live on entry to each block. Values defined in the block are
    /// never in its own `live_in` (a definition kills).
    live_in: BTreeMap<MBlockId, BTreeSet<ValueId>>,
}

impl CompleteLiveness {
    /// Compute liveness for `mfunc` to a fixpoint.
    ///
    /// Monotone (a may-analysis over a finite lattice), so the iteration
    /// terminates; the bound is `values × blocks` transfers, which for the
    /// functions MSSA carries is a handful of rounds.
    pub fn compute(mfunc: &MFunction) -> Self {
        let mut live_in: BTreeMap<MBlockId, BTreeSet<ValueId>> = BTreeMap::new();
        for block in mfunc.blocks.keys() {
            live_in.insert(*block, BTreeSet::new());
        }

        // Pre-compute the per-block transfer functions once: they do not
        // change between rounds.
        let mut uses = BTreeMap::new();
        let mut defs = BTreeMap::new();
        let mut succs = BTreeMap::new();
        for block in mfunc.blocks.keys() {
            uses.insert(*block, Self::block_uses(mfunc, *block));
            defs.insert(*block, Self::block_defs(mfunc, *block));
            succs.insert(*block, Self::successors(mfunc, *block));
        }

        let mut changed = true;
        while changed {
            changed = false;
            // Reverse block order: a backward analysis converges fastest when
            // successors are visited before predecessors, and `BTreeMap` gives
            // a deterministic order either way.
            let order: Vec<MBlockId> = mfunc.blocks.keys().copied().rev().collect();
            for block in order {
                let mut live_out: BTreeSet<ValueId> = BTreeSet::new();
                for s in succs.get(&block).into_iter().flatten() {
                    if let Some(lin) = live_in.get(s) {
                        live_out.extend(lin.iter().copied());
                    }
                }
                let mut next = uses.get(&block).cloned().unwrap_or_default();
                for v in live_out {
                    if !defs.get(&block).map_or(true, |d| d.contains(&v)) {
                        next.insert(v);
                    }
                }
                let slot = live_in.entry(block).or_default();
                if *slot != next {
                    *slot = next;
                    changed = true;
                }
            }
        }

        CompleteLiveness { live_in }
    }

    /// Values live on entry to `block` (empty for an unknown block).
    pub fn live_in(&self, block: MBlockId) -> &BTreeSet<ValueId> {
        static EMPTY: std::sync::OnceLock<BTreeSet<ValueId>> = std::sync::OnceLock::new();
        self.live_in
            .get(&block)
            .unwrap_or_else(|| EMPTY.get_or_init(BTreeSet::new))
    }

    /// Values live immediately *before* the instruction at `idx` of `block`,
    /// as `(value, type, is-gc-ref)`.
    ///
    /// `live_in[block] ∪ defs(block[0..idx])`. `live_in` already excludes
    /// everything the block defines, so the two sets are disjoint and the
    /// union is exactly the values a use at that point can reach. It is an
    /// over-approximation in one direction only: a value used *after* `idx`
    /// (by the terminator or a successor's φ) is still reported. Extra stack
    /// map entries cost a few bytes; a missing one costs the heap.
    pub fn live_before(
        &self,
        mfunc: &MFunction,
        block: MBlockId,
        idx: usize,
    ) -> Vec<(ValueId, MType, bool)> {
        let mut out: BTreeMap<ValueId, (MType, bool)> = BTreeMap::new();
        for v in self.live_in(block) {
            out.insert(*v, Self::value_shape(mfunc, *v));
        }
        if let Some(inst_ids) = mfunc.blocks.get(&block) {
            for &prev_id in inst_ids.iter().take(idx) {
                let Some(inst) = mfunc.insts.get(&prev_id) else {
                    continue;
                };
                if let Some(def) = mfunc.defs(prev_id).first() {
                    out.insert(ValueId(def.0), (inst.ty, inst.ty == MType::Ptr));
                }
            }
        }
        out.into_iter()
            .map(|(v, (ty, gc))| (v, ty, gc))
            .collect()
    }

    /// The type of a logical value: its defining instruction's type, else its
    /// parameter type, else `I64` (the same fallback
    /// [`super::continuation::value_type`] uses, so the two never disagree).
    fn value_shape(mfunc: &MFunction, value: ValueId) -> (MType, bool) {
        if let Some(inst) = mfunc.insts.get(&MInstId(value.0)) {
            return (inst.ty, inst.ty == MType::Ptr);
        }
        if let Some((_, ty)) = mfunc.params.iter().find(|(v, _)| v.0 == value.0) {
            return (*ty, *ty == MType::Ptr);
        }
        (MType::I64, false)
    }

    /// Values defined by the instructions of `block` (φ definitions included:
    /// a φ is defined at the top of its own block).
    fn block_defs(mfunc: &MFunction, block: MBlockId) -> BTreeSet<ValueId> {
        let mut out = BTreeSet::new();
        for inst_id in mfunc.blocks.get(&block).into_iter().flatten() {
            for def in mfunc.defs(*inst_id) {
                out.insert(ValueId(def.0));
            }
        }
        out
    }

    /// Upward-exposed uses of `block`: operands used before any definition in
    /// the block reaches them, plus the φ operands whose edge *source* is
    /// this block (those are used at the end of the block, where every one of
    /// its definitions is already available).
    fn block_uses(mfunc: &MFunction, block: MBlockId) -> BTreeSet<ValueId> {
        let mut defined = Self::block_defs(mfunc, block);
        // A φ's own definition is available to its operands' block only at the
        // end of that block, which is where the φ operands are evaluated — so
        // start from the block's full definition set, not from nothing.
        let mut out = BTreeSet::new();
        for inst_id in mfunc.blocks.get(&block).into_iter().flatten() {
            for u in mfunc.uses(*inst_id) {
                if !defined.contains(&ValueId(u.0)) {
                    out.insert(ValueId(u.0));
                }
            }
        }
        // φ operands carried by an edge out of this block.
        for inst_ids in mfunc.phis.values() {
            for phi_id in inst_ids {
                let Some(inst) = mfunc.insts.get(phi_id) else {
                    continue;
                };
                if let MOp::Phi { operands, .. } = &inst.op {
                    for (_, (src, v)) in operands {
                        if *src == block && !defined.contains(&ValueId(v.0)) {
                            out.insert(ValueId(v.0));
                        }
                    }
                }
            }
        }
        out
    }

    /// Successor blocks of `block`, from its terminator.
    fn successors(mfunc: &MFunction, block: MBlockId) -> BTreeSet<MBlockId> {
        let mut out = BTreeSet::new();
        let Some(last) = mfunc.blocks.get(&block).and_then(|ids| ids.last()) else {
            return out;
        };
        let Some(inst) = mfunc.insts.get(last) else {
            return out;
        };
        match &inst.op {
            MOp::Br { then, els, .. } => {
                out.insert(*then);
                out.insert(*els);
            }
            MOp::Jump { target } => {
                out.insert(*target);
            }
            MOp::Switch { cases, default, .. } => {
                for (_, b) in cases {
                    out.insert(*b);
                }
                out.insert(*default);
            }
            MOp::TryEnter { body, catch, finally } => {
                out.insert(*body);
                out.insert(*catch);
                if let Some(f) = finally {
                    out.insert(*f);
                }
            }
            _ => {}
        }
        out
    }
}

/// Frame layout for an MSSA function.
/// Computes spill slots, safepoints, and frame size for code generation.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct FrameLayout {
    pub spill_slots: Vec<SpillSlot>,
    pub safepoints: Vec<Safepoint>,
    pub frame_size: u32,
    pub spill_map: HashMap<ValueId, u32>,
    pub gc_ref_offsets: Vec<u32>,
    /// Byte offset of each spill slot from the frame base, indexed by
    /// `slot_id`. Populated by [`FrameLayout::assign_spill_slots`] so that
    /// safepoint liveness and the unwind info agree on one layout.
    pub slot_offsets: Vec<u32>,
    /// Flow-sensitive liveness of the function this layout describes.
    ///
    /// Computed once by [`FrameLayout::assign_spill_slots`] and reused by
    /// [`FrameLayout::live_at`], [`FrameLayout::liveness_at`] and the C4 exit
    /// state maps in [`super::continuation`], so every one of them answers
    /// "what is live here" from the same analysis. It is also what
    /// [`validate_frame`] re-derives independently.
    pub liveness: CompleteLiveness,
}

impl FrameLayout {
    /// Create a new FrameLayout by analyzing the MFunction.
    pub fn new(func: &MFunction) -> Self {
        let mut layout = FrameLayout {
            spill_slots: Vec::new(),
            safepoints: Vec::new(),
            frame_size: 0,
            spill_map: HashMap::new(),
            gc_ref_offsets: Vec::new(),
            slot_offsets: Vec::new(),
            liveness: CompleteLiveness::default(),
        };
        layout.assign_spill_slots(func);
        layout.emit_safepoints(func);
        layout.frame_size = layout.compute_frame_size(func);
        layout
    }

    /// Assign spill slots for values that are not allocated to registers.
    /// This assigns spill slots to all SSA values that are live across
    /// safepoints, calls, or have their address taken.
    ///
    /// Liveness is computed here from the function itself, not read from
    /// `func.safepoints`: `FrameLayout::new` assigns slots *before* it emits
    /// safepoints, so reading the (still empty) vector would leave every value
    /// live across a call without a slot — including live GC references, which
    /// then have no frame offset for the collector to trace.
    pub fn assign_spill_slots(&mut self, func: &MFunction) {
        // Liveness first: the spill-slot set is derived from it, and deriving
        // it once here means `live_at`, `liveness_at` and the C4 exit state
        // maps all read the same analysis instead of recomputing (and possibly
        // disagreeing).
        self.liveness = CompleteLiveness::compute(func);

        // Collect all values that need spill slots:
        // - Values live at safepoints
        // - Values used by calls (arguments, return values)
        // - Values whose address is taken (AddrOf)
        let mut needs_spill: BTreeMap<MValueId, MType> = BTreeMap::new();

        // Values live at the safepoints this layout is about to emit.
        for (block_id, idx, _inst) in Self::safepoint_sites(func) {
            for (value, ty, _is_gc_ref) in Self::live_at_with(func, &self.liveness, block_id, idx) {
                needs_spill.insert(MValueId(value.0), ty);
            }
        }

        // Values used by calls (arguments and return)
        for inst in func.insts.values() {
            if let MOp::Call { args, ret, .. } = &inst.op {
                for arg in args {
                    if let Some(def_inst) = func.insts.get(&MInstId(arg.0)) {
                        needs_spill.insert(*arg, def_inst.ty);
                    }
                }
                if *ret != MType::Void {
                    // Return value will be defined by the call itself
                    needs_spill.insert(MValueId(inst.id.0), *ret);
                }
            }
            // Values whose address is taken
            if let MOp::AddrOf { obj } = &inst.op {
                if let Some(def_inst) = func.insts.get(&MInstId(obj.0)) {
                    needs_spill.insert(*obj, def_inst.ty);
                }
            }
        }

        // Assign spill slots in deterministic order (by MValueId), recording
        // the byte offset of each slot so every later consumer (safepoint
        // liveness, unwind info, the C4 packager) reads one layout.
        let mut offset = 0u32;
        let mut slot_id = 0;
        for (v, ty) in needs_spill {
            let slot = SpillSlot::new(slot_id, ty);
            offset = (offset + slot.alignment - 1) & !(slot.alignment - 1);
            self.slot_offsets.push(offset);
            offset += slot.size;
            self.spill_map.insert(ValueId(v.0), slot_id);
            self.spill_slots.push(slot);
            slot_id += 1;
        }
    }

    /// Every instruction of `func` that must carry a safepoint, as
/// `(block, index-in-block, instruction)`.
    ///
    /// A safepoint is never dropped here: the poll sites (calls, traps, deopts,
    /// guards, loop back edges) are a GC contract, and removing one would let
    /// the collector move a root the native frame still points at.
    pub fn safepoint_sites(func: &MFunction) -> Vec<(MBlockId, usize, MInstId)> {
        let mut sites = Vec::new();
        for (block_id, inst_ids) in &func.blocks {
            for (idx, &inst_id) in inst_ids.iter().enumerate() {
                let Some(inst) = func.insts.get(&inst_id) else {
                    continue;
                };
                let needs_safepoint = matches!(
                    &inst.op,
                    MOp::Call { .. } | MOp::Trap { .. } | MOp::Deopt { .. } | MOp::Guard { .. }
                ) || (matches!(&inst.op, MOp::Safepoint { .. }) && idx + 1 < inst_ids.len());

                // Also add safepoint at loop backedges (Jump to a predecessor)
                let is_loop_backedge =
                    matches!(&inst.op, MOp::Jump { target } if Self::is_backedge(func, *block_id, *target));

                if needs_safepoint || is_loop_backedge {
                    sites.push((*block_id, idx, inst_id));
                }
            }
        }
        sites
    }

    /// Values live *into* the instruction at `idx` of `block_id`, as
    /// `(value, type, is-gc-ref)` and without machine locations.
    ///
    /// **Flow-sensitive.** The set is `live_in[block] \u{222a} defs(block[0..idx]) \u{222a}
    /// params`, where `live_in` comes from [`CompleteLiveness`] \u{2014} a real
    /// backward must-analysis over the CFG. The previous block-local version
    /// (`defs(block[0..idx]) \u{222a} params`) silently dropped every value defined
    /// in a dominating block, so a pointer live across a call had no stack map
    /// entry and a deopt value live across a branch had no machine location.
    /// Both are C4 failures, and both are now impossible to express.
    ///
    /// Still conservative in the same direction as before: a value used only
    /// *after* `idx` is reported, and parameters are reported everywhere.
    /// Over-approximating costs a few extra stack map entries;
    /// under-approximating loses a live value at a transfer.
    pub fn live_at(func: &MFunction, block_id: MBlockId, idx: usize) -> Vec<(ValueId, MType, bool)> {
        Self::live_at_with(func, &CompleteLiveness::compute(func), block_id, idx)
    }

    /// [`FrameLayout::live_at`] against a pre-computed liveness analysis.
    ///
    /// The layout itself always uses this form (it computes the analysis once
    /// in [`FrameLayout::assign_spill_slots`]); the static
    /// [`FrameLayout::live_at`] remains for callers that have no layout.
    pub fn live_at_with(
        func: &MFunction,
        liveness: &CompleteLiveness,
        block_id: MBlockId,
        idx: usize,
    ) -> Vec<(ValueId, MType, bool)> {
        let mut out: BTreeMap<ValueId, (MType, bool)> = BTreeMap::new();

        // Everything live on entry to the block: values defined in
        // predecessors and still needed here.
        for (value, ty, is_gc_ref) in liveness.live_before(func, block_id, idx) {
            out.insert(value, (ty, is_gc_ref));
        }

        // Values defined earlier in this block.
        if let Some(inst_ids) = func.blocks.get(&block_id) {
            for &prev_id in inst_ids.iter().take(idx) {
                let Some(prev_inst) = func.insts.get(&prev_id) else {
                    continue;
                };
                let defs = func.defs(prev_id);
                let Some(def) = defs.first() else {
                    continue;
                };
                out.insert(ValueId(def.0), (prev_inst.ty, prev_inst.ty == MType::Ptr));
            }
        }

        // Parameters are live everywhere in the function.
        for (param_v, param_ty) in &func.params {
            out.insert(ValueId(param_v.0), (*param_ty, *param_ty == MType::Ptr));
        }

        out.into_iter()
            .map(|(v, (ty, gc))| (v, ty, gc))
            .collect()
    }

    /// Emit safepoints at every call, allocation, loop poll, and deopt point.
    /// This populates the `safepoints` vector with live GC refs and live values.
    pub fn emit_safepoints(&mut self, func: &MFunction) {
        for (block_id, idx, inst_id) in Self::safepoint_sites(func) {
            let live = self.liveness_at(func, block_id, idx);
            self.safepoints.push(Safepoint {
                inst_id: InstId(inst_id.0),
                live_gc_refs: live.gc_refs,
                live_values: live.values,
            });
        }
    }

    /// Liveness at the instruction at index `idx` of `block_id`, with the
    /// machine location the frame layout assigns each live value.
    ///
    /// This is the location-bearing form of [`FrameLayout::live_at`]; both read
    /// the same set of values, so a value can never be live for one and dead
    /// for the other.
    pub fn liveness_at(&self, func: &MFunction, block_id: MBlockId, idx: usize) -> Liveness {
        let mut out = Liveness::default();
        for (value, ty, is_gc_ref) in Self::live_at_with(func, &self.liveness, block_id, idx) {
            out.values.push((value, self.location_of(MValueId(value.0), ty)));
            if is_gc_ref {
                out.gc_refs.push(value);
            }
        }
        out
    }

    /// Machine location of `value`: its spill slot when it has one, otherwise
    /// a register of the value's class.
    /// Machine location of `value`: its spill slot when it has one, otherwise
    /// a register of the value's class.
    ///
    /// This is the frame's answer to "where does this value live right now",
    /// and it is the only place that answer is computed — safepoint liveness,
    /// the C4 exit state maps and the unwind info all read it, so they cannot
    /// disagree about a value's location.
    pub fn location_of(&self, value: MValueId, ty: MType) -> MachineLoc {
        match self.spill_offset(ValueId(value.0)) {
            Some(offset) => MachineLoc::stack(offset),
            None => MachineLoc::reg(ty.reg_class()),
        }
    }

    /// Frame offset of `value`'s spill slot — negative, i.e. below the frame
    /// pointer — or `None` when the value is not spilled.
    pub fn spill_offset(&self, value: ValueId) -> Option<i32> {
        let slot_idx = *self.spill_map.get(&value)?;
        let base = *self.slot_offsets.get(slot_idx as usize)?;
        let size = self.spill_slots.get(slot_idx as usize)?.size;
        Some(-((base + size) as i32))
    }

    /// Byte offset of `value`'s spill slot from the frame base — the
    /// non-negative form [`UnwindInfo::spill_map`] and
    /// [`UnwindInfo::gc_ref_offsets`] use.
    ///
    /// [`Self::spill_offset`] returns the *same slot* in the negative
    /// below-the-frame-pointer form that [`Self::location_of`] and
    /// [`Self::reconcile`] use. The two forms differ by `slot_size`, so a
    /// consumer that mixes them reads the wrong end of the frame; the
    /// conversion therefore lives here instead of in every caller.
    pub fn slot_base(&self, value: ValueId) -> Option<u32> {
        let slot_idx = *self.spill_map.get(&value)?;
        self.slot_offsets.get(slot_idx as usize).copied()
    }

    /// Reconcile one machine location against this frame (C4).
    ///
    /// Returns the location unchanged when the frame can actually describe
    /// it, or the precise reason it cannot. A caller that gets `Err` must
    /// decline the transfer — emitting the location anyway would hand the
    /// collector or the deopt resumer a slot that does not hold the value.
    pub fn reconcile(
        &self,
        value: ValueId,
        ty: MType,
        loc: &MachineLoc,
    ) -> Result<MachineLoc, FrameBoundsError> {
        match loc.kind {
            LocKind::Reg => {
                let class = loc
                    .reg
                    .ok_or(FrameBoundsError::MissingRegisterClass { value })?;
                // The GC check comes first: a pointer in a non-GPR is not a
                // traceable root whatever else is wrong with the location, and
                // that is the failure that corrupts the heap.
                if ty == MType::Ptr && class != RegClass::Gpr {
                    return Err(FrameBoundsError::InvalidRootCategory { value });
                }
                if class != ty.reg_class() && class != RegClass::Stack {
                    return Err(FrameBoundsError::RegisterClassMismatch {
                        value,
                        expected: ty.reg_class(),
                        actual: class,
                    });
                }
                Ok(*loc)
            }
            LocKind::Stack => {
                let offset = loc.offset.ok_or(FrameBoundsError::OutOfFrame {
                    value,
                    offset: 0,
                    frame_size: self.frame_size,
                })?;
                if offset >= 0 || (-offset as u32) > self.frame_size {
                    return Err(FrameBoundsError::OutOfFrame {
                        value,
                        offset,
                        frame_size: self.frame_size,
                    });
                }
                if ty == MType::Ptr {
                    // A pointer in the frame is only traceable when the slot
                    // it names is one this frame owns.
                    let slot_idx = self
                        .spill_map
                        .get(&value)
                        .ok_or(FrameBoundsError::NoSpillSlot { value })?;
                    let base = self
                        .slot_offsets
                        .get(*slot_idx as usize)
                        .ok_or(FrameBoundsError::NoSpillSlot { value })?;
                    let size = self
                        .spill_slots
                        .get(*slot_idx as usize)
                        .ok_or(FrameBoundsError::NoSpillSlot { value })?
                        .size;
                    if *base + size != (-offset) as u32 {
                        return Err(FrameBoundsError::InvalidRootCategory { value });
                    }
                }
                Ok(*loc)
            }
            LocKind::Const => Ok(*loc),
        }
    }

    /// The full D3 admissibility answer for one machine location.
    ///
    /// [`Self::reconcile`] is the *permissive* half: it answers "can this
    /// frame describe a location of this shape at all?". That is the right
    /// question for a producer filling a map, where refusing a location only
    /// means the value is recorded as unresolved and the exit is declined.
    ///
    /// The contract gate needs the stricter question — "is this location
    /// actually *correct* for this value?" — and two obligations are not
    /// expressible in `reconcile` without changing what producers record:
    ///
    /// 1. **A pointer is never a constant.** `reconcile` accepts
    ///    `LocKind::Const` for every type, which is right for a scalar (the
    ///    receiver knows a constant's value, so it needs no machine location)
    ///    and wrong for a GC reference: the collector walks registers and
    ///    stack slots, and a constant has no address to walk. The crate-wide
    ///    checker (`verify::stackmaps::verify_stack_map_coverage`) already
    ///    refuses this; leaving the D3 gate silent about it meant the two
    ///    independent checkers disagreed, and the looser one was the one a
    ///    backend calls before emitting a stack map.
    /// 2. **A stack location names a real slot.** `reconcile` bounds-checks a
    ///    stack offset against the frame but, outside the pointer case, never
    ///    asks whether the value has a slot there. A map could place value V
    ///    at `-8` when V has no slot at all: in bounds, so accepted, and the
    ///    resumer would read whatever happens to live at that offset.
    ///
    /// Both hold for every location the frame itself produces
    /// ([`Self::location_of`] emits stack-or-register and only for spilled
    /// values), so adding them here rejects nothing a producer builds — it
    /// only rejects a hand-edited or drifted map. That is the point: the gate
    /// is the last place a defect can be caught before emission.
    pub fn location_is_describable(
        &self,
        value: ValueId,
        ty: MType,
        loc: &MachineLoc,
    ) -> Result<(), FrameBoundsError> {
        self.reconcile(value, ty, loc)?;

        if ty == MType::Ptr && loc.kind == LocKind::Const {
            return Err(FrameBoundsError::InvalidRootCategory { value });
        }

        if loc.kind == LocKind::Stack {
            let offset = loc
                .offset
                .ok_or(FrameBoundsError::OutOfFrame { value, offset: 0, frame_size: self.frame_size })?;
            let slot_idx = self
                .spill_map
                .get(&value)
                .ok_or(FrameBoundsError::NoSpillSlot { value })?;
            let base = *self
                .slot_offsets
                .get(*slot_idx as usize)
                .ok_or(FrameBoundsError::NoSpillSlot { value })?;
            let size = self
                .spill_slots
                .get(*slot_idx as usize)
                .ok_or(FrameBoundsError::NoSpillSlot { value })?
                .size;
            let slot_end = base + size;
            if slot_end != (-offset) as u32 {
                return Err(FrameBoundsError::WrongSpillSlot {
                    value,
                    offset,
                    slot_end,
                });
            }
        }

        Ok(())
    }

    /// Check if a jump target is a backedge (loop).
    fn is_backedge(func: &MFunction, from: MBlockId, to: MBlockId) -> bool {
        // Simplified: a backedge is a jump to a block with a lower ID
        // In a real implementation, this would use dominator analysis
        to.0 < from.0
    }

    /// Compute the total frame size including spill slots, GC refs, and callee-saved area.
    fn compute_frame_size(&mut self, func: &MFunction) -> u32 {
        let mut frame_size = 0u32;

        // Spill slots layout
        for slot in &self.spill_slots {
            frame_size = (frame_size + slot.alignment - 1) & !(slot.alignment - 1);
            frame_size += slot.size;
        }

        self.collect_gc_ref_offsets();

        // Add callee-saved area
        frame_size = (frame_size + 15) & !15;
        frame_size += CALLEE_SAVED_BYTES;

        frame_size
    }

    /// One frame offset per distinct spill slot that holds a live GC reference
    /// at some safepoint.
    ///
    /// Deduplicated and sorted: the collector needs the *set* of pointer slots
    /// in the frame, not one entry per (safepoint, ref) pair. The previous
    /// implementation pushed `frame_size` once per pair, which described a
    /// slot that does not exist and would have made the collector trace
    /// whatever happens to live at the end of the frame.
    fn collect_gc_ref_offsets(&mut self) {
        let mut offsets: Vec<u32> = Vec::new();
        for sp in &self.safepoints {
            for v in &sp.live_gc_refs {
                let Some(&slot_idx) = self.spill_map.get(v) else {
                    continue;
                };
                let Some(slot) = self.spill_slots.get(slot_idx as usize) else {
                    continue;
                };
                if slot.mtype != MType::Ptr {
                    continue;
                }
                if let Some(&off) = self.slot_offsets.get(slot_idx as usize) {
                    if !offsets.contains(&off) {
                        offsets.push(off);
                    }
                }
            }
        }
        offsets.sort_unstable();
        self.gc_ref_offsets = offsets;
    }

    /// Get the frame size.
    pub fn frame_size(&self) -> u32 {
        self.frame_size
    }

    /// Build unwind information for this function.
    ///
    /// `spill_map` maps each spilled value to its **frame offset** (not its
    /// slot id) and `gc_ref_offsets` lists the frame offsets of the pointer
    /// slots, so a resumer reading the unwind info can find every value
    /// without re-deriving the layout.
    ///
    /// Both use the non-negative from-the-frame-base form
    /// ([`Self::slot_base`]), which is what the unsigned fields of
    /// [`UnwindInfo`] can hold; the negative form a `MachineLoc::stack`
    /// carries is the same slot, converted by [`Self::spill_offset`].
    pub fn build_unwind_info(&self, func: &MFunction, func_id: FuncId) -> UnwindInfo {
        let mut spill_map = HashMap::new();
        for (value, &slot_idx) in &self.spill_map {
            if let Some(&off) = self.slot_offsets.get(slot_idx as usize) {
                spill_map.insert(*value, off);
            }
        }

        UnwindInfo {
            func_id,
            frame_size: self.frame_size,
            spill_map,
            gc_ref_offsets: self.gc_ref_offsets.clone(),
            continuation_links: func.continuation_links.clone(),
        }
    }
}

// ============================================================================
// D3 contract validation — the independent check on the machine-state half
// ============================================================================

/// Why an MSSA frame / spill / safepoint set is not admissible.
///
/// Every variant names a defect a backend could otherwise emit silently: a
/// dropped poll site, a machine map the frame cannot describe, a spill table
/// that does not match the frame it claims to lay out. There is deliberately
/// no "repaired" or "approximate" outcome — [`validate_frame`] either accepts
/// the layout or says precisely what is wrong with it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FrameContractError {
    /// A poll site (call, trap, deopt, guard, loop back edge, explicit
    /// `MOp::Safepoint`) has no safepoint record. The collector can move a
    /// root the native frame still points at.
    SafepointSiteDropped { inst: MInstId },
    /// A safepoint record names an instruction that is not a poll site.
    SafepointNotASite { inst: MInstId },
    /// Two safepoint records for the same instruction.
    DuplicateSafepoint { inst: MInstId },
    /// A value live at a safepoint has no machine location — the C4
    /// "missing-location" case. The transfer must be declined.
    MissingLocation { inst: MInstId, value: ValueId },
    /// Two different locations for the same value at one safepoint.
    DuplicateLocation { inst: MInstId, value: ValueId },
    /// A live GC reference with no machine location at all.
    GcRefMissingLocation { inst: MInstId, value: ValueId },
    /// A live value the flow-sensitive analysis reaches but the recorded map
    /// omits. This is the C4 completeness failure: the map is not the machine
    /// state the instruction actually saw.
    IncompleteMachineMap { inst: MInstId, missing: Vec<ValueId> },
    /// An operand of the safepoint's own instruction has no location. The
    /// instruction is about to consume it, so it is live by construction.
    MissingLiveOperand { inst: MInstId, value: ValueId },
    /// A location the frame cannot describe (out of frame, no register class,
    /// a pointer the collector cannot trace, a register class that does not
    /// match the value's type).
    FrameBoundsViolation {
        inst: MInstId,
        value: ValueId,
        source: FrameBoundsError,
    },
    /// `slot_offsets` and `spill_slots` disagree in length.
    SlotOffsetCountMismatch { slots: usize, offsets: usize },
    /// Spill slot ids are not the dense sequence `0..n`.
    SlotIdNotDense { slot_id: u32, expected: u32 },
    /// Two spill slots claim overlapping bytes of the frame.
    SlotOverlap { first: u32, second: u32 },
    /// A spill slot's offset is not aligned to the slot's own alignment.
    SlotMisaligned { slot_id: u32, offset: u32, alignment: u32 },
    /// `spill_map` names a slot id that does not exist.
    SpillMapUnknownSlot { value: ValueId, slot_id: u32 },
    /// A value's spill slot type does not match the value's own type, so the
    /// slot cannot hold it.
    SpillSlotTypeMismatch { value: ValueId, slot: MType, actual: MType },
    /// The frame is too small for the slots it claims to contain.
    FrameTooSmall { frame_size: u32, needed: u32 },
    /// A pointer live at some safepoint is spilled, but its slot offset is not
    /// in `gc_ref_offsets`, so the collector will not trace it.
    GcRefOffsetMissing { value: ValueId },
    /// A `gc_ref_offsets` entry lies outside the frame.
    GcRefOffsetOutOfFrame { offset: u32, frame_size: u32 },
}

impl std::fmt::Display for FrameContractError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FrameContractError::SafepointSiteDropped { inst } => write!(
                f,
                "poll site at instruction {} has no safepoint record",
                inst.0
            ),
            FrameContractError::SafepointNotASite { inst } => write!(
                f,
                "instruction {} carries a safepoint record but is not a poll site",
                inst.0
            ),
            FrameContractError::DuplicateSafepoint { inst } => {
                write!(f, "instruction {} has two safepoint records", inst.0)
            }
            FrameContractError::MissingLocation { inst, value } => write!(
                f,
                "safepoint at {} has no machine location for live value {}",
                inst.0, value.0
            ),
            FrameContractError::DuplicateLocation { inst, value } => write!(
                f,
                "safepoint at {} gives value {} two machine locations",
                inst.0, value.0
            ),
            FrameContractError::GcRefMissingLocation { inst, value } => write!(
                f,
                "safepoint at {} has no machine location for live GC reference {}",
                inst.0, value.0
            ),
            FrameContractError::IncompleteMachineMap { inst, missing } => write!(
                f,
                "safepoint at {} omits {} live value(s) the frame analysis reaches",
                inst.0,
                missing.len()
            ),
            FrameContractError::MissingLiveOperand { inst, value } => write!(
                f,
                "safepoint at {} has no location for its own operand {}",
                inst.0, value.0
            ),
            FrameContractError::FrameBoundsViolation { inst, value, source } => write!(
                f,
                "safepoint at {} places value {} somewhere the frame cannot describe: {}",
                inst.0, value.0, source
            ),
            FrameContractError::SlotOffsetCountMismatch { slots, offsets } => write!(
                f,
                "frame has {} spill slots but {} slot offsets",
                slots, offsets
            ),
            FrameContractError::SlotIdNotDense { slot_id, expected } => write!(
                f,
                "spill slot id {} is not the expected {}",
                slot_id, expected
            ),
            FrameContractError::SlotOverlap { first, second } => {
                write!(f, "spill slots {} and {} overlap", first, second)
            }
            FrameContractError::SlotMisaligned { slot_id, offset, alignment } => write!(
                f,
                "spill slot {} sits at offset {}, not aligned to {}",
                slot_id, offset, alignment
            ),
            FrameContractError::SpillMapUnknownSlot { value, slot_id } => write!(
                f,
                "value {} is mapped to spill slot {}, which does not exist",
                value.0, slot_id
            ),
            FrameContractError::SpillSlotTypeMismatch { value, slot, actual } => write!(
                f,
                "value {} is spilled into a {:?} slot but is a {:?}",
                value.0, slot, actual
            ),
            FrameContractError::FrameTooSmall { frame_size, needed } => write!(
                f,
                "frame is {} bytes but the spill area alone needs {}",
                frame_size, needed
            ),
            FrameContractError::GcRefOffsetMissing { value } => write!(
                f,
                "spilled GC reference {} has no frame offset in gc_ref_offsets",
                value.0
            ),
            FrameContractError::GcRefOffsetOutOfFrame { offset, frame_size } => write!(
                f,
                "gc_ref_offsets entry {} lies outside the {}-byte frame",
                offset, frame_size
            ),
        }
    }
}

impl std::error::Error for FrameContractError {}

/// Validate the frame / spill / safepoint half of the MSSA contract.
///
/// This is the independent correctness check for C4's machine-state half. It
/// re-derives everything it checks from the `MFunction` — the poll sites, the
/// flow-sensitive liveness, the value types — and refuses the layout when the
/// recorded answers disagree. It never repairs anything: a caller that gets
/// `Err` must fall back to the generic path, because emitting the layout
/// anyway would hand the collector a frame with an untraced pointer or the
/// deopt resumer a state with a missing value.
///
/// Both backends call this before they emit a stack map; the Cranelift and
/// LLVM paths share it because they share the `FrameLayout` they are checking.
pub fn validate_frame(mfunc: &MFunction, layout: &FrameLayout) -> Result<(), FrameContractError> {
    // ---- 1. The spill table is a layout, not a list ----------------------
    validate_spill_table(mfunc, layout)?;

    // ---- 2. The frame is big enough for what it claims to hold ----------
    let needed = layout
        .slot_offsets
        .iter()
        .zip(layout.spill_slots.iter())
        .map(|(off, slot)| off + slot.size)
        .max()
        .unwrap_or(0);
    let floor = (needed + 15) & !15;
    let floor = floor.saturating_add(CALLEE_SAVED_BYTES);
    if layout.frame_size < floor {
        return Err(FrameContractError::FrameTooSmall {
            frame_size: layout.frame_size,
            needed: floor,
        });
    }

    // ---- 3. Every poll site has a record, and only poll sites do --------
    let expected: BTreeMap<MInstId, ()> = FrameLayout::safepoint_sites(mfunc)
        .into_iter()
        .map(|(_, _, inst)| (inst, ()))
        .collect();
    let mut recorded: BTreeMap<MInstId, ()> = BTreeMap::new();
    for sp in &layout.safepoints {
        if recorded.insert(sp.inst_id.into(), ()).is_some() {
            return Err(FrameContractError::DuplicateSafepoint {
                inst: sp.inst_id.into(),
            });
        }
    }
    for inst in expected.keys() {
        if !recorded.contains_key(inst) {
            return Err(FrameContractError::SafepointSiteDropped { inst: *inst });
        }
    }
    for inst in recorded.keys() {
        if !expected.contains_key(inst) {
            return Err(FrameContractError::SafepointNotASite { inst: *inst });
        }
    }

    // ---- 4. Every record is a complete, reconcilable machine map --------
    let liveness = CompleteLiveness::compute(mfunc);
    for sp in &layout.safepoints {
        let inst = MInstId(sp.inst_id.0);
        let (block, idx) = site_position(mfunc, inst)?;

        // 4a. No value described twice.
        let mut seen: BTreeSet<ValueId> = BTreeSet::new();
        for (value, _) in &sp.live_values {
            if !seen.insert(*value) {
                return Err(FrameContractError::DuplicateLocation {
                    inst,
                    value: *value,
                });
            }
        }

        // 4b. Every GC reference has a location.
        for value in &sp.live_gc_refs {
            if !seen.contains(value) {
                return Err(FrameContractError::GcRefMissingLocation {
                    inst,
                    value: *value,
                });
            }
        }

        // 4c. C4 completeness: the flow-sensitive analysis is the reference.
        //     Anything it reaches that the record omits is a value the
        //     collector or the resumer will not find.
        let mut missing: Vec<ValueId> = Vec::new();
        for (value, _, _) in liveness.live_before(mfunc, block, idx) {
            if !seen.contains(&value) {
                missing.push(value);
            }
        }
        if !missing.is_empty() {
            return Err(FrameContractError::IncompleteMachineMap { inst, missing });
        }

        // 4d. The instruction's own operands are live by construction.
        for used in mfunc.uses(inst) {
            let value = ValueId(used.0);
            if !seen.contains(&value) {
                return Err(FrameContractError::MissingLiveOperand { inst, value });
            }
        }

        // 4e. Every recorded location is one this frame can actually describe,
        //     and describes *this value*: a pointer is never a constant (the
        //     collector has no address to trace) and a stack location names a
        //     slot this frame really assigned.
        for (value, loc) in &sp.live_values {
            let ty = value_type_of(mfunc, *value);
            layout
                .location_is_describable(*value, ty, loc)
                .map_err(|source| FrameContractError::FrameBoundsViolation {
                    inst,
                    value: *value,
                    source,
                })?;
        }
    }

    // ---- 5. The collector can find every spilled pointer ----------------
    let mut expected_gc: BTreeSet<u32> = BTreeSet::new();
    for sp in &layout.safepoints {
        for value in &sp.live_gc_refs {
            let Some(&slot_idx) = layout.spill_map.get(value) else {
                continue;
            };
            let Some(slot) = layout.spill_slots.get(slot_idx as usize) else {
                continue;
            };
            if slot.mtype != MType::Ptr {
                continue;
            }
            if let Some(&off) = layout.slot_offsets.get(slot_idx as usize) {
                expected_gc.insert(off);
            }
        }
    }
    for off in &layout.gc_ref_offsets {
        if *off >= layout.frame_size {
            return Err(FrameContractError::GcRefOffsetOutOfFrame {
                offset: *off,
                frame_size: layout.frame_size,
            });
        }
    }
    let recorded_gc: BTreeSet<u32> = layout.gc_ref_offsets.iter().copied().collect();
    for off in &expected_gc {
        if !recorded_gc.contains(off) {
            // Report the first value that needed it.
            let value = layout
                .spill_map
                .iter()
                .find(|(_, &slot)| {
                    layout
                        .slot_offsets
                        .get(slot as usize)
                        .copied()
                        .unwrap_or(u32::MAX)
                        == *off
                })
                .map(|(v, _)| *v)
                .unwrap_or(ValueId(0));
            return Err(FrameContractError::GcRefOffsetMissing { value });
        }
    }

    Ok(())
}

/// The spill table is a real layout: dense slot ids, aligned non-overlapping
/// ranges, and a `spill_map` that names slots which exist and can hold the
/// value they are mapped from.
fn validate_spill_table(mfunc: &MFunction, layout: &FrameLayout) -> Result<(), FrameContractError> {
    if layout.slot_offsets.len() != layout.spill_slots.len() {
        return Err(FrameContractError::SlotOffsetCountMismatch {
            slots: layout.spill_slots.len(),
            offsets: layout.slot_offsets.len(),
        });
    }

    let mut cursor = 0u32;
    for (idx, slot) in layout.spill_slots.iter().enumerate() {
        if slot.slot_id != idx as u32 {
            return Err(FrameContractError::SlotIdNotDense {
                slot_id: slot.slot_id,
                expected: idx as u32,
            });
        }
        let off = layout.slot_offsets[idx];
        if off % slot.alignment != 0 {
            return Err(FrameContractError::SlotMisaligned {
                slot_id: slot.slot_id,
                offset: off,
                alignment: slot.alignment,
            });
        }
        if off < cursor {
            return Err(FrameContractError::SlotOverlap {
                first: idx.saturating_sub(1) as u32,
                second: slot.slot_id,
            });
        }
        cursor = off + slot.size;
    }

    for (value, &slot_idx) in &layout.spill_map {
        let Some(slot) = layout.spill_slots.get(slot_idx as usize) else {
            return Err(FrameContractError::SpillMapUnknownSlot {
                value: *value,
                slot_id: slot_idx,
            });
        };
        let ty = value_type_of(mfunc, *value);
        if slot.mtype != ty {
            return Err(FrameContractError::SpillSlotTypeMismatch {
                value: *value,
                slot: slot.mtype,
                actual: ty,
            });
        }
    }

    Ok(())
}

/// `(block, index-in-block)` of `inst`, or an error naming the instruction.
fn site_position(mfunc: &MFunction, inst: MInstId) -> Result<(MBlockId, usize), FrameContractError> {
    for (block, inst_ids) in &mfunc.blocks {
        if let Some(idx) = inst_ids.iter().position(|&i| i == inst) {
            return Ok((*block, idx));
        }
    }
    Err(FrameContractError::SafepointNotASite { inst })
}

/// The MSSA type of a logical value: its defining instruction's type, else its
/// parameter type, else `I64` — the same fallback
/// [`super::continuation::value_type`] uses.
pub fn value_type_of(mfunc: &MFunction, value: ValueId) -> MType {
    if let Some(inst) = mfunc.insts.get(&MInstId(value.0)) {
        return inst.ty;
    }
    mfunc
        .params
        .iter()
        .find(|(v, _)| v.0 == value.0)
        .map(|(_, t)| *t)
        .unwrap_or(MType::I64)
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::mssa::{MFunction, MType, MValueId, RegClass, StateId, ContKind, ContinuationLink};
    use crate::ir::pcssa::ids::{EdgeId, InstId, ValueId};
    use std::collections::BTreeMap;

    fn make_test_mfunc() -> MFunction {
        let mut f = MFunction::new(MType::I64);
        f.params.push((MValueId(100), MType::Ptr));
        f.params.push((MValueId(101), MType::F64));
        f
    }

    #[test]
    fn test_spill_slot_assignment() {
        let mut f = make_test_mfunc();
        let entry = f.entry;
        let b1 = f.add_block();

        // Add some instructions
        let l = f.add_inst(entry, MOp::Load { ty: MType::F64, addr: MValueId(100), offset: 8 }, MType::F64);
        let a = f.add_inst(entry, MOp::Add { ty: MType::F64, a: MValueId(l.0), b: MValueId(101) }, MType::F64);
        let call = f.add_inst(entry, MOp::Call { target: MValueId(200), args: vec![MValueId(a.0)], ret: MType::I64 }, MType::I64);
        let ret = f.add_inst(entry, MOp::Ret { val: Some(MValueId(call.0)) }, MType::I64);

        // Add a safepoint at the call (using ValueId for PC-SSA compatibility)
        f.safepoints.push(Safepoint {
            inst_id: InstId(call.0),
            live_gc_refs: vec![ValueId(100)],
            live_values: vec![
                (ValueId(100), MachineLoc::reg(RegClass::Gpr)),
                (ValueId(l.0), MachineLoc::reg(RegClass::Fpr)),
                (ValueId(a.0), MachineLoc::reg(RegClass::Fpr)),
            ],
        });

        // Create FrameLayout and assign spill slots
        let layout = FrameLayout::new(&f);

        // Should have spill slots for values live at safepoint
        assert!(!layout.spill_slots.is_empty(), "Should have spill slots for live values");

        // Check that spill slots have correct types
        for slot in &layout.spill_slots {
            assert!(slot.size > 0, "Spill slot size should be > 0");
            assert!(slot.alignment > 0, "Spill slot alignment should be > 0");
            assert_eq!(slot.alignment, slot.size.min(16), "Alignment should be min(size, 16)");
        }

        // Check spill map has entries
        assert!(!layout.spill_map.is_empty(), "Spill map should have entries");
    }

    #[test]
    fn test_safepoint_at_call() {
        let mut f = make_test_mfunc();
        let entry = f.entry;

        let l = f.add_inst(entry, MOp::Load { ty: MType::F64, addr: MValueId(100), offset: 8 }, MType::F64);
        let call = f.add_inst(entry, MOp::Call { target: MValueId(200), args: vec![MValueId(l.0)], ret: MType::I64 }, MType::I64);
        let ret = f.add_inst(entry, MOp::Ret { val: Some(MValueId(call.0)) }, MType::I64);

        // Create FrameLayout (which emits safepoints)
        let layout = FrameLayout::new(&f);

        // Should have a safepoint at the call instruction
        assert_eq!(layout.safepoints.len(), 1, "Should have exactly one safepoint at call");
        let sp = &layout.safepoints[0];
        assert_eq!(sp.inst_id, InstId(call.0), "Safepoint should be at call instruction");
        assert!(!sp.live_gc_refs.is_empty(), "Should have live GC refs at call");
        assert!(!sp.live_values.is_empty(), "Should have live values at call");

        // Check that the parameter (Ptr) is in live_gc_refs (as ValueId)
        assert!(sp.live_gc_refs.contains(&ValueId(100)), "Parameter Ptr should be live GC ref");
    }

    #[test]
    fn test_safepoint_at_loop_poll() {
        let mut f = MFunction::new(MType::I64);
        let entry = f.entry;
        let loop_header = f.add_block();
        let loop_body = f.add_block();

        f.params.push((MValueId(100), MType::I64));

        // Entry: jump to loop header
        let j1 = f.add_inst(entry, MOp::Jump { target: loop_header }, MType::Void);

        // Loop header: phi, icmp, branch
        let mut phi_ops = BTreeMap::new();
        phi_ops.insert(EdgeId(0), (entry, MValueId(100)));
        phi_ops.insert(EdgeId(1), (loop_body, MValueId(200)));
        let phi = f.add_inst(loop_header, MOp::Phi { block: loop_header, operands: phi_ops }, MType::I64);
        let cmp = f.add_inst(loop_header, MOp::ICmp { op: crate::backend::mssa::CmpOp::Lt, ty: MType::I64, a: MValueId(phi.0), b: MValueId(101) }, MType::I8);
        let br = f.add_inst(loop_header, MOp::Br { cond: MValueId(cmp.0), then: loop_body, els: entry }, MType::Void);

        // Loop body: add, jump back to header (backedge)
        let add = f.add_inst(loop_body, MOp::Add { ty: MType::I64, a: MValueId(phi.0), b: MValueId(102) }, MType::I64);
        let j2 = f.add_inst(loop_body, MOp::Jump { target: loop_header }, MType::Void);

        // Create FrameLayout (which emits safepoints)
        let layout = FrameLayout::new(&f);

        // Should have a safepoint at the loop backedge (jump from loop_body to loop_header)
        let backedge_safepoints: Vec<_> = layout.safepoints.iter().filter(|sp| sp.inst_id == InstId(j2.0)).collect();
        assert_eq!(backedge_safepoints.len(), 1, "Should have safepoint at loop backedge");
    }

    #[test]
    fn test_unwind_info_frame_size() {
        let mut f = make_test_mfunc();
        let entry = f.entry;

        let l = f.add_inst(entry, MOp::Load { ty: MType::F64, addr: MValueId(100), offset: 8 }, MType::F64);
        let call = f.add_inst(entry, MOp::Call { target: MValueId(200), args: vec![MValueId(l.0)], ret: MType::I64 }, MType::I64);
        let ret = f.add_inst(entry, MOp::Ret { val: Some(MValueId(call.0)) }, MType::I64);

        // Add safepoint
        f.safepoints.push(Safepoint {
            inst_id: InstId(call.0),
            live_gc_refs: vec![ValueId(100)],
            live_values: vec![
                (ValueId(100), MachineLoc::reg(RegClass::Gpr)),
                (ValueId(l.0), MachineLoc::reg(RegClass::Fpr)),
            ],
        });

        // Add continuation links
        f.continuation_links.push(ContinuationLink {
            from_state: StateId(1),
            to_state: StateId(2),
            kind: ContKind::Normal,
        });
        f.continuation_links.push(ContinuationLink {
            from_state: StateId(2),
            to_state: StateId(3),
            kind: ContKind::Exception,
        });

        // Create FrameLayout
        let layout = FrameLayout::new(&f);

        // Build unwind info
        let unwind = layout.build_unwind_info(&f, FuncId(42));

        // Frame size should include spill slots + callee-saved area
        assert!(unwind.frame_size > 0, "Frame size should be > 0");
        assert!(unwind.frame_size >= 16, "Frame size should include callee-saved area (16 bytes)");

        // Should have continuation links
        assert_eq!(unwind.continuation_links.len(), 2, "Should have 2 continuation links");
        assert_eq!(unwind.continuation_links[0].kind, ContKind::Normal);
        assert_eq!(unwind.continuation_links[1].kind, ContKind::Exception);

        // Should have func_id
        assert_eq!(unwind.func_id, FuncId(42));

        // Frame size in layout should match
        assert_eq!(layout.frame_size(), unwind.frame_size);
    }

    #[test]
    fn test_frame_size_method() {
        let mut f = make_test_mfunc();
        let entry = f.entry;

        let l = f.add_inst(entry, MOp::Load { ty: MType::F64, addr: MValueId(100), offset: 8 }, MType::F64);
        let call = f.add_inst(entry, MOp::Call { target: MValueId(200), args: vec![MValueId(l.0)], ret: MType::I64 }, MType::I64);
        let ret = f.add_inst(entry, MOp::Ret { val: Some(MValueId(call.0)) }, MType::I64);

        f.safepoints.push(Safepoint {
            inst_id: InstId(call.0),
            live_gc_refs: vec![ValueId(100)],
            live_values: vec![
                (ValueId(100), MachineLoc::reg(RegClass::Gpr)),
                (ValueId(l.0), MachineLoc::reg(RegClass::Fpr)),
            ],
        });

        let layout = FrameLayout::new(&f);
        assert!(layout.frame_size() > 0);
        assert_eq!(layout.frame_size(), layout.frame_size);
    }

    // =====================================================================
    // C4 frame reconciliation
    // =====================================================================

    /// A function with one instruction-defined pointer live across a call.
    ///
    /// The pointer is defined by an instruction rather than passed in as a
    /// parameter: only values with a defining instruction get a spill slot
    /// (`assign_spill_slots`), and a GC root the collector can only find in a
    /// register is exactly the case the frame offsets must not claim to
    /// describe.
    fn spill_heavy_mfunc() -> MFunction {
        let mut f = MFunction::new(MType::I64);
        f.params.push((MValueId(100), MType::F64));
        f.params.push((MValueId(101), MType::F64));
        let entry = f.entry;
        let p = f.add_inst(
            entry,
            MOp::Load { ty: MType::Ptr, addr: MValueId(100), offset: 0 },
            MType::Ptr,
        );
        let l = f.add_inst(
            entry,
            MOp::Load { ty: MType::F64, addr: MValueId(p.0), offset: 8 },
            MType::F64,
        );
        let call = f.add_inst(
            entry,
            MOp::Call { target: MValueId(200), args: vec![MValueId(l.0)], ret: MType::I64 },
            MType::I64,
        );
        f.add_inst(entry, MOp::Ret { val: Some(MValueId(call.0)) }, MType::I64);
        f
    }

    #[test]
    fn spill_offsets_are_real_frame_offsets() {
        let f = spill_heavy_mfunc();
        let layout = FrameLayout::new(&f);

        // Slot ids and offsets must agree: slot i lives at slot_offsets[i].
        assert_eq!(layout.slot_offsets.len(), layout.spill_slots.len());
        for (i, slot) in layout.spill_slots.iter().enumerate() {
            assert_eq!(layout.slot_offsets[i] % slot.alignment, 0, "slot {i} is misaligned");
        }

        // Every spilled value resolves to a negative offset inside the frame.
        for value in layout.spill_map.keys() {
            let off = layout.spill_offset(*value).expect("spilled value has an offset");
            assert!(off < 0, "spill offsets are below the frame pointer, got {off}");
            assert!(
                (-off as u32) <= layout.frame_size(),
                "spill offset {off} escapes the {}-byte frame",
                layout.frame_size()
            );
        }
    }

    #[test]
    fn gc_ref_offsets_name_real_pointer_slots() {
        let f = spill_heavy_mfunc();
        let layout = FrameLayout::new(&f);

        // The pointer parameter is live at the call, so its slot is a root.
        assert!(
            !layout.gc_ref_offsets.is_empty(),
            "a live pointer parameter must produce a GC root offset"
        );
        for off in &layout.gc_ref_offsets {
            assert!(
                layout.slot_offsets.contains(off),
                "GC root offset {off} is not a spill slot of this frame"
            );
        }
        // Deduplicated: one offset per distinct slot, not one per safepoint.
        let mut sorted = layout.gc_ref_offsets.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted, layout.gc_ref_offsets, "GC root offsets must be deduplicated");
    }

    #[test]
    fn reconcile_accepts_the_layout_own_locations() {
        let f = spill_heavy_mfunc();
        let layout = FrameLayout::new(&f);

        for sp in &layout.safepoints {
            for (value, loc) in &sp.live_values {
                let ty = super::super::value_type(&f, *value);
                layout
                    .reconcile(*value, ty, loc)
                    .unwrap_or_else(|e| panic!("layout's own location for {value:?} must reconcile: {e}"));
            }
        }
    }

    #[test]
    fn reconcile_rejects_locations_outside_the_frame() {
        let f = spill_heavy_mfunc();
        let layout = FrameLayout::new(&f);

        let err = layout
            .reconcile(ValueId(100), MType::Ptr, &MachineLoc::stack(-1_000_000))
            .expect_err("an offset past the frame must be rejected");
        assert!(
            matches!(err, FrameBoundsError::OutOfFrame { .. }),
            "got {err:?}"
        );

        // A positive offset is above the frame pointer: not a spill slot.
        let err = layout
            .reconcile(ValueId(100), MType::Ptr, &MachineLoc::stack(8))
            .expect_err("a positive offset must be rejected");
        assert!(matches!(err, FrameBoundsError::OutOfFrame { .. }), "got {err:?}");

        // A register location with no class cannot be described.
        let err = layout
            .reconcile(
                ValueId(100),
                MType::I64,
                &MachineLoc { kind: LocKind::Reg, reg: None, offset: None },
            )
            .expect_err("a classless register must be rejected");
        assert!(
            matches!(err, FrameBoundsError::MissingRegisterClass { .. }),
            "got {err:?}"
        );

        // A pointer in a float register is not a traceable root.
        let err = layout
            .reconcile(ValueId(100), MType::Ptr, &MachineLoc::reg(RegClass::Fpr))
            .expect_err("a pointer in an FPR must be rejected");
        assert!(
            matches!(err, FrameBoundsError::InvalidRootCategory { .. }),
            "got {err:?}"
        );
    }

    #[test]
    fn unwind_info_maps_values_to_frame_offsets() {
        let f = spill_heavy_mfunc();
        let layout = FrameLayout::new(&f);
        let unwind = layout.build_unwind_info(&f, FuncId(9));

        // Every spilled value appears in the unwind spill_map at its frame offset.
        for (value, &slot_idx) in &layout.spill_map {
            let off = unwind.spill_map.get(value).unwrap_or_else(|| panic!("no unwind entry for {value:?}"));
            assert_eq!(*off, layout.slot_offsets[slot_idx as usize]);
        }
        assert_eq!(unwind.gc_ref_offsets, layout.gc_ref_offsets);
        assert_eq!(unwind.frame_size, layout.frame_size());
        assert_eq!(unwind.func_id, FuncId(9));
    }
}