// State Reconciliation Packager — C4 State Reconciliation (BASELINE.md)
// Logical state (PC-SSA) → backend emits machine locations → packager reconciles.

use crate::backend::mssa::{MFunction, MachineLoc, LocKind, Safepoint, StateId, UnwindInfo, RegClass, MType, ContinuationLink, ContKind, FuncId, MValueId};
use crate::ir::pcssa::runtime::{Continuation, StackMap as PcStackMap, Slot, SlotLocation, Safepoint as PcSafepoint};
use crate::ir::pcssa::{TransferPhase, ValueId};
use crate::ir::pcssa::builder::VarId;
use crate::ir::pcssa::ids::{InstId, BlockId};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

/// Logical state at a resumable edge (alias for PC-SSA Continuation).
pub type LogicalState = Continuation;

/// Reconstruction recipe: how to rebuild a logical value from machine state.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ReconstructionRecipe {
    pub value_id: ValueId,
    pub machine_loc: MachineLoc,
    pub needs_boxing: bool, // true if MOp::Unbox → Box boundary needed
}

#[derive(Debug, Clone)]
pub struct ReconciledState {
    pub state_id: StateId,
    pub logical_state: LogicalState,
    pub machine_locations: HashMap<ValueId, MachineLoc>, // Every live value has a location
    pub missing_locations: Vec<ValueId>, // Values that couldn't be located
    pub coverage: CoverageReport,
    pub recipes: Vec<ReconstructionRecipe>,
    /// Inlined callee frames reachable from this state (F7): one entry per
    /// continuation link leaving `state_id`, with the live values that must
    /// be reconstructible in that frame.
    pub inlined_frames: Vec<InlinedFrameMap>,
    /// Unwind metadata for the reconciled function (frame size, spill map,
    /// GC ref offsets, continuation links).
    pub unwind_info: UnwindInfo,
}

#[derive(Debug, Clone, Default)]
pub struct CoverageReport {
    pub total_values: usize,
    pub located_values: usize,
    pub missing_values: usize,
    pub gc_refs_located: usize,
    pub gc_refs_missing: usize,
    pub frame_bounds_ok: bool,
    pub root_categories_ok: bool,
    pub relocation_categories_ok: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReconcileError {
    MissingLogicalState { state_id: StateId },
    MissingMachineSafepoint { inst_id: InstId },
    MissingLocation { value_id: ValueId },
    GcRefMissingLocation { value_id: ValueId },
    FrameBoundsViolation { offset: i32, frame_size: u32 },
    InvalidRootCategory { value_id: ValueId, kind: LocKind },
    RegisterClassMismatch { value_id: ValueId, expected: RegClass, actual: RegClass },
    StateIdMismatch { logical: StateId, machine: StateId },
    ContinuationLinkBroken { from: StateId, to: StateId },
    RelocationUnresolved { target: String },
    InlinedFrameIncomplete { func_id: FuncId },
}

impl std::fmt::Display for ReconcileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ReconcileError::MissingLogicalState { state_id } => write!(f, "missing logical state for StateId({})", state_id.0),
            ReconcileError::MissingMachineSafepoint { inst_id } => write!(f, "missing machine safepoint for InstId({})", inst_id.0),
            ReconcileError::MissingLocation { value_id } => write!(f, "missing machine location for ValueId({})", value_id.0),
            ReconcileError::GcRefMissingLocation { value_id } => write!(f, "GC ref missing location for ValueId({})", value_id.0),
            ReconcileError::FrameBoundsViolation { offset, frame_size } => write!(f, "stack offset {} exceeds frame size {}", offset, frame_size),
            ReconcileError::InvalidRootCategory { value_id, kind } => write!(f, "invalid root category {:?} for ValueId({})", kind, value_id.0),
            ReconcileError::RegisterClassMismatch { value_id, expected, actual } => write!(f, "register class mismatch for ValueId({}): expected {:?}, got {:?}", value_id.0, expected, actual),
            ReconcileError::StateIdMismatch { logical, machine } => write!(f, "StateId mismatch: logical={}, machine={}", logical.0, machine.0),
            ReconcileError::ContinuationLinkBroken { from, to } => write!(f, "broken continuation link: StateId({}) -> StateId({})", from.0, to.0),
            ReconcileError::RelocationUnresolved { target } => write!(f, "unresolved relocation target: {}", target),
            ReconcileError::InlinedFrameIncomplete { func_id } => write!(f, "inlined frame incomplete for FuncId({})", func_id.0),
        }
    }
}

impl std::error::Error for ReconcileError {}

/// State map emitted for runtime consumption.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct StateMap {
    pub state_id: StateId,
    pub pc_block: BlockId,
    pub phase: TransferPhase,
    pub live_values: Vec<(ValueId, MachineLoc)>,
    pub gc_refs: Vec<(ValueId, MachineLoc)>,
    pub inlined_frames: Vec<InlinedFrameMap>,
    pub unwind_info: UnwindInfo,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct InlinedFrameMap {
    pub func_id: FuncId,
    pub resume_pc: BlockId,
    pub live_values: Vec<(ValueId, MachineLoc)>,
}

/// Reconcile a single logical state with its machine counterpart.
pub fn reconcile_state(
    mssa: &MFunction,
    logical_state: &LogicalState,
    state_id: StateId,
) -> Result<ReconciledState, ReconcileError> {
    // Find the machine safepoint corresponding to this state
    // StateId is derived from PC-SSA InstId: StateId(inst.0)
    let target_inst_id = InstId(state_id.0);
    
    let machine_safepoint = mssa.safepoints.iter()
        .find(|sp| sp.inst_id == target_inst_id)
        .ok_or(ReconcileError::MissingMachineSafepoint { inst_id: target_inst_id })?;

    // Build machine location map from safepoint
    let mut machine_loc_map: HashMap<ValueId, MachineLoc> = HashMap::new();
    for (v, loc) in &machine_safepoint.live_values {
        machine_loc_map.insert(*v, *loc);
    }

    // Build GC ref set from safepoint
    let gc_ref_set: HashSet<ValueId> = machine_safepoint.live_gc_refs.iter().copied().collect();

    // Reconcile each live value in logical state
    let mut machine_locations = HashMap::new();
    let mut missing_locations = Vec::new();
    let mut recipes = Vec::new();
    let mut gc_refs_located = 0;
    let mut gc_refs_missing = 0;

    for value_id in &logical_state.live_values {
        if let Some(loc) = machine_loc_map.get(value_id) {
            // Verify register class matches value type
            if let Some(expected_reg_class) = expected_reg_class_for_value(mssa, *value_id) {
                if loc.kind == LocKind::Reg {
                    if let Some(actual_reg_class) = loc.reg {
                        if actual_reg_class != expected_reg_class {
                            return Err(ReconcileError::RegisterClassMismatch {
                                value_id: *value_id,
                                expected: expected_reg_class,
                                actual: actual_reg_class,
                            });
                        }
                    }
                }
            }

            machine_locations.insert(*value_id, *loc);
            
            // Check if this is a GC ref
            if gc_ref_set.contains(value_id) {
                gc_refs_located += 1;
                // GC refs must be Reg or Stack, never Const
                if loc.kind == LocKind::Const {
                    return Err(ReconcileError::InvalidRootCategory {
                        value_id: *value_id,
                        kind: LocKind::Const,
                    });
                }
            }

            // Create reconstruction recipe
            let needs_boxing = needs_boxing_boundary(mssa, *value_id);
            recipes.push(ReconstructionRecipe {
                value_id: *value_id,
                machine_loc: *loc,
                needs_boxing,
            });
        } else {
            missing_locations.push(*value_id);
            if gc_ref_set.contains(value_id) {
                gc_refs_missing += 1;
            }
            // Return error for any missing location (not just GC refs)
            return Err(ReconcileError::MissingLocation { value_id: *value_id });
        }
    }

    // Check for missing GC refs (redundant now since we return early, but keep for clarity)
    if gc_refs_missing > 0 {
        return Err(ReconcileError::GcRefMissingLocation {
            value_id: missing_locations[0], // Report first missing GC ref
        });
    }

    // Verify frame bounds
    let unwind_info = mssa.build_unwind_info(FuncId(0)); // func_id would come from context
    let frame_bounds_ok = verify_frame_bounds(&machine_locations, unwind_info.frame_size);
    if !frame_bounds_ok {
        // Find the violating offset
        for loc in machine_locations.values() {
            if loc.kind == LocKind::Stack {
                if let Some(offset) = loc.offset {
                    // Stack offsets are negative (below frame pointer).
                    // Valid range: -frame_size <= offset < 0
                    if offset >= 0 || (offset as i32) < -(unwind_info.frame_size as i32) {
                        return Err(ReconcileError::FrameBoundsViolation {
                            offset,
                            frame_size: unwind_info.frame_size,
                        });
                    }
                }
            }
        }
        // Fallback if we can't find the specific violation
        return Err(ReconcileError::FrameBoundsViolation {
            offset: 0,
            frame_size: unwind_info.frame_size,
        });
    }

    // Verify root categories
    let root_categories_ok = verify_root_categories(&machine_locations, &gc_ref_set);

    // Verify relocation categories: each relocation's kind must match the
    // category of its target (CodeRelative → code/function, DataRelative →
    // data/constant/global/external, Absolute → any), and its offset must
    // lie within the emitted code bound.
    let relocation_categories_ok = verify_relocation_categories(mssa);
    if !relocation_categories_ok {
        let target = mssa
            .relocations
            .iter()
            .find(|r| !relocation_category_valid(mssa, r))
            .map(|r| describe_reloc_target(&r.target))
            .unwrap_or_else(|| "unknown".to_string());
        return Err(ReconcileError::RelocationUnresolved { target });
    }

    // Populate inlined frame maps (F7: inlining multiplies state-map
    // obligations). Every continuation link leaving this state names an
    // inlined callee frame whose live values must be reconstructible at
    // this resumable edge; the frame's live values are the located values
    // of the current logical state, in deterministic (BTreeSet) order.
    let mut inlined_frames: Vec<InlinedFrameMap> = Vec::new();
    for link in &mssa.continuation_links {
        if link.from_state == state_id {
            let live: Vec<(ValueId, MachineLoc)> = logical_state
                .live_values
                .iter()
                .filter_map(|v| machine_locations.get(v).map(|loc| (*v, *loc)))
                .collect();
            inlined_frames.push(InlinedFrameMap {
                func_id: FuncId(link.to_state.0),
                resume_pc: logical_state.pc_block,
                live_values: live,
            });
        }
    }

    // Build coverage report
    let coverage = CoverageReport {
        total_values: logical_state.live_values.len(),
        located_values: machine_locations.len(),
        missing_values: missing_locations.len(),
        gc_refs_located,
        gc_refs_missing,
        frame_bounds_ok,
        root_categories_ok,
        relocation_categories_ok,
    };

    Ok(ReconciledState {
        state_id,
        logical_state: logical_state.clone(),
        machine_locations,
        missing_locations,
        coverage,
        recipes,
        inlined_frames,
        unwind_info,
    })
}

/// Verify coverage of a reconciled state.
pub fn verify_coverage(reconciled: &ReconciledState) -> Result<(), CoverageError> {
    if reconciled.coverage.missing_values > 0 {
        return Err(CoverageError::MissingValues(reconciled.missing_locations.clone()));
    }
    if reconciled.coverage.gc_refs_missing > 0 {
        return Err(CoverageError::MissingGcRefs);
    }
    if !reconciled.coverage.frame_bounds_ok {
        return Err(CoverageError::FrameBoundsViolation);
    }
    if !reconciled.coverage.root_categories_ok {
        return Err(CoverageError::InvalidRootCategory);
    }
    if !reconciled.coverage.relocation_categories_ok {
        return Err(CoverageError::RelocationUnresolved);
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoverageError {
    MissingValues(Vec<ValueId>),
    MissingGcRefs,
    FrameBoundsViolation,
    InvalidRootCategory,
    RelocationUnresolved,
}

impl std::fmt::Display for CoverageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CoverageError::MissingValues(ids) => write!(f, "missing locations for {} values: {:?}", ids.len(), ids),
            CoverageError::MissingGcRefs => write!(f, "missing locations for GC refs"),
            CoverageError::FrameBoundsViolation => write!(f, "frame bounds violation"),
            CoverageError::InvalidRootCategory => write!(f, "invalid root category (GC ref in Const)"),
            CoverageError::RelocationUnresolved => write!(f, "unresolved relocation"),
        }
    }
}

impl std::error::Error for CoverageError {}

/// Emit a state map for runtime consumption.
pub fn emit_state_map(reconciled: &ReconciledState) -> StateMap {
    let mut live_values: Vec<(ValueId, MachineLoc)> = reconciled.machine_locations
        .iter()
        .map(|(v, loc)| (*v, *loc))
        .collect();
    live_values.sort_by_key(|(v, _)| v.0);

    let mut gc_refs: Vec<(ValueId, MachineLoc)> = Vec::new();
    for (v, loc) in &live_values {
        // Check if this value is a GC ref (pointer type)
        if is_gc_ref_type(reconciled.logical_state.live_values.contains(v)) {
            gc_refs.push((*v, *loc));
        }
    }

    StateMap {
        state_id: reconciled.state_id,
        pc_block: reconciled.logical_state.pc_block,
        phase: reconciled.logical_state.phase,
        live_values,
        gc_refs,
        inlined_frames: reconciled.inlined_frames.clone(),
        unwind_info: reconciled.unwind_info.clone(),
    }
}

// Helper functions

fn expected_reg_class_for_value(mssa: &MFunction, value_id: ValueId) -> Option<RegClass> {
    // Find the instruction that defines this value
    let inst_id = mssa.insts.get(&crate::backend::mssa::MInstId(value_id.0))?;
    Some(inst_id.ty.reg_class())
}

fn needs_boxing_boundary(mssa: &MFunction, value_id: ValueId) -> bool {
    // Check if this value crosses a Box/Unbox boundary
    // For now, assume pointer-typed values need boxing
    if let Some(inst) = mssa.insts.get(&crate::backend::mssa::MInstId(value_id.0)) {
        inst.ty == MType::Ptr
    } else {
        false
    }
}

fn verify_frame_bounds(locations: &HashMap<ValueId, MachineLoc>, frame_size: u32) -> bool {
    for loc in locations.values() {
        if loc.kind == LocKind::Stack {
            if let Some(offset) = loc.offset {
                // Stack offsets are negative (below frame pointer).
                // Valid range: -frame_size <= offset < 0
                if offset >= 0 || (offset as i32) < -(frame_size as i32) {
                    return false;
                }
            }
        }
    }
    true
}

fn verify_root_categories(locations: &HashMap<ValueId, MachineLoc>, gc_refs: &HashSet<ValueId>) -> bool {
    for (v, loc) in locations {
        if gc_refs.contains(v) {
            if loc.kind == LocKind::Const {
                return false;
            }
        }
    }
    true
}

fn is_gc_ref_type(is_live: bool) -> bool {
    // Simplified: in reality, we'd check the type of the value
    // For now, assume all live values could be GC refs
    is_live
}

// ---------------------------------------------------------------------------
// Relocation category checking (C4: logical → machine reconciliation must
// prove every relocation is well-categorized before a state map is emitted).
// ---------------------------------------------------------------------------

/// Upper bound on emitted code size: every MSSA instruction is at most 16
/// bytes (`estimate_inst_size` max in `backend::mssa`), so a relocation
/// offset must be strictly below `blocks * 16`.
fn code_size_bound(mssa: &MFunction) -> u32 {
    mssa.blocks
        .values()
        .map(|insts| insts.len() as u32 * 16)
        .sum()
}

/// A single relocation is well-categorized when its kind matches its target
/// category and its offset lies within the emitted code bound.
fn relocation_category_valid(mssa: &MFunction, reloc: &crate::backend::mssa::Relocation) -> bool {
    use crate::backend::mssa::{RelocKind, RelocTarget};
    if reloc.offset >= code_size_bound(mssa) {
        return false;
    }
    match reloc.kind {
        // PC-relative relocations may only target code (a function entry).
        RelocKind::CodeRelative => matches!(reloc.target, RelocTarget::Function(_)),
        // Data-relative relocations may only target data (constant pool,
        // global symbol, or external symbol) — never code.
        RelocKind::DataRelative => matches!(
            reloc.target,
            RelocTarget::Constant(_) | RelocTarget::GlobalSymbol(_) | RelocTarget::External(_)
        ),
        // Absolute addressing can target anything.
        RelocKind::Absolute => true,
    }
}

/// All relocations in the function are well-categorized.
fn verify_relocation_categories(mssa: &MFunction) -> bool {
    mssa.relocations
        .iter()
        .all(|r| relocation_category_valid(mssa, r))
}

fn describe_reloc_target(target: &crate::backend::mssa::RelocTarget) -> String {
    use crate::backend::mssa::RelocTarget;
    match target {
        RelocTarget::Function(f) => format!("function:{}", f.0),
        RelocTarget::Constant(c) => format!("constant:{}", c.0),
        RelocTarget::GlobalSymbol(n) => format!("global:{}", n),
        RelocTarget::External(n) => format!("external:{}", n),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::mssa::{MFunction, MOp, MType, RegClass, MachineLoc, LocKind, Safepoint, StateId, FuncId, MInstId, MBlockId, MValueId};
    use crate::ir::pcssa::runtime::{Continuation};
    use crate::ir::pcssa::TransferPhase;
    use crate::ir::pcssa::ids::{BlockId, ValueId, InstId};
    use std::collections::BTreeSet;

    fn make_test_mssa() -> (MFunction, StateId) {
        let mut f = MFunction::new(MType::I64);
        let entry = f.entry;
        
        // Add a parameter
        f.params.push((MValueId(100), MType::Ptr));
        f.params.push((MValueId(101), MType::F64));
        
        // Add some instructions
        let l = f.add_inst(entry, MOp::Load { ty: MType::F64, addr: MValueId(100), offset: 8 }, MType::F64);
        let a = f.add_inst(entry, MOp::Add { ty: MType::F64, a: MValueId(l.0), b: MValueId(101) }, MType::F64);
        
        // Add a safepoint
        let sp_inst = f.add_inst(entry, MOp::Safepoint { id: 42 }, MType::Void);
        let state_id = StateId(sp_inst.0);
        
        // Add safepoint record
        f.safepoints.push(Safepoint {
            inst_id: InstId(sp_inst.0),
            live_gc_refs: vec![ValueId(100)], // parameter 0 is a GC ref
            live_values: vec![
                (ValueId(100), MachineLoc::reg(RegClass::Gpr)), // parameter in register
                (ValueId(101), MachineLoc::reg(RegClass::Fpr)), // parameter in FPR
                (ValueId(l.0), MachineLoc::reg(RegClass::Fpr)), // load result in FPR
                (ValueId(a.0), MachineLoc::reg(RegClass::Fpr)), // add result in FPR
            ],
        });
        
        (f, state_id)
    }

    fn make_logical_state() -> Continuation {
        // Use the same value IDs as make_test_mssa:
        // 100, 101 = parameters
        // 0, 1 = instruction results (l and a) -- MSSA assigns IDs starting from 0
        Continuation {
            phase: TransferPhase::AfterInstruction,
            pc_block: BlockId(0),
            live_values: [ValueId(100), ValueId(101), ValueId(0), ValueId(1)].into_iter().collect(),
            env: BTreeMap::<VarId, ValueId>::new(),
        }
    }

    #[test]
    fn test_reconcile_simple_function() {
        let (mssa, state_id) = make_test_mssa();
        let logical = make_logical_state();
        
        let result = reconcile_state(&mssa, &logical, state_id).expect("reconcile should succeed");
        
        assert_eq!(result.state_id, state_id);
        assert_eq!(result.coverage.total_values, 4);
        assert_eq!(result.coverage.located_values, 4);
        assert_eq!(result.coverage.missing_values, 0);
        assert_eq!(result.coverage.gc_refs_located, 1);
        assert_eq!(result.coverage.gc_refs_missing, 0);
        assert!(result.coverage.frame_bounds_ok);
        assert!(result.coverage.root_categories_ok);
        assert!(result.missing_locations.is_empty());
    }

    #[test]
    fn test_reconcile_with_spills() {
        let (mut mssa, state_id) = make_test_mssa();
        
        // Add a spill slot
        mssa.spill_slots.push(crate::backend::mssa::SpillSlot::new(0, MType::F64));
        
        // Modify safepoint to have a spilled value
        mssa.safepoints[0].live_values.push((
            ValueId(999), 
            MachineLoc::stack(-16)
        ));
        
        let mut logical = make_logical_state();
        logical.live_values.insert(ValueId(999));
        
        let result = reconcile_state(&mssa, &logical, state_id).expect("reconcile should succeed");
        
        assert_eq!(result.coverage.located_values, 5);
        assert!(result.machine_locations.contains_key(&ValueId(999)));
        let loc = result.machine_locations[&ValueId(999)];
        assert_eq!(loc.kind, LocKind::Stack);
        assert_eq!(loc.offset, Some(-16));
    }

    #[test]
    fn test_reconcile_missing_location() {
        let (mssa, state_id) = make_test_mssa();
        let mut logical = make_logical_state();
        // Add a value that doesn't exist in machine safepoint
        logical.live_values.insert(ValueId(999));
        
        let result = reconcile_state(&mssa, &logical, state_id);
        
        // Should have missing location recorded
        assert!(result.is_err());
        match result.unwrap_err() {
            ReconcileError::MissingLocation { value_id } => {
                assert_eq!(value_id, ValueId(999));
            }
            _ => panic!("expected MissingLocation error"),
        }
    }

    #[test]
    fn test_verify_coverage_full() {
        let (mssa, state_id) = make_test_mssa();
        let logical = make_logical_state();
        
        let reconciled = reconcile_state(&mssa, &logical, state_id).expect("reconcile should succeed");
        verify_coverage(&reconciled).expect("coverage should pass");
    }

    #[test]
    fn test_verify_gc_refs() {
        let (mssa, state_id) = make_test_mssa();
        let logical = make_logical_state();
        
        let reconciled = reconcile_state(&mssa, &logical, state_id).expect("reconcile should succeed");
        
        // GC ref (ValueId(100)) should be located and not in Const
        assert!(reconciled.machine_locations.contains_key(&ValueId(100)));
        let loc = reconciled.machine_locations[&ValueId(100)];
        assert_ne!(loc.kind, LocKind::Const);
        assert_eq!(reconciled.coverage.gc_refs_located, 1);
        assert_eq!(reconciled.coverage.gc_refs_missing, 0);
    }

    #[test]
    fn test_verify_frame_bounds() {
        let (mut mssa, state_id) = make_test_mssa();
        // Add a value with out-of-bounds stack offset
        mssa.safepoints[0].live_values.push((
            ValueId(999),
            MachineLoc::stack(10000) // way beyond frame size
        ));
        
        let mut logical = make_logical_state();
        logical.live_values.insert(ValueId(999));
        
        let result = reconcile_state(&mssa, &logical, state_id);
        
        // Should fail frame bounds check
        assert!(result.is_err());
        match result.unwrap_err() {
            ReconcileError::FrameBoundsViolation { .. } => {}
            _ => panic!("expected FrameBoundsViolation error"),
        }
    }

    #[test]
    fn test_emit_state_map() {
        let (mssa, state_id) = make_test_mssa();
        let logical = make_logical_state();

        let reconciled = reconcile_state(&mssa, &logical, state_id).expect("reconcile should succeed");
        let state_map = emit_state_map(&reconciled);

        assert_eq!(state_map.state_id, state_id);
        assert_eq!(state_map.pc_block, BlockId(0));
        assert_eq!(state_map.phase, TransferPhase::AfterInstruction);
        assert_eq!(state_map.live_values.len(), 4);
        assert!(!state_map.gc_refs.is_empty());
    }

    #[test]
    fn test_relocation_categories_checked() {
        use crate::backend::mssa::{
            Relocation as MReloc, RelocKind as MRelocKind, RelocTarget as MRelocTarget,
        };
        use crate::ir::pcssa::ids::ConstantId;

        let (mut mssa, state_id) = make_test_mssa();
        let logical = make_logical_state();

        // No relocations: vacuously OK.
        let r = reconcile_state(&mssa, &logical, state_id).expect("no relocs should pass");
        assert!(r.coverage.relocation_categories_ok);

        // Valid: CodeRelative → Function (code target in a code-relative reloc).
        mssa.relocations.push(MReloc {
            offset: 0,
            kind: MRelocKind::CodeRelative,
            target: MRelocTarget::Function(FuncId(0)),
        });
        // Valid: DataRelative → GlobalSymbol (data target in a data-relative reloc).
        mssa.relocations.push(MReloc {
            offset: 4,
            kind: MRelocKind::DataRelative,
            target: MRelocTarget::GlobalSymbol("global_x".to_string()),
        });
        let r = reconcile_state(&mssa, &logical, state_id).expect("valid relocs should pass");
        assert!(r.coverage.relocation_categories_ok);
        verify_coverage(&r).expect("coverage should pass");

        // Invalid: CodeRelative → Constant (data target in a code-relative reloc).
        mssa.relocations.push(MReloc {
            offset: 8,
            kind: MRelocKind::CodeRelative,
            target: MRelocTarget::Constant(ConstantId(0)),
        });
        let err = reconcile_state(&mssa, &logical, state_id).unwrap_err();
        match err {
            ReconcileError::RelocationUnresolved { target } => {
                assert_eq!(target, "constant:0");
            }
            other => panic!("expected RelocationUnresolved, got {:?}", other),
        }

        // Invalid: offset beyond the emitted code bound (3 insts * 16 bytes = 48).
        let (mut mssa2, state_id2) = make_test_mssa();
        mssa2.relocations.push(MReloc {
            offset: 10_000,
            kind: MRelocKind::Absolute,
            target: MRelocTarget::Function(FuncId(0)),
        });
        let err = reconcile_state(&mssa2, &logical, state_id2).unwrap_err();
        assert!(matches!(err, ReconcileError::RelocationUnresolved { .. }));
    }

    #[test]
    fn test_inlined_frames_populated() {
        let (mut mssa, state_id) = make_test_mssa();
        let logical = make_logical_state();

        // No continuation links → no inlined frames.
        let reconciled = reconcile_state(&mssa, &logical, state_id).expect("reconcile ok");
        let state_map = emit_state_map(&reconciled);
        assert!(state_map.inlined_frames.is_empty());

        // A continuation link leaving this state names an inlined callee frame.
        mssa.continuation_links.push(crate::backend::mssa::ContinuationLink {
            from_state: state_id,
            to_state: StateId(77),
            kind: crate::backend::mssa::ContKind::Deopt,
        });
        // A link from a *different* state must not produce a frame here.
        mssa.continuation_links.push(crate::backend::mssa::ContinuationLink {
            from_state: StateId(999),
            to_state: StateId(78),
            kind: crate::backend::mssa::ContKind::Normal,
        });

        let reconciled = reconcile_state(&mssa, &logical, state_id).expect("reconcile ok");
        assert_eq!(reconciled.inlined_frames.len(), 1);
        let state_map = emit_state_map(&reconciled);
        assert_eq!(state_map.inlined_frames.len(), 1);
        let frame = &state_map.inlined_frames[0];
        assert_eq!(frame.func_id, FuncId(77));
        assert_eq!(frame.resume_pc, BlockId(0));
        // All 4 live values of the logical state are located → 4 entries,
        // in deterministic (ascending ValueId) order.
        assert_eq!(frame.live_values.len(), 4);
        let ids: Vec<u32> = frame.live_values.iter().map(|(v, _)| v.0).collect();
        assert_eq!(ids, vec![0, 1, 100, 101]);

        // Unwind info is carried through from the reconciled state (not a stub).
        assert_eq!(state_map.unwind_info.frame_size, reconciled.unwind_info.frame_size);
        assert!(state_map.unwind_info.frame_size > 0);
    }
}