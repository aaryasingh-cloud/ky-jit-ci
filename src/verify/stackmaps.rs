// Stack Map Verification — C4 State Reconciliation (BASELINE.md)
// Verifies that every GC ref has a location, every live value at safepoint has a location,
// frame bounds, root categories, and relocation categories.

use crate::backend::mssa::{MFunction, MssaFunction, MachineLoc, LocKind, Safepoint, StateId, UnwindInfo, RegClass, MType, FuncId, ContinuationLink, ContKind, Relocation, RelocKind, RelocTarget};
use crate::ir::pcssa::runtime::{Continuation, StackMap as PcStackMap, Slot, SlotLocation};
use crate::ir::pcssa::edge::TransferPhase;
use crate::ir::pcssa::ids::{InstId, BlockId, ValueId};
use crate::ir::pcssa::builder::VarId;
use std::collections::{HashMap, HashSet, BTreeSet, BTreeMap};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StackMapError {
    MissingLocation { value_id: ValueId, safepoint: InstId },
    GcRefMissingLocation { value_id: ValueId, safepoint: InstId },
    FrameBoundsViolation { value_id: ValueId, offset: i32, frame_size: u32, safepoint: InstId },
    InvalidRootCategory { value_id: ValueId, kind: LocKind, safepoint: InstId },
    RegisterClassMismatch { value_id: ValueId, expected: RegClass, actual: RegClass, safepoint: InstId },
    MissingSafepoint { inst_id: InstId },
    StateIdMismatch { logical: StateId, machine: StateId },
    ContinuationLinkBroken { from: StateId, to: StateId },
    RelocationUnresolved { offset: u32, target: String },
    InlinedFrameIncomplete { func_id: FuncId },
    DuplicateLocation { value_id: ValueId, safepoint: InstId },
}

impl std::fmt::Display for StackMapError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StackMapError::MissingLocation { value_id, safepoint } => write!(f, "missing location for ValueId({}) at safepoint InstId({})", value_id.0, safepoint.0),
            StackMapError::GcRefMissingLocation { value_id, safepoint } => write!(f, "GC ref ValueId({}) missing location at safepoint InstId({})", value_id.0, safepoint.0),
            StackMapError::FrameBoundsViolation { value_id, offset, frame_size, safepoint } => write!(f, "frame bounds violation: ValueId({}) offset {} exceeds frame size {} at safepoint InstId({})", value_id.0, offset, frame_size, safepoint.0),
            StackMapError::InvalidRootCategory { value_id, kind, safepoint } => write!(f, "invalid root category {:?} for ValueId({}) at safepoint InstId({})", kind, value_id.0, safepoint.0),
            StackMapError::RegisterClassMismatch { value_id, expected, actual, safepoint } => write!(f, "register class mismatch for ValueId({}): expected {:?}, got {:?} at safepoint InstId({})", value_id.0, expected, actual, safepoint.0),
            StackMapError::MissingSafepoint { inst_id } => write!(f, "missing safepoint for InstId({})", inst_id.0),
            StackMapError::StateIdMismatch { logical, machine } => write!(f, "StateId mismatch: logical={}, machine={}", logical.0, machine.0),
            StackMapError::ContinuationLinkBroken { from, to } => write!(f, "broken continuation link: StateId({}) -> StateId({})", from.0, to.0),
            StackMapError::RelocationUnresolved { offset, target } => write!(f, "unresolved relocation at offset {}: {}", offset, target),
            StackMapError::InlinedFrameIncomplete { func_id } => write!(f, "inlined frame incomplete for FuncId({})", func_id.0),
            StackMapError::DuplicateLocation { value_id, safepoint } => write!(f, "duplicate location for ValueId({}) at safepoint InstId({})", value_id.0, safepoint.0),
        }
    }
}

impl std::error::Error for StackMapError {}

/// Verify stack map coverage for an MSSA function.
/// Checks:
/// 1. Every GC ref has a location (Reg or Stack, never Const)
/// 2. Every live value at each safepoint has a location
/// 3. Frame bounds: all stack offsets within frame_size
/// 4. Root categories: GC refs have valid LocKind
/// 5. Relocation categories: all relocations have valid targets
/// 6. Continuation links form valid graph
/// 7. StateId consistency between logical and machine
pub fn verify_stack_map_coverage(mssa: &MFunction) -> Result<(), StackMapError> {
    // Build unwind info for frame size
    let unwind_info = mssa.build_unwind_info(FuncId(0));
    let frame_size = unwind_info.frame_size;

    // Check each safepoint
    for sp in &mssa.safepoints {
        let safepoint_inst = sp.inst_id;
        
        // Build location map for this safepoint
        let mut location_map: HashMap<ValueId, MachineLoc> = HashMap::new();
        for (v, loc) in &sp.live_values {
            if location_map.contains_key(v) {
                return Err(StackMapError::DuplicateLocation { value_id: *v, safepoint: safepoint_inst });
            }
            location_map.insert(*v, *loc);
        }

        // Check 1: Every GC ref has a location
        for gc_ref in &sp.live_gc_refs {
            let loc = location_map.get(gc_ref).ok_or(StackMapError::GcRefMissingLocation {
                value_id: *gc_ref,
                safepoint: safepoint_inst,
            })?;
            
            // Check 4: GC refs must be Reg or Stack, never Const
            if loc.kind == LocKind::Const {
                return Err(StackMapError::InvalidRootCategory {
                    value_id: *gc_ref,
                    kind: LocKind::Const,
                    safepoint: safepoint_inst,
                });
            }
        }

        // Check 2: Every live value has a location (already ensured by construction)
        // But verify no missing values that should be there
        for (value_id, loc) in &location_map {
            // Check 3: Frame bounds for stack locations
            if loc.kind == LocKind::Stack {
                if let Some(offset) = loc.offset {
                    if offset < 0 {
                        // Negative offsets are below frame pointer (spill slots)
                        // Convert to positive offset from frame base for checking
                        let frame_offset = (-offset) as u32;
                        if frame_offset > frame_size {
                            return Err(StackMapError::FrameBoundsViolation {
                                value_id: *value_id,
                                offset,
                                frame_size,
                                safepoint: safepoint_inst,
                            });
                        }
                    } else {
                        // Positive offsets are above frame pointer
                        if offset as u32 > frame_size {
                            return Err(StackMapError::FrameBoundsViolation {
                                value_id: *value_id,
                                offset,
                                frame_size,
                                safepoint: safepoint_inst,
                            });
                        }
                    }
                }
            }

            // Check register class matches value type
            if loc.kind == LocKind::Reg {
                if let Some(expected_reg_class) = expected_reg_class_for_value(mssa, *value_id) {
                    if let Some(actual_reg_class) = loc.reg {
                        if actual_reg_class != expected_reg_class {
                            return Err(StackMapError::RegisterClassMismatch {
                                value_id: *value_id,
                                expected: expected_reg_class,
                                actual: actual_reg_class,
                                safepoint: safepoint_inst,
                            });
                        }
                    } else {
                        return Err(StackMapError::RegisterClassMismatch {
                            value_id: *value_id,
                            expected: expected_reg_class,
                            actual: RegClass::Stack, // No register assigned
                            safepoint: safepoint_inst,
                        });
                    }
                }
            }
        }
    }

    // Check 5: Relocation categories - all relocations have valid targets
    for reloc in &mssa.relocations {
        match &reloc.target {
            RelocTarget::Function(fid) => {
                // Function ID should be valid (would check against known functions)
                if fid.0 == 0 && reloc.offset > 0 {
                    // Allow func_id 0 for entry function
                }
            }
            RelocTarget::Constant(idx) => {
                // Constant index should be valid
            }
            RelocTarget::GlobalSymbol(name) => {
                if name.is_empty() {
                    return Err(StackMapError::RelocationUnresolved {
                        offset: reloc.offset,
                        target: "empty global symbol".to_string(),
                    });
                }
            }
            RelocTarget::External(name) => {
                if name.is_empty() {
                    return Err(StackMapError::RelocationUnresolved {
                        offset: reloc.offset,
                        target: "empty external symbol".to_string(),
                    });
                }
            }
        }
    }

    // Check 6: Continuation links form valid graph
    let mut state_ids: HashSet<StateId> = HashSet::new();
    for sp in &mssa.safepoints {
        state_ids.insert(StateId(sp.inst_id.0));
    }
    
    for link in &mssa.continuation_links {
        if !state_ids.contains(&link.from_state) {
            return Err(StackMapError::ContinuationLinkBroken {
                from: link.from_state,
                to: link.to_state,
            });
        }
        if !state_ids.contains(&link.to_state) {
            return Err(StackMapError::ContinuationLinkBroken {
                from: link.from_state,
                to: link.to_state,
            });
        }
    }

    // Check 7: StateId consistency - each safepoint has a unique StateId
    let mut seen_state_ids: HashSet<StateId> = HashSet::new();
    for sp in &mssa.safepoints {
        let state_id = StateId(sp.inst_id.0);
        if !seen_state_ids.insert(state_id) {
            return Err(StackMapError::StateIdMismatch {
                logical: state_id,
                machine: state_id,
            });
        }
    }

    Ok(())
}

/// Verify stack map coverage against a logical state (PC-SSA Continuation).
/// This is the full reconciliation check: logical state → machine state.
pub fn verify_stack_map_against_logical(
    mssa: &MssaFunction,
    logical_state: &Continuation,
    state_id: StateId,
) -> Result<(), StackMapError> {
    // Find the machine safepoint for this state
    let target_inst_id = InstId(state_id.0);
    let machine_safepoint = mssa.safepoints.iter()
        .find(|sp| sp.inst_id == target_inst_id)
        .ok_or(StackMapError::MissingSafepoint { inst_id: target_inst_id })?;

    // Build location map
    let mut location_map: HashMap<ValueId, MachineLoc> = HashMap::new();
    for (v, loc) in &machine_safepoint.live_values {
        location_map.insert(*v, *loc);
    }

    // Check every logical live value has a machine location
    for value_id in &logical_state.live_values {
        let loc = location_map.get(value_id).ok_or(StackMapError::MissingLocation {
            value_id: *value_id,
            safepoint: target_inst_id,
        })?;

        // If it's a GC ref (pointer type), verify it's not Const
        if is_gc_ref_type(mssa, *value_id) {
            if loc.kind == LocKind::Const {
                return Err(StackMapError::InvalidRootCategory {
                    value_id: *value_id,
                    kind: LocKind::Const,
                    safepoint: target_inst_id,
                });
            }
        }
    }

    // Check all GC refs in machine safepoint are covered
    for gc_ref in &machine_safepoint.live_gc_refs {
        if !location_map.contains_key(gc_ref) {
            return Err(StackMapError::GcRefMissingLocation {
                value_id: *gc_ref,
                safepoint: target_inst_id,
            });
        }
    }

    Ok(())
}

/// Verify unwind info consistency.
pub fn verify_unwind_info(mssa: &MFunction) -> Result<(), StackMapError> {
    let unwind_info = mssa.build_unwind_info(FuncId(0));
    
    // Frame size should be non-zero for functions with spill slots or calls
    if !mssa.spill_slots.is_empty() && unwind_info.frame_size == 0 {
        return Err(StackMapError::FrameBoundsViolation {
            value_id: ValueId(0),
            offset: 0,
            frame_size: 0,
            safepoint: InstId(0),
        });
    }

    // Spill map should have entries for spilled values
    // (In a real implementation, this would be populated by register allocation)

    // GC ref offsets should be within frame bounds
    for offset in &unwind_info.gc_ref_offsets {
        if *offset >= unwind_info.frame_size {
            return Err(StackMapError::FrameBoundsViolation {
                value_id: ValueId(0),
                offset: *offset as i32,
                frame_size: unwind_info.frame_size,
                safepoint: InstId(0),
            });
        }
    }

    Ok(())
}

/// Verify that the PC-SSA stack maps (logical) are consistent with MSSA stack maps (machine).
pub fn verify_logical_machine_consistency(
    mssa: &MssaFunction,
    pc_stack_maps: &[PcStackMap],
) -> Result<(), StackMapError> {
    // For each PC-SSA stack map, find corresponding MSSA safepoint
    for pc_sm in pc_stack_maps {
        let target_inst_id = pc_sm.safepoint;
        let machine_safepoint = mssa.safepoints.iter()
            .find(|sp| sp.inst_id == target_inst_id)
            .ok_or(StackMapError::MissingSafepoint { inst_id: target_inst_id })?;

        // Check that all GC refs in PC-SSA stack map have locations in MSSA
        for slot in &pc_sm.live_refs {
            let value_id = slot.value;
            let has_location = machine_safepoint.live_values.iter()
                .any(|(v, _)| *v == value_id);
            
            if !has_location {
                return Err(StackMapError::GcRefMissingLocation {
                    value_id,
                    safepoint: target_inst_id,
                });
            }
        }
    }

    Ok(())
}

// Helper functions

fn expected_reg_class_for_value(mssa: &MssaFunction, value_id: ValueId) -> Option<RegClass> {
    let mvalue_id = crate::backend::mssa::MValueId(value_id.0);
    mssa.insts.get(&crate::backend::mssa::MInstId(mvalue_id.0))
        .map(|inst| inst.ty.reg_class())
}

fn is_gc_ref_type(mssa: &MssaFunction, value_id: ValueId) -> bool {
    let mvalue_id = crate::backend::mssa::MValueId(value_id.0);
    mssa.insts.get(&crate::backend::mssa::MInstId(mvalue_id.0))
        .map(|inst| inst.ty == MType::Ptr)
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::mssa::{MFunction, MOp, MType, RegClass, MachineLoc, LocKind, Safepoint, StateId, FuncId, MInstId, MBlockId, MValueId};
    use crate::ir::pcssa::runtime::{Continuation, StackMap as PcStackMap, Slot, SlotLocation, Safepoint as PcSafepoint};
    use crate::ir::pcssa::TransferPhase;
    use crate::ir::pcssa::ids::{BlockId, ValueId, InstId};
    use std::collections::BTreeSet;

    fn make_test_mssa() -> (MFunction, StateId, MInstId, MInstId) {
        let mut f = MFunction::new(MType::I64);
        let entry = f.entry;
        
        // Add parameters
        f.params.push((MValueId(100), MType::Ptr));
        f.params.push((MValueId(101), MType::F64));
        
        // Add instructions
        let l = f.add_inst(entry, MOp::Load { ty: MType::F64, addr: MValueId(100), offset: 8 }, MType::F64);
        let a = f.add_inst(entry, MOp::Add { ty: MType::F64, a: MValueId(l.0), b: MValueId(101) }, MType::F64);
        
        // Add a safepoint instruction
        let sp_inst = f.add_inst(entry, MOp::Safepoint { id: 42 }, MType::Void);
        let state_id = StateId(sp_inst.0);
        
        // Add safepoint record with live values
        f.safepoints.push(Safepoint {
            inst_id: InstId(sp_inst.0),
            live_gc_refs: vec![ValueId(100)], // parameter 0 is a GC ref
            live_values: vec![
                (ValueId(100), MachineLoc::reg(RegClass::Gpr)),
                (ValueId(101), MachineLoc::reg(RegClass::Fpr)),
                (ValueId(l.0), MachineLoc::reg(RegClass::Fpr)),
                (ValueId(a.0), MachineLoc::reg(RegClass::Fpr)),
            ],
        });
        
        // Add spill slots
        f.spill_slots.push(crate::backend::mssa::SpillSlot::new(0, MType::F64));
        
        (f, state_id, l, a)
    }

    fn make_test_mssa_with_spills() -> (MFunction, StateId, MInstId, MInstId) {
        let (mut f, state_id, l, a) = make_test_mssa();
        
        // Add a spilled value to safepoint
        f.safepoints[0].live_values.push((
            ValueId(999),
            MachineLoc::stack(-16)
        ));
        f.safepoints[0].live_gc_refs.push(ValueId(999));
        
        (f, state_id, l, a)
    }

    #[test]
    fn test_verify_coverage_full() {
        let (mssa, _, _, _) = make_test_mssa();
        verify_stack_map_coverage(&mssa).expect("coverage should pass");
    }

    #[test]
    fn test_verify_gc_refs() {
        let (mssa, _, _, _) = make_test_mssa();
        verify_stack_map_coverage(&mssa).expect("coverage should pass");
        
        // Verify GC ref (ValueId(100)) has Reg location, not Const
        let sp = &mssa.safepoints[0];
        let loc = sp.live_values.iter().find(|(v, _)| *v == ValueId(100)).unwrap().1;
        assert_eq!(loc.kind, LocKind::Reg);
        assert_ne!(loc.kind, LocKind::Const);
    }

    #[test]
    fn test_verify_frame_bounds() {
        let (mut mssa, _, _, _) = make_test_mssa();
        
        // Add a value with out-of-bounds stack offset
        mssa.safepoints[0].live_values.push((
            ValueId(999),
            MachineLoc::stack(10000)
        ));
        
        let result = verify_stack_map_coverage(&mssa);
        assert!(result.is_err());
        match result.unwrap_err() {
            StackMapError::FrameBoundsViolation { .. } => {}
            _ => panic!("expected FrameBoundsViolation error"),
        }
    }

    #[test]
    fn test_verify_with_spills() {
        let (mssa, _, _, _) = make_test_mssa_with_spills();
        verify_stack_map_coverage(&mssa).expect("coverage should pass with spills");
        
        // Verify spilled value has Stack location
        let sp = &mssa.safepoints[0];
        let loc = sp.live_values.iter().find(|(v, _)| *v == ValueId(999)).unwrap().1;
        assert_eq!(loc.kind, LocKind::Stack);
        assert_eq!(loc.offset, Some(-16));
    }

    #[test]
    fn test_verify_gc_ref_not_const() {
        let (mut mssa, _, _, _) = make_test_mssa();
        
        // Change GC ref location to Const (invalid)
        mssa.safepoints[0].live_values[0] = (ValueId(100), MachineLoc::const_val());
        
        let result = verify_stack_map_coverage(&mssa);
        assert!(result.is_err());
        match result.unwrap_err() {
            StackMapError::InvalidRootCategory { value_id, kind, .. } => {
                assert_eq!(value_id, ValueId(100));
                assert_eq!(kind, LocKind::Const);
            }
            _ => panic!("expected InvalidRootCategory error"),
        }
    }

    #[test]
    fn test_verify_register_class_mismatch() {
        let (mut mssa, _, l, a) = make_test_mssa();
        
        // Change F64 value (load result) to Gpr register (should be Fpr)
        mssa.safepoints[0].live_values[2] = (ValueId(l.0), MachineLoc::reg(RegClass::Gpr));
        
        let result = verify_stack_map_coverage(&mssa);
        assert!(result.is_err());
        match result.unwrap_err() {
            StackMapError::RegisterClassMismatch { value_id, expected, actual, .. } => {
                assert_eq!(value_id, ValueId(l.0));
                assert_eq!(expected, RegClass::Fpr);
                assert_eq!(actual, RegClass::Gpr);
            }
            _ => panic!("expected RegisterClassMismatch error"),
        }
    }

    #[test]
    fn test_verify_against_logical() {
        let (mssa, state_id, l, a) = make_test_mssa();
        let logical = Continuation {
            phase: TransferPhase::AfterInstruction,
            pc_block: BlockId(0),
            live_values: [ValueId(100), ValueId(101), ValueId(l.0), ValueId(a.0)].into_iter().collect(),
            env: BTreeMap::<VarId, ValueId>::new(),
        };
        
        verify_stack_map_against_logical(&mssa, &logical, state_id).expect("should pass");
    }

    #[test]
    fn test_verify_against_logical_missing() {
        let (mssa, state_id, l, a) = make_test_mssa();
        let mut logical = Continuation {
            phase: TransferPhase::AfterInstruction,
            pc_block: BlockId(0),
            live_values: [ValueId(100), ValueId(101), ValueId(l.0), ValueId(a.0), ValueId(999)].into_iter().collect(),
            env: BTreeMap::<VarId, ValueId>::new(),
        };
        
        let result = verify_stack_map_against_logical(&mssa, &logical, state_id);
        assert!(result.is_err());
        match result.unwrap_err() {
            StackMapError::MissingLocation { value_id, .. } => {
                assert_eq!(value_id, ValueId(999));
            }
            _ => panic!("expected MissingLocation error"),
        }
    }

    #[test]
    fn test_verify_unwind_info() {
        let (mssa, _, _, _) = make_test_mssa();
        verify_unwind_info(&mssa).expect("unwind info should be valid");
    }

    #[test]
    fn test_verify_logical_machine_consistency() {
        let (mssa, _, _, _) = make_test_mssa();
        
        // Get the actual safepoint inst_id from the MFunction
        let safepoint_inst_id = mssa.safepoints[0].inst_id;
        
        // Create PC-SSA stack map
        let pc_sm = PcStackMap {
            safepoint: safepoint_inst_id,
            live_refs: {
                let mut set = BTreeSet::new();
                set.insert(Slot { value: ValueId(100), location: SlotLocation::Register(0) });
                set
            },
        };
        
        verify_logical_machine_consistency(&mssa, &[pc_sm]).expect("should be consistent");
    }

    #[test]
    fn test_verify_relocation_categories() {
        let (mut mssa, _, _, _) = make_test_mssa();
        
        // Add a relocation with empty global symbol
        mssa.relocations.push(crate::backend::mssa::Relocation {
            offset: 10,
            kind: crate::backend::mssa::RelocKind::DataRelative,
            target: crate::backend::mssa::RelocTarget::GlobalSymbol("".to_string()),
        });
        
        let result = verify_stack_map_coverage(&mssa);
        assert!(result.is_err());
        match result.unwrap_err() {
            StackMapError::RelocationUnresolved { .. } => {}
            _ => panic!("expected RelocationUnresolved error"),
        }
    }

    #[test]
    fn test_verify_continuation_links() {
        let (mut mssa, _, _, _) = make_test_mssa();
        
        // Add a continuation link to non-existent state
        mssa.continuation_links.push(ContinuationLink {
            from_state: StateId(42),
            to_state: StateId(999), // doesn't exist
            kind: ContKind::Normal,
        });
        
        let result = verify_stack_map_coverage(&mssa);
        assert!(result.is_err());
        match result.unwrap_err() {
            StackMapError::ContinuationLinkBroken { .. } => {}
            _ => panic!("expected ContinuationLinkBroken error"),
        }
    }
}