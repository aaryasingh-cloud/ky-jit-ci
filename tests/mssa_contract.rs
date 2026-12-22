//! JX-MSSA D3–D5 contract — the independent check on the machine-state half.
//!
//! BASELINE F2 / contract C4: the logical state (PC-SSA) must be mapped onto
//! the machine state the backend produced, and that mapping must be
//! verifiable **without running the code**. D3 (frame / spill / safepoints),
//! D4 (continuation links / exit state maps) and D5 (relocations) are the
//! three halves of that mapping, and each has a validator that re-derives
//! what it checks from the `MFunction` rather than trusting what a producer
//! recorded.
//!
//! Before this suite the D3 and D4 validators had **no tests of their own**:
//! `reloc.rs` tested `validate_relocs`, and `tests/metal_continuation.rs`
//! exercised `verify_exit_state_maps` through the LLVM path, but
//! `validate_frame` and `validate_continuation_links` — the two functions a
//! backend actually calls before emitting a stack map — were covered only
//! incidentally. A gate nobody tests is a gate nobody can trust.
//!
//! So this suite builds MSSA by hand and drives each contract point from both
//! sides:
//!
//! * a **positive** case per half, so a producer-shaped function is known to
//!   pass and a future tightening cannot silently reject everything;
//! * an **adversarial** case per obligation, each one a defect that is
//!   invisible to the looser permissive check (`FrameLayout::reconcile`, which
//!   answers "can this frame describe a location of this shape at all?") and
//!   caught only by the stricter contract gate ("is this location actually
//!   *correct* for this value?").
//!
//! The adversarial cases are the point. Every one of them is a map a backend
//! could emit that would hand the collector an untraceable pointer, or the
//! deopt resumer a slot holding the wrong value, or the loader a relocation
//! against a function this image does not contain.
//!
//! Not feature-gated: the D3–D5 contract is pure data validation over
//! `backend::mssa`, which is compiled in every configuration, so the gate is
//! tested in every configuration.

use jx_ir::backend::mssa::continuation::frame::{validate_frame, FrameBoundsError};
use jx_ir::backend::mssa::continuation::{
    build_exit_state_table, validate_continuation_links, verify_exit_state_maps, FrameContractError,
    FrameLayout, ExitVerifyError,
};
use jx_ir::backend::mssa::reloc::{validate_relocs, RelocContractError};
use jx_ir::backend::mssa::{
    measure_mssa_contract, validate_mssa_contract, validate_mssa_function, ContKind,
    ContinuationLink, FuncId, MFunction, MInstId, MOp, MType, MValueId, MachineLoc, RegClass,
    Relocation, RelocKind, RelocTarget, StateId,
};
use jx_ir::ir::pcssa::ids::ValueId;

// ===========================================================================
// Hand-built MSSA
//
// Three shapes, each chosen because it exercises a different half of the
// contract. They are built the way a producer builds them — instructions in
// order, one definition per instruction, `MInstId(n)` defining `MValueId(n)`
// — so a function that passes here is one a backend can emit.
// ===========================================================================

/// A kernel-shaped function: a pointer parameter, a float parameter, a load,
/// a call, a return.
///
/// This is the shape every D3 obligation is about. The pointer and the load
/// result are live across the call, so the frame has real spill slots and the
/// safepoint has a real root set; the float *parameter* is consumed before the
/// call, so it is the one live-range value with no slot — which is what makes
/// it usable as the "stack location naming no slot" adversarial case.
fn call_kernel() -> MFunction {
    let mut f = MFunction::new(MType::I64);
    f.params.push((MValueId(100), MType::Ptr));
    f.params.push((MValueId(101), MType::F64));
    let entry = f.entry;

    let l = f.add_inst(
        entry,
        MOp::Load { ty: MType::F64, addr: MValueId(100), offset: 8 },
        MType::F64,
    );
    let a = f.add_inst(
        entry,
        MOp::FAdd { ty: MType::F64, a: MValueId(l.0), b: MValueId(101) },
        MType::F64,
    );
    let call = f.add_inst(
        entry,
        MOp::Call { target: MValueId(200), args: vec![MValueId(a.0)], ret: MType::I64 },
        MType::I64,
    );
    f.add_inst(entry, MOp::Ret { val: Some(MValueId(call.0)) }, MType::I64);
    f
}

/// A function with one exit of every kind, so a table built from it has to
/// cover all four transfer phases.
///
/// The pointer is produced by an instruction rather than read straight from a
/// parameter: only values with a defining instruction get a spill slot, and a
/// GC reference with no slot has no frame offset for the collector to trace.
///
/// Instruction ids are deterministic (`add_inst` numbers from 0), so the exits
/// are `Trap`=1, `Deopt`=2, `Throw`=3, `Ret`=4 and the pointer value is 0.
fn all_exits() -> MFunction {
    let mut f = MFunction::new(MType::I64);
    f.params.push((MValueId(100), MType::Ptr));
    f.params.push((MValueId(101), MType::I64));
    let entry = f.entry;

    let obj = f.add_inst(
        entry,
        MOp::Load { ty: MType::Ptr, addr: MValueId(100), offset: 0 },
        MType::Ptr,
    );
    f.add_inst(entry, MOp::Trap { trap_id: 42 }, MType::Void);
    f.add_inst(
        entry,
        MOp::Deopt { continuation: 7, values: vec![MValueId(obj.0)] },
        MType::Void,
    );
    f.add_inst(entry, MOp::Throw { val: MValueId(obj.0) }, MType::Void);
    f.add_inst(entry, MOp::Ret { val: Some(MValueId(101)) }, MType::I64);
    f
}

/// A function whose call is a **direct** call by function id.
///
/// `MOp::Call` is indirect — its target is a pointer value, so it carries no
/// relocation. `DirectCall` names a function by id, resolved against the
/// image's symbol table, so it is the one call form that genuinely needs a
/// code relocation. Without one the call lands on whatever bytes follow.
fn direct_call_kernel() -> MFunction {
    let mut f = MFunction::new(MType::F64);
    f.params.push((MValueId(100), MType::Ptr));
    let entry = f.entry;

    let l = f.add_inst(
        entry,
        MOp::Load { ty: MType::F64, addr: MValueId(100), offset: 8 },
        MType::F64,
    );
    let c = f.add_inst(
        entry,
        MOp::DirectCall { func: 200, args: vec![MValueId(l.0)], ret: MType::F64 },
        MType::F64,
    );
    f.add_inst(entry, MOp::Ret { val: Some(MValueId(c.0)) }, MType::F64);
    f
}

/// Record `loc` as the location of `value` in a safepoint's live set,
/// inserting the entry when the frame did not record one.
///
/// The hand-edit an adversarial case needs: the producer's own answer is
/// replaced with a defective one — or a location is invented for a value the
/// frame never placed — and everything else about the map is left exactly as
/// the frame built it. That isolates the obligation under test.
///
/// Returns whether the entry is now present, so a test can assert it actually
/// reached the map rather than silently editing nothing.
fn set_safepoint_location(layout: &mut FrameLayout, value: ValueId, loc: MachineLoc) -> bool {
    for sp in &mut layout.safepoints {
        for entry in &mut sp.live_values {
            if entry.0 == value {
                entry.1 = loc;
                return true;
            }
        }
    }
    // Not recorded: the frame never placed this value. Inventing a location
    // for it is itself the defect some cases need.
    if let Some(sp) = layout.safepoints.first_mut() {
        sp.live_values.push((value, loc));
        return true;
    }
    false
}

/// Replace the recorded location of `value` in one exit state map.
fn set_exit_location(
    table: &mut jx_ir::backend::mssa::continuation::ExitStateTable,
    exit: MInstId,
    value: ValueId,
    loc: MachineLoc,
) -> bool {
    let Some(map) = table.exits.get_mut(&exit) else {
        return false;
    };
    if let Some(slot) = map.value_locations.get_mut(&value) {
        *slot = loc;
        return true;
    }
    false
}

// ===========================================================================
// D3 — frame, spill slots, safepoints
// ===========================================================================

#[test]
fn a_well_formed_frame_passes_the_gate() {
    let f = call_kernel();
    let layout = FrameLayout::new(&f);

    validate_frame(&f, &layout).expect("a producer-shaped frame must pass");
}

#[test]
fn a_dropped_safepoint_record_is_refused() {
    let f = call_kernel();
    let mut layout = FrameLayout::new(&f);

    // The call is the function's only poll site. Drop its record and the
    // collector has no root set for a frame that is about to call into the
    // runtime — which can move every pointer the frame holds.
    let call = MInstId(2);
    let before = layout.safepoints.len();
    layout.safepoints.retain(|sp| sp.inst_id.0 != call.0);

    assert_eq!(layout.safepoints.len(), before - 1, "the record was dropped");
    match validate_frame(&f, &layout) {
        Err(FrameContractError::SafepointSiteDropped { inst }) => assert_eq!(inst, call),
        other => panic!("a dropped safepoint must be refused, got {other:?}"),
    }
}

/// The highest-value check in the suite.
///
/// `FrameLayout::reconcile` accepts `LocKind::Const` for *every* type. That is
/// right for a scalar — the receiver knows a constant's value, so it needs no
/// machine location — and wrong for a GC reference: the collector walks
/// registers and stack slots, and a constant has no address to walk. A
/// pointer recorded at a Const location therefore passed both D3 and D4 while
/// being untraceable, and only the crate-wide checker
/// (`verify::stackmaps::verify_stack_map_coverage`) refused it — leaving the
/// two independent checkers disagreeing, with the looser one on the path a
/// backend calls before emitting a stack map.
#[test]
fn a_pointer_at_a_constant_location_is_refused() {
    let f = call_kernel();
    let mut layout = FrameLayout::new(&f);

    assert!(
        set_safepoint_location(&mut layout, ValueId(100), MachineLoc::const_val()),
        "the pointer parameter is live at the call, so the frame recorded it"
    );

    match validate_frame(&f, &layout) {
        Err(FrameContractError::FrameBoundsViolation { inst, value, source }) => {
            assert_eq!(value, ValueId(100));
            assert_eq!(
                source,
                FrameBoundsError::InvalidRootCategory { value: ValueId(100) },
                "a constant has no address for the collector to trace"
            );
            let _ = inst;
        }
        other => panic!("a pointer at a constant location must be refused, got {other:?}"),
    }
}

/// The same defect seen through the D4 exit-map path, so the two halves of
/// the contract cannot drift apart about what "describable" means.
#[test]
fn a_pointer_at_a_constant_location_is_refused_in_an_exit_map() {
    let f = all_exits();
    let layout = FrameLayout::new(&f);
    let mut table = build_exit_state_table(&f, &layout, 0x1000);

    // The `Throw` at instruction 3 has the loaded pointer live.
    let throw = MInstId(3);
    assert!(
        set_exit_location(&mut table, throw, ValueId(0), MachineLoc::const_val()),
        "the pointer is live at the throw, so the map recorded it"
    );

    match verify_exit_state_maps(&f, &layout, &table) {
        Err(ExitVerifyError::InvalidRootCategory { exit, value }) => {
            assert_eq!(exit, throw);
            assert_eq!(value, ValueId(0));
        }
        other => panic!("a pointer at a constant location must be refused, got {other:?}"),
    }
}

/// A stack location for a value this frame gave no spill slot.
///
/// The offset is in bounds — which is all `reconcile` asks — so the permissive
/// check accepts it and the resumer would read whatever happens to live at
/// that offset.
///
/// The value used is one defined *after* the safepoint and used only after
/// it: block-level `live_in` is a may-analysis over the whole block, so a
/// parameter consumed early still looks live at a later instruction and does
/// get a slot. A value the block defines after the poll site is the one with
/// no slot at all.
#[test]
fn a_stack_location_naming_no_slot_is_refused() {
    let mut f = call_kernel();
    let entry = f.entry;
    // Defined after the call, consumed only by the return.
    let late = f.add_inst(
        entry,
        MOp::Add { ty: MType::I64, a: MValueId(2), b: MValueId(2) },
        MType::I64,
    );
    f.add_inst(entry, MOp::Ret { val: Some(MValueId(late.0)) }, MType::I64);

    let mut layout = FrameLayout::new(&f);
    let param = ValueId(late.0);
    assert!(
        layout.spill_offset(param).is_none(),
        "the test needs a value with no spill slot"
    );

    let offset = -8;
    assert!(
        (-offset as u32) <= layout.frame_size(),
        "the offset must be in frame, or the bounds check catches it first"
    );
    assert!(
        set_safepoint_location(&mut layout, param, MachineLoc::stack(offset)),
        "the value must be in the recorded live set for the location check to see it"
    );

    match validate_frame(&f, &layout) {
        Err(FrameContractError::FrameBoundsViolation { value, source, .. }) => {
            assert_eq!(value, param);
            assert_eq!(source, FrameBoundsError::NoSpillSlot { value: param });
        }
        other => panic!("a stack location naming no slot must be refused, got {other:?}"),
    }
}

/// A stack location that names a slot this frame assigned to a *different*
/// value.
///
/// Also in bounds, so `reconcile` accepts it. This is the subtler half of the
/// same obligation: the slot exists, it is just not this value's.
#[test]
fn a_stack_location_naming_the_wrong_slot_is_refused() {
    let f = call_kernel();
    let mut layout = FrameLayout::new(&f);

    // The load result is spilled (it is live across the call), so it has a
    // real slot — and the map must name *that* slot, not merely some in-frame
    // one.
    let load = ValueId(0);
    let real = layout.spill_offset(load).expect("the load result is spilled");
    let wrong = if real == -8 { -16 } else { -8 };
    assert_ne!(wrong, real, "the wrong offset must not be the value's own slot");
    assert!(
        wrong < 0 && (-wrong as u32) <= layout.frame_size(),
        "the wrong offset must still be in frame, or the bounds check catches it first"
    );

    assert!(set_safepoint_location(&mut layout, load, MachineLoc::stack(wrong)));
    match validate_frame(&f, &layout) {
        Err(FrameContractError::FrameBoundsViolation { value, source, .. }) => {
            assert_eq!(value, load);
            assert_eq!(
                source,
                FrameBoundsError::WrongSpillSlot {
                    value: load,
                    offset: wrong,
                    slot_end: (-real) as u32,
                }
            );
        }
        other => panic!("a location naming the wrong slot must be refused, got {other:?}"),
    }
}

#[test]
fn a_pointer_in_a_float_register_is_refused() {
    let f = call_kernel();
    let mut layout = FrameLayout::new(&f);

    assert!(set_safepoint_location(&mut layout, ValueId(100), MachineLoc::reg(RegClass::Fpr)));
    match validate_frame(&f, &layout) {
        Err(FrameContractError::FrameBoundsViolation { value, source, .. }) => {
            assert_eq!(value, ValueId(100));
            assert_eq!(
                source,
                FrameBoundsError::InvalidRootCategory { value: ValueId(100) },
                "the GC check comes first: an untraceable root corrupts the heap"
            );
        }
        other => panic!("a pointer in a non-GPR must be refused, got {other:?}"),
    }
}

#[test]
fn a_register_location_with_no_class_is_refused() {
    let f = call_kernel();
    let mut layout = FrameLayout::new(&f);

    // A register location that names no class: the backend has nothing to
    // emit and the collector nothing to walk.
    let nameless = MachineLoc { kind: jx_ir::backend::mssa::LocKind::Reg, reg: None, offset: None };
    assert!(set_safepoint_location(&mut layout, ValueId(100), nameless));
    match validate_frame(&f, &layout) {
        Err(FrameContractError::FrameBoundsViolation { value, source, .. }) => {
            assert_eq!(value, ValueId(100));
            assert_eq!(
                source,
                FrameBoundsError::MissingRegisterClass { value: ValueId(100) }
            );
        }
        other => panic!("a register location with no class must be refused, got {other:?}"),
    }
}

// ===========================================================================
// D4 — continuation links and exit state maps
// ===========================================================================

#[test]
fn every_exit_of_every_kind_has_a_state_map() {
    let f = all_exits();
    let layout = FrameLayout::new(&f);
    let table = build_exit_state_table(&f, &layout, 0x1000);

    assert_eq!(table.exits.len(), 4, "one exit of each kind");
    verify_exit_state_maps(&f, &layout, &table).expect("a well-formed table must verify");
    validate_continuation_links(&f, &layout, &table).expect("and pass the umbrella check");
}

#[test]
fn an_unmapped_exit_is_refused() {
    let f = all_exits();
    let layout = FrameLayout::new(&f);
    let mut table = build_exit_state_table(&f, &layout, 0x1000);

    let victim = MInstId(3); // the `Throw`
    assert!(table.exits.remove(&victim).is_some(), "the exit was mapped");

    match verify_exit_state_maps(&f, &layout, &table) {
        Err(ExitVerifyError::ExitNotMapped(exit)) => assert_eq!(exit, victim),
        other => panic!("an unmapped exit must be refused, got {other:?}"),
    }
}

#[test]
fn a_frame_size_the_layout_did_not_build_is_refused() {
    let f = all_exits();
    let layout = FrameLayout::new(&f);
    let mut table = build_exit_state_table(&f, &layout, 0x1000);

    let ret = MInstId(4);
    let map = table.exits.get_mut(&ret).expect("the return is mapped");
    map.frame_size += 64;

    match validate_continuation_links(&f, &layout, &table) {
        Err(ExitVerifyError::FrameSizeMismatch { exit, map, layout: built }) => {
            assert_eq!(exit, ret);
            assert_eq!(built, layout.frame_size());
            assert_eq!(map, built + 64);
        }
        other => panic!("a frame size nobody built must be refused, got {other:?}"),
    }
}

#[test]
fn a_gc_reference_that_is_not_a_live_value_is_refused() {
    let f = all_exits();
    let layout = FrameLayout::new(&f);
    let mut table = build_exit_state_table(&f, &layout, 0x1000);

    // The collector walks `gc_ref_locations`; the resumer walks
    // `value_locations`. A reference in only one of them is invisible to the
    // other, so it is a root nobody will update when the object moves.
    //
    // The defect modelled here is a producer that builds the root set and the
    // value map in two passes and drops the pointer from the second: the root
    // is still listed, the value is not.
    let throw = MInstId(3);
    let map = table.exits.get_mut(&throw).expect("the throw is mapped");
    let ptr = ValueId(0);
    assert!(
        map.gc_ref_locations.contains_key(&ptr),
        "the pointer is live at the throw, so it is a recorded root"
    );
    assert!(
        map.value_locations.remove(&ptr).is_some(),
        "and it is a recorded value — until the second pass drops it"
    );

    match validate_continuation_links(&f, &layout, &table) {
        Err(ExitVerifyError::GcRefNotInValues { exit, value }) => {
            assert_eq!(exit, throw);
            assert_eq!(value, ptr);
        }
        other => panic!("a root that is not a live value must be refused, got {other:?}"),
    }
}

/// A link whose `from_state` names a state this function does not have.
///
/// The links are copied verbatim into `UnwindInfo::continuation_links` and
/// from there into the artifact, where a resumer would follow this one to a
/// continuation that was never built.
#[test]
fn a_dangling_link_source_is_refused() {
    let mut f = all_exits();
    f.continuation_links.push(ContinuationLink {
        from_state: StateId(999),
        to_state: StateId(7), // the deopt's state, which does exist
        kind: ContKind::Normal,
    });
    let layout = FrameLayout::new(&f);
    let table = build_exit_state_table(&f, &layout, 0x1000);

    match validate_continuation_links(&f, &layout, &table) {
        Err(ExitVerifyError::DanglingLinkSource { from, to }) => {
            assert_eq!(from, StateId(999));
            assert_eq!(to, StateId(7));
        }
        other => panic!("a link from a nonexistent state must be refused, got {other:?}"),
    }
}

#[test]
fn a_dangling_link_target_is_refused() {
    let mut f = all_exits();
    f.continuation_links.push(ContinuationLink {
        from_state: StateId(42), // the trap's state, which does exist
        to_state: StateId(999),
        kind: ContKind::Normal,
    });
    let layout = FrameLayout::new(&f);
    let table = build_exit_state_table(&f, &layout, 0x1000);

    match validate_continuation_links(&f, &layout, &table) {
        Err(ExitVerifyError::DanglingLinkTarget { from, to }) => {
            assert_eq!(from, StateId(42));
            assert_eq!(to, StateId(999));
        }
        other => panic!("a link to a nonexistent state must be refused, got {other:?}"),
    }
}

/// A deopt link to an unmapped state is the *specific* defect, and is
/// reported as such rather than as the general dangling-target form — the
/// per-exit half catches it first, and the general check agrees.
#[test]
fn a_deopt_link_to_an_unmapped_state_is_refused() {
    let mut f = all_exits();
    f.continuation_links.push(ContinuationLink {
        from_state: StateId(42),
        to_state: StateId(999),
        kind: ContKind::Deopt,
    });
    let layout = FrameLayout::new(&f);
    let table = build_exit_state_table(&f, &layout, 0x1000);

    match validate_continuation_links(&f, &layout, &table) {
        Err(ExitVerifyError::MissingDeoptTarget { state }) => assert_eq!(state, StateId(999)),
        other => panic!("a deopt link to an unmapped state must be refused, got {other:?}"),
    }
}

/// The positive counterpart: a link between two states the function really
/// has is accepted, so the endpoint check rejects dangling links rather than
/// all links.
#[test]
fn a_link_between_real_states_is_accepted() {
    let mut f = all_exits();
    f.continuation_links.push(ContinuationLink {
        from_state: StateId(42), // the trap
        to_state: StateId(7),    // the deopt
        kind: ContKind::Normal,
    });
    let layout = FrameLayout::new(&f);
    let table = build_exit_state_table(&f, &layout, 0x1000);

    validate_continuation_links(&f, &layout, &table)
        .expect("a link between two real states must be accepted");
}

// ===========================================================================
// D5 — relocations
// ===========================================================================

#[test]
fn relocations_for_a_direct_call_validate() {
    let f = direct_call_kernel();
    let relocs = f.collect_relocations();

    assert_eq!(relocs.len(), 1, "the direct call is the only relocating op");
    validate_relocs(&f, FuncId(200), &relocs)
        .expect("a relocation against the function the image contains must pass");
}

/// The fail-closed case that matters most: a call that must carry a
/// relocation and has none. The validator re-walks the instructions and
/// requires a relocation at every offset `expected_reloc` names, so an empty
/// table with a call in it is refused rather than silently accepted.
#[test]
fn a_dropped_relocation_is_refused() {
    let f = direct_call_kernel();

    match validate_relocs(&f, FuncId(200), &[]) {
        Err(RelocContractError::MissingRelocation { inst, .. }) => {
            assert_eq!(inst, MInstId(1), "the direct call is instruction 1");
        }
        other => panic!("a call with no relocation must be refused, got {other:?}"),
    }
}

#[test]
fn a_relocation_against_an_absent_function_is_refused() {
    let f = direct_call_kernel();
    let relocs = f.collect_relocations();

    // The image contains function 1 (itself) and no companions, so a
    // relocation against function 200 has nothing to resolve against.
    match validate_relocs(&f, FuncId(1), &relocs) {
        Err(RelocContractError::DanglingFunction { func }) => assert_eq!(func, FuncId(200)),
        other => panic!("a relocation against an absent function must be refused, got {other:?}"),
    }
}

#[test]
fn a_relocation_outside_the_code_is_refused() {
    let f = direct_call_kernel();
    let mut relocs = f.collect_relocations();
    relocs[0].offset = 100_000;

    match validate_relocs(&f, FuncId(200), &relocs) {
        Err(RelocContractError::OffsetOutOfCode { offset, code_size }) => {
            assert_eq!(offset, 100_000);
            assert!(code_size < 100_000);
        }
        other => panic!("a relocation outside the code must be refused, got {other:?}"),
    }
}

#[test]
fn a_duplicate_relocation_offset_is_refused() {
    let f = direct_call_kernel();
    let mut relocs = f.collect_relocations();
    // Two relocations claiming the same bytes: the loader would patch the
    // same location twice, and the second write wins.
    relocs.push(Relocation {
        offset: relocs[0].offset,
        kind: RelocKind::CodeRelative,
        target: RelocTarget::Function(FuncId(200)),
    });

    match validate_relocs(&f, FuncId(200), &relocs) {
        Err(RelocContractError::DuplicateOffset { offset }) => {
            assert_eq!(offset, relocs[0].offset)
        }
        other => panic!("a duplicate relocation offset must be refused, got {other:?}"),
    }
}

#[test]
fn a_relocation_kind_that_contradicts_its_target_is_refused() {
    let f = direct_call_kernel();
    let mut relocs = f.collect_relocations();
    // A data-relative relocation against a code symbol: the loader would
    // compute the wrong displacement entirely.
    relocs[0].kind = RelocKind::DataRelative;

    match validate_relocs(&f, FuncId(200), &relocs) {
        Err(RelocContractError::KindTargetMismatch { offset, kind, target }) => {
            assert_eq!(offset, relocs[0].offset);
            assert_eq!(kind, RelocKind::DataRelative);
            assert!(target.contains("200"), "the message names the function: {target}");
        }
        other => panic!("a contradicting relocation kind must be refused, got {other:?}"),
    }
}

#[test]
fn a_null_constant_relocation_is_refused() {
    let f = direct_call_kernel();
    let mut relocs = f.collect_relocations();
    relocs[0] = Relocation {
        offset: relocs[0].offset,
        kind: RelocKind::DataRelative,
        // Constant 0 is the null pointer, which needs no relocation at all.
        target: RelocTarget::Constant(jx_ir::ir::pcssa::ids::ConstantId(0)),
    };

    match validate_relocs(&f, FuncId(200), &relocs) {
        Err(RelocContractError::NullConstant { offset }) => assert_eq!(offset, relocs[0].offset),
        other => panic!("a null-constant relocation must be refused, got {other:?}"),
    }
}

// ===========================================================================
// The single gate
// ===========================================================================

/// The convenience entry point a backend test or a packager admission check
/// calls: it builds the three artifacts exactly as a backend does, then runs
/// all three checks. A function that passes here is one a backend can emit.
#[test]
fn the_single_gate_accepts_a_well_formed_function() {
    validate_mssa_function(&call_kernel(), FuncId(1), 0x1000)
        .expect("a producer-shaped function must pass the whole gate");
    validate_mssa_function(&all_exits(), FuncId(1), 0x1000)
        .expect("so must a function with every exit kind");
    validate_mssa_function(&direct_call_kernel(), FuncId(200), 0x1000)
        .expect("and one with a direct call resolved inside the image");
}

/// Each half of the gate must be able to refuse on its own, and the error
/// must name the half — a caller deciding whether to decline a native variant
/// needs to know which artifact is wrong.
#[test]
fn the_single_gate_names_the_half_that_failed() {
    // D3: a pointer the collector cannot trace.
    let f = call_kernel();
    let mut layout = FrameLayout::new(&f);
    set_safepoint_location(&mut layout, ValueId(100), MachineLoc::const_val());
    let table = build_exit_state_table(&f, &layout, 0x1000);
    match validate_mssa_contract(&f, FuncId(1), &layout, &table, &[]) {
        Err(jx_ir::backend::mssa::MssaContractError::Frame(_)) => {}
        other => panic!("the frame half must refuse, got {other:?}"),
    }

    // D4: a link to a state nobody built.
    let mut f = all_exits();
    f.continuation_links.push(ContinuationLink {
        from_state: StateId(42),
        to_state: StateId(999),
        kind: ContKind::Normal,
    });
    let layout = FrameLayout::new(&f);
    let table = build_exit_state_table(&f, &layout, 0x1000);
    match validate_mssa_contract(&f, FuncId(1), &layout, &table, &[]) {
        Err(jx_ir::backend::mssa::MssaContractError::Continuation(
            ExitVerifyError::DanglingLinkTarget { .. },
        )) => {}
        other => panic!("the continuation half must refuse, got {other:?}"),
    }

    // D5: a direct call with no relocation.
    let f = direct_call_kernel();
    match validate_mssa_contract(&f, FuncId(200), &FrameLayout::new(&f), &build_exit_state_table(&f, &FrameLayout::new(&f), 0), &[]) {
        Err(jx_ir::backend::mssa::MssaContractError::Relocations(
            RelocContractError::MissingRelocation { .. },
        )) => {}
        other => panic!("the relocation half must refuse, got {other:?}"),
    }
}

/// The gate sits on the compilation critical path, so its cost is part of the
/// contract: BASELINE's performance admission gates ask for compilation time
/// and exit/guard frequency, and a gate that costs more than the code it
/// guards is a gate nobody keeps enabled.
///
/// This measures rather than asserts a bound — the numbers are recorded so a
/// regression is visible, and the only hard assertion is that the work
/// reported is the work the function actually contains.
#[test]
fn the_gate_reports_what_it_cost() {
    let f = all_exits();
    let (verdict, timing) = measure_mssa_contract(&f, FuncId(1), 0x1000);

    verdict.expect("the well-formed function passes");
    assert_eq!(timing.instructions, f.insts.len(), "every instruction is walked");
    assert_eq!(timing.exits, 4, "every exit map is checked");
    assert!(timing.safepoints >= 2, "the trap and the deopt are poll sites");
    assert_eq!(timing.relocations_checked, 0, "this function relocates nothing");
    assert!(timing.total >= timing.frame, "the halves are inside the whole");
    assert!(
        timing.total >= timing.continuation,
        "the halves are inside the whole"
    );
    // A comparable single number, and one that cannot divide by zero.
    let _ = timing.ns_per_instruction();

    // An empty function must not divide by zero.
    let empty = MFunction::new(MType::Void);
    let (_, empty_timing) = measure_mssa_contract(&empty, FuncId(1), 0);
    assert_eq!(empty_timing.ns_per_instruction(), 0);
}

/// The same cost property at kernel scale.
///
/// The gate walks the function once per half, so its cost is proportional to
/// the function by construction. What must *not* happen is a half re-walking
/// the function more than once, or the halves disagreeing about how much work
/// there was — either would turn a linear gate into a quadratic one, and a
/// quadratic gate is the kind nobody keeps enabled.
///
/// So this asserts the reported work is exactly the work the function
/// contains: every instruction counted once, every poll site counted once,
/// every exit counted once. That is the non-flaky form of "the gate stays
/// cheap" — it does not depend on how fast the machine happens to be.
#[test]
fn the_gate_reports_proportional_work_at_kernel_scale() {
    let mut f = MFunction::new(MType::F64);
    // Ids far above the instruction range this function will occupy, so a
    // parameter is never also an instruction's definition.
    f.params.push((MValueId(10_000), MType::Ptr));
    f.params.push((MValueId(10_001), MType::F64));
    let entry = f.entry;

    // A load, an add, and every tenth iteration a call — the shape of a
    // numeric kernel that calls out to a helper, with the accumulator live
    // across every one of those calls.
    let mut acc = MValueId(10_001);
    let mut calls = 0usize;
    for i in 0..300u32 {
        let l = f.add_inst(
            entry,
            MOp::Load { ty: MType::F64, addr: MValueId(10_000), offset: 8 * (i % 8) as i64 },
            MType::F64,
        );
        let a = f.add_inst(
            entry,
            MOp::FAdd { ty: MType::F64, a: MValueId(l.0), b: acc },
            MType::F64,
        );
        if i % 10 == 9 {
            let c = f.add_inst(
                entry,
                MOp::Call { target: MValueId(20_000), args: vec![MValueId(a.0)], ret: MType::F64 },
                MType::F64,
            );
            acc = MValueId(c.0);
            calls += 1;
        } else {
            acc = MValueId(a.0);
        }
    }
    f.add_inst(entry, MOp::Ret { val: Some(acc) }, MType::F64);

    let (verdict, timing) = measure_mssa_contract(&f, FuncId(1), 0x1000);
    verdict.expect("a kernel-scale function must pass the whole gate");

    // Exactly the work the function contains — no half walked it twice.
    assert_eq!(timing.instructions, f.insts.len());
    assert_eq!(timing.safepoints, calls, "one poll site per call, and no others");
    assert_eq!(timing.exits, 1, "the single return");
    assert_eq!(timing.relocations_checked, 0, "an indirect call relocates nothing");

    // The halves are inside the whole, and the whole is not degenerate.
    assert!(timing.total >= timing.frame);
    assert!(timing.total >= timing.continuation);
    assert!(
        timing.total > std::time::Duration::ZERO,
        "the gate did measurable work"
    );
}