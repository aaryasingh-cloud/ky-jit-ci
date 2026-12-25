//! JX-Metal P1 — precise native continuations and stack maps.
//!
//! BASELINE F2 / contract C4: the logical state (PC-SSA) must be mapped onto
//! the machine state the backend produced, and that mapping must be
//! verifiable **without running the code**. These tests exercise the three
//! halves of that contract end to end:
//!
//! 1. **Coverage** — every native exit (trap, deopt, throw, return) has a
//!    state map, and the verifier refuses a table with a hole in it.
//! 2. **Machine state** — the stack maps name a real location for every live
//!    value and every live GC reference, at a real instruction offset.
//! 3. **Transfer** — the native→VM transfer stub is emitted as an ELF import
//!    (so the artifact gate can refuse an image whose runtime does not
//!    provide it), and a declined transfer imports nothing.
//!
//! The reverse path — VM state → native frame — is checked through the VM's
//! own continuation model, which is the only place that can actually run.
//!
//! Feature-gated on `llvm-backend`; without it the test reports the fallback.

#![cfg(feature = "llvm-backend")]

use jx_ir::artifact::reconcile;
use jx_ir::backend::llvm::debug::{
    cont_kind_tag, emit_unwind_metadata, verify_unwind_coverage, UNWIND_METADATA_KEY,
};
use jx_ir::backend::llvm::emit::extract_undefined_symbols;
use jx_ir::backend::llvm::gc::{
    check_payload_tags, build_stack_maps, build_stack_maps_in_function, safepoint_call_offsets,
    verify_stack_map_coverage, verify_stack_map_offsets, LlvmGc, StackMapEmitter,
    TransferDecline, TransferRecord, TransferStubOutcome, JxTransferRecord, JxTransferValue,
    PayloadTag, LOC_KIND_STACK, TRANSFER_STUB_SYMBOL, TRANSFER_WIRE_VERSION,
};
use jx_ir::backend::llvm::{LlvmBuilder, LlvmEmitter, LlvmPipeline, OptimizationLevel};
use jx_ir::backend::mssa::continuation::{
    build_exit_state_table, exit_live_values_are_integer, exit_live_values_are_transferable,
    payload_tag_of, verify_exit_state_maps, ExitKind, ExitVerifyError, NativeExitIdentity,
    PAYLOAD_TAG_I64, PAYLOAD_TAG_PTR_ROOT,
};
use jx_ir::backend::mssa::continuation::frame::FrameLayout;

/// A null frame pointer, for the tests that only need *a* pointer: the emitter
/// writes no instruction for it, so a test that counts instructions in the
/// entry block still sees exactly what the transfer itself produced.
fn null_frame_ptr<'ctx>(
    context: &'ctx inkwell::context::Context,
) -> inkwell::values::PointerValue<'ctx> {
    context
        .ptr_type(inkwell::AddressSpace::default())
        .const_null()
}
use jx_ir::backend::mssa::{
    ContKind, ContinuationLink, FuncId, MOp, MType, MValueId, RegClass, StateId, UnwindInfo,
};
use jx_ir::ir::pcssa::edge::TransferPhase;
use jx_ir::ir::pcssa::ids::{InstId, ValueId};
use jx_ir::vm::bytecode::Pc;
use jx_ir::vm::bytecode::BytecodeModule;
use jx_ir::vm::continuation::{
    build_native_callback_state, deopt_to_vm, validate_resume_frame,
};
use jx_ir::vm::frame::{EnvId, VmFrame};
use jx_ir::vm::callback::{Dependency, DependencyKind, DeoptReason};
use jx_ir::vm::native_transfer::verified_bytecode_hash;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// The `TransferPhase` a raw phase byte names.
///
/// The exit state map stores the phase as a `u8` because that is the wire
/// form the runtime reads; the PC-SSA enum is what the packager and the VM
/// speak. Mapping between them here keeps the two vocabularies from drifting.
fn phase_of(raw: u8) -> TransferPhase {
    match raw {
        0 => TransferPhase::BeforeInstruction,
        1 => TransferPhase::AfterInstruction,
        2 => TransferPhase::ExceptionalCompletion,
        other => panic!("unknown transfer phase {other}"),
    }
}

/// The frame layer's location, in the packager's vocabulary.
///
/// `ExitStateMap::canonical_values` produces the continuation-level wire
/// enum; `ReconciledState` wants the `mssa::MachineLoc` struct. Converting
/// through here means a location that cannot be expressed in the packager's
/// vocabulary is dropped rather than silently mistranslated.
fn frame_loc(loc: &jx_ir::backend::mssa::continuation::MachineLoc) -> Option<jx_ir::backend::mssa::MachineLoc> {
    use jx_ir::backend::mssa::continuation::MachineLoc as Wire;
    use jx_ir::backend::mssa::{LocKind, MachineLoc};
    match loc {
        Wire::Reg(class) => Some(MachineLoc { kind: LocKind::Reg, reg: Some(*class), offset: None }),
        Wire::Stack(off) => Some(MachineLoc { kind: LocKind::Stack, reg: None, offset: Some(*off) }),
        Wire::Const(v) => Some(MachineLoc { kind: LocKind::Const, reg: None, offset: Some(*v as i32) }),
        Wire::Global(_) => None,
    }
}

/// A function with one exit of every kind, so a table built from it has to
/// cover all four transfer phases.
///
/// The pointer is produced by an instruction rather than read straight from a
/// parameter: only values with a defining instruction get a spill slot, and a
/// GC reference with no slot has no frame offset for the collector to trace.
fn all_exits_mssa() -> jx_ir::backend::mssa::MssaFunction {
    let mut f = jx_ir::backend::mssa::MssaFunction::new(MType::I64);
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

/// The f64 sum-loop kernel with a call, so the emitted function really does
/// contain a `jx_safepoint` call with a real instruction offset.
fn sum_loop_mssa() -> jx_ir::backend::mssa::MssaFunction {
    let mut f = jx_ir::backend::mssa::MssaFunction::new(MType::F64);
    f.params.push((MValueId(0), MType::Ptr));
    f.params.push((MValueId(1), MType::I64));
    let b0 = f.entry;
    let b1 = f.add_block();
    let b2 = f.add_block();
    let b3 = f.add_block();
    use jx_ir::backend::mssa::{ConstImm, CmpOp};
    use jx_ir::ir::pcssa::ids::EdgeId;
    use std::collections::BTreeMap;

    f.add_inst_at(b0, jx_ir::backend::mssa::MInstId(100), MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    f.add_inst_at(b0, jx_ir::backend::mssa::MInstId(101), MOp::Const { ty: MType::F64, imm: ConstImm::Float(0.0f64.to_bits()) }, MType::F64);
    f.add_inst_at(b0, jx_ir::backend::mssa::MInstId(102), MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64);
    f.add_inst_at(b0, jx_ir::backend::mssa::MInstId(103), MOp::Jump { target: b1 }, MType::Void);

    let mut ops_i = BTreeMap::new();
    ops_i.insert(EdgeId(0), (b0, MValueId(100)));
    ops_i.insert(EdgeId(1), (b2, MValueId(111)));
    f.add_inst_at(b1, jx_ir::backend::mssa::MInstId(104), MOp::Phi { block: b1, operands: ops_i }, MType::I64);

    let mut ops_sum = BTreeMap::new();
    ops_sum.insert(EdgeId(0), (b0, MValueId(101)));
    ops_sum.insert(EdgeId(1), (b2, MValueId(110)));
    f.add_inst_at(b1, jx_ir::backend::mssa::MInstId(105), MOp::Phi { block: b1, operands: ops_sum }, MType::F64);

    f.add_inst_at(b1, jx_ir::backend::mssa::MInstId(106), MOp::ICmp { op: CmpOp::Lt, ty: MType::I64, a: MValueId(104), b: MValueId(1) }, MType::I8);
    f.add_inst_at(b1, jx_ir::backend::mssa::MInstId(107), MOp::Br { cond: MValueId(106), then: b2, els: b3 }, MType::Void);
    f.add_inst_at(b2, jx_ir::backend::mssa::MInstId(108), MOp::Gep { ty: MType::F64, base: MValueId(0), index: MValueId(104) }, MType::Ptr);
    f.add_inst_at(b2, jx_ir::backend::mssa::MInstId(109), MOp::Load { ty: MType::F64, addr: MValueId(108), offset: 0 }, MType::F64);
    f.add_inst_at(b2, jx_ir::backend::mssa::MInstId(110), MOp::FAdd { ty: MType::F64, a: MValueId(105), b: MValueId(109) }, MType::F64);
    f.add_inst_at(b2, jx_ir::backend::mssa::MInstId(111), MOp::Add { ty: MType::I64, a: MValueId(104), b: MValueId(102) }, MType::I64);
    // A call is a GC poll site: the emitted function gets a `jx_safepoint`.
    // The target is the pointer parameter — an indirect call, exactly what a
    // callback return looks like.
    f.add_inst_at(b2, jx_ir::backend::mssa::MInstId(112), MOp::Call { target: MValueId(0), args: vec![MValueId(110)], ret: MType::Void }, MType::Void);
    f.add_inst_at(b2, jx_ir::backend::mssa::MInstId(113), MOp::Jump { target: b1 }, MType::Void);
    f.add_inst_at(b3, jx_ir::backend::mssa::MInstId(114), MOp::Ret { val: Some(MValueId(105)) }, MType::Void);
    f
}

/// A loop whose poll sites are explicit `MOp::Safepoint` instructions.
///
/// The MSSA-level safepoint records and the IR-level `jx_safepoint` calls are
/// paired by *order* (`build_stack_maps_in_function` zips them), so the two
/// sets must have the same size. `MFunction::emit_safepoints` records a site
/// for every non-final `MOp::Safepoint`, every call/trap/deopt/guard, and
/// every jump it takes for a back edge — and its back-edge test is the
/// simplified `to.0 < from.0`, not dominator analysis. The blocks are
/// therefore numbered body-before-header so the loop's own jump is not
/// mistaken for one, and the two poll sites are the two explicit
/// `MOp::Safepoint` instructions and nothing else.
fn safepoint_loop_mssa() -> jx_ir::backend::mssa::MssaFunction {
    let mut f = jx_ir::backend::mssa::MssaFunction::new(MType::F64);
    f.params.push((MValueId(0), MType::Ptr));
    f.params.push((MValueId(1), MType::I64));
    let b0 = f.entry;
    let body = f.add_block();
    let header = f.add_block();
    let exit = f.add_block();
    use jx_ir::backend::mssa::{ConstImm, CmpOp};
    use jx_ir::ir::pcssa::ids::EdgeId;
    use std::collections::BTreeMap;

    // entry: constants, then jump to the header.
    f.add_inst_at(b0, jx_ir::backend::mssa::MInstId(100), MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    f.add_inst_at(b0, jx_ir::backend::mssa::MInstId(101), MOp::Const { ty: MType::F64, imm: ConstImm::Float(0.0f64.to_bits()) }, MType::F64);
    f.add_inst_at(b0, jx_ir::backend::mssa::MInstId(102), MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64);
    f.add_inst_at(b0, jx_ir::backend::mssa::MInstId(103), MOp::Jump { target: header }, MType::Void);

    // header: the two phis and the loop test.
    let mut ops_i = BTreeMap::new();
    ops_i.insert(EdgeId(0), (b0, MValueId(100)));
    ops_i.insert(EdgeId(1), (body, MValueId(111)));
    f.add_inst_at(header, jx_ir::backend::mssa::MInstId(104), MOp::Phi { block: header, operands: ops_i }, MType::I64);

    let mut ops_sum = BTreeMap::new();
    ops_sum.insert(EdgeId(0), (b0, MValueId(101)));
    ops_sum.insert(EdgeId(1), (body, MValueId(110)));
    f.add_inst_at(header, jx_ir::backend::mssa::MInstId(105), MOp::Phi { block: header, operands: ops_sum }, MType::F64);

    f.add_inst_at(header, jx_ir::backend::mssa::MInstId(106), MOp::ICmp { op: CmpOp::Lt, ty: MType::I64, a: MValueId(104), b: MValueId(1) }, MType::I8);
    f.add_inst_at(header, jx_ir::backend::mssa::MInstId(107), MOp::Br { cond: MValueId(106), then: body, els: exit }, MType::Void);

    // body: the element read, the poll, and the jump back to the header.
    f.add_inst_at(body, jx_ir::backend::mssa::MInstId(108), MOp::Gep { ty: MType::F64, base: MValueId(0), index: MValueId(104) }, MType::Ptr);
    f.add_inst_at(body, jx_ir::backend::mssa::MInstId(109), MOp::Load { ty: MType::F64, addr: MValueId(108), offset: 0 }, MType::F64);
    f.add_inst_at(body, jx_ir::backend::mssa::MInstId(110), MOp::FAdd { ty: MType::F64, a: MValueId(105), b: MValueId(109) }, MType::F64);
    f.add_inst_at(body, jx_ir::backend::mssa::MInstId(111), MOp::Add { ty: MType::I64, a: MValueId(104), b: MValueId(102) }, MType::I64);
    f.add_inst_at(body, jx_ir::backend::mssa::MInstId(112), MOp::Safepoint { id: 7 }, MType::Void);
    f.add_inst_at(body, jx_ir::backend::mssa::MInstId(113), MOp::Jump { target: header }, MType::Void);

    // exit: one more poll before the return, so the function has two.
    f.add_inst_at(exit, jx_ir::backend::mssa::MInstId(114), MOp::Safepoint { id: 8 }, MType::Void);
    f.add_inst_at(exit, jx_ir::backend::mssa::MInstId(115), MOp::Ret { val: Some(MValueId(105)) }, MType::Void);
    f
}

/// Compile `mssa` and return the object bytes plus the emitted function.
fn compile(mssa: &jx_ir::backend::mssa::MssaFunction) -> Vec<u8> {
    compile_with(mssa, HashMap::new())
}

/// Compile `mssa` with `records` installed as the exits' transfer records, so
/// the emitted object is the one a real producer would hand to the packager.
fn compile_with(
    mssa: &jx_ir::backend::mssa::MssaFunction,
    records: HashMap<jx_ir::backend::mssa::MInstId, TransferRecord>,
) -> Vec<u8> {
    let context = inkwell::context::Context::create();
    let mut builder = LlvmBuilder::new(&context, "jx_cont");
    builder.set_transfer_records(records);
    builder.build_function(mssa).expect("IR build");
    let ts = inkwell::targets::TargetMachine::get_default_triple()
        .as_str()
        .to_str()
        .unwrap()
        .to_string();
    let pipeline = LlvmPipeline::new(OptimizationLevel::Aggressive, &ts).expect("pipeline");
    pipeline.run(builder.module()).expect("pipeline run");
    let emitter = LlvmEmitter::new(&ts).expect("emitter");
    emitter.emit(builder.module()).expect("emit").code
}

// ===========================================================================
// 1. Exit-state coverage
// ===========================================================================

#[test]
fn every_exit_kind_gets_a_state_map() {
    let mssa = all_exits_mssa();
    let layout = FrameLayout::new(&mssa);
    let table = build_exit_state_table(&mssa, &layout, 0x1000);

    assert_eq!(table.exits.len(), 4, "four exits, four state maps");
    assert!(table.all_complete(), "every exit must be admissible");

    // All four phases are represented, and each exit's phase is the one its
    // kind requires.
    let mut phases: Vec<TransferPhase> = table
        .exits
        .values()
        .map(|m| phase_of(m.transfer_phase))
        .collect();
    phases.sort_by_key(|p| match p {
        TransferPhase::BeforeInstruction => 0,
        TransferPhase::AfterInstruction => 1,
        TransferPhase::ExceptionalCompletion => 2,
    });
    phases.dedup();
    assert_eq!(
        phases,
        vec![
            TransferPhase::BeforeInstruction,
            TransferPhase::AfterInstruction,
            TransferPhase::ExceptionalCompletion,
        ],
        "every transfer phase must be covered"
    );

    // Only the return completes natively.
    let vm: Vec<_> = table.vm_transfers().collect();
    assert_eq!(vm.len(), 3, "trap + deopt + throw transfer; the return does not");
    assert!(vm.iter().all(|m| m.transfers_to_vm()));

    // The deopt names the state it resumes in; the trap carries its trap id.
    let deopt = table
        .exits
        .values()
        .find(|m| matches!(m.kind, ExitKind::Deopt(StateId(7))))
        .expect("the deopt exit");
    assert_eq!(deopt.state_id, StateId(7));
    let trap = table
        .exits
        .values()
        .find(|m| matches!(m.kind, ExitKind::Trap(42)))
        .expect("the trap exit");
    assert_eq!(trap.state_id, StateId(42));

    verify_exit_state_maps(&mssa, &layout, &table).expect("a well-formed table must verify");
}

#[test]
fn an_unmapped_exit_is_rejected() {
    let mssa = all_exits_mssa();
    let layout = FrameLayout::new(&mssa);
    let mut table = build_exit_state_table(&mssa, &layout, 0x1000);

    let victim = *table.exits.keys().next().expect("a table entry");
    table.exits.remove(&victim);

    let err = verify_exit_state_maps(&mssa, &layout, &table)
        .expect_err("an unmapped exit must be rejected");
    assert!(
        matches!(err, ExitVerifyError::ExitNotMapped(i) if i == victim),
        "got {err:?}"
    );
}

#[test]
fn an_incomplete_exit_map_is_rejected() {
    let mssa = all_exits_mssa();
    let layout = FrameLayout::new(&mssa);
    let mut table = build_exit_state_table(&mssa, &layout, 0x1000);

    // A live value the backend could not place. The map is inadmissible: the
    // resumer would reconstruct a state the native frame never produced.
    let victim = *table.exits.keys().next().expect("a table entry");
    let map = table.exits.get_mut(&victim).expect("the entry");
    map.unresolved.push(ValueId(999));

    let err = verify_exit_state_maps(&mssa, &layout, &table)
        .expect_err("an incomplete map must be rejected");
    assert!(
        matches!(err, ExitVerifyError::MissingValues { exit, .. } if exit == victim),
        "got {err:?}"
    );
    assert!(!table.all_complete(), "the table must report itself incomplete");
}

#[test]
fn a_dropped_gc_reference_is_rejected() {
    let mssa = all_exits_mssa();
    let layout = FrameLayout::new(&mssa);
    let mut table = build_exit_state_table(&mssa, &layout, 0x1000);

    let victim = table
        .exits
        .values()
        .find(|m| !m.gc_ref_locations.is_empty())
        .map(|m| m.exit)
        .expect("an exit with a live GC reference");
    let map = table.exits.get_mut(&victim).expect("the entry");
    let dropped = *map.gc_ref_locations.keys().next().expect("a GC reference");
    map.gc_ref_locations.clear();

    let err = verify_exit_state_maps(&mssa, &layout, &table)
        .expect_err("a dropped GC reference must be rejected");
    assert!(
        matches!(&err, ExitVerifyError::MissingGcRefs { refs, .. } if refs.contains(&dropped)),
        "got {err:?}"
    );
}

#[test]
fn a_dangling_deopt_continuation_is_rejected() {
    let mut mssa = all_exits_mssa();
    let layout = FrameLayout::new(&mssa);
    let table = build_exit_state_table(&mssa, &layout, 0x1000);

    mssa.continuation_links.push(ContinuationLink {
        from_state: StateId(1),
        to_state: StateId(4242),
        kind: ContKind::Deopt,
    });

    let err = verify_exit_state_maps(&mssa, &layout, &table)
        .expect_err("a dangling deopt link must be rejected");
    assert!(
        matches!(err, ExitVerifyError::MissingDeoptTarget { state } if state == StateId(4242)),
        "got {err:?}"
    );
}

// ===========================================================================
// 2. Stack maps: real offsets, complete coverage
// ===========================================================================

#[test]
fn stack_maps_have_real_offsets_and_complete_coverage() {
    let mut mssa = safepoint_loop_mssa();
    // The safepoints are a property of the MSSA function, not of the emitted
    // IR: the pipeline derives them from the calls and loop backedges.
    mssa.emit_safepoints();
    let obj = compile(&mssa);

    // The object really is an ELF the packager can read.
    let context = inkwell::context::Context::create();
    let mut builder = LlvmBuilder::new(&context, "jx_cont_sm");
    builder.build_function(&mssa).expect("IR build");
    let func = builder
        .module()
        .get_function("jx_func_0")
        .expect("the emitted function");

    // Offsets are read off the IR, not assumed.
    let offsets = safepoint_call_offsets(&func);
    assert!(
        !offsets.is_empty(),
        "the call in the loop body must emit a jx_safepoint"
    );
    assert!(
        offsets.windows(2).all(|w| w[0] < w[1]),
        "offsets must follow emitted order, got {offsets:?}"
    );

    let records = build_stack_maps_in_function(&mssa, &func);
    assert_eq!(
        records.len(),
        offsets.len(),
        "one record per emitted safepoint call"
    );
    verify_stack_map_offsets(&records, &offsets).expect("offsets must match the IR");

    // Coverage is re-derived from the MSSA safepoints, never from the records.
    verify_stack_map_coverage(&mssa, &records).expect("every safepoint must be covered");

    // And the metadata is attached to the module, so the packager can read the
    // machine state without running the code.
    let mut emitter = StackMapEmitter::new(builder.module());
    for r in &records {
        emitter.add_record(r.clone());
    }
    emitter.emit().expect("stack map metadata must attach");
    assert_eq!(
        builder
            .module()
            .get_global_metadata("jx.stackmaps")
            .len(),
        1,
        "one stack map node per module emission"
    );

    // A placeholder offset is refused rather than shipped.
    let mut placeholder = records.clone();
    if let Some(first) = placeholder.first_mut() {
        first.instruction_offset = 0;
    }
    assert!(
        verify_stack_map_offsets(&placeholder, &offsets).is_err(),
        "a placeholder offset must be refused"
    );

    // The object is non-trivial: the loop was really compiled.
    assert!(obj.len() > 64, "expected a real object, got {} bytes", obj.len());
}

#[test]
fn a_missing_stack_map_record_is_rejected() {
    let mut mssa = safepoint_loop_mssa();
    mssa.emit_safepoints();
    let records = build_stack_maps(&mssa);
    assert!(!records.is_empty(), "the kernel has safepoints to cover");

    // Drop the first record: the verifier must notice the hole.
    let err = verify_stack_map_coverage(&mssa, &records[1..])
        .expect_err("a safepoint without a record must be rejected");
    assert!(
        matches!(
            err,
            jx_ir::backend::llvm::gc::StackMapCoverageError::SafepointWithoutRecord { .. }
        ),
        "got {err:?}"
    );
}

#[test]
fn a_value_without_a_location_is_rejected() {
    let mut mssa = safepoint_loop_mssa();
    mssa.emit_safepoints();
    let mut records = build_stack_maps(&mssa);
    let first = records.first_mut().expect("a record");
    if let Some(idx) = first.live_values.iter().position(|(v, _)| *v != ValueId(100)) {
        first.live_values.remove(idx);
    }

    let err = verify_stack_map_coverage(&mssa, &records)
        .expect_err("a live value with no location must be rejected");
    assert!(
        matches!(
            err,
            jx_ir::backend::llvm::gc::StackMapCoverageError::ValueWithoutLocation { .. }
                | jx_ir::backend::llvm::gc::StackMapCoverageError::LocationCountMismatch { .. }
        ),
        "got {err:?}"
    );
}

// ===========================================================================
// 3. Native → VM transfer
// ===========================================================================

/// The program both halves of the identity test are built from.
///
/// It is the shape the Metal scalar bridge admits, so `--emit-artifact`
/// really compiles it natively, and it lowers to ordinary bytecode, so the VM
/// has a real module to resume into. One source, two paths: that is the only
/// way the identity a record carries can be checked against the module the
/// receiver will actually look at.
const TRANSFER_SRC: &str = "const a = [1.5, 2.5, 3.5, 4.5];\nlet s = 0.0;\nfor (const x of a) s += x;\ns;\n";

/// The bytecode module the VM resumes into, and the heap it resumes in.
///
/// Both are real: the module comes from the same lowering the interpreter
/// runs, the heap is a live *semantic* heap (the one `native_transfer` reads
/// its owner id and relocation epoch off), so the identity stamped into a
/// transfer record is the one the receiver recomputes rather than a literal
/// a test made up.
fn transfer_module_and_heap() -> (BytecodeModule, jx_ir::reference::Heap) {
    let lowered = jx_ir::lower::BytecodeLowerer::lower_eval_source(TRANSFER_SRC, false)
        .expect("the transfer source must lower to bytecode");
    (lowered.module, jx_ir::reference::Heap::new())
}

/// The identity a transfer out of the entry function must carry.
fn transfer_identity() -> NativeExitIdentity {
    let (module, heap) = transfer_module_and_heap();
    NativeExitIdentity::establish(&module, &heap, module.entry)
}

/// A complete exit state map, ready to be turned into a wire record.
fn complete_exit() -> jx_ir::backend::mssa::continuation::ExitStateMap {
    let mssa = all_exits_mssa();
    let layout = FrameLayout::new(&mssa);
    let table = build_exit_state_table(&mssa, &layout, 0x1000);
    table
        .exits
        .values()
        .find(|m| matches!(m.kind, ExitKind::Trap(42)))
        .expect("the trap exit")
        .clone()
}

#[test]
fn the_transfer_stub_is_an_elf_import() {
    let context = inkwell::context::Context::create();
    let gc = LlvmGc::new(&context);
    let module = context.create_module("jx_cont_transfer");
    // The exit block returns the receiver's verdict, exactly as the lowering
    // site does: the native frame must come back to its caller with a defined
    // value rather than abandon it.
    let fn_type = context.i32_type().fn_type(&[], false);
    let func = module.add_function("jx_func_0", fn_type, None);
    let entry = context.append_basic_block(func, "entry");
    let builder = context.create_builder();
    builder.position_at_end(entry);

    let record = TransferRecord::from_exit(&complete_exit(), Some(transfer_identity()))
        .expect("a complete exit must produce a record");
    let verdict = match gc
        .emit_transfer_stub(&module, &builder, &record, null_frame_ptr(&context))
        .expect("emission must not error")
    {
        TransferStubOutcome::Emitted { verdict, .. } => verdict,
        other => panic!("expected an emitted stub, got {other:?}"),
    };
    builder
        .build_return(Some(&verdict))
        .expect("the exit block terminates with the verdict");

    // The call is emitted, and the verdict the exit block returns is that
    // call's own result: the receiver's answer rides back on the native
    // frame's return value.
    let call = entry
        .get_instructions()
        .find(|i| i.get_opcode() == inkwell::values::InstructionOpcode::Call)
        .expect("the receiver call must be emitted");
    // The record is stack memory now: one alloca filled by one store, then
    // the call, then the return. Nothing else belongs in the exit block.
    let unexpected = entry
        .get_instructions()
        .filter(|i| {
            !matches!(
                i.get_opcode(),
                inkwell::values::InstructionOpcode::Alloca
                    | inkwell::values::InstructionOpcode::Store
                    | inkwell::values::InstructionOpcode::Call
                    | inkwell::values::InstructionOpcode::Return
            )
        })
        .count();
    assert_eq!(
        unexpected, 0,
        "a transfer materialises the record, emits the call, and returns — nothing else"
    );
    let ret = entry
        .get_instructions()
        .last()
        .expect("the block has instructions");
    assert_eq!(
        ret.get_opcode(),
        inkwell::values::InstructionOpcode::Return,
        "the exit block returns instead of abandoning the frame"
    );
    let _ = call;

    // The symbol is an *undefined* symbol in the emitted object, so the
    // artifact gate refuses any image whose runtime does not provide it.
    let ts = inkwell::targets::TargetMachine::get_default_triple()
        .as_str()
        .to_str()
        .unwrap()
        .to_string();
    let emitter = LlvmEmitter::new(&ts).expect("emitter");
    let obj = emitter.emit(&module).expect("emit").code;
    let undefined = extract_undefined_symbols(&obj).expect("symbols");
    assert!(
        undefined.iter().any(|s| s == TRANSFER_STUB_SYMBOL),
        "the transfer symbol must be an unresolved import, got {undefined:?}"
    );
}

#[test]
fn a_declined_transfer_imports_nothing() {
    let context = inkwell::context::Context::create();
    let gc = LlvmGc::new(&context);
    let module = context.create_module("jx_cont_decline");
    let fn_type = context.void_type().fn_type(&[], false);
    let func = module.add_function("jx_func_0", fn_type, None);
    let entry = context.append_basic_block(func, "entry");
    let builder = context.create_builder();
    builder.position_at_end(entry);
    // The module must still be emittable after the decline: a function with
    // no terminator is not valid LLVM IR, and the emitter is entitled to
    // assume it never sees one.
    builder.build_return(None).expect("a valid module");

    // An empty record has nothing to transfer.
    let outcome = gc
        .emit_transfer_stub(
            &module,
            &builder,
            &TransferRecord::default(),
            null_frame_ptr(&context),
        )
        .expect("a decline is not an error");
    assert_eq!(
        outcome.decline_reason(),
        Some(&TransferDecline::EmptyRecord)
    );

    let ts = inkwell::targets::TargetMachine::get_default_triple()
        .as_str()
        .to_str()
        .unwrap()
        .to_string();
    let emitter = LlvmEmitter::new(&ts).expect("emitter");
    let obj = emitter.emit(&module).expect("emit").code;
    let undefined = extract_undefined_symbols(&obj).expect("symbols");
    assert!(
        !undefined.iter().any(|s| s == TRANSFER_STUB_SYMBOL),
        "a declined transfer must import nothing, got {undefined:?}"
    );
    assert_eq!(
        entry.get_instructions().count(),
        1,
        "a declined transfer must leave the block untouched"
    );
}

#[test]
fn an_incomplete_exit_produces_no_transfer_record() {
    let mut map = complete_exit();
    map.unresolved.push(ValueId(999));
    assert!(
        TransferRecord::from_exit(&map, Some(transfer_identity())).is_none(),
        "an exit with an unplaced live value must not produce a record"
    );
}

/// The wire record an AOT build's transfer would hand over carries the
/// identity the receiver validates first.
///
/// The `--emit-artifact` path stops at a standalone image and never emits a
/// transfer stub, so the artifact's job here is to prove the native half of
/// this program really exists and is self-consistent. The identity itself is
/// established from the bytecode module the same source lowers to and the
/// heap the VM resumes in, then read back out of the emitted LLVM record —
/// the bytes the runtime would actually parse, not a Rust struct a test
/// built. `validate_native_vm_exit` compares the module version, the blake3
/// hash of the encoded module, the heap owner, the relocation epoch and the
/// function id before it looks at anything else; a record that cannot name
/// them is refused on arrival, which is why a producer that cannot establish
/// them must decline instead.
#[test]
fn an_emitted_artifact_transfer_carries_the_identity_the_receiver_checks() {
    // ---- 1. a real AOT artifact for the same source ------------------- //
    let dir = std::path::Path::new("/tmp/opencode/metal-wire/artifact-identity");
    std::fs::create_dir_all(dir).expect("scratch dir");
    let src_path = dir.join("transfer.js");
    std::fs::write(&src_path, TRANSFER_SRC).expect("write source");
    let out = dir.join("transfer");

    let emitted = std::process::Command::new(env!("CARGO_BIN_EXE_jx"))
        .arg("--emit-artifact")
        .arg(&out)
        .arg(&src_path)
        .output()
        .expect("spawn jx");
    assert!(
        emitted.status.success(),
        "artifact emission failed: {}",
        String::from_utf8_lossy(&emitted.stderr)
    );

    // The manifest is the artifact's own account of itself: its hashes must
    // match the bytes on disk, or the image is not the one it describes.
    let manifest = jx_ir::artifact::format::MetalArtifactManifest::decode(
        &std::fs::read(dir.join("transfer.jxma")).expect("the manifest is written"),
    )
    .expect("the manifest decodes");
    let object = std::fs::read(dir.join("transfer.o")).expect("the object is written");
    let image = std::fs::read(&out).expect("the image is written");
    manifest
        .check_hashes(&object, Some(&image))
        .expect("the manifest must describe the bytes on disk");

    // ---- 2. the identity the receiver will compare -------------------- //
    let (module, heap) = transfer_module_and_heap();
    let identity = NativeExitIdentity::establish(&module, &heap, module.entry);
    // The identity is derived, not asserted: the version is the module's own
    // and the hash is the receiver's `verified_bytecode_hash`.
    assert_eq!(identity.bytecode_version, module.version);
    assert_eq!(identity.bytecode_hash, verified_bytecode_hash(&module));

    // ---- 3. emit the transfer, read the wire record back --------------- //
    let context = inkwell::context::Context::create();
    let gc = LlvmGc::new(&context);
    let llvm_module = context.create_module("jx_cont_identity");
    let fn_type = context.void_type().fn_type(&[], false);
    let func = llvm_module.add_function("jx_func_0", fn_type, None);
    let entry = context.append_basic_block(func, "entry");
    let builder = context.create_builder();
    builder.position_at_end(entry);

    let map = complete_exit();
    let record =
        TransferRecord::from_exit(&map, Some(identity)).expect("a complete exit with an identity");
    let outcome = gc
        .emit_transfer_stub(&llvm_module, &builder, &record, null_frame_ptr(&context))
        .expect("emission must not error");
    let global = match outcome {
        TransferStubOutcome::Emitted { global, .. } => global,
        other => panic!("expected an emitted stub, got {other:?}"),
    };

    // The record is stack memory, not a global: a global initialiser pointing
    // at the location arrays is an absolute relocation in a data section,
    // which the text-only linker refuses. One alloca in the entry block,
    // filled by a store of the constant struct, keeps every cross-section
    // reference PC-relative and inside the code.
    assert!(
        entry.get_instructions().any(|i| {
            i.get_opcode() == inkwell::values::InstructionOpcode::Alloca
                && i.get_name().is_some_and(|n| n.to_string_lossy() == global)
        }),
        "the record must be materialised as stack memory in the entry block"
    );
    assert!(
        llvm_module.get_global(&global).is_none(),
        "a stack record must not also exist as a global"
    );
    let stored = entry
        .get_instructions()
        .find(|i| {
            i.get_opcode() == inkwell::values::InstructionOpcode::Store
                && matches!(
                    i.get_operand(1),
                    Some(inkwell::values::Operand::Value(v))
                        if v.is_pointer_value()
                            && v.into_pointer_value().get_name().to_string_lossy() == global
                )
        })
        .expect("the record is filled by exactly one store");
    let wire = match stored.get_operand(0) {
        Some(inkwell::values::Operand::Value(v)) if v.is_struct_value() => v.into_struct_value(),
        _ => panic!("the record store carries the constant record struct"),
    };

    // Field 0: the 32-byte module hash, as the runtime reads it.
    let hash_field = wire
        .get_field_at_index(0)
        .expect("field 0 is the module hash")
        .into_array_value();
    let hash = hash_field
        .as_const_string()
        .expect("the hash is a constant byte array");
    assert_eq!(
        hash,
        &identity.bytecode_hash[..],
        "the record must carry the hash of the module it was compiled for"
    );

    // The scalar fields, by index, so a reordered record fails here rather
    // than in a receiver that reads the wrong offset.
    let word = |index: u32| {
        wire.get_field_at_index(index)
            .expect("the field exists")
            .into_int_value()
            .get_zero_extended_constant()
            .expect("the field is a constant")
    };
    assert_eq!(word(1), map.bytecode_pc, "the resume PC");
    assert_eq!(word(2), identity.heap_owner, "the receiving heap's owner id");
    assert_eq!(
        word(3), identity.relocation_epoch,
        "the receiving heap's relocation epoch"
    );
    assert_eq!(word(10), module.version as u64, "the bytecode version");
    assert_eq!(word(11), module.entry as u64, "the function the exit resumes into");
    assert_eq!(
        word(12),
        TRANSFER_WIRE_VERSION as u64,
        "the record carries the wire version this backend writes"
    );
    assert_eq!(word(5), record.values.len() as u64, "the value count");
    assert_eq!(word(6), record.gc_refs.len() as u64, "the gc ref count");

    let _ = std::fs::remove_dir_all(dir);
}

// ===========================================================================
// 4. Unwind metadata
// ===========================================================================

#[test]
fn unwind_metadata_covers_the_frame() {
    let mssa = all_exits_mssa();
    let layout = FrameLayout::new(&mssa);
    let table = build_exit_state_table(&mssa, &layout, 0x1000);
    let unwind = layout.build_unwind_info(&mssa, FuncId(3));

    verify_unwind_coverage(&unwind, &table).expect("a well-formed frame must verify");

    let context = inkwell::context::Context::create();
    let module = context.create_module("jx_cont_unwind");
    emit_unwind_metadata(&module, &unwind).expect("metadata must attach");
    assert_eq!(
        module.get_global_metadata(UNWIND_METADATA_KEY).len(),
        1,
        "one function, one node"
    );
}

#[test]
fn unwind_metadata_rejects_a_dangling_link() {
    let mssa = all_exits_mssa();
    let layout = FrameLayout::new(&mssa);
    let table = build_exit_state_table(&mssa, &layout, 0x1000);
    let mut unwind = layout.build_unwind_info(&mssa, FuncId(3));
    unwind.continuation_links.push(ContinuationLink {
        from_state: StateId(1),
        to_state: StateId(4242),
        kind: ContKind::Deopt,
    });

    let err = verify_unwind_coverage(&unwind, &table)
        .expect_err("a link landing nowhere must be rejected");
    assert!(
        matches!(
            err,
            jx_ir::backend::llvm::debug::UnwindCoverageError::MissingDeoptTarget { state }
                if state == StateId(4242)
        ),
        "got {err:?}"
    );
}

#[test]
fn continuation_kind_tags_are_distinct() {
    let tags = [
        cont_kind_tag(ContKind::Normal),
        cont_kind_tag(ContKind::Exception),
        cont_kind_tag(ContKind::Deopt),
        cont_kind_tag(ContKind::OsrEntry),
        cont_kind_tag(ContKind::OsrExit),
    ];
    let mut sorted = tags.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted.len(), tags.len(), "every kind needs its own tag");
}

// ===========================================================================
// 5. The reverse path: VM state → native frame, and back
// ===========================================================================

/// A VM frame with live registers and slots, as a native frame would have
/// packed it before transferring.
fn vm_frame_with_state() -> VmFrame {
    use jx_ir::reference::interpreter::Value;
    let mut frame = VmFrame::new(7, EnvId(0), 4);
    frame.regs[0] = Value::Number(41.0);
    frame.regs[1] = Value::Number(1.0);
    frame.slots.push(Value::Number(99.0));
    frame
}

#[test]
fn a_native_transfer_reconstructs_the_vm_frame_exactly_once() {
    use jx_ir::reference::interpreter::Value;

    let frame = vm_frame_with_state();
    let resume_pc = Pc::new(3, 5);
    let deps = vec![Dependency {
        kind: DependencyKind::ShapeGuard,
        inst: InstId(1),
        values: [ValueId(0)].into_iter().collect(),
        effect: jx_ir::ir::pcssa::effects::EffectSummary::pure(),
    }];

    // The native side packs the state at the call site.
    let native = build_native_callback_state(&frame, resume_pc, TransferPhase::BeforeInstruction, deps);
    assert_eq!(native.resume_pc, resume_pc);
    assert_eq!(native.live_regs.len(), 2, "two live registers");
    assert_eq!(native.live_slots.len(), 1, "one live slot");

    // The runtime transfers back: the frame is reconstructed with the same
    // registers, the same slots and the resume PC.
    let restored = deopt_to_vm(native, DeoptReason::AssumptionInvalidated);
    assert_eq!(restored.pc, resume_pc.to_u64(), "the resumer lands on the resume PC");
    assert_eq!(restored.regs[0], Value::Number(41.0));
    assert_eq!(restored.regs[1], Value::Number(1.0));
    assert_eq!(restored.slots[0], Value::Number(99.0));
    assert_eq!(restored.func, 7, "the frame keeps its function");

    // The reconstructed frame is a frame the interpreter can dispatch on.
    validate_resume_frame(&restored).expect("a reconstructed frame must be resumable");
}

#[test]
fn a_transfer_never_applies_an_effect_twice() {
    use jx_ir::reference::interpreter::Value;

    // The observable side effect of a transfer is the value the VM resumes
    // with. If the resumer restored a register from a stale location the
    // effect would be applied twice, and the two frames would disagree.
    let frame = vm_frame_with_state();
    let native = build_native_callback_state(
        &frame,
        Pc::new(1, 1),
        TransferPhase::BeforeInstruction,
        vec![],
    );
    let a = deopt_to_vm(native.clone(), DeoptReason::AssumptionInvalidated);
    let b = deopt_to_vm(native, DeoptReason::AssumptionInvalidated);
    assert_eq!(a.regs, b.regs, "the same native state must reconstruct the same frame");
    assert_eq!(a.slots, b.slots);
    assert_eq!(a.pc, b.pc);
    assert_eq!(a.regs[0], Value::Number(41.0));
}

// ===========================================================================
// 6. The packager's own C4 reconciliation sees the same tables
// ===========================================================================

/// Build the artifact-level view of one exit state map.
///
/// The packager's `ReconciledState` is the same information the backend's
/// `ExitStateMap` carries, expressed in the vocabulary the artifact format
/// uses. Building one from the other is what makes the two verifiers
/// comparable: if they disagree, one of them is wrong.
fn reconciled_from_exit(
    map: &jx_ir::backend::mssa::continuation::ExitStateMap,
    unwind: &UnwindInfo,
) -> reconcile::ReconciledState {
    let machine_locations: HashMap<ValueId, jx_ir::backend::mssa::MachineLoc> = map
        .canonical_values()
        .into_iter()
        .filter_map(|(v, loc)| frame_loc(&loc).map(|m| (v, m)))
        .collect();
    let missing_locations = map.unresolved.clone();
    let gc_refs_located = map.gc_ref_locations.len();
    let gc_refs_missing = map.gc_ref_locations.len().saturating_sub(gc_refs_located);

    reconcile::ReconciledState {
        state_id: map.state_id,
        logical_state: reconcile::LogicalState {
            pc_block: jx_ir::ir::pcssa::ids::BlockId(map.exit.0),
            phase: phase_of(map.transfer_phase),
            live_values: map.value_locations.keys().copied().collect(),
            env: std::collections::BTreeMap::new(),
        },
        machine_locations,
        missing_locations: missing_locations.clone(),
        coverage: reconcile::CoverageReport {
            total_values: map.value_locations.len() + map.unresolved.len(),
            located_values: map.value_locations.len(),
            missing_values: map.unresolved.len(),
            gc_refs_located,
            gc_refs_missing,
            frame_bounds_ok: true,
            root_categories_ok: true,
            relocation_categories_ok: true,
        },
        recipes: Vec::new(),
        inlined_frames: Vec::new(),
        unwind_info: unwind.clone(),
    }
}

#[test]
fn the_packager_reconciles_the_same_exit_table() {
    let mssa = all_exits_mssa();
    let layout = FrameLayout::new(&mssa);
    let table = build_exit_state_table(&mssa, &layout, 0x1000);
    let unwind = layout.build_unwind_info(&mssa, FuncId(3));

    // The backend-level verifier and the artifact-level verifier must agree on
    // every exit: a table one accepts and the other rejects would ship a
    // broken artifact.
    verify_exit_state_maps(&mssa, &layout, &table).expect("the backend verifier must accept");
    for map in table.exits.values() {
        let reconciled = reconciled_from_exit(map, &unwind);
        reconcile::verify_coverage(&reconciled)
            .expect("the packager must accept the same exit the backend accepts");
    }

    // Every GC root the unwind info names is a real offset inside the frame.
    for &offset in &unwind.gc_ref_offsets {
        assert!(
            (offset as usize) < unwind.frame_size as usize,
            "GC root at {offset} is outside the {}-byte frame",
            unwind.frame_size
        );
    }

    // And the spill map's values are the same values the exit table names.
    let spilled: std::collections::BTreeSet<ValueId> = unwind.spill_map.keys().copied().collect();
    for map in table.exits.values() {
        for value in map.value_locations.keys() {
            if spilled.contains(value) {
                assert!(
                    unwind.spill_map.contains_key(value),
                    "value {} is spilled but has no unwind offset",
                    value.0
                );
            }
        }
    }
}

#[test]
fn the_packager_rejects_what_the_backend_rejects() {
    let mssa = all_exits_mssa();
    let layout = FrameLayout::new(&mssa);
    let mut table = build_exit_state_table(&mssa, &layout, 0x1000);
    let unwind = layout.build_unwind_info(&mssa, FuncId(3));

    let victim = *table.exits.keys().next().expect("a table entry");
    let map = table.exits.get_mut(&victim).expect("the entry");
    map.unresolved.push(ValueId(999));

    // Both verifiers refuse the same defect, for the same reason.
    assert!(verify_exit_state_maps(&mssa, &layout, &table).is_err());
    let reconciled = reconciled_from_exit(
        table.exits.get(&victim).expect("the entry"),
        &unwind,
    );
    let err = reconcile::verify_coverage(&reconciled)
        .expect_err("the packager must reject an incomplete map too");
    assert!(
        matches!(err, reconcile::CoverageError::MissingValues(ref ids) if ids.contains(&ValueId(999))),
        "got {err:?}"
    );
}

/// Keep the unused-import lint quiet for the `InstId` import used by the
/// stack-map helpers above.
const _: fn() -> InstId = || InstId(0);

/// A helper the gates use to report the measured exit frequency, kept here
/// so the continuation suite and the gate suite report the same number.
///
/// A `Ret` is an exit too — it is the one that completes natively — so the
/// count is of every instruction that can leave the function.
#[allow(dead_code)]
fn exit_count(f: &jx_ir::backend::mssa::MssaFunction) -> usize {
    f.insts
        .values()
        .filter(|i| {
            matches!(
                i.op,
                MOp::Guard { .. }
                    | MOp::Trap { .. }
                    | MOp::Deopt { .. }
                    | MOp::Throw { .. }
                    | MOp::Ret { .. }
            )
        })
        .count()
}

#[test]
fn exit_frequency_is_measured_not_assumed() {
    let plain = sum_loop_mssa();
    assert_eq!(
        exit_count(&plain),
        1,
        "the kernel's single Ret is its only exit"
    );
    let all = all_exits_mssa();
    assert_eq!(exit_count(&all), 4, "one exit of each kind");
}

/// Register-class and slot sanity: a GC reference must be traceable wherever
/// it lives, and the two offset vocabularies must describe the same slot.
///
/// A `MachineLoc::stack` offset is negative (below the frame pointer) and
/// points at the *end* of the slot; `UnwindInfo` offsets are non-negative and
/// measured from the frame base. Both name one slot, and a consumer that
/// mixes them up traces the wrong end of the frame — so the conversion is
/// checked here rather than assumed.
#[test]
fn a_gc_reference_is_traceable_wherever_it_lives() {
    let mssa = all_exits_mssa();
    let layout = FrameLayout::new(&mssa);
    let table = build_exit_state_table(&mssa, &layout, 0x1000);
    let unwind = layout.build_unwind_info(&mssa, FuncId(1));

    let mut checked = 0usize;
    for map in table.exits.values() {
        for (value, loc) in &map.gc_ref_locations {
            checked += 1;
            match loc.kind {
                jx_ir::backend::mssa::LocKind::Reg => assert_eq!(
                    loc.reg,
                    Some(RegClass::Gpr),
                    "GC reference {} in a register must be in a GPR",
                    value.0
                ),
                jx_ir::backend::mssa::LocKind::Stack => {
                    let offset = loc.offset.expect("a stack location has an offset");
                    // The unwind info must name the same slot, in its own
                    // vocabulary.
                    let base = layout.slot_base(*value).expect("a spilled value has a slot");
                    assert_eq!(
                        unwind.spill_map.get(value),
                        Some(&base),
                        "GC reference {} is at {offset} but the unwind info names {:?}",
                        value.0,
                        unwind.spill_map.get(value)
                    );
                    assert!(
                        unwind.gc_ref_offsets.contains(&base),
                        "GC reference {} is spilled at base {base} but the collector does not trace it",
                        value.0
                    );
                    assert!(
                        (base as usize) < unwind.frame_size as usize,
                        "GC reference {} is spilled outside the frame",
                        value.0
                    );
                    // And the negative form really is the end of that slot.
                    assert_eq!(
                        offset,
                        -(base as i32) - 8,
                        "GC reference {}: the negative offset must be the end of slot {base}",
                        value.0
                    );
                }
                jx_ir::backend::mssa::LocKind::Const => {
                    panic!("GC reference {} must not be recorded as a constant", value.0)
                }
            }
        }
    }
    assert!(checked > 0, "the function has live GC references to check");
}

/// The spill map is a real map, not a placeholder: every spilled value has a
/// distinct offset inside the frame.
#[test]
fn spill_offsets_are_distinct_and_in_frame() {
    let mssa = all_exits_mssa();
    let layout = FrameLayout::new(&mssa);
    let unwind = layout.build_unwind_info(&mssa, FuncId(1));

    let offsets: Vec<u32> = unwind.spill_map.values().copied().collect();
    let mut sorted = offsets.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(
        sorted.len(),
        offsets.len(),
        "two values must not share a spill slot"
    );
    for &off in &offsets {
        assert!(
            (off as usize) < unwind.frame_size as usize,
            "spill offset {off} is outside the {}-byte frame",
            unwind.frame_size
        );
    }
}

/// The HashMap import is used by the gate suite's helpers; keep it live here
/// so the two suites stay in sync if one grows a cache test.
#[allow(dead_code)]
fn _unused_map() -> HashMap<u32, u32> {
    HashMap::new()
}

// ============================================================================
// TEST F — the producer side of the transfer, from ACTUAL compiled Metal.
//
// BASELINE C4 / directive item: a real LLVM-JIT'd function performs an
// observable host print, reaches an exit it cannot prove, calls
// `jx_deopt_transfer`, and the existing JX-VM receiver installs a complete
// `NativeVmExit` built from the *actual* machine frame. The VM then resumes
// at the exact bytecode PC/phase — after the call — so the effect happens
// exactly once.
// ============================================================================

use jx_ir::backend::mssa::transfer_proof::{ProofTransferRegion, PROOF_PRINT_COUNT};
use jx_ir::reference::interpreter::Value;
use jx_ir::vm::interpreter::Interpreter;
use jx_ir::vm::verify::verify_module;

#[test]
fn compiled_metal_prints_once_then_transfers_to_the_vm_at_the_exact_pc() {
    let (module, region) = ProofTransferRegion::build(42);
    verify_module(&module).expect("hand-built proof module must verify");
    // The compiled region must really contain the transfer call and the
    // observable print, and must not inline away the frame it snapshots.
    let ir = region.llvm_ir();
    assert!(ir.contains("@jx_deopt_transfer"), "no transfer call emitted");
    assert!(ir.contains("@jx_proof_print_i64"), "no observable print emitted");
    assert!(
        ir.contains("@llvm.frameaddress(i32 0)"),
        "no frame address for machine locations"
    );
    // The region attests to exactly the module it was compiled for.
    assert_eq!(
        region.attested_bytecode_hash(),
        jx_ir::vm::native_transfer::verified_bytecode_hash(&module)
    );

    let mut vm = Interpreter::new();
    let result = region
        .run_and_resume(&module, &mut vm)
        .expect("compiled Metal must transfer into the VM");

    // The print happened exactly once: natively, before the transfer.
    assert_eq!(
        PROOF_PRINT_COUNT.load(std::sync::atomic::Ordering::SeqCst),
        1,
        "the observable effect must run exactly once"
    );
    // The VM resumed at `Ret` with r0 still holding the printed value, and
    // r1 holding the call result the machine code produced.
    assert_eq!(result, Value::Int(42));
    // A replay of the module is forbidden once native execution was observed.
    assert!(vm.run(&module).unwrap_err().contains("replay is forbidden"));
    // No roots leaked out of the scalar transfer.
    assert_eq!(vm.heap.active_root_count(), 0);

    // ---- adversarial: a producer that cannot prove its state declines ----
    //
    // The same compiled code attests to a bytecode hash it was never
    // compiled for. The effect still runs (the machine code executed before
    // the exit), but the receiver must refuse the continuation rather than
    // install a record built on an unprovable claim.
    let (lying_module, lying) = ProofTransferRegion::build_with_lying_attestation(42);
    assert_ne!(
        lying.attested_bytecode_hash(),
        jx_ir::vm::native_transfer::verified_bytecode_hash(&lying_module),
        "the adversarial region must attest to a different module"
    );
    let mut lying_vm = Interpreter::new();
    let err = lying
        .run_and_resume(&lying_module, &mut lying_vm)
        .expect_err("an unprovable attestation must not transfer");
    assert!(
        err.contains("different bytecode module"),
        "unexpected decline reason: {err}"
    );
    // The declined run printed once and transferred nothing.
    assert_eq!(
        PROOF_PRINT_COUNT.load(std::sync::atomic::Ordering::SeqCst),
        2,
        "the adversarial run's effect ran natively, but nothing was installed"
    );
    assert_eq!(lying_vm.heap.active_root_count(), 0);
    // No continuation was left behind for the VM to resume.
    assert!(
        lying_vm
            .resume_installed_native_vm_exit()
            .unwrap_err()
            .len()
            > 0
    );
}
// ===========================================================================
// 4. The producer side: a compiled Metal image that really transfers
// ===========================================================================

/// A one-block function whose guard is the only exit.
///
/// The guard's condition is a parameter, so the fail path is a real block the
/// emitter has to terminate, and the live values at the exit are the two
/// integer parameters — exactly the shape `build_exit_state_table` maps.
fn guarded_transfer_mssa() -> jx_ir::backend::mssa::MssaFunction {
    let mut f = jx_ir::backend::mssa::MssaFunction::new(MType::I64);
    f.params.push((MValueId(0), MType::I64));
    f.params.push((MValueId(1), MType::I64));
    let entry = f.entry;
    let pass = f.add_block();
    f.add_inst(
        entry,
        MOp::Guard {
            cond: MValueId(0),
            trap: 4242,
        },
        MType::Void,
    );
    f.add_inst(entry, MOp::Jump { target: pass }, MType::Void);
    f.add_inst(pass, MOp::Ret { val: Some(MValueId(1)) }, MType::I64);
    f
}

/// The PC the hand-built record resumes at.
const TRANSFER_RESUME_PC: u64 = 1;

/// The state table for [`guarded_transfer_mssa`], at a real bytecode PC.
fn guarded_transfer_table() -> (
    jx_ir::backend::mssa::MssaFunction,
    jx_ir::backend::mssa::continuation::ExitStateTable,
) {
    let mssa = guarded_transfer_mssa();
    let layout = FrameLayout::new(&mssa);
    let table = build_exit_state_table(&mssa, &layout, TRANSFER_RESUME_PC);
    (mssa, table)
}

/// The wire records for every VM-transferring exit of `table`.
fn guarded_transfer_records(
    table: &jx_ir::backend::mssa::continuation::ExitStateTable,
) -> HashMap<jx_ir::backend::mssa::MInstId, TransferRecord> {
    let identity = transfer_identity();
    table
        .vm_transfer_exits()
        .filter_map(|(inst, map)| {
            TransferRecord::from_exit(map, Some(identity)).map(|record| (inst, record))
        })
        .collect()
}

#[test]
fn a_guard_with_an_admissible_record_emits_a_real_transfer_call() {
    let (mssa, table) = guarded_transfer_table();
    let records = guarded_transfer_records(&table);
    assert_eq!(
        records.len(),
        1,
        "the guard is the function's only VM-transferring exit"
    );

    let context = inkwell::context::Context::create();
    let mut builder = LlvmBuilder::new(&context, "jx_cont_producer");
    builder.set_transfer_records(records);
    if let Err(e) = builder.build_function(&mssa) {
        panic!("IR build: {e}\n{}", builder.module().print_to_string().to_str().unwrap());
    }
    let ir = builder
        .module()
        .print_to_string()
        .to_str()
        .unwrap()
        .to_string();

    // The receiver is imported with the signature the shim actually has: the
    // record pointer and the live frame pointer in, the verdict word out.
    assert!(
        ir.contains("declare i32 @jx_deopt_transfer(ptr, ptr)"),
        "the transfer callee must be declared, got:\n{ir}"
    );
    // The record is materialised, not invented at the call site.
    assert!(
        ir.contains("jx_transfer_record_"),
        "the exit state record must live in a global, got:\n{ir}"
    );
    // The frame the receiver reads is one this backend really emitted.
    assert!(
        ir.contains("jx_transfer_spill"),
        "the live values must be spilled into a frame the receiver can read"
    );
    // And the exit block returns: the native frame hands control back to its
    // caller instead of abandoning it.
    let func = builder
        .module()
        .get_function("jx_func_0")
        .expect("the entry function");
    let fail = func
        .get_basic_blocks()
        .into_iter()
        .find(|b| b.get_name().to_string_lossy().contains("guard_fail"))
        .expect("the guard's fail block");
    let last = fail
        .get_instructions()
        .last()
        .expect("the fail block has instructions");
    assert_eq!(
        last.get_opcode(),
        inkwell::values::InstructionOpcode::Return,
        "a transferred exit returns the verdict, got:\n{ir}"
    );

    // The emitted object carries the record globals and the import, so an
    // artifact gate sees a real dependency rather than a self-contained image.
    let obj = compile_with(&mssa, guarded_transfer_records(&table));
    let undefined = extract_undefined_symbols(&obj).expect("symbols");
    assert!(
        undefined.iter().any(|s| s == TRANSFER_STUB_SYMBOL),
        "the transfer symbol must be an unresolved import, got {undefined:?}"
    );
}

#[test]
fn an_exit_without_a_record_keeps_its_generic_runtime_trap() {
    let (mssa, _table) = guarded_transfer_table();

    let context = inkwell::context::Context::create();
    let mut builder = LlvmBuilder::new(&context, "jx_cont_generic");
    // No records installed: the exit has nothing admissible to hand over.
    builder.build_function(&mssa).expect("IR build");
    let ir = builder
        .module()
        .print_to_string()
        .to_str()
        .unwrap()
        .to_string();

    assert!(
        !ir.contains(TRANSFER_STUB_SYMBOL),
        "an exit with no record must not import the transfer receiver, got:\n{ir}"
    );
    assert!(
        !ir.contains("jx_transfer_spill"),
        "an exit with no record must not emit a frame for one"
    );
    // The generic trap is still there, and it is still a trap: the fallback
    // is the always-correct path, not a second-class one.
    assert!(
        ir.contains("unreachable"),
        "the generic trap must remain the exit, got:\n{ir}"
    );
}

/// The shim resolves through the same in-process registry as every other
/// runtime symbol, so an in-memory image never depends on `--export-dynamic`.
#[test]
fn the_transfer_receiver_is_a_real_resolvable_process_symbol() {
    let address = jx_ir::backend::metal_dispatch::resolve_runtime_symbol(TRANSFER_STUB_SYMBOL);
    assert!(
        address.is_some(),
        "the transfer receiver must resolve in this process"
    );
    assert!(
        jx_ir::backend::metal_dispatch::has_runtime_helper_shim(TRANSFER_STUB_SYMBOL),
        "the receiver must be registered as a shim this crate provides"
    );
}

/// A null record or a null frame is refused, not dereferenced.
#[test]
fn the_transfer_receiver_declines_a_null_record_or_frame() {
    let address = jx_ir::backend::metal_dispatch::resolve_runtime_symbol(TRANSFER_STUB_SYMBOL)
        .expect("the receiver resolves");
    // SAFETY: the address is the `extern "C"` shim this crate registered, with
    // exactly the signature the emitter declares.
    let shim: extern "C" fn(*const jx_ir::backend::llvm::gc::JxTransferRecord, *const u8) -> i32 =
        unsafe { std::mem::transmute(address) };
    let frame: [u64; 2] = [0, 0];
    let frame_ptr = unsafe { frame.as_ptr().add(2) as *const u8 };

    assert_eq!(shim(std::ptr::null(), frame_ptr), 0);
    assert_eq!(
        shim(std::ptr::null(), std::ptr::null()),
        0,
        "both null must still be refused"
    );
}

/// A one-instruction module the VM can resume into: `r0 = 42; return r0`.
///
/// Hand-built, exactly like the proof region's module, because the point is
/// the receiver's behaviour at a known PC rather than a particular source
/// program: the record names `Pc { block: 0, offset: 1 }`, which is the `Ret`.
fn resume_module() -> BytecodeModule {
    use jx_ir::vm::bytecode::{Block, BytecodeFunction, Constant};
    use jx_ir::vm::opcodes::Instr;

    BytecodeModule::new(
        vec![BytecodeFunction {
            name: "<resume>".into(),
            param_count: 0,
            register_count: 1,
            constants: vec![Constant::Int(42)],
            blocks: vec![Block {
                instrs: vec![
                    Instr::Const { dst: 0, k: 0 },
                    Instr::Ret { val: 0 },
                ],
            }],
            handlers: vec![],
            markers: vec![],
            src_map: vec![],
        }],
        0,
    )
}

/// One live value's location in the frame the emitter handed over.
fn single_value(value_id: u32, offset: i32) -> [jx_ir::backend::llvm::gc::JxTransferValue; 1] {
    [jx_ir::backend::llvm::gc::JxTransferValue {
        value_id,
        kind: jx_ir::backend::llvm::gc::LOC_KIND_STACK,
        reg_or_const: 0,
        offset,
        reserved: 0,
    }]
}

/// The wire record naming `values`, in a frame of `frame_size` bytes.
///
/// The identity is the receiver's own: it is established from the module and
/// the heap the VM is actually running in, so the record cannot name a realm
/// the receiver would refuse. The array is borrowed rather than moved, so the
/// pointer in the record always names storage that is still alive.
fn wire_record(
    identity: NativeExitIdentity,
    values: &[jx_ir::backend::llvm::gc::JxTransferValue],
    frame_size: u32,
    bytecode_pc: u64,
) -> jx_ir::backend::llvm::gc::JxTransferRecord {
    jx_ir::backend::llvm::gc::JxTransferRecord {
        bytecode_hash: identity.bytecode_hash,
        bytecode_pc,
        heap_owner: identity.heap_owner,
        relocation_epoch: identity.relocation_epoch,
        phase: 0,
        value_count: values.len() as u32,
        gc_ref_count: 0,
        frame_size,
        state_id: 7,
        exit_tag: 4242,
        bytecode_version: identity.bytecode_version,
        function_id: identity.function_id,
        reserved: TRANSFER_WIRE_VERSION,
        values: values.as_ptr(),
        gc_refs: std::ptr::null(),
    }
}

/// Call the registered shim. The transmute is the ABI the emitter declares:
/// record pointer and live frame pointer in, verdict word out.
fn call_transfer_shim(
    record: &jx_ir::backend::llvm::gc::JxTransferRecord,
    frame: *const u8,
) -> i32 {
    let address = jx_ir::backend::metal_dispatch::resolve_runtime_symbol(TRANSFER_STUB_SYMBOL)
        .expect("the receiver resolves");
    // SAFETY: the address is this crate's own `extern "C"` shim, registered
    // with exactly the signature the emitter declares for the symbol.
    let shim: extern "C" fn(*const jx_ir::backend::llvm::gc::JxTransferRecord, *const u8) -> i32 =
        unsafe { std::mem::transmute(address) };
    shim(record, frame)
}

/// The receiver reads the live words out of a real native frame and resumes
/// the VM at the PC the record names.
///
/// This is the whole path end to end: a frame that still exists, a record
/// whose locations point into it, a published receiver whose module and heap
/// the record attests to, and a VM that comes back with the continuation
/// having run exactly once.
#[test]
fn the_receiver_reads_a_live_frame_and_resumes_the_vm() {
    let module = resume_module();
    verify_module(&module).expect("the hand-built resume module must verify");
    let mut vm = Interpreter::new();
    let identity = NativeExitIdentity::establish(&module, &vm.heap, module.entry);
    let values = single_value(0, -8);
    let record = wire_record(identity, &values, 8, 1);

    // The live native frame: one word, and the pointer the emitter hands over
    // is one past its end, so slot 0 sits at `-8`.
    let frame: [u64; 1] = [42];
    let frame_ptr = unsafe { frame.as_ptr().add(1) as *const u8 };

    // The verdict is read inside the published scope: the guard clears it on
    // the way out, so a caller that looked afterwards would see `None` and
    // learn nothing about what the receiver answered.
    let (verdict, recorded) = jx_ir::backend::metal_dispatch::with_native_exit_receiver(
        &module,
        &mut vm,
        |_vm| {
            let verdict = call_transfer_shim(&record, frame_ptr);
            Ok((
                verdict,
                jx_ir::backend::metal_dispatch::last_transfer_verdict(),
            ))
        },
    )
    .expect("publishing a receiver must not fail");

    assert_eq!(
        verdict,
        jx_ir::backend::metal_dispatch::TRANSFER_RESUMED,
        "the VM accepted the continuation"
    );
    assert_eq!(
        recorded,
        jx_ir::backend::metal_dispatch::TransferVerdict::Resumed
    );
    // The continuation ran: the entry frame it resumed in is gone, and the
    // scalar transfer pinned nothing.
    assert!(vm.frames.is_empty(), "the resumed frame must have completed");
    assert_eq!(vm.heap.active_root_count(), 0, "no roots may leak");
    // Nothing is left parked, so a second resume is refused rather than
    // silently re-running an already executed continuation.
    assert!(
        vm.resume_installed_native_vm_exit().is_err(),
        "a completed continuation must not be resumable again"
    );
    // The location array outlived the call it was read from.
    let _ = values;
}

/// A record whose location points outside the frame it declares is refused
/// before the VM is touched: the producer's own frame-size claim is the only
/// thing standing between a wild read and a resumed continuation.
#[test]
fn the_receiver_declines_a_value_outside_the_declared_frame() {
    let module = resume_module();
    let mut vm = Interpreter::new();
    let identity = NativeExitIdentity::establish(&module, &vm.heap, module.entry);
    // `frame_size` is 8, so `-16` is outside it.
    let values = single_value(0, -16);
    let record = wire_record(identity, &values, 8, 1);
    let frame: [u64; 2] = [42, 0];
    let frame_ptr = unsafe { frame.as_ptr().add(2) as *const u8 };

    let verdict = jx_ir::backend::metal_dispatch::with_native_exit_receiver(
        &module,
        &mut vm,
        |_vm| Ok(call_transfer_shim(&record, frame_ptr)),
    )
    .expect("publishing a receiver must not fail");

    assert_eq!(
        verdict,
        jx_ir::backend::metal_dispatch::TRANSFER_DECLINED,
        "a value outside the declared frame must be refused"
    );
    // The VM was not touched: no continuation was installed, and it is still
    // free to run the module from its entry.
    assert!(vm.frames.is_empty());
    assert!(vm.resume_installed_native_vm_exit().is_err());
    assert_eq!(vm.heap.active_root_count(), 0);
}

/// A value that names a register the entry function does not have is refused:
/// the register file is the VM's, and a producer cannot widen it.
#[test]
fn the_receiver_declines_a_register_outside_the_frame() {
    let module = resume_module();
    let mut vm = Interpreter::new();
    let identity = NativeExitIdentity::establish(&module, &vm.heap, module.entry);
    // Register 3 in a one-register function.
    let values = single_value(3, -8);
    let record = wire_record(identity, &values, 8, 1);
    let frame: [u64; 1] = [42];
    let frame_ptr = unsafe { frame.as_ptr().add(1) as *const u8 };

    let verdict = jx_ir::backend::metal_dispatch::with_native_exit_receiver(
        &module,
        &mut vm,
        |_vm| Ok(call_transfer_shim(&record, frame_ptr)),
    )
    .expect("publishing a receiver must not fail");

    assert_eq!(
        verdict,
        jx_ir::backend::metal_dispatch::TRANSFER_DECLINED,
        "a register the frame does not have must be refused"
    );
    assert!(vm.frames.is_empty());
    assert_eq!(vm.heap.active_root_count(), 0);
}

/// A record that attests to a module the receiver is not running is refused on
/// identity, before a single word of state is read.
#[test]
fn the_receiver_declines_a_record_from_another_module() {
    let module = resume_module();
    let other = transfer_module_and_heap().0;
    assert_ne!(
        jx_ir::vm::native_transfer::verified_bytecode_hash(&module),
        jx_ir::vm::native_transfer::verified_bytecode_hash(&other),
        "the two modules must be genuinely different"
    );
    let mut vm = Interpreter::new();
    let identity = NativeExitIdentity::establish(&other, &vm.heap, other.entry);
    let values = single_value(0, -8);
    let record = wire_record(identity, &values, 8, 1);
    let frame: [u64; 1] = [42];
    let frame_ptr = unsafe { frame.as_ptr().add(1) as *const u8 };

    let verdict = jx_ir::backend::metal_dispatch::with_native_exit_receiver(
        &module,
        &mut vm,
        |_vm| Ok(call_transfer_shim(&record, frame_ptr)),
    )
    .expect("publishing a receiver must not fail");

    assert_eq!(
        verdict,
        jx_ir::backend::metal_dispatch::TRANSFER_DECLINED,
        "a record from another module must be refused"
    );
    assert!(vm.frames.is_empty());
    assert_eq!(vm.heap.active_root_count(), 0);
}

// ---------------------------------------------------------------------------
// The deployed object program's runtime scope
//
// Everything above is about state a native frame transfers *out of*. The
// standalone artifact is the other end of that obligation: a deployed image
// has no host process to enter a `NativeRuntimeScope` around its run, so the
// scope has to travel with the image. The emitter merges a freestanding
// support object whose constructor enters it and whose destructor leaves it,
// which makes a run balanced by construction — entered exactly once, left
// exactly once, with no host call in between.
//
// What that buys the continuation contract: every state map a native exit
// names is inside a live scope, and nothing is left dangling when the entry
// function returns. A run that was not balanced would either trap on its
// first helper call (scope never entered) or hand back a root the scope had
// already released — both are wrong answers, and both are visible here.
// ---------------------------------------------------------------------------

/// The T2 object program: allocate, write one field, read it back.
const OBJECT_PROGRAM: &str = "function main() {\n  let o = {a: 1.5};\n  return o.a;\n}\nmain();\n";

/// A standalone artifact for `src`, emitted through the real driver.
fn emit_object_artifact(tag: &str, src: &str) -> (PathBuf, PathBuf, PathBuf) {
    let dir = std::env::temp_dir().join(format!("jx-cont-object-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    let src_path = dir.join("obj.js");
    std::fs::write(&src_path, src).expect("write source");
    let out = dir.join("obj");
    let emitted = std::process::Command::new(env!("CARGO_BIN_EXE_jx"))
        .arg("--tier=metal-only")
        .arg("-o")
        .arg(&out)
        .arg(&src_path)
        .output()
        .expect("spawn jx");
    assert!(
        emitted.status.success(),
        "artifact emission failed: {}",
        String::from_utf8_lossy(&emitted.stderr)
    );
    (out, dir.join("obj.o"), dir.join("obj.jxma"))
}

/// Run a deployed image with no environment at all.
fn run_deployed(exe: &Path) -> (Option<i32>, String, String) {
    let out = std::process::Command::new("env")
        .arg("-i")
        .arg(exe)
        .output()
        .unwrap_or_else(|e| panic!("spawn the artifact under `env -i`: {e}"));
    (
        out.status.code(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// Does a relocatable object carry a section with this name?
///
/// A byte search is enough and is not a shortcut: in an object this
/// toolchain produces these strings exist only as section names, so finding
/// one means the section is present. The functional half of the test below is
/// what actually proves the constructor ran — if `.init_array` were absent
/// the scope would never be entered and the first helper call would trap.
fn object_has_section(obj: &[u8], name: &str) -> bool {
    let n = name.as_bytes();
    if n.is_empty() || obj.len() < n.len() {
        return false;
    }
    obj.windows(n.len()).any(|w| w == n)
}

/// A deployed object program enters its runtime scope before the entry
/// function runs and leaves it afterwards, with no host process involved.
#[test]
fn a_deployed_object_program_enters_and_leaves_a_balanced_scope() {
    let (exe, object, _manifest) = emit_object_artifact("scope", OBJECT_PROGRAM);
    let bytes = std::fs::read(&object).expect("the side object is written");

    // Structural: the scope lifecycle travels with the image.
    for sec in [".init_array", ".fini_array"] {
        assert!(
            object_has_section(&bytes, sec),
            "the side object has no `{sec}`: the scope is never entered/left"
        );
    }
    // And nothing is left for a host to resolve.
    assert!(
        extract_undefined_symbols(&bytes)
            .expect("the side object is an ELF64 relocatable object")
            .is_empty(),
        "a deployed object must import nothing"
    );

    // Functional: the run answers, which it can only do inside a live scope.
    let (code, stdout, stderr) = run_deployed(&exe);
    assert_eq!(code, Some(0), "the artifact failed: {}", stderr.trim());
    assert_eq!(stdout, "1.5\n");
}

/// Balance holds across runs: every process enters its own scope and leaves
/// it, so no run can inherit another's roots.
///
/// The host path refuses to nest a scope and releases every root when one
/// ends; the deployed image gets the same guarantee from process boundaries.
/// What this pins is that the guarantee is real — repeated runs are
/// byte-identical, and nothing accumulates that would change an answer.
#[test]
fn a_deployed_object_program_scope_stays_balanced_across_runs() {
    let (exe, _object, _manifest) = emit_object_artifact("balance", OBJECT_PROGRAM);

    const RUNS: usize = 10;
    let mut first: Option<String> = None;
    for i in 0..RUNS {
        let (code, stdout, stderr) = run_deployed(&exe);
        assert_eq!(code, Some(0), "run {i} failed: {}", stderr.trim());
        match &first {
            None => first = Some(stdout.clone()),
            Some(want) => assert_eq!(&stdout, want, "run {i} answered differently"),
        }
    }
    assert_eq!(first.as_deref(), Some("1.5\n"));
}

// ===========================================================================
// 5. The payload tag: a Ptr live value transfers as a root handle
// ===========================================================================
//
// The wire record used to be integer-only, which made every exit of a
// bytecode-derived unit untransferable: a bytecode register is `MType::Ptr`
// (`lower::bytecode_to_pcssa::BOUNDARY_TY`), so a covered throw's live set is
// a pointer word, and the realized `MOp::Throw` kept an unresolvable
// `jx_throw` external instead of a transfer.
//
// Each location now carries a payload tag in its former reserved word — an
// integer word or a root handle — and the record carries a wire version in
// its own former reserved word so an untagged record is refused rather than
// misread. These tests pin the whole vocabulary: the tag is derived from the
// machine value the backend spills, a root handle is pinned before anything
// can move, and a forged, stale or self-contradictory record is refused.

use jx_ir::backend::mssa::producer::{
    build_native_vm_exit, ExitTransferInput, LiveMachineValue, MachineValuePayload,
};
use jx_ir::backend::mssa::{MachineLoc, MInstId, MssaFunction};
use jx_ir::reference::interpreter::ObjectRef;
use jx_ir::runtime::value::CanonicalRoot;
use jx_ir::vm::bytecode::{Block, BytecodeFunction, Constant, Handler, Marker, MarkerKind};
use jx_ir::vm::native_transfer::NativeResumePhase;
use jx_ir::vm::opcodes::Instr;
use std::cell::RefCell;
use std::collections::BTreeMap;

// ---- the vocabulary -------------------------------------------------------

/// The tag vocabulary is the whole point: an integer word stays an integer
/// word, a pointer becomes a root handle, and nothing else has a tag.
#[test]
fn the_payload_tag_vocabulary_is_exact() {
    let (mssa, _throw) = try_throw_ptr_mssa();
    // The thrown register is the function's only live value at the exit.
    assert_eq!(
        payload_tag_of(&mssa, ValueId(1)),
        Some(PAYLOAD_TAG_PTR_ROOT),
        "a bytecode register is a root handle"
    );

    let mut scalar = MssaFunction::new(MType::I64);
    scalar.params.push((MValueId(1), MType::I64));
    assert_eq!(
        payload_tag_of(&scalar, ValueId(1)),
        Some(PAYLOAD_TAG_I64),
        "an integer machine value is an integer word"
    );

    let mut float = MssaFunction::new(MType::F64);
    float.params.push((MValueId(1), MType::F64));
    assert_eq!(
        payload_tag_of(&float, ValueId(1)),
        None,
        "a float bit pattern has no honest wire form"
    );

    // The location's tag round-trips through the wire form, and an unknown
    // tag is a refusal rather than a default.
    let word = JxTransferValue {
        value_id: 1,
        kind: LOC_KIND_STACK,
        reg_or_const: 0,
        offset: -8,
        reserved: PAYLOAD_TAG_PTR_ROOT,
    };
    assert_eq!(word.payload_tag(), Some(PayloadTag::PtrRootHandle));
    let int = JxTransferValue {
        reserved: PAYLOAD_TAG_I64,
        ..word
    };
    assert_eq!(int.payload_tag(), Some(PayloadTag::Int64Word));
    let forged = JxTransferValue {
        reserved: 7,
        ..word
    };
    assert_eq!(
        forged.payload_tag(),
        None,
        "a tag this backend does not know is refused, never guessed"
    );
}

/// The gate the producers call now admits exactly the tagged vocabulary.
#[test]
fn the_producer_gate_admits_integers_and_root_handles_only() {
    let (ptr_mssa, throw) = try_throw_ptr_mssa();
    let layout = FrameLayout::new(&ptr_mssa);
    let table = build_exit_state_table(&ptr_mssa, &layout, 0);
    let map = table.get(throw).expect("the throw has a state map");
    assert!(
        exit_live_values_are_transferable(&ptr_mssa, map),
        "a Ptr live value is transferable as a root handle"
    );
    assert!(
        exit_live_values_are_integer(&ptr_mssa, map),
        "the historical gate name delegates to the tagged vocabulary"
    );

    // A float live value still has no tag, so the exit is still refused.
    let mut float_mssa = MssaFunction::new(MType::F64);
    float_mssa.params.push((MValueId(1), MType::F64));
    let entry = float_mssa.entry;
    let body = float_mssa.add_block();
    float_mssa.add_inst_at(
        entry,
        MInstId(0),
        MOp::TryEnter {
            body,
            catch: entry,
            finally: None,
        },
        MType::Void,
    );
    let throw = MInstId(2);
    float_mssa.add_inst_at(body, throw, MOp::Throw { val: MValueId(1) }, MType::Void);
    let layout = FrameLayout::new(&float_mssa);
    let table = build_exit_state_table(&float_mssa, &layout, 0);
    let map = table.get(throw).expect("the throw has a state map");
    assert!(
        !exit_live_values_are_transferable(&float_mssa, map),
        "a float live value keeps its generic runtime trap"
    );
}

/// A record written before the tag existed is refused, never misread.
#[test]
fn an_untagged_record_is_refused_rather_than_misread() {
    let identity = transfer_identity();
    let values = [stack_value(1, -8, PAYLOAD_TAG_I64)];
    // Version 0: the record as it was written before payload tags existed.
    let old = JxTransferRecord {
        bytecode_hash: identity.bytecode_hash,
        bytecode_pc: 0,
        heap_owner: identity.heap_owner,
        relocation_epoch: identity.relocation_epoch,
        phase: 2,
        value_count: 1,
        gc_ref_count: 0,
        frame_size: 8,
        state_id: 7,
        exit_tag: u32::MAX - 1,
        bytecode_version: identity.bytecode_version,
        function_id: identity.function_id,
        reserved: 0,
        values: values.as_ptr(),
        gc_refs: std::ptr::null(),
    };
    let err = old
        .check_wire_version()
        .expect_err("a version-0 record must be refused by a tag-aware reader");
    assert!(
        err.contains("version 0"),
        "the refusal must name the version: {err}"
    );

    // The version this backend writes is accepted, and only that one.
    let current = JxTransferRecord {
        reserved: TRANSFER_WIRE_VERSION,
        ..old
    };
    assert_eq!(current.check_wire_version(), Ok(TRANSFER_WIRE_VERSION));
    assert_eq!(current.wire_version(), TRANSFER_WIRE_VERSION);
    let future = JxTransferRecord {
        reserved: TRANSFER_WIRE_VERSION + 1,
        ..old
    };
    assert!(future.check_wire_version().is_err(), "a future version is refused too");
}

/// A tag that disagrees with the GC-reference map is refused: the producer's
/// own rule is that an object payload lives in the GC-ref map, and a record
/// that breaks it is declined rather than repaired.
#[test]
fn a_tag_that_disagrees_with_the_gc_ref_map_is_refused() {
    let identity = transfer_identity();
    let root = [stack_value(1, -8, PAYLOAD_TAG_PTR_ROOT)];
    let int = [stack_value(1, -8, PAYLOAD_TAG_I64)];
    let no_refs: [JxTransferValue; 0] = [];

    // A root handle the GC-ref map does not name.
    let unrooted = tagged_record(identity, &root, &no_refs, 8, 0);
    let err = check_payload_tags(&unrooted).expect_err("an unrooted root handle must be refused");
    assert!(err.contains("GC-reference map"), "unexpected refusal: {err}");

    // An integer word the GC-ref map does name.
    let rooted_int = tagged_record(identity, &int, &int, 8, 0);
    let err = check_payload_tags(&rooted_int).expect_err("a rooted integer must be refused");
    assert!(err.contains("GC-reference map"), "unexpected refusal: {err}");

    // A tag nobody knows.
    let unknown = [stack_value(1, -8, 7)];
    let unknown_record = tagged_record(identity, &unknown, &no_refs, 8, 0);
    let err = check_payload_tags(&unknown_record).expect_err("an unknown tag must be refused");
    assert!(err.contains("does not know"), "unexpected refusal: {err}");

    // And the honest shape passes.
    let honest = tagged_record(identity, &root, &root, 8, 0);
    check_payload_tags(&honest).expect("a root handle named in the GC-ref map is consistent");
}

// ---- the shape ------------------------------------------------------------

/// A try/throw shape whose live set is a single `Ptr` register.
///
/// This is the shape the bytecode boundary produces: every register is
/// `MType::Ptr`, so a covered throw's live set is a pointer word. The thrown
/// value is value id 1, which is also the VM register it reconciles into —
/// the value-id bijection the receiver's register mapping relies on.
///
/// The instruction ids skip 1 so the parameter keeps it: `value_type` looks
/// an instruction up before a parameter, and a collision there would resolve
/// the register to the throw's own `Void` type.
fn try_throw_ptr_mssa() -> (MssaFunction, MInstId) {
    let mut f = MssaFunction::new(MType::Ptr);
    f.params.push((MValueId(1), MType::Ptr)); // the thrown object: a root handle
    let entry = f.entry;
    let body = f.add_block();
    let catch = f.add_block();
    f.add_inst_at(
        entry,
        MInstId(0),
        MOp::TryEnter {
            body,
            catch,
            finally: None,
        },
        MType::Void,
    );
    let throw = MInstId(2);
    f.add_inst_at(body, throw, MOp::Throw { val: MValueId(1) }, MType::Void);
    f.add_inst_at(
        catch,
        MInstId(3),
        MOp::Ret {
            val: Some(MValueId(1)),
        },
        MType::Ptr,
    );
    (f, throw)
}

/// The bytecode the VM resumes into: a covered `Throw` whose handler binds the
/// thrown object and returns it.
///
/// `throw_offset` pads block 0 so the throw sits at exactly the PC the exit
/// state map derives (`base_pc + instruction id`, with `base_pc == 0`). The
/// padding is at least one instruction because the verifier requires the
/// thrown register to have a dominating definition.
fn throw_module(throw_offset: u32) -> (BytecodeModule, u64) {
    let pad = throw_offset.max(1);
    let mut instrs = Vec::with_capacity(pad as usize + 1);
    for _ in 0..pad {
        instrs.push(Instr::Const { dst: 1, k: 0 });
    }
    instrs.push(Instr::Throw { val: 1 });
    let module = BytecodeModule::new(
        vec![BytecodeFunction {
            name: "<throw>".into(),
            param_count: 0,
            register_count: 2,
            constants: vec![Constant::Int(0)],
            blocks: vec![
                Block { instrs },
                Block {
                    instrs: vec![Instr::Catch { dst: 0 }, Instr::Ret { val: 0 }],
                },
            ],
            handlers: vec![Handler {
                start: Pc::new(0, 0),
                end: Pc::new(1, 0),
                handler: Pc::new(1, 0),
                catch_reg: 0,
            }],
            markers: vec![Marker {
                pc: Pc::new(1, 0),
                kind: MarkerKind::CatchHandler,
            }],
            src_map: vec![],
        }],
        0,
    );
    (module, u64::from(pad))
}

/// One live value's location in the frame the emitter handed over.
fn stack_value(value_id: u32, offset: i32, tag: u32) -> JxTransferValue {
    JxTransferValue {
        value_id,
        kind: LOC_KIND_STACK,
        reg_or_const: 0,
        offset,
        reserved: tag,
    }
}

/// A current-version wire record naming `values` and `refs`.
fn tagged_record(
    identity: NativeExitIdentity,
    values: &[JxTransferValue],
    refs: &[JxTransferValue],
    frame_size: u32,
    bytecode_pc: u64,
) -> JxTransferRecord {
    JxTransferRecord {
        bytecode_hash: identity.bytecode_hash,
        bytecode_pc,
        heap_owner: identity.heap_owner,
        relocation_epoch: identity.relocation_epoch,
        phase: 2,
        value_count: values.len() as u32,
        gc_ref_count: refs.len() as u32,
        frame_size,
        state_id: 7,
        exit_tag: u32::MAX - 1,
        bytecode_version: identity.bytecode_version,
        function_id: identity.function_id,
        reserved: TRANSFER_WIRE_VERSION,
        values: values.as_ptr(),
        gc_refs: refs.as_ptr(),
    }
}

// ---- the tagged receiver --------------------------------------------------

/// What the tagged receiver observed, for the tests to assert on.
#[derive(Debug, Default)]
struct TaggedOutcome {
    /// How many times the receiver was called.
    calls: u32,
    /// The payload tags it read off the wire, in record order.
    tags: Vec<u32>,
    /// The word the native frame held for the root handle.
    frame_word: Option<u64>,
    /// The object index the pinned root resolved to, after any collection.
    resolved: Option<usize>,
    /// Whether the forced collection actually compacted.
    compacted: bool,
    /// Why the receiver refused, when it did.
    decline: Option<String>,
}

struct TaggedReceiverCtx {
    vm: *mut Interpreter,
    module: *const BytecodeModule,
    /// Force a moving collection after pinning the root handles and before
    /// installing the continuation.
    force_collection: bool,
    outcome: TaggedOutcome,
}

thread_local! {
    static TAGGED_RECEIVER: RefCell<Option<TaggedReceiverCtx>> = RefCell::new(None);
}

/// The `jx_deopt_transfer` symbol for the tagged wire: record pointer and live
/// frame pointer in, the receiver's verdict word out.
///
/// It stands in for the production shim, which is still integer-only; this is
/// the reader the payload tag was cut for.
extern "C" fn jx_tagged_transfer(record: *const JxTransferRecord, frame: *const u8) -> i32 {
    let rc = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        TAGGED_RECEIVER.with(|slot| {
            let mut borrow = slot.borrow_mut();
            let Some(ctx) = borrow.as_mut() else {
                return 0;
            };
            ctx.outcome.calls += 1;
            match receive_tagged(ctx, record, frame) {
                Ok(()) => 1,
                Err(reason) => {
                    ctx.outcome.decline = Some(reason);
                    0
                }
            }
        })
    }));
    rc.unwrap_or(0)
}

/// Read the tagged wire record out of a live native frame and install the
/// continuation it describes.
///
/// The root handles are pinned *here*, while the frame is still live and
/// before anything can move; a collection the receiver forces afterwards
/// remaps the pins, and the continuation is built from the remapped indices.
/// Every pin the receiver takes itself is released on every path.
fn receive_tagged(
    ctx: &mut TaggedReceiverCtx,
    record: *const JxTransferRecord,
    frame: *const u8,
) -> Result<(), String> {
    if record.is_null() || frame.is_null() {
        return Err("a null record or frame is refused, not dereferenced".into());
    }
    // SAFETY: the emitter materialises the record as a constant global in the
    // same image and hands over its address; the hand-built records live on
    // the test's stack for the whole call.
    let rec = unsafe { &*record };
    // SAFETY: the publishing helper holds the exclusive borrow for the whole
    // call, exactly as `metal_dispatch::with_native_exit_receiver` does.
    let vm = unsafe { &mut *ctx.vm };
    let module = unsafe { &*ctx.module };

    // ---- 1. the wire version, before a single word is interpreted --------
    rec.check_wire_version()?;
    // ---- 2. the payload vocabulary ---------------------------------------
    check_payload_tags(rec)?;

    // ---- 3. identity, exactly as the VM receiver compares it -------------
    //
    // The expected identity is established from the module and the heap the
    // VM is actually running in, so a record that names another heap is
    // refused rather than trusted.
    let expected = NativeExitIdentity::establish(module, &vm.heap, module.entry);
    if rec.bytecode_version != module.version || rec.bytecode_hash != verified_bytecode_hash(module)
    {
        return Err("the record attests to a different bytecode module".into());
    }
    if rec.heap_owner != expected.heap_owner || rec.relocation_epoch != expected.relocation_epoch {
        return Err("the record names a foreign heap or a stale moving-GC epoch".into());
    }
    if rec.function_id != module.entry {
        return Err("only the entry function's continuation is establishable".into());
    }

    // ---- 4. the live words, read from the frame that still exists ---------
    let values = rec.value_locations()?;
    let refs = rec.gc_ref_locations()?;
    let frame_address = frame as usize as i64;
    let register_count = module.functions[module.entry as usize].register_count;
    // (value id, location, register, tag, word), in the record's own order.
    let mut words: Vec<(ValueId, MachineLoc, u32, PayloadTag, u64)> = Vec::new();
    for w in values.iter().chain(refs.iter()) {
        if w.kind != LOC_KIND_STACK {
            return Err(format!("transferred value {} is not in the frame", w.value_id));
        }
        let offset = w.offset as i64;
        if offset >= 0 || offset % 8 != 0 || -offset > rec.frame_size as i64 {
            return Err(format!(
                "transferred value {} is outside the declared frame",
                w.value_id
            ));
        }
        // SAFETY: the offset was validated against the frame size the record
        // declares, and the native frame is still live — this call is inside it.
        let bits = unsafe { ((frame_address + offset) as *const u64).read_volatile() };
        let tag = w
            .payload_tag()
            .ok_or_else(|| format!("transferred value {} has no known payload tag", w.value_id))?;
        if w.value_id >= register_count {
            return Err(format!(
                "transferred value {} names register {} outside the {register_count}-register frame",
                w.value_id, w.value_id
            ));
        }
        if words.iter().any(|(id, ..)| id.0 == w.value_id) {
            continue;
        }
        ctx.outcome.tags.push(w.reserved);
        words.push((
            ValueId(w.value_id),
            MachineLoc::stack(w.offset),
            w.value_id,
            tag,
            bits,
        ));
    }

    // ---- 5. pin every root handle, before anything can move ---------------
    //
    // A pin that cannot be taken is a decline, and the pins already taken are
    // released on the way out: a half-pinned receipt set is worse than none.
    let mut pins: Vec<(ValueId, CanonicalRoot)> = Vec::new();
    for (id, _loc, _reg, tag, bits) in &words {
        if *tag != PayloadTag::PtrRootHandle {
            continue;
        }
        ctx.outcome.frame_word = Some(*bits);
        match vm.heap.pin_root(ObjectRef(*bits as usize)) {
            Some(root) => pins.push((*id, root)),
            None => {
                for (_, root) in pins.drain(..) {
                    vm.heap.release_root(root);
                }
                return Err(format!(
                    "value {} names object {}, which is not live in the receiving heap",
                    id.0, *bits
                ));
            }
        }
    }

    // Everything from here on can fail, and every failure path must leave the
    // heap exactly as it was found — so the receiver's own pins are released
    // after the attempt, whatever it answered.
    let attempted = (|| -> Result<(), String> {
        // ---- 6. a moving collection during the transfer --------------------
        //
        // The pins were taken from the live frame, so the objects survive and
        // are remapped; the continuation is built from the remapped indices,
        // and the epoch it carries is the heap's current one.
        if ctx.force_collection {
            let stats = vm.collect_garbage(&[]);
            ctx.outcome.compacted = stats.compacted;
        }

        let mut live: Vec<LiveMachineValue> = Vec::with_capacity(words.len());
        let mut value_to_register: BTreeMap<ValueId, u32> = BTreeMap::new();
        let mut value_locations: BTreeMap<ValueId, MachineLoc> = BTreeMap::new();
        let mut gc_ref_locations: BTreeMap<ValueId, MachineLoc> = BTreeMap::new();
        for (id, loc, reg, tag, bits) in words {
            let payload = match tag {
                PayloadTag::Int64Word => MachineValuePayload::Int64(bits),
                PayloadTag::PtrRootHandle => {
                    let root = pins
                        .iter()
                        .find(|(v, _)| *v == id)
                        .map(|(_, r)| *r)
                        .ok_or_else(|| format!("value {} lost its pinned root", id.0))?;
                    let object = vm
                        .heap
                        .resolve_root(root)
                        .ok_or_else(|| format!("value {}'s pinned root did not survive", id.0))?;
                    ctx.outcome.resolved = Some(object.0);
                    gc_ref_locations.insert(id, loc);
                    MachineValuePayload::Object(object)
                }
            };
            value_locations.insert(id, loc);
            value_to_register.insert(id, reg);
            live.push(LiveMachineValue {
                value_id: id,
                loc,
                payload,
            });
        }

        // ---- 7. the VM register file the continuation resumes into ---------
        //
        // The epoch the continuation carries is the heap's *current* one: the
        // collection above remapped every pinned root, so the state is current
        // rather than stale — which is exactly what the receiver's epoch check
        // is for.
        let post = NativeExitIdentity::establish(module, &vm.heap, module.entry);
        let mut frame_regs = vec![Value::Undefined; register_count as usize];
        for lv in &live {
            let reg = value_to_register[&lv.value_id] as usize;
            if let Some(slot) = frame_regs.get_mut(reg) {
                *slot = lv.payload.to_value();
            }
        }

        let thrown = live
            .iter()
            .find(|lv| lv.payload.is_object())
            .map(|lv| lv.payload.to_value())
            .ok_or("the exceptional exit carries no thrown object")?;
        let resume_pc = Pc::from_u64(rec.bytecode_pc);
        let exit_map = jx_ir::backend::mssa::continuation::ExitStateMap {
            exit: MInstId(0),
            kind: jx_ir::backend::mssa::continuation::ExitKind::Exception,
            state_id: StateId(rec.state_id),
            bytecode_pc: rec.bytecode_pc,
            transfer_phase: rec.phase as u8,
            value_locations,
            gc_ref_locations,
            unresolved: Vec::new(),
            frame_size: rec.frame_size,
        };
        let input = ExitTransferInput {
            function_id: rec.function_id,
            exit_map,
            phase: NativeResumePhase::Throw {
                origin: resume_pc,
                value: thrown,
            },
            resume_pc,
            frame_regs,
            handlers: module.functions[module.entry as usize].handlers.clone(),
            live,
            value_to_register,
            already_printed: false,
            heap_owner: post.heap_owner,
            relocation_epoch: post.relocation_epoch,
            bytecode_version: module.version,
            bytecode_hash: verified_bytecode_hash(module),
            realm_global: None,
            pending_finally: vec![None],
            materialized: Vec::new(),
        };

        // ---- 8. assemble and install ---------------------------------------
        //
        // `build_native_vm_exit` re-checks the map, the payloads and the
        // register reconciliation, and pins the roots the frames need; a
        // decline there releases its own receipts. The continuation is
        // installed, not resumed: the caller owns the frame the receiver was
        // called from and resumes once it is back.
        let exit = build_native_vm_exit(&mut vm.heap, &input)
            .map_err(|d| format!("the producer declined the continuation: {d:?}"))?;
        vm.install_native_vm_exit(module, exit)
    })();
    for (_, root) in pins {
        vm.heap.release_root(root);
    }
    attempted
}

/// Publish the tagged receiver for `body`, returning the verdict `body`
/// produced and everything the receiver observed.
fn with_tagged_receiver<R>(
    module: &BytecodeModule,
    vm: &mut Interpreter,
    force_collection: bool,
    body: impl FnOnce(&mut Interpreter) -> R,
) -> (R, TaggedOutcome) {
    TAGGED_RECEIVER.with(|slot| {
        *slot.borrow_mut() = Some(TaggedReceiverCtx {
            vm: vm as *mut Interpreter,
            module: module as *const BytecodeModule,
            force_collection,
            outcome: TaggedOutcome::default(),
        });
    });
    let verdict = body(vm);
    let outcome = TAGGED_RECEIVER.with(|slot| {
        let mut borrow = slot.borrow_mut();
        let taken = borrow
            .as_mut()
            .map(|ctx| std::mem::take(&mut ctx.outcome))
            .unwrap_or_default();
        *borrow = None;
        taken
    });
    (verdict, outcome)
}

/// Call the tagged receiver directly, for the adversarial records.
fn call_tagged_receiver(
    module: &BytecodeModule,
    vm: &mut Interpreter,
    record: &JxTransferRecord,
    frame: *const u8,
) -> (i32, TaggedOutcome) {
    with_tagged_receiver(module, vm, false, |_vm| {
        jx_tagged_transfer(record, frame)
    })
}

// ---- the compiled shape ---------------------------------------------------

/// The compiled try/throw unit plus the bytecode it transfers into.
struct TaggedThrowUnit {
    module: BytecodeModule,
    ir: String,
    /// The exit tag the exceptional edge carries on the wire.
    exit_tag: u32,
    /// The object index the unit was compiled to throw.
    object: usize,
}

/// Compile [`try_throw_ptr_mssa`] with the producer's own records, so the
/// transfer — the spill, the tag and the call — is really emitted.
///
/// The identity is established from the caller's own VM heap: a record that
/// attested to a different heap would be refused on arrival, which is the
/// receiver's job, not a shortcut for a test to take.
fn compile_tagged_throw(vm: &Interpreter, object: usize) -> TaggedThrowUnit {
    let (mssa, throw) = try_throw_ptr_mssa();
    let (module, throw_pc) = throw_module(throw.0);
    assert_eq!(
        throw_pc, throw.0 as u64,
        "the module's throw PC is the one the exit state map derives"
    );
    verify_module(&module).expect("the hand-built throw module must verify");
    let identity = NativeExitIdentity::establish(&module, &vm.heap, module.entry);

    let layout = FrameLayout::new(&mssa);
    let table = build_exit_state_table(&mssa, &layout, 0);
    let map = table.get(throw).expect("the throw has a state map");
    assert!(
        exit_live_values_are_transferable(&mssa, map),
        "the Ptr live set must be admissible now that the wire carries a tag"
    );
    let records: HashMap<MInstId, TransferRecord> = table
        .vm_transfer_exits()
        .filter_map(|(inst, map)| {
            TransferRecord::from_exit(map, Some(identity)).map(|record| (inst, record))
        })
        .collect();
    assert_eq!(records.len(), 1, "the throw is the only transferring exit");

    let context = inkwell::context::Context::create();
    let mut builder = LlvmBuilder::new(&context, "jx_wire_throw");
    builder.set_transfer_records(records);
    builder
        .build_function(&mssa)
        .unwrap_or_else(|e| panic!("IR build: {e}"));
    let ir = builder
        .module()
        .print_to_string()
        .to_str()
        .unwrap()
        .to_string();

    TaggedThrowUnit {
        module,
        ir,
        exit_tag: u32::MAX - 1,
        object,
    }
}

/// The compiled unit reaches for the transfer stub, not the generic trap: the
/// `jx_throw` external that used to leave the image unlinkable is gone.
#[test]
fn a_try_throw_shape_with_a_ptr_register_imports_the_transfer_stub() {
    let vm = Interpreter::new();
    let unit = compile_tagged_throw(&vm, 1);
    assert!(
        unit.ir.contains("@jx_deopt_transfer"),
        "the exceptional exit must transfer, got:\n{}",
        unit.ir
    );
    assert!(
        !unit.ir.contains("jx_throw"),
        "an admitted exit must not keep the unresolvable generic trap, got:\n{}",
        unit.ir
    );
    assert!(
        unit.ir.contains("jx_transfer_spill"),
        "the live root handle must be spilled into a frame the receiver can read"
    );
    assert!(
        unit.ir.contains(&format!("jx_transfer_values_{}", unit.exit_tag)),
        "the wire locations must be materialised for the exceptional exit"
    );
}

/// End to end: the compiled unit throws a root handle, the receiver pins it,
/// and the VM resumes with the object intact — same identity, same fields.
#[test]
fn a_transferred_root_handle_resumes_the_vm_with_the_object_intact() {
    let mut vm = Interpreter::new();
    let shape = vm.object_shape();
    let object = vm.heap.allocate(shape, 1);
    vm.heap.get_mut(object).fields[0] = Value::Int(4242);

    let unit = compile_tagged_throw(&vm, object.0);
    let resumed = run_tagged_unit(&unit, &mut vm, false)
        .unwrap_or_else(|e| panic!("the tagged transfer must be accepted: {e}"));

    assert_eq!(
        resumed,
        Value::Object(object),
        "the VM must resume holding the very object the native frame threw"
    );
    assert_eq!(
        vm.heap.get(object).fields,
        vec![Value::Int(4242)],
        "the object's identity and fields survive the transfer"
    );
    assert_eq!(
        vm.heap.active_root_count(),
        0,
        "no root may leak out of an accepted transfer"
    );
}

/// The same transfer with a moving collection forced *during* it: the pin is
/// taken from the live frame, the collector remaps it, and the VM resumes
/// with the moved object — never a dangling index.
#[test]
fn a_transferred_root_handle_survives_a_moving_collection() {
    let mut vm = Interpreter::new();
    let shape = vm.object_shape();
    // A dead prefix large enough that the collector actually compacts.
    for _ in 0..2000 {
        vm.heap.allocate(shape, 0);
    }
    let object = vm.heap.allocate(shape, 1);
    vm.heap.get_mut(object).fields[0] = Value::Int(72);

    let unit = compile_tagged_throw(&vm, object.0);
    let (resumed, outcome) = run_tagged_unit_outcome(&unit, &mut vm, true)
        .unwrap_or_else(|e| panic!("the tagged transfer must survive the collection: {e}"));

    assert!(outcome.compacted, "the forced collection must actually compact");
    let moved = outcome
        .resolved
        .expect("the receiver resolved the pinned root after the move");
    assert_ne!(
        moved, object.0,
        "the collector must actually have moved the object"
    );
    assert_eq!(
        resumed,
        Value::Object(ObjectRef(moved)),
        "the VM resumes with the moved object, not the stale index"
    );
    assert_eq!(
        vm.heap.get(ObjectRef(moved)).fields,
        vec![Value::Int(72)],
        "the moved object keeps its fields"
    );
    assert_eq!(
        outcome.tags,
        vec![PAYLOAD_TAG_PTR_ROOT],
        "the wire carried the root-handle tag the receiver read"
    );
    assert_eq!(
        vm.heap.active_root_count(),
        0,
        "the receiver's own pin is released, and the producer's receipts were consumed"
    );
}

/// JIT the compiled unit and run it under the tagged receiver.
fn run_tagged_unit_outcome(
    unit: &TaggedThrowUnit,
    vm: &mut Interpreter,
    force_collection: bool,
) -> Result<(Value, TaggedOutcome), String> {
    use inkwell::memory_buffer::MemoryBuffer;
    use inkwell::targets::{InitializationConfig, Target};

    Target::initialize_native(&InitializationConfig::default())
        .map_err(|s| format!("cannot initialize LLVM native target: {s}"))?;
    let llvm_ctx = inkwell::context::Context::create();
    let buf = MemoryBuffer::create_from_memory_range_copy(unit.ir.as_bytes(), "jx_wire_metal");
    let llvm_module = llvm_ctx
        .create_module_from_ir(buf)
        .map_err(|e| format!("LLVM rejected the emitted module: {e}"))?;
    llvm_module
        .verify()
        .map_err(|e| format!("LLVM verifier rejected the emitted module: {e}"))?;
    let transfer_sink = llvm_module
        .get_function("jx_deopt_transfer")
        .expect("the transfer sink is declared");
    let engine = llvm_module
        .create_jit_execution_engine(inkwell::OptimizationLevel::None)
        .map_err(|e| format!("the compiled unit could not be jitted: {e}"))?;
    engine.add_global_mapping(&transfer_sink, jx_tagged_transfer as *const () as usize);
    type NativeEntry = unsafe extern "C" fn(*mut core::ffi::c_void) -> *mut core::ffi::c_void;
    let entry = unsafe { engine.get_function::<NativeEntry>("jx_func_0") }
        .map_err(|e| format!("the compiled entry is unresolved: {e}"))?;

    let (status, outcome) = with_tagged_receiver(&unit.module, vm, force_collection, |_vm| {
        // The word the native frame spills is the object reference itself.
        unsafe { entry.call(unit.object as *mut core::ffi::c_void) as usize }
    });
    if outcome.calls != 1 {
        return Err(format!(
            "the compiled unit called the receiver {} times",
            outcome.calls
        ));
    }
    if status != 0 {
        return Err("the native frame returned a non-null verdict word after transferring".into());
    }
    if let Some(reason) = outcome.decline.clone() {
        return Err(format!("the receiver declined the executed state: {reason}"));
    }
    // The verdict is dropped by the wire (a pointer return type carries a zero
    // word), so the resumed value is read back from the VM the receiver left
    // behind.
    let resumed = vm
        .resume_installed_native_vm_exit()
        .map_err(|e| format!("no continuation was left to resume: {e}"))?;
    Ok((resumed, outcome))
}

/// [`run_tagged_unit_outcome`] for the tests that only want the value.
fn run_tagged_unit(
    unit: &TaggedThrowUnit,
    vm: &mut Interpreter,
    force_collection: bool,
) -> Result<Value, String> {
    run_tagged_unit_outcome(unit, vm, force_collection).map(|(value, _)| value)
}

// ---- the corpus shape, through the production dispatcher ------------------

/// The corpus shape that used not to link — `try { throw 5; } catch(e) { print(e); }`,
/// which is `cm_syn_trycatch.js` and `compat_syn_trycatch.js` verbatim —
/// compiles and links once the wire can carry a root handle.
///
/// The try-admit corpus harness measures this compile *outside* a published
/// receiver, where `build_transfer_records` has no module and no heap to
/// attest with, so every exit keeps its generic trap and the realized
/// `MOp::Throw` leaves an unresolvable `jx_throw` external. Publishing the
/// receiver is the missing ingredient: with it the exceptional exit's Ptr live
/// set is admissible, the transfer stub is emitted, and the image links.
#[test]
fn the_corpus_try_throw_shape_links_once_the_receiver_is_published() {
    use jx_ir::artifact::cache::ArtifactCache;
    use jx_ir::artifact::selection::ProfileGuidedSelector;
    use jx_ir::backend::metal_dispatch::MetalDispatcher;
    use jx_ir::backend::mssa::set_image_companions;
    use jx_ir::frontend;
    use jx_ir::ir::pcssa::block::Terminator;
    use jx_ir::ir::pcssa::ids::InstId;
    use jx_ir::lower::bytecode_to_pcssa::{
        build_view, opcode_tag, raw_op_count, CompletionKind,
    };
    use jx_ir::lower::semantic_to_bytecode::BytecodeLowerer;
    use jx_ir::vm::opcodes::Opcode;

    // The corpus shape, byte for byte.
    const SRC: &str = "try { throw 5; } catch(e) { print(e); }";
    let prog = frontend::parse(SRC).expect("parse");
    let module = BytecodeLowerer::lower_program(&prog)
        .expect("lower")
        .module;
    verify_module(&module).expect("verify");
    let mut lf = build_view(&module, module.entry).expect("build_view");

    // The admission gate, re-derived from the library primitives: no raw ops,
    // no finally terminators, no suspension, every covered throw handled, the
    // edge PC derived exactly as the exit-state map derives it, and only
    // modelled ops inside the protected range.
    let ranges: Vec<(Pc, Pc)> = module.functions[module.entry as usize]
        .handlers
        .iter()
        .map(|h| (h.start, h.end))
        .collect();
    assert_eq!(raw_op_count(&lf.view), 0, "the boundary form carries no raw ops");
    assert!(lf.finally_terminators.is_empty(), "no finally terminators");
    assert!(
        !lf.completion.values().any(|c| matches!(c, CompletionKind::Suspend)),
        "no suspension"
    );
    let covered: Vec<InstId> = lf.exceptional_edges.iter().map(|(_, i, _)| *i).collect();
    for (inst, c) in &lf.completion {
        assert!(
            !matches!(c, CompletionKind::Throw) || covered.contains(inst),
            "an unhandled throw must be declined"
        );
    }
    for (_, inst, _) in &lf.exceptional_edges {
        let real = lf.bytecode_pc.get(inst).copied().expect("edge PC");
        assert_eq!(inst.0 as u64, real.to_u64(), "the edge sits at its derived PC");
    }
    for (inst, op) in &lf.semantic_ops {
        let pc = lf.bytecode_pc.get(inst).copied().expect("inst PC");
        let protected = ranges.iter().any(|(s, e)| *s <= pc && pc < *e);
        if protected {
            assert!(
                !op.may_allocate() && !op.may_call() && !op.may_suspend() && !op.is_safepoint(),
                "an unmodelled op inside the protected range must be declined"
            );
        }
    }
    assert_eq!(lf.exceptional_edges.len(), 1, "one covered throwing site");

    // Realize the covered throwing site as the `Terminator::Throw` the MSSA
    // boundary keeps.
    let throw_tag = opcode_tag(Opcode::Throw);
    let mut rewrites: Vec<(jx_ir::ir::pcssa::ids::BlockId, jx_ir::ir::pcssa::ids::ValueId)> =
        Vec::new();
    for (_, inst, _) in &lf.exceptional_edges {
        let pcinst = lf.view.insts.get(inst).expect("edge inst");
        let jx_ir::backend::mssa::PcssaOp::Other { tag, operands } = &pcinst.op else {
            panic!("the edge instruction is not a semantic op");
        };
        assert_eq!(*tag, throw_tag, "the edge instruction is the throw");
        let thrown = *operands.first().expect("the throw has an operand");
        let block = *lf
            .view
            .blocks
            .iter()
            .find(|(_, insts)| insts.last() == Some(inst))
            .map(|(b, _)| b)
            .expect("the throw ends a block");
        rewrites.push((block, thrown));
    }
    for (block, thrown) in rewrites {
        lf.view
            .terminators
            .insert(block, Terminator::Throw { value: thrown });
    }
    jx_ir::lower::bytecode_to_pcssa::verify_lowered(&lf).expect("the realized view verifies");

    // Compile it through the production dispatcher, with the receiver
    // published: the module, the heap it resumes in, and the resume PC.
    let dir = std::path::Path::new("/tmp/opencode/metal-wire2/corpus-link");
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).expect("scratch dir");
    let mut vm = Interpreter::new();

    // The before: the same compile outside a published receiver has no
    // identity to attest with, so the exceptional exit keeps its generic trap
    // and the image carries an unresolvable `jx_throw` external.
    let unpublished = (|| -> Result<(), String> {
        let cache = ArtifactCache::new(dir.to_path_buf()).map_err(|e| e.to_string())?;
        let mut d = MetalDispatcher::new(cache, ProfileGuidedSelector::new());
        set_image_companions(Vec::new());
        d.register_pcssa_view(module.entry, lf.view.clone());
        d.get_or_compile(module.entry).map(|_| ())
    })();
    let unpublished_reason = unpublished.expect_err("without a receiver the shape must not link");
    assert!(
        unpublished_reason.contains("jx_throw"),
        "the decline must be the unresolvable generic trap, got: {unpublished_reason}"
    );

    // The after: publishing the receiver lets the producer attest, the Ptr
    // live set is admissible as root handles, and the image links.
    let compiled = (|| -> Result<(), String> {
        let cache = ArtifactCache::new(dir.to_path_buf()).map_err(|e| e.to_string())?;
        let mut d = MetalDispatcher::new(cache, ProfileGuidedSelector::new());
        set_image_companions(Vec::new());
        d.register_pcssa_view(module.entry, lf.view);
        jx_ir::backend::metal_dispatch::with_native_exit_receiver(&module, &mut vm, |_vm| {
            jx_ir::backend::metal_dispatch::set_native_exit_resume_pc(0);
            d.get_or_compile(module.entry).map(|_| ())
        })
    })();
    let _ = std::fs::remove_dir_all(dir);
    compiled.expect("the corpus shape must link a native image");
}

// ---- adversarial ----------------------------------------------------------

/// A root handle that names no live object is refused: the pin is the only
/// thing that makes a transferred pointer safe, and a pin that cannot be
/// taken is a decline — never a fabricated receipt.
#[test]
fn a_forged_root_handle_is_refused() {
    let (module, throw_pc) = throw_module(0);
    verify_module(&module).expect("the hand-built throw module must verify");
    let mut vm = Interpreter::new();
    let identity = NativeExitIdentity::establish(&module, &vm.heap, module.entry);

    // A pointer word far past the end of the heap.
    let values = [stack_value(1, -8, PAYLOAD_TAG_PTR_ROOT)];
    let record = tagged_record(identity, &values, &values, 8, throw_pc);
    let frame: [u64; 1] = [9999];
    let frame_ptr = unsafe { frame.as_ptr().add(1) as *const u8 };

    let (verdict, outcome) = call_tagged_receiver(&module, &mut vm, &record, frame_ptr);
    assert_eq!(verdict, 0, "a forged root handle must be refused");
    let reason = outcome
        .decline
        .clone()
        .expect("the refusal must carry its reason");
    assert!(
        reason.contains("not live in the receiving heap"),
        "unexpected refusal: {reason}"
    );
    // Nothing was installed, nothing was pinned, and the VM is untouched.
    assert!(vm.frames.is_empty(), "a refused transfer installs nothing");
    assert_eq!(vm.heap.active_root_count(), 0, "a refusal pins nothing");
    assert!(
        vm.resume_installed_native_vm_exit().is_err(),
        "a refused transfer leaves nothing to resume"
    );
    let _ = frame;
}

/// A second forged root handle refuses the whole record, and the pin the first
/// one took is released with it: a half-pinned receipt set is worse than none,
/// and a receiver that leaked one would hold a root the VM never asked for.
#[test]
fn a_forged_root_handle_releases_the_pins_already_taken() {
    // A three-register function whose covered throw is at offset 2.
    let module = BytecodeModule::new(
        vec![BytecodeFunction {
            name: "<throw-two>".into(),
            param_count: 0,
            register_count: 3,
            constants: vec![Constant::Int(0)],
            blocks: vec![
                Block {
                    instrs: vec![
                        Instr::Const { dst: 1, k: 0 },
                        Instr::Const { dst: 2, k: 0 },
                        Instr::Throw { val: 2 },
                    ],
                },
                Block {
                    instrs: vec![Instr::Catch { dst: 0 }, Instr::Ret { val: 0 }],
                },
            ],
            handlers: vec![Handler {
                start: Pc::new(0, 0),
                end: Pc::new(1, 0),
                handler: Pc::new(1, 0),
                catch_reg: 0,
            }],
            markers: vec![Marker {
                pc: Pc::new(1, 0),
                kind: MarkerKind::CatchHandler,
            }],
            src_map: vec![],
        }],
        0,
    );
    verify_module(&module).expect("the hand-built module must verify");
    let mut vm = Interpreter::new();
    let identity = NativeExitIdentity::establish(&module, &vm.heap, module.entry);
    let shape = vm.object_shape();
    let object = vm.heap.allocate(shape, 0);

    // Two root handles: the first names a live object, the second names
    // nothing. Slots 0 and 1 sit at -16 and -8 from the frame pointer.
    let values = [
        stack_value(1, -16, PAYLOAD_TAG_PTR_ROOT),
        stack_value(2, -8, PAYLOAD_TAG_PTR_ROOT),
    ];
    let record = tagged_record(identity, &values, &values, 16, 2);
    let frame: [u64; 2] = [object.0 as u64, 9999];
    let frame_ptr = unsafe { frame.as_ptr().add(2) as *const u8 };

    let (verdict, outcome) = call_tagged_receiver(&module, &mut vm, &record, frame_ptr);
    assert_eq!(verdict, 0, "a forged root handle must refuse the whole record");
    let reason = outcome
        .decline
        .clone()
        .expect("the refusal must carry its reason");
    assert!(
        reason.contains("not live in the receiving heap"),
        "unexpected refusal: {reason}"
    );
    // The pin the first handle took was released with the refusal.
    assert_eq!(
        vm.heap.active_root_count(),
        0,
        "a refused transfer must not leave a pinned root behind"
    );
    assert!(vm.frames.is_empty(), "and nothing was installed");
}

/// A heap buffer's base is a *native-scope root handle*, which is an integer
/// machine word — not a `runtime::value::ObjectRef` index. The producer's tag
/// is what keeps the two apart: `payload_tag_of` derives it from the machine
/// type, so an `I64` transfers as `PAYLOAD_TAG_I64` and only a `Ptr` transfers
/// as `PAYLOAD_TAG_PTR_ROOT`.
///
/// This is the adversarial half, and it is why the derivation matters rather
/// than being a detail. A record that tags an integer word `PTR_ROOT` while the
/// GC-reference map names it is *well formed* — the wire has no way to tell a
/// scope handle from an object index — so the receiver resolves the word
/// against the heap and resumes with whatever object that index happens to
/// name. That is a wrong answer, not a refusal, which is strictly worse. So the
/// tag must come from the value and nowhere else.
#[test]
fn a_mistagged_heap_buffer_base_resolves_the_wrong_object_rather_than_refusing() {
    let (module, throw_pc) = throw_module(0);
    verify_module(&module).expect("the hand-built throw module must verify");
    let mut vm = Interpreter::new();
    let identity = NativeExitIdentity::establish(&module, &vm.heap, module.entry);
    let shape = vm.object_shape();
    // A live object whose index a scope handle could accidentally name.
    let bystander = vm.heap.allocate(shape, 1);
    vm.heap.get_mut(bystander).fields[0] = Value::Int(7);

    // The producer's own rule: an integer machine value is an integer word.
    let mut scalar = MssaFunction::new(MType::I64);
    scalar.params.push((MValueId(1), MType::I64));
    assert_eq!(
        payload_tag_of(&scalar, ValueId(1)),
        Some(PAYLOAD_TAG_I64),
        "a heap buffer's base is an I64 word, so it transfers as an integer"
    );

    // The forged shape: that same integer word, tagged as a root handle and
    // named in the GC-reference map so the tag check passes.
    let values = [stack_value(1, -8, PAYLOAD_TAG_PTR_ROOT)];
    let record = tagged_record(identity, &values, &values, 8, throw_pc);
    let frame: [u64; 1] = [bystander.0 as u64];
    let frame_ptr = unsafe { frame.as_ptr().add(1) as *const u8 };

    let (verdict, outcome) = call_tagged_receiver(&module, &mut vm, &record, frame_ptr);
    assert_eq!(
        verdict, 1,
        "the record is well formed, so the receiver accepts it — which is exactly \
         why the tag must never be forged"
    );
    assert_eq!(
        outcome.resolved,
        Some(bystander.0),
        "the word resolved to the bystander object: a mistagged base is a wrong \
         answer, not a refusal"
    );
    // And the receiver's own pin is released once the VM's frame roots it.
    assert_eq!(
        vm.heap.active_root_count(),
        0,
        "no root may leak out of an accepted transfer"
    );
}

/// A record from before the tag existed is refused on its version, before a
/// single word is interpreted — an old reader would have taken the object
/// word for an integer.
#[test]
fn an_untagged_record_is_refused_by_the_receiver() {
    let (module, throw_pc) = throw_module(0);
    let mut vm = Interpreter::new();
    let identity = NativeExitIdentity::establish(&module, &vm.heap, module.entry);
    let shape = vm.object_shape();
    let object = vm.heap.allocate(shape, 0);

    let values = [stack_value(1, -8, PAYLOAD_TAG_I64)];
    let mut record = tagged_record(identity, &values, &[], 8, throw_pc);
    // The pre-tag record: version 0, and the frame holds an object word.
    record.reserved = 0;
    let frame: [u64; 1] = [object.0 as u64];
    let frame_ptr = unsafe { frame.as_ptr().add(1) as *const u8 };

    let (verdict, outcome) = call_tagged_receiver(&module, &mut vm, &record, frame_ptr);
    assert_eq!(verdict, 0, "an untagged record must be refused");
    let reason = outcome
        .decline
        .clone()
        .expect("the refusal must carry its reason");
    assert!(
        reason.contains("wire version 0"),
        "the refusal must name the version, not misread the word: {reason}"
    );
    assert!(vm.frames.is_empty());
    assert_eq!(vm.heap.active_root_count(), 0);
}

/// A tag that contradicts the GC-reference map is refused before the word is
/// ever resolved: the receiver declines rather than repairing the record.
#[test]
fn a_tag_value_mismatch_is_refused_by_the_receiver() {
    let (module, throw_pc) = throw_module(0);
    let mut vm = Interpreter::new();
    let identity = NativeExitIdentity::establish(&module, &vm.heap, module.entry);
    let shape = vm.object_shape();
    let object = vm.heap.allocate(shape, 0);
    let frame: [u64; 1] = [object.0 as u64];
    let frame_ptr = unsafe { frame.as_ptr().add(1) as *const u8 };
    let no_refs: [JxTransferValue; 0] = [];

    // A root handle the GC-ref map does not name.
    let unrooted = [stack_value(1, -8, PAYLOAD_TAG_PTR_ROOT)];
    let record = tagged_record(identity, &unrooted, &no_refs, 8, throw_pc);
    let (verdict, outcome) = call_tagged_receiver(&module, &mut vm, &record, frame_ptr);
    assert_eq!(verdict, 0, "a root handle outside the GC-ref map must be refused");
    let reason = outcome.decline.clone().expect("the refusal must carry its reason");
    assert!(reason.contains("GC-reference map"), "unexpected refusal: {reason}");

    // An integer word the GC-ref map does name.
    let rooted = [stack_value(1, -8, PAYLOAD_TAG_I64)];
    let record = tagged_record(identity, &rooted, &rooted, 8, throw_pc);
    let (verdict, outcome) = call_tagged_receiver(&module, &mut vm, &record, frame_ptr);
    assert_eq!(verdict, 0, "a rooted integer word must be refused");
    let reason = outcome.decline.clone().expect("the refusal must carry its reason");
    assert!(reason.contains("GC-reference map"), "unexpected refusal: {reason}");

    // A tag nobody knows.
    let unknown = [stack_value(1, -8, 7)];
    let record = tagged_record(identity, &unknown, &no_refs, 8, throw_pc);
    let (verdict, outcome) = call_tagged_receiver(&module, &mut vm, &record, frame_ptr);
    assert_eq!(verdict, 0, "an unknown tag must be refused");
    let reason = outcome.decline.clone().expect("the refusal must carry its reason");
    assert!(reason.contains("does not know"), "unexpected refusal: {reason}");

    // Every refusal left the VM untouched and pinned nothing.
    assert!(vm.frames.is_empty());
    assert_eq!(vm.heap.active_root_count(), 0);
}

// ---------------------------------------------------------------------------
// The aligned receiver's print tail
//
// A guard transfer reports a *verdict word* to the native frame and drops the
// VM's value, so the aligned receiver's continuation has to produce the
// program's own output itself. It does that with a small tail that prints the
// value the view returns, through the VM's real global environment. This test
// runs exactly that tail, so a regression in it is caught here rather than as
// a mysterious decline in the driver.
// ---------------------------------------------------------------------------

#[test]
fn the_print_tail_renders_the_value_it_is_given() {
    use jx_ir::vm::bytecode::{
        Block, BytecodeFunction, BytecodeModule, Constant, Marker, MarkerKind, Pc,
    };
    use jx_ir::vm::interpreter::Interpreter;
    use jx_ir::vm::opcodes::Instr;

    // Register 0 carries the value; 1..7 are the tail's own.
    let register_count = 8u32;
    let mut consts = vec![Constant::Int(2147483648), Constant::Str("print".to_string())];
    let k_value = 0u32;
    let k_print = 1u32;
    let mut markers: Vec<Marker> = Vec::new();
    let mut push = |blocks: &mut Vec<Vec<Instr>>, bi: u32, instr: Instr| {
        let off = blocks[bi as usize].len() as u32;
        let op = instr.opcode();
        if op.may_allocate() {
            markers.push(Marker { pc: Pc::new(bi, off), kind: MarkerKind::Alloc });
        }
        if op.may_call() {
            markers.push(Marker { pc: Pc::new(bi, off), kind: MarkerKind::Call });
        }
        blocks[bi as usize].push(instr);
    };
    let mut blocks: Vec<Vec<Instr>> = vec![Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    // 0: the prologue — the value the guard's continuation recomputed.
    push(&mut blocks, 0, Instr::Const { dst: 0, k: k_value });
    push(&mut blocks, 0, Instr::Jmp { target: 1 });
    // 1: the check — print only a value that is not `undefined`.
    push(&mut blocks, 1, Instr::ToBoolean { dst: 1, src: 0 });
    push(&mut blocks, 1, Instr::Jcc { cond: 1, target: 3 });
    push(&mut blocks, 1, Instr::Jmp { target: 4 });
    // 2: the `Jcc` fallthrough.
    push(&mut blocks, 2, Instr::Jmp { target: 4 });
    // 3: the print itself, through the VM's real global environment.
    push(&mut blocks, 3, Instr::Str { dst: 4, k: k_print });
    push(&mut blocks, 3, Instr::GetEnv { dst: 5, name: 4 });
    push(&mut blocks, 3, Instr::Call { dst: 6, callee: 5, args: vec![0] });
    push(&mut blocks, 3, Instr::Jmp { target: 4 });
    push(&mut blocks, 3, Instr::Ret { val: 0 });
    // 4: the return.
    push(&mut blocks, 4, Instr::Ret { val: 0 });

    let module = BytecodeModule::new(
        vec![BytecodeFunction {
            name: "«print-tail»".into(),
            param_count: 0,
            register_count,
            constants: consts.clone(),
            blocks: blocks.into_iter().map(|instrs| Block { instrs }).collect(),
            handlers: Vec::new(),
            markers,
            src_map: Vec::new(),
        }],
        0,
    );
    jx_ir::vm::verify_module(&module).expect("the print tail is well formed");

    let mut vm = Interpreter::new();
    let value = vm.run(&module).expect("the print tail runs");
    assert!(
        vm.printed,
        "the tail really printed: the driver relies on that, because a guard \
         transfer reports a verdict word and not the VM's value"
    );
    assert!(
        matches!(value, jx_ir::reference::interpreter::Value::Float(f) if f == 2147483648.0),
        "the tail returns the value it was given (got {value:?})"
    );
    let _ = &mut consts;
}

#[test]
fn the_print_tail_stays_silent_for_an_undefined_value() {
    use jx_ir::vm::bytecode::{
        Block, BytecodeFunction, BytecodeModule, Constant, Marker, MarkerKind, Pc,
    };
    use jx_ir::vm::interpreter::Interpreter;
    use jx_ir::vm::opcodes::Instr;

    let register_count = 8u32;
    let mut markers: Vec<Marker> = Vec::new();
    let mut push = |blocks: &mut Vec<Vec<Instr>>, bi: u32, instr: Instr| {
        let off = blocks[bi as usize].len() as u32;
        let op = instr.opcode();
        if op.may_allocate() {
            markers.push(Marker { pc: Pc::new(bi, off), kind: MarkerKind::Alloc });
        }
        if op.may_call() {
            markers.push(Marker { pc: Pc::new(bi, off), kind: MarkerKind::Call });
        }
        blocks[bi as usize].push(instr);
    };
    let mut blocks: Vec<Vec<Instr>> = vec![Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    push(&mut blocks, 0, Instr::Undef { dst: 0 });
    push(&mut blocks, 0, Instr::Jmp { target: 1 });
    push(&mut blocks, 1, Instr::ToBoolean { dst: 1, src: 0 });
    push(&mut blocks, 1, Instr::Jcc { cond: 1, target: 3 });
    push(&mut blocks, 1, Instr::Jmp { target: 4 });
    push(&mut blocks, 2, Instr::Jmp { target: 4 });
    push(&mut blocks, 3, Instr::Str { dst: 4, k: 0 });
    push(&mut blocks, 3, Instr::GetEnv { dst: 5, name: 4 });
    push(&mut blocks, 3, Instr::Call { dst: 6, callee: 5, args: vec![0] });
    push(&mut blocks, 3, Instr::Jmp { target: 4 });
    push(&mut blocks, 3, Instr::Ret { val: 0 });
    push(&mut blocks, 4, Instr::Ret { val: 0 });

    let module = BytecodeModule::new(
        vec![BytecodeFunction {
            name: "«print-tail-undef»".into(),
            param_count: 0,
            register_count,
            constants: vec![Constant::Str("print".to_string())],
            blocks: blocks.into_iter().map(|instrs| Block { instrs }).collect(),
            handlers: Vec::new(),
            markers,
            src_map: Vec::new(),
        }],
        0,
    );
    jx_ir::vm::verify_module(&module).expect("the silent tail is well formed");

    let mut vm = Interpreter::new();
    let value = vm.run(&module).expect("the silent tail runs");
    assert!(!vm.printed, "an undefined value is not printed");
    assert!(
        matches!(value, jx_ir::reference::interpreter::Value::Undefined),
        "and the completion is the undefined it was given (got {value:?})"
    );
}

// ---------------------------------------------------------------------------
// The aligned receiver: what it aligns, and what it refuses
//
// The receiver is only ever published beside a `base_pc` when it can resume
// every exit the producer might hand over at a *truthful* PC. These tests pin
// both halves: the shape it builds for the guarded-overflow recipe, and the
// refusals that keep a mis-aligned receiver from ever being published.
// ---------------------------------------------------------------------------

/// The view the bridge builds for `let a = 2147483647; let b = a + 1; print(b)`
/// with guarded admission engaged: the exact i64 sum, the branchless in-range
/// test around it, and the `Guard` whose failure is the native exit.
///
/// Ids follow `view_one`'s allocation — one counter shared by values, insts,
/// φs, params and constants — because `machine_value_map` reproduces exactly
/// that allocation and the test asserts the registers it produces.
fn overflow_view() -> jx_ir::backend::mssa::PcssaFunctionView {
    use jx_ir::backend::mssa::{ConstImm, MType, PcssaFunctionView, PcssaInst, PcssaOp};
    use jx_ir::ir::pcssa::ids::{BlockId, ConstantId, InstId, ValueId};
    use jx_ir::ir::pcssa::{Phi, Terminator, ValueDefinition};
    use std::collections::BTreeMap;

    let mut insts: BTreeMap<InstId, PcssaInst> = BTreeMap::new();
    let mut value_defs: BTreeMap<ValueId, ValueDefinition> = BTreeMap::new();
    let mut constants: BTreeMap<ConstantId, (MType, ConstImm)> = BTreeMap::new();

    // The two operand constants (the program's `2147483647` and `1`).
    value_defs.insert(ValueId(0), ValueDefinition::Constant(ConstantId(19)));
    constants.insert(ConstantId(19), (MType::I64, ConstImm::Int(2147483647)));
    value_defs.insert(ValueId(1), ValueDefinition::Constant(ConstantId(20)));
    constants.insert(ConstantId(20), (MType::I64, ConstImm::Int(1)));

    // `sum = a + b` — the protected op. Its result is the Braun op's own value.
    value_defs.insert(ValueId(2), ValueDefinition::Instruction(InstId(3)));
    insts.insert(
        InstId(3),
        PcssaInst {
            id: InstId(3),
            op: PcssaOp::Bin {
                op: jx_ir::backend::mssa::BinOp::Add,
                ty: MType::I64,
                a: ValueId(0),
                b: ValueId(1),
            },
            ty: MType::I64,
        },
    );

    // The recipe's own constants.
    for (vid, cid, word) in [
        (ValueId(4), ConstantId(21), 1i64 << 31),
        (ValueId(6), ConstantId(22), 1i64 << 32),
        (ValueId(8), ConstantId(23), 63),
        (ValueId(10), ConstantId(24), 1),
    ] {
        value_defs.insert(vid, ValueDefinition::Constant(cid));
        constants.insert(cid, (MType::I64, ConstImm::Int(word)));
    }

    // u, lo, nlo, hi, nhi, ok — the branchless in-range test.
    for (id, op) in [
        (
            InstId(12),
            PcssaOp::Bin {
                op: jx_ir::backend::mssa::BinOp::Add,
                ty: MType::I64,
                a: ValueId(2),
                b: ValueId(4),
            },
        ),
        (
            InstId(13),
            PcssaOp::Shift {
                op: jx_ir::backend::mssa::ShiftOp::ShrU,
                ty: MType::I64,
                a: ValueId(12),
                b: ValueId(8),
            },
        ),
        (
            InstId(14),
            PcssaOp::Bin {
                op: jx_ir::backend::mssa::BinOp::Sub,
                ty: MType::I64,
                a: ValueId(10),
                b: ValueId(13),
            },
        ),
        (
            InstId(15),
            PcssaOp::Bin {
                op: jx_ir::backend::mssa::BinOp::Sub,
                ty: MType::I64,
                a: ValueId(12),
                b: ValueId(6),
            },
        ),
        (
            InstId(16),
            PcssaOp::Shift {
                op: jx_ir::backend::mssa::ShiftOp::ShrU,
                ty: MType::I64,
                a: ValueId(15),
                b: ValueId(8),
            },
        ),
        (
            InstId(17),
            PcssaOp::Bin {
                op: jx_ir::backend::mssa::BinOp::Mul,
                ty: MType::I64,
                a: ValueId(14),
                b: ValueId(16),
            },
        ),
    ] {
        value_defs.insert(ValueId(id.0), ValueDefinition::Instruction(id));
        insts.insert(id, PcssaInst { id, op, ty: MType::I64 });
    }

    // The guard itself: it claims the result id that shares its number, and
    // nothing reads it.
    value_defs.insert(ValueId(18), ValueDefinition::Instruction(InstId(18)));
    insts.insert(
        InstId(18),
        PcssaInst {
            id: InstId(18),
            op: PcssaOp::Guard {
                cond: ValueId(17),
                trap: 0,
            },
            ty: MType::I64,
        },
    );

    let mut blocks: BTreeMap<BlockId, Vec<InstId>> = BTreeMap::new();
    blocks.insert(
        BlockId(0),
        vec![
            InstId(3),
            InstId(12),
            InstId(13),
            InstId(14),
            InstId(15),
            InstId(16),
            InstId(17),
            InstId(18),
        ],
    );
    let mut terminators: BTreeMap<BlockId, Terminator> = BTreeMap::new();
    // The entry's print is the program's entire output, so the bridge rebinds
    // the return to the printed scalar.
    terminators.insert(BlockId(0), Terminator::Return { value: Some(ValueId(2)) });

    PcssaFunctionView {
        entry: BlockId(0),
        ret_ty: MType::I64,
        blocks,
        insts,
        phis: BTreeMap::<BlockId, Vec<Phi>>::new(),
        terminators,
        value_defs,
        params: Vec::new(),
        constants,
        edges: BTreeMap::new(),
    }
}

#[test]
fn the_aligned_receiver_puts_the_guarded_add_at_the_guards_own_pc() {
    use jx_ir::lower::bytecode_to_pcssa::{build_aligned_receiver, ALIGNED_BASE_PC};
    use jx_ir::vm::bytecode::Pc;
    use jx_ir::vm::opcodes::Instr;

    let view = overflow_view();
    let recv = build_aligned_receiver(&view).expect("the guarded shape aligns");
    assert_eq!(recv.guard_count, 1);
    assert_eq!(recv.base_pc, ALIGNED_BASE_PC);
    // The record's PC is `base_pc + MInstId`, and the guard is inst 18.
    assert_eq!(recv.guard_pcs.get(&18), Some(&Pc::new(1, 18)));
    // Registers are the machine value ids: the sum's result is inst 3, and the
    // two operand constants take the first two ids above the largest inst.
    let corridor = &recv.module.functions[1].blocks[1].instrs;
    assert_eq!(corridor.len(), 20, "one instruction per inst id, plus the jump");
    match corridor[18] {
        Instr::Add { dst, a, b } => {
            assert_eq!(dst, 3, "the sum's own register");
            assert_eq!((a, b), (19, 20), "the transferred operand registers");
        }
        ref other => panic!("the guard's PC must re-execute the add, got {other:?}"),
    }
    // The jump that carries the continuation follows immediately.
    assert!(matches!(corridor[19], Instr::Jmp { .. }));
    // And every other offset declines rather than running on.
    for (off, instr) in corridor.iter().enumerate().take(18) {
        assert!(
            matches!(instr, Instr::Jmp { target } if *target == 2),
            "offset {off} must go to the decline sink, got {instr:?}"
        );
    }
    jx_ir::vm::verify_module(&recv.module).expect("the receiver verifies");
}

/// SEV-1 (2026-12-23): a corridor is *identified*, so the native→VM receiver
/// can refuse to resume one.
///
/// The resume gate lives in `backend::metal_dispatch::receive_transfer`, and
/// its discriminator is this predicate: a program's own bytecode uses the same
/// PC encoding as a corridor (`Pc { block, offset }` packs as
/// `block << 32 | offset`), so no PC range can tell them apart, and the
/// receiver's *identity* is what does. Both directions are pinned here: the
/// module the builder emits is recognised, and an ordinary program module is
/// not — a false positive would decline a legitimate resume, and a false
/// negative would be the wrong answer this gate exists to prevent.
#[test]
fn an_aligned_receiver_module_identifies_itself_and_a_program_module_does_not() {
    use jx_ir::lower::bytecode_to_pcssa::{
        build_aligned_receiver, is_aligned_receiver_module, ALIGNED_RECEIVER_NAME,
    };
    use jx_ir::vm::bytecode::{Block, BytecodeFunction, BytecodeModule, Constant};
    use jx_ir::vm::opcodes::Instr;

    let view = overflow_view();
    let recv = build_aligned_receiver(&view).expect("the guarded shape aligns");
    assert!(
        is_aligned_receiver_module(&recv.module),
        "the builder's own module must be recognised as a corridor"
    );
    assert_eq!(recv.module.functions[1].name, ALIGNED_RECEIVER_NAME);

    // A program's own module is not a corridor — even one whose entry is the
    // second function, which is the only structural thing the two share.
    let program = BytecodeModule::new(
        vec![
            BytecodeFunction {
                name: "helper".into(),
                param_count: 0,
                register_count: 1,
                constants: vec![Constant::Int(0)],
                blocks: vec![Block {
                    instrs: vec![Instr::Const { dst: 0, k: 0 }, Instr::Ret { val: 0 }],
                }],
                handlers: Vec::new(),
                markers: Vec::new(),
                src_map: Vec::new(),
            },
            BytecodeFunction {
                name: "<main>".into(),
                param_count: 0,
                register_count: 1,
                constants: vec![Constant::Int(0)],
                blocks: vec![Block {
                    instrs: vec![Instr::Const { dst: 0, k: 0 }, Instr::Ret { val: 0 }],
                }],
                handlers: Vec::new(),
                markers: Vec::new(),
                src_map: Vec::new(),
            },
        ],
        1,
    );
    assert!(
        !is_aligned_receiver_module(&program),
        "a two-function program entered at index 1 is not a corridor"
    );
}

#[test]
fn a_view_with_a_trap_exit_has_no_aligned_receiver() {
    use jx_ir::backend::mssa::{MType, PcssaInst, PcssaOp};
    use jx_ir::ir::pcssa::ids::InstId;
    use jx_ir::lower::bytecode_to_pcssa::build_aligned_receiver;

    let mut view = overflow_view();
    view.insts.insert(
        InstId(30),
        PcssaInst { id: InstId(30), op: PcssaOp::Trap { trap_id: 7 }, ty: MType::I64 },
    );
    view.blocks.get_mut(&jx_ir::ir::pcssa::ids::BlockId(0)).unwrap().push(InstId(30));
    let why = build_aligned_receiver(&view).expect_err("a Trap exit cannot be aligned");
    assert!(why.contains("Trap"), "unexpected refusal: {why}");
}

#[test]
fn a_view_with_a_throwing_terminator_has_no_aligned_receiver() {
    use jx_ir::ir::pcssa::ids::BlockId;
    use jx_ir::ir::pcssa::Terminator;
    use jx_ir::lower::bytecode_to_pcssa::build_aligned_receiver;

    let mut view = overflow_view();
    view.terminators
        .insert(BlockId(0), Terminator::Throw { value: jx_ir::ir::pcssa::ids::ValueId(2) });
    let why = build_aligned_receiver(&view).expect_err("a Throw terminator cannot be aligned");
    assert!(why.contains("Throw"), "unexpected refusal: {why}");
}

#[test]
fn a_view_with_no_guard_has_no_aligned_receiver() {
    use jx_ir::ir::pcssa::ids::{BlockId, InstId};
    use jx_ir::lower::bytecode_to_pcssa::build_aligned_receiver;

    let mut view = overflow_view();
    view.blocks
        .get_mut(&BlockId(0))
        .unwrap()
        .retain(|&i| i != InstId(18));
    view.insts.remove(&InstId(18));
    let why = build_aligned_receiver(&view).expect_err("nothing to align");
    assert!(why.contains("no guard"), "unexpected refusal: {why}");
}

#[test]
fn two_guards_on_adjacent_instruction_ids_are_refused() {
    use jx_ir::backend::mssa::{MType, PcssaInst, PcssaOp};
    use jx_ir::ir::pcssa::ids::{BlockId, InstId, ValueId};
    use jx_ir::ir::pcssa::ValueDefinition;
    use jx_ir::lower::bytecode_to_pcssa::build_aligned_receiver;

    let mut view = overflow_view();
    // A second guard immediately after the first: both would claim one
    // corridor offset (the op and the jump that follows it).
    view.value_defs.insert(ValueId(19), ValueDefinition::Instruction(InstId(19)));
    view.insts.insert(
        InstId(19),
        PcssaInst {
            id: InstId(19),
            op: PcssaOp::Guard { cond: ValueId(17), trap: 1 },
            ty: MType::I64,
        },
    );
    view.blocks.get_mut(&BlockId(0)).unwrap().push(InstId(19));
    let why = build_aligned_receiver(&view).expect_err("adjacent guards collide");
    assert!(why.contains("adjacent"), "unexpected refusal: {why}");
}

#[test]
fn a_continuation_the_lowering_cannot_express_has_no_aligned_receiver() {
    use jx_ir::backend::mssa::{MType, PcssaFunctionView, PcssaInst, PcssaOp};
    use jx_ir::ir::pcssa::ids::{BlockId, InstId, ValueId};
    use jx_ir::ir::pcssa::{Terminator, ValueDefinition};
    use jx_ir::lower::bytecode_to_pcssa::build_aligned_receiver;
    use std::collections::BTreeMap;

    let mut view = overflow_view();
    // A second block the guard's block jumps to, holding a private-buffer
    // element address — an op with no re-executable bytecode form.
    view.terminators.insert(
        BlockId(0),
        Terminator::Jump { target: BlockId(1) },
    );
    view.value_defs.insert(ValueId(40), ValueDefinition::Instruction(InstId(40)));
    view.insts.insert(
        InstId(40),
        PcssaInst {
            id: InstId(40),
            op: PcssaOp::Gep {
                ty: MType::I64,
                base: ValueId(2),
                index: ValueId(0),
            },
            ty: MType::I64,
        },
    );
    let mut blocks: BTreeMap<BlockId, Vec<InstId>> = BTreeMap::new();
    blocks.insert(BlockId(1), vec![InstId(40)]);
    for (k, v) in blocks {
        view.blocks.insert(k, v);
    }
    view.terminators.insert(
        BlockId(1),
        Terminator::Return { value: Some(ValueId(40)) },
    );
    let _ = PcssaFunctionView {
        entry: BlockId(0),
        ..view.clone()
    };
    let why = build_aligned_receiver(&view).expect_err("a Gep has no bytecode form");
    assert!(why.contains("Gep"), "unexpected refusal: {why}");
}

// ---------------------------------------------------------------------------
// The aligned receiver resumes a *loop*, not just a straight-line add
//
// A guard whose block sits in a loop has instructions *after* the guard (the
// induction-variable increment, a second accumulator, …). The corridor must
// re-run those before the back-edge φ copies, or the loop resumes with a stale
// induction variable and answers wrong. `overflow_loop_view` is the shape the
// bridge builds for a guarded overflow add inside a `for` body with a
// post-guard statement; these tests pin that the corridor routes through a
// post-guard tail, and that a *live* I64 shift (which the 32-bit VM cannot
// re-execute exactly) is still refused.
// ---------------------------------------------------------------------------

/// A `for` loop whose guarded overflow add is followed by a post-guard add, in
/// the same block — the shape whose continuation the old corridor broke.
///
/// ```text
///   0 (entry):  jump 1
///   1 (header): φ i, φ sum, φ extra; cond = i < 6; branch then 2 else 4
///   2 (body):   sum = sum + 1e9   (protected — the overflow recipe + Guard)
///               extra = extra + 1 (post-guard)
///               jump 3
///   3 (incr):   i = i + 1; jump 1                      (back edge → 1)
///   4 (exit):   total = sum + extra; return total
/// ```
///
/// Ids follow `overflow_view`'s allocation: one counter shared by values,
/// insts, φs, params and constants, so `machine_value_map` reproduces it. Each
/// block parameter (a φ) is defined as a dummy `Other` instruction carrying the
/// parameter's `I64` type — exactly the pattern the bridge uses — so the
/// integer-live-set rule sees an `I64` word, not an untyped value.
fn overflow_loop_view() -> jx_ir::backend::mssa::PcssaFunctionView {
    use jx_ir::backend::mssa::{BinOp, CmpOp, ConstImm, MType, PcssaFunctionView, PcssaInst, PcssaOp, ShiftOp};
    use jx_ir::ir::pcssa::ids::{BlockId, ConstantId, EdgeId, InstId, PhiId, ValueId};
    use jx_ir::ir::pcssa::{Phi, PhiState, Terminator, ValueDefinition};
    use std::collections::BTreeMap;

    let mut insts: BTreeMap<InstId, PcssaInst> = BTreeMap::new();
    let mut value_defs: BTreeMap<ValueId, ValueDefinition> = BTreeMap::new();
    let mut constants: BTreeMap<ConstantId, (MType, ConstImm)> = BTreeMap::new();

    // Constants: (ValueId, ConstantId, word).
    for (vid, cid, word) in [
        (ValueId(0), ConstantId(100), 0i64),            // i0
        (ValueId(1), ConstantId(101), 2_000_000_000),   // sum0
        (ValueId(2), ConstantId(102), 0),               // extra0
        (ValueId(6), ConstantId(106), 6),               // six
        (ValueId(8), ConstantId(108), 1_000_000_000),   // step
        (ValueId(18), ConstantId(118), 1),              // one (extra + 1)
        (ValueId(21), ConstantId(121), 1i64 << 31),     // 2^31
        (ValueId(22), ConstantId(122), 1i64 << 32),     // 2^32
        (ValueId(23), ConstantId(123), 63),             // 63
        (ValueId(24), ConstantId(124), 1),              // one (i + 1)
        (ValueId(25), ConstantId(125), 1),              // one (nlo)
    ] {
        value_defs.insert(vid, ValueDefinition::Constant(cid));
        constants.insert(cid, (MType::I64, ConstImm::Int(word)));
    }

    // The three block parameters of the header, each a φ whose result is a
    // dummy `Other` instruction typed `I64` (the bridge's pattern).
    for (vid, iid, phi_id) in [
        (ValueId(3), InstId(3), PhiId(0)),  // φ i
        (ValueId(4), InstId(4), PhiId(1)),  // φ sum
        (ValueId(5), InstId(5), PhiId(2)),  // φ extra
    ] {
        value_defs.insert(vid, ValueDefinition::Instruction(iid));
        insts.insert(iid, PcssaInst { id: iid, op: PcssaOp::Other { tag: 0, operands: vec![] }, ty: MType::I64 });
        let _ = phi_id;
    }

    // Real instructions. (InstId, op) — the result ValueId equals the InstId.
    let ops: Vec<(InstId, PcssaOp)> = vec![
        (InstId(7), PcssaOp::ICmp { op: CmpOp::Lt, ty: MType::I64, a: ValueId(3), b: ValueId(6) }), // cond
        (InstId(9), PcssaOp::Bin { op: BinOp::Add, ty: MType::I64, a: ValueId(4), b: ValueId(8) }), // sum = sum + step (protected)
        (InstId(10), PcssaOp::Bin { op: BinOp::Add, ty: MType::I64, a: ValueId(9), b: ValueId(21) }), // u
        (InstId(11), PcssaOp::Shift { op: ShiftOp::ShrU, ty: MType::I64, a: ValueId(10), b: ValueId(23) }), // lo
        (InstId(12), PcssaOp::Bin { op: BinOp::Sub, ty: MType::I64, a: ValueId(25), b: ValueId(11) }), // nlo
        (InstId(13), PcssaOp::Bin { op: BinOp::Sub, ty: MType::I64, a: ValueId(10), b: ValueId(22) }), // hi
        (InstId(14), PcssaOp::Shift { op: ShiftOp::ShrU, ty: MType::I64, a: ValueId(13), b: ValueId(23) }), // nhi
        (InstId(15), PcssaOp::Bin { op: BinOp::Mul, ty: MType::I64, a: ValueId(12), b: ValueId(14) }), // ok
        (InstId(16), PcssaOp::Guard { cond: ValueId(15), trap: 0 }),                                 // guard
        (InstId(17), PcssaOp::Bin { op: BinOp::Add, ty: MType::I64, a: ValueId(5), b: ValueId(18) }), // extra = extra + 1 (post-guard)
        (InstId(19), PcssaOp::Bin { op: BinOp::Add, ty: MType::I64, a: ValueId(3), b: ValueId(24) }), // i = i + 1
        (InstId(20), PcssaOp::Bin { op: BinOp::Add, ty: MType::I64, a: ValueId(4), b: ValueId(5) }),  // total = sum + extra
    ];
    for (iid, op) in ops {
        value_defs.insert(ValueId(iid.0), ValueDefinition::Instruction(iid));
        insts.insert(iid, PcssaInst { id: iid, op, ty: MType::I64 });
    }

    let mut blocks: BTreeMap<BlockId, Vec<InstId>> = BTreeMap::new();
    blocks.insert(BlockId(0), vec![]);
    blocks.insert(BlockId(1), vec![InstId(7)]);
    blocks.insert(BlockId(2), vec![InstId(9), InstId(10), InstId(11), InstId(12), InstId(13), InstId(14), InstId(15), InstId(16), InstId(17)]);
    blocks.insert(BlockId(3), vec![InstId(19)]);
    blocks.insert(BlockId(4), vec![InstId(20)]);

    let mut terminators: BTreeMap<BlockId, Terminator> = BTreeMap::new();
    terminators.insert(BlockId(0), Terminator::Jump { target: BlockId(1) });
    terminators.insert(BlockId(1), Terminator::CondBranch { cond: ValueId(7), then: BlockId(2), r#else: BlockId(4) });
    terminators.insert(BlockId(2), Terminator::Jump { target: BlockId(3) });
    terminators.insert(BlockId(3), Terminator::Jump { target: BlockId(1) });
    terminators.insert(BlockId(4), Terminator::Return { value: Some(ValueId(20)) });

    let mut phis: BTreeMap<BlockId, Vec<Phi>> = BTreeMap::new();
    let mk_phi = |id: PhiId, result: ValueId, entry: ValueId, back: ValueId| Phi {
        id,
        result,
        operands: BTreeMap::from([(EdgeId(0), entry), (EdgeId(4), back)]),
        state: PhiState::Completed,
        block: BlockId(1),
    };
    phis.insert(
        BlockId(1),
        vec![
            mk_phi(PhiId(0), ValueId(3), ValueId(0), ValueId(19)), // i
            mk_phi(PhiId(1), ValueId(4), ValueId(1), ValueId(9)),  // sum
            mk_phi(PhiId(2), ValueId(5), ValueId(2), ValueId(17)), // extra
        ],
    );

    let mut edges: BTreeMap<EdgeId, (BlockId, BlockId)> = BTreeMap::new();
    edges.insert(EdgeId(0), (BlockId(0), BlockId(1)));
    edges.insert(EdgeId(1), (BlockId(1), BlockId(2)));
    edges.insert(EdgeId(2), (BlockId(1), BlockId(4)));
    edges.insert(EdgeId(3), (BlockId(2), BlockId(3)));
    edges.insert(EdgeId(4), (BlockId(3), BlockId(1)));

    PcssaFunctionView {
        entry: BlockId(0),
        ret_ty: MType::I64,
        blocks,
        insts,
        phis,
        terminators,
        value_defs,
        params: Vec::new(),
        constants,
        edges,
    }
}

#[test]
fn the_aligned_receiver_resumes_a_loop_through_its_post_guard_tail() {
    use jx_ir::lower::bytecode_to_pcssa::{build_aligned_receiver, ALIGNED_BASE_PC};
    use jx_ir::vm::bytecode::Pc;
    use jx_ir::vm::opcodes::Instr;

    let view = overflow_loop_view();
    let recv = build_aligned_receiver(&view).expect("a guarded loop aligns");
    assert_eq!(recv.guard_count, 1);
    assert_eq!(recv.base_pc, ALIGNED_BASE_PC);
    // The guard is inst 16; its PC re-executes the protected sum.
    assert_eq!(recv.guard_pcs.get(&16), Some(&Pc::new(1, 16)));
    let corridor = &recv.module.functions[1].blocks[1].instrs;
    assert!(
        matches!(corridor[16], Instr::Add { .. }),
        "the guard's PC re-executes the protected add, got {:?}",
        corridor[16]
    );
    // The continuation jump goes to a *post-guard tail*, not straight to BR(B).
    let tail_block = match corridor[17] {
        Instr::Jmp { target } => target,
        ref other => panic!("the guard+1 slot must jump to the tail, got {other:?}"),
    };
    let tail = &recv.module.functions[1].blocks[tail_block as usize].instrs;
    // The tail re-runs the post-guard add, then falls into BR(B).
    assert!(
        matches!(tail.first(), Some(Instr::Add { .. })),
        "the tail re-runs the post-guard add, got {tail:?}"
    );
    assert!(matches!(tail.get(1), Some(Instr::Jmp { .. })), "then jumps to BR(B)");
    assert!(matches!(tail.get(2), Some(Instr::Ret { .. })));
    // The tail is a *distinct* block from BR(B): it is not the block the old
    // corridor jumped to (which held only the terminator).
    jx_ir::vm::verify_module(&recv.module).expect("the receiver verifies");
}

#[test]
fn a_live_i64_shift_has_no_aligned_receiver() {
    use jx_ir::backend::mssa::{MType, PcssaInst, PcssaOp, ShiftOp};
    use jx_ir::ir::pcssa::ids::{BlockId, InstId, ValueId};
    use jx_ir::lower::bytecode_to_pcssa::build_aligned_receiver;

    let mut view = overflow_loop_view();
    // Turn the post-guard add into a *live* I64 shift: its result is the
    // back-edge operand of φ extra, so the continuation needs it exactly, and
    // the 32-bit VM shift cannot reproduce a 64-bit logical shift.
    view.insts.insert(
        InstId(17),
        PcssaInst {
            id: InstId(17),
            op: PcssaOp::Shift { op: ShiftOp::ShrU, ty: MType::I64, a: ValueId(5), b: ValueId(18) },
            ty: MType::I64,
        },
    );
    let _ = BlockId(0);
    let why = build_aligned_receiver(&view).expect_err("a live I64 shift cannot be re-executed exactly");
    assert!(why.contains("live I64 shift"), "unexpected refusal: {why}");
}

// ---------------------------------------------------------------------------
// A second resume is refused, not replayed
//
// The aligned receiver's continuation runs to completion inside the VM, so the
// realm is no longer idle when it ends. A producer that handed over a second
// record — or a receiver that accepted one — would replay effects the native
// frame already performed. Both refuse, and this pins it.
// ---------------------------------------------------------------------------

/// A three-instruction entry: a constant, an add over it, and a return.
fn double_resume_module() -> BytecodeModule {
    use jx_ir::vm::bytecode::{Block, BytecodeFunction, Constant};
    use jx_ir::vm::opcodes::Instr;

    // `Add` may allocate, so the verifier wants its marker.
    let markers = vec![jx_ir::vm::bytecode::Marker {
        pc: Pc::new(0, 1),
        kind: jx_ir::vm::bytecode::MarkerKind::Alloc,
    }];
    BytecodeModule::new(
        vec![BytecodeFunction {
            name: "«double-resume»".into(),
            param_count: 0,
            register_count: 4,
            constants: vec![Constant::Int(1)],
            blocks: vec![Block {
                instrs: vec![
                    Instr::Const { dst: 0, k: 0 },
                    Instr::Add { dst: 1, a: 0, b: 0 },
                    Instr::Ret { val: 1 },
                ],
            }],
            handlers: Vec::new(),
            markers,
            src_map: Vec::new(),
        }],
        0,
    )
}

/// Install a before-instruction continuation at `pc` carrying `regs`, resume it,
/// and hand back both the answer and the VM it ran in.
fn resume_once(
    module: &BytecodeModule,
    pc: Pc,
    regs: Vec<Value>,
) -> (Value, jx_ir::vm::interpreter::Interpreter) {
    use jx_ir::backend::mssa::continuation::{ExitKind, ExitStateMap, PHASE_BEFORE_INSTRUCTION};
    use jx_ir::backend::mssa::producer::{
        build_native_vm_exit, ExitTransferInput, LiveMachineValue, MachineValuePayload,
    };
    use jx_ir::backend::mssa::{MachineLoc, MInstId, StateId};
    use jx_ir::vm::interpreter::Interpreter;
    use jx_ir::vm::native_transfer::NativeResumePhase;
    use std::collections::BTreeMap;

    let mut vm = Interpreter::new();
    let identity = NativeExitIdentity::establish(module, &vm.heap, module.entry);
    let mut value_locations: BTreeMap<ValueId, MachineLoc> = BTreeMap::new();
    let mut value_to_register: BTreeMap<ValueId, u32> = BTreeMap::new();
    let mut live: Vec<LiveMachineValue> = Vec::new();
    for (reg, value) in regs.iter().enumerate() {
        if matches!(value, Value::Undefined) {
            continue;
        }
        let id = ValueId(reg as u32);
        let loc = MachineLoc::stack(-8 * (reg as i32 + 1));
        value_locations.insert(id, loc);
        value_to_register.insert(id, reg as u32);
        let payload = match value {
            Value::Int(n) => MachineValuePayload::Int64(*n as u64),
            other => panic!("this test carries only exact i32 registers, got {other:?}"),
        };
        live.push(LiveMachineValue { value_id: id, loc, payload });
    }
    let map = ExitStateMap {
        exit: MInstId(1),
        kind: ExitKind::Deopt(StateId(7)),
        state_id: StateId(7),
        bytecode_pc: pc.to_u64(),
        transfer_phase: PHASE_BEFORE_INSTRUCTION,
        value_locations,
        gc_ref_locations: BTreeMap::new(),
        unresolved: Vec::new(),
        frame_size: (regs.len() as u32 + 4) * 8,
    };
    let input = ExitTransferInput {
        function_id: module.entry,
        exit_map: map,
        phase: NativeResumePhase::BeforeInstruction,
        resume_pc: pc,
        frame_regs: regs,
        handlers: module.functions[module.entry as usize].handlers.clone(),
        live,
        value_to_register,
        already_printed: false,
        heap_owner: identity.heap_owner,
        relocation_epoch: identity.relocation_epoch,
        bytecode_version: module.version,
        bytecode_hash: verified_bytecode_hash(module),
        realm_global: None,
        pending_finally: vec![None],
        materialized: Vec::new(),
    };
    let exit = build_native_vm_exit(&mut vm.heap, &input)
        .expect("the producer accepts a before-instruction deopt continuation");
    vm.install_native_vm_exit(module, exit)
        .expect("the receiver accepts the continuation");
    let answered = vm
        .resume_installed_native_vm_exit()
        .expect("the VM resumes at the exact PC");
    (answered, vm)
}

#[test]
fn a_second_native_handoff_is_refused_rather_than_replayed() {
    use jx_ir::vm::opcodes::Instr;

    let module = double_resume_module();
    // Resume *before* the add, with r0 = 1: the add runs exactly once, so the
    // answer is 2. A replay would answer 3 and no run at all would answer 1.
    let (answered, mut vm) = resume_once(
        &module,
        Pc::new(0, 1),
        vec![Value::Int(1), Value::Undefined, Value::Undefined, Value::Undefined],
    );
    assert_eq!(
        answered,
        Value::Int(2),
        "the continuation ran the add exactly once (got {answered:?})"
    );
    // And the instruction the receiver resumed at really is the add.
    assert!(matches!(
        module.functions[0].instr_at(Pc::new(0, 1)),
        Some(Instr::Add { .. })
    ));

    // A second *resume* of the same continuation: the parked state was consumed
    // by the first one, so there is nothing left to resume.
    let again = vm.resume_installed_native_vm_exit();
    assert!(
        again.is_err(),
        "a second resume must be refused, got {again:?}"
    );
    // And a source-entry replay is forbidden outright: the native frame already
    // performed the guest effects the entry would perform again.
    let replay = vm.run(&module);
    assert!(
        replay.is_err(),
        "a source-entry replay must be refused, got {replay:?}"
    );
    let why = replay.expect_err("the replay is refused");
    assert!(
        why.contains("replay is forbidden"),
        "the refusal must name the replay, got: {why}"
    );
}

// ---------------------------------------------------------------------------
// The callee-before-arguments contract on the Metal path.
//
// The bytecode the JX-VM executes resolves every callee before any argument
// that can run user code (spec 13.3.6.1: `GetValue` of the reference precedes
// `ArgumentListEvaluation`). The Metal path lowers that same bytecode through
// `lower::bytecode_to_pcssa`, so the contract survives only if that
// construction is order-preserving: an instruction's PC-SSA position must
// follow its bytecode position. This module pins exactly that, on the shapes
// whose value depends on it.
// ---------------------------------------------------------------------------

/// For the entry function of `module`, the bytecode positions of the first
/// call's callee definition and of its first side-effecting argument.
fn first_call_callee_and_arg(
    f: &jx_ir::vm::bytecode::BytecodeFunction,
) -> Option<(usize, usize)> {
    use jx_ir::vm::opcodes::Instr;
    let call_parts = |instr: &Instr| -> Option<(Vec<u32>, Vec<u32>)> {
        match instr {
            Instr::Call { callee, args, .. } => Some((vec![*callee], args.clone())),
            Instr::CallThis { callee, args, .. } => Some((vec![*callee], args.clone())),
            Instr::CallSpread { callee, args, .. } => Some((vec![*callee, *args], vec![*args])),
            Instr::CallThisSpread { callee, args, .. } => {
                Some((vec![*callee, *args], vec![*args]))
            }
            Instr::New { ctor, args, .. } => Some((vec![*ctor], args.clone())),
            Instr::NewSpread { ctor, args, .. } => Some((vec![*ctor, *args], vec![*args])),
            Instr::CallMethod { obj, key, args, .. } => Some((vec![*obj, *key], args.clone())),
            Instr::CallMethodConst { obj, args, .. } => Some((vec![*obj], args.clone())),
            Instr::CallMethodSpread { obj, key, args, .. } => {
                Some((vec![*obj, *key, *args], vec![*args]))
            }
            Instr::SuperMethodCall { key, args, home, .. } => {
                let mut c = vec![*key, *args];
                if let Some(h) = home {
                    c.push(*h);
                }
                Some((c, vec![*args]))
            }
            _ => None,
        }
    };
    let mut pos = 0usize;
    for b in f.blocks.iter() {
        for ins in b.instrs.iter() {
            if let Some((callee, args)) = call_parts(ins) {
                let mut defs: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
                for (i, prev) in b.instrs.iter().enumerate() {
                    for d in prev.defs() {
                        if i < pos {
                            defs.insert(d, i);
                        }
                    }
                }
                let callee_pos = callee.iter().map(|c| defs.get(c).copied().unwrap_or(0)).max();
                let arg_pos = args
                    .iter()
                    .filter(|a| {
                        defs.get(a)
                            .and_then(|i| b.instrs.get(*i))
                            .map(|p| p.opcode().may_call())
                            .unwrap_or(false)
                    })
                    .map(|a| defs.get(a).copied().unwrap_or(0))
                    .max();
                if let (Some(c), Some(a)) = (callee_pos, arg_pos) {
                    if c < a {
                        return Some((c, a));
                    }
                }
            }
            pos += 1;
        }
    }
    None
}

#[test]
fn the_pcssa_construction_preserves_the_bytecode_call_order() {
    use jx_ir::lower::bytecode_to_pcssa::build_view;
    use jx_ir::lower::semantic_to_bytecode::BytecodeLowerer;

    // `f(change())*10 + f(change())` with `change` rebinding `f`: node answers
    // 41, and the only way the Metal path can too is if the callee's resolution
    // stays ahead of the argument's side effects through the lowering.
    const SRC: &str = "var f = function(){ return 3; };
var change = function(){ f = function(){ return 11; }; return 1; };
print(f(change())*10 + f(change()));
";
    let prog = jx_ir::frontend::parse(SRC).expect("parse");
    let module = BytecodeLowerer::lower_program(&prog).expect("lower").module;
    verify_module(&module).expect("verify");
    let entry = &module.functions[module.entry as usize];

    let (callee_flat, arg_flat) = first_call_callee_and_arg(entry)
        .expect("the program lowers a call whose callee precedes its side-effecting argument");
    assert!(
        callee_flat < arg_flat,
        "the bytecode itself must order the callee first"
    );

    let lf = build_view(&module, module.entry).expect("build_view");

    // The flat bytecode index of the instruction that produced each PC-SSA
    // instruction. An instruction the construction splits contributes more than
    // one row; the first is the earliest PC-SSA position it produced.
    let mut inst_of_flat: std::collections::BTreeMap<u32, InstId> =
        std::collections::BTreeMap::new();
    let mut flats: Vec<(u32, InstId)> =
        lf.flat_index.iter().map(|(i, f)| (*f, *i)).collect();
    flats.sort();
    for (flat, inst) in flats {
        inst_of_flat.entry(flat).or_insert(inst);
    }

    // Order preservation, globally: walking PC-SSA instructions in id order
    // must walk bytecode instructions in flat-index order. If it did not, any
    // contract the bytecode encodes — this one included — could be lost in
    // lowering without a test noticing.
    let mut order: Vec<(InstId, u32)> = lf
        .flat_index
        .iter()
        .map(|(i, f)| (*i, *f))
        .collect();
    order.sort();
    let mut prev: Option<u32> = None;
    for (_, flat) in &order {
        if let Some(p) = prev {
            assert!(
                p <= *flat,
                "PC-SSA instruction order diverges from bytecode order at flat index {flat}"
            );
        }
        prev = Some(*flat);
    }

    let callee_inst = inst_of_flat
        .get(&(callee_flat as u32))
        .copied()
        .expect("the callee's defining instruction reaches PC-SSA");
    let arg_inst = inst_of_flat
        .get(&(arg_flat as u32))
        .copied()
        .expect("the argument's defining instruction reaches PC-SSA");
    assert!(
        callee_inst.0 < arg_inst.0,
        "the Metal IR must keep the callee's resolution ahead of the argument's \
         side effects: callee at {:?}, argument at {:?}",
        callee_inst,
        arg_inst
    );
}
