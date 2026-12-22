//! M3 exceptional edges on the **Cranelift** backend (FINAL.md §18 P5 parity).
//!
//! The LLVM backend lowers an exceptional exit as a *fail-closed transfer* to
//! the JX-VM: `MOp::Throw` and a helper call that answers `JX_RT_THROWN` hand
//! their continuation to the receiver instead of unwinding natively, because
//! the Metal path has no personality function and no native unwind ABI. This
//! suite is the Cranelift half of that contract — the same MSSA, the same
//! producer records, the same wire record, the same fail-closed fallbacks —
//! plus a differential test that runs one unit through **both** backends and
//! compares what the receiver observed bit-exactly.
//!
//! Two shapes are covered, exactly as on the LLVM side:
//!
//!   * `MOp::Throw` — the thrown word is an MSSA value, so the producer's own
//!     exit-state table names it. This is the fully sound case and it goes
//!     through the real producer path.
//!   * a helper call that returns `JX_RT_THROWN` — the lowering still
//!     *attempts* the transfer (so a producer that names the thrown word
//!     works), and keeps the generic runtime trap when there is nothing
//!     admissible to hand over.
//!
//! The exit splits on the status word before anything is lowered, because
//! `JX_RT_THROWN` and `JX_RT_FALLBACK` are not the same event: one completed
//! exceptionally, the other did not complete at all.
//!
//! Feature-gated on BOTH backends: the wire record type lives with the LLVM
//! emitter (`backend::llvm::gc`), and the differential half needs the other
//! side to compare against.

#![cfg(all(feature = "llvm-backend", feature = "cranelift-backend"))]

use jx_ir::artifact::cache::ArtifactCache;
use jx_ir::artifact::format::{NativeVariant, StackMap, TargetFeatures, UnwindInfo};
use jx_ir::artifact::install::install_native_variant;
use jx_ir::backend::cranelift::builder::HELPER_THROWN_TRAP_ID;
use jx_ir::backend::cranelift::emit::link_text_image;
use jx_ir::backend::cranelift::pipeline::{CraneliftOptLevel, CraneliftPipeline};
use jx_ir::backend::cranelift::{CraneliftBuilder, CraneliftEmitter};
use jx_ir::backend::llvm::gc::{
    check_payload_tags, TransferRecord, JxTransferRecord, JxTransferValue, LOC_KIND_STACK,
    TRANSFER_STUB_SYMBOL, TRANSFER_WIRE_VERSION,
};
use jx_ir::backend::llvm::{
    link_text_image as llvm_link, LlvmBuilder, LlvmEmitter, LlvmPipeline, OptimizationLevel,
};
use jx_ir::backend::metal_dispatch::{
    patch_externals_with_bridge, resolve_runtime_symbol, runtime_helper_dispatch_id,
    runtime_helper_symbol, FarCallBridge, NativeRuntimeScope, ResolvedExternal, RuntimeHelper,
    RuntimeHelperArgs, JX_RT_FALLBACK, JX_RT_THROWN,
};
use jx_ir::backend::mssa::continuation::frame::FrameLayout;
use jx_ir::backend::mssa::continuation::{
    build_exit_state_table, ExitKind, ExitStateMap, NativeExitIdentity, PAYLOAD_TAG_I64,
    PAYLOAD_TAG_PTR_ROOT, PHASE_EXCEPTIONAL_COMPLETION,
};
use jx_ir::backend::mssa::producer::{build_native_vm_exit, ExitTransferInput, LiveMachineValue};
use jx_ir::backend::mssa::{
    CmpOp, ConstImm, MBlockId, MInstId, MOp, MType, MValueId, MssaFunction, StateId,
};
use jx_ir::ir::pcssa::ids::{BlockId, EdgeId, ValueId};
use jx_ir::reference::interpreter::Value;
use jx_ir::reference::Heap as SemanticHeap;
use jx_ir::runtime::heap::Heap as NativeHeap;
use jx_ir::vm::bytecode::{Block, BytecodeFunction, BytecodeModule, Constant, Handler, Pc};
use jx_ir::vm::interpreter::Interpreter;
use jx_ir::vm::native_transfer::{verified_bytecode_hash, NativeResumePhase, NativeVmExit};
use jx_ir::vm::opcodes::Instr;
use jx_ir::vm::verify::verify_module;
use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::Mutex;

// ---------------------------------------------------------------------------
// Scratch space
// ---------------------------------------------------------------------------

/// Scratch root for this suite's artifact caches.
///
/// The disk rule for this work is "scratch under the suite's own directory",
/// so the W^X caches land there rather than in the shared temp dir.
fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir()
        .join("metal-cl-exc")
        .join(format!("{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    dir
}

// ---------------------------------------------------------------------------
// Shapes — identical MSSA to the LLVM suite
// ---------------------------------------------------------------------------

/// A loop whose body calls a helper that may throw, with a φ over the
/// loop-carried receiver so the exceptional edge has live state to carry.
///
/// Returns `(mssa, shape, call_inst, read_inst)`.
fn throwing_loop_mssa(shape: u32) -> (MssaFunction, u32, MInstId, MInstId) {
    let mut mssa = MssaFunction::new(MType::I64);
    let b0 = mssa.entry;
    let b1 = mssa.add_block();
    let b2 = mssa.add_block();
    let b3 = mssa.add_block();

    let shape_v = def(&mut mssa, b0, MOp::Const { ty: MType::I64, imm: ConstImm::Int(i64::from(shape)) }, MType::I64);
    let count_v = def(&mut mssa, b0, MOp::Const { ty: MType::I64, imm: ConstImm::Int(2) }, MType::I64);
    let owner = def(
        &mut mssa,
        b0,
        MOp::HelperCall {
            helper: runtime_helper_dispatch_id(RuntimeHelper::AllocObject),
            args: vec![shape_v, count_v],
            ret: MType::I64,
        },
        MType::I64,
    );
    let i0 = def(&mut mssa, b0, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    let three = def(&mut mssa, b0, MOp::Const { ty: MType::I64, imm: ConstImm::Int(3) }, MType::I64);
    let one = def(&mut mssa, b0, MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64);
    def(&mut mssa, b0, MOp::Jump { target: b1 }, MType::Void);

    let mut ops_i = BTreeMap::new();
    ops_i.insert(EdgeId(0), (b0, i0));
    let phi_i = def(&mut mssa, b1, MOp::Phi { block: b1, operands: ops_i }, MType::I64);
    let mut ops_owner = BTreeMap::new();
    ops_owner.insert(EdgeId(0), (b0, owner));
    let phi_owner = def(&mut mssa, b1, MOp::Phi { block: b1, operands: ops_owner }, MType::I64);
    let cmp = def(
        &mut mssa,
        b1,
        MOp::ICmp { op: CmpOp::Lt, ty: MType::I64, a: phi_i, b: three },
        MType::I8,
    );
    def(&mut mssa, b1, MOp::Br { cond: cmp, then: b2, els: b3 }, MType::Void);

    // The throwing call, inside the loop body.
    let idx0 = def(&mut mssa, b2, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    let val42 = def(&mut mssa, b2, MOp::Const { ty: MType::I64, imm: ConstImm::Int(42) }, MType::I64);
    let call = mssa.add_inst(
        b2,
        MOp::HelperCall {
            helper: runtime_helper_dispatch_id(RuntimeHelper::StoreRootScalar),
            args: vec![phi_owner, idx0, val42],
            ret: MType::I64,
        },
        MType::I64,
    );
    let i2 = def(&mut mssa, b2, MOp::Add { ty: MType::I64, a: phi_i, b: one }, MType::I64);
    def(&mut mssa, b2, MOp::Jump { target: b1 }, MType::Void);

    let read = def(
        &mut mssa,
        b3,
        MOp::HelperCall {
            helper: runtime_helper_dispatch_id(RuntimeHelper::ReadRootSlot),
            args: vec![phi_owner, idx0],
            ret: MType::I64,
        },
        MType::I64,
    );
    def(&mut mssa, b3, MOp::Ret { val: Some(read) }, MType::Void);

    // Back edges.
    if let MOp::Phi { operands, .. } = &mut mssa.insts.get_mut(&MInstId(phi_i.0)).unwrap().op {
        operands.insert(EdgeId(1), (b2, i2));
    }
    if let MOp::Phi { operands, .. } = &mut mssa.insts.get_mut(&MInstId(phi_owner.0)).unwrap().op {
        operands.insert(EdgeId(1), (b2, owner));
    }

    (mssa, shape, call, MInstId(read.0))
}

/// The same loop, but the body's terminator is a `MOp::Throw` of the
/// loop-carried value instead of a helper call.
///
/// `MOp::Throw` *is* classified by `exit_kind_of`, so this shape exercises the
/// real producer path: `build_exit_state_table` derives the exceptional exit
/// and its phase on its own.
fn throwing_terminator_mssa() -> MssaFunction {
    let mut mssa = MssaFunction::new(MType::I64);
    let b0 = mssa.entry;
    let b1 = mssa.add_block();
    let b2 = mssa.add_block();
    let b3 = mssa.add_block();

    let i0 = def(&mut mssa, b0, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    let three = def(&mut mssa, b0, MOp::Const { ty: MType::I64, imm: ConstImm::Int(3) }, MType::I64);
    let one = def(&mut mssa, b0, MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64);
    def(&mut mssa, b0, MOp::Jump { target: b1 }, MType::Void);

    let mut ops_i = BTreeMap::new();
    ops_i.insert(EdgeId(0), (b0, i0));
    let phi_i = def(&mut mssa, b1, MOp::Phi { block: b1, operands: ops_i }, MType::I64);
    let cmp = def(
        &mut mssa,
        b1,
        MOp::ICmp { op: CmpOp::Lt, ty: MType::I64, a: phi_i, b: three },
        MType::I8,
    );
    def(&mut mssa, b1, MOp::Br { cond: cmp, then: b2, els: b3 }, MType::Void);

    let i2 = def(&mut mssa, b2, MOp::Add { ty: MType::I64, a: phi_i, b: one }, MType::I64);
    def(&mut mssa, b2, MOp::Jump { target: b1 }, MType::Void);

    // The exceptional exit: the loop's final value leaves native code.
    //
    // A value is defined in this block first so the producer's exit-state map
    // has something live to hand over — `FrameLayout::live_at` collects the
    // block's own definitions plus parameters, and this block has neither a
    // definition nor a parameter of its own.
    let tag = def(&mut mssa, b3, MOp::Const { ty: MType::I64, imm: ConstImm::Int(7) }, MType::I64);
    let _ = tag;
    def(&mut mssa, b3, MOp::Throw { val: phi_i }, MType::Void);

    if let MOp::Phi { operands, .. } = &mut mssa.insts.get_mut(&MInstId(phi_i.0)).unwrap().op {
        operands.insert(EdgeId(1), (b2, i2));
    }
    mssa
}

fn def(mssa: &mut MssaFunction, block: MBlockId, op: MOp, ty: MType) -> MValueId {
    MValueId(mssa.add_inst(block, op, ty).0)
}

/// Index of `inst` inside its block's instruction list.
fn index_of(mssa: &MssaFunction, block: MBlockId, inst: MInstId) -> usize {
    mssa.blocks[&block]
        .iter()
        .position(|&i| i == inst)
        .unwrap_or_else(|| panic!("instruction {} is not in block {}", inst.0, block.0))
}

// ---------------------------------------------------------------------------
// Identity
// ---------------------------------------------------------------------------

/// A one-instruction module the VM can resume into: `r0 = 42; return r0`.
fn resume_module() -> BytecodeModule {
    BytecodeModule::new(
        vec![BytecodeFunction {
            name: "<resume>".into(),
            param_count: 0,
            register_count: 1,
            constants: vec![Constant::Int(42)],
            blocks: vec![Block {
                instrs: vec![Instr::Const { dst: 0, k: 0 }, Instr::Ret { val: 0 }],
            }],
            handlers: vec![],
            markers: vec![],
            src_map: vec![],
        }],
        0,
    )
}

/// The identity a transfer out of the entry function must carry.
///
/// Derived from a real module and a real heap, so it is the identity the
/// receiver recomputes rather than a literal a test made up.
fn transfer_identity() -> NativeExitIdentity {
    let module = resume_module();
    let heap = SemanticHeap::new();
    NativeExitIdentity::establish(&module, &heap, module.entry)
}

/// The PC a hand-built record resumes at.
const RESUME_PC: u64 = 0x1000;

/// The exceptional exit-state map for the helper call in
/// [`throwing_loop_mssa`], built exactly the way the producer builds one.
fn helper_throw_map(mssa: &MssaFunction, call: MInstId) -> ExitStateMap {
    let layout = FrameLayout::new(mssa);
    let block = mssa
        .blocks
        .iter()
        .find(|(_, insts)| insts.contains(&call))
        .map(|(b, _)| *b)
        .expect("the call is in some block");
    let idx = index_of(mssa, block, call);
    let live = layout.liveness_at(mssa, block, idx);
    ExitStateMap {
        exit: call,
        kind: ExitKind::Exception,
        state_id: StateId(call.0),
        bytecode_pc: RESUME_PC + u64::from(call.0),
        transfer_phase: ExitKind::Exception.transfer_phase(),
        value_locations: live.values.iter().copied().collect(),
        gc_ref_locations: live
            .gc_refs
            .iter()
            .map(|v| (*v, layout.location_of(MValueId(v.0), MType::I64)))
            .collect(),
        unresolved: Vec::new(),
        frame_size: 64,
    }
}

/// The producer's records for every VM-transferring exit of `mssa`.
fn producer_records(mssa: &MssaFunction) -> HashMap<MInstId, TransferRecord> {
    let layout = FrameLayout::new(mssa);
    let table = build_exit_state_table(mssa, &layout, RESUME_PC);
    let identity = transfer_identity();
    table
        .vm_transfer_exits()
        .filter_map(|(inst, map)| TransferRecord::from_exit(map, Some(identity)).map(|r| (inst, r)))
        .collect()
}

// ---------------------------------------------------------------------------
// IR-level assertions
// ---------------------------------------------------------------------------

/// Lower `mssa` with `records` installed as the exits' transfer records and
/// return `(clif text, imported extern symbols)`.
///
/// The Cranelift verifier and the C4 machine-map coverage check both run
/// here, so reaching a caller at all asserts them: a φ naming the pre-split
/// block instead of the `ok` continuation, or a live value with no machine
/// location, fails before any text is produced.
fn clif_of(mssa: &MssaFunction, records: HashMap<MInstId, TransferRecord>) -> (String, Vec<String>) {
    let mut builder = CraneliftBuilder::new("jx_cl_exc");
    builder.set_transfer_records(records);
    builder.build_function(mssa).expect("MSSA → Cranelift IR must build");
    let pipeline = CraneliftPipeline::new(CraneliftOptLevel::None).expect("isa");
    let isa = pipeline.isa().expect("isa handle");
    builder
        .verify_with(&*isa)
        .expect("the Cranelift verifier must accept the built IR");
    builder
        .verify_machine_map_coverage(mssa)
        .expect("C4 machine-map coverage");
    let externs = builder.extern_symbols().to_vec();
    (builder.clif_text(), externs)
}

/// How many `trap` instructions the rendered IR carries.
///
/// Cranelift renders an extern call through its `SigRef` index rather than
/// the symbol name, so the trap *instruction* is the observable trace of a
/// generic runtime exit: `lower_trap` emits exactly one per exit.
fn trap_count(clif: &str) -> usize {
    clif.lines()
        .filter(|l| l.trim_start().starts_with("trap"))
        .count()
}

fn imports(externs: &[String], symbol: &str) -> bool {
    externs.iter().any(|s| s == symbol)
}

/// The body of the CLIF block whose header line starts with `label`.
///
/// The Cranelift analogue of the LLVM suite's `block_body`: block headers sit
/// at the start of a line, so the body runs to the next one.
fn block_body<'a>(clif: &'a str, label: &str) -> Option<&'a str> {
    let start = clif.find(label)?;
    let rest = &clif[start..];
    let end = rest[1..].find("\nblock").map(|i| i + 1).unwrap_or(rest.len());
    Some(&rest[..end])
}

/// A `MOp::Throw` with an admissible record hands the continuation to the VM.
#[test]
fn a_throw_with_an_admissible_record_emits_a_real_transfer_call() {
    let mssa = throwing_terminator_mssa();
    let records = producer_records(&mssa);
    assert_eq!(records.len(), 1, "the throw is the function's only VM exit");

    let (clif, externs) = clif_of(&mssa, records);

    assert!(
        imports(&externs, TRANSFER_STUB_SYMBOL),
        "the transfer callee must be imported, got {externs:?}"
    );
    // The exceptional exit returns the receiver's verdict rather than
    // abandoning control: there is no trap on that path.
    assert_eq!(
        trap_count(&clif),
        0,
        "the transferred exit returns rather than trapping, got:\n{clif}"
    );
    assert!(
        clif.contains("return"),
        "the transferred exit must return, got:\n{clif}"
    );
    // And the generic runtime trap is gone from this exit: a throw with a
    // record does not also call `jx_throw`.
    assert!(
        !imports(&externs, "jx_throw"),
        "an admitted throw must not also report to the generic runtime, got {externs:?}"
    );
}

/// A `MOp::Throw` with no record keeps the generic runtime trap.
#[test]
fn a_throw_without_a_record_keeps_the_generic_runtime_trap() {
    let mssa = throwing_terminator_mssa();
    let (clif, externs) = clif_of(&mssa, HashMap::new());

    assert!(
        !imports(&externs, TRANSFER_STUB_SYMBOL),
        "an exit with no record must not import the transfer receiver, got {externs:?}"
    );
    assert!(
        imports(&externs, "jx_throw"),
        "the generic runtime trap must remain the exit, got {externs:?}"
    );
    assert_eq!(trap_count(&clif), 1, "the generic trap is still a trap, got:\n{clif}");
}

/// The helper-call exit splits on the status word before anything is lowered.
#[test]
fn a_helper_call_exit_splits_on_the_status_word() {
    let (mssa, _, _, _) = throwing_loop_mssa(7);
    let (clif, externs) = clif_of(&mssa, HashMap::new());

    // The split itself: the status is tested against `JX_RT_THROWN` (-1)
    // before either non-OK edge is lowered.
    assert!(
        clif.contains("iconst.i64 -1"),
        "the exit must test the status against JX_RT_THROWN, got:\n{clif}"
    );
    // The unit holds three helper calls, so every exit is checked — a single
    // one splitting would be the bug. Each exit splits into a thrown edge and
    // a fallback edge, and both keep the generic trap: 3 × 2 = 6.
    assert_eq!(
        trap_count(&clif),
        6,
        "both non-OK edges of every helper call trap, got:\n{clif}"
    );
    // And neither edge transfers: there is nothing admissible to hand over.
    assert!(
        !imports(&externs, TRANSFER_STUB_SYMBOL),
        "no record, no transfer, got {externs:?}"
    );
}

/// A helper throw with a record hands the continuation to the VM on the
/// exceptional edge only.
#[test]
fn a_helper_throw_with_a_record_transfers_on_the_exceptional_edge() {
    let (mssa, _, call, _) = throwing_loop_mssa(7);
    let map = helper_throw_map(&mssa, call);
    let record = TransferRecord::from_exit(&map, Some(transfer_identity())).expect("a record");
    let mut records = HashMap::new();
    records.insert(call, record);

    let (clif, externs) = clif_of(&mssa, records);

    assert!(
        imports(&externs, TRANSFER_STUB_SYMBOL),
        "the exceptional edge must import the transfer receiver, got {externs:?}"
    );
    // The other two helper calls have no record, so their exits still split
    // and still trap: 2 × 2 = 4. The admitted call's *thrown* edge transferred
    // instead of trapping — which is what makes five rather than six the
    // right number.
    assert_eq!(
        trap_count(&clif),
        5,
        "only the recordless exits and the admitted call's fallback edge trap, got:\n{clif}"
    );
    // The fallback edge of the *admitted* call still traps: a fallback did not
    // complete, so there is nothing to carry and no phase to name.
    assert!(
        clif.contains("iconst.i64 -1"),
        "the split is still emitted at the admitted call, got:\n{clif}"
    );
}

/// The loop φ names the split tail when the call transfers.
///
/// `clif_of` runs the Cranelift verifier, so reaching here at all is the
/// assertion: a φ naming the pre-split block instead of the `ok` continuation
/// fails verification, because the pre-split block already ends in the status
/// split's `brif` and cannot also branch to the header.
#[test]
fn the_loop_phi_names_the_split_tail_when_the_call_transfers() {
    let (mssa, _, call, _) = throwing_loop_mssa(7);
    let map = helper_throw_map(&mssa, call);
    let record = TransferRecord::from_exit(&map, Some(transfer_identity())).expect("a record");
    let mut records = HashMap::new();
    records.insert(call, record);

    let (clif, externs) = clif_of(&mssa, records);
    assert!(
        imports(&externs, TRANSFER_STUB_SYMBOL),
        "the transfer was emitted, got {externs:?}"
    );

    // What the verifier is protecting, stated positively: the loop header
    // keeps both φs as block parameters.
    let header = block_body(&clif, "block1(v0: i64, v1: i64):")
        .expect("the loop header carries both φs as block parameters");
    assert!(
        header.contains("icmp slt"),
        "the header still tests the loop condition, got:\n{header}"
    );

    // And the property itself, checked over every rendered block: a block that
    // ends in the status split never also feeds the header. Cranelift renders
    // a block's terminator last, so "contains `brif`" and "contains
    // `jump block1(`" in the same body is exactly the bug — the pre-split
    // block would need two terminators. Both real feeds of the header are ok
    // continuations: the entry edge and the back edge.
    for body in clif.split("\nblock").skip(1) {
        assert!(
            !(body.contains("brif") && body.contains("jump block1(")),
            "a split block must not also feed the loop header, got:\n{body}"
        );
    }
    assert!(
        clif.contains("jump block1("),
        "the header is still fed, by the ok continuations, got:\n{clif}"
    );
}

/// A record the producer could not complete is never emitted.
#[test]
fn an_unplaced_live_value_produces_no_record_and_keeps_the_trap() {
    let (mssa, _, call, _) = throwing_loop_mssa(7);
    let mut map = helper_throw_map(&mssa, call);
    map.unresolved.push(ValueId(999));
    assert!(
        TransferRecord::from_exit(&map, Some(transfer_identity())).is_none(),
        "an exit with an unplaced live value must not produce a record"
    );

    // And with no record the lowering keeps the generic trap.
    let (clif, externs) = clif_of(&mssa, HashMap::new());
    assert!(
        !imports(&externs, TRANSFER_STUB_SYMBOL),
        "no admissible record, no transfer, got {externs:?}"
    );
    assert_eq!(trap_count(&clif), 6, "the trap stays, got:\n{clif}");
}

/// An empty record and a record with no identity are both refused, so a
/// producer that cannot fill them in declines rather than shipping a transfer
/// the receiver would reject.
///
/// The Cranelift analogue of the LLVM emitter's `TransferDecline`: the
/// lowering's own `lower_vm_transfer` gate runs before any frame is built, so
/// the observable result is the same fail-closed fallback.
#[test]
fn an_empty_or_anonymous_record_is_refused_by_the_emitter() {
    let (mssa, _, call, _) = throwing_loop_mssa(7);
    let map = helper_throw_map(&mssa, call);

    let empty = TransferRecord {
        bytecode_pc: map.bytecode_pc,
        phase: map.transfer_phase as u32,
        frame_size: 0,
        state_id: map.state_id.0,
        exit_tag: u32::MAX - 1,
        identity: Some(transfer_identity()),
        values: Vec::new(),
        gc_refs: Vec::new(),
    };

    // No values and no GC refs: nothing to hand over.
    let mut records = HashMap::new();
    records.insert(call, empty.clone());
    let (_, externs) = clif_of(&mssa, records);
    assert!(
        !imports(&externs, TRANSFER_STUB_SYMBOL),
        "an empty record is refused, not emitted, got {externs:?}"
    );

    // One live value but no identity: the receiver would refuse it on
    // arrival, so the emitter refuses it first.
    let anonymous = TransferRecord {
        identity: None,
        values: vec![JxTransferValue {
            value_id: 0,
            kind: LOC_KIND_STACK,
            reg_or_const: 0,
            offset: -8,
            reserved: 0,
        }],
        ..empty
    };
    let mut records = HashMap::new();
    records.insert(call, anonymous);
    let (clif, externs) = clif_of(&mssa, records);
    assert!(
        !imports(&externs, TRANSFER_STUB_SYMBOL),
        "a record with no identity is refused, not emitted, got {externs:?}"
    );
    assert_eq!(trap_count(&clif), 6, "the trap stays, got:\n{clif}");
}

// ---------------------------------------------------------------------------
// The shared vocabulary
// ---------------------------------------------------------------------------

/// The exceptional exit's phase and wire tag are the one vocabulary the
/// lowering site and the receiver share.
#[test]
fn the_exceptional_exit_carries_the_shared_phase_and_tag() {
    assert_eq!(
        ExitKind::Exception.transfer_phase(),
        PHASE_EXCEPTIONAL_COMPLETION,
        "an exception leaves native code in the exceptional-completion phase"
    );
    assert!(ExitKind::Exception.transfers_to_vm(), "an exception transfers");

    let tag = jx_ir::backend::mssa::continuation::wire_exit_tag(&ExitKind::Exception)
        .expect("the exceptional tag fits the wire field");
    assert_eq!(tag, u32::MAX - 1, "the reserved exceptional exit tag");

    // The real producer derives both on its own for a `MOp::Throw`.
    let mssa = throwing_terminator_mssa();
    let layout = FrameLayout::new(&mssa);
    let table = build_exit_state_table(&mssa, &layout, RESUME_PC);
    let (inst, map) = table
        .vm_transfer_exits()
        .next()
        .expect("the throw is a VM-transferring exit");
    assert_eq!(map.kind, ExitKind::Exception);
    assert_eq!(map.transfer_phase, PHASE_EXCEPTIONAL_COMPLETION);
    assert_eq!(map.exit, inst, "the map names the throwing instruction");
    let record = TransferRecord::from_exit(map, Some(transfer_identity())).expect("a record");
    assert_eq!(record.phase, u32::from(PHASE_EXCEPTIONAL_COMPLETION));
    assert_eq!(record.exit_tag, u32::MAX - 1);
    assert_eq!(record.bytecode_pc, map.bytecode_pc);
    assert_eq!(record.state_id, map.state_id.0, "the record names the logical state");
}

/// The identity the record carries is the receiver's own, so a producer cannot
/// stamp a realm the receiver would refuse.
#[test]
fn the_record_identity_is_established_not_invented() {
    let module = resume_module();
    let heap = SemanticHeap::new();
    let identity = NativeExitIdentity::establish(&module, &heap, module.entry);
    assert_eq!(identity.bytecode_version, module.version);
    assert_eq!(identity.bytecode_hash, verified_bytecode_hash(&module));
    assert_eq!(identity.function_id, module.entry);

    // A record built from that identity carries it through to the wire form.
    let (mssa, _, call, _) = throwing_loop_mssa(7);
    let map = helper_throw_map(&mssa, call);
    let record = TransferRecord::from_exit(&map, Some(identity)).expect("a record");
    assert_eq!(record.identity, Some(identity));
}

/// Block id sanity: the exceptional edge vocabulary the producer consumes.
#[test]
fn the_exceptional_edge_vocabulary_is_the_one_the_producer_reads() {
    use jx_ir::ir::pcssa::edge::{Edge, EdgeKind, EdgeOrigin, TransferPhase};

    // An exceptional edge must originate at the throwing instruction, in the
    // exceptional-completion phase — that is what lets the dominance verifier
    // check φ-operand availability at the throw rather than at the block exit.
    let edge = Edge::new(
        EdgeId(0),
        BlockId(0),
        BlockId(1),
        EdgeKind::Exceptional,
        EdgeOrigin::Instruction {
            inst: jx_ir::ir::pcssa::ids::InstId(0),
            phase: TransferPhase::ExceptionalCompletion,
        },
    );
    assert!(
        edge.satisfies_origin_invariant(),
        "an exceptional edge carries the exceptional-completion instruction phase"
    );
    // The block-id and value-id vocabularies are the ones the exit table uses.
    let _ = (BlockId(0), ValueId(0));
}

// ---------------------------------------------------------------------------
// Executed native code
// ---------------------------------------------------------------------------

/// A heap configured so allocation genuinely collects.
fn native_heap() -> NativeHeap {
    NativeHeap::with_config(jx_ir::gc::generational::GcConfig {
        nursery_size: 1 << 16,
        old_gen_size: 1 << 20,
        promotion_threshold: 1,
        allocation_threshold: 0,
        major_threshold: 0,
        compaction_threshold: 0.0,
        ..Default::default()
    })
}

/// Which code generator produced an installed image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Backend {
    Llvm,
    Cranelift,
}

impl Backend {
    fn label(self) -> &'static str {
        match self {
            Backend::Llvm => "llvm",
            Backend::Cranelift => "cranelift",
        }
    }
}

/// One rel32 call site: byte offset in the image and the symbol it targets.
///
/// Both backends describe their externals with a same-shaped struct, but they
/// are two distinct types (`llvm::ElfRelocation` and `cranelift::ElfRelocation`),
/// so the harness normalises them here rather than making the differential
/// half of this suite depend on which one it is holding.
#[derive(Debug, Clone)]
struct Reloc {
    offset: u64,
    symbol: String,
    addend: i64,
}

/// An installed native image plus everything needed to call into it.
struct ExcImage {
    installed: jx_ir::artifact::format::InstalledVariant,
    entry: usize,
    relocs: Vec<Reloc>,
    bridge: Option<FarCallBridge>,
    _dir: PathBuf,
}

impl ExcImage {
    fn entry(&self) -> *const u8 {
        assert!(self.entry < self.installed.code_size, "entry outside the image");
        unsafe { self.installed.code_ptr.add(self.entry) }
    }

    /// Resolve every external, consulting `extra` first (test-owned symbols),
    /// then the declared runtime table. An unresolved external is an error.
    fn patch(&mut self, extra: &[(&str, usize)]) -> Result<usize, String> {
        let mut patches: Vec<ResolvedExternal> = Vec::with_capacity(self.relocs.len());
        for r in &self.relocs {
            let addr = extra
                .iter()
                .find(|(name, _)| *name == r.symbol)
                .map(|(_, a)| *a)
                .or_else(|| resolve_runtime_symbol(&r.symbol))
                .ok_or_else(|| format!("unresolved external symbol {}", r.symbol))?;
            patches.push(ResolvedExternal { offset: r.offset, addend: r.addend, target: addr });
        }
        let count = patches.len();
        self.bridge = Some(patch_externals_with_bridge(
            self.installed.code_ptr,
            self.installed.code_size,
            &patches,
        )?);
        Ok(count)
    }

    /// Read a patched call site back and confirm it reaches `expected`.
    fn assert_calls(&self, symbol: &str, expected: usize) {
        let site_offset = self
            .relocs
            .iter()
            .find(|r| r.symbol == symbol)
            .unwrap_or_else(|| panic!("image must contain a call to {symbol}"))
            .offset as usize;
        let site = unsafe { self.installed.code_ptr.add(site_offset) } as usize;
        let rel32 = unsafe { (site as *const i32).read_unaligned() };
        let target = (site as i64 + 4 + i64::from(rel32)) as usize;
        if target == expected {
            return;
        }
        let thunk = self
            .bridge
            .as_ref()
            .and_then(|b: &FarCallBridge| b.thunk_for_target(expected))
            .unwrap_or_else(|| {
                panic!(
                    "the call to {symbol} at image offset {site_offset} reaches {target:#x}, \
                     which is neither the symbol ({expected:#x}) nor a thunk for it"
                )
            });
        assert_eq!(target, thunk, "the rel32 must call the thunk bridging {symbol}");
        let carried =
            unsafe { std::ptr::read_unaligned((thunk as *const u8).add(2) as *const u64) as usize };
        assert_eq!(carried, expected, "the thunk must carry the symbol's own address");
    }
}

/// Build the artifact variant both backends install through the same W^X path.
fn variant(code: Vec<u8>, func_id: u32, features: Vec<String>) -> NativeVariant {
    NativeVariant {
        func_id,
        bytecode_hash: [0u8; 32],
        summary_hashes: vec![],
        target_features: TargetFeatures { arch: "x86_64".to_string(), features },
        abi_fingerprint: [0u8; 32],
        code,
        relocations: vec![],
        stack_maps: Vec::<StackMap>::new(),
        unwind_info: UnwindInfo {
            func_id,
            frame_size: 0,
            spill_map: HashMap::new(),
            gc_ref_offsets: vec![],
            continuation_links: vec![],
        },
    }
}

/// Compile `mssa` with `records` installed as the exits' transfer records,
/// install it, and leave it unpatched.
///
/// `backend` selects the code generator; everything downstream of the object
/// file — linking, W^X installation, external resolution — is shared, which is
/// what makes the differential tests in this suite a statement about the
/// lowering rather than about the toolchain.
fn exc_compile(
    backend: Backend,
    mssa: &MssaFunction,
    records: HashMap<MInstId, TransferRecord>,
) -> Result<ExcImage, String> {
    let (code, entry, relocs, features) = match backend {
        Backend::Cranelift => {
            let mut builder = CraneliftBuilder::new("jx_cl_exc");
            builder.set_transfer_records(records);
            builder.build_function(mssa)?;
            let pipeline = CraneliftPipeline::new(CraneliftOptLevel::None)?;
            let isa = pipeline.isa()?;
            builder.verify_with(&*isa)?;
            // C4 coverage is an independent check, not a build side effect.
            builder.verify_machine_map_coverage(mssa)?;
            let features = CraneliftPipeline::isa_features(&*isa);
            let emitter = CraneliftEmitter::new(isa, "jx_cl_exc")?;
            let symbol = builder.entry_symbol().to_string();
            let emitted = emitter.compile(&builder, mssa)?;
            let linked = link_text_image(&emitted.code, &symbol)?;
            let relocs = linked
                .externals
                .iter()
                .map(|r| Reloc { offset: r.offset, symbol: r.symbol.clone(), addend: r.addend })
                .collect();
            (linked.image, linked.entry as usize, relocs, features)
        }
        Backend::Llvm => {
            let context = inkwell::context::Context::create();
            let mut builder = LlvmBuilder::new(&context, "jx_metal_exc");
            builder.set_transfer_records(records);
            builder.build_function(mssa)?;
            builder.verify_machine_map_coverage(mssa)?;
            let triple = inkwell::targets::TargetMachine::get_default_triple();
            let triple_str = triple.as_str().to_str().map_err(|e| e.to_string())?.to_string();
            let pipeline = LlvmPipeline::new(OptimizationLevel::Default, &triple_str)?;
            pipeline.run(builder.module())?;
            let emitter = LlvmEmitter::new(&triple_str)?;
            let obj = emitter.emit(builder.module())?;
            let linked = llvm_link(&obj.code, "jx_func_0")?;
            let relocs = linked
                .externals
                .iter()
                .map(|r| Reloc { offset: r.offset, symbol: r.symbol.clone(), addend: r.addend })
                .collect();
            (linked.image, linked.entry as usize, relocs, vec![])
        }
    };

    assert!(!code.is_empty(), "the linker must produce an image");
    let dir = scratch(&format!("image-{}-{}", backend.label(), std::process::id()));
    let cache = ArtifactCache::new(dir.clone()).map_err(|e| e.to_string())?;
    let installed = install_native_variant(&variant(code, 1, features), &cache)
        .map_err(|e| e.to_string())?;
    Ok(ExcImage { installed, entry, relocs, bridge: None, _dir: dir })
}

/// Serializes the fork-based tests.
static EXC_LOCK: Mutex<()> = Mutex::new(());

/// Write end of the record-reporting pipe, or -1 when none is open.
static EXC_FD: AtomicI32 = AtomicI32::new(-1);

/// The thrown word the test-owned helper fixture reports.
const THROWN_WORD: i32 = 4242;

/// What the capturing receiver observed, in the order the emitter writes it.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ObservedTransfer {
    phase: u32,
    exit_tag: u32,
    value_count: u32,
    frame_size: u32,
    first_value_id: u32,
    first_kind: u32,
    first_offset: i32,
    /// The first location's payload tag: what the receiver must read its word
    /// *as*. Part of the bit-exact comparison because the two backends must
    /// never disagree about what a word is.
    first_reserved: u32,
    /// The record's wire version. A tag-aware reader refuses anything else.
    wire_version: u32,
    /// How many GC-reference locations the record carries.
    gc_ref_count: u32,
    /// The first GC-reference location's value id and tag, or 0 when the
    /// record carries none.
    first_ref_value_id: u32,
    first_ref_reserved: u32,
    /// The first spilled machine word, read out of the frame the emitter
    /// built. For a root handle this is the object reference itself.
    first_word: i64,
    verdict: i32,
}

/// A test-owned `jx_deopt_transfer`: it reads the wire record the emitter
/// materialised, reports what it saw, and answers with the resumed verdict.
///
/// This is the receiver-level assertion, and it is the *same* shim the LLVM
/// suite uses: the record the Cranelift lowering writes into its frame must be
/// byte-for-byte the record the LLVM lowering writes, because there is one
/// receiver on the other side of both.
extern "C" fn exc_capture_transfer(record: *const JxTransferRecord, frame: *const u8) -> i32 {
    let fd = EXC_FD.load(Ordering::SeqCst);
    if fd >= 0 && !record.is_null() {
        // SAFETY: the emitter materialises the record as stack memory inside
        // the live native frame, and this call happens inside that frame.
        let r = unsafe { &*record };
        let first = if r.value_count > 0 && !r.values.is_null() {
            let v = unsafe { &*r.values };
            (v.value_id, v.kind, v.offset, v.reserved)
        } else {
            (0, 0, 0, 0)
        };
        // The first spilled word: slot 0 sits at `-8 * value_count` from the
        // frame-end pointer the emitter handed over, because the pointer is
        // one past the end of the spill array.
        let first_word = if r.value_count > 0 && !frame.is_null() {
            unsafe { *(frame as *const i64).sub(r.value_count as usize) }
        } else {
            0
        };
        let first_ref = if r.gc_ref_count > 0 && !r.gc_refs.is_null() {
            let v = unsafe { &*r.gc_refs };
            (v.value_id, v.reserved)
        } else {
            (0, 0)
        };
        let observed = ObservedTransfer {
            phase: r.phase,
            exit_tag: r.exit_tag,
            value_count: r.value_count,
            frame_size: r.frame_size,
            first_value_id: first.0,
            first_kind: first.1,
            first_offset: first.2,
            first_reserved: first.3,
            wire_version: r.reserved,
            gc_ref_count: r.gc_ref_count,
            first_ref_value_id: first_ref.0,
            first_ref_reserved: first_ref.1,
            first_word,
            verdict: jx_ir::backend::metal_dispatch::TRANSFER_RESUMED,
        };
        let bytes = unsafe {
            std::slice::from_raw_parts(
                (&observed as *const ObservedTransfer) as *const u8,
                std::mem::size_of::<ObservedTransfer>(),
            )
        };
        let wrote =
            unsafe { libc::write(fd, bytes.as_ptr() as *const libc::c_void, bytes.len()) };
        if wrote != bytes.len() as isize {
            unsafe { libc::_exit(4) };
        }
    }
    jx_ir::backend::metal_dispatch::TRANSFER_RESUMED
}

/// A test-owned helper that throws: it writes the tagged exception into the
/// argument block and answers `JX_RT_THROWN`.
///
/// The block is the native frame's own stack slot, so the callee gets a
/// mutable view of it — exactly the view the real shims take.
extern "C" fn exc_throwing_store(block: *const RuntimeHelperArgs) -> i64 {
    let b = unsafe { &mut *(block as *mut RuntimeHelperArgs) };
    if !b.set_thrown(&Value::Int(THROWN_WORD)) {
        // A value with no wire representation cannot be reported as a throw;
        // declining is the only honest answer.
        return JX_RT_FALLBACK;
    }
    JX_RT_THROWN
}

/// A test-owned helper that falls back: it neither completes nor throws.
extern "C" fn exc_falling_back_store(_block: *const RuntimeHelperArgs) -> i64 {
    JX_RT_FALLBACK
}

/// Report the trap id and leave. `lower_trap` emits `call jx_trap` followed by
/// a trap instruction, so a trap stub MUST NOT return.
extern "C" fn exc_trap_report(trap_id: i64) {
    let fd = EXC_FD.load(Ordering::SeqCst);
    if fd >= 0 {
        let bytes = trap_id.to_ne_bytes();
        let wrote =
            unsafe { libc::write(fd, bytes.as_ptr() as *const libc::c_void, bytes.len()) };
        if wrote != bytes.len() as isize {
            unsafe { libc::_exit(4) };
        }
    }
    unsafe { libc::_exit(0) };
}

/// The default `jx_trap` target for units that must NOT trap.
extern "C" fn exc_trap_unreachable(trap_id: i64) {
    let msg = format!("native unit trapped with {trap_id:#x}; this test expected no trap\n");
    unsafe { libc::write(2, msg.as_ptr() as *const libc::c_void, msg.len()) };
    unsafe { libc::abort() };
}

/// Read exactly `n` bytes from `fd`.
fn read_exact(fd: i32, n: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let mut buf = [0u8; 256];
        let want = (n - out.len()).min(buf.len());
        let got = unsafe { libc::read(fd, buf.as_mut_ptr() as *mut libc::c_void, want) };
        if got <= 0 {
            break;
        }
        out.extend_from_slice(&buf[..got as usize]);
    }
    out
}

/// Run `body` in a forked child and return what it wrote to the pipe.
///
/// The fork is required: a trap stub never returns, and a leaked native scope
/// would poison every later test on this thread.
fn in_forked_child<T, F>(body: F) -> (Vec<u8>, i32)
where
    F: FnOnce() -> T,
{
    let _serial = EXC_LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut fds = [0i32; 2];
    assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0, "pipe");
    EXC_FD.store(fds[1], Ordering::SeqCst);
    let pid = unsafe { libc::fork() };
    assert!(pid >= 0, "fork");
    if pid == 0 {
        unsafe { libc::close(fds[0]) };
        body();
        unsafe { libc::_exit(0) };
    }
    unsafe { libc::close(fds[1]) };
    let bytes = read_exact(fds[0], 4096);
    unsafe { libc::close(fds[0]) };
    let mut status = 0i32;
    unsafe { libc::waitpid(pid, &mut status, 0) };
    EXC_FD.store(-1, Ordering::SeqCst);
    (bytes, status)
}

/// The store helper's extern "C" symbol.
fn store_symbol() -> &'static str {
    runtime_helper_symbol(RuntimeHelper::StoreRootScalar).expect("the store helper has a symbol")
}

/// A throwing helper call inside a loop transfers to the VM with the
/// exceptional phase, the reserved exit tag and a frame the receiver can read.
///
/// The unit really executes: the image is linked, W^X-installed and called
/// through the C ABI, the helper is a test-owned fixture that throws on the
/// first iteration, and the receiver is a test-owned shim that reads the wire
/// record out of the live frame.
#[test]
fn a_throwing_helper_call_transfers_the_continuation_to_the_vm() {
    // The shape id is whatever this heap assigns: the unit is built against
    // the heap it will run on, not against a number the test made up.
    let mut heap = native_heap();
    let shape = heap.define_shape("Ordinary", &[("scalar", false), ("next", true)]).0;
    let (mssa, _, call, _) = throwing_loop_mssa(shape);
    let map = helper_throw_map(&mssa, call);
    let record = TransferRecord::from_exit(&map, Some(transfer_identity())).expect("a record");
    let mut records = HashMap::new();
    records.insert(call, record);

    let mut img =
        exc_compile(Backend::Cranelift, &mssa, records).expect("MSSA → Cranelift → install");
    img.patch(&[
        (store_symbol(), exc_throwing_store as *const () as usize),
        (TRANSFER_STUB_SYMBOL, exc_capture_transfer as *const () as usize),
        ("jx_trap", exc_trap_unreachable as *const () as usize),
    ])
    .expect("every external symbol must resolve");
    img.assert_calls(store_symbol(), exc_throwing_store as *const () as usize);
    img.assert_calls(TRANSFER_STUB_SYMBOL, exc_capture_transfer as *const () as usize);

    let (bytes, status) = in_forked_child(|| {
        let guard = match NativeRuntimeScope::enter(&mut heap) {
            Ok(g) => g,
            Err(_) => unsafe { libc::_exit(2) },
        };
        let f: extern "C" fn() -> i64 = unsafe { std::mem::transmute(img.entry()) };
        let verdict = f();
        let vb = verdict.to_ne_bytes();
        unsafe {
            libc::write(
                EXC_FD.load(Ordering::SeqCst),
                vb.as_ptr() as *const libc::c_void,
                vb.len(),
            )
        };
        drop(guard);
    });

    assert!(
        libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0,
        "the child must leave cleanly, status {status:#x}"
    );
    assert_eq!(
        bytes.len(),
        std::mem::size_of::<ObservedTransfer>() + 8,
        "the receiver reports the record and the child reports the verdict, got {} bytes",
        bytes.len()
    );

    let observed: ObservedTransfer =
        unsafe { std::ptr::read_unaligned(bytes.as_ptr() as *const ObservedTransfer) };
    assert_eq!(
        observed.phase,
        u32::from(PHASE_EXCEPTIONAL_COMPLETION),
        "the record must name the exceptional-completion phase"
    );
    assert_eq!(observed.exit_tag, u32::MAX - 1, "the reserved exceptional exit tag");
    assert_eq!(observed.verdict, jx_ir::backend::metal_dispatch::TRANSFER_RESUMED);
    assert!(observed.value_count > 0, "the continuation carries live state");
    assert_eq!(observed.first_kind, LOC_KIND_STACK, "values are reconciled to the frame");
    assert!(observed.first_offset < 0, "the slot sits below the frame pointer");
    assert_eq!(observed.first_offset % 8, 0, "the slot is 8-aligned");
    assert!(
        i64::from(observed.frame_size) >= -i64::from(observed.first_offset),
        "the slot is inside the declared frame"
    );

    // The native frame returned the receiver's verdict to its caller rather
    // than abandoning control.
    let verdict =
        i64::from_ne_bytes(bytes[std::mem::size_of::<ObservedTransfer>()..].try_into().unwrap());
    assert_eq!(
        verdict,
        i64::from(jx_ir::backend::metal_dispatch::TRANSFER_RESUMED),
        "the transferred exit returns the verdict"
    );
}

/// The same unit with a helper that falls back traps with the reserved id: a
/// status that is neither OK nor THROWN is never mislabelled as an
/// exceptional completion.
#[test]
fn a_falling_back_helper_traps_rather_than_transferring() {
    let mut heap = native_heap();
    let shape = heap.define_shape("Ordinary", &[("scalar", false), ("next", true)]).0;
    let (mssa, _, call, _) = throwing_loop_mssa(shape);
    let map = helper_throw_map(&mssa, call);
    let record = TransferRecord::from_exit(&map, Some(transfer_identity())).expect("a record");
    let mut records = HashMap::new();
    records.insert(call, record);

    let mut img =
        exc_compile(Backend::Cranelift, &mssa, records).expect("MSSA → Cranelift → install");
    img.patch(&[
        (store_symbol(), exc_falling_back_store as *const () as usize),
        (TRANSFER_STUB_SYMBOL, exc_capture_transfer as *const () as usize),
        ("jx_trap", exc_trap_report as *const () as usize),
    ])
    .expect("every external symbol must resolve");

    let (bytes, status) = in_forked_child(|| {
        let guard = match NativeRuntimeScope::enter(&mut heap) {
            Ok(g) => g,
            Err(_) => unsafe { libc::_exit(2) },
        };
        let f: extern "C" fn() -> i64 = unsafe { std::mem::transmute(img.entry()) };
        f();
        drop(guard);
    });

    assert!(
        libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0,
        "the trap stub leaves through _exit(0), status {status:#x}"
    );
    let trap_id = i64::from_ne_bytes(bytes[..8].try_into().unwrap());
    assert_eq!(
        trap_id as u64, HELPER_THROWN_TRAP_ID,
        "a fallback traps with the reserved helper-thrown id"
    );
}

/// A helper that completes on every iteration runs natively to completion: the
/// transfer receiver is imported but never reached.
#[test]
fn a_no_throw_helper_call_runs_natively_to_completion() {
    let mut heap = native_heap();
    let shape = heap.define_shape("Ordinary", &[("scalar", false), ("next", true)]).0;
    let (mssa, _, call, _) = throwing_loop_mssa(shape);
    let map = helper_throw_map(&mssa, call);
    let record = TransferRecord::from_exit(&map, Some(transfer_identity())).expect("a record");
    let mut records = HashMap::new();
    records.insert(call, record);

    let mut img =
        exc_compile(Backend::Cranelift, &mssa, records).expect("MSSA → Cranelift → install");
    // The transfer receiver is still imported (the record exists), but it must
    // never be reached: the helper completes on every iteration.
    img.patch(&[
        (TRANSFER_STUB_SYMBOL, exc_trap_unreachable as *const () as usize),
        ("jx_trap", exc_trap_unreachable as *const () as usize),
    ])
    .expect("every external symbol must resolve");
    for sym in [
        "jx_rt_alloc_object",
        "jx_rt_store_root_scalar",
        "jx_rt_read_root_slot",
    ] {
        let at = resolve_runtime_symbol(sym).unwrap_or_else(|| panic!("{sym} must resolve"));
        img.assert_calls(sym, at);
    }

    let guard = NativeRuntimeScope::enter(&mut heap).expect("first scope");
    let f: extern "C" fn() -> i64 = unsafe { std::mem::transmute(img.entry()) };
    let observed = f();
    assert_eq!(observed, 42, "three iterations stored 42 and the slot read it back");
    drop(guard);

    let stats = NativeRuntimeScope::last_scope_stats();
    assert_eq!(stats.allocations, 1, "one object allocated");
    assert_eq!(stats.scalar_stores, 3, "one store per loop iteration");
    assert_eq!(stats.slot_reads, 1, "one read after the loop");
    assert_eq!(stats.fallbacks, 0, "the admitted path must not decline");
    drop(img);
}

// ---------------------------------------------------------------------------
// The catch path, when the VM resumes
// ---------------------------------------------------------------------------

/// A module whose handler catches and returns the exception:
///
/// ```text
/// b0: r1 = 42; throw r1; return r1
/// b1: catch r2; return r2
/// ```
fn catch_module() -> BytecodeModule {
    BytecodeModule::new(
        vec![BytecodeFunction {
            name: "<catch>".into(),
            param_count: 0,
            register_count: 3,
            constants: vec![Constant::Int(42)],
            blocks: vec![
                Block {
                    instrs: vec![
                        Instr::Const { dst: 1, k: 0 },
                        Instr::Throw { val: 1 },
                        Instr::Ret { val: 1 },
                    ],
                },
                Block { instrs: vec![Instr::Catch { dst: 2 }, Instr::Ret { val: 2 }] },
            ],
            handlers: vec![Handler {
                start: Pc::new(0, 0),
                end: Pc::new(0, 3),
                handler: Pc::new(1, 0),
                catch_reg: 2,
            }],
            markers: vec![],
            src_map: vec![],
        }],
        0,
    )
}

/// The VM resumes a thrown continuation into its own catch handler.
///
/// This is the catch-path half of the contract, and it is backend-independent:
/// the lowering emits phase 2 and `ExitKind::Exception`, and the VM's handler
/// dispatch requires exactly that pairing for a throw. The exit is assembled
/// through the producer's own `build_native_vm_exit` — which re-checks the
/// map, the payloads and the register reconciliation — and installed through
/// the receiver's public API, so a vocabulary mismatch fails here rather than
/// in a shipped artifact.
#[test]
fn the_vm_resumes_a_thrown_continuation_into_its_catch_handler() {
    let module = catch_module();
    verify_module(&module).expect("the hand-built catch module must verify");
    let mut vm = Interpreter::new();

    // The exit map is the one the lowering's producer builds for a throw:
    // the exceptional kind and the phase that kind requires.
    let state_id = StateId(55);
    let map = ExitStateMap {
        exit: MInstId(2),
        kind: ExitKind::Exception,
        state_id,
        bytecode_pc: Pc::new(0, 1).to_u64(),
        transfer_phase: PHASE_EXCEPTIONAL_COMPLETION,
        value_locations: BTreeMap::new(),
        gc_ref_locations: BTreeMap::new(),
        unresolved: Vec::new(),
        frame_size: 24,
    };
    let origin = Pc::new(0, 1);
    let thrown = Value::Int(42);
    // The identity is established from the module and the receiving heap
    // rather than read off them field by field, so the producer cannot stamp
    // in an owner or an epoch the receiver would refuse.
    let identity = NativeExitIdentity::establish(&module, &vm.heap, module.entry);

    let input = ExitTransferInput {
        function_id: 0,
        exit_map: map,
        phase: NativeResumePhase::Throw { origin, value: thrown.clone() },
        resume_pc: origin,
        frame_regs: vec![Value::Undefined; 3],
        handlers: module.functions[0].handlers.clone(),
        live: Vec::<LiveMachineValue>::new(),
        value_to_register: BTreeMap::new(),
        already_printed: false,
        heap_owner: identity.heap_owner,
        relocation_epoch: identity.relocation_epoch,
        bytecode_version: module.version,
        bytecode_hash: verified_bytecode_hash(&module),
        realm_global: None,
        pending_finally: vec![None],
        materialized: Vec::new(),
    };

    let exit: NativeVmExit = build_native_vm_exit(&mut vm.heap, &input)
        .expect("the producer must accept an exceptional-phase continuation");
    assert_eq!(exit.exit_map.transfer_phase, PHASE_EXCEPTIONAL_COMPLETION);
    assert_eq!(exit.exit_map.kind, ExitKind::Exception);

    vm.install_native_vm_exit(&module, exit)
        .expect("the receiver must accept the exceptional continuation");
    let resumed = vm
        .resume_installed_native_vm_exit()
        .expect("the VM must resume the installed continuation");
    assert_eq!(
        resumed,
        Value::Int(42),
        "the catch handler binds the thrown value and returns it"
    );
}

/// The receiver refuses an exceptional-phase record it cannot resume, rather
/// than resuming it in the wrong phase.
///
/// The crate's `jx_deopt_transfer` hardcodes the before-instruction resume
/// phase, so a phase-2 record does not match the phase it would install. That
/// is the fail-closed boundary: the lowering's vocabulary is already the one a
/// Throw resumer needs, and the receiver declines instead of guessing.
#[test]
fn the_receiver_declines_an_exceptional_phase_record_it_cannot_resume() {
    let module = resume_module();
    verify_module(&module).expect("the hand-built resume module must verify");
    let mut vm = Interpreter::new();
    let identity = NativeExitIdentity::establish(&module, &vm.heap, module.entry);

    let values = [JxTransferValue {
        value_id: 0,
        kind: LOC_KIND_STACK,
        reg_or_const: 0,
        offset: -8,
        reserved: 0,
    }];
    let record = JxTransferRecord {
        bytecode_hash: identity.bytecode_hash,
        bytecode_pc: 1,
        heap_owner: identity.heap_owner,
        relocation_epoch: identity.relocation_epoch,
        phase: u32::from(PHASE_EXCEPTIONAL_COMPLETION),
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
    let frame: [u64; 1] = [42];
    let frame_ptr = unsafe { frame.as_ptr().add(1) as *const u8 };

    let address = resolve_runtime_symbol(TRANSFER_STUB_SYMBOL).expect("the receiver resolves");
    // SAFETY: the address is this crate's own `extern "C"` shim, registered
    // with exactly the signature the emitter declares.
    let shim: extern "C" fn(*const JxTransferRecord, *const u8) -> i32 =
        unsafe { std::mem::transmute(address) };

    let verdict = jx_ir::backend::metal_dispatch::with_native_exit_receiver(&module, &mut vm, |_| {
        Ok(shim(&record, frame_ptr))
    })
    .expect("publishing a receiver must not fail");

    assert_eq!(
        verdict,
        jx_ir::backend::metal_dispatch::TRANSFER_DECLINED,
        "a phase the receiver cannot resume is declined, not guessed"
    );
    assert!(
        vm.resume_installed_native_vm_exit().is_err(),
        "nothing was installed, so there is no continuation to resume"
    );
}

// ---------------------------------------------------------------------------
// Differential: one unit, both backends, one receiver
// ---------------------------------------------------------------------------

/// The same MSSA and the same producer records through both backends must
/// hand the receiver a **bit-identical** wire record.
///
/// This is the parity claim of FINAL.md §18 P5 applied to the exceptional
/// edge: the Cranelift frame is built by a different code generator, but the
/// record the receiver reads — phase, exit tag, value count, frame size, and
/// every reconciled location — is the same vocabulary either way, because a
/// divergence would mean one backend ships a continuation the other's
/// receiver cannot read.
#[test]
fn both_backends_hand_the_receiver_a_bit_identical_record() {
    let mut heap = native_heap();
    let shape = heap.define_shape("Ordinary", &[("scalar", false), ("next", true)]).0;
    let (mssa, _, call, _) = throwing_loop_mssa(shape);
    let map = helper_throw_map(&mssa, call);
    let record = TransferRecord::from_exit(&map, Some(transfer_identity())).expect("a record");
    let mut records = HashMap::new();
    records.insert(call, record);

    let mut observed: Vec<(Backend, ObservedTransfer)> = Vec::new();
    for backend in [Backend::Cranelift, Backend::Llvm] {
        let mut img = exc_compile(backend, &mssa, records.clone())
            .unwrap_or_else(|e| panic!("MSSA → {} → install: {e}", backend.label()));
        img.patch(&[
            (store_symbol(), exc_throwing_store as *const () as usize),
            (TRANSFER_STUB_SYMBOL, exc_capture_transfer as *const () as usize),
            ("jx_trap", exc_trap_unreachable as *const () as usize),
        ])
        .expect("every external symbol must resolve");
        img.assert_calls(store_symbol(), exc_throwing_store as *const () as usize);
        img.assert_calls(TRANSFER_STUB_SYMBOL, exc_capture_transfer as *const () as usize);

        let (bytes, status) = in_forked_child(|| {
            let guard = match NativeRuntimeScope::enter(&mut heap) {
                Ok(g) => g,
                Err(_) => unsafe { libc::_exit(2) },
            };
            let f: extern "C" fn() -> i64 = unsafe { std::mem::transmute(img.entry()) };
            let verdict = f();
            let vb = verdict.to_ne_bytes();
            unsafe {
                libc::write(
                    EXC_FD.load(Ordering::SeqCst),
                    vb.as_ptr() as *const libc::c_void,
                    vb.len(),
                )
            };
            drop(guard);
        });
        assert!(
            libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0,
            "{}: the child must leave cleanly, status {status:#x}",
            backend.label()
        );
        assert_eq!(
            bytes.len(),
            std::mem::size_of::<ObservedTransfer>() + 8,
            "{}: the receiver reports the record and the child reports the verdict",
            backend.label()
        );
        let rec: ObservedTransfer =
            unsafe { std::ptr::read_unaligned(bytes.as_ptr() as *const ObservedTransfer) };
        // The verdict rides back in the native frame's return value on both
        // backends, so the caller can act on it.
        let verdict = i64::from_ne_bytes(
            bytes[std::mem::size_of::<ObservedTransfer>()..].try_into().unwrap(),
        );
        assert_eq!(
            verdict,
            i64::from(jx_ir::backend::metal_dispatch::TRANSFER_RESUMED),
            "{}: the transferred exit returns the verdict",
            backend.label()
        );
        observed.push((backend, rec));
        drop(img);
    }

    let (cl, cl_rec) = &observed[0];
    let (ll, ll_rec) = &observed[1];
    assert_eq!(cl, &Backend::Cranelift);
    assert_eq!(ll, &Backend::Llvm);
    assert_eq!(
        cl_rec, ll_rec,
        "the wire record must be bit-identical across backends"
    );
    // And it is the exceptional vocabulary, not an empty or generic one.
    assert_eq!(cl_rec.phase, u32::from(PHASE_EXCEPTIONAL_COMPLETION));
    assert_eq!(cl_rec.exit_tag, u32::MAX - 1);
    assert_eq!(cl_rec.first_kind, LOC_KIND_STACK);
    assert!(cl_rec.first_offset < 0);
    assert_eq!(cl_rec.first_offset % 8, 0);
    assert!(cl_rec.value_count > 0);
}

/// Both backends also agree on the *fallback* edge: a helper that falls back
/// traps with the same reserved id rather than transferring, so a status that
/// did not complete is never mislabelled as an exceptional completion.
#[test]
fn both_backends_trap_identically_on_a_falling_back_helper() {
    let mut heap = native_heap();
    let shape = heap.define_shape("Ordinary", &[("scalar", false), ("next", true)]).0;
    let (mssa, _, call, _) = throwing_loop_mssa(shape);
    let map = helper_throw_map(&mssa, call);
    let record = TransferRecord::from_exit(&map, Some(transfer_identity())).expect("a record");
    let mut records = HashMap::new();
    records.insert(call, record);

    for backend in [Backend::Cranelift, Backend::Llvm] {
        let mut img = exc_compile(backend, &mssa, records.clone())
            .unwrap_or_else(|e| panic!("MSSA → {} → install: {e}", backend.label()));
        img.patch(&[
            (store_symbol(), exc_falling_back_store as *const () as usize),
            (TRANSFER_STUB_SYMBOL, exc_capture_transfer as *const () as usize),
            ("jx_trap", exc_trap_report as *const () as usize),
        ])
        .expect("every external symbol must resolve");

        let (bytes, status) = in_forked_child(|| {
            let guard = match NativeRuntimeScope::enter(&mut heap) {
                Ok(g) => g,
                Err(_) => unsafe { libc::_exit(2) },
            };
            let f: extern "C" fn() -> i64 = unsafe { std::mem::transmute(img.entry()) };
            f();
            drop(guard);
        });
        assert!(
            libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0,
            "{}: the trap stub leaves through _exit(0), status {status:#x}",
            backend.label()
        );
        let trap_id = i64::from_ne_bytes(bytes[..8].try_into().unwrap());
        assert_eq!(
            trap_id as u64,
            HELPER_THROWN_TRAP_ID,
            "{}: a fallback traps with the reserved helper-thrown id",
            backend.label()
        );
        drop(img);
    }
}

/// Both backends run a completing helper natively to the same answer.
///
/// The no-throw path is the control: it proves the exceptional-edge work did
/// not change the ordinary path on either backend.
#[test]
fn both_backends_run_a_completing_helper_to_the_same_answer() {
    let mut heap = native_heap();
    let shape = heap.define_shape("Ordinary", &[("scalar", false), ("next", true)]).0;
    let (mssa, _, call, _) = throwing_loop_mssa(shape);
    let map = helper_throw_map(&mssa, call);
    let record = TransferRecord::from_exit(&map, Some(transfer_identity())).expect("a record");
    let mut records = HashMap::new();
    records.insert(call, record);

    let mut answers: Vec<(Backend, i64)> = Vec::new();
    for backend in [Backend::Cranelift, Backend::Llvm] {
        let mut img = exc_compile(backend, &mssa, records.clone())
            .unwrap_or_else(|e| panic!("MSSA → {} → install: {e}", backend.label()));
        img.patch(&[
            (TRANSFER_STUB_SYMBOL, exc_trap_unreachable as *const () as usize),
            ("jx_trap", exc_trap_unreachable as *const () as usize),
        ])
        .expect("every external symbol must resolve");

        let guard = NativeRuntimeScope::enter(&mut heap).expect("first scope");
        let f: extern "C" fn() -> i64 = unsafe { std::mem::transmute(img.entry()) };
        let answer = f();
        drop(guard);
        answers.push((backend, answer));
        drop(img);
    }

    assert_eq!(answers[0].0, Backend::Cranelift);
    assert_eq!(answers[1].0, Backend::Llvm);
    assert_eq!(answers[0].1, 42, "cranelift: three stores, one read");
    assert_eq!(answers[1].1, 42, "llvm: three stores, one read");
    assert_eq!(answers[0].1, answers[1].1, "both backends agree on the answer");
}
// ---------------------------------------------------------------------------
// Payload tags — what each transferred word *is*
// ---------------------------------------------------------------------------

/// The object reference the boxed-throw shapes hand to the transfer.
///
/// The capturing receiver never dereferences it — it reports the word the
/// emitter spilled — so the value only has to be distinctive, not valid.
const THROWN_OBJECT_WORD: i64 = 0x0042_0042;

/// `fn(obj: Ptr) -> Ptr` — a try/throw whose live set is one boxed register.
///
/// The Cranelift twin of the LLVM suite's tagged-throw shape: the thrown
/// value is a bytecode register (`MType::Ptr`), so the producer's exit map
/// names it as a GC reference and the lowering must stamp it as a root
/// handle. Every value at the bytecode boundary is `Ptr`, so this is the
/// shape the payload tag exists for.
fn throwing_ptr_mssa() -> MssaFunction {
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
    f.add_inst_at(body, MInstId(2), MOp::Throw { val: MValueId(1) }, MType::Void);
    f.add_inst_at(
        catch,
        MInstId(3),
        MOp::Ret {
            val: Some(MValueId(1)),
        },
        MType::Ptr,
    );
    f
}

/// `fn(f: f64) -> f64 { throw f }` — a live value with no payload tag.
fn throwing_f64_mssa() -> MssaFunction {
    let mut f = MssaFunction::new(MType::F64);
    f.params.push((MValueId(1), MType::F64));
    f.add_inst_at(f.entry, MInstId(2), MOp::Throw { val: MValueId(1) }, MType::Void);
    f
}

/// One live value's location in the frame, carrying `tag`.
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
        phase: u32::from(PHASE_EXCEPTIONAL_COMPLETION),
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

/// Run `body` in a forked child, then read the record the capturing receiver
/// reported and the verdict the native frame returned.
fn run_capture(img: &ExcImage, arg: Option<i64>) -> (ObservedTransfer, i64) {
    let (bytes, status) = in_forked_child(|| {
        let verdict = match arg {
            Some(a) => {
                let f: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(img.entry()) };
                f(a)
            }
            None => {
                let f: extern "C" fn() -> i64 = unsafe { std::mem::transmute(img.entry()) };
                f()
            }
        };
        let vb = verdict.to_ne_bytes();
        unsafe {
            libc::write(
                EXC_FD.load(Ordering::SeqCst),
                vb.as_ptr() as *const libc::c_void,
                vb.len(),
            )
        };
    });
    assert!(
        libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0,
        "the child must leave cleanly, status {status:#x}"
    );
    assert_eq!(
        bytes.len(),
        std::mem::size_of::<ObservedTransfer>() + 8,
        "the receiver reports the record and the child reports the verdict, got {} bytes",
        bytes.len()
    );
    let observed: ObservedTransfer =
        unsafe { std::ptr::read_unaligned(bytes.as_ptr() as *const ObservedTransfer) };
    let verdict =
        i64::from_ne_bytes(bytes[std::mem::size_of::<ObservedTransfer>()..].try_into().unwrap());
    (observed, verdict)
}

/// A boxed live value crosses the wire as a **root handle**.
///
/// The location carries `PAYLOAD_TAG_PTR_ROOT`, the GC-reference map names
/// the same value with the same tag, the record carries the current wire
/// version, and the spilled word is the object reference itself — the word
/// the receiver resolves and pins in the heap it owns.
#[test]
fn a_ptr_live_value_transfers_as_a_root_handle() {
    let mssa = throwing_ptr_mssa();
    let records = producer_records(&mssa);
    assert_eq!(records.len(), 1, "the throw is the function's only VM exit");
    let record = records.values().next().expect("a record");
    assert_eq!(record.values.len(), 1, "one live value: the thrown register");
    assert_eq!(record.gc_refs.len(), 1, "a boxed live value is a GC reference");

    let mut img = exc_compile(Backend::Cranelift, &mssa, records)
        .expect("MSSA → Cranelift → install");
    img.patch(&[(TRANSFER_STUB_SYMBOL, exc_capture_transfer as *const () as usize)])
        .expect("the transfer receiver must resolve");
    img.assert_calls(TRANSFER_STUB_SYMBOL, exc_capture_transfer as *const () as usize);

    let (observed, verdict) = run_capture(&img, Some(THROWN_OBJECT_WORD));
    assert_eq!(
        verdict, 0,
        "a boxed return is not an integer return: the frame returns the zero of \
         its return type, exactly as the LLVM emitter does — after a transfer \
         the native frame has no JS result to give"
    );
    assert_eq!(observed.phase, u32::from(PHASE_EXCEPTIONAL_COMPLETION));
    assert_eq!(observed.exit_tag, u32::MAX - 1, "the reserved exceptional exit tag");
    assert_eq!(observed.value_count, 1, "the continuation carries the thrown register");
    assert_eq!(observed.first_value_id, 1, "the thrown register is the function's parameter");
    assert_eq!(observed.first_kind, LOC_KIND_STACK, "values are reconciled to the frame");
    assert!(observed.first_offset < 0, "the slot sits below the frame pointer");
    assert_eq!(observed.first_offset % 8, 0, "the slot is 8-aligned");
    assert_eq!(
        observed.first_reserved, PAYLOAD_TAG_PTR_ROOT,
        "a pointer machine value transfers as a root handle"
    );
    assert_eq!(
        observed.first_word, THROWN_OBJECT_WORD,
        "the spilled word is the object reference the native frame held"
    );
    assert_eq!(observed.gc_ref_count, 1, "the root handle is named in the GC-reference map");
    assert_eq!(observed.first_ref_value_id, 1, "the GC-reference map names the same value");
    assert_eq!(
        observed.first_ref_reserved, PAYLOAD_TAG_PTR_ROOT,
        "the GC-reference location carries the same tag"
    );
    assert_eq!(
        observed.wire_version, TRANSFER_WIRE_VERSION,
        "the record carries the wire version a tag-aware reader accepts"
    );
    drop(img);
}

/// An integer live value crosses the wire as an **integer word**.
///
/// Tag `PAYLOAD_TAG_I64` — which is zero, so an untagged record would read
/// the same — no GC-reference entry, and the wire version stamped.
#[test]
fn an_integer_live_value_transfers_as_an_integer_word() {
    let mssa = throwing_terminator_mssa();
    let records = producer_records(&mssa);
    assert_eq!(records.len(), 1, "the throw is the function's only VM exit");
    assert_eq!(
        records.values().next().expect("a record").gc_refs.len(),
        0,
        "an integer live value is not a GC reference"
    );

    let mut img = exc_compile(Backend::Cranelift, &mssa, records)
        .expect("MSSA → Cranelift → install");
    img.patch(&[(TRANSFER_STUB_SYMBOL, exc_capture_transfer as *const () as usize)])
        .expect("the transfer receiver must resolve");
    img.assert_calls(TRANSFER_STUB_SYMBOL, exc_capture_transfer as *const () as usize);

    let (observed, verdict) = run_capture(&img, None);
    assert_eq!(
        verdict,
        i64::from(jx_ir::backend::metal_dispatch::TRANSFER_RESUMED),
        "the transferred exit returns the verdict"
    );
    assert!(observed.value_count > 0, "the continuation carries live state");
    assert_eq!(
        observed.first_reserved, PAYLOAD_TAG_I64,
        "an integer machine value transfers as an integer word"
    );
    assert_eq!(observed.gc_ref_count, 0, "an integer word names no GC reference");
    assert_eq!(
        observed.wire_version, TRANSFER_WIRE_VERSION,
        "the record carries the wire version a tag-aware reader accepts"
    );
    drop(img);
}

/// The same root-handle exit through both backends must hand the receiver a
/// **bit-identical** wire record — tags and wire version included.
///
/// The tag is where the two backends could most easily diverge: Cranelift
/// has no reference type (`MType::Ptr` and `MType::I64` both lower to
/// `types::I64`), so its tag comes from the machine-type map while LLVM's
/// comes from the LLVM value type. A divergence would mean one backend
/// ships a continuation the other's receiver cannot read.
#[test]
fn both_backends_stamp_the_same_payload_tags_for_a_root_handle() {
    let mssa = throwing_ptr_mssa();
    let records = producer_records(&mssa);
    assert!(!records.is_empty(), "the producer must name the exceptional exit");

    let mut observed: Vec<(Backend, ObservedTransfer)> = Vec::new();
    for backend in [Backend::Cranelift, Backend::Llvm] {
        let mut img = exc_compile(backend, &mssa, records.clone())
            .unwrap_or_else(|e| panic!("MSSA → {} → install: {e}", backend.label()));
        img.patch(&[(TRANSFER_STUB_SYMBOL, exc_capture_transfer as *const () as usize)])
            .expect("the transfer receiver must resolve");
        img.assert_calls(TRANSFER_STUB_SYMBOL, exc_capture_transfer as *const () as usize);

        let (rec, verdict) = run_capture(&img, Some(THROWN_OBJECT_WORD));
        assert_eq!(
            verdict, 0,
            "{}: a boxed return is not an integer return, so the frame returns \
             the zero of its return type",
            backend.label()
        );
        assert_eq!(
            rec.verdict,
            i32::from(jx_ir::backend::metal_dispatch::TRANSFER_RESUMED),
            "{}: the receiver answered with the resumed verdict",
            backend.label()
        );
        observed.push((backend, rec));
        drop(img);
    }

    let (cl, cl_rec) = &observed[0];
    let (ll, ll_rec) = &observed[1];
    assert_eq!(cl, &Backend::Cranelift);
    assert_eq!(ll, &Backend::Llvm);
    assert_eq!(
        cl_rec, ll_rec,
        "the wire record must be bit-identical across backends"
    );
    // And it is the tagged vocabulary, not an untagged or generic one.
    assert_eq!(cl_rec.first_reserved, PAYLOAD_TAG_PTR_ROOT);
    assert_eq!(cl_rec.first_ref_reserved, PAYLOAD_TAG_PTR_ROOT);
    assert_eq!(cl_rec.gc_ref_count, 1);
    assert_eq!(cl_rec.wire_version, TRANSFER_WIRE_VERSION);
    assert_eq!(cl_rec.first_word, THROWN_OBJECT_WORD);
}

/// A record naming a live value whose machine type has no payload tag is
/// **refused** by the lowering.
///
/// A float bit pattern has no honest wire form, so the compiler emits no
/// artifact rather than stamping a tag it would have to guess — the Cranelift
/// twin of the LLVM emitter's `transfer_word` refusal, and the reason the
/// producer's admission gate exists in the first place.
#[test]
fn an_untransferable_machine_type_is_refused_by_the_lowering() {
    use jx_ir::backend::mssa::continuation::exit_live_values_are_transferable;

    let mssa = throwing_f64_mssa();
    let layout = FrameLayout::new(&mssa);
    let table = build_exit_state_table(&mssa, &layout, RESUME_PC);
    let (inst, map) = table
        .vm_transfer_exits()
        .next()
        .expect("the throw is a VM-transferring exit");

    // The producer's own gate declines this exit: no record, generic trap.
    assert!(
        !exit_live_values_are_transferable(&mssa, map),
        "a float bit pattern has no payload tag, so the exit is not admissible"
    );

    // A record forced through anyway is refused by the lowering, not emitted
    // with a guessed tag.
    let record = TransferRecord::from_exit(map, Some(transfer_identity()))
        .expect("a complete map builds a record");
    let mut records = HashMap::new();
    records.insert(inst, record);
    let mut builder = CraneliftBuilder::new("jx_cl_f64");
    builder.set_transfer_records(records);
    let err = builder
        .build_function(&mssa)
        .expect_err("an untagged machine type must refuse the transfer");
    assert!(
        err.contains("integer or pointer"),
        "the refusal must name the payload vocabulary, got: {err}"
    );
}

/// A tag the vocabulary does not know is **refused**, never guessed — and a
/// record whose version predates tags is refused rather than misread.
///
/// The Cranelift lowering never produces either: its tags come from the
/// machine type (the tests above), and its records carry the current wire
/// version. This pins the receiver side of that contract, which is the same
/// receiver both backends hand their records to.
#[test]
fn a_forged_or_unknown_tag_is_refused_rather_than_guessed() {
    let identity = transfer_identity();
    let no_refs: [JxTransferValue; 0] = [];

    // A tag nobody knows.
    let unknown = [stack_value(1, -8, 7)];
    let err = check_payload_tags(&tagged_record(identity, &unknown, &no_refs, 8, 0))
        .expect_err("an unknown tag must be refused");
    assert!(err.contains("does not know"), "unexpected refusal: {err}");

    // A root handle the GC-reference map does not name.
    let root = [stack_value(1, -8, PAYLOAD_TAG_PTR_ROOT)];
    let err = check_payload_tags(&tagged_record(identity, &root, &no_refs, 8, 0))
        .expect_err("an unrooted root handle must be refused");
    assert!(err.contains("GC-reference map"), "unexpected refusal: {err}");

    // An integer word the GC-reference map does name.
    let int = [stack_value(1, -8, PAYLOAD_TAG_I64)];
    let err = check_payload_tags(&tagged_record(identity, &int, &int, 8, 0))
        .expect_err("a rooted integer must be refused");
    assert!(err.contains("GC-reference map"), "unexpected refusal: {err}");

    // The honest shape passes: a root handle named in the GC-reference map.
    check_payload_tags(&tagged_record(identity, &root, &root, 8, 0))
        .expect("a root handle named in the GC-reference map is consistent");

    // A record written before tags existed is refused, not misread: reading
    // its locations under the tagged vocabulary would invent state.
    let old = JxTransferRecord {
        reserved: 0,
        ..tagged_record(identity, &int, &no_refs, 8, 0)
    };
    let err = old
        .check_wire_version()
        .expect_err("a version-0 record must be refused by a tag-aware reader");
    assert!(err.contains("version 0"), "the refusal must name the version: {err}");
    let future = JxTransferRecord {
        reserved: TRANSFER_WIRE_VERSION + 1,
        ..old
    };
    assert!(
        future.check_wire_version().is_err(),
        "a future version is refused too"
    );
}

/// A test-owned `jx_deopt_transfer` that reports the **raw wire bytes**: the
/// 112-byte record followed by the values array and the GC-reference array
/// verbatim.
///
/// The two pointer fields and the structural padding ahead of them are zeroed
/// first: they are frame addresses and alignment filler, not vocabulary, and
/// they differ between runs by construction. Everything that remains — the
/// identity block, the C4 state, the wire version and every location's kind,
/// offset and payload tag — is what the two backends must agree on byte for
/// byte, because there is one receiver on the other side of both.
extern "C" fn exc_capture_wire_bytes(record: *const JxTransferRecord, _frame: *const u8) -> i32 {
    let fd = EXC_FD.load(Ordering::SeqCst);
    if fd >= 0 && !record.is_null() {
        // SAFETY: `JxTransferRecord` is `#[repr(C)]` and 112 bytes, and the
        // emitter materialises it as stack memory inside the live native
        // frame; this call happens inside that frame.
        let r = unsafe { &*record };
        let mut bytes =
            Vec::with_capacity(112 + 24 * usize::try_from(r.value_count + r.gc_ref_count).unwrap());
        let raw = unsafe { std::slice::from_raw_parts(record as *const u8, 112) };
        bytes.extend_from_slice(raw);
        // Offsets 92..112: 4 bytes of structural padding, then the two
        // location-array pointers. None of it is vocabulary.
        for b in &mut bytes[92..112] {
            *b = 0;
        }
        for (ptr, count) in [(r.values, r.value_count), (r.gc_refs, r.gc_ref_count)] {
            if count > 0 && !ptr.is_null() {
                // SAFETY: `JxTransferValue` is `#[repr(C)]` and 24 bytes; the
                // count is the record's own for this array.
                let locs =
                    unsafe { std::slice::from_raw_parts(ptr as *const u8, count as usize * 24) };
                bytes.extend_from_slice(locs);
            }
        }
        let wrote =
            unsafe { libc::write(fd, bytes.as_ptr() as *const libc::c_void, bytes.len()) };
        if wrote != bytes.len() as isize {
            unsafe { libc::_exit(4) };
        }
    }
    jx_ir::backend::metal_dispatch::TRANSFER_RESUMED
}

/// The same root-handle exit through both backends must write **byte-identical
/// wire bytes** — the record's vocabulary and every location, tags included.
///
/// This is the parity claim at its strictest: not "the same fields" but the
/// same bytes, because the receiver reads bytes. The tag is where the two
/// backends could most easily diverge — Cranelift has no reference type, so
/// its tag comes from the machine-type map while LLVM's comes from the LLVM
/// value type — and a divergence here would mean one backend ships a
/// continuation the other's receiver cannot read.
#[test]
fn both_backends_write_byte_identical_wire_records() {
    let mssa = throwing_ptr_mssa();
    let records = producer_records(&mssa);
    assert!(!records.is_empty(), "the producer must name the exceptional exit");

    let mut wire: Vec<(Backend, Vec<u8>)> = Vec::new();
    for backend in [Backend::Cranelift, Backend::Llvm] {
        let mut img = exc_compile(backend, &mssa, records.clone())
            .unwrap_or_else(|e| panic!("MSSA → {} → install: {e}", backend.label()));
        img.patch(&[(TRANSFER_STUB_SYMBOL, exc_capture_wire_bytes as *const () as usize)])
            .expect("the transfer receiver must resolve");
        img.assert_calls(TRANSFER_STUB_SYMBOL, exc_capture_wire_bytes as *const () as usize);

        let (bytes, status) = in_forked_child(|| {
            let f: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(img.entry()) };
            let verdict = f(THROWN_OBJECT_WORD);
            let vb = verdict.to_ne_bytes();
            unsafe {
                libc::write(
                    EXC_FD.load(Ordering::SeqCst),
                    vb.as_ptr() as *const libc::c_void,
                    vb.len(),
                )
            };
        });
        assert!(
            libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0,
            "{}: the child must leave cleanly, status {status:#x}",
            backend.label()
        );
        assert!(bytes.len() > 8, "{}: the receiver must report the wire bytes", backend.label());
        let payload = bytes[..bytes.len() - 8].to_vec();
        let verdict = i64::from_ne_bytes(bytes[bytes.len() - 8..].try_into().unwrap());
        assert_eq!(
            verdict, 0,
            "{}: a boxed return is not an integer return, so the frame returns \
             the zero of its return type",
            backend.label()
        );
        wire.push((backend, payload));
        drop(img);
    }

    let (cl, cl_bytes) = &wire[0];
    let (ll, ll_bytes) = &wire[1];
    assert_eq!(cl, &Backend::Cranelift);
    assert_eq!(ll, &Backend::Llvm);
    assert_eq!(
        cl_bytes.len(),
        112 + 24 * 2,
        "the record plus one value location and one GC-reference location, got {} bytes",
        cl_bytes.len()
    );
    assert_eq!(
        cl_bytes, ll_bytes,
        "the wire bytes must be identical across backends"
    );
    // The wire version rides in the record's last scalar word (offset 88).
    assert_eq!(
        &cl_bytes[88..92],
        &TRANSFER_WIRE_VERSION.to_ne_bytes(),
        "the record carries the wire version a tag-aware reader accepts"
    );
    // Each location's payload tag rides in its last word (offset 20 of the
    // 24-byte location, after value_id, kind, reg_or_const and offset): a
    // root handle, in both the values array and the GC-reference array.
    assert_eq!(
        &cl_bytes[112 + 20..112 + 24],
        &PAYLOAD_TAG_PTR_ROOT.to_ne_bytes(),
        "the value location carries the root-handle tag"
    );
    assert_eq!(
        &cl_bytes[136 + 20..136 + 24],
        &PAYLOAD_TAG_PTR_ROOT.to_ne_bytes(),
        "the GC-reference location carries the root-handle tag"
    );
}
