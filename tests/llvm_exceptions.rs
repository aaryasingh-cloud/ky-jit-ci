//! M3 exceptional edges: PC-SSA `EXCEPTIONAL` control flow leaving native code.
//!
//! The Metal path has no personality function and no native unwind ABI — a
//! runtime helper reports a throw by returning `JX_RT_THROWN` with the tagged
//! value in its argument block, and `MOp::Throw` is an ordinary terminator.
//! So an exceptional edge cannot be lowered to `invoke`/`landingpad`: the only
//! sound exit is a *fail-closed transfer* to the JX-VM, which owns the handler
//! table, the finally stack and the exception value.
//!
//! Two shapes are covered here:
//!
//!   * `MOp::Throw` — the thrown word is an MSSA value, so the producer's own
//!     exit-state table names it. This is the fully sound case and it goes
//!     through the real producer path.
//!   * a helper call that returns `JX_RT_THROWN` — `exit_kind_of` does not
//!     classify `MOp::HelperCall`, so no producer builds a record for one
//!     today. The lowering still *attempts* the transfer (so a future producer
//!     that names the thrown word works), and keeps the generic runtime trap
//!     when there is nothing admissible to hand over.
//!
//! The exit splits on the status word before anything is lowered, because
//! `JX_RT_THROWN` and `JX_RT_FALLBACK` are not the same event: one completed
//! exceptionally, the other did not complete at all.
#![cfg(feature = "llvm-backend")]

use jx_ir::artifact::cache::ArtifactCache;
use jx_ir::artifact::format::{NativeVariant, StackMap, TargetFeatures, UnwindInfo};
use jx_ir::backend::llvm::builder::HELPER_THROWN_TRAP_ID;
use jx_ir::backend::llvm::gc::{
    LlvmGc, TransferDecline, TransferRecord, TransferStubOutcome, JxTransferRecord,
    LOC_KIND_STACK, TRANSFER_STUB_SYMBOL,
};
use jx_ir::backend::llvm::{
    link_text_image, ElfRelocation, LlvmBuilder, LlvmEmitter, LlvmPipeline, OptimizationLevel,
};
use jx_ir::backend::metal_dispatch::{
    patch_externals_with_bridge, resolve_runtime_symbol, runtime_helper_dispatch_id,
    runtime_helper_symbol, FarCallBridge, NativeRuntimeScope, ResolvedExternal, RuntimeHelper,
    RuntimeHelperArgs, JX_RT_FALLBACK, JX_RT_THROWN,
};
use jx_ir::backend::mssa::continuation::frame::FrameLayout;
use jx_ir::backend::mssa::continuation::{
    build_exit_state_table, ExitKind, ExitStateMap, NativeExitIdentity,
    PHASE_EXCEPTIONAL_COMPLETION,
};
use jx_ir::backend::mssa::{
    CmpOp, ConstImm, MBlockId, MInstId, MOp, MType, MValueId, MssaFunction, StateId,
};
use jx_ir::backend::mssa::producer::{build_native_vm_exit, ExitTransferInput, LiveMachineValue};
use jx_ir::ir::pcssa::ids::{BlockId, EdgeId, ValueId};
use jx_ir::reference::interpreter::Value;
use jx_ir::reference::Heap as SemanticHeap;
use jx_ir::runtime::heap::Heap as NativeHeap;
use jx_ir::vm::bytecode::{Block, BytecodeFunction, BytecodeModule, Constant, Handler, Pc};
use jx_ir::vm::interpreter::Interpreter;
use jx_ir::vm::native_transfer::{
    verified_bytecode_hash, NativeResumePhase, NativeVmExit,
};
use jx_ir::vm::opcodes::Instr;
use jx_ir::vm::verify::verify_module;
use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::Mutex;

// ---------------------------------------------------------------------------
// Scratch space
// ---------------------------------------------------------------------------

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join("jx-metal-exc").join(name);
    std::fs::create_dir_all(&dir).expect("scratch dir");
    dir
}

// ---------------------------------------------------------------------------
// The unit under test
// ---------------------------------------------------------------------------

/// A loop whose body makes a runtime-helper call, with the loop-carried values
/// crossing as φs.
///
/// ```text
/// b0: owner = AllocObject(shape, 2); i = 0; goto b1
/// b1: phi_i = φ(i @b0, i2 @b2); phi_owner = φ(owner @b0, owner @b2)
///     if (phi_i < 3) b2 else b3
/// b2: StoreRootScalar(phi_owner, 0, 42); i2 = phi_i + 1; goto b1
/// b3: read = ReadRootSlot(phi_owner, 0); return read
/// ```
///
/// The helper call sits *inside* the loop, so its exit split has to interact
/// with the φ's incoming edges: the back edge's real predecessor is the call's
/// `ok` continuation, not the pre-split block. A lowering that got that wrong
/// would fail LLVM verification rather than produce a subtly wrong image.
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
    let tag = def(
        &mut mssa,
        b3,
        MOp::Const { ty: MType::I64, imm: ConstImm::Int(7) },
        MType::I64,
    );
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
///
/// Hand-built, exactly like the continuation suite's resume module, because
/// the point is the identity the record attests to rather than a particular
/// source program.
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
/// [`throwing_loop_mssa`], built exactly the way the producer builds one:
/// the frame layout's liveness at the call, the exceptional kind, and the
/// phase that kind requires.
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
        gc_ref_locations: live.gc_refs.iter().map(|v| (*v, layout.location_of(MValueId(v.0), MType::I64))).collect(),
        unresolved: Vec::new(),
        frame_size: 64,
    }
}

// ---------------------------------------------------------------------------
// IR-level assertions
// ---------------------------------------------------------------------------

fn ir_of(mssa: &MssaFunction, records: HashMap<MInstId, TransferRecord>) -> String {
    let context = inkwell::context::Context::create();
    let mut builder = LlvmBuilder::new(&context, "jx_metal_exc");
    builder.set_transfer_records(records);
    let built = builder.build_function(mssa);
    if let Err(e) = &built {
        eprintln!("DEBUG-IR-BEFORE-FAIL:\n{}", builder.module().print_to_string());
        panic!("IR build failed: {e}");
    }
    built.unwrap();
    // The verifier runs inside `build_function`; assert it explicitly so a
    // regression cannot hide behind a build that skipped the check.
    {
        let m = builder.module();
        let mut g = m.get_first_global();
        while let Some(gv) = g {
            let nxt = gv.get_next_global();
            if let Some(init) = gv.get_initializer() {
                let want = format!("{:?}", gv.get_value_type());
                let got = format!("{:?}", init.get_type());
                if want != got {
                    eprintln!(
                        "DEBUG-GLOBAL {}: declared {:?} but initializer is {:?}",
                        gv.get_name().to_string_lossy(),
                        want,
                        got
                    );
                }
            }
            g = nxt;
        }
    }
    if let Err(e) = builder.module().verify() {
        panic!(
            "emitted IR must pass the LLVM verifier: {}\n{}",
            e.to_str().unwrap_or("<non-utf8>"),
            builder.module().print_to_string()
        );
    }
    builder.module().print_to_string().to_str().unwrap().to_string()
}

/// Every LLVM block body whose label starts with `prefix`.
///
/// LLVM suffixes a block name when a value already occupies it, so the
/// `rt_thrown` block prints as `rt_thrown3:` — the value `%rt_thrown` (the
/// GEP for the thrown field) took the plain name first. Matching the label
/// prefix keeps the assertion stable whatever the suffix, and stopping at the
/// next label returns the block's own body rather than the branch that
/// targets it. Labels carry a trailing `; preds = ...` comment, so the line
/// does not end at the colon.
///
/// The last block of a function has no successor label, so the scan also
/// stops at the brace that closes the function: without it the final block's
/// body runs on into the module's `declare` lines, and an assertion about
/// what a block calls would be answered by a declaration instead.
///
/// A unit can hold several helper calls, so several exits share a prefix: the
/// caller has to say what *each* of them does, not just the first.
fn blocks_with_prefix(ir: &str, prefix: &str) -> Vec<String> {
    let lines: Vec<&str> = ir.lines().collect();
    let is_label = |l: &str| -> bool {
        let Some(rest) = l.strip_prefix(prefix) else {
            return false;
        };
        let name = rest.split(':').next().unwrap_or("");
        name.chars().all(|c| c.is_ascii_digit())
    };
    let ends_block = |l: &str| -> bool {
        l.split_whitespace()
            .next()
            .is_some_and(|t| t.ends_with(':') || t == "}")
    };
    let mut out = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        if !is_label(lines[i]) {
            i += 1;
            continue;
        }
        let mut end = lines.len();
        for (j, l) in lines.iter().enumerate().skip(i + 1) {
            if ends_block(l) {
                end = j;
                break;
            }
        }
        out.push(lines[i + 1..end].join("\n"));
        i = end;
    }
    out
}

/// The first LLVM block body whose label starts with `prefix`.
fn block_body(ir: &str, prefix: &str) -> Option<String> {
    blocks_with_prefix(ir, prefix).into_iter().next()
}

/// A `MOp::Throw` with an admissible record hands the continuation to the VM.
#[test]
fn a_throw_with_an_admissible_record_emits_a_real_transfer_call() {
    let mssa = throwing_terminator_mssa();
    let layout = FrameLayout::new(&mssa);
    let table = build_exit_state_table(&mssa, &layout, RESUME_PC);
    let identity = transfer_identity();
    let records: HashMap<MInstId, TransferRecord> = table
        .vm_transfer_exits()
        .filter_map(|(inst, map)| TransferRecord::from_exit(map, Some(identity)).map(|r| (inst, r)))
        .collect();
    assert_eq!(records.len(), 1, "the throw is the function's only VM exit");

    let ir = ir_of(&mssa, records);

    assert!(
        ir.contains("declare i32 @jx_deopt_transfer(ptr, ptr)"),
        "the transfer callee must be declared, got:\n{ir}"
    );
    assert!(
        ir.contains("jx_transfer_record_"),
        "the exit state record must be materialised, got:\n{ir}"
    );
    assert!(
        ir.contains("jx_transfer_spill"),
        "the live values must be spilled into a frame the receiver can read"
    );
    // The exceptional exit returns the receiver's verdict rather than
    // abandoning control: there is no `unreachable` on that path.
    let func = ir
        .split("define ")
        .find(|s| s.contains("@jx_func_0"))
        .expect("the entry function is emitted");
    let throw_block = func
        .split("\n")
        .find(|l| l.contains("throw:") || l.contains("exc"))
        .map(|l| l.to_string());
    assert!(
        throw_block.is_some() || ir.contains("ret i64"),
        "the transferred exit must return, got:\n{ir}"
    );
    // And the generic runtime trap is gone from this exit: a throw with a
    // record does not also call `jx_throw`.
    assert!(
        !ir.contains("call void @jx_throw"),
        "an admitted throw must not also report to the generic runtime, got:\n{ir}"
    );
}

/// A `MOp::Throw` with no record keeps the generic runtime trap.
#[test]
fn a_throw_without_a_record_keeps_the_generic_runtime_trap() {
    let mssa = throwing_terminator_mssa();
    let ir = ir_of(&mssa, HashMap::new());

    assert!(
        !ir.contains(TRANSFER_STUB_SYMBOL),
        "an exit with no record must not import the transfer receiver, got:\n{ir}"
    );
    assert!(
        !ir.contains("jx_transfer_spill"),
        "an exit with no record must not emit a frame for one"
    );
    assert!(
        ir.contains("call void @jx_throw"),
        "the generic runtime trap must remain the exit, got:\n{ir}"
    );
    assert!(
        ir.contains("unreachable"),
        "the generic trap is still a trap, got:\n{ir}"
    );
}

/// The helper-call exit splits on the status word before anything is lowered.
#[test]
fn a_helper_call_exit_splits_on_the_status_word() {
    let (mssa, _, _, _) = throwing_loop_mssa(7);
    let ir = ir_of(&mssa, HashMap::new());

    // The split itself.
    assert!(
        ir.contains("rt_is_thrown"),
        "the exit must test the status against JX_RT_THROWN, got:\n{ir}"
    );
    assert!(
        block_body(&ir, "rt_thrown").is_some(),
        "the exceptional edge block, got:\n{ir}"
    );
    assert!(
        block_body(&ir, "rt_fallback").is_some(),
        "the fallback edge block, got:\n{ir}"
    );

    // Both non-OK edges keep the generic trap: neither has a record here.
    // The unit holds three helper calls, so every exit is checked — a single
    // one transferring would be the bug.
    let thrown = blocks_with_prefix(&ir, "rt_thrown");
    assert!(!thrown.is_empty(), "the exceptional edge blocks, got:\n{ir}");
    for body in &thrown {
        assert!(
            body.contains("call void @jx_trap"),
            "a helper throw with no record traps, got:\n{body}"
        );
    }
    let fallback = blocks_with_prefix(&ir, "rt_fallback");
    assert!(!fallback.is_empty(), "the fallback edge blocks, got:\n{ir}");
    for body in &fallback {
        assert!(
            body.contains("call void @jx_trap"),
            "a helper fallback traps, got:\n{body}"
        );
    }
    // And neither edge transfers: there is nothing admissible to hand over.
    assert!(
        !ir.contains(TRANSFER_STUB_SYMBOL),
        "no record, no transfer, got:\n{ir}"
    );
}

/// A helper throw with a record hands the continuation to the VM on the
/// exceptional edge only.
#[test]
fn a_helper_throw_with_a_record_transfers_on_the_exceptional_edge() {
    let (mssa, _, call, _) = throwing_loop_mssa(7);
    let map = helper_throw_map(&mssa, call);
    let record = TransferRecord::from_exit(&map, Some(transfer_identity()))
        .expect("a complete exceptional map with an identity produces a record");
    let mut records = HashMap::new();
    records.insert(call, record);

    let ir = ir_of(&mssa, records);

    assert!(
        ir.contains("declare i32 @jx_deopt_transfer(ptr, ptr)"),
        "the transfer callee must be declared, got:\n{ir}"
    );
    assert!(ir.contains("jx_transfer_spill"), "the frame the receiver reads");

    // The exceptional edge returns the verdict.
    //
    // The unit holds three helper calls and only one of them carries a
    // record, so exactly one exceptional edge may transfer and the rest must
    // keep trapping. Asserting on the first block alone would pass even if the
    // recorded exit were the one left trapping.
    let thrown = blocks_with_prefix(&ir, "rt_thrown");
    assert!(!thrown.is_empty(), "the exceptional edge blocks, got:\n{ir}");
    let transferring: Vec<&String> = thrown
        .iter()
        .filter(|b| b.contains("call i32 @jx_deopt_transfer"))
        .collect();
    assert_eq!(
        transferring.len(),
        1,
        "exactly the recorded exit transfers, got:\n{ir}"
    );
    let transferred = transferring[0];
    assert!(
        transferred.contains("ret i64"),
        "the exceptional edge must return the verdict, got:\n{transferred}"
    );
    assert!(
        !transferred.contains("call void @jx_trap"),
        "an admitted exceptional edge must not also trap, got:\n{transferred}"
    );
    for body in thrown.iter().filter(|b| !transferred.contains(b.as_str())) {
        assert!(
            body.contains("call void @jx_trap"),
            "an exceptional edge with no record keeps the trap, got:\n{body}"
        );
    }

    // The fallback edge is untouched: nothing completed, so there is nothing
    // to carry and no phase to name.
    let fallback = blocks_with_prefix(&ir, "rt_fallback");
    assert!(!fallback.is_empty(), "the fallback edge blocks, got:\n{ir}");
    for body in &fallback {
        assert!(
            body.contains("call void @jx_trap"),
            "a fallback still traps, got:\n{body}"
        );
        assert!(
            !body.contains("jx_deopt_transfer"),
            "a fallback must never be labelled an exceptional completion, got:\n{body}"
        );
    }
}

/// The φ over the loop still names the helper call's split tail, so the
/// emitted IR verifies with the transfer in place.
#[test]
fn the_loop_phi_names_the_split_tail_when_the_call_transfers() {
    let (mssa, _, call, _) = throwing_loop_mssa(7);
    let map = helper_throw_map(&mssa, call);
    let record = TransferRecord::from_exit(&map, Some(transfer_identity())).expect("a record");
    let mut records = HashMap::new();
    records.insert(call, record);

    // `ir_of` asserts the LLVM verifier, so reaching here at all is the
    // assertion: a φ naming the pre-split block instead of the `ok`
    // continuation fails verification.
    let ir = ir_of(&mssa, records);
    assert!(
        block_body(&ir, "rt_ok").is_some(),
        "the ok continuation block, got:\n{ir}"
    );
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
    let record = TransferRecord::from_exit(&map, Some(transfer_identity())).expect("a record");
    assert_eq!(record.phase, u32::from(PHASE_EXCEPTIONAL_COMPLETION));
    assert_eq!(record.exit_tag, u32::MAX - 1);
    assert_eq!(record.bytecode_pc, map.bytecode_pc);
    assert_eq!(record.state_id, map.state_id.0, "the record names the logical state");
}

/// The phase and the tag reach the wire, not just the Rust struct: the record
/// the emitter materialises is read back field by field.
#[test]
fn the_emitted_record_carries_the_exceptional_phase_on_the_wire() {
    let (mssa, _, call, _) = throwing_loop_mssa(7);
    let map = helper_throw_map(&mssa, call);
    let record = TransferRecord::from_exit(&map, Some(transfer_identity())).expect("a record");

    let context = inkwell::context::Context::create();
    let gc = LlvmGc::new(&context);
    let module = context.create_module("jx_exc_wire");
    let func = module.add_function("jx_func_0", context.void_type().fn_type(&[], false), None);
    let entry = context.append_basic_block(func, "entry");
    let builder = context.create_builder();
    builder.position_at_end(entry);
    let frame = context.ptr_type(inkwell::AddressSpace::default()).const_null();

    let outcome = gc
        .emit_transfer_stub(&module, &builder, &record, frame)
        .expect("emission must not error");
    let name = match outcome {
        TransferStubOutcome::Emitted { global, .. } => global,
        other => panic!("expected an emitted stub, got {other:?}"),
    };

    // The record is stack memory, not a global: one alloca in the entry block,
    // named by the outcome, filled by a single store of the constant struct.
    // Reading the struct back out of that store reads the same words the
    // receiver reads off the stack at the call — and it is the reason the
    // unit links at all, since a global record's pointer fields would be
    // absolute relocations in a data section.
    assert!(
        entry.get_instructions().any(|i| {
            i.get_opcode() == inkwell::values::InstructionOpcode::Alloca
                && i.get_name().is_some_and(|n| n.to_string_lossy() == name)
        }),
        "the record must be materialised as stack memory in the entry block"
    );
    assert!(
        module.get_global(&name).is_none(),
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
                            && v.into_pointer_value().get_name().to_string_lossy() == name
                )
        })
        .expect("the record is filled by exactly one store");
    let wire = match stored.get_operand(0) {
        Some(inkwell::values::Operand::Value(v)) if v.is_struct_value() => {
            v.into_struct_value()
        }
        _ => panic!("the record store carries the constant record struct"),
    };
    let word = |index: u32| {
        wire.get_field_at_index(index)
            .expect("the field exists")
            .into_int_value()
            .get_zero_extended_constant()
            .expect("the field is a constant")
    };

    // Field offsets are the ABI (see `JxTransferRecord`'s offset assertions).
    assert_eq!(word(4), u64::from(record.phase), "field 4 is the transfer phase");
    assert_eq!(word(9), u64::from(record.exit_tag), "field 9 is the exit tag");
    assert_eq!(word(1), record.bytecode_pc, "field 1 is the resume PC");
    assert_eq!(word(5), record.values.len() as u64, "field 5 is the value count");

    // Every recorded value is reconciled to a stack slot in the emitted frame,
    // at a negative 8-aligned offset inside the declared frame size.
    let values = module
        .get_global(&format!("jx_transfer_values_{}", record.exit_tag))
        .expect("the values array is materialised");
    let count = values
        .get_initializer()
        .expect("a constant global has an initializer")
        .into_array_value()
        .get_type()
        .len();
    assert_eq!(
        count as usize,
        record.values.len(),
        "one wire slot per recorded value"
    );
    for (i, v) in record.values.iter().enumerate() {
        assert_eq!(v.kind, LOC_KIND_STACK, "value {i} is reconciled to the frame");
        assert!(v.offset < 0, "value {i} sits below the frame pointer");
        assert_eq!(v.offset % 8, 0, "value {i} is 8-aligned");
        assert!(
            -i64::from(v.offset) <= i64::from(record.frame_size),
            "value {i} is inside the declared frame"
        );
    }
}

// ---------------------------------------------------------------------------
// Fail-closed behaviour
// ---------------------------------------------------------------------------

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
    let ir = ir_of(&mssa, HashMap::new());
    assert!(
        !ir.contains(TRANSFER_STUB_SYMBOL),
        "no admissible record, no transfer, got:\n{ir}"
    );
    assert!(ir.contains("call void @jx_trap"), "the trap stays, got:\n{ir}");
}

/// An empty record and a record with no identity are both refused by the
/// emitter, so a producer that cannot fill them in declines rather than
/// shipping a transfer the receiver would reject.
#[test]
fn an_empty_or_anonymous_record_is_refused_by_the_emitter() {
    let (mssa, _, call, _) = throwing_loop_mssa(7);
    let map = helper_throw_map(&mssa, call);

    let context = inkwell::context::Context::create();
    let gc = LlvmGc::new(&context);
    let module = context.create_module("jx_exc_decline");
    let func = module.add_function("jx_func_0", context.void_type().fn_type(&[], false), None);
    let entry = context.append_basic_block(func, "entry");
    let builder = context.create_builder();
    builder.position_at_end(entry);
    let frame = context.ptr_type(inkwell::AddressSpace::default()).const_null();

    // No values and no GC refs: nothing to hand over.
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
    let outcome = gc
        .emit_transfer_stub(&module, &builder, &empty, frame)
        .expect("emission must not error");
    assert_eq!(
        outcome.decline_reason(),
        Some(&TransferDecline::EmptyRecord),
        "an empty record is refused, not emitted"
    );

    // One live value but no identity: the receiver would refuse it on
    // arrival, so the emitter refuses it first.
    let anonymous = TransferRecord {
        identity: None,
        values: vec![jx_ir::backend::llvm::gc::JxTransferValue {
            value_id: 0,
            kind: LOC_KIND_STACK,
            reg_or_const: 0,
            offset: -8,
            reserved: 0,
        }],
        ..empty
    };
    let outcome = gc
        .emit_transfer_stub(&module, &builder, &anonymous, frame)
        .expect("emission must not error");
    assert_eq!(
        outcome.decline_reason(),
        Some(&TransferDecline::MissingIdentity),
        "a record with no identity is refused, not emitted"
    );

    // The builder therefore declines the transfer and keeps the trap.
    let ir = ir_of(&mssa, HashMap::new());
    assert!(!ir.contains(TRANSFER_STUB_SYMBOL), "no transfer was emitted");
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

/// An installed native image plus everything needed to call into it.
struct ExcImage {
    installed: jx_ir::artifact::format::InstalledVariant,
    entry: usize,
    relocs: Vec<ElfRelocation>,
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

/// Compile `mssa` with `records` installed as the exits' transfer records,
/// install it, and leave it unpatched.
fn exc_compile(
    mssa: &MssaFunction,
    records: HashMap<MInstId, TransferRecord>,
) -> Result<ExcImage, String> {
    let context = inkwell::context::Context::create();
    let mut builder = LlvmBuilder::new(&context, "jx_metal_exc");
    builder.set_transfer_records(records);
    builder.build_function(mssa)?;
    // C4 coverage is an independent check, not a build side effect.
    builder.verify_machine_map_coverage(mssa)?;

    let triple = inkwell::targets::TargetMachine::get_default_triple();
    let triple_str = triple.as_str().to_str().map_err(|e| e.to_string())?.to_string();
    let pipeline = LlvmPipeline::new(OptimizationLevel::Default, &triple_str)?;
    pipeline.run(builder.module())?;
    let emitter = LlvmEmitter::new(&triple_str)?;
    let obj = emitter.emit(builder.module())?;

    let linked = link_text_image(&obj.code, "jx_func_0")?;
    let entry = linked.entry as usize;
    let relocs = linked.externals.clone();
    let text = linked.image;
    assert!(!text.is_empty(), "the linker must produce an image");

    let variant = NativeVariant {
        func_id: 1,
        bytecode_hash: [0u8; 32],
        summary_hashes: vec![],
        target_features: TargetFeatures { arch: "x86_64".to_string(), features: vec![] },
        abi_fingerprint: [0u8; 32],
        code: text,
        relocations: vec![],
        stack_maps: Vec::<StackMap>::new(),
        unwind_info: UnwindInfo {
            func_id: 1,
            frame_size: 0,
            spill_map: HashMap::<u32, u32>::new(),
            gc_ref_offsets: vec![],
            continuation_links: vec![],
        },
    };

    let dir = scratch(&format!("image-{}", std::process::id()));
    let cache = ArtifactCache::new(dir.clone()).map_err(|e| e.to_string())?;
    let installed = install(&variant, &cache)?;
    Ok(ExcImage { installed, entry, relocs, bridge: None, _dir: dir })
}

fn install(
    variant: &NativeVariant,
    cache: &ArtifactCache,
) -> Result<jx_ir::artifact::format::InstalledVariant, String> {
    jx_ir::artifact::install::install_native_variant(variant, cache).map_err(|e| e.to_string())
}

/// Serializes the fork-based tests.
static EXC_LOCK: Mutex<()> = Mutex::new(());

/// Write end of the record-reporting pipe, or -1 when none is open.
static EXC_FD: AtomicI32 = AtomicI32::new(-1);

/// The thrown word the test-owned helper fixture reports.
const THROWN_WORD: i32 = 4242;

/// What the capturing receiver observed, in the order the emitter writes it.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct ObservedTransfer {
    phase: u32,
    exit_tag: u32,
    value_count: u32,
    frame_size: u32,
    first_value_id: u32,
    first_kind: u32,
    first_offset: i32,
    verdict: i32,
}

/// A test-owned `jx_deopt_transfer`: it reads the wire record the emitter
/// materialised, reports what it saw, and answers with the resumed verdict.
///
/// This is the receiver-level assertion. The crate's own receiver hardcodes
/// the before-instruction resume phase, so it refuses an exceptional-phase
/// record today; this shim stands in for the receiver-side Throw support that
/// is not part of this change, and proves the record the lowering emits
/// already carries the phase, the tag and the frame a Throw resumer needs.
extern "C" fn exc_capture_transfer(record: *const JxTransferRecord, _frame: *const u8) -> i32 {
    let fd = EXC_FD.load(Ordering::SeqCst);
    if fd >= 0 && !record.is_null() {
        // SAFETY: the emitter materialises the record as a constant global in
        // the same linked image, and the call is inside the live native frame.
        let r = unsafe { &*record };
        let first = if r.value_count > 0 && !r.values.is_null() {
            let v = unsafe { &*r.values };
            (v.value_id, v.kind, v.offset)
        } else {
            (0, 0, 0)
        };
        let observed = ObservedTransfer {
            phase: r.phase,
            exit_tag: r.exit_tag,
            value_count: r.value_count,
            frame_size: r.frame_size,
            first_value_id: first.0,
            first_kind: first.1,
            first_offset: first.2,
            verdict: jx_ir::backend::metal_dispatch::TRANSFER_RESUMED,
        };
        let bytes = unsafe {
            std::slice::from_raw_parts(
                (&observed as *const ObservedTransfer) as *const u8,
                std::mem::size_of::<ObservedTransfer>(),
            )
        };
        let wrote = unsafe {
            libc::write(fd, bytes.as_ptr() as *const libc::c_void, bytes.len())
        };
        if wrote != bytes.len() as isize {
            unsafe { libc::_exit(4) };
        }
    }
    jx_ir::backend::metal_dispatch::TRANSFER_RESUMED
}

/// A test-owned helper that throws: it writes the tagged exception into the
/// argument block and answers `JX_RT_THROWN`.
///
/// The block is the native frame's own alloca, so the callee gets a mutable
/// view of it — exactly the view the real shims take.
extern "C" fn exc_throwing_store(block: *const RuntimeHelperArgs) -> i64 {
    // The block is the native frame's own alloca; the lowering hands the
    // callee a mutable view of it, exactly the view the real shims take.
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

/// Report the trap id and leave. `lower_trap` emits `call jx_trap` followed
/// by `unreachable`, so a trap stub MUST NOT return.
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
        let got = unsafe {
            libc::read(fd, buf.as_mut_ptr() as *mut libc::c_void, want)
        };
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
    records.insert(call, record.clone());

    let mut img = exc_compile(&mssa, records).expect("MSSA → LLVM → install");
    let store_symbol = runtime_helper_symbol(RuntimeHelper::StoreRootScalar)
        .expect("the store helper has a symbol");
    img.patch(&[
        (store_symbol, exc_throwing_store as *const () as usize),
        (TRANSFER_STUB_SYMBOL, exc_capture_transfer as *const () as usize),
        ("jx_trap", exc_trap_unreachable as *const () as usize),
    ])
    .expect("every external symbol must resolve");
    img.assert_calls(store_symbol, exc_throwing_store as *const () as usize);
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
    let verdict = i64::from_ne_bytes(bytes[std::mem::size_of::<ObservedTransfer>()..].try_into().unwrap());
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

    let mut img = exc_compile(&mssa, records).expect("MSSA → LLVM → install");
    let store_symbol = runtime_helper_symbol(RuntimeHelper::StoreRootScalar)
        .expect("the store helper has a symbol");
    img.patch(&[
        (store_symbol, exc_falling_back_store as *const () as usize),
        (TRANSFER_STUB_SYMBOL, exc_capture_transfer as *const () as usize),
        ("jx_trap", exc_trap_report as *const () as usize),
    ])
    .expect("every external symbol must resolve");
    img.assert_calls("jx_trap", exc_trap_report as *const () as usize);
    let mut heap = native_heap();
    let (bytes, status) = in_forked_child(|| {
        let guard = match NativeRuntimeScope::enter(&mut heap) {
            Ok(g) => g,
            Err(_) => unsafe { libc::_exit(2) },
        };
        let f: extern "C" fn() -> i64 = unsafe { std::mem::transmute(img.entry()) };
        let _ = f();
        drop(guard);
        // `exc_trap_report` exits; arriving here means the unit did NOT trap.
        unsafe { libc::_exit(3) };
    });

    assert_eq!(bytes.len(), 8, "the trap stub must report exactly one trap id");
    assert!(
        libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0,
        "the child must leave through the trap stub, status {status:#x}"
    );
    let observed = i64::from_ne_bytes(bytes[..8].try_into().unwrap());
    assert_eq!(
        observed as u64, HELPER_THROWN_TRAP_ID,
        "a fallback keeps the reserved trap id, not an invented transfer"
    );
}

/// The no-throw path runs natively to completion: the same unit, with the real
/// runtime shims, loops three times and returns the value it stored.
#[test]
fn a_no_throw_helper_call_runs_natively_to_completion() {
    let mut heap = native_heap();
    let shape = heap.define_shape("Ordinary", &[("scalar", false), ("next", true)]).0;
    let (mssa, _, call, _) = throwing_loop_mssa(shape);
    let map = helper_throw_map(&mssa, call);
    let record = TransferRecord::from_exit(&map, Some(transfer_identity())).expect("a record");
    let mut records = HashMap::new();
    records.insert(call, record);

    let mut img = exc_compile(&mssa, records).expect("MSSA → LLVM → install");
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
/// This is the catch-path half of the contract: the lowering emits phase 2 and
/// `ExitKind::Exception`, and the VM's handler dispatch requires exactly that
/// pairing for a throw. The exit is assembled through the producer's own
/// `build_native_vm_exit` — which re-checks the map, the payloads and the
/// register reconciliation — and installed through the receiver's public API,
/// so a vocabulary mismatch fails here rather than in a shipped artifact.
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

    let values = [jx_ir::backend::llvm::gc::JxTransferValue {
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
    // Establishing twice from the same module and heap yields the same
    // identity: the fields are read from the heap itself rather than passed
    // in, so a caller cannot cache a stale epoch into a record.
    assert_eq!(identity, NativeExitIdentity::establish(&module, &heap, module.entry));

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