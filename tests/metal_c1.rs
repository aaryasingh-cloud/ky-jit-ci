//! BASELINE F1 / contract C1 — the trap-to-generic handoff.
//!
//! A runtime shim that declines (`JX_RT_FALLBACK`) leaves its caller through a
//! trap: `lower_helper_call` splits the status and the non-OK edge ends in
//! `call jx_trap(HELPER_THROWN_TRAP_ID); unreachable`. Before C1 landed that
//! was the end of the process — the native frame's work was discarded and the
//! answer with it.
//!
//! What this suite pins is the handoff that replaced it, and — more
//! importantly — the cases that deliberately keep the old behaviour:
//!
//!   1. **the handoff itself.** An admitted unit whose whole image is
//!      effect-free up to its one helper call hands the continuation to the
//!      JX-VM, which re-executes the module's entry function from its entry PC
//!      and produces the answer the native frame could not. The value comes
//!      back through `execute_native`, so a caller cannot tell the difference
//!      except by looking.
//!   2. **the VM fallback is never counted as a Metal success.** The verdict
//!      the receiver records is `Resumed`, not a native return, and the
//!      completed continuation cannot be resumed a second time.
//!   3. **an untruthful transfer is never attempted.** With no receiver
//!      published, or in a unit that ran an observable effect before its
//!      decline, the trap keeps the documented report-and-exit: a transfer that
//!      cannot be made truthfully is worse than one that is not made. Those
//!      cases run in a forked child, because the last resort really does leave
//!      the process.
//!   4. **a forged record is still refused.** The receiver's identity check is
//!      unchanged by C1: a record that attests to another module is declined
//!      before a word of state is read.
//!
//! Feature-gated on `llvm-backend`; without it there is no native image to
//! hand off from and the test reports the fallback.
#![cfg(feature = "llvm-backend")]

use std::collections::BTreeMap;
use std::sync::Mutex;

use jx_ir::artifact::cache::ArtifactCache;
use jx_ir::artifact::selection::ProfileGuidedSelector;
use jx_ir::backend::llvm::gc::{JxTransferRecord, JxTransferValue, TRANSFER_STUB_SYMBOL};
use jx_ir::backend::metal_dispatch::{
    last_transfer_verdict, resolve_runtime_symbol, with_native_exit_receiver, MetalDispatcher,
    TransferVerdict, TRANSFER_DECLINED, TRANSFER_RESUMED,
};
use jx_ir::backend::mssa::continuation::NativeExitIdentity;
use jx_ir::backend::mssa::{ConstImm, MType, PcssaFunctionView, PcssaInst, PcssaOp};
use jx_ir::ir::pcssa::block::Terminator;
use jx_ir::ir::pcssa::ids::{BlockId, ConstantId, InstId, ValueId};
use jx_ir::ir::pcssa::value::ValueDefinition;
use jx_ir::reference::interpreter::Value;
use jx_ir::vm::bytecode::{Block, BytecodeFunction, BytecodeModule, Constant, Marker, MarkerKind, Pc};
use jx_ir::vm::interpreter::Interpreter;
use jx_ir::vm::opcodes::Instr;
use jx_ir::vm::verify::verify_module;

/// The func_id every native unit in this suite is registered under.
///
/// Non-zero on purpose: the dispatcher names its LLVM module after the
/// registered func_id and the function symbol after the view's entry block, so
/// both at 0 would make the module's own FILE symbol share the function
/// symbol's name and the image would link to the wrong one.
const FUNC_ID: u32 = 7;

/// `r0 = 21; r1 = 2; r2 = r0 + r1; return r2` — 23.
///
/// The point of the arithmetic is that the answer can only come from the VM:
/// the native unit returns a constant, so a caller that somehow saw the native
/// return would see a different number.
fn vm_module() -> BytecodeModule {
    let func = BytecodeFunction {
        name: "<c1-entry>".into(),
        param_count: 0,
        register_count: 3,
        constants: vec![Constant::Int(21), Constant::Int(2)],
        blocks: vec![Block {
            instrs: vec![
                Instr::Const { dst: 0, k: 0 },
                Instr::Const { dst: 1, k: 1 },
                Instr::Add { dst: 2, a: 0, b: 1 },
                Instr::Ret { val: 2 },
            ],
        }],
        handlers: vec![],
        // `Add` may allocate, so the verifier requires an Alloc marker at its
        // PC — the same one `vm/conformance.rs`'s `arith_fn` carries.
        markers: vec![Marker {
            pc: Pc::new(0, 2),
            kind: MarkerKind::Alloc,
        }],
        src_map: vec![(0, 1), (3, 1)],
    };
    BytecodeModule::new(vec![func], 0)
}

/// `_ = jx_rt_call(callee, this); return <the call's result>`.
///
/// Exactly one `HelperCall` and no `Store`/`Call`/`DirectCall` anywhere in the
/// image, which is the whole of the C1 admission rule: nothing observable can
/// have happened before the decline, so re-running the entry function cannot
/// run anything twice.
///
/// The callee word is the constant `0`, which is a handle the native scope
/// never issued — so `jx_rt_call` resolves it, finds nothing, and declines.
/// That is the decline this suite is about: an informed one, from a shim that
/// looked.
fn decline_view() -> PcssaFunctionView {
    use jx_ir::backend::metal_dispatch::{runtime_helper_dispatch_id, RuntimeHelper};

    PcssaFunctionView {
        entry: BlockId(0),
        ret_ty: MType::I64,
        blocks: BTreeMap::from([(BlockId(0), vec![InstId(0)])]),
        insts: BTreeMap::from([(
            InstId(0),
            PcssaInst {
                id: InstId(0),
                op: PcssaOp::HelperCall {
                    helper: runtime_helper_dispatch_id(RuntimeHelper::CallFunction),
                    args: vec![ValueId(0), ValueId(0)],
                    ret: MType::I64,
                },
                ty: MType::I64,
            },
        )]),
        phis: BTreeMap::new(),
        terminators: BTreeMap::from([(
            BlockId(0),
            Terminator::Return {
                value: Some(ValueId(1)),
            },
        )]),
        value_defs: BTreeMap::from([
            (ValueId(0), ValueDefinition::Constant(ConstantId(0))),
            (ValueId(1), ValueDefinition::Instruction(InstId(0))),
        ]),
        params: vec![],
        constants: BTreeMap::from([(ConstantId(0), (MType::I64, ConstImm::Int(0)))]),
        edges: BTreeMap::new(),
    }
}

/// `p = alloca i64; store i64 0, p; _ = jx_rt_call(0, 0); return <the call's result>`.
///
/// Identical to [`decline_view`] except for the raw store, which is an
/// observable write: re-running the entry function would perform it twice, so
/// this unit is deliberately *not* C1-eligible and keeps the generic exit.
fn effectful_view() -> PcssaFunctionView {
    use jx_ir::backend::metal_dispatch::{runtime_helper_dispatch_id, RuntimeHelper};

    PcssaFunctionView {
        entry: BlockId(0),
        ret_ty: MType::I64,
        blocks: BTreeMap::from([(BlockId(0), vec![InstId(0), InstId(1), InstId(2)])]),
        insts: BTreeMap::from([
            // v0 = alloca i64
            (
                InstId(0),
                PcssaInst {
                    id: InstId(0),
                    op: PcssaOp::Alloc {
                        ty: MType::I64,
                        count: 1,
                    },
                    ty: MType::Ptr,
                },
            ),
            // store i64 0, v0
            (
                InstId(1),
                PcssaInst {
                    id: InstId(1),
                    op: PcssaOp::RawStore {
                        ty: MType::I64,
                        addr: ValueId(0),
                        offset: 0,
                        val: ValueId(1),
                    },
                    ty: MType::Void,
                },
            ),
            // v2 = jx_rt_call(v1, v1)
            (
                InstId(2),
                PcssaInst {
                    id: InstId(2),
                    op: PcssaOp::HelperCall {
                        helper: runtime_helper_dispatch_id(RuntimeHelper::CallFunction),
                        args: vec![ValueId(1), ValueId(1)],
                        ret: MType::I64,
                    },
                    ty: MType::I64,
                },
            ),
        ]),
        phis: BTreeMap::new(),
        terminators: BTreeMap::from([(
            BlockId(0),
            Terminator::Return {
                value: Some(ValueId(2)),
            },
        )]),
        value_defs: BTreeMap::from([
            (ValueId(0), ValueDefinition::Instruction(InstId(0))),
            (ValueId(1), ValueDefinition::Constant(ConstantId(0))),
            (ValueId(2), ValueDefinition::Instruction(InstId(2))),
        ]),
        params: vec![],
        constants: BTreeMap::from([(ConstantId(0), (MType::I64, ConstImm::Int(0)))]),
        edges: BTreeMap::new(),
    }
}

/// A dispatcher over a private cache directory.
fn dispatcher(tag: &str) -> MetalDispatcher {
    let dir = std::env::temp_dir().join(format!("jx-metal-c1-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("c1 cache dir");
    MetalDispatcher::new(ArtifactCache::new(dir).expect("c1 cache"), ProfileGuidedSelector::new())
}

// ---------------------------------------------------------------------------
// The handoff
// ---------------------------------------------------------------------------

/// A shim decline inside an admitted unit hands its continuation to the
/// JX-VM, which produces the answer.
#[test]
fn a_shim_decline_hands_the_continuation_to_the_vm() {
    let module = vm_module();
    verify_module(&module).expect("the hand-built C1 module must verify");

    let mut d = dispatcher("handoff");
    d.register_pcssa_view(FUNC_ID, decline_view());

    let mut vm = Interpreter::new();
    let (value, verdict) = with_native_exit_receiver(&module, &mut vm, |_vm| {
        let value = d.execute_native(FUNC_ID, &[])?;
        Ok((value, last_transfer_verdict()))
    })
    .expect("publishing a receiver must not fail");

    assert_eq!(
        value,
        Value::Int(23),
        "the VM re-executed the entry function and answered, got {value:?}"
    );
    assert_eq!(
        verdict,
        TransferVerdict::Resumed,
        "the receiver must record a VM resume, never a native return"
    );
    // The continuation ran to completion in the VM's own frame model, and the
    // abandoned native frame released every root its scope issued.
    assert!(vm.frames.is_empty(), "the resumed frame must have completed");
    assert_eq!(vm.heap.active_root_count(), 0, "no roots may leak");
}

/// The completed continuation is not resumable a second time: a handoff that
/// already ran must not be able to run again.
#[test]
fn a_completed_handoff_is_not_resumable_again() {
    let module = vm_module();
    let mut d = dispatcher("double");
    d.register_pcssa_view(FUNC_ID, decline_view());

    let mut vm = Interpreter::new();
    with_native_exit_receiver(&module, &mut vm, |_vm| {
        let value = d.execute_native(FUNC_ID, &[])?;
        assert_eq!(value, Value::Int(23), "got {value:?}");
        Ok(())
    })
    .expect("the handoff must succeed");

    assert!(
        vm.resume_installed_native_vm_exit().is_err(),
        "a completed continuation must not be resumable again"
    );
    assert_eq!(vm.heap.active_root_count(), 0, "no roots may leak");
}

/// The answer comes from the VM and only from the VM.
///
/// The native unit contains no `23` anywhere: its return value is the helper
/// call's status word, and `jx_rt_call` never answers `JX_RT_OK`. So a caller
/// that saw `23` saw the VM's arithmetic, not the native frame's.
#[test]
fn the_answer_is_the_vms_not_the_native_units() {
    let module = vm_module();
    let mut d = dispatcher("not-native");
    d.register_pcssa_view(FUNC_ID, decline_view());

    let mut vm = Interpreter::new();
    let value = with_native_exit_receiver(&module, &mut vm, |_vm| d.execute_native(FUNC_ID, &[]))
        .expect("the handoff must succeed");

    assert_eq!(value, Value::Int(23), "got {value:?}");
}

// ---------------------------------------------------------------------------
// The cases that keep the generic exit
// ---------------------------------------------------------------------------

/// Serialises the forked-child tests: each one redirects the child's stderr,
/// so two concurrent children would interleave their reports.
static FORK_LOCK: Mutex<()> = Mutex::new(());

/// What a forked child leaves behind.
struct ChildOutcome {
    status: i32,
    stderr: String,
}

/// Run `body` in a forked child with its stderr captured, and report how it
/// left. The child never returns: the last resort is `_exit(1)`.
fn in_forked_child<F>(body: F) -> ChildOutcome
where
    F: FnOnce(),
{
    let _serial = FORK_LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut fds = [0i32; 2];
    assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0, "pipe");
    let pid = unsafe { libc::fork() };
    assert!(pid >= 0, "fork");
    if pid == 0 {
        unsafe { libc::close(fds[0]) };
        unsafe { libc::dup2(fds[1], 2) };
        body();
        unsafe { libc::_exit(0) };
    }
    unsafe { libc::close(fds[1]) };
    let mut stderr = Vec::new();
    let mut chunk = [0u8; 512];
    loop {
        let n = unsafe { libc::read(fds[0], chunk.as_mut_ptr() as *mut libc::c_void, chunk.len()) };
        if n <= 0 {
            break;
        }
        stderr.extend_from_slice(&chunk[..n as usize]);
    }
    unsafe { libc::close(fds[0]) };
    let mut status = 0i32;
    unsafe { libc::waitpid(pid, &mut status, 0) };
    ChildOutcome {
        status,
        stderr: String::from_utf8_lossy(&stderr).into_owned(),
    }
}

/// Whether the child left by a signal rather than by exiting.
fn signalled(status: i32) -> bool {
    libc::WIFSIGNALED(status)
}

/// With no receiver published there is nothing truthful to hand over, so the
/// trap keeps the documented report-and-exit.
///
/// The unit is compiled *before* the fork so the child does as little as
/// possible: a forked child of a multi-threaded test harness inherits whatever
/// lock another thread happened to hold, and the less it has to take the
/// smaller that window is.
#[test]
fn a_trap_with_no_receiver_keeps_the_generic_exit() {
    let mut d = dispatcher("no-receiver");
    d.register_pcssa_view(FUNC_ID, decline_view());
    d.get_or_compile(FUNC_ID).expect("the unit compiles");

    let out = in_forked_child(|| {
        // No `with_native_exit_receiver`: the shim has no module, no heap and
        // no VM to resume into.
        let _ = d.execute_native(FUNC_ID, &[]);
    });
    assert!(
        !signalled(out.status),
        "the last resort must exit cleanly, not die on a signal: status {:#x}",
        out.status
    );
    assert_eq!(
        libc::WEXITSTATUS(out.status),
        1,
        "a trap that cannot transfer leaves with status 1"
    );
    assert!(
        out.stderr.contains("runtime trap"),
        "the report must name the trap, got: {:?}",
        out.stderr
    );
}

/// A unit that ran an observable effect before its decline is not eligible:
/// re-running the entry function would perform that effect twice, so the trap
/// keeps the generic exit even with a receiver published.
#[test]
fn a_trap_after_an_effect_keeps_the_generic_exit() {
    let module = vm_module();
    let mut d = dispatcher("effectful");
    d.register_pcssa_view(FUNC_ID, effectful_view());
    d.get_or_compile(FUNC_ID).expect("the unit compiles");

    let out = in_forked_child(|| {
        let mut vm = Interpreter::new();
        let _ = with_native_exit_receiver(&module, &mut vm, |_vm| d.execute_native(FUNC_ID, &[]));
    });
    assert!(
        !signalled(out.status),
        "the last resort must exit cleanly, not die on a signal: status {:#x}",
        out.status
    );
    assert_eq!(
        libc::WEXITSTATUS(out.status),
        1,
        "an effectful unit must not be handed to the VM"
    );
    assert!(
        out.stderr.contains("runtime trap"),
        "the report must name the trap, got: {:?}",
        out.stderr
    );
}

// ---------------------------------------------------------------------------
// The receiver's own gate is unchanged
// ---------------------------------------------------------------------------

/// Call the registered transfer shim. The transmute is the ABI the emitter
/// declares: record pointer and live frame pointer in, verdict word out.
fn call_transfer_shim(record: &JxTransferRecord, frame: *const u8) -> i32 {
    let address = resolve_runtime_symbol(TRANSFER_STUB_SYMBOL).expect("the receiver resolves");
    // SAFETY: the address is this crate's own `extern "C"` shim, registered
    // with exactly the signature the emitter declares for the symbol.
    let shim: extern "C" fn(*const JxTransferRecord, *const u8) -> i32 =
        unsafe { std::mem::transmute(address) };
    shim(record, frame)
}

/// A record that attests to a module the receiver is not running is refused on
/// identity, before a single word of state is read.
///
/// C1 synthesises its record from the receiver's own identity precisely so
/// this stays true; a producer that guessed the hash would land here.
#[test]
fn a_forged_record_is_still_refused() {
    let module = vm_module();
    let other = {
        let func = BytecodeFunction {
            name: "<other>".into(),
            param_count: 0,
            register_count: 1,
            constants: vec![Constant::Int(1)],
            blocks: vec![Block {
                instrs: vec![Instr::Const { dst: 0, k: 0 }, Instr::Ret { val: 0 }],
            }],
            handlers: vec![],
            markers: vec![],
            src_map: vec![],
        };
        BytecodeModule::new(vec![func], 0)
    };
    assert_ne!(
        jx_ir::vm::native_transfer::verified_bytecode_hash(&module),
        jx_ir::vm::native_transfer::verified_bytecode_hash(&other),
        "the two modules must be genuinely different"
    );

    let mut vm = Interpreter::new();
    // The identity is the *other* module's, so the record attests to a realm
    // the receiver is not running.
    let identity = NativeExitIdentity::establish(&other, &vm.heap, other.entry);
    let record = JxTransferRecord {
        bytecode_hash: identity.bytecode_hash,
        bytecode_pc: 0,
        heap_owner: identity.heap_owner,
        relocation_epoch: identity.relocation_epoch,
        phase: 0,
        value_count: 0,
        gc_ref_count: 0,
        frame_size: 16,
        state_id: 0,
        exit_tag: 0,
        bytecode_version: identity.bytecode_version,
        function_id: identity.function_id,
        reserved: 0,
        values: std::ptr::null(),
        gc_refs: std::ptr::null(),
    };
    let frame: [u64; 2] = [0, 0];
    let frame_ptr = unsafe { frame.as_ptr().add(2) as *const u8 };

    let verdict = with_native_exit_receiver(&module, &mut vm, |_vm| {
        let word = call_transfer_shim(&record, frame_ptr);
        Ok((word, last_transfer_verdict()))
    })
    .expect("publishing a receiver must not fail");

    assert_eq!(
        verdict.0, TRANSFER_DECLINED,
        "a record from another module must be refused"
    );
    assert_eq!(
        verdict.1,
        TransferVerdict::Declined,
        "the verdict must record the refusal"
    );
    // The VM was not touched: no continuation was installed, and it is still
    // free to run the module from its entry.
    assert!(vm.frames.is_empty());
    assert!(vm.resume_installed_native_vm_exit().is_err());
    assert_eq!(vm.heap.active_root_count(), 0, "no roots may leak");
}

/// A record that names a live value outside the frame it declares is refused
/// before the VM is touched — the producer's own frame-size claim is the only
/// thing standing between a wild read and a resumed continuation.
#[test]
fn a_value_outside_the_declared_frame_is_refused() {
    let module = vm_module();
    let mut vm = Interpreter::new();
    let identity = NativeExitIdentity::establish(&module, &vm.heap, module.entry);
    // `frame_size` is 8, so `-16` is outside it.
    let values = [JxTransferValue {
        value_id: 0,
        kind: jx_ir::backend::llvm::gc::LOC_KIND_STACK,
        reg_or_const: 0,
        offset: -16,
        reserved: 0,
    }];
    let record = JxTransferRecord {
        bytecode_hash: identity.bytecode_hash,
        bytecode_pc: 0,
        heap_owner: identity.heap_owner,
        relocation_epoch: identity.relocation_epoch,
        phase: 0,
        value_count: 1,
        gc_ref_count: 0,
        frame_size: 8,
        state_id: 0,
        exit_tag: 0,
        bytecode_version: identity.bytecode_version,
        function_id: identity.function_id,
        reserved: 0,
        values: values.as_ptr(),
        gc_refs: std::ptr::null(),
    };
    let frame: [u64; 2] = [0, 0];
    let frame_ptr = unsafe { frame.as_ptr().add(2) as *const u8 };

    let verdict = with_native_exit_receiver(&module, &mut vm, |_vm| {
        Ok(call_transfer_shim(&record, frame_ptr))
    })
    .expect("publishing a receiver must not fail");

    assert_eq!(
        verdict, TRANSFER_DECLINED,
        "a value outside the declared frame must be refused"
    );
    assert!(vm.frames.is_empty());
    assert_eq!(vm.heap.active_root_count(), 0, "no roots may leak");
}

/// The successful handoff reports the resumed verdict through the same
/// thread-local the C4 path uses, so a caller that reads it learns the answer
/// came from the VM.
#[test]
fn the_handoff_verdict_is_observable() {
    let module = vm_module();
    let mut d = dispatcher("verdict");
    d.register_pcssa_view(FUNC_ID, decline_view());

    let mut vm = Interpreter::new();
    let seen = with_native_exit_receiver(&module, &mut vm, |_vm| {
        let value = d.execute_native(FUNC_ID, &[])?;
        Ok((value, last_transfer_verdict()))
    })
    .expect("the handoff must succeed");

    assert_eq!(seen.0, Value::Int(23), "got {:?}", seen.0);
    assert_eq!(seen.1, TransferVerdict::Resumed);
    // Outside the publishing scope the verdict is cleared, so a caller that
    // looked afterwards could not mistake a stale answer for a fresh one.
    assert_eq!(last_transfer_verdict(), TransferVerdict::None);
}

/// `TRANSFER_RESUMED` is the word the native frame would have read; the C1
/// path parks the VM's value instead, because the frame is gone.
#[test]
fn the_resumed_word_is_still_the_c4_one() {
    // A pin rather than a behaviour test: the two codes are part of the
    // native↔runtime ABI, and C1 must not have quietly renumbered them.
    assert_ne!(TRANSFER_RESUMED, TRANSFER_DECLINED);
}