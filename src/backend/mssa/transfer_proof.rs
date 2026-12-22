//! Test-F proof: actual compiled Metal (LLVM) → observable print → an
//! unprovable exit → `jx_deopt_transfer` → a complete, receiver-valid
//! [`NativeVmExit`] → the existing JX-VM resumes at the exact bytecode
//! PC/phase, and the effect occurs exactly once.
//!
//! This is the executable half of the producer contract in
//! [`crate::backend::mssa::producer`]. The producer assembles a record from
//! facts; this module supplies those facts from a *real* compiled activation:
//!
//! 1. A tiny scalar function is lowered to genuine LLVM IR and executed by
//!    LLVM's own JIT engine (`create_jit_execution_engine`), not emulated.
//! 2. The emitted machine code performs one observable host print
//!    (`jx_proof_print_i64`, which counts and forwards to the real
//!    `jx_print_i64`), writes each live value into a dedicated stack spill,
//!    then reaches an exit it cannot prove and calls `jx_deopt_transfer`.
//! 3. `jx_deopt_transfer` reads the *actual* bits out of the live spill slots
//!    (while the native frame is still on the stack), computes each value's
//!    real FP-relative machine location, and hands the producer everything it
//!    needs. A record that cannot be proven is declined — never fabricated.
//! 4. The producer builds the [`NativeVmExit`]; the V2 evidence is attached;
//!    the existing receiver installs it and the VM resumes *after* the print,
//!    so the effect is never replayed.
//!
//! The whole path is scalar and single-activation by construction: no JS
//! object roots, no materialization, no caller frames, no pending finally.
//! Those remain blocked until the unified native heap lands (BASELINE C4).

use std::collections::{BTreeMap, BTreeSet};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, Ordering};

use inkwell::context::Context;
use inkwell::memory_buffer::MemoryBuffer;
use inkwell::targets::{InitializationConfig, Target};
use inkwell::OptimizationLevel;

use crate::backend::mssa::continuation::{ExitKind, ExitStateMap};
use crate::backend::mssa::producer::{
    build_native_vm_exit, ExitTransferInput, LiveMachineValue, MachineValuePayload,
};
use crate::backend::mssa::{MachineLoc, MInstId, StateId};
use crate::ir::pcssa::ids::ValueId;
use crate::reference::interpreter::Value;
use crate::vm::bytecode::{
    Block, BytecodeFunction, BytecodeModule, Constant, Handler, Marker, MarkerKind, Pc,
};
use crate::vm::interpreter::Interpreter;
use crate::vm::native_transfer::{
    verified_bytecode_hash, NativeResumePhase, NativeV2Location, NativeV2ProducerEvidence,
    NATIVE_V2_ABI_VERSION,
};
use crate::vm::opcodes::Instr;
use crate::vm::verify::verify_module;

/// Number of live VM registers the compiled proof snapshots (r0 and r1).
const PROOF_LIVE_SLOTS: usize = 2;
/// Machine tag: the location holds `undefined`.
const PROOF_TAG_UNDEFINED: u32 = 0;
/// Machine tag: the location holds a proven sign-extended i32 word.
const PROOF_TAG_INT: u32 = 1;
/// Machine tag: the location holds an IEEE-754 double, by exact bit pattern.
const PROOF_TAG_FLOAT: u32 = 2;
/// The deopt exit's state id (the exit the native region cannot prove).
const PROOF_STATE_ID: u32 = 71;
/// The MSSA instruction id of that exit.
const PROOF_EXIT_INST: u32 = 70;
/// The transfer-phase tag for an `AfterCall` resume.
const PROOF_PHASE_AFTER_CALL: u8 = 1;

/// How many times the observable print has run across the whole process.
///
/// The test-F proof asserts this is exactly `1`: the compiled machine code
/// prints once, the VM resumes *after* the call and never re-prints.
pub static PROOF_PRINT_COUNT: AtomicU64 = AtomicU64::new(0);

/// Machine layout of one real spill, C/LLVM-ABI fixed and independently
/// asserted at the FFI edge. The value is read from the executed code's
/// actual stack slot, never reconstructed from a compiler constant.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ProofTransferSlot {
    /// The VM register this slot reconciles into.
    pub vm_reg: u32,
    /// One of the `PROOF_TAG_*` tags naming the payload's representation.
    pub tag: u32,
    /// The bits the emitted code copied out of the live spill (cross-checked).
    pub bits: u64,
    /// Address of the *actual* native spill slot, valid only while the
    /// compiled frame that owns it is still on the stack.
    pub slot: *const u64,
}
const _: () = assert!(std::mem::size_of::<ProofTransferSlot>() == 24);

/// The counted, observable print the compiled code performs.
///
/// It increments [`PROOF_PRINT_COUNT`] and forwards to the real host print so
/// the effect is genuinely observable, then returns a defined machine word so
/// the call-result register carries a proven value rather than `undefined`.
extern "sysv64" fn jx_proof_print_i64(v: i64) -> i64 {
    PROOF_PRINT_COUNT.fetch_add(1, Ordering::SeqCst);
    crate::backend::x86_64::jx_print_i64(v);
    0
}

/// Everything the transfer entry needs that is fixed at compile time. The
/// per-exit *values* are read from the live machine frame at run time.
struct ProofTransferContext<'a> {
    vm: &'a mut Interpreter,
    module: &'a BytecodeModule,
    artifact_hash: [u8; 8 * 4],
    module_hash: [u8; 8 * 4],
    bytecode_version: u32,
    function_id: u32,
    resume_pc: Pc,
    phase: NativeResumePhase,
    state_id: StateId,
    exit_inst: MInstId,
    handlers: Vec<Handler>,
    register_count: usize,
    transfer_calls: u32,
    result: Result<(), String>,
}

/// The `jx_deopt_transfer` symbol: called by genuinely compiled machine code
/// while its frame is alive. Reads the actual live spills, assembles the full
/// continuation record through the producer, and installs it on the VM.
///
/// Returns `1` only when the receiver accepted the transfer; `0` declines
/// (recorded as an error) and leaves the generic path as the only exit.
extern "C" fn jx_deopt_transfer(
    ctx: *mut std::ffi::c_void,
    frame_ptr: *const u8,
    hash_ptr: *const u8,
    slots: *const ProofTransferSlot,
    count: u32,
) -> i32 {
    let rc = catch_unwind(AssertUnwindSafe(|| {
        if ctx.is_null() || frame_ptr.is_null() || hash_ptr.is_null() || slots.is_null() {
            return 0;
        }
        // SAFETY: the pointer is the `&mut ProofTransferContext` the caller
        // passed; it is uniquely borrowed for the duration of this call.
        let ctx = unsafe { &mut *(ctx as *mut ProofTransferContext<'_>) };
        ctx.transfer_calls += 1;
        if ctx.transfer_calls != 1 {
            ctx.result = Err("compiled proof transfer executed more than once".into());
            return 0;
        }
        ctx.result = decode_and_install(ctx, frame_ptr, hash_ptr, slots, count);
        if ctx.result.is_ok() {
            1
        } else {
            0
        }
    }));
    rc.unwrap_or(0)
}

/// Read the real machine state and install the resulting continuation.
#[allow(clippy::too_many_arguments)]
fn decode_and_install(
    ctx: &mut ProofTransferContext<'_>,
    frame_ptr: *const u8,
    hash_ptr: *const u8,
    slots: *const ProofTransferSlot,
    count: u32,
) -> Result<(), String> {
    // The emitted code attests to the exact module it was compiled for.
    let emitted_hash: [u8; 32] = unsafe {
        std::slice::from_raw_parts(hash_ptr, 32)
            .try_into()
            .map_err(|_| "compiled proof hash slice is not 32 bytes".to_string())?
    };
    if emitted_hash != ctx.module_hash {
        return Err("compiled proof code attests to a different bytecode module".into());
    }
    if count as usize != PROOF_LIVE_SLOTS {
        return Err("compiled proof live-slot count does not match the exit".into());
    }

    let frame_address = frame_ptr as usize as i64;
    let mut live: Vec<LiveMachineValue> = Vec::with_capacity(PROOF_LIVE_SLOTS);
    let mut value_to_register: BTreeMap<ValueId, u32> = BTreeMap::new();
    let mut value_locations: BTreeMap<ValueId, MachineLoc> = BTreeMap::new();
    let mut final_locations: BTreeMap<ValueId, NativeV2Location> = BTreeMap::new();
    let mut seen_regs: BTreeSet<u32> = BTreeSet::new();
    let mut max_span = 0i64;

    for i in 0..PROOF_LIVE_SLOTS {
        // SAFETY: `count == PROOF_LIVE_SLOTS` and every slot originates in the
        // compiler-emitted stack array; the pointer range is validated before
        // the separate live-spill pointer is dereferenced.
        let slot = unsafe { slots.add(i).read_unaligned() };
        if !seen_regs.insert(slot.vm_reg) || slot.vm_reg as usize != i || slot.slot.is_null() {
            return Err("compiled proof missing/duplicate/out-of-order live VM slot".into());
        }
        let offset = (slot.slot as usize as i64)
            .checked_sub(frame_address)
            .ok_or("compiled proof invalid frame-pointer subtraction")?;
        if offset >= 0 || offset % 8 != 0 {
            return Err("compiled proof physical spill is not FP-relative/aligned".into());
        }
        max_span = max_span.max(-offset);
        // The value is the *actual* word in the executed frame's spill slot,
        // read while that frame still exists — not the snapshot copy.
        let runtime_bits = unsafe { slot.slot.read_volatile() };
        if runtime_bits != slot.bits {
            return Err("compiled proof live spill contradicts the produced snapshot".into());
        }
        let payload = match slot.tag {
            PROOF_TAG_INT => MachineValuePayload::Int64(runtime_bits),
            PROOF_TAG_FLOAT => MachineValuePayload::Float64(runtime_bits),
            PROOF_TAG_UNDEFINED if runtime_bits == 0 => MachineValuePayload::Undefined,
            _ => return Err("compiled proof malformed scalar tag or value bits".into()),
        };
        let id = ValueId(slot.vm_reg);
        let off = i32::try_from(offset).map_err(|_| "proof FP offset cannot fit i32".to_string())?;
        let loc = MachineLoc::stack(off);
        value_locations.insert(id, loc);
        final_locations.insert(id, NativeV2Location::Stack(off));
        value_to_register.insert(id, slot.vm_reg);
        live.push(LiveMachineValue {
            value_id: id,
            loc,
            payload,
        });
    }

    // A frame span that comfortably covers every live spill plus the snapshot
    // array and saved registers; the receiver only requires it to bound them.
    let frame_size =
        u32::try_from(max_span + 64).map_err(|_| "proof machine frame span overflow".to_string())?;

    // The VM register file the frame resumes in: the two live registers take
    // their reconciled values, every other register stays `undefined`.
    let mut frame_regs = vec![Value::Undefined; ctx.register_count];
    for lv in &live {
        let reg = value_to_register[&lv.value_id] as usize;
        if let Some(slot) = frame_regs.get_mut(reg) {
            *slot = lv.payload.to_value();
        }
    }

    let exit_map = ExitStateMap {
        exit: ctx.exit_inst,
        kind: ExitKind::Deopt(ctx.state_id),
        state_id: ctx.state_id,
        bytecode_pc: ctx.resume_pc.to_u64(),
        transfer_phase: PROOF_PHASE_AFTER_CALL,
        value_locations,
        gc_ref_locations: BTreeMap::new(),
        unresolved: Vec::new(),
        frame_size,
    };

    let input = ExitTransferInput {
        function_id: ctx.function_id,
        exit_map,
        phase: ctx.phase.clone(),
        resume_pc: ctx.resume_pc,
        frame_regs,
        handlers: ctx.handlers.clone(),
        live,
        value_to_register,
        // The compiled region already performed the observable print.
        already_printed: true,
        heap_owner: ctx.vm.heap.owner_id(),
        relocation_epoch: ctx.vm.heap.relocation_epoch(),
        bytecode_version: ctx.bytecode_version,
        bytecode_hash: ctx.module_hash,
        realm_global: None,
        pending_finally: vec![None],
        materialized: Vec::new(),
    };

    let exit = build_native_vm_exit(&mut ctx.vm.heap, &input)
        .map_err(|decline| format!("compiled proof producer declined: {decline}"))?;

    let evidence = NativeV2ProducerEvidence {
        abi_version: NATIVE_V2_ABI_VERSION,
        artifact_hash: ctx.artifact_hash,
        bytecode_hash: ctx.module_hash,
        function_id: ctx.function_id,
        resume_pc: ctx.resume_pc,
        resume_phase: ctx.phase.clone(),
        final_locations,
        physical_roots: Vec::new(),
        realm_id: 0,
    };
    // A scalar producer owns no physical GC handles; the empty native heap is
    // exactly what the V2 gate demands for a root-free machine frame.
    let scalar_physical = crate::runtime::heap::Heap::new();
    ctx.vm.install_native_vm_exit_v2(
        ctx.module,
        exit,
        evidence,
        ctx.artifact_hash,
        &scalar_physical,
    )
}

/// A compiled, executable proof region plus the bytecode it transfers into.
pub struct ProofTransferRegion {
    llvm_ir: String,
    artifact_hash: [u8; 32],
    module_hash: [u8; 32],
    /// The hash the emitted machine code attests to. Equal to `module_hash`
    /// for an honest region; deliberately different for the adversarial
    /// region, which must be declined by the receiver rather than trusted.
    attested_hash: [u8; 32],
    bytecode_version: u32,
    function_id: u32,
    resume_pc: Pc,
    call_origin: Pc,
    state_id: StateId,
    exit_inst: MInstId,
    register_count: usize,
}

impl ProofTransferRegion {
    /// Build the bytecode module and its compiled Metal region together, so
    /// the two can never disagree about PCs, registers, or the printed value.
    ///
    /// The bytecode is: `r0 = print_value`, `r2 = undefined` (an inert callee
    /// placeholder so the frame verifies), `r1 = print(r0)` (the observable
    /// call), `return r0`. The native region performs the print and transfers
    /// at the `AfterCall` boundary, so the VM resumes at `return r0`.
    pub fn build(print_value: i64) -> (BytecodeModule, ProofTransferRegion) {
        Self::build_inner(print_value, None)
    }

    /// The adversarial twin of [`Self::build`]: identical bytecode and
    /// identical compiled code, except the emitted machine code attests to a
    /// bytecode hash it was never compiled for. The receiver must refuse the
    /// transfer outright — a producer may never vouch for state it cannot
    /// prove, and must decline instead of fabricating a record.
    pub fn build_with_lying_attestation(
        print_value: i64,
    ) -> (BytecodeModule, ProofTransferRegion) {
        Self::build_inner(print_value, Some(true))
    }

    fn build_inner(
        print_value: i64,
        lie: Option<bool>,
    ) -> (BytecodeModule, ProofTransferRegion) {
        let constants = vec![Constant::Int(print_value), Constant::Undefined];
        let instrs = vec![
            Instr::Const { dst: 0, k: 0 },
            Instr::Const { dst: 2, k: 1 },
            Instr::Call {
                dst: 1,
                callee: 2,
                args: vec![0],
            },
            Instr::Ret { val: 0 },
        ];
        let register_count = 3u32;
        let markers = instrs
            .iter()
            .enumerate()
            .flat_map(|(index, inst)| {
                let op = inst.opcode();
                let pc = Pc::new(0, index as u32);
                let mut markers = Vec::new();
                if op.may_allocate() {
                    markers.push(Marker { pc, kind: MarkerKind::Alloc });
                }
                if op.may_call() {
                    markers.push(Marker { pc, kind: MarkerKind::Call });
                }
                if op.is_safepoint() {
                    markers.push(Marker { pc, kind: MarkerKind::Safepoint });
                }
                markers
            })
            .collect();
        let module = BytecodeModule::new(
            vec![BytecodeFunction {
                name: "<proof>".into(),
                param_count: 0,
                register_count,
                constants,
                blocks: vec![Block { instrs }],
                handlers: vec![],
                markers,
                src_map: vec![],
            }],
            0,
        );
        // A region that cannot describe verified bytecode is not a region.
        debug_assert!(verify_module(&module).is_ok());

        let module_hash = verified_bytecode_hash(&module);
        // An honest region attests to exactly the module it was compiled for.
        let attested_hash = match lie {
            Some(true) => {
                let mut lying = module_hash;
                lying[0] ^= 0x5a;
                lying
            }
            _ => module_hash,
        };
        let resume_pc = Pc::new(0, 3);
        let call_origin = Pc::new(0, 2);
        let ir = emit_proof_ir(print_value, &attested_hash);
        let artifact_hash = *blake3::hash(ir.as_bytes()).as_bytes();
        let region = ProofTransferRegion {
            llvm_ir: ir,
            artifact_hash,
            module_hash,
            attested_hash,
            bytecode_version: module.version,
            function_id: module.entry,
            resume_pc,
            call_origin,
            state_id: StateId(PROOF_STATE_ID),
            exit_inst: MInstId(PROOF_EXIT_INST),
            register_count: register_count as usize,
        };
        (module, region)
    }

    /// Hash of the verified, installed LLVM module input the JIT is built from.
    pub fn installed_artifact_hash(&self) -> [u8; 32] {
        self.artifact_hash
    }

    /// The bytecode hash the emitted machine code attests to. For an honest
    /// region this equals the module's own verified hash.
    pub fn attested_bytecode_hash(&self) -> [u8; 32] {
        self.attested_hash
    }

    /// The emitted LLVM IR (for tests that assert the shape of the proof).
    pub fn llvm_ir(&self) -> &str {
        &self.llvm_ir
    }

    /// Execute the compiled region and transfer into the VM.
    ///
    /// The machine code runs first and performs the print; only then does it
    /// call `jx_deopt_transfer`, which installs the continuation. The VM is
    /// resumed afterwards, from the exact recorded PC, so the print is never
    /// replayed.
    pub fn run_and_resume(
        &self,
        module: &BytecodeModule,
        vm: &mut Interpreter,
    ) -> Result<Value, String> {
        if self.module_hash != verified_bytecode_hash(module)
            || module.version != self.bytecode_version
            || self.function_id != module.entry
        {
            return Err("compiled proof installed module identity changed".into());
        }
        if !vm.frames.is_empty() || vm.global_env.is_some() || !vm.realms.is_empty() {
            return Err("compiled proof scalar entry cannot copy live or foreign VM activations".into());
        }
        // Same root census as the moving VM collector. A scalar producer owns
        // no JS object stackmap, so refuse every object-bearing entry before
        // the first machine instruction runs.
        let roots = vm.pin_all_roots_before_native()?;
        if !roots.semantic_receipts(&vm.heap)?.is_empty()
            || !roots.physical_receipts().is_empty()
        {
            roots.release(&mut vm.heap)?;
            return Err("compiled proof scalar entry rejects live JavaScript references".into());
        }
        roots.validate(&mut vm.heap)?;

        Target::initialize_native(&InitializationConfig::default())
            .map_err(|s| format!("cannot initialize LLVM native target: {s}"))?;
        let llvm_ctx = Context::create();
        let buf = MemoryBuffer::create_from_memory_range_copy(self.llvm_ir.as_bytes(), "jx_proof_metal");
        let llvm_module = llvm_ctx
            .create_module_from_ir(buf)
            .map_err(|e| format!("LLVM proof parser rejected emitted module: {e}"))?;
        llvm_module
            .verify()
            .map_err(|e| format!("LLVM proof verifier rejected emitted module: {e}"))?;
        let transfer_sink = llvm_module
            .get_function("jx_deopt_transfer")
            .ok_or("compiled proof transfer sink missing")?;
        let print_sink = llvm_module
            .get_function("jx_proof_print_i64")
            .ok_or("compiled proof print sink missing")?;
        let engine = llvm_module
            .create_jit_execution_engine(OptimizationLevel::None)
            .map_err(|e| format!("compiled proof executable JIT failed: {e}"))?;
        // Resolve the host symbols to the Rust functions above by address.
        engine.add_global_mapping(&transfer_sink, jx_deopt_transfer as usize);
        engine.add_global_mapping(&print_sink, jx_proof_print_i64 as usize);
        type NativeEntry = unsafe extern "C" fn(*mut std::ffi::c_void) -> i32;
        let entry = unsafe { engine.get_function::<NativeEntry>("jx_proof_metal_entry") }
            .map_err(|e| format!("compiled proof native entry unresolved: {e}"))?;

        let handlers = module
            .functions
            .get(self.function_id as usize)
            .map(|f| f.handlers.clone())
            .unwrap_or_default();
        let mut ctx = ProofTransferContext {
            vm,
            module,
            artifact_hash: self.artifact_hash,
            module_hash: self.module_hash,
            bytecode_version: self.bytecode_version,
            function_id: self.function_id,
            resume_pc: self.resume_pc,
            phase: NativeResumePhase::AfterCall {
                origin: self.call_origin,
            },
            state_id: self.state_id,
            exit_inst: self.exit_inst,
            handlers,
            register_count: self.register_count,
            transfer_calls: 0,
            result: Err("compiled proof never called the VM receiver".into()),
        };
        // Mark native execution observed before the first machine instruction:
        // even a bad/absent callback cannot authorize a replay.
        ctx.vm.forbid_native_replay_after_entry();
        let status = unsafe { entry.call((&mut ctx as *mut ProofTransferContext).cast()) };
        // A status of 0 with exactly one transfer call is a *decline*: the
        // compiled code reached the exit and the receiver refused the record.
        // Propagate that reason instead of hiding it behind a status code.
        let mut result =
            std::mem::replace(&mut ctx.result, Err("compiled proof produced no result".into()));
        if !(status == 1 && ctx.transfer_calls == 1) {
            result = if status == 0 && ctx.transfer_calls == 1 {
                match result {
                    Err(cause) => Err(format!(
                        "compiled proof receiver declined the executed state: {cause}"
                    )),
                    Ok(()) => Err(
                        "compiled proof native status=0 despite an accepted transfer".to_string()
                    ),
                }
            } else {
                Err(format!(
                    "compiled proof native transfer failed: status={status}, calls={}",
                    ctx.transfer_calls
                ))
            };
        }
        let clean = roots.release(&mut ctx.vm.heap);
        clean?;
        result?;
        ctx.vm.resume_installed_native_vm_exit()
    }
}

/// Emit the LLVM IR for the compiled proof function.
fn emit_proof_ir(print_value: i64, module_hash: &[u8; 32]) -> String {
    let hash_vals = module_hash
        .iter()
        .map(|b| format!("i8 {b}"))
        .collect::<Vec<_>>()
        .join(", ");
    let n = PROOF_LIVE_SLOTS;
    let mut ir = String::new();
    ir.push_str("; JX-Metal transfer proof: actual compiled Metal -> JX-VM continuation (BASELINE C4)\n");
    ir.push_str("target triple = \"x86_64-pc-linux-gnu\"\n");
    ir.push_str("%ProofSlot = type { i32, i32, i64, ptr }\n");
    ir.push_str(&format!(
        "@jx_proof_bytecode_hash = private constant [32 x i8] [{hash_vals}], align 1\n"
    ));
    ir.push_str("declare ptr @llvm.frameaddress(i32 immarg)\n");
    ir.push_str("declare i64 @jx_proof_print_i64(i64)\n");
    ir.push_str("declare i32 @jx_deopt_transfer(ptr, ptr, ptr, ptr, i32)\n");
    ir.push_str("define i32 @jx_proof_metal_entry(ptr %hostctx) #0 {\n");
    ir.push_str("entry:\n");
    // One dedicated stack spill per live VM register.
    ir.push_str("  %s0 = alloca i64, align 8\n");
    ir.push_str("  %s1 = alloca i64, align 8\n");
    // r0 = print_value; the observable print consumes it and yields r1.
    ir.push_str(&format!("  store volatile i64 {print_value}, ptr %s0, align 8\n"));
    ir.push_str("  %a0 = load volatile i64, ptr %s0, align 8\n");
    ir.push_str("  %printed = call i64 @jx_proof_print_i64(i64 %a0)\n");
    ir.push_str("  store volatile i64 %printed, ptr %s1, align 8\n");
    // The snapshot array the transfer entry reads while the frame is alive.
    ir.push_str(&format!("  %snap = alloca [{n} x %ProofSlot], align 8\n"));
    ir.push_str(&emit_proof_slot(0, 0, PROOF_TAG_INT, "%s0", n));
    ir.push_str(&emit_proof_slot(1, 1, PROOF_TAG_INT, "%s1", n));
    ir.push_str("  %fp = call ptr @llvm.frameaddress(i32 0)\n");
    ir.push_str(&format!(
        "  %wstart = getelementptr inbounds [{n} x %ProofSlot], ptr %snap, i32 0, i32 0\n"
    ));
    ir.push_str(&format!(
        "  %accepted = call i32 @jx_deopt_transfer(ptr %hostctx, ptr %fp, ptr @jx_proof_bytecode_hash, ptr %wstart, i32 {n})\n"
    ));
    ir.push_str("  ret i32 %accepted\n");
    ir.push_str("}\n");
    ir.push_str("attributes #0 = { noinline optnone \"frame-pointer\"=\"all\" }\n");
    ir
}

/// Emit the snapshot stores for one live spill into the transfer array.
fn emit_proof_slot(idx: usize, vm_reg: u32, tag: u32, slot: &str, n: usize) -> String {
    let mut s = String::new();
    s.push_str(&format!(
        "  %w{idx} = getelementptr inbounds [{n} x %ProofSlot], ptr %snap, i32 0, i32 {idx}\n"
    ));
    s.push_str(&format!(
        "  %w{idx}r = getelementptr inbounds %ProofSlot, ptr %w{idx}, i32 0, i32 0\n"
    ));
    s.push_str(&format!("  store i32 {vm_reg}, ptr %w{idx}r, align 4\n"));
    s.push_str(&format!(
        "  %w{idx}t = getelementptr inbounds %ProofSlot, ptr %w{idx}, i32 0, i32 1\n"
    ));
    s.push_str(&format!("  store i32 {tag}, ptr %w{idx}t, align 4\n"));
    s.push_str(&format!("  %b{idx} = load volatile i64, ptr {slot}, align 8\n"));
    s.push_str(&format!(
        "  %w{idx}b = getelementptr inbounds %ProofSlot, ptr %w{idx}, i32 0, i32 2\n"
    ));
    s.push_str(&format!("  store i64 %b{idx}, ptr %w{idx}b, align 8\n"));
    s.push_str(&format!(
        "  %w{idx}p = getelementptr inbounds %ProofSlot, ptr %w{idx}, i32 0, i32 3\n"
    ));
    s.push_str(&format!("  store ptr {slot}, ptr %w{idx}p, align 8\n"));
    s
}