//! Round 53: VM receiver for *already executed* native regions.
//!
//! This is not a third interpreter and does not re-run source. The runtime
//! receives the real VM Frame shape, a reconciled C4 machine-value map and
//! canonical-heap root receipts. Missing evidence is a rejection, not a
//! fabricated value or a fallback from script entry. The current Metal wire
//! symbol does NOT yet furnish this contract; callers must use the typed API
//! after the Metal owner extends the producer.
use std::collections::{BTreeMap, BTreeSet};

use crate::backend::mssa::continuation::{ExitKind, ExitStateMap};
use crate::backend::mssa::{LocKind, MInstId, MachineLoc, RegClass, StateId};
use crate::ir::pcssa::ids::ValueId;
use crate::reference::interpreter::{ObjectRef, Value};
use crate::runtime::value::{CanonicalRoot, Heap};
use crate::vm::bytecode::{BytecodeModule, Pc};
use crate::vm::exceptions::Completion;
use crate::vm::interpreter::Frame;
use crate::vm::opcodes::{BlockId, Reg};
use crate::vm::verify::verify_module;

/// The effect boundary is part of the ABI: the next bytecode instruction is
/// NEVER the same instruction that has already called a guest callback.
#[derive(Debug, Clone, PartialEq)]
pub enum NativeResumePhase {
    BeforeInstruction,
    AfterCall {
        origin: Pc,
    },
    /// The throwing instruction has already run; propagate the original
    /// exception value through the VM's own handler/finally machinery.
    Throw {
        origin: Pc,
        value: Value,
    },
    /// Handler Catch has been selected by the producer. No second throw.
    HandlerEntry,
}

/// State of a return/break/continue/throw suspended in an existing finally.
/// This is transformed into the interpreter's existing PendingUnwind, not a
/// replacement exception stack.
#[derive(Debug, Clone, PartialEq)]
pub struct NativePendingCompletion {
    pub completion: Completion,
    pub value: Option<Value>,
    pub resume_pc: Option<Pc>,
    pub target: Option<BlockId>,
}

/// Already-materialized identity proof for an object virtualized by Metal.
/// No allocation is allowed here: materialization must be completed by the
/// producer in the SAME heap before the transfer becomes visible.
#[derive(Debug, Clone, PartialEq)]
pub struct NativeMaterializedIdentity {
    pub allocation_id: u64,
    pub object: ObjectRef,
    pub shape_id: u32,
    pub fields: Vec<Value>,
}

/// Typed, owned receive-side state. ValueIds are *not* VM registers: the
/// producer must explicitly reconcile every SSA live value to a bytecode
/// register and provide its actual runtime Value. A location descriptor is
/// not a value, and a numeric ObjectRef is not a moving-GC root.
#[derive(Debug, Clone)]
pub struct NativeVmExit {
    pub bytecode_version: u32,
    pub bytecode_hash: [u8; 32],
    pub heap_owner: u64,
    pub relocation_epoch: u64,
    pub function_id: u32,
    pub exit_map: ExitStateMap,
    pub phase: NativeResumePhase,
    pub frames: Vec<Frame>,
    pub pending_finally: Vec<Option<NativePendingCompletion>>,
    pub machine_values: BTreeMap<ValueId, Value>,
    pub value_to_register: BTreeMap<ValueId, Reg>,
    pub canonical_roots: Vec<(ObjectRef, CanonicalRoot)>,
    pub materialized: Vec<NativeMaterializedIdentity>,
    pub realm_global: Option<Value>,
    pub already_printed: bool,
    /// No resource is permitted to be released on a guess. The current
    /// native producer has no enforceable lease-relinquishment record.
    pub active_leases: Vec<u64>,
    /// The native producer must have rechecked all relevant guards before
    /// delivering this state. Nonempty lists are refused until a concrete
    /// guard-witness record is added to the ABI.
    pub unresolved_guards: Vec<String>,
}

/// Keep bytecode identity independent of a guessed function name or PC.
pub fn verified_bytecode_hash(module: &BytecodeModule) -> [u8; 32] {
    *blake3::hash(&module.encode()).as_bytes()
}

/// Compare reconstructed VM values as *exact machine state*, not using
/// Rust f64 PartialEq or JavaScript loose/SameValueZero equality. In
/// particular, NaN with the same payload must transfer, while +0 and -0
/// (and different NaN payloads) must never be silently interchanged.
/// Bound receiver chains are inspected without recursive stack growth.
fn same_transfer_value(left: &Value, right: &Value) -> bool {
    let (mut left, mut right) = (left, right);
    loop {
        match (left, right) {
            (Value::Float(a), Value::Float(b))
            | (Value::Number(a), Value::Number(b)) => return a.to_bits() == b.to_bits(),
            (
                Value::BuiltinMethod { receiver: a, method: am },
                Value::BuiltinMethod { receiver: b, method: bm },
            ) if am == bm => {
                left = a;
                right = b;
            }
            _ => return left == right,
        }
    }
}

fn same_transfer_phase(left: &NativeResumePhase, right: &NativeResumePhase) -> bool {
    match (left, right) {
        (
            NativeResumePhase::Throw { origin: left_pc, value: left_value },
            NativeResumePhase::Throw { origin: right_pc, value: right_value },
        ) => left_pc == right_pc && same_transfer_value(left_value, right_value),
        _ => left == right,
    }
}

fn error(reason: &str) -> String {
    format!("native-to-VM continuation rejected: {reason}")
}

/// Validate all state BEFORE mutating any interpreter or releasing root
/// leases. The caller must additionally check interpreter idleness.
pub fn validate_native_vm_exit(
    state: &NativeVmExit,
    module: &BytecodeModule,
    heap: &Heap,
    current_global: &Option<Value>,
) -> Result<(), String> {
    if module.version != state.bytecode_version
        || verified_bytecode_hash(module) != state.bytecode_hash
    {
        return Err(error(
            "bytecode version or complete module identity mismatch",
        ));
    }
    verify_module(module).map_err(|e| error(&format!("unverified bytecode: {e:?}")))?;
    if heap.owner_id() != state.heap_owner || heap.relocation_epoch() != state.relocation_epoch {
        return Err(error("foreign heap or stale moving-GC epoch"));
    }
    if !matches!((current_global, &state.realm_global), (None, None))
        && !matches!((current_global, &state.realm_global), (Some(a), Some(b)) if same_transfer_value(a,b)) {
        return Err(error("realm/global-environment identity mismatch"));
    }
    if !state.active_leases.is_empty() || !state.unresolved_guards.is_empty() {
        return Err(error("unreleased lease or unverified native dependency"));
    }
    if state.frames.is_empty() || state.frames.len() != state.pending_finally.len() {
        return Err(error("missing frame or finally-stack coverage"));
    }
    let top = state
        .frames
        .last()
        .ok_or_else(|| error("missing top frame"))?;
    if top.func != state.function_id
        || state.exit_map.bytecode_pc != top.pc.to_u64()
        || !state.exit_map.transfers_to_vm()
        || !state.exit_map.unresolved.is_empty()
        || state.exit_map.frame_size == 0
    {
        return Err(error(
            "function, bytecode PC, exit type or live-state map mismatch",
        ));
    }
    let phase = match &state.phase {
        NativeResumePhase::BeforeInstruction => 0,
        NativeResumePhase::AfterCall { origin } => {
            if origin.block != top.pc.block || origin.offset.checked_add(1) != Some(top.pc.offset) {
                return Err(error("after-call PC replays or skips the observable call"));
            }
            let bf = module
                .functions
                .get(top.func as usize)
                .ok_or_else(|| error("unknown function"))?;
            let instr = bf
                .instr_at(*origin)
                .ok_or_else(|| error("missing after-call instruction"))?;
            if !instr.opcode().may_call() {
                return Err(error("after-call origin does not call user/host code"));
            }
            // A call-result register must be in the final machine map even
            // when its correct JS value is Undefined. Otherwise a stale
            // register could be consumed as though the callback returned.
            let result = match instr {
                crate::vm::opcodes::Instr::Call { dst, .. }
                | crate::vm::opcodes::Instr::CallThis { dst, .. }
                | crate::vm::opcodes::Instr::CallMethod { dst, .. }
                | crate::vm::opcodes::Instr::CallSpread { dst, .. }
                | crate::vm::opcodes::Instr::CallMethodSpread { dst, .. }
                | crate::vm::opcodes::Instr::New { dst, .. }
                | crate::vm::opcodes::Instr::NewSpread { dst, .. }
                | crate::vm::opcodes::Instr::SuperCall { dst, .. }
                | crate::vm::opcodes::Instr::SuperMethodCall { dst, .. } => Some(*dst),
                _ => None,
            };
            if let Some(result) = result {
                if !state.value_to_register.values().any(|r| *r == result) {
                    return Err(error(
                        "completed guest-call result register is not in final StateMap",
                    ));
                }
            }
            1
        }
        NativeResumePhase::Throw { origin, .. } => {
            if *origin != top.pc {
                return Err(error("exception origin PC mismatch"));
            }
            let bf = module
                .functions
                .get(top.func as usize)
                .ok_or_else(|| error("unknown throwing function"))?;
            if !bf.instr_at(*origin).is_some_and(|i| i.opcode().may_throw()) {
                return Err(error("exception origin cannot throw"));
            }
            2
        }
        NativeResumePhase::HandlerEntry => {
            if !matches!(
                module
                    .functions
                    .get(top.func as usize)
                    .and_then(|bf| bf.instr_at(top.pc)),
                Some(crate::vm::opcodes::Instr::Catch { .. })
            ) || top.pending.is_none()
            {
                return Err(error("handler entry missing Catch or pending exception"));
            }
            2
        }
    };
    if state.exit_map.transfer_phase != phase {
        return Err(error("incorrect effect/exception transfer phase"));
    }
    match (&state.phase, &state.exit_map.kind) {
        (
            NativeResumePhase::Throw { .. } | NativeResumePhase::HandlerEntry,
            ExitKind::Exception,
        ) => {}
        (
            NativeResumePhase::BeforeInstruction | NativeResumePhase::AfterCall { .. },
            ExitKind::Trap(_),
        ) => {}
        (
            NativeResumePhase::BeforeInstruction | NativeResumePhase::AfterCall { .. },
            ExitKind::Deopt(id),
        ) if *id == state.exit_map.state_id => {}
        _ => return Err(error("native exit kind contradicts VM resume phase")),
    }
    for (f, pending) in state.frames.iter().zip(&state.pending_finally) {
        let bf = module
            .functions
            .get(f.func as usize)
            .ok_or_else(|| error("unknown activation function"))?;
        if f.regs.len() != bf.register_count as usize
            || f.handlers != bf.handlers
            || bf.instr_at(f.pc).is_none()
        {
            return Err(error(
                "invalid activation registers, handler table or bytecode PC",
            ));
        }
        if let Some(p) = pending {
            if p.resume_pc.is_some_and(|pc| bf.instr_at(pc).is_none())
                || p.target.is_some_and(|b| b as usize >= bf.blocks.len())
            {
                return Err(error("invalid pending finally target"));
            }
            if matches!(p.completion, Completion::Throw | Completion::Return) && p.value.is_none() {
                return Err(error("abrupt completion missing value"));
            }
        }
    }
    let ids: BTreeSet<ValueId> = state.exit_map.value_locations.keys().copied().collect();
    if ids != state.machine_values.keys().copied().collect()
        || ids != state.value_to_register.keys().copied().collect()
    {
        return Err(error("C4 locations, values and VM-register mapping differ"));
    }
    let mut seen_regs = BTreeSet::new();
    let mut seen_machine_locations: BTreeMap<MachineLoc, Value> = BTreeMap::new();
    for (id, loc) in &state.exit_map.value_locations {
        match loc.kind {
            LocKind::Reg if loc.reg.is_some() && loc.offset.is_none() => {}
            LocKind::Stack
                if loc.reg.is_none()
                    && loc.offset.is_some_and(|x| {
                        x < 0 && (x as i64) >= -(state.exit_map.frame_size as i64) && x % 8 == 0
                    }) => {}
            LocKind::Const if loc.reg.is_none() && loc.offset.is_none() => {}
            _ => return Err(error("invalid final machine register/stack location")),
        }
        let r = *state
            .value_to_register
            .get(id)
            .ok_or_else(|| error("missing register mapping"))?;
        let value = state
            .machine_values
            .get(id)
            .ok_or_else(|| error("missing materialized value"))?;
        if let Some(previous) = seen_machine_locations.insert(*loc, value.clone()) {
            if !same_transfer_value(&previous, value) {
                return Err(error(
                    "two simultaneous live values claim one incompatible machine location",
                ));
            }
        }
        if !seen_regs.insert(r) || !top.regs.get(r as usize).is_some_and(|actual| same_transfer_value(actual, value)) {
            return Err(error("duplicate, missing or differing VM register value"));
        }
    }
    // A conservative full-state receiver. Until the producer declares a
    // proven liveness certificate for omitted registers, every defined
    // register must have a final machine value.
    for (r, value) in top.regs.iter().enumerate() {
        if !matches!(value, Value::Undefined) && !seen_regs.contains(&(r as u32)) {
            return Err(error("live VM register has no final machine location"));
        }
    }
    for (id, loc) in &state.exit_map.gc_ref_locations {
        let orig = state
            .exit_map
            .value_locations
            .get(id)
            .ok_or_else(|| error("GC reference missing from canonical live-value map"))?;
        if orig != loc
            || !matches!(loc.kind, LocKind::Reg | LocKind::Stack)
            || matches!(loc.kind, LocKind::Reg) && loc.reg != Some(RegClass::Gpr)
        {
            return Err(error(
                "GC reference has missing, conflicting or untraceable location",
            ));
        }
        let value = state
            .machine_values
            .get(id)
            .ok_or_else(|| error("unmapped GC reference"))?;
        let mut count = 0;
        value.visit_object_refs(&mut |_| count += 1);
        if count == 0 {
            return Err(error("non-reference marked as native GC root"));
        }
    }
    for (id, value) in &state.machine_values {
        let mut count = 0;
        value.visit_object_refs(&mut |_| count += 1);
        if count > 0 && !state.exit_map.gc_ref_locations.contains_key(id) {
            return Err(error("live pointer omitted from machine GC root map"));
        }
    }
    let mut needed = BTreeSet::new();
    for f in &state.frames {
        needed.extend(f.gc_roots().into_iter().map(|o| o.0));
    }
    for p in state.pending_finally.iter().flatten() {
        if let Some(v) = &p.value {
            v.visit_object_refs(&mut |o| {
                needed.insert(o.0);
            });
        }
    }
    if let NativeResumePhase::Throw { value, .. } = &state.phase {
        value.visit_object_refs(&mut |o| {
            needed.insert(o.0);
        });
    }
    let mut given = BTreeSet::new();
    for (obj, root) in &state.canonical_roots {
        if obj.0 >= heap.object_count()
            || !given.insert(obj.0)
            || heap.resolve_root(*root) != Some(*obj)
        {
            return Err(error(
                "invalid, duplicated or foreign canonical GC root receipt",
            ));
        }
    }
    if needed != given {
        return Err(error("incomplete or excess native live GC roots"));
    }
    let mut unique = BTreeSet::new();
    let mut unique_objects = BTreeSet::new();
    for m in &state.materialized {
        if !unique.insert(m.allocation_id)
            || !unique_objects.insert(m.object.0)
            || m.object.0 >= heap.object_count()
            || !needed.contains(&m.object.0)
        {
            return Err(error("virtual-object identity not rooted or duplicated"));
        }
        let object = heap.get(m.object);
        if object.shape_id != m.shape_id
            || object.fields.len() != m.fields.len()
            || !object.fields.iter().zip(&m.fields).all(|(a,b)| same_transfer_value(a,b)) {
            return Err(error("virtual object not materialized into canonical heap"));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Round 55 V2 native producer gate — checked before the EXISTING VM receiver.
// ---------------------------------------------------------------------------
//
// C4 only carries register *classes* (Gpr/Fpr), not finalized physical
// machine register identities. This V2 evidence binds final physical machine
// locations and an installed-artifact hash to the already complete NativeVmExit.
// It is NOT the compiled Metal emitter or proof that machine code executed.
// Until the shared native GcHeap owns VM objects, object-bearing state is
// intentionally rejected rather than bit-casting ObjectRef to GcHandle.

pub const NATIVE_V2_ABI_VERSION: u32 = 2;

/// Concrete post-register-allocation location, not RegClass or a guessed slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum NativeV2Location {
    /// DWARF number of the final x86-64/AArch64 GPR or floating-point register;
    /// it must belong to the logical RegClass's bank.
    Register(u16),
    /// Signed offset relative to the native frame pointer. Never Stack(0).
    Stack(i32),
}

/// Evidence the producer must supply alongside an *actual runtime generated*
/// NativeVmExit. The executable loader must independently bind artifact_hash
/// to an authenticated, installed native variant.
#[derive(Debug, Clone)]
pub struct NativeV2ProducerEvidence {
    pub abi_version: u32,
    pub artifact_hash: [u8; 32],
    pub bytecode_hash: [u8; 32],
    pub function_id: u32,
    pub resume_pc: Pc,
    pub resume_phase: NativeResumePhase,
    pub final_locations: BTreeMap<ValueId, NativeV2Location>,
    /// Existing physical GcHandle tokens — never semantic ObjectRef.
    /// The producing side retains ownership while this integration is blocked.
    pub physical_roots: Vec<crate::gc::generational::GcHandle>,
    /// Single-realm bridge only. A genuine home-realm registry is still
    /// required before accepting another realm.
    pub realm_id: u64,
}

impl NativeV2ProducerEvidence {
    /// Strictly preflight the precise ABI, not the compiled-code attestation.
    /// Even a passing result must NOT be counted as a native execution test
    /// until the installed Metal function itself invokes this boundary.
    pub fn validate_for_vm(
        &self,
        state: &NativeVmExit,
        installed_artifact_hash: [u8; 32],
        native_heap: &crate::runtime::heap::Heap,
    ) -> Result<(), String> {
        self.validate_internal(state, installed_artifact_hash, native_heap, false, false)
    }

    /// Separate opt-in entry for the *same actual VM native GcHeap*.
    /// The interpreter MUST additionally prove each canonical/physical
    /// pair points to the same migrated ordinary object before calling
    /// install_native_vm_exit. This never loosens the existing scalar gate.
    pub fn validate_rooted_for_vm(
        &self,
        state: &NativeVmExit,
        installed_artifact_hash: [u8; 32],
        native_heap: &crate::runtime::heap::Heap,
    ) -> Result<(), String> {
        self.validate_internal(state, installed_artifact_hash, native_heap, true, false)
    }

    /// Allow exactly one non-physically-migrated synchronous Generator
    /// returned by a real compiled guest-call site. The canonical semantic
    /// root (not a fabricated physical handle) must correspond to a parked
    /// generator owned by the SAME Interpreter; the receiver additionally
    /// verifies that relationship before consuming its receipt.
    pub fn validate_guest_generator_for_vm(
        &self,
        state:&NativeVmExit,
        installed_artifact_hash:[u8;32],
        native_heap:&crate::runtime::heap::Heap,
    )->Result<(),String>{
        self.validate_internal(state,installed_artifact_hash,native_heap,false,true)
    }

    fn validate_internal(
        &self,
        state: &NativeVmExit,
        installed_artifact_hash: [u8; 32],
        native_heap: &crate::runtime::heap::Heap,
        rooted_ordinary: bool,
        legacy_guest_generator:bool,
    ) -> Result<(), String> {
        if self.abi_version != NATIVE_V2_ABI_VERSION {
            return Err(error("unsupported native V2 continuation ABI version"));
        }
        if installed_artifact_hash == [0u8; 32] || self.artifact_hash != installed_artifact_hash {
            return Err(error(
                "native V2 artifact identity is missing or mismatched",
            ));
        }
        if self.bytecode_hash != state.bytecode_hash
            || self.function_id != state.function_id
            || state.frames.last().map(|f| f.pc) != Some(self.resume_pc)
            || !same_transfer_phase(&self.resume_phase, &state.phase)
        {
            return Err(error(
                "native V2 function/bytecode/PC/effect phase mismatch",
            ));
        }
        if self.realm_id != 0 {
            return Err(error(
                "native V2 cross-realm home-realm ABI not implemented",
            ));
        }
        // V2's current final-location table describes ONLY the top activation.
        // The legacy typed receiver can restore arbitrary caller/finally
        // frames, but accepting them here without native machine provenance
        // would promote an unverified producer-supplied frame to compiled
        // evidence. Keep V2 scalar-only until per-frame maps are finalized.
        if state.frames.len() != 1 || state.pending_finally.iter().any(Option::is_some) {
            return Err(error(
                "native V2 caller-frame/finally state lacks final machine provenance",
            ));
        }
        let top = &state.frames[0];
        if top.pending.is_some()
            || top.this_val != Value::Undefined
            || top.env.is_some()
            || top.ctor_this.is_some()
            || top.self_closure.is_some()
            || !top.yields.is_empty()
            || !top.args.is_empty()
            || top.ctor_class.is_some()
            || top.new_target_override.is_some()
            || top.super_initialized
            || top.is_super_ctor_call
            || !top.env_stack.is_empty()
            || top.tpk_obj.is_some()
            || top.tpk_stage.is_some()
            || top.pending_mcall.is_some()
            || top.pending_iter_proto.is_some()
            || !top.pending_collection.is_empty()
            || !top.pending_reflect.is_empty()
            || top.is_iter_close
            || top.iter_close_throwing
            || top.ret_promise.is_some()
            || top.gen_obj.is_some()
            || top.is_gen_resume
            || top.gen_start
        {
            return Err(error(
                "native V2 hidden object/guest/lexical/constructor/suspension state lacks machine provenance",
            ));
        }
        let expected: BTreeSet<_> = state.exit_map.value_locations.keys().copied().collect();
        if self
            .final_locations
            .keys()
            .copied()
            .collect::<BTreeSet<_>>()
            != expected
        {
            return Err(error("native V2 physical location coverage is incomplete"));
        }
        let mut occupied: BTreeMap<NativeV2Location, &Value> = BTreeMap::new();
        for (id, physical) in &self.final_locations {
            let logical = state
                .exit_map
                .value_locations
                .get(id)
                .ok_or_else(|| error("native V2 extra unmapped value"))?;
            match (*physical, logical.kind) {
                (NativeV2Location::Register(n), LocKind::Reg)
                    if logical.reg == Some(RegClass::Gpr)
                        && match std::env::consts::ARCH {
                            // RBP/RSP are not VM value registers when
                            // frame-pointer-relative spills are in use.
                            "x86_64" => n <= 15 && n != 6 && n != 7,
                            // x18 is platform-reserved; x29/x30 are
                            // frame-pointer/link registers.
                            "aarch64" => n <= 30 && n != 18 && n != 29 && n != 30,
                            _ => false,
                        } => {}
                (NativeV2Location::Register(n), LocKind::Reg)
                    if logical.reg == Some(RegClass::Fpr)
                        && matches!(state.machine_values.get(id), Some(Value::Float(_) | Value::Number(_)))
                        && match std::env::consts::ARCH {
                            // DWARF x86-64: XMM0..XMM15 = 17..32.
                            "x86_64" => (17..=32).contains(&n),
                            // DWARF AArch64: V0..V31 = 64..95.
                            "aarch64" => (64..=95).contains(&n),
                            _ => false,
                        } => {}
                (NativeV2Location::Stack(fp), LocKind::Stack)
                    if logical.offset == Some(fp)
                        && fp < 0
                        && fp % 8 == 0
                        && (fp as i64) >= -(state.exit_map.frame_size as i64) => {}
                _ => return Err(error("native V2 physical register/stack location is invalid")),
            }
            let value = state
                .machine_values
                .get(id)
                .ok_or_else(|| error("native V2 machine value not materialized"))?;
            if let Some(previous) = occupied.insert(*physical, value) {
                if !same_transfer_value(previous, value) {
                    return Err(error(
                        "native V2 two unequal values overlap one physical location",
                    ));
                }
            }
        }

        // Verify that supplied native handles are real handles in this very
        // native heap, even when the VM cannot yet accept them as JS Values.
        // Never consume/release them on refusal: this bridge has not accepted
        // ownership of the producing native collector's handles.
        let mut seen_roots = std::collections::HashSet::new();
        for handle in &self.physical_roots {
            if !seen_roots.insert(*handle) || native_heap.resolve_native_handle(*handle).is_none() {
                return Err(error(
                    "native V2 duplicate, stale or foreign physical GC handle",
                ));
            }
        }
        if rooted_ordinary {
            // No implicit token-to-pointer cast. The separate Interpreter
            // owned-heap gateway proves the *object/alias relationship*.
            // This layer validates exact receipt cardinality/coverage and
            // checks that every supplied native handle is live in this heap.
            if self.physical_roots.len() != state.canonical_roots.len()
                || (self.physical_roots.is_empty() != state.exit_map.gc_ref_locations.is_empty())
            {
                return Err(error("native V2 ordinary root receipts or stack-map coverage missing"));
            }
        } else if legacy_guest_generator {
            if !self.physical_roots.is_empty() ||
                state.canonical_roots.len()!=1 ||
                state.exit_map.gc_ref_locations.len()!=1 ||
                !matches!(self.resume_phase,NativeResumePhase::AfterCall{..})
            {
                return Err(error("native V2 guest Generator needs exactly one semantic root and no physical handle"));
            }
        } else if !self.physical_roots.is_empty()
            || !state.canonical_roots.is_empty()
            || !state.exit_map.gc_ref_locations.is_empty()
        {
            return Err(error(
                "native V2 physical object Value/GC root ABI not unified with VM; no ObjectRef/GcHandle casts",
            ));
        }
        // Catch object references hidden in exceptions, closures, pending
        // guest calls and generator/async frames, not just top registers.
        let object_in_frames = state.frames.iter().any(|f| !f.gc_roots().is_empty());
        let object_in_finally = state.pending_finally.iter().flatten().any(|p| {
            let mut found = false;
            if let Some(v) = &p.value {
                v.visit_object_refs(&mut |_| found = true);
            }
            found
        });
        let object_in_throw = if let NativeResumePhase::Throw { value, .. } = &state.phase {
            let mut found = false;
            value.visit_object_refs(&mut |_| found = true);
            found
        } else {
            false
        };
        if !state.materialized.is_empty()
            || (!rooted_ordinary && !legacy_guest_generator && (object_in_frames || object_in_finally || object_in_throw))
        {
            return Err(error(
                "native V2 unrooted object/virtual object in VM activation",
            ));
        }
        if rooted_ordinary && (object_in_frames || object_in_finally || object_in_throw)
            && self.physical_roots.is_empty()
        {
            return Err(error("native V2 object live without a physical handle"));
        }
        if legacy_guest_generator && (object_in_finally || object_in_throw) {
            return Err(error("native V2 guest Generator cannot hide a completion or exception in the native frame"));
        }

        Ok(())
    }
}

#[cfg(test)]
mod round53_tests {
    use super::*;
    use crate::backend::mssa::continuation::ExitKind;
    use crate::vm::bytecode::{Block, BytecodeFunction, Constant, Handler, Marker, MarkerKind};
    use crate::vm::interpreter::Interpreter;
    use crate::vm::opcodes::Instr;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn module_for(instrs: Vec<Instr>, regs: u32) -> BytecodeModule {
        let mut f = BytecodeFunction {
            name: "<main>".into(),
            param_count: 0,
            register_count: regs,
            constants: vec![Constant::Int(3)],
            blocks: vec![Block { instrs }],
            handlers: vec![],
            markers: vec![],
            src_map: vec![],
        };
        for (offset, instr) in f.blocks[0].instrs.iter().enumerate() {
            let pc = Pc::new(0, offset as u32);
            let op = instr.opcode();
            if op.may_allocate() {
                f.markers.push(Marker {
                    pc,
                    kind: MarkerKind::Alloc,
                });
            }
            if op.may_call() {
                f.markers.push(Marker {
                    pc,
                    kind: MarkerKind::Call,
                });
            }
            if op.is_safepoint() {
                f.markers.push(Marker {
                    pc,
                    kind: MarkerKind::Safepoint,
                });
            }
        }
        let m = BytecodeModule::new(vec![f], 0);
        verify_module(&m).expect("test module must be verified bytecode");
        m
    }

    fn frame(module: &BytecodeModule, pc: Pc) -> Frame {
        let bf = &module.functions[0];
        Frame {
            func: 0,
            regs: vec![Value::Undefined; bf.register_count as usize],
            pc,
            handlers: bf.handlers.clone(),
            pending: None,
            this_val: Value::Undefined,
            env: None,
            ctor_this: None,
            self_closure: None,
            yields: vec![],
            args: vec![],
            ctor_class: None,
            new_target_override: None,
            super_initialized: false,
            is_super_ctor_call: false,
            env_stack: vec![],
            tpk_obj: None,
            tpk_stage: None,
            pending_mcall: None,
            pending_iter_proto: None,
            pending_collection: vec![],
            pending_reflect: vec![],
            is_iter_close: false,
            iter_close_throwing: false,
            ret_promise: None,
            gen_obj: None,
            is_gen_resume: false,
            gen_start: false,
        }
    }

    fn make_exit(
        vm: &mut Interpreter,
        module: &BytecodeModule,
        frame: Frame,
        phase: NativeResumePhase,
    ) -> NativeVmExit {
        let mut value_locations = BTreeMap::new();
        let mut gc_ref_locations = BTreeMap::new();
        let mut machine_values = BTreeMap::new();
        let mut value_to_register = BTreeMap::new();
        for (reg, value) in frame.regs.iter().enumerate() {
            if matches!(value, Value::Undefined) {
                continue;
            }
            let id = ValueId(reg as u32);
            let loc = MachineLoc::stack(-8 * ((reg + 1) as i32));
            value_locations.insert(id, loc);
            machine_values.insert(id, value.clone());
            value_to_register.insert(id, reg as u32);
            let mut refs = 0;
            value.visit_object_refs(&mut |_| refs += 1);
            if refs > 0 {
                gc_ref_locations.insert(id, loc);
            }
        }
        let mut roots: BTreeSet<usize> = frame.gc_roots().into_iter().map(|o| o.0).collect();
        if let NativeResumePhase::Throw { value, .. } = &phase {
            value.visit_object_refs(&mut |o| {
                roots.insert(o.0);
            });
        }
        let mut receipts = Vec::new();
        for o in roots {
            let root = vm.heap.pin_root(ObjectRef(o)).expect("root must exist");
            receipts.push((ObjectRef(o), root));
        }
        let code = match phase {
            NativeResumePhase::BeforeInstruction => 0,
            NativeResumePhase::AfterCall { .. } => 1,
            _ => 2,
        };
        let state_id = StateId(55);
        let kind = if code == 2 {
            ExitKind::Exception
        } else {
            ExitKind::Deopt(state_id)
        };
        NativeVmExit {
            bytecode_version: module.version,
            bytecode_hash: verified_bytecode_hash(module),
            heap_owner: vm.heap.owner_id(),
            relocation_epoch: vm.heap.relocation_epoch(),
            function_id: frame.func,
            exit_map: ExitStateMap {
                exit: MInstId(2),
                kind,
                state_id,
                bytecode_pc: frame.pc.to_u64(),
                transfer_phase: code,
                value_locations,
                gc_ref_locations,
                unresolved: vec![],
                frame_size: (frame.regs.len() as u32 + 4) * 8,
            },
            phase,
            frames: vec![frame],
            pending_finally: vec![None],
            machine_values,
            value_to_register,
            canonical_roots: receipts,
            materialized: vec![],
            realm_global: vm.global_env.clone(),
            already_printed: false,
            active_leases: vec![],
            unresolved_guards: vec![],
        }
    }

    #[test]
    fn bytecode_entry_receiver_executes_from_its_exact_pc() {
        let m = module_for(
            vec![Instr::Const { dst: 0, k: 0 }, Instr::Ret { val: 0 }],
            1,
        );
        let mut vm = Interpreter::new();
        let frame = frame(&m, Pc::new(0, 0));
        let exit = make_exit(&mut vm, &m, frame, NativeResumePhase::BeforeInstruction);
        vm.install_native_vm_exit(&m, exit).unwrap();
        assert_eq!(vm.resume_installed_native_vm_exit(), Ok(Value::Int(3)));
        assert!(vm.resume_installed_native_vm_exit().is_err());
    }

    static GUEST_CALLS: AtomicUsize = AtomicUsize::new(0);
    #[inline(never)]
    extern "C" fn guest_callback_once() -> i32 {
        GUEST_CALLS.fetch_add(1, Ordering::SeqCst);
        81
    }

    #[test]
    fn post_call_state_returns_without_repeating_callback() {
        let m = module_for(
            vec![
                Instr::Const { dst: 1, k: 0 },
                Instr::Call {
                    dst: 0,
                    callee: 1,
                    args: vec![],
                },
                Instr::Ret { val: 0 },
            ],
            2,
        );
        let mut vm = Interpreter::new();
        GUEST_CALLS.store(0, Ordering::SeqCst);
        // Simulated producer executes native work. This is NOT JX-Metal
        // evidence; it tests the VM receiver's effect-once boundary.
        let result = guest_callback_once();
        let mut f = frame(&m, Pc::new(0, 2));
        f.regs[0] = Value::Int(result);
        f.regs[1] = Value::Int(3);
        let exit = make_exit(
            &mut vm,
            &m,
            f,
            NativeResumePhase::AfterCall {
                origin: Pc::new(0, 1),
            },
        );
        vm.install_native_vm_exit(&m, exit).unwrap();
        assert_eq!(vm.resume_installed_native_vm_exit(), Ok(Value::Int(81)));
        assert_eq!(GUEST_CALLS.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn native_exception_reaches_existing_handler_with_original_identity() {
        let mut m = module_for(
            vec![Instr::Const { dst: 1, k: 0 }, Instr::Throw { val: 1 }],
            2,
        );
        m.functions[0].blocks.push(Block {
            instrs: vec![Instr::Catch { dst: 0 }, Instr::Ret { val: 0 }],
        });
        m.functions[0].handlers.push(Handler {
            start: Pc::new(0, 0),
            end: Pc::new(1, 0),
            handler: Pc::new(1, 0),
            catch_reg: 0,
        });
        m.functions[0].markers.push(Marker {
            pc: Pc::new(1, 0),
            kind: MarkerKind::CatchHandler,
        });
        verify_module(&m).unwrap();
        let mut vm = Interpreter::new();
        let mut f = frame(&m, Pc::new(0, 1));
        f.regs[1] = Value::Int(9);
        let exit = make_exit(
            &mut vm,
            &m,
            f,
            NativeResumePhase::Throw {
                origin: Pc::new(0, 1),
                value: Value::Int(91),
            },
        );
        vm.install_native_vm_exit(&m, exit).unwrap();
        assert_eq!(vm.resume_installed_native_vm_exit(), Ok(Value::Int(91)));
    }

    #[test]
    fn forced_moving_gc_preserves_callback_constructor_and_closure_identity() {
        let m = module_for(
            vec![Instr::Const { dst: 0, k: 0 }, Instr::Ret { val: 0 }],
            1,
        );
        let mut vm = Interpreter::new();
        let shape = vm.object_shape();
        for _ in 0..2000 {
            vm.heap.allocate(shape, 0);
        }
        let obj = vm.heap.allocate(shape, 1);
        vm.heap.get_mut(obj).fields[0] = Value::Int(72);
        let mut f = frame(&m, Pc::new(0, 0));
        f.regs[0] = Value::Object(obj);
        f.this_val = Value::Object(obj);
        f.env = Some(Value::Object(obj));
        f.ctor_this = Some(Value::Object(obj));
        f.self_closure = Some(Value::Object(obj));
        f.pending_mcall = Some((0, Value::Object(obj), vec![Value::Object(obj)]));
        let mut exit = make_exit(&mut vm, &m, f, NativeResumePhase::BeforeInstruction);
        exit.materialized.push(NativeMaterializedIdentity {
            allocation_id: 19,
            object: obj,
            shape_id: shape,
            fields: vec![Value::Int(72)],
        });
        assert_eq!(vm.heap.active_root_count(), 1);
        vm.install_native_vm_exit(&m, exit).unwrap();
        assert_eq!(vm.heap.active_root_count(), 0);
        let stats = vm.collect_installed_native_gc().unwrap();
        assert!(stats.compacted, "must force a moving collection");
        let moved = vm.frames[0].regs[0].as_object().unwrap();
        assert_ne!(moved, obj);
        assert_eq!(vm.heap.get(moved).fields, vec![Value::Int(72)]);
        assert_eq!(vm.frames[0].this_val, Value::Object(moved));
        assert_eq!(vm.frames[0].env, Some(Value::Object(moved)));
        assert_eq!(vm.frames[0].ctor_this, Some(Value::Object(moved)));
        assert_eq!(vm.frames[0].self_closure, Some(Value::Object(moved)));
        let (_, callee, args) = vm.frames[0].pending_mcall.as_ref().unwrap();
        assert_eq!(*callee, Value::Object(moved));
        assert_eq!(args[0], Value::Object(moved));
    }

    #[test]
    fn reject_missing_roots_and_mismatched_virtual_object_identity() {
        let m = module_for(
            vec![Instr::Const { dst: 0, k: 0 }, Instr::Ret { val: 0 }],
            1,
        );
        let mut vm = Interpreter::new();
        let shape = vm.object_shape();
        let obj = vm.heap.allocate(shape, 1);
        vm.heap.get_mut(obj).fields[0] = Value::Int(1);
        let mut f = frame(&m, Pc::new(0, 0));
        f.regs[0] = Value::Object(obj);
        let mut exit = make_exit(&mut vm, &m, f, NativeResumePhase::BeforeInstruction);
        exit.canonical_roots.clear();
        assert!(vm.install_native_vm_exit(&m, exit).is_err());
        assert!(vm.frames.is_empty());
        let mut f = frame(&m, Pc::new(0, 0));
        f.regs[0] = Value::Object(obj);
        let mut exit = make_exit(&mut vm, &m, f, NativeResumePhase::BeforeInstruction);
        exit.materialized.push(NativeMaterializedIdentity {
            allocation_id: 1,
            object: obj,
            shape_id: shape,
            fields: vec![Value::Int(999)],
        });
        assert!(vm.install_native_vm_exit(&m, exit).is_err());
        assert!(vm.frames.is_empty());
    }

    #[test]
    fn reject_stale_epoch_wrong_code_unsafe_phase_and_missing_machine_location() {
        let m = module_for(
            vec![Instr::Const { dst: 0, k: 0 }, Instr::Ret { val: 0 }],
            1,
        );
        let mut vm = Interpreter::new();
        let f = frame(&m, Pc::new(0, 0));
        let original = make_exit(&mut vm, &m, f, NativeResumePhase::BeforeInstruction);
        let mut x = original.clone();
        x.bytecode_hash[0] ^= 1;
        assert!(vm.install_native_vm_exit(&m, x).is_err());
        let mut x = original.clone();
        x.relocation_epoch = x.relocation_epoch.saturating_add(1);
        assert!(vm.install_native_vm_exit(&m, x).is_err());
        let mut x = original.clone();
        x.function_id = 555;
        assert!(vm.install_native_vm_exit(&m, x).is_err());
        let mut x = original.clone();
        x.phase = NativeResumePhase::HandlerEntry;
        assert!(vm.install_native_vm_exit(&m, x).is_err());
        let mut x = original.clone();
        x.active_leases.push(50);
        assert!(vm.install_native_vm_exit(&m, x).is_err());
        let mut x = original.clone();
        x.unresolved_guards
            .push("prototype version not rechecked".into());
        assert!(vm.install_native_vm_exit(&m, x).is_err());
        let mut x = original.clone();
        x.exit_map.unresolved.push(ValueId(9));
        assert!(vm.install_native_vm_exit(&m, x).is_err());
        assert!(vm.frames.is_empty());
    }

    #[test]
    fn reject_missing_live_value_and_native_root_map() {
        let m = module_for(
            vec![Instr::Const { dst: 0, k: 0 }, Instr::Ret { val: 0 }],
            1,
        );
        let mut vm = Interpreter::new();
        let mut f = frame(&m, Pc::new(0, 0));
        f.regs[0] = Value::Int(5);
        let original = make_exit(&mut vm, &m, f, NativeResumePhase::BeforeInstruction);
        let mut x = original.clone();
        x.value_to_register.clear();
        assert!(vm.install_native_vm_exit(&m, x).is_err());
        let mut x = original.clone();
        x.exit_map.value_locations.clear();
        assert!(vm.install_native_vm_exit(&m, x).is_err());
        let mut x = original.clone();
        x.machine_values.clear();
        assert!(vm.install_native_vm_exit(&m, x).is_err());
        assert!(vm.frames.is_empty());
    }
    #[test]
    fn exception_object_identity_survives_forced_compaction_before_handler() {
        let mut m = module_for(
            vec![Instr::Const { dst: 1, k: 0 }, Instr::Throw { val: 1 }],
            2,
        );
        m.functions[0].blocks.push(Block {
            instrs: vec![Instr::Catch { dst: 0 }, Instr::Ret { val: 0 }],
        });
        m.functions[0].handlers.push(Handler {
            start: Pc::new(0, 0),
            end: Pc::new(1, 0),
            handler: Pc::new(1, 0),
            catch_reg: 0,
        });
        m.functions[0].markers.push(Marker {
            pc: Pc::new(1, 0),
            kind: MarkerKind::CatchHandler,
        });
        verify_module(&m).unwrap();
        let mut vm = Interpreter::new();
        let shape = vm.object_shape();
        for _ in 0..1800 {
            vm.heap.allocate(shape, 0);
        }
        let thrown = vm.heap.allocate(shape, 1);
        vm.heap.get_mut(thrown).fields[0] = Value::Int(179);
        let mut f = frame(&m, Pc::new(0, 1));
        f.regs[1] = Value::Int(99);
        let exit = make_exit(
            &mut vm,
            &m,
            f,
            NativeResumePhase::Throw {
                origin: Pc::new(0, 1),
                value: Value::Object(thrown),
            },
        );
        vm.install_native_vm_exit(&m, exit).unwrap();
        let stats = vm.collect_installed_native_gc().unwrap();
        assert!(stats.compacted);
        let v = vm.resume_installed_native_vm_exit().unwrap();
        let Value::Object(moved) = v else {
            panic!("exception object identity lost")
        };
        assert_ne!(moved, thrown);
        assert_eq!(vm.heap.get(moved).fields, vec![Value::Int(179)]);
    }

    #[test]
    fn undefined_callback_result_requires_explicit_machine_state() {
        let m = module_for(
            vec![
                Instr::Const { dst: 1, k: 0 },
                Instr::Call {
                    dst: 0,
                    callee: 1,
                    args: vec![],
                },
                Instr::Ret { val: 0 },
            ],
            2,
        );
        let mut vm = Interpreter::new();
        let mut f = frame(&m, Pc::new(0, 2));
        f.regs[1] = Value::Int(3);
        // Undefined is a legitimate completed call result, but an omitted
        // destination could equally be stale data; require an explicit map.
        let mut x = make_exit(
            &mut vm,
            &m,
            f,
            NativeResumePhase::AfterCall {
                origin: Pc::new(0, 1),
            },
        );
        assert!(vm.install_native_vm_exit(&m, x.clone()).is_err());
        let id = ValueId(0);
        let loc = MachineLoc::stack(-8);
        x.value_to_register.insert(id, 0);
        x.machine_values.insert(id, Value::Undefined);
        x.exit_map.value_locations.insert(id, loc);
        assert!(vm.install_native_vm_exit(&m, x).is_ok());
        assert_eq!(vm.resume_installed_native_vm_exit(), Ok(Value::Undefined));
    }
    #[test]
    fn uncaught_native_exception_cannot_reenter_program_entry() {
        let m = module_for(
            vec![Instr::Const { dst: 0, k: 0 }, Instr::Throw { val: 0 }],
            1,
        );
        let mut vm = Interpreter::new();
        let shape = vm.object_shape();
        let thrown = vm.heap.allocate(shape, 1);
        vm.heap.get_mut(thrown).fields[0] = Value::Int(77);
        let mut f = frame(&m, Pc::new(0, 1));
        f.regs[0] = Value::Object(thrown);
        let exit = make_exit(
            &mut vm,
            &m,
            f,
            NativeResumePhase::Throw {
                origin: Pc::new(0, 1),
                value: Value::Object(thrown),
            },
        );
        assert_eq!(vm.heap.active_root_count(), 1);
        assert!(vm.install_native_vm_exit(&m, exit).is_err());
        assert_eq!(
            vm.heap.active_root_count(),
            0,
            "native receipts must release even on uncaught completion"
        );
        assert!(
            vm.resume_installed_native_vm_exit().is_err(),
            "failed install must not leave resumption ready"
        );
        let e = vm
            .run(&m)
            .expect_err("script replay after native exception forbidden");
        assert!(e.contains("replay is forbidden"), "{e}");
    }
    #[test]
    fn invalid_native_exit_is_never_license_to_restart_at_entry() {
        let m = module_for(
            vec![Instr::Const { dst: 0, k: 0 }, Instr::Ret { val: 0 }],
            1,
        );
        let mut vm = Interpreter::new();
        let f = frame(&m, Pc::new(0, 0));
        let mut x = make_exit(&mut vm, &m, f, NativeResumePhase::BeforeInstruction);
        x.bytecode_hash[0] ^= 0x55;
        assert!(vm.install_native_vm_exit(&m, x).is_err());
        assert!(vm.run(&m).unwrap_err().contains("replay is forbidden"));
        assert!(vm.resume_installed_native_vm_exit().is_err());
    }
    #[test]
    fn rejected_native_record_releases_its_owned_canonical_root_receipts() {
        let m = module_for(
            vec![Instr::Const { dst: 0, k: 0 }, Instr::Ret { val: 0 }],
            1,
        );
        let mut vm = Interpreter::new();
        let shape = vm.object_shape();
        let obj = vm.heap.allocate(shape, 1);
        vm.heap.get_mut(obj).fields[0] = Value::Int(42);
        let mut f = frame(&m, Pc::new(0, 0));
        f.regs[0] = Value::Object(obj);
        let mut exit = make_exit(&mut vm, &m, f, NativeResumePhase::BeforeInstruction);
        let receipt = exit.canonical_roots[0].1;
        assert_eq!(vm.heap.active_root_count(), 1);
        exit.bytecode_hash[0] ^= 42; // Native work completed but malformed code receipt.
        assert!(vm.install_native_vm_exit(&m, exit).is_err());
        assert!(vm.frames.is_empty());
        assert_eq!(
            vm.heap.active_root_count(),
            0,
            "a rejected native transfer must release supplied strong root tokens"
        );
        assert_eq!(vm.heap.resolve_root(receipt), None);
        assert!(vm.run(&m).unwrap_err().contains("replay is forbidden"));
    }

    #[test]
    fn rejected_transfer_releases_distinct_tokens_once_and_ignores_stale_duplicates() {
        let m = module_for(
            vec![Instr::Const { dst: 0, k: 0 }, Instr::Ret { val: 0 }],
            1,
        );
        let mut vm = Interpreter::new();
        let obj = {
            let shape = vm.object_shape();
            vm.heap.allocate(shape, 0)
        };
        let mut f = frame(&m, Pc::new(0, 0));
        f.regs[0] = Value::Object(obj);
        let mut exit = make_exit(&mut vm, &m, f, NativeResumePhase::BeforeInstruction);
        let alias = vm.heap.pin_root(obj).unwrap();
        let duplicate = exit.canonical_roots[0];
        exit.canonical_roots.push((obj, alias));
        exit.canonical_roots.push(duplicate);
        assert_eq!(vm.heap.active_root_count(), 2);
        exit.unresolved_guards
            .push("native dependency was invalidated".into());
        assert!(vm.install_native_vm_exit(&m, exit).is_err());
        assert_eq!(vm.heap.active_root_count(), 0);
        assert!(vm.heap.resolve_root(alias).is_none());
        assert!(!vm.heap.release_root(alias));
    }

    #[test]
    fn rejected_foreign_heap_receipt_cannot_release_other_realms_root() {
        let m = module_for(
            vec![Instr::Const { dst: 0, k: 0 }, Instr::Ret { val: 0 }],
            1,
        );
        let mut current = Interpreter::new();
        let mut other = Interpreter::new();
        let local_obj = {
            let shape = current.object_shape();
            current.heap.allocate(shape, 0)
        };
        let remote_obj = {
            let shape = other.object_shape();
            other.heap.allocate(shape, 0)
        };
        let remote_root = other.heap.pin_root(remote_obj).unwrap();
        let mut frame = frame(&m, Pc::new(0, 0));
        frame.regs[0] = Value::Object(local_obj);
        let mut exit = make_exit(
            &mut current,
            &m,
            frame,
            NativeResumePhase::BeforeInstruction,
        );
        exit.canonical_roots.push((remote_obj, remote_root));
        exit.bytecode_hash[0] ^= 17;
        assert!(current.install_native_vm_exit(&m, exit).is_err());
        assert_eq!(current.heap.active_root_count(), 0);
        assert_eq!(other.heap.resolve_root(remote_root), Some(remote_obj));
        assert!(other.heap.release_root(remote_root));
    }
    #[test]
    fn parked_generic_coercion_getter_roots_survive_moving_gc() {
        use crate::vm::ops_async::ReflectContinuation;
        let m = module_for(
            vec![Instr::Const { dst: 0, k: 0 }, Instr::Ret { val: 0 }],
            1,
        );
        let mut vm = Interpreter::new();
        let shape = vm.object_shape();
        for _ in 0..1500 {
            vm.heap.allocate(shape, 0);
        }
        let receiver = vm.heap.allocate(shape, 1);
        vm.heap.get_mut(receiver).fields[0] = Value::Int(615);
        let mut f = frame(&m, Pc::new(0, 0));
        // Source operand has no VM register here: an observable accessor
        // callback is suspended, so only the continuation owns its lifetime.
        f.pending_reflect.push(ReflectContinuation::Key {
            method: "RegExpToNumber".into(),
            args: vec![Value::Undefined, Value::Object(receiver)],
            stage: 1,
            getter: true,
        });
        let exit = make_exit(&mut vm, &m, f, NativeResumePhase::BeforeInstruction);
        assert_eq!(exit.canonical_roots.len(), 1);
        vm.install_native_vm_exit(&m, exit).unwrap();
        assert_eq!(vm.heap.active_root_count(), 0);
        let stats = vm.collect_installed_native_gc().unwrap();
        assert!(stats.compacted);
        let Some(ReflectContinuation::Key { args, .. }) = vm.frames[0].pending_reflect.first()
        else {
            panic!("generic coercion guest-call continuation lost");
        };
        let Value::Object(moved) = &args[1] else {
            panic!("coercion receiver unrooted")
        };
        assert_ne!(*moved, receiver);
        assert_eq!(vm.heap.get(*moved).fields[0], Value::Int(615));
    }
    // Round55: V2 location and native ownership boundaries. These tests
    // construct records; no test here asserts compiled Metal actually ran.
    fn v2_evidence(exit: &NativeVmExit) -> NativeV2ProducerEvidence {
        NativeV2ProducerEvidence {
            abi_version: NATIVE_V2_ABI_VERSION,
            artifact_hash: [77u8; 32],
            bytecode_hash: exit.bytecode_hash,
            function_id: exit.function_id,
            resume_pc: exit.frames.last().unwrap().pc,
            resume_phase: exit.phase.clone(),
            final_locations: exit
                .exit_map
                .value_locations
                .iter()
                .map(|(id, loc)| {
                    let final_loc = match loc.kind {
                        LocKind::Stack => NativeV2Location::Stack(loc.offset.unwrap()),
                        LocKind::Reg => NativeV2Location::Register(0),
                        LocKind::Const => panic!("constant without verified final data is not V2"),
                    };
                    (*id, final_loc)
                })
                .collect(),
            physical_roots: vec![],
            realm_id: 0,
        }
    }

    #[test]
    fn round55_v2_scalar_state_uses_existing_receiver_and_exact_bytecode_pc() {
        let m = module_for(
            vec![Instr::Const { dst: 0, k: 0 }, Instr::Ret { val: 0 }],
            1,
        );
        let mut vm = Interpreter::new();
        let f = frame(&m, Pc::new(0, 0));
        let exit = make_exit(&mut vm, &m, f, NativeResumePhase::BeforeInstruction);
        let meta = v2_evidence(&exit);
        let physical = crate::runtime::heap::Heap::new();
        assert!(vm
            .install_native_vm_exit_v2(&m, exit, meta, [77; 32], &physical)
            .is_ok());
        assert_eq!(vm.resume_installed_native_vm_exit(), Ok(Value::Int(3)));
        assert!(vm.run(&m).unwrap_err().contains("replay is forbidden"));
    }

    #[test]
    fn round55_v2_exactly_once_callback_phase_uses_existing_vm() {
        static CALLS: AtomicUsize = AtomicUsize::new(0);
        let m = module_for(
            vec![
                Instr::Const { dst: 1, k: 0 },
                Instr::Call {
                    dst: 0,
                    callee: 1,
                    args: vec![],
                },
                Instr::Ret { val: 0 },
            ],
            2,
        );
        let mut vm = Interpreter::new();
        CALLS.store(0, Ordering::SeqCst);
        // Synthetic pre-effect callback, NOT real Metal compiled execution.
        let result = {
            CALLS.fetch_add(1, Ordering::SeqCst);
            81
        };
        let mut f = frame(&m, Pc::new(0, 2));
        f.regs[0] = Value::Int(result);
        f.regs[1] = Value::Int(3);
        let exit = make_exit(
            &mut vm,
            &m,
            f,
            NativeResumePhase::AfterCall {
                origin: Pc::new(0, 1),
            },
        );
        let meta = v2_evidence(&exit);
        let physical = crate::runtime::heap::Heap::new();
        vm.install_native_vm_exit_v2(&m, exit, meta, [77; 32], &physical)
            .unwrap();
        assert_eq!(vm.resume_installed_native_vm_exit(), Ok(Value::Int(81)));
        assert_eq!(CALLS.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn round55_v2_rejects_unverified_artifact_wrong_version_and_realm() {
        let m = module_for(
            vec![Instr::Const { dst: 0, k: 0 }, Instr::Ret { val: 0 }],
            1,
        );
        let physical = crate::runtime::heap::Heap::new();
        for kind in 0..4 {
            let mut vm = Interpreter::new();
            let f = frame(&m, Pc::new(0, 0));
            let exit = make_exit(&mut vm, &m, f, NativeResumePhase::BeforeInstruction);
            let mut meta = v2_evidence(&exit);
            let installed = match kind {
                0 => [0; 32],
                1 => {
                    meta.abi_version = 1;
                    [77; 32]
                }
                2 => {
                    meta.realm_id = 99;
                    [77; 32]
                }
                _ => {
                    meta.artifact_hash = [19; 32];
                    [77; 32]
                }
            };
            assert!(vm
                .install_native_vm_exit_v2(&m, exit, meta, installed, &physical)
                .is_err());
            assert!(vm.frames.is_empty());
            assert!(vm.run(&m).unwrap_err().contains("replay is forbidden"));
        }
    }

    #[test]
    fn round55_v2_fails_closed_on_physical_register_and_stack_mismatch() {
        let m = module_for(
            vec![Instr::Const { dst: 0, k: 0 }, Instr::Ret { val: 0 }],
            1,
        );
        let physical = crate::runtime::heap::Heap::new();
        for kind in 0..4 {
            let mut vm = Interpreter::new();
            let mut f = frame(&m, Pc::new(0, 0));
            f.regs[0] = Value::Int(5);
            let mut exit = make_exit(&mut vm, &m, f, NativeResumePhase::BeforeInstruction);
            let mut meta = v2_evidence(&exit);
            match kind {
                0 => {
                    meta.final_locations.clear();
                }
                1 => {
                    meta.final_locations
                        .insert(ValueId(0), NativeV2Location::Stack(0));
                }
                2 => {
                    meta.final_locations
                        .insert(ValueId(0), NativeV2Location::Register(999));
                }
                _ => {
                    exit.exit_map
                        .value_locations
                        .insert(ValueId(0), MachineLoc::reg(RegClass::Gpr));
                    meta.final_locations
                        .insert(ValueId(0), NativeV2Location::Stack(-8));
                }
            }
            assert!(vm
                .install_native_vm_exit_v2(&m, exit, meta, [77; 32], &physical)
                .is_err());
            assert!(vm.frames.is_empty());
        }
    }

    #[test]
    fn round55_v2_rejected_object_with_valid_vm_receipt_releases_vm_root() {
        let m = module_for(
            vec![Instr::Const { dst: 0, k: 0 }, Instr::Ret { val: 0 }],
            1,
        );
        let mut vm = Interpreter::new();
        let shape = vm.object_shape();
        let obj = vm.heap.allocate(shape, 0);
        let mut f = frame(&m, Pc::new(0, 0));
        f.this_val = Value::Object(obj); // Hidden callback/receiver root, not a register.
        let exit = make_exit(&mut vm, &m, f, NativeResumePhase::BeforeInstruction);
        assert_eq!(vm.heap.active_root_count(), 1);
        let meta = v2_evidence(&exit);
        let physical = crate::runtime::heap::Heap::new();
        let reason = vm
            .install_native_vm_exit_v2(&m, exit, meta, [77; 32], &physical)
            .unwrap_err();
        assert!(
            reason.contains("object") || reason.contains("root"),
            "{reason}"
        );
        assert_eq!(
            vm.heap.active_root_count(),
            0,
            "rejected V2 must release VM receipts"
        );
        assert!(vm.frames.is_empty());
        assert!(vm.run(&m).unwrap_err().contains("replay is forbidden"));
    }

    #[test]
    fn round55_v2_rejects_native_physical_object_without_casting_to_vm_index() {
        use crate::runtime::context::NativeOrdinaryContext;
        use crate::runtime::heap::NativeField;
        let m = module_for(
            vec![Instr::Const { dst: 0, k: 0 }, Instr::Ret { val: 0 }],
            1,
        );
        let mut physical = crate::runtime::heap::Heap::new();
        let shape = physical.define_shape("Physical", &[("n", false)]);
        let mut ctx = NativeOrdinaryContext::from_native_heap(&mut physical);
        let root = ctx
            .allocate_rooted(shape, &[NativeField::Bits(1337)])
            .unwrap();
        let alias = ctx.pin_alias(root).unwrap();
        drop(ctx);
        physical.collect_nursery(); // Move the actual native heap payload.
        physical.gc_mut().collect_old_gen();
        let mut vm = Interpreter::new();
        let f = frame(&m, Pc::new(0, 0));
        let exit = make_exit(&mut vm, &m, f, NativeResumePhase::BeforeInstruction);
        let mut meta = v2_evidence(&exit);
        meta.physical_roots.push(root);
        let reason = vm
            .install_native_vm_exit_v2(&m, exit, meta, [77; 32], &physical)
            .unwrap_err();
        assert!(reason.contains("not unified"), "{reason}");
        let mut ctx = NativeOrdinaryContext::from_native_heap(&mut physical);
        assert_eq!(ctx.same_object(root, alias), Ok(true));
        assert!(matches!(
            ctx.load_own_data(root, "n"),
            Ok(NativeField::Bits(1337))
        ));
        // The VM MUST NOT consume roots it does not physically own.
        assert!(ctx.release_root(alias));
        assert!(ctx.release_root(root));
        assert!(ctx.resolve_root(root).is_err());
    }

    #[test]
    fn round55_v2_foreign_or_stale_native_handles_never_release_producer_roots() {
        use crate::runtime::context::NativeOrdinaryContext;
        use crate::runtime::heap::NativeField;
        let m = module_for(
            vec![Instr::Const { dst: 0, k: 0 }, Instr::Ret { val: 0 }],
            1,
        );
        let mut owner = crate::runtime::heap::Heap::new();
        let mut other = crate::runtime::heap::Heap::new();
        let shape = owner.define_shape("Owner", &[("x", false)]);
        let shape_other = other.define_shape("Foreign", &[("x", false)]);
        let native_root = NativeOrdinaryContext::from_native_heap(&mut owner)
            .allocate_rooted(shape, &[NativeField::Bits(5)])
            .unwrap();
        let foreign_root = NativeOrdinaryContext::from_native_heap(&mut other)
            .allocate_rooted(shape_other, &[NativeField::Bits(8)])
            .unwrap();
        for handle in [foreign_root, native_root] {
            let mut vm = Interpreter::new();
            let f = frame(&m, Pc::new(0, 0));
            let exit = make_exit(&mut vm, &m, f, NativeResumePhase::BeforeInstruction);
            let mut meta = v2_evidence(&exit);
            meta.physical_roots.push(handle);
            if handle == native_root {
                assert!(NativeOrdinaryContext::from_native_heap(&mut owner).release_root(handle));
            }
            let reason = vm
                .install_native_vm_exit_v2(&m, exit, meta, [77; 32], &owner)
                .unwrap_err();
            assert!(
                reason.contains("foreign") || reason.contains("stale"),
                "{reason}"
            );
        }
        let mut foreign_ctx = NativeOrdinaryContext::from_native_heap(&mut other);
        assert!(matches!(
            foreign_ctx.load_own_data(foreign_root, "x"),
            Ok(NativeField::Bits(8))
        ));
        assert!(foreign_ctx.release_root(foreign_root));
    }

    #[test]
    fn round55_v2_exception_object_requires_shared_canonical_owner() {
        let m = module_for(
            vec![Instr::Const { dst: 0, k: 0 }, Instr::Throw { val: 0 }],
            1,
        );
        let mut vm = Interpreter::new();
        let shape = vm.object_shape();
        let obj = vm.heap.allocate(shape, 0);
        let f = frame(&m, Pc::new(0, 1));
        let exit = make_exit(
            &mut vm,
            &m,
            f,
            NativeResumePhase::Throw {
                origin: Pc::new(0, 1),
                value: Value::Object(obj),
            },
        );
        assert_eq!(vm.heap.active_root_count(), 1);
        let meta = v2_evidence(&exit);
        let physical = crate::runtime::heap::Heap::new();
        assert!(vm
            .install_native_vm_exit_v2(&m, exit, meta, [77; 32], &physical)
            .is_err());
        assert_eq!(vm.heap.active_root_count(), 0);
        assert!(vm.run(&m).unwrap_err().contains("replay is forbidden"));
    }

    #[test]
    fn round55_v2_rejects_unattested_scalar_caller_and_hidden_states() {
        let m = module_for(
            vec![Instr::Const { dst: 0, k: 0 }, Instr::Ret { val: 0 }],
            1,
        );
        let physical = crate::runtime::heap::Heap::new();
        for kind in 0..4 {
            let mut vm = Interpreter::new();
            let f = frame(&m, Pc::new(0, 0));
            let mut exit = make_exit(&mut vm, &m, f, NativeResumePhase::BeforeInstruction);
            match kind {
                0 => {
                    exit.frames.insert(0, frame(&m, Pc::new(0, 0)));
                    exit.pending_finally.insert(0, None);
                }
                1 => {
                    exit.pending_finally[0] = Some(NativePendingCompletion {
                        completion: Completion::Return,
                        value: Some(Value::Int(5)),
                        resume_pc: None,
                        target: None,
                    });
                }
                2 => {
                    exit.frames[0].pending_mcall =
                        Some((0, Value::Int(1), vec![Value::Int(2)]));
                }
                _ => {
                    exit.frames[0].args.push(Value::Int(4));
                }
            }
            let meta = v2_evidence(&exit);
            let reason = vm
                .install_native_vm_exit_v2(&m, exit, meta, [77; 32], &physical)
                .unwrap_err();
            assert!(reason.contains("machine provenance"), "{reason}");
            assert!(vm.frames.is_empty());
            assert_eq!(vm.heap.active_root_count(), 0);
            assert!(vm.run(&m).unwrap_err().contains("replay is forbidden"));
        }
    }

    #[test]
    fn round55_v2_rejects_reserved_machine_registers() {
        let reserved: &[u16] = match std::env::consts::ARCH {
            "x86_64" => &[6, 7],
            "aarch64" => &[18, 29, 30],
            _ => &[],
        };
        let m = module_for(
            vec![Instr::Const { dst: 0, k: 0 }, Instr::Ret { val: 0 }],
            1,
        );
        let physical = crate::runtime::heap::Heap::new();
        for &reg in reserved {
            let mut vm = Interpreter::new();
            let mut f = frame(&m, Pc::new(0, 0));
            f.regs[0] = Value::Int(5);
            let exit = make_exit(&mut vm, &m, f, NativeResumePhase::BeforeInstruction);
            let mut meta = v2_evidence(&exit);
            meta.final_locations.insert(ValueId(0), NativeV2Location::Register(reg));
            let reason = vm
                .install_native_vm_exit_v2(&m, exit, meta, [77; 32], &physical)
                .unwrap_err();
            assert!(reason.contains("physical register/stack"), "{reason}");
            assert!(vm.frames.is_empty());
            assert!(vm.run(&m).unwrap_err().contains("replay is forbidden"));
        }
    }
    #[test]
    fn round55_v2_preserves_nan_payload_and_negative_zero_in_live_scalar_registers() {
        let m = module_for(
            vec![Instr::Const { dst: 0, k: 0 }, Instr::Ret { val: 0 }],
            1,
        );
        let physical = crate::runtime::heap::Heap::new();
        // Payload must round-trip unchanged, including a quiet NaN bit
        // pattern Rust's normal PartialEq will never compare equal to itself.
        for input in [
            Value::Float(f64::from_bits(0x7ff8_0000_0000_0042)),
            Value::Number(f64::from_bits(0x7ff8_0000_0000_0102)),
            Value::Float(-0.0),
            Value::Number(-0.0),
        ] {
            let mut vm = Interpreter::new();
            let mut f = frame(&m, Pc::new(0, 1));
            f.regs[0] = input.clone();
            let exit = make_exit(&mut vm, &m, f, NativeResumePhase::BeforeInstruction);
            let meta = v2_evidence(&exit);
            vm.install_native_vm_exit_v2(&m, exit, meta, [77; 32], &physical)
                .expect("exact floating-point continuation is valid");
            let result = vm.resume_installed_native_vm_exit().unwrap();
            assert!(same_transfer_value(&result, &input));
            assert!(vm.run(&m).unwrap_err().contains("replay is forbidden"));
        }
    }

    #[test]
    fn round55_v2_rejects_signed_zero_mismatch_or_different_nan_payload() {
        let m = module_for(
            vec![Instr::Const { dst: 0, k: 0 }, Instr::Ret { val: 0 }],
            1,
        );
        let physical = crate::runtime::heap::Heap::new();
        for (actual, wrong) in [
            (Value::Float(-0.0), Value::Float(0.0)),
            (Value::Number(0.0), Value::Number(-0.0)),
            (
                Value::Float(f64::from_bits(0x7ff8_0000_0000_0042)),
                Value::Float(f64::from_bits(0x7ff8_0000_0000_0043)),
            ),
        ] {
            let mut vm = Interpreter::new();
            let mut f = frame(&m, Pc::new(0, 1));
            f.regs[0] = actual;
            let mut exit = make_exit(&mut vm, &m, f, NativeResumePhase::BeforeInstruction);
            exit.machine_values.insert(ValueId(0), wrong);
            let meta = v2_evidence(&exit);
            let error = vm.install_native_vm_exit_v2(&m, exit, meta, [77;32], &physical)
                .expect_err("wrong bits must not be installed");
            assert!(error.contains("differing VM register value"), "{error}");
            assert!(vm.frames.is_empty());
            assert!(vm.run(&m).unwrap_err().contains("replay is forbidden"));
        }
    }

    #[test]
    fn round55_v2_exception_phase_nan_payload_matches_without_f64_partial_eq() {
        let m = module_for(
            vec![Instr::Const { dst: 0, k: 0 }, Instr::Throw { val: 0 }],
            1,
        );
        let mut vm = Interpreter::new();
        let n = Value::Float(f64::from_bits(0x7ff8_0000_0000_0471));
        let mut f = frame(&m, Pc::new(0, 1));
        f.regs[0] = n.clone();
        let exit = make_exit(
            &mut vm,
            &m,
            f,
            NativeResumePhase::Throw { origin: Pc::new(0, 1), value: n },
        );
        let evidence = v2_evidence(&exit);
        let physical = crate::runtime::heap::Heap::new();
        assert!(evidence.validate_for_vm(&exit, [77;32], &physical).is_ok());
        assert!(validate_native_vm_exit(&exit, &m, &vm.heap, &vm.global_env).is_ok());
        let mut bad = evidence;
        bad.resume_phase = NativeResumePhase::Throw {
            origin: Pc::new(0, 1),
            value: Value::Float(f64::from_bits(0x7ff8_0000_0000_0472)),
        };
        assert!(bad.validate_for_vm(&exit, [77;32], &physical).is_err());
    }

    #[test]
    fn round55_v2_final_fpr_dwarf_register_is_bank_checked_and_keeps_float_bits() {
        let dwarf_fpr = match std::env::consts::ARCH {
            "x86_64" => 17,
            "aarch64" => 64,
            _ => return,
        };
        let m = module_for(
            vec![Instr::Const { dst: 0, k: 0 }, Instr::Ret { val: 0 }],
            1,
        );
        let physical = crate::runtime::heap::Heap::new();
        let original = Value::Float(f64::from_bits(0x7ff8_0000_0000_05b7));
        let mut vm = Interpreter::new();
        let mut f = frame(&m, Pc::new(0, 1));
        f.regs[0] = original.clone();
        let mut exit = make_exit(&mut vm, &m, f, NativeResumePhase::BeforeInstruction);
        exit.exit_map
            .value_locations
            .insert(ValueId(0), MachineLoc::reg(RegClass::Fpr));
        let mut meta = v2_evidence(&exit);
        meta.final_locations.insert(ValueId(0), NativeV2Location::Register(dwarf_fpr));
        vm.install_native_vm_exit_v2(&m, exit, meta, [77; 32], &physical)
            .expect("real final FPR register number can preserve a raw f64");
        let result = vm.resume_installed_native_vm_exit().unwrap();
        assert!(same_transfer_value(&result, &original));

        let mut vm = Interpreter::new();
        let mut f = frame(&m, Pc::new(0, 1));
        f.regs[0] = original;
        let mut exit = make_exit(&mut vm, &m, f, NativeResumePhase::BeforeInstruction);
        exit.exit_map
            .value_locations
            .insert(ValueId(0), MachineLoc::reg(RegClass::Fpr));
        let mut meta = v2_evidence(&exit);
        // Reject a general-purpose-register DWARF number for an FPR.
        meta.final_locations.insert(ValueId(0), NativeV2Location::Register(0));
        assert!(vm.install_native_vm_exit_v2(&m, exit, meta, [77; 32], &physical)
            .unwrap_err().contains("physical register/stack"));
        assert!(vm.run(&m).unwrap_err().contains("replay is forbidden"));
    }


    #[test]
    fn round56_v2_rooted_ordinary_rejects_wrong_live_handle_from_same_gc_heap() {
        let m=module_for(
            vec![Instr::Const{dst:0,k:0},Instr::Ret{val:0}],1);
        let mut vm=Interpreter::new();
        let shape=vm.object_shape();
        let actual=vm.heap.allocate(shape,0);
        let unrelated=vm.heap.allocate(shape,0);
        let mut f=frame(&m,Pc::new(0,1));
        f.regs[0]=Value::Object(actual);
        let exit=make_exit(&mut vm,&m,f,NativeResumePhase::BeforeInstruction);
        let mut witness=v2_evidence(&exit);
        let wrong_alias=vm.heap.pin_physical_root(unrelated)
            .expect("unrelated ordinary object has live native GC alias");
        witness.physical_roots.push(wrong_alias);
        let failure=vm.install_native_vm_exit_v2_rooted(&m,exit,witness,[77;32])
            .expect_err("a valid handle for a DIFFERENT object must never pass identity validation");
        assert!(failure.contains("physical alias does not belong"),"{failure}");
        assert_eq!(vm.heap.active_root_count(),0,
            "semantic receipts released by the refused native V2 transfer");
        assert!(vm.heap.native_physical_heap().unwrap()
            .resolve_native_handle(wrong_alias).is_some(),
            "the producing runtime still owns its wrong native alias");
        assert!(vm.heap.native_physical_heap_mut().unwrap().release_native_handle(wrong_alias));
        assert!(vm.run(&m).unwrap_err().contains("replay is forbidden"));
    }

    #[test]
    fn round56_v2_rooted_ordinary_accepts_same_native_identity_after_nursery_move() {
        let m=module_for(
            vec![Instr::Const{dst:0,k:0},Instr::Ret{val:0}],1);
        let mut vm=Interpreter::new();
        let shape=vm.object_shape();
        let actual=vm.heap.allocate(shape,0);
        let mut f=frame(&m,Pc::new(0,1));
        f.regs[0]=Value::Object(actual);
        let exit=make_exit(&mut vm,&m,f,NativeResumePhase::BeforeInstruction);
        let mut witness=v2_evidence(&exit);
        let alias=vm.heap.pin_physical_root(actual).expect("real native GC ordinary owner");
        let previous=vm.heap.native_physical_heap().unwrap()
            .resolve_native_handle(alias).unwrap();
        vm.heap.native_physical_heap_mut().unwrap().collect_nursery();
        let relocated=vm.heap.native_physical_heap().unwrap()
            .resolve_native_handle(alias).expect("root survives actual nursery copying");
        assert_ne!(previous,relocated,"native collector must physically move this object");
        witness.physical_roots.push(alias);
        vm.install_native_vm_exit_v2_rooted(&m,exit,witness,[77;32])
            .expect("same native/semantic ownership survives real moving collection");
        assert_eq!(vm.resume_installed_native_vm_exit(),Ok(Value::Object(actual)));
        assert_eq!(vm.heap.active_root_count(),0);
        assert!(vm.heap.native_physical_heap_mut().unwrap().release_native_handle(alias));
        assert!(vm.run(&m).unwrap_err().contains("replay is forbidden"));
    }
}
