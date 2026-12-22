//! Producer side of the native→VM continuation transfer (BASELINE C4).
//!
//! The receiver in `src/vm/native_transfer.rs` is a *typed* API: it consumes
//! an owned [`NativeVmExit`] whose every field is proven. This module is the
//! other half of that contract — the code that assembles the record from what
//! a compiled Metal frame actually holds at an exit.
//!
//! Three rules shape everything here:
//!
//! 1. **A location is not a value.** [`ExitStateMap`] says *where* a live
//!    value sits; the producer must additionally say *what* it is. That is
//!    [`LiveMachineValue::payload`], read out of the real machine location by
//!    the emitted code at the exit. A record that carries only locations is
//!    declined, never guessed.
//! 2. **Decline, never fabricate.** Every check that cannot be discharged
//!    produces a [`ProducerDecline`] and emits nothing. The generic JX-VM path
//!    is always a correct answer; a synthesized continuation is not.
//! 3. **Roots are receipts, not numbers.** An object payload is only
//!    transferable together with a [`CanonicalRoot`] pinned in the *same* heap
//!    the receiver will resolve it against, and the set must match exactly —
//!    no surplus, no shortfall.
//!
//! Nothing in this module executes native code or reads a register: it is the
//! pure assembly + admission layer. The driver feeds it the machine facts
//! (`src/bin/jx/llvm_entry.rs`) and the emitted transfer stub feeds it the
//! payloads at run time.

use std::collections::{BTreeMap, BTreeSet};

use crate::backend::mssa::continuation::{ExitKind, ExitStateMap};
use crate::backend::mssa::{LocKind, MachineLoc, MInstId, RegClass, StateId};
use crate::ir::pcssa::ids::ValueId;
use crate::reference::interpreter::{ObjectRef, Value};
use crate::runtime::value::{CanonicalRoot, Heap};
use crate::vm::bytecode::{Handler, Pc};
use crate::vm::exceptions::Completion;
use crate::vm::native_transfer::{
    NativeMaterializedIdentity, NativePendingCompletion, NativeResumePhase, NativeVmExit,
};

/// Why the producer refused to build a continuation record.
///
/// Every variant names the exact evidence that was missing, so the caller can
/// report it (and so a test can assert the refusal is for the right reason
/// rather than for any reason).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProducerDecline {
    /// The exit's own state map has live values with no machine location.
    IncompleteExitMap { unresolved: Vec<ValueId> },
    /// The exit completes natively; there is nothing to hand to the VM.
    ExitDoesNotTransfer,
    /// A state map with a zero frame size cannot describe any location.
    ZeroFrameSize,
    /// The resume PC and the exit map disagree about where the VM lands.
    ResumePcMismatch { map_pc: u64, frame_pc: u64 },
    /// A location the frame vocabulary cannot express.
    InvalidLocation { value: ValueId },
    /// A producer presented a real machine location, but not the exact one
    /// the independently verified C4 layout assigned to this SSA value.
    /// Checking only the value-ID set lets a stale spill home read another
    /// value while the receiver believes the original StateMap was honored.
    LocationMismatch {
        value: ValueId,
        expected: MachineLoc,
        actual: MachineLoc,
    },
    /// Two live values claim one machine location with different payloads.
    LocationConflict { value: ValueId },
    /// A live value has no VM register to be reconciled into.
    MissingRegister { value: ValueId },
    /// VM register reconciliation pointed outside the supplied frame. The
    /// previous `get_mut` silently skipped this value and could emit a frame
    /// containing Undefined instead of the machine payload.
    RegisterOutOfBounds { register: u32, register_count: usize },
    /// Two live values reconcile into the same VM register.
    DuplicateRegister { register: u32 },
    /// A defined VM register has no final machine value.
    UncoveredRegister { register: u32 },
    /// The reconciled register does not hold the machine payload's value.
    RegisterValueMismatch { register: u32 },
    /// A value marked as a GC reference has an untraceable location.
    UntraceableGcRef { value: ValueId },
    /// A value carrying an object reference is missing from the GC-ref map.
    ObjectNotInGcRefMap { value: ValueId },
    /// A value in the GC-ref map carries no object reference at all.
    NonReferenceInGcRefMap { value: ValueId },
    /// An object payload could not be pinned in the receiving heap.
    RootPinFailed { object: usize },
    /// The producer would hand over a root the frames do not need.
    ExcessRoot { object: usize },
    /// The frames need a root the producer did not pin.
    MissingRoot { object: usize },
    /// A materialized identity names an object that is not rooted.
    UnrootedMaterialization { allocation: u64 },
    /// The frame's register file does not match the bytecode function.
    RegisterCountMismatch { frame: usize, bytecode: usize },
    /// A pending finally completion is malformed.
    MalformedPendingCompletion,
}

impl std::fmt::Display for ProducerDecline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ProducerDecline::IncompleteExitMap { unresolved } => {
                write!(f, "{} live values have no machine location", unresolved.len())
            }
            ProducerDecline::ExitDoesNotTransfer => {
                write!(f, "exit completes natively; no VM continuation exists")
            }
            ProducerDecline::ZeroFrameSize => write!(f, "state map frame size is zero"),
            ProducerDecline::ResumePcMismatch { map_pc, frame_pc } => write!(
                f,
                "exit map PC {map_pc} disagrees with frame PC {frame_pc}"
            ),
            ProducerDecline::InvalidLocation { value } => {
                write!(f, "value {} has a location the frame cannot describe", value.0)
            }
            ProducerDecline::LocationMismatch { value, expected, actual } => write!(
                f,
                "value {} was read at {:?}, not its verified StateMap location {:?}",
                value.0, actual, expected
            ),
            ProducerDecline::LocationConflict { value } => write!(
                f,
                "value {} shares a machine location with a different value",
                value.0
            ),
            ProducerDecline::RegisterOutOfBounds { register, register_count } => write!(
                f,
                "VM register {} is outside the {}-slot resumed frame",
                register, register_count
            ),
            ProducerDecline::MissingRegister { value } => {
                write!(f, "value {} has no VM register mapping", value.0)
            }
            ProducerDecline::DuplicateRegister { register } => {
                write!(f, "two live values reconcile into register {register}")
            }
            ProducerDecline::UncoveredRegister { register } => {
                write!(f, "register {register} is live but has no machine location")
            }
            ProducerDecline::RegisterValueMismatch { register } => write!(
                f,
                "register {register} does not hold the machine payload's value"
            ),
            ProducerDecline::UntraceableGcRef { value } => {
                write!(f, "GC reference {} has an untraceable location", value.0)
            }
            ProducerDecline::ObjectNotInGcRefMap { value } => write!(
                f,
                "value {} carries an object reference but is not in the GC-ref map",
                value.0
            ),
            ProducerDecline::NonReferenceInGcRefMap { value } => write!(
                f,
                "value {} is in the GC-ref map but carries no object reference",
                value.0
            ),
            ProducerDecline::RootPinFailed { object } => {
                write!(f, "object {object} could not be pinned in the receiving heap")
            }
            ProducerDecline::ExcessRoot { object } => {
                write!(f, "root for object {object} is not needed by any frame")
            }
            ProducerDecline::MissingRoot { object } => {
                write!(f, "frames need object {object} but no root was pinned")
            }
            ProducerDecline::UnrootedMaterialization { allocation } => write!(
                f,
                "materialized identity {allocation} names an object that is not rooted"
            ),
            ProducerDecline::RegisterCountMismatch { frame, bytecode } => write!(
                f,
                "frame register count {frame} does not match bytecode's {bytecode}"
            ),
            ProducerDecline::MalformedPendingCompletion => {
                write!(f, "pending finally completion is malformed")
            }
        }
    }
}

impl std::error::Error for ProducerDecline {}

/// The actual runtime payload one live machine location holds.
///
/// The bit patterns are the *machine* bits, not a re-encoded JS number: an
/// f64 keeps its exact NaN payload and `+0`/`-0` stay distinct, which is what
/// [`crate::vm::native_transfer`]'s bit-exact comparison requires.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MachineValuePayload {
    /// The location holds `undefined`.
    Undefined,
    /// The location holds a machine integer word (a proven sign-extended i32).
    Int64(u64),
    /// The location holds an IEEE-754 double, by exact bit pattern.
    Float64(u64),
    /// The location holds a heap reference. Requires a canonical root.
    Object(ObjectRef),
}

impl MachineValuePayload {
    /// The JS value this payload denotes.
    ///
    /// `Int64` widens to [`Value::Int`] when the word is a sign-extended i32
    /// and to [`Value::Number`] otherwise, so a value the scalar ABI proved
    /// narrow arrives as the VM's own integer representation.
    pub fn to_value(self) -> Value {
        match self {
            MachineValuePayload::Undefined => Value::Undefined,
            MachineValuePayload::Int64(bits) => {
                let word = bits as i64;
                if i32::try_from(word).is_ok() {
                    Value::Int(word as i32)
                } else {
                    Value::Number(word as f64)
                }
            }
            MachineValuePayload::Float64(bits) => Value::Float(f64::from_bits(bits)),
            MachineValuePayload::Object(o) => Value::Object(o),
        }
    }

    /// Whether this payload carries a heap reference.
    pub fn is_object(&self) -> bool {
        matches!(self, MachineValuePayload::Object(_))
    }
}

/// One live value at an exit: where it sits and what it is.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiveMachineValue {
    /// The PC-SSA value this location holds.
    pub value_id: ValueId,
    /// The final machine location the backend assigned.
    pub loc: MachineLoc,
    /// What the location actually holds at run time.
    pub payload: MachineValuePayload,
}

/// Everything the producer needs to assemble one continuation record.
///
/// The caller supplies the machine facts; the producer supplies the proof.
#[derive(Debug, Clone)]
pub struct ExitTransferInput {
    /// The bytecode function the native frame was executing.
    pub function_id: u32,
    /// The C4 state map of the exit being transferred from.
    pub exit_map: ExitStateMap,
    /// The effect/exception phase the VM must resume in.
    pub phase: NativeResumePhase,
    /// The bytecode PC the VM resumes at. Must equal `exit_map.bytecode_pc`.
    pub resume_pc: Pc,
    /// The VM register file of the transferred frame, in register order.
    /// Its length must equal the bytecode function's `register_count`.
    pub frame_regs: Vec<Value>,
    /// The handler table of the transferred frame (the bytecode function's).
    pub handlers: Vec<Handler>,
    /// Live values with their machine locations and actual payloads.
    pub live: Vec<LiveMachineValue>,
    /// PC-SSA value → VM register reconciliation.
    pub value_to_register: BTreeMap<ValueId, u32>,
    /// Whether the native region already performed the observable print.
    pub already_printed: bool,
    /// Identity of the heap the receiver resolves roots against.
    pub heap_owner: u64,
    /// Moving-GC epoch of that heap at the exit.
    pub relocation_epoch: u64,
    /// Bytecode format version of the module being resumed.
    pub bytecode_version: u32,
    /// Complete bytecode module identity.
    pub bytecode_hash: [u8; 32],
    /// The realm's global environment, when the realm has one.
    pub realm_global: Option<Value>,
    /// Suspend completions parked in finally blocks, parallel to `frames`.
    pub pending_finally: Vec<Option<NativePendingCompletion>>,
    /// Virtual objects the producer materialized before the transfer.
    pub materialized: Vec<NativeMaterializedIdentity>,
}

/// Compare two VM values as exact machine state.
///
/// Mirrors the receiver's own comparison: f64 by bits (NaN payload preserved,
/// `+0`/`-0` distinct), everything else structurally.
fn same_value(left: &Value, right: &Value) -> bool {
    let (mut left, mut right) = (left, right);
    loop {
        match (left, right) {
            (Value::Float(a), Value::Float(b)) | (Value::Number(a), Value::Number(b)) => {
                return a.to_bits() == b.to_bits()
            }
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

/// Every object reference a value directly embeds.
fn object_refs(value: &Value) -> Vec<ObjectRef> {
    let mut out = Vec::new();
    value.visit_object_refs(&mut |o| out.push(o));
    out
}

/// Whether a machine location is one the frame vocabulary can express.
fn location_is_expressible(loc: &MachineLoc, frame_size: u32) -> bool {
    match loc.kind {
        LocKind::Reg => loc.reg.is_some() && loc.offset.is_none(),
        LocKind::Stack => {
            loc.reg.is_none()
                && loc.offset.is_some_and(|x| {
                    x < 0 && (x as i64) >= -(frame_size as i64) && x % 8 == 0
                })
        }
        LocKind::Const => loc.reg.is_none() && loc.offset.is_none(),
    }
}

/// Build the VM frame a transferred native activation resumes in.
///
/// Only the fields a scalar, single-activation, non-suspending transfer can
/// prove are populated; everything else stays at its "no hidden state" value,
/// which is exactly what the V2 gate requires.
fn build_frame(
    function_id: u32,
    regs: Vec<Value>,
    pc: Pc,
    handlers: Vec<Handler>,
) -> crate::vm::interpreter::Frame {
    use crate::vm::interpreter::Frame;
    Frame {
        func: function_id,
        regs,
        pc,
        handlers,
        pending: None,
        this_val: Value::Undefined,
        env: None,
        ctor_this: None,
        self_closure: None,
        yields: Vec::new(),
        args: Vec::new(),
        ctor_class: None,
        new_target_override: None,
        super_initialized: false,
        is_super_ctor_call: false,
        env_stack: Vec::new(),
        tpk_obj: None,
        tpk_stage: None,
        pending_mcall: None,
        pending_iter_proto: None,
        pending_collection: Vec::new(),
        pending_reflect: Vec::new(),
        is_iter_close: false,
        iter_close_throwing: false,
        ret_promise: None,
        gen_obj: None,
        is_gen_resume: false,
        gen_start: false,
    }
}

/// Assemble a complete, receiver-valid continuation record.
///
/// `heap` is the heap the receiver will resolve roots against: object payloads
/// are pinned here, so a pin failure is a decline rather than a fabricated
/// receipt. On decline nothing is pinned and nothing is emitted.
pub fn build_native_vm_exit(
    heap: &mut Heap,
    input: &ExitTransferInput,
) -> Result<NativeVmExit, ProducerDecline> {
    // ---- 1. The exit itself must be admissible -------------------------
    if !input.exit_map.is_complete() {
        return Err(ProducerDecline::IncompleteExitMap {
            unresolved: input.exit_map.unresolved.clone(),
        });
    }
    if !input.exit_map.transfers_to_vm() {
        return Err(ProducerDecline::ExitDoesNotTransfer);
    }
    if input.exit_map.frame_size == 0 {
        return Err(ProducerDecline::ZeroFrameSize);
    }
    if input.exit_map.bytecode_pc != input.resume_pc.to_u64() {
        return Err(ProducerDecline::ResumePcMismatch {
            map_pc: input.exit_map.bytecode_pc,
            frame_pc: input.resume_pc.to_u64(),
        });
    }

    // ---- 2. Locations, payloads and the register reconciliation --------
    //
    // The three key sets must be identical: the C4 map's live values, the
    // payloads the machine frame actually holds, and the VM registers they
    // reconcile into. Anything else is a record the receiver would refuse, so
    // the producer refuses first.
    let mut machine_values: BTreeMap<ValueId, Value> = BTreeMap::new();
    let mut value_to_register: BTreeMap<ValueId, u32> = BTreeMap::new();
    let mut occupied_locations: BTreeMap<MachineLoc, Value> = BTreeMap::new();
    let mut occupied_registers: BTreeMap<u32, ValueId> = BTreeMap::new();

    for live in &input.live {
        if !location_is_expressible(&live.loc, input.exit_map.frame_size) {
            return Err(ProducerDecline::InvalidLocation {
                value: live.value_id,
            });
        }
        // C4 proof obligation: compare every *actual* location to the exit
        // layout before trusting its payload. Checking only the set of IDs
        // permits a different, in-frame stack slot to be substituted without
        // any of the old checks noticing. The VM would receive the wrong JS
        // value, or a stale ObjectRef, even though the ID set looked complete.
        let expected = input.exit_map.value_locations.get(&live.value_id)
            .ok_or(ProducerDecline::MissingRegister { value: live.value_id })?;
        if *expected != live.loc {
            return Err(ProducerDecline::LocationMismatch {
                value: live.value_id,
                expected: *expected,
                actual: live.loc,
            });
        }
        let value = live.payload.to_value();
        if let Some(previous) = occupied_locations.insert(live.loc, value.clone()) {
            if !same_value(&previous, &value) {
                return Err(ProducerDecline::LocationConflict {
                    value: live.value_id,
                });
            }
        }
        let register = *input
            .value_to_register
            .get(&live.value_id)
            .ok_or(ProducerDecline::MissingRegister {
                value: live.value_id,
            })?;
        if register as usize >= input.frame_regs.len() {
            return Err(ProducerDecline::RegisterOutOfBounds {
                register,
                register_count: input.frame_regs.len(),
            });
        }
        if occupied_registers.insert(register, live.value_id).is_some() {
            return Err(ProducerDecline::DuplicateRegister { register });
        }
        machine_values.insert(live.value_id, value);
        value_to_register.insert(live.value_id, register);
    }

    // The exit map's own live-value set is authoritative: a payload for a value
    // the map does not name (or a named value with no payload) is a mismatch.
    let mapped: BTreeSet<ValueId> = input.exit_map.value_locations.keys().copied().collect();
    let supplied: BTreeSet<ValueId> = machine_values.keys().copied().collect();
    if mapped != supplied {
        // Prefer naming a value the map needs but the frame never supplied;
        // otherwise the disagreement is a payload the map never named, which
        // has no register either. `mapped != supplied` guarantees one of the
        // two differences is non-empty, so the decline always names a value.
        let missing = mapped
            .difference(&supplied)
            .next()
            .copied()
            .or_else(|| supplied.difference(&mapped).next().copied());
        return Err(match missing {
            Some(value) => ProducerDecline::MissingRegister { value },
            // Unreachable: the sets differ, so a difference exists. Declining
            // without a value is still a decline — never a panic.
            None => ProducerDecline::IncompleteExitMap {
                unresolved: input.exit_map.unresolved.clone(),
            },
        });
    }

    // ---- 3. The VM register file must agree, and be fully covered ------
    //
    // A conservative full-state receiver: every defined register needs a
    // final machine value, and that value must be the payload's value.
    let mut frame_regs = input.frame_regs.clone();
    for (register, value) in frame_regs.iter().enumerate() {
        if matches!(value, Value::Undefined) {
            continue;
        }
        let Some(owner) = occupied_registers.get(&(register as u32)) else {
            return Err(ProducerDecline::UncoveredRegister {
                register: register as u32,
            });
        };
        let payload = machine_values.get(owner).ok_or(ProducerDecline::MissingRegister {
            value: *owner,
        })?;
        if !same_value(value, payload) {
            return Err(ProducerDecline::RegisterValueMismatch {
                register: register as u32,
            });
        }
    }
    // The frame the VM resumes in carries exactly the reconciled values, so a
    // register the producer covered is never left holding a stale word.
    for (value_id, register) in &value_to_register {
        // Every register index was checked in the producer's live-state
        // assembly. Indexing here is safe; a missing index must NEVER be
        // silently skipped and serialized as an Undefined VM register.
        frame_regs[*register as usize] = machine_values
            .get(value_id)
            .cloned()
            .ok_or(ProducerDecline::MissingRegister { value: *value_id })?;
    }

    // ---- 4. GC references must be traceable where they live ------------
    for (value, loc) in &input.exit_map.gc_ref_locations {
        let original = input
            .exit_map
            .value_locations
            .get(value)
            .ok_or(ProducerDecline::UntraceableGcRef { value: *value })?;
        if original != loc || !matches!(loc.kind, LocKind::Reg | LocKind::Stack) {
            return Err(ProducerDecline::UntraceableGcRef { value: *value });
        }
        if matches!(loc.kind, LocKind::Reg) && loc.reg != Some(RegClass::Gpr) {
            return Err(ProducerDecline::UntraceableGcRef { value: *value });
        }
        let payload = machine_values
            .get(value)
            .ok_or(ProducerDecline::UntraceableGcRef { value: *value })?;
        if object_refs(payload).is_empty() {
            return Err(ProducerDecline::NonReferenceInGcRefMap { value: *value });
        }
    }
    for (value, payload) in &machine_values {
        if !object_refs(payload).is_empty()
            && !input.exit_map.gc_ref_locations.contains_key(value)
        {
            return Err(ProducerDecline::ObjectNotInGcRefMap { value: *value });
        }
    }

    // ---- 5. Pending finally completions --------------------------------
    if input.pending_finally.len() != 1 {
        // The producer currently transfers exactly one activation. A longer
        // stack needs per-frame machine provenance this module does not have.
        return Err(ProducerDecline::MalformedPendingCompletion);
    }
    for pending in input.pending_finally.iter().flatten() {
        let pc_ok = pending
            .resume_pc
            .is_none_or(|pc| pc.to_u64() != u64::MAX);
        if !pc_ok {
            return Err(ProducerDecline::MalformedPendingCompletion);
        }
        if matches!(pending.completion, Completion::Throw | Completion::Return)
            && pending.value.is_none()
        {
            return Err(ProducerDecline::MalformedPendingCompletion);
        }
    }

    // ---- 6. Roots: exactly the set the frames need ---------------------
    //
    // The set is read off the frame the receiver will actually hold, through
    // the same `gc_roots` accessor it uses, so "needed" cannot drift from
    // "what the receiver demands". The pending-finally values, the thrown
    // value and the materialized identities are additional obligations the
    // receiver adds on top of the frames.
    let frame = build_frame(
        input.function_id,
        frame_regs,
        input.resume_pc,
        input.handlers.clone(),
    );
    let mut needed: BTreeSet<usize> = frame.gc_roots().into_iter().map(|o| o.0).collect();
    for pending in input.pending_finally.iter().flatten() {
        if let Some(v) = &pending.value {
            for o in object_refs(v) {
                needed.insert(o.0);
            }
        }
    }
    if let NativeResumePhase::Throw { value, .. } = &input.phase {
        for o in object_refs(value) {
            needed.insert(o.0);
        }
    }
    for materialized in &input.materialized {
        needed.insert(materialized.object.0);
    }

    let mut canonical_roots: Vec<(ObjectRef, CanonicalRoot)> = Vec::new();
    let mut pinned: BTreeSet<usize> = BTreeSet::new();
    for object in &needed {
        let object_ref = ObjectRef(*object);
        let Some(root) = heap.pin_root(object_ref) else {
            // Release everything already pinned: a half-pinned receipt set is
            // worse than none, and the caller must not be left holding leases.
            for (_, root) in &canonical_roots {
                heap.release_root(*root);
            }
            return Err(ProducerDecline::RootPinFailed { object: *object });
        };
        if !pinned.insert(*object) {
            heap.release_root(root);
            return Err(ProducerDecline::ExcessRoot { object: *object });
        }
        canonical_roots.push((object_ref, root));
    }
    if pinned != needed {
        for (_, root) in &canonical_roots {
            heap.release_root(*root);
        }
        let missing = needed.difference(&pinned).next().copied();
        return Err(match missing {
            Some(object) => ProducerDecline::MissingRoot { object },
            None => ProducerDecline::ExcessRoot {
                object: pinned.difference(&needed).next().copied().unwrap_or(0),
            },
        });
    }

    // ---- 7. Materialized identities must be rooted ---------------------
    for materialized in &input.materialized {
        if !needed.contains(&materialized.object.0) {
            for (_, root) in &canonical_roots {
                heap.release_root(*root);
            }
            return Err(ProducerDecline::UnrootedMaterialization {
                allocation: materialized.allocation_id,
            });
        }
    }

    // ---- 8. Assemble ---------------------------------------------------
    Ok(NativeVmExit {
        bytecode_version: input.bytecode_version,
        bytecode_hash: input.bytecode_hash,
        heap_owner: input.heap_owner,
        relocation_epoch: input.relocation_epoch,
        function_id: input.function_id,
        exit_map: input.exit_map.clone(),
        phase: input.phase.clone(),
        frames: vec![frame],
        pending_finally: input.pending_finally.clone(),
        machine_values,
        value_to_register,
        canonical_roots,
        materialized: input.materialized.clone(),
        realm_global: input.realm_global.clone(),
        already_printed: input.already_printed,
        active_leases: Vec::new(),
        unresolved_guards: Vec::new(),
    })
}

/// The exit kind a transfer phase implies, for a state map the producer owns.
///
/// Kept beside the builder so the two cannot drift: the receiver refuses an
/// exit whose kind contradicts its resume phase, and this is the only place
/// that pairing is decided.
pub fn exit_kind_for_phase(phase: &NativeResumePhase, state_id: StateId) -> ExitKind {
    match phase {
        NativeResumePhase::Throw { .. } | NativeResumePhase::HandlerEntry => ExitKind::Exception,
        NativeResumePhase::BeforeInstruction | NativeResumePhase::AfterCall { .. } => {
            ExitKind::Deopt(state_id)
        }
    }
}

/// The transfer-phase tag the receiver expects for a resume phase.
pub fn transfer_phase_for(phase: &NativeResumePhase) -> u8 {
    match phase {
        NativeResumePhase::BeforeInstruction => 0,
        NativeResumePhase::AfterCall { .. } => 1,
        NativeResumePhase::Throw { .. } | NativeResumePhase::HandlerEntry => 2,
    }
}

/// A minimal, well-formed state map for one deopt exit.
///
/// Used by the producer's own tests and by the driver when it rebuilds the
/// map the backend produced into the vocabulary the record carries.
pub fn deopt_state_map(
    exit: MInstId,
    state_id: StateId,
    bytecode_pc: u64,
    frame_size: u32,
    value_locations: BTreeMap<ValueId, MachineLoc>,
    gc_ref_locations: BTreeMap<ValueId, MachineLoc>,
) -> ExitStateMap {
    ExitStateMap {
        exit,
        kind: ExitKind::Deopt(state_id),
        state_id,
        bytecode_pc,
        transfer_phase: transfer_phase_for(&NativeResumePhase::BeforeInstruction),
        value_locations,
        gc_ref_locations,
        unresolved: Vec::new(),
        frame_size,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn heap() -> Heap {
        Heap::new()
    }

    fn locs(pairs: &[(u32, MachineLoc)]) -> BTreeMap<ValueId, MachineLoc> {
        pairs
            .iter()
            .map(|(v, l)| (ValueId(*v), *l))
            .collect()
    }

    /// A single-register exit: value 0 lives in register 0 at `rbp-8`.
    fn scalar_input(regs: Vec<Value>) -> ExitTransferInput {
        let value_locations = locs(&[(0, MachineLoc::stack(-8))]);
        let exit_map = deopt_state_map(
            MInstId(7),
            StateId(11),
            4,
            32,
            value_locations.clone(),
            BTreeMap::new(),
        );
        ExitTransferInput {
            function_id: 3,
            exit_map,
            phase: NativeResumePhase::BeforeInstruction,
            resume_pc: Pc::new(0, 4),
            frame_regs: regs,
            handlers: Vec::new(),
            live: vec![LiveMachineValue {
                value_id: ValueId(0),
                loc: MachineLoc::stack(-8),
                payload: MachineValuePayload::Int64(42),
            }],
            value_to_register: [(ValueId(0), 0u32)].into_iter().collect(),
            already_printed: false,
            heap_owner: 0,
            relocation_epoch: 0,
            bytecode_version: 1,
            bytecode_hash: [0u8; 32],
            realm_global: None,
            pending_finally: vec![None],
            materialized: Vec::new(),
        }
    }

    #[test]
    fn a_complete_scalar_exit_builds_a_valid_record() {
        let mut h = heap();
        let exit = build_native_vm_exit(&mut h, &scalar_input(vec![Value::Int(42)])).expect("build");
        assert_eq!(exit.function_id, 3);
        assert_eq!(exit.frames.len(), 1);
        assert_eq!(exit.frames[0].regs, vec![Value::Int(42)]);
        assert_eq!(exit.frames[0].pc.to_u64(), 4);
        assert_eq!(exit.machine_values.len(), 1);
        assert_eq!(exit.value_to_register[&ValueId(0)], 0);
        assert!(exit.canonical_roots.is_empty());
        assert!(exit.active_leases.is_empty());
        assert!(exit.unresolved_guards.is_empty());
        assert!(!exit.already_printed);
        // The pinned set is empty, so nothing leaks.
        assert_eq!(h.object_count(), 0);
    }

    #[test]
    fn an_incomplete_exit_map_is_declined() {
        let mut h = heap();
        let mut input = scalar_input(vec![Value::Int(42)]);
        input.exit_map.unresolved = vec![ValueId(9)];
        let err = build_native_vm_exit(&mut h, &input).expect_err("decline");
        assert_eq!(
            err,
            ProducerDecline::IncompleteExitMap {
                unresolved: vec![ValueId(9)]
            }
        );
    }

    #[test]
    fn a_native_completion_is_not_a_transfer() {
        let mut h = heap();
        let mut input = scalar_input(vec![Value::Int(42)]);
        input.exit_map.kind = ExitKind::Return;
        assert_eq!(
            build_native_vm_exit(&mut h, &input).expect_err("decline"),
            ProducerDecline::ExitDoesNotTransfer
        );
    }

    #[test]
    fn a_zero_frame_size_is_declined() {
        let mut h = heap();
        let mut input = scalar_input(vec![Value::Int(42)]);
        input.exit_map.frame_size = 0;
        assert_eq!(
            build_native_vm_exit(&mut h, &input).expect_err("decline"),
            ProducerDecline::ZeroFrameSize
        );
    }

    #[test]
    fn a_pc_disagreement_is_declined() {
        let mut h = heap();
        let mut input = scalar_input(vec![Value::Int(42)]);
        input.resume_pc = Pc::new(0, 9);
        assert_eq!(
            build_native_vm_exit(&mut h, &input).expect_err("decline"),
            ProducerDecline::ResumePcMismatch {
                map_pc: 4,
                frame_pc: 9
            }
        );
    }

    #[test]
    fn a_location_outside_the_frame_is_declined() {
        let mut h = heap();
        let mut input = scalar_input(vec![Value::Int(42)]);
        input.live[0].loc = MachineLoc::stack(-64);
        assert_eq!(
            build_native_vm_exit(&mut h, &input).expect_err("decline"),
            ProducerDecline::InvalidLocation {
                value: ValueId(0)
            }
        );
    }

    #[test]
    fn a_different_in_bounds_machine_slot_is_not_the_verified_state_map() {
        let mut h = heap();
        let mut input = scalar_input(vec![Value::Int(42)]);
        // Same value ID, same payload, same legal frame, but the source
        // instruction's physical spill home was rbp-8, NOT rbp-16. The old
        // producer accepted this because it checked only value ID sets.
        input.live[0].loc = MachineLoc::stack(-16);
        assert_eq!(
            build_native_vm_exit(&mut h, &input).expect_err("a forged spill offset must decline"),
            ProducerDecline::LocationMismatch {
                value: ValueId(0),
                expected: MachineLoc::stack(-8),
                actual: MachineLoc::stack(-16),
            }
        );
        assert_eq!(h.active_root_count(), 0);
    }

    #[test]
    fn same_value_from_a_different_register_class_is_not_a_valid_location() {
        let mut h = heap();
        let mut input = scalar_input(vec![Value::Int(42)]);
        input.live[0].loc = MachineLoc::reg(RegClass::Gpr);
        assert_eq!(
            build_native_vm_exit(&mut h, &input).expect_err("wrong register home must decline"),
            ProducerDecline::LocationMismatch {
                value: ValueId(0),
                expected: MachineLoc::stack(-8),
                actual: MachineLoc::reg(RegClass::Gpr),
            }
        );
    }

    #[test]
    fn an_out_of_frame_vm_register_is_never_silently_skipped() {
        let mut h = heap();
        let mut input = scalar_input(vec![Value::Undefined]);
        // Before the fix a fully Undefined frame made the coverage pass
        // vacuous; the out-of-range assignment was skipped by get_mut.
        input.value_to_register.insert(ValueId(0), 8);
        assert_eq!(
            build_native_vm_exit(&mut h, &input).expect_err("out-of-frame register must decline"),
            ProducerDecline::RegisterOutOfBounds {
                register: 8,
                register_count: 1,
            }
        );
        assert_eq!(h.active_root_count(), 0);
    }

    #[test]
    fn a_live_register_without_a_location_is_declined() {
        let mut h = heap();
        let err = build_native_vm_exit(&mut h, &scalar_input(vec![Value::Int(42), Value::Int(7)]))
            .expect_err("decline");
        assert_eq!(err, ProducerDecline::UncoveredRegister { register: 1 });
    }

    #[test]
    fn a_register_that_disagrees_with_the_payload_is_declined() {
        let mut h = heap();
        let err = build_native_vm_exit(&mut h, &scalar_input(vec![Value::Int(43)]))
            .expect_err("decline");
        assert_eq!(
            err,
            ProducerDecline::RegisterValueMismatch { register: 0 }
        );
    }

    #[test]
    fn two_values_in_one_register_is_declined() {
        let mut h = heap();
        let mut input = scalar_input(vec![Value::Int(42), Value::Undefined]);
        input.live.push(LiveMachineValue {
            value_id: ValueId(1),
            loc: MachineLoc::stack(-16),
            payload: MachineValuePayload::Int64(7),
        });
        input.value_to_register.insert(ValueId(1), 0);
        input.exit_map
            .value_locations
            .insert(ValueId(1), MachineLoc::stack(-16));
        assert_eq!(
            build_native_vm_exit(&mut h, &input).expect_err("decline"),
            ProducerDecline::DuplicateRegister { register: 0 }
        );
    }

    #[test]
    fn a_payload_the_map_never_named_is_declined() {
        let mut h = heap();
        let mut input = scalar_input(vec![Value::Int(42)]);
        input.live.push(LiveMachineValue {
            value_id: ValueId(5),
            loc: MachineLoc::stack(-16),
            payload: MachineValuePayload::Int64(7),
        });
        input.value_to_register.insert(ValueId(5), 1);
        assert_eq!(
            build_native_vm_exit(&mut h, &input).expect_err("decline"),
            ProducerDecline::MissingRegister { value: ValueId(5) }
        );
    }

    #[test]
    fn signed_zero_and_nan_payloads_survive_bit_exactly() {
        let mut h = heap();
        let neg_zero = (-0.0f64).to_bits();
        let mut input = scalar_input(vec![Value::Float(-0.0)]);
        input.live[0].payload = MachineValuePayload::Float64(neg_zero);
        let exit = build_native_vm_exit(&mut h, &input).expect("build");
        match &exit.machine_values[&ValueId(0)] {
            Value::Float(f) => assert_eq!(f.to_bits(), neg_zero),
            other => panic!("expected Float, got {other:?}"),
        }

        // A different bit pattern in the same register is a mismatch, not a
        // silent coercion.
        let mut input = scalar_input(vec![Value::Float(-0.0)]);
        input.live[0].payload = MachineValuePayload::Float64(0.0f64.to_bits());
        assert_eq!(
            build_native_vm_exit(&mut h, &input).expect_err("decline"),
            ProducerDecline::RegisterValueMismatch { register: 0 }
        );
    }

    #[test]
    fn an_object_payload_without_a_gc_ref_location_is_declined() {
        let mut h = heap();
        let object = h.allocate(0, 0);
        let mut input = scalar_input(vec![Value::Object(object)]);
        input.live[0].payload = MachineValuePayload::Object(object);
        assert_eq!(
            build_native_vm_exit(&mut h, &input).expect_err("decline"),
            ProducerDecline::ObjectNotInGcRefMap {
                value: ValueId(0)
            }
        );
    }

    #[test]
    fn an_object_payload_pins_exactly_one_root() {
        let mut h = heap();
        let object = h.allocate(0, 0);
        let mut input = scalar_input(vec![Value::Object(object)]);
        input.live[0].payload = MachineValuePayload::Object(object);
        // The GC-ref map must name the SAME location the value map names: the
        // receiver treats a disagreement as an untraceable root.
        input.exit_map
            .gc_ref_locations
            .insert(ValueId(0), MachineLoc::stack(-8));
        let exit = build_native_vm_exit(&mut h, &input).expect("build");
        assert_eq!(exit.canonical_roots.len(), 1);
        assert_eq!(exit.canonical_roots[0].0, object);
        assert_eq!(h.resolve_root(exit.canonical_roots[0].1), Some(object));
    }

    #[test]
    fn a_gc_ref_location_that_disagrees_with_the_value_map_is_declined() {
        let mut h = heap();
        let object = h.allocate(0, 0);
        let mut input = scalar_input(vec![Value::Object(object)]);
        input.live[0].payload = MachineValuePayload::Object(object);
        input.exit_map
            .gc_ref_locations
            .insert(ValueId(0), MachineLoc::reg(RegClass::Gpr));
        assert_eq!(
            build_native_vm_exit(&mut h, &input).expect_err("decline"),
            ProducerDecline::UntraceableGcRef {
                value: ValueId(0)
            }
        );
    }

    #[test]
    fn a_stale_object_root_is_released_not_leaked() {
        let mut h = heap();
        let object = h.allocate(0, 0);
        let mut input = scalar_input(vec![Value::Object(object)]);
        input.live[0].payload = MachineValuePayload::Object(object);
        input.exit_map
            .gc_ref_locations
            .insert(ValueId(0), MachineLoc::stack(-8));
        // Force the pin to fail by asking for an object that does not exist.
        input.live[0].payload = MachineValuePayload::Object(ObjectRef(999));
        input.frame_regs = vec![Value::Object(ObjectRef(999))];
        assert_eq!(
            build_native_vm_exit(&mut h, &input).expect_err("decline"),
            ProducerDecline::RootPinFailed { object: 999 }
        );
        // Nothing was left pinned behind the refusal.
        assert_eq!(h.active_root_count(), 0);
    }

    #[test]
    fn a_multi_activation_transfer_is_declined() {
        let mut h = heap();
        let mut input = scalar_input(vec![Value::Int(42)]);
        input.pending_finally = vec![None, None];
        assert_eq!(
            build_native_vm_exit(&mut h, &input).expect_err("decline"),
            ProducerDecline::MalformedPendingCompletion
        );
    }

    #[test]
    fn an_after_call_phase_gets_its_own_tag() {
        assert_eq!(
            transfer_phase_for(&NativeResumePhase::AfterCall {
                origin: Pc::new(0, 1)
            }),
            1
        );
        assert_eq!(
            transfer_phase_for(&NativeResumePhase::Throw {
                origin: Pc::new(0, 1),
                value: Value::Undefined
            }),
            2
        );
        assert_eq!(transfer_phase_for(&NativeResumePhase::BeforeInstruction), 0);
    }

    #[test]
    fn the_exit_kind_matches_the_resume_phase() {
        let state = StateId(3);
        assert_eq!(
            exit_kind_for_phase(&NativeResumePhase::BeforeInstruction, state),
            ExitKind::Deopt(state)
        );
        assert_eq!(
            exit_kind_for_phase(
                &NativeResumePhase::Throw {
                    origin: Pc::new(0, 0),
                    value: Value::Undefined
                },
                state
            ),
            ExitKind::Exception
        );
        assert_eq!(
            exit_kind_for_phase(&NativeResumePhase::HandlerEntry, state),
            ExitKind::Exception
        );
    }

    #[test]
    fn a_deopt_state_map_is_self_consistent() {
        let map = deopt_state_map(
            MInstId(1),
            StateId(2),
            8,
            16,
            locs(&[(0, MachineLoc::stack(-8))]),
            BTreeMap::new(),
        );
        assert!(map.is_complete());
        assert!(map.transfers_to_vm());
        assert_eq!(map.kind, ExitKind::Deopt(StateId(2)));
        assert_eq!(map.state_id, StateId(2));
        assert_eq!(map.transfer_phase, 0);
        assert_eq!(map.bytecode_pc, 8);
    }
}