//! MSSA Continuation Links — C1 Callback-Return Protocol Extension
//!
//! Extends the MSSA continuation model with callback return state maps.
//! Native code at callback return: checks dependency versions, jumps to
//! deopt stub if changed.
//!
//! It also carries the **C4 State Reconciliation** layer: for every exit a
//! native function can take (trap, deopt, throw, return) it records the
//! logical state that must be reconstructed in the JX-VM and the machine
//! locations the backend actually produced for the values that state needs.
//! A value with no machine location is recorded as unresolved and the exit is
//! refused — the alternative is a transfer that silently drops state.

// The frame layout lives beside this module. It is declared here rather than
// in `mssa.rs` (owned by another agent this round) so that the C4
// machine-state layer is actually compiled: as a bare file it was orphaned —
// nothing in the crate built it, so its "simplified" spill/GC-offset answers
// were never exercised.
#[path = "frame.rs"]
pub mod frame;

use crate::backend::mssa::{
    ContKind, ContinuationLink, FuncId, MFunction, MInstId, MOp, MType, MValueId, RegClass,
    Safepoint, SpillSlot, StateId, UnwindInfo,
};
use crate::ir::pcssa::ids::{InstId, ValueId};
use crate::ir::pcssa::effects::EffectSummary;
use crate::ir::pcssa::runtime::WorldId;
use crate::runtime::value::Heap;
use crate::vm::bytecode::BytecodeModule;
use crate::vm::native_transfer::verified_bytecode_hash;
use std::collections::{BTreeMap, BTreeSet};

pub use frame::{
    CompleteLiveness, FrameBoundsError, FrameContractError, FrameLayout, Liveness, LocKind,
};
use frame::MachineLoc as FrameMachineLoc;

/// Extended continuation kind for callback returns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub enum CallbackContKind {
    /// Normal callback return — recheck dependencies, continue
    CallbackReturn,
    /// Callback return with assumption invalidated — deopt
    CallbackDeopt,
    /// Callback threw exception — propagate
    CallbackException,
}

/// Dependency version check emitted at callback return.
/// Native code compares the current version against the version at call site.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct DependencyVersionCheck {
    /// The dependency being checked
    pub dependency_id: u32,
    /// Kind of dependency (for the check logic)
    pub kind: DependencyCheckKind,
    /// Expected version at call site
    pub expected_version: u64,
    /// Machine location of the version counter (global or in object header)
    pub version_location: MachineLoc,
    /// Machine location of the object/value to check (for shape/prototype)
    pub object_location: Option<MachineLoc>,
    /// Deopt continuation to jump to if check fails
    pub deopt_continuation: StateId,
}

/// Kind of version check for a dependency.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub enum DependencyCheckKind {
    /// Check object's shape_id matches expected
    ShapeId,
    /// Check prototype chain shape_ids match expected
    PrototypeChain,
    /// Check array element kind matches expected
    ArrayKind,
    /// Check ArrayBuffer/TypedArray backing store not detached/resized
    StableBacking,
    /// Check array length >= index (in-bounds)
    InBounds,
    /// Check value is not null/undefined
    NonNull,
    /// Check callee function pointer unchanged
    CallTarget,
    /// Check world version unchanged
    WorldVersion,
    /// Check effect summary — no observable effects occurred
    EffectFree,
}

/// Machine location for a value at a safepoint/callback return.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub enum MachineLoc {
    Reg(RegClass),
    Stack(i32),      // Offset from frame base (negative = below FP)
    Const(u64),      // Immediate constant
    Global(u32),     // Global symbol index
}

/// State map at a callback return point.
/// Maps logical SSA values to machine locations for continuation reconstruction.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CallbackStateMap {
    /// Logical state ID (maps to PC-SSA state)
    pub state_id: StateId,
    /// Bytecode PC at the callback call site
    pub bytecode_pc: u64, // Pc::to_u64()
    /// Transfer phase at the call site
    pub transfer_phase: u8, // TransferPhase as u8
    /// Live SSA values → machine locations
    pub value_locations: BTreeMap<ValueId, MachineLoc>,
    /// Live GC references → machine locations
    pub gc_ref_locations: BTreeMap<ValueId, MachineLoc>,
    /// Dependency version checks to perform on return
    pub dependency_checks: Vec<DependencyVersionCheck>,
    /// Deopt continuation state ID (if any check fails)
    pub deopt_state: Option<StateId>,
    /// Exception continuation state ID (if exception thrown)
    pub exception_state: Option<StateId>,
}

/// Build a callback continuation link and state map.
/// 
/// This is called by the MSSA builder when lowering a PC-SSA call that
/// may invoke a callback (Proxy trap, host call, iterator, async, etc.).
pub fn build_callback_continuation(
    mfunc: &mut MFunction,
    from_state: StateId,
    to_state: StateId,
    deps: &[CallbackDependency],
    bytecode_pc: u64,
    transfer_phase: u8,
    live_values: &BTreeMap<ValueId, MValueId>,
    live_gc_refs: &BTreeSet<ValueId>,
    value_locations: &BTreeMap<ValueId, MachineLoc>,
    gc_ref_locations: &BTreeMap<ValueId, MachineLoc>,
) -> CallbackStateMap {
    // Create the continuation link
    let link = ContinuationLink {
        from_state,
        to_state,
        kind: ContKind::Normal, // Base kind; callback-specific info in state map
    };
    mfunc.continuation_links.push(link);
    
    // Build dependency version checks
    let mut dependency_checks = Vec::new();
    for (idx, dep) in deps.iter().enumerate() {
        let check = DependencyVersionCheck {
            dependency_id: idx as u32,
            kind: dep.check_kind,
            expected_version: dep.expected_version,
            version_location: dep.version_location,
            object_location: dep.object_location,
            deopt_continuation: dep.deopt_state,
        };
        dependency_checks.push(check);
    }
    
    // Determine deopt and exception continuation states
    let deopt_state = deps.first().map(|d| d.deopt_state);
    let exception_state = deps.first().map(|d| d.exception_state).flatten();
    
    CallbackStateMap {
        state_id: to_state,
        bytecode_pc,
        transfer_phase,
        value_locations: value_locations.clone(),
        gc_ref_locations: gc_ref_locations.clone(),
        dependency_checks,
        deopt_state,
        exception_state,
    }
}

/// Dependency information for callback continuation building.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CallbackDependency {
    /// Kind of dependency check
    pub check_kind: DependencyCheckKind,
    /// Expected version at call site
    pub expected_version: u64,
    /// Machine location of the version counter
    pub version_location: MachineLoc,
    /// Machine location of the object (for shape/prototype checks)
    pub object_location: Option<MachineLoc>,
    /// Deopt continuation state if check fails
    pub deopt_state: StateId,
    /// Exception continuation state if exception thrown
    pub exception_state: Option<StateId>,
}

/// Emit native code sequence for callback return dependency checks.
/// 
/// This generates the machine instructions that:
/// 1. Load each dependency's current version
/// 2. Compare against expected version
/// 3. Jump to deopt stub if mismatch
/// 4. Continue to normal resumption if all match
pub fn emit_callback_return_checks(
    mfunc: &mut MFunction,
    block: crate::backend::mssa::MBlockId,
    state_map: &CallbackStateMap,
    deopt_stub_block: crate::backend::mssa::MBlockId,
) {
    for check in &state_map.dependency_checks {
        // Load current version from version_location
        let version_val = emit_load_version(mfunc, block, &check.version_location);
        
        // Compare with expected_version
        let expected_val = emit_const_version(mfunc, block, check.expected_version);
        
        // ICmp Eq
        let cmp_inst = mfunc.add_inst(
            block,
            crate::backend::mssa::MOp::ICmp {
                op: crate::backend::mssa::CmpOp::Eq,
                ty: MType::I64,
                a: version_val,
                b: expected_val,
            },
            MType::I8,
        );
        
        // Guard: if not equal, jump to deopt
        let guard_inst = mfunc.add_inst(
            block,
            crate::backend::mssa::MOp::Guard {
                cond: MValueId(cmp_inst.0),
                trap: check.deopt_continuation.0 as u64,
            },
            MType::Void,
        );
        
        // The Guard op will be lowered to a conditional branch to deopt_stub_block
        // by the backend. The trap ID encodes the deopt continuation.
        let _ = guard_inst; // suppress unused warning
    }
}

/// Emit a load of a version counter from a machine location.
fn emit_load_version(
    mfunc: &mut MFunction,
    block: crate::backend::mssa::MBlockId,
    loc: &MachineLoc,
) -> MValueId {
    let inst_id = match loc {
        MachineLoc::Reg(_reg) => {
            // Version in a register — find or create the value
            // In practice, this would be a parameter or a value computed earlier
            // For now, create a placeholder load from a fixed register
            mfunc.add_inst(
                block,
                crate::backend::mssa::MOp::Load {
                    ty: MType::I64,
                    addr: MValueId(0), // Frame base register
                    offset: 0,         // Would be computed from reg allocation
                },
                MType::I64,
            )
        }
        MachineLoc::Stack(offset) => {
            // Version on stack
            mfunc.add_inst(
                block,
                crate::backend::mssa::MOp::Load {
                    ty: MType::I64,
                    addr: MValueId(0), // Frame base
                    offset: *offset as i64,
                },
                MType::I64,
            )
        }
        MachineLoc::Const(val) => {
            // Constant version (compile-time known)
            mfunc.add_inst(
                block,
                crate::backend::mssa::MOp::Const {
                    ty: MType::I64,
                    imm: crate::backend::mssa::ConstImm::Int(*val as i64),
                },
                MType::I64,
            )
        }
        MachineLoc::Global(idx) => {
            // Global symbol — load from global data
            mfunc.add_inst(
                block,
                crate::backend::mssa::MOp::Load {
                    ty: MType::I64,
                    addr: MValueId(0), // Global base register
                    offset: *idx as i64 * 8,
                },
                MType::I64,
            )
        }
    };
    // The def of MInstId(n) is MValueId(n)
    MValueId(inst_id.0)
}

/// Emit a constant version value.
fn emit_const_version(
    mfunc: &mut MFunction,
    block: crate::backend::mssa::MBlockId,
    version: u64,
) -> MValueId {
    let inst_id = mfunc.add_inst(
        block,
        crate::backend::mssa::MOp::Const {
            ty: MType::I64,
            imm: crate::backend::mssa::ConstImm::Int(version as i64),
        },
        MType::I64,
    );
    // The def of MInstId(n) is MValueId(n)
    MValueId(inst_id.0)
}

/// Extend UnwindInfo with callback-specific metadata.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CallbackUnwindInfo {
    /// Base unwind info
    pub base: UnwindInfo,
    /// Callback state maps at each callback call site
    pub callback_state_maps: BTreeMap<MInstId, CallbackStateMap>,
    /// Deopt stub entry points
    pub deopt_stubs: BTreeMap<StateId, MInstId>,
}

/// Build callback-aware unwind info for a function.
pub fn build_callback_unwind_info(
    mfunc: &MFunction,
    func_id: FuncId,
    callback_state_maps: BTreeMap<MInstId, CallbackStateMap>,
) -> CallbackUnwindInfo {
    let base = mfunc.build_unwind_info(func_id);
    
    // Collect deopt stub entry points from continuation links
    let mut deopt_stubs = BTreeMap::new();
    for link in &mfunc.continuation_links {
        if matches!(link.kind, ContKind::Deopt) {
            deopt_stubs.insert(link.to_state, MInstId(link.from_state.0));
        }
    }
    
    CallbackUnwindInfo {
        base,
        callback_state_maps,
        deopt_stubs,
    }
}

/// Verify that all callback return points have valid state maps.
pub fn verify_callback_state_maps(
    mfunc: &MFunction,
    state_maps: &BTreeMap<MInstId, CallbackStateMap>,
) -> Result<(), CallbackVerifyError> {
    for (inst_id, state_map) in state_maps {
        // Verify the instruction is a Call that may callback
        let inst = mfunc.insts.get(inst_id).ok_or(CallbackVerifyError::MissingInstruction(*inst_id))?;
        
        if !matches!(inst.op, MOp::Call { .. }) {
            return Err(CallbackVerifyError::NotACallSite(*inst_id));
        }
        
        // Verify all live values have locations
        for (value_id, loc) in &state_map.value_locations {
            // Check that the location is valid for the value's type
            if let Some(inst) = mfunc.insts.get(&MInstId(value_id.0)) {
                let expected_class = inst.ty.reg_class();
                match loc {
                    MachineLoc::Reg(reg) => {
                        if *reg != expected_class && *reg != RegClass::Stack {
                            return Err(CallbackVerifyError::RegisterClassMismatch {
                                value: *value_id,
                                expected: expected_class,
                                actual: *reg,
                            });
                        }
                    }
                    MachineLoc::Stack(_) => {
                        // Stack is always valid (spilled)
                    }
                    MachineLoc::Const(_) => {
                        // Constants are valid
                    }
                    MachineLoc::Global(_) => {
                        // Globals are valid for immutable values
                    }
                }
            }
        }
        
        // Verify dependency checks have deopt continuations
        for check in &state_map.dependency_checks {
            if state_map.deopt_state.is_none() && check.kind != DependencyCheckKind::EffectFree {
                return Err(CallbackVerifyError::MissingDeoptContinuation(check.dependency_id));
            }
        }
    }
    Ok(())
}

/// Errors during callback state map verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CallbackVerifyError {
    MissingInstruction(MInstId),
    NotACallSite(MInstId),
    RegisterClassMismatch {
        value: ValueId,
        expected: RegClass,
        actual: RegClass,
    },
    MissingDeoptContinuation(u32),
}

// ============================================================================
// C4 State Reconciliation — exit state maps
// ============================================================================

/// Transfer phase of an exit, as the wire encoding used by the VM-side
/// resumer (`crate::ir::pcssa::edge::TransferPhase`).
pub const PHASE_BEFORE_INSTRUCTION: u8 = 0;
/// See [`PHASE_BEFORE_INSTRUCTION`].
pub const PHASE_AFTER_INSTRUCTION: u8 = 1;
/// See [`PHASE_BEFORE_INSTRUCTION`].
pub const PHASE_EXCEPTIONAL_COMPLETION: u8 = 2;

/// What kind of control transfer an exit performs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub enum ExitKind {
    /// `MOp::Trap` — a guard or assumption failed at runtime.
    Trap(u64),
    /// `MOp::Deopt` — a speculative assumption failed; resume in the VM at
    /// the continuation the instruction names.
    Deopt(StateId),
    /// `MOp::Throw` — an exception leaves native code.
    Exception,
    /// `MOp::Ret` — normal completion; the return value is the transfer.
    Return,
}

impl ExitKind {
    /// The phase the VM must resume in for this kind of exit.
    pub fn transfer_phase(&self) -> u8 {
        match self {
            ExitKind::Trap(_) | ExitKind::Deopt(_) => PHASE_BEFORE_INSTRUCTION,
            ExitKind::Exception => PHASE_EXCEPTIONAL_COMPLETION,
            ExitKind::Return => PHASE_AFTER_INSTRUCTION,
        }
    }

    /// True when the exit hands control to the generic path rather than
    /// completing natively.
    pub fn transfers_to_vm(&self) -> bool {
        !matches!(self, ExitKind::Return)
    }
}

/// C4 state map at one native exit: the logical state (PC-SSA) mapped onto
/// the machine state the backend produced.
///
/// The invariant the packager relies on: `unresolved` is empty. A non-empty
/// `unresolved` means the backend could not place a live value, so the exit
/// is not admissible and must be declined rather than emitted.
///
/// Locations are stored in the frame layer's vocabulary
/// (`mssa::MachineLoc`, the same type `Safepoint::live_values` uses) so the
/// stack map, the unwind info and this table cannot describe the same value
/// two different ways. [`ExitStateMap::canonical_values`] converts to the
/// wire form for the transfer record.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ExitStateMap {
    /// The instruction that leaves native code.
    pub exit: MInstId,
    /// What kind of transfer this exit performs.
    pub kind: ExitKind,
    /// Logical state to resume in the JX-VM.
    pub state_id: StateId,
    /// Bytecode PC at the transfer point.
    pub bytecode_pc: u64,
    /// Phase the VM resumes in.
    pub transfer_phase: u8,
    /// Live values → machine locations.
    pub value_locations: BTreeMap<ValueId, FrameMachineLoc>,
    /// Live GC references → machine locations (a subset of `value_locations`).
    pub gc_ref_locations: BTreeMap<ValueId, FrameMachineLoc>,
    /// Live values the backend could not place. Non-empty ⇒ not admissible.
    pub unresolved: Vec<ValueId>,
    /// Frame size the locations are relative to.
    pub frame_size: u32,
}

impl ExitStateMap {
    /// True when every live value has a machine location.
    pub fn is_complete(&self) -> bool {
        self.unresolved.is_empty()
    }

    /// True when this exit hands control back to the JX-VM.
    pub fn transfers_to_vm(&self) -> bool {
        self.kind.transfers_to_vm()
    }

    /// Wire-form locations for the transfer record.
    pub fn canonical_values(&self) -> BTreeMap<ValueId, MachineLoc> {
        self.value_locations
            .iter()
            .filter_map(|(v, l)| reconcile_machine_loc(l).map(|c| (*v, c)))
            .collect()
    }

    /// Wire-form locations of the GC references.
    pub fn canonical_gc_refs(&self) -> BTreeMap<ValueId, MachineLoc> {
        self.gc_ref_locations
            .iter()
            .filter_map(|(v, l)| reconcile_machine_loc(l).map(|c| (*v, c)))
            .collect()
    }
}

/// Every exit of one MSSA function, keyed by the exiting instruction.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ExitStateTable {
    pub exits: BTreeMap<MInstId, ExitStateMap>,
}

impl ExitStateTable {
    /// Look up the state map for an exit instruction.
    pub fn get(&self, exit: MInstId) -> Option<&ExitStateMap> {
        self.exits.get(&exit)
    }

    /// Every exit that transfers to the VM, in instruction order.
pub fn vm_transfers(&self) -> impl Iterator<Item = &ExitStateMap> {
        self.exits.values().filter(|m| m.transfers_to_vm())
    }

    /// Every exit that hands control to the JX-VM, paired with the instruction
    /// that performs it, in instruction order.
    ///
    /// A producer iterates this to decide which exits get a wire record: the
    /// instruction id is the key the lowering site recognises, and an exit
    /// that does not transfer keeps its generic runtime path.
    pub fn vm_transfer_exits(&self) -> impl Iterator<Item = (MInstId, &ExitStateMap)> {
        self.exits
            .iter()
            .filter(|(_, m)| m.transfers_to_vm())
            .map(|(inst, map)| (*inst, map))
    }

    /// True when every mapped exit is admissible.
    pub fn all_complete(&self) -> bool {
        self.exits.values().all(|m| m.is_complete())
    }
}

// ============================================================================
// Native→VM transfer identity — what the receiver validates before anything
// else, and therefore what every emitted transfer record must carry.
// ============================================================================

/// The bytecode and heap identity a native→VM transfer must carry.
///
/// `vm::native_transfer::validate_native_vm_exit` compares these five fields
/// *first*: the module version, the blake3 hash of the complete encoded
/// module, the receiving heap's owner id, that heap's relocation epoch, and
/// the function the exit resumes. A record that cannot name them is refused
/// by the receiver, so a producer that cannot establish them must decline
/// the transfer rather than emit a record the VM will throw away.
///
/// There is deliberately no `Default`: an identity is either established
/// from a real module and a real heap, or it does not exist. A zeroed hash
/// would be a claim about a module that was never encoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeExitIdentity {
    /// `BytecodeModule::version` of the module the native code was compiled
    /// against.
    pub bytecode_version: u32,
    /// blake3 of `module.encode()` — the receiver's `verified_bytecode_hash`.
    pub bytecode_hash: [u8; 32],
    /// `Heap::owner_id` of the heap the transfer lands in.
    pub heap_owner: u64,
    /// `Heap::relocation_epoch` of that heap.
    pub relocation_epoch: u64,
    /// `Frame::func` of the frame the exit resumes into.
    pub function_id: u32,
}

impl NativeExitIdentity {
    /// Establish the identity for a transfer out of `function_id` into `heap`.
    ///
    /// The hash is the receiver's own [`verified_bytecode_hash`], so a
    /// producer cannot invent a hash the receiver would not recompute from
    /// the same bytes. The heap fields are read from the heap itself rather
    /// than passed in, so a caller that cached an epoch cannot stamp a stale
    /// one into a record.
    pub fn establish(module: &BytecodeModule, heap: &Heap, function_id: u32) -> Self {
        NativeExitIdentity {
            bytecode_version: module.version,
            bytecode_hash: verified_bytecode_hash(module),
            heap_owner: heap.owner_id(),
            relocation_epoch: heap.relocation_epoch(),
            function_id,
        }
    }
}

// ============================================================================
// Payload tags — what one live value's machine word *is*
// ============================================================================

/// Payload tag: the word is an integer machine value.
///
/// Zero is deliberate. A record written before the tag existed carries zero in
/// every location's reserved word, and zero must therefore mean exactly what
/// such a record always meant: an integer word and nothing more. That is also
/// why the record-level version exists — see
/// [`crate::backend::llvm::gc::TRANSFER_WIRE_VERSION`] — so an old record is
/// refused outright rather than read as a tagged one.
pub const PAYLOAD_TAG_I64: u32 = 0;

/// Payload tag: the word is a heap-object reference — a *root handle*.
///
/// The receiver resolves the word against the receiving heap and pins it
/// before the VM resumes; a word that names no live object in that heap is
/// refused, never guessed at. This is the tag that lets a bytecode register
/// cross the wire at all: every value at the bytecode boundary is `MType::Ptr`
/// (`lower::bytecode_to_pcssa::BOUNDARY_TY`), so without it no exit of a
/// bytecode-derived unit could transfer and every covered throw would keep an
/// unresolvable generic trap.
pub const PAYLOAD_TAG_PTR_ROOT: u32 = 1;

/// The wire exit tag that [`crate::backend::llvm::gc::TransferRecord::from_exit`]
/// writes for `kind`, or `None` when the tag does not fit the wire field.
///
/// The lowering site and the producer must agree on this tag: a trap id that
/// does not fit `u32` has no wire tag, so that exit cannot be transferred and
/// must keep its generic runtime trap. Returning `None` here — rather than
/// truncating — is what makes the disagreement impossible to express.
pub fn wire_exit_tag(kind: &ExitKind) -> Option<u32> {
    match kind {
        ExitKind::Trap(id) => u32::try_from(*id).ok(),
        ExitKind::Deopt(state) => Some(state.0),
        ExitKind::Exception => Some(u32::MAX - 1),
        ExitKind::Return => Some(u32::MAX),
    }
}

/// True when every live value of `map` has an integer machine type.
///
/// Retained under its original name because the producers
/// (`metal_dispatch::build_transfer_records` and its Cranelift twin) call it
/// as their payload gate. The gate now admits exactly the tagged vocabulary —
/// an integer word or a root handle — so it delegates to
/// [`exit_live_values_are_transferable`]. A float bit pattern, a vector or a
/// void still has no tag, and the exit that needs one keeps its generic
/// runtime trap rather than being guessed at.
pub fn exit_live_values_are_integer(mfunc: &MFunction, map: &ExitStateMap) -> bool {
    exit_live_values_are_transferable(mfunc, map)
}

/// True when every live value of `map` has a transferable payload tag.
///
/// This is the admission rule for the wire: an integer machine value
/// transfers as an integer word, a pointer transfers as a root handle the
/// receiver resolves and pins, and anything else has no tag at all — so the
/// exit is not admissible and keeps its generic runtime path, which is always
/// correct.
pub fn exit_live_values_are_transferable(mfunc: &MFunction, map: &ExitStateMap) -> bool {
    map.value_locations
        .keys()
        .all(|v| payload_tag_of(mfunc, *v).is_some())
}

/// The payload tag `value`'s machine type transfers under, or `None` when the
/// type has no honest wire form.
///
/// The tag is what lets a receiver read a live word without guessing: `I64`
/// is an integer word, `Ptr` is a heap-object reference (a root handle).
/// Everything else — a float bit pattern, a vector, a void — would need a tag
/// the wire does not have, so the producer declines that exit instead.
pub fn payload_tag_of(mfunc: &MFunction, value: ValueId) -> Option<u32> {
    match value_type(mfunc, value) {
        MType::I64 => Some(PAYLOAD_TAG_I64),
        MType::Ptr => Some(PAYLOAD_TAG_PTR_ROOT),
        _ => None,
    }
}

/// Convert the register allocator's location into the canonical
/// continuation-level [`MachineLoc`].
///
/// `None` means the allocator has no location for the value yet. That is a
/// legitimate intermediate state — the C4 packager must then decline the exit
/// rather than invent one.
pub fn reconcile_machine_loc(loc: &FrameMachineLoc) -> Option<MachineLoc> {
    match loc.kind {
        LocKind::Reg => loc.reg.map(MachineLoc::Reg),
        LocKind::Stack => loc.offset.map(MachineLoc::Stack),
        LocKind::Const => Some(MachineLoc::Const(0)),
    }
}

/// Record one value's machine location, or mark it unresolved when the frame
/// cannot describe that location.
///
/// A free function rather than a closure: the deopt-value pass below has to
/// read the maps it is filling, and a closure would hold a borrow across
/// those reads.
///
/// Reconciling here rather than only in the verifier is deliberate: an
/// inadmissible location never enters the table, so a consumer that skips
/// verification still cannot emit a stack map pointing at a slot that does
/// not hold the value.
fn record_value(
    layout: &FrameLayout,
    mfunc: &MFunction,
    value_locations: &mut BTreeMap<ValueId, FrameMachineLoc>,
    gc_ref_locations: &mut BTreeMap<ValueId, FrameMachineLoc>,
    unresolved: &mut Vec<ValueId>,
    value: ValueId,
    loc: &FrameMachineLoc,
    is_gc_ref: bool,
) {
    let ty = value_type(mfunc, value);
    if layout.reconcile(value, ty, loc).is_err() {
        unresolved.push(value);
        return;
    }
    value_locations.insert(value, *loc);
    if is_gc_ref {
        gc_ref_locations.insert(value, *loc);
    }
}

/// Build the C4 exit state table for one MSSA function.
///
/// `bytecode_pc` is the PC the function's entry state resumes at; each exit
/// derives its own PC from the instruction that leaves native code, so a
/// resumer landing on any exit reconstructs the state that instruction saw.
pub fn build_exit_state_table(
    mfunc: &MFunction,
    layout: &FrameLayout,
    bytecode_pc: u64,
) -> ExitStateTable {
    let mut table = ExitStateTable::default();

    for (block_id, inst_ids) in &mfunc.blocks {
        for (idx, &inst_id) in inst_ids.iter().enumerate() {
            let Some(inst) = mfunc.insts.get(&inst_id) else {
                continue;
            };
            let Some(kind) = exit_kind_of(&inst.op) else {
                continue;
            };

            let live = layout.liveness_at(mfunc, *block_id, idx);
            let mut value_locations: BTreeMap<ValueId, FrameMachineLoc> = BTreeMap::new();
            let mut gc_ref_locations: BTreeMap<ValueId, FrameMachineLoc> = BTreeMap::new();
            let mut unresolved: Vec<ValueId> = Vec::new();

            for (value, loc) in &live.values {
                let is_gc_ref = live.gc_refs.contains(value);
                record_value(
                    layout,
                    mfunc,
                    &mut value_locations,
                    &mut gc_ref_locations,
                    &mut unresolved,
                    *value,
                    loc,
                    is_gc_ref,
                );
            }

            // A `Deopt` names the values its stub needs explicitly. They are
            // live by construction, so they must have a location even when the
            // block-level liveness above did not reach them (a value defined
            // in a dominating block, say).
            if let MOp::Deopt { values, .. } = &inst.op {
                for v in values {
                    let value = ValueId(v.0);
                    if value_locations.contains_key(&value) {
                        continue;
                    }
                    let ty = value_type(mfunc, value);
                    let loc = layout.location_of(*v, ty);
                    record_value(
                        layout,
                        mfunc,
                        &mut value_locations,
                        &mut gc_ref_locations,
                        &mut unresolved,
                        value,
                        &loc,
                        ty == MType::Ptr,
                    );
                }
            }

            let state_id = match kind {
                ExitKind::Deopt(s) => s,
                ExitKind::Trap(id) => StateId(id as u32),
                _ => StateId(inst_id.0 as u32),
            };

            table.exits.insert(
                inst_id,
                ExitStateMap {
                    exit: inst_id,
                    kind,
                    state_id,
                    bytecode_pc: bytecode_pc + inst_id.0 as u64,
                    transfer_phase: kind.transfer_phase(),
                    value_locations,
                    gc_ref_locations,
                    unresolved,
                    frame_size: layout.frame_size(),
                },
            );
        }
    }

    table
}

/// F39: build only VM transfers whose bytecode origin and completion phase
/// are proven by a *verified* bytecode-derived PC-SSA function. Unlike the
/// legacy frame-only state builder, this NEVER infers `PC = base + MInstId`.
///
/// A bytecode-derived Throw has two independent witnesses: its source
/// `Throw` instruction at an exact `Pc`, and the exceptional CFG edge whose
/// origin is that instruction. The machine Throw is tied to its PC-SSA block
/// by the builder's stable block identity. Unknown exits (including guards,
/// deopts and generated terminators with no source witness) are deliberately
/// omitted. Their native generic fallback remains responsible for them; a
/// missing map is NOT permission to replay the entry instruction.
///
/// IMPORTANT: an exact PC is necessary but NOT sufficient for a VM transfer.
/// This layer cannot yet prove the mapping from native SSA values into every
/// live bytecode register, pending finally/realm state, and physical GC root
/// receipts. Mark all such candidates incomplete using a reserved unresolved
/// proof token, so TransferRecord::from_exit refuses them by construction.
/// A separate fully verified StateMap reconciler must discharge the token.
/// Never interpret these PC candidates as executable continuation records.
pub fn build_verified_exact_bytecode_exit_candidates(
    mfunc: &MFunction,
    layout: &FrameLayout,
    module: &BytecodeModule,
    lowered: &crate::lower::bytecode_to_pcssa::LoweredBytecodeFunction,
) -> Result<ExitStateTable, String> {
    use crate::ir::pcssa::ids::BlockId;
    use crate::lower::bytecode_to_pcssa::{verify_exact_bytecode_provenance, verify_lowered};
    use crate::vm::opcodes::Opcode;
    use crate::vm::opcodes::Instr;

    crate::vm::verify::verify_module(module)
        .map_err(|errors| format!("F39 invalid VM bytecode: {errors:?}"))?;
    verify_lowered(lowered).map_err(|e| format!("F39 invalid PC-SSA: {e}"))?;
    verify_exact_bytecode_provenance(module, lowered)
        .map_err(|e| format!("F39 invalid source correspondence: {e}"))?;
    let function = module.functions.get(lowered.func_idx as usize)
        .ok_or_else(|| "F39 source function is absent".to_string())?;

    let mut table = build_exit_state_table(mfunc, layout, 0);
    table.exits.retain(|id, map| {
        if !matches!(map.kind, ExitKind::Exception) || !map.is_complete() {
            return false;
        }
        let Some(machine) = mfunc.insts.get(id) else { return false };
        if !matches!(machine.op, MOp::Throw { .. }) { return false }
        // Lowering preserves each PC-SSA BlockId as its machine MBlockId.
        let source_block = BlockId(machine.block.0);
        let Some(source_inst) = lowered.view.blocks.get(&source_block)
            .and_then(|instructions| instructions.last()).copied() else { return false };
        if lowered.semantic_ops.get(&source_inst) != Some(&Opcode::Throw)
            || !matches!(lowered.completion.get(&source_inst), Some(crate::lower::bytecode_to_pcssa::CompletionKind::Throw))
            || !lowered.exceptional_edges.iter().any(|(edge, origin, handler)| {
                *origin == source_inst
                    && lowered.view.edges.get(edge) == Some(&(source_block, *handler))
            })
        {
            return false;
        }
        let Some(&pc) = lowered.bytecode_pc.get(&source_inst) else { return false };
        if !matches!(function.instr_at(pc), Some(Instr::Throw { .. })) {
            return false;
        }
        map.bytecode_pc = pc.to_u64();
        map.transfer_phase = PHASE_EXCEPTIONAL_COMPLETION;
        // This required bytecode-register reconciliation proof does not yet
        // exist. No machine value can legitimately discharge this reserved
        // sentinel. An incomplete candidate must not become a wire record.
        map.unresolved.push(ValueId(u32::MAX));
        true
    });
    Ok(table)
}

/// Classify an instruction as a native exit, if it is one.
pub fn exit_kind_of(op: &MOp) -> Option<ExitKind> {
    match op {
        MOp::Trap { trap_id } => Some(ExitKind::Trap(*trap_id)),
        MOp::Deopt { continuation, .. } => Some(ExitKind::Deopt(StateId(*continuation as u32))),
        MOp::Guard { trap, .. } => Some(ExitKind::Trap(*trap)),
        MOp::Throw { .. } => Some(ExitKind::Exception),
        MOp::Ret { .. } => Some(ExitKind::Return),
        _ => None,
    }
}

/// Why an exit state table is not admissible.
///
/// The vocabulary mirrors `artifact::reconcile::CoverageError` so the packager
/// and this verifier report the same failures for the same defects.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExitVerifyError {
    /// An exit instruction exists in the function but has no state map.
    ExitNotMapped(MInstId),
    /// The mapped instruction is not an exit at all.
    NotAnExit(MInstId),
    /// Live values the backend could not place.
    MissingValues {
        exit: MInstId,
        values: Vec<ValueId>,
    },
    /// Live GC references with no machine location.
    MissingGcRefs {
        exit: MInstId,
        refs: Vec<ValueId>,
    },
    /// A location the frame cannot describe.
    FrameBoundsViolation {
        exit: MInstId,
        value: ValueId,
        offset: i32,
        frame_size: u32,
    },
    /// A GC reference in a location the collector cannot trace.
    InvalidRootCategory { exit: MInstId, value: ValueId },
    /// A register location whose class does not match the value's type.
    RegisterClassMismatch {
        exit: MInstId,
        value: ValueId,
        expected: RegClass,
        actual: RegClass,
    },
    /// A register location that names no register class at all, so the
    /// backend has nothing to emit and the collector nothing to walk.
    MissingRegisterClass { exit: MInstId, value: ValueId },
    /// A stack location for a value this frame gave no spill slot. The offset
    /// can be perfectly in bounds and still name bytes that hold something
    /// else entirely.
    NoSpillSlot { exit: MInstId, value: ValueId },
    /// A stack location that names a slot this frame assigned to a different
    /// value. In bounds, so `reconcile` accepts it — and the resumer would
    /// read the wrong value.
    WrongSpillSlot {
        exit: MInstId,
        value: ValueId,
        offset: i32,
        slot_end: u32,
    },
    /// A deopt continuation link whose target state has no mapped exit.
    MissingDeoptTarget { state: StateId },
    /// The state map's frame size is not the frame the layout built.
    FrameSizeMismatch { exit: MInstId, map: u32, layout: u32 },
    /// A GC reference location that is not also a value location.
    GcRefNotInValues { exit: MInstId, value: ValueId },
    /// A live value the flow-sensitive analysis reaches but the map omits —
    /// the C4 F2 completeness failure.
    IncompleteMachineMap { exit: MInstId, missing: Vec<ValueId> },
    /// An exit that transfers to the VM has no wire tag, so the receiver
    /// cannot recognise it.
    NoWireExitTag { exit: MInstId },
    /// An exit that transfers to the VM carries a non-integer live value,
    /// which the wire record cannot describe.
    NonIntegerLiveValue { exit: MInstId, value: ValueId, ty: MType },
    /// A continuation link whose `from_state` names a state this function
    /// does not have, so the unwind metadata would send a resumer to a
    /// continuation that was never built.
    DanglingLinkSource { from: StateId, to: StateId },
    /// A continuation link whose `to_state` names a state this function does
    /// not have. A deopt link with this defect is reported as
    /// [`ExitVerifyError::MissingDeoptTarget`] instead; this variant covers
    /// every other kind.
    DanglingLinkTarget { from: StateId, to: StateId },
}

impl std::fmt::Display for ExitVerifyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ExitVerifyError::ExitNotMapped(i) => write!(f, "exit instruction {} has no state map", i.0),
            ExitVerifyError::NotAnExit(i) => write!(f, "instruction {} is mapped but is not an exit", i.0),
            ExitVerifyError::MissingValues { exit, values } => write!(
                f,
                "exit {} is missing machine locations for {} live values",
                exit.0,
                values.len()
            ),
            ExitVerifyError::MissingGcRefs { exit, refs } => write!(
                f,
                "exit {} is missing machine locations for {} live GC references",
                exit.0,
                refs.len()
            ),
            ExitVerifyError::FrameBoundsViolation { exit, value, offset, frame_size } => write!(
                f,
                "exit {} places value {} at offset {} outside the {}-byte frame",
                exit.0, value.0, offset, frame_size
            ),
            ExitVerifyError::InvalidRootCategory { exit, value } => write!(
                f,
                "exit {} places GC reference {} where the collector cannot trace it",
                exit.0, value.0
            ),
            ExitVerifyError::RegisterClassMismatch { exit, value, expected, actual } => write!(
                f,
                "exit {} places value {} in {:?} but its type wants {:?}",
                exit.0, value.0, actual, expected
            ),
            ExitVerifyError::MissingRegisterClass { exit, value } => write!(
                f,
                "exit {} places value {} in a register location that names no class",
                exit.0, value.0
            ),
            ExitVerifyError::NoSpillSlot { exit, value } => write!(
                f,
                "exit {} places value {} in a stack slot this frame never assigned",
                exit.0, value.0
            ),
            ExitVerifyError::WrongSpillSlot { exit, value, offset, slot_end } => write!(
                f,
                "exit {} places value {} at frame offset {}, not the end of its slot ({})",
                exit.0, value.0, offset, slot_end
            ),
            ExitVerifyError::MissingDeoptTarget { state } => {
                write!(f, "deopt continuation {:?} has no mapped exit", state)
            }
            ExitVerifyError::FrameSizeMismatch { exit, map, layout } => write!(
                f,
                "exit {} describes a {}-byte frame but the layout built {}-byte one",
                exit.0, map, layout
            ),
            ExitVerifyError::GcRefNotInValues { exit, value } => write!(
                f,
                "exit {} lists GC reference {} as a root but not as a live value",
                exit.0, value.0
            ),
            ExitVerifyError::IncompleteMachineMap { exit, missing } => write!(
                f,
                "exit {} omits {} live value(s) the frame analysis reaches",
                exit.0,
                missing.len()
            ),
            ExitVerifyError::NoWireExitTag { exit } => write!(
                f,
                "exit {} transfers to the VM but has no wire exit tag",
                exit.0
            ),
            ExitVerifyError::NonIntegerLiveValue { exit, value, ty } => write!(
                f,
                "exit {} transfers the {:?} value {} to the VM, which cannot carry it",
                exit.0, ty, value.0
            ),
            ExitVerifyError::DanglingLinkSource { from, to } => write!(
                f,
                "continuation link {:?} -> {:?} starts at a state this function does not have",
                from, to
            ),
            ExitVerifyError::DanglingLinkTarget { from, to } => write!(
                f,
                "continuation link {:?} -> {:?} ends at a state this function does not have",
                from, to
            ),
        }
    }
}

impl std::error::Error for ExitVerifyError {}

/// Verify an exit state table against the function and its frame layout.
///
/// This is the independent correctness check for C4: it re-derives what the
/// exits *should* say from the MSSA function and refuses the table when the
/// machine-state half disagrees. It never repairs anything — a caller that
/// gets `Err` must fall back to the generic path.
pub fn verify_exit_state_maps(
    mfunc: &MFunction,
    layout: &FrameLayout,
    table: &ExitStateTable,
) -> Result<(), ExitVerifyError> {
    // 1. Every exit instruction in the function must be mapped.
    for (block_id, inst_ids) in &mfunc.blocks {
        for (idx, &inst_id) in inst_ids.iter().enumerate() {
            let Some(inst) = mfunc.insts.get(&inst_id) else {
                continue;
            };
            let Some(kind) = exit_kind_of(&inst.op) else {
                continue;
            };
            let map = table
                .get(inst_id)
                .ok_or(ExitVerifyError::ExitNotMapped(inst_id))?;
            if map.kind != kind {
                return Err(ExitVerifyError::NotAnExit(inst_id));
            }

            // 2. No unresolved live values.
            if !map.unresolved.is_empty() {
                return Err(ExitVerifyError::MissingValues {
                    exit: inst_id,
                    values: map.unresolved.clone(),
                });
            }

            // 3. Every live GC reference has a location.
            let live = layout.liveness_at(mfunc, *block_id, idx);
            let missing_refs: Vec<ValueId> = live
                .gc_refs
                .iter()
                .filter(|v| !map.gc_ref_locations.contains_key(v))
                .copied()
                .collect();
            if !missing_refs.is_empty() {
                return Err(ExitVerifyError::MissingGcRefs {
                    exit: inst_id,
                    refs: missing_refs,
                });
            }

            // 4. Every location is one this frame can describe *for this
            //    value* — the same stricter test the D3 gate applies to
            //    safepoint maps, so a stack map and an exit state map cannot
            //    disagree about what "describable" means.
            for (value, loc) in &map.value_locations {
                let ty = value_type(mfunc, *value);
                layout.location_is_describable(*value, ty, loc).map_err(|e| match e {
                    FrameBoundsError::OutOfFrame { value, offset, frame_size } => {
                        ExitVerifyError::FrameBoundsViolation { exit: inst_id, value, offset, frame_size }
                    }
                    FrameBoundsError::InvalidRootCategory { value } => {
                        ExitVerifyError::InvalidRootCategory { exit: inst_id, value }
                    }
                    FrameBoundsError::RegisterClassMismatch { value, expected, actual } => {
                        ExitVerifyError::RegisterClassMismatch { exit: inst_id, value, expected, actual }
                    }
                    FrameBoundsError::MissingRegisterClass { value } => {
                        ExitVerifyError::MissingRegisterClass { exit: inst_id, value }
                    }
                    FrameBoundsError::NoSpillSlot { value } => {
                        ExitVerifyError::NoSpillSlot { exit: inst_id, value }
                    }
                    FrameBoundsError::WrongSpillSlot { value, offset, slot_end } => {
                        ExitVerifyError::WrongSpillSlot { exit: inst_id, value, offset, slot_end }
                    }
                    other => ExitVerifyError::MissingValues {
                        exit: inst_id,
                        values: vec![value_of(&other)],
                    },
                })?;
            }
        }
    }

    // 5. Every deopt continuation link must land on a mapped exit.
    for link in &mfunc.continuation_links {
        if !matches!(link.kind, ContKind::Deopt) {
            continue;
        }
        let landed = table
            .exits
            .values()
            .any(|m| m.state_id == link.to_state && matches!(m.kind, ExitKind::Deopt(_)));
        if !landed {
            return Err(ExitVerifyError::MissingDeoptTarget { state: link.to_state });
        }
    }

    Ok(())
}

/// Validate the continuation-link half of the MSSA contract.
///
/// The umbrella D4 check. [`verify_exit_state_maps`] is the per-exit half:
/// every exit mapped, every value placed, every location reconcilable. This
/// adds the cross-cutting **soundness** obligations that no single exit can
/// express on its own:
///
/// * the frame size the map claims is the frame the layout actually built;
/// * every GC reference location is also a value location (the collector
///   walks `gc_ref_locations`, the resumer walks `value_locations`, and a
///   reference in only one of them is invisible to the other);
/// * the machine map is *complete* against flow-sensitive liveness, not just
///   self-consistent — the C4 F2 hole where a value defined in a dominating
///   block is live across the exit and simply absent;
/// * every mapped exit is an exit the function actually performs, with the
///   kind the map records;
/// * every continuation link names states the function actually has, in both
///   directions — the unwind metadata carries the links verbatim, so a
///   dangling one is a resumer jumping to a continuation nobody built.
///
/// Fail-closed throughout: an `Err` here means the transfer must be declined
/// and the generic path kept.
///
/// What this deliberately does **not** check is *admission* — whether a
/// particular exit should have a wire record emitted for it. The wire record
/// carries no payload tag, so an exit whose live set is not all-integer, or
/// whose trap id does not fit the tag field, is one the producer declines
/// rather than emits. That is a policy decision with a correct answer either
/// way, and folding it in here would refuse functions the producer already
/// handles correctly. [`verify_vm_transfer_admission`] is the check for the
/// exits a caller *did* decide to transfer.
pub fn validate_continuation_links(
    mfunc: &MFunction,
    layout: &FrameLayout,
    table: &ExitStateTable,
) -> Result<(), ExitVerifyError> {
    // The per-exit half first: mapped, complete, reconcilable, links resolved.
    verify_exit_state_maps(mfunc, layout, table)?;

    let liveness = CompleteLiveness::compute(mfunc);

    for (block_id, inst_ids) in &mfunc.blocks {
        for (idx, &inst_id) in inst_ids.iter().enumerate() {
            let Some(inst) = mfunc.insts.get(&inst_id) else {
                continue;
            };
            let Some(kind) = exit_kind_of(&inst.op) else {
                continue;
            };
            let Some(map) = table.get(inst_id) else {
                // `verify_exit_state_maps` already refused this; unreachable,
                // but a missing map must never be treated as a clean decline.
                return Err(ExitVerifyError::ExitNotMapped(inst_id));
            };

            // 1. The map's frame is the layout's frame. A map that describes a
            //    different frame is describing a frame nobody built.
            if map.frame_size != layout.frame_size {
                return Err(ExitVerifyError::FrameSizeMismatch {
                    exit: inst_id,
                    map: map.frame_size,
                    layout: layout.frame_size,
                });
            }

            // 2. The exit kind the map records is the exit kind the
            //    instruction performs.
            if map.kind != kind {
                return Err(ExitVerifyError::NotAnExit(inst_id));
            }

            // 3. GC references are a subset of the located values.
            for value in map.gc_ref_locations.keys() {
                if !map.value_locations.contains_key(value) {
                    return Err(ExitVerifyError::GcRefNotInValues {
                        exit: inst_id,
                        value: *value,
                    });
                }
            }

            // 4. C4 completeness: flow-sensitive liveness is the reference.
            let mut missing: Vec<ValueId> = Vec::new();
            for (value, _, _) in liveness.live_before(mfunc, *block_id, idx) {
                if !map.value_locations.contains_key(&value) {
                    missing.push(value);
                }
            }
            if !missing.is_empty() {
                return Err(ExitVerifyError::IncompleteMachineMap { exit: inst_id, missing });
            }

            // 5. The instruction's own operands are live by construction.
            for used in mfunc.uses(inst_id) {
                let value = ValueId(used.0);
                if !map.value_locations.contains_key(&value) {
                    return Err(ExitVerifyError::IncompleteMachineMap {
                        exit: inst_id,
                        missing: vec![value],
                    });
                }
            }
        }
    }

    // 6. Every mapped exit is an exit the function actually performs. A table
    //    can carry a map for an instruction that is not an exit at all, and
    //    the packager would then emit a transfer record nobody can land on.
    for (inst_id, map) in &table.exits {
        let Some(inst) = mfunc.insts.get(inst_id) else {
            return Err(ExitVerifyError::NotAnExit(*inst_id));
        };
        if exit_kind_of(&inst.op) != Some(map.kind) {
            return Err(ExitVerifyError::NotAnExit(*inst_id));
        }
    }

    // 7. Every continuation link names states this function actually has.
    //    `verify_exit_state_maps` already refuses a *deopt* link whose target
    //    has no mapped exit; this is the general form, and it also covers the
    //    source. A link is copied verbatim into `UnwindInfo::continuation_links`
    //    (`FrameLayout::build_unwind_info`) and from there into the artifact,
    //    where a resumer would follow it to a continuation that was never
    //    built. The states a function has are its safepoints and its exits —
    //    nothing else, so a link naming anything else is dangling by
    //    construction.
    let mut states: BTreeSet<StateId> = BTreeSet::new();
    for sp in &layout.safepoints {
        states.insert(StateId(sp.inst_id.0));
    }
    for sp in &mfunc.safepoints {
        states.insert(StateId(sp.inst_id.0));
    }
    for map in table.exits.values() {
        states.insert(map.state_id);
    }
    for link in &mfunc.continuation_links {
        if !states.contains(&link.from_state) {
            return Err(ExitVerifyError::DanglingLinkSource {
                from: link.from_state,
                to: link.to_state,
            });
        }
        if !states.contains(&link.to_state) {
            // A deopt link to an unmapped state is the more specific defect
            // and is reported as such by the per-exit half.
            if matches!(link.kind, ContKind::Deopt) {
                return Err(ExitVerifyError::MissingDeoptTarget { state: link.to_state });
            }
            return Err(ExitVerifyError::DanglingLinkTarget {
                from: link.from_state,
                to: link.to_state,
            });
        }
    }

    Ok(())
}

/// Verify the *admission* half of the D4 contract for the exits a caller
/// decided to transfer to the VM.
///
/// `transferred` is the set of exit instructions the backend emitted a wire
/// record for. For each one, the two conditions the wire format imposes must
/// hold:
///
/// * the exit kind has a wire tag ([`wire_exit_tag`]) — a trap id that does
///   not fit the field has none, and truncating it would make the receiver
///   resume the wrong continuation;
/// * every live value has a payload tag
///   ([`exit_live_values_are_integer`]) — an integer word or a root handle. A
///   float bit pattern or a vector has none, and transferring one would be a
///   guess on the receiver's side.
///
/// An exit that fails either condition is not an error in itself: the
/// producer declines it and the exit keeps its generic runtime path, which is
/// always correct. What *is* an error is emitting a record for an exit that
/// fails, or emitting one for an exit that does not transfer at all — both
/// are decisions the caller made, so both are the caller's to answer for.
pub fn verify_vm_transfer_admission(
    mfunc: &MFunction,
    table: &ExitStateTable,
    transferred: &BTreeSet<MInstId>,
) -> Result<(), ExitVerifyError> {
    for inst_id in transferred {
        let Some(map) = table.get(*inst_id) else {
            return Err(ExitVerifyError::ExitNotMapped(*inst_id));
        };
        if !map.transfers_to_vm() {
            // A normal return completes natively; there is nothing to hand to
            // the VM, so a record for one describes a transfer that cannot
            // happen.
            return Err(ExitVerifyError::NotAnExit(*inst_id));
        }
        if wire_exit_tag(&map.kind).is_none() {
            return Err(ExitVerifyError::NoWireExitTag { exit: *inst_id });
        }
        if !exit_live_values_are_integer(mfunc, map) {
            let value = map
                .value_locations
                .keys()
                .find(|v| payload_tag_of(mfunc, **v).is_none())
                .copied();
            if let Some(value) = value {
                return Err(ExitVerifyError::NonIntegerLiveValue {
                    exit: *inst_id,
                    value,
                    ty: value_type(mfunc, value),
                });
            }
        }
    }
    Ok(())
}


/// The MSSA type of a logical value, defaulting to `I64` when the value is a
/// parameter or otherwise has no defining instruction in this function.
pub fn value_type(mfunc: &MFunction, value: ValueId) -> MType {
    if let Some(inst) = mfunc.insts.get(&MInstId(value.0)) {
        return inst.ty;
    }
    mfunc
        .params
        .iter()
        .find(|(v, _)| v.0 == value.0)
        .map(|(_, t)| *t)
        .unwrap_or(MType::I64)
}

/// The value a frame-bounds error complained about, for error aggregation.
fn value_of(err: &FrameBoundsError) -> ValueId {
    match err {
        FrameBoundsError::NoSpillSlot { value }
        | FrameBoundsError::OutOfFrame { value, .. }
        | FrameBoundsError::MissingRegisterClass { value }
        | FrameBoundsError::InvalidRootCategory { value }
        | FrameBoundsError::RegisterClassMismatch { value, .. }
        | FrameBoundsError::WrongSpillSlot { value, .. } => *value,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::mssa::{MFunction, MType, MValueId, RegClass, StateId, ContKind, ContinuationLink};
    use crate::ir::pcssa::ids::{ValueId, InstId};
    use crate::ir::pcssa::effects::EffectSummary;
    use std::collections::{BTreeMap, BTreeSet};

    fn make_test_mfunc() -> MFunction {
        let mut f = MFunction::new(MType::I64);
        f.params.push((MValueId(100), MType::Ptr));
        f.params.push((MValueId(101), MType::I64));
        f
    }

    #[test]
    fn test_dependency_check_kind_serialization() {
        let kinds = [
            DependencyCheckKind::ShapeId,
            DependencyCheckKind::PrototypeChain,
            DependencyCheckKind::ArrayKind,
            DependencyCheckKind::StableBacking,
            DependencyCheckKind::InBounds,
            DependencyCheckKind::NonNull,
            DependencyCheckKind::CallTarget,
            DependencyCheckKind::WorldVersion,
            DependencyCheckKind::EffectFree,
        ];
        for k in kinds {
            let bytes = bincode::serialize(&k).unwrap();
            let decoded: DependencyCheckKind = bincode::deserialize(&bytes).unwrap();
            assert_eq!(k, decoded);
        }
    }

    #[test]
    fn test_machine_loc_serialization() {
        let locs = [
            MachineLoc::Reg(RegClass::Gpr),
            MachineLoc::Reg(RegClass::Fpr),
            MachineLoc::Reg(RegClass::Vec),
            MachineLoc::Stack(-16),
            MachineLoc::Const(42),
            MachineLoc::Global(7),
        ];
        for l in locs {
            let bytes = bincode::serialize(&l).unwrap();
            let decoded: MachineLoc = bincode::deserialize(&bytes).unwrap();
            assert_eq!(l, decoded);
        }
    }

    #[test]
    fn test_callback_state_map_building() {
        let mut mfunc = make_test_mfunc();
        let from_state = StateId(1);
        let to_state = StateId(2);
        let deps = vec![
            CallbackDependency {
                check_kind: DependencyCheckKind::ShapeId,
                expected_version: 42,
                version_location: MachineLoc::Stack(-8),
                object_location: Some(MachineLoc::Reg(RegClass::Gpr)),
                deopt_state: StateId(10),
                exception_state: Some(StateId(11)),
            },
            CallbackDependency {
                check_kind: DependencyCheckKind::NonNull,
                expected_version: 1,
                version_location: MachineLoc::Const(1),
                object_location: Some(MachineLoc::Reg(RegClass::Gpr)),
                deopt_state: StateId(10),
                exception_state: Some(StateId(11)),
            },
        ];
        
        let mut live_values = BTreeMap::new();
        live_values.insert(ValueId(0), MValueId(100));
        live_values.insert(ValueId(1), MValueId(101));
        
        let mut live_gc_refs = BTreeSet::new();
        live_gc_refs.insert(ValueId(0));
        
        let mut value_locations = BTreeMap::new();
        value_locations.insert(ValueId(0), MachineLoc::Reg(RegClass::Gpr));
        value_locations.insert(ValueId(1), MachineLoc::Reg(RegClass::Gpr));
        
        let mut gc_ref_locations = BTreeMap::new();
        gc_ref_locations.insert(ValueId(0), MachineLoc::Reg(RegClass::Gpr));
        
        let state_map = build_callback_continuation(
            &mut mfunc,
            from_state,
            to_state,
            &deps,
            0x1234, // bytecode PC
            1,      // transfer phase
            &live_values,
            &live_gc_refs,
            &value_locations,
            &gc_ref_locations,
        );
        
        assert_eq!(state_map.state_id, to_state);
        assert_eq!(state_map.bytecode_pc, 0x1234);
        assert_eq!(state_map.dependency_checks.len(), 2);
        assert_eq!(state_map.deopt_state, Some(StateId(10)));
        assert_eq!(state_map.exception_state, Some(StateId(11)));
        assert_eq!(mfunc.continuation_links.len(), 1);
        assert_eq!(mfunc.continuation_links[0].from_state, from_state);
        assert_eq!(mfunc.continuation_links[0].to_state, to_state);
    }

    #[test]
    fn test_callback_unwind_info() {
        let mfunc = make_test_mfunc();
        let func_id = crate::backend::mssa::FuncId(42);
        
        let mut state_maps = BTreeMap::new();
        state_maps.insert(
            MInstId(1),
            CallbackStateMap {
                state_id: StateId(1),
                bytecode_pc: 0x100,
                transfer_phase: 1,
                value_locations: BTreeMap::new(),
                gc_ref_locations: BTreeMap::new(),
                dependency_checks: vec![],
                deopt_state: Some(StateId(10)),
                exception_state: Some(StateId(11)),
            },
        );
        
        let unwind = build_callback_unwind_info(&mfunc, func_id, state_maps);
        
        assert_eq!(unwind.base.func_id, func_id);
        assert_eq!(unwind.callback_state_maps.len(), 1);
    }

    #[test]
    fn test_verify_callback_state_maps_ok() {
        let mut mfunc = make_test_mfunc();
        let call_inst = mfunc.add_inst(
            mfunc.entry,
            MOp::Call {
                target: MValueId(100),
                args: vec![MValueId(101)],
                ret: MType::I64,
            },
            MType::I64,
        );
        
        let mut state_maps = BTreeMap::new();
        state_maps.insert(
            call_inst,
            CallbackStateMap {
                state_id: StateId(1),
                bytecode_pc: 0x100,
                transfer_phase: 1,
                value_locations: {
                    let mut m = BTreeMap::new();
                    m.insert(ValueId(100), MachineLoc::Reg(RegClass::Gpr));
                    m
                },
                gc_ref_locations: BTreeMap::new(),
                dependency_checks: vec![
                    DependencyVersionCheck {
                        dependency_id: 0,
                        kind: DependencyCheckKind::ShapeId,
                        expected_version: 42,
                        version_location: MachineLoc::Stack(-8),
                        object_location: Some(MachineLoc::Reg(RegClass::Gpr)),
                        deopt_continuation: StateId(10),
                    },
                ],
                deopt_state: Some(StateId(10)),
                exception_state: Some(StateId(11)),
            },
        );
        
        assert!(verify_callback_state_maps(&mfunc, &state_maps).is_ok());
    }

    #[test]
    fn test_verify_callback_state_maps_not_a_call() {
        let mut mfunc = make_test_mfunc();
        let add_inst = mfunc.add_inst(
            mfunc.entry,
            MOp::Add { ty: MType::I64, a: MValueId(100), b: MValueId(101) },
            MType::I64,
        );
        
        let mut state_maps = BTreeMap::new();
        state_maps.insert(
            add_inst,
            CallbackStateMap {
                state_id: StateId(1),
                bytecode_pc: 0x100,
                transfer_phase: 1,
                value_locations: BTreeMap::new(),
                gc_ref_locations: BTreeMap::new(),
                dependency_checks: vec![],
                deopt_state: Some(StateId(10)),
                exception_state: Some(StateId(11)),
            },
        );
        
        assert!(matches!(
            verify_callback_state_maps(&mfunc, &state_maps),
            Err(CallbackVerifyError::NotACallSite(_))
        ));
    }

    #[test]
    fn test_verify_callback_state_maps_register_mismatch() {
        let mut mfunc = make_test_mfunc();
        let call_inst = mfunc.add_inst(
            mfunc.entry,
            MOp::Call {
                target: MValueId(100),
                args: vec![MValueId(101)],
                ret: MType::I64,
            },
            MType::I64,
        );
        
        // The call returns I64 (Gpr), but state map says Fpr for the return value
        let mut state_maps = BTreeMap::new();
        state_maps.insert(
            call_inst,
            CallbackStateMap {
                state_id: StateId(1),
                bytecode_pc: 0x100,
                transfer_phase: 1,
                value_locations: {
                    let mut m = BTreeMap::new();
                    // The return value is the call instruction's result (call_inst)
                    m.insert(ValueId(call_inst.0), MachineLoc::Reg(RegClass::Fpr)); // Wrong class!
                    m
                },
                gc_ref_locations: BTreeMap::new(),
                dependency_checks: vec![],
                deopt_state: Some(StateId(10)),
                exception_state: Some(StateId(11)),
            },
        );
        
        assert!(matches!(
            verify_callback_state_maps(&mfunc, &state_maps),
            Err(CallbackVerifyError::RegisterClassMismatch { .. })
        ));
    }

    // =====================================================================
    // C4: exit state maps (logical state -> machine state)
    // =====================================================================

    /// A function with one exit of each kind, so a table built from it has to
    /// cover all four transfer phases.
    fn exits_mfunc() -> MFunction {
        let mut f = MFunction::new(MType::I64);
        f.params.push((MValueId(100), MType::Ptr));
        f.params.push((MValueId(101), MType::I64));
        let entry = f.entry;

        // A pointer-producing instruction so the GC reference has a real
        // defining instruction and therefore a spill slot.
        let obj = f.add_inst(entry, MOp::Load { ty: MType::Ptr, addr: MValueId(100), offset: 0 }, MType::Ptr);
        let _ = f.add_inst(entry, MOp::Trap { trap_id: 42 }, MType::Void);
        let _ = f.add_inst(entry, MOp::Deopt { continuation: 7, values: vec![MValueId(obj.0)] }, MType::Void);
        let _ = f.add_inst(entry, MOp::Throw { val: MValueId(obj.0) }, MType::Void);
        let _ = f.add_inst(entry, MOp::Ret { val: Some(MValueId(101)) }, MType::I64);
        f
    }

    #[test]
    fn exit_kinds_cover_every_transfer_phase() {
        assert_eq!(exit_kind_of(&MOp::Trap { trap_id: 1 }), Some(ExitKind::Trap(1)));
        assert_eq!(
            exit_kind_of(&MOp::Deopt { continuation: 7, values: vec![] }),
            Some(ExitKind::Deopt(StateId(7)))
        );
        assert_eq!(exit_kind_of(&MOp::Guard { cond: MValueId(1), trap: 9 }), Some(ExitKind::Trap(9)));
        assert_eq!(exit_kind_of(&MOp::Throw { val: MValueId(1) }), Some(ExitKind::Exception));
        assert_eq!(exit_kind_of(&MOp::Ret { val: None }), Some(ExitKind::Return));
        // Not exits: a call can complete, a jump cannot leave.
        assert_eq!(
            exit_kind_of(&MOp::Call { target: MValueId(1), args: vec![], ret: MType::Void }),
            None
        );
        assert_eq!(exit_kind_of(&MOp::Jump { target: crate::backend::mssa::MBlockId(0) }), None);
    }

    #[test]
    fn exit_phases_match_the_contract() {
        // A trap fires before the instruction it guards has run.
        assert_eq!(ExitKind::Trap(1).transfer_phase(), PHASE_BEFORE_INSTRUCTION);
        // A deopt resumes before the instruction that deoptimised.
        assert_eq!(ExitKind::Deopt(StateId(1)).transfer_phase(), PHASE_BEFORE_INSTRUCTION);
        // An exception leaves after the throwing instruction.
        assert_eq!(ExitKind::Exception.transfer_phase(), PHASE_EXCEPTIONAL_COMPLETION);
        // A return completes after the instruction.
        assert_eq!(ExitKind::Return.transfer_phase(), PHASE_AFTER_INSTRUCTION);

        assert!(ExitKind::Trap(1).transfers_to_vm());
        assert!(ExitKind::Deopt(StateId(1)).transfers_to_vm());
        assert!(ExitKind::Exception.transfers_to_vm());
        assert!(
            !ExitKind::Return.transfers_to_vm(),
            "a return completes natively; it is not a transfer"
        );
    }

    #[test]
    fn exit_state_table_covers_every_exit_with_a_real_location() {
        let mfunc = exits_mfunc();
        let layout = FrameLayout::new(&mfunc);
        let table = build_exit_state_table(&mfunc, &layout, 0x1000);

        assert_eq!(table.exits.len(), 4, "four exits, four state maps");
        assert!(table.all_complete(), "every exit must be admissible");

        // The trap carries its own trap id as the logical state.
        let trap = table
            .exits
            .values()
            .find(|m| matches!(m.kind, ExitKind::Trap(42)))
            .expect("the trap exit");
        assert_eq!(trap.state_id, StateId(42));
        assert_eq!(trap.bytecode_pc, 0x1000 + trap.exit.0 as u64);
        assert_eq!(trap.transfer_phase, PHASE_BEFORE_INSTRUCTION);
        assert!(trap.transfers_to_vm());

        // The deopt names the state it resumes in.
        let deopt = table
            .exits
            .values()
            .find(|m| matches!(m.kind, ExitKind::Deopt(StateId(7))))
            .expect("the deopt exit");
        assert_eq!(deopt.state_id, StateId(7));
        assert!(deopt.transfers_to_vm());

        // The GC reference is a live pointer parameter, so it must have a
        // location the collector can trace.
        assert!(
            !deopt.gc_ref_locations.is_empty(),
            "a live pointer must be named as a GC reference"
        );
        for (value, loc) in &deopt.value_locations {
            assert!(
                reconcile_machine_loc(loc).is_some(),
                "value {} has no wire location",
                value.0
            );
        }

        // The return is not a transfer, so it is excluded from the VM set.
        let vm: Vec<_> = table.vm_transfers().collect();
        assert_eq!(vm.len(), 3, "trap + deopt + throw transfer; the return does not");
        assert!(vm.iter().all(|m| m.transfers_to_vm()));
    }

    #[test]
    fn verify_exit_state_maps_accepts_a_well_formed_table() {
        let mfunc = exits_mfunc();
        let layout = FrameLayout::new(&mfunc);
        let table = build_exit_state_table(&mfunc, &layout, 0x1000);
        verify_exit_state_maps(&mfunc, &layout, &table).expect("a well-formed table must verify");
    }

    #[test]
    fn verify_exit_state_maps_rejects_an_unmapped_exit() {
        let mfunc = exits_mfunc();
        let layout = FrameLayout::new(&mfunc);
        let mut table = build_exit_state_table(&mfunc, &layout, 0x1000);

        // Drop one exit: the verifier must notice the hole.
        let victim = *table.exits.keys().next().expect("a table entry");
        table.exits.remove(&victim);
        let err = verify_exit_state_maps(&mfunc, &layout, &table)
            .expect_err("an unmapped exit must be rejected");
        assert!(
            matches!(err, ExitVerifyError::ExitNotMapped(i) if i == victim),
            "got {err:?}"
        );
    }

    #[test]
    fn verify_exit_state_maps_rejects_an_incomplete_map() {
        let mfunc = exits_mfunc();
        let layout = FrameLayout::new(&mfunc);
        let mut table = build_exit_state_table(&mfunc, &layout, 0x1000);

        // Claim a live value could not be placed. The map is now inadmissible
        // and must be refused rather than emitted with a hole in it.
        let victim = *table.exits.keys().next().expect("a table entry");
        let map = table.exits.get_mut(&victim).expect("the entry");
        map.unresolved.push(ValueId(999));
        let err = verify_exit_state_maps(&mfunc, &layout, &table)
            .expect_err("an incomplete map must be rejected");
        assert!(
            matches!(err, ExitVerifyError::MissingValues { exit, .. } if exit == victim),
            "got {err:?}"
        );
        assert!(!table.all_complete(), "the table must report itself incomplete");
    }

    #[test]
    fn verify_exit_state_maps_rejects_a_dropped_gc_reference() {
        let mfunc = exits_mfunc();
        let layout = FrameLayout::new(&mfunc);
        let mut table = build_exit_state_table(&mfunc, &layout, 0x1000);

        let victim = table
            .exits
            .values()
            .find(|m| !m.gc_ref_locations.is_empty())
            .map(|m| m.exit)
            .expect("an exit with a live GC reference");
        let map = table.exits.get_mut(&victim).expect("the entry");
        let dropped = *map.gc_ref_locations.keys().next().expect("a GC reference");
        map.gc_ref_locations.clear();
        let err = verify_exit_state_maps(&mfunc, &layout, &table)
            .expect_err("a dropped GC reference must be rejected");
        assert!(
            matches!(&err, ExitVerifyError::MissingGcRefs { refs, .. } if refs.contains(&dropped)),
            "got {err:?}"
        );
    }

    #[test]
    fn verify_exit_state_maps_rejects_a_missing_deopt_target() {
        let mut mfunc = exits_mfunc();
        let layout = FrameLayout::new(&mfunc);
        let mut table = build_exit_state_table(&mfunc, &layout, 0x1000);

        // A continuation link that lands nowhere: the resumer would have no
        // state to reconstruct.
        mfunc.continuation_links.push(ContinuationLink {
            from_state: StateId(1),
            to_state: StateId(4242),
            kind: ContKind::Deopt,
        });
        let err = verify_exit_state_maps(&mfunc, &layout, &table)
            .expect_err("a dangling deopt link must be rejected");
        assert!(
            matches!(err, ExitVerifyError::MissingDeoptTarget { state } if state == StateId(4242)),
            "got {err:?}"
        );
    }

    #[test]
    fn exit_state_map_serialization_round_trips() {
        let mfunc = exits_mfunc();
        let layout = FrameLayout::new(&mfunc);
        let table = build_exit_state_table(&mfunc, &layout, 0x1000);
        let bytes = bincode::serialize(&table).expect("a table must serialise");
        let decoded: ExitStateTable = bincode::deserialize(&bytes).expect("and deserialise");
        assert_eq!(table, decoded, "the packager must read back what it wrote");
    }

    #[test]
    fn the_payload_tag_vocabulary_names_every_transferable_type() {
        let mfunc = make_test_mfunc();
        assert_eq!(
            payload_tag_of(&mfunc, ValueId(100)),
            Some(PAYLOAD_TAG_PTR_ROOT),
            "a pointer live value is a root handle"
        );
        assert_eq!(
            payload_tag_of(&mfunc, ValueId(101)),
            Some(PAYLOAD_TAG_I64),
            "an integer live value is an integer word"
        );
        // Zero is the integer tag on purpose: an untagged record's zeroed
        // reserved words read as exactly what they always were.
        assert_eq!(PAYLOAD_TAG_I64, 0);
        assert_ne!(PAYLOAD_TAG_PTR_ROOT, PAYLOAD_TAG_I64);

        let mut floaty = MFunction::new(MType::F64);
        floaty.params.push((MValueId(100), MType::F64));
        assert_eq!(
            payload_tag_of(&floaty, ValueId(100)),
            None,
            "a float bit pattern has no honest wire form"
        );
    }

    #[test]
    fn the_transfer_gate_admits_integers_and_root_handles_only() {
        let mfunc = make_test_mfunc();
        let layout = FrameLayout::new(&mfunc);
        let table = build_exit_state_table(&mfunc, &layout, 0x1000);
        // Every exit of this function has both a Ptr and an I64 live value.
        for map in table.vm_transfers() {
            assert!(
                exit_live_values_are_transferable(&mfunc, map),
                "an integer word and a root handle are both transferable"
            );
            assert!(
                exit_live_values_are_integer(&mfunc, map),
                "the historical gate name delegates to the tagged vocabulary"
            );
        }

        // A float live value keeps its generic runtime path.
        let mut floaty = MFunction::new(MType::F64);
        floaty.params.push((MValueId(100), MType::F64));
        let entry = floaty.entry;
        let body = floaty.add_block();
        floaty.add_inst(entry, MOp::Jump { target: body }, MType::Void);
        let throw = floaty.add_inst(body, MOp::Throw { val: MValueId(100) }, MType::Void);
        let layout = FrameLayout::new(&floaty);
        let table = build_exit_state_table(&floaty, &layout, 0x1000);
        let map = table.get(throw).expect("the throw has a state map");
        assert!(
            !exit_live_values_are_transferable(&floaty, map),
            "a float live value is not transferable"
        );
        assert!(
            !exit_live_values_are_integer(&floaty, map),
            "and the historical name says the same thing"
        );
    }
}
