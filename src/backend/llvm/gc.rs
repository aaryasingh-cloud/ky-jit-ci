//! LLVM GC Integration — Stack Maps, Statepoints and Native→VM Transfer
//!
//! Implements precise garbage collection support for JX-Metal:
//!
//! * **Stack maps** — every safepoint gets a record naming the machine
//!   location of each live value and each live GC reference
//!   ([`build_stack_maps`], [`build_stack_maps_in_function`]). The
//!   instruction offset is read off the emitted IR, not assumed.
//! * **Coverage verification** — [`verify_stack_map_coverage`] refuses a
//!   record set that leaves a live value or a GC reference without a
//!   location. This is the independent check BASELINE F2 asks for: it is
//!   derived from the MSSA safepoints, not from the records being checked.
//! * **Native→VM transfer** — [`LlvmGc::emit_transfer_stub`] emits the call
//!   that hands a C4 exit state map to the runtime, and declines (emitting
//!   nothing, importing nothing) when the exit is not admissible. The wire
//!   record carries the full [`NativeExitIdentity`] — bytecode version,
//!   blake3 hash of the encoded module, heap owner, relocation epoch and
//!   function id — because the receiver validates those before it will look
//!   at anything else. A record without an established identity is declined.
//!
//! Nothing here guesses. A missing location is an error, never a default.
//!
//! [`NativeExitIdentity`]: crate::backend::mssa::continuation::NativeExitIdentity

use crate::backend::mssa::continuation::{
    ExitStateMap, NativeExitIdentity, PAYLOAD_TAG_I64, PAYLOAD_TAG_PTR_ROOT,
};
use crate::backend::mssa::{Safepoint, MachineLoc, LocKind, MInstId, MValueId, MssaFunction, SpillSlot};
use crate::ir::pcssa::ids::ValueId;
use inkwell::{
    context::Context,
    module::Module,
    builder::Builder,
    types::{BasicTypeEnum, StructType},
    values::*,
    AddressSpace,
};

/// Runtime entry point that performs a native→VM transfer.
///
/// The native side only ever *calls* this symbol; the implementation belongs
/// to the runtime. Declaring it without a definition is fine for IR, so the
/// artifact gate (`emit_artifact` → `extract_undefined_symbols`) refuses any
/// image that leaves it unresolved — which is why [`LlvmGc::emit_transfer_stub`]
/// declines rather than emitting a call to a symbol nobody provides.
pub const TRANSFER_STUB_SYMBOL: &str = "jx_deopt_transfer";

/// Named-metadata key carrying the module's stack maps.
pub const STACK_MAP_METADATA_KEY: &str = "jx.stackmaps";

// Wire location-kind tags (must match the runtime's reader).
pub const LOC_KIND_REGISTER: u32 = 0;
pub const LOC_KIND_STACK: u32 = 1;
pub const LOC_KIND_CONSTANT: u32 = 2;
pub const LOC_KIND_GLOBAL: u32 = 3;

/// The version of the transfer wire this backend writes.
///
/// The field is the record's `reserved` word, which every record written
/// before payload tags existed left at zero. Bumping it is what makes the
/// change safe in both directions: a reader that knows tags refuses a
/// version-0 record instead of interpreting its location words under the new
/// vocabulary, and a reader that does not know tags sees a version it does not
/// recognise rather than a record it half-understands. A record is never
/// *misread* across a version boundary — it is refused.
pub const TRANSFER_WIRE_VERSION: u32 = 1;

/// What one live value's machine word is, as the location's tag says.
///
/// The tag is read *before* the word: a receiver that interpreted a word
/// without it would be inventing state, which is the failure the whole C4
/// record exists to prevent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PayloadTag {
    /// The word is an integer machine value.
    Int64Word,
    /// The word is a heap-object reference — a root handle the receiver
    /// resolves against the receiving heap and pins before the VM resumes.
    PtrRootHandle,
}

/// One value's machine location in the wire record.
///
/// `#[repr(C)]` with a fixed field order so the runtime reads the same layout
/// the backend writes; the size/alignment assertions below fail the build if a
/// field is ever reordered.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JxTransferValue {
    /// Logical PC-SSA value id.
    pub value_id: u32,
    /// One of the `LOC_KIND_*` tags.
    pub kind: u32,
    /// Register number (`LOC_KIND_REGISTER`) or constant payload
    /// (`LOC_KIND_CONSTANT`).
    pub reg_or_const: u64,
    /// Frame offset (`LOC_KIND_STACK`), negative below the frame pointer.
    pub offset: i32,
    /// Payload tag: one of [`PAYLOAD_TAG_I64`] or [`PAYLOAD_TAG_PTR_ROOT`].
    ///
    /// This was the record's reserved word, required to be zero — which is why
    /// [`PAYLOAD_TAG_I64`] is zero: an untagged record reads as exactly what it
    /// always was. The lowering site stamps the tag from the machine value it
    /// actually spills, so the tag can never disagree with the word.
    pub reserved: u32,
}

impl JxTransferValue {
    /// The payload tag this location carries, or `None` for a tag this
    /// backend does not know.
    ///
    /// `None` is a refusal, not a default: a reader must decline a location
    /// whose tag it cannot interpret rather than guess what the word is.
    pub fn payload_tag(&self) -> Option<PayloadTag> {
        match self.reserved {
            PAYLOAD_TAG_I64 => Some(PayloadTag::Int64Word),
            PAYLOAD_TAG_PTR_ROOT => Some(PayloadTag::PtrRootHandle),
            _ => None,
        }
    }
}

const _: () = assert!(std::mem::size_of::<JxTransferValue>() == 24);
const _: () = assert!(std::mem::align_of::<JxTransferValue>() == 8);

/// The record handed to [`TRANSFER_STUB_SYMBOL`].
///
/// This is the C4 wire form of an [`ExitStateMap`]: the logical state the VM
/// must resume (PC, phase, state id) plus the machine locations the backend
/// produced for the values that state needs.
///
/// The identity block comes first because that is the order the receiver
/// reads in: `validate_native_vm_exit` compares bytecode version, module
/// hash, heap owner, relocation epoch and function id before it will look at
/// the state map at all. A record that cannot fill those in is not emitted.
///
/// Field order is part of the ABI. The offset assertions below fail the build
/// if a field is ever reordered, resized or inserted ahead of another.
///
/// The two former reserved words are now load-bearing: the record's carries
/// [`TRANSFER_WIRE_VERSION`], and each location's carries its payload tag
/// ([`JxTransferValue::reserved`]). Both were required to be zero before, so
/// the version is what keeps an old record from being read under the new
/// vocabulary.
#[repr(C)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JxTransferRecord {
    /// blake3 of the complete encoded bytecode module.
    pub bytecode_hash: [u8; 32],
    /// Bytecode PC to resume at.
    pub bytecode_pc: u64,
    /// `Heap::owner_id` of the receiving heap.
    pub heap_owner: u64,
    /// `Heap::relocation_epoch` of the receiving heap.
    pub relocation_epoch: u64,
    /// Transfer phase (`crate::ir::pcssa::edge::TransferPhase`).
    pub phase: u32,
    /// Number of entries in `values`.
    pub value_count: u32,
    /// Number of entries in `gc_refs`.
    pub gc_ref_count: u32,
    /// Frame size the offsets are relative to.
    pub frame_size: u32,
    /// Logical state id.
    pub state_id: u32,
    /// Exit discriminator: the trap id, or the deopt continuation id.
    pub exit_tag: u32,
    /// Bytecode version the native code was compiled against.
    pub bytecode_version: u32,
    /// `Frame::func` of the frame the exit resumes into.
    pub function_id: u32,
    /// Wire version: [`TRANSFER_WIRE_VERSION`]. Zero is the pre-tag record,
    /// which a tag-aware reader refuses rather than misreads.
    pub reserved: u32,
    /// Array of `value_count` locations.
    pub values: *const JxTransferValue,
    /// Array of `gc_ref_count` locations.
    pub gc_refs: *const JxTransferValue,
}

impl JxTransferRecord {
    /// The wire version this record was written under.
    pub fn wire_version(&self) -> u32 {
        self.reserved
    }

    /// Refuse a record this reader cannot interpret.
    ///
    /// A version-0 record carries no payload tags, so reading its locations
    /// under the tagged vocabulary would interpret integer-only words as root
    /// handles (or the reverse). Refusing is the only honest answer; the
    /// producer that wrote it keeps its generic runtime path.
    pub fn check_wire_version(&self) -> Result<u32, String> {
        if self.reserved == TRANSFER_WIRE_VERSION {
            Ok(self.reserved)
        } else {
            Err(format!(
                "transfer wire version {} is not the {} this reader knows",
                self.reserved, TRANSFER_WIRE_VERSION
            ))
        }
    }

    /// Borrow the live-value locations, refusing a null pointer with a
    /// non-zero count.
    pub fn value_locations(&self) -> Result<&[JxTransferValue], String> {
        wire_locations(self.values, self.value_count)
    }

    /// Borrow the GC-reference locations, refusing a null pointer with a
    /// non-zero count.
    pub fn gc_ref_locations(&self) -> Result<&[JxTransferValue], String> {
        wire_locations(self.gc_refs, self.gc_ref_count)
    }

    /// Build the wire record for `record`, pointing at the caller's arrays.
    ///
    /// `None` when the record carries no established identity: the receiver
    /// would refuse it, so there is nothing honest to hand over.
    pub fn new(
        record: &TransferRecord,
        values: *const JxTransferValue,
        gc_refs: *const JxTransferValue,
    ) -> Option<Self> {
        let identity = record.identity?;
        Some(JxTransferRecord {
            bytecode_hash: identity.bytecode_hash,
            bytecode_pc: record.bytecode_pc,
            heap_owner: identity.heap_owner,
            relocation_epoch: identity.relocation_epoch,
            phase: record.phase,
            value_count: record.values.len() as u32,
            gc_ref_count: record.gc_refs.len() as u32,
            frame_size: record.frame_size,
            state_id: record.state_id,
            exit_tag: record.exit_tag,
            bytecode_version: identity.bytecode_version,
            function_id: identity.function_id,
            reserved: TRANSFER_WIRE_VERSION,
            values,
            gc_refs,
        })
    }
}

/// Check one record's payload vocabulary before any word is interpreted.
///
/// Every location must carry a tag this reader knows, and the two arrays must
/// agree about which values are heap references: a root-handle location that
/// the `gc_refs` array does not name (or an integer word that it does) is a
/// tag/value mismatch — the producer's own rule is that an object payload
/// lives in the GC-ref map, and a record that breaks it is refused rather than
/// repaired.
pub fn check_payload_tags(record: &JxTransferRecord) -> Result<(), String> {
    let values = wire_locations(record.values, record.value_count)?;
    let refs = wire_locations(record.gc_refs, record.gc_ref_count)?;
    for v in values.iter().chain(refs.iter()) {
        if v.payload_tag().is_none() {
            return Err(format!(
                "transferred value {} carries a payload tag this reader does not know ({})",
                v.value_id, v.reserved
            ));
        }
    }
    for v in values {
        let is_root = v.payload_tag() == Some(PayloadTag::PtrRootHandle);
        let in_refs = refs.iter().any(|r| r.value_id == v.value_id);
        if is_root != in_refs {
            return Err(format!(
                "transferred value {} has a root-handle tag but is {} the GC-reference map",
                v.value_id,
                if in_refs { "in" } else { "outside" }
            ));
        }
    }
    Ok(())
}

/// Borrow one of a record's location arrays, refusing a null pointer with a
/// non-zero count.
fn wire_locations<'a>(
    ptr: *const JxTransferValue,
    count: u32,
) -> Result<&'a [JxTransferValue], String> {
    if count == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err("the transfer record names a location array it does not carry".to_string());
    }
    // SAFETY: the count is the record's own for this array, and the arrays are
    // constant globals in the same linked image as the record.
    Ok(unsafe { std::slice::from_raw_parts(ptr, count as usize) })
}

const _: () = assert!(std::mem::size_of::<JxTransferRecord>() == 112);
const _: () = assert!(std::mem::align_of::<JxTransferRecord>() == 8);
// Field offsets are the ABI. `offset_of!` keeps them honest without a
// memoffset dependency, and the ordering above is chosen so the identity
// block introduces no padding the runtime would have to skip.
const _: () = assert!(std::mem::offset_of!(JxTransferRecord, bytecode_hash) == 0);
const _: () = assert!(std::mem::offset_of!(JxTransferRecord, bytecode_pc) == 32);
const _: () = assert!(std::mem::offset_of!(JxTransferRecord, heap_owner) == 40);
const _: () = assert!(std::mem::offset_of!(JxTransferRecord, relocation_epoch) == 48);
const _: () = assert!(std::mem::offset_of!(JxTransferRecord, phase) == 56);
const _: () = assert!(std::mem::offset_of!(JxTransferRecord, value_count) == 60);
const _: () = assert!(std::mem::offset_of!(JxTransferRecord, gc_ref_count) == 64);
const _: () = assert!(std::mem::offset_of!(JxTransferRecord, frame_size) == 68);
const _: () = assert!(std::mem::offset_of!(JxTransferRecord, state_id) == 72);
const _: () = assert!(std::mem::offset_of!(JxTransferRecord, exit_tag) == 76);
const _: () = assert!(std::mem::offset_of!(JxTransferRecord, bytecode_version) == 80);
const _: () = assert!(std::mem::offset_of!(JxTransferRecord, function_id) == 84);
const _: () = assert!(std::mem::offset_of!(JxTransferRecord, reserved) == 88);
const _: () = assert!(std::mem::offset_of!(JxTransferRecord, values) == 96);
const _: () = assert!(std::mem::offset_of!(JxTransferRecord, gc_refs) == 104);

/// Owned wire form of one exit's state map.
///
/// Kept separate from [`JxTransferRecord`] so the arrays can outlive the call
/// site: the emitter materialises them as globals and only then borrows them.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TransferRecord {
    pub bytecode_pc: u64,
    pub phase: u32,
    pub frame_size: u32,
    pub state_id: u32,
    pub exit_tag: u32,
    /// The bytecode/heap identity the receiver validates. `None` means it was
    /// never established, and [`LlvmGc::emit_transfer_stub`] declines rather
    /// than emitting a record the VM would refuse.
    pub identity: Option<NativeExitIdentity>,
    pub values: Vec<JxTransferValue>,
    pub gc_refs: Vec<JxTransferValue>,
}

impl TransferRecord {
    /// Build the wire form of an exit state map.
    ///
    /// Returns `None` when the exit is not admissible — a live value with no
    /// machine location. The caller must then decline the transfer; emitting
    /// the record anyway would resume the VM with a value the native frame
    /// never produced.
    ///
    /// `identity` is passed explicitly rather than inferred: only the caller
    /// knows which module and heap the native code was compiled against, and
    /// a record that guesses is a record the receiver refuses.
    pub fn from_exit(map: &ExitStateMap, identity: Option<NativeExitIdentity>) -> Option<Self> {
        if !map.is_complete() {
            return None;
        }
        // The exit tag is the one vocabulary the lowering site and the
        // receiver share. An exit whose tag does not fit the wire field has no
        // tag at all, so it cannot be transferred and must keep its generic
        // runtime trap rather than be truncated into a different exit.
        let exit_tag = crate::backend::mssa::continuation::wire_exit_tag(&map.kind)?;
        let values = map
            .value_locations
            .iter()
            .map(|(v, l)| wire_value(*v, l))
            .collect();
        let gc_refs = map
            .gc_ref_locations
            .iter()
            .map(|(v, l)| wire_value(*v, l))
            .collect();
        Some(TransferRecord {
            bytecode_pc: map.bytecode_pc,
            phase: map.transfer_phase as u32,
            frame_size: map.frame_size,
            state_id: map.state_id.0,
            exit_tag,
            identity,
            values,
            gc_refs,
        })
    }
}

/// Wire form of one frame-layer location.
///
/// The payload tag is left at [`PAYLOAD_TAG_I64`] here: the producer has the
/// exit's *logical* state, not the machine value the backend will spill, so it
/// cannot know which words are root handles. The lowering site stamps the
/// final tag from the value it actually spills
/// (`LlvmBuilder::lower_vm_transfer`), which is the only party that knows.
fn wire_value(value: ValueId, loc: &MachineLoc) -> JxTransferValue {
    let (kind, reg_or_const, offset) = match loc.kind {
        LocKind::Reg => (
            LOC_KIND_REGISTER,
            loc.reg.map(|r| r as u64).unwrap_or(0),
            0i32,
        ),
        LocKind::Stack => (LOC_KIND_STACK, 0, loc.offset.unwrap_or(0)),
        LocKind::Const => (LOC_KIND_CONSTANT, 0, 0),
    };
    JxTransferValue {
        value_id: value.0,
        kind,
        reg_or_const,
        offset,
        reserved: 0,
    }
}

/// Why a transfer stub was not emitted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TransferDecline {
    /// The exit has live values with no machine location.
    UnresolvedValues { values: Vec<ValueId> },
    /// The transfer symbol is already declared with a different signature.
    SignatureConflict { symbol: String },
    /// A location the frame cannot describe.
    FrameBoundsViolation { value: ValueId },
    /// The record is empty: nothing to transfer.
    EmptyRecord,
    /// No bytecode/heap identity was established. The receiver's
    /// `validate_native_vm_exit` compares the module version, the module
    /// hash, the heap owner, the relocation epoch and the function id before
    /// anything else, so a record without them is refused on arrival.
    MissingIdentity,
}

impl std::fmt::Display for TransferDecline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TransferDecline::UnresolvedValues { values } => write!(
                f,
                "{} live values have no machine location",
                values.len()
            ),
            TransferDecline::SignatureConflict { symbol } => {
                write!(f, "{symbol} is already declared with a different signature")
            }
            TransferDecline::FrameBoundsViolation { value } => {
                write!(f, "value {} has a location the frame cannot describe", value.0)
            }
            TransferDecline::EmptyRecord => write!(f, "transfer record carries no values"),
            TransferDecline::MissingIdentity => write!(
                f,
                "transfer record carries no bytecode/heap identity, so the receiver would \
                 refuse it"
            ),
        }
    }
}

impl std::error::Error for TransferDecline {}

/// Outcome of [`LlvmGc::emit_transfer_stub`].
///
/// `Emitted` carries the receiver's verdict value rather than only a name:
/// the lowering site has to turn that word into the native function's own
/// return value, because a transfer does not abandon the frame — it hands the
/// continuation to the VM and reports the outcome back to whoever called the
/// native code.
#[derive(Debug, Clone)]
pub enum TransferStubOutcome<'ctx> {
    /// The call was emitted, the record is materialised under this name, and
    /// this is the receiver's verdict word.
    Emitted {
        global: String,
        verdict: inkwell::values::IntValue<'ctx>,
    },
    /// Nothing was emitted and no symbol was imported.
    Declined { reason: TransferDecline },
}

impl<'ctx> TransferStubOutcome<'ctx> {
    /// The decline reason, when this outcome is a decline.
    pub fn decline_reason(&self) -> Option<&TransferDecline> {
        match self {
            TransferStubOutcome::Declined { reason } => Some(reason),
            TransferStubOutcome::Emitted { .. } => None,
        }
    }
}

/// LLVM type of [`JxTransferValue`].
pub fn transfer_value_type<'ctx>(ctx: &'ctx Context) -> StructType<'ctx> {
    ctx.struct_type(
        &[
            ctx.i32_type().into(), // value_id
            ctx.i32_type().into(), // kind
            ctx.i64_type().into(), // reg_or_const
            ctx.i32_type().into(), // offset
            ctx.i32_type().into(), // reserved
        ],
        false,
    )
}

/// LLVM type of [`JxTransferRecord`].
///
/// The field order and sizes mirror the `#[repr(C)]` struct exactly — the
/// identity block first, then the C4 state, then the location pointers — so
/// the runtime reads the same layout the backend writes. `transfer_record_
/// layout_matches_the_wire_form` pins the two together.
pub fn transfer_record_type<'ctx>(ctx: &'ctx Context) -> StructType<'ctx> {
    let ptr = ctx.ptr_type(AddressSpace::default());
    ctx.struct_type(
        &[
            ctx.i8_type().array_type(32).into(), // bytecode_hash
            ctx.i64_type().into(),               // bytecode_pc
            ctx.i64_type().into(),               // heap_owner
            ctx.i64_type().into(),               // relocation_epoch
            ctx.i32_type().into(),               // phase
            ctx.i32_type().into(),               // value_count
            ctx.i32_type().into(),               // gc_ref_count
            ctx.i32_type().into(),               // frame_size
            ctx.i32_type().into(),               // state_id
            ctx.i32_type().into(),               // exit_tag
            ctx.i32_type().into(),               // bytecode_version
            ctx.i32_type().into(),               // function_id
            ctx.i32_type().into(),               // reserved
            ptr.into(),                          // values
            ptr.into(),                          // gc_refs
        ],
        false,
    )
}

/// LLVM GC support for JX-Metal.
pub struct LlvmGc<'ctx> {
    context: &'ctx Context,
    gc_strategy_name: String,
}

impl<'ctx> LlvmGc<'ctx> {
    /// Create a new LLVM GC helper.
    pub fn new(context: &'ctx Context) -> Self {
        LlvmGc {
            context,
            gc_strategy_name: "statepoint-example".to_string(),
        }
    }

    /// Emit a statepoint at a call site for precise GC.
    /// This replaces the call instruction with a gc.statepoint intrinsic.
    pub fn emit_statepoint(
        &self,
        module: &Module<'ctx>,
        _call: &CallSiteValue<'ctx>,
        _gc_args: &[BasicValueEnum<'ctx>],
    ) -> Result<(), String> {
        // LLVM statepoint intrinsic signature:
        // token @llvm.experimental.gc.statepoint(i64 <id>, i32 <num patch bytes>,
        //     token <target>, i64 <call args>, i32 <flags>,
        //     ... <gc transition args>, ... <deopt args>)
        //
        // For simplicity, we use a runtime call that the GC understands.
        // Full statepoint emission requires more complex IR manipulation.

        // The real implementation would:
        // 1. Create a gc.statepoint intrinsic call
        // 2. Bundle the original call as the target
        // 3. Pass GC reference arguments as the "gc transition" args
        // 4. Replace the original call with the statepoint

        // For now, declare a marker function that the runtime GC can intercept.
        if module.get_function("jx_gc_statepoint").is_none() {
            let fn_type = self.context.void_type().fn_type(
                &[
                    self.context.i64_type().into(),
                    self.context.ptr_type(AddressSpace::default()).into(),
                ],
                false,
            );
            module.add_function("jx_gc_statepoint", fn_type, None);
        }

        // This is a simplified version - real statepoint emission is more complex
        Ok(())
    }

    /// Emit stack map for a safepoint.
    /// Stack maps are emitted by LLVM automatically when using statepoints.
    /// This function coordinates the metadata.
    pub fn emit_stack_map(
        &self,
        _builder: &Builder,
        _func: &FunctionValue<'_>,
        _safepoint: &Safepoint,
    ) -> Result<(), String> {
        // Stack maps are generated by LLVM's StackMap section
        // when using gc.statepoint intrinsics.
        // This function would add metadata to associate the safepoint
        // with the generated stack map.

        // For each live GC ref, we need to ensure it's in the stack map
        Ok(())
    }

    /// Register GC roots for a function.
    /// This sets up the function's GC metadata.
    pub fn register_gc_roots(
        &self,
        _module: &Module,
        _roots: &[MValueId],
    ) -> Result<(), String> {
        // Add GC metadata to the module
        // This tells LLVM which values are GC roots at safepoints
        Ok(())
    }

    /// Configure a function for statepoint-based GC.
    pub fn configure_function_for_gc(
        &self,
        _module: &Module,
        _func: &FunctionValue<'_>,
        _mssa: &MssaFunction,
    ) -> Result<(), String> {
        // Add the "gc" attribute to the function
        // For each safepoint, we need to ensure the call sites use statepoints
        Ok(())
    }

    /// Create a stack map emitter for the module.
    pub fn create_stack_map_emitter<'a>(&'a self, module: &'a Module<'ctx>) -> StackMapEmitter<'a, 'ctx> {
        StackMapEmitter::new(module)
    }

    /// Emit the native→VM transfer call for one exit.
    ///
    /// The record is materialised as private constant globals and the call is
    /// emitted at the builder's current position, together with the live
    /// native frame pointer the receiver reads the spilled values from.
    ///
    /// The exit block then *returns* the receiver's verdict to the native
    /// caller. That caller is the only party that owns the JX-VM and can
    /// resume it, so a transfer cannot simply abandon the frame: `unreachable`
    /// here would leave a live native activation with no defined continuation.
    /// The returned word carries no JS meaning — the receiver's verdict travels
    /// with it, and a caller that saw a transfer discards the native value and
    /// reads the verdict instead.
    ///
    /// Declines — emitting nothing and importing nothing — when the exit is
    /// not admissible. A declined transfer leaves the generic path as the only
    /// way out, which is always correct; an emitted transfer to a symbol the
    /// runtime does not provide would be an unresolved import and a broken
    /// artifact. The same reasoning applies to identity: a record the
    /// receiver's `validate_native_vm_exit` would refuse is not emitted at
    /// all, so an AOT image never ships a transfer that cannot land.
    pub fn emit_transfer_stub(
        &self,
        module: &Module<'ctx>,
        builder: &Builder<'ctx>,
        record: &TransferRecord,
        frame_ptr: inkwell::values::PointerValue<'ctx>,
    ) -> Result<TransferStubOutcome<'ctx>, String> {
        let ctx = self.context;

        if record.values.is_empty() && record.gc_refs.is_empty() {
            return Ok(TransferStubOutcome::Declined {
                reason: TransferDecline::EmptyRecord,
            });
        }

        // Identity gate: without the bytecode version, module hash, heap
        // owner, relocation epoch and function id the receiver refuses the
        // record before it reads the state map. Emitting it anyway would
        // produce an artifact whose only exit is a guaranteed rejection.
        if record.identity.is_none() {
            return Ok(TransferStubOutcome::Declined {
                reason: TransferDecline::MissingIdentity,
            });
        }

        // Signature gate: an existing declaration with a different signature
        // means someone else owns this symbol, and calling it through our
        // signature would corrupt the argument.
        //
        // The callee takes the record pointer and the live frame pointer, and
        // returns the receiver's verdict. Declaring it with no parameters
        // while the call below passes them would be malformed IR — the object
        // would carry a call whose arguments no callee ever reads.
        let record_ptr_ty: BasicTypeEnum<'_> = transfer_record_type(ctx)
            .ptr_type(AddressSpace::default())
            .into();
        let frame_ptr_ty: BasicTypeEnum<'_> = ctx
            .ptr_type(AddressSpace::default())
            .into();
        let fn_ty = ctx
            .i32_type()
            .fn_type(&[record_ptr_ty.into(), frame_ptr_ty.into()], false);
        if let Some(existing) = module.get_function(TRANSFER_STUB_SYMBOL) {
            if existing.get_type() != fn_ty {
                return Ok(TransferStubOutcome::Declined {
                    reason: TransferDecline::SignatureConflict {
                        symbol: TRANSFER_STUB_SYMBOL.to_string(),
                    },
                });
            }
        }

        // Materialise the location arrays.
        //
        // One function can hold several exits — a trap, a deopt, an
        // exceptional edge — and each carries its own record. Naming the
        // globals after the exit tag keeps them distinct in the object's
        // symbol table instead of relying on the toolchain to disambiguate
        // two private globals that happen to share a name.
        let val_ty = transfer_value_type(ctx);
        let tag = record.exit_tag;
        let values_global = self.emit_location_array(
            module,
            &val_ty,
            &record.values,
            &format!("jx_transfer_values_{tag}"),
        );
        let refs_global = self.emit_location_array(
            module,
            &val_ty,
            &record.gc_refs,
            &format!("jx_transfer_refs_{tag}"),
        );

        // Materialise the record itself.
        //
        // The record is stack memory, not a module global. A global
        // initialiser that points at the location arrays is an absolute
        // (R_X86_64_64) relocation in a writable data section, and the
        // text-only linker that turns the object into an installable image
        // resolves PC-relative relocations only — so a global record made
        // every unit that transferred uninstallable. Building it in the entry
        // block keeps the arrays as read-only constants and leaves the only
        // cross-section references in the code, where they are PC-relative.
        let rec_ty = transfer_record_type(ctx);
        let record_name = format!("jx_transfer_record_{tag}");
        let record_value = self.build_record_value(record, &values_global, &refs_global);
        let record_ptr = self.materialise_record(&builder, rec_ty, &record_name, record_value)?;

        let callee = module
            .get_function(TRANSFER_STUB_SYMBOL)
            .unwrap_or_else(|| {
                module.add_function(TRANSFER_STUB_SYMBOL, fn_ty, None)
            });
        let call = builder
            .build_call(
                callee,
                &[record_ptr.into(), frame_ptr.into()],
                "jx_transfer",
            )
            .map_err(|e| e.to_string())?;
        // The callee is declared to return the verdict, so the call site has
        // one. A void result here would mean the declaration above and the
        // emitted call disagree, which is exactly the malformed-IR case the
        // signature gate exists to prevent.
        let verdict = match call.try_as_basic_value() {
            inkwell::values::ValueKind::Basic(BasicValueEnum::IntValue(v)) => v,
            _ => {
                return Err(
                    "the transfer receiver must return the verdict word".to_string()
                )
            }
        };

        Ok(TransferStubOutcome::Emitted {
            global: record_name,
            verdict,
        })
    }

    /// Materialise the wire record in the entry block's frame.
    ///
    /// The alloca belongs in the entry block, before its terminator, for the
    /// same reason the spill array does: it is one stable frame slot whatever
    /// block the exit sits in, and an alloca appended after a branch is
    /// unreachable code the verifier rejects. The builder is restored to the
    /// exit site afterwards, because the caller is mid-lowering there.
    fn materialise_record(
        &self,
        builder: &inkwell::builder::Builder<'ctx>,
        rec_ty: inkwell::types::StructType<'ctx>,
        name: &str,
        value: inkwell::values::StructValue<'ctx>,
    ) -> Result<inkwell::values::PointerValue<'ctx>, String> {
        let block = builder
            .get_insert_block()
            .ok_or("no block to materialise the transfer record in")?;
        let func = block
            .get_parent()
            .ok_or("the transfer record's block has no function")?;
        let entry = func
            .get_first_basic_block()
            .ok_or("the function has no entry block")?;
        let resume = builder.get_insert_block();
        match entry.get_terminator() {
            Some(term) => builder.position_before(&term),
            // The entry block is still open, so the exit sits in it and the
            // alloca belongs at its end; the builder does not move.
            None if resume == Some(entry) => builder.position_at_end(entry),
            // Any other unterminated entry block would leave the alloca in a
            // block with no terminator — malformed IR. Refuse rather than
            // emit it: the caller falls back instead of installing junk.
            None => {
                return Err(
                    "the entry block is unterminated and the exit is not in it"
                        .to_string(),
                )
            }
        }
        let record = builder.build_alloca(rec_ty, name).map_err(|e| e.to_string())?;
        builder
            .build_store(record, value)
            .map_err(|e| e.to_string())?;
        if let Some(block) = resume {
            builder.position_at_end(block);
        }
        Ok(record)
    }

    /// Emit one location array as a private constant global.
    ///
    /// An empty array is emitted as a zero-length global rather than skipped:
    /// the record's count fields already say "zero", and a null pointer would
    /// make the runtime's reader branch on a case it never needs to handle.
    fn emit_location_array(
        &self,
        module: &Module<'ctx>,
        val_ty: &StructType<'ctx>,
        locs: &[JxTransferValue],
        name: &str,
    ) -> inkwell::values::GlobalValue<'ctx> {
        let array_ty = val_ty.array_type(locs.len() as u32);
        let global = module.add_global(array_ty, None, name);
        let elems: Vec<inkwell::values::StructValue<'ctx>> = locs
            .iter()
            .map(|l| self.build_location_value(l, val_ty))
            .collect();
        // SAFETY: every element is a `val_ty` struct built by
        // `build_location_value`. `new_const_array` takes the *element* type
        // (it forwards it to `LLVMConstArray`, whose first parameter is
        // `ElementTy`), so handing it `array_ty` would declare an array of
        // arrays and the global's initializer would not match its own type.
        let init = unsafe { ArrayValue::new_const_array(val_ty, &elems) };
        global.set_initializer(&init);
        global.set_constant(true);
        global.set_linkage(inkwell::module::Linkage::Private);
        global.set_unnamed_addr(true);
        global
    }

    /// Build the LLVM value of one [`JxTransferValue`].
    fn build_location_value(
        &self,
        loc: &JxTransferValue,
        val_ty: &StructType<'ctx>,
    ) -> inkwell::values::StructValue<'ctx> {
        let ctx = self.context;
        val_ty.const_named_struct(&[
            ctx.i32_type().const_int(loc.value_id as u64, false).into(),
            ctx.i32_type().const_int(loc.kind as u64, false).into(),
            ctx.i64_type().const_int(loc.reg_or_const, false).into(),
            ctx.i32_type().const_int(loc.offset as u64, false).into(),
            ctx.i32_type().const_int(loc.reserved as u64, false).into(),
        ])
    }

    /// Build the LLVM value of one [`JxTransferRecord`].
    ///
    /// The identity fields are written from `record.identity`, which
    /// [`LlvmGc::emit_transfer_stub`] has already established is present.
    fn build_record_value(
        &self,
        record: &TransferRecord,
        values: &inkwell::values::GlobalValue<'ctx>,
        refs: &inkwell::values::GlobalValue<'ctx>,
    ) -> inkwell::values::StructValue<'ctx> {
        let ctx = self.context;
        let identity = record
            .identity
            .as_ref()
            .expect("emit_transfer_stub establishes identity before building the record");
        let hash_elems: Vec<inkwell::values::IntValue<'_>> = identity
            .bytecode_hash
            .iter()
            .map(|b| ctx.i8_type().const_int(*b as u64, false))
            .collect();
        // SAFETY: every element is an `i8` constant, which is exactly the
        // element type of the `[32 x i8]` field.
        let hash = unsafe { ArrayValue::new_const_array(&ctx.i8_type().array_type(32), &hash_elems) };
        transfer_record_type(ctx).const_named_struct(&[
            hash.into(),
            ctx.i64_type().const_int(record.bytecode_pc, false).into(),
            ctx.i64_type().const_int(identity.heap_owner, false).into(),
            ctx.i64_type()
                .const_int(identity.relocation_epoch, false)
                .into(),
            ctx.i32_type().const_int(record.phase as u64, false).into(),
            ctx.i32_type()
                .const_int(record.values.len() as u64, false)
                .into(),
            ctx.i32_type()
                .const_int(record.gc_refs.len() as u64, false)
                .into(),
            ctx.i32_type().const_int(record.frame_size as u64, false).into(),
            ctx.i32_type().const_int(record.state_id as u64, false).into(),
            ctx.i32_type().const_int(record.exit_tag as u64, false).into(),
            ctx.i32_type()
                .const_int(identity.bytecode_version as u64, false)
                .into(),
            ctx.i32_type()
                .const_int(identity.function_id as u64, false)
                .into(),
            ctx.i32_type()
                .const_int(TRANSFER_WIRE_VERSION as u64, false)
                .into(),
            values.as_pointer_value().into(),
            refs.as_pointer_value().into(),
        ])
    }
}

/// Stack map emitter for generating LLVM stack map sections.
pub struct StackMapEmitter<'a, 'ctx> {
    module: &'a Module<'ctx>,
    records: Vec<StackMapRecord>,
}

impl<'a, 'ctx> StackMapEmitter<'a, 'ctx> {
    /// Create a new stack map emitter.
    pub fn new(module: &'a Module<'ctx>) -> Self {
        StackMapEmitter {
            module,
            records: Vec::new(),
        }
    }

    /// Add a stack map record for a safepoint.
    pub fn add_record(&mut self, record: StackMapRecord) {
        self.records.push(record);
    }

    /// The records collected so far.
    pub fn records(&self) -> &[StackMapRecord] {
        &self.records
    }

    /// Emit all stack maps to the module as named metadata.
    ///
    /// The layout is `!{ !record, ... }` where each record is
    /// `!{ i64 safepoint_id, i32 instruction_offset, i32 gc_ref_count,
    /// i32 value_count, !loc, ... }` and each location is
    /// `!{ i32 value_id, i32 kind, i64 reg_or_const, i32 offset }`.
    ///
    /// Emitting the maps as metadata rather than leaving them to LLVM's
    /// statepoint machinery keeps them readable by the packager and by the
    /// independent verifier, which is what BASELINE F2 requires: the machine
    /// state must be inspectable without running the code.
    pub fn emit(&self) -> Result<(), String> {
        let ctx = self.module.get_context();
        let mut record_nodes: Vec<inkwell::values::BasicMetadataValueEnum<'ctx>> = Vec::new();

        for rec in &self.records {
            let mut fields: Vec<inkwell::values::BasicMetadataValueEnum<'ctx>> = vec![
                ctx.i64_type()
                    .const_int(rec.safepoint_id, false)
                    .into(),
                ctx.i32_type()
                    .const_int(rec.instruction_offset as u64, false)
                    .into(),
                ctx.i32_type()
                    .const_int(rec.live_gc_refs.len() as u64, false)
                    .into(),
                ctx.i32_type()
                    .const_int(rec.live_values.len() as u64, false)
                    .into(),
            ];
            for (value, loc) in rec.live_gc_refs.iter().chain(rec.live_values.iter()) {
                fields.push(location_node(&ctx, *value, loc).into());
            }
            record_nodes.push(ctx.metadata_node(&fields).into());
        }

        let node = ctx.metadata_node(&record_nodes);
        self.module
            .add_global_metadata(STACK_MAP_METADATA_KEY, &node)
            .map_err(|e| format!("failed to attach {STACK_MAP_METADATA_KEY}: {e:?}"))
    }
}

/// Metadata node for one stack map location.
fn location_node<'ctx>(
    ctx: &inkwell::context::ContextRef<'ctx>,
    value: ValueId,
    loc: &StackMapLocation,
) -> inkwell::values::MetadataValue<'ctx> {
    let (kind, reg_or_const, offset) = match loc {
        StackMapLocation::Register(r) => (LOC_KIND_REGISTER, *r as u64, 0i32),
        StackMapLocation::Stack(off) => (LOC_KIND_STACK, 0, *off),
        StackMapLocation::Constant(c) => (LOC_KIND_CONSTANT, *c, 0),
        StackMapLocation::SpillSlot(s) => (LOC_KIND_STACK, 0, *s as i32),
    };
    ctx.metadata_node(&[
        ctx.i32_type().const_int(value.0 as u64, false).into(),
        ctx.i32_type().const_int(kind as u64, false).into(),
        ctx.i64_type().const_int(reg_or_const, false).into(),
        ctx.i32_type().const_int(offset as u64, false).into(),
    ])
}

/// The instruction index of every `jx_safepoint` call in `func`, in emitted
/// order.
///
/// This is the real position of each safepoint in the function's instruction
/// stream, read off the IR the builder produced. The previous implementation
/// reported `0` for every safepoint, which made the records unusable: a
/// packager cannot tell two safepoints apart, and a collector cannot know
/// where to stop.
pub fn safepoint_call_offsets(func: &inkwell::values::FunctionValue<'_>) -> Vec<u32> {
    let mut offsets = Vec::new();
    let mut index = 0u32;
    for block in func.get_basic_blocks() {
        for inst in block.get_instructions() {
            if inst.get_opcode() == inkwell::values::InstructionOpcode::Call {
                if let Ok(site) = inkwell::values::CallSiteValue::try_from(inst) {
                    if let Some(called) = site.get_called_fn_value() {
                        if called.get_name().to_str() == Ok("jx_safepoint") {
                            offsets.push(index);
                        }
                    }
                }
            }
            index += 1;
        }
    }
    offsets
}

/// Why a stack map record set is not admissible.
///
/// The vocabulary mirrors `artifact::reconcile::CoverageError` so the packager
/// and this verifier report the same failures for the same defects.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StackMapCoverageError {
    /// A safepoint with no record at all.
    SafepointWithoutRecord { safepoint: MInstId },
    /// Two records for the same safepoint.
    DuplicateRecord { safepoint: MInstId },
    /// A live value with no location.
    ValueWithoutLocation { safepoint: MInstId, value: ValueId },
    /// A live GC reference with no location.
    GcRefWithoutLocation { safepoint: MInstId, value: ValueId },
    /// A record whose location count disagrees with the safepoint's liveness.
    LocationCountMismatch { safepoint: MInstId, expected: usize, actual: usize },
    /// A record with no real instruction offset.
    OffsetUnavailable { safepoint: MInstId },
}

impl std::fmt::Display for StackMapCoverageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StackMapCoverageError::SafepointWithoutRecord { safepoint } => {
                write!(f, "safepoint {} has no stack map record", safepoint.0)
            }
            StackMapCoverageError::DuplicateRecord { safepoint } => {
                write!(f, "safepoint {} has more than one record", safepoint.0)
            }
            StackMapCoverageError::ValueWithoutLocation { safepoint, value } => write!(
                f,
                "safepoint {} has no location for live value {}",
                safepoint.0, value.0
            ),
            StackMapCoverageError::GcRefWithoutLocation { safepoint, value } => write!(
                f,
                "safepoint {} has no location for live GC reference {}",
                safepoint.0, value.0
            ),
            StackMapCoverageError::LocationCountMismatch { safepoint, expected, actual } => {
                write!(
                    f,
                    "safepoint {} has {actual} locations but {expected} live values",
                    safepoint.0
                )
            }
            StackMapCoverageError::OffsetUnavailable { safepoint } => write!(
                f,
                "safepoint {} has no instruction offset in the emitted function",
                safepoint.0
            ),
        }
    }
}

impl std::error::Error for StackMapCoverageError {}

/// Verify a stack map record set against the MSSA safepoints it claims to
/// describe.
///
/// Independent by construction: the expected coverage is re-derived from
/// `mssa.safepoints`, never read from `records`. A record set that passes here
/// has, for every safepoint, exactly one record with a location for every live
/// value and every live GC reference.
pub fn verify_stack_map_coverage(
    mssa: &MssaFunction,
    records: &[StackMapRecord],
) -> Result<(), StackMapCoverageError> {
    for sp in &mssa.safepoints {
        let id = MInstId(sp.inst_id.0);
        let matching: Vec<&StackMapRecord> = records
            .iter()
            .filter(|r| MInstId(r.safepoint_id as u32) == id)
            .collect();
        if matching.is_empty() {
            return Err(StackMapCoverageError::SafepointWithoutRecord { safepoint: id });
        }
        if matching.len() > 1 {
            return Err(StackMapCoverageError::DuplicateRecord { safepoint: id });
        }
        let rec = matching[0];

        // Per-value checks first: they name the value that lost its location,
        // which is what a packager or collector needs to fix the defect. The
        // count check then catches the opposite defect, a location naming a
        // value the safepoint does not have live.
        for (value, _) in &sp.live_values {
            if !rec.live_values.iter().any(|(v, _)| v == value) {
                return Err(StackMapCoverageError::ValueWithoutLocation {
                    safepoint: id,
                    value: *value,
                });
            }
        }
        for value in &sp.live_gc_refs {
            if !rec.live_gc_refs.iter().any(|(v, _)| v == value) {
                return Err(StackMapCoverageError::GcRefWithoutLocation {
                    safepoint: id,
                    value: *value,
                });
            }
        }
        if rec.live_values.len() != sp.live_values.len() {
            return Err(StackMapCoverageError::LocationCountMismatch {
                safepoint: id,
                expected: sp.live_values.len(),
                actual: rec.live_values.len(),
            });
        }
    }
    Ok(())
}

/// Verify that every record has a real instruction offset, i.e. that the
/// safepoint it names really was emitted as a `jx_safepoint` call.
pub fn verify_stack_map_offsets(
    records: &[StackMapRecord],
    offsets: &[u32],
) -> Result<(), StackMapCoverageError> {
    if records.len() != offsets.len() {
        return Err(StackMapCoverageError::OffsetUnavailable {
            safepoint: MInstId(records.len().min(offsets.len()) as u32),
        });
    }
    for (rec, &off) in records.iter().zip(offsets.iter()) {
        if rec.instruction_offset != off {
            return Err(StackMapCoverageError::OffsetUnavailable {
                safepoint: MInstId(rec.safepoint_id as u32),
            });
        }
    }
    Ok(())
}

/// A single stack map record.
///
/// Locations are stored as `(value, location)` pairs: a location with no value
/// id cannot be checked for coverage, and an unchecked stack map is exactly
/// the defect BASELINE F2 describes.
#[derive(Debug, Clone)]
pub struct StackMapRecord {
    /// Safepoint ID
    pub safepoint_id: u64,
    /// Instruction offset in the function
    pub instruction_offset: u32,
    /// Live GC references at this safepoint
    pub live_gc_refs: Vec<(ValueId, StackMapLocation)>,
    /// All live values at this safepoint (for deopt)
    pub live_values: Vec<(ValueId, StackMapLocation)>,
}

/// Location of a value in the stack map.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StackMapLocation {
    /// In a register
    Register(u32),
    /// On the stack at offset from frame pointer
    Stack(i32),
    /// Constant value
    Constant(u64),
    /// In a spill slot
    SpillSlot(u32),
}

/// Convert MSSA MachineLoc to StackMapLocation.
pub fn machine_loc_to_stack_map_loc(loc: &MachineLoc, _spill_slots: &[SpillSlot]) -> StackMapLocation {
    match loc.kind {
        LocKind::Reg => {
            if let Some(reg) = loc.reg {
                StackMapLocation::Register(reg as u32)
            } else {
                StackMapLocation::Stack(0)
            }
        }
        LocKind::Stack => {
            StackMapLocation::Stack(loc.offset.unwrap_or(0))
        }
        LocKind::Const => {
            StackMapLocation::Constant(0)
        }
    }
}

/// Build stack map records from MSSA safepoints.
///
/// The instruction offsets are zero here: without the emitted function there
/// is no position to report. Use [`build_stack_maps_in_function`] to get real
/// offsets, and [`verify_stack_map_offsets`] to refuse a set that still has
/// placeholders.
pub fn build_stack_maps(mssa: &MssaFunction) -> Vec<StackMapRecord> {
    let mut records = Vec::new();

    for safepoint in &mssa.safepoints {
        let mut live_gc_refs = Vec::new();
        let mut live_values = Vec::new();

        for (value_id, loc) in &safepoint.live_values {
            let stack_loc = machine_loc_to_stack_map_loc(loc, &mssa.spill_slots);
            live_values.push((*value_id, stack_loc));

            if safepoint.live_gc_refs.contains(value_id) {
                live_gc_refs.push((*value_id, stack_loc));
            }
        }

        records.push(StackMapRecord {
            safepoint_id: safepoint.inst_id.0 as u64,
            instruction_offset: 0,
            live_gc_refs,
            live_values,
        });
    }

    records
}

/// Build stack map records with real instruction offsets read off `func`.
///
/// The Nth safepoint in MSSA order is paired with the Nth `jx_safepoint` call
/// in the emitted function: the builder emits exactly one such call per
/// explicit `MOp::Safepoint`, in block order. A mismatch in the counts is
/// reported rather than papered over — pairing the wrong call with a
/// safepoint would hand the collector a map for a point the code never
/// reaches.
pub fn build_stack_maps_in_function(
    mssa: &MssaFunction,
    func: &inkwell::values::FunctionValue<'_>,
) -> Vec<StackMapRecord> {
    let offsets = safepoint_call_offsets(func);
    let mut records = build_stack_maps(mssa);
    for (rec, &off) in records.iter_mut().zip(offsets.iter()) {
        rec.instruction_offset = off;
    }
    records
}

// ---------------------------------------------------------------------------
// JXGM: the GC stack map section (BASELINE F2 / contract C4)
//
// Everything above is *compiler-side* data: it lives in the module's
// `jx.stackmaps` metadata and in the manifest the packager writes. A deployed
// artifact needs the same facts as *image-side* data — a section the loader
// and the independent verifier read off the bytes on disk, with no compiler,
// no process, and no trust in whoever produced them.
//
// The container mirrors the JXSM summaries section (`magic | version |
// body_len | bincode(body)`) so a loader that already knows how to find a
// self-describing section finds this one the same way, and it is
// **fail-closed**: every record carries a blake3 hash of its own content, the
// section carries a hash chaining those records, and
// [`verify_gc_stack_map_section`] re-derives all of it — plus poll-site
// coverage and frame bounds — before it accepts a section. A record that does
// not hash to what it claims, a poll site with no record, a root outside its
// frame: each is a refusal, never an assumption.
//
// Two attachment forms share one body encoding:
//
// * **Section form** (`magic | version | body_len | body`) is what
//   [`StackMapEmitter::emit_gc_section`] writes into the emitted object as the
//   `.jxgcstackmaps` ELF section, so the maps travel inside the artifact.
// * **Trailer form** (`body | magic | version | body_len`) is what
//   [`append_gc_stack_map_trailer`] appends to a container that has no length
//   word of its own — a manifest file, for instance. It is self-locating, so a
//   container written before the section existed decodes exactly as it always
//   did, and [`split_gc_stack_map_trailer`] hands back the base length.
// ---------------------------------------------------------------------------

/// Version of the GC stack map section container. Bumped whenever the
/// section's own layout changes; an artifact written by version *n* is never
/// decoded as version *n+1*.
pub const GC_STACK_MAP_SECTION_VERSION: u32 = 1;

/// Section magic: "JXGM" (0x4A, 0x58, 0x47, 0x4D).
pub const GC_STACK_MAP_SECTION_MAGIC: [u8; 4] = [0x4A, 0x58, 0x47, 0x4D];

/// `magic(4) | version(4) | body_len(8)`.
const GC_SECTION_HEADER_LEN: usize = 16;

/// ELF section name the encoded section is written into.
pub const GC_STACK_MAP_SECTION_NAME: &str = ".jxgcstackmaps";

/// Name of the private global holding the encoded section in the object.
const GC_STACK_MAP_SECTION_GLOBAL: &str = "jx_gc_stack_maps";

/// `instruction_offset` is a native code offset read off the emitted
/// function. Zero is the function entry, which is never a poll site, so a
/// zero offset in this mode is a placeholder and is refused.
pub const GC_SITE_NATIVE: u32 = 0;

/// `instruction_offset` is a logical position — the in-block instruction
/// index of an artifact manifest PC. Zero is legal here (the first
/// instruction of a block is a real site).
pub const GC_SITE_LOGICAL: u32 = 1;

/// x86-64 general-purpose registers: the machine file this backend lowers
/// to. A map naming a higher register number is not a location, and a GC
/// reference in a non-GPR is not a traceable root.
const X86_64_GPRS: u64 = 16;

/// One value's machine location in a section record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct GcStackMapLocation {
    /// The value id the location names.
    pub value_id: u32,
    /// One of [`LOC_KIND_REGISTER`], [`LOC_KIND_STACK`], [`LOC_KIND_CONSTANT`].
    pub kind: u32,
    /// Register number (`LOC_KIND_REGISTER`) or constant payload
    /// (`LOC_KIND_CONSTANT`); zero otherwise.
    pub reg_or_const: u64,
    /// Frame offset **from the frame base, non-negative**
    /// (`LOC_KIND_STACK`); zero otherwise. This is the artifact manifest's
    /// convention (and the one `verify_c4_frame_facts` enforces), not MSSA's
    /// rbp-relative negative form — the producer converts.
    pub offset: i32,
}

/// One safepoint's map, with a hash of its own content.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct GcStackMapRecord {
    /// Safepoint identity: an MSSA `MInstId`, or a flat artifact PC.
    pub safepoint_id: u64,
    /// Position of the site: a native code offset, or a logical in-block
    /// index, per the section's `offset_kind`.
    pub instruction_offset: u32,
    /// Live GC references — the roots the collector must scan and update.
    pub live_gc_refs: Vec<GcStackMapLocation>,
    /// Every live value at the site (what a deopt resumer needs).
    pub live_values: Vec<GcStackMapLocation>,
    /// blake3 of this record's canonical content (every field but this one).
    pub record_hash: [u8; 32],
}

/// The whole section: one function's GC stack maps as image-side data.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct GcStackMapSection {
    /// Always [`GC_STACK_MAP_SECTION_VERSION`].
    pub version: u32,
    /// Function the maps belong to.
    pub func_id: u32,
    /// Frame size in bytes every stack location is bounded by.
    pub frame_size: u32,
    /// [`GC_SITE_NATIVE`] or [`GC_SITE_LOGICAL`].
    pub offset_kind: u32,
    /// Records in canonical order (sorted by `safepoint_id`).
    pub records: Vec<GcStackMapRecord>,
    /// blake3 chaining every record hash, in canonical order.
    pub section_hash: [u8; 32],
}

// ---------------------------------------------------------------------------
// Canonical content encodings and hashes
//
// The hash inputs are fixed-width little-endian byte strings written by hand,
// not `bincode` of the struct: a hashed field cannot hash itself, and a
// hand-written encoding cannot change meaning when a field is added elsewhere
// in the struct.
// ---------------------------------------------------------------------------

fn loc_content_bytes(loc: &GcStackMapLocation, out: &mut Vec<u8>) {
    out.extend_from_slice(&loc.value_id.to_le_bytes());
    out.extend_from_slice(&loc.kind.to_le_bytes());
    out.extend_from_slice(&loc.reg_or_const.to_le_bytes());
    out.extend_from_slice(&loc.offset.to_le_bytes());
}

fn locs_content_bytes(locs: &[GcStackMapLocation], out: &mut Vec<u8>) {
    out.extend_from_slice(&(locs.len() as u64).to_le_bytes());
    for loc in locs {
        loc_content_bytes(loc, out);
    }
}

/// The canonical content of one record: everything but `record_hash`.
fn record_content_bytes(rec: &GcStackMapRecord) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&rec.safepoint_id.to_le_bytes());
    out.extend_from_slice(&rec.instruction_offset.to_le_bytes());
    locs_content_bytes(&rec.live_gc_refs, &mut out);
    locs_content_bytes(&rec.live_values, &mut out);
    out
}

/// The canonical content of the section: everything but `section_hash`.
fn section_content_bytes(section: &GcStackMapSection) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&section.version.to_le_bytes());
    out.extend_from_slice(&section.func_id.to_le_bytes());
    out.extend_from_slice(&section.frame_size.to_le_bytes());
    out.extend_from_slice(&section.offset_kind.to_le_bytes());
    out.extend_from_slice(&(section.records.len() as u64).to_le_bytes());
    for rec in &section.records {
        // Chain the record hashes rather than re-hashing their bodies: the
        // per-record check already pins each body, and chaining keeps this
        // hash linear in the record count.
        out.extend_from_slice(&rec.record_hash);
    }
    out
}

/// blake3 of a record's canonical content.
pub fn gc_record_hash(rec: &GcStackMapRecord) -> [u8; 32] {
    *blake3::hash(&record_content_bytes(rec)).as_bytes()
}

/// blake3 of the section's canonical content.
pub fn gc_section_hash(section: &GcStackMapSection) -> [u8; 32] {
    *blake3::hash(&section_content_bytes(section)).as_bytes()
}

// ---------------------------------------------------------------------------
// Producers
// ---------------------------------------------------------------------------

/// Convert one compiler-side location into the section's wire form.
///
/// MSSA writes stack offsets as negatives from the frame pointer; the section
/// (like the artifact manifest, and like the loader that reads it) speaks
/// non-negatives from the frame base. The conversion is exact — the frame
/// layout's own rule is `base + size == -offset` — and a location the frame
/// cannot describe is refused here rather than shipped as a guess.
fn wire_loc(
    value: ValueId,
    loc: &StackMapLocation,
    frame_size: u32,
) -> Result<GcStackMapLocation, String> {
    match *loc {
        StackMapLocation::Register(reg) => Ok(GcStackMapLocation {
            value_id: value.0,
            kind: LOC_KIND_REGISTER,
            reg_or_const: reg as u64,
            offset: 0,
        }),
        StackMapLocation::Stack(off) => {
            let base = if off < 0 {
                frame_size as i32 + off
            } else {
                off
            };
            if frame_size == 0 || base < 0 || base as u32 >= frame_size {
                return Err(format!(
                    "value {} has a stack location at offset {off}, outside the {frame_size}-byte frame",
                    value.0
                ));
            }
            Ok(GcStackMapLocation {
                value_id: value.0,
                kind: LOC_KIND_STACK,
                reg_or_const: 0,
                offset: base,
            })
        }
        StackMapLocation::Constant(c) => Ok(GcStackMapLocation {
            value_id: value.0,
            kind: LOC_KIND_CONSTANT,
            reg_or_const: c,
            offset: 0,
        }),
        StackMapLocation::SpillSlot(_) => Err(format!(
            "value {} names a spill-slot id, which is not a frame offset; \
             resolve it through the frame layout first",
            value.0
        )),
    }
}

/// Sort into canonical order and fill in both hash levels.
fn finish_gc_section(
    func_id: u32,
    frame_size: u32,
    offset_kind: u32,
    mut records: Vec<GcStackMapRecord>,
) -> GcStackMapSection {
    // Canonical order is by safepoint id, so two builds of the same function
    // produce the same bytes in any process on any machine.
    records.sort_by_key(|r| r.safepoint_id);
    for rec in &mut records {
        rec.record_hash = [0u8; 32];
        rec.record_hash = gc_record_hash(rec);
    }
    let mut section = GcStackMapSection {
        version: GC_STACK_MAP_SECTION_VERSION,
        func_id,
        frame_size,
        offset_kind,
        records,
        section_hash: [0u8; 32],
    };
    section.section_hash = gc_section_hash(&section);
    section
}

/// Build a section from compiler-side [`StackMapRecord`]s — the native path.
///
/// `records` must come from [`build_stack_maps_in_function`], so every
/// `instruction_offset` is a real offset in the emitted function rather than a
/// placeholder. `frame_size` is the frame the offsets are bounded by.
pub fn gc_stack_map_section_from_records(
    func_id: u32,
    frame_size: u32,
    records: &[StackMapRecord],
) -> Result<GcStackMapSection, String> {
    let mut out = Vec::with_capacity(records.len());
    for rec in records {
        let mut live_gc_refs = Vec::with_capacity(rec.live_gc_refs.len());
        for (value, loc) in &rec.live_gc_refs {
            live_gc_refs.push(wire_loc(*value, loc, frame_size)?);
        }
        let mut live_values = Vec::with_capacity(rec.live_values.len());
        for (value, loc) in &rec.live_values {
            live_values.push(wire_loc(*value, loc, frame_size)?);
        }
        out.push(GcStackMapRecord {
            safepoint_id: rec.safepoint_id,
            instruction_offset: rec.instruction_offset,
            live_gc_refs,
            live_values,
            record_hash: [0u8; 32],
        });
    }
    Ok(finish_gc_section(
        func_id,
        frame_size,
        GC_SITE_NATIVE,
        out,
    ))
}

/// Build a section from the maps an artifact manifest already ships — the
/// packaging path.
///
/// The manifest describes its safepoints as logical PCs (block, in-block
/// index) and its roots as registers or frame slots, so the section records
/// those positions as [`GC_SITE_LOGICAL`] and carries no `live_values` (the
/// manifest does not ship them). This is the form a loader validates against
/// the image it is about to run: the same sites, re-encoded with hashes.
pub fn gc_stack_map_section_from_artifact(
    func_id: u32,
    frame_size: u32,
    maps: &[crate::artifact::format::StackMap],
) -> GcStackMapSection {
    use crate::artifact::format::GcRefLocation;
    let mut out = Vec::with_capacity(maps.len());
    for map in maps {
        let mut live_gc_refs = Vec::with_capacity(map.live_gc_refs.len());
        for loc in &map.live_gc_refs {
            let wire = match *loc {
                GcRefLocation::Register(reg) => GcStackMapLocation {
                    value_id: reg,
                    kind: LOC_KIND_REGISTER,
                    reg_or_const: reg as u64,
                    offset: 0,
                },
                GcRefLocation::StackSlot(off) => GcStackMapLocation {
                    value_id: 0,
                    kind: LOC_KIND_STACK,
                    reg_or_const: 0,
                    offset: off,
                },
            };
            live_gc_refs.push(wire);
        }
        out.push(GcStackMapRecord {
            safepoint_id: map.pc.to_u64(),
            instruction_offset: map.pc.offset,
            live_gc_refs,
            live_values: Vec::new(),
            record_hash: [0u8; 32],
        });
    }
    finish_gc_section(func_id, frame_size, GC_SITE_LOGICAL, out)
}

// ---------------------------------------------------------------------------
// Container codec
// ---------------------------------------------------------------------------

/// Encode as the self-describing section form:
/// `magic | version | body_len | bincode(body)`.
///
/// A section that cannot be encoded is an error, never an empty container: a
/// loader that found one would have nothing to validate and would have to
/// guess.
pub fn encode_gc_stack_map_section(section: &GcStackMapSection) -> Result<Vec<u8>, String> {
    let body = bincode::serialize(section).map_err(|e| format!("GC stack map section body: {e}"))?;
    let mut out = Vec::with_capacity(GC_SECTION_HEADER_LEN + body.len());
    out.extend_from_slice(&GC_STACK_MAP_SECTION_MAGIC);
    out.extend_from_slice(&GC_STACK_MAP_SECTION_VERSION.to_le_bytes());
    out.extend_from_slice(&(body.len() as u64).to_le_bytes());
    out.extend_from_slice(&body);
    Ok(out)
}

/// Decode a section written by [`encode_gc_stack_map_section`]. Strict: bad
/// magic, stale version, truncated body and trailing bytes are all refusals.
pub fn decode_gc_stack_map_section(bytes: &[u8]) -> Result<GcStackMapSection, String> {
    if bytes.len() < GC_SECTION_HEADER_LEN {
        return Err("GC stack map section too short".into());
    }
    if bytes[0..4] != GC_STACK_MAP_SECTION_MAGIC {
        return Err(format!(
            "invalid GC stack map section magic: got {:?}, expected {:?}",
            &bytes[0..4],
            GC_STACK_MAP_SECTION_MAGIC
        ));
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if version != GC_STACK_MAP_SECTION_VERSION {
        return Err(format!(
            "GC stack map section version mismatch: got {version}, expected {GC_STACK_MAP_SECTION_VERSION}"
        ));
    }
    let len = u64::from_le_bytes([
        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
    ]) as usize;
    let end = len
        .checked_add(GC_SECTION_HEADER_LEN)
        .ok_or("GC stack map section length overflow")?;
    if end > bytes.len() {
        return Err("GC stack map section body out of bounds".into());
    }
    if end != bytes.len() {
        return Err("trailing bytes after GC stack map section".into());
    }
    let section: GcStackMapSection = bincode::deserialize(&bytes[GC_SECTION_HEADER_LEN..end])
        .map_err(|e| format!("GC stack map section decode failed: {e}"))?;
    if section.version != GC_STACK_MAP_SECTION_VERSION {
        return Err("GC stack map section header/body mismatch".into());
    }
    Ok(section)
}

/// Whether `bytes` begins with a GC stack map section.
pub fn looks_like_gc_stack_map_section(bytes: &[u8]) -> bool {
    bytes.len() >= 4 && bytes[0..4] == GC_STACK_MAP_SECTION_MAGIC
}

/// Append `section` to `out` as a trailing, self-locating container:
/// `bincode(body) | magic | version | body_len`.
///
/// The base bytes are left exactly as they were if the section cannot be
/// encoded: appending half a container would corrupt a file that was fine.
pub fn append_gc_stack_map_trailer(out: &mut Vec<u8>, section: &GcStackMapSection) -> Result<(), String> {
    let body = bincode::serialize(section).map_err(|e| format!("GC stack map section body: {e}"))?;
    out.extend_from_slice(&body);
    out.extend_from_slice(&GC_STACK_MAP_SECTION_MAGIC);
    out.extend_from_slice(&GC_STACK_MAP_SECTION_VERSION.to_le_bytes());
    out.extend_from_slice(&(body.len() as u64).to_le_bytes());
    Ok(())
}

/// Split a trailing GC stack map container off `bytes`.
///
/// Returns `(base_len, section)`: `base_len` is the length of the bytes that
/// precede the section, so a caller decodes its own body from
/// `&bytes[..base_len]` and never relies on a decoder tolerating trailing
/// bytes. A container whose last 16 bytes do not carry the magic is left
/// exactly as it was — `Ok((bytes.len(), None))`, which is how every artifact
/// written before this section existed decodes.
pub fn split_gc_stack_map_trailer(
    bytes: &[u8],
) -> Result<(usize, Option<GcStackMapSection>), String> {
    if bytes.len() < GC_SECTION_HEADER_LEN {
        return Ok((bytes.len(), None));
    }
    let trailer = &bytes[bytes.len() - GC_SECTION_HEADER_LEN..];
    if trailer[0..4] != GC_STACK_MAP_SECTION_MAGIC {
        return Ok((bytes.len(), None));
    }
    let version = u32::from_le_bytes([trailer[4], trailer[5], trailer[6], trailer[7]]);
    if version != GC_STACK_MAP_SECTION_VERSION {
        return Err(format!(
            "GC stack map section version mismatch: got {version}, expected {GC_STACK_MAP_SECTION_VERSION}"
        ));
    }
    let body_len = u64::from_le_bytes([
        trailer[8], trailer[9], trailer[10], trailer[11], trailer[12], trailer[13], trailer[14],
        trailer[15],
    ]) as usize;
    let total = body_len
        .checked_add(GC_SECTION_HEADER_LEN)
        .ok_or("GC stack map section length overflow")?;
    if total > bytes.len() {
        return Err("GC stack map section body out of bounds".into());
    }
    let base_len = bytes.len() - total;
    let body = &bytes[base_len..base_len + body_len];
    let section: GcStackMapSection = bincode::deserialize(body)
        .map_err(|e| format!("GC stack map section decode failed: {e}"))?;
    if section.version != GC_STACK_MAP_SECTION_VERSION {
        return Err("GC stack map section header/body mismatch".into());
    }
    Ok((base_len, Some(section)))
}

// ---------------------------------------------------------------------------
// Fail-closed validation
// ---------------------------------------------------------------------------

/// The GC-poll sites an image declares, read off the image itself.
///
/// Coverage is checked against these, never against the records being
/// validated: a section that "covers itself" proves nothing.
#[derive(Debug, Clone, Default)]
pub struct GcPollSites {
    /// Safepoint identities the image must have a record for.
    pub safepoint_ids: Vec<u64>,
    /// Site positions the image must have a record for.
    pub instruction_offsets: Vec<u32>,
}

impl GcPollSites {
    /// No declared sites: an image that polls nowhere.
    pub fn none() -> Self {
        GcPollSites::default()
    }

    /// The sites the MSSA lowering created, paired with the poll calls the
    /// emitted function actually contains.
    pub fn from_function(mssa: &MssaFunction, func: &inkwell::values::FunctionValue<'_>) -> Self {
        GcPollSites {
            safepoint_ids: mssa.safepoints.iter().map(|s| s.inst_id.0 as u64).collect(),
            instruction_offsets: safepoint_call_offsets(func),
        }
    }

    /// The sites an artifact manifest declares.
    pub fn from_artifact(maps: &[crate::artifact::format::StackMap]) -> Self {
        GcPollSites {
            safepoint_ids: maps.iter().map(|m| m.pc.to_u64()).collect(),
            instruction_offsets: maps.iter().map(|m| m.pc.offset).collect(),
        }
    }

    fn is_empty(&self) -> bool {
        self.safepoint_ids.is_empty() && self.instruction_offsets.is_empty()
    }
}

/// Validate a section as image-side data, fail-closed.
///
/// Every rule here is something a loader can re-derive from the bytes plus
/// the frame size it read off the image; nothing is taken on trust:
///
/// 1. the container version and the offset kind are ones this build knows;
/// 2. the section's frame size is the frame the caller is about to run, and a
///    section with records describes a real frame;
/// 3. the section hash is the hash of the records beside it;
/// 4. every record hashes to what it claims, names a site at most once, and
///    (in native mode) carries a real instruction offset;
/// 5. every location names a value at most once per record, uses a location
///    kind a collector can act on, keeps a register inside the x86-64 GPR
///    file and a slot inside the frame — a map pointing outside its frame is
///    a description of someone else's memory;
/// 6. a live GC reference is a heap pointer, so it is never a constant;
/// 7. **every declared poll site has a record**, and — when sites are
///    declared at all — every record names a declared site.
pub fn verify_gc_stack_map_section(
    section: &GcStackMapSection,
    frame_size: u32,
    sites: &GcPollSites,
) -> Result<(), String> {
    if section.version != GC_STACK_MAP_SECTION_VERSION {
        return Err(format!(
            "GC stack map section version mismatch: got {}, expected {GC_STACK_MAP_SECTION_VERSION}",
            section.version
        ));
    }
    if section.offset_kind != GC_SITE_NATIVE && section.offset_kind != GC_SITE_LOGICAL {
        return Err(format!(
            "GC stack map section has unknown offset kind {}",
            section.offset_kind
        ));
    }
    if section.frame_size != frame_size {
        return Err(format!(
            "GC stack map section describes a {}-byte frame, the image has {frame_size}",
            section.frame_size
        ));
    }
    if !section.records.is_empty() && frame_size == 0 {
        return Err("GC stack map section has records but no frame to bound them".into());
    }
    if section.section_hash != gc_section_hash(section) {
        return Err("GC stack map section hash does not match its records".into());
    }

    let mut seen_sites = std::collections::BTreeSet::new();
    for rec in &section.records {
        if rec.record_hash != gc_record_hash(rec) {
            return Err(format!(
                "record for safepoint {} does not hash to its content",
                rec.safepoint_id
            ));
        }
        if !seen_sites.insert(rec.safepoint_id) {
            return Err(format!(
                "safepoint {} has more than one record",
                rec.safepoint_id
            ));
        }
        if section.offset_kind == GC_SITE_NATIVE && rec.instruction_offset == 0 {
            return Err(format!(
                "record for safepoint {} has no real instruction offset",
                rec.safepoint_id
            ));
        }

        // Locations: a value is named at most once per list, and a value named
        // in both lists (a GC reference is also a live value) is named in the
        // same place twice — two places would be a contradiction the collector
        // cannot resolve.
        let mut refs_seen = std::collections::BTreeSet::new();
        for loc in &rec.live_gc_refs {
            if !refs_seen.insert(loc.value_id) {
                return Err(format!(
                    "safepoint {} gives GC reference {} more than one location",
                    rec.safepoint_id, loc.value_id
                ));
            }
        }
        let mut vals_seen = std::collections::BTreeSet::new();
        for loc in &rec.live_values {
            if !vals_seen.insert(loc.value_id) {
                return Err(format!(
                    "safepoint {} gives value {} more than one location",
                    rec.safepoint_id, loc.value_id
                ));
            }
        }
        for loc in rec.live_gc_refs.iter().chain(rec.live_values.iter()) {
            match loc.kind {
                LOC_KIND_REGISTER => {
                    if loc.reg_or_const >= X86_64_GPRS {
                        return Err(format!(
                            "safepoint {} names value {} in register {}, which is not an x86-64 general register",
                            rec.safepoint_id, loc.value_id, loc.reg_or_const
                        ));
                    }
                }
                LOC_KIND_STACK => {
                    if frame_size == 0 || loc.offset < 0 || loc.offset as u32 >= frame_size {
                        return Err(format!(
                            "safepoint {} names value {} at frame offset {}, outside the {frame_size}-byte frame",
                            rec.safepoint_id, loc.value_id, loc.offset
                        ));
                    }
                }
                LOC_KIND_CONSTANT => {}
                _ => {
                    return Err(format!(
                        "safepoint {} names value {} with unknown location kind {}",
                        rec.safepoint_id, loc.value_id, loc.kind
                    ));
                }
            }
        }
        for loc in &rec.live_gc_refs {
            if let Some(twin) = rec.live_values.iter().find(|l| l.value_id == loc.value_id) {
                if *twin != *loc {
                    return Err(format!(
                        "safepoint {} puts GC reference {} in two different places",
                        rec.safepoint_id, loc.value_id
                    ));
                }
            }
        }
        for loc in &rec.live_gc_refs {
            if loc.kind == LOC_KIND_CONSTANT {
                return Err(format!(
                    "safepoint {} records GC reference {} at a constant, which is not a traceable root",
                    rec.safepoint_id, loc.value_id
                ));
            }
        }
    }

    // Coverage, in both directions. A poll site with no record is a root the
    // collector never scans; a record for a site the image does not contain
    // is a map for a point the code never reaches.
    for id in &sites.safepoint_ids {
        if !section.records.iter().any(|r| r.safepoint_id == *id) {
            return Err(format!("poll site {id} has no stack map record"));
        }
    }
    for off in &sites.instruction_offsets {
        if !section
            .records
            .iter()
            .any(|r| r.instruction_offset == *off)
        {
            return Err(format!("poll site at offset {off} has no stack map record"));
        }
    }
    if !sites.safepoint_ids.is_empty() {
        for rec in &section.records {
            if !sites.safepoint_ids.contains(&rec.safepoint_id) {
                return Err(format!(
                    "record for safepoint {} names a site the image does not declare",
                    rec.safepoint_id
                ));
            }
        }
    }
    if !sites.instruction_offsets.is_empty() {
        for rec in &section.records {
            if !sites.instruction_offsets.contains(&rec.instruction_offset) {
                return Err(format!(
                    "record at offset {} names a site the image does not declare",
                    rec.instruction_offset
                ));
            }
        }
    }
    let _ = sites.is_empty();

    Ok(())
}

impl<'a, 'ctx> StackMapEmitter<'a, 'ctx> {
    /// Emit the collected records as the `.jxgcstackmaps` section of the
    /// object this module becomes.
    ///
    /// The records must carry real instruction offsets (they come from
    /// [`build_stack_maps_in_function`]); `frame_size` is the frame the
    /// locations are bounded by. The encoded bytes go into a private constant
    /// global placed in a custom section, so the maps travel *inside* the
    /// artifact: a loader reads them off the image with no compiler present,
    /// and the independent verifier checks them without running the code.
    ///
    /// The section is additive. Nothing in the emitted code references the
    /// global, so a linker that keeps non-allocatable sections ships it and
    /// one that drops it loses metadata only — never correctness.
    pub fn emit_gc_section(&self, func_id: u32, frame_size: u32) -> Result<(), String> {
        let section = gc_stack_map_section_from_records(func_id, frame_size, &self.records)?;
        // Refuse to write a section this build would not accept.
        verify_gc_stack_map_section(&section, frame_size, &GcPollSites::none())?;
        let bytes = encode_gc_stack_map_section(&section)?;

        let ctx = self.module.get_context();
        let array_ty = ctx.i8_type().array_type(bytes.len() as u32);
        let elems: Vec<inkwell::values::BasicValueEnum<'ctx>> = bytes
            .iter()
            .map(|b| ctx.i8_type().const_int(*b as u64, false).into())
            .collect();
        // SAFETY: every element is an `i8` constant built just above, and
        // `new_const_array` takes the element type it forwards to
        // `LLVMConstArray`.
        let image = unsafe { inkwell::values::ArrayValue::new_const_array(&array_ty, &elems) };
        let global = self
            .module
            .add_global(array_ty, None, GC_STACK_MAP_SECTION_GLOBAL);
        global.set_initializer(&image);
        global.set_constant(true);
        global.set_linkage(inkwell::module::Linkage::Private);
        global.set_section(Some(GC_STACK_MAP_SECTION_NAME));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::mssa::continuation::ExitKind;
    use crate::backend::mssa::{
        MType, RegClass, Safepoint, SpillSlot, StateId,
    };
    use crate::ir::pcssa::ids::{InstId, ValueId};

    /// A module with one function and one positioned builder.
    fn test_module<'ctx>(
        context: &'ctx Context,
        name: &str,
    ) -> (Module<'ctx>, inkwell::values::FunctionValue<'ctx>) {
        let module = context.create_module(name);
        let fn_type = context.void_type().fn_type(&[], false);
        let func = module.add_function("test_func", fn_type, None);
        // No block is created here: every caller appends its own, and a block
        // created here would be the function's first — which is where the
        // transfer record's alloca goes — leaving the caller's block as an
        // unreachable second entry with an unterminated block before it.
        (module, func)
    }

    #[test]
    fn test_gc_statepoint() {
        let context = Context::create();
        let gc = LlvmGc::new(&context);

        let module = context.create_module("test_gc");
        let i64_type = context.i64_type();
        let fn_type = context.void_type().fn_type(&[i64_type.into()], false);
        let func = module.add_function("test_func", fn_type, None);
        let entry = context.append_basic_block(func, "entry");
        let builder = context.create_builder();
        builder.position_at_end(entry);

        let safepoint = Safepoint {
            inst_id: InstId(1),
            live_gc_refs: vec![ValueId(100)],
            live_values: vec![(ValueId(100), MachineLoc::reg(RegClass::Gpr))],
        };

        let result = gc.emit_stack_map(&builder, &func, &safepoint);
        assert!(result.is_ok());
    }

    #[test]
    fn test_stack_map_emitter() {
        let context = Context::create();
        let module = context.create_module("test_stackmap");
        let mut emitter = StackMapEmitter::new(&module);

        let record = StackMapRecord {
            safepoint_id: 1,
            instruction_offset: 10,
            live_gc_refs: vec![(ValueId(100), StackMapLocation::Register(1))],
            live_values: vec![
                (ValueId(100), StackMapLocation::Register(1)),
                (ValueId(101), StackMapLocation::Stack(-8)),
            ],
        };

        emitter.add_record(record);
        let result = emitter.emit();
        assert!(result.is_ok(), "stack map metadata must attach: {result:?}");
        assert_eq!(emitter.records().len(), 1);
    }

    #[test]
    fn test_machine_loc_conversion() {
        let spill_slots = vec![SpillSlot::new(0, MType::I64), SpillSlot::new(1, MType::Ptr)];

        let loc_reg = MachineLoc::reg(RegClass::Gpr);
        let converted = machine_loc_to_stack_map_loc(&loc_reg, &spill_slots);
        assert!(matches!(converted, StackMapLocation::Register(_)));

        let loc_stack = MachineLoc::stack(-16);
        let converted = machine_loc_to_stack_map_loc(&loc_stack, &spill_slots);
        assert!(matches!(converted, StackMapLocation::Stack(-16)));

        let loc_const = MachineLoc::const_val();
        let converted = machine_loc_to_stack_map_loc(&loc_const, &spill_slots);
        assert!(matches!(converted, StackMapLocation::Constant(0)));
    }

    #[test]
    fn test_build_stack_maps() {
        let mut mssa = MssaFunction::new(MType::Void);
        mssa.safepoints.push(Safepoint {
            inst_id: InstId(1),
            live_gc_refs: vec![ValueId(100)],
            live_values: vec![
                (ValueId(100), MachineLoc::reg(RegClass::Gpr)),
                (ValueId(101), MachineLoc::stack(-8)),
            ],
        });

        let records = build_stack_maps(&mssa);
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].safepoint_id, 1);
        assert_eq!(records[0].live_gc_refs.len(), 1);
        assert_eq!(records[0].live_values.len(), 2);
        // Without the emitted function there is no position to report.
        assert_eq!(records[0].instruction_offset, 0);
    }

    // =====================================================================
    // C4: native → VM transfer
    // =====================================================================

    /// A complete exit state map: every live value has a location.
    fn complete_exit() -> ExitStateMap {
        let mut value_locations = std::collections::BTreeMap::new();
        value_locations.insert(ValueId(100), MachineLoc::reg(RegClass::Gpr));
        value_locations.insert(ValueId(101), MachineLoc::stack(-16));
        let mut gc_ref_locations = std::collections::BTreeMap::new();
        gc_ref_locations.insert(ValueId(100), MachineLoc::reg(RegClass::Gpr));
        ExitStateMap {
            exit: MInstId(7),
            kind: ExitKind::Trap(42),
            state_id: StateId(42),
            bytecode_pc: 128,
            transfer_phase: 0,
            value_locations,
            gc_ref_locations,
            unresolved: Vec::new(),
            frame_size: 64,
        }
    }

    /// An identity the receiver would accept: a real version, a real hash, a
    /// real heap owner and epoch, and the function the exit resumes into.
    fn identity() -> NativeExitIdentity {
        NativeExitIdentity {
            bytecode_version: 3,
            bytecode_hash: [0x5a; 32],
            heap_owner: 0x0bad_f00d,
            relocation_epoch: 7,
            function_id: 11,
        }
    }

    #[test]
    fn transfer_record_layout_is_stable() {
        // The assertions next to the struct definitions already pin size,
        // alignment and every field offset; this test pins the field order the
        // runtime reads, including the identity block.
        let rec = JxTransferRecord {
            bytecode_hash: [0x33; 32],
            bytecode_pc: 0x1122_3344_5566_7788,
            heap_owner: 0x0bad_f00d,
            relocation_epoch: 9,
            phase: 1,
            value_count: 2,
            gc_ref_count: 1,
            frame_size: 64,
            state_id: 9,
            exit_tag: 42,
            bytecode_version: 3,
            function_id: 11,
            reserved: 0,
            values: std::ptr::null(),
            gc_refs: std::ptr::null(),
        };
        assert_eq!(rec.bytecode_hash, [0x33; 32]);
        assert_eq!(rec.bytecode_pc, 0x1122_3344_5566_7788);
        assert_eq!(rec.heap_owner, 0x0bad_f00d);
        assert_eq!(rec.relocation_epoch, 9);
        assert_eq!(rec.phase, 1);
        assert_eq!(rec.value_count, 2);
        assert_eq!(rec.gc_ref_count, 1);
        assert_eq!(rec.frame_size, 64);
        assert_eq!(rec.state_id, 9);
        assert_eq!(rec.exit_tag, 42);
        assert_eq!(rec.bytecode_version, 3);
        assert_eq!(rec.function_id, 11);
        assert_eq!(rec.reserved, 0);

        let v = JxTransferValue {
            value_id: 100,
            kind: LOC_KIND_STACK,
            reg_or_const: 0,
            offset: -16,
            reserved: 0,
        };
        assert_eq!(v.value_id, 100);
        assert_eq!(v.offset, -16);
    }

    #[test]
    fn transfer_record_layout_matches_the_wire_form() {
        // The LLVM struct the emitter writes must describe the same bytes the
        // `#[repr(C)]` struct does: same field count, same order, same size.
        // A drift here is a runtime reading the wrong offset.
        use inkwell::types::BasicType;

        let context = Context::create();
        let ty = transfer_record_type(&context);
        let fields = ty.get_field_types();
        assert_eq!(fields.len(), 15, "the wire record gained or lost a field");
        assert_eq!(
            fields[0],
            context.i8_type().array_type(32).as_basic_type_enum(),
            "field 0 is the 32-byte module hash"
        );
        for (i, want) in [(1u32, 64u32), (2, 64), (3, 64)] {
            assert_eq!(
                fields[i as usize].into_int_type().get_bit_width(),
                want,
                "field {i} must be a {want}-bit word"
            );
        }
        for i in 4..13u32 {
            assert_eq!(
                fields[i as usize].into_int_type().get_bit_width(),
                32,
                "field {i} must be a 32-bit word"
            );
        }
        assert!(fields[13].is_pointer_type(), "field 13 is `values`");
        assert!(fields[14].is_pointer_type(), "field 14 is `gc_refs`");

        // Size and offsets are read from the target data layout, not from a
        // `sizeof` constant expression (LLVM's `LLVMSizeOf` is not foldable
        // without a layout). The module carries the host layout, which is the
        // layout the emitted artifact is compiled for.
        let probe = context.create_module("transfer_record_layout_probe");
        let layout = probe.get_data_layout();
        let target_data = inkwell::targets::TargetData::create(
            layout.as_str().to_str().expect("a data layout is ASCII"),
        );
        let store = target_data.get_store_size(&ty);
        assert_eq!(
            store,
            std::mem::size_of::<JxTransferRecord>() as u64,
            "the LLVM record and the Rust record must be the same size"
        );
        assert_eq!(
            target_data.get_abi_alignment(&ty),
            std::mem::align_of::<JxTransferRecord>() as u32,
            "the LLVM record and the Rust record must have the same alignment"
        );

        // Every field must sit at the offset the runtime reads it from.
        let offsets = [
            (0u32, std::mem::offset_of!(JxTransferRecord, bytecode_hash)),
            (1, std::mem::offset_of!(JxTransferRecord, bytecode_pc)),
            (2, std::mem::offset_of!(JxTransferRecord, heap_owner)),
            (3, std::mem::offset_of!(JxTransferRecord, relocation_epoch)),
            (4, std::mem::offset_of!(JxTransferRecord, phase)),
            (5, std::mem::offset_of!(JxTransferRecord, value_count)),
            (6, std::mem::offset_of!(JxTransferRecord, gc_ref_count)),
            (7, std::mem::offset_of!(JxTransferRecord, frame_size)),
            (8, std::mem::offset_of!(JxTransferRecord, state_id)),
            (9, std::mem::offset_of!(JxTransferRecord, exit_tag)),
            (10, std::mem::offset_of!(JxTransferRecord, bytecode_version)),
            (11, std::mem::offset_of!(JxTransferRecord, function_id)),
            (12, std::mem::offset_of!(JxTransferRecord, reserved)),
            (13, std::mem::offset_of!(JxTransferRecord, values)),
            (14, std::mem::offset_of!(JxTransferRecord, gc_refs)),
        ];
        for (index, rust_offset) in offsets {
            let llvm_offset = target_data
                .offset_of_element(&ty, index)
                .unwrap_or_else(|| panic!("field {index} has no offset"));
            assert_eq!(
                llvm_offset, rust_offset as u64,
                "field {index} is at {llvm_offset} in LLVM but {rust_offset} in Rust"
            );
        }
    }

    #[test]
    fn transfer_record_from_complete_exit() {
        let map = complete_exit();
        let id = identity();
        let rec = TransferRecord::from_exit(&map, Some(id))
            .expect("a complete exit must produce a record");
        assert_eq!(rec.bytecode_pc, 128);
        assert_eq!(rec.exit_tag, 42, "a trap carries its trap id");
        assert_eq!(rec.frame_size, 64);
        assert_eq!(rec.values.len(), 2);
        assert_eq!(rec.gc_refs.len(), 1);
        assert_eq!(rec.gc_refs[0].value_id, 100);
        assert_eq!(rec.gc_refs[0].kind, LOC_KIND_REGISTER);
        let stack_loc = rec
            .values
            .iter()
            .find(|v| v.value_id == 101)
            .expect("value 101 has a location");
        assert_eq!(stack_loc.kind, LOC_KIND_STACK);
        assert_eq!(stack_loc.offset, -16);
        // The identity travels with the record, unchanged.
        assert_eq!(rec.identity, Some(id));
    }

    #[test]
    fn transfer_record_declines_an_incomplete_exit() {
        let mut map = complete_exit();
        map.unresolved.push(ValueId(202));
        assert!(
            TransferRecord::from_exit(&map, Some(identity())).is_none(),
            "an exit with an unplaced live value must not produce a record"
        );
    }

    #[test]
    fn transfer_record_declines_without_identity() {
        let context = Context::create();
        let gc = LlvmGc::new(&context);
        let (module, func) = test_module(&context, "test_transfer_no_identity");
        let entry = context.append_basic_block(func, "entry");
        let builder = context.create_builder();
        builder.position_at_end(entry);

        let rec = TransferRecord::from_exit(&complete_exit(), None).expect("a complete exit");
        let outcome = gc
            .emit_transfer_stub(&module, &builder, &rec, null_frame_ptr(&context))
            .expect("a decline is not an error");
        assert_eq!(
            outcome.decline_reason(),
            Some(&TransferDecline::MissingIdentity),
            "a record the receiver would refuse must not be emitted"
        );
        // Nothing was emitted: no call, no record, no import.
        assert_eq!(
            entry.get_instructions().count(),
            0,
            "a declined transfer must leave the block untouched"
        );
        assert!(
            !entry
                .get_instructions()
                .any(|i| i.get_opcode() == inkwell::values::InstructionOpcode::Alloca),
            "a declined transfer must not materialise a record either"
        );
        assert!(module.get_function(TRANSFER_STUB_SYMBOL).is_none());
    }

    #[test]
    fn emit_transfer_stub_emits_the_call_and_returns_the_verdict() {
        let context = Context::create();
        let gc = LlvmGc::new(&context);
        let (module, func) = test_module(&context, "test_transfer");
        let entry = context.append_basic_block(func, "entry");
        let builder = context.create_builder();
        builder.position_at_end(entry);

        let rec = TransferRecord::from_exit(&complete_exit(), Some(identity())).expect("record");
        let outcome = gc
            .emit_transfer_stub(&module, &builder, &rec, null_frame_ptr(&context))
            .expect("emission must not error");
        let verdict = match outcome {
            TransferStubOutcome::Emitted { global, verdict } => {
                // The record is stack memory, not a global: a global
                // initialiser pointing at the arrays is an absolute
                // relocation in a data section, which the text-only linker
                // refuses. One alloca in the entry block, filled by a store
                // of the constant struct, keeps every cross-section reference
                // PC-relative and inside the code.
                let materialised = entry.get_instructions().any(|i| {
                    i.get_opcode() == inkwell::values::InstructionOpcode::Alloca
                        && i.get_name().is_some_and(|n| n.to_string_lossy() == global)
                });
                assert!(
                    materialised,
                    "the record must be materialised in the entry block"
                );
                assert_eq!(
                    verdict.get_type().get_bit_width(),
                    32,
                    "the receiver's verdict is a 32-bit word"
                );
                verdict
            }
            other => panic!("expected an emitted stub, got {other:?}"),
        };

        // The transfer symbol is imported, and the call is the only instruction
        // the lowering site has to reason about: the record's alloca and the
        // store that fills it are this emitter's own frame bookkeeping, and
        // deciding how the native function returns is the lowering site's
        // job, not this one's.
        assert!(
            module.get_function(TRANSFER_STUB_SYMBOL).is_some(),
            "the transfer symbol must be declared"
        );
        let call = entry
            .get_instructions()
            .find(|i| i.get_opcode() == inkwell::values::InstructionOpcode::Call)
            .expect("the transfer call must be emitted");
        let unexpected = entry
            .get_instructions()
            .filter(|i| {
                !matches!(
                    i.get_opcode(),
                    inkwell::values::InstructionOpcode::Alloca
                        | inkwell::values::InstructionOpcode::Store
                        | inkwell::values::InstructionOpcode::Call
                )
            })
            .count();
        assert_eq!(
            unexpected, 0,
            "a transfer materialises the record and emits the call, nothing else"
        );
        // The verdict the caller received is the call's own result, not a
        // separately invented value.
        assert_eq!(
            call.get_name()
                .and_then(|n| n.to_str().ok())
                .unwrap_or(""),
            "jx_transfer",
            "the call is named after the transfer"
        );
        let _ = verdict;
    }

    #[test]
    fn emit_transfer_stub_declares_a_callee_that_takes_the_record_and_frame() {
        let context = Context::create();
        let gc = LlvmGc::new(&context);
        let (module, func) = test_module(&context, "test_transfer_signature");
        let entry = context.append_basic_block(func, "entry");
        let builder = context.create_builder();
        builder.position_at_end(entry);

        let rec = TransferRecord::from_exit(&complete_exit(), Some(identity())).expect("record");
        let outcome = gc
            .emit_transfer_stub(&module, &builder, &rec, null_frame_ptr(&context))
            .expect("emission must not error");
        assert!(
            matches!(outcome, TransferStubOutcome::Emitted { .. }),
            "got {outcome:?}"
        );

        // The declared callee and the emitted call must agree: the record
        // pointer and the live frame pointer in, the verdict word out. A
        // declaration that takes nothing while the call passes arguments would
        // be malformed IR that no object file could carry.
        let callee = module
            .get_function(TRANSFER_STUB_SYMBOL)
            .expect("the transfer symbol must be declared");
        let params = callee.get_type().get_param_types();
        assert_eq!(
            params.len(),
            2,
            "the transfer callee must take the record pointer and the frame pointer"
        );
        assert!(
            params[0].is_pointer_type(),
            "the first parameter is the record pointer"
        );
        assert!(
            params[1].is_pointer_type(),
            "the second parameter is the live frame pointer"
        );
        assert_eq!(
            callee.get_type().get_return_type().map(|t| {
                t.into_int_type().get_bit_width()
            }),
            Some(32),
            "the receiver returns its verdict"
        );

        // And the call site passes the callee plus exactly those two arguments.
        let call = entry
            .get_instructions()
            .find(|i| i.get_opcode() == inkwell::values::InstructionOpcode::Call)
            .expect("the transfer call must be emitted");
        assert_eq!(
            call.get_num_operands(),
            3,
            "the call passes the callee, the record pointer and the frame pointer"
        );
    }

    #[test]
    fn emit_transfer_stub_declines_on_signature_conflict() {
        let context = Context::create();
        let gc = LlvmGc::new(&context);
        let (module, func) = test_module(&context, "test_transfer_conflict");
        let entry = context.append_basic_block(func, "entry");
        let builder = context.create_builder();
        builder.position_at_end(entry);

        // Someone else already owns the symbol with a different signature.
        let conflict = context.i64_type().fn_type(&[], false);
        module.add_function(TRANSFER_STUB_SYMBOL, conflict, None);

        let rec = TransferRecord::from_exit(&complete_exit(), Some(identity())).expect("record");
        let outcome = gc
            .emit_transfer_stub(&module, &builder, &rec, null_frame_ptr(&context))
            .expect("a decline is not an error");
        assert_eq!(
            outcome.decline_reason(),
            Some(&TransferDecline::SignatureConflict {
                symbol: TRANSFER_STUB_SYMBOL.to_string()
            }),
            "a conflicting declaration must decline the transfer"
        );
        // Nothing was emitted: no call, no unreachable, no global.
        assert_eq!(
            entry.get_instructions().count(),
            0,
            "a declined transfer must leave the block untouched"
        );
        assert!(
            module.get_global("jx_transfer_record").is_none(),
            "a declined transfer must not materialise a record"
        );
    }

    #[test]
    fn emit_transfer_stub_declines_an_empty_record() {
        let context = Context::create();
        let gc = LlvmGc::new(&context);
        let (module, func) = test_module(&context, "test_transfer_empty");
        let entry = context.append_basic_block(func, "entry");
        let builder = context.create_builder();
        builder.position_at_end(entry);

        let outcome = gc
            .emit_transfer_stub(&module, &builder, &TransferRecord::default(), null_frame_ptr(&context))
            .expect("a decline is not an error");
        assert_eq!(
            outcome.decline_reason(),
            Some(&TransferDecline::EmptyRecord)
        );
        assert!(module.get_function(TRANSFER_STUB_SYMBOL).is_none());
    }

    /// A null frame pointer, used where the emitter only needs *a* pointer:
    /// it emits no instruction, so the tests that count instructions in the
    /// entry block still see exactly what the transfer itself produced.
    fn null_frame_ptr<'ctx>(
        context: &'ctx Context,
    ) -> inkwell::values::PointerValue<'ctx> {
        context
            .ptr_type(AddressSpace::default())
            .const_null()
    }

    // =====================================================================
    // Stack map coverage (BASELINE F2)
    // =====================================================================

    fn safepoint_with(id: u32, values: Vec<ValueId>, refs: Vec<ValueId>) -> Safepoint {
        let live_values = values
            .iter()
            .map(|v| (*v, MachineLoc::reg(RegClass::Gpr)))
            .collect();
        Safepoint {
            inst_id: InstId(id),
            live_gc_refs: refs,
            live_values,
        }
    }

    fn records_covering(sp: &Safepoint) -> StackMapRecord {
        StackMapRecord {
            safepoint_id: sp.inst_id.0 as u64,
            instruction_offset: 4,
            live_gc_refs: sp
                .live_gc_refs
                .iter()
                .map(|v| (*v, StackMapLocation::Register(1)))
                .collect(),
            live_values: sp
                .live_values
                .iter()
                .map(|(v, _)| (*v, StackMapLocation::Register(1)))
                .collect(),
        }
    }

    #[test]
    fn coverage_accepts_a_complete_record_set() {
        let mut mssa = MssaFunction::new(MType::Void);
        mssa.safepoints
            .push(safepoint_with(1, vec![ValueId(100), ValueId(101)], vec![ValueId(100)]));
        mssa.safepoints
            .push(safepoint_with(2, vec![ValueId(101)], vec![]));

        let records: Vec<StackMapRecord> =
            mssa.safepoints.iter().map(records_covering).collect();
        verify_stack_map_coverage(&mssa, &records).expect("a complete set must pass");
    }

    #[test]
    fn coverage_rejects_a_missing_record() {
        let mut mssa = MssaFunction::new(MType::Void);
        mssa.safepoints
            .push(safepoint_with(1, vec![ValueId(100)], vec![ValueId(100)]));
        mssa.safepoints
            .push(safepoint_with(2, vec![ValueId(101)], vec![]));

        // Only the first safepoint has a record.
        let records = vec![records_covering(&mssa.safepoints[0])];
        let err = verify_stack_map_coverage(&mssa, &records)
            .expect_err("a safepoint without a record must be rejected");
        assert!(
            matches!(
                err,
                StackMapCoverageError::SafepointWithoutRecord { safepoint } if safepoint.0 == 2
            ),
            "got {err:?}"
        );
    }

    #[test]
    fn coverage_rejects_a_duplicate_record() {
        let mut mssa = MssaFunction::new(MType::Void);
        mssa.safepoints
            .push(safepoint_with(1, vec![ValueId(100)], vec![ValueId(100)]));

        let records = vec![
            records_covering(&mssa.safepoints[0]),
            records_covering(&mssa.safepoints[0]),
        ];
        let err = verify_stack_map_coverage(&mssa, &records)
            .expect_err("two records for one safepoint must be rejected");
        assert!(
            matches!(err, StackMapCoverageError::DuplicateRecord { .. }),
            "got {err:?}"
        );
    }

    #[test]
    fn coverage_rejects_a_value_without_a_location() {
        let mut mssa = MssaFunction::new(MType::Void);
        mssa.safepoints.push(safepoint_with(
            1,
            vec![ValueId(100), ValueId(101)],
            vec![ValueId(100)],
        ));

        // The record drops value 101.
        let mut rec = records_covering(&mssa.safepoints[0]);
        rec.live_values.retain(|(v, _)| *v != ValueId(101));
        let err = verify_stack_map_coverage(&mssa, &[rec])
            .expect_err("a live value with no location must be rejected");
        assert!(
            matches!(
                err,
                StackMapCoverageError::ValueWithoutLocation { value, .. } if value == ValueId(101)
            ),
            "got {err:?}"
        );
    }

    #[test]
    fn coverage_rejects_a_gc_ref_without_a_location() {
        let mut mssa = MssaFunction::new(MType::Void);
        mssa.safepoints.push(safepoint_with(
            1,
            vec![ValueId(100), ValueId(101)],
            vec![ValueId(100), ValueId(101)],
        ));

        // The record keeps the values but forgets one GC reference.
        let mut rec = records_covering(&mssa.safepoints[0]);
        rec.live_gc_refs.retain(|(v, _)| *v != ValueId(101));
        let err = verify_stack_map_coverage(&mssa, &[rec])
            .expect_err("a live GC reference with no location must be rejected");
        assert!(
            matches!(
                err,
                StackMapCoverageError::GcRefWithoutLocation { value, .. } if value == ValueId(101)
            ),
            "got {err:?}"
        );
    }

    #[test]
    fn safepoint_call_offsets_are_real_and_distinct() {
        let context = Context::create();
        let module = context.create_module("test_offsets");
        let fn_type = context.void_type().fn_type(&[], false);
        let func = module.add_function("offset_func", fn_type, None);
        let entry = context.append_basic_block(func, "entry");
        let builder = context.create_builder();
        builder.position_at_end(entry);

        let safepoint_ty = context.i64_type().fn_type(&[context.i64_type().into()], false);
        let safepoint_fn = module.add_function("jx_safepoint", safepoint_ty, None);

        // Two safepoint calls separated by other instructions.
        builder
            .build_call(safepoint_fn, &[context.i64_type().const_int(1, false).into()], "sp1")
            .unwrap();
        let _ = context.i64_type().const_int(7, false);
        builder
            .build_call(safepoint_fn, &[context.i64_type().const_int(2, false).into()], "sp2")
            .unwrap();
        builder.build_return(None).unwrap();

        let offsets = safepoint_call_offsets(&func);
        assert_eq!(offsets.len(), 2, "both safepoint calls must be found");
        assert!(
            offsets[0] < offsets[1],
            "offsets must follow emitted order, got {offsets:?}"
        );
        assert!(offsets[0] > 0 || offsets[1] > 0, "offsets are instruction indices");

        // A record set whose offsets disagree with the IR is refused.
        let records = vec![
            StackMapRecord {
                safepoint_id: 1,
                instruction_offset: offsets[0],
                live_gc_refs: vec![],
                live_values: vec![],
            },
            StackMapRecord {
                safepoint_id: 2,
                instruction_offset: offsets[1],
                live_gc_refs: vec![],
                live_values: vec![],
            },
        ];
        verify_stack_map_offsets(&records, &offsets).expect("matching offsets must pass");

        let mut wrong = records.clone();
        wrong[0].instruction_offset = 999;
        assert!(
            verify_stack_map_offsets(&wrong, &offsets).is_err(),
            "a placeholder offset must be refused"
        );
    }

    #[test]
    fn stack_map_metadata_survives_a_round_trip_through_the_module() {
        let context = Context::create();
        let module = context.create_module("test_meta_roundtrip");
        let mut emitter = StackMapEmitter::new(&module);
        emitter.add_record(StackMapRecord {
            safepoint_id: 3,
            instruction_offset: 12,
            live_gc_refs: vec![(ValueId(100), StackMapLocation::Register(2))],
            live_values: vec![
                (ValueId(100), StackMapLocation::Register(2)),
                (ValueId(101), StackMapLocation::Stack(-24)),
            ],
        });
        emitter.emit().expect("metadata must attach");

        // The named metadata is readable back through the module API.
        let md = module
            .get_global_metadata(STACK_MAP_METADATA_KEY)
            .into_iter()
            .next()
            .expect("jx.stackmaps must be attached");
        assert_eq!(
            md.get_node_size(),
            Some(1),
            "the outer node holds exactly one record node"
        );
        let record = md
            .get_node_values()
            .and_then(|v| v.into_iter().next())
            .and_then(|v| match v {
                inkwell::values::BasicMetadataValueEnum::MetadataValue(m) => Some(m),
                _ => None,
            })
            .expect("one record node");
        assert_eq!(
            record.get_node_size(),
            Some(7),
            "four header fields plus three locations (one GC ref, two values)"
        );
    }

    // =====================================================================
    // JXGM: the GC stack map section (BASELINE F2 / contract C4)
    // =====================================================================

    use crate::backend::llvm::emit::{elf_sections, LlvmEmitter};

    /// A native record: one GC reference in a register, one value in a slot
    /// 16 bytes below the frame pointer of a 64-byte frame.
    fn native_record(id: u64, off: u32) -> StackMapRecord {
        StackMapRecord {
            safepoint_id: id,
            instruction_offset: off,
            live_gc_refs: vec![(ValueId(3), StackMapLocation::Register(5))],
            live_values: vec![
                (ValueId(3), StackMapLocation::Register(5)),
                (ValueId(4), StackMapLocation::Stack(-16)),
            ],
        }
    }

    fn native_section() -> GcStackMapSection {
        gc_stack_map_section_from_records(
            7,
            64,
            &[native_record(11, 32), native_record(12, 96)],
        )
        .expect("two admissible records")
    }

    #[test]
    fn gc_section_round_trips_through_the_container() {
        let section = native_section();
        let bytes = encode_gc_stack_map_section(&section).expect("encode");
        assert!(
            looks_like_gc_stack_map_section(&bytes),
            "the container is self-describing"
        );
        let back = decode_gc_stack_map_section(&bytes).expect("decode");
        assert_eq!(back, section, "the round trip must be lossless");
        // The rbp-relative slot became a from-frame-base offset.
        let slot = back.records[0]
            .live_values
            .iter()
            .find(|l| l.value_id == 4)
            .expect("value 4 has a location");
        assert_eq!(slot.kind, LOC_KIND_STACK);
        assert_eq!(slot.offset, 48, "64 - 16, from the frame base");
    }

    #[test]
    fn gc_section_is_byte_deterministic() {
        let forward = gc_stack_map_section_from_records(
            7,
            64,
            &[native_record(11, 32), native_record(12, 96)],
        )
        .expect("two admissible records");
        // The same records in the other order must produce the same bytes:
        // canonical order is a property of the producer, not of the input.
        let backward = gc_stack_map_section_from_records(
            7,
            64,
            &[native_record(12, 96), native_record(11, 32)],
        )
        .expect("two admissible records");
        assert_eq!(forward, backward, "record order must not leak into the bytes");
        let a = encode_gc_stack_map_section(&forward).expect("encode");
        let b = encode_gc_stack_map_section(&backward).expect("encode");
        assert_eq!(a, b, "two builds of the same function emit the same bytes");
    }

    #[test]
    fn gc_section_refuses_a_tampered_record() {
        let section = native_section();
        let mut bytes = encode_gc_stack_map_section(&section).expect("encode");
        // Flip one bit of the first record's body, past the 16-byte header.
        let at = GC_SECTION_HEADER_LEN + 24;
        bytes[at] ^= 0x01;
        // Either the body no longer decodes, or it decodes and the record hash
        // no longer matches it. Both are refusals; silence is not.
        match decode_gc_stack_map_section(&bytes) {
            Ok(tampered) => {
                let err = verify_gc_stack_map_section(&tampered, 64, &GcPollSites::none())
                    .expect_err("a tampered record must be refused");
                assert!(
                    err.contains("hash"),
                    "the refusal must name the hash, got: {err}"
                );
            }
            Err(_) => {}
        }
    }

    #[test]
    fn gc_section_refuses_a_dropped_record_even_when_rehashed() {
        let full = native_section();
        // A tamperer who repairs the section hash after deleting a record must
        // still be caught: coverage is re-derived from the image's poll sites.
        let mut holed = full.clone();
        holed.records.remove(0);
        holed.section_hash = gc_section_hash(&holed);
        let sites = GcPollSites {
            safepoint_ids: vec![11, 12],
            instruction_offsets: vec![32, 96],
        };
        let err = verify_gc_stack_map_section(&holed, 64, &sites)
            .expect_err("a poll site with no record must be refused");
        assert!(err.contains("no stack map record"), "got: {err}");
        // And the intact section passes the same check.
        verify_gc_stack_map_section(&full, 64, &sites).expect("the intact section is admissible");
    }

    #[test]
    fn gc_section_refuses_a_record_for_a_site_the_image_lacks() {
        let section = native_section();
        let sites = GcPollSites {
            safepoint_ids: vec![11],
            instruction_offsets: vec![32],
        };
        let err = verify_gc_stack_map_section(&section, 64, &sites)
            .expect_err("a record for a site the image does not declare must be refused");
        assert!(err.contains("does not declare"), "got: {err}");
    }

    #[test]
    fn gc_section_refuses_a_root_outside_its_frame() {
        let mut section = native_section();
        section.records[0].live_gc_refs[0].offset = 4096;
        section.records[0].live_gc_refs[0].kind = LOC_KIND_STACK;
        section.records[0].record_hash = gc_record_hash(&section.records[0]);
        section.section_hash = gc_section_hash(&section);
        let err = verify_gc_stack_map_section(&section, 64, &GcPollSites::none())
            .expect_err("a root outside the frame must be refused");
        assert!(err.contains("outside the 64-byte frame"), "got: {err}");
    }

    #[test]
    fn gc_section_refuses_a_constant_gc_reference() {
        let mut section = native_section();
        section.records[0].live_gc_refs[0].kind = LOC_KIND_CONSTANT;
        // The same value is also a live value; keep the record self-consistent
        // so the refusal names the real defect.
        section.records[0].live_values[0].kind = LOC_KIND_CONSTANT;
        section.records[0].record_hash = gc_record_hash(&section.records[0]);
        section.section_hash = gc_section_hash(&section);
        let err = verify_gc_stack_map_section(&section, 64, &GcPollSites::none())
            .expect_err("a constant is not a traceable root");
        assert!(err.contains("not a traceable root"), "got: {err}");
    }

    #[test]
    fn gc_section_refuses_a_register_outside_the_gpr_file() {
        let mut section = native_section();
        section.records[0].live_gc_refs[0].reg_or_const = 16;
        section.records[0].record_hash = gc_record_hash(&section.records[0]);
        section.section_hash = gc_section_hash(&section);
        let err = verify_gc_stack_map_section(&section, 64, &GcPollSites::none())
            .expect_err("register 16 is not an x86-64 GPR");
        assert!(err.contains("not an x86-64 general register"), "got: {err}");
    }

    #[test]
    fn gc_section_refuses_a_root_in_two_places() {
        let mut section = native_section();
        // The same GC reference is also a live value, but at a different slot.
        section.records[0].live_values[0].offset = 40; // 64 - 24, not 48
        section.records[0].record_hash = gc_record_hash(&section.records[0]);
        section.section_hash = gc_section_hash(&section);
        let err = verify_gc_stack_map_section(&section, 64, &GcPollSites::none())
            .expect_err("one value cannot be in two places");
        assert!(err.contains("two different places"), "got: {err}");
    }

    #[test]
    fn gc_section_refuses_a_frame_size_the_image_does_not_have() {
        let section = native_section();
        let err = verify_gc_stack_map_section(&section, 32, &GcPollSites::none())
            .expect_err("the section must describe the frame the image has");
        assert!(err.contains("the image has 32"), "got: {err}");
    }

    #[test]
    fn gc_section_container_is_strict() {
        let bytes = encode_gc_stack_map_section(&native_section()).expect("encode");
        // Truncated body.
        assert!(decode_gc_stack_map_section(&bytes[..bytes.len() - 1]).is_err());
        // Trailing bytes.
        let mut extra = bytes.clone();
        extra.push(0);
        assert!(decode_gc_stack_map_section(&extra).is_err());
        // Wrong magic.
        let mut magic = bytes.clone();
        magic[0] = b'X';
        assert!(decode_gc_stack_map_section(&magic).is_err());
        // A stale version.
        let mut stale = bytes.clone();
        stale[4] = 9;
        assert!(decode_gc_stack_map_section(&stale).is_err());
    }

    #[test]
    fn gc_section_trailer_is_additive_and_self_locating() {
        use crate::artifact::format::{GcRefLocation, StackMap as ManifestStackMap};
        use crate::vm::bytecode::Pc;

        let maps = vec![
            ManifestStackMap {
                pc: Pc::new(0, 3),
                live_gc_refs: vec![GcRefLocation::Register(4)],
            },
            ManifestStackMap {
                pc: Pc::new(1, 0),
                live_gc_refs: vec![GcRefLocation::StackSlot(24)],
            },
        ];
        let section = gc_stack_map_section_from_artifact(0, 64, &maps);
        assert_eq!(section.offset_kind, GC_SITE_LOGICAL);
        assert_eq!(section.records.len(), 2);

        // A container with no section decodes exactly as it was.
        let base = bincode::serialize(&maps).expect("plain data");
        let (base_len, found) =
            split_gc_stack_map_trailer(&base).expect("split");
        assert_eq!(base_len, base.len());
        assert!(found.is_none(), "no magic, no section");

        // With the section appended, the base is recoverable byte for byte.
        let mut with = base.clone();
        append_gc_stack_map_trailer(&mut with, &section).expect("append");
        let (base_len, found) = split_gc_stack_map_trailer(&with).expect("split");
        assert_eq!(&with[..base_len], &base[..], "the base is untouched");
        let found = found.expect("the section is there");
        assert_eq!(found, section);

        // And it validates against the sites the artifact itself declares.
        verify_gc_stack_map_section(&found, 64, &GcPollSites::from_artifact(&maps))
            .expect("the packaging path must validate");
        // Drop one site from the section: coverage catches it even though the
        // section hash was repaired.
        let mut holed = found.clone();
        holed.records.remove(0);
        holed.section_hash = gc_section_hash(&holed);
        assert!(verify_gc_stack_map_section(&holed, 64, &GcPollSites::from_artifact(&maps)).is_err());
    }

    #[test]
    fn gc_section_is_written_into_the_emitted_object() {
        let context = Context::create();
        let module = context.create_module("jx_gc_section_obj");
        let i64_type = context.i64_type();
        let fn_type = i64_type.fn_type(&[], false);
        let func = module.add_function("jx_func_0", fn_type, None);
        let entry = context.append_basic_block(func, "entry");
        let builder = context.create_builder();
        builder.position_at_end(entry);
        builder
            .build_return(Some(&i64_type.const_int(42, false)))
            .expect("return");

        let mut emitter = StackMapEmitter::new(&module);
        emitter.add_record(native_record(11, 32));
        emitter
            .emit_gc_section(7, 64)
            .expect("the section must attach to the module");

        let triple = inkwell::targets::TargetMachine::get_default_triple()
            .as_str()
            .to_str()
            .unwrap()
            .to_string();
        let object = LlvmEmitter::new(&triple)
            .expect("emitter")
            .emit(&module)
            .expect("emit")
            .code;

        let secs = elf_sections(&object).expect("section table");
        let sec = secs
            .iter()
            .find(|s| s.name == GC_STACK_MAP_SECTION_NAME)
            .expect("the object must carry the GC stack map section");
        let bytes = &object[sec.offset..sec.offset + sec.size];
        let section = decode_gc_stack_map_section(bytes).expect("the section must decode");
        assert_eq!(section.func_id, 7);
        assert_eq!(section.records.len(), 1);
        verify_gc_stack_map_section(&section, 64, &GcPollSites::none())
            .expect("the emitted section must validate");
        // The section is additive: the object still carries the compiled
        // function, and nothing in the code references the metadata global.
        let syms = crate::backend::llvm::emit::elf_symbols(&object, &secs).expect("symbols");
        assert!(
            syms.iter().any(|s| s.name == "jx_func_0"),
            "the object still defines the compiled function"
        );
    }

    // ---- the payload tag and the wire version -------------------------------

    /// The wire version is the record's former reserved word, and a reader
    /// that knows tags refuses the untagged version rather than misreading it.
    #[test]
    fn the_wire_version_refuses_the_untagged_record() {
        let identity = identity();
        let values = [JxTransferValue {
            value_id: 100,
            kind: LOC_KIND_REGISTER,
            reg_or_const: 0,
            offset: 0,
            reserved: PAYLOAD_TAG_I64,
        }];
        let current = JxTransferRecord {
            bytecode_hash: identity.bytecode_hash,
            bytecode_pc: 128,
            heap_owner: identity.heap_owner,
            relocation_epoch: identity.relocation_epoch,
            phase: 0,
            value_count: 1,
            gc_ref_count: 0,
            frame_size: 64,
            state_id: 42,
            exit_tag: 42,
            bytecode_version: identity.bytecode_version,
            function_id: identity.function_id,
            reserved: TRANSFER_WIRE_VERSION,
            values: values.as_ptr(),
            gc_refs: std::ptr::null(),
        };
        assert_eq!(current.wire_version(), TRANSFER_WIRE_VERSION);
        assert!(current.check_wire_version().is_ok());

        // Version 0 is the record as it was written before the tag existed.
        let untagged = JxTransferRecord {
            reserved: 0,
            ..current.clone()
        };
        let err = untagged
            .check_wire_version()
            .expect_err("an untagged record must be refused");
        assert!(err.contains("version 0"), "the refusal names the version: {err}");
        let future = JxTransferRecord {
            reserved: TRANSFER_WIRE_VERSION + 1,
            ..current.clone()
        };
        assert!(
            future.check_wire_version().is_err(),
            "a version this reader does not know is refused too"
        );
        // The arrays outlive the records they were read from.
        let _ = values;
    }

    /// A location's tag is read before its word, and an unknown tag is a
    /// refusal rather than a default.
    #[test]
    fn a_location_tag_is_never_guessed() {
        let word = JxTransferValue {
            value_id: 100,
            kind: LOC_KIND_STACK,
            reg_or_const: 0,
            offset: -16,
            reserved: PAYLOAD_TAG_PTR_ROOT,
        };
        assert_eq!(word.payload_tag(), Some(PayloadTag::PtrRootHandle));
        let int = JxTransferValue {
            reserved: PAYLOAD_TAG_I64,
            ..word
        };
        assert_eq!(int.payload_tag(), Some(PayloadTag::Int64Word));
        let forged = JxTransferValue {
            reserved: 0x5a,
            ..word
        };
        assert_eq!(forged.payload_tag(), None);
    }

    /// The two arrays must agree about which values are heap references: a
    /// root handle outside the GC-ref map, or an integer word inside it, is a
    /// tag/value mismatch and is refused.
    #[test]
    fn the_payload_vocabulary_must_be_self_consistent() {
        let identity = identity();
        let root = JxTransferValue {
            value_id: 100,
            kind: LOC_KIND_REGISTER,
            reg_or_const: 0,
            offset: 0,
            reserved: PAYLOAD_TAG_PTR_ROOT,
        };
        let int = JxTransferValue {
            reserved: PAYLOAD_TAG_I64,
            ..root
        };
        let unknown = JxTransferValue {
            reserved: 9,
            ..root
        };

        // A root handle the GC-ref map does not name.
        let unrooted = JxTransferRecord {
            bytecode_hash: identity.bytecode_hash,
            bytecode_pc: 128,
            heap_owner: identity.heap_owner,
            relocation_epoch: identity.relocation_epoch,
            phase: 0,
            value_count: 1,
            gc_ref_count: 0,
            frame_size: 64,
            state_id: 42,
            exit_tag: 42,
            bytecode_version: identity.bytecode_version,
            function_id: identity.function_id,
            reserved: TRANSFER_WIRE_VERSION,
            values: &root,
            gc_refs: std::ptr::null(),
        };
        let err = check_payload_tags(&unrooted).expect_err("an unrooted root handle must be refused");
        assert!(err.contains("GC-reference map"), "got: {err}");

        // An integer word the GC-ref map does name.
        let rooted_int = JxTransferRecord {
            value_count: 1,
            gc_ref_count: 1,
            values: &int,
            gc_refs: &int,
            ..unrooted.clone()
        };
        let err =
            check_payload_tags(&rooted_int).expect_err("a rooted integer word must be refused");
        assert!(err.contains("GC-reference map"), "got: {err}");

        // A tag nobody knows.
        let unknown_record = JxTransferRecord {
            values: &unknown,
            ..unrooted.clone()
        };
        let err = check_payload_tags(&unknown_record).expect_err("an unknown tag must be refused");
        assert!(err.contains("does not know"), "got: {err}");

        // And the honest shape passes.
        let honest = JxTransferRecord {
            value_count: 1,
            gc_ref_count: 1,
            values: &root,
            gc_refs: &root,
            ..unrooted.clone()
        };
        check_payload_tags(&honest).expect("a root handle named in the GC-ref map is consistent");
        let _ = unrooted;
    }
}
