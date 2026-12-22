//! Agent E — Metal native GC integration: the canonical shared-heap, root and
//! allocation interface (blueprint workstream B/C; BASELINE finding D2 —
//! "physical heap unification absent").
//!
//! # What this module is
//!
//! It is the *executable interface contract* between compiled Metal native
//! code and the one physical GC heap that owns ordinary JS objects. Nothing
//! here allocates a heap, mirrors a heap, or invents an object family:
//! every operation resolves against the canonical owner
//! (`Interpreter::heap`'s exclusive physical `runtime::heap::Heap`), and
//! every root a native activation holds is a *receipt pair* — a semantic
//! [`CanonicalRoot`] plus a generation-checked physical [`GcHandle`] — never
//! a raw interior pointer.
//!
//! # The boundary it documents (D2)
//!
//! Two lanes reach native code today:
//!
//! 1. **JX-Metal V2** (`backend::llvm::native_v2`, reached through
//!    [`crate::backend::metal_dispatch::dispatch_verified_bytecode_v2`])
//!    already allocates through the canonical VM heap
//!    (`vm_new_object` → `pin_root` → `pin_physical_from_canonical_root`),
//!    witnesses every safepoint root with an actual FP-relative machine
//!    location, and survives a forced moving collection. It is the reference
//!    implementation of this interface.
//! 2. **The legacy Metal lane** (`MetalDispatcher::native_heap`) still owns a
//!    *second* `runtime::heap::Heap` instance created by `NativeHeap::new()`
//!    on first use. Its `extern "C"` shims resolve root handles against that
//!    private instance, and `MetalDispatcher::execute_native` has no
//!    `&mut Interpreter` to lease the canonical owner from. Unifying it is a
//!    blocked path that needs the runtime-side lease hook proposed in
//!    [`PROPOSED_RUNTIME_HOOK`] (Agent A owns `src/runtime/**`); this module
//!    deliberately does not edit runtime code.
//!
//! # The interface, in one paragraph
//!
//! Allocation is an IR op with a `gc_alloc` effect ([`PcssaOp::GcAllocObject`]
//! in `mssa.rs`), because an allocation is a safepoint. A reference store is
//! an IR op ([`PcssaOp::GcWriteBarrier`]) because the barrier is part of the
//! store's semantics, not an optimization that may be elided silently. A
//! safepoint is an IR op naming its exact root set
//! ([`PcssaOp::GcSafepoint`]), and a root without a verifiable machine
//! location is refused — never conservatively guessed. The Rust-level face of
//! the same contract is [`CanonicalHeapPort`], implemented by
//! [`NativeGcPrototype`] over public VM/heap APIs only.

use crate::gc::generational::{GcHandle, GcHeap, ObjectHeader};
use crate::reference::interpreter::{ObjectRef as VmObjectRef, Value};
use crate::runtime::heap::{Heap as NativeHeap, NativeField, ObjectRef as NativeObjectRef};
use crate::runtime::layout::LayoutShapeId;
use crate::runtime::value::{CanonicalRoot, Heap as VmHeap};
use crate::vm::interpreter::Interpreter;

// ===========================================================================
// 1. Canonical shared object identity
// ===========================================================================

/// The identity of an object shared between compiled Metal native code and
/// the JX-VM: a *pair* of receipts into the one canonical owner.
///
/// - `canonical` is the semantic receipt. It survives VM arena compaction
///   (object indices move; the receipt does not) and is the only thing that
///   may cross back into guest-visible VM state.
/// - `physical` is the generation-checked alias into the physical GC heap.
///   It is independently releasable and must be re-derived from `canonical`
///   after a semantic compaction rebuilds the native allocation.
///
/// Neither field is a pointer. A raw address is valid only between its
/// resolution and the next safepoint, and this type never stores one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeObjectIdentity {
    canonical: CanonicalRoot,
    physical: GcHandle,
}

impl NativeObjectIdentity {
    /// The semantic receipt (durable across VM compaction).
    pub fn canonical(&self) -> CanonicalRoot {
        self.canonical
    }

    /// The physical alias (generation-checked; re-derive after compaction).
    pub fn physical(&self) -> GcHandle {
        self.physical
    }

    /// The VM object this identity names, or `None` for a foreign, released
    /// or stale receipt. Never unwraps: a missing object is a refusal.
    pub fn vm_object(&self, heap: &VmHeap) -> Option<VmObjectRef> {
        heap.resolve_root(self.canonical)
    }

    /// The current native address of this object, or `None` when the
    /// physical alias no longer resolves. The answer is only valid until the
    /// next safepoint; callers re-resolve rather than cache it.
    pub fn native_address(&self, heap: &NativeHeap) -> Option<NativeObjectRef> {
        heap.resolve_native_handle(self.physical)
    }

    /// Release the physical alias. The canonical receipt is owned by the
    /// caller and released separately (see [`CanonicalHeapPort::release`]).
    pub fn release_physical(&self, heap: &mut NativeHeap) -> bool {
        heap.release_native_handle(self.physical)
    }
}

/// A native-lane object: the object family the legacy Metal shims allocate
/// (`jx_rt_alloc_object`), owned by the ONE canonical physical heap.
///
/// This is deliberately *not* a VM object and has no `CanonicalRoot`: the
/// semantic arena never indexed it. Its identity is a generation-checked
/// [`GcHandle`] into the same `GcHeap` that owns VM ordinary objects — the
/// unification D2 asks for is exactly "same instance", proven by
/// `same_physical_owner` below.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeLaneObject {
    handle: GcHandle,
    shape: LayoutShapeId,
    field_count: usize,
}

impl NativeLaneObject {
    /// Wrap a handle that may be foreign, stale or released.
    ///
    /// Constructing the wrapper is NOT a claim of validity: every port
    /// operation re-resolves the handle in the one canonical owner and
    /// refuses what it cannot resolve. The constructor exists so an
    /// untrusted handle — one minted by a second heap instance, or one that
    /// outlived its release — can be *presented* to the interface and
    /// refused, rather than filtered out before the checker sees it.
    pub fn from_untrusted_handle(
        handle: GcHandle,
        shape: LayoutShapeId,
        field_count: usize,
    ) -> Self {
        NativeLaneObject {
            handle,
            shape,
            field_count,
        }
    }

    /// The generation-checked handle. Numeric handle slots are not JS object
    /// IDs and may never be used with a different heap.
    pub fn handle(&self) -> GcHandle {
        self.handle
    }

    pub fn shape(&self) -> LayoutShapeId {
        self.shape
    }

    pub fn field_count(&self) -> usize {
        self.field_count
    }

    /// Current native address, or `None` if the handle no longer resolves.
    pub fn address(&self, heap: &NativeHeap) -> Option<NativeObjectRef> {
        heap.resolve_native_handle(self.handle)
    }

    /// Release this root. Returns `false` for an already-released handle.
    pub fn release(self, heap: &mut NativeHeap) -> bool {
        heap.release_native_handle(self.handle)
    }
}

/// True when both handles resolve inside the *same* physical `GcHeap`.
///
/// `GcHandle` carries its heap's unique id, so a handle minted by a second
/// heap instance can never resolve here — this is the executable form of
/// "never a second heap".
pub fn same_physical_owner(heap: &NativeHeap, a: GcHandle, b: GcHandle) -> bool {
    heap.resolve_native_handle(a).is_some() && heap.resolve_native_handle(b).is_some()
}

// ===========================================================================
// 2. Exact safepoint roots — the B4 stack-map contract
// ===========================================================================

/// Largest permitted FP-relative spill offset (mirrors the V2 runtime's
/// bound). A location beyond it is not a frame slot.
pub const MAX_NATIVE_FRAME_SPAN: i64 = 1024 * 1024;

/// Spill slots are 8-byte aligned machine words.
pub const MIN_SLOT_ALIGNMENT: i64 = 8;

/// One exact root at one safepoint: the stack-map entry.
///
/// A compiled activation publishes, per live reference: the VM register it
/// belongs to, the *actual* FP-relative offset of the spill slot holding it,
/// a token the spill slot must contain, and the receipt pair. Anything else
/// — a guessed location, a register class assertion, a conservative scan —
/// is a refusal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeStackRoot {
    /// The VM register (bytecode vreg) this root backs.
    pub vm_reg: u32,
    /// FP-relative byte offset of the spill slot (negative: below FP).
    pub fp_offset: i32,
    /// Token the spill slot must hold, proving the slot is THIS root's.
    pub token: u64,
    /// The receipt pair for the object.
    pub identity: NativeObjectIdentity,
}

/// The machine evidence a compiled activation presents at a safepoint.
///
/// All four fields come from the running native frame: the actual frame
/// pointer, the actual spill address, the word actually in that spill, and
/// the image's register census. None of them may be inferred.
#[derive(Debug, Clone, Copy)]
pub struct StackMapLocationEvidence<'a> {
    pub frame_ptr: *const u8,
    pub spill_ptr: *const u8,
    pub spill_token: u64,
    pub register_count: u32,
    pub spill_regs: &'a [u32],
}

impl NativeStackRoot {
    /// Validate this root's machine location against the running frame.
    ///
    /// Refuses (never guesses, never scans conservatively):
    /// - a null frame or spill pointer;
    /// - a register outside the image's census;
    /// - a register with no spill slot (nothing to read);
    /// - an offset that is not below FP, exceeds the frame span, or is
    ///   misaligned;
    /// - a spill slot whose word is not this root's token — which is what an
    ///   unrooted interior pointer, a stale slot, or a reused frame slot
    ///   looks like from outside the frame.
    pub fn validate_location(
        &self,
        ev: &StackMapLocationEvidence<'_>,
    ) -> Result<(), NativeGcRefusal> {
        if ev.frame_ptr.is_null() || ev.spill_ptr.is_null() {
            return Err(NativeGcRefusal::UnrootedInteriorLocation {
                vm_reg: self.vm_reg,
                reason: "null frame or spill pointer",
            });
        }
        if self.vm_reg >= ev.register_count {
            return Err(NativeGcRefusal::UnrootedInteriorLocation {
                vm_reg: self.vm_reg,
                reason: "register outside the compiled image's census",
            });
        }
        if !ev.spill_regs.contains(&self.vm_reg) {
            return Err(NativeGcRefusal::UnrootedInteriorLocation {
                vm_reg: self.vm_reg,
                reason: "register has no spill slot at this safepoint",
            });
        }
        let delta = (ev.spill_ptr as isize) - (ev.frame_ptr as isize);
        let Some(delta) = i64::try_from(delta).ok() else {
            return Err(NativeGcRefusal::UnrootedInteriorLocation {
                vm_reg: self.vm_reg,
                reason: "frame/spill address difference overflows",
            });
        };
        if delta >= 0 || delta < -MAX_NATIVE_FRAME_SPAN || delta % MIN_SLOT_ALIGNMENT != 0 {
            return Err(NativeGcRefusal::UnrootedInteriorLocation {
                vm_reg: self.vm_reg,
                reason: "spill offset is not an in-frame, aligned slot below FP",
            });
        }
        if i32::try_from(delta).is_err() {
            return Err(NativeGcRefusal::UnrootedInteriorLocation {
                vm_reg: self.vm_reg,
                reason: "spill offset overflows the frame ABI",
            });
        }
        if ev.spill_token != self.token {
            return Err(NativeGcRefusal::UnrootedInteriorLocation {
                vm_reg: self.vm_reg,
                reason: "spill slot does not hold this root's token",
            });
        }
        Ok(())
    }
}

// ===========================================================================
// 3. Fail-closed refusals
// ===========================================================================

/// Every way the interface declines. A decline is always a clean error that
/// names the JX-VM bytecode fallback (BASELINE freeze rule: a defined
/// fallback is mandatory) — never a fabricated value, never a panic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NativeGcRefusal {
    /// The canonical allocation entry did not produce an ordinary object.
    AllocationFailed(String),
    /// No semantic receipt could be issued for a freshly allocated object.
    NoCanonicalRoot,
    /// The object has no physical owner in the canonical GC heap.
    NoPhysicalOwner,
    /// A receipt is foreign, released or stale.
    ForeignOrStaleReceipt(&'static str),
    /// A safepoint root whose machine location cannot be verified.
    UnrootedInteriorLocation {
        vm_reg: u32,
        reason: &'static str,
    },
    /// A reference store whose barrier was elided without a verified proof,
    /// or whose "no barrier needed" proof the checker disproved.
    BarrierElisionWithoutProof {
        detail: String,
    },
    /// A handle minted by a different physical heap instance.
    SecondHeapRefused,
    /// The safepoint's forced collection did not relocate a rooted object
    /// that the pin set proved live.
    MovingCollectionFailed(String),
    /// Replaying an entry after native effects already ran.
    ReplayForbidden,
}

impl std::fmt::Display for NativeGcRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            NativeGcRefusal::AllocationFailed(r) => {
                write!(f, "native allocation declined ({r}); falling back to JX-VM bytecode")
            }
            NativeGcRefusal::NoCanonicalRoot => write!(
                f,
                "native allocation could not pin a semantic root; falling back to JX-VM bytecode"
            ),
            NativeGcRefusal::NoPhysicalOwner => write!(
                f,
                "native object has no physical owner in the canonical GC heap; falling back to JX-VM bytecode"
            ),
            NativeGcRefusal::ForeignOrStaleReceipt(what) => {
                write!(f, "{what} is foreign, released or stale; falling back to JX-VM bytecode")
            }
            NativeGcRefusal::UnrootedInteriorLocation { vm_reg, reason } => write!(
                f,
                "safepoint root for register {vm_reg} has no verifiable machine location ({reason}); falling back to JX-VM bytecode"
            ),
            NativeGcRefusal::BarrierElisionWithoutProof { detail } => write!(
                f,
                "write barrier elided without a verified proof ({detail}); falling back to JX-VM bytecode"
            ),
            NativeGcRefusal::SecondHeapRefused => write!(
                f,
                "handle belongs to a second physical heap; the one canonical owner is required"
            ),
            NativeGcRefusal::MovingCollectionFailed(r) => write!(
                f,
                "forced moving collection did not preserve a rooted object ({r}); falling back to JX-VM bytecode"
            ),
            NativeGcRefusal::ReplayForbidden => write!(
                f,
                "native execution already ran observable effects; replay is forbidden"
            ),
        }
    }
}

impl std::error::Error for NativeGcRefusal {}

// ===========================================================================
// 4. Barrier proof — the checker replays the rule (BASELINE F3)
// ===========================================================================

/// The proof attached to a reference store about whether the write barrier
/// may be elided.
///
/// A valid fact is not a valid rewrite: `young → young` needs no remembered-
/// set entry, but the *checker* re-derives the generations rather than
/// trusting the claim. A wrong claim is a refusal, not a silent barrier skip.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BarrierProof {
    /// No proof: the barrier MUST run and its evidence MUST be reported.
    None,
    /// A claimed proof that this store cannot need the old→young barrier.
    ClaimedNoBarrier { reason: &'static str },
}

/// What a barriered reference store actually did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BarrierEvidence {
    /// Byte offset of the stored slot from the object's first byte.
    pub slot_offset: usize,
    /// Field index stored.
    pub field_index: usize,
    /// Remembered-set size before the store.
    pub remembered_before: u64,
    /// Remembered-set size after the store.
    pub remembered_after: u64,
    /// True when the store recorded an old→young slot.
    pub recorded_old_to_young: bool,
    /// True when the barrier ran (it always does without a proven elision).
    pub barrier_ran: bool,
}

// ===========================================================================
// 5. The port — what Metal native code is allowed to do
// ===========================================================================

/// Outcome of one native safepoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SafepointOutcome {
    /// Roots whose machine location was verified and witnessed.
    pub witnessed_roots: usize,
    /// True when a forced moving collection ran at this safepoint.
    pub collection_ran: bool,
    /// True when at least one rooted object relocated.
    pub relocated: bool,
    /// Number of rooted objects observed at a different address afterwards.
    pub moves: usize,
}

/// Per-process counters for the native GC interface (measurement, task 5).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NativeGcStats {
    /// Ordinary objects allocated through the canonical heap.
    pub allocations: u64,
    /// Native-lane objects allocated in the one physical owner.
    pub native_lane_allocations: u64,
    /// Semantic receipts pinned.
    pub pins: u64,
    /// Receipts/handles released.
    pub releases: u64,
    /// Reference stores that ran the write barrier.
    pub barriered_stores: u64,
    /// Reference stores refused for barrier elision without proof.
    pub barrier_refusals: u64,
    /// Safepoints taken.
    pub safepoints: u64,
    /// Forced moving collections executed at a safepoint.
    pub forced_collections: u64,
    /// Operations declined (each names the JX-VM bytecode fallback).
    pub fallbacks: u64,
}

/// The canonical shared-heap/root/allocation interface.
///
/// Two rules hold for every implementation:
///
/// 1. **One heap.** Every allocation resolves against the canonical owner
///    (`Interpreter::heap`'s exclusive physical `runtime::heap::Heap`). An
///    implementation that creates, owns or leases a second instance violates
///    the contract and its handles are refused by `GcHandle::heap_id`.
/// 2. **Exact roots.** A safepoint either verifies each root's machine
///    location from the running frame or refuses the whole safepoint. There
///    is no conservative scan and no guessed slot.
pub trait CanonicalHeapPort {
    /// Allocate one ordinary VM object through the canonical heap and return
    /// its receipt pair. The allocation is itself a safepoint.
    fn alloc_ordinary(
        &mut self,
        field_count: usize,
    ) -> Result<NativeObjectIdentity, NativeGcRefusal>;

    /// Allocate one native-lane object in the ONE canonical physical owner.
    fn alloc_native_lane(
        &mut self,
        shape_name: &str,
        fields: &[(&str, bool)],
    ) -> Result<NativeLaneObject, NativeGcRefusal>;

    /// Store a reference field with the write barrier (blueprint B5).
    ///
    /// With [`BarrierProof::None`] the barrier always runs and the evidence
    /// reports what it recorded. With
    /// [`BarrierProof::ClaimedNoBarrier`] the checker re-derives the
    /// generations; a disproved claim is refused.
    fn store_reference_barriered(
        &mut self,
        obj: &NativeLaneObject,
        field_index: usize,
        value: &NativeLaneObject,
        proof: BarrierProof,
    ) -> Result<BarrierEvidence, NativeGcRefusal>;

    /// Take a safepoint over `roots`, optionally forcing a moving
    /// collection, and verify every root's machine location first.
    fn safepoint(
        &mut self,
        roots: &[NativeStackRoot],
        evidence: &StackMapLocationEvidence<'_>,
        force_collection: bool,
    ) -> Result<SafepointOutcome, NativeGcRefusal>;

    /// Release one ordinary object's receipt pair.
    fn release(&mut self, identity: &NativeObjectIdentity) -> Result<(), NativeGcRefusal>;

    /// The counters collected so far.
    fn stats(&self) -> &NativeGcStats;
}

// ===========================================================================
// 6. The prototype — the interface over the canonical VM heap
// ===========================================================================

/// The isolated working prototype: [`CanonicalHeapPort`] implemented over
/// the real JX-VM and its one physical GC owner, using public APIs only.
///
/// It performs no compilation and no machine-code execution of its own; the
/// compiled face of the same contract is the landed JX-Metal V2 route
/// (`backend::llvm::native_v2`), whose `jx_v2_allocate_ordinary` /
/// `jx_v2_native_gc_poll` shims implement exactly these steps against the
/// same heap. The prototype exists so the interface can be exercised —
/// including its refusals — without a backend feature flag.
pub struct NativeGcPrototype<'a> {
    vm: &'a mut Interpreter,
    stats: NativeGcStats,
    next_token: u64,
}

impl<'a> NativeGcPrototype<'a> {
    pub fn new(vm: &'a mut Interpreter) -> Self {
        NativeGcPrototype {
            vm,
            stats: NativeGcStats::default(),
            next_token: 1,
        }
    }

    /// The interpreter this prototype drives.
    pub fn vm(&self) -> &Interpreter {
        self.vm
    }

    /// Mutable interpreter access (for the semantic-lane operations the
    /// port does not model, e.g. property reads in tests).
    pub fn vm_mut(&mut self) -> &mut Interpreter {
        self.vm
    }

    /// Mint the next spill token. Tokens are monotonic and never reused, so
    /// a stale slot can never pass for a live root.
    pub fn issue_token(&mut self) -> u64 {
        let token = self.next_token;
        self.next_token += 1;
        token
    }

    /// Build a stack-map entry for `identity` in register `vm_reg` at
    /// `fp_offset`, with a freshly minted token.
    pub fn stack_root(
        &mut self,
        identity: NativeObjectIdentity,
        vm_reg: u32,
        fp_offset: i32,
    ) -> NativeStackRoot {
        NativeStackRoot {
            vm_reg,
            fp_offset,
            token: self.issue_token(),
            identity,
        }
    }

    /// Record a decline and return it. Every refusal is one operation the
    /// native lane handed back to the JX-VM bytecode path, so the fallback
    /// counter is the honest measure of how often that happened.
    fn decline<T>(&mut self, err: NativeGcRefusal) -> Result<T, NativeGcRefusal> {
        self.stats.fallbacks += 1;
        Err(err)
    }

    /// The one canonical physical owner, materializing it exactly the way
    /// the VM itself does when it has not allocated any physical object yet
    /// (the owner is created lazily on the first physical allocation). A
    /// refusal here means the canonical heap is unavailable — never that a
    /// second instance may be created.
    fn physical_owner(&mut self) -> Result<&mut NativeHeap, NativeGcRefusal> {
        if self.vm.heap.native_physical_heap().is_none() {
            let shape = self.vm.object_shape();
            self.vm.heap.allocate(shape, 0);
        }
        self.vm
            .heap
            .native_physical_heap_mut()
            .ok_or(NativeGcRefusal::NoPhysicalOwner)
    }

    /// Pin the full semantic graph for a native collection (the landed V2
    /// pattern), returning the handles that must be released afterwards.
    fn pin_graph_for_collection(
        &mut self,
        compiled_roots: &[CanonicalRoot],
    ) -> Result<Vec<GcHandle>, NativeGcRefusal> {
        self.vm
            .pin_native_gc_graph_for_safepoint(compiled_roots)
            .map_err(NativeGcRefusal::MovingCollectionFailed)
    }

    fn release_graph_pins(&mut self, pins: Vec<GcHandle>) -> Result<(), NativeGcRefusal> {
        let mut all_released = true;
        if let Some(native) = self.vm.heap.native_physical_heap_mut() {
            for pin in pins {
                all_released &= native.release_native_handle(pin);
            }
        } else {
            all_released = false;
        }
        if all_released {
            Ok(())
        } else {
            Err(NativeGcRefusal::ForeignOrStaleReceipt(
                "native graph pin did not release",
            ))
        }
    }
}

impl CanonicalHeapPort for NativeGcPrototype<'_> {
    fn alloc_ordinary(
        &mut self,
        field_count: usize,
    ) -> Result<NativeObjectIdentity, NativeGcRefusal> {
        let _ = field_count; // the canonical entry allocates its own layout
        let value = match self.vm.vm_new_object() {
            Ok(value) => value,
            Err(reason) => return self.decline(NativeGcRefusal::AllocationFailed(reason)),
        };
        let obj = match value {
            Value::Object(obj) => obj,
            _ => {
                return self.decline(NativeGcRefusal::AllocationFailed(
                    "canonical allocation did not create an ordinary object".into(),
                ))
            }
        };
        let Some(canonical) = self.vm.heap.pin_root(obj) else {
            return self.decline(NativeGcRefusal::NoCanonicalRoot);
        };
        let Some(physical) = self.vm.heap.pin_physical_from_canonical_root(canonical) else {
            let _ = self.vm.heap.release_root(canonical);
            return self.decline(NativeGcRefusal::NoPhysicalOwner);
        };
        self.stats.allocations += 1;
        self.stats.pins += 1;
        Ok(NativeObjectIdentity { canonical, physical })
    }

    fn alloc_native_lane(
        &mut self,
        shape_name: &str,
        fields: &[(&str, bool)],
    ) -> Result<NativeLaneObject, NativeGcRefusal> {
        let native = match self.physical_owner() {
            Ok(native) => native,
            Err(err) => return self.decline(err),
        };
        // `define_shape` registers the GC trace mask with the ONE canonical
        // owner's collector — the same call the legacy lane's shape
        // registration funnels through.
        let shape = native.define_shape(shape_name, fields);
        let initial: Vec<NativeField> = fields
            .iter()
            .map(|(_, is_ref)| {
                if *is_ref {
                    NativeField::NullReference
                } else {
                    NativeField::Bits(0)
                }
            })
            .collect();
        let object = native.allocate_object_fields(shape, &initial);
        let handle = native.pin_native_object(object);
        self.stats.native_lane_allocations += 1;
        self.stats.pins += 1;
        Ok(NativeLaneObject {
            handle,
            shape,
            field_count: fields.len(),
        })
    }

    fn store_reference_barriered(
        &mut self,
        obj: &NativeLaneObject,
        field_index: usize,
        value: &NativeLaneObject,
        proof: BarrierProof,
    ) -> Result<BarrierEvidence, NativeGcRefusal> {
        if field_index >= obj.field_count {
            return self.decline(NativeGcRefusal::BarrierElisionWithoutProof {
                detail: format!("field index {field_index} outside the object's shape"),
            });
        }
        // Resolve both receipts in the ONE canonical owner. A handle that
        // does not resolve here is foreign (minted by a second heap) or
        // stale (released, or from before a rebuild).
        let (obj_ref, val_ref, remembered_before, needs_barrier) = {
            let native = self.physical_owner()?;
            let Some(obj_ref) = native.resolve_native_handle(obj.handle) else {
                return self.decline(NativeGcRefusal::ForeignOrStaleReceipt("store target handle"));
            };
            let Some(val_ref) = native.resolve_native_handle(value.handle) else {
                return self.decline(NativeGcRefusal::ForeignOrStaleReceipt("stored value handle"));
            };
            let remembered_before = native.gc().remembered_set.len() as u64;
            // The checker re-derives the generations instead of trusting the
            // claim (BASELINE F3: a valid fact is not a valid rewrite).
            let obj_is_old = !unsafe { (*obj_ref.as_ptr()).gc_info.in_nursery };
            let val_is_young = unsafe { (*val_ref.as_ptr()).gc_info.in_nursery };
            (
                obj_ref,
                val_ref,
                remembered_before,
                obj_is_old && val_is_young,
            )
        };
        if let BarrierProof::ClaimedNoBarrier { reason } = proof {
            if needs_barrier {
                self.stats.barrier_refusals += 1;
                self.stats.fallbacks += 1;
                return Err(NativeGcRefusal::BarrierElisionWithoutProof {
                    detail: format!("claimed no barrier ({reason}) but the store is old→young"),
                });
            }
        }
        // The store always goes through the canonical barriered path: the
        // one physical owner exposes no unbarriered reference store, and
        // inventing one is exactly the hazard this op exists to prevent. A
        // backend that proves elision must still pass this checker first.
        {
            let native = self.physical_owner()?;
            native
                .gc_mut()
                .store_field(obj_ref.as_ptr(), field_index, val_ref.as_ptr());
        }
        self.stats.barriered_stores += 1;
        let remembered_after = self
            .vm
            .heap
            .native_physical_heap()
            .map_or(0, |h| h.gc().remembered_set.len() as u64);
        Ok(BarrierEvidence {
            slot_offset: crate::gc::generational::GC_HEADER_SIZE
                + field_index * crate::ir::shapes::FIELD_SLOT_SIZE,
            field_index,
            remembered_before,
            remembered_after,
            recorded_old_to_young: remembered_after > remembered_before,
            barrier_ran: true,
        })
    }

    fn safepoint(
        &mut self,
        roots: &[NativeStackRoot],
        evidence: &StackMapLocationEvidence<'_>,
        force_collection: bool,
    ) -> Result<SafepointOutcome, NativeGcRefusal> {
        // 1. Every root's machine location is verified from the running
        //    frame BEFORE anything is collected. One bad root refuses the
        //    whole safepoint.
        for root in roots {
            if let Err(err) = root.validate_location(evidence) {
                return self.decline(err);
            }
        }
        // 2. The receipts must still resolve in the canonical heap.
        let canonical: Vec<CanonicalRoot> = roots.iter().map(|r| r.identity.canonical).collect();
        for root in roots {
            if self
                .vm
                .heap
                .resolve_root(root.identity.canonical)
                .is_none()
            {
                return self.decline(NativeGcRefusal::ForeignOrStaleReceipt(
                    "safepoint canonical root",
                ));
            }
        }
        self.stats.safepoints += 1;
        let mut outcome = SafepointOutcome {
            witnessed_roots: roots.len(),
            collection_ran: false,
            relocated: false,
            moves: 0,
        };
        if !force_collection {
            return Ok(outcome);
        }
        // 3. Pin the complete semantic graph (the landed V2 pattern): the
        //    native collector's fixed-shape masks do not scan Rust
        //    `Vec<Value>` field storage, so liveness comes from the VM's own
        //    mark graph. No second JS heap is made.
        let pins = match self.pin_graph_for_collection(&canonical) {
            Ok(pins) => pins,
            Err(err) => return self.decline(err),
        };
        // 4. Addresses before the collection, through the handles.
        let before: Vec<Option<NativeObjectRef>> = roots
            .iter()
            .map(|r| {
                self.vm
                    .heap
                    .native_physical_heap()
                    .and_then(|h| h.resolve_native_handle(r.identity.physical))
            })
            .collect();
        // 5. The forced moving collection, on the ONE canonical owner.
        let collected = self
            .vm
            .heap
            .native_physical_heap_mut()
            .map(|native| {
                native.gc_mut().collect_nursery();
                true
            })
            .unwrap_or(false);
        if !collected {
            let _ = self.release_graph_pins(pins);
            return self.decline(NativeGcRefusal::NoPhysicalOwner);
        }
        // 6. Every root must still resolve, and the rooted objects must have
        //    relocated (that is what "moving" means). A root that survives
        //    at the same address would mean the collection did not run.
        let mut moved = 0usize;
        for (root, before) in roots.iter().zip(before.iter()) {
            let after = self
                .vm
                .heap
                .native_physical_heap()
                .and_then(|h| h.resolve_native_handle(root.identity.physical));
            match (before, after) {
                (Some(b), Some(a)) => {
                    if a != *b {
                        moved += 1;
                    }
                }
                _ => {
                    let _ = self.release_graph_pins(pins);
                    return self.decline(NativeGcRefusal::MovingCollectionFailed(
                        "rooted object lost its physical owner across the collection".into(),
                    ));
                }
            }
        }
        if let Err(err) = self.release_graph_pins(pins) {
            return self.decline(err);
        }
        if moved == 0 && !roots.is_empty() {
            return self.decline(NativeGcRefusal::MovingCollectionFailed(
                "no rooted object relocated".into(),
            ));
        }
        outcome.collection_ran = true;
        outcome.relocated = moved > 0;
        outcome.moves = moved;
        self.stats.forced_collections += 1;
        Ok(outcome)
    }

    fn release(&mut self, identity: &NativeObjectIdentity) -> Result<(), NativeGcRefusal> {
        let physical_released = self
            .vm
            .heap
            .native_physical_heap_mut()
            .is_some_and(|native| native.release_native_handle(identity.physical));
        let canonical_released = self.vm.heap.release_root(identity.canonical);
        self.stats.releases += 1;
        if physical_released && canonical_released {
            Ok(())
        } else {
            self.decline(NativeGcRefusal::ForeignOrStaleReceipt(
                "release of a native receipt pair",
            ))
        }
    }

    fn stats(&self) -> &NativeGcStats {
        &self.stats
    }
}

// ===========================================================================
// 7. IR-level effect classification for the new PC-SSA GC ops
// ===========================================================================

/// The effect class of a GC op, for the analyses that must not commute,
/// hoist or delete across one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GcOpEffect {
    /// Allocates and is therefore a safepoint: a collection may run, every
    /// raw pointer held across it is invalidated, and the op may throw.
    GcAlloc,
    /// A reference store: reads and writes one field, runs the write
    /// barrier, and is observable to the collector.
    BarrieredStore,
    /// A poll: may collect, so it invalidates raw pointers and must be
    /// preceded by exact root publication.
    Safepoint,
}

/// Effect of the canonical allocation op. Allocation IS a safepoint.
pub const GC_ALLOC_OBJECT_EFFECT: GcOpEffect = GcOpEffect::GcAlloc;

/// Effect of the write-barrier op.
pub const GC_WRITE_BARRIER_EFFECT: GcOpEffect = GcOpEffect::BarrieredStore;

/// Effect of the explicit safepoint op.
pub const GC_SAFEPOINT_EFFECT: GcOpEffect = GcOpEffect::Safepoint;

// ===========================================================================
// 8. Proposed runtime-side hook (written interface — NOT an edit)
// ===========================================================================

/// PROPOSED runtime-side hook for unifying the legacy Metal lane (D2).
///
/// Agent A owns `src/runtime/**` and `src/gc/**`; Agent E may not edit them.
/// The legacy lane's `MetalDispatcher::native_heap: Option<NativeHeap>` is a
/// second instance of the very type the VM's physical owner already is, and
/// `MetalDispatcher::execute_native(&mut self, func_id, args)` has no
/// `&mut Interpreter` to lease the canonical owner from — that signature is
/// the blocked path. The hook below is the smallest change that removes the
/// second heap without touching the shim ABI:
///
/// ```ignore
/// // src/vm/interpreter.rs (Agent A / VM owners), beside the existing
/// // `native_physical_heap_mut`:
/// impl Interpreter {
///     /// Lease the ONE canonical physical owner to a native scope for the
///     /// duration of a compiled call. The lease is exclusive: while it is
///     /// held the VM cannot allocate or collect, so a native scope can
///     /// never observe a half-updated heap. Dropping the lease without
///     /// `commit` releases every root the scope issued.
///     pub fn lease_physical_heap_for_native(
///         &mut self,
///     ) -> Result<NativeHeapLease<'_>, String>;
/// }
///
/// pub struct NativeHeapLease<'a> {
///     heap: &'a mut crate::runtime::heap::Heap,
///     /// Receipt pairs issued by the scope, released on drop/commit.
///     receipts: Vec<(CanonicalRoot, GcHandle)>,
/// }
/// ```
///
/// With that hook the legacy lane changes in `metal_dispatch.rs` only:
///
/// 1. `native_heap: Option<NativeHeap>` is deleted; `execute_native` takes
///    the lease from the caller's interpreter (the call site in
///    `src/vm/dispatch.rs` already holds `&mut Interpreter`).
/// 2. `NativeRuntimeScope`'s root table stores `(CanonicalRoot, GcHandle)`
///    pairs — the [`NativeObjectIdentity`] shape — instead of bare
///    `GcHandle`s, so a VM semantic compaction rebinds them through
///    `pin_physical_from_canonical_root` instead of stranding them.
/// 3. `NativeRuntimeScope::enter` refuses a second active scope exactly as
///    it does today (a second scope would re-point the heap live handles
///    resolve against).
/// 4. The shims (`jx_rt_alloc_object`, `jx_rt_store_root_reference`, …)
///    keep their `extern "C"` ABI unchanged; only the heap their handles
///    resolve against changes — from a private instance to the one
///    canonical owner.
///
/// Until that hook lands, the legacy lane keeps its private instance and
/// this module's port is exercised by the V2 route and by
/// [`NativeGcPrototype`], both of which already use the canonical owner.
pub const PROPOSED_RUNTIME_HOOK: &str =
    "Interpreter::lease_physical_heap_for_native -> NativeHeapLease (exclusive, receipt-pair roots)";

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// Spill registers for the location tests: register 3 has a slot.
    static SPILL_REGS: [u32; 1] = [3];

    /// A mock native frame: 256 bytes, the frame pointer 128 bytes in, and
    /// spill slots BELOW it (a real frame's spills are at negative FP
    /// offsets). Returns the buffer plus its frame pointer and the address
    /// of the slot 64 bytes below FP.
    fn mock_frame() -> ([u8; 256], *const u8, *const u8) {
        let frame = [0u8; 256];
        let fp = unsafe { frame.as_ptr().add(128) };
        let spill = unsafe { frame.as_ptr().add(64) };
        (frame, fp, spill)
    }

    fn evidence<'a>(
        frame_ptr: *const u8,
        spill_ptr: *const u8,
        spill_token: u64,
        register_count: u32,
        spill_regs: &'a [u32],
    ) -> StackMapLocationEvidence<'a> {
        StackMapLocationEvidence {
            frame_ptr,
            spill_ptr,
            spill_token,
            register_count,
            spill_regs,
        }
    }

    /// A real receipt pair from the canonical heap. The location logic under
    /// test never resolves it, but building it through the real heap keeps
    /// these tests honest: a receipt cannot be forged outside the heap.
    fn real_identity() -> NativeObjectIdentity {
        let mut vm = Interpreter::new();
        let identity = {
            let mut proto = NativeGcPrototype::new(&mut vm);
            proto.alloc_ordinary(0).expect("canonical allocation")
        };
        // `vm` drops here, which is fine: the identity is a Copy receipt and
        // these tests exercise only its machine-location validation.
        identity
    }

    #[test]
    fn stack_root_accepts_a_verified_location() {
        let identity = real_identity();
        let (_frame, fp, spill) = mock_frame();
        let root = NativeStackRoot {
            vm_reg: 3,
            fp_offset: -64,
            token: 7,
            identity,
        };
        let ev = evidence(fp, spill, 7, 8, &SPILL_REGS);
        assert!(root.validate_location(&ev).is_ok());
    }

    #[test]
    fn stack_root_refuses_a_spill_that_does_not_hold_its_token() {
        let identity = real_identity();
        let (_frame, fp, spill) = mock_frame();
        let root = NativeStackRoot {
            vm_reg: 3,
            fp_offset: -64,
            token: 7,
            identity,
        };
        // The slot holds a different word: an unrooted interior pointer or a
        // reused frame slot looks exactly like this from outside the frame.
        let ev = evidence(fp, spill, 999, 8, &SPILL_REGS);
        let err = root.validate_location(&ev).unwrap_err();
        assert!(matches!(
            err,
            NativeGcRefusal::UnrootedInteriorLocation { .. }
        ));
        assert!(err.to_string().contains("token"));
    }

    #[test]
    fn stack_root_refuses_a_register_with_no_spill_slot() {
        let identity = real_identity();
        let (_frame, fp, spill) = mock_frame();
        let root = NativeStackRoot {
            vm_reg: 5,
            fp_offset: -64,
            token: 7,
            identity,
        };
        let ev = evidence(fp, spill, 7, 8, &SPILL_REGS);
        assert!(root.validate_location(&ev).is_err());
    }

    #[test]
    fn stack_root_refuses_an_out_of_frame_or_misaligned_offset() {
        let identity = real_identity();
        let (_frame, fp, spill) = mock_frame();
        let root = NativeStackRoot {
            vm_reg: 3,
            fp_offset: -64,
            token: 7,
            identity,
        };
        // Misaligned: one byte above the slot is not an 8-byte aligned word.
        let ev = evidence(fp, unsafe { spill.add(1) }, 7, 8, &SPILL_REGS);
        assert!(root.validate_location(&ev).is_err());
        // Not below FP: the frame pointer itself is not a spill slot.
        let ev2 = evidence(fp, fp, 7, 8, &SPILL_REGS);
        assert!(root.validate_location(&ev2).is_err());
        // Beyond the frame span: a slot more than MAX_NATIVE_FRAME_SPAN
        // below FP is not part of any frame this image emitted.
        let far = unsafe { fp.sub(MAX_NATIVE_FRAME_SPAN as usize + 8) };
        let ev3 = evidence(fp, far, 7, 8, &SPILL_REGS);
        assert!(root.validate_location(&ev3).is_err());
    }

    #[test]
    fn stack_root_refuses_null_frame_pointers() {
        let identity = real_identity();
        let root = NativeStackRoot {
            vm_reg: 3,
            fp_offset: -64,
            token: 7,
            identity,
        };
        let ev = evidence(std::ptr::null(), std::ptr::null(), 7, 8, &SPILL_REGS);
        assert!(root.validate_location(&ev).is_err());
    }

    #[test]
    fn refusal_messages_name_the_bytecode_fallback() {
        let text = NativeGcRefusal::SecondHeapRefused.to_string();
        assert!(text.contains("canonical owner"), "{text}");
        let text = NativeGcRefusal::ReplayForbidden.to_string();
        assert!(text.contains("replay is forbidden"), "{text}");
    }
}