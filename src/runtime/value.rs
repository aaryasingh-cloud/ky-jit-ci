//! Canonical semantic values and current indexed object arena.
//! Extracted from the reference interpreter without a representation change.
//! Ordinary shapes now use the existing physical generational GC allocation
//! owner, with the VM ObjectRef remaining a semantic *handle-table index*.
//! Other object families remain in explicitly legacy storage until their
//! semantic layout/trace contracts are integrated. Do not cast ObjectRef into
//! a native pointer, or CanonicalRoot into GcHandle.
use crate::ir::types::{Type, ElemKind};
use crate::runtime::shared_string::{SharedString, SharedUtf16};
use std::collections::HashMap;
use std::hash::BuildHasher;
use std::sync::atomic::{AtomicU64, Ordering};

// Isolate-local semantic payload owner ID. Not a second heap or GC.
static NEXT_SEMANTIC_HEAP_ID: AtomicU64 = AtomicU64::new(1);

/// JS runtime value. Mirrors the type lattice at the value level.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum Value {
    Undefined,
    Null,
    Bool(bool),
    Int(i32),        // 32-bit signed integer (for bytecode/VM compatibility)
    Float(f64),      // IEEE 754 double (for bytecode/VM compatibility)
    Number(f64),     // IEEE 754 double — exact integers up to 2^53-1 (generic path)
    String(SharedString),
    /// Ill-formed ECMAScript String, retaining every original code unit.
    Utf16String(SharedUtf16),
    Object(ObjectRef),
    Symbol(u64),
    /// A closure: a function together with the environment it was created in.
    /// `env` indexes the interpreter's environment arena; the VM (which has no
    /// environment model) always uses 0.
    Closure { func: usize, env: usize },
    /// Builtin method bound to a receiver (e.g., "foo".toUpperCase)
    BuiltinMethod { receiver: Box<Value>, method: String },
    /// TDZ sentinel — the marker for an uninitialized `let`/`const` binding
    /// (pc_ssa.md §5.3, erratum E; `ir/pcssa/tdz.rs` `TDZ_SENTINEL_DESC`).
    /// Never a normal JavaScript value: the VM's `CheckTDZ` opcode throws a
    /// `ReferenceError` on it and the bytecode lowerer guards every lexical
    /// read with `CheckTDZ`, so it is never observable. The reference
    /// interpreter never constructs it (it does not implement TDZ); the
    /// match arms below that mention it are unreachable there.
    TdzSentinel,
}

impl Value {
    pub fn from_utf16_units(units:Vec<u16>)->Self{
        match SharedString::from_units(units){Ok(s)=>Self::String(s),Err(u)=>Self::Utf16String(u)}
    }
    pub(crate) fn string_units(&self)->Option<Vec<u16>>{
        match self{Self::String(s)=>Some(s.units().collect()),Self::Utf16String(u)=>Some(u.to_vec()),_=>None}
    }
    /// Visit directly embedded heap references, including bound receivers.
    /// Closure environment arenas and suspended frames are backend roots.
    ///
    /// This is the ONE definition of "the heap references a `Value` owns".
    /// Every walker that must keep a value alive, or that must follow it
    /// across a moving collection, is written in terms of it (or of its
    /// mutable twin [`Self::visit_object_refs_mut`]), so the two directions
    /// can never disagree about which variants carry a reference.
    ///
    /// The match below has **no wildcard arm**: a variant added to `Value`
    /// breaks this build instead of silently becoming an untraced (and
    /// therefore collectible) reference. That is the same soundness guard
    /// `vm::frame::Frame::gc_roots` uses ("destructure exhaustively, no
    /// `..`"), applied at the value level.
    pub fn visit_object_refs(&self, visit: &mut impl FnMut(ObjectRef)) {
        // A bound BuiltinMethod has one receiver, not a branching tree.
        // Follow the chain iteratively so deep guest-created wrappers cannot
        // exhaust the native stack during GC root enumeration.
        let mut value = self;
        loop {
            match value {
                Self::Object(o) => { visit(*o); return; }
                Self::BuiltinMethod { receiver, .. } => value = receiver,
                // No heap reference. `String`/`Utf16String` own refcounted
                // native buffers, not GC objects (the arena never traces
                // them); `Closure::env` indexes the *reference interpreter's*
                // environment arena and is `0` on every VM/native path, so it
                // is not an `ObjectRef`; `TdzSentinel` is a marker, never a
                // reference.
                Self::Undefined
                | Self::Null
                | Self::Bool(_)
                | Self::Int(_)
                | Self::Float(_)
                | Self::Number(_)
                | Self::String(_)
                | Self::Utf16String(_)
                | Self::Symbol(_)
                | Self::Closure { .. }
                | Self::TdzSentinel => return,
            }
        }
    }

    /// The mutable twin of [`Self::visit_object_refs`]: hand every embedded
    /// reference to `visit` **in place**, so a caller can rewrite it (this is
    /// the piece a `BuiltinMethod` receiver needs — it is a `Box<Value>`, so
    /// an immutable visitor cannot reach the `ObjectRef` inside it).
    ///
    /// `visit` returns `false` to abort; this method then stops immediately
    /// and answers `false`, leaving the references it did not reach untouched.
    /// Callers treat `false` as "I cannot prove this value is consistent" and
    /// fail closed (a decline, never a guess).
    ///
    /// Iterative for the same reason as the immutable walk: a deep receiver
    /// chain is guest-controlled.
    pub fn visit_object_refs_mut(
        &mut self,
        mut visit: impl FnMut(&mut ObjectRef) -> bool,
    ) -> bool {
        let mut value = self;
        loop {
            match value {
                Self::Object(o) => return visit(o),
                Self::BuiltinMethod { receiver, .. } => value = receiver.as_mut(),
                Self::Undefined
                | Self::Null
                | Self::Bool(_)
                | Self::Int(_)
                | Self::Float(_)
                | Self::Number(_)
                | Self::String(_)
                | Self::Utf16String(_)
                | Self::Symbol(_)
                | Self::Closure { .. }
                | Self::TdzSentinel => return true,
            }
        }
    }

    /// Rewrite embedded references after a successful relocation plan.
    pub fn remap_object_refs(&mut self, remap: &[usize]) -> bool {
        let mut ok = true;
        let reached = self.remap_object_refs_with(|o| {
            let Some(&next) = remap.get(o.0) else {
                ok = false;
                return None;
            };
            if next == usize::MAX {
                ok = false;
                return None;
            }
            Some(ObjectRef(next))
        });
        ok && reached
    }

    /// Rewrite embedded references from a *resolver* rather than a remap
    /// table: `resolve` maps the reference's current index to the index it
    /// must now name, or `None` when the caller cannot vouch for it.
    ///
    /// This is the shape of a moving collection seen from outside the heap
    /// (`Heap::resolve_root` of a pin), which is why the pin/follow pair in
    /// [`Heap::pin_value_into`] / [`Heap::follow_value_pins`] is expressed
    /// with it. Returns `false` — after leaving unreached references as they
    /// were — if any resolver call answered `None`.
    pub fn remap_object_refs_with(
        &mut self,
        mut resolve: impl FnMut(ObjectRef) -> Option<ObjectRef>,
    ) -> bool {
        let mut ok = true;
        let reached = self.visit_object_refs_mut(|o| match resolve(*o) {
            Some(next) => {
                *o = next;
                true
            }
            None => {
                ok = false;
                false
            }
        });
        ok && reached
    }

    /// Returns `Some(ObjectRef)` if this value is an `Object`, `None` otherwise.
    pub fn as_object(&self) -> Option<ObjectRef> {
        match self {
            Value::Object(o) => Some(*o),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct ObjectRef(pub usize); // Index into heap

/// Stable, strong, generation-checked reference to an object ALREADY owned by
/// the indexed semantic Heap. Unlike ObjectRef, its identity survives moving
/// compaction. Not interchangeable with generational::GcHandle: those handles
/// still address the separate physical native GC until the actual migration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CanonicalRoot {
    heap_id: u64,
    slot: usize,
    generation: u64,
}

#[derive(Debug, Clone)]
struct CanonicalRootSlot {
    object: Option<ObjectRef>,
    generation: u64,
}


#[derive(Debug, Clone)]
pub struct HeapObject {
    pub shape_id: u32,
    pub flags: u16,
    pub aux: u32,
    pub fields: Vec<Value>, // Inline fields, unboxed where possible
    /// Stable identity hash for this object, `0` until something asks for it.
    ///
    /// This is the ONE hash of an object that survives relocation, which is
    /// why it lives in the payload rather than being derived from an address
    /// or an arena index: `compact_live` moves a `Legacy` record wholesale
    /// (`mem::replace` + push, field vector included) and a `Gc` slot keeps
    /// its handle and payload ("no re-allocation, no payload copy"), so the
    /// word travels with the object in both families. A freed `Legacy` record
    /// is dropped and a reused `Gc` slot bumps its generation, so an identity
    /// is never handed to a different object.
    ///
    /// `Cell` because the assignment is a cache fill on a `&self` path (a
    /// `Map`/`Set` lookup already holds the heap immutably); the value is
    /// write-once, so the cell is observationally immutable once set.
    pub identity: std::cell::Cell<u64>,
}

/// Sparse storage for accessor pairs, separate from dense element values.
#[derive(Debug, Clone)]
pub struct IndexedAccessor {
    pub get: Value,
    pub set: Value,
}

/// A mapped arguments object retains its parameter environment even after
/// the original activation returns. Keys are canonical argument indices.
#[derive(Clone, Debug)]
pub struct MappedArguments {
    pub env: ObjectRef,
    pub names: std::collections::HashMap<usize, String>,
}

/// The arena size at which the FIRST collection runs, and the floor under
/// every later budget. It is deliberately small: the first collection is the
/// one that measures the live set, and every slot it admits also costs a
/// native handle and (for legacy objects) a field buffer. A workload whose
/// live set turns out to be tiny must not have grown a 131 072-slot arena to
/// find that out.
const FIRST_COLLECTION_AT: usize = 1 << 12;

/// How many semantic-arena slots one block reservation covers. The arena and
/// the physical handle table grow together, so a single constant keeps both
/// tables' growth in step and turns the per-allocation capacity test into a
/// predictable, rarely-taken branch.
const ARENA_BLOCK: usize = 1 << 10;

/// Bounds on the recycled field-buffer pool (see `Heap::field_pool`).
///
/// The pool is rebuilt from the dead records of every compaction
/// (`compact_live` pass 2) and drained by the allocations of the next batch,
/// so the only useful size is *one collection batch*. A churn workload
/// allocates up to `MAX_COLLECTION_AT` short-lived objects between two
/// collections; with a cap below that, every buffer past the cap was freed at
/// the collection only to be malloc'd again by the next batch, so the pool did
/// nothing for the majority of the objects (4096 pooled vs ~127 000 re-malloc'd
/// per cycle). The entry cap now covers a full batch, and the byte cap covers a
/// batch of four-slot (presize) buffers: 131072 × 128 B = 16 MiB.
///
/// Retention is bounded by one batch and by the byte cap above, so a workload
/// with a fixed working set pays at most that much extra resident memory.
/// MEASURED (2026-12-30): +2.4 MiB (+3.9 %) on a 2 M-object churn and +5.6 MiB
/// (+1.8 %) on a grow/churn run on the VM tier — far below the 16 MiB worst
/// case because the buffers are partly resident anyway. That is the price of
/// the ~4 % allocation-churn speedup; a workload whose field counts never
/// repeat never fills the pool and pays nothing.
/// `JX_GC_FIELD_POOL=legacy` restores the old 4096-entry / 512 KiB cap and is
/// the A/B control in one binary.
const FIELD_POOL_LEGACY_MAX_ENTRIES: usize = 4096;
const FIELD_POOL_LEGACY_MAX_BYTES: usize = 512 * 1024;
const FIELD_POOL_MAX_ENTRIES: usize = MAX_COLLECTION_AT;
const FIELD_POOL_MAX_BYTES: usize = 16 * 1024 * 1024;
/// Environment gate for the recycled field-buffer pool bounds (see above).
/// Unset keeps the batch-sized pool; `legacy` (or `0`/`off`/`false`) restores
/// the pre-change cap.
pub const FIELD_POOL_ENV: &str = "JX_GC_FIELD_POOL";
fn field_pool_limits() -> (usize, usize) {
    static LIMITS: std::sync::OnceLock<(usize, usize)> = std::sync::OnceLock::new();
    *LIMITS.get_or_init(|| match std::env::var_os(FIELD_POOL_ENV) {
        Some(raw) => {
            let text = raw.to_string_lossy();
            if matches!(text.trim(), "0" | "off" | "false" | "legacy") {
                (FIELD_POOL_LEGACY_MAX_ENTRIES, FIELD_POOL_LEGACY_MAX_BYTES)
            } else {
                (FIELD_POOL_MAX_ENTRIES, FIELD_POOL_MAX_BYTES)
            }
        }
        None => (FIELD_POOL_MAX_ENTRIES, FIELD_POOL_MAX_BYTES),
    })
}
/// How deep the LIFO reuse probe searches before giving up on the pool.
const FIELD_POOL_PROBE: usize = 16;
/// Initial inline-field capacity handed to a freshly allocated ordinary
/// object WHOSE FIELD COUNT IS NOT KNOWN at allocation time. It matches what
/// the first `Vec::push` would have allocated anyway (Rust's minimum non-zero
/// capacity for a 32-byte element), so an object that gains up to this many
/// fields never touches the platform allocator — and the buffer it eventually
/// releases is the one the next object reuses.
///
/// MEASURED (2026-12-24): this presize used to be handed to EVERY fresh
/// ordinary object, including `{}`, whose field count IS known and is zero.
/// A four-slot buffer is 4 × 32 B = 128 B, and at n = 1e6 the RSS of the
/// `{}`-only probe was byte-identical to the three-field probe (343 MB both),
/// i.e. every empty object carried a 128 B buffer plus its malloc header that
/// it could never use. A known-empty object now gets NO buffer: the first
/// property write allocates one through the vector's own growth (the same
/// single malloc this presize would have made), and an object that stays
/// empty never allocates at all. A parked pool buffer is still reused when one
/// exists, so an allocation-churn workload (which recycles four-slot buffers
/// from its dead objects) keeps its zero-malloc field store.
const FIELD_POOL_PRESIZE: usize = 4;

/// Ceiling on the collection budget: the largest batch the arena admits
/// between two collections, whatever the live set.
const MAX_COLLECTION_AT: usize = 1 << 17;

/// The relaxed batch ceiling used while the semantic heap is *live-dominated*:
/// the most recent collection reclaimed essentially nothing, so another
/// full-heap trace a fixed batch later would re-trace an arena the program is
/// still holding in its entirety. Four times `MAX_COLLECTION_AT` keeps the dead
/// objects retained between collections bounded (at most this many allocatable
/// garbage records) while amortising the trace over a live set of that order.
/// The moment a cycle reclaims real garbage the ceiling snaps back to
/// `MAX_COLLECTION_AT`, so a churn workload keeps the tight bound it has today.
const GC_BUDGET_NO_GARBAGE_CEILING: usize = MAX_COLLECTION_AT * 4;

/// Environment gate for the no-garbage batch relaxation.
///
/// `JX_HEAP_GC_NO_GARBAGE_PACE=0` (or `off`/`false`/`legacy`) pins the ceiling
/// at `MAX_COLLECTION_AT` — the control arm of an A/B in one binary. Any other
/// value, or unset, keeps the relaxation enabled (the default).
const NO_GARBAGE_PACE_ENV: &str = "JX_HEAP_GC_NO_GARBAGE_PACE";

/// Whether the no-garbage batch relaxation is enabled. Parsed once per process.
fn no_garbage_pace_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var_os(NO_GARBAGE_PACE_ENV) {
        Some(raw) => {
            let text = raw.to_string_lossy();
            !matches!(text.trim(), "0" | "off" | "false" | "legacy")
        }
        None => true,
    })
}

/// The next batch is `live * GC_BUDGET_LIVE_FACTOR` slots, floored by the
/// heap's adaptive admission floor (never below `FIRST_COLLECTION_AT`, never
/// above `MAX_COLLECTION_AT`) and measured from the arena the last cycle left
/// behind. Sizing from the live set is what keeps retained memory
/// proportional to what the program actually keeps alive: Richards holds ~160
/// objects across 13 M allocations, and a constant budget would hand it a
/// 131 072-slot batch — and the handles and field buffers that come with it —
/// on every one of the 101 cycles of a run. The mark work of a cycle is
/// proportional to the live set either way, so the total collection work is
/// invariant; only the retained memory is not. The floor preserves
/// amortisation (a full batch of allocations between collections); the
/// ceiling bounds a genuinely large live set.
///
/// The floor itself is adaptive (see `Heap::reset_collection_budget`): a
/// workload whose live set stays small doubles its floor per cycle instead of
/// collecting once per constant batch, because a cycle's per-cycle costs (root
/// census, nursery collection, side-table relocation) do not shrink with the
/// batch. The floor never exceeds `MAX_COLLECTION_AT`, so the adaptive path
/// retains no more arena than a large live set already may.
const GC_BUDGET_LIVE_FACTOR: usize = 4;

/// One authoritative JS HeapObject payload is either in the contiguous legacy
/// family arena (non-ordinary/exotic) or GcHeap physical memory (ordinary).
/// This discriminant holds NO shadow field vector or object replica.
#[derive(Clone, Copy)]
enum PhysicalObjectSlot {
    // Physical payload lives in its OWN contiguous family arena. The semantic
    // index table carries only a 32-bit family-local index + discriminant.
    Legacy(u32),
    // A GC-backed ordinary object carries its stable root INLINE: the
    // generation-checked handle IS the slot, so the payload resolves
    // `slot -> handle_roots[slot] -> payload` with no second index table
    // (`physical_handles`) in between, and no address is ever cached across a
    // collection. `GcHandle::heap_id` is redundant here — every entry was
    // pinned by this heap's own collector, and this table is rebuilt by that
    // same collector on relocation — so only the two words that the collector
    // actually re-checks are stored. `slot` is 32-bit exactly like the
    // family-local index it replaces; `generation` stays a full 64-bit word so
    // a released-and-reused handle slot can never be mistaken for its
    // predecessor.
    Gc { slot: u32, generation: u64 },
}

/// A SINGLE boxed physical owner is moveable between the reference VM's
/// scoped worker threads. The GcHeap contains raw heap-space pointers, so
/// Rust cannot auto-derive Send; nevertheless transferring EXCLUSIVE mutable
/// ownership between threads is valid when the heap has a stable address.
///
/// SAFETY OF \`unsafe impl Send\`: (1) this wrapper exclusively owns one
/// Box<NativeHeap>, so moving the VM never relocates its GcHeap or the
/// background marker's registered raw pointer; (2) it is deliberately NOT
/// Sync and provides no concurrent guest mutation; (3) the only registered
/// layout is the private owned opaque JS object shape, with NO installed
/// external module pointer; (4) GcHeap owns and joins its marker on drop.
/// An unsafe external NativeHeap pointer/module installation is excluded by
/// this private wrapper contract.
struct VmExclusivePhysicalOwner {
    heap: Box<crate::runtime::heap::Heap>,
}
unsafe impl Send for VmExclusivePhysicalOwner {}

impl std::ops::Deref for VmExclusivePhysicalOwner {
    type Target = crate::runtime::heap::Heap;
    fn deref(&self) -> &Self::Target { &self.heap }
}
impl std::ops::DerefMut for VmExclusivePhysicalOwner {
    fn deref_mut(&mut self) -> &mut Self::Target { &mut self.heap }
}

/// Reserved only inside the VM-owned physical GC heap; no compiled module or
/// independently allocated native shape can be installed into this heap
/// until the Metal owner agrees on the full object/Value ABI.
const VM_ORDINARY_PHYSICAL_SHAPE: u16 =
    crate::gc::generational::INTERNAL_WEAKMAP_SHAPE_ID - 1;

/// Per-collection diagnostic counters for the semantic (index-addressed)
/// heap. Pure diagnostics: nothing in the collector's policy reads them, and
/// they cost one comparison per allocation.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GcCounters {
    /// Total semantic allocations (objects pushed into the index table).
    pub allocations: u64,
    /// Semantic collections that ran (`collect_vm_heap`).
    pub collections: u64,
    /// Of those, how many compacted the arena.
    pub compactions: u64,
    /// Live objects at the most recent collection.
    pub live_after_last: usize,
    /// Dead objects at the most recent collection.
    pub dead_after_last: usize,
    /// Field-vector slots released by the most recent sweep.
    pub fields_freed_last: usize,
    /// Arena length after the most recent collection.
    pub objects_after_last: usize,
    /// Collection budget the most recent collection left behind.
    pub threshold_after_last: usize,
    /// Largest arena length ever reached.
    pub peak_objects: usize,
    /// Largest arena *capacity* ever reached (what the Vec actually reserved).
    pub peak_objects_capacity: usize,
}

/// Backing capacity the heap still holds after the most recent collection:
/// the difference between this and the live set is retention.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RetainedCapacity {
    /// Entries in the semantic index table (8 bytes each, live or dead).
    pub object_slots: usize,
    /// Field-vector slots reserved across all objects (16 bytes each).
    pub field_slots: usize,
    /// Interned shape descriptors.
    pub shape_slots: usize,
    /// Named-property side-table entries.
    pub named_entries: usize,
    /// Indexed-accessor side-table entries.
    pub accessor_entries: usize,
    /// Mapped-arguments side-table entries.
    pub arguments_entries: usize,
}

/// Physical (native GC) footprint snapshot. Reserved sizes are capacity, the
/// peaks are what was actually touched, and `bytes_allocated` is cumulative
/// traffic — three different questions that must not be conflated.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GcFootprint {
    /// Physical GC heaps created in this process.
    pub heaps_created: u64,
    /// One nursery semispace, in bytes.
    pub nursery_size: usize,
    /// Old-gen space, in bytes.
    pub old_gen_size: usize,
    /// High-water mark of old-gen bytes in use.
    pub peak_old_gen_used: usize,
    /// High-water mark of old-gen live bytes (last sweep's live set).
    pub peak_old_gen_live: usize,
    /// High-water mark of nursery bytes in use.
    pub peak_nursery_used: usize,
    /// High-water mark of persistent handle-table slots.
    pub peak_handle_slots: usize,
    /// High-water mark of legacy frame/global roots.
    pub peak_legacy_roots: usize,
    /// High-water mark of remembered-set slots.
    pub peak_remembered_slots: usize,
    /// Cumulative bytes handed out by the physical allocator.
    pub bytes_allocated: usize,
}

pub struct Heap {
    owner_id: u64,
    relocation_epoch: u64,
    objects: Vec<PhysicalObjectSlot>,
    // Physical payloads live in their own contiguous family arenas; the
    // semantic index table above carries only 32-bit family-local indices,
    // and for the GC-owned family it carries the handle itself.
    legacy_objects: Vec<HeapObject>,
    /// One per GC-owned ordinary object ever allocated by this heap (dead or
    /// alive). The handle table is append-only on this path, exactly like the
    /// `physical_handles` vector it replaces; only `compact_live` shrinks it.
    physical_count: usize,
    // Lazily initialized: isolated VM heaps that only allocate arrays,
    // environments, closures, etc. never pay for a native heap.
    native: Option<VmExclusivePhysicalOwner>,
    // Strong roots are METADATA in this same Heap; no secondary payload owner.
    // Slots are never exposed as raw object references or memory addresses.
    canonical_roots: Vec<CanonicalRootSlot>,
    free_canonical_roots: Vec<usize>,
    collection_threshold: usize,
    /// Adaptive floor under the next allocation batch (see
    /// `reset_collection_budget`). Starts at `FIRST_COLLECTION_AT` and only
    /// ever exceeds it while the live set stays small and stable; never above
    /// `MAX_COLLECTION_AT`.
    budget_floor: usize,
    /// Live count the current `budget_floor` was granted for. Used only to
    /// notice that the live set grew, which returns the floor to its base.
    budget_live_basis: usize,
    /// Relaxed ceiling on the batch while the heap is live-dominated (see
    /// `reset_collection_budget`). Starts and normally sits at
    /// `MAX_COLLECTION_AT`; only grows (up to `GC_BUDGET_NO_GARBAGE_CEILING`)
    /// across cycles that reclaimed essentially nothing, and snaps back the
    /// moment a cycle reclaims real garbage.
    batch_ceiling: usize,
    /// Whether this heap prints the end-of-run `JX-GC-SUMMARY` block when it
    /// is dropped. A compaction hands the surviving heap the counters and
    /// drops the previous one, so only the last heap of an isolate owns the
    /// run's real totals — and printing (and formatting, and reading
    /// /proc/self/statm) from inside the compaction that drops its
    /// predecessor would charge that bookkeeping to the collection pause it
    /// is supposed to measure.
    report_summary_on_drop: bool,
    shapes: Vec<Shape>,
    next_shape_id: u32,
    // Lazily indexed: retain the tiny linear-search fast path for small
    // heaps; larger heaps use a hash to find a candidate immutable shape.
    //
    // The map is digest → every shape id with that digest, not digest → one
    // id. Keeping the whole bucket is what makes the lookup COMPLETE without
    // a table-wide scan: an equality check over the bucket either finds the
    // descriptor or proves no shape in the table has it. With one id per
    // digest the map could only offer a candidate, so a descriptor whose
    // single entry had been retired (its fields dropped, its name made
    // unique) fell through to `shapes.iter().find(..)` — an O(#shapes) scan
    // of every descriptor, which is quadratic once a workload retires and
    // rebuilds the same transition repeatedly (the runtime handler's
    // transfer slot on the global record does exactly that, once per parked
    // operation: 47 % of the run in `create_shape_indexed`'s equality
    // predicate on a deep-prototype-chain read loop).
    shape_index: Option<HashMap<u64, Vec<u32>>>,
    /// Field index moved from an exclusive predecessor (see take_shape_fields /
    /// create_shape_uninterned) so the wide-shape own-slot probe stays O(1)
    /// across the property-add chain instead of rebuilding it O(fields) per add.
    pending_field_index: Option<Box<[u32]>>,
    array_logical_lengths: std::collections::HashMap<usize, usize>,
    array_named: std::collections::HashMap<usize, Vec<(String, crate::runtime::object::PropertyDesc)>>,
    indexed_accessors: std::collections::HashMap<usize, std::collections::BTreeMap<usize, IndexedAccessor>>,
    arguments_maps: std::collections::HashMap<usize, MappedArguments>,
    /// Diagnostic counters; never read by collector policy.
    counters: GcCounters,
    /// Recycled inline-field buffers, most-recently-swept last.
    ///
    /// A short-lived ordinary object's `fields` buffer is allocated when its
    /// first field is defined and released when the collector sweeps the
    /// object. A churn workload therefore performs one malloc/free pair per
    /// object, and the free side arrives in one bulk burst at each collection
    /// — which overflows the platform allocator's per-size-class cache and
    /// pushes the matching allocations onto its slow paths. This pool turns
    /// that pair into a LIFO hand-off: the buffer a swept object releases is
    /// the buffer the next object of the same shape receives.
    ///
    /// Bounded in entries and bytes so a workload with a wide spread of field
    /// counts cannot pin an unbounded amount of memory; a buffer that does
    /// not fit is dropped rather than retained. Nothing here is a GC root:
    /// a pooled buffer holds no live `Value` (`recycle_field_buffer` clears
    /// it first, which runs each element's destructor), and the collector
    /// never consults it.
    field_pool: Vec<Vec<Value>>,
    /// Bytes of buffer capacity currently parked in `field_pool`.
    field_pool_bytes: usize,
    /// Shape descriptors queued for the batched exclusivity proof, each with
    /// the object that asked for the retirement. See
    /// [`Heap::request_shape_retire`].
    pending_shape_retire: Vec<(u32, ObjectRef)>,
    /// Approximate bytes retained by every live (non-released) descriptor, kept
    /// in step with the shape table by [`Heap::note_shape_retained`] and
    /// [`Heap::retire_shape`]. See [`SHAPE_RETAIN_BUDGET_BYTES`].
    shape_retained_bytes: usize,
    /// Retention budget in force; [`Heap::set_shape_retain_budget`] lowers it to
    /// zero, which restores the pre-budget "release as soon as proven unused"
    /// policy (the A/B arm the retirement tests pin).
    shape_retain_budget: usize,
    /// The newest ids [`Heap::create_shape`] handed to a caller, most recent
    /// last. See [`SHAPE_HANDOUT_SHIELD`].
    shape_handouts: [u32; SHAPE_HANDOUT_SHIELD],
    /// Ring cursor for `shape_handouts`.
    shape_handout_next: u32,
}

/// How many retirement candidates accumulate before one batched arena pass.
///
/// The batch bounds *retained memory* (a queued descriptor keeps its field
/// lists until the pass) at this many descriptors, and bounds the amortised
/// cost of the exclusivity proof at one arena pass per this many transitions.
const SHAPE_RETIRE_BATCH: usize = 64;

/// Arena size at or below which the exclusivity proof is allowed to run.
///
/// The proof is one pass over every object slot (`object_at` per slot, so
/// 5-10 ns each). Past this size the pass costs more than the field lists it
/// could reclaim, and the whole question is optional — skipping it only
/// retains memory. Measured on the current binary with a 20 000-object arena:
/// `shape_has_other_user` was **36.9 %** of an object-keyed `Map` + property
/// churn workload, and the opscls agent measured 22.9 % of richards, 28.4 % of
/// an object-keyed Map loop and 30.1 % of method dispatch; the same Map loop
/// ran **17.3 s -> 5.0 s** once the arena was past the old 65 536 limit, i.e.
/// *not scanning* is the winning arm for a large arena.
///
/// So the pass is confined to arenas where it is cheap, and a descriptor is
/// still reclaimed in a big arena when it is wide enough for the reclamation
/// to be worth a bounded pass ([`SHAPE_RETIRE_WIDE_FIELDS`]). `JX_SHAPE_SCAN_LIMIT`
/// overrides the value (the single-binary A/B arm: `=65536` restores the old
/// policy), and `JX_SHAPE_SCAN_LIMIT=0` disables the pass entirely.
///
/// This budget governs the RECLAMATION passes only
/// ([`shape_reclaim_scan_limit`]). The property-add pre-check uses
/// [`Heap::shape_proof_worth`], where one pass is amortised over the chain it
/// unlocks rather than over one transition.
pub const SHAPE_RETIRE_SCAN_LIMIT: usize = 4_096;

/// Payoff model for the exclusivity proof on the PROPERTY-ADD path
/// ([`Heap::shape_proof_worth`] / [`Heap::shape_has_other_user`]).
///
/// [`SHAPE_RETIRE_SCAN_LIMIT`] is the right budget for the RECLAMATION passes,
/// where one pass can only save memory. It is the wrong budget for the add
/// path: there ONE successful proof lets the add MOVE the predecessor's field
/// vectors, which removes one `String` clone per field from every remaining add
/// of the chain, so the pass is amortised over the whole chain instead of over
/// one transition.
///
/// The two costs are commensurate through the field count: a pass costs one
/// visit per arena slot, a successful pass saves `fields` clones per subsequent
/// add, and a caller only asks about a descriptor it is about to grow past, so
/// the chain that follows is at least `fields` adds long. The pass therefore
/// pays for itself while `arena <= fields^2 * this`. That keeps the proof
/// available for a growing object in a large arena - the `object_many_keys`
/// shape of workload, where ONE proof makes the rest of the chain O(1) -
/// without handing every wide add of a genuinely SHARED descriptor a pass over
/// an arbitrarily large arena, which is the arm the fixed budget was lowered
/// for.
pub const SHAPE_PROOF_ARENA_PER_FIELD_SQ: u64 = 8;

/// Field count at or above which a descriptor is reclaimed even in a large
/// arena: releasing hundreds of owned names is worth one bounded arena pass,
/// and the pass is already amortised over `SHAPE_RETIRE_BATCH` transitions.
pub const SHAPE_RETIRE_WIDE_FIELDS: u32 = 256;

/// How much live shape-descriptor storage the heap RETAINS before it starts
/// releasing descriptors that no object carries.
///
/// Releasing a descriptor (see [`Heap::retire_shape`]) is what keeps a deep
/// one-object chain from retaining O(N²) names — but it also destroys the
/// hidden-class chain, and that chain is the whole point of shape interning: a
/// workload that builds the same property sequence on many objects relies on
/// every derived shape surviving from one object to the next.
///
/// MEASURED (2026-12-26, `bench`-style probe `shapequad`: N objects each
/// receiving M own data properties with the same names in the same order, so
/// the descriptors are shared): with eager release, 200x200 took **4381 ms**
/// and the shape-transition PIC answered 3 334 hits against 34 435 misses,
/// because building the FIRST object retired the very chain the next 199
/// objects needed. With `JX_SHAPE_SCAN_LIMIT=0` (no release at all) the same
/// run took **390 ms** with 37 302 hits and 467 misses. So the release policy
/// was destroying 11x of the engine's own work.
///
/// The budget keeps both properties: descriptors are retained while the total
/// descriptor storage stays under this bound (so reuse survives), and they are
/// released — widest first, which is the newest end of a chain, and only after
/// being proven unused against the live object arena — once it is exceeded (so
/// a genuinely O(N²) chain is still bounded).
///
/// CORRECTED 2026-12-27: the original claim here — "a pure retention policy:
/// every answer stays byte-identical either way, because a released descriptor
/// is only ever one that no object carries" — was FALSE as implemented, and it
/// shipped a silent wrong answer. "No object carries it" is not the same as
/// "nothing references it": `create_shape` interns, so the id it hands back is
/// often an OLD descriptor that its caller attaches a few instructions later,
/// and a pass that emptied it in between truncated a live object's field list
/// (877 of 1000 keys, every lookup wrong). The invariant that actually has to
/// hold is "a shape id referenced by a live object, by the transition cache or
/// by an intern the caller has not attached yet is never reclaimed"; the third
/// clause is [`SHAPE_HANDOUT_SHIELD`], and the ordering fix in
/// `vm::ops_objects::shape_transition_add` keeps the window from existing at
/// all.
pub const SHAPE_RETAIN_BUDGET_BYTES: usize = 16 * 1024 * 1024;

/// Newest shapes (by id) the bulk reclaim never releases.
///
/// A [`Shape::new`] id can be held in a caller's local for a moment before it
/// is attached to an object (`create_shape` … then `allocate`). Those few
/// in-flight ids are not visible to the arena, so they must be shielded: no
/// descriptor this recent is ever released. 256 is orders of magnitude more
/// than any call site can hold at once, and it bounds the shielded window to
/// 256 descriptors.
pub const SHAPE_RECLAIM_NEWEST_GUARD: u32 = 256;

/// How many ids [`Heap::create_shape`] handed out (and no caller has attached
/// yet) are shielded from retirement.
///
/// [`SHAPE_RECLAIM_NEWEST_GUARD`] shields the newest ids, which is enough for a
/// descriptor that was just BUILT — but not for one that was just DEDUPED.
/// `create_shape` interns, so the id it returns for a property sequence it has
/// seen before is an OLD id that the newest-id guard cannot cover, and the
/// caller attaches it a few instructions later (`shape_transition_add` writes
/// the header right after the intern, and the field value right after that).
/// Any retirement pass that runs inside that window empties a descriptor that
/// is about to become a live object's shape.
///
/// That is not hypothetical: it shipped. `JX_SHAPE_RETAIN_BUDGET` at its 16 MiB
/// default made a crescendo of growing objects (`{k0..k399}`, then 700, 800,
/// 1000 keys) lose a field-list prefix — `Object.keys` answered 877 of 1000 and
/// every lookup returned the wrong slot — because the budget crossed while an
/// object was mid-transition and `reclaim_unused_shapes` reclaimed the id
/// `create_shape` had just handed back. The knob's other arms hid it: no
/// reclaim at all (`JX_SHAPE_SCAN_LIMIT=0`), or a budget that never crosses
/// inside a dedup window. See `reclaim_unused_shapes` and
/// `flush_shape_retire_with_limit`.
///
/// The shield is a ring, not a single slot: `shape_transition_add` has at most
/// one id in flight, `materialize_index_object` one, but a future caller may
/// legitimately hold two or three while it builds a descriptor pair, and the
/// ring must not turn that into silent corruption. Eight is far more than any
/// call site holds, and the whole structure is 32 bytes.
pub const SHAPE_HANDOUT_SHIELD: usize = 8;

/// Upper bound on descriptors examined by one bulk reclaim.
///
/// The reclaim walks the shape table newest-first and stops as soon as it is
/// back under budget, so the steady state examines one or two descriptors. The
/// cap only bounds a pathological table where everything is in use.
const SHAPE_RECLAIM_MAX_WALK: usize = 4_096;

/// Approximate bytes a live descriptor retains: its name text, the owned name
/// `String` headers, the field-type vector and the hash vector.
///
/// The `Vec` capacities are used rather than the lengths, so the figure tracks
/// what the allocator actually holds; it is an accounting estimate for a
/// retention BUDGET, never an input to a correctness decision.
fn shape_descriptor_bytes(shape: &Shape) -> usize {
    let names = shape
        .field_names
        .iter()
        .map(|n| n.len() + std::mem::size_of::<String>())
        .sum::<usize>();
    names
        + shape.field_types.capacity() * std::mem::size_of::<Type>()
        + shape.field_hashes.len() * std::mem::size_of::<u32>()
        + shape.name.len()
}

/// The retention budget in force, honouring `JX_SHAPE_RETAIN_BUDGET`.
///
/// `JX_SHAPE_RETAIN_BUDGET=0` restores the pre-budget policy (release a
/// descriptor as soon as its exclusivity is proven) from the SAME binary, which
/// is the A/B arm used to prove the policy changes no answer — and the shipped
/// escape hatch if a deployment would rather have the memory back than the
/// reuse.
pub fn shape_retain_budget() -> usize {
    static BUDGET: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BUDGET.get_or_init(|| {
        std::env::var_os("JX_SHAPE_RETAIN_BUDGET")
            .and_then(|v| v.to_str().and_then(|s| s.trim().parse::<usize>().ok()))
            .unwrap_or(SHAPE_RETAIN_BUDGET_BYTES)
    })
}

/// The arena-size policy the PROPERTY-ADD path applies before asking for the
/// exclusivity proof, honouring `JX_SHAPE_SCAN_LIMIT`.
///
/// Permissive by default: whether one pass over this arena is worth it is
/// decided by [`Heap::shape_proof_worth`], which knows the descriptor the
/// question is about and the field count a successful answer would stop
/// cloning. A fixed slot budget cannot make that call - it refuses the ONE
/// proof that would leave a growing chain scan-free purely because the arena is
/// large, which is how a 20 000-key object grown beside 4 000 live objects fell
/// back to cloning its field vectors on every add (35 s against 0.04 s beside
/// 1 000).
///
/// `JX_SHAPE_SCAN_LIMIT` still overrides both this entry and
/// [`shape_reclaim_scan_limit`]: `=4096` restores the fixed budget as a
/// single-binary A/B arm and `=0` disables the add-path pass entirely.
pub fn shape_scan_limit() -> usize {
    static LIMIT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        std::env::var_os("JX_SHAPE_SCAN_LIMIT")
            .and_then(|v| v.to_str().and_then(|s| s.trim().parse::<usize>().ok()))
            .unwrap_or(usize::MAX)
    })
}

/// The fixed arena-size budget for the RECLAMATION passes
/// ([`Heap::reclaim_unused_shapes`] and [`Heap::flush_shape_retire`]),
/// honouring `JX_SHAPE_SCAN_LIMIT`.
///
/// Those passes are not amortised over a growing chain - one pass can only save
/// the memory of the descriptors it releases - so a large arena is the measured
/// losing arm there (an object-keyed `Map` churn loop ran 17.3 s with the pass
/// against 5.0 s without it) and the fixed budget stays.
pub fn shape_reclaim_scan_limit() -> usize {
    static LIMIT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        std::env::var_os("JX_SHAPE_SCAN_LIMIT")
            .and_then(|v| v.to_str().and_then(|s| s.trim().parse::<usize>().ok()))
            .unwrap_or(SHAPE_RETIRE_SCAN_LIMIT)
    })
}

/// Prefix [`Heap::retire_shape`] renames a released descriptor to.
///
/// A retired shape's id slot stays (ids are dense and handed out in order, and
/// `get_shape` indexes by id) but its name is made unique (`«retired-<id>»`) so
/// the entry can never dedup-match a real shape again, and its two descriptor
/// vectors are dropped.
const RETIRED_SHAPE_PREFIX: &str = "«retired-";

#[derive(Debug, Clone)]
pub struct Shape {
    pub id: u32,
    pub name: String,
    pub field_names: Vec<String>,
    /// `field_name_hash` of each entry of `field_names`, in the same order.
    ///
    /// Derived data, computed ONCE when the descriptor is built and never
    /// mutated afterwards — the same lifetime and immutability as
    /// `field_names` itself, which stays the single source of truth. An
    /// own-field lookup then compares a 32-bit hash per field instead of a
    /// byte string, and only touches the string on a hash hit.
    ///
    /// A hash is NEVER accepted as a match: every hash hit re-verifies the
    /// name with a full string compare, so a collision only ever costs one
    /// extra compare and can never answer the wrong slot. A descriptor whose
    /// two vectors disagree in length (only reachable from a hand-built
    /// literal, never from `create_shape`) falls back to the plain name scan
    /// in [`Shape::field_slot`] — same answer, just slower.
    pub field_hashes: Vec<u32>,
    pub field_types: Vec<Type>, // For proof carrying
    pub flags: u16,
    pub elem_kind: ElemKind,
    /// Lazily built own-slot index for a WIDE descriptor, used by
    /// [`Shape::field_slot`].
    ///
    /// An open-addressing table of `slot + 1` entries, `0` meaning empty, sized
    /// to `>= 2 * field_names.len()` so it can never fill up. It is keyed on the
    /// already-precomputed [`Shape::field_hashes`] (the probe's hash is computed
    /// once per lookup) and every candidate is re-verified with a full
    /// [`field_name_eq`] compare, so a collision can only cost a probe step —
    /// never answer a wrong slot.
    ///
    /// It is DERIVED data: `field_names` stays the single source of truth for
    /// both the answers and the enumeration order (`Object.keys`). The table is
    /// built on first use, only for descriptors of at least
    /// [`FIELD_INDEX_MIN_FIELDS`] fields: below that a branch-free scan of
    /// precomputed `u32` hashes is already cheaper than any hash table, and
    /// building one would allocate on the property-read hot path. A descriptor
    /// whose two vectors disagree in length, or that was emptied by
    /// [`Heap::retire_shape`], never consults the table — it takes the
    /// fail-closed scan instead.
    field_index: std::sync::OnceLock<Box<[u32]>>,
    /// Whether this descriptor participates in the content-addressed intern
    /// index (`shape_index`). A shape the property-add path creates for an
    /// EXCLUSIVE wide object is NOT interned (it can never dedup-share), so
    /// retirement skips the O(fields) digest and byte accounting for it.
    interned: bool,
    /// Whether any entry of `field_names` is a compiler-private special slot
    /// name (`«m»`, `«get»`, `«set»` — UTF-8 C2 AB followed by `m`/`g`/`s`).
    ///
    /// A pure function of the immutable field list, stored at construction so
    /// the property walk answers it in O(1) instead of scanning all fields.
    /// Without this, growing one object to N keys rescanned O(k) names on every
    /// new shape (a TLS memo keyed on shape id still scans each new shape once).
    pub(crate) has_special_names: bool,
}

/// Field count at or above which [`Shape::field_slot`] builds (once) an
/// insertion-ordered open-addressing index instead of scanning the descriptor.
///
/// Chosen above `vm::ops_objects::OWN_LINEAR_SCAN_MAX` (8) on purpose: the
/// read/write fast path resolves small shapes with a handful of `u32` compares,
/// which no hash table can beat, so the index only ever applies to descriptors
/// wide enough that the scan is genuinely O(n) work per probe.
const FIELD_INDEX_MIN_FIELDS: usize = 12;

/// Multiplier of the word-wise field-name hash (FxHash-style, the same
/// constant `vm::fast_hash` uses, so the two agree by construction).
const FIELD_HASH_K: u64 = 0x51_7c_c1_b7_27_22_0a_95;

/// One little-endian 8-byte word of `b` starting at `at`.
///
/// # Safety
/// `at + 8 <= b.len()`. The read is unaligned (`read_unaligned`), so the only
/// requirement is that the whole word is inside the allocation, which the
/// bound gives; `to_le` makes the result equal to `u64::from_le_bytes` of
/// those eight bytes on every target.
#[inline(always)]
fn field_hash_word(b: &[u8], at: usize) -> u64 {
    debug_assert!(at + 8 <= b.len());
    // SAFETY: caller guarantees `at + 8 <= b.len()`; an unaligned load has no
    // alignment requirement and stays inside the slice.
    unsafe { (b.as_ptr().add(at) as *const u64).read_unaligned() }.to_le()
}

/// Hash a property name for the own-field slot index.
///
/// Word-wise: one rotate/xor/multiply per 8 bytes plus one overlapping tail
/// word, so a name up to 8 bytes — the overwhelming majority of real field
/// names — is a single round. The length is folded in so a prefix can never
/// alias its extension. Not collision-resistant and never used as a key on
/// its own: every hit is verified against the string.
///
/// MEASURED (2026-12-25, shipped binary `08724c3a`, `objdump` of
/// `runtime::value::field_name_hash` at `0x21d0970`): the obvious formulation
/// — `u64::from_le_bytes([b[i], …, b[i+7]])` per word and a zero-padded
/// `buf[..].copy_from_slice(&b[i..])` for the tail — did **not** compile to
/// loads. A full word became eight `movzbl` + seven `shl` + seven `or` plus
/// **eight** separate range checks (`0x21d09b0`-`0x21d0a6c`), and the tail
/// became an out-of-line `memcpy@GLIBC_2.14` call through the PLT into a stack
/// buffer (`0x21d0aad`) — i.e. a libc call on the hot path for every name
/// whose length is not a multiple of eight, which is most of them. Since
/// `Shape::field_slot` runs this once per own-data access, that call was being
/// paid per property access.
///
/// This version produces **byte-identical hashes** (pinned by
/// `field_hash_tests::fast_hash_equals_the_byte_fold_reference`) while
/// compiling to one unaligned load per word and, for the tail, one load plus
/// one shift: the tail of a name at least 8 bytes long is the top `len % 8`
/// bytes of its last full word, and a logical right shift zero-pads it exactly
/// as the byte buffer did. Names shorter than one word are assembled from
/// in-bounds `get_unchecked` bytes, which removes the per-byte range checks
/// without reading outside the slice.
#[inline]
pub fn field_name_hash(n: &str) -> u32 {
    let b = n.as_bytes();
    let len = b.len();
    let mut h: u64 = (len as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mut i = 0usize;
    while i + 8 <= len {
        h = (h.rotate_left(5) ^ field_hash_word(b, i)).wrapping_mul(FIELD_HASH_K);
        i += 8;
    }
    if i < len {
        let tail = len - i; // 1..=7
        let w = if len >= 8 {
            // The tail is the top `tail` bytes of the last full word; shifting
            // them down zero-pads the high bytes exactly like `buf` did.
            field_hash_word(b, len - 8) >> (8 * (8 - tail))
        } else {
            let mut w = 0u64;
            let mut k = 0usize;
            while k < len {
                // SAFETY: `k < len == b.len()`, so the byte is in bounds; the
                // unchecked read only removes the (always-true) range check.
                w |= (unsafe { *b.get_unchecked(k) } as u64) << (8 * k);
                k += 1;
            }
            w
        };
        h = (h.rotate_left(5) ^ w).wrapping_mul(FIELD_HASH_K);
    }
    (h ^ (h >> 32)) as u32
}

/// Byte equality without a libc call (the canonical implementation; the VM's
/// `ops_objects::inline_str_eq` delegates here). Fixed-width 8-byte loads fold
/// into a single 64-bit compare each, so a short property name never reaches
/// `memcmp`; the final partial word is covered by one overlapping load.
#[inline]
pub fn field_name_eq(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    let n = a.len();
    if n != b.len() {
        return false;
    }
    let mut i = 0usize;
    while i + 8 <= n {
        let x = u64::from_ne_bytes([
            a[i], a[i + 1], a[i + 2], a[i + 3], a[i + 4], a[i + 5], a[i + 6], a[i + 7],
        ]);
        let y = u64::from_ne_bytes([
            b[i], b[i + 1], b[i + 2], b[i + 3], b[i + 4], b[i + 5], b[i + 6], b[i + 7],
        ]);
        if x != y {
            return false;
        }
        i += 8;
    }
    if i < n {
        if n >= 8 {
            let x = u64::from_ne_bytes(a[n - 8..].try_into().unwrap());
            let y = u64::from_ne_bytes(b[n - 8..].try_into().unwrap());
            return x == y;
        }
        while i < n {
            if a[i] != b[i] {
                return false;
            }
            i += 1;
        }
    }
    true
}

/// The hash vector for `names` — the one place `Shape::field_hashes` is built,
/// so the two vectors are always the same length and the same order.
#[inline]
fn compute_field_hashes(names: &[String]) -> Vec<u32> {
    let mut v: Vec<u32> = Vec::with_capacity(names.len());
    for n in names {
        v.push(field_name_hash(n));
    }
    v
}

/// Build the own-slot index for a wide descriptor (see
/// [`Shape::field_index`]).
///
/// Entries are `slot + 1` in `u32`, `0` marks an empty way and the table is
/// sized to at least twice the field count, so the probe loop always meets an
/// empty way before it wraps. Names are inserted in slot order and an occupied
/// way is never overwritten, so the FIRST occurrence of a repeated name owns
/// the earliest way in the shared probe sequence — a lookup therefore returns
/// exactly what `field_names.iter().position()` returns.
fn build_field_index(names: &[String], hashes: &[u32]) -> Box<[u32]> {
    let mut cap = 16usize;
    while cap < names.len().saturating_mul(2) {
        cap <<= 1;
    }
    let mask = cap - 1;
    let mut table = vec![0u32; cap].into_boxed_slice();
    for (slot, &h) in hashes.iter().enumerate() {
        let mut pos = (h as usize) & mask;
        while table[pos] != 0 {
            pos = (pos + 1) & mask;
        }
        table[pos] = slot as u32 + 1;
    }
    table
}

/// UTF-8 bytes of the compiler-private special storage families `«m»`,
/// `«get»`, `«set»` all share: C2 AB followed by `m`, `g` or `s`. Kept as a
/// free function so both `Shape::new` and the property-add hook use the exact
/// predicate.
#[inline]
pub(crate) fn field_is_special_name(field: &str) -> bool {
    let b = field.as_bytes();
    b.len() >= 3 && b[0] == 0xc2 && b[1] == 0xab && matches!(b[2], b'm' | b'g' | b's')
}

impl Shape {
    /// Build a descriptor, deriving `field_hashes` from `field_names`.
    ///
    /// Prefer this over a struct literal: the two vectors stay in step by
    /// construction.
    pub fn new(
        id: u32,
        name: String,
        field_names: Vec<String>,
        field_types: Vec<Type>,
        flags: u16,
        elem_kind: ElemKind,
    ) -> Shape {
        let field_hashes = compute_field_hashes(&field_names);
        let has_special_names = field_names.iter().any(|f| field_is_special_name(f));
        Shape {
            id,
            name,
            field_names,
            field_hashes,
            field_types,
            flags,
            elem_kind,
            field_index: std::sync::OnceLock::new(),
            interned: true,
            has_special_names,
        }
    }

    /// Own slot of the field named `n`, exactly as
    /// `field_names.iter().position(|s| s == n)` would answer it — the FIRST
    /// occurrence, or `None` when the name is absent.
    ///
    /// Two routes, same answer:
    ///
    /// * a wide descriptor (`>= FIELD_INDEX_MIN_FIELDS` fields with a matching
    ///   hash vector) uses its insertion-ordered open-addressing index, built
    ///   once on first use — O(1) per lookup instead of a scan whose cost grows
    ///   with the descriptor;
    /// * everything else — small descriptors, a vector pair out of step, and a
    ///   descriptor emptied by retirement — uses the hash-gated scan: a per-field
    ///   `u32` compare rejects the vast majority of fields without touching the
    ///   string, and every hash hit is then verified with a full string compare.
    ///
    /// Neither route ever answers on a hash alone: a collision costs one probe
    /// step or one extra compare and can never produce a wrong slot.
    #[inline]
    pub fn field_slot(&self, n: &str) -> Option<usize> {
        let names = &self.field_names;
        let hashes = &self.field_hashes;
        if hashes.len() == names.len() {
            if names.len() >= FIELD_INDEX_MIN_FIELDS {
                let table = &**self
                    .field_index
                    .get_or_init(|| build_field_index(names, hashes));
                let mask = table.len() - 1;
                let mut pos = (field_name_hash(n) as usize) & mask;
                loop {
                    let entry = table[pos];
                    if entry == 0 {
                        return None;
                    }
                    let slot = (entry - 1) as usize;
                    match names.get(slot) {
                        Some(name) if field_name_eq(name, n) => return Some(slot),
                        _ => pos = (pos + 1) & mask,
                    }
                }
            }
            let h = field_name_hash(n);
            for i in 0..names.len() {
                if hashes[i] == h && field_name_eq(&names[i], n) {
                    return Some(i);
                }
            }
            return None;
        }
        // Hand-built descriptor with the vectors out of step: answer from the
        // names alone. Identical result, just without the hash pre-filter.
        names.iter().position(|s| field_name_eq(s, n))
    }
}

/// glibc's `M_TRIM_THRESHOLD` (see `malloc.h`): return the free memory at the
/// top of the main arena to the OS once this many bytes are free there.
const M_TRIM_THRESHOLD: i32 = -1;

extern "C" {
    fn mallopt(param: i32, value: i32) -> i32;
}

/// Ask the system allocator to hand the top of the main arena back promptly.
///
/// MEASURED (2026-12-04, `--tier=vm-only`, Richards-250k and a 400-phase
/// alloc-churn workload): the VM's allocation pattern is millions of small,
/// short-lived field vectors. glibc's default 128 KiB trim threshold keeps a
/// whole generation's freed slots resident in `[heap]` forever — the churn
/// workload held ~54 MiB anonymous PSS against a live set of a few hundred
/// objects, and Richards held ~52 MiB with 162 live objects. Lowering the
/// threshold to 64 KiB cut the churn workload's anonymous PSS by ~17.5 MiB
/// (54.1 -> 36.6 MiB) with no measured slowdown.
///
/// `JX_MALLOC_TRIM=0` restores the platform default, which is the A/B control
/// and the escape hatch if a deployment prefers the allocator's own policy.
fn tune_malloc_trim() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if std::env::var_os("JX_MALLOC_TRIM").is_some_and(|v| v == "0") {
            return;
        }
        // 64 KiB: small enough to return a swept generation's top chunk
        // during the run, large enough that a burst of small allocations
        // does not thrash the break. A platform without glibc's mallopt
        // simply keeps its own policy: the call is best-effort.
        let _ = unsafe { mallopt(M_TRIM_THRESHOLD, 64 * 1024) };
    });
}

/// Grow `buffer` to `want` slots with every new slot `Undefined`, without
/// running `Value::clone` once per slot.
///
/// This is exactly what `buffer.resize(want, Value::Undefined)` produces for
/// the grow-only case, written directly into the spare capacity instead of
/// through `Clone`:
///
/// * `Value::Undefined` is a unit variant, so it has no drop glue and
///   `MaybeUninit::write` of it cannot panic — there is no partial
///   initialization to unwind, and no destructor ever runs for these slots
///   unless the vector is later truncated or dropped as a whole.
/// * Existing elements (`0..buffer.len()`) are never touched, so a live
///   field vector keeps its values.
/// * `reserve` only reallocates when the capacity is genuinely short, which
///   is the same allocation behaviour `resize` has.
#[inline]
fn fill_undefined_fields(buffer: &mut Vec<Value>, want: usize) {
    let len = buffer.len();
    if want <= len {
        return;
    }
    if buffer.capacity() < want {
        buffer.reserve(want - len);
    }
    let fresh = want - len;
    for slot in buffer.spare_capacity_mut()[..fresh].iter_mut() {
        slot.write(Value::Undefined);
    }
    // SAFETY: the `fresh` slots at `len..want` were just initialized above
    // with a no-drop variant, and `len..want` is exactly the range `set_len`
    // newly exposes. Every element of the vector is initialized.
    unsafe { buffer.set_len(want) };
}

impl Heap {
    pub fn new() -> Self {
        tune_malloc_trim();
        Self { owner_id: NEXT_SEMANTIC_HEAP_ID.fetch_add(1, Ordering::Relaxed), relocation_epoch: 0, objects: Vec::new(), legacy_objects: Vec::new(), physical_count: 0, native: None, canonical_roots: Vec::new(), free_canonical_roots: Vec::new(), collection_threshold: FIRST_COLLECTION_AT, budget_floor: FIRST_COLLECTION_AT, budget_live_basis: 0, batch_ceiling: MAX_COLLECTION_AT, report_summary_on_drop: true, shapes: Vec::new(), next_shape_id: 1, shape_index: None, array_logical_lengths: Default::default(), array_named: Default::default(), indexed_accessors: Default::default(), arguments_maps: Default::default(), counters: GcCounters::default(), field_pool: Vec::new(), field_pool_bytes: 0, pending_field_index: None, pending_shape_retire: Vec::new(), shape_retained_bytes: 0, shape_retain_budget: shape_retain_budget(), shape_handouts: [0; SHAPE_HANDOUT_SHIELD], shape_handout_next: 0 }
    }

    /// The ordinary ECMA object family alone uses native GcHeap physical
    /// ownership. Preserve existing exotic/Array/closure/buffer representation
    /// until semantic tracing, native slots and continuations are ready.
    fn is_physically_migrated_shape(&self, shape_id: u32) -> bool {
        self.get_shape(shape_id).is_some_and(|shape| shape.name == "Object")
    }

    fn physical_heap(&mut self) -> &mut crate::runtime::heap::Heap {
        self.native.get_or_insert_with(|| {
            use crate::runtime::heap::Heap as NativeHeap;
            use crate::gc::generational::GC_HEADER_SIZE;
            // Each managed payload is an actual HeapObject, stored at the
            // native GC object's first byte AFTER ObjectHeader. Its fields
            // Vec is the original out-of-line JS property storage, NOT a
            // mirrored copy. The collector must NEVER interpret Rust Vec's
            // pointer/capacity/length fields as JS object references.
            let bytes = std::mem::size_of::<HeapObject>();
            assert_eq!(bytes % 8, 0, "VM HeapObject must occupy native GC slots");
            assert!(std::mem::align_of::<HeapObject>() <= 8);
            assert_eq!(GC_HEADER_SIZE % std::mem::align_of::<HeapObject>(), 0);
            let mut heap = NativeHeap::new();
            heap.gc_mut().register_native_shape(
                VM_ORDINARY_PHYSICAL_SHAPE, &vec![false; bytes / 8]);
            VmExclusivePhysicalOwner { heap: Box::new(heap) }
        })
    }

    /// Allocate ONE physical ordinary JS record in the existing generational
    /// collector. The semantic object table holds only a checked GcHandle;
    /// no indexed HeapObject remains for the migrated record. Runtime
    /// properties/descriptors/proto still use the original VM algorithms.
    ///
    /// Fast path: the two index tables grow in blocks, so a steady-state
    /// allocation pays one bounds check each instead of a capacity test plus
    /// a possible reallocation, and the collector's nursery hands out the
    /// object with a pointer bump.
    fn allocate_physical(
        &mut self, shape_id: u32, fields: Vec<Value>, fields_known: bool,
    ) -> Result<ObjectRef, String> {
        // A freshly allocated ordinary object carries no fields yet, but its
        // first property write pushes into `fields` and would allocate there.
        //
        // C3 (2026-12-24, measured on the `{}` RSS probe): the field buffer is
        // the single largest part of an ordinary object — four slots × 32 B =
        // 128 B, 52 % of a three-field record — and it used to be handed to
        // EVERY fresh object, including `{}`, whose field count is known to be
        // zero. It is now handed out only when it can be used or when it is
        // free:
        //
        // * A parked pool buffer is memory this heap already owns (a swept
        //   object released it), so taking it costs no new page and keeps an
        //   allocation-churn workload at zero mallocs per object.
        // * Failing that, a caller whose field count is KNOWN (`allocate` /
        //   `try_allocate`, which already sized `fields` exactly — including
        //   the empty `{}`) gets no presize. The buffer such an object may
        //   need later is the one its own first push allocates, i.e. the same
        //   single malloc this presize would have made; an object that stays
        //   empty never allocates at all, and that is the whole point.
        // * A caller-supplied vector with an UNKNOWN field count (an empty
        //   `Vec` handed in by `allocate_fields`) keeps the historical
        //   up-front four-slot buffer, so no site changes its growth shape
        //   without a proof that it may.
        //
        // Growth stays a plain `Vec` push in every case: capacity is only ever
        // a hint, the slot COUNT (`fields.len()`) is never touched here, and a
        // buffer handed back to the pool keeps whatever capacity it grew to.
        let fields = if fields.is_empty() {
            let mut buffer = self.take_field_buffer(FIELD_POOL_PRESIZE);
            if buffer.capacity() < FIELD_POOL_PRESIZE {
                buffer = if fields_known {
                    Vec::new()
                } else {
                    Vec::with_capacity(FIELD_POOL_PRESIZE)
                };
            }
            buffer
        } else {
            fields
        };
        if self.objects.len() + 1 > self.objects.capacity() {
            let grow = (self.objects.capacity() / 2).clamp(ARENA_BLOCK, 1 << 16);
            self.objects
                .try_reserve(grow)
                .map_err(|_| "RangeError: heap allocation failed".to_owned())?;
        }
        let native = self.physical_heap();
        // The payload is exactly one `HeapObject` and this function writes all
        // of it below, so the collector's payload `memset` would only be
        // overwritten: `allocate_uninit` keeps the header initialisation and
        // drops the dead store. The shape registered for it
        // (`VM_ORDINARY_PHYSICAL_SHAPE`) marks every payload slot as a
        // non-reference, so the tracer never reads an unwritten slot.
        let obj = native.gc_mut().allocate_uninit(
            std::mem::size_of::<HeapObject>(), VM_ORDINARY_PHYSICAL_SHAPE, 0);
        let ptr = std::ptr::NonNull::new(obj)
            .ok_or_else(|| "RangeError: native object allocation failed".to_owned())?;
        // No allocating safepoint between this raw GC pointer and pin_handle.
        let handle = native.pin_native_object(
            crate::runtime::heap::ObjectRef(ptr));
        // The semantic slot stores the handle itself, so the collector's own
        // `handle_roots` table is the only address authority: nothing here
        // keeps a raw payload address past this statement.
        let (slot, generation) = native.gc().handle_parts(handle)
            .ok_or_else(|| "RangeError: physical handle table limit".to_owned())?;
        // Write a single owned Rust payload at the collector's first byte
        // after its header. GcHeap's copy/evacuation moves this POD-layout
        // ownership record without invoking Drop on forwarding copies.
        unsafe {
            (native.gc().slot_at(ptr.as_ptr(), 0) as *mut HeapObject)
                .write(HeapObject { shape_id, flags: 0, aux: 0, fields, identity: Default::default() });
        }
        let idx = self.objects.len();
        self.physical_count += 1;
        self.objects.push(PhysicalObjectSlot::Gc { slot, generation });
        self.note_allocation();
        Ok(ObjectRef(idx))
    }

    /// Take an inline-field buffer for `want` slots, reusing one a swept
    /// object released when its capacity already covers the request.
    ///
    /// The probe is bounded and LIFO: a churn workload allocates objects of
    /// one shape at a time, so the most recently swept buffer is almost
    /// always the right size, and a workload with mixed shapes stops probing
    /// after `FIELD_POOL_PROBE` misses and falls back to the platform
    /// allocator instead of scanning the whole pool.
    #[inline]
    fn take_field_buffer(&mut self, want: usize) -> Vec<Value> {
        if want == 0 || self.field_pool.is_empty() {
            return Vec::new();
        }
        let elem = std::mem::size_of::<Value>();
        let start = self.field_pool.len().saturating_sub(FIELD_POOL_PROBE);
        for i in (start..self.field_pool.len()).rev() {
            if self.field_pool[i].capacity() >= want {
                let buffer = self.field_pool.swap_remove(i);
                self.field_pool_bytes = self
                    .field_pool_bytes
                    .saturating_sub(buffer.capacity().saturating_mul(elem));
                return buffer;
            }
        }
        Vec::new()
    }

    /// Park a swept object's field buffer for the next allocation.
    ///
    /// A pooled buffer is cleared: every element's destructor runs here, so a
    /// pooled buffer never holds a live `Value` and is never a GC root. A
    /// buffer the pool cannot take is dropped instead, and its elements are
    /// destroyed by `Vec`'s own drop — the same destructors, one pass instead
    /// of two. The entry and byte bounds keep the pool from pinning memory for
    /// a workload whose field counts never repeat.
    fn recycle_field_buffer(&mut self, mut buffer: Vec<Value>) {
        let elem = std::mem::size_of::<Value>();
        let bytes = buffer.capacity().saturating_mul(elem);
        if bytes == 0 {
            return;
        }
        let (max_entries, max_bytes) = field_pool_limits();
        if self.field_pool.len() >= max_entries
            || self.field_pool_bytes.saturating_add(bytes) > max_bytes
        {
            // Full: drop this buffer rather than evicting one a later
            // allocation is more likely to want. The bound is tested BEFORE
            // `clear()` because a sweep usually frees far more buffers than
            // the pool holds: a dropped buffer's elements are destroyed by
            // `Vec`'s own drop, so clearing it first was a second, identical
            // pass over the same slots for nothing.
            return;
        }
        buffer.clear();
        self.field_pool_bytes += bytes;
        self.field_pool.push(buffer);
    }

    /// Field buffers currently parked for reuse. Diagnostics only.
    pub fn field_pool_len(&self) -> usize {
        self.field_pool.len()
    }

    /// Resolve a semantic object index to its physical GC handle, if the
    /// payload is an ordinary GC-backed object.
    #[inline]
    fn physical_handle(&self, obj: ObjectRef)
        -> Option<crate::gc::generational::GcHandle> {
        let PhysicalObjectSlot::Gc { slot, generation } = *self.objects.get(obj.0)? else {
            return None;
        };
        self.native.as_ref()?.gc().handle_for_slot(slot, generation)
    }

    /// Native owner for a genuinely migrated ordinary VM object, retained
    /// through GC as an independently releasable rooted alias. Not the heap's
    /// private root, not a naked pointer, and not the indexed ObjectRef.
    pub fn pin_physical_root(
        &mut self, obj: ObjectRef,
    ) -> Option<crate::gc::generational::GcHandle> {
        let handle = self.physical_handle(obj)?;
        let native = self.native.as_mut()?;
        native.gc_mut().alias_handle(handle)
    }

    /// Root a physically owned ordinary object for both semantic and native
    /// collection. The returned CanonicalRoot is the durable receipt; the
    /// table's private physical handle remains the sole allocation owner.
    /// Raw ObjectRef arguments are local, epoch-scoped VM values only.
    pub fn pin_migrated_root(&mut self, object: ObjectRef) -> Option<CanonicalRoot> {
        let handle = self.physical_handle(object)?;
        self.native.as_ref()?.resolve_native_handle(handle)?;
        self.pin_root(object)
    }

    /// Resolve an independently rooted native alias back to the SAME VM
    /// object. Reject foreign/stale handles and unrelated typed native
    /// objects. This is an explicit bridge slow path, never a raw cast.
    /// Pin the returned semantic receipt before any VM collection and
    /// reacquire a native alias after a semantic heap replacement.
    pub fn pin_canonical_from_physical_root(
        &mut self,
        physical: crate::gc::generational::GcHandle,
    ) -> Option<CanonicalRoot> {
        let native = self.native.as_ref()?;
        let target = native.resolve_native_handle(physical)?;
        let index = self.objects.iter().position(|slot| match slot {
            PhysicalObjectSlot::Gc { slot, generation } =>
                native.gc().handle_for_slot(*slot, *generation)
                    .and_then(|handle| native.resolve_native_handle(handle)) == Some(target),
            PhysicalObjectSlot::Legacy(_) => false,
        })?;
        self.pin_migrated_root(ObjectRef(index))
    }

    /// Turn a stable, generation-checked cross-VM CanonicalRoot into a NEW
    /// native physical GcHandle receipt. Semantic relocation preserves
    /// physical identity — the `GcHeap` is reused and a surviving object's
    /// handle is carried into the compacted table — so a handle for a live
    /// object stays valid across it. A handle for an object that DIED fails
    /// closed (released during the relocation). Callers must still release
    /// every newly returned physical alias.
    pub fn pin_physical_from_canonical_root(
        &mut self,
        root: CanonicalRoot,
    ) -> Option<crate::gc::generational::GcHandle> {
        let object = self.resolve_root(root)?;
        self.pin_physical_root(object)
    }

    /// The exact SAME GC heap to which normal VM ordinary objects are
    /// allocated. Callers may collect it, but cannot reinterpret a semantic
    /// ObjectRef (index) as a native pointer or bypass canonical root lifetime.
    /// F38: exclusively borrow the VM's EXISTING canonical native physical
    /// owner, initializing that same lazy owner if no ordinary object was
    /// allocated yet. Never create an independent Metal-specific collector.
    ///
    /// The borrowed owner also stores the physical backing of ordinary JS
    /// HeapObjects. Compiled code must use this only with root receipts and
    /// must not re-enter the VM while the mutable borrow is outstanding.
    pub fn lease_native_physical_heap_for_metal(
        &mut self,
    ) -> &mut crate::runtime::heap::Heap {
        self.physical_heap()
    }

    pub fn native_physical_heap_mut(
        &mut self,
    ) -> Option<&mut crate::runtime::heap::Heap> {
        self.native.as_mut().map(|owner| &mut **owner)
    }

    pub fn native_physical_heap(
        &self,
    ) -> Option<&crate::runtime::heap::Heap> {
        self.native.as_ref().map(|owner| &**owner)
    }

    pub fn physically_owned_ordinary_count(&self) -> usize {
        self.physical_count
    }

    fn object_at(&self, obj: ObjectRef) -> Option<&HeapObject> {
        match *self.objects.get(obj.0)? {
            PhysicalObjectSlot::Legacy(index) => self.legacy_objects.get(index as usize),
            // ONE generation-checked hop. The slot already carries the
            // handle, so the payload is `handle_roots[slot]` and nothing else:
            // the collector's own table stays the only address authority, and
            // a payload moved by a collection is reached through the updated
            // entry rather than through a cached address. A released or
            // reused handle slot fails closed on the generation compare.
            PhysicalObjectSlot::Gc { slot, generation } => {
                let native = self.native.as_ref()?;
                let gc = native.gc();
                let raw = gc.resolve_slot_generation(slot, generation)?;
                Some(unsafe { &*(gc.slot_at(raw, 0) as *const HeapObject) })
            }
        }
    }

    fn object_at_mut(&mut self, obj: ObjectRef) -> Option<&mut HeapObject> {
        match *self.objects.get(obj.0)? {
            PhysicalObjectSlot::Legacy(index) => self.legacy_objects.get_mut(index as usize),
            PhysicalObjectSlot::Gc { slot, generation } => {
                let native = self.native.as_mut()?;
                let gc = native.gc();
                let raw = gc.resolve_slot_generation(slot, generation)?;
                Some(unsafe { &mut *(gc.slot_at(raw, 0) as *mut HeapObject) })
            }
        }
    }

    pub fn allocate(&mut self, shape_id: u32, field_count: usize) -> ObjectRef {
        // The id is being attached right here, so the in-flight shield can let
        // go of it and the object arena becomes its authority.
        self.settle_shape(shape_id);
        if self.is_physically_migrated_shape(shape_id) {
            let fields = self.field_buffer(field_count);
            // `field_count` is exact and `field_buffer` already sized the
            // vector to it (zero slots for a zero-field object), so the
            // physical path must not add a presize the caller does not need.
            return self.allocate_physical(shape_id, fields, true)
                .expect("physical ordinary JS allocation failed");
        }
        let legacy_idx = u32::try_from(self.legacy_objects.len())
            .expect("semantic legacy object index exhausted");
        let fields = self.field_buffer(field_count);
        self.legacy_objects.push(HeapObject {
            shape_id, flags: 0, aux: 0, fields, identity: Default::default(),
        });
        let idx = self.objects.len();
        self.objects.push(PhysicalObjectSlot::Legacy(legacy_idx));
        self.note_allocation();
        ObjectRef(idx)
    }

    /// A cleared inline-field buffer of `want` slots, taken from the recycle
    /// pool when one is available and freshly allocated otherwise. Every
    /// element is `Undefined`, exactly as `vec![Value::Undefined; want]`
    /// would produce.
    #[inline]
    fn field_buffer(&mut self, want: usize) -> Vec<Value> {
        let mut buffer = self.take_field_buffer(want);
        if buffer.capacity() < want {
            buffer = Vec::with_capacity(want);
        }
        fill_undefined_fields(&mut buffer, want);
        buffer
    }

    /// Fallible allocation for guest-controlled, potentially large objects.
    pub fn try_allocate(&mut self, shape_id: u32, field_count: usize) -> Result<ObjectRef, String> {
        let mut fields = Vec::new();
        fields.try_reserve_exact(field_count).map_err(|_| "RangeError: object allocation failed".to_owned())?;
        if self.objects.len() == self.objects.capacity() {
            self.objects.try_reserve(1).map_err(|_| "RangeError: heap allocation failed".to_owned())?;
        }
        fill_undefined_fields(&mut fields, field_count);
        if self.is_physically_migrated_shape(shape_id) {
            // Known field count: `try_reserve_exact` made the capacity exact,
            // including the zero-field case, which gets no buffer at all.
            return self.allocate_physical(shape_id, fields, true);
        }
        let legacy_idx = u32::try_from(self.legacy_objects.len())
            .map_err(|_| "RangeError: legacy object table limit".to_owned())?;
        self.legacy_objects.try_reserve(1)
            .map_err(|_| "RangeError: legacy heap allocation failed".to_owned())?;
        self.legacy_objects.push(HeapObject {
            shape_id, flags: 0, aux: 0, fields, identity: Default::default(),
        });
        let idx = self.objects.len();
        self.objects.push(PhysicalObjectSlot::Legacy(legacy_idx));
        self.note_allocation();
        Ok(ObjectRef(idx))
    }

    pub(crate) fn allocate_fields(&mut self, shape_id:u32, fields:Vec<Value>) -> ObjectRef {
        if self.is_physically_migrated_shape(shape_id) {
            // Caller-supplied vector: its field count is NOT known here, so an
            // empty one keeps the historical pooled four-slot presize
            // (`fields_known = false`). Sites that do know the count use
            // `allocate`/`try_allocate` instead.
            return self.allocate_physical(shape_id, fields, false)
                .expect("physical ordinary JS allocation failed");
        }
        let legacy_idx = u32::try_from(self.legacy_objects.len())
            .expect("semantic legacy object index exhausted");
        self.legacy_objects.push(HeapObject {
            shape_id, flags: 0, aux: 0, fields, identity: Default::default(),
        });
        let idx = self.objects.len();
        self.objects.push(PhysicalObjectSlot::Legacy(legacy_idx));
        self.note_allocation();
        ObjectRef(idx)
    }

    pub fn get(&self, obj: ObjectRef) -> &HeapObject {
        self.object_at(obj).expect("invalid or released object reference")
    }

    /// Live-object access that FAILS CLOSED instead of panicking.
    ///
    /// A semantic index below [`Heap::object_count`] is **not** proof that the
    /// object is still there. A collection releases the handle behind a `Gc`
    /// slot — bumping its generation — for every object it proved unreachable,
    /// while the semantic index itself stays reserved so that live `ObjectRef`s
    /// are never renumbered. `get` therefore panics on a released slot *by
    /// design* (following a dangling reference is a bug), but code that WALKS
    /// every index instead of following a reference it already holds is
    /// visiting garbage, not dangling, and must simply skip it.
    ///
    /// MEASURED (2026-12-25): `Interpreter::vm_pending_reaction_count`
    /// (`src/vm/ops_async.rs:908`) walks `0..object_count()` for its
    /// diagnostic reaction census and resolved each index with `heap_get`,
    /// which routes here to `get`. Every allocating program then panicked at
    /// exit with "invalid or released object reference" as soon as one
    /// collection had freed anything:
    ///
    /// ```text
    /// var a=[];for(var i=0;i<8000;i++)a.push({x:i});print("ok "+a.length);
    /// ok 8000
    /// panicked at src/runtime/value.rs:1086:29: invalid or released object reference
    /// ```
    ///
    /// — `i < 2000` was clean, `i >= 8000` panicked, i.e. the first collection
    /// (~4 k allocations) was the trigger, and the live objects themselves were
    /// intact (`sum=31996000 len=8000` read back correctly before the panic).
    /// The walk is the bug, not the heap: a walk must use this accessor.
    pub fn try_get(&self, obj: ObjectRef) -> Option<&HeapObject> {
        self.object_at(obj)
    }

    pub fn get_mut(&mut self, obj: ObjectRef) -> &mut HeapObject {
        self.object_at_mut(obj).expect("invalid or released object reference")
    }

    /// Stable identity hash of `obj`, assigned on first request and cached in
    /// the object's own payload record.
    ///
    /// This is the object-identity key that a `Map`/`Set` can bucket on: it is
    /// unchanged by every relocation this heap performs (`Legacy` records are
    /// moved whole by `compact_live`; a `Gc` slot keeps its handle *and* its
    /// payload), and it is never transferred to a different object (a dead
    /// `Legacy` record is dropped, a reused `Gc` slot bumps its generation).
    /// Values come from a process-wide monotonic counter and are never `0`,
    /// so `0` unambiguously means "not assigned yet".
    ///
    /// Distinct objects get distinct identities, which is exactly the
    /// SameValueZero relation for every object representation except BigInt
    /// primitives (compared by digits); `runtime::collections::key_hash_heap`
    /// keeps those out of the identity buckets.
    pub fn identity_hash(&self, obj: ObjectRef) -> Option<u64> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT_IDENTITY: AtomicU64 = AtomicU64::new(1);
        let record = self.object_at(obj)?;
        let existing = record.identity.get();
        if existing != 0 {
            return Some(existing);
        }
        // `fetch_add` on a counter that starts at 1 and is never reset: wrap
        // would need 2^64 assignments, and skipping 0 keeps it the sentinel.
        let id = NEXT_IDENTITY.fetch_add(1, Ordering::Relaxed);
        let id = if id == 0 { NEXT_IDENTITY.fetch_add(1, Ordering::Relaxed) } else { id };
        record.identity.set(id);
        Some(id)
    }

    /// Read a boxed primitive from this heap only. ObjectRef is an arena
    /// index, not a globally unique object identity; consulting a global
    /// index-keyed cache before this check can read another isolate's value.
    pub(crate) fn wrapped_primitive(&self, obj: ObjectRef) -> Option<Value> {
        let h = self.object_at(obj)?;
        let shape = self.get_shape(h.shape_id)?;
        if !matches!(shape.name.as_str(),
            "StringObj" | "NumberObj" | "BooleanObj" | "SymbolObj" | "BigIntObj") {
            return None;
        }
        let idx = shape.field_slot("«prim»")?;
        h.fields.get(idx).cloned()
    }

    /// Only arrays whose logical length differs from the dense prefix need
    /// an override. Sparse descriptors share the ordered property sidecar.
    pub fn array_length_override(&self,o:ObjectRef)->Option<usize>{
        if self.get(o).flags&crate::runtime::object::ARRAY_LENGTH_OVERRIDE==0{return None;}
        self.array_logical_lengths.get(&o.0).copied()
    }
    /// The array's logical length. A front-gap array (a `shift` consumes its
    /// prefix in place, leaving a dead `TdzSentinel` head) always carries an
    /// explicit length; the head-relative fallback keeps the answer exact even
    /// if that override is ever absent, and never counts the dead prefix of a
    /// hole array as live elements.
    pub fn array_length(&self,o:ObjectRef)->usize{
        if let Some(len)=self.array_length_override(o){return len;}
        let h=self.get(o);
        h.fields.len().saturating_sub(crate::runtime::object::array_head(h))
    }
    /// Record the logical length. The dense fallback (`fields.len()`) is only
    /// a valid stand-in when the backing store has no dead front prefix: a
    /// head-bearing array must keep an explicit length, because the packed
    /// element reader resolves `fields[i]` directly and would otherwise expose
    /// the gap (and read the wrong element) as soon as the override is
    /// dropped. So an override is cleared only for a head-free store.
    pub fn set_array_logical_length(&mut self,o:ObjectRef,len:usize){
        let (live,head)={
            let h=self.get(o);
            let head=crate::runtime::object::array_head(h);
            (h.fields.len().saturating_sub(head),head)
        };
        if head==0 && len==live{
            self.clear_array_logical_length(o);
        }else{
            self.array_logical_lengths.insert(o.0,len);
            self.get_mut(o).flags|=crate::runtime::object::ARRAY_LENGTH_OVERRIDE;
        }
    }
    pub fn clear_array_logical_length(&mut self,o:ObjectRef){
        self.array_logical_lengths.remove(&o.0);
        self.get_mut(o).flags&=!crate::runtime::object::ARRAY_LENGTH_OVERRIDE;
    }
    // Named array properties retain insertion order and never occupy dense slots.
    pub fn array_named(&self,o:ObjectRef)->Option<&[(String,crate::runtime::object::PropertyDesc)]>{
        if self.get(o).flags&crate::runtime::object::ARRAY_NAMED_PROPERTIES==0{return None;}
        self.array_named.get(&o.0).map(Vec::as_slice)
    }
    pub fn array_named_property(&self,o:ObjectRef,key:&str)->Option<&crate::runtime::object::PropertyDesc>{
        self.array_named(o)?.iter().find(|(k,_)|k==key).map(|(_,d)|d)
    }
    pub fn set_array_named_property(&mut self,o:ObjectRef,key:String,d:crate::runtime::object::PropertyDesc){
        self.get_mut(o).flags|=crate::runtime::object::ARRAY_NAMED_PROPERTIES;
        let entries=self.array_named.entry(o.0).or_default();
        if let Some((_,old))=entries.iter_mut().find(|(k,_)|k==&key){*old=d;}
        else{entries.push((key,d));}
    }
    pub fn remove_array_named_property(&mut self,o:ObjectRef,key:&str){
        if let Some(entries)=self.array_named.get_mut(&o.0){
            entries.retain(|(k,_)|k!=key);
            if entries.is_empty(){self.clear_array_named(o);}
        }
    }
    pub fn clear_array_named(&mut self,o:ObjectRef){
        self.array_named.remove(&o.0);
        self.get_mut(o).flags&=!crate::runtime::object::ARRAY_NAMED_PROPERTIES;
    }
    pub fn indexed_accessor(&self,o:ObjectRef,i:usize)->Option<&IndexedAccessor>{
        self.indexed_accessors.get(&o.0)?.get(&i)
    }
    pub fn indexed_accessors(&self,o:ObjectRef)->Option<&std::collections::BTreeMap<usize,IndexedAccessor>>{
        self.indexed_accessors.get(&o.0)
    }
    pub fn set_indexed_accessor(&mut self,o:ObjectRef,i:usize,pair:IndexedAccessor){
        self.indexed_accessors.entry(o.0).or_default().insert(i,pair);
    }
    pub fn remove_indexed_accessor(&mut self,o:ObjectRef,i:usize){
        if let Some(m)=self.indexed_accessors.get_mut(&o.0){
            m.remove(&i);
            if m.is_empty(){self.indexed_accessors.remove(&o.0);}
        }
    }
    pub fn clear_indexed_accessors(&mut self,o:ObjectRef){
        self.indexed_accessors.remove(&o.0);
    }

    pub fn arguments_map(&self, o: ObjectRef) -> Option<&MappedArguments> {
        self.arguments_maps.get(&o.0)
    }
    pub fn set_arguments_map(&mut self, o: ObjectRef, map: MappedArguments) {
        if !map.names.is_empty() { self.arguments_maps.insert(o.0, map); }
    }
    pub fn clear_arguments_map(&mut self, o: ObjectRef) {
        self.arguments_maps.remove(&o.0);
    }
    fn mapped_argument_slot(&self, o: ObjectRef, key: &str) -> Option<(ObjectRef, usize)> {
        let map = self.arguments_map(o)?;
        let name = map.names.get(&crate::runtime::property_key::canonical_index(key)?)?;
        let env = self.object_at(map.env)?;
        let slot = self.get_shape(env.shape_id)?.field_slot(name)?;
        Some((map.env, slot))
    }
    pub fn mapped_argument_value(&self, o: ObjectRef, key: &str) -> Option<Value> {
        let (env, slot) = self.mapped_argument_slot(o, key)?;
        self.object_at(env)?.fields.get(slot).cloned()
    }
    pub fn set_mapped_argument_value(&mut self, o: ObjectRef, key: &str, value: &Value) {
        if let Some((env, slot)) = self.mapped_argument_slot(o, key) {
            if let Some(v) = self.object_at_mut(env).and_then(|h| h.fields.get_mut(slot)) {
                *v = value.clone();
            }
        }
    }
    pub fn unmap_argument(&mut self, o: ObjectRef, key: &str) {
        if self.arguments_maps.is_empty() {
            return;
        }
        if let Some(map) = self.arguments_maps.get_mut(&o.0) {
            if let Some(i) = crate::runtime::property_key::canonical_index(key) { map.names.remove(&i); }
            if map.names.is_empty() { self.arguments_maps.remove(&o.0); }
        }
    }

    pub fn create_shape(
        &mut self,
        name: String,
        field_names: Vec<String>,
        field_types: Vec<Type>,
        flags: u16,
        elem_kind: ElemKind,
    ) -> u32 {
        let id = self.intern_shape(name, field_names, field_types, flags, elem_kind);
        // Shield the id from retirement until the caller attaches it: an
        // interned id is very often an OLD one (a dedup hit), so the
        // newest-id guard in `reclaim_unused_shapes` cannot cover it. See
        // [`SHAPE_HANDOUT_SHIELD`].
        self.note_shape_handout(id);
        id
    }

    /// Create a descriptor that is NOT entered in the intern index and NOT
    /// charged to the retention budget.
    ///
    /// Used by the property-add path for an object that is the EXCLUSIVE user
    /// of a wide predecessor: the child can never dedup-share (nothing else
    /// carries it) and only one such shape is live at a time, so skipping the
    /// O(fields) content digest and O(fields) byte accounting makes the add
    /// O(1) instead of O(fields) — the `object_many_keys` probe grows one
    /// object to N keys in O(N) instead of O(N²). `field_hashes` is supplied
    /// by the caller (moved from the predecessor plus the one new hash) so it is
    /// not recomputed either. The id is shielded for the caller's attach, just
    /// like [`create_shape`].
    pub fn create_shape_uninterned(
        &mut self,
        name: String,
        field_names: Vec<String>,
        field_types: Vec<Type>,
        field_hashes: Vec<u32>,
        flags: u16,
        elem_kind: ElemKind,
        has_special_names: bool,
    ) -> u32 {
        let id = self.next_shape_id;
        self.next_shape_id = id.checked_add(1).expect("semantic shape IDs exhausted");
        let field_index = match self.pending_field_index.take() {
            Some(mut table) => {
                let n = field_names.len();
                if n > 0 && table.len() >= n.saturating_mul(2) {
                    let h = field_hashes[n - 1];
                    let mask = table.len() - 1;
                    let mut pos = (h as usize) & mask;
                    while table[pos] != 0 {
                        pos = (pos + 1) & mask;
                    }
                    table[pos] = n as u32;
                    let lock = std::sync::OnceLock::new();
                    let _ = lock.set(table);
                    lock
                } else {
                    std::sync::OnceLock::new()
                }
            }
            None => std::sync::OnceLock::new(),
        };
        let shape = Shape {
            id,
            name,
            field_names,
            field_hashes,
            field_types,
            flags,
            elem_kind,
            field_index,
            interned: false,
            has_special_names,
        };
        self.note_shape_handout(id);
        self.shapes.push(shape);
        id
    }

    /// Record that `id` was just returned to a caller that may attach it.
    ///
    /// One store and one add on the shape-creation path, which runs once per
    /// property ADD at most (a write to an existing field never reaches it).
    #[inline]
    fn note_shape_handout(&mut self, id: u32) {
        let pos = self.shape_handout_next as usize % SHAPE_HANDOUT_SHIELD;
        self.shape_handouts[pos] = id;
        self.shape_handout_next = (pos as u32 + 1) % SHAPE_HANDOUT_SHIELD as u32;
    }

    /// Is `id` one this heap handed out recently and may still be attached?
    ///
    /// A `true` answer only ever *forgoes* a reclamation (retention is
    /// optional, a live object's field list is not), so the shield is a
    /// fail-closed guard and never a licence.
    #[inline]
    fn shape_is_handed_out(&self, id: u32) -> bool {
        id != 0 && self.shape_handouts.contains(&id)
    }

    /// Record that `id` has been attached to an object (or otherwise settled),
    /// so the in-flight shield stops covering it.
    ///
    /// After an attach the object arena is the authority for `id`, which is the
    /// ground truth the retirement passes want; leaving the id shielded would
    /// only retain a descriptor nobody needs. Called from every attach point
    /// this crate owns (`Heap::allocate`, `Heap::transition_shape`, and the
    /// property-add path in `vm::ops_objects`).
    #[inline]
    pub fn settle_shape(&mut self, id: u32) {
        if id == 0 {
            return;
        }
        for slot in self.shape_handouts.iter_mut() {
            if *slot == id {
                *slot = 0;
            }
        }
    }

    /// Has `id` been released by [`Heap::retire_shape`]? Exposed so an
    /// attach site (and the tests) can fail closed instead of writing a
    /// released id into an object header.
    ///
    /// Both halves of the test are required: `retire_shape` renames the
    /// descriptor AND drops its vectors, while a descriptor that merely
    /// *inherited* a `«retired-…»` name (`extend_shape` copies the parent's
    /// name) still owns its field list and is a perfectly normal shape.
    pub fn shape_is_released(&self, id: u32) -> bool {
        self.get_shape(id).is_some_and(|s| {
            s.name.starts_with(RETIRED_SHAPE_PREFIX) && s.field_names.is_empty()
        })
    }

    /// The interning body of [`Heap::create_shape`], split out so the single
    /// public entry can shield every id it returns.
    fn intern_shape(
        &mut self,
        name: String,
        field_names: Vec<String>,
        field_types: Vec<Type>,
        flags: u16,
        elem_kind: ElemKind,
    ) -> u32 {
        // Only immutable descriptor contents participate in interning.
        // Hash equality is never accepted as descriptor equality.
        const INDEX_THRESHOLD: usize = 16;
        // Keep the common small-table path identical to linear interning:
        // it never computes a digest or examines the hash table.
        if self.shapes.len() < INDEX_THRESHOLD {
            if let Some(existing) = self.shapes.iter().find(|s| {
                s.name == name && s.field_names == field_names
                    && s.field_types == field_types && s.flags == flags
                    && s.elem_kind == elem_kind
            }) {
                return existing.id;
            }
            let id = self.next_shape_id;
            self.next_shape_id = id.checked_add(1).expect("semantic shape IDs exhausted");
            let shape = Shape::new(id, name, field_names, field_types, flags, elem_kind);
            self.note_shape_retained(&shape);
            self.shapes.push(shape);
            return id;
        }
        self.create_shape_indexed(name, field_names, field_types, flags, elem_kind)
    }

    #[inline(never)]
    fn create_shape_indexed(
        &mut self,
        name: String,
        field_names: Vec<String>,
        field_types: Vec<Type>,
        flags: u16,
        elem_kind: ElemKind,
    ) -> u32 {
        if self.shape_index.is_none() {
            let mut index: HashMap<u64, Vec<u32>> = HashMap::with_capacity(self.shapes.len());
            for shape in &self.shapes {
                // A released descriptor can never dedup-match again, so it is
                // not worth an index entry (and keeping it would only widen
                // the bucket an unrelated lookup has to walk).
                if shape.name.starts_with(RETIRED_SHAPE_PREFIX) {
                    continue;
                }
                let digest = index.hasher().hash_one((
                    &shape.name, &shape.field_names, &shape.field_types,
                    shape.flags, shape.elem_kind,
                ));
                index.entry(digest).or_default().push(shape.id);
            }
            self.shape_index = Some(index);
        }
        let matches = |s: &Shape| {
            s.name == name
                && s.field_names == field_names
                && s.field_types == field_types
                && s.flags == flags
                && s.elem_kind == elem_kind
        };
        let digest = self.shape_index.as_ref().map(|index| {
            index.hasher().hash_one((&name, &field_names, &field_types, flags, elem_kind))
        });
        // Complete, not candidate-based: every shape in the table that shares
        // this digest is in the bucket, so a bucket that holds no equal
        // descriptor PROVES the shape is absent and no table-wide scan is
        // needed. A retired entry (its fields dropped, its name made unique)
        // simply fails equality like any other unrelated descriptor.
        let existing = match (self.shape_index.as_ref(), digest) {
            (Some(index), Some(digest)) => index.get(&digest).and_then(|ids| {
                ids.iter().find_map(|&id| {
                    self.get_shape(id).filter(|s| matches(s)).map(|s| s.id)
                })
            }),
            _ => self.shapes.iter().find(|s| matches(s)).map(|s| s.id),
        };
        if let Some(id) = existing {
            return id;
        }
        let id = self.next_shape_id;
        self.next_shape_id = id.checked_add(1).expect("semantic shape IDs exhausted");
        let shape = Shape::new(id, name, field_names, field_types, flags, elem_kind);
        self.note_shape_retained(&shape);
        self.shapes.push(shape);
        if let (Some(index), Some(digest)) = (&mut self.shape_index, digest) {
            index.entry(digest).or_default().push(id);
        }
        id
    }

    /// Record a freshly interned descriptor against the retention budget.
    ///
    /// This runs on the shape-creation path only (a dedup HIT returns before
    /// it) and is ONE `usize` add: the budget is *acted on* from
    /// [`Heap::flush_shape_retire_with_limit`], which already runs once per
    /// [`SHAPE_RETIRE_BATCH`] transitions. Doing the release here instead would
    /// put an arena pass and a table walk on every single property add, which
    /// is exactly what a 6.6x regression on a 200x100 unique-name probe
    /// (offending arm 2 870 ms, flush-triggered arm 434 ms) showed.
    #[inline]
    fn note_shape_retained(&mut self, shape: &Shape) {
        self.shape_retained_bytes = self
            .shape_retained_bytes
            .saturating_add(shape_descriptor_bytes(shape));
    }

    /// Release descriptors that no live object carries until the heap is back
    /// under [`SHAPE_RETAIN_BUDGET_BYTES`].
    ///
    /// Ground truth: one pass over the object arena collects every shape id an
    /// object currently carries, so a descriptor is released only when nothing
    /// can observe it. The walk goes newest-first — the widest descriptors hold
    /// the most names, so a few steps usually recover the budget — and never
    /// touches the newest [`SHAPE_RECLAIM_NEWEST_GUARD`] ids, which may be
    /// in a caller's hand but not yet on an object. Everything is bounded:
    /// at most [`SHAPE_RECLAIM_MAX_WALK`] descriptors are examined, and a
    /// descriptor that cannot be released is simply left alone (retention is
    /// optional, correctness is not).
    ///
    /// The same arena-size policy as [`Heap::flush_shape_retire_with_limit`]
    /// applies: in an arena too large for a cheap pass, only descriptors of at
    /// least [`SHAPE_RETIRE_WIDE_FIELDS`] fields are worth one.
    fn reclaim_unused_shapes(&mut self) {
        if self.shape_retained_bytes <= self.shape_retain_budget {
            return;
        }
        // Every descriptor inside the shield window is unreleasable, so a table
        // that only holds shielded ids has nothing to reclaim: one compare
        // instead of an arena pass.
        if self.shapes.len() <= SHAPE_RECLAIM_NEWEST_GUARD as usize {
            return;
        }
        let guard = self
            .next_shape_id
            .saturating_sub(SHAPE_RECLAIM_NEWEST_GUARD);
        let wide = SHAPE_RETIRE_WIDE_FIELDS as usize;
        let arena_fits = self.object_count() <= shape_reclaim_scan_limit();
        // The ids live objects carry right now. Nothing in this set may be
        // released: an object's slot layout IS its descriptor.
        let mut used: crate::vm::fast_hash::FxHashSet<u32> =
            crate::vm::fast_hash::FxHashSet::default();
        for i in 0..self.objects.len() {
            let shape_id = match self.objects[i] {
                PhysicalObjectSlot::Legacy(ix) => {
                    self.legacy_objects.get(ix as usize).map(|o| o.shape_id)
                }
                PhysicalObjectSlot::Gc { .. } => self.object_at(ObjectRef(i)).map(|o| o.shape_id),
            };
            if let Some(sid) = shape_id {
                used.insert(sid);
            }
        }
        let mut walked = 0usize;
        let mut idx = self.shapes.len();
        while idx > 0 && self.shape_retained_bytes > self.shape_retain_budget {
            idx -= 1;
            walked += 1;
            if walked > SHAPE_RECLAIM_MAX_WALK {
                break;
            }
            // O(1) per examined descriptor: the byte size is NOT computed here
            // (it walks the name list, so doing it per step made the reclaim
            // O(walk x fields) — measured as a 3.0x regression at 200x400,
            // 14 550 ms -> 44 477 ms). Only a descriptor that is actually
            // released pays for its own accounting, inside `retire_shape`.
            let (id, retired, fields) = {
                let s = &self.shapes[idx];
                (s.id, s.name.starts_with(RETIRED_SHAPE_PREFIX), s.field_names.len())
            };
            if id >= guard || retired || fields == 0 || used.contains(&id) {
                continue;
            }
            // An id `create_shape` handed out and the caller has not attached
            // yet is NOT visible to the arena scan above — it is in flight.
            // Retiring it would empty the descriptor a live object is about to
            // take as its shape (see [`SHAPE_HANDOUT_SHIELD`]).
            if self.shape_is_handed_out(id) {
                continue;
            }
            if !arena_fits && fields < wide {
                continue;
            }
            self.retire_shape(id);
        }
    }

    /// Shape transition: derive `shape_id` plus one new field `name`.
    ///
    /// This is the hidden-class transition that makes JavaScript objects
    /// extensible. The derived shape keeps the parent's fields in order and
    /// appends the new one, so an object that grows `a` then `b` lands on the
    /// same shape as a literal `{a, b}` — which is what lets the static paths
    /// (SSA lowering, ICs) still recognise it. Returns the new shape id.
    /// Transition an existing object to a new shape without changing
    /// its ObjectRef, property values, prototype, or identity metadata.
    pub fn transition_shape(
        &mut self,
        object: ObjectRef,
        new_shape: u32,
        additional_slots: usize,
    ) {
        // Attached here: the arena becomes the authority for this id.
        self.settle_shape(new_shape);
        let obj = self.get_mut(object);
        obj.shape_id = new_shape;
        let new_len = obj.fields.len() + additional_slots;
        fill_undefined_fields(&mut obj.fields, new_len);
    }

    pub fn extend_shape(&mut self, shape_id: u32, name: &str) -> u32 {
        // Copy only the descriptor fields the child needs. `Shape::clone`
        // would also deep-copy `field_hashes`, which `create_shape` derives
        // again anyway — an allocation the add path does not need to pay.
        let Some((parent_name, parent_flags, parent_elem, mut field_names, mut field_types)) =
            self.get_shape(shape_id).map(|p| {
                (
                    p.name.clone(),
                    p.flags,
                    p.elem_kind,
                    p.field_names.clone(),
                    p.field_types.clone(),
                )
            })
        else {
            // Unknown parent: start a fresh shape with just this field.
            return self.create_shape(
                "Object".to_string(),
                vec![name.to_string()],
                vec![],
                0,
                ElemKind::PackedObject,
            );
        };
        field_names.push(name.to_string());
        field_types.push(Type::JxValue);
        self.create_shape(parent_name, field_names, field_types, parent_flags, parent_elem)
    }

    pub fn get_shape(&self, id: u32) -> Option<&Shape> {
        // Shapes are handed out densely from 1 — `create_shape` (which
        // `extend_shape` delegates to) pushes in id order — so the id indexes
        // the vector directly. The linear scan this replaces is O(shapes),
        // and a loop body that builds an array literal per iteration creates
        // a shape per iteration, so every element read paid for all of them.
        if id == 0 {
            return None;
        }
        let idx = (id - 1) as usize;
        match self.shapes.get(idx) {
            Some(s) if s.id == id => Some(s),
            _ => self.shapes.iter().find(|s| s.id == id),
        }
    }

    /// Does any object other than `keep` currently carry shape `id`?
    ///
    /// This is the ground truth for shape exclusivity: it reads every
    /// object's shape id directly, so no counter maintained elsewhere can
    /// turn the answer into an unsound one.
    ///
    /// A slot whose handle no longer resolves - freed, or reused under a new
    /// generation - describes an object that no longer exists, so it carries
    /// nothing and is skipped, exactly as the `Legacy` arm below already skips
    /// a missing family entry and exactly as [`Heap::reclaim_unused_shapes`]
    /// already reads the same arena. Answering "user" there instead made ONE
    /// dead slot permanent evidence of sharing: after the first collection
    /// every wide descriptor looked shared, the property-add path fell back to
    /// cloning its field vectors, and one object grown to N keys went back to
    /// O(N^2) - 20 000 adds took 35 s beside 4 000 live objects against 0.04 s
    /// beside 1 000. A heap with no collector behind it cannot resolve a `Gc`
    /// slot for a reason that is NOT "the object is gone", so that case keeps
    /// the conservative answer.
    pub fn shape_has_other_user(&self, id: u32, keep: ObjectRef) -> bool {
        if !self.shape_proof_worth(id) {
            return true;
        }
        for (i, slot) in self.objects.iter().enumerate() {
            if i == keep.0 {
                continue;
            }
            match *slot {
                PhysicalObjectSlot::Legacy(ix) => {
                    if self
                        .legacy_objects
                        .get(ix as usize)
                        .is_some_and(|o| o.shape_id == id)
                    {
                        return true;
                    }
                }
                PhysicalObjectSlot::Gc { .. } => match self.object_at(ObjectRef(i)) {
                    Some(o) if o.shape_id == id => return true,
                    Some(_) => {}
                    None if self.native.is_some() => {}
                    None => return true,
                },
            }
        }
        false
    }

    /// Is one pass over the object arena worth proving `id` exclusive?
    ///
    /// Below [`shape_reclaim_scan_limit`] the pass is cheap in absolute terms
    /// and always allowed - the pre-existing policy. Above it the pass has to
    /// be paid for by the field vectors a successful answer would stop cloning:
    /// either the descriptor is wide enough for the reclamation to be worth a
    /// bounded pass ([`SHAPE_RETIRE_WIDE_FIELDS`]), or the chain the proof
    /// unlocks is long enough to repay it ([`SHAPE_PROOF_ARENA_PER_FIELD_SQ`]).
    ///
    /// `false` is the conservative direction: the caller forgoes the proof,
    /// which costs time, never an answer. The answer is a SUPERSET of the
    /// batched reclamation pass's candidate filter, so the debug cross-check
    /// between the two implementations stays an equality.
    pub fn shape_proof_worth(&self, id: u32) -> bool {
        let arena = self.object_count() as u64;
        if arena <= shape_reclaim_scan_limit() as u64 {
            return true;
        }
        let fields = match self.get_shape(id) {
            Some(s) => s.field_names.len() as u64,
            None => return false,
        };
        fields >= SHAPE_RETIRE_WIDE_FIELDS as u64
            || fields.saturating_mul(fields).saturating_mul(SHAPE_PROOF_ARENA_PER_FIELD_SQ) >= arena
    }

    /// Queue a shape for the batched exclusivity proof, and resolve the queue
    /// once it holds `SHAPE_RETIRE_BATCH` candidates.
    ///
    /// The question "does any *other* object carry shape `id`?" is answered
    /// from the object arena ([`Heap::shape_has_other_user`]), so asking it
    /// costs one whole-arena pass. The property-add path asks it on every
    /// transition whose predecessor has a large field list, which made a
    /// megamorphic add one O(objects) scan: `shape_has_other_user` measured
    /// 23.9 % of the whole run on `bench/jx/perf_jetstream_richards.js`, and a
    /// 20 000-object churn loop paid 261 µs per add/delete pair against 87 µs
    /// with an empty arena.
    ///
    /// Deferring the proof costs nothing but a bounded amount of retained
    /// memory: a queued shape's field lists stay alive until the queue is
    /// resolved, so at most `SHAPE_RETIRE_BATCH - 1` descriptors are held
    /// longer than they used to be. The decision itself is unchanged and
    /// still ground truth — the batched pass reads every object's shape id
    /// exactly like the single-shape query, so a shape is retired only when
    /// `owner` is its one remaining user.
    ///
    /// Duplicate requests are dropped: the second user of a shape is `owner`'s
    /// alternative, and the pass sees it as the other user it is.
    pub fn request_shape_retire(&mut self, id: u32, owner: ObjectRef) {
        if id == 0 {
            return;
        }
        if self.pending_shape_retire.iter().any(|(queued, _)| *queued == id) {
            return;
        }
        // Resolve the batch that is already queued BEFORE queueing this
        // candidate, not after.
        //
        // The caller (the property-add path in `vm::ops_objects`) has ALREADY
        // attached the new shape and written the value by the time it asks, so
        // the arena is complete ground truth here: the object carries the new
        // descriptor, not this one, and no id is in flight. Resolving the old
        // batch first is what keeps the queue bounded (this always returns
        // with `pending.len() < SHAPE_RETIRE_BATCH`); the candidate pushed here
        // is resolved by the *next* flush, which observes exactly the state
        // the immediate whole-arena scan would (pinned by
        // `batched_shape_retire_matches_the_immediate_scan`).
        //
        // The order used to be the other way round — request while the object
        // still carried the predecessor, attach afterwards — and that made
        // `flush_shape_retire` (which also runs the retention budget's
        // reclamation) look at an arena in which the freshly interned child id
        // was referenced by nothing. See `SHAPE_HANDOUT_SHIELD` for the wrong
        // answer that shipped from it.
        if self.pending_shape_retire.len() + 1 >= SHAPE_RETIRE_BATCH {
            self.flush_shape_retire();
        }
        self.pending_shape_retire.push((id, owner));
    }

    /// Resolve every queued retirement candidate in ONE pass over the object
    /// arena.
    ///
    /// Equivalent to calling `retire_shape(id)` after
    /// `!shape_has_other_user(id, owner)` for each entry, with the same
    /// treatment of an unresolvable slot: a slot whose object no longer exists
    /// carries nothing, so it is skipped (as it already is in
    /// [`Heap::reclaim_unused_shapes`]); only a heap with no collector behind
    /// it, where resolution can fail for a reason that is not "the object is
    /// gone", treats such a slot as a user of *every* candidate and forgoes the
    /// whole batch rather than risking an unsound release.
    pub fn flush_shape_retire(&mut self) {
        self.flush_shape_retire_with_limit(shape_reclaim_scan_limit());
    }

    /// [`Heap::flush_shape_retire`] under an explicit arena-size policy (the
    /// public entry reads `JX_SHAPE_SCAN_LIMIT`), split out so tests can pin
    /// both arms without touching the process environment.
    ///
    /// Policy: when the arena is larger than `limit`, only candidates whose
    /// descriptor has [`SHAPE_RETIRE_WIDE_FIELDS`] or more fields are resolved;
    /// the rest are dropped **without any arena pass**. Dropping them is sound
    /// by construction — the reclamation is a pure optimisation and a shape
    /// that is never released only retains its own field lists.
    pub fn flush_shape_retire_with_limit(&mut self, limit: usize) {
        // Retention budget. Descriptors are kept while their total storage is
        // under budget — that is what lets the next object reuse the chain this
        // one built — and released, proven unused against the arena below,
        // once it is exceeded. This is the ONLY place the budget is acted on,
        // and `request_shape_retire` reaches it once per `SHAPE_RETIRE_BATCH`
        // transitions, so the arena pass and the table walk never sit on the
        // property-add path. One `usize` compare when under budget.
        self.reclaim_unused_shapes();
        if self.pending_shape_retire.is_empty() {
            return;
        }
        let arena_fits = self.object_count() <= limit;
        let mut pending = std::mem::take(&mut self.pending_shape_retire);
        if !arena_fits {
            // The descriptor is still in the table at this point (only a
            // retired one has an empty field list, and those are skipped
            // below anyway), so the width comes from ground truth.
            let wide = SHAPE_RETIRE_WIDE_FIELDS as usize;
            pending.retain(|(id, _)| {
                self.get_shape(*id).is_some_and(|s| s.field_names.len() >= wide)
            });
            if pending.is_empty() {
                // Nothing here is worth a pass over a large arena.
                return;
            }
        }
        let mut slot_of: crate::vm::fast_hash::FxHashMap<u32, usize> =
            crate::vm::fast_hash::FxHashMap::with_capacity_and_hasher(
                pending.len(),
                crate::vm::fast_hash::FxBuildHasher::default(),
            );
        for (i, (id, _)) in pending.iter().enumerate() {
            slot_of.insert(*id, i);
        }
        // Conservative default is `false` per candidate; a slot that no longer
        // resolves carries nothing (its object is gone), while a heap with no
        // collector behind it promotes every candidate to "has another user"
        // below.
        let mut other_user = vec![false; pending.len()];
        for (i, slot) in self.objects.iter().enumerate() {
            let shape_id = match *slot {
                PhysicalObjectSlot::Legacy(ix) => {
                    self.legacy_objects.get(ix as usize).map(|o| o.shape_id)
                }
                PhysicalObjectSlot::Gc { .. } => self.object_at(ObjectRef(i)).map(|o| o.shape_id),
            };
            match shape_id {
                Some(sid) => {
                    if let Some(&p) = slot_of.get(&sid) {
                        if ObjectRef(i) != pending[p].1 {
                            other_user[p] = true;
                        }
                    }
                }
                // The object this slot described no longer exists, so it
                // carries no shape: the same reading `shape_has_other_user`
                // and `reclaim_unused_shapes` give the same arena.
                None if self.native.is_some() => {}
                None => {
                    for flag in other_user.iter_mut() {
                        *flag = true;
                    }
                }
            }
        }
        for (i, (id, owner)) in pending.iter().enumerate() {
            if other_user[i] {
                continue;
            }
            // The same in-flight shield as `reclaim_unused_shapes`: a queued
            // candidate can be an id `create_shape` has just handed to a
            // caller that has not attached it yet, and then the arena scan
            // above cannot see the incoming user. See [`SHAPE_HANDOUT_SHIELD`].
            if self.shape_is_handed_out(*id) {
                continue;
            }
            // Cross-check the batched pass against the original single-shape
            // arena scan in debug builds: the two implementations must agree
            // for every candidate, so a divergence fails a test run instead of
            // silently releasing a descriptor that is still in use. Compiled
            // out of release builds (it costs one arena pass per candidate).
            #[cfg(debug_assertions)]
            debug_assert_eq!(
                other_user[i],
                self.shape_has_other_user(*id, *owner),
                "batched exclusivity pass disagreed with the arena scan for shape {id}"
            );
            // Reclamation is licensed by the owner LEAVING the shape. The
            // scan above skips the owner itself when counting "other users",
            // so an owner that still carries `id` would otherwise look like a
            // shape nobody uses — and `create_shape` can hand the very same
            // (deduped) descriptor back after the request was queued, which
            // would make a later flush empty a live object's fields (all its
            // properties vanish). Skip a candidate whose owner provably still
            // carries the shape; an unresolvable/gone owner slot is left to
            // the `other_user` scan above, so this only ever *forgoes*
            // reclamation, never performs an unsound one.
            let owner_shape = match self.objects.get(owner.0).copied() {
                Some(PhysicalObjectSlot::Legacy(ix)) => {
                    self.legacy_objects.get(ix as usize).map(|o| o.shape_id)
                }
                Some(PhysicalObjectSlot::Gc { .. }) => {
                    self.object_at(*owner).map(|o| o.shape_id)
                }
                None => None,
            };
            if owner_shape == Some(*id) {
                continue;
            }
            // An already-released descriptor has nothing left to reclaim
            // (`get_shape` indexes the dense id table, so this is O(1)).
            let already = self
                .get_shape(*id)
                .is_some_and(|s| s.name.starts_with(RETIRED_SHAPE_PREFIX));
            // Releasing is only worth doing when the retention budget is
            // exhausted: below it the descriptor is kept so that the next
            // object that walks the same property sequence reuses this hidden
            // class instead of rebuilding it. See
            // [`SHAPE_RETAIN_BUDGET_BYTES`] — deferring the release changes no
            // answer, only how much descriptor storage stays live.
            if !already && self.shape_retained_bytes > self.shape_retain_budget {
                self.retire_shape(*id);
            }
        }
    }

    /// Number of shapes waiting for the batched exclusivity pass. Exposed so a
    /// test can pin that requests are deferred rather than answered inline.
    pub fn pending_shape_retire_len(&self) -> usize {
        self.pending_shape_retire.len()
    }

    /// Release a predecessor shape's field storage once no live object
    /// references it any more.
    ///
    /// `shape_transition_add` derives one new shape per added property and
    /// every derived shape owns a full copy of the field list, so an object
    /// that grows N properties made the shape table retain 1+2+…+N entries —
    /// O(N²) memory. That is what aborted the process on test262's
    /// `language/identifiers/start-unicode-*` files, each of which declares
    /// 4,300–8,300 global `var`s. The id slot stays (ids are dense and
    /// handed out in order, and `get_shape` indexes by id), but the name is
    /// made unique so the entry can never dedup-match a real shape again,
    /// and the two vectors are dropped.
    ///
    /// The released descriptor also leaves `shape_index`. A bucket entry
    /// that still pointed at it would keep a lookup for the *same* descriptor
    /// from finding anything, which is correct but useless — and once a
    /// workload retires and rebuilds the same transition repeatedly (an add
    /// followed by a delete does exactly that; the runtime handler's transfer
    /// slot on the global record does it once per parked operation) every
    /// rebuild is a fresh descriptor, so the table grows and the stale entry
    /// outlives its shape. Dropping it keeps the bucket holding only shapes
    /// that can still match.
    /// Retire `id` exactly like [`retire_shape`] but hand its field vectors
    /// back instead of dropping them.
    ///
    /// Used by the property-add path when this object is the EXCLUSIVE user of
    /// a large predecessor shape: the child shape MOVES the parent's
    /// `field_names`/`field_types` (O(1)) instead of deep-cloning them
    /// (O(fields) heap work per add). Growing one object to N keys was O(N²)
    /// (`object_many_keys` probe: 39 s for 20 000 adds). Exclusivity is proved
    /// by the caller from the object arena (`shape_has_other_user`), the same
    /// ground truth `retire_shape`'s reclamation uses, so this never steals a
    /// field list another object still shares. The descriptor is left in the
    /// same retired state `retire_shape` produces (intern-index entry dropped,
    /// renamed to the retired prefix, accounted bytes released), so a later
    /// reclamation of `id` is a no-op. `None` for an unknown or already-retired
    /// id (nothing to move).
    pub fn take_shape_fields(&mut self, id: u32) -> Option<(Vec<String>, Vec<Type>, Vec<u32>)> {
        let idx = self.shape_slot(id)?;
        if self.shapes[idx].name.starts_with(RETIRED_SHAPE_PREFIX) {
            return None;
        }
        // An un-interned descriptor (an EXCLUSIVE wide shape) has no intern
        // index entry and no accounted bytes, so it is already "retired" as far
        // as the shared table is concerned: skip the O(fields) digest and byte
        // accounting and just hand its vectors back.
        if self.shapes[idx].interned {
            // Drop the digest bucket entry before the descriptor changes: the
            // digest is computed from the descriptor as it is indexed.
            let digest = self.shape_index.as_ref().map(|index| {
                let s = &self.shapes[idx];
                index.hasher().hash_one((
                    &s.name, &s.field_names, &s.field_types, s.flags, s.elem_kind,
                ))
            });
            if let (Some(index), Some(digest)) = (&mut self.shape_index, digest) {
                let mut bucket_empty = false;
                if let Some(ids) = index.get_mut(&digest) {
                    ids.retain(|&entry| entry != id);
                    bucket_empty = ids.is_empty();
                }
                if bucket_empty {
                    index.remove(&digest);
                }
            }
            // Release the descriptor's accounted bytes before clearing them, so
            // the retention budget always reflects what the shape table holds.
            let retained = shape_descriptor_bytes(&self.shapes[idx]);
            self.shape_retained_bytes = self.shape_retained_bytes.saturating_sub(retained);
        }
        let s = &mut self.shapes[idx];
        let names = std::mem::take(&mut s.field_names);
        let types = std::mem::take(&mut s.field_types);
        let hashes = std::mem::take(&mut s.field_hashes);
        let __fi = std::mem::replace(&mut s.field_index, std::sync::OnceLock::new());
        s.name = format!("{RETIRED_SHAPE_PREFIX}{id}»");
        self.pending_field_index = __fi.into_inner();
        Some((names, types, hashes))
    }

    pub fn retire_shape(&mut self, id: u32) {
        let Some(idx) = self.shape_slot(id) else {
            return;
        };
        // Releasing is idempotent: a descriptor that was already released owns
        // no vectors, has already left the intern index and has already been
        // taken off the retention budget, so a second call must not subtract
        // its bytes again.
        if self.shapes[idx].name.starts_with(RETIRED_SHAPE_PREFIX) {
            return;
        }
        // Only an interned descriptor has a digest bucket entry and accounted
        // bytes; an un-interned (EXCLUSIVE wide) one has neither, so skip the
        // O(fields) work for it.
        if self.shapes[idx].interned {
            // Drop the digest bucket entry before the descriptor changes: the
            // digest is computed from the descriptor as it is indexed.
            let digest = self.shape_index.as_ref().map(|index| {
                let s = &self.shapes[idx];
                index.hasher().hash_one((
                    &s.name, &s.field_names, &s.field_types, s.flags, s.elem_kind,
                ))
            });
            if let (Some(index), Some(digest)) = (&mut self.shape_index, digest) {
                let mut bucket_empty = false;
                if let Some(ids) = index.get_mut(&digest) {
                    ids.retain(|&entry| entry != id);
                    bucket_empty = ids.is_empty();
                }
                if bucket_empty {
                    index.remove(&digest);
                }
            }
            // Release the descriptor's accounted bytes before clearing them, so
            // the retention budget always reflects what the shape table holds.
            let retained = shape_descriptor_bytes(&self.shapes[idx]);
            self.shape_retained_bytes = self.shape_retained_bytes.saturating_sub(retained);
        }
        let s = &mut self.shapes[idx];
        s.field_names = Vec::new();
        // `field_hashes` is derived from `field_names`, so it is cleared with
        // it: leaving a stale vector would break the same-length invariant
        // `Shape::field_slot` relies on.
        s.field_hashes = Vec::new();
        s.field_types = Vec::new();
        s.name = format!("{RETIRED_SHAPE_PREFIX}{id}»");
        // The own-slot index is derived from the vectors just dropped; drop it
        // with them so a released descriptor retains nothing.
        s.field_index = std::sync::OnceLock::new();
    }

    /// Bytes of live descriptor storage the heap is currently retaining, and
    /// the budget in force. Exposed for the retention tests (the numbers are
    /// an accounting estimate, never an input to a correctness decision).
    pub fn shape_retained_bytes(&self) -> usize {
        self.shape_retained_bytes
    }

    /// Lower (or raise) the retention budget. `0` restores the pre-budget
    /// policy — release a descriptor as soon as its exclusivity is proven —
    /// which is the A/B arm the retirement tests pin.
    pub fn set_shape_retain_budget(&mut self, bytes: usize) {
        self.shape_retain_budget = bytes;
    }

    /// The physical slot of a live shape id, if any.
    ///
    /// Ids are handed out densely from 1 and every shape is pushed in id
    /// order, so this is the same direct index `get_shape` uses (with the
    /// same linear fallback for an out-of-order table).
    fn shape_slot(&self, id: u32) -> Option<usize> {
        if id == 0 {
            return None;
        }
        let idx = (id - 1) as usize;
        match self.shapes.get(idx) {
            Some(s) if s.id == id => Some(idx),
            _ => self.shapes.iter().position(|s| s.id == id),
        }
    }

    /// Is this descriptor one the property-add path created for a SINGLE
    /// exclusive object (never entered in the intern index, never published to
    /// the transition cache)?
    ///
    /// [`Heap::create_shape_uninterned`] is called from exactly one place —
    /// the property-add path, and only after it proved that the receiver is the
    /// only user of the predecessor — and a descriptor it returns can be
    /// reached by no other object: `create_shape` cannot return it (it is not
    /// in the content-addressed intern index) and the add path does not
    /// remember it in the transition cache (see `shape_transition_add`). So
    /// "uninterned" is a proof that the shape has exactly one user, which is
    /// what the add path needs before it may MOVE the predecessor's field
    /// vectors into the child instead of deep-cloning them.
    ///
    /// A retired descriptor keeps its `interned` flag, but retirement empties
    /// its field list, so a caller gated on a field count never reaches one.
    pub fn shape_is_uninterned(&self, id: u32) -> bool {
        self.shape_slot(id)
            .is_some_and(|idx| !self.shapes[idx].interned)
    }

    /// Re-intern a descriptor that is about to become SHARED by two live
    /// objects.
    ///
    /// [`Heap::create_shape_uninterned`] hands out a descriptor that is
    /// exclusive to one object BY CONSTRUCTION, and the property-add path
    /// relies on that: it MOVES the predecessor's field vectors into the
    /// successor instead of deep-cloning them, and it does so without an arena
    /// scan (see `shape_is_uninterned`). An operation that copies a shape id
    /// onto a SECOND object — the class `super()` adoption and the in-place
    /// Error adoption both do — must therefore intern it first, or the next add
    /// on either object would move a field list the other one still reads.
    ///
    /// An already-interned descriptor (the overwhelmingly common case) is
    /// returned unchanged, so the guard costs one dense table lookup.
    pub fn share_shape(&mut self, id: u32) -> u32 {
        if !self.shape_is_uninterned(id) {
            return id;
        }
        let Some(s) = self.get_shape(id) else {
            return id;
        };
        let (name, field_names, field_types, flags, elem_kind) = (
            s.name.clone(),
            s.field_names.clone(),
            s.field_types.clone(),
            s.flags,
            s.elem_kind,
        );
        self.create_shape(name, field_names, field_types, flags, elem_kind)
    }

    pub(crate) fn try_reserve_objects(&mut self, additional: usize) -> Result<(), std::collections::TryReserveError> {
        self.objects.try_reserve(additional)
    }

    /// The same isolate owner ID survives a semantic compaction.
    pub(crate) fn owner_id(&self) -> u64 { self.owner_id }

    /// Pre-relocation transient references are invalid after moving GC.
    pub(crate) fn relocation_epoch(&self) -> u64 { self.relocation_epoch }

    /// Pin an existing VM object without copying or relocating its payload.
    /// A native-facing call can retain the token across *VM* collections; it
    /// must resolve the index afresh after every allocation-capable call.
    pub fn pin_root(&mut self, object: ObjectRef) -> Option<CanonicalRoot> {
        if object.0 >= self.objects.len() { return None; }
        let slot = if let Some(slot) = self.free_canonical_roots.pop() {
            self.canonical_roots[slot].object = Some(object);
            slot
        } else {
            let slot = self.canonical_roots.len();
            self.canonical_roots.push(CanonicalRootSlot {
                object: Some(object),
                generation: 1,
            });
            slot
        };
        Some(CanonicalRoot {
            heap_id: self.owner_id,
            slot,
            generation: self.canonical_roots[slot].generation,
        })
    }

    /// A native handle token is not a guest object index: validate heap,
    /// slot and generation before accessing the same semantic HeapObject.
    pub fn resolve_root(&self, root: CanonicalRoot) -> Option<ObjectRef> {
        if root.heap_id != self.owner_id { return None; }
        let slot = self.canonical_roots.get(root.slot)?;
        if slot.generation != root.generation { return None; }
        slot.object
    }

    /// Unpin one strong root. Reusing a slot cannot resurrect an old handle.
    pub fn release_root(&mut self, root: CanonicalRoot) -> bool {
        if self.resolve_root(root).is_none() { return false; }
        let slot = &mut self.canonical_roots[root.slot];
        slot.object = None;
        // Fail closed rather than wrap and alias a stale generation.
        if let Some(next) = slot.generation.checked_add(1) {
            slot.generation = next;
            self.free_canonical_roots.push(root.slot);
        }
        true
    }

    /// Compare logical objects, not distinct root-token allocation slots.
    /// Multiple native/VM handles can reference one and the same payload.
    pub fn same_root_object(&self, a: CanonicalRoot, b: CanonicalRoot) -> Option<bool> {
        Some(self.resolve_root(a)? == self.resolve_root(b)?)
    }

    /// Pin **every** heap reference `v` embeds — whichever variant carries it
    /// (`Object`, or the receiver inside a `BuiltinMethod`) — appending the
    /// roots to `roots` and answering the range it wrote.
    ///
    /// This exists because pinning by pattern-matching a single variant is a
    /// use-after-free waiting to happen: a `Value::BuiltinMethod` whose
    /// receiver is an object holds a `Box<Value::Object(..)>`, and a walker
    /// that only pins `Value::Object` slots neither keeps that receiver alive
    /// nor follows it across a compaction. The receiver is then a stale
    /// semantic index, and calling through the method settles/reads whatever
    /// object now owns it — a wrong answer, not a decline.
    ///
    /// `None` means the value carries a reference that cannot be pinned (it
    /// already names a dead slot, or the pin table refused). The roots taken
    /// for this value are released again before returning, so a caller that
    /// declines leaves the canonical-root table exactly as it found it — a
    /// pin nobody follows is a retained object, i.e. a leak per park.
    ///
    /// A value with **no** reference is `Some(start..start)`, not `None`:
    /// "no reference" is a fact, not a failure.
    pub fn pin_value_into(
        &mut self,
        v: &Value,
        roots: &mut Vec<CanonicalRoot>,
    ) -> Option<std::ops::Range<usize>> {
        let start = roots.len();
        let mut failed = false;
        v.visit_object_refs(&mut |o| {
            if failed {
                return;
            }
            match self.pin_root(o) {
                Some(root) => roots.push(root),
                None => failed = true,
            }
        });
        if failed {
            for root in roots.drain(start..) {
                self.release_root(root);
            }
            return None;
        }
        Some(start..roots.len())
    }

    /// Follow the pins taken by [`Self::pin_value_into`] into `v`, rewriting
    /// every embedded reference to the index it holds **now**.
    ///
    /// `pinned` is exactly the slice that pin wrote (`&&roots[range]`). Both
    /// directions must agree, so this answers `false` — a decline, never a
    /// guess — when a pin no longer resolves **or** when `v` no longer embeds
    /// precisely those references: a value that changed shape under its pins
    /// is not something this heap can vouch for. Callers must not treat a
    /// `false` as "leave it alone": the references that were already reached
    /// have been rewritten, so the caller's only sound answer is to abandon
    /// the operation (the verified bytecode path is the correctness floor).
    pub fn follow_value_pins(&self, v: &mut Value, pinned: &[CanonicalRoot]) -> bool {
        let mut next = 0usize;
        let mut exact = true;
        // The pins were taken in this same walk order, so the n-th reference
        // this value embeds is the n-th root `pin_value_into` appended. The
        // index the reference currently holds is deliberately ignored: it is
        // the *pre-collection* index, which is exactly what must not be
        // trusted after a relocation.
        let reached = v.remap_object_refs_with(|_o| {
            let Some(root) = pinned.get(next).copied() else {
                exact = false;
                return None;
            };
            next += 1;
            self.resolve_root(root)
        });
        exact && reached && next == pinned.len()
    }

    pub fn active_root_count(&self) -> usize {
        self.canonical_roots.iter().filter(|slot| slot.object.is_some()).count()
    }

    pub fn object_count(&self) -> usize {
        self.objects.len()
    }

    /// Collection scheduling is isolate-local, not process-global.
    #[inline]
    pub(crate) fn collection_due(&self) -> bool {
        self.objects.len() >= self.collection_threshold
    }

    /// The collection budget currently in force.
    #[inline]
    pub(crate) fn collection_threshold(&self) -> usize {
        self.collection_threshold
    }

    /// Persistent native handle-table length: one entry per GC-backed
    /// object, dead or alive.
    pub fn handle_count(&self) -> usize {
        self.physical_count
    }

    /// Bytes on the physical old-gen segregated free list right now — the
    /// holes a sweep left behind that no allocation has reused yet.
    pub fn old_gen_free_bytes(&self) -> usize {
        self.native.as_ref().map_or(0, |owner| owner.gc().old_gen_free())
    }

    pub(crate) fn reset_collection_budget(&mut self) {
        let live = self.counters.live_after_last.max(1);
        let arena = self.objects.len();
        // ---- Adaptive admission floor -------------------------------------
        // `live * GC_BUDGET_LIVE_FACTOR` sizes the batch from what the
        // program keeps alive, which is what keeps retained memory
        // proportional to the live set. But it is floored at
        // `FIRST_COLLECTION_AT` so a small live set still gets an amortised
        // batch — and that constant floor is what pins a churn workload
        // (live ~ 100 objects, millions of allocations) to one collection
        // per 4096 allocations. Collection work per allocation is O(1)
        // either way, but every cycle also pays per-cycle fixed costs (root
        // census, physical nursery collection, side-table relocation) that
        // do not shrink with the batch, so the floor alone decides how much
        // of the run is spent collecting.
        //
        // While the live set stays small and does not grow, the floor
        // doubles per cycle; as soon as the live set grows by more than half
        // (or by more than a handful of objects) it returns to the base, so
        // a program that starts keeping objects is measured again at once
        // instead of being handed a large batch.
        //
        // Soundness/bounds: the floor never exceeds `MAX_COLLECTION_AT`, the
        // ceiling a large live set already gets, so the adaptive path cannot
        // retain more arena than the static path's worst case
        // (`MAX_COLLECTION_AT * SLOT_BYTES` = 1 MiB of slots). It changes
        // only WHEN a collection runs, never what one does: roots, marking,
        // sweeping, compaction and remapping are untouched.
        let grew = live
            > self.budget_live_basis
                .saturating_add(self.budget_live_basis / 2)
                .saturating_add(8);
        if grew {
            self.budget_floor = FIRST_COLLECTION_AT;
        } else {
            self.budget_floor = self
                .budget_floor
                .saturating_mul(2)
                .min(MAX_COLLECTION_AT);
        }
        self.budget_live_basis = live;
        // ---- No-garbage relaxation --------------------------------------
        // A live-dominated heap (the program keeps essentially everything it
        // allocated) makes every full-heap trace pure overhead: the trace is
        // O(live) and finds nothing to reclaim, yet the fixed
        // `MAX_COLLECTION_AT` ceiling still forces one roughly every 131 072
        // allocations. When the last cycle reclaimed almost nothing, widen the
        // ceiling (bounded) so the trace is amortised over an arena of that
        // order; snap it back the first time a cycle reclaims real garbage, so
        // a churn workload keeps the tight bound it has today. This changes
        // only WHEN a cycle runs, never what one does.
        let dead = self.counters.dead_after_last;
        let live_dominated = live >= MAX_COLLECTION_AT
            && dead <= (live / 64).max(64)
            && no_garbage_pace_enabled();
        if live_dominated {
            self.batch_ceiling = self
                .batch_ceiling
                .saturating_mul(2)
                .min(GC_BUDGET_NO_GARBAGE_CEILING);
        } else {
            self.batch_ceiling = MAX_COLLECTION_AT;
        }
        // The batch the next cycle admits, in NEW allocations.
        let batch = live
            .saturating_mul(GC_BUDGET_LIVE_FACTOR)
            .max(self.budget_floor)
            .min(self.batch_ceiling);
        // Admission is measured from the arena the cycle left behind, not
        // from the live set: a compacting cycle leaves the arena at the live
        // set, while a sweep-only cycle (see `GC_COMPACT_MIN_OBJECTS`) leaves
        // dead slots in it. Counting from the arena is what admits a full
        // batch in both cases and keeps `collection_due()` from being true
        // again on the very next step — the livelock the old `arena + live`
        // term existed to prevent, which for a sweep-only cycle admitted only
        // `live` more allocations per cycle.
        self.collection_threshold = arena.saturating_add(batch);
        self.counters.threshold_after_last = self.collection_threshold;
    }

    #[cfg(test)]
    pub(crate) fn set_collection_threshold_for_test(&mut self, threshold: usize) {
        self.collection_threshold = threshold;
    }

    pub fn shape_count(&self) -> usize {
        self.shapes.len()
    }

    /// Snapshot of the per-collection diagnostic counters.
    pub fn gc_counters(&self) -> GcCounters {
        self.counters.clone()
    }

    /// Backing capacity retained right now: index-table slots, field-vector
    /// capacity, shapes and the index-keyed side tables. The gap between
    /// `object_slots` and the live set is what a collection left behind.
    pub fn retained_capacity(&self) -> RetainedCapacity {
        let mut field_slots = 0usize;
        for obj in &self.legacy_objects {
            field_slots += obj.fields.capacity();
        }
        let mut named_entries = 0usize;
        for entries in self.array_named.values() {
            named_entries += entries.len();
        }
        let mut accessor_entries = 0usize;
        for pairs in self.indexed_accessors.values() {
            accessor_entries += pairs.len();
        }
        RetainedCapacity {
            object_slots: self.objects.len(),
            field_slots,
            shape_slots: self.shapes.len(),
            named_entries,
            accessor_entries,
            arguments_entries: self.arguments_maps.len(),
        }
    }

    /// Physical-GC footprint. A heap that never allocated a native object
    /// reports the default (no spaces reserved) rather than reserving 288 MiB
    /// it does not use.
    pub fn native_footprint(&self) -> GcFootprint {
        match &self.native {
            Some(owner) => owner.gc().footprint(),
            None => GcFootprint::default(),
        }
    }

    /// Sample the physical spaces' high-water marks. Called at collection
    /// boundaries only, so the allocation fast path pays nothing.
    pub(crate) fn note_physical_peaks(&mut self) {
        if let Some(owner) = &mut self.native {
            owner.gc_mut().note_peaks();
        }
    }

    /// Record one semantic allocation: total count plus the arena length and
    /// capacity high-water marks.
    #[inline]
    pub(crate) fn note_allocation(&mut self) {
        self.counters.allocations += 1;
        let len = self.objects.len();
        if len > self.counters.peak_objects {
            self.counters.peak_objects = len;
        }
        let cap = self.objects.capacity();
        if cap > self.counters.peak_objects_capacity {
            self.counters.peak_objects_capacity = cap;
        }
    }

    /// Record the outcome of one collection. `threshold` is the budget the
    /// caller leaves behind for the next cycle.
    pub(crate) fn note_collection(
        &mut self,
        live: usize,
        dead: usize,
        fields_freed: usize,
        compacted: bool,
        threshold: usize,
    ) {
        self.counters.collections += 1;
        if compacted {
            self.counters.compactions += 1;
        }
        self.counters.live_after_last = live;
        self.counters.dead_after_last = dead;
        self.counters.fields_freed_last = fields_freed;
        self.counters.objects_after_last = self.objects.len();
        self.counters.threshold_after_last = threshold;
        let len = self.objects.len();
        if len > self.counters.peak_objects {
            self.counters.peak_objects = len;
        }
        let cap = self.objects.capacity();
        if cap > self.counters.peak_objects_capacity {
            self.counters.peak_objects_capacity = cap;
        }
        self.note_physical_peaks();
    }
}


impl Heap {
    /// Mark the object graph from backend-supplied roots. The runtime owns
    /// traversal of heap fields and sidecar edges; the execution backend owns
    /// stack, continuation, and host roots.
    pub(crate) fn mark_reachable(&self, roots: &[ObjectRef]) -> Vec<bool> {
        let __phase = gc_phase_enabled().then(std::time::Instant::now);
        let n = self.object_count();
        let mut live = vec![false; n];
        let mut work = roots.to_vec();
        // Exact native-facing semantic roots share this heap's tracer; no
        // auxiliary retained object storage and no untraced handle table.
        work.extend(self.canonical_roots.iter().filter_map(|slot| slot.object));
        while let Some(r) = work.pop() {
            if r.0 >= n || live[r.0] {
                continue;
            }
            live[r.0] = true;
            let mut visit = |o| work.push(o);
            self.visit_object_edges(r, &mut visit);
        }
        if let Some(t) = __phase {
            eprintln!("JX-GC-PHASE: mark={} us n={} roots={}", t.elapsed().as_micros(), n, roots.len());
        }
        live
    }

    /// Enumerate the strong heap edges owned by one object, independent of
    /// execution frames. All representations of a stored reference must use
    /// this routine when adding a new collector.
    ///
    /// This runs once per LIVE object per collection, so it is on the pause
    /// path for every allocation-heavy program. Two of the three side tables
    /// are keyed by object index and are usually empty for a workload that
    /// never uses them (`indexed_accessors`, `arguments_maps`), yet a bare
    /// `map.get(&idx)` still hashes and probes: they are now gated on the
    /// table's own `is_empty()`, which is one length read. The named-array
    /// flag is read from the `HeapObject` this function has already resolved
    /// instead of re-resolving the record through `array_named`, which cost a
    /// second generation-checked slot hop per object.
    fn visit_object_edges(&self, r: ObjectRef, visit: &mut impl FnMut(ObjectRef)) {
        let obj = self.get(r);
        for field in &obj.fields {
            field.visit_object_refs(visit);
        }
        if obj.flags & crate::runtime::object::ARRAY_NAMED_PROPERTIES != 0 {
            if let Some(entries) = self.array_named.get(&r.0) {
                for (_, descriptor) in entries {
                    for value in [&descriptor.value, &descriptor.get, &descriptor.set].into_iter().flatten() {
                        value.visit_object_refs(visit);
                    }
                }
            }
        }
        if !self.indexed_accessors.is_empty() {
            if let Some(pairs) = self.indexed_accessors.get(&r.0) {
                for pair in pairs.values() {
                    pair.get.visit_object_refs(visit);
                    pair.set.visit_object_refs(visit);
                }
            }
        }
        if !self.arguments_maps.is_empty() {
            if let Some(map) = self.arguments_maps.get(&r.0) {
                visit(map.env);
            }
        }
        if let Some(proto) = crate::runtime::object::proto_of(obj) {
            visit(proto);
        }
    }

    /// Field-vector slots held by live vs dead objects, from one liveness
    /// mask. Used by the env-gated collection log to split retained field
    /// capacity into "still reachable" and "sweep will free it".
    ///
    /// C2 (2026-12-24, measured 168 ms = 1.8 % of wall, ungated): this walk
    /// resolves EVERY arena slot — live and dead — through `object_at`, which
    /// for a GC-backed ordinary object is a generation-checked slot hop into
    /// the native collector, purely to fill two counters. The only reader is
    /// `log_collection`, the `JX_GC_STATS=1` diagnostics line: nothing in
    /// collection admission, marking, compaction or sweeping consumes them.
    /// So the default path answers `(0, 0)` without touching the arena, and
    /// the walk runs exactly as before when the switch is on — the printed
    /// live/dead byte split therefore stays correct under `JX_GC_STATS=1`.
    pub(crate) fn field_slots_by_liveness(&self, live: &[bool]) -> (usize, usize) {
        if !gc_stats_enabled() {
            return (0, 0);
        }
        let __phase = gc_phase_enabled().then(std::time::Instant::now);
        let mut live_slots = 0usize;
        let mut dead_slots = 0usize;
        for (i, &is_live) in live.iter().enumerate() {
            let cap = self
                .object_at(ObjectRef(i))
                .map_or(0, |obj| obj.fields.capacity());
            if is_live {
                live_slots += cap;
            } else {
                dead_slots += cap;
            }
        }
        if let Some(t) = __phase {
            eprintln!("JX-GC-PHASE: field_slots={} us n={}", t.elapsed().as_micros(), live.len());
        }
        (live_slots, dead_slots)
    }

    /// Release dead field buffers and sidecars without changing object IDs.
    ///
    /// A dead GC-backed object's native handle is RELEASED here as well: the
    /// handle table is otherwise append-only on this path, so every object a
    /// long-lived heap ever allocated stayed pinned as a physical root (the
    /// collector could never reclaim the payload, and the table's high-water
    /// mark grew with the allocation count instead of the live set). A
    /// released handle fails closed on every later resolve, so a stale
    /// semantic slot can never reach the payload again.
    pub(crate) fn sweep_dead_fields(&mut self, live: &[bool]) -> usize {
        let __phase = gc_phase_enabled().then(std::time::Instant::now);
        let mut freed = 0;
        for i in 0..self.object_count() {
            if live.get(i).copied().unwrap_or(false) {
                continue;
            }
            match self.objects[i] {
                PhysicalObjectSlot::Legacy(index) => {
                    let obj = &mut self.legacy_objects[index as usize];
                    freed += obj.fields.capacity();
                    // Park the buffer for the next allocation instead of handing it
                    // straight back to the platform allocator: the next object of
                    // this shape wants exactly this capacity, and the sweep releases
                    // them all in one burst.
                    let dead = std::mem::replace(&mut obj.fields, Vec::new());
                    self.recycle_field_buffer(dead);
                }
                PhysicalObjectSlot::Gc { slot, generation } => {
                    let handle = self.native.as_ref()
                        .and_then(|native| native.gc().handle_for_slot(slot, generation));
                    let mut dead = Vec::new();
                    if let (Some(handle), Some(native)) = (handle, self.native.as_mut()) {
                        if let Some(raw) = native.resolve_native_handle(handle) {
                            let payload = unsafe {
                                &mut *(native.gc().slot_at(raw.as_ptr(), 0) as *mut HeapObject)
                            };
                            dead = std::mem::replace(&mut payload.fields, Vec::new());
                        }
                        let _ = native.release_native_handle(handle);
                    }
                    freed += dead.capacity();
                    self.recycle_field_buffer(dead);
                }
            }
            // Side-table entries are removed directly rather than through the
            // `clear_*` helpers: those also rewrite the record's flag bits, and
            // a dead GC-backed record's handle has just been released, so its
            // payload is unreachable. Nothing can observe the stale bits.
            //
            // Each of the four tables is usually empty for a workload that
            // never uses it, and this loop runs once per DEAD object (all of
            // them on a churn program), so the `is_empty()` guards turn four
            // hashes per dead object into four length reads.
            if !self.indexed_accessors.is_empty() { self.indexed_accessors.remove(&i); }
            if !self.array_named.is_empty() { self.array_named.remove(&i); }
            if !self.array_logical_lengths.is_empty() { self.array_logical_lengths.remove(&i); }
            if !self.arguments_maps.is_empty() { self.arguments_maps.remove(&i); }
        }
        if let Some(t) = __phase {
            eprintln!("JX-GC-PHASE: sweep={} us freed={}", t.elapsed().as_micros(), freed);
        }
        // Reclaim the released payloads now rather than at the next allocation
        // threshold: until the handles were released above the physical
        // nursery still rooted the dead batch, so the next minor cycle would
        // copy it as survivors. Same reasoning as `compact_live`.
        if let Some(native) = self.native.as_mut() {
            native.gc_mut().collect_nursery();
        }
        freed
    }

    /// Build a compacted heap and a complete old-to-new object-index map.
    /// Keep the original heap unchanged if a root or edge cannot be remapped.
    /// The backend must remap all external roots before installing the result.
    ///
    /// IN-PACE RELOCATION (2026-12-05): the compacted heap is assembled by
    /// MOVING the source heap's own tables, not by re-allocating every live
    /// object. The physical `GcHeap` owner, the shape table, the canonical
    /// root table and the field-buffer pool are taken over wholesale; the
    /// legacy family arena is compacted by swapping live records down; and a
    /// GC-backed ordinary object is NOT re-allocated at all — its `GcHandle`
    /// is carried into the compacted table, so the payload never moves and
    /// only its semantic `ObjectRef` edges are rewritten in place. The old
    /// design rebuilt the whole arena (a fresh `GcHeap` per cycle, one
    /// physical allocation plus one field-vector clone per live object),
    /// which measured ~12 µs per live object — a 136× pause multiplier over
    /// the trace at live=51 k.
    ///
    /// Soundness: every fallible check runs BEFORE the first mutation, so the
    /// fail-closed path (`None`, caller sweeps instead) still sees an intact
    /// source heap. After a successful relocation the source heap is consumed
    /// — its live payloads now live in the compacted heap and its dead
    /// buffers were recycled — and the caller installs the result immediately.
    /// Physical identity is preserved across semantic relocation: a
    /// `GcHandle` for a surviving object still resolves, because the handle
    /// indirection is exactly what absorbs the semantic move.
    pub(crate) fn compact_live(
        &mut self,
        live: &[bool],
        roots: &[ObjectRef],
    ) -> Option<(Self, Vec<usize>)> {
        use crate::runtime::object::{proto_of, set_proto_link};
        let __phase = gc_phase_enabled().then(std::time::Instant::now);
        let n = self.object_count();
        // Fail-closed validation, before any mutation: every root and every
        // canonical root must name a live object in THIS heap.
        if live.len() != n || roots.iter().any(|r| r.0 >= n || !live[r.0])
            || self.canonical_roots.iter().filter_map(|slot| slot.object)
                .any(|r| r.0 >= n || !live[r.0])
        {
            return None;
        }
        let next_epoch = self.relocation_epoch.checked_add(1)?;

        // ---- Pass 1: destination indices and family counts (no allocation) ----
        let mut remap = vec![usize::MAX; n];
        let mut live_count = 0usize;
        let mut live_legacy = 0usize;
        let mut live_physical = 0usize;
        for (i, &keep) in live.iter().enumerate() {
            if !keep { continue; }
            remap[i] = live_count;
            live_count += 1;
            match self.objects[i] {
                PhysicalObjectSlot::Legacy(_) => live_legacy += 1,
                PhysicalObjectSlot::Gc { .. } => live_physical += 1,
            }
        }

        // ---- Pass 1.5: validate every edge of every live object ----
        // The mark mask already proves reachability, but this relocation
        // rewrites edges IN PLACE: a dangling reference discovered midway
        // would leave the heap half-relocated with no way back. Validate
        // first so `None` still means "the source heap is untouched".
        for (i, &keep) in live.iter().enumerate() {
            if !keep { continue; }
            let mut reachable = true;
            self.visit_object_edges(ObjectRef(i), &mut |o| {
                reachable &= o.0 < n && live[o.0];
            });
            if !reachable { return None; }
        }

        // ---- Assemble the compacted heap by TAKING OVER the source's tables ----
        // The native collector is taken over only AFTER the dead records are
        // reclaimed below: releasing their handles still needs the source's
        // owner, and pass 3 reads the source's side tables directly (never
        // through a payload resolution).
        let mut fresh = Self::new();
        fresh.owner_id = self.owner_id;
        fresh.relocation_epoch = next_epoch;
        // Strong roots are metadata; their targets are remapped below.
        fresh.canonical_roots = std::mem::take(&mut self.canonical_roots);
        fresh.free_canonical_roots = std::mem::take(&mut self.free_canonical_roots);
        // Shape descriptors are immutable and their IDs stay stable, so the
        // table moves instead of being cloned per cycle.
        fresh.shapes = std::mem::take(&mut self.shapes);
        fresh.next_shape_id = self.next_shape_id;
        fresh.shape_index = self.shape_index.take();
        // The retention accounting describes the table just taken over, so it
        // travels with it: resetting it to zero would blind the budget and let
        // descriptor storage grow without bound after a compaction.
        fresh.shape_retained_bytes = self.shape_retained_bytes;
        fresh.shape_retain_budget = self.shape_retain_budget;
        // The in-flight shield travels with the table: a compaction can run
        // between an intern and the attach, and losing the shield there would
        // re-open exactly the window [`SHAPE_HANDOUT_SHIELD`] closes.
        fresh.shape_handouts = self.shape_handouts;
        fresh.shape_handout_next = self.shape_handout_next;
        fresh.collection_threshold = self.collection_threshold;
        // The adaptive admission floor is heap policy, not per-cycle state:
        // losing it here would reset the batch to `FIRST_COLLECTION_AT` after
        // every compaction and undo the whole point of the floor.
        fresh.budget_floor = self.budget_floor;
        fresh.budget_live_basis = self.budget_live_basis;
        fresh.batch_ceiling = self.batch_ceiling;
        // This heap is about to be dropped with a counter snapshot that is a
        // strict prefix of the compacted heap's: the successor owns the run's
        // end-of-run summary, and the predecessor must not print one (nor pay
        // for it) from inside the relocation that is replacing it.
        fresh.report_summary_on_drop = self.report_summary_on_drop;
        // Diagnostic counters describe the heap's identity, which compaction
        // preserves; carry them so a long run's peak/oscillation is visible
        // instead of resetting to the latest generation.
        fresh.counters = self.counters.clone();
        // The recycle pool is deliberately NOT carried over: pass 2 below
        // refills it from this cycle's dead buffers (the same hand-off the
        // rebuild design performed), and dropping the old pool releases its
        // bounded retention to the allocator instead of pinning it for the
        // rest of the run.
        fresh.try_reserve_objects(live_count).ok()?;

        // ---- Pass 2: reclaim the dead ----
        // Dead records first, while the source heap still owns its native
        // collector: their field buffers are parked in the compacted heap's
        // recycle pool and their native handles are RELEASED, so the physical
        // collector can reclaim the payload and the handle table's slots
        // return to its free list instead of growing without bound.
        for i in 0..n {
            if live[i] { continue; }
            match self.objects[i] {
                PhysicalObjectSlot::Legacy(index) => {
                    let dead = std::mem::replace(
                        &mut self.legacy_objects[index as usize].fields, Vec::new());
                    fresh.recycle_field_buffer(dead);
                }
                PhysicalObjectSlot::Gc { slot, generation } => {
                    let Some(native) = self.native.as_mut() else { continue };
                    let Some(handle) = native.gc().handle_for_slot(slot, generation) else {
                        // Already released: nothing to reclaim, and the slot
                        // fails closed on every later resolve anyway.
                        continue;
                    };
                    if let Some(raw) = native.resolve_native_handle(handle) {
                        let payload = unsafe {
                            &mut *(native.gc().slot_at(raw.as_ptr(), 0) as *mut HeapObject)
                        };
                        let dead = std::mem::replace(&mut payload.fields, Vec::new());
                        fresh.recycle_field_buffer(dead);
                    }
                    // A released handle fails closed on every later resolve,
                    // so a stale semantic slot can never reach the payload.
                    let _ = native.release_native_handle(handle);
                }
            }
        }
        // The physical collector is reused, not rebuilt: a fresh `GcHeap`
        // per cycle cost a 288 MiB reservation (mmap+munmap) and a cold
        // nursery every compaction. Handles stay valid across the semantic
        // relocation, which is what the handle indirection exists for.
        fresh.native = self.native.take();
        // Legacy family: the live records move into an exactly-sized arena, so
        // the compaction releases the dead tail's capacity instead of merely
        // truncating a view of it. Legacy and semantic indices are allocated
        // in the same order, so the k-th live legacy record in semantic order
        // is the k-th in family order.
        fresh.legacy_objects.reserve(live_legacy);
        // Semantic index table, in new-index order. A live GC-backed object
        // keeps its handle: no re-allocation, no payload copy, no fresh
        // nursery to warm. The handle lives in the slot itself, so carrying it
        // is a plain struct copy — no second table to rebuild in step.
        let mut next_legacy = 0u32;
        let mut next_physical = 0usize;
        for (i, &keep) in live.iter().enumerate() {
            if !keep { continue; }
            match self.objects[i] {
                PhysicalObjectSlot::Legacy(index) => {
                    // Move the record (its field vector included); the source
                    // slot is left holding an empty placeholder that drops
                    // with the consumed heap.
                    let record = std::mem::replace(
                        &mut self.legacy_objects[index as usize],
                        HeapObject { shape_id: 0, flags: 0, aux: 0, fields: Vec::new(), identity: Default::default() },
                    );
                    fresh.legacy_objects.push(record);
                    fresh.objects.push(PhysicalObjectSlot::Legacy(next_legacy));
                    next_legacy += 1;
                }
                PhysicalObjectSlot::Gc { slot, generation } => {
                    fresh.objects.push(PhysicalObjectSlot::Gc { slot, generation });
                    next_physical += 1;
                }
            }
        }
        fresh.physical_count = next_physical;
        debug_assert_eq!(fresh.objects.len(), live_count);
        debug_assert_eq!(fresh.legacy_objects.len(), live_legacy);
        debug_assert_eq!(fresh.physical_count, live_physical);

        // ---- Pass 3: rewrite every live object's edges in place ----
        // The source's side tables are read DIRECTLY by index, never through
        // `array_length_override`/`array_named`: those resolve the record's
        // payload to test a flag bit, and the native owner now lives in
        // `fresh`. The maps and the flag bits are written together, so a map
        // entry exists exactly when the flag is set.
        for (i, &keep) in live.iter().enumerate() {
            if !keep { continue; }
            let source = ObjectRef(i);
            let target = ObjectRef(remap[i]);
            {
                let obj = fresh.get_mut(target);
                for field in &mut obj.fields {
                    if !field.remap_object_refs(&remap) { return None; }
                }
                let proto = match proto_of(obj) {
                    Some(p) => {
                        let next = *remap.get(p.0)?;
                        if next == usize::MAX { return None; }
                        Some(ObjectRef(next))
                    }
                    None => None,
                };
                set_proto_link(obj, proto);
            }
            if let Some(len) = self.array_logical_lengths.get(&i).copied() {
                fresh.set_array_logical_length(target, len);
            }
            if let Some(entries) = self.array_named.get(&i) {
                for (key, descriptor) in entries {
                    let mut d = descriptor.clone();
                    for value in [&mut d.value, &mut d.get, &mut d.set].into_iter().flatten() {
                        if !value.remap_object_refs(&remap) { return None; }
                    }
                    fresh.set_array_named_property(target, key.clone(), d);
                }
            }
            if let Some(map) = self.arguments_map(source) {
                let mut map = map.clone();
                let next = *remap.get(map.env.0)?;
                if next == usize::MAX { return None; }
                map.env = ObjectRef(next);
                fresh.set_arguments_map(target, map);
            }
            if let Some(pairs) = self.indexed_accessors(source) {
                for (&index, pair) in pairs {
                    let mut pair = pair.clone();
                    if !pair.get.remap_object_refs(&remap) || !pair.set.remap_object_refs(&remap) {
                        return None;
                    }
                    fresh.set_indexed_accessor(target, index, pair);
                }
            }
        }
        // All strong handles must now point into the compacted, sole
        // semantic object store. Fail the plan if any retained target was lost.
        for slot in &mut fresh.canonical_roots {
            if let Some(old) = slot.object {
                let next = *remap.get(old.0)?;
                if next == usize::MAX { return None; }
                slot.object = Some(ObjectRef(next));
            }
        }
        // Reclaim the released payloads NOW instead of at the next allocation
        // threshold. Until the handles were released above, the physical
        // nursery still rooted the dead batch, so the next minor cycle would
        // have copied it as survivors — retaining ~1 MiB of nursery pages per
        // semispace and paying for the copy on every cycle. The handle
        // indirection makes this safe: semantic roots name handle values, not
        // addresses, so a physical move is invisible to the relocated arena.
        if let Some(native) = fresh.native.as_mut() {
            native.gc_mut().collect_nursery();
        }
        if let Some(t) = __phase {
            eprintln!(
                "JX-GC-PHASE: compact={} us n={} live={} (legacy={} physical={})",
                t.elapsed().as_micros(),
                n,
                live_count,
                live_legacy,
                live_physical,
            );
        }
        // Point of no return: the source heap is about to be consumed and
        // dropped, so it must not print an end-of-run summary for a counter
        // snapshot that is only a prefix of the compacted heap's.
        self.report_summary_on_drop = false;
        Some((fresh, remap))
    }
}

#[cfg(test)]
mod canonical_collection_tests {
    use super::*;
    use crate::runtime::object::{PropertyDesc, proto_of, set_proto_link};
    use crate::vm::fast_hash::attr_key;

    /// `AttrTable::has_rows_for` must answer exactly the whole-table scan the
    /// dense `splice`/`sort` guards used to run — including for an object whose
    /// only row is an accessor or a `length` attribute — and it must re-read
    /// the table after every mutation.
    #[test]
    fn has_rows_for_is_the_scan_and_follows_mutations() {
        let mut attrs = AttrTable::default();
        assert!(!attrs.has_rows_for(7), "an empty table has no rows for anyone");
        attrs.insert((7, "value".to_owned()), (false, true, false));
        attrs.insert((8, "length".to_owned()), (false, false, false));
        attrs.insert((8, "«get»3".to_owned()), (true, true, false));
        assert!(attrs.has_rows_for(7));
        assert!(attrs.has_rows_for(8), "accessor and length rows are rows");
        assert!(!attrs.has_rows_for(9));
        // Every answer equals the scan the call sites used to run.
        for object in 6..10 {
            assert_eq!(
                attrs.has_rows_for(object),
                attrs.keys().any(|(id, _)| *id == object),
                "object {object}: memoised answer must equal the scan"
            );
        }
        // A repeated query is answered from the memo — and is still the scan's
        // answer.
        assert!(attrs.has_rows_for(8));
        assert_eq!(attrs.has_rows_for(8), attrs.keys().any(|(id, _)| *id == 8));
        // Removing the last row of an object flips the answer; the mutable
        // borrow that performs the removal moves the epoch, so no stale "true"
        // can survive it.
        attrs.remove(&(7, "value".to_owned()));
        assert!(!attrs.has_rows_for(7), "a removed row is not a row");
        attrs.remove(&(8, "length".to_owned()));
        assert!(attrs.has_rows_for(8), "the accessor row is still there");
        attrs.remove(&(8, "«get»3".to_owned()));
        assert!(!attrs.has_rows_for(8));
        attrs.insert((8, "again".to_owned()), (true, true, true));
        assert!(attrs.has_rows_for(8));
    }

    /// A sweep (`retain_live`) frees dead rows *without* bumping the epoch, so
    /// it must drop the row-scan memo: a cached "has rows" would otherwise
    /// outlive the only row that made it true.
    #[test]
    fn has_rows_for_is_invalidated_by_a_sweep_that_keeps_the_epoch() {
        let mut attrs = AttrTable::default();
        attrs.insert((4, "dead".to_owned()), (true, true, true));
        attrs.insert((5, "live".to_owned()), (true, true, true));
        let epoch_before = attrs.epoch();
        assert!(attrs.has_rows_for(4));
        assert!(attrs.has_rows_for(5));
        attrs.retain_live(|idx| idx == 5);
        assert_eq!(attrs.epoch(), epoch_before, "a sweep does not move the epoch");
        assert!(!attrs.has_rows_for(4), "the swept object has no rows left");
        assert!(attrs.has_rows_for(5));
    }

    /// Serialises the two tests that read or write the gate flag, so a
    /// parallel `cargo test --lib` run cannot observe the other test's
    /// temporary "gate off".
    static GATE_FLAG_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Restores the gate to its default (on) even if the test panics.
    struct RestoreGate;
    impl Drop for RestoreGate {
        fn drop(&mut self) {
            ATTR_GATE_ENABLED.store(1, Ordering::Relaxed);
        }
    }

    /// The row-index gate in `AttrTable::get` is a pure accelerator: for a
    /// table holding a row of *every* kind (data descriptor, `length`
    /// override, accessor marker, indexed descriptor, empty and over-long
    /// keys), `get` must answer exactly what the plain map answers for every
    /// `(object, key)` — including every miss an object with no rows gives —
    /// and it must keep doing so with the gate forced off, i.e. the flag is
    /// neutral.
    #[test]
    fn get_row_gate_answers_exactly_the_map_and_the_flag_is_neutral() {
        let _guard = GATE_FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _restore = RestoreGate;
        let keys = ["value", "length", "«get»3", "«set»3", "", "3", "nope", "probe"];
        let long: String = "k".repeat(40); // longer than the memo's inline key
        let mut grid: Vec<&str> = keys.to_vec();
        grid.push(long.as_str());

        let mut attrs = AttrTable::default();
        attrs.insert((7, "value".to_owned()), (false, true, false));
        attrs.insert((8, "length".to_owned()), (false, false, false));
        attrs.insert((8, "«get»3".to_owned()), (true, true, false));
        attrs.insert((9, "«set»3".to_owned()), (false, true, true));
        attrs.insert((10, "3".to_owned()), (true, false, true));
        attrs.insert((11, String::new()), (true, true, true));
        attrs.insert((12, long.clone()), (false, true, true));

        // The gate must be *asked* the question it claims to answer: the
        // same one the plain map answers, over an object grid that covers
        // both sides of every row's object id.
        let check = |attrs: &AttrTable, when: &str| {
            for object in 0..16usize {
                for key in grid.iter() {
                    let gated = attrs.get(&attr_key(object, key)).copied();
                    let plain = (&**attrs).get(&attr_key(object, key)).copied();
                    assert_eq!(
                        gated, plain,
                        "{when}: gate diverged from the map at object {object} key {key:?}"
                    );
                }
            }
        };
        check(&attrs, "gate on");

        // Flag neutrality, in one process: the gate-off path is the old
        // memo + probe path and cannot change an answer.
        ATTR_GATE_ENABLED.store(0, Ordering::Relaxed);
        check(&attrs, "gate off");
        // A row added while the gate is off is seen immediately by the (now
        // row-less) object, and is still seen once the gate is back on.
        attrs.insert((13, "probe".to_owned()), (false, false, true));
        ATTR_GATE_ENABLED.store(1, Ordering::Relaxed);
        check(&attrs, "gate on again");
        assert_eq!(attrs.get(&attr_key(13, "probe")).copied(), Some((false, false, true)));

        // A sweep keeps the epoch and removes the only row of object 7: the
        // gate must not keep saying "no rows for this object's misses" for an
        // object that now *gained* a row, nor "has rows" for the swept one.
        attrs.retain_live(|idx| idx != 7);
        check(&attrs, "after sweep");
        attrs.insert((7, "value".to_owned()), (true, true, true));
        check(&attrs, "after re-adding the swept row");
        assert_eq!(attrs.get(&attr_key(7, "value")).copied(), Some((true, true, true)));
    }

    /// The gate must actually short-circuit (debug builds expose the count,
    /// since the gate is otherwise semantically invisible): a receiver with no
    /// row is answered by the gate, a receiver with a row never is.
    #[test]
    fn get_row_gate_fires_only_for_a_receiver_with_no_row() {
        if !cfg!(debug_assertions) {
            return;
        }
        let _guard = GATE_FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        ATTR_GATE_ENABLED.store(1, Ordering::Relaxed);
        let mut attrs = AttrTable::default();
        attrs.insert((20, "value".to_owned()), (false, true, false));

        let before = attr_gate_hit_count();
        assert_eq!(attrs.get(&attr_key(21, "value")), None);
        assert!(
            attr_gate_hit_count() > before,
            "a row-less receiver must be answered by the gate, not by the map"
        );

        let before = attr_gate_hit_count();
        assert_eq!(attrs.get(&attr_key(20, "value")).copied(), Some((false, true, false)));
        assert_eq!(
            attr_gate_hit_count(),
            before,
            "a receiver with a row must take the unchanged probe path"
        );
        let before = attr_gate_hit_count();
        assert_eq!(attrs.get(&attr_key(20, "other")), None);
        assert_eq!(
            attr_gate_hit_count(),
            before,
            "a miss on a receiver that *has* rows is a real probe, never a gate hit"
        );
    }

    /// Above the row budget the gate steps aside: `get` answers exactly what
    /// the map answers (it just takes the probe path) and the gate does not
    /// fire, so a huge churning table can never pay a rebuild per probe.
    #[test]
    fn gate_steps_aside_above_the_row_budget() {
        let _guard = GATE_FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _restore = RestoreGate;
        let mut attrs = AttrTable::default();
        let n = ATTR_ROW_GATE_MAX_ROWS + 8;
        for i in 0..n {
            attrs.insert((i, "value".to_owned()), (false, true, false));
        }
        assert!(attrs.len() > ATTR_ROW_GATE_MAX_ROWS);
        let map: &AttrMap = &attrs; // the plain map, bypassing the gate
        for object in [0usize, 1, n - 1, n, n + 100] {
            for key in ["value", "nope"] {
                assert_eq!(
                    attrs.get(&attr_key(object, key)).copied(),
                    map.get(&attr_key(object, key)).copied(),
                    "over budget: object {object} key {key:?}"
                );
            }
        }
        #[cfg(debug_assertions)]
        {
            let before = attr_gate_hit_count();
            assert_eq!(attrs.get(&attr_key(n + 100, "value")), None);
            assert_eq!(
                attr_gate_hit_count(),
                before,
                "over the row budget the gate must step aside"
            );
        }
    }

    /// A rebuild clears exactly the words the previous build filled and
    /// nothing else, so no bit can survive its row. Sparse object ids put the
    /// rows in different words with gaps between them, which is where a
    /// bookkeeping mistake would show up.
    #[test]
    fn rebuild_clears_exactly_the_words_it_set() {
        let _guard = GATE_FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _restore = RestoreGate;
        let mut attrs = AttrTable::default();
        attrs.insert((3, "a".to_owned()), (false, true, false));
        attrs.insert((500, "b".to_owned()), (true, false, true));
        assert!(attrs.has_rows_for(3));
        assert!(attrs.has_rows_for(500));
        assert!(!attrs.has_rows_for(499), "another bit in the same word");
        assert!(!attrs.has_rows_for(64));
        attrs.remove(&(500, "b".to_owned()));
        assert!(!attrs.has_rows_for(500), "the cleared word must drop its bit");
        assert!(attrs.has_rows_for(3));
        // Reuse the same word for a different object.
        attrs.insert((510, "c".to_owned()), (true, true, true));
        assert!(attrs.has_rows_for(510));
        assert!(!attrs.has_rows_for(500));
        let map: &AttrMap = &attrs; // the plain map, bypassing the gate
        for object in [0usize, 3, 63, 64, 499, 500, 510, 511, 512] {
            for key in ["a", "b", "c", "zz"] {
                assert_eq!(
                    attrs.get(&attr_key(object, key)).copied(),
                    map.get(&attr_key(object, key)).copied(),
                    "sparse rebuild diverged at object {object} key {key:?}"
                );
            }
        }
    }

    #[test]
    fn canonical_heap_traces_and_compacts_all_owned_edges() {
        let mut heap = Heap::new();
        let shape = heap.create_shape("Object".into(), vec!["x".into()], vec![Type::JxValue], 0, ElemKind::PackedObject);
        let dead = heap.allocate(shape, 1);
        let root = heap.allocate(shape, 1);
        let field = heap.allocate(shape, 1);
        let proto = heap.allocate(shape, 0);
        let named = heap.allocate(shape, 0);
        let getter = heap.allocate(shape, 0);
        let setter = heap.allocate(shape, 0);
        let env = heap.allocate(shape, 1);
        heap.get_mut(root).fields[0] = Value::BuiltinMethod {
            receiver: Box::new(Value::Object(field)), method: "test".into(),
        };
        heap.get_mut(field).fields[0] = Value::Object(root);
        set_proto_link(heap.get_mut(root), Some(proto));
        heap.set_array_logical_length(root, 12);
        heap.set_array_named_property(root, "named".into(), PropertyDesc {
            value: Some(Value::Object(named)), ..Default::default()
        });
        heap.set_indexed_accessor(root, 3, IndexedAccessor {
            get: Value::Object(getter), set: Value::Object(setter),
        });
        heap.set_arguments_map(root, MappedArguments {
            env, names: [(0, "x".to_owned())].into_iter().collect(),
        });
        heap.get_mut(env).fields[0] = Value::Int(7);
        let live = heap.mark_reachable(&[root]);
        assert_eq!(live.iter().filter(|&&b| b).count(), 7);
        assert!(!live[dead.0]);
        // Snapshot before the relocation: a successful compaction CONSUMES the
        // source heap (its shape table moves into the compacted heap).
        let shape_count_before = heap.shape_count();
        let (fresh, remap) = heap.compact_live(&live, &[root]).expect("valid graph");
        let moved = |o: ObjectRef| ObjectRef(remap[o.0]);
        let new_root = moved(root);
        assert_eq!(fresh.object_count(), 7);
        assert_eq!(fresh.shape_count(), shape_count_before);
        assert_eq!(fresh.get(new_root).shape_id, shape);
        assert_eq!(fresh.get_shape(shape).unwrap().field_names, vec!["x"]);
        assert_eq!(fresh.get(new_root).fields[0], Value::BuiltinMethod {
            receiver: Box::new(Value::Object(moved(field))), method: "test".into(),
        });
        assert_eq!(fresh.get(moved(field)).fields[0], Value::Object(new_root));
        assert_eq!(proto_of(fresh.get(new_root)), Some(moved(proto)));
        assert_eq!(fresh.array_length(new_root), 12);
        assert_eq!(fresh.array_named_property(new_root, "named").unwrap().value,
                   Some(Value::Object(moved(named))));
        let pair = fresh.indexed_accessor(new_root, 3).unwrap();
        assert_eq!(pair.get, Value::Object(moved(getter)));
        assert_eq!(pair.set, Value::Object(moved(setter)));
        assert_eq!(fresh.arguments_map(new_root).unwrap().env, moved(env));
        assert_eq!(fresh.mapped_argument_value(new_root, "0"), Some(Value::Int(7)));
        assert_eq!(heap.object_count(), 8, "source is unchanged");
    }

    /// Batched retirement must retire exactly the shapes the immediate
    /// whole-arena scan would retire: the unique one, never the shared one.
    #[test]
    fn batched_shape_retire_matches_the_immediate_scan() {
        // The property-add path only queues a descriptor once its field list
        // is long enough for reclamation to be worth it (`SHAPE_RETIRE_MIN_FIELDS`
        // in `vm::ops_objects`).
        const BIG: usize = 32;
        let mut heap = Heap::new();
        // The pre-budget policy: release as soon as exclusivity is proven.
        heap.set_shape_retain_budget(0);
        let big = |h: &mut Heap, tag: &str| h.create_shape(
            format!("shape+{tag}"),
            (0..BIG).map(|i| format!("f{i}")).collect(),
            vec![Type::JxValue; BIG],
            0,
            ElemKind::PackedObject,
        );
        // A shape used by two objects is shared; a shape used by one is not.
        let shared = big(&mut heap, "shared");
        let unique = big(&mut heap, "unique");
        let owner_shared = heap.allocate(shared, BIG);
        let _other_shared = heap.allocate(shared, BIG);
        let owner_unique = heap.allocate(unique, BIG);
        // Ground truth, one shape at a time.
        assert!(heap.shape_has_other_user(shared, owner_shared));
        assert!(!heap.shape_has_other_user(unique, owner_unique));
        // The request is deferred, never answered inline.
        heap.request_shape_retire(shared, owner_shared);
        heap.request_shape_retire(unique, owner_unique);
        assert_eq!(heap.pending_shape_retire_len(), 2);
        assert!(heap.get_shape(unique).is_some_and(|s| !s.field_names.is_empty()));
        heap.flush_shape_retire();
        assert_eq!(heap.pending_shape_retire_len(), 0);
        assert!(
            heap.get_shape(shared).is_some_and(|s| s.field_names.len() == BIG),
            "a shape with two users must keep its field lists"
        );
        // Both owners still carry their shape here, and reclamation is licensed
        // *only* by the owner leaving it. Emptying `unique` now would strip the
        // fields of a live object, so the pass must forgo it — the safe answer
        // is "retain a descriptor that could have been dropped", never "drop a
        // descriptor a live object points at".
        assert!(
            heap.get_shape(unique).is_some_and(|s| s.field_names.len() == BIG),
            "a descriptor whose owner still carries it must never be emptied"
        );
        // The real transition sequence (`vm::ops_objects`): the owner leaves
        // the shape, then asks for retirement — now the batch must release
        // exactly the shape the immediate scan would.
        let moved_to = heap.create_shape(
            "shape+moved".into(),
            vec!["a".into()],
            vec![Type::JxValue],
            0,
            ElemKind::PackedObject,
        );
        heap.transition_shape(owner_unique, moved_to, 0);
        heap.request_shape_retire(unique, owner_unique);
        heap.flush_shape_retire();
        assert!(
            heap.get_shape(unique).is_some_and(|s| s.field_names.is_empty()),
            "a shape whose only user asked for retirement must be released"
        );
        // Releasing is idempotent: a second pass reclaims nothing more and
        // never touches the shared descriptor.
        heap.request_shape_retire(unique, owner_unique);
        heap.request_shape_retire(shared, owner_shared);
        heap.flush_shape_retire();
        assert!(heap.get_shape(shared).is_some_and(|s| s.field_names.len() == BIG));
    }

    /// An id `create_shape` handed back and its caller has not attached yet is
    /// IN FLIGHT: nothing in the object arena carries it, and because interning
    /// can return an OLD deduped id the newest-id guard does not cover it
    /// either. A retirement pass that runs inside that window (the property-add
    /// path asks for its predecessor's reclamation there) used to empty it, and
    /// the object then attached an empty field list and lost the names it had
    /// already defined — the shipped "877 of 1000 keys, every lookup wrong"
    /// bug. This test pins the shield directly, with the budget at zero so the
    /// reclamation pass retires everything it legally can on every flush.
    #[test]
    fn an_interned_id_awaiting_attach_is_never_reclaimed() {
        let mut heap = Heap::new();
        heap.set_shape_retain_budget(0);
        // Chain A: 300 descriptors, ids 1..=300.
        let chain_a = intern_chain(&mut heap, "k", 0, 300);
        let owner = heap.allocate(chain_a[0], 1);
        // Enough unrelated descriptors that chain A's ids fall outside the
        // newest-id guard (256), i.e. they are legally reclaimable again.
        let _unrelated = intern_chain(&mut heap, "x", 0, 300);
        let guard = heap
            .next_shape_id
            .saturating_sub(SHAPE_RECLAIM_NEWEST_GUARD);
        assert!(guard > 256, "the guard window must have moved past chain A");
        // The in-flight window of `shape_transition_add`: intern the child of a
        // long-since-built descriptor. `create_shape` dedups, so the id it
        // returns is the OLD one.
        let child_names: Vec<String> = (0..150).map(|i| format!("k{i}")).collect();
        let in_flight = heap.create_shape(
            "shape+k149".into(),
            child_names,
            vec![Type::JxValue; 150],
            0,
            ElemKind::PackedObject,
        );
        assert_eq!(
            in_flight, chain_a[149],
            "the intern must dedup onto the pre-existing descriptor"
        );
        assert!(
            in_flight < guard,
            "the in-flight id must be outside the newest-id guard for this test to bite"
        );
        // The reclamation pass, inside the window.
        heap.request_shape_retire(chain_a[0], owner);
        heap.flush_shape_retire_with_limit(1 << 20);
        assert!(
            !heap.shape_is_released(in_flight),
            "a descriptor handed to a caller that has not attached it must not be released"
        );
        assert_eq!(
            heap.get_shape(in_flight).map(|s| s.field_names.len()),
            Some(150),
            "the in-flight descriptor must keep its whole field list"
        );
        // ... and the same for the queued path: a candidate that is also in
        // flight is skipped, not emptied.
        let other = heap.allocate(chain_a[0], 1);
        heap.request_shape_retire(chain_a[149], other);
        let again = heap.create_shape(
            "shape+k149".into(),
            (0..150).map(|i| format!("k{i}")).collect(),
            vec![Type::JxValue; 150],
            0,
            ElemKind::PackedObject,
        );
        assert_eq!(again, in_flight);
        heap.flush_shape_retire_with_limit(1 << 20);
        assert!(
            !heap.shape_is_released(again),
            "a queued candidate that is currently in flight must not be released"
        );
    }

    /// Build `n` descriptors that each extend the previous one, returning their
    /// ids in field order. Shared by the in-flight tests.
    fn intern_chain(heap: &mut Heap, prefix: &str, start: usize, n: usize) -> Vec<u32> {
        let mut names: Vec<String> = (0..start).map(|i| format!("{prefix}{i}")).collect();
        let mut ids = Vec::with_capacity(n);
        for i in start..start + n {
            names.push(format!("{prefix}{i}"));
            ids.push(heap.create_shape(
                format!("shape+{prefix}{i}"),
                names.clone(),
                vec![Type::JxValue; names.len()],
                0,
                ElemKind::PackedObject,
            ));
        }
        ids
    }

    /// A shape requested by one of its two users is still shared: the pass
    /// sees the second user as the "other user" it is, not as another vote
    /// for reclamation.
    #[test]
    fn batched_shape_retire_counts_every_user_not_every_request() {
        let mut heap = Heap::new();
        let shape = heap.create_shape(
            "shape+dup".into(),
            vec!["a".into()], vec![Type::JxValue], 0, ElemKind::PackedObject,
        );
        let first = heap.allocate(shape, 1);
        let second = heap.allocate(shape, 1);
        heap.request_shape_retire(shape, first);
        heap.request_shape_retire(shape, second);
        assert_eq!(heap.pending_shape_retire_len(), 1, "duplicate requests collapse");
        heap.flush_shape_retire();
        assert!(
            heap.get_shape(shape).is_some_and(|s| !s.field_names.is_empty()),
            "two live users must keep the descriptor regardless of who asked"
        );
    }

    /// The batch is bounded, so a churning add/delete loop resolves the
    /// exclusivity proof on a cadence instead of once per addition.
    #[test]
    fn shape_retire_requests_flush_on_a_bounded_cadence() {
        let mut heap = Heap::new();
        heap.set_shape_retain_budget(0);
        let base = heap.create_shape(
            "shape+base".into(),
            vec!["a".into()], vec![Type::JxValue], 0, ElemKind::PackedObject,
        );
        let owner = heap.allocate(base, 1);
        let mut ids = Vec::new();
        for i in 0..SHAPE_RETIRE_BATCH * 2 {
            let id = heap.create_shape(
                format!("shape+{i}"), vec!["a".into(), format!("n{i}")],
                vec![Type::JxValue; 2], 0, ElemKind::PackedObject,
            );
            ids.push(id);
            // This caller does not attach the descriptor to anything, so it
            // settles the id immediately: the in-flight shield (see
            // `SHAPE_HANDOUT_SHIELD`) covers an id only until its caller either
            // attaches it or says it will not.
            heap.settle_shape(id);
            heap.request_shape_retire(id, owner);
            assert!(heap.pending_shape_retire_len() < SHAPE_RETIRE_BATCH);
        }
        // The queue is resolved a batch at a time, and the candidates queued
        // after the last full batch are still pending: the pass runs *before*
        // a candidate is queued, so that its owner has left the shape by the
        // time the candidate is resolved. One final flush drains the tail.
        assert!(heap.pending_shape_retire_len() > 0);
        heap.flush_shape_retire();
        // Every candidate was unique to `owner`, so both batches released them.
        assert!(ids.iter().all(|id| heap.get_shape(*id)
            .is_some_and(|s| s.field_names.is_empty())));
    }

    /// The arena-size policy: in a large arena a *narrow* descriptor is not
    /// worth an arena pass, and dropping it costs only its own field lists —
    /// the same candidate is reclaimed as soon as the arena fits.
    #[test]
    fn a_large_arena_forgoes_narrow_shape_reclamation_without_any_pass() {
        let mut heap = Heap::new();
        heap.set_shape_retain_budget(0);
        let filler = heap.create_shape(
            "Env".into(), Vec::new(), Vec::new(), 0, ElemKind::PackedObject);
        let narrow_a = heap.create_shape(
            "shape+a".into(), (0..40).map(|i| format!("n{i}")).collect(),
            vec![Type::JxValue; 40], 0, ElemKind::PackedObject);
        let narrow_b = heap.create_shape(
            "shape+b".into(), (0..40).map(|i| format!("n{i}")).collect(),
            vec![Type::JxValue; 40], 0, ElemKind::PackedObject);
        let owner_a = heap.allocate(narrow_a, 40);
        let owner_b = heap.allocate(narrow_b, 40);
        for _ in 0..8 {
            heap.allocate(filler, 0);
        }
        // Arena (10) is past the policy limit (4): the queue drains with NO
        // arena pass and the descriptor keeps its field lists.
        heap.request_shape_retire(narrow_a, owner_a);
        assert_eq!(heap.pending_shape_retire_len(), 1);
        heap.flush_shape_retire_with_limit(4);
        assert_eq!(heap.pending_shape_retire_len(), 0, "the queue is drained");
        assert!(
            heap.get_shape(narrow_a).is_some_and(|s| s.field_names.len() == 40),
            "a narrow descriptor in a large arena keeps its field lists"
        );
        // Same arena size, policy that admits the pass, but the owner still
        // carries the shape — the pass must forgo the candidate rather than
        // empty a descriptor a live object points at.
        heap.request_shape_retire(narrow_a, owner_a);
        heap.flush_shape_retire_with_limit(1 << 20);
        assert!(
            heap.get_shape(narrow_a).is_some_and(|s| s.field_names.len() == 40),
            "a descriptor whose owner still carries it keeps its field lists"
        );
        // Once the owner leaves the shape, the identical candidate is
        // reclaimed under the same policy.
        heap.transition_shape(owner_a, filler, 0);
        heap.request_shape_retire(narrow_a, owner_a);
        heap.flush_shape_retire_with_limit(1 << 20);
        assert!(
            heap.get_shape(narrow_a).is_some_and(|s| s.field_names.is_empty()),
            "the identical candidate is reclaimed once its owner has left"
        );
        // And a candidate whose owner left is reclaimed even in a large arena
        // when the policy admits the pass.
        heap.transition_shape(owner_b, filler, 0);
        heap.request_shape_retire(narrow_b, owner_b);
        heap.flush_shape_retire_with_limit(1 << 20);
        assert!(
            heap.get_shape(narrow_b).is_some_and(|s| s.field_names.is_empty()),
            "the identical candidate is reclaimed once the arena fits the policy"
        );
    }

    /// A wide descriptor releases hundreds of owned names, which is worth one
    /// bounded pass even when the arena is large.
    #[test]
    fn a_wide_descriptor_is_still_reclaimed_in_a_large_arena() {
        let mut heap = Heap::new();
        heap.set_shape_retain_budget(0);
        let filler = heap.create_shape(
            "Env".into(), Vec::new(), Vec::new(), 0, ElemKind::PackedObject);
        let wide = SHAPE_RETIRE_WIDE_FIELDS as usize;
        let shape = heap.create_shape(
            "shape+wide".into(), (0..wide).map(|i| format!("w{i}")).collect(),
            vec![Type::JxValue; wide], 0, ElemKind::PackedObject);
        let owner = heap.allocate(shape, wide);
        for _ in 0..8 {
            heap.allocate(filler, 0);
        }
        heap.request_shape_retire(shape, owner);
        heap.flush_shape_retire_with_limit(4);
        assert!(
            heap.get_shape(shape).is_some_and(|s| s.field_names.len() == wide),
            "a descriptor whose owner still carries it is never emptied"
        );
        heap.transition_shape(owner, filler, 0);
        heap.request_shape_retire(shape, owner);
        heap.flush_shape_retire_with_limit(4);
        assert!(
            heap.get_shape(shape).is_some_and(|s| s.field_names.is_empty()),
            "a wide descriptor is reclaimed even in a large arena"
        );
    }

    #[test]
    fn shape_interner_preserves_descriptor_identity_after_compaction() {
        let mut heap = Heap::new();
        let intern = |h: &mut Heap, i: usize| h.create_shape(
            "Object".into(), vec![format!("key{i}")], vec![Type::JxValue],
            0, ElemKind::PackedObject,
        );
        for i in 0..48 {
            assert_eq!(intern(&mut heap, i), i as u32 + 1);
        }
        assert!(heap.shape_index.is_some());
        for i in (0..48).rev() {
            assert_eq!(intern(&mut heap, i), i as u32 + 1);
        }
        let distinct = heap.create_shape(
            "Object".into(), vec!["key0".into()], vec![Type::Bool],
            0, ElemKind::PackedObject,
        );
        assert_eq!(distinct, 49);
        let different_flags = heap.create_shape(
            "Object".into(), vec!["key0".into()], vec![Type::JxValue],
            1, ElemKind::PackedObject,
        );
        assert_eq!(different_flags, 50);
        let root = heap.allocate(1, 1);
        let live = heap.mark_reachable(&[root]);
        let (mut fresh, _) = heap.compact_live(&live, &[root]).unwrap();
        assert_eq!(fresh.shape_count(), 50);
        assert_eq!(intern(&mut fresh, 47), 48);
        assert_eq!(intern(&mut fresh, 0), 1);
        assert_eq!(intern(&mut fresh, 48), 51);
        assert_eq!(fresh.extend_shape(1, "other"), 52);
        assert_eq!(fresh.extend_shape(1, "other"), 52);
    }

    #[test]
    fn deep_builtin_receiver_roots_are_iterative_and_relocatable() {
        // This deliberately exceeds the recursion depth considered safe for
        // root walkers; dismantle it iteratively to avoid recursive Drop.
        let mut v = Value::Object(ObjectRef(3));
        for _ in 0..20_000 {
            v = Value::BuiltinMethod { receiver: Box::new(v), method: String::new() };
        }
        let mut seen = Vec::new();
        v.visit_object_refs(&mut |o| seen.push(o));
        assert_eq!(seen, vec![ObjectRef(3)]);
        let remap = [usize::MAX, usize::MAX, usize::MAX, 9];
        assert!(v.remap_object_refs(&remap));
        seen.clear();
        v.visit_object_refs(&mut |o| seen.push(o));
        assert_eq!(seen, vec![ObjectRef(9)]);
        // A dead target must not be rewritten to the invalid sentinel.
        assert!(!v.remap_object_refs(&remap));
        while let Value::BuiltinMethod { receiver, .. } = &mut v {
            v = std::mem::replace(receiver.as_mut(), Value::Undefined);
        }
        assert_eq!(v, Value::Object(ObjectRef(9)));
    }

    /// A `BuiltinMethod` receiver is a heap reference like any other: a walker
    /// that pins/remaps only `Value::Object` slots leaves it dangling, and the
    /// object it names is freed or renumbered under it.
    #[test]
    fn a_bound_receiver_is_pinned_and_followed_across_a_compaction() {
        let mut heap = Heap::new();
        let shape = heap.create_shape(
            "Object".into(), vec!["n".into()], vec![Type::JxValue], 0, ElemKind::PackedObject);
        // Garbage first, so the receiver cannot already sit at the compaction's
        // destination index: a remap that did nothing would be invisible.
        for _ in 0..8 {
            heap.allocate(shape, 0);
        }
        let obj = heap.allocate(shape, 1);
        heap.get_mut(obj).fields[0] = Value::Int(7);
        let mut bound = Value::BuiltinMethod {
            receiver: Box::new(Value::Object(obj)),
            method: "ObjectProto.hasOwnProperty".into(),
        };

        let mut roots = Vec::new();
        let range = heap
            .pin_value_into(&bound, &mut roots)
            .expect("an ordinary object reference must pin");
        assert_eq!(range.len(), 1, "one receiver, one root");

        // The bound method is the ONLY root of the receiver: if the pin walker
        // skipped nested references, this mark would leave it dead.
        let no_roots: Vec<ObjectRef> = Vec::new();
        let live = heap.mark_reachable(&no_roots);
        assert!(live.get(obj.0).copied().unwrap_or(false), "the pin alone keeps the receiver live");

        let (mut fresh, remap) = heap.compact_live(&live, &no_roots).expect("valid graph");
        assert_ne!(remap[obj.0], obj.0, "the receiver must actually move");
        assert!(
            fresh.follow_value_pins(&mut bound, &roots[range.clone()]),
            "the pin resolves, so the follow must succeed"
        );
        match &bound {
            Value::BuiltinMethod { receiver, method } => {
                assert_eq!(method, "ObjectProto.hasOwnProperty", "the variant must survive the follow");
                let Value::Object(moved) = receiver.as_ref() else {
                    panic!("the receiver must stay an object, got {receiver:?}");
                };
                assert_eq!(moved.0, remap[obj.0], "the receiver moved with the heap");
                assert_eq!(fresh.get(*moved).fields[0], Value::Int(7), "same object, new index");
            }
            other => panic!("the bound method must stay a bound method, got {other:?}"),
        }
    }

    /// A pin that cannot be taken must leave the root table exactly as it was:
    /// a pin nobody follows is a retained object for the heap's lifetime.
    #[test]
    fn pin_value_into_fails_closed_and_leaks_no_root() {
        let mut heap = Heap::new();
        let before = heap.active_root_count();
        let mut roots = Vec::new();
        let dead = Value::BuiltinMethod {
            receiver: Box::new(Value::Object(ObjectRef(9999))),
            method: "ObjectProto.toString".into(),
        };
        assert!(heap.pin_value_into(&dead, &mut roots).is_none(), "a dead index must not pin");
        assert!(roots.is_empty(), "no root may be left behind");
        assert_eq!(heap.active_root_count(), before);
        // "No reference" is a fact, not a failure.
        let range = heap
            .pin_value_into(&Value::Int(1), &mut roots)
            .expect("a primitive pins nothing and still succeeds");
        assert!(range.is_empty());
        assert_eq!(heap.active_root_count(), before);
    }

    /// The two directions must agree: a value whose reference set does not
    /// match the pins taken for it is a decline, never a half-rewritten value.
    ///
    /// A `Value` embeds **at most one** reference (the receiver chain is
    /// linear — `visit_object_refs` visits one `ObjectRef` however deep the
    /// nesting), so the two mismatches are "the value lost the reference the
    /// pins were taken for" and "the pins were taken for a value that had
    /// none".
    #[test]
    fn follow_refuses_a_value_that_no_longer_matches_its_pins() {
        let mut heap = Heap::new();
        let shape = heap.create_shape(
            "Object".into(), vec!["n".into()], vec![Type::JxValue], 0, ElemKind::PackedObject);
        let one = heap.allocate(shape, 1);

        // One pin, and the value now carries no reference at all.
        let mut roots = Vec::new();
        let range = heap
            .pin_value_into(&Value::Object(one), &mut roots)
            .expect("a live object pins");
        let mut now_none = Value::Int(3);
        assert!(
            !heap.follow_value_pins(&mut now_none, &roots[range.clone()]),
            "a value with fewer references than pins cannot be followed"
        );
        assert_eq!(now_none, Value::Int(3), "a refused value is left untouched");

        // No pins, and the value now carries a reference.
        let mut empty_roots = Vec::new();
        let empty = heap
            .pin_value_into(&Value::Int(0), &mut empty_roots)
            .expect("a primitive pins nothing and still succeeds");
        assert!(empty.is_empty());
        let mut now_one = Value::BuiltinMethod {
            receiver: Box::new(Value::Object(one)),
            method: "m".into(),
        };
        assert!(
            !heap.follow_value_pins(&mut now_one, &empty_roots[empty]),
            "a value with more references than pins cannot be followed"
        );

        // The matching case succeeds, and the reference survives the follow.
        let mut still_one = Value::BuiltinMethod {
            receiver: Box::new(Value::Object(one)),
            method: "m".into(),
        };
        assert!(heap.follow_value_pins(&mut still_one, &roots[range]));
        assert_eq!(still_one.as_object(), None, "the bound method stays bound");
        let mut seen = Vec::new();
        still_one.visit_object_refs(&mut |o| seen.push(o));
        assert_eq!(seen, vec![one]);
    }

    /// The reference-free variants are reported as such, by name, so the audit
    /// of "which variants carry a heap reference" is executable.
    #[test]
    fn only_object_and_bound_receiver_carry_heap_references() {
        let mut heap = Heap::new();
        let shape = heap.create_shape(
            "Object".into(), vec!["n".into()], vec![Type::JxValue], 0, ElemKind::PackedObject);
        let o = heap.allocate(shape, 1);
        let mut carrying = 0;
        for v in [
            Value::Undefined,
            Value::Null,
            Value::Bool(true),
            Value::Int(1),
            Value::Float(1.5),
            Value::Number(2.5),
            Value::String(
                SharedString::from_units("ascii".encode_utf16().collect::<Vec<u16>>()).unwrap(),
            ),
            Value::Symbol(1),
            Value::Closure { func: 3, env: 0 },
            Value::TdzSentinel,
        ] {
            let mut n = 0;
            v.visit_object_refs(&mut |_| n += 1);
            assert_eq!(n, 0, "{v:?} must carry no heap reference");
        }
        let mut n = 0;
        Value::Object(o).visit_object_refs(&mut |_| n += 1);
        assert_eq!(n, 1);
        carrying += n;
        // Two nested wrappers, one reference, and it is mutable in place.
        let mut wrapped = Value::BuiltinMethod {
            receiver: Box::new(Value::BuiltinMethod {
                receiver: Box::new(Value::Object(o)),
                method: "inner".into(),
            }),
            method: "outer".into(),
        };
        let mut n = 0;
        wrapped.visit_object_refs(&mut |_| n += 1);
        assert_eq!(n, 1);
        carrying += n;
        assert!(wrapped.visit_object_refs_mut(|r| {
            assert_eq!(*r, o);
            r.0 = 7;
            true
        }));
        let mut after = Vec::new();
        wrapped.visit_object_refs(&mut |r| after.push(r));
        assert_eq!(after, vec![ObjectRef(7)], "the receiver inside the Box was rewritten");
        assert_eq!(carrying, 2);
    }

    #[test]
    fn wrapper_primitive_is_owned_by_its_heap_not_object_index() {
        let mut first = Heap::new();
        let boxed = first.create_shape(
            "NumberObj".into(), vec!["«prim»".into()], vec![], 0, ElemKind::PackedObject
        );
        let one = first.allocate(boxed, 1);
        first.get_mut(one).fields[0] = Value::Int(17);

        let mut other = Heap::new();
        let plain = other.create_shape(
            "Object".into(), vec!["«prim»".into()], vec![], 0, ElemKind::PackedObject
        );
        let same_index = other.allocate(plain, 1);
        other.get_mut(same_index).fields[0] = Value::Int(99);
        assert_eq!(one.0, same_index.0);
        assert_eq!(first.wrapped_primitive(one), Some(Value::Int(17)));
        assert_eq!(other.wrapped_primitive(same_index), None);
        assert_eq!(first.wrapped_primitive(ObjectRef(5)), None);

        let second_box = other.create_shape(
            "BooleanObj".into(), vec!["«prim»".into()], vec![], 0, ElemKind::PackedObject
        );
        let another = other.allocate(second_box, 1);
        other.get_mut(another).fields[0] = Value::Bool(false);
        assert_eq!(other.wrapped_primitive(another), Some(Value::Bool(false)));
        let live = first.mark_reachable(&[one]);
        let (compacted, remap) = first.compact_live(&live, &[one]).unwrap();
        assert_eq!(compacted.wrapped_primitive(ObjectRef(remap[one.0])), Some(Value::Int(17)));
    }

    #[test]
    fn collection_budget_is_local_and_survives_compaction() {
        let mut a = Heap::new();
        let mut b = Heap::new();
        a.set_collection_threshold_for_test(1);
        b.set_collection_threshold_for_test(2);
        let root_a = a.allocate(0, 0);
        b.allocate(0, 0);
        assert!(a.collection_due());
        assert!(!b.collection_due());
        let live = a.mark_reachable(&[root_a]);
        let (mut fresh, _) = a.compact_live(&live, &[root_a]).unwrap();
        assert!(fresh.collection_due());
        fresh.reset_collection_budget();
        assert!(!fresh.collection_due());
        b.allocate(0, 0);
        assert!(b.collection_due());
        assert!(a.collection_due());
    }

    /// A live set that stays small must stop costing a collection per constant
    /// batch: the admission floor doubles per cycle, bounded by the ceiling a
    /// large live set already gets, so retained arena memory stays bounded.
    #[test]
    fn adaptive_floor_grows_while_the_live_set_stays_small() {
        let mut heap = Heap::new();
        // A legacy-family shape, so the budget test never pays for the native
        // generational owner.
        let shape = heap.create_shape(
            "Env".into(), Vec::new(), Vec::new(), 0, ElemKind::PackedObject);
        for _ in 0..FIRST_COLLECTION_AT {
            heap.allocate(shape, 0);
        }
        let arena = heap.object_count();
        heap.counters.live_after_last = 106;
        heap.reset_collection_budget();
        let mut previous = heap.collection_threshold() - arena;
        assert_eq!(previous, FIRST_COLLECTION_AT,
            "the first measured cycle keeps the base batch");
        for _ in 0..8 {
            heap.counters.live_after_last = 106;
            heap.reset_collection_budget();
            let batch = heap.collection_threshold() - heap.object_count();
            assert!(batch >= previous,
                "a stable live set must never shrink the batch: {batch} < {previous}");
            assert!(batch <= MAX_COLLECTION_AT,
                "the batch may never exceed the ceiling: {batch}");
            previous = batch;
        }
        assert_eq!(previous, MAX_COLLECTION_AT,
            "a long-lived small live set reaches the same ceiling a large one may");
    }

    /// A live set that grows hands the floor back to its base, so the batch is
    /// sized from the live set again instead of from a live set that is gone.
    #[test]
    fn growing_live_set_returns_the_floor_to_its_base() {
        let mut heap = Heap::new();
        let shape = heap.create_shape(
            "Env".into(), Vec::new(), Vec::new(), 0, ElemKind::PackedObject);
        for _ in 0..FIRST_COLLECTION_AT {
            heap.allocate(shape, 0);
        }
        for _ in 0..6 {
            heap.counters.live_after_last = 106;
            heap.reset_collection_budget();
        }
        assert!(heap.collection_threshold() - heap.object_count() > FIRST_COLLECTION_AT);
        heap.counters.live_after_last = 4096;
        heap.reset_collection_budget();
        assert_eq!(heap.collection_threshold() - heap.object_count(),
            4096 * GC_BUDGET_LIVE_FACTOR,
            "a grown live set is measured again from its own size");
    }

    /// A live-dominated heap must stop paying a full trace every
    /// `MAX_COLLECTION_AT` allocations: while cycles reclaim essentially
    /// nothing the batch ceiling widens (bounded), and the first cycle that
    /// reclaims real garbage snaps it back to the tight constant.
    #[test]
    fn no_garbage_relaxation_widens_then_snaps_back() {
        let mut heap = Heap::new();
        let shape = heap.create_shape(
            "Env".into(), Vec::new(), Vec::new(), 0, ElemKind::PackedObject);
        for _ in 0..(MAX_COLLECTION_AT + 8) {
            heap.allocate(shape, 0);
        }
        heap.counters.live_after_last = heap.object_count();
        heap.counters.dead_after_last = 0;
        heap.reset_collection_budget();
        let mut previous = heap.collection_threshold() - heap.object_count();
        assert!(previous > MAX_COLLECTION_AT,
            "a live-dominated cycle may exceed the base ceiling: {previous}");
        for _ in 0..8 {
            heap.counters.live_after_last = heap.object_count();
            heap.counters.dead_after_last = 0;
            heap.reset_collection_budget();
            let batch = heap.collection_threshold() - heap.object_count();
            assert!(batch >= previous,
                "the ceiling must never shrink while live-dominated: {batch} < {previous}");
            assert!(batch <= GC_BUDGET_NO_GARBAGE_CEILING,
                "the batch may never exceed the relaxed ceiling: {batch}");
            previous = batch;
        }
        assert_eq!(previous, GC_BUDGET_NO_GARBAGE_CEILING,
            "a long live-dominated run reaches the relaxed ceiling");
        heap.counters.dead_after_last = MAX_COLLECTION_AT;
        heap.reset_collection_budget();
        let batch = heap.collection_threshold() - heap.object_count();
        assert!(batch <= MAX_COLLECTION_AT,
            "a garbage-reclaiming cycle must restore the tight ceiling: {batch}");
    }

    /// The budget must always admit a whole batch *beyond* the arena it
    /// inherited — including a sweep-only cycle, which leaves dead slots in
    /// the arena. Otherwise `collection_due()` is true on the very next step
    /// and the mutator never advances.
    #[test]
    fn admission_exceeds_the_arena_after_a_sweep_only_cycle() {
        let mut heap = Heap::new();
        let shape = heap.create_shape(
            "Env".into(), Vec::new(), Vec::new(), 0, ElemKind::PackedObject);
        for _ in 0..FIRST_COLLECTION_AT {
            heap.allocate(shape, 0);
        }
        assert!(heap.collection_due());
        heap.counters.live_after_last = 106;
        heap.reset_collection_budget();
        assert!(!heap.collection_due(),
            "the step right after a collection must not collect again");
        for _ in 0..FIRST_COLLECTION_AT {
            heap.allocate(shape, 0);
        }
        assert!(heap.collection_due(),
            "a whole batch must be admitted before the next collection");
    }

    /// The adaptive floor is heap policy, so a relocation must carry it into
    /// the surviving heap rather than resetting the batch to the base.
    #[test]
    fn compaction_carries_the_adaptive_floor_and_retires_the_old_summary() {
        let mut heap = Heap::new();
        let shape = heap.create_shape(
            "Env".into(), Vec::new(), Vec::new(), 0, ElemKind::PackedObject);
        let root = heap.allocate(shape, 0);
        heap.counters.live_after_last = 1;
        heap.reset_collection_budget();
        let floor_before = heap.budget_floor;
        assert!(floor_before >= FIRST_COLLECTION_AT);
        let live = heap.mark_reachable(&[root]);
        let (fresh, _) = heap.compact_live(&live, &[root]).unwrap();
        assert_eq!(fresh.budget_floor, floor_before,
            "the admission floor is heap policy and must survive relocation");
        assert!(fresh.report_summary_on_drop,
            "the surviving heap owns the end-of-run summary");
        assert!(!heap.report_summary_on_drop,
            "the heap being replaced must not print a prefix summary");
    }

    #[test]
    fn invalid_compaction_map_does_not_mutate_canonical_heap() {
        let mut heap = Heap::new();
        let shape = heap.create_shape(
            "Node".into(), vec!["edge".into()], vec![Type::JxValue],
            0, ElemKind::PackedObject,
        );
        let parent = heap.allocate(shape, 1);
        let child = heap.allocate(shape, 0);
        heap.get_mut(parent).fields[0] = Value::Object(child);
        heap.set_array_named_property(parent, "child".into(), PropertyDesc {
            value: Some(Value::Object(child)), ..Default::default()
        });
        let missing_child = [true, false];
        assert!(heap.compact_live(&missing_child, &[parent]).is_none(),
            "a live field targeting a dead slot must reject compaction");
        assert_eq!(heap.get(parent).fields[0], Value::Object(child));
        assert_eq!(heap.array_named_property(parent, "child").unwrap().value,
            Some(Value::Object(child)));
        assert_eq!(heap.object_count(), 2);
        let actual_live = heap.mark_reachable(&[parent]);
        assert_eq!(actual_live, [true, true]);
        assert!(heap.compact_live(&actual_live, &[ObjectRef(100_000)]).is_none(),
            "unknown roots must reject compaction before mutation");
        let (fresh, map) = heap.compact_live(&actual_live, &[parent])
            .expect("all reachable edges can be moved");
        assert_eq!(fresh.get(ObjectRef(map[parent.0])).fields[0],
            Value::Object(ObjectRef(map[child.0])));
        // A successful relocation CONSUMES the source heap: its live payloads
        // moved into `fresh` and its dead buffers were recycled, so the source
        // slot table survives only as a dropped husk. The fail-closed path
        // above is what must leave the source intact, and it does.
        assert_eq!(heap.object_count(), 2);
    }

    #[test]
    fn colliding_shape_hashes_never_alias_immutable_descriptors() {
        let mut heap = Heap::new();
        for i in 0..20 {
            heap.create_shape(
                "Node".into(), vec![format!("k{i}")], vec![Type::JxValue],
                0, ElemKind::PackedObject,
            );
        }
        use std::hash::BuildHasher;
        let key = ("Node", vec!["special".to_string()],
                   vec![Type::JxValue], 0u16, ElemKind::PackedObject);
        let digest = heap.shape_index.as_ref().unwrap().hasher().hash_one(&key);
        // Force the exact hash of the requested descriptor to point at a
        // different shape. Equality still has to win over hash equality (the
        // bucket holds a descriptor that is not equal, so the create must
        // not alias it — and must still find nothing equal in the table).
        heap.shape_index.as_mut().unwrap().insert(digest, vec![1]);
        let id = heap.create_shape(
            "Node".into(), vec!["special".into()], vec![Type::JxValue],
            0, ElemKind::PackedObject,
        );
        assert_eq!(id, 21);
        assert_eq!(heap.create_shape(
            "Node".into(), vec!["special".into()], vec![Type::JxValue],
            0, ElemKind::PackedObject,
        ), 21);
        assert_eq!(heap.get_shape(1).unwrap().field_names, vec!["k0"]);
        assert_eq!(heap.get_shape(21).unwrap().field_names, vec!["special"]);
    }

    #[test]
    fn seeded_heap_graphs_match_independent_reachability_oracle() {
        use std::collections::VecDeque;
        fn next(seed: &mut u64) -> u64 {
            // Deterministic, noncryptographic generator; the seed is fixed so
            // a failing graph is reproducible without a fuzzing harness.
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            *seed
        }
        fn scan(value: &Value, to: &mut VecDeque<usize>) {
            let mut v = value;
            loop {
                match v {
                    Value::Object(r) => { to.push_back(r.0); return; }
                    Value::BuiltinMethod { receiver, .. } => v = receiver,
                    _ => return,
                }
            }
        }
        for &count in &[8usize, 32, 128] {
            for seed_no in 1..=12u64 {
                let mut seed = seed_no.wrapping_mul(0x9e3779b97f4a7c15);
                let mut heap = Heap::new();
                let shape = heap.create_shape(
                    "FuzzNode".into(), vec!["x".into(), "y".into(), "z".into()],
                    vec![Type::JxValue; 3], 0, ElemKind::PackedObject,
                );
                let objects: Vec<ObjectRef> = (0..count).map(|_| heap.allocate(shape, 3)).collect();
                for &o in &objects {
                    let child = objects[next(&mut seed) as usize % count];
                    let other = objects[next(&mut seed) as usize % count];
                    heap.get_mut(o).fields[0] = Value::Object(child);
                    heap.get_mut(o).fields[1] = Value::BuiltinMethod {
                        receiver: Box::new(Value::Object(other)), method: "m".into(),
                    };
                    heap.get_mut(o).fields[2] = Value::Int(o.0 as i32);
                    if next(&mut seed) % 3 == 0 {
                        heap.set_array_named_property(o, "owned".into(), PropertyDesc {
                            value: Some(Value::Object(objects[next(&mut seed) as usize % count])),
                            get: Some(Value::Object(objects[next(&mut seed) as usize % count])),
                            ..Default::default()
                        });
                    }
                    if next(&mut seed) % 4 == 0 {
                        heap.set_indexed_accessor(o, 0, IndexedAccessor {
                            get: Value::Object(objects[next(&mut seed) as usize % count]),
                            set: Value::Object(objects[next(&mut seed) as usize % count]),
                        });
                    }
                    if next(&mut seed) % 5 == 0 {
                        heap.set_arguments_map(o, MappedArguments {
                            env: objects[next(&mut seed) as usize % count],
                            names: [(0, "x".to_owned())].into_iter().collect(),
                        });
                    }
                    if next(&mut seed) % 7 == 0 {
                        // GC is required to survive cycles, even though a JS
                        // [[SetPrototypeOf]] operation would reject one.
                        let p = objects[next(&mut seed) as usize % count];
                        set_proto_link(heap.get_mut(o), Some(p));
                    }
                }
                let roots = [
                    objects[next(&mut seed) as usize % count],
                    objects[next(&mut seed) as usize % count],
                ];
                let mut oracle = vec![false; count];
                let mut queue: VecDeque<usize> = roots.iter().map(|r| r.0).collect();
                while let Some(i) = queue.pop_front() {
                    if oracle[i] { continue; }
                    oracle[i] = true;
                    let o = ObjectRef(i);
                    let obj = heap.get(o);
                    for v in &obj.fields { scan(v, &mut queue); }
                    if let Some(props) = heap.array_named(o) {
                        for (_, d) in props {
                            for v in [&d.value, &d.get, &d.set].into_iter().flatten() {
                                scan(v, &mut queue);
                            }
                        }
                    }
                    if let Some(pairs) = heap.indexed_accessors(o) {
                        for pair in pairs.values() {
                            scan(&pair.get, &mut queue);
                            scan(&pair.set, &mut queue);
                        }
                    }
                    if let Some(m) = heap.arguments_map(o) {
                        queue.push_back(m.env.0);
                    }
                    if let Some(p) = proto_of(obj) {
                        queue.push_back(p.0);
                    }
                }
                let live = heap.mark_reachable(&roots);
                assert_eq!(live, oracle, "seed {seed_no}, count {count}");
                let shape_count_before = heap.shape_count();
                let (fresh, remap) = heap.compact_live(&live, &roots)
                    .unwrap_or_else(|| panic!("compaction failed: seed {seed_no}, count {count}"));
                let nlive = live.iter().filter(|&&b| b).count();
                assert_eq!(fresh.object_count(), nlive);
                assert_eq!(fresh.shape_count(), shape_count_before);
                let moved_roots: Vec<ObjectRef> = roots.iter().map(|r| ObjectRef(remap[r.0])).collect();
                let fresh_live = fresh.mark_reachable(&moved_roots);
                assert!(fresh_live.iter().all(|&b| b), "lost root edge after compaction");
                for (old, &was_live) in oracle.iter().enumerate() {
                    if !was_live {
                        assert_eq!(remap[old], usize::MAX);
                    } else {
                        let dst = fresh.get(ObjectRef(remap[old]));
                        assert_eq!(dst.shape_id, shape);
                        assert_eq!(dst.fields[2], Value::Int(old as i32));
                    }
                }
            }
        }
    }

    #[test]
    fn cyclic_graph_survives_sweep_and_compaction_with_live_handles() {
        // Agent D regression (2026-12-05): a cycle member reachable ONLY
        // through a live root's cycle must never be reclaimed. The collector
        // released dead records' native handles, so a missed mark surfaced as
        // "invalid or released object reference" on the surviving member.
        // This builds the exact shape of the JS repro: pairs a<->b with a
        // cycle, every 4th `a` retained by a live array, plus allocation
        // churn to force collections.
        let mut heap = Heap::new();
        let shape = heap.create_shape(
            "Object".into(), vec!["peer".into()], vec![Type::JxValue],
            0, ElemKind::PackedObject,
        );
        let array_shape = heap.create_shape(
            "Array".into(), vec![], vec![], 0, ElemKind::PackedObject,
        );
        let mut kept: Vec<ObjectRef> = Vec::new();
        for i in 0..64 {
            let a = heap.allocate(shape, 1);
            let b = heap.allocate(shape, 1);
            heap.get_mut(a).fields[0] = Value::Object(b);
            heap.get_mut(b).fields[0] = Value::Object(a); // the cycle
            if i % 4 == 0 { kept.push(a); }
        }
        for _ in 0..20_000 {
            let _ = heap.allocate(shape, 1); // short-lived garbage
        }
        let keep_array = heap.allocate_fields(
            array_shape,
            kept.iter().map(|o| Value::Object(*o)).collect(),
        );
        let live = heap.mark_reachable(&[keep_array]);
        // Every retained `a` AND its cycle partner `b` must be live.
        for &a in &kept {
            assert!(live[a.0], "retained cycle root must be live");
            let Value::Object(b) = heap.get(a).fields[0] else {
                panic!("cycle edge lost before the sweep");
            };
            assert!(live[b.0], "cycle member reachable only through the root must be live");
        }
        // The sweep releases DEAD handles; the live cycle members must still
        // resolve — this is the exact panic Agent D reported.
        heap.sweep_dead_fields(&live);
        for &a in &kept {
            let b = match heap.get(a).fields[0] { Value::Object(b) => b, _ => unreachable!() };
            assert!(heap.object_at(a).is_some(), "live cycle root keeps its handle");
            assert!(heap.object_at(b).is_some(), "live cycle member keeps its handle");
            assert!(matches!(heap.get(b).fields[0], Value::Object(x) if x == a),
                "the cycle is intact after the sweep");
        }
        // Compaction relocates the cycle; both edges must be remapped.
        let (fresh, remap) = heap.compact_live(&live, &[keep_array])
            .expect("a fully live cycle graph must compact");
        for &a in &kept {
            let new_a = ObjectRef(remap[a.0]);
            // The compacted heap's field values are ALREADY new indices.
            let Value::Object(new_b) = fresh.get(new_a).fields[0] else {
                panic!("cycle edge lost in compaction");
            };
            assert!(matches!(fresh.get(new_b).fields[0], Value::Object(x) if x == new_a),
                "the cycle is intact after compaction");
            assert!(fresh.object_at(new_a).is_some());
            assert!(fresh.object_at(new_b).is_some());
        }
        // A dead record has no destination in the compacted heap.
        if let Some(dead) = (0..live.len()).find(|&i| !live[i]) {
            assert_eq!(remap[dead], usize::MAX, "a dead record has no destination");
        }
    }

    #[test]
    fn canonical_sweep_preserves_live_data_and_shape_ids() {
        let mut heap = Heap::new();
        let shape = heap.create_shape("Object".into(), vec![], vec![], 0, ElemKind::PackedObject);
        let dead = heap.allocate(shape, 4);
        let root = heap.allocate(shape, 1);
        heap.get_mut(root).fields[0] = Value::String("live".into());
        let live = heap.mark_reachable(&[root]);
        assert_eq!(heap.sweep_dead_fields(&live), 4);
        // The dead record's native handle is released by the sweep, so the
        // record is unreachable — a stale semantic slot can never read the
        // reclaimed payload again.
        assert!(heap.object_at(dead).is_none(), "released handle fails closed");
        assert_eq!(heap.get(root).fields[0], Value::String("live".into()));
        assert_eq!(heap.get(root).shape_id, shape);
        assert_eq!(heap.object_count(), 2);
    }
}


impl Drop for Heap {
    fn drop(&mut self) {
        let __phase = gc_phase_enabled().then(std::time::Instant::now);
        if let Some(native) = &mut self.native {
            let __handles = gc_phase_enabled().then(std::time::Instant::now);
            for i in 0..self.objects.len() {
                let PhysicalObjectSlot::Gc { slot, generation } = self.objects[i] else {
                    continue;
                };
                let Some(handle) = native.gc().handle_for_slot(slot, generation) else {
                    continue;
                };
                if let Some(current) = native.resolve_native_handle(handle) {
                    unsafe {
                        std::ptr::drop_in_place(
                            native.gc().slot_at(current.as_ptr(), 0) as *mut HeapObject);
                    }
                    // Every physical owner is dropped exactly once. The GC
                    // handle table does not own duplicate semantic payloads.
                    let _ = native.release_native_handle(handle);
                }
            }
            if let Some(h) = __handles {
                eprintln!("JX-GC-PHASE: drop_handles={} us handles={}", h.elapsed().as_micros(), self.physical_count);
            }
        }
        if let Some(t) = __phase {
            eprintln!("JX-GC-PHASE: heap_drop={} us", t.elapsed().as_micros());
        }
        if gc_stats_enabled() && self.report_summary_on_drop {
            self.note_physical_peaks();
            let capacity = self.retained_capacity();
            let native = self.native_footprint();
            let counters = self.gc_counters();
            eprintln!(
                "JX-GC-SUMMARY: allocations={} collections={} compactions={} \
live_last={} dead_last={} objects_end={} threshold_end={} \
peak_objects={} peak_objects_capacity={}",
                counters.allocations,
                counters.collections,
                counters.compactions,
                counters.live_after_last,
                counters.dead_after_last,
                capacity.object_slots,
                counters.threshold_after_last,
                counters.peak_objects,
                counters.peak_objects_capacity,
            );
            eprintln!(
                "JX-GC-RETAINED: object_slots={} ({} KiB) field_slots={} ({} KiB) \
handles={} shapes={} named={} accessors={} arguments={} canonical_roots={}",
                capacity.object_slots,
                kib(capacity.object_slots as u64 * SLOT_BYTES),
                capacity.field_slots,
                kib(capacity.field_slots as u64 * VALUE_BYTES),
                self.physical_count,
                capacity.shape_slots,
                capacity.named_entries,
                capacity.accessor_entries,
                capacity.arguments_entries,
                self.canonical_roots.len(),
            );
            eprintln!(
                "JX-GC-PHYSICAL: heaps_created={} nursery={} KiB old_gen={} KiB \
peak_old_used={} KiB peak_old_live={} KiB peak_nursery_used={} KiB \
peak_handles={} peak_roots={} peak_remembered={} bytes_allocated={} KiB",
                native.heaps_created,
                kib(native.nursery_size as u64),
                kib(native.old_gen_size as u64),
                kib(native.peak_old_gen_used as u64),
                kib(native.peak_old_gen_live as u64),
                kib(native.peak_nursery_used as u64),
                native.peak_handle_slots,
                native.peak_legacy_roots,
                native.peak_remembered_slots,
                kib(native.bytes_allocated as u64),
            );
            eprintln!("JX-GC-PROCESS: rss={} KiB hwm={} KiB", process_rss_kib(), process_hwm_kib());
            let (map_rss, map_pss_anon, map_heap) = process_mapping_summary();
            eprintln!(
                "JX-GC-MAPPINGS: rss={} KiB pss_anon={} KiB glibc_heap={} KiB",
                map_rss, map_pss_anon, map_heap
            );
        }
    }
}

/// True when the operator asked for GC diagnostics (`JX_GC_STATS=1`). Direct
/// runs only: the harness never sets it, so benchmark output stays clean.
pub(crate) fn gc_stats_enabled() -> bool {
    std::env::var_os("JX_GC_STATS").is_some()
}

/// TEMPORARY (Agent C phase profiling): per-phase collection timings,
/// env-gated by `JX_GC_PHASE=1`. Removed once the profile is recorded.
pub(crate) fn gc_phase_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("JX_GC_PHASE").is_some())
}

/// Bytes per arena slot: `PhysicalObjectSlot` carries a 32-bit family-local
/// index + discriminant for a legacy-family object (`Legacy(u32)`), or the
/// generation-checked GC handle itself for an ordinary object
/// (`Gc { slot: u32, generation: u64 }`). The payload always lives in the
/// per-family arena, so the slot is metadata only, and the enum is sized by
/// its widest variant.
///
/// The GC-owned family is where the flattening pays: one 16-byte slot now
/// replaces the 8-byte slot PLUS the 24-byte `physical_handles` entry it used
/// to index, i.e. 16 bytes less per GC-backed object. A legacy-family object
/// pays 8 bytes more for the wider slot (8 -> 16) and gains the same one-hop
/// resolution. Derived from the type so the retained-capacity diagnostic
/// cannot drift from the layout.
pub(crate) const SLOT_BYTES: u64 = std::mem::size_of::<PhysicalObjectSlot>() as u64;
/// Bytes per inline field slot (`Value`).
///
/// Derived from the type instead of hard-coded: the enum's widest variant
/// (`BuiltinMethod { receiver: Box<Value>, method: String }`) makes a `Value`
/// 32 bytes, so the previous literal `16` under-reported every field-byte
/// total by exactly 2x. `HeapObject::fields` is a `Vec<Value>`, so this is the
/// real per-slot cost the diagnostics must charge.
pub(crate) const VALUE_BYTES: u64 = std::mem::size_of::<Value>() as u64;

#[inline]
pub(crate) fn kib(bytes: u64) -> u64 {
    bytes / 1024
}

/// Resident set of this process right now, in KiB (Linux `/proc`).
pub(crate) fn process_rss_kib() -> u64 {
    statm_field(1)
}

/// Resident high-water mark of this process, in KiB.
///
/// NOT `/proc/self/statm` field 5: that field is the *virtual* data-segment
/// size, which grows with reserved mappings and reported ~830,000 KiB where
/// the real peak was ~72,000 KiB (ROOT_CAUSE_REPORT_20261205.md #29). The
/// kernel's own peak-RSS accounting is `VmHWM` in `/proc/self/status`;
/// `getrusage`'s `ru_maxrss` is the same number on Linux and is the fallback
/// when `/proc` is not mounted.
pub(crate) fn process_hwm_kib() -> u64 {
    if let Some(kib) = status_field_kib("VmHWM:") {
        return kib;
    }
    getrusage_maxrss_kib().unwrap_or(0)
}

/// One `Key:<whitespace><n> kB` field of `/proc/self/status`, in KiB.
fn status_field_kib(key: &str) -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    parse_status_field(&status, key)
}

/// One `Key:<whitespace><n> kB` field of a `/proc/self/status` snapshot, in
/// KiB. Pure so the parser can be pinned against a fixture.
fn parse_status_field(status: &str, key: &str) -> Option<u64> {
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix(key) {
            return rest
                .split_whitespace()
                .next()
                .and_then(|v| v.parse::<u64>().ok());
        }
    }
    None
}

/// `getrusage(RUSAGE_SELF).ru_maxrss` — peak resident set, in KiB on Linux.
fn getrusage_maxrss_kib() -> Option<u64> {
    // SAFETY: `rusage` is plain-old-data; zero-initialising it and handing the
    // kernel one exclusive `&mut` is the whole contract. No pointer derived
    // from it outlives this call.
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) } != 0 {
        return None;
    }
    Some(usage.ru_maxrss as u64)
}

/// One field of `/proc/self/statm`, in pages converted to KiB.
fn statm_field(index: usize) -> u64 {
    let Ok(statm) = std::fs::read_to_string("/proc/self/statm") else {
        return 0;
    };
    let page_kib = 4u64; // 4096-byte pages
    statm.split_whitespace()
        .nth(index)
        .and_then(|f| f.parse::<u64>().ok())
        .map(|pages| pages * page_kib)
        .unwrap_or(0)
}

/// Where the process's resident bytes live, in KiB: total RSS, anonymous
/// proportional resident size (the number cross-engine comparisons quote),
/// and the glibc main arena (`[heap]`). Parsed at collection teardown only,
/// under the diagnostics flag.
///
/// Preferred source is `/proc/self/smaps_rollup`: this kernel publishes
/// `Pss_*` ONLY there, so a plain `/proc/self/smaps` scan finds zero
/// `Pss_Anon` lines and the diagnostic silently reported 0
/// (ROOT_CAUSE_REPORT_20261205.md #30). The rollup carries no per-mapping
/// names, so the glibc main arena still needs the full table.
pub(crate) fn process_mapping_summary() -> (u64, u64, u64) {
    if let Ok(rollup) = std::fs::read_to_string("/proc/self/smaps_rollup") {
        let (rss, pss_anon, _) = parse_mapping_table(&rollup);
        return (rss, pss_anon, glibc_heap_kib());
    }
    // Fallback: sum the per-mapping table (kernels without `smaps_rollup`).
    let Ok(smaps) = std::fs::read_to_string("/proc/self/smaps") else {
        return (0, 0, 0);
    };
    parse_mapping_table(&smaps)
}

/// Sum `Rss:`/`Pss_Anon:` over one `/proc/self/smaps*` table, plus the `Rss:`
/// of the glibc main arena (`[heap]`). Works for both the per-mapping table
/// and the single-record rollup, whose header names the record `[rollup]`.
fn parse_mapping_table(table: &str) -> (u64, u64, u64) {
    let mut rss = 0u64;
    let mut pss_anon = 0u64;
    let mut heap = 0u64;
    let mut name = String::new();
    for line in table.lines() {
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.len() >= 6 && fields[0].contains('-') && !fields[0].contains(':') {
            name = fields[5..].join(" ");
        } else if line.starts_with("Rss:") && fields.len() >= 2 {
            if let Ok(v) = fields[1].parse::<u64>() {
                rss += v;
                if name == "[heap]" {
                    heap += v;
                }
            }
        } else if line.starts_with("Pss_Anon:") && fields.len() >= 2 {
            if let Ok(v) = fields[1].parse::<u64>() {
                pss_anon += v;
            }
        }
    }
    (rss, pss_anon, heap)
}

/// `Rss:` of the glibc main arena (`[heap]`), in KiB. 0 when absent.
fn glibc_heap_kib() -> u64 {
    let Ok(smaps) = std::fs::read_to_string("/proc/self/smaps") else {
        return 0;
    };
    parse_mapping_table(&smaps).2
}


#[cfg(test)]
mod agent1_round55_vm_physical_ordinary_tests {
    use super::*;
    use crate::vm::interpreter::Interpreter;
    use crate::runtime::object::{proto_of, set_proto_link};

    fn fresh_obj(vm: &mut Interpreter) -> ObjectRef {
        let Value::Object(obj) = vm.vm_new_object().expect("ordinary VM allocation")
            else { unreachable!() };
        obj
    }

    fn native_heap(vm: &mut Interpreter) -> &mut crate::runtime::heap::Heap {
        vm.heap.native_physical_heap_mut().expect("missing native physical owner")
    }

    #[test]
    fn migrated_physical_alias_roots_the_transitive_semantic_graph() {
        let mut vm = Interpreter::new();
        let shape = vm.object_shape();
        for _ in 0..330 { vm.heap.allocate(shape, 0); }
        let parent = fresh_obj(&mut vm);
        let child = fresh_obj(&mut vm);
        let proto = fresh_obj(&mut vm);
        let legacy_shape = vm.heap.create_shape("Round56Legacy".into(),
            vec![], vec![], 0, ElemKind::PackedObject);
        let legacy = vm.heap.allocate(legacy_shape, 1);
        vm.vm_set_prop(Value::Object(parent), Value::String("child".into()),
            Value::Object(child)).unwrap();
        vm.vm_set_prop(Value::Object(child), Value::String("legacy".into()),
            Value::Object(legacy)).unwrap();
        vm.heap.get_mut(legacy).fields[0] = Value::BuiltinMethod {
            receiver: Box::new(Value::Object(parent)), method: "test".into(),
        };
        set_proto_link(vm.heap.get_mut(parent), Some(proto));
        vm.vm_set_prop(Value::Object(proto), Value::String("inherited".into()),
            Value::Int(42)).unwrap();
        let physical = vm.heap.pin_physical_root(parent).unwrap();
        let receipt = vm.heap.pin_canonical_from_physical_root(physical)
            .expect("native alias must resolve to the same VM object");
        assert_eq!(vm.heap.resolve_root(receipt), Some(parent));
        assert!(native_heap(&mut vm).release_native_handle(physical));
        assert!(vm.heap.pin_canonical_from_physical_root(physical).is_none());
        // The semantic receipt roots the full graph (including legacy edges
        // and prototype) while the native owner can move its payloads.
        native_heap(&mut vm).collect_nursery();
        native_heap(&mut vm).gc_mut().collect_old_gen();
        let stats = vm.collect_garbage(&[]);
        assert!(stats.compacted);
        let current = vm.heap.resolve_root(receipt).unwrap();
        let current_alias = vm.heap.pin_physical_from_canonical_root(receipt).unwrap();
        let again = vm.heap.pin_canonical_from_physical_root(current_alias).unwrap();
        assert_eq!(vm.heap.same_root_object(receipt, again), Some(true));
        assert_eq!(vm.vm_get_prop(Value::Object(current), Value::String("inherited".into())).unwrap(), Value::Int(42));
        let child = vm.vm_get_prop(Value::Object(current), Value::String("child".into())).unwrap().as_object().unwrap();
        let legacy = vm.vm_get_prop(Value::Object(child), Value::String("legacy".into())).unwrap().as_object().unwrap();
        assert_eq!(vm.heap.get(legacy).fields[0], Value::BuiltinMethod {
            receiver: Box::new(Value::Object(current)), method: "test".into(),
        });
        assert!(native_heap(&mut vm).release_native_handle(current_alias));
        assert!(vm.heap.release_root(again));
        assert!(vm.heap.release_root(receipt));
        assert!(vm.heap.pin_physical_from_canonical_root(receipt).is_none());
    }

    #[test]
    fn migrated_root_bridge_rejects_foreign_native_handle() {
        let mut a = Interpreter::new();
        let mut b = Interpreter::new();
        let a_obj = fresh_obj(&mut a);
        let b_obj = fresh_obj(&mut b);
        let foreign = b.heap.pin_physical_root(b_obj).unwrap();
        assert!(a.heap.pin_canonical_from_physical_root(foreign).is_none());
        let local = a.heap.pin_physical_root(a_obj).unwrap();
        let root = a.heap.pin_canonical_from_physical_root(local).unwrap();
        assert_eq!(a.heap.resolve_root(root), Some(a_obj));
        assert!(a.heap.release_root(root));
        assert!(native_heap(&mut a).release_native_handle(local));
        assert!(native_heap(&mut b).release_native_handle(foreign));
    }

    #[test]
    fn normal_vm_ordinary_allocation_is_only_in_generational_heap() {
        let mut vm=Interpreter::new();
        assert_eq!(vm.heap.physically_owned_ordinary_count(),0);
        let obj=fresh_obj(&mut vm);
        let ordinary_count=vm.heap.physically_owned_ordinary_count();
        assert!(ordinary_count>=1, "Object.prototype may also be materialized");
        assert_eq!(vm.heap.get(obj).fields.len(),0);
        let root=vm.heap.pin_physical_root(obj).expect("ordinary must be owned by GcHeap");
        assert!(native_heap(&mut vm).resolve_native_handle(root).is_some());
        assert!(native_heap(&mut vm).release_native_handle(root));
        // A new non-ordinary family continues to use the legacy layout.
        let arr=vm.heap.create_shape("Array".into(),vec![],vec![],0,ElemKind::PackedObject);
        let legacy=vm.heap.allocate(arr,2);
        assert!(vm.heap.pin_physical_root(legacy).is_none());
        assert_eq!(vm.heap.physically_owned_ordinary_count(),ordinary_count);
    }

    #[test]
    fn vm_ordinary_named_properties_and_prototype_survive_real_native_moving_gc() {
        let mut vm=Interpreter::new();
        let obj=fresh_obj(&mut vm);
        let Value::Object(proto)=vm.vm_new_object().expect("proto") else{unreachable!()};
        vm.vm_set_prop(Value::Object(proto),Value::String("inherited".into()),
            Value::Int(19)).expect("proto property");
        set_proto_link(vm.heap.get_mut(obj),Some(proto));
        vm.vm_set_prop(Value::Object(obj),Value::String("x".into()),Value::Int(7)).unwrap();
        vm.vm_set_prop(Value::Object(obj),Value::String("x".into()),Value::Int(9)).unwrap();
        vm.vm_set_prop(Value::Object(obj),Value::String("0".into()),Value::Int(12)).unwrap();
        let root=vm.heap.pin_physical_root(obj).unwrap();
        let before=native_heap(&mut vm).resolve_native_handle(root).unwrap();
        native_heap(&mut vm).collect_nursery();
        let after=native_heap(&mut vm).resolve_native_handle(root).unwrap();
        assert_ne!(before,after,"native collector must actually evacuate live ordinary VM object");
        native_heap(&mut vm).gc_mut().collect_old_gen();
        assert_eq!(vm.vm_get_prop(Value::Object(obj),Value::String("x".into())).unwrap(),Value::Int(9));
        assert_eq!(vm.vm_get_prop(Value::Object(obj),Value::String("0".into())).unwrap(),Value::Int(12));
        assert_eq!(vm.vm_get_prop(Value::Object(obj),Value::String("inherited".into())).unwrap(),Value::Int(19));
        assert_eq!(proto_of(vm.heap.get(obj)),Some(proto));
        assert!(native_heap(&mut vm).release_native_handle(root));
    }

    #[test]
    fn physical_alias_survives_native_moves_and_rejects_cross_heap_root() {
        let mut a=Interpreter::new();
        let mut b=Interpreter::new();
        let one=fresh_obj(&mut a);
        let two=fresh_obj(&mut b);
        let aroot=a.heap.pin_physical_root(one).unwrap();
        let alias=a.heap.pin_physical_root(one).unwrap();
        let broot=b.heap.pin_physical_root(two).unwrap();
        assert_ne!(aroot,alias);
        assert_eq!(native_heap(&mut a).resolve_native_handle(aroot),
            native_heap(&mut a).resolve_native_handle(alias));
        assert!(native_heap(&mut a).resolve_native_handle(broot).is_none());
        assert!(!native_heap(&mut a).release_native_handle(broot));
        native_heap(&mut a).collect_nursery();
        native_heap(&mut a).gc_mut().collect_old_gen();
        assert_eq!(native_heap(&mut a).resolve_native_handle(aroot),
            native_heap(&mut a).resolve_native_handle(alias));
        assert!(native_heap(&mut a).release_native_handle(alias));
        assert!(native_heap(&mut a).resolve_native_handle(alias).is_none());
        assert!(native_heap(&mut a).release_native_handle(aroot));
        assert!(native_heap(&mut b).release_native_handle(broot));
    }

    #[test]
    fn callback_mutation_then_exception_keeps_one_vm_physical_owner() {
        let mut vm=Interpreter::new();
        let obj=fresh_obj(&mut vm);
        let root=vm.heap.pin_physical_root(obj).unwrap();
        fn callback(vm:&mut Interpreter,obj:ObjectRef)->Result<(),&'static str>{
            vm.vm_set_prop(Value::Object(obj),Value::String("count".into()),
                Value::Int(1)).expect("once-only mutation");
            native_heap(vm).collect_nursery();
            Err("guest error")
        }
        assert_eq!(callback(&mut vm,obj),Err("guest error"));
        assert_eq!(vm.vm_get_prop(Value::Object(obj),Value::String("count".into())).unwrap(),
            Value::Int(1));
        assert!(native_heap(&mut vm).resolve_native_handle(root).is_some());
        assert!(native_heap(&mut vm).release_native_handle(root));
    }

    #[test]
    fn semantic_compaction_keeps_vm_ordinary_family_physically_native() {
        let mut vm=Interpreter::new();
        let shape=vm.object_shape();
        for _ in 0..330 { vm.heap.allocate(shape,0); }
        let live=fresh_obj(&mut vm);
        vm.vm_set_prop(Value::Object(live),Value::String("keep".into()),Value::Int(73)).unwrap();
        let root=vm.heap.pin_root(live).unwrap();
        let native_before=vm.heap.physically_owned_ordinary_count();
        assert!(native_before>=331);
        let stats=vm.collect_garbage(&[]);
        assert!(stats.compacted,"large dead prefix must trigger semantic compaction");
        let remapped=vm.heap.resolve_root(root).expect("strong canonical root survived");
        assert!(vm.heap.pin_physical_root(remapped).is_some(),
            "compacted VM ordinary object must stay physically inside GcHeap");
        assert_eq!(vm.vm_get_prop(Value::Object(remapped),Value::String("keep".into())).unwrap(),
            Value::Int(73));
        assert!(vm.heap.physically_owned_ordinary_count() < native_before);
        assert!(vm.heap.release_root(root));
    }

    #[test]
    fn canonical_root_rebinds_real_physical_identity_after_vm_compaction() {
        let mut vm=Interpreter::new();
        let shape=vm.object_shape();
        for _ in 0..330 { vm.heap.allocate(shape,0); }
        let obj=fresh_obj(&mut vm);
        vm.vm_set_prop(Value::Object(obj),Value::String("id".into()),
            Value::String("single-owner".into())).unwrap();
        let semantic_root=vm.heap.pin_root(obj).unwrap();
        let old_physical=vm.heap.pin_physical_from_canonical_root(semantic_root)
            .expect("physical alias exists before semantic GC");
        let old_native_ptr=native_heap(&mut vm).resolve_native_handle(old_physical).unwrap();
        native_heap(&mut vm).collect_nursery();
        assert_ne!(old_native_ptr,native_heap(&mut vm).resolve_native_handle(old_physical).unwrap());
        let stats=vm.collect_garbage(&[]);
        assert!(stats.compacted);
        let current=vm.heap.resolve_root(semantic_root).expect("stable semantic root generation");
        // Semantic relocation no longer rebuilds GC owners: the physical
        // `GcHeap` is reused and a surviving object's handle is carried into
        // the compacted table, so physical identity is preserved across the
        // semantic move. A handle for an object that DIED still fails closed
        // (its handle is released during the relocation).
        let rebound=native_heap(&mut vm).resolve_native_handle(old_physical);
        assert!(rebound.is_some(),
            "a surviving object's physical handle stays valid across semantic relocation");
        let refreshed=vm.heap.pin_physical_from_canonical_root(semantic_root)
            .expect("canonical-to-physical rebind after semantic relocation");
        assert_eq!(rebound,native_heap(&mut vm).resolve_native_handle(refreshed),
            "the old and the re-pinned alias name the same live payload");
        assert!(native_heap(&mut vm).resolve_native_handle(refreshed).is_some());
        assert_eq!(vm.vm_get_prop(Value::Object(current),Value::String("id".into())).unwrap(),
            Value::String("single-owner".into()));
        assert!(native_heap(&mut vm).release_native_handle(refreshed));
        assert!(vm.heap.release_root(semantic_root));
        assert!(vm.heap.pin_physical_from_canonical_root(semantic_root).is_none());
    }

    #[test]
    fn non_ordinary_legacy_family_and_primitive_bits_are_unmodified() {
        let mut vm=Interpreter::new();
        let shape=vm.heap.create_shape("SpecialLegacy".into(),
            vec!["x".into()],vec![Type::JxValue],0,ElemKind::PackedObject);
        let old=vm.heap.allocate(shape,1);
        vm.heap.get_mut(old).fields[0]=Value::Float(-0.0);
        assert!(vm.heap.pin_physical_root(old).is_none());
        let regular=fresh_obj(&mut vm);
        vm.vm_set_prop(Value::Object(regular),Value::String("neg".into()),
            Value::Number(-0.0)).unwrap();
        let Value::Number(v)=vm.vm_get_prop(Value::Object(regular),
            Value::String("neg".into())).unwrap() else {panic!("numeric variant lost")};
        assert_eq!(v.to_bits(),(-0.0_f64).to_bits());
        assert_eq!(vm.heap.get(old).fields[0],Value::Float(-0.0));
        native_heap(&mut vm).collect_nursery();
        let Value::Number(v)=vm.vm_get_prop(Value::Object(regular),
            Value::String("neg".into())).unwrap() else {panic!("numeric variant after GC")};
        assert_eq!(v.to_bits(),(-0.0_f64).to_bits());
    }
}

#[cfg(test)]
mod proc_diagnostics_parser_tests {
    use super::*;

    /// Fixture shaped like this kernel's `/proc/self/smaps_rollup`: one
    /// aggregated record named `[rollup]`, with `Pss_*` present. Numbers are
    /// the independent sampler's Richards-50 peak (`Pss_Anon` 13640 KiB).
    const ROLLUP_FIXTURE: &str = "\
7f0000000000-7f0000100000 ---p 00000000 00:00 0                          [rollup]
Rss:                72244 kB
Pss:                27605 kB
Pss_Anon:           13640 kB
Pss_File:          14057 kB
Pss_Shmem:              0 kB
Anonymous:          13640 kB
";

    /// Fixture shaped like a per-mapping `/proc/self/smaps` table, including
    /// the glibc main arena and an anonymous mapping.
    const SMAPS_FIXTURE: &str = "\
555555554000-555555555000 r--p 00000000 fd:02 1042641                    /usr/bin/jx
Size:                  4 kB
Rss:                   4 kB
Pss_Anon:              0 kB
555555555000-555555556000 rw-p 00000000 fd:02 1042641                    /usr/bin/jx
Size:                  4 kB
Rss:                   4 kB
Pss_Anon:              0 kB
555555559000-55555557b000 rw-p 00000000 00:00 0                          [heap]
Size:                128 kB
Rss:                 128 kB
Pss_Anon:            128 kB
7f0000000000-7f0000100000 rw-p 00000000 00:00 0                          [anon]
Size:               1024 kB
Rss:               13508 kB
Pss_Anon:          13512 kB
";

    #[test]
    fn rollup_fixture_yields_the_kernels_own_pss_anon() {
        let (rss, pss_anon, heap) = parse_mapping_table(ROLLUP_FIXTURE);
        assert_eq!(rss, 72244);
        assert_eq!(pss_anon, 13640);
        // The rollup has no per-mapping names, so no `[heap]` line matches.
        assert_eq!(heap, 0);
    }

    #[test]
    fn smaps_fixture_sums_every_mapping_and_finds_the_glibc_arena() {
        let (rss, pss_anon, heap) = parse_mapping_table(SMAPS_FIXTURE);
        assert_eq!(rss, 4 + 4 + 128 + 13508);
        assert_eq!(pss_anon, 0 + 0 + 128 + 13512);
        assert_eq!(heap, 128);
    }

    /// The bug: a kernel that publishes `Pss_*` only in `smaps_rollup` makes a
    /// plain `smaps` scan report zero. Pin that the rollup carries the number.
    #[test]
    fn smaps_without_pss_lines_reports_zero_but_rollup_does_not() {
        let smaps_no_pss = "\
555555554000-555555555000 r--p 00000000 fd:02 1042641                    /usr/bin/jx
Size:                  4 kB
Rss:                   4 kB
";
        assert_eq!(parse_mapping_table(smaps_no_pss).1, 0);
        assert_eq!(parse_mapping_table(ROLLUP_FIXTURE).1, 13640);
    }

    #[test]
    fn status_field_kib_reads_vmhwm_not_statm_field_5() {
        let status = "\
Name:\tjx
VmPeak:\t    830000 kB
VmSize:\t    830000 kB
VmHWM:\t     72244 kB
VmRSS:\t     72152 kB
";
        assert_eq!(parse_status_field(&status, "VmHWM:"), Some(72244));
        assert_eq!(parse_status_field(&status, "VmRSS:"), Some(72152));
        // An absent key must not silently alias another field.
        assert_eq!(parse_status_field(&status, "VmSwap:"), None);
        // A key that is only a prefix of a longer key must not match.
        assert_eq!(parse_status_field(&status, "VmH"), None);
        // A non-numeric value must not be read as a size.
        assert_eq!(parse_status_field("VmHWM:\t     n/a kB\n", "VmHWM:"), None);
    }

    #[test]
    fn malformed_table_lines_do_not_panic() {
        let junk = "Rss:\nPss_Anon:\nRss:   notanumber kB\n---\nRss:  7 kB\n";
        let (rss, pss_anon, heap) = parse_mapping_table(junk);
        assert_eq!((rss, pss_anon, heap), (7, 0, 0));
    }

    /// The field-byte accounting must track the real `Value` width, not a
    /// hard-coded 16 (ROOT_CAUSE_REPORT_20261205.md field-byte accounting).
    /// `HeapObject::fields` is a `Vec<Value>`, so `VALUE_BYTES` is the real
    /// per-slot cost; `SLOT_BYTES` is derived from `PhysicalObjectSlot`, which
    /// carries the inline GC handle (16 bytes) after the slot flattening.
    #[test]
    fn value_bytes_matches_the_real_value_width() {
        assert_eq!(VALUE_BYTES, std::mem::size_of::<Value>() as u64);
        assert_eq!(VALUE_BYTES, 32);
        assert_eq!(SLOT_BYTES, std::mem::size_of::<PhysicalObjectSlot>() as u64);
        assert_eq!(SLOT_BYTES, 16);
    }

    /// End-to-end: the reported peak RSS must match the kernel's own `VmHWM`
    /// — the independent measurement the audit used. `VmHWM` is a high-water
    /// mark, so it only ever grows: bracket the reported value by a sample
    /// taken immediately before and after.
    #[test]
    fn process_hwm_kib_agrees_with_the_independent_measurements() {
        let before = status_field_kib("VmHWM:");
        let reported = process_hwm_kib();
        let after = status_field_kib("VmHWM:");
        if let (Some(b), Some(a)) = (before, after) {
            assert!(
                reported >= b && reported <= a,
                "reported {reported} not inside VmHWM bracket [{b}, {a}]"
            );
        }
        // `ru_maxrss` is the same number from a different subsystem.
        if let Some(rss) = getrusage_maxrss_kib() {
            assert!(reported > 0 && rss > 0, "peak RSS must be measurable");
        }
        assert!(reported > 0, "peak RSS must be measurable");
    }

    /// End-to-end: when this kernel publishes `smaps_rollup`, the reported
    /// anonymous PSS must be the rollup's own `Pss_Anon` — the pre-fix code
    /// reported 0 because `smaps` carries no `Pss_*` lines here. Skipped where
    /// the file is absent.
    #[test]
    fn process_mapping_summary_agrees_with_the_rollup_record() {
        let Ok(rollup) = std::fs::read_to_string("/proc/self/smaps_rollup") else {
            return;
        };
        let (rss_before, pss_before, _) = parse_mapping_table(&rollup);
        let (rss, reported_pss, _heap) = process_mapping_summary();
        let Ok(rollup_after) = std::fs::read_to_string("/proc/self/smaps_rollup") else {
            return;
        };
        let (rss_after, pss_after, _) = parse_mapping_table(&rollup_after);
        // The regression pin: 0 meant "read the wrong file".
        assert!(reported_pss > 0, "anonymous PSS must come from the rollup");
        // PSS drifts as the process allocates; bracket it generously.
        let lo = pss_before.min(pss_after);
        let hi = pss_before.max(pss_after);
        assert!(
            reported_pss + 65536 >= lo && reported_pss <= hi + 65536,
            "reported {reported_pss} outside Pss_Anon bracket [{lo}, {hi}]"
        );
        assert!(rss > 0 && rss + 65536 >= rss_before.min(rss_after), "rss {rss}");
    }
}

// ===========================================================================
// Per-object descriptor side table (`property_attrs`) and its negative memo
// ===========================================================================
//
// `property_attrs` records `(writable, enumerable, configurable)` for own
// named properties that deviate from the default `(true, true, true)` — class
// methods, `defineProperty`, built-in `name`/`length`, frozen objects and so
// on. Almost every ordinary own property of almost every object has NO entry,
// so the overwhelmingly common answer to the probe is `None`, and that probe
// sits on the property write/descriptor path.
//
// [`AttrTable`] is that same hashbrown map, unchanged in semantics, plus an
// exact *negative* memo: a direct-mapped thread-local cache that answers
// "the real table has no entry for this `(object, key)`" without hashing the
// key against the map. The memo is filled only by an actual `None` answer
// from the real table, so it can never invent an attribute; a positive case
// always re-reads the table.
//
// ## Invalidation (why a stale negative entry is impossible)
//
// * Every mutation of the map — `insert`, `remove`, `entry`, `retain`,
//   `reserve`, `get_mut`, `clear`, … — needs `&mut`, and `DerefMut`
//   increments the table's own epoch *before* handing out the borrow.
// * A memo entry is consulted only when the table id and the epoch stored in
//   it equal the table's current id and epoch, and the epoch only increases.
// * Therefore: an entry written at epoch `E` is unreachable after ANY later
//   mutation of that table. A negative claim can only become false by an
//   insertion, and an insertion is a mutation.
// * The converse is deliberate: a write that changes nothing — a `remove`
//   that finds no row, an `insert` that rewrites a row with the same
//   descriptor, a `clear` of an empty table — does **not** move the epoch. It
//   leaves the table exactly as it was, so every memoised absence is still
//   true; moving the epoch there would throw those claims away on every
//   `delete` of an ordinary own property.
// * Table ids are unique and never reused, so an entry can never describe a
//   different table. A relocation keeps the id on purpose (it is the *same*
//   table under renamed keys); a `mem::take` elsewhere would leave a fresh
//   table with a fresh id, which simply misses everywhere.
// * Object indices are reused only after the old object dies; any attribute
//   recorded for the object that takes the slot is again an insertion.
// * A moving collection re-keys the table and the memo **together** through
//   the compaction remap ([`AttrTable::rekey`]): a claim "no attribute for
//   `(A, k)`" becomes "no attribute for `(remap[A], k)`" — the same object
//   under its new index — and anything that cannot be carried is dropped.
//   A sweep-only collection removes entries ([`AttrTable::retain_live`]),
//   which can only make negative claims more true, so it does not have to
//   invalidate them. See `rekey`'s contract for the argument.
// * `get` reads the id and epoch once and uses those same values for the
//   check and for the fill, so an entry can never be stored under an epoch
//   that has already moved on.

/// Backing map of the descriptor side table. `vm::fast_hash::PropertyAttrs`
/// names [`AttrTable`], which wraps this map and adds the negative memo.
pub type AttrMap =
    hashbrown::HashMap<(usize, String), (bool, bool, bool), crate::vm::fast_hash::FxBuildHasher>;

/// Identity source for [`AttrTable`]. A table id is assigned once, at
/// construction, and is never reused, so a memo entry written for one table
/// can never be read against another (a `mem::take` during relocation leaves a
/// fresh table with a fresh id, which simply misses everywhere).
static NEXT_ATTR_TABLE_ID: AtomicU64 = AtomicU64::new(1);

/// Number of direct-mapped negative-memo slots.
const ATTR_MEMO_ENTRIES: usize = 1024;
/// Longest key stored inline in a memo entry; longer keys are never memoised
/// (the real table is consulted instead — fail-closed).
const ATTR_MEMO_KEY_INLINE: usize = 23;

/// Largest table (in rows) for which [`AttrTable::get`] consults the row
/// index.
///
/// The index is maintained incrementally by the instrumented mutators
/// ([`AttrTable::insert`], [`AttrTable::remove`], [`AttrTable::clear`]), so a
/// write no longer forces a rebuild. A *rebuild* is still the fail-closed
/// answer whenever the cache cannot be maintained — an uninstrumented write
/// through `DerefMut`, a `retain_live`/`rekey`, a re-entrant borrow, another
/// thread — and that rebuild is one pass over the keys, O(rows). On a table
/// that has grown to tens of thousands of rows *and* is repeatedly mutated
/// through those paths, a rebuild per probe would turn a constant-time probe
/// into a linear one, so above this many rows the gate simply steps aside and
/// `get` takes the constant-time memo + probe path. `has_rows_for` (whose
/// callers are the rare `splice`/`sort` guards) is unaffected.
const ATTR_ROW_GATE_MAX_ROWS: usize = 4096;

/// Largest number of *distinct row-owning objects* the row index tracks exact
/// multiplicities for.
///
/// The multiplicity map is what lets an instrumented removal clear an object's
/// bit at O(1) and still be provably exact. It holds one entry per object that
/// owns at least one row, which is normally a handful (the global record and a
/// few exotics) but is *one entry per row* on a table that has a descriptor on
/// every object — a second index as large as the table itself. Past this cap
/// the map is dropped and the index stops clearing bits: bits are then only
/// ever set, an over-set bit merely sends the probe down the unchanged map
/// path, and `AttrTable::get` still answers exactly. A later rebuild starts
/// exact again, so the cap costs a little gate coverage, never an answer.
const ROW_COUNTS_MAX: usize = 4096;

/// Diagnostic kill switch (`JX_ATTR_MEMO=0`), read once. When it is off the
/// table answers exactly like the plain map it wraps, which makes an A/B of
/// the memo possible inside a single binary — the only way to attribute a
/// delta on a tree that other work is moving at the same time. The switch
/// never changes an answer: the memo only ever replaces a hashbrown probe
/// with the same `None`.
static ATTR_MEMO_ENABLED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(u8::MAX);

#[inline]
fn attr_memo_enabled() -> bool {
    match ATTR_MEMO_ENABLED.load(Ordering::Relaxed) {
        u8::MAX => {
            let on = std::env::var_os("JX_ATTR_MEMO").map_or(true, |v| v != "0");
            ATTR_MEMO_ENABLED.store(on as u8, Ordering::Relaxed);
            on
        }
        state => state != 0,
    }
}

#[cfg(debug_assertions)]
thread_local! {
    /// Probes this thread has answered from the memo. Debug builds only: the
    /// counter is compiled out of release builds, so the hot path pays
    /// nothing for it. It exists because the memo is *semantically invisible*
    /// — by construction it can only ever reproduce the map's `None` — so a
    /// test cannot otherwise tell "the memo answered" from "the map was
    /// probed and found nothing".
    static ATTR_MEMO_HITS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Number of probes this thread has answered from the negative memo.
///
/// Debug builds only (returns `0` in release, where the counter does not
/// exist). Used by `tests/attrs_rekey.rs` to pin that a memo entry survives a
/// compaction instead of being flushed by it.
#[inline]
pub fn attr_memo_hit_count() -> u64 {
    #[cfg(debug_assertions)]
    {
        ATTR_MEMO_HITS.with(|c| c.get())
    }
    #[cfg(not(debug_assertions))]
    {
        0u64
    }
}

/// Diagnostic kill switch for the row-index gate in [`AttrTable::get`]
/// (`JX_ATTR_GATE=0`), read once like `JX_ATTR_MEMO` above.
///
/// The gate asks the *same* [`RowIndex`] question [`AttrTable::has_rows_for`]
/// answers, before `get` touches the map: an object that no attribute row
/// names cannot have a row for *any* key, so `get` can answer `None` from one
/// bitset test instead of hashing the `(object, key)` probe and walking a
/// hashbrown bucket. Turning it off restores the pre-gate path (memo + map
/// probe) inside the same binary, which is what makes the A/B attributable on
/// a tree that other work is moving at the same time. The switch never
/// changes an answer: the gate only ever replaces a probe with the `None`
/// that probe would have returned.
static ATTR_GATE_ENABLED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(u8::MAX);

#[inline]
fn attr_gate_enabled() -> bool {
    match ATTR_GATE_ENABLED.load(Ordering::Relaxed) {
        u8::MAX => {
            let on = std::env::var_os("JX_ATTR_GATE").map_or(true, |v| v != "0");
            ATTR_GATE_ENABLED.store(on as u8, Ordering::Relaxed);
            on
        }
        state => state != 0,
    }
}

/// Diagnostic kill switch for the **write-side** epoch rule
/// (`JX_ATTR_WGATE=0`), read once like the two above.
///
/// With the switch on (the default) a descriptor write that changes nothing —
/// a `remove` that finds no row, an `insert` that rewrites a row with the same
/// descriptor, a `clear` of an empty table — leaves the epoch alone, so the
/// negative memo and the row-index tag survive it. With the switch off those
/// writes bump the epoch unconditionally, exactly as they did before, which
/// restores the old per-write invalidation inside the same binary.
///
/// The switch never changes an answer (`insert`/`remove`/`clear` publish the
/// same map state either way); it only decides whether a non-event may
/// invalidate a cache. That is what makes the delta attributable on a tree
/// that other work is moving at the same time.
static ATTR_WGATE_ENABLED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(u8::MAX);

#[inline]
fn attr_write_gate_enabled() -> bool {
    match ATTR_WGATE_ENABLED.load(Ordering::Relaxed) {
        u8::MAX => {
            let on = std::env::var_os("JX_ATTR_WGATE").map_or(true, |v| v != "0");
            ATTR_WGATE_ENABLED.store(on as u8, Ordering::Relaxed);
            on
        }
        state => state != 0,
    }
}

/// Diagnostic kill switch for the two *collection hooks* keeping the row index
/// exact in place (`JX_ATTR_RK=0`), read once like the switches above.
///
/// With it on (the default) [`AttrTable::rekey`] (compaction) and
/// [`AttrTable::retain_live`] (sweep-only collection) leave the cached
/// [`RowIndex`] describing the post-collection table, so the *next* probe is
/// O(1) instead of paying a full O(rows) rebuild. With it off those hooks leave
/// the index stale, exactly as they did before, and the next probe rebuilds it
/// once. Both arms publish the same table contents and the same index answers,
/// so the switch never changes an answer — it only decides whether a collection
/// pays the pass itself or defers it to the next probe. That is what makes the
/// delta attributable on a tree that other work is moving at the same time.
static ATTR_RK_ENABLED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(u8::MAX);

#[inline]
fn attr_rk_refresh_enabled() -> bool {
    match ATTR_RK_ENABLED.load(Ordering::Relaxed) {
        u8::MAX => {
            let on = std::env::var_os("JX_ATTR_RK").map_or(true, |v| v != "0");
            ATTR_RK_ENABLED.store(on as u8, Ordering::Relaxed);
            on
        }
        state => state != 0,
    }
}

#[cfg(debug_assertions)]
thread_local! {
    /// Probes this thread answered from the row-index gate. Debug builds
    /// only, for the same reason as [`ATTR_MEMO_HITS`]: the gate is
    /// *semantically invisible* (it can only reproduce the `None` the map
    /// would have returned), so a test cannot otherwise tell "the gate
    /// answered" from "the map was probed and found nothing".
    static ATTR_GATE_HITS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Number of `AttrTable::get` calls this thread answered from the row-index
/// gate — the receiver had no attribute row at all.
///
/// Debug builds only (returns `0` in release, where the counter does not
/// exist). Used by `tests/attrgate_fast.rs` to pin both that the gate fires
/// for a plain object and that it never fires for an object with a row.
#[inline]
pub fn attr_gate_hit_count() -> u64 {
    #[cfg(debug_assertions)]
    {
        ATTR_GATE_HITS.with(|c| c.get())
    }
    #[cfg(not(debug_assertions))]
    {
        0u64
    }
}

#[cfg(debug_assertions)]
thread_local! {
    /// Full O(rows) rebuilds of the thread-local row index. Debug builds only.
    ///
    /// This is the observable the incremental maintenance exists for: the
    /// index is now updated *in place* by the instrumented mutators
    /// ([`AttrTable::insert`], [`AttrTable::remove`], [`AttrTable::clear`]), so
    /// a probe that follows a write must find the cache still exact and must
    /// **not** rebuild it. A rebuild is still the correct fail-closed answer
    /// when the cache cannot be maintained (an uninstrumented write through
    /// `DerefMut`, another thread's mutation, a re-entrant borrow, a
    /// `retain_live`/`rekey`), so the counter is also how a test tells those
    /// apart from the hot path.
    static ROW_INDEX_REBUILDS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Full rebuilds of this thread's row index.
///
/// Debug builds only (returns `0` in release, where the counter does not
/// exist). Used by `tests/rowindex_incremental.rs` to pin that a probe after an
/// instrumented mutation does **not** pay an O(rows) pass.
#[inline]
pub fn row_index_rebuild_count() -> u64 {
    #[cfg(debug_assertions)]
    {
        ROW_INDEX_REBUILDS.with(|c| c.get())
    }
    #[cfg(not(debug_assertions))]
    {
        0u64
    }
}

#[derive(Clone, Copy)]
struct AttrMemoEntry {
    /// Identity of the table that answered `None`.
    table_id: u64,
    /// That table's epoch at the moment it answered `None`.
    epoch: u64,
    object: usize,
    key_len: u8,
    key: [u8; ATTR_MEMO_KEY_INLINE],
}

thread_local! {
    /// Proven-absence memo: `Some(entry)` means "at `entry.epoch` the real
    /// table had no attribute entry for `(entry.object, entry.key)`".
    ///
    /// A `const`-initialised array of `Cell`s, so a probe is one TLS address
    /// computation and one load — no lazy-init check, no borrow flag, no
    /// heap indirection. Entries hold no `Value`, handle or address, so a
    /// moving collection cannot leave one describing a dead payload.
    static ATTR_MEMO: [std::cell::Cell<Option<AttrMemoEntry>>; ATTR_MEMO_ENTRIES] =
        const { [const { std::cell::Cell::new(None) }; ATTR_MEMO_ENTRIES] };
}

/// Which object ids carry at least one attribute row, valid for exactly one
/// `(table id, epoch)` pair.
///
/// `bits[object / 64]` bit `object % 64` means "the table had a row naming
/// `object` at `epoch`". `cover` is the number of ids the bitset addresses;
/// an id at or beyond it had no row (the bitset was grown from the table's own
/// keys, so no row can be outside it).
#[derive(Default)]
struct RowIndex {
    table: u64,
    epoch: u64,
    valid: bool,
    bits: Vec<u64>,
    /// Word indices this build set, so the next rebuild clears exactly the
    /// words it filled instead of zero-filling the whole vector up to the
    /// largest object id. Keeps a rebuild O(rows) rather than
    /// O(max object id / 64), which is what makes it affordable to ask this
    /// question from `AttrTable::get` on every probe.
    touched: Vec<u32>,
    /// Exact row multiplicity per object, for the objects that own at least
    /// one row of the cached table. This is what lets a **removal** be
    /// maintained in O(1): dropping one key clears the object's bit only when
    /// this was its last row. Only objects with rows are present, so the map
    /// stays tiny (a handle of the global record plus a few exotics) while
    /// `bits` stays dense and cheap to test.
    ///
    /// It exists because a bit may only be cleared when it is *provably*
    /// false: a stale clear would make `AttrTable::get` answer `None` for a
    /// key that really has an attribute — a wrong answer, not a slow path.
    ///
    /// Bounded by [`ROW_COUNTS_MAX`]. Past that the map is dropped and
    /// `counts_complete` goes false: bits are then only ever *set*, never
    /// cleared, which is a sound over-approximation (an over-set bit sends the
    /// probe down the unchanged map path) and keeps a table with a descriptor
    /// on every object from carrying a second entry per row.
    counts: crate::vm::fast_hash::FxHashMap<usize, u32>,
    /// Whether `counts` holds *every* row-owning object of the cached table.
    /// When false, a removal must not clear a bit (it cannot prove the row was
    /// the object's last) and the bit is simply left set.
    counts_complete: bool,
    cover: usize,
}

impl RowIndex {
    #[inline]
    fn answers(&self, table: u64, epoch: u64) -> bool {
        self.valid && self.table == table && self.epoch == epoch
    }

    #[inline]
    fn test(&self, object: usize) -> bool {
        if object >= self.cover {
            return false;
        }
        let word = self.bits[object / 64];
        (word >> (object % 64)) & 1 == 1
    }

    /// Set `object`'s bit, growing the bitset. A word that was zero is
    /// recorded in `touched` exactly once, so a rebuild still clears only the
    /// words that hold bits.
    #[inline]
    fn set_bit(&mut self, object: usize) {
        let word = object / 64;
        if word >= self.bits.len() {
            self.bits.resize(word + 1, 0);
        }
        if self.bits[word] == 0 {
            self.touched.push(word as u32);
        }
        self.bits[word] |= 1u64 << (object % 64);
        if object + 1 > self.cover {
            self.cover = object + 1;
        }
    }

    #[inline]
    fn clear_bit(&mut self, object: usize) {
        if let Some(word) = self.bits.get_mut(object / 64) {
            *word &= !(1u64 << (object % 64));
        }
        // `cover` is an upper bound, so leaving it alone stays correct.
    }

    /// One more row names `object`. Only ever *adds* information, so this is
    /// safe even against an object the cached map has not seen yet.
    #[inline]
    fn note_insert(&mut self, object: usize) {
        if self.counts_complete {
            if let Some(count) = self.counts.get_mut(&object) {
                *count = count.saturating_add(1);
            } else if self.counts.len() >= ROW_COUNTS_MAX {
                // Past the cap the multiplicity map stops being affordable (a
                // table with a descriptor on every object would carry a second
                // entry per row). Drop it and stop clearing bits: an over-set
                // bit only sends the probe down the unchanged map path, and a
                // later rebuild starts exact again.
                self.counts = crate::vm::fast_hash::FxHashMap::default();
                self.counts_complete = false;
            } else {
                self.counts.insert(object, 1);
            }
        }
        self.set_bit(object);
    }

    /// Forget every row (the cached table was just cleared).
    #[inline]
    fn reset_rows(&mut self) {
        // The vector is taken out (its capacity is reused) so the clear can
        // borrow `bits` mutably, exactly as a rebuild does.
        let mut touched = std::mem::take(&mut self.touched);
        for &w in touched.iter() {
            if let Some(slot) = self.bits.get_mut(w as usize) {
                *slot = 0;
            }
        }
        touched.clear();
        self.touched = touched;
        self.counts.clear();
        // "No object owns a row" is exactly known, so removals stay exact.
        self.counts_complete = true;
        self.cover = 0;
    }

    /// One row that named `object` is gone.
    ///
    /// Returns `false` when the cache claims complete multiplicity but has no
    /// row for `object`: it then no longer describes the table, and the caller
    /// must fail closed to one rebuild. Clearing a bit on a guess could answer
    /// "this receiver has no rows" for a live row — a wrong answer, not a slow
    /// path. When multiplicity is *not* tracked (past [`ROW_COUNTS_MAX`]) the
    /// bit is left set, which is a sound over-approximation.
    #[inline]
    fn note_remove(&mut self, object: usize) -> bool {
        if !self.counts_complete {
            return true;
        }
        match self.counts.get_mut(&object) {
            Some(count) => {
                *count = count.saturating_sub(1);
                if *count == 0 {
                    self.counts.remove(&object);
                    self.clear_bit(object);
                }
                true
            }
            None => false,
        }
    }

    /// Reset this index for a fresh build: clear exactly the words the previous
    /// build filled, drop the multiplicity map and forget the tag. The caller
    /// then feeds every row of the table with [`RowIndex::add_id`] and finishes
    /// with [`RowIndex::tag`].
    ///
    /// [`RowIndex::rebuild`] (the fail-closed probe path) is this plus a loop
    /// over the table's keys, and the collection hooks call the same two halves
    /// *from inside the pass they already make over the table* — `rekey`'s
    /// re-index loop and `retain_live`'s `retain` walk — so keeping the index
    /// exact across a collection costs no extra pass at all.
    ///
    /// Only the words the previous build filled are cleared (the vector is kept
    /// zero everywhere else), so a build costs O(rows) and not O(largest object
    /// id). The `touched` vector is taken out (its capacity is reused) so the
    /// clear can borrow `bits` mutably.
    #[inline]
    fn begin_build(&mut self) {
        let mut touched = std::mem::take(&mut self.touched);
        for &w in touched.iter() {
            if let Some(slot) = self.bits.get_mut(w as usize) {
                *slot = 0;
            }
        }
        touched.clear();
        self.touched = touched;
        self.counts.clear();
        self.counts_complete = true;
        self.cover = 0;
        self.valid = false;
    }

    /// One row of the table being built names `object`.
    #[inline]
    fn add_id(&mut self, id: usize) {
        let word = id / 64;
        if word >= self.bits.len() {
            self.bits.resize(word + 1, 0);
        }
        // `bits[word] == 0` here means this build is the first to set it
        // (everything else is provably zero), so record it once.
        if self.bits[word] == 0 {
            self.touched.push(word as u32);
        }
        self.bits[word] |= 1u64 << (id % 64);
        // The exact multiplicity is what makes a later single-key removal O(1)
        // and provably safe to clear a bit for. Bounded by `ROW_COUNTS_MAX`;
        // past it the map is dropped and the index keeps only the (sound)
        // over-approximating bits.
        if self.counts_complete {
            if let Some(count) = self.counts.get_mut(&id) {
                *count = count.saturating_add(1);
            } else if self.counts.len() >= ROW_COUNTS_MAX {
                self.counts.clear();
                self.counts_complete = false;
            } else {
                self.counts.insert(id, 1);
            }
        }
        if id + 1 > self.cover {
            self.cover = id + 1;
        }
    }

    /// Publish this build as describing `(table, epoch)`.
    #[inline]
    fn tag(&mut self, table: u64, epoch: u64) {
        self.table = table;
        self.epoch = epoch;
        self.valid = true;
    }

    /// Rebuild this index from scratch out of the object ids that own a row of
    /// the table being cached, and tag it `(table, epoch)`.
    ///
    /// This is the fail-closed answer whenever the incremental maintenance
    /// cannot follow a change (`AttrTable::get`/`has_rows_for` finding a stale
    /// tag, an uninstrumented `DerefMut` write, a re-entrant borrow, another
    /// thread's mutation), so it is the only path that pays a pass of its own:
    /// the instrumented mutators move the index in place, and the collection
    /// hooks feed [`RowIndex::add_id`] from the pass they already make.
    fn rebuild<I>(&mut self, ids: I, table: u64, epoch: u64)
    where
        I: Iterator<Item = usize>,
    {
        self.begin_build();
        for id in ids {
            self.add_id(id);
        }
        self.tag(table, epoch);
    }
}

thread_local! {
    /// Cached [`RowIndex`] for `AttrTable::has_rows_for` — the O(1) form of
    /// "does this receiver have any attribute row?".
    ///
    /// Kept **incrementally** exact by the instrumented mutators: an insert
    /// sets the object's bit (and bumps its row count), a remove clears it only
    /// when that was the object's last row, a clear resets the whole index, and
    /// the collection hooks (`rekey`, `retain_live`) refill it from the pass
    /// they already make over the table. A rebuild in one pass over the keys
    /// remains the fail-closed answer when the cache cannot be maintained
    /// (uninstrumented `DerefMut` writes, a re-entrant borrow, another thread's
    /// mutation) — it is no longer the *per-write* or *per-collection* path,
    /// which is what used to make a probe after a descriptor write (or a
    /// compaction/sweep of a large descriptor table) cost O(rows).
    static ROW_INDEX: std::cell::RefCell<RowIndex> =
        std::cell::RefCell::new(RowIndex::default());
}

/// A key that can be probed against an [`AttrTable`]. Implemented for the
/// owned `(object, key)` tuple and for the borrowed
/// `vm::fast_hash::PropertyAttrQuery`, so the memo sees exactly the
/// `(object, key)` pair the real table is probed with.
pub trait AttrMemoKey {
    fn memo_object_and_name(&self) -> (usize, &str);
}

impl AttrMemoKey for (usize, String) {
    #[inline]
    fn memo_object_and_name(&self) -> (usize, &str) {
        (self.0, self.1.as_str())
    }
}

impl AttrMemoKey for crate::vm::fast_hash::PropertyAttrQuery<'_> {
    #[inline]
    fn memo_object_and_name(&self) -> (usize, &str) {
        (self.object, self.name)
    }
}

#[inline]
fn attr_memo_bucket(object: usize, key: &[u8]) -> usize {
    let first = key.first().copied().unwrap_or(0) as u64;
    let last = key.last().copied().unwrap_or(0) as u64;
    let h = (object as u64)
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ first.wrapping_mul(0x85eb_ca6b)
        ^ last.wrapping_mul(0xc2b2_ae35)
        ^ (key.len() as u64).wrapping_mul(0x27d4_eb2f);
    ((h.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40) as usize) & (ATTR_MEMO_ENTRIES - 1)
}

/// Is `(object, key)` proven to have no attribute entry in this table at
/// `epoch`?
#[inline]
fn attr_memo_absent(table_id: u64, epoch: u64, object: usize, key: &[u8]) -> bool {
    let idx = attr_memo_bucket(object, key);
    ATTR_MEMO.with(|memo| match memo[idx].get() {
        Some(e) => {
            let hit = e.table_id == table_id
                && e.epoch == epoch
                && e.object == object
                && e.key_len as usize == key.len()
                && &e.key[..key.len()] == key;
            #[cfg(debug_assertions)]
            if hit {
                ATTR_MEMO_HITS.with(|c| c.set(c.get().wrapping_add(1)));
            }
            hit
        }
        None => false,
    })
}

/// Record that this table answered `None` for `(object, key)` at `epoch`.
#[inline]
fn attr_memo_note(table_id: u64, epoch: u64, object: usize, key: &[u8]) {
    let idx = attr_memo_bucket(object, key);
    let mut entry = AttrMemoEntry {
        table_id,
        epoch,
        object,
        key_len: key.len() as u8,
        key: [0; ATTR_MEMO_KEY_INLINE],
    };
    entry.key[..key.len()].copy_from_slice(key);
    ATTR_MEMO.with(|memo| memo[idx].set(Some(entry)));
}

/// Per-object property-attribute table with an exact negative memo.
///
/// Semantics are identical to the plain `hashbrown` map it wraps: same keys,
/// same values, same answers. It adds two things:
///
/// * an empty table answers every probe with `None` from a single length
///   read, and
/// * a proven-absence memo (see the module comment above) answers the
///   common "no attribute recorded" case without touching the map.
///
/// Two methods bypass `DerefMut` on purpose, because they are the collection
/// hooks and must not pay the full invalidation cost: [`AttrTable::rekey`]
/// (a moving collection carries the map *and* the memo through the compaction
/// remap under one epoch step) and [`AttrTable::retain_live`] (a sweep-only
/// collection only removes, which cannot falsify a negative claim, so it
/// keeps the epoch).
pub struct AttrTable {
    inner: AttrMap,
    /// Unique, never-reused identity of this table instance.
    id: u64,
    /// Bumped by every access that changes the table's contents
    /// (`DerefMut`, and the instrumented mutators when they really insert or
    /// remove a row).
    epoch: u64,
    /// Whether a read probe has ever seen this table below the row-gate
    /// budget. A table that was read while small has an exact row index built
    /// once; past the budget the gate may keep using it when it is already
    /// valid, but a table that was only ever *written* before crossing the
    /// budget (the pre-budget gate test) still steps aside exactly as before.
    read_under_budget: std::cell::Cell<bool>,
}

impl Default for AttrTable {
    #[inline]
    fn default() -> Self {
        AttrTable {
            inner: AttrMap::default(),
            id: NEXT_ATTR_TABLE_ID.fetch_add(1, Ordering::Relaxed),
            epoch: 0,
            read_under_budget: std::cell::Cell::new(false),
        }
    }
}

impl std::ops::Deref for AttrTable {
    type Target = AttrMap;
    #[inline]
    fn deref(&self) -> &AttrMap {
        &self.inner
    }
}

impl std::ops::DerefMut for AttrTable {
    /// Every mutation needs this, so bumping the epoch here is what makes the
    /// negative memo exactly invalidated. The bump happens *before* the
    /// mutable borrow escapes, so no mutation can be observed by an entry
    /// written at the previous epoch. It is a plain increment of a field
    /// beside the map — no atomic, and it only invalidates *this* table's
    /// entries.
    #[inline]
    fn deref_mut(&mut self) -> &mut AttrMap {
        // Shared with the instrumented mutators below, which must move the
        // epoch exactly as this does (the negative memo's invalidation rule
        // does not care *which* write happened).
        self.bump_epoch();
        &mut self.inner
    }
}

impl IntoIterator for AttrTable {
    type Item = ((usize, String), (bool, bool, bool));
    type IntoIter = hashbrown::hash_map::IntoIter<(usize, String), (bool, bool, bool)>;
    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.inner.into_iter()
    }
}

impl AttrTable {
    /// Move this table's mutation epoch, and answer the epoch it reported
    /// **before** the move.
    ///
    /// Every access that **changes** the table's contents must do this,
    /// because it is what invalidates the negative memo (`ATTR_MEMO`): an
    /// entry written at epoch `E` can never be read again once the epoch has
    /// moved. `DerefMut` and the instrumented mutators below share it, so no
    /// write path can skip the bump. A write that provably changes nothing
    /// (see [`AttrTable::remove`], [`AttrTable::insert`],
    /// [`AttrTable::clear`]) skips it on purpose: the table answers exactly
    /// what it answered before, so there is nothing to invalidate.
    ///
    /// The 2^64 wrap retires the table id instead of reusing it, so nothing
    /// recorded before the wrap can match a state after it.
    #[inline]
    fn bump_epoch(&mut self) -> u64 {
        let previous = self.epoch;
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.id = NEXT_ATTR_TABLE_ID.fetch_add(1, Ordering::Relaxed);
        }
        previous
    }

    /// Re-tag a *provably still exact* row index with the epoch a mutation
    /// moved to.
    ///
    /// `previous` is the epoch the table reported before the mutation. The
    /// index is only touched when it describes exactly that state — same table,
    /// and tagged with `previous`. Anything else (another table cached on this
    /// thread, a stale tag left by an uninstrumented write, a re-entrant
    /// borrow, no thread-local at all) is left alone and simply misses on the
    /// next probe, which rebuilds it once.
    #[inline]
    fn index_retag(&self, previous: u64) {
        let (table, epoch) = (self.id, self.epoch);
        let _ = ROW_INDEX.try_with(|cell| {
            if let Ok(mut index) = cell.try_borrow_mut() {
                if index.valid && index.table == table && index.epoch == previous {
                    index.epoch = epoch;
                }
            }
        });
    }

    /// Add one new row for `object` to the thread-local row index.
    #[inline]
    fn index_note_insert(&self, previous: u64, object: usize) {
        let (table, epoch) = (self.id, self.epoch);
        let _ = ROW_INDEX.try_with(|cell| {
            if let Ok(mut index) = cell.try_borrow_mut() {
                if index.valid && index.table == table && index.epoch == previous {
                    index.note_insert(object);
                    index.epoch = epoch;
                }
            }
        });
    }

    /// Drop one row for `object` from the thread-local row index, clearing its
    /// bit only when that was its last row of this table. A cache that cannot
    /// account for `object` is invalidated (fail closed) instead of guessed at.
    #[inline]
    fn index_note_remove(&self, previous: u64, object: usize) {
        let (table, epoch) = (self.id, self.epoch);
        let _ = ROW_INDEX.try_with(|cell| {
            if let Ok(mut index) = cell.try_borrow_mut() {
                if index.valid && index.table == table && index.epoch == previous {
                    if index.note_remove(object) {
                        index.epoch = epoch;
                    } else {
                        index.valid = false;
                    }
                }
            }
        });
    }

    /// Rewrite every row of the map through `remap`, optionally feeding each
    /// surviving row's new object id to the row index as it goes, and answer how
    /// many rows were written.
    ///
    /// This is [`AttrTable::rekey`]'s re-index pass. The row index used to be
    /// rebuilt in a *second* pass over the re-keyed keys; feeding it here means
    /// one pass maintains both, which is what makes the collection hook cost no
    /// more than the re-key it was already doing.
    #[inline]
    fn reindex_rows(&mut self, remap: &[usize], mut index: Option<&mut RowIndex>) -> usize {
        if self.inner.is_empty() {
            return 0;
        }
        let mut kept = 0usize;
        let old = std::mem::take(&mut self.inner);
        self.inner.reserve(old.len());
        for ((idx, key), v) in old {
            if let Some(t) = remap.get(idx).copied() {
                if t != usize::MAX {
                    self.inner.insert((t, key), v);
                    kept += 1;
                    if let Some(index) = index.as_mut() {
                        index.add_id(t);
                    }
                }
            }
        }
        kept
    }

    /// Drop a row index that describes the pre-collection state of this table.
    /// Used when a collection hook cannot carry the index exactly (`JX_ATTR_RK=0`,
    /// or an index that was not describing this table): the next probe rebuilds
    /// it once. An index for a *different*
    /// table is left valid — this table's collection says nothing about it.
    #[inline]
    fn index_invalidate(&self, expect_table: u64, expect_epoch: u64) {
        let _ = ROW_INDEX.try_with(|cell| {
            if let Ok(mut index) = cell.try_borrow_mut() {
                if index.valid && index.table == expect_table && index.epoch == expect_epoch {
                    index.valid = false;
                }
            }
        });
    }

    /// Insert one descriptor row — the same operation as
    /// `hashbrown::HashMap::insert` on the table it derefs to (this inherent
    /// method shadows that one), plus two things that make the row-index gate
    /// O(1) instead of "O(rows) after every write":
    ///
    /// * it performs the epoch bump `DerefMut` would have performed whenever
    ///   the insert really changes the table (a new key, or a different
    ///   descriptor for an existing key), so the negative memo stays exactly
    ///   invalidated — while a same-value rewrite is a non-event that leaves
    ///   every memoised absence alive, and
    /// * it updates the thread-local row bitset **in place** when that bitset
    ///   provably describes this table's state before the insert — a new key
    ///   sets the object's bit and bumps its row count; replacing an existing
    ///   key leaves the set of row-owning objects unchanged.
    ///
    /// Without this, every write moved the epoch, which made the next probe
    /// see a stale bitset and pay a full O(rows) rebuild — the whole table
    /// again, per probe, on any workload that writes descriptors. The
    /// extension path (one write per property addition) plus the park slot's
    /// insert/delete pair per operation made that the dominant cost.
    #[inline]
    pub fn insert(
        &mut self,
        key: (usize, String),
        value: (bool, bool, bool),
    ) -> Option<(bool, bool, bool)> {
        let object = key.0;
        // `JX_ATTR_WGATE=0` restores the old per-write bump; the default only
        // moves the epoch when the table really changes (see the switch).
        let unconditional = !attr_write_gate_enabled();
        let replaced = self.inner.insert(key, value);
        // A brand-new row and a changed descriptor both change the table. A
        // same-value rewrite changes nothing observable, so nothing may be
        // invalidated by it: the epoch stays put, every memoised absence
        // survives, and the row-index tag is still exact.
        if unconditional || replaced.is_none() || replaced != Some(value) {
            let previous = self.bump_epoch();
            if replaced.is_none() {
                self.index_note_insert(previous, object);
            } else {
                self.index_retag(previous);
            }
        }
        replaced
    }

    /// Remove one descriptor row — `hashbrown::HashMap::remove` on the wrapped
    /// table, with the same in-place row-index maintenance as
    /// [`AttrTable::insert`]. A removal clears the object's bit only when the
    /// removed key was its last row, so an object that still owns a row keeps
    /// its bit and the gate keeps answering exactly.
    ///
    /// A **miss** (no such row) is not a mutation, and is answered like
    /// [`AttrTable::get`] answers a row-less receiver: the row-index gate
    /// proves that an object with no row of any key cannot have a row for this
    /// key, so the probe returns `None` without hashing the pair and without
    /// moving the epoch. Only a real removal bumps the epoch. `delete` of an
    /// ordinary own property hits this miss path on every iteration of
    /// add/delete churn; an unconditional bump there would flush the negative
    /// memo and the row-index tag once per deleted property.
    #[inline]
    pub fn remove<Q>(&mut self, q: &Q) -> Option<(bool, bool, bool)>
    where
        Q: ?Sized + std::hash::Hash + hashbrown::Equivalent<(usize, String)> + AttrMemoKey,
    {
        // `JX_ATTR_WGATE=0` restores the old path: probe the map and bump the
        // epoch whatever the answer.
        let unconditional = !attr_write_gate_enabled();
        // One length read answers the overwhelmingly common empty table.
        if !unconditional && self.inner.is_empty() {
            return None;
        }
        let object = q.memo_object_and_name().0;
        // The same exactness argument as `AttrTable::get`'s gate: every row is
        // keyed `(object, key)`, so an object that no row names has no row for
        // *this* key either. `delete` of an ordinary own property reaches this
        // method on every iteration of add/delete churn and finds no row, so
        // the miss must not pay a hashbrown probe *or* an epoch bump (an epoch
        // bump would throw away every memoised absence and the row-index tag,
        // turning the next probe back into a real bucket walk).
        // `rows_index_peek` never rebuilds, so the O(1) exact gate is safe
        // above the row budget too: an invalid/stale index simply falls
        // through to the unchanged map probe.
        let gate = !unconditional && attr_gate_enabled();
        if gate {
            // A **mutation** must never pay an O(rows) rebuild just to answer
            // this optional gate: use the non-rebuilding peek, so a stale index
            // simply falls through to the map probe below (always correct) and
            // is left for the next read probe to rebuild once.
            if let Some(false) = self.rows_index_peek(object) {
                return None;
            }
        }
        let removed = self.inner.remove(q);
        // A real removal is a mutation: move the epoch and drop the object's
        // bit when this was its last row. A miss removed nothing, so nothing
        // may be invalidated by it.
        if unconditional || removed.is_some() {
            let previous = self.bump_epoch();
            if removed.is_some() {
                self.index_note_remove(previous, object);
            } else {
                self.index_retag(previous);
            }
        }
        removed
    }

    /// Remove every row — `hashbrown::HashMap::clear` on the wrapped table,
    /// with the epoch bump and an in-place reset of the row index (no rebuild:
    /// the cached table is now known to hold no rows at all).
    #[inline]
    pub fn clear(&mut self) {
        // Clearing an already-empty table changes nothing, so the default
        // rule leaves the epoch alone (moving it would throw away valid memo
        // entries for a non-event). `JX_ATTR_WGATE=0` restores the old
        // unconditional bump.
        if !attr_write_gate_enabled() && self.inner.is_empty() {
            return;
        }
        let previous = self.bump_epoch();
        if !self.inner.is_empty() {
            self.inner.clear();
        }
        let (table, epoch) = (self.id, self.epoch);
        let _ = ROW_INDEX.try_with(|cell| {
            if let Ok(mut index) = cell.try_borrow_mut() {
                if index.valid && index.table == table && index.epoch == previous {
                    index.reset_rows();
                    index.epoch = epoch;
                }
            }
        });
    }

    /// Exactly `hashbrown::HashMap::get`, except that:
    ///
    /// * a proven absence recorded at the current epoch answers `None`
    ///   without probing the map (the negative memo), and a `None` answer
    ///   records that absence for the next probe, and
    /// * a receiver with **no attribute row at all** answers `None` from one
    ///   [`RowIndex`] bitset test (the row-index gate — no bucket walk), after
    ///   the memo has had its chance to answer.
    ///
    /// ## Why the row gate is exact
    ///
    /// A row is keyed `(object, key)`. [`AttrTable::has_rows_for`]'s index
    /// holds one bit per object: "some row of this table names this object",
    /// built from the table's own keys and tagged with the exact
    /// `(table id, epoch)` it was built for. If that bit is clear, no key of
    /// this table carries this object, so no probe of *any* `key` can hit —
    /// `None` is the map's own answer for every key, not an approximation of
    /// it. A set bit, or an index that cannot answer (no thread-local, or a
    /// re-entrant borrow during a rebuild), falls through to the unchanged
    /// probe below, so every positive case — accessor row, data descriptor
    /// row, a `length` override, an indexed descriptor — still reads the real
    /// table.
    ///
    /// The memo is consulted *before* the gate so that the two layers stay
    /// independently observable (a gated probe records its absence in the memo
    /// exactly as a probed one does); the gate is what removes the bucket walk
    /// on the ordinary-object case, which is the cost this exists to remove.
    #[inline]
    pub fn get<Q>(&self, q: &Q) -> Option<&(bool, bool, bool)>
    where
        Q: ?Sized + std::hash::Hash + hashbrown::Equivalent<(usize, String)> + AttrMemoKey,
    {
        // An empty table answers every key with `None`; one length read.
        if self.inner.is_empty() {
            return None;
        }
        let (object, name) = q.memo_object_and_name();
        // The row budget keeps a huge, churning table on the constant-time
        // probe path (see `ATTR_ROW_GATE_MAX_ROWS`). A table read while small
        // has an incrementally maintained row index; above the budget we may
        // still answer from it when it is already exact for this epoch (the
        // stale-store branch inside `rows_index_gate` never rebuilds, so a
        // huge table mutated between probes stays on the map-probe path).
        let under_budget = self.inner.len() <= ATTR_ROW_GATE_MAX_ROWS;
        if under_budget {
            self.read_under_budget.set(true);
        }
        let gate = attr_gate_enabled()
            && (under_budget || self.read_under_budget.get());
        if !attr_memo_enabled() {
            if gate {
                if let Some(false) = self.rows_index_gate(object) {
                    return None;
                }
            }
            return self.inner.get(q);
        }
        let (table_id, epoch) = (self.id, self.epoch);
        let key = name.as_bytes();
        let memoised = key.len() <= ATTR_MEMO_KEY_INLINE;
        if memoised && attr_memo_absent(table_id, epoch, object, key) {
            return None;
        }
        // Row-index gate: an object no attribute row names has no row for
        // *any* key, so the bucket walk is skipped. Fail-closed: a `None`
        // here means "the index cannot answer", never "no rows", and falls
        // through to the probe.
        if gate {
            if let Some(false) = self.rows_index_gate(object) {
                #[cfg(debug_assertions)]
                ATTR_GATE_HITS.with(|c| c.set(c.get().wrapping_add(1)));
                // Record the (true) absence so the memo can answer next time
                // even if the gate later steps aside (a table that grew past
                // the row budget, or a thread without the index).
                if memoised {
                    attr_memo_note(table_id, epoch, object, key);
                }
                return None;
            }
        }
        let answer = self.inner.get(q);
        if answer.is_none() && memoised {
            attr_memo_note(table_id, epoch, object, key);
        }
        answer
    }

    /// This table's mutation epoch. Exposed so the invalidation contract can be
    /// pinned directly by tests; the value only ever increases.
    #[inline]
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// This table's unique identity (never reused across instances).
    #[inline]
    pub fn table_id(&self) -> u64 {
        self.id
    }

    /// Carry this table and its negative memo across a moving collection.
    ///
    /// `remap[i]` is the new index of the object that lived at old index `i`,
    /// or `usize::MAX` when that object did not survive — the same table
    /// `vm::helpers::install_compacted` re-keys the other index-keyed side
    /// tables with (`Heap::compact_live`'s forwarding map, injective on the
    /// objects that survive).
    ///
    /// ## Why it exists
    ///
    /// A compaction used to re-key this map through `mem::take`, which
    /// replaces the table (fresh `id`) and bumps the epoch, so every memoised
    /// absence was thrown away and the memo had to be rebuilt from scratch.
    /// An allocation-heavy loop compacts often, so the memo only paid off
    /// *between* two compactions. Carrying the entries through the same remap
    /// is what lets the win survive a collection instead of ending at one.
    ///
    /// ## Soundness
    ///
    /// A memo entry is the claim "at epoch `E` this table had no attribute
    /// entry for `(A, k)`". Every surviving map entry is rewritten with the
    /// same injective `remap`, so
    ///
    /// ```text
    /// (A, k) ∉ C   ⟺   (remap[A], k) ∉ C'
    /// ```
    ///
    /// — the claim is carried over verbatim, still describing the *same*
    /// object, now under its new index. Nothing is invented: `rekey` only
    /// renames keys, it never adds, drops or re-values a live attribute.
    ///
    /// Everything that cannot be carried is **dropped**, and a dropped entry
    /// only ever costs a real probe (fail-closed):
    ///
    /// * the object did not survive (`remap[A] == usize::MAX`) — note this
    ///   also covers "index `A` is later reused by the compacted arena for a
    ///   *different* object": the claim is keyed on the old index, which the
    ///   remap marks dead, so it never reaches the reused slot,
    /// * `A` is outside the remap,
    /// * the entry was already stale (recorded at an epoch other than `E`),
    /// * the entry's key is not the inline form (cannot be reconstructed
    ///   exactly, so it is not guessed at).
    ///
    /// Entries belonging to a *different* table (another interpreter's heap on
    /// this thread) are left untouched in place: this remap says nothing about
    /// that index space.
    ///
    /// The epoch advances exactly once for the whole operation and the carried
    /// entries are rewritten to the new epoch, so after the call every entry
    /// that describes the re-indexed table carries the current epoch, every
    /// entry recorded before the call either carries the current epoch with a
    /// remapped object or is gone, and the next `DerefMut` bump invalidates
    /// them exactly as it always did. The table `id` is kept (except on a
    /// 2^64 epoch wrap), which is what distinguishes "same table, renamed
    /// keys" from "a different table".
    pub fn rekey(&mut self, remap: &[usize]) {
        let old_id = self.id;
        let old_epoch = self.epoch;

        // ---- 1. Re-index the real map, maintaining the row index in the
        // same pass ----
        //
        // `kept` counts the entries the loop below writes, so
        // `self.inner.len() != kept` means the remap collapsed two live entries
        // onto one key. That can only be a caller error (`compact_live` is
        // injective), and a collapsed map no longer says what the cached index
        // said, so the index is left invalid (the next probe rebuilds it once).
        //
        // The index is only touched when it currently describes *exactly* the
        // pre-rekey state of this table; anything else (another table cached on
        // this thread, a stale tag left by an uninstrumented write, a re-entrant
        // borrow) is left alone and simply misses on the next probe.
        // `JX_ATTR_RK=0` restores the old behaviour of never touching it here.
        let new_epoch = old_epoch.wrapping_add(1);
        // 2^64 mutations/rekeys on one table: retire the id, exactly as
        // `DerefMut` does, so nothing recorded before the wrap can match.
        let new_id = if new_epoch == 0 {
            NEXT_ATTR_TABLE_ID.fetch_add(1, Ordering::Relaxed)
        } else {
            old_id
        };
        let maintain = attr_rk_refresh_enabled();
        let mut kept = 0usize;
        let mut index_done = false;
        let _ = ROW_INDEX.try_with(|cell| {
            let Ok(mut index) = cell.try_borrow_mut() else {
                return;
            };
            let owns =
                maintain && index.valid && index.table == old_id && index.epoch == old_epoch;
            if !owns {
                kept = self.reindex_rows(remap, None);
                index_done = true;
                return;
            }
            index.begin_build();
            kept = self.reindex_rows(remap, Some(&mut *index));
            if self.inner.len() == kept {
                index.tag(new_id, new_epoch);
            }
            index_done = true;
        });
        if !index_done {
            kept = self.reindex_rows(remap, None);
        }

        // ---- 2. One epoch step for the whole operation ----
        self.id = new_id;
        self.epoch = new_epoch;
        let consistent = self.inner.len() == kept;

        // ---- 3. Carry the negative memo across the same remap ----
        //
        // Fail-closed guard (shared with the row index above): a collapsed
        // remap means the table no longer says what it said before, so no
        // negative claim may be carried across it. Dropping them all only
        // costs real probes.
        if !attr_memo_enabled() || !consistent {
            return;
        }
        // The destination bucket is a function of the *new* object index, so
        // the entries cannot be moved in place. `Vec::new` does not allocate,
        // so a table with no memo entries costs only the scan below.
        let mut carried: Vec<AttrMemoEntry> = Vec::new();
        ATTR_MEMO.with(|memo| {
            for cell in memo.iter() {
                let Some(e) = cell.get() else { continue };
                if e.table_id != old_id {
                    // Another table's claim, about a different index space.
                    continue;
                }
                let target = if e.epoch == old_epoch
                    && (e.key_len as usize) <= ATTR_MEMO_KEY_INLINE
                {
                    remap.get(e.object).copied().filter(|t| *t != usize::MAX)
                } else {
                    None
                };
                // Fail-closed: a claim that cannot be carried is dropped, so
                // the next probe re-reads the real map.
                cell.set(None);
                if let Some(t) = target {
                    let mut moved = e;
                    moved.table_id = new_id;
                    moved.epoch = new_epoch;
                    moved.object = t;
                    carried.push(moved);
                }
            }
        });
        if carried.is_empty() {
            return;
        }
        ATTR_MEMO.with(|memo| {
            for e in carried {
                let idx = attr_memo_bucket(e.object, &e.key[..e.key_len as usize]);
                memo[idx].set(Some(e));
            }
        });
    }

    /// Drop the entries of objects that died, **without** advancing the epoch.
    ///
    /// This is the sweep-only collection hook (`vm::helpers::
    /// prune_dead_side_tables`), which frees dead slots but moves nothing.
    /// Only removals happen here, and a negative claim can only be falsified
    /// by an *insertion*, so every memoised absence that was true before the
    /// call is still true after it — the epoch does not have to move.
    /// Advancing it (which is what `DerefMut` does) would flush the whole memo
    /// on every sweep-only collection, which is most collections, and that is
    /// exactly the loss this method avoids.
    ///
    /// Memo claims about the dropped objects are left alone. They stay true
    /// (a sweep never reuses an arena index), and if a later compaction does
    /// reuse the index, [`AttrTable::rekey`] sees the old index marked dead in
    /// the forwarding map and drops the claim rather than carrying it to the
    /// object that lands there.
    pub fn retain_live<F>(&mut self, mut alive: F)
    where
        F: FnMut(usize) -> bool,
    {
        let (table, epoch) = (self.id, self.epoch);
        // The row index answers a *positive* question ("this object has a
        // row"), which — unlike the negative memo above — a removal can
        // falsify: the swept object may have lost its only row. Removals do not
        // advance the epoch (that is the whole point of this method), so the
        // index cannot simply be left tagged. It is refilled *inside* the
        // `retain` walk that already visits every entry: `begin_build` resets it
        // and each surviving row feeds its object id, leaving it exact for the
        // unchanged epoch without a second pass.
        // `JX_ATTR_RK=0`: drop it instead — the next probe rebuilds it once.
        let mut refilled = false;
        if attr_rk_refresh_enabled() {
            let _ = ROW_INDEX.try_with(|cell| {
                let Ok(mut index) = cell.try_borrow_mut() else {
                    return;
                };
                if !(index.valid && index.table == table && index.epoch == epoch) {
                    // A different state or table is cached: leave it to miss on
                    // the next probe. The sweep itself still has to run, below.
                    return;
                }
                index.begin_build();
                self.inner.retain(|(idx, _), _| {
                    let keep = alive(*idx);
                    if keep {
                        index.add_id(*idx);
                    }
                    keep
                });
                index.tag(table, epoch);
                refilled = true;
            });
        }
        if !refilled {
            self.inner.retain(|(idx, _), _| alive(*idx));
            self.index_invalidate(table, epoch);
        }
    }

    /// Does any attribute row belong to `object`?
    ///
    /// Exactly `self.inner.keys().any(|(id, _)| *id == object)` — the query the
    /// dense-array guards used to answer by walking the whole descriptor table.
    /// That table is global and keeps rows of *dead* objects until the next
    /// sweep, so a scan there is O(rows ever recorded): the `Array.prototype`
    /// `splice` and `sort` fast paths made one per call, measured at
    /// 76 us -> 327 us and 57 us -> 331 us per call as the row count rose from
    /// 0 to 50 000, i.e. they grew with every closure ever created.
    ///
    /// ## Why an index built from the table is exact
    ///
    /// The answer is one bit per object: "some row names this object". It is a
    /// function of the table's *contents* alone, so it cannot change while the
    /// contents do not. Every mutation of the table runs through `DerefMut`
    /// (which bumps `epoch`), `rekey` (which bumps it too) or `retain_live`
    /// (which invalidates the cached index explicitly, because removals do not
    /// move the epoch). The cache is therefore tagged with the exact
    /// `(table id, epoch)` it was built for and can never answer for a later
    /// state. Ids are unique and never reused, so a `mem::take` elsewhere
    /// leaves a fresh table that matches no cached index.
    ///
    /// Nothing is inferred from the *kind* of row: an accessor row, a `length`
    /// attribute row and an indexed descriptor row are all rows, and the index
    /// answers "yes" for each of them exactly as the scan did.
    ///
    /// The index is built in one pass over the table's own keys (no allocation
    /// in steady state: the bitset vector is reused) and then answers in
    /// O(1) for any receiver. A query whose epoch moved on rebuilds it, so a
    /// table that is mutated between two queries costs two passes instead of
    /// the one the scan costs — the price of not paying it on every call in a
    /// stable loop, which is what the dense `splice`/`sort` guards do.
    #[inline]
    pub fn has_rows_for(&self, object: usize) -> bool {
        // One length read answers the overwhelmingly common "table is empty".
        if self.inner.is_empty() {
            return false;
        }
        match self.rows_index_answer(object) {
            Some(answer) => answer,
            // Fail closed to the exact scan (no cache available on this
            // thread, or a re-entrant borrow).
            None => self.inner.keys().any(|(id, _)| *id == object),
        }
    }

    /// The cached form of [`has_rows_for`]: `Some(bit)` when the thread-local
    /// [`RowIndex`] describes this table's current `(table id, epoch)` and can
    /// therefore answer "does some row name `object`", `None` when it cannot
    /// (no thread-local on this thread, or a re-entrant borrow while it is
    /// being rebuilt).
    ///
    /// Both `has_rows_for` (which falls back to the exact scan) and
    /// [`AttrTable::get`] (which falls back to the key probe) ask their
    /// question through this one function, so the two share a single cache —
    /// there is no second index to keep consistent. A `None` is fail-closed
    /// for both callers: it means "no answer", never "no rows".
    ///
    /// A stale `(table id, epoch)` rebuilds the bitset in one pass over the
    /// table's own keys (the vector is reused, so there is no allocation in
    /// steady state) and then answers the same query — so a table mutated
    /// between two queries costs two passes rather than the one a scan costs,
    /// and a stable table answers in O(1) afterwards.
    #[inline]
    fn rows_index_answer(&self, object: usize) -> Option<bool> {
        let (table, epoch) = (self.id, self.epoch);
        // `ROW_INDEX` is a thread-local `LocalKey`, so the borrow goes through
        // `try_with` (a bare `try_borrow` is not a `LocalKey` method). A cache
        // hit answers in O(1); a miss (stale epoch / re-entrant borrow / no
        // thread-local) falls through to the one-pass rebuild, which is kept
        // out of line so that this hit path stays small enough for `get` to
        // inline into its callers.
        let hit = ROW_INDEX.try_with(|cell| match cell.try_borrow() {
            Ok(index) if index.answers(table, epoch) => Some(index.test(object)),
            _ => None,
        });
        if let Ok(Some(answer)) = hit {
            return Some(answer);
        }
        self.rows_index_rebuild(table, epoch, object)
    }

    /// Answer the row-index gate from the thread-local [`RowIndex`] **without**
    /// rebuilding it: `Some(bit)` only when the cached index describes this
    /// table's exact current `(id, epoch)`, `None` when it cannot (stale tag,
    /// another table cached on this thread, a re-entrant borrow, no
    /// thread-local).
    ///
    /// [`AttrTable::remove`] uses this instead of [`AttrTable::rows_index_answer`]
    /// on purpose. There the gate is only an optimisation — a `None` falls
    /// through to the map probe, which is always the exact answer — so a
    /// **mutation** must never pay an O(rows) rebuild merely to answer it. A
    /// stale index is therefore left stale; the next *read* probe
    /// (`get`/`has_rows_for`), which genuinely needs the answer, rebuilds it
    /// once through [`AttrTable::rows_index_answer`] exactly as before.
    #[inline]
    fn rows_index_peek(&self, object: usize) -> Option<bool> {
        let (table, epoch) = (self.id, self.epoch);
        match ROW_INDEX.try_with(|cell| match cell.try_borrow() {
            Ok(index) if index.answers(table, epoch) => Some(index.test(object)),
            _ => None,
        }) {
            Ok(answer) => answer,
            Err(_) => None,
        }
    }

    /// Answer the row-index gate for a **read** probe ([`AttrTable::get`]),
    /// rebuilding only when the cached index is *cold* — never built, or built
    /// for another table. A stale index that describes *this* table at an older
    /// epoch is left stale and the caller falls through to the O(1) map probe.
    ///
    /// That second case is the point of this method. An **uninstrumented**
    /// write (`DerefMut`, e.g. the `property_attrs.entry(..)` loop inside
    /// `Object.freeze`/`seal`/`defineProperty`) moves the epoch without
    /// maintaining the index, so a table mutated between every probe would pay
    /// an O(rows) rebuild on *every* read — the cliff this removes. A cold
    /// index still builds once (a stable table reuses it, which is what makes
    /// the gate pay off); a stale one never does. Fail-closed: `None` means
    /// "the index cannot answer", never "no rows", and `get` falls through to
    /// the unchanged map probe. [`AttrTable::has_rows_for`] keeps using
    /// [`AttrTable::rows_index_answer`] because its fallback is an equally
    /// O(rows) scan, so there a rebuild is never worse.
    #[inline]
    fn rows_index_gate(&self, object: usize) -> Option<bool> {
        let (table, epoch) = (self.id, self.epoch);
        enum State {
            Hit(bool),
            Stale,
            Cold,
        }
        let state = match ROW_INDEX.try_with(|cell| match cell.try_borrow() {
            Ok(index) if index.answers(table, epoch) => State::Hit(index.test(object)),
            Ok(index) if index.valid && index.table == table => State::Stale,
            _ => State::Cold,
        }) {
            Ok(state) => state,
            Err(_) => return None,
        };
        match state {
            State::Hit(answer) => Some(answer),
            State::Cold => self.rows_index_rebuild(table, epoch, object),
            State::Stale => None,
        }
    }

    /// Rebuild the thread-local [`RowIndex`] from this table's own keys and
    /// answer `object` from it. See [`AttrTable::rows_index_answer`].
    ///
    /// This is the fail-closed path a *probe* takes when it finds the cache
    /// stale; the instrumented mutators and the collection hooks keep the cache
    /// exact, so it is no longer the per-write / per-collection path. The heavy
    /// lifting is [`RowIndex::rebuild`].
    #[inline(never)]
    fn rows_index_rebuild(&self, table: u64, epoch: u64, object: usize) -> Option<bool> {
        // The cached index describes an earlier state (or is being built on
        // this thread); rebuild it from the table's own keys.
        let rebuilt = ROW_INDEX.try_with(|cell| {
            let mut index = match cell.try_borrow_mut() {
                Ok(index) => index,
                Err(_) => return None,
            };
            #[cfg(debug_assertions)]
            ROW_INDEX_REBUILDS.with(|c| c.set(c.get().wrapping_add(1)));
            index.rebuild(self.inner.keys().map(|(id, _)| *id), table, epoch);
            Some(index.test(object))
        });
        match rebuilt {
            Ok(Some(answer)) => Some(answer),
            _ => None,
        }
    }
}

#[cfg(test)]
mod field_hash_tests {
    use super::*;

    /// The pre-2026-12-25 formulation, kept verbatim as the reference the
    /// fast path must agree with: byte-at-a-time word assembly, and a
    /// zero-padded stack buffer for the tail (which is what compiled to a
    /// `memcpy` call in the shipped binary).
    fn reference_field_name_hash(n: &str) -> u32 {
        let b = n.as_bytes();
        let mut h: u64 = (b.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mut i = 0usize;
        while i + 8 <= b.len() {
            let w = u64::from_le_bytes([
                b[i], b[i + 1], b[i + 2], b[i + 3], b[i + 4], b[i + 5], b[i + 6], b[i + 7],
            ]);
            h = (h.rotate_left(5) ^ w).wrapping_mul(FIELD_HASH_K);
            i += 8;
        }
        if i < b.len() {
            let mut buf = [0u8; 8];
            buf[..b.len() - i].copy_from_slice(&b[i..]);
            h = (h.rotate_left(5) ^ u64::from_le_bytes(buf)).wrapping_mul(FIELD_HASH_K);
        }
        (h ^ (h >> 32)) as u32
    }

    /// The unaligned-load fast path must produce the SAME hash as the
    /// byte-fold reference for every length and every byte value — including
    /// the empty name, every tail length 1..=7 both under and over the
    /// one-word boundary, multi-word names, and non-ASCII UTF-8.
    ///
    /// This is the exactness gate for the 2026-12-25 rewrite: the hash is a
    /// filter in `Shape::field_slot`, so a value that disagreed with the
    /// shape's `field_hashes` (which are built by this same function) would
    /// silently stop finding present fields.
    #[test]
    fn fast_hash_equals_the_byte_fold_reference() {
        assert_eq!(field_name_hash(""), reference_field_name_hash(""));
        // Every length 1..=64, over several byte patterns, so every tail
        // length and every word count is covered.
        for len in 1..=64usize {
            let patterns: [&[u8]; 4] = [
                b"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                b"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!!",
                b"\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\x0c\x0d\x0e\x0f\x10\
                  \x11\x12\x13\x14\x15\x16\x17\x18\x19\x1a\x1b\x1c\x1d\x1e\x1f\x20\
                  \x21\x22\x23\x24\x25\x26\x27\x28\x29\x2a\x2b\x2c\x2d\x2e\x2f\x30\
                  \x31\x32\x33\x34\x35\x36\x37\x38\x39\x3a\x3b\x3c\x3d\x3e\x3f\x40",
                b"\x7f\x7e\x7d\x7c\x7b\x7a\x79\x78\x77\x76\x75\x74\x73\x72\x71\x70\
                  \x6f\x6e\x6d\x6c\x6b\x6a\x69\x68\x67\x66\x65\x64\x63\x62\x61\x60\
                  \x5f\x5e\x5d\x5c\x5b\x5a\x59\x58\x57\x56\x55\x54\x53\x52\x51\x50\
                  \x4f\x4e\x4d\x4c\x4b\x4a\x49\x48\x47\x46\x45\x44\x43\x42\x41\x40",
            ];
            for p in patterns {
                let name = std::str::from_utf8(&p[..len]).expect("ascii pattern");
                assert_eq!(field_name_hash(name), reference_field_name_hash(name), "len {len}");
            }
        }
        // The names this engine actually uses: short ASCII fields, the «…»
        // marker keys (2-byte « and »), long names past several words, and
        // names whose length is and is not a multiple of eight.
        for name in [
            "a", "x", "d", "id", "fn", "arg", "link", "pri", "name", "handle",
            "«with»", "«outer»", "«this»", "«idx:0»", "«get»value", "«set»value",
            "constructor", "baseline-env", "«HOLDER»", "prototype", "toString",
            "abcdefgh", "abcdefghi", "abcdefghijklmno", "abcdefghijklmnop",
            "kkkkkkkkkkkkkkkkkkkkkkk", "kkkkkkkkkkkkkkkkkkkkkkkk",
            "kkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkk",
            "uKl", "D3m", "AG6", "J7U", "aPc", "ME6", "MmT", "UOR", "f$W", "_Yb",
        ] {
            assert_eq!(field_name_hash(name), reference_field_name_hash(name), "name {name:?}");
        }
        // Non-ASCII UTF-8 of every length class, including multi-byte
        // characters straddling the 8-byte word boundary.
        for name in ["é", "éé", "éééé", "ééééé", "日本語", "日本語テスト", "«日本語»", "𝄞𝄞"] {
            assert_eq!(field_name_hash(name), reference_field_name_hash(name), "name {name:?}");
        }
    }

    /// Two names that really do collide under this hash must stay distinct as
    /// shapes: the hash is only a filter, so `field_slot` must fall through to
    /// the exact compare and never answer the other name's slot.
    #[test]
    fn colliding_hashes_never_share_a_slot() {
        // Found offline by reimplementing the function and searching 3-letter
        // names: each pair has the SAME `field_name_hash`.
        let pairs = [
            ("uKl", "D3m"),
            ("AG6", "J7U"),
            ("aPc", "ME6"),
            ("MmT", "UOR"),
            ("f$W", "_Yb"),
        ];
        let mut heap = Heap::new();
        for (a, b) in pairs {
            assert_eq!(
                field_name_hash(a),
                field_name_hash(b),
                "{a:?} and {b:?} are supposed to collide"
            );
            let names = vec![a.to_string(), b.to_string()];
            let shape = heap.create_shape(
                "Object".to_string(),
                names.clone(),
                vec![Type::JxValue; 2],
                0,
                ElemKind::PackedObject,
            );
            let s = heap.get_shape(shape).expect("shape");
            assert_eq!(s.field_slot(a), Some(0), "{a:?} must resolve to slot 0");
            assert_eq!(s.field_slot(b), Some(1), "{b:?} must resolve to slot 1");
            // …and the answer is what the plain scan answers.
            assert_eq!(s.field_slot(a), s.field_names.iter().position(|n| n == a));
            assert_eq!(s.field_slot(b), s.field_names.iter().position(|n| n == b));
            // A third name that shares neither the bytes nor (here) the slot
            // must still be absent.
            assert_eq!(s.field_slot("zzz"), None);
        }
    }

    /// The per-shape field hash vector is derived from `field_names` and must
    /// stay exactly the same length, in the same order.
    #[test]
    fn field_hashes_track_field_names() {
        let mut heap = Heap::new();
        let shape = heap.create_shape(
            "Object".to_string(),
            vec!["x".to_string(), "y".to_string(), "«get»z".to_string()],
            vec![Type::JxValue; 3],
            0,
            ElemKind::PackedObject,
        );
        {
            let s = heap.get_shape(shape).expect("shape");
            assert_eq!(s.field_hashes.len(), s.field_names.len());
            for (i, n) in s.field_names.iter().enumerate() {
                assert_eq!(s.field_hashes[i], field_name_hash(n), "slot {i} hash");
            }
        }
        // A transition keeps the two vectors in step too.
        let child = heap.extend_shape(shape, "w");
        let c = heap.get_shape(child).expect("child");
        assert_eq!(c.field_hashes.len(), c.field_names.len());
        assert_eq!(c.field_hashes[3], field_name_hash("w"));
    }

    /// `Shape::field_slot` must answer EXACTLY what the linear scan it
    /// replaces answered, for present, absent and duplicated names, and for
    /// names that are prefixes/extensions of real ones.
    #[test]
    fn field_slot_equals_the_linear_scan() {
        let mut heap = Heap::new();
        let names = vec![
            "a".to_string(),
            "ab".to_string(),
            "abc".to_string(),
            "abcdefgh".to_string(),
            "abcdefghi".to_string(),
            "«get»value".to_string(),
            "a".to_string(), // duplicate: the FIRST occurrence must win
        ];
        let shape = heap.create_shape(
            "Object".to_string(),
            names.clone(),
            vec![Type::JxValue; names.len()],
            0,
            ElemKind::PackedObject,
        );
        let s = heap.get_shape(shape).expect("shape");
        let probes = [
            "a", "ab", "abc", "abcdefgh", "abcdefghi", "«get»value", "b", "", "abcd",
            "abcdefghij", "«get»valu", "value", "abcdefg",
        ];
        for p in probes {
            let want = s.field_names.iter().position(|n| n == p);
            assert_eq!(s.field_slot(p), want, "probe {p:?}");
        }
        assert_eq!(s.field_slot("a"), Some(0), "first occurrence wins");
    }

    /// The wide-descriptor index ([`Shape::field_index`]) must answer exactly
    /// what the linear scan answers — including a duplicated name, a name pair
    /// that collides under `field_name_hash`, and absent names that are
    /// prefixes/extensions of real ones. A hash is never accepted as a match.
    #[test]
    fn wide_descriptor_index_equals_the_linear_scan() {
        let mut heap = Heap::new();
        let mut names: Vec<String> = (0..24).map(|i| format!("k{i}")).collect();
        names.push("k3".to_string()); // duplicate: slot 3 must win over slot 24
        names.push("uKl".to_string());
        names.push("D3m".to_string()); // same `field_name_hash` as "uKl"
        let n = names.len();
        let shape = heap.create_shape(
            "Object".to_string(),
            names.clone(),
            vec![Type::JxValue; n],
            0,
            ElemKind::PackedObject,
        );
        let s = heap.get_shape(shape).expect("shape");
        assert!(
            s.field_names.len() >= FIELD_INDEX_MIN_FIELDS,
            "the wide path is what this test is about"
        );
        for (i, want) in names.iter().enumerate() {
            assert_eq!(
                s.field_slot(want),
                names.iter().position(|x| x == want),
                "name {i} ({want:?})"
            );
        }
        assert_eq!(s.field_slot("k3"), Some(3), "the FIRST occurrence wins");
        assert_eq!(
            s.field_slot("D3m"),
            names.iter().position(|x| x == "D3m"),
            "a colliding hash must not answer the other name's slot"
        );
        for absent in ["", "absent", "k24", "k2x", "uKL", "D3N", "«k0»"] {
            assert_eq!(s.field_slot(absent), None, "absent {absent:?}");
            assert_eq!(
                s.field_slot(absent),
                s.field_names.iter().position(|x| x == absent),
            );
        }
    }

    /// Descriptor retention: the second pass over the same property sequence
    /// must reuse the hidden-class chain the first pass built.
    ///
    /// This is the engine-level guard for the regression that made building
    /// `N` objects of `M` properties O(M²) *per object*: releasing a
    /// descriptor as soon as its only user left it destroyed the very chain
    /// the next object needed (measured 4 381 ms -> 390 ms on a 200x200 probe).
    #[test]
    fn retained_descriptors_are_reused_by_the_next_object() {
        let mut heap = Heap::new();
        let root = heap.create_shape(
            "Object".to_string(), Vec::new(), Vec::new(), 0, ElemKind::PackedObject);
        let mut first = Vec::new();
        let mut cur = root;
        for i in 0..40 {
            cur = heap.extend_shape(cur, &format!("p{i}"));
            first.push(cur);
        }
        // A second object walking the same sequence must land on the SAME ids:
        // a fresh descriptor here would mean the chain was released.
        let mut again = root;
        for (i, want) in first.iter().enumerate() {
            again = heap.extend_shape(again, &format!("p{i}"));
            assert_eq!(again, *want, "descriptor {i} must be reused, not rebuilt");
        }
        for (i, id) in first.iter().enumerate() {
            let s = heap.get_shape(*id).expect("live descriptor");
            assert_eq!(s.field_names.len(), i + 1, "descriptor {i} kept its fields");
            assert_eq!(s.field_slot(&format!("p{i}")), Some(i));
        }
        assert!(heap.shape_retained_bytes() > 0, "the budget is being tracked");
    }

    /// …and the budget still bounds it: once the retained descriptor storage
    /// passes the budget, descriptors no object carries are released (widest
    /// first, i.e. from the newest end of a chain), while the newest
    /// `SHAPE_RECLAIM_NEWEST_GUARD` ids are shielded for in-flight ids.
    #[test]
    fn retention_budget_releases_unused_descriptors() {
        let mut heap = Heap::new();
        heap.set_shape_retain_budget(4096);
        let mut ids = Vec::new();
        for i in 0..320 {
            ids.push(heap.create_shape(
                format!("shape+s{i}"),
                (0..40).map(|j| format!("f{j}")).collect(),
                vec![Type::JxValue; 40],
                0,
                ElemKind::PackedObject,
            ));
        }
        // The budget is acted on by the retirement flush (the same cadence the
        // pre-budget policy released on), so ask for one.
        heap.flush_shape_retire();
        // The newest descriptors are shielded (`SHAPE_RECLAIM_NEWEST_GUARD`)…
        for id in ids.iter().skip(300) {
            assert!(
                heap.get_shape(*id).is_some_and(|s| s.field_names.len() == 40),
                "a descriptor this recent must never be released"
            );
        }
        // …and the oldest, unused ones were released: the accounting shows it.
        let per = shape_descriptor_bytes(heap.get_shape(ids[319]).expect("shielded"));
        assert!(per > 0);
        assert!(
            heap.shape_retained_bytes() <= per * 319,
            "at least one descriptor was released ({} bytes retained)",
            heap.shape_retained_bytes()
        );
        assert!(
            ids.iter().take(64).any(|id| heap
                .get_shape(*id)
                .is_some_and(|s| s.field_names.is_empty())),
            "the oldest unused descriptors are the ones released"
        );
    }

    /// A hash collision must NEVER be accepted as a match: the name compare is
    /// still required, so a colliding entry falls through to the real slot.
    ///
    /// The collision has to be built against the *query's own* hash:
    /// `field_slot` hashes the probe and compares that with every entry, so a
    /// descriptor whose entries all carry the probe's hash is the only state in
    /// which the hash gate admits a wrong slot and the string compare has to
    /// reject it. Overwriting the entries with an arbitrary constant instead
    /// (as this test used to) breaks the descriptor's own invariant
    /// `field_hashes[i] == field_name_hash(field_names[i])`, so NO probe can
    /// match any entry — an inconsistent descriptor answering `None` is the
    /// fail-closed behaviour `mismatched_vectors_fall_back_to_the_name_scan`
    /// pins, not a collision.
    #[test]
    fn a_hash_collision_falls_through_to_the_string_compare() {
        let names = vec!["alpha".to_string(), "beta".to_string(), "gamma".to_string()];
        // Every entry carries `probe`'s hash: the worst possible collision for
        // that one probe, so every slot passes the hash gate and only
        // `field_name_eq` can pick the answer.
        let colliding = |probe: &str| -> Shape {
            let mut s = Shape::new(
                1,
                "Object".into(),
                names.clone(),
                vec![Type::JxValue; 3],
                0,
                ElemKind::PackedObject,
            );
            for h in s.field_hashes.iter_mut() {
                *h = field_name_hash(probe);
            }
            s
        };
        // Present names answer their real slot *through the string compare*:
        // for `beta` the gate admits index 0 first, the compare rejects it, and
        // only then is index 1 accepted.
        assert_eq!(colliding("beta").field_slot("beta"), Some(1));
        assert_eq!(colliding("gamma").field_slot("gamma"), Some(2));
        assert_eq!(colliding("alpha").field_slot("alpha"), Some(0));
        // An ABSENT name whose hash collides with every entry: all three slots
        // pass the gate and all three are rejected by the compare.
        assert_eq!(colliding("delta").field_slot("delta"), None, "colliding hash, absent name");
        assert_eq!(colliding("").field_slot(""), None);

        // And the converse: a name that is not in the list and does not collide
        // with the entries is rejected by the hash alone.
        let exact = Shape::new(
            1,
            "Object".into(),
            names.clone(),
            vec![Type::JxValue; 3],
            0,
            ElemKind::PackedObject,
        );
        assert_eq!(exact.field_slot("Alpha"), None);
        assert_eq!(exact.field_slot("beta"), Some(1), "the colliding-free path still answers");
    }

    /// A descriptor whose vectors are out of step (only reachable from a
    /// hand-built literal) still answers from the names alone.
    #[test]
    fn mismatched_vectors_fall_back_to_the_name_scan() {
        let mut shape = Shape::new(
            1,
            "Object".into(),
            vec!["p".to_string(), "q".to_string()],
            vec![Type::JxValue; 2],
            0,
            ElemKind::PackedObject,
        );
        shape.field_hashes = Vec::new();
        assert_eq!(shape.field_slot("p"), Some(0));
        assert_eq!(shape.field_slot("q"), Some(1));
        assert_eq!(shape.field_slot("r"), None);
    }

    /// Retiring a descriptor drops its derived hash vector with its names.
    #[test]
    fn retirement_clears_field_hashes() {
        let mut heap = Heap::new();
        let shape = heap.create_shape(
            "Object".to_string(),
            vec!["only".to_string()],
            vec![Type::JxValue],
            0,
            ElemKind::PackedObject,
        );
        heap.retire_shape(shape);
        let s = heap.get_shape(shape).expect("retired descriptor still resolves");
        assert!(s.field_names.is_empty());
        assert!(s.field_hashes.is_empty(), "derived vector dropped with its names");
        assert_eq!(s.field_slot("only"), None);
    }
}
