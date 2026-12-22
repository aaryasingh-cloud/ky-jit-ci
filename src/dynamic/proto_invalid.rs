// JX-IR Prototype Mutation Invalidation — Phase 9 (Dynamic Extension)
// Epoch-based invalidation for prototype chain changes
//
// Wired to REAL prototype objects: a prototype is a heap object whose header
// carries a guard word (`[u16 shape_id | u16 flags]`, the same word
// `GuardShape` compares and `backend::x86_64::object_guard_word` reads off a
// live object). Each registered prototype object owns a *validity cell*
// (an epoch counter). A write to that object — the entry point is
// [`notify_prototype_write`] / [`InvalidationManager::mutate_prototype_object`]
// — bumps the cell's epoch and invalidates every IC entry that references the
// prototype's validity cell: entries keyed on the shape with a stale epoch,
// and entries whose recorded prototype chain names the shape. Over-
// invalidation is safe; under-invalidation is not, so the unknown-object path
// falls back to a global invalidation.

use crate::ir::{Module, Function, Block, Op, VReg, BId, FId, ShapeId, Type};
use std::sync::atomic::AtomicPtr;
use crate::region::{Region, ArenaVec};
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicBool, Ordering};
use crate::ic::full_ic::IcManager;
use std::collections::HashMap;
use std::sync::OnceLock;

// ---------------------------------------------------------------------------
// Per-object "registered prototype" flag
// ---------------------------------------------------------------------------
//
// The hook the backend emits after every field store exists to invalidate
// IC/PIC entries when an object *registered as a prototype* is mutated. To
// make that check cheap, registration is recorded on the object itself: one
// bit of the header's flags half-word.
//
// The guard word at header offset 0 is `[u16 shape_id | u16 flags]`. The
// flags half-word's LOW BYTE carries an array's element kind
// (`elem_kind_from_flags` masks `flags & 0xff`; `GuardWord::elem_kind` masks
// `& 0x7`), so bit 8 of the flags half-word — the byte at header offset +3,
// bit 24 of the 32-bit guard word — is free for every object kind. The
// backend writes the whole 8-byte header at allocation with the flags half
// zeroed (the shape rides in the low bytes of the stored word), and the GC's
// `init_header` takes the flags explicitly, so every freshly allocated object
// has the bit clear; only `mark_proto_registered` sets it.

/// The registered-prototype flag in the header's flags half-word.
pub const PROTO_REGISTERED_FLAG: u16 = 0x0100;

/// The same bit as a mask over the 32-bit guard word, for emitted code that
/// loads the whole word and tests the one bit.
pub const PROTO_REGISTERED_FLAG_WORD: u32 = (PROTO_REGISTERED_FLAG as u32) << 16;

/// True when `obj` is a readable heap object carrying the registered-prototype
/// flag; `None` when the pointer cannot be a heap object (null or not
/// 8-aligned — the same test `object_guard_word` applies before it
/// dereferences a header).
pub fn object_proto_registered(obj: *const u8) -> Option<bool> {
    let guard = crate::backend::x86_64::object_guard_word(obj)?;
    Some(guard.flags() & PROTO_REGISTERED_FLAG != 0)
}

/// Set the registered-prototype flag on a real heap object. No-op for a
/// pointer that cannot be a heap object.
pub fn mark_proto_registered(obj: *mut u8) {
    if obj.is_null() || (obj as usize) & 7 != 0 {
        return;
    }
    unsafe {
        // The flags half-word sits at header offset +2.
        let flags = (obj as *mut u16).add(1);
        *flags |= PROTO_REGISTERED_FLAG;
    }
}

/// Prototype Mutation Invalidation System
///
/// Each shape family has an epoch counter.
/// When prototype mutates, epoch increments.
/// ICs/guards carry epoch; mismatch → invalidate → recompile.
/// Bounded: max 3 invalidations per shape before megamorphic.

/// Global epoch counter for each shape family
#[derive(Debug)]
pub struct ProtoEpochTable {
    epochs: Vec<AtomicU32>,
    invalidation_counts: Vec<AtomicU32>,
}

impl ProtoEpochTable {
    pub fn new(num_shapes: usize) -> Self {
        Self {
            epochs: (0..num_shapes).map(|_| AtomicU32::new(0)).collect(),
            invalidation_counts: (0..num_shapes).map(|_| AtomicU32::new(0)).collect(),
        }
    }

    pub fn get_epoch(&self, shape: ShapeId) -> u32 {
        self.epochs.get(shape.0 as usize).map(|e| e.load(Ordering::Acquire)).unwrap_or(0)
    }

    pub fn increment_epoch(&self, shape: ShapeId) -> (u32, u32) {
        let new_epoch = self.epochs[shape.0 as usize].fetch_add(1, Ordering::AcqRel) + 1;
        let invalidations = self.invalidation_counts[shape.0 as usize].fetch_add(1, Ordering::AcqRel) + 1;
        (new_epoch, invalidations)
    }

    pub fn invalidation_count(&self, shape: ShapeId) -> u32 {
        self.invalidation_counts[shape.0 as usize].load(Ordering::Acquire)
    }

    pub fn should_megamorphic(&self, shape: ShapeId) -> bool {
        self.invalidation_count(shape) >= 3
    }

    pub fn resize(&mut self, new_size: usize) {
        let current = self.epochs.len();
        if new_size > current {
            self.epochs.extend((current..new_size).map(|_| AtomicU32::new(0)));
            self.invalidation_counts.extend((current..new_size).map(|_| AtomicU32::new(0)));
        }
    }
}

/// Growable epoch table behind a lock, for the manager (which hands out
/// epochs from `&self` methods while callbacks fire).
#[derive(Debug)]
pub struct MutableEpochTable {
    inner: std::sync::RwLock<ProtoEpochTable>,
}

impl MutableEpochTable {
    pub fn new(num_shapes: usize) -> Self {
        Self { inner: std::sync::RwLock::new(ProtoEpochTable::new(num_shapes)) }
    }
    pub fn get_epoch(&self, shape: ShapeId) -> u32 {
        self.inner.read().unwrap_or_else(|p| p.into_inner()).get_epoch(shape)
    }
    pub fn increment_epoch(&self, shape: ShapeId) -> (u32, u32) {
        let mut t = self.inner.write().unwrap_or_else(|p| p.into_inner());
        t.resize(shape.0 as usize + 1);
        t.increment_epoch(shape)
    }
    pub fn invalidation_count(&self, shape: ShapeId) -> u32 {
        self.inner.read().unwrap_or_else(|p| p.into_inner()).invalidation_count(shape)
    }
    pub fn should_megamorphic(&self, shape: ShapeId) -> bool {
        self.invalidation_count(shape) >= 3
    }
}

/// Prototype Mutation Operation
#[derive(Debug, Clone)]
pub struct ProtoMutateOp {
    pub object: VReg,
    pub old_proto: VReg,
    pub new_proto: VReg,
}

/// ProtoMutation Lowering
pub struct ProtoMutationLowering<'a> {
    region: &'a mut Region,
    module: &'a mut Module,
    epoch_table: &'a ProtoEpochTable,
}

impl<'a> ProtoMutationLowering<'a> {
    pub fn new(region: &'a mut Region, module: &'a mut Module, epoch_table: &'a ProtoEpochTable) -> Self {
        Self { region, module, epoch_table }
    }

    /// Lower prototype mutation to IR
    pub fn lower(&mut self, func: &mut Function, op: ProtoMutateOp) -> VReg {
        let block = &mut func.blocks[func.entry.0 as usize];

        // 1. Emit ProtoMutate op
        let mutate_vreg = block.add_op(Op::ProtoMutate { object: op.object });

        // 2. Invalidate epoch for the object's shape
        // (In real impl, would get shape from object type)
        // self.epoch_table.increment_epoch(shape);

        // 3. Invalidate all ICs for affected shapes
        // (Would call IcManager::invalidate_shape)

        mutate_vreg
    }
}

/// Epoch Guard for ICs and speculative optimizations
#[derive(Debug, Clone)]
pub struct EpochGuard {
    pub shape: ShapeId,
    pub epoch: u32,
    pub ic_index: usize,  // Which IC to invalidate on mismatch
}

impl EpochGuard {
    pub fn new(shape: ShapeId, epoch: u32, ic_index: usize) -> Self {
        Self { shape, epoch, ic_index }
    }

    /// Check if guard still valid
    pub fn check(&self, epoch_table: &ProtoEpochTable) -> bool {
        epoch_table.get_epoch(self.shape) == self.epoch
    }
}

/// Epoch-Aware IC (extends FullIc from Phase 7)
pub mod epoch_ic {
    use super::*;
    use crate::ic::full_ic::{FullIc, IcEntry, IcState};

    pub struct EpochAwareIc {
        pub base: FullIc,
        pub epoch_guards: Vec<EpochGuard>,
    }

    impl EpochAwareIc {
        pub fn new() -> Self {
            Self { base: FullIc::new(), epoch_guards: Vec::new() }
        }

        pub fn lookup(&self, shape: ShapeId, epoch: u32, proto_chain: &[(ShapeId, u32)], epoch_table: &ProtoEpochTable) -> Option<FId> {
            // First check epoch guards
            for guard in &self.epoch_guards {
                if guard.shape == shape && !guard.check(epoch_table) {
                    return None; // Epoch mismatch → miss
                }
            }
            // Then normal IC lookup
            self.base.lookup(shape, epoch, proto_chain)
        }

        pub fn add_entry(&mut self, shape: ShapeId, target: FId, epoch: u32, proto_chain: Vec<(ShapeId, u32)>, epoch_table: &ProtoEpochTable) {
            // Record epoch guard for this entry
            self.epoch_guards.push(EpochGuard::new(shape, epoch, self.base.entries.len()));
            self.base.add_entry(shape, target, epoch, proto_chain);
        }
    }
}

// ---------------------------------------------------------------------------
// Real prototype objects and their validity cells
// ---------------------------------------------------------------------------

/// The validity cell one real prototype object owns: the epoch a guard or IC
/// entry must match for the prototype chain it recorded to still be valid.
#[derive(Debug)]
pub struct PrototypeValidityCell {
    /// The shape the prototype object's header carries (read off the real
    /// object, never derived from a VReg).
    pub shape: ShapeId,
    /// Bumped on every write to the prototype object.
    pub epoch: AtomicU32,
    /// How many times this cell has been invalidated (megamorphic bound).
    pub invalidation_count: AtomicU32,
}

/// Registry of real prototype objects → validity cells, keyed by the object
/// pointer. Registration reads the guard word off the object's live header
/// (`backend::x86_64::object_guard_word`), so the cell's shape is the shape a
/// real object actually carries.
#[derive(Debug, Default)]
pub struct PrototypeRegistry {
    by_object: HashMap<usize, usize>,
    cells: Vec<PrototypeValidityCell>,
}

impl PrototypeRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a real heap object as a prototype. Returns the cell index,
    /// or `None` when the pointer cannot be a heap object (null or not
    /// 8-aligned — the same test `object_guard_word` applies before it
    /// dereferences a header).
    pub fn register_object(&mut self, obj: *mut u8) -> Option<usize> {
        let guard = crate::backend::x86_64::object_guard_word(obj as *const u8)?;
        // Registration is recorded on the object itself, so the emitted
        // store path's inline flag check sees it without a locked lookup.
        mark_proto_registered(obj);
        let shape = ShapeId(guard.shape_id());
        let key = obj as usize;
        if let Some(&idx) = self.by_object.get(&key) {
            return Some(idx);
        }
        let idx = self.cells.len();
        self.cells.push(PrototypeValidityCell {
            shape,
            epoch: AtomicU32::new(0),
            invalidation_count: AtomicU32::new(0),
        });
        self.by_object.insert(key, idx);
        Some(idx)
    }

    pub fn cell_for_object(&self, obj: *mut u8) -> Option<usize> {
        self.by_object.get(&(obj as usize)).copied()
    }

    pub fn epoch_of(&self, obj: *mut u8) -> Option<u32> {
        self.cell_for_object(obj).map(|i| self.cells[i].epoch.load(Ordering::Acquire))
    }

    pub fn shape_of(&self, obj: *mut u8) -> Option<ShapeId> {
        self.cell_for_object(obj).map(|i| self.cells[i].shape)
    }

    pub fn len(&self) -> usize {
        self.cells.len()
    }

    pub fn is_empty(&self) -> bool {
        self.cells.is_empty()
    }
}

/// Invalidation Propagation
///
/// When a prototype mutates, we need to:
/// 1. Increment epoch for the shape
/// 2. Invalidate all ICs caching that shape
/// 3. Invalidate all compiled code with epoch guards for that shape
/// 4. If invalidation count > 3, mark shape as megamorphic

pub struct InvalidationManager {
    epoch_table: MutableEpochTable,
    registry: PrototypeRegistry,
    invalidation_callbacks: Vec<Box<dyn Fn(ShapeId, u32) + Send + Sync>>,
}

impl InvalidationManager {
    pub fn new(num_shapes: usize) -> Self {
        Self {
            epoch_table: MutableEpochTable::new(num_shapes),
            registry: PrototypeRegistry::new(),
            invalidation_callbacks: Vec::new(),
        }
    }

    pub fn register_callback(&mut self, callback: Box<dyn Fn(ShapeId, u32) + Send + Sync>) {
        self.invalidation_callbacks.push(callback);
    }

    pub fn mutate_prototype(&mut self, shape: ShapeId) -> InvalidationResult {
        let (new_epoch, invalidation_count) = self.epoch_table.increment_epoch(shape);

        // Fire callbacks (invalidate ICs, compiled code, etc.)
        for callback in &self.invalidation_callbacks {
            callback(shape, new_epoch);
        }

        let megamorphic = invalidation_count >= 3;

        InvalidationResult {
            shape,
            new_epoch,
            invalidation_count,
            megamorphic,
        }
    }

    pub fn get_epoch(&self, shape: ShapeId) -> u32 {
        self.epoch_table.get_epoch(shape)
    }

    pub fn registry(&self) -> &PrototypeRegistry {
        &self.registry
    }

    /// Register a real prototype object (reads its header's guard word).
    pub fn register_prototype_object(&mut self, obj: *mut u8) -> Option<ShapeId> {
        self.registry.register_object(obj).map(|i| self.registry.cells_shape(i))
    }

    /// The wired runtime entry point for a write to a prototype object.
    ///
    /// `obj` is the real heap object that was written. The manager resolves
    /// its validity cell (registering the object from its live header word
    /// on first sight), bumps the cell's epoch, and invalidates every IC
    /// entry referencing that prototype's validity cell:
    ///   - `IcManager::invalidate_shape` drops entries keyed on the shape
    ///     whose recorded epoch is now stale (mono/poly entries and
    ///     megamorphic buckets alike);
    ///   - additionally, every entry whose recorded *prototype chain* names
    ///     the mutated shape is dropped (over-invalidation: a stale chain can
    ///     never hit once the epoch moved, and dropping it early is sound).
    ///
    /// A pointer that cannot be a heap object (null / misaligned) takes the
    /// conservative path: global IC invalidation. Over-invalidation is safe;
    /// under-invalidation is not.
    pub fn mutate_prototype_object(
        &mut self,
        obj: *mut u8,
        ic_manager: &mut IcManager,
    ) -> Option<InvalidationResult> {
        let cell = match self.registry.cell_for_object(obj) {
            Some(c) => Some(c),
            None => self.registry.register_object(obj),
        };
        let Some(cell) = cell else {
            // Not a readable heap object: we cannot know which prototype was
            // written, so invalidate everything (the safe direction).
            ic_manager.invalidate_all();
            return None;
        };
        let shape = self.registry.cells_shape(cell);
        let result = self.mutate_prototype(shape);
        Self::invalidate_ic_entries_for_prototype(ic_manager, shape, result.new_epoch);
        // Keep the object's own validity cell in step with the shape epoch.
        self.registry.bump_cell(cell);
        Some(result)
    }

    /// Invalidate every IC entry referencing `shape`'s validity cell.
    pub fn invalidate_ic_entries_for_prototype(
        ic_manager: &mut IcManager,
        shape: ShapeId,
        new_epoch: u32,
    ) {
        // Entries keyed on the shape with a stale epoch (and megamorphic
        // buckets keyed on it) — this is the bulk-invalidation walk the T2
        // compiler's registry performs.
        ic_manager.invalidate_shape(shape, new_epoch);
        // Entries whose recorded prototype chain references the mutated
        // prototype: a stale chain never matches a lookup that carries the
        // new epoch, and dropping the entry early is always sound.
        for ic in &mut ic_manager.ics {
            ic.entries.retain(|e| !e.proto_chain.iter().any(|(s, _)| *s == shape));
        }
    }
}

impl PrototypeRegistry {
    fn cells_shape(&self, idx: usize) -> ShapeId {
        self.cells[idx].shape
    }
    fn bump_cell(&mut self, idx: usize) {
        self.cells[idx].epoch.fetch_add(1, Ordering::AcqRel);
        self.cells[idx].invalidation_count.fetch_add(1, Ordering::AcqRel);
    }
}

#[derive(Debug, Clone)]
pub struct InvalidationResult {
    pub shape: ShapeId,
    pub new_epoch: u32,
    pub invalidation_count: u32,
    pub megamorphic: bool,
}

/// The single call a prototype-write path (a store to a prototype object, or
/// the `jx_proto_mutate` runtime helper the backend emits for
/// `Op::ProtoMutate`) makes: bump the real object's validity-cell epoch and
/// invalidate every IC entry referencing it.
pub fn notify_prototype_write(
    obj: *mut u8,
    invalid: &mut InvalidationManager,
    ic_manager: &mut IcManager,
) -> Option<InvalidationResult> {
    invalid.mutate_prototype_object(obj, ic_manager)
}

// ---------------------------------------------------------------------------
// Process-global hub: reachable from generated code / the driver without a
// manager handle (the backend's `jx_proto_mutate` symbol and the driver's
// store path live in files outside this module's ownership).
// ---------------------------------------------------------------------------

/// Global prototype-invalidation hub: per-shape epochs plus listener hooks.
/// Listeners are plain `fn` pointers so the hub is `Sync` and callable from
/// any thread; a listener that needs an `IcManager` registers a shim that
/// forwards into it.
///
/// The epoch table is a fixed `Vec<AtomicU32>` indexed by the shape id (a
/// u16, so 65536 entries), which makes a bump a single atomic RMW with no
/// lock — the property the emitted store path's hook relies on to stay
/// cheap. The listener list is behind a `RwLock` that is only taken when a
/// listener is registered or fired.
pub struct GlobalProtoHub {
    epochs: Vec<AtomicU32>,
    /// The largest shape id ever bumped, so `invalidate_all` knows its range.
    max_shape: AtomicU32,
    listeners: std::sync::RwLock<Vec<fn(ShapeId, u32)>>,
}

impl GlobalProtoHub {
    fn new() -> Self {
        Self {
            epochs: (0..=u16::MAX as u32).map(|_| AtomicU32::new(0)).collect(),
            max_shape: AtomicU32::new(0),
            listeners: std::sync::RwLock::new(Vec::new()),
        }
    }

    /// Bump `shape`'s epoch and return the new value. Lock-free.
    fn bump(&self, shape: ShapeId) -> u32 {
        self.max_shape.fetch_max(shape.0 as u32, Ordering::Relaxed);
        self.epochs[shape.0 as usize].fetch_add(1, Ordering::AcqRel) + 1
    }

    /// The current epoch of `shape`. Lock-free.
    fn epoch(&self, shape: ShapeId) -> u32 {
        self.epochs[shape.0 as usize].load(Ordering::Acquire)
    }

    /// Fire every registered listener with `shape` and its new epoch.
    fn fire(&self, shape: ShapeId, epoch: u32) {
        let ls = self.listeners.read().unwrap_or_else(|p| p.into_inner());
        for l in ls.iter() {
            l(shape, epoch);
        }
    }

    /// Conservative global invalidation: bump and fire every shape seen so far.
    fn invalidate_all(&self) {
        let max = self.max_shape.load(Ordering::Relaxed);
        for s in 0..=max {
            let shape = ShapeId(s as u16);
            let new = self.bump(shape);
            self.fire(shape, new);
        }
    }
}

static GLOBAL_PROTO_HUB: OnceLock<GlobalProtoHub> = OnceLock::new();

/// The process-global prototype-invalidation hub.
pub fn global_proto_hub() -> &'static GlobalProtoHub {
    GLOBAL_PROTO_HUB.get_or_init(GlobalProtoHub::new)
}

/// Register a process-global invalidation listener (fired with the mutated
/// shape and its new epoch on every full-path prototype write).
pub fn register_global_listener(f: fn(ShapeId, u32)) {
    let hub = global_proto_hub();
    let mut ls = hub.listeners.write().unwrap_or_else(|p| p.into_inner());
    ls.push(f);
}

/// The current global epoch of a shape (0 when never mutated).
pub fn global_epoch(shape: ShapeId) -> u32 {
    global_proto_hub().epoch(shape)
}

/// Global entry point for a write to a real prototype object: reads the
/// guard word off the object's live header, bumps that shape's global epoch
/// and fires every registered listener. Returns `(shape, new_epoch)`, or
/// `None` after a conservative global invalidation when the pointer cannot
/// be a heap object.
///
/// This is the FULL path: it fires the listeners unconditionally, so it is
/// what a write to an object that may be a registered prototype must take.
/// The emitted store path's hook (`jx_proto_mutate`) uses the flag check in
/// [`proto_write_hook`] to skip the listener walk for objects that are
/// provably not registered prototypes.
pub fn notify_prototype_write_global(obj: *mut u8) -> Option<(ShapeId, u32)> {
    match crate::backend::x86_64::object_guard_word(obj as *const u8) {
        Some(guard) => {
            let shape = ShapeId(guard.shape_id());
            let hub = global_proto_hub();
            let new_epoch = hub.bump(shape);
            // A write that reaches the full path marks the object as a
            // registered prototype, so every later store-path write to it
            // takes the full path as well.
            mark_proto_registered(obj);
            hub.fire(shape, new_epoch);
            Some((shape, new_epoch))
        }
        None => {
            global_proto_hub().invalidate_all();
            None
        }
    }
}

/// The runtime hook generated code calls after a store to an object field,
/// and the symbol the freestanding backend resolves for `Op::ProtoMutate`
/// (`emit_runtime_call(dst, "jx_proto_mutate", &[object])`).
///
/// It bumps the written object's shape epoch in the global hub, which fires
/// every registered listener — including the live-PIC listener
/// (`tiers::t2_pic::invalidate_live_pics_epoch`) — so mono/poly entries keyed
/// on the shape with a stale epoch, megamorphic buckets, and
/// proto-chain-referencing entries are all retired. Over-invalidation is
/// safe; under-invalidation is not, so an unreadable pointer takes the
/// hub's conservative global-invalidation path.
#[no_mangle]
pub extern "sysv64" fn jx_proto_mutate(obj: u64) -> u64 {
    proto_write_hook(obj as *mut u8);
    0
}

/// Rust-callable form of [`jx_proto_mutate`]: notify the global hub that
/// `obj` (a real heap object, or an unreadable pointer) was written.
///
/// Fast path: a readable object whose header carries no
/// registered-prototype flag cannot be a registered prototype. A field
/// store never rewrites the guard word, so every IC/PIC entry keyed on the
/// object's guard word stays valid, and an unregistered object cannot appear
/// in any recorded prototype chain — so the write needs no invalidation.
/// The shape epoch still bumps (the hook's observable contract), but the
/// listener walk — the expensive part — is skipped. A flagged object, or an
/// unreadable pointer, takes the full [`notify_prototype_write_global`] path.
pub fn proto_write_hook(obj: *mut u8) {
    if let Some(guard) = crate::backend::x86_64::object_guard_word(obj as *const u8) {
        if guard.flags() & PROTO_REGISTERED_FLAG == 0 {
            global_proto_hub().bump(ShapeId(guard.shape_id()));
            return;
        }
    }
    notify_prototype_write_global(obj);
}

/// Compiled Code Invalidation
///
/// T1 code with epoch guards must be invalidated on prototype mutation.
/// Uses atomic pointer swap for safe concurrent invalidation: an invalidated
/// slot's pointer is nulled and its flag set, so a reader that still holds
/// the old pointer can check `is_invalidated` before calling it (the
/// dispatcher's demotion path does exactly that, falling back to the T2
/// correctness floor).

pub struct CodeInvalidator {
    /// Map from shape → list of code slots to invalidate
    invalidation_map: Vec<Vec<CodeSlot>>,
}

#[derive(Debug)]
struct CodeSlot {
    code: AtomicPtr<CompiledCode>,
    /// The pointer as registered, kept so `is_invalidated` can still name the
    /// code after `invalidate_shape` has nulled `code`.
    orig: usize,
    invalidated: AtomicBool,
}

impl CodeInvalidator {
    pub fn new(num_shapes: usize) -> Self {
        Self { invalidation_map: (0..num_shapes).map(|_| Vec::new()).collect() }
    }

    pub fn register_code(&mut self, shape: ShapeId, code: *mut CompiledCode) {
        let idx = shape.0 as usize;
        while self.invalidation_map.len() <= idx {
            self.invalidation_map.push(Vec::new());
        }
        self.invalidation_map[idx].push(CodeSlot {
            code: AtomicPtr::new(code),
            orig: code as usize,
            invalidated: AtomicBool::new(false),
        });
    }

    pub fn invalidate_shape(&mut self, shape: ShapeId, _new_epoch: u32) {
        let idx = shape.0 as usize;
        if idx >= self.invalidation_map.len() {
            return;
        }
        for slot in &self.invalidation_map[idx] {
            // Flag first, then null the pointer: a reader that sees the flag
            // knows the code must not be entered.
            slot.invalidated.store(true, Ordering::Release);
            slot.code.store(std::ptr::null_mut(), Ordering::Release);
        }
    }

    /// True when `code` was registered for some shape and has been
    /// invalidated by a prototype mutation.
    pub fn is_invalidated(&self, code: *const CompiledCode) -> bool {
        let key = code as usize;
        self.invalidation_map.iter().any(|slots| {
            slots.iter().any(|s| s.invalidated.load(Ordering::Acquire) && s.orig == key)
        })
    }
}

/// `CompiledCode` is defined once, in `ssa::braun`, and re-exported here so the
/// invalidation machinery shares the single owning definition (AGENTS.md
/// rule 11). Epoch guards are tracked per code object by `CodeInvalidator`
/// callers, not inside the code buffer itself.
pub use crate::ssa::braun::CompiledCode;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gc::generational::{GcConfig, GcHeap};
    use crate::ic::full_ic::{IcKind, FullIc};
    use crate::ir::types::GuardWord;
    use std::sync::Arc;

    fn gc_heap() -> GcHeap {
        GcHeap::new(GcConfig { nursery_size: 1 << 20, ..Default::default() })
    }

    /// Allocate a real prototype object carrying `shape_id` and read the
    /// guard word its header actually carries.
    fn real_proto(heap: &mut GcHeap, shape_id: u16) -> (*mut u8, GuardWord) {
        let obj = heap.allocate(16, shape_id, 0);
        assert!(!obj.is_null(), "the heap must hand out a real object");
        let guard = crate::backend::x86_64::object_guard_word(obj as *const u8)
            .expect("a real heap object is 8-aligned");
        (obj as *mut u8, guard)
    }

    #[test]
    fn test_epoch_table() {
        let table = ProtoEpochTable::new(10);
        assert_eq!(table.get_epoch(ShapeId(5)), 0);

        table.increment_epoch(ShapeId(5));
        assert_eq!(table.get_epoch(ShapeId(5)), 1);

        table.increment_epoch(ShapeId(5));
        assert_eq!(table.get_epoch(ShapeId(5)), 2);
    }

    #[test]
    fn test_megamorphic_threshold() {
        let table = ProtoEpochTable::new(10);
        for _ in 0..3 {
            table.increment_epoch(ShapeId(1));
        }
        assert!(table.should_megamorphic(ShapeId(1)));
    }

    #[test]
    fn test_epoch_guard() {
        let table = ProtoEpochTable::new(10);
        let guard = EpochGuard::new(ShapeId(1), 0, 0);
        assert!(guard.check(&table));

        table.increment_epoch(ShapeId(1));
        assert!(!guard.check(&table));
    }

    #[test]
    fn test_invalidation_manager() {
        use std::sync::atomic::Ordering;
        use std::sync::Arc;
        let mut mgr = InvalidationManager::new(10);
        let called = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let called_clone = called.clone();
        mgr.register_callback(Box::new(move |shape, epoch| {
            assert_eq!(shape, ShapeId(1));
            assert_eq!(epoch, 1);
            called_clone.store(true, Ordering::Relaxed);
        }));

        let result = mgr.mutate_prototype(ShapeId(1));
        assert!(called.load(Ordering::Relaxed));
        assert_eq!(result.new_epoch, 1);
        assert_eq!(result.invalidation_count, 1);
        assert!(!result.megamorphic);
    }

    // ------------------------------------------------------------------
    // Wired invalidation: real prototype object → epoch bump → IC entries
    // referencing the prototype's validity cell are invalidated.
    // ------------------------------------------------------------------

    #[test]
    fn test_prototype_write_bumps_epoch_and_invalidates_ic_entries() {
        let mut heap = gc_heap();
        let (proto, guard) = real_proto(&mut heap, 9);
        assert_eq!(guard.shape_id(), 9);

        let mut mgr = InvalidationManager::new(16);
        let mut ics = IcManager::new();

        // An IC entry recorded from the real prototype's guard word at epoch 0.
        let ic = ics.get_or_create(IcKind::Load, 0);
        ic.record(guard, FId(3), 0, vec![(ShapeId(9), 0)]);
        assert_eq!(ic.lookup_guard_word(guard, 0, &[(ShapeId(9), 0)]), Some(FId(3)));

        // An unrelated site/shape, which must survive (precision check).
        let ic2 = ics.get_or_create(IcKind::Call, 1);
        let other = GuardWord::new(5, 0);
        ic2.record(other, FId(7), 0, vec![]);

        // The write to the prototype object.
        let result = mgr.mutate_prototype_object(proto, &mut ics).expect("a real object");
        assert_eq!(result.shape, ShapeId(9));
        assert_eq!(result.new_epoch, 1);
        assert_eq!(mgr.get_epoch(ShapeId(9)), 1);
        assert_eq!(mgr.registry().epoch_of(proto), Some(1));

        // Every IC entry referencing the prototype's validity cell is gone:
        // the shape-keyed entry was dropped...
        assert_eq!(ics.get_ic(0).unwrap().entry_count(), 0);
        // ...so a lookup at the new epoch misses (never a stale hit)...
        assert_eq!(ics.get_ic(0).unwrap().lookup_guard_word(guard, 1, &[(ShapeId(9), 1)]), None);
        // ...and a lookup at the stale epoch misses too.
        assert_eq!(ics.get_ic(0).unwrap().lookup_guard_word(guard, 0, &[(ShapeId(9), 0)]), None);
        // The unrelated site still hits: invalidation was precise, not global.
        assert_eq!(ics.get_ic(1).unwrap().lookup_guard_word(other, 0, &[]), Some(FId(7)));
    }

    #[test]
    fn test_entry_whose_proto_chain_names_the_mutated_prototype_is_dropped() {
        let mut heap = gc_heap();
        let (proto, _guard) = real_proto(&mut heap, 9);

        let mut mgr = InvalidationManager::new(16);
        let mut ics = IcManager::new();
        // Entry keyed on a DIFFERENT shape (3) but whose recorded prototype
        // chain references the mutated prototype (9).
        {
            let ic = ics.get_or_create(IcKind::Load, 0);
            let w3 = GuardWord::new(3, 0);
            ic.record(w3, FId(11), 0, vec![(ShapeId(3), 0), (ShapeId(9), 0)]);
            assert_eq!(ic.entries.len(), 1);
        }

        mgr.mutate_prototype_object(proto, &mut ics).unwrap();
        assert_eq!(
            ics.get_ic(0).unwrap().entries.len(),
            0,
            "a chain referencing the mutated prototype must not survive"
        );
    }

    #[test]
    fn test_megamorphic_buckets_for_the_prototype_are_invalidated() {
        let mut heap = gc_heap();
        let (proto, guard9) = real_proto(&mut heap, 9);

        let mut mgr = InvalidationManager::new(64);
        let mut ics = IcManager::new();
        {
            let ic = ics.get_or_create(IcKind::Call, 0);
            // Drive the site megamorphic with 17 real shapes, shape 9 among them.
            for i in 0..17u16 {
                let w = if i == 8 { guard9 } else { GuardWord::new(i + 1, 0) };
                ic.record(w, FId(i as u32 + 1), 0, vec![]);
            }
            assert_eq!(ic.state, crate::ic::full_ic::IcState::Megamorphic);
            assert_eq!(ic.lookup_guard_word(guard9, 0, &[]), Some(FId(9)));
        }

        let result = mgr.mutate_prototype_object(proto, &mut ics).unwrap();
        assert_eq!(result.new_epoch, 1);
        let ic = ics.get_ic(0).unwrap();
        // The megamorphic bucket for the mutated shape is gone at the new
        // epoch; a stale-epoch probe must not hit either.
        assert_eq!(ic.lookup_guard_word(guard9, 1, &[]), None);
        assert_eq!(ic.lookup_guard_word(guard9, 0, &[]), None);
        // Other shapes' buckets survive.
        assert_eq!(ic.lookup_guard_word(GuardWord::new(1, 0), 0, &[]), Some(FId(1)));
    }

    #[test]
    fn test_unreadable_object_takes_the_conservative_global_path() {
        let mut mgr = InvalidationManager::new(16);
        let mut ics = IcManager::new();
        let ic = ics.get_or_create(IcKind::Load, 0);
        ic.record(GuardWord::new(4, 0), FId(2), 0, vec![]);

        // Null pointer: cannot know which prototype was written → invalidate all.
        let result = mgr.mutate_prototype_object(std::ptr::null_mut(), &mut ics);
        assert!(result.is_none());
        assert_eq!(ics.get_ic(0).unwrap().state, crate::ic::full_ic::IcState::Uninitialized);
        assert_eq!(ics.get_ic(0).unwrap().entry_count(), 0);
    }

    #[test]
    fn test_notify_prototype_write_entry_point() {
        let mut heap = gc_heap();
        let (proto, guard) = real_proto(&mut heap, 21);
        let mut mgr = InvalidationManager::new(32);
        let mut ics = IcManager::new();
        ics.get_or_create(IcKind::Store, 0).record(guard, FId(5), 0, vec![]);

        let result = notify_prototype_write(proto, &mut mgr, &mut ics).unwrap();
        assert_eq!(result.shape, ShapeId(21));
        assert_eq!(result.new_epoch, 1);
        assert_eq!(ics.get_ic(0).unwrap().entry_count(), 0);
    }

    #[test]
    fn test_global_hub_fires_listeners_and_bumps_epoch() {
        static FIRED: AtomicU32 = AtomicU32::new(0);
        static LAST_SHAPE: AtomicU32 = AtomicU32::new(0);
        fn listener(shape: ShapeId, _epoch: u32) {
            LAST_SHAPE.store(shape.0 as u32, Ordering::Relaxed);
            FIRED.fetch_add(1, Ordering::Relaxed);
        }
        register_global_listener(listener);

        let mut heap = gc_heap();
        let (proto, guard) = real_proto(&mut heap, 33);
        let before = FIRED.load(Ordering::Relaxed);

        let r1 = notify_prototype_write_global(proto).expect("a real object");
        assert_eq!(r1, (ShapeId(guard.shape_id()), 1));
        let r2 = notify_prototype_write_global(proto).unwrap();
        assert_eq!(r2.1, 2, "every write bumps the epoch");
        assert!(FIRED.load(Ordering::Relaxed) >= before + 2, "listeners fired");
        assert_eq!(LAST_SHAPE.load(Ordering::Relaxed), 33);
        assert!(global_epoch(ShapeId(33)) >= 2);

        // A non-object pointer takes the conservative global path.
        assert!(notify_prototype_write_global(std::ptr::null_mut()).is_none());
    }

    #[test]
    fn test_code_invalidator_marks_registered_code() {
        let mut inv = CodeInvalidator::new(8);
        let fake = 0x1000 as *mut CompiledCode;
        inv.register_code(ShapeId(2), fake);
        assert!(!inv.is_invalidated(fake));
        inv.invalidate_shape(ShapeId(2), 1);
        assert!(inv.is_invalidated(fake), "invalidated code must be reported");
        // A different shape's code is untouched.
        let other = 0x2000 as *mut CompiledCode;
        inv.register_code(ShapeId(3), other);
        assert!(!inv.is_invalidated(other));
    }

    // ------------------------------------------------------------------
    // Per-object registered-prototype flag
    // ------------------------------------------------------------------

    #[test]
    fn test_proto_flag_round_trip_on_a_real_object() {
        let mut heap = gc_heap();
        let (proto, _guard) = real_proto(&mut heap, 41);
        // A fresh object carries the flag clear; the pointer test agrees.
        assert_eq!(object_proto_registered(proto as *const u8), Some(false));
        mark_proto_registered(proto);
        assert_eq!(object_proto_registered(proto as *const u8), Some(true));
        // The guard word's shape half is untouched by the flag.
        assert_eq!(
            crate::backend::x86_64::object_guard_word(proto as *const u8).unwrap().shape_id(),
            41
        );
        // The element kind still decodes from the low byte only.
        assert_eq!(
            crate::backend::x86_64::object_guard_word(proto as *const u8).unwrap().flags() & 0xff,
            0
        );
        // Unreadable pointers report None, never a flag read.
        assert_eq!(object_proto_registered(std::ptr::null()), None);
        assert_eq!(object_proto_registered(1 as *const u8), None);
        // Marking an unreadable pointer is a no-op, not a fault.
        mark_proto_registered(std::ptr::null_mut());
        mark_proto_registered(3 as *mut u8);
    }

    #[test]
    fn test_register_object_sets_the_flag() {
        let mut heap = gc_heap();
        let (proto, _guard) = real_proto(&mut heap, 43);
        assert_eq!(object_proto_registered(proto as *const u8), Some(false));
        let mut mgr = InvalidationManager::new(64);
        mgr.register_prototype_object(proto);
        assert_eq!(object_proto_registered(proto as *const u8), Some(true));
    }

    #[test]
    fn test_store_hook_skips_listeners_for_unflagged_object_but_bumps_epoch() {
        static FIRED: AtomicU32 = AtomicU32::new(0);
        fn listener(_shape: ShapeId, _epoch: u32) {
            FIRED.fetch_add(1, Ordering::Relaxed);
        }
        register_global_listener(listener);

        let mut heap = gc_heap();
        let (obj, guard) = real_proto(&mut heap, 45);
        let shape = ShapeId(guard.shape_id());
        let fired_before = FIRED.load(Ordering::Relaxed);
        let epoch_before = global_epoch(shape);

        // The emitted store path's hook on an unflagged object: epoch bumps
        // (the hook's observable contract) but no listener fires.
        proto_write_hook(obj);
        assert_eq!(global_epoch(shape), epoch_before + 1);
        assert_eq!(FIRED.load(Ordering::Relaxed), fired_before, "no listener on the fast path");

        // Once the object is registered, the same hook takes the full path.
        mark_proto_registered(obj);
        proto_write_hook(obj);
        assert_eq!(global_epoch(shape), epoch_before + 2);
        assert!(FIRED.load(Ordering::Relaxed) > fired_before, "flagged object fires listeners");

        // The full entry point fires for any readable object, flagged or not.
        let (obj2, guard2) = real_proto(&mut heap, 46);
        let fired_before = FIRED.load(Ordering::Relaxed);
        let r = notify_prototype_write_global(obj2).expect("a real object");
        assert_eq!(r.0, ShapeId(guard2.shape_id()));
        assert!(FIRED.load(Ordering::Relaxed) > fired_before);
        // ...and it marks the object, so the store hook now takes the full path.
        assert_eq!(object_proto_registered(obj2 as *const u8), Some(true));
    }
}
