//! Borrowed, canonical semantic-runtime access surface for execution owners.
//!
//! This is a *view* of the existing `runtime::value::Heap`, not a second
//! heap, object representation, or interpreter. All objects use the same
//! `Value`, `ObjectRef`, `HeapObject`, and immutable shape IDs as JX-VM.
//!
//! These methods deliberately implement only callback-free *storage* access.
//! ECMAScript [[Get]], [[Set]], [[DefineOwnProperty]], Proxies, accessors,
//! typed-array exotic checks, and abrupt guest calls stay on the existing
//! verified VM continuation path. Do not dispatch observable property
//! operations through raw slots.
//!
//! The VM owns its live frame/callback/closure/module roots and relocation.
//! `trace_reachable` is a side-effect-free tracing hook, NOT permission to
//! compact a running VM without remapping every execution root.

use crate::runtime::object::{proto_of, PropertyDesc};
use crate::runtime::value::{CanonicalRoot, Heap, HeapObject, ObjectRef, Value};

/// Non-root object identity tagged with its semantic heap owner and epoch.
/// Native/VM callers must remap VM roots at a moving safepoint and rebind.
/// This is not a stable native GcHandle or a second object payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScopedObjectId {
    owner: u64,
    epoch: u64,
    object: ObjectRef,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RuntimeAccessError {
    ForeignHeap,
    StaleRelocationEpoch,
    InvalidOrReleasedRoot,
    UnrootedObjectValue,
    InvalidObject(ObjectRef),
    InvalidSlot { object: ObjectRef, index: usize },
}

/// A short-lived borrow of the one canonical semantic heap.
///
/// Agent 2 can use it to access callback-free storage without allocating
/// parallel object state. Agent 3 remains responsible for observable guest
/// property dispatch, callback roots, and continuation resumption.
pub struct RuntimeContext<'heap> {
    heap: &'heap mut Heap,
}

impl<'heap> RuntimeContext<'heap> {
    pub fn from_heap(heap: &'heap mut Heap) -> Self {
        Self { heap }
    }

    #[inline]
    pub fn object_count(&self) -> usize {
        self.heap.object_count()
    }

    /// Only bind untagged VM roots already validated to belong to THIS heap.
    /// ObjectRef(pub usize) alone cannot prove owner identity.
    pub fn scope_existing_vm_root(&self, object: ObjectRef) -> Result<ScopedObjectId, RuntimeAccessError> {
        self.check_object(object)?;
        Ok(ScopedObjectId { owner: self.heap.owner_id(), epoch: self.heap.relocation_epoch(), object })
    }

    /// New allocation in the one existing semantic owner, not a shadow heap.
    /// The VM must still protect the object as a root before collecting.
    pub fn try_allocate_scoped(&mut self, shape_id: u32, count: usize) -> Result<ScopedObjectId, String> {
        let object = self.try_allocate(shape_id, count)?;
        self.scope_existing_vm_root(object).map_err(|e| format!("invalid scoped allocation: {e:?}"))
    }

    /// Reject cross-isolate aliases and stale pre-relocation raw indexes.
    pub fn resolve_scoped(&self, id: ScopedObjectId) -> Result<ObjectRef, RuntimeAccessError> {
        if id.owner != self.heap.owner_id() { return Err(RuntimeAccessError::ForeignHeap); }
        if id.epoch != self.heap.relocation_epoch() { return Err(RuntimeAccessError::StaleRelocationEpoch); }
        self.check_object(id.object)?;
        Ok(id.object)
    }

    /// Create a strong, generation-checked root to a VM object. Native users
    /// must not retain a bare ObjectRef or dereference it across a safepoint.
    pub fn pin_verified_root(&mut self, id: ScopedObjectId) -> Result<CanonicalRoot, RuntimeAccessError> {
        let obj = self.resolve_scoped(id)?;
        self.heap.pin_root(obj).ok_or(RuntimeAccessError::InvalidObject(obj))
    }

    /// Native-facing root token, resolving to the SAME VM object payload,
    /// after any semantic moving collection. Never a generational::GcHandle.
    pub fn resolve_root(&self, root: CanonicalRoot) -> Result<ObjectRef, RuntimeAccessError> {
        self.heap.resolve_root(root).ok_or(RuntimeAccessError::InvalidOrReleasedRoot)
    }

    pub fn release_root(&mut self, root: CanonicalRoot) -> bool {
        self.heap.release_root(root)
    }

    pub fn same_root_object(&self, a: CanonicalRoot, b: CanonicalRoot) -> Result<bool, RuntimeAccessError> {
        self.heap.same_root_object(a, b).ok_or(RuntimeAccessError::InvalidOrReleasedRoot)
    }

    /// Raw slot load; borrowed values may not outlive an allocation/callback.
    pub fn read_root_slot(&self, root: CanonicalRoot, index: usize) -> Result<&Value, RuntimeAccessError> {
        self.read_inline_slot(self.resolve_root(root)?, index)
    }

    /// Scalar-only native slot store. References MUST be supplied as pinned
    /// roots through store_root_reference. Closures/bound methods require
    /// Agent 2/3's guest-call/continuation-aware semantic ABI instead.
    pub fn store_root_scalar(&mut self, root: CanonicalRoot, index: usize, value: Value)
        -> Result<(), RuntimeAccessError>
    {
        if matches!(value, Value::Object(_) | Value::Closure { .. } | Value::BuiltinMethod { .. }) {
            return Err(RuntimeAccessError::UnrootedObjectValue);
        }
        self.write_inline_slot(self.resolve_root(root)?, index, value)
    }

    /// Reference store via two strong roots. The indexed semantic STW tracer
    /// follows Value::Object on every collection; a future generational
    /// migration MUST route this through the existing native GC's write
    /// barrier, not bypass GcHeap::store_native_slot.
    pub fn store_root_reference(&mut self, owner: CanonicalRoot, index: usize, child: CanonicalRoot)
        -> Result<(), RuntimeAccessError>
    {
        let object = self.resolve_root(owner)?;
        let referent = self.resolve_root(child)?;
        self.write_inline_slot(object, index, Value::Object(referent))
    }

    /// Loading a reference creates a fresh independent strong root, protecting
    /// the referent if the container is released before the next safepoint.
    pub fn load_root_reference(&mut self, owner: CanonicalRoot, index: usize)
        -> Result<CanonicalRoot, RuntimeAccessError>
    {
        let referent = match self.read_root_slot(owner, index)? {
            Value::Object(o) => *o,
            _ => return Err(RuntimeAccessError::UnrootedObjectValue),
        };
        self.heap.pin_root(referent).ok_or(RuntimeAccessError::InvalidObject(referent))
    }

    pub fn active_root_count(&self) -> usize {
        self.heap.active_root_count()
    }

    pub fn read_scoped_slot(&self, id: ScopedObjectId, index: usize) -> Result<&Value, RuntimeAccessError> {
        self.read_inline_slot(self.resolve_scoped(id)?, index)
    }

    pub fn write_scoped_slot(&mut self, id: ScopedObjectId, index: usize, value: Value) -> Result<(), RuntimeAccessError> {
        let object = self.resolve_scoped(id)?;
        self.write_inline_slot(object, index, value)
    }

    #[inline]
    fn check_object(&self, object: ObjectRef) -> Result<(), RuntimeAccessError> {
        if object.0 < self.heap.object_count() {
            Ok(())
        } else {
            Err(RuntimeAccessError::InvalidObject(object))
        }
    }

    pub fn object(&self, object: ObjectRef) -> Result<&HeapObject, RuntimeAccessError> {
        self.check_object(object)?;
        Ok(self.heap.get(object))
    }

    pub fn shape_id(&self, object: ObjectRef) -> Result<u32, RuntimeAccessError> {
        Ok(self.object(object)?.shape_id)
    }

    /// Allocate directly into the canonical semantic heap. Caller must
    /// register the result in a VM root before any collection can occur.
    pub fn try_allocate(
        &mut self,
        shape_id: u32,
        field_count: usize,
    ) -> Result<ObjectRef, String> {
        if self.heap.get_shape(shape_id).is_none() {
            return Err("invalid canonical shape ID".into());
        }
        self.heap.try_allocate(shape_id, field_count)
    }

    /// Raw inline data field, not an ECMAScript property read.
    pub fn read_inline_slot(
        &self,
        object: ObjectRef,
        index: usize,
    ) -> Result<&Value, RuntimeAccessError> {
        self.object(object)?
            .fields
            .get(index)
            .ok_or(RuntimeAccessError::InvalidSlot { object, index })
    }

    /// Raw inline data field, not [[Set]] and not an accessor invocation.
    /// This semantic arena's stop-the-world collector traces Value references
    /// directly. Native GC fields use `store_native_slot` and its barriers.
    pub fn write_inline_slot(
        &mut self,
        object: ObjectRef,
        index: usize,
        value: Value,
    ) -> Result<(), RuntimeAccessError> {
        self.check_object(object)?;
        let field = self.heap.get_mut(object)
            .fields
            .get_mut(index)
            .ok_or(RuntimeAccessError::InvalidSlot { object, index })?;
        *field = value;
        Ok(())
    }

    pub fn ordinary_prototype(
        &self,
        object: ObjectRef,
    ) -> Result<Option<ObjectRef>, RuntimeAccessError> {
        Ok(proto_of(self.object(object)?))
    }

    /// Existing canonical Array named-descriptor storage. Do not call
    /// getters or derive [[Get]] semantics from this descriptor.
    pub fn array_named_descriptor(
        &self,
        object: ObjectRef,
        key: &str,
    ) -> Result<Option<&PropertyDesc>, RuntimeAccessError> {
        self.check_object(object)?;
        Ok(self.heap.array_named_property(object, key))
    }

    pub fn array_length(&self, object: ObjectRef) -> Result<usize, RuntimeAccessError> {
        self.check_object(object)?;
        Ok(self.heap.array_length(object))
    }

    pub fn collection_due(&self) -> bool {
        self.heap.collection_due()
    }

    /// Inspect canonical reachability using the complete root set provided
    /// by the caller; does not collect or move objects. Execution owners must
    /// enumerate frames, callbacks, exceptions, modules and parked generators.
    pub fn trace_reachable(&self, roots: &[Value]) -> Vec<bool> {
        let mut objects = Vec::new();
        for v in roots {
            v.visit_object_refs(&mut |o| objects.push(o));
        }
        self.heap.mark_reachable(&objects)
    }
}

/// Native-facing **ordinary own-data storage** routed to the existing
/// `runtime::heap::Heap` and its ONE native GcHeap allocation owner.
///
/// This is NOT a second heap or an additional object payload. Its physical
/// allocation, roots, slot bytes, and write barriers are exactly those of the
/// already-existing native collector. The current JX-VM still uses the indexed
/// semantic heap: until Agent 2/3 switch ordinary VM allocations and property
/// helpers to this owner, this is a *migration seam*, NOT unified execution.
///
/// Only fixed-shape, inline, typed own-data slots are admitted here.
/// Dynamic descriptors/prototype/accessors/Proxy/Array/typed arrays require the
/// callback-capable shared semantic and continuation ABI; they fail closed.
use crate::gc::generational::{GcHandle, SlotLayout, INTERNAL_WEAKMAP_SHAPE_ID};
use crate::runtime::heap::{Heap as NativeHeap, NativeField};
use crate::runtime::layout::LayoutShapeId;

/// The root id is the collector's GcHandle, *never* a semantic ObjectRef.
pub type CanonicalPhysicalRoot = GcHandle;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeOrdinaryError {
    InvalidOrForeignRoot,
    InvalidShape,
    NonOrdinaryObject,
    MissingOwnSlot,
    OutOfLineStorage,
    ShapeMaskMismatch,
    TypeMismatch,
    UnrootedOrForeignReference,
}

/// A borrowed, callback-free ordinary-object storage view over the existing
/// native generational GcHeap. No separate allocation, sidecar or heap map.
pub struct NativeOrdinaryContext<'gc> {
    heap: &'gc mut NativeHeap,
}

impl<'gc> NativeOrdinaryContext<'gc> {
    pub fn from_native_heap(heap: &'gc mut NativeHeap) -> Self {
        Self { heap }
    }

    /// Validate the shape/pointer mask and all values *before* allocation.
    /// On success, pin the new object before returning (no safepoint between
    /// native allocation and handle registration). Caller owns the strong root.
    pub fn allocate_rooted(
        &mut self, shape: LayoutShapeId, fields: &[NativeField],
    ) -> Result<CanonicalPhysicalRoot, NativeOrdinaryError> {
        let id = u16::try_from(shape.0).map_err(|_| NativeOrdinaryError::InvalidShape)?;
        if id == 0 || id >= INTERNAL_WEAKMAP_SHAPE_ID {
            return Err(NativeOrdinaryError::InvalidShape);
        }
        let layout = self.heap.get_layout(shape).ok_or(NativeOrdinaryError::InvalidShape)?;
        if fields.len() != layout.fields.len()
            || layout.fields.iter().any(|f| !f.is_fixed_offset || f.size != 8)
        {
            return Err(NativeOrdinaryError::OutOfLineStorage);
        }
        let mask = self.heap.gc().native_shape_mask(id).ok_or(NativeOrdinaryError::ShapeMaskMismatch)?;
        if mask.len() != fields.len()
            || layout.fields.iter().zip(mask).any(|(field, &is_ref)| field.is_gc_ref != is_ref)
        {
            return Err(NativeOrdinaryError::ShapeMaskMismatch);
        }
        for (&is_ref, value) in mask.iter().zip(fields.iter()) {
            match (is_ref, value) {
                (false, NativeField::Bits(_)) | (true, NativeField::NullReference) => (),
                (true, NativeField::Reference(child)) => {
                    if self.heap.resolve_native_handle(*child).is_none() {
                        return Err(NativeOrdinaryError::UnrootedOrForeignReference);
                    }
                }
                _ => return Err(NativeOrdinaryError::TypeMismatch),
            }
        }
        // The existing native allocator is the SOLE object-payload owner.
        // It already re-resolves input handles following collection and applies
        // native GC write barriers for reference-valued initial fields.
        let raw = self.heap.allocate_object_fields(shape, fields);
        Ok(self.heap.pin_native_object(raw))
    }

    pub fn resolve_root(
        &self, root: CanonicalPhysicalRoot,
    ) -> Result<crate::runtime::heap::ObjectRef, NativeOrdinaryError> {
        self.heap.resolve_native_handle(root)
            .ok_or(NativeOrdinaryError::InvalidOrForeignRoot)
    }

    pub fn release_root(&mut self, root: CanonicalPhysicalRoot) -> bool {
        self.heap.release_native_handle(root)
    }

    /// Create a second independent rooted alias to the exact SAME native
    /// object. Neither alias carries an unprotected pointer over a safepoint.
    pub fn pin_alias(
        &mut self, root: CanonicalPhysicalRoot,
    ) -> Result<CanonicalPhysicalRoot, NativeOrdinaryError> {
        let current = self.resolve_root(root)?;
        Ok(self.heap.pin_native_object(current))
    }

    /// Two independently pinned roots compare by current physical referent,
    /// not by token slot/generation. The GC keeps their current pointers equal
    /// after nursery evacuation and major compaction.
    pub fn same_object(
        &self, a: CanonicalPhysicalRoot, b: CanonicalPhysicalRoot,
    ) -> Result<bool, NativeOrdinaryError> {
        Ok(self.resolve_root(a)? == self.resolve_root(b)?)
    }

    /// Return a checked inline own-data slot index and its exact GC pointer mask.
    /// This is explicitly NOT JavaScript [[Get]] or [[Set]].
    fn own_slot(
        &self, owner: CanonicalPhysicalRoot, key: &str,
    ) -> Result<(usize, bool), NativeOrdinaryError> {
        let raw = self.resolve_root(owner)?;
        let obj = raw.as_ptr();
        let layout_kind = self.heap.gc().slot_layout(obj);
        let SlotLayout::Fields { count } = layout_kind else {
            return Err(NativeOrdinaryError::NonOrdinaryObject);
        };
        let id = unsafe { (*obj).shape_id };
        let layout = self.heap.get_layout(LayoutShapeId(u32::from(id)))
            .ok_or(NativeOrdinaryError::InvalidShape)?;
        if layout.fields.len() != count {
            return Err(NativeOrdinaryError::ShapeMaskMismatch);
        }
        let i = layout.fields.iter().position(|field| field.name == key)
            .ok_or(NativeOrdinaryError::MissingOwnSlot)?;
        let field = &layout.fields[i];
        if !field.is_fixed_offset || field.size != 8 {
            return Err(NativeOrdinaryError::OutOfLineStorage);
        }
        let mask = self.heap.gc().native_shape_mask(id)
            .ok_or(NativeOrdinaryError::ShapeMaskMismatch)?;
        if mask.len() != count || mask[i] != field.is_gc_ref {
            return Err(NativeOrdinaryError::ShapeMaskMismatch);
        }
        Ok((i, field.is_gc_ref))
    }

    /// A newly loaded reference returns an independent strong root and must
    /// be explicitly released on normal AND abrupt completion paths.
    pub fn load_own_data(
        &mut self, owner: CanonicalPhysicalRoot, key: &str,
    ) -> Result<NativeField, NativeOrdinaryError> {
        let (i, _) = self.own_slot(owner, key)?;
        Ok(self.heap.load_native_slot(owner, i))
    }

    /// Validate all arguments before storing; the existing collector's
    /// `store_native_slot` applies remembered-set and SATB barriers.
    /// A stale/cross-heap child or an incorrect typed slot is never written.
    pub fn store_own_data(
        &mut self, owner: CanonicalPhysicalRoot, key: &str, value: NativeField,
    ) -> Result<(), NativeOrdinaryError> {
        let (i, is_ref) = self.own_slot(owner, key)?;
        match (is_ref, value) {
            (false, NativeField::Bits(_)) | (true, NativeField::NullReference) => (),
            (true, NativeField::Reference(child)) => {
                self.resolve_root(child)
                    .map_err(|_| NativeOrdinaryError::UnrootedOrForeignReference)?;
            }
            _ => return Err(NativeOrdinaryError::TypeMismatch),
        }
        self.heap.store_native_slot(owner, i, value);
        Ok(())
    }

    /// Index-addressed form of [`Self::own_slot`].
    ///
    /// A caller that already holds the certified inline slot index (the
    /// compiled helper ABI carries `(root, index)`) must not pay a name
    /// round-trip: the name-addressed form built a fresh `String` for the
    /// field, hashed it, and then searched the layout for the position it had
    /// just come from. This resolves the same slot with the same layout/mask
    /// proof and **no allocation**.
    ///
    /// Fail-closed on a duplicate field name: the name-addressed path resolves
    /// the *first* position carrying the name, which for a duplicated name is
    /// not the index the caller asked for. Rather than silently retarget the
    /// store/load, refuse (a shape cannot reach this state; a hand-built
    /// layout that does is declined, never guessed).
    pub fn own_slot_at(
        &self, owner: CanonicalPhysicalRoot, index: usize,
    ) -> Result<(usize, bool), NativeOrdinaryError> {
        let raw = self.resolve_root(owner)?;
        let obj = raw.as_ptr();
        let layout_kind = self.heap.gc().slot_layout(obj);
        let SlotLayout::Fields { count } = layout_kind else {
            return Err(NativeOrdinaryError::NonOrdinaryObject);
        };
        let id = unsafe { (*obj).shape_id };
        let layout = self.heap.get_layout(LayoutShapeId(u32::from(id)))
            .ok_or(NativeOrdinaryError::InvalidShape)?;
        if layout.fields.len() != count {
            return Err(NativeOrdinaryError::ShapeMaskMismatch);
        }
        let field = layout.fields.get(index)
            .ok_or(NativeOrdinaryError::MissingOwnSlot)?;
        if !field.is_fixed_offset || field.size != 8 {
            return Err(NativeOrdinaryError::OutOfLineStorage);
        }
        // Same resolution the name-addressed path performed, kept only as a
        // uniqueness proof: a name that resolves to another position means the
        // layout is ambiguous, so the index cannot be trusted.
        if layout.fields.iter().position(|f| f.name == field.name) != Some(index) {
            return Err(NativeOrdinaryError::ShapeMaskMismatch);
        }
        let mask = self.heap.gc().native_shape_mask(id)
            .ok_or(NativeOrdinaryError::ShapeMaskMismatch)?;
        if mask.len() != count || mask.get(index) != Some(&field.is_gc_ref) {
            return Err(NativeOrdinaryError::ShapeMaskMismatch);
        }
        Ok((index, field.is_gc_ref))
    }

    /// Index-addressed [`Self::load_own_data`]. Same strong-root contract for
    /// a reference slot; no field-name `String` is built.
    pub fn load_own_data_at(
        &mut self, owner: CanonicalPhysicalRoot, index: usize,
    ) -> Result<NativeField, NativeOrdinaryError> {
        let (i, _) = self.own_slot_at(owner, index)?;
        Ok(self.heap.load_native_slot(owner, i))
    }

    /// Index-addressed [`Self::store_own_data`]. Same typed-slot and
    /// child-root validation, and the same collector barrier, as the
    /// name-addressed form.
    pub fn store_own_data_at(
        &mut self, owner: CanonicalPhysicalRoot, index: usize, value: NativeField,
    ) -> Result<(), NativeOrdinaryError> {
        let (i, is_ref) = self.own_slot_at(owner, index)?;
        match (is_ref, value) {
            (false, NativeField::Bits(_)) | (true, NativeField::NullReference) => (),
            (true, NativeField::Reference(child)) => {
                self.resolve_root(child)
                    .map_err(|_| NativeOrdinaryError::UnrootedOrForeignReference)?;
            }
            _ => return Err(NativeOrdinaryError::TypeMismatch),
        }
        self.heap.store_native_slot(owner, i, value);
        Ok(())
    }
}

#[cfg(test)]
mod agent1_runtime_context_tests {
    use super::*;
    use crate::ir::types::{ElemKind, Type};
    use crate::runtime::object::{set_proto_link, PropertyDesc};

    fn heap_with_shape() -> (Heap, u32) {
        let mut heap = Heap::new();
        let shape = heap.create_shape(
            "Object".into(),
            vec!["first".into(), "second".into()],
            vec![Type::JxValue, Type::JxValue],
            0,
            ElemKind::PackedObject,
        );
        (heap, shape)
    }

    #[test]
    fn scoped_refs_reject_cross_heap_alias_and_cannot_write() {
        let (mut ha, sa) = heap_with_shape();
        let (mut hb, sb) = heap_with_shape();
        let mut a = RuntimeContext::from_heap(&mut ha);
        let mut b = RuntimeContext::from_heap(&mut hb);
        let ia = a.try_allocate_scoped(sa, 1).unwrap();
        let ib = b.try_allocate_scoped(sb, 1).unwrap();
        assert_eq!(a.resolve_scoped(ia).unwrap(), b.resolve_scoped(ib).unwrap());
        assert_eq!(b.read_scoped_slot(ia, 0), Err(RuntimeAccessError::ForeignHeap));
        assert_eq!(a.write_scoped_slot(ib, 0, Value::Null), Err(RuntimeAccessError::ForeignHeap));
        assert_eq!(a.read_scoped_slot(ia, 0).unwrap(), &Value::Undefined);
        assert_eq!(b.read_scoped_slot(ib, 0).unwrap(), &Value::Undefined);
    }

    #[test]
    fn scoped_ref_rejects_stale_epoch_after_moving_compaction() {
        let (mut heap, shape) = heap_with_shape();
        let dead = heap.allocate(shape, 1);
        let alive = heap.allocate(shape, 1);
        heap.get_mut(alive).fields[0] = Value::Int(42);
        let owner = heap.owner_id();
        let epoch = heap.relocation_epoch();
        let stale = RuntimeContext::from_heap(&mut heap).scope_existing_vm_root(alive).unwrap();
        let live = heap.mark_reachable(&[alive]);
        let (mut moved, remap) = heap.compact_live(&live, &[alive]).unwrap();
        assert_eq!(moved.owner_id(), owner);
        assert_eq!(moved.relocation_epoch(), epoch + 1);
        assert_eq!(remap[dead.0], usize::MAX);
        let mut ctx = RuntimeContext::from_heap(&mut moved);
        assert_eq!(ctx.read_scoped_slot(stale, 0), Err(RuntimeAccessError::StaleRelocationEpoch));
        let rebound = ctx.scope_existing_vm_root(ObjectRef(remap[alive.0])).unwrap();
        assert_eq!(ctx.read_scoped_slot(rebound, 0).unwrap(), &Value::Int(42));
        ctx.write_scoped_slot(rebound, 0, Value::Int(43)).unwrap();
        assert_eq!(ctx.read_scoped_slot(rebound, 0).unwrap(), &Value::Int(43));
    }

    #[test]
    fn round53_pinned_roots_reject_cross_heap_and_stale_reused_slot() {
        let (mut ha, sa) = heap_with_shape();
        let (mut hb, sb) = heap_with_shape();
        let (a, another) = {
            let mut c = RuntimeContext::from_heap(&mut ha);
            let obj = c.try_allocate_scoped(sa, 2).unwrap();
            let a = c.pin_verified_root(obj).unwrap();
            let another = c.pin_verified_root(obj).unwrap();
            assert_eq!(c.same_root_object(a, another), Ok(true));
            (a, another)
        };
        let mut other = RuntimeContext::from_heap(&mut hb);
        let scoped_b = other.try_allocate_scoped(sb, 2).unwrap();
        let b = other.pin_verified_root(scoped_b).unwrap();
        assert_eq!(other.resolve_root(a), Err(RuntimeAccessError::InvalidOrReleasedRoot));
        assert_eq!(other.same_root_object(a, b), Err(RuntimeAccessError::InvalidOrReleasedRoot));
        assert!(!other.release_root(a));
        assert_eq!(other.active_root_count(), 1);
        let mut ctx = RuntimeContext::from_heap(&mut ha);
        assert_eq!(ctx.same_root_object(a, another), Ok(true));
        assert!(ctx.release_root(a));
        assert!(!ctx.release_root(a));
        assert_eq!(ctx.resolve_root(a), Err(RuntimeAccessError::InvalidOrReleasedRoot));
        let scoped_replacement = ctx.try_allocate_scoped(sa, 2).unwrap();
        let replacement = ctx.pin_verified_root(scoped_replacement).unwrap();
        assert_eq!(ctx.resolve_root(a), Err(RuntimeAccessError::InvalidOrReleasedRoot));
        assert_eq!(ctx.same_root_object(replacement, another), Ok(false));
        assert!(ctx.release_root(replacement));
        assert!(ctx.release_root(another));
        assert_eq!(ctx.active_root_count(), 0);
    }

    #[test]
    fn round53_strong_root_preserves_array_descriptors_and_prototype_on_move() {
        let (mut heap, shape) = heap_with_shape();
        // The 300 dead objects make the pinned tree move to a smaller index.
        for _ in 0..300 { heap.allocate(shape, 1); }
        let parent = heap.allocate(shape, 1);
        let child = heap.allocate(shape, 1);
        let named_target = heap.allocate(shape, 1);
        heap.get_mut(child).fields[0] = Value::Int(37);
        heap.get_mut(named_target).fields[0] = Value::Int(42);
        set_proto_link(heap.get_mut(parent), Some(child));
        heap.set_array_logical_length(parent, 1024);
        heap.set_array_named_property(parent, "saved".into(), PropertyDesc {
            value: Some(Value::Object(named_target)),
            enumerable: Some(true), writable: Some(true),
            configurable: Some(true), ..Default::default()
        });
        let old = parent;
        let (root, stale) = {
            let mut ctx = RuntimeContext::from_heap(&mut heap);
            let stale = ctx.scope_existing_vm_root(parent).unwrap();
            (ctx.pin_verified_root(stale).unwrap(), stale)
        };
        let live = heap.mark_reachable(&[]);
        assert_eq!(live.iter().filter(|&&x| x).count(), 3);
        assert!(heap.compact_live(&vec![false; heap.object_count()], &[]).is_none(),
            "a bogus liveness map must not discard a pinned root");
        let (mut moved, remap) = heap.compact_live(&live, &[]).unwrap();
        assert_ne!(ObjectRef(remap[old.0]), old);
        let mut ctx = RuntimeContext::from_heap(&mut moved);
        let current = ctx.resolve_root(root).unwrap();
        assert_eq!(ctx.scope_existing_vm_root(current).unwrap(),
                   ctx.scope_existing_vm_root(ObjectRef(remap[parent.0])).unwrap());
        assert_eq!(ctx.read_scoped_slot(stale, 0), Err(RuntimeAccessError::StaleRelocationEpoch));
        assert_eq!(ctx.ordinary_prototype(current).unwrap(), Some(ObjectRef(remap[child.0])));
        assert_eq!(ctx.array_length(current), Ok(1024));
        let descriptor = ctx.array_named_descriptor(current, "saved").unwrap().unwrap();
        assert_eq!(descriptor.value, Some(Value::Object(ObjectRef(remap[named_target.0]))));
        assert!(ctx.release_root(root));
        let post = ctx.trace_reachable(&[]);
        assert!(post.iter().all(|x| !*x), "all roots and sidecars may now die");
    }

    #[test]
    fn round53_reference_store_and_load_use_independent_strong_roots() {
        let (mut heap, shape) = heap_with_shape();
        let mut ctx = RuntimeContext::from_heap(&mut heap);
        let parent = ctx.try_allocate_scoped(shape, 2).unwrap();
        let child = ctx.try_allocate_scoped(shape, 1).unwrap();
        let root_parent = ctx.pin_verified_root(parent).unwrap();
        let root_child = ctx.pin_verified_root(child).unwrap();
        assert_eq!(ctx.store_root_scalar(root_parent, 0, Value::Object(ctx.resolve_root(root_child).unwrap())),
                   Err(RuntimeAccessError::UnrootedObjectValue));
        assert!(ctx.store_root_reference(root_parent, 0, root_child).is_ok());
        let loaded = ctx.load_root_reference(root_parent, 0).unwrap();
        assert_eq!(ctx.same_root_object(loaded, root_child), Ok(true));
        assert!(ctx.release_root(root_child));
        assert_eq!(ctx.resolve_root(root_child), Err(RuntimeAccessError::InvalidOrReleasedRoot));
        assert!(ctx.release_root(root_parent));
        // The returned root remains strong after BOTH earlier roots release.
        assert_eq!(ctx.active_root_count(), 1);
        let targets = ctx.trace_reachable(&[]);
        assert_eq!(targets.iter().filter(|&&x| x).count(), 1);
        assert!(ctx.release_root(loaded));
        assert_eq!(ctx.trace_reachable(&[]).iter().filter(|&&x| x).count(), 0);
    }

    #[test]
    fn round53_handle_round_trip_across_real_vm_moving_gc() {
        use crate::vm::interpreter::Interpreter;
        let mut vm = Interpreter::new();
        let shape = vm.object_shape();
        for _ in 0..3000 { vm.heap.allocate(shape, 1); }
        let parent = vm.heap.allocate(shape, 1);
        let child = vm.heap.allocate(shape, 1);
        vm.heap.get_mut(parent).fields[0] = Value::Object(child);
        vm.heap.get_mut(child).fields[0] = Value::Int(42);
        let (root, stale) = {
            let mut ctx = RuntimeContext::from_heap(&mut vm.heap);
            let stale = ctx.scope_existing_vm_root(parent).unwrap();
            (ctx.pin_verified_root(stale).unwrap(), stale)
        };
        let stats = vm.collect_garbage(&[]);
        assert!(stats.compacted, "this is the VM's real root/compaction path");
        let mut ctx = RuntimeContext::from_heap(&mut vm.heap);
        let moved_parent = ctx.resolve_root(root).unwrap();
        assert_ne!(moved_parent, parent);
        assert_eq!(ctx.resolve_scoped(stale), Err(RuntimeAccessError::StaleRelocationEpoch));
        let loaded = ctx.load_root_reference(root, 0).unwrap();
        assert_eq!(ctx.read_root_slot(loaded, 0), Ok(&Value::Int(42)));
        assert_eq!(ctx.same_root_object(root, loaded), Ok(false));
        assert!(ctx.release_root(root));
        assert!(ctx.release_root(loaded));
    }

    #[test]
    fn round53_rooted_handles_survive_repeated_compaction_and_reject_replay() {
        let (mut heap, shape) = heap_with_shape();
        let anchor = heap.allocate(shape, 1);
        heap.get_mut(anchor).fields[0] = Value::Int(42);
        let handle = heap.pin_root(anchor).unwrap();
        for round in 0..24 {
            for _ in 0..260 { heap.allocate(shape, 1); }
            let live = heap.mark_reachable(&[]);
            let (next, remap) = heap.compact_live(&live, &[]).unwrap();
            assert_eq!(next.object_count(), 1, "only strong root survives");
            assert_eq!(remap.len(), 261);
            heap = next;
            let r = heap.resolve_root(handle).expect("root survived relocation");
            assert_eq!(heap.get(r).fields[0], Value::Int(42), "round {round}");
        }
        assert!(heap.release_root(handle));
        let live = heap.mark_reachable(&[]);
        assert!(!live[0], "released native-facing handle no longer roots");
        assert_eq!(heap.resolve_root(handle), None);
    }

    #[test]
    fn canonical_identity_and_exact_scalar_slots() {
        let (mut heap, shape) = heap_with_shape();
        let mut ctx = RuntimeContext::from_heap(&mut heap);
        let object = ctx.try_allocate(shape, 2).unwrap();
        let other = ctx.try_allocate(shape, 2).unwrap();
        assert_ne!(object, other);
        let payload = f64::from_bits(0x7ff8_0000_0000_00ab);
        ctx.write_inline_slot(object, 0, Value::Float(payload)).unwrap();
        ctx.write_inline_slot(object, 1, Value::Float(-0.0)).unwrap();
        match ctx.read_inline_slot(object, 0).unwrap() {
            Value::Float(n) => assert_eq!(n.to_bits(), payload.to_bits()),
            v => panic!("lost float payload: {v:?}"),
        }
        match ctx.read_inline_slot(object, 1).unwrap() {
            Value::Float(n) => assert_eq!(n.to_bits(), (-0.0_f64).to_bits()),
            v => panic!("lost negative zero: {v:?}"),
        }
        assert_eq!(ctx.read_inline_slot(other, 0).unwrap(), &Value::Undefined);
    }

    #[test]
    fn invalid_object_and_slot_write_reject_without_mutation() {
        let (mut heap, shape) = heap_with_shape();
        let mut ctx = RuntimeContext::from_heap(&mut heap);
        let object = ctx.try_allocate(shape, 1).unwrap();
        assert!(matches!(
            ctx.write_inline_slot(ObjectRef(1000), 0, Value::Null),
            Err(RuntimeAccessError::InvalidObject(_))
        ));
        assert!(matches!(
            ctx.write_inline_slot(object, 4, Value::Null),
            Err(RuntimeAccessError::InvalidSlot { .. })
        ));
        assert_eq!(ctx.read_inline_slot(object, 0).unwrap(), &Value::Undefined);
        assert!(ctx.try_allocate(u32::MAX, 1).is_err());
    }

    #[test]
    fn prototype_and_array_descriptor_edges_trace_existing_heap() {
        let (mut heap, shape) = heap_with_shape();
        let dead = heap.allocate(shape, 1);
        let parent = heap.allocate(shape, 1);
        let child = heap.allocate(shape, 1);
        set_proto_link(heap.get_mut(child), Some(parent));
        heap.set_array_named_property(child, "named".into(), PropertyDesc {
            value: Some(Value::Object(parent)),
            enumerable: Some(true),
            configurable: Some(true),
            writable: Some(true),
            ..Default::default()
        });
        let ctx = RuntimeContext::from_heap(&mut heap);
        assert_eq!(ctx.ordinary_prototype(child).unwrap(), Some(parent));
        assert!(ctx.array_named_descriptor(child, "named").unwrap().is_some());
        let live = ctx.trace_reachable(&[Value::Object(child)]);
        assert!(!live[dead.0]);
        assert!(live[parent.0] && live[child.0]);
    }
}

#[cfg(test)]
mod agent1_round54_native_physical_tests {
    use super::*;
    use crate::gc::generational::GcConfig;

    fn configured() -> NativeHeap {
        NativeHeap::with_config(GcConfig {
            nursery_size: 1 << 16,
            old_gen_size: 1 << 20,
            promotion_threshold: 1,
            allocation_threshold: 0,
            major_threshold: 0,
            compaction_threshold: 0.0,
            ..Default::default()
        })
    }

    #[test]
    fn ordinary_native_two_roots_one_gc_owned_payload_across_moving_minor_and_major() {
        let mut heap = configured();
        let shape = heap.define_shape("Ordinary", &[("scalar", false), ("next", true)]);
        let mut ctx = NativeOrdinaryContext::from_native_heap(&mut heap);
        let owned = ctx.allocate_rooted(shape, &[
            NativeField::Bits(42), NativeField::NullReference,
        ]).unwrap();
        let alias = ctx.pin_alias(owned).unwrap();
        let ptr_before = ctx.resolve_root(owned).unwrap();
        assert_ne!(owned, alias);
        assert_eq!(ctx.same_object(owned, alias), Ok(true));
        drop(ctx);
        heap.collect_nursery();
        let mut ctx = NativeOrdinaryContext::from_native_heap(&mut heap);
        let ptr_moved = ctx.resolve_root(alias).unwrap();
        assert_ne!(ptr_before, ptr_moved,
            "the test must actually execute a native nursery evacuation");
        assert_eq!(ctx.resolve_root(owned), Ok(ptr_moved));
        assert!(matches!(ctx.load_own_data(alias, "scalar"), Ok(NativeField::Bits(42))));
        assert!(ctx.release_root(owned));
        assert_eq!(ctx.same_object(owned, alias), Err(NativeOrdinaryError::InvalidOrForeignRoot));
        drop(ctx);
        heap.gc_mut().collect_old_gen();
        let mut ctx = NativeOrdinaryContext::from_native_heap(&mut heap);
        assert!(matches!(ctx.load_own_data(alias, "scalar"), Ok(NativeField::Bits(42))));
        let second_alias = ctx.pin_alias(alias).unwrap();
        assert_eq!(ctx.same_object(alias, second_alias), Ok(true));
        assert!(ctx.release_root(alias));
        assert!(ctx.release_root(second_alias));
    }

    #[test]
    fn ordinary_native_reference_write_barrier_survives_promotion_and_relocation() {
        let mut heap = configured();
        let owner_shape = heap.define_shape("OrdinaryOwner", &[("child", true)]);
        let child_shape = heap.define_shape("OrdinaryChild", &[("n", false)]);
        let mut ctx = NativeOrdinaryContext::from_native_heap(&mut heap);
        let owner = ctx.allocate_rooted(owner_shape, &[NativeField::NullReference]).unwrap();
        drop(ctx);
        heap.collect_nursery(); // promote owner to old gen
        let mut ctx = NativeOrdinaryContext::from_native_heap(&mut heap);
        let child = ctx.allocate_rooted(child_shape, &[NativeField::Bits(998)]).unwrap();
        assert_eq!(ctx.store_own_data(owner,"child",NativeField::Reference(child)),Ok(()));
        let NativeField::Reference(read_root) = ctx.load_own_data(owner,"child").unwrap()
            else {panic!("the native read must root a reference")};
        assert!(ctx.release_root(read_root));
        drop(ctx);
        assert!(!heap.gc().remembered_set.is_empty(),
            "old-to-young write must install remembered-set barrier");
        heap.collect_nursery();
        heap.gc_mut().collect_old_gen();
        let mut ctx = NativeOrdinaryContext::from_native_heap(&mut heap);
        let NativeField::Reference(loaded) = ctx.load_own_data(owner,"child").unwrap()
            else {panic!("rooted child must survive moving collection")};
        assert_eq!(ctx.same_object(child,loaded),Ok(true));
        assert!(matches!(ctx.load_own_data(loaded,"n"),Ok(NativeField::Bits(998))));
        assert_eq!(ctx.store_own_data(owner,"child",NativeField::NullReference),Ok(()));
        assert!(matches!(ctx.load_own_data(owner,"child"),Ok(NativeField::NullReference)));
        assert!(ctx.release_root(child));
        assert!(ctx.release_root(loaded));
        assert!(ctx.release_root(owner));
    }

    #[test]
    fn ordinary_native_rejects_cross_heap_stale_and_wrong_type_without_mutation() {
        let mut a=configured();
        let mut b=configured();
        let sa=a.define_shape("Node",&[("next",true),("bits",false)]);
        let sb=b.define_shape("Node",&[("next",true),("bits",false)]);
        let mut first=NativeOrdinaryContext::from_native_heap(&mut a);
        let mut other=NativeOrdinaryContext::from_native_heap(&mut b);
        let ra=first.allocate_rooted(sa,&[NativeField::NullReference,NativeField::Bits(123)]).unwrap();
        let rb=other.allocate_rooted(sb,&[NativeField::NullReference,NativeField::Bits(456)]).unwrap();
        assert_eq!(first.resolve_root(rb),Err(NativeOrdinaryError::InvalidOrForeignRoot));
        assert_eq!(first.store_own_data(ra,"next",NativeField::Reference(rb)),
                   Err(NativeOrdinaryError::UnrootedOrForeignReference));
        assert_eq!(first.store_own_data(ra,"next",NativeField::Bits(2)),
                   Err(NativeOrdinaryError::TypeMismatch));
        assert_eq!(first.store_own_data(ra,"bits",NativeField::Reference(ra)),
                   Err(NativeOrdinaryError::TypeMismatch));
        assert_eq!(first.store_own_data(ra,"absent",NativeField::Bits(4)),
                   Err(NativeOrdinaryError::MissingOwnSlot));
        assert!(matches!(first.load_own_data(ra,"next"),Ok(NativeField::NullReference)));
        assert!(matches!(first.load_own_data(ra,"bits"),Ok(NativeField::Bits(123))));
        assert_eq!(other.store_own_data(rb,"next",NativeField::Reference(ra)),
                   Err(NativeOrdinaryError::UnrootedOrForeignReference));
        assert!(first.release_root(ra));
        assert_eq!(first.store_own_data(ra,"bits",NativeField::Bits(0)),
                   Err(NativeOrdinaryError::InvalidOrForeignRoot));
        let replay=first.allocate_rooted(sa,&[NativeField::NullReference,NativeField::Bits(1)]).unwrap();
        assert_eq!(first.resolve_root(ra),Err(NativeOrdinaryError::InvalidOrForeignRoot));
        assert_ne!(ra,replay);
        assert!(first.release_root(replay));
        assert!(other.release_root(rb));
    }

    #[test]
    fn ordinary_native_nan_payload_and_negative_zero_are_bit_exact_after_gc() {
        let mut heap=configured();
        let shape=heap.define_shape("NumberPair",&[("negZero",false),("nan",false)]);
        let nan=0x7ff8_0000_0000_00abu64;
        let mut ctx=NativeOrdinaryContext::from_native_heap(&mut heap);
        let root=ctx.allocate_rooted(shape,&[
            NativeField::Bits((-0.0_f64).to_bits()),
            NativeField::Bits(nan),
        ]).unwrap();
        drop(ctx);
        heap.collect_nursery();
        heap.gc_mut().collect_old_gen();
        let mut ctx=NativeOrdinaryContext::from_native_heap(&mut heap);
        assert!(matches!(ctx.load_own_data(root,"negZero"),Ok(NativeField::Bits(x))
            if x == (-0.0_f64).to_bits()));
        assert!(matches!(ctx.load_own_data(root,"nan"),Ok(NativeField::Bits(x)) if x==nan));
        assert!(ctx.release_root(root));
    }

    #[test]
    fn ordinary_native_declines_arrays_unregistered_shapes_and_unsupported_ref_payloads() {
        let mut heap=configured();
        let ordinary=heap.define_shape("Tiny",&[("x",false)]);
        let mut ctx=NativeOrdinaryContext::from_native_heap(&mut heap);
        assert_eq!(ctx.allocate_rooted(LayoutShapeId(999),&[]),
                   Err(NativeOrdinaryError::InvalidShape));
        assert_eq!(ctx.allocate_rooted(ordinary,&[NativeField::NullReference]),
                   Err(NativeOrdinaryError::TypeMismatch));
        let invalid=ctx.allocate_rooted(ordinary,&[]);
        assert_eq!(invalid,Err(NativeOrdinaryError::OutOfLineStorage));
        let root=ctx.allocate_rooted(ordinary,&[NativeField::Bits(5)]).unwrap();
        drop(ctx);
        let array=heap.allocate_array(crate::runtime::heap::ArrayKind::PackedObject,2);
        let array_root=heap.pin_native_object(array);
        let mut ctx=NativeOrdinaryContext::from_native_heap(&mut heap);
        assert!(matches!(ctx.load_own_data(array_root,"0"),
                   Err(NativeOrdinaryError::NonOrdinaryObject)));
        assert_eq!(ctx.same_object(root,array_root),Ok(false));
        assert!(ctx.release_root(root));
        assert!(ctx.release_root(array_root));
    }

    #[test]
    fn ordinary_native_callback_error_keeps_exact_root_without_replaying_side_effect() {
        // Native-facing callback simulation (NOT actual compiled Metal). The
        // callback mutates through the same native owner, forces moving GC,
        // and signals an abrupt completion; the caller observes once-only
        // side effect through its preexisting rooted alias.
        let mut heap=configured();
        let shape=heap.define_shape("CallbackOwner",&[("count",false)]);
        let mut ctx=NativeOrdinaryContext::from_native_heap(&mut heap);
        let root=ctx.allocate_rooted(shape,&[NativeField::Bits(0)]).unwrap();
        let alias=ctx.pin_alias(root).unwrap();
        fn callback(heap:&mut NativeHeap,root:CanonicalPhysicalRoot)
            -> Result<(),&'static str> {
            let mut ctx=NativeOrdinaryContext::from_native_heap(heap);
            ctx.store_own_data(root,"count",NativeField::Bits(42)).unwrap();
            drop(ctx);
            // Force moving native GC DURING callback, before throwing.
            heap.collect_nursery();
            Err("guest throw")
        }
        drop(ctx);
        assert_eq!(callback(&mut heap,root),Err("guest throw"));
        heap.gc_mut().collect_old_gen();
        let mut ctx=NativeOrdinaryContext::from_native_heap(&mut heap);
        assert_eq!(ctx.same_object(root,alias),Ok(true));
        assert!(matches!(ctx.load_own_data(alias,"count"),Ok(NativeField::Bits(42))));
        assert!(ctx.release_root(root));
        assert!(ctx.release_root(alias));
    }
}
