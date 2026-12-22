// JX-IR Runtime Heap — M2 Allocation/Layout Measurement
//
// Extends the generational GC heap with layout-aware allocation and measurement hooks.
// This module provides the allocation API used by the VM and native code.

use crate::gc::generational::{GcHeap, GcConfig, GcHandle, ObjectHeader, SlotLayout, GC_HEADER_SIZE, FREE_SHAPE_ID, INTERNAL_WEAKMAP_SHAPE_ID};
use crate::runtime::layout::{LayoutTable, ObjectLayout, LayoutShapeId, FieldLayout, PropertyKey, OBJECT_HEADER_SIZE};
use crate::runtime::measurements::MeasurementCollector;
use crate::ir::types::ElemKind;
use std::ptr::NonNull;

/// Object reference returned by allocations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ObjectRef(pub NonNull<ObjectHeader>);

impl ObjectRef {
    pub fn as_ptr(&self) -> *mut ObjectHeader {
        self.0.as_ptr()
    }

    pub fn is_null(&self) -> bool {
        self.0.as_ptr().is_null()
    }
}

/// Native field data with explicit pointer/bit representation. This is NOT
/// the canonical semantic Value ABI: the compiler must select a scalar
/// representation or supply a rooted reference when lowering a field.
#[derive(Debug, Clone, Copy)]
pub enum NativeField {
    /// An unboxed bit pattern for a field explicitly marked non-reference.
    Bits(u64),
    /// A strong GC reference that survives copying/compaction.
    Reference(GcHandle),
    /// Null pointer in a reference field.
    NullReference,
}

/// Array kind for allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArrayKind {
    PackedSmi,
    PackedFloat64,
    PackedDouble,
    PackedObject,
    HoleySmi,
    HoleyFloat64,
    HoleyDouble,
    HoleyObject,
    Dictionary,
}

impl From<ArrayKind> for ElemKind {
    fn from(kind: ArrayKind) -> Self {
        match kind {
            ArrayKind::PackedSmi => ElemKind::PackedSmi,
            ArrayKind::PackedFloat64 => ElemKind::PackedFloat64,
            ArrayKind::PackedDouble => ElemKind::PackedDouble,
            ArrayKind::PackedObject => ElemKind::PackedObject,
            ArrayKind::HoleySmi => ElemKind::HoleySmi,
            ArrayKind::HoleyFloat64 => ElemKind::HoleyFloat64,
            ArrayKind::HoleyDouble => ElemKind::HoleyDouble,
            ArrayKind::HoleyObject => ElemKind::HoleyObject,
            ArrayKind::Dictionary => ElemKind::Dictionary,
        }
    }
}

/// Runtime heap with layout integration.
pub struct Heap {
    /// The underlying generational GC heap.
    gc: GcHeap,
    /// Layout table for object shapes.
    layout_table: LayoutTable,
    /// Measurement collector.
    measurements: MeasurementCollector,
}

impl Heap {
    /// Create a new runtime heap with default GC config.
    pub fn new() -> Self {
        Self::with_config(GcConfig::default())
    }

    /// Create a new runtime heap with custom GC config.
    pub fn with_config(config: GcConfig) -> Self {
        Self {
            gc: GcHeap::new(config),
            layout_table: LayoutTable::new(),
            measurements: MeasurementCollector::new(),
        }
    }

    /// Get a reference to the GC heap.
    pub fn gc(&self) -> &GcHeap {
        &self.gc
    }

    /// Get a mutable reference to the GC heap.
    pub fn gc_mut(&mut self) -> &mut GcHeap {
        &mut self.gc
    }

    /// Get a reference to the layout table.
    pub fn layout_table(&self) -> &LayoutTable {
        &self.layout_table
    }

    /// Get a mutable reference to the layout table.
    pub fn layout_table_mut(&mut self) -> &mut LayoutTable {
        &mut self.layout_table
    }

    /// Get a reference to the measurement collector.
    pub fn measurements(&self) -> &MeasurementCollector {
        &self.measurements
    }

    /// Set the module reference for GC shape info.
    pub fn set_module(&mut self, module: *const crate::ir::Module) {
        self.gc.set_module(module);
    }

    /// Define a new object shape and return its ShapeId.
    pub fn define_shape(&mut self, name: &str, fields: &[(&str, bool)]) -> LayoutShapeId {
        let next = self.layout_table.next_shape_id;
        assert!((1..INTERNAL_WEAKMAP_SHAPE_ID as u32).contains(&next),
            "GC shape ID exceeds the usable range or is reserved for free blocks/internal objects");
        let shape_id = LayoutShapeId(next);
        let field_layouts: Vec<FieldLayout> = fields
            .iter()
            .enumerate()
            .map(|(i, (name, is_gc_ref))| FieldLayout::new_inline(name.to_string(), i, *is_gc_ref))
            .collect();
        let mask: Vec<bool> = fields.iter().map(|(_, is_ref)| *is_ref).collect();
        // Validate against an installed compiled module before committing the
        // new descriptor to the canonical shape table.
        self.gc.register_native_shape(next as u16, &mask);
        self.layout_table.next_shape_id = next + 1;
        self.layout_table.get_or_create(shape_id, &field_layouts);
        shape_id
    }

    /// Stable root for native pointers. Resolve the handle again after each
    /// collection: a previously returned ObjectRef is not a stable address.
    pub fn pin_native_object(&mut self, object: ObjectRef) -> GcHandle {
        self.gc.pin_handle(object.as_ptr())
    }

    pub fn resolve_native_handle(&self, handle: GcHandle) -> Option<ObjectRef> {
        NonNull::new(self.gc.resolve_handle(handle)?).map(ObjectRef)
    }

    pub fn release_native_handle(&mut self, handle: GcHandle) -> bool {
        self.gc.release_handle(handle)
    }

    /// Resolve the field kind through the actual GC descriptor, not the
    /// caller's guess. Handle-owned objects remain valid across collections;
    /// raw pointers never escape this validation boundary.
    fn native_slot(&self, owner: GcHandle, index: usize) -> (*mut ObjectHeader, bool) {
        let ptr = self.gc.resolve_handle(owner)
            .expect("missing or released native owner handle");
        let is_ref = match self.gc.slot_layout(ptr) {
            SlotLayout::Fields { count } => {
                assert!(index < count, "native field index out of bounds");
                let id = unsafe { (*ptr).shape_id };
                let layout = self.layout_table.get(LayoutShapeId(id as u32))
                    .expect("missing native field shape");
                assert!(index < layout.fields.len(), "native field layout mismatch");
                assert!(layout.fields[index].is_fixed_offset,
                    "out-of-line native fields require an explicit storage layout");
                let mask = self.gc.native_shape_mask(id)
                    .expect("native shape mask is not registered");
                assert_eq!(mask.len(), count, "native field count mismatch");
                assert_eq!(mask[index], layout.fields[index].is_gc_ref,
                    "native GC reference classification drift");
                mask[index]
            }
            SlotLayout::Elements { len, kind } => {
                assert!(index < len, "native array index out of bounds");
                crate::ir::shapes::elem_kind_holds_references(kind)
            }
        };
        (ptr, is_ref)
    }

    /// Mutate an object or array element through stable handles. References
    /// use the generational write barrier, including SATB overwrites and
    /// old-to-young remembered slots; scalar fields preserve all IEEE bits.
    /// Rejected types and stale/cross-heap handles never modify the slot.
    pub fn store_native_slot(&mut self, owner: GcHandle, index: usize, value: NativeField) {
        let (object, reference_slot) = self.native_slot(owner, index);
        match (reference_slot, value) {
            (false, NativeField::Bits(bits)) => {
                unsafe { (self.gc.slot_at(object, index) as *mut u64).write(bits); }
            }
            (true, NativeField::NullReference) => {
                self.gc.store_field(object, index, std::ptr::null_mut());
            }
            (true, NativeField::Reference(handle)) => {
                let reference = self.gc.resolve_handle(handle)
                    .expect("missing or released native value handle");
                self.gc.store_field(object, index, reference);
            }
            _ => panic!("native GC slot/reference representation mismatch"),
        }
    }

    /// Load a typed native slot. Object results are returned as NEW strong
    /// handles: callers must release them explicitly. This prevents a GC move
    /// between a property read and its consumer from invalidating a raw pointer.
    pub fn load_native_slot(&mut self, owner: GcHandle, index: usize) -> NativeField {
        let (object, reference_slot) = self.native_slot(owner, index);
        if reference_slot {
            let ptr = self.gc.load_field(object, index);
            if ptr.is_null() {
                NativeField::NullReference
            } else {
                NativeField::Reference(self.gc.pin_handle(ptr))
            }
        } else {
            NativeField::Bits(unsafe {
                *(self.gc.slot_at(object, index) as *const u64)
            })
        }
    }

    /// Validate the existing shape against the native collector's ABI.
    fn checked_object_layout(&self, shape_id: LayoutShapeId, nfields: usize)
        -> (u16, usize, usize)
    {
        assert_ne!(shape_id.0, 0, "GC object shape 0 is reserved");
        let id = u16::try_from(shape_id.0).expect("GC shape ID exceeds u16 limit");
        assert!(id < INTERNAL_WEAKMAP_SHAPE_ID,
            "GC shape ID reserved for free blocks or internal objects");
        let layout = self.layout_table.get(shape_id).expect("undefined GC object shape");
        assert_eq!(layout.header_size, GC_HEADER_SIZE, "GC layout/header ABI mismatch");
        assert!(nfields <= layout.fields.len(), "field count exceeds object shape");
        assert!(layout.fields.iter().all(|f| f.is_fixed_offset),
            "out-of-line native fields require an explicit storage layout");
        let mask = self.gc.native_shape_mask(id)
            .expect("canonical native GC shape must be registered");
        assert_eq!(mask.len(), layout.fields.len(), "native GC field count drift");
        assert!(layout.fields.iter().zip(mask).all(|(field, &is_ref)|
            field.is_gc_ref == is_ref), "native GC pointer mask drift");
        let size = layout.size;
        let payload = size.checked_sub(GC_HEADER_SIZE).expect("invalid object layout");
        if let Some(compiled) = self.gc.shape(id) {
            assert_eq!(compiled.field_types.len().checked_mul(8)
                .expect("compiled GC shape payload overflow"), payload,
                "compiled/runtime GC shape layout mismatch");
            for (field, ty) in layout.fields.iter().zip(&compiled.field_types) {
                assert_eq!(field.is_gc_ref, crate::ir::shapes::is_reference(ty),
                    "compiled/runtime GC reference classification mismatch");
            }
        }
        (id, payload, size)
    }

    /// Allocate a native object with explicitly typed, correctly traced slots.
    /// Reference handles are validated BEFORE allocation (which may trigger a
    /// moving collection), and re-resolved AFTER allocation. Scalar bits never
    /// enter a pointer field, preventing invalid conservative GC roots.
    pub fn allocate_object_fields(&mut self, shape_id: LayoutShapeId, fields: &[NativeField]) -> ObjectRef {
        let (id, payload, size) = self.checked_object_layout(shape_id, fields.len());
        let layout = self.layout_table.get(shape_id).expect("validated object shape");
        for (field, value) in layout.fields.iter().zip(fields.iter()) {
            assert!(field.is_fixed_offset, "out-of-line native initialization unsupported");
            match (field.is_gc_ref, value) {
                (false, NativeField::Bits(_)) |
                (true, NativeField::NullReference) => (),
                (true, NativeField::Reference(handle)) => {
                    assert!(self.gc.resolve_handle(*handle).is_some(),
                        "invalid or released native GC handle");
                }
                _ => panic!("native GC slot/reference representation mismatch"),
            }
        }

        let ptr = self.gc.allocate(payload, id, 0);
        let object = ObjectRef(NonNull::new(ptr).expect("GC object allocation failed"));
        for (i, value) in fields.iter().enumerate() {
            match value {
                NativeField::Bits(bits) => {
                    // Field is known non-reference and one 8-byte slot wide.
                    unsafe { (self.gc.slot_at(ptr, i) as *mut u64).write(*bits); }
                }
                NativeField::NullReference => {
                    // New GC slots are zeroed by the allocator.
                }
                NativeField::Reference(handle) => {
                    // Allocate may have evacuated the nursery. Only the handle
                    // returns the relocated address; never reuse a stale pointer.
                    let reference = self.gc.resolve_handle(*handle)
                        .expect("GC handle lost during object allocation");
                    self.gc.store_field(ptr, i, reference);
                }
            }
        }
        self.measurements.record_allocation(shape_id, size);
        object
    }

    /// Transitional reference-interpreter API. Only unboxed scalar fields
    /// have a specified native representation here. ObjectRef values from
    /// the interpreter are *arena indices*, NOT native GC pointers; reject
    /// them instead of silently storing null and losing live references.
    pub fn allocate_object(&mut self, shape_id: LayoutShapeId,
        fields: &[crate::reference::interpreter::Value]) -> ObjectRef
    {
        use crate::reference::interpreter::Value;
        let (_, _, _) = self.checked_object_layout(shape_id, fields.len());
        let layout = self.layout_table.get(shape_id).expect("validated object shape");
        let native: Vec<NativeField> = fields.iter().zip(&layout.fields).map(|(value, field)| {
            match (field.is_gc_ref, value) {
                (false, Value::Int(i)) => NativeField::Bits(*i as i64 as u64),
                (false, Value::Bool(b)) => NativeField::Bits(u64::from(*b)),
                (false, Value::Float(f) | Value::Number(f)) => NativeField::Bits(f.to_bits()),
                (true, Value::Null) => NativeField::NullReference,
                _ => panic!("interpreter Value requires an explicit typed native GC bridge"),
            }
        }).collect();
        self.allocate_object_fields(shape_id, &native)
    }

    /// Allocate an array with the given kind and length.
    pub fn allocate_array(&mut self, kind: ArrayKind, length: usize) -> ObjectRef {
        let elem_kind: ElemKind = kind.into();
        // Array layout metadata is implicit in (element kind, length). Avoid
        // allocating a temporary gc_ref_offsets vector with `length` entries:
        // the collector already traces reference arrays by their header kind.
        assert_eq!(OBJECT_HEADER_SIZE, GC_HEADER_SIZE, "GC layout/header ABI mismatch");
        let payload = length.checked_mul(crate::ir::shapes::FIELD_SLOT_SIZE)
            .expect("array layout size overflow");
        let size = GC_HEADER_SIZE.checked_add(payload)
            .expect("array layout size overflow");
        let flags = elem_kind as u16;
        let obj_ptr = self.gc.allocate(payload, 0, flags);
        let obj = ObjectRef(NonNull::new(obj_ptr).expect("GC array allocation failed"));

        // Initialize array elements to undefined/zero
        let slots_ptr = unsafe { (obj_ptr as *mut u8).add(OBJECT_HEADER_SIZE) as *mut *mut ObjectHeader };
        for i in 0..length {
            let slot = unsafe { slots_ptr.add(i) };
            unsafe { *slot = std::ptr::null_mut(); }
        }

        // Record measurement
        self.measurements.record_array_allocation(elem_kind, length, size);

        obj
    }

    /// Allocate a string with the given length and encoding.
    pub fn allocate_string(&mut self, len: usize, is_latin1: bool) -> ObjectRef {
        let shape_id = LayoutShapeId(0); // Strings also use shape_id 0 (distinguished by flags)
        let layout = ObjectLayout::new_string(OBJECT_HEADER_SIZE, len, is_latin1);
        let size = layout.size;

        // The string layout includes its header, just like objects/arrays.
        assert_eq!(layout.header_size, GC_HEADER_SIZE, "GC layout/header ABI mismatch");
        let payload = size.checked_sub(GC_HEADER_SIZE).expect("invalid string layout");
        let flags = if is_latin1 { 0x100 } else { 0x200 }; // Custom flags for string type
        let obj_ptr = self.gc.allocate(payload, 0, flags);
        let obj = ObjectRef(NonNull::new(obj_ptr).expect("GC string allocation failed"));

        // Record measurement
        self.measurements.record_string_allocation(is_latin1, len, size);

        obj
    }

    /// Get the layout for a shape.
    pub fn get_layout(&self, shape_id: LayoutShapeId) -> Option<&ObjectLayout> {
        self.layout_table.get(shape_id)
    }

    /// Perform a shape transition (add a property to an object).
    pub fn transition_shape(&mut self, from: LayoutShapeId, key: PropertyKey, field_name: &str, is_gc_ref: bool) -> LayoutShapeId {
        if let Some(existing) = self.layout_table.get_transition(from, &key) {
            return existing;
        }
        let next = self.layout_table.next_shape_id;
        assert!((1..INTERNAL_WEAKMAP_SHAPE_ID as u32).contains(&next),
            "GC transition shape ID exceeds the usable range or is reserved for free blocks/internal objects");
        let from_layout = self.layout_table.get(from).expect("undefined source GC shape");
        let mut mask: Vec<bool> = from_layout.fields.iter().map(|f| f.is_gc_ref).collect();
        mask.push(is_gc_ref);
        // Commit both the GC scanner's mask and shape transition in one
        // mutator turn; validate module conflicts before modifying the layout.
        self.gc.register_native_shape(next as u16, &mask);
        let field = FieldLayout::new_inline(field_name.to_string(), 0, is_gc_ref);
        let to = self.layout_table.transition(from, key, field);
        debug_assert_eq!(to.0, next);
        to
    }

    /// Trigger a minor GC collection.
    pub fn collect_nursery(&mut self) {
        self.gc.collect_nursery();
    }

    /// Trigger a major GC collection step.
    pub fn mark_slice(&mut self) -> bool {
        self.gc.mark_slice()
    }

    /// Get the actual collection pause statistics from this heap's collector.
    pub fn pause_stats(&self) -> &crate::gc::generational::PauseStats {
        self.gc.pause_stats()
    }
}

impl Default for Heap {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::layout::PropertyKey;

    #[test]
    fn test_heap_creation() {
        let heap = Heap::new();
        assert_eq!(heap.layout_table().len(), 0);
    }

    #[test]
    fn pause_stats_reflect_the_underlying_collector() {
        let mut heap = Heap::new();
        assert!(std::ptr::eq(heap.pause_stats(), heap.gc().pause_stats()));
        let before = heap.pause_stats().samples;
        heap.collect_nursery();
        assert_eq!(heap.pause_stats().samples, before + 1);
        assert_eq!(heap.pause_stats().samples, heap.gc().pause_stats().samples);
        assert!(std::ptr::eq(heap.pause_stats(), heap.gc().pause_stats()));
    }

    #[test]
    fn shape_ids_reserve_zero_for_array_and_string_layouts() {
        let mut heap = Heap::new();
        let first = heap.define_shape("One", &[("value", false)]);
        let second = heap.define_shape("Two", &[("next", true)]);
        assert_eq!(first, LayoutShapeId(1));
        assert_eq!(second, LayoutShapeId(2));
        assert!(heap.get_layout(LayoutShapeId(0)).is_none());
    }

    #[test]
    #[should_panic(expected = "GC shape ID exceeds the usable range")]
    fn reject_shape_id_that_would_alias_gc_header() {
        let mut heap = Heap::new();
        heap.layout_table.next_shape_id = (u16::MAX as u32) + 1;
        heap.define_shape("Invalid", &[]);
    }

    #[test]
    #[should_panic(expected = "GC shape ID exceeds u16 limit")]
    fn reject_oversized_shape_at_allocation() {
        let mut heap = Heap::new();
        heap.allocate_object(LayoutShapeId(65536), &[]);
    }

    #[test]
    #[should_panic(expected = "reserved for free blocks")]
    fn reject_internal_weakmap_shape_at_definition() {
        let mut heap = Heap::new();
        heap.layout_table.next_shape_id = INTERNAL_WEAKMAP_SHAPE_ID as u32;
        heap.define_shape("Wrong", &[]);
    }

    #[test]
    #[should_panic(expected = "reserved for free blocks")]
    fn reject_internal_weakmap_shape_at_allocation() {
        let mut heap = Heap::new();
        heap.allocate_object(LayoutShapeId(INTERNAL_WEAKMAP_SHAPE_ID as u32), &[]);
    }

    #[test]
    #[should_panic(expected = "reserved for free blocks")]
    fn reject_reserved_free_block_shape_at_definition() {
        let mut heap = Heap::new();
        heap.layout_table.next_shape_id = FREE_SHAPE_ID as u32;
        heap.define_shape("Invalid", &[]);
    }

    #[test]
    #[should_panic(expected = "reserved for free blocks")]
    fn reject_reserved_free_block_shape_at_allocation() {
        let mut heap = Heap::new();
        heap.allocate_object(LayoutShapeId(FREE_SHAPE_ID as u32), &[]);
    }

    #[test]
    #[should_panic(expected = "field count exceeds object shape")]
    fn reject_unrepresented_object_initializer_fields() {
        use crate::reference::interpreter::Value;
        let mut heap = Heap::new();
        let shape = heap.define_shape("One", &[("x", false)]);
        heap.allocate_object(shape, &[Value::Int(1), Value::Int(2)]);
    }

    #[test]
    fn test_define_shape() {
        let mut heap = Heap::new();
        let shape_id = heap.define_shape("Point", &[("x", false), ("y", false), ("next", true)]);

        assert_eq!(shape_id.0, 1); // zero is reserved for arrays/strings
        let layout = heap.get_layout(shape_id).unwrap();
        assert_eq!(layout.fields.len(), 3);
        assert_eq!(layout.gc_ref_offsets.len(), 1); // Only "next" is a GC ref
    }

    #[test]
    #[should_panic(expected = "undefined GC object shape")]
    fn reject_unknown_object_shape_instead_of_creating_empty_layout() {
        let mut heap=Heap::new();
        heap.allocate_object(LayoutShapeId(42), &[]);
    }

    #[test]
    fn native_gc_payload_sizes_match_layouts_without_double_header() {
        use crate::gc::generational::SlotLayout;
        let mut heap = Heap::new();
        let shape = heap.define_shape("Pair", &[("a", true), ("b", false)]);
        let obj = heap.allocate_object(shape, &[]);
        let pair_size = OBJECT_HEADER_SIZE + 2 * 8;
        assert_eq!(heap.gc().object_size(obj.as_ptr()), pair_size);
        assert!(matches!(heap.gc().slot_layout(obj.as_ptr()), SlotLayout::Fields { count: 2 }));
        assert_eq!(unsafe { (*obj.as_ptr()).aux }, 2);

        let packed = heap.allocate_array(ArrayKind::PackedSmi, 5);
        assert_eq!(heap.gc().object_size(packed.as_ptr()), OBJECT_HEADER_SIZE + 5 * 8);
        assert!(matches!(heap.gc().slot_layout(packed.as_ptr()), SlotLayout::Elements { len: 5, .. }));
        assert_eq!(unsafe { (*packed.as_ptr()).aux }, 5);

        let object_array = heap.allocate_array(ArrayKind::PackedObject, 3);
        assert_eq!(heap.gc().object_size(object_array.as_ptr()), OBJECT_HEADER_SIZE + 3 * 8);
        assert!(matches!(heap.gc().slot_layout(object_array.as_ptr()), SlotLayout::Elements { len: 3, .. }));

        let latin = heap.allocate_string(13, true);
        assert_eq!(heap.gc().object_size(latin.as_ptr()), OBJECT_HEADER_SIZE + 16);
        assert_eq!(unsafe { (*latin.as_ptr()).aux }, 2);

        let utf16 = heap.allocate_string(13, false);
        assert_eq!(heap.gc().object_size(utf16.as_ptr()), OBJECT_HEADER_SIZE + 32);
        assert_eq!(unsafe { (*utf16.as_ptr()).aux }, 4);
    }

    #[test]
    fn test_allocate_object() {
        let mut heap = Heap::new();
        let shape_id = heap.define_shape("Point", &[("x", false), ("y", false)]);

        use crate::reference::interpreter::Value;
        let fields = vec![Value::Int(10), Value::Int(20)];
        let obj_ref = heap.allocate_object(shape_id, &fields);

        assert!(!obj_ref.is_null());
        assert_eq!(unsafe { *(heap.gc().slot_at(obj_ref.as_ptr(), 0) as *const u64) }, 10);
        assert_eq!(unsafe { *(heap.gc().slot_at(obj_ref.as_ptr(), 1) as *const u64) }, 20);

        // Check measurement was recorded
        let report = heap.measurements().generate_report();
        assert!(report.object_size_distribution.contains_key(&format!("shape_{}", shape_id.0)));
    }

    #[test]
    fn native_shape_mask_prevents_scalar_pointer_lookalike_from_becoming_root() {
        let mut heap = Heap::with_config(GcConfig {
            nursery_size: 1 << 16, old_gen_size: 1 << 20,
            allocation_threshold: 0, major_threshold: 0,
            ..Default::default()
        });
        let trash_shape = heap.define_shape("Trash", &[]);
        let scalar_shape = heap.define_shape("Scalar", &[("bits", false)]);
        assert_eq!(heap.gc().native_shape_mask(scalar_shape.0 as u16), Some([false].as_slice()));
        let trash = heap.allocate_object(trash_shape, &[]);
        let bits = trash.as_ptr() as usize as u64;
        let scalar = heap.allocate_object_fields(scalar_shape, &[NativeField::Bits(bits)]);
        let root = heap.pin_native_object(scalar);
        heap.collect_nursery();
        let current = heap.resolve_native_handle(root).unwrap();
        assert_eq!(unsafe { *(heap.gc().slot_at(current.as_ptr(), 0) as *const u64) }, bits);
        assert_eq!(heap.gc().stats().nursery_used, GC_HEADER_SIZE + 8,
            "nonreference scalar must not retain an unrooted nursery object");

        let transition = heap.transition_shape(scalar_shape,
            PropertyKey::String("next".into()), "next", true);
        assert_eq!(heap.gc().native_shape_mask(transition.0 as u16),
            Some([false, true].as_slice()));
    }

    #[test]
    fn typed_native_reference_survives_collection_inside_allocator() {
        use crate::reference::interpreter::Value;
        let mut heap = Heap::with_config(GcConfig {
            nursery_size: 1 << 16, old_gen_size: 1 << 20,
            allocation_threshold: 1, major_threshold: 0,
            compaction_threshold: 0.0, ..Default::default()
        });
        let child_shape = heap.define_shape("Leaf", &[("n", false)]);
        let parent_shape = heap.define_shape("Parent",
            &[("child", true), ("bits", false), ("empty", true)]);
        let child = heap.allocate_object(child_shape, &[Value::Int(-17)]);
        let handle = heap.pin_native_object(child);
        let parent = heap.allocate_object_fields(parent_shape, &[
            NativeField::Reference(handle),
            NativeField::Bits((-0.0f64).to_bits()),
            NativeField::NullReference,
        ]);
        let new_child = heap.resolve_native_handle(handle).unwrap();
        assert_ne!(child, new_child, "allocation must evacuate the pinned child");
        assert_eq!(heap.gc().load_field(parent.as_ptr(), 0), new_child.as_ptr());
        assert_eq!(unsafe { *(heap.gc().slot_at(parent.as_ptr(), 1) as *const u64) },
            (-0.0f64).to_bits());
        assert!(heap.gc().load_field(parent.as_ptr(), 2).is_null());

        let parent_handle = heap.pin_native_object(parent);
        heap.collect_nursery();
        heap.gc_mut().collect_old_gen();
        let parent_now = heap.resolve_native_handle(parent_handle).unwrap();
        let child_now = heap.resolve_native_handle(handle).unwrap();
        assert_eq!(heap.gc().load_field(parent_now.as_ptr(), 0), child_now.as_ptr());
        assert!(heap.release_native_handle(handle));
        assert!(heap.release_native_handle(parent_handle));
        assert!(heap.resolve_native_handle(handle).is_none());
    }

    #[test]
    #[should_panic(expected = "interpreter Value requires an explicit typed native GC bridge")]
    fn rejects_semantic_object_index_in_native_pointer_field() {
        let mut heap = Heap::new();
        let shape = heap.define_shape("Node", &[("next", true)]);
        heap.allocate_object(shape, &[crate::reference::interpreter::Value::Object(
            crate::runtime::value::ObjectRef(0))]);
    }

    #[test]
    #[should_panic(expected = "native GC slot/reference representation mismatch")]
    fn rejects_scalar_bits_inside_native_pointer_field() {
        let mut heap = Heap::new();
        let shape = heap.define_shape("Node", &[("next", true)]);
        heap.allocate_object_fields(shape, &[NativeField::Bits(42)]);
    }

    #[test]
    #[should_panic(expected = "invalid or released native GC handle")]
    fn rejects_released_native_handle_before_allocation() {
        let mut heap = Heap::new();
        let leaf = heap.define_shape("Leaf", &[]);
        let pair = heap.define_shape("Pair", &[("value", true)]);
        let child = heap.allocate_object(leaf, &[]);
        let handle = heap.pin_native_object(child);
        assert!(heap.release_native_handle(handle));
        heap.allocate_object_fields(pair, &[NativeField::Reference(handle)]);
    }

    #[test]
    #[should_panic(expected = "out-of-line native fields require")]
    fn rejects_unallocated_out_of_line_native_storage() {
        let mut heap = Heap::new();
        let shape = LayoutShapeId(1);
        heap.layout_table_mut().get_or_create(shape,
            &[FieldLayout::new_out_of_line("future".into(), true)]);
        heap.allocate_object_fields(shape, &[]);
    }

    #[test]
    fn native_slot_old_to_young_writes_follow_collections() {
        let mut heap = Heap::with_config(GcConfig {
            nursery_size: 1 << 16, old_gen_size: 1 << 20,
            allocation_threshold: 0, major_threshold: 0,
            promotion_threshold: 1, ..Default::default()
        });
        let owner_shape = heap.define_shape("Owner", &[("child", true)]);
        let child_shape = heap.define_shape("Child", &[("x", false)]);
        let owner = heap.allocate_object_fields(owner_shape, &[NativeField::NullReference]);
        let owner_handle = heap.pin_native_object(owner);
        heap.collect_nursery();
        let child = heap.allocate_object_fields(child_shape, &[NativeField::Bits(1234)]);
        let child_handle = heap.pin_native_object(child);
        heap.store_native_slot(owner_handle, 0, NativeField::Reference(child_handle));
        assert!(!heap.gc().remembered_set.is_empty());
        assert!(heap.release_native_handle(child_handle));
        heap.collect_nursery();
        let NativeField::Reference(reloaded) = heap.load_native_slot(owner_handle, 0)
            else { panic!("native field lost its rooted child"); };
        let child_now = heap.resolve_native_handle(reloaded).unwrap();
        assert_eq!(unsafe { *(heap.gc().slot_at(child_now.as_ptr(), 0) as *const u64) }, 1234);
        heap.store_native_slot(owner_handle, 0, NativeField::NullReference);
        assert!(matches!(heap.load_native_slot(owner_handle, 0), NativeField::NullReference));
        assert!(heap.release_native_handle(reloaded));
        assert!(heap.release_native_handle(owner_handle));
    }

    #[test]
    fn native_array_slots_preserve_nan_and_negative_zero() {
        let mut heap = Heap::new();
        let array = heap.allocate_array(ArrayKind::PackedFloat64, 2);
        let handle = heap.pin_native_object(array);
        let nan_payload = 0x7ff8_0000_0000_0001u64;
        heap.store_native_slot(handle, 0, NativeField::Bits((-0.0f64).to_bits()));
        heap.store_native_slot(handle, 1, NativeField::Bits(nan_payload));
        heap.collect_nursery();
        assert!(matches!(heap.load_native_slot(handle, 0), NativeField::Bits(b)
            if b == (-0.0f64).to_bits()));
        assert!(matches!(heap.load_native_slot(handle, 1), NativeField::Bits(b)
            if b == nan_payload));
        assert!(heap.release_native_handle(handle));
    }

    #[test]
    fn native_slot_rejects_type_mismatch_before_mutation() {
        let mut heap = Heap::new();
        let shape = heap.define_shape("Object", &[("child", true), ("scalar", false)]);
        let o = heap.allocate_object_fields(shape,
            &[NativeField::NullReference, NativeField::Bits(789)]);
        let handle = heap.pin_native_object(o);
        let wrong = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            heap.store_native_slot(handle, 0, NativeField::Bits(42));
        }));
        assert!(wrong.is_err());
        assert!(matches!(heap.load_native_slot(handle, 0), NativeField::NullReference));
        assert!(matches!(heap.load_native_slot(handle, 1), NativeField::Bits(789)));
        let bounds = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            heap.store_native_slot(handle, 100, NativeField::NullReference);
        }));
        assert!(bounds.is_err());
    }

    #[test]
    fn native_read_handle_stays_valid_when_original_is_released() {
        let mut heap = Heap::new();
        let parent_shape = heap.define_shape("Parent", &[("child", true)]);
        let leaf_shape = heap.define_shape("Leaf", &[("tag", false)]);
        let child = heap.allocate_object_fields(leaf_shape, &[NativeField::Bits(998)]);
        let child_handle = heap.pin_native_object(child);
        let parent = heap.allocate_object_fields(parent_shape, &[NativeField::Reference(child_handle)]);
        let parent_handle = heap.pin_native_object(parent);
        let NativeField::Reference(read_handle) = heap.load_native_slot(parent_handle, 0)
            else { panic!("missing rooted native read"); };
        assert_ne!(child_handle, read_handle);
        assert!(heap.release_native_handle(child_handle));
        heap.collect_nursery();
        heap.gc_mut().collect_old_gen();
        let now = heap.resolve_native_handle(read_handle).unwrap();
        assert_eq!(unsafe { *(heap.gc().slot_at(now.as_ptr(), 0) as *const u64) }, 998);
        assert!(heap.release_native_handle(read_handle));
        assert!(heap.release_native_handle(parent_handle));
    }

    #[test]
    fn native_handle_from_other_heap_never_resolves() {
        let mut first = Heap::new();
        let mut second = Heap::new();
        let a = first.define_shape("One", &[]);
        let b = second.define_shape("One", &[]);
        let first_object = first.allocate_object(a, &[]);
        let second_object = second.allocate_object(b, &[]);
        let first_handle = first.pin_native_object(first_object);
        let second_handle = second.pin_native_object(second_object);
        assert!(first.resolve_native_handle(second_handle).is_none());
        assert!(second.resolve_native_handle(first_handle).is_none());
        assert_ne!(first_handle, second_handle);
    }

    #[test]
    fn test_allocate_array() {
        let mut heap = Heap::new();

        // PackedSmi array
        let arr = heap.allocate_array(ArrayKind::PackedSmi, 10);
        assert!(!arr.is_null());

        let report = heap.measurements().generate_report();
        assert!(report.array_size_distribution.iter().any(|(k, _)| k.contains("PackedSmi")));

        // PackedObject array
        let arr2 = heap.allocate_array(ArrayKind::PackedObject, 5);
        assert!(!arr2.is_null());
    }

    #[test]
    fn test_allocate_string() {
        let mut heap = Heap::new();

        // Latin1 string
        let s1 = heap.allocate_string(10, true);
        assert!(!s1.is_null());

        // UTF-16 string
        let s2 = heap.allocate_string(10, false);
        assert!(!s2.is_null());

        let report = heap.measurements().generate_report();
        assert_eq!(report.string_size_distribution.len(), 2);
    }

    #[test]
    #[should_panic(expected = "reserved for free blocks")]
    fn transition_rejects_gc_free_block_sentinel() {
        let mut heap = Heap::new();
        let shape = heap.define_shape("One", &[("x", false)]);
        heap.layout_table.next_shape_id = FREE_SHAPE_ID as u32;
        heap.transition_shape(shape, PropertyKey::String("new".into()), "new", true);
    }

    #[test]
    fn test_shape_transition() {
        let mut heap = Heap::new();
        let shape_id = heap.define_shape("Point", &[("x", false)]);

        let new_shape_id = heap.transition_shape(
            shape_id,
            PropertyKey::String("y".to_string()),
            "y",
            false,
        );

        assert_ne!(new_shape_id, shape_id);

        let old_layout = heap.get_layout(shape_id).unwrap();
        assert_eq!(old_layout.fields.len(), 1);

        let new_layout = heap.get_layout(new_shape_id).unwrap();
        assert_eq!(new_layout.fields.len(), 2);
        assert_eq!(new_layout.field_offset("x"), Some(OBJECT_HEADER_SIZE + 0));
        assert_eq!(new_layout.field_offset("y"), Some(OBJECT_HEADER_SIZE + 8));
    }
}