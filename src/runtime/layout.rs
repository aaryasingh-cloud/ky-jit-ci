// JX-IR Object Layout System — M2 Allocation/Layout Measurement
//
// This module defines the object layout system used for allocation, GC scanning,
// and the native ABI (JX-MSSA continuation links). It provides fixed offsets
// for all object fields, enabling precise GC and efficient native code generation.

use crate::ir::shapes::FIELD_SLOT_SIZE;
use crate::ssa::braun::ShapeId as IrShapeId;
use crate::ir::types::ElemKind;
use std::collections::HashMap;

/// Unique identifier for an object shape.
/// Shape IDs start at 1; 0 is reserved for arrays.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct LayoutShapeId(pub u32);

impl From<IrShapeId> for LayoutShapeId {
    fn from(id: IrShapeId) -> Self {
        LayoutShapeId(id.0 as u32)
    }
}

impl From<LayoutShapeId> for IrShapeId {
    fn from(id: LayoutShapeId) -> Self {
        IrShapeId(id.0 as u16)
    }
}

/// Property key for shape transitions.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum PropertyKey {
    String(String),
    Symbol(u64),
    Index(u32),
}

/// Layout of a single field within an object.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldLayout {
    /// Field name (for debugging and shape transitions).
    pub name: String,
    /// Byte offset from the start of the object (after header).
    pub offset: usize,
    /// Size of the field in bytes (always FIELD_SLOT_SIZE = 8).
    pub size: usize,
    /// True if this field holds a GC-tracked pointer.
    pub is_gc_ref: bool,
    /// True for inline fields (fixed offset), false for out-of-line storage.
    pub is_fixed_offset: bool,
}

impl FieldLayout {
    /// Create a new inline field layout.
    pub fn new_inline(name: String, index: usize, is_gc_ref: bool) -> Self {
        FieldLayout {
            name,
            offset: index * FIELD_SLOT_SIZE,
            size: FIELD_SLOT_SIZE,
            is_gc_ref,
            is_fixed_offset: true,
        }
    }

    /// Create an out-of-line field layout (for future use with large objects).
    pub fn new_out_of_line(name: String, is_gc_ref: bool) -> Self {
        FieldLayout {
            name,
            offset: 0,
            size: FIELD_SLOT_SIZE,
            is_gc_ref,
            is_fixed_offset: false,
        }
    }
}

/// Complete layout of an object shape.
#[derive(Debug, Clone, PartialEq)]
pub struct ObjectLayout {
    /// Shape identifier.
    pub shape_id: LayoutShapeId,
    /// Total size of the object in bytes (including header, aligned to 8).
    pub size: usize,
    /// Alignment requirement (always 8 for our objects).
    pub align: usize,
    /// Field layouts in declaration order.
    pub fields: Vec<FieldLayout>,
    /// Offsets of GC-tracked pointer fields (for precise scanning).
    pub gc_ref_offsets: Vec<usize>,
    /// Size of the object header (shape ptr, hash, flags, etc.).
    pub header_size: usize,
}

impl ObjectLayout {
    /// Create a new object layout for a shaped object.
    pub fn new_shaped(
        shape_id: LayoutShapeId,
        header_size: usize,
        fields: Vec<FieldLayout>,
    ) -> Self {
        let gc_ref_offsets: Vec<usize> = fields
            .iter()
            .filter(|f| f.is_gc_ref && f.is_fixed_offset)
            .map(|f| header_size.checked_add(f.offset).expect("object GC offset overflow"))
            .collect();

        let field_bytes = fields.iter().try_fold(0usize, |total, f| total.checked_add(f.size))
            .expect("object layout size overflow");
        let size = align_up(
            header_size.checked_add(field_bytes).expect("object layout size overflow"), 8,
        );

        ObjectLayout {
            shape_id,
            size,
            align: 8,
            fields,
            gc_ref_offsets,
            header_size,
        }
    }

    /// Create a new object layout for an array.
    pub fn new_array(
        shape_id: LayoutShapeId,
        header_size: usize,
        element_kind: ElemKind,
        length: usize,
    ) -> Self {
        let is_gc_ref = elem_kind_holds_references(element_kind);
        let element_size = length.checked_mul(FIELD_SLOT_SIZE)
            .expect("array layout size overflow");
        let size = align_up(
            header_size.checked_add(element_size).expect("array layout size overflow"), 8,
        );

        let gc_ref_offsets = if is_gc_ref {
            (0..length).map(|i| header_size + i * FIELD_SLOT_SIZE).collect()
        } else {
            Vec::new()
        };

        ObjectLayout {
            shape_id,
            size,
            align: 8,
            fields: Vec::new(), // Arrays don't have named fields
            gc_ref_offsets,
            header_size,
        }
    }

    /// Create a new object layout for a string.
    pub fn new_string(header_size: usize, length: usize, is_latin1: bool) -> Self {
        let char_size = if is_latin1 { 1 } else { 2 };
        let data_size = length.checked_mul(char_size).expect("string layout size overflow");
        let size = align_up(
            header_size.checked_add(data_size).expect("string layout size overflow"), 8,
        );

        ObjectLayout {
            shape_id: LayoutShapeId(0), // Strings use shape_id 0 (special)
            size,
            align: 8,
            fields: Vec::new(),
            gc_ref_offsets: Vec::new(), // Strings don't hold GC refs
            header_size,
        }
    }

    /// Get the offset of a field by name.
    pub fn field_offset(&self, name: &str) -> Option<usize> {
        self.fields.iter().find(|f| f.name == name).map(|f| self.header_size + f.offset)
    }

    /// Get the field layout by name.
    pub fn field(&self, name: &str) -> Option<&FieldLayout> {
        self.fields.iter().find(|f| f.name == name)
    }

    /// Check if this layout has a fixed size (not dependent on runtime values).
    pub fn is_fixed_size(&self) -> bool {
        self.fields.iter().all(|f| f.is_fixed_offset)
    }
}

/// Layout table mapping shape IDs to object layouts, with shape transitions.
#[derive(Debug, Clone)]
pub struct LayoutTable {
    /// Shape ID → ObjectLayout
    pub shapes: HashMap<LayoutShapeId, ObjectLayout>,
    /// (from_shape, property_key) → to_shape (shape transitions)
    pub transitions: HashMap<(LayoutShapeId, PropertyKey), LayoutShapeId>,
    /// Next available shape ID for new shapes.
    pub next_shape_id: u32,
}

impl Default for LayoutTable {
    fn default() -> Self {
        // Shape 0 is reserved for arrays and strings; ordinary shapes start at 1.
        Self {
            shapes: HashMap::new(),
            transitions: HashMap::new(),
            next_shape_id: 1,
        }
    }
}

impl LayoutTable {
    /// Create a new empty layout table.
    pub fn new() -> Self {
        Self::default()
    }

    /// Get or create a layout for a shape.
    /// If the shape doesn't exist, create it from the provided fields.
    pub fn get_or_create(&mut self, shape_id: LayoutShapeId, fields: &[FieldLayout]) -> &ObjectLayout {
        assert_ne!(shape_id.0, 0, "ordinary object shape ID zero is reserved");
        if !self.shapes.contains_key(&shape_id) {
            let layout = ObjectLayout::new_shaped(shape_id, OBJECT_HEADER_SIZE, fields.to_vec());
            self.shapes.insert(shape_id, layout);
        }
        // Explicit/imported shape IDs must not be reissued by a transition.
        // ID 0 is the reserved array/string tag, never an ordinary allocation.
        if shape_id.0 != 0 {
            self.next_shape_id = self.next_shape_id.max(
                shape_id.0.checked_add(1).expect("shape identifier overflow"),
            );
        }
        self.shapes.get(&shape_id).unwrap()
    }

    /// Get a layout by shape ID.
    pub fn get(&self, shape_id: LayoutShapeId) -> Option<&ObjectLayout> {
        self.shapes.get(&shape_id)
    }

    /// Get a mutable reference to a layout.
    pub fn get_mut(&mut self, shape_id: LayoutShapeId) -> Option<&mut ObjectLayout> {
        self.shapes.get_mut(&shape_id)
    }

    /// Record a shape transition and return the new shape ID.
    pub fn transition(&mut self, from: LayoutShapeId, key: PropertyKey, field: FieldLayout) -> LayoutShapeId {
        // Check if transition already exists
        if let Some(&to_id) = self.transitions.get(&(from, key.clone())) {
            return to_id;
        }

        // Create new shape ID
        let to_id = LayoutShapeId(self.next_shape_id);
        assert_ne!(to_id.0, 0, "ordinary object shape ID zero is reserved");
        self.next_shape_id = self.next_shape_id.checked_add(1)
            .expect("object shape ID overflow");

        // Build new layout by copying from layout and adding the new field
        let from_layout = self.shapes.get(&from).cloned();
        let new_layout = if let Some(mut layout) = from_layout {
            // Add the new field at the end
            let mut new_fields = layout.fields.clone();
            let new_index = new_fields.len();
            let mut new_field = field;
            new_field.offset = new_index * FIELD_SLOT_SIZE;
            new_fields.push(new_field);

            ObjectLayout::new_shaped(to_id, OBJECT_HEADER_SIZE, new_fields)
        } else {
            // No from layout, create minimal layout with just the new field
            let mut new_field = field;
            new_field.offset = 0;
            ObjectLayout::new_shaped(to_id, OBJECT_HEADER_SIZE, vec![new_field])
        };

        self.shapes.insert(to_id, new_layout);
        self.transitions.insert((from, key), to_id);
        to_id
    }

    /// Get the target shape ID for a transition, if it exists.
    pub fn get_transition(&self, from: LayoutShapeId, key: &PropertyKey) -> Option<LayoutShapeId> {
        self.transitions.get(&(from, key.clone())).copied()
    }

    /// Measure the allocation size for a shape.
    pub fn measure_allocation_size(&self, shape_id: LayoutShapeId) -> usize {
        self.shapes
            .get(&shape_id)
            .map(|l| l.size)
            .unwrap_or(OBJECT_HEADER_SIZE)
    }

    /// Get all shape IDs in the table.
    pub fn shape_ids(&self) -> Vec<LayoutShapeId> {
        let mut ids: Vec<_> = self.shapes.keys().copied().collect();
        ids.sort();
        ids
    }

    /// Get the number of shapes in the table.
    pub fn len(&self) -> usize {
        self.shapes.len()
    }

    /// Check if the table is empty.
    pub fn is_empty(&self) -> bool {
        self.shapes.is_empty()
    }
}

/// Object header size in bytes.
/// Matches the GC header: [u16 shape_id][u16 flags][u32 aux][GcInfo][forward]
pub const OBJECT_HEADER_SIZE: usize = 24;

/// Align `n` up to the given alignment.
fn align_up(n: usize, align: usize) -> usize {
    assert!(align.is_power_of_two(), "layout alignment must be a power of two");
    n.checked_add(align - 1).expect("layout alignment overflow") & !(align - 1)
}

/// Check if an element kind holds GC references.
fn elem_kind_holds_references(kind: ElemKind) -> bool {
    matches!(
        kind,
        ElemKind::PackedObject | ElemKind::HoleyObject | ElemKind::Dictionary
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::types::ElemKind;

    #[test]
    fn test_object_layout_fixed_offsets() {
        let mut table = LayoutTable::new();
        let shape_id = LayoutShapeId(1);

        let fields = vec![
            FieldLayout::new_inline("x".to_string(), 0, false),
            FieldLayout::new_inline("y".to_string(), 1, true),
            FieldLayout::new_inline("z".to_string(), 2, false),
        ];

        let layout = table.get_or_create(shape_id, &fields);

        // Same shape always has same offsets
        assert_eq!(layout.field_offset("x"), Some(OBJECT_HEADER_SIZE + 0));
        assert_eq!(layout.field_offset("y"), Some(OBJECT_HEADER_SIZE + 8));
        assert_eq!(layout.field_offset("z"), Some(OBJECT_HEADER_SIZE + 16));

        // GC ref offsets are correct
        assert_eq!(layout.gc_ref_offsets, vec![OBJECT_HEADER_SIZE + 8]);

        // Size is header + 3 fields * 8 = 24 + 24 = 48 (aligned to 8)
        assert_eq!(layout.size, 48);
    }

    #[test]
    fn test_shape_transition_preserves_layout() {
        let mut table = LayoutTable::new();
        let shape_id = LayoutShapeId(1);

        let fields = vec![
            FieldLayout::new_inline("x".to_string(), 0, false),
            FieldLayout::new_inline("y".to_string(), 1, true),
        ];

        table.get_or_create(shape_id, &fields);

        // Transition by adding a field
        let new_field = FieldLayout::new_inline("z".to_string(), 2, false);
        let new_shape_id = table.transition(shape_id, PropertyKey::String("z".to_string()), new_field);

        // Original layout unchanged
        let old_layout = table.get(shape_id).unwrap();
        assert_eq!(old_layout.fields.len(), 2);
        assert_eq!(old_layout.field_offset("x"), Some(OBJECT_HEADER_SIZE + 0));
        assert_eq!(old_layout.field_offset("y"), Some(OBJECT_HEADER_SIZE + 8));

        // New layout has the new field at the end
        let new_layout = table.get(new_shape_id).unwrap();
        assert_eq!(new_layout.fields.len(), 3);
        assert_eq!(new_layout.field_offset("x"), Some(OBJECT_HEADER_SIZE + 0));
        assert_eq!(new_layout.field_offset("y"), Some(OBJECT_HEADER_SIZE + 8));
        assert_eq!(new_layout.field_offset("z"), Some(OBJECT_HEADER_SIZE + 16));
    }

    #[test]
    #[should_panic(expected = "ordinary object shape ID zero is reserved")]
    fn table_refuses_to_construct_reserved_array_shape_as_object() {
        let mut table = LayoutTable::new();
        table.get_or_create(LayoutShapeId(0), &[]);
    }

    #[test]
    fn ordinary_shapes_do_not_reuse_reserved_or_imported_ids() {
        let mut table = LayoutTable::new();
        assert_eq!(table.next_shape_id, 1, "shape zero is reserved");
        let imported = LayoutShapeId(7);
        table.get_or_create(imported, &[FieldLayout::new_inline("old".into(), 0, false)]);
        let next = table.transition(
            imported,
            PropertyKey::String("extra".into()),
            FieldLayout::new_inline("extra".into(), 0, true),
        );
        assert_eq!(next, LayoutShapeId(8));
        assert_eq!(table.get(imported).unwrap().fields.len(), 1);
        assert_eq!(table.get(next).unwrap().fields.len(), 2);
        assert!(table.get(LayoutShapeId(0)).is_none());
    }

    #[test]
    #[should_panic(expected = "array layout size overflow")]
    fn huge_array_layout_rejects_length_overflow() {
        ObjectLayout::new_array(LayoutShapeId(0), OBJECT_HEADER_SIZE, ElemKind::PackedSmi, usize::MAX);
    }

    #[test]
    #[should_panic(expected = "string layout size overflow")]
    fn huge_utf16_layout_rejects_length_overflow() {
        ObjectLayout::new_string(OBJECT_HEADER_SIZE, usize::MAX, false);
    }

    #[test]
    fn test_array_layout_element_kinds() {
        let mut table = LayoutTable::new();
        let shape_id = LayoutShapeId(0); // Array shape ID

        // PackedSmi array (no GC refs)
        let layout_smi = ObjectLayout::new_array(shape_id, OBJECT_HEADER_SIZE, ElemKind::PackedSmi, 10);
        assert_eq!(layout_smi.gc_ref_offsets.len(), 0);
        assert_eq!(layout_smi.size, align_up(OBJECT_HEADER_SIZE + 10 * 8, 8));

        // PackedObject array (has GC refs)
        let layout_obj = ObjectLayout::new_array(shape_id, OBJECT_HEADER_SIZE, ElemKind::PackedObject, 5);
        assert_eq!(layout_obj.gc_ref_offsets.len(), 5);
        for i in 0..5 {
            assert_eq!(layout_obj.gc_ref_offsets[i], OBJECT_HEADER_SIZE + i * 8);
        }

        // HoleyObject array (has GC refs)
        let layout_holey = ObjectLayout::new_array(shape_id, OBJECT_HEADER_SIZE, ElemKind::HoleyObject, 3);
        assert_eq!(layout_holey.gc_ref_offsets.len(), 3);

        // Dictionary array (has GC refs - conservative)
        let layout_dict = ObjectLayout::new_array(shape_id, OBJECT_HEADER_SIZE, ElemKind::Dictionary, 2);
        assert_eq!(layout_dict.gc_ref_offsets.len(), 2);
    }

    #[test]
    fn test_string_layout_latin1_utf16() {
        // Latin1 string
        let latin1 = ObjectLayout::new_string(OBJECT_HEADER_SIZE, 10, true);
        assert_eq!(latin1.size, align_up(OBJECT_HEADER_SIZE + 10, 8));
        assert_eq!(latin1.gc_ref_offsets.len(), 0);

        // UTF-16 string
        let utf16 = ObjectLayout::new_string(OBJECT_HEADER_SIZE, 10, false);
        assert_eq!(utf16.size, align_up(OBJECT_HEADER_SIZE + 20, 8));
        assert_eq!(utf16.gc_ref_offsets.len(), 0);
    }

    #[test]
    fn test_measurement_collection() {
        let mut table = LayoutTable::new();
        let shape_id = LayoutShapeId(42);

        let fields = vec![
            FieldLayout::new_inline("a".to_string(), 0, true),
            FieldLayout::new_inline("b".to_string(), 1, false),
        ];

        table.get_or_create(shape_id, &fields);

        // Measure allocation size
        let size = table.measure_allocation_size(shape_id);
        assert_eq!(size, 40); // 24 header + 16 fields = 40

        // Non-existent shape returns header size
        let missing_size = table.measure_allocation_size(LayoutShapeId(999));
        assert_eq!(missing_size, OBJECT_HEADER_SIZE);
    }
}