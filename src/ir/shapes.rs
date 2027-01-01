// JX-IR Shape Table
//
// Two things live here: the `ShapeId → Shape` table the IR builds, and the
// *instance layout* a shape describes. The layout half is what the GC walks
// objects with (`gc/generational.rs`): a shape's field count and per-field
// representations are the only authority for how big an instance is and which
// of its slots hold pointers.
use crate::ssa::braun::{Shape, ShapeId};
use crate::ir::types::Type;
use crate::ir::types::ElemKind;
use std::collections::HashMap;

/// Bytes one field slot occupies in an instance.
///
/// Every field takes one 8-byte tagged slot whatever its representation, which
/// is the layout the backend already lays objects out with
/// (`ShapeInfo::field_offset` is `8 + i * 8`): a field's `Type` decides how the
/// slot is *interpreted*, never where it lives. The GC uses the same rule, so a
/// shape's instance size is a pure function of its field count and a store and
/// its load always agree on where a value lives.
pub const FIELD_SLOT_SIZE: usize = 8;

/// Round `n` up to the 8-byte alignment every instance is allocated at.
pub fn align_up8(n: usize) -> usize {
    (n + 7) & !7
}

/// One field's layout inside an instance of a shape.
///
/// Borrows the shape's own name and type so enumerating a layout allocates
/// nothing but the vector itself — the GC walks every live object with it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FieldDesc<'a> {
    /// The field's name, as the shape declares it.
    pub name: &'a str,
    /// Byte offset of the slot from the first byte *after* the object header.
    pub offset: usize,
    /// The field's static type, which decides the slot's representation.
    pub ty: &'a Type,
}

impl<'a> FieldDesc<'a> {
    /// Bytes this field occupies in the instance.
    pub fn size(&self) -> usize {
        FIELD_SLOT_SIZE
    }

    /// True when the slot holds a GC pointer rather than an inline value.
    pub fn is_reference(&self) -> bool {
        is_reference(self.ty)
    }

    /// True when the slot's recorded type proves it holds a *function* value
    /// rather than any other object — the distinction a call through the field
    /// needs (see `is_function`).
    pub fn is_function(&self) -> bool {
        is_function(self.ty)
    }
}

/// True when a field's recorded static type proves the slot holds a function
/// value rather than any other object.
///
/// This is the *positive* half of the question a call through a field has to
/// answer, and it is deliberately narrower than `is_reference`: a closure cell
/// and a function object are heap objects like any other, but only they name
/// something callable. Every other object type — a plain `ShapeObject`, a
/// `GenericObject`, an array, a collection — is a pointer whose dereference as
/// a code address is a crash, which is why the lowering rejects a call through
/// a field whose recorded type is not one of these three.
///
/// `JxValue` is deliberately absent: it is the integer-by-default tagged slot,
/// and a function arriving through a parameter, a merge or a store of an untyped
/// value carries no better type. Answering `false` there would refuse a
/// legitimate indirect call, exactly as the scalar half of the test already
/// refuses to claim one.
pub fn is_function(ty: &Type) -> bool {
    matches!(
        ty,
        Type::ClosureObject(_) | Type::FunctionObject(_) | Type::DynamicFunction(_)
    )
}

/// True when a value of `ty` lives on the GC heap and must be traced.
///
/// This is the conservative answer: `JxValue` is included because a slot typed
/// `JxValue` *may* hold a pointer, and missing one is a dangling pointer while
/// tracing one that holds an integer is caught by the heap-range check at the
/// dereference site. The scalar types (`I32`/`F64`/`Bool`/`Null`/`Undefined`)
/// are the ones that never hold a pointer.
pub fn is_reference(ty: &Type) -> bool {
    ty.is_object()
}

/// The instance layout of `shape`: one `FieldDesc` per field, in declaration
/// order, with offsets relative to the first byte after the object header.
pub fn field_descs(shape: &Shape) -> Vec<FieldDesc<'_>> {
    shape
        .field_names
        .iter()
        .zip(shape.field_types.iter())
        .enumerate()
        .map(|(i, (name, ty))| FieldDesc {
            name: name.as_str(),
            offset: i * FIELD_SLOT_SIZE,
            ty,
        })
        .collect()
}

/// Byte offset of field `index` inside an instance whose header is
/// `header_size` bytes long.
pub fn field_offset(header_size: usize, index: usize) -> usize {
    header_size + index * FIELD_SLOT_SIZE
}

/// Total size of an instance of `shape` whose header is `header_size` bytes:
/// the header plus one slot per field, 8-aligned.
pub fn instance_size(shape: &Shape, header_size: usize) -> usize {
    align_up8(header_size + shape.field_types.len() * FIELD_SLOT_SIZE)
}

/// Total size of an array instance whose header is `header_size` bytes and
/// which holds `elem_count` elements.
pub fn array_instance_size(header_size: usize, elem_count: usize) -> usize {
    align_up8(header_size + elem_count * FIELD_SLOT_SIZE)
}

/// True when a shape id denotes the *array* layout rather than a shaped
/// object.
///
/// Shape ids start at 1, so zero is what tells an array from an object: an
/// array's header carries its element count where an object's carries its
/// field count, and its element kind where an object's flags half-word is
/// unused. The GC reads that distinction off the header, so it lives here
/// beside the rest of the instance-layout rules.
pub fn is_array_shape_id(shape_id: ShapeId) -> bool {
    shape_id.0 == 0
}

/// The element kind an object header's flags half-word carries.
///
/// The backend writes the kind into the flags half-word one byte at a time, so
/// only the low byte is meaningful. A value outside the enum's range decodes as
/// `PackedSmi`, which holds no references and is therefore the safe answer: a
/// mis-decoded kind can only cost a missed trace, never a bad dereference.
pub fn elem_kind_from_flags(flags: u16) -> ElemKind {
    match flags & 0xff {
        1 => ElemKind::PackedFloat64,
        2 => ElemKind::PackedDouble,
        3 => ElemKind::PackedObject,
        4 => ElemKind::HoleySmi,
        5 => ElemKind::HoleyFloat64,
        6 => ElemKind::HoleyDouble,
        7 => ElemKind::HoleyObject,
        8 => ElemKind::Dictionary,
        // 0 and everything else: `PackedSmi`, the bottom of the lattice.
        _ => ElemKind::PackedSmi,
    }
}

/// True when an array of this element kind holds GC pointers in its elements.
///
/// `PackedSmi`/`HoleySmi` hold tagged integers and `PackedFloat64`/
/// `PackedDouble` hold raw IEEE-754 bits, so neither can name a heap object.
/// The object kinds hold pointers, and so does `Dictionary`: a dictionary-mode
/// array's elements are boxed values, each of which *may* be a pointer. That
/// last case is the conservative answer — tracing a slot that turns out to
/// hold an integer is caught by the heap-range check at the dereference site,
/// while missing one that holds a pointer is a dangling reference.
pub fn elem_kind_holds_references(kind: ElemKind) -> bool {
    matches!(
        kind,
        ElemKind::PackedObject | ElemKind::HoleyObject | ElemKind::Dictionary
    )
}

#[derive(Debug)]
pub struct ShapeTable {
    shapes: HashMap<ShapeId, Shape>,
    by_name: HashMap<String, ShapeId>,
}

impl ShapeTable {
    pub fn new() -> Self {
        Self { shapes: HashMap::new(), by_name: HashMap::new() }
    }

    pub fn insert(&mut self, shape: Shape) {
        self.by_name.insert(shape.name.clone(), shape.id);
        self.shapes.insert(shape.id, shape);
    }

    pub fn get(&self, id: ShapeId) -> Option<&Shape> {
        self.shapes.get(&id)
    }

    pub fn get_by_name(&self, name: &str) -> Option<ShapeId> {
        self.by_name.get(name).copied()
    }

    pub fn into_vec(self) -> Vec<Shape> {
        let mut vec: Vec<_> = self.shapes.into_values().collect();
        vec.sort_by_key(|s| s.id.0);
        vec
    }
}

// Agent D — object-layout / memory-density census (measurement only).
//
// This is a READ-ONLY census of the runtime object model's byte costs. It
// touches no production code path (it is `#[cfg(test)]` and prints via
// `--nocapture`); it exists so the per-object memory budget is a measured
// number rather than a guess. Private items it cannot name
// (`value::PhysicalObjectSlot`, `FIELD_POOL_PRESIZE`) are recorded from source
// with their defining line so the arithmetic stays auditable.
#[cfg(test)]
mod layout_census {
    use crate::gc::generational::{GC_HEADER_SIZE, GcHandle};
    use crate::runtime::value::{HeapObject, ObjectRef, Value};

    // Read from source (private to their modules), pinned here so the budget
    // arithmetic below is self-contained:
    //   value.rs:166  const FIELD_POOL_PRESIZE: usize = 4;
    //   value.rs:188  enum PhysicalObjectSlot { Legacy(u32), Gc(u32) }  // 8 B
    const FIELD_POOL_PRESIZE: usize = 4;
    const PHYSICAL_OBJECT_SLOT_SIZE: usize = 8; // tag + u32 index

    #[test]
    fn object_model_byte_census() {
        let v = std::mem::size_of::<Value>();
        let va = std::mem::align_of::<Value>();
        let ho = std::mem::size_of::<HeapObject>();
        let hoa = std::mem::align_of::<HeapObject>();
        let or = std::mem::size_of::<ObjectRef>();
        let gh = std::mem::size_of::<GcHandle>();

        // The GC header is a hard ABI contract (asserted in generational.rs).
        assert_eq!(GC_HEADER_SIZE, 24);

        // Structural pins: these are layout contracts, not measurements.
        assert_eq!(or, 8, "ObjectRef is one usize index");
        assert_eq!(gh, 24, "GcHandle = heap_id u64 + slot usize + generation u64");
        assert!(ho % 8 == 0 && hoa <= 8, "HeapObject occupies whole GC slots");

        // Per ordinary JS object on the physical (native-GC) path, which is
        // what `Heap::allocate` takes for shape.name == "Object":
        //   * one index-table entry  (objects: Vec<PhysicalObjectSlot>)
        //   * one handle-table entry (physical_handles: Vec<GcHandle>)
        //   * the GC payload         (GC_HEADER_SIZE + round_up8(HeapObject))
        //   * the out-of-line field buffer (FIELD_POOL_PRESIZE * Value, malloc)
        let gc_payload = GC_HEADER_SIZE + ((ho + 7) & !7);
        let field_buffer = FIELD_POOL_PRESIZE * v;
        let tables = PHYSICAL_OBJECT_SLOT_SIZE + gh;
        let per_object = gc_payload + field_buffer + tables;

        println!("CENSUS size_of Value={v} (align {va})");
        println!("CENSUS size_of HeapObject={ho} (align {hoa})");
        println!("CENSUS size_of ObjectRef={or}  size_of GcHandle={gh}");
        println!("CENSUS GC_HEADER_SIZE={GC_HEADER_SIZE}");
        println!(
            "CENSUS per-object(physical): gc_payload={gc_payload} \
             field_buffer(cap={FIELD_POOL_PRESIZE})={field_buffer} \
             tables={tables} => subtotal={per_object} B (+ malloc hdr ~16 on field_buffer)"
        );
        // A 1-field object still reserves FIELD_POOL_PRESIZE slots, so its
        // live payload is 1*Value but it is charged 4*Value of buffer.
        println!(
            "CENSUS 1-field object live payload = {} B, charged buffer = {} B (waste {} B)",
            v,
            field_buffer,
            field_buffer - v
        );
    }
}

// Agent D — isolated object-density experiments (measurement only, `#[cfg(test)]`).
//
// Each candidate below is quantified with the MEASURED struct sizes from
// `layout_census`, so the per-object byte delta is exact and reproducible
// without wiring anything into the live object model (which lives in Agent C's
// `runtime/value.rs`, `gc/**`, `runtime/heap.rs`). These are the numbers the
// team needs to decide what is safe to integrate and what the win is.
#[cfg(test)]
mod exp_object_density {
    use crate::gc::generational::GC_HEADER_SIZE;

    // Measured (layout_census) / read-from-source constants.
    const VALUE_SIZE: usize = 32; // size_of::<Value>() — measured
    const HEAP_OBJECT_SIZE: usize = 48; // size_of::<HeapObject>(): 40 + the 8 B
    // `identity` word (write-once collection-key hash, see runtime/value.rs)
    const GC_HANDLE_SIZE: usize = 24; // size_of::<GcHandle>() — measured
    const SLOT_SIZE: usize = 8; // PhysicalObjectSlot (tag + u32)
    const FIELD_POOL_PRESIZE: usize = 4; // value.rs:166
    const MALLOC_HDR: usize = 16; // glibc small-allocation chunk header (approx)

    #[inline]
    fn round_up8(n: usize) -> usize {
        (n + 7) & !7
    }

    /// Current per-object footprint (physical path), matching the census.
    fn current_per_object() -> usize {
        let gc_payload = GC_HEADER_SIZE + HEAP_OBJECT_SIZE; // 24 + 48 = 72
        let field_buffer = FIELD_POOL_PRESIZE * VALUE_SIZE; // 4 * 32 = 128
        let tables = SLOT_SIZE + GC_HANDLE_SIZE; // 8 + 24 = 32
        gc_payload + field_buffer + tables + MALLOC_HDR // 240
    }

    /// Model A1 — fixed inline field storage, capacity 4, no separate buffer.
    /// The GC payload absorbs the inline array (the GC already allocates
    /// variable-size objects; a fixed cap keeps `HeapObject` a fixed struct).
    /// Scalar prefix (shape_id u32 + flags u16 + aux u32 + len u8) rounds to 16
    /// so the inline `[Value; 4]` stays 8-aligned.
    fn inline_fixed4_per_object() -> usize {
        let prefix = 16usize; // scalars, 8-aligned
        let inline = FIELD_POOL_PRESIZE * VALUE_SIZE; // 4 * 32 = 128
        let gc_payload = GC_HEADER_SIZE + round_up8(prefix + inline); // 24 + 144 = 168
        let tables = SLOT_SIZE + GC_HANDLE_SIZE; // 32
        gc_payload + tables // 200 — no separate buffer, no malloc header
    }

    /// Model A2 — variable inline storage sized to the shape's field count.
    /// `aux` already carries the logical slot count, and the GC walks
    /// variable-size objects (arrays), so a per-shape inline size is feasible.
    fn inline_variable_per_object(fields: usize) -> usize {
        let prefix = 16usize;
        let inline = fields * VALUE_SIZE;
        let gc_payload = GC_HEADER_SIZE + round_up8(prefix + inline);
        let tables = SLOT_SIZE + GC_HANDLE_SIZE;
        gc_payload + tables
    }

    #[test]
    fn inline_storage_eliminates_the_field_buffer() {
        let cur = current_per_object();
        let a1 = inline_fixed4_per_object();
        println!("EXP-A per-object: current={cur} B  inline_fixed4={a1} B  save={} B ({:.0}%)",
            cur - a1, 100.0 * (cur - a1) as f64 / cur as f64);
        for f in [1usize, 2, 3, 4, 6, 8] {
            let v = inline_variable_per_object(f);
            // Current charges the 4-slot presized buffer regardless of f<=4;
            // beyond 4 it charges f (a fresh buffer).
            let cur_f = if f <= FIELD_POOL_PRESIZE { cur } else {
                GC_HEADER_SIZE + HEAP_OBJECT_SIZE + f * VALUE_SIZE + SLOT_SIZE + GC_HANDLE_SIZE + MALLOC_HDR
            };
            println!("EXP-A fields={f}: current={cur_f} B  inline_var={v} B  save={} B ({:.0}%)",
                cur_f.saturating_sub(v),
                100.0 * cur_f.saturating_sub(v) as f64 / cur_f as f64);
        }
        assert!(a1 < cur, "inline storage must reduce per-object bytes");
        // A 1-field variable-inline object (104 B) is under half the current
        // 240 B footprint — the 57% saving the table above reports.
        assert!(inline_variable_per_object(1) < cur / 2, "1-field inline << current");
    }

    /// Model B — interned property keys. Objects do not store keys; the win is
    /// in SHAPE metadata (`Shape.field_names: Vec<String>`), which a transition
    /// chain duplicates. Interning stores `Vec<u32>` + one global intern table.
    #[test]
    fn interned_keys_shrink_shape_metadata() {
        let fields = 4usize;
        let name_bytes = 6usize; // representative short property name
        let per_shape_strings = 24 + fields * (24 + name_bytes); // ~144
        let per_shape_interned = 24 + fields * 4; // ~40
        println!("EXP-B per-shape key metadata: Vec<String>={per_shape_strings} B  interned={per_shape_interned} B  save={} B",
            per_shape_strings - per_shape_interned);
        let shapes = 10_000usize;
        println!("EXP-B shape-explosion ({} shapes): strings={} KiB  interned={} KiB  save={} KiB",
            shapes,
            shapes * per_shape_strings / 1024,
            shapes * per_shape_interned / 1024,
            shapes * (per_shape_strings - per_shape_interned) / 1024);
        assert!(per_shape_interned < per_shape_strings);
    }

    /// Model C — compact GcHandle. Today 24 B (heap_id u64 + slot usize +
    /// generation u64). heap_id and generation are per-heap constants; slot is
    /// the only per-object-varying field. A packed (heap_id u32 + slot u32 +
    /// generation u32) handle is 12->16 B. Lives in `gc/**` (Agent C) — report.
    #[test]
    fn compact_handle_shrinks_the_handle_table() {
        let cur = GC_HANDLE_SIZE; // 24
        let packed = 16usize; // 3×u32, 8-aligned
        println!("EXP-C per-handle: current={cur} B  packed={packed} B  save={} B ({:.0}%)",
            cur - packed, 100.0 * (cur - packed) as f64 / cur as f64);
        assert!(packed < cur);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::types::Type;
    use crate::ssa::braun::ShapeId;

    fn shape(fields: &[(&str, Type)]) -> Shape {
        Shape {
            id: ShapeId(7),
            name: "Point".to_string(),
            field_names: fields.iter().map(|(n, _)| n.to_string()).collect(),
            field_types: fields.iter().map(|(_, t)| t.clone()).collect(),
            flags: 0,
            elem_kind: ElemKind::PackedSmi,
        }
    }

    #[test]
    fn field_descs_carry_offsets_and_reps() {
        let s = shape(&[
            ("x", Type::F64),
            ("next", Type::ShapeObject(1)),
            ("n", Type::I32 { range: None }),
        ]);
        let descs = field_descs(&s);
        assert_eq!(descs.len(), 3);
        assert_eq!(descs[0].offset, 0);
        assert_eq!(descs[1].offset, FIELD_SLOT_SIZE);
        assert_eq!(descs[2].offset, 2 * FIELD_SLOT_SIZE);
        // The rep decides which slots hold pointers; every slot is one word.
        assert!(!descs[0].is_reference());
        assert!(descs[1].is_reference());
        assert!(!descs[2].is_reference());
        assert_eq!(descs[1].size(), FIELD_SLOT_SIZE);
    }

    #[test]
    fn instance_size_is_header_plus_one_slot_per_field() {
        let s = shape(&[("a", Type::I32 { range: None }), ("b", Type::F64)]);
        assert_eq!(instance_size(&s, 16), 16 + 2 * FIELD_SLOT_SIZE);
        // A shape with no fields is header-only, and the size stays 8-aligned.
        let empty = shape(&[]);
        assert_eq!(instance_size(&empty, 16), 16);
        assert_eq!(instance_size(&empty, 12), 16);
    }

    #[test]
    fn field_offset_is_relative_to_the_instance() {
        assert_eq!(field_offset(16, 0), 16);
        assert_eq!(field_offset(16, 3), 16 + 3 * FIELD_SLOT_SIZE);
    }

    #[test]
    fn array_instance_size_and_elem_kind_references() {
        assert_eq!(array_instance_size(16, 4), 16 + 4 * FIELD_SLOT_SIZE);
        assert_eq!(array_instance_size(16, 0), 16);
        assert!(elem_kind_holds_references(ElemKind::PackedObject));
        assert!(elem_kind_holds_references(ElemKind::HoleyObject));
        // A dictionary array's elements are boxed values, so they may hold
        // pointers: the conservative answer traces them.
        assert!(elem_kind_holds_references(ElemKind::Dictionary));
        assert!(!elem_kind_holds_references(ElemKind::PackedSmi));
        assert!(!elem_kind_holds_references(ElemKind::HoleySmi));
        assert!(!elem_kind_holds_references(ElemKind::PackedFloat64));
        assert!(!elem_kind_holds_references(ElemKind::PackedDouble));
        assert!(!elem_kind_holds_references(ElemKind::HoleyDouble));
    }

    #[test]
    fn array_shape_ids_and_elem_kind_flags_round_trip() {
        // Shape ids start at 1, so zero is what tells an array from an object.
        assert!(is_array_shape_id(ShapeId(0)));
        assert!(!is_array_shape_id(ShapeId(1)));
        // The kind rides in the flags half-word's low byte.
        for kind in [
            ElemKind::PackedSmi,
            ElemKind::PackedFloat64,
            ElemKind::PackedDouble,
            ElemKind::PackedObject,
            ElemKind::HoleySmi,
            ElemKind::HoleyFloat64,
            ElemKind::HoleyDouble,
            ElemKind::HoleyObject,
            ElemKind::Dictionary,
        ] {
            assert_eq!(elem_kind_from_flags(kind as u16), kind);
        }
        // Anything outside the enum's range decodes to the bottom kind, which
        // holds no references — a mis-decode can never cause a bad dereference.
        assert_eq!(elem_kind_from_flags(0xff), ElemKind::PackedSmi);
        assert_eq!(elem_kind_from_flags(9), ElemKind::PackedSmi);
        assert!(!elem_kind_holds_references(elem_kind_from_flags(0xff)));
    }

    #[test]
    fn scalars_are_never_references_and_jxvalue_always_is() {
        assert!(!is_reference(&Type::I32 { range: None }));
        assert!(!is_reference(&Type::F64));
        assert!(!is_reference(&Type::Bool));
        assert!(!is_reference(&Type::Null));
        assert!(!is_reference(&Type::Undefined));
        assert!(is_reference(&Type::JxValue));
        assert!(is_reference(&Type::ShapeObject(3)));
        assert!(is_reference(&Type::ArrayObject(ElemKind::PackedObject)));
    }

    #[test]
    fn only_the_function_representations_prove_a_callable_field() {
        // The three function representations are the ones a call through a field
        // may jump to.
        assert!(is_function(&Type::ClosureObject(vec![1, 2])));
        assert!(is_function(&Type::FunctionObject(crate::ir::types::FunctionTarget::Unknown)));
        assert!(is_function(&Type::DynamicFunction(Box::new(Type::JxValue))));
        // Every other object type is a pointer that is *not* a code address, so
        // a call through a field holding one must be rejected, not attempted.
        assert!(!is_function(&Type::ShapeObject(1)));
        assert!(!is_function(&Type::ShapeUnion(vec![1, 2])));
        assert!(!is_function(&Type::GenericObject));
        assert!(!is_function(&Type::ArrayObject(ElemKind::PackedObject)));
        assert!(!is_function(&Type::MapObject(
            Box::new(Type::I32 { range: None }),
            Box::new(Type::I32 { range: None })
        )));
        // And neither is any scalar, nor the untyped tagged slot.
        assert!(!is_function(&Type::I32 { range: None }));
        assert!(!is_function(&Type::F64));
        assert!(!is_function(&Type::Bool));
        assert!(!is_function(&Type::Latin1String));
        assert!(!is_function(&Type::JxValue));
        // `FieldDesc` answers the same question for the slot it describes.
        let ty = Type::ClosureObject(vec![9]);
        let d = FieldDesc { name: "f", offset: 8, ty: &ty };
        assert!(d.is_function());
        let n = Type::I32 { range: None };
        let d = FieldDesc { name: "n", offset: 16, ty: &n };
        assert!(!d.is_function());
    }
}
