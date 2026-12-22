//! Agent 1 P3: checked semantic-heap access stays within the canonical
//! moving-GC-aware handle owner; invalid handles fail without a panic.
use jx_ir::ir::types::{ElemKind, Type};
use jx_ir::runtime::value::{Heap, ObjectRef, Value};
use jx_ir::vm::helpers::{heap_get, heap_get_mut};

#[test]
fn checked_heap_read_write_and_invalid_handles() {
    let mut heap = Heap::new();
    let shape = heap.create_shape(
        "Object".to_string(),
        vec!["value".to_string()],
        vec![Type::JxValue],
        0,
        ElemKind::PackedObject,
    );
    let live = heap.allocate(shape, 1);
    assert_eq!(heap_get(&heap, live).unwrap().fields.len(), 1);
    heap_get_mut(&mut heap, live).unwrap().fields[0] = Value::Int(73);
    assert_eq!(heap_get(&heap, live).unwrap().fields[0], Value::Int(73));

    // Do not let malformed canonical IDs wrap into a neighbor's object
    // or accidentally dereference stale physical storage.
    let invalid = ObjectRef(live.0 + 1024);
    assert!(heap_get(&heap, invalid).unwrap_err().contains("out of range"));
    assert!(heap_get_mut(&mut heap, invalid).is_err());
    assert!(heap_get(&heap, ObjectRef(usize::MAX)).is_err());
}
