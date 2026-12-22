// Agent 1 Round 56 — black-box VM/native physical ownership tests.
//
// This proves the *current two-stage* tracing contract: JS references in
// out-of-line Vec<Value> and semantic descriptor sidecars are traced by the
// VM collector, while all ordinary records are strongly rooted in native
// GcHeap during native minor/major relocation. It does NOT claim that native
// GcHeap scans dynamic Value buffers or that compiled Metal supports objects.
use jx_ir::ir::types::ElemKind;
use jx_ir::runtime::object::{set_proto_link, PropertyDesc};
use jx_ir::runtime::value::{IndexedAccessor, ObjectRef, Value};
use jx_ir::vm::interpreter::Interpreter;
use std::sync::Mutex;

// VM collections update shared wrapper bookkeeping; serialize this cohort.
static COHORT_LOCK: Mutex<()> = Mutex::new(());

fn fresh(vm: &mut Interpreter) -> ObjectRef {
    match vm.vm_new_object().expect("VM ordinary object") {
        Value::Object(r) => r,
        other => panic!("expected object, got {other:?}"),
    }
}

fn value_of(vm: &mut Interpreter, obj: ObjectRef, key: &str) -> Value {
    vm.vm_get_prop(Value::Object(obj), Value::String(key.into()))
        .expect("object property")
}

#[test]
fn ordinary_out_of_line_and_sidecar_edges_survive_two_moving_collectors() {
    let _serial = COHORT_LOCK.lock().unwrap();
    let mut vm = Interpreter::new();
    let shape = vm.object_shape();
    for _ in 0..330 {
        vm.heap.allocate(shape, 0);
    }
    let parent = fresh(&mut vm);
    let child = fresh(&mut vm);
    let proto = fresh(&mut vm);
    let array_shape =
        vm.heap
            .create_shape("Array".into(), vec![], vec![], 0, ElemKind::PackedObject);
    let legacy_array = vm.heap.allocate(array_shape, 0);

    vm.vm_set_prop(
        Value::Object(parent),
        Value::String("child".into()),
        Value::Object(child),
    )
    .unwrap();
    vm.vm_set_prop(
        Value::Object(child),
        Value::String("sidecar".into()),
        Value::Object(legacy_array),
    )
    .unwrap();
    set_proto_link(vm.heap.get_mut(parent), Some(proto));
    vm.vm_set_prop(
        Value::Object(proto),
        Value::String("inherited".into()),
        Value::Int(42),
    )
    .unwrap();

    // Array sidecars are not migrated, yet their referenced JS objects must
    // still be marked, relocated and rewritten by the VM semantic collector.
    vm.heap.set_array_named_property(
        legacy_array,
        "parent".into(),
        PropertyDesc {
            value: Some(Value::Object(parent)),
            ..Default::default()
        },
    );
    vm.heap.set_indexed_accessor(
        legacy_array,
        23,
        IndexedAccessor {
            get: Value::BuiltinMethod {
                receiver: Box::new(Value::Object(proto)),
                method: "test-gc-edge".into(),
            },
            set: Value::Object(child),
        },
    );

    let semantic = vm.heap.pin_root(parent).expect("semantic receipt");
    let physical = vm
        .heap
        .pin_physical_from_canonical_root(semantic)
        .expect("physical receipt");
    let before = vm
        .heap
        .native_physical_heap()
        .unwrap()
        .resolve_native_handle(physical)
        .unwrap();

    vm.heap
        .native_physical_heap_mut()
        .unwrap()
        .collect_nursery();
    let moved = vm
        .heap
        .native_physical_heap()
        .unwrap()
        .resolve_native_handle(physical)
        .unwrap();
    assert_ne!(before, moved, "minor collector must actually evacuate");
    vm.heap
        .native_physical_heap_mut()
        .unwrap()
        .gc_mut()
        .collect_old_gen();

    assert_eq!(value_of(&mut vm, parent, "inherited"), Value::Int(42));
    assert_eq!(value_of(&mut vm, parent, "child"), Value::Object(child));
    let stats = vm.collect_garbage(&[]);
    assert!(stats.compacted, "large dead prefix should compact");

    // Semantic compaction replaces the native owner; the old physical token
    // must fail closed rather than accidentally alias another object.
    assert!(vm
        .heap
        .native_physical_heap()
        .unwrap()
        .resolve_native_handle(physical)
        .is_none());
    let relocated = vm.heap.resolve_root(semantic).expect("root survived");
    let new_physical = vm
        .heap
        .pin_physical_from_canonical_root(semantic)
        .expect("physical root must rebind");
    assert!(vm
        .heap
        .native_physical_heap()
        .unwrap()
        .resolve_native_handle(new_physical)
        .is_some());

    let new_child = value_of(&mut vm, relocated, "child")
        .as_object()
        .expect("moved child");
    let new_array = value_of(&mut vm, new_child, "sidecar")
        .as_object()
        .expect("legacy array still reachable");
    assert_eq!(value_of(&mut vm, relocated, "inherited"), Value::Int(42));
    assert_eq!(
        vm.heap
            .array_named_property(new_array, "parent")
            .unwrap()
            .value,
        Some(Value::Object(relocated))
    );
    let indexed = vm
        .heap
        .indexed_accessors(new_array)
        .unwrap()
        .get(&23)
        .unwrap();
    assert_eq!(indexed.set, Value::Object(new_child));
    let Value::BuiltinMethod { receiver, .. } = &indexed.get else {
        panic!("sidecar bound receiver lost");
    };
    let moved_proto = receiver.as_object().expect("prototype target");
    assert_eq!(value_of(&mut vm, moved_proto, "inherited"), Value::Int(42));

    assert!(vm
        .heap
        .native_physical_heap_mut()
        .unwrap()
        .release_native_handle(new_physical));
    assert!(vm.heap.release_root(semantic));
    assert!(vm.heap.resolve_root(semantic).is_none());
}

#[test]
fn callback_write_then_forced_native_move_keeps_exact_object_identity() {
    let _serial = COHORT_LOCK.lock().unwrap();
    let mut vm = Interpreter::new();
    let object = fresh(&mut vm);
    let root = vm.heap.pin_migrated_root(object).expect("migrated root");
    let physical = vm
        .heap
        .pin_physical_from_canonical_root(root)
        .expect("physical owner");
    let mut effect_count = 0;
    let mut callback = |vm: &mut Interpreter| -> Result<(), &'static str> {
        effect_count += 1;
        vm.vm_set_prop(
            Value::Object(object),
            Value::String("effect".into()),
            Value::Int(effect_count),
        )
        .expect("once-only write");
        vm.heap
            .native_physical_heap_mut()
            .unwrap()
            .collect_nursery();
        Err("guest exception")
    };
    assert_eq!(callback(&mut vm), Err("guest exception"));
    assert_eq!(effect_count, 1);
    assert_eq!(value_of(&mut vm, object, "effect"), Value::Int(1));
    assert!(vm
        .heap
        .native_physical_heap()
        .unwrap()
        .resolve_native_handle(physical)
        .is_some());
    assert_eq!(vm.heap.resolve_root(root), Some(object));
    assert!(vm
        .heap
        .native_physical_heap_mut()
        .unwrap()
        .release_native_handle(physical));
    assert!(vm.heap.release_root(root));
}

#[test]
fn physical_to_semantic_receipts_reject_foreign_and_released_handles() {
    let _serial = COHORT_LOCK.lock().unwrap();
    let mut a = Interpreter::new();
    let mut b = Interpreter::new();
    let object_a = fresh(&mut a);
    let object_b = fresh(&mut b);
    let root_a = a.heap.pin_physical_root(object_a).unwrap();
    let root_b = b.heap.pin_physical_root(object_b).unwrap();

    assert!(a.heap.pin_canonical_from_physical_root(root_b).is_none());
    let semantic_a = a
        .heap
        .pin_canonical_from_physical_root(root_a)
        .expect("valid checked same-heap handle");
    assert_eq!(a.heap.resolve_root(semantic_a), Some(object_a));

    assert!(a
        .heap
        .native_physical_heap_mut()
        .unwrap()
        .release_native_handle(root_a));
    assert!(a.heap.pin_canonical_from_physical_root(root_a).is_none());
    assert!(a.heap.release_root(semantic_a));
    assert!(b
        .heap
        .native_physical_heap_mut()
        .unwrap()
        .release_native_handle(root_b));
}
