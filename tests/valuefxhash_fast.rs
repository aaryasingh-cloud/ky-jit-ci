//! The semantic side tables' hasher is a *pure accelerator*.
//!
//! `runtime::value::Heap` keys its shape index and its array/accessor/
//! arguments side tables on internal integer ids (or on a 64-bit digest of a
//! whole shape descriptor). Those maps used to use the default SipHash
//! `RandomState`; they now use the crate's `vm::fast_hash::FxHasher`
//! (`ValueBuildHasher`), with `JX_VALUE_FXHASH=0` selecting the old builder as
//! an in-binary A/B baseline.
//!
//! The whole soundness claim is: **the builder never changes an answer**.
//! FxHash is deliberately not collision resistant, so the guarantee cannot
//! come from the hash — it comes from every probe comparing full keys:
//!
//! * the shape index keeps the entire digest bucket and compares
//!   `name`, `field_names`, `field_types`, `flags` and `elem_kind` for
//!   equality on every candidate (a bucket with no equal descriptor proves the
//!   shape is absent), and
//! * the side tables are ordinary maps that compare the full integer key.
//!
//! So a hash collision can only ever cost a slower lookup — never an aliased
//! shape (which would hand an object the wrong property list) and never a
//! wrong side-table answer. This suite pins that behaviourally:
//!
//! * the same descriptor sequence interns to the **same id sequence** under
//!   both builders, including descriptors that differ only in their last
//!   field name (the bucket neighbours that a weak hash groups together);
//! * interning is exact: identical descriptors reuse an id, near-identical
//!   ones never do, and a retired descriptor never dedup-matches again;
//! * every side table round-trips identically under both builders.
//!
//! The indexed shape path only runs once the table is past its interning
//! threshold (16 shapes), so every case here builds past it first.

use std::sync::{Mutex, MutexGuard};

use jx_ir::ir::types::{ElemKind, Type};
use jx_ir::runtime::object::PropertyDesc;
use jx_ir::runtime::value::{Heap, IndexedAccessor, MappedArguments, Value};

/// The hasher switch is process-global and each `Heap` reads it while it is
/// constructed, so every case that builds a heap holds this lock. Each case
/// also restores the default on the way out, so an order-dependent failure is
/// impossible.
static SWITCH: Mutex<()> = Mutex::new(());

struct SwitchGuard {
    _lock: MutexGuard<'static, ()>,
}

impl SwitchGuard {
    fn new(fxhash: bool) -> Self {
        // A poisoned lock still serialises; the flag itself is reset below.
        let lock = match SWITCH.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        jx_ir::runtime::value::set_value_fxhash(fxhash);
        Self { _lock: lock }
    }
}

impl Drop for SwitchGuard {
    fn drop(&mut self) {
        jx_ir::runtime::value::set_value_fxhash(true);
    }
}

fn describe(i: usize) -> (String, Vec<String>, Vec<Type>, u16, ElemKind) {
    // Four name families that share a prefix and diverge only in their last
    // characters — exactly the descriptor set a non-randomising hash groups
    // into one bucket. The trailing index makes every descriptor distinct, so
    // two entries in `seed` may never share an id.
    let prefix = match i % 4 {
        0 => "Bag",
        1 => "Bagx",
        2 => "Bagxy",
        _ => "Bagz",
    };
    let name = format!("{prefix}{i}");
    let fields = match i % 3 {
        0 => vec!["a".to_string()],
        1 => vec!["a".to_string(), "b".to_string()],
        _ => vec!["b".to_string(), "a".to_string()],
    };
    let types = vec![Type::JxValue; fields.len()];
    (name, fields, types, (i % 3) as u16, ElemKind::PackedObject)
}

/// Build `heap`'s first 40 shapes, past the linear-interning threshold, then
/// return every id assigned for `describe(0..40)`.
fn seed(heap: &mut Heap) -> Vec<u32> {
    (0..40)
        .map(|i| {
            let (name, fields, types, flags, kind) = describe(i);
            heap.create_shape(name, fields, types, flags, kind)
        })
        .collect()
}

/// Creating the same descriptor again must return the id it already has, and
/// the descriptor that comes back must be the one that was asked for.
fn intern_round_trip() -> Vec<u32> {
    let mut heap = Heap::new();
    let first = seed(&mut heap);
    let again: Vec<u32> = (0..40)
        .map(|i| {
            let (name, fields, types, flags, kind) = describe(i);
            heap.create_shape(name, fields, types, flags, kind)
        })
        .collect();
    assert_eq!(first, again, "an identical descriptor must reuse its id");
    for (i, &id) in first.iter().enumerate() {
        let (name, fields, _, flags, kind) = describe(i);
        let shape = heap.get_shape(id).expect("a live id must resolve");
        assert_eq!(shape.id, id);
        assert_eq!(shape.name, name, "shape {id} carries another name");
        assert_eq!(shape.field_names, fields, "shape {id} carries other fields");
        assert_eq!(shape.flags, flags);
        assert_eq!(shape.elem_kind, kind);
    }
    // Every descriptor in the set is distinct, so no two ids may coincide —
    // a hash collision that was accepted as equality would show up here as a
    // duplicate id carrying the wrong descriptor.
    let mut sorted = first.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted.len(), first.len(), "two descriptors aliased one shape");
    first
}

#[test]
fn fxhash_and_siphash_intern_to_the_same_ids() {
    let fx = {
        let _guard = SwitchGuard::new(true);
        intern_round_trip()
    };
    std::thread::yield_now();
    let sip = {
        let _guard = SwitchGuard::new(false);
        intern_round_trip()
    };
    assert_eq!(fx, sip, "the hasher must not influence interned ids");
}

#[test]
fn identical_descriptors_after_the_threshold_share_one_shape() {
    let _guard = SwitchGuard::new(true);
    let mut heap = Heap::new();
    let _ = seed(&mut heap);
    let (name, fields, types, flags, kind) = describe(3);
    let a = heap.create_shape(name.clone(), fields.clone(), types.clone(), flags, kind);
    let b = heap.create_shape(name, fields, types, flags, kind);
    assert_eq!(a, b, "an exact descriptor must intern instead of appending");
}

#[test]
fn near_identical_descriptors_never_alias() {
    let _guard = SwitchGuard::new(true);
    let mut heap = Heap::new();
    let _ = seed(&mut heap);
    // Same name, fields differing only in order and in the last character;
    // same fields with a different flag set; same everything with a different
    // element kind. Each must get its own id and keep its own descriptor.
    let variants: Vec<(String, Vec<String>, Vec<Type>, u16, ElemKind)> = vec![
        ("Twin".into(), vec!["aa".into(), "bb".into()], vec![Type::JxValue; 2], 0, ElemKind::PackedObject),
        ("Twin".into(), vec!["bb".into(), "aa".into()], vec![Type::JxValue; 2], 0, ElemKind::PackedObject),
        ("Twin".into(), vec!["aa".into(), "bc".into()], vec![Type::JxValue; 2], 0, ElemKind::PackedObject),
        ("Twin".into(), vec!["aa".into(), "bb".into()], vec![Type::JxValue; 2], 1, ElemKind::PackedObject),
        ("Twin".into(), vec!["aa".into(), "bb".into()], vec![Type::JxValue; 2], 0, ElemKind::PackedDouble),
        ("Twin".into(), vec!["aa".into(), "bb".into()], vec![Type::F64; 2], 0, ElemKind::PackedObject),
    ];
    let ids: Vec<u32> = variants
        .iter()
        .map(|(n, f, t, fl, k)| heap.create_shape(n.clone(), f.clone(), t.clone(), *fl, *k))
        .collect();
    let mut sorted = ids.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted.len(), ids.len(), "distinct descriptors aliased a shape");
    for ((_, fields, types, flags, kind), id) in variants.iter().zip(ids.iter()) {
        let shape = heap.get_shape(*id).expect("live id");
        assert_eq!(&shape.field_names, fields);
        assert_eq!(&shape.field_types, types);
        assert_eq!(shape.flags, *flags);
        assert_eq!(shape.elem_kind, *kind);
    }
}

#[test]
fn a_retired_descriptor_never_dedup_matches_again() {
    let _guard = SwitchGuard::new(true);
    let mut heap = Heap::new();
    let ids = seed(&mut heap);
    // Retire one descriptor, recreate it: the rebuild must be a new shape with
    // the requested descriptor, not a resurrection of the retired id.
    heap.retire_shape(ids[5]);
    let (name, fields, types, flags, kind) = describe(5);
    let rebuilt = heap.create_shape(name, fields, types, flags, kind);
    assert_ne!(rebuilt, ids[5], "a retired descriptor must not be reused");
    let shape = heap.get_shape(rebuilt).expect("the rebuilt shape is live");
    assert_eq!(shape.field_names, describe(5).1);
    // The persisted heap must still find the untouched descriptors.
    for i in [0usize, 2, 7, 9, 17, 39] {
        let (name, fields, types, flags, kind) = describe(i);
        assert_eq!(
            heap.create_shape(name, fields, types, flags, kind),
            ids[i],
            "descriptor {i} lost its interned id after a retirement"
        );
    }
}

#[test]
fn side_tables_round_trip_under_both_builders() {
    fn body(_fxhash: bool) {
        let mut heap = Heap::new();
        let shape = heap.create_shape(
            "Bag".into(),
            vec!["a".into(), "b".into()],
            vec![Type::JxValue; 2],
            0,
            ElemKind::PackedObject,
        );
        let obj = heap.allocate(shape, 2);

        // Logical array length override.
        assert_eq!(heap.array_length_override(obj), None);
        heap.set_array_logical_length(obj, 7);
        assert_eq!(heap.array_length_override(obj), Some(7));
        heap.clear_array_logical_length(obj);
        assert_eq!(heap.array_length_override(obj), None);

        // Named array properties (insertion order preserved).
        let data = || PropertyDesc {
            enumerable: Some(true),
            configurable: Some(true),
            value: Some(Value::Int(1)),
            writable: Some(true),
            get: None,
            set: None,
        };
        heap.set_array_named_property(obj, "x".to_string(), data());
        heap.set_array_named_property(obj, "y".to_string(), data());
        let named = heap.array_named(obj).expect("named rows survive");
        assert_eq!(named.iter().map(|(k, _)| k.as_str()).collect::<Vec<_>>(), vec!["x", "y"]);
        assert!(heap.array_named_property(obj, "x").is_some());
        assert!(heap.array_named_property(obj, "nope").is_none());
        heap.remove_array_named_property(obj, "x");
        assert!(heap.array_named_property(obj, "x").is_none());
        assert!(heap.array_named_property(obj, "y").is_some());
        heap.clear_array_named(obj);
        assert!(heap.array_named(obj).is_none());

        // Indexed accessors.
        let pair = || IndexedAccessor { get: Value::Undefined, set: Value::Undefined };
        heap.set_indexed_accessor(obj, 3, pair());
        assert!(heap.indexed_accessor(obj, 3).is_some());
        assert!(heap.indexed_accessor(obj, 4).is_none());
        heap.remove_indexed_accessor(obj, 3);
        assert!(heap.indexed_accessor(obj, 3).is_none());
        assert!(heap.indexed_accessors(obj).is_none(), "the empty map is dropped");

        // Mapped arguments.
        let env = heap.allocate(shape, 2);
        let mut names = std::collections::HashMap::new();
        names.insert(0usize, "a".to_string());
        names.insert(1usize, "b".to_string());
        heap.set_arguments_map(obj, MappedArguments { env, names });
        let map = heap.arguments_map(obj).expect("arguments map survives");
        assert_eq!(map.env, env);
        assert_eq!(map.names.len(), 2);
        heap.clear_arguments_map(obj);
        assert!(heap.arguments_map(obj).is_none());

        // A different object index must never see another object's rows.
        let other = heap.allocate(shape, 2);
        assert!(heap.array_length_override(other).is_none());
        assert!(heap.indexed_accessors(other).is_none());
        assert!(heap.arguments_map(other).is_none());
    }
    {
        let _guard = SwitchGuard::new(true);
        body(true);
    }
    std::thread::yield_now();
    {
        let _guard = SwitchGuard::new(false);
        body(false);
    }
}

#[test]
fn many_shapes_stay_exact_under_the_fast_hasher() {
    let _guard = SwitchGuard::new(true);
    let mut heap = Heap::new();
    // Intersperse fresh descriptors with repeats so the index grows, retires
    // and re-finds within one run; every repeat must resolve to its own id and
    // every fresh one to a distinct id with the right fields.
    let mut known: Vec<Option<u32>> = vec![None; 600];
    let mut live: Vec<u32> = Vec::new();
    for step in 0..1800usize {
        let i = (step * 37) % 600;
        if step % 41 == 40 && !live.is_empty() {
            // Retire a live shape so the buckets are pruned under pressure.
            let victim = live.swap_remove(step % live.len());
            heap.retire_shape(victim);
            continue;
        }
        let fields = vec![format!("k{}", i % 7), format!("v{i}")];
        let types = vec![Type::JxValue; 2];
        let id = heap.create_shape("Row".into(), fields.clone(), types, (i % 2) as u16, ElemKind::PackedObject);
        if let Some(previous) = known[i] {
            // The descriptor is unchanged; unless its shape was retired it must
            // intern to the same id.
            if heap.get_shape(previous).is_some_and(|s| !s.field_names.is_empty()) {
                assert_eq!(id, previous, "step {step} lost the interned descriptor {i}");
            }
        }
        known[i] = Some(id);
        let shape = heap.get_shape(id).expect("live id");
        assert_eq!(shape.field_names, fields, "step {step} aliased descriptor {i}");
        live.push(id);
    }
}
