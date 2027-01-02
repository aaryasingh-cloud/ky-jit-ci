// Direct unit tests for the canonical JS semantic helpers in
// `src/vm/helpers.rs` (FINAL.md §3.3) — the single semantic authority shared by
// bytecode dispatch, IC misses, native generic calls and differential tests.
//
// Previously these helpers had only indirect coverage through the interpreter;
// these tests pin their contracts directly: conversions, equality, arithmetic,
// property keys, heap guards, prototype links, and the iterator-close helpers.

use jx_ir::reference::interpreter::{Heap, HeapObject, ObjectRef, Value};
use jx_ir::vm::exceptions::needs_iterator_close;
use jx_ir::vm::helpers::{
    abstract_eq, add, as_f64, compare, dynamic_field_type, heap_get, heap_get_mut, int_or_float,
    is_array, is_closure, js_number_to_string, neg, num_binop, obj_flags, object_elem_kind,
    prop_key, proto_of, render, set_proto_link, strict_eq, to_boolean, CmpOp, NumOp, PropKey,
    FLAG_ARRAY, FLAG_CLOSURE,
};
use jx_ir::vm::Instr;
use jx_ir::{ElemKind, Type};

fn s(v: &str) -> Value {
    Value::String(v.into())
}

// ---------------------------------------------------------------------------
// render / js_number_to_string (ToString for primitives)
// ---------------------------------------------------------------------------

#[test]
fn render_all_value_kinds() {
    assert_eq!(render(&Value::Undefined), "undefined");
    assert_eq!(render(&Value::Null), "null");
    assert_eq!(render(&Value::Bool(true)), "true");
    assert_eq!(render(&Value::Bool(false)), "false");
    assert_eq!(render(&Value::Int(-42)), "-42");
    assert_eq!(render(&Value::Int(0)), "0");
    assert_eq!(render(&Value::Float(1.5)), "1.5");
    assert_eq!(render(&Value::Float(2.0)), "2"); // integral double: no decimal point
    assert_eq!(render(&Value::Float(f64::NAN)), "NaN");
    assert_eq!(render(&s("hi")), "hi");
    // A symbol has no ToString (ES §7.1.17 rejects it), so this heap-free
    // renderer must never spell the engine's internal id (`Symbol(3)`): a
    // well-known id keeps node's descriptive name, a local id renders bare.
    // `String(sym)` / `sym.toString()` get the real description from the
    // interpreter's SymbolRegistry, not from here.
    assert_eq!(render(&Value::Symbol(3)), "Symbol()");
    let iterator = jx_ir::runtime::symbol::well_known_symbol("iterator").unwrap();
    assert_eq!(render(&Value::Symbol(iterator)), "Symbol(Symbol.iterator)");
    assert_eq!(render(&Value::Object(ObjectRef(0))), "[object Object]");
    // A callable with no interpreter in reach answers the ECMAScript
    // §20.2.4.6 NativeFunction form (`function name() { [native code] }`),
    // never a "[code]" placeholder no engine prints and no parser accepts.
    assert_eq!(
        render(&Value::Closure { func: 2, env: 0 }),
        "function () { [native code] }"
    );
    // Internal TDZ sentinel — never a normal JS value, but render must not panic.
    assert_eq!(render(&Value::TdzSentinel), "<tdz-sentinel>");
}

#[test]
fn js_number_to_string_edges() {
    assert_eq!(js_number_to_string(f64::NAN), "NaN");
    assert_eq!(js_number_to_string(0.0), "0");
    assert_eq!(js_number_to_string(-0.0), "0"); // signed zero prints as "0"
    assert_eq!(js_number_to_string(42.0), "42");
    assert_eq!(js_number_to_string(-7.0), "-7");
    assert_eq!(js_number_to_string(1.5), "1.5");
    assert_eq!(js_number_to_string(0.1), "0.1");
    // Integral doubles below 1e21 print without a decimal point.
    assert_eq!(js_number_to_string(1e15), "1000000000000000");
    assert_eq!(js_number_to_string(9007199254740992.0), "9007199254740992"); // 2^53
    // At/above 1e21 ECMAScript Number::toString uses exponential notation
    // (node v22: String(1e21) === "1e+21").
    assert_eq!(js_number_to_string(1e21), "1e+21");
    // Non-integral values use Display formatting.
    assert_eq!(js_number_to_string(-2.5), "-2.5");
}

// ---------------------------------------------------------------------------
// as_f64 (ToNumber for primitives) / int_or_float / to_boolean (ToBoolean)
// ---------------------------------------------------------------------------

#[test]
fn as_f64_to_number_edges() {
    assert_eq!(as_f64(&Value::Int(-7)).unwrap(), -7.0);
    assert_eq!(as_f64(&Value::Float(2.5)).unwrap(), 2.5);
    assert_eq!(as_f64(&Value::Bool(true)).unwrap(), 1.0);
    assert_eq!(as_f64(&Value::Bool(false)).unwrap(), 0.0);
    assert_eq!(as_f64(&Value::Null).unwrap(), 0.0); // ToNumber(null) = +0
    assert!(as_f64(&Value::Undefined).unwrap().is_nan()); // ToNumber(undefined) = NaN
    // ES ToNumber: a string parses per StringToNumber (`+"12"` is 12, node
    // v22). Symbols and ordinary objects are TypeErrors; a function object's
    // ToPrimitive answers its source text, which never parses, so a closure
    // is NaN; the TDZ sentinel is a ReferenceError, never a panic.
    assert_eq!(as_f64(&s("12")).unwrap(), 12.0);
    assert!(as_f64(&s("nope")).unwrap().is_nan());
    assert!(as_f64(&Value::Symbol(1)).is_err());
    assert!(as_f64(&Value::Object(ObjectRef(0))).is_err());
    assert!(as_f64(&Value::Closure { func: 0, env: 0 }).unwrap().is_nan());
    assert!(as_f64(&Value::TdzSentinel).is_err());
}

#[test]
fn int_or_float_i32_boundaries() {
    assert!(matches!(int_or_float(0), Value::Int(0)));
    assert!(matches!(int_or_float(i32::MAX as i64), Value::Int(i32::MAX)));
    assert!(matches!(int_or_float(i32::MIN as i64), Value::Int(i32::MIN)));
    // Outside i32 the value widens to Float (skeleton widening on overflow).
    assert!(matches!(int_or_float(i32::MAX as i64 + 1), Value::Float(f) if f == 2147483648.0));
    assert!(matches!(int_or_float(i32::MIN as i64 - 1), Value::Float(f) if f == -2147483649.0));
}

#[test]
fn to_boolean_truthiness_table() {
    // Falsy (spec §1.2): undefined, null, false, 0, -0, NaN, ""
    for v in [
        Value::Undefined,
        Value::Null,
        Value::Bool(false),
        Value::Int(0),
        Value::Float(0.0),
        Value::Float(-0.0),
        Value::Float(f64::NAN),
        s(""),
    ] {
        assert!(!to_boolean(&v), "expected falsy: {v:?}");
    }
    // Truthy: everything else, including "0" and "false" strings.
    for v in [
        Value::Bool(true),
        Value::Int(1),
        Value::Int(-1),
        Value::Float(0.5),
        s("0"),
        s("false"),
        Value::Symbol(1),
        Value::Object(ObjectRef(0)),
        Value::Closure { func: 0, env: 0 },
        Value::TdzSentinel, // unreachable in practice (CheckTDZ throws first)
    ] {
        assert!(to_boolean(&v), "expected truthy: {v:?}");
    }
}

// ---------------------------------------------------------------------------
// strict_eq (===) vs abstract_eq (==)
// ---------------------------------------------------------------------------

#[test]
fn strict_eq_type_matrix() {
    // Same-type pairs.
    assert!(strict_eq(&Value::Undefined, &Value::Undefined));
    assert!(strict_eq(&Value::Null, &Value::Null));
    assert!(strict_eq(&Value::Bool(true), &Value::Bool(true)));
    assert!(!strict_eq(&Value::Bool(true), &Value::Bool(false)));
    assert!(strict_eq(&Value::Int(5), &Value::Int(5)));
    assert!(strict_eq(&s("a"), &s("a")));
    assert!(strict_eq(&Value::Symbol(1), &Value::Symbol(1)));
    assert!(!strict_eq(&Value::Symbol(1), &Value::Symbol(2)));
    assert!(strict_eq(&Value::Object(ObjectRef(3)), &Value::Object(ObjectRef(3))));
    assert!(!strict_eq(&Value::Object(ObjectRef(3)), &Value::Object(ObjectRef(4))));
    assert!(strict_eq(&Value::Closure { func: 1, env: 0 }, &Value::Closure { func: 1, env: 0 }));
    // Int/Float numeric coercion (spec §1.3): 1 === 1.0.
    assert!(strict_eq(&Value::Int(1), &Value::Float(1.0)));
    assert!(strict_eq(&Value::Float(1.0), &Value::Int(1)));
    assert!(!strict_eq(&Value::Int(1), &Value::Float(1.5)));
    // NaN !== NaN.
    assert!(!strict_eq(&Value::Float(f64::NAN), &Value::Float(f64::NAN)));
    // Different types are never strictly equal (no Bool/Null/Undefined coercion).
    assert!(!strict_eq(&Value::Int(0), &Value::Bool(false)));
    assert!(!strict_eq(&Value::Null, &Value::Undefined));
    assert!(!strict_eq(&Value::Bool(true), &Value::Int(1)));
    assert!(!strict_eq(&s("1"), &Value::Int(1)));
    assert!(!strict_eq(&Value::Int(1), &Value::Object(ObjectRef(1))));
}

#[test]
fn abstract_eq_skeleton_matches_strict() {
    // Phase 2 skeleton: abstract equality is strict on primitives (no user-code
    // coercion paths yet), identity on objects.
    let pairs = [
        (Value::Null, Value::Null),
        (Value::Int(1), Value::Float(1.0)),
        (Value::Object(ObjectRef(2)), Value::Object(ObjectRef(2))),
        (Value::Object(ObjectRef(2)), Value::Object(ObjectRef(3))),
        (Value::Bool(true), Value::Bool(true)),
        (Value::Null, Value::Int(0)),
        (s("a"), Value::Int(1)),
    ];
    for (a, b) in &pairs {
        assert_eq!(abstract_eq(a, b), strict_eq(a, b), "agreeing pairs: {a:?} == {b:?}");
    }
    // ES Abstract Equality (node v22): null == undefined is true, and a
    // number/string pair compares numerically (`"1" == 1` is true).
    assert!(abstract_eq(&Value::Null, &Value::Undefined));
    assert!(abstract_eq(&Value::Undefined, &Value::Null));
    assert!(abstract_eq(&Value::Int(1), &Value::Float(1.0)));
    assert!(abstract_eq(&s("1"), &Value::Int(1)));
    assert!(abstract_eq(&s("0"), &Value::Bool(false)));
    assert!(abstract_eq(&Value::Int(1), &Value::Bool(true)));
}

// ---------------------------------------------------------------------------
// num_binop / add / neg (arithmetic)
// ---------------------------------------------------------------------------

#[test]
fn num_binop_int_ops_stay_int() {
    assert!(matches!(num_binop(NumOp::Add, Value::Int(2), Value::Int(3)).unwrap(), Value::Int(5)));
    assert!(matches!(num_binop(NumOp::Sub, Value::Int(2), Value::Int(3)).unwrap(), Value::Int(-1)));
    assert!(matches!(num_binop(NumOp::Mul, Value::Int(4), Value::Int(5)).unwrap(), Value::Int(20)));
    // JS `/` always yields a double (10/2 === 5, 7/2 === 3.5).
    assert!(matches!(num_binop(NumOp::Div, Value::Int(10), Value::Int(2)).unwrap(), Value::Float(f) if f == 5.0));
    assert!(matches!(num_binop(NumOp::Div, Value::Int(7), Value::Int(2)).unwrap(), Value::Float(f) if f == 3.5));
    assert!(matches!(num_binop(NumOp::Mod, Value::Int(7), Value::Int(3)).unwrap(), Value::Int(1)));
    assert!(matches!(num_binop(NumOp::Mod, Value::Int(-7), Value::Int(3)).unwrap(), Value::Int(-1)));
}

#[test]
fn num_binop_div_mod_by_zero() {
    // x / 0 → ±Infinity (float), x % 0 → NaN — never a panic.
    match num_binop(NumOp::Div, Value::Int(1), Value::Int(0)).unwrap() {
        Value::Float(f) => assert!(f.is_infinite() && f > 0.0),
        other => panic!("expected +Inf, got {other:?}"),
    }
    match num_binop(NumOp::Div, Value::Int(-1), Value::Int(0)).unwrap() {
        Value::Float(f) => assert!(f.is_infinite() && f < 0.0),
        other => panic!("expected -Inf, got {other:?}"),
    }
    match num_binop(NumOp::Mod, Value::Int(1), Value::Int(0)).unwrap() {
        Value::Float(f) => assert!(f.is_nan()),
        other => panic!("expected NaN, got {other:?}"),
    }
    // Float division by zero likewise.
    match num_binop(NumOp::Div, Value::Float(1.0), Value::Float(0.0)).unwrap() {
        Value::Float(f) => assert!(f.is_infinite() && f > 0.0),
        other => panic!("expected +Inf, got {other:?}"),
    }
}

#[test]
fn num_binop_overflow_widens_and_wraps() {
    // Mul overflow beyond i32 widens to Float.
    match num_binop(NumOp::Mul, Value::Int(i32::MAX), Value::Int(2)).unwrap() {
        Value::Float(f) => assert_eq!(f, 4294967294.0),
        other => panic!("expected Float(4294967294), got {other:?}"),
    }
    // Add overflow beyond i32 widens to Float.
    match num_binop(NumOp::Add, Value::Int(1 << 30), Value::Int(1 << 30)).unwrap() {
        Value::Float(f) => assert_eq!(f, 2147483648.0),
        other => panic!("expected Float(2^31), got {other:?}"),
    }
    // i32::MAX + 1 = 2^31: the i64 wrapping_add does not wrap here, so the
    // result widens to Float (matching JS double semantics for this case).
    match num_binop(NumOp::Add, Value::Int(i32::MAX), Value::Int(1)).unwrap() {
        Value::Float(f) => assert_eq!(f, 2147483648.0),
        other => panic!("expected Float(2^31), got {other:?}"),
    }
}

#[test]
fn num_binop_float_mixed_and_errors() {
    // Mixed Int/Float promotes to Float.
    assert!(matches!(
        num_binop(NumOp::Add, Value::Int(1), Value::Float(0.5)).unwrap(),
        Value::Float(f) if f == 1.5
    ));
    assert!(matches!(
        num_binop(NumOp::Sub, Value::Float(1.0), Value::Int(2)).unwrap(),
        Value::Float(f) if f == -1.0
    ));
    assert!(matches!(
        num_binop(NumOp::Mod, Value::Float(5.5), Value::Float(2.0)).unwrap(),
        Value::Float(f) if f == 1.5
    ));
    // NaN propagates.
    match num_binop(NumOp::Add, Value::Float(f64::NAN), Value::Int(1)).unwrap() {
        Value::Float(f) => assert!(f.is_nan()),
        other => panic!("expected NaN, got {other:?}"),
    }
    // A non-numeric string converts to NaN (node: `"a" * 1` is NaN); an
    // ordinary object's ToPrimitive is an observable guest call, so the
    // heap-free helper fails closed with a TypeError.
    match num_binop(NumOp::Add, s("a"), Value::Int(1)).unwrap() {
        Value::Float(f) => assert!(f.is_nan()),
        other => panic!("expected NaN, got {other:?}"),
    }
    assert!(num_binop(NumOp::Mul, Value::Object(ObjectRef(0)), Value::Int(1)).is_err());
}

#[test]
fn add_string_concat_vs_numeric() {
    // Either side a string → concatenation via render.
    assert!(matches!(add(s("foo"), s("bar")).unwrap(), Value::String(v) if v == "foobar"));
    assert!(matches!(add(s("n="), Value::Int(42)).unwrap(), Value::String(v) if v == "n=42"));
    assert!(matches!(add(Value::Int(42), s("!")).unwrap(), Value::String(v) if v == "42!"));
    assert!(matches!(add(s(""), Value::Int(0)).unwrap(), Value::String(v) if v == "0"));
    assert!(matches!(add(s("0"), s("")).unwrap(), Value::String(v) if v == "0"));
    assert!(matches!(add(Value::Bool(true), s("")).unwrap(), Value::String(v) if v == "true"));
    // Otherwise numeric add.
    assert!(matches!(add(Value::Int(1), Value::Int(2)).unwrap(), Value::Int(3)));
    assert!(matches!(add(Value::Int(1), Value::Float(0.5)).unwrap(), Value::Float(f) if f == 1.5));
    // null → 0, undefined → NaN in numeric context.
    assert!(matches!(add(Value::Null, Value::Int(1)).unwrap(), Value::Float(f) if f == 1.0));
    match add(Value::Undefined, Value::Int(1)).unwrap() {
        Value::Float(f) => assert!(f.is_nan()),
        other => panic!("expected NaN, got {other:?}"),
    }
}

#[test]
fn neg_edges() {
    assert!(matches!(neg(Value::Int(5)).unwrap(), Value::Int(-5)));
    // JS -0 is a negative zero.
    assert!(matches!(neg(Value::Int(0)).unwrap(), Value::Float(f) if f == 0.0 && f.is_sign_negative()));
    // -i32::MIN overflows i32 → widens to Float.
    assert!(matches!(neg(Value::Int(i32::MIN)).unwrap(), Value::Float(f) if f == 2147483648.0));
    assert!(matches!(neg(Value::Float(2.5)).unwrap(), Value::Float(f) if f == -2.5));
    assert!(matches!(neg(Value::Float(-0.0)).unwrap(), Value::Float(f) if f == 0.0 && f.is_sign_positive()));
    // ToNumber: a non-numeric string is NaN, null is -0; a Symbol throws.
    assert!(matches!(neg(s("x")).unwrap(), Value::Float(f) if f.is_nan()));
    assert!(matches!(neg(Value::Null).unwrap(), Value::Float(f) if f == 0.0 && f.is_sign_negative()));
    assert!(neg(Value::Symbol(1)).is_err());
}

// ---------------------------------------------------------------------------
// compare (relational + equality operators)
// ---------------------------------------------------------------------------

#[test]
fn compare_relational_numeric_and_string() {
    assert!(compare(CmpOp::Lt, &Value::Int(1), &Value::Int(2)).unwrap());
    assert!(!compare(CmpOp::Lt, &Value::Int(2), &Value::Int(1)).unwrap());
    assert!(compare(CmpOp::Le, &Value::Int(2), &Value::Int(2)).unwrap());
    assert!(compare(CmpOp::Gt, &Value::Float(1.5), &Value::Int(1)).unwrap()); // mixed numeric
    assert!(compare(CmpOp::Ge, &Value::Int(1), &Value::Float(1.0)).unwrap());
    assert!(!compare(CmpOp::Gt, &Value::Float(f64::NAN), &Value::Int(1)).unwrap()); // NaN comparisons false
    // Both strings → lexicographic (code-unit) comparison.
    assert!(compare(CmpOp::Lt, &s("apple"), &s("banana")).unwrap());
    assert!(compare(CmpOp::Gt, &s("b"), &s("a")).unwrap());
    assert!(compare(CmpOp::Le, &s("a"), &s("a")).unwrap());
    assert!(!compare(CmpOp::Lt, &s("abc"), &s("ab")).unwrap());
    // String vs number: the string converts to a number (node: "10" < 2 is
    // false, "1" < 2 is true).
    assert_eq!(compare(CmpOp::Lt, &s("10"), &Value::Int(2)).unwrap(), false);
    assert_eq!(compare(CmpOp::Lt, &s("1"), &Value::Int(2)).unwrap(), true);
}

#[test]
fn compare_equality_ops() {
    assert!(compare(CmpOp::Eq, &Value::Int(1), &Value::Float(1.0)).unwrap());
    assert!(!compare(CmpOp::Ne, &Value::Int(1), &Value::Float(1.0)).unwrap());
    assert!(compare(CmpOp::StrictEq, &Value::Int(1), &Value::Float(1.0)).unwrap());
    assert!(compare(CmpOp::StrictNe, &s("1"), &Value::Int(1)).unwrap());
    assert!(compare(CmpOp::Eq, &Value::Null, &Value::Undefined).unwrap());
    assert!(compare(CmpOp::StrictEq, &Value::Object(ObjectRef(7)), &Value::Object(ObjectRef(7))).unwrap());
    assert!(compare(CmpOp::Ne, &Value::Object(ObjectRef(7)), &Value::Object(ObjectRef(8))).unwrap());
}

// ---------------------------------------------------------------------------
// prop_key (ToPropertyKey)
// ---------------------------------------------------------------------------

#[test]
fn prop_key_conversion_matrix() {
    assert_eq!(prop_key(&s("x")).unwrap(), PropKey::Name("x".into()));
    assert_eq!(prop_key(&Value::Symbol(7)).unwrap(), PropKey::Name("@@symbol:7".into()));
    assert_eq!(prop_key(&Value::Int(3)).unwrap(), PropKey::Index(3));
    assert_eq!(prop_key(&Value::Int(-1)).unwrap(), PropKey::Index(-1));
    // Integral floats within 2^53-1 are canonical numeric indices.
    assert_eq!(prop_key(&Value::Float(3.0)).unwrap(), PropKey::Index(3));
    assert_eq!(prop_key(&Value::Float(-2.0)).unwrap(), PropKey::Index(-2));
    assert_eq!(prop_key(&Value::Float(9007199254740991.0)).unwrap(), PropKey::Index(9007199254740991));
    // NaN and non-integral / out-of-range floats become string keys.
    assert_eq!(prop_key(&Value::Float(f64::NAN)).unwrap(), PropKey::Name("NaN".into()));
    assert_eq!(prop_key(&Value::Float(1.5)).unwrap(), PropKey::Name("1.5".into()));
    assert_eq!(prop_key(&Value::Float(9007199254740992.0)).unwrap(), PropKey::Name("9007199254740992".into()));
    // Other primitives render to their string form.
    assert_eq!(prop_key(&Value::Bool(true)).unwrap(), PropKey::Name("true".into()));
    assert_eq!(prop_key(&Value::Null).unwrap(), PropKey::Name("null".into()));
    assert_eq!(prop_key(&Value::Undefined).unwrap(), PropKey::Name("undefined".into()));
    assert_eq!(prop_key(&Value::Object(ObjectRef(0))).unwrap(), PropKey::Name("[object Object]".into()));
    assert_eq!(
        prop_key(&Value::Closure { func: 0, env: 0 }).unwrap(),
        PropKey::Name("function () { [native code] }".into())
    );
}

// ---------------------------------------------------------------------------
// Heap guards, flags, prototype links
// ---------------------------------------------------------------------------

fn heap_with_shapes() -> (Heap, ObjectRef, ObjectRef, ObjectRef) {
    let mut heap = Heap::new();
    let plain = heap.create_shape("Obj".into(), vec![], vec![], 0, ElemKind::PackedObject);
    let arr = heap.create_shape("Arr".into(), vec![], vec![], FLAG_ARRAY, ElemKind::PackedObject);
    let clo = heap.create_shape(
        "Clo".into(),
        vec!["fid".into(), "env".into()],
        vec![Type::JxValue, Type::JxValue],
        FLAG_CLOSURE,
        ElemKind::PackedObject,
    );
    let o_plain = heap.allocate(plain, 0);
    let o_arr = heap.allocate(arr, 2);
    let o_clo = heap.allocate(clo, 2);
    (heap, o_plain, o_arr, o_clo)
}

#[test]
fn heap_guarded_access_and_flags() {
    let (mut heap, o_plain, o_arr, o_clo) = heap_with_shapes();
    // Flags live on the shape (allocate zeroes the object's own flags).
    assert_eq!(obj_flags(&heap, o_plain).unwrap(), 0);
    assert_eq!(obj_flags(&heap, o_arr).unwrap(), FLAG_ARRAY);
    assert_eq!(obj_flags(&heap, o_clo).unwrap(), FLAG_CLOSURE);
    assert!(!is_array(&heap, o_plain));
    assert!(is_array(&heap, o_arr));
    assert!(!is_array(&heap, o_clo));
    assert!(!is_closure(&heap, o_plain));
    assert!(!is_closure(&heap, o_arr));
    assert!(is_closure(&heap, o_clo));
    // Guarded reads: out-of-range refs are Err, never a panic.
    let oob = ObjectRef(999);
    assert!(heap_get(&heap, oob).is_err());
    assert!(obj_flags(&heap, oob).is_err());
    assert!(!is_array(&heap, oob)); // flag probes degrade to false
    assert!(!is_closure(&heap, oob));
    // Guarded mutable access + in-range reads.
    assert_eq!(heap_get(&heap, o_arr).unwrap().fields.len(), 2);
    heap_get_mut(&mut heap, o_plain).unwrap().aux = 42;
    assert_eq!(heap_get(&heap, o_plain).unwrap().aux, 42);
    assert!(heap_get_mut(&mut heap, oob).is_err());
}

#[test]
fn proto_link_roundtrip() {
    let mut obj = HeapObject { shape_id: 1, flags: 0, aux: 0, fields: vec![], identity: Default::default() };
    assert_eq!(proto_of(&obj), None); // aux == 0 → null proto
    // Index 0 must be representable (aux stores index + 1).
    set_proto_link(&mut obj, Some(ObjectRef(0)));
    assert_eq!(obj.aux, 1);
    assert_eq!(proto_of(&obj), Some(ObjectRef(0)));
    set_proto_link(&mut obj, Some(ObjectRef(5)));
    assert_eq!(obj.aux, 6);
    assert_eq!(proto_of(&obj), Some(ObjectRef(5)));
    set_proto_link(&mut obj, None);
    assert_eq!(obj.aux, 0);
    assert_eq!(proto_of(&obj), None);

    // Integrated with the heap: set_proto_link through heap_get_mut.
    let (mut heap, a, _b, _c) = heap_with_shapes();
    let child = heap.allocate(heap_get(&heap, a).unwrap().shape_id, 0);
    set_proto_link(heap_get_mut(&mut heap, child).unwrap(), Some(a));
    assert_eq!(proto_of(heap_get(&heap, child).unwrap()), Some(a));
}

// ---------------------------------------------------------------------------
// Type/elem-kind constants
// ---------------------------------------------------------------------------

#[test]
fn type_and_elemkind_constants() {
    assert_eq!(FLAG_ARRAY, 0x10);
    assert_eq!(FLAG_CLOSURE, 0x20);
    assert_eq!(dynamic_field_type(), Type::JxValue);
    assert_eq!(object_elem_kind(), ElemKind::PackedObject);
}

// ---------------------------------------------------------------------------
// Iterator protocol helpers: needs_iterator_close + vm_iterator_close
// ---------------------------------------------------------------------------

#[test]
fn needs_iterator_close_matrix() {
    // No instruction at pc → no close.
    assert!(!needs_iterator_close(None));
    // Ret and every may_throw op abruptly complete a for-of body → close.
    assert!(needs_iterator_close(Some(&Instr::Ret { val: 0 })));
    assert!(needs_iterator_close(Some(&Instr::Throw { val: 0 })));
    assert!(needs_iterator_close(Some(&Instr::Call { dst: 0, callee: 1, args: vec![] })));
    assert!(needs_iterator_close(Some(&Instr::GetProp { dst: 0, obj: 1, key: 2 })));
    assert!(needs_iterator_close(Some(&Instr::Add { dst: 0, a: 1, b: 2 })));
    // Plain moves/primitives/jumps never throw → no close.
    assert!(!needs_iterator_close(Some(&Instr::Undef { dst: 0 })));
    assert!(!needs_iterator_close(Some(&Instr::Bool { dst: 0, val: true })));
    assert!(!needs_iterator_close(Some(&Instr::Jmp { target: 3 })));
}

#[test]
fn vm_iterator_close_callable_and_plain_paths() {
    // Drive the real VM: a plain object with no `return` method closes as a
    // no-op; a callable `return` runs exactly once on break; and on an
    // exception the original throw propagates after `return` has run.
    let r = jx_ir::vm::run_source(
        "var it = { [Symbol.iterator]() { return { next() { return { value: 1, done: false }; } }; } };          var log = 0; for (const x of it) { log = 1; break; } return log;",
    )
    .expect("plain iterator closes as a no-op");
    assert_eq!(r, Value::Int(1));

    let r = jx_ir::vm::run_source(
        "var closed = 0;          var iter = { next() { return { value: 1, done: false }; }, return() { closed++; return { done: true }; } };          var it = { [Symbol.iterator]() { return iter; } };          for (const x of it) { break; } return closed;",
    )
    .expect("callable return is invoked on break");
    assert_eq!(r, Value::Int(1));

    let r = jx_ir::vm::run_source(
        "var closed = 0;          var iter = { next() { return { value: 1, done: false }; }, return() { closed++; return { done: true }; } };          var it = { [Symbol.iterator]() { return iter; } };          try { for (const x of it) { throw 7; } } catch (e) { return e + (closed ? 10 : 0); }",
    )
    .expect("throw body closes and propagates the original value");
    assert_eq!(r, Value::Int(17));
}
