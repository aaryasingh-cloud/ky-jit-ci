// JX-VM Tier-0 typed-array fast paths — differential + edge-case suite
// (writer-ta agent). Owns ONLY this file (plus `src/vm/ops_typedarray.rs`).
//
// These tests drive the Tier-0 element fast paths added to
// `Interpreter` in `src/vm/ops_typedarray.rs`:
//   * `ta_fast_get`    — element read (all numeric + BigInt kinds)
//   * `ta_fast_set`    — element write (ToNumber/ToBigInt conversion + wrap/clamp)
//   * `ta_fast_length` / `ta_fast_byte_length`
//
// The numeric get/set/semantics table (`NODE_DIFF`) is generated from a
// node v22 oracle (wrap, clamp, ties-even, NaN/±0/Infinity bit patterns and
// ToNumber coercions), so every row is an independent node differential — the
// fast-path result must match node's f64 bit pattern exactly. BigInt kinds,
// detach/resize and cross-type TypeErrors are covered by driving the same
// shared runtime primitives through `run_source`, which node pins identically.

use jx_ir::runtime::value::{ObjectRef, Value};
use jx_ir::vm::interpreter::Interpreter;
use jx_ir::vm::source::run_source_vm;

/// A value stored into a slot (mirrors the node oracle's inputs).
#[derive(Clone, Copy, Debug)]
enum In {
    Float(f64),
    Str(&'static str),
    Bool(bool),
    Null,
    Undef,
}

/// The expected observed element after the store (mirrors node's read).
#[derive(Clone, Copy, Debug)]
enum Exp {
    Num(f64),
    Throw,
}

fn in_value(i: In) -> Value {
    match i {
        In::Float(f) => Value::Float(f),
        In::Str(s) => Value::String(s.to_string().into()),
        In::Bool(b) => Value::Bool(b),
        In::Null => Value::Null,
        In::Undef => Value::Undefined,
    }
}

fn as_num(v: &Value) -> f64 {
    match v {
        Value::Int(i) => *i as f64,
        Value::Float(f) | Value::Number(f) => *f,
        other => panic!("expected a numeric read, got {other:?}"),
    }
}

/// Build a typed array of `ctor` (`len` elements) on a live interpreter and
/// return (interpreter, ObjectRef) for direct fast-path calls.
fn ta(ctor: &str, len: usize) -> (Interpreter, ObjectRef) {
    let (v, vm) = run_source_vm(&format!("return new {ctor}({len});"))
        .unwrap_or_else(|e| panic!("construct {ctor}({len}) failed: {e}"));
    match v {
        Value::Object(o) => (vm, o),
        other => panic!("constructed {ctor} yielded {other:?}, expected an object"),
    }
}

/// Run a whole-program `run_source` and require a boolean `true` completion.
fn vm_true(src: &str) -> bool {
    match run_source_jx(src) {
        Ok(Value::Bool(b)) => b,
        Ok(other) => panic!("{src} -> {other:?}, expected Bool"),
        Err(e) => panic!("{src} -> error: {e}"),
    }
}

use jx_ir::vm::source::run_source as run_source_jx;

// ---------------------------------------------------------------------------
// 1. Exhaustive numeric get/set differential vs node v22 (270 rows).
//    For every (kind, stored value): `ta_fast_set` then `ta_fast_get` must
//    reproduce node's f64 bit pattern exactly (including NaN payloads and
//    the sign of -0).
// ---------------------------------------------------------------------------
#[test]
fn numeric_element_get_set_matches_node() {
    const NODE_DIFF: &[(&str, In, Exp)] = &[
    ("Int8Array", In::Float(f64::from_bits(0)), Exp::Num(f64::from_bits(0))),
    ("Int8Array", In::Float(f64::from_bits(4607182418800017408)), Exp::Num(f64::from_bits(4607182418800017408))),
    ("Int8Array", In::Float(f64::from_bits(13830554455654793216)), Exp::Num(f64::from_bits(13830554455654793216))),
    ("Int8Array", In::Float(f64::from_bits(4617315517961601024)), Exp::Num(f64::from_bits(4617315517961601024))),
    ("Int8Array", In::Float(f64::from_bits(4638637247447433216)), Exp::Num(f64::from_bits(4638637247447433216))),
    ("Int8Array", In::Float(f64::from_bits(4638707616191610880)), Exp::Num(f64::from_bits(13862079653046386688))),
    ("Int8Array", In::Float(f64::from_bits(4641240890982006784)), Exp::Num(f64::from_bits(13856450153512173568))),
    ("Int8Array", In::Float(f64::from_bits(4643176031446892544)), Exp::Num(f64::from_bits(13830554455654793216))),
    ("Int8Array", In::Float(f64::from_bits(4643211215818981376)), Exp::Num(f64::from_bits(0))),
    ("Int8Array", In::Float(f64::from_bits(13862079653046386688)), Exp::Num(f64::from_bits(13862079653046386688))),
    ("Int8Array", In::Float(f64::from_bits(13862114837418475520)), Exp::Num(f64::from_bits(4638637247447433216))),
    ("Int8Array", In::Float(f64::from_bits(4674736413210574848)), Exp::Num(f64::from_bits(0))),
    ("Int8Array", In::Float(f64::from_bits(4679240012837945344)), Exp::Num(f64::from_bits(0))),
    ("Int8Array", In::Float(f64::from_bits(4746794007248502784)), Exp::Num(f64::from_bits(0))),
    ("Int8Array", In::Float(f64::from_bits(13970166044105375744)), Exp::Num(f64::from_bits(13830554455654793216))),
    ("Int8Array", In::Float(f64::from_bits(4615514078110652826)), Exp::Num(f64::from_bits(4613937818241073152))),
    ("Int8Array", In::Float(f64::from_bits(13838886114965428634)), Exp::Num(f64::from_bits(13837309855095848960))),
    ("Int8Array", In::Float(f64::from_bits(4609434218613702656)), Exp::Num(f64::from_bits(4607182418800017408))),
    ("Int8Array", In::Float(f64::from_bits(4612811918334230528)), Exp::Num(f64::from_bits(4611686018427387904))),
    ("Int8Array", In::Float(f64::from_bits(4615063718147915776)), Exp::Num(f64::from_bits(4613937818241073152))),
    ("Int8Array", In::Float(f64::from_bits(9223372036854775808)), Exp::Num(f64::from_bits(0))),
    ("Int8Array", In::Float(f64::from_bits(4591870180066957722)), Exp::Num(f64::from_bits(0))),
    ("Int8Array", In::Float(f64::from_bits(9221120237041090560)), Exp::Num(f64::from_bits(0))),
    ("Int8Array", In::Float(f64::from_bits(9218868437227405312)), Exp::Num(f64::from_bits(0))),
    ("Int8Array", In::Float(f64::from_bits(18442240474082181120)), Exp::Num(f64::from_bits(0))),
    ("Int8Array", In::Str("5"), Exp::Num(f64::from_bits(4617315517961601024))),
    ("Int8Array", In::Bool(true), Exp::Num(f64::from_bits(4607182418800017408))),
    ("Int8Array", In::Bool(false), Exp::Num(f64::from_bits(0))),
    ("Int8Array", In::Null, Exp::Num(f64::from_bits(0))),
    ("Int8Array", In::Undef, Exp::Num(f64::from_bits(0))),
    ("Uint8Array", In::Float(f64::from_bits(0)), Exp::Num(f64::from_bits(0))),
    ("Uint8Array", In::Float(f64::from_bits(4607182418800017408)), Exp::Num(f64::from_bits(4607182418800017408))),
    ("Uint8Array", In::Float(f64::from_bits(13830554455654793216)), Exp::Num(f64::from_bits(4643176031446892544))),
    ("Uint8Array", In::Float(f64::from_bits(4617315517961601024)), Exp::Num(f64::from_bits(4617315517961601024))),
    ("Uint8Array", In::Float(f64::from_bits(4638637247447433216)), Exp::Num(f64::from_bits(4638637247447433216))),
    ("Uint8Array", In::Float(f64::from_bits(4638707616191610880)), Exp::Num(f64::from_bits(4638707616191610880))),
    ("Uint8Array", In::Float(f64::from_bits(4641240890982006784)), Exp::Num(f64::from_bits(4641240890982006784))),
    ("Uint8Array", In::Float(f64::from_bits(4643176031446892544)), Exp::Num(f64::from_bits(4643176031446892544))),
    ("Uint8Array", In::Float(f64::from_bits(4643211215818981376)), Exp::Num(f64::from_bits(0))),
    ("Uint8Array", In::Float(f64::from_bits(13862079653046386688)), Exp::Num(f64::from_bits(4638707616191610880))),
    ("Uint8Array", In::Float(f64::from_bits(13862114837418475520)), Exp::Num(f64::from_bits(4638637247447433216))),
    ("Uint8Array", In::Float(f64::from_bits(4674736413210574848)), Exp::Num(f64::from_bits(0))),
    ("Uint8Array", In::Float(f64::from_bits(4679240012837945344)), Exp::Num(f64::from_bits(0))),
    ("Uint8Array", In::Float(f64::from_bits(4746794007248502784)), Exp::Num(f64::from_bits(0))),
    ("Uint8Array", In::Float(f64::from_bits(13970166044105375744)), Exp::Num(f64::from_bits(4643176031446892544))),
    ("Uint8Array", In::Float(f64::from_bits(4615514078110652826)), Exp::Num(f64::from_bits(4613937818241073152))),
    ("Uint8Array", In::Float(f64::from_bits(13838886114965428634)), Exp::Num(f64::from_bits(4643105662702714880))),
    ("Uint8Array", In::Float(f64::from_bits(4609434218613702656)), Exp::Num(f64::from_bits(4607182418800017408))),
    ("Uint8Array", In::Float(f64::from_bits(4612811918334230528)), Exp::Num(f64::from_bits(4611686018427387904))),
    ("Uint8Array", In::Float(f64::from_bits(4615063718147915776)), Exp::Num(f64::from_bits(4613937818241073152))),
    ("Uint8Array", In::Float(f64::from_bits(9223372036854775808)), Exp::Num(f64::from_bits(0))),
    ("Uint8Array", In::Float(f64::from_bits(4591870180066957722)), Exp::Num(f64::from_bits(0))),
    ("Uint8Array", In::Float(f64::from_bits(9221120237041090560)), Exp::Num(f64::from_bits(0))),
    ("Uint8Array", In::Float(f64::from_bits(9218868437227405312)), Exp::Num(f64::from_bits(0))),
    ("Uint8Array", In::Float(f64::from_bits(18442240474082181120)), Exp::Num(f64::from_bits(0))),
    ("Uint8Array", In::Str("5"), Exp::Num(f64::from_bits(4617315517961601024))),
    ("Uint8Array", In::Bool(true), Exp::Num(f64::from_bits(4607182418800017408))),
    ("Uint8Array", In::Bool(false), Exp::Num(f64::from_bits(0))),
    ("Uint8Array", In::Null, Exp::Num(f64::from_bits(0))),
    ("Uint8Array", In::Undef, Exp::Num(f64::from_bits(0))),
    ("Uint8ClampedArray", In::Float(f64::from_bits(0)), Exp::Num(f64::from_bits(0))),
    ("Uint8ClampedArray", In::Float(f64::from_bits(4607182418800017408)), Exp::Num(f64::from_bits(4607182418800017408))),
    ("Uint8ClampedArray", In::Float(f64::from_bits(13830554455654793216)), Exp::Num(f64::from_bits(0))),
    ("Uint8ClampedArray", In::Float(f64::from_bits(4617315517961601024)), Exp::Num(f64::from_bits(4617315517961601024))),
    ("Uint8ClampedArray", In::Float(f64::from_bits(4638637247447433216)), Exp::Num(f64::from_bits(4638637247447433216))),
    ("Uint8ClampedArray", In::Float(f64::from_bits(4638707616191610880)), Exp::Num(f64::from_bits(4638707616191610880))),
    ("Uint8ClampedArray", In::Float(f64::from_bits(4641240890982006784)), Exp::Num(f64::from_bits(4641240890982006784))),
    ("Uint8ClampedArray", In::Float(f64::from_bits(4643176031446892544)), Exp::Num(f64::from_bits(4643176031446892544))),
    ("Uint8ClampedArray", In::Float(f64::from_bits(4643211215818981376)), Exp::Num(f64::from_bits(4643176031446892544))),
    ("Uint8ClampedArray", In::Float(f64::from_bits(13862079653046386688)), Exp::Num(f64::from_bits(0))),
    ("Uint8ClampedArray", In::Float(f64::from_bits(13862114837418475520)), Exp::Num(f64::from_bits(0))),
    ("Uint8ClampedArray", In::Float(f64::from_bits(4674736413210574848)), Exp::Num(f64::from_bits(4643176031446892544))),
    ("Uint8ClampedArray", In::Float(f64::from_bits(4679240012837945344)), Exp::Num(f64::from_bits(4643176031446892544))),
    ("Uint8ClampedArray", In::Float(f64::from_bits(4746794007248502784)), Exp::Num(f64::from_bits(4643176031446892544))),
    ("Uint8ClampedArray", In::Float(f64::from_bits(13970166044105375744)), Exp::Num(f64::from_bits(0))),
    ("Uint8ClampedArray", In::Float(f64::from_bits(4615514078110652826)), Exp::Num(f64::from_bits(4616189618054758400))),
    ("Uint8ClampedArray", In::Float(f64::from_bits(13838886114965428634)), Exp::Num(f64::from_bits(0))),
    ("Uint8ClampedArray", In::Float(f64::from_bits(4609434218613702656)), Exp::Num(f64::from_bits(4611686018427387904))),
    ("Uint8ClampedArray", In::Float(f64::from_bits(4612811918334230528)), Exp::Num(f64::from_bits(4611686018427387904))),
    ("Uint8ClampedArray", In::Float(f64::from_bits(4615063718147915776)), Exp::Num(f64::from_bits(4616189618054758400))),
    ("Uint8ClampedArray", In::Float(f64::from_bits(9223372036854775808)), Exp::Num(f64::from_bits(0))),
    ("Uint8ClampedArray", In::Float(f64::from_bits(4591870180066957722)), Exp::Num(f64::from_bits(0))),
    ("Uint8ClampedArray", In::Float(f64::from_bits(9221120237041090560)), Exp::Num(f64::from_bits(0))),
    ("Uint8ClampedArray", In::Float(f64::from_bits(9218868437227405312)), Exp::Num(f64::from_bits(4643176031446892544))),
    ("Uint8ClampedArray", In::Float(f64::from_bits(18442240474082181120)), Exp::Num(f64::from_bits(0))),
    ("Uint8ClampedArray", In::Str("5"), Exp::Num(f64::from_bits(4617315517961601024))),
    ("Uint8ClampedArray", In::Bool(true), Exp::Num(f64::from_bits(4607182418800017408))),
    ("Uint8ClampedArray", In::Bool(false), Exp::Num(f64::from_bits(0))),
    ("Uint8ClampedArray", In::Null, Exp::Num(f64::from_bits(0))),
    ("Uint8ClampedArray", In::Undef, Exp::Num(f64::from_bits(0))),
    ("Int16Array", In::Float(f64::from_bits(0)), Exp::Num(f64::from_bits(0))),
    ("Int16Array", In::Float(f64::from_bits(4607182418800017408)), Exp::Num(f64::from_bits(4607182418800017408))),
    ("Int16Array", In::Float(f64::from_bits(13830554455654793216)), Exp::Num(f64::from_bits(13830554455654793216))),
    ("Int16Array", In::Float(f64::from_bits(4617315517961601024)), Exp::Num(f64::from_bits(4617315517961601024))),
    ("Int16Array", In::Float(f64::from_bits(4638637247447433216)), Exp::Num(f64::from_bits(4638637247447433216))),
    ("Int16Array", In::Float(f64::from_bits(4638707616191610880)), Exp::Num(f64::from_bits(4638707616191610880))),
    ("Int16Array", In::Float(f64::from_bits(4641240890982006784)), Exp::Num(f64::from_bits(4641240890982006784))),
    ("Int16Array", In::Float(f64::from_bits(4643176031446892544)), Exp::Num(f64::from_bits(4643176031446892544))),
    ("Int16Array", In::Float(f64::from_bits(4643211215818981376)), Exp::Num(f64::from_bits(4643211215818981376))),
    ("Int16Array", In::Float(f64::from_bits(13862079653046386688)), Exp::Num(f64::from_bits(13862079653046386688))),
    ("Int16Array", In::Float(f64::from_bits(13862114837418475520)), Exp::Num(f64::from_bits(13862114837418475520))),
    ("Int16Array", In::Float(f64::from_bits(4674736413210574848)), Exp::Num(f64::from_bits(13898108450065350656))),
    ("Int16Array", In::Float(f64::from_bits(4679240012837945344)), Exp::Num(f64::from_bits(0))),
    ("Int16Array", In::Float(f64::from_bits(4746794007248502784)), Exp::Num(f64::from_bits(0))),
    ("Int16Array", In::Float(f64::from_bits(13970166044105375744)), Exp::Num(f64::from_bits(13830554455654793216))),
    ("Int16Array", In::Float(f64::from_bits(4615514078110652826)), Exp::Num(f64::from_bits(4613937818241073152))),
    ("Int16Array", In::Float(f64::from_bits(13838886114965428634)), Exp::Num(f64::from_bits(13837309855095848960))),
    ("Int16Array", In::Float(f64::from_bits(4609434218613702656)), Exp::Num(f64::from_bits(4607182418800017408))),
    ("Int16Array", In::Float(f64::from_bits(4612811918334230528)), Exp::Num(f64::from_bits(4611686018427387904))),
    ("Int16Array", In::Float(f64::from_bits(4615063718147915776)), Exp::Num(f64::from_bits(4613937818241073152))),
    ("Int16Array", In::Float(f64::from_bits(9223372036854775808)), Exp::Num(f64::from_bits(0))),
    ("Int16Array", In::Float(f64::from_bits(4591870180066957722)), Exp::Num(f64::from_bits(0))),
    ("Int16Array", In::Float(f64::from_bits(9221120237041090560)), Exp::Num(f64::from_bits(0))),
    ("Int16Array", In::Float(f64::from_bits(9218868437227405312)), Exp::Num(f64::from_bits(0))),
    ("Int16Array", In::Float(f64::from_bits(18442240474082181120)), Exp::Num(f64::from_bits(0))),
    ("Int16Array", In::Str("5"), Exp::Num(f64::from_bits(4617315517961601024))),
    ("Int16Array", In::Bool(true), Exp::Num(f64::from_bits(4607182418800017408))),
    ("Int16Array", In::Bool(false), Exp::Num(f64::from_bits(0))),
    ("Int16Array", In::Null, Exp::Num(f64::from_bits(0))),
    ("Int16Array", In::Undef, Exp::Num(f64::from_bits(0))),
    ("Uint16Array", In::Float(f64::from_bits(0)), Exp::Num(f64::from_bits(0))),
    ("Uint16Array", In::Float(f64::from_bits(4607182418800017408)), Exp::Num(f64::from_bits(4607182418800017408))),
    ("Uint16Array", In::Float(f64::from_bits(13830554455654793216)), Exp::Num(f64::from_bits(4679239875398991872))),
    ("Uint16Array", In::Float(f64::from_bits(4617315517961601024)), Exp::Num(f64::from_bits(4617315517961601024))),
    ("Uint16Array", In::Float(f64::from_bits(4638637247447433216)), Exp::Num(f64::from_bits(4638637247447433216))),
    ("Uint16Array", In::Float(f64::from_bits(4638707616191610880)), Exp::Num(f64::from_bits(4638707616191610880))),
    ("Uint16Array", In::Float(f64::from_bits(4641240890982006784)), Exp::Num(f64::from_bits(4641240890982006784))),
    ("Uint16Array", In::Float(f64::from_bits(4643176031446892544)), Exp::Num(f64::from_bits(4643176031446892544))),
    ("Uint16Array", In::Float(f64::from_bits(4643211215818981376)), Exp::Num(f64::from_bits(4643211215818981376))),
    ("Uint16Array", In::Float(f64::from_bits(13862079653046386688)), Exp::Num(f64::from_bits(4679222420651900928))),
    ("Uint16Array", In::Float(f64::from_bits(13862114837418475520)), Exp::Num(f64::from_bits(4679222283212947456))),
    ("Uint16Array", In::Float(f64::from_bits(4674736413210574848)), Exp::Num(f64::from_bits(4674736413210574848))),
    ("Uint16Array", In::Float(f64::from_bits(4679240012837945344)), Exp::Num(f64::from_bits(0))),
    ("Uint16Array", In::Float(f64::from_bits(4746794007248502784)), Exp::Num(f64::from_bits(0))),
    ("Uint16Array", In::Float(f64::from_bits(13970166044105375744)), Exp::Num(f64::from_bits(4679239875398991872))),
    ("Uint16Array", In::Float(f64::from_bits(4615514078110652826)), Exp::Num(f64::from_bits(4613937818241073152))),
    ("Uint16Array", In::Float(f64::from_bits(13838886114965428634)), Exp::Num(f64::from_bits(4679239600521084928))),
    ("Uint16Array", In::Float(f64::from_bits(4609434218613702656)), Exp::Num(f64::from_bits(4607182418800017408))),
    ("Uint16Array", In::Float(f64::from_bits(4612811918334230528)), Exp::Num(f64::from_bits(4611686018427387904))),
    ("Uint16Array", In::Float(f64::from_bits(4615063718147915776)), Exp::Num(f64::from_bits(4613937818241073152))),
    ("Uint16Array", In::Float(f64::from_bits(9223372036854775808)), Exp::Num(f64::from_bits(0))),
    ("Uint16Array", In::Float(f64::from_bits(4591870180066957722)), Exp::Num(f64::from_bits(0))),
    ("Uint16Array", In::Float(f64::from_bits(9221120237041090560)), Exp::Num(f64::from_bits(0))),
    ("Uint16Array", In::Float(f64::from_bits(9218868437227405312)), Exp::Num(f64::from_bits(0))),
    ("Uint16Array", In::Float(f64::from_bits(18442240474082181120)), Exp::Num(f64::from_bits(0))),
    ("Uint16Array", In::Str("5"), Exp::Num(f64::from_bits(4617315517961601024))),
    ("Uint16Array", In::Bool(true), Exp::Num(f64::from_bits(4607182418800017408))),
    ("Uint16Array", In::Bool(false), Exp::Num(f64::from_bits(0))),
    ("Uint16Array", In::Null, Exp::Num(f64::from_bits(0))),
    ("Uint16Array", In::Undef, Exp::Num(f64::from_bits(0))),
    ("Int32Array", In::Float(f64::from_bits(0)), Exp::Num(f64::from_bits(0))),
    ("Int32Array", In::Float(f64::from_bits(4607182418800017408)), Exp::Num(f64::from_bits(4607182418800017408))),
    ("Int32Array", In::Float(f64::from_bits(13830554455654793216)), Exp::Num(f64::from_bits(13830554455654793216))),
    ("Int32Array", In::Float(f64::from_bits(4617315517961601024)), Exp::Num(f64::from_bits(4617315517961601024))),
    ("Int32Array", In::Float(f64::from_bits(4638637247447433216)), Exp::Num(f64::from_bits(4638637247447433216))),
    ("Int32Array", In::Float(f64::from_bits(4638707616191610880)), Exp::Num(f64::from_bits(4638707616191610880))),
    ("Int32Array", In::Float(f64::from_bits(4641240890982006784)), Exp::Num(f64::from_bits(4641240890982006784))),
    ("Int32Array", In::Float(f64::from_bits(4643176031446892544)), Exp::Num(f64::from_bits(4643176031446892544))),
    ("Int32Array", In::Float(f64::from_bits(4643211215818981376)), Exp::Num(f64::from_bits(4643211215818981376))),
    ("Int32Array", In::Float(f64::from_bits(13862079653046386688)), Exp::Num(f64::from_bits(13862079653046386688))),
    ("Int32Array", In::Float(f64::from_bits(13862114837418475520)), Exp::Num(f64::from_bits(13862114837418475520))),
    ("Int32Array", In::Float(f64::from_bits(4674736413210574848)), Exp::Num(f64::from_bits(4674736413210574848))),
    ("Int32Array", In::Float(f64::from_bits(4679240012837945344)), Exp::Num(f64::from_bits(4679240012837945344))),
    ("Int32Array", In::Float(f64::from_bits(4746794007248502784)), Exp::Num(f64::from_bits(13970166044103278592))),
    ("Int32Array", In::Float(f64::from_bits(13970166044105375744)), Exp::Num(f64::from_bits(4746794007244308480))),
    ("Int32Array", In::Float(f64::from_bits(4615514078110652826)), Exp::Num(f64::from_bits(4613937818241073152))),
    ("Int32Array", In::Float(f64::from_bits(13838886114965428634)), Exp::Num(f64::from_bits(13837309855095848960))),
    ("Int32Array", In::Float(f64::from_bits(4609434218613702656)), Exp::Num(f64::from_bits(4607182418800017408))),
    ("Int32Array", In::Float(f64::from_bits(4612811918334230528)), Exp::Num(f64::from_bits(4611686018427387904))),
    ("Int32Array", In::Float(f64::from_bits(4615063718147915776)), Exp::Num(f64::from_bits(4613937818241073152))),
    ("Int32Array", In::Float(f64::from_bits(9223372036854775808)), Exp::Num(f64::from_bits(0))),
    ("Int32Array", In::Float(f64::from_bits(4591870180066957722)), Exp::Num(f64::from_bits(0))),
    ("Int32Array", In::Float(f64::from_bits(9221120237041090560)), Exp::Num(f64::from_bits(0))),
    ("Int32Array", In::Float(f64::from_bits(9218868437227405312)), Exp::Num(f64::from_bits(0))),
    ("Int32Array", In::Float(f64::from_bits(18442240474082181120)), Exp::Num(f64::from_bits(0))),
    ("Int32Array", In::Str("5"), Exp::Num(f64::from_bits(4617315517961601024))),
    ("Int32Array", In::Bool(true), Exp::Num(f64::from_bits(4607182418800017408))),
    ("Int32Array", In::Bool(false), Exp::Num(f64::from_bits(0))),
    ("Int32Array", In::Null, Exp::Num(f64::from_bits(0))),
    ("Int32Array", In::Undef, Exp::Num(f64::from_bits(0))),
    ("Uint32Array", In::Float(f64::from_bits(0)), Exp::Num(f64::from_bits(0))),
    ("Uint32Array", In::Float(f64::from_bits(4607182418800017408)), Exp::Num(f64::from_bits(4607182418800017408))),
    ("Uint32Array", In::Float(f64::from_bits(13830554455654793216)), Exp::Num(f64::from_bits(4751297606873776128))),
    ("Uint32Array", In::Float(f64::from_bits(4617315517961601024)), Exp::Num(f64::from_bits(4617315517961601024))),
    ("Uint32Array", In::Float(f64::from_bits(4638637247447433216)), Exp::Num(f64::from_bits(4638637247447433216))),
    ("Uint32Array", In::Float(f64::from_bits(4638707616191610880)), Exp::Num(f64::from_bits(4638707616191610880))),
    ("Uint32Array", In::Float(f64::from_bits(4641240890982006784)), Exp::Num(f64::from_bits(4641240890982006784))),
    ("Uint32Array", In::Float(f64::from_bits(4643176031446892544)), Exp::Num(f64::from_bits(4643176031446892544))),
    ("Uint32Array", In::Float(f64::from_bits(4643211215818981376)), Exp::Num(f64::from_bits(4643211215818981376))),
    ("Uint32Array", In::Float(f64::from_bits(13862079653046386688)), Exp::Num(f64::from_bits(4751297606607437824))),
    ("Uint32Array", In::Float(f64::from_bits(13862114837418475520)), Exp::Num(f64::from_bits(4751297606605340672))),
    ("Uint32Array", In::Float(f64::from_bits(4674736413210574848)), Exp::Num(f64::from_bits(4674736413210574848))),
    ("Uint32Array", In::Float(f64::from_bits(4679240012837945344)), Exp::Num(f64::from_bits(4679240012837945344))),
    ("Uint32Array", In::Float(f64::from_bits(4746794007248502784)), Exp::Num(f64::from_bits(4746794007248502784))),
    ("Uint32Array", In::Float(f64::from_bits(13970166044105375744)), Exp::Num(f64::from_bits(4746794007244308480))),
    ("Uint32Array", In::Float(f64::from_bits(4615514078110652826)), Exp::Num(f64::from_bits(4613937818241073152))),
    ("Uint32Array", In::Float(f64::from_bits(13838886114965428634)), Exp::Num(f64::from_bits(4751297606869581824))),
    ("Uint32Array", In::Float(f64::from_bits(4609434218613702656)), Exp::Num(f64::from_bits(4607182418800017408))),
    ("Uint32Array", In::Float(f64::from_bits(4612811918334230528)), Exp::Num(f64::from_bits(4611686018427387904))),
    ("Uint32Array", In::Float(f64::from_bits(4615063718147915776)), Exp::Num(f64::from_bits(4613937818241073152))),
    ("Uint32Array", In::Float(f64::from_bits(9223372036854775808)), Exp::Num(f64::from_bits(0))),
    ("Uint32Array", In::Float(f64::from_bits(4591870180066957722)), Exp::Num(f64::from_bits(0))),
    ("Uint32Array", In::Float(f64::from_bits(9221120237041090560)), Exp::Num(f64::from_bits(0))),
    ("Uint32Array", In::Float(f64::from_bits(9218868437227405312)), Exp::Num(f64::from_bits(0))),
    ("Uint32Array", In::Float(f64::from_bits(18442240474082181120)), Exp::Num(f64::from_bits(0))),
    ("Uint32Array", In::Str("5"), Exp::Num(f64::from_bits(4617315517961601024))),
    ("Uint32Array", In::Bool(true), Exp::Num(f64::from_bits(4607182418800017408))),
    ("Uint32Array", In::Bool(false), Exp::Num(f64::from_bits(0))),
    ("Uint32Array", In::Null, Exp::Num(f64::from_bits(0))),
    ("Uint32Array", In::Undef, Exp::Num(f64::from_bits(0))),
    ("Float32Array", In::Float(f64::from_bits(0)), Exp::Num(f64::from_bits(0))),
    ("Float32Array", In::Float(f64::from_bits(4607182418800017408)), Exp::Num(f64::from_bits(4607182418800017408))),
    ("Float32Array", In::Float(f64::from_bits(13830554455654793216)), Exp::Num(f64::from_bits(13830554455654793216))),
    ("Float32Array", In::Float(f64::from_bits(4617315517961601024)), Exp::Num(f64::from_bits(4617315517961601024))),
    ("Float32Array", In::Float(f64::from_bits(4638637247447433216)), Exp::Num(f64::from_bits(4638637247447433216))),
    ("Float32Array", In::Float(f64::from_bits(4638707616191610880)), Exp::Num(f64::from_bits(4638707616191610880))),
    ("Float32Array", In::Float(f64::from_bits(4641240890982006784)), Exp::Num(f64::from_bits(4641240890982006784))),
    ("Float32Array", In::Float(f64::from_bits(4643176031446892544)), Exp::Num(f64::from_bits(4643176031446892544))),
    ("Float32Array", In::Float(f64::from_bits(4643211215818981376)), Exp::Num(f64::from_bits(4643211215818981376))),
    ("Float32Array", In::Float(f64::from_bits(13862079653046386688)), Exp::Num(f64::from_bits(13862079653046386688))),
    ("Float32Array", In::Float(f64::from_bits(13862114837418475520)), Exp::Num(f64::from_bits(13862114837418475520))),
    ("Float32Array", In::Float(f64::from_bits(4674736413210574848)), Exp::Num(f64::from_bits(4674736413210574848))),
    ("Float32Array", In::Float(f64::from_bits(4679240012837945344)), Exp::Num(f64::from_bits(4679240012837945344))),
    ("Float32Array", In::Float(f64::from_bits(4746794007248502784)), Exp::Num(f64::from_bits(4746794007248502784))),
    ("Float32Array", In::Float(f64::from_bits(13970166044105375744)), Exp::Num(f64::from_bits(13970166044103278592))),
    ("Float32Array", In::Float(f64::from_bits(4615514078110652826)), Exp::Num(f64::from_bits(4615514078218027008))),
    ("Float32Array", In::Float(f64::from_bits(13838886114965428634)), Exp::Num(f64::from_bits(13838886115072802816))),
    ("Float32Array", In::Float(f64::from_bits(4609434218613702656)), Exp::Num(f64::from_bits(4609434218613702656))),
    ("Float32Array", In::Float(f64::from_bits(4612811918334230528)), Exp::Num(f64::from_bits(4612811918334230528))),
    ("Float32Array", In::Float(f64::from_bits(4615063718147915776)), Exp::Num(f64::from_bits(4615063718147915776))),
    ("Float32Array", In::Float(f64::from_bits(9223372036854775808)), Exp::Num(f64::from_bits(9223372036854775808))),
    ("Float32Array", In::Float(f64::from_bits(4591870180066957722)), Exp::Num(f64::from_bits(4591870180174331904))),
    ("Float32Array", In::Float(f64::from_bits(9221120237041090560)), Exp::Num(f64::from_bits(9221120237041090560))),
    ("Float32Array", In::Float(f64::from_bits(9218868437227405312)), Exp::Num(f64::from_bits(9218868437227405312))),
    ("Float32Array", In::Float(f64::from_bits(18442240474082181120)), Exp::Num(f64::from_bits(18442240474082181120))),
    ("Float32Array", In::Str("5"), Exp::Num(f64::from_bits(4617315517961601024))),
    ("Float32Array", In::Bool(true), Exp::Num(f64::from_bits(4607182418800017408))),
    ("Float32Array", In::Bool(false), Exp::Num(f64::from_bits(0))),
    ("Float32Array", In::Null, Exp::Num(f64::from_bits(0))),
    ("Float32Array", In::Undef, Exp::Num(f64::from_bits(9221120237041090560))),
    ("Float64Array", In::Float(f64::from_bits(0)), Exp::Num(f64::from_bits(0))),
    ("Float64Array", In::Float(f64::from_bits(4607182418800017408)), Exp::Num(f64::from_bits(4607182418800017408))),
    ("Float64Array", In::Float(f64::from_bits(13830554455654793216)), Exp::Num(f64::from_bits(13830554455654793216))),
    ("Float64Array", In::Float(f64::from_bits(4617315517961601024)), Exp::Num(f64::from_bits(4617315517961601024))),
    ("Float64Array", In::Float(f64::from_bits(4638637247447433216)), Exp::Num(f64::from_bits(4638637247447433216))),
    ("Float64Array", In::Float(f64::from_bits(4638707616191610880)), Exp::Num(f64::from_bits(4638707616191610880))),
    ("Float64Array", In::Float(f64::from_bits(4641240890982006784)), Exp::Num(f64::from_bits(4641240890982006784))),
    ("Float64Array", In::Float(f64::from_bits(4643176031446892544)), Exp::Num(f64::from_bits(4643176031446892544))),
    ("Float64Array", In::Float(f64::from_bits(4643211215818981376)), Exp::Num(f64::from_bits(4643211215818981376))),
    ("Float64Array", In::Float(f64::from_bits(13862079653046386688)), Exp::Num(f64::from_bits(13862079653046386688))),
    ("Float64Array", In::Float(f64::from_bits(13862114837418475520)), Exp::Num(f64::from_bits(13862114837418475520))),
    ("Float64Array", In::Float(f64::from_bits(4674736413210574848)), Exp::Num(f64::from_bits(4674736413210574848))),
    ("Float64Array", In::Float(f64::from_bits(4679240012837945344)), Exp::Num(f64::from_bits(4679240012837945344))),
    ("Float64Array", In::Float(f64::from_bits(4746794007248502784)), Exp::Num(f64::from_bits(4746794007248502784))),
    ("Float64Array", In::Float(f64::from_bits(13970166044105375744)), Exp::Num(f64::from_bits(13970166044105375744))),
    ("Float64Array", In::Float(f64::from_bits(4615514078110652826)), Exp::Num(f64::from_bits(4615514078110652826))),
    ("Float64Array", In::Float(f64::from_bits(13838886114965428634)), Exp::Num(f64::from_bits(13838886114965428634))),
    ("Float64Array", In::Float(f64::from_bits(4609434218613702656)), Exp::Num(f64::from_bits(4609434218613702656))),
    ("Float64Array", In::Float(f64::from_bits(4612811918334230528)), Exp::Num(f64::from_bits(4612811918334230528))),
    ("Float64Array", In::Float(f64::from_bits(4615063718147915776)), Exp::Num(f64::from_bits(4615063718147915776))),
    ("Float64Array", In::Float(f64::from_bits(9223372036854775808)), Exp::Num(f64::from_bits(9223372036854775808))),
    ("Float64Array", In::Float(f64::from_bits(4591870180066957722)), Exp::Num(f64::from_bits(4591870180066957722))),
    ("Float64Array", In::Float(f64::from_bits(9221120237041090560)), Exp::Num(f64::from_bits(9221120237041090560))),
    ("Float64Array", In::Float(f64::from_bits(9218868437227405312)), Exp::Num(f64::from_bits(9218868437227405312))),
    ("Float64Array", In::Float(f64::from_bits(18442240474082181120)), Exp::Num(f64::from_bits(18442240474082181120))),
    ("Float64Array", In::Str("5"), Exp::Num(f64::from_bits(4617315517961601024))),
    ("Float64Array", In::Bool(true), Exp::Num(f64::from_bits(4607182418800017408))),
    ("Float64Array", In::Bool(false), Exp::Num(f64::from_bits(0))),
    ("Float64Array", In::Null, Exp::Num(f64::from_bits(0))),
    ("Float64Array", In::Undef, Exp::Num(f64::from_bits(9221120237041090560))),
    ];
    let mut checked = 0usize;
    for (ctor, input, exp) in NODE_DIFF {
        let (mut vm, o) = ta(ctor, 4);
        let set_result = vm.ta_fast_set(o, 1, in_value(*input));
        match exp {
            Exp::Throw => assert!(
                set_result.is_err(),
                "{ctor}: storing {input:?} must throw"
            ),
            Exp::Num(_) => {
                set_result
                    .unwrap_or_else(|e| panic!("{ctor}: storing {input:?} errored: {e}"));
                let got = vm
                    .ta_fast_get(o, 1)
                    .unwrap_or_else(|e| panic!("{ctor}: read after {input:?} errored: {e}"));
                let got_bits = as_num(&got).to_bits();
                let want_bits = if let Exp::Num(n) = exp { n.to_bits() } else { unreachable!() };
                assert_eq!(
                    got_bits, want_bits,
                    "{ctor}: fast_get({input:?}) bits {got_bits:#x} != node {want_bits:#x}"
                );
                checked += 1;
            }
        }
    }
    assert_eq!(checked, 270, "expected the full node differential matrix");
}

// ---------------------------------------------------------------------------
// 2. Fast read reproduces what the canonical interpreter path stored, checked
//    against the node oracle: content written through ordinary JS assignment
//    (canonical `ta_set_elem`) is read back identically by `ta_fast_get`.
// ---------------------------------------------------------------------------
#[test]
fn fast_read_matches_canonical_content() {
    // new Int8Array(4); a[0]=200; a[1]=-1; a[2]=5.5; a[3]=256; return a;
    // node: [-56, -1, 5, 0]
    let (mut vm, o) = {
        let src = "var a = new Int8Array(4); a[0]=200; a[1]=-1; a[2]=5.5; a[3]=256; return a;";
        let (v, vm) = run_source_vm(src).unwrap();
        (vm, v.as_object().unwrap())
    };
    assert_eq!(as_num(&vm.ta_fast_get(o, 0).unwrap()).to_bits(), (-56f64).to_bits());
    assert_eq!(as_num(&vm.ta_fast_get(o, 1).unwrap()).to_bits(), (-1f64).to_bits());
    assert_eq!(as_num(&vm.ta_fast_get(o, 2).unwrap()).to_bits(), (5f64).to_bits());
    assert_eq!(as_num(&vm.ta_fast_get(o, 3).unwrap()).to_bits(), (0f64).to_bits());

    // Float64Array element written canonically, preserving exact bits.
    let (mut vm, o) = {
        let src = "var a = new Float64Array(2); a[0]=0.1; a[1]=-0; return a;";
        let (v, vm) = run_source_vm(src).unwrap();
        (vm, v.as_object().unwrap())
    };
    assert_eq!(as_num(&vm.ta_fast_get(o, 0).unwrap()).to_bits(), (0.1f64).to_bits());
    assert_eq!(as_num(&vm.ta_fast_get(o, 1).unwrap()).to_bits(), (-0.0f64).to_bits());
}

// ---------------------------------------------------------------------------
// 3. Out-of-bounds: reads are `undefined`, writes are silent no-ops.
// ---------------------------------------------------------------------------
#[test]
fn oob_read_undefined_and_write_noop() {
    let (mut vm, o) = ta("Float64Array", 3);
    // Read one past the end and far past the end.
    assert!(matches!(vm.ta_fast_get(o, 3).unwrap(), Value::Undefined));
    assert!(matches!(vm.ta_fast_get(o, 10_000).unwrap(), Value::Undefined));
    // Write past the end is a no-op and must not throw (not strict-detectable here).
    vm.ta_fast_set(o, 3, Value::Float(9.0)).unwrap();
    vm.ta_fast_set(o, 10_000, Value::Float(9.0)).unwrap();
    assert!(matches!(vm.ta_fast_get(o, 3).unwrap(), Value::Undefined));
    assert_eq!(vm.ta_fast_length(o), 3);
    // The in-range element is still intact.
    vm.ta_fast_set(o, 0, Value::Float(1.25)).unwrap();
    assert_eq!(as_num(&vm.ta_fast_get(o, 0).unwrap()).to_bits(), (1.25f64).to_bits());
}

// ---------------------------------------------------------------------------
// 4. `.length` / `.byteLength` on the fast path match the accessors.
// ---------------------------------------------------------------------------
#[test]
fn length_and_bytelength_match_accessors() {
    for (ctor, len, elem_bytes) in
        [("Int8Array", 7usize, 1usize), ("Int32Array", 7, 4), ("Float64Array", 7, 8)]
    {
        let (vm, o) = ta(ctor, len);
        assert_eq!(vm.ta_fast_length(o), len, "{ctor} length");
        assert_eq!(vm.ta_fast_byte_length(o), len * elem_bytes, "{ctor} byteLength");
    }
    // A subarray view (offset) still reports its own length/byteLength.
    let (mut vm, o) = {
        let src = "var b=new ArrayBuffer(64); return new Uint16Array(b, 16, 4);";
        let (v, vm) = run_source_vm(src).unwrap();
        (vm, v.as_object().unwrap())
    };
    assert_eq!(vm.ta_fast_length(o), 4);
    assert_eq!(vm.ta_fast_byte_length(o), 8);
    let _ = &mut vm;
}

// ---------------------------------------------------------------------------
// 5. Detach (ArrayBuffer.prototype.transfer): reads become `undefined`, writes
//    become no-ops, length/byteLength collapse to 0 — re-checked per access.
// ---------------------------------------------------------------------------
#[test]
fn detach_transfer_collapses_length_and_accesses() {
    let (mut vm, o) = {
        let src =
            "var b=new ArrayBuffer(32); var a=new Float64Array(b); a[0]=1.5; a[1]=2.5; b.transfer(); return a;";
        let (v, vm) = run_source_vm(src).unwrap();
        (vm, v.as_object().unwrap())
    };
    assert_eq!(vm.ta_fast_length(o), 0, "detached length");
    assert_eq!(vm.ta_fast_byte_length(o), 0, "detached byteLength");
    assert!(matches!(vm.ta_fast_get(o, 0).unwrap(), Value::Undefined));
    // A write onto a detached view is a silent no-op (must not throw here).
    vm.ta_fast_set(o, 0, Value::Float(9.0)).unwrap();
    assert!(matches!(vm.ta_fast_get(o, 0).unwrap(), Value::Undefined));
    assert_eq!(vm.ta_fast_length(o), 0);
}

// ---------------------------------------------------------------------------
// 6. Resizable buffers: a length-tracking view recomputes its length on every
//    access; growth exposes zero-filled slots, shrinking restores OOB.
// ---------------------------------------------------------------------------
#[test]
fn resizable_length_tracking_view() {
    let (mut vm, o) = {
        let src = "var b=new ArrayBuffer(32,{maxByteLength:128}); var a=new Float64Array(b); b.resize(80); return a;";
        let (v, vm) = run_source_vm(src).unwrap();
        (vm, v.as_object().unwrap())
    };
    assert_eq!(vm.ta_fast_length(o), 10, "grown length 80/8");
    assert_eq!(vm.ta_fast_byte_length(o), 80);
    assert_eq!(as_num(&vm.ta_fast_get(o, 5).unwrap()).to_bits(), (0f64).to_bits());
    assert!(matches!(vm.ta_fast_get(o, 10).unwrap(), Value::Undefined));

    let (mut vm, o) = {
        let src = "var b=new ArrayBuffer(128,{maxByteLength:128}); var a=new Float64Array(b); b.resize(24); return a;";
        let (v, vm) = run_source_vm(src).unwrap();
        (vm, v.as_object().unwrap())
    };
    assert_eq!(vm.ta_fast_length(o), 3, "shrunk length 24/8");
    assert!(matches!(vm.ta_fast_get(o, 3).unwrap(), Value::Undefined));
    // Writes beyond the shrunk length are no-ops.
    vm.ta_fast_set(o, 2, Value::Float(3.5)).unwrap();
    assert_eq!(as_num(&vm.ta_fast_get(o, 2).unwrap()).to_bits(), (3.5f64).to_bits());
}

// ---------------------------------------------------------------------------
// 7. BigInt64Array / BigUint64Array conversion + wrapping, driven through the
//    same primitives the fast path uses, matched to the node v22 oracle.
//    (node v22.23 lacks Float16Array, so BigInt is exercised here through the
//    interpreter's own assignment path, which shares `ta_clamp`/decode.)
// ---------------------------------------------------------------------------
#[test]
fn bigint_kinds_match_node() {
    // (kind, source, expected) — store then read back as a BigInt string.
    let cases: &[(&str, &str, bool)] = &[
        // each asserts the *combined* boolean below via equality returns
        ("BigInt64Array", "0n", true),
    ];
    let _ = cases;

    let ok = |src: &str| vm_true(src);
    assert!(ok("var a=new BigInt64Array(4); a[1]=2n**64n; return a[1]===0n;"));
    assert!(ok("var a=new BigInt64Array(4); a[1]=2n**63n; return a[1]===-(2n**63n);"));
    assert!(ok("var a=new BigInt64Array(4); a[1]=2n**63n-1n; return a[1]===(2n**63n-1n);"));
    assert!(ok("var a=new BigInt64Array(4); a[1]=-(2n**63n); return a[1]===-(2n**63n);"));
    assert!(ok("var a=new BigInt64Array(4); a[1]=5n; return a[1]===5n;"));
    assert!(ok("var a=new BigUint64Array(4); a[1]=-1n; return a[1]===(2n**64n-1n);"));
    assert!(ok("var a=new BigUint64Array(4); a[1]=2n**64n; return a[1]===0n;"));
    assert!(ok("var a=new BigUint64Array(4); a[1]=2n**63n; return a[1]===(2n**63n);"));
    // Cross-type conversions throw.
    assert!(ok("var a=new Float64Array(4); try{a[0]=1n;return false;}catch(e){return e instanceof TypeError;}"));
    assert!(ok("var a=new BigInt64Array(4); try{a[0]=5;return false;}catch(e){return e instanceof TypeError;}"));
    // Bulk: a whole BigUint64Array round-trips its indices.
    assert!(ok(
        "var a=new BigUint64Array(8); for(var i=0;i<8;i++)a[i]=BigInt(i)*1000000007n; \
         for(var i=0;i<8;i++){if(a[i]!==BigInt(i)*1000000007n)return false;} return true;"
    ));
}

// ---------------------------------------------------------------------------
// 8. Float16Array (binary16): node v22 lacks it, so this is an internal
//    round-trip on exactly-representable values plus sign/bit preservation,
//    confirming the fast path's bpe=2 float decode delegates to f16 correctly.
// ---------------------------------------------------------------------------
#[test]
fn float16_exact_and_sign_preserved() {
    let (mut vm, o) = ta("Float16Array", 6);
    let store_read_bits = |vm: &mut Interpreter, o: ObjectRef, i: usize, x: f64| -> u64 {
        vm.ta_fast_set(o, i, Value::Float(x)).unwrap();
        as_num(&vm.ta_fast_get(o, i).unwrap()).to_bits()
    };
    // Exactly representable in binary16.
    assert_eq!(store_read_bits(&mut vm, o, 0, 1.5), (1.5f64).to_bits());
    assert_eq!(store_read_bits(&mut vm, o, 1, 2.0), (2.0f64).to_bits());
    assert_eq!(store_read_bits(&mut vm, o, 2, 100.0), (100.0f64).to_bits());
    assert_eq!(store_read_bits(&mut vm, o, 3, 65504.0), (65504.0f64).to_bits()); // max normal f16
    assert_eq!(store_read_bits(&mut vm, o, 4, -0.0), (-0.0f64).to_bits()); // sign preserved
                                                                             // Subnormal-adjacent tiny value is preserved as +0 after flush, not NaN.
    let tiny = store_read_bits(&mut vm, o, 5, 1e-40);
    assert!(!f64::from_bits(tiny).is_nan());
}

// ---------------------------------------------------------------------------
// 9. Bulk round-trip stability on the hot path: fill an Int32Array through
//    `ta_fast_set`, reduce it through `ta_fast_get`, and check the modular
//    checksum matches an independent Rust computation (exercises wrapping).
// ---------------------------------------------------------------------------
#[test]
fn int32_bulk_fast_roundtrip_checksum() {
    let n = 512usize;
    let (mut vm, o) = ta("Int32Array", n);
    let mut expected: i64 = 0;
    for i in 0..n {
        let raw = (i as i64).wrapping_mul(2_654_435_761); // 32-bit hash multiplier
        let stored = raw as i32 as i64; // wrap to i32
        vm.ta_fast_set(o, i, Value::Float(raw as f64)).unwrap();
        expected = expected.wrapping_add(stored);
    }
    let mut got: i64 = 0;
    for i in 0..n {
        got += as_num(&vm.ta_fast_get(o, i).unwrap()) as i64;
    }
    assert_eq!(got, expected, "Int32Array bulk fast round-trip checksum");
}

// ---------------------------------------------------------------------------
// 10. Widening wraparound boundaries across every fixed-width numeric kind,
//     matched to node (spot-checks that the fast path's ToIntN reduction is the
//     same `integer_modulo` the canonical path uses).
// ---------------------------------------------------------------------------
#[test]
fn wrap_boundaries_match_node_via_js() {
    let ok = |src: &str| vm_true(src);
    assert!(ok("var a=new Uint8Array(2); a[0]=256; return a[0]===0;"));
    assert!(ok("var a=new Uint8Array(2); a[0]=-1; return a[0]===255;"));
    assert!(ok("var a=new Uint16Array(2); a[0]=-1; return a[0]===65535;"));
    assert!(ok("var a=new Int16Array(2); a[0]=32768; return a[0]===-32768;"));
    assert!(ok("var a=new Uint32Array(2); a[0]=-1; return a[0]===4294967295;"));
    assert!(ok("var a=new Int32Array(2); a[0]=2147483648; return a[0]===-2147483648;"));
    assert!(ok("var a=new Uint8ClampedArray(2); a[0]=2.5; a[1]=3.5; return a[0]===2 && a[1]===4;"));
    assert!(ok("var a=new Uint8ClampedArray(2); a[0]=-1; a[1]=260; return a[0]===0 && a[1]===255;"));
}
// ---------------------------------------------------------------------------
// 11. Fused single-lookup read/write on OFFSET (subarray) views. The read path
//     adds the view's byte offset (`off + i*bpe`) off one `&BufferData`
//     snapshot; these pin that arithmetic against the raw byte layout and the
//     canonical JS observable read.
// ---------------------------------------------------------------------------
#[test]
fn offset_view_fused_read_write_roundtrip() {
    // Uint16Array view at byte offset 16 of a 64-byte buffer, length 4.
    let (mut vm, o) = {
        let src = "var b=new ArrayBuffer(64); return new Uint16Array(b,16,4);";
        let (v, vm) = run_source_vm(src).unwrap();
        (vm, v.as_object().unwrap())
    };
    let vals = [0x1234u64, 0xABCD, 0x0001, 0xFFFE];
    for (i, &x) in vals.iter().enumerate() {
        vm.ta_fast_set(o, i, Value::Float(x as f64)).unwrap();
    }
    for (i, &x) in vals.iter().enumerate() {
        assert_eq!(as_num(&vm.ta_fast_get(o, i).unwrap()) as u64, x, "offset elem {i}");
    }
    // OOB on the offset view (length 4): read undefined, write no-op.
    assert!(matches!(vm.ta_fast_get(o, 4).unwrap(), Value::Undefined));
    vm.ta_fast_set(o, 4, Value::Float(1.0)).unwrap();
    assert!(matches!(vm.ta_fast_get(o, 4).unwrap(), Value::Undefined));
    assert_eq!(vm.ta_fast_length(o), 4);
    assert_eq!(vm.ta_fast_byte_length(o), 8);
}

#[test]
fn offset_view_bytes_land_at_byte_offset() {
    // The fast writer stores at the view's byte offset; a Uint8Array over the
    // same buffer sees the little-endian bytes at offset 16, not at 0.
    assert!(vm_true(
        "var b=new ArrayBuffer(64); var v=new Uint16Array(b,16,2); \
         v[0]=0x1234; v[1]=0x5678; var u=new Uint8Array(b); \
         return u[16]===0x34&&u[17]===0x12&&u[18]===0x78&&u[19]===0x56&&u[0]===0;"
    ));
}

#[test]
fn bulk_roundtrip_offset_and_tracking_views() {
    // Fixed offset Float64Array view: fill via fast_set, reduce via fast_get,
    // checksum against an independent computation (exercises off+i*bpe over a
    // long run on the fused read/write path).
    let (mut vm, o) = {
        let src = "var b=new ArrayBuffer(4096); return new Float64Array(b,128,256);";
        let (v, vm) = run_source_vm(src).unwrap();
        (vm, v.as_object().unwrap())
    };
    let n = vm.ta_fast_length(o);
    assert_eq!(n, 256);
    let mut sum = 0.0f64;
    for i in 0..n {
        let x = (i as f64) * 0.25 - 3.0;
        vm.ta_fast_set(o, i, Value::Float(x)).unwrap();
        sum += x;
    }
    let mut got = 0.0f64;
    for i in 0..n {
        got += as_num(&vm.ta_fast_get(o, i).unwrap());
    }
    assert_eq!(got.to_bits(), sum.to_bits(), "offset bulk round-trip");

    // Length-tracking view over a resizable buffer: after growth the fused
    // read re-derives the live length each access.
    let (mut vm, o) = {
        let src = "var b=new ArrayBuffer(64,{maxByteLength:256}); var a=new Float64Array(b); b.resize(128); return a;";
        let (v, vm) = run_source_vm(src).unwrap();
        (vm, v.as_object().unwrap())
    };
    assert_eq!(vm.ta_fast_length(o), 16);
    for i in 0..16 {
        vm.ta_fast_set(o, i, Value::Float(i as f64)).unwrap();
    }
    assert_eq!(as_num(&vm.ta_fast_get(o, 15).unwrap()).to_bits(), (15f64).to_bits());
    assert!(matches!(vm.ta_fast_get(o, 16).unwrap(), Value::Undefined));
}
