use jx_ir::runtime::coercion::{PrimitiveHint, PrimitiveLookup, primitive_lookup, primitive_lookup_key, primitive_hint_name};
use jx_ir::runtime::value::Value;

#[test]
fn pure_primitive_lookup_number_default_string_hints() {
    for hint in [PrimitiveHint::Number, PrimitiveHint::Default] {
        assert_eq!(primitive_lookup(hint, 0), Some(PrimitiveLookup::SymbolToPrimitive));
        assert_eq!(primitive_lookup(hint, 1), Some(PrimitiveLookup::ValueOf));
        assert_eq!(primitive_lookup(hint, 2), Some(PrimitiveLookup::ToString));
        assert_eq!(primitive_lookup(hint, 3), None);
    }
    assert_eq!(primitive_lookup(PrimitiveHint::String, 0), Some(PrimitiveLookup::SymbolToPrimitive));
    assert_eq!(primitive_lookup(PrimitiveHint::String, 1), Some(PrimitiveLookup::ToString));
    assert_eq!(primitive_lookup(PrimitiveHint::String, 2), Some(PrimitiveLookup::ValueOf));
    assert_eq!(primitive_lookup(PrimitiveHint::String, 3), None);
}
#[test]
fn pure_primitive_lookup_keys_and_exact_hints() {
    assert_eq!(primitive_hint_name(PrimitiveHint::Default), "default");
    assert_eq!(primitive_hint_name(PrimitiveHint::Number), "number");
    assert_eq!(primitive_hint_name(PrimitiveHint::String), "string");
    assert_eq!(primitive_lookup_key(PrimitiveLookup::ValueOf), Value::String("valueOf".into()));
    assert_eq!(primitive_lookup_key(PrimitiveLookup::ToString), Value::String("toString".into()));
    assert!(matches!(primitive_lookup_key(PrimitiveLookup::SymbolToPrimitive), Value::Symbol(_)));
}
