//! M3 Differential Testing Harness — Generic vs Native Runner
//!
//! This module provides the infrastructure to run the same bytecode function
//! through both the generic interpreter (JX-VM) and the native code path
//! (JX-Metal via x86-64 backend), and assert that results are identical.

mod common;
use common::*;
use jx_ir::reference::interpreter::Value;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_harness_creation() {
        let harness = MetalHarness::new();
        assert!(harness.native_func.is_none());
        assert!(harness.compiled_code.is_none());
    }

    #[test]
    fn test_build_test_module() {
        let module = build_test_module();
        assert_eq!(module.functions.len(), 1);
        assert_eq!(module.entry, 0);
        assert_eq!(module.functions[0].name, "test");
    }

    #[test]
    fn test_build_arith_module() {
        let module = build_arith_module();
        assert_eq!(module.functions.len(), 1);
        assert_eq!(module.functions[0].name, "arith");
        assert_eq!(module.functions[0].blocks[0].instrs.len(), 6);
    }

    #[test]
    fn test_build_call_module() {
        let module = build_call_module();
        assert_eq!(module.functions.len(), 2);
        assert_eq!(module.entry, 1);
        assert_eq!(module.functions[0].name, "callee");
        assert_eq!(module.functions[1].name, "caller");
    }

    #[test]
    fn test_values_equal_int() {
        assert!(values_equal(&Value::Int(42), &Value::Int(42)));
        assert!(!values_equal(&Value::Int(42), &Value::Int(43)));
    }

    #[test]
    fn test_values_equal_float() {
        assert!(values_equal(&Value::Float(1.5), &Value::Float(1.5)));
        assert!(!values_equal(&Value::Float(1.5), &Value::Float(2.5)));
        assert!(values_equal(&Value::Float(f64::NAN), &Value::Float(f64::NAN)));
        assert!(values_equal(&Value::Float(0.0), &Value::Float(0.0)));
        assert!(values_equal(&Value::Float(-0.0), &Value::Float(-0.0)));
        assert!(!values_equal(&Value::Float(0.0), &Value::Float(-0.0)));
    }

    #[test]
    fn test_values_equal_bool() {
        assert!(values_equal(&Value::Bool(true), &Value::Bool(true)));
        assert!(values_equal(&Value::Bool(false), &Value::Bool(false)));
        assert!(!values_equal(&Value::Bool(true), &Value::Bool(false)));
    }

    #[test]
    fn test_values_equal_string() {
        assert!(values_equal(&Value::String("hello".into()), &Value::String("hello".into())));
        assert!(!values_equal(&Value::String("hello".into()), &Value::String("world".into())));
    }

    #[test]
    fn test_values_equal_null_undefined() {
        assert!(values_equal(&Value::Null, &Value::Null));
        assert!(values_equal(&Value::Undefined, &Value::Undefined));
        assert!(!values_equal(&Value::Null, &Value::Undefined));
    }

    // =========================================================================
    // Real Native Execution Differential Tests
    // =========================================================================

    // A top-level `return` is an early error in a Script, so these programs
    // end in an expression statement: the completion value is the result.

    /// Test that native code executes and matches generic interpreter for a simple constant completion.
    #[test]
    fn test_native_executes_and_matches_generic_const() {
        let mut harness = MetalHarness::new();
        harness.load_source("42;").expect("load_source failed");
        harness.compile_native("42;").expect("compile_native failed");
        harness.assert_equal().expect("generic vs native mismatch");
    }

    /// Test that native code executes and matches generic interpreter for arithmetic.
    #[test]
    fn test_native_executes_and_matches_generic_arith() {
        let mut harness = MetalHarness::new();
        harness.load_source("1 + 2 * 3;").expect("load_source failed");
        harness.compile_native("1 + 2 * 3;").expect("compile_native failed");
        harness.assert_equal().expect("generic vs native mismatch");
    }

    /// Test that native code executes and matches generic interpreter for function calls.
    #[test]
    fn test_native_executes_and_matches_generic_call() {
        let mut harness = MetalHarness::new();
        let src = "function f() { return 42; } f();";
        harness.load_source(src).expect("load_source failed");
        harness.compile_native(src).expect("compile_native failed");
        harness.assert_equal().expect("generic vs native mismatch");
    }

    /// Test native execution with control flow (if/else) - using variable assignment instead of early return.
    #[test]
    fn test_native_executes_and_matches_generic_control_flow() {
        let mut harness = MetalHarness::new();
        let src = "let x = 0; if (1) { x = 10; } else { x = 20; } x;";
        harness.load_source(src).expect("load_source failed");
        harness.compile_native(src).expect("compile_native failed");
        harness.assert_equal().expect("generic vs native mismatch");
    }

    /// Test native execution with loops (while loop).
    #[test]
    fn test_native_executes_and_matches_generic_loop() {
        let mut harness = MetalHarness::new();
        let src = "let sum = 0; let i = 1; while (i <= 10) { sum = sum + i; i = i + 1; } sum;";
        harness.load_source(src).expect("load_source failed");
        harness.compile_native(src).expect("compile_native failed");
        harness.assert_equal().expect("generic vs native mismatch");
    }

    /// Test native execution with float arithmetic.
    #[test]
    fn test_native_executes_and_matches_generic_float() {
        let mut harness = MetalHarness::new();
        let src = "1.5 + 2.5;";
        harness.load_source(src).expect("load_source failed");
        harness.compile_native(src).expect("compile_native failed");
        harness.assert_equal_f64().expect("generic vs native mismatch");
    }

    /// Test native execution with signed zero handling.
    #[test]
    fn test_native_executes_and_matches_generic_signed_zero() {
        let mut harness = MetalHarness::new();
        let src = "-0.0;";
        harness.load_source(src).expect("load_source failed");
        harness.compile_native(src).expect("compile_native failed");
        harness.assert_equal_f64().expect("generic vs native mismatch");
    }

    /// Test native execution with NaN handling.
    #[test]
    fn test_native_executes_and_matches_generic_nan() {
        let mut harness = MetalHarness::new();
        let src = "0.0 / 0.0;";
        harness.load_source(src).expect("load_source failed");
        harness.compile_native(src).expect("compile_native failed");
        harness.assert_equal_f64().expect("generic vs native mismatch");
    }
}