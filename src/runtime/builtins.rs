//! Builtin global registry for the SSA lowering (`src/lower/ast_to_ssa.rs`).
//!
//! The lowering resolves a free variable against the user's scopes first; a
//! name that survives to the end and names a builtin resolves here instead of
//! reporting `undefined variable`. Every entry is one of:
//!
//!   * [`BuiltinKind::Const`] — a compile-time constant (`undefined`, `NaN`,
//!     `Infinity`), lowered to its own `Op::Const*`.
//!   * [`BuiltinKind::NativeFn`] — a native function object (`Object`, `Array`,
//!     `Number`, …). A bare reference lowers to the constant string
//!     `function X() { [native code] }` (what the reference interpreter prints
//!     for the same value, so `print(Array)` agrees across paths); calls and
//!     member accesses are dispatched by name in the lowering
//!     (`builtin_call` / `builtin_member` below and the call sites in
//!     `ast_to_ssa.rs`).
//!   * [`BuiltinKind::Harness`] — a test262-harness name (`assert`,
//!     `$DONOTEVALUATE`, …). The execution harness prelude defines its own
//!     bindings for these, so the lowering's version is only reached by a bare
//!     source file (or `--check`, which never runs). A call lowers to a clean
//!     runtime error (a divide-by-zero trap, which the driver turns into a
//!     clean `Err` — never a signal), so a harness function that actually runs
//!     is a loud failure rather than a silently wrong answer.
//!
//! `import` is deliberately absent: any reference to it is a clean refusal in
//! the lowering, so `import(...)` / `import.defer(...)` / `import.source(...)`
//! can never silently run.

/// What a builtin global name is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BuiltinKind {
    /// `undefined`, `NaN`, `Infinity`.
    Const,
    /// A native function object whose calls the lowering dispatches by name.
    NativeFn,
    /// A test262-harness name; calls are a clean runtime error.
    Harness,
}

/// The kind of builtin `name` is, or `None` for an ordinary unbound name.
pub fn builtin_kind(name: &str) -> Option<BuiltinKind> {
    match name {
        "undefined" | "NaN" | "Infinity" => Some(BuiltinKind::Const),
        "Object" | "Function" | "Array" | "Number" | "String" | "Boolean" | "BigInt"
        | "Symbol" | "Error" | "TypeError" | "RangeError" | "SyntaxError" | "ReferenceError"
        | "EvalError" | "URIError" | "AggregateError" | "SuppressedError" | "Math" | "JSON" | "Promise" | "Date"
        | "RegExp" | "Map" | "Set" | "WeakMap" | "WeakSet" | "Iterator" | "Proxy" | "Reflect" | "eval"
        | "parseInt" | "parseFloat" | "isNaN" | "isFinite" | "decodeURI" | "encodeURI"
        | "decodeURIComponent" | "encodeURIComponent" => Some(BuiltinKind::NativeFn),
        // test262 harness names (the run prelude shadows all of these).
        "assert" | "$DONOTEVALUATE" | "$DONE" | "$ERROR" | "$262" | "$MAX_ITERATIONS"
        | "verifyProperty" | "verifyCallableProperty" | "verifyAccessorProperty"
        | "verifyEqualTo" | "verifyWritable" | "verifyNotWritable" | "verifyEnumerable"
        | "verifyNotEnumerable" | "verifyConfigurable" | "verifyNotConfigurable"
        | "verifyPrimordialProperty" | "verifyPrimordialCallableProperty"
        | "verifyPrimordialAccessorProperty" | "fnGlobalObject" | "asyncTest"
        | "isConstructor" | "getWellKnownIntrinsicObject" | "WellKnownIntrinsicObjects"
        | "compareArray" | "deepEqual" | "isNegativeZero" | "isPrimitive"
        | "formatSimpleValue" => Some(BuiltinKind::Harness),
        _ => None,
    }
}

/// True for a harness name (see [`BuiltinKind::Harness`]).
pub fn is_harness_name(name: &str) -> bool {
    builtin_kind(name) == Some(BuiltinKind::Harness)
}

/// The `typeof` name of a **host** global — one the JX-VM installs beyond the
/// ES builtin registry above, from the `Host globals` block at the end of
/// `src/vm/interpreter.rs`'s global installation. `None` for every other name.
///
/// This table exists because `typeof` must not disagree with the VM about a
/// name the VM really has. `typeof_name` in the SSA lowering used to consult
/// only [`builtin_kind`], so a compiled unit answered `"undefined"` for both of
/// these where the VM (and node) answer `"object"`/`"function"` — and since
/// `typeof console !== "undefined"` is *the* portable feature-detect idiom,
/// that silently took the wrong branch.
///
/// Deliberately absent: `setTimeout`, `clearTimeout`, `setInterval`,
/// `clearInterval`, `setImmediate`, `structuredClone`. The VM declines those
/// (no event loop, no exactly-specified clone graph — see
/// `/tmp/opencode/writer-hostenv/STATUS.md`), so they genuinely do *not* exist
/// in this engine and `"undefined"` is the true answer here rather than a
/// `typeof` bug; a program's feature detect takes its fallback path, which is
/// the safe direction. `print` is absent for a different reason: it is a bare
/// driver binding, not a property of `globalThis`, and the lowering already
/// answers `typeof print` on its own.
pub fn host_global_typeof(name: &str) -> Option<&'static str> {
    match name {
        // A namespace object holding `log`/`info`/`debug`/`warn`/`error`.
        "console" => Some("object"),
        // A native function (`HostEnqueuePromiseJob`).
        "queueMicrotask" => Some("function"),
        _ => None,
    }
}

/// The text a bare reference to the native function `name` prints, matching
/// the reference interpreter's `format_value` for a builtin method.
pub fn native_fn_text(name: &str) -> String {
    format!("function {name}() {{ [native code] }}")
}

/// The text a member `name.method` of a native namespace prints when read
/// without a call.
pub fn native_method_text(name: &str, method: &str) -> String {
    format!("function {name}.{method}() {{ [native code] }}")
}

/// Compatibility wrapper for constant lowering (default radix).
pub fn parse_int_prefix(s: &str) -> Option<f64> {
    let n = crate::runtime::number::parse_int_js(s, 0);
    (!n.is_nan()).then_some(n)
}

/// Compatibility wrapper for constant lowering.
pub fn parse_float_prefix(s: &str) -> Option<f64> {
    let n = crate::runtime::number::parse_float_js(s);
    (!n.is_nan()).then_some(n)
}

pub use crate::runtime::number::string_to_number;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_kinds() {
        assert_eq!(builtin_kind("undefined"), Some(BuiltinKind::Const));
        assert_eq!(builtin_kind("NaN"), Some(BuiltinKind::Const));
        assert_eq!(builtin_kind("Infinity"), Some(BuiltinKind::Const));
        assert_eq!(builtin_kind("Array"), Some(BuiltinKind::NativeFn));
        assert_eq!(builtin_kind("Object"), Some(BuiltinKind::NativeFn));
        assert_eq!(builtin_kind("isNaN"), Some(BuiltinKind::NativeFn));
        assert_eq!(builtin_kind("assert"), Some(BuiltinKind::Harness));
        assert_eq!(builtin_kind("$DONOTEVALUATE"), Some(BuiltinKind::Harness));
        assert_eq!(builtin_kind("import"), None);
        assert_eq!(builtin_kind("someRandomName"), None);
    }

    #[test]
    fn host_globals_the_vm_installs_have_a_typeof_name() {
        // The VM installs exactly these two beyond the ES registry
        // (`src/vm/interpreter.rs`, "Host globals"); `typeof` must agree with
        // it, and with node, on both.
        assert_eq!(host_global_typeof("console"), Some("object"));
        assert_eq!(host_global_typeof("queueMicrotask"), Some("function"));
        // Not host globals: an ES builtin, a bare driver binding, and the
        // timer/clone names the VM deliberately declines (`"undefined"` is
        // the true answer for those in this engine).
        assert_eq!(host_global_typeof("Math"), None);
        assert_eq!(host_global_typeof("print"), None);
        assert_eq!(host_global_typeof("setTimeout"), None);
        assert_eq!(host_global_typeof("structuredClone"), None);
        assert_eq!(host_global_typeof("someRandomName"), None);
    }

    #[test]
    fn parse_int_works() {
        assert_eq!(parse_int_prefix("42"), Some(42.0));
        assert_eq!(parse_int_prefix("  -17abc"), Some(-17.0));
        assert_eq!(parse_int_prefix("0x1F"), Some(31.0));
        assert_eq!(parse_int_prefix("abc"), None);
        assert_eq!(parse_int_prefix(""), None);
    }

    #[test]
    fn parse_float_works() {
        assert_eq!(parse_float_prefix("3.14xyz"), Some(3.14));
        assert_eq!(parse_float_prefix("-2e3"), Some(-2000.0));
        assert_eq!(parse_float_prefix(".5"), Some(0.5));
        assert_eq!(parse_float_prefix("x"), None);
    }

    #[test]
    fn string_to_number_works() {
        assert_eq!(string_to_number("42"), 42.0);
        assert_eq!(string_to_number(" 3.5 "), 3.5);
        assert_eq!(string_to_number(""), 0.0);
        assert!(string_to_number("abc").is_nan());
        assert_eq!(string_to_number("Infinity"), f64::INFINITY);
        assert_eq!(string_to_number("0x10"), 16.0);
        assert!(string_to_number("12abc").is_nan());
    }

    #[test]
    fn native_text_matches_interpreter() {
        assert_eq!(native_fn_text("Array"), "function Array() { [native code] }");
        assert_eq!(
            native_method_text("Array", "isArray"),
            "function Array.isArray() { [native code] }"
        );
    }
}
