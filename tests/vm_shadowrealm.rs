// Engine-side ShadowRealm tests (test262 `built-ins/ShadowRealm/**` semantics,
// exercised through the real VM driver rather than the AST reference
// interpreter). These are the differential cases that do not depend on the
// eshost `$262` adapter.

use jx_ir::reference::interpreter::Value;
use jx_ir::vm::source::{run_source, run_source_vm};

fn js(source: &str) -> Value {
    run_source(source).unwrap_or_else(|e| panic!("VM JX-VM source failed: {e}\n{source}"))
}

/// The VM path must agree with the generic path on every ShadowRealm program.
fn both(source: &str) -> Value {
    let (vm, _) = run_source_vm(source)
        .unwrap_or_else(|e| panic!("VM path failed: {e}\n{source}"));
    let generic =
        run_source(source).unwrap_or_else(|e| panic!("generic path failed: {e}\n{source}"));
    assert_eq!(vm, generic, "VM and generic paths disagree on:\n{source}");
    vm
}

#[test]
fn shadowrealm_is_a_constructor_with_standard_metadata() {
    assert_eq!(js("typeof ShadowRealm"), Value::String("function".into()));
    assert_eq!(js("ShadowRealm.name"), Value::String("ShadowRealm".into()));
    assert_eq!(
        js("ShadowRealm.length"),
        Value::Int(0),
        "ShadowRealm.length is 0"
    );
    assert_eq!(
        js("Object.getPrototypeOf(ShadowRealm) === Function.prototype"),
        Value::Bool(true)
    );
    assert_eq!(
        js("Object.getPrototypeOf(ShadowRealm.prototype) === Object.prototype"),
        Value::Bool(true)
    );
    assert_eq!(
        js("Object.isExtensible(ShadowRealm)"),
        Value::Bool(true),
        "the constructor is an ordinary extensible object"
    );
    let desc = js(
        "const d = Object.getOwnPropertyDescriptor(ShadowRealm, 'prototype'); \
         [d.writable, d.enumerable, d.configurable].join(',')",
    );
    assert_eq!(desc, Value::String("false,false,false".into()));
}

#[test]
fn shadowrealm_prototype_methods_have_standard_metadata() {
    assert_eq!(
        js("typeof ShadowRealm.prototype.evaluate"),
        Value::String("function".into())
    );
    assert_eq!(
        js("typeof ShadowRealm.prototype.importValue"),
        Value::String("function".into())
    );
    assert_eq!(
        js("ShadowRealm.prototype.evaluate.name"),
        Value::String("evaluate".into())
    );
    assert_eq!(
        js("ShadowRealm.prototype.evaluate.length"),
        Value::Int(1)
    );
    assert_eq!(
        js("ShadowRealm.prototype.importValue.name"),
        Value::String("importValue".into())
    );
    assert_eq!(
        js("ShadowRealm.prototype.importValue.length"),
        Value::Int(2)
    );
    assert_eq!(
        js("Object.getPrototypeOf(ShadowRealm.prototype.evaluate) === Function.prototype"),
        Value::Bool(true)
    );
    assert_eq!(
        js("Object.getPrototypeOf(ShadowRealm.prototype.importValue) === Function.prototype"),
        Value::Bool(true)
    );
    // Neither is a constructor.
    assert_eq!(
        js("(() => { try { new ShadowRealm.prototype.evaluate(''); return false } catch (e) { return e instanceof TypeError } })()"),
        Value::Bool(true)
    );
    assert_eq!(
        js("(() => { try { new ShadowRealm.prototype.importValue('', 'x'); return false } catch (e) { return e instanceof TypeError } })()"),
        Value::Bool(true)
    );
    // @@toStringTag
    assert_eq!(
        js("Object.prototype.toString.call(ShadowRealm.prototype)"),
        Value::String("[object ShadowRealm]".into())
    );
    let tag = js(
        "const d = Object.getOwnPropertyDescriptor(ShadowRealm.prototype, Symbol.toStringTag); \
         [d.value, d.writable, d.enumerable, d.configurable].join(',')",
    );
    assert_eq!(tag, Value::String("ShadowRealm,false,false,true".into()));
}

#[test]
fn instances_are_distinct_ordinary_objects() {
    assert_eq!(
        js("const r = new ShadowRealm(); r instanceof ShadowRealm"),
        Value::Bool(true)
    );
    assert_eq!(
        js("const r = new ShadowRealm(); Object.getPrototypeOf(r) === ShadowRealm.prototype"),
        Value::Bool(true)
    );
    assert_eq!(
        js("const a = new ShadowRealm(), b = new ShadowRealm(); a !== b"),
        Value::Bool(true)
    );
    assert_eq!(
        js("const r = new ShadowRealm(); Object.isExtensible(r)"),
        Value::Bool(true)
    );
    assert_eq!(
        js("const r = new ShadowRealm(); \
           Object.defineProperty(r, 'foo', { configurable: true }); \
           r.hasOwnProperty('foo')"),
        Value::Bool(true)
    );
}

#[test]
fn evaluate_returns_primitive_values() {
    assert_eq!(js("new ShadowRealm().evaluate('1 + 1')"), Value::Int(2));
    assert_eq!(js("new ShadowRealm().evaluate('null')"), Value::Null);
    assert_eq!(
        js("new ShadowRealm().evaluate('')"),
        Value::Undefined,
        "empty completion"
    );
    assert_eq!(
        js("new ShadowRealm().evaluate('function fn() {}')"),
        Value::Undefined,
        "a declaration has an empty completion"
    );
    assert_eq!(
        js("new ShadowRealm().evaluate('{}')"),
        Value::Undefined,
        "a block has an empty completion"
    );
    assert_eq!(js("new ShadowRealm().evaluate('true')"), Value::Bool(true));
    assert_eq!(js("new ShadowRealm().evaluate('false')"), Value::Bool(false));
    assert_eq!(
        js("new ShadowRealm().evaluate('\"str\"')"),
        Value::String("str".into())
    );
    assert_eq!(
        js("Object.is(new ShadowRealm().evaluate('-0'), -0)"),
        Value::Bool(true),
        "signed zero survives the boundary"
    );
    assert_eq!(
        js("Number.isNaN(new ShadowRealm().evaluate('NaN'))"),
        Value::Bool(true)
    );
}

#[test]
fn evaluate_passes_symbols_through_and_shares_the_registry() {
    assert_eq!(
        js("const s = new ShadowRealm().evaluate('Symbol(\"foobar\")'); \
           [typeof s, s.constructor === Symbol, Object.getPrototypeOf(s) === Symbol.prototype, \
            Symbol.prototype.toString.call(s)].join('|')"),
        Value::String("symbol|true|true|Symbol(foobar)".into())
    );
    assert_eq!(
        js("const r = new ShadowRealm(); \
           r.evaluate('Symbol.for(\"my symbol name\")') === Symbol.for('my symbol name')"),
        Value::Bool(true),
        "the global symbol registry is shared"
    );
    assert_eq!(
        js("const r = new ShadowRealm(); \
           Symbol.keyFor(r.evaluate('Symbol.for(\"k\")'))"),
        Value::String("k".into())
    );
    assert_eq!(
        js("const r = new ShadowRealm(); \
           Symbol.keyFor(r.evaluate('Symbol(\"k\")'))"),
        Value::Undefined,
        "an unregistered symbol has no key"
    );
}

#[test]
fn evaluate_rejects_non_primitive_results() {
    for src in [
        "globalThis",
        "[]",
        "Object.create(null)",
        "({ [Symbol.toPrimitive]() { return 'string' }, toString() { return 'str' }, valueOf() { return 1 } })",
    ] {
        let program = format!(
            "(() => {{ try {{ new ShadowRealm().evaluate({src:?}); return false }} \
             catch (e) {{ return e instanceof TypeError }} }})()"
        );
        assert_eq!(js(&program), Value::Bool(true), "expected TypeError for {src}");
    }
}

#[test]
fn evaluate_rejects_non_string_sources() {
    for arg in ["['1+1']", "1", "null", "undefined", "true", "false", "new String('nope')"] {
        let program = format!(
            "(() => {{ try {{ new ShadowRealm().evaluate({arg}); return false }} \
             catch (e) {{ return e instanceof TypeError }} }})()"
        );
        assert_eq!(js(&program), Value::Bool(true), "expected TypeError for {arg}");
    }
}

#[test]
fn evaluate_validates_the_receiver() {
    assert_eq!(
        js("(() => { const bogus = {}; \
              try { ShadowRealm.prototype.evaluate.call(bogus, 'x'); return false } \
              catch (e) { return e instanceof TypeError } })()"),
        Value::Bool(true)
    );
    assert_eq!(
        js("(() => { const bogus = {}; \
              try { ShadowRealm.prototype.importValue.call(bogus, 'x', 'y'); return false } \
              catch (e) { return e instanceof TypeError } })()"),
        Value::Bool(true)
    );
}

#[test]
fn evaluate_propagates_syntax_errors_and_wraps_throws() {
    assert_eq!(
        js("(() => { try { new ShadowRealm().evaluate('...'); return false } \
              catch (e) { return e instanceof SyntaxError } })()"),
        Value::Bool(true),
        "a parse failure is a SyntaxError"
    );
    // Strict-mode-only syntax errors are still SyntaxErrors.
    assert_eq!(
        js("(() => { try { new ShadowRealm().evaluate('\"use strict\"; var public = 1;'); return false } \
              catch (e) { return e instanceof SyntaxError } })()"),
        Value::Bool(true)
    );
    for src in [
        "throw 42",
        "throw new ReferenceError('aaa')",
        "throw new TypeError('aaa')",
        "eval('...');",
    ] {
        let program = format!(
            "(() => {{ try {{ new ShadowRealm().evaluate({src:?}); return false }} \
             catch (e) {{ return e instanceof TypeError }} }})()"
        );
        assert_eq!(js(&program), Value::Bool(true), "expected TypeError for {src}");
    }
}

#[test]
fn evaluate_has_no_conditional_strict_mode() {
    assert_eq!(
        js("const r = new ShadowRealm(); \
           const f = r.evaluate('function lol() { arguments = 42; return arguments } lol'); \
           f()"),
        Value::Int(42),
        "the realm's script is sloppy by default"
    );
    assert_eq!(
        js("new ShadowRealm().evaluate('var public = 1; 42')"),
        Value::Int(42)
    );
}

#[test]
fn realms_have_independent_globals() {
    assert_eq!(
        js("globalThis.myValue = 'a'; \
           const r1 = new ShadowRealm(); \
           r1.evaluate('globalThis.myValue = \"b\";'); \
           const f = r1.evaluate('const r2 = new ShadowRealm(); (s) => r2.evaluate(s)'); \
           f('globalThis.myValue = \"c\";'); \
           [globalThis.myValue, r1.evaluate('globalThis.myValue'), f('globalThis.myValue')].join('|')"),
        Value::String("a|b|c".into()),
        "each realm owns its own global object"
    );
    assert_eq!(
        js("const r = new ShadowRealm(); \
           r.evaluate('Object.getPrototypeOf(globalThis) === Object.prototype')"),
        Value::Bool(true)
    );
    assert_eq!(
        js("const r = new ShadowRealm(); r.evaluate('Object.isExtensible(globalThis)')"),
        Value::Bool(true)
    );
    assert_eq!(
        js("const r = new ShadowRealm(); r.evaluate('globalThis.constructor === Object')"),
        Value::Bool(true)
    );
}

#[test]
fn realm_globals_expose_the_standard_builtins() {
    // A representative slice of clause-19 global properties, plus the rule that
    // every one of them is configurable except undefined/Infinity/NaN.
    assert_eq!(
        js("const r = new ShadowRealm(); \
           const names = ['globalThis','Infinity','NaN','undefined','eval','isFinite','isNaN', \
             'parseFloat','parseInt','decodeURI','decodeURIComponent','encodeURI','encodeURIComponent', \
             'AggregateError','Array','ArrayBuffer','BigInt','BigInt64Array','BigUint64Array','Boolean', \
             'DataView','Date','Error','EvalError','FinalizationRegistry','Float16Array','Float32Array', \
             'Float64Array','Function','Int8Array','Int16Array','Int32Array','Map','Number','Object', \
             'Promise','Proxy','RangeError','ReferenceError','RegExp','Set','SharedArrayBuffer','String', \
             'Symbol','SyntaxError','TypeError','Uint8Array','Uint8ClampedArray','Uint16Array', \
             'Uint32Array','URIError','WeakMap','WeakRef','WeakSet','ShadowRealm']; \
           names.every(n => Object.prototype.hasOwnProperty.call(globalThis, n))"),
        Value::Bool(true),
        "the realm global carries the standard builtins"
    );
    assert_eq!(
        js("const r = new ShadowRealm(); r.evaluate(`\
           const esNonConfigValues = ['undefined','Infinity','NaN']; \
           Object.entries(Object.getOwnPropertyDescriptors(globalThis)) \
             .filter(e => e[1].configurable === false).map(e => e[0]) \
             .filter(n => !esNonConfigValues.includes(n)).join(',')`)"),
        Value::String(String::new().into()),
        "every other global property is configurable"
    );
}

#[test]
fn import_value_validates_its_arguments() {
    // ToString(specifier) runs first and is observable.
    assert_eq!(
        js("const r = new ShadowRealm(); let n = 0; \
           const spec = Object.create(null); \
           spec.valueOf = function () { n += 1; throw new Error('x') }; \
           (() => { try { r.importValue(spec); return false } catch (e) { return n === 1 } })()"),
        Value::Bool(true)
    );
    // A throwing toString is preferred over valueOf.
    assert_eq!(
        js("const r = new ShadowRealm(); let n = 0; \
           const spec = Object.create(null); \
           spec.valueOf = function () { n += 1000; throw new Error('x') }; \
           spec.toString = function () { n += 1; throw new Error('y') }; \
           (() => { try { r.importValue(spec); return false } catch (e) { return n === 1 } })()"),
        Value::Bool(true)
    );
    // The export name is type-checked without any coercion.
    assert_eq!(
        js("const r = new ShadowRealm(); let n = 0; \
           const name = { toString() { n += 1; throw new Error('x') } }; \
           (() => { try { r.importValue('', name); return false } \
                    catch (e) { return e instanceof TypeError && n === 0 } })()"),
        Value::Bool(true)
    );
    // A missing export name is a TypeError too.
    assert_eq!(
        js("(() => { try { new ShadowRealm().importValue('x'); return false } \
              catch (e) { return e instanceof TypeError } })()"),
        Value::Bool(true)
    );
}

#[test]
fn import_value_answers_a_promise() {
    assert_eq!(
        js("const p = new ShadowRealm().importValue('x', 'y'); p instanceof Promise"),
        Value::Bool(true),
        "importValue always answers a Promise"
    );
}

#[test]
fn wrapped_functions_carry_name_and_length() {
    assert_eq!(
        js("const r = new ShadowRealm(); \
           const w = r.evaluate('function fn(foo, bar) {} fn'); \
           [w.name, w.length].join('|')"),
        Value::String("fn|2".into())
    );
    assert_eq!(
        js("const r = new ShadowRealm(); \
           const w = r.evaluate('function fn() {} fn'); \
           const d = Object.getOwnPropertyDescriptor(w, 'length'); \
           [d.value, d.writable, d.enumerable, d.configurable].join(',')"),
        Value::String("0,false,false,true".into())
    );
    assert_eq!(
        js("const r = new ShadowRealm(); \
           const w = r.evaluate('function fn() {} fn'); \
           const d = Object.getOwnPropertyDescriptor(w, 'name'); \
           [d.value, d.writable, d.enumerable, d.configurable].join(',')"),
        Value::String("fn,false,false,true".into())
    );
    // CopyNameAndLength reads the target's own accessors.
    assert_eq!(
        js("const r = new ShadowRealm(); \
           const w = r.evaluate('function fn() {} \
             Object.defineProperty(fn, \"name\", { get: () => \"bar\", configurable: true }); fn'); \
           w.name"),
        Value::String("bar".into())
    );
    // A throwing accessor becomes a TypeError from evaluate.
    assert_eq!(
        js("const r = new ShadowRealm(); \
           (() => { try { r.evaluate('function fn() {} \
             Object.defineProperty(fn, \"name\", { get() { throw new Error() }, configurable: true }); fn'); \
             return false } catch (e) { return e instanceof TypeError } })()"),
        Value::Bool(true)
    );
    assert_eq!(
        js("const r = new ShadowRealm(); \
           (() => { try { r.evaluate('function fn() {} \
             Object.defineProperty(fn, \"length\", { get() { throw new Error() }, configurable: true }); fn'); \
             return false } catch (e) { return e instanceof TypeError } })()"),
        Value::Bool(true)
    );
}

#[test]
fn wrapped_functions_share_no_properties() {
    assert_eq!(
        js("const r = new ShadowRealm(); \
           const w = r.evaluate('function fn() { return fn.secret } fn.secret = \"confidential\"; fn'); \
           [String(w.secret), w()].join('|')"),
        Value::String("undefined|confidential".into())
    );
    // A fresh wrapping on every evaluation, and no own properties shared.
    assert_eq!(
        js("const r = new ShadowRealm(); \
           r.evaluate('function fn() { return 42 }'); \
           const x = r.evaluate('fn'), y = r.evaluate('fn'); \
           [typeof x, x(), String(x.x), Object.prototype.hasOwnProperty.call(x, 'x'), x !== y].join('|')"),
        Value::String("function|42|undefined|false|true".into())
    );
}

#[test]
fn wrapped_functions_call_across_the_boundary() {
    assert_eq!(
        js("const r = new ShadowRealm(); \
           const blue = (x, y) => x + y; \
           const red = r.evaluate('0, (blue, a, b, c) => blue(a, b) * c'); \
           red(blue, 2, 3, 4)"),
        Value::Int(20),
        "arguments are wrapped into the inner realm"
    );
    assert_eq!(
        js("const r = new ShadowRealm(); \
           const f = r.evaluate('function fn() { return 42 } fn'); f()"),
        Value::Int(42)
    );
    assert_eq!(
        js("const r = new ShadowRealm(); \
           const f = r.evaluate('x => x * 2'); f(7)"),
        Value::Int(14)
    );
    // A proxied callable in the inner realm.
    assert_eq!(
        js("const r = new ShadowRealm(); \
           const p = r.evaluate('function fn() { return 42 } \
             globalThis.pFn = new Proxy(fn, { apply() { pFn.used = 1; return 39 } }); pFn'); \
           [typeof p, String(r.evaluate('pFn.used')), p(), String(r.evaluate('pFn.used'))].join('|')"),
        Value::String("function|undefined|39|1".into())
    );
    // Wrapped functions can themselves be proxied by the caller.
    assert_eq!(
        js("const r = new ShadowRealm(); \
           const f = r.evaluate('function fn() { return 42 } fn'); \
           (new Proxy(f, {}))()"),
        Value::Int(42)
    );
}

#[test]
fn wrapped_functions_observe_their_own_scopes() {
    assert_eq!(
        js("const r = new ShadowRealm(); let seen; \
           function blue(x) { seen = x; return seen } \
           const red = r.evaluate('var myValue = \"red\"; 0, function (cb) { cb(42); return myValue }'); \
           [red(blue), seen].join('|')"),
        Value::String("red|42".into()),
        "the inner function keeps its own realm's scope"
    );
}

#[test]
fn wrapped_functions_reject_non_primitive_arguments_and_returns() {
    assert_eq!(
        js("const r = new ShadowRealm(); \
           const f = r.evaluate('function fn(a) { return a } fn'); \
           (() => { try { f({}); return false } catch (e) { return e instanceof TypeError } })()"),
        Value::Bool(true)
    );
    assert_eq!(
        js("const r = new ShadowRealm(); \
           const f = r.evaluate('function fn() { return {} } fn'); \
           (() => { try { f(); return false } catch (e) { return e instanceof TypeError } })()"),
        Value::Bool(true)
    );
}

#[test]
fn wrapped_functions_are_not_constructors() {
    assert_eq!(
        js("const r = new ShadowRealm(); \
           const f = r.evaluate('function fn() {} fn'); \
           (() => { try { new f(); return false } catch (e) { return e instanceof TypeError } })()"),
        Value::Bool(true)
    );
}

#[test]
fn a_revoked_proxy_target_is_a_typeerror() {
    assert_eq!(
        js("const r = new ShadowRealm(); \
           const f = r.evaluate('globalThis.revocable = Proxy.revocable(() => {}, {}); revocable.proxy'); \
           r.evaluate('revocable.revoke()'); \
           (() => { try { f(); return false } catch (e) { return e instanceof TypeError } })()"),
        Value::Bool(true)
    );
}

#[test]
fn shadowrealm_constructor_is_not_callable_without_new() {
    assert_eq!(
        js("(() => { try { ShadowRealm(); return false } catch (e) { return e instanceof TypeError } })()"),
        Value::Bool(true)
    );
}

#[test]
fn vm_and_generic_paths_agree() {
    both("const r = new ShadowRealm(); \
          [r.evaluate('1+1'), typeof r.evaluate('function f(){} f'), \
           r.evaluate('Symbol.for(\"z\")') === Symbol.for('z')].join('|')");
    both("const r = new ShadowRealm(); \
          const f = r.evaluate('x => x + 1'); \
          [f(1), f(41)].join('|')");
}