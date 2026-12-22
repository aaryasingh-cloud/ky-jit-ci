//! Regression: installing the genuine Object.prototype in the prototype
//! chain must not shadow Temporal.prototype's own toString/valueOf methods.
//! Keep methods on the materialized Temporal prototype (shared semantic table)
//! rather than re-creating virtual instance methods or bypassing property Get.
use jx_ir::runtime::value::Value;
use jx_ir::vm::source::run_source;

#[test]
fn temporal_method_identity_and_ordinary_overrides() {
    let src = r#"
        const instant = new Temporal.Instant(0n);
        const duration = new Temporal.Duration(0,0,0,0,0,0,1);
        const p = Temporal.Instant.prototype;
        const d = Object.getOwnPropertyDescriptor(p, 'toString');
        if (!d || d.value !== p.toString || !d.writable || d.enumerable || !d.configurable)
            return false;
        if (Object.getPrototypeOf(p) !== Object.prototype)
            return false;
        if (instant.toString !== p.toString)
            return false;
        if (instant.toString() !== '1970-01-01T00:00:00Z')
            return false;
        if (duration.toString() !== 'PT1S')
            return false;
        let invoked = 0;
        const old = p.toString;
        p.toString = function() { invoked++; return 'patched'; };
        if (instant.toString() !== 'patched' || invoked !== 1)
            return false;
        p.toString = old;
        if (instant.toString() !== '1970-01-01T00:00:00Z')
            return false;
        let typeError = false;
        try { instant.valueOf(); } catch (e) { typeError = e instanceof TypeError; }
        return typeError;
    "#;
    assert_eq!(run_source(src).unwrap(), Value::Bool(true));
}

#[test]
fn temporal_detached_prototype_methods_bind_dynamic_this() {
    let src = r#"
        const i = new Temporal.Instant(0n);
        const detached = Temporal.Instant.prototype.toString;
        if (detached !== i.toString) return false;
        const expected = '1970-01-01T00:00:00Z';
        if (detached.call(i) !== expected) return false;
        if (detached.apply(i, []) !== expected) return false;
        if (Reflect.apply(detached, i, []) !== expected) return false;
        for (const invalid of [{}, null, undefined, new Temporal.Duration()]) {
            let rejected = false;
            try { detached.call(invalid); } catch (e) { rejected = e instanceof TypeError; }
            if (!rejected) return false;
        }
        return true;
    "#;
    assert_eq!(run_source(src).unwrap(), Value::Bool(true));
}
