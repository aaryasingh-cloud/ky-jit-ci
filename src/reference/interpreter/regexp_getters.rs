//! RegExp prototype accessor properties (`flags`, `source`, `global`,
//! `ignoreCase`, `multiline`, `dotAll`, `unicode`, `unicodeSets`, `sticky`,
//! `hasIndices`).
//!
//! Per spec these are accessor properties on `RegExp.prototype` with
//! `{get, set: undefined, enumerable: false, configurable: true}`. The getter
//! requires its `this` value to be an Object; for a non-RegExp object the
//! spec reads the corresponding own properties (coerced), which we approximate
//! by reading the same-named own property when present.
use super::{Interpreter, Value};

impl Interpreter {
    /// Dispatch a `RE.get <name>` builtin getter call.
    pub(crate) fn re_getter(&mut self, receiver: Value, name: &str) -> Result<Value, String> {
        // The getter needs an Object receiver (spec: RequireObjectCoercible
        // then a property read on it).
        if matches!(receiver, Value::Undefined | Value::Null) {
            return Err(format!(
                "TypeError: RegExp.prototype.{name} getter called on null or undefined"
            ));
        }
        // A BigInt primitive is not an Object receiver (in this engine BigInts
        // are heap objects, so probe the digits): `get flags.call(4n)` throws
        // (this-val-non-obj).
        if self.bigint_digits(&receiver).is_some() {
            return Err(format!(
                "TypeError: RegExp.prototype.{name} getter called on non-object receiver"
            ));
        }
        if name=="flags" {
            if !self.property_is_object(&receiver){return Err("TypeError: RegExp.flags requires object".into());}
            return self.re_flags_coerced(receiver);
        }
        if let Value::Object(o) = &receiver {
            let shape = self.shape_name(*o);
            if shape.as_deref() == Some("RegExp") {
                let f = self.heap.get(*o).fields.clone();
                let src = f.first().cloned().unwrap_or(Value::String(String::new().into()));
                let fl = match f.get(1) {
                    Some(Value::String(s)) => s.clone(),
                    _ => String::new().into(),
                };
                return crate::runtime::regexp_getters::slot_get(name,&src,&fl);
            }
            // `RegExp.prototype` itself has no [[OriginalSource]]/[[OriginalFlags]]
            // slot: the spec answers `"(?:)"` for `source`, `""` for `flags`,
            // and `undefined` for every boolean flag getter.
            if shape.as_deref() == Some("RegExpPrototype") {
                return crate::runtime::regexp_getters::prototype_get(name);
            }
            // `flags` is the one accessor that accepts *any* object receiver:
            // ES 22.2.5.5 reads each flag property with an ordinary `Get`
            // (so getters on the receiver or its prototype run, in spec order)
            // and keeps the flag when the value coerces to `true`. The other
            // accessors require the [[OriginalSource]]/[[OriginalFlags]] slot
            // and throw for a plain object.
            if name == "flags" {
                return self.re_flags_coerced(receiver);
            }
        }
        // Any other receiver has no [[OriginalSource]] slot and is not
        // `RegExp.prototype`, so the spec throws (ES 22.2.5.9 / .10 / …).
        Err(format!(
            "TypeError: RegExp.prototype.{name} getter called on non-RegExp object"
        ))
    }

    /// ES 22.2.5.5 `get RegExp.prototype.flags` for a receiver that is an
    /// Object but not a RegExp instance. Each value goes through `ToBoolean`,
    /// so `undefined` is dropped while `null`, `NaN`, `""`, `0`, `false` are
    /// falsy and `[]`/`{}`/`Symbol()` (truthy objects) are kept.
    ///
    /// Two orders matter and they differ, which is easy to get wrong (both
    /// pinned against node v22):
    ///   * the properties are *read* in the order `d g i m s u y v` —
    ///     `sticky` before `unicodeSets` (V8 appends the newer `unicodeSets`
    ///     read to the end of the older list), so a receiver with getters
    ///     observes them firing in that order (`get-order.js` asserts it);
    ///   * the resulting string is *built* in the canonical flag order
    ///     `d g i m s u v y`.
    /// So read into a slot array keyed by the canonical position and emit
    /// afterwards.
    fn re_flags_coerced(&mut self, receiver: Value) -> Result<Value, String> {
        let flags=crate::runtime::regexp_protocol::flags_with::<String>(|prop|{
            let observed=self.get_prop(receiver.clone(),Value::String(prop.into()))?;
            Ok(self.to_bool(observed))
        })?;
        Ok(Value::String(flags.into()))
    }
}
pub(crate) use crate::runtime::regexp_protocol::{validate_flags as canonical_regexp_flags, escape_regexp_source};
