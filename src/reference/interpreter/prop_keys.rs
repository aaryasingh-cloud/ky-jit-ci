//! ToPropertyKey (ES §7.1.16) for the reference interpreter.
//!
//! Every property key is a String or a Symbol. Object-like keys go through
//! ToPrimitive (`o[{toString: () => "abc"}]` reads "abc"); primitives convert
//! directly: `o[undefined]` reads "undefined", `o[null]` reads "null",
//! `o[true]` reads "true". Numbers keep their fast-path `Value::Number` form
//! so array-index and string-character access keep working; Int/Float fold
//! into Number (same canonical key).
use super::{Interpreter, Value};

impl Interpreter {
    pub(crate) fn to_property_key(&mut self, key: Value) -> Result<Value, String> {
        Ok(match key {
            Value::Object(_) | Value::Closure { .. } | Value::BuiltinMethod { .. } => {
                if let Some(digits)=self.bigint_digits(&key) {
                    Value::String(digits.into())
                } else {
                    let primitive=self.to_primitive(key,false)?;
                    match primitive {
                        Value::Symbol(_) => primitive,
                        other => Value::String(self.key_to_string(other)?.into()),
                    }
                }
            }
            Value::Undefined => Value::String("undefined".into()),
            Value::Null => Value::String("null".into()),
            Value::Bool(b) => Value::String(if b { "true".into() } else { "false".into() }),
            Value::Int(i) => Value::Number(i as f64),
            Value::Float(f) => Value::Number(f),
            k => k,
        })
    }
}
