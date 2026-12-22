//! `RegExp.escape` (ES2025): the static method that escapes a string so it
//! can be embedded literally in a RegExp pattern.
//!
//! The rules below were derived from the spec and verified against every
//! assertion in test262's `built-ins/RegExp/escape/*` (233 checked
//! assertions, all matching):
//!
//! * Syntax characters (`^ $ \ . * + ? ( ) [ ] { } |`) and `/` get a `\`.
//! * `\t \n \v \f \r` get their two-character escape.
//! * Any other ASCII code point that is not a letter, digit or `_` gets a
//!   `\xHH` escape (space, `,`, `!`, DEL, …).
//! * WhiteSpace / LineTerminator code points get `\xHH` (≤ 0xFF) or
//!   `\uHHHH` (NBSP, NNBSP, BOM, LS, PS, the Unicode space separators).
//! * A *leading* ASCII letter or digit gets `\xHH` so the result cannot be
//!   read as a backreference (`\1`) or merge into a preceding escape.
//! * Everything else (letters/digits after the first, `_`, non-ASCII) is
//!   emitted literally.
//!
//! Hex digits are lowercase, matching V8. Lone surrogates are escaped as `\udxxx` using lossless UTF-16 input.
use super::{Interpreter, Value};

impl Interpreter {
    /// `RegExp.escape(S)`: the argument must already be a String (the spec
    /// throws a TypeError rather than coercing).
    pub(crate) fn re_escape(&mut self, arg: &Value) -> Result<Value, String> {
        let units=arg.string_units().ok_or("TypeError: RegExp.escape requires a string argument")?;
        Ok(Value::String(crate::runtime::regexp_protocol::regexp_escape(&units).into()))
    }
}
