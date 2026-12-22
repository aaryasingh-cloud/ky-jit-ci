//! `RegExp.prototype[Symbol.split] ( string, limit )` per ES 22.2.5.13.
//!
//! The previous implementation forwarded to `String.prototype.split` with the
//! regexp as separator, which silently dropped the `limit` argument, never
//! consulted `Symbol.species`, and never coerced `lastIndex`. Those are all
//! observable (test262's `species-ctor-*` and `str-coerce-lastindex` cases), so
//! the spec algorithm is implemented directly here.
//!
//! All indices and slices follow ECMAScript UTF-16 code units. The original
//! string value is passed losslessly to user-defined exec methods.
use super::{well_known_symbol, Interpreter, Value, ARRAY_ELEM_CAP};
fn advance_index(s:&[u16],i:usize,unicode:bool)->usize{
    if unicode&&i+1<s.len()&&(0xd800..=0xdbff).contains(&s[i])
        &&(0xdc00..=0xdfff).contains(&s[i+1]){i+2}else{i+1}
}

impl Interpreter {
    /// `RegExp.prototype[Symbol.split]`.
    pub(crate) fn regexp_symbol_split(
        &mut self,
        rx: Value,
        string: &Value,
        limit: &Value,
    ) -> Result<Value, String> {
        // 2. If rx is not an Object, throw a TypeError.
        if !self.property_is_object(&rx) {
            return Err(
                "TypeError: RegExp.prototype[Symbol.split] requires an object receiver".into(),
            );
        }
        // 3. ToString(string).
        let s=self.to_string_value(string)?;
        let units=s.string_units().ok_or("TypeError: invalid RegExp split string")?;
        let size=units.len();

        // 4. SpeciesConstructor(rx, %RegExp%).
        let ctor = self.species_constructor(&rx, "RegExp")?;
        // 5. flags = ToString(Get(rx, "flags")).
        let flags_v = self.get_prop(rx.clone(), Value::String("flags".into()))?;
        let mut flags=self.to_string_units(&flags_v)?;
        let unicode=flags.contains(&(b'u' as u16))||flags.contains(&(b'v' as u16));
        if !flags.contains(&(b'y' as u16)){flags.push(b'y' as u16);}
        let new_flags=Value::from_utf16_units(flags);
        // 8. splitter = Construct(C, « rx, newFlags »).
        let splitter =
            self.construct_value(ctor, vec![rx.clone(), new_flags])?;

        // 9-10. A = [], lengthA = 0.
        let mut out: Vec<Value> = Vec::new();
        // 11. lim.
        // ES ToUint32, not ToLength: negative and overflowing numbers
        // wrap modulo 2^32; fractions truncate toward zero.
        let lim = if matches!(limit, Value::Undefined) {
            u32::MAX
        } else {
            let n = self.ta_to_number(limit)?;
            if !n.is_finite() || n == 0.0 {
                0
            } else {
                n.trunc().rem_euclid(4_294_967_296.0) as u32
            }
        };
        let lim = lim as usize;
        // 13. If lim = 0, return A.
        if lim == 0 {
            return Ok(self.make_array(out));
        }
        // 14. If size = 0, a single exec decides between A and [S].
        if size == 0 {
            let z = self.regexp_exec_abstract_value(&splitter, &s)?;
            if !matches!(z, Value::Null) {
                return Ok(self.make_array(out));
            }
            out.push(s);
            return Ok(self.make_array(out));
        }
        // 15. p = q = 0.
        let mut p = 0usize;
        let mut q = 0usize;
        // 16. Repeat, while q < size.
        while q < size {
            // a. Set(splitter, "lastIndex", q, true).
            self.regexp_set_last_index_fast(&splitter, q as f64)?;
            // b. z = RegExpExec(splitter, S).
            let z = self.regexp_exec_abstract_value(&splitter, &s)?;
            if matches!(z, Value::Null) {
                // c. No match: advance one position.
                q = advance_index(&units,q,unicode);
                continue;
            }
            // d.i-ii. e = min(ToLength(Get(splitter, "lastIndex")), size).
            let li = self.get_prop(splitter.clone(), Value::String("lastIndex".into()))?;
            let mut e = self.to_length(&li)? as usize;
            if e > size {
                e = size;
            }
            // d.iii. An empty match at p advances instead of emitting.
            if e == p {
                q = advance_index(&units,q,unicode);
                continue;
            }
            // d.iv.1-3. Emit the chunk before the match.
            if out.len()>=ARRAY_ELEM_CAP{return Err("RangeError: RegExp split result limit".into());}
            out.push(Value::from_utf16_units(units[p..q].to_vec()));
            // d.iv.4. lengthA = lim stops the split.
            if out.len() >= lim {
                return Ok(self.make_array(out));
            }
            // d.iv.5. p = e.
            p = e;
            // d.iv.6-7. numberOfCaptures = max(LengthOfArrayLike(z) - 1, 0).
            let len_v = self.get_prop(z.clone(), Value::String("length".into()))?;
            let n = self.to_length(&len_v)?;
            let captures = if n > 1.0 { (n - 1.0) as usize } else { 0 };
            // d.iv.8-9. Append each capture in order.
            for i in 1..=captures {
                if out.len()>=ARRAY_ELEM_CAP{return Err("RangeError: RegExp split result limit".into());}
                let cap = self.get_prop(z.clone(), Value::String(i.to_string().into()))?;
                out.push(cap);
                if out.len() >= lim {
                    return Ok(self.make_array(out));
                }
            }
            // d.iv.10. Resume scanning at the end of the match.
            q = p;
        }
        // 18. The trailing chunk.
        if out.len()>=ARRAY_ELEM_CAP{return Err("RangeError: RegExp split result limit".into());}
        out.push(Value::from_utf16_units(units[p..size].to_vec()));
        Ok(self.make_array(out))
    }

    /// `SpeciesConstructor(O, defaultConstructor)`: read `O.constructor`, and
    /// when it is an object its `@@species` (a non-constructor species is a
    /// TypeError). `null`/`undefined` species — or a non-object constructor —
    /// falls back to the builtin named by `default`.
    pub(super) fn species_constructor(&mut self, o: &Value, default: &str) -> Result<Value, String> {
        let ctor = self.get_prop(o.clone(), Value::String("constructor".into()))?;
        if !matches!(ctor, Value::Undefined) {
            // Functions are ECMAScript Objects even when represented as
            // Closure/BuiltinMethod, not as a heap Value::Object.
            if !self.property_is_object(&ctor) {
                return Err("TypeError: RegExp constructor property is not an object".into());
            }
            // Convert the symbol to JX's canonical field key: function own
            // symbol properties reside in fn_props/bm_props under this key.
            let species_id = well_known_symbol("species").unwrap_or(0);
            let species = self.get_prop(ctor, Value::Symbol(species_id))?;
            if !matches!(species, Value::Undefined | Value::Null) {
                if !self.is_constructible_value(&species) {
                    return Err("TypeError: RegExp Symbol.species is not a constructor".into());
                }
                return Ok(species);
            }
        }
        Ok(Value::BuiltinMethod {
            receiver: Box::new(Value::Null),
            method: default.to_string(),
        })
    }

    /// `ToLength(v)`: ToNumber, then clamp into `[0, 2^53 - 1]` with NaN and
    /// the two zeros mapping to 0 (ES 7.1.20).
    pub(super) fn to_length(&mut self, v: &Value) -> Result<f64, String> {
        let n = self.ta_to_number(v)?;
        if n.is_nan() || n <= 0.0 {
            return Ok(0.0);
        }
        Ok(n.trunc().min(9_007_199_254_740_991.0))
    }

}
