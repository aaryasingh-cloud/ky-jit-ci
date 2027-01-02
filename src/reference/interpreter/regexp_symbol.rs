//! `RegExp.prototype[Symbol.match]` / `[Symbol.search]` per ES 22.2.5.
//!
//! Both operations go through the abstract `RegExpExec`, which honours a
//! user-supplied `exec` on the receiver (the observable behaviour the
//! test262 `exec-invocation` / `cstm-exec-*` cases check). `@@match` loops
//! for the `g` flag; `@@search` saves and restores `lastIndex`.
use super::{
    symbol_key, well_known_symbol, Interpreter, Value,
};

impl Interpreter {
    /// The builtin `RegExp.prototype.exec`, identified by its dispatch tag.
    /// A script-installed `exec` is a `Closure`/`BoundFunction` and never
    /// matches, so the tag is an exact test for "the builtin will run".
    fn is_builtin_regexp_exec(v: &Value) -> bool {
        matches!(v, Value::BuiltinMethod { method, .. } if method == "RegExp.exec")
    }

    /// ES 22.2.5.2.1 step 5 / `RegExp.prototype.test`: the boolean-only
    /// companion of `regexp_exec_abstract`.
    ///
    /// Every observable step is preserved — the `Get(R, "exec")` (a getter, a
    /// Proxy trap, or a subclass prototype still runs), a user-supplied
    /// `exec` is still called and still type-checked, and the `lastIndex`
    /// protocol plus the Annex B legacy statics still update. Only the
    /// `{value, done}` match array is skipped, because `test` consumes just
    /// the boolean. Materialising it cost ~10 allocations per call —
    /// including a clone of the whole subject string for `input` — which
    /// dominated every `test`: the 219 test262 `property-escapes/generated`
    /// cases each run ~1.1M `test` calls and timed out at the 10s harness
    /// limit.
    pub(crate) fn regexp_test_abstract(
        &mut self,
        rx: &Value,
        s: &str,
    ) -> Result<bool, String> {
        let exec = self.get_prop(rx.clone(), Value::String("exec".into()))?;
        if self.is_callable(&exec) && !Self::is_builtin_regexp_exec(&exec) {
            let result =
                self.call_scoped(exec, vec![Value::String(s.to_string().into())], Some(rx.clone()))?;
            // ES 22.2.5.2.1 step 5.c: a custom `exec` returning anything that
            // is neither Object nor Null is a TypeError (exec-return-type-invalid).
            if !matches!(result,Value::Null)&&!self.property_is_object(&result) {
                return Err("TypeError: RegExp exec returned a non-object value".into());
            }
            return Ok(!matches!(result,Value::Null));
        }
        // RegExpBuiltinExec, boolean-only: same `lastIndex` read/write and
        // same legacy-statics update as `regexp_exec`, no match array.
        self.regexp_test_bool(rx, s, true)
    }

    /// ES 22.2.3.3 `RegExpExec ( R, S )`: call `R.exec` when it is callable,
    /// otherwise fall back to the builtin `RegExpBuiltinExec`.
    pub(crate) fn regexp_exec_abstract(
        &mut self,
        rx: &Value,
        s: &str,
    ) -> Result<Value, String> {
        self.regexp_exec_abstract_value(rx,&Value::String(s.to_owned().into()))
    }
    pub(super) fn regexp_exec_abstract_value(&mut self,rx:&Value,s:&Value)->Result<Value,String>{
        let exec = self.get_prop(rx.clone(), Value::String("exec".into()))?;
        if self.is_callable(&exec) {
            // Fast path: when `exec` is the builtin `RegExp.prototype.exec`
            // and the receiver is a real RegExp, run `RegExpBuiltinExec`
            // directly instead of re-entering the generic call machinery. The
            // builtin only performs ToString on its argument (already a string
            // here) and then the exact `regexp_exec` / `regexp_exec_units`
            // algorithm the fallback below runs, so the observable result is
            // identical — but @@replace / @@match / @@search / @@split all
            // funnel through here, and skipping the scope setup, argument
            // boxing and re-coercion is what keeps their builtin-exec loops
            // under the harness timeout. `RegExp.test` already takes this path
            // (see the `RegProto.test` arm). A script-installed `exec` is a
            // Closure/BoundFunction and never matches
            // `is_builtin_regexp_exec`, so custom-exec observability is
            // untouched; the RegExp-shape guard keeps a non-RegExp receiver
            // that merely borrows the builtin on the original call path.
            if Self::is_builtin_regexp_exec(&exec)
                && matches!(rx, Value::Object(o) if self.shape_name(*o).as_deref() == Some("RegExp"))
            {
                return Ok(match s {
                    Value::String(st) => match self.regexp_exec(rx, st, true)? {
                        Some(v) => v,
                        None => Value::Null,
                    },
                    Value::Utf16String(u) => match self.regexp_exec_units(rx, u, true, true)? {
                        Some(v) => v,
                        None => Value::Null,
                    },
                    _ => return Err("TypeError: invalid RegExp subject".into()),
                });
            }
            let result =
                self.call_scoped(exec, vec![s.clone()], Some(rx.clone()))?;
            // ES 22.2.5.2.1 step 5.c: a custom `exec` returning anything that
            // is neither Object nor Null is a TypeError (exec-return-type-invalid).
            if !matches!(result,Value::Null)&&!self.property_is_object(&result) {
                return Err("TypeError: RegExp exec returned a non-object value".into());
            }
            return Ok(result);
        }
        // RegExpBuiltinExec: with `advance` set, `regexp_exec` reads lastIndex
        // (ToLength), matches from it for global/sticky, writes the end index
        // back on success and 0 on failure — the exact-end lastIndex protocol.
        match match s {Value::String(s)=>self.regexp_exec(rx,s,true)?,Value::Utf16String(u)=>self.regexp_exec_units(rx,u,true,true)?,_=>return Err("TypeError: invalid RegExp subject".into())} {
            Some(v) => Ok(v),
            None => Ok(Value::Null),
        }
    }

    /// The internal [[OriginalFlags]] of a RegExp-shaped object, read from the
    /// slot directly (no observable Get). `None` for non-RegExp receivers.
    pub(super) fn internal_regexp_flags(&self, rx: &Value) -> Option<String> {
        if let Value::Object(o) = rx {
            if self.shape_name(*o).as_deref() == Some("RegExp") {
                if let Some(Value::String(fl)) = self.heap.get(*o).fields.get(1) {
                    return Some(fl.to_string());
                }
            }
        }
        None
    }

    /// AdvanceStringIndex(S, thisIndex, fullUnicode) in UTF-16 units, then
    /// write the result back to `lastIndex` with the Throw variant of Set.
    /// Used by the empty-match step of @@match / @@matchAll / @@replace.
    /// ES: thisIndex = ToLength(Get(rx, "lastIndex")) — the receiver's own
    /// lastIndex (a custom exec may have moved it), NOT result.index
    /// (coerce-lastindex: a 2^54-coercible lastIndex must clamp to 2^53).
    pub(super) fn advance_last_index_past_empty(
        &mut self,
        rx: &Value,
        s: &str,
        full_unicode: bool,
    ) -> Result<(), String> {
        self.advance_last_index_units(rx,&s.encode_utf16().collect::<Vec<_>>(),full_unicode)
    }
    pub(super) fn advance_last_index_units(&mut self,rx:&Value,utf16:&[u16],full_unicode:bool)->Result<(),String>{
        // One `lastIndex` read per empty match. When the receiver provably owns
        // a plain writable data slot (`regexp_last_index_slot`: real RegExp
        // shape, no accessor, no dictionary-mode override), that slot holds the
        // value the observable `Get` would answer, so the property walk is
        // skipped; every other receiver keeps the observable `Get`.
        let li = match self.regexp_last_index_data(rx) {
            Some(v) => v,
            None => self.get_prop(rx.clone(), Value::String("lastIndex".into()))?,
        };
        let n = self.to_length(&li)?;
        // ToLength already clamped to [0, 2^53-1]; AdvanceStringIndex returns
        // index+1 (or index+2 across a surrogate pair) WITHOUT clamping to
        // the string length — coerce-lastindex expects 2^53 back.
        let next=crate::runtime::regexp_protocol::advance_string_index(utf16,n as u64,full_unicode)?;
        self.regexp_set_last_index_fast(rx,next as f64)
    }

    /// ES 22.2.5.x: every RegExp Symbol method writes `lastIndex` with the
    /// *Throw* variant of Set. Ordinary assignment (`set_prop`) silently
    /// ignores a non-writable property — correct sloppy-mode semantics — so
    /// these sites need the strict form: after
    /// `Object.defineProperty(r, 'lastIndex', {writable: false})` the write
    /// must raise a TypeError instead of vanishing.
    pub(crate) fn regexp_set_last_index(&mut self, rx: &Value, v: Value) -> Result<(), String> {
        // Ordinary [[Set]] performs inherited setters, proxies and
        // receiver checks; an attribute test alone cannot implement Set.
        if !self.property_set_receiver(rx.clone(), Value::String("lastIndex".into()), v, rx.clone())? {
            return Err("TypeError: Cannot assign to read only property 'lastIndex' of object".into());
        }
        Ok(())
    }

    /// The `lastIndex` field index when a `[[Set]]` on this receiver could do
    /// nothing but write that one slot.
    ///
    /// Ordinary [[Set]] on an object with an own *writable data* property
    /// named `lastIndex` writes exactly that slot and returns true: a
    /// prototype setter is consulted only when the receiver has no own
    /// property, and a non-writable or accessor own property is the only
    /// other way the write can be observed or refused. So the checks below —
    /// real RegExp shape, own plain data field, writable, and no
    /// dictionary-mode override in `array_named` — are precisely the
    /// precondition for writing the slot directly. `None` sends the caller
    /// back to the full observable `[[Set]]`.
    pub(crate) fn regexp_last_index_slot(&self, re: &Value) -> Option<usize> {
        let Value::Object(o) = re else { return None };
        let o = *o;
        if !self.shape_name_is(o, "RegExp") {
            return None;
        }
        let (idx, is_accessor) = {
            let data = self.heap.get(o);
            let shape = self.heap.get_shape(data.shape_id)?;
            Self::shape_field_or_accessor(&shape.field_names, "lastIndex")?
        };
        if is_accessor {
            return None;
        }
        // A redefined or deleted `lastIndex` keeps its shape entry but moves
        // the real descriptor into `array_named`; the shape alone would then
        // still report a plain field that no longer exists.
        if let Some(m) = self.array_named.get(&o.0) {
            if m.keys().any(|k| {
                k.as_str() == "lastIndex"
                    || k.strip_prefix("«get»") == Some("lastIndex")
                    || k.strip_prefix("«set»") == Some("lastIndex")
            }) {
                return None;
            }
        }
        if !self
            .property_attrs
            .get(&(o.0, "lastIndex".to_owned()))
            .map(|a| a.0)
            .unwrap_or(true)
        {
            return None;
        }
        Some(idx)
    }

    /// `Set(R, "lastIndex", v)` through the slot when
    /// `regexp_last_index_slot` proves a `[[Set]]` could write nothing else,
    /// and through the full observable `[[Set]]` otherwise.
    ///
    /// This is the write every builtin exec performs once per match, and the
    /// generic `[[Set]]` — descriptor lookup, prototype walk, receiver and
    /// attribute checks — was the single largest cost in every global exec
    /// loop (`@@replace`, `@@match`, `exec`, `test`).
    pub(crate) fn regexp_set_last_index_fast(&mut self, re: &Value, v: f64) -> Result<(), String> {
        if let Some(idx) = self.regexp_last_index_slot(re) {
            if let Value::Object(o) = re {
                let o = *o;
                if let Some(slot) = self.heap.get_mut(o).fields.get_mut(idx) {
                    *slot = Value::Number(v);
                    return Ok(());
                }
            }
        }
        self.regexp_set_last_index(re, Value::Number(v))
    }

    /// `Some(true)` when `v` is the empty string, `Some(false)` when it is a
    /// non-empty string, `None` when it is not a string.
    ///
    /// The empty-match step of `@@match` / `@@matchAll` asks this once per
    /// match, and `string_units()` answered it by encoding the whole match to
    /// UTF-16. `len_units` is the code-unit length the test actually wants and
    /// is O(1) for every string representation (it never flattens a rope).
    fn value_is_empty_string(v: &Value) -> Option<bool> {
        match v {
            Value::String(s) => Some(s.len_units() == 0),
            Value::Utf16String(u) => Some(u.is_empty()),
            _ => None,
        }
    }

    /// The `lastIndex` value read straight from the slot
    /// `regexp_last_index_slot` proved is the only place an observable `Get`
    /// could find it, or `None` to keep the full `[[Get]]`.
    fn regexp_last_index_data(&self, rx: &Value) -> Option<Value> {
        let idx = self.regexp_last_index_slot(rx)?;
        match rx {
            Value::Object(o) => self.heap.get(*o).fields.get(idx).cloned(),
            _ => None,
        }
    }

    /// `advance_last_index_units` for a subject that is still a `Value`.
    ///
    /// `AdvanceStringIndex` consults the subject only to detect a surrogate
    /// pair, and only when `fullUnicode` is set — for every other regexp the
    /// answer is `thisIndex + 1`. Encoding the subject first therefore made a
    /// per-match step O(subject length) for no information at all.
    pub(super) fn advance_last_index_value(&mut self, rx:&Value, s:&Value, full_unicode:bool) -> Result<(),String> {
        // The subject is always a string here (`@@match`/`@@matchAll` convert
        // it once); keep that a hard precondition even on the path that does
        // not read it.
        if !matches!(s, Value::String(_) | Value::Utf16String(_)) {
            return Err("TypeError: invalid subject".into());
        }
        if !full_unicode {
            return self.advance_last_index_units(rx, &[], false);
        }
        let units = s.string_units().ok_or("TypeError: invalid subject")?;
        self.advance_last_index_units(rx, &units, true)
    }

    /// `RegExp.prototype[Symbol.match] ( string )`.
    pub(crate) fn regexp_symbol_match(&mut self, rx: Value, s: &Value) -> Result<Value, String> {
        if !self.property_is_object(&rx) {
            return Err("TypeError: RegExp.prototype[Symbol.match] requires an object".into());
        }
        let flags_value=self.get_prop(rx.clone(),Value::String("flags".into()))?;
        let flags=self.to_string_units(&flags_value)?;
        if !flags.contains(&103){return self.regexp_exec_abstract_value(&rx,s);}
        let full_unicode=flags.contains(&117)||flags.contains(&118);
        self.regexp_set_last_index_fast(&rx, 0.0)?;
        // Per-match driver. The subject's UTF-16 view is needed only by the
        // surrogate-pair step of an empty match under `u`/`v`, so it is built at
        // most once per call and never at all for a non-unicode regexp; the old
        // shape re-encoded the whole subject — a fresh `Vec<u16>` of it — on
        // every empty match, i.e. O(len) work per match.
        let mut units: Option<Vec<u16>> = None;
        let mut out: Vec<Value> = Vec::new();
        loop {
            let result = self.regexp_exec_abstract_value(&rx, s)?;
            if matches!(result, Value::Null) {
                return if out.is_empty() { Ok(Value::Null) } else { Ok(self.make_array(out)) };
            }
            let m0 = self.get_prop(result.clone(), Value::String("0".into()))?;
            let m = self.to_string_value(&m0)?;
            if Self::value_is_empty_string(&m) == Some(true) {
                if full_unicode && units.is_none() {
                    units = Some(s.string_units().ok_or("TypeError: invalid subject")?);
                }
                match units.as_ref() {
                    Some(u) => self.advance_last_index_units(&rx, u, full_unicode)?,
                    None => self.advance_last_index_value(&rx, s, full_unicode)?,
                }
            }
            // No cap: @@match collects until exec returns null, and the number
            // of matches is the guest's business — node has no ceiling. An
            // `exec` that never returns null spins in node too (a hang, not a
            // divergence). Matches the VM path, which dropped the same cap.
            out.push(m);
        }
    }

    /// `RegExp.prototype[Symbol.matchAll] ( string )` (ES 22.2.5.7): builds a
    /// fresh matcher via the species constructor, caches `lastIndex` onto it
    /// once (ToLength + Throw Set), then iterates RegExpExec results.
    ///
    /// The method always constructs the matcher — even for a receiver that is
    /// not a RegExp — so `IsRegExp` is *not* consulted separately here. That
    /// construction is what makes a `toString`-throwing receiver observable
    /// (`regexpcreate-this-throws`), and it is why the observable order is
    /// `ToString(string)` → species → `flags` → construct → `lastIndex`.
    pub(crate) fn regexp_symbol_match_all(
        &mut self,
        rx: Value,
        string: &Value,
    ) -> Result<Value, String> {
        if !self.property_is_object(&rx) {
            return Err(
                "TypeError: RegExp.prototype[Symbol.matchAll] requires an object receiver".into(),
            );
        }
        // 3. ToString(string) — before any property read on R.
        let s = self.to_string_value(string)?;
        // 4. matcher = Construct(SpeciesConstructor(R, %RegExp%), « R, flags »).
        let ctor = self.species_constructor(&rx, "RegExp")?;
        let flags_v = self.get_prop(rx.clone(), Value::String("flags".into()))?;
        let flags = self.js_string_conversion(&flags_v)?;
        let matcher = self.construct_value(ctor, vec![rx.clone(), Value::String(flags.clone().into())])?;
        // Cache lastIndex on the matcher exactly once (this-lastindex-cached).
        let li = self.get_prop(rx.clone(), Value::String("lastIndex".into()))?;
        let last_index = self.to_length(&li)?;
        // The matcher was just constructed by the species constructor, so its
        // `lastIndex` is the constructor's own writable data slot unless the
        // species built something exotic — `regexp_set_last_index_fast`
        // proves that per call and falls back to the observable [[Set]].
        self.regexp_set_last_index_fast(&matcher, last_index)?;
        // ES 22.2.5.8 steps 9-10: global/fullUnicode come from the *flags
        // string of R* (step 5), not from the species-built matcher —
        // species-constructor.js: R=/\d/u with a species returning /\w/g
        // yields a single (non-global) match.
        let global = flags.contains('g');
        let full_unicode = flags.contains('u') || flags.contains('v');
        // The matcher is constructed eagerly, but no exec or result
        // access is allowed until next(). Keep its state in private slots.
        let shape=self.heap.create_shape("RegExpStringIterator".into(),
            ["matcher","string","global","unicode","done"].iter().map(|k|format!("«reiter»{k}")).collect(),
            vec![],0,crate::ir::types::ElemKind::PackedObject);
        let o=self.heap.allocate(shape,5);
        self.heap.get_mut(o).fields=vec![matcher,s,Value::Bool(global),Value::Bool(full_unicode),Value::Bool(false)];
        let proto=self.iterator_kind_proto("RegExpStringIterator");
        crate::vm::helpers::set_proto_link(self.heap.get_mut(o),Some(proto));
        Ok(Value::Object(o))
    }

    pub(super) fn regexp_iterator_next(&mut self,receiver:Value)->Result<Value,String>{
        let Value::Object(o)=receiver else{return Err("TypeError: incompatible RegExp String Iterator receiver".into());};
        if self.shape_name(o).as_deref()!=Some("RegExpStringIterator"){
            return Err("TypeError: incompatible RegExp String Iterator receiver".into());
        }
        let f=&self.heap.get(o).fields;
        if f[4]==Value::Bool(true){
            return Ok(self.make_object_value(vec![("value".into(),Value::Undefined),("done".into(),Value::Bool(true))]));
        }
        let matcher=f[0].clone();let source=f[1].clone();
        let global=f[2]==Value::Bool(true);let unicode=f[3]==Value::Bool(true);
        let result=self.regexp_exec_abstract_value(&matcher,&source)?;
        if matches!(result,Value::Null){
            self.heap.get_mut(o).fields[4]=Value::Bool(true);
            return Ok(self.make_object_value(vec![("value".into(),Value::Undefined),("done".into(),Value::Bool(true))]));
        }
        if global{
            let full=self.get_prop(result.clone(),Value::String("0".into()))?;
            let full=self.to_string_value(&full)?;
            if Self::value_is_empty_string(&full)==Some(true){
                self.advance_last_index_value(&matcher,&source,unicode)?;
            }
        }else{self.heap.get_mut(o).fields[4]=Value::Bool(true);}
        Ok(self.make_object_value(vec![("value".into(),result),("done".into(),Value::Bool(false))]))
    }

    /// `RegExp.prototype[Symbol.search] ( string )`.
    pub(crate) fn regexp_symbol_search(&mut self, rx: Value, s: &Value) -> Result<Value, String> {
        if !self.property_is_object(&rx) {
            return Err("TypeError: RegExp.prototype[Symbol.search] requires an object".into());
        }
        let previous = self.get_prop(rx.clone(), Value::String("lastIndex".into()))?;
        let same_zero = match &previous {
            Value::Number(n) | Value::Float(n) => *n == 0.0 && n.is_sign_positive(),
            Value::Int(i) => *i == 0,
            _ => false,
        };
        if !same_zero {
            self.regexp_set_last_index(&rx, Value::Number(0.0))?;
        }
        let result = self.regexp_exec_abstract_value(&rx, s)?;
        let current = self.get_prop(rx.clone(), Value::String("lastIndex".into()))?;
        if !self.same_value(&current, &previous) {
            self.regexp_set_last_index(&rx, previous)?;
        }
        if matches!(result, Value::Null) {
            return Ok(Value::Number(-1.0));
        }
        self.get_prop(result, Value::String("index".into()))
    }
}