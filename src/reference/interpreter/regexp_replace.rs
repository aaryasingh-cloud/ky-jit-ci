//! RegExp.prototype[Symbol.replace] built on the observable RegExpExec protocol.
//! All Get/Set/ToString/Call operations go through interpreter machinery.
//! The engine currently stores JS strings as Unicode scalar UTF-8 sequences;
//! offsets therefore retain the existing non-BMP/lone-surrogate limitation.
use super::{well_known_symbol, Interpreter, Value};
use crate::reference::ObjectRef;

// All offsets and substitutions are UTF-16 code units, including split
// surrogate pairs. Allocation failures become guest RangeErrors.
fn append_units(out:&mut Vec<u16>,text:&[u16])->Result<(),String>{
    if out.len().checked_add(text.len()).is_none_or(|n|n>536870911){return Err("RangeError: invalid string length".into());}
    out.try_reserve(text.len()).map_err(|_|"RangeError: string allocation failed".to_owned())?;
    out.extend_from_slice(text);Ok(())
}

impl Interpreter {
    /// Observe GetMethod(searchValue, Symbol.replace) before ToString(this).
    /// Called only for replace/replaceAll with an object searchValue.
    pub(crate) fn string_replace_dispatch_before_coercion(
        &mut self,
        original_this: &Value,
        search: &Value,
        replacement: &Value,
        replace_all: bool,
    ) -> Result<Option<Value>, String> {
        if matches!(original_this, Value::Undefined | Value::Null) {
            return Err("TypeError: String replacement on null or undefined".into());
        }
        // Fast path: a real RegExp served by the builtin `@@match` and
        // `@@replace`. The two symbol Gets below are the most expensive part
        // of a `str.replace(re, s)` call — each one walks the prototype chain
        // and builds a `BuiltinMethod` (a `Box` plus a `format!`) — and
        // neither is observable when nothing on the chain shadows the key.
        // Every guard failure falls through to the fully observable path, so
        // a patched `RegExp.prototype[Symbol.replace]`, a subclass, a Proxy
        // and a RegExp-like receiver all keep their exact behaviour.
        if let Value::Object(o) = search {
            if self.shape_name_is(*o, "RegExp")
                && !self.regexp_subclasses.contains(&o.0)
                && {
                    // The two symbol keys are `String`s; borrow them so the
                    // batch walk sees `&[&str]` exactly as the per-key form did.
                    let sym_match = super::symbol_key(well_known_symbol("match").unwrap_or(0));
                    let sym_replace =
                        super::symbol_key(well_known_symbol("replace").unwrap_or(0));
                    self.regexp_keys_unshadowed(
                        *o,
                        &[sym_match.as_str(), sym_replace.as_str()],
                    )
                }
                && (!replace_all
                    || (!self.regexp_key_shadowed(*o, "flags")
                        && self
                            .internal_regexp_flags(search)
                            .is_some_and(|f| f.contains('g'))))
            {
                return Ok(Some(
                    self.regexp_symbol_replace(search.clone(), original_this, replacement)?,
                ));
            }
        }
        let matcher = self.get_prop(
            search.clone(),
            Value::Symbol(well_known_symbol("match").unwrap_or(0)),
        )?;
        let is_regexp = if matches!(matcher, Value::Undefined) {
            matches!(search, Value::Object(o)
                if self.shape_name(*o).as_deref() == Some("RegExp"))
        } else {
            let b = self.to_bool(matcher.clone());
            b
        };
        if replace_all && is_regexp {
            let flags = self.get_prop(search.clone(), Value::String("flags".into()))?;
            if matches!(flags, Value::Null | Value::Undefined) {
                return Err("TypeError: RegExp flags must be coercible".into());
            }
            let flags_string = self.js_string_conversion(&flags)?;
            if !flags_string.contains('g') {
                return Err("TypeError: String.prototype.replaceAll requires global RegExp".into());
            }
        }
        let replace_method = self.get_prop(
            search.clone(),
            Value::Symbol(well_known_symbol("replace").unwrap_or(0)),
        )?;
        if !matches!(replace_method, Value::Undefined | Value::Null) {
            if !self.is_callable(&replace_method) {
                return Err("TypeError: Symbol.replace must be callable".into());
            }
            return Ok(Some(self.call_scoped(
                replace_method,
                vec![original_this.clone(), replacement.clone()],
                Some(search.clone()),
            )?));
        }
        // A RegExp whose @@replace is undefined/null does NOT fall back to
        // the builtin regex replace: ES 22.1.3.14/22.1.3.18 fall through to
        // ToString(searchValue) as a *literal* string search
        // (searchValue-tostring-regexp: /./g with @@replace=undefined
        // replaces the literal text "/./g").
        Ok(None)
    }

    /// ECMAScript RegExp.prototype[Symbol.replace](string, replaceValue).
    pub(crate) fn regexp_symbol_replace(
        &mut self,
        rx: Value,
        string: &Value,
        replacement: &Value,
    ) -> Result<Value, String> {
        if !matches!(rx, Value::Object(_)) {
            return Err("TypeError: RegExp.prototype[Symbol.replace] requires an object".into());
        }
        let source=self.to_string_value(string)?;
        let units=source.string_units().ok_or("TypeError: invalid string")?;
        let source_units=units.len();
        let functional=self.is_callable(replacement);
        let replacement_string=if functional{None}else{Some(self.to_string_units(replacement)?)};
        // Read flags once, after coercing the replacement. RegExp.prototype.flags
        // already performs its observable global/unicode/etc property reads.
        // Fast path: on a real RegExp whose nine flag keys are all still the
        // builtin accessors, `Get(R, "flags")` is exactly the internal slot —
        // the builtin getter rebuilds the canonical string from eight further
        // Gets, each of which walks the prototype chain. That walk is the
        // single largest cost left in a plain `str.replace(re, s)`, and it is
        // unobservable precisely when none of the nine keys is shadowed.
        let fast_flags=self.regexp_flags_bits(&rx);
        let global;
        let full_unicode;
        if let Some((g,u))=fast_flags {
            global=g;
            full_unicode=u;
        } else {
            let flags=self.get_prop(rx.clone(),Value::String("flags".into()))?;
            let flags=self.to_string_units(&flags)?;
            global=flags.contains(&103);
            full_unicode=flags.contains(&117)||flags.contains(&118);
        }
        if global {
            // Fast path first. When it applies, the spec's
            // `Set(rx, "lastIndex", 0)` is a plain own-data-slot write rather
            // than an observable [[Set]] — the guards below have already
            // proved the slot is an own writable data property, so the Set
            // can neither run a setter nor throw. A real RegExp whose `exec`
            // is the builtin is the shape nearly all code uses; it runs the
            // same matcher and the same GetSubstitution, but consumes each
            // match straight from the compiled engine instead of
            // materialising a `{value, done}` match array and re-reading it
            // back through six Gets. Every guard failure returns `None` and
            // falls through to the fully observable path below, so a custom
            // `exec`, a `lastIndex` accessor, a non-writable `lastIndex`, a
            // subclass prototype and a RegExp-like receiver all keep their
            // exact behaviour.
            if let Some(v)=self.regexp_replace_global_fast(
                &rx,&units,replacement_string.as_deref().unwrap_or(&[]),
                replacement,functional,full_unicode,string,
            )?{
                return Ok(v);
            }
            self.regexp_set_last_index(&rx, Value::Number(0.0))?;
        }

        // Collect match *objects* before invoking a replacement callback.
        // This is observable when callbacks mutate lastIndex or exec.
        let mut results = Vec::new();
        loop {
            let result = self.regexp_exec_abstract_value(&rx,&source)?;
            if matches!(result, Value::Null) {
                break;
            }
            if !matches!(result, Value::Object(_) | Value::Closure { .. } | Value::BuiltinMethod { .. }) {
                return Err("TypeError: RegExp exec must return an object or null".into());
            }
            if global {
                let full = self.get_prop(result.clone(), Value::String("0".into()))?;
                let match_str = self.to_string_units(&full)?;
                if match_str.is_empty() {
                    // AdvanceStringIndex from the match's own `index`.
                    self.advance_last_index_units(&rx,&units,full_unicode)?;
                }
            }
            results.push(result);
            if !global {
                break;
            }
            // An adversarial custom exec can return the same nonempty result
            // forever. Fail safely rather than hang the host process.
            if results.len() > 100_000 {
                return Err("RangeError: RegExp replace match limit exceeded".into());
            }
        }

        let mut out = Vec::<u16>::new();
        let mut next_source_position = 0usize;
        for result in results {
            let length_value = self.get_prop(result.clone(), Value::String("length".into()))?;
            let n = self.to_number(&length_value)?;
            let n = if !n.is_finite() || n < 1.0 { 0usize }
                else { (n.floor() as usize).saturating_sub(1).min(100_000) };
            let match_value = self.get_prop(result.clone(), Value::String("0".into()))?;
            let matched = self.to_string_units(&match_value)?;
            let match_units = matched.len();
            let index_value = self.get_prop(result.clone(), Value::String("index".into()))?;
            let index_number = self.to_number(&index_value)?;
            let position_units = if index_number.is_nan() || index_number <= 0.0 { 0usize }
                else if index_number >= source_units as f64 { source_units }
                else { index_number.trunc() as usize };
            let position=position_units;
            let end=position_units.saturating_add(match_units).min(source_units);
            let mut captures = Vec::with_capacity(n);
            for i in 1..=n {
                let cap = self.get_prop(result.clone(), Value::String(i.to_string().into()))?;
                captures.push(if matches!(cap, Value::Undefined) {
                    None
                } else {
                    Some(self.to_string_units(&cap)?)
                });
            }
            let groups = self.get_prop(result, Value::String("groups".into()))?;
            // ES 22.2.5.8 step 9.h: groups is ToObject'd unless undefined —
            // ToObject(null) throws a TypeError (result-coerce-groups-err).
            let groups = if functional || matches!(groups, Value::Undefined) {
                groups
            } else if matches!(groups, Value::Null) {
                return Err("TypeError: Cannot convert null to object".into());
            } else {
                self.box_value(groups)?
            };
            let replacement_text = if functional {
                let mut args = Vec::with_capacity(n + 4);
                args.push(Value::from_utf16_units(matched.clone()));
                for cap in &captures {
                    args.push(cap.as_ref().map(|s| Value::from_utf16_units(s.clone()))
                        .unwrap_or(Value::Undefined));
                }
                args.push(Value::Number(position_units as f64));
                args.push(source.clone());
                if !matches!(groups, Value::Undefined) {
                    args.push(groups.clone());
                }
                let value = self.call_scoped(replacement.clone(), args, Some(Value::Undefined))?;
                self.to_string_units(&value)?
            } else {
                self.regexp_replace_substitution(
                    replacement_string.as_deref().unwrap_or(&[]),
                    &matched,
                    &units,
                    position,
                    end,
                    &captures,
                    &groups,
                )?
            };
            if position >= next_source_position {
                append_units(&mut out,&units[next_source_position..position])?;
                append_units(&mut out,&replacement_text)?;
                next_source_position = end;
            }
        }
        append_units(&mut out,&units[next_source_position..])?;
        Ok(Value::from_utf16_units(out))
    }

    /// The global @@replace loop for a real RegExp served by the builtin
    /// `exec`. Returns `Ok(None)` — "not applicable, use the generic path" —
    /// as soon as any guard fails; see the call site for why each one is
    /// required. Matches are still collected before any replacement callback
    /// runs, exactly as the generic path does, so a callback that mutates
    /// `lastIndex` or `exec` observes the same sequence.
    fn regexp_replace_global_fast(
        &mut self,
        rx: &Value,
        units: &[u16],
        replacement_units: &[u16],
        replacement: &Value,
        functional: bool,
        full_unicode: bool,
        source: &Value,
    ) -> Result<Option<Value>, String> {
        let Value::Object(o) = rx else { return Ok(None) };
        let o = *o;
        // `lastIndex` must be an own, writable, plain data property, and it
        // must still be the shape's own slot rather than a descriptor that
        // `defineProperty` relocated into `array_named` — writing a
        // relocated slot would leave the observable `lastIndex` frozen at its
        // original value. `regexp_last_index_slot` answers shape, own-field,
        // accessor, relocation and writability in one probe, so an accessor,
        // a deleted slot, a non-writable override, a redefined data property
        // or a setter anywhere on the chain each return to the generic path.
        let Some(li_idx) = self.regexp_last_index_slot(rx) else {
            return Ok(None);
        };
        // The flags slot is read here as a borrow: cloning it (and the
        // source slot) cost two allocations per call on the path nearly
        // all real code takes.
        let (has_g, has_y) = match self.heap.get(o).fields.get(1) {
            Some(Value::String(f)) => (f.contains('g'), f.contains('y')),
            _ => return Ok(None),
        };
        // `exec` must be the builtin: a script-installed `exec` (own, or on
        // any prototype up to RegExp.prototype) or a deleted builtin sends the
        // call back to the generic path, which performs the observable
        // `Get(R, "exec")` on every round.
        if self.regexp_key_shadowed(o, "exec") {
            return Ok(None);
        }
        // The loop below advances through `lastIndex`, which the builtin exec
        // only does when the *internal* flags carry `g` (or `y`). A receiver
        // whose observable `flags` say global but whose slot does not — an
        // own `global` override, a patched accessor — would spin forever
        // here. That mismatch already makes `@@match` fail the same way, so
        // leave it to the generic path rather than paper over it.
        if !has_g {
            return Ok(None);
        }
        let compiled = self.compiled_regexp_slot(o, 1)?;
        let sticky = has_y;
        // RegExpBuiltinExec reads `lastIndex` with ToLength. A non-Number slot
        // (an object with a `valueOf`) is observable, so it stays generic.
        // The slot is overwritten with 0 below before it is ever read, so
        // this is a conservatism guard rather than a load-bearing one — but
        // `Number` is what the constructor and every builtin write store, and
        // accepting only `Int`/`Float` here sent every real RegExp down the
        // fully observable generic path.
        if !matches!(
            self.heap.get(o).fields.get(li_idx),
            Some(Value::Number(_)) | Some(Value::Int(_)) | Some(Value::Float(_))
        ) {
            return Ok(None);
        }
        // The spec's `Set(rx, "lastIndex", 0)` for a global replace. The slot
        // is already proved to be an own writable data property, so this
        // direct write is the entire observable effect of that step.
        let mut li = 0usize;
        self.regexp_write_last_index(o, li_idx, 0.0);
        let mut matches: Vec<crate::runtime::regexp::Match> = Vec::new();
        // Scratch reused across every match in this loop: without it the
        // matcher rebuilds the subject's code-point view once per match,
        // which is quadratic in the subject length.
        let mut units_buf: Vec<u32> = Vec::new();
        let mut caps_buf: Vec<Option<(usize, usize)>> = Vec::new();
        loop {
            let Some(m) = compiled.find_utf16_into(units, li, sticky, &mut units_buf, &mut caps_buf)? else {
                // Failure resets `lastIndex` to 0 (ES 22.2.5.2 step 10).
                self.regexp_write_last_index(o, li_idx, 0.0);
                break;
            };
            li = m.end;
            self.regexp_write_last_index(o, li_idx, li as f64);
            self.legacy_regexp_record_units(rx, units, &m);
            if m.end == m.start {
                // AdvanceStringIndex: an empty match must still move forward,
                // or the loop would never terminate.
                let advance = if full_unicode
                    && li + 1 < units.len()
                    && (0xD800..=0xDBFF).contains(&units[li])
                    && (0xDC00..=0xDFFF).contains(&units[li + 1])
                {
                    2
                } else {
                    1
                };
                li += advance;
                self.regexp_write_last_index(o, li_idx, li as f64);
            }
            matches.push(m);
            // An adversarial pattern can produce unbounded empty matches.
            // Fail safely rather than hang the host process.
            if matches.len() > 100_000 {
                return Err("RangeError: RegExp replace match limit exceeded".into());
            }
        }
        let mut out = Vec::<u16>::new();
        let mut next_source_position = 0usize;
        for m in &matches {
            let matched = &units[m.start..m.end];
            let position = m.start;
            let end = m.end.min(units.len());
            let n = m.groups.len().saturating_sub(1);
            let mut captures = Vec::with_capacity(n);
            for g in m.groups.iter().skip(1) {
                captures.push(g.map(|(a, b)| units[a..b].to_vec()));
            }
            let groups = self
                .regex_named_groups_units(units, m)
                .unwrap_or(Value::Undefined);
            let replacement_text = if functional {
                let mut args = Vec::with_capacity(n + 4);
                args.push(Value::from_utf16_units(matched.to_vec()));
                for cap in &captures {
                    args.push(cap
                        .as_ref()
                        .map(|s| Value::from_utf16_units(s.clone()))
                        .unwrap_or(Value::Undefined));
                }
                args.push(Value::Number(position as f64));
                args.push(source.clone());
                if !matches!(groups, Value::Undefined) {
                    args.push(groups.clone());
                }
                let value =
                    self.call_scoped(replacement.clone(), args, Some(Value::Undefined))?;
                self.to_string_units(&value)?
            } else {
                self.regexp_replace_substitution(
                    replacement_units,
                    matched,
                    units,
                    position,
                    end,
                    &captures,
                    &groups,
                )?
            };
            if position >= next_source_position {
                append_units(&mut out, &units[next_source_position..position])?;
                append_units(&mut out, &replacement_text)?;
                next_source_position = end;
            }
        }
        append_units(&mut out, &units[next_source_position..])?;
        Ok(Some(Value::from_utf16_units(out)))
    }

    /// Write `lastIndex` straight into a RegExp's own data slot. Only the
    /// fast replace path calls this, and only after it has proved the slot is
    /// an own writable data property — the generic path must keep using
    /// `regexp_set_last_index`, which performs a real [[Set]].
    fn regexp_write_last_index(&mut self, o: ObjectRef, idx: usize, v: f64) {
        if let Some(slot) = self.heap.get_mut(o).fields.get_mut(idx) {
            *slot = Value::Number(v);
        }
    }

    /// The internal flags slot, but only when `Get(R, "flags")` is provably
    /// equal to it. The builtin `flags` getter reads eight boolean accessors
    /// (`hasIndices`, `global`, `ignoreCase`, `multiline`, `dotAll`,
    /// `unicode`, `unicodeSets`, `sticky`) and rebuilds the canonical string;
    /// each of those reads is an observable Get that a script can replace
    /// with its own accessor. So the shortcut is taken only when all nine
    /// keys — `flags` plus the eight booleans — still resolve to the builtin
    /// accessors on `RegExp.prototype`, with nothing own, nothing patched on
    /// any prototype in between, and nothing deleted. The constructor
    /// canonicalises and validates the slot, so it is always a deduplicated
    /// `d g i m s u v y` subset — exactly what the getter would return.
    /// Non-allocating form of the flag read. Returns the two bits
    /// `Symbol.replace` needs — `global` and full-Unicode (`u`/`v`) — and
    /// `None` when any of the nine flag keys is shadowed. Building the
    /// canonical flags string just to test two characters cost a clone of the
    /// slot plus a clone of every shape name walked on the way there.
    fn regexp_flags_bits(&mut self, rx: &Value) -> Option<(bool, bool)> {
        let Value::Object(o) = rx else { return None };
        if !self.shape_name_is(*o, "RegExp") {
            return None;
        }
        const KEYS: [&str; 9] = [
            "flags",
            "hasIndices",
            "global",
            "ignoreCase",
            "multiline",
            "dotAll",
            "unicode",
            "unicodeSets",
            "sticky",
        ];
        // One chain walk for all nine keys. Asking `regexp_key_shadowed` per
        // key re-walked the chain and re-probed `array_named` nine times.
        if !self.regexp_keys_unshadowed(*o, &KEYS) {
            return None;
        }
        // The internal slot is the canonical, deduplicated flag string the
        // constructor validated, so it is exactly what the builtin `flags`
        // getter returns while none of the nine keys is shadowed.
        let f = match self.heap.get(*o).fields.get(1) {
            Some(Value::String(s)) => s.as_str(),
            _ => return None,
        };
        Some((f.contains('g'), f.contains('u') || f.contains('v')))
    }

    /// GetSubstitution with numbered and named captures.
    /// Substituted text is never recursively expanded.
    fn regexp_replace_substitution(
        &mut self,
        template: &[u16],
        matched: &[u16],
        source: &[u16],
        position: usize,
        after: usize,
        captures: &[Option<Vec<u16>>],
        groups: &Value,
    ) -> Result<Vec<u16>, String> {
        let mut out = Vec::<u16>::new();
        out.try_reserve(template.len()).map_err(|_|"RangeError: string allocation failed".to_owned())?;
        let cs=template;
        let mut i = 0usize;
        while i < cs.len() {
            if cs[i] != 36 || i + 1 == cs.len() {
                append_units(&mut out,&[cs[i]])?;
                i += 1;
                continue;
            }
            match cs[i + 1] {
                36 => { append_units(&mut out,&[36])?; i += 2; }
                38 => { append_units(&mut out,matched)?; i += 2; }
                96 => {
                    append_units(&mut out,&source[..position.min(source.len())])?;
                    i += 2;
                }
                39 => {
                    append_units(&mut out,&source[after..])?;
                    i += 2;
                }
                60 if !matches!(groups, Value::Undefined) => {
                    let end = ((i + 2)..cs.len()).find(|&j| cs[j] == 62);
                    if let Some(end) = end {
                        let name=Value::from_utf16_units(cs[i+2..end].to_vec());
                        let group = self.get_prop(groups.clone(),name)?;
                        if !matches!(group, Value::Undefined) {
                            append_units(&mut out,&self.to_string_units(&group)?)?;
                        }
                        i = end + 1;
                    } else {
                        append_units(&mut out,&[36])?;
                        i += 1;
                    }
                }
                d @ 48..=57 => {
                    let first = (d-48) as usize;
                    let second = cs.get(i+2).filter(|c|(48..=57).contains(*c)).map(|c|(*c-48) as usize);
                    let two = second.map(|k| first * 10 + k);
                    if let Some(two) = two.filter(|&n| n > 0 && n <= captures.len()) {
                        if let Some(value) = &captures[two - 1] { append_units(&mut out,value)?; }
                        i += 3;
                    } else if first > 0 && first <= captures.len() {
                        if let Some(value) = &captures[first - 1] { append_units(&mut out,value)?; }
                        i += 2;
                    } else {
                        append_units(&mut out,&[36])?;
                        i += 1;
                    }
                }
                _ => { append_units(&mut out,&[36])?; i += 1; }
            }
        }
        Ok(out)
    }
}
