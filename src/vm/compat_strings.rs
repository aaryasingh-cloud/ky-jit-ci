//! Ported, callback-free ECMAScript String prototype operations for the
//! register VM. Keeps UTF-16 code units (including lone surrogates) intact.
//! Guest ToPrimitive / IsRegExp cases fail closed; they must be implemented
//! through a resumable guest-call continuation, never AST execution.
use crate::reference::interpreter::Value;
use crate::vm::interpreter::Interpreter;
use crate::vm::ops_strings::vm_str_len;

const MAX_VM_STRING_UNITS: usize = 1 << 26;

/// Unicode transforms are performed over runs of scalar values. An unpaired
/// surrogate is a code unit, not U+FFFD: retain it and break the casing or
/// normalization context at exactly that boundary.
fn vm_string_unicode_map(input: &[u16], form: &str) -> Vec<u16> {
    use unicode_normalization::UnicodeNormalization;
    let mut output = Vec::with_capacity(input.len());
    let mut run = String::new();
    let flush = |run: &mut String, output: &mut Vec<u16>| {
        let mapped: String = match form {
            "lower" => run.to_lowercase(),
            "upper" => run.to_uppercase(),
            "NFC" => run.nfc().collect(),
            "NFD" => run.nfd().collect(),
            "NFKC" => run.nfkc().collect(),
            "NFKD" => run.nfkd().collect(),
            _ => unreachable!("validated normalization form"),
        };
        output.extend(mapped.encode_utf16());
        run.clear();
    };
    for item in char::decode_utf16(input.iter().copied()) {
        match item {
            Ok(c) => run.push(c),
            Err(surrogate) => {
                flush(&mut run, &mut output);
                output.push(surrogate.unpaired_surrogate());
            }
        }
    }
    flush(&mut run, &mut output);
    output
}

/// GetSubstitution for a string search: there are zero captures and no
/// named-capture object. '$1' and '$<name>' are therefore literal text.
/// Resolve position-independent GetSubstitution tokens for a String search.
/// Dollar-prefix and dollar-suffix require a match position and return None,
/// preserving the existing UTF-16 implementation for those templates.
fn vm_string_fixed_substitution<'a>(
    replacement:&'a str, needle:&str
)->Option<std::borrow::Cow<'a,str>>{
    if !replacement.contains('$'){
        return Some(std::borrow::Cow::Borrowed(replacement));
    }
    // Keep large expansions on the canonical bounded UTF-16 path.
    if needle.len()>4096 || replacement.len()>4096 {return None;}
    let mut out=String::with_capacity(replacement.len());
    let mut chars=replacement.chars().peekable();
    while let Some(c)=chars.next(){
        if c=='$' {
            match chars.peek().copied(){
                Some('$')=>{chars.next();out.push('$');continue;}
                Some('&')=>{chars.next();out.push_str(needle);continue;}
                Some(c) if (c as u32)==0x60 || (c as u32)==0x27=>return None,
                _=>{}
            }
        }
        out.push(c);
    }
    Some(std::borrow::Cow::Owned(out))
}

fn vm_string_substitution(
    replacement: &[u16], match_units: &[u16], source: &[u16], pos: usize,
) -> Vec<u16> {
    let mut result = Vec::with_capacity(replacement.len());
    let mut i = 0;
    while i < replacement.len() {
        if replacement[i] == 36 && i + 1 < replacement.len() {
            match replacement[i + 1] {
                36 => { result.push(36); i += 2; continue; }
                38 => { result.extend_from_slice(match_units); i += 2; continue; }
                96 => { result.extend_from_slice(&source[..pos]); i += 2; continue; }
                39 => {
                    result.extend_from_slice(&source[pos + match_units.len()..]);
                    i += 2;
                    continue;
                }
                _ => {}
            }
        }
        result.push(replacement[i]);
        i += 1;
    }
    result
}

fn vm_string_size_check(len: usize) -> Result<(), String> {
    if len > MAX_VM_STRING_UNITS {
        Err("RangeError: string too long".into())
    } else {
        Ok(())
    }
}

impl Interpreter {
    fn compat_string_units(&self, value: &Value) -> Result<Vec<u16>, String> {
        if let Some(digits) = crate::vm::helpers::bigint_digits(&self.heap, value) {
            return Ok(digits.encode_utf16().collect());
        }
        match value {
            Value::String(s) => Ok(s.encode_utf16().collect()),
            Value::Utf16String(u) => Ok(u.to_vec()),
            Value::Symbol(_) => Err("TypeError: Cannot convert a Symbol value to a string".into()),
            Value::Object(_) | Value::BuiltinMethod { .. } | Value::Closure { .. } | Value::TdzSentinel =>
                Err("VM continuation required for object ToString".into()),
            other => Ok(crate::vm::helpers::render(other).encode_utf16().collect()),
        }
    }

    fn compat_string_position(&self, value: &Value, len: usize, default: usize) -> Result<usize, String> {
        if matches!(value, Value::Undefined) { return Ok(default); }
        if crate::vm::helpers::bigint_digits(&self.heap, value).is_some() {
            return Err("TypeError: Cannot convert BigInt to number".into());
        }
        let num = crate::runtime::coercion::primitive_to_number(value)
            .ok_or("VM continuation required for position ToNumber")??;
        if num.is_nan() { return Ok(0); }
        if num.is_sign_negative() { return Ok(0); }
        if !num.is_finite() { return Ok(len); }
        Ok((num.trunc().min(len as f64)) as usize)
    }

    pub(crate) fn vm_ported_string_method(
        &mut self,
        method: &str,
        receiver: Value,
        argv: &[Value],
    ) -> Result<Value, String> {
        if matches!(receiver, Value::Null | Value::Undefined) {
            return Err("TypeError: String method receiver cannot be nullish".into());
        }
        // Observable IsRegExp, string coercion and position evaluation are
        // handled by the ported effect continuation. Only well-formed
        // primitive Strings can use the allocation-free UTF-8 checks.
        if matches!(method,"String.includes"|"String.startsWith"|"String.endsWith") {
            if let (Value::String(haystack),Some(Value::String(needle)))=
                (&receiver,argv.first()) {
                let default=if method=="String.endsWith"{usize::MAX}else{0};
                let pos=self.compat_string_position(
                    argv.get(1).unwrap_or(&Value::Undefined),usize::MAX,default)?;
                let result=match method {
                    "String.includes"=>crate::runtime::string::utf8_contains_units(haystack,needle,pos),
                    "String.startsWith"=>crate::runtime::string::utf8_starts_with_units(haystack,needle,pos),
                    _=>crate::runtime::string::utf8_ends_with_units(haystack,needle,pos),
                };
                return Ok(Value::Bool(result));
            }
        }
        // Canonical String-only operations avoid constructing a temporary
        // UTF-16 buffer. All observable argument coercions have already run
        // through the string effect continuation before this method.
        if method=="String.concat" {
            if let Value::String(base)=&receiver {
                if argv.iter().all(|arg|matches!(arg,Value::String(_))) {
                    if argv.is_empty(){return Ok(Value::String(base.clone().into()));}
                    // UTF-16 code-unit length never exceeds UTF-8 byte length,
                    // so a byte sum within the limit already proves the unit
                    // sum is within it too. Only a byte sum past the limit
                    // needs the exact per-part UTF-16 scan, keeping the common
                    // concat free of the extra is_ascii/char walk per argument.
                    let mut bytes=base.len();
                    for arg in argv {
                        let Value::String(part)=arg else{unreachable!()};
                        bytes=bytes.checked_add(part.len())
                            .ok_or("RangeError: string too long")?;
                    }
                    if bytes>MAX_VM_STRING_UNITS {
                        let mut units=vm_str_len(base) as usize;
                        for arg in argv {
                            let Value::String(part)=arg else{unreachable!()};
                            units=units.checked_add(vm_str_len(part) as usize)
                                .ok_or("RangeError: string too long")?;
                            if units>MAX_VM_STRING_UNITS {
                                return Err("RangeError: string too long".into());
                            }
                        }
                    }
                    // Build the result lazily: `SharedString::concat` returns a
                    // rope node (O(1), sharing the operands) past the small-string
                    // threshold and an eager copy below it, so building a long
                    // chain no longer re-copies the running prefix on every call.
                    // The rope is byte-identical to the eager copy for every
                    // code-unit sequence (it flattens to the same text).
                    let mut acc = base.clone();
                    for arg in argv {
                        let Value::String(part)=arg else{unreachable!()};
                        acc = acc.concat(part);
                    }
                    return Ok(Value::String(acc));
                }
            }
        }
        if method=="String.repeat" {
            if let Value::String(base)=&receiver {
                let count=argv.first().unwrap_or(&Value::Undefined);
                let number=crate::runtime::coercion::primitive_to_number(count)
                    .ok_or("VM continuation required for repeat count ToNumber")??;
                if number.trunc()<0.0||number.is_infinite() {
                    return Err("RangeError: invalid repeat count".into());
                }
                let n=if number.is_nan(){0}else{number.trunc() as usize};
                let units=vm_str_len(base) as usize;
                if n>0&&units>MAX_VM_STRING_UNITS/n {
                    return Err("RangeError: repeated string too long".into());
                }
                return Ok(Value::String(base.repeat(n).into()));
            }
        }
        // ASCII is fixed under all four Unicode normalization forms.
        // The observable argument ToString continuation has already run;
        // invalid forms must still reach the generic validation.
        if method=="String.normalize" {
            if let Value::String(text)=&receiver {
                if text.is_ascii() {
                    let form=argv.first().unwrap_or(&Value::Undefined);
                    if matches!(form,Value::Undefined)
                        || matches!(form,Value::String(f)
                            if matches!(f.as_str(),"NFC"|"NFD"|"NFKC"|"NFKD"))
                    {
                        return Ok(Value::String(text.clone().into()));
                    }
                }
            }
        }
        // Locale-sensitive case conversion is deliberately excluded;
        // for example Turkish locale rules change ASCII 'I'.
        if matches!(method,"String.toLowerCase"|"String.toUpperCase") {
            if let Value::String(text)=&receiver {
                if text.is_ascii() {
                    return Ok(Value::String(
                        if method=="String.toLowerCase" {
                            text.to_ascii_lowercase().into()
                        }else{
                            text.to_ascii_uppercase().into()
                        }
                    ));
                }
            }
        }
        // Nonempty, well-formed primitive separators can split UTF-8
        // directly: valid Unicode matches cannot begin inside a surrogate.
        // Preserve ToUint32 and VM array creation; Object/RegExp, empty
        // separators, and lone-surrogate strings use the lossless generic path.
        if method=="String.split" {
            if let (Value::String(text),Some(Value::String(separator)))=
                (&receiver,argv.first()) {
                if !separator.is_empty() {
                    let limit=match argv.get(1) {
                        None|Some(Value::Undefined)=>u32::MAX,
                        Some(arg)=>{
                            if crate::vm::helpers::bigint_digits(&self.heap,arg).is_some(){
                                return Err("TypeError: Cannot convert BigInt to number".into());
                            }
                            let n=crate::runtime::coercion::primitive_to_number(arg)
                                .ok_or("VM continuation required for split limit ToNumber")??;
                            crate::runtime::number::to_int32(n) as u32
                        }
                    } as usize;
                    if limit==0{return self.vm_array_from_values(Vec::new());}
                    let parts=text.split(separator.as_str()).take(limit)
                        .map(|piece|Value::String(piece.to_owned().into()))
                        .collect::<Vec<_>>();
                    return self.vm_array_from_values(parts);
                }
            }
        }
        // Only primitive well-formed Strings with nonempty literal searches
        // and position-independent replacement templates may bypass UTF-16.
        // String.replace/replaceAll observable @@replace and coercion have
        // already completed in the VM effect continuation.
        if matches!(method,"String.replace"|"String.replaceAll") {
            if let (Value::String(text),Some(Value::String(needle)),
                Some(Value::String(replacement)))=
                    (&receiver,argv.first(),argv.get(1)) {
                if !needle.is_empty() {
                    let all=method=="String.replaceAll";
                    let source_units=vm_str_len(text) as usize;
                    let needle_units=vm_str_len(needle) as usize;
                    if let Some(expanded)=vm_string_fixed_substitution(replacement,needle) {
                    let replacement_units=vm_str_len(expanded.as_ref()) as usize;
                    // Growth only happens while the replacement is wider
                    // than the needle, and a single replacement needs no
                    // occurrence scan at all: neither case warrants the
                    // extra pass the size bound used to force.
                    let hits=if !all {usize::from(text.contains(needle.as_str()))}
                        else if replacement_units>needle_units {text.match_indices(needle.as_str()).count()}
                        else {0};
                    if hits==0 && !all {return Ok(Value::String(text.clone().into()));}
                    let target_units=source_units
                        .checked_sub(needle_units.checked_mul(hits)
                            .ok_or("RangeError: string too long")?)
                        .and_then(|v|replacement_units.checked_mul(hits)
                            .and_then(|n|v.checked_add(n)))
                        .ok_or("RangeError: string too long")?;
                    vm_string_size_check(target_units)?;
                    let output=if all {
                        text.replace(needle.as_str(),expanded.as_ref())
                    }else{
                        text.replacen(needle.as_str(),expanded.as_ref(),1)
                    };
                    return Ok(Value::String(output.into()));
                    }
                }
            }
        }
        let input = self.compat_string_units(&receiver)?;
        match method {
            "String.concat" => {
                let mut result=input;
                for arg in argv {
                    let units=self.compat_string_units(arg)?;
                    let size=result.len().checked_add(units.len())
                        .ok_or("RangeError: string too long")?;
                    if size > MAX_VM_STRING_UNITS {
                        return Err("RangeError: string too long".into());
                    }
                    result.extend(units);
                }
                Ok(Value::from_utf16_units(result))
            }
            "String.split" => {
                let separator=argv.first().unwrap_or(&Value::Undefined);
                // @@split is looked up before separator ToString. Do not turn
                // RegExp or custom symbol hooks into a literal string match.
                if self.reflect_object(separator) {
                    return Err("VM continuation required for Symbol.split".into());
                }
                let limit=match argv.get(1) {
                    None | Some(Value::Undefined) => u32::MAX,
                    Some(arg) => {
                        if crate::vm::helpers::bigint_digits(&self.heap,arg).is_some() {
                            return Err("TypeError: Cannot convert BigInt to number".into());
                        }
                        let n=crate::runtime::coercion::primitive_to_number(arg)
                            .ok_or("VM continuation required for split limit ToNumber")??;
                        crate::runtime::number::to_int32(n) as u32
                    }
                } as usize;
                if limit==0 { return self.vm_array_from_values(Vec::new()); }
                if matches!(separator,Value::Undefined) {
                    return self.vm_array_from_values(vec![Value::from_utf16_units(input)]);
                }
                let needle=self.compat_string_units(separator)?;
                let mut parts=Vec::new();
                if needle.is_empty() {
                    for &code_unit in input.iter().take(limit) {
                        parts.push(Value::from_utf16_units(vec![code_unit]));
                    }
                } else {
                    let mut cursor=0;
                    while cursor<=input.len() {
                        let Some(at)=crate::runtime::string::search(&input,&needle,cursor,false)
                            else {break};
                        parts.push(Value::from_utf16_units(input[cursor..at].to_vec()));
                        if parts.len()==limit { return self.vm_array_from_values(parts); }
                        cursor=at+needle.len();
                    }
                    parts.push(Value::from_utf16_units(input[cursor..].to_vec()));
                }
                self.vm_array_from_values(parts)
            }
            "String.replace" | "String.replaceAll" => {
                let search=argv.first().unwrap_or(&Value::Undefined);
                // RegExp flags, @@replace, and callable replacement are
                // observable. They must use guest-call continuation, never
                // this intentionally non-calling string/string algorithm.
                if self.reflect_object(search) {
                    return Err("VM continuation required for Symbol.replace".into());
                }
                let needle=self.compat_string_units(search)?;
                let all=method=="String.replaceAll";
                let mut positions=Vec::new();
                if needle.is_empty() {
                    positions.extend(0..if all{input.len()+1}else{1});
                } else {
                    let mut cursor=0;
                    while let Some(at)=crate::runtime::string::search(
                        &input,&needle,cursor,false
                    ) {
                        positions.push(at);
                        if !all {break;}
                        cursor=at+needle.len();
                    }
                }
                if positions.is_empty() { return Ok(Value::from_utf16_units(input)); }
                let replacement=argv.get(1).unwrap_or(&Value::Undefined);
                if self.reflect_object(replacement) {
                    return Err("VM continuation required for replacer call or ToString".into());
                }
                let text=self.compat_string_units(replacement)?;
                let mut output=Vec::with_capacity(input.len());
                let mut cursor=0;
                for at in positions {
                    output.extend_from_slice(&input[cursor..at]);
                    let expanded=vm_string_substitution(&text,&needle,&input,at);
                    vm_string_size_check(output.len().saturating_add(expanded.len())
                        .saturating_add(input.len()-at-needle.len()))?;
                    output.extend(expanded);
                    cursor=at+needle.len();
                }
                output.extend_from_slice(&input[cursor..]);
                vm_string_size_check(output.len())?;
                Ok(Value::from_utf16_units(output))
            }
            "String.normalize" => {
                let form=match argv.first() {
                    None | Some(Value::Undefined) => "NFC".to_string(),
                    Some(arg) => {
                        let units=self.compat_string_units(arg)?;
                        String::from_utf16(&units).unwrap_or_else(|_|String::from("\u{FFFD}"))
                    }
                };
                if !matches!(form.as_str(),"NFC"|"NFD"|"NFKC"|"NFKD") {
                    return Err("RangeError: invalid normalization form".into());
                }
                Ok(Value::from_utf16_units(vm_string_unicode_map(&input,&form)))
            }
            "String.includes" | "String.startsWith" | "String.endsWith" => {
                let search = argv.first().unwrap_or(&Value::Undefined);
                // ES IsRegExp consults @@match, and may invoke guest getters.
                // In particular, a RegExp cannot be treated as an ordinary
                // string argument even if its textual pattern would match.
                if self.reflect_object(search) {
                    // Respect the observable @@match value first; only use
                    // internal RegExp slots when @@match is undefined.
                    let key=Value::Symbol(crate::runtime::symbol::well_known_symbol("match")
                        .expect("known symbol"));
                    let outcome=self.vm_get_prop_or_accessor(search.clone(),key)?;
                    match outcome {
                        crate::vm::ops_classes::PropOutcome::Getter(..)=>
                            return Err("VM continuation required for @@match getter".into()),
                        crate::vm::ops_classes::PropOutcome::Value(value)=>{
                            let is_regexp=if matches!(value,Value::Undefined){
                                matches!(search,Value::Object(o) if self.regexp_slots.contains_key(&o.0))
                            }else{crate::vm::helpers::to_boolean_heap(&self.heap,&value)};
                            if is_regexp {
                                return Err("TypeError: RegExp String search argument".into());
                            }
                        }
                    }
                    return Err("VM continuation required for object ToString".into());
                }
                let needle=self.compat_string_units(search)?;
                let raw_position=argv.get(1).unwrap_or(&Value::Undefined);
                let pos=self.compat_string_position(
                    raw_position,input.len(), if method=="String.endsWith" { input.len() } else { 0 }
                )?;
                let found = match method {
                    "String.startsWith" => input.get(pos..).is_some_and(|tail|tail.starts_with(&needle)),
                    "String.endsWith" => pos >= needle.len()
                        && input.get(pos-needle.len()..pos).is_some_and(|s|s==needle.as_slice()),
                    _ => crate::runtime::string::search(&input,&needle,pos,false).is_some(),
                };
                Ok(Value::Bool(found))
            }
            "String.repeat" => {
                let count=argv.first().unwrap_or(&Value::Undefined);
                let n=crate::runtime::coercion::primitive_to_number(count)
                    .ok_or("VM continuation required for repeat count ToNumber")??;
                if n.trunc() < 0.0 || n.is_infinite() {
                    return Err("RangeError: invalid repeat count".into());
                }
                let n=if n.is_nan() { 0 } else { n.trunc() as usize };
                if n>0 && input.len()>MAX_VM_STRING_UNITS/n {
                    return Err("RangeError: repeated string too long".into());
                }
                Ok(Value::from_utf16_units(input.repeat(n)))
            }
            "String.toLowerCase" | "String.toUpperCase"
            | "String.toLocaleLowerCase" | "String.toLocaleUpperCase" => {
                let upper=method.ends_with("UpperCase");
                if !method.starts_with("String.toLocale") {
                    return Ok(Value::from_utf16_units(vm_string_unicode_map(
                        &input,if upper{"upper"}else{"lower"})));
                }
                // String locale case mapping is locale-sensitive, unlike the
                // root Unicode casing used by toLowerCase(). Migrate the
                // established reference interpreter's ICU4X algorithm,
                // retaining UTF-16 lone surrogate code units verbatim.
                let mut tags=Vec::new();
                match argv.first().cloned().unwrap_or(Value::Undefined){
                    Value::Undefined=>{},
                    Value::String(tag)=>tags.push(tag),
                    Value::Utf16String(units)=>tags.push(String::from_utf16(&units)
                        .map_err(|_|"RangeError: ill-formed locale tag")?.into()),
                    Value::Object(o) if crate::vm::helpers::is_array(&self.heap,o)
                            && !self.vm_is_proxy(&Value::Object(o))=>{
                        let length=self.vm_get_prop(Value::Object(o),Value::String("length".into()))?;
                        let n=crate::vm::helpers::to_number(&length)?;
                        if !n.is_finite() || n<0.0 || n>256.0 {
                            return Err("RangeError: locale list too long".into());
                        }
                        for i in 0..n as usize {
                            let value=match self.vm_get_prop_or_accessor(
                                Value::Object(o),Value::String(i.to_string().into()))?{
                                crate::vm::ops_classes::PropOutcome::Value(v)=>v,
                                _=>return Err("TypeError: locale array accessor requires VM continuation".into()),
                            };
                            match value {
                                Value::String(tag)=>tags.push(tag),
                                Value::Utf16String(u)=>tags.push(String::from_utf16(&u)
                                    .map_err(|_|"RangeError: ill-formed locale tag")?.into()),
                                _=>return Err("TypeError: locale list must contain strings".into()),
                            }
                        }
                    }
                    Value::Null=>return Err("TypeError: locale list cannot be null".into()),
                    Value::Object(_)=>return Err("TypeError: Intl locale list requires VM continuation".into()),
                    _=>return Err("TypeError: invalid Intl locale list".into()),
                }
                // Canonicalize *all* requested locale identifiers before
                // selecting the first, even if a later locale is invalid.
                let mut locale_id=None;
                for tag in &tags {
                    let locale=crate::runtime::intl::parse(tag)?;
                    if locale_id.is_none(){locale_id=Some(locale.id);}
                }
                let locale=locale_id.unwrap_or_else(||
                    "en-US".parse::<icu_locale::LanguageIdentifier>()
                        .expect("known valid default locale"));
                let mapper=icu_casemap::CaseMapper::new();
                let mut result=Vec::with_capacity(input.len());
                let mut run=String::new();
                for c in char::decode_utf16(input.iter().copied()) {
                    match c {
                        Ok(c)=>run.push(c),
                        Err(e)=>{
                            let mapped=if upper{
                                mapper.uppercase_to_string(&run,&locale).into_owned()
                            }else{mapper.lowercase_to_string(&run,&locale).into_owned()};
                            result.extend(mapped.encode_utf16());
                            run.clear();result.push(e.unpaired_surrogate());
                        }
                    }
                }
                let mapped=if upper{
                    mapper.uppercase_to_string(&run,&locale).into_owned()
                }else{mapper.lowercase_to_string(&run,&locale).into_owned()};
                result.extend(mapped.encode_utf16());
                Ok(Value::from_utf16_units(result))
            }
            _ => Err(format!("unsupported ported String method: {method}")),
        }
    }
}
