//! Agent4 Round 57: batch migration of UTF-16 methods from
//! `src/reference/interpreter/utf16_string.rs` into the register JX-VM.
//! Only primitive, callback-free algorithms are directly executed here.
//! Observable ToPrimitive, IsRegExp @@match accessors, replacement callbacks,
//! and RegExp symbol protocols require actual rooted guest continuations.
//! These cases refuse rather than falling back to the AST interpreter.

use crate::reference::interpreter::Value;
use crate::vm::interpreter::Interpreter;
use unicode_normalization::UnicodeNormalization;

fn raw_primitive_units(vm:&Interpreter,v:&Value)->Result<Vec<u16>,String>{
    if let Some(u)=v.string_units(){return Ok(u);}
    if let Some(digits)=crate::vm::helpers::bigint_digits(&vm.heap,v){
        return Ok(digits.encode_utf16().collect());
    }
    match v{
        Value::Symbol(_)=>Err("TypeError: Cannot convert a Symbol value to a string".into()),
        Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..}|Value::TdzSentinel=>
            Err("String method observable object ToString continuation required".into()),
        _=>Ok(crate::vm::helpers::render(v).encode_utf16().collect()),
    }
}
fn primitive_number(v:&Value)->Result<f64,String>{
    crate::runtime::coercion::primitive_to_number(v)
        .ok_or_else(||"String method observable object ToNumber continuation required".to_owned())?
}
fn string_position(v:&Value,len:usize,default:usize)->Result<usize,String>{
    if matches!(v,Value::Undefined){return Ok(default);}
    let n=primitive_number(v)?;
    Ok(if n.is_nan(){0}else if n<=0.0{0}else if n>=len as f64{len}else{n.trunc() as usize})
}
fn repeat_bytes(source:&[u16],count:f64)->Result<Vec<u16>,String>{
    let count=if count.is_nan(){0.0}else{count.trunc()};
    if count<0.0||count.is_infinite(){return Err("RangeError: Invalid count value".into());}
    if source.is_empty()||count==0.0{return Ok(Vec::new());}
    if count>usize::MAX as f64 ||count*(source.len() as f64)>crate::runtime::string::MAX_STRING_CODE_UNITS as f64{
        return Err("RangeError: Invalid string length".into());
    }
    let result_len=(count as usize)*source.len();
    let mut result=Vec::new();
    result.try_reserve_exact(result_len).map_err(|_|"RangeError: Invalid string length".to_owned())?;
    for _ in 0..count as usize{result.extend_from_slice(source);}
    Ok(result)
}
fn case_or_normalize(units:&[u16], mode:&str, locale:&icu_locale::LanguageIdentifier)->Vec<u16>{
    let mut out=Vec::with_capacity(units.len());
    let mut run=String::new();
    let apply=|s:&str|->String{match mode{
        "toUpperCase"=>s.to_uppercase(),
        "toLowerCase"=>s.to_lowercase(),
        "toLocaleUpperCase"=>icu_casemap::CaseMapper::new().uppercase_to_string(s,locale).into_owned(),
        "toLocaleLowerCase"=>icu_casemap::CaseMapper::new().lowercase_to_string(s,locale).into_owned(),
        "NFC"=>s.nfc().collect(),"NFD"=>s.nfd().collect(),
        "NFKC"=>s.nfkc().collect(),"NFKD"=>s.nfkd().collect(),
        _=>s.to_string(),
    }};
    // Ported from the reference interpreter: unpaired surrogates are
    // unchanged; Unicode casing/normalization cannot turn them into U+FFFD.
    for c in char::decode_utf16(units.iter().copied()){
        match c{
            Ok(c)=>run.push(c),
            Err(e)=>{out.extend(apply(&run).encode_utf16());run.clear();out.push(e.unpaired_surrogate());}
        }
    }
    out.extend(apply(&run).encode_utf16());
    out
}
/// GetSubstitution for a *string* searchValue; groups don't exist.
fn literal_substitution(template:&[u16],matched:&[u16],source:&[u16],at:usize)->Vec<u16>{
    let mut out=Vec::with_capacity(template.len());let mut i=0usize;
    while i<template.len(){
        if template[i]==b'$' as u16{
            match template.get(i+1).copied(){
                Some(36)=>{out.push(36);i+=2;continue;},
                Some(38)=>{out.extend_from_slice(matched);i+=2;continue;},
                Some(96)=>{out.extend_from_slice(&source[..at]);i+=2;continue;},
                Some(39)=>{out.extend_from_slice(&source[at+matched.len()..]);i+=2;continue;},
                _=>{},
            }
        }
        out.push(template[i]);i+=1;
    }
    out
}
impl Interpreter {
    /// ECMAScript primitive-only String methods from the older reference
    /// `utf16_string_method`; canonical runtime functions handle UTF-16
    /// searches and the VM keeps all output values in its own Value model.
    pub(crate) fn vm_legacy_string_builtin(&mut self,method:&str,recv:Value,args:&[Value])->Result<Value,String>{
        if matches!(recv,Value::Null|Value::Undefined){
            return Err("TypeError: nullish String.prototype receiver".into());
        }
        let recv=self.vm_primitive_wrapper_value(&recv);
        let source=raw_primitive_units(self,&recv)?;
        let first=args.first().unwrap_or(&Value::Undefined);
        let second=args.get(1).unwrap_or(&Value::Undefined);
        let len=source.len();
        match method {
            "startsWith"|"endsWith"|"includes"=>{
                // IsRegExp must execute before searchString ToString.
                // The regex native brand can be detected without a guest
                // callback; other objects need resumable @@match lookup.
                if let Value::Object(o)=first{
                    if crate::vm::helpers::shape_name_of(&self.heap,*o).as_deref()==Some("RegExp"){
                        return Err("TypeError: First argument must not be a RegExp".into());
                    }
                }
                let needle=raw_primitive_units(self,first)?;
                let pos=string_position(second,len,if method=="endsWith"{len}else{0})?;
                let result=match method{
                    "startsWith"=>crate::runtime::string::matches_at(&source,&needle,pos),
                    "endsWith"=>pos>=needle.len()&&crate::runtime::string::matches_at(&source,&needle,pos-needle.len()),
                    _=>crate::runtime::string::search(&source,&needle,pos,false).is_some(),
                };
                Ok(Value::Bool(result))
            }
            "repeat"=>Ok(Value::from_utf16_units(repeat_bytes(&source,primitive_number(first)?)?)),
            "concat"=>{
                let mut u=source;
                for a in args{
                    u.extend(raw_primitive_units(self,a)?);
                    if u.len()>crate::runtime::string::MAX_STRING_CODE_UNITS{
                        return Err("RangeError: Invalid string length".into());
                    }
                }
                Ok(Value::from_utf16_units(u))
            }
            "normalize"=>{
                let mode=if matches!(first,Value::Undefined){"NFC".into()}
                    else{String::from_utf16(&raw_primitive_units(self,first)?)
                         .map_err(|_|"RangeError: invalid normalization form")?};
                if !matches!(mode.as_str(),"NFC"|"NFD"|"NFKC"|"NFKD"){
                    return Err("RangeError: invalid normalization form".into());
                }
                Ok(Value::from_utf16_units(case_or_normalize(&source,&mode,&"en".parse().unwrap())))
            }
            "toLowerCase"|"toUpperCase"|"toLocaleLowerCase"|"toLocaleUpperCase"=>{
                let locale:icu_locale::LanguageIdentifier=if method.starts_with("toLocale") && !matches!(first,Value::Undefined){
                    let name=if let Value::Object(o)=first {
                        let shape=crate::vm::helpers::shape_name_of(&self.heap,*o).unwrap_or_default();
                        if shape=="Array" {
                            let first_locale=self.vm_get_prop(first.clone(),Value::String("0".into()))?;
                            if matches!(first_locale,Value::Undefined){"en-US".to_string()}
                            else{String::from_utf16(&raw_primitive_units(self,&first_locale)?).map_err(|_|"RangeError: invalid language tag")?}
                        }else{return Err("String locale list guest iterator continuation required".into());}
                    }else{String::from_utf16(&raw_primitive_units(self,first)?)
                        .map_err(|_|"RangeError: invalid language tag")?};
                    let parsed:icu_locale::Locale=name.parse().map_err(|_|"RangeError: invalid language tag")?;
                    parsed.id
                }else{"en-US".parse().expect("valid default locale")};
                Ok(Value::from_utf16_units(case_or_normalize(&source,method,&locale)))
            }
            "split"=>{
                if matches!(first,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..}){
                    return Err("String.split @@split guest continuation required".into());
                }
                let limit=if matches!(second,Value::Undefined){usize::MAX}else{
                    let n=primitive_number(second)?;
                    if !n.is_finite()||n==0.0{0}else{n.trunc().rem_euclid(4294967296.0) as u32 as usize}
                };
                if limit==0{return self.vm_array_from_values(Vec::new());}
                if matches!(first,Value::Undefined){return self.vm_array_from_values(vec![Value::from_utf16_units(source)]);}
                let sep=raw_primitive_units(self,first)?;
                let parts=if sep.is_empty(){
                    source.iter().take(limit).map(|u|Value::from_utf16_units(vec![*u])).collect()
                }else{
                    let mut parts=Vec::new();let mut start=0;let mut i=0;
                    while i+sep.len()<=source.len(){
                        if source[i..i+sep.len()]==sep[..]{
                            parts.push(Value::from_utf16_units(source[start..i].to_vec()));
                            if parts.len()>=limit{return self.vm_array_from_values(parts);}
                            i+=sep.len();start=i;
                        }else{i+=1;}
                    }
                    if parts.len()<limit{parts.push(Value::from_utf16_units(source[start..].to_vec()));}
                    parts
                };
                self.vm_array_from_values(parts)
            }
            "replace"|"replaceAll"=>{
                if matches!(first,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..}){
                    return Err("String replace @@replace guest continuation required".into());
                }
                if self.reflect_callable(second){
                    return Err("String callable replace guest continuation required".into());
                }
                let search=raw_primitive_units(self,first)?;
                let replacement=raw_primitive_units(self,second)?;
                let all=method=="replaceAll";
                let mut positions=Vec::new();
                if search.is_empty(){positions.extend(0..if all{source.len()+1}else{1});}
                else{
                    let mut i=0;
                    while i+search.len()<=source.len(){
                        if source[i..i+search.len()]==search[..]{positions.push(i);i+=search.len();if !all{break;}}
                        else{i+=1;}
                    }
                }
                if positions.is_empty(){return Ok(Value::from_utf16_units(source));}
                let mut out=Vec::new();let mut cursor=0;
                for at in positions{
                    out.extend_from_slice(&source[cursor..at]);
                    out.extend_from_slice(&literal_substitution(&replacement,&search,&source,at));
                    cursor=at+search.len();
                    if out.len()>crate::runtime::string::MAX_STRING_CODE_UNITS{return Err("RangeError: Invalid string length".into());}
                }
                out.extend_from_slice(&source[cursor..]);
                Ok(Value::from_utf16_units(out))
            }
            _=>Err("unknown migrated String method".into()),
        }
    }
}
