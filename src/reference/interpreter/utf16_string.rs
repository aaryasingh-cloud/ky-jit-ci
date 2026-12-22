//! Lossless code-unit string operations. Normal scalar strings retain their
//! existing UTF-8 representation and fast paths; only ill-formed strings
//! use this path.
use super::{Interpreter,Value};
impl Interpreter{
    // Canonicalize the whole requested list, then use its first locale.
    // The engine's default locale is en-US; its case mappings are root mappings.
    pub(super) fn locale_case_language(&mut self,args:&[Value])->Result<icu_locale::LanguageIdentifier,String>{
        let locales=self.intl_locale_list(args.first().unwrap_or(&Value::Undefined))?;
        let locale=crate::runtime::intl::parse(locales.first().map(String::as_str).unwrap_or("en-US"))?;
        Ok(locale.id)
    }
    pub(super) fn locale_case_scalar(s:&str,locale:&icu_locale::LanguageIdentifier,upper:bool)->String{
        let mapper=icu_casemap::CaseMapper::new();
        if upper{mapper.uppercase_to_string(s,locale).into_owned()}
        else{mapper.lowercase_to_string(s,locale).into_owned()}
    }

    pub(super) fn utf16_string_method(&mut self,u:&[u16],m:&str,args:&[Value])->Result<Option<Value>,String>{
        let len=u.len() as i64;
        let int=|n:f64| if n.is_nan(){0}else{n.trunc() as i64};
        let v=match m{
            "toString"|"valueOf"=>Value::from_utf16_units(u.to_vec()),
            "toLocaleLowerCase"|"toLocaleUpperCase"=>{
                let locale=self.locale_case_language(args)?;
                let upper=m=="toLocaleUpperCase";
                let mut result=Vec::with_capacity(u.len());
                let mut run=String::new();
                // Unpaired surrogates are uncased code units and break the
                // Unicode casing context. Preserve them without U+FFFD.
                for c in char::decode_utf16(u.iter().copied()){
                    match c{
                        Ok(c)=>run.push(c),
                        Err(e)=>{
                            result.extend(Self::locale_case_scalar(&run,&locale,upper).encode_utf16());
                            run.clear();
                            result.push(e.unpaired_surrogate());
                        }
                    }
                }
                result.extend(Self::locale_case_scalar(&run,&locale,upper).encode_utf16());
                Value::from_utf16_units(result)
            },
            "isWellFormed"=>Value::Bool(String::from_utf16(u).is_ok()),
            "toWellFormed"=>Value::String(String::from_utf16_lossy(u).into()),
            "charCodeAt"|"codePointAt"|"charAt"|"at"=>{
                let n=int(self.to_number(args.first().unwrap_or(&Value::Undefined))?);
                let n=if m=="at"&&n<0{len.saturating_add(n)}else{n};
                match usize::try_from(n).ok().and_then(|i|u.get(i).map(|v|(i,*v))){
                    Some((i,x))=>match m{
                        "charCodeAt"=>Value::Number(x as f64),
                        "codePointAt"=>{
                            let cp=crate::runtime::string::code_point_at(u,i).unwrap_or(x as u32);
                            Value::Number(cp as f64)
                        },
                        _=>Value::from_utf16_units(vec![x]),
                    },
                    None=>match m{"charCodeAt"=>Value::Number(f64::NAN),"charAt"=>Value::String(String::new().into()),_=>Value::Undefined}
                }
            },
            "concat"=>{let mut out=u.to_vec();for a in args{out.extend(self.to_string_units(a)?);}Value::from_utf16_units(out)},
            "slice"|"substring"|"substr"=>{
                let a=int(self.to_number(args.first().unwrap_or(&Value::Undefined))?);
                let b=if args.get(1).is_none_or(|v|matches!(v,Value::Undefined)){len}else{int(self.to_number(&args[1])?)};
                let range=crate::runtime::string::slice_range(u.len(),a,b,match m{
                    "slice"=>crate::runtime::string::SliceKind::Slice,
                    "substring"=>crate::runtime::string::SliceKind::Substring,
                    _=>crate::runtime::string::SliceKind::Substr,
                });
                Value::from_utf16_units(u[range].to_vec())
            },
            "padStart"|"padEnd"=>{
                let max=self.to_length(args.first().unwrap_or(&Value::Undefined))? as usize;
                if max<=u.len(){return Ok(Some(Value::from_utf16_units(u.to_vec())));}
                let fill=if args.get(1).is_none_or(|v|matches!(v,Value::Undefined)){vec![32]}else{self.to_string_units(&args[1])?};
                Value::from_utf16_units(crate::runtime::string::pad_units(u,max,&fill,m=="padStart")?)
            },
            "repeat"=>{
                let n=int(self.to_number(args.first().unwrap_or(&Value::Undefined))?);
                if n<0||u.len().checked_mul(n as usize).is_none_or(|n|n>536870911){return Err("RangeError: Invalid count value".into());}
                Value::from_utf16_units(u.repeat(n as usize))
            },
            "indexOf"|"lastIndexOf"|"includes"|"startsWith"|"endsWith"=>{
                let arg=args.first().unwrap_or(&Value::Undefined);
                if matches!(m,"includes"|"startsWith"|"endsWith")&&self.is_regexp(arg)?{
                    return Err("TypeError: RegExp search argument is not allowed".into());
                }
                let needle=self.to_string_units(arg)?;
                let last=m=="lastIndexOf"||m=="endsWith";
                let pos=if args.get(1).is_none_or(|v|matches!(v,Value::Undefined)){if last{len}else{0}}
                    else{let x=self.ta_to_number(&args[1])?;if x.is_nan()&&m=="lastIndexOf"{len}else{int(x).clamp(0,len)}} as usize;
                let eq=|i:usize|crate::runtime::string::matches_at(u,&needle,i);
                match m{
                    "startsWith"=>Value::Bool(eq(pos)),
                    "endsWith"=>Value::Bool(pos>=needle.len()&&eq(pos-needle.len())),
                    "lastIndexOf"=>Value::Number(crate::runtime::string::search(u,&needle,pos,true).map(|i|i as f64).unwrap_or(-1.)),
                    "indexOf"|"includes"=>{
                        let i=crate::runtime::string::search(u,&needle,pos,false);
                        if m=="includes"{Value::Bool(i.is_some())}else{Value::Number(i.map(|i|i as f64).unwrap_or(-1.))}
                    },
                    _=>unreachable!()
                }
            },
            "localeCompare"=>{
                // ES 22.1.3.24 (String.prototype.localeCompare): the receiver
                // is compared as-is. Route through the same Intl.Collator the
                // UTF-8 path uses so both representations agree.
                let other=self.to_string_value(args.first().unwrap_or(&Value::Undefined))?;
                let collator=self.intl_collator_construct(args.get(1..).unwrap_or(&[]))?;
                let method=self.get_prop(collator.clone(),Value::String("compare".into()))?;
                return self.call_scoped(method,vec![Value::from_utf16_units(u.to_vec()),other],Some(collator)).map(Some);
            },
            "split"=>{
                // A separator carrying @@split (a RegExp, or any object)
                // must be delegated to the generic hook, which owns that
                // path — ToString-ing it here would split on "/x/" instead
                // of the pattern.
                if args.first().is_some_and(|v|self.property_is_object(v)){return Ok(None);}
                let limit=match args.get(1){
                    None|Some(Value::Undefined)=>usize::MAX,
                    Some(arg)=>{let n=self.to_number(arg)?;if !n.is_finite()||n==0.0{0}else{n.trunc().rem_euclid(4294967296.0) as u32 as usize}}
                };
                let sep:Option<Vec<u16>>=match args.first(){
                    None|Some(Value::Undefined)=>None,
                    Some(v)=>Some(self.to_string_units(v)?),
                };
                if limit==0{return Ok(Some(self.make_array(Vec::new())));}
                let Some(sep)=sep else{return Ok(Some(self.make_array(vec![Value::from_utf16_units(u.to_vec())])));};
                let parts:Vec<Value>=if sep.is_empty(){
                    if u.is_empty(){Vec::new()}
                    else{
                        // String.prototype.split("") creates one element per
                        // UTF-16 code unit, NOT one per Unicode code point.
                        // Keep unpaired surrogates losslessly for callers such
                        // as Underscore's astral-string handling.
                        u.iter().copied().take(limit)
                            .map(|unit|Value::from_utf16_units(vec![unit]))
                            .collect()
                    }
                }else{
                    let mut out=Vec::new();let mut start=0usize;let mut i=0usize;
                    while i+sep.len()<=u.len(){
                        if u[i..i+sep.len()]==sep[..]{
                            out.push(Value::from_utf16_units(u[start..i].to_vec()));
                            if out.len()>=limit{return Ok(Some(self.make_array(out)));}
                            i+=sep.len();start=i;
                        }else{i+=1;}
                    }
                    if out.len()<limit{out.push(Value::from_utf16_units(u[start..].to_vec()));}
                    out
                };
                self.make_array(parts)
            },
            "replace"|"replaceAll"=>{
                // ES 22.1.3.17/18. A search value carrying @@replace (a
                // RegExp, or any object) is delegated to the generic hook.
                if args.first().is_some_and(|v|self.property_is_object(v)){return Ok(None);}
                let search=self.to_string_units(args.first().unwrap_or(&Value::Undefined))?;
                let all=m=="replaceAll";
                // Match positions are computed before any replacement runs:
                // the source string is immutable, so a callable replacement
                // cannot move them.
                let mut positions:Vec<usize>=Vec::new();
                if search.is_empty(){
                    // An empty search matches at every code-unit boundary.
                    let n=if all{u.len()+1}else{1};
                    positions.extend(0..n);
                }else{
                    let mut i=0usize;
                    while i+search.len()<=u.len(){
                        if u[i..i+search.len()]==search[..]{
                            positions.push(i);
                            i+=search.len();
                            if !all{break;}
                        }else{i+=1;}
                    }
                }
                if positions.is_empty(){return Ok(Some(Value::from_utf16_units(u.to_vec())));}
                let mut out:Vec<u16>=Vec::with_capacity(u.len());
                let mut cursor=0usize;
                for at in positions{
                    out.extend_from_slice(&u[cursor..at]);
                    let piece:Vec<u16>=match args.get(1){
                        Some(v) if self.is_callable(v)=>{
                            let r=self.call(v.clone(),vec![
                                Value::from_utf16_units(search.clone()),
                                Value::Number(at as f64),
                                Value::from_utf16_units(u.to_vec()),
                            ])?;
                            self.to_string_units(&r)?
                        }
                        Some(v)=>substitution(&self.to_string_units(v)?,&search,u,at),
                        // ToString(undefined) — an absent replacement is
                        // the string "undefined", not the empty string.
                        None=>"undefined".encode_utf16().collect(),
                    };
                    out.extend_from_slice(&piece);
                    cursor=at+search.len();
                }
                out.extend_from_slice(&u[cursor.min(u.len())..]);
                Value::from_utf16_units(out)
            },
            "toUpperCase"|"toLowerCase"=>{
                // Same full Unicode casing the UTF-8 path applies
                // (`str::to_uppercase`), split at unpaired surrogates so the
                // uncased code units survive instead of becoming U+FFFD.
                let upper=m=="toUpperCase";
                let mut result=Vec::with_capacity(u.len());
                let mut run=String::new();
                for c in char::decode_utf16(u.iter().copied()){
                    match c{
                        Ok(c)=>run.push(c),
                        Err(e)=>{
                            if upper{result.extend(run.to_uppercase().encode_utf16());}
                            else{result.extend(run.to_lowercase().encode_utf16());}
                            run.clear();
                            result.push(e.unpaired_surrogate());
                        }
                    }
                }
                if upper{result.extend(run.to_uppercase().encode_utf16());}
                else{result.extend(run.to_lowercase().encode_utf16());}
                Value::from_utf16_units(result)
            },
            "trim"|"trimStart"|"trimLeft"|"trimEnd"|"trimRight"=>{
                // Same canonical UTF-16 algorithm as the production JX-VM.
                // Unpaired surrogates survive; ECMAScript excludes U+0085.
                let leading=m=="trim"||m.ends_with("Start")||m.ends_with("Left");
                let trailing=m=="trim"||m.ends_with("End")||m.ends_with("Right");
                let range=crate::runtime::string::trim_units_range(&u,leading,trailing);
                Value::from_utf16_units(u[range].to_vec())
            },
            "normalize"=>{
                use unicode_normalization::UnicodeNormalization;
                let form=match args.first(){
                    None|Some(Value::Undefined)=>"NFC".to_owned(),
                    Some(v)=>self.js_string_conversion(v)?,
                };
                if !matches!(form.as_str(),"NFC"|"NFD"|"NFKC"|"NFKD"){
                    return Err("RangeError: invalid normalization form".into());
                }
                // An unpaired surrogate is not a scalar value, so it has no
                // normalization mapping: normalize the runs between them and
                // pass the code units through unchanged.
                let mut result=Vec::with_capacity(u.len());
                let mut run=String::new();
                let norm=|s:&str,form:&str|->String{match form{
                    "NFC"=>s.nfc().collect(),"NFD"=>s.nfd().collect(),
                    "NFKC"=>s.nfkc().collect(),_=>s.nfkd().collect(),
                }};
                for c in char::decode_utf16(u.iter().copied()){
                    match c{
                        Ok(c)=>run.push(c),
                        Err(e)=>{
                            result.extend(norm(&run,&form).encode_utf16());
                            run.clear();
                            result.push(e.unpaired_surrogate());
                        }
                    }
                }
                result.extend(norm(&run,&form).encode_utf16());
                Value::from_utf16_units(result)
            },
            // Unimplemented code-unit operations must not silently substitute
            // U+FFFD. The generic method dispatcher may handle shared methods.
            _=>return Ok(None),
        };
        Ok(Some(v))
    }
}

pub(super) fn code_points(u:&[u16])->Vec<Value>{
    let mut out=Vec::new();let mut i=0;
    while i<u.len(){
        let n=if (0xd800..=0xdbff).contains(&u[i])&&u.get(i+1).is_some_and(|v|(0xdc00..=0xdfff).contains(v)){2}else{1};
        out.push(Value::from_utf16_units(u[i..i+n].to_vec()));i+=n;
    }
    out
}

/// GetSubstitution over code units, for a string searchValue. A string
/// search has no capture groups, so `$1`..`$99` and `$<name>` stay literal
/// (mirrors `Interpreter::string_plain_substitution`).
fn substitution(template:&[u16],matched:&[u16],source:&[u16],at:usize)->Vec<u16>{
    let mut out=Vec::with_capacity(template.len());
    let mut i=0usize;
    while i<template.len(){
        if template[i]==b'$' as u16{
            match template.get(i+1).copied(){
                Some(c) if c==b'$' as u16=>{out.push(b'$' as u16);i+=2;continue;}
                Some(c) if c==b'&' as u16=>{out.extend_from_slice(matched);i+=2;continue;}
                Some(c) if c==b'`' as u16=>{out.extend_from_slice(&source[..at]);i+=2;continue;}
                Some(c) if c==b'\'' as u16=>{out.extend_from_slice(&source[at+matched.len()..]);i+=2;continue;}
                _=>{}
            }
        }
        out.push(template[i]);i+=1;
    }
    out
}
