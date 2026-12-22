//! Annex B RegExp legacy constructor accessors and in-place initialization.
use super::{Interpreter,Value};
use super::property_ops::PropertyDesc;
use crate::reference::ObjectRef;
use crate::runtime::regexp::{Regex,Match};
use std::sync::Arc;

pub(super) const STATICS:&[&str]=&["input","$_","lastMatch","$&","lastParen","$+","leftContext","$`","rightContext","$'","$1","$2","$3","$4","$5","$6","$7","$8","$9"];
#[derive(Default)]
pub(super) struct LegacyState{
    input_override:Option<Value>,
    subject_units:Option<Vec<u16>>,
    subject:String,
    groups:[Option<(usize,usize)>;10],
    last_paren:Option<(usize,usize)>,
    invalid:bool,
}
impl LegacyState{
    fn slice(&self,r:Option<(usize,usize)>)->Value{
        if let Some((a,b))=r{
            if let Some(u)=&self.subject_units{return Value::from_utf16_units(u[a..b].to_vec());}
            return Value::String(self.subject.chars().skip(a).take(b-a).collect());
        }
        Value::String(String::new().into())
    }
    fn len(&self)->usize{self.subject_units.as_ref().map_or_else(||self.subject.chars().count(),Vec::len)}
    fn input(&self)->Value{self.input_override.clone().unwrap_or_else(||if let Some(u)=&self.subject_units{Value::from_utf16_units(u.clone())}else{Value::String(self.subject.clone().into())})}
}
impl Interpreter{
    // A single-entry cache retains no unbounded population of compiled
    // patterns and never caches a failed parse. Raw flags are part of the key.
    // Encode only unpaired UTF-16 units for the Rust-string parser.
    // The JS-visible original source slot is kept separately, losslessly.
    pub(super) fn regexp_pattern_text(p:&Value,flags:&str)->Result<String,String>{
        match p {
            Value::String(s)=>Ok(s.to_string()),
            Value::Utf16String(u)=>crate::runtime::regexp::encode_utf16_pattern(u,flags),
            _=>Err("TypeError: invalid RegExp source slot".into())
        }
    }
    pub(super) fn compiled_regexp(&mut self,p:&str,f:&str)->Result<Arc<Regex>,String>{
        if let Some((pat,flags,rx))=&self.regexp_cache{
            if pat==p&&flags==f{return Ok(Arc::clone(rx));}
        }
        let rx=Arc::new(Regex::compile(p,f)?);
        if p.len()<=4096{self.regexp_cache=Some((p.into(),f.into(),Arc::clone(&rx)));}
        Ok(rx)
    }
    /// `compiled_regexp` for a RegExp's own source/flags slots, read in place.
    ///
    /// A cache hit — the case for a literal executed millions of times —
    /// allocates nothing: the probe compares the cached pattern against the
    /// slot's `&str` instead of against a freshly cloned `String`. Only a
    /// miss clones the slot to build the pattern text.
    pub(super) fn compiled_regexp_slot(&mut self,o:ObjectRef,fl_idx:usize)->Result<Arc<Regex>,String>{
        if let Some((pat,flags,rx))=&self.regexp_cache{
            if let Some(Value::String(f))=self.heap.get(o).fields.get(fl_idx){
                if flags.as_str()==f.as_str(){
                    if let Some(Value::String(s))=self.heap.get(o).fields.first(){
                        if pat.as_str()==s.as_str(){return Ok(Arc::clone(rx));}
                    }
                }
            }
        }
        let src=match self.heap.get(o).fields.first(){
            Some(v)=>v.clone(),
            None=>return Err("TypeError: invalid RegExp source slot".into())
        };
        let f=match self.heap.get(o).fields.get(fl_idx){
            Some(Value::String(s))=>s.clone(),
            _=>return Err("TypeError: invalid RegExp flags slot".into())
        };
        let pat=Self::regexp_pattern_text(&src,&f)?;
        self.compiled_regexp(&pat,&f)
    }
    pub(super) fn legacy_regexp_record(&mut self,recv:&Value,s:&str,m:&Match){
        let Value::Object(o)=recv else{return;};
        let state=&mut self.regexp_legacy;
        if self.regexp_subclasses.contains(&o.0){
            state.invalid=true;return;
        }
        state.invalid=false;
        state.input_override=None;
        state.subject_units=None;state.subject.clear();state.subject.push_str(s);
        state.groups=[None;10];
        for (a,b) in state.groups.iter_mut().zip(&m.groups){*a=*b;}
        state.last_paren=m.groups.last().copied().flatten().filter(|_|m.groups.len()>1);
    }
    pub(super) fn legacy_regexp_record_units(&mut self,recv:&Value,u:&[u16],m:&Match){
        let Value::Object(o)=recv else{return;};
        let state=&mut self.regexp_legacy;
        if self.regexp_subclasses.contains(&o.0){state.invalid=true;return;}
        state.invalid=false;state.input_override=None;
        state.subject.clear();
        // Reuse the previous subject buffer. This slot is always fully
        // overwritten here and no guest code runs in between, so retaining
        // the allocation keeps a replace/match loop from allocating a fresh
        // buffer per match. `subject` is only read when `subject_units` is
        // None, so clearing it is all the fallback path needs.
        let mut buf=state.subject_units.take().unwrap_or_default();
        buf.clear();buf.extend_from_slice(u);
        state.subject_units=Some(buf);
        state.groups=[None;10];for (a,b) in state.groups.iter_mut().zip(&m.groups){*a=*b;}
        state.last_paren=m.groups.last().copied().flatten().filter(|_|m.groups.len()>1);
    }
    pub(super) fn regexp_static_descriptor(key:&str)->Option<PropertyDesc>{
        if !STATICS.contains(&key){return None;}
        let get=Value::BuiltinMethod{receiver:Box::new(Value::Null),method:format!("RELegacy.get {key}")};
        let set=if matches!(key,"input"|"$_"){Value::BuiltinMethod{receiver:Box::new(Value::Null),method:format!("RELegacy.set {key}")}}else{Value::Undefined};
        Some(PropertyDesc{get:Some(get),set:Some(set),enumerable:Some(false),configurable:Some(true),..Default::default()})
    }
    pub(super) fn regexp_static_call(&mut self,recv:Value,op:&str,args:&[Value])->Result<Value,String>{
        if !matches!(recv,Value::BuiltinMethod{ref method,ref receiver} if method=="RegExp"&&matches!(receiver.as_ref(),Value::Null)){
            return Err("TypeError: incompatible RegExp legacy accessor receiver".into());
        }
        if let Some(key)=op.strip_prefix("set "){
            if !matches!(key,"input"|"$_"){return Err("TypeError: invalid RegExp legacy setter".into());}
            let s=Value::from_utf16_units(self.to_string_units(args.first().unwrap_or(&Value::Undefined))?);
            self.regexp_legacy.input_override=Some(s);return Ok(Value::Undefined);
        }
        let key=op.strip_prefix("get ").ok_or("TypeError: invalid RegExp legacy accessor")?;
        let s=&self.regexp_legacy;
        if s.invalid{return Err("TypeError: invalidated RegExp legacy state".into());}
        Ok(match key{
            "input"|"$_"=>s.input(),
            "lastMatch"|"$&"=>s.slice(s.groups[0]),
            "lastParen"|"$+"=>s.slice(s.last_paren),
            "leftContext"|"$`"=>s.slice(s.groups[0].map(|(a,_)|(0,a))),
            "rightContext"|"$'"=>s.slice(s.groups[0].map(|(_,b)|(b,s.len()))),
            k=>s.slice(k.strip_prefix('$').and_then(|i|i.parse::<usize>().ok()).and_then(|i|s.groups.get(i).copied()).flatten()),
        })
    }
    pub(super) fn regexp_compile_in_place(&mut self,recv:Value,args:&[Value])->Result<Value,String>{
        let Value::Object(o)=recv else{return Err("TypeError: RegExp.compile requires RegExp".into());};
        if self.shape_name(o).as_deref()!=Some("RegExp")||self.regexp_subclasses.contains(&o.0){return Err("TypeError: incompatible RegExp.compile receiver".into());}
        let pattern=args.first().cloned().unwrap_or(Value::Undefined);
        let flags=args.get(1).cloned().unwrap_or(Value::Undefined);
        let (p,f)=if let Value::Object(r)=pattern{
            if self.shape_name(r).as_deref()==Some("RegExp"){
                if !matches!(flags,Value::Undefined){return Err("TypeError: flags supplied with RegExp pattern".into());}
                let v=&self.heap.get(r).fields;
                (v[0].clone(),v[1].clone())
            }else{(self.to_string_value(&Value::Object(r))?,flags)}
        }else{(pattern,flags)};
        let p=if matches!(p,Value::Undefined){Value::String(String::new().into())}else{self.to_string_value(&p)?};
        let f=if matches!(f,Value::Undefined){String::new()}else{self.js_string_conversion(&f)?};
        self.compiled_regexp(&Self::regexp_pattern_text(&p,&f)?,&f)?;
        self.heap.get_mut(o).fields[0]=p;
        self.heap.get_mut(o).fields[1]=Value::String(super::canonical_regexp_flags(&f).into());
        self.regexp_set_last_index(&Value::Object(o),Value::Number(0.0))?;
        Ok(Value::Object(o))
    }
}
