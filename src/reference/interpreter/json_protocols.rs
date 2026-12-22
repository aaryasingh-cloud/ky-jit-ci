//! JSON property walks. The parser retains primitive source ranges for the
//! reviver context; serialization uses ordinary property operations and an
//! identity stack rather than a depth-based circularity approximation.
use super::{Interpreter,Value,JsonParser,json_quote,js_number_to_string,ARRAY_ELEM_CAP};
use super::property_ops::PropertyDesc;
use std::collections::{HashMap,HashSet};
pub(super) type SourceRecord=HashMap<(usize,String),(Value,Option<String>)>;
struct SerializeState{
    replacer:Option<Value>,keys:Option<Vec<String>>,gap:String,active:HashSet<usize>
}
impl Interpreter{
    pub(super) fn json_protocol(&mut self,m:&str,args:&[Value])->Result<Value,String>{
        let a=args.first().cloned().unwrap_or(Value::Undefined);
        match m{
            "parse"=>{
                let primitive=self.to_primitive(a.clone(),false)?;
                let text=self.to_display(&primitive)?;
                let mut parser=JsonParser{b:text.as_bytes(),i:0,depth:0,records:HashMap::new(),capture_sources:args.get(1).is_some_and(|f|self.is_callable(f))};
                parser.skip_ws();let start=parser.i;let value=parser.parse_value(self)?;let end=parser.i;
                parser.skip_ws();if parser.i!=parser.b.len(){return Err("SyntaxError: unexpected trailing JSON text".into());}
                if let Some(f)=args.get(1).filter(|f|self.is_callable(f)){
                    let holder=self.make_object_value(vec![("".into(),value.clone())]);
                    let root=if self.property_is_object(&value){None}else{Some(text[start..end].into())};
                    return self.json_internalize(f,&holder,"",Some((value,root)),&parser.records,0);
                }
                Ok(value)
            }
            "rawJSON"=>{
                let primitive=self.to_primitive(a.clone(),false)?;
                let text=self.to_display(&primitive)?;
                if text.is_empty()||text.starts_with([' ','\t','\r','\n'])||text.ends_with([' ','\t','\r','\n']){
                    return Err("SyntaxError: invalid raw JSON text".into());
                }
                let mut parser=JsonParser{b:text.as_bytes(),i:0,depth:0,records:HashMap::new(),capture_sources:false};
                let v=parser.parse_value(self)?;
                if self.property_is_object(&v)||parser.i!=text.len(){return Err("SyntaxError: raw JSON requires one primitive literal".into());}
                let shape=self.heap.create_shape("RawJSON".into(),vec!["rawJSON".into()],vec![],0,crate::ir::types::ElemKind::PackedObject);
                let o=self.heap.allocate(shape,1);self.heap.get_mut(o).fields[0]=Value::String(text.into());
                self.null_prototype_objects.insert(o.0);self.non_extensible.insert(o.0);self.property_attrs.insert((o.0,"rawJSON".into()),(false,true,false));
                Ok(Value::Object(o))
            }
            "isRawJSON"=>Ok(Value::Bool(matches!(a,Value::Object(o) if self.shape_name(o).as_deref()==Some("RawJSON")))),
            "stringify"=>Ok(self.json_stringify_protocol(&a,args.get(1).unwrap_or(&Value::Undefined),args.get(2).unwrap_or(&Value::Undefined))?.map(|s| Value::String(s.into())).unwrap_or(Value::Undefined)),
            _=>Err("TypeError: unknown JSON method".into())
        }
    }
    fn json_keys(&mut self,v:&Value)->Result<Vec<String>,String>{
        let mut out=Vec::new();
        for k in self.property_own_keys(v)?{
            if let Value::String(s)=&k{
                if self.property_current(v,&k)?.is_some_and(|d|d.enumerable==Some(true)){out.push(s.to_string());}
            }
        }Ok(out)
    }
    fn json_internalize(&mut self,reviver:&Value,holder:&Value,key:&str,record:Option<(Value,Option<String>)>,records:&SourceRecord,depth:usize)->Result<Value,String>{
        if depth>512{return Err("RangeError: JSON reviver nesting limit".into());}
        let value=self.get_prop(holder.clone(),Value::String(key.into()))?;
        let same=record.as_ref().is_some_and(|(v,_)|self.same_value(v,&value));
        if self.property_is_object(&value){
            let keys=if self.array_is_array(&value)?{
                let n=self.array_length_of(&value)?;
                if n>ARRAY_ELEM_CAP{return Err("RangeError: JSON array length limit".into());}
                (0..n).map(|i|i.to_string()).collect()
            }else{self.json_keys(&value)?};
            for k in keys{
                let sub=if same{if let Value::Object(o)=value{records.get(&(o.0,k.clone())).cloned()}else{None}}else{None};
                let new=self.json_internalize(reviver,&value,&k,sub,records,depth+1)?;
                let k=Value::String(k.into());
                if matches!(new,Value::Undefined){
                    if let Value::Object(o)=value{
                        if self.proxy_delete_hook(&o,&k)?.is_some(){continue;}
                    }
                    self.delete_own_prop(&value,&k)?;
                }else{
                    let d=PropertyDesc{value:Some(new),writable:Some(true),enumerable:Some(true),configurable:Some(true),..Default::default()};
                    self.property_define_normalized(&value,&k,&d)?;
                }
            }
        }
        let context=if same&&!self.property_is_object(&value){
            if let Some((_,Some(source)))=record{self.make_object_value(vec![("source".into(),Value::String(source.into()))])}else{self.make_object_value(vec![])}
        }else{self.make_object_value(vec![])};
        self.call_scoped(reviver.clone(),vec![Value::String(key.into()),value,context],Some(holder.clone()))
    }
    fn json_wrapper_kind(&self,v:&Value)->Option<String>{
        if let Value::Object(o)=v{self.shape_name(*o)}else{None}
    }
    pub(super) fn json_stringify_protocol(&mut self,value:&Value,replacer:&Value,space:&Value)->Result<Option<String>,String>{
        let mut state=SerializeState{replacer:None,keys:None,gap:String::new(),active:HashSet::new()};
        if self.is_callable(replacer){state.replacer=Some(replacer.clone());}
        else if self.array_is_array(replacer)?{
            let n=self.array_length_of(replacer)?;
            if n>ARRAY_ELEM_CAP{return Err("RangeError: JSON replacer length limit".into());}
            let mut keys=Vec::new();let mut seen=HashSet::new();
            for i in 0..n{
                let v=self.get_prop(replacer.clone(),Value::String(i.to_string().into()))?;
                if matches!(v,Value::String(_)|Value::Number(_)|Value::Int(_)|Value::Float(_))||matches!(self.json_wrapper_kind(&v).as_deref(),Some("NumberObj"|"StringObj")){
                    let k=self.js_string_conversion(&v)?;if seen.insert(k.clone()){keys.push(k);}
                }
            }
            state.keys=Some(keys);
        }
        let mut space=space.clone();
        match self.json_wrapper_kind(&space).as_deref(){
            Some("NumberObj")=>space=Value::Number(self.ta_to_number(&space)?),
            Some("StringObj")=>space=Value::String(self.js_string_conversion(&space)?.into()),
            _=>{}
        }
        state.gap=match space{
            Value::Number(n)|Value::Float(n)=>" ".repeat(n.trunc().max(0.).min(10.)as usize),
            Value::Int(n)=>" ".repeat(n.max(0).min(10)as usize),
            Value::String(s)=>String::from_utf16_lossy(&s.encode_utf16().take(10).collect::<Vec<_>>()),
            _=>String::new()
        };
        let holder=self.make_object_value(vec![("".into(),value.clone())]);
        self.json_serialize_property(&holder,"",&mut state,0)
    }
    fn json_serialize_property(&mut self,holder:&Value,key:&str,state:&mut SerializeState,depth:usize)->Result<Option<String>,String>{
        if depth>512{return Err("RangeError: JSON nesting limit".into());}
        let mut v=self.get_prop(holder.clone(),Value::String(key.into()))?;
        if self.property_is_object(&v)||self.bigint_digits(&v).is_some(){
            let tojson=self.get_prop(v.clone(),Value::String("toJSON".into()))?;
            if self.is_callable(&tojson){v=self.call_scoped(tojson,vec![Value::String(key.into())],Some(v))?;}
        }
        if let Some(f)=&state.replacer{v=self.call_scoped(f.clone(),vec![Value::String(key.into()),v],Some(holder.clone()))?;}
        match self.json_wrapper_kind(&v).as_deref(){
            Some("NumberObj")=>v=Value::Number(self.ta_to_number(&v)?),
            Some("StringObj")=>v=Value::String(self.js_string_conversion(&v)?.into()),
            Some("BooleanObj")=>if let Value::Object(o)=v{v=self.heap.get(o).fields[0].clone();},
            _=>{}
        }
        if self.bigint_digits(&v).is_some(){return Err("TypeError: cannot serialize BigInt".into());}
        if self.is_callable(&v){return Ok(None);}
        match v{
            Value::Null=>Ok(Some("null".into())),
            Value::Bool(b)=>Ok(Some(b.to_string())),
            Value::String(s)=>Ok(Some(json_quote(&s))),
            Value::Utf16String(u)=>Ok(Some(super::json_quote_units(&u))),
            Value::Number(n)|Value::Float(n)=>Ok(Some(if !n.is_finite(){"null".into()}else if n==0.{"0".into()}else{js_number_to_string(n)})),
            Value::Int(n)=>Ok(Some(n.to_string())),
            Value::Object(o)=>{
                if self.shape_name(o).as_deref()==Some("RawJSON"){
                    if let Value::String(s)=&self.heap.get(o).fields[0]{return Ok(Some(s.to_string()));}
                }
                if !state.active.insert(o.0){return Err("TypeError: circular JSON structure".into());}
                let result=self.json_serialize_object(Value::Object(o),state,depth);
                state.active.remove(&o.0);result
            }
            _=>Ok(None)
        }
    }
    fn json_serialize_object(&mut self,v:Value,state:&mut SerializeState,depth:usize)->Result<Option<String>,String>{
        let array=self.array_is_array(&v)?;
        let mut parts=Vec::new();
        if array{
            let n=self.array_length_of(&v)?;if n>ARRAY_ELEM_CAP{return Err("RangeError: JSON array limit".into());}
            for i in 0..n{parts.push(self.json_serialize_property(&v,&i.to_string(),state,depth+1)?.unwrap_or("null".into()));}
        }else{
            let keys=match &state.keys{Some(k)=>k.clone(),None=>self.json_keys(&v)?};
            for k in keys{
                if let Some(s)=self.json_serialize_property(&v,&k,state,depth+1)?{
                    parts.push(format!("{}:{}{}",json_quote(&k),if state.gap.is_empty(){""}else{" "},s));
                }
            }
        }
        let (l,r)=if array{("[","]")}else{("{","}")};
        if parts.is_empty()||state.gap.is_empty(){return Ok(Some(format!("{l}{}{r}",parts.join(","))));}
        let indent=state.gap.repeat(depth+1);let closing=state.gap.repeat(depth);
        Ok(Some(format!("{l}\n{indent}{}\n{closing}{r}",parts.join(&format!(",\n{indent}")))))
    }
}
