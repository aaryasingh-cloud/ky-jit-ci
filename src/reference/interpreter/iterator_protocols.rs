//! Iterator records and lazy helpers. Capture next once, defer pulling
//! source values until next(), and close sources on early termination.
use super::{Interpreter,Value,ObjectRef,symbol_key,well_known_symbol,ARRAY_ELEM_CAP};
use crate::ir::types::ElemKind;
use crate::vm::helpers::set_proto_link;
#[derive(Clone)]
pub(super) struct IteratorRecord {pub iter:Value,pub next:Value}
impl Interpreter {
    fn iter_native(method:&str)->Value{Value::BuiltinMethod{receiver:Box::new(Value::Null),method:method.into()}}
    pub(super) fn iterator_base_proto(&mut self)->ObjectRef{
        if let Some(p)=self.builtin_protos.get("Iterator"){return *p;}
        let tag=symbol_key(well_known_symbol("toStringTag").unwrap_or(0));
        let mut keys=vec!["«get»constructor".to_string(),"«set»constructor".into(),symbol_key(well_known_symbol("iterator").unwrap_or(0)),format!("«get»{tag}"),format!("«set»{tag}"),symbol_key(well_known_symbol("dispose").unwrap_or(0))];
        let mut vals=vec![Self::iter_native("IteratorProto.get constructor"),Self::iter_native("IteratorProto.set constructor"),Self::iter_native("IteratorProto.identity"),Self::iter_native("IteratorProto.get [Symbol.toStringTag]"),Self::iter_native("IteratorProto.set [Symbol.toStringTag]"),Self::iter_native("IteratorProto.[Symbol.dispose]")];
        for m in ["map","filter","take","drop","flatMap","reduce","toArray","forEach","some","every","find","includes","join","chunks","windows"] {
            keys.push(m.into());vals.push(Self::iter_native(&format!("IteratorProto.{m}")));
        }
        let shape=self.heap.create_shape("IteratorPrototype".into(),keys.clone(),vec![],0,ElemKind::PackedObject);
        let o=self.heap.allocate(shape,vals.len());self.heap.get_mut(o).fields=vals;
        for k in keys{
            if let Some(prop)=k.strip_prefix("«get»").or_else(||k.strip_prefix("«set»")){
                self.property_attrs.insert((o.0,prop.into()),(false,false,true));
            }else{self.property_attrs.insert((o.0,k),(true,false,true));}
        }
        self.builtin_protos.insert("Iterator".into(),o);
        let p=self.object_prototype();set_proto_link(self.heap.get_mut(o),Some(p));o
    }
    pub(super) fn iterator_kind_proto(&mut self,kind:&str)->ObjectRef{
        let cache=format!("IteratorKind:{kind}");
        if let Some(p)=self.builtin_protos.get(&cache){return *p;}
        let (next,tag)=match kind{
            "LiveArrayIterator"=>("LiveArrayIterator.next","Array Iterator"),
            "TAIterator"=>("TAIterator.next","Array Iterator"),
            "ArrayIterator"=>("ArrayIterator.next","Array Iterator"),
            "StringIterator"=>("StringIterator.next","String Iterator"),
            "MapIterator"=>("MapIterator.next","Map Iterator"),
            "SetIterator"=>("SetIterator.next","Set Iterator"),
            "RegExpStringIterator"=>("RegExpStringIterator.next","RegExp String Iterator"),
            "IteratorHelper"=>("IteratorHelper.next","Iterator Helper"),
            "IteratorWrapper"=>("IteratorWrapper.next","Iterator"),
            _=>("ArrayIterator.next","Iterator")
        };
        let mut keys=vec!["next".into(),symbol_key(well_known_symbol("toStringTag").unwrap_or(0))];
        let mut values=vec![Self::iter_native(next),Value::String(tag.into())];
        if matches!(kind,"IteratorHelper"|"IteratorWrapper"){keys.push("return".into());values.push(Self::iter_native(&format!("{kind}.return")));}
        let shape=self.heap.create_shape(format!("{kind}Prototype"),keys.clone(),vec![],0,ElemKind::PackedObject);
        let o=self.heap.allocate(shape,values.len());self.heap.get_mut(o).fields=values;
        for k in keys{let writable=k=="next"||k=="return";self.property_attrs.insert((o.0,k),(writable,false,true));}
        self.builtin_protos.insert(cache,o);
        let p=self.iterator_base_proto();set_proto_link(self.heap.get_mut(o),Some(p));o
    }
    pub(super) fn make_string_iterator(&mut self,value:Value)->Result<Value,String>{
        let shape=self.heap.create_shape("StringIterator".into(),vec!["«string»".into(),"«pos»".into()],vec![],0,ElemKind::PackedObject);
        let o=self.heap.try_allocate(shape,2)?;
        self.heap.get_mut(o).fields=vec![value,Value::Number(0.0)];
        let p=self.iterator_kind_proto("StringIterator");set_proto_link(self.heap.get_mut(o),Some(p));
        Ok(Value::Object(o))
    }
    pub(super) fn string_iterator_value(&mut self,o:ObjectRef)->Result<Option<Value>,String>{
        let next={
            let f=&self.heap.get(o).fields;
            let pos=match f.get(1){Some(Value::Number(n))=>*n as usize,_=>0};
            match f.first(){
                Some(Value::String(s))=>s.get(pos..).and_then(|tail|tail.chars().next()).map(|c|(pos+c.len_utf8(),Value::String(c.to_string().into()))),
                Some(Value::Utf16String(u))=>u.get(pos).map(|&first|{
                    let width=if (0xd800..=0xdbff).contains(&first)&&u.get(pos+1).is_some_and(|x|(0xdc00..=0xdfff).contains(x)){2}else{1};
                    (pos+width,Value::from_utf16_units(u[pos..pos+width].to_vec()))
                }),
                _=>None,
            }
        };
        let f=&mut self.heap.get_mut(o).fields;
        if let Some((pos,v))=next{f[1]=Value::Number(pos as f64);Ok(Some(v))}
        else{f[0]=Value::Undefined;Ok(None)}
    }
    pub(super) fn iterator_direct(&mut self,v:Value)->Result<IteratorRecord,String>{
        if !self.property_is_object(&v){return Err("TypeError: iterator receiver must be object".into());}
        let next=self.get_prop(v.clone(),Value::String("next".into()))?;
        Ok(IteratorRecord{iter:v,next})
    }
    pub(super) fn iterator_flattenable(&mut self,v:Value,allow_string:bool)->Result<IteratorRecord,String>{
        if !self.property_is_object(&v)&&!(allow_string&&matches!(v,Value::String(_))){return Err("TypeError: invalid iterable".into());}
        let m=self.get_prop(v.clone(),Value::Symbol(well_known_symbol("iterator").unwrap_or(0)))?;
        let iter=if matches!(m,Value::Undefined|Value::Null){v}else{
            if !self.is_callable(&m){return Err("TypeError: iterator method is not callable".into());}
            self.call_scoped(m,vec![],Some(v))?
        };self.iterator_direct(iter)
    }
    pub(super) fn iterator_get(&mut self,v:Value)->Result<IteratorRecord,String>{
        let m=self.get_prop(v.clone(),Value::Symbol(well_known_symbol("iterator").unwrap_or(0)))?;
        if !self.is_callable(&m){return Err("TypeError: value is not iterable".into());}
        let i=self.call_scoped(m,vec![],Some(v))?;
        self.iterator_direct(i)
    }
    pub(super) fn iterator_step_result(&mut self,r:&IteratorRecord)->Result<Option<Value>,String>{
        let v=self.call_scoped(r.next.clone(),vec![],Some(r.iter.clone()))?;
        if !self.property_is_object(&v){return Err("TypeError: iterator result is not object".into());}
        let done=self.get_prop(v.clone(),Value::String("done".into()))?;
        if self.to_bool(done){return Ok(None);}
        Ok(Some(v))
    }
    pub(super) fn iterator_step(&mut self,r:&IteratorRecord)->Result<Option<Value>,String>{
        // Only the captured intrinsic next and its actual internal-slot
        // receiver qualify. Custom iterators and overridden next methods
        // still execute the complete observable IteratorResult protocol.
        if let (Value::Object(o),Value::BuiltinMethod{method,..})=(&r.iter,&r.next){
            if method=="StringIterator.next"&&self.heap.get_shape(self.heap.get(*o).shape_id).is_some_and(|s|s.name=="StringIterator"){
                return self.string_iterator_value(*o);
            }
            if method=="LiveArrayIterator.next"&&self.heap.get_shape(self.heap.get(*o).shape_id).is_some_and(|s|s.name=="LiveArrayIterator"){
                return self.live_array_iterator_value(*o);
            }
            // `make_iterator` builds a private %ArrayIterator% over a private
            // backing array (strings, Sets, Maps, spread, destructuring).
            // Neither the backing array nor the position counter is reachable
            // from guest code, so stepping it cannot run user code: skip the
            // call, the two `get_prop`s and the {value,done} allocation.
            // Without this, `for (const c of bigString)` cost ~3.6us per code
            // point — 2.1M chars took over 10s and timed out 318 test262
            // RegExp cases.
            if method=="ArrayIterator.next"&&self.heap.get_shape(self.heap.get(*o).shape_id).is_some_and(|s|s.name=="ArrayIterator"){
                return self.array_iterator_value(*o);
            }
        }
        match self.iterator_step_result(r)? {
            Some(v)=>Ok(Some(self.get_prop(v,Value::String("value".into()))?)),
            None=>Ok(None),
        }
    }
    /// The unboxed result of one step of a private `make_iterator` iterator.
    /// Reads the backing element by index; never clones the vector.
    pub(super) fn array_iterator_value(&mut self,o:ObjectRef)->Result<Option<Value>,String>{
        let (backing,pos,kind)={
            let f=&self.heap.get(o).fields;
            let backing=match f.first(){Some(Value::Object(a))=>Some(*a),_=>None};
            let pos=match f.get(1){Some(Value::Number(n))=>*n as usize,_=>0};
            let kind=match f.get(2){Some(Value::String(s))=>s.clone(),_=>"values".to_string().into()};
            (backing,pos,kind)
        };
        let len=backing.map(|a|self.heap.get(a).fields.len()).unwrap_or(0);
        if pos>=len{return Ok(None);}
        if let Some(f)=self.heap.get_mut(o).fields.get_mut(1){*f=Value::Number((pos+1)as f64);}
        let it=match backing{Some(a)=>self.heap.get(a).fields[pos].clone(),None=>return Ok(None)};
        Ok(Some(match kind.as_str(){
            // "keys": the caller pre-built [index, item] pairs.
            "keys"=>match &it{Value::Object(p)=>self.heap.get(*p).fields.first().cloned().unwrap_or(Value::Undefined),_=>it},
            _=>it,
        }))
    }
    pub(super) fn iterator_close(&mut self,r:&IteratorRecord)->Result<(),String>{
        let ret=self.get_prop(r.iter.clone(),Value::String("return".into()))?;
        if matches!(ret,Value::Undefined|Value::Null){return Ok(());}
        let v=self.call_scoped(ret,vec![],Some(r.iter.clone()))?;
        if !self.property_is_object(&v){return Err("TypeError: iterator return must return object".into());}
        Ok(())
    }
    pub(super) fn iterator_close_error(&mut self,r:&IteratorRecord,e:String)->String{
        let saved=self.pending_exception.take();let _=self.iterator_close(r);self.pending_exception=saved;e
    }
    pub(super) fn iterator_from(&mut self,v:Value)->Result<Value,String>{
        let r=self.iterator_flattenable(v,true)?;
        // OrdinaryHasInstance uses [[GetPrototypeOf]], which is observable
        // for proxy iterators. Do not walk raw heap prototype links here.
        if self.ordinary_has_instance(r.iter.clone(),Self::iter_native("Iterator"))?{
            return Ok(r.iter);
        }
        let shape=self.heap.create_shape("IteratorWrapper".into(),vec!["«iter»".into(),"«next»".into()],vec![],0,ElemKind::PackedObject);
        let o=self.heap.allocate(shape,2);self.heap.get_mut(o).fields=vec![r.iter,r.next];let p=self.iterator_kind_proto("IteratorWrapper");set_proto_link(self.heap.get_mut(o),Some(p));Ok(Value::Object(o))
    }
    pub(super) fn iterator_concat(&mut self,args:Vec<Value>)->Result<Value,String>{
        let mut records=Vec::with_capacity(args.len()*2);
        for v in args{
            if !self.property_is_object(&v){return Err("TypeError: concat requires iterable objects".into());}
            let m=self.get_prop(v.clone(),Value::Symbol(well_known_symbol("iterator").unwrap_or(0)))?;
            if !self.is_callable(&m){return Err("TypeError: concat requires iterable objects".into());}
            records.push(v);records.push(m);
        }
        let records=self.make_array(records);
        Ok(self.iterator_make_helper(IteratorRecord{iter:records,next:Value::Undefined},"concat",Value::Undefined))
    }
    /// Close all still-open sources in reverse acquisition order. Once a
    /// close throws, preserve that completion while closing the remaining ones.
    fn zip_close_all(&mut self, records: &[Option<IteratorRecord>], mut error: Option<String>) -> Result<(), String> {
        for record in records.iter().rev().flatten() {
            if let Some(e) = error.take() {
                error = Some(self.iterator_close_error(record, e));
            } else if let Err(e) = self.iterator_close(record) {
                error = Some(e);
            }
        }
        error.map_or(Ok(()), Err)
    }

    pub(super) fn iterator_zip(&mut self, args: Vec<Value>, keyed: bool) -> Result<Value, String> {
        let input = args.first().cloned().unwrap_or(Value::Undefined);
        if !self.property_is_object(&input) {
            return Err("TypeError: zip requires an object".into());
        }
        let options = args.get(1).cloned().unwrap_or(Value::Undefined);
        let (mode, padding) = if matches!(options, Value::Undefined) {
            ("shortest".to_string(), Value::Undefined)
        } else {
            if !self.property_is_object(&options) {
                return Err("TypeError: zip options must be an object".into());
            }
            let mode = match self.get_prop(options.clone(), Value::String("mode".into()))? {
                Value::Undefined => "shortest".into(),
                Value::String(s) if matches!(s.as_str(), "shortest" | "longest" | "strict") => s,
                _ => return Err("TypeError: invalid zip mode".into()),
            };
            let padding = if mode == "longest" {
                self.get_prop(options, Value::String("padding".into()))?
            } else { Value::Undefined };
            if !matches!(padding, Value::Undefined) && !self.property_is_object(&padding) {
                return Err("TypeError: zip padding must be an object".into());
            }
            (mode.to_string(), padding)
        };
        let mut records = Vec::new();
        let mut keys = Vec::new();
        if keyed {
            for key in self.property_own_keys(&input)? {
                let result = (|| {
                    if !self.property_current(&input, &key)?.is_some_and(|d| d.enumerable == Some(true)) {
                        return Ok(None);
                    }
                    let v = self.get_prop(input.clone(), key.clone())?;
                    if matches!(v, Value::Undefined) { return Ok(None); }
                    self.iterator_flattenable(v, false).map(Some)
                })();
                match result {
                    Ok(Some(r)) => { records.push(Some(r)); keys.push(key); }
                    Ok(None) => {}
                    Err(e) => { self.zip_close_all(&records, Some(e))?; unreachable!() }
                }
            }
        } else {
            let outer = self.iterator_get(input)?;
            loop {
                let item = match self.iterator_step(&outer) {
                    Ok(Some(v)) => v,
                    Ok(None) => break,
                    Err(e) => { self.zip_close_all(&records, Some(e))?; unreachable!() }
                };
                let result = if records.len() >= ARRAY_ELEM_CAP / 4 {
                    Err("RangeError: too many zip sources".into())
                } else { self.iterator_flattenable(item, false) };
                match result {
                    Ok(r) => { records.push(Some(r)); keys.push(Value::Undefined); }
                    Err(e) => {
                        // The outer iterator was acquired first, so it closes last.
                        records.insert(0, Some(outer));
                        self.zip_close_all(&records, Some(e))?;
                        unreachable!()
                    }
                }
            }
        }
        let mut pads = vec![Value::Undefined; records.len()];
        if !matches!(padding, Value::Undefined) {
            let result = (|| -> Result<(), String> {
                if keyed {
                    for (pad, key) in pads.iter_mut().zip(&keys) {
                        *pad = self.get_prop(padding.clone(), key.clone())?;
                    }
                } else {
                    let r = self.iterator_get(padding)?;
                    let mut open = true;
                    for pad in &mut pads {
                        if !open { break; }
                        match self.iterator_step(&r)? {
                            Some(v) => *pad = v,
                            None => open = false,
                        }
                    }
                    if open { self.iterator_close(&r)?; }
                }
                Ok(())
            })();
            if let Err(e) = result { self.zip_close_all(&records, Some(e))?; unreachable!(); }
        }
        // Keep source records, padding and property keys in the helper's
        // internal heap-backed array, rather than an external untraced map.
        let mut storage = Vec::with_capacity(records.len() * 4);
        for ((record, pad), key) in records.into_iter().zip(pads).zip(keys) {
            let r = record.unwrap();
            storage.extend([r.iter, r.next, pad, key]);
        }
        let storage = self.make_array(storage);
        Ok(self.iterator_make_helper(
            IteratorRecord { iter: storage, next: Value::Undefined },
            if keyed { "zipKeyed" } else { "zip" }, Value::String(mode.into()),
        ))
    }

    fn iterator_zip_step(&mut self, storage: Value, mode: &str, keyed: bool, method: &str) -> Result<Option<Value>, String> {
        let Value::Object(storage) = storage else { unreachable!() };
        let fields = self.heap.get(storage).fields.clone();
        let mut records: Vec<Option<IteratorRecord>> = fields.chunks_exact(4).map(|f| {
            if matches!(f[0], Value::Null) { None } else {
                Some(IteratorRecord { iter: f[0].clone(), next: f[1].clone() })
            }
        }).collect();
        if method == "return" {
            self.zip_close_all(&records, None)?;
            return Ok(None);
        }
        if records.is_empty() { return Ok(None); }
        let mut results = Vec::with_capacity(records.len());
        let mut yielded = false;
        for i in 0..records.len() {
            let Some(record) = records[i].clone() else {
                results.push(fields[4*i+2].clone());
                continue;
            };
            match self.iterator_step(&record) {
                Ok(Some(v)) => { yielded = true; results.push(v); }
                Err(e) => {
                    records[i] = None;
                    self.zip_close_all(&records, Some(e))?;
                    unreachable!()
                }
                Ok(None) => {
                    records[i] = None;
                    self.heap.get_mut(storage).fields[4*i] = Value::Null;
                    self.heap.get_mut(storage).fields[4*i+1] = Value::Undefined;
                    if mode == "shortest" {
                        self.zip_close_all(&records, None)?;
                        return Ok(None);
                    }
                    if mode == "strict" {
                        if i != 0 {
                            self.zip_close_all(&records, Some("TypeError: zip iterators have different lengths".into()))?;
                            unreachable!()
                        }
                        for k in 1..records.len() {
                            let r = records[k].clone().unwrap();
                            match self.iterator_step_result(&r) {
                                Ok(None) => { records[k] = None; }
                                Ok(Some(_)) => {
                                    self.zip_close_all(&records, Some("TypeError: zip iterators have different lengths".into()))?;
                                    unreachable!()
                                }
                                Err(e) => {
                                    records[k] = None;
                                    self.zip_close_all(&records, Some(e))?;
                                    unreachable!()
                                }
                            }
                        }
                        return Ok(None);
                    }
                    results.push(fields[4*i+2].clone());
                }
            }
        }
        if !yielded { return Ok(None); }
        if !keyed { return Ok(Some(self.make_array(results))); }
        let names: Vec<String> = fields.chunks_exact(4).map(|f| match &f[3] {
            Value::String(s) => s.to_string(),
            Value::Symbol(id) => symbol_key(*id),
            _ => unreachable!(),
        }).collect();
        let shape = self.heap.create_shape("Object".into(), names.clone(), vec![], 0, ElemKind::PackedObject);
        let obj = self.heap.allocate(shape, results.len());
        self.heap.get_mut(obj).fields = results;
        set_proto_link(self.heap.get_mut(obj), None);
        self.null_prototype_objects.insert(obj.0);
        for name in names { self.property_attrs.insert((obj.0, name), (true, true, true)); }
        Ok(Some(Value::Object(obj)))
    }

    fn iterator_make_helper(&mut self,r:IteratorRecord,kind:&str,arg:Value)->Value{
        let shape=self.heap.create_shape("IteratorHelper".into(),vec!["«iter»".into(),"«next»".into(),"«kind»".into(),"«arg»".into(),"«count»".into(),"«state»".into(),"«inner»".into(),"«innerNext»".into(),"«buffer»".into(),"«partial»".into()],vec![],0,ElemKind::PackedObject);
        let o=self.heap.allocate(shape,10);self.heap.get_mut(o).fields=vec![r.iter,r.next,Value::String(kind.into()),arg,Value::Number(0.),Value::Number(0.),Value::Undefined,Value::Undefined,Value::Undefined,Value::Bool(false)];
        let p=self.iterator_kind_proto("IteratorHelper");set_proto_link(self.heap.get_mut(o),Some(p));Value::Object(o)
    }
    pub(super) fn iterator_wrapper_call(&mut self,receiver:Value,m:&str)->Result<Value,String>{
        let Value::Object(o)=receiver else{return Err("TypeError: incompatible iterator wrapper".into());};
        if self.shape_name(o).as_deref()!=Some("IteratorWrapper"){return Err("TypeError: incompatible iterator wrapper".into());}
        let f=self.heap.get(o).fields.clone();let r=IteratorRecord{iter:f[0].clone(),next:f[1].clone()};
        if m=="next"{return self.call_scoped(r.next,vec![],Some(r.iter));}
        let ret=self.get_prop(r.iter.clone(),Value::String("return".into()))?;
        if matches!(ret,Value::Undefined|Value::Null){return Ok(self.make_iter_result(Value::Undefined,true));}
        self.call_scoped(ret,vec![],Some(r.iter))
    }
    pub(super) fn iterator_helper_call(&mut self,receiver:Value,m:&str)->Result<Value,String>{
        let Value::Object(o)=receiver else{return Err("TypeError: incompatible iterator helper".into());};
        if self.shape_name(o).as_deref()!=Some("IteratorHelper"){return Err("TypeError: incompatible iterator helper".into());}
        let state=self.heap.get(o).fields[5].clone();
        if state==Value::Number(2.){return Ok(self.make_iter_result(Value::Undefined,true));}
        if state==Value::Number(1.){return Err("TypeError: iterator helper is already running".into());}
        let initial=matches!(self.heap.get(o).fields[4],Value::Number(0.));
        let zip=matches!(&self.heap.get(o).fields[2],Value::String(k) if matches!(k.as_str(),"zip"|"zipKeyed"));
        self.heap.get_mut(o).fields[5]=Value::Number(if m=="return"&&initial&&zip{2.}else{1.});
        let result=self.iterator_helper_step(o,m);
        if zip&&m=="next"&&matches!(result,Ok(Some(_))){self.heap.get_mut(o).fields[4]=Value::Number(1.);}
        let done=match &result{Ok(None)|Err(_)=>true,_=>false};
        self.heap.get_mut(o).fields[5]=Value::Number(if done{2.}else{0.});
        result.map(|v|self.make_iter_result(v.unwrap_or(Value::Undefined),done))
    }
    fn iterator_helper_step(&mut self,o:ObjectRef,m:&str)->Result<Option<Value>,String>{
        let fields=self.heap.get(o).fields.clone();
        let r=IteratorRecord{iter:fields[0].clone(),next:fields[1].clone()};
        let Value::String(kind)=&fields[2]else{unreachable!()};
        let mut count=if let Value::Number(n)=fields[4]{n}else{0.};
        let limit=if let Value::Number(n)=fields[3]{n}else{0.};
        if matches!(kind.as_str(), "zip" | "zipKeyed") {
            let Value::String(mode) = &fields[3] else { unreachable!() };
            return self.iterator_zip_step(r.iter, mode, kind == "zipKeyed", m);
        }
        if kind=="concat"{
            if m=="return"{
                if !matches!(fields[6],Value::Undefined){
                    self.iterator_close(&IteratorRecord{iter:fields[6].clone(),next:fields[7].clone()})?;
                }
                return Ok(None);
            }
            loop{
                let f=self.heap.get(o).fields.clone();
                if !matches!(f[6],Value::Undefined){
                    let inner=IteratorRecord{iter:f[6].clone(),next:f[7].clone()};
                    match self.iterator_step(&inner)?{
                        Some(v)=>return Ok(Some(v)),
                        None=>{self.heap.get_mut(o).fields[6]=Value::Undefined;}
                    }
                }
                let Value::Object(a)=r.iter else{unreachable!()};
                let k=count as usize*2;
                if k>=self.heap.get(a).fields.len(){return Ok(None);}
                let v=self.heap.get(a).fields[k].clone();
                let m=self.heap.get(a).fields[k+1].clone();
                count+=1.;self.heap.get_mut(o).fields[4]=Value::Number(count);
                let inner=self.call_scoped(m,vec![],Some(v))?;
                let inner=self.iterator_direct(inner)?;
                let f=&mut self.heap.get_mut(o).fields;f[6]=inner.iter;f[7]=inner.next;
            }
        }
        if matches!(kind.as_str(),"chunks"|"windows")&&count<0.0{return Ok(None);}
        if m=="return"{
            if !matches!(fields[6],Value::Undefined){
                let inner=IteratorRecord{iter:fields[6].clone(),next:fields[7].clone()};
                if let Err(e)=self.iterator_close(&inner){return Err(self.iterator_close_error(&r,e));}
            }
            self.iterator_close(&r)?;return Ok(None);
        }
        if matches!(kind.as_str(),"chunks"|"windows"){
            let n=limit as usize;
            if count<0.0{return Ok(None);}
            let mut buf=if let Value::Object(b)=fields[8]{self.heap.get(b).fields.clone()}else{Vec::new()};
            if kind=="windows"&&buf.len()==n{buf.remove(0);}
            while buf.len()<n{
                match self.iterator_step(&r)?{
                    Some(v)=>{if buf.len()>=ARRAY_ELEM_CAP{return Err(self.iterator_close_error(&r,"RangeError: iterator buffer limit".into()));}buf.push(v);}
                    None=>{
                        self.heap.get_mut(o).fields[4]=Value::Number(-1.);
                        if !buf.is_empty()&&(kind=="chunks"||(count==0.0&&fields[9]==Value::Bool(true))){
                            return Ok(Some(self.make_array(buf)));
                        }
                        return Ok(None);
                    }
                }
            }
            self.heap.get_mut(o).fields[4]=Value::Number(count+1.);
            if kind=="windows"{let b=self.make_array(buf.clone());self.heap.get_mut(o).fields[8]=b;}
            return Ok(Some(self.make_array(buf)));
        }
        loop{
            if kind=="take"&&count>=limit{self.iterator_close(&r)?;return Ok(None);}
            if kind=="flatMap" {
                let f=self.heap.get(o).fields.clone();
                if !matches!(f[6],Value::Undefined){
                    let inner=IteratorRecord{iter:f[6].clone(),next:f[7].clone()};
                    match self.iterator_step(&inner){Ok(Some(v))=>return Ok(Some(v)),Ok(None)=>self.heap.get_mut(o).fields[6]=Value::Undefined,Err(e)=>return Err(self.iterator_close_error(&r,e))}
                }
            }
            let Some(v)=self.iterator_step(&r)?else{return Ok(None)};
            let index=count;count+=1.;self.heap.get_mut(o).fields[4]=Value::Number(count);
            match kind.as_str(){
                "take"=>return Ok(Some(v)),
                "drop"=>if index>=limit{return Ok(Some(v));},
                "map"|"filter"|"flatMap"=>{
                    let mapped=match self.call_scoped(fields[3].clone(),vec![v.clone(),Value::Number(index)],None){Ok(v)=>v,Err(e)=>return Err(self.iterator_close_error(&r,e))};
                    if kind=="map"{return Ok(Some(mapped));}
                    if kind=="filter"{if self.to_bool(mapped){return Ok(Some(v));}}
                    else{
                        let inner=match self.iterator_flattenable(mapped,false){Ok(r)=>r,Err(e)=>return Err(self.iterator_close_error(&r,e))};
                        let f=&mut self.heap.get_mut(o).fields;f[6]=inner.iter;f[7]=inner.next;
                    }
                }
                _=>return Err("TypeError: unknown helper".into())
            }
        }
    }
    pub(super) fn iterator_protocol(&mut self,receiver:Value,m:&str,args:Vec<Value>)->Result<Value,String>{
        if m=="identity"{return Ok(receiver);}
        if m=="get constructor"{return Ok(Self::iter_native("Iterator"));}
        if m=="get [Symbol.toStringTag]"{return Ok(Value::String("Iterator".into()));}
        if m=="[Symbol.dispose]"{
            if !self.property_is_object(&receiver){return Err("TypeError: invalid iterator receiver".into());}
            let ret=self.get_prop(receiver.clone(),Value::String("return".into()))?;
            if !matches!(ret,Value::Undefined|Value::Null){self.call_scoped(ret,vec![],Some(receiver))?;}
            return Ok(Value::Undefined);
        }
        let arg=args.first().cloned().unwrap_or(Value::Undefined);
        if matches!(m,"set constructor"|"set [Symbol.toStringTag]"){
            if !self.property_is_object(&receiver){return Err("TypeError: invalid iterator setter receiver".into());}
            let home=Value::Object(self.iterator_base_proto());
            if self.same_value(&home,&receiver){return Err("TypeError: cannot assign iterator prototype property".into());}
            let key=if m=="set constructor"{Value::String("constructor".into())}else{Value::Symbol(well_known_symbol("toStringTag").unwrap())};
            if self.property_current(&receiver,&key)?.is_none(){
                let d=super::property_ops::PropertyDesc{value:Some(arg),writable:Some(true),enumerable:Some(true),configurable:Some(true),..Default::default()};
                if !self.property_define_normalized(&receiver,&key,&d)?{return Err("TypeError: iterator setter rejected".into());}
            }else if !self.property_set_receiver(receiver.clone(),key,arg,receiver)?{return Err("TypeError: iterator setter rejected".into());}
            return Ok(Value::Undefined);
        }
        if !self.property_is_object(&receiver){return Err("TypeError: iterator receiver must be object".into());}
        let direct=IteratorRecord{iter:receiver.clone(),next:Value::Undefined};
        let callback=matches!(m,"map"|"filter"|"flatMap"|"reduce"|"forEach"|"some"|"every"|"find");
        if callback&&!self.is_callable(&arg){return Err(self.iterator_close_error(&direct,"TypeError: callback is not callable".into()));}
        let arg=if matches!(m,"take"|"drop"){
            let n=match self.ta_to_number(&arg){Ok(n)=>n,Err(e)=>return Err(self.iterator_close_error(&direct,e))};
            if n.is_nan()||n.trunc()<0.||(n.is_finite()&&n>9007199254740991.){return Err(self.iterator_close_error(&direct,"RangeError: invalid iterator limit".into()));}Value::Number(n.trunc())
        }else{arg};
        if matches!(m,"chunks"|"windows"){
            let size=match arg{Value::Number(n)|Value::Float(n)=>n,Value::Int(n)=>n as f64,_=>return Err(self.iterator_close_error(&direct,"TypeError: chunk size must be Number".into()))};
            if !size.is_finite()||size.fract()!=0.0{return Err(self.iterator_close_error(&direct,"TypeError: chunk size must be integral".into()));}
            if size<1.0||size>4294967295.0{return Err(self.iterator_close_error(&direct,"RangeError: chunk size out of range".into()));}
            let partial=if m=="windows"{
                match args.get(1){None|Some(Value::Undefined)=>false,Some(Value::String(s)) if s=="allow-partial"=>true,Some(Value::String(s)) if s=="only-full"=>false,_=>return Err(self.iterator_close_error(&direct,"TypeError: invalid undersized option".into()))}
            }else{false};
            let r=self.iterator_direct(receiver)?;
            let helper=self.iterator_make_helper(r,m,Value::Number(size));
            if let Value::Object(o)=helper{self.heap.get_mut(o).fields[9]=Value::Bool(partial);}
            return Ok(helper);
        }
        let skip=if m=="includes"{
            let n=match args.get(1){
                None|Some(Value::Undefined)=>0.,
                Some(Value::Number(n)|Value::Float(n))=>*n,
                Some(Value::Int(n))=>*n as f64,
                _=>return Err(self.iterator_close_error(&direct,"TypeError: skippedElements must be Number".into()))
            };
            if n.is_nan()||n.is_finite()&&n.fract()!=0.{return Err(self.iterator_close_error(&direct,"TypeError: skippedElements must be integral".into()));}
            if n<0.||n.is_finite()&&n>9007199254740991.{return Err(self.iterator_close_error(&direct,"RangeError: skippedElements out of range".into()));}n
        }else{0.};
        let sep=if m=="join"{if matches!(arg,Value::Undefined){",".into()}else{match self.js_string_conversion(&arg){Ok(s)=>s,Err(e)=>return Err(self.iterator_close_error(&direct,e))}}}else{String::new()};
        let r=self.iterator_direct(receiver)?;
        if matches!(m,"map"|"filter"|"flatMap"|"take"|"drop"){return Ok(self.iterator_make_helper(r,m,arg));}
        let mut out=Vec::new();let mut acc=args.get(1).cloned();let mut index=0usize;let mut joined=String::new();
        while let Some(step)=self.iterator_step_result(&r)?{
            if index>=ARRAY_ELEM_CAP{return Err(self.iterator_close_error(&r,"RangeError: iterator limit exceeded".into()));}
            if m=="includes"&&(index as f64)<skip{index+=1;continue;}
            let v=self.get_prop(step,Value::String("value".into()))?;
            let result=match m{
                "toArray"=>{out.push(v.clone());Ok(Value::Undefined)},
                "join"=>{if index>0{joined.push_str(&sep);}if !matches!(v,Value::Null|Value::Undefined){match self.js_string_conversion(&v){Ok(s)=>joined.push_str(&s),Err(e)=>return Err(self.iterator_close_error(&r,e))}}Ok(Value::Undefined)},
                "includes"=>{if (index as f64)>=skip&&self.same_value_zero(&v,&arg){self.iterator_close(&r)?;return Ok(Value::Bool(true));}Ok(Value::Undefined)},
                "reduce"=>{if let Some(a)=acc.take(){self.call_scoped(arg.clone(),vec![a,v.clone(),Value::Number(index as f64)],None)}else{Ok(v.clone())}},
                "forEach"|"some"|"every"|"find"=>self.call_scoped(arg.clone(),vec![v.clone(),Value::Number(index as f64)],None),
                _=>return Err("TypeError: unsupported iterator operation".into())
            };
            let result=match result{Ok(v)=>v,Err(e)=>return Err(self.iterator_close_error(&r,e))};
            match m{
                "reduce"=>acc=Some(result),
                "some" if self.to_bool(result.clone())=>{self.iterator_close(&r)?;return Ok(Value::Bool(true));},
                "every" if !self.to_bool(result.clone())=>{self.iterator_close(&r)?;return Ok(Value::Bool(false));},
                "find" if self.to_bool(result)=>{self.iterator_close(&r)?;return Ok(v);},
                _=>{}
            }
            index+=1;
        }
        match m{"toArray"=>Ok(self.make_array(out)),"join"=>Ok(Value::String(joined.into())),"reduce"=>acc.ok_or("TypeError: empty iterator with no initial value".into()),"every"=>Ok(Value::Bool(true)),"some"|"includes"=>Ok(Value::Bool(false)),_=>Ok(Value::Undefined)}
    }
}
